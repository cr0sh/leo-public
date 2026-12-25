//! The pipelines of the prefills and the decode calls, built when a server loads its model ([`build`]), so that no call
//! compiles one.
//!
//! A kernel's count that changes while serving (rows, streams, a ring's length, positions) is read at run time, or is a
//! template value whose every served value is built here. The pipelines come from the calls themselves: [`calls`]
//! builds the graphs of `decode_lazy`, `decode_batch`, `verify` and the draft passes on zeros, and [`prefill`] those of
//! the prefills, in `leo_mlx::pipelines::collect`, and none of them runs. The kernels compiled from source are then
//! built without a dispatch, and MLX's own operations of those graphs, whose pipelines follow from shapes and strides,
//! are run once each on zeros. `dspark::tests::pipelines` and `crate::prefill::pipelines` hold calls of every form to
//! it.

use std::time::Instant;

use anyhow::Result;
use leo_mlx::pipelines::{PipelineBuild, Pipelines, collect};
use leo_mlx::{Array, Dtype, async_eval, ops};
use leo_tp::{Collective, Identity, UnitWindow, WindowCtx, tpc};

use crate::batch::MAX_BATCH;
use crate::dspark::draft::{Draft, DraftBlock, DraftPick, DraftReq, PrepareReq};
use crate::dspark::shortlist::Rows;
use crate::dspark::survival::{self, GROUP_DEPTH, Rule};
use crate::dspark::verify::batch::MAX_BATCH_ROWS;
use crate::dspark::verify::{SampledVerify, VerifyStream, kernels};
use crate::dspark::{draft_pick, one_hot, pick_rows, pick_sampled_rows, target_lps, top_row};
use crate::{Cache, Model};

pub(crate) mod prefill;

/// Builds and submits the server's picks of a plain step's logits, f32 [V] or [B, V] (B from 2).
pub type Picks<'a> = &'a dyn Fn(&Array) -> Result<()>;

/// Threads that compile the kernels ahead of MLX's own builds, which run one by one.
const THREADS: usize = 8;

/// What [`build`] did.
#[derive(Clone, Copy, Debug)]
pub struct Built {
    /// Kernels compiled from source.
    pub kernels: usize,
    /// MLX's own operations.
    pub operations: usize,
    /// Building the calls' graphs.
    pub graphs_ms: f64,
    pub build: PipelineBuild,
}

/// Context lengths at which the index and the attention take another form: fewer than 8 compressed rows, a filling
/// window, a full one whose rows are all selected, then the top-k selection with each tile size of the candidate blocks
/// (`kernels::index`: 128 to 4096), merged tiles, and keys past one scores chunk.
const CONTEXTS: [usize; 11] = [
    1, 100, 300, 700, 1_100, 3_000, 6_000, 12_000, 20_000, 40_000, 600_000,
];
/// Two of them for the calls that vary in rows: a full window without and with top-k selection.
const SHORT: usize = 300;
const LONG: usize = 20_000;

/// This rank's collective without its peer, for graphs that never run: sums and gathers as [`Identity`]'s, but work
/// split across the ranks as with a peer (`exchanges`), and one small window for every kernel that sends or receives
/// (its text is the same for the transport's).
struct Alone {
    identity: Identity,
    window: Array,
}

impl Alone {
    fn new(identity: Identity) -> Self {
        let window = Array::from_slice(&[0u32; 8], &[8]);
        Self { identity, window }
    }
}

impl Collective for Alone {
    fn rank(&self) -> usize {
        self.identity.rank()
    }
    fn size(&self) -> usize {
        self.identity.size()
    }
    fn sum_partial(&self, x: &Array) -> Result<Array> {
        self.identity.sum_partial(x)
    }
    fn all_sum(&self, x: &Array) -> Result<Array> {
        self.identity.all_sum(x)
    }
    fn all_gather(&self, x: &Array) -> Result<Array> {
        self.identity.all_gather(x)
    }
    fn window(&self) -> WindowCtx {
        WindowCtx::Unit(UnitWindow {
            window: self.window.clone(),
            seq: 1,
            send_off: 0,
            recv_off: 0,
            maxpolls: 1,
            stride: 1,
            slots: tpc::MAX_MSGS,
        })
    }
    fn check(&self) -> Result<()> {
        Ok(())
    }
}

/// The pipelines of every decode call and every prefill.
fn pipelines(m: &Model, d: Option<&Draft>, comm: Identity, picks: Picks<'_>) -> Result<Pipelines> {
    // The verify kernels keep constants: made here, where they are computed.
    drop(kernels(m)?);
    let comm = Alone::new(comm);
    // A prefill splits its heads, selection and Engram reads as the ranks the weights were cut for do.
    let ranks = Alone::new(Identity::new(m.rank, m.size));
    collect(|| {
        calls(m, d, &comm, picks)?;
        // no spans of chunks that never run
        let quiet = tracing::subscriber::NoSubscriber::default();
        tracing::subscriber::with_default(quiet, || prefill::calls(m, &ranks))
    })
}

/// Builds the pipelines of every prefill and decode call that `m`, and `d` when the server speculates, may be asked for,
/// and of the server's own `picks`; `comm` has the rank and size of the server's collective. Computes nothing of the
/// model and exchanges nothing with the other ranks. Call it once, on the thread that serves, after
/// [`Model::qualify_tensor_unit`], which chooses kernels.
pub fn build(m: &Model, d: Option<&Draft>, comm: Identity, picks: Picks<'_>) -> Result<Built> {
    let t0 = Instant::now();
    let list = pipelines(m, d, comm, picks)?;
    let graphs_ms = t0.elapsed().as_secs_f64() * 1e3;
    let (kernels, operations) = (list.len(), list.operations());
    let build = list.build(THREADS)?;
    // the zeros' buffers, of up to the longest context
    leo_mlx::memory::clear_cache();
    Ok(Built {
        kernels,
        operations,
        graphs_ms,
        build,
    })
}

fn zeros(shape: &[i32], dt: Dtype) -> Result<Array> {
    ops::zeros(shape, dt)
}

/// A cache of `context` tokens, every row zero. The rows are views into larger arrays, as those that a prefill and a
/// decode step leave: MLX copies such an input of a kernel that needs a buffer of its own.
pub(crate) fn cache(m: &Model, context: usize) -> Result<Cache> {
    let mut c = m.new_cache();
    let n = i32::try_from(context)?;
    let rows = |a: &Array, rows: i32| {
        let w = a.shape()[2];
        let all = zeros(&[1, rows + 64, w], a.dtype())?;
        ops::slice(&all, &[0, 0, 0], &[1, rows, w], &[1, 1, 1])
    };
    for l in &mut c.layers {
        let ratio = i32::try_from(l.ratio)?;
        l.offset = n;
        l.window = rows(&l.window, n.min(m.cfg.window() as i32))?;
        if ratio > 0 {
            for slot in [&mut l.kv, &mut l.index_k] {
                let w = slot.view().shape()[2];
                slot.append(&zeros(&[1, n / ratio, w], Dtype::U8)?, 0)?;
            }
            l.pend_kv = rows(&l.pend_kv, n % ratio)?;
            l.pend_gate = rows(&l.pend_gate, n % ratio)?;
        }
    }
    let depth = m.engram.depth;
    c.layers[0].history = Array::from_slice(&vec![-1i64; depth], &[1, i32::try_from(depth)?]);
    Ok(c)
}

/// The caches of `n` streams, of `contexts` in turn.
fn caches(m: &Model, contexts: &[usize], n: usize) -> Result<Vec<Cache>> {
    contexts
        .iter()
        .cycle()
        .take(n)
        .map(|&c| cache(m, c))
        .collect()
}

/// `n` rows as evenly as they go over `streams` streams.
fn split(n: usize, streams: usize) -> Vec<usize> {
    (0..streams)
        .map(|i| (n + streams - 1 - i) / streams)
        .collect()
}

/// How a stream picks its tokens.
#[derive(Clone, Copy)]
struct Pick {
    sampled: bool,
    biases: &'static [(u32, f32)],
    /// Drafted alone from the draft's shortlist, whose head scores these rows.
    listed: Option<Rows>,
}

const GREEDY: Pick = Pick {
    sampled: false,
    biases: &[],
    listed: None,
};
const SAMPLED: Pick = Pick {
    sampled: true,
    ..GREEDY
};
const BIASED: Pick = Pick {
    biases: &[(1, -100.0)],
    ..GREEDY
};
const SAMPLED_BIASED: Pick = Pick {
    sampled: true,
    ..BIASED
};
const fn listed(rows: Rows) -> Pick {
    Pick {
        listed: Some(rows),
        ..SAMPLED
    }
}
const PARAMS: (f32, f32) = (1.0, 0.95);

/// What the next call reads of a cache.
fn rows_of(cache: &Cache) -> Vec<&Array> {
    let mut v = vec![];
    for l in &cache.layers {
        v.extend([
            &l.window,
            l.kv.view(),
            l.index_k.view(),
            &l.pend_kv,
            &l.pend_gate,
        ]);
    }
    v
}

/// `steps` plain steps and the server's picks of their logits.
fn plain(
    m: &Model,
    comm: &dyn Collective,
    mut caches: Vec<Cache>,
    steps: usize,
    picks: Picks<'_>,
) -> Result<()> {
    let token = Array::from_slice(&[0u32], &[1]);
    for _ in 0..steps {
        if let [cache] = &mut caches[..] {
            let (logits, taps) = m.decode_lazy_taps(&token, cache, comm)?;
            async_eval(&[&taps])?;
            picks(&logits.0)?;
        } else {
            let mut caches: Vec<&mut Cache> = caches.iter_mut().collect();
            let logits = m.decode_batch(&vec![&token; caches.len()], &mut caches, comm)?;
            picks(&logits.0)?;
        }
        async_eval(&caches.iter().flat_map(rows_of).collect::<Vec<_>>())?;
    }
    Ok(())
}

/// The activation of a speculative stream: a plain step with taps and its picks, before the first verify.
fn activate(m: &Model, comm: &dyn Collective, pick: Pick) -> Result<()> {
    let token = Array::from_slice(&[0u32], &[1]);
    let mut cache = cache(m, SHORT)?;
    let (logits, taps) = m.decode_lazy_taps(&token, &mut cache, comm)?;
    if pick.sampled {
        let (token, lp, finite, row) =
            pick_sampled_rows(&logits.0, pick.biases, PARAMS.0, PARAMS.1, 0.5)?;
        async_eval(&[&taps, &token, &lp, &finite, &row])
    } else {
        let (token, lp, row) = pick_rows(&logits.0, pick.biases)?;
        async_eval(&[&taps, &token, &lp, &row])
    }
}

/// `steps` verifies of `rows[i]` rows of stream i, picked as `picks[i]` (in turn), each with what a cycle reads of
/// it, and rolled back to one row.
fn verify(
    m: &Model,
    comm: &dyn Collective,
    mut caches: Vec<Cache>,
    rows: &[usize],
    picks: &[Pick],
    steps: usize,
) -> Result<()> {
    let next = Array::from_slice(&[0u32], &[1]);
    let uniforms = [0.5f32; MAX_BATCH_ROWS];
    let drafts = rows
        .iter()
        .map(|&r| {
            // a context copy's q, the one that is not the draft's own output
            let q = one_hot(&vec![0; r - 1], m.cfg.vocab())?;
            Ok((zeros(&[i32::try_from(r)? - 1], Dtype::U32)?, q))
        })
        .collect::<Result<Vec<_>>>()?;
    for _ in 0..steps {
        let mut streams: Vec<VerifyStream<'_>> = caches
            .iter_mut()
            .zip(&drafts)
            .zip(rows)
            .zip(picks.iter().cycle())
            .map(|(((cache, (drafts, q)), &r), pick)| VerifyStream {
                next_main: &next,
                drafts,
                biases: pick.biases,
                sampled: pick.sampled.then(|| SampledVerify {
                    q,
                    temperature: PARAMS.0,
                    top_p: PARAMS.1,
                    accept: &uniforms[..r - 1],
                    residual: 0.5,
                }),
                cache,
            })
            .collect();
        let outs = m.verify_batch(&mut streams, comm)?;
        drop(streams);
        let of = caches.iter_mut().zip(outs).zip(rows).zip(&drafts);
        for ((((cache, (out, stash)), &r), (drafts, _)), pick) in of.zip(picks.iter().cycle()) {
            let lps = match &out.lps {
                Some(lps) => lps.clone(),
                None => {
                    let targets = ops::slice(&out.packet, &[1], &[1 + i32::try_from(r)?], &[1])?;
                    target_lps(&out.logprobs, &targets)?
                }
            };
            async_eval(&[&out.packet, &lps, &out.taps, &out.anchor, &out.accepted])?;
            if pick.biases.is_empty() {
                async_eval(&[&top_row(&out.logprobs, r - 1)?])?;
            }
            if r > 1 && !pick.sampled {
                async_eval(&[&m.verify_fallback(&out, drafts)?])?;
            }
            m.rollback(cache, stash, 0)?;
        }
        async_eval(&caches.iter().flat_map(rows_of).collect::<Vec<_>>())?;
    }
    Ok(())
}

/// One draft pass of streams of `depths`, picked as `picks` (in turn), whose rings hold `ring` rows: after the read,
/// from `taps` committed rows, or prepared from the verify's `taps` rows. A sampled block as deep as the [`Rule`] of a
/// call of so many streams says also gets that rule's width.
#[allow(clippy::too_many_arguments)]
fn draft(
    d: &Draft,
    comm: &dyn Collective,
    ring: usize,
    depths: &[usize],
    taps: usize,
    after: bool,
    picks: &[Pick],
) -> Result<()> {
    let (rings, taps) = d.zeros(ring, taps)?;
    let mut rings = vec![rings; depths.len()];
    let (accepted, anchor) = (
        Array::from_slice(&[0i32], &[1]),
        Array::from_slice(&[0u32], &[1]),
    );
    let uniforms = vec![0.5f32; d.dc.dspark_block_size];
    let rule = Rule::of(depths.len());
    let streams = depths.iter().zip(picks.iter().cycle());
    let picks = streams.clone().map(|(&depth, p)| {
        let by = match p.listed {
            Some(rows) => DraftPick::Listed {
                temperature: PARAMS.0,
                top_p: PARAMS.1,
                uniforms: &uniforms,
                rows,
            },
            None => draft_pick(p.sampled.then_some(PARAMS), &uniforms),
        };
        (depth, p.biases, by)
    });
    let mut blocks: Vec<Option<DraftBlock>> = if after {
        let mut reqs: Vec<DraftReq<'_>> = rings
            .iter_mut()
            .zip(picks)
            .map(|(rings, (depth, biases, pick))| DraftReq {
                rings,
                taps: &taps,
                anchor: &anchor,
                depth,
                biases,
                pick,
            })
            .collect();
        let blocks = d.draft_batch(&mut reqs, comm)?;
        blocks.into_iter().map(Some).collect()
    } else {
        let reqs: Vec<PrepareReq<'_>> = rings
            .iter()
            .zip(picks)
            .map(|(rings, (depth, biases, pick))| PrepareReq {
                rings,
                taps: &taps,
                accepted: &accepted,
                anchor: &anchor,
                depth,
                biases,
                pick,
                keys: None,
            })
            .collect();
        d.prepare_batch(&reqs, comm)?
    };
    for (b, (&depth, p)) in blocks.iter_mut().zip(streams) {
        let Some(b) = b else { continue };
        if p.sampled && depth == rule.depth() {
            d.by_survival(b, &anchor, rule)?;
        }
        async_eval(&b.arrays())?;
    }
    async_eval(
        &rings
            .iter()
            .flat_map(|r| r.keys().iter().flatten())
            .collect::<Vec<_>>(),
    )
}

/// The graphs of the forms of the decode calls whose pipelines differ. The choice follows the row counts, the context
/// lengths and the picks, never a value.
fn calls(m: &Model, d: Option<&Draft>, comm: &dyn Collective, picks: Picks<'_>) -> Result<()> {
    // Plain: one stream at every context, and three steps in a row (a cache slot updates a buffer in place from its
    // third append on); two whose scores differ most in number, so that one's are padded; then 2 to 8 rows on filling,
    // full and top-k windows.
    for context in CONTEXTS {
        plain(m, comm, caches(m, &[context], 1)?, 1, picks)?;
    }
    plain(m, comm, caches(m, &[SHORT], 1)?, 3, picks)?;
    plain(m, comm, caches(m, &[600_000, 3_000], 2)?, 1, picks)?;
    for b in 2..=MAX_BATCH {
        plain(m, comm, caches(m, &[LONG, SHORT, 100], b)?, 1, picks)?;
    }
    let Some(d) = d else { return Ok(()) };
    let depth = d.dc.dspark_block_size;
    for pick in [GREEDY, BIASED, SAMPLED, SAMPLED_BIASED] {
        activate(m, comm, pick)?;
    }
    // Verify, one stream: every width without and with top-k selection, then twice, as the second starts with or without
    // a pending compressor row where the first did not; every pick; and two rows at every context, as the folded attention
    // of 2 to 5 rows depends on the selected rows, not on the block's. One row alone is a joined request's first call.
    for r in 1..=depth + 1 {
        verify(m, comm, caches(m, &[SHORT], 1)?, &[r], &[GREEDY], 1)?;
        verify(m, comm, caches(m, &[LONG], 1)?, &[r], &[SAMPLED], 2)?;
    }
    for r in [1, 2, depth + 1] {
        for pick in [BIASED, SAMPLED_BIASED] {
            verify(m, comm, caches(m, &[SHORT], 1)?, &[r], &[pick], 1)?;
        }
    }
    for context in CONTEXTS {
        verify(m, comm, caches(m, &[context], 1)?, &[2], &[SAMPLED], 1)?;
    }
    // Verify, several streams: every row count, on as few streams as hold it, with top-k selection, all sampled or half;
    // without; and streams whose candidates differ most in number, so that the rows of few are padded.
    for n in 2..=MAX_BATCH_ROWS {
        let streams = n.div_ceil(depth + 1).max(2);
        let caches = caches(m, &[LONG], streams)?;
        let picks = [SAMPLED, if n % 2 == 0 { GREEDY } else { SAMPLED }];
        verify(m, comm, caches, &split(n, streams), &picks, 1)?;
    }
    for n in [2, 5, 6] {
        let caches = caches(m, &[SHORT], 2)?;
        let picks = [BIASED, SAMPLED_BIASED];
        verify(m, comm, caches, &split(n, 2), &picks, 1)?;
    }
    for rows in [[1, 1], [1, depth + 1]] {
        let caches = caches(m, &[40_000, 3_000], 2)?;
        verify(m, comm, caches, &rows, &[SAMPLED], 1)?;
    }
    // A stream with top-k selection beside one without: the call joins their selected rows part by part.
    for rows in [[1, 1], [depth + 1, depth + 1]] {
        let caches = caches(m, &[SHORT, LONG], 2)?;
        verify(m, comm, caches, &rows, &[SAMPLED], 1)?;
    }
    // On the tensor unit: beside a stream that still fills its window, wo_a's operand comes from a pack.
    let filling = caches(m, &[SHORT, 100], 2)?;
    verify(m, comm, filling, &[depth + 1; 2], &[SAMPLED], 1)?;
    // More sampled streams than those take: the sampler's small inputs, of a value or two per stream, draft or row, are
    // of another type below 8 elements.
    for (streams, rows) in [(4, 4), (4, 6), (4, 9), (8, 8), (8, 10), (8, 16)] {
        let caches = caches(m, &[SHORT], streams)?;
        verify(m, comm, caches, &split(rows, streams), &[SAMPLED], 1)?;
    }
    // The draft, one stream: every depth on a filling window, on a full one, and where the keys (the ring, a new row
    // and the block) end on a multiple of 64, which MLX's products tell apart; from every number of tap rows, which a
    // prepared greedy block projects in classes.
    let full = m.cfg.window();
    for depth in 1..=depth {
        for ring in [1, 63 - depth, 127 - depth, full] {
            draft(d, comm, ring, &[depth], 1, true, &[SAMPLED])?;
        }
    }
    for taps in 1..=depth + 1 {
        for depth in [1, depth] {
            draft(d, comm, full, &[depth], taps, true, &[GREEDY])?;
            for pick in [BIASED, SAMPLED_BIASED] {
                draft(d, comm, full, &[depth], taps, false, &[pick])?;
            }
        }
    }
    // From the shortlist, with either head, on the stages above.
    if d.shortlist().is_some() {
        for rows in [Rows::List, Rows::Vocabulary] {
            draft(d, comm, full, &[survival::DEPTH], 1, true, &[listed(rows)])?;
        }
    }
    // Several streams: every row count, on as few streams as hold it; few rows on many, as the Markov head runs on one
    // row of each; and only sampled requests.
    for n in 2..=MAX_BATCH * depth {
        let depths = split(n, n.div_ceil(depth).max(2));
        draft(d, comm, full, &depths, 1, false, &[SAMPLED, GREEDY])?;
    }
    for streams in 2..=MAX_BATCH {
        let depths = vec![1; streams];
        draft(d, comm, full, &depths, 1, false, &[SAMPLED, BIASED])?;
        let depths = vec![GROUP_DEPTH; streams];
        draft(d, comm, full, &depths, 1, false, &[SAMPLED])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dspark::tests::draft;
    use crate::dspark::verify::tests::{assert_bits, assert_cache_eq, model};
    use crate::fixtures::server_picks;
    use crate::kernels::dspark_verify::native::tests::{CALLED, On};
    use crate::kernels::dspark_verify::native_head::tests::OnDraft;

    /// The load step leaves nothing behind: a call after it gives the bits and the cache it gave before, the caller's
    /// cache and tables are not touched, and no lazy array is kept (the kernels' constants are computed).
    #[test]
    fn the_load_step_changes_no_call() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let d = draft(&m);
        // the test model holds the whole head
        let comm = Identity::new(0, 1);
        let start = cache(&m, SHORT).unwrap();
        let retained = || -> Vec<(usize, usize)> {
            let of = |t: &leo_tp::engram::EngramRows| (t.retained_hits(), t.retained_bytes());
            m.engram.tables.iter().map(of).collect()
        };
        let call = || {
            let mut cache = start.clone();
            let token = Array::from_slice(&[7u32], &[1]);
            let (logits, taps) = m.decode_lazy_taps(&token, &mut cache, &comm).unwrap();
            leo_mlx::eval(&[&logits.0, &taps]).unwrap();
            let drafts = Array::from_slice(&[11u32, 13], &[2]);
            let (out, _) = m.verify(&token, &drafts, &[], &mut cache, &comm).unwrap();
            leo_mlx::eval(&[&out.packet, &out.logprobs]).unwrap();
            // a prefill of a cold prompt and one after a hit, as the rank the weights were cut for
            let rank = Identity::new(m.rank, m.size);
            let ids: Vec<u32> = (0..2_100).map(|i| 7 * i % 5_000).collect();
            let mut cold = m.new_cache();
            let cold_taps = m.prefill_taps(&ids[..90], &mut cold, &rank).unwrap();
            let mut hit = prefill::restored(&m, 2_048).unwrap();
            let hit_taps = m.prefill_replay(&ids, &mut hit, &rank, true, false);
            let [cold_taps, hit_taps] =
                [cold_taps, hit_taps.unwrap().taps].map(|t| t.last().unwrap().1.clone());
            let arrays = [
                logits.0,
                taps,
                out.packet,
                out.logprobs,
                cold_taps,
                hit_taps,
            ];
            (arrays, [cache, cold, hit])
        };
        let before = call();
        let staged = m.prefill.engram.stager().counters().jobs;
        let (held, active) = (retained(), leo_mlx::memory::active());
        build(&m, Some(&d), Identity::new(0, 1), &server_picks).unwrap();
        assert_eq!(
            retained(),
            held,
            "Engram rows read or kept by the load step"
        );
        assert_eq!(
            m.prefill.engram.stager().counters().jobs,
            staged,
            "Engram reads staged"
        );
        let grown = leo_mlx::memory::active().saturating_sub(active);
        assert!(grown < 1 << 20, "{grown} bytes of arrays kept");
        let after = call();
        let names = ["logits", "taps", "packet", "rows", "cold taps", "hit taps"];
        for (what, (a, b)) in names.iter().zip(after.0.iter().zip(&before.0)) {
            assert_bits(what, a, b);
        }
        let names = ["decode cache", "cold cache", "hit cache"];
        for (what, (a, b)) in names.iter().zip(after.1.iter().zip(&before.1)) {
            assert_cache_eq(what, a, b);
        }
    }

    /// Engram's two kernels on the tensor unit and the index queries' are on the list, one pipeline each for every row
    /// count: Engram's operand, and their products beside those of `wq_a` + `wkv` and `wo_b`. The shared expert's two
    /// kernels have two each, one per tile set, and its operand a pack of its own beside `wo_a`'s. The list takes every
    /// kernel called while it is collected.
    #[test]
    fn the_tensor_units_products_are_built_ahead() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let _native = On::new(&m);
        let d = draft(&m);
        CALLED.take();
        let list = pipelines(&m, Some(&d), Identity::new(0, 1), &server_picks).unwrap();
        let called = CALLED.take();
        assert!(list.len() >= called.len());
        let listed = |kernel| called.iter().filter(|c| c.0 == kernel).count();
        assert_eq!(listed("leo_native_engram_rows"), 1);
        assert_eq!(listed("leo_native_sums"), 4);
        let query = |c: &&(String, String)| {
            c.0 == "leo_native_sums" && c.1.contains("4096") && c.1.contains("1280")
        };
        assert_eq!(called.iter().filter(query).count(), 1);
        assert_eq!(listed("leo_native_shared_up"), 2);
        assert_eq!(listed("leo_native_shared_down"), 2);
        assert_eq!(listed("leo_native_pack"), 2);
    }

    /// What the load step costs: the graphs, then its kernels from the system's shader cache and, under names no cache
    /// holds, compiled anew by MLX one by one and by [`THREADS`] threads ahead of it.
    #[test]
    #[ignore = "check-long: a measurement of the load step with a filled and an empty shader cache"]
    fn load_cost() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let mut d = OnDraft::new(draft(&m), false);
        let on = m.qualify_tensor_unit(Some(&mut d), &Identity::new(0, 1));
        println!("tensor unit: {}", on.unwrap());
        let comm = || Identity::new(0, 1);
        for (what, d) in [("plain", None), ("speculative", Some(&*d))] {
            for pass in 0..3 {
                leo_mlx::memory::reset_peak();
                let before = leo_mlx::memory::active();
                let built = build(&m, d, comm(), &server_picks).unwrap();
                let peak = (leo_mlx::memory::peak() - before) as f64 / 1e6;
                println!("{what} {pass}: {built:?}, peak {peak:.0} MB over the model");
            }
        }
        let list = pipelines(&m, Some(&d), comm(), &server_picks).unwrap();
        let now = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let kernels = list.len();
        for threads in [0, 2, 4, 8] {
            let new = list.renamed(&format!("_{now}_{threads}"));
            let took = new.build(threads).unwrap();
            println!("empty, {threads} threads: {kernels} kernels, {took:?}");
            assert!(threads == 0 || took.mlx_ms * 10.0 < took.compile_ms);
        }
    }
}
