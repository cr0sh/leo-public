//! The batched draft pass against the single-stream draft, bit for bit, on the test draft (rank 1 of 2) with the
//! reduced target's embedding and whole head: rings primed with random taps at different offsets, random verify
//! taps, ragged depths, greedy and sampled picks with per-request biases, rings that cannot take a prepared block.
//! Each batched pass also counts its collectives: two sums per stage and one gather, whatever the stream count.

mod one_stream;

use std::sync::MutexGuard;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use leo_mlx::eval;
use leo_tp::{Identity, WindowCtx};

use super::*;
use crate::dspark::draft::{Rings, first_rows};
use crate::kernels::dspark_draft::tests::compare;
use crate::kernels::dspark_verify::ffn::MoePath;
use crate::probe::Rng;

/// The test draft with the reduced target's embedding and whole head, rank 1 of 2: the one `dspark::tests` loads.
fn draft() -> MutexGuard<'static, Draft> {
    crate::dspark::tests::draft(&crate::dspark::verify::tests::model())
}

/// `Identity::new(0, 1)` counting its sums and gathers.
struct Counting {
    inner: Identity,
    sums: AtomicUsize,
    gathers: AtomicUsize,
}

impl Counting {
    fn new() -> Self {
        Self {
            inner: Identity::new(0, 1),
            sums: AtomicUsize::new(0),
            gathers: AtomicUsize::new(0),
        }
    }

    fn take(&self) -> (usize, usize) {
        (
            self.sums.swap(0, Ordering::Relaxed),
            self.gathers.swap(0, Ordering::Relaxed),
        )
    }
}

impl Collective for Counting {
    fn rank(&self) -> usize {
        self.inner.rank()
    }
    fn size(&self) -> usize {
        self.inner.size()
    }
    fn sum_partial(&self, x: &Array) -> Result<Array> {
        self.sums.fetch_add(1, Ordering::Relaxed);
        self.inner.sum_partial(x)
    }
    fn all_sum(&self, x: &Array) -> Result<Array> {
        self.inner.all_sum(x)
    }
    fn all_gather(&self, x: &Array) -> Result<Array> {
        self.gathers.fetch_add(1, Ordering::Relaxed);
        self.inner.all_gather(x)
    }
    fn window(&self) -> WindowCtx {
        self.inner.window()
    }
    fn check(&self) -> Result<()> {
        self.inner.check()
    }
    fn exchanges(&self) -> bool {
        false
    }
}

/// The reduced model's EOS, biased as the references bias it.
const EOS_BIAS: [(u32, f32); 1] = [(1, -100.0)];

/// One stream: its rings, verify taps [1, R, 3 · dim], accepted count, anchor and sampling.
struct Stream {
    rings: Rings,
    taps: Array,
    accepted: Array,
    m: usize,
    anchor: Array,
    depth: usize,
    sampled: bool,
    biased: bool,
    uniforms: Vec<f32>,
}

impl Stream {
    fn pick(&self) -> DraftPick<'_> {
        match self.sampled {
            false => DraftPick::Greedy,
            true => DraftPick::Sampled {
                temperature: 0.8,
                top_p: 0.9,
                uniforms: &self.uniforms,
            },
        }
    }

    fn biases(&self) -> &[(u32, f32)] {
        if self.biased { &EOS_BIAS } else { &[] }
    }

    /// The committed rows' taps of the after-read path: the first m + 1 verify rows.
    fn committed(&self) -> Array {
        first_rows(&self.taps, self.m + 1).unwrap()
    }
}

/// A stream's shape: depth, verify rows R, accepted m < R, sampled, biased, and the rings' primed rows (fewer than
/// the window: not full).
#[derive(Clone, Copy)]
struct Spec {
    depth: usize,
    r: usize,
    m: usize,
    sampled: bool,
    biased: bool,
    primed: usize,
}

const fn spec(depth: usize, r: usize, m: usize) -> Spec {
    Spec {
        depth,
        r,
        m,
        sampled: false,
        biased: false,
        primed: 0,
    }
}

impl Spec {
    const fn sampled(mut self) -> Self {
        self.sampled = true;
        self
    }
    const fn biased(mut self) -> Self {
        self.biased = true;
        self
    }
    const fn primed(mut self, rows: usize) -> Self {
        self.primed = rows;
        self
    }
}

/// Streams of `specs`, seeded by `seed`: rings primed with 130 + 3 i random tap rows (full, at different offsets)
/// unless the spec says fewer.
fn streams(d: &Draft, seed: u64, specs: &[Spec]) -> Vec<Stream> {
    let width = d.main_proj.weight.shape()[1] * 4;
    let vocab = d.embed.shape()[0] as u32;
    specs
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let mut rng = Rng::new(seed * 1000 + i as u64 + 1);
            let primed = match s.primed {
                0 => 130 + 3 * i,
                n => n,
            };
            let mut rings = d.rings();
            let prompt = rng.bf16_array(&[1, primed as i32, width], 1.0).unwrap();
            d.prime(&mut rings, &prompt, 0).unwrap();
            let taps = rng.bf16_array(&[1, s.r as i32, width], 1.0).unwrap();
            let anchor = (seed as u32 * 7919 + 104_729 * i as u32 + 17) % vocab;
            let uniforms = (0..d.dc.dspark_block_size)
                .map(|j| ((j as f32 + 1.0) * 0.2371 + i as f32 * 0.0713 + 0.13).fract())
                .collect();
            let st = Stream {
                rings,
                accepted: Array::from_slice(&[s.m as i32], &[1]),
                taps,
                m: s.m,
                anchor: Array::from_slice(&[anchor], &[1]),
                depth: s.depth,
                sampled: s.sampled,
                biased: s.biased,
                uniforms,
            };
            let mut refs: Vec<&Array> = vec![&st.taps];
            refs.extend(st.rings.keys.iter().flatten());
            eval(&refs).unwrap();
            st
        })
        .collect()
}

fn prepare_reqs(ss: &[Stream]) -> Vec<PrepareReq<'_>> {
    ss.iter()
        .map(|s| PrepareReq {
            rings: &s.rings,
            taps: &s.taps,
            accepted: &s.accepted,
            anchor: &s.anchor,
            depth: s.depth,
            biases: s.biases(),
            pick: s.pick(),
            keys: None,
        })
        .collect()
}

/// Every array of a block (its consumers' and the logits and stage outputs).
fn arrays(b: &DraftBlock) -> Vec<&Array> {
    let mut v = b.arrays();
    v.push(&b.logits);
    v.extend(b.stages.iter().flat_map(|(h, p)| [h, p]));
    v
}

fn same(what: &str, got: &Array, want: &Array) {
    let c = compare(got, want);
    assert!(
        c.differing == 0,
        "{what}: {} of {} values differ (max abs {:.3e})",
        c.differing,
        c.n,
        c.max_abs
    );
}

fn same_opt(what: &str, got: &Option<Array>, want: &Option<Array>) {
    match (got, want) {
        (Some(g), Some(w)) => same(what, g, w),
        (None, None) => {}
        _ => panic!("{what}: present in one block only"),
    }
}

/// Every output of two blocks, bit for bit.
fn same_block(what: &str, got: &DraftBlock, want: &DraftBlock) {
    same(&format!("{what} drafts"), &got.drafts, &want.drafts);
    assert_eq!(got.lps.len(), want.lps.len(), "{what} lps");
    for (j, (g, w)) in got.lps.iter().zip(&want.lps).enumerate() {
        same(&format!("{what} lp {j}"), g, w);
    }
    same_opt(&format!("{what} keep"), &got.keep, &want.keep);
    same_opt(&format!("{what} conf"), &got.conf, &want.conf);
    same_opt(&format!("{what} probs"), &got.probs, &want.probs);
    same(&format!("{what} logits"), &got.logits, &want.logits);
    assert_eq!(got.stages.len(), want.stages.len(), "{what} stages");
    for (s, ((gh, gp), (wh, wp))) in got.stages.iter().zip(&want.stages).enumerate() {
        same(&format!("{what} stage {s} h"), gh, wh);
        same(&format!("{what} stage {s} pre"), gp, wp);
    }
    match (&got.rings, &want.rings) {
        (Some((gk, go)), Some((wk, wo))) => {
            assert_eq!(go, wo, "{what} prepared offset");
            for (s, (g, w)) in gk.iter().zip(wk).enumerate() {
                same(&format!("{what} prepared ring {s}"), g, w);
            }
        }
        (None, None) => {}
        _ => panic!("{what}: prepared rings in one block only"),
    }
}

fn same_rings(what: &str, got: &Rings, want: &Rings) {
    assert_eq!(got.offset, want.offset, "{what} ring offset");
    for (s, (g, w)) in got.keys.iter().zip(&want.keys).enumerate() {
        same(
            &format!("{what} ring {s}"),
            g.as_ref().unwrap(),
            w.as_ref().unwrap(),
        );
    }
}

/// Relative L2 of `got` against `want` (same shape), over f32 values.
fn rel(got: &Array, want: &Array) -> f64 {
    assert_eq!(got.shape(), want.shape(), "compared shapes");
    let f = |a: &Array| ops::astype(a, Dtype::F32).unwrap().to_vec::<f32>().unwrap();
    crate::kernels::attn::tests::rel_l2(&f(got), &f(want))
}

/// The largest relative L2 [`close_block`] allows between a stream's block at B >= 2 and its single-stream block where
/// the merged rounding enters: the first stage's h and pre and the prepared ring keys.
const CLOSE_FIRST: f64 = 0.05;
/// The largest relative L2 [`close_block`] allows for the later stages and the logits. The fp8 act-quant between the
/// projections turns a rounding difference into a bucket step of that element, and a moved MoE route (top 3 of 128) into
/// a different expert, so the gap grows over the three stages, most on the test's random taps and target embedding;
/// a row of another stream would be about 1.4.
const CLOSE_LAST: f64 = 1.0;

/// A stream's block of a pass of several streams against its single-stream block: the same formula, only the rounding
/// of the merged ops changing, so the first stage and the prepared ring keys within [`CLOSE_FIRST`] (relative L2) and
/// the later stages and logits within [`CLOSE_LAST`]; the drafts counted. Prints a `CLOSE` line. Returns (equal
/// drafts, drafts).
fn close_block(what: &str, got: &DraftBlock, want: &DraftBlock) -> (usize, usize) {
    let check = |name: &str, g: &Array, w: &Array, bound: f64| -> f64 {
        let r = rel(g, w);
        assert!(
            r <= bound,
            "{what} {name}: relative L2 {r:.3e}, at most {bound}"
        );
        r
    };
    let mut stages = vec![];
    for (s, ((gh, gp), (wh, wp))) in got.stages.iter().zip(&want.stages).enumerate() {
        let bound = if s == 0 { CLOSE_FIRST } else { CLOSE_LAST };
        let h = check(&format!("stage {s} h"), gh, wh, bound);
        check(&format!("stage {s} pre"), gp, wp, bound);
        stages.push(format!("{h:.1e}"));
    }
    let logits = check("logits", &got.logits, &want.logits, CLOSE_LAST);
    let mut ring = 0.0f64;
    if let (Some((gk, go)), Some((wk, wo))) = (&got.rings, &want.rings) {
        assert_eq!(go, wo, "{what} prepared offset");
        for (s, (g, w)) in gk.iter().zip(wk).enumerate() {
            ring = ring.max(check(&format!("prepared ring {s}"), g, w, CLOSE_FIRST));
        }
    }
    assert_eq!(got.drafts.shape(), want.drafts.shape(), "{what} drafts");
    let (g, w) = (
        got.drafts.to_vec::<u32>().unwrap(),
        want.drafts.to_vec::<u32>().unwrap(),
    );
    let equal = g.iter().zip(&w).filter(|(a, b)| a == b).count();
    eprintln!(
        "CLOSE {what}: relative L2 h by stage [{}], logits {logits:.1e}, prepared rings {ring:.1e}; drafts {equal} of {} equal",
        stages.join(", "),
        w.len()
    );
    (equal, w.len())
}

/// The prepared cases: (name, specs).
fn prepare_cases() -> Vec<(&'static str, Vec<Spec>)> {
    let d5 = |n: usize| (0..n).map(|i| spec(5, 6, i % 6)).collect::<Vec<_>>();
    vec![
        ("B=1", d5(1)),
        ("B=2", d5(2)),
        (
            "B=3, R 6/4/2",
            vec![spec(5, 6, 5), spec(5, 4, 1), spec(5, 2, 0)],
        ),
        ("B=6, accepted 0..5", d5(6)),
        (
            "ragged 5,5,1,5,1,4, mixed picks, a ring not full",
            vec![
                spec(5, 6, 2).biased(),
                spec(5, 3, 2).sampled(),
                spec(1, 2, 0),
                spec(5, 5, 4).sampled().biased(),
                spec(1, 6, 5).primed(60),
                spec(4, 6, 0),
            ],
        ),
        (
            "depths 1..5 sampled",
            (1..=5).map(|d| spec(d, 6, d - 1).sampled()).collect(),
        ),
        (
            "B=2, one ring not full: a single-stream pass",
            vec![spec(5, 6, 2), spec(5, 6, 4).primed(60)],
        ),
        ("B=8, 40 rows", d5(8)),
    ]
}

/// The rows kernels up to 2 rows; expert-grouped from 3 rows on. The separate calls that one stream's fused pass is
/// compared with (`one_stream`) stay on the rows kernels.
#[test]
fn moe_path_by_rows() {
    for rows in 1..=40 {
        let want = match rows >= 3 {
            true => MoePath::GroupedRows,
            false => MoePath::Rows,
        };
        assert_eq!(moe_path(rows), want, "{rows} rows");
        let separate = draft_stage::with_composed(|| moe_path(rows));
        assert_eq!(separate, MoePath::Rows, "{rows} rows, separate calls");
    }
}

/// The kernels for a few rows serve 2 to 5 rows of one stream: not one row, which has folds, not several streams, whose
/// calls merge (up to 5 rows in all often to the same bits, so comparing outputs would not show it), and not the separate
/// calls that one stream's pass is compared with.
#[test]
fn few_rows_of_one_stream() {
    for streams in 1..=8 {
        for rows in 1..=40 {
            let want = streams == 1 && (2..=5).contains(&rows);
            assert_eq!(
                few_rows(streams, rows),
                want,
                "{streams} streams, {rows} rows"
            );
            let separate = draft_stage::with_composed(|| few_rows(streams, rows));
            assert!(!separate, "{streams} streams, {rows} rows, separate calls");
        }
    }
}

/// `prepare_batch` entry i is `prepare_with` of request i, with 6 sums and 1 gather per pass; rings that are not full
/// give None. A pass of one stream (one request, or one whose rings can take a block) is it bit for bit; a pass of
/// several within rounding ([`close_block`]), with at least 75 % of the greedy drafts equal (a sampled draft is redrawn
/// from a q the rounding moved; `batched_sampled_drafts_follow_q` checks its distribution).
#[test]
fn prepare_batch_matches_prepare_with() {
    let _g = leo_mlx::test::gpu_lock();
    let d = draft();
    let one = Identity::new(0, 1);
    let counting = Counting::new();
    for (seed, (name, specs)) in prepare_cases().into_iter().enumerate() {
        let ss = streams(&d, seed as u64, &specs);
        let reqs = prepare_reqs(&ss);
        let want: Vec<Option<DraftBlock>> = reqs
            .iter()
            .map(|q| {
                d.prepare_with(
                    q.rings, q.taps, q.accepted, q.anchor, q.depth, q.biases, q.pick, &one,
                )
                .unwrap()
            })
            .collect();
        let got = d.prepare_batch(&reqs, &counting).unwrap();
        assert_eq!(
            counting.take(),
            (2 * d.stages.len(), 1),
            "{name}: sums and gathers"
        );
        let mut all: Vec<&Array> = vec![];
        for b in got.iter().chain(&want).flatten() {
            all.extend(arrays(b));
        }
        eval(&all).unwrap();
        assert_eq!(got.len(), specs.len(), "{name}");
        let streams = want.iter().flatten().count();
        let mut drafts = (0, 0);
        for (i, ((g, w), s)) in got.iter().zip(&want).zip(&specs).enumerate() {
            let what = format!("{name}, stream {i}");
            match (g, w) {
                (Some(g), Some(w)) if streams == 1 => same_block(&what, g, w),
                (Some(g), Some(w)) => {
                    let (e, n) = close_block(&what, g, w);
                    if !s.sampled {
                        drafts = (drafts.0 + e, drafts.1 + n);
                    }
                }
                (None, None) => assert!(s.primed > 0, "{what}: None"),
                _ => panic!("{what}: prepared in one call only"),
            }
        }
        assert!(
            4 * drafts.0 >= 3 * drafts.1,
            "{name}: drafts equal {drafts:?}"
        );
    }
}

/// `draft_batch` entry i is `draft_with` of request i, and so are the rings it appended to (a ring still filling,
/// ragged depths, mixed picks): bit for bit with one stream, within rounding with several ([`close_block`], the
/// appended ring keys within [`CLOSE_FIRST`]), with at least 75 % of the greedy drafts equal.
#[test]
fn draft_batch_matches_draft_with() {
    let _g = leo_mlx::test::gpu_lock();
    let d = draft();
    let one = Identity::new(0, 1);
    let counting = Counting::new();
    let cases: Vec<(&str, Vec<Spec>)> = vec![
        ("B=1", vec![spec(5, 6, 3)]),
        (
            "B=6, m 0..5",
            (0..6).map(|i| spec(5, 6, i)).collect::<Vec<_>>(),
        ),
        (
            "ragged 1..5, mixed picks, a filling ring",
            vec![
                spec(1, 6, 0).sampled(),
                spec(2, 6, 5).biased(),
                spec(3, 6, 1).primed(40),
                spec(4, 6, 4).sampled().biased(),
                spec(5, 6, 2),
                spec(5, 6, 3).sampled(),
            ],
        ),
    ];
    for (seed, (name, specs)) in cases.into_iter().enumerate() {
        let ss = streams(&d, 100 + seed as u64, &specs);
        let committed: Vec<Array> = ss.iter().map(Stream::committed).collect();
        let mut want_rings: Vec<Rings> = ss.iter().map(|s| s.rings.clone()).collect();
        let want: Vec<DraftBlock> = ss
            .iter()
            .zip(&mut want_rings)
            .zip(&committed)
            .map(|((s, rings), taps)| {
                d.draft_with(rings, taps, &s.anchor, s.depth, s.biases(), s.pick(), &one)
                    .unwrap()
            })
            .collect();
        let mut got_rings: Vec<Rings> = ss.iter().map(|s| s.rings.clone()).collect();
        let mut reqs: Vec<DraftReq<'_>> = ss
            .iter()
            .zip(&mut got_rings)
            .zip(&committed)
            .map(|((s, rings), taps)| DraftReq {
                rings,
                taps,
                anchor: &s.anchor,
                depth: s.depth,
                biases: s.biases(),
                pick: s.pick(),
            })
            .collect();
        let got = d.draft_batch(&mut reqs, &counting).unwrap();
        drop(reqs);
        assert_eq!(
            counting.take(),
            (2 * d.stages.len(), 1),
            "{name}: sums and gathers"
        );
        let mut all: Vec<&Array> = got.iter().chain(&want).flat_map(arrays).collect();
        for r in got_rings.iter().chain(&want_rings) {
            all.extend(r.keys.iter().flatten());
        }
        eval(&all).unwrap();
        let mut drafts = (0, 0);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let what = format!("{name}, stream {i}");
            if specs.len() == 1 {
                same_block(&what, g, w);
                same_rings(&what, &got_rings[i], &want_rings[i]);
                continue;
            }
            let (e, n) = close_block(&what, g, w);
            if !specs[i].sampled {
                drafts = (drafts.0 + e, drafts.1 + n);
            }
            assert_eq!(
                got_rings[i].offset, want_rings[i].offset,
                "{what} ring offset"
            );
            for (s, (g, w)) in got_rings[i]
                .keys
                .iter()
                .zip(&want_rings[i].keys)
                .enumerate()
            {
                let r = rel(g.as_ref().unwrap(), w.as_ref().unwrap());
                assert!(r <= CLOSE_FIRST, "{what} ring {s}: relative L2 {r:.3e}");
            }
        }
        assert!(
            4 * drafts.0 >= 3 * drafts.1,
            "{name}: drafts equal {drafts:?}"
        );
    }
}

/// Speculative sampling stays lossless with the merged pass: a sampled stream's draft at row j is drawn from the q_j
/// its block reports (`DraftBlock::probs`, what the accept rule reads), whatever companions the pass merges. One
/// prepared pass of three sampled streams (depths 5, 3 and 2, T 0.25 and 0.7) and a greedy one, repeated with
/// fresh uniforms. Each draft's randomized probability integral transform under its reported row,
/// U = F(x-) + v q(x) (F the cumulative mass in index order, v the test's own uniform), is uniform on [0, 1) iff the
/// draft is distributed as q: chi-square over 20 equal bins at alpha = 1e-3. Controls: the same transform under the
/// row's q with the next stream's draft (a draft from another distribution) must fail; q_0 does not depend on the
/// uniforms (equal in every pass) and is the single-stream q_0 within rounding.
#[test]
fn batched_sampled_drafts_follow_q() {
    // Ten draws per pass: 80 passes give 40 expected per bin. The long
    // sweep uses all 160 passes with the same bins, control and threshold.
    sampled_drafts(80);
}

#[test]
#[ignore = "check-long: full 160 passes of the draft probability-integral transform"]
fn batched_sampled_drafts_follow_q_long() {
    sampled_drafts(160);
}

fn sampled_drafts(passes: usize) {
    use crate::dspark::sample::tests::chi2_sf;

    const BINS: usize = 20;
    let _g = leo_mlx::test::gpu_lock();
    let d = draft();
    let one = Identity::new(0, 1);
    let specs = [
        spec(5, 6, 2).sampled(),
        spec(3, 4, 1).sampled(),
        spec(5, 6, 0),
        spec(2, 6, 5).sampled(),
    ];
    let ss = streams(&d, 300, &specs);
    let temps = [0.25f32, 0.7, 1.0, 0.25];
    // the test's own uniforms on (0, 1): xorshift64, 24 bits
    let mut state = 0x5eed_0301u64;
    let mut uniform = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f64 + 0.5) / f64::from(1u32 << 24)
    };
    let (mut pit, mut control) = (vec![0usize; BINS], vec![0usize; BINS]);
    let mut q0: Vec<Option<Vec<f32>>> = vec![None; specs.len()];
    let bin = |u: f64| ((u * BINS as f64) as usize).min(BINS - 1);
    for pass in 0..passes {
        let us: Vec<Vec<f32>> = ss
            .iter()
            .map(|s| (0..s.depth).map(|_| uniform() as f32).collect())
            .collect();
        let reqs: Vec<PrepareReq<'_>> = ss
            .iter()
            .zip(&us)
            .zip(temps)
            .map(|((s, u), temperature)| PrepareReq {
                pick: match s.sampled {
                    true => DraftPick::Sampled {
                        temperature,
                        top_p: 0.95,
                        uniforms: u,
                    },
                    false => DraftPick::Greedy,
                },
                ..prepare_reqs(std::slice::from_ref(s))[0]
            })
            .collect();
        let got = d.prepare_batch(&reqs, &one).unwrap();
        let blocks: Vec<&DraftBlock> = got.iter().map(|b| b.as_ref().unwrap()).collect();
        if pass == 0 {
            // q_0 of the merged pass against the single-stream pass, within rounding
            for (i, q) in reqs.iter().enumerate().filter(|(i, _)| specs[*i].sampled) {
                let alone = d
                    .prepare_with(
                        q.rings, q.taps, q.accepted, q.anchor, q.depth, q.biases, q.pick, &one,
                    )
                    .unwrap()
                    .unwrap();
                let row0 = |b: &DraftBlock| rows(b.probs.as_ref().unwrap(), 0, 1).unwrap();
                let r = rel(&row0(blocks[i]), &row0(&alone));
                eprintln!(
                    "DIST stream {i}: q_0 relative L2 against the single-stream pass {r:.2e}"
                );
                assert!(r <= CLOSE_LAST, "stream {i}: q_0 relative L2 {r:.3e}");
            }
        }
        let sampled: Vec<usize> = (0..specs.len()).filter(|&i| specs[i].sampled).collect();
        let drafts: Vec<Vec<u32>> = blocks
            .iter()
            .map(|b| b.drafts.to_vec::<u32>().unwrap())
            .collect();
        for (k, &i) in sampled.iter().enumerate() {
            let q = blocks[i].probs.as_ref().unwrap().to_vec::<f32>().unwrap();
            let v = q.len() / specs[i].depth;
            let other = sampled[(k + 1) % sampled.len()];
            for j in 0..specs[i].depth {
                let row = &q[j * v..(j + 1) * v];
                let total: f64 = row.iter().map(|&p| f64::from(p)).sum();
                let transform = |x: usize, u: f64| {
                    let before: f64 = row[..x].iter().map(|&p| f64::from(p)).sum();
                    (before + u * f64::from(row[x])) / total
                };
                if j == 0 {
                    match &q0[i] {
                        None => q0[i] = Some(row.to_vec()),
                        Some(first) => assert!(first[..] == row[..], "stream {i}: q_0 changed"),
                    }
                }
                pit[bin(transform(drafts[i][j] as usize, uniform()))] += 1;
                let x = drafts[other][j.min(specs[other].depth - 1)] as usize;
                control[bin(transform(x, uniform()))] += 1;
            }
        }
    }
    let chi = |counts: &[usize]| {
        let n: usize = counts.iter().sum();
        let e = n as f64 / BINS as f64;
        let x: f64 = counts.iter().map(|&c| (c as f64 - e).powi(2) / e).sum();
        (x, chi2_sf(x, BINS - 1), n)
    };
    let ((x, p, n), (xc, pc, _)) = (chi(&pit), chi(&control));
    eprintln!("DIST {n} drafts: chi2 {x:.1} (p {p:.3}); control chi2 {xc:.1} (p {pc:.2e})");
    assert!(
        p >= 1e-3,
        "drafts are not distributed as their q: chi2 {x:.1}, p {p:.2e}"
    );
    assert!(pc < 1e-3, "the control passed: chi2 {xc:.1}, p {pc:.2e}");
}
/// One-Mac timing of the prepared draft at depth 5 (greedy, R = 6), B streams one pass each as a cycle queues
/// them against one batched pass: the best of 5 alternating reps of build + eval, printed as `TIMING` lines. The
/// head is cut to half the vocabulary, as one rank of two projects it (identity sums and gather: no transport). The
/// outputs are compared too: bit for bit at B = 1, within rounding from B = 2 ([`close_block`]).
#[test]
#[ignore = "check-long: one-Mac timing of the serial and batched draft passes"]
fn batched_draft_timing() {
    let _g = leo_mlx::test::gpu_lock();
    let mut d = draft();
    let whole = d.head.clone();
    let v = whole.shape()[0];
    d.head = ops::contiguous(&rows(&whole, 0, v / 2).unwrap()).unwrap();
    eval(&[&d.head]).unwrap();
    // rank 0 of 2: the gather joins this half with zeros for the other
    let one = Identity::new(0, 2);
    for b in [1usize, 2, 3, 4, 6, 8] {
        let specs: Vec<Spec> = (0..b).map(|i| spec(5, 6, (2 + 3 * i) % 6)).collect();
        let ss = streams(&d, 200 + b as u64, &specs);
        let reqs = prepare_reqs(&ss);
        let serial = || -> Vec<DraftBlock> {
            reqs.iter()
                .map(|q| {
                    d.prepare_with(
                        q.rings, q.taps, q.accepted, q.anchor, q.depth, q.biases, q.pick, &one,
                    )
                    .unwrap()
                    .unwrap()
                })
                .collect()
        };
        let batched = || -> Vec<DraftBlock> {
            d.prepare_batch(&reqs, &one)
                .unwrap()
                .into_iter()
                .map(Option::unwrap)
                .collect()
        };
        // (build + eval wall, build wall) in ms
        let run = |f: &dyn Fn() -> Vec<DraftBlock>| -> ((f64, f64), Vec<DraftBlock>) {
            let t = Instant::now();
            let blocks = f();
            let built = t.elapsed().as_secs_f64() * 1e3;
            eval(&blocks.iter().flat_map(arrays).collect::<Vec<_>>()).unwrap();
            ((t.elapsed().as_secs_f64() * 1e3, built), blocks)
        };
        let (mut ts, mut tb) = (vec![], vec![]);
        for rep in 0..7 {
            let (s, sb) = run(&serial);
            let (t, bb) = run(&batched);
            if rep >= 2 {
                ts.push(s);
                tb.push(t);
            }
            if rep == 0 {
                for (i, (g, w)) in bb.iter().zip(&sb).enumerate() {
                    let what = format!("B={b}, stream {i}");
                    match b {
                        1 => same_block(&what, g, w),
                        _ => _ = close_block(&what, g, w),
                    }
                }
            }
        }
        let best = |v: &[(f64, f64)]| {
            v.iter()
                .copied()
                .fold((f64::MAX, 0.0), |a, x| if x.0 < a.0 { x } else { a })
        };
        let ((s, sb), (t, tb)) = (best(&ts), best(&tb));
        eprintln!(
            "TIMING draft d5 B={b}: serial {s:.2} ms (build {sb:.2}), batched {t:.2} ms (build {tb:.2})"
        );
    }
    d.head = whole;
}

/// One-Mac breakdown of the batched prepared draft at B = 6, depth 5 (greedy, R = 6, half head, identity sums and
/// gather): the whole pass (best of 7), and each piece alone on the pass's own materialized inputs, ten copies in
/// one evaluation (best of 5, minus an empty evaluation, over ten), against the per-stream calls where they differ;
/// and the distinct routed experts per stage. Printed as `BREAKDOWN` lines.
#[test]
#[ignore = "check-long: one-Mac breakdown of the batched draft pass"]
fn batched_draft_breakdown() {
    use crate::kernels::dspark_draft::tests::time_ms;
    let _g = leo_mlx::test::gpu_lock();
    let mut d = draft();
    let whole = d.head.clone();
    let v = whole.shape()[0];
    d.head = ops::contiguous(&rows(&whole, 0, v / 2).unwrap()).unwrap();
    eval(&[&d.head]).unwrap();
    let one = Identity::new(0, 2);
    let (a0, b0) = (scalar_f32(1.0), scalar_f32(2.0));
    let floor = time_ms(7, || vec![ops::add(&a0, &b0).unwrap()]);
    let t1 = |f: &mut dyn FnMut() -> Vec<Array>| time_ms(7, f);
    let t = |f: &mut dyn FnMut() -> Vec<Array>| {
        (time_ms(5, || (0..10).flat_map(|_| f()).collect()) - floor) / 10.0
    };
    let show = |what: &str, ms: f64| eprintln!("BREAKDOWN {what}: {ms:.3} ms");
    let specs: Vec<Spec> = (0..6).map(|i| spec(5, 6, (2 + 3 * i) % 6)).collect();
    let ss = streams(&d, 206, &specs);
    let reqs = prepare_reqs(&ss);
    let depths = vec![5usize; 6];
    let n: i32 = 30;
    let all = |bs: Vec<DraftBlock>| -> Vec<Array> { bs.iter().flat_map(arrays).cloned().collect() };
    show(
        "whole pass, serial",
        t1(&mut || {
            all(reqs
                .iter()
                .map(|q| d.prepare_batch(&[*q], &one).unwrap().remove(0).unwrap())
                .collect())
        }),
    );
    show(
        "whole pass, batched",
        t1(&mut || {
            all(d
                .prepare_batch(&reqs, &one)
                .unwrap()
                .into_iter()
                .flatten()
                .collect())
        }),
    );
    let build = (0..7)
        .map(|_| {
            let s = Instant::now();
            let b = d.prepare_batch(&reqs, &one).unwrap();
            let ms = s.elapsed().as_secs_f64() * 1e3;
            drop(b);
            ms
        })
        .fold(f64::MAX, f64::min);
    show("graph build, batched", build);
    let keys = |items: Prepared<'_>| -> Vec<Array> {
        let mut v: Vec<Array> = items.2.into_iter().flat_map(|(k, _)| k).collect();
        v.extend(items.1.into_iter().flat_map(|it| [it.cos, it.sin]));
        v
    };
    show(
        "committed keys + merge, serial",
        t(&mut || {
            reqs.iter()
                .flat_map(|q| keys(d.prepared_items(&[*q]).unwrap()))
                .collect()
        }),
    );
    show(
        "committed keys + merge, batched",
        t(&mut || keys(d.prepared_items(&reqs).unwrap())),
    );
    // main_proj on act-quantized verify taps: the pass's one matmul of every stream's 6 rows against a stream's own
    // calls of its committed-row classes (1, 5 and 6 rows), as a single-stream greedy draft runs them
    let taps: Vec<Array> = ss.iter().map(|s| s.taps.clone()).collect();
    let tq = d.fp8.call(&join(&taps, 1).unwrap()).unwrap();
    eval(&[&tq]).unwrap();
    show(
        "main_proj, 6 streams x 6 rows, one quantized_matmul",
        t(&mut || vec![qmm(&tq, &d.main_proj).unwrap()]),
    );
    let per: Vec<Array> = split(&tq, 1, &[6; 6]).unwrap();
    show(
        "main_proj, 6 streams x classes 1, 5, 6 (per stream, for comparison)",
        t(&mut || {
            per.iter()
                .flat_map(|x| {
                    [1, 5, 6].map(|c| {
                        d.gemv
                            .project(&first_rows(x, c).unwrap(), &d.main_proj)
                            .unwrap()
                    })
                })
                .collect()
        }),
    );
    // the trunk, step by step on materialized inputs
    let (_, items, _) = d.prepared_items(&reqs).unwrap();
    let dd = d.k.d;
    let (hc, dim) = (dd.hc as i32, dd.dim as i32);
    let ids: Vec<Array> = items
        .iter()
        .map(|it| {
            let a = ops::astype(&ops::reshape(it.anchor, &[1]).unwrap(), Dtype::U32).unwrap();
            let z = ops::full(&[4], f64::from(d.dc.dspark_noise_token_id), Dtype::U32).unwrap();
            ops::concatenate(&[&a, &z], 0).unwrap()
        })
        .collect();
    let e = ops::take(&d.embed, &join(&ids, 0).unwrap(), 0).unwrap();
    let mut h = ops::reshape(
        &ops::contiguous(
            &ops::broadcast_to(&ops::expand_dims(&e, &[1]).unwrap(), &[n, hc, dim]).unwrap(),
        )
        .unwrap(),
        &[n, hc * dim],
    )
    .unwrap();
    let mut oh = vec![0f32; (n * hc) as usize];
    for r in 0..n as usize {
        oh[r * hc as usize] = 1.0;
    }
    let mut pre = Array::from_slice(&oh, &[n, hc]);
    let cos = join(&items.iter().map(|i| i.cos.clone()).collect::<Vec<_>>(), 0).unwrap();
    let sin = join(&items.iter().map(|i| i.sin.clone()).collect::<Vec<_>>(), 0).unwrap();
    eval(&[&h, &pre, &cos, &sin]).unwrap();
    let mut sums = std::collections::BTreeMap::<&str, f64>::new();
    let mut add = |k: &'static str, ms: f64| *sums.entry(k).or_default() += ms;
    let eps = dd.norm_eps;
    let (heads, hd, og) = (d.heads as i32, d.head_dim as i32, d.o_groups as i32);
    for (s, st) in d.stages.iter().enumerate() {
        let rings: Vec<&Array> = items.iter().map(|it| &it.rings[s]).collect();
        let aw = mix_weights(&st.attn_norm, &st.hc_attn);
        add(
            "mix_nb x2 + hc_post",
            t(&mut || {
                let m =
                    d.k.mix
                        .mix_nb(&h, &pre, mix_weights(&st.attn_norm, &st.hc_attn), None)
                        .unwrap();
                vec![m.coef, m.x]
            }),
        );
        let m = d.k.mix.mix_nb(&h, &pre, aw, None).unwrap();
        let x = ops::reshape(&m.x, &[1, n, dim]).unwrap();
        let xq = d.fp8.call(&x).unwrap();
        eval(&[&xq, &m.coef]).unwrap();
        let proj = |name: &'static str,
                    xin: &Array,
                    w: &crate::kernels::ffn::Mx,
                    add: &mut dyn FnMut(&'static str, f64)| {
            add(name, t(&mut || vec![qmm(xin, w).unwrap()]));
            let parts = split(xin, 1, &depths).unwrap();
            add(
                "projections (per stream, for comparison)",
                t(&mut || {
                    parts
                        .iter()
                        .map(|p| d.gemv.project(p, w).unwrap())
                        .collect()
                }),
            );
            qmm(xin, w).unwrap()
        };
        let qr = rms(
            &proj(
                "projections wq_a (one quantized_matmul)",
                &xq,
                &st.wq_a,
                &mut add,
            ),
            &st.q_norm,
            eps,
        )
        .unwrap();
        let qq = d.fp8.call(&qr).unwrap();
        eval(&[&qq]).unwrap();
        let q = ops::reshape(
            &proj(
                "projections wq_b (one quantized_matmul)",
                &qq,
                &st.wq_b,
                &mut add,
            ),
            &[1, n, heads, hd],
        )
        .unwrap();
        let q = d.k.rope(&q, &cos, &sin, false).unwrap();
        let kv = rms(
            &proj(
                "projections wkv (one quantized_matmul)",
                &xq,
                &st.wkv,
                &mut add,
            ),
            &st.kv_norm,
            eps,
        )
        .unwrap();
        let block = d
            .fp8
            .call(&d.k.rope(&kv, &cos, &sin, false).unwrap())
            .unwrap();
        eval(&[&q, &block]).unwrap();
        let scale = (d.head_dim as f32).powf(-0.5);
        let qs = split(&q, 1, &depths).unwrap();
        let bs = split(&block, 1, &depths).unwrap();
        let sdpa = || -> Vec<Array> {
            qs.iter()
                .zip(&bs)
                .zip(&rings)
                .map(|((q, b), ring)| {
                    let ring = ops::squeeze(ring, &[1]).unwrap();
                    let kv =
                        ops::expand_dims(&ops::concatenate(&[&ring, b], 1).unwrap(), &[1]).unwrap();
                    let kv = ops::astype(&kv, Dtype::F32).unwrap();
                    let qf = ops::transpose(&ops::astype(q, Dtype::F32).unwrap(), &[0, 2, 1, 3])
                        .unwrap();
                    let o = ops::scaled_dot_product_attention(
                        &qf,
                        &kv,
                        &kv,
                        scale,
                        Some(&st.attn_sink),
                    )
                    .unwrap();
                    ops::astype(&ops::transpose(&o, &[0, 2, 1, 3]).unwrap(), Dtype::BF16).unwrap()
                })
                .collect()
        };
        add(
            "SDPA per stream (6 calls, for comparison)",
            t(&mut || sdpa()),
        );
        add(
            "SDPA, one call for the 6 streams",
            t(&mut || {
                let q: Vec<Array> = qs
                    .iter()
                    .map(|q| {
                        ops::transpose(&ops::astype(q, Dtype::F32).unwrap(), &[0, 2, 1, 3]).unwrap()
                    })
                    .collect();
                let kv: Vec<Array> = bs
                    .iter()
                    .zip(&rings)
                    .map(|(b, ring)| {
                        let ring = ops::squeeze(ring, &[1]).unwrap();
                        let kv = ops::concatenate(&[&ring, b], 1).unwrap();
                        ops::astype(&ops::expand_dims(&kv, &[1]).unwrap(), Dtype::F32).unwrap()
                    })
                    .collect();
                let kv = join(&kv, 0).unwrap();
                let o = ops::scaled_dot_product_attention(
                    &join(&q, 0).unwrap(),
                    &kv,
                    &kv,
                    scale,
                    Some(&st.attn_sink),
                )
                .unwrap();
                vec![o]
            }),
        );
        let out =
            d.k.rope(&join(&sdpa(), 1).unwrap(), &cos, &sin, true)
                .unwrap();
        let grouped = d
            .fp8
            .call(&ops::reshape(&out, &[1, n, og, heads * hd / og]).unwrap())
            .unwrap();
        eval(&[&grouped]).unwrap();
        let ws = st.wo_a.shape();
        let wo_a = ops::reshape(&st.wo_a, &[og, ws[0] / og, ws[1]]).unwrap();
        let gs = split(&grouped, 1, &depths).unwrap();
        let ein = || -> Vec<Array> {
            gs.iter()
                .map(|g| {
                    ops::flatten(&ops::einsum("bsgd,grd->bsgr", &[g, &wo_a]).unwrap(), -2, -1)
                        .unwrap()
                })
                .collect()
        };
        add("wo_a einsum per stream (6 calls)", t(&mut || ein()));
        // the per-group matmul of every stream at once: [B, g, s, d] @ [g, d, r]
        let dg = heads * hd / og;
        let bmm = || -> Vec<Array> {
            let g4 = ops::transpose(
                &ops::reshape(&grouped, &[6, 5, og, dg]).unwrap(),
                &[0, 2, 1, 3],
            )
            .unwrap();
            let y = ops::matmul(&g4, &ops::transpose(&wo_a, &[0, 2, 1]).unwrap()).unwrap();
            vec![ops::reshape(&ops::transpose(&y, &[0, 2, 1, 3]).unwrap(), &[1, n, -1]).unwrap()]
        };
        add("wo_a as one batched matmul", t(&mut || bmm()));
        let c = compare(
            &ops::reshape(&bmm()[0], &[n, -1]).unwrap(),
            &ops::reshape(&join(&ein(), 1).unwrap(), &[n, -1]).unwrap(),
        );
        eprintln!(
            "BREAKDOWN wo_a batched matmul vs per-stream einsum, stage {s}: {} of {} differ",
            c.differing, c.n
        );
        add(
            "wo_a einsum merged (not exact, for comparison)",
            t(&mut || vec![ops::einsum("bsgd,grd->bsgr", &[&grouped, &wo_a]).unwrap()]),
        );
        let yq = d.fp8.call(&join(&ein(), 1).unwrap()).unwrap();
        eval(&[&yq]).unwrap();
        proj(
            "projections wo_b (one quantized_matmul)",
            &yq,
            &st.wo_b,
            &mut add,
        );
        let attention = || -> Array {
            let xq = d.fp8.call(&x).unwrap();
            let (qa, kv) = (qmm(&xq, &st.wq_a).unwrap(), qmm(&xq, &st.wkv).unwrap());
            d.attention(st, (&qa, &kv), &rings, (&cos, &sin), &depths)
                .unwrap()
        };
        add(
            "attention whole (projections, SDPA, einsum, small ops)",
            t(&mut || vec![attention()]),
        );
        // the FFN side on the stage's real inputs
        let a = ops::reshape(&attention(), &[n, dim]).unwrap();
        let (ap, ao, ac) = (
            cols(&m.coef, 0, hc).unwrap(),
            cols(&m.coef, hc, 2 * hc).unwrap(),
            cols(&m.coef, 2 * hc, (2 + hc) * hc).unwrap(),
        );
        let post = Posted {
            sub: &a,
            post: &ao,
            comb: &ac,
        };
        let m2 =
            d.k.mix
                .mix_nb(&h, &ap, mix_weights(&st.ffn_norm, &st.hc_ffn), Some(post))
                .unwrap();
        eval(&[&m2.x, &m2.h, &m2.coef]).unwrap();
        let moe = MoeWeights {
            gate_w: &st.gate,
            gate_bias: &st.gate_bias,
            w1: (&st.w1).into(),
            w3: (&st.w3).into(),
            w2: (&st.w2).into(),
            sw1: (&st.sw1).into(),
            sw3: (&st.sw3).into(),
            sw2: (&st.sw2).into(),
        };
        let (scores, xq) = d.k.ffn.gate(&m2.x, &moe).unwrap();
        eval(&[&scores, &xq]).unwrap();
        add(
            "MoE gate, 30 rows",
            t(&mut || {
                let (s, x) = d.k.ffn.gate(&m2.x, &moe).unwrap();
                vec![s, x]
            }),
        );
        for (name, path) in [
            ("MoE after the gate, rows kernels, 30 rows", MoePath::Rows),
            (
                "MoE after the gate, grouped rows (the pass's), 30 rows",
                MoePath::GroupedRows,
            ),
        ] {
            add(
                name,
                t(&mut || vec![d.k.ffn.moe_on(&scores, &xq, &moe, path).unwrap().0]),
            );
        }
        let xs = split(&m2.x, 0, &depths).unwrap();
        add(
            "MoE rows path, 6 x 5 rows (for comparison)",
            t(&mut || {
                xs.iter()
                    .map(|x| d.k.ffn.moe(x, &moe, false).unwrap())
                    .collect()
            }),
        );
        let f =
            d.k.ffn
                .moe_on(&scores, &xq, &moe, MoePath::GroupedRows)
                .unwrap()
                .0;
        eval(&[&f]).unwrap();
        let (fo, fc) = (
            cols(&m2.coef, hc, 2 * hc).unwrap(),
            cols(&m2.coef, 2 * hc, (2 + hc) * hc).unwrap(),
        );
        add(
            "mix_nb x2 + hc_post",
            t(&mut || {
                let m2 =
                    d.k.mix
                        .mix_nb(
                            &h,
                            &ap,
                            mix_weights(&st.ffn_norm, &st.hc_ffn),
                            Some(Posted {
                                sub: &a,
                                post: &ao,
                                comb: &ac,
                            }),
                        )
                        .unwrap();
                vec![m2.x, d.k.ffn.hc_post(&f, &m2.h, &fo, &fc).unwrap()]
            }),
        );
        add(
            "stage whole",
            t(&mut || {
                let (h, p) = d
                    .stage(s, st, &h, &pre, &rings, (&cos, &sin), &depths, &one)
                    .unwrap();
                vec![h, p]
            }),
        );
        (h, pre) = d
            .stage(s, st, &h, &pre, &rings, (&cos, &sin), &depths, &one)
            .unwrap();
        eval(&[&h, &pre]).unwrap();
    }
    for (k, ms) in &sums {
        show(&format!("3 stages: {k}"), *ms);
    }
    let x = crate::head::final_norm(
        &ops::reshape(&h, &[1, n, hc, dim]).unwrap(),
        &ops::reshape(&pre, &[1, n, hc]).unwrap(),
        &d.norm,
        dd.norm_eps,
    )
    .unwrap();
    eval(&[&x]).unwrap();
    show(
        "head, the pass's calls (2 x 15 rows, leo_head_rows)",
        t(&mut || vec![d.head_calls(&x, &d.head).unwrap()]),
    );
    show(
        "head, census kernel 2 x 15 rows",
        t(&mut || {
            (0..2)
                .map(|i| {
                    let x2 = ops::reshape(&x, &[n, dim]).unwrap();
                    d.k.head(&rows(&x2, 15 * i, 15 * i + 15).unwrap(), &d.head)
                        .unwrap()
                })
                .collect()
        }),
    );
    let x2 = ops::reshape(&x, &[n, dim]).unwrap();
    show(
        "head, 6 x 5 rows (serial)",
        t(&mut || {
            (0..6)
                .map(|i| {
                    d.k.head(&rows(&x2, 5 * i, 5 * i + 5).unwrap(), &d.head)
                        .unwrap()
                })
                .collect()
        }),
    );
    show(
        "head, 3 x 10 rows",
        t(&mut || {
            (0..3)
                .map(|i| {
                    d.k.head(&rows(&x2, 10 * i, 10 * i + 10).unwrap(), &d.head)
                        .unwrap()
                })
                .collect()
        }),
    );
    show(
        "head rows + gather (one pass)",
        t(&mut || vec![d.head_rows(&x, true, &one).unwrap()]),
    );
    let logits = d.head_rows(&x, true, &one).unwrap();
    eval(&[&logits]).unwrap();
    let lsplit = split(&logits, 0, &depths).unwrap();
    show(
        "sampling loop (5 Markov calls, picks, keep)",
        t(&mut || {
            d.sample(&lsplit, &items)
                .unwrap()
                .into_iter()
                .flat_map(|p| p.tokens.into_iter().chain(p.lps))
                .collect()
        }),
    );
    let prev = Array::from_slice(&[11u32, 22, 33, 44, 55, 66], &[6]);
    show(
        "Markov, 5 x 6 rows",
        t(&mut || (0..5).map(|_| d.markov(&prev).unwrap()).collect()),
    );
    // distinct experts of one pass
    let _ = crate::take_routes();
    crate::set_route_trace(true);
    let b = d.prepare_batch(&reqs, &one).unwrap();
    crate::set_route_trace(false);
    eval(&b.iter().flatten().flat_map(arrays).collect::<Vec<_>>()).unwrap();
    for e in crate::probe::draft::distinct_experts(&crate::take_routes()).unwrap() {
        eprintln!(
            "BREAKDOWN experts stage {}: {} routes, {} distinct",
            e.layer, e.routes, e.distinct
        );
    }
    d.head = whole;
}
