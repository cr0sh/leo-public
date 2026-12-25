//! `probe prefill`: where the cost of a prefill pass goes, from outside the pass. Measurement only; never called by
//! serving.
//!
//! - [`run_prefill`]: the whole `Model::prefill` (or `prefill_taps`) with the prefill MoE on its own choice, forced
//!   onto one path ([`Variant`]), or skipped (zeros, and no sum): the difference of the whole pass and the skipped
//!   one is the MoE half including its JACCL sum, and the skipped pass is what the rest costs (attention halves,
//!   Engram, the split selection's gathers, the attention sums, embedding, cache). `gate` and `sort` run only the
//!   MoE's router (and its sort of the routes), then zeros and no sum: `gate - skip` is the router, `sort - gate`
//!   the sort.
//! - [`with_variant`]: any prefill on a forced path, for the bits a path gives (`bench --nll-prefill-path` compares a
//!   prefill on a forced path with one on its own).
//! - [`run_moe`]: the MoE alone over every layer on a path, from random unit-variance inputs through the real gate
//!   (routes near uniform, as real prompts'); [`route_stats`] counts the distinct experts those routes touch,
//!   [`expert_bytes`] the bytes they read.
//! - [`prefill_route_dump`]: the router's expert ids of every MoE call of one prefill, per (chunk, layer), for the
//!   one-Mac MoE stage bench (`prefill_moe_bench --routes`).
//! - [`run_sums`]: the `all_sum` of a half's [1, P, dim] alone, [`run_gathers`] a split selection's `all_gather`.
//! - [`engram_hash`] / [`run_engram`]: the Engram's hash and its layers (table reads from a warm page cache).
//! - [`run_verify_moe`]: the verify MoE's kernels (`fused_decode_moe_nb` rows / tiles, `moe_grouped`) at row counts
//!   up to and beyond a verify block's, to find where each stops.

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, async_eval, ops};
use leo_tp::Collective;

use super::{Rng, Timer, deep_copy};
use crate::dspark::verify::kernels as verify_kernels;
use crate::kernels::dspark_verify::ffn::{MoePath as VerifyPath, MoeWeights};
use crate::prefill::{Forced, MoePath, Prefix, with_forced, with_route_counts, with_route_dump};
use crate::{Cache, Model};

/// What the prefill MoE runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// Its own choice by row count.
    Own,
    /// No MoE and no sum: zeros.
    Skip,
    /// Only the router, then zeros and no sum.
    Gate,
    /// Only the router and the sort of its routes, then zeros and no sum.
    Sort,
    Grouped,
    Unsorted,
    Native,
    Nax,
}

impl Variant {
    pub const PATHS: [Variant; 4] = [
        Variant::Grouped,
        Variant::Unsorted,
        Variant::Native,
        Variant::Nax,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Variant::Own => "own",
            Variant::Skip => "skip",
            Variant::Gate => "gate",
            Variant::Sort => "sort",
            Variant::Grouped => "grouped",
            Variant::Unsorted => "unsorted",
            Variant::Native => "native",
            Variant::Nax => "nax",
        }
    }

    pub fn parse(s: &str) -> Option<Variant> {
        [Variant::Own, Variant::Skip, Variant::Gate, Variant::Sort]
            .into_iter()
            .chain(Self::PATHS)
            .find(|v| v.name() == s)
    }

    fn forced(self) -> Option<Forced> {
        match self {
            Variant::Own => None,
            Variant::Skip => Some(Forced::Skip),
            Variant::Gate => Some(Forced::Upto(Prefix::Gate)),
            Variant::Sort => Some(Forced::Upto(Prefix::Sort)),
            Variant::Grouped => Some(Forced::Path(MoePath::Grouped)),
            Variant::Unsorted => Some(Forced::Path(MoePath::Unsorted)),
            Variant::Native => Some(Forced::Path(MoePath::Native)),
            Variant::Nax => Some(Forced::Path(MoePath::Nax)),
        }
    }
}

/// Runs `f` with the calling thread's prefill MoE as `variant` instead of its own choice (`Own`: its own): every
/// prefill `f` makes on this thread takes that path whatever its row count. Measurement only (`probe prefill`,
/// `bench --nll-prefill-path`); serving never calls it.
pub fn with_variant<R>(variant: Variant, f: impl FnOnce() -> R) -> R {
    with_forced(variant.forced(), f)
}

/// The name of the path the prefill MoE takes by itself for `rows` rows.
pub fn own_path(rows: usize) -> &'static str {
    match MoePath::of(rows as i32) {
        MoePath::Grouped => "grouped",
        MoePath::Unsorted => "unsorted",
        MoePath::Native => "native",
        MoePath::Nax => "nax",
    }
}

/// One timed call's wall and calling-thread CPU time (the host's graph building and encoding), ms.
#[derive(Clone, Copy, Debug)]
pub struct Took {
    pub wall_ms: f64,
    pub cpu_ms: f64,
}

/// One whole prefill of `tokens` on a copy of `base` (the copy is not timed), the MoE as `variant`, with the DSpark
/// taps when `taps`; the call evaluates the cache, so the wall time is the pass.
pub fn run_prefill(
    m: &Model,
    tokens: &[u32],
    base: &Cache,
    comm: &dyn Collective,
    variant: Variant,
    taps: bool,
) -> Result<Took> {
    let mut cache = deep_copy(base)?;
    let t = Timer::start();
    with_forced(variant.forced(), || {
        if taps {
            m.prefill_taps(tokens, &mut cache, comm).map(drop)
        } else {
            m.prefill(tokens, &mut cache, comm)
        }
    })?;
    Ok(Took {
        wall_ms: t.wall_ms(),
        cpu_ms: t.cpu_ms(),
    })
}

/// The distinct routed experts per layer of one prefill of `tokens` on a copy of `base` (the pass reads the routes back,
/// so it is not a timing): (mean, min, max) over the layers.
pub fn prefill_route_counts(
    m: &Model,
    tokens: &[u32],
    base: &Cache,
    comm: &dyn Collective,
) -> Result<(f64, usize, usize)> {
    let mut cache = deep_copy(base)?;
    let (done, counts) = with_route_counts(|| m.prefill(tokens, &mut cache, comm));
    done?;
    ensure!(!counts.is_empty(), "a prefill without a MoE call");
    let mean = counts.iter().sum::<usize>() as f64 / counts.len() as f64;
    Ok((
        mean,
        counts.iter().copied().min().unwrap_or(0),
        counts.iter().copied().max().unwrap_or(0),
    ))
}

/// The routes of one MoE call of a prefill ([`prefill_route_dump`]).
pub struct ChunkRoutes {
    /// The prompt chunk (0-based, in prompt order).
    pub chunk: usize,
    pub layer: usize,
    /// The chunk's rows L.
    pub rows: usize,
    /// The router's expert ids, L x topk, token-major, each token's in the router's order.
    pub ids: Vec<u32>,
}

/// The routes of every MoE call of one prefill of `tokens` on a copy of `base`, in call order (the pass reads them
/// back afterwards, so it is not a timing): with the chunk and the layer of each call. Rank 0 and rank 1 route
/// alike (the router is replicated).
pub fn prefill_route_dump(
    m: &Model,
    tokens: &[u32],
    base: &Cache,
    comm: &dyn Collective,
) -> Result<Vec<ChunkRoutes>> {
    route_dump_in(m, tokens, base, comm, crate::prefill::CHUNK)
}

/// [`prefill_route_dump`] with prompt chunks of `chunk` rows.
fn route_dump_in(
    m: &Model,
    tokens: &[u32],
    base: &Cache,
    comm: &dyn Collective,
    chunk: usize,
) -> Result<Vec<ChunkRoutes>> {
    let mut cache = deep_copy(base)?;
    let (done, calls) = with_route_dump(|| {
        crate::prefill::run_in(m, tokens, &mut cache, comm, false, false, chunk)
    });
    done?;
    // a chunk's layer i always comes after the previous chunk's (the pipeline's schedule), so the k-th call of a
    // layer is chunk k's
    let mut seen = vec![0usize; m.stages.ffn_w.len()];
    calls
        .into_iter()
        .map(|c| {
            let layer = m
                .stages
                .ffn_w
                .iter()
                .position(|w| std::ptr::eq(w, c.weights))
                .context("a prefill MoE call on weights outside the model's layers")?;
            let chunk = seen[layer];
            seen[layer] += 1;
            Ok(ChunkRoutes {
                chunk,
                layer,
                rows: usize::try_from(c.idx.shape()[1])?,
                ids: c.idx.to_vec::<u32>()?,
            })
        })
        .collect()
}

/// `Model::new_cache` timed.
pub fn time_new_cache(m: &Model) -> Took {
    let t = Timer::start();
    let c = m.new_cache();
    let took = Took {
        wall_ms: t.wall_ms(),
        cpu_ms: t.cpu_ms(),
    };
    drop(c);
    took
}

/// The inputs of a MoE case: `rows` rows of bf16 [1, rows, dim], unit variance.
pub struct MoeInputs {
    pub rows: usize,
    x: Array,
}

impl MoeInputs {
    pub fn new(m: &Model, rows: usize) -> Result<Self> {
        ensure!(rows >= 1, "no rows");
        let dim = m.cfg.dim() as i32;
        let x = Rng::new(0x9E37_0000 + rows as u64).bf16_array(&[1, rows as i32, dim], 1.732)?;
        leo_mlx::eval(&[&x])?;
        Ok(Self { rows, x })
    }
}

/// The prefill MoE over every layer on `variant`'s path (`Own`: by row count), each layer submitted as built.
pub fn run_moe(m: &Model, inp: &MoeInputs, variant: Variant) -> Result<Vec<Array>> {
    let mut outs = Vec::with_capacity(m.cfg.n_layers());
    for w in m.stages.ffn_w.iter().take(m.cfg.n_layers()) {
        let y = with_forced(variant.forced(), || m.prefill.ffn.moe(w, &inp.x))?;
        async_eval(&[&y])?;
        outs.push(y);
    }
    Ok(outs)
}

/// The distinct experts the rows' routes touch per layer: (mean, min, max) over the layers.
pub fn route_stats(m: &Model, inp: &MoeInputs) -> Result<(f64, usize, usize)> {
    let ne = m.cfg.text_config.n_routed_experts;
    let mut counts = Vec::new();
    for w in m.stages.ffn_w.iter().take(m.cfg.n_layers()) {
        let r = m.prefill.ffn.gate(w, &inp.x)?;
        let idx = r.idx.to_vec::<u32>()?;
        let mut seen = vec![false; ne];
        for &e in &idx {
            seen[e as usize] = true;
        }
        counts.push(seen.iter().filter(|&&s| s).count());
    }
    let mean = counts.iter().sum::<usize>() as f64 / counts.len() as f64;
    Ok((
        mean,
        counts.iter().copied().min().unwrap_or(0),
        counts.iter().copied().max().unwrap_or(0),
    ))
}

fn array_bytes(a: &Array) -> u64 {
    a.shape().iter().map(|&d| d.max(0) as u64).product::<u64>() * a.dtype().size() as u64
}

/// The bytes one rank reads per layer for `distinct` routed experts plus the shared expert (every layer has the
/// same shapes): (bytes, bytes of one routed expert).
pub fn expert_bytes(m: &Model, distinct: f64) -> (f64, u64) {
    let ne = m.cfg.text_config.n_routed_experts.max(1) as u64;
    let f = &m.layers[0].ffn;
    let p = |x: &crate::load::Proj| array_bytes(&x.weight) + array_bytes(&x.scales);
    let one = (p(&f.experts_w1) + p(&f.experts_w3) + p(&f.experts_w2)) / ne;
    let shared = p(&f.shared_experts_w1) + p(&f.shared_experts_w3) + p(&f.shared_experts_w2);
    (shared as f64 + distinct * one as f64, one)
}

/// `count` `all_sum`s of bf16 [1, rows, dim] (the prefill's: two per layer).
pub fn run_sums(m: &Model, rows: usize, comm: &dyn Collective, count: usize) -> Result<Vec<Array>> {
    let x = Rng::new(7).bf16_array(&[1, rows as i32, m.cfg.dim() as i32], 1.0)?;
    leo_mlx::eval(&[&x])?;
    let mut outs = Vec::with_capacity(count);
    for _ in 0..count {
        let s = comm.all_sum(&x)?;
        async_eval(&[&s])?;
        outs.push(s);
    }
    Ok(outs)
}

/// `count` `all_gather`s of i32 [ceil(rows / 2), index_topk], the shape of a split selection's parts at TP = 2 (an
/// estimate of the real gather: the real part is padded to the group size).
pub fn run_gathers(
    m: &Model,
    rows: usize,
    comm: &dyn Collective,
    count: usize,
) -> Result<Vec<Array>> {
    let k = m.cfg.text_config.index_topk as i32;
    let n = rows.div_ceil(2) as i32;
    let x = ops::zeros(&[n, k], Dtype::I32)?;
    leo_mlx::eval(&[&x])?;
    let mut outs = Vec::with_capacity(count);
    for _ in 0..count {
        let g = comm.all_gather(&x)?;
        async_eval(&[&g])?;
        outs.push(g);
    }
    Ok(outs)
}

/// The Engram's hash of `tokens` on a fresh history: host time only (it returns the host ids).
pub fn engram_hash(m: &Model, tokens: &[u32]) -> Result<Took> {
    let t = Timer::start();
    let out = m.prefill.engram.hash(tokens, None)?;
    let took = Took {
        wall_ms: t.wall_ms(),
        cpu_ms: t.cpu_ms(),
    };
    drop(out);
    Ok(took)
}

/// The Engram's layers on a residual of `tokens`' rows: each layer's table rows read from the files (page cache warm
/// after the warm-up), gathered and mixed in. The ids come from the hash of `tokens`.
pub struct EngramInputs {
    ids: Vec<Vec<i64>>,
    h: Array,
}

impl EngramInputs {
    pub fn new(m: &Model, tokens: &[u32]) -> Result<Self> {
        let (ids, _) = m.prefill.engram.hash(tokens, None)?;
        let (hc, dim) = (m.cfg.hc_mult() as i32, m.cfg.dim() as i32);
        let h = Rng::new(11).bf16_array(&[1, tokens.len() as i32, hc, dim], 1.0)?;
        leo_mlx::eval(&[&h])?;
        Ok(Self { ids, h })
    }
}

/// Every Engram layer on `inp`'s residual.
pub fn run_engram(m: &Model, inp: &EngramInputs) -> Result<Vec<Array>> {
    let mut outs = Vec::new();
    for (t, &l) in m.cfg.engram_layers().iter().enumerate() {
        let e = &m.prefill.engram;
        let y = e.apply(&e.read(l, 0, &inp.ids[t], None)?, &inp.h, None)?;
        async_eval(&[&y])?;
        outs.push(y);
    }
    Ok(outs)
}

/// The kernels of the verify MoE a case forces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyKind {
    /// `moe_up_nb`, `moe_down_routed_nb`, `moe_down_shared_nb`.
    Rows,
    /// The `_mma` tiles (at most 16 rows).
    Tiles,
    /// `moe_grouped` with the shared expert on the tiles' arithmetic (any row count).
    Grouped,
}

impl VerifyKind {
    pub const ALL: [VerifyKind; 3] = [VerifyKind::Rows, VerifyKind::Tiles, VerifyKind::Grouped];

    pub fn name(self) -> &'static str {
        match self {
            VerifyKind::Rows => "rows",
            VerifyKind::Tiles => "tiles",
            VerifyKind::Grouped => "grouped",
        }
    }

    fn path(self) -> VerifyPath {
        match self {
            VerifyKind::Rows => VerifyPath::Rows,
            VerifyKind::Tiles => VerifyPath::Tiles,
            VerifyKind::Grouped => VerifyPath::Grouped,
        }
    }
}

/// The verify MoE (gate, routed and shared experts, no sum) over every layer on `kind`'s kernels for the rows of
/// `inp`; errs where the kernels refuse the row count.
pub fn run_verify_moe(m: &Model, inp: &MoeInputs, kind: VerifyKind) -> Result<Vec<Array>> {
    let guard = verify_kernels(m)?;
    let k = &guard.2;
    let x = ops::reshape(&inp.x, &[inp.rows as i32, m.cfg.dim() as i32])?;
    let mut outs = Vec::with_capacity(m.cfg.n_layers());
    for layer in m.layers.iter().take(m.cfg.n_layers()) {
        let w = MoeWeights::of(&layer.ffn);
        let (scores, xq) = k.ffn.gate(&x, &w)?;
        let (y, _idx) = k.ffn.moe_on(&scores, &xq, &w, kind.path())?;
        async_eval(&[&y])?;
        outs.push(y);
    }
    Ok(outs)
}

#[cfg(test)]
mod tests {
    use leo_mlx::eval;
    use leo_tp::Identity;

    use super::*;
    use crate::test_models::plain as model;

    fn floats(outs: &[Array]) -> Vec<f32> {
        let r: Vec<&Array> = outs.iter().collect();
        eval(&r).unwrap();
        outs.iter()
            .flat_map(|a| ops::astype(a, Dtype::F32).unwrap().to_vec::<f32>().unwrap())
            .collect()
    }

    /// Every probe function runs on the reduced model (functional only: no timing is asserted), and a forced path is
    /// that path's output.
    #[test]
    fn probes_run_on_the_reduced_model() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let comm = Identity::new(1, 2);
        let tokens: Vec<u32> = (0..40).map(|i| 5 + (i * 7) % 90).collect();
        let base = m.new_cache();
        for v in [
            Variant::Own,
            Variant::Skip,
            Variant::Gate,
            Variant::Sort,
            Variant::Native,
        ] {
            let t = run_prefill(&m, &tokens, &base, &comm, v, false).unwrap();
            assert!(t.wall_ms > 0.0, "{}", v.name());
        }
        run_prefill(&m, &tokens, &base, &comm, Variant::Own, true).unwrap();
        let (mean, lo, hi) = prefill_route_counts(&m, &tokens, &base, &comm).unwrap();
        let topk = m.cfg.text_config.num_experts_per_tok;
        assert!(lo >= topk && lo as f64 <= mean && mean <= hi as f64);

        // 40 rows take the tensor unit by themselves
        assert_eq!(own_path(40), "nax");
        let inp = MoeInputs::new(&m, 40).unwrap();
        let own = floats(&run_moe(&m, &inp, Variant::Own).unwrap());
        assert!(!own.is_empty() && own.iter().all(|v| v.is_finite()));
        assert_eq!(own, floats(&run_moe(&m, &inp, Variant::Nax).unwrap()));
        for v in [Variant::Skip, Variant::Gate, Variant::Sort] {
            let zeros = floats(&run_moe(&m, &inp, v).unwrap());
            assert!(zeros.iter().all(|&v| v == 0.0), "{}", v.name());
        }
        // the paths below their natural rows
        for (v, rows) in [
            (Variant::Grouped, 5),
            (Variant::Unsorted, 20),
            (Variant::Native, 20),
        ] {
            let i = MoeInputs::new(&m, rows).unwrap();
            assert!(
                floats(&run_moe(&m, &i, v).unwrap())
                    .iter()
                    .all(|v| v.is_finite())
            );
        }
        let (mean, lo, hi) = route_stats(&m, &inp).unwrap();
        let topk = m.cfg.text_config.num_experts_per_tok;
        assert!(lo as f64 <= mean && mean <= hi as f64 && lo >= topk);
        let (bytes, one) = expert_bytes(&m, mean);
        assert!(one > 0 && bytes > mean * one as f64);

        let sums = run_sums(&m, 40, &comm, 3).unwrap();
        let gathers = run_gathers(&m, 40, &comm, 2).unwrap();
        let r: Vec<&Array> = sums.iter().chain(&gathers).collect();
        eval(&r).unwrap();

        assert!(engram_hash(&m, &tokens).unwrap().wall_ms >= 0.0);
        let e = EngramInputs::new(&m, &tokens).unwrap();
        let outs = run_engram(&m, &e).unwrap();
        assert_eq!(outs.len(), m.cfg.engram_layers().len());
        floats(&outs);

        let vi = MoeInputs::new(&m, 12).unwrap();
        for k in [VerifyKind::Rows, VerifyKind::Grouped] {
            floats(&run_verify_moe(&m, &vi, k).unwrap());
        }
        assert!(run_verify_moe(&m, &MoeInputs::new(&m, 17).unwrap(), VerifyKind::Tiles).is_err());
        assert!(time_new_cache(&m).wall_ms >= 0.0);
        assert_eq!(Variant::parse("nax"), Some(Variant::Nax));
        assert_eq!(Variant::parse("x"), None);
    }

    /// The route dump of one prefill in three chunks (32, 32 and 6 rows): one call per (chunk, layer), each chunk's
    /// rows and ids, and in the order of the same pass's distinct-expert counts. That the ids are the router's is
    /// `prefill::ffn::tests::route_dump_is_the_routers_ids`.
    #[test]
    fn route_dump_has_every_chunk_and_layer() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let comm = Identity::new(1, 2);
        let tokens: Vec<u32> = (0..70).map(|i| 5 + (i * 11) % 90).collect();
        let base = m.new_cache();
        let (calls, counts) = with_route_counts(|| route_dump_in(&m, &tokens, &base, &comm, 32));
        let calls = calls.unwrap();
        let (layers, t) = (m.cfg.n_layers(), &m.cfg.text_config);
        assert_eq!(calls.len(), 3 * layers);
        assert_eq!(counts.len(), calls.len());
        for (c, &n) in calls.iter().zip(&counts) {
            assert_eq!(c.rows, [32, 32, 6][c.chunk], "chunk {}", c.chunk);
            assert_eq!(c.ids.len(), c.rows * t.num_experts_per_tok);
            let mut seen = vec![false; t.n_routed_experts];
            c.ids.iter().for_each(|&e| seen[e as usize] = true);
            assert_eq!(seen.iter().filter(|&&s| s).count(), n);
        }
        for chunk in 0..3 {
            for layer in 0..layers {
                let n = calls
                    .iter()
                    .filter(|c| (c.chunk, c.layer) == (chunk, layer))
                    .count();
                assert_eq!(n, 1, "chunk {chunk} layer {layer}");
            }
        }
    }
}
