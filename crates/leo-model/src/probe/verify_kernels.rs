//! `probe verify-kernels`: the kernels of a ragged verify cycle (N rows of several streams, each stream at its own
//! context) timed alone at the model's per-rank shapes on random inputs: the bq attention (scores, pv and o_merge, each
//! alone and chained), the join of the streams' compressed parts, and the index scores, the padded select and layer
//! 20's tile top-k of the 8 index layers. Measurement only.
//!
//! **Method.** A case runs the layers of a part in order as one chain: each layer's input depends on the previous
//! layer's output, so the kernels run one after another as in the model (a cheap `where` on one element of the
//! previous output, [`link`]). The chain is evaluated and waited for, `warmup` + `reps` times; the table's number is
//! the median evaluation time. A parts alone (e.g. pv) read precomputed inputs of the layer (computed once, evaluated),
//! and a chain of the links alone (no kernels, same shapes) is timed in the same reps: its median is recorded as
//! `link_ms` and `net` subtracts it.
//!
//! **Inputs.** Window rows, pooled rows, index keys and queries are random bytes in finite ranges (the values do not
//! change the work, only the mask does). A stream's pooled rows and index keys are those of the model's four KV source
//! layers at its context (`ctx / ratio` rows each, distinct memory per stream and source), and each layer reads its
//! source's, as the cache does. Each query reads its 128 window rows and 512 random selected pooled rows (fewer when
//! the stream holds fewer). The attention is the ragged call of one bq launch: per-query windows
//! ([`Windows::PerQuery`]), the streams' pooled rows joined into one array with per-row offsets.
//!
//! **Arms.** [`AttnArm`] and [`IndexArm`] name the implementations a case runs; each arm is one `match` branch in
//! [`Probe::attn_cases`] / [`Probe::index_cases`].

use anyhow::{Result, bail, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, eval, ops};

use super::{Rng, Timer};
use crate::Config;
use crate::decode::index::Selection;
use crate::kernels::attn::{AttnDims, scalep_value};
use crate::kernels::dspark_verify::attn::{
    ATTN_PV, ATTN_SCORES, BqShape, CompressedParts, O_MERGE, Windows, attn_pv_spec,
    attn_scores_spec, key_blocks, o_merge_spec,
};
use crate::kernels::index::{IndexKernels, TileSelect};
use crate::kernels::index_ragged::{IndexRagged, RaggedIndexRows, RaggedScores};
use crate::kernels::verify_mq::{MqAttn, MqBatch};

/// Sliding window rows each query reads.
const WINDOW: usize = 128;
/// Bytes of one packed index key row: fp4 values and e8m0 scales of 32 (`index_head_dim` 128).
const INDEX_ROW_DIV: (usize, usize) = (2, 32);
/// Random rows a stream's arrays are tiled from.
const BASE_ROWS: usize = 4096;
/// The most bytes of joined parts one evaluation holds.
const CONCAT_GROUP_BYTES: usize = 2_000_000_000;
/// Rows of a stream when a case is given as a row count.
pub const STREAM_ROWS: usize = 5;

/// The attention implementations a case can run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnArm {
    /// The ragged bq launch: `attn_scores_bq`, `attn_pv_bq`, `o_merge_bq`.
    Bq,
    /// The multi-query kernels `leo_vmq_scores`, `leo_vmq_pv` + `o_merge_bq` (per-stream window blocks, the queries' selected
    /// pooled rows joined), byte-compared with the bq launch first.
    Mq,
}

/// The index score implementations a case can run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexArm {
    /// `deepseek_v41_packed_index_mma` per stream, the scores padded and joined for one select.
    Native,
    /// `leo_index_ragged_*`: one dispatch for all streams' rows, one select over its output.
    Ragged,
}

impl AttnArm {
    pub fn name(self) -> &'static str {
        match self {
            AttnArm::Bq => "bq",
            AttnArm::Mq => "mq",
        }
    }
}

impl IndexArm {
    pub fn name(self) -> &'static str {
        match self {
            IndexArm::Native => "native",
            IndexArm::Ragged => "ragged",
        }
    }
}

/// The rows of each stream of a case: `n` rows as streams of [`STREAM_ROWS`] (the last one shorter).
pub fn layout_of_rows(n: usize) -> Vec<usize> {
    let mut v = vec![STREAM_ROWS; n / STREAM_ROWS];
    if !n.is_multiple_of(STREAM_ROWS) {
        v.push(n % STREAM_ROWS);
    }
    v
}

/// A mix: `SxR` (S streams of R rows) or `a-b-c` (the rows of each stream).
pub fn parse_mix(s: &str) -> Result<Vec<usize>> {
    let bad = || anyhow::anyhow!("mix {s:?}: want SxR or R1-R2-...");
    let rows: Vec<usize> = if let Some((a, b)) = s.split_once('x') {
        let (streams, rows): (usize, usize) = (a.parse()?, b.parse()?);
        vec![rows; streams]
    } else {
        s.split('-')
            .map(|r| r.parse::<usize>().map_err(|_| bad()))
            .collect::<Result<_>>()?
    };
    ensure!(
        !rows.is_empty() && rows.iter().all(|&r| r >= 1) && rows.iter().sum::<usize>() <= MAX_ROWS,
        "mix {s:?}: streams of 1.. rows, at most {MAX_ROWS} rows"
    );
    Ok(rows)
}

/// The most rows of a case (the verify trunk's).
pub const MAX_ROWS: usize = super::verify::MAX_ROWS;

/// `layout` as the case's name: `6x5` for equal streams, else `a-b-c`.
pub fn layout_name(layout: &[usize]) -> String {
    if layout.len() > 1 && layout.iter().all(|&r| r == layout[0]) {
        format!("{}x{}", layout.len(), layout[0])
    } else {
        layout
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("-")
    }
}

/// One timed part of a case.
pub struct PartTime {
    /// `bq_all`, `bq_scores`, `concat`, `index_scores`, `select`, `tile_topk`, ...
    pub part: &'static str,
    /// The layers the chain runs: `all` (attention), or an index layer class.
    pub class: String,
    pub layers: usize,
    /// Median-able timings of the chain, ms per rep (evaluation only, and with the host's graph build).
    pub eval_ms: Vec<f64>,
    pub wall_ms: Vec<f64>,
    /// The links alone, same reps (empty: the part has none).
    pub link_ms: Vec<f64>,
    /// Floating-point operations of the chain (0: not counted).
    pub flops: f64,
    /// Bytes the part copies (concat; 0 otherwise).
    pub bytes: f64,
}

/// The kernel-level probe: the dims and kernels of one rank, built from the model's config.
pub struct Probe {
    cfg: Config,
    dims: AttnDims,
    scores: MetalKernel,
    pv: MetalKernel,
    merge: MetalKernel,
    mq: MqAttn,
    index: IndexKernels,
    ragged: IndexRagged,
    sink: Array,
    scalep: Array,
    dummy_u8: Array,
    dummy_i32: Array,
    /// The KV source layers and their ratios.
    sources: Vec<(usize, usize)>,
}

/// The random arrays of `streams` streams at one context: per stream and KV source layer, the pooled rows (slot 2,
/// [1, n, 288] u8) and the index keys (slot 3, [1, n, 68] u8), n = ctx / ratio.
pub struct Pool {
    ctx: usize,
    pooled: Vec<Vec<Array>>,
    index_k: Vec<Vec<Array>>,
}

/// A layout's attention inputs per layer.
struct AttnLayer {
    window: Array,
    wi: Array,
    pooled: Array,
    ci: Array,
    meta: Array,
    shape: BqShape,
}

/// A layout's mq inputs per layer: the streams' window blocks, the joined part (an index into the case's parts), the
/// call's batch and the bq twin of the same rows.
struct MqLayer {
    blocks: Vec<Array>,
    parts: Option<usize>,
    batch: MqBatch,
    twin: AttnLayer,
}

/// One layer class of the index: the layers that score the same way.
struct IndexClass {
    name: String,
    layers: Vec<usize>,
    sel: Selection,
}

/// A layout's index inputs per stream.
struct IndexStream {
    rows: usize,
    start: i32,
    q: Array,
    weights: Array,
    /// Candidates [1, rows, width] i32 of a candidate layer.
    candidates: Array,
}

thread_local! {
    /// The opt-in GPU capture of the next [`measure`]'s first timed iteration (set by [`arm_capture`]).
    static CAPTURE: std::cell::RefCell<CaptureSlot> = const { std::cell::RefCell::new(CaptureSlot::Off) };
}

enum CaptureSlot {
    Off,
    Armed(std::path::PathBuf),
    Done(std::path::PathBuf),
}

/// Arms one GPU capture, to `path` (see `leo_mlx::gpu_capture`): the next [`measure`] on this thread runs one extra
/// iteration of its chain, after its warm-up, inside the capture. That is the first part the probe times (with the
/// bq arm, `bq_all`). The rep timings are not affected: the extra iteration is outside them.
pub fn arm_capture(path: std::path::PathBuf) {
    CAPTURE.with(|c| *c.borrow_mut() = CaptureSlot::Armed(path));
}

/// The trace path once the armed capture ran; `None` while it has not (or when none was armed). Disarms.
pub fn take_capture() -> Option<std::path::PathBuf> {
    CAPTURE.with(
        |c| match std::mem::replace(&mut *c.borrow_mut(), CaptureSlot::Off) {
            CaptureSlot::Done(p) => Some(p),
            _ => None,
        },
    )
}

/// Runs the extra `iteration` once, inside the armed capture, only when one is armed; otherwise (off, or already
/// taken) it does nothing and `iteration` is never called, so a probe without a capture request does no extra work.
/// A failed start is an error: the request is not quietly dropped. The capture ends on every path and the GPU is
/// drained before it does.
fn capture_once(iteration: impl FnOnce() -> Result<()>) -> Result<()> {
    let armed = CAPTURE.with(|c| {
        let mut c = c.borrow_mut();
        match std::mem::replace(&mut *c, CaptureSlot::Off) {
            CaptureSlot::Armed(p) => Some(p),
            other => {
                *c = other;
                None
            }
        }
    });
    let Some(path) = armed else {
        return Ok(());
    };
    let cap = leo_mlx::gpu_capture::Capture::start(&path)?;
    // An error here leaves `cap` to its drop, which stops the capture.
    iteration()?;
    let path = cap.finish()?;
    CAPTURE.with(|c| *c.borrow_mut() = CaptureSlot::Done(path));
    Ok(())
}

fn int(x: usize) -> Result<i32> {
    Ok(i32::try_from(x)?)
}

/// `x` unchanged, depending on `prev`: one element of `prev` compared with +inf (false for any finite value, -inf
/// and NaN) selects between zeros and `x`.
pub(super) fn link(x: &Array, prev: &Array) -> Result<Array> {
    let flat = ops::reshape(prev, &[-1])?;
    let e = ops::astype(&ops::slice(&flat, &[0], &[1], &[1])?, Dtype::F32)?;
    let big = Array::from_slice(&[f32::INFINITY], &[1]);
    let c = ops::greater(&e, &big)?;
    ops::where_(&c, &ops::zeros(&[1], x.dtype())?, x)
}

fn two(v: Vec<Array>) -> Result<(Array, Array)> {
    let mut it = v.into_iter();
    match (it.next(), it.next(), it.next()) {
        (Some(a), Some(b), None) => Ok((a, b)),
        _ => bail!("expected two outputs"),
    }
}

/// `n` random bytes: `lo..=hi` per byte when `range` is Some, else the finite fp8 / fp4 pattern (`b & 0x87 | 0x30`).
fn bytes(rng: &mut Rng, n: usize, range: Option<(u8, u8)>) -> Vec<u8> {
    let mut v = Vec::with_capacity(n + 8);
    while v.len() < n {
        v.extend_from_slice(&rng.next_u64().to_le_bytes());
    }
    v.truncate(n);
    for b in &mut v {
        *b = match range {
            Some((lo, hi)) => lo + *b % (hi - lo + 1),
            None => (*b & 0x87) | 0x30,
        };
    }
    v
}

/// `rows` rows of `width` bytes tiled from `BASE_ROWS` random ones, in memory of its own. `scales`: the last bytes of
/// each row take `lo..=hi` instead (e8m0 scale bytes).
fn tiled(
    rng: &mut Rng,
    rows: usize,
    width: usize,
    scales: Option<(usize, u8, u8)>,
) -> Result<Array> {
    let base_rows = rows.clamp(1, BASE_ROWS);
    let mut b = bytes(rng, base_rows * width, None);
    if let Some((n, lo, hi)) = scales {
        let s = bytes(rng, base_rows * n, Some((lo, hi)));
        for r in 0..base_rows {
            b[r * width + width - n..(r + 1) * width].copy_from_slice(&s[r * n..(r + 1) * n]);
        }
    }
    let base = Array::from_slice(&b, &[int(base_rows)?, int(width)?]);
    let out = if rows <= base_rows {
        ops::concatenate(&[&base], 0)?
    } else {
        let reps = rows.div_ceil(base_rows);
        let all = ops::concatenate(&vec![&base; reps], 0)?;
        ops::slice(&all, &[0, 0], &[int(rows)?, int(width)?], &[1, 1])?
    };
    let out = ops::reshape(&out, &[1, int(rows)?, int(width)?])?;
    eval(&[&out])?;
    Ok(out)
}

impl Probe {
    /// The kernels of one rank of `size` for `cfg`.
    pub fn new(cfg: Config, size: usize) -> Result<Self> {
        let t = &cfg.text_config;
        let dims = AttnDims {
            q_lora: t.q_lora_rank,
            head_dim: cfg.head_dim(),
            rope_dim: cfg.rope_head_dim(),
            heads: cfg.heads_local(size),
            o_lora: t.o_lora_rank,
            o_groups: cfg.o_groups_local(size),
            dim: cfg.dim(),
        };
        ensure!(
            dims.heads.is_multiple_of(8) && dims.head_dim == 512 && cfg.window() == WINDOW,
            "the bq attention probe wants 8-head groups, head_dim 512 and window {WINDOW}, got {dims:?}"
        );
        ensure!(
            cfg.index_head_dim() == 128 && t.index_n_heads >= 8,
            "the index probe wants index_head_dim 128 and at least 8 heads"
        );
        let sources = cfg
            .kv_source_layers()
            .iter()
            .map(|&l| (l, cfg.compress_ratio(l)))
            .collect();
        let sink = Array::from_slice(&vec![0.5f32; dims.heads], &[int(dims.heads)?]);
        let scalep = Array::from_slice(&[scalep_value(dims.head_dim)], &[1]);
        let dummy_u8 = Array::from_slice(&[0u8; 8], &[8]);
        let dummy_i32 = Array::from_slice(&[0i32; 8], &[8]);
        eval(&[&sink, &scalep, &dummy_u8, &dummy_i32])?;
        Ok(Self {
            scores: ATTN_SCORES.build()?,
            pv: ATTN_PV.build()?,
            merge: O_MERGE.build()?,
            mq: MqAttn::new(dims, WINDOW)?,
            index: IndexKernels::new()?,
            ragged: IndexRagged::new()?,
            cfg,
            dims,
            sink,
            scalep,
            dummy_u8,
            dummy_i32,
            sources,
        })
    }

    /// Whether the layers of every KV source read its ratio's rows (the shared arrays' sizes).
    fn source_of(&self, layer: usize) -> Option<usize> {
        let s = self.cfg.kv_source(layer)?;
        self.sources.iter().position(|&(l, _)| l == s)
    }

    /// The random streams of a context: `streams` of them, in memory of their own.
    pub fn pool(&self, ctx: usize, streams: usize, seed: u64) -> Result<Pool> {
        let mut rng = Rng::new(seed ^ ctx as u64);
        let d = &self.dims;
        let (prow, krow) = (d.pooled_row(), self.index_row());
        let (mut pooled, mut index_k) = (Vec::new(), Vec::new());
        for _ in 0..streams {
            let (mut p, mut k) = (Vec::new(), Vec::new());
            for &(_, ratio) in &self.sources {
                let n = ctx / ratio;
                p.push(tiled(&mut rng, n, prow, None)?);
                k.push(tiled(&mut rng, n, krow, Some((4, 119, 126)))?);
            }
            pooled.push(p);
            index_k.push(k);
        }
        Ok(Pool {
            ctx,
            pooled,
            index_k,
        })
    }

    fn index_row(&self) -> usize {
        let dim = self.cfg.index_head_dim();
        dim / INDEX_ROW_DIV.0 + dim / INDEX_ROW_DIV.1
    }

    /// The attention arms' cases of one layout at the pool's context: each part of the bq path, and the join.
    pub fn attn_cases(
        &self,
        arm: AttnArm,
        pool: &Pool,
        layout: &[usize],
        reps: usize,
        warmup: usize,
    ) -> Result<Vec<PartTime>> {
        match arm {
            AttnArm::Bq => self.bq_cases(pool, layout, reps, warmup),
            AttnArm::Mq => self.mq_cases(pool, layout, reps, warmup),
        }
    }

    /// The index arms' cases of one layout at the pool's context.
    pub fn index_cases(
        &self,
        arm: IndexArm,
        pool: &Pool,
        layout: &[usize],
        reps: usize,
        warmup: usize,
    ) -> Result<Vec<PartTime>> {
        match arm {
            IndexArm::Native => self.native_cases(pool, layout, reps, warmup),
            IndexArm::Ragged => self.ragged_cases(pool, layout, reps, warmup),
        }
    }

    // ---- attention ----

    /// The layers' bq inputs for the layout's rows: per-query windows, the streams' pooled rows joined (with each
    /// stream's offset), 512 random selected ids per query.
    fn attn_layers(&self, pool: &Pool, layout: &[usize]) -> Result<Vec<AttnLayer>> {
        let d = &self.dims;
        let n: usize = layout.iter().sum();
        ensure!(layout.len() <= pool.pooled.len(), "pool of too few streams");
        let mut rng = Rng::new(0x61747462 ^ n as u64);
        let topk = self.cfg.text_config.index_topk;
        let mut layers = Vec::new();
        // one join and one selection per source / index source layer
        let mut joined: Vec<Option<Array>> = vec![None; self.sources.len()];
        let mut ids: std::collections::BTreeMap<usize, Array> = Default::default();
        let wi_row: Vec<i32> = (0..WINDOW as i32).collect();
        let wi = Array::from_slice(&wi_row.repeat(n), &[int(n)?, int(WINDOW)?]);
        for l in 0..self.cfg.n_layers() {
            let (wrow, win) = (d.window_row(), WINDOW + 1);
            let mut w = bytes(&mut rng, n * win * wrow, None);
            let sc = bytes(&mut rng, n * win * (d.head_dim / 32), Some((119, 126)));
            for (r, s) in w.chunks_mut(wrow).zip(sc.chunks(d.head_dim / 32)) {
                r[d.head_dim..].copy_from_slice(s);
            }
            let window = Array::from_slice(&w, &[int(n)?, int(win)?, int(wrow)?]);
            eval(&[&window])?;
            let Some(src) = self.source_of(l) else {
                let meta: Vec<i32> = (0..n)
                    .flat_map(|_| [WINDOW, 0, WINDOW, 0, 2, 0, 1, 2])
                    .map(|x| x as i32)
                    .collect();
                layers.push(AttnLayer {
                    window,
                    wi: wi.clone(),
                    pooled: self.dummy_u8.clone(),
                    ci: self.dummy_i32.clone(),
                    meta: Array::from_slice(&meta, &[int(n)?, 8]),
                    shape: BqShape {
                        rows: n,
                        window: WINDOW,
                        pooled: 0,
                        cmax: 0,
                        nbmax: 2,
                        windows: Windows::PerQuery,
                    },
                });
                continue;
            };
            let nrows = pool.ctx / self.sources[src].1;
            let pooled = match &joined[src] {
                Some(p) => p.clone(),
                None => {
                    let parts: Vec<&Array> = layout
                        .iter()
                        .enumerate()
                        .map(|(s, _)| &pool.pooled[s][src])
                        .collect();
                    let j =
                        ops::reshape(&ops::concatenate(&parts, 1)?, &[-1, int(d.pooled_row())?])?;
                    eval(&[&j])?;
                    joined[src] = Some(j.clone());
                    j
                }
            };
            let isrc = self.cfg.index_source(l).unwrap_or(l);
            let ci = match ids.get(&isrc) {
                Some(c) => c.clone(),
                None => {
                    let cs = topk.min(nrows);
                    let mut all = Vec::with_capacity(n * topk);
                    for &r in layout {
                        for _ in 0..r {
                            let mut v: Vec<i32> = (0..cs)
                                .map(|_| (rng.next_u64() % nrows as u64) as i32)
                                .collect();
                            v.sort_unstable();
                            v.resize(topk, -1);
                            all.extend(v);
                        }
                    }
                    let c = Array::from_slice(&all, &[int(n)?, int(topk)?]);
                    eval(&[&c])?;
                    ids.insert(isrc, c.clone());
                    c
                }
            };
            let cs = topk.min(nrows);
            let nb = key_blocks(WINDOW, cs);
            let mut meta = Vec::with_capacity(n * 8);
            for (s, &r) in layout.iter().enumerate() {
                for _ in 0..r {
                    meta.extend(
                        [WINDOW, cs, WINDOW, nrows, nb, s * nrows, topk, nb].map(|x| x as i32),
                    );
                }
            }
            layers.push(AttnLayer {
                window,
                wi: wi.clone(),
                shape: BqShape {
                    rows: n,
                    window: WINDOW,
                    pooled: pooled.shape()[0] as usize,
                    cmax: topk,
                    nbmax: nb,
                    windows: Windows::PerQuery,
                },
                pooled,
                ci,
                meta: Array::from_slice(&meta, &[int(n)?, 8]),
            });
        }
        Ok(layers)
    }

    fn run_scores(&self, l: &AttnLayer, q: &Array, scalep: &Array) -> Result<(Array, Array)> {
        let spec = attn_scores_spec(&self.dims, &l.shape)?;
        let inputs = [q, &l.window, &l.pooled, &l.wi, &l.ci, &l.meta, scalep];
        two(spec.call(&self.scores, &inputs)?)
    }

    fn run_pv(&self, l: &AttnLayer, s: &Array, bmax: &Array) -> Result<(Array, Array)> {
        let spec = attn_pv_spec(&self.dims, &l.shape)?;
        let inputs = [&l.window, &l.pooled, &l.wi, &l.ci, &l.meta, s, bmax];
        two(spec.call(&self.pv, &inputs)?)
    }

    fn run_merge(
        &self,
        l: &AttnLayer,
        pv: &Array,
        den: &Array,
        bmax: &Array,
        cs: &(Array, Array),
    ) -> Result<Array> {
        let spec = o_merge_spec(&self.dims, l.shape.rows, l.shape.nbmax)?;
        let inputs = [pv, den, bmax, &self.sink, &l.meta, &cs.0, &cs.1];
        spec.call(&self.merge, &inputs)?
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("o_merge: no output"))
    }

    fn bq_cases(
        &self,
        pool: &Pool,
        layout: &[usize],
        reps: usize,
        warmup: usize,
    ) -> Result<Vec<PartTime>> {
        let d = &self.dims;
        let n: usize = layout.iter().sum();
        let layers = self.attn_layers(pool, layout)?;
        let mut rng = Rng::new(0x71);
        let q0 = rng.bf16_array(&[int(n)?, int(d.heads * d.head_dim)?], 1.0)?;
        let half = int(d.rope_dim / 2)?;
        let cs = (
            rng.f32_array(&[int(n)?, half], 1.0),
            rng.f32_array(&[int(n)?, half], 1.0),
        );
        eval(&[&q0, &cs.0, &cs.1])?;
        // the layers' intermediate results, computed once
        let mut pre = Vec::new();
        let mut q = q0.clone();
        for l in &layers {
            let (s, bmax) = self.run_scores(l, &q, &self.scalep)?;
            let (pv, den) = self.run_pv(l, &s, &bmax)?;
            let oq = self.run_merge(l, &pv, &den, &bmax, &cs)?;
            q = ops::astype(&ops::reshape(&oq, &q0.shape())?, Dtype::BF16)?;
            eval(&[&s, &bmax, &pv, &den, &q])?;
            pre.push((s, bmax, pv, den));
        }
        // 2 FLOPs per multiply-add: q.k and p.v over the 64-key blocks of every layer
        let keys: f64 = layers
            .iter()
            .map(|l| (l.shape.nbmax * 64) as f64 * n as f64)
            .sum();
        let flops = 2.0 * (d.heads * d.head_dim) as f64 * keys;
        let mut out = Vec::new();
        let mut part = |part: &'static str,
                        flops: f64,
                        kernel: &mut dyn FnMut(bool) -> Result<Vec<Array>>,
                        links: bool|
         -> Result<()> {
            let t = measure(reps, warmup, links, kernel)?;
            out.push(PartTime {
                part,
                class: "all".into(),
                layers: layers.len(),
                eval_ms: t.0,
                wall_ms: t.1,
                link_ms: t.2,
                flops,
                bytes: 0.0,
            });
            Ok(())
        };
        part(
            "bq_all",
            2.0 * flops,
            &mut |_| {
                let mut q = q0.clone();
                for l in &layers {
                    let (s, bmax) = self.run_scores(l, &q, &self.scalep)?;
                    let (pv, den) = self.run_pv(l, &s, &bmax)?;
                    let oq = self.run_merge(l, &pv, &den, &bmax, &cs)?;
                    q = ops::astype(&ops::reshape(&oq, &q0.shape())?, Dtype::BF16)?;
                }
                Ok(vec![q])
            },
            false,
        )?;
        part(
            "bq_scores",
            flops,
            &mut |kernel| {
                let mut prev = self.scalep.clone();
                for l in &layers {
                    let sp = link(&self.scalep, &prev)?;
                    prev = if kernel {
                        self.run_scores(l, &q0, &sp)?.0
                    } else {
                        sp
                    };
                }
                Ok(vec![prev])
            },
            true,
        )?;
        part(
            "bq_pv",
            flops,
            &mut |kernel| {
                let mut prev = self.scalep.clone();
                for (l, p) in layers.iter().zip(&pre) {
                    let bmax = link(&p.1, &prev)?;
                    prev = if kernel {
                        self.run_pv(l, &p.0, &bmax)?.1
                    } else {
                        bmax
                    };
                }
                Ok(vec![prev])
            },
            true,
        )?;
        part(
            "bq_o_merge",
            0.0,
            &mut |kernel| {
                let mut prev = self.scalep.clone();
                for (l, p) in layers.iter().zip(&pre) {
                    let den = link(&p.3, &prev)?;
                    prev = if kernel {
                        self.run_merge(l, &p.2, &den, &p.1, &cs)?
                    } else {
                        den
                    };
                }
                Ok(vec![prev])
            },
            true,
        )?;
        let mut parts = out;
        parts.push(self.concat_case(pool, layout, reps, warmup)?);
        Ok(parts)
    }

    /// The streams' pooled rows and selected ids joined into one array per layer, as a ragged call's input is built
    /// (no memo across layers), grouped so that one evaluation holds at most [`CONCAT_GROUP_BYTES`].
    fn concat_case(
        &self,
        pool: &Pool,
        layout: &[usize],
        reps: usize,
        warmup: usize,
    ) -> Result<PartTime> {
        let d = &self.dims;
        let topk = int(self.cfg.text_config.index_topk)?;
        let layers: Vec<usize> = (0..self.cfg.n_layers())
            .filter(|&l| self.source_of(l).is_some())
            .collect();
        let ci: Vec<Array> = layout
            .iter()
            .map(|&r| ops::full(&[int(r)?, topk], 0.0, Dtype::I32))
            .collect::<Result<_>>()?;
        let mut bytes_total = 0usize;
        for &l in &layers {
            let src = self.source_of(l).unwrap_or(0);
            bytes_total += layout.len() * pool.ctx / self.sources[src].1 * d.pooled_row();
        }
        let (mut eval_ms, mut wall_ms) = (Vec::new(), Vec::new());
        for i in 0..warmup.max(1) + reps {
            let (mut we, mut ee) = (0.0, 0.0);
            let mut held: Vec<Array> = Vec::new();
            let mut held_bytes = 0usize;
            let flush = |held: &mut Vec<Array>, ee: &mut f64| -> Result<()> {
                let t = Timer::start();
                eval(&held.iter().collect::<Vec<_>>())?;
                *ee += t.wall_ms();
                held.clear();
                Ok(())
            };
            for &l in &layers {
                let src = self.source_of(l).unwrap_or(0);
                let t = Timer::start();
                let parts: Vec<&Array> = (0..layout.len()).map(|s| &pool.pooled[s][src]).collect();
                let j = ops::concatenate(&parts, 1)?;
                let c = ops::concatenate(&ci.iter().collect::<Vec<_>>(), 0)?;
                we += t.wall_ms();
                held_bytes += layout.len() * pool.ctx / self.sources[src].1 * d.pooled_row();
                held.push(j);
                held.push(c);
                if held_bytes >= CONCAT_GROUP_BYTES {
                    flush(&mut held, &mut ee)?;
                    held_bytes = 0;
                }
            }
            flush(&mut held, &mut ee)?;
            if i >= warmup.max(1) {
                eval_ms.push(ee);
                wall_ms.push(we + ee);
            }
        }
        Ok(PartTime {
            part: "concat",
            class: "all".into(),
            layers: layers.len(),
            eval_ms,
            wall_ms,
            link_ms: Vec::new(),
            flops: 0.0,
            bytes: bytes_total as f64,
        })
    }

    // ---- attention: the multi-query kernels ----

    /// The layers' mq inputs for the layout's rows: per stream a random window block [1, window + R, row]; per source
    /// layer each query's random selected pooled rows (as [`Self::attn_layers`]' ids) gathered into one joined part,
    /// once per index source (the parts, which the layers name by index). With each layer its bq twin: the same rows
    /// as per-query windows cut from the blocks and the same joined part, for the byte comparison.
    fn mq_layers(
        &self,
        pool: &Pool,
        layout: &[usize],
    ) -> Result<(Vec<CompressedParts>, Vec<MqLayer>)> {
        let d = &self.dims;
        let n: usize = layout.iter().sum();
        ensure!(layout.len() <= pool.pooled.len(), "pool of too few streams");
        let mut rng = Rng::new(0x6d71 ^ n as u64);
        let topk = self.cfg.text_config.index_topk;
        let wrow = d.window_row();
        let mut all_parts: Vec<CompressedParts> = Vec::new();
        let mut joined: std::collections::BTreeMap<usize, usize> = Default::default();
        let wi_row: Vec<i32> = (0..WINDOW as i32).collect();
        let wi = Array::from_slice(&wi_row.repeat(n), &[int(n)?, int(WINDOW)?]);
        let pad_row = ops::zeros(&[1, 1, int(wrow)?], Dtype::U8)?;
        let mut layers = Vec::new();
        for l in 0..self.cfg.n_layers() {
            let mut blocks = Vec::with_capacity(layout.len());
            let mut windows = Vec::with_capacity(n);
            for &r in layout {
                let rows = WINDOW + r;
                let mut w = bytes(&mut rng, rows * wrow, None);
                let sc = bytes(&mut rng, rows * (d.head_dim / 32), Some((119, 126)));
                for (row, s) in w.chunks_mut(wrow).zip(sc.chunks(d.head_dim / 32)) {
                    row[d.head_dim..].copy_from_slice(s);
                }
                let block = Array::from_slice(&w, &[1, int(rows)?, int(wrow)?]);
                for j in 0..r {
                    let win = ops::slice(
                        &block,
                        &[0, int(j + 1)?, 0],
                        &[1, int(j + 1 + WINDOW)?, int(wrow)?],
                        &[1, 1, 1],
                    )?;
                    windows.push(ops::concatenate(&[&win, &pad_row], 1)?);
                }
                blocks.push(block);
            }
            let window = ops::concatenate(&windows.iter().collect::<Vec<_>>(), 0)?;
            eval(&[&window])?;
            let pi = match self.source_of(l) {
                None => None,
                Some(src) => {
                    let isrc = self.cfg.index_source(l).unwrap_or(l);
                    if let std::collections::btree_map::Entry::Vacant(e) = joined.entry(isrc) {
                        let nrows = pool.ctx / self.sources[src].1;
                        let cs = topk.min(nrows);
                        let mut per = Vec::with_capacity(n);
                        for (s, &r) in layout.iter().enumerate() {
                            for _ in 0..r {
                                let mut v: Vec<i32> = (0..cs)
                                    .map(|_| (rng.next_u64() % nrows as u64) as i32)
                                    .collect();
                                v.sort_unstable();
                                per.push((
                                    &pool.pooled[s][src],
                                    Array::from_slice(&v, &[1, 1, int(cs)?]),
                                ));
                            }
                        }
                        let refs: Vec<(&Array, &Array)> =
                            per.iter().map(|(p, i)| (*p, i)).collect();
                        let p = CompressedParts::per_token(&refs)?;
                        let mut arrs = vec![p.indices()];
                        arrs.extend(p.pooled());
                        eval(&arrs)?;
                        e.insert(all_parts.len());
                        all_parts.push(p);
                    }
                    Some(joined[&isrc])
                }
            };
            let parts = pi.map(|i| &all_parts[i]);
            let block_refs: Vec<&Array> = blocks.iter().collect();
            let batch = self.mq.batch(&block_refs, parts)?;
            let twin = match parts {
                None => {
                    let meta: Vec<i32> = (0..n)
                        .flat_map(|_| [WINDOW, 0, WINDOW, 0, 2, 0, 1, 2])
                        .map(|x| x as i32)
                        .collect();
                    AttnLayer {
                        window,
                        wi: wi.clone(),
                        pooled: self.dummy_u8.clone(),
                        ci: self.dummy_i32.clone(),
                        meta: Array::from_slice(&meta, &[int(n)?, 8]),
                        shape: BqShape {
                            rows: n,
                            window: WINDOW,
                            pooled: 0,
                            cmax: 0,
                            nbmax: 2,
                            windows: Windows::PerQuery,
                        },
                    }
                }
                Some(p) => {
                    let (ncs, cs, offs) = p.layout();
                    let cmax = p.indices().shape()[1] as usize;
                    let nbs: Vec<usize> = cs.iter().map(|&c| key_blocks(WINDOW, c)).collect();
                    let nbmax = nbs.iter().copied().max().unwrap_or(1);
                    let meta = (0..n)
                        .flat_map(|r| [WINDOW, cs[r], WINDOW, ncs[r], nbs[r], offs[r], cmax, nbmax])
                        .map(int)
                        .collect::<Result<Vec<i32>>>()?;
                    let pooled = p.pooled().unwrap_or(&self.dummy_u8).clone();
                    AttnLayer {
                        window,
                        wi: wi.clone(),
                        shape: BqShape {
                            rows: n,
                            window: WINDOW,
                            pooled: p.pooled().map_or(0, |a| a.shape()[0] as usize),
                            cmax,
                            nbmax,
                            windows: Windows::PerQuery,
                        },
                        pooled,
                        ci: p.indices().clone(),
                        meta: Array::from_slice(&meta, &[int(n)?, 8]),
                    }
                }
            };
            layers.push(MqLayer {
                blocks,
                parts: pi,
                batch,
                twin,
            });
        }
        Ok((all_parts, layers))
    }

    /// The mq path's cases: every layer's output byte-compared with its bq twin's first, then the chained layers
    /// (`mq_all`), and each kernel alone (`mq_scores`, `mq_pv_merge`).
    fn mq_cases(
        &self,
        pool: &Pool,
        layout: &[usize],
        reps: usize,
        warmup: usize,
    ) -> Result<Vec<PartTime>> {
        let d = &self.dims;
        let n: usize = layout.iter().sum();
        let (all_parts, layers) = self.mq_layers(pool, layout)?;
        let mut rng = Rng::new(0x71);
        let q0 = rng.bf16_array(&[int(n)?, int(d.heads * d.head_dim)?], 1.0)?;
        let half = int(d.rope_dim / 2)?;
        let cs = (
            rng.f32_array(&[int(n)?, half], 1.0),
            rng.f32_array(&[int(n)?, half], 1.0),
        );
        eval(&[&q0, &cs.0, &cs.1])?;
        let mut pre = Vec::new();
        for (li, l) in layers.iter().enumerate() {
            let (batch, twin) = (&l.batch, &l.twin);
            let (s, bmax) = self.mq.scores(&q0, batch)?;
            let blocks: Vec<&Array> = l.blocks.iter().collect();
            let parts = l.parts.map(|i| &all_parts[i]);
            let oq = self
                .mq
                .attention(&q0, &blocks, parts, &self.sink, &cs.0, &cs.1)?;
            let (bs, bb) = self.run_scores(twin, &q0, &self.scalep)?;
            let (pv, den) = self.run_pv(twin, &bs, &bb)?;
            let want = self.run_merge(twin, &pv, &den, &bb, &cs)?;
            eval(&[&s, &bmax, &oq, &want])?;
            let bits = |a: &Array| -> Result<Vec<u32>> {
                Ok(a.to_vec::<f32>()?.iter().map(|x| x.to_bits()).collect())
            };
            ensure!(
                bits(&oq)? == bits(&want)?,
                "mq attention differs from bq at layer {li}"
            );
            pre.push((s, bmax));
        }
        let keys: f64 = layers
            .iter()
            .map(|l| (l.twin.shape.nbmax * 64) as f64 * n as f64)
            .sum();
        let flops = 2.0 * (d.heads * d.head_dim) as f64 * keys;
        let mut out = Vec::new();
        let mut part = |part: &'static str,
                        flops: f64,
                        kernel: &mut dyn FnMut(bool) -> Result<Vec<Array>>,
                        links: bool|
         -> Result<()> {
            let t = measure(reps, warmup, links, kernel)?;
            out.push(PartTime {
                part,
                class: "all".into(),
                layers: layers.len(),
                eval_ms: t.0,
                wall_ms: t.1,
                link_ms: t.2,
                flops,
                bytes: 0.0,
            });
            Ok(())
        };
        part(
            "mq_all",
            2.0 * flops,
            &mut |_| {
                let mut q = q0.clone();
                for MqLayer { batch, .. } in &layers {
                    let (s, bmax) = self.mq.scores(&q, batch)?;
                    let oq = self
                        .mq
                        .pv_merge(batch, &s, &bmax, &self.sink, &cs.0, &cs.1)?;
                    q = ops::astype(&oq, Dtype::BF16)?;
                }
                Ok(vec![q])
            },
            false,
        )?;
        part(
            "mq_scores",
            flops,
            &mut |kernel| {
                let mut prev = self.scalep.clone();
                for MqLayer { batch, .. } in &layers {
                    let q = link(&q0, &prev)?;
                    prev = if kernel {
                        self.mq.scores(&q, batch)?.0
                    } else {
                        q
                    };
                }
                Ok(vec![prev])
            },
            true,
        )?;
        part(
            "mq_pv_merge",
            flops,
            &mut |kernel| {
                let mut prev = self.scalep.clone();
                for (MqLayer { batch, .. }, p) in layers.iter().zip(&pre) {
                    let bmax = link(&p.1, &prev)?;
                    prev = if kernel {
                        self.mq
                            .pv_merge(batch, &p.0, &bmax, &self.sink, &cs.0, &cs.1)?
                    } else {
                        bmax
                    };
                }
                Ok(vec![prev])
            },
            true,
        )?;
        Ok(out)
    }
    // ---- index ----

    /// The index layers by how they score: full scans by ratio, the full scan that also selects the candidate
    /// blocks, candidate layers.
    fn index_classes(&self) -> Vec<IndexClass> {
        let cand = self.cfg.candidate_source_layer();
        let mut classes: Vec<IndexClass> = Vec::new();
        for &l in self.cfg.index_source_layers() {
            let sel = Selection::of(l, cand);
            let name = match sel {
                Selection::Full => format!("full_r{}", self.cfg.compress_ratio(l)),
                Selection::FullWithBlocks => format!("full_blocks_r{}", self.cfg.compress_ratio(l)),
                Selection::Candidates => "cand".to_string(),
            };
            match classes.iter_mut().find(|c| c.name == name) {
                Some(c) => c.layers.push(l),
                None => classes.push(IndexClass {
                    name,
                    layers: vec![l],
                    sel,
                }),
            }
        }
        classes
    }

    fn index_streams(
        &self,
        ctx: usize,
        layout: &[usize],
        width: usize,
    ) -> Result<Vec<IndexStream>> {
        let t = &self.cfg.text_config;
        let (heads, dim) = (int(t.index_n_heads)?, int(self.cfg.index_head_dim())?);
        let mut rng = Rng::new(0x1d5);
        let mut v = Vec::new();
        for &r in layout {
            // fp4-rounded, as the index query is (the fp4 act-quant)
            let q = self
                .index
                .fp4_act
                .call(&rng.bf16_array(&[1, int(r)?, heads, dim], 1.0)?)?;
            let w = ops::abs(&rng.f32_array(&[1, int(r)?, heads], 0.2))?;
            let mut cands = Vec::with_capacity(r * width);
            let block = t.candidate_block_size;
            let nblocks = ctx.div_ceil(block);
            for _ in 0..r {
                let want = width / block;
                let mut set = std::collections::BTreeSet::new();
                while set.len() < want.min(nblocks) {
                    set.insert((rng.next_u64() % nblocks as u64) as usize);
                }
                let mut row: Vec<i32> = set
                    .iter()
                    .flat_map(|&b| (0..block).map(move |k| (b * block + k) as i32))
                    .map(|k| if (k as usize) < ctx { k } else { -1 })
                    .collect();
                row.resize(width, -1);
                cands.extend(row);
            }
            let candidates = Array::from_slice(&cands, &[1, int(r)?, int(width)?]);
            eval(&[&q, &w, &candidates])?;
            v.push(IndexStream {
                rows: r,
                start: int(ctx - r)?,
                q,
                weights: w,
                candidates,
            });
        }
        Ok(v)
    }

    fn native_cases(
        &self,
        pool: &Pool,
        layout: &[usize],
        reps: usize,
        warmup: usize,
    ) -> Result<Vec<PartTime>> {
        let t = &self.cfg.text_config;
        let (heads, dim) = (t.index_n_heads as f64, self.cfg.index_head_dim() as f64);
        let (topk, block) = (int(t.index_topk)?, int(t.candidate_block_size)?);
        let ctx = pool.ctx;
        let cand_width = t.candidate_topk_blocks.min(ctx.div_ceil(block as usize)) * block as usize;
        let streams = self.index_streams(ctx, layout, cand_width)?;
        let mut out = Vec::new();
        for class in self.index_classes() {
            let cands = class.sel == Selection::Candidates;
            // the key arrays and ratio each layer reads
            let keys_of = |l: usize, s: usize| -> Result<&Array> {
                let src = self
                    .source_of(l)
                    .ok_or_else(|| anyhow::anyhow!("layer {l}: no KV source"))?;
                Ok(&pool.index_k[s][src])
            };
            let ratio = |l: usize| int(self.cfg.compress_ratio(l));
            let width_of = |l: usize, s: usize| -> Result<usize> {
                Ok(if cands {
                    cand_width
                } else {
                    keys_of(l, s)?.shape()[1] as usize
                })
            };
            let scores_of = |l: usize, st: &IndexStream, s: usize, w: &Array| -> Result<Array> {
                self.index.scores.call(
                    &st.q,
                    keys_of(l, s)?,
                    w,
                    st.start,
                    ratio(l)?,
                    cands.then_some(&st.candidates),
                    0,
                )
            };
            // precomputed scores of every layer and stream
            let mut pre: Vec<Vec<Array>> = Vec::new();
            let mut flops = 0.0;
            for &l in &class.layers {
                let mut per = Vec::new();
                for (s, st) in streams.iter().enumerate() {
                    let sc = scores_of(l, st, s, &st.weights)?;
                    eval(&[&sc])?;
                    flops += 2.0 * heads * dim * (st.rows * width_of(l, s)?) as f64;
                    per.push(sc);
                }
                pre.push(per);
            }
            let layers = class.layers.len();
            let mut push = |part: &'static str,
                            flops: f64,
                            links: bool,
                            f: &mut dyn FnMut(bool) -> Result<Vec<Array>>|
             -> Result<()> {
                let t = measure(reps, warmup, links, f)?;
                out.push(PartTime {
                    part,
                    class: class.name.clone(),
                    layers,
                    eval_ms: t.0,
                    wall_ms: t.1,
                    link_ms: t.2,
                    flops,
                    bytes: 0.0,
                });
                Ok(())
            };
            push("index_scores", flops, true, &mut |kernel| {
                let mut prev = streams[0].weights.clone();
                for &l in &class.layers {
                    for (s, st) in streams.iter().enumerate() {
                        let w = link(&st.weights, &prev)?;
                        prev = if kernel { scores_of(l, st, s, &w)? } else { w };
                    }
                }
                Ok(vec![prev])
            })?;
            // the scores of the layer padded to the widest stream and joined into [1, N, widest]
            let padded = |l: usize, per: &[Array]| -> Result<(Array, Array)> {
                let widest = (0..per.len())
                    .map(|s| width_of(l, s))
                    .collect::<Result<Vec<_>>>()?;
                let widest = widest.into_iter().max().unwrap_or(0);
                pad_concat(per, &streams, widest, cands)
            };
            let counts = |w: usize| -> Result<i32> { Ok(topk.min(int(w)?)) };
            let mut joined = Vec::new();
            for (&l, per) in class.layers.iter().zip(&pre) {
                let (sc, ca) = padded(l, per)?;
                eval(&[&sc, &ca])?;
                joined.push((sc, ca));
            }
            push("pad_concat", 0.0, false, &mut |_| {
                let mut all = Vec::new();
                for (&l, per) in class.layers.iter().zip(&pre) {
                    all.push(padded(l, per)?.0);
                }
                Ok(all)
            })?;
            push("select", 0.0, true, &mut |kernel| {
                let mut prev = joined[0].0.clone();
                for j in &joined {
                    let sc = link(&j.0, &prev)?;
                    prev = if kernel {
                        let width = sc.shape()[2] as usize;
                        self.index
                            .select
                            .call(&sc, counts(width)?, cands.then_some(&j.1))?
                    } else {
                        sc
                    };
                }
                Ok(vec![prev])
            })?;
            if class.sel == Selection::FullWithBlocks {
                push("tile_topk", 0.0, true, &mut |kernel| {
                    let mut prev = streams[0].weights.clone();
                    for (&l, per) in class.layers.iter().zip(&pre) {
                        for (st, sc) in streams.iter().zip(per) {
                            let sc = link(sc, &prev)?;
                            prev = if kernel {
                                let sel = TileSelect {
                                    count: int(t.candidate_topk_blocks)?,
                                    block,
                                    offset: 0,
                                    latest: Some((st.start, ratio(l)?)),
                                };
                                self.index.tile_topk.call(&sc, &sel)?.0
                            } else {
                                sc
                            };
                        }
                    }
                    Ok(vec![prev])
                })?;
            }
        }
        Ok(out)
    }

    /// The ragged arm: per layer one `IndexRagged::scores` dispatch for every stream's rows (no padding or join) and
    /// one select over its output; layer 20's tile top-k per stream on its rows of the ragged scores. Before timing,
    /// each layer class's scores are compared byte for byte with the native kernel's per stream.
    fn ragged_cases(
        &self,
        pool: &Pool,
        layout: &[usize],
        reps: usize,
        warmup: usize,
    ) -> Result<Vec<PartTime>> {
        let t = &self.cfg.text_config;
        let (heads, dim) = (t.index_n_heads as f64, self.cfg.index_head_dim() as f64);
        let (topk, block) = (int(t.index_topk)?, int(t.candidate_block_size)?);
        let ctx = pool.ctx;
        let cand_width = t.candidate_topk_blocks.min(ctx.div_ceil(block as usize)) * block as usize;
        let streams = self.index_streams(ctx, layout, cand_width)?;
        let mut out = Vec::new();
        for class in self.index_classes() {
            let cands = class.sel == Selection::Candidates;
            let ratio = |l: usize| int(self.cfg.compress_ratio(l));
            let keys_of = |l: usize, s: usize| -> Result<&Array> {
                let src = self
                    .source_of(l)
                    .ok_or_else(|| anyhow::anyhow!("layer {l}: no KV source"))?;
                Ok(&pool.index_k[s][src])
            };
            let scores_of = |l: usize, ws: &[Array]| -> Result<RaggedScores> {
                let rows = streams
                    .iter()
                    .enumerate()
                    .map(|(s, st)| {
                        Ok(RaggedIndexRows {
                            rows: int(st.rows)?,
                            keys: keys_of(l, s)?,
                            start: st.start,
                            key_start: 0,
                            candidates: cands.then_some(&st.candidates),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let q: Vec<&Array> = streams.iter().map(|s| &s.q).collect();
                let q = ops::concatenate(&q, 1)?;
                let weights = ops::concatenate(&ws.iter().collect::<Vec<_>>(), 1)?;
                self.ragged.scores(&q, &weights, &rows, ratio(l)?)
            };
            let weights: Vec<Array> = streams.iter().map(|s| s.weights.clone()).collect();
            let mut pre = Vec::new();
            let mut flops = 0.0;
            for &l in &class.layers {
                let sc = scores_of(l, &weights)?;
                eval(&[&sc.scores])?;
                for (s, st) in streams.iter().enumerate() {
                    flops += 2.0 * heads * dim * (st.rows as f64) * f64::from(sc.widths[s]);
                }
                pre.push(sc);
            }
            // the bytes of each stream's rows against the native kernel's, at the class's first layer
            let l = class.layers[0];
            for (s, st) in streams.iter().enumerate() {
                let native = self.index.scores.call(
                    &st.q,
                    keys_of(l, s)?,
                    &st.weights,
                    st.start,
                    ratio(l)?,
                    cands.then_some(&st.candidates),
                    0,
                )?;
                let mine = pre[0].stream(s)?;
                eval(&[&native, &mine])?;
                let (a, b) = (native.to_vec::<f32>()?, mine.to_vec::<f32>()?);
                let differ = a
                    .iter()
                    .zip(&b)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                ensure!(
                    a.len() == b.len() && differ == 0,
                    "class {}: stream {s}: {differ} of {} ragged scores differ from the native kernel's",
                    class.name,
                    a.len()
                );
            }
            let layers = class.layers.len();
            let mut push = |part: &'static str,
                            flops: f64,
                            f: &mut dyn FnMut(bool) -> Result<Vec<Array>>|
             -> Result<()> {
                let t = measure(reps, warmup, true, f)?;
                out.push(PartTime {
                    part,
                    class: class.name.clone(),
                    layers,
                    eval_ms: t.0,
                    wall_ms: t.1,
                    link_ms: t.2,
                    flops,
                    bytes: 0.0,
                });
                Ok(())
            };
            push("index_scores", flops, &mut |kernel| {
                let mut prev = streams[0].weights.clone();
                for &l in &class.layers {
                    let ws = streams
                        .iter()
                        .map(|st| link(&st.weights, &prev))
                        .collect::<Result<Vec<_>>>()?;
                    prev = if kernel {
                        scores_of(l, &ws)?.scores
                    } else {
                        ws[0].clone()
                    };
                }
                Ok(vec![prev])
            })?;
            push("select", 0.0, &mut |kernel| {
                let mut prev = pre[0].scores.clone();
                for sc in &pre {
                    let linked = RaggedScores {
                        scores: link(&sc.scores, &prev)?,
                        candidates: sc.candidates.clone(),
                        rows: sc.rows.clone(),
                        widths: sc.widths.clone(),
                    };
                    prev = if kernel {
                        self.ragged.select(&self.index.select, &linked, topk)?
                    } else {
                        linked.scores
                    };
                }
                Ok(vec![prev])
            })?;
            if class.sel == Selection::FullWithBlocks {
                push("tile_topk", 0.0, &mut |kernel| {
                    let mut prev = streams[0].weights.clone();
                    for (&l, sc) in class.layers.iter().zip(&pre) {
                        for (s, st) in streams.iter().enumerate() {
                            let one = link(&sc.stream(s)?, &prev)?;
                            prev = if kernel {
                                let sel = TileSelect {
                                    count: int(t.candidate_topk_blocks)?,
                                    block,
                                    offset: 0,
                                    latest: Some((st.start, ratio(l)?)),
                                };
                                self.index.tile_topk.call(&one, &sel)?.0
                            } else {
                                one
                            };
                        }
                    }
                    Ok(vec![prev])
                })?;
            }
        }
        Ok(out)
    }
}

/// The streams' scores [1, rows, width_s] padded with -inf to `widest` and joined to [1, N, widest], and with
/// `cands` their candidates [1, rows, widest] padded with -1 (else a dummy).
fn pad_concat(
    per: &[Array],
    streams: &[IndexStream],
    widest: usize,
    cands: bool,
) -> Result<(Array, Array)> {
    let neg = Array::from_slice(&[f32::NEG_INFINITY], &[]);
    let none = Array::from_slice(&[-1i32], &[]);
    let pad = |a: &Array, v: &Array| -> Result<Array> {
        let w = a.shape()[2] as usize;
        if w == widest {
            Ok(a.clone())
        } else {
            ops::pad(a, &[2], &[0], &[int(widest - w)?], v)
        }
    };
    let sc: Vec<Array> = per.iter().map(|a| pad(a, &neg)).collect::<Result<_>>()?;
    let sc = ops::concatenate(&sc.iter().collect::<Vec<_>>(), 1)?;
    let ca = if cands {
        let c: Vec<Array> = streams
            .iter()
            .map(|s| pad(&s.candidates, &none))
            .collect::<Result<_>>()?;
        ops::concatenate(&c.iter().collect::<Vec<_>>(), 1)?
    } else {
        Array::from_slice(&[0i32; 8], &[8])
    };
    Ok((sc, ca))
}

/// Times a chain: `chain(true)` (the kernels) and, with `links`, `chain(false)` (the links alone) in the same reps,
/// each built, evaluated and waited for. Returns (eval ms, wall ms, link eval ms) per timed rep.
fn measure(
    reps: usize,
    warmup: usize,
    links: bool,
    chain: &mut dyn FnMut(bool) -> Result<Vec<Array>>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    ensure!(reps >= 1, "--reps 0");
    let warmup = warmup.max(1);
    let (mut e, mut w, mut l) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..warmup + reps {
        if i == warmup {
            // the opt-in capture: one more kernel chain, warm, outside the timed reps
            capture_once(|| {
                let out = chain(true)?;
                eval(&out.iter().collect::<Vec<_>>())
            })?;
        }
        let t = Timer::start();
        let out = chain(true)?;
        let build = t.wall_ms();
        let t = Timer::start();
        eval(&out.iter().collect::<Vec<_>>())?;
        let ev = t.wall_ms();
        let link_ms = if links {
            let out = chain(false)?;
            let t = Timer::start();
            eval(&out.iter().collect::<Vec<_>>())?;
            t.wall_ms()
        } else {
            0.0
        };
        if i >= warmup {
            e.push(ev);
            w.push(build + ev);
            if links {
                l.push(link_ms);
            }
        }
        if i + 1 == warmup + reps {
            for a in &out {
                ensure!(
                    finite(a)?,
                    "non-finite output {:?} {:?}",
                    a.shape(),
                    a.dtype()
                );
            }
        }
    }
    Ok((e, w, l))
}

/// Whether a float array holds no NaN (scores hold -inf, the forced tile top-k block +inf, by design); other dtypes
/// pass.
fn finite(a: &Array) -> Result<bool> {
    if !matches!(a.dtype(), Dtype::F32 | Dtype::BF16) {
        return Ok(true);
    }
    let a = ops::astype(a, Dtype::F32)?;
    let axes: Vec<i32> = (0..a.shape().len() as i32).collect();
    let nan = ops::sum(
        &ops::astype(&ops::not_equal(&a, &a)?, Dtype::F32)?,
        &axes,
        false,
    )?;
    eval(&[&nan])?;
    Ok(nan.to_vec::<f32>()?[0] == 0.0)
}

#[cfg(test)]
mod capture_tests {
    use super::*;

    /// Without an armed capture (off, or already taken) the extra iteration is never built or evaluated: a probe
    /// that did not ask for a capture does the same work as before.
    #[test]
    fn extra_iteration_only_runs_when_armed() {
        let mut calls = 0;
        let mut once = |slot: CaptureSlot| {
            CAPTURE.with(|c| *c.borrow_mut() = slot);
            capture_once(|| {
                calls += 1;
                Ok(())
            })
        };
        once(CaptureSlot::Off).unwrap();
        once(CaptureSlot::Done(std::path::PathBuf::from("/done"))).unwrap();
        assert_eq!(calls, 0, "no extra iteration while off or done");
        // the Done trace is still there for take_capture, the Off slot yields none
        CAPTURE.with(|c| *c.borrow_mut() = CaptureSlot::Done("/done".into()));
        assert_eq!(
            take_capture().as_deref(),
            Some(std::path::Path::new("/done"))
        );
        assert!(take_capture().is_none());
        // armed but unable to start (a relative path is refused before Metal is touched): an error, no iteration
        CAPTURE.with(|c| *c.borrow_mut() = CaptureSlot::Armed("relative".into()));
        assert!(capture_once(|| unreachable!("not started")).is_err());
        assert!(take_capture().is_none());
    }
}
