//! One decode step of B concurrent sequences ([`Model::decode_batch`](crate::Model::decode_batch)): row b decodes
//! sequence b's next token at its own cache's position. B = 1 is the decode step itself (`decode::step_lazy`). From
//! B = 2 the rows share every weight read: the embedding, the Engram (each sequence hashed on its own history, one
//! `each_row` projection for all rows), the hyper-connection mixes, the attention projections, the MoE and the head
//! run on the verify block's R-row kernels. The attention core ([`attn`]) runs the B sequences, each on its own cache:
//! the window block in one dispatch (`leo_batch_window`; each cache's new slot 1 a view of its block row), the
//! compressor / indexer of the B sequences at once ([`index`]), then one call of the bq attention kernels, each row
//! over its own window and compressed rows, bit for bit decode's split attention on that sequence alone.
//!
//! Kernel choice depends only on B, never on the data, so every rank picks the same kernels:
//! - projections (wq_a / wkv, wq_b + RoPE, wo_a, wo_b): rows kernels below [`PROJ_TILE_ROWS`], the wide tiles from it (a
//!   ragged verify, which shares [`Choice`], from 9 rows the tensor unit: [`Choice::native`]);
//! - MoE: the rows kernels below `TILE_ROWS` (5), the `_mma` tiles for the shared expert from it;
//! - attention core: the batched one at every B (the per-sequence loop only when a measurement probe forces it).
//!
//! Each row computes the decode step's formula; only fp32 summation orders differ from decoding it alone.

pub(crate) mod attn;
pub(crate) mod engram;
pub(crate) mod index;
#[cfg(test)]
pub(crate) mod tests;

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, async_eval, ops, tap};
use leo_tp::Collective;

use crate::decode::{position, step_lazy};
use crate::dspark::index_key_views;
use crate::dspark::verify::engram::{EngramBlock, run as engram_run};
use crate::dspark::verify::index::{TokenStep, plain_rope};
use crate::dspark::verify::{Rows, embed, ffn, head, kernels};
use crate::kernels::dspark_verify::TILE_ROWS;
use crate::kernels::dspark_verify::attn::cos_sin_at;
use crate::kernels::dspark_verify::ffn::MoePath;
use crate::kernels::dspark_verify::native::NATIVE_ROWS;
use crate::kernels::dspark_verify::proj::MAX_TILE_ROWS;
use crate::{Cache, Model};

/// The most sequences one [`Model::decode_batch`](crate::Model::decode_batch) takes.
pub const MAX_BATCH: usize = 8;

/// From this many rows the projections run the wide tiles (they beat the rows kernels from 3 rows).
pub(crate) const PROJ_TILE_ROWS: usize = 3;

// Every row-batched kernel takes MAX_BATCH rows: the projections' and each_row's 8, the MoE tiles' and the head's 16.
const _: () = assert!(MAX_BATCH <= MAX_TILE_ROWS);
// Only ragged verifies run the projections on the tensor unit: a decode step never has the rows (`Choice::of`).
const _: () = assert!(MAX_BATCH < *NATIVE_ROWS.start());
// The window block kernel takes one cached window per sequence.
const _: () = assert!(MAX_BATCH <= crate::kernels::batch_window::MAX_SEQS);

/// The logits of a batched decode step: f32 [B, vocab], replicated on every rank; row b belongs to `caches[b]`.
pub struct BatchLogits(pub Array);

/// The kernels a step of B >= 2 rows runs: a function of B alone ([`Choice::of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Choice {
    /// The projections on the wide tiles (else the rows kernels).
    pub tiles: bool,
    /// The projections on the tensor unit, if every rank qualified at the start (`VerifyKernels::projections`): of a
    /// ragged verify of two or more streams, and there the MoE's shared expert with them. A decode step never has the rows;
    /// only the measurement probes set it there, for the projections alone.
    pub native: bool,
    /// The MoE's shared expert, where it is not on the tensor unit, on the `_mma` tiles (else the rows kernels).
    pub mma: bool,
    /// The attention core sequence by sequence (`attn::attn_loop`; else the batched core). Only the measurement
    /// probes set it.
    pub attn_loop: bool,
    /// How a decode step runs the routed experts, whatever its rows (None: by [`MoePath::of`]). Only the measurement
    /// probes set it.
    pub routed: Option<Routed>,
}

/// The routed experts' kernels, with the same bits per row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Routed {
    /// Row by row and slot by slot.
    Slots,
    /// Grouped by expert.
    Grouped,
}

impl Choice {
    pub(crate) fn of(b: usize) -> Self {
        Self {
            tiles: b >= PROJ_TILE_ROWS,
            native: NATIVE_ROWS.contains(&b),
            mma: b >= TILE_ROWS,
            attn_loop: false,
            routed: None,
        }
    }

    /// The MoE's kernels in a decode step of `b` rows.
    pub(crate) fn moe(&self, b: usize) -> Result<MoePath> {
        Ok(match (self.routed, self.mma) {
            (None, mma) => MoePath::of(i32::try_from(b)?, mma),
            (Some(Routed::Slots), false) => MoePath::Rows,
            (Some(Routed::Slots), true) => MoePath::Tiles,
            (Some(Routed::Grouped), false) => MoePath::GroupedRows,
            (Some(Routed::Grouped), true) => MoePath::Grouped,
        })
    }
}

/// One decode step of the B = `tokens.len()` sequences of `caches`
/// (see [`Model::decode_batch`](crate::Model::decode_batch)).
pub(crate) fn step(
    m: &Model,
    tokens: &[&Array],
    caches: &mut [&mut Cache],
    comm: &dyn Collective,
) -> Result<BatchLogits> {
    check(tokens, caches)?;
    if tokens.len() == 1 {
        let (logits, _) = step_lazy(m, tokens[0], caches[0], comm, false)?;
        let v = logits.0.shape().iter().product::<i32>();
        return Ok(BatchLogits(ops::reshape(&logits.0, &[1, v])?));
    }
    rows_step(m, tokens, caches, comm, Choice::of(tokens.len()))
}

/// [`step`] on the kernels `choice` for any B in 1 ..= [`MAX_BATCH`], B = 1 included: the measurement
/// probes' forced kernels (`probe::batch`). Serving never calls it.
pub(crate) fn forced(
    m: &Model,
    tokens: &[&Array],
    caches: &mut [&mut Cache],
    comm: &dyn Collective,
    choice: Choice,
) -> Result<BatchLogits> {
    check(tokens, caches)?;
    rows_step(m, tokens, caches, comm, choice)
}

/// 1 ..= [`MAX_BATCH`] tokens of one u32 each, as many caches.
fn check(tokens: &[&Array], caches: &[&mut Cache]) -> Result<()> {
    let b = tokens.len();
    ensure!(
        (1..=MAX_BATCH).contains(&b) && caches.len() == b,
        "a batched decode of {b} tokens and {} caches (1 ..= {MAX_BATCH} of each, as many caches as tokens)",
        caches.len()
    );
    for t in tokens {
        ensure!(
            t.dtype() == Dtype::U32 && t.shape().iter().product::<i32>() == 1,
            "decode token: {:?} {:?}, want one u32",
            t.dtype(),
            t.shape()
        );
    }
    Ok(())
}

/// The step's inputs: each row's position, the new Engram histories (stored after the layers), the Engram rows, the
/// embedded rows and each row's RoPE at its own position ([plain, compressed]).
struct Inputs {
    positions: Vec<usize>,
    histories: Vec<Array>,
    engram: EngramBlock,
    rows: Rows,
    rope: [(Array, Array); 2],
}

/// The [`Inputs`] of `tokens` on `caches`.
fn inputs(m: &Model, tokens: &[&Array], caches: &[&mut Cache]) -> Result<Inputs> {
    ensure!(
        m.engram.vocab >= m.cfg.vocab(),
        "the Engram token map ({}) does not cover the vocabulary ({})",
        m.engram.vocab,
        m.cfg.vocab()
    );
    let positions = caches
        .iter()
        .map(|c| {
            let p = position(c)?;
            ensure!(p >= 0, "negative cache position {p}");
            Ok(usize::try_from(p)?)
        })
        .collect::<Result<Vec<usize>>>()?;
    let ids: Vec<Array> = tokens
        .iter()
        .map(|t| ops::reshape(t, &[1]))
        .collect::<Result<_>>()?;
    let (histories, engram) = engram::prepare(m, &ids, caches)?;
    let rows = embed(m, &ops::concatenate(&ids.iter().collect::<Vec<_>>(), 0)?)?;
    let rope = [
        cos_sin_at(&plain_rope(&m.cfg), &positions)?,
        cos_sin_at(&m.index.rope, &positions)?,
    ];
    Ok(Inputs {
        positions,
        histories,
        engram,
        rows,
        rope,
    })
}

/// [`step`]'s batched path on the kernels `choice` (any B; [`step`] takes it from B = 2).
fn rows_step(
    m: &Model,
    tokens: &[&Array],
    caches: &mut [&mut Cache],
    comm: &dyn Collective,
    choice: Choice,
) -> Result<BatchLogits> {
    let cfg = &m.cfg;
    let b = tokens.len();
    let Inputs {
        positions,
        histories,
        engram: engram_rows,
        mut rows,
        rope,
    } = inputs(m, tokens, caches)?;
    let guard = kernels(m)?;
    let k = &guard.2;
    let moe = choice.moe(b)?;
    let mut steps = vec![TokenStep::default(); b];
    let mut parts = None;
    let pass = leo_mlx::signpost::Span::begin("moe_bearing_pass", b as u64);
    for l in 0..cfg.n_layers() {
        tap::layer(l);
        if cfg.engram_layers().contains(&l) {
            tap::role("engram");
            rows.h = engram_run(m, &k.proj, l, &rows.h, &engram_rows, comm)?;
        }
        let table = &rope[usize::from(cfg.compress_ratio(l) > 0)];
        let a = attn::attn_block(
            m, k, l, &rows, table, caches, &mut steps, &mut parts, comm, choice,
        )?;
        rows = ffn::ffn_block_on(m, k, l, &rows, &a, comm, moe)?;
        advance(caches, l, &positions)?;
        tap::root("rows", &mut rows.h)?;
        tap::root("pre", &mut rows.pre)?;
        if tap::eval_layer(l, cfg.n_layers()) {
            async_eval(&[&rows.h, &rows.pre])?;
        }
    }
    drop(pass);
    for (c, h) in caches.iter_mut().zip(histories) {
        c.layers[0].history = h;
    }
    // The index keys this step appended: nothing reads them while every selection is known without its scores, so
    // unqueued they would pile up as a lazy graph.
    let views = caches.iter().flat_map(|c| index_key_views(m, c));
    let mut views: Vec<Array> = views.cloned().collect();
    for (view, &l) in views.iter_mut().zip(cfg.kv_source_layers().iter().cycle()) {
        tap::layer(l);
        tap::root("index-keys", view)?;
    }
    async_eval(&views.iter().collect::<Vec<_>>())?;
    tap::layer(cfg.n_layers());
    let x = head_input(m, &rows)?;
    let half = head::half_logits(&x, &m.head_half, &[], 0)?;
    Ok(BatchLogits(head::gather(&half, comm)?))
}

/// The head input of a step's rows: bf16 [B, dim] (`head::final_norm` on h [B, hc, dim], pre [B, hc]).
pub(crate) fn head_input(m: &Model, rows: &Rows) -> Result<Array> {
    let (hc, dim) = (i32::try_from(m.cfg.hc_mult())?, i32::try_from(m.cfg.dim())?);
    let h = ops::reshape(&rows.h, &[rows.h.shape()[0], hc, dim])?;
    crate::head::final_norm(&h, &rows.pre, &m.norm, m.cfg.norm_eps())
}

/// Layer `l` of every cache past its row: offset = the row's position + 1.
fn advance(caches: &mut [&mut Cache], l: usize, positions: &[usize]) -> Result<()> {
    for (c, &p) in caches.iter_mut().zip(positions) {
        c.layers[l].offset = i32::try_from(p + 1)?;
    }
    Ok(())
}
