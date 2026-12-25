//! The ragged batched verify ([`Model::verify_batch`]): B streams' verify blocks (stream i: R_i = K_i + 1 rows on its
//! own cache, `next_main` then its drafts) through one trunk of N = Σ R_i rows.
//!
//! - Layout: stream i's rows are contiguous at offset o_i = Σ_{i' < i} R_i'; row (i, j) sits at position before_i + j
//!   (before_i the cache's position).
//! - Embedding, Engram (each stream hashed after its own history), mixes, projections, MoE and head run once over the
//!   N rows. Kernel choice depends on N only ([`Choice::of`]), so every rank picks the same kernels.
//! - The attention core ([`ragged_core`]) runs each stream on its own cache with the single-sequence functions up to the
//!   window attention (`attn::prepare`: window block, rollback state; mode A's per-token attention whole; on the tensor
//!   unit's projections one dispatch builds the blocks of all full windows, [`window_blocks`]), the mode C streams'
//!   compressors / indexers together (`index::block_steps`) and the mode B streams' in waves ([`token_waves`]),
//!   then one ragged call for every mode B / C query
//!   ([`VerifyAttnKernels::ragged_attention`](crate::kernels::dspark_verify::attn::VerifyAttnKernels::ragged_attention)):
//!   each query reads the same window rows and compressed rows in the same order as its stream's own verify.
//! - Head: the logits once over N rows; each stream's biases on its own rows (an fp32 add on those elements only);
//!   greedy streams share one maxima payload over the N rows, then targets and accept per stream; the sampled streams
//!   share one [`sampled_heads`] over their rows. One [`VerifyStash`] per stream: [`Model::rollback`] is unchanged.
//!
//! Each stream's outputs keep [`VerifyOut`]'s layout and are lazy, so a caller reads every stream's packet in one
//! host read.

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, async_eval, ops, tap};
use leo_tp::Collective;

use super::attn::{self, Core, Projected};
use super::index::{BlockReq, BlockShared, block_steps, layer_spec, plain_rope, reuses_parts};
use super::rollback::LayerStash;
use super::{
    MAX_ROWS, Rows, SampledVerify, TAP_LAYERS, VerifyOut, VerifyStash, embed, engram, ffn, head,
    join, kernels, payload, sampled_heads,
};
use crate::batch::{Choice, MAX_BATCH};
use crate::kernels::batch_window;
use crate::kernels::dspark_verify::VerifyKernels;
use crate::kernels::dspark_verify::attn::{CompressedParts, RaggedLayout, cos_sin_at};
use crate::kernels::dspark_verify::native::{Attended, NativeProj};
use crate::kernels::dspark_verify::native_head::NativeHead;
use crate::{Cache, Model};

/// The most rows (Σ R_i) one [`Model::verify_batch`] takes; a caller splits more into consecutive calls.
pub(crate) const MAX_BATCH_ROWS: usize = MAX_ROWS;

/// One stream of a ragged verify ([`Model::verify_batch`]).
pub struct VerifyStream<'a> {
    /// u32 [1].
    pub next_main: &'a Array,
    /// u32 [K], K >= 0 (R = K + 1 rows).
    pub drafts: &'a Array,
    /// Logit biases (index, value), added on this stream's rows.
    pub biases: &'a [(u32, f32)],
    /// The sampled head's inputs; None: greedy.
    pub sampled: Option<SampledVerify<'a>>,
    pub cache: &'a mut Cache,
}

/// One stream's head inputs ([`Model::head_batch`]).
#[derive(Clone, Copy)]
pub(crate) struct StreamHead<'a> {
    pub drafts: &'a Array,
    pub biases: &'a [(u32, f32)],
    pub sampled: Option<SampledVerify<'a>>,
}

/// The ragged block's layers and this rank's logits ([`Model::trunk_batch`]).
pub(crate) struct TrunkBatch {
    /// The streams' rows R_i, in order.
    pub rows: Vec<usize>,
    /// bf16 [1, N, 3 · dim].
    pub taps: Array,
    /// This rank's logits f32 [N, V / size], no biases.
    pub half: Array,
}

impl TrunkBatch {
    /// Each stream's first row in the block.
    pub fn offsets(&self) -> Vec<usize> {
        offsets(&self.rows)
    }
}

fn offsets(rows: &[usize]) -> Vec<usize> {
    rows.iter()
        .scan(0, |o, &r| {
            let at = *o;
            *o += r;
            Some(at)
        })
        .collect()
}

/// Rows lo .. lo + n of a [N, ..] array.
pub(super) fn row_slice(a: &Array, lo: usize, n: usize) -> Result<Array> {
    let s = a.shape();
    let mut start = vec![0; s.len()];
    let mut stop = s.clone();
    start[0] = i32::try_from(lo)?;
    stop[0] = i32::try_from(lo + n)?;
    ops::slice(a, &start, &stop, &vec![1; s.len()])
}

/// One stream's state across the layers of a ragged block.
pub(crate) struct Stream {
    /// The cache position before the block.
    pub start: usize,
    pub rows: usize,
    /// The stream's first row in the block.
    pub offset: usize,
    /// The stream's block state (its own compressor / indexer state, as its solo verify's).
    pub shared: BlockShared,
}

impl Stream {
    pub(crate) fn new(start: usize, rows: usize, offset: usize) -> Self {
        Self {
            start,
            rows,
            offset,
            shared: BlockShared::default(),
        }
    }
}

/// What the ragged core keeps across a block's layers: the layout of the streams in the window attention (rebuilt
/// only when that set changes) and the joined compressed part (reused by the layers that read the last source
/// layers' arrays, as a stream's own block state reuses its part).
#[derive(Default)]
pub(crate) struct CoreMemo {
    layout: Option<(Vec<usize>, RaggedLayout)>,
    parts: Option<(Vec<usize>, CompressedParts)>,
}

impl CoreMemo {
    /// Brings the layout and (layer `l` with compression) the joined compressed part up to date for the window
    /// streams `window` of `streams`. One dispatch gathers the streams' selected rows when those that `selected`
    /// together ([`Prepared::selected`]) are the window streams.
    fn update(
        &mut self,
        m: &Model,
        k: &VerifyKernels,
        l: usize,
        streams: &[Stream],
        window: &[usize],
        selected: Option<&(Vec<usize>, Array)>,
    ) -> Result<()> {
        if self.layout.as_ref().is_none_or(|(idx, _)| idx != window) {
            let rows: Vec<usize> = window.iter().map(|&i| streams[i].rows).collect();
            self.layout = Some((window.to_vec(), RaggedLayout::new(m.cfg.window(), &rows)?));
        }
        if m.cfg.compress_ratio(l) == 0 {
            return Ok(());
        }
        let reuse = reuses_parts(&layer_spec(&m.cfg, l)?)
            && self.parts.as_ref().is_some_and(|(idx, _)| idx == window);
        if reuse {
            return Ok(());
        }
        let together = selected.filter(|(own, _)| own == window && own.len() >= 2);
        let parts = if let Some((_, ids)) = together {
            let slots = window
                .iter()
                .map(|&i| {
                    let kv = streams[i].shared.block_kv();
                    let kv = kv.with_context(|| format!("layer {l}: no compressed rows"))?;
                    Ok((kv, streams[i].rows))
                })
                .collect::<Result<Vec<_>>>()?;
            tap::role("kv rows");
            let (pooled, ci) = k.source_batch.gather(ids, &slots)?;
            CompressedParts::joined(pooled, ci)?
        } else {
            let parts = window
                .iter()
                .map(|&i| {
                    attn::window_parts(m, l, &streams[i].shared)?
                        .ok_or_else(|| anyhow::anyhow!("layer {l}: no compressed part"))
                })
                .collect::<Result<Vec<_>>>()?;
            CompressedParts::concat(&parts)?
        };
        self.parts = Some((window.to_vec(), parts));
        Ok(())
    }

    fn layout(&self) -> Result<&RaggedLayout> {
        Ok(&self.layout.as_ref().context("no ragged layout")?.1)
    }

    /// Layer `l`'s joined compressed part: None on a layer without compression.
    fn parts(&self, m: &Model, l: usize) -> Result<Option<&CompressedParts>> {
        if m.cfg.compress_ratio(l) == 0 {
            return Ok(None);
        }
        Ok(Some(
            &self.parts.as_ref().context("no joined compressed part")?.1,
        ))
    }
}

/// What [`prepare_streams`] makes of a layer.
struct Prepared {
    /// Each stream's core, Done or Window.
    cores: Vec<Core>,
    stashes: Vec<LayerStash>,
    /// The mode C streams whose rows selected compressed rows at this layer, and their ids i32 [1, rows, C].
    selected: Option<(Vec<usize>, Array)>,
}

/// The window blocks of the streams whose window is full (modes B and C), built in one dispatch: each stream's u8
/// [1, window + R_i, row] (None: its window still fills), a view of the joined array. A view keeps the whole array: a
/// stream's cached window holds the other streams' blocks until its next block.
fn window_blocks(
    m: &Model,
    l: usize,
    p: &Projected,
    streams: &[Stream],
    caches: &[&mut Cache],
) -> Result<Vec<Option<Array>>> {
    let window = m.cfg.window();
    let full = |s: &Stream, c: &Cache| -> Result<bool> {
        Ok(s.start >= window && usize::try_from(c.layers[l].window.shape()[1])? >= window)
    };
    let mut olds = Vec::with_capacity(streams.len());
    for (s, c) in streams.iter().zip(caches) {
        if full(s, c)? {
            olds.push((&c.layers[l].window, s.offset, s.rows));
        }
    }
    if olds.is_empty() {
        return Ok(vec![None; streams.len()]);
    }
    let joined = batch_window::ragged_blocks(&olds, &p.packed, window)?;
    let row = p.packed.shape()[1];
    let mut at = 0;
    let mut out = Vec::with_capacity(streams.len());
    for (s, c) in streams.iter().zip(caches) {
        if !full(s, c)? {
            out.push(None);
            continue;
        }
        let end = at + i32::try_from(window + s.rows)?;
        out.push(Some(ops::slice(
            &joined,
            &[0, at, 0],
            &[1, end, row],
            &[1, 1, 1],
        )?));
        at = end;
    }
    Ok(out)
}

/// Every stream's `attn::prepare` of layer `l` on its rows of `p` and its cache, the mode C streams' compressor /
/// indexer at once (`index::block_steps`), the mode B streams' in waves ([`token_waves`]). With `native`, on the tensor
/// unit's projections, one dispatch builds the full windows' blocks ([`window_blocks`]); else each stream copies its own.
fn prepare_streams(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    p: &Projected,
    streams: &mut [Stream],
    caches: &mut [&mut Cache],
    native: bool,
) -> Result<Prepared> {
    ensure!(
        streams.len() == caches.len() && !streams.is_empty(),
        "ragged core of {} streams on {} caches",
        streams.len(),
        caches.len()
    );
    let mut cores = Vec::with_capacity(streams.len());
    let mut stashes = Vec::with_capacity(streams.len());
    let mut rows = Vec::with_capacity(streams.len());
    // Only where the packed operands are: the kernel was measured to pay together with them. Alone, in calls of 8 rows, it
    // lost up to 0.45 ms per cycle (docs/design.md section 6, "Batched verify: packed operands and one window kernel").
    let windows = if native {
        tap::role("window");
        let windows = window_blocks(m, l, p, streams, caches)?;
        tap::role("index");
        windows
    } else {
        vec![None; streams.len()]
    };
    for ((s, c), block) in streams.iter_mut().zip(caches.iter_mut()).zip(windows) {
        let ps = p.rows(s.offset, s.rows)?;
        let (core, stash) = attn::prepare(
            m,
            k,
            l,
            &ps,
            s.start,
            &mut c.layers[l],
            &mut s.shared,
            block,
            true,
        )?;
        cores.push(core);
        stashes.push(stash);
        rows.push(ps);
    }
    let spans: Vec<(usize, usize)> = streams.iter().map(|s| (s.offset, s.rows)).collect();
    let (mut blocks, mut block_reqs) = (Vec::new(), Vec::new());
    let (mut tokens, mut token_reqs) = (Vec::new(), Vec::new());
    for (i, ((s, c), core)) in streams
        .iter_mut()
        .zip(caches.iter_mut())
        .zip(&mut cores)
        .enumerate()
    {
        match std::mem::replace(core, Core::Window) {
            Core::Block => {
                blocks.push(i);
                block_reqs.push(BlockReq {
                    rows: s.rows,
                    start: u32::try_from(s.start)?,
                    cache: &mut c.layers[l],
                    shared: &mut s.shared,
                });
            }
            Core::Tokens { pending, pooling } => {
                tokens.push((i, pending, pooling));
                token_reqs.push(TokenReq {
                    x: rows[i].source_x(l)?.clone(),
                    qr: rows[i].qr.clone(),
                    start: s.start,
                    cache: c,
                    shared: &mut s.shared,
                });
            }
            other => *core = other,
        }
    }
    let mut selected = None;
    if !block_reqs.is_empty() {
        // the mode C streams' rows of an array of all rows
        let own = |all: &Array| -> Result<Array> {
            if blocks.len() == spans.len() {
                return Ok(all.clone());
            }
            let rows = blocks
                .iter()
                .map(|&i| row_slice(all, spans[i].0, spans[i].1));
            join(&rows.collect::<Result<Vec<_>>>()?)
        };
        // Every row's query, the other streams' too: a row's bits must not depend on which streams these are.
        let queries = p.index_queries(m, k, l)?;
        let queries = queries.as_ref().map(own).transpose()?;
        let (x, qr) = (own(p.source_x(l)?)?, own(&p.qr)?);
        let out = block_steps(m, k, l, &x, &qr, queries.as_ref(), &mut block_reqs)?;
        for (&i, rows) in blocks.iter().zip(out.compressors) {
            stashes[i].compressor = rows;
        }
        selected = out.ids.map(|ids| (blocks, ids));
    }
    drop(block_reqs);
    if !token_reqs.is_empty() {
        let projected = token_waves(m, k, l, &mut token_reqs)?;
        for ((i, pending, pooling), projected) in tokens.into_iter().zip(projected) {
            stashes[i].compressor = pooling
                .then(|| attn::stack(pending, projected))
                .transpose()?;
        }
    }
    Ok(Prepared {
        cores,
        stashes,
        selected,
    })
}

/// One mode B stream of [`token_waves`]: its R rows x bf16 [R, dim] and qr bf16 [R, q_lora] from `start`, its cache
/// and block state.
struct TokenReq<'a> {
    x: Array,
    qr: Array,
    start: usize,
    cache: &'a mut Cache,
    shared: &'a mut BlockShared,
}

/// The mode B streams' compressor / indexer of layer `l` (`index::token_parts` of each) in waves: wave j runs row j
/// of every stream with more than j rows as one batched token step (`batch::index::step_projected`: B calls of
/// `token_step` at once, bit for bit), each row with its stream's token state j (`shared.token(j, R)`), at
/// position start + j. Sets each stream's compressed part (its tokens' rows and selections); returns each stream's
/// tokens' compressor projections (ratio > 1 kv source).
fn token_waves(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    reqs: &mut [TokenReq],
) -> Result<Vec<Vec<super::index::CompressorRows>>> {
    let rows: Vec<usize> = reqs.iter().map(|q| q.x.shape()[0] as usize).collect();
    let widest = rows.iter().copied().max().unwrap_or(0);
    let saved: Vec<i32> = reqs.iter().map(|q| q.cache.layers[l].offset).collect();
    let mut parts: Vec<Vec<(Array, Array)>> = vec![Vec::new(); reqs.len()];
    let mut projected: Vec<Vec<super::index::CompressorRows>> = vec![Vec::new(); reqs.len()];
    for j in 0..widest {
        let wave: Vec<usize> = (0..reqs.len()).filter(|&i| rows[i] > j).collect();
        let pick = |a: &dyn Fn(&TokenReq) -> Result<Array>| -> Result<Array> {
            let v = wave
                .iter()
                .map(|&i| a(&reqs[i]))
                .collect::<Result<Vec<_>>>()?;
            ops::concatenate(&v.iter().collect::<Vec<_>>(), 0)
        };
        let x = pick(&|q| row_slice(&q.x, j, 1))?;
        let qr = pick(&|q| row_slice(&q.qr, j, 1))?;
        let mut steps = Vec::with_capacity(wave.len());
        let mut caches = Vec::with_capacity(wave.len());
        for (i, q) in reqs.iter_mut().enumerate() {
            if rows[i] > j {
                q.cache.layers[l].offset = i32::try_from(q.start + j)?;
                steps.push(std::mem::take(q.shared.token(j, rows[i])));
                caches.push(&mut *q.cache);
            }
        }
        let (out, proj) =
            crate::batch::index::step_projected(m, k, l, &x, &qr, &mut caches, &mut steps)?;
        drop(caches);
        for (((&i, step), part), proj) in wave.iter().zip(steps).zip(out).zip(proj) {
            *reqs[i].shared.token(j, rows[i]) = step;
            parts[i].push(part);
            projected[i].extend(proj);
        }
    }
    for ((q, off), parts) in reqs.iter_mut().zip(saved).zip(&parts) {
        q.cache.layers[l].offset = off;
        let refs: Vec<(&Array, &Array)> = parts.iter().map(|(p, i)| (p, i)).collect();
        q.shared.parts = Some(CompressedParts::per_token(&refs)?);
    }
    Ok(projected)
}

/// The window streams' (modes B and C) indices and their rows of q, cos, sin (all of `p`'s when every stream is).
fn window_rows(
    p: &Projected,
    streams: &[Stream],
    cores: &[Core],
) -> Result<Option<(Vec<usize>, [Array; 3])>> {
    let window: Vec<usize> = (0..streams.len())
        .filter(|&i| matches!(cores[i], Core::Window))
        .collect();
    if window.is_empty() {
        return Ok(None);
    }
    if window.len() == streams.len() {
        return Ok(Some((window, [p.q.clone(), p.cos.clone(), p.sin.clone()])));
    }
    let pick = |a: &Array| -> Result<Array> {
        let rows = window
            .iter()
            .map(|&i| row_slice(a, streams[i].offset, streams[i].rows))
            .collect::<Result<Vec<_>>>()?;
        ops::concatenate(&rows.iter().collect::<Vec<_>>(), 0)
    };
    let rows = [pick(&p.q)?, pick(&p.cos)?, pick(&p.sin)?];
    Ok(Some((window, rows)))
}

/// Layer `l`'s ragged attention core on the N rows `p` projected: per stream `attn::prepare` on its rows and cache
/// (slots 1-5, its block state, its [`LayerStash`]; mode A's attention), then one ragged window attention for every
/// mode B / C stream; returns act_quant(o) f32 [N, heads · head_dim] in row order and the streams' stashes. Each
/// stream's rows and caches equal its own `attn::attention` on its rows. With `native` a call whose streams all are in
/// modes B / C may return the output as wo_a's operand.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ragged_core(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    p: &Projected,
    streams: &mut [Stream],
    caches: &mut [&mut Cache],
    memo: &mut CoreMemo,
    native: Option<&NativeProj>,
) -> Result<(Attended, Vec<LayerStash>)> {
    let Prepared {
        cores,
        stashes,
        selected,
    } = prepare_streams(m, k, l, p, streams, caches, native.is_some())?;
    let oq_window = match window_rows(p, streams, &cores)? {
        None => None,
        Some((window, [q, cos, sin])) => {
            memo.update(m, k, l, streams, &window, selected.as_ref())?;
            let blocks: Vec<&Array> = window.iter().map(|&i| &stashes[i].window).collect();
            let all = window.len() == streams.len();
            tap::role("attention");
            let oq = k.attn.ragged_attention(
                &q,
                memo.layout()?,
                &blocks,
                memo.parts(m, l)?,
                &m.layers[l].attn.attn_sink,
                &cos,
                &sin,
                native.filter(|_| all),
            )?;
            if all {
                return Ok((oq, stashes));
            }
            Some(oq.rows()?)
        }
    };
    let mut at = 0;
    let mut rows = Vec::with_capacity(streams.len());
    for (s, core) in streams.iter().zip(cores) {
        match core {
            Core::Done(oq) => rows.push(oq),
            Core::Window | Core::Block | Core::Tokens { .. } => {
                let w = oq_window.as_ref().context("a window stream")?;
                rows.push(row_slice(w, at, s.rows)?);
                at += s.rows;
            }
        }
    }
    let oq = ops::concatenate(&rows.iter().collect::<Vec<_>>(), 0)?;
    Ok((Attended::Rows(oq), stashes))
}

/// This rank's logits `y` f32 [N, half] (the vocabulary from `first`) with each stream's biases added on its own
/// rows (`head::half_logits`'s fp32 add on those elements only): one scatter of every row's in-half biases, rows with
/// fewer padded with -0.0 adds (x + -0.0 = x for every x).
pub(crate) fn with_biases(
    y: &Array,
    rows: &[usize],
    biases: &[&[(u32, f32)]],
    first: u32,
) -> Result<Array> {
    let half = u32::try_from(y.shape()[1])?;
    let mut per_row: Vec<Vec<(i32, f32)>> = Vec::new();
    for (&r, b) in rows.iter().zip(biases) {
        let mut mine = Vec::new();
        for &(i, v) in b.iter() {
            ensure!(
                b.iter().filter(|x| x.0 == i).count() == 1,
                "logit bias index {i} given twice"
            );
            if (first..first + half).contains(&i) {
                mine.push((i32::try_from(i - first)?, v));
            }
        }
        per_row.extend(std::iter::repeat_n(mine, r));
    }
    let nb = per_row.iter().map(Vec::len).max().unwrap_or(0);
    if nb == 0 {
        return Ok(y.clone());
    }
    let (mut idx, mut val) = (Vec::new(), Vec::new());
    for row in &per_row {
        for j in 0..nb {
            let (i, v) = row.get(j).copied().unwrap_or((0, -0.0));
            idx.push(i);
            val.push(v);
        }
    }
    let shape = [i32::try_from(per_row.len())?, i32::try_from(nb)?];
    ops::scatter_add_axis(
        y,
        &Array::from_slice(&idx, &shape),
        &Array::from_slice(&val, &shape),
        1,
    )
}

/// A ragged block's inputs ([`block_inputs`]): the streams' rows R_i, their states and stashes (ids, before,
/// pre-block history), the new Engram histories (stored after the layers), the Engram rows of the N rows, the
/// embedded rows and each row's RoPE at its own position ([plain, compressed]).
pub(crate) struct BlockInputs {
    pub counts: Vec<usize>,
    pub streams: Vec<Stream>,
    pub stashes: Vec<VerifyStash>,
    pub histories: Vec<Array>,
    pub engram: engram::EngramBlock,
    pub rows: Rows,
    pub rope: [(Array, Array); 2],
}

/// The [`BlockInputs`] of the streams' ids u32 [R_i] (R_i >= 1, Σ R_i <= [`MAX_BATCH_ROWS`]) on `caches`: each
/// stream hashed after its own history, the rows joined in stream order (`batch::engram::prepare`).
pub(crate) fn block_inputs(m: &Model, ids: &[Array], caches: &[&mut Cache]) -> Result<BlockInputs> {
    let b = ids.len();
    ensure!(
        b >= 1 && caches.len() == b,
        "a ragged verify of {b} blocks on {} caches",
        caches.len()
    );
    let counts: Vec<usize> = ids
        .iter()
        .map(|i| {
            let s = i.shape();
            ensure!(
                s.len() == 1 && s[0] >= 1,
                "block ids {s:?}, expected [R], R >= 1"
            );
            Ok(s[0] as usize)
        })
        .collect::<Result<_>>()?;
    let n: usize = counts.iter().sum();
    ensure!(
        n <= MAX_BATCH_ROWS,
        "a ragged verify of {n} rows (at most {MAX_BATCH_ROWS})"
    );
    let mut streams = Vec::with_capacity(b);
    let mut stashes = Vec::with_capacity(b);
    let mut positions = Vec::with_capacity(n);
    for ((id, c), (&r, o)) in ids
        .iter()
        .zip(caches)
        .zip(counts.iter().zip(offsets(&counts)))
    {
        let before = crate::decode::position(c)?;
        ensure!(before >= 0, "negative cache position {before}");
        let start = usize::try_from(before)?;
        positions.extend(start..start + r);
        stashes.push(VerifyStash::new(
            ops::reshape(id, &[1, i32::try_from(r)?])?,
            before,
            c.layers[0].history.clone(),
        ));
        streams.push(Stream::new(start, r, o));
    }
    let (histories, engram) = crate::batch::engram::prepare(m, ids, caches)?;
    let ids = ops::concatenate(&ids.iter().collect::<Vec<_>>(), 0)?;
    Ok(BlockInputs {
        counts,
        streams,
        stashes,
        histories,
        engram,
        rows: embed(m, &ids)?,
        rope: [
            cos_sin_at(&plain_rope(&m.cfg), &positions)?,
            cos_sin_at(&m.index.rope, &positions)?,
        ],
    })
}
impl Model {
    /// The ragged verify of `streams` (B in 1 ..= [`MAX_BATCH`], Σ R_i <= [`MAX_BATCH_ROWS`]): every stream's block
    /// through one trunk of N = Σ R_i rows, each on its own cache (every layer's offset advanced by its R_i). Returns
    /// per stream, in order, its outputs ([`VerifyOut`]'s layout; `lps` Some for a sampled stream, None for a greedy
    /// one, as [`Model::verify`] / [`Model::verify_sampled`]) and its stash for [`Model::rollback`]. All lazy. B = 1
    /// with K >= 1 is [`Model::verify`] / [`Model::verify_sampled`].
    pub fn verify_batch(
        &self,
        streams: &mut [VerifyStream<'_>],
        comm: &dyn Collective,
    ) -> Result<Vec<(VerifyOut, VerifyStash)>> {
        let b = streams.len();
        ensure!(
            (1..=MAX_BATCH).contains(&b),
            "a ragged verify of {b} streams (1 ..= {MAX_BATCH})"
        );
        let mut ids = Vec::with_capacity(b);
        for s in streams.iter() {
            let (ns, ds) = (s.next_main.shape(), s.drafts.shape());
            ensure!(
                ns == [1] && ds.len() == 1,
                "verify of next_main {ns:?} and drafts {ds:?}, expected [1] and [K]"
            );
            ids.push(ops::concatenate(
                &[
                    &ops::astype(s.next_main, Dtype::U32)?,
                    &ops::astype(s.drafts, Dtype::U32)?,
                ],
                0,
            )?);
        }
        if let [s] = streams
            && s.drafts.shape()[0] >= 1
        {
            let one = match &s.sampled {
                Some(v) => {
                    self.verify_sampled(s.next_main, s.drafts, s.biases, v, s.cache, comm, None)?
                }
                None => self.verify(s.next_main, s.drafts, s.biases, s.cache, comm)?,
            };
            return Ok(vec![one]);
        }
        let heads: Vec<StreamHead> = streams
            .iter()
            .map(|s| StreamHead {
                drafts: s.drafts,
                biases: s.biases,
                sampled: s.sampled,
            })
            .collect();
        let n: usize = ids.iter().map(|i| i.shape()[0] as usize).sum();
        let mut caches: Vec<&mut Cache> = streams.iter_mut().map(|s| &mut *s.cache).collect();
        let (t, stashes) = self.trunk_batch(&ids, &mut caches, comm, Choice::of(n))?;
        let outs = self.head_batch(&t, &heads, comm)?;
        Ok(outs.into_iter().zip(stashes).collect())
    }

    /// The ragged block's layers and this rank's logits (no biases): the streams' ids u32 [R_i] (R_i >= 1, Σ R_i <=
    /// [`MAX_BATCH_ROWS`]) through the 40 layers on `caches` (each advanced by its R_i) on the kernels `choice`.
    /// Returns the trunk and one stash per stream.
    pub(crate) fn trunk_batch(
        &self,
        ids: &[Array],
        caches: &mut [&mut Cache],
        comm: &dyn Collective,
        choice: Choice,
    ) -> Result<(TrunkBatch, Vec<VerifyStash>)> {
        let cfg = &self.cfg;
        let BlockInputs {
            counts: rows,
            mut streams,
            mut stashes,
            histories,
            engram: engram_rows,
            rows: mut rows_h,
            rope,
        } = block_inputs(self, ids, caches)?;
        let n: usize = rows.iter().sum();
        let _verify = leo_mlx::signpost::Span::begin("verify_model", n as u64);
        let guard = kernels(self)?;
        let k = &guard.2;
        let native = choice.native && streams.len() >= 2;
        let proj = k.projections(choice.tiles, native);
        // the shared expert is on the tensor unit where the projections are
        let moe = k.projections(choice.mma, native);
        let mut memo = CoreMemo::default();
        let mut taps = Vec::with_capacity(TAP_LAYERS.len());
        let pass = leo_mlx::signpost::Span::begin("moe_bearing_pass", n as u64);
        for l in 0..cfg.n_layers() {
            tap::layer(l);
            if cfg.engram_layers().contains(&l) {
                tap::role("engram");
                rows_h.h = engram::run(self, k.engram(proj), l, &rows_h.h, &engram_rows, comm)?;
            }
            if TAP_LAYERS.contains(&l) {
                taps.push(rows_h.h.clone());
            }
            let (cos, sin) = rope[usize::from(cfg.compress_ratio(l) > 0)].clone();
            let p = attn::project(self, k, l, &rows_h, cos, sin, proj)?;
            tap::role("index");
            let (oq, layer_stashes) = ragged_core(
                self,
                k,
                l,
                &p,
                &mut streams,
                caches,
                &mut memo,
                proj.native(),
            )?;
            let a = attn::output(self, k, l, &oq, p, comm, proj)?;
            rows_h = ffn::ffn_block(self, k, l, &rows_h, &a, comm, moe)?;
            for (c, s) in caches.iter_mut().zip(&streams) {
                c.layers[l].offset = i32::try_from(s.start + s.rows)?;
            }
            for (st, ls) in stashes.iter_mut().zip(layer_stashes) {
                st.layers.push(ls);
            }
            tap::root("rows", &mut rows_h.h)?;
            tap::root("pre", &mut rows_h.pre)?;
            if tap::eval_layer(l, cfg.n_layers()) {
                async_eval(&[&rows_h.h, &rows_h.pre])?;
            }
        }
        drop(pass);
        for (c, h) in caches.iter_mut().zip(histories) {
            c.layers[0].history = h;
        }
        ensure!(
            taps.len() == TAP_LAYERS.len(),
            "{} layers: no taps of layers {TAP_LAYERS:?}",
            cfg.n_layers()
        );
        tap::layer(cfg.n_layers());
        let taps = k.taps.call(&taps, cfg.hc_mult() as i32)?;
        let head_x = head::head_input(self, k, &rows_h)?;
        let half = match NativeHead::of(&k.native_head, native) {
            Some(h) => h.call(&head_x, &self.head_half)?,
            None => head::half_logits(&head_x, &self.head_half, &[], 0)?,
        };
        let trunk = TrunkBatch { rows, taps, half };
        Ok((trunk, stashes))
    }

    /// The streams' heads on the ragged trunk `t` (stream i: `heads[i]`, its R_i = K_i + 1 rows): each stream's
    /// biases on its rows, one maxima payload over the N rows when a stream is greedy (targets, exact and accept per
    /// greedy stream; K = 0: packet [0, target, exact]), one [`sampled_heads`] over the sampled streams' gathered rows
    /// (all of the N rows as they are when every stream is sampled). Returns each stream's [`VerifyOut`] (taps its rows
    /// of the trunk's), lazy.
    pub(crate) fn head_batch(
        &self,
        t: &TrunkBatch,
        heads: &[StreamHead],
        comm: &dyn Collective,
    ) -> Result<Vec<VerifyOut>> {
        ensure!(
            heads.len() == t.rows.len(),
            "{} heads for {} streams",
            heads.len(),
            t.rows.len()
        );
        for (h, &r) in heads.iter().zip(&t.rows) {
            ensure!(
                h.drafts.shape() == [i32::try_from(r)? - 1],
                "a head of drafts {:?} for {r} rows",
                h.drafts.shape()
            );
        }
        let half_rows = u32::try_from(self.head_half.shape()[0])?;
        let first = u32::try_from(comm.rank())? * half_rows;
        let biases: Vec<&[(u32, f32)]> = heads.iter().map(|h| h.biases).collect();
        let half = with_biases(&t.half, &t.rows, &biases, first)?;
        let greedy = heads.iter().any(|h| h.sampled.is_none());
        let payload = greedy
            .then(|| payload(&half, self.cfg.dim(), comm))
            .transpose()?;
        let gathered = head::gather(&half, comm)?;
        let width = 2 * 4 * head::WORDS;
        let sampled: Vec<(&Array, SampledVerify)> = heads
            .iter()
            .filter_map(|h| Some((h.drafts, h.sampled?)))
            .collect();
        tap::part("sampling", 0);
        let mut sampled = if sampled.is_empty() {
            vec![]
        } else if !greedy {
            sampled_heads(&gathered, &sampled)?
        } else {
            let rows = (heads.iter().zip(&t.rows).zip(t.offsets()))
                .filter(|((h, _), _)| h.sampled.is_some())
                .map(|((_, &r), o)| row_slice(&gathered, o, r))
                .collect::<Result<Vec<_>>>()?;
            sampled_heads(&join(&rows)?, &sampled)?
        }
        .into_iter();
        let mut outs = Vec::with_capacity(heads.len());
        for ((h, &r), o) in heads.iter().zip(&t.rows).zip(t.offsets()) {
            let taps = ops::slice(
                &t.taps,
                &[0, i32::try_from(o)?, 0],
                &[1, i32::try_from(o + r)?, t.taps.shape()[2]],
                &[1, 1, 1],
            )?;
            let out = match &h.sampled {
                Some(_) => {
                    let sh = sampled.next().expect("a head per sampled stream");
                    VerifyOut {
                        packet: sh.packet,
                        accepted: sh.accepted,
                        anchor: sh.anchor,
                        taps,
                        logprobs: sh.logprobs,
                        lps: Some(sh.lps),
                        probs: Some(sh.probs),
                        keys: None,
                    }
                }
                None => {
                    tap::part("sampling", outs.len());
                    let (payload, per_half) = payload.as_ref().expect("a greedy stream");
                    let mine = ops::slice(
                        payload,
                        &[i32::try_from(o * width)?],
                        &[i32::try_from((o + r) * width)?],
                        &[1],
                    )?;
                    let (targets, exact) = head::targets(&mine, r, *per_half)?;
                    let rows = row_slice(&gathered, o, r)?;
                    let logprobs = ops::subtract(&rows, &ops::logsumexp(&rows, -1, true)?)?;
                    let (packet, accepted, anchor) = if r >= 2 {
                        head::accept(&targets, h.drafts, &exact)?
                    } else {
                        let m = Array::from_slice(&[0i32], &[1]);
                        let packet = ops::concatenate(&[&m, &targets, &exact], 0)?;
                        (packet, m, ops::astype(&targets, Dtype::U32)?)
                    };
                    VerifyOut {
                        packet,
                        accepted,
                        anchor,
                        taps,
                        logprobs,
                        lps: None,
                        probs: None,
                        keys: None,
                    }
                }
            };
            outs.push(out);
        }
        Ok(outs)
    }
}

/// A part of the ragged attention core for the measurement probes ([`Model::core_batch_part`]), over every layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CorePart {
    /// The whole ragged core ([`ragged_core`]).
    All,
    /// The streams' window blocks (the kept window rows, then the new rows).
    Window,
    /// The one ragged window attention per layer, on window blocks and compressed parts built beforehand.
    Attn,
    /// Every stream's compressor and indexer (`attn::prepare`: everything but the window attention).
    Index,
}

/// One layer's ragged window attention inputs, built beforehand for [`CorePart::Attn`].
struct AttnInputs {
    q: Array,
    cos: Array,
    sin: Array,
    blocks: Vec<Array>,
    layout: RaggedLayout,
    parts: Option<CompressedParts>,
}

/// The inputs of [`Model::core_batch_part`] for streams of `rows` on given caches: per layer the N rows'
/// projections (random tokens embedded, through each layer's `project` at each row's position; evaluated), and per
/// layer the window attention's inputs from one ragged core run on copies of the caches (evaluated).
pub(crate) struct CoreBatchInputs {
    rows: Vec<usize>,
    layers: Vec<Projected>,
    attn: Vec<Option<AttnInputs>>,
}

impl CoreBatchInputs {
    pub(crate) fn new(m: &Model, caches: &[&Cache], rows: &[usize], seed: u64) -> Result<Self> {
        let n: usize = rows.iter().sum();
        ensure!(
            !rows.is_empty() && rows.len() == caches.len() && rows.iter().all(|&r| r >= 1),
            "core inputs of {rows:?} rows on {} caches",
            caches.len()
        );
        ensure!(n <= MAX_BATCH_ROWS, "{n} rows (at most {MAX_BATCH_ROWS})");
        let guard = kernels(m)?;
        let k = &guard.2;
        let mut positions = Vec::with_capacity(n);
        for (c, &r) in caches.iter().zip(rows) {
            let p = usize::try_from(crate::decode::position(c)?)?;
            positions.extend(p..p + r);
        }
        // xorshift token ids
        let mut state = seed | 1;
        let vocab = u64::try_from(m.cfg.vocab())?;
        let ids: Vec<u32> = (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                u32::try_from(state % vocab).expect("below the vocabulary")
            })
            .collect();
        let embedded = embed(m, &Array::from_slice(&ids, &[i32::try_from(n)?]))?;
        let rope = [
            cos_sin_at(&plain_rope(&m.cfg), &positions)?,
            cos_sin_at(&m.index.rope, &positions)?,
        ];
        let tiles = Choice::of(n).tiles;
        let mut layers = Vec::with_capacity(m.cfg.n_layers());
        for l in 0..m.cfg.n_layers() {
            let (cos, sin) = rope[usize::from(m.cfg.compress_ratio(l) > 0)].clone();
            let p = attn::project(m, k, l, &embedded, cos, sin, tiles)?;
            let mut ev = vec![&p.qr, &p.q, &p.packed, &p.cos, &p.sin];
            ev.extend(&p.x);
            leo_mlx::eval(&ev)?;
            layers.push(p);
        }
        let mut copies: Vec<Cache> = caches.iter().map(|c| (*c).clone()).collect();
        let mut cs: Vec<&mut Cache> = copies.iter_mut().collect();
        let mut streams = core_streams(&cs, rows)?;
        let mut memo = CoreMemo::default();
        let mut attn = Vec::with_capacity(layers.len());
        for (l, p) in layers.iter().enumerate() {
            let Prepared {
                cores,
                stashes,
                selected,
            } = prepare_streams(m, k, l, p, &mut streams, &mut cs, false)?;
            let inputs = match window_rows(p, &streams, &cores)? {
                None => None,
                Some((window, [q, cos, sin])) => {
                    memo.update(m, k, l, &streams, &window, selected.as_ref())?;
                    let wr: Vec<usize> = window.iter().map(|&i| streams[i].rows).collect();
                    let a = AttnInputs {
                        q,
                        cos,
                        sin,
                        blocks: window.iter().map(|&i| stashes[i].window.clone()).collect(),
                        layout: RaggedLayout::new(m.cfg.window(), &wr)?,
                        parts: memo.parts(m, l)?.cloned(),
                    };
                    let mut ev: Vec<&Array> = vec![&a.q, &a.cos, &a.sin];
                    ev.extend(&a.blocks);
                    if let Some(p) = &a.parts {
                        ev.push(p.indices());
                        ev.extend(p.pooled());
                    }
                    leo_mlx::eval(&ev)?;
                    Some(a)
                }
            };
            attn.push(inputs);
            for (c, s) in cs.iter_mut().zip(&streams) {
                c.layers[l].offset = i32::try_from(s.start + s.rows)?;
            }
        }
        Ok(Self {
            rows: rows.to_vec(),
            layers,
            attn,
        })
    }
}

/// The streams of a ragged block of `rows` on `caches`, each at its cache's position.
fn core_streams(caches: &[&mut Cache], rows: &[usize]) -> Result<Vec<Stream>> {
    caches
        .iter()
        .zip(rows.iter().zip(offsets(rows)))
        .map(|(c, (&r, o))| {
            Ok(Stream::new(
                usize::try_from(crate::decode::position(c)?)?,
                r,
                o,
            ))
        })
        .collect()
}

impl Model {
    /// `part` of the ragged attention core over every layer for the inputs `inp` on `caches` (the caches the
    /// inputs were built for, or copies of them; updated as the core updates them): the outputs to evaluate, lazy.
    /// For measurement (`probe`).
    pub(crate) fn core_batch_part(
        &self,
        inp: &CoreBatchInputs,
        caches: &mut [&mut Cache],
        part: CorePart,
    ) -> Result<Vec<Array>> {
        let guard = kernels(self)?;
        let k = &guard.2;
        let mut streams = core_streams(caches, &inp.rows)?;
        let mut memo = CoreMemo::default();
        let mut out = Vec::new();
        for (l, p) in inp.layers.iter().enumerate() {
            match part {
                CorePart::All => {
                    let (oq, _) =
                        ragged_core(self, k, l, p, &mut streams, caches, &mut memo, None)?;
                    out.push(oq.rows()?);
                }
                CorePart::Index => {
                    let p = prepare_streams(self, k, l, p, &mut streams, caches, false)?;
                    for ((core, st), s) in p.cores.into_iter().zip(p.stashes).zip(&streams) {
                        match core {
                            // mode A: the whole attention ran token by token
                            Core::Done(oq) => out.push(oq),
                            Core::Window | Core::Block | Core::Tokens { .. } => {
                                if let Some(parts) = attn::window_parts(self, l, &s.shared)? {
                                    out.push(parts.indices().clone());
                                    out.extend(parts.pooled().cloned());
                                }
                            }
                        }
                        out.push(st.window);
                        out.extend(st.compressor.into_iter().flat_map(|(a, b)| [a, b]));
                    }
                }
                CorePart::Window => {
                    for (s, c) in streams.iter().zip(caches.iter()) {
                        let lc = &c.layers[l];
                        let held = usize::try_from(lc.window.shape()[1])?;
                        let old = i32::try_from(s.start.min(self.cfg.window()).min(held))?;
                        let pr = p.rows(s.offset, s.rows)?;
                        let new = ops::reshape(&pr.packed, &[1, i32::try_from(s.rows)?, -1])?;
                        out.push(if old > 0 {
                            let kept = crate::decode::index::prefix(&lc.window, old, "window")?;
                            ops::concatenate(&[&kept, &new], 1)?
                        } else {
                            new
                        });
                    }
                }
                CorePart::Attn => {
                    if let Some(a) = &inp.attn[l] {
                        let blocks: Vec<&Array> = a.blocks.iter().collect();
                        let oq = k.attn.ragged_attention(
                            &a.q,
                            &a.layout,
                            &blocks,
                            a.parts.as_ref(),
                            &self.layers[l].attn.attn_sink,
                            &a.cos,
                            &a.sin,
                            None,
                        )?;
                        out.push(oq.rows()?);
                    }
                }
            }
            if matches!(part, CorePart::All | CorePart::Index) {
                for (c, s) in caches.iter_mut().zip(&streams) {
                    c.layers[l].offset = i32::try_from(s.start + s.rows)?;
                }
            }
        }
        Ok(out)
    }
}
#[cfg(test)]
mod tests;
