//! The batched step's attention sublayer: the B rows' projections in one pass (the verify block's
//! [`project`] / [`output`]: rows kernels or wide tiles) and the attention core of the B sequences in one pass. Row b
//! is one decode token on its own cache at its own position, as the verify block's mode A runs each of its tokens:
//! the window block of the B sequences in one dispatch (`leo_batch_window`: row b is sequence b's `window_append`
//! kv, each cache's new slot 1 a view of its block row), the compressor / indexer of the B sequences at once
//! ([`super::index`]: `token_step` of each, with sequence b's own token state across the layers), then the B
//! queries' attention in one call of the bq kernels
//! ([`VerifyAttnKernels::seq_attention`](crate::kernels::dspark_verify::attn::VerifyAttnKernels::seq_attention)),
//! each row over its own window and compressed rows, bit for bit decode's split attention on that sequence alone.

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, ops, tap};
use leo_tp::Collective;

use super::Choice;
use crate::Cache;
use crate::decode::attn::{window_append, window_idx};
use crate::dspark::verify::AttnOut;
use crate::dspark::verify::Rows;
use crate::dspark::verify::attn::{output, project};
use crate::dspark::verify::index::{TokenStep, layer_spec, reuses_parts, row2, token_step};
use crate::kernels::batch_window;
use crate::kernels::dspark_verify::VerifyKernels;
use crate::kernels::dspark_verify::attn::CompressedParts;
use crate::kernels::dspark_verify::native::Attended;

/// Layer `l`'s attention sublayer for the B rows `rows`, row b of sequence `caches[b]` at that cache's offset (the
/// position before the step): `rope` is the layer's RoPE variant's (cos, sin) f32 [B, rope_dim / 2] at those
/// positions, `steps[b]` sequence b's compressor / indexer state of this step and `parts` the step's compressed
/// parts of the last compressor / indexer layer (see [`attention_core`]). The projections run the kernels `choice`
/// names, the core the batched one (or the per-sequence loop, [`attn_loop`], when the probe forces it). Updates slots
/// 1-5 of each cache's layer `l` (not the offsets) and returns the summed attention output for the FFN side.
#[allow(clippy::too_many_arguments)]
pub(super) fn attn_block(
    m: &crate::Model,
    k: &VerifyKernels,
    l: usize,
    rows: &Rows,
    rope: &(Array, Array),
    caches: &mut [&mut Cache],
    steps: &mut [TokenStep],
    parts: &mut Option<CompressedParts>,
    comm: &dyn Collective,
    choice: Choice,
) -> Result<AttnOut> {
    let path = k.projections(choice.tiles, choice.native);
    let p = project(m, k, l, rows, rope.0.clone(), rope.1.clone(), path)?;
    let inputs = CoreInputs {
        x: p.x.as_ref(),
        qr: &p.qr,
        q: &p.q,
        packed: &p.packed,
        cos: &p.cos,
        sin: &p.sin,
    };
    let oq = if choice.attn_loop {
        attn_loop(m, k, l, &inputs, caches, steps)?
    } else {
        attention_core(m, k, l, &inputs, caches, steps, parts)?
    };
    output(m, k, l, &Attended::Rows(oq), p, comm, path)
}

/// The attention core's inputs for the B rows (the projections' outputs): x bf16 [B, dim] (the attention mix's normed
/// rows, on a layer that compresses or indexes), qr bf16 [B, q_lora], q bf16 [B, heads · head_dim] (RoPE'd), the new
/// window rows u8 [B, window_row] and the layer's RoPE rows cos / sin f32 [B, rope_dim / 2].
pub(crate) struct CoreInputs<'a> {
    pub x: Option<&'a Array>,
    pub qr: &'a Array,
    pub q: &'a Array,
    pub packed: &'a Array,
    pub cos: &'a Array,
    pub sin: &'a Array,
}

/// Layer `l`'s attention core of the B sequences: the window block ([`window_block`]), on a compressed layer that
/// compresses or indexes each sequence's compressed rows and selection ([`seq_parts`]), then one call of the bq
/// kernels over the B windows and the B sequences' compressed rows ([`layer_parts`]: `parts` carries them across the
/// layers that only read them). Returns act_quant(o) f32 [B, heads · head_dim].
pub(crate) fn attention_core(
    m: &crate::Model,
    k: &VerifyKernels,
    l: usize,
    inp: &CoreInputs<'_>,
    caches: &mut [&mut Cache],
    steps: &mut [TokenStep],
    parts: &mut Option<CompressedParts>,
) -> Result<Array> {
    let b = caches.len();
    ensure!(
        steps.len() == b && inp.q.shape()[0] == i32::try_from(b)?,
        "attention core: {} rows, {b} caches, {} token states",
        inp.q.shape()[0],
        steps.len()
    );
    tap::role("window");
    let w = window_block(m, l, inp.packed, caches)?;
    let fresh = seq_parts(m, k, l, inp.x, inp.qr, caches, steps)?;
    let parts = layer_parts(m, l, fresh, parts)?;
    tap::role("attention");
    seq_attention(m, k, l, inp, &w, parts)
}

/// The B queries' window rows for the bq kernels: windows u8 [B, window + 1, window_row] (row b the rows sequence
/// b's query reads, zero past them), wis i32 [B, window] and each row's count of window rows.
pub(crate) struct WindowBlock {
    pub windows: Array,
    pub wis: Array,
    pub nws: Vec<usize>,
}

/// Layer `l`'s window append of the B sequences and the [`WindowBlock`] of the rows their queries read, in one
/// dispatch (`leo_batch_window`): row b of the block is `window_append`'s kv of sequence b (its cached window's
/// first min(position, window, held) rows, then its new row; `packed` holds the new rows u8 [B, window_row]), and
/// each cache's new slot 1 is that row's last `window` rows (a view of the block), as `window_append` keeps them.
pub(crate) fn window_block(
    m: &crate::Model,
    l: usize,
    packed: &Array,
    caches: &mut [&mut Cache],
) -> Result<WindowBlock> {
    let b = caches.len();
    let window = m.cfg.window();
    let row = packed.shape()[1];
    let mut olds = Vec::with_capacity(b);
    for cache in caches.iter() {
        let c = &cache.layers[l];
        let pos = usize::try_from(c.offset)?;
        let held = usize::try_from(c.window.shape()[1])?;
        olds.push((c.window.clone(), pos.min(window).min(held)));
    }
    let refs: Vec<(&Array, usize)> = olds.iter().map(|(a, n)| (a, *n)).collect();
    let windows = batch_window::block(&refs, packed, window)?;
    let (mut wis, mut nws) = (Vec::with_capacity(b * window), Vec::with_capacity(b));
    for (j, (cache, &(_, old_len))) in caches.iter_mut().zip(&olds).enumerate() {
        let (j, nw) = (i32::try_from(j)?, old_len + 1);
        let (lo, hi) = (
            i32::try_from(nw.saturating_sub(window))?,
            i32::try_from(nw)?,
        );
        cache.layers[l].window = ops::slice(&windows, &[j, lo, 0], &[j + 1, hi, row], &[1, 1, 1])?;
        wis.extend(window_idx(window, old_len));
        nws.push(nw);
    }
    let wis = Array::from_slice(&wis, &[i32::try_from(b)?, i32::try_from(window)?]);
    Ok(WindowBlock { windows, wis, nws })
}

/// Layer `l`'s compressor / indexer of the B sequences, on a compressed layer that compresses or indexes (None on
/// any other layer): [`index::step`](super::index::step), B calls of `token_step` at once (each sequence on its own
/// cache, slots 2-5, and token state `steps[b]`), from the rows x bf16 [B, dim] and qr bf16 [B, q_lora]. Returns each
/// sequence's (compressed rows, selected ids).
pub(crate) fn seq_parts(
    m: &crate::Model,
    k: &VerifyKernels,
    l: usize,
    x: Option<&Array>,
    qr: &Array,
    caches: &mut [&mut Cache],
    steps: &mut [TokenStep],
) -> Result<Option<Vec<(Array, Array)>>> {
    let spec = layer_spec(&m.cfg, l)?;
    if spec.ratio == 0 || reuses_parts(&spec) {
        return Ok(None);
    }
    let x = x.with_context(|| format!("layer {l}: no normed rows for its compressor / indexer"))?;
    Ok(Some(super::index::step(m, k, l, x, qr, caches, steps)?))
}

/// Layer `l`'s compressed parts for the bq kernels (None on a layer without compression): from `fresh`, the
/// sequences' rows and selections of a layer that compresses or indexes ([`seq_parts`]), stored in `parts`; a layer
/// that does neither reads the last such layer's ([`reuses_parts`]), kept in `parts`.
pub(crate) fn layer_parts<'a>(
    m: &crate::Model,
    l: usize,
    fresh: Option<Vec<(Array, Array)>>,
    parts: &'a mut Option<CompressedParts>,
) -> Result<Option<&'a CompressedParts>> {
    if let Some(fresh) = fresh {
        let refs: Vec<(&Array, &Array)> = fresh.iter().map(|(p, i)| (p, i)).collect();
        *parts = Some(CompressedParts::per_token(&refs)?);
    }
    if m.cfg.compress_ratio(l) == 0 {
        return Ok(None);
    }
    ensure!(
        parts.is_some(),
        "layer {l} before the step's first compressor / indexer layer"
    );
    Ok(parts.as_ref())
}

/// The B queries' attention over `w` and `parts` in one call of the bq kernels (`inp`'s q, cos and sin).
pub(crate) fn seq_attention(
    m: &crate::Model,
    k: &VerifyKernels,
    l: usize,
    inp: &CoreInputs<'_>,
    w: &WindowBlock,
    parts: Option<&CompressedParts>,
) -> Result<Array> {
    let sink = &m.layers[l].attn.attn_sink;
    k.attn.seq_attention(
        inp.q, &w.windows, &w.wis, &w.nws, parts, sink, inp.cos, inp.sin,
    )
}

/// [`attention_core`] sequence by sequence: per sequence the window append, `token_step` on every compressed layer
/// and decode's split attention, the B rows concatenated. The batched core's oracle in the tests, and the probes'
/// forced per-sequence loop (measurement only).
pub(crate) fn attn_loop(
    m: &crate::Model,
    k: &VerifyKernels,
    l: usize,
    inp: &CoreInputs<'_>,
    caches: &mut [&mut Cache],
    steps: &mut [TokenStep],
) -> Result<Array> {
    let compressed = m.cfg.compress_ratio(l) > 0;
    let window = m.cfg.window();
    let sink = &m.layers[l].attn.attn_sink;
    let mut oqs = Vec::with_capacity(caches.len());
    for (b, (cache, step)) in caches.iter_mut().zip(steps.iter_mut()).enumerate() {
        let j = i32::try_from(b)?;
        let c = &mut cache.layers[l];
        let pos = usize::try_from(c.offset)?;
        let wa = window_append(Some(&c.window), &row2(inp.packed, j)?, pos, window)?;
        c.window = wa.slot.clone();
        let parts = if compressed {
            let x = inp.x.map(|x| row2(x, j)).transpose()?;
            let qr = row2(inp.qr, j)?;
            let pos = u32::try_from(pos)?;
            let (part, _) = token_step(m, l, x.as_ref(), &qr, None, pos, c, step)?;
            Some(part)
        } else {
            None
        };
        let oq = k.split.split_attention(
            &row2(inp.q, j)?,
            &wa.kv,
            parts.as_ref().map(|c| &c.0),
            &wa.wi,
            parts.as_ref().map(|c| &c.1),
            sink,
            &row2(inp.cos, j)?,
            &row2(inp.sin, j)?,
        )?;
        oqs.push(ops::reshape(&oq, &[1, -1])?);
    }
    ops::concatenate(&oqs.iter().collect::<Vec<_>>(), 0)
}
