//! The verify block's compressor and indexer, as the reference runtime's verify fold with
//! the wide-tile verify projections (`small`, `rows`):
//! - token by token (mode A: `decode_fused.compress_index` per token with the one-token compressor/indexer folds,
//!   `compressor_decode` / `indexer_decode`), each token with its own step state ([`TokenStep`], the token's `shared`
//!   dict);
//! - mode B: the same bits and token states, from the compressor and the index keys on the block ([`compress_block`])
//!   and each token's selection among the rows up to it; the indexer's wq_b rows come from the one-pass row GEMVs'
//!   `each_row` (the reference runtime's `verify_queries`, the same bits as the per-row projection mode A runs);
//! - on the block (mode C, `block_index_ok`: the reference runtime's `_compress_index` =
//!   `decode_fused.compress_index_block` with the compressor/indexer folds): [`compress_block`], the R queries'
//!   selection in one scores / select dispatch (past one scores chunk of keys, decode's chunked scan on the R rows),
//!   the candidate rows built once per block.
//!
//! [`compress_block`] runs on Leo's kernels (`kernels::dspark_verify::source`), from the projections to the packed
//! compressed row and index key. Each row keeps the bits of MLX's one-row GEMV, which the reference runtime runs per row
//! (`DF._rows`); a multi-row matmul rounds its f32 sums differently. [`block_steps`] is mode C for several streams at
//! once, on `kernels::dspark_verify::source_batch`: every step of the chain is one dispatch for all of them, except
//! the cache appends.
//!
//! Built on the decode stage's pieces (`decode::index`: `norm`, `linear`, `kv_row`, `index_key`, `index_query`,
//! `index_weights`, `full_select`, `candidate_select`) and its cache slots 2-5.

use std::collections::BTreeSet;

use anyhow::{Context, Result, bail, ensure};
use leo_mlx::ops::{self, Quantized};
use leo_mlx::{Array, Dtype, tap};

use crate::Model;
use crate::cache::{Grown, LayerCache};
use crate::config::{Config, QuantMode};
use crate::decode::index::{
    CHUNK_KEYS, IndexStage, KeyWeights, LayerSpec, RopeRow, Selection, candidate_select,
    full_select, index_key, index_query, index_weights, known_selection, kv_row, linear, norm,
    prefix,
};
use crate::decode::rope::{Rope, RopeParams};
use crate::kernels::dspark_verify::attn::{CompressedParts, cos_sin_rows};
use crate::kernels::dspark_verify::source_batch::{Slot, StreamRows};
use crate::kernels::dspark_verify::{Pin, VerifyKernels};
use crate::kernels::index_ragged::{
    MAX_KEYS as RAGGED_MAX_KEYS, MAX_STREAMS as RAGGED_MAX_STREAMS, RaggedIndexRows,
};
use crate::load::{self, Proj};

/// One verify token's compressor / indexer state across the layers (its `shared` dict, the decode `IndexStep`).
#[derive(Clone, Default)]
pub(crate) struct TokenStep {
    /// u8 [1, n, 288]: slot 2 of the last kv-source layer, up to this token.
    pub(crate) kv: Option<Array>,
    /// u8 [1, n, 68]: slot 3 of the last kv-source layer.
    pub(crate) index_k: Option<Array>,
    /// i32 [1, 1, C]: the last index-source layer's selection.
    pub(crate) idx: Option<Array>,
    /// i32 [1, 1, blocks · block]: the candidate source layer's blocks, expanded.
    pub(crate) candidates: Option<Array>,
}

/// The per-block state the layers share (the reference runtime's `shared` dict of one verify block). Fresh for every
/// block.
#[derive(Default)]
pub(crate) struct BlockShared {
    /// Modes A and B: each token's state (`shared["_verify_tokens"]`).
    tokens: Vec<TokenStep>,
    /// Mode C: slot 2 of the last kv-source layer (`block_kv`).
    kv: Option<Array>,
    /// Mode C: slot 3 of the last kv-source layer (`block_index_k`).
    index_k: Option<Array>,
    /// Mode C: the last index-source layer's selections i32 [1, R, C] (`block_idx`).
    idx: Option<Array>,
    /// Mode C: the candidate rows i32 [1, R, blocks · block] (`block_candidate_rows`).
    candidates: Option<Array>,
    /// Modes B and C: the attention's compressed part of the last compressor / indexer layer; the layers that
    /// read the same arrays reuse it (`window_attention_bq`'s memo).
    pub(crate) parts: Option<CompressedParts>,
    /// The block's RoPE rows (cos, sin) f32 [R, rope_dim / 2]: [plain, compressed] (`_cos_sin_rows`).
    rope: [Option<(Array, Array)>; 2],
}

impl BlockShared {
    /// Mode C: the block's compressed rows, slot 2 of the last kv-source layer.
    pub(crate) fn block_kv(&self) -> Option<&Array> {
        self.kv.as_ref()
    }

    /// The state of token `j` of a block of `rows` rows.
    pub(crate) fn token(&mut self, j: usize, rows: usize) -> &mut TokenStep {
        if self.tokens.len() < rows {
            self.tokens.resize_with(rows, TokenStep::default);
        }
        &mut self.tokens[j]
    }

    /// The RoPE rows of positions start .. start + rows of the plain (`compressed` false) or compressed variant,
    /// built once per block.
    pub(crate) fn rope_rows(
        &mut self,
        m: &Model,
        compressed: bool,
        start: usize,
        rows: usize,
    ) -> Result<(Array, Array)> {
        let slot = &mut self.rope[usize::from(compressed)];
        if let Some(t) = slot {
            ensure!(
                t.0.shape()[0] == i32::try_from(rows)?,
                "RoPE rows of another block"
            );
            return Ok(t.clone());
        }
        let t = if compressed {
            cos_sin_rows(&m.index.rope, start, rows)?
        } else {
            cos_sin_rows(&plain_rope(&m.cfg), start, rows)?
        };
        *slot = Some(t.clone());
        Ok(t)
    }
}

/// The plain layers' RoPE (`decode_fused._cos_sin` with `compressed = False`: `rope_theta`, no YaRN).
pub(crate) fn plain_rope(cfg: &Config) -> Rope {
    let t = &cfg.text_config;
    Rope::new(RopeParams {
        dim: cfg.rope_head_dim(),
        base: t.rope_theta,
        original_seq_len: 0,
        factor: t.rope_scaling.factor as f32,
        beta_fast: t.rope_scaling.beta_fast,
        beta_slow: t.rope_scaling.beta_slow,
    })
}

/// `decode_fused.block_index_ok`: whether the block from `start` runs the compressor / indexer on the block (every
/// token then selects `index_topk` keys in every compressed layer).
pub(crate) fn block_index_ok(cfg: &Config, start: usize) -> bool {
    let t = &cfg.text_config;
    let ratios: BTreeSet<usize> = (0..cfg.n_layers())
        .map(|l| cfg.compress_ratio(l))
        .filter(|&r| r > 0)
        .collect();
    if ratios.iter().any(|&r| (start + 1) / r < t.index_topk) {
        return false;
    }
    if let Some(src) = cfg.candidate_source_layer() {
        let ratio = cfg.compress_ratio(src);
        if ratio == 0 {
            return false;
        }
        let visible = (start + 1) / ratio;
        let blocks = t
            .candidate_topk_blocks
            .min(visible.div_ceil(t.candidate_block_size));
        if blocks * t.candidate_block_size < t.index_topk {
            return false;
        }
    }
    true
}

/// What layer `l` is for the compressor / indexer.
pub(crate) fn layer_spec(cfg: &Config, l: usize) -> Result<LayerSpec> {
    Ok(LayerSpec {
        ratio: u32::try_from(cfg.compress_ratio(l))?,
        kv_source: cfg.kv_source_layers().contains(&l),
        selection: cfg
            .index_source_layers()
            .contains(&l)
            .then(|| Selection::of(l, cfg.candidate_source_layer())),
    })
}

/// Whether layer `l` neither compresses nor indexes, so it reads the last source layers' rows and selection.
pub(crate) fn reuses_parts(spec: &LayerSpec) -> bool {
    !spec.kv_source && spec.selection.is_none()
}

/// Whether a layer's compressor or indexer reads the attention mix's normed rows.
pub(crate) fn reads_x(spec: &LayerSpec) -> bool {
    spec.ratio > 0 && !reuses_parts(spec)
}

/// An MXFP8 projection as `quantized_matmul` takes it.
fn quantized(p: &Proj) -> Result<Quantized<'_>> {
    ensure!(
        p.spec.mode == QuantMode::Mxfp8,
        "indexer wq_b is {:?}",
        p.spec
    );
    Ok(Quantized {
        w: &p.weight,
        scales: &p.scales,
        biases: None,
        group_size: i32::try_from(p.spec.group_size)?,
        bits: i32::try_from(p.spec.bits)?,
        mode: "mxfp8",
    })
}

/// `a[:, j:j + 1]` of a [1, R, ..] array.
fn row3(a: &Array, j: i32) -> Result<Array> {
    let s = a.shape();
    let mut lo = vec![0; s.len()];
    lo[1] = j;
    let mut hi = s.clone();
    hi[1] = j + 1;
    ops::slice(a, &lo, &hi, &vec![1; s.len()])
}

/// The compressor rows of a ratio > 1 layer after the first `rem` pending rows of the cache.
pub(crate) fn with_pending(
    cache: &LayerCache,
    rem: i32,
    kv: &Array,
    gate: &Array,
) -> Result<(Array, Array)> {
    if rem == 0 {
        return Ok((kv.clone(), gate.clone()));
    }
    Ok((
        ops::concatenate(&[&prefix(&cache.pend_kv, rem, "pending kv")?, kv], 1)?,
        ops::concatenate(&[&prefix(&cache.pend_gate, rem, "pending gate")?, gate], 1)?,
    ))
}

/// `Compressor.__call__`'s pooling of a ratio > 1 layer from its rows kv / gate f32 [1, n, head_dim] (the pending
/// rows, then the new projections): the normed latent of every complete group of `ratio` rows (None without one)
/// and the rows past the last group (the new slots 4 and 5).
fn pool(
    kv: &Array,
    gate: &Array,
    ratio: u32,
    weight: &Array,
    eps: f32,
    dtype: Dtype,
) -> Result<(Option<Array>, Array, Array)> {
    let s = kv.shape();
    let (rows, head, r) = (s[1], s[2], i32::try_from(ratio)?);
    let cutoff = rows / r * r;
    let tail = |a: &Array| ops::slice(a, &[0, cutoff, 0], &[1, rows, head], &[1, 1, 1]);
    let (pend_kv, pend_gate) = (tail(kv)?, tail(gate)?);
    if cutoff == 0 {
        return Ok((None, pend_kv, pend_gate));
    }
    let groups = |a: &Array| ops::reshape(&prefix(a, cutoff, "group")?, &[1, cutoff / r, r, head]);
    // mx.softmax over a non-last axis is MLX's composite softmax, as stock ran.
    let weights = ops::softmax(&groups(gate)?, &[2], false)?;
    let pooled = ops::sum(&ops::multiply(&groups(kv)?, &weights)?, &[2], false)?;
    let latent = norm(&ops::astype(&pooled, dtype)?, weight, eps)?;
    Ok((Some(latent), pend_kv, pend_gate))
}

/// The compressed-RoPE row (cos, sin) f32 [1, rope_dim / 2] at `pos`.
fn rope_row(st: &IndexStage, pos: u32) -> Result<(Array, Array)> {
    let (cos, sin) = st.rope.cos_sin(pos as usize);
    Ok((ops::reshape(&cos, &[1, -1])?, ops::reshape(&sin, &[1, -1])?))
}

/// The compressed-RoPE rows (cos, sin) f32 [n, rope_dim / 2] at `positions`.
fn rope_rows_at(st: &IndexStage, positions: &[usize]) -> Result<(Array, Array)> {
    let (cos, sin) = st.rope.table(positions);
    let shape = [i32::try_from(positions.len())?, -1];
    Ok((
        ops::reshape(&Array::from_slice(&cos, &[cos.len() as i32]), &shape)?,
        ops::reshape(&Array::from_slice(&sin, &[sin.len() as i32]), &shape)?,
    ))
}

/// The index query from its wq_b rows bf16 [1, L, heads · head_dim] (`indexer_decode` / `_index_block`):
/// `quantize_fp4(rope(q))` at the rows' positions (cos / sin [L, rope_dim / 2]).
pub(crate) fn finish_query(st: &IndexStage, q: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let l = q.shape()[1];
    let q = ops::reshape(q, &[1, l, st.cfg.heads, st.cfg.head_dim])?;
    st.kernels
        .fp4_act
        .call(&st.kernels.rope.call(&q, cos, sin)?)
}

/// The compressor's projections kv, gate f32 [1, n, head_dim] of a ratio > 1 kv-source layer for the verify stash:
/// the pending rows before the block, then each row's projection.
pub(crate) type CompressorRows = (Array, Array);

/// `decode_fused.compress_index` for one verify token of layer `l` (ratio > 0) at `pos`, with the reference runtime's
/// one-token folds: x bf16 [dim] (the attention mix's normed row, Some where the layer [`reads_x`]), qr bf16 [q_lora]
/// (attn_mid's), `query` the token's wq_b row bf16 [1, 1, heads · head_dim] from `each_row` (mode B) or None
/// (projected here, mode A). Updates slots 2-5 and the token's `step`. Returns (compressed rows u8 [1, n, 288],
/// selected ids i32 [1, 1, C]) and, on a ratio > 1 kv-source layer, this token's projections kv, gate f32
/// [1, 1, head_dim].
#[allow(clippy::too_many_arguments)]
pub(crate) fn token_step(
    m: &Model,
    l: usize,
    x: Option<&Array>,
    qr: &Array,
    query: Option<&Array>,
    pos: u32,
    cache: &mut LayerCache,
    step: &mut TokenStep,
) -> Result<((Array, Array), Option<CompressorRows>)> {
    let spec = layer_spec(&m.cfg, l)?;
    let (st, ratio) = (&m.index, spec.ratio);
    ensure!(ratio > 0, "layer {l}: compress_index on a ratio-0 layer");
    let eps = st.cfg.norm_eps;
    let w = &m.layers[l].attn;
    let x3 = || -> Result<Array> {
        let x = x.with_context(|| format!("layer {l}: a source layer without its normed row"))?;
        ops::reshape(x, &[1, 1, -1])
    };
    let (qcos, qsin) = rope_row(st, pos)?;
    let (rcos, rsin) = rope_row(st, pos / ratio * ratio)?;
    let row = RopeRow {
        cos: &rcos,
        sin: &rsin,
    };
    let first = i32::try_from(pos / ratio)?;
    let mut latent = None;
    let mut projected = None;
    if spec.kv_source {
        let c = w
            .compressor
            .as_ref()
            .with_context(|| format!("layer {l}: kv source without a compressor"))?;
        let x3 = x3()?;
        if ratio == 1 {
            latent = Some(norm(&linear(&x3, &c.wkv)?, &c.norm, eps)?);
        } else {
            let (wkv32, wgate32) = weights32(l, c)?;
            let x32 = ops::astype(&x3, Dtype::F32)?;
            let (kv, gate) = (linear(&x32, wkv32)?, linear(&x32, wgate32)?);
            let rem = i32::try_from(pos % ratio)?;
            let (all_kv, all_gate) = with_pending(cache, rem, &kv, &gate)?;
            let (lat, pend_kv, pend_gate) =
                pool(&all_kv, &all_gate, ratio, &c.norm, eps, x3.dtype())?;
            (cache.pend_kv, cache.pend_gate) = (pend_kv, pend_gate);
            latent = lat;
            projected = Some((kv, gate));
        }
        step.kv = Some(prefix(cache.kv.view(), first, "slot 2")?);
    }
    if let Some(selection) = spec.selection {
        let iw = w
            .indexer
            .as_ref()
            .with_context(|| format!("layer {l}: index source without an indexer"))?;
        if let Some(kw) = key_weights(iw)? {
            let keys = match &latent {
                Some(lat) => {
                    let key = index_key(&st.kernels, &kw, lat, &row, eps)?;
                    cache.index_k.append(&key, first)?
                }
                None => prefix(cache.index_k.view(), first, "index keys")?,
            };
            step.index_k = Some(keys);
        }
        let keys = step
            .index_k
            .clone()
            .context("index-source layer without index keys from a kv-source layer")?;
        let known = known_selection(
            &st.cfg,
            selection,
            keys.shape()[1],
            pos,
            ratio,
            step.candidates.as_ref(),
        )?;
        let ids = match known {
            // every visible key: no query, weights or scores (`known_selection`)
            Some((ids, cand)) => {
                if selection == Selection::FullWithBlocks {
                    step.candidates = cand;
                }
                ids
            }
            None => {
                let qrow = RopeRow {
                    cos: &qcos,
                    sin: &qsin,
                };
                let q = match query {
                    Some(q) => finish_query(st, q, &qcos, &qsin)?,
                    None => index_query(st, &quantized(&iw.wq_b)?, qr, &qrow)?,
                };
                let weights = index_weights(&st.cfg, &iw.weights_proj, &x3()?)?;
                match selection {
                    Selection::Full | Selection::FullWithBlocks => {
                        let blocks = selection == Selection::FullWithBlocks;
                        let (ids, cand) = full_select(st, &q, &keys, &weights, pos, ratio, blocks)?;
                        if blocks {
                            step.candidates = cand;
                        }
                        ids
                    }
                    Selection::Candidates => {
                        let cand = step
                            .candidates
                            .as_ref()
                            .context("candidate layer before the candidate source layer")?;
                        candidate_select(st, &q, &keys, &weights, pos, ratio, cand)?
                    }
                }
            }
        };
        step.idx = Some(ids);
    }
    if let Some(lat) = &latent {
        let packed = kv_row(&st.kernels, lat, &row)?;
        step.kv = Some(cache.kv.append(&packed, first)?);
    }
    match (&step.kv, &step.idx) {
        (Some(kv), Some(idx)) => Ok(((kv.clone(), idx.clone()), projected)),
        _ => bail!("layer {l} before the block's first kv-source and index-source layers"),
    }
}

/// The f32 copies of a ratio > 1 compressor's weights.
pub(crate) fn weights32(l: usize, c: &load::Compressor) -> Result<(&Array, &Array)> {
    match (&c.wkv32, &c.wgate32) {
        (Some(a), Some(b)) => Ok((a, b)),
        _ => bail!("layer {l}: ratio > 1 compressor without its f32 weights"),
    }
}

/// A kv-source indexer's key weights (wk, k_norm), None on an index-only layer.
pub(crate) fn key_weights(iw: &load::Indexer) -> Result<Option<KeyWeights<'_>>> {
    match (&iw.wk, &iw.k_norm) {
        (Some(wk), Some(k_norm)) => Ok(Some(KeyWeights { wk, k_norm })),
        (None, None) => Ok(None),
        _ => bail!("indexer with only one of wk and k_norm"),
    }
}

/// The key weights of a kv source's indexer.
fn source_keys(m: &Model, l: usize) -> Result<Option<KeyWeights<'_>>> {
    match &m.layers[l].attn.indexer {
        Some(iw) => key_weights(iw),
        None => Ok(None),
    }
}

/// The compressor of kv source `l` and its ratio, 1 or 2.
fn compressor(m: &Model, l: usize) -> Result<(&load::Compressor, usize)> {
    let c = m.layers[l]
        .attn
        .compressor
        .as_ref()
        .with_context(|| format!("layer {l}: kv source without a compressor"))?;
    let ratio = m.cfg.compress_ratio(l);
    ensure!(
        ratio == 1 + usize::from(c.wgate.is_some()),
        "layer {l}: a compressor of ratio {ratio}"
    );
    Ok((c, ratio))
}

/// The compressor and the index keys of kv source `l` on the block's R rows x bf16 [R, dim] from `start`
/// ([`SourceKernels`](crate::kernels::dspark_verify::source::SourceKernels)): appends the rows the block completes to
/// slots 2 and 3, once each, and sets slots 4 and 5 to the rows past the last group. The same bits as [`token_step`]'s
/// R times. Returns the compressor rows (the pending rows, then the R projections) of a ratio-2 layer.
fn compress_block(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    x: &Array,
    start: u32,
    cache: &mut LayerCache,
) -> Result<Option<CompressorRows>> {
    let (c, ratio) = compressor(m, l)?;
    let r = usize::try_from(x.shape()[0])?;
    let (start, first) = (start as usize, start as usize / ratio);
    let rem = start % ratio;
    let groups = (rem + r) / ratio;
    // the block's rows that the groups take; at most one more is past them
    let used = (groups * ratio).saturating_sub(rem);
    let (kv, gate) = k.source.project(x, &c.wkv, c.wgate.as_ref())?;
    if groups > 0 {
        let positions: Vec<usize> = (first..first + groups).map(|e| e * ratio).collect();
        let (cos, sin) = rope_rows_at(&m.index, &positions)?;
        let rope = (&cos, &sin);
        let pending = if rem > 0 {
            Some((
                prefix(&cache.pend_kv, 1, "pending kv")?,
                prefix(&cache.pend_gate, 1, "pending gate")?,
            ))
        } else {
            None
        };
        let new_gate = gate.as_ref().map(|g| mid(g, 0, used)).transpose()?;
        let (latent, packed) = k.source.row(
            pending.as_ref().map(|(kv, gate)| (kv, gate)),
            &mid(&kv, 0, used)?,
            new_gate.as_ref(),
            &c.norm,
            rope,
        )?;
        let first = i32::try_from(first)?;
        if let Some(kw) = source_keys(m, l)? {
            let keys = k.source.key(&latent, kw.wk, kw.k_norm, rope)?;
            cache.index_k.append(&keys, first)?;
        }
        cache.kv.append(&packed, first)?;
    }
    let Some(gate) = gate else {
        return Ok(None);
    };
    let stash = with_pending(cache, i32::try_from(rem)?, &kv, &gate)?;
    (cache.pend_kv, cache.pend_gate) = (mid(&kv, used, r - used)?, mid(&gate, used, r - used)?);
    Ok(Some(stash))
}

/// Mode B (`fold/verify._token_parts`): `compress_index` for the R rows x bf16 [R, dim], qr bf16 [R, q_lora] from
/// `start`, with [`token_step`]'s bits: a kv source's rows and keys on the block ([`compress_block`]), of which each
/// token sees those up to it; the selections token by token, their wq_b rows from `each_row` (the one-pass row GEMVs).
/// Sets `shared.parts` (per token: the compressed rows up to it, its selection). Returns the compressor rows (the
/// pending rows, then the R projections) of a ratio > 1 kv source.
#[allow(clippy::too_many_arguments)]
pub(crate) fn token_parts(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    x: &Array,
    qr: &Array,
    start: u32,
    cache: &mut LayerCache,
    shared: &mut BlockShared,
) -> Result<Option<CompressorRows>> {
    let spec = layer_spec(&m.cfg, l)?;
    let (st, ratio) = (&m.index, spec.ratio);
    let rows = usize::try_from(x.shape()[0])?;
    let positions = start..start + u32::try_from(rows)?;
    let mut stash = None;
    if spec.kv_source {
        stash = compress_block(m, k, l, x, start, cache)?;
        let keyed = source_keys(m, l)?.is_some();
        for (j, pos) in positions.clone().enumerate() {
            let (n, step) = (i32::try_from((pos + 1) / ratio)?, shared.token(j, rows));
            step.kv = Some(prefix(cache.kv.view(), n, "slot 2")?);
            if keyed {
                step.index_k = Some(prefix(cache.index_k.view(), n, "index keys")?);
            }
        }
    }
    if let Some(selection) = spec.selection {
        let iw = m.layers[l]
            .attn
            .indexer
            .as_ref()
            .with_context(|| format!("layer {l}: index source without an indexer"))?;
        let keys = (0..rows)
            .map(|j| shared.token(j, rows).index_k.clone())
            .collect::<Option<Vec<_>>>()
            .context("index-source layer without index keys from a kv-source layer")?;
        // the tokens that select every visible key need no query, weights or scores (`known_selection`)
        let mut known = Vec::with_capacity(rows);
        for (j, pos) in positions.clone().enumerate() {
            let cand = shared.token(j, rows).candidates.as_ref();
            let width = keys[j].shape()[1];
            known.push(known_selection(
                &st.cfg, selection, width, pos, ratio, cand,
            )?);
        }
        let queries = if known.iter().any(Option::is_none) {
            Some(k.proj.each_row(qr, &iw.wq_b)?)
        } else {
            None
        };
        for (j, (pos, known)) in positions.zip(known).enumerate() {
            let step = shared.token(j, rows);
            let (ids, cand) = match (known, &queries) {
                (Some(known), _) => known,
                (None, Some(q)) => {
                    let (cos, sin) = rope_row(st, pos)?;
                    let row = |a: &Array| ops::reshape(&row2(a, j as i32)?, &[1, 1, -1]);
                    let queries = Queries {
                        q: &finish_query(st, &row(q)?, &cos, &sin)?,
                        weights: &index_weights(&st.cfg, &iw.weights_proj, &row(x)?)?,
                    };
                    let req = SelectReq {
                        keys: &keys[j],
                        start: pos,
                        rows: 1,
                        candidates: step.candidates.as_ref(),
                    };
                    select_one(m, l, selection, ratio, queries, &req)?
                }
                (None, None) => bail!("layer {l}: a scored row without its query"),
            };
            if cand.is_some() {
                step.candidates = cand;
            }
            step.idx = Some(ids);
        }
    }
    let parts = (0..rows)
        .map(|j| {
            let step = shared.token(j, rows);
            Some((step.kv.clone()?, step.idx.clone()?))
        })
        .collect::<Option<Vec<_>>>()
        .with_context(|| {
            format!("layer {l} before the block's first kv-source and index-source layers")
        })?;
    let refs: Vec<(&Array, &Array)> = parts.iter().map(|(p, i)| (p, i)).collect();
    shared.parts = Some(CompressedParts::per_token(&refs)?);
    Ok(stash)
}

/// Row `j` of a [R, n] array as [n].
pub(crate) fn row2(a: &Array, j: i32) -> Result<Array> {
    let n = a.shape()[1];
    ops::reshape(&ops::slice(a, &[j, 0], &[j + 1, n], &[1, 1])?, &[n])
}

/// Mode C (`fold/verify._compress_index`, rows = True): the compressor and indexer of layer `l` (a kv or index
/// source) on the block's R rows x bf16 [R, dim], qr bf16 [R, q_lora] from `start`, a kv source's compressor and keys
/// by [`compress_block`]. `projected`: the rows' index queries before RoPE, when the caller has them; else `each_row`
/// projects them from `qr`. Updates slots 2-5 and the block state, sets `shared.parts` (the block's compressed rows, each
/// token its selection). Returns the compressor rows (the pending rows, then the R projections) of a ratio > 1 kv
/// source.
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_step(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    x: &Array,
    qr: &Array,
    projected: Option<&Array>,
    start: u32,
    cache: &mut LayerCache,
    shared: &mut BlockShared,
) -> Result<Option<CompressorRows>> {
    let spec = layer_spec(&m.cfg, l)?;
    let (st, ratio) = (&m.index, spec.ratio);
    ensure!(
        ratio > 0 && !reuses_parts(&spec),
        "layer {l}: no compressor or indexer"
    );
    let w = &m.layers[l].attn;
    let r = u32::try_from(x.shape()[0])?;
    let x3 = ops::reshape(x, &[1, i32::try_from(r)?, -1])?;
    let end = start + r;
    let mut stash = None;
    if spec.kv_source {
        stash = compress_block(m, k, l, x, start, cache)?;
        let n = i32::try_from(end / ratio)?;
        shared.kv = Some(prefix(cache.kv.view(), n, "slot 2")?);
        if source_keys(m, l)?.is_some() {
            shared.index_k = Some(prefix(cache.index_k.view(), n, "index keys")?);
        }
    }
    if let Some(selection) = spec.selection {
        let iw = w
            .indexer
            .as_ref()
            .with_context(|| format!("layer {l}: index source without an indexer"))?;
        let keys = shared
            .index_k
            .clone()
            .context("index-source layer without index keys from a kv-source layer")?;
        let positions: Vec<usize> = (start..end).map(|p| p as usize).collect();
        let (qcos, qsin) = rope_rows_at(st, &positions)?;
        let q = match projected {
            Some(q) => q.clone(),
            None => k.proj.each_row(qr, &iw.wq_b)?,
        };
        let q = finish_query(st, &ops::expand_dims(&q, &[0])?, &qcos, &qsin)?;
        let weights = (0..i32::try_from(r)?)
            .map(|j| index_weights(&st.cfg, &iw.weights_proj, &row3(&x3, j)?))
            .collect::<Result<Vec<_>>>()?;
        let weights = ops::concatenate(&weights.iter().collect::<Vec<_>>(), 1)?;
        let queries = Queries {
            q: &q,
            weights: &weights,
        };
        let req = SelectReq {
            keys: &keys,
            start,
            rows: r,
            candidates: shared.candidates.as_ref(),
        };
        let (ids, candidates) = select_rows(m, k, l, selection, ratio, queries, &[req])?
            .streams
            .pop()
            .context("one selection")?;
        if candidates.is_some() {
            shared.candidates = candidates;
        }
        shared.idx = Some(ids);
    }
    let (Some(kv), Some(idx)) = (&shared.kv, &shared.idx) else {
        bail!("layer {l} before the block's first kv-source and index-source layers");
    };
    shared.parts = Some(CompressedParts::block(kv, idx, r as usize)?);
    Ok(stash)
}

/// One stream of [`block_steps`]: its `rows` rows from `start`, its cache's layer and its block state.
pub(crate) struct BlockReq<'a> {
    pub rows: usize,
    pub start: u32,
    pub cache: &'a mut LayerCache,
    pub shared: &'a mut BlockShared,
}

/// `a[:, lo:lo + n]` of a [1, N, ..] array.
fn mid(a: &Array, lo: usize, n: usize) -> Result<Array> {
    let s = a.shape();
    let mut start = vec![0; s.len()];
    let mut stop = s.clone();
    start[1] = i32::try_from(lo)?;
    stop[1] = i32::try_from(lo + n)?;
    ops::slice(a, &start, &stop, &vec![1; s.len()])
}

/// Where one stream's rows of a kv source's block are.
struct Span {
    /// The first group the block completes, and how many it completes.
    first: usize,
    groups: usize,
    /// The stream's first row of the projections and their number: the pending row, if there is one, then its own.
    at: usize,
    held: usize,
}

/// [`compress_block`] of kv source `l` for several streams, their rows x bf16 [N, dim] in order: each stream's cache
/// slots 2-5 and compressor rows as its own [`compress_block`]'s. The projections, the compressed rows and the index
/// keys are one dispatch each ([`SourceBatch`](crate::kernels::dspark_verify::source_batch::SourceBatch)), then every
/// stream with a complete group updates its two slots.
fn compress_blocks(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    x: &Array,
    reqs: &mut [BlockReq],
) -> Result<Vec<Option<CompressorRows>>> {
    let (c, ratio) = compressor(m, l)?;
    let kernels = &k.source_batch;
    tap::role("compressor");
    let mut rows = 0;
    let spans: Vec<Span> = reqs
        .iter()
        .map(|q| {
            let start = q.start as usize;
            let (at, held) = (rows, start % ratio + q.rows);
            rows += held;
            Span {
                first: start / ratio,
                groups: held / ratio,
                at,
                held,
            }
        })
        .collect();
    let pending = reqs
        .iter()
        .map(|q| {
            if (q.start as usize).is_multiple_of(ratio) {
                return Ok(None);
            }
            Ok(Some((
                prefix(&q.cache.pend_kv, 1, "pending kv")?,
                prefix(&q.cache.pend_gate, 1, "pending gate")?,
            )))
        })
        .collect::<Result<Vec<Option<CompressorRows>>>>()?;
    let streams: Vec<StreamRows> = reqs
        .iter()
        .zip(&pending)
        .map(|(q, pending)| StreamRows {
            pending: pending.as_ref().map(|(kv, gate)| (kv, gate)),
            rows: q.rows,
        })
        .collect();
    let (kv, gate) = kernels.project(x, &c.wkv, c.wgate.as_ref(), &streams)?;
    // every group's position and first row
    let (mut positions, mut firsts) = (Vec::new(), Vec::new());
    for s in &spans {
        for g in 0..s.groups {
            positions.push((s.first + g) * ratio);
            firsts.push(i32::try_from(s.at + g * ratio)?);
        }
    }
    if !positions.is_empty() {
        let (cos, sin) = rope_rows_at(&m.index, &positions)?;
        let rope = (&cos, &sin);
        let mut latents = None;
        append_groups(
            reqs,
            &spans,
            |c| &mut c.kv,
            |slots| {
                let (latent, rows) =
                    kernels.row(&kv, gate.as_ref(), &firsts, &c.norm, rope, slots)?;
                latents = Some(latent);
                Ok(rows)
            },
        )?;
        if let (Some(kw), Some(latents)) = (source_keys(m, l)?, &latents) {
            tap::role("index keys");
            append_groups(
                reqs,
                &spans,
                |c| &mut c.index_k,
                |slots| kernels.key(latents, kw.wk, kw.k_norm, rope, slots),
            )?;
        }
    }
    let Some(gate) = gate else {
        return Ok(vec![None; reqs.len()]);
    };
    reqs.iter_mut()
        .zip(&spans)
        .map(|(q, s)| {
            // the rows past the last group, at most one
            let used = s.groups * ratio;
            let left = |a: &Array| mid(a, s.at + used, s.held - used);
            (q.cache.pend_kv, q.cache.pend_gate) = (left(&kv)?, left(&gate)?);
            Ok(Some((mid(&kv, s.at, s.held)?, mid(&gate, s.at, s.held)?)))
        })
        .collect()
}

/// Appends to `slot` of every stream that completes groups the rows `make` gives for them: per stream the rows its next
/// buffer misses, then the new ones.
fn append_groups(
    reqs: &mut [BlockReq],
    spans: &[Span],
    slot: impl Fn(&mut LayerCache) -> &mut Grown,
    make: impl FnOnce(&[Slot]) -> Result<Vec<Option<Array>>>,
) -> Result<()> {
    let (mut updates, mut slots) = (Vec::new(), Vec::new());
    for (q, s) in reqs.iter_mut().zip(spans) {
        let slot: &Grown = slot(q.cache);
        let view = slot.view();
        let rows = [1, i32::try_from(s.groups)?, view.shape()[2]];
        let update = slot.update(&rows, view.dtype(), i32::try_from(s.first)?)?;
        slots.push(Slot {
            view,
            missing: update.missing(),
            groups: s.groups,
        });
        updates.push(update);
    }
    let rows = make(&slots)?;
    for ((q, update), rows) in reqs.iter_mut().zip(updates).zip(rows) {
        if let Some(rows) = rows {
            slot(q.cache).write(update, &rows)?;
        }
    }
    Ok(())
}

/// What [`block_steps`] returns besides the streams' caches and block states.
pub(crate) struct Blocks {
    /// Each stream's compressor rows (ratio > 1 kv source), as [`block_step`].
    pub compressors: Vec<Option<CompressorRows>>,
    /// The streams' selections in one array ([`Selected::ids`]).
    pub ids: Option<Array>,
}

/// [`block_step`] of layer `l` for several streams at once (the ragged verify's mode C streams), their N rows
/// x bf16 [N, dim] and qr bf16 [N, q_lora] in order: each stream's outputs, cache slots 2-5 and block state as its own
/// [`block_step`]'s. The compressor and the index keys run once over all rows ([`compress_blocks`]), as do the index
/// queries (`projected`, or an `each_row` pass over `qr`, then RoPE and the fp4 act-quant), the head weights (one batched
/// GEMV, each row's sums as that row alone) and the selection ([`select_rows`]).
pub(crate) fn block_steps(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    x: &Array,
    qr: &Array,
    projected: Option<&Array>,
    reqs: &mut [BlockReq],
) -> Result<Blocks> {
    let spec = layer_spec(&m.cfg, l)?;
    let (st, ratio) = (&m.index, spec.ratio);
    ensure!(
        ratio > 0 && !reuses_parts(&spec) && !reqs.is_empty(),
        "layer {l}: no compressor or indexer"
    );
    let compressors = if spec.kv_source {
        let rows = compress_blocks(m, k, l, x, reqs)?;
        let keyed = source_keys(m, l)?.is_some();
        for q in reqs.iter_mut() {
            let n = i32::try_from((q.start as usize + q.rows) / ratio as usize)?;
            q.shared.kv = Some(prefix(q.cache.kv.view(), n, "slot 2")?);
            if keyed {
                q.shared.index_k = Some(prefix(q.cache.index_k.view(), n, "index keys")?);
            }
        }
        rows
    } else {
        vec![None; reqs.len()]
    };
    let mut ids = None;
    if let Some(selection) = spec.selection {
        let iw = m.layers[l]
            .attn
            .indexer
            .as_ref()
            .with_context(|| format!("layer {l}: index source without an indexer"))?;
        let positions: Vec<usize> = reqs
            .iter()
            .flat_map(|q| q.start as usize..q.start as usize + q.rows)
            .collect();
        let (qcos, qsin) = rope_rows_at(st, &positions)?;
        tap::role("index query");
        let q = match projected {
            Some(q) => q.clone(),
            None => k.proj.each_row(qr, &iw.wq_b)?,
        };
        let q = finish_query(st, &ops::expand_dims(&q, &[0])?, &qcos, &qsin)?;
        let weights = crate::batch::index::head_weights(m, &iw.weights_proj, x)?;
        let queries = Queries {
            q: &q,
            weights: &weights,
        };
        let sel =
            reqs.iter()
                .map(|q| {
                    Ok(SelectReq {
                        keys: q.shared.index_k.as_ref().context(
                            "index-source layer without index keys from a kv-source layer",
                        )?,
                        start: q.start,
                        rows: u32::try_from(q.rows)?,
                        candidates: q.shared.candidates.as_ref(),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
        tap::role("index scores");
        let selected = select_rows(m, k, l, selection, ratio, queries, &sel)?;
        ids = selected.ids;
        for (q, (ids, cand)) in reqs.iter_mut().zip(selected.streams) {
            if cand.is_some() {
                q.shared.candidates = cand;
            }
            q.shared.idx = Some(ids);
        }
    }
    for q in reqs.iter_mut() {
        let (Some(kv), Some(idx)) = (&q.shared.kv, &q.shared.idx) else {
            bail!("layer {l} before the block's first kv-source and index-source layers");
        };
        q.shared.parts = Some(CompressedParts::block(kv, idx, q.rows)?);
    }
    Ok(Blocks { compressors, ids })
}

/// The rows of a mode C selection ([`select_rows`]), every stream's in order: index queries q bf16
/// [1, N, heads, head_dim] and head weights f32 [1, N, heads].
#[derive(Clone, Copy)]
pub(crate) struct Queries<'a> {
    pub q: &'a Array,
    pub weights: &'a Array,
}

/// One stream of a mode C selection ([`select_rows`]): its index keys [1, n, 68] (all visible), its R rows and the
/// position of the first one, and on a candidate layer its candidate rows i32 [1, R, blocks · block].
#[derive(Clone, Copy)]
pub(crate) struct SelectReq<'a> {
    pub keys: &'a Array,
    pub start: u32,
    pub rows: u32,
    pub candidates: Option<&'a Array>,
}

/// The streams' selections ([`select_rows`]).
pub(crate) struct Selected {
    /// Each stream's selected ids i32 [1, R, C] and, on the candidate source layer (`FullWithBlocks`), its candidate
    /// rows i32 [1, R, blocks · block].
    pub streams: Vec<(Array, Option<Array>)>,
    /// The ids of all rows i32 [1, N, C]; None when the streams do not select the same number of keys.
    pub ids: Option<Array>,
}

impl Selected {
    /// Of streams that did not all select in one call.
    fn new(streams: Vec<(Array, Option<Array>)>) -> Result<Self> {
        let count = |s: &(Array, _)| s.0.shape()[2];
        let same = streams.windows(2).all(|w| count(&w[0]) == count(&w[1]));
        let ids = match &streams[..] {
            [one] => Some(one.0.clone()),
            _ if same => {
                let ids: Vec<&Array> = streams.iter().map(|s| &s.0).collect();
                Some(ops::concatenate(&ids, 1)?)
            }
            _ => None,
        };
        Ok(Self { streams, ids })
    }
}

// A full-scan stream past one scores chunk selects alone ([`select_rows`]): the ragged scores take up to that many keys.
const _: () = assert!(RAGGED_MAX_KEYS == CHUNK_KEYS);

/// Mode C's selection of layer `l` (an index source, `selection`, compression `ratio`) for each stream of `reqs`, their
/// rows' `queries` in order. Each stream's scores against its own keys, then its selection (`packed_index_topk` for a
/// block, decode's [`full_select`] on the R rows: up to one scores chunk `index_select` of the visible keys' scores
/// and `tile_topk` with the latest-key rule for the candidate blocks, past it the chunked scan; `candidate_select`
/// on a candidate layer).
///
/// A full-scan stream of more than one scores chunk (`CHUNK_KEYS`) keys selects alone ([`select_one`], chunked).
/// Of the others, two or more streams of [`INDEX_MIN_ROWS`] rows or more in all take the ragged scores
/// ([`select_ragged`]: every stream's scores in one dispatch, one select), else each stream its own scores and
/// select ([`select_one`]); both give each stream the same bits. The output is in the order of `reqs`.
pub(crate) fn select_rows(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    selection: Selection,
    ratio: u32,
    queries: Queries,
    reqs: &[SelectReq],
) -> Result<Selected> {
    let alone =
        |r: &SelectReq| selection != Selection::Candidates && r.keys.shape()[1] > CHUNK_KEYS;
    let together: Vec<SelectReq> = reqs.iter().filter(|r| !alone(r)).copied().collect();
    let rows: u32 = together.iter().map(|r| r.rows).sum();
    let ragged = match k.pin_index {
        Pin::Rule => together.len() >= 2 && rows as usize >= INDEX_MIN_ROWS,
        Pin::Off => false,
        Pin::On => together.len() >= 2,
    } && together.len() <= RAGGED_MAX_STREAMS;
    if ragged && together.len() == reqs.len() {
        return select_ragged(m, k, l, selection, ratio, queries, reqs);
    }
    // each stream's own rows
    let mut first = 0;
    let own = reqs
        .iter()
        .map(|r| {
            let (at, n) = (first, r.rows as usize);
            first += n;
            Ok((mid(queries.q, at, n)?, mid(queries.weights, at, n)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut joint = if ragged {
        let (q, w): (Vec<&Array>, Vec<&Array>) = reqs
            .iter()
            .zip(&own)
            .filter(|(r, _)| !alone(r))
            .map(|(_, (q, w))| (q, w))
            .unzip();
        let queries = Queries {
            q: &ops::concatenate(&q, 1)?,
            weights: &ops::concatenate(&w, 1)?,
        };
        select_ragged(m, k, l, selection, ratio, queries, &together)?.streams
    } else {
        vec![]
    }
    .into_iter();
    let streams = reqs
        .iter()
        .zip(&own)
        .map(|(req, (q, weights))| {
            if ragged && !alone(req) {
                joint.next().context("a ragged selection per stream")
            } else {
                select_one(m, l, selection, ratio, Queries { q, weights }, req)
            }
        })
        .collect::<Result<_>>()?;
    Selected::new(streams)
}

/// From this many rows a ragged verify's selection of two or more streams takes the ragged index scores
/// ([`select_ragged`]), below it each stream's own ([`select_one`]): the same bits. From 6 rows the ragged path is
/// as fast at 2K and 16K tokens (within 0.13 ms) and about 1 ms faster at 128K (two Macs, 2026-12-05,
/// docs/kernels.md); below it the one-Mac probe has it up to 0.6 ms slower at 16K.
pub(crate) const INDEX_MIN_ROWS: usize = 6;

/// The key count of a stream's full-scan selection: all its keys are visible to its last row.
fn full_width(l: usize, req: &SelectReq, ratio: u32) -> Result<i32> {
    let width = req.keys.shape()[1];
    let visible = width.min(i32::try_from((req.start + req.rows) / ratio)?);
    ensure!(
        visible == width,
        "layer {l}: index keys {width} past the visible {visible}"
    );
    Ok(width)
}

/// [`select_rows`] of one stream: on a full-scan layer decode's [`full_select`] on its R rows (one scores chunk:
/// its scores, its select and the candidate blocks' `tile_topk`; past it the chunked scan), on a candidate layer
/// `candidate_select`.
fn select_one(
    m: &Model,
    l: usize,
    selection: Selection,
    ratio: u32,
    queries: Queries,
    req: &SelectReq,
) -> Result<(Array, Option<Array>)> {
    let st = &m.index;
    let Queries { q, weights } = queries;
    let SelectReq {
        keys,
        start,
        candidates,
        ..
    } = *req;
    match selection {
        Selection::Full | Selection::FullWithBlocks => {
            full_width(l, req, ratio)?;
            full_select(
                st,
                q,
                keys,
                weights,
                start,
                ratio,
                selection == Selection::FullWithBlocks,
            )
            .with_context(|| format!("layer {l}"))
        }
        Selection::Candidates => {
            let cand = candidates.context("candidate layer before the candidate source layer")?;
            Ok((
                candidate_select(st, q, keys, weights, start, ratio, cand)?,
                None,
            ))
        }
    }
}

/// [`select_rows`] of several streams at once, each of at most one scores chunk of keys on a full-scan layer: every
/// stream's scores in one ragged dispatch
/// ([`IndexRagged::scores`](crate::kernels::index_ragged::IndexRagged::scores), row by row its stream's
/// `IndexScores` bit for bit, padded with -inf to the widest stream), one select over all rows (each stream keeps its
/// own count of ids, its own selection), and on the candidate source layer the rows' candidate blocks at once
/// ([`SourceBatch::candidates`](crate::kernels::dspark_verify::source_batch::SourceBatch::candidates)), of which each
/// stream keeps its own count too.
fn select_ragged(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    selection: Selection,
    ratio: u32,
    queries: Queries,
    reqs: &[SelectReq],
) -> Result<Selected> {
    let (st, cfg) = (&m.index, &m.index.cfg);
    let rows = reqs
        .iter()
        .map(|req| {
            let candidates = match selection {
                Selection::Full | Selection::FullWithBlocks => {
                    full_width(l, req, ratio)?;
                    None
                }
                Selection::Candidates => Some(
                    req.candidates
                        .context("candidate layer before the candidate source layer")?,
                ),
            };
            Ok(RaggedIndexRows {
                rows: i32::try_from(req.rows)?,
                keys: req.keys,
                start: i32::try_from(req.start)?,
                key_start: 0,
                candidates,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let (ratio, select) = (i32::try_from(ratio)?, &st.kernels.select);
    let ragged = &k.index_ragged;
    let scores = ragged.scores(queries.q, queries.weights, &rows, ratio)?;
    tap::role("index select");
    let ids = ragged.select(select, &scores, cfg.topk)?;
    let own = scores.split(&ids, |width| cfg.topk.min(width))?;
    let candidates = if selection == Selection::FullWithBlocks {
        tap::role("index candidates");
        let (block, most) = (cfg.block, cfg.candidate_blocks);
        let positions: Vec<i32> = rows
            .iter()
            .flat_map(|r| r.start..r.start + r.rows)
            .collect();
        let all =
            k.source_batch
                .candidates(select, &scores.scores, &positions, ratio, block, most)?;
        let own = scores.split(&all, |width| most.min((width + block - 1) / block) * block)?;
        own.into_iter().map(Some).collect()
    } else {
        vec![None; reqs.len()]
    };
    let count = ids.shape()[2];
    let same = scores.widths.iter().all(|&width| width >= count);
    Ok(Selected {
        streams: own.into_iter().zip(candidates).collect(),
        ids: same.then_some(ids),
    })
}

#[cfg(test)]
mod batch_tests;
#[cfg(test)]
mod source_tests;
#[cfg(test)]
mod tests {
    use leo_mlx::test::gpu_lock;

    use super::*;
    use crate::decode::index::{expand_candidates, valid_sorted};
    use crate::dspark::verify::{kernels, tests::model};
    use crate::kernels::index::TileSelect;

    /// SplitMix64.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ (z >> 31)) % n
        }
    }

    /// One stream: R rows from `start` against n packed keys, all visible to its last row.
    struct Stream {
        q: Array,
        w: Array,
        keys: Array,
        start: u32,
        rows: u32,
    }

    impl Stream {
        /// R rows of fp4-valued queries (power-of-two scales 2^-2 .. 2^1 per 32, as the fp4 act-quant gives) and
        /// head weights in {±1/2, ±1}, against `n` random packed keys (e8m0 scales 125 ..= 128) at key ratio
        /// `ratio`: the last row at position n · ratio - 1.
        fn new(rng: &mut Rng, st: &IndexStage, n: i32, rows: u32, ratio: u32) -> Self {
            const FP4: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let (heads, d) = (st.cfg.heads, st.cfg.head_dim);
            let r = rows as i32;
            let mut q = vec![0f32; (r * heads * d) as usize];
            for g in q.chunks_mut(32) {
                let s = 2f32.powi(rng.below(4) as i32 - 2);
                for x in g {
                    let code = rng.below(16) as usize;
                    *x = if code & 8 != 0 { -s } else { s } * FP4[code & 7];
                }
            }
            let w: Vec<f32> = (0..r * heads)
                .map(|_| [-1.0, -0.5, 0.5, 1.0][rng.below(4) as usize])
                .collect();
            let row = (d / 2 + d / 32) as usize;
            let keys: Vec<u8> = (0..n as usize * row)
                .map(|i| {
                    if i % row < row - 4 {
                        rng.below(256) as u8
                    } else {
                        125 + rng.below(4) as u8
                    }
                })
                .collect();
            Self {
                q: ops::astype(&Array::from_slice(&q, &[1, r, heads, d]), Dtype::BF16).unwrap(),
                w: Array::from_slice(&w, &[1, r, heads]),
                keys: Array::from_slice(&keys, &[1, n, row as i32]),
                start: n as u32 * ratio - rows,
                rows,
            }
        }

        fn req(&self) -> SelectReq<'_> {
            SelectReq {
                keys: &self.keys,
                start: self.start,
                rows: self.rows,
                candidates: None,
            }
        }
    }

    /// The candidate rows i32 [1, R, blocks · block] of a stream's full-scan scores f32 [1, R, width] at the candidate
    /// source layer: `tile_topk` of the blocks with the latest-key rule.
    fn candidate_blocks(
        st: &IndexStage,
        scores: &Array,
        width: i32,
        start: u32,
        ratio: u32,
    ) -> Result<Array> {
        let count = st
            .cfg
            .candidate_blocks
            .min((width + st.cfg.block - 1) / st.cfg.block);
        let sel = TileSelect {
            count,
            block: st.cfg.block,
            offset: 0,
            latest: Some((i32::try_from(start)?, i32::try_from(ratio)?)),
        };
        let (values, blocks) = st.kernels.tile_topk.call(scores, &sel)?;
        let blocks = valid_sorted(&values, &blocks)?;
        expand_candidates(&blocks, st.cfg.block)
    }

    /// A selection's ids and candidate rows as host vectors.
    type Picked = (Vec<i32>, Option<Vec<i32>>);

    fn picked(sel: &(Array, Option<Array>)) -> Picked {
        (
            sel.0.to_vec::<i32>().unwrap(),
            sel.1.as_ref().map(|c| c.to_vec::<i32>().unwrap()),
        )
    }

    /// Decode's chunked selection row by row: row j alone at position start + j against its visible keys.
    fn decode_rows(st: &IndexStage, s: &Stream, ratio: u32, blocks: bool) -> Picked {
        let (mut ids, mut cand) = (Vec::new(), Vec::new());
        for j in 0..s.rows {
            let pos = s.start + j;
            let visible = i32::try_from((pos + 1) / ratio).unwrap();
            let keys = prefix(&s.keys, visible, "keys").unwrap();
            let (q, w) = (row3(&s.q, j as i32).unwrap(), row3(&s.w, j as i32).unwrap());
            let (i, c) = picked(&full_select(st, &q, &keys, &w, pos, ratio, blocks).unwrap());
            ids.extend(i);
            cand.extend(c.into_iter().flatten());
        }
        (ids, blocks.then_some(cand))
    }

    /// Mode C's selection ([`select_rows`]) of streams past one scores chunk (539,288 keys, R = 5), between the old
    /// multi-row limit and one chunk (300,000 keys, R = 5) and short (3,000 keys, R = 1), alone and together, with
    /// the ragged scores pinned on, by the rule and off, at layer 20 (ratio 1, candidate blocks) and a ratio-2 layer:
    /// each stream's ids and candidate rows equal decode's chunked selection on its R rows and on each row alone;
    /// within one chunk they also equal the single-chunk sequence (scores, select, tile top-k of the blocks).
    #[test]
    fn select_rows_past_one_chunk_matches_decode() {
        let _g = gpu_lock();
        let m = model();
        let mut guard = kernels(&m).unwrap();
        let st = &m.index;
        let mut rng = Rng(41);
        for (l, selection, ratio) in [
            (20, Selection::FullWithBlocks, 1u32),
            (2, Selection::Full, 2),
        ] {
            assert_eq!(layer_spec(&m.cfg, l).unwrap().selection, Some(selection));
            assert_eq!(m.cfg.compress_ratio(l), ratio as usize);
            let blocks = selection == Selection::FullWithBlocks;
            let streams = [
                Stream::new(&mut rng, st, CHUNK_KEYS + 15_000, 5, ratio),
                Stream::new(&mut rng, st, 300_000, 5, ratio),
                Stream::new(&mut rng, st, 3_000, 1, ratio),
            ];
            let want: Vec<Picked> = streams
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let width = s.keys.shape()[1];
                    let what = format!("layer {l} stream {i}");
                    let all = picked(
                        &full_select(st, &s.q, &s.keys, &s.w, s.start, ratio, blocks).unwrap(),
                    );
                    assert_eq!(all.0.len(), s.rows as usize * 512, "{what}");
                    assert!(all.0.iter().all(|&id| id >= 0), "{what}: invalid ids");
                    assert_eq!(
                        all.1.as_ref().map(Vec::len),
                        blocks.then_some(
                            s.rows as usize * 8 * 2048.min((width as usize).div_ceil(8))
                        ),
                        "{what}"
                    );
                    assert!(
                        decode_rows(st, s, ratio, blocks) == all,
                        "{what}: R rows at once differ from each row alone"
                    );
                    if width <= CHUNK_KEYS {
                        let k = &st.kernels;
                        let start = i32::try_from(s.start).unwrap();
                        let scores = k
                            .scores
                            .call(&s.q, &s.keys, &s.w, start, ratio as i32, None, 0)
                            .unwrap();
                        let ids = k.select.call(&scores, 512, None).unwrap();
                        let cand = blocks
                            .then(|| candidate_blocks(st, &scores, width, s.start, ratio).unwrap());
                        assert!(
                            picked(&(ids, cand)) == all,
                            "{what}: not the single-chunk selection"
                        );
                    }
                    all
                })
                .collect();
            for pin in [Pin::On, Pin::Rule, Pin::Off] {
                guard.2.pin_index = pin;
                for set in [&[0usize][..], &[0, 1, 2], &[1, 2]] {
                    let reqs: Vec<SelectReq> = set.iter().map(|&i| streams[i].req()).collect();
                    let join = |a: fn(&Stream) -> &Array| {
                        let rows: Vec<&Array> = set.iter().map(|&i| a(&streams[i])).collect();
                        ops::concatenate(&rows, 1).unwrap()
                    };
                    let queries = Queries {
                        q: &join(|s| &s.q),
                        weights: &join(|s| &s.w),
                    };
                    let got =
                        select_rows(&m, &guard.2, l, selection, ratio, queries, &reqs).unwrap();
                    assert_eq!(got.streams.len(), set.len());
                    let joined: Vec<i32> = set.iter().flat_map(|&i| want[i].0.clone()).collect();
                    let ids = got.ids.expect("every stream selects as many keys");
                    assert!(
                        ids.to_vec::<i32>().unwrap() == joined,
                        "{set:?}: joined ids"
                    );
                    for (&i, sel) in set.iter().zip(&got.streams) {
                        assert!(
                            picked(sel) == want[i],
                            "layer {l} {pin:?} streams {set:?}: stream {i} differs from decode's selection"
                        );
                    }
                }
            }
            guard.2.pin_index = Pin::Rule;
        }
    }

    /// [`known_selection`] against the scored selection (`full_select`, `candidate_select`) of one row of random
    /// queries, weights and keys, at widths around the block and `index_topk` (512): at layer 20 (the candidate source,
    /// ratio 1) the ids and the candidates, at layer 2 (ratio 2) the ids at both parities, at layer 24 (a candidate
    /// layer) the ids on layer 20's candidates; known (bit for bit the scored ids, shapes included) exactly where every
    /// key is selected, None past 512 keys; with a row of all-equal scores (a zero query) as well.
    #[test]
    fn known_selection_is_the_scored_one() {
        let _g = gpu_lock();
        let m = model();
        let st = &m.index;
        let cfg = &st.cfg;
        let mut rng = Rng(77);
        let bits = |a: &Array| (a.shape(), a.to_vec::<i32>().unwrap());
        for (l, selection) in [(20, Selection::FullWithBlocks), (2, Selection::Full)] {
            assert_eq!(layer_spec(&m.cfg, l).unwrap().selection, Some(selection));
            let ratio = m.cfg.compress_ratio(l) as u32;
            let blocks = selection == Selection::FullWithBlocks;
            for n in [1, 7, 8, 9, 300, 511, 512, 513, 700] {
                for (odd, zero) in [(0u32, false), (1, false), (0, true)] {
                    if odd == 1 && ratio == 1 {
                        continue;
                    }
                    let mut s = Stream::new(&mut rng, st, n, 1, ratio);
                    if zero {
                        s.q = ops::zeros(&s.q.shape(), s.q.dtype()).unwrap();
                    }
                    let pos = s.start + odd;
                    let what = format!("layer {l} n {n} pos {pos} zero {zero}");
                    let (ids, cand) =
                        full_select(st, &s.q, &s.keys, &s.w, pos, ratio, blocks).unwrap();
                    let known = known_selection(cfg, selection, n, pos, ratio, None).unwrap();
                    let Some((kids, kcand)) = known else {
                        assert!(n > cfg.topk, "{what}: not known");
                        continue;
                    };
                    assert!(n <= cfg.topk, "{what}: known past topk");
                    assert_eq!(bits(&kids), bits(&ids), "{what}: ids");
                    assert_eq!(
                        kcand.as_ref().map(bits),
                        cand.as_ref().map(bits),
                        "{what}: candidates"
                    );
                    if blocks {
                        // layer 24 on these candidates, against keys of its own
                        let c = cand.as_ref().unwrap();
                        let t = Stream::new(&mut rng, st, n, 1, 1);
                        let scored = candidate_select(st, &t.q, &t.keys, &t.w, pos, 1, c).unwrap();
                        let known = known_selection(cfg, Selection::Candidates, n, pos, 1, Some(c))
                            .unwrap();
                        let (kids, _) =
                            known.unwrap_or_else(|| panic!("{what}: layer 24 not known"));
                        assert_eq!(bits(&kids), bits(&scored), "{what}: layer 24 ids");
                    }
                }
            }
        }
    }
}
