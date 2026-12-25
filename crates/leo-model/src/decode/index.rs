//! Decode compressor and indexer stage: omlx `decode_fused.compress_index` (DF 220-243) for one token, with
//! the reference runtime's compressor/indexer folds (its wide index and NAX decode variants off).
//!
//! [`compress_index`] is the stage over the model's `Model` / `State` / `LayerCache`, with the compressed RoPE rows. It
//! runs [`layer`], which works on explicit weights, the token's x / qr and RoPE rows, and the layer's cache slots
//! 2-5 (appends are `Grown::append`, growth.py). The pieces below it return the packed rows and pending rows.

use anyhow::{Context, Result, bail, ensure};
use leo_mlx::ops::{self, Quantized};
use leo_mlx::{Array, Dtype};

use super::State;
use super::rope::{Rope, RopeParams};
use crate::cache::LayerCache;
use crate::config::{Config, QuantMode};
use crate::kernels::engram::Fp8Act;
use crate::kernels::index::{IndexKernels, PackMode, TileSelect, Winners};
use crate::{Model, load};

/// Bytes of one packed compressed-KV row (slot 2): fp4 values of `head_dim` 512 plus e4m3 scales of group 16.
pub(crate) const KV_ROW_BYTES: i32 = 512 / 2 + 512 / 16;

/// Per-step state shared between layers (DF's `shared`). The driver resets it (`Default`) at the start of every
/// decode step.
#[derive(Default)]
pub(crate) struct IndexStep {
    /// [1, n, 288] u8: slot 2 of the last kv-source layer.
    kv: Option<Array>,
    /// [1, n, 68] u8: slot 3 of the last kv-source layer.
    index_k: Option<Array>,
    /// [1, 1, C] i32, C = min(index_topk, n): the last index-source layer's selection.
    idx: Option<Array>,
    /// [1, 1, blocks * block] i32 key ids, -1 for invalid: the candidate source layer's blocks, expanded.
    candidates: Option<Array>,
}

/// The model constants of the stage (from `Config`).
pub(crate) struct IndexConfig {
    pub norm_eps: f32,
    /// `index_topk`.
    pub topk: i32,
    /// `index_n_heads`.
    pub heads: i32,
    /// `index_head_dim`.
    pub head_dim: i32,
    /// `candidate_topk_blocks`.
    pub candidate_blocks: i32,
    /// `candidate_block_size`.
    pub block: i32,
}

/// How an index-source layer selects (`indexer_decode`: `0 <= candidate_source_layer < layer` scans candidates).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Selection {
    /// All visible keys.
    Full,
    /// All visible keys, and the candidate blocks of the later layers (the candidate source layer).
    FullWithBlocks,
    /// The candidate source layer's blocks.
    Candidates,
}

impl Selection {
    pub(crate) fn of(layer: usize, candidate_source_layer: Option<usize>) -> Self {
        match candidate_source_layer {
            Some(c) if c < layer => Selection::Candidates,
            Some(c) if c == layer => Selection::FullWithBlocks,
            _ => Selection::Full,
        }
    }
}

/// What a layer is (`Config::{ratio, kv_source, index_source}`).
pub(crate) struct LayerSpec {
    pub ratio: u32,
    pub kv_source: bool,
    /// Some for index sources.
    pub selection: Option<Selection>,
}

/// One layer's compressor weights (`attn.compressor.*`), by ratio: ratio 1 runs the bf16 `wkv`; ratio > 1 runs the
/// f32 copies of `wkv`/`wgate` made once at load (the compressor/indexer folds: the cast is exact, so the GEMVs read
/// the same values as stock's per-call cast). All in the checkpoint's [out, in] layout.
pub(crate) enum CompressorWeights<'a> {
    Plain {
        /// bf16 [head_dim, dim].
        wkv: &'a Array,
        /// `compressor.norm.weight` [head_dim].
        norm: &'a Array,
    },
    Gated {
        /// f32 [head_dim, dim].
        wkv32: &'a Array,
        /// f32 [head_dim, dim].
        wgate32: &'a Array,
        norm: &'a Array,
    },
}

/// A kv-source layer's index-key weights: `indexer.wk.weight` bf16 [index_head_dim, head_dim] and
/// `indexer.k_norm.weight`.
pub(crate) struct KeyWeights<'a> {
    pub wk: &'a Array,
    pub k_norm: &'a Array,
}

/// One index-source layer's indexer weights (`attn.indexer.*`).
pub(crate) struct IndexerWeights<'a> {
    /// `wq_b`: mxfp8, group 32, no biases, fp8-quantized input.
    pub wq_b: Quantized<'a>,
    /// bf16 [index_heads, dim].
    pub weights_proj: &'a Array,
    /// Some on kv sources.
    pub keys: Option<KeyWeights<'a>>,
}

pub(crate) struct LayerWeights<'a> {
    /// Some on kv sources.
    pub compressor: Option<CompressorWeights<'a>>,
    /// Some on index sources.
    pub indexer: Option<IndexerWeights<'a>>,
}

/// The stage's kernels, constants and compressed RoPE, built once per rank (`Model::index`).
pub(crate) struct IndexStage {
    pub kernels: IndexKernels,
    /// the `v41_fp8_activation`, the input quantization of `wq_b`.
    pub fp8: Fp8Act,
    pub cfg: IndexConfig,
    /// The compressed-layer RoPE (`compress_rope_theta` with YaRN).
    pub rope: Rope,
}

impl IndexStage {
    pub(crate) fn new(cfg: &Config) -> Result<Self> {
        let t = &cfg.text_config;
        let i32_of = |v: usize, what: &str| i32::try_from(v).with_context(|| format!("{what} {v}"));
        Ok(Self {
            kernels: IndexKernels::new()?,
            fp8: Fp8Act::new()?,
            cfg: IndexConfig {
                norm_eps: cfg.norm_eps(),
                topk: i32_of(t.index_topk, "index_topk")?,
                heads: i32_of(t.index_n_heads, "index_n_heads")?,
                head_dim: i32_of(cfg.index_head_dim(), "index_head_dim")?,
                candidate_blocks: i32_of(t.candidate_topk_blocks, "candidate_topk_blocks")?,
                block: i32_of(t.candidate_block_size, "candidate_block_size")?,
            },
            rope: Rope::new(RopeParams {
                dim: cfg.rope_head_dim(),
                base: t.compress_rope_theta,
                original_seq_len: t.rope_scaling.original_max_position_embeddings,
                factor: t.rope_scaling.factor as f32,
                beta_fast: t.rope_scaling.beta_fast,
                beta_slow: t.rope_scaling.beta_slow,
            }),
        })
    }

    /// The compressed RoPE row at `pos`: (cos, sin), each f32 [1, rope_head_dim / 2].
    fn rope_row(&self, pos: u32) -> Result<(Array, Array)> {
        let (cos, sin) = self.rope.cos_sin(pos as usize);
        let shape = [1, -1];
        Ok((ops::reshape(&cos, &shape)?, ops::reshape(&sin, &shape)?))
    }
}

/// Compressed-RoPE rows (cos, sin), each [1, rope_head_dim / 2] f32.
pub(crate) struct RopeRow<'a> {
    pub cos: &'a Array,
    pub sin: &'a Array,
}

/// One token of one layer: position, inputs and RoPE rows.
pub(crate) struct Token<'a> {
    pub pos: u32,
    /// [dim] bf16: attn_in's normed x.
    pub x: &'a Array,
    /// [q_lora_rank] bf16: attn_mid's qr.
    pub qr: &'a Array,
    /// At `pos` (the index query).
    pub query: RopeRow<'a>,
    /// At `pos / ratio * ratio` of this layer's ratio (the emitted row and index key).
    pub row: RopeRow<'a>,
}

/// `x @ w.T` as `nn.Linear` computes it: through a transposed view of `w`, which picks the same GEMV (and so the
/// same accumulation order) as stock.
pub(crate) fn linear(x: &Array, w: &Array) -> Result<Array> {
    ops::matmul(x, &ops::transpose(w, &[1, 0])?)
}

pub(crate) fn scalar_f32(v: f32) -> Array {
    Array::from_slice(&[v], &[])
}

pub(crate) fn scalar_i32(v: i32) -> Array {
    Array::from_slice(&[v], &[])
}

/// `a[:, :n]` of a [1, rows, w] array.
pub(crate) fn prefix(a: &Array, n: i32, what: &str) -> Result<Array> {
    let s = a.shape();
    ensure!(
        s.len() == 3 && s[1] >= n,
        "{what} {s:?} has fewer than {n} rows"
    );
    ops::slice(a, &[0, 0, 0], &[1, n, s[2]], &[1, 1, 1])
}

/// omlx `norm` (language.py 56-61): `(f * rsqrt(mean(f * f, -1) + eps) * weight).astype(x.dtype)`, f = x as f32.
/// Stock runs it under `mx.compile`; the uncompiled ops give the same bits (checked against the compiled stock
/// function on 4096 random rows).
pub(crate) fn norm(x: &Array, weight: &Array, eps: f32) -> Result<Array> {
    let f = ops::astype(x, Dtype::F32)?;
    let ms = ops::mean(&ops::multiply(&f, &f)?, &[-1], true)?;
    let r = ops::rsqrt(&ops::add(&ms, &scalar_f32(eps))?)?;
    ops::astype(&ops::multiply(&ops::multiply(&f, &r)?, weight)?, x.dtype())
}

/// What the compressor made of one token.
pub(crate) struct Compressed {
    /// The normed latent [1, 1, head_dim] bf16 when this token completes a group of `ratio` rows.
    pub latent: Option<Array>,
    /// The new slots 4 and 5 (f32 [1, rem, head_dim]) at ratio > 1; at ratio 1 they stay as they are.
    pub pending: Option<(Array, Array)>,
}

/// `Compressor.__call__` for one token at position `pos` (the reference runtime's `compressor_decode` =
/// language.py 228-249). `x3`: [1, 1, dim] bf16; `pending`: slots 4 and 5, of which the first `pos % ratio` rows are
/// read.
pub(crate) fn compressor(
    w: &CompressorWeights,
    ratio: u32,
    pos: u32,
    x3: &Array,
    eps: f32,
    pending: (&Array, &Array),
) -> Result<Compressed> {
    let (wkv32, wgate32, nw) = match *w {
        CompressorWeights::Plain { wkv, norm: nw } => {
            ensure!(ratio == 1, "bf16 compressor weights at ratio {ratio}");
            return Ok(Compressed {
                latent: Some(norm(&linear(x3, wkv)?, nw, eps)?),
                pending: None,
            });
        }
        CompressorWeights::Gated {
            wkv32,
            wgate32,
            norm,
        } => (wkv32, wgate32, norm),
    };
    ensure!(ratio > 1, "gated compressor weights at ratio {ratio}");
    let x32 = ops::astype(x3, Dtype::F32)?;
    let mut kv = linear(&x32, wkv32)?;
    let mut gate = linear(&x32, wgate32)?;
    let head = kv.shape()[2];
    let rem = (pos % ratio) as i32;
    if rem > 0 {
        kv = ops::concatenate(&[&prefix(pending.0, rem, "pending kv")?, &kv], 1)?;
        gate = ops::concatenate(&[&prefix(pending.1, rem, "pending gate")?, &gate], 1)?;
    }
    let rows = kv.shape()[1];
    let r = ratio as i32;
    let cutoff = rows / r * r;
    let tail = |a: &Array| ops::slice(a, &[0, cutoff, 0], &[1, rows, head], &[1, 1, 1]);
    let pending = Some((tail(&kv)?, tail(&gate)?));
    if cutoff == 0 {
        return Ok(Compressed {
            latent: None,
            pending,
        });
    }
    let groups = |a: &Array| ops::reshape(&prefix(a, cutoff, "group")?, &[1, cutoff / r, r, head]);
    // mx.softmax over a non-last axis is MLX's composite softmax (max, subtract, exp, sum, divide), as stock ran.
    let weights = ops::softmax(&groups(&gate)?, &[2], false)?;
    let pooled = ops::sum(&ops::multiply(&groups(&kv)?, &weights)?, &[2], false)?;
    Ok(Compressed {
        latent: Some(norm(&ops::astype(&pooled, x3.dtype())?, nw, eps)?),
        pending,
    })
}

/// DF 238-239: the latent's packed slot-2 row [1, 1, 288] u8, RoPE'd at its position.
pub(crate) fn kv_row(k: &IndexKernels, latent: &Array, row: &RopeRow) -> Result<Array> {
    k.pack
        .call(&k.rope.call(latent, row.cos, row.sin)?, PackMode::Kv)
}

/// `indexer_decode`'s key: `pack(rope(k_norm(wk(latent))), bits=4)` [1, 1, 68] u8.
pub(crate) fn index_key(
    k: &IndexKernels,
    w: &KeyWeights,
    latent: &Array,
    row: &RopeRow,
    eps: f32,
) -> Result<Array> {
    let key = norm(&linear(latent, w.wk)?, w.k_norm, eps)?;
    k.pack
        .call(&k.rope.call(&key, row.cos, row.sin)?, PackMode::IndexKey)
}

/// The index query [1, 1, heads, head_dim] bf16: `quantize_fp4(rope(wq_b(qr)))`, where `wq_b` is
/// `QuantizedProjection`'s path for one row (fp8 act-quant, then `mx.quantized_matmul`).
pub(crate) fn index_query(
    st: &IndexStage,
    wq_b: &Quantized,
    qr: &Array,
    query: &RopeRow,
) -> Result<Array> {
    let qr3 = ops::reshape(qr, &[1, 1, -1])?;
    let q = ops::quantized_matmul(&st.fp8.call(&qr3)?, wq_b, true)?;
    let q = ops::reshape(&q, &[1, 1, st.cfg.heads, st.cfg.head_dim])?;
    st.kernels
        .fp4_act
        .call(&st.kernels.rope.call(&q, query.cos, query.sin)?)
}

/// The head weights [1, 1, heads] f32: `(weights_proj(x) * f32(head_dim^-0.5 * heads^-0.5)) -> bf16 -> f32`.
pub(crate) fn index_weights(cfg: &IndexConfig, weights_proj: &Array, x3: &Array) -> Result<Array> {
    let scale = (f64::from(cfg.head_dim).powf(-0.5) * f64::from(cfg.heads).powf(-0.5)) as f32;
    let y = ops::multiply(&linear(x3, weights_proj)?, &scalar_f32(scale))?;
    ops::astype(&ops::astype(&y, Dtype::BF16)?, Dtype::F32)
}

/// `sort(where(values > -inf, ids, -1))`.
pub(crate) fn valid_sorted(values: &Array, ids: &Array) -> Result<Array> {
    let valid = ops::greater(values, &scalar_f32(f32::NEG_INFINITY))?;
    ops::sort(&ops::where_(&valid, ids, &scalar_i32(-1))?, -1)
}

/// `_candidates` (`language.candidate_rows`): block ids [1, L, n] to key ids [1, L, n * block], -1 where the block is
/// -1.
pub(crate) fn expand_candidates(blocks: &Array, block: i32) -> Result<Array> {
    let s = blocks.shape();
    let (rows, n) = (s[1], s[2]);
    let b = ops::expand_dims(blocks, &[-1])?;
    let ids = ops::add(
        &ops::multiply(&b, &scalar_i32(block))?,
        &ops::arange(0.0, f64::from(block), 1.0, Dtype::I32)?,
    )?;
    let ids = ops::where_(
        &ops::greater_equal(&b, &scalar_i32(0))?,
        &ids,
        &scalar_i32(-1),
    )?;
    ops::reshape(&ids, &[1, rows, n * block])
}

/// The ids i32 [1, 1, lead + n]: `lead` -1s, then `0 .. n`.
fn ids_after(lead: i32, n: i32) -> Result<Array> {
    let v: Vec<i32> = std::iter::repeat_n(-1, usize::try_from(lead)?)
        .chain(0..n)
        .collect();
    Ok(Array::from_slice(&v, &[1, 1, lead + n]))
}

/// One query row's selection at `pos` when it takes every visible key, known without its scores (None: the row needs
/// them); with the candidate source layer's candidates. The selection is `sort(where(score > -inf, id, -1))` of the top
/// `min(topk, width)` scores ([`IndexSelect`](crate::kernels::index::IndexSelect)), so a row of at most `topk` keys,
/// all of them visible and finite, selects `0 .. width` in order whatever the scores:
/// - a full-scan layer: a row of 1 ..= `topk` keys (`width`, all visible at `pos`) gets `0 .. width`;
/// - the candidate source layer: also every one of its `ceil(width / block)` blocks (at most `candidate_blocks`),
///   expanded: candidates `0 .. blocks · block`;
/// - a candidate layer: a row whose `candidates` hold at most `topk` ids in fewer than `candidate_blocks` blocks (so
///   its source row took every block, uncapped: they are `0 .. n`) keeps its n candidates, the f of them below its
///   visible keys in order after n - f -1s (the scores
///   give the others -inf).
///
/// These are the ids [`full_select`] and [`candidate_select`] give on finite scores (the queries, weights and keys of
/// a finite hidden state), bit for bit
/// (`dspark::verify::index::tests::known_selection_is_the_scored_one`), with neither run: on a context
/// of fewer than `topk` compressed rows every index layer's selection is known.
pub(crate) fn known_selection(
    cfg: &IndexConfig,
    selection: Selection,
    width: i32,
    pos: u32,
    ratio: u32,
    candidates: Option<&Array>,
) -> Result<Option<(Array, Option<Array>)>> {
    let visible = i32::try_from((pos + 1) / ratio)?;
    if width < 1 || width != visible || width > cfg.topk {
        return Ok(None);
    }
    Ok(match selection {
        Selection::Full => Some((ids_after(0, width)?, None)),
        Selection::FullWithBlocks => {
            let blocks = (width + cfg.block - 1) / cfg.block;
            if blocks > cfg.candidate_blocks {
                return Ok(None);
            }
            Some((
                ids_after(0, width)?,
                Some(ids_after(0, blocks * cfg.block)?),
            ))
        }
        Selection::Candidates => {
            let Some(cand) = candidates else {
                return Ok(None);
            };
            let n = cand.shape()[2];
            if n > cfg.topk || n % cfg.block != 0 || n / cfg.block >= cfg.candidate_blocks {
                return Ok(None);
            }
            let f = n.min(width);
            Some((ids_after(n - f, f)?, None))
        }
    })
}

/// Keys per scores chunk (`packed_index_topk`'s `chunk_size` for one query row; used for any number of rows here,
/// since the ids are the exact top-k whatever the chunk size).
pub(crate) const CHUNK_KEYS: i32 = 524_288;

/// `packed_index_topk` for the R rows of q [1, R, heads, head_dim] at positions pos .. pos + R (decode: one row): each
/// row's top `min(topk, n)` of all n keys (n is the last row's visible count here; keys past a row's own visible end
/// score -inf), and with `blocks` the expanded candidates of the top `min(candidate_blocks, ceil(n / block))` blocks.
/// Up to one scores chunk (524288 keys) the ids come from `index_select`; past it, as the blocks, from the tile
/// top-k of each chunk merged into a running top-k. Returns ids [1, R, C] and candidates [1, R, blocks * block].
pub(crate) fn full_select(
    st: &IndexStage,
    q: &Array,
    keys: &Array,
    weights: &Array,
    pos: u32,
    ratio: u32,
    blocks: bool,
) -> Result<(Array, Option<Array>)> {
    let call = SelectCall {
        q,
        keys,
        weights,
        pos: pos as i32,
        ratio: ratio as i32,
    };
    select_chunked(&st.kernels, &st.cfg, &call, blocks, CHUNK_KEYS)
}

/// One full selection's inputs: q [1, R, heads, head_dim], keys [1, n, 68], weights [1, R, heads], `pos` the first
/// row's position.
struct SelectCall<'a> {
    q: &'a Array,
    keys: &'a Array,
    weights: &'a Array,
    pos: i32,
    ratio: i32,
}

/// [`full_select`] with scores chunks of `chunk_keys` keys (tests use small ones), for the R rows of `c.q`.
fn select_chunked(
    k: &IndexKernels,
    cfg: &IndexConfig,
    c: &SelectCall,
    blocks: bool,
    chunk_keys: i32,
) -> Result<(Array, Option<Array>)> {
    let width = c.keys.shape()[1];
    let visible = width.min((c.pos + c.q.shape()[1]) / c.ratio);
    ensure!(
        visible == width,
        "index keys {width} past the visible {visible} at pos {}",
        c.pos
    );
    let count = cfg.topk.min(width);
    let block_count = if blocks {
        cfg.candidate_blocks
            .min((width + cfg.block - 1) / cfg.block)
    } else {
        0
    };
    let chunk = if blocks {
        cfg.block.max(chunk_keys / cfg.block * cfg.block)
    } else {
        chunk_keys
    };
    let block_sel = |first: i32| TileSelect {
        count: block_count,
        block: cfg.block,
        offset: first / cfg.block,
        latest: Some((c.pos, c.ratio)),
    };
    let finish = |b: Option<Winners>| -> Result<Option<Array>> {
        b.map(|(v, ids)| expand_candidates(&valid_sorted(&v, &ids)?, cfg.block))
            .transpose()
    };
    if visible <= chunk {
        let scores = k
            .scores
            .call(c.q, c.keys, c.weights, c.pos, c.ratio, None, 0)?;
        let ids = k.select.call(&scores, count, None)?;
        let b = blocks
            .then(|| k.tile_topk.call(&scores, &block_sel(0)))
            .transpose()?;
        return Ok((ids, finish(b)?));
    }
    // Running winners of the chunks so far.
    let (mut running, mut running_blocks) = (None::<Winners>, None::<Winners>);
    for first in (0..visible).step_by(usize::try_from(chunk)?) {
        let stop = visible.min(first + chunk);
        let rows = c.keys.shape()[2];
        let keys = ops::slice(c.keys, &[0, first, 0], &[1, stop, rows], &[1, 1, 1])?;
        let scores = k
            .scores
            .call(c.q, &keys, c.weights, c.pos, c.ratio, None, first)?;
        let sel = TileSelect {
            count,
            block: 1,
            offset: first,
            latest: None,
        };
        let ids = k.tile_topk.call(&scores, &sel)?;
        running = Some(merge_into(k, running, ids, count)?);
        if blocks {
            let b = k.tile_topk.call(&scores, &block_sel(first))?;
            running_blocks = Some(merge_into(k, running_blocks, b, block_count)?);
        }
    }
    let (v, ids) = running.context("no scores chunk")?;
    Ok((valid_sorted(&v, &ids)?, finish(running_blocks)?))
}

/// `packed_index_topk`'s running top-`count` after one more chunk's winners: the first chunk's as they are when they
/// are `count` wide (always, at the full chunk size), else merged into stock's initial (-inf, i32::MAX) run.
fn merge_into(
    k: &IndexKernels,
    running: Option<Winners>,
    new: Winners,
    count: i32,
) -> Result<Winners> {
    let running = match running {
        Some(r) => r,
        None if new.0.shape()[2] == count => return Ok(new),
        None => {
            let n = usize::try_from(new.0.shape()[1] * count)?;
            let shape = [1, new.0.shape()[1], count];
            (
                Array::from_slice(&vec![f32::NEG_INFINITY; n], &shape),
                Array::from_slice(&vec![i32::MAX; n], &shape),
            )
        }
    };
    k.tile_topk.merge(&running, &new, count)
}

/// A candidate layer's selection: the top `min(topk, width)` of the candidate keys [1, 1, width].
pub(crate) fn candidate_select(
    st: &IndexStage,
    q: &Array,
    keys: &Array,
    weights: &Array,
    pos: u32,
    ratio: u32,
    candidates: &Array,
) -> Result<Array> {
    let k = &st.kernels;
    let scores = k.scores.call(
        q,
        keys,
        weights,
        pos as i32,
        ratio as i32,
        Some(candidates),
        0,
    )?;
    let count = st.cfg.topk.min(scores.shape()[2]);
    k.select.call(&scores, count, Some(candidates))
}

/// DF 224: what a ratio-0 layer returns, ([1, 0, 288] u8, [1, 1, 0] i32).
pub(crate) fn empty_outputs() -> Result<(Array, Array)> {
    Ok((
        ops::zeros(&[1, 0, KV_ROW_BYTES], Dtype::U8)?,
        ops::zeros(&[1, 1, 0], Dtype::I32)?,
    ))
}

/// `indexer_decode` for one layer: its keys (kv sources), query, weights and selection; returns the selected ids.
fn indexer(
    st: &IndexStage,
    spec: &LayerSpec,
    w: &IndexerWeights,
    tok: &Token,
    latent: Option<&Array>,
    cache: &mut LayerCache,
    step: &mut IndexStep,
) -> Result<Array> {
    let ratio = spec.ratio;
    let Some(selection) = spec.selection else {
        bail!("indexer on a layer that is no index source");
    };
    if let Some(kw) = &w.keys {
        let start = (tok.pos / ratio) as i32;
        let keys = match latent {
            Some(latent) => {
                let key = index_key(&st.kernels, kw, latent, &tok.row, st.cfg.norm_eps)?;
                cache.index_k.append(&key, start)?
            }
            // Stock also sets slot 3 to this prefix, which holds the same rows.
            None => prefix(cache.index_k.view(), start, "index keys")?,
        };
        step.index_k = Some(keys);
    }
    let Some(keys) = step.index_k.clone() else {
        bail!("index-source layer without index keys from a kv-source layer");
    };
    let q = index_query(st, &w.wq_b, tok.qr, &tok.query)?;
    let x3 = ops::reshape(tok.x, &[1, 1, -1])?;
    let weights = index_weights(&st.cfg, w.weights_proj, &x3)?;
    match selection {
        Selection::Full | Selection::FullWithBlocks => {
            let blocks = selection == Selection::FullWithBlocks;
            let (ids, cand) = full_select(st, &q, &keys, &weights, tok.pos, ratio, blocks)?;
            if blocks {
                step.candidates = cand;
            }
            Ok(ids)
        }
        Selection::Candidates => {
            let Some(cand) = &step.candidates else {
                bail!("candidate layer before the candidate source layer");
            };
            candidate_select(st, &q, &keys, &weights, tok.pos, ratio, cand)
        }
    }
}

/// DF `compress_index` for one layer at `tok.pos`: the compressor (kv sources), the indexer (index sources), the
/// emitted row's append to slot 2, and the reuse of the step's rows and selection by the other layers. Returns
/// (compressed rows [1, n, 288] u8, selected ids [1, 1, C] i32).
pub(crate) fn layer(
    st: &IndexStage,
    spec: &LayerSpec,
    w: &LayerWeights,
    tok: &Token,
    cache: &mut LayerCache,
    step: &mut IndexStep,
) -> Result<(Array, Array)> {
    let ratio = spec.ratio;
    if ratio == 0 {
        return empty_outputs();
    }
    let mut latent = None;
    if spec.kv_source {
        let Some(cw) = &w.compressor else {
            bail!("kv-source layer without compressor weights");
        };
        let x3 = ops::reshape(tok.x, &[1, 1, -1])?;
        let pending = (&cache.pend_kv, &cache.pend_gate);
        let c = compressor(cw, ratio, tok.pos, &x3, st.cfg.norm_eps, pending)?;
        if let Some((kv, gate)) = c.pending {
            (cache.pend_kv, cache.pend_gate) = (kv, gate);
        }
        latent = c.latent;
        step.kv = Some(prefix(cache.kv.view(), (tok.pos / ratio) as i32, "slot 2")?);
    }
    if spec.selection.is_some() {
        let Some(iw) = &w.indexer else {
            bail!("index-source layer without indexer weights");
        };
        let ids = indexer(st, spec, iw, tok, latent.as_ref(), cache, step)?;
        step.idx = Some(ids);
    }
    if let Some(latent) = &latent {
        let row = kv_row(&st.kernels, latent, &tok.row)?;
        step.kv = Some(cache.kv.append(&row, (tok.pos / ratio) as i32)?);
    }
    match (&step.kv, &step.idx) {
        (Some(kv), Some(idx)) => Ok((kv.clone(), idx.clone())),
        _ => bail!("layer before the step's first kv-source and index-source layers"),
    }
}

/// A layer's stage weights from the loaded `attn.{compressor, indexer}`.
fn layer_weights(w: &load::AttnWeights) -> Result<LayerWeights<'_>> {
    let compressor = match &w.compressor {
        None => None,
        Some(c) if c.ratio > 1 => Some(CompressorWeights::Gated {
            wkv32: c
                .wkv32
                .as_ref()
                .context("ratio > 1 compressor without wkv32")?,
            wgate32: c
                .wgate32
                .as_ref()
                .context("ratio > 1 compressor without wgate32")?,
            norm: &c.norm,
        }),
        Some(c) => Some(CompressorWeights::Plain {
            wkv: &c.wkv,
            norm: &c.norm,
        }),
    };
    let indexer = match &w.indexer {
        None => None,
        Some(i) => Some(IndexerWeights {
            wq_b: Quantized {
                w: &i.wq_b.weight,
                scales: &i.wq_b.scales,
                biases: None,
                group_size: i32::try_from(i.wq_b.spec.group_size)?,
                bits: i32::try_from(i.wq_b.spec.bits)?,
                mode: match i.wq_b.spec.mode {
                    QuantMode::Mxfp8 => "mxfp8",
                    QuantMode::Mxfp4 => "mxfp4",
                },
            },
            weights_proj: &i.weights_proj,
            keys: match (&i.wk, &i.k_norm) {
                (Some(wk), Some(k_norm)) => Some(KeyWeights { wk, k_norm }),
                (None, None) => None,
                _ => bail!("indexer with only one of wk and k_norm"),
            },
        }),
    };
    Ok(LayerWeights {
        compressor,
        indexer,
    })
}

/// The compressed part of `Attention.__call__` for layer `l` at `st.pos` (DF `compress_index`, decode_fused.py
/// 220-243, with the compressor/indexer folds). `x`: bf16 [dim], attn_in's normed x; `qr`: bf16 [q_lora_rank],
/// attn_mid's qr. Reads and updates `st.index` (reset every step) and the layer's cache slots 2-5. Returns (compressed
/// rows u8 [1, n, 288], selected compressed indices i32 [1, 1, C]); ratio-0 layers ([1, 0, 288], [1, 1, 0]).
pub(crate) fn compress_index(
    m: &Model,
    l: usize,
    st: &mut State,
    x: &Array,
    qr: &Array,
    cache: &mut LayerCache,
) -> Result<(Array, Array)> {
    let cfg = &m.cfg;
    let ratio = u32::try_from(cfg.compress_ratio(l))?;
    if ratio == 0 {
        return empty_outputs();
    }
    let spec = LayerSpec {
        ratio,
        kv_source: cfg.kv_source_layers().contains(&l),
        selection: cfg
            .index_source_layers()
            .contains(&l)
            .then(|| Selection::of(l, cfg.candidate_source_layer())),
    };
    let stage = &m.index;
    let (qcos, qsin) = stage.rope_row(st.pos)?;
    let r = ratio.max(1);
    let (rcos, rsin) = stage.rope_row(st.pos / r * r)?;
    let tok = Token {
        pos: st.pos,
        x,
        qr,
        query: RopeRow {
            cos: &qcos,
            sin: &qsin,
        },
        row: RopeRow {
            cos: &rcos,
            sin: &rsin,
        },
    };
    let w = layer_weights(&m.layers[l].attn)?;
    layer(stage, &spec, &w, &tok, cache, &mut st.index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{bundle, json};
    use crate::kernels::ffn::tests::bf16;
    use leo_mlx::test::gpu_lock;

    const DIM: usize = 32;
    const HEAD: usize = 16;

    fn f32s(a: &Array) -> Vec<f32> {
        ops::astype(a, Dtype::F32).unwrap().to_vec::<f32>().unwrap()
    }

    fn bits(a: &Array) -> (Vec<i32>, Dtype, Vec<u8>) {
        let a = ops::contiguous(a).unwrap();
        let u = ops::view(&ops::flatten(&a, 0, -1).unwrap(), Dtype::U8).unwrap();
        (a.shape(), a.dtype(), u.to_vec::<u8>().unwrap())
    }

    /// Deterministic pseudo-random values in [-1, 1).
    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// `x` as [1, 1, DIM] bf16 with `v` in column 0, zero elsewhere.
    fn onehot(v: f32) -> Array {
        let mut x = vec![0.0; DIM];
        x[0] = v;
        bf16(&x, &[1, 1, DIM as i32])
    }

    fn empty_pending() -> (Array, Array) {
        let e = || ops::zeros(&[1, 0, HEAD as i32], Dtype::F32).unwrap();
        (e(), e())
    }

    /// Exact case: wkv's column 0 is all ones and wgate is zero, so the gate softmax is exactly 1/2 and two tokens
    /// with x0 = 2 and 6 pool to 4 in every element; norm of a constant 4 row is 4 * rsqrt(16) = 1, times the
    /// weight.
    #[test]
    fn ratio2_pending_and_emission_exact() {
        let _g = gpu_lock();
        let mut wkv = vec![0.0f32; HEAD * DIM];
        for o in 0..HEAD {
            wkv[o * DIM] = 1.0;
        }
        let wkv32 = Array::from_slice(&wkv, &[HEAD as i32, DIM as i32]);
        let wgate32 = ops::zeros(&[HEAD as i32, DIM as i32], Dtype::F32).unwrap();
        let nwv: Vec<f32> = (0..HEAD).map(|i| (i as f32 - 7.5) * 0.25).collect();
        let nw = bf16(&nwv, &[HEAD as i32]);
        let w = CompressorWeights::Gated {
            wkv32: &wkv32,
            wgate32: &wgate32,
            norm: &nw,
        };
        let (mut s4, mut s5) = empty_pending();
        for (pos, x0) in [(0u32, 2.0f32), (1, 6.0), (2, 2.0), (3, 6.0)] {
            let c = compressor(&w, 2, pos, &onehot(x0), 1e-20, (&s4, &s5)).unwrap();
            (s4, s5) = c.pending.expect("ratio 2 pending");
            assert_eq!((s4.dtype(), s5.dtype()), (Dtype::F32, Dtype::F32));
            if pos % 2 == 0 {
                assert!(c.latent.is_none(), "pos {pos}");
                assert_eq!(s4.shape(), [1, 1, HEAD as i32]);
                assert_eq!(f32s(&s4), vec![x0; HEAD]);
                assert_eq!(f32s(&s5), vec![0.0; HEAD]);
            } else {
                let lat = c.latent.expect("emission at odd pos");
                assert_eq!(
                    (lat.shape(), lat.dtype()),
                    (vec![1, 1, HEAD as i32], Dtype::BF16)
                );
                assert_eq!(f32s(&lat), nwv);
                assert_eq!(s4.shape(), [1, 0, HEAD as i32]);
                assert_eq!(s5.shape(), [1, 0, HEAD as i32]);
            }
        }
    }

    #[test]
    fn ratio2_short_pending_fails() {
        let _g = gpu_lock();
        let w32 = ops::zeros(&[HEAD as i32, DIM as i32], Dtype::F32).unwrap();
        let nw = ops::ones(&[HEAD as i32], Dtype::BF16).unwrap();
        let w = CompressorWeights::Gated {
            wkv32: &w32,
            wgate32: &w32,
            norm: &nw,
        };
        let (s4, s5) = empty_pending();
        assert!(compressor(&w, 2, 1, &onehot(1.0), 1e-20, (&s4, &s5)).is_err());
    }

    #[test]
    fn ratio1_emits_every_token_and_keeps_pending() {
        let _g = gpu_lock();
        let wkv = bf16(&noise(HEAD * DIM, 1), &[HEAD as i32, DIM as i32]);
        let nw = ops::ones(&[HEAD as i32], Dtype::BF16).unwrap();
        let w = CompressorWeights::Plain {
            wkv: &wkv,
            norm: &nw,
        };
        let (s4, s5) = empty_pending();
        for pos in 0..3 {
            let x = bf16(&noise(DIM, 10 + pos as u64), &[1, 1, DIM as i32]);
            let c = compressor(&w, 1, pos, &x, 1e-20, (&s4, &s5)).unwrap();
            let lat = c.latent.unwrap();
            assert_eq!(
                (lat.shape(), lat.dtype()),
                (vec![1, 1, HEAD as i32], Dtype::BF16)
            );
            assert!(c.pending.is_none());
        }
    }

    /// Two runs over the same inputs give the same bits (rank symmetry rests on this: nothing here is sharded).
    #[test]
    fn compressor_deterministic() {
        let _g = gpu_lock();
        let wkv32 = Array::from_slice(&noise(HEAD * DIM, 2), &[HEAD as i32, DIM as i32]);
        let wgate32 = Array::from_slice(&noise(HEAD * DIM, 3), &[HEAD as i32, DIM as i32]);
        let nw = bf16(&noise(HEAD, 4), &[HEAD as i32]);
        let run = || {
            let w = CompressorWeights::Gated {
                wkv32: &wkv32,
                wgate32: &wgate32,
                norm: &nw,
            };
            let (mut s4, mut s5) = empty_pending();
            let mut out = Vec::new();
            for pos in 0..4u32 {
                let x = bf16(&noise(DIM, 20 + pos as u64), &[1, 1, DIM as i32]);
                let c = compressor(&w, 2, pos, &x, 1e-20, (&s4, &s5)).unwrap();
                if let Some(l) = c.latent {
                    out.push(bits(&l));
                }
                (s4, s5) = c.pending.unwrap();
                out.push(bits(&s4));
                out.push(bits(&s5));
            }
            out
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn norm_of_constant_rows_is_exact() {
        let _g = gpu_lock();
        // rows of constant c: c * rsqrt(c^2) = sign(c) for powers of two.
        let x = bf16(&[4.0, 4.0, 4.0, 4.0, -0.25, -0.25, -0.25, -0.25], &[2, 4]);
        let w = bf16(&[1.0, 2.0, -3.0, 0.5], &[4]);
        let y = norm(&x, &w, 1e-20).unwrap();
        assert_eq!(y.dtype(), Dtype::BF16);
        assert_eq!(f32s(&y), [1.0, 2.0, -3.0, 0.5, -1.0, -2.0, 3.0, -0.5]);
    }

    #[test]
    fn candidates_expand_blocks() {
        let _g = gpu_lock();
        let blocks = Array::from_slice(&[-1i32, 0, 3], &[1, 1, 3]);
        let c = expand_candidates(&blocks, 4).unwrap();
        assert_eq!(c.shape(), [1, 1, 12]);
        assert_eq!(
            c.to_vec::<i32>().unwrap(),
            [-1, -1, -1, -1, 0, 1, 2, 3, 12, 13, 14, 15]
        );
        let none = expand_candidates(&ops::zeros(&[1, 1, 0], Dtype::I32).unwrap(), 8).unwrap();
        assert_eq!(none.shape(), [1, 1, 0]);
        let v = Array::from_slice(&[1.0f32, f32::NEG_INFINITY, 0.5], &[1, 1, 3]);
        let ids = Array::from_slice(&[7i32, 2, 4], &[1, 1, 3]);
        assert_eq!(
            valid_sorted(&v, &ids).unwrap().to_vec::<i32>().unwrap(),
            [-1, 4, 7]
        );
    }

    /// SplitMix64, uniform in lo..=hi.
    fn uniform(state: &mut u64, lo: i32, hi: i32) -> i32 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        lo + ((z ^ (z >> 31)) % (hi - lo + 1) as u64) as i32
    }

    /// The top `count` of `s` by value descending, ties to the lower position: (value, position).
    fn top(s: &[f32], count: usize) -> Vec<(f32, i32)> {
        let mut order: Vec<usize> = (0..s.len()).collect();
        order.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap().then(a.cmp(&b)));
        order
            .iter()
            .take(count)
            .map(|&p| (s[p], p as i32))
            .collect()
    }

    /// `sort(where(v > -inf, id, -1))`.
    fn valid_sorted_ref(w: &[(f32, i32)]) -> Vec<i32> {
        let mut ids: Vec<i32> = w
            .iter()
            .map(|&(v, i)| if v > f32::NEG_INFINITY { i } else { -1 })
            .collect();
        ids.sort();
        ids
    }

    /// `full_select` (stock `packed_index_topk`) past one tile and past one scores chunk, on synthetic packed keys
    /// (some rows duplicated, so scores tie), for one decode row and for R = 5 verify rows at pos .. pos + 5 (the last
    /// row sees every key, the earlier ones fewer, and some chunk boundaries fall between the rows' visible ends):
    /// each row's ids and layer 20's expanded candidate blocks equal the exact top-k of that row's scores, for every
    /// scores chunk size, the real one included.
    #[test]
    fn chunked_selection_matches_reference() {
        let _g = gpu_lock();
        let k = IndexKernels::new().unwrap();
        let (heads, d) = (32usize, 128usize);
        let row = d / 2 + d / 32;
        let cfg = IndexConfig {
            norm_eps: 1e-6,
            topk: 512,
            heads: heads as i32,
            head_dim: d as i32,
            candidate_blocks: 2048,
            block: 8,
        };
        let mut rng = 23u64;
        let q: Vec<f32> = (0..heads * d)
            .map(|_| uniform(&mut rng, -8, 8) as f32 / 4.0)
            .collect();
        let w: Vec<f32> = (0..heads)
            .map(|_| [-1.0, -0.5, 0.5, 1.0][uniform(&mut rng, 0, 3) as usize])
            .collect();
        let full = 524_288 + 15_000;
        let mut keys: Vec<u8> = (0..full * row)
            .map(|i| {
                if i % row < d / 2 {
                    uniform(&mut rng, 0, 255) as u8
                } else {
                    (127 + uniform(&mut rng, -2, 1)) as u8
                }
            })
            .collect();
        for r in (0..full - 1).step_by(37) {
            keys.copy_within(r * row..(r + 1) * row, (r + 1) * row);
        }
        // Rows 1-4 of the verify q and weights (row 0 is the decode row's).
        let (mut q, mut w) = (q, w);
        q.extend((0..4 * heads * d).map(|_| uniform(&mut rng, -8, 8) as f32 / 4.0));
        w.extend((0..4 * heads).map(|_| [-1.0, -0.5, 0.5, 1.0][uniform(&mut rng, 0, 3) as usize]));
        let q_all = bf16(&q, &[1, 5, heads as i32, d as i32]);
        let w_all = Array::from_slice(&w, &[1, 5, heads as i32]);
        // (keys, ratio, scores chunk sizes): 4188 blocks (2 tiles) in 8192- and 16384-key chunks (the first
        // chunk's 1024 blocks under the 2048 kept; the last one short) and in chunks of 33,497 keys (33,496 for the
        // blocks), between the 5 rows' visible ends 33,496 ..= 33,500; ratio 2; decode_long's 66,001 keys (3 tiles)
        // in one chunk and in 7 chunks; past the real 524,288-key chunk.
        for (n, ratio, chunks) in [
            (33_500, 1u32, vec![8192, 16_384, 33_497, CHUNK_KEYS]),
            (20_000, 2, vec![8192, CHUNK_KEYS]),
            (66_001, 1, vec![10_000, CHUNK_KEYS]),
            (full, 1, vec![CHUNK_KEYS]),
        ] {
            let keys = Array::from_slice(&keys[..n * row], &[1, n as i32, row as i32]);
            for r in [1i32, 5] {
                let q = ops::slice(
                    &q_all,
                    &[0, 0, 0, 0],
                    &[1, r, heads as i32, d as i32],
                    &[1; 4],
                );
                let w = ops::slice(&w_all, &[0, 0, 0], &[1, r, heads as i32], &[1; 3]);
                let (q, w) = (q.unwrap(), w.unwrap());
                let pos = (n * ratio as usize) as i32 - r;
                let s: Vec<f32> = k
                    .scores
                    .call(&q, &keys, &w, pos, ratio as i32, None, 0)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                let (mut want_ids, mut want_blocks) = (Vec::new(), Vec::new());
                for (i, s) in s.chunks(n).enumerate() {
                    want_ids.extend(valid_sorted_ref(&top(s, 512)));
                    let mut maxima: Vec<f32> = s
                        .chunks(8)
                        .map(|b| b.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x)))
                        .collect();
                    // the row's latest visible key's block
                    let latest = ((pos as usize + i + 1) / ratio as usize - 1) / 8;
                    maxima[latest] = f32::INFINITY;
                    want_blocks.extend(
                        valid_sorted_ref(&top(&maxima, 2048))
                            .iter()
                            .flat_map(|&b| (0..8).map(move |j| if b < 0 { -1 } else { b * 8 + j })),
                    );
                }
                let c = SelectCall {
                    q: &q,
                    keys: &keys,
                    weights: &w,
                    pos,
                    ratio: ratio as i32,
                };
                for &chunk in &chunks {
                    let (ids, cand) = select_chunked(&k, &cfg, &c, true, chunk).unwrap();
                    let what = format!("{n} keys, ratio {ratio}, {r} rows, chunks of {chunk}");
                    assert_eq!(ids.shape(), [1, r, 512], "{what}");
                    assert_eq!(ids.to_vec::<i32>().unwrap(), want_ids, "{what}");
                    let cand = cand.unwrap();
                    assert_eq!(cand.shape(), [1, r, 2048 * 8], "{what}");
                    assert_eq!(cand.to_vec::<i32>().unwrap(), want_blocks, "{what}");
                    let (ids_only, none) = select_chunked(&k, &cfg, &c, false, chunk).unwrap();
                    assert!(none.is_none());
                    assert_eq!(ids_only.to_vec::<i32>().unwrap(), want_ids, "{what}");
                }
            }
        }
    }

    #[test]
    fn selection_by_layer() {
        assert_eq!(Selection::of(2, Some(20)), Selection::Full);
        assert_eq!(Selection::of(20, Some(20)), Selection::FullWithBlocks);
        assert_eq!(Selection::of(24, Some(20)), Selection::Candidates);
        assert_eq!(Selection::of(24, None), Selection::Full);
    }

    #[test]
    fn empty_outputs_shapes() {
        let _g = gpu_lock();
        let (kv, idx) = empty_outputs().unwrap();
        assert_eq!(
            (kv.shape(), kv.dtype()),
            (vec![1, 0, KV_ROW_BYTES], Dtype::U8)
        );
        assert_eq!((idx.shape(), idx.dtype()), (vec![1, 1, 0], Dtype::I32));
    }

    /// A LayerCache holding slots 2-5 (the window and history empty).
    fn layer_cache(ratio: usize, kv: Array, index_k: Array, pend: (Array, Array)) -> LayerCache {
        LayerCache {
            ratio,
            offset: 0,
            window: ops::zeros(&[1, 0, 528], Dtype::U8).unwrap(),
            kv: crate::cache::Grown::new(kv),
            index_k: crate::cache::Grown::new(index_k),
            pend_kv: pend.0,
            pend_gate: pend.1,
            history: ops::zeros(&[1, 0], Dtype::I64).unwrap(),
        }
    }

    /// Small synthetic model: dim 64, latent 64, 8 index heads of 32, q_lora 64, RoPE on the last 16 dims.
    const L_DIM: i32 = 64;
    const L_QR: i32 = 64;
    const L_HEADS: i32 = 8;
    const L_HD: i32 = 32;

    struct Synthetic {
        wkv: Array,
        wkv32: Array,
        wgate32: Array,
        cnorm: Array,
        wq: Array,
        wq_scales: Array,
        weights_proj: Array,
        wk: Array,
        k_norm: Array,
    }

    fn synthetic(seed: u64) -> Synthetic {
        let m = |rows: i32, cols: i32, s: u64| {
            bf16(&noise((rows * cols) as usize, seed * 16 + s), &[rows, cols])
        };
        let wkv = m(L_DIM, L_DIM, 1);
        let (wq, wq_scales, _) =
            ops::quantize(&m(L_HEADS * L_HD, L_QR, 2), 32, 8, "mxfp8").unwrap();
        Synthetic {
            wkv32: ops::astype(&wkv, Dtype::F32).unwrap(),
            wgate32: ops::astype(&m(L_DIM, L_DIM, 3), Dtype::F32).unwrap(),
            wkv,
            cnorm: bf16(&noise(L_DIM as usize, seed * 16 + 4), &[L_DIM]),
            wq,
            wq_scales,
            weights_proj: m(L_HEADS, L_DIM, 5),
            wk: m(L_HD, L_DIM, 6),
            k_norm: bf16(&noise(L_HD as usize, seed * 16 + 7), &[L_HD]),
        }
    }

    /// One layer's per-step outputs: (kv, idx, slot 2, slot 3, candidates).
    type StepBits = Vec<(Vec<i32>, Dtype, Vec<u8>)>;

    /// Layers 2 (ratio 2, kv + full scan), 3 (ratio 2, reuses 2), 20 (ratio 1, kv + full scan + blocks),
    /// 21 (reuses 20) and 24 (candidates) over positions 0..6 from an empty cache, top-2 of the keys.
    fn run_layers() -> Vec<StepBits> {
        let st = IndexStage {
            kernels: IndexKernels::new().unwrap(),
            fp8: Fp8Act::new().unwrap(),
            cfg: IndexConfig {
                norm_eps: 1e-20,
                topk: 2,
                heads: L_HEADS,
                head_dim: L_HD,
                candidate_blocks: 2048,
                block: 8,
            },
            // not read: layer() takes the RoPE rows from the token
            rope: Rope::new(RopeParams {
                dim: 16,
                base: 10000.0,
                original_seq_len: 0,
                factor: 1.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
            }),
        };
        let layers: [(usize, u32, bool, bool); 5] = [
            (2, 2, true, true),
            (3, 2, false, false),
            (20, 1, true, true),
            (21, 1, false, false),
            (24, 1, false, true),
        ];
        let w: Vec<Synthetic> = (0..layers.len() as u64).map(synthetic).collect();
        let mut caches: Vec<LayerCache> = layers
            .iter()
            .map(|&(_, ratio, ..)| {
                let dt = if ratio > 1 { Dtype::F32 } else { Dtype::BF16 };
                layer_cache(
                    ratio as usize,
                    ops::zeros(&[1, 0, L_DIM / 2 + L_DIM / 16], Dtype::U8).unwrap(),
                    ops::zeros(&[1, 0, L_HD / 2 + L_HD / 32], Dtype::U8).unwrap(),
                    (
                        ops::zeros(&[1, 0, L_DIM], dt).unwrap(),
                        ops::zeros(&[1, 0, L_DIM], dt).unwrap(),
                    ),
                )
            })
            .collect();
        let rope_row = |p: u32| {
            let ang: Vec<f32> = (0..8).map(|i| p as f32 * 0.5f32.powi(i)).collect();
            (
                Array::from_slice(&ang.iter().map(|a| a.cos()).collect::<Vec<_>>(), &[1, 8]),
                Array::from_slice(&ang.iter().map(|a| a.sin()).collect::<Vec<_>>(), &[1, 8]),
            )
        };
        let mut out = Vec::new();
        for pos in 0..6u32 {
            let mut step = IndexStep::default();
            let mut bits_of_step = Vec::new();
            let (cq, sq) = rope_row(pos);
            for (j, &(l, ratio, kv_source, index_source)) in layers.iter().enumerate() {
                let spec = LayerSpec {
                    ratio,
                    kv_source,
                    selection: index_source.then(|| Selection::of(l, Some(20))),
                };
                let s = &w[j];
                let lw = LayerWeights {
                    compressor: kv_source.then_some({
                        if ratio == 1 {
                            CompressorWeights::Plain {
                                wkv: &s.wkv,
                                norm: &s.cnorm,
                            }
                        } else {
                            CompressorWeights::Gated {
                                wkv32: &s.wkv32,
                                wgate32: &s.wgate32,
                                norm: &s.cnorm,
                            }
                        }
                    }),
                    indexer: index_source.then(|| IndexerWeights {
                        wq_b: Quantized {
                            w: &s.wq,
                            scales: &s.wq_scales,
                            biases: None,
                            group_size: 32,
                            bits: 8,
                            mode: "mxfp8",
                        },
                        weights_proj: &s.weights_proj,
                        keys: kv_source.then_some(KeyWeights {
                            wk: &s.wk,
                            k_norm: &s.k_norm,
                        }),
                    }),
                };
                let seed = 1000 + u64::from(pos) * 10 + j as u64;
                let x = bf16(&noise(L_DIM as usize, seed), &[L_DIM]);
                let qr = bf16(&noise(L_QR as usize, seed + 500), &[L_QR]);
                let (cr, sr) = rope_row(pos / ratio * ratio);
                let tok = Token {
                    pos,
                    x: &x,
                    qr: &qr,
                    query: RopeRow { cos: &cq, sin: &sq },
                    row: RopeRow { cos: &cr, sin: &sr },
                };
                let cache = &mut caches[j];
                let (kv, idx) = layer(&st, &spec, &lw, &tok, cache, &mut step).unwrap();
                let n = ((pos + 1) / ratio) as i32;
                assert_eq!(kv.shape()[1], n, "layer {l} pos {pos}: compressed rows");
                let ids = idx.to_vec::<i32>().unwrap();
                assert_eq!(
                    ids.len() as i32,
                    2.min(if l == 24 { (n + 7) / 8 * 8 } else { n })
                );
                let valid: Vec<i32> = ids.iter().copied().filter(|&i| i >= 0).collect();
                assert!(valid.windows(2).all(|p| p[0] < p[1]) && valid.iter().all(|&i| i < n));
                assert!(ids.iter().take_while(|&&i| i < 0).count() + valid.len() == ids.len());
                if kv_source {
                    assert_eq!(cache.kv.rows(), n);
                    assert_eq!(cache.index_k.rows(), n);
                    let rem = if ratio > 1 { (pos + 1) % ratio } else { 0 } as i32;
                    assert_eq!(cache.pend_kv.shape(), [1, rem, L_DIM]);
                }
                if !kv_source && !index_source {
                    // reuse: the previous layer's outputs
                    assert_eq!(bits(&kv), bits_of_step[bits_of_step.len() - 5]);
                    assert_eq!(bits(&idx), bits_of_step[bits_of_step.len() - 4]);
                }
                bits_of_step.extend([
                    bits(&kv),
                    bits(&idx),
                    bits(cache.kv.view()),
                    bits(cache.index_k.view()),
                    bits(step.candidates.as_ref().unwrap_or(&idx)),
                ]);
            }
            let cand = step.candidates.as_ref().unwrap();
            assert_eq!(cand.shape(), [1, 1, (pos as i32 + 1 + 7) / 8 * 8]);
            out.push(bits_of_step);
        }
        out
    }

    /// The whole stage on real kernels: row counts, selection widths and order, reuse by non-source layers,
    /// candidate widths; and two runs give the same bits.
    #[test]
    fn layers_bookkeeping_and_determinism() {
        let _g = gpu_lock();
        assert_eq!(run_layers(), run_layers());
    }

    fn ints(v: &serde_json::Value) -> Vec<usize> {
        v.as_array()
            .expect("array")
            .iter()
            .map(|x| x.as_u64().expect("int") as usize)
            .collect()
    }

    /// Replays the calls of the pinned `index` bundle (recorded from the reference runtime's stock
    /// `decode_fused.compress_index` with the fused decode block on the reduced model, rank 1) through
    /// [`compress_index`] on the loaded model (`plain()`), its `LayerCache`s and a `State` per step, and compares the
    /// returned rows and selection, slots 2-5 after each call and the step's candidates bitwise. The caches are seeded
    /// from the recording (slots 2 and 3 before a call are its recorded slots after it, cut to pos / ratio rows) at
    /// each sequence's first recorded step and after a gap; across consecutive steps (all of s1) they carry on, so
    /// slots 2 and 3 grow through `Grown::append`'s buffers. `last_step` is each sequence's last replayed recorded step
    /// (every sequence of the bundle must be listed).
    fn replay_index_bundle(last_step: &[(&str, usize)]) {
        let _g = gpu_lock();
        let refs = bundle("index");
        let meta = json(&refs.file("meta.json"));
        // The recorded model path is pinned data from the recording host: compare its model tail only.
        let model_dir = std::path::Path::new(meta["provenance"]["model"].as_str().unwrap());
        let tail = std::path::Path::new("dsv41-reduced/tp2-random");
        assert!(
            model_dir.ends_with(tail) && crate::test_models::reduced_dir().ends_with(tail),
            "the bundle was recorded on another model than plain(): {}",
            model_dir.display()
        );
        let seqs = meta["sequences"].as_array().unwrap();
        assert!(!seqs.is_empty(), "no sequences in the index bundle");
        assert_eq!(seqs.len(), last_step.len(), "sequences of the bundle");
        let m = crate::test_models::plain();
        let cfg = &m.cfg;
        let unused_x = ops::zeros(&[1], Dtype::BF16).unwrap();
        let (mut calls, mut compared, mut carried) = (0usize, 0usize, 0usize);
        let mut bad = Vec::new();
        for seq in seqs {
            let name = seq["name"].as_str().unwrap();
            let last = last_step
                .iter()
                .find(|(n, _)| *n == name)
                .unwrap_or_else(|| panic!("sequence {name} has no case"))
                .1;
            let mut cache = m.new_cache();
            let mut prev = None;
            for step in ints(&seq["steps_recorded"])
                .into_iter()
                .filter(|&s| s <= last)
            {
                let file = refs.file(&format!("{name}/step_{step:03}.safetensors"));
                let rec = leo_mlx::safetensors::load(&file).unwrap();
                let at = |k: &str| {
                    rec.get(k)
                        .unwrap_or_else(|| panic!("{k} not in {}", file.display()))
                };
                let pos = at("pos").to_vec::<i32>().unwrap()[0] as u32;
                let seed = prev != Some(step - 1);
                carried += usize::from(!seed);
                prev = Some(step);
                let mut st = State {
                    pos,
                    h: unused_x.clone(),
                    pre: unused_x.clone(),
                    engram: m
                        .engram
                        .prepare(&Array::from_slice(&[0u32], &[1]), None)
                        .unwrap()
                        .1,
                    index: IndexStep::default(),
                };
                let (mut last_kv, mut last_idx) = (None::<usize>, None::<usize>);
                for (l, c) in cache.layers.iter_mut().enumerate() {
                    let p = |s: &str| format!("{l}.{s}");
                    let kv_source = cfg.kv_source_layers().contains(&l);
                    let index_source = cfg.index_source_layers().contains(&l);
                    if seed && kv_source {
                        let rows = (pos / cfg.compress_ratio(l) as u32) as i32;
                        c.kv.set(prefix(at(&p("kv")), rows, "kv").unwrap());
                        c.index_k
                            .set(prefix(at(&p("index_k")), rows, "index_k").unwrap());
                        if let Some(b) = rec.get(&p("pend_kv.before")) {
                            c.pend_kv = b.clone();
                            c.pend_gate = at(&p("pend_gate.before")).clone();
                        }
                    }
                    let x = if kv_source || index_source {
                        at(&p("x"))
                    } else {
                        &unused_x
                    };
                    let qr = if index_source {
                        at(&p("qr"))
                    } else {
                        &unused_x
                    };
                    let (kv, idx) = compress_index(&m, l, &mut st, x, qr, c)
                        .unwrap_or_else(|e| panic!("{name} step {step} layer {l}: {e:#}"));
                    calls += 1;
                    let mut cmp = |what: &str, ours: &Array, want: (Vec<i32>, Dtype, Vec<u8>)| {
                        compared += 1;
                        if bits(ours) != want {
                            bad.push(format!("{name} step {step} (pos {pos}) layer {l}: {what}"));
                        }
                    };
                    if cfg.compress_ratio(l) == 0 {
                        let (ekv, eidx) = empty_outputs().unwrap();
                        cmp("kv", &kv, bits(&ekv));
                        cmp("idx", &idx, bits(&eidx));
                        continue;
                    }
                    if kv_source {
                        last_kv = Some(l);
                        cmp("slot 2", c.kv.view(), bits(at(&p("kv"))));
                        cmp("slot 3", c.index_k.view(), bits(at(&p("index_k"))));
                        if let Some(w) = rec.get(&p("pend_kv")) {
                            cmp("slot 4", &c.pend_kv, bits(w));
                            cmp("slot 5", &c.pend_gate, bits(at(&p("pend_gate"))));
                        }
                    }
                    if index_source {
                        last_idx = Some(l);
                    }
                    let src = |l: Option<usize>, k: &str| {
                        bits(at(&format!("{}.{k}", l.expect("a source layer first"))))
                    };
                    cmp("kv", &kv, src(last_kv, "kv"));
                    cmp("idx", &idx, src(last_idx, "idx"));
                }
                compared += 1;
                let cand = st.index.candidates.as_ref().expect("no candidates");
                if bits(cand) != bits(at("candidates")) {
                    bad.push(format!("{name} step {step}: candidates"));
                }
            }
        }
        println!(
            "{calls} calls replayed ({carried} steps on carried caches), {compared} arrays compared, {} differ",
            bad.len()
        );
        assert!(
            bad.is_empty(),
            "{} of {compared} differ: {:?}",
            bad.len(),
            &bad[..bad.len().min(20)]
        );
    }

    /// The compressor / indexer stage (`compress_index`: both ratio-2 parities of every kv-source layer, the
    /// ratio-1 layers, the index sources' top-k selection, the compressor's pending buffers and the `Grown`
    /// buffer swaps) against the reference recording. s1 replays steps 1-9: the seed, 8 carried steps (both parities,
    /// several buffer swaps) and recorded step 8; s2 and s3 replay every recorded step (full wrapped windows;
    /// s3's top-k past 512 compressed keys). Steps 10-130 of s1 are `replays_index_bundle_all`.
    #[test]
    fn replays_index_bundle() {
        replay_index_bundle(&[("s1", 9), ("s2", 130), ("s3", 130)]);
    }

    #[test]
    #[ignore = "check-long: s1 steps 1-130 (the long carried-cache run)"]
    fn replays_index_bundle_all() {
        replay_index_bundle(&[("s1", 130), ("s2", 130), ("s3", 130)]);
    }
}
