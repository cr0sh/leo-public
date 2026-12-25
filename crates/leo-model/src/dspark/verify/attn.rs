//! The verify block's attention sublayer, the reference runtime's `verify_block` with the
//! wide-tile verify projections (`small`, `rows`,
//! `wide`; sums unfused): the R-row `mix` -> wq_a / wkv pair -> RoPE rows (one table range) -> `attn_mid_b` ->
//! wq_b + RoPE -> attention -> wo_a -> wo_b -> `sum_partial`. The attention (`_attention`):
//! - mode A, the window still filling (`old_len < window`): `decode_fused._verify_attention`'s per-token path,
//!   `attention_core` for each row (window append, `compress_index`, the decode split attention);
//! - mode B, a full window without `block_index_ok`: the R windows read in place from the block
//!   (`window_attention_bq`), the compressor on the block and the selection token by token (`_token_parts`, each_row
//!   queries);
//! - mode C, a full window with `block_index_ok`: the same attention, the compressor / indexer on the block
//!   (`_compress_index`).
//!
//! Cache updates: slot 1 = the last `window` rows of [kept rows | R new rows], slots 2-5 by the compressor and
//! indexer; the layer's rollback state ([`LayerStash`]) is the block of kept and new window rows and, for a ratio > 1
//! kv source, the compressor rows (the pending rows before the block, then each row's projection).

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, ops, tap};
use leo_tp::Collective;

use super::index::{
    BlockShared, CompressorRows, block_index_ok, block_step, layer_spec, reads_x, reuses_parts,
    row2, token_parts, token_step,
};
use super::rollback::LayerStash;
use super::{AttnOut, Rows};
use crate::Model;
use crate::cache::LayerCache;
use crate::decode::attn::window_append;
use crate::decode::index::prefix;
use crate::kernels::dspark_verify::VerifyKernels;
use crate::kernels::dspark_verify::attn::{CompressedParts, MixWeights};
use crate::kernels::dspark_verify::fold::{MixedPair, folded, window_folded};
use crate::kernels::dspark_verify::native::{Attended, Operand, Projections};

/// The R rows' attention inputs after the projections ([`project`]), and the attention mix's coefficients for
/// [`output`].
pub(crate) struct Projected {
    /// The attention mix's normed rows bf16 [R, dim], on the layers whose compressor or indexer reads them
    /// ([`reads_x`]); see [`Projected::source_x`].
    pub x: Option<Array>,
    /// attn_mid's qr bf16 [R, q_lora].
    pub qr: Array,
    /// Its act_quant as the tensor unit's products read it, when they project these rows; None on some rows of a block
    /// ([`Projected::rows`]).
    pub qr_quant: Option<Operand>,
    /// q bf16 [R, heads · head_dim], RoPE'd.
    pub q: Array,
    /// The new window rows u8 [R, window_row].
    pub packed: Array,
    /// The layer's RoPE rows f32 [R, rope_dim / 2].
    pub cos: Array,
    pub sin: Array,
    /// The attention mix's pre f32 [R, hc], post f32 [R, hc] and comb f32 [R, hc · hc].
    pub pre: Array,
    pub post: Array,
    pub comb: Array,
}

impl Projected {
    /// The normed rows of layer `l`, a kv or index source.
    pub(crate) fn source_x(&self, l: usize) -> Result<&Array> {
        self.x
            .as_ref()
            .with_context(|| format!("layer {l}: no normed rows for its compressor / indexer"))
    }

    /// Layer `l`'s index queries before RoPE of all these rows, bf16 [R, index heads · index_head_dim], in one product on
    /// the tensor unit; None where `each_row` projects them (or on a layer that selects nothing).
    pub(crate) fn index_queries(
        &self,
        m: &Model,
        k: &VerifyKernels,
        l: usize,
    ) -> Result<Option<Array>> {
        let native = k.native.as_ref().filter(|_| !k.query_off);
        let (Some(n), Some(qrq), Some(iw)) = (native, &self.qr_quant, &m.layers[l].attn.indexer)
        else {
            return Ok(None);
        };
        tap::role("index query");
        Ok(Some(n.index_query(qrq, &iw.wq_b)?))
    }

    /// Rows lo .. lo + n of every array (a ragged block's stream), without the operand.
    pub(crate) fn rows(&self, lo: usize, n: usize) -> Result<Projected> {
        let (lo, hi) = (i32::try_from(lo)?, i32::try_from(lo + n)?);
        let cut = |a: &Array| -> Result<Array> {
            let w = a.shape()[1];
            ops::slice(a, &[lo, 0], &[hi, w], &[1, 1])
        };
        Ok(Projected {
            x: self.x.as_ref().map(cut).transpose()?,
            qr: cut(&self.qr)?,
            qr_quant: None,
            q: cut(&self.q)?,
            packed: cut(&self.packed)?,
            cos: cut(&self.cos)?,
            sin: cut(&self.sin)?,
            pre: cut(&self.pre)?,
            post: cut(&self.post)?,
            comb: cut(&self.comb)?,
        })
    }
}

/// Layer `l`'s attention sublayer for the R rows at positions `start` .. `start + R`: updates slots 1-5 of `cache`
/// (not the offset) and returns the summed attention output for the FFN side and the layer's rollback state.
/// `shared` is the block's state, fresh for every block and passed to its layers in order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_block(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    rows: &Rows,
    start: i32,
    cache: &mut LayerCache,
    shared: &mut BlockShared,
    comm: &dyn Collective,
    tiles: bool,
) -> Result<(AttnOut, LayerStash)> {
    let r = usize::try_from(rows.h.shape()[0])?;
    let path = Projections::from(tiles);
    #[cfg(test)]
    let path = k.solo(path);
    let start = usize::try_from(start)?;
    let (cos, sin) = shared.rope_rows(m, m.cfg.compress_ratio(l) > 0, start, r)?;
    let p = project(m, k, l, rows, cos, sin, path)?;
    let (oq, stash) = attention(m, k, l, &p, start, cache, shared)?;
    let a = output(m, k, l, &Attended::Rows(oq), p, comm, path)?;
    Ok((a, stash))
}

/// The attention sublayer's first half for the R rows, each at the RoPE row (cos, sin) f32 [R, rope_dim / 2] of its
/// position in the layer's variant: the mix, the wq_a / wkv pair, `attn_mid` and wq_b + RoPE on the kernels `path`
/// (`tiles`: the wide tiles, else the rows kernels; two rows on those take the mix's end and the pair in one dispatch,
/// [`FoldKernels::pair`](crate::kernels::dspark_verify::fold::FoldKernels::pair); on the tensor unit the mix and
/// `attn_mid` write the products' operands).
pub(crate) fn project<'a>(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    rows: &Rows,
    cos: Array,
    sin: Array,
    path: impl Into<Projections<'a>>,
) -> Result<Projected> {
    let path = path.into();
    let w = &m.layers[l].attn;
    let r = usize::try_from(rows.h.shape()[0])?;
    let want_x = reads_x(&layer_spec(&m.cfg, l)?);
    let mw = MixWeights {
        hc_fn: &w.hc_attn_fn,
        hc_scale: &w.hc_attn_scale,
        hc_base: &w.hc_attn_base,
        norm: &w.attn_norm,
    };
    let mix = &k.attn.mix;
    tap::role("attn mix");
    let mixed = match path {
        Projections::Native(n) => {
            let (coef, x, xq) = n.mix(mix, &rows.h, &rows.pre, mw)?;
            tap::role("wq_a+wkv");
            let (qa, kv) = n.pair(&xq, &w.wq_a, &w.wkv)?;
            let x = want_x.then_some(x);
            MixedPair { coef, x, qa, kv }
        }
        Projections::Rows if folded(r, false) => k
            .fold
            .pair(mix, &rows.h, &rows.pre, mw, &w.wq_a, &w.wkv, want_x)?,
        _ => {
            let mx = mix.mix(&rows.h, &rows.pre, mw, None)?;
            tap::role("wq_a+wkv");
            let (qa, kv) = k.proj.pair(&mx.xq, &w.wq_a, &w.wkv, path.tiles())?;
            MixedPair {
                coef: [mx.pre, mx.post, mx.comb],
                x: want_x.then_some(mx.x),
                qa,
                kv,
            }
        }
    };
    let MixedPair { coef, x, qa, kv } = mixed;
    let [pre, post, comb] = coef;
    tap::role("attn mid");
    let (qr, qr_quant, packed, q) = if let Projections::Native(n) = path {
        let (qr, qrq, packed) = n.mid(&k.attn, &qa, &kv, &w.q_norm, &w.kv_norm, &cos, &sin)?;
        tap::role("wq_b");
        let q = n.wqb_rope(&qrq, &w.wq_b, &cos, &sin)?;
        (qr, Some(qrq), packed, q)
    } else {
        let (qr, qrq, packed) = (k.attn).attn_mid(&qa, &kv, &w.q_norm, &w.kv_norm, &cos, &sin)?;
        tap::role("wq_b");
        let q = (k.proj).wqb_rope(&qrq, &w.wq_b, &cos, &sin, path.tiles())?;
        (qr, None, packed, q)
    };
    Ok(Projected {
        x,
        qr,
        qr_quant,
        q,
        packed,
        cos,
        sin,
        pre,
        post,
        comb,
    })
}

/// The attention sublayer's second half: the attention output act_quant(o) [R, heads · head_dim] of the rows `p`
/// projected -> wo_a, wo_b on the kernels `path` ([`project`]), `sum_partial` -> the summed output with the mix's
/// coefficients.
pub(crate) fn output<'a>(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    oq: &Attended,
    p: Projected,
    comm: &dyn Collective,
    path: impl Into<Projections<'a>>,
) -> Result<AttnOut> {
    let w = &m.layers[l].attn;
    let path = path.into();
    tap::role("wo_a");
    let partial = match (path, oq) {
        (Projections::Native(n), Attended::Packed(oq)) => n.output(oq, &w.wo_a_mx, &w.wo_b)?,
        (Projections::Native(n), Attended::Rows(oq)) => {
            n.output(&n.pack(oq)?, &w.wo_a_mx, &w.wo_b)?
        }
        (_, Attended::Rows(oq)) => {
            let yq = k.proj.woa(oq, &w.wo_a_mx, path.tiles())?;
            tap::role("wo_b");
            k.proj.wo_b(&yq, &w.wo_b, path.tiles())?
        }
        (_, Attended::Packed(_)) => anyhow::bail!("layer {l}: an operand of the tensor unit"),
    };
    tap::role("attn sum");
    let a = comm.sum_partial(&partial)?;
    Ok(AttnOut {
        a,
        pre: p.pre,
        post: p.post,
        comb: p.comb,
    })
}

/// `fold/verify._attention`: act_quant(o) f32 [R, heads · head_dim] and the layer's rollback state.
pub(crate) fn attention(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    p: &Projected,
    start: usize,
    cache: &mut LayerCache,
    shared: &mut BlockShared,
) -> Result<(Array, LayerStash)> {
    let (core, stash) = prepare(m, k, l, p, start, cache, shared, None, false)?;
    let oq = match core {
        Core::Done(oq) => oq,
        Core::Block | Core::Tokens { .. } => {
            anyhow::bail!("layer {l}: a deferred compressor / indexer")
        }
        Core::Window => {
            let (parts, block) = (window_parts(m, l, shared)?, &stash.window);
            let sink = &m.layers[l].attn.attn_sink;
            if window_folded(usize::try_from(p.q.shape()[0])?) {
                k.fold
                    .window_attention(&k.attn, &p.q, block, parts, sink, &p.cos, &p.sin)?
            } else {
                k.attn
                    .window_attention(&p.q, block, parts, sink, &p.cos, &p.sin)?
            }
        }
    };
    Ok((oq, stash))
}

/// What [`prepare`] leaves of a layer's attention: mode A's output, or the window attention of modes B and C (the
/// stash's window block and the block state's compressed part, [`window_parts`]). With `defer`, mode C's and mode
/// B's compressor / indexer is left to the caller: `Block` (`index::block_step`'s work: slots 2-5, the block state,
/// the stash's compressor rows), `Tokens` (`index::token_parts`'s work; the stash's compressor rows are then
/// [`stack`] of `pending` and the tokens' projections when `pooling`).
pub(crate) enum Core {
    Done(Array),
    Window,
    Block,
    Tokens {
        pending: Option<CompressorRows>,
        pooling: bool,
    },
}

/// Modes B and C's compressed part of layer `l`: None on a layer without compression, else the block's.
pub(crate) fn window_parts<'a>(
    m: &Model,
    l: usize,
    shared: &'a BlockShared,
) -> Result<Option<&'a CompressedParts>> {
    if m.cfg.compress_ratio(l) == 0 {
        return Ok(None);
    }
    ensure!(
        shared.parts.is_some(),
        "layer {l} before the block's first compressor / indexer layer"
    );
    Ok(shared.parts.as_ref())
}

/// [`attention`] up to the window attention of modes B and C: the cache's slots 1-5, the block state and the
/// layer's rollback state; mode A's whole attention. With `defer`, modes C and B leave their compressor / indexer to
/// the caller ([`Core::Block`], [`Core::Tokens`]: slots 2-5, the block state and the stash's compressor rows not yet
/// set). `block`: the window block, when the caller has built it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    p: &Projected,
    start: usize,
    cache: &mut LayerCache,
    shared: &mut BlockShared,
    block: Option<Array>,
    defer: bool,
) -> Result<(Core, LayerStash)> {
    let spec = layer_spec(&m.cfg, l)?;
    let ratio = spec.ratio;
    let window = m.cfg.window();
    let ri = p.packed.shape()[0];
    let r = usize::try_from(ri)?;
    let row = p.packed.shape()[1];
    let held = usize::try_from(cache.window.shape()[1])?;
    let old_len = start.min(window).min(held);
    let new = ops::reshape(&p.packed, &[1, ri, row])?;
    let block = if let Some(block) = block {
        block
    } else if old_len > 0 {
        let kept = prefix(&cache.window, i32::try_from(old_len)?, "window")?;
        ops::concatenate(&[&kept, &new], 1)?
    } else {
        new
    };
    // pending compressor rows before the block, for the token-by-token modes' rollback state
    let pooling = ratio > 1 && spec.kv_source;
    let rem = i32::try_from(start % ratio.max(1) as usize)?;
    let pending = (pooling && rem > 0)
        .then(|| -> Result<CompressorRows> {
            Ok((
                prefix(&cache.pend_kv, rem, "pending kv")?,
                prefix(&cache.pend_gate, rem, "pending gate")?,
            ))
        })
        .transpose()?;
    let w = &m.layers[l].attn;
    let start32 = u32::try_from(start)?;
    let (oq, compressor) = if old_len != window {
        // mode A: attention_core token by token
        let mut oqs = Vec::with_capacity(r);
        let mut projected = Vec::new();
        for j in 0..ri {
            let pos = start + j as usize;
            let wa = window_append(Some(&cache.window), &row2(&p.packed, j)?, pos, window)?;
            cache.window = wa.slot.clone();
            let compressed = if ratio > 0 {
                let x = p.x.as_ref().map(|x| row2(x, j)).transpose()?;
                let qr = row2(&p.qr, j)?;
                let step = shared.token(j as usize, r);
                let (part, proj) = token_step(
                    m,
                    l,
                    x.as_ref(),
                    &qr,
                    None,
                    u32::try_from(pos)?,
                    cache,
                    step,
                )?;
                projected.extend(proj);
                Some(part)
            } else {
                None
            };
            let oq = k.split.split_attention(
                &row2(&p.q, j)?,
                &wa.kv,
                compressed.as_ref().map(|c| &c.0),
                &wa.wi,
                compressed.as_ref().map(|c| &c.1),
                &w.attn_sink,
                &row2(&p.cos, j)?,
                &row2(&p.sin, j)?,
            )?;
            oqs.push(ops::reshape(&oq, &[1, -1])?);
        }
        let oq = ops::concatenate(&oqs.iter().collect::<Vec<_>>(), 0)?;
        (
            Core::Done(oq),
            pooling.then(|| stack(pending, projected)).transpose()?,
        )
    } else {
        // modes B and C: the R windows read in place from the block
        ensure!(
            block.shape()[1] == i32::try_from(window + r)?,
            "layer {l}: window block {:?}",
            block.shape()
        );
        cache.window = ops::slice(
            &block,
            &[0, ri, 0],
            &[1, ri + i32::try_from(window)?, row],
            &[1, 1, 1],
        )?;
        let mut core = Core::Window;
        let compressor = if ratio == 0 || reuses_parts(&spec) {
            None
        } else if block_index_ok(&m.cfg, start) {
            if defer {
                core = Core::Block;
                None
            } else {
                let queries = p.index_queries(m, k, l)?;
                let (x, queries) = (p.source_x(l)?, queries.as_ref());
                block_step(m, k, l, x, &p.qr, queries, start32, cache, shared)?
            }
        } else if defer {
            core = Core::Tokens { pending, pooling };
            None
        } else {
            token_parts(m, k, l, p.source_x(l)?, &p.qr, start32, cache, shared)?
        };
        (core, compressor)
    };
    let stash = LayerStash {
        window: block,
        compressor,
    };
    Ok((oq, stash))
}

/// The token-by-token modes' compressor rows: the pending rows before the block, then each token's projection.
pub(crate) fn stack(
    pending: Option<CompressorRows>,
    projected: Vec<CompressorRows>,
) -> Result<CompressorRows> {
    let (mut kv, mut gate): (Vec<Array>, Vec<Array>) = projected.into_iter().unzip();
    if let Some((pk, pg)) = pending {
        kv.insert(0, pk);
        gate.insert(0, pg);
    }
    ensure!(!kv.is_empty(), "no compressor rows");
    Ok((
        ops::concatenate(&kv.iter().collect::<Vec<_>>(), 1)?,
        ops::concatenate(&gate.iter().collect::<Vec<_>>(), 1)?,
    ))
}

#[cfg(test)]
mod tests {
    //! Per-layer references (the reference bundle, `block_R<r>` for r in `LAYER_ROWS`): each layer is fed the reference's
    //! previous-layer rows (`layer.<l-1>.h3` / `.pre`; layer 0 the embedding), runs this attention sublayer and
    //! `ffn_block_one`, and must give `layer.<l>.h3` / `.pre` bit for bit; after the 40 layers every layer's cache
    //! slots 1-5 equal the verify's cache (`rollback_R<r>_a<r-1>`, `decode_<r>` below `ROLLBACK_ROWS`). The Engram
    //! before layers 1 and 14 is the R-row Engram (`engram::prepare` / `run`, whole wkv as the references).

    use leo_mlx::Dtype;
    use leo_tp::Identity;

    use super::*;
    use crate::dspark::verify::engram;
    use crate::dspark::verify::ffn::ffn_block_one;
    use std::collections::HashMap;

    use crate::dspark::verify::tests::{CASES, Case, LAYER_ROWS, assert_cache_eq, get, model, raw};

    /// The embedding of `ids` on every hc stream: h bf16 [R, hc · dim], pre one-hot on stream 0 f32 [R, hc].
    fn embed_rows(m: &Model, ids: &[u32]) -> Rows {
        let (hc, dim, r) = (m.cfg.hc_mult() as i32, m.cfg.dim() as i32, ids.len() as i32);
        let idx: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
        let rows = ops::take(&m.embed, &Array::from_slice(&idx, &[r]), 0).unwrap();
        let h =
            ops::broadcast_to(&ops::reshape(&rows, &[r, 1, dim]).unwrap(), &[r, hc, dim]).unwrap();
        let h = ops::reshape(&ops::contiguous(&h).unwrap(), &[r, hc * dim]).unwrap();
        let mut pre = vec![0f32; (r * hc) as usize];
        for j in 0..r as usize {
            pre[j * hc as usize] = 1.0;
        }
        Rows {
            h,
            pre: Array::from_slice(&pre, &[r, hc]),
        }
    }

    fn same(a: &Array, b: &Array) -> bool {
        a.dtype() == b.dtype() && a.shape() == b.shape() && raw(a) == raw(b)
    }

    /// Every layer of `case` at R = `r` (`refs` = `case.block(r)`); returns the layers whose h3 / pre differ (and
    /// fails on the caches).
    fn layers(m: &Model, case: &Case, r: usize, refs: &HashMap<String, Array>) -> Vec<String> {
        let name = case.name;
        let cfg = &m.cfg;
        let k = VerifyKernels::new(cfg, m.size).unwrap();
        let before = case.before();
        let ids = case.ids(r);
        let mut cache = case.prefill(cfg);
        let history = cache.layers[0].history.clone();
        let history = (history.shape().last() != Some(&0)).then_some(history);
        let (_, rows) =
            engram::prepare(m, &Array::from_slice(&ids, &[r as i32]), history.as_ref()).unwrap();
        let whole = Identity::new(0, 1);
        let (hc, dim, ri) = (cfg.hc_mult() as i32, cfg.dim() as i32, r as i32);
        let comm = Identity::new(m.rank, m.size);
        let mut shared = BlockShared::default();
        let mut bad = Vec::new();
        for (l, layer_cache) in cache.layers.iter_mut().enumerate() {
            let mut input = if l == 0 {
                embed_rows(m, &ids)
            } else {
                Rows {
                    h: ops::reshape(get(refs, &format!("layer.{}.h3", l - 1)), &[ri, hc * dim])
                        .unwrap(),
                    pre: get(refs, &format!("layer.{}.pre", l - 1)).clone(),
                }
            };
            if cfg.engram_layers().contains(&l) {
                input.h = engram::run(m, &k.proj, l, &input.h, &rows, &whole).unwrap();
            }
            let use_tiles = crate::kernels::dspark_verify::tiles(r);
            let (a, stash) = attn_block(
                m,
                &k,
                l,
                &input,
                before,
                layer_cache,
                &mut shared,
                &comm,
                use_tiles,
            )
            .unwrap_or_else(|e| panic!("{name} R{r} layer {l}: {e:#}"));
            let want_rows = before.min(cfg.window() as i32) + ri;
            assert_eq!(
                stash.window.shape()[1],
                want_rows,
                "{name} R{r} layer {l} stash"
            );
            let out = ffn_block_one(m, &k, l, &input, &a, &comm, use_tiles).unwrap();
            let h3 = ops::reshape(&out.h, &[ri, hc, dim]).unwrap();
            let want_h3 = get(refs, &format!("layer.{l}.h3"));
            let want_pre = get(refs, &format!("layer.{l}.pre"));
            assert_eq!(want_h3.dtype(), Dtype::BF16);
            if !same(&h3, want_h3) || !same(&out.pre, want_pre) {
                bad.push(format!(
                    "layer {l}: h3 {} pre {}",
                    same(&h3, want_h3),
                    same(&out.pre, want_pre)
                ));
            }
        }
        let want = case.rollback(r, r - 1, cfg);
        for (got, w) in cache.layers.iter_mut().zip(&want.layers) {
            // slot 0 is the driver's (`Model::verify`), slot 6 the Engram's
            got.offset = before + ri;
            got.history = w.history.clone();
        }
        assert_cache_eq(&format!("{name} R{r} caches"), &cache, &want);
        bad
    }

    /// [`layers`] for each (case, R) of `blocks`, R in `LAYER_ROWS`, the bundle files read under the GPU lock.
    fn check(blocks: &[(&'static str, usize)]) {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let mut bad = Vec::new();
        for &(name, r) in blocks {
            assert!(LAYER_ROWS.contains(&r), "{name}: no layer refs at R{r}");
            let case = Case::open(name);
            let refs = case.block(r);
            bad.extend(
                layers(&m, &case, r, &refs)
                    .into_iter()
                    .map(|b| format!("{} R{r} {b}", case.name)),
            );
        }
        assert!(bad.is_empty(), "layers differ:\n{}", bad.join("\n"));
    }

    /// One 40-layer sweep per attention mode, each where the mode is hardest: mode A with the window filling up
    /// inside the block (125 tokens, R 6: rows at positions 125 ..= 130 wrap the window), mode B (300 tokens, not
    /// `block_index_ok`: the compressor / indexer token by token) and mode C (1101 tokens, `block_index_ok`: on the
    /// block, top-k). All three on the wide tiles; `verify::tests::verify_matches_reference` runs the rows kernels (R <
    /// 5) of every mode end to end. Each sweep checks every layer's h3 / pre and slots 1-5 of every layer's
    /// cache bit for bit.
    #[test]
    fn layers_per_mode() {
        let cfg = crate::Config::from_dir(&crate::dspark::verify::tests::reduced_dir()).unwrap();
        assert!(!block_index_ok(&cfg, 300));
        assert!(block_index_ok(&cfg, 1101));
        check(&[("125-random", 6), ("300-random", 5), ("1101-random", 6)]);
    }

    /// Every case at every R with layer refs (`LAYER_ROWS`).
    #[test]
    #[ignore = "check-long: per-layer sweeps of every case and R, a localising diagnostic of verify_matches_reference"]
    fn layers_all() {
        let blocks: Vec<(&'static str, usize)> = CASES
            .iter()
            .flat_map(|&name| LAYER_ROWS.map(|r| (name, r)))
            .collect();
        check(&blocks);
    }
}
