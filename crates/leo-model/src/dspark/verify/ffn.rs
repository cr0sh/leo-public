//! The verify block's FFN sublayer, the reference runtime's `verify_block` (with
//! `fused = False`): the ffn-side mix with POST (`mix(blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac)`), oMLX's
//! `fused_decode_moe_nb` on the normed rows (`mma = tiles`), `comm.sum_partial` of this rank's [R, dim] partial (R
//! messages), and `hc_post_b`. The sums are unfused for every R (the fused verify sums for R < `TILE_ROWS` are speed
//! only). Two rows without the tiles, and three to five rows of one stream, take the mix's end and the MoE gate in one
//! dispatch ([`FoldKernels::gate`](crate::kernels::dspark_verify::fold::FoldKernels::gate)).

use anyhow::Result;
use leo_mlx::{ops, tap};
use leo_tp::Collective;

use super::{AttnOut, Rows};
use crate::Model;
use crate::kernels::dspark_verify::VerifyKernels;
use crate::kernels::dspark_verify::attn::{MixWeights, Posted};
use crate::kernels::dspark_verify::ffn::{MoeOn, MoeWeights};
use crate::kernels::dspark_verify::fold::{MixedGate, folded, gate_folded};
use crate::kernels::dspark_verify::native::Projections;
use crate::load::FfnWeights;

/// Layer `l`'s FFN sublayer: `rows` the layer's input rows (h bf16 [R, hc · dim]: the FFN mix's residual) and `a`
/// the attention sublayer's output -> the rows after the layer (h3 bf16 [R, hc · dim], the next layer's pre f32
/// [R, hc]). The rows may be several streams'. `path`: the block's (`tiles` or not, or on the tensor unit).
pub(crate) fn ffn_block<'a>(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    rows: &Rows,
    a: &AttnOut,
    comm: &dyn Collective,
    path: impl Into<Projections<'a>>,
) -> Result<Rows> {
    let moe = MoeOn::of(rows.h.shape()[0], path.into());
    ffn_block_on(m, k, l, rows, a, comm, moe)
}

/// [`ffn_block`] with the MoE on the kernels `moe`.
pub(crate) fn ffn_block_on<'a>(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    rows: &Rows,
    a: &AttnOut,
    comm: &dyn Collective,
    moe: impl Into<MoeOn<'a>>,
) -> Result<Rows> {
    let moe = moe.into();
    let fold = folded(usize::try_from(rows.h.shape()[0])?, moe.tiles());
    ffn_sublayer_in(k, &m.layers[l].ffn, rows, a, comm, moe, fold, Some(l))
}

/// [`ffn_block`] of one stream's block, with the same bits: it folds the gate at more row counts ([`gate_folded`]).
pub(crate) fn ffn_block_one(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    rows: &Rows,
    a: &AttnOut,
    comm: &dyn Collective,
    tiles: bool,
) -> Result<Rows> {
    let path = Projections::from(tiles);
    #[cfg(test)]
    let path = k.solo(path);
    let r = rows.h.shape()[0];
    let fold = gate_folded(usize::try_from(r)?, path.tiles());
    let moe = MoeOn::of(r, path);
    ffn_sublayer_in(k, &m.layers[l].ffn, rows, a, comm, moe, fold, Some(l))
}

/// [`ffn_block_one`] on one layer's weights.
#[cfg(test)]
pub(crate) fn ffn_sublayer(
    k: &VerifyKernels,
    w: &FfnWeights,
    rows: &Rows,
    a: &AttnOut,
    comm: &dyn Collective,
    tiles: bool,
) -> Result<Rows> {
    let r = rows.h.shape()[0];
    let fold = gate_folded(usize::try_from(r)?, tiles);
    let moe = MoeOn::of(r, tiles.into());
    ffn_sublayer_in(k, w, rows, a, comm, moe, fold, None)
}

/// The sublayer, with the mix's end and the gate in one dispatch where `fold`.
#[allow(clippy::too_many_arguments)]
fn ffn_sublayer_in(
    k: &VerifyKernels,
    w: &FfnWeights,
    rows: &Rows,
    a: &AttnOut,
    comm: &dyn Collective,
    moe_on: MoeOn<'_>,
    fold: bool,
    layer: Option<usize>,
) -> Result<Rows> {
    let (mix, ffn, moe) = (&k.attn.mix, &k.ffn, MoeWeights::of(w));
    let r = rows.h.shape()[0];
    let mw = MixWeights {
        hc_fn: &w.hc_ffn_fn,
        hc_scale: &w.hc_ffn_scale,
        hc_base: &w.hc_ffn_base,
        norm: &w.ffn_norm,
    };
    let posted = Posted {
        sub: &a.a,
        post: &a.post,
        comb: &a.comb,
    };
    tap::role("ffn mix");
    let g = if fold {
        k.fold
            .gate(mix, ffn, &rows.h, &a.pre, mw, posted, moe.gate_w)?
    } else {
        let mx = mix.mix(&rows.h, &a.pre, mw, Some(posted))?;
        tap::role("moe");
        let (scores, xq) = ffn.gate(&mx.x, &moe)?;
        MixedGate {
            coef: [mx.pre, mx.post, mx.comb],
            h: mx.h,
            scores,
            xq,
        }
    };
    tap::role("moe");
    let (f, idx) = ffn.moe_on(&g.scores, &g.xq, &moe, moe_on)?;
    // a handle on the router's lazy output: no node, no eval (read after the cycle's host read)
    if let Some(layer) = layer
        && crate::verify_traffic::armed()
    {
        crate::verify_traffic::record(layer, moe_on.into(), &idx);
    }
    if let Some(layer) = layer
        && crate::route_trace::enabled()
    {
        crate::route_trace::record(crate::route_trace::RouteRec {
            layer,
            rows: r as usize,
            idx,
        });
    }
    tap::role("ffn sum");
    let f = comm.sum_partial(&f)?;
    tap::role("hc_post");
    let [pre, post, comb] = g.coef;
    let h3 = ffn.hc_post(&f, &g.h, &post, &comb)?;
    let d = ffn.dims();
    Ok(Rows {
        h: ops::reshape(&h3, &[r, d.hc * d.dim])?,
        pre,
    })
}

#[cfg(test)]
mod tests {
    //! The bundle records only each layer's h3 / pre, not the attention output, so the per-layer and end-to-end
    //! references (`attn` and the verify tests) check this sublayer together with the attention. Here it is checked
    //! alone against the decode FFN path, row by row, on one real layer and synthetic attention outputs: the
    //! fused ffn-side `mix_partial_b` consumer then the decode `ffn_stage` (fold gate, fold up, `_DOWN` / `hc_post`
    //! window pair), each under `Identity`. The verify rows of a block of R < TILE_ROWS
    //! rows are the decode rows bit for bit (the d1 guarantee, with the sums unfused here and fused in decode);
    //! from TILE_ROWS the shared expert runs on the tiles, so h3 is only close while pre stays bitwise.
    use super::*;
    use crate::decode::ffn::{Ffn, FfnWeights as DecodeFfnWeights, ffn_stage};
    use crate::dspark::verify::tests::{assert_bits, model};
    use crate::kernels::attn::tests::{floats, rel_l2};
    use crate::kernels::dspark_verify::{TILE_ROWS, tiles};
    use crate::kernels::ffn::tests::{Rng, bf16, reduced_dims};
    use crate::kernels::ffn::{FfnDims, Mx};
    use crate::kernels::hc::{HcDims, HcKernels};
    use crate::load::Proj;
    use leo_mlx::{Array, Dtype};
    use leo_tp::Identity;

    /// The reduced model's hyper-connection dims (tp2-random, rank 1 of 2).
    const HC: HcDims = HcDims {
        hc: 4,
        dim: 5120,
        sinkhorn_iters: 20,
        norm_eps: 1e-20,
        hc_eps: 1e-6,
    };

    fn mx(p: &Proj) -> Mx {
        Mx {
            weight: p.weight.clone(),
            scales: p.scales.clone(),
        }
    }

    /// The decode stage's view of the same layer weights.
    fn decode_weights(w: &FfnWeights, d: &FfnDims) -> DecodeFfnWeights {
        let dw = DecodeFfnWeights {
            ffn_norm: w.ffn_norm.clone(),
            hc_ffn_scale: w.hc_ffn_scale.clone(),
            hc_ffn_base: w.hc_ffn_base.clone(),
            gate_weight: w.gate_weight.clone(),
            gate_bias: w.gate_bias.clone(),
            experts_w1: mx(&w.experts_w1),
            experts_w3: mx(&w.experts_w3),
            experts_w2: mx(&w.experts_w2),
            shared_experts_w1: mx(&w.shared_experts_w1),
            shared_experts_w3: mx(&w.shared_experts_w3),
            shared_experts_w2: mx(&w.shared_experts_w2),
        };
        dw.check(d).unwrap();
        dw
    }

    /// Positive weights that sum to about `total` per row of `n` (as the sinkhorn / sigmoid coefficients are).
    fn coefs(r: &mut Rng, rows: i32, n: i32, total: f32) -> Array {
        let v: Vec<f32> = (0..rows * n)
            .map(|_| (0.5 + 0.5 * r.f32()) * 2.0 * total / n as f32)
            .collect();
        Array::from_slice(&v, &[rows, n])
    }

    fn row(a: &Array, j: i32) -> Array {
        let s = a.shape();
        ops::slice(a, &[j, 0], &[j + 1, s[1]], &[1, 1]).unwrap()
    }

    #[test]
    fn sublayer_matches_decode_rows() {
        let _gpu = leo_mlx::test::gpu_lock();
        let m = model();
        let d = reduced_dims();
        let (hc, dim) = (d.hc, d.dim);
        // the reduced dims are the loaded model's
        assert_eq!(
            (hc as usize, dim as usize, d.inter as usize, d.norm_eps),
            (
                m.cfg.hc_mult(),
                m.cfg.dim(),
                m.cfg.moe_inter_local(m.size),
                m.cfg.norm_eps()
            )
        );
        assert_eq!(
            (HC.hc, HC.dim, HC.norm_eps),
            (hc as usize, dim as usize, d.norm_eps)
        );
        let k = VerifyKernels::new(&m.cfg, m.size).unwrap();
        let (mix, ffn) = (&k.attn.mix, &k.ffn);
        let hck = HcKernels::new(HC).unwrap();
        let dec = Ffn::new(d.clone()).unwrap();
        let comm = Identity::new(1, 2);
        let mut rng = Rng::new(41);
        for (l, rs) in [(3usize, &[1, 2, 3, 4, 5, 6][..]), (20, &[4][..])] {
            let w = &m.layers[l].ffn;
            let dw = decode_weights(w, &d);
            for &r in rs {
                let rows = Rows {
                    h: bf16(&rng.f32s((r * hc * dim) as usize, 1.0), &[r, hc * dim]),
                    pre: coefs(&mut rng, r, hc, 1.0),
                };
                let a = AttnOut {
                    a: bf16(&rng.f32s((r * dim) as usize, 0.5), &[r, dim]),
                    pre: coefs(&mut rng, r, hc, 1.0),
                    post: coefs(&mut rng, r, hc, 2.0),
                    comb: coefs(&mut rng, r, hc * hc, hc as f32),
                };
                let use_tiles = tiles(r as usize);
                let out = ffn_sublayer(&k, w, &rows, &a, &comm, use_tiles).unwrap();
                let again = ffn_sublayer(&k, w, &rows, &a, &comm, use_tiles).unwrap();
                let what = format!("layer {l} R {r}");
                assert_eq!(out.h.shape(), [r, hc * dim], "{what}");
                assert_eq!(out.pre.shape(), [r, hc], "{what}");
                assert_bits(&format!("{what} rerun h"), &out.h, &again.h);
                let mut want_h = Vec::new();
                for j in 0..r {
                    let (partial, h2, xpre) = hck
                        .consume_attn_partial(
                            &comm.window(),
                            &row(&rows.h, j),
                            &w.hc_ffn_fn,
                            &row(&a.a, j),
                            &row(&a.pre, j),
                            &row(&a.post, j),
                            &row(&a.comb, j),
                        )
                        .unwrap();
                    let want = ffn_stage(&dec, &dw, &partial, &xpre, &h2, &comm).unwrap();
                    assert_bits(
                        &format!("{what} row {j} pre"),
                        &ops::reshape(&row(&out.pre, j), &[hc]).unwrap(),
                        &want.pre,
                    );
                    let want_row = ops::reshape(&want.h, &[1, hc * dim]).unwrap();
                    if (r as usize) < TILE_ROWS {
                        assert_bits(&format!("{what} row {j} h3"), &row(&out.h, j), &want_row);
                    }
                    want_h.push(want_row);
                }
                let want_h = ops::concatenate(&want_h.iter().collect::<Vec<_>>(), 0).unwrap();
                let (got, want) = (floats(&out.h), floats(&want_h));
                assert!(got.iter().all(|v| v.is_finite()), "{what}: h3 not finite");
                if r as usize >= TILE_ROWS {
                    // the tiles may change the MoE partial (fp32 sums in another order; on the reduced model's
                    // weights they happen not to) and hc_post's bf16 rounding may hide it: report, do not assert
                    let x = mix
                        .mix(
                            &rows.h,
                            &a.pre,
                            MixWeights {
                                hc_fn: &w.hc_ffn_fn,
                                hc_scale: &w.hc_ffn_scale,
                                hc_base: &w.hc_ffn_base,
                                norm: &w.ffn_norm,
                            },
                            Some(Posted {
                                sub: &a.a,
                                post: &a.post,
                                comb: &a.comb,
                            }),
                        )
                        .unwrap()
                        .x;
                    let mw = MoeWeights::of(w);
                    let (ft, fr) = (
                        floats(&ffn.moe(&x, &mw, true).unwrap()),
                        floats(&ffn.moe(&x, &mw, false).unwrap()),
                    );
                    let f_diff = ft.iter().zip(&fr).filter(|(a, b)| a != b).count();
                    let e = rel_l2(&got, &want);
                    assert!(e < 1e-2, "{what}: tiles h3 vs decode rel l2 {e}");
                    let h_diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                    println!(
                        "{what}: tiles vs rows: MoE partial {f_diff} of {} differ (rel l2 {:.3e}); h3 vs decode \
                         {h_diff} of {} differ (rel l2 {e:.3e})",
                        ft.len(),
                        rel_l2(&ft, &fr),
                        got.len()
                    );
                }
                assert_eq!(out.h.dtype(), Dtype::BF16);
            }
        }
    }
}
