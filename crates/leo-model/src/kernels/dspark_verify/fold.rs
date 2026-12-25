//! The small verify block's folded kernels (`kernels/leo/verify_fold`), one dispatch each in place of two, each output bit
//! for bit that of the kernels it replaces, each row bit for bit its own one-row call. A block of two rows takes all
//! three; one stream's block of three to five rows the last two.
//!
//! - [`FoldKernels::pair`]: the attention mix's `leo_verify_mix_final_parts` and the wq_a / wkv rows GEMV
//!   (`gemv_fp8_nb`): matrix threadgroups of one output row per simdgroup over all token rows, and one Sinkhorn
//!   threadgroup per token row. The normed rows go to memory only where a compressor or indexer reads them.
//! - [`FoldKernels::window_attention`]: `attn_pv_bq` and `o_merge_bq` after the separate scores: P·V stays in
//!   threadgroup memory, a chunk of [`pv_chunk`] key blocks at a time.
//! - [`FoldKernels::gate`]: the FFN mix's `leo_verify_mix_final_parts` and `v41_decode_moe_gate`. Up to [`WHOLE_ROWS`]
//!   rows the normed rows stay in threadgroup memory; of more, every lane makes the normed values that it reads.
//!
//! Decode's one-row counterparts are `leo_fold_attn_in`, `leo_fold_attn_pv_merge` and `leo_fold_ffn_gate`.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, TArg, ops};

use super::attn::{
    BqShape, CompressedParts, MixKernels, MixWeights, Posted, TPG, VerifyAttnKernels, attn_pv_spec,
    mix_final_spec, outs, threads, ti, v,
};
use super::ffn::{VerifyFfnKernels, gate_ks};
use super::proj::{PairDims, check_mxfp8, mx_inputs};
use crate::kernels::attn::AttnDims;
use crate::kernels::def::{KernelDef, Spec, kernel_file};
use crate::kernels::hc::HcDims;
use crate::load::Proj;

/// Whether a block of `rows` rows, of one stream or of several, takes the mix + pair fold, and the mix + gate fold: two
/// rows without the wide tiles.
pub(crate) fn folded(rows: usize, tiles: bool) -> bool {
    rows == 2 && !tiles
}

/// Whether one stream's block of `rows` rows takes the P·V + merge fold. The attention's kernels are the same with and
/// without the wide tiles.
pub(crate) fn window_folded(rows: usize) -> bool {
    (2..=5).contains(&rows)
}

/// Whether one stream's block of `rows` rows takes the mix + gate fold: as [`folded`], and three to five rows with or
/// without the wide tiles, which the gate does not have.
pub(crate) fn gate_folded(rows: usize, tiles: bool) -> bool {
    folded(rows, tiles) || (3..=5).contains(&rows)
}

/// The most rows that `leo_verify_fold_gate` can hold in threadgroup memory.
const WHOLE_ROWS: usize = 3;

/// The census helpers, then the folded mix's.
const MIX_HEADER: (&str, &str) = (
    "leo/verify_fold/verify_fold.h",
    concat!(
        include_str!("../../../../../kernels/omlx/headers/decode_helpers.h"),
        include_str!("../../../../../kernels/leo/verify_fold/verify_fold.h")
    ),
);

const PAIR: KernelDef = KernelDef {
    name: "leo_verify_fold_pair",
    inputs: &[
        "partial", "y", "norm_w", "scale", "base", "eps", "hc_eps", "wa", "sa", "wb", "sb",
    ],
    outputs: &["mix_out", "ya", "yb", "xn"],
    source: kernel_file!("leo/verify_fold/pair.metal"),
    header: Some(MIX_HEADER),
};

const PV_MERGE: KernelDef = KernelDef {
    name: "leo_verify_fold_pv_merge",
    inputs: &[
        "window_all",
        "pooled_all",
        "wi_all",
        "ci_all",
        "meta_all",
        "S_all",
        "BMAX_all",
        "sink",
        "cosv_all",
        "sinv_all",
    ],
    outputs: &["oq_all"],
    source: kernel_file!("leo/verify_fold/pv_merge.metal"),
    header: Some(kernel_file!("omlx/headers/decode_kv.h")),
};

const GATE: KernelDef = KernelDef {
    name: "leo_verify_fold_gate",
    inputs: &[
        "partial", "y", "norm_w", "scale", "base", "eps", "hc_eps", "w", "temp",
    ],
    outputs: &["mix_out", "scores", "xq"],
    source: kernel_file!("leo/verify_fold/gate.metal"),
    header: Some(MIX_HEADER),
};

const GATE_INLINE: KernelDef = KernelDef {
    name: "leo_verify_fold_gate_inline",
    source: kernel_file!("leo/verify_fold/gate_inline.metal"),
    ..GATE
};

/// `mix_final_parts`'s call with `matrix_tg` matrix threadgroups before one Sinkhorn threadgroup per row; its only
/// output so far the coefficients.
fn mix_fold_spec(d: &HcDims, rows: usize, matrix_tg: usize) -> Result<Spec> {
    let mut s = mix_final_spec(d, rows)?;
    s.template
        .extend([ti("NR", rows)?, ti("MATRIX_TG", matrix_tg)?]);
    s.grid = [threads((matrix_tg + rows) * TPG)?, 1, 1];
    s.outputs.truncate(1);
    Ok(s)
}

/// `leo_verify_fold_pair` for `rows` rows: `mix_final_parts`'s inputs, then wq_a [na, dim] and wkv [nb_rows, dim]
/// (MXFP8); outputs coef f32 [rows·mix] (parts layout), qa bf16 [rows·na], kv bf16 [rows·nb_rows], xn bf16 [rows, dim]
/// (`want_xn`) or [1] unwritten.
pub(crate) fn pair_spec(d: &HcDims, p: &PairDims, rows: usize, want_xn: bool) -> Result<Spec> {
    ensure!(
        p.k == d.dim && d.dim.is_multiple_of(256),
        "pair fold: a weight of width {} on rows of {}",
        p.k,
        d.dim
    );
    let matrix_tg = (p.na + p.nb_rows).div_ceil(TPG / 32);
    ensure!(
        matrix_tg * 1024 >= rows * d.dim,
        "pair fold: {matrix_tg} matrix threadgroups store xn, 1024 elements each, for {rows} rows"
    );
    let mut s = mix_fold_spec(d, rows, matrix_tg)?;
    s.inputs.extend(mx_inputs(p.na, p.k));
    s.inputs.extend(mx_inputs(p.nb_rows, p.k));
    s.template.extend([
        ti("NA", p.na)?,
        ti("NB_ROWS", p.nb_rows)?,
        ("WRITE_XN", TArg::Bool(want_xn)),
    ]);
    s.outputs.extend([
        v(&[rows * p.na], Dtype::BF16)?,
        v(&[rows * p.nb_rows], Dtype::BF16)?,
        if want_xn {
            v(&[rows, d.dim], Dtype::BF16)?
        } else {
            v(&[1], Dtype::BF16)?
        },
    ]);
    Ok(s)
}

/// The key blocks a [`FoldKernels::window_attention`] threadgroup holds at a time: the least of 4, 8 and 10 that takes
/// the longest query's `nbmax` at once, else 10 (the most that fit threadgroup memory). No bit depends on it.
pub(crate) fn pv_chunk(nbmax: usize) -> usize {
    [4, 8].into_iter().find(|&cb| nbmax <= cb).unwrap_or(10)
}

/// `leo_verify_fold_pv_merge`: `attn_pv_bq`'s inputs, then `o_merge_bq`'s sink f32 [heads], cos and sin f32
/// [rows, rope_dim / 2]; output oq f32 [rows·heads·head_dim].
pub(crate) fn pv_merge_spec(d: &AttnDims, s: &BqShape) -> Result<Spec> {
    let cb = pv_chunk(s.nbmax);
    let table = v(&[s.rows, d.rope_dim / 2], Dtype::F32)?;
    let mut spec = attn_pv_spec(d, s)?;
    spec.inputs
        .extend([v(&[d.heads], Dtype::F32)?, table.clone(), table]);
    spec.template.extend([ti("RD", d.rope_dim)?, ti("CB", cb)?]);
    spec.grid = [
        threads(d.heads / 8 * cb * 64)?,
        threads(d.head_dim / 32)?,
        threads(s.rows)?,
    ];
    spec.threadgroup = [threads(cb * 64)?, 1, 1];
    spec.outputs = vec![v(&[s.rows * d.heads * d.head_dim], Dtype::F32)?];
    Ok(spec)
}

/// `leo_verify_fold_gate` for `rows` rows, or `leo_verify_fold_gate_inline` above [`WHOLE_ROWS`], with the same call:
/// `mix_final_parts`'s inputs, then the gate weight bf16 [n_experts, dim] and temp f32 [1]; outputs coef f32 [rows·mix]
/// (parts layout), scores f32 [rows·n_experts], xq f32 [rows·dim].
pub(crate) fn gate_spec(d: &HcDims, n_experts: usize, rows: usize) -> Result<Spec> {
    ensure!(
        d.dim.is_multiple_of(256),
        "gate fold: dim {} is not a multiple of 256",
        d.dim
    );
    let ks = gate_ks(d.dim);
    let mut s = mix_fold_spec(d, rows, n_experts.div_ceil(TPG / 32 / ks))?;
    s.inputs
        .extend([v(&[n_experts, d.dim], Dtype::BF16)?, v(&[1], Dtype::F32)?]);
    s.template.extend([ti("NE", n_experts)?, ti("KS", ks)?]);
    s.outputs.extend([
        v(&[rows * n_experts], Dtype::F32)?,
        v(&[rows * d.dim], Dtype::F32)?,
    ]);
    Ok(s)
}

/// The attention mix and the wq_a / wkv pair of R rows.
pub(crate) struct MixedPair {
    /// The mix's coefficients: pre f32 [R, hc], post f32 [R, hc], comb f32 [R, hc·hc].
    pub coef: [Array; 3],
    /// The normed rows bf16 [R, dim], where asked for.
    pub x: Option<Array>,
    /// bf16 [R, q_lora].
    pub qa: Array,
    /// bf16 [R, head_dim].
    pub kv: Array,
}

/// The FFN mix and the MoE gate of R rows.
pub(crate) struct MixedGate {
    /// The mix's coefficients: pre f32 [R, hc], post f32 [R, hc], comb f32 [R, hc·hc].
    pub coef: [Array; 3],
    /// The residual bf16 [R, hc·dim].
    pub h: Array,
    /// f32 [R·n_experts].
    pub scores: Array,
    /// act_quant of the normed rows f32 [R·dim].
    pub xq: Array,
}

/// The folded kernels, on the constants of the kernels they replace.
pub(crate) struct FoldKernels {
    pair: MetalKernel,
    pv_merge: MetalKernel,
    gate: MetalKernel,
    gate_inline: MetalKernel,
}

impl FoldKernels {
    pub fn new() -> Result<Self> {
        Ok(Self {
            pair: PAIR.build()?,
            pv_merge: PV_MERGE.build()?,
            gate: GATE.build()?,
            gate_inline: GATE_INLINE.build()?,
        })
    }

    /// [`MixKernels::mix`] of the rows `res` without POST and [`ProjKernels::pair`](super::proj::ProjKernels::pair) of
    /// its xq; the normed rows with `want_x` only.
    #[allow(clippy::too_many_arguments)]
    pub fn pair(
        &self,
        mix: &MixKernels,
        res: &Array,
        pre: &Array,
        w: MixWeights<'_>,
        wq_a: &Proj,
        wkv: &Proj,
        want_x: bool,
    ) -> Result<MixedPair> {
        check_mxfp8("wq_a", wq_a)?;
        check_mxfp8("wkv", wkv)?;
        let d = &mix.dims;
        let p = PairDims {
            na: usize::try_from(wq_a.weight.shape()[0])?,
            nb_rows: usize::try_from(wkv.weight.shape()[0])?,
            k: d.dim,
        };
        let (rows, partial, _, xpre) = mix.partial(res, pre, &w, None)?;
        let mut inputs = mix.final_inputs(&partial, &xpre, &w).to_vec();
        inputs.extend([&wq_a.weight, &wq_a.scales, &wkv.weight, &wkv.scales]);
        let spec = pair_spec(d, &p, rows, want_x)?;
        let [coef, qa, kv, xn] = outs(&self.pair, spec.call(&self.pair, &inputs)?)?;
        let r = i32::try_from(rows)?;
        Ok(MixedPair {
            coef: mix.parts(&coef, rows)?,
            x: want_x.then_some(xn),
            qa: ops::reshape(&qa, &[r, -1])?,
            kv: ops::reshape(&kv, &[r, -1])?,
        })
    }

    /// [`VerifyAttnKernels::window_attention`] with P·V and the merge in one dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn window_attention(
        &self,
        attn: &VerifyAttnKernels,
        q: &Array,
        block: &Array,
        parts: Option<&CompressedParts>,
        sink: &Array,
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        let x = attn.window_scores(q, block, parts)?;
        let mut inputs = x.pv_inputs().to_vec();
        inputs.extend([sink, cos, sin]);
        let spec = pv_merge_spec(&attn.dims, &x.shape)?;
        let [oq] = outs(&self.pv_merge, spec.call(&self.pv_merge, &inputs)?)?;
        ops::reshape(&oq, &[i32::try_from(x.shape.rows)?, -1])
    }

    /// [`MixKernels::mix`] of the rows `res` with POST and [`VerifyFfnKernels::gate`] of its x on the gate weight
    /// `gate_w`.
    #[allow(clippy::too_many_arguments)]
    pub fn gate(
        &self,
        mix: &MixKernels,
        ffn: &VerifyFfnKernels,
        res: &Array,
        pre: &Array,
        w: MixWeights<'_>,
        posted: Posted<'_>,
        gate_w: &Array,
    ) -> Result<MixedGate> {
        let (rows, partial, h, xpre) = mix.partial(res, pre, &w, Some(posted))?;
        let mut inputs = mix.final_inputs(&partial, &xpre, &w).to_vec();
        inputs.extend([gate_w, &ffn.temp]);
        let spec = gate_spec(&mix.dims, usize::try_from(ffn.dims().n_experts)?, rows)?;
        let kernel = if rows > WHOLE_ROWS {
            &self.gate_inline
        } else {
            &self.gate
        };
        let [coef, scores, xq] = outs(kernel, spec.call(kernel, &inputs)?)?;
        Ok(MixedGate {
            coef: mix.parts(&coef, rows)?,
            h,
            scores,
            xq,
        })
    }
}

#[cfg(test)]
mod tests {
    //! Each fold against the kernels it replaces, on every output, bit for bit, at the row counts that take it; and each
    //! row alone: its bits do not depend on the other rows.

    use leo_mlx::test::gpu_lock;

    use super::*;
    use crate::kernels::attn::tests::{REDUCED_TP2, Rng, bf, floats, pooled_rows, window_rows};
    use crate::kernels::dspark_verify::attn::key_blocks;
    use crate::kernels::dspark_verify::attn::tests::{
        MixInputs, REDUCED, WINDOW, bf_array, bits, f32_array, indices,
    };
    use crate::kernels::dspark_verify::ffn::MoeWeights;
    use crate::kernels::dspark_verify::proj::ProjKernels;
    use crate::kernels::dspark_verify::proj::tests::rand_mx;
    use crate::kernels::ffn::FfnDims;
    use crate::kernels::ffn::tests::reduced_dims;

    const DIM: usize = REDUCED.dim;
    const HC: usize = REDUCED.hc;

    /// Elements 32 g .. 32 g + 32 of [`edge_row`] are the quantisation group g.
    const FLOOR_GROUP: usize = 7;

    /// A row of mean square one, so that its RMS norm is the row itself (where the norm weight is 1): a group whose
    /// largest value over 448 is a power of two (the act_quant range's end), a group below the 1e-4 floor, negative
    /// zeros, negative values that quantise to -0, one-value groups in every 1024-element chunk's last group and at the
    /// row's end, values on both sides of the borders between the gate's four parts, zeros elsewhere.
    fn edge_row() -> Vec<f32> {
        let mut x = vec![0.0f32; DIM];
        x[..5].copy_from_slice(&[56.0, -40.0, 16.0, -8.0, 0.0]);
        x[5..32].fill(-1e-6);
        x[40..64].fill(-0.0);
        for (i, v) in x[32 * FLOOR_GROUP..][..32].iter_mut().enumerate() {
            *v = bf(1e-5 * (i as f32 - 15.5));
        }
        for v in x[32 * FLOOR_GROUP + 32..][..32].iter_mut() {
            *v = 1e-30;
        }
        x[1023] = -4.0;
        for (i, at) in [
            1279, 1280, 2047, 2048, 2559, 2560, 3071, 3839, 3840, 4095, 4096, 5119,
        ]
        .into_iter()
        .enumerate()
        {
            x[at] = if i % 2 == 0 { 2.0 } else { -2.0 };
        }
        assert_eq!(
            x.iter()
                .filter(|v| v.abs() > 1.0)
                .map(|v| v * v)
                .sum::<f32>(),
            5120.0
        );
        x
    }

    fn cut(a: &Array, r: usize) -> Array {
        let s = a.shape();
        ops::slice(a, &[r as i32, 0], &[r as i32 + 1, s[1]], &[1, 1]).unwrap()
    }

    /// `x` with row `r` of its per-row inputs from `other`.
    fn with_row(x: &MixInputs, r: usize, other: &MixInputs) -> MixInputs {
        let pick = |a: &Array, b: &Array| {
            let rows = 0..a.shape()[0] as usize;
            let rows: Vec<Array> = rows.map(|i| cut(if i == r { b } else { a }, i)).collect();
            ops::concatenate(&rows.iter().collect::<Vec<_>>(), 0).unwrap()
        };
        MixInputs {
            res: pick(&x.res, &other.res),
            pre: pick(&x.pre, &other.pre),
            sub: pick(&x.sub, &other.sub),
            post: pick(&x.post, &other.post),
            comb: pick(&x.comb, &other.comb),
            hc_fn: x.hc_fn.clone(),
            scale: x.scale.clone(),
            base: x.base.clone(),
            norm: x.norm.clone(),
        }
    }

    /// Random inputs of `rows` rows, and the same with row `r` = [`edge_row`] at the norm's input, with and without POST:
    /// stream 0 alone is mixed (pre), and POST adds nothing to the residual (post 0, comb the identity).
    fn inputs(seed: u64, rows: usize, r: usize) -> (MixInputs, MixInputs) {
        let mut rng = Rng(seed);
        let mut x = MixInputs::new(&mut rng, rows);
        // norm weight 1 where the edge row has values, random elsewhere
        let edge = edge_row();
        let norm: Vec<f32> = edge
            .iter()
            .map(|&v| {
                if v == 0.0 {
                    bf(1.0 + 0.5 * rng.uniform())
                } else {
                    1.0
                }
            })
            .collect();
        x.norm = bf_array(&norm, &[DIM]);
        let mut e = MixInputs::new(&mut rng, rows);
        let mut res = floats(&e.res);
        res[r * HC * DIM..][..DIM].copy_from_slice(&edge);
        e.res = bf_array(&res, &[rows, HC * DIM]);
        let set = |a: &Array, w: usize, v: &[f32]| {
            let mut f = floats(a);
            f[r * w..][..w].copy_from_slice(v);
            f32_array(&f, &[rows, w])
        };
        e.pre = set(&e.pre, HC, &[1.0, 0.0, 0.0, 0.0]);
        e.post = set(&e.post, HC, &[0.0; HC]);
        let one: Vec<f32> = (0..HC * HC)
            .map(|i| f32::from(u8::from(i % (HC + 1) == 0)))
            .collect();
        e.comb = set(&e.comb, HC * HC, &one);
        let e = with_row(&x, r, &e);
        (x, e)
    }

    fn same(what: &str, got: &Array, want: &Array) {
        assert_eq!(
            (got.shape(), got.dtype()),
            (want.shape(), want.dtype()),
            "{what}"
        );
        let (g, w) = (bits(got), bits(want));
        let n = g.iter().zip(&w).filter(|(a, b)| a != b).count();
        assert!(n == 0, "{what}: {n} of {} elements differ", g.len());
    }

    /// The rows of a [rows, ..] or flat [rows · n] array.
    fn row_bits(a: &Array, rows: usize) -> Vec<Vec<u32>> {
        let b = bits(a);
        b.chunks(b.len() / rows).map(<[u32]>::to_vec).collect()
    }

    /// Row `r` differs between the outputs `a` and `b` in every one, the other rows in none.
    fn only_row_differs(what: &str, a: &[&Array], b: &[&Array], rows: usize, r: usize) {
        for (n, (a, b)) in a.iter().zip(b).enumerate() {
            let (a, b) = (row_bits(a, rows), row_bits(b, rows));
            for i in 0..rows {
                assert_eq!(a[i] != b[i], i == r, "{what} row {r}, output {n}: row {i}");
            }
        }
    }

    fn live(what: &str, a: &Array) {
        let v = floats(a);
        assert!(v.iter().all(|x| x.is_finite()), "{what}: not finite");
        let n = v.iter().filter(|x| **x != 0.0).count();
        assert!(n * 2 > v.len(), "{what}: {n} of {} nonzero", v.len());
    }

    /// The edge row reaches act_quant as built: the range's end, the floor, negative zeros.
    fn check_edges(xq: &Array, r: usize) {
        let v = floats(xq);
        let v = &v[r * DIM..][..DIM];
        assert_eq!(v[0], 56.0, "the range's end is kept");
        assert!(
            v[5..32].iter().all(|x| *x == 0.0 && x.is_sign_negative()),
            "negative underflow"
        );
        assert!(
            v[40..64]
                .iter()
                .all(|x| x.to_bits() == (-0.0f32).to_bits() || *x == 0.0)
        );
        let floor = &v[32 * FLOOR_GROUP..][..32];
        assert!(
            floor.iter().any(|x| *x != 0.0 && x.abs() < 1e-4),
            "below the floor"
        );
    }

    #[test]
    fn pair_matches_mix_then_pair() {
        const R: usize = 2;
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let (mix, proj) = (
            MixKernels::new(REDUCED).unwrap(),
            ProjKernels::new(d).unwrap(),
        );
        let k = FoldKernels::new().unwrap();
        let mut rng = Rng(0x5eed_f001);
        let (wq_a, wkv) = (
            rand_mx(&mut rng, d.q_lora, d.dim),
            rand_mx(&mut rng, d.head_dim, d.dim),
        );
        let run = |x: &MixInputs, want_x: bool| {
            k.pair(&mix, &x.res, &x.pre, x.weights(), &wq_a, &wkv, want_x)
                .unwrap()
        };
        for r in 0..R {
            let (random, edge) = inputs(0x5eed_f002 + r as u64, R, r);
            for (what, x) in [("random", &random), ("edge", &edge)] {
                let m = mix.mix(&x.res, &x.pre, x.weights(), None).unwrap();
                let (qa, kv) = proj.pair(&m.xq, &wq_a, &wkv, false).unwrap();
                if what == "edge" {
                    check_edges(&m.xq, r);
                }
                for want_x in [false, true] {
                    let what = format!("{what} row {r} xn {want_x}");
                    let got = run(x, want_x);
                    let [pre, post, comb] = &got.coef;
                    for (name, g, w) in [
                        ("pre", pre, &m.pre),
                        ("post", post, &m.post),
                        ("comb", comb, &m.comb),
                        ("qa", &got.qa, &qa),
                        ("kv", &got.kv, &kv),
                    ] {
                        same(&format!("{what} {name}"), g, w);
                        live(&format!("{what} {name}"), g);
                    }
                    assert_eq!(got.x.is_some(), want_x);
                    if let Some(xn) = &got.x {
                        same(&format!("{what} xn"), xn, &m.x);
                    }
                }
            }
            // the other row keeps its bits when row r changes, which changes row r's
            let (a, b) = (run(&random, true), run(&edge, true));
            let all = |p: &MixedPair| {
                let [pre, post, comb] = p.coef.clone();
                [
                    pre,
                    post,
                    comb,
                    p.qa.clone(),
                    p.kv.clone(),
                    p.x.clone().unwrap(),
                ]
            };
            let (a, b) = (all(&a), all(&b));
            only_row_differs("pair", &a.each_ref(), &b.each_ref(), R, r);
        }
    }

    #[test]
    fn gate_matches_mix_then_gate_at_2_rows() {
        gate_matches_mix_then_gate(2);
    }

    #[test]
    fn gate_matches_mix_then_gate_at_3_rows() {
        gate_matches_mix_then_gate(3);
    }

    #[test]
    fn gate_matches_mix_then_gate_at_4_rows() {
        gate_matches_mix_then_gate(4);
    }

    #[test]
    fn gate_matches_mix_then_gate_at_5_rows() {
        gate_matches_mix_then_gate(5);
    }

    fn gate_matches_mix_then_gate(rows: usize) {
        let _g = gpu_lock();
        // the served model's experts (the reduced model has 16)
        let ne = 384;
        let dims = FfnDims {
            n_experts: ne as i32,
            ..reduced_dims()
        };
        let mix = MixKernels::new(REDUCED).unwrap();
        let ffn = VerifyFfnKernels::new(dims).unwrap();
        let k = FoldKernels::new().unwrap();
        let mut rng = Rng(0x5eed_f011);
        // logits from about 1e-3 to 1e3: every branch of the softplus
        let w: Vec<f32> = (0..ne)
            .flat_map(|e| {
                let scale = [1e-5, 1e-2, 0.1, 0.5, 20.0][e % 5];
                rng.uniforms(DIM, scale)
                    .into_iter()
                    .map(bf)
                    .collect::<Vec<_>>()
            })
            .collect();
        let gate_w = bf_array(&w, &[ne, DIM]);
        // the gate reads the gate weight only
        let none = Array::from_slice(&[0.0f32], &[1]);
        let mx = super::super::ffn::MxRef {
            weight: &none,
            scales: &none,
        };
        let moe = MoeWeights {
            gate_w: &gate_w,
            gate_bias: &none,
            w1: mx,
            w3: mx,
            w2: mx,
            sw1: mx,
            sw3: mx,
            sw2: mx,
        };
        let run = |x: &MixInputs| {
            k.gate(&mix, &ffn, &x.res, &x.pre, x.weights(), x.posted(), &gate_w)
                .unwrap()
        };
        for r in 0..rows {
            let (random, edge) = inputs(0x5eed_f012 + r as u64, rows, r);
            for (what, x) in [("random", &random), ("edge", &edge)] {
                let what = format!("{what} row {r}");
                let m = mix
                    .mix(&x.res, &x.pre, x.weights(), Some(x.posted()))
                    .unwrap();
                let (scores, xq) = ffn.gate(&m.x, &moe).unwrap();
                same(
                    &format!("{what} census xq"),
                    &ops::reshape(&m.xq, &[-1]).unwrap(),
                    &xq,
                );
                if what.starts_with("edge") {
                    check_edges(&xq, r);
                }
                let got = run(x);
                let [pre, post, comb] = &got.coef;
                for (name, g, w) in [
                    ("pre", pre, &m.pre),
                    ("post", post, &m.post),
                    ("comb", comb, &m.comb),
                    ("h", &got.h, &m.h),
                    ("scores", &got.scores, &scores),
                    ("xq", &got.xq, &xq),
                ] {
                    same(&format!("{what} {name}"), g, w);
                }
                live(&what, &got.scores);
                for row in floats(&scores).chunks(ne) {
                    let sp = |f: &dyn Fn(f32) -> bool| row.iter().filter(|s| f(**s * **s)).count();
                    let (high, low) = (sp(&|v| v > 20.0), sp(&|v| v < 0.99e-4));
                    let mid = sp(&|v| (1.01e-4..20.0).contains(&v));
                    assert!(high > 0 && low > 0 && mid > 0, "{what}: {high} {mid} {low}");
                }
            }
            let (a, b) = (run(&random), run(&edge));
            let all = |p: &MixedGate| {
                let [pre, post, comb] = p.coef.clone();
                [pre, post, comb, p.h.clone(), p.scores.clone(), p.xq.clone()]
            };
            let (a, b) = (all(&a), all(&b));
            only_row_differs("gate", &a.each_ref(), &b.each_ref(), rows, r);
        }
    }

    #[test]
    fn pv_chunks() {
        let cb: Vec<usize> = [1, 2, 4, 5, 8, 9, 10, 11, 20].map(pv_chunk).to_vec();
        assert_eq!(cb, [4, 4, 4, 8, 8, 10, 10, 10, 10]);
        // the served blocks: window only, and the window with the indexer's top 512
        assert_eq!(key_blocks(WINDOW, 0), 2);
        assert_eq!(key_blocks(WINDOW, 512), 10);
    }

    /// The compressed parts of the queries: none, one pooled array (rows, indices per query), or per query its own, the
    /// first of the list.
    #[derive(Clone, Copy, Debug)]
    enum Part {
        Window,
        Block(usize, usize),
        Tokens([(usize, usize); 5]),
    }

    #[test]
    fn pv_merge_matches_pv_then_merge_at_2_rows() {
        pv_merge_matches_pv_then_merge(2);
    }

    #[test]
    fn pv_merge_matches_pv_then_merge_at_3_rows() {
        pv_merge_matches_pv_then_merge(3);
    }

    #[test]
    fn pv_merge_matches_pv_then_merge_at_4_rows() {
        pv_merge_matches_pv_then_merge(4);
    }

    #[test]
    fn pv_merge_matches_pv_then_merge_at_5_rows() {
        pv_merge_matches_pv_then_merge(5);
    }

    fn pv_merge_matches_pv_then_merge(rows: usize) {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let (hd, half, prow) = (d.heads * d.head_dim, d.rope_dim / 2, d.pooled_row() as i32);
        let attn = VerifyAttnKernels::new(d, REDUCED, WINDOW).unwrap();
        let k = FoldKernels::new().unwrap();
        // (the part, the queries' key blocks, the chunk)
        let cases = [
            (Part::Window, [2; 5], 4),
            (Part::Block(7, 6), [3; 5], 4),
            (
                Part::Tokens([(5, 70), (0, 3), (0, 0), (7, 6), (90, 128)]),
                [4, 3, 2, 3, 4],
                4,
            ),
            (
                Part::Tokens([(0, 0), (0, 5), (9, 0), (3, 64), (70, 65)]),
                [2, 3, 2, 3, 4],
                4,
            ),
            (Part::Block(200, 180), [5; 5], 8),
            (
                Part::Tokens([(9, 0), (400, 384), (5, 70), (200, 180), (40, 37)]),
                [2, 8, 4, 5, 3],
                8,
            ),
            (Part::Block(700, 512), [10; 5], 10),
            (
                Part::Tokens([(600, 512), (40, 37), (700, 600), (9, 0), (400, 384)]),
                [10, 3, 12, 2, 8],
                10,
            ),
            (
                Part::Tokens([(300, 450), (700, 600), (0, 3), (500, 513), (30, 20)]),
                [10, 12, 3, 11, 3],
                10,
            ),
        ];
        for (c, (part, nbs, cb)) in cases.into_iter().enumerate() {
            let rng = &mut Rng(0x5eed_f020 + c as u64);
            // queries with flat scores and with peaked ones
            let q: Vec<f32> = [0.3, 4.0]
                .into_iter()
                .cycle()
                .take(rows)
                .flat_map(|s| rng.uniforms(hd, s))
                .map(bf)
                .collect();
            // two sinks that take all of a head's weight, or none
            let mut sink = rng.uniforms(d.heads, 2.0);
            (sink[3], sink[d.heads - 1]) = (90.0, -90.0);
            let sink = f32_array(&sink, &[d.heads]);
            let t = rng.uniforms(rows * half, 3.0);
            let table = |f: fn(f32) -> f32, t: &[f32]| {
                f32_array(&t.iter().map(|x| f(*x)).collect::<Vec<_>>(), &[rows, half])
            };
            let (wb, _) = window_rows(rng, &d, WINDOW + rows);
            let shape = [1, (WINDOW + rows) as i32, d.window_row() as i32];
            let block = Array::from_slice(&wb, &shape);
            // per query (its pooled rows, its indices, with unset and out-of-range ones)
            let mut token = |(n, cs): (usize, usize)| {
                let p = Array::from_slice(&pooled_rows(rng, &d, n).0, &[1, n as i32, prow]);
                (p, indices(rng, cs, n), cs)
            };
            let ci = |v: &[i32], rows: usize| {
                Array::from_slice(v, &[1, rows as i32, (v.len() / rows) as i32])
            };
            // the parts, and the same with other indices for one query
            let build = |tok: &[(Array, Vec<i32>, usize)]| match part {
                Part::Window => None,
                Part::Block(..) => {
                    let v: Vec<i32> = tok.iter().flat_map(|t| t.1.clone()).collect();
                    Some(CompressedParts::block(&tok[0].0, &ci(&v, rows), rows).unwrap())
                }
                Part::Tokens(_) => {
                    let i: Vec<Array> = tok.iter().map(|t| ci(&t.1, 1)).collect();
                    let refs: Vec<_> = tok.iter().zip(&i).map(|(t, i)| (&t.0, i)).collect();
                    Some(CompressedParts::per_token(&refs).unwrap())
                }
            };
            let tok: Vec<(Array, Vec<i32>, usize)> = match part {
                Part::Window => vec![],
                Part::Block(n, cs) => (0..rows).map(|_| token((n, cs))).collect(),
                Part::Tokens(t) => t[..rows].iter().copied().map(&mut token).collect(),
            };
            let run = |q: &[f32], t: &[f32], tok: &[(Array, Vec<i32>, usize)]| {
                let (q, cos, sin) = (
                    bf_array(q, &[rows, hd]),
                    table(f32::cos, t),
                    table(f32::sin, t),
                );
                let parts = build(tok);
                let parts = parts.as_ref();
                let shape = attn.window_scores(&q, &block, parts).unwrap().shape;
                let most = nbs[..rows].iter().copied().max().unwrap();
                assert_eq!((shape.nbmax, pv_chunk(shape.nbmax)), (most, cb));
                let want = attn
                    .window_attention(&q, &block, parts, &sink, &cos, &sin)
                    .unwrap();
                let got = k
                    .window_attention(&attn, &q, &block, parts, &sink, &cos, &sin)
                    .unwrap();
                same(&format!("{part:?}"), &got, &want);
                live(&format!("{part:?}"), &got);
                got
            };
            if let Part::Tokens(t) = part {
                assert_eq!(t.map(|(_, cs)| key_blocks(WINDOW, cs)), nbs);
            }
            let base = run(&q, &t, &tok);
            for r in 0..rows {
                // row r's q, RoPE row and indices changed
                let (mut q2, mut t2, mut tok2) = (q.clone(), t.clone(), tok.clone());
                q2[r * hd..][..hd].reverse();
                t2[r * half..][..half].reverse();
                if let Some(t) = tok2.get_mut(r) {
                    t.1.reverse();
                }
                let other = run(&q2, &t2, &tok2);
                only_row_differs(&format!("{part:?}"), &[&base], &[&other], rows, r);
            }
        }
    }

    /// Which blocks take which fold: only one stream's gate and window attention at three to five rows.
    #[test]
    fn folded_blocks() {
        for rows in 1..=32 {
            for tiles in [false, true] {
                let what = format!("{rows} rows, tiles {tiles}");
                assert_eq!(folded(rows, tiles), rows == 2 && !tiles, "{what}");
                let few = [3, 4, 5].contains(&rows);
                assert_eq!(
                    gate_folded(rows, tiles),
                    few || rows == 2 && !tiles,
                    "{what}"
                );
            }
            assert_eq!(window_folded(rows), (2..=5).contains(&rows), "{rows} rows");
        }
    }

    /// The grids of a block on this rank's dims.
    #[test]
    fn grids() {
        const R: usize = 2;
        let (h, d) = (REDUCED, REDUCED_TP2);
        let p = PairDims::pair(&d);
        let s = pair_spec(&h, &p, R, true).unwrap();
        assert_eq!((s.grid, s.threadgroup), ([58 * 1024, 1, 1], [1024, 1, 1]));
        assert_eq!(s.outputs[3], (vec![2, 5120], Dtype::BF16));
        assert_eq!(
            pair_spec(&h, &p, R, false).unwrap().outputs[3],
            (vec![1], Dtype::BF16)
        );
        for rows in 2..=5 {
            let s = gate_spec(&h, 384, rows).unwrap();
            let grid = [(48 + rows as u32) * 1024, 1, 1];
            assert_eq!((s.grid, s.threadgroup), (grid, [1024, 1, 1]), "{rows} rows");
        }
        for (rows, cs, cb) in [(2, 0, 4), (3, 384, 8), (5, 512, 10)] {
            let shape = BqShape {
                rows,
                window: WINDOW,
                pooled: cs,
                cmax: cs,
                nbmax: key_blocks(WINDOW, cs),
                windows: crate::kernels::dspark_verify::attn::Windows::Block,
            };
            let s = pv_merge_spec(&d, &shape).unwrap();
            let heads = d.heads as u32 / 8;
            assert_eq!(s.grid, [heads * cb * 64, 16, rows as u32]);
            assert_eq!(s.threadgroup, [cb * 64, 1, 1]);
        }
    }
}
