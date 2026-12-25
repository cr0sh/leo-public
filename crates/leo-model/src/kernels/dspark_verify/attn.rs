//! Verify mix and attention kernels, called as the reference's `ref:fold/verify.py` and oMLX's `decode_fused` call
//! them:
//!
//! - [`MixKernels`]: `mix_partial_b` for B rows (grid.y), then either `leo_verify_mix_final_parts` (verify.py:37-107:
//!   the coefficients stored [pre of every row | post | comb]; [`MixKernels::mix`]) or oMLX's `mix_final_b`
//!   (`decode_fused.mix_nb`, row-major [B, mix]; [`MixKernels::mix_nb`], the draft stages' mix).
//! - [`VerifyAttnKernels::attn_mid`]: `attn_mid_b` (`decode_fused.attn_mid_nb`).
//! - [`VerifyAttnKernels::window_attention`]: the R-query attention `attn_scores_bq` / `attn_pv_bq` / `o_merge_bq`
//!   (verify.py:110-176): query j reads rows j + 1 .. j + window of the block in place (`WSTRIDE` = one row), the
//!   compressed part as `window_attention_bq` builds it ([`CompressedParts`]).
//! - [`VerifyAttnKernels::seq_attention`]: the same three kernels for a batched decode step's B queries of B sequences,
//!   each over its own (window + 1)-row window and wi (`WSTRIDE` = window + 1 rows, `WIS` = window) and its own
//!   compressed rows ([`CompressedParts::per_token`]): each row bit for bit decode's split attention alone.
//! - [`VerifyAttnKernels::ragged_attention`]: a ragged verify's queries of several streams in one call, each over its
//!   own stream's block: the same three kernels on the joined blocks, or from [`MQ_MIN_ROWS`] rows Leo's multi-query
//!   kernels ([`MqAttn`]), both bit for bit each stream's own window attention.
//! - [`cos_sin_rows`]: the R-row RoPE table (verify.py `_cos_sin_rows`: one range of positions).
//!
//! Every call's setup comes from a pure `*_spec` function that the tests compare with every recorded call of
//! `kernels/manifest-dspark.json`; every call checks its inputs against it.

use anyhow::{Result, bail, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, TArg, ops};

use super::Pin;
use super::native::{Attended, NativeProj};
use crate::decode::rope::Rope;
use crate::kernels::attn::{AttnDims, scalep_value};
use crate::kernels::def::{KernelDef, Spec, kernel_file};
use crate::kernels::hc::{HcDims, MIX_PARTIAL};
use crate::kernels::verify_mq::{MAX_STREAMS as MQ_MAX_STREAMS, MqAttn};

/// The 8-element dummies of unused inputs (`decode_fused._dummy`: smaller inputs go to constant address space).
const DUMMY_LEN: usize = 8;
/// Threads per threadgroup of the mix_final, attention and o_merge kernels.
pub(super) const TPG: usize = 1024;

pub(crate) const MIX_FINAL_PARTS: KernelDef = KernelDef {
    name: "leo_verify_mix_final_parts",
    inputs: &[
        "partial_all",
        "y_all",
        "norm_w",
        "scale",
        "base",
        "eps",
        "hc_eps",
    ],
    outputs: &["mix_out", "xn_all", "xq_all"],
    source: kernel_file!("fused/dspark/verify_mix_final_parts.metal"),
    header: Some(kernel_file!("fused/headers/decode_helpers.h")),
};

pub(crate) const MIX_FINAL: KernelDef = KernelDef {
    name: "v41_decode_mix_final_b",
    inputs: &[
        "partial_all",
        "y_all",
        "norm_w",
        "scale",
        "base",
        "eps",
        "hc_eps",
    ],
    outputs: &["mix_out_all", "xn_all", "xq_all"],
    source: kernel_file!("omlx/dspark/v41_decode_mix_final_b.metal"),
    header: Some(kernel_file!("omlx/headers/decode_helpers.h")),
};

pub(crate) const ATTN_MID: KernelDef = KernelDef {
    name: "v41_decode_attn_mid_b",
    inputs: &[
        "qa_all", "kv_all", "qnw", "kvnw", "cosv_all", "sinv_all", "eps",
    ],
    outputs: &["qr_all", "qrq_all", "packed_all"],
    source: kernel_file!("omlx/dspark/v41_decode_attn_mid_b.metal"),
    header: Some(kernel_file!("omlx/headers/decode_kv.h")),
};

pub(crate) const ATTN_SCORES: KernelDef = KernelDef {
    name: "v41_decode_attn_scores_bq",
    inputs: &[
        "q_all",
        "window_all",
        "pooled_all",
        "wi_all",
        "ci_all",
        "meta_all",
        "scalep",
    ],
    outputs: &["S_all", "BMAX_all"],
    source: kernel_file!("omlx/dspark/v41_decode_attn_scores_bq.metal"),
    header: Some(kernel_file!("omlx/headers/decode_kv.h")),
};

pub(crate) const ATTN_PV: KernelDef = KernelDef {
    name: "v41_decode_attn_pv_bq",
    inputs: &[
        "window_all",
        "pooled_all",
        "wi_all",
        "ci_all",
        "meta_all",
        "S_all",
        "BMAX_all",
    ],
    outputs: &["PV_all", "DEN_all"],
    source: kernel_file!("omlx/dspark/v41_decode_attn_pv_bq.metal"),
    header: Some(kernel_file!("omlx/headers/decode_kv.h")),
};

pub(crate) const O_MERGE: KernelDef = KernelDef {
    name: "v41_decode_o_merge_bq",
    inputs: &[
        "PV_all", "DEN_all", "BMAX_all", "sink", "meta_all", "cosv_all", "sinv_all",
    ],
    outputs: &["oq_all"],
    source: kernel_file!("omlx/dspark/v41_decode_o_merge_bq.metal"),
    header: Some(kernel_file!("omlx/headers/decode_helpers.h")),
};

/// All seven are built with ensure_row_contiguous = true, atomic_outputs = false (as the census records).
#[cfg(test)]
pub(crate) const DEFS: [&KernelDef; 7] = [
    &MIX_PARTIAL,
    &MIX_FINAL_PARTS,
    &MIX_FINAL,
    &ATTN_MID,
    &ATTN_SCORES,
    &ATTN_PV,
    &O_MERGE,
];

fn int(n: usize) -> Result<i32> {
    Ok(i32::try_from(n)?)
}

pub(super) fn threads(n: usize) -> Result<u32> {
    Ok(u32::try_from(n)?)
}

pub(super) fn v(shape: &[usize], dt: Dtype) -> Result<(Vec<i32>, Dtype)> {
    Ok((shape.iter().map(|&x| int(x)).collect::<Result<_>>()?, dt))
}

fn dummy(dt: Dtype) -> Result<(Vec<i32>, Dtype)> {
    v(&[DUMMY_LEN], dt)
}

pub(super) fn ti(name: &'static str, n: usize) -> Result<(&'static str, TArg)> {
    Ok((name, TArg::Int(int(n)?)))
}

/// `mix_partial_b` for `rows` rows (verify.py `mix`, `decode_fused.mix_nb`): inputs res [rows, hc·dim] bf16, fn
/// [mix, hc·dim] f32, sub [rows, dim] bf16 / post [rows, hc] f32 / comb [rows, hc·hc] f32 with POST (f32 dummies
/// without), pre_in [rows, hc] f32; outputs partial [rows·npart·(mix+2)] f32, hout [rows·hc·dim] bf16 (POST; [1]
/// unwritten without), xpre [rows·dim] bf16.
pub(crate) fn mix_partial_spec(d: &HcDims, rows: usize, post: bool) -> Result<Spec> {
    ensure!(
        d.hc == 4,
        "mix_partial_b: 64 threads = 4 streams x 16, hc = {}",
        d.hc
    );
    ensure!(
        d.dim.is_multiple_of(64),
        "mix_partial_b: dim {} is not a multiple of 64",
        d.dim
    );
    ensure!(rows > 0, "mix_partial_b: no rows");
    let (hc, dim, mix, npart) = (d.hc, d.dim, d.mix(), d.npart());
    let inputs = if post {
        vec![
            v(&[rows, hc * dim], Dtype::BF16)?,
            v(&[mix, hc * dim], Dtype::F32)?,
            v(&[rows, dim], Dtype::BF16)?,
            v(&[rows, hc], Dtype::F32)?,
            v(&[rows, hc * hc], Dtype::F32)?,
            v(&[rows, hc], Dtype::F32)?,
        ]
    } else {
        vec![
            v(&[rows, hc * dim], Dtype::BF16)?,
            v(&[mix, hc * dim], Dtype::F32)?,
            dummy(Dtype::F32)?,
            dummy(Dtype::F32)?,
            dummy(Dtype::F32)?,
            v(&[rows, hc], Dtype::F32)?,
        ]
    };
    Ok(Spec {
        inputs,
        template: vec![
            ti("HC", hc)?,
            ti("DIM", dim)?,
            ti("MIX", mix)?,
            ti("NPART", npart)?,
            ("POST", TArg::Bool(post)),
        ],
        grid: [threads(npart * 64)?, threads(rows)?, 1],
        threadgroup: [64, 1, 1],
        outputs: vec![
            v(&[rows * npart * (mix + 2)], Dtype::F32)?,
            v(&[if post { rows * hc * dim } else { 1 }], Dtype::BF16)?,
            v(&[rows * dim], Dtype::BF16)?,
        ],
    })
}

/// oMLX's `mix_final_b` for `rows` rows (`decode_fused.mix_nb`): inputs partial, y = xpre [rows·dim] bf16, norm
/// [dim] bf16, scale [3] f32, base [mix] f32, eps [1] f32, hc_eps [1] f32; outputs coef [rows·mix] f32 (row-major),
/// xn [rows·dim] bf16, xq [rows·dim] f32. `leo_verify_mix_final_parts` (verify.py `mix_final`) takes the same call; its
/// coef holds [pre of every row | post of every row | comb of every row].
pub(crate) fn mix_final_spec(d: &HcDims, rows: usize) -> Result<Spec> {
    ensure!(
        d.hc == 4,
        "mix_final: the sinkhorn lane layout assumes hc = 4, hc = {}",
        d.hc
    );
    ensure!(
        TPG / 32 > d.mix(),
        "mix_final: one simdgroup per mixing column"
    );
    ensure!(
        d.dim.is_multiple_of(64),
        "mix_final: dim {} is not a multiple of 64",
        d.dim
    );
    ensure!(rows > 0, "mix_final: no rows");
    let (dim, mix, npart) = (d.dim, d.mix(), d.npart());
    Ok(Spec {
        inputs: vec![
            v(&[rows * npart * (mix + 2)], Dtype::F32)?,
            v(&[rows * dim], Dtype::BF16)?,
            v(&[dim], Dtype::BF16)?,
            v(&[3], Dtype::F32)?,
            v(&[mix], Dtype::F32)?,
            v(&[1], Dtype::F32)?,
            v(&[1], Dtype::F32)?,
        ],
        template: vec![
            ti("HC", d.hc)?,
            ti("DIM", dim)?,
            ti("MIX", mix)?,
            ti("NPART", npart)?,
            ti("ITERS", d.sinkhorn_iters)?,
            ti("TPG", TPG)?,
        ],
        grid: [threads((dim / TPG + 1) * TPG)?, threads(rows)?, 1],
        threadgroup: [threads(TPG)?, 1, 1],
        outputs: vec![
            v(&[rows * mix], Dtype::F32)?,
            v(&[rows * dim], Dtype::BF16)?,
            v(&[rows * dim], Dtype::F32)?,
        ],
    })
}

/// `attn_mid_b` for `rows` rows (`decode_fused.attn_mid_nb`).
pub(crate) fn attn_mid_spec(d: &AttnDims, rows: usize) -> Result<Spec> {
    let (qr, hd, rd) = (d.q_lora, d.head_dim, d.rope_dim);
    Ok(Spec {
        inputs: vec![
            v(&[rows, qr], Dtype::BF16)?,
            v(&[rows, hd], Dtype::BF16)?,
            v(&[qr], Dtype::BF16)?,
            v(&[hd], Dtype::BF16)?,
            v(&[rows, rd / 2], Dtype::F32)?,
            v(&[rows, rd / 2], Dtype::F32)?,
            v(&[1], Dtype::F32)?,
        ],
        template: vec![ti("QR", qr)?, ti("HD", hd)?, ti("RD", rd)?],
        grid: [threads(TPG)?, threads(rows)?, 1],
        threadgroup: [threads(TPG)?, 1, 1],
        outputs: vec![
            v(&[rows * qr], Dtype::BF16)?,
            v(&[rows * qr], Dtype::F32)?,
            v(&[rows * d.window_row()], Dtype::U8)?,
        ],
    })
}

/// 64-key blocks of one query with `cs` compressed indices: max(1, ceil((window + cs) / 64)).
pub(crate) fn key_blocks(window: usize, cs: usize) -> usize {
    (window + cs).div_ceil(64).max(1)
}

/// Where the queries' window rows are: the verify block's, read in place (query j's window starts one row after query
/// j - 1's; one wi for every query), one window of its own per query (a batched decode step: row b is sequence b's
/// window, each with its own wi), or several streams' verify blocks one after another (a ragged verify: each query
/// its own wi of absolute rows into the joined blocks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Windows {
    /// The window block without its first row, u8 [1, window + rows - 1, window_row]; wi i32 [window].
    Block,
    /// Each query's window rows, u8 [rows, window + 1, window_row]; wi i32 [rows, window].
    PerQuery,
    /// The streams' window blocks joined, u8 [1, total, window_row]; wi i32 [rows, window], each query's rows
    /// absolute (`WSTRIDE` 0).
    Ragged { total: usize },
}

/// The shapes of one R-query attention call: `pooled` compressed rows (0: the dummy), `cmax` index columns (0: the
/// dummy, no compressed part), `nbmax` the most 64-key blocks of a query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BqShape {
    pub rows: usize,
    pub window: usize,
    pub pooled: usize,
    pub cmax: usize,
    pub nbmax: usize,
    pub windows: Windows,
}

/// The window, pooled, wi, ci and meta inputs of attn_scores_bq / attn_pv_bq.
fn bq_inputs(d: &AttnDims, s: &BqShape) -> Result<Vec<(Vec<i32>, Dtype)>> {
    let (window, wi) = match s.windows {
        Windows::Block => (
            v(&[1, s.window + s.rows - 1, d.window_row()], Dtype::U8)?,
            v(&[s.window], Dtype::I32)?,
        ),
        Windows::PerQuery => (
            v(&[s.rows, s.window + 1, d.window_row()], Dtype::U8)?,
            v(&[s.rows, s.window], Dtype::I32)?,
        ),
        Windows::Ragged { total } => (
            v(&[1, total, d.window_row()], Dtype::U8)?,
            v(&[s.rows, s.window], Dtype::I32)?,
        ),
    };
    Ok(vec![
        window,
        if s.pooled == 0 {
            dummy(Dtype::U8)?
        } else {
            v(&[s.pooled, d.pooled_row()], Dtype::U8)?
        },
        wi,
        if s.cmax == 0 {
            dummy(Dtype::I32)?
        } else {
            v(&[s.rows, s.cmax], Dtype::I32)?
        },
        v(&[s.rows, 8], Dtype::I32)?,
    ])
}

/// The kernels' window strides: query REQ reads its window from byte REQ · WSTRIDE and its wi from REQ · WIS.
/// verify.py's `tmpl` for the block (one row, one wi for every query); one (window + 1)-row window and one wi per
/// query for [`Windows::PerQuery`]; one buffer and one wi of absolute rows per query for [`Windows::Ragged`].
fn bq_template(d: &AttnDims, s: &BqShape) -> Result<Vec<(&'static str, TArg)>> {
    let (wstride, wis) = match s.windows {
        Windows::Block => (d.window_row(), 0),
        Windows::PerQuery => ((s.window + 1) * d.window_row(), s.window),
        Windows::Ragged { .. } => (0, s.window),
    };
    Ok(vec![
        ti("D", d.head_dim)?,
        ti("H", d.heads)?,
        ti("WSTRIDE", wstride)?,
        ti("WIS", wis)?,
    ])
}

pub(crate) fn attn_scores_spec(d: &AttnDims, s: &BqShape) -> Result<Spec> {
    let (h, n) = (d.heads, s.rows * d.heads * s.nbmax);
    let mut inputs = vec![v(&[s.rows, h * d.head_dim], Dtype::BF16)?];
    inputs.extend(bq_inputs(d, s)?);
    inputs.push(v(&[1], Dtype::F32)?);
    Ok(Spec {
        inputs,
        template: bq_template(d, s)?,
        grid: [threads(h / 8 * TPG)?, threads(s.nbmax)?, threads(s.rows)?],
        threadgroup: [threads(TPG)?, 1, 1],
        outputs: vec![v(&[n * 64], Dtype::F32)?, v(&[n], Dtype::F32)?],
    })
}

pub(crate) fn attn_pv_spec(d: &AttnDims, s: &BqShape) -> Result<Spec> {
    let (h, n) = (d.heads, s.rows * d.heads * s.nbmax);
    let mut inputs = bq_inputs(d, s)?;
    inputs.extend([v(&[n * 64], Dtype::F32)?, v(&[n], Dtype::F32)?]);
    Ok(Spec {
        inputs,
        template: bq_template(d, s)?,
        grid: [threads(h / 8 * TPG)?, threads(s.nbmax)?, threads(s.rows)?],
        threadgroup: [threads(TPG)?, 1, 1],
        outputs: vec![v(&[n * d.head_dim], Dtype::F32)?, v(&[n], Dtype::F32)?],
    })
}

pub(crate) fn o_merge_spec(d: &AttnDims, rows: usize, nbmax: usize) -> Result<Spec> {
    let (h, hd, rd) = (d.heads, d.head_dim, d.rope_dim);
    let n = rows * h * nbmax;
    Ok(Spec {
        inputs: vec![
            v(&[n * hd], Dtype::F32)?,
            v(&[n], Dtype::F32)?,
            v(&[n], Dtype::F32)?,
            v(&[h], Dtype::F32)?,
            v(&[rows, 8], Dtype::I32)?,
            v(&[rows, rd / 2], Dtype::F32)?,
            v(&[rows, rd / 2], Dtype::F32)?,
        ],
        template: vec![ti("NH", h)?, ti("HD", hd)?, ti("RD", rd)?, ti("TPG", TPG)?],
        grid: [
            threads((h * hd / 32).div_ceil(32) * TPG)?,
            threads(rows)?,
            1,
        ],
        threadgroup: [threads(TPG)?, 1, 1],
        outputs: vec![v(&[rows * h * hd], Dtype::F32)?],
    })
}

pub(super) fn outs<const N: usize>(k: &MetalKernel, v: Vec<Array>) -> Result<[Array; N]> {
    let n = v.len();
    v.try_into()
        .map_err(|_| anyhow::anyhow!("{}: {n} outputs, expected {N}", k.name()))
}

/// Rows of a 2-D input [rows, width].
fn rows_of(a: &Array, width: usize, what: &str) -> Result<usize> {
    let s = a.shape();
    ensure!(
        s.len() == 2 && s[0] > 0 && s[1] == int(width)?,
        "{what} is {s:?}, expected [rows, {width}]"
    );
    Ok(s[0] as usize)
}

/// One sublayer's hyper-connection mix weights (`hc_{attn,ffn}_fn` f32 [mix, hc·dim], `_scale` f32 [3], `_base` f32
/// [mix], and the sublayer's norm weight bf16 [dim]).
#[derive(Clone, Copy)]
pub(crate) struct MixWeights<'a> {
    pub hc_fn: &'a Array,
    pub hc_scale: &'a Array,
    pub hc_base: &'a Array,
    pub norm: &'a Array,
}

/// The FFN-side mix's POST inputs (`mix_partial_b` with `POST = true`): the summed attention output bf16 [R, dim],
/// the attention mix's post f32 [R, hc] and comb f32 [R, hc·hc].
#[derive(Clone, Copy)]
pub(crate) struct Posted<'a> {
    pub sub: &'a Array,
    pub post: &'a Array,
    pub comb: &'a Array,
}

/// The verify mix's outputs for the R rows (verify.py `mix`): the coefficients as contiguous views of the parts
/// layout.
pub(crate) struct Mix {
    /// f32 [R, hc]: the next pre weights.
    pub pre: Array,
    /// f32 [R, hc].
    pub post: Array,
    /// f32 [R, hc·hc].
    pub comb: Array,
    /// The normed input bf16 [R, dim].
    pub x: Array,
    /// Its act_quant f32 [R, dim] (the projections' input).
    pub xq: Array,
    /// The residual bf16 [R, hc·dim]: the input itself without POST, `mix_partial_b`'s hout with it.
    pub h: Array,
}

/// `decode_fused.mix_nb`'s outputs for B rows.
pub(crate) struct MixNb {
    /// f32 [B, mix]: row b holds pre (hc), post (hc), comb (hc·hc).
    pub coef: Array,
    /// The normed input bf16 [B, dim].
    pub x: Array,
    /// Its act_quant f32 [B, dim].
    pub xq: Array,
    /// The residual bf16 [B, hc·dim]: the input itself without POST, `mix_partial_b`'s hout with it.
    pub h: Array,
}

/// The hyper-connection mix kernels for B rows: shared by the verify block and the draft stages.
pub(crate) struct MixKernels {
    pub(super) dims: HcDims,
    partial: MetalKernel,
    final_b: MetalKernel,
    final_parts: MetalKernel,
    eps: Array,
    hc_eps: Array,
    dummy: Array,
}

impl MixKernels {
    pub fn new(dims: HcDims) -> Result<Self> {
        mix_partial_spec(&dims, 1, false)?;
        mix_final_spec(&dims, 1)?;
        let eps = Array::from_slice(&[dims.norm_eps], &[1]);
        let hc_eps = Array::from_slice(&[dims.hc_eps], &[1]);
        let dummy = Array::from_slice(&[0.0f32; DUMMY_LEN], &[int(DUMMY_LEN)?]);
        leo_mlx::eval(&[&eps, &hc_eps, &dummy])?;
        Ok(Self {
            dims,
            partial: MIX_PARTIAL.build()?,
            final_b: MIX_FINAL.build()?,
            final_parts: MIX_FINAL_PARTS.build()?,
            eps,
            hc_eps,
            dummy,
        })
    }

    /// `mix_partial_b` of res bf16 [B, hc·dim] with pre f32 [B, hc] -> (B, partial, h, xpre).
    pub(super) fn partial(
        &self,
        res: &Array,
        pre: &Array,
        w: &MixWeights<'_>,
        posted: Option<Posted<'_>>,
    ) -> Result<(usize, Array, Array, Array)> {
        let d = &self.dims;
        let rows = rows_of(res, d.hc * d.dim, "mix: res")?;
        let spec = mix_partial_spec(d, rows, posted.is_some())?;
        let out = match posted {
            Some(p) => spec.call(&self.partial, &[res, w.hc_fn, p.sub, p.post, p.comb, pre])?,
            None => {
                let z = &self.dummy;
                spec.call(&self.partial, &[res, w.hc_fn, z, z, z, pre])?
            }
        };
        let [partial, hout, xpre] = outs(&self.partial, out)?;
        let h = if posted.is_some() {
            ops::reshape(&hout, &[int(rows)?, int(d.hc * d.dim)?])?
        } else {
            res.clone()
        };
        Ok((rows, partial, h, xpre))
    }

    /// The mix_final variants' inputs.
    pub(super) fn final_inputs<'a>(
        &'a self,
        partial: &'a Array,
        xpre: &'a Array,
        w: &MixWeights<'a>,
    ) -> [&'a Array; 7] {
        [
            partial,
            xpre,
            w.norm,
            w.hc_scale,
            w.hc_base,
            &self.eps,
            &self.hc_eps,
        ]
    }

    /// (pre f32 [R, hc], post f32 [R, hc], comb f32 [R, hc·hc]), views of the parts layout `coef` of `rows` rows.
    pub(super) fn parts(&self, coef: &Array, rows: usize) -> Result<[Array; 3]> {
        let d = &self.dims;
        let (a, b, end) = (rows * d.hc, 2 * rows * d.hc, rows * d.mix());
        let part = |from: usize, to: usize, width: usize| -> Result<Array> {
            let s = ops::slice(coef, &[int(from)?], &[int(to)?], &[1])?;
            ops::reshape(&s, &[int(rows)?, int(width)?])
        };
        Ok([
            part(0, a, d.hc)?,
            part(a, b, d.hc)?,
            part(b, end, d.hc * d.hc)?,
        ])
    }

    /// The final kernel `k` (one of the two mix_final variants) with `spec` -> (coef, x [B, dim], xq [B, dim]).
    fn finish(
        &self,
        k: &MetalKernel,
        spec: &Spec,
        rows: usize,
        partial: &Array,
        xpre: &Array,
        w: &MixWeights<'_>,
    ) -> Result<(Array, Array, Array)> {
        let inputs = self.final_inputs(partial, xpre, w);
        let [coef, xn, xq] = outs(k, spec.call(k, &inputs)?)?;
        let shape = [int(rows)?, int(self.dims.dim)?];
        Ok((coef, ops::reshape(&xn, &shape)?, ops::reshape(&xq, &shape)?))
    }

    /// `decode_fused.mix_nb` for B = res.shape[0] rows: res bf16 [B, hc·dim], pre f32 [B, hc] (the previous mix's),
    /// the sublayer's weights, and the POST inputs for an FFN-side mix.
    pub fn mix_nb(
        &self,
        res: &Array,
        pre: &Array,
        w: MixWeights<'_>,
        posted: Option<Posted<'_>>,
    ) -> Result<MixNb> {
        let (rows, partial, h, xpre) = self.partial(res, pre, &w, posted)?;
        let spec = mix_final_spec(&self.dims, rows)?;
        let (coef, x, xq) = self.finish(&self.final_b, &spec, rows, &partial, &xpre, &w)?;
        let coef = ops::reshape(&coef, &[int(rows)?, int(self.dims.mix())?])?;
        Ok(MixNb { coef, x, xq, h })
    }

    /// verify.py `mix` for the R = res.shape[0] rows of a verify block: as [`Self::mix_nb`], the coefficients from
    /// `leo_verify_mix_final_parts` in parts layout (pre, post and comb are contiguous views).
    pub fn mix(
        &self,
        res: &Array,
        pre: &Array,
        w: MixWeights<'_>,
        posted: Option<Posted<'_>>,
    ) -> Result<Mix> {
        let (rows, partial, h, xpre) = self.partial(res, pre, &w, posted)?;
        let spec = mix_final_spec(&self.dims, rows)?;
        let (coef, x, xq) = self.finish(&self.final_parts, &spec, rows, &partial, &xpre, &w)?;
        let [pre, post, comb] = self.parts(&coef, rows)?;
        Ok(Mix {
            pre,
            post,
            comb,
            x,
            xq,
            h,
        })
    }
}

/// The compressed part of the R queries' attention, as `window_attention_bq` builds it: the pooled rows the
/// kernels read (None: the dummy), the indices i32 [R, cmax] (-1 padded), and per query its pooled row count
/// (`ncs`), index count (`cs`) and first pooled row (`offs`). Layers that read one source layer's arrays can reuse
/// one value (window_attention_bq's memo). `gathered`: the pooled rows are only the rows the queries select (each
/// query its own, [`CompressedParts::per_token`] or [`CompressedParts::gathered`]), not a whole compressed cache.
#[derive(Clone)]
pub(crate) struct CompressedParts {
    pooled: Option<Array>,
    ci: Array,
    ncs: Vec<usize>,
    cs: Vec<usize>,
    offs: Vec<usize>,
    cmax: usize,
    gathered: bool,
}

impl CompressedParts {
    /// One compressed-row array for the block (`compress_index_block`, mode C): pooled u8 [1, n, pooled_row] and
    /// the R queries' indices i32 [1, R, cs] (any shape of R · cs elements whose last axis is cs; query j's are
    /// row j). Every query reads the whole array (offset 0).
    pub fn block(pooled: &Array, ci: &Array, rows: usize) -> Result<Self> {
        let ps = pooled.shape();
        ensure!(
            ps.len() == 3 && ps[0] == 1,
            "pooled rows are {ps:?}, expected [1, n, row]"
        );
        let (n, prow) = (ps[1] as usize, ps[2]);
        let s = ci.shape();
        let cs = s.last().copied().unwrap_or(1) as usize;
        let total: i32 = s.iter().product();
        ensure!(
            rows > 0 && total as usize == rows * cs,
            "indices {s:?} do not hold {rows} rows of {cs}"
        );
        let cmax = cs.max(1);
        let ci = if cs == 0 {
            ops::full(&[int(rows)?, 1], -1.0, Dtype::I32)?
        } else {
            ops::astype(&ops::reshape(ci, &[int(rows)?, int(cs)?])?, Dtype::I32)?
        };
        let pooled = (n > 0)
            .then(|| ops::reshape(pooled, &[-1, prow]))
            .transpose()?;
        Ok(Self {
            pooled,
            ci,
            ncs: vec![n; rows],
            cs: vec![cs; rows],
            offs: vec![0; rows],
            cmax,
            gathered: false,
        })
    }

    /// Each query its own compressed rows and indices (the token-by-token compress_index, mode B): per query pooled
    /// u8 [1, n_j, pooled_row] and its indices i32 (cs_j elements). The rows query j selects are gathered into one
    /// array (slot k of query j reads gathered row offs_j + k; an invalid index reads row 0 and stays masked), as
    /// window_attention_bq's gather, one take per query.
    pub fn per_token(parts: &[(&Array, &Array)]) -> Result<Self> {
        ensure!(!parts.is_empty(), "no queries");
        let rows = parts.len();
        let mut ncs = Vec::with_capacity(rows);
        let mut cs = Vec::with_capacity(rows);
        for (p, i) in parts {
            let ps = p.shape();
            ensure!(
                ps.len() == 3 && ps[0] == 1,
                "pooled rows are {ps:?}, expected [1, n, row]"
            );
            ncs.push(ps[1] as usize);
            cs.push(i.shape().iter().product::<i32>() as usize);
        }
        let cmax = cs.iter().copied().max().unwrap_or(0).max(1);
        let pad = Array::from_slice(&[-1i32], &[]);
        let ci = parts
            .iter()
            .zip(&cs)
            .map(|((_, i), &c)| {
                if c == 0 {
                    return ops::full(&[1, int(cmax)?], -1.0, Dtype::I32);
                }
                let row = ops::astype(&ops::reshape(i, &[1, int(c)?])?, Dtype::I32)?;
                if c < cmax {
                    ops::pad(&row, &[1], &[0], &[int(cmax - c)?], &pad)
                } else {
                    Ok(row)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let ci = ops::concatenate(&ci.iter().collect::<Vec<_>>(), 0)?;
        let n: Vec<i32> = ncs.iter().map(|&x| int(x)).collect::<Result<_>>()?;
        let n = Array::from_slice(&n, &[int(rows)?, 1]);
        let zero = Array::from_slice(&[0i32], &[]);
        let valid = ops::logical_and(&ops::greater_equal(&ci, &zero)?, &ops::less(&ci, &n)?)?;
        let slots = ops::where_(&valid, &ci, &zero)?;
        let (mut gathered, mut offs, mut total) = (Vec::new(), Vec::with_capacity(rows), 0usize);
        for (r, (p, _)) in parts.iter().enumerate() {
            offs.push(total);
            if ncs[r] > 0 && cs[r] > 0 {
                let prow = p.shape()[2];
                let idx = ops::slice(&slots, &[int(r)?, 0], &[int(r + 1)?, int(cs[r])?], &[1, 1])?;
                let src = ops::reshape(p, &[-1, prow])?;
                gathered.push(ops::take(&src, &ops::reshape(&idx, &[-1])?, 0)?);
                total += cs[r];
            }
        }
        let ncs = ncs
            .iter()
            .zip(&cs)
            .map(|(&n, &c)| if n > 0 { c } else { 0 })
            .collect();
        let pooled = if gathered.is_empty() {
            None
        } else {
            Some(ops::concatenate(&gathered.iter().collect::<Vec<_>>(), 0)?)
        };
        let slot = ops::arange(0.0, cmax as f64, 1.0, Dtype::I32)?;
        let ci = ops::where_(&valid, &slot, &pad)?;
        Ok(Self {
            pooled,
            ci,
            ncs,
            cs,
            offs,
            cmax,
            gathered: true,
        })
    }

    /// Several streams' queries whose selected rows one dispatch gathered
    /// ([`SourceBatch::gather`](super::source_batch::SourceBatch::gather)): pooled u8 [N · C, pooled_row] and the
    /// indices i32 [N, C] into each query's own C rows. What [`CompressedParts::concat`] makes of the streams'
    /// [`CompressedParts::block`]s of C indices per query.
    pub fn joined(pooled: Array, ci: Array) -> Result<Self> {
        let (ps, s) = (pooled.shape(), ci.shape());
        ensure!(
            s.len() == 2 && s[1] > 0 && ps.len() == 2 && ps[0] == s[0] * s[1],
            "gathered rows {ps:?} of indices {s:?}"
        );
        let (rows, c) = (s[0] as usize, s[1] as usize);
        Ok(Self {
            pooled: Some(pooled),
            ci,
            ncs: vec![c; rows],
            cs: vec![c; rows],
            offs: (0..rows).map(|r| r * c).collect(),
            cmax: c,
            gathered: true,
        })
    }

    pub fn rows(&self) -> usize {
        self.cs.len()
    }

    /// Per query its pooled row count, index count and first pooled row (the kernels' meta NC, C and offs).
    pub(crate) fn layout(&self) -> (&[usize], &[usize], &[usize]) {
        (&self.ncs, &self.cs, &self.offs)
    }

    pub(crate) fn indices(&self) -> &Array {
        &self.ci
    }

    pub(crate) fn pooled(&self) -> Option<&Array> {
        self.pooled.as_ref()
    }

    /// The same part with only the rows the queries select (one take): query r's valid indices k (0 <= k < its
    /// `ncs`) become its slots, the rows behind them gathered in that order at offset r · cmax; invalid ones stay -1.
    /// Each query reads the same rows in the same order (as [`CompressedParts::per_token`] gathers a token's).
    pub fn gathered(&self) -> Result<Self> {
        let Some(pooled) = self.pooled.as_ref().filter(|_| !self.gathered) else {
            return Ok(self.clone());
        };
        let rows = self.rows();
        let ri = int(rows)?;
        let n: Vec<i32> = self.ncs.iter().map(|&x| int(x)).collect::<Result<_>>()?;
        let offs: Vec<i32> = self.offs.iter().map(|&x| int(x)).collect::<Result<_>>()?;
        let n = Array::from_slice(&n, &[ri, 1]);
        let zero = Array::from_slice(&[0i32], &[]);
        let valid = ops::logical_and(
            &ops::greater_equal(&self.ci, &zero)?,
            &ops::less(&self.ci, &n)?,
        )?;
        let at = ops::add(&self.ci, &Array::from_slice(&offs, &[ri, 1]))?;
        let at = ops::where_(&valid, &at, &zero)?;
        let rows_of = ops::take(pooled, &ops::reshape(&at, &[-1])?, 0)?;
        let slot = ops::arange(0.0, self.cmax as f64, 1.0, Dtype::I32)?;
        let ci = ops::where_(&valid, &slot, &Array::from_slice(&[-1i32], &[]))?;
        Ok(Self {
            pooled: Some(rows_of),
            ci,
            ncs: self
                .ncs
                .iter()
                .map(|&x| if x > 0 { self.cmax } else { 0 })
                .collect(),
            cs: self.cs.clone(),
            offs: (0..rows).map(|r| r * self.cmax).collect(),
            cmax: self.cmax,
            gathered: true,
        })
    }

    /// Several streams' compressed parts as one, the streams' queries in order (a ragged verify's one attention
    /// call): each part's selected rows ([`CompressedParts::gathered`], so no stream's whole compressed cache is
    /// copied), joined, each query's first pooled row shifted by the rows before its stream's, the indices padded to
    /// the widest with -1 (never read: each query reads its own `cs`). Each query reads the same rows in the same
    /// order as in its stream's own part. One part is kept as it is.
    pub fn concat(parts: &[&CompressedParts]) -> Result<Self> {
        ensure!(!parts.is_empty(), "no compressed parts");
        if let [one] = parts {
            return Ok((*one).clone());
        }
        let parts = parts
            .iter()
            .map(|p| p.gathered())
            .collect::<Result<Vec<_>>>()?;
        let cmax = parts.iter().map(|p| p.cmax).max().unwrap_or(1);
        let pad = Array::from_slice(&[-1i32], &[]);
        let (mut pooled, mut ci) = (Vec::new(), Vec::with_capacity(parts.len()));
        let (mut ncs, mut cs, mut offs) = (Vec::new(), Vec::new(), Vec::new());
        let mut base = 0usize;
        for p in &parts {
            ci.push(if p.cmax < cmax {
                ops::pad(&p.ci, &[1], &[0], &[int(cmax - p.cmax)?], &pad)?
            } else {
                p.ci.clone()
            });
            ncs.extend(&p.ncs);
            cs.extend(&p.cs);
            offs.extend(p.offs.iter().map(|o| o + base));
            if let Some(a) = &p.pooled {
                base += a.shape()[0] as usize;
                pooled.push(a);
            }
        }
        let pooled = match pooled.len() {
            0 => None,
            1 => Some(pooled[0].clone()),
            _ => Some(ops::concatenate(&pooled, 0)?),
        };
        Ok(CompressedParts {
            pooled,
            ci: ops::concatenate(&ci.iter().collect::<Vec<_>>(), 0)?,
            ncs,
            cs,
            offs,
            cmax,
            gathered: true,
        })
    }
}

/// The rows of a ragged verify's streams in one attention call ([`VerifyAttnKernels::ragged_attention`]): stream i's
/// R_i queries, each query's window rows wi i32 [N, window] as absolute rows of the streams' joined window blocks
/// (stream i's block of window + R_i rows after the earlier streams'; its query j reads rows j + 1 .. j + window of
/// it). Built once per verify block (the rows are the same in every layer).
pub(crate) struct RaggedLayout {
    window: usize,
    rows: Vec<usize>,
    wi: Array,
}

impl RaggedLayout {
    pub fn new(window: usize, rows: &[usize]) -> Result<Self> {
        ensure!(
            window > 0 && !rows.is_empty() && rows.iter().all(|&r| r > 0),
            "ragged layout of {rows:?} rows, window {window}"
        );
        let n: usize = rows.iter().sum();
        let (mut wi, mut base) = (Vec::with_capacity(n * window), 0usize);
        for &r in rows {
            for j in 0..r {
                for t in 0..window {
                    wi.push(int(base + j + 1 + t)?);
                }
            }
            base += window + r;
        }
        Ok(Self {
            window,
            rows: rows.to_vec(),
            wi: Array::from_slice(&wi, &[int(n)?, int(window)?]),
        })
    }

    /// The joined window blocks' rows: Σ (window + R_i).
    pub fn total(&self) -> usize {
        self.rows.iter().map(|r| r + self.window).sum()
    }
}

/// The R-row RoPE table at positions start .. start + rows (verify.py `_cos_sin_rows`): cos and sin f32
/// [rows, rope_dim / 2]. [`cos_sin_at`] of those positions.
pub(crate) fn cos_sin_rows(rope: &Rope, start: usize, rows: usize) -> Result<(Array, Array)> {
    let positions: Vec<usize> = (start..start + rows).collect();
    cos_sin_at(rope, &positions)
}

/// The RoPE table at any `positions` (row j at positions[j]; a batched decode step's rows each at its own
/// sequence's position): cos and sin f32 [positions.len(), rope_dim / 2], each row the table of its position alone.
pub(crate) fn cos_sin_at(rope: &Rope, positions: &[usize]) -> Result<(Array, Array)> {
    let (cos, sin) = rope.table(positions);
    let shape = [int(positions.len())?, int(rope.freqs().len())?];
    Ok((
        Array::from_slice(&cos, &shape),
        Array::from_slice(&sin, &shape),
    ))
}

/// From this many rows a ragged verify of two or more streams runs the multi-query kernels ([`MqAttn`]), below it the
/// bq kernels: the two give the same bits; mq is the faster from here and bq below it, at 2K to 128K tokens (one
/// Mac, 2026-12-05, docs/kernels.md).
pub(crate) const MQ_MIN_ROWS: usize = 6;

/// The scores of one bq call and the inputs its P·V and merge share.
pub(super) struct Scored<'a> {
    pub shape: BqShape,
    window: Array,
    pooled: &'a Array,
    wi: &'a Array,
    ci: &'a Array,
    meta: Array,
    s: Array,
    bmax: Array,
}

impl Scored<'_> {
    /// `attn_pv_bq`'s inputs.
    pub(super) fn pv_inputs(&self) -> [&Array; 7] {
        [
            &self.window,
            self.pooled,
            self.wi,
            self.ci,
            &self.meta,
            &self.s,
            &self.bmax,
        ]
    }
}

/// The verify block's mix and attention kernels and their materialized constants, built once per model.
pub(crate) struct VerifyAttnKernels {
    pub(super) dims: AttnDims,
    window: usize,
    pub mix: MixKernels,
    attn_mid: MetalKernel,
    scores: MetalKernel,
    pv: MetalKernel,
    o_merge: MetalKernel,
    /// The ragged verify's multi-query kernels; None for heads they do not take ([`MqAttn::fits`]).
    pub(crate) mq: Option<MqAttn>,
    /// Which kernels [`Self::ragged_attention`] of two or more streams takes.
    pub pin_mq: Pin,
    pub(super) eps: Array,
    scalep: Array,
    wi: Array,
    dummy_u8: Array,
    dummy_i32: Array,
}

impl VerifyAttnKernels {
    /// `window`: the sliding window (config window_size), the rows each query attends.
    pub fn new(attn: AttnDims, hc: HcDims, window: usize) -> Result<Self> {
        let d = &attn;
        ensure!(
            d.heads.is_multiple_of(8) && d.head_dim == 512,
            "the bq attention needs 8-head groups and head_dim 512, got {d:?}"
        );
        ensure!(
            d.rope_dim.is_multiple_of(2) && d.rope_dim <= d.head_dim,
            "rope_dim {} / head_dim {}",
            d.rope_dim,
            d.head_dim
        );
        ensure!(window > 0, "empty window");
        let eps = Array::from_slice(&[hc.norm_eps], &[1]);
        let scalep = Array::from_slice(&[scalep_value(d.head_dim)], &[1]);
        let wi = ops::arange(0.0, window as f64, 1.0, Dtype::I32)?;
        let dummy_u8 = Array::from_slice(&[0u8; DUMMY_LEN], &[int(DUMMY_LEN)?]);
        let dummy_i32 = Array::from_slice(&[0i32; DUMMY_LEN], &[int(DUMMY_LEN)?]);
        leo_mlx::eval(&[&eps, &scalep, &wi, &dummy_u8, &dummy_i32])?;
        Ok(Self {
            dims: attn,
            window,
            mix: MixKernels::new(hc)?,
            attn_mid: ATTN_MID.build()?,
            scores: ATTN_SCORES.build()?,
            pv: ATTN_PV.build()?,
            o_merge: O_MERGE.build()?,
            mq: MqAttn::fits(&attn)
                .then(|| MqAttn::new(attn, window))
                .transpose()?,
            pin_mq: Pin::Rule,
            eps,
            scalep,
            wi,
            dummy_u8,
            dummy_i32,
        })
    }

    /// `attn_mid_b` of the R rows: qa bf16 [R, q_lora], kv bf16 [R, head_dim] (the pair projection's outputs), the
    /// q_norm / kv_norm weights bf16, cos / sin f32 [R, rope_dim / 2] -> (qr bf16 [R, q_lora], qrq f32 [R, q_lora],
    /// packed window rows u8 [R, window_row]).
    pub fn attn_mid(
        &self,
        qa: &Array,
        kv: &Array,
        q_norm: &Array,
        kv_norm: &Array,
        cos: &Array,
        sin: &Array,
    ) -> Result<(Array, Array, Array)> {
        let d = &self.dims;
        let rows = rows_of(qa, d.q_lora, "attn_mid: qa")?;
        let spec = attn_mid_spec(d, rows)?;
        let inputs = [qa, kv, q_norm, kv_norm, cos, sin, &self.eps];
        let [qr, qrq, packed] = outs(&self.attn_mid, spec.call(&self.attn_mid, &inputs)?)?;
        let r = int(rows)?;
        Ok((
            ops::reshape(&qr, &[r, int(d.q_lora)?])?,
            ops::reshape(&qrq, &[r, int(d.q_lora)?])?,
            ops::reshape(&packed, &[r, int(d.window_row())?])?,
        ))
    }

    /// The R queries' window attention (modes B and C): q bf16 [R, heads·head_dim], block u8
    /// [1, window + R, window_row] (the kept window, then the block's R rows: query j attends rows
    /// j + 1 .. j + window), the compressed part or None (a layer without compression), sink f32 [heads], cos / sin
    /// f32 [R, rope_dim / 2] -> act_quant(o) f32 [R, heads·head_dim] (the wo_a input).
    pub fn window_attention(
        &self,
        q: &Array,
        block: &Array,
        parts: Option<&CompressedParts>,
        sink: &Array,
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        self.merge(&self.window_scores(q, block, parts)?, sink, cos, sin)
    }

    /// The scores of [`Self::window_attention`].
    pub(super) fn window_scores<'a>(
        &'a self,
        q: &Array,
        block: &Array,
        parts: Option<&'a CompressedParts>,
    ) -> Result<Scored<'a>> {
        let (d, w) = (&self.dims, self.window);
        let rows = rows_of(q, d.heads * d.head_dim, "window_attention: q")?;
        let bs = block.shape();
        let want = [1, int(w + rows)?, int(d.window_row())?];
        ensure!(
            bs == want,
            "window_attention: block is {bs:?}, expected {want:?} (the window, then the R rows)"
        );
        let win = ops::slice(block, &[0, 1, 0], &want, &[1, 1, 1])?;
        let nws = vec![w; rows];
        self.scores(q, (Windows::Block, &win, &self.wi, &nws[..]), parts)
    }

    /// B queries of B sequences, each over its own window and compressed rows (a batched decode step's attention
    /// core, each row as decode's split attention on its own): q bf16 [B, heads·head_dim]; windows u8
    /// [B, window + 1, window_row], row b's first `nws[b]` rows the rows its query reads (the old rows and the new one,
    /// [`window_append`](crate::decode::attn::window_append)'s kv; the rest is never read); wis i32 [B, window]
    /// (row b `window_idx(window, nws[b] - 1)`); the compressed part ([`CompressedParts::per_token`] of the B
    /// sequences' rows) or None; sink f32 [heads]; cos / sin f32 [B, rope_dim / 2] -> act_quant(o) f32
    /// [B, heads·head_dim].
    #[allow(clippy::too_many_arguments)]
    pub fn seq_attention(
        &self,
        q: &Array,
        windows: &Array,
        wis: &Array,
        nws: &[usize],
        parts: Option<&CompressedParts>,
        sink: &Array,
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        let w = self.window;
        let rows = rows_of(q, self.dims.heads * self.dims.head_dim, "seq_attention: q")?;
        ensure!(
            nws.len() == rows && nws.iter().all(|&n| (1..=w + 1).contains(&n)),
            "seq_attention: window rows {nws:?} for {rows} queries (1 ..= {} each)",
            w + 1
        );
        let x = self.scores(q, (Windows::PerQuery, windows, wis, nws), parts)?;
        self.merge(&x, sink, cos, sin)
    }

    /// The ragged verify's attention (modes B and C) of several streams' blocks in one call: q bf16
    /// [N, heads·head_dim], the streams' queries in order (stream i's R_i rows after the earlier streams'); `layout`
    /// the streams' rows ([`RaggedLayout::new`]); `blocks` stream i's window block u8 [1, window + R_i, window_row] (as
    /// [`Self::window_attention`] takes it: its query j attends rows j + 1 .. j + window); the compressed part of
    /// every query ([`CompressedParts::concat`] of the streams' parts) or None; sink f32 [heads]; cos / sin f32
    /// [N, rope_dim / 2] -> act_quant(o) f32 [N, heads·head_dim]. Each query reads the same rows in the same slot
    /// order as in its stream's own [`Self::window_attention`], from the joined blocks at absolute rows.
    ///
    /// Two or more streams of N >= [`MQ_MIN_ROWS`] rows take the multi-query kernels ([`MqAttn::attention`], each
    /// stream's blocks bound as they are), the others one bq call over the joined blocks; both give every query the
    /// bits of its stream's own [`Self::window_attention`]. With `native` the multi-query kernels write the output as
    /// wo_a's operand ([`MqAttn::packed_attention`]); the bq call gives rows all the same.
    #[allow(clippy::too_many_arguments)]
    pub fn ragged_attention(
        &self,
        q: &Array,
        layout: &RaggedLayout,
        blocks: &[&Array],
        parts: Option<&CompressedParts>,
        sink: &Array,
        cos: &Array,
        sin: &Array,
        native: Option<&NativeProj>,
    ) -> Result<Attended> {
        let (d, w) = (&self.dims, self.window);
        let rows = rows_of(q, d.heads * d.head_dim, "ragged_attention: q")?;
        ensure!(
            layout.window == w && layout.rows.iter().sum::<usize>() == rows,
            "ragged_attention: a layout of {:?} rows (window {}) for {rows} queries",
            layout.rows,
            layout.window
        );
        ensure!(
            blocks.len() == layout.rows.len(),
            "ragged_attention: {} blocks for {} streams",
            blocks.len(),
            layout.rows.len()
        );
        for (b, &r) in blocks.iter().zip(&layout.rows) {
            let want = [1, int(w + r)?, int(d.window_row())?];
            ensure!(
                b.shape() == want,
                "ragged_attention: block is {:?}, expected {want:?}",
                b.shape()
            );
        }
        let mq = match self.pin_mq {
            Pin::Rule => blocks.len() >= 2 && rows >= MQ_MIN_ROWS,
            Pin::Off => false,
            Pin::On => blocks.len() >= 2,
        };
        // without the kernels (other heads) or past their streams the rule keeps bq
        match self.mq.as_ref().filter(|_| blocks.len() <= MQ_MAX_STREAMS) {
            Some(k) if mq => {
                return Ok(match native {
                    Some(n) => {
                        Attended::Packed(k.packed_attention(q, blocks, parts, sink, cos, sin, n)?)
                    }
                    None => Attended::Rows(k.attention(q, blocks, parts, sink, cos, sin)?),
                });
            }
            None if mq && self.pin_mq == Pin::On => bail!(
                "ragged_attention: mq pinned, but it takes no {} heads or {} streams",
                d.heads,
                blocks.len()
            ),
            _ => {}
        }
        let win = match blocks {
            [one] => (*one).clone(),
            _ => ops::concatenate(blocks, 1)?,
        };
        let total = layout.total();
        let nws = vec![total; rows];
        let windows = (Windows::Ragged { total }, &win, &layout.wi, &nws[..]);
        let oq = self.merge(&self.scores(q, windows, parts)?, sink, cos, sin)?;
        Ok(Attended::Rows(oq))
    }

    /// `attn_scores_bq` for R = q.shape[0] queries: `windows` is the layout, the window rows, the wi and each
    /// query's window row count (NW).
    fn scores<'a>(
        &'a self,
        q: &Array,
        windows: (Windows, &Array, &'a Array, &[usize]),
        parts: Option<&'a CompressedParts>,
    ) -> Result<Scored<'a>> {
        let (layout, win, wi, nws) = windows;
        let (d, w) = (&self.dims, self.window);
        let rows = rows_of(q, d.heads * d.head_dim, "attention: q")?;
        let none = vec![0usize; rows];
        let (pooled, ci, ncs, cs, offs, cmax) = match parts {
            Some(p) => {
                ensure!(
                    p.rows() == rows,
                    "window_attention: compressed parts of {} queries for {rows}",
                    p.rows()
                );
                (
                    p.pooled.as_ref(),
                    &p.ci,
                    &p.ncs[..],
                    &p.cs[..],
                    &p.offs[..],
                    p.cmax,
                )
            }
            None => (None, &self.dummy_i32, &none[..], &none[..], &none[..], 1),
        };
        let nbs: Vec<usize> = cs.iter().map(|&c| key_blocks(w, c)).collect();
        let nbmax = nbs.iter().copied().max().unwrap_or(1);
        let meta = (0..rows)
            .flat_map(|r| [w, cs[r], nws[r], ncs[r], nbs[r], offs[r], cmax, nbmax])
            .map(int)
            .collect::<Result<Vec<i32>>>()?;
        let meta = Array::from_slice(&meta, &[int(rows)?, 8]);
        let shape = BqShape {
            rows,
            window: w,
            pooled: pooled.map_or(0, |p| p.shape()[0] as usize),
            cmax: if parts.is_some() { cmax } else { 0 },
            nbmax,
            windows: layout,
        };
        let pooled = pooled.unwrap_or(&self.dummy_u8);
        let inputs = [q, win, pooled, wi, ci, &meta, &self.scalep];
        let spec = attn_scores_spec(d, &shape)?;
        let [s, bmax] = outs(&self.scores, spec.call(&self.scores, &inputs)?)?;
        Ok(Scored {
            shape,
            window: win.clone(),
            pooled,
            wi,
            ci,
            meta,
            s,
            bmax,
        })
    }

    /// `attn_pv_bq` and `o_merge_bq` of the scored queries `x` -> act_quant(o) f32 [R, heads·head_dim].
    fn merge(&self, x: &Scored<'_>, sink: &Array, cos: &Array, sin: &Array) -> Result<Array> {
        let d = &self.dims;
        let (rows, nbmax) = (x.shape.rows, x.shape.nbmax);
        let spec = attn_pv_spec(d, &x.shape)?;
        let [pv, den] = outs(&self.pv, spec.call(&self.pv, &x.pv_inputs())?)?;
        let inputs = [&pv, &den, &x.bmax, sink, &x.meta, cos, sin];
        let spec = o_merge_spec(d, rows, nbmax)?;
        let [oq] = outs(&self.o_merge, spec.call(&self.o_merge, &inputs)?)?;
        ops::reshape(&oq, &[int(rows)?, int(d.heads * d.head_dim)?])
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::kernels::attn::AttnKernels;
    use crate::kernels::attn::tests::{
        REDUCED_NORM_EPS, REDUCED_TP2, Rng, act_quant, angles, bf, bf16_array, floats, pooled_rows,
        window_rows,
    };
    use crate::kernels::census::{self, dspark_calls, input, ints3, recorded, template};
    use crate::kernels::hc::{AttnInWeights, HcKernels};
    use leo_mlx::test::gpu_lock;
    use serde_json::Value;
    use std::collections::{BTreeMap, BTreeSet};

    /// The reduced model's (tp2-random, the census model) hyper-connection dims.
    pub const REDUCED: HcDims = HcDims {
        hc: 4,
        dim: 5120,
        sinkhorn_iters: 20,
        norm_eps: 1e-20,
        hc_eps: 1e-6,
    };
    pub const WINDOW: usize = 128;

    // ---- the census (kernels/manifest-dspark.json) ----

    /// A constant input's recorded value as f32 bits (None: not a constant).
    fn const_bits(c: &Value, name: &str) -> Option<Vec<u32>> {
        input(c, name)["value"].as_array().map(|a| {
            a.iter()
                .map(|x| (x.as_f64().unwrap() as f32).to_bits())
                .collect()
        })
    }

    fn dim0(c: &Value, name: &str) -> usize {
        input(c, name)["shape"][0].as_u64().unwrap() as usize
    }

    /// Whether the call is recorded at a verify block (`d300:verify_R5:L31`).
    fn at_verify(c: &Value) -> bool {
        c["at"]
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a.as_str().unwrap().contains(":verify_R"))
    }

    #[test]
    fn definitions_match_manifest() {
        let m = census::dspark();
        for def in DEFS {
            census::check_def(m, def);
        }
    }

    /// Every recorded call of the seven kernels (all parts, depths, layers, R = 1 .. 6) is the call our spec makes.
    #[test]
    fn specs_match_every_recorded_call() {
        let (h, d) = (REDUCED, REDUCED_TP2);
        let eps = vec![h.norm_eps.to_bits()];
        let hc_eps = vec![h.hc_eps.to_bits()];
        let zeros = vec![0u32; DUMMY_LEN];
        // kernel -> rows seen at verify blocks
        let mut verify_rows: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();
        let mut seen = |name: &'static str, c: &Value, rows: usize| {
            if at_verify(c) {
                verify_rows.entry(name).or_default().insert(rows);
            }
        };
        let mut posts = BTreeSet::new();
        for c in dspark_calls(MIX_PARTIAL.name) {
            let rows = dim0(c, "res_all");
            let post = template(&c["template"]).contains(&("POST", TArg::Bool(true)));
            assert_eq!(mix_partial_spec(&h, rows, post).unwrap(), recorded(c));
            if !post {
                for name in ["sub_all", "post_all", "comb_all"] {
                    assert_eq!(const_bits(c, name).unwrap(), zeros, "{name}");
                }
            }
            posts.insert(post);
            seen(MIX_PARTIAL.name, c, rows);
        }
        assert_eq!(posts.len(), 2, "POST false and true");
        for def in [&MIX_FINAL_PARTS, &MIX_FINAL] {
            for c in dspark_calls(def.name) {
                let rows = ints3(&c["grid"])[1] as usize;
                let spec = mix_final_spec(&h, rows);
                assert_eq!(spec.unwrap(), recorded(c), "{}", def.name);
                assert_eq!(const_bits(c, "eps").unwrap(), eps);
                assert_eq!(const_bits(c, "hc_eps").unwrap(), hc_eps);
                seen(def.name, c, rows);
            }
        }
        for c in dspark_calls(ATTN_MID.name) {
            let rows = dim0(c, "qa_all");
            assert_eq!(attn_mid_spec(&d, rows).unwrap(), recorded(c));
            assert_eq!(const_bits(c, "eps").unwrap(), eps);
            seen(ATTN_MID.name, c, rows);
        }
        let scalep = vec![scalep_value(d.head_dim).to_bits()];
        let mut compressed = BTreeSet::new();
        for (def, spec) in [
            (
                &ATTN_SCORES,
                attn_scores_spec as fn(&AttnDims, &BqShape) -> Result<Spec>,
            ),
            (&ATTN_PV, attn_pv_spec),
        ] {
            for c in dspark_calls(def.name) {
                let rows = dim0(c, "meta_all");
                let pooled = match const_bits(c, "pooled_all") {
                    Some(v) => {
                        assert_eq!(v, zeros, "pooled dummy");
                        0
                    }
                    None => dim0(c, "pooled_all"),
                };
                let cmax = match const_bits(c, "ci_all") {
                    Some(v) => {
                        assert_eq!(v, zeros, "ci dummy");
                        0
                    }
                    None => input(c, "ci_all")["shape"][1].as_u64().unwrap() as usize,
                };
                // the widest query has cmax indices; with no compressed part every query has none
                let s = BqShape {
                    rows,
                    window: WINDOW,
                    pooled,
                    cmax,
                    nbmax: key_blocks(WINDOW, cmax),
                    windows: Windows::Block,
                };
                assert_eq!(spec(&d, &s).unwrap(), recorded(c), "{} {s:?}", def.name);
                if def.name == ATTN_SCORES.name {
                    assert_eq!(const_bits(c, "scalep").unwrap(), scalep);
                }
                compressed.insert((pooled > 0, cmax > 0));
                seen(def.name, c, rows);
            }
        }
        // window-only layers, and layers with a compressed part
        assert!(compressed.contains(&(false, false)) && compressed.contains(&(true, true)));
        for c in dspark_calls(O_MERGE.name) {
            let rows = dim0(c, "meta_all");
            let nbmax = dim0(c, "DEN_all") / (rows * d.heads);
            assert_eq!(o_merge_spec(&d, rows, nbmax).unwrap(), recorded(c));
            seen(O_MERGE.name, c, rows);
        }
        // every verify kernel is recorded at every block size R = 2 .. 6
        let all: BTreeSet<usize> = (2..=6).collect();
        for def in [
            &MIX_PARTIAL,
            &MIX_FINAL_PARTS,
            &ATTN_MID,
            &ATTN_SCORES,
            &ATTN_PV,
            &O_MERGE,
        ] {
            assert_eq!(verify_rows.get(def.name), Some(&all), "{}", def.name);
        }
    }

    #[test]
    fn rejects_bad_dims() {
        assert!(mix_partial_spec(&HcDims { hc: 2, ..REDUCED }, 2, false).is_err());
        assert!(
            mix_final_spec(
                &HcDims {
                    dim: 5000,
                    ..REDUCED
                },
                2
            )
            .is_err()
        );
        assert!(mix_partial_spec(&REDUCED, 0, false).is_err());
        assert_eq!(key_blocks(128, 0), 2);
        assert_eq!(key_blocks(0, 0), 1);
        assert_eq!(key_blocks(128, 151), 5);
        assert_eq!(key_blocks(128, 512), 10);
    }

    // ---- GPU: the R-row kernels against R single-row calls and the decode kernels, bit for bit ----

    pub fn bits(a: &Array) -> Vec<u32> {
        match a.dtype() {
            Dtype::F32 => a
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect(),
            Dtype::BF16 => a
                .to_vec::<half::bf16>()
                .unwrap()
                .iter()
                .map(|x| u32::from(x.to_bits()))
                .collect(),
            Dtype::U8 => a
                .to_vec::<u8>()
                .unwrap()
                .into_iter()
                .map(u32::from)
                .collect(),
            dt => panic!("bits of {dt:?}"),
        }
    }

    /// Row r of a [rows, ..] array, as [1, ..].
    fn row(a: &Array, r: usize) -> Array {
        let s = a.shape();
        let mut start = vec![0; s.len()];
        let mut stop = s.clone();
        start[0] = r as i32;
        stop[0] = r as i32 + 1;
        ops::slice(a, &start, &stop, &vec![1; s.len()]).unwrap()
    }

    /// Row r of a [rows, n] array as a flat [n].
    fn flat_row(a: &Array, r: usize) -> Array {
        ops::reshape(&row(a, r), &[-1]).unwrap()
    }

    pub fn f32_array(v: &[f32], shape: &[usize]) -> Array {
        let s: Vec<i32> = shape.iter().map(|&x| x as i32).collect();
        Array::from_slice(v, &s)
    }

    pub fn bf_array(v: &[f32], shape: &[usize]) -> Array {
        let s: Vec<i32> = shape.iter().map(|&x| x as i32).collect();
        bf16_array(v, &s)
    }

    /// Uniform in [lo, hi).
    fn uniforms(rng: &mut Rng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n)
            .map(|_| lo + (hi - lo) * (rng.uniform() + 1.0) / 2.0)
            .collect()
    }

    pub struct MixInputs {
        pub res: Array,
        pub pre: Array,
        pub hc_fn: Array,
        pub scale: Array,
        pub base: Array,
        pub norm: Array,
        pub sub: Array,
        pub post: Array,
        pub comb: Array,
    }

    impl MixInputs {
        pub fn new(rng: &mut Rng, rows: usize) -> Self {
            let d = REDUCED;
            let (hc, dim, mix) = (d.hc, d.dim, d.mix());
            Self {
                res: bf_array(
                    &uniforms(rng, rows * hc * dim, -2.0, 2.0),
                    &[rows, hc * dim],
                ),
                pre: f32_array(&uniforms(rng, rows * hc, 0.1, 1.0), &[rows, hc]),
                hc_fn: f32_array(
                    &uniforms(rng, mix * hc * dim, -0.02, 0.02),
                    &[mix, hc * dim],
                ),
                scale: f32_array(&uniforms(rng, 3, 0.2, 1.0), &[3]),
                base: f32_array(&uniforms(rng, mix, -0.5, 0.5), &[mix]),
                norm: bf_array(&uniforms(rng, dim, 0.5, 1.5), &[dim]),
                sub: bf_array(&uniforms(rng, rows * dim, -1.0, 1.0), &[rows, dim]),
                post: f32_array(&uniforms(rng, rows * hc, 0.0, 2.0), &[rows, hc]),
                comb: f32_array(&uniforms(rng, rows * hc * hc, 0.0, 1.0), &[rows, hc * hc]),
            }
        }

        pub fn weights(&self) -> MixWeights<'_> {
            MixWeights {
                hc_fn: &self.hc_fn,
                hc_scale: &self.scale,
                hc_base: &self.base,
                norm: &self.norm,
            }
        }

        pub fn posted(&self) -> Posted<'_> {
            Posted {
                sub: &self.sub,
                post: &self.post,
                comb: &self.comb,
            }
        }
    }

    /// verify's mix (parts layout) and mix_nb (row-major) give the same coefficients, x, xq and h; each row equals
    /// a one-row call; with and without POST.
    #[test]
    fn mix_variants_and_rows_agree() {
        let _g = gpu_lock();
        let d = REDUCED;
        let (hc, mix) = (d.hc, d.mix());
        let k = MixKernels::new(d).unwrap();
        let rows = 3;
        let x = MixInputs::new(&mut Rng(0x5eed_0b01), rows);
        for post in [false, true] {
            let posted = post.then(|| x.posted());
            let a = k.mix(&x.res, &x.pre, x.weights(), posted).unwrap();
            let b = k.mix_nb(&x.res, &x.pre, x.weights(), posted).unwrap();
            assert_eq!(a.pre.shape(), [rows as i32, hc as i32]);
            assert_eq!(a.post.shape(), [rows as i32, hc as i32]);
            assert_eq!(a.comb.shape(), [rows as i32, (hc * hc) as i32]);
            assert_eq!(b.coef.shape(), [rows as i32, mix as i32]);
            let coef = bits(&b.coef);
            let (pre, po, comb) = (bits(&a.pre), bits(&a.post), bits(&a.comb));
            for r in 0..rows {
                let c = &coef[r * mix..(r + 1) * mix];
                assert_eq!(&pre[r * hc..(r + 1) * hc], &c[..hc], "pre row {r}");
                assert_eq!(&po[r * hc..(r + 1) * hc], &c[hc..2 * hc], "post row {r}");
                assert_eq!(
                    &comb[r * hc * hc..(r + 1) * hc * hc],
                    &c[2 * hc..],
                    "comb row {r}"
                );
            }
            assert!(bits(&a.x) == bits(&b.x), "x");
            assert!(bits(&a.xq) == bits(&b.xq), "xq");
            assert!(bits(&a.h) == bits(&b.h), "h");
            if post {
                assert!(bits(&b.h) != bits(&x.res), "POST rewrites h");
            } else {
                assert!(bits(&b.h) == bits(&x.res), "h is the input");
            }
            for r in 0..rows {
                let (sub, po, comb) = (row(&x.sub, r), row(&x.post, r), row(&x.comb, r));
                let one = Posted {
                    sub: &sub,
                    post: &po,
                    comb: &comb,
                };
                let s = k
                    .mix_nb(
                        &row(&x.res, r),
                        &row(&x.pre, r),
                        x.weights(),
                        post.then_some(one),
                    )
                    .unwrap();
                assert!(bits(&s.coef) == bits(&row(&b.coef, r)), "coef row {r}");
                assert!(bits(&s.x) == bits(&row(&b.x, r)), "x row {r}");
                assert!(bits(&s.xq) == bits(&row(&b.xq, r)), "xq row {r}");
                assert!(bits(&s.h) == bits(&row(&b.h, r)), "h row {r}");
            }
        }
    }

    /// `leo_verify_mix_final_parts` reads its row count from its input: at every count of a verify, one row of each kind of
    /// coefficient after another, with `mix_nb`'s values.
    #[test]
    fn mix_parts_at_every_row_count() {
        let _g = gpu_lock();
        let (hc, dim, mix) = (REDUCED.hc, REDUCED.dim, REDUCED.mix());
        let k = MixKernels::new(REDUCED).unwrap();
        let max = crate::dspark::verify::MAX_ROWS;
        let x = MixInputs::new(&mut Rng(0x5eed_0b06), max);
        let b = k.mix_nb(&x.res, &x.pre, x.weights(), None).unwrap();
        let (coef, bx, bxq) = (bits(&b.coef), bits(&b.x), bits(&b.xq));
        for n in 1..=max {
            let first = |a: &Array| {
                let w = a.shape()[1];
                ops::slice(a, &[0, 0], &[n as i32, w], &[1, 1]).unwrap()
            };
            let a = k
                .mix(&first(&x.res), &first(&x.pre), x.weights(), None)
                .unwrap();
            let part = |from: usize, to: usize| -> Vec<u32> {
                let rows = coef.chunks(mix).take(n);
                rows.flat_map(|c| &c[from..to]).copied().collect()
            };
            assert!(bits(&a.pre) == part(0, hc), "{n} rows: pre");
            assert!(bits(&a.post) == part(hc, 2 * hc), "{n} rows: post");
            assert!(bits(&a.comb) == part(2 * hc, mix), "{n} rows: comb");
            assert!(bits(&a.x) == bx[..n * dim], "{n} rows: x");
            assert!(bits(&a.xq) == bxq[..n * dim], "{n} rows: xq");
        }
    }

    /// Each row of the R-row attention mix equals single-token decode's (mix_partial_b at one row, then the folded
    /// attn_in fold, which holds mix_final_b's coefficient code) in coef and xn, and xq is act_quant(x).
    #[test]
    fn mix_rows_match_decode() {
        let _g = gpu_lock();
        let d = REDUCED;
        let (q_lora, head_dim) = (REDUCED_TP2.q_lora, REDUCED_TP2.head_dim);
        let k = MixKernels::new(d).unwrap();
        let hk = HcKernels::new(d).unwrap();
        let rows = 3;
        let mut rng = Rng(0x5eed_0b02);
        let x = MixInputs::new(&mut rng, rows);
        let words =
            |rng: &mut Rng, n: usize| -> Vec<u32> { (0..n).map(|_| rng.step() as u32).collect() };
        let scales = |rng: &mut Rng, n: usize| -> Vec<u8> {
            (0..n).map(|_| 110 + rng.below(5) as u8).collect()
        };
        let mat = |rng: &mut Rng, n: usize| {
            (
                Array::from_slice(&words(rng, n * d.dim / 4), &[n as i32, (d.dim / 4) as i32]),
                Array::from_slice(
                    &scales(rng, n * d.dim / 32),
                    &[n as i32, (d.dim / 32) as i32],
                ),
            )
        };
        let (wq_a, wq_a_s) = mat(&mut rng, q_lora);
        let (wkv, wkv_s) = mat(&mut rng, head_dim);
        let w = AttnInWeights {
            attn_norm: &x.norm,
            hc_attn_scale: &x.scale,
            hc_attn_base: &x.base,
            wq_a: &wq_a,
            wq_a_scales: &wq_a_s,
            wkv: &wkv,
            wkv_scales: &wkv_s,
        };
        let b = k.mix_nb(&x.res, &x.pre, x.weights(), None).unwrap();
        for r in 0..rows {
            let (partial, xpre) = hk
                .mix_partial_attn(&flat_row(&x.res, r), &x.hc_fn, &flat_row(&x.pre, r))
                .unwrap();
            let one = hk.attn_in(&partial, &xpre, &w, true).unwrap();
            assert!(
                bits(&one.coef) == bits(&flat_row(&b.coef, r)),
                "coef row {r}"
            );
            assert!(
                bits(one.xn.as_ref().unwrap()) == bits(&flat_row(&b.x, r)),
                "xn row {r}"
            );
            let xq = act_quant(&floats(&flat_row(&b.x, r)));
            let want: Vec<u32> = xq.iter().map(|v| v.to_bits()).collect();
            assert!(bits(&flat_row(&b.xq, r)) == want, "xq row {r}");
        }
        assert!(floats(&b.coef).iter().all(|v| v.is_finite()));
    }

    fn verify_kernels() -> VerifyAttnKernels {
        VerifyAttnKernels::new(REDUCED_TP2, REDUCED, WINDOW).unwrap()
    }

    /// attn_mid_b's rows equal decode's single-row attn_mid, bit for bit.
    #[test]
    fn attn_mid_rows_match_decode() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let (qr, hd, half) = (d.q_lora, d.head_dim, d.rope_dim / 2);
        let rows = 3;
        let mut rng = Rng(0x5eed_0b03);
        let qa = bf_array(&rng.uniforms(rows * qr, 3.0), &[rows, qr]);
        let kv = bf_array(&rng.uniforms(rows * hd, 3.0), &[rows, hd]);
        let qnw: Vec<f32> = (0..qr).map(|_| bf(1.0 + rng.uniform() * 0.5)).collect();
        let kvnw: Vec<f32> = (0..hd).map(|_| bf(1.0 + rng.uniform() * 0.5)).collect();
        let (qnw, kvnw) = (bf_array(&qnw, &[qr]), bf_array(&kvnw, &[hd]));
        let t = rng.uniforms(rows * half, 3.0);
        let cos = f32_array(
            &t.iter().map(|x| x.cos()).collect::<Vec<_>>(),
            &[rows, half],
        );
        let sin = f32_array(
            &t.iter().map(|x| x.sin()).collect::<Vec<_>>(),
            &[rows, half],
        );
        let k = verify_kernels();
        let (q_r, q_rq, packed) = k.attn_mid(&qa, &kv, &qnw, &kvnw, &cos, &sin).unwrap();
        assert_eq!(packed.shape(), [rows as i32, d.window_row() as i32]);
        let one = AttnKernels::new(d, REDUCED_NORM_EPS).unwrap();
        for r in 0..rows {
            let (a, b, c) = one
                .attn_mid(
                    &flat_row(&qa, r),
                    &flat_row(&kv, r),
                    &qnw,
                    &kvnw,
                    &flat_row(&cos, r),
                    &flat_row(&sin, r),
                )
                .unwrap();
            assert!(bits(&a) == bits(&flat_row(&q_r, r)), "qr row {r}");
            assert!(bits(&b) == bits(&flat_row(&q_rq, r)), "qrq row {r}");
            assert!(bits(&c) == bits(&flat_row(&packed, r)), "packed row {r}");
        }
    }

    /// Random indices into n rows, with unset (-1) and out-of-range ones.
    pub fn indices(rng: &mut Rng, count: usize, n: usize) -> Vec<i32> {
        (0..count)
            .map(|_| rng.below(n as u64 + 3) as i32 - 1)
            .collect()
    }

    /// The R queries' in-place window attention equals R single-query split attentions (decode's attn_scores and the folded
    /// fused pv_merge) over rows j + 1 .. j + window, bit for bit: without compression, with one pooled array for
    /// the block (mode C) and with per-token pooled rows (mode B, gathered).
    #[test]
    fn window_attention_matches_single_queries() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let (hd, half, prow) = (d.heads * d.head_dim, d.rope_dim / 2, d.pooled_row());
        let k = verify_kernels();
        let one = AttnKernels::new(d, REDUCED_NORM_EPS).unwrap();
        let wi = ops::arange(0.0, WINDOW as f64, 1.0, Dtype::I32).unwrap();
        for rows in [2, 5] {
            let mut rng = Rng(0x5eed_0b04 + rows as u64);
            let q: Vec<f32> = rng.uniforms(rows * hd, 0.3).into_iter().map(bf).collect();
            let q = bf_array(&q, &[rows, hd]);
            let sink = f32_array(&rng.uniforms(d.heads, 2.0), &[d.heads]);
            let t = rng.uniforms(rows * half, 3.0);
            let cos = f32_array(
                &t.iter().map(|x| x.cos()).collect::<Vec<_>>(),
                &[rows, half],
            );
            let sin = f32_array(
                &t.iter().map(|x| x.sin()).collect::<Vec<_>>(),
                &[rows, half],
            );
            let (wb, _) = window_rows(&mut rng, &d, WINDOW + rows);
            let block = Array::from_slice(&wb, &[1, (WINDOW + rows) as i32, d.window_row() as i32]);
            // mode C: one pooled array, 6 indices per query
            let nb = 7;
            let (pb, _) = pooled_rows(&mut rng, &d, nb);
            let pooled = Array::from_slice(&pb, &[1, nb as i32, prow as i32]);
            let ci = indices(&mut rng, rows * 6, nb);
            let ci = Array::from_slice(&ci, &[1, rows as i32, 6]);
            // mode B: each query its own rows and index count (one query without rows, one without indices)
            let tok: Vec<(Array, Array)> = (0..rows)
                .map(|j| {
                    let (n, cnt) = [(5, 4), (0, 3), (9, 0), (3, 6), (4, 2)][j];
                    let (pb, _) = pooled_rows(&mut rng, &d, n);
                    let p = Array::from_slice(&pb, &[1, n as i32, prow as i32]);
                    let i = Array::from_slice(&indices(&mut rng, cnt, n), &[1, 1, cnt as i32]);
                    (p, i)
                })
                .collect();
            let per: Vec<(&Array, &Array)> = tok.iter().map(|(p, i)| (p, i)).collect();
            let cases = [
                ("window", None),
                (
                    "block",
                    Some(CompressedParts::block(&pooled, &ci, rows).unwrap()),
                ),
                ("per-token", Some(CompressedParts::per_token(&per).unwrap())),
            ];
            let ci2 = ops::reshape(&ci, &[rows as i32, 6]).unwrap();
            for (case, parts) in &cases {
                let oq = k
                    .window_attention(&q, &block, parts.as_ref(), &sink, &cos, &sin)
                    .unwrap();
                assert_eq!(oq.shape(), [rows as i32, hd as i32]);
                for (j, &(pj, ij)) in per.iter().enumerate() {
                    let win = ops::slice(
                        &block,
                        &[0, j as i32 + 1, 0],
                        &[1, (j + 1 + WINDOW) as i32, d.window_row() as i32],
                        &[1, 1, 1],
                    )
                    .unwrap();
                    let ci_j = row(&ci2, j);
                    let (p, i): (Option<&Array>, Option<&Array>) = match *case {
                        "window" => (None, None),
                        "block" => (Some(&pooled), Some(&ci_j)),
                        _ => (
                            (pj.shape()[1] > 0).then_some(pj),
                            (ij.shape()[2] > 0).then_some(ij),
                        ),
                    };
                    let want = one
                        .split_attention(
                            &flat_row(&q, j),
                            &win,
                            p,
                            &wi,
                            i,
                            &sink,
                            &flat_row(&cos, j),
                            &flat_row(&sin, j),
                        )
                        .unwrap();
                    let got = flat_row(&oq, j);
                    assert!(bits(&got) == bits(&want), "R {rows} {case}: query {j}");
                }
            }
        }
    }

    /// B queries of B sequences, each over its own window (any fill: the new row alone, part full, full, full plus the
    /// new row) and its own compressed rows (none, a few, top-k; pooled arrays of any size, with unset and out-of-range
    /// indices), equal B decode split attentions on each sequence alone, bit for bit; with and without the compressed
    /// part, B = 1 ..= 8.
    #[test]
    fn seq_attention_matches_split() {
        use crate::decode::attn::window_idx;
        use crate::kernels::attn::tests::rel_l2;
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let (hd, half, row, prow) = (
            d.heads * d.head_dim,
            d.rope_dim / 2,
            d.window_row(),
            d.pooled_row(),
        );
        let k = verify_kernels();
        let one = AttnKernels::new(d, REDUCED_NORM_EPS).unwrap();
        // (window rows nw, pooled rows n, index count cs) of the sequences
        let seqs = [
            (1, 0, 0),
            (15, 40, 37),
            (128, 1000, 512),
            (129, 600, 512),
            (129, 3, 37),
            (2, 7, 0),
            (65, 0, 300),
            (129, 520, 512),
        ];
        let (mut worst_l2, mut worst_abs, mut differ) = (0.0f64, 0.0f32, Vec::new());
        for b in 1..=8usize {
            let mut rng = Rng(0x5eed_0c00 + b as u64);
            let q: Vec<f32> = rng.uniforms(b * hd, 0.3).into_iter().map(bf).collect();
            let q = bf_array(&q, &[b, hd]);
            let sink = f32_array(&rng.uniforms(d.heads, 2.0), &[d.heads]);
            let t = rng.uniforms(b * half, 3.0);
            let cos = f32_array(&t.iter().map(|x| x.cos()).collect::<Vec<_>>(), &[b, half]);
            let sin = f32_array(&t.iter().map(|x| x.sin()).collect::<Vec<_>>(), &[b, half]);
            let (mut wbytes, mut wis, mut nws) = (Vec::new(), Vec::new(), Vec::new());
            let (mut kvs, mut tok) = (Vec::new(), Vec::new());
            for j in 0..b {
                let (nw, n, cs) = seqs[(j + b) % seqs.len()];
                let (kb, _) = window_rows(&mut rng, &d, nw);
                kvs.push(Array::from_slice(&kb, &[1, nw as i32, row as i32]));
                wbytes.extend(&kb);
                wbytes.resize((j + 1) * (WINDOW + 1) * row, 0);
                wis.extend(window_idx(WINDOW, nw - 1));
                nws.push(nw);
                let (pb, _) = pooled_rows(&mut rng, &d, n);
                let p = Array::from_slice(&pb, &[1, n as i32, prow as i32]);
                let i = Array::from_slice(&indices(&mut rng, cs, n), &[1, 1, cs as i32]);
                tok.push((p, i));
            }
            let windows = Array::from_slice(&wbytes, &[b as i32, (WINDOW + 1) as i32, row as i32]);
            let wis = Array::from_slice(&wis, &[b as i32, WINDOW as i32]);
            let per: Vec<(&Array, &Array)> = tok.iter().map(|(p, i)| (p, i)).collect();
            for compressed in [false, true] {
                let parts = compressed.then(|| CompressedParts::per_token(&per).unwrap());
                let oq = k
                    .seq_attention(&q, &windows, &wis, &nws, parts.as_ref(), &sink, &cos, &sin)
                    .unwrap();
                assert_eq!(oq.shape(), [b as i32, hd as i32]);
                for (j, (p, i)) in per.iter().enumerate() {
                    let wi = Array::from_slice(&window_idx(WINDOW, nws[j] - 1), &[WINDOW as i32]);
                    let want = one
                        .split_attention(
                            &flat_row(&q, j),
                            &kvs[j],
                            compressed.then_some(*p),
                            &wi,
                            compressed.then_some(*i),
                            &sink,
                            &flat_row(&cos, j),
                            &flat_row(&sin, j),
                        )
                        .unwrap();
                    let got = flat_row(&oq, j);
                    if bits(&got) != bits(&want) {
                        let (g, w) = (floats(&got), floats(&want));
                        let abs = g
                            .iter()
                            .zip(&w)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        worst_l2 = worst_l2.max(rel_l2(&g, &w));
                        worst_abs = worst_abs.max(abs);
                        differ.push((b, j, compressed, seqs[(j + b) % seqs.len()]));
                    }
                }
            }
        }
        assert!(
            differ.is_empty(),
            "rows differ (B, row, compressed, (nw, n, cs)): {differ:?}; worst rel L2 {worst_l2:e}, max |d| {worst_abs:e}"
        );
    }

    /// Random ragged streams for [`ragged_attention_matches_each_stream`] and the timing: per stream (R, its block u8
    /// [1, window + R, row], its compressed part: `kind` 0 none, 1 one pooled array (mode C), 2 per token (mode B)).
    fn ragged_streams(
        rng: &mut Rng,
        rs: &[usize],
        kinds: &[u8],
        pooled_n: usize,
        cs: usize,
    ) -> Vec<(usize, Array, Option<CompressedParts>)> {
        let d = REDUCED_TP2;
        let prow = d.pooled_row() as i32;
        rs.iter()
            .zip(kinds.iter().cycle())
            .map(|(&r, &kind)| {
                let (wb, _) = window_rows(rng, &d, WINDOW + r);
                let block =
                    Array::from_slice(&wb, &[1, (WINDOW + r) as i32, d.window_row() as i32]);
                let parts = match kind {
                    0 => None,
                    1 => {
                        let (pb, _) = pooled_rows(rng, &d, pooled_n);
                        let p = Array::from_slice(&pb, &[1, pooled_n as i32, prow]);
                        let ci = indices(rng, r * cs, pooled_n);
                        let ci = Array::from_slice(&ci, &[1, r as i32, cs as i32]);
                        Some(CompressedParts::block(&p, &ci, r).unwrap())
                    }
                    _ => {
                        let tok: Vec<(Array, Array)> = (0..r)
                            .map(|j| {
                                let (n, c) = [(5, 4), (0, 3), (9, 0), (3, 6), (4, 2)][j % 5];
                                let (pb, _) = pooled_rows(rng, &d, n);
                                let p = Array::from_slice(&pb, &[1, n as i32, prow]);
                                let i = Array::from_slice(&indices(rng, c, n), &[1, 1, c as i32]);
                                (p, i)
                            })
                            .collect();
                        let per: Vec<(&Array, &Array)> = tok.iter().map(|(p, i)| (p, i)).collect();
                        Some(CompressedParts::per_token(&per).unwrap())
                    }
                };
                (r, block, parts)
            })
            .collect()
    }

    /// The rows `q`, `cos`, `sin` of N queries: q bf16 [N, heads · head_dim], cos / sin f32 [N, rope_dim / 2].
    fn queries(rng: &mut Rng, n: usize) -> (Array, Array, Array) {
        let d = REDUCED_TP2;
        let (hd, half) = (d.heads * d.head_dim, d.rope_dim / 2);
        let q: Vec<f32> = rng.uniforms(n * hd, 0.3).into_iter().map(bf).collect();
        let t = rng.uniforms(n * half, 3.0);
        (
            bf_array(&q, &[n, hd]),
            f32_array(&t.iter().map(|x| x.cos()).collect::<Vec<_>>(), &[n, half]),
            f32_array(&t.iter().map(|x| x.sin()).collect::<Vec<_>>(), &[n, half]),
        )
    }

    /// Rows lo .. hi of a [N, w] array.
    fn rows_range(a: &Array, lo: usize, hi: usize) -> Array {
        let w = a.shape()[1];
        ops::slice(a, &[lo as i32, 0], &[hi as i32, w], &[1, 1]).unwrap()
    }

    /// One ragged call over several streams' blocks (each its own R, window and compressed part: none, one pooled
    /// array as mode C, per token as mode B, mixed in one call) equals each stream's own `window_attention`, bit for
    /// bit, at B = 1 ..= 8 and N up to 32.
    #[test]
    fn ragged_attention_matches_each_stream() {
        let _g = gpu_lock();
        let k = verify_kernels();
        let d = REDUCED_TP2;
        let cases: [(&[usize], &[u8]); 7] = [
            (&[3], &[1]),
            (&[2, 5], &[1, 2]),
            (&[1, 1, 1], &[2]),
            (&[6, 5, 5, 4, 3, 2], &[1, 2]),
            (&[4, 4, 4, 4, 4, 4, 4, 4], &[2, 1, 1]),
            (&[16, 16], &[1]),
            (&[3, 7, 1, 9, 2], &[0]),
        ];
        for (c, (rs, kinds)) in cases.iter().enumerate() {
            let mut rng = Rng(0x5eed_0d00 + c as u64);
            let n: usize = rs.iter().sum();
            let streams = ragged_streams(&mut rng, rs, kinds, 40, 7);
            let (q, cos, sin) = queries(&mut rng, n);
            let sink = f32_array(&rng.uniforms(d.heads, 2.0), &[d.heads]);
            let blocks: Vec<&Array> = streams.iter().map(|s| &s.1).collect();
            let parts: Vec<&CompressedParts> =
                streams.iter().filter_map(|s| s.2.as_ref()).collect();
            let joined = (!parts.is_empty()).then(|| CompressedParts::concat(&parts).unwrap());
            let layout = RaggedLayout::new(WINDOW, rs).unwrap();
            let oq = k
                .ragged_attention(
                    &q,
                    &layout,
                    &blocks,
                    joined.as_ref(),
                    &sink,
                    &cos,
                    &sin,
                    None,
                )
                .and_then(Attended::rows)
                .unwrap();
            let mut o = 0;
            for (i, (r, block, part)) in streams.iter().enumerate() {
                let want = k
                    .window_attention(
                        &rows_range(&q, o, o + r),
                        block,
                        part.as_ref(),
                        &sink,
                        &rows_range(&cos, o, o + r),
                        &rows_range(&sin, o, o + r),
                    )
                    .unwrap();
                assert!(
                    bits(&rows_range(&oq, o, o + r)) == bits(&want),
                    "case {c} {rs:?}: stream {i}"
                );
                // the stream's part with only its selected rows reads the same
                let gathered = part.as_ref().map(|p| p.gathered().unwrap());
                let alone = k
                    .window_attention(
                        &rows_range(&q, o, o + r),
                        block,
                        gathered.as_ref(),
                        &sink,
                        &rows_range(&cos, o, o + r),
                        &rows_range(&sin, o, o + r),
                    )
                    .unwrap();
                assert!(
                    bits(&alone) == bits(&want),
                    "case {c} {rs:?}: stream {i} gathered"
                );
                o += r;
            }
        }
    }

    #[test]
    fn window_attention_rejects_bad_inputs() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let (hd, half) = (d.heads * d.head_dim, d.rope_dim / 2);
        let k = verify_kernels();
        let rows = 2;
        let mut rng = Rng(0x5eed_0b05);
        let q = bf_array(&vec![0.0; rows * hd], &[rows, hd]);
        let sink = f32_array(&vec![0.0; d.heads], &[d.heads]);
        let (cos, sin, _, _) = angles(&mut rng, rows * half);
        let (cos, sin) = (
            ops::reshape(&cos, &[rows as i32, half as i32]).unwrap(),
            ops::reshape(&sin, &[rows as i32, half as i32]).unwrap(),
        );
        let block = |n: usize| {
            Array::from_slice(
                &vec![0u8; n * d.window_row()],
                &[1, n as i32, d.window_row() as i32],
            )
        };
        // the block must be the window and then exactly the R rows
        let e = k
            .window_attention(&q, &block(WINDOW + rows + 1), None, &sink, &cos, &sin)
            .unwrap_err();
        assert!(e.to_string().contains("block is"), "{e}");
        // compressed parts of another block size
        let p = Array::from_slice(&vec![0u8; d.pooled_row()], &[1, 1, d.pooled_row() as i32]);
        let i = Array::from_slice(&[0i32; 3], &[1, 3, 1]);
        let parts = CompressedParts::block(&p, &i, 3).unwrap();
        let e = k
            .window_attention(&q, &block(WINDOW + rows), Some(&parts), &sink, &cos, &sin)
            .unwrap_err();
        assert!(e.to_string().contains("compressed parts"), "{e}");
        // q as f32
        let qf = f32_array(&vec![0.0; rows * hd], &[rows, hd]);
        let e = k
            .window_attention(&qf, &block(WINDOW + rows), None, &sink, &cos, &sin)
            .unwrap_err();
        assert!(e.to_string().contains("q_all"), "{e}");
        assert!(
            CompressedParts::block(&p, &i, 2).is_err(),
            "3 rows of indices for 2"
        );
    }

    /// The block table's rows are the one-position tables (`_cos_sin_rows` = stacked `_cos_sin`).
    #[test]
    fn cos_sin_rows_are_positions() {
        use crate::decode::rope::RopeParams;
        let rope = Rope::new(RopeParams {
            dim: 64,
            base: 160000.0,
            original_seq_len: 65536,
            factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        });
        let (cos, sin) = cos_sin_rows(&rope, 1101, 5).unwrap();
        assert_eq!(cos.shape(), [5, 32]);
        for j in 0..5 {
            let (c, s) = rope.cos_sin(1101 + j);
            assert!(bits(&flat_row(&cos, j)) == bits(&c), "cos {j}");
            assert!(bits(&flat_row(&sin, j)) == bits(&s), "sin {j}");
        }
    }
}
