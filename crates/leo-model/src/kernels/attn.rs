//! Decode attention kernels: attn_mid, wqb_rope, the split attention (attn_scores ⊕ the folded attn_pv_merge)
//! and woa, called as oMLX's `decode_fused` / the reference's `fold/attention.py` call them. Every call's setup (inputs,
//! template, grid, threadgroup, outputs) comes from a pure `*_spec` function that the manifest test compares with
//! the census (`kernels/manifest.json`), and each wrapper checks its actual inputs against it.
#![allow(dead_code)] // called by the decode driver

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel};
use leo_tp::{WindowCtx, WindowRole};

use super::def::{KernelDef, Spec, int_template, kernel_file};
/// pv_merge's chunk of 64-key blocks per threadgroup (the reference's `fold/attention.py` CB).
pub(crate) const PV_CB: usize = 10;
/// The 8-element dummies of empty / unused inputs (`DF._dummy`: smaller inputs go to constant address space).
const DUMMY_LEN: usize = 8;

pub(crate) const ATTN_MID: KernelDef = KernelDef {
    name: "v41_decode_attn_mid",
    inputs: &["qa", "kv", "qnw", "kvnw", "cosv", "sinv", "eps"],
    outputs: &["qr", "qrq", "packed"],
    source: kernel_file!("omlx/v41_decode_attn_mid.metal"),
    header: Some(kernel_file!("omlx/headers/decode_kv.h")),
};

pub(crate) const WQB_ROPE: KernelDef = KernelDef {
    name: "v41_decode_wqb_rope_m8g32",
    inputs: &["x", "w", "sc", "bi", "cosv", "sinv"],
    outputs: &["y"],
    source: kernel_file!("omlx/v41_decode_wqb_rope_m8g32.metal"),
    header: Some(kernel_file!("omlx/headers/decode_w_fp8.h")),
};

pub(crate) const ATTN_SCORES: KernelDef = KernelDef {
    name: "v41_decode_attn_scores",
    inputs: &["q", "window", "pooled", "wi", "ci", "meta", "scalep"],
    outputs: &["S", "BMAX"],
    source: kernel_file!("omlx/v41_decode_attn_scores.metal"),
    header: Some(kernel_file!("omlx/headers/decode_kv.h")),
};

pub(crate) const PV_MERGE: KernelDef = KernelDef {
    name: "leo_fold_attn_pv_merge",
    inputs: &[
        "window", "pooled", "wi", "ci", "meta", "S", "BMAX", "sink", "cosv", "sinv",
    ],
    outputs: &["oq"],
    source: kernel_file!("fused/fold_attn_pv_merge.metal"),
    header: Some(kernel_file!("fused/fold_attn_pv_merge.h")),
};

pub(crate) const WOA: KernelDef = KernelDef {
    name: "v41_decode_woa",
    inputs: &["x", "w", "sc"],
    outputs: &["yq"],
    source: kernel_file!("omlx/v41_decode_woa.metal"),
    header: Some(kernel_file!("omlx/headers/decode_helpers.h")),
};

/// All five are built with ensure_row_contiguous = true, atomic_outputs = false (as the census records).
pub(crate) const DEFS: [&KernelDef; 5] = [&ATTN_MID, &WQB_ROPE, &ATTN_SCORES, &PV_MERGE, &WOA];

/// A window kernel (a fused producer): a complete source with the template baked in
/// `kernels/fused/fkp_*.metal`), an edit of the stock metal_kernel `edit_of`.
pub(crate) struct WindowDef {
    pub kernel: KernelDef,
    pub edit_of: &'static str,
    /// The template the source was generated with (the TP=2 instantiation), in recorded order.
    pub baked: &'static [(&'static str, usize)],
    pub count_per_tg: u32,
    pub messages: u32,
}

/// The wo_b GEMV (`DF.gemv_fp8` of the attention output, MXFP8 wo_b) as the fused producer: ya = bf16(wo_b · yq),
/// stored and sent as this rank's partial of the attention output (fused.py:184-197). Two simdgroups per
/// threadgroup each produce one line of 4 rows.
pub(crate) const WO_B: WindowDef = WindowDef {
    kernel: KernelDef {
        name: "leo_fkp_custom_kernel_v41_decode_gemv_fp8_m8g32_m8g32_5120_0_4096_float_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t_bfloat16_t",
        inputs: &["x", "wa", "sa", "ba", "wb", "sb", "bb"],
        outputs: &["ya", "yb"],
        source: kernel_file!(
            "fused/fkp_custom_kernel_v41_decode_gemv_fp8_m8g32_m8g32_5120_0_4096_float_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t_bfloat16_t.metal"
        ),
        header: None,
    },
    edit_of: "v41_decode_gemv_fp8_m8g32_m8g32",
    baked: &[("NA", 5120), ("NB", 0), ("K", 4096)],
    count_per_tg: 2,
    messages: 1,
};

/// This rank's attention dimensions: `heads` and `o_groups` are already divided by `Collective::size()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AttnDims {
    pub q_lora: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub heads: usize,
    pub o_lora: usize,
    pub o_groups: usize,
    /// The model width (hidden size): wo_b's rows, the attention output.
    pub dim: usize,
}

impl AttnDims {
    /// Bytes of one packed window row: fp8 values + one e8m0 scale per 32 (`attn_mid`'s `packed`).
    pub fn window_row(&self) -> usize {
        self.head_dim + self.head_dim / 32
    }

    /// Bytes of one compressed (pooled) row: fp4 values + one e4m3 scale per 16 (the compressor's output).
    pub fn pooled_row(&self) -> usize {
        self.head_dim / 2 + self.head_dim / 16
    }

    /// wo_a's input width per group.
    pub fn woa_k(&self) -> usize {
        self.heads * self.head_dim / self.o_groups
    }

    /// wo_b's input width: this rank's o_groups · o_lora.
    pub fn wo_b_k(&self) -> usize {
        self.o_groups * self.o_lora
    }
}

/// The row counts of one split-attention call: `w` window indices, `cc` compressed indices, `nw` window rows,
/// `nc` pooled rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AttnRows {
    pub w: usize,
    pub cc: usize,
    pub nw: usize,
    pub nc: usize,
}

impl AttnRows {
    /// 64-key blocks: max(1, ceil((w + cc) / 64)).
    pub fn nb(&self) -> usize {
        (self.w + self.cc).div_ceil(64).max(1)
    }

    /// The kernels' meta input: [w, cc, nw, nc, nb].
    pub fn meta(&self) -> [i32; 5] {
        [self.w, self.cc, self.nw, self.nc, self.nb()].map(int)
    }
}

fn int(x: usize) -> i32 {
    i32::try_from(x).expect("dimension fits i32")
}

fn threads(x: usize) -> u32 {
    u32::try_from(x).expect("thread count fits u32")
}

fn v(shape: &[usize], dt: Dtype) -> (Vec<i32>, Dtype) {
    (shape.iter().map(|&x| int(x)).collect(), dt)
}

/// norm_eps as the kernels read it: f32 [1].
pub(crate) fn eps_value(norm_eps: f64) -> f32 {
    norm_eps as f32
}

/// The attention scale head_dim^-0.5, computed in f64 and rounded once to f32 (`DF._const((d**-0.5,))`).
pub(crate) fn scalep_value(head_dim: usize) -> f32 {
    (head_dim as f64).powf(-0.5) as f32
}

/// `DF.attn_mid`: q_norm + act_quant of qa, kv_norm + RoPE + act_quant + packing of the new window row.
pub(crate) fn attn_mid_spec(d: &AttnDims) -> Spec {
    let (qr, hd, rd) = (d.q_lora, d.head_dim, d.rope_dim);
    Spec {
        inputs: vec![
            v(&[qr], Dtype::BF16),
            v(&[hd], Dtype::BF16),
            v(&[qr], Dtype::BF16),
            v(&[hd], Dtype::BF16),
            v(&[rd / 2], Dtype::F32),
            v(&[rd / 2], Dtype::F32),
            v(&[1], Dtype::F32),
        ],
        template: int_template([("QR", int(qr)), ("HD", int(hd)), ("RD", int(rd))]),
        grid: [1024, 1, 1],
        threadgroup: [1024, 1, 1],
        outputs: vec![
            v(&[qr], Dtype::BF16),
            v(&[qr], Dtype::F32),
            v(&[d.window_row()], Dtype::U8),
        ],
    }
}

/// `DF.wqb_rope` (MXFP8 wq_b): q = RoPE(bf16(wq_b · qrq)) for this rank's heads.
pub(crate) fn wqb_rope_spec(d: &AttnDims) -> Spec {
    let (n, k) = (d.heads * d.head_dim, d.q_lora);
    Spec {
        inputs: vec![
            v(&[k], Dtype::F32),
            v(&[n, k / 4], Dtype::U32),
            v(&[n, k / 32], Dtype::U8),
            v(&[DUMMY_LEN], Dtype::F32),
            v(&[d.rope_dim / 2], Dtype::F32),
            v(&[d.rope_dim / 2], Dtype::F32),
        ],
        template: int_template([
            ("N", int(n)),
            ("K", int(k)),
            ("HD", int(d.head_dim)),
            ("RD", int(d.rope_dim)),
        ]),
        grid: [threads(n / 8 * 64), 1, 1],
        threadgroup: [64, 1, 1],
        outputs: vec![v(&[n], Dtype::BF16)],
    }
}

/// The window, pooled, wi, ci and meta inputs shared by attn_scores and pv_merge; empty pooled / ci are dummies.
fn attention_inputs(d: &AttnDims, r: &AttnRows) -> Vec<(Vec<i32>, Dtype)> {
    let pooled = if r.nc == 0 {
        DUMMY_LEN
    } else {
        r.nc * d.pooled_row()
    };
    let ci = if r.cc == 0 { DUMMY_LEN } else { r.cc };
    vec![
        v(&[r.nw * d.window_row()], Dtype::U8),
        v(&[pooled], Dtype::U8),
        v(&[r.w], Dtype::I32),
        v(&[ci], Dtype::I32),
        v(&[5], Dtype::I32),
    ]
}

/// `v41_decode_attn_scores` as the reference's `split_attention` calls it.
pub(crate) fn attn_scores_spec(d: &AttnDims, r: &AttnRows) -> Spec {
    let (h, nb) = (d.heads, r.nb());
    let mut inputs = vec![v(&[h * d.head_dim], Dtype::BF16)];
    inputs.extend(attention_inputs(d, r));
    inputs.push(v(&[1], Dtype::F32));
    Spec {
        inputs,
        template: int_template([("D", int(d.head_dim))]),
        grid: [threads(h / 8 * 1024), threads(nb), 1],
        threadgroup: [1024, 1, 1],
        outputs: vec![v(&[h * nb * 64], Dtype::F32), v(&[h * nb], Dtype::F32)],
    }
}

/// `leo_fold_attn_pv_merge`: attn_pv and o_merge (sink, inverse RoPE, act_quant) in one dispatch.
pub(crate) fn pv_merge_spec(d: &AttnDims, r: &AttnRows) -> Spec {
    let (h, hd, nb) = (d.heads, d.head_dim, r.nb());
    let mut inputs = attention_inputs(d, r);
    inputs.extend([
        v(&[h * nb * 64], Dtype::F32),
        v(&[h * nb], Dtype::F32),
        v(&[h], Dtype::F32),
        v(&[d.rope_dim / 2], Dtype::F32),
        v(&[d.rope_dim / 2], Dtype::F32),
    ]);
    Spec {
        inputs,
        template: int_template([
            ("D", int(hd)),
            ("HD", int(hd)),
            ("RD", int(d.rope_dim)),
            ("CB", int(PV_CB)),
        ]),
        grid: [threads(h / 8 * PV_CB * 64), threads(hd / 32), 1],
        threadgroup: [threads(PV_CB * 64), 1, 1],
        outputs: vec![v(&[h * hd], Dtype::F32)],
    }
}

/// `DF.woa` (wo_a as MXFP8): yq = act_quant(bf16(wo_a_g · oq_g)) per group.
pub(crate) fn woa_spec(d: &AttnDims) -> Spec {
    let (rows, k) = (d.o_groups * d.o_lora, d.woa_k());
    Spec {
        inputs: vec![
            v(&[d.heads * d.head_dim], Dtype::F32),
            v(&[rows, k / 4], Dtype::U32),
            v(&[rows, k / 32], Dtype::U8),
        ],
        template: int_template([("R", int(d.o_lora)), ("K", int(k))]),
        grid: [threads(rows / 32 * 256), 1, 1],
        threadgroup: [256, 1, 1],
        outputs: vec![v(&[rows], Dtype::F32)],
    }
}

/// The wo_b producer (`DF.gemv_fp8(yq, wo_b)` through `DF._pair_inputs`: no second matrix, so wb/sb/bb and the
/// MXFP8 bias ba are dummies and yb is a [1] output nothing writes). Its template is baked into the source.
pub(crate) fn wo_b_spec(d: &AttnDims) -> Spec {
    let (na, k) = (d.dim, d.wo_b_k());
    Spec {
        inputs: vec![
            v(&[k], Dtype::F32),
            v(&[na, k / 4], Dtype::U32),
            v(&[na, k / 32], Dtype::U8),
            v(&[DUMMY_LEN], Dtype::F32),
            v(&[DUMMY_LEN], Dtype::U32),
            v(&[DUMMY_LEN], Dtype::U8),
            v(&[DUMMY_LEN], Dtype::F32),
        ],
        template: vec![],
        grid: [threads(na.div_ceil(8) * 64), 1, 1],
        threadgroup: [64, 1, 1],
        outputs: vec![v(&[na], Dtype::BF16), v(&[1], Dtype::BF16)],
    }
}

/// The template the wo_b producer would need at `d` (NA, NB, K), to compare with the baked one.
pub(crate) fn wo_b_template(d: &AttnDims) -> [(&'static str, usize); 3] {
    [("NA", d.dim), ("NB", 0), ("K", d.wo_b_k())]
}

/// The decode attention kernels and their materialized constants, built once per model.
pub(crate) struct AttnKernels {
    dims: AttnDims,
    attn_mid: MetalKernel,
    wqb_rope: MetalKernel,
    attn_scores: MetalKernel,
    pv_merge: MetalKernel,
    woa: MetalKernel,
    wo_b: MetalKernel,
    eps: Array,
    scalep: Array,
    dummy_f32: Array,
    dummy_u8: Array,
    dummy_i32: Array,
    dummy_u32: Array,
}

impl AttnKernels {
    pub fn new(dims: AttnDims, norm_eps: f64) -> Result<Self> {
        let d = &dims;
        ensure!(
            d.heads.is_multiple_of(8) && d.head_dim == 512,
            "split attention needs 8-head groups and head_dim 512 (PV layout), got {d:?}"
        );
        ensure!(
            d.rope_dim.is_multiple_of(2) && d.rope_dim <= d.head_dim,
            "rope_dim {} / head_dim {}",
            d.rope_dim,
            d.head_dim
        );
        ensure!(
            d.q_lora.is_multiple_of(32),
            "q_lora {} must be a multiple of 32",
            d.q_lora
        );
        ensure!(
            d.o_groups > 0
                && (d.heads * d.head_dim).is_multiple_of(d.o_groups)
                && d.woa_k().is_multiple_of(32)
                && d.o_lora.is_multiple_of(32),
            "o_groups {} / o_lora {} do not tile wo_a",
            d.o_groups,
            d.o_lora
        );
        let baked: Vec<(&str, usize)> = WO_B.baked.to_vec();
        ensure!(
            baked == wo_b_template(d),
            "the wo_b producer is built for {baked:?}, these dims need {:?}",
            wo_b_template(d)
        );
        let eps = Array::from_slice(&[eps_value(norm_eps)], &[1]);
        let scalep = Array::from_slice(&[scalep_value(d.head_dim)], &[1]);
        let dummy_f32 = Array::from_slice(&[0.0f32; DUMMY_LEN], &[DUMMY_LEN as i32]);
        let dummy_u8 = Array::from_slice(&[0u8; DUMMY_LEN], &[DUMMY_LEN as i32]);
        let dummy_i32 = Array::from_slice(&[0i32; DUMMY_LEN], &[DUMMY_LEN as i32]);
        let dummy_u32 = Array::from_slice(&[0u32; DUMMY_LEN], &[DUMMY_LEN as i32]);
        leo_mlx::eval(&[&eps, &scalep, &dummy_f32, &dummy_u8, &dummy_i32, &dummy_u32])?;
        Ok(Self {
            dims,
            attn_mid: ATTN_MID.build()?,
            wqb_rope: WQB_ROPE.build()?,
            attn_scores: ATTN_SCORES.build()?,
            pv_merge: PV_MERGE.build()?,
            woa: WOA.build()?,
            wo_b: WO_B.kernel.build()?,
            eps,
            scalep,
            dummy_f32,
            dummy_u8,
            dummy_i32,
            dummy_u32,
        })
    }

    pub fn dims(&self) -> &AttnDims {
        &self.dims
    }

    /// qa [q_lora] bf16, kv [head_dim] bf16 (attn_in's outputs), the two norm weights (bf16), cos/sin f32
    /// [rope_dim/2]. Returns (qr bf16 [q_lora], qrq f32 [q_lora], packed window row u8 [window_row]).
    pub fn attn_mid(
        &self,
        qa: &Array,
        kv: &Array,
        q_norm: &Array,
        kv_norm: &Array,
        cos: &Array,
        sin: &Array,
    ) -> Result<(Array, Array, Array)> {
        let inputs = [qa, kv, q_norm, kv_norm, cos, sin, &self.eps];
        let mut out = attn_mid_spec(&self.dims)
            .call(&self.attn_mid, &inputs)?
            .into_iter();
        let (Some(qr), Some(qrq), Some(packed)) = (out.next(), out.next(), out.next()) else {
            unreachable!("launch checks the output count")
        };
        Ok((qr, qrq, packed))
    }

    /// qrq f32 [q_lora], wq_b as MXFP8 (u32 [N, q_lora/4], e8m0 scales u8 [N, q_lora/32]), cos/sin.
    /// Returns q bf16 [heads·head_dim], RoPE applied.
    pub fn wqb_rope(
        &self,
        qrq: &Array,
        w: &Array,
        scales: &Array,
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        let inputs = [qrq, w, scales, &self.dummy_f32, cos, sin];
        first(wqb_rope_spec(&self.dims).call(&self.wqb_rope, &inputs)?)
    }

    /// Single-query sparse attention + o epilogue in two dispatches (the reference's `fold/attention.py` split_attention).
    /// q bf16 [heads·head_dim]; window u8 [1, nw, window_row] (the rows attention reads: the old rows and the new
    /// one); pooled u8 [1, nc, pooled_row] or None; wi i32 [w]; ci i32 (any shape, cc elements) or None; sink f32
    /// [heads]; cos/sin f32 [rope_dim/2]. Returns act_quant(o) f32 [heads·head_dim], the wo_a input.
    #[allow(clippy::too_many_arguments)]
    pub fn split_attention(
        &self,
        q: &Array,
        window: &Array,
        pooled: Option<&Array>,
        wi: &Array,
        ci: Option<&Array>,
        sink: &Array,
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        let d = &self.dims;
        let rows = |a: &Array, row: usize, what: &str| -> Result<usize> {
            let s = a.shape();
            ensure!(
                s.len() == 3 && s[0] == 1 && s[2] == int(row),
                "{what} rows are {s:?}, expected [1, n, {row}]"
            );
            Ok(s[1] as usize)
        };
        let nw = rows(window, d.window_row(), "window")?;
        ensure!(nw > 0, "the window holds at least the new row");
        let nc = match pooled {
            Some(p) => rows(p, d.pooled_row(), "pooled")?,
            None => 0,
        };
        let w = wi.shape().iter().product::<i32>() as usize;
        let cc = ci.map_or(0, |c| c.shape().iter().product::<i32>() as usize);
        let r = AttnRows { w, cc, nw, nc };
        let window = leo_mlx::ops::reshape(window, &[-1])?;
        let pooled = match pooled {
            Some(p) if nc > 0 => leo_mlx::ops::reshape(p, &[-1])?,
            _ => self.dummy_u8.clone(),
        };
        let wi = leo_mlx::ops::reshape(wi, &[-1])?;
        let ci = match ci {
            Some(c) if cc > 0 => leo_mlx::ops::reshape(c, &[-1])?,
            _ => self.dummy_i32.clone(),
        };
        let meta = Array::from_slice(&r.meta(), &[5]);
        let inputs = [q, &window, &pooled, &wi, &ci, &meta, &self.scalep];
        let mut sb = attn_scores_spec(d, &r)
            .call(&self.attn_scores, &inputs)?
            .into_iter();
        let (Some(s), Some(bmax)) = (sb.next(), sb.next()) else {
            unreachable!("launch checks the output count")
        };
        let inputs = [&window, &pooled, &wi, &ci, &meta, &s, &bmax, sink, cos, sin];
        first(pv_merge_spec(d, &r).call(&self.pv_merge, &inputs)?)
    }

    /// oq f32 [heads·head_dim], wo_a as MXFP8 (u32 [o_groups·o_lora, K/4], scales u8 [.., K/32]).
    /// Returns yq f32 [o_groups·o_lora] (act_quant-ed, the wo_b input).
    pub fn woa(&self, oq: &Array, w: &Array, scales: &Array) -> Result<Array> {
        first(woa_spec(&self.dims).call(&self.woa, &[oq, w, scales])?)
    }

    /// The wo_b GEMV as this rank's attention-output producer: yq f32 [wo_b_k] (woa's output), wo_b as MXFP8
    /// (u32 [dim, wo_b_k/4], scales u8 [dim, wo_b_k/32]). Returns a_own bf16 [dim] (this rank's partial) and
    /// sends it on `w`, the window the FFN's consumer reads with this call's output as its producer.
    pub fn produce_attn(
        &self,
        w: &WindowCtx,
        yq: &Array,
        wo_b: &Array,
        wo_b_scales: &Array,
    ) -> Result<Array> {
        let spec = wo_b_spec(&self.dims);
        let d = &self.dummy_f32;
        let inputs = [yq, wo_b, wo_b_scales, d, &self.dummy_u32, &self.dummy_u8, d];
        let role = WindowRole::Producer {
            count_per_tg: WO_B.count_per_tg,
            messages: WO_B.messages,
        };
        first(spec.call_window(&self.wo_b, &inputs, w, role)?)
    }
}

fn first(v: Vec<Array>) -> Result<Array> {
    v.into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("kernel returned no output"))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::kernels::census::{self, decode, dtype, input, recorded};
    use leo_mlx::{KernelCall, TArg};
    use serde_json::Value;

    /// The reduced model's dims at TP=2 (tp2-random config.json: 64 heads, 8 o_groups).
    pub(crate) const REDUCED_TP2: AttnDims = AttnDims {
        q_lora: 1280,
        head_dim: 512,
        rope_dim: 64,
        heads: 32,
        o_lora: 1024,
        o_groups: 4,
        dim: 5120,
    };
    pub(crate) const REDUCED_NORM_EPS: f64 = 1e-20;

    fn f32s(v: &Value) -> Vec<f32> {
        v["value"]
            .as_array()
            .expect("recorded value")
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    }

    #[test]
    fn definitions_match_manifest() {
        let m = decode();
        for def in DEFS {
            census::check_def(m, def);
        }
    }

    #[test]
    fn projections_match_manifest() {
        let m = decode();
        let d = REDUCED_TP2;
        for (name, spec) in [
            (ATTN_MID.name, attn_mid_spec(&d)),
            (WQB_ROPE.name, wqb_rope_spec(&d)),
            (WOA.name, woa_spec(&d)),
        ] {
            for call in census::calls(m, "decode", name) {
                assert_eq!(spec, recorded(call), "{name}");
                assert_eq!(call["init_value"], Value::Null, "{name}");
            }
        }
        let call = census::calls(m, "decode", ATTN_MID.name)[0];
        assert_eq!(f32s(input(call, "eps")), [eps_value(REDUCED_NORM_EPS)]);
        let call = census::calls(m, "decode", WQB_ROPE.name)[0];
        assert_eq!(f32s(input(call, "bi")), [0.0; DUMMY_LEN]);
    }

    #[test]
    fn split_attention_matches_manifest() {
        let m = decode();
        let d = REDUCED_TP2;
        let mut seen = std::collections::BTreeSet::new();
        for (name, spec) in [
            (
                ATTN_SCORES.name,
                attn_scores_spec as fn(&AttnDims, &AttnRows) -> Spec,
            ),
            (PV_MERGE.name, pv_merge_spec),
        ] {
            for call in census::calls(m, "decode", name) {
                let meta = census::in_ints(call, "meta");
                let r = AttnRows {
                    w: meta[0] as usize,
                    cc: meta[1] as usize,
                    nw: meta[2] as usize,
                    nc: meta[3] as usize,
                };
                assert_eq!(r.meta().to_vec(), meta, "{name}: nb");
                assert_eq!(spec(&d, &r), recorded(call), "{name} meta {meta:?}");
                assert_eq!(call["init_value"], Value::Null, "{name}");
                for (name, dt) in [("pooled", Dtype::U8), ("ci", Dtype::I32)] {
                    let t = input(call, name);
                    if t.get("value").is_some() {
                        assert_eq!(f32s(t), [0.0; DUMMY_LEN], "{name} dummy");
                        assert_eq!(dtype(&t["dtype"]), dt);
                    }
                }
                if name == ATTN_SCORES.name {
                    assert_eq!(f32s(input(call, "scalep")), [scalep_value(d.head_dim)]);
                }
                seen.insert(meta);
            }
        }
        // The short (7 rows), wrapped (129 rows), plain and compressed cases are all among them.
        assert!(seen.contains(&vec![128, 0, 7, 0, 2]), "{seen:?}");
        assert!(seen.contains(&vec![128, 0, 129, 0, 2]), "{seen:?}");
        assert!(seen.contains(&vec![128, 512, 129, 1101, 10]), "{seen:?}");
    }

    /// The stock oMLX GEMV the wo_b producer edits: the bitwise oracle of its `ya`.
    const STOCK_GEMV: KernelDef = KernelDef {
        name: "v41_decode_gemv_fp8_m8g32_m8g32",
        inputs: &["x", "wa", "sa", "ba", "wb", "sb", "bb"],
        outputs: &["ya", "yb"],
        source: kernel_file!("omlx/v41_decode_gemv_fp8_m8g32_m8g32.metal"),
        header: Some(kernel_file!("omlx/headers/decode_ab_fp8.h")),
    };

    #[test]
    fn wo_b_producer_matches_manifest() {
        let m = decode();
        let d = REDUCED_TP2;
        let k = &m["kernels"][WO_B.kernel.name];
        census::check_window_def(m, &WO_B.kernel);
        assert_eq!(k["role"], "produce");
        assert_eq!(k["edit_of"], WO_B.edit_of);
        let baked: Vec<(String, usize)> = k["generated_with"]["template"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                (
                    t[0].as_str().unwrap().to_string(),
                    t[1].as_u64().unwrap() as usize,
                )
            })
            .collect();
        let ours: Vec<(String, usize)> = WO_B
            .baked
            .iter()
            .map(|&(n, x)| (n.to_string(), x))
            .collect();
        assert_eq!(baked, ours);
        assert_eq!(wo_b_template(&d).to_vec(), WO_B.baked.to_vec());
        census::check_def(m, &STOCK_GEMV);
        for call in census::calls(m, "decode", WO_B.kernel.name) {
            assert_eq!(wo_b_spec(&d), recorded(call));
            assert_eq!(call["count_per_tg"], WO_B.count_per_tg);
            assert_eq!(call["messages"], WO_B.messages);
            for input in ["ba", "wb", "sb", "bb"] {
                assert_eq!(
                    f32s(census::input(call, input)),
                    [0.0; DUMMY_LEN],
                    "{input}"
                );
            }
        }
    }

    /// The producer's ya equals the stock GEMV's bit for bit, and its send slot holds ya as LL lines
    /// {e0 | e1 << 16, seq, e2 | e3 << 16, seq}, with the doorbell rung and the producer counter back at 0. Two
    /// calls on fresh windows give the same bits.
    #[test]
    fn wo_b_producer_matches_stock_and_sends() {
        use leo_tp::{Collective, Identity, tpc};
        let _g = leo_mlx::test::gpu_lock();
        let d = REDUCED_TP2;
        let (na, kk) = (d.dim, d.wo_b_k());
        let mut rng = Rng(0x5eed_0006);
        let yq = Array::from_slice(&act_quant(&rng.uniforms(kk, 2.0)), &[kk as i32]);
        let m = Mx::random(&mut rng, na, kk);
        let k = kernels();
        // the stock kernel as DF.gemv_fp8 calls it (template NA, NB = 0, K; outputs [(NA,), (1,)])
        let stock = STOCK_GEMV.build().unwrap();
        let (f8, u32d, u8d) = (
            Array::from_slice(&[0.0f32; DUMMY_LEN], &[DUMMY_LEN as i32]),
            Array::from_slice(&[0u32; DUMMY_LEN], &[DUMMY_LEN as i32]),
            Array::from_slice(&[0u8; DUMMY_LEN], &[DUMMY_LEN as i32]),
        );
        let want = stock
            .call(&KernelCall {
                inputs: &[&yq, &m.w, &m.sc, &f8, &u32d, &u8d, &f8],
                template: &[
                    ("NA", TArg::Int(na as i32)),
                    ("NB", TArg::Int(0)),
                    ("K", TArg::Int(kk as i32)),
                ],
                grid: [(na.div_ceil(8) * 64) as u32, 1, 1],
                threadgroup: [64, 1, 1],
                out_shapes: &[&[na as i32], &[1]],
                out_dtypes: &[Dtype::BF16, Dtype::BF16],
                init_value: None,
            })
            .unwrap()
            .remove(0);
        let want: Vec<u16> = want
            .to_vec::<half::bf16>()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect();
        assert!(want.iter().any(|&b| b & 0x7fff != 0), "degenerate GEMV");
        let comm = Identity::new(0, 2);
        let mut runs = Vec::new();
        for _ in 0..2 {
            let w = comm.window();
            let ya = k.produce_attn(&w, &yq, &m.w, &m.sc).unwrap();
            leo_mlx::eval(&[&ya]).unwrap();
            let got: Vec<u16> = ya
                .to_vec::<half::bf16>()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect();
            assert!(got == want, "ya differs from the stock gemv_fp8");
            let WindowCtx::Unit(u) = &w else {
                unreachable!("Identity gives unit windows")
            };
            let st = u.window.to_vec::<u32>().unwrap();
            let slot = u.send_off as usize
                + ((u.seq - 1) % u.slots) as usize * u.stride as usize * tpc::LINE;
            let lines: Vec<u32> = got
                .chunks(4)
                .flat_map(|q| {
                    let pair = |a: u16, b: u16| u32::from(a) | (u32::from(b) << 16);
                    [pair(q[0], q[1]), u.seq, pair(q[2], q[3]), u.seq]
                })
                .collect();
            assert!(
                st[slot / 4..slot / 4 + lines.len()] == lines[..],
                "send lines"
            );
            assert_eq!(st[tpc::I_POSTED], u.seq, "doorbell");
            assert_eq!(st[tpc::I_FKCNT], 0, "producer counter");
            assert_eq!(st[tpc::I_POISON], 0, "poison");
            runs.push(got);
        }
        assert_eq!(runs[0], runs[1]);
    }

    #[test]
    fn rows_nb() {
        let r = |w, cc| AttnRows {
            w,
            cc,
            nw: 1,
            nc: 0,
        };
        assert_eq!(r(0, 0).nb(), 1);
        assert_eq!(r(1, 0).nb(), 1);
        assert_eq!(r(64, 0).nb(), 1);
        assert_eq!(r(65, 0).nb(), 2);
        assert_eq!(r(128, 3).nb(), 3);
        assert_eq!(r(128, 512).nb(), 10);
    }

    // ---- GPU: wiring checks against CPU references of the kernels' math, and helpers for decode/attn.rs ----
    // The references follow each kernel's documented rounding points with exact (f64) sums. On these fixed
    // inputs the projections and attn_mid match them bit for bit; the attention reference differs by bf16(p)
    // rounding inside the kernel, so it is compared by relative L2 and the share of equal outputs. They catch
    // wrong shapes, strides, template values, indices, meta, sink or cos/sin wiring, which give O(1) errors.

    pub(crate) struct Rng(pub u64);

    impl Rng {
        pub fn step(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// Uniform in [-1, 1).
        pub fn uniform(&mut self) -> f32 {
            (self.step() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }

        pub fn below(&mut self, n: u64) -> u64 {
            (self.step() >> 16) % n
        }

        pub fn uniforms(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.uniform() * scale).collect()
        }

        /// An E4M3 code with exponent field in 4..=8 (|value| in [1/8, 3.75]) and a random sign.
        pub fn fp8_code(&mut self) -> u8 {
            let e = 4 + self.below(5) as u8;
            ((self.below(2) as u8) << 7) | (e << 3) | self.below(8) as u8
        }
    }

    pub(crate) fn bf(x: f32) -> f32 {
        half::bf16::from_f32(x).to_f32()
    }

    pub(crate) fn e4m3(code: u8) -> f32 {
        let (a, e, m) = (code & 127, (code & 127) >> 3, code & 7);
        assert!(a != 127, "NaN code");
        let v = if e == 0 {
            f32::from(m) * 2f32.powi(-9)
        } else {
            2f32.powi(i32::from(e) - 7) * (1.0 + f32::from(m) / 8.0)
        };
        if code & 128 != 0 { -v } else { v }
    }

    pub(crate) fn e8m0(s: u8) -> f32 {
        2f32.powi(i32::from(s) - 127)
    }

    fn fp4(code: u8) -> f32 {
        const T: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let v = T[usize::from(code & 7)];
        if code & 8 != 0 { -v } else { v }
    }

    fn act_scale(amax: f32) -> f32 {
        let b = (amax * (1.0f32 / 448.0)).to_bits();
        let e = ((b >> 23) & 0xff) as i32 - 127 + i32::from(b & 0x7f_ffff != 0);
        f32::from_bits(((e + 127) as u32) << 23)
    }

    fn round_e4m3(v: f32) -> f32 {
        let a = v.abs();
        let step_e = (((a.to_bits() >> 23) & 0xff) as i32 - 127 - 3).max(-9);
        let step = 2f32.powi(step_e);
        let q = ((a / step).round_ties_even() * step).min(448.0);
        if v < 0.0 { -q } else { q }
    }

    /// act_quant per 32-group: (scale, fp8-rounded value) of each element (before the bf16 cast).
    fn act_quant_parts(v: &[f32]) -> Vec<(f32, f32)> {
        v.chunks(32)
            .flat_map(|g| {
                let amax = g.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-4);
                let s = act_scale(amax);
                g.iter()
                    .map(move |&x| (s, round_e4m3((x / s).clamp(-448.0, 448.0)) * s))
            })
            .collect()
    }

    /// act_quant(inplace) as the kernels store it in f32: bf16(fp8(x / s) * s).
    pub(crate) fn act_quant(v: &[f32]) -> Vec<f32> {
        act_quant_parts(v).into_iter().map(|(_, q)| bf(q)).collect()
    }

    pub(crate) fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
        assert_eq!(got.len(), want.len());
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (&g, &w) in got.iter().zip(want) {
            num += (f64::from(g) - f64::from(w)).powi(2);
            den += f64::from(w).powi(2);
        }
        (num / den).sqrt()
    }

    fn equal_share(got: &[f32], want: &[f32]) -> f64 {
        let eq = got
            .iter()
            .zip(want)
            .filter(|(g, w)| g.to_bits() == w.to_bits())
            .count();
        eq as f64 / want.len() as f64
    }

    pub(crate) fn bf16_array(v: &[f32], shape: &[i32]) -> Array {
        let b: Vec<half::bf16> = v.iter().map(|&x| half::bf16::from_f32(x)).collect();
        Array::from_slice(&b, shape)
    }

    pub(crate) fn floats(a: &Array) -> Vec<f32> {
        match a.dtype() {
            Dtype::BF16 => a
                .to_vec::<half::bf16>()
                .unwrap()
                .iter()
                .map(|x| x.to_f32())
                .collect(),
            Dtype::F32 => a.to_vec::<f32>().unwrap(),
            dt => panic!("floats of {dt:?}"),
        }
    }

    /// A random MXFP8 matrix [rows, k]: codes, e8m0 scales in 124..=128, and its kernel inputs.
    pub(crate) struct Mx {
        pub k: usize,
        pub codes: Vec<u8>,
        pub scales: Vec<u8>,
        pub w: Array,
        pub sc: Array,
    }

    impl Mx {
        pub fn random(rng: &mut Rng, rows: usize, k: usize) -> Self {
            let codes: Vec<u8> = (0..rows * k).map(|_| rng.fp8_code()).collect();
            let scales: Vec<u8> = (0..rows * k / 32)
                .map(|_| 124 + rng.below(5) as u8)
                .collect();
            let words: Vec<u32> = codes
                .chunks(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let w = Array::from_slice(&words, &[rows as i32, (k / 4) as i32]);
            let sc = Array::from_slice(&scales, &[rows as i32, (k / 32) as i32]);
            Self {
                k,
                codes,
                scales,
                w,
                sc,
            }
        }

        fn dot(&self, row: usize, x: &[f32]) -> f32 {
            let k = self.k;
            let s: f64 = (0..k)
                .map(|j| {
                    f64::from(e4m3(self.codes[row * k + j]))
                        * f64::from(e8m0(self.scales[(row * k + j) / 32]))
                        * f64::from(x[j])
                })
                .sum();
            s as f32
        }
    }

    pub(crate) fn angles(rng: &mut Rng, n: usize) -> (Array, Array, Vec<f32>, Vec<f32>) {
        let t = rng.uniforms(n, 3.0);
        let cos: Vec<f32> = t.iter().map(|x| x.cos()).collect();
        let sin: Vec<f32> = t.iter().map(|x| x.sin()).collect();
        let shape = [n as i32];
        (
            Array::from_slice(&cos, &shape),
            Array::from_slice(&sin, &shape),
            cos,
            sin,
        )
    }

    fn kernels() -> AttnKernels {
        AttnKernels::new(REDUCED_TP2, REDUCED_NORM_EPS).unwrap()
    }

    #[test]
    fn rejects_bad_inputs() {
        let _g = leo_mlx::test::gpu_lock();
        let d = REDUCED_TP2;
        assert!(AttnKernels::new(AttnDims { heads: 12, ..d }, REDUCED_NORM_EPS).is_err());
        assert!(AttnKernels::new(AttnDims { head_dim: 256, ..d }, REDUCED_NORM_EPS).is_err());
        // the wo_b producer's template is baked for dim 5120, K 4096 (TP=2)
        assert!(AttnKernels::new(AttnDims { dim: 4096, ..d }, REDUCED_NORM_EPS).is_err());
        assert!(
            AttnKernels::new(
                AttnDims {
                    o_groups: 8,
                    heads: 64,
                    ..d
                },
                REDUCED_NORM_EPS
            )
            .is_err()
        );
        let k = kernels();
        let mut rng = Rng(0x5eed_0005);
        let m = Mx::random(&mut rng, d.o_groups * d.o_lora, d.woa_k());
        // oq as bf16 instead of f32, and one element short
        let n = d.heads * d.head_dim;
        let e = k
            .woa(&bf16_array(&vec![0.0; n], &[n as i32]), &m.w, &m.sc)
            .unwrap_err();
        assert!(e.to_string().contains("input x"), "{e}");
        let short = Array::from_slice(&vec![0.0f32; n - 1], &[n as i32 - 1]);
        assert!(k.woa(&short, &m.w, &m.sc).is_err());
        // window rows of the wrong width, and a window not shaped [1, n, row]
        let q = bf16_array(&vec![0.0; n], &[n as i32]);
        let wi: Vec<i32> = (0..128).map(|i| if i < 127 { -1 } else { 0 }).collect();
        let wi = Array::from_slice(&wi, &[128]);
        let (cos, sin, _, _) = angles(&mut rng, d.rope_dim / 2);
        let sink = Array::from_slice(&vec![0.0f32; d.heads], &[d.heads as i32]);
        for shape in [[1, 1, 512], [2, 1, 528]] {
            let win = Array::from_slice(&vec![0u8; (shape[0] * shape[2]) as usize], &shape);
            let e = k
                .split_attention(&q, &win, None, &wi, None, &sink, &cos, &sin)
                .unwrap_err();
            assert!(e.to_string().contains("window rows"), "{e}");
        }
    }

    #[test]
    fn attn_mid_wiring() {
        let _g = leo_mlx::test::gpu_lock();
        let d = REDUCED_TP2;
        let (qrn, hd, rd) = (d.q_lora, d.head_dim, d.rope_dim);
        let mut rng = Rng(0x5eed_0001);
        let qa: Vec<f32> = rng.uniforms(qrn, 3.0).into_iter().map(bf).collect();
        let kv: Vec<f32> = rng.uniforms(hd, 3.0).into_iter().map(bf).collect();
        let qnw: Vec<f32> = (0..qrn).map(|_| bf(1.0 + rng.uniform() * 0.5)).collect();
        let kvnw: Vec<f32> = (0..hd).map(|_| bf(1.0 + rng.uniform() * 0.5)).collect();
        let (cos_a, sin_a, cos, sin) = angles(&mut rng, rd / 2);
        let k = kernels();
        let (qr, qrq, packed) = k
            .attn_mid(
                &bf16_array(&qa, &[qrn as i32]),
                &bf16_array(&kv, &[hd as i32]),
                &bf16_array(&qnw, &[qrn as i32]),
                &bf16_array(&kvnw, &[hd as i32]),
                &cos_a,
                &sin_a,
            )
            .unwrap();
        // q_norm, act_quant
        let eps = f64::from(eps_value(REDUCED_NORM_EPS));
        let rms = |v: &[f32]| {
            let ss: f64 = v.iter().map(|&x| f64::from(x).powi(2)).sum();
            (1.0 / (ss / v.len() as f64 + eps).sqrt()) as f32
        };
        let rq = rms(&qa);
        let want_qr: Vec<f32> = qa
            .iter()
            .zip(&qnw)
            .map(|(&a, &w)| bf(w * (a * rq)))
            .collect();
        let got_qr = floats(&qr);
        assert!(
            equal_share(&got_qr, &want_qr) == 1.0,
            "qr rel L2 {}",
            rel_l2(&got_qr, &want_qr)
        );
        let (got_q, want_q) = (floats(&qrq), act_quant(&want_qr));
        assert!(
            equal_share(&got_q, &want_q) == 1.0,
            "qrq rel L2 {}",
            rel_l2(&got_q, &want_q)
        );
        // kv_norm, RoPE on the last rd dims, act_quant and packing
        let rk = rms(&kv);
        let kvn: Vec<f32> = kv
            .iter()
            .zip(&kvnw)
            .map(|(&a, &w)| bf(w * (a * rk)))
            .collect();
        let mut v = kvn.clone();
        for i in (hd - rd..hd).step_by(2) {
            let p = (i - (hd - rd)) / 2;
            let (a, b) = (kvn[i], kvn[i + 1]);
            v[i] = bf(a * cos[p] - b * sin[p]);
            v[i + 1] = bf(a * sin[p] + b * cos[p]);
        }
        let want: Vec<f32> = act_quant_parts(&v).into_iter().map(|(_, q)| q).collect();
        let bytes = packed.to_vec::<u8>().unwrap();
        assert_eq!(bytes.len(), d.window_row());
        let got: Vec<f32> = (0..hd)
            .map(|i| e4m3(bytes[i]) * e8m0(bytes[hd + i / 32]))
            .collect();
        assert!(
            equal_share(&got, &want) == 1.0,
            "rel L2 {}",
            rel_l2(&got, &want)
        );
    }

    #[test]
    fn wqb_rope_wiring() {
        let _g = leo_mlx::test::gpu_lock();
        let d = REDUCED_TP2;
        let (n, kk, hd, rd) = (d.heads * d.head_dim, d.q_lora, d.head_dim, d.rope_dim);
        let mut rng = Rng(0x5eed_0002);
        let x = act_quant(&rng.uniforms(kk, 2.0));
        let m = Mx::random(&mut rng, n, kk);
        let (cos_a, sin_a, cos, sin) = angles(&mut rng, rd / 2);
        let y = kernels()
            .wqb_rope(
                &Array::from_slice(&x, &[kk as i32]),
                &m.w,
                &m.sc,
                &cos_a,
                &sin_a,
            )
            .unwrap();
        let mut want: Vec<f32> = (0..n).map(|r| bf(m.dot(r, &x))).collect();
        for r in (0..n).step_by(2) {
            let dd = r % hd;
            if dd >= hd - rd {
                let p = (dd - (hd - rd)) / 2;
                let (a, b) = (want[r], want[r + 1]);
                want[r] = bf(a * cos[p] - b * sin[p]);
                want[r + 1] = bf(a * sin[p] + b * cos[p]);
            }
        }
        let got = floats(&y);
        assert!(
            equal_share(&got, &want) == 1.0,
            "rel L2 {}",
            rel_l2(&got, &want)
        );
    }

    #[test]
    fn woa_wiring() {
        let _g = leo_mlx::test::gpu_lock();
        let d = REDUCED_TP2;
        let (rows, kk) = (d.o_groups * d.o_lora, d.woa_k());
        let mut rng = Rng(0x5eed_0003);
        let x = act_quant(&rng.uniforms(d.heads * d.head_dim, 2.0));
        let m = Mx::random(&mut rng, rows, kk);
        let y = kernels()
            .woa(&Array::from_slice(&x, &[x.len() as i32]), &m.w, &m.sc)
            .unwrap();
        let yb: Vec<f32> = (0..rows)
            .map(|r| {
                let g = r / d.o_lora;
                bf(m.dot(r, &x[g * kk..(g + 1) * kk]))
            })
            .collect();
        let want = act_quant(&yb);
        let got = floats(&y);
        assert!(
            equal_share(&got, &want) == 1.0,
            "rel L2 {}",
            rel_l2(&got, &want)
        );
    }

    /// Random packed KV rows: window rows (fp8 + e8m0 per 32) and pooled rows (fp4 + e4m3 per 16), with their
    /// decoded values.
    pub(crate) fn window_rows(rng: &mut Rng, d: &AttnDims, n: usize) -> (Vec<u8>, Vec<f32>) {
        let hd = d.head_dim;
        let (mut bytes, mut vals) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let codes: Vec<u8> = (0..hd).map(|_| rng.fp8_code()).collect();
            let scales: Vec<u8> = (0..hd / 32).map(|_| 124 + rng.below(4) as u8).collect();
            vals.extend((0..hd).map(|i| e4m3(codes[i]) * e8m0(scales[i / 32])));
            bytes.extend(codes);
            bytes.extend(scales);
        }
        (bytes, vals)
    }

    pub(crate) fn pooled_rows(rng: &mut Rng, d: &AttnDims, n: usize) -> (Vec<u8>, Vec<f32>) {
        let hd = d.head_dim;
        let (mut bytes, mut vals) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let codes: Vec<u8> = (0..hd).map(|_| rng.below(16) as u8).collect();
            // E4M3 scale codes with exponent field 5..=8: [1/4, 3.75]
            let scales: Vec<u8> = (0..hd / 16)
                .map(|_| ((5 + rng.below(4) as u8) << 3) | rng.below(8) as u8)
                .collect();
            vals.extend((0..hd).map(|i| fp4(codes[i]) * e4m3(scales[i / 16])));
            bytes.extend(codes.chunks(2).map(|c| c[0] | (c[1] << 4)));
            bytes.extend(scales);
        }
        (bytes, vals)
    }

    /// The reference attention of one query: softmax over the valid window / compressed keys with the sink,
    /// o = p·V (bf16), inverse RoPE (bf16), act_quant.
    #[allow(clippy::too_many_arguments)]
    fn attention_reference(
        d: &AttnDims,
        q: &[f32],
        win: &[f32],
        pooled: &[f32],
        wi: &[i32],
        ci: &[i32],
        sink: &[f32],
        cos: &[f32],
        sin: &[f32],
    ) -> Vec<f32> {
        let hd = d.head_dim;
        let (nw, nc) = (win.len() / hd, pooled.len() / hd);
        let keys: Vec<&[f32]> = wi
            .iter()
            .filter(|&&r| r >= 0 && (r as usize) < nw)
            .map(|&r| &win[r as usize * hd..][..hd])
            .chain(
                ci.iter()
                    .filter(|&&r| r >= 0 && (r as usize) < nc)
                    .map(|&r| &pooled[r as usize * hd..][..hd]),
            )
            .collect();
        let scale = f64::from(scalep_value(hd));
        let mut out = Vec::with_capacity(d.heads * hd);
        for h in 0..d.heads {
            let qh = &q[h * hd..][..hd];
            let s: Vec<f64> = keys
                .iter()
                .map(|k| {
                    k.iter()
                        .zip(qh)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let m = s.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            let p: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
            let den = p.iter().sum::<f64>() + (f64::from(sink[h]) - m).exp();
            let mut o: Vec<f32> = (0..hd)
                .map(|i| {
                    let acc: f64 = keys
                        .iter()
                        .zip(&p)
                        .map(|(k, &pk)| pk * f64::from(k[i]))
                        .sum();
                    bf((acc / den) as f32)
                })
                .collect();
            let rd = d.rope_dim;
            for i in (hd - rd..hd).step_by(2) {
                let pp = (i - (hd - rd)) / 2;
                let (a, b, cs, sn) = (o[i], o[i + 1], cos[pp], -sin[pp]);
                o[i] = bf(a * cs - b * sn);
                o[i + 1] = bf(a * sn + b * cs);
            }
            out.extend(act_quant(&o));
        }
        out
    }

    #[test]
    fn split_attention_wiring() {
        let _g = leo_mlx::test::gpu_lock();
        let d = REDUCED_TP2;
        let (hd, rw, rp) = (
            d.head_dim as i32,
            d.window_row() as i32,
            d.pooled_row() as i32,
        );
        let mut rng = Rng(0x5eed_0004);
        let q: Vec<f32> = rng
            .uniforms(d.heads * d.head_dim, 0.3)
            .into_iter()
            .map(bf)
            .collect();
        let sink = rng.uniforms(d.heads, 2.0);
        let (cos_a, sin_a, cos, sin) = angles(&mut rng, d.rope_dim / 2);
        let (wb, wv) = window_rows(&mut rng, &d, 7);
        let (pb, pv) = pooled_rows(&mut rng, &d, 5);
        // 128 window indices over 7 rows (step 6's), compressed indices with an unset (-1) and an out-of-range one
        let wi: Vec<i32> = (0..128)
            .map(|i| if i < 121 { -1 } else { i - 121 })
            .collect();
        let ci = [3, -1, 0, 4, 9, 1];
        let k = kernels();
        let q_a = bf16_array(&q, &[d.heads as i32 * hd]);
        let sink_a = Array::from_slice(&sink, &[d.heads as i32]);
        let window = Array::from_slice(&wb, &[1, 7, rw]);
        let pooled = Array::from_slice(&pb, &[1, 5, rp]);
        let wi_a = Array::from_slice(&wi, &[128]);
        let ci_a = Array::from_slice(&ci, &[1, 1, 6]);
        // window only (a plain layer) and window + compressed (a compressed layer)
        for (pooled, ci_a, pv, ci) in [
            (None, None, &[][..], &[][..]),
            (Some(&pooled), Some(&ci_a), &pv[..], &ci[..]),
        ] {
            let oq = k
                .split_attention(&q_a, &window, pooled, &wi_a, ci_a, &sink_a, &cos_a, &sin_a)
                .unwrap();
            let want = attention_reference(&d, &q, &wv, pv, &wi, ci, &sink, &cos, &sin);
            let got = floats(&oq);
            // The kernel rounds p to bf16 before PV; the few o values that land on the other side of an fp8
            // rounding point then differ by one fp8 step (~0.8% rel L2 here). Wrong wiring gives O(1) errors,
            // checked over all dims and over the inverse-RoPE dims alone.
            let rope_dims: Vec<usize> = (0..got.len())
                .filter(|i| i % d.head_dim >= d.head_dim - d.rope_dim)
                .collect();
            let pick = |v: &[f32]| -> Vec<f32> { rope_dims.iter().map(|&i| v[i]).collect() };
            let (e, er) = (rel_l2(&got, &want), rel_l2(&pick(&got), &pick(&want)));
            assert!(
                e < 3e-2 && er < 3e-2,
                "cc {}: rel L2 {e}, rope dims {er}",
                ci.len()
            );
            assert!(equal_share(&got, &want) > 0.9, "cc {}", ci.len());
        }
    }
}
