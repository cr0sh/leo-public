//! Hyper-connection kernels: the attention side's `mix_partial_b` (POST = false) and the folded
//! `attn_in` (`mix_final_b` ⊕ the wq_a / wkv MXFP8 GEMV), as the reference runtime (ref:fold/mixfold.py) calls them.
//!
//! Each kernel's call (inputs, template, grid, threadgroup, outputs) comes from a pure `*_spec` function; the
//! manifest test compares it with the call kernels/manifest.json recorded, and every call checks its actual
//! inputs against it.
#![allow(dead_code)] // called by the decode driver

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, TArg, ops};
use leo_tp::{WindowCtx, WindowRole};

use super::def::{KernelDef, Spec, kernel_file};
pub(crate) const MIX_PARTIAL: KernelDef = KernelDef {
    name: "v41_decode_mix_partial_b",
    inputs: &[
        "res_all",
        "fn",
        "sub_all",
        "post_all",
        "comb_all",
        "pre_in_all",
    ],
    outputs: &["partial_all", "hout_all", "xpre_all"],
    source: kernel_file!("omlx/v41_decode_mix_partial_b.metal"),
    header: Some(kernel_file!("omlx/headers/decode_helpers.h")),
};

const ATTN_IN: KernelDef = KernelDef {
    name: "leo_fold_attn_in_m8g32_m8g32",
    inputs: &[
        "partial", "y", "norm_w", "scale", "base", "eps", "hc_eps", "wa", "sa", "ba", "wb", "sb",
        "bb",
    ],
    outputs: &["mix_out", "ya", "yb", "xn"],
    source: kernel_file!("fused/fold_attn_in_m8g32_m8g32.metal"),
    header: Some(kernel_file!("fused/fold_attn_in_m8g32_m8g32.h")),
};

/// The ffn side's `mix_partial_b` (POST = true) as the fused window consumer (fused.py `consume_attn_partial`):
/// MLX's generated text for the TP = 2 reduced-model template, the fusion edits and the window parameters.
const CONSUME_NAME: &str = "leo_fkc_custom_kernel_v41_decode_mix_partial_b_4_5120_24_80_t_bfloat16_t_float_bfloat16_t_floatc_float_floatc_float_bfloat16_t_bfloat16_t";
const CONSUME: KernelDef = KernelDef {
    name: CONSUME_NAME,
    inputs: MIX_PARTIAL.inputs,
    outputs: MIX_PARTIAL.outputs,
    source: kernel_file!(
        "fused/fkc_custom_kernel_v41_decode_mix_partial_b_4_5120_24_80_t_bfloat16_t_float_bfloat16_t_floatc_float_floatc_float_bfloat16_t_bfloat16_t.metal"
    ),
    header: None,
};

/// The template the consumer's source was generated with (HC, DIM, MIX, NPART; POST = true).
const CONSUME_BAKED: [usize; 4] = [4, 5120, 24, 80];

/// Threads per threadgroup of the mixfold kernels (mixfold.py `TPG`).
const TPG: usize = 1024;
/// Length of the materialized dummies (decode_fused `_dummy`: smaller inputs go to constant address space).
const DUMMY_LEN: usize = 8;

/// The model dimensions the hyper-connection kernels read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HcDims {
    pub hc: usize,
    pub dim: usize,
    pub sinkhorn_iters: usize,
    pub norm_eps: f32,
    pub hc_eps: f32,
}

impl HcDims {
    /// Width of one mixing vector: pre (hc) + post (hc) + comb (hc·hc).
    pub fn mix(&self) -> usize {
        (2 + self.hc) * self.hc
    }

    /// `mix_partial_b`'s partial sums per mixing column (one per 64 dims).
    pub fn npart(&self) -> usize {
        self.dim / 64
    }
}

fn i32_of(n: usize) -> Result<i32> {
    Ok(i32::try_from(n)?)
}

fn u32_of(n: usize) -> Result<u32> {
    Ok(u32::try_from(n)?)
}

/// mixfold.py `_mix_template`.
fn mix_template(d: &HcDims) -> Result<Vec<(&'static str, TArg)>> {
    Ok(vec![
        ("HC", TArg::Int(i32_of(d.hc)?)),
        ("DIM", TArg::Int(i32_of(d.dim)?)),
        ("MIX", TArg::Int(i32_of(d.mix())?)),
        ("NPART", TArg::Int(i32_of(d.npart())?)),
        ("ITERS", TArg::Int(i32_of(d.sinkhorn_iters)?)),
        ("TPG", TArg::Int(i32_of(TPG)?)),
    ])
}

/// `mix_partial_b` with POST = false (mixfold.py `mix_partial`, sub = None): inputs res [1, hc·dim] bf16,
/// hc_attn_fn [mix, hc·dim] f32, three f32 dummies, pre [1, hc] f32; outputs partial [npart·(mix+2)] f32,
/// hout [1] bf16 (unwritten), xpre [dim] bf16.
pub(crate) fn mix_partial_attn_spec(d: &HcDims) -> Result<Spec> {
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
    let (hc, dim, mix, npart) = (
        i32_of(d.hc)?,
        i32_of(d.dim)?,
        i32_of(d.mix())?,
        i32_of(d.npart())?,
    );
    let dummy = (vec![i32_of(DUMMY_LEN)?], Dtype::F32);
    Ok(Spec {
        inputs: vec![
            (vec![1, hc * dim], Dtype::BF16),
            (vec![mix, hc * dim], Dtype::F32),
            dummy.clone(),
            dummy.clone(),
            dummy,
            (vec![1, hc], Dtype::F32),
        ],
        template: vec![
            ("HC", TArg::Int(hc)),
            ("DIM", TArg::Int(dim)),
            ("MIX", TArg::Int(mix)),
            ("NPART", TArg::Int(npart)),
            ("POST", TArg::Bool(false)),
        ],
        grid: [u32_of(d.npart() * 64)?, 1, 1],
        threadgroup: [64, 1, 1],
        outputs: vec![
            (vec![npart * (mix + 2)], Dtype::F32),
            (vec![1], Dtype::BF16),
            (vec![dim], Dtype::BF16),
        ],
    })
}

/// The folded `attn_in` (mixfold.py `attn_in`) for wq_a [na, dim] and wkv [nb, dim], both MXFP8. Inputs: partial,
/// y = xpre [dim] bf16, attn_norm [dim] bf16, hc_attn_scale [3] f32, hc_attn_base [mix] f32, eps [1] f32,
/// hc_eps [1] f32, wq_a [na, dim/4] u32, its scales [na, dim/32] u8, an f32 dummy, wkv and its scales, an f32
/// dummy. Outputs: coef [mix] f32, qa [na] bf16, kv_in [nb] bf16, xn [dim] bf16 (want_xn) or [1] unwritten.
pub(crate) fn attn_in_spec(d: &HcDims, na: usize, nb: usize, want_xn: bool) -> Result<Spec> {
    ensure!(
        d.hc == 4,
        "attn_in: the sinkhorn lane layout assumes hc = 4, hc = {}",
        d.hc
    );
    ensure!(
        TPG / 32 > d.mix(),
        "attn_in: one simdgroup per mixing column"
    );
    ensure!(
        d.dim.is_multiple_of(64),
        "attn_in: dim {} is not a multiple of 64",
        d.dim
    );
    let n_tg = (na + nb).div_ceil(TPG / 32);
    ensure!(
        n_tg * TPG >= d.dim,
        "attn_in: threadgroups 0 .. dim / 1024 - 1 store xn"
    );
    let (dim, mix, npart) = (i32_of(d.dim)?, i32_of(d.mix())?, i32_of(d.npart())?);
    let (na_, nb_) = (i32_of(na)?, i32_of(nb)?);
    let dummy = (vec![i32_of(DUMMY_LEN)?], Dtype::F32);
    let mut template = mix_template(d)?;
    template.extend([
        ("NA", TArg::Int(na_)),
        ("NB", TArg::Int(nb_)),
        ("K", TArg::Int(dim)),
        ("SINKHORN_TG", TArg::Int(i32_of(n_tg)?)),
        ("WRITE_XN", TArg::Bool(want_xn)),
    ]);
    Ok(Spec {
        inputs: vec![
            (vec![npart * (mix + 2)], Dtype::F32),
            (vec![dim], Dtype::BF16),
            (vec![dim], Dtype::BF16),
            (vec![3], Dtype::F32),
            (vec![mix], Dtype::F32),
            (vec![1], Dtype::F32),
            (vec![1], Dtype::F32),
            (vec![na_, dim / 4], Dtype::U32),
            (vec![na_, dim / 32], Dtype::U8),
            dummy.clone(),
            (vec![nb_, dim / 4], Dtype::U32),
            (vec![nb_, dim / 32], Dtype::U8),
            dummy,
        ],
        template,
        grid: [u32_of((n_tg + 1) * TPG)?, 1, 1],
        threadgroup: [u32_of(TPG)?, 1, 1],
        outputs: vec![
            (vec![mix], Dtype::F32),
            (vec![na_], Dtype::BF16),
            (vec![nb_], Dtype::BF16),
            (vec![if want_xn { dim } else { 1 }], Dtype::BF16),
        ],
    })
}

/// The ffn side's `mix_partial_b` with POST = true, the call the fused consumer makes (fused.py
/// `consume_attn_partial`) and the stock kernel's equivalent call: inputs res [1, hc·dim] bf16, hc_ffn_fn
/// [mix, hc·dim] f32, sub = the own attention partial [1, dim] bf16, post [1, hc] f32, comb [1, hc·hc] f32,
/// pre_in [1, hc] f32; outputs partial [npart·(mix+2)] f32, hout = hc_post(h, sub) [hc·dim] bf16, xpre [dim] bf16.
/// The template is the one the consumer's source was generated with; the window call passes none.
pub(crate) fn consume_attn_partial_spec(d: &HcDims) -> Result<Spec> {
    let dims = [d.hc, d.dim, d.mix(), d.npart()];
    ensure!(
        dims == CONSUME_BAKED,
        "the fused ffn mix_partial_b consumer is generated for (HC, DIM, MIX, NPART) = {CONSUME_BAKED:?}, the \
         model has {dims:?}"
    );
    let mut s = mix_partial_attn_spec(d)?;
    let (hc, dim) = (i32_of(d.hc)?, i32_of(d.dim)?);
    s.inputs[2] = (vec![1, dim], Dtype::BF16);
    s.inputs[3] = (vec![1, hc], Dtype::F32);
    s.inputs[4] = (vec![1, hc * hc], Dtype::F32);
    s.template[4] = ("POST", TArg::Bool(true));
    s.outputs[1] = (vec![hc * dim], Dtype::BF16);
    Ok(s)
}

/// The folded `attn_in` ([`attn_in_spec`]'s kernel), for callers that need none of the others.
pub(crate) fn attn_in_kernel() -> Result<MetalKernel> {
    ATTN_IN.build()
}

/// The layer's tensors `attn_in` reads (checkpoint names in the comments).
pub(crate) struct AttnInWeights<'a> {
    /// attn_norm.weight [dim] bf16
    pub attn_norm: &'a Array,
    /// hc_attn_scale [3] f32
    pub hc_attn_scale: &'a Array,
    /// hc_attn_base [mix] f32
    pub hc_attn_base: &'a Array,
    /// attn.wq_a.weight [q_lora, dim/4] u32 (MXFP8)
    pub wq_a: &'a Array,
    /// attn.wq_a.scales [q_lora, dim/32] u8
    pub wq_a_scales: &'a Array,
    /// attn.wkv.weight [head_dim, dim/4] u32 (MXFP8)
    pub wkv: &'a Array,
    /// attn.wkv.scales [head_dim, dim/32] u8
    pub wkv_scales: &'a Array,
}

/// `attn_in`'s outputs.
pub(crate) struct AttnIn {
    /// The attention sublayer's mixing coefficients [mix] f32: pre [hc], post [hc], comb [hc·hc].
    pub coef: Array,
    /// attn_norm(hc_pre(h)) [dim] bf16; only when the layer's compressor / indexer read it.
    pub xn: Option<Array>,
    /// wq_a(act_quant(xn)) [q_lora] bf16.
    pub qa: Array,
    /// wkv(act_quant(xn)) [head_dim] bf16.
    pub kv_in: Array,
}

/// The hyper-connection kernels and their constant inputs, built once per model.
pub(crate) struct HcKernels {
    dims: HcDims,
    mix_partial: MetalKernel,
    attn_in: MetalKernel,
    consume: MetalKernel,
    eps: Array,
    hc_eps: Array,
    dummy: Array,
}

impl HcKernels {
    pub fn new(dims: HcDims) -> Result<Self> {
        mix_partial_attn_spec(&dims)?;
        Ok(Self {
            dims,
            mix_partial: MIX_PARTIAL.build()?,
            attn_in: ATTN_IN.build()?,
            consume: CONSUME.build()?,
            eps: Array::from_slice(&[dims.norm_eps], &[1]),
            hc_eps: Array::from_slice(&[dims.hc_eps], &[1]),
            dummy: Array::from_slice(&[0.0f32; DUMMY_LEN], &[i32_of(DUMMY_LEN)?]),
        })
    }

    pub fn dims(&self) -> &HcDims {
        &self.dims
    }

    /// The attention side's `mix_partial_b`: h [hc, dim] bf16 (any shape of hc·dim elements), hc_attn_fn
    /// [mix, hc·dim] f32, pre [hc] f32 (any shape of hc elements) -> (partial [npart·(mix+2)] f32,
    /// xpre = bf16(hc_pre(h, pre)) [dim] bf16).
    pub fn mix_partial_attn(
        &self,
        h: &Array,
        hc_attn_fn: &Array,
        pre: &Array,
    ) -> Result<(Array, Array)> {
        let d = &self.dims;
        let spec = mix_partial_attn_spec(d)?;
        let res = ops::reshape(h, &[1, i32_of(d.hc * d.dim)?])?;
        let pre = ops::reshape(pre, &[1, i32_of(d.hc)?])?;
        let mut out = spec
            .call(
                &self.mix_partial,
                &[
                    &res,
                    hc_attn_fn,
                    &self.dummy,
                    &self.dummy,
                    &self.dummy,
                    &pre,
                ],
            )?
            .into_iter();
        let (Some(partial), Some(_hout), Some(xpre)) = (out.next(), out.next(), out.next()) else {
            anyhow::bail!("mix_partial_b: missing outputs");
        };
        Ok((partial, xpre))
    }

    /// The folded `attn_in` from `mix_partial_attn`'s (partial, xpre). want_xn: the layer's compressor / indexer read
    /// xn (compress_ratio > 0).
    pub fn attn_in(
        &self,
        partial: &Array,
        xpre: &Array,
        w: &AttnInWeights,
        want_xn: bool,
    ) -> Result<AttnIn> {
        let (na, nb) = (w.wq_a.shape(), w.wkv.shape());
        ensure!(
            na.len() == 2 && nb.len() == 2,
            "attn_in: wq_a {na:?} / wkv {nb:?} are not matrices"
        );
        let spec = attn_in_spec(
            &self.dims,
            usize::try_from(na[0])?,
            usize::try_from(nb[0])?,
            want_xn,
        )?;
        let mut out = spec
            .call(
                &self.attn_in,
                &[
                    partial,
                    xpre,
                    w.attn_norm,
                    w.hc_attn_scale,
                    w.hc_attn_base,
                    &self.eps,
                    &self.hc_eps,
                    w.wq_a,
                    w.wq_a_scales,
                    &self.dummy,
                    w.wkv,
                    w.wkv_scales,
                    &self.dummy,
                ],
            )?
            .into_iter();
        let (Some(coef), Some(qa), Some(kv_in), Some(xn)) =
            (out.next(), out.next(), out.next(), out.next())
        else {
            anyhow::bail!("attn_in: missing outputs");
        };
        Ok(AttnIn {
            coef,
            xn: want_xn.then_some(xn),
            qa,
            kv_in,
        })
    }

    /// The ffn side's `mix_partial_b` as the window consumer (fused.py `consume_attn_partial`): sub = a_own +
    /// the peer's message for a_own's seq in `w`, h2 = hc_post(h, sub, post, comb), then the ffn mixing partials
    /// and xpre = hc_pre(h2, pre_in). h [hc, dim] bf16 (any shape of hc·dim), hc_ffn_fn [mix, hc·dim] f32, a_own
    /// [dim] bf16 (the wo_b producer's output, from the same `w`), pre_in = the attention coef's pre, post, comb
    /// (f32, hc / hc / hc·hc elements) -> (partial [npart·(mix+2)] f32, h2 [hc·dim] bf16, xpre [dim] bf16).
    #[allow(clippy::too_many_arguments)]
    pub fn consume_attn_partial(
        &self,
        w: &WindowCtx,
        h: &Array,
        hc_ffn_fn: &Array,
        a_own: &Array,
        pre_in: &Array,
        post: &Array,
        comb: &Array,
    ) -> Result<(Array, Array, Array)> {
        let d = &self.dims;
        let mut spec = consume_attn_partial_spec(d)?;
        spec.template.clear(); // Baked into the window source.
        let row = |a: &Array, n: usize| ops::reshape(a, &[1, i32_of(n)?]);
        let res = row(h, d.hc * d.dim)?;
        let sub = row(a_own, d.dim)?;
        let (pre_in, post, comb) = (
            row(pre_in, d.hc)?,
            row(post, d.hc)?,
            row(comb, d.hc * d.hc)?,
        );
        let role = WindowRole::Consumer {
            producer: a_own,
            messages: 1,
        };
        let mut out = spec
            .call_window(
                &self.consume,
                &[&res, hc_ffn_fn, &sub, &post, &comb, &pre_in],
                w,
                role,
            )?
            .into_iter();
        let (Some(partial), Some(h2), Some(xpre)) = (out.next(), out.next(), out.next()) else {
            anyhow::bail!("{CONSUME_NAME}: missing outputs");
        };
        Ok((partial, h2, xpre))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::census::{self, decode, strs, template};
    use half::bf16;
    use leo_mlx::test::gpu_lock;
    use serde_json::Value;

    /// The reduced model's (`leo_paths::reduced_model()`, the census model) dims at TP = 2.
    const REDUCED: HcDims = HcDims {
        hc: 4,
        dim: 5120,
        sinkhorn_iters: 20,
        norm_eps: 1e-20,
        hc_eps: 1e-6,
    };
    const Q_LORA: usize = 1280;
    const HEAD_DIM: usize = 512;

    // ---- manifest conformance ----

    /// The recorded call as a Spec, plus its constant inputs (name -> value).
    fn recorded_with_consts(c: &'static Value) -> (Spec, Vec<(String, Vec<f64>)>) {
        let inputs = c["inputs"].as_array().unwrap();
        let consts = inputs
            .iter()
            .filter(|i| !i["value"].is_null())
            .map(|i| {
                let v = i["value"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect();
                (i["name"].as_str().unwrap().to_string(), v)
            })
            .collect();
        (census::recorded(c), consts)
    }

    /// Kernel name, buffer names and flags as the manifest records them.
    fn assert_kernel_def(m: &Value, k: &MetalKernel) {
        let def = &m["kernels"][k.name()];
        assert_eq!(def["kind"], "metal_kernel", "{}", k.name());
        assert_eq!(def["name"], k.name());
        assert_eq!(strs(&def["input_names"]), k.inputs(), "{}", k.name());
        assert_eq!(strs(&def["output_names"]), k.outputs(), "{}", k.name());
        assert_eq!(
            def["ensure_row_contiguous"],
            k.row_contiguous(),
            "{}",
            k.name()
        );
        assert_eq!(def["atomic_outputs"], k.atomic_outputs(), "{}", k.name());
        assert!(def["compile_options"].is_null());
    }

    fn f32s(a: &Array) -> Vec<f32> {
        a.to_vec::<f32>().unwrap()
    }

    /// Each constant input's recorded value, as the f32 array HcKernels passes.
    fn assert_consts(consts: &[(String, Vec<f64>)], k: &HcKernels) {
        for (name, v) in consts {
            let ours = match name.as_str() {
                "eps" => &k.eps,
                "hc_eps" => &k.hc_eps,
                "sub_all" | "post_all" | "comb_all" | "ba" | "bb" => &k.dummy,
                _ => panic!("unexpected constant input {name}"),
            };
            let want: Vec<u32> = v.iter().map(|&x| (x as f32).to_bits()).collect();
            let got: Vec<u32> = f32s(ours).iter().map(|x| x.to_bits()).collect();
            assert_eq!(got, want, "constant {name}");
        }
    }

    #[test]
    fn manifest_mix_partial_attn() {
        let m = decode();
        let _g = gpu_lock();
        let k = HcKernels::new(REDUCED).unwrap();
        assert_kernel_def(m, &k.mix_partial);
        let want = mix_partial_attn_spec(&REDUCED).unwrap();
        // POST = false calls only: the ffn side's POST = true call is the fused window consumer.
        let cs = census::calls(m, "decode", "v41_decode_mix_partial_b");
        assert_eq!(cs.len(), 1, "one recorded call setup");
        let (got, consts) = recorded_with_consts(cs[0]);
        assert_eq!(want, got);
        assert_eq!(consts.len(), 3);
        assert_consts(&consts, &k);
    }

    #[test]
    fn manifest_attn_in_both_variants() {
        let m = decode();
        let _g = gpu_lock();
        let k = HcKernels::new(REDUCED).unwrap();
        assert_kernel_def(m, &k.attn_in);
        let cs = census::calls(m, "decode", "leo_fold_attn_in_m8g32_m8g32");
        assert_eq!(cs.len(), 2, "WRITE_XN false and true");
        let mut seen = [false; 2];
        for c in cs {
            let (got, consts) = recorded_with_consts(c);
            let want_xn = got.template.contains(&("WRITE_XN", TArg::Bool(true)));
            seen[usize::from(want_xn)] = true;
            assert_eq!(
                attn_in_spec(&REDUCED, Q_LORA, HEAD_DIM, want_xn).unwrap(),
                got
            );
            assert_eq!(consts.len(), 4);
            assert_consts(&consts, &k);
            // WRITE_XN follows compress_ratio: layers 0 and 1 (ratio 0) skip xn.
            let at: Vec<&str> = c["at"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_str().unwrap())
                .collect();
            assert_eq!(
                at.iter().any(|a| a.ends_with(":L0") || a.ends_with(":L1")),
                !want_xn,
                "{at:?}"
            );
        }
        assert_eq!(seen, [true, true]);
    }

    // ---- GPU runs at reduced-model shapes, random data ----

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            // splitmix64
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// Uniform in [lo, hi).
        fn f32s(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
            (0..n)
                .map(|_| lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32))
                .collect()
        }

        fn bf16s(&mut self, n: usize, lo: f32, hi: f32) -> Vec<bf16> {
            self.f32s(n, lo, hi)
                .into_iter()
                .map(bf16::from_f32)
                .collect()
        }
    }

    fn arr<T: leo_mlx::Element>(v: &[T], shape: &[usize]) -> Array {
        let s: Vec<i32> = shape.iter().map(|&x| i32::try_from(x).unwrap()).collect();
        Array::from_slice(v, &s)
    }

    struct Inputs {
        h: Vec<bf16>,
        hc_fn: Vec<f32>,
        pre: Vec<f32>,
        norm: Vec<bf16>,
        scale: Vec<f32>,
        base: Vec<f32>,
        wq_a: Vec<u32>,
        wq_a_s: Vec<u8>,
        wkv: Vec<u32>,
        wkv_s: Vec<u8>,
    }

    fn inputs(seed: u64) -> Inputs {
        let d = REDUCED;
        let mut r = Rng(seed);
        let mut bytes = |rows: usize, lo: u8, span: u64| -> Vec<u8> {
            (0..rows * d.dim / 32)
                .map(|_| lo + (r.next() % span) as u8)
                .collect()
        };
        let wq_a_s = bytes(Q_LORA, 110, 5);
        let wkv_s = bytes(HEAD_DIM, 110, 5);
        let mut r = Rng(seed ^ 0x5151);
        Inputs {
            h: r.bf16s(d.hc * d.dim, -2.0, 2.0),
            hc_fn: r.f32s(d.mix() * d.hc * d.dim, -0.02, 0.02),
            pre: r.f32s(d.hc, 0.1, 1.0),
            norm: r.bf16s(d.dim, 0.5, 1.5),
            scale: r.f32s(3, 0.2, 1.0),
            base: r.f32s(d.mix(), -0.5, 0.5),
            // any byte is a finite E4M3 value through the kernels' fp16 decode
            wq_a: (0..Q_LORA * d.dim / 4).map(|_| r.next() as u32).collect(),
            wq_a_s,
            wkv: (0..HEAD_DIM * d.dim / 4).map(|_| r.next() as u32).collect(),
            wkv_s,
        }
    }

    struct Outs {
        partial: Vec<f32>,
        xpre: Vec<bf16>,
        coef: Vec<f32>,
        qa: Vec<bf16>,
        kv_in: Vec<bf16>,
        xn: Option<Vec<bf16>>,
    }

    fn run(k: &HcKernels, x: &Inputs, want_xn: bool) -> Outs {
        let d = REDUCED;
        let h = arr(&x.h, &[d.hc, d.dim]);
        let hc_fn = arr(&x.hc_fn, &[d.mix(), d.hc * d.dim]);
        let pre = arr(&x.pre, &[d.hc]);
        let (partial, xpre) = k.mix_partial_attn(&h, &hc_fn, &pre).unwrap();
        let (norm, scale, base) = (
            arr(&x.norm, &[d.dim]),
            arr(&x.scale, &[3]),
            arr(&x.base, &[d.mix()]),
        );
        let (wq_a, wq_a_s) = (
            arr(&x.wq_a, &[Q_LORA, d.dim / 4]),
            arr(&x.wq_a_s, &[Q_LORA, d.dim / 32]),
        );
        let (wkv, wkv_s) = (
            arr(&x.wkv, &[HEAD_DIM, d.dim / 4]),
            arr(&x.wkv_s, &[HEAD_DIM, d.dim / 32]),
        );
        let w = AttnInWeights {
            attn_norm: &norm,
            hc_attn_scale: &scale,
            hc_attn_base: &base,
            wq_a: &wq_a,
            wq_a_scales: &wq_a_s,
            wkv: &wkv,
            wkv_scales: &wkv_s,
        };
        let a = k.attn_in(&partial, &xpre, &w, want_xn).unwrap();
        assert_eq!(a.xn.is_some(), want_xn);
        Outs {
            partial: f32s(&partial),
            xpre: xpre.to_vec().unwrap(),
            coef: f32s(&a.coef),
            qa: a.qa.to_vec().unwrap(),
            kv_in: a.kv_in.to_vec().unwrap(),
            xn: a.xn.map(|x| x.to_vec().unwrap()),
        }
    }

    fn bits16(v: &[bf16]) -> Vec<u16> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn bits32(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn assert_same(a: &Outs, b: &Outs) {
        assert_eq!(bits32(&a.partial), bits32(&b.partial), "partial");
        assert_eq!(bits16(&a.xpre), bits16(&b.xpre), "xpre");
        assert_eq!(bits32(&a.coef), bits32(&b.coef), "coef");
        assert_eq!(bits16(&a.qa), bits16(&b.qa), "qa");
        assert_eq!(bits16(&a.kv_in), bits16(&b.kv_in), "kv_in");
    }

    #[test]
    fn gpu_deterministic_and_variants_agree() {
        let _g = gpu_lock();
        let k = HcKernels::new(REDUCED).unwrap();
        let x = inputs(1);
        let a = run(&k, &x, true);
        let b = run(&k, &x, true);
        assert_same(&a, &b);
        assert_eq!(
            bits16(a.xn.as_ref().unwrap()),
            bits16(b.xn.as_ref().unwrap()),
            "xn"
        );
        // WRITE_XN only adds the xn store: everything else is bit-identical.
        let c = run(&k, &x, false);
        assert_same(&a, &c);
        let finite = a.partial.iter().chain(&a.coef).all(|v| v.is_finite())
            && a.xpre
                .iter()
                .chain(&a.qa)
                .chain(&a.kv_in)
                .chain(a.xn.as_ref().unwrap())
                .all(|v| v.is_finite());
        assert!(finite, "non-finite output");
    }

    // ---- CPU wiring checks (tolerances, not bitwise: they catch wrong inputs, layouts and constants) ----

    fn rel_l2(got: &[f64], want: &[f64]) -> f64 {
        let num: f64 = got.iter().zip(want).map(|(g, w)| (g - w) * (g - w)).sum();
        let den: f64 = want.iter().map(|w| w * w).sum();
        (num / den).sqrt()
    }

    fn sigmoid(z: f64) -> f64 {
        1.0 / (1.0 + (-z).exp())
    }

    /// E4M3FN code to value (kernels' `e4m3`).
    fn e4m3(code: u8) -> f64 {
        let (a, s) = (code & 127, code & 128);
        let (e, m) = (i32::from(a >> 3), f64::from(a & 7));
        let v = if e == 0 {
            m * 2f64.powi(-9)
        } else {
            (1.0 + m / 8.0) * 2f64.powi(e - 7)
        };
        if s != 0 { -v } else { v }
    }

    /// The kernels' act_quant of one value with the group scale s (exact f32 arithmetic).
    fn act_quant(x: f32, s: f32) -> f32 {
        let v = (x / s).clamp(-448.0, 448.0);
        let a = v.abs();
        let step_e = (((a.to_bits() >> 23) & 0xFF) as i32 - 127 - 3).max(-9);
        let step = f32::from_bits(((step_e + 127) as u32) << 23);
        let q = ((a / step).round_ties_even() * step).min(448.0);
        bf16::from_f32(if v < 0.0 { -q } else { q } * s).to_f32()
    }

    fn act_scale(amax: f32) -> f32 {
        let b = (amax * (1.0 / 448.0)).to_bits();
        let e = ((b >> 23) & 0xFF) as i32 - 127 + i32::from(b & 0x7F_FFFF != 0);
        f32::from_bits(((e + 127) as u32) << 23)
    }

    fn gemv(w: &[u32], s: &[u8], xq: &[f32], rows: usize) -> Vec<f64> {
        let k = xq.len();
        (0..rows)
            .map(|r| {
                (0..k)
                    .map(|j| {
                        let byte = (w[r * k / 4 + j / 4] >> (8 * (j % 4))) as u8;
                        let sc = 2f64.powi(i32::from(s[r * k / 32 + j / 32]) - 127);
                        e4m3(byte) * sc * f64::from(xq[j])
                    })
                    .sum()
            })
            .collect()
    }

    #[test]
    fn gpu_matches_cpu_reference() {
        let _g = gpu_lock();
        // Large, distinct epsilons, so that a swapped or dropped eps input shows in the tolerances.
        let d = HcDims {
            norm_eps: 0.25,
            hc_eps: 1e-2,
            ..REDUCED
        };
        let (hc, dim, mix, npart) = (d.hc, d.dim, d.mix(), d.npart());
        let k = HcKernels::new(d).unwrap();
        let x = inputs(7);
        let o = run(&k, &x, true);
        let h = |i: usize, j: usize| f64::from(x.h[i * dim + j].to_f32());

        // mix_partial_b: per 64-dim tile, the mixing dot products, sum h², sum xpre².
        let mut want = vec![0f64; npart * (mix + 2)];
        let mut got = vec![0f64; npart * (mix + 2)];
        for t in 0..npart {
            for r in 0..mix + 2 {
                let mut s = 0f64;
                for i in 0..hc {
                    for j in t * 64..t * 64 + 64 {
                        s += match r {
                            _ if r < mix => {
                                h(i, j) * f64::from(x.hc_fn[r * hc * dim + i * dim + j])
                            }
                            _ if r == mix => h(i, j) * h(i, j),
                            _ if i == 0 => f64::from(o.xpre[j].to_f32()).powi(2),
                            _ => 0.0,
                        };
                    }
                }
                want[r * npart + t] = s;
                got[r * npart + t] = f64::from(o.partial[r * npart + t]);
            }
        }
        assert!(
            rel_l2(&got, &want) < 1e-5,
            "partial {}",
            rel_l2(&got, &want)
        );
        for (j, xp) in o.xpre.iter().enumerate() {
            let y: f64 = (0..hc).map(|i| f64::from(x.pre[i]) * h(i, j)).sum();
            let mag: f64 = (0..hc).map(|i| (f64::from(x.pre[i]) * h(i, j)).abs()).sum();
            let g = f64::from(xp.to_f32());
            // bf16 rounding of an f32 sum of 4 products
            assert!(
                (g - y).abs() <= y.abs() * 2f64.powi(-8) + mag * 2f64.powi(-21),
                "xpre[{j}] {g} vs {y}"
            );
        }

        // mix_final_b: sigmoid pre/post and the sinkhorn comb from the GPU's partial sums.
        let mixes: Vec<f64> = (0..=mix + 1)
            .map(|r| {
                (0..npart)
                    .map(|p| f64::from(o.partial[r * npart + p]))
                    .sum()
            })
            .collect();
        let he = f64::from(d.hc_eps);
        let rr = 1.0 / (mixes[mix] / (hc * dim) as f64 + f64::from(d.norm_eps)).sqrt();
        let sc: Vec<f64> = x.scale.iter().map(|&v| f64::from(v)).collect();
        let base = |i: usize| f64::from(x.base[i]);
        let mut coef = vec![0f64; mix];
        for i in 0..hc {
            coef[i] = sigmoid(mixes[i] * rr * sc[0] + base(i)) + he;
            coef[hc + i] = 2.0 * sigmoid(mixes[hc + i] * rr * sc[1] + base(hc + i));
        }
        let mut c = [[0f64; 4]; 4];
        for (j, row) in c.iter_mut().enumerate() {
            let z: Vec<f64> = (0..hc)
                .map(|k| mixes[2 * hc + j * hc + k] * rr * sc[2] + base(2 * hc + j * hc + k))
                .collect();
            let m = z.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = z.iter().map(|v| (v - m).exp()).collect();
            let s: f64 = e.iter().sum();
            for k in 0..hc {
                row[k] = e[k] / s + he;
            }
        }
        let col_norm = |c: &mut [[f64; 4]; 4]| {
            for k in 0..4 {
                let s: f64 = (0..4).map(|j| c[j][k]).sum();
                (0..4).for_each(|j| c[j][k] /= s + he);
            }
        };
        col_norm(&mut c);
        for _ in 0..d.sinkhorn_iters - 1 {
            for row in c.iter_mut() {
                let s: f64 = row.iter().sum();
                row.iter_mut().for_each(|v| *v /= s + he);
            }
            col_norm(&mut c);
        }
        for j in 0..hc {
            for k in 0..hc {
                coef[2 * hc + j * hc + k] = c[j][k];
            }
        }
        for (i, (&g, w)) in o.coef.iter().zip(&coef).enumerate() {
            assert!((f64::from(g) - w).abs() < 1e-5, "coef[{i}] {g} vs {w}");
        }

        // xn = attn_norm(xpre); qa / kv_in = the MXFP8 GEMVs of act_quant(xn).
        let xn = o.xn.as_ref().unwrap();
        let r = 1.0 / (mixes[mix + 1] / dim as f64 + f64::from(d.norm_eps)).sqrt();
        for j in 0..dim {
            let want = f64::from(x.norm[j].to_f32()) * f64::from(o.xpre[j].to_f32()) * r;
            let g = f64::from(xn[j].to_f32());
            assert!(
                (g - want).abs() <= want.abs() * 2f64.powi(-7) + 1e-30,
                "xn[{j}] {g} vs {want}"
            );
        }
        let xq: Vec<f32> = xn
            .chunks(32)
            .flat_map(|g| {
                let amax = g.iter().map(|v| v.to_f32().abs()).fold(0f32, f32::max);
                let s = act_scale(amax.max(1e-4));
                g.iter().map(move |v| act_quant(v.to_f32(), s))
            })
            .collect();
        let to64 = |v: &[bf16]| v.iter().map(|x| f64::from(x.to_f32())).collect::<Vec<_>>();
        let qa = gemv(&x.wq_a, &x.wq_a_s, &xq, Q_LORA);
        let kv = gemv(&x.wkv, &x.wkv_s, &xq, HEAD_DIM);
        assert!(
            rel_l2(&to64(&o.qa), &qa) < 5e-3,
            "qa {}",
            rel_l2(&to64(&o.qa), &qa)
        );
        assert!(
            rel_l2(&to64(&o.kv_in), &kv) < 5e-3,
            "kv_in {}",
            rel_l2(&to64(&o.kv_in), &kv)
        );
    }

    #[test]
    fn rejects_wrong_input_shapes() {
        let _g = gpu_lock();
        let d = REDUCED;
        let k = HcKernels::new(d).unwrap();
        let h = Array::from_slice(&vec![0f32; d.hc * d.dim], &[4, 5120]); // f32, not bf16
        let hc_fn = Array::from_slice(&vec![0f32; d.mix() * d.hc * d.dim], &[24, 20480]);
        let pre = Array::from_slice(&[0f32; 4], &[4]);
        let e = k.mix_partial_attn(&h, &hc_fn, &pre).unwrap_err();
        assert!(e.to_string().contains("res_all"), "{e}");
    }

    // ---- the ffn side's fused mix_partial_b consumer (window kernel) ----

    #[test]
    fn manifest_consume_attn_partial() {
        let m = decode();
        let _g = gpu_lock();
        let k = HcKernels::new(REDUCED).unwrap();
        let def = &m["kernels"][CONSUME_NAME];
        assert_eq!(def["kind"], "window_kernel");
        assert_eq!(def["role"], "consume");
        assert_eq!(def["edit_of"], "v41_decode_mix_partial_b");
        assert_eq!(def["name"], k.consume.name());
        assert_eq!(strs(&def["input_names"]), k.consume.inputs());
        assert_eq!(strs(&def["output_names"]), k.consume.outputs());
        assert!(
            CONSUME
                .source
                .1
                .contains(&format!("[[host_name(\"{CONSUME_NAME}\")]]")),
            "the source instantiates the kernel under its name"
        );
        let want = consume_attn_partial_spec(&REDUCED).unwrap();
        assert_eq!(template(&def["generated_with"]["template"]), want.template);
        let cs = census::calls(m, "decode", CONSUME_NAME);
        assert_eq!(cs.len(), 1, "one recorded call setup");
        let (mut got, consts) = recorded_with_consts(cs[0]);
        assert!(got.template.is_empty() && consts.is_empty());
        got.template = want.template.clone();
        assert_eq!(want, got);
        assert_eq!(cs[0]["count_per_tg"], 1);
        assert_eq!(cs[0]["messages"], 1);
        // The consumer runs at every layer.
        assert_eq!(cs[0]["at"].as_array().unwrap().len(), 4 * 40);
    }

    #[test]
    fn consume_rejects_other_dims() {
        let d = HcDims {
            dim: 4096,
            ..REDUCED
        };
        let e = consume_attn_partial_spec(&d).unwrap_err();
        assert!(e.to_string().contains("generated for"), "{e}");
    }

    /// The ffn mixing inputs at reduced-model shapes: h, hc_ffn_fn, a_own, pre_in, post, comb.
    fn consume_inputs(seed: u64) -> [Array; 6] {
        let d = REDUCED;
        let mut r = Rng(seed);
        [
            arr(&r.bf16s(d.hc * d.dim, -2.0, 2.0), &[d.hc, d.dim]),
            arr(
                &r.f32s(d.mix() * d.hc * d.dim, -0.02, 0.02),
                &[d.mix(), d.hc * d.dim],
            ),
            arr(&r.bf16s(d.dim, -1.0, 1.0), &[d.dim]),
            arr(&r.f32s(d.hc, 0.1, 1.0), &[d.hc]),
            arr(&r.f32s(d.hc, 0.0, 2.0), &[d.hc]),
            arr(&r.f32s(d.hc * d.hc, 0.0, 1.0), &[d.hc * d.hc]),
        ]
    }

    /// The fused consumer's (partial, h2, xpre) bits.
    fn consume(k: &HcKernels, w: &WindowCtx, x: &[Array; 6]) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
        let [h, hc_fn, a_own, pre_in, post, comb] = x;
        let (partial, h2, xpre) = k
            .consume_attn_partial(w, h, hc_fn, a_own, pre_in, post, comb)
            .unwrap();
        leo_mlx::eval(&[&partial, &h2, &xpre]).unwrap();
        (
            bits32(&f32s(&partial)),
            bits16(&h2.to_vec::<bf16>().unwrap()),
            bits16(&xpre.to_vec::<bf16>().unwrap()),
        )
    }

    /// The stock `mix_partial_b` (POST = true, plain metal_kernel) with sub as given: the oracle.
    fn stock(k: &HcKernels, x: &[Array; 6], sub: &Array) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
        let d = REDUCED;
        let [h, hc_fn, _, pre_in, post, comb] = x;
        let row = |a: &Array, n: usize| ops::reshape(a, &[1, i32::try_from(n).unwrap()]).unwrap();
        let out = consume_attn_partial_spec(&d)
            .unwrap()
            .call(
                &k.mix_partial,
                &[
                    &row(h, d.hc * d.dim),
                    hc_fn,
                    &row(sub, d.dim),
                    &row(post, d.hc),
                    &row(comb, d.hc * d.hc),
                    &row(pre_in, d.hc),
                ],
            )
            .unwrap();
        (
            bits32(&f32s(&out[0])),
            bits16(&out[1].to_vec::<bf16>().unwrap()),
            bits16(&out[2].to_vec::<bf16>().unwrap()),
        )
    }

    fn unit(w: &WindowCtx) -> &leo_tp::UnitWindow {
        match w {
            WindowCtx::Unit(u) => u,
            WindowCtx::Transport => panic!("not a unit window"),
        }
    }

    /// The window's control words show no failed spin.
    fn assert_clean(w: &WindowCtx) {
        use leo_tp::tpc;
        let st = unit(w).window.to_vec::<u32>().unwrap();
        assert_eq!(st[tpc::I_POISON], 0, "poison");
        assert_eq!(st[tpc::I_STATS + tpc::ST_TIMEOUTS], 0, "timeouts");
        assert_eq!(st[tpc::I_STATS + tpc::ST_ABORTED], 0, "aborted");
        assert_eq!(st[tpc::I_STATS + tpc::ST_SKEW], 0, "skew");
    }

    /// With the Identity collective (loopback peer message of bf16 -0.0) the fused consumer is the stock
    /// POST = true kernel with sub = a_own, bit for bit, and deterministic.
    #[test]
    fn gpu_consume_identity_matches_stock() {
        use leo_tp::{Collective, Identity};
        let _g = gpu_lock();
        let k = HcKernels::new(REDUCED).unwrap();
        let comm = Identity::new(1, 2);
        for seed in [3, 4] {
            let x = consume_inputs(seed);
            let want = stock(&k, &x, &x[2]);
            let w = comm.window();
            let got = consume(&k, &w, &x);
            assert_clean(&w);
            assert_eq!(got.0, want.0, "partial");
            assert_eq!(got.1, want.1, "h2");
            assert_eq!(got.2, want.2, "xpre");
            let again = consume(&k, &comm.window(), &x);
            assert_eq!(again, got, "two runs");
        }
    }

    /// A peer message in the receive slot of the window's seq: the fused consumer is the stock kernel with
    /// sub = bf16(a_own + peer), bit for bit (LL lines {e0 | e1 << 16, seq, e2 | e3 << 16, seq}).
    #[test]
    fn gpu_consume_adds_the_peer_message() {
        use leo_tp::{UnitWindow, tpc};
        let _g = gpu_lock();
        let d = REDUCED;
        let k = HcKernels::new(d).unwrap();
        let x = consume_inputs(5);
        let peer = Rng(6).bf16s(d.dim, -0.5, 0.5);
        let (slots, slot, seq) = (11usize, 32768usize, 17u32);
        let (send, recv) = (tpc::OFF_RINGS, tpc::OFF_RINGS + slots * slot);
        let mut words = vec![0u32; (recv + slots * slot) / 4];
        words[tpc::I_STATS + tpc::ST_TIMEOUT_FIRST] = u32::MAX;
        let at = (recv + (seq as usize - 1) % slots * slot) / 4;
        for (g, q) in peer.chunks(4).enumerate() {
            let pair = |a: bf16, b: bf16| u32::from(a.to_bits()) | (u32::from(b.to_bits()) << 16);
            words[at + 4 * g..at + 4 * g + 4].copy_from_slice(&[
                pair(q[0], q[1]),
                seq,
                pair(q[2], q[3]),
                seq,
            ]);
        }
        let w = WindowCtx::Unit(UnitWindow {
            window: Array::from_slice(&words, &[i32::try_from(words.len()).unwrap()]),
            seq,
            send_off: send as u64,
            recv_off: recv as u64,
            maxpolls: 1_000_000,
            stride: u32::try_from(slot / tpc::LINE).unwrap(),
            slots: u32::try_from(slots).unwrap(),
        });
        let got = consume(&k, &w, &x);
        assert_clean(&w);
        let sub = ops::add(&x[2], &arr(&peer, &[d.dim])).unwrap();
        let want = stock(&k, &x, &sub);
        assert_eq!(got.0, want.0, "partial");
        assert_eq!(got.1, want.1, "h2");
        assert_eq!(got.2, want.2, "xpre");
        // and the peer message matters
        assert_ne!(got.1, stock(&k, &x, &x[2]).1);
    }
}
