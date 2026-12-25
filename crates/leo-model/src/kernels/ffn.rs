//! Decode feed-forward kernels: the reference runtime's fused FFN half of `fused.decode_block(fold=True, regrouped_up=True)`.
//!
//! Per layer the FFN runs four kernels (`ref:fused.py:253-280`):
//! 1. `ffn_gate` (`ref:fold/mixfold.py` `ffn_gate`): `mix_final_b(ffn)` ⊕ router: sinkhorn
//!    coefficients, RMSNorm + act_quant of the ffn input, sqrtsoftplus gate scores;
//! 2. `moe_up` (`ref:fold/moe.py`): noaux_tc top-k of scores + bias, weights ÷ sum × route_scale,
//!    MXFP4 routed + MXFP8 shared up/gate GEMVs, SwiGLU with the clamp limit;
//! 3. the `_DOWN` window producer: MXFP4 routed + MXFP8 shared down GEMVs; its epilogue stages this rank's partial
//!    as the window message (`fused.py` `produce_moe`);
//! 4. the `hc_post` window consumer: its prologue waits for the peer's message and reads `bf16(own + peer)`, then
//!    hc_post (`fused.py` `consume_moe`).
//!
//! Every call is described by a [`Spec`] (template, grid, threadgroup, input and output shapes); the same spec is
//! checked against the census's recorded calls in `kernels/manifest.json` and validates the inputs at run time.

#![allow(
    dead_code,
    reason = "the decode driver wires the stage in; until then only tests call it"
)]
use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel};
use leo_tp::{WindowCtx, WindowRole};

use super::def::{KernelDef, Spec, int_template, kernel_file};
/// Threads per threadgroup of the gate kernel (`mixfold.TPG`).
const GATE_TPG: i32 = 1024;
/// Rows per threadgroup and rows per simdgroup of the regrouped up kernel (`moe.RB`, `moe.RPS`).
const UP_RB: i32 = 64;
const UP_RPS: i32 = 2;

const GATE: KernelDef = KernelDef {
    name: "leo_fold_ffn_gate",
    inputs: &[
        "partial", "y", "norm_w", "scale", "base", "eps", "hc_eps", "w", "temp",
    ],
    outputs: &["mix_out", "scores", "xq"],
    source: kernel_file!("fused/fold_ffn_gate.metal"),
    header: Some(kernel_file!("fused/headers/decode_helpers.h")),
};

const UP: KernelDef = KernelDef {
    name: "leo_fold_moe_up_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32",
    inputs: &[
        "scores",
        "bias",
        "route_scale",
        "limit",
        "xq",
        "w1",
        "s1p",
        "b1p",
        "w3",
        "s3p",
        "b3p",
        "sw1",
        "ss1",
        "sb1",
        "sw3",
        "ss3",
        "sb3",
    ],
    outputs: &["hq", "out_idx", "out_w"],
    source: kernel_file!("fused/fold_moe_up_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal"),
    header: Some(kernel_file!(
        "fused/fold_moe_up_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.h"
    )),
};

pub(crate) const DOWN_INPUTS: &[&str] = &["hq", "idx", "w2", "s2p", "b2p", "sw2", "ss2", "sb2"];
pub(crate) const POST_INPUTS: &[&str] = &["sub", "res", "post", "comb"];

const DOWN: KernelDef = KernelDef {
    name: "leo_fkp_custom_kernel_v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32_6_5120_1152_float_int32_tc_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t",
    inputs: DOWN_INPUTS,
    outputs: &["out"],
    source: kernel_file!(
        "fused/fkp_custom_kernel_v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32_6_5120_1152_float_int32_tc_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t.metal"
    ),
    header: None,
};

const POST: KernelDef = KernelDef {
    name: "leo_fkc_custom_kernel_v41_decode_hc_post_4_5120_bfloat16_t_bfloat16_t_floatc_float_bfloat16_t",
    inputs: POST_INPUTS,
    outputs: &["out"],
    source: kernel_file!(
        "fused/fkc_custom_kernel_v41_decode_hc_post_4_5120_bfloat16_t_bfloat16_t_floatc_float_bfloat16_t.metal"
    ),
    header: None,
};

/// The window messages of the `_DOWN` producer (and its consumer) and the producer's calls per threadgroup, as
/// `fused.produce_moe` / `consume_moe` pass them (one standard message, one call per threadgroup).
const MOE_MESSAGES: u32 = 1;
const DOWN_COUNT_PER_TG: u32 = 1;

/// The FFN's kernels, built once and shared by every layer.
pub(crate) struct FfnKernels {
    gate: MetalKernel,
    up: MetalKernel,
    down: MetalKernel,
    post: MetalKernel,
}

impl FfnKernels {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            gate: GATE.build()?,
            up: UP.build()?,
            down: DOWN.build()?,
            post: POST.build()?,
        })
    }
}

/// The FFN's dimensions and scalars for this rank (built from `Config` by the model loader). `inter` is the
/// per-rank MoE intermediate size (`moe_intermediate_size / comm.size()`).
#[derive(Clone, Debug)]
pub(crate) struct FfnDims {
    pub hc: i32,
    pub dim: i32,
    pub inter: i32,
    pub n_experts: i32,
    pub topk: i32,
    pub sinkhorn_iters: i32,
    pub norm_eps: f32,
    pub hc_eps: f32,
    pub route_scale: f32,
    pub swiglu_limit: f32,
    pub gate_temp: f32,
}

/// The dimensions the `_DOWN` / `hc_post` window sources were generated for: they are complete sources without a
/// template, so any other shape needs a new census.
pub(crate) const WINDOW_HC: i32 = 4;
pub(crate) const WINDOW_DIM: i32 = 5120;
pub(crate) const WINDOW_TOPK: i32 = 6;
pub(crate) const WINDOW_INTER: i32 = 1152;

impl FfnDims {
    /// Width of the hyper-connection coefficients: pre (hc), post (hc), comb (hc × hc).
    pub(crate) fn mix(&self) -> i32 {
        (2 + self.hc) * self.hc
    }

    /// Partial sums per mix_partial row (one per 64 elements of `dim`).
    pub(crate) fn nparts(&self) -> i32 {
        self.dim / 64
    }

    /// The gate GEMV's K split of a row (`mixfold.ffn_gate` `ks`).
    fn gate_ks(&self) -> i32 {
        [4, 2, 1]
            .into_iter()
            .find(|k| self.dim % (256 * k) == 0)
            .unwrap_or(1)
    }

    /// Threadgroups of the gate GEMV; the sinkhorn threadgroup comes after them.
    fn sinkhorn_tg(&self) -> i32 {
        let rows_per_tg = GATE_TPG / 32 / self.gate_ks();
        (self.n_experts + rows_per_tg - 1) / rows_per_tg
    }

    /// Rejects dimensions the kernels were not written or generated for.
    pub(crate) fn check(&self) -> Result<()> {
        ensure!(
            self.hc == WINDOW_HC
                && self.dim == WINDOW_DIM
                && self.topk == WINDOW_TOPK
                && self.inter == WINDOW_INTER,
            "decode FFN: hc {} dim {} topk {} inter/rank {}: the fused _DOWN/hc_post window kernels were generated \
             for hc {WINDOW_HC} dim {WINDOW_DIM} topk {WINDOW_TOPK} inter/rank {WINDOW_INTER} (TP=2); \
             other shapes need a new kernel census",
            self.hc,
            self.dim,
            self.topk,
            self.inter
        );
        ensure!(
            self.dim % 256 == 0,
            "dim {} is not a multiple of 256",
            self.dim
        );
        ensure!(
            self.inter % UP_RB == 0,
            "inter {} is not a multiple of {UP_RB}",
            self.inter
        );
        ensure!(
            self.mix() < GATE_TPG / 32,
            "mix {} needs more simdgroups than the gate threadgroup has",
            self.mix()
        );
        ensure!(
            self.n_experts >= self.topk && self.topk > 0 && self.topk <= 8,
            "topk {} of {} experts (the up kernel holds at most 8)",
            self.topk,
            self.n_experts
        );
        ensure!(
            self.sinkhorn_iters >= 1,
            "hc_sinkhorn_iters {}",
            self.sinkhorn_iters
        );
        Ok(())
    }
}

/// The scalar inputs of the FFN kernels, materialised once.
pub(crate) struct FfnConsts {
    eps: Array,
    hc_eps: Array,
    temp: Array,
    route_scale: Array,
    limit: Array,
    /// The kernels' unused MX bias inputs: 8 zeros (`DM._const((0,) * 8)`).
    zero8: Array,
}

impl FfnConsts {
    pub(crate) fn new(d: &FfnDims) -> Result<Self> {
        let one = |v: f32| Array::from_slice(&[v], &[1]);
        let c = Self {
            eps: one(d.norm_eps),
            hc_eps: one(d.hc_eps),
            temp: one(d.gate_temp),
            route_scale: one(d.route_scale),
            limit: one(d.swiglu_limit),
            zero8: Array::from_slice(&[0.0f32; 8], &[8]),
        };
        leo_mlx::eval(&[
            &c.eps,
            &c.hc_eps,
            &c.temp,
            &c.route_scale,
            &c.limit,
            &c.zero8,
        ])?;
        Ok(c)
    }
}

/// A microscaled matrix (MXFP4 or MXFP8, group 32): packed u32 values and e8m0 u8 scales.
pub(crate) struct Mx {
    pub weight: Array,
    pub scales: Array,
}

fn u(v: i32) -> u32 {
    u32::try_from(v).expect("checked dimension")
}

fn one<const N: usize>(what: &str, v: Vec<Array>) -> Result<[Array; N]> {
    let n = v.len();
    v.try_into()
        .map_err(|_| anyhow::anyhow!("{what}: {n} outputs, expected {N}"))
}

/// The folded `ffn_gate` ([`gate_spec`]'s kernel), for callers that need none of the others.
pub(crate) fn gate_kernel() -> Result<MetalKernel> {
    GATE.build()
}

/// `ffn_gate`'s call (`mixfold.ffn_gate`).
pub(crate) fn gate_spec(d: &FfnDims) -> Spec {
    let (dim, ne, f32_, bf16) = (d.dim, d.n_experts, Dtype::F32, Dtype::BF16);
    let tg = d.sinkhorn_tg();
    Spec {
        template: int_template([
            ("HC", d.hc),
            ("DIM", dim),
            ("MIX", d.mix()),
            ("NPART", d.nparts()),
            ("ITERS", d.sinkhorn_iters),
            ("TPG", GATE_TPG),
            ("NE", ne),
            ("KS", d.gate_ks()),
            ("SINKHORN_TG", tg),
        ]),
        grid: [u((tg + 1) * GATE_TPG), 1, 1],
        threadgroup: [u(GATE_TPG), 1, 1],
        inputs: vec![
            (vec![d.nparts() * (d.mix() + 2)], f32_), // partial
            (vec![dim], bf16),                        // y = xpre
            (vec![dim], bf16),                        // norm_w
            (vec![3], f32_),                          // scale
            (vec![d.mix()], f32_),                    // base
            (vec![1], f32_),                          // eps
            (vec![1], f32_),                          // hc_eps
            (vec![ne, dim], bf16),                    // w
            (vec![1], f32_),                          // temp
        ],
        outputs: vec![
            (vec![d.mix()], f32_), // mix_out
            (vec![ne], f32_),      // scores
            (vec![dim], f32_),     // xq
        ],
    }
}

/// `moe_up`'s call (`moe.moe_up`).
pub(crate) fn up_spec(d: &FfnDims) -> Spec {
    let (dim, inter, ne, topk) = (d.dim, d.inter, d.n_experts, d.topk);
    let (f32_, u32_, u8_) = (Dtype::F32, Dtype::U32, Dtype::U8);
    let routed = |w: i32| [(vec![ne, inter, w], u32_), (vec![ne, inter, dim / 32], u8_)];
    let shared = [(vec![inter, dim / 4], u32_), (vec![inter, dim / 32], u8_)];
    let zero8 = (vec![8], f32_);
    let mut inputs = vec![
        (vec![ne], f32_),  // scores
        (vec![ne], f32_),  // bias
        (vec![1], f32_),   // route_scale
        (vec![1], f32_),   // limit
        (vec![dim], f32_), // xq
    ];
    for _ in 0..2 {
        inputs.extend(routed(dim / 8)); // w1|w3, s1p|s3p (MXFP4)
        inputs.push(zero8.clone());
    }
    for _ in 0..2 {
        inputs.extend(shared.clone()); // sw1|sw3, ss1|ss3 (MXFP8)
        inputs.push(zero8.clone());
    }
    Spec {
        template: int_template([("NE", ne), ("TOPK", topk), ("DIM", dim), ("INTER", inter)]),
        grid: [u(inter / UP_RB * (UP_RB / UP_RPS * 32)), u(topk + 1), 1],
        threadgroup: [u(UP_RB / UP_RPS * 32), 1, 1],
        inputs,
        outputs: vec![
            (vec![(topk + 1) * inter], f32_), // hq
            (vec![topk], Dtype::I32),         // out_idx
            (vec![topk], f32_),               // out_w
        ],
    }
}

/// The `_DOWN` producer's call (`fused._down_call`). The window source is complete: no template (the census
/// generated it for the dims `FfnDims::check` enforces; its stock original takes `TOPK DIM INTER`).
pub(crate) fn down_spec(d: &FfnDims) -> Spec {
    let (dim, inter, ne, topk) = (d.dim, d.inter, d.n_experts, d.topk);
    let (f32_, u32_, u8_) = (Dtype::F32, Dtype::U32, Dtype::U8);
    Spec {
        template: vec![],
        grid: [u(dim / 4 * (topk + 1) * 32), 1, 1],
        threadgroup: [u((topk + 1) * 32), 1, 1],
        inputs: vec![
            (vec![(topk + 1) * inter], f32_), // hq
            (vec![topk], Dtype::I32),         // idx
            (vec![ne, dim, inter / 8], u32_), // w2 (MXFP4)
            (vec![ne, dim, inter / 32], u8_), // s2p
            (vec![8], f32_),                  // b2p
            (vec![dim, inter / 4], u32_),     // sw2 (MXFP8)
            (vec![dim, inter / 32], u8_),     // ss2
            (vec![8], f32_),                  // sb2
        ],
        outputs: vec![(vec![dim], Dtype::BF16)],
    }
}

/// The `hc_post` consumer's call (`fused.consume_moe`); complete source, its stock original takes `HC DIM`.
pub(crate) fn post_spec(d: &FfnDims) -> Spec {
    let (hc, dim, f32_, bf16) = (d.hc, d.dim, Dtype::F32, Dtype::BF16);
    Spec {
        template: vec![],
        grid: [u(hc * dim), 1, 1],
        threadgroup: [256, 1, 1],
        inputs: vec![
            (vec![dim], bf16), // sub: this rank's partial (the peer's is added from the window)
            (vec![hc * dim], bf16), // res
            (vec![hc], f32_),  // post
            (vec![hc * hc], f32_), // comb
        ],
        outputs: vec![(vec![hc * dim], bf16)],
    }
}

/// `ffn_gate`'s per-layer inputs.
pub(crate) struct GateIn<'a> {
    /// mix_partial_b's partial sums, f32 [nparts · (mix + 2)].
    pub partial: &'a Array,
    /// mix_partial_b's ffn input before the norm, bf16 [dim].
    pub xpre: &'a Array,
    pub norm_w: &'a Array,
    pub scale: &'a Array,
    pub base: &'a Array,
    pub gate_w: &'a Array,
}

/// `ffn_gate`'s outputs.
pub(crate) struct GateOut {
    /// Hyper-connection coefficients f32 [mix]: pre [0, hc), post [hc, 2hc), comb [2hc, mix).
    pub coef: Array,
    /// Router scores sqrt(softplus(x · gate_w / temp)), f32 [n_experts].
    pub scores: Array,
    /// act_quant(RMSNorm(xpre)) for the expert GEMVs, f32 [dim].
    pub xq: Array,
}

/// `moe_up`'s per-layer inputs.
pub(crate) struct UpIn<'a> {
    pub scores: &'a Array,
    pub xq: &'a Array,
    /// The router's selection bias, f32 [n_experts].
    pub bias: &'a Array,
    pub w1: &'a Mx,
    pub w3: &'a Mx,
    pub sw1: &'a Mx,
    pub sw3: &'a Mx,
}

/// `moe_up`'s outputs.
pub(crate) struct UpOut {
    /// SwiGLU outputs, act-quantized, f32 [(topk + 1) · inter]: the routed experts in `idx` order, then shared.
    pub hq: Array,
    /// The routed experts, i32 [topk].
    pub idx: Array,
    /// Their routing weights, f32 [topk].
    pub w: Array,
}

impl FfnKernels {
    pub(crate) fn ffn_gate(&self, d: &FfnDims, c: &FfnConsts, x: &GateIn) -> Result<GateOut> {
        let ins = [
            x.partial, x.xpre, x.norm_w, x.scale, x.base, &c.eps, &c.hc_eps, x.gate_w, &c.temp,
        ];
        let [coef, scores, xq] = one("ffn_gate", gate_spec(d).call(&self.gate, &ins)?)?;
        Ok(GateOut { coef, scores, xq })
    }

    pub(crate) fn moe_up(&self, d: &FfnDims, c: &FfnConsts, x: &UpIn) -> Result<UpOut> {
        let z = &c.zero8;
        let ins = [
            x.scores,
            x.bias,
            &c.route_scale,
            &c.limit,
            x.xq,
            &x.w1.weight,
            &x.w1.scales,
            z,
            &x.w3.weight,
            &x.w3.scales,
            z,
            &x.sw1.weight,
            &x.sw1.scales,
            z,
            &x.sw3.weight,
            &x.sw3.scales,
            z,
        ];
        let [hq, idx, w] = one("moe_up", up_spec(d).call(&self.up, &ins)?)?;
        Ok(UpOut { hq, idx, w })
    }

    /// The `_DOWN` window producer: this rank's MoE output bf16 [dim] (routed experts weighted by `up.w`, which
    /// `up.hq` already carries, plus shared), also staged as message `MOE_MESSAGES` of window `win`.
    pub(crate) fn produce_moe(
        &self,
        d: &FfnDims,
        c: &FfnConsts,
        win: &WindowCtx,
        up: &UpOut,
        w2: &Mx,
        sw2: &Mx,
    ) -> Result<Array> {
        let z = &c.zero8;
        let ins = [
            &up.hq,
            &up.idx,
            &w2.weight,
            &w2.scales,
            z,
            &sw2.weight,
            &sw2.scales,
            z,
        ];
        let role = WindowRole::Producer {
            count_per_tg: DOWN_COUNT_PER_TG,
            messages: MOE_MESSAGES,
        };
        let [out] = one(
            "moe_down",
            down_spec(d).call_window(&self.down, &ins, win, role)?,
        )?;
        Ok(out)
    }

    /// The `hc_post` window consumer: `hc_post(bf16(f_own + peer), res, post, comb)`, bf16 [hc · dim]. `f_own` is
    /// [`Self::produce_moe`]'s output on the same window.
    pub(crate) fn consume_moe(
        &self,
        d: &FfnDims,
        win: &WindowCtx,
        f_own: &Array,
        res: &Array,
        post: &Array,
        comb: &Array,
    ) -> Result<Array> {
        let role = WindowRole::Consumer {
            producer: f_own,
            messages: MOE_MESSAGES,
        };
        let [out] = one(
            "hc_post",
            post_spec(d).call_window(&self.post, &[f_own, res, post, comb], win, role)?,
        )?;
        Ok(out)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::kernels::census::{self, decode, template};
    use leo_tp::Collective;

    /// The reduced model's dims (`leo_paths::reduced_model()`, rank 1 of TP=2): the census's.
    pub(crate) fn reduced_dims() -> FfnDims {
        FfnDims {
            hc: 4,
            dim: 5120,
            inter: 1152,
            n_experts: 16,
            topk: 6,
            sinkhorn_iters: 20,
            norm_eps: 1e-20,
            hc_eps: 1e-6,
            route_scale: 1.5,
            swiglu_limit: 10.0,
            gate_temp: 1.0,
        }
    }

    /// The stock oMLX originals of the window kernels (unwindowed `metal_kernel`s): the oracle of the window pair.
    pub(crate) const STOCK_DOWN: KernelDef = KernelDef {
        name: "v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32",
        inputs: DOWN_INPUTS,
        outputs: &["out"],
        source: kernel_file!("omlx/v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal"),
        header: Some(kernel_file!("omlx/headers/decode_moe_fp4_fp8.h")),
    };
    pub(crate) const STOCK_POST: KernelDef = KernelDef {
        name: "v41_decode_hc_post",
        inputs: POST_INPUTS,
        outputs: &["out"],
        source: kernel_file!("omlx/v41_decode_hc_post.metal"),
        header: Some(kernel_file!("omlx/headers/decode_helpers.h")),
    };

    /// The stock kernels' calls: the window kernels' with the template their sources were generated with.
    pub(crate) fn stock_down_spec(d: &FfnDims) -> Spec {
        Spec {
            template: int_template([("TOPK", d.topk), ("DIM", d.dim), ("INTER", d.inter)]),
            ..down_spec(d)
        }
    }
    pub(crate) fn stock_post_spec(d: &FfnDims) -> Spec {
        Spec {
            template: int_template([("HC", d.hc), ("DIM", d.dim)]),
            ..post_spec(d)
        }
    }

    #[test]
    fn kernels_match_manifest() {
        let m = decode();
        for k in [&GATE, &UP, &DOWN, &POST, &STOCK_DOWN, &STOCK_POST] {
            if k.header.is_some() {
                census::check_def(m, k);
            } else {
                census::check_window_def(m, k);
            }
        }
        // the window sources are edits of the stock kernels, generated with the stock template the oracle uses
        let d = reduced_dims();
        for (w, stock, spec) in [
            (&DOWN, &STOCK_DOWN, stock_down_spec(&d)),
            (&POST, &STOCK_POST, stock_post_spec(&d)),
        ] {
            let e = &m["kernels"][w.name];
            assert_eq!(e["edit_of"], stock.name, "{}", w.name);
            assert_eq!(
                template(&e["generated_with"]["template"]),
                spec.template,
                "{}",
                w.name
            );
        }
        assert_eq!(m["kernels"][DOWN.name]["role"], "produce");
        assert_eq!(m["kernels"][POST.name]["role"], "consume");
    }

    /// The recorded calls of the census (reduced model) against the calls built from the reduced dims, including
    /// the scalar input values.
    #[test]
    fn calls_match_recorded_calls() {
        let m = decode();
        let d = reduced_dims();
        d.check().unwrap();
        let scalars: &[(&str, &str, f32)] = &[
            (GATE.name, "eps", d.norm_eps),
            (GATE.name, "hc_eps", d.hc_eps),
            (GATE.name, "temp", d.gate_temp),
            (UP.name, "route_scale", d.route_scale),
            (UP.name, "limit", d.swiglu_limit),
        ];
        for (k, spec) in [
            (&GATE, gate_spec(&d)),
            (&UP, up_spec(&d)),
            (&DOWN, down_spec(&d)),
            (&POST, post_spec(&d)),
        ] {
            for c in census::calls(m, "decode", k.name) {
                assert_eq!(spec, census::recorded(c), "{}", k.name);
                if k.header.is_none() {
                    assert_eq!(c["messages"], MOE_MESSAGES, "{} messages", k.name);
                    assert_eq!(
                        c["count_per_tg"], DOWN_COUNT_PER_TG,
                        "{} count_per_tg",
                        k.name
                    );
                }
                assert_eq!(
                    census::names(&c["inputs"]),
                    k.inputs,
                    "{} input names",
                    k.name
                );
                for i in c["inputs"].as_array().unwrap() {
                    let name = i["name"].as_str().unwrap();
                    if let Some(v) = i.get("value") {
                        // The census writes each f32 as the shortest f64 repr; compare as f32 (serde_json's
                        // default float parsing may be one f64 ulp off).
                        let v: Vec<f32> = v
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_f64().unwrap() as f32)
                            .collect();
                        let want: Vec<f32> = match scalars
                            .iter()
                            .find(|(kn, n, _)| *kn == k.name && *n == name)
                        {
                            Some(&(_, _, s)) => vec![s],
                            None if name.ends_with('p') || name.starts_with("sb") => vec![0.0; 8],
                            None => panic!("{} input {name} has an unexpected value", k.name),
                        };
                        assert_eq!(v, want, "{} input {name}", k.name);
                    }
                }
            }
        }
    }

    #[test]
    fn check_rejects_other_window_shapes() {
        let mut d = reduced_dims();
        d.inter = 2304;
        assert!(d.check().is_err());
        let mut d = reduced_dims();
        d.n_experts = 384; // the real model: only the template-driven gate/up change
        d.check().unwrap();
        assert_eq!(d.sinkhorn_tg(), 48);
    }

    /// A small deterministic generator for test inputs (xorshift64*).
    pub(crate) struct Rng(u64);

    impl Rng {
        pub(crate) fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }

        pub(crate) fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        /// Uniform in [-1, 1).
        pub(crate) fn f32(&mut self) -> f32 {
            (self.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }

        pub(crate) fn f32s(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32() * scale).collect()
        }

        /// MXFP4 nibbles: every code is finite.
        pub(crate) fn fp4_words(&mut self, n: usize) -> Vec<u32> {
            (0..n).map(|_| self.next_u64() as u32).collect()
        }

        /// MXFP8 (e4m3) bytes without the NaN codes (0x7f, 0xff).
        pub(crate) fn fp8_words(&mut self, n: usize) -> Vec<u32> {
            (0..n)
                .map(|_| {
                    let b = (self.next_u64() as u32)
                        .to_le_bytes()
                        .map(|b| if b & 0x7f == 0x7f { b - 1 } else { b });
                    u32::from_le_bytes(b)
                })
                .collect()
        }

        /// e8m0 scales from 2^-8 to 2^-1.
        pub(crate) fn scales(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| 119 + (self.next_u64() % 8) as u8).collect()
        }
    }

    pub(crate) fn bf16(v: &[f32], shape: &[i32]) -> Array {
        leo_mlx::ops::astype(&Array::from_slice(v, shape), Dtype::BF16).unwrap()
    }

    /// Random weights of the FFN's gate/up half at `d`'s shapes.
    pub(crate) struct UpWeights {
        pub norm_w: Array,
        pub scale: Array,
        pub base: Array,
        pub gate_w: Array,
        pub bias: Array,
        pub w1: Mx,
        pub w3: Mx,
        pub sw1: Mx,
        pub sw3: Mx,
    }

    pub(crate) fn random_up_weights(d: &FfnDims, r: &mut Rng) -> UpWeights {
        let (dim, inter, ne) = (d.dim, d.inter, d.n_experts);
        let n = |s: &[i32]| s.iter().map(|&x| x as usize).product::<usize>();
        let routed = |r: &mut Rng| {
            let (ws, ss) = ([ne, inter, dim / 8], [ne, inter, dim / 32]);
            Mx {
                weight: Array::from_slice(&r.fp4_words(n(&ws)), &ws),
                scales: Array::from_slice(&r.scales(n(&ss)), &ss),
            }
        };
        let w1 = routed(r);
        let w3 = routed(r);
        let shared = |r: &mut Rng| {
            let (ws, ss) = ([inter, dim / 4], [inter, dim / 32]);
            Mx {
                weight: Array::from_slice(&r.fp8_words(n(&ws)), &ws),
                scales: Array::from_slice(&r.scales(n(&ss)), &ss),
            }
        };
        UpWeights {
            norm_w: bf16(&r.f32s(dim as usize, 1.0), &[dim]),
            scale: Array::from_slice(&r.f32s(3, 1.0), &[3]),
            base: Array::from_slice(&r.f32s(d.mix() as usize, 1.0), &[d.mix()]),
            gate_w: bf16(&r.f32s(n(&[ne, dim]), 0.05), &[ne, dim]),
            bias: Array::from_slice(&r.f32s(ne as usize, 0.1), &[ne]),
            w1,
            w3,
            sw1: shared(r),
            sw3: shared(r),
        }
    }

    /// Random mix_partial_b outputs as the reference's mixfold tests make them: sums of squares are >= 0.
    pub(crate) fn random_partial(d: &FfnDims, r: &mut Rng, scale: f32) -> (Array, Array) {
        let n = (d.nparts() * (d.mix() + 2)) as usize;
        let mut partial = r.f32s(n, scale);
        let sq = 2 * d.nparts() as usize;
        for p in &mut partial[n - sq..] {
            *p = p.abs() * scale;
        }
        let xpre = bf16(&r.f32s(d.dim as usize, scale), &[d.dim]);
        (Array::from_slice(&partial, &[n as i32]), xpre)
    }

    /// Gate and up on random inputs: outputs are finite, the router picks distinct experts, the top-k of
    /// scores + bias (checked on the CPU from the GPU's scores) with weights scores ÷ sum × route_scale, and two
    /// runs are byte-identical.
    #[test]
    fn gate_up_smoke() {
        let _gpu = leo_mlx::test::gpu_lock();
        let d = reduced_dims();
        d.check().unwrap();
        let (k, c) = (FfnKernels::new().unwrap(), FfnConsts::new(&d).unwrap());
        let mut r = Rng::new(18);
        let w = random_up_weights(&d, &mut r);
        for (case, scale) in [0.01f32, 1.0, 30.0].into_iter().enumerate() {
            let (partial, xpre) = random_partial(&d, &mut r, scale);
            let run = || {
                let g = k
                    .ffn_gate(
                        &d,
                        &c,
                        &GateIn {
                            partial: &partial,
                            xpre: &xpre,
                            norm_w: &w.norm_w,
                            scale: &w.scale,
                            base: &w.base,
                            gate_w: &w.gate_w,
                        },
                    )
                    .unwrap();
                let up = k
                    .moe_up(
                        &d,
                        &c,
                        &UpIn {
                            scores: &g.scores,
                            xq: &g.xq,
                            bias: &w.bias,
                            w1: &w.w1,
                            w3: &w.w3,
                            sw1: &w.sw1,
                            sw3: &w.sw3,
                        },
                    )
                    .unwrap();
                (g, up)
            };
            let (g, up) = run();
            let coef = g.coef.to_vec::<f32>().unwrap();
            let scores = g.scores.to_vec::<f32>().unwrap();
            let xq = g.xq.to_vec::<f32>().unwrap();
            let hq = up.hq.to_vec::<f32>().unwrap();
            let idx = up.idx.to_vec::<i32>().unwrap();
            let rw = up.w.to_vec::<f32>().unwrap();
            assert!(coef.iter().all(|v| v.is_finite()), "case {case}: coef");
            assert!(xq.iter().all(|v| v.is_finite()), "case {case}: xq");
            assert!(hq.iter().all(|v| v.is_finite()), "case {case}: hq");
            assert!(
                scores.iter().all(|v| v.is_finite() && *v >= 0.0),
                "case {case}: scores {scores:?}"
            );

            let bias = w.bias.to_vec::<f32>().unwrap();
            let mut order: Vec<usize> = (0..scores.len()).collect();
            order.sort_by(|&a, &b| (scores[b] + bias[b]).total_cmp(&(scores[a] + bias[a])));
            let mut want: Vec<i32> = order[..d.topk as usize].iter().map(|&e| e as i32).collect();
            let mut got = idx.clone();
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, want, "case {case}: router ids (scores {scores:?})");
            let sum: f32 = idx.iter().map(|&e| scores[e as usize]).sum();
            for (j, &e) in idx.iter().enumerate() {
                let want = scores[e as usize] / (sum + 1e-20) * d.route_scale;
                assert!(
                    (rw[j] - want).abs() <= 1e-6 * want.abs(),
                    "case {case}: weight {j}: {} vs {want}",
                    rw[j]
                );
            }
            let total: f32 = rw.iter().sum();
            assert!(
                (total - d.route_scale).abs() < 1e-5,
                "case {case}: Σw {total}"
            );

            let (g2, up2) = run();
            assert_eq!(coef, g2.coef.to_vec::<f32>().unwrap(), "case {case}: rerun");
            assert_eq!(xq, g2.xq.to_vec::<f32>().unwrap(), "case {case}: rerun");
            assert_eq!(hq, up2.hq.to_vec::<f32>().unwrap(), "case {case}: rerun");
            assert_eq!(idx, up2.idx.to_vec::<i32>().unwrap(), "case {case}: rerun");
        }
    }

    /// The raw bits of a bf16 array.
    pub(crate) fn bits(a: &Array) -> Vec<u16> {
        leo_mlx::ops::view(a, Dtype::U16)
            .unwrap()
            .to_vec::<u16>()
            .unwrap()
    }

    /// Random down weights at `d`'s shapes: (routed w2 MXFP4, shared w2 MXFP8).
    pub(crate) fn random_down_weights(d: &FfnDims, r: &mut Rng) -> (Mx, Mx) {
        let n = |s: &[i32]| s.iter().map(|&x| x as usize).product::<usize>();
        let (ws, ss) = (
            [d.n_experts, d.dim, d.inter / 8],
            [d.n_experts, d.dim, d.inter / 32],
        );
        let w2 = Mx {
            weight: Array::from_slice(&r.fp4_words(n(&ws)), &ws),
            scales: Array::from_slice(&r.scales(n(&ss)), &ss),
        };
        let (ws, ss) = ([d.dim, d.inter / 4], [d.dim, d.inter / 32]);
        let sw2 = Mx {
            weight: Array::from_slice(&r.fp8_words(n(&ws)), &ws),
            scales: Array::from_slice(&r.scales(n(&ss)), &ss),
        };
        (w2, sw2)
    }

    /// The stock chain of the window pair: oMLX's `_DOWN` then `hc_post`, unwindowed. Returns (f_own, h3).
    pub(crate) struct Stock {
        down: MetalKernel,
        post: MetalKernel,
    }

    impl Stock {
        pub(crate) fn new() -> Self {
            Self {
                down: STOCK_DOWN.build().unwrap(),
                post: STOCK_POST.build().unwrap(),
            }
        }

        #[allow(clippy::too_many_arguments, reason = "the kernels' inputs")]
        pub(crate) fn run(
            &self,
            d: &FfnDims,
            c: &FfnConsts,
            up: &UpOut,
            w2: &Mx,
            sw2: &Mx,
            res: &Array,
            post: &Array,
            comb: &Array,
        ) -> (Array, Array) {
            let z = &c.zero8;
            let ins = [
                &up.hq,
                &up.idx,
                &w2.weight,
                &w2.scales,
                z,
                &sw2.weight,
                &sw2.scales,
                z,
            ];
            let f = stock_down_spec(d).call(&self.down, &ins).unwrap().remove(0);
            let h3 = stock_post_spec(d)
                .call(&self.post, &[&f, res, post, comb])
                .unwrap()
                .remove(0);
            (f, h3)
        }
    }

    /// The window pair under `Identity` (peer message bf16 -0.0) is byte-equal to the stock chain, on consecutive
    /// windows (each at advanced seqs).
    #[test]
    fn window_pair_matches_stock() {
        let _gpu = leo_mlx::test::gpu_lock();
        let d = reduced_dims();
        d.check().unwrap();
        let (k, c, stock) = (
            FfnKernels::new().unwrap(),
            FfnConsts::new(&d).unwrap(),
            Stock::new(),
        );
        let comm = leo_tp::Identity::new(1, 2);
        let mut r = Rng::new(2);
        let (w2, sw2) = random_down_weights(&d, &mut r);
        let (hc, dim) = (d.hc, d.dim);
        for round in 0..3 {
            let mut experts: Vec<i32> = (0..d.n_experts).collect();
            for i in 0..experts.len() {
                let j = i + (r.next_u64() as usize) % (experts.len() - i);
                experts.swap(i, j);
            }
            let up = UpOut {
                hq: Array::from_slice(
                    &r.f32s(((d.topk + 1) * d.inter) as usize, 2.0),
                    &[(d.topk + 1) * d.inter],
                ),
                idx: Array::from_slice(&experts[..d.topk as usize], &[d.topk]),
                w: Array::from_slice(&vec![0.25f32; d.topk as usize], &[d.topk]),
            };
            let res = bf16(&r.f32s((hc * dim) as usize, 1.0), &[hc * dim]);
            let post = Array::from_slice(&r.f32s(hc as usize, 2.0), &[hc]);
            let comb = Array::from_slice(&r.f32s((hc * hc) as usize, 1.0), &[hc * hc]);

            let win = comm.window();
            let f_own = k.produce_moe(&d, &c, &win, &up, &w2, &sw2).unwrap();
            let h3 = k.consume_moe(&d, &win, &f_own, &res, &post, &comb).unwrap();
            let (sf, sh3) = stock.run(&d, &c, &up, &w2, &sw2, &res, &post, &comb);
            leo_mlx::eval(&[&f_own, &h3, &sf, &sh3]).unwrap();
            let f_bits = bits(&f_own);
            assert!(
                f_bits.iter().any(|&b| b & 0x7fff != 0),
                "round {round}: f_own is all zero"
            );
            assert_eq!(f_bits, bits(&sf), "round {round}: f_own vs stock _DOWN");
            assert_eq!(bits(&h3), bits(&sh3), "round {round}: h3 vs stock hc_post");
        }
    }
}
