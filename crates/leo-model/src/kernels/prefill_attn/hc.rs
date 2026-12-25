//! The prefill hyper-connection kernels (`omlx:patches/deepseek_v41/hyper_connection.py`) and the MLX ops around
//! them (`language.py:877-960`): `hc_mixes` (tiled projection or, for one row, the f32 GEMV; then the mix weights
//! with Sinkhorn), `hc_pre_norm` and `hc_post`. Shared by the attention half and the FFN half.
//!
//! Every kernel here is written for four streams (`hc_mult == 4`): the projection has 24 = (2 + 4) · 4 outputs and
//! Sinkhorn a 4 × 4 matrix per row.
//!
//! Short chunks: stock runs `deepseek_v41_sinkhorn_lanes` (in the census) for ≤ 64 rows. Its lanes repeat
//! the per-row kernel's serial sum order, so both are bit-identical (checked with oMLX on 1, 5, 15 and 64 rows, and on
//! the oracle bundle's short chunks); this port runs the per-row kernel for every row count (one path, no switch).

use super::{In, Spec, numel, u};
use crate::kernels::def::{KernelDef, kernel_file};
use anyhow::{Result, ensure};
use leo_mlx::tap::stage;
use leo_mlx::{Array, Dtype, MetalKernel, TArg, ops};

/// The streams every hc kernel was written for.
pub(crate) const HC: i32 = 4;
/// Mix coefficients per row: pre (4), post (4), comb (4 × 4).
pub(crate) const MIX: i32 = (2 + HC) * HC;
/// Rows per threadgroup and threads per threadgroup of the projection (`_ROWS`, `_THREADS`).
const PROJ_RM: i32 = 16;
const PROJ_NT: i32 = 512;
/// The projection's width (4 · dim) must be a multiple of this (`PROJECTION_WIDTH_MULTIPLE`).
pub(crate) const PROJ_WIDTH_MULTIPLE: i32 = 8 * PROJ_NT / 32;
/// The pre-norm kernel holds a row in registers: dim ≤ 8192 (`hc_pre_norm`'s condition).
const PRE_NORM_MAX_DIM: i32 = 8192;

pub(crate) const PROJECTION: KernelDef = KernelDef {
    name: "deepseek_v41_hc_projection_tiled",
    inputs: &["x", "fn", "eps"],
    outputs: &["y"],
    source: kernel_file!("omlx/prefill/deepseek_v41_hc_projection_tiled.metal"),
    header: Some(kernel_file!(
        "omlx/prefill/deepseek_v41_hc_projection_tiled.h"
    )),
};

pub(crate) const SINKHORN: KernelDef = KernelDef {
    name: "deepseek_v41_sinkhorn",
    inputs: &["x", "eps"],
    outputs: &["y"],
    source: kernel_file!("omlx/prefill/deepseek_v41_sinkhorn.metal"),
    header: Some(kernel_file!("omlx/headers/no_contract_no_reassociate.h")),
};

pub(crate) const PRE_NORM: KernelDef = KernelDef {
    name: "deepseek_v41_hc_pre_norm",
    inputs: &["x", "pre", "weight", "eps"],
    outputs: &["y"],
    source: kernel_file!("omlx/prefill/deepseek_v41_hc_pre_norm.metal"),
    header: Some(kernel_file!("omlx/headers/no_contract.h")),
};

pub(crate) const POST: KernelDef = KernelDef {
    name: "deepseek_v41_hc_post",
    inputs: &["x", "residual", "post", "comb"],
    outputs: &["y"],
    source: kernel_file!("omlx/prefill/deepseek_v41_hc_post.metal"),
    header: Some(kernel_file!("omlx/headers/no_contract.h")),
};

/// The hyper-connection scalars of `Config` (`hc_mult`, `norm_eps`, `hc_eps`, `hc_sinkhorn_iters`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct HcDims {
    pub hc: i32,
    pub norm_eps: f32,
    pub hc_eps: f32,
    pub sinkhorn_iters: i32,
}

/// One sublayer's hyper-connection weights (`hc_attn_*` or `hc_ffn_*`).
pub(crate) struct HcWeights<'a> {
    /// f32 [24, 4 · dim].
    pub fn_: &'a Array,
    /// f32 [3].
    pub scale: &'a Array,
    /// f32 [24].
    pub base: &'a Array,
}

/// `hc_mixes`'s coefficients: pre f32 [.., 4], post f32 [.., 4], comb f32 [.., 4, 4].
pub(crate) struct Mixes {
    pub pre: Array,
    pub post: Array,
    pub comb: Array,
}

fn check_dt(what: &str, dt: Dtype) -> Result<()> {
    ensure!(
        matches!(dt, Dtype::BF16 | Dtype::F16 | Dtype::F32),
        "{what}: dtype {dt:?}"
    );
    Ok(())
}

/// `fused_hc_projection(x, fn, eps)`: x [.., 4, dim] → y f32 [.., 24] (per row `x·fnᵀ · rsqrt(mean(x²) + eps)`).
pub(crate) fn projection_spec(x: &[i32], dt: Dtype, eps: f32) -> Result<Spec> {
    check_dt("hc projection", dt)?;
    let n = x.len();
    ensure!(
        n >= 2 && x[n - 2] == HC && x[n - 1] > 0,
        "hc projection of {x:?}: not [.., {HC}, dim]"
    );
    let k = HC * x[n - 1];
    ensure!(
        k % PROJ_WIDTH_MULTIPLE == 0,
        "hc projection width {k} is not a multiple of {PROJ_WIDTH_MULTIPLE}"
    );
    let rows = numel(&x[..n - 2])?;
    ensure!(rows > 0, "hc projection of no rows");
    numel(x)?;
    let mut out = x[..n - 2].to_vec();
    out.push(MIX);
    Ok(Spec {
        template: vec![
            ("T", TArg::Dtype(dt)),
            ("K", TArg::Int(k)),
            ("RM", TArg::Int(PROJ_RM)),
            ("NT", TArg::Int(PROJ_NT)),
        ],
        grid: [u((rows + PROJ_RM - 1) / PROJ_RM * PROJ_NT), 1, 1],
        threadgroup: [u(PROJ_NT), 1, 1],
        inputs: vec![
            In::Array(x.to_vec(), dt),
            In::Array(vec![MIX, k], Dtype::F32),
            In::F32(vec![eps]),
        ],
        outputs: vec![(out, Dtype::F32)],
    })
}

/// `sinkhorn(comb, eps, iters)` on f32 [.., 4, 4], one thread per matrix.
pub(crate) fn sinkhorn_spec(x: &[i32], eps: f32, iters: i32) -> Result<Spec> {
    let n = x.len();
    ensure!(
        n >= 2 && x[n - 2] == HC && x[n - 1] == HC,
        "sinkhorn of {x:?}: not [.., 4, 4]"
    );
    let rows = numel(&x[..n - 2])?;
    ensure!(rows > 0, "sinkhorn of no rows");
    Ok(Spec {
        template: vec![("ITERS", TArg::Int(iters.max(1)))],
        grid: [u(rows), 1, 1],
        threadgroup: [32, 1, 1],
        inputs: vec![In::Array(x.to_vec(), Dtype::F32), In::F32(vec![eps])],
        outputs: vec![(x.to_vec(), Dtype::F32)],
    })
}

/// `fused_hc_pre_norm(x, pre, weight, eps)`: x [.., 4, dim], pre f32 [.., 4], weight [dim] → y [.., dim] in x's
/// dtype (Σᵢ x·pre rounded to that dtype, then RMS-normalised in f32).
pub(crate) fn pre_norm_spec(x: &[i32], dt: Dtype, weight_dt: Dtype, eps: f32) -> Result<Spec> {
    check_dt("hc_pre_norm", dt)?;
    check_dt("hc_pre_norm weight", weight_dt)?;
    let n = x.len();
    ensure!(
        n >= 2 && x[n - 2] == HC && (1..=PRE_NORM_MAX_DIM).contains(&x[n - 1]),
        "hc_pre_norm of {x:?}: not [.., {HC}, dim ≤ {PRE_NORM_MAX_DIM}]"
    );
    let dim = x[n - 1];
    let rows = numel(&x[..n - 2])?;
    ensure!(rows > 0, "hc_pre_norm of no rows");
    numel(x)?;
    let mut out = x[..n - 2].to_vec();
    out.push(dim);
    Ok(Spec {
        template: vec![("T", TArg::Dtype(dt)), ("D", TArg::Int(dim))],
        grid: [u(numel(&[rows, 256])?), 1, 1],
        threadgroup: [256, 1, 1],
        inputs: vec![
            In::Array(x.to_vec(), dt),
            In::Array(x[..n - 1].to_vec(), Dtype::F32),
            In::Array(vec![dim], weight_dt),
            In::F32(vec![eps]),
        ],
        outputs: vec![(out, dt)],
    })
}

/// `fused_hc_post(x, residual, post, comb)`: x [.., dim], residual [.., 4, dim] (x's dtype), post f32 [.., 4],
/// comb f32 [.., 4, 4] → [.., 4, dim]: `y[j] = post[j]·x + Σᵢ comb[i][j]·residual[i]`.
pub(crate) fn post_spec(x: &[i32], dt: Dtype) -> Result<Spec> {
    check_dt("hc_post", dt)?;
    let n = x.len();
    ensure!(n >= 1 && x[n - 1] > 0, "hc_post of {x:?}");
    let size = numel(x)?;
    let lead = &x[..n - 1];
    let with = |tail: &[i32]| [lead, tail].concat();
    let residual = with(&[HC, x[n - 1]]);
    numel(&residual)?;
    Ok(Spec {
        template: vec![("T", TArg::Dtype(dt)), ("D", TArg::Int(x[n - 1]))],
        grid: [u(size), 1, 1],
        threadgroup: [256, 1, 1],
        inputs: vec![
            In::Array(x.to_vec(), dt),
            In::Array(residual.clone(), dt),
            In::Array(with(&[HC]), Dtype::F32),
            In::Array(with(&[HC, HC]), Dtype::F32),
        ],
        outputs: vec![(residual, dt)],
    })
}

/// The hyper-connection kernels, built once and shared by every layer and both halves.
pub(crate) struct HcKernels {
    projection: MetalKernel,
    sinkhorn: MetalKernel,
    pre_norm: MetalKernel,
    post: MetalKernel,
}

fn scalar(v: f32) -> Array {
    Array::from_slice(&[v], &[1])
}

/// `a[..., lo:hi]`.
fn last_slice(a: &Array, lo: i32, hi: i32) -> Result<Array> {
    let s = a.shape();
    let n = s.len();
    let mut start = vec![0; n];
    let mut stop = s.clone();
    start[n - 1] = lo;
    stop[n - 1] = hi;
    ops::slice(a, &start, &stop, &vec![1; n])
}

impl HcKernels {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            projection: PROJECTION.build()?,
            sinkhorn: SINKHORN.build()?,
            pre_norm: PRE_NORM.build()?,
            post: POST.build()?,
        })
    }

    /// `fused_hc_projection`: x [.., 4, dim] (bf16), fn f32 [24, 4 · dim] → f32 [.., 24].
    pub(crate) fn projection(&self, x: &Array, fn_: &Array, eps: f32) -> Result<Array> {
        let [y] =
            projection_spec(&x.shape(), x.dtype(), eps)?.call_n(&self.projection, &[x, fn_])?;
        Ok(y)
    }

    /// `sinkhorn(comb, eps, iters)`: f32 [.., 4, 4].
    pub(crate) fn sinkhorn(&self, comb: &Array, eps: f32, iters: i32) -> Result<Array> {
        let [y] = sinkhorn_spec(&comb.shape(), eps, iters)?.call_n(&self.sinkhorn, &[comb])?;
        Ok(y)
    }

    /// `_hc_mix_weights(mixes, scale, base, n, hc_eps, iters)` (`language.py:877`): mixes f32 [.., 24].
    pub(crate) fn mix_weights(
        &self,
        mixes: &Array,
        scale: &Array,
        base: &Array,
        d: &HcDims,
    ) -> Result<Mixes> {
        ensure!(d.hc == HC, "hc_mult {}: the hc kernels take {HC}", d.hc);
        let n = HC;
        let eps = scalar(d.hc_eps);
        let sc = |i: i32| ops::slice(scale, &[i], &[i + 1], &[1]);
        let bs = |lo: i32, hi: i32| ops::slice(base, &[lo], &[hi], &[1]);
        // pre = sigmoid(mixes[..., :n] * scale[0] + base[:n]) + hc_eps
        let pre = ops::add(
            &ops::sigmoid(&ops::add(
                &ops::multiply(&last_slice(mixes, 0, n)?, &sc(0)?)?,
                &bs(0, n)?,
            )?)?,
            &eps,
        )?;
        // post = 2 * sigmoid(mixes[..., n:2n] * scale[1] + base[n:2n])
        let post = ops::multiply(
            &scalar(2.0),
            &ops::sigmoid(&ops::add(
                &ops::multiply(&last_slice(mixes, n, 2 * n)?, &sc(1)?)?,
                &bs(n, 2 * n)?,
            )?)?,
        )?;
        // comb = softmax((mixes[..., 2n:] * scale[2] + base[2n:]).reshape(.., n, n), -1) + hc_eps
        let mut shape = mixes.shape();
        shape.pop();
        shape.extend([n, n]);
        let comb = ops::reshape(
            &ops::add(
                &ops::multiply(&last_slice(mixes, 2 * n, MIX)?, &sc(2)?)?,
                &bs(2 * n, MIX)?,
            )?,
            &shape,
        )?;
        let comb = ops::add(&ops::softmax(&comb, &[-1], false)?, &eps)?;
        let comb = self.sinkhorn(&comb, d.hc_eps, d.sinkhorn_iters)?;
        Ok(Mixes { pre, post, comb })
    }

    /// `hc_mixes(x, fn, scale, base, c)` (`language.py:894`): x bf16 [1, L, 4, dim]. Two or more rows take the
    /// tiled projection; one row the f32 GEMV of `_hc_mixes`.
    pub(crate) fn hc_mixes(&self, x: &Array, w: &HcWeights, d: &HcDims) -> Result<Mixes> {
        let s = x.shape();
        ensure!(
            s.len() == 4 && s[2] == HC && x.dtype() == Dtype::BF16,
            "hc_mixes of {s:?} {:?}: not bf16 [1, L, {HC}, dim]",
            x.dtype()
        );
        let mixes = if s[1] >= 2 {
            self.projection(x, w.fn_, d.norm_eps)?
        } else {
            // flat = x.flatten(-2).astype(f32); mixes = (flat @ fn.T) * rsqrt(mean(flat * flat, -1) + norm_eps)
            let flat = ops::astype(&ops::flatten(x, -2, -1)?, Dtype::F32)?;
            let ms = ops::mean(&ops::multiply(&flat, &flat)?, &[-1], true)?;
            ops::multiply(
                &ops::matmul(&flat, &ops::transpose(w.fn_, &[1, 0])?)?,
                &ops::rsqrt(&ops::add(&ms, &scalar(d.norm_eps))?)?,
            )?
        };
        let mixes = self.mix_weights(&mixes, w.scale, w.base, d)?;
        stage("hc_mixes", &[&mixes.pre, &mixes.post, &mixes.comb])?;
        Ok(mixes)
    }

    /// `hc_pre_norm(x, pre, weight, eps)` (`language.py:916`): x [1, L, 4, dim], pre f32 [1, L, 4], weight [dim] →
    /// [1, L, dim] in x's dtype.
    pub(crate) fn hc_pre_norm(
        &self,
        x: &Array,
        pre: &Array,
        weight: &Array,
        eps: f32,
    ) -> Result<Array> {
        let [y] = pre_norm_spec(&x.shape(), x.dtype(), weight.dtype(), eps)?
            .call_n(&self.pre_norm, &[x, pre, weight])?;
        Ok(y)
    }

    /// `hc_post(x, residual, post, comb)` (`language.py:941`): x bf16 [1, L, dim], residual bf16 [1, L, 4, dim],
    /// post f32 [1, L, 4], comb f32 [1, L, 4, 4] → bf16 [1, L, 4, dim].
    pub(crate) fn hc_post(
        &self,
        x: &Array,
        residual: &Array,
        post: &Array,
        comb: &Array,
    ) -> Result<Array> {
        let [y] =
            post_spec(&x.shape(), x.dtype())?.call_n(&self.post, &[x, residual, post, comb])?;
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dspark::verify::tests::raw;
    use crate::kernels::census::{self, check_call, check_def, in_shape, prefill_calls};
    use crate::kernels::ffn::tests::{Rng, bf16, bits};
    use leo_mlx::test::gpu_lock;

    /// The reduced model's hc scalars (the census's).
    fn dims() -> HcDims {
        HcDims {
            hc: 4,
            norm_eps: 1e-20,
            hc_eps: 1e-6,
            sinkhorn_iters: 20,
        }
    }

    fn dtype_of(call: &serde_json::Value, input: &str) -> Dtype {
        let i = call["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .find(|i| i["name"] == input)
            .unwrap();
        match i["dtype"].as_str().unwrap() {
            "bfloat16" => Dtype::BF16,
            "float32" => Dtype::F32,
            other => panic!("dtype {other}"),
        }
    }

    #[test]
    fn hc_kernels_match_manifest() {
        let m = census::prefill();
        for k in [&PROJECTION, &SINKHORN, &PRE_NORM, &POST] {
            check_def(m, k);
        }
        let d = dims();
        for c in prefill_calls(PROJECTION.name) {
            let x = in_shape(c, "x");
            check_call(
                &PROJECTION,
                &projection_spec(&x, dtype_of(c, "x"), d.norm_eps).unwrap(),
                c,
            );
        }
        for c in prefill_calls(SINKHORN.name) {
            let spec = sinkhorn_spec(&in_shape(c, "x"), d.hc_eps, d.sinkhorn_iters).unwrap();
            check_call(&SINKHORN, &spec, c);
        }
        for c in prefill_calls(PRE_NORM.name) {
            let spec = pre_norm_spec(
                &in_shape(c, "x"),
                dtype_of(c, "x"),
                dtype_of(c, "weight"),
                d.norm_eps,
            )
            .unwrap();
            check_call(&PRE_NORM, &spec, c);
        }
        for c in prefill_calls(POST.name) {
            let spec = post_spec(&in_shape(c, "x"), dtype_of(c, "x")).unwrap();
            check_call(&POST, &spec, c);
        }
    }

    #[test]
    fn hc_specs_reject_other_shapes() {
        assert!(projection_spec(&[1, 8, 3, 5120], Dtype::BF16, 0.0).is_err());
        assert!(projection_spec(&[1, 8, 4, 100], Dtype::BF16, 0.0).is_err());
        assert!(sinkhorn_spec(&[1, 8, 4, 3], 0.0, 1).is_err());
        assert!(pre_norm_spec(&[1, 8, 4, 8200], Dtype::BF16, Dtype::BF16, 0.0).is_err());
        assert!(post_spec(&[1, 8, 4096], Dtype::I32).is_err());
    }

    fn f32s(a: &Array) -> Vec<f32> {
        ops::astype(a, Dtype::F32).unwrap().to_vec::<f32>().unwrap()
    }

    fn bf16_round(v: f32) -> f32 {
        let b = v.to_bits();
        f32::from_bits(((b + 0x7fff + ((b >> 16) & 1)) >> 16) << 16)
    }

    /// hc_post equals its arithmetic (fma chain over the streams, then `post·x + sum` unfused) bit for bit, and
    /// a second run gives the same bytes.
    #[test]
    fn hc_post_matches_its_arithmetic() {
        let _g = gpu_lock();
        let k = HcKernels::new().unwrap();
        let (l, dim) = (5usize, 512usize);
        let mut r = Rng::new(7);
        let xv: Vec<f32> = r.f32s(l * dim, 2.0).into_iter().map(bf16_round).collect();
        let rv: Vec<f32> = r
            .f32s(l * 4 * dim, 2.0)
            .into_iter()
            .map(bf16_round)
            .collect();
        let pv = r.f32s(l * 4, 2.0);
        let cv = r.f32s(l * 16, 1.0);
        let (li, di) = (l as i32, dim as i32);
        let x = bf16(&xv, &[1, li, di]);
        let res = bf16(&rv, &[1, li, 4, di]);
        let post = Array::from_slice(&pv, &[1, li, 4]);
        let comb = Array::from_slice(&cv, &[1, li, 4, 4]);
        let y = k.hc_post(&x, &res, &post, &comb).unwrap();
        assert_eq!(y.shape(), [1, li, 4, di]);
        let got = bits(&y);
        let mut want = vec![0u16; l * 4 * dim];
        for row in 0..l {
            for d in 0..dim {
                let value = xv[row * dim + d];
                for j in 0..4 {
                    let mut sum = 0f32;
                    for i in 0..4 {
                        sum = cv[row * 16 + i * 4 + j].mul_add(rv[(row * 4 + i) * dim + d], sum);
                    }
                    let v = pv[row * 4 + j] * value + sum;
                    want[(row * 4 + j) * dim + d] = (bf16_round(v).to_bits() >> 16) as u16;
                }
            }
        }
        assert_eq!(got, want);
        assert_eq!(bits(&k.hc_post(&x, &res, &post, &comb).unwrap()), got);
    }

    /// hc_pre_norm equals its arithmetic bit for bit when `eps` swamps the mean square (eps = 2^40, mean square ≲
    /// 2^7: the sum rounds to eps, so neither the GPU's reduction order nor its rsqrt matter and the scale is
    /// exactly 2^-20); on random inputs with the model's eps it is within one bf16 step of an f64 reference and
    /// deterministic.
    #[test]
    fn hc_pre_norm_matches_its_arithmetic() {
        let _g = gpu_lock();
        let k = HcKernels::new().unwrap();
        let (l, dim) = (3usize, 5120usize);
        let (li, di) = (l as i32, dim as i32);
        let mut r = Rng::new(11);
        let big = 2f32.powi(40);
        let xv: Vec<f32> = r
            .f32s(l * 4 * dim, 4.0)
            .into_iter()
            .map(bf16_round)
            .collect();
        let pv = r.f32s(l * 4, 1.0);
        let wv: Vec<f32> = r.f32s(dim, 1.5).into_iter().map(bf16_round).collect();
        let x = bf16(&xv, &[1, li, 4, di]);
        let pre = Array::from_slice(&pv, &[1, li, 4]);
        let w = bf16(&wv, &[di]);
        let y = k.hc_pre_norm(&x, &pre, &w, big).unwrap();
        assert_eq!(y.shape(), [1, li, di]);
        let mut want = Vec::new();
        for row in 0..l {
            let vals: Vec<f32> = (0..dim)
                .map(|d| {
                    let mut v = 0f32;
                    for i in 0..4 {
                        v += xv[(row * 4 + i) * dim + d] * pv[row * 4 + i];
                    }
                    bf16_round(v)
                })
                .collect();
            let total: f32 = vals.iter().map(|v| v * v).sum();
            assert_eq!(total / dim as f32 + big, big);
            let s = 2f32.powi(-20);
            want.extend(
                vals.iter()
                    .zip(&wv)
                    .map(|(v, w)| (bf16_round((v * s) * w).to_bits() >> 16) as u16),
            );
        }
        assert_eq!(bits(&y), want);

        // random case, the model's eps
        let eps = 1e-20f32;
        let xv: Vec<f32> = r
            .f32s(l * 4 * dim, 3.0)
            .into_iter()
            .map(bf16_round)
            .collect();
        let pv = r.f32s(l * 4, 1.0);
        let x = bf16(&xv, &[1, li, 4, di]);
        let pre = Array::from_slice(&pv, &[1, li, 4]);
        let y = k.hc_pre_norm(&x, &pre, &w, eps).unwrap();
        let got = f32s(&y);
        for row in 0..l {
            let vals: Vec<f64> = (0..dim)
                .map(|d| {
                    let mut v = 0f32;
                    for i in 0..4 {
                        v += xv[(row * 4 + i) * dim + d] * pv[row * 4 + i];
                    }
                    f64::from(bf16_round(v))
                })
                .collect();
            let s = 1.0 / (vals.iter().map(|v| v * v).sum::<f64>() / dim as f64).sqrt();
            for d in 0..dim {
                let want = vals[d] * s * f64::from(wv[d]);
                let g = f64::from(got[row * dim + d]);
                assert!(
                    (g - want).abs() <= want.abs() / 128.0 + 1e-30,
                    "row {row} d {d}: {g} vs {want}"
                );
            }
        }
        assert_eq!(bits(&k.hc_pre_norm(&x, &pre, &w, eps).unwrap()), bits(&y));
    }

    /// The per-row Sinkhorn kernel equals its serial arithmetic bit for bit.
    #[test]
    fn sinkhorn_matches_its_arithmetic() {
        let _g = gpu_lock();
        let k = HcKernels::new().unwrap();
        let d = dims();
        let rows = 37usize;
        let mut r = Rng::new(3);
        let v: Vec<f32> = r
            .f32s(rows * 16, 1.0)
            .iter()
            .map(|x| x.abs() + 1e-6)
            .collect();
        let x = Array::from_slice(&v, &[1, rows as i32, 4, 4]);
        let y = k.sinkhorn(&x, d.hc_eps, d.sinkhorn_iters).unwrap();
        let got = y.to_vec::<f32>().unwrap();
        let eps = d.hc_eps;
        let mut want = v.clone();
        for m in want.chunks_mut(16) {
            for it in 0..d.sinkhorn_iters {
                if it > 0 {
                    for r in 0..4 {
                        let mut t = 0f32;
                        for c in 0..4 {
                            t += m[r * 4 + c];
                        }
                        t += eps;
                        for c in 0..4 {
                            m[r * 4 + c] /= t;
                        }
                    }
                }
                for c in 0..4 {
                    let mut t = 0f32;
                    for r in 0..4 {
                        t += m[r * 4 + c];
                    }
                    t += eps;
                    for r in 0..4 {
                        m[r * 4 + c] /= t;
                    }
                }
            }
        }
        assert_eq!(
            got.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
        );
    }

    /// A reference `hc_mixes` in f64: (pre, post, comb) per row.
    fn mixes_ref(
        x: &[f32],
        rows: usize,
        dim: usize,
        f: &[f32],
        sc: &[f32],
        base: &[f32],
        d: &HcDims,
    ) -> Vec<f64> {
        let k = 4 * dim;
        let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
        let mut out = Vec::new();
        for row in 0..rows {
            let xr = &x[row * k..(row + 1) * k];
            let ms = xr.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / k as f64;
            let rs = 1.0 / (ms + f64::from(d.norm_eps)).sqrt();
            let m: Vec<f64> = (0..24)
                .map(|j| {
                    let dot: f64 = xr
                        .iter()
                        .zip(&f[j * k..(j + 1) * k])
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    dot * rs
                })
                .collect();
            let eps = f64::from(d.hc_eps);
            for j in 0..4 {
                out.push(sig(m[j] * f64::from(sc[0]) + f64::from(base[j])) + eps);
            }
            for j in 4..8 {
                out.push(2.0 * sig(m[j] * f64::from(sc[1]) + f64::from(base[j])));
            }
            let mut c = [0f64; 16];
            for i in 0..4 {
                let z: Vec<f64> = (0..4)
                    .map(|j| m[8 + i * 4 + j] * f64::from(sc[2]) + f64::from(base[8 + i * 4 + j]))
                    .collect();
                let mx = z.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = z.iter().map(|v| (v - mx).exp()).collect();
                let s: f64 = e.iter().sum();
                for j in 0..4 {
                    c[i * 4 + j] = e[j] / s + eps;
                }
            }
            for it in 0..d.sinkhorn_iters {
                if it > 0 {
                    for r in 0..4 {
                        let t: f64 = c[r * 4..r * 4 + 4].iter().sum::<f64>() + eps;
                        c[r * 4..r * 4 + 4].iter_mut().for_each(|v| *v /= t);
                    }
                }
                for col in 0..4 {
                    let t: f64 = (0..4).map(|r| c[r * 4 + col]).sum::<f64>() + eps;
                    (0..4).for_each(|r| c[r * 4 + col] /= t);
                }
            }
            out.extend(c);
        }
        out
    }

    /// hc_mixes on 1 row (f32 GEMV) and on 19 rows (tiled projection: a partial threadgroup) against an f64
    /// reference, and deterministic.
    #[test]
    fn hc_mixes_matches_reference() {
        let _g = gpu_lock();
        let k = HcKernels::new().unwrap();
        let d = dims();
        let dim = 512usize;
        let mut r = Rng::new(5);
        let f = r.f32s(24 * 4 * dim, 0.05);
        let sc = vec![0.7f32, 1.3, 0.9];
        let base = r.f32s(24, 0.5);
        let fa = Array::from_slice(&f, &[24, 4 * dim as i32]);
        let sa = Array::from_slice(&sc, &[3]);
        let ba = Array::from_slice(&base, &[24]);
        let w = HcWeights {
            fn_: &fa,
            scale: &sa,
            base: &ba,
        };
        for rows in [1usize, 19] {
            let xv: Vec<f32> = r
                .f32s(rows * 4 * dim, 2.0)
                .into_iter()
                .map(bf16_round)
                .collect();
            let x = bf16(&xv, &[1, rows as i32, 4, dim as i32]);
            let m = k.hc_mixes(&x, &w, &d).unwrap();
            assert_eq!(m.pre.shape(), [1, rows as i32, 4]);
            assert_eq!(m.post.shape(), [1, rows as i32, 4]);
            assert_eq!(m.comb.shape(), [1, rows as i32, 4, 4]);
            let (pre, post, comb) = (f32s(&m.pre), f32s(&m.post), f32s(&m.comb));
            let want = mixes_ref(&xv, rows, dim, &f, &sc, &base, &d);
            for row in 0..rows {
                let got: Vec<f32> = pre[row * 4..row * 4 + 4]
                    .iter()
                    .chain(&post[row * 4..row * 4 + 4])
                    .chain(&comb[row * 16..row * 16 + 16])
                    .copied()
                    .collect();
                for (j, (&g, &w)) in got.iter().zip(&want[row * 24..row * 24 + 24]).enumerate() {
                    assert!(
                        (f64::from(g) - w).abs() <= 1e-4 * w.abs().max(1e-2),
                        "rows {rows} row {row} coef {j}: {g} vs {w}"
                    );
                }
            }
            let m2 = k.hc_mixes(&x, &w, &d).unwrap();
            assert_eq!(raw(&m.pre), raw(&m2.pre));
            assert_eq!(raw(&m.post), raw(&m2.post));
            assert_eq!(raw(&m.comb), raw(&m2.comb));
        }
    }

    /// Against oMLX (the prefill attention oracle bundle): on every fully recorded layer and chunk (s1–s3: 15, 159, 1099 rows;
    /// long: 4095, 301, 5, 4 and 1 rows), hc_mixes(block.in.h, hc_attn_*), hc_pre_norm(block.in.h, block.in.pre,
    /// attn_norm) and hc_post(attn.out.partial, block.in.h, post, comb) are byte-equal to the recorded mixes,
    /// attention input and h.
    #[test]
    fn hc_matches_omlx_bundle() {
        use super::super::oracle::{assert_same, entries, label, load, weight};
        let _g = gpu_lock();
        let k = HcKernels::new().unwrap();
        let d = dims();
        let mut n = 0;
        let mut rows_seen = std::collections::BTreeSet::new();
        for e in entries().iter().filter(|e| e["kind"] == "full") {
            let at = label(e);
            let layer = e["layer"].as_u64().unwrap();
            let t = load(e);
            let get = |n: &str| t.get(n).unwrap_or_else(|| panic!("{at}: no {n}"));
            let w = |n: &str| weight(&format!("layers.{layer}.{n}"));
            let (f, sc, bs) = (w("hc_attn_fn"), w("hc_attn_scale"), w("hc_attn_base"));
            let hw = HcWeights {
                fn_: &f,
                scale: &sc,
                base: &bs,
            };
            let h = get("block.in.h");
            let m = k.hc_mixes(h, &hw, &d).unwrap();
            assert_same(&format!("{at}: pre"), &m.pre, get("hc_mixes.out.pre"));
            assert_same(&format!("{at}: post"), &m.post, get("hc_mixes.out.post"));
            assert_same(&format!("{at}: comb"), &m.comb, get("hc_mixes.out.comb"));
            let x = k
                .hc_pre_norm(h, get("block.in.pre"), &w("attn_norm.weight"), d.norm_eps)
                .unwrap();
            assert_same(&format!("{at}: x"), &x, get("attn.in.x"));
            let h2 = k
                .hc_post(get("attn.out.partial"), h, &m.post, &m.comb)
                .unwrap();
            assert_same(&format!("{at}: h"), &h2, get("hc_post.out.h"));
            rows_seen.insert(h.shape()[1]);
            n += 1;
        }
        assert!(n >= 40, "{n} full entries");
        // the one-row GEMV path and short chunks are among them
        for rows in [1, 4, 5, 15, 159, 1099, 4095] {
            assert!(
                rows_seen.contains(&rows),
                "no {rows}-row chunk: {rows_seen:?}"
            );
        }
    }
}
