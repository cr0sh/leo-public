//! The dense MXFP8 projections against the same weights decoded once to bf16 ([`multiply`]), and the arithmetic ceilings
//! at their depths ([`rates`]).

use std::rc::Rc;

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, eval, ops};
use serde_json::{Value, json};

use super::simd::Simd;
use super::{Case, Layers, Noise, mxfp, pair};
use crate::kernels::engram::Fp8Act;
use crate::load::{LayerWeights, Proj};

type Pick = fn(&LayerWeights) -> Vec<&Proj>;

/// The projections that run side by side on one input.
const GROUPS: [(&str, Pick); 5] = [
    ("wq_b", |l| vec![&l.attn.wq_b]),
    ("wo_b", |l| vec![&l.attn.wo_b]),
    ("wq_a+wkv", |l| vec![&l.attn.wq_a, &l.attn.wkv]),
    ("shared up", |l| {
        vec![&l.ffn.shared_experts_w1, &l.ffn.shared_experts_w3]
    }),
    ("shared down", |l| vec![&l.ffn.shared_experts_w2]),
];

/// The projections as served: `x`, then each matrix's codes and scales.
fn served(x: &[Array]) -> Result<Vec<Array>> {
    x[1..]
        .chunks(2)
        .map(|m| ops::quantized_matmul(&x[0], &mxfp(m, 8), true))
        .collect()
}

/// The products with dense matrices [out, in].
fn dense(x: &[Array]) -> Result<Vec<Array>> {
    x[1..]
        .iter()
        .map(|w| ops::matmul(&x[0], &ops::transpose(w, &[1, 0])?))
        .collect()
}

/// `p` as bf16 [out, in]; exact (checked): e4m3 values with power-of-two scales.
fn decode(p: &Proj) -> Result<Array> {
    let full = ops::dequantize(&mxfp(&pair(p), 8))?;
    let w = ops::astype(&full, Dtype::BF16)?;
    let bits = |a: &Array| ops::view(&ops::astype(a, Dtype::F32)?, Dtype::U32);
    let same = ops::all(&ops::equal(&bits(&w)?, &bits(&full)?)?, &[0, 1], false)?;
    eval(&[&w, &same])?;
    ensure!(
        same.to_vec::<bool>()? == [true],
        "a weight is not exact in bf16"
    );
    Ok(w)
}

/// How far `a` is from `b`, both bf16: values that differ in any bit, and by how much.
fn distance(a: &[Array], b: &[Array]) -> Result<Value> {
    let (mut differ, mut n, mut err, mut norm) = (0u64, 0u64, 0f64, 0f64);
    for (a, b) in a.iter().zip(b) {
        let axes: Vec<i32> = (0..a.shape().len() as i32).collect();
        let ne = ops::not_equal(&ops::view(a, Dtype::U16)?, &ops::view(b, Dtype::U16)?)?;
        let ne = ops::sum(&ops::astype(&ne, Dtype::U32)?, &axes, false)?;
        let bf = ops::astype(b, Dtype::F32)?;
        let d = ops::subtract(&ops::astype(a, Dtype::F32)?, &bf)?;
        let sq = |x: &Array| ops::sum(&ops::multiply(x, x)?, &axes, false);
        let (e, s) = (sq(&d)?, sq(&bf)?);
        eval(&[&ne, &e, &s])?;
        differ += u64::from(ne.to_vec::<u32>()?[0]);
        n += a.shape().iter().map(|&d| d as u64).product::<u64>();
        err += f64::from(e.to_vec::<f32>()?[0]);
        norm += f64::from(s.to_vec::<f32>()?[0]);
    }
    Ok(json!({"equal": differ == 0, "differ": differ, "values": n,
              "rel_l2": (err / norm.max(f64::MIN_POSITIVE)).sqrt()}))
}

/// Act-quantized random rows bf16 [1, l, k], one set per layer.
fn inputs(noise: &Noise, act: &Fp8Act, l: usize, k: i32, n: usize) -> Result<Vec<Array>> {
    (0..n)
        .map(|i| {
            let x = act.call(&noise.acts(&[1, l as i32, k], 100 + i as u32)?)?;
            eval(&[&x])?;
            Ok(x)
        })
        .collect()
}

/// (out, in) of an MXFP8 matrix.
fn shape(p: &Proj) -> (i32, i32) {
    let s = p.weight.shape();
    (s[0], s[1] * 4)
}

/// Every group at each of `rows`, over the layers' real weights: `mxfp8` as served and `bf16` through `matmul`. The
/// record of the second says whether its outputs are the served bytes, over all the layers.
pub fn multiply(w: &Layers, rows: &[usize]) -> Result<Vec<Case>> {
    let (noise, act) = (Noise::new()?, Fp8Act::new()?);
    let mut cases = Vec::new();
    for (name, pick) in GROUPS {
        let projs: Vec<Vec<&Proj>> = w.layers.iter().map(|(_, l)| pick(l)).collect();
        let decoded: Vec<Vec<Array>> = projs
            .iter()
            .map(|v| v.iter().map(|p| decode(p)).collect())
            .collect::<Result<_>>()?;
        let k = shape(projs[0][0]).1;
        let out: i32 = projs[0].iter().map(|p| shape(p).0).sum();
        for &l in rows {
            let xs = inputs(&noise, &act, l, k, projs.len())?;
            let with = |ms: Vec<Vec<Array>>| -> Vec<Vec<Array>> {
                xs.iter()
                    .zip(ms)
                    .map(|(x, m)| std::iter::once(x.clone()).chain(m).collect())
                    .collect()
            };
            let packed = with(
                projs
                    .iter()
                    .map(|v| v.iter().flat_map(|p| pair(p)).collect())
                    .collect(),
            );
            let plain = with(decoded.clone());
            let verdict = packed
                .iter()
                .zip(&plain)
                .map(|(p, d)| distance(&dense(d)?, &served(p)?))
                .collect::<Result<Vec<_>>>()?;
            let meta = json!({"group": name, "rows": l, "k": k, "n": out, "layers": w.ids(),
                              "flops": 2 * l as u64 * k as u64 * out as u64, "activations": "random"});
            let with_form = |form: &str| {
                let mut m = meta.clone();
                m["form"] = json!(form);
                m
            };
            cases.push(Case::operator(
                format!("{name}/{l}/mxfp8"),
                with_form("mxfp8"),
                packed,
                served,
            )?);
            let mut m = with_form("bf16");
            m["against_mxfp8"] = json!(verdict);
            let mut c = Case::operator(format!("{name}/{l}/bf16"), m, plain, dense)?;
            c.tag = "control";
            cases.push(c);
        }
    }
    Ok(cases)
}

/// Bytes of an operand of an in-cache product, at most, where its kernel allows.
const CACHED: i32 = 8 << 20;

/// The square in-cache product of depth `k`: rows, and as many columns. MLX splits a product three times as deep as its
/// larger side, which the projections are not, so there the smallest side that it does not split.
fn side(k: i32, dt: Dtype) -> i32 {
    let side = CACHED / (k * dt.size() as i32) / 32 * 32;
    if side * 3 > k {
        side
    } else {
        ((k / 3 + 1) as u32).next_multiple_of(64) as i32
    }
}

/// The arithmetic ceilings at the projections' depths: one pair of small ordinary buffers multiplied again and again, bf16
/// by `matmul` (on the tensor unit in the projections' own kernel: the records have both pipelines) and fp32 on SIMD
/// groups.
pub fn rates() -> Result<Vec<Case>> {
    let (noise, simd) = (Noise::new()?, Rc::new(Simd::new()?));
    let mut cases = Vec::new();
    for (dt, kind) in [(Dtype::BF16, "bf16"), (Dtype::F32, "fp32 simd")] {
        for k in [1152, 1280, 4096, 5120] {
            let n = side(k, dt);
            let x = noise.floats(&[1, n, k], dt, 1.0, 50)?;
            let w = noise.floats(&[n, k], dt, 0.1, 7)?;
            let simd = simd.clone();
            let mut c = Case::operator(
                format!("{kind}/{n}x{k}x{n}"),
                json!({"kind_of": kind, "rows": n, "k": k, "n": n, "flops": 2 * n as u64 * k as u64 * n as u64}),
                vec![vec![x, w]],
                move |x| match dt {
                    Dtype::F32 => Ok(vec![simd.call(&x[0], &x[1])?]),
                    _ => dense(x),
                },
            )?;
            c.tag = "control";
            cases.push(c);
        }
    }
    Ok(cases)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{check, layers};
    use super::*;

    #[test]
    fn a_cached_product_keeps_the_projections_kernel() {
        assert_eq!(side(1280, Dtype::BF16), 3264);
        for (k, dt) in [(4096, Dtype::BF16), (5120, Dtype::BF16), (5120, Dtype::F32)] {
            let n = side(k, dt);
            assert!(n * 3 > k && n > 1024 && n * 2 < k, "{k}: {n}");
        }
    }

    #[test]
    fn decoded_weights_and_rates() -> Result<()> {
        let _g = leo_mlx::test::gpu_lock();
        let w = layers(&[2, 3])?;
        let cases = multiply(&w, &[32])?;
        assert_eq!(cases.len(), 2 * GROUPS.len());
        for c in cases.iter().filter(|c| c.tag == "control") {
            for v in c.meta["against_mxfp8"].as_array().unwrap() {
                assert!(v["rel_l2"].as_f64().unwrap() < 1e-2, "{} {v}", c.key);
            }
        }
        check(&cases)?;
        // The comparison sees one changed bit.
        let a = Array::from_slice(&[half::bf16::ONE; 4], &[4]);
        let mut v = [half::bf16::ONE; 4];
        v[2] = half::bf16::from_bits(half::bf16::ONE.to_bits() + 1);
        let b = Array::from_slice(&v, &[4]);
        let one = |x: &Array, y: &Array| distance(std::slice::from_ref(x), std::slice::from_ref(y));
        assert_eq!(one(&a, &b)?["differ"], 1);
        assert_eq!(one(&a, &a)?["equal"], true);
        check(&rates()?)
    }
}
