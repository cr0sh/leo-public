//! The kernels of `kernels/leo/verify_source/` against the MLX ops and census kernels they replace, byte for byte (the
//! sign of a zero and a NaN's bits included). The bf16 and 4-bit outputs hide a last-bit difference of the f32 steps
//! before them, so the helpers' f32 values are compared as well, through test kernels around the same header: the pool,
//! the GEMV sums, the norm's sum and inverse. Whole blocks on the reduced model's weights are compared in
//! `dspark::verify::index::source_tests`.

use leo_mlx::ops;
use leo_mlx::test::gpu_lock;

use super::*;
use crate::decode::index::{linear, norm};
use crate::decode::rope::{Rope, RopeParams};
use crate::dspark::verify::tests::{assert_bits, raw};
use crate::kernels::attn::tests::{Rng, bf16_array};
use crate::kernels::index::{IndexKernels, PackMode};

/// The model's norm epsilon: 1 + EPS is 1, so a row of ones has the inverse 1.
pub(in crate::kernels::dspark_verify) const EPS: f32 = 1e-20;
/// The model's widths: the hidden state, a compressor row, an index key, the rotated values of either.
pub(in crate::kernels::dspark_verify) const DIM: i32 = 5120;
pub(in crate::kernels::dspark_verify) const D: i32 = 512;
pub(in crate::kernels::dspark_verify) const N: i32 = 128;
const RD: i32 = 64;
pub(in crate::kernels::dspark_verify) const DIMS: SourceDims = SourceDims {
    dim: DIM,
    head: D,
    index: N,
    rope: RD,
};

/// What MLX compiles a pipeline for: the kernel, its template arguments, and each input's type and address space (one of
/// fewer than 8 values is bound as `constant`).
pub(in crate::kernels::dspark_verify) fn pipeline(kernel: &MetalKernel, spec: &Spec) -> String {
    let inputs: Vec<_> = spec
        .inputs
        .iter()
        .map(|(shape, dt)| (dt, shape.is_empty(), shape.iter().product::<i32>() < 8))
        .collect();
    format!("{} {:?} {inputs:?}", kernel.name(), spec.template)
}

/// The pipelines compiled at load are these ten.
#[test]
fn ten_pipelines_are_compiled_at_load() {
    let _g = gpu_lock();
    let k = SourceKernels::new(DIMS, EPS).unwrap();
    k.warm().unwrap();
    let ran = k.ran.borrow();
    let of = |name: &str| ran.iter().filter(|p| p.starts_with(name)).count();
    let counts = ["leo_source_row", "leo_source_key", "leo_source_proj"].map(of);
    assert_eq!((ran.len(), counts), (10, [3, 1, 6]), "{ran:#?}");
}

pub(in crate::kernels::dspark_verify) fn f32s(v: &[f32], shape: &[i32]) -> Array {
    Array::from_slice(v, shape)
}

pub(in crate::kernels::dspark_verify) fn cast(a: &Array, dt: Dtype) -> Array {
    ops::astype(a, dt).unwrap()
}

pub(in crate::kernels::dspark_verify) fn cat(rows: &[&Array], axis: i32) -> Array {
    ops::concatenate(rows, axis).unwrap()
}

/// Rows lo .. hi of a [1, n, w] array.
pub(in crate::kernels::dspark_verify) fn cut(a: &Array, lo: i32, hi: i32) -> Array {
    ops::slice(a, &[0, lo, 0], &[1, hi, a.shape()[2]], &[1; 3]).unwrap()
}

/// How many of the elements of two arrays of 4-byte values differ.
fn differing(a: &Array, b: &Array) -> usize {
    assert_eq!((a.shape(), a.dtype()), (b.shape(), b.dtype()));
    let (a, b) = (raw(a), raw(b));
    a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count()
}

/// Row `r` of a case: uniform values at a scale of the row's own, heavy tails, zeros, negative zeros, values with
/// subnormal squares, subnormal values, large ones, one nonzero value; with `special` also rows whose squares overflow,
/// and with an infinity or a NaN.
fn edge_row(rng: &mut Rng, r: usize, width: usize, special: bool) -> Vec<f32> {
    let u = rng.uniforms(width, 1.0);
    let scale = 10f32.powf(rng.uniforms(1, 3.0)[0]);
    let one = |v: f32| -> Vec<f32> {
        let mut row = u.clone();
        row[width / 3] = v;
        row
    };
    match r % if special { 12 } else { 9 } {
        0 | 1 => u.iter().map(|x| x * scale).collect(),
        2 => u.iter().map(|x| x.powi(15) * 300.0).collect(),
        3 => vec![0.0; width],
        4 => vec![-0.0; width],
        5 => u.iter().map(|x| x * 1e-21).collect(),
        6 => u.iter().map(|x| x * 1e-38).collect(),
        7 => u.iter().map(|x| x * 1e15).collect(),
        8 => (0..width)
            .map(|i| if i == width / 3 { -7.0 } else { -0.0 })
            .collect(),
        9 => u.iter().map(|x| x * 3e38).collect(),
        10 => one(f32::INFINITY),
        _ => one(f32::NAN),
    }
}

/// `rows` rows of `width` values, the first of kind `first`.
pub(in crate::kernels::dspark_verify) fn edge_rows(
    rng: &mut Rng,
    first: usize,
    rows: i32,
    width: i32,
    special: bool,
) -> Vec<f32> {
    (0..rows as usize)
        .flat_map(|r| edge_row(rng, first + r, width as usize, special))
        .collect()
}

pub(in crate::kernels::dspark_verify) fn bf16_rows(
    rng: &mut Rng,
    first: usize,
    shape: &[i32],
    special: bool,
) -> Array {
    let width = *shape.last().unwrap();
    let rows = shape.iter().product::<i32>() / width;
    bf16_array(&edge_rows(rng, first, rows, width, special), shape)
}

/// cos and sin f32 [E, RD / 2] of the compressed layers' RoPE at E positions, from 0 to past a million.
pub(in crate::kernels::dspark_verify) fn rope(first: usize, e: i32) -> (Array, Array) {
    let table = Rope::new(RopeParams {
        dim: RD as usize,
        base: 160_000.0,
        original_seq_len: 65_536,
        factor: 16.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
    });
    let at = [0, 274, 4700, 1_000_000, 1, 33_333];
    let positions: Vec<usize> = (0..e as usize)
        .map(|i| at[(first + i) % at.len()] + 2 * (i / at.len()))
        .collect();
    let (cos, sin) = table.table(&positions);
    (f32s(&cos, &[e, RD / 2]), f32s(&sin, &[e, RD / 2]))
}

/// A test kernel around the production header.
const fn around(
    name: &'static str,
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
    body: &'static str,
) -> KernelDef {
    KernelDef {
        name,
        inputs,
        outputs,
        source: ("", body),
        header: HEADER,
    }
}

// ---- the pool ----

/// `pool_pair` in f32 on [1, E, 2, D] values and gates; with FUSED its last sum takes row 1's product unrounded.
const POOL: KernelDef = around(
    "leo_test_source_pool",
    &["v", "g"],
    &["y"],
    "const uint e = thread_position_in_grid.y, d = thread_position_in_grid.x;
    const size_t i = size_t(e) * 2 * D + d;
    const float v0 = v[i], v1 = v[i + D], g0 = g[i], g1 = g[i + D];
    if (FUSED) {
        const float m = isnan(g0) || isnan(g1) ? NAN : (g1 > g0 ? g1 : g0);
        const float e0 = metal::precise::exp(g0 - m), e1 = metal::precise::exp(g1 - m);
        const float s = e1 + e0;
        const float p0 = v0 * (e0 / s);
        y[size_t(e) * D + d] = fma(v1, e1 / s, p0);
    } else {
        y[size_t(e) * D + d] = pool_pair(v0, v1, g0, g1);
    }",
);

struct Pool(MetalKernel);

impl Pool {
    fn new() -> Self {
        Self(POOL.build().unwrap())
    }

    /// The kernel's pool of v and g f32 [1, E, 2, D]: f32 [1, E, D].
    fn call(&self, v: &Array, g: &Array, fused: bool) -> Array {
        let s = v.shape();
        let mut template = int_template([("D", s[3])]);
        template.push(("FUSED", TArg::Bool(fused)));
        let spec = Spec {
            inputs: vec![(s.clone(), Dtype::F32); 2],
            template,
            grid: [s[3] as u32, s[1] as u32, 1],
            threadgroup: [256, 1, 1],
            outputs: vec![(vec![1, s[1], s[3]], Dtype::F32)],
        };
        spec.call(&self.0, &[v, g]).unwrap().remove(0)
    }
}

/// The pool as the compressor runs it on MLX: f32 [1, E, D].
fn mlx_pool(v: &Array, g: &Array) -> Array {
    let weights = ops::softmax(g, &[2], false).unwrap();
    ops::sum(&ops::multiply(v, &weights).unwrap(), &[2], false).unwrap()
}

/// Rows 0 and 1 of the groups, f32 [E · D] each, as [1, E, 2, D].
fn pairs(row0: &[f32], row1: &[f32]) -> Array {
    let e = row0.len() as i32 / D;
    let shape = [1, e, 1, D];
    cat(&[&f32s(row0, &shape), &f32s(row1, &shape)], 2)
}

/// Random gates and values at every scale, with values that cancel; and the same comparison fails on a pool whose last
/// sum is fused.
#[test]
fn pool_is_mlxs_on_random_rows() {
    let _g = gpu_lock();
    let k = Pool::new();
    let mut rng = Rng(0x5a17_0001);
    for (round, level) in [0.01, 1.0, 10.0, 60.0, 1.0, 1.0].into_iter().enumerate() {
        const E: usize = 256;
        let n = E * D as usize;
        let (g0, g1) = (rng.uniforms(n, level), rng.uniforms(n, level));
        let scale = [1.0, 1.0, 1e3, 1e-3, 1e-37, 1e38][round];
        let v0 = rng.uniforms(n, scale);
        // every other value nearly cancels the pooled sum
        let v1: Vec<f32> = rng
            .uniforms(n, scale)
            .into_iter()
            .enumerate()
            .map(|(i, v)| match i % 2 {
                0 => v,
                _ => -v0[i] * (g0[i] - g1[i]).exp(),
            })
            .collect();
        let (v, g) = (pairs(&v0, &v1), pairs(&g0, &g1));
        let want = mlx_pool(&v, &g);
        assert_bits(
            &format!("pool, round {round}"),
            &k.call(&v, &g, false),
            &want,
        );
        if scale == 1.0 {
            let fused = differing(&k.call(&v, &g, true), &want);
            assert!(
                fused > n / 100,
                "round {round}: a fused pool differs on {fused} values"
            );
        }
    }
}

/// The weights 2/3 and 1/3 on the values 1 and -1.5: 0x3e2aaaac with each product rounded, 0x3e2aaaab with the second
/// one fused into the sum.
#[test]
fn pool_rounds_both_products() {
    let _g = gpu_lock();
    let k = Pool::new();
    let row = |v: f32| vec![v; D as usize];
    let g = pairs(&row(0.0), &row(-std::f32::consts::LN_2));
    let first = |a: Array| a.to_vec::<f32>().unwrap()[0].to_bits();
    let weight = |v0, v1| first(k.call(&pairs(&row(v0), &row(v1)), &g, false));
    assert_eq!(weight(1.0, 0.0), (2.0f32 / 3.0).to_bits());
    assert_eq!(weight(0.0, 1.0), (1.0f32 / 3.0).to_bits());
    let v = pairs(&row(1.0), &row(-1.5));
    assert_eq!(first(mlx_pool(&v, &g)), 0x3e2a_aaac);
    assert_eq!(first(k.call(&v, &g, false)), 0x3e2a_aaac);
    assert_eq!(first(k.call(&v, &g, true)), 0x3e2a_aaab);
}

/// Every pair of special gates with every pair of special values: zeros of both signs, equal and adjacent gates, gates
/// far apart, subnormal, huge and infinite ones, NaN.
#[test]
fn pool_is_mlxs_on_special_values() {
    let _g = gpu_lock();
    let k = Pool::new();
    let gates = [
        0.0,
        -0.0,
        1.0,
        f32::from_bits(1.0f32.to_bits() + 1),
        -87.0,
        -88.5,
        -103.9,
        1e4,
        -1e4,
        1e-40,
        -1e-40,
        3e38,
        -3e38,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let values = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        -1.5,
        1e-40,
        -1e-40,
        f32::MIN_POSITIVE,
        -1.5 * f32::MIN_POSITIVE,
        3e38,
        -3.4e38,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let mut rows = [const { Vec::new() }; 4];
    for g0 in gates {
        for g1 in gates {
            for v0 in values {
                for v1 in values {
                    for (row, x) in rows.iter_mut().zip([v0, v1, g0, g1]) {
                        row.push(x);
                    }
                }
            }
        }
    }
    let whole = rows[0].len().next_multiple_of(D as usize);
    rows.iter_mut().for_each(|r| r.resize(whole, 0.5));
    let (v, g) = (pairs(&rows[0], &rows[1]), pairs(&rows[2], &rows[3]));
    let (got, want) = (k.call(&v, &g, false), mlx_pool(&v, &g));
    let (a, b) = (got.to_vec::<f32>().unwrap(), want.to_vec::<f32>().unwrap());
    let bad: Vec<String> = (0..whole)
        .filter(|&i| a[i].to_bits() != b[i].to_bits())
        .map(|i| {
            let [v0, v1, g0, g1] = [0, 1, 2, 3].map(|r| rows[r][i]);
            let bits = (a[i].to_bits(), b[i].to_bits());
            format!("v {v0:e} {v1:e} g {g0:e} {g1:e}: {bits:x?}")
        })
        .collect();
    assert!(
        bad.is_empty(),
        "{} of {whole} pools differ:\n{}",
        bad.len(),
        bad[..bad.len().min(20)].join("\n")
    );
}

/// 2^24 gate differences over [-110, 0], past the end of exp's subnormal results, with either row's gate the larger:
/// each weight itself (the values 1 and 0), and a value on either.
#[test]
fn pool_is_mlxs_on_every_exp() {
    const COUNT: i32 = 1 << 24;
    let _g = gpu_lock();
    let k = Pool::new();
    let shape = [1, COUNT / D, 1, D];
    let step = f32s(&[-110.0 / COUNT as f32], &[]);
    let index = ops::arange(0.0, f64::from(COUNT), 1.0, Dtype::F32).unwrap();
    let low = ops::reshape(&ops::multiply(&index, &step).unwrap(), &shape).unwrap();
    let row = |v: f64| ops::full(&shape, v, Dtype::F32).unwrap();
    for low_first in [true, false] {
        let zero = row(0.0);
        let g = match low_first {
            true => cat(&[&low, &zero], 2),
            false => cat(&[&zero, &low], 2),
        };
        for (v0, v1) in [(1.0, 0.0), (0.0, 1.0), (0.7, -1.3)] {
            let v = cat(&[&row(v0), &row(v1)], 2);
            assert_bits(
                &format!("low gate first {low_first}, values {v0} {v1}"),
                &k.call(&v, &g, false),
                &mlx_pool(&v, &g),
            );
        }
    }
}

// ---- the GEMVs ----

/// `mlx_gemv_row` of one row x [K] on the weights w [N, K], in f32.
const GEMV: KernelDef = around(
    "leo_test_source_gemv",
    &["x", "w"],
    &["y"],
    "const uint o = threadgroup_position_in_grid.x;
    float acc[1];
    mlx_gemv_row<K, 1>(w + size_t(o) * K, x, 0, thread_index_in_simdgroup, acc);
    if (thread_index_in_simdgroup == 0) y[o] = acc[0];",
);

/// `linear` of each row of x [R, K] alone on w [N, K]: [1, R, N].
pub(in crate::kernels::dspark_verify) fn each_linear(x: &Array, w: &Array) -> Array {
    let (r, k) = (x.shape()[0], x.shape()[1]);
    let x = ops::reshape(x, &[1, r, k]).unwrap();
    let rows: Vec<Array> = (0..r)
        .map(|j| linear(&cut(&x, j, j + 1), w).unwrap())
        .collect();
    cat(&rows.iter().collect::<Vec<_>>(), 1)
}

/// The index key's product in f32 on its bf16 weights is MLX's GEMV on the f32 copies, and rounded that on the bf16
/// ones, as the compressor's norm reads it.
#[test]
fn key_sums_are_mlxs() {
    let _g = gpu_lock();
    let kernel = GEMV.build().unwrap();
    let mut rng = Rng(0x5a17_0002);
    for round in 0..48 {
        let x = bf16_rows(&mut rng, round, &[1, D], true);
        // every fourth round weights of every kind, else random ones
        let w = match round % 4 {
            3 => bf16_rows(&mut rng, round / 4, &[N, D], true),
            _ => bf16_array(&rng.uniforms((N * D) as usize, 0.1), &[N, D]),
        };
        let spec = Spec {
            inputs: vec![(vec![1, D], Dtype::BF16), (vec![N, D], Dtype::BF16)],
            template: int_template([("K", D)]),
            grid: [32 * N as u32, 1, 1],
            threadgroup: [32, 1, 1],
            outputs: vec![(vec![1, 1, N], Dtype::F32)],
        };
        let got = spec.call(&kernel, &[&x, &w]).unwrap().remove(0);
        let f = each_linear(&cast(&x, Dtype::F32), &cast(&w, Dtype::F32));
        assert_bits(&format!("key sums, round {round}"), &got, &f);
        assert_bits(
            &format!("key values, round {round}"),
            &cast(&got, Dtype::BF16),
            &each_linear(&x, &w),
        );
    }
}

/// `project` of the R rows x, at every count of rows per read, against one MLX GEMV per row: f32 on the f32 copies of both
/// weights, bf16 on one.
fn projections(rng: &mut Rng, counts: &[i32], special: bool) {
    let k = SourceKernels::new(DIMS, EPS).unwrap();
    let random = |rng: &mut Rng| bf16_array(&rng.uniforms((D * DIM) as usize, 0.05), &[D, DIM]);
    let wkv = random(rng);
    let wgate = match special {
        true => bf16_rows(rng, 0, &[D, DIM], true),
        false => random(rng),
    };
    let (wkv32, wgate32) = (cast(&wkv, Dtype::F32), cast(&wgate, Dtype::F32));
    for (i, &r) in counts.iter().enumerate() {
        let x = bf16_rows(rng, i * 5, &[r, DIM], special);
        let x32 = cast(&x, Dtype::F32);
        let (want_kv, want_gate) = (each_linear(&x32, &wkv32), each_linear(&x32, &wgate32));
        let want = [&wkv, &wgate].map(|w| each_linear(&x, w));
        for per in PER_READ {
            let what = format!("{r} rows, {per} per read");
            let (kv, gate) = k.project_by(per, &x, &wkv, Some(&wgate)).unwrap();
            assert_bits(&format!("kv, {what}"), &kv, &want_kv);
            assert_bits(&format!("gate, {what}"), &gate.unwrap(), &want_gate);
            for (w, want) in [&wkv, &wgate].into_iter().zip(&want) {
                let (one, none) = k.project_by(per, &x, w, None).unwrap();
                assert!(none.is_none());
                assert_bits(&format!("bf16, {what}"), &one, want);
            }
        }
    }
}

#[test]
fn projections_are_mlxs() {
    let _g = gpu_lock();
    projections(&mut Rng(0x5a17_0003), &[1, 2, 3, 4, 5, 6, 7, 8], false);
}

#[test]
fn projections_of_longer_blocks_are_mlxs() {
    let _g = gpu_lock();
    projections(&mut Rng(0x5a17_0005), &[9, 17, 24, 32], false);
}

#[test]
fn projections_with_infinities_and_nans_are_mlxs() {
    let _g = gpu_lock();
    projections(&mut Rng(0x5a17_0004), &[1, 2, 5, 9, 17], true);
}

/// The rows per read of a block of each length: the least count that holds it, or the most.
#[test]
fn rows_per_read() {
    let of: Vec<i32> = (1..=9).chain([32]).map(per_read).collect();
    assert_eq!(of, [2, 2, 4, 4, 8, 8, 8, 8, 8, 8]);
}

// ---- norm, RoPE and pack ----

/// The norm's f32 arithmetic: MLX's sum of squares and the inverse of rows x [E, W], and the bf16 values.
const NORM: KernelDef = around(
    "leo_test_source_norm",
    &["x", "w", "eps"],
    &["y", "z"],
    "const uint lane = thread_index_in_simdgroup, e = threadgroup_position_in_grid.y;
    const device bfloat16_t* xr = x + size_t(e) * W;
    const float sum = mlx_sum_of_squares<W, 32>(xr, lane, 0, lane, (threadgroup float*)nullptr);
    const float inverse = mlx_inverse_rms(sum, 1.0f / float(W), eps[0]);
    if (lane == 0) { y[2 * e] = sum; y[2 * e + 1] = inverse; }
    for (uint i = lane; i < uint(W); i += 32)
        z[size_t(e) * W + i] = bfloat16_t(norm_value(float(xr[i]), inverse, float(w[i])));",
);

/// The key's and the latent's sums and inverses in f32, one row per call and many.
#[test]
fn norm_arithmetic_is_mlxs() {
    let _g = gpu_lock();
    let kernel = NORM.build().unwrap();
    let eps = f32s(&[EPS], &[1]);
    let mut rng = Rng(0x5a17_0006);
    for width in [N, D] {
        const E: i32 = 60;
        let x = bf16_rows(&mut rng, 0, &[1, E, width], true);
        let w = bf16_array(&rng.uniforms(width as usize, 2.0), &[width]);
        let spec = Spec {
            inputs: vec![
                (vec![1, E, width], Dtype::BF16),
                (vec![width], Dtype::BF16),
                (vec![1], Dtype::F32),
            ],
            template: int_template([("W", width)]),
            grid: [32, E as u32, 1],
            threadgroup: [32, 1, 1],
            outputs: vec![
                (vec![1, E, 2], Dtype::F32),
                (vec![1, E, width], Dtype::BF16),
            ],
        };
        let got = spec.call(&kernel, &[&x, &w, &eps]).unwrap();
        for per in [1, 3, E] {
            let (mut sums, mut values) = (Vec::new(), Vec::new());
            for r in (0..E).step_by(per as usize) {
                let row = cut(&x, r, r + per);
                let f = cast(&row, Dtype::F32);
                let squares = ops::multiply(&f, &f).unwrap();
                let mean = ops::mean(&squares, &[-1], true).unwrap();
                let inverse = ops::rsqrt(&ops::add(&mean, &f32s(&[EPS], &[])).unwrap()).unwrap();
                sums.push(cat(
                    &[&ops::sum(&squares, &[-1], true).unwrap(), &inverse],
                    2,
                ));
                values.push(norm(&row, &w, EPS).unwrap());
            }
            let what = format!("width {width}, {per} rows");
            let all = |v: &[Array]| cat(&v.iter().collect::<Vec<_>>(), 1);
            assert_bits(&format!("sum and inverse, {what}"), &got[0], &all(&sums));
            assert_bits(&format!("norm, {what}"), &got[1], &all(&values));
        }
    }
}

/// `rope_pair` on the pairs of x [E, W] at cosv / sinv [E, W / 2], or without HELPER each product rounded on its own.
const ROPE: KernelDef = around(
    "leo_test_source_rope",
    &["x", "cosv", "sinv"],
    &["y"],
    "#pragma clang fp contract(off)
    const uint e = thread_position_in_grid.y, p = thread_position_in_grid.x;
    const size_t i = (size_t(e) * W) + 2 * p, a = size_t(e) * (W / 2) + p;
    float v[2] = {float(x[i]), float(x[i + 1])};
    if (HELPER) rope_pair(v, cosv[a], sinv[a]);
    else {
        const float ac = v[0] * cosv[a], bs = v[1] * sinv[a], as = v[0] * sinv[a], bc = v[1] * cosv[a];
        v[0] = float(bfloat16_t(ac - bs));
        v[1] = float(bfloat16_t(as + bc));
    }
    y[i] = bfloat16_t(v[0]);
    y[i + 1] = bfloat16_t(v[1]);",
);

/// The rotation on 2^22 values is the census kernel's; with each product rounded on its own it is not.
#[test]
fn rotation_is_the_census_one() {
    const E: i32 = 1 << 13;
    let _g = gpu_lock();
    let (census, kernel) = (IndexKernels::new().unwrap(), ROPE.build().unwrap());
    let mut rng = Rng(0x5a17_0007);
    let x = bf16_array(&rng.uniforms((E * D) as usize, 1.0), &[1, E, D]);
    let angles = rng.uniforms((E * D / 2) as usize, 3.2);
    let table = |f: fn(f32) -> f32| {
        let v: Vec<f32> = angles.iter().map(|&a| f(a)).collect();
        f32s(&v, &[E, D / 2])
    };
    let (cos, sin) = (table(f32::cos), table(f32::sin));
    let run = |helper: bool| {
        let mut template = int_template([("W", D)]);
        template.push(("HELPER", TArg::Bool(helper)));
        let rope = (vec![E, D / 2], Dtype::F32);
        let spec = Spec {
            inputs: vec![(vec![1, E, D], Dtype::BF16), rope.clone(), rope],
            template,
            grid: [D as u32 / 2, E as u32, 1],
            threadgroup: [256, 1, 1],
            outputs: vec![(vec![1, E, D], Dtype::BF16)],
        };
        spec.call(&kernel, &[&x, &cos, &sin]).unwrap().remove(0)
    };
    let want = census.rope.call(&x, &cos, &sin).unwrap();
    assert_bits("rotation", &run(true), &want);
    assert!(
        raw(&run(false)) != raw(&want),
        "2^22 rotations do not tell the products' rounding"
    );
}

/// The latents and packed rows as the compressor makes them on MLX and the census kernels.
pub(in crate::kernels::dspark_verify) fn mlx_row(
    census: &IndexKernels,
    pending: Option<(&Array, &Array)>,
    kv: &Array,
    gate: Option<&Array>,
    w: &Array,
    (cos, sin): (&Array, &Array),
) -> (Array, Array) {
    let x = match gate {
        None => kv.clone(),
        Some(gate) => {
            let all = |old: Option<&Array>, new: &Array| {
                let a = old.map_or(new.clone(), |old| cat(&[old, new], 1));
                ops::reshape(&a, &[1, -1, 2, D]).unwrap()
            };
            let (v, g) = (
                all(pending.map(|p| p.0), kv),
                all(pending.map(|p| p.1), gate),
            );
            cast(&mlx_pool(&v, &g), Dtype::BF16)
        }
    };
    let latent = norm(&x, w, EPS).unwrap();
    let turned = census.rope.call(&latent, cos, sin).unwrap();
    let packed = census.pack.call(&turned, PackMode::Kv).unwrap();
    (latent, packed)
}

/// The packed index keys as the indexer makes them on MLX and the census kernels.
pub(in crate::kernels::dspark_verify) fn mlx_key(
    census: &IndexKernels,
    latent: &Array,
    wk: &Array,
    w: &Array,
    (cos, sin): (&Array, &Array),
) -> Array {
    let rows = ops::reshape(latent, &[-1, latent.shape()[2]]).unwrap();
    let key = norm(&each_linear(&rows, wk), w, EPS).unwrap();
    let turned = census.rope.call(&key, cos, sin).unwrap();
    census.pack.call(&turned, PackMode::IndexKey).unwrap()
}

/// `row` with and without a pending row, on 1 to 16 groups, and without the pool: the latent and the packed bytes.
fn rows_match(k: &SourceKernels, special: bool) {
    let census = IndexKernels::new().unwrap();
    let mut rng = Rng(0x5a17_0008);
    for round in 0..24usize {
        let w = bf16_array(&rng.uniforms(D as usize, 2.0), &[D]);
        for (e, rem) in [(1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1), (16, 1)] {
            let what = format!("round {round}, {e} groups, {rem} pending");
            let n = 2 * e;
            let kv = edge_rows(&mut rng, round, n, D, special);
            // gates of a softmax: a few units apart, and in every third round of every kind
            let gate = match round % 3 {
                2 => edge_rows(&mut rng, round / 3 + 1, n, D, special),
                _ => rng.uniforms((n * D) as usize, 4.0),
            };
            let (kv, gate) = (f32s(&kv, &[1, n, D]), f32s(&gate, &[1, n, D]));
            let old = (cut(&kv, 0, rem), cut(&gate, 0, rem));
            let pending = (rem > 0).then_some((&old.0, &old.1));
            let (new_kv, new_gate) = (cut(&kv, rem, n), cut(&gate, rem, n));
            let (cos, sin) = rope(round, e);
            let r = (&cos, &sin);
            let got = k.row(pending, &new_kv, Some(&new_gate), &w, r).unwrap();
            let want = mlx_row(&census, pending, &new_kv, Some(&new_gate), &w, r);
            assert_bits(&format!("latent, {what}"), &got.0, &want.0);
            assert_bits(&format!("packed, {what}"), &got.1, &want.1);
        }
        for e in [1, 2, 3, 6, 17] {
            let what = format!("round {round}, {e} rows without a pool");
            let kv = bf16_rows(&mut rng, round, &[1, e, D], special);
            let (cos, sin) = rope(round, e);
            let got = k.row(None, &kv, None, &w, (&cos, &sin)).unwrap();
            let want = mlx_row(&census, None, &kv, None, &w, (&cos, &sin));
            assert_bits(&format!("latent, {what}"), &got.0, &want.0);
            assert_bits(&format!("packed, {what}"), &got.1, &want.1);
        }
    }
}

#[test]
fn rows_are_mlxs() {
    let _g = gpu_lock();
    rows_match(&SourceKernels::new(DIMS, EPS).unwrap(), false);
}

#[test]
fn rows_with_infinities_and_nans_are_mlxs() {
    let _g = gpu_lock();
    rows_match(&SourceKernels::new(DIMS, EPS).unwrap(), true);
}

/// `key` on 1 to 17 latents.
fn keys_match(k: &SourceKernels, special: bool) {
    let census = IndexKernels::new().unwrap();
    let mut rng = Rng(0x5a17_0009);
    for round in 0..24 {
        let wk = match round % 4 {
            3 => bf16_rows(&mut rng, round / 4, &[N, D], special),
            _ => bf16_array(&rng.uniforms((N * D) as usize, 0.1), &[N, D]),
        };
        let w = bf16_array(&rng.uniforms(N as usize, 2.0), &[N]);
        for e in [1, 2, 3, 6, 17] {
            let latent = bf16_rows(&mut rng, round, &[1, e, D], special);
            let (cos, sin) = rope(round, e);
            let got = k.key(&latent, &wk, &w, (&cos, &sin)).unwrap();
            let want = mlx_key(&census, &latent, &wk, &w, (&cos, &sin));
            assert_bits(&format!("keys, round {round}, {e} rows"), &got, &want);
        }
    }
}

#[test]
fn keys_are_mlxs() {
    let _g = gpu_lock();
    keys_match(&SourceKernels::new(DIMS, EPS).unwrap(), false);
}

#[test]
fn keys_with_infinities_and_nans_are_mlxs() {
    let _g = gpu_lock();
    keys_match(&SourceKernels::new(DIMS, EPS).unwrap(), true);
}

/// `n` values for the pack, in groups of `group`: on and next to every threshold of the 4-bit codes, largest values on
/// and next to the bounds of the e4m3 and power-of-two scales, below their floors and past their ends, zeros of both
/// signs; with `special` groups with some infinities or NaNs, or only NaNs.
fn pack_values(rng: &mut Rng, first: usize, n: usize, group: usize, special: bool) -> Vec<f32> {
    let next = |x: f32, by: i32| {
        let b = half::bf16::from_f32(x).to_bits();
        half::bf16::from_bits(b.wrapping_add_signed(by as i16)).to_f32()
    };
    const CODES: [f32; 8] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0];
    let mut out = Vec::with_capacity(n);
    for g in 0..n / group {
        let kind = if special {
            9 + (first + g) % 3
        } else {
            (first + g) % 9
        };
        // the largest value over 6: a grid point or a tie of the e4m3 scales, or a power of two
        let e = rng.below(17) as i32 - 9;
        let scale = match kind {
            0..3 => 2f32.powi(e) * (1.0 + rng.below(16) as f32 / 16.0),
            3 | 4 => 2f32.powi(rng.below(230) as i32 - 120),
            5 => 2f32.powi(-9 - rng.below(4) as i32),
            6 => 2f32.powi(-124 - rng.below(4) as i32),
            7 => 448.0 * 2f32.powi(rng.below(3) as i32),
            _ => 1.0,
        };
        let top = next(6.0 * scale, rng.below(3) as i32 - 1);
        for i in 0..group {
            let sign = if rng.below(2) == 0 { 1.0 } else { -1.0 };
            let code = CODES[rng.below(8) as usize] * scale;
            let v = match i {
                0 => top,
                _ if kind == 8 => 0.0,
                _ => next(code, rng.below(3) as i32 - 1).min(top),
            };
            out.push(match (kind, i % 5) {
                (8, _) => sign * 0.0,
                (9, 1) => sign * f32::INFINITY,
                (10, 2 | 3) => f32::NAN,
                (11, _) => f32::NAN,
                _ => sign * v,
            });
        }
    }
    out
}

/// The packs at the ends of their arithmetic ([`pack_values`]), on both kernels: rows of ones have the inverse 1, so the
/// norm's weight is the row that RoPE and the pack see. At position 0 RoPE keeps it; the second row is turned.
fn packs_match(k: &SourceKernels, special: bool) {
    let census = IndexKernels::new().unwrap();
    let mut rng = Rng(0x5a17_000a);
    let ones = |n: i32| -> Vec<f32> { (0..n).map(|i| 1.0 - 2.0 * (i % 3 / 2) as f32).collect() };
    let kv = bf16_array(&ones(2 * D), &[1, 2, D]);
    // index keys of ones: each weight row picks one value of the latent
    let mut pick = vec![0.0; (N * D) as usize];
    for o in 0..N as usize {
        pick[o * D as usize + o] = 1.0;
    }
    let wk = bf16_array(&pick, &[N, D]);
    let (cos, sin) = rope(0, 2);
    let r = (&cos, &sin);
    for round in 0..48 {
        let target = pack_values(&mut rng, round * 5, D as usize, 16, special);
        let w = bf16_array(&target, &[D]);
        let got = k.row(None, &kv, None, &w, r).unwrap();
        let want = mlx_row(&census, None, &kv, None, &w, r);
        assert_bits(&format!("latent, round {round}"), &got.0, &want.0);
        assert_bits(&format!("packed, round {round}"), &got.1, &want.1);
        // the row at position 0 is the target itself, up to the ones' signs
        let latent = got.0.to_vec::<half::bf16>().unwrap();
        for (i, (x, t)) in latent.iter().zip(&target).enumerate() {
            let same =
                x.to_f32().abs().to_bits() == half::bf16::from_f32(t.abs()).to_f32().to_bits();
            let subnormal = t.abs() < f32::MIN_POSITIVE;
            assert!(same || subnormal || t.is_nan(), "value {i}: {x} for {t:e}");
        }
        let w = bf16_array(
            &pack_values(&mut rng, round * 5, N as usize, 32, special),
            &[N],
        );
        assert_bits(
            &format!("keys, round {round}"),
            &k.key(&kv, &wk, &w, r).unwrap(),
            &mlx_key(&census, &kv, &wk, &w, r),
        );
    }
}

#[test]
fn packs_are_the_census_ones_at_their_edges() {
    let _g = gpu_lock();
    packs_match(&SourceKernels::new(DIMS, EPS).unwrap(), false);
}

#[test]
fn packs_with_infinities_and_nans_are_the_census_ones() {
    let _g = gpu_lock();
    packs_match(&SourceKernels::new(DIMS, EPS).unwrap(), true);
}
