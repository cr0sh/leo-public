//! The rest of the ops; re-exported from `ops`. Every op is lazy and returns Result: MLX throws on bad
//! shapes and dtypes.

use anyhow::Result;
use cxx::UniquePtr;
use leo_mlx_sys::ops_ext as ffi;
use leo_mlx_sys::shim::{self, ArrayList, MlxArray};

use crate::{Array, Dtype};

fn wrap(r: std::result::Result<UniquePtr<MlxArray>, cxx::Exception>) -> Result<Array> {
    Ok(Array::from_ffi(r?))
}

fn unlist(r: std::result::Result<UniquePtr<ArrayList>, cxx::Exception>) -> Result<Vec<Array>> {
    let l = r?;
    (0..shim::list_len(&l))
        .map(|i| Ok(Array::from_ffi(shim::list_get(&l, i)?)))
        .collect()
}

fn opt(a: Option<&Array>) -> *const MlxArray {
    a.map_or(std::ptr::null(), |a| a.as_ffi() as *const MlxArray)
}

macro_rules! unary {
    ($($(#[$m:meta])* $name:ident),* $(,)?) => {$(
        $(#[$m])*
        pub fn $name(a: &Array) -> Result<Array> {
            wrap(ffi::$name(a.as_ffi()))
        }
    )*};
}

macro_rules! binary {
    ($($(#[$m:meta])* $name:ident),* $(,)?) => {$(
        $(#[$m])*
        pub fn $name(a: &Array, b: &Array) -> Result<Array> {
            wrap(ffi::$name(a.as_ffi(), b.as_ffi()))
        }
    )*};
}

macro_rules! reduce {
    ($($(#[$m:meta])* $name:ident),* $(,)?) => {$(
        $(#[$m])*
        ///
        /// Reduces over `axes` (negative counts from the end); an empty `axes` reduces nothing.
        pub fn $name(a: &Array, axes: &[i32], keepdims: bool) -> Result<Array> {
            wrap(ffi::$name(a.as_ffi(), axes, keepdims))
        }
    )*};
}

unary!(
    negative,
    exp,
    log1p,
    sqrt,
    /// `1 / sqrt(a)`.
    rsqrt,
    abs,
    sigmoid,
    /// -1, 0 or 1 by the sign of each element.
    sign,
    /// The Gauss error function (exact GELU is `0.5 x (1 + erf(x / sqrt 2))`).
    erf,
);

binary!(
    subtract,
    divide,
    /// Floor division (Python's `//`; integer division for integer inputs).
    floor_divide,
    maximum,
    minimum,
    /// `log(exp(a) + exp(b))`; `logaddexp(x, 0)` is softplus.
    logaddexp,
    equal,
    not_equal,
    less,
    less_equal,
    greater,
    greater_equal,
    logical_and,
    logical_or,
    /// Matrix product with NumPy broadcasting of the batch dimensions.
    matmul,
    /// Integer and bool `&`.
    bitwise_and,
    /// Integer and bool `|`.
    bitwise_or,
    /// `a << b` (integers).
    left_shift,
    /// `a >> b` (integers; arithmetic for signed types).
    right_shift,
);

reduce!(
    /// Sum.
    sum,
    /// Mean.
    mean,
    /// Maximum.
    max,
    /// Minimum.
    min,
    /// Logical and.
    all,
    /// Logical or.
    any,
);

/// `x` where `cond`, else `y` (broadcast).
pub fn where_(cond: &Array, x: &Array, y: &Array) -> Result<Array> {
    wrap(ffi::where_(cond.as_ffi(), x.as_ffi(), y.as_ffi()))
}

/// Limits `a` to `[lo, hi]`; an absent bound is not applied (at least one is required).
pub fn clip(a: &Array, lo: Option<&Array>, hi: Option<&Array>) -> Result<Array> {
    // SAFETY: the pointers come from live references for the duration of the call.
    wrap(unsafe { ffi::clip(a.as_ffi(), opt(lo), opt(hi)) })
}

/// `c + a @ b` (c broadcast to the product), computed as one op: the product accumulates in f32 and the sum is
/// rounded once to the output dtype, as a Linear layer with bias (matmul then add would round twice in bf16).
pub fn addmm(c: &Array, a: &Array, b: &Array) -> Result<Array> {
    wrap(ffi::addmm(c.as_ffi(), a.as_ffi(), b.as_ffi()))
}

/// A quantized matrix as `quantize` makes it (MLX's layout): packed `w`, per-group `scales`, and `biases`
/// for the affine mode (none for the fp modes, e.g. "mxfp4").
#[derive(Clone, Copy, Debug)]
pub struct Quantized<'a> {
    pub w: &'a Array,
    pub scales: &'a Array,
    pub biases: Option<&'a Array>,
    pub group_size: i32,
    pub bits: i32,
    /// "affine", "mxfp4", "mxfp8" or "nvfp4" (MLX 0.33.0's modes).
    pub mode: &'a str,
}

/// `x @ dequantize(q).T` when `transpose`, else `x @ dequantize(q)`, without materializing the weight.
pub fn quantized_matmul(x: &Array, q: &Quantized, transpose: bool) -> Result<Array> {
    // SAFETY: the pointers come from live references for the duration of the call.
    wrap(unsafe {
        ffi::quantized_matmul(
            x.as_ffi(),
            q.w.as_ffi(),
            q.scales.as_ffi(),
            opt(q.biases),
            transpose,
            q.group_size,
            q.bits,
            q.mode,
        )
    })
}

/// Quantizes `w` along its last axis: `(w, scales, biases)`, biases only in the affine mode.
pub fn quantize(
    w: &Array,
    group_size: i32,
    bits: i32,
    mode: &str,
) -> Result<(Array, Array, Option<Array>)> {
    let mut v = unlist(ffi::quantize(w.as_ffi(), group_size, bits, mode))?.into_iter();
    match (v.next(), v.next(), v.next(), v.next()) {
        (Some(w), Some(s), b, None) => Ok((w, s, b)),
        _ => anyhow::bail!("quantize returned an unexpected number of arrays"),
    }
}

/// The dense matrix of `q` (in the scales' dtype).
pub fn dequantize(q: &Quantized) -> Result<Array> {
    // SAFETY: the pointers come from live references for the duration of the call.
    wrap(unsafe {
        ffi::dequantize(
            q.w.as_ffi(),
            q.scales.as_ffi(),
            opt(q.biases),
            q.group_size,
            q.bits,
            q.mode,
        )
    })
}

/// `quantized_matmul` with matrix-level gathers: batch matrix `lhs_indices[i]` of `x` times matrix
/// `rhs_indices[i]` of `q` (the MoE expert matmul). `sorted_indices` promises `rhs_indices` is sorted.
pub fn gather_qmm(
    x: &Array,
    q: &Quantized,
    lhs_indices: Option<&Array>,
    rhs_indices: Option<&Array>,
    transpose: bool,
    sorted_indices: bool,
) -> Result<Array> {
    // SAFETY: the pointers come from live references for the duration of the call.
    wrap(unsafe {
        ffi::gather_qmm(
            x.as_ffi(),
            q.w.as_ffi(),
            q.scales.as_ffi(),
            opt(q.biases),
            opt(lhs_indices),
            opt(rhs_indices),
            transpose,
            q.group_size,
            q.bits,
            q.mode,
            sorted_indices,
        )
    })
}

/// Softmax over `axes`; `precise` accumulates half-precision inputs in f32.
pub fn softmax(a: &Array, axes: &[i32], precise: bool) -> Result<Array> {
    wrap(ffi::softmax(a.as_ffi(), axes, precise))
}

pub fn cumsum(a: &Array, axis: i32, reverse: bool, inclusive: bool) -> Result<Array> {
    wrap(ffi::cumsum(a.as_ffi(), axis, reverse, inclusive))
}

pub fn cumprod(a: &Array, axis: i32, reverse: bool, inclusive: bool) -> Result<Array> {
    wrap(ffi::cumprod(a.as_ffi(), axis, reverse, inclusive))
}

/// `mlx::core::einsum` (MLX picks the contraction path and its matmuls).
pub fn einsum(subscripts: &str, operands: &[&Array]) -> Result<Array> {
    wrap(ffi::einsum(subscripts, &crate::list(operands)))
}

/// `mlx::core::fast::scaled_dot_product_attention` without a mask (q [B, Hq, L, D], k / v [B, Hkv, S, D]),
/// with the optional attention sinks [Hq].
pub fn scaled_dot_product_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    sinks: Option<&Array>,
) -> Result<Array> {
    // SAFETY: the pointers come from live references for the duration of the call.
    wrap(unsafe {
        ffi::scaled_dot_product_attention(q.as_ffi(), k.as_ffi(), v.as_ffi(), scale, opt(sinks))
    })
}

pub fn sort(a: &Array, axis: i32) -> Result<Array> {
    wrap(ffi::sort(a.as_ffi(), axis))
}

/// The indices (u32) that sort `a` along `axis`.
pub fn argsort(a: &Array, axis: i32) -> Result<Array> {
    wrap(ffi::argsort(a.as_ffi(), axis))
}

pub fn take_along_axis(a: &Array, indices: &Array, axis: i32) -> Result<Array> {
    wrap(ffi::take_along_axis(a.as_ffi(), indices.as_ffi(), axis))
}

/// A copy of `a` with `values` added at `indices` along `axis` (repeated indices accumulate).
pub fn scatter_add_axis(a: &Array, indices: &Array, values: &Array, axis: i32) -> Result<Array> {
    wrap(ffi::scatter_add_axis(
        a.as_ffi(),
        indices.as_ffi(),
        values.as_ffi(),
        axis,
    ))
}

/// Permutes the axes: output axis `i` is input axis `axes[i]` (a view).
pub fn transpose(a: &Array, axes: &[i32]) -> Result<Array> {
    wrap(ffi::transpose(a.as_ffi(), axes))
}

pub fn expand_dims(a: &Array, axes: &[i32]) -> Result<Array> {
    wrap(ffi::expand_dims(a.as_ffi(), axes))
}

/// Removes the size-1 `axes`.
pub fn squeeze(a: &Array, axes: &[i32]) -> Result<Array> {
    wrap(ffi::squeeze(a.as_ffi(), axes))
}

pub fn broadcast_to(a: &Array, shape: &[i32]) -> Result<Array> {
    wrap(ffi::broadcast_to(a.as_ffi(), shape))
}

/// Merges axes `start_axis..=end_axis` into one.
pub fn flatten(a: &Array, start_axis: i32, end_axis: i32) -> Result<Array> {
    wrap(ffi::flatten(a.as_ffi(), start_axis, end_axis))
}

/// Pads `axes` with `low[i]` elements before and `high[i]` after, filled with the scalar `value`.
pub fn pad(a: &Array, axes: &[i32], low: &[i32], high: &[i32], value: &Array) -> Result<Array> {
    wrap(ffi::pad(a.as_ffi(), axes, low, high, value.as_ffi()))
}

/// Reinterprets the bytes as `dt` (the last axis scales by the size ratio), without converting.
pub fn view(a: &Array, dt: Dtype) -> Result<Array> {
    wrap(ffi::view(a.as_ffi(), dt.to_ffi()))
}

/// Converts E4M3 fp8 values, held as U8 bytes (Leo's `Dtype` has no fp8), to the float `dt`.
pub fn from_fp8(a: &Array, dt: Dtype) -> Result<Array> {
    wrap(ffi::from_fp8(a.as_ffi(), dt.to_ffi()))
}

/// A row-contiguous copy (or `a` itself when it already is).
pub fn contiguous(a: &Array) -> Result<Array> {
    wrap(ffi::contiguous(a.as_ffi()))
}

pub fn stack(arrays: &[&Array], axis: i32) -> Result<Array> {
    wrap(ffi::stack(&crate::list(arrays), axis))
}

/// Splits `a` into `num_splits` equal parts along `axis`.
pub fn split(a: &Array, num_splits: i32, axis: i32) -> Result<Vec<Array>> {
    unlist(ffi::split(a.as_ffi(), num_splits, axis))
}

/// Splits `a` before each of `indices` along `axis` (`indices.len() + 1` parts).
pub fn split_at(a: &Array, indices: &[i32], axis: i32) -> Result<Vec<Array>> {
    unlist(ffi::split_at(a.as_ffi(), indices, axis))
}

/// `[start, start + step, ...)` below `stop`, in `dt`.
pub fn arange(start: f64, stop: f64, step: f64, dt: Dtype) -> Result<Array> {
    wrap(ffi::arange(start, stop, step, dt.to_ffi()))
}

pub fn ones(shape: &[i32], dt: Dtype) -> Result<Array> {
    wrap(ffi::ones(shape, dt.to_ffi()))
}

/// `shape` filled with `value` converted to `dt` (exact for every value `dt` holds, except i64 beyond 2^53).
pub fn full(shape: &[i32], value: f64, dt: Dtype) -> Result<Array> {
    wrap(ffi::full(shape, value, dt.to_ffi()))
}

/// `mlx::core::fast::rms_norm` over the last axis, times `weight` when given.
pub fn rms_norm(x: &Array, weight: Option<&Array>, eps: f32) -> Result<Array> {
    // SAFETY: the pointers come from live references for the duration of the call.
    wrap(unsafe { ffi::rms_norm(x.as_ffi(), opt(weight), eps) })
}

#[cfg(test)]
mod tests {
    use half::bf16;

    use super::*;
    use crate::ops::reshape;
    use crate::test::gpu_lock;

    fn f32s(a: &Array) -> Vec<f32> {
        a.to_vec::<f32>().unwrap()
    }

    fn arr(v: &[f32], shape: &[i32]) -> Array {
        Array::from_slice(v, shape)
    }

    fn bf(v: &[f32]) -> Vec<bf16> {
        v.iter().map(|&x| bf16::from_f32(x)).collect()
    }

    /// Small deterministic values in [-1, 1).
    fn values(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// einsum `bsgd,grd->bsgr` (the DSpark draft's wo_a) equals the per-group matmul.
    #[test]
    fn einsum_grouped() {
        let _g = gpu_lock();
        let (s, g, d, r) = (2, 3, 4, 5);
        let av: Vec<f32> = (0..s * g * d).map(|i| (i % 7) as f32 - 3.0).collect();
        let wv: Vec<f32> = (0..g * r * d).map(|i| (i % 5) as f32 - 2.0).collect();
        let a = arr(&av, &[1, s, g, d]);
        let w = arr(&wv, &[g, r, d]);
        let y = einsum("bsgd,grd->bsgr", &[&a, &w]).unwrap();
        assert_eq!(y.shape(), [1, s, g, r]);
        let at = transpose(&reshape(&a, &[s, g, d]).unwrap(), &[1, 0, 2]).unwrap();
        let m = matmul(&at, &transpose(&w, &[0, 2, 1]).unwrap()).unwrap(); // [g, s, r]
        let want = transpose(&m, &[1, 0, 2]).unwrap();
        let want = reshape(&contiguous(&want).unwrap(), &[1, s, g, r]).unwrap();
        assert_eq!(f32s(&contiguous(&y).unwrap()), f32s(&want));
    }

    /// scaled_dot_product_attention without a mask, with and without sinks, against a host softmax
    /// (a sink adds exp(sink) of its head to the denominator). MLX's attention lands within ~1e-3 of the f64
    /// softmax on these inputs (Python's `mx.fast.scaled_dot_product_attention` alike); the sinks move the outputs
    /// by far more.
    #[test]
    fn sdpa_sinks() {
        let _g = gpu_lock();
        let (h, l, s, d) = (2usize, 3usize, 5usize, 8usize);
        let qv = values(h * l * d, 1);
        let kv = values(s * d, 2);
        let vv = values(s * d, 3);
        let sinks = [0.5f32, -1.0];
        let q = arr(&qv, &[1, h as i32, l as i32, d as i32]);
        let k = arr(&kv, &[1, 1, s as i32, d as i32]);
        let v = arr(&vv, &[1, 1, s as i32, d as i32]);
        let scale = (d as f32).powf(-0.5);
        let mut outs = vec![];
        for sink in [None, Some(&sinks)] {
            let sa = sink.map(|x| arr(x, &[h as i32]));
            let y = scaled_dot_product_attention(&q, &k, &v, scale, sa.as_ref()).unwrap();
            assert_eq!(y.shape(), [1, h as i32, l as i32, d as i32]);
            let got = f32s(&contiguous(&y).unwrap());
            for hh in 0..h {
                for i in 0..l {
                    let sc: Vec<f64> = (0..s)
                        .map(|j| {
                            (0..d)
                                .map(|e| {
                                    f64::from(qv[(hh * l + i) * d + e]) * f64::from(kv[j * d + e])
                                })
                                .sum::<f64>()
                                * f64::from(scale)
                        })
                        .collect();
                    let extra = sink.map(|x| f64::from(x[hh]));
                    let m = sc.iter().copied().chain(extra).fold(f64::MIN, f64::max);
                    let den: f64 = sc.iter().chain(extra.iter()).map(|x| (x - m).exp()).sum();
                    for e in 0..d {
                        let want: f64 = (0..s)
                            .map(|j| (sc[j] - m).exp() / den * f64::from(vv[j * d + e]))
                            .sum();
                        let g = f64::from(got[(hh * l + i) * d + e]);
                        assert!(
                            (g - want).abs() < 2e-3,
                            "sink {sink:?} h {hh} i {i} e {e}: {g} vs {want}"
                        );
                    }
                }
            }
            outs.push(got);
        }
        let moved = outs[0]
            .iter()
            .zip(&outs[1])
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(moved > 2e-2, "the sinks moved the outputs by {moved} only");
    }

    #[test]
    fn unary() {
        let _g = gpu_lock();
        let x = arr(&[-2.5, -1.0, 0.0, 4.0], &[4]);
        assert_eq!(f32s(&negative(&x).unwrap()), [2.5, 1.0, -0.0, -4.0]);
        assert_eq!(f32s(&abs(&x).unwrap()), [2.5, 1.0, 0.0, 4.0]);
        let p = arr(&[0.25, 1.0, 4.0, 16.0], &[4]);
        assert_eq!(f32s(&sqrt(&p).unwrap()), [0.5, 1.0, 2.0, 4.0]);
        assert_eq!(f32s(&rsqrt(&p).unwrap()), [2.0, 1.0, 0.5, 0.25]);
        let z = arr(&[0.0], &[1]);
        assert_eq!(f32s(&exp(&z).unwrap()), [1.0]);
        assert_eq!(f32s(&log1p(&z).unwrap()), [0.0]);
        assert_eq!(f32s(&sigmoid(&z).unwrap()), [0.5]);
        // Within 2 ulp of the f64 value.
        let e = f32s(&exp(&arr(&[1.0, -3.0], &[2])).unwrap());
        for (g, w) in e.iter().zip([1f64.exp(), (-3f64).exp()]) {
            assert!(g.to_bits().abs_diff((w as f32).to_bits()) <= 2, "{g} {w}");
        }
        // bf16 stays bf16 and exact where the result is representable.
        let b = Array::from_slice(&bf(&[-2.5, 0.25, 4.0]), &[3]);
        let n = negative(&b).unwrap();
        assert_eq!(n.dtype(), Dtype::BF16);
        assert_eq!(n.to_vec::<bf16>().unwrap(), bf(&[2.5, -0.25, -4.0]));
        assert_eq!(
            sqrt(&abs(&b).unwrap()).unwrap().to_vec::<bf16>().unwrap(),
            bf(&[1.5811388, 0.5, 2.0])
        );
    }

    #[test]
    fn binary() {
        let _g = gpu_lock();
        let a = arr(&[6.0, -7.0, 2.0, 0.5], &[4]);
        let b = arr(&[4.0, 2.0, 2.0, -0.5], &[4]);
        assert_eq!(f32s(&subtract(&a, &b).unwrap()), [2.0, -9.0, 0.0, 1.0]);
        assert_eq!(f32s(&divide(&a, &b).unwrap()), [1.5, -3.5, 1.0, -1.0]);
        assert_eq!(f32s(&floor_divide(&a, &b).unwrap()), [1.0, -4.0, 1.0, -1.0]);
        let u = Array::from_slice(&[0u32, 5, 6, 17], &[4]);
        let q = floor_divide(&u, &Array::from_slice(&[6u32], &[])).unwrap();
        assert_eq!(q.dtype(), Dtype::U32);
        assert_eq!(q.to_vec::<u32>().unwrap(), [0, 0, 1, 2]);
        assert_eq!(f32s(&maximum(&a, &b).unwrap()), [6.0, 2.0, 2.0, 0.5]);
        assert_eq!(f32s(&minimum(&a, &b).unwrap()), [4.0, -7.0, 2.0, -0.5]);
        let z = arr(&[0.0], &[1]);
        let l = f32s(&logaddexp(&z, &z).unwrap())[0];
        assert!(l.to_bits().abs_diff(std::f32::consts::LN_2.to_bits()) <= 1);
        // bf16 broadcast against a scalar.
        let ba = Array::from_slice(&bf(&[1.5, -3.0, 8.0]), &[3]);
        let bs = Array::from_slice(&bf(&[0.5]), &[]);
        let d = divide(&ba, &bs).unwrap();
        assert_eq!(d.dtype(), Dtype::BF16);
        assert_eq!(d.to_vec::<bf16>().unwrap(), bf(&[3.0, -6.0, 16.0]));
        assert_eq!(
            subtract(&ba, &bs).unwrap().to_vec::<bf16>().unwrap(),
            bf(&[1.0, -3.5, 7.5])
        );
        assert!(subtract(&a, &arr(&[1.0, 2.0], &[2])).is_err());
    }

    #[test]
    fn comparisons_and_logic() {
        let _g = gpu_lock();
        let a = Array::from_slice(&[1i32, 2, 3], &[3]);
        let b = Array::from_slice(&[2i32, 2, 2], &[3]);
        let bools = |r: Result<Array>| r.unwrap().to_vec::<bool>().unwrap();
        assert_eq!(bools(equal(&a, &b)), [false, true, false]);
        assert_eq!(bools(not_equal(&a, &b)), [true, false, true]);
        assert_eq!(bools(less(&a, &b)), [true, false, false]);
        assert_eq!(bools(less_equal(&a, &b)), [true, true, false]);
        assert_eq!(bools(greater(&a, &b)), [false, false, true]);
        assert_eq!(bools(greater_equal(&a, &b)), [false, true, true]);
        let p = Array::from_slice(&[true, true, false, false], &[4]);
        let q = Array::from_slice(&[true, false, true, false], &[4]);
        assert_eq!(bools(logical_and(&p, &q)), [true, false, false, false]);
        assert_eq!(bools(logical_or(&p, &q)), [true, true, true, false]);

        let x = arr(&[1.0, 2.0, 3.0, 4.0], &[4]);
        let y = arr(&[-1.0], &[1]);
        assert_eq!(f32s(&where_(&q, &x, &y).unwrap()), [1.0, -1.0, 3.0, -1.0]);
        let lo = arr(&[1.5], &[]);
        let hi = arr(&[3.0], &[]);
        assert_eq!(
            f32s(&clip(&x, Some(&lo), Some(&hi)).unwrap()),
            [1.5, 2.0, 3.0, 3.0]
        );
        assert_eq!(
            f32s(&clip(&x, None, Some(&hi)).unwrap()),
            [1.0, 2.0, 3.0, 3.0]
        );
        assert!(clip(&x, None, None).is_err());
    }

    #[test]
    fn matmul_exact() {
        let _g = gpu_lock();
        let a = arr(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let b = arr(&[1.0, 0.0, -1.0, 2.0, 0.5, 1.0], &[3, 2]);
        let c = matmul(&a, &b).unwrap();
        assert_eq!(c.shape(), [2, 2]);
        assert_eq!(f32s(&c), [0.5, 7.0, 2.0, 16.0]);
        let ab = Array::from_slice(&bf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), &[2, 3]);
        let bb = Array::from_slice(&bf(&[1.0, 0.0, -1.0, 2.0, 0.5, 1.0]), &[3, 2]);
        let cb = matmul(&ab, &bb).unwrap();
        assert_eq!(cb.dtype(), Dtype::BF16);
        assert_eq!(cb.to_vec::<bf16>().unwrap(), bf(&[0.5, 7.0, 2.0, 16.0]));
        // Batched with broadcasting: [2, 1, 3] @ [3, 2].
        let a3 = crate::ops::reshape(&a, &[2, 1, 3]).unwrap();
        assert_eq!(matmul(&a3, &b).unwrap().shape(), [2, 1, 2]);
        assert!(matmul(&a, &a).is_err());
    }

    /// A [rows, 64] matrix of multiples of 1/4 in [-2, 1.75] whose every group of 32 holds all 16 levels, so
    /// 4-bit affine quantization with group 32 is exact (scale 1/4, bias -2), and every product and sum
    /// below is exact in f32 (and in TF32, which MLX uses for f32 matmuls on this GPU by default).
    fn weight_values(rows: usize) -> Vec<f32> {
        (0..rows * 64)
            .map(|i| {
                let (r, c) = (i / 64, i % 64);
                ((c * 7 + 3 * r + r * r) % 16) as f32 * 0.25 - 2.0
            })
            .collect()
    }

    /// `x [m, k] @ w [n, k]^T` on the host.
    fn host_mm_t(x: &[f32], w: &[f32], k: usize) -> Vec<f32> {
        let (m, n) = (x.len() / k, w.len() / k);
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                out[i * n + j] = (0..k).map(|t| x[i * k + t] * w[j * k + t]).sum();
            }
        }
        out
    }

    #[test]
    fn quantized_matmul_exact() {
        let _g = gpu_lock();
        let wv = weight_values(8);
        let w = arr(&wv, &[8, 64]);
        let (wq, scales, biases) = quantize(&w, 32, 4, "affine").unwrap();
        let biases = biases.expect("affine has biases");
        assert_eq!(wq.dtype(), Dtype::U32);
        assert_eq!(wq.shape(), [8, 8]);
        assert_eq!(scales.shape(), [8, 2]);
        assert_eq!(f32s(&scales), [0.25; 16]);
        assert_eq!(f32s(&biases), [-2.0; 16]);
        let q = Quantized {
            w: &wq,
            scales: &scales,
            biases: Some(&biases),
            group_size: 32,
            bits: 4,
            mode: "affine",
        };
        assert_eq!(f32s(&dequantize(&q).unwrap()), wv);
        let xv: Vec<f32> = (0..2 * 64).map(|i| ((i % 5) as f32) - 2.0).collect();
        let x = arr(&xv, &[2, 64]);
        let want = host_mm_t(&xv, &wv, 64);
        let y = quantized_matmul(&x, &q, true).unwrap();
        assert_eq!(y.shape(), [2, 8]);
        assert_eq!(f32s(&y), want);
        // transpose = false: x @ W for W [64 (k), 64 (n)] quantized along n.
        let kv = weight_values(64);
        let (kq, ks, kb) = quantize(&arr(&kv, &[64, 64]), 32, 4, "affine").unwrap();
        let kb = kb.unwrap();
        let qk = Quantized {
            w: &kq,
            scales: &ks,
            biases: Some(&kb),
            ..q
        };
        let kt: Vec<f32> = (0..64 * 64).map(|i| kv[(i % 64) * 64 + i / 64]).collect();
        assert_eq!(
            f32s(&quantized_matmul(&x, &qk, false).unwrap()),
            host_mm_t(&xv, &kt, 64)
        );

        // bf16 activations and scales, as the model runs: the f32-exact sums rounded once to bf16.
        let wb = crate::ops::astype(&w, Dtype::BF16).unwrap();
        let (wqb, sb, bb) = quantize(&wb, 32, 4, "affine").unwrap();
        assert_eq!(sb.dtype(), Dtype::BF16);
        let bb = bb.unwrap();
        let qb = Quantized {
            w: &wqb,
            scales: &sb,
            biases: Some(&bb),
            ..q
        };
        let xb = crate::ops::astype(&x, Dtype::BF16).unwrap();
        let yb = quantized_matmul(&xb, &qb, true).unwrap();
        assert_eq!(yb.dtype(), Dtype::BF16);
        assert_eq!(yb.to_vec::<bf16>().unwrap(), bf(&want));

        // mxfp4 (no biases): lossy for these weights, but its dequantized values are exact multiples of 1/4.
        let (wq4, s4, b4) = quantize(&w, 32, 4, "mxfp4").unwrap();
        assert!(b4.is_none());
        let q4 = Quantized {
            w: &wq4,
            scales: &s4,
            biases: None,
            group_size: 32,
            bits: 4,
            mode: "mxfp4",
        };
        // The scales are e8m0 bytes, so the dense matrix comes out in MLX's default bf16.
        let wd4 = dequantize(&q4).unwrap();
        assert_eq!(wd4.dtype(), Dtype::BF16);
        let wd4 = f32s(&astype_f32(&wd4));
        for (d, o) in wd4.iter().zip(&wv) {
            assert!(
                (d - o).abs() <= 0.25 && (d * 4.0).fract() == 0.0,
                "{d} vs {o}"
            );
        }
        assert_eq!(
            f32s(&quantized_matmul(&x, &q4, true).unwrap()),
            host_mm_t(&xv, &wd4, 64)
        );
        assert!(quantize(&w, 48, 4, "affine").is_err());
        assert!(quantized_matmul(&arr(&xv[..63], &[1, 63]), &q, true).is_err());
    }

    #[test]
    fn gather_qmm_matches_per_row() {
        let _g = gpu_lock();
        // 3 experts of [8, 64].
        let wv = weight_values(24);
        let w = arr(&wv, &[3, 8, 64]);
        let (wq, scales, biases) = quantize(&w, 32, 4, "affine").unwrap();
        let biases = biases.unwrap();
        let q = Quantized {
            w: &wq,
            scales: &scales,
            biases: Some(&biases),
            group_size: 32,
            bits: 4,
            mode: "affine",
        };
        // 4 tokens [4, 1, 64], one expert each.
        let xv: Vec<f32> = (0..4 * 64).map(|i| ((i % 7) as f32) - 3.0).collect();
        let x = arr(&xv, &[4, 1, 64]);
        let experts = [2u32, 0, 2, 1];
        let rhs = Array::from_slice(&experts, &[4]);
        let y = gather_qmm(&x, &q, None, Some(&rhs), true, false).unwrap();
        assert_eq!(y.shape(), [4, 1, 8]);
        let y = f32s(&y);
        let sl = |a: &Array, start: &[i32], stop: &[i32], shape: &[i32]| {
            let s = crate::ops::slice(a, start, stop, &vec![1; start.len()]).unwrap();
            crate::ops::reshape(&s, shape).unwrap()
        };
        for (t, &e) in experts.iter().enumerate() {
            let (e, ti) = (e as i32, t as i32);
            let we = sl(&wq, &[e, 0, 0], &[e + 1, 8, 8], &[8, 8]);
            let se = sl(&scales, &[e, 0, 0], &[e + 1, 8, 2], &[8, 2]);
            let be = sl(&biases, &[e, 0, 0], &[e + 1, 8, 2], &[8, 2]);
            let qe = Quantized {
                w: &we,
                scales: &se,
                biases: Some(&be),
                ..q
            };
            let xt = sl(&x, &[ti, 0, 0], &[ti + 1, 1, 64], &[1, 64]);
            let row = f32s(&quantized_matmul(&xt, &qe, true).unwrap());
            assert_eq!(y[t * 8..][..8], row[..], "token {t}");
            let e = e as usize;
            let host = host_mm_t(&xv[t * 64..][..64], &wv[e * 512..][..512], 64);
            assert_eq!(row, host, "token {t}");
        }
        // Sorted indices (the promise lets MLX batch rows per expert) give the same values.
        let sorted = [0u32, 1, 2, 2];
        let rs = Array::from_slice(&sorted, &[4]);
        let ys = f32s(&gather_qmm(&x, &q, None, Some(&rs), true, true).unwrap());
        let yu = f32s(&gather_qmm(&x, &q, None, Some(&rs), true, false).unwrap());
        assert_eq!(ys, yu);
    }

    #[test]
    fn reductions_and_scans() {
        let _g = gpu_lock();
        let x = arr(&[1.0, 9.0, 3.0, 7.0, 2.0, 5.0], &[2, 3]);
        assert_eq!(f32s(&sum(&x, &[1], false).unwrap()), [13.0, 14.0]);
        assert_eq!(f32s(&sum(&x, &[0, 1], false).unwrap()), [27.0]);
        assert_eq!(sum(&x, &[0], true).unwrap().shape(), [1, 3]);
        assert_eq!(f32s(&sum(&x, &[], false).unwrap()), f32s(&x));
        assert_eq!(f32s(&mean(&x, &[0], false).unwrap()), [4.0, 5.5, 4.0]);
        assert_eq!(f32s(&max(&x, &[-1], false).unwrap()), [9.0, 7.0]);
        assert_eq!(f32s(&min(&x, &[-1], false).unwrap()), [1.0, 2.0]);
        let b = Array::from_slice(&[true, false, true, true], &[2, 2]);
        assert_eq!(
            all(&b, &[1], false).unwrap().to_vec::<bool>().unwrap(),
            [false, true]
        );
        assert_eq!(
            any(&b, &[0], false).unwrap().to_vec::<bool>().unwrap(),
            [true, true]
        );
        // bf16 sum stays bf16.
        let xb = Array::from_slice(&bf(&[1.0, 9.0, 3.0, 7.0, 2.0, 5.0]), &[2, 3]);
        let sb = sum(&xb, &[1], false).unwrap();
        assert_eq!(sb.dtype(), Dtype::BF16);
        assert_eq!(sb.to_vec::<bf16>().unwrap(), bf(&[13.0, 14.0]));

        let c = Array::from_slice(&[1i32, 2, 3, 4], &[4]);
        assert_eq!(
            cumsum(&c, 0, false, true).unwrap().to_vec::<i32>().unwrap(),
            [1, 3, 6, 10]
        );
        assert_eq!(
            cumsum(&c, 0, false, false)
                .unwrap()
                .to_vec::<i32>()
                .unwrap(),
            [0, 1, 3, 6]
        );
        assert_eq!(
            cumsum(&c, 0, true, true).unwrap().to_vec::<i32>().unwrap(),
            [10, 9, 7, 4]
        );
        let p = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[4]);
        assert_eq!(
            f32s(&cumprod(&p, 0, false, true).unwrap()),
            [1.0, 2.0, 6.0, 24.0]
        );
        assert_eq!(
            f32s(&cumprod(&p, 0, false, false).unwrap()),
            [1.0, 1.0, 2.0, 6.0]
        );
        assert_eq!(
            f32s(&cumprod(&p, 0, true, true).unwrap()),
            [24.0, 24.0, 12.0, 4.0]
        );
        assert_eq!(
            f32s(&cumprod(&p, 0, true, false).unwrap()),
            [24.0, 12.0, 4.0, 1.0]
        );

        // Softmax of equal logits is uniform; of [0, ln 3] is [1/4, 3/4].
        let s = f32s(&softmax(&arr(&[0.0, 0.0, 0.0, 0.0], &[2, 2]), &[1], false).unwrap());
        assert_eq!(s, [0.5; 4]);
        let s = f32s(&softmax(&arr(&[0.0, 3f32.ln()], &[2]), &[0], true).unwrap());
        assert!(
            (s[0] - 0.25).abs() <= 1e-7 && (s[1] - 0.75).abs() <= 1e-7,
            "{s:?}"
        );
        let sb = softmax(&Array::from_slice(&bf(&[1.0, 1.0]), &[2]), &[0], true).unwrap();
        assert_eq!(sb.dtype(), Dtype::BF16);
        assert_eq!(sb.to_vec::<bf16>().unwrap(), bf(&[0.5, 0.5]));
    }

    #[test]
    fn sorting_and_indexing() {
        let _g = gpu_lock();
        let x = arr(&[3.0, 1.0, 4.0, 1.5, 9.0, 2.0], &[6]);
        assert_eq!(f32s(&sort(&x, 0).unwrap()), [1.0, 1.5, 2.0, 3.0, 4.0, 9.0]);
        assert_eq!(
            argsort(&x, 0).unwrap().to_vec::<u32>().unwrap(),
            [1, 3, 5, 0, 2, 4]
        );

        let m = arr(&[10.0, 11.0, 12.0, 20.0, 21.0, 22.0], &[2, 3]);
        let i = Array::from_slice(&[2u32, 0, 1, 1], &[2, 2]);
        assert_eq!(
            f32s(&take_along_axis(&m, &i, 1).unwrap()),
            [12.0, 10.0, 21.0, 21.0]
        );
        let z = crate::ops::zeros(&[4], Dtype::F32).unwrap();
        let si = Array::from_slice(&[1u32, 3, 1], &[3]);
        let sv = arr(&[1.0, 2.0, 4.0], &[3]);
        assert_eq!(
            f32s(&scatter_add_axis(&z, &si, &sv, 0).unwrap()),
            [0.0, 5.0, 0.0, 2.0]
        );
    }

    #[test]
    fn shapes() {
        let _g = gpu_lock();
        let x = arr(&(0..6).map(|i| i as f32).collect::<Vec<_>>(), &[2, 3]);
        let t = transpose(&x, &[1, 0]).unwrap();
        assert_eq!(t.shape(), [3, 2]);
        assert_eq!(f32s(&t), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        assert_eq!(expand_dims(&x, &[0, 3]).unwrap().shape(), [1, 2, 3, 1]);
        let e = expand_dims(&x, &[1]).unwrap();
        assert_eq!(e.shape(), [2, 1, 3]);
        assert_eq!(squeeze(&e, &[1]).unwrap().shape(), [2, 3]);
        assert!(squeeze(&x, &[0]).is_err());
        let r = arr(&[1.0, 2.0, 3.0], &[1, 3]);
        let b = broadcast_to(&r, &[2, 3]).unwrap();
        assert_eq!(f32s(&b), [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
        let c = contiguous(&t).unwrap();
        assert_eq!(f32s(&c), f32s(&t));
        let f = flatten(&expand_dims(&x, &[0]).unwrap(), 1, 2).unwrap();
        assert_eq!(f.shape(), [1, 6]);
        let a = Array::from_slice(&[1i32, 2], &[2]);
        let bb = Array::from_slice(&[3i32, 4], &[2]);
        let s = stack(&[&a, &bb], 1).unwrap();
        assert_eq!(s.shape(), [2, 2]);
        assert_eq!(s.to_vec::<i32>().unwrap(), [1, 3, 2, 4]);
        let parts = split(&x, 3, 1).unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!(f32s(&parts[2]), [2.0, 5.0]);
        let parts = split_at(&x, &[1], 1).unwrap();
        assert_eq!(parts[0].shape(), [2, 1]);
        assert_eq!(f32s(&parts[1]), [1.0, 2.0, 4.0, 5.0]);
        assert!(split(&x, 4, 1).is_err());
    }

    #[test]
    fn creation() {
        let _g = gpu_lock();
        let a = arange(0.0, 5.0, 1.0, Dtype::I32).unwrap();
        assert_eq!(a.to_vec::<i32>().unwrap(), [0, 1, 2, 3, 4]);
        let a = arange(1.0, 2.0, 0.25, Dtype::BF16).unwrap();
        assert_eq!(a.to_vec::<bf16>().unwrap(), bf(&[1.0, 1.25, 1.5, 1.75]));
        assert_eq!(
            ones(&[2], Dtype::U8).unwrap().to_vec::<u8>().unwrap(),
            [1, 1]
        );
        let f = full(&[2, 2], -0.375, Dtype::BF16).unwrap();
        assert_eq!(f.dtype(), Dtype::BF16);
        assert_eq!(f.to_vec::<bf16>().unwrap(), bf(&[-0.375; 4]));
        assert_eq!(
            full(&[3], 16777217.0, Dtype::I32)
                .unwrap()
                .to_vec::<i32>()
                .unwrap(),
            [16777217; 3]
        );
        let ninf = full(&[1], f64::NEG_INFINITY, Dtype::F32).unwrap();
        assert_eq!(f32s(&ninf), [f32::NEG_INFINITY]);
    }

    #[test]
    fn fast_rms_norm() {
        let _g = gpu_lock();
        // Rows [2, 2, 2, 2] and [-1, 1, -1, 1] have rms 2 and 1: x / rms (times the weight).
        let x = arr(&[2.0, 2.0, 2.0, 2.0, -1.0, 1.0, -1.0, 1.0], &[2, 4]);
        let w = arr(&[1.0, 2.0, 0.5, 1.0], &[4]);
        let y = f32s(&rms_norm(&x, Some(&w), 0.0).unwrap());
        assert_eq!(y, [1.0, 2.0, 0.5, 1.0, -1.0, 2.0, -0.5, 1.0]);
        let y = f32s(&rms_norm(&x, None, 0.0).unwrap());
        assert_eq!(y, [1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0]);
        let xb = Array::from_slice(&bf(&[2.0, 2.0, 2.0, 2.0]), &[1, 4]);
        let yb = rms_norm(&xb, None, 0.0).unwrap();
        assert_eq!(yb.dtype(), Dtype::BF16);
        assert_eq!(yb.to_vec::<bf16>().unwrap(), bf(&[1.0; 4]));
    }

    /// `to_vec` of non-contiguous views of a [2, 3] array of `v`: transposed, broadcast, strided, offset.
    fn to_vec_views<T: crate::Element + PartialEq + std::fmt::Debug>(v: [T; 6]) {
        let a = Array::from_slice(&v, &[2, 3]);
        let t = transpose(&a, &[1, 0]).unwrap();
        assert_eq!(
            t.to_vec::<T>().unwrap(),
            [v[0], v[3], v[1], v[4], v[2], v[5]]
        );
        let r = crate::ops::slice(&a, &[1, 0], &[2, 3], &[1, 1]).unwrap();
        let b = broadcast_to(&r, &[2, 3]).unwrap();
        assert_eq!(
            b.to_vec::<T>().unwrap(),
            [v[3], v[4], v[5], v[3], v[4], v[5]]
        );
        let s = crate::ops::slice(&a, &[0, 0], &[2, 3], &[1, 2]).unwrap();
        assert_eq!(s.to_vec::<T>().unwrap(), [v[0], v[2], v[3], v[5]]);
        let o = crate::ops::slice(&a, &[1, 1], &[2, 3], &[1, 1]).unwrap();
        assert_eq!(o.to_vec::<T>().unwrap(), [v[4], v[5]]);
        let ts = crate::ops::slice(&t, &[1, 0], &[3, 2], &[1, 1]).unwrap();
        assert_eq!(ts.to_vec::<T>().unwrap(), [v[1], v[4], v[2], v[5]]);
    }

    #[test]
    fn to_vec_non_contiguous_every_dtype() {
        let _g = gpu_lock();
        to_vec_views([true, false, false, true, true, false]);
        to_vec_views([0u8, 1, 2, 253, 254, 255]);
        to_vec_views([0u16, 1, 2, 65533, 65534, 65535]);
        to_vec_views([0u32, 1, 2, u32::MAX - 2, u32::MAX - 1, u32::MAX]);
        to_vec_views([i32::MIN, -2, -1, 0, 1, i32::MAX]);
        to_vec_views([i64::MIN, -2, -1, 0, 1, i64::MAX]);
        to_vec_views([0.5f32, -1.0, 2.0, 0.25, 65504.0, -3.0].map(half::f16::from_f32));
        to_vec_views(bf(&[0.5, -1.0, 2.0, 0.1, 3e38, -3.0]).try_into().unwrap());
        to_vec_views([0.5f32, -1.0, 2.0, 0.1, f32::MAX, f32::MIN_POSITIVE]);
    }

    /// The decode census's remaining primitives (docs/kernels.md, "Primitives of the decode graph").
    #[test]
    fn census_primitives() {
        let _g = gpu_lock();
        let x = arr(&[-2.5, 0.0, 3.0, -0.0], &[4]);
        assert_eq!(f32s(&sign(&x).unwrap()), [-1.0, 0.0, 1.0, 0.0]);
        let xb = Array::from_slice(&bf(&[-0.5, 7.0]), &[2]);
        assert_eq!(
            sign(&xb).unwrap().to_vec::<bf16>().unwrap(),
            bf(&[-1.0, 1.0])
        );

        let a = Array::from_slice(&[0b1100u32, 0xFFFF_0000, 7], &[3]);
        let b = Array::from_slice(&[0b1010u32, 0x00FF_FF00, 0], &[3]);
        let u32s = |r: Result<Array>| r.unwrap().to_vec::<u32>().unwrap();
        assert_eq!(u32s(bitwise_and(&a, &b)), [0b1000, 0x00FF_0000, 0]);
        assert_eq!(u32s(bitwise_or(&a, &b)), [0b1110, 0xFFFF_FF00, 7]);
        let one = Array::from_slice(&[1u32; 3], &[3]);
        let sh = Array::from_slice(&[0u32, 4, 31], &[3]);
        assert_eq!(u32s(left_shift(&one, &sh)), [1, 16, 1 << 31]);
        let hi = Array::from_slice(&[0x8000_0000u32; 3], &[3]);
        assert_eq!(u32s(right_shift(&hi, &sh)), [0x8000_0000, 0x0800_0000, 1]);
        let neg = Array::from_slice(&[-8i32, 9], &[2]);
        let s1 = Array::from_slice(&[1i32], &[1]);
        assert_eq!(
            right_shift(&neg, &s1).unwrap().to_vec::<i32>().unwrap(),
            [-4, 4]
        );
        let by = Array::from_slice(&[0x0Fu8, 0xF0], &[2]);
        let bz = Array::from_slice(&[0x3Cu8], &[1]);
        assert_eq!(
            bitwise_or(&by, &bz).unwrap().to_vec::<u8>().unwrap(),
            [0x3F, 0xFC]
        );

        let m = Array::from_slice(&[1i32, 2, 3, 4], &[2, 2]);
        let fill = Array::from_slice(&[-1i32], &[]);
        let p = pad(&m, &[0, 1], &[1, 0], &[0, 1], &fill).unwrap();
        assert_eq!(p.shape(), [3, 3]);
        assert_eq!(p.to_vec::<i32>().unwrap(), [-1, -1, -1, 1, 2, -1, 3, 4, -1]);

        let f = arr(&[1.0, -2.0], &[2]);
        let v = view(&f, Dtype::U32).unwrap();
        assert_eq!(v.to_vec::<u32>().unwrap(), [0x3F80_0000, 0xC000_0000]);
        assert_eq!(f32s(&view(&v, Dtype::F32).unwrap()), [1.0, -2.0]);
        let vb = view(&Array::from_slice(&bf(&[1.0, 2.0]), &[2]), Dtype::U32).unwrap();
        assert_eq!(vb.shape(), [1]);
        assert_eq!(vb.to_vec::<u32>().unwrap(), [0x4000_3F80]);

        // E4M3: 0x38 = 1, 0x40 = 2, 0xC0 = -2, 0x7E = 448 (max), 0x01 = 2^-9 (smallest subnormal), 0x00 = 0.
        let e4 = Array::from_slice(&[0x38u8, 0x40, 0xC0, 0x7E, 0x01, 0x00], &[2, 3]);
        let want = [1.0f32, 2.0, -2.0, 448.0, 2f32.powi(-9), 0.0];
        let fb = from_fp8(&e4, Dtype::BF16).unwrap();
        assert_eq!(fb.dtype(), Dtype::BF16);
        assert_eq!(fb.shape(), [2, 3]);
        assert_eq!(fb.to_vec::<bf16>().unwrap(), bf(&want));
        assert_eq!(f32s(&from_fp8(&e4, Dtype::F32).unwrap()), want);
    }

    #[test]
    fn streams_are_per_thread() {
        let _g = gpu_lock();
        // A fresh thread builds and evaluates GPU ops on its own stream; an array it evaluated can be read anywhere,
        // an unevaluated one only evaluates on that thread (Err here).
        let (done, pending) = std::thread::spawn(|| {
            let x = Array::from_slice(&[1.0f32, 2.0], &[2]);
            let y = crate::ops::add(&x, &x).unwrap();
            assert_eq!(f32s(&y), [2.0, 4.0]);
            (y.clone(), crate::ops::add(&y, &x).unwrap())
        })
        .join()
        .unwrap();
        assert_eq!(f32s(&done), [2.0, 4.0]);
        let e = pending.to_vec::<f32>().unwrap_err();
        assert!(e.to_string().contains("in current thread"), "{e}");
    }

    fn astype_f32(a: &Array) -> Array {
        crate::ops::astype(a, Dtype::F32).unwrap()
    }

    unsafe extern "C" {
        /// The C library's double-precision erf.
        #[link_name = "erf"]
        safe fn libm_erf(x: f64) -> f64;
    }

    /// erf in f32 over [-6, 6] against the C library's f64 erf rounded to f32, within a few ulp.
    #[test]
    fn erf_matches_libm() {
        let _g = gpu_lock();
        let xs: Vec<f32> = (0..=12_000).map(|i| i as f32 / 1000.0 - 6.0).collect();
        let got = f32s(&erf(&arr(&xs, &[xs.len() as i32])).unwrap());
        for (&x, &g) in xs.iter().zip(&got) {
            let want = libm_erf(f64::from(x)) as f32;
            // Distance in ulp; a sign flip would show as a huge distance (except +-0, which is never wrong).
            let ulp = (g.to_bits() as i64 - want.to_bits() as i64).unsigned_abs();
            assert!(ulp <= 4 || g == want, "x {x}: {g} vs {want} ({ulp} ulp)");
        }
    }

    /// addmm in f32 equals matmul + add (c broadcast over rows, b a transposed view as a Linear weight).
    #[test]
    fn addmm_f32() {
        let _g = gpu_lock();
        let (m, k, n) = (5usize, 7usize, 3usize);
        let x = arr(&values(m * k, 11), &[m as i32, k as i32]);
        let w = arr(&values(n * k, 12), &[n as i32, k as i32]);
        let c = arr(&values(n, 13), &[n as i32]);
        let wt = transpose(&w, &[1, 0]).unwrap();
        let y = addmm(&c, &x, &wt).unwrap();
        assert_eq!(y.shape(), [m as i32, n as i32]);
        let want = crate::ops::add(&matmul(&x, &wt).unwrap(), &c).unwrap();
        for (g, w) in f32s(&y).iter().zip(f32s(&want)) {
            assert!((g - w).abs() <= 1e-5, "{g} vs {w}");
        }
    }

    /// addmm in bf16 rounds once: rows of a are [1, 2^-8, 0..], b is all ones and c is 2^-8, so a @ b is
    /// 1 + 2^-8 (a tie that rounds to 1 in bf16) and c + a @ b is exactly 1 + 2^-7. matmul then add gives 1;
    /// addmm gives 1 + 2^-7. Checked on a vector shape and on a matrix shape (MLX's gemv and gemm paths).
    #[test]
    fn addmm_bf16_rounds_once() {
        let _g = gpu_lock();
        let eps = 2f32.powi(-8);
        for (m, k, n) in [
            (1usize, 2usize, 1usize),
            (1, 64, 48),
            (64, 64, 64),
            (33, 96, 80),
        ] {
            let mut av = vec![0f32; m * k];
            for r in 0..m {
                av[r * k] = 1.0;
                av[r * k + 1] = eps;
            }
            let a = Array::from_slice(&bf(&av), &[m as i32, k as i32]);
            // b as a Linear weight [n, k] transposed, like the encoder's x @ w.T.
            let w = Array::from_slice(&bf(&vec![1.0; n * k]), &[n as i32, k as i32]);
            let b = transpose(&w, &[1, 0]).unwrap();
            let c = Array::from_slice(&bf(&vec![eps; n]), &[n as i32]);
            let twice = crate::ops::add(&matmul(&a, &b).unwrap(), &c).unwrap();
            let once = addmm(&c, &a, &b).unwrap();
            assert_eq!(once.dtype(), Dtype::BF16);
            assert_eq!(once.shape(), [m as i32, n as i32]);
            let twice = f32s(&astype_f32(&twice));
            let once = f32s(&astype_f32(&once));
            assert!(
                twice.iter().all(|&v| v == 1.0),
                "{m}x{k}x{n}: the case must separate"
            );
            assert!(
                once.iter().all(|&v| v == 1.0 + 2.0 * eps),
                "{m}x{k}x{n}: addmm rounded twice: {:?}",
                &once[..once.len().min(4)]
            );
        }
    }
}
