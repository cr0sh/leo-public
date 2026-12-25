//! The kernels of `kernels/leo/draft_stage/` against the MLX ops and census kernels they replace, bit for bit (the sign
//! of a zero included), on random rows and rows at the edges of the arithmetic. The folds, stages and whole drafts are
//! compared on the test draft's weights in `dspark::draft::batch::tests::one_stream`.

use super::*;
use crate::dspark::draft::rms;
use crate::kernels::attn::tests::{Rng, bf16_array};
use crate::kernels::dspark_draft::tests::{compare, rand_bf16, rand_f32};
use crate::kernels::dspark_draft::{DraftDims, DraftKernels};
use crate::kernels::engram::Fp8Act;

const EPS: f32 = 1e-6;
const HEADS: i32 = 32;
const D: i32 = 512;
const RD: i32 = 128;

pub(crate) fn kernels() -> DraftKernels {
    DraftKernels::new(DraftDims {
        dim: 5120,
        hc: 4,
        sinkhorn_iters: 20,
        norm_eps: EPS,
        hc_eps: 1e-6,
        n_experts: 128,
        topk: 3,
        inter: 1152,
        route_scale: 1.5,
        swiglu_limit: 10.0,
    })
    .unwrap()
}

fn same(what: &str, got: &Array, want: &Array) {
    assert_eq!(got.dtype(), want.dtype(), "{what}: dtype");
    leo_mlx::eval(&[got, want]).unwrap();
    let c = compare(got, want);
    assert_eq!(
        c.differing, 0,
        "{what}: {} of {} values differ, max abs {:.3e}",
        c.differing, c.n, c.max_abs
    );
}

/// Row `r` of a case: uniform values at a scale of the round's own, heavy tails (one value dominates its act-quant
/// group), zeros, negative zeros, values whose squares are subnormal, large values, halves on the fp8 grid's ties, and
/// one nonzero value.
fn edge_row(rng: &mut Rng, r: usize, width: usize) -> Vec<f32> {
    let u = rng.uniforms(width, 1.0);
    let scale = 10f32.powf(rng.uniforms(1, 3.0)[0]);
    match r % 9 {
        0 | 1 => u.iter().map(|x| x * scale).collect(),
        2 => u.iter().map(|x| x.powi(15) * 300.0).collect(),
        3 => vec![0.0; width],
        4 => vec![-0.0; width],
        5 => u.iter().map(|x| x * 1e-21).collect(),
        6 => u.iter().map(|x| x * 1e15).collect(),
        7 => u.iter().map(|x| (x * 40.0).round() / 32.0).collect(),
        _ => (0..width)
            .map(|i| if i == width / 3 { -7.0 } else { -0.0 })
            .collect(),
    }
}

/// `rows` rows of `width` values, bf16, the first of kind `first`.
fn edge_rows(rng: &mut Rng, first: usize, shape: &[i32]) -> Array {
    let width = *shape.last().unwrap() as usize;
    let rows = shape.iter().product::<i32>() as usize / width;
    let v: Vec<f32> = (0..rows)
        .flat_map(|r| edge_row(rng, first + r, width))
        .collect();
    bf16_array(&v, shape)
}

/// cos and sin f32 [rows, RD / 2] of random angles; the first pair of angles 0 and of a quarter turn's sign flip.
fn rope(rng: &mut Rng, rows: i32) -> (Array, Array) {
    let n = (rows * RD / 2) as usize;
    let mut a = rng.uniforms(n, 3.2);
    a[0] = 0.0;
    a[1] = std::f32::consts::PI;
    let of = |f: fn(f32) -> f32| {
        Array::from_slice(
            &a.iter().map(|&x| f(x)).collect::<Vec<_>>(),
            &[rows, RD / 2],
        )
    };
    (of(f32::cos), of(f32::sin))
}

/// The threads of MLX's row reduction at the draft's widths.
#[test]
fn reduce_threads_of_the_draft_widths() {
    assert_eq!([512, 1280, 5120].map(reduce_threads), [32, 320, 1024]);
}

/// The norm's arithmetic before the act-quant hides it: the f32 sum of squares and inverse root-mean-square of MLX's ops,
/// and the composed norm's bf16 values. The trees are told apart: summing with another thread count gives another sum on
/// some row of every width.
#[test]
fn norm_arithmetic_is_mlxs() {
    const ARITHMETIC: KernelDef = KernelDef {
        name: "leo_test_draft_norm_arithmetic",
        inputs: &["x", "w", "eps"],
        outputs: &["y", "z"],
        source: (
            "",
            "const uint tid = thread_index_in_threadgroup, row = threadgroup_position_in_grid.y;
            threadgroup float part[32];
            threadgroup float inverse[1];
            const device bfloat16_t* xr = x + size_t(row) * W;
            const float sum = mlx_sum_of_squares<W, TG>(
                xr, tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, part);
            if (tid == 0) {
                y[row * 2] = sum;
                y[row * 2 + 1] = inverse[0] = mlx_inverse_rms(sum, 1.0f / float(W), eps[0]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < uint(W); i += TG)
                z[row * W + i] = bfloat16_t(norm_value(float(xr[i]), inverse[0], float(w[i])));",
        ),
        header: HEADER,
    };
    const ROWS: i32 = 45;
    let _gpu = leo_mlx::test::gpu_lock();
    let kernel = ARITHMETIC.build().unwrap();
    let eps = Array::from_slice(&[EPS], &[1]);
    let mut rng = Rng(0xd5a6_0005);
    for width in [1280, D, 5120] {
        let x = edge_rows(&mut rng, 0, &[1, ROWS, width]);
        let w = rand_bf16(&mut rng, &[width], 2.0);
        let run = |tg: i32| {
            let spec = Spec {
                inputs: vec![
                    (vec![1, ROWS, width], Dtype::BF16),
                    (vec![width], Dtype::BF16),
                    (vec![1], Dtype::F32),
                ],
                template: int_template([("W", width), ("TG", tg)]),
                grid: [tg as u32, ROWS as u32, 1],
                threadgroup: [tg as u32, 1, 1],
                outputs: vec![
                    (vec![ROWS, 2], Dtype::F32),
                    (vec![1, ROWS, width], Dtype::BF16),
                ],
            };
            spec.call(&kernel, &[&x, &w, &eps]).unwrap()
        };
        let tg = reduce_threads(width);
        let got = run(tg);
        // one row per call, as a depth-1 block reduces, and all in one (MLX's other row kernel, from 32 rows)
        for per in [1, ROWS] {
            let parts: Vec<[Array; 2]> = (0..ROWS / per)
                .map(|r| {
                    let row = ops::slice(&x, &[0, r * per, 0], &[1, (r + 1) * per, width], &[1; 3])
                        .unwrap();
                    let f = ops::astype(&row, Dtype::F32).unwrap();
                    let squares = ops::multiply(&f, &f).unwrap();
                    let sum = ops::sum(&squares, &[-1], true).unwrap();
                    let mean = ops::mean(&squares, &[-1], true).unwrap();
                    let mean = ops::add(&mean, &Array::from_slice(&[EPS], &[])).unwrap();
                    [
                        ops::concatenate(&[&sum, &ops::rsqrt(&mean).unwrap()], 2).unwrap(),
                        rms(&row, &w, EPS).unwrap(),
                    ]
                })
                .collect();
            let whole = |i: usize| {
                let v: Vec<&Array> = parts.iter().map(|p| &p[i]).collect();
                ops::concatenate(&v, 1).unwrap()
            };
            let want = ops::reshape(&whole(0), &[ROWS, 2]).unwrap();
            same(
                &format!("sum and inverse, width {width}, {per} rows"),
                &got[0],
                &want,
            );
            same(
                &format!("norm, width {width}, {per} rows"),
                &got[1],
                &whole(1),
            );
        }
        let other = run(if tg == 32 { 64 } else { tg / 2 });
        assert!(
            compare(&other[0], &got[0]).differing > 0,
            "width {width}: another tree gives the same sums"
        );
    }
}
/// `norm` is the composed norm (MLX's mean over its own thread tree) and the act-quant, at the widths of q, the keys and
/// the model, any number of rows.
#[test]
fn norm_matches_composed() {
    let _gpu = leo_mlx::test::gpu_lock();
    let (k, fp8) = (kernels(), Fp8Act::new().unwrap());
    let mut rng = Rng(0xd5a6_0001);
    for width in [1280, D, 5120] {
        for (round, rows) in [1, 1, 1, 1, 1, 1, 1, 1, 1, 5, 40].into_iter().enumerate() {
            for seed in 0..4 {
                let x = edge_rows(&mut rng, round, &[1, rows, width]);
                let w = rand_bf16(&mut rng, &[width], 2.0);
                let want = fp8.call(&rms(&x, &w, EPS).unwrap()).unwrap();
                let got = k.stage.norm(&x, &w).unwrap();
                same(&format!("norm {width}, round {round}.{seed}"), &got, &want);
            }
        }
    }
}

/// `kv` is norm, RoPE and act-quant of the block's rows behind the ring's, cast to f32.
#[test]
fn kv_matches_composed() {
    let _gpu = leo_mlx::test::gpu_lock();
    let (k, fp8) = (kernels(), Fp8Act::new().unwrap());
    let mut rng = Rng(0xd5a6_0002);
    for (round, (rows, ring)) in [
        (1, 128),
        (1, 128),
        (1, 128),
        (1, 128),
        (1, 128),
        (1, 128),
        (1, 128),
        (1, 128),
        (1, 128),
        (1, 1),
        (5, 128),
        (5, 37),
        (3, 60),
    ]
    .into_iter()
    .enumerate()
    {
        for seed in 0..4 {
            let x = edge_rows(&mut rng, round, &[1, rows, D]);
            let ring = edge_rows(&mut rng, round, &[1, 1, ring, D]);
            let w = rand_bf16(&mut rng, &[D], 2.0);
            let (cos, sin) = rope(&mut rng, rows);
            let v = k
                .rope(&rms(&x, &w, EPS).unwrap(), &cos, &sin, false)
                .unwrap();
            let block = ops::expand_dims(&fp8.call(&v).unwrap(), &[1]).unwrap();
            let want = ops::concatenate(&[&ring, &block], 2).unwrap();
            let got = k.stage.kv(&x, &w, (&cos, &sin), &ring).unwrap();
            same(
                &format!("kv round {round}.{seed}"),
                &got,
                &ops::astype(&want, Dtype::F32).unwrap(),
            );
        }
    }
}

/// `rope_q` and `rope_o` are the census RoPE between MLX's casts, transpose, scale and the act-quant.
#[test]
fn ropes_match_composed() {
    let _gpu = leo_mlx::test::gpu_lock();
    let (k, fp8) = (kernels(), Fp8Act::new().unwrap());
    let mut rng = Rng(0xd5a6_0003);
    let scale = Array::from_slice(&[(D as f32).powf(-0.5)], &[]);
    let one = ops::reshape(&scale, &[1]).unwrap();
    for (round, rows) in [1, 1, 1, 2, 5].into_iter().enumerate() {
        let (cos, sin) = rope(&mut rng, rows);
        let x = edge_rows(&mut rng, round, &[1, rows, HEADS, D]);
        let q = ops::astype(&k.rope(&x, &cos, &sin, false).unwrap(), Dtype::F32).unwrap();
        same(
            &format!("rope_q round {round}"),
            &k.stage.rope_q(&x, (&cos, &sin), &one).unwrap(),
            &ops::multiply(&scale, &q).unwrap(),
        );
        // f32 values between bf16 ones: the edge rows moved by less than a bf16 step
        let x = ops::astype(
            &edge_rows(&mut rng, round, &[1, HEADS, rows, D]),
            Dtype::F32,
        )
        .unwrap();
        let near = rand_f32(&mut rng, &[1, HEADS, rows, D], 0.004);
        let x = ops::add(&x, &ops::multiply(&x, &near).unwrap()).unwrap();
        let o = ops::astype(&ops::transpose(&x, &[0, 2, 1, 3]).unwrap(), Dtype::BF16).unwrap();
        same(
            &format!("rope_o round {round}"),
            &k.stage.rope_o(&x, (&cos, &sin)).unwrap(),
            &fp8.call(&k.rope(&o, &cos, &sin, true).unwrap()).unwrap(),
        );
    }
}

/// Scaled queries, MLX's matmuls and `probs` are MLX's SDPA with sinks on one key head. Keys that are unit vectors show
/// the probabilities themselves; an infinite query makes NaN scores, which count as probability 0.
#[test]
fn probs_match_the_sdpa() {
    let _gpu = leo_mlx::test::gpu_lock();
    let k = kernels();
    let mut rng = Rng(0xd5a6_0004);
    let scale = (D as f32).powf(-0.5);
    for (round, (rows, keys)) in [
        (1, 129),
        (1, 129),
        (1, 129),
        (1, 129),
        (1, 41),
        (5, 133),
        (2, 64),
    ]
    .into_iter()
    .enumerate()
    {
        let level = [1.0, 6.0, 60.0, 900.0, 6.0, 6.0, 30.0][round];
        for unit in [false, true] {
            let mut q = rng.uniforms((rows * HEADS * D) as usize, level);
            if round == 2 {
                q[5] = f32::INFINITY;
            }
            // as the draft lays the queries out: a transposed view of [1, K, H, D]
            let q = Array::from_slice(&q, &[1, rows, HEADS, D]);
            let q = ops::transpose(&q, &[0, 2, 1, 3]).unwrap();
            let kv = match unit {
                false => rand_f32(&mut rng, &[1, 1, keys, D], 1.0),
                true => {
                    let mut v = vec![0f32; (keys * D) as usize];
                    for i in 0..keys {
                        v[(i * D + i) as usize] = 1.0;
                    }
                    Array::from_slice(&v, &[1, 1, keys, D])
                }
            };
            let sink = rand_f32(&mut rng, &[HEADS], level);
            let want = ops::scaled_dot_product_attention(&q, &kv, &kv, scale, Some(&sink)).unwrap();
            let q = ops::multiply(&Array::from_slice(&[scale], &[]), &q).unwrap();
            let q = ops::reshape(&q, &[1, 1, HEADS, rows, D]).unwrap();
            let kv = ops::expand_dims(&kv, &[2]).unwrap();
            let kt = ops::transpose(&kv, &[0, 1, 2, 4, 3]).unwrap();
            let p = k
                .stage
                .probs(&ops::matmul(&q, &kt).unwrap(), &sink)
                .unwrap();
            let got = ops::flatten(&ops::matmul(&p, &kv).unwrap(), 1, 2).unwrap();
            same(&format!("probs round {round}, unit {unit}"), &got, &want);
        }
    }
}

/// Whether each pair has the same bits.
fn all_same(pairs: &[(Array, Array)]) -> Vec<bool> {
    let same = |(a, b): &(Array, Array)| {
        assert_eq!((a.shape(), a.dtype()), (b.shape(), b.dtype()));
        let bits = |x: &Array| ops::view(x, Dtype::U32).unwrap();
        let axes: Vec<i32> = (0..a.shape().len() as i32).collect();
        ops::all(&ops::equal(&bits(a), &bits(b)).unwrap(), &axes, false).unwrap()
    };
    let same: Vec<Array> = pairs.iter().map(same).collect();
    let all = ops::stack(&same.iter().collect::<Vec<_>>(), 0).unwrap();
    let all = ops::astype(&all, Dtype::I32)
        .unwrap()
        .to_vec::<i32>()
        .unwrap();
    all.into_iter().map(|v| v == 1).collect()
}

/// `kv` and `probs` read the ring's rows, the keys and the block's rows from their inputs' shapes: at every ring length
/// a window takes while it fills and every depth, the keys are the ring's and the block's rows, and the probabilities
/// MLX's softmax behind the sink.
#[test]
fn every_ring_length_and_depth() {
    const RING: i32 = 128;
    let _gpu = leo_mlx::test::gpu_lock();
    let (k, fp8) = (kernels(), Fp8Act::new().unwrap());
    let mut rng = Rng(0xd5a6_000b);
    let ring = rand_bf16(&mut rng, &[1, 1, RING, D], 2.0);
    let w = rand_bf16(&mut rng, &[D], 2.0);
    let sink = rand_f32(&mut rng, &[HEADS], 3.0);
    let columns = ops::reshape(&sink, &[1, 1, HEADS, 1, 1]).unwrap();
    for depth in 1..=5 {
        let x = rand_bf16(&mut rng, &[1, depth, D], 2.0);
        let (cos, sin) = rope(&mut rng, depth);
        let v = k
            .rope(&rms(&x, &w, EPS).unwrap(), &cos, &sin, false)
            .unwrap();
        let block = ops::expand_dims(&fp8.call(&v).unwrap(), &[1]).unwrap();
        let sinks = ops::broadcast_to(&columns, &[1, 1, HEADS, depth, 1]).unwrap();
        let (mut keys, mut probs) = (Vec::new(), Vec::new());
        for s in 1..=RING {
            let held = ops::slice(&ring, &[0; 4], &[1, 1, s, D], &[1; 4]).unwrap();
            let want = ops::concatenate(&[&held, &block], 2).unwrap();
            keys.push((
                k.stage.kv(&x, &w, (&cos, &sin), &held).unwrap(),
                ops::astype(&want, Dtype::F32).unwrap(),
            ));
            let n = s + depth;
            let scores = rand_f32(&mut rng, &[1, 1, HEADS, depth, n], 6.0);
            let row = ops::concatenate(&[&sinks, &scores], -1).unwrap();
            let p = ops::softmax(&row, &[-1], true).unwrap();
            let behind = ops::slice(&p, &[0, 0, 0, 0, 1], &[1, 1, HEADS, depth, n + 1], &[1; 5]);
            probs.push((k.stage.probs(&scores, &sink).unwrap(), behind.unwrap()));
        }
        for (what, pairs) in [("keys", keys), ("probabilities", probs)] {
            let differ: Vec<usize> = (1..)
                .zip(all_same(&pairs))
                .filter(|(_, same)| !same)
                .map(|(s, _)| s)
                .collect();
            assert!(
                differ.is_empty(),
                "depth {depth}: {what} differ at ring lengths {differ:?}"
            );
        }
    }
}

/// `last` is `head::final_norm` in f32.
#[test]
fn last_matches_final_norm() {
    let _gpu = leo_mlx::test::gpu_lock();
    let k = kernels();
    let mut rng = Rng(0xd5a6_0007);
    for (round, rows) in [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 5, 40]
        .into_iter()
        .enumerate()
    {
        // the four streams of a row are of different kinds, except in the first rounds
        let h = edge_rows(&mut rng, round, &[rows, 4, 5120]);
        let h = match round {
            0..4 => rand_bf16(&mut rng, &[rows, 4, 5120], 10f32.powi(round as i32)),
            _ => h,
        };
        let pre = rand_f32(&mut rng, &[rows, 4], 1.0);
        let w = rand_bf16(&mut rng, &[5120], 2.0);
        let h4 = ops::expand_dims(&h, &[0]).unwrap();
        let want =
            crate::head::final_norm(&h4, &ops::expand_dims(&pre, &[0]).unwrap(), &w, EPS).unwrap();
        let h = ops::reshape(&h, &[rows, 4 * 5120]).unwrap();
        let got = k.stage.last(&h, &pre, &w).unwrap();
        same(
            &format!("last, round {round}"),
            &got,
            &ops::astype(&want, Dtype::F32).unwrap(),
        );
    }
}

/// A verify block's last norm, [R, 4, 5120] for R = 1 to 6, with the checkpoint's epsilon: `head::final_norm` in f32. The
/// draft's kernel set is built with another one in these tests, which gives other values: a mix-up would show.
#[test]
fn last_matches_the_verifys_norm() {
    const TARGET_EPS: f32 = 1e-20;
    let _gpu = leo_mlx::test::gpu_lock();
    let (last, draft) = (LastKernel::new(TARGET_EPS).unwrap(), kernels().stage);
    let mut rng = Rng(0xd5a6_000a);
    for rows in 1..=6 {
        for round in 0..13 {
            // levels 0.01 to 10, then streams of different kinds
            let shape = [rows, 4, 5120];
            let h = match round {
                0..4 => rand_bf16(&mut rng, &shape, 10f32.powi(round as i32 - 2)),
                _ => edge_rows(&mut rng, round, &shape),
            };
            let pre = rand_f32(&mut rng, &[rows, 4], 1.0);
            let w = rand_bf16(&mut rng, &[5120], 2.0);
            let want = crate::head::final_norm(&h, &pre, &w, TARGET_EPS).unwrap();
            let want = ops::astype(&want, Dtype::F32).unwrap();
            let want = ops::reshape(&want, &[1, rows, 5120]).unwrap();
            let h = ops::reshape(&h, &[rows, 4 * 5120]).unwrap();
            let got = last.call(&h, &pre, &w).unwrap();
            same(&format!("R {rows}, round {round}"), &got, &want);
            if round == 0 {
                let other = draft.last(&h, &pre, &w).unwrap();
                let differing = compare(&other, &want).differing;
                assert!(differing > 0, "R {rows}: the epsilon does not show");
            }
        }
    }
}

/// `last` at every row count of a verify, with the epsilon of the target and of the draft, on rows whose streams hold
/// zeros of either sign, subnormal, huge and infinite values and NaNs: `head::final_norm` of all rows, whose values are
/// bf16 ones.
#[test]
fn last_matches_final_norm_at_every_row_count() {
    let _gpu = leo_mlx::test::gpu_lock();
    let mut rng = Rng(0xd5a6_000c);
    let edges = [
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        3e38,
        1e-40,
        -0.0,
    ];
    for eps in [EPS, 1e-20] {
        let last = LastKernel::new(eps).unwrap();
        let w = rand_bf16(&mut rng, &[5120], 2.0);
        for rows in 1..=32 {
            let mut h: Vec<f32> = (0..4 * rows)
                .flat_map(|r| edge_row(&mut rng, r + rows, 5120))
                .collect();
            // in every third row one value of a stream at an edge
            for r in (rows % 3..rows).step_by(3) {
                h[(4 * r + r % 4) * 5120 + 17 * r] = edges[(r + rows) / 3 % edges.len()];
            }
            let r = rows as i32;
            let h = bf16_array(&h, &[r, 4, 5120]);
            let pre = rand_f32(&mut rng, &[r, 4], 1.0);
            let want = crate::head::final_norm(&h, &pre, &w, eps).unwrap();
            let want = ops::reshape(&ops::astype(&want, Dtype::F32).unwrap(), &[1, r, 5120]);
            let h = ops::reshape(&h, &[r, 4 * 5120]).unwrap();
            let got = last.call(&h, &pre, &w).unwrap();
            same(&format!("{rows} rows, epsilon {eps}"), &got, &want.unwrap());
            let narrow = ops::astype(&got, Dtype::BF16).unwrap();
            let back = ops::astype(&narrow, Dtype::F32).unwrap();
            same(&format!("{rows} rows through bf16"), &back, &got);
        }
    }
}

/// On the two rows a verify hands over (the weights a view of the last mix's output) the norm is one dispatch, MLX's chain
/// 15.
#[test]
fn last_is_one_dispatch() {
    use leo_mlx_sys::tp;
    let _gpu = leo_mlx::test::gpu_lock();
    let last = LastKernel::new(EPS).unwrap();
    let mut rng = Rng(0xd5a6_000b);
    let h = rand_bf16(&mut rng, &[2, 4 * 5120], 1.0);
    let coef = rand_f32(&mut rng, &[2 * 24], 1.0);
    let w = rand_bf16(&mut rng, &[5120], 2.0);
    leo_mlx::eval(&[&h, &coef, &w]).unwrap();
    let run = || {
        let pre = ops::slice(&coef, &[0], &[8], &[1]).unwrap();
        let pre = ops::reshape(&pre, &[2, 4]).unwrap();
        leo_mlx::eval(&[&last.call(&h, &pre, &w).unwrap()]).unwrap();
    };
    let trace = tempfile::NamedTempFile::new().unwrap();
    tp::timeline_start(trace.path().to_str().unwrap(), 10_000).unwrap();
    let start = tp::timeline_now_ns();
    run();
    let between = tp::timeline_now_ns();
    with_composed(run);
    leo_mlx::synchronize().unwrap();
    tp::timeline_flush();
    let (mut fused, mut separate) = (0, 0);
    for line in std::fs::read_to_string(trace.path()).unwrap().lines() {
        let row: serde_json::Value = serde_json::from_str(line).unwrap();
        let ns = row["start_ns"].as_u64().unwrap_or_default();
        if row["name"] == "gpu_dispatch" && ns >= start {
            *(if ns < between {
                &mut fused
            } else {
                &mut separate
            }) += 1;
        }
    }
    assert_eq!((fused, separate), (1, 15));
}

/// `markov` is the head kernel on the previous token's embedding row, added to the logits.
#[test]
fn markov_matches_the_head() {
    const VOCAB: i32 = 129_280;
    let _gpu = leo_mlx::test::gpu_lock();
    let k = kernels();
    let mut rng = Rng(0xd5a6_0008);
    let e = rand_bf16(&mut rng, &[4096, 256], 2.0);
    let w = rand_bf16(&mut rng, &[VOCAB, 256], 0.05);
    for (previous, level) in [(0u32, 8.0), (4095, 0.01), (1234, 1e6), (77, 30.0)] {
        let logits = rand_f32(&mut rng, &[1, VOCAB], level);
        let previous = Array::from_slice(&[previous], &[1]);
        let bias = k.head(&ops::take(&e, &previous, 0).unwrap(), &w).unwrap();
        same(
            &format!("markov, level {level}"),
            &k.stage.markov(&logits, &previous, &e, &w).unwrap(),
            &ops::add(&logits, &bias).unwrap(),
        );
    }
}

/// `confidence` is the dot product, in f64 up to f32 rounding, of its weight with the mixed row (`last`'s mix) and the
/// token's embedding; a row's bits do not depend on the rows beside it, nor on how its token is given.
#[test]
fn confidence_is_the_dot_product() {
    let _gpu = leo_mlx::test::gpu_lock();
    let k = kernels();
    let mut rng = Rng(0xd5a6_000a);
    let (rows, dim, rank) = (5, 5120, 256);
    let h = rand_bf16(&mut rng, &[rows, 4, dim], 3.0);
    let pre = rand_f32(&mut rng, &[rows, 4], 1.0);
    let e = rand_bf16(&mut rng, &[512, rank], 2.0);
    let w = rand_bf16(&mut rng, &[1, dim + rank], 0.05);
    let tokens = [511u32, 0, 77, 77, 300];
    let previous = Array::from_slice(&tokens, &[rows]);
    let got = k.stage.confidence((&h, &pre), None, &previous, &e, &w);
    let got = got.unwrap().to_vec::<f32>().unwrap();

    let host = |a: &Array| {
        let f = ops::astype(a, Dtype::F32).unwrap();
        ops::contiguous(&f).unwrap().to_vec::<f32>().unwrap()
    };
    let mixed = ops::multiply(
        &ops::astype(&h, Dtype::F32).unwrap(),
        &ops::expand_dims(&pre, &[-1]).unwrap(),
    );
    let mixed = ops::sum(&mixed.unwrap(), &[-2], false).unwrap();
    let mixed = host(&ops::astype(&mixed, Dtype::BF16).unwrap());
    let (e, weights) = (host(&e), host(&w));
    for (r, &t) in tokens.iter().enumerate() {
        let x = mixed[r * dim as usize..(r + 1) * dim as usize].iter();
        let x = x.chain(&e[t as usize * rank as usize..(t as usize + 1) * rank as usize]);
        let terms = x.zip(&weights).map(|(x, w)| f64::from(*x) * f64::from(*w));
        let (sum, size) = terms.fold((0.0, 0.0), |(s, a), t| (s + t, a + t.abs()));
        let off = (f64::from(got[r]) - sum).abs();
        assert!(off < 1e-6 * size, "row {r}: {} {sum} of {size}", got[r]);
    }

    // behind an anchor: the row's token is the one before it
    let anchor = Array::from_slice(&tokens[..1], &[1]);
    let drafts = [&tokens[1..], &[9]].concat();
    let drafts = Array::from_slice(&drafts, &[rows]);
    let e = &rand_bf16(&mut Rng(0xd5a6_000b), &[512, rank], 2.0);
    let all = (k.stage.confidence((&h, &pre), None, &previous, e, &w)).unwrap();
    let live = k
        .stage
        .confidence((&h, &pre), Some(&anchor), &drafts, e, &w);
    same("behind an anchor", &live.unwrap(), &all);
    for r in 0..rows {
        let row = |a: &Array| ops::take(a, &Array::from_slice(&[r], &[1]), 0).unwrap();
        let alone = k
            .stage
            .confidence((&row(&h), &row(&pre)), None, &row(&previous), e, &w);
        same("a row alone", &alone.unwrap(), &row(&all));
    }
}

/// `TapKernel` is the concatenation of the residuals' bf16 means over their streams.
#[test]
fn taps_match_the_means() {
    const DIM: i32 = 5120;
    let _gpu = leo_mlx::test::gpu_lock();
    let k = TapKernel::new().unwrap();
    let mut rng = Rng(0xd5a6_0009);
    for round in 0..18 {
        // a verify block's rows, and a batched trunk's
        let r = [1, 2, 3, 4, 5, 6, 12, 32, 17][round % 9];
        // even rounds: streams of one scale, whose sums round at every step; odd ones: a row's streams of four kinds
        let h: Vec<Array> = (0..3)
            .map(|t| match round % 2 {
                0 => {
                    let level = 10f32.powi(round as i32 / 2 - 4);
                    let x = rand_bf16(&mut rng, &[r * 4, DIM], level);
                    ops::reshape(&x, &[r, 4 * DIM]).unwrap()
                }
                _ => {
                    let x = edge_rows(&mut rng, round + t, &[r, 4, DIM]);
                    ops::reshape(&x, &[r, 4 * DIM]).unwrap()
                }
            })
            .collect();
        let means: Vec<Array> = h
            .iter()
            .map(|h| {
                let h4 = ops::reshape(h, &[1, r, 4, DIM]).unwrap();
                ops::mean(&h4, &[2], false).unwrap()
            })
            .collect();
        let want = ops::concatenate(&means.iter().collect::<Vec<_>>(), -1).unwrap();
        let got = k.call(&h, 4).unwrap();
        same(&format!("taps, round {round}"), &got, &want);
    }
}

/// `wo_a` on the test draft's weights, all stages and both ranks' halves: MLX's one-row bf16 einsum and its act-quant.
/// Those round to bf16 and then to fp8, which hides most differences, so the kernel's f32 sums (its own source, cut
/// where they are complete) are also MLX's f32 einsum's, whose gemv is the same template with the same accumulator.
/// Lanes added in the opposite order must differ there.
#[test]
fn wo_a_matches_the_einsum() {
    use leo_weights::WeightSource;
    const GROUPS: i32 = 4;
    const SHUFFLES: &str = "for (ushort off = 16; off > 0; off >>= 1)";
    let _gpu = leo_mlx::test::gpu_lock();
    let (k, fp8) = (kernels(), Fp8Act::new().unwrap());
    let sums = |order: &str| {
        let (sums, _) = WO_A.source.1.split_once("if (lane == 0)").unwrap();
        assert!(sums.contains(SHUFFLES));
        let source = sums
            .replace(SHUFFLES, order)
            .replace("threadgroup float group[32];", "")
            + "if (lane == 0) for (uint r = 0; r < 4; ++r) y[row0 + r] = sum[r];";
        let header = WO_A.header.unwrap().1;
        let name = "leo_test_draft_woa_sums";
        MetalKernel::new(
            name,
            WO_A.inputs,
            WO_A.outputs,
            &source,
            header,
            true,
            false,
        )
        .unwrap()
    };
    let ours = sums(SHUFFLES);
    let reversed = sums("for (ushort off = 1; off <= 16; off <<= 1)");
    let weights = crate::fixtures::Weights::draft().unwrap();
    let mut rng = Rng(0xd5a6_000a);
    let mut reversed_differs = 0;
    for stage in 0..3 {
        let name = format!("language_model.mtp.{stage}.attn.wo_a.weight");
        let whole = weights.get(&name).unwrap();
        let (n, width) = (whole.shape()[0] / 2, whole.shape()[1]);
        for rank in 0..2 {
            let part = ops::slice(&whole, &[rank * n, 0], &[(rank + 1) * n, width], &[1, 1]);
            let wo_a = ops::contiguous(&part.unwrap()).unwrap();
            let mx = crate::load::woa_mxfp8(&wo_a).unwrap();
            let mx = Mx {
                weight: mx.weight,
                scales: mx.scales,
            };
            let grouped = ops::reshape(&wo_a, &[GROUPS, n / GROUPS, width]).unwrap();
            for round in 0..9 {
                // the act-quantized heads; every other round all of one kind of row
                let x = match round % 2 {
                    0 => rand_bf16(
                        &mut rng,
                        &[1, 1, HEADS, D],
                        10f32.powi(round as i32 / 2 - 2),
                    ),
                    _ => edge_rows(&mut rng, round, &[1, 1, HEADS, D]),
                };
                let x = fp8.call(&x).unwrap();
                let einsum = |dt: Dtype| {
                    let x = ops::reshape(&x, &[1, 1, GROUPS, width]).unwrap();
                    let (x, w) = (ops::astype(&x, dt), ops::astype(&grouped, dt));
                    let y = ops::einsum("bsgd,grd->bsgr", &[&x.unwrap(), &w.unwrap()]);
                    ops::reshape(&y.unwrap(), &[1, 1, n]).unwrap()
                };
                let what = format!("wo_a, stage {stage}, rank {rank}, round {round}");
                let got = k.stage.wo_a(&x, &mx, GROUPS).unwrap();
                same(&what, &got, &fp8.call(&einsum(Dtype::BF16)).unwrap());

                let spec = Spec {
                    inputs: vec![
                        (vec![1, 1, HEADS, D], Dtype::BF16),
                        (vec![n, width / 4], Dtype::U32),
                        (vec![n, width / 32], Dtype::U8),
                    ],
                    template: int_template([("R", n / GROUPS), ("K", width)]),
                    grid: [threads(n / 32 * 256).unwrap(), 1, 1],
                    threadgroup: [256, 1, 1],
                    outputs: vec![(vec![1, 1, n], Dtype::F32)],
                };
                let run = |kernel: &MetalKernel| {
                    let y = spec.call(kernel, &[&x, &mx.weight, &mx.scales]).unwrap();
                    only(kernel, y).unwrap()
                };
                let want = einsum(Dtype::F32);
                same(&format!("{what}, f32 sums"), &run(&ours), &want);
                let other = run(&reversed);
                leo_mlx::eval(&[&other, &want]).unwrap();
                reversed_differs += compare(&other, &want).differing;
            }
        }
    }
    assert!(
        reversed_differs > 0,
        "no input shows the order of the lanes"
    );
}

/// `wo_a` takes rows shorter than 16 values per output of a group only: MLX's gemv sums longer ones in another order.
#[test]
fn wo_a_refuses_rows_that_mlx_splits() {
    const GROUPS: i32 = 4;
    const K: i32 = 512;
    let _gpu = leo_mlx::test::gpu_lock();
    let k = kernels();
    let x = ops::zeros(&[1, 1, GROUPS, K], Dtype::BF16).unwrap();
    let call = |rows: i32| {
        let n = GROUPS * rows;
        let w = Mx {
            weight: ops::zeros(&[n, K / 4], Dtype::U32).unwrap(),
            scales: ops::zeros(&[n, K / 32], Dtype::U8).unwrap(),
        };
        k.stage.wo_a(&x, &w, GROUPS)
    };
    call(64).unwrap();
    let e = call(32).unwrap_err().to_string();
    assert!(e.contains("draft wo_a [128, 512]"), "{e}");
}

/// The kernels for a few rows take 2 to 5 of them: MLX and oMLX add other counts in other orders.
#[test]
fn other_row_counts_are_refused() {
    const GROUPS: i32 = 4;
    const K: i32 = 1024;
    let _gpu = leo_mlx::test::gpu_lock();
    let k = kernels();
    let n = GROUPS * 32;
    let w = Mx {
        weight: ops::zeros(&[n, K / 4], Dtype::U32).unwrap(),
        scales: ops::zeros(&[n, K / 32], Dtype::U8).unwrap(),
    };
    for rows in 1..=6 {
        let x = ops::zeros(&[1, rows, K], Dtype::F32).unwrap();
        let heads = ops::zeros(&[1, rows, GROUPS, K], Dtype::BF16).unwrap();
        let pair = k.stage.pair_rows(&x, &w, &w);
        let wo_a = k.stage.wo_a_rows(&heads, &w, GROUPS);
        if (2..=5).contains(&rows) {
            pair.unwrap();
            wo_a.unwrap();
        } else {
            let e = pair.unwrap_err().to_string();
            assert!(e.contains("draft pair of"), "{e}");
            let e = wo_a.unwrap_err().to_string();
            assert!(e.contains("draft wo_a input"), "{e}");
        }
    }
}

/// `pair_rows` is `Mxfp8Gemv::project` of each of a stage's two projections, at 2 to 5 rows on the test draft's weights.
/// bf16 hides most differences, so the f32 sums (the kernel's own source, stored before the rounding) are compared too:
/// with MLX's `quantized_matmul` in f32 at 2 and 3 rows, with `v41_mxfp8_gemv_rows` in f32 at 4 and 5. Two other orders must
/// differ there: a lane's own term after the one handed to it, and the lanes added in the opposite order.
#[test]
fn pair_rows_match_the_separate_calls() {
    use crate::kernels::prefill_ffn::{Mxfp8Gemv, mxfp8};
    use leo_weights::WeightSource;
    const ROUND: &str = "bfloat16_t(sum[v])";
    const TERMS: &str = "sum[v] += s * acc[v];\n        sum[v] += s1 * a1;";
    const SHUFFLES: &str = "for (ushort off = 8; off > 0; off >>= 1)";
    let _gpu = leo_mlx::test::gpu_lock();
    let (k, fp8, gemv) = (kernels(), Fp8Act::new().unwrap(), Mxfp8Gemv::new().unwrap());
    let sums = |name: &str, (from, to): (&str, &str)| {
        let (source, header) = (PAIR_ROWS.source.1, PAIR_ROWS.header.unwrap().1);
        assert!(source.contains(ROUND) && source.contains(from));
        let source = source.replace(ROUND, "sum[v]").replace(from, to);
        let (inputs, outputs) = (PAIR_ROWS.inputs, PAIR_ROWS.outputs);
        MetalKernel::new(name, inputs, outputs, &source, header, true, false).unwrap()
    };
    let ours = sums("leo_test_draft_pair_sums", (TERMS, TERMS));
    let swapped = "sum[v] += s1 * a1;\n        sum[v] += s * acc[v];";
    let reversed = "for (ushort off = 1; off <= 8; off <<= 1)";
    let others = [
        sums("leo_test_draft_pair_terms", (TERMS, swapped)),
        sums("leo_test_draft_pair_shuffles", (SHUFFLES, reversed)),
    ];
    let mut other_differs = [0; 2];
    let weights = crate::fixtures::Weights::draft().unwrap();
    let get = |stage: usize, name: &str| {
        let of = |part: &str| {
            let name = format!("language_model.mtp.{stage}.attn.{name}.{part}");
            weights.get(&name).unwrap()
        };
        let m = Mx {
            weight: of("weight"),
            scales: of("scales"),
        };
        check_pair_scales(&m).unwrap();
        m
    };
    let stages: Vec<[Mx; 2]> = (0..3).map(|s| [get(s, "wq_a"), get(s, "wkv")]).collect();
    let mut rng = Rng(0xd5a6_000c);
    for rows in 2..=5 {
        for round in 0..5 {
            // levels 0.01 to 1, then rows of different kinds: at 5 rows every one of them
            let x = match round {
                0..3 => rand_bf16(&mut rng, &[1, rows, 5120], 10f32.powi(round as i32 - 2)),
                _ => edge_rows(&mut rng, 5 * (round - 3), &[1, rows, 5120]),
            };
            let x = fp8.call(&x).unwrap();
            let wide = ops::astype(&x, Dtype::F32).unwrap();
            for (s, [wq_a, wkv]) in stages.iter().enumerate() {
                let what = format!("{rows} rows, round {round}, stage {s}");
                let (qa, kv) = k.stage.pair_rows(&wide, wq_a, wkv).unwrap();
                same(
                    &format!("{what}, wq_a"),
                    &qa,
                    &gemv.project(&x, wq_a).unwrap(),
                );
                same(
                    &format!("{what}, wkv"),
                    &kv,
                    &gemv.project(&x, wkv).unwrap(),
                );

                let mut spec = pair_rows_spec(&wide, wq_a, wkv).unwrap();
                for (_, dtype) in &mut spec.outputs {
                    *dtype = Dtype::F32;
                }
                let inputs = [&wide, &wq_a.weight, &wq_a.scales, &wkv.weight, &wkv.scales];
                let want = [wq_a, wkv].map(|m| match rows {
                    2 | 3 => ops::quantized_matmul(&wide, &mxfp8(m), true).unwrap(),
                    _ => gemv.rows_f32(&wide, m).unwrap(),
                });
                for (got, want) in spec.call(&ours, &inputs).unwrap().iter().zip(&want) {
                    same(&format!("{what}, f32 sums"), got, want);
                }
                // the control: once per row count, on the first stage
                if (round, s) == (1, 0) {
                    for (other, differs) in others.iter().zip(&mut other_differs) {
                        for (got, want) in spec.call(other, &inputs).unwrap().iter().zip(&want) {
                            leo_mlx::eval(&[got, want]).unwrap();
                            *differs += compare(got, want).differing;
                        }
                    }
                }
            }
        }
    }
    assert!(
        other_differs.iter().all(|n| *n > 0),
        "no input shows the order: {other_differs:?}"
    );
}

/// `wo_a_rows` is the act-quantized bf16 einsum of 2 to 5 rows, on every stage's weights in the test draft and both ranks'
/// halves. The act-quant hides most differences and the rounding to bf16 many, and MLX has no f32 product with these sums
/// here, so the sums (the kernel's own source, cut where they are complete) are compared as bf16 over 2 million outputs.
/// Among as many, two other orders must show: the lanes added in the opposite order, and every dot added to the lane's sum
/// directly.
#[test]
fn wo_a_rows_match_the_einsum() {
    use leo_weights::WeightSource;
    const GROUPS: i32 = 4;
    const SHUFFLES: &str = "for (ushort off = 16; off > 0; off >>= 1)";
    const DOT: &str = "acc[r][v] += dot(";
    let _gpu = leo_mlx::test::gpu_lock();
    let (k, fp8) = (kernels(), Fp8Act::new().unwrap());
    let sums = |name: &str, (from, to): (&str, &str)| {
        let (sums, _) = WO_A_ROWS.source.1.split_once("if (lane == 0)").unwrap();
        assert!(sums.contains(from));
        let source = sums
            .replace(from, to)
            .replace("threadgroup float group[NR * 32];", "")
            + "if (lane == 0) for (uint r = 0; r < 4; ++r) for (uint v = 0; v < uint(NR); ++v)
                   y[size_t(v) * (G * R) + row0 + r] = bfloat16_t(sum[r][v]);";
        let (inputs, outputs) = (WO_A_ROWS.inputs, WO_A_ROWS.outputs);
        let header = WO_A_ROWS.header.unwrap().1;
        MetalKernel::new(name, inputs, outputs, &source, header, true, false).unwrap()
    };
    let ours = sums("leo_test_draft_woa_rows_sums", (DOT, DOT));
    let reversed = "for (ushort off = 1; off <= 16; off <<= 1)";
    let others = [
        sums("leo_test_draft_woa_rows_shuffles", (SHUFFLES, reversed)),
        sums("leo_test_draft_woa_rows_level", (DOT, "sum[r][v] += dot(")),
    ];
    let weights = crate::fixtures::Weights::draft().unwrap();
    let mut rng = Rng(0xd5a6_000d);
    let (mut outputs, mut other_differs) = (0, [0; 2]);
    for stage in 0..3 {
        let name = format!("language_model.mtp.{stage}.attn.wo_a.weight");
        let whole = weights.get(&name).unwrap();
        let (n, width) = (whole.shape()[0] / 2, whole.shape()[1]);
        for rank in 0..2 {
            let part = ops::slice(&whole, &[rank * n, 0], &[(rank + 1) * n, width], &[1, 1]);
            let wo_a = ops::contiguous(&part.unwrap()).unwrap();
            let mx = crate::load::woa_mxfp8(&wo_a).unwrap();
            let mx = Mx {
                weight: mx.weight,
                scales: mx.scales,
            };
            let grouped = ops::reshape(&wo_a, &[GROUPS, n / GROUPS, width]).unwrap();
            for rows in 2..=5 {
                for round in 0..6 {
                    let shape = [1, rows, HEADS, D];
                    let x = match round {
                        0..4 => rand_bf16(&mut rng, &shape, 10f32.powi(round as i32 - 2)),
                        _ => edge_rows(&mut rng, round, &shape),
                    };
                    let x = fp8.call(&x).unwrap();
                    let heads = ops::reshape(&x, &[1, rows, GROUPS, width]).unwrap();
                    let want = ops::einsum("bsgd,grd->bsgr", &[&heads, &grouped]).unwrap();
                    let want = ops::reshape(&want, &[1, rows, n]).unwrap();
                    let what =
                        format!("wo_a, stage {stage}, rank {rank}, {rows} rows, round {round}");
                    let got = k.stage.wo_a_rows(&x, &mx, GROUPS).unwrap();
                    same(&what, &got, &fp8.call(&want).unwrap());

                    let spec = wo_a_rows_spec(&x, &mx, GROUPS).unwrap();
                    let run = |kernel: &MetalKernel| {
                        let y = spec.call(kernel, &[&x, &mx.weight, &mx.scales]).unwrap();
                        only(kernel, y).unwrap()
                    };
                    same(&format!("{what}, sums"), &run(&ours), &want);
                    outputs += rows * n;
                    for (other, differs) in others.iter().zip(&mut other_differs) {
                        let other = run(other);
                        leo_mlx::eval(&[&other, &want]).unwrap();
                        *differs += compare(&other, &want).differing;
                    }
                }
            }
        }
    }
    eprintln!("wo_a rows: {outputs} outputs; the other orders differ in {other_differs:?}");
    assert!(outputs > 2_000_000, "{outputs} outputs");
    assert!(
        other_differs.iter().all(|d| *d > 0),
        "no input shows the order: {other_differs:?}"
    );
}
