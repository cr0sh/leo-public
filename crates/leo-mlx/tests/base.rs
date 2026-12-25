//! Base ops, eval, kernels and the GPU lock, with exact expected values.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use half::{bf16, f16};
use leo_mlx::test::gpu_lock;
use leo_mlx::{Array, Dtype, Element, KernelCall, MetalKernel, TArg, async_eval, eval, ops};

fn roundtrip<T: Element + PartialEq + std::fmt::Debug>(v: &[T]) {
    let shape = [2, (v.len() / 2) as i32];
    let a = Array::from_slice(v, &shape);
    assert_eq!(a.shape(), shape);
    assert_eq!(a.dtype(), T::DTYPE);
    assert_eq!(a.to_vec::<T>().unwrap(), v);
}

#[test]
fn roundtrip_all_dtypes() {
    let _g = gpu_lock();
    roundtrip(&[true, false, false, true]);
    roundtrip(&[0u8, 1, 254, 255]);
    roundtrip(&[0u16, 1, 65534, 65535]);
    roundtrip(&[0u32, 1, u32::MAX - 1, u32::MAX]);
    roundtrip(&[i32::MIN, -1, 0, i32::MAX]);
    roundtrip(&[i64::MIN, -1, 0, i64::MAX]);
    roundtrip(&[
        f16::from_f32(-2.5),
        f16::MIN_POSITIVE,
        f16::MAX,
        f16::from_f32(0.1),
    ]);
    roundtrip(&[
        bf16::from_f32(-2.5),
        bf16::MIN_POSITIVE,
        bf16::MAX,
        bf16::from_f32(0.1),
    ]);
    roundtrip(&[-2.5f32, f32::MIN_POSITIVE, f32::MAX, 0.1]);

    let a = Array::from_slice(&[1.0f32, 2.0], &[2]);
    assert!(a.to_vec::<i32>().is_err());
    assert!(a.to_vec::<bf16>().is_err());
    let s = Array::from_slice::<f32>(&[7.0], &[]);
    assert_eq!(s.shape(), Vec::<i32>::new());
    assert_eq!(s.to_vec::<f32>().unwrap(), [7.0]);
}

// 65536^4 = 2^64 wraps to 0 elements, which an unchecked product would accept for an empty slice. Validation
// panics before any MLX call, so these take no gpu_lock.
#[test]
#[should_panic(expected = "overflows")]
fn from_slice_rejects_overflowing_shape() {
    Array::from_slice::<u8>(&[], &[65536; 4]);
}

#[test]
#[should_panic(expected = "negative dimension")]
fn from_slice_rejects_negative_dims() {
    Array::from_slice::<u8>(&[0; 4], &[-1, -4]);
}

fn f32s(a: &Array) -> Vec<f32> {
    a.to_vec::<f32>().unwrap()
}

/// `to_vec` reads an evaluated row-contiguous array in place (the shim's `array_to_bytes` adds no `contiguous()`
/// node, which would be queued behind the stream's pending work). Every layout reads the same bytes as its
/// `contiguous()` copy, and the expected row-major values.
#[test]
fn to_vec_matches_the_contiguous_copy() {
    let _g = gpu_lock();
    let v: Vec<i32> = (0..24).collect();
    let x = Array::from_slice(&v, &[4, 6]);
    eval(&[&x]).unwrap();
    // `a` is read first (a lazy `a` is still unevaluated then), its contiguous() copy after.
    let check = |name: &str, a: &Array, want: Vec<i32>| {
        let got = a.to_vec::<i32>().unwrap();
        let c = ops::contiguous(a).unwrap();
        eval(&[&c]).unwrap();
        assert_eq!(got, c.to_vec::<i32>().unwrap(), "{name}: vs contiguous");
        assert_eq!(got, want, "{name}: values");
    };
    let rows = |r: std::ops::Range<i32>, c: std::ops::Range<i32>| -> Vec<i32> {
        r.flat_map(|i| c.clone().map(move |j| i * 6 + j)).collect()
    };

    // rows 1..3: row-contiguous, non-zero offset (read in place)
    let s = ops::slice(&x, &[1, 0], &[3, 6], &[1, 1]).unwrap();
    eval(&[&s]).unwrap();
    check("row slice", &s, rows(1..3, 0..6));
    // columns 2..5 of rows 1..4: offset and strided (not row-contiguous)
    let s = ops::slice(&x, &[1, 2], &[4, 5], &[1, 1]).unwrap();
    eval(&[&s]).unwrap();
    check("column slice", &s, rows(1..4, 2..5));
    // transposed
    let t = ops::transpose(&x, &[1, 0]).unwrap();
    eval(&[&t]).unwrap();
    check(
        "transpose",
        &t,
        (0..6)
            .flat_map(|j| (0..4).map(move |i| i * 6 + j))
            .collect(),
    );
    // broadcast (zero stride)
    let r = ops::slice(&x, &[2, 0], &[3, 6], &[1, 1]).unwrap();
    let b = ops::broadcast_to(&r, &[3, 6]).unwrap();
    eval(&[&b]).unwrap();
    check("broadcast", &b, rows(2..3, 0..6).repeat(3));
    // not yet evaluated (to_vec evaluates it): row-contiguous and transposed
    let lazy = ops::add(&x, &Array::from_slice(&[100i32], &[1])).unwrap();
    check("lazy", &lazy, v.iter().map(|x| x + 100).collect());
    let lazy = ops::transpose(&ops::add(&x, &x).unwrap(), &[1, 0]).unwrap();
    check(
        "lazy transpose",
        &lazy,
        (0..6)
            .flat_map(|j| (0..4).map(move |i| 2 * (i * 6 + j)))
            .collect(),
    );
}

#[test]
fn shape_ops() {
    let _g = gpu_lock();
    let x = Array::from_slice(&(0..12).map(|i| i as f32).collect::<Vec<_>>(), &[12]);

    let r = ops::reshape(&x, &[3, 4]).unwrap();
    assert_eq!(r.shape(), [3, 4]);

    let s = ops::slice(&r, &[0, 1], &[3, 4], &[2, 2]).unwrap();
    assert_eq!(s.shape(), [2, 2]);
    assert_eq!(f32s(&s), [1.0, 3.0, 9.0, 11.0]);

    let u = Array::from_slice(&[-1.0f32, -2.0, -3.0, -4.0], &[2, 2]);
    let su = ops::slice_update(&r, &u, &[1, 0], &[3, 4], &[1, 2]).unwrap();
    assert_eq!(
        f32s(&su),
        [
            0.0, 1.0, 2.0, 3.0, -1.0, 5.0, -2.0, 7.0, -3.0, 9.0, -4.0, 11.0
        ]
    );
    // MLX arrays are immutable: the source is unchanged.
    assert_eq!(f32s(&r), (0..12).map(|i| i as f32).collect::<Vec<_>>());

    let a = Array::from_slice(&[1i32, 2, 3, 4], &[2, 2]);
    let b = Array::from_slice(&[5i32, 6], &[1, 2]);
    let c0 = ops::concatenate(&[&a, &b], 0).unwrap();
    assert_eq!(c0.shape(), [3, 2]);
    assert_eq!(c0.to_vec::<i32>().unwrap(), [1, 2, 3, 4, 5, 6]);
    let bt = Array::from_slice(&[5i32, 6], &[2, 1]);
    let c1 = ops::concatenate(&[&a, &bt], 1).unwrap();
    assert_eq!(c1.shape(), [2, 3]);
    assert_eq!(c1.to_vec::<i32>().unwrap(), [1, 2, 5, 3, 4, 6]);

    let z = ops::zeros(&[2, 3], Dtype::BF16).unwrap();
    assert_eq!(z.shape(), [2, 3]);
    assert_eq!(z.dtype(), Dtype::BF16);
    assert_eq!(z.to_vec::<bf16>().unwrap(), [bf16::ZERO; 6]);
}

#[test]
fn astype_and_take() {
    let _g = gpu_lock();
    let v = [1.0f32, -2.5, 0.0, 256.0, 0.125, -65536.0];
    let x = Array::from_slice(&v, &[6]);
    let b = ops::astype(&x, Dtype::BF16).unwrap();
    assert_eq!(b.dtype(), Dtype::BF16);
    assert_eq!(b.to_vec::<bf16>().unwrap(), v.map(bf16::from_f32));
    assert_eq!(f32s(&ops::astype(&b, Dtype::F32).unwrap()), v);

    let t = Array::from_slice(&[10i32, 11, 20, 21, 30, 31], &[3, 2]);
    let i = Array::from_slice(&[2i32, 0, 2], &[3]);
    let r = ops::take(&t, &i, 0).unwrap();
    assert_eq!(r.shape(), [3, 2]);
    assert_eq!(r.to_vec::<i32>().unwrap(), [30, 31, 10, 11, 30, 31]);
    let iu = Array::from_slice(&[1u32], &[1]);
    assert_eq!(
        ops::take(&t, &iu, 0).unwrap().to_vec::<i32>().unwrap(),
        [20, 21]
    );
}

#[test]
fn arithmetic() {
    let _g = gpu_lock();
    let a = [1.5f32, -2.0, 3.25, 100.0];
    let b = [0.5f32, 4.0, -1.25, 0.5];
    let (xa, xb) = (Array::from_slice(&a, &[4]), Array::from_slice(&b, &[4]));
    assert_eq!(f32s(&ops::add(&xa, &xb).unwrap()), [2.0, 2.0, 2.0, 100.5]);
    assert_eq!(
        f32s(&ops::multiply(&xa, &xb).unwrap()),
        [0.75, -8.0, -4.0625, 50.0]
    );

    let ba = Array::from_slice(&a.map(bf16::from_f32), &[4]);
    let bb = Array::from_slice(&b.map(bf16::from_f32), &[4]);
    let sum = ops::add(&ba, &bb).unwrap();
    assert_eq!(sum.dtype(), Dtype::BF16);
    assert_eq!(
        sum.to_vec::<bf16>().unwrap(),
        [2.0f32, 2.0, 2.0, 100.5].map(bf16::from_f32)
    );
    let prod = ops::multiply(&ba, &bb).unwrap();
    assert_eq!(
        prod.to_vec::<bf16>().unwrap(),
        [0.75f32, -8.0, -4.0625, 50.0].map(bf16::from_f32)
    );
}

#[test]
fn reductions() {
    let _g = gpu_lock();
    let x = Array::from_slice(&[1.0f32, 9.0, 3.0, 7.0, 2.0, 5.0], &[2, 3]);
    let am = ops::argmax(&x, 1, false).unwrap();
    assert_eq!(am.shape(), [2]);
    assert_eq!(am.to_vec::<u32>().unwrap(), [1, 0]);
    assert_eq!(ops::argmax(&x, 0, true).unwrap().shape(), [1, 3]);

    let one = Array::from_slice(&[3.75f32], &[1]);
    assert_eq!(f32s(&ops::logsumexp(&one, 0, false).unwrap()), [3.75]);
    let two = Array::from_slice(&[0.0f32, 0.0], &[2]);
    let l = f32s(&ops::logsumexp(&two, 0, false).unwrap())[0];
    let ln2 = std::f32::consts::LN_2;
    assert!(l.to_bits().abs_diff(ln2.to_bits()) <= 1, "{l} vs {ln2}");
}

#[test]
fn eval_and_async_eval() {
    let _g = gpu_lock();
    let x = Array::from_slice(&[1.0f32, -2.0, 0.5], &[3]);
    let y = ops::add(&x, &x).unwrap();
    async_eval(&[&y]).unwrap();
    eval(&[&y]).unwrap();
    assert_eq!(f32s(&y), [2.0, -4.0, 1.0]);
    let c = y.clone();
    assert_eq!(format!("{c:?}"), "Array { shape: [3], dtype: F32 }");
    assert_eq!(f32s(&c), [2.0, -4.0, 1.0]);
}

#[test]
fn errors_are_results() {
    let _g = gpu_lock();
    let x = Array::from_slice(&[1.0f32, 2.0, 3.0], &[3]);
    let e = ops::reshape(&x, &[2, 2]).unwrap_err();
    assert!(e.to_string().contains("reshape"), "{e}");
    let b = Array::from_slice(&[1.0f32, 2.0], &[2]);
    assert!(ops::add(&x, &b).is_err());
    // The process survives and MLX still works.
    assert_eq!(f32s(&ops::reshape(&x, &[3, 1]).unwrap()), [1.0, 2.0, 3.0]);
}

#[test]
fn metal_kernel_bf16_add_one() {
    let _g = gpu_lock();
    let k = MetalKernel::new(
        "leo_add_one",
        &["inp"],
        &["out"],
        "uint i = thread_position_in_grid.x; out[i] = inp[i] + T(1);",
        "",
        true,
        false,
    )
    .unwrap();
    assert_eq!(k.name(), "leo_add_one");
    assert_eq!(k.inputs(), ["inp"]);
    assert_eq!(k.outputs(), ["out"]);
    // 64 values whose x + 1 is exact in bf16.
    let mut v: Vec<f32> = (-8..=8).map(|i| i as f32).collect();
    v.extend([
        0.5, -0.5, 2.5, 127.0, -3.25, 1.5, -1.5, 0.25, -0.75, 6.5, -6.5, 15.0, -15.0, 31.0, 63.0,
    ]);
    v.extend((0..32).map(|i| (i as f32) * 0.5 - 8.25));
    assert_eq!(v.len(), 64);
    let x: Vec<bf16> = v.iter().map(|&f| bf16::from_f32(f)).collect();
    let n = x.len() as u32;
    let input = Array::from_slice(&x, &[n as i32]);
    let out = k
        .call(&KernelCall {
            inputs: &[&input],
            template: &[("T", TArg::Dtype(Dtype::BF16))],
            grid: [n, 1, 1],
            threadgroup: [32, 1, 1],
            out_shapes: &[&[n as i32]],
            out_dtypes: &[Dtype::BF16],
            init_value: None,
        })
        .unwrap();
    assert_eq!(out.len(), 1);
    let got: Vec<u16> = out[0]
        .to_vec::<bf16>()
        .unwrap()
        .iter()
        .map(|b| b.to_bits())
        .collect();
    let want: Vec<u16> = x
        .iter()
        .map(|b| bf16::from_f32(b.to_f32() + 1.0).to_bits())
        .collect();
    assert_eq!(got, want);
}

#[test]
fn metal_kernel_two_outputs_init() {
    let _g = gpu_lock();
    // Only even threads write; odd elements keep the init value.
    let src = "uint i = thread_position_in_grid.x;\n\
               if (i % 2 == 0) { a[i] = x[i] * float(M); b[i] = int(x[i]) + M; }";
    let k = MetalKernel::new("leo_two_out", &["x"], &["a", "b"], src, "", true, false).unwrap();
    let x = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[4]);
    let out = k
        .call(&KernelCall {
            inputs: &[&x],
            template: &[("M", TArg::Int(3))],
            grid: [4, 1, 1],
            threadgroup: [4, 1, 1],
            out_shapes: &[&[4], &[2, 2]],
            out_dtypes: &[Dtype::F32, Dtype::I32],
            init_value: Some(0.0),
        })
        .unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(f32s(&out[0]), [3.0, 0.0, 9.0, 0.0]);
    assert_eq!(out[1].shape(), [2, 2]);
    assert_eq!(out[1].to_vec::<i32>().unwrap(), [4, 0, 6, 0]);

    let bad = KernelCall {
        inputs: &[&x],
        template: &[("M", TArg::Int(3))],
        grid: [4, 1, 1],
        threadgroup: [4, 1, 1],
        out_shapes: &[&[4]],
        out_dtypes: &[Dtype::F32],
        init_value: None,
    };
    assert!(k.call(&bad).is_err());
}

/// A second turn waits for the first to end. Then the routine check, which gives a process one turn, refuses it.
#[test]
fn gpu_lock_excludes() {
    let first = gpu_lock();
    let released = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let r = released.clone();
    let t = std::thread::spawn(move || {
        let second = std::panic::catch_unwind(gpu_lock);
        tx.send((r.load(Ordering::SeqCst), second.is_ok())).unwrap();
    });
    assert!(
        rx.recv_timeout(Duration::from_millis(300)).is_err(),
        "second lock did not block"
    );
    released.store(true, Ordering::SeqCst);
    drop(first);
    // The lock is machine-wide: other worktrees' GPU tests may take it before this thread does, so the wait
    // is generous; the exclusion itself is the 300 ms check above.
    let in_check = leo_lock::test_gpu::check_context_lock().is_some();
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(900)).unwrap(),
        (true, !in_check)
    );
    t.join().unwrap();
}

/// A chain of `n`×`n` f32 matmuls, built (not evaluated).
fn matmul_chain(n: i32, links: usize) -> Array {
    let w = Array::from_slice(&vec![1.0f32 / n as f32; (n * n) as usize], &[n, n]);
    let mut x = w.clone();
    for _ in 0..links {
        x = ops::matmul(&x, &w).unwrap();
    }
    x
}

/// `synchronize` drains the queues: arrays scheduled with `async_eval` on the GPU stream and on the CPU stream
/// (where MLX's distributed collectives run) are available once it returns, without another eval.
#[test]
fn synchronize_waits_for_queued_work() {
    let _g = gpu_lock();
    // GPU: long enough (~3 TFLOP) that it is still running right after async_eval.
    let gpu = matmul_chain(4096, 24);
    async_eval(&[&gpu]).unwrap();
    assert!(!gpu.is_available(), "the chain finished before synchronize");
    leo_mlx::synchronize().unwrap();
    assert!(gpu.is_available());
    // CPU stream.
    let cpu = {
        let _cpu = leo_mlx_sys::ops_ext::stream_enter(false).unwrap();
        matmul_chain(512, 8)
    };
    async_eval(&[&cpu]).unwrap();
    leo_mlx::synchronize().unwrap();
    assert!(cpu.is_available());
    // Both, a GPU op consuming a CPU result; and nothing queued.
    let mixed = ops::matmul(&cpu, &cpu).unwrap();
    async_eval(&[&mixed]).unwrap();
    leo_mlx::synchronize().unwrap();
    assert!(mixed.is_available());
    leo_mlx::synchronize().unwrap();
    assert_eq!(mixed.to_vec::<f32>().unwrap().len(), 512 * 512);
}
