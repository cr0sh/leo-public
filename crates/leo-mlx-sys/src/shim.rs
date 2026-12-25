//! The base bridge: arrays, base ops, eval and custom Metal kernels.

fn copy_array_bytes(bytes: &[u8]) -> Vec<u8> {
    bytes.to_vec()
}

#[cxx::bridge(namespace = "leo")]
pub mod ffi {
    /// MLX dtypes, in leo_mlx::Dtype's order.
    #[repr(u8)]
    #[derive(Debug)]
    enum Dt {
        Bool,
        U8,
        U16,
        U32,
        I32,
        I64,
        F16,
        BF16,
        F32,
    }

    extern "Rust" {
        fn copy_array_bytes(bytes: &[u8]) -> Vec<u8>;
    }

    unsafe extern "C++" {
        include!("leo-mlx-sys/cpp/shim.h");

        /// `mlx::core::array`.
        #[namespace = "mlx::core"]
        #[cxx_name = "array"]
        type MlxArray;
        /// `std::vector<mlx::core::array>` in a struct.
        type ArrayList;
        /// A `fast::CustomKernelFunction`.
        type MetalKernel;
        /// The arguments of one kernel call.
        type KernelArgs;

        fn mlx_version() -> String;
        /// The Metal device's name (`mlx::core::gpu::device_info`).
        fn gpu_name() -> Result<String>;
        /// The file of the image `mlx::core` is linked into (dladdr): the executable itself.
        fn mlx_image_path() -> Result<String>;
        /// The source MLX's CustomKernel compiles in front of every metal_kernel (`mlx::core::metal::utils()`).
        fn jit_prefix() -> String;

        fn array_from_bytes(data: &[u8], shape: &[i32], dt: Dt) -> Result<UniquePtr<MlxArray>>;
        fn array_clone(a: &MlxArray) -> UniquePtr<MlxArray>;
        fn array_shape(a: &MlxArray) -> Vec<i32>;
        fn graph_id(a: &MlxArray) -> usize;
        fn graph_operation(a: &MlxArray) -> usize;
        fn graph_name(a: &MlxArray) -> String;
        fn graph_inputs(a: &MlxArray) -> UniquePtr<ArrayList>;
        fn graph_after(outputs: &ArrayList, dep: &MlxArray) -> Result<UniquePtr<ArrayList>>;
        fn array_dtype(a: &MlxArray) -> Result<Dt>;
        fn array_to_bytes(a: &MlxArray) -> Result<Vec<u8>>;

        fn list_new() -> UniquePtr<ArrayList>;
        fn list_push(l: Pin<&mut ArrayList>, a: &MlxArray);
        fn list_len(l: &ArrayList) -> usize;
        fn list_get(l: &ArrayList, i: usize) -> Result<UniquePtr<MlxArray>>;

        fn eval(l: &ArrayList) -> Result<()>;
        fn async_eval(l: &ArrayList) -> Result<()>;
        /// Waits for all work queued on this thread's default GPU and CPU streams.
        fn synchronize() -> Result<()>;
        /// Whether the array's value is computed (evaluated and its stream done with it).
        fn array_is_available(a: &MlxArray) -> bool;

        /// `mlx::core` memory: bytes in use by live arrays, bytes in the allocator's buffer cache, the peak of
        /// the active bytes since the last reset, and the cache limit (returns the previous one).
        fn active_memory() -> usize;
        fn cache_memory() -> usize;
        fn peak_memory() -> usize;
        fn reset_peak_memory();
        fn set_cache_limit(limit: usize) -> usize;
        fn clear_cache();

        fn reshape(a: &MlxArray, shape: &[i32]) -> Result<UniquePtr<MlxArray>>;
        fn slice(
            a: &MlxArray,
            start: &[i32],
            stop: &[i32],
            strides: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;
        fn slice_update(
            src: &MlxArray,
            update: &MlxArray,
            start: &[i32],
            stop: &[i32],
            strides: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;
        fn concatenate(l: &ArrayList, axis: i32) -> Result<UniquePtr<MlxArray>>;
        fn astype(a: &MlxArray, dt: Dt) -> Result<UniquePtr<MlxArray>>;
        fn take(a: &MlxArray, indices: &MlxArray, axis: i32) -> Result<UniquePtr<MlxArray>>;
        fn add(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn multiply(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn argmax(a: &MlxArray, axis: i32, keepdims: bool) -> Result<UniquePtr<MlxArray>>;
        fn logsumexp(a: &MlxArray, axis: i32, keepdims: bool) -> Result<UniquePtr<MlxArray>>;
        fn zeros(shape: &[i32], dt: Dt) -> Result<UniquePtr<MlxArray>>;

        #[allow(clippy::too_many_arguments)]
        fn metal_kernel_new(
            name: &str,
            inputs: &Vec<String>,
            outputs: &Vec<String>,
            source: &str,
            header: &str,
            row_contiguous: bool,
            atomic_outputs: bool,
        ) -> Result<UniquePtr<MetalKernel>>;

        fn kernel_args_new() -> UniquePtr<KernelArgs>;
        fn add_input(k: Pin<&mut KernelArgs>, a: &MlxArray);
        fn add_output(k: Pin<&mut KernelArgs>, shape: &[i32], dt: Dt);
        fn add_template_int(k: Pin<&mut KernelArgs>, name: &str, v: i32);
        fn add_template_bool(k: Pin<&mut KernelArgs>, name: &str, v: bool);
        fn add_template_dtype(k: Pin<&mut KernelArgs>, name: &str, v: Dt);
        fn set_launch(
            k: Pin<&mut KernelArgs>,
            gx: i32,
            gy: i32,
            gz: i32,
            tx: i32,
            ty: i32,
            tz: i32,
        );
        fn set_init(k: Pin<&mut KernelArgs>, v: f32);
        fn metal_kernel_call(k: &MetalKernel, args: &KernelArgs) -> Result<UniquePtr<ArrayList>>;
    }
}

pub use ffi::*;

/// The first launch under the concurrent GPU test holder, for `leo_lock::test_gpu::init_context`. The call itself loads
/// the device and the embedded metallib (MLX does both at the first allocation): seconds from a freshly copied
/// executable on a busy host, so it stays outside the gate. The returned step needs the gate: MLX compiles lazily, so
/// it evaluates one custom kernel to open both library and pipeline caches.
pub fn open_test_context() -> impl FnOnce() {
    let input = array_from_bytes(&[0; 32], &[8], Dt::F32).unwrap();
    let kernel = metal_kernel_new(
        "leo_test_open",
        &vec!["a".into()],
        &vec!["b".into()],
        "uint i = thread_position_in_grid.x; b[i]=a[i];",
        "",
        true,
        false,
    )
    .unwrap();
    let mut args = kernel_args_new();
    add_input(args.pin_mut(), &input);
    add_output(args.pin_mut(), &[8], Dt::F32);
    set_launch(args.pin_mut(), 8, 1, 1, 8, 1, 1);
    move || eval(&metal_kernel_call(&kernel, &args).unwrap()).unwrap()
}

#[test]
fn array_bytes_preserve_empty_and_float_bits() {
    let _gpu = leo_lock::test_gpu::gpu_test_lock(0);
    leo_lock::test_gpu::init_context(open_test_context);
    let empty = array_from_bytes(&[], &[0, 3], Dt::F32).unwrap();
    assert!(array_to_bytes(&empty).unwrap().is_empty());

    // Preserve negative zero and a NaN payload even when packing a strided slice.
    let bytes = [0x8000_0000u32, 1, 0x7fc0_0042, 2].map(u32::to_ne_bytes);
    let a = array_from_bytes(bytes.as_flattened(), &[2, 2], Dt::F32).unwrap();
    let first = slice(&a, &[0, 0], &[2, 1], &[1, 1]).unwrap();
    assert_eq!(
        array_to_bytes(&first).unwrap(),
        [bytes[0], bytes[2]].concat()
    );
}
