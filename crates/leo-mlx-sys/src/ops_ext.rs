//! The bridge for the rest of the ops (cpp/ops_ext.{h,cc}): matmuls, elementwise, reductions, shapes,
//! creation, `mlx::core::fast` RMS norm and attention, streams, no-copy external arrays and safetensors.
//!
//! Optional array arguments are raw pointers (null = absent); they must point to live arrays for the call.

use std::sync::Arc;

/// The owner of external memory wrapped by `array_from_external`; MLX drops it (once) when it releases the
/// buffer, on whatever thread drops the last reference.
pub struct ExternalOwner(pub Arc<dyn Send + Sync>);

// The unsafe fns' contract is the module doc's (live pointers) and array_from_external's own doc; cxx's
// generated wrappers trip the lint regardless.
#[allow(clippy::missing_safety_doc)]
#[cxx::bridge(namespace = "leo")]
pub mod ffi {
    extern "Rust" {
        type ExternalOwner;
    }

    unsafe extern "C++" {
        include!("leo-mlx-sys/cpp/ops_ext.h");

        #[namespace = "mlx::core"]
        #[cxx_name = "array"]
        type MlxArray = crate::shim::MlxArray;
        type ArrayList = crate::shim::ArrayList;
        /// Makes the GPU operation that computes `a`, still to run, start when all the work encoded before it on the
        /// GPU stream has ended; for all of its outputs. The host does not wait.
        fn after_gpu_work(a: &MlxArray) -> Result<()>;
        /// Probes: the identity, after ending the current GPU encoder without committing its command buffer.
        fn encoder_split(a: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        /// Probes: MLX's commit limits for the whole process, set between evaluations. Zero restores the
        /// environment's or the device's.
        fn set_buffer_limits(max_ops: i32, max_mb: i32);
        /// Probes: pauses and resumes a started timeline, between synchronized evaluations.
        fn timeline_set_recording(enabled: bool);
        /// Probes: whether a timeline records JACCL's packets, not only its calls (the default).
        fn timeline_set_packets(enabled: bool);
        /// A `host_phase` row of the native timeline; nothing while it does not record.
        fn timeline_phase(name: &str, start_ns: u64, end_ns: u64);
        type Dt = crate::shim::Dt;
        /// Restores the previous default device (the process's: other threads' new ops follow it too) and the thread's
        /// previous default stream when dropped (on the same thread).
        type StreamGuard;
        /// A loaded safetensors file: lazy arrays and the metadata.
        type Safetensors;

        fn negative(a: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn exp(a: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn log1p(a: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn sqrt(a: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn rsqrt(a: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn abs(a: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn sigmoid(a: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn sign(a: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn erf(a: &MlxArray) -> Result<UniquePtr<MlxArray>>;

        fn subtract(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn divide(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn floor_divide(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn maximum(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn minimum(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn logaddexp(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn equal(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn not_equal(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn less(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn less_equal(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn greater(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn greater_equal(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn logical_and(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn logical_or(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn matmul(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn bitwise_and(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn bitwise_or(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn left_shift(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn right_shift(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;

        #[cxx_name = "where"]
        fn where_(cond: &MlxArray, x: &MlxArray, y: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        unsafe fn clip(
            a: &MlxArray,
            lo: *const MlxArray,
            hi: *const MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;
        fn addmm(c: &MlxArray, a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;

        #[allow(clippy::too_many_arguments)]
        unsafe fn quantized_matmul(
            x: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            transpose: bool,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> Result<UniquePtr<MlxArray>>;
        fn quantize(
            w: &MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> Result<UniquePtr<ArrayList>>;
        unsafe fn dequantize(
            w: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> Result<UniquePtr<MlxArray>>;
        #[allow(clippy::too_many_arguments)]
        unsafe fn gather_qmm(
            x: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            lhs_indices: *const MlxArray,
            rhs_indices: *const MlxArray,
            transpose: bool,
            group_size: i32,
            bits: i32,
            mode: &str,
            sorted_indices: bool,
        ) -> Result<UniquePtr<MlxArray>>;

        fn sum(a: &MlxArray, axes: &[i32], keepdims: bool) -> Result<UniquePtr<MlxArray>>;
        fn mean(a: &MlxArray, axes: &[i32], keepdims: bool) -> Result<UniquePtr<MlxArray>>;
        fn max(a: &MlxArray, axes: &[i32], keepdims: bool) -> Result<UniquePtr<MlxArray>>;
        fn min(a: &MlxArray, axes: &[i32], keepdims: bool) -> Result<UniquePtr<MlxArray>>;
        fn all(a: &MlxArray, axes: &[i32], keepdims: bool) -> Result<UniquePtr<MlxArray>>;
        fn any(a: &MlxArray, axes: &[i32], keepdims: bool) -> Result<UniquePtr<MlxArray>>;
        fn softmax(a: &MlxArray, axes: &[i32], precise: bool) -> Result<UniquePtr<MlxArray>>;
        fn cumsum(
            a: &MlxArray,
            axis: i32,
            reverse: bool,
            inclusive: bool,
        ) -> Result<UniquePtr<MlxArray>>;
        fn cumprod(
            a: &MlxArray,
            axis: i32,
            reverse: bool,
            inclusive: bool,
        ) -> Result<UniquePtr<MlxArray>>;
        fn einsum(subscripts: &str, operands: &ArrayList) -> Result<UniquePtr<MlxArray>>;
        unsafe fn scaled_dot_product_attention(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            scale: f32,
            sinks: *const MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        fn sort(a: &MlxArray, axis: i32) -> Result<UniquePtr<MlxArray>>;
        fn argsort(a: &MlxArray, axis: i32) -> Result<UniquePtr<MlxArray>>;
        fn take_along_axis(
            a: &MlxArray,
            indices: &MlxArray,
            axis: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn scatter_add_axis(
            a: &MlxArray,
            indices: &MlxArray,
            values: &MlxArray,
            axis: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        fn transpose(a: &MlxArray, axes: &[i32]) -> Result<UniquePtr<MlxArray>>;
        fn expand_dims(a: &MlxArray, axes: &[i32]) -> Result<UniquePtr<MlxArray>>;
        fn squeeze(a: &MlxArray, axes: &[i32]) -> Result<UniquePtr<MlxArray>>;
        fn broadcast_to(a: &MlxArray, shape: &[i32]) -> Result<UniquePtr<MlxArray>>;
        fn flatten(a: &MlxArray, start_axis: i32, end_axis: i32) -> Result<UniquePtr<MlxArray>>;
        fn contiguous(a: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn pad(
            a: &MlxArray,
            axes: &[i32],
            low: &[i32],
            high: &[i32],
            value: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;
        fn view(a: &MlxArray, dt: Dt) -> Result<UniquePtr<MlxArray>>;
        fn from_fp8(a: &MlxArray, dt: Dt) -> Result<UniquePtr<MlxArray>>;
        fn stack(l: &ArrayList, axis: i32) -> Result<UniquePtr<MlxArray>>;
        fn split(a: &MlxArray, num_splits: i32, axis: i32) -> Result<UniquePtr<ArrayList>>;
        fn split_at(a: &MlxArray, indices: &[i32], axis: i32) -> Result<UniquePtr<ArrayList>>;

        fn arange(start: f64, stop: f64, step: f64, dt: Dt) -> Result<UniquePtr<MlxArray>>;
        fn ones(shape: &[i32], dt: Dt) -> Result<UniquePtr<MlxArray>>;
        fn full(shape: &[i32], value: f64, dt: Dt) -> Result<UniquePtr<MlxArray>>;

        unsafe fn rms_norm(
            x: &MlxArray,
            weight: *const MlxArray,
            eps: f32,
        ) -> Result<UniquePtr<MlxArray>>;

        fn stream_enter(gpu: bool) -> Result<UniquePtr<StreamGuard>>;

        /// Wraps `p` without a copy; Err (with the owner already dropped) when MLX copied instead.
        ///
        /// # Safety
        /// `p` must point to `product(shape) * dt` size readable bytes that stay valid and unchanged until
        /// MLX drops `owner`.
        unsafe fn array_from_external(
            p: *const u8,
            shape: &[i32],
            dt: Dt,
            owner: Box<ExternalOwner>,
        ) -> Result<UniquePtr<MlxArray>>;
        /// The address of an evaluated array's first element.
        fn array_data_ptr(a: &MlxArray) -> Result<usize>;

        fn safetensors_load(path: &str) -> Result<UniquePtr<Safetensors>>;
        fn safetensors_names(s: &Safetensors) -> Vec<String>;
        fn safetensors_get(s: &Safetensors, name: &str) -> Result<UniquePtr<MlxArray>>;
        /// Key, value, key, value, ...
        fn safetensors_metadata(s: &Safetensors) -> Vec<String>;
    }
}

pub use ffi::*;
