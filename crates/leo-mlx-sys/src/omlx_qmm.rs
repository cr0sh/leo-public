//! The bridge for oMLX's native quant_matmul kernels of the prefill MoE (cpp/omlx/quant_matmul, verbatim;
//! cpp/omlx_qmm.{h,cc}). leo-mlx wraps it (`leo_mlx::omlx_qmm`).
//!
//! Their metallib (`omlx_quant_matmul_kernels.metallib`, gather_qmm.metal built by build.rs) is embedded
//! ([`QMM_METALLIB`]). gather_qmm.cpp loads it by name from the directory of its own binary; `qmm_load_metallib`
//! loads it first from the directory given, and MLX's library cache (keyed by name) then serves that look-up.

/// The file name of the quant_matmul metallib.
pub const METALLIB: &str = "omlx_quant_matmul_kernels.metallib";

/// The quant_matmul metallib (cpp/omlx/quant_matmul/gather_qmm.metal).
pub const QMM_METALLIB: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/omlx_quant_matmul_kernels.metallib"
));

#[cxx::bridge(namespace = "leo")]
pub mod ffi {
    unsafe extern "C++" {
        include!("leo-mlx-sys/cpp/omlx_qmm.h");

        #[namespace = "mlx::core"]
        #[cxx_name = "array"]
        type MlxArray = crate::shim::MlxArray;

        /// Loads `dir`/omlx_quant_matmul_kernels.metallib into MLX's library cache (before any call below runs).
        fn qmm_load_metallib(dir: &str) -> Result<()>;
        fn qmm_mxfp4_gather_qmm_blocks(
            x: &MlxArray,
            weight: &MlxArray,
            scales: &MlxArray,
            block_meta: &MlxArray,
            block_count: &MlxArray,
            variant: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        #[allow(clippy::too_many_arguments)]
        fn qmm_mxfp4_gather_qmm_pair_concat_blocks(
            x: &MlxArray,
            weight0: &MlxArray,
            scales0: &MlxArray,
            weight1: &MlxArray,
            scales1: &MlxArray,
            block_meta: &MlxArray,
            block_count: &MlxArray,
            variant: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn qmm_grouped_expert(
            gate: &MlxArray,
            up: &MlxArray,
            activation: &MlxArray,
            down: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;
    }
}
