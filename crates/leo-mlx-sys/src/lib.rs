//! leo-mlx-sys: the cxx shim over MLX 0.33.0, built from its pinned source by build.rs and linked statically, with
//! its mlx.metallib embedded in the executable.
//!
//! Synchronous C++ exceptions become `Err(cxx::Exception)`. Exceptions thrown inside MLX's scheduler or Metal
//! completion handlers (errors surfacing during async evaluation) cannot be caught and abort the process.

pub mod omlx_qmm;
pub mod ops_ext;
pub mod pipelines;
pub mod shim;
pub mod stage;
pub mod tp;

/// The MLX version the shim is built against.
pub const MLX_VERSION: &str = "0.33.0";

/// sha256 of MLX's source: the GitHub archive of tag v0.33.0 (build.rs).
pub const MLX_SOURCE_SHA256: &str =
    "b554c53c568487047f1bb69b00b06921d11678aec0a8b8069981293760ad9498";

/// sha256 of MLX's JIT prefix (`shim::jit_prefix`), as kernels/manifest.json records it for the wheel's libmlx.
pub const JIT_PREFIX_SHA256: &str =
    "ec70ca7b8330eaf43786cdbeba2b816440611341c2ea48cfdef55ae8e4d358b1";

/// sha256 of the embedded mlx.metallib (build.rs).
pub const METALLIB_SHA256: &str = env!("LEO_MLX_METALLIB_SHA256");

/// MLX's NAX tile primitives (steel/gemm/nax.h) and FP4/FP8 element types (fp4.h, fp8.h), flattened for
/// `MetalKernel` headers (build.rs, flatten_mlx_headers): the JIT preamble does not include them.
pub const MLX_NAX_HEADER: &str = include_str!(concat!(env!("OUT_DIR"), "/mlx_nax.h"));

unsafe extern "C" {
    static leo_mlx_metallib: [u8; 0];
    static leo_mlx_metallib_end: [u8; 0];
}

/// The embedded mlx.metallib (cpp/metallib.S), MLX's default library.
pub fn metallib() -> &'static [u8] {
    // SAFETY: cpp/metallib.S defines the two symbols around the read-only bytes of the metallib.
    unsafe {
        let start = std::ptr::addr_of!(leo_mlx_metallib).cast::<u8>();
        let end = std::ptr::addr_of!(leo_mlx_metallib_end).cast::<u8>();
        std::slice::from_raw_parts(start, end.offset_from(start) as usize)
    }
}
