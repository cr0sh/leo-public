//! MLX is linked statically from the pinned source build, with its metallib embedded (build.rs).

use leo_mlx_sys::shim::{self, Dt};
use sha2::{Digest, Sha256};

#[test]
fn mlx_is_linked_into_the_executable() {
    let image = std::fs::canonicalize(shim::mlx_image_path().unwrap()).unwrap();
    let exe = std::fs::canonicalize(std::env::current_exe().unwrap()).unwrap();
    assert_eq!(
        image, exe,
        "mlx::core is not in the executable: a libmlx dylib was loaded"
    );
    assert_eq!(shim::mlx_version(), leo_mlx_sys::MLX_VERSION);
}

#[test]
fn jit_prefix_is_the_pinned_one() {
    let sha = hex::encode(Sha256::digest(shim::jit_prefix().as_bytes()));
    assert_eq!(sha, leo_mlx_sys::JIT_PREFIX_SHA256);
}

#[test]
fn embedded_metallib_is_the_built_one() {
    let lib = leo_mlx_sys::metallib();
    assert!(lib.starts_with(b"MTLB"), "not a metallib");
    assert_eq!(
        hex::encode(Sha256::digest(lib)),
        leo_mlx_sys::METALLIB_SHA256
    );
}

/// A GPU op runs: MLX loaded its default library (an MLX kernel, not a custom one) from the embedded bytes.
#[test]
fn default_library_loads_from_memory() {
    let _gpu = leo_lock::test_gpu::gpu_test_lock(0);
    leo_lock::test_gpu::init_context(shim::open_test_context);
    let a = shim::array_from_bytes(&[1, 0, 0, 0, 2, 0, 0, 0], &[2], Dt::I32).unwrap();
    let b = shim::array_from_bytes(&[3, 0, 0, 0, 4, 0, 0, 0], &[2], Dt::I32).unwrap();
    let c = shim::add(&a, &b).unwrap();
    assert_eq!(shim::array_to_bytes(&c).unwrap(), [4, 0, 0, 0, 6, 0, 0, 0]);
}
