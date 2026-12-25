//! leo-mlx: the safe API over the MLX shim (leo-mlx-sys).

mod array;
mod external;
pub mod gpu_capture;
pub mod graph;
mod kernel;
pub mod moe_nax;
pub mod omlx_qmm;
pub mod ops;
mod ops_ext;
pub mod pipelines;
pub mod safetensors;
pub mod signpost;
pub mod stage;
pub mod tap;
pub mod test;

pub use array::{Array, Dtype, Element};
pub use kernel::{KernelCall, MetalKernel, TArg};
pub use leo_mlx_sys::MLX_NAX_HEADER;

use cxx::UniquePtr;
use leo_mlx_sys::shim;

pub(crate) fn list(a: &[&Array]) -> UniquePtr<shim::ArrayList> {
    let mut l = shim::list_new();
    for x in a {
        shim::list_push(l.pin_mut(), x.as_ffi());
    }
    l
}

/// Evaluates the arrays (blocking). Computes nothing inside [`pipelines::collect`], which only the load uses.
pub fn eval(a: &[&Array]) -> anyhow::Result<()> {
    if pipelines::take(a)? {
        return Ok(());
    }
    Ok(shim::eval(&list(a))?)
}

/// Schedules evaluation of the arrays without waiting. Computes nothing inside [`pipelines::collect`], as [`eval`].
pub fn async_eval(a: &[&Array]) -> anyhow::Result<()> {
    if pipelines::take(a)? {
        return Ok(());
    }
    Ok(shim::async_eval(&list(a))?)
}

/// Waits until all work queued on this thread's default GPU and CPU streams has finished: the GPU queue is
/// drained. The CPU stream is where MLX's distributed collectives (JACCL's all_gather / all_sum) run; the GPU
/// stream carries the model's ops and the TpAllSum kernels, and waits on the CPU stream's results it uses.
/// Arrays scheduled with [`async_eval`] are available afterwards ([`Array::is_available`]).
pub fn synchronize() -> anyhow::Result<()> {
    Ok(shim::synchronize()?)
}

/// The Metal device's name, e.g. `Apple M5 Ultra`.
pub fn gpu_name() -> anyhow::Result<String> {
    Ok(shim::gpu_name()?)
}

/// MLX allocator statistics and limits (bytes). The buffer cache keeps freed buffers for reuse until its limit.
pub mod memory {
    use leo_mlx_sys::shim;

    /// Bytes held by live arrays.
    pub fn active() -> usize {
        shim::active_memory()
    }

    /// Bytes of freed buffers the allocator keeps for reuse.
    pub fn cache() -> usize {
        shim::cache_memory()
    }

    /// The largest `active` since the last [`reset_peak`].
    pub fn peak() -> usize {
        shim::peak_memory()
    }

    pub fn reset_peak() {
        shim::reset_peak_memory()
    }

    /// Drops freed buffers retained by the allocator without changing its cache limit.
    pub fn clear_cache() {
        shim::clear_cache()
    }

    /// Sets the buffer cache limit; returns the previous one.
    pub fn set_cache_limit(limit: usize) -> usize {
        shim::set_cache_limit(limit)
    }
}
