//! Test helpers.

use crate::memory;
use leo_lock::test_gpu;

/// The Metal pipelines a test's evaluations select first, and so build unless something built them ahead
/// (leo-mlx-sys cpp/pipelines.h): start with `pipelines_record`, take with `pipelines_new`.
pub use leo_mlx_sys::pipelines::{PipelineUse, pipelines_new, pipelines_record};

/// The buffer cache limit of a GPU test process, a tenth of the server's (`leo-rank`'s `MLX_CACHE_LIMIT`, 20 GB): a
/// test's own freed buffers are reused inside the test, and [`GpuGuard`] drops the rest when the test ends.
const CACHE_LIMIT: usize = 2_000_000_000;

/// A test's turn on the GPU; see [`gpu_lock`]. Dropping it empties MLX's buffer cache, so the memory a test's
/// freed buffers kept does not stay with the process for the next ones.
pub struct GpuGuard {
    _turn: test_gpu::TestTurn,
}

impl Drop for GpuGuard {
    fn drop(&mut self) {
        // before `_turn` goes: no other test is running
        memory::clear_cache();
    }
}

/// This test's turn on the GPU, for a test that needs little memory: [`gpu_lock_for`] with no declared
/// peak.
pub fn gpu_lock() -> GpuGuard {
    gpu_lock_for(0)
}

/// Blocks until this test may use the GPU, and gives the test up at once, without waiting, unless `peak_bytes` + 24 GB
/// are available then (`leo_lock::test_gpu`: the process exits and the test counts as not run). The process
/// normally holds the GPU test lock until exit. Only under the check's proven holder can test processes
/// share the GPU, with a memory reservation each and serialized first opens of the Metal shader caches. There a test
/// needs a whole 32 GB slot for itself and each one beside it, whatever it declares, and may look for it for a second.
/// In the routine check each process gets one turn. A second call to this function or [`gpu_lock`] fails
/// even after dropping the guard. Hold one guard across cases or make them separate tests.
/// `peak_bytes` is the most memory the test needs at its peak (`docs/ops.md`, "GPU tests' memory", has the measured
/// table); outside the check a test that does not declare one still needs the 24 GB floor. Under `leoctl acquire`,
/// which holds the machine lock for its command, the process takes the run's nested lock instead.
pub fn gpu_lock_for(peak_bytes: u64) -> GpuGuard {
    let turn = test_gpu::gpu_test_lock(peak_bytes);
    memory::set_cache_limit(CACHE_LIMIT);
    test_gpu::init_context(leo_mlx_sys::shim::open_test_context);
    GpuGuard { _turn: turn }
}

/// Gives the test up unless `bytes` + 24 GB are available (`leo_lock::test_gpu::require_memory`), before a fixture
/// shared by the process's tests allocates `bytes`. Call it inside the fixture's one-time initialization, under
/// [`gpu_lock`].
pub fn require_memory(bytes: u64) {
    test_gpu::require_memory(bytes)
}

/// [`require_memory`] for loading the weights in `dir`: the size of its `*.safetensors` files plus a tenth (what the
/// loads measured at their peak, see `docs/ops.md`).
pub fn require_weights(dir: &std::path::Path) {
    let files = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let bytes: u64 = files
        .map(|f| f.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .map(|p| {
            std::fs::metadata(&p)
                .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
                .len()
        })
        .sum();
    require_memory(bytes + bytes / 10)
}

/// Every schedule, tile height and K step, in both grid layouts, and the padded 128-row plan.
pub fn moe_nax_plans() -> Vec<crate::moe_nax::Plan> {
    use crate::moe_nax::{Plan, Sched};

    let mut v = Vec::new();
    for gx in [0, 32] {
        for (sched, bk) in [
            (Sched::Seg, 64),
            (Sched::Seg, 128),
            (Sched::Db, 64),
            (Sched::Staged, 64),
        ] {
            for bm in [64, 96, 128] {
                v.push(Plan {
                    sched,
                    bm,
                    bk,
                    gx,
                    pad: 0,
                });
            }
        }
    }
    v.push(Plan {
        sched: Sched::Seg,
        bm: 128,
        bk: 128,
        gx: 32,
        pad: 8192,
    });
    v
}
