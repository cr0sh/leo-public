//! Metal pipelines built at load. MLX compiles a kernel's source at the first encoding of its name, template values and
//! input types, which takes some 30 ms unless the system still has it cached, inside the call that needs it.
//! [`collect`] takes what a graph would run from building the graph. [`Pipelines::build`] builds the kernels without
//! running them; MLX's own operations choose their pipelines when they are encoded, so it runs those, each once, on
//! zeros.

use std::cell::RefCell;
use std::collections::HashSet;
use std::hash::{DefaultHasher, Hash, Hasher};

use anyhow::{Result, ensure};
use cxx::UniquePtr;
use leo_mlx_sys::pipelines as ffi;

use crate::{Array, KernelCall, MetalKernel};

pub use leo_mlx_sys::pipelines::PipelineBuild;

struct Collector {
    list: UniquePtr<ffi::PipelineList>,
    /// The calls taken so far ([`note`]'s keys): asking MLX for a node's kernel copies its whole source.
    seen: HashSet<u64>,
}

thread_local! {
    static COLLECTING: RefCell<Option<Collector>> = const { RefCell::new(None) };
}

/// The kernels and MLX's operations of the graphs [`collect`] saw, each once.
pub struct Pipelines(UniquePtr<ffi::PipelineList>);

/// Stops collecting, also when the closure fails or panics.
struct Scope;

impl Drop for Scope {
    fn drop(&mut self) {
        COLLECTING.with(|c| c.borrow_mut().take());
    }
}

/// What the graphs `f` builds on this thread would run: every kernel it calls, and MLX's operations of the graphs it
/// hands to [`crate::eval`] or [`crate::async_eval`]. Those two compute nothing on this thread while `f` runs, and
/// reading an array that is not computed fails, so nothing is encoded and no lazy operation runs, on the GPU or the CPU
/// stream: `f` may call what serving calls, on any inputs of the served shapes, and drops the graphs. What `f` creates
/// for later use must not be left lazy.
pub fn collect(f: impl FnOnce() -> Result<()>) -> Result<Pipelines> {
    COLLECTING.with(|c| {
        let mut c = c.borrow_mut();
        ensure!(c.is_none(), "pipelines are being collected on this thread");
        *c = Some(Collector {
            list: ffi::pipeline_list_new(),
            seen: HashSet::new(),
        });
        Ok(())
    })?;
    let scope = Scope;
    f()?;
    let collector = COLLECTING.with(|c| c.borrow_mut().take());
    drop(scope);
    let mut list = collector.expect("only a scope's end takes it").list;
    ffi::pipeline_list_flush(list.pin_mut())?;
    Ok(Pipelines(list))
}

/// Whether [`collect`] runs on this thread. For work beside the graphs, on other threads, that a call starts and that
/// has no use without its evaluation.
#[inline]
pub fn collecting() -> bool {
    COLLECTING.with(|c| c.borrow().is_some())
}

/// Takes the operations of the graph that computes `outputs`, instead of evaluating it: true inside [`collect`].
#[inline]
pub(crate) fn take(outputs: &[&Array]) -> Result<bool> {
    COLLECTING.with(|c| match c.borrow_mut().as_mut() {
        None => Ok(false),
        Some(collector) => {
            ffi::pipeline_list_graph(collector.list.pin_mut(), &crate::list(outputs))?;
            Ok(true)
        }
    })
}

/// Notes the kernel `k` as `c` calls it, which returned `outputs`; nothing outside [`collect`].
#[inline]
pub fn note(k: &MetalKernel, c: &KernelCall<'_>, outputs: &[Array]) -> Result<()> {
    COLLECTING.with(|collecting| match collecting.borrow_mut().as_mut() {
        None => Ok(()),
        Some(collector) => {
            if collector.seen.insert(key(k, c)) {
                let outputs = crate::list(&outputs.iter().collect::<Vec<_>>());
                ffi::pipeline_list_add(collector.list.pin_mut(), &outputs)?;
            }
            Ok(())
        }
    })
}

/// What MLX tells two pipelines of a kernel apart by (`metal_kernel`, backend/common/custom_kernel.cpp): the template
/// values, each input's type and whether it is a scalar or has fewer than 8 elements, and the output types.
fn key(k: &MetalKernel, c: &KernelCall<'_>) -> u64 {
    let mut h = DefaultHasher::new();
    (k.name(), k.source().as_ptr() as usize).hash(&mut h);
    for (name, value) in c.template {
        (name, value).hash(&mut h);
    }
    for x in c.inputs {
        let shape = x.shape();
        let elements: i64 = shape.iter().map(|&n| i64::from(n)).product();
        (x.dtype(), shape.is_empty(), elements < 8).hash(&mut h);
    }
    c.out_dtypes.hash(&mut h);
    h.finish()
}

impl Pipelines {
    /// The kernels.
    pub fn len(&self) -> usize {
        ffi::pipeline_list_len(&self.0)
    }

    /// MLX's operations, those of one kind on inputs of the same shapes and layouts counted once.
    pub fn operations(&self) -> usize {
        ffi::pipeline_list_operations(&self.0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() + self.operations() == 0
    }

    /// The same kernels, without the operations, with `suffix` at their names, to measure a first build: no cache
    /// holds them if it is a new one.
    pub fn renamed(&self, suffix: &str) -> Self {
        Self(ffi::pipeline_list_renamed(&self.0, suffix))
    }

    /// Builds every pipeline, for all threads of the process, without running a kernel; MLX's operations run, on zeros
    /// and the weights they read. With `threads` the kernels are compiled on that many threads first, into the system's
    /// shader cache and past the lock MLX holds for a compile, and MLX takes them from there; with 0 MLX compiles
    /// them one by one.
    pub fn build(mut self, threads: usize) -> Result<PipelineBuild> {
        Ok(ffi::pipeline_list_build(self.0.pin_mut(), threads)?)
    }
}
