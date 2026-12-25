//! The bridge of the pipelines built ahead and of their recorder (cpp/pipelines.{h,cc}).

#[cxx::bridge(namespace = "leo")]
pub mod ffi {
    /// A Metal pipeline's first selection.
    #[derive(Debug, Clone, PartialEq)]
    struct PipelineUse {
        /// MLX's cache key: a custom kernel's name with its template values, input and output types.
        name: String,
        /// The primitive that selected it.
        primitive: String,
        /// That primitive's whole encode time, with the builds of all pipelines it was the first to use.
        ms: f64,
    }

    /// What `pipeline_list_build` took: on its threads, MLX's own builds after them, and MLX's operations.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct PipelineBuild {
        compile_ms: f64,
        mlx_ms: f64,
        operations_ms: f64,
    }

    unsafe extern "C++" {
        include!("leo-mlx-sys/cpp/pipelines.h");

        type ArrayList = crate::shim::ArrayList;

        /// Kernels to build, each once.
        type PipelineList;
        fn pipeline_list_new() -> UniquePtr<PipelineList>;
        /// Adds the kernel whose call returned `outputs`, not evaluated: a custom or a window kernel's.
        fn pipeline_list_add(l: Pin<&mut PipelineList>, outputs: &ArrayList) -> Result<()>;
        /// Adds MLX's own operations of the graph that computes `outputs`, on zeros where another primitive makes an
        /// input.
        fn pipeline_list_graph(l: Pin<&mut PipelineList>, outputs: &ArrayList) -> Result<()>;
        /// Ends a run of `pipeline_list_graph`, which may still hold outputs.
        fn pipeline_list_flush(l: Pin<&mut PipelineList>) -> Result<()>;
        fn pipeline_list_len(l: &PipelineList) -> usize;
        fn pipeline_list_operations(l: &PipelineList) -> usize;
        /// The same kernels with `suffix` at their function names, which no cache holds.
        fn pipeline_list_renamed(l: &PipelineList, suffix: &str) -> UniquePtr<PipelineList>;
        /// Builds every kernel's pipeline in MLX's cache without a dispatch, after compiling them on `threads` threads
        /// into the system's cache (0: MLX compiles them, one by one), then runs the operations.
        fn pipeline_list_build(l: Pin<&mut PipelineList>, threads: usize) -> Result<PipelineBuild>;

        /// Starts recording, for the rest of the process. Fails while the native timeline has MLX's encode hook.
        fn pipelines_record() -> Result<()>;
        /// The pipelines first selected since the last call, in order, but those `pipeline_list_build` built.
        fn pipelines_new() -> Vec<PipelineUse>;
    }
}

pub use ffi::*;
