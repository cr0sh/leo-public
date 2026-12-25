// Metal pipelines (src/pipelines.rs): built ahead of the calls that use them, and recorded for the tests that must know
// what an evaluation builds.
//
// MLX compiles a custom kernel's library, some 30 ms with an empty system shader cache, when it first encodes it, and
// keeps it for the process. A list takes the kernels of graph nodes, which are never evaluated, and builds what
// encoding them would. MLX's own operations choose their pipelines while they are encoded, by shapes, strides and
// function constants, so a list takes the operations of a graph too and runs them, without the kernels between them.
#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "leo-mlx-sys/cpp/shim.h"

namespace leo {

struct PipelineUse;  // defined by the bridge, as PipelineBuild
struct PipelineBuild;

struct PipelineList {
  struct Kernel {
    std::string name;     // the function, and MLX's key for the pipeline
    std::string library;  // MLX's key for the library
    std::string source;   // complete
    int options;          // mlx::core::fast::CompileOptions, serialized
  };
  std::vector<Kernel> kernels;
  std::unordered_map<std::string, std::size_t> by_library;

  std::vector<mlx::core::array> outputs;  // whose graphs are not walked yet
  // MLX's own operations: copies of graph nodes on zeros, not evaluated.
  std::vector<mlx::core::array> operations;
  std::unordered_set<std::size_t> known;  // the hashes of those taken
  std::optional<mlx::core::array> zeros;  // the buffer all their zeros share
};

std::unique_ptr<PipelineList> pipeline_list_new();
// Adds the kernel of `outputs`, one call's: a custom kernel or a window kernel (tp/window_kernel.h), once each.
void pipeline_list_add(PipelineList& l, const ArrayList& outputs);
// Adds the operations of MLX that evaluating `outputs` would run on the GPU, those of one kind on inputs of the same
// shapes and layouts once. They are copied: computed arrays (weights, constants) stay their inputs, and whatever else
// makes an input (a custom kernel, a collective, a host operation) is replaced by zeros of its shape, so no such
// primitive runs. The graph itself is left as it is. Outputs are kept and their graphs walked together, as calls
// share most of theirs; pipeline_list_flush walks the last ones.
void pipeline_list_graph(PipelineList& l, const ArrayList& outputs);
void pipeline_list_flush(PipelineList& l);
std::size_t pipeline_list_len(const PipelineList& l);
std::size_t pipeline_list_operations(const PipelineList& l);
// The same kernels under other function names, so that no cache holds them: for measuring a first build.
std::unique_ptr<PipelineList> pipeline_list_renamed(const PipelineList& l, rust::Str suffix);
// Builds each kernel through MLX, one by one, then evaluates the operations; a decode call that comes after finds their
// pipelines. With `threads`, the kernels are compiled first on that many threads, on the Metal device itself: MLX
// locks its libraries for a whole compile, but then takes each from the system's cache. The operations run once: the
// list keeps none.
PipelineBuild pipeline_list_build(PipelineList& l, std::size_t threads);

// The recorder. It installs MLX's encode hook (mlx-patches/0002-trace-hooks.patch), which the native timeline also
// uses: throws when it is taken. Pipelines selected before are unknown and count as new.
void pipelines_record();
// The pipelines first selected since the last call, in order, but those pipeline_list_build built.
rust::Vec<PipelineUse> pipelines_new();

}  // namespace leo
