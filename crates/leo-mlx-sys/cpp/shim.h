// The base shim over mlx::core (src/shim.rs). Other shims (ops_ext, tp) reuse these types.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "mlx/array.h"
#include "mlx/fast.h"
#include "rust/cxx.h"

namespace leo {

using mlx::core::array;

enum class Dt : std::uint8_t; // defined by the bridge

struct ArrayList {
  std::vector<array> v;
};

struct MetalKernel {
  mlx::core::fast::CustomKernelFunction f;
};

struct KernelArgs {
  std::vector<array> inputs;
  std::vector<mlx::core::Shape> out_shapes;
  std::vector<mlx::core::Dtype> out_dtypes;
  std::vector<std::pair<std::string, mlx::core::fast::TemplateArg>> tmpl;
  std::tuple<int, int, int> grid{1, 1, 1};
  std::tuple<int, int, int> threadgroup{1, 1, 1};
  std::optional<float> init;
};

mlx::core::Dtype to_dtype(Dt dt);
mlx::core::Shape to_shape(rust::Slice<const std::int32_t> s);

rust::String mlx_version();
rust::String gpu_name();
rust::String mlx_image_path();
rust::String jit_prefix();

std::unique_ptr<array> array_from_bytes(rust::Slice<const std::uint8_t> data,
                                        rust::Slice<const std::int32_t> shape, Dt dt);
std::unique_ptr<array> array_clone(const array& a);
rust::Vec<std::int32_t> array_shape(const array& a);
std::size_t graph_id(const array& a);
std::size_t graph_operation(const array& a);
rust::String graph_name(const array& a);
std::unique_ptr<ArrayList> graph_inputs(const array& a);
std::unique_ptr<ArrayList> graph_after(const ArrayList& outputs, const array& dep);
Dt array_dtype(const array& a);
rust::Vec<std::uint8_t> array_to_bytes(const array& a);

std::unique_ptr<ArrayList> list_new();
void list_push(ArrayList& l, const array& a);
std::size_t list_len(const ArrayList& l);
std::unique_ptr<array> list_get(const ArrayList& l, std::size_t i);

void eval(const ArrayList& l);
void async_eval(const ArrayList& l);
void synchronize();
bool array_is_available(const array& a);

std::size_t active_memory();
std::size_t cache_memory();
std::size_t peak_memory();
void reset_peak_memory();
std::size_t set_cache_limit(std::size_t limit);
void clear_cache();

std::unique_ptr<array> reshape(const array& a, rust::Slice<const std::int32_t> shape);
std::unique_ptr<array> slice(const array& a, rust::Slice<const std::int32_t> start,
                             rust::Slice<const std::int32_t> stop,
                             rust::Slice<const std::int32_t> strides);
std::unique_ptr<array> slice_update(const array& src, const array& update,
                                    rust::Slice<const std::int32_t> start,
                                    rust::Slice<const std::int32_t> stop,
                                    rust::Slice<const std::int32_t> strides);
std::unique_ptr<array> concatenate(const ArrayList& l, std::int32_t axis);
std::unique_ptr<array> astype(const array& a, Dt dt);
std::unique_ptr<array> take(const array& a, const array& indices, std::int32_t axis);
std::unique_ptr<array> add(const array& a, const array& b);
std::unique_ptr<array> multiply(const array& a, const array& b);
std::unique_ptr<array> argmax(const array& a, std::int32_t axis, bool keepdims);
std::unique_ptr<array> logsumexp(const array& a, std::int32_t axis, bool keepdims);
std::unique_ptr<array> zeros(rust::Slice<const std::int32_t> shape, Dt dt);

std::unique_ptr<MetalKernel> metal_kernel_new(rust::Str name, const rust::Vec<rust::String>& inputs,
                                              const rust::Vec<rust::String>& outputs, rust::Str source,
                                              rust::Str header, bool row_contiguous, bool atomic_outputs);

std::unique_ptr<KernelArgs> kernel_args_new();
void add_input(KernelArgs& k, const array& a);
void add_output(KernelArgs& k, rust::Slice<const std::int32_t> shape, Dt dt);
void add_template_int(KernelArgs& k, rust::Str name, std::int32_t v);
void add_template_bool(KernelArgs& k, rust::Str name, bool v);
void add_template_dtype(KernelArgs& k, rust::Str name, Dt v);
void set_launch(KernelArgs& k, std::int32_t gx, std::int32_t gy, std::int32_t gz, std::int32_t tx,
                std::int32_t ty, std::int32_t tz);
void set_init(KernelArgs& k, float v);
std::unique_ptr<ArrayList> metal_kernel_call(const MetalKernel& k, const KernelArgs& args);

} // namespace leo
