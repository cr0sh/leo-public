// The rest of the ops: matmuls, elementwise, reductions, shapes, creation, mlx::core::fast RMS norm and attention,
// streams, no-copy external arrays and safetensors (src/ops_ext.rs).
#pragma once
#include "leo-mlx-sys/cpp/shim.h"

#include <unordered_map>

#include "mlx/utils.h"

namespace leo {

struct ExternalOwner; // a Rust type (src/ops_ext.rs): the owner of external memory

// Sets the process's default device and the thread's default stream for its lifetime, restoring the previous ones on
// destruction.
struct StreamGuard {
  mlx::core::StreamContext ctx;
};

using ArrayPtr = std::unique_ptr<array>;
using I32s = rust::Slice<const std::int32_t>;

void after_gpu_work(const array& a);

// For the probes (src/ops_ext.rs).
ArrayPtr encoder_split(const array& a);
void set_buffer_limits(int32_t max_ops, int32_t max_mb);
void timeline_set_recording(bool enabled);
void timeline_set_packets(bool enabled);
void timeline_phase(rust::Str name, uint64_t start_ns, uint64_t end_ns);

// Elementwise.
#define LEO_UNARY(name) ArrayPtr name(const array& a);
#define LEO_BINARY(name) ArrayPtr name(const array& a, const array& b);
LEO_UNARY(negative)
LEO_UNARY(exp)
LEO_UNARY(log1p)
LEO_UNARY(sqrt)
LEO_UNARY(rsqrt)
LEO_UNARY(abs)
LEO_UNARY(sigmoid)
LEO_UNARY(sign)
LEO_UNARY(erf)
LEO_BINARY(subtract)
LEO_BINARY(divide)
LEO_BINARY(floor_divide)
LEO_BINARY(maximum)
LEO_BINARY(minimum)
LEO_BINARY(logaddexp)
LEO_BINARY(equal)
LEO_BINARY(not_equal)
LEO_BINARY(less)
LEO_BINARY(less_equal)
LEO_BINARY(greater)
LEO_BINARY(greater_equal)
LEO_BINARY(logical_and)
LEO_BINARY(logical_or)
LEO_BINARY(matmul)
LEO_BINARY(bitwise_and)
LEO_BINARY(bitwise_or)
LEO_BINARY(left_shift)
LEO_BINARY(right_shift)
#undef LEO_UNARY
#undef LEO_BINARY

ArrayPtr where(const array& cond, const array& x, const array& y);
ArrayPtr clip(const array& a, const array* lo, const array* hi);
// c + a @ b with one rounding (mlx::core::addmm with alpha = beta = 1).
ArrayPtr addmm(const array& c, const array& a, const array& b);

// Quantized and gathered matmuls (null pointers are absent optionals).
ArrayPtr quantized_matmul(const array& x, const array& w, const array& scales, const array* biases,
                          bool transpose, std::int32_t group_size, std::int32_t bits, rust::Str mode);
std::unique_ptr<ArrayList> quantize(const array& w, std::int32_t group_size, std::int32_t bits,
                                    rust::Str mode);
ArrayPtr dequantize(const array& w, const array& scales, const array* biases, std::int32_t group_size,
                    std::int32_t bits, rust::Str mode);
ArrayPtr gather_qmm(const array& x, const array& w, const array& scales, const array* biases,
                    const array* lhs_indices, const array* rhs_indices, bool transpose,
                    std::int32_t group_size, std::int32_t bits, rust::Str mode, bool sorted_indices);
ArrayPtr einsum(rust::Str subscripts, const ArrayList& operands);

// Reductions and scans.
ArrayPtr sum(const array& a, I32s axes, bool keepdims);
ArrayPtr mean(const array& a, I32s axes, bool keepdims);
ArrayPtr max(const array& a, I32s axes, bool keepdims);
ArrayPtr min(const array& a, I32s axes, bool keepdims);
ArrayPtr all(const array& a, I32s axes, bool keepdims);
ArrayPtr any(const array& a, I32s axes, bool keepdims);
ArrayPtr softmax(const array& a, I32s axes, bool precise);
ArrayPtr cumsum(const array& a, std::int32_t axis, bool reverse, bool inclusive);
ArrayPtr cumprod(const array& a, std::int32_t axis, bool reverse, bool inclusive);

// Sorting and indexing.
ArrayPtr sort(const array& a, std::int32_t axis);
ArrayPtr argsort(const array& a, std::int32_t axis);
ArrayPtr take_along_axis(const array& a, const array& indices, std::int32_t axis);
ArrayPtr scatter_add_axis(const array& a, const array& indices, const array& values, std::int32_t axis);

// Shapes.
ArrayPtr transpose(const array& a, I32s axes);
ArrayPtr expand_dims(const array& a, I32s axes);
ArrayPtr squeeze(const array& a, I32s axes);
ArrayPtr broadcast_to(const array& a, I32s shape);
ArrayPtr flatten(const array& a, std::int32_t start_axis, std::int32_t end_axis);
ArrayPtr contiguous(const array& a);
ArrayPtr pad(const array& a, I32s axes, I32s low, I32s high, const array& value);
ArrayPtr view(const array& a, Dt dt);
ArrayPtr from_fp8(const array& a, Dt dt);
ArrayPtr stack(const ArrayList& l, std::int32_t axis);
std::unique_ptr<ArrayList> split(const array& a, std::int32_t num_splits, std::int32_t axis);
std::unique_ptr<ArrayList> split_at(const array& a, I32s indices, std::int32_t axis);

// Creation.
ArrayPtr arange(double start, double stop, double step, Dt dt);
ArrayPtr ones(I32s shape, Dt dt);
ArrayPtr full(I32s shape, double value, Dt dt);

// mlx::core::fast.
ArrayPtr rms_norm(const array& x, const array* weight, float eps);
ArrayPtr scaled_dot_product_attention(const array& q, const array& k, const array& v, float scale,
                                      const array* sinks);

// Streams.
std::unique_ptr<StreamGuard> stream_enter(bool gpu);

// External memory and raw data.
ArrayPtr array_from_external(const std::uint8_t* p, I32s shape, Dt dt, rust::Box<ExternalOwner> owner);
std::size_t array_data_ptr(const array& a);

// Safetensors (loading runs on the CPU stream; tensors load lazily).
struct Safetensors {
  std::unordered_map<std::string, array> arrays;
  std::unordered_map<std::string, std::string> metadata;
};
std::unique_ptr<Safetensors> safetensors_load(rust::Str path);
rust::Vec<rust::String> safetensors_names(const Safetensors& s);
ArrayPtr safetensors_get(const Safetensors& s, rust::Str name);
rust::Vec<rust::String> safetensors_metadata(const Safetensors& s); // key, value, key, value, ...

} // namespace leo
