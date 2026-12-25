// The rest of the ops (src/ops_ext.rs). One thin wrapper per op; MLX's exceptions become Rust Errs.
#include "leo-mlx-sys/cpp/ops_ext.h"

#include <stdexcept>

#include "leo-mlx-sys/src/ops_ext.rs.h"
#include "mlx/fast.h"
#include "mlx/einsum.h"
#include "mlx/io.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"
#include "mlx/backend/metal/device.h"
#include "tp/timeline.h"

namespace leo {

namespace mx = mlx::core;

namespace {

ArrayPtr boxed(array a) { return std::make_unique<array>(std::move(a)); }

std::unique_ptr<ArrayList> boxed_list(std::vector<array> v) {
  auto l = std::make_unique<ArrayList>();
  l->v = std::move(v);
  return l;
}

std::optional<array> opt(const array* a) { return a ? std::optional<array>(*a) : std::nullopt; }

std::vector<int> to_ints(I32s s) { return std::vector<int>(s.begin(), s.end()); }

std::string to_string(rust::Str s) { return std::string(s.data(), s.size()); }

// The identity, after ending the current encoder without committing its command buffer.
class EncoderSplit : public mx::Primitive {
 public:
  EncoderSplit() : Primitive(mx::default_stream(mx::Device::gpu)) {}
  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("EncoderSplit needs the GPU stream");
  }
  void eval_gpu(const std::vector<array>& in, std::vector<array>& out) override {
    mx::metal::get_command_encoder(stream()).end_encoding();
    out[0].copy_shared_buffer(in[0]);
  }
  const char* name() const override { return "EncoderSplit"; }
};

// Another primitive, in an encoder of its own that starts when all the encoders before it have ended. MLX's Fence::wait
// orders its spin the same way (mlx/backend/metal/fence.cpp).
class AfterGpuWork : public mx::Primitive {
 public:
  explicit AfterGpuWork(std::shared_ptr<mx::Primitive> inner) : Primitive(inner->stream()), inner_(std::move(inner)) {}
  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("AfterGpuWork needs the GPU stream");
  }
  void eval_gpu(const std::vector<array>& in, std::vector<array>& out) override {
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.end_encoding();
    inner_->eval_gpu(in, out);
    encoder.end_encoding(/* wait_in_flight = */ true);
  }
  const char* name() const override { return "AfterGpuWork"; }

 private:
  std::shared_ptr<mx::Primitive> inner_;
};

} // namespace

ArrayPtr encoder_split(const array& a) {
  return boxed(array(a.shape(), a.dtype(), std::make_shared<EncoderSplit>(), {a}));
}

void after_gpu_work(const array& a) {
  const auto outputs = a.outputs();
  for (const auto& o : outputs) {
    if (o.status() != array::Status::unscheduled || !o.has_primitive())
      throw std::invalid_argument("leo: after_gpu_work on an array without an operation still to run");
  }
  if (a.primitive().device() != mx::Device::gpu)
    throw std::invalid_argument("leo: after_gpu_work on an operation of the CPU stream");
  // In place, for every handle to the array and to the operation's other outputs, which share the new primitive as they
  // shared the old one: no node is left that would run the operation without the wait, or once more.
  const auto wait = std::make_shared<AfterGpuWork>(a.primitive_ptr());
  for (const auto& o : outputs) o.primitive_ptr() = wait;
}

extern "C" void leo_mlx_set_buffer_limits(int ops, int mb);  // mlx-patches/0002-trace-hooks.patch
void set_buffer_limits(int32_t max_ops, int32_t max_mb) {
  leo_mlx_set_buffer_limits(max_ops, max_mb);
}
void timeline_set_recording(bool enabled) { tpc::timeline::set_recording(enabled); }
void timeline_set_packets(bool enabled) { tpc::timeline::set_packets(enabled); }

void timeline_phase(rust::Str name, uint64_t start_ns, uint64_t end_ns) {
  tpc::timeline::phase(to_string(name).c_str(), start_ns, end_ns);
}

#define LEO_UNARY(name) \
  ArrayPtr name(const array& a) { return boxed(mx::name(a)); }
#define LEO_BINARY(name) \
  ArrayPtr name(const array& a, const array& b) { return boxed(mx::name(a, b)); }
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

ArrayPtr where(const array& cond, const array& x, const array& y) { return boxed(mx::where(cond, x, y)); }

ArrayPtr clip(const array& a, const array* lo, const array* hi) {
  return boxed(mx::clip(a, opt(lo), opt(hi)));
}

ArrayPtr addmm(const array& c, const array& a, const array& b) { return boxed(mx::addmm(c, a, b, 1.f, 1.f)); }

ArrayPtr quantized_matmul(const array& x, const array& w, const array& scales, const array* biases,
                          bool transpose, std::int32_t group_size, std::int32_t bits, rust::Str mode) {
  return boxed(mx::quantized_matmul(x, w, scales, opt(biases), transpose, group_size, bits, to_string(mode)));
}

std::unique_ptr<ArrayList> quantize(const array& w, std::int32_t group_size, std::int32_t bits,
                                    rust::Str mode) {
  return boxed_list(mx::quantize(w, group_size, bits, to_string(mode)));
}

ArrayPtr dequantize(const array& w, const array& scales, const array* biases, std::int32_t group_size,
                    std::int32_t bits, rust::Str mode) {
  return boxed(mx::dequantize(w, scales, opt(biases), group_size, bits, to_string(mode)));
}

ArrayPtr gather_qmm(const array& x, const array& w, const array& scales, const array* biases,
                    const array* lhs_indices, const array* rhs_indices, bool transpose,
                    std::int32_t group_size, std::int32_t bits, rust::Str mode, bool sorted_indices) {
  return boxed(mx::gather_qmm(x, w, scales, opt(biases), opt(lhs_indices), opt(rhs_indices), transpose,
                              group_size, bits, to_string(mode), std::nullopt, sorted_indices));
}

#define LEO_REDUCE(name) \
  ArrayPtr name(const array& a, I32s axes, bool keepdims) { return boxed(mx::name(a, to_ints(axes), keepdims)); }
LEO_REDUCE(sum)
LEO_REDUCE(mean)
LEO_REDUCE(max)
LEO_REDUCE(min)
LEO_REDUCE(all)
LEO_REDUCE(any)
#undef LEO_REDUCE

ArrayPtr softmax(const array& a, I32s axes, bool precise) {
  return boxed(mx::softmax(a, to_ints(axes), precise));
}

ArrayPtr cumsum(const array& a, std::int32_t axis, bool reverse, bool inclusive) {
  return boxed(mx::cumsum(a, axis, reverse, inclusive));
}

ArrayPtr cumprod(const array& a, std::int32_t axis, bool reverse, bool inclusive) {
  return boxed(mx::cumprod(a, axis, reverse, inclusive));
}

ArrayPtr einsum(rust::Str subscripts, const ArrayList& operands) {
  return boxed(mx::einsum(to_string(subscripts), operands.v));
}

ArrayPtr sort(const array& a, std::int32_t axis) { return boxed(mx::sort(a, axis)); }
ArrayPtr argsort(const array& a, std::int32_t axis) { return boxed(mx::argsort(a, axis)); }

ArrayPtr take_along_axis(const array& a, const array& indices, std::int32_t axis) {
  return boxed(mx::take_along_axis(a, indices, axis));
}

ArrayPtr scatter_add_axis(const array& a, const array& indices, const array& values, std::int32_t axis) {
  return boxed(mx::scatter_add_axis(a, indices, values, axis));
}

ArrayPtr transpose(const array& a, I32s axes) { return boxed(mx::transpose(a, to_ints(axes))); }

ArrayPtr expand_dims(const array& a, I32s axes) { return boxed(mx::expand_dims(a, to_ints(axes))); }
ArrayPtr squeeze(const array& a, I32s axes) { return boxed(mx::squeeze(a, to_ints(axes))); }
ArrayPtr broadcast_to(const array& a, I32s shape) { return boxed(mx::broadcast_to(a, to_shape(shape))); }

ArrayPtr flatten(const array& a, std::int32_t start_axis, std::int32_t end_axis) {
  return boxed(mx::flatten(a, start_axis, end_axis));
}

ArrayPtr contiguous(const array& a) { return boxed(mx::contiguous(a)); }

ArrayPtr pad(const array& a, I32s axes, I32s low, I32s high, const array& value) {
  return boxed(mx::pad(a, to_ints(axes), to_shape(low), to_shape(high), value, "constant"));
}

ArrayPtr view(const array& a, Dt dt) { return boxed(mx::view(a, to_dtype(dt))); }

// The fp8 (E4M3) bytes arrive as uint8: Leo's Dtype has no fp8.
ArrayPtr from_fp8(const array& a, Dt dt) { return boxed(mx::from_fp8(a, to_dtype(dt))); }

ArrayPtr stack(const ArrayList& l, std::int32_t axis) { return boxed(mx::stack(l.v, axis)); }

std::unique_ptr<ArrayList> split(const array& a, std::int32_t num_splits, std::int32_t axis) {
  return boxed_list(mx::split(a, num_splits, axis));
}

std::unique_ptr<ArrayList> split_at(const array& a, I32s indices, std::int32_t axis) {
  return boxed_list(mx::split(a, to_shape(indices), axis));
}

ArrayPtr arange(double start, double stop, double step, Dt dt) {
  return boxed(mx::arange(start, stop, step, to_dtype(dt)));
}

ArrayPtr ones(I32s shape, Dt dt) { return boxed(mx::ones(to_shape(shape), to_dtype(dt))); }

ArrayPtr full(I32s shape, double value, Dt dt) {
  auto dtype = to_dtype(dt);
  // The scalar is converted on the host straight to dtype (no float64 array, which the GPU lacks).
  return boxed(mx::full(to_shape(shape), array(value, dtype), dtype));
}

ArrayPtr rms_norm(const array& x, const array* weight, float eps) {
  return boxed(mx::fast::rms_norm(x, opt(weight), eps));
}

ArrayPtr scaled_dot_product_attention(const array& q, const array& k, const array& v, float scale,
                                      const array* sinks) {
  return boxed(mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, "", std::nullopt, opt(sinks)));
}

std::unique_ptr<StreamGuard> stream_enter(bool gpu) {
  return std::unique_ptr<StreamGuard>(
      new StreamGuard{mx::StreamContext(mx::Device(gpu ? mx::Device::gpu : mx::Device::cpu))});
}

ArrayPtr array_from_external(const std::uint8_t* p, I32s shape, Dt dt, rust::Box<ExternalOwner> owner) {
  // The deleter's copies share the holder: MLX calls the deleter once (when it frees the wrapped buffer, or
  // right after copying), which drops the owner; if MLX throws before that, the last copy's destruction
  // drops it. Either way exactly once.
  auto holder = std::make_shared<std::optional<rust::Box<ExternalOwner>>>(std::move(owner));
  auto* data = const_cast<std::uint8_t*>(p); // MLX never writes it: a wrapped buffer is not donatable
  array a(data, to_shape(shape), to_dtype(dt), [holder](void*) { holder->reset(); });
  if (a.data<void>() != data) {
    throw std::runtime_error(
        "leo: MLX copied the external memory instead of wrapping it (newBufferWithBytesNoCopy refused it)");
  }
  return boxed(std::move(a));
}

std::size_t array_data_ptr(const array& a) {
  if (!a.is_available()) throw std::invalid_argument("leo: array_data_ptr on an unevaluated array");
  return reinterpret_cast<std::size_t>(a.data<void>());
}

std::unique_ptr<Safetensors> safetensors_load(rust::Str path) {
  auto [arrays, metadata] = mx::load_safetensors(to_string(path), mx::Device(mx::Device::cpu));
  return std::unique_ptr<Safetensors>(new Safetensors{std::move(arrays), std::move(metadata)});
}

rust::Vec<rust::String> safetensors_names(const Safetensors& s) {
  rust::Vec<rust::String> out;
  for (const auto& [k, _] : s.arrays) out.push_back(rust::String(k));
  return out;
}

ArrayPtr safetensors_get(const Safetensors& s, rust::Str name) { return boxed(s.arrays.at(to_string(name))); }

rust::Vec<rust::String> safetensors_metadata(const Safetensors& s) {
  rust::Vec<rust::String> out;
  for (const auto& [k, v] : s.metadata) {
    out.push_back(rust::String(k));
    out.push_back(rust::String(v));
  }
  return out;
}

} // namespace leo
