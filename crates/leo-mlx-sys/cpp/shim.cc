// The base shim over mlx::core (src/shim.rs).
#include "leo-mlx-sys/cpp/shim.h"

#include <dlfcn.h>

#include <cstring>
#include <stdexcept>

#include "leo-mlx-sys/src/shim.rs.h"
#include "mlx/allocator.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"
#include "mlx/version.h"
#include "mlx/backend/metal/jit/includes.h"

namespace leo {

namespace mx = mlx::core;

namespace {

std::unique_ptr<array> boxed(array a) { return std::make_unique<array>(std::move(a)); }

std::string to_string(rust::Str s) { return std::string(s.data(), s.size()); }

std::vector<std::string> to_strings(const rust::Vec<rust::String>& v) {
  std::vector<std::string> out;
  for (const auto& s : v) out.emplace_back(s.data(), s.size());
  return out;
}

} // namespace

mx::Dtype to_dtype(Dt dt) {
  switch (dt) {
    case Dt::Bool: return mx::bool_;
    case Dt::U8: return mx::uint8;
    case Dt::U16: return mx::uint16;
    case Dt::U32: return mx::uint32;
    case Dt::I32: return mx::int32;
    case Dt::I64: return mx::int64;
    case Dt::F16: return mx::float16;
    case Dt::BF16: return mx::bfloat16;
    case Dt::F32: return mx::float32;
  }
  throw std::invalid_argument("leo: unknown Dt");
}

mx::Shape to_shape(rust::Slice<const std::int32_t> s) { return mx::Shape(s.begin(), s.end()); }

rust::String mlx_version() { return rust::String(mx::version()); }

rust::String gpu_name() {
  return rust::String(std::get<std::string>(mx::gpu::device_info().at("device_name")));
}

rust::String mlx_image_path() {
  Dl_info info;
  if (dladdr(reinterpret_cast<const void*>(&mx::version), &info) == 0 || info.dli_fname == nullptr) {
    throw std::runtime_error("leo: dladdr found no image for mlx::core::version");
  }
  return rust::String(info.dli_fname);
}

rust::String jit_prefix() { return rust::String(mx::metal::utils()); }

std::unique_ptr<array> array_from_bytes(rust::Slice<const std::uint8_t> data,
                                        rust::Slice<const std::int32_t> shape, Dt dt) {
  auto dtype = to_dtype(dt);
  std::size_t n = dtype.size();
  for (auto d : shape) {
    if (d < 0) throw std::invalid_argument("leo: negative dimension");
    if (__builtin_mul_overflow(n, static_cast<std::size_t>(d), &n)) {
      throw std::invalid_argument("leo: shape size overflows");
    }
  }
  if (n != data.size()) throw std::invalid_argument("leo: byte count does not match shape and dtype");
  auto buf = mx::allocator::malloc(n);
  if (n > 0) std::memcpy(buf.buffer().raw_ptr(), data.data(), n);
  return boxed(array(std::move(buf), to_shape(shape), dtype));
}

std::unique_ptr<array> array_clone(const array& a) { return std::make_unique<array>(a); }

rust::Vec<std::int32_t> array_shape(const array& a) {
  rust::Vec<std::int32_t> out;
  for (auto d : a.shape()) out.push_back(d);
  return out;
}

Dt array_dtype(const array& a) {
  switch (a.dtype().val()) {
    case mx::Dtype::Val::bool_: return Dt::Bool;
    case mx::Dtype::Val::uint8: return Dt::U8;
    case mx::Dtype::Val::uint16: return Dt::U16;
    case mx::Dtype::Val::uint32: return Dt::U32;
    case mx::Dtype::Val::int32: return Dt::I32;
    case mx::Dtype::Val::int64: return Dt::I64;
    case mx::Dtype::Val::float16: return Dt::F16;
    case mx::Dtype::Val::bfloat16: return Dt::BF16;
    case mx::Dtype::Val::float32: return Dt::F32;
    default: throw std::invalid_argument("leo: dtype not supported by leo");
  }
}

rust::Vec<std::uint8_t> array_to_bytes(const array& a) {
  // A row-contiguous array is read in place once it is evaluated (eval of an already scheduled array only waits
  // for it); only other layouts (strided, transposed, broadcast) get a contiguous() copy. Why no copy: the copy is a
  // new graph node, queued on the stream behind its pending work. In the decode loop's one-step lookahead the next
  // step is already queued when a token is read, so the copy would make every token read wait for the next step
  // and cancel the lookahead (measured on two Macs: ~0.7 ms/token).
  auto c = a;
  mx::eval({c});
  if (!c.flags().row_contiguous) {
    c = mx::contiguous(c);
    mx::eval({c});
  }
  // Copy in bulk while c owns the evaluated storage, not one rust::Vec push per byte.
  if (c.nbytes() == 0) return {};
  return copy_array_bytes({c.data<std::uint8_t>(), c.nbytes()});
}

std::size_t graph_id(const array& a) { return a.id(); }
std::size_t graph_operation(const array& a) { return a.status() == array::Status::unscheduled ? a.primitive_id() : 0; }
rust::String graph_name(const array& a) {
  return a.status() == array::Status::unscheduled && a.has_primitive()
             ? rust::String(a.primitive().name()) : rust::String();
}
std::unique_ptr<ArrayList> graph_inputs(const array& a) {
  auto out = std::make_unique<ArrayList>();
  if (a.status() == array::Status::unscheduled && a.has_primitive()) out->v = a.inputs();
  return out;
}
std::unique_ptr<ArrayList> list_new() { return std::make_unique<ArrayList>(); }
std::unique_ptr<ArrayList> graph_after(const ArrayList& outputs, const array& dep) {
  auto out = std::make_unique<ArrayList>();
  out->v = mx::depends(outputs.v, {dep});
  return out;
}
void list_push(ArrayList& l, const array& a) { l.v.push_back(a); }
std::size_t list_len(const ArrayList& l) { return l.v.size(); }
std::unique_ptr<array> list_get(const ArrayList& l, std::size_t i) { return boxed(l.v.at(i)); }

void eval(const ArrayList& l) { mx::eval(l.v); }
void async_eval(const ArrayList& l) { mx::async_eval(l.v); }

// Waits for all work queued on this thread's default GPU and CPU streams (the streams `eval` and `async_eval` put
// it on). Both: MLX's distributed collectives (the JACCL all_sum / all_gather) run on the CPU stream, the model's
// ops and the TpAllSum kernels on the GPU stream, and a stream waits on the other's events. A stream this thread
// never used is skipped (peek, so none is created).
void synchronize() {
  for (auto d : {mx::Device::gpu, mx::Device::cpu}) {
    if (auto s = mx::peek_default_stream(mx::Device(d))) mx::synchronize(*s);
  }
}

bool array_is_available(const array& a) { return a.is_available(); }

std::size_t active_memory() { return mx::get_active_memory(); }
std::size_t cache_memory() { return mx::get_cache_memory(); }
std::size_t peak_memory() { return mx::get_peak_memory(); }
void reset_peak_memory() { mx::reset_peak_memory(); }
std::size_t set_cache_limit(std::size_t limit) { return mx::set_cache_limit(limit); }
void clear_cache() { mx::clear_cache(); }

std::unique_ptr<array> reshape(const array& a, rust::Slice<const std::int32_t> shape) {
  return boxed(mx::reshape(a, to_shape(shape)));
}

std::unique_ptr<array> slice(const array& a, rust::Slice<const std::int32_t> start,
                             rust::Slice<const std::int32_t> stop,
                             rust::Slice<const std::int32_t> strides) {
  return boxed(mx::slice(a, to_shape(start), to_shape(stop), to_shape(strides)));
}

std::unique_ptr<array> slice_update(const array& src, const array& update,
                                    rust::Slice<const std::int32_t> start,
                                    rust::Slice<const std::int32_t> stop,
                                    rust::Slice<const std::int32_t> strides) {
  return boxed(mx::slice_update(src, update, to_shape(start), to_shape(stop), to_shape(strides)));
}

std::unique_ptr<array> concatenate(const ArrayList& l, std::int32_t axis) {
  return boxed(mx::concatenate(l.v, axis));
}

std::unique_ptr<array> astype(const array& a, Dt dt) { return boxed(mx::astype(a, to_dtype(dt))); }

std::unique_ptr<array> take(const array& a, const array& indices, std::int32_t axis) {
  return boxed(mx::take(a, indices, axis));
}

std::unique_ptr<array> add(const array& a, const array& b) { return boxed(mx::add(a, b)); }
std::unique_ptr<array> multiply(const array& a, const array& b) { return boxed(mx::multiply(a, b)); }

std::unique_ptr<array> argmax(const array& a, std::int32_t axis, bool keepdims) {
  return boxed(mx::argmax(a, axis, keepdims));
}

std::unique_ptr<array> logsumexp(const array& a, std::int32_t axis, bool keepdims) {
  return boxed(mx::logsumexp(a, axis, keepdims));
}

std::unique_ptr<array> zeros(rust::Slice<const std::int32_t> shape, Dt dt) {
  return boxed(mx::zeros(to_shape(shape), to_dtype(dt)));
}

std::unique_ptr<MetalKernel> metal_kernel_new(rust::Str name, const rust::Vec<rust::String>& inputs,
                                              const rust::Vec<rust::String>& outputs, rust::Str source,
                                              rust::Str header, bool row_contiguous, bool atomic_outputs) {
  return std::make_unique<MetalKernel>(MetalKernel{mx::fast::metal_kernel(
      to_string(name), to_strings(inputs), to_strings(outputs), to_string(source), to_string(header),
      row_contiguous, atomic_outputs)});
}

std::unique_ptr<KernelArgs> kernel_args_new() { return std::make_unique<KernelArgs>(); }
void add_input(KernelArgs& k, const array& a) { k.inputs.push_back(a); }

void add_output(KernelArgs& k, rust::Slice<const std::int32_t> shape, Dt dt) {
  k.out_shapes.push_back(to_shape(shape));
  k.out_dtypes.push_back(to_dtype(dt));
}

void add_template_int(KernelArgs& k, rust::Str name, std::int32_t v) {
  k.tmpl.emplace_back(to_string(name), mx::fast::TemplateArg(static_cast<int>(v)));
}

void add_template_bool(KernelArgs& k, rust::Str name, bool v) {
  k.tmpl.emplace_back(to_string(name), mx::fast::TemplateArg(v));
}

void add_template_dtype(KernelArgs& k, rust::Str name, Dt v) {
  k.tmpl.emplace_back(to_string(name), mx::fast::TemplateArg(to_dtype(v)));
}

void set_launch(KernelArgs& k, std::int32_t gx, std::int32_t gy, std::int32_t gz, std::int32_t tx,
                std::int32_t ty, std::int32_t tz) {
  k.grid = {gx, gy, gz};
  k.threadgroup = {tx, ty, tz};
}

void set_init(KernelArgs& k, float v) { k.init = v; }

std::unique_ptr<ArrayList> metal_kernel_call(const MetalKernel& k, const KernelArgs& args) {
  auto out = std::make_unique<ArrayList>();
  out->v = k.f(args.inputs, args.out_shapes, args.out_dtypes, args.grid, args.threadgroup, args.tmpl,
               args.init, /*verbose=*/false, {});
  return out;
}

} // namespace leo
