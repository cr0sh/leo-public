// See pipelines.h. PipelineList and the pipeline_list_* functions build ahead, for the server's load; pipelines_hook,
// pipelines_record and pipelines_new are the tests' recorder. They share `seen`: what a list built is not new.
#include "leo-mlx-sys/cpp/pipelines.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <typeinfo>

#include "leo-mlx-sys/src/pipelines.rs.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/jit/includes.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/fast_primitives.h"
#include "mlx/transforms.h"
#include "tp/window_kernel.h"

namespace leo {

namespace mx = mlx::core;

namespace {

struct Use {
  std::string name, primitive;
  double ms = 0;
};

std::mutex mu;
// MLX keeps its pipelines for the process, so an address names one pipeline.
std::unordered_set<const void*> seen;
std::vector<Use> fresh;
// The uses in `fresh` from here on belong to the primitive being encoded.
std::size_t open_from = 0;

double ticks_ms(uint64_t ticks) {
  static const double scale = [] {
    mach_timebase_info_data_t t;
    mach_timebase_info(&t);
    return double(t.numer) / t.denom * 1e-6;
  }();
  return ticks * scale;
}

// MLX calls it on the encoding thread; never throws.
extern "C" void pipelines_hook(int kind, void*, const char* name, unsigned long long t0, unsigned long long a,
                               unsigned long long) {
  try {
    if (kind == LEO_MLX_PIPELINE) {
      auto* pipeline = reinterpret_cast<MTL::ComputePipelineState*>(a);
      std::lock_guard<std::mutex> lk(mu);
      if (seen.insert(pipeline).second)
        fresh.push_back({mx::metal::device(mx::Device::gpu).leo_kernel_name(pipeline), "", 0});
    } else if (kind == LEO_MLX_OP) {
      std::lock_guard<std::mutex> lk(mu);
      for (; open_from < fresh.size(); open_from++) {
        fresh[open_from].primitive = name ? name : "";
        fresh[open_from].ms = ticks_ms(mach_absolute_time() - t0);
      }
    }
  } catch (...) {
  }
}

std::string reason(NS::Error* e) { return e ? e->localizedDescription()->utf8String() : "no reason given"; }

// One kernel on the device, past MLX: its library and pipeline as MLX makes them (backend/metal/device.cpp
// build_library_, get_kernel_), dropped at once. What stays is the system's cache entry, which holds for the same
// source and options only, so the language version is MLX's get_metal_version for macOS 27.
void compile(MTL::Device* device, const PipelineList::Kernel& k) {
  auto pool = mx::metal::new_scoped_memory_pool();
  if (k.options != mx::fast::CompileOptions{}.serialize())
    throw std::invalid_argument("pipelines: " + k.name + " is not compiled with MLX's default options");
  auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
  options->setMathMode(MTL::MathModeSafe);
  options->setLanguageVersion(static_cast<MTL::LanguageVersion>((4 << 16) + 1));
  NS::Error* error = nullptr;
  auto lib = NS::TransferPtr(
      device->newLibrary(NS::String::string(k.source.c_str(), NS::ASCIIStringEncoding), options.get(), &error));
  if (!lib) throw std::runtime_error("pipelines: library of " + k.name + ": " + reason(error));
  auto function = NS::TransferPtr(lib->newFunction(NS::String::string(k.name.c_str(), NS::ASCIIStringEncoding)));
  if (!function) throw std::runtime_error("pipelines: no function " + k.name);
  auto pipeline = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
  if (!pipeline) throw std::runtime_error("pipelines: pipeline of " + k.name + ": " + reason(error));
}

void mix(std::size_t& h, std::size_t v) { h ^= v + 0x9e3779b97f4a7c15 + (h << 6) + (h >> 2); }

bool computed(const mx::array& a) { return !a.has_primitive() || a.status() != mx::array::Status::unscheduled; }

// One of MLX's own operations on the GPU: not a kernel compiled from source, a collective, or a primitive of ours.
bool mlx_operation(mx::Primitive& p) {
  const std::string_view type = typeid(p).name();
  return p.device() == mx::Device::gpu && type.starts_with("N3mlx4core") &&
         type.find("distributed") == std::string_view::npos && !dynamic_cast<mx::fast::CustomKernel*>(&p);
}

// What an operation sees of an array: its shape, and its layout as far as the graph tells it.
struct Seen {
  std::size_t exact;
  // Each dimension as 0, 1 or more, and whether there are 65,536 elements, from which MLX's copies and elementwise
  // kernels do several per thread (get_work_per_thread).
  std::size_t rough;
  bool single;  // one element, broadcast
};
using SeenArrays = std::unordered_map<std::uintptr_t, Seen>;

template <std::size_t N>
bool among(std::string_view op, const std::string_view (&names)[N]) {
  return std::find(names, names + N, op) != names + N;
}

bool is_view(std::string_view op) {
  static constexpr std::string_view names[] = {"AsStrided", "Broadcast", "ExpandDims", "Flatten",   "Reshape",  "Slice",
                                               "Split",     "Squeeze",   "Transpose",  "Unflatten", "View"};
  return among(op, names);
}

// Operations whose pipeline follows from the rough shapes. Any other (products, reductions, sorts, scans) also takes
// thresholds and alignments of single dimensions, so each of its shapes counts.
bool is_rough(std::string_view op) {
  static constexpr std::string_view names[] = {
      "Abs",        "Add",      "Arange",   "AsType",    "BitwiseAnd", "BitwiseOr", "Concatenate", "Contiguous",
      "Divide",     "Equal",    "Exp",      "FromFP8",   "Full",       "Greater",   "GreaterEqual", "LeftShift",
      "Less",       "LessEqual", "Log1p",   "LogicalAnd", "Maximum",   "Minimum",   "Multiply",    "Negative",
      "NotEqual",   "Pad",      "RightShift", "Rsqrt",   "Select",     "SliceUpdate", "Sqrt",      "Subtract"};
  return is_view(op) || among(op, names);
}

void mix_shape(Seen& s, const mx::array& a) {
  mix(s.exact, a.ndim());
  mix(s.rough, a.ndim());
  for (auto n : a.shape()) {
    mix(s.exact, std::size_t(n));
    mix(s.rough, std::size_t(std::min(n, 2)));
  }
  mix(s.rough, a.size() >= 65536);
}

// A computed array has its strides; a view the layout of what it views; any other output is contiguous.
Seen seen_of(const mx::array& a, const SeenArrays& arrays) {
  const auto type = std::size_t(a.dtype().val());
  Seen s{type, type, a.size() == 1};
  mix_shape(s, a);
  if (computed(a)) {
    s.single = a.data_size() == 1;
    for (auto stride : a.strides()) {
      mix(s.exact, std::size_t(stride));
      mix(s.rough, stride == 0);
    }
    const std::size_t layout = a.flags().contiguous | a.flags().row_contiguous << 1 | a.flags().col_contiguous << 2;
    mix(s.exact, layout);
    mix(s.rough, layout);
  } else if (auto& p = a.primitive(); mlx_operation(p) && !a.inputs().empty()) {
    bool all = true;
    for (const auto& x : a.inputs()) all &= arrays.at(x.id()).single;
    s.single |= all;
    if (is_view(p.name())) {
      const std::size_t op = std::hash<std::string_view>{}(p.name());
      const mx::array& x = a.inputs()[0];
      mix(s.exact, op);
      mix(s.exact, arrays.at(x.id()).exact);
      mix(s.rough, op);
      mix(s.rough, arrays.at(x.id()).rough);
      // which dimensions a slice cuts
      for (std::size_t d = 0; d < std::min(a.ndim(), x.ndim()); d++) mix(s.rough, a.shape(d) == x.shape(d));
    }
  }
  mix(s.exact, s.single);
  mix(s.rough, s.single);
  return s;
}

// What an operation can choose its pipeline by, but the state of its primitive: its kind, its output and its inputs.
std::size_t signature(const mx::array& a, const SeenArrays& arrays) {
  auto& p = a.primitive();
  const bool rough = is_rough(p.name());
  const auto type = std::size_t(a.dtype().val());
  Seen out{type, type, false};
  mix_shape(out, a);
  std::size_t h = rough ? out.rough : out.exact;
  mix(h, std::hash<std::string_view>{}(p.name()));
  mix(h, typeid(p).hash_code());
  for (const auto& x : a.inputs()) {
    const Seen& s = arrays.at(x.id());
    mix(h, rough ? s.rough : s.exact);
  }
  return h;
}

// Contiguous zeros in place of a computed input. All share one buffer, the largest needed so far.
mx::array zeros_like(PipelineList& l, const mx::array& a) {
  if (!l.zeros || l.zeros->nbytes() < a.nbytes()) {
    const std::size_t bytes = std::max<std::size_t>(a.nbytes(), 1 << 20);
    auto data = mx::allocator::malloc(bytes);
    std::memset(data.buffer().raw_ptr(), 0, bytes);
    l.zeros.emplace(std::move(data), mx::Shape{int(bytes)}, mx::uint8);
  }
  mx::Strides strides(a.ndim());
  int64_t stride = 1;
  for (int d = int(a.ndim()) - 1; d >= 0; d--) {
    strides[d] = stride;
    stride *= a.shape(d);
  }
  mx::array z(a.shape(), a.dtype(), nullptr, {});
  mx::array::Flags flags;
  flags.contiguous = flags.row_contiguous = true;
  const auto dims = std::count_if(a.shape().begin(), a.shape().end(), [](int n) { return n > 1; });
  flags.col_contiguous = a.size() <= 1 || dims <= 1;
  z.copy_shared_buffer(*l.zeros, strides, flags, a.size());
  z.set_status(mx::array::Status::available);
  return z;
}

mx::array copy_of(PipelineList& l, const mx::array& a, std::unordered_map<std::uintptr_t, mx::array>& copies) {
  if (computed(a)) return a;
  if (!mlx_operation(a.primitive())) return zeros_like(l, a);
  if (auto it = copies.find(a.id()); it != copies.end()) return it->second;
  std::vector<mx::array> inputs;
  for (const auto& x : a.inputs()) inputs.push_back(copy_of(l, x, copies));
  std::vector<mx::Shape> shapes;
  std::vector<mx::Dtype> dtypes;
  const auto outputs = a.outputs();
  for (const auto& o : outputs) {
    shapes.push_back(o.shape());
    dtypes.push_back(o.dtype());
  }
  auto made = mx::array::make_arrays(std::move(shapes), dtypes, a.primitive_ptr(), inputs);
  for (std::size_t i = 0; i < outputs.size(); i++) copies.emplace(outputs[i].id(), made[i]);
  return copies.at(a.id());
}

}  // namespace

std::unique_ptr<PipelineList> pipeline_list_new() { return std::make_unique<PipelineList>(); }

void pipeline_list_add(PipelineList& l, const ArrayList& outputs) {
  if (outputs.v.empty() || !outputs.v[0].has_primitive())
    throw std::invalid_argument("pipelines: not a kernel's outputs");
  const mx::array& a = outputs.v[0];
  // The names and the text CustomKernel::eval_gpu (backend/metal/custom_kernel.cpp) and WindowKernel::eval_gpu use.
  if (auto* k = dynamic_cast<const mx::fast::CustomKernel*>(&a.primitive())) {
    const auto state = k->state();
    const auto& [name, source, hash, grid, group, infos, contiguous, init, args, precompiled, shared, options] = state;
    char suffix[40];
    snprintf(suffix, sizeof suffix, "_%zx_%d", hash, options);
    std::string library = name + suffix;
    if (l.by_library.try_emplace(library, l.kernels.size()).second)
      l.kernels.push_back({name, library, mx::metal::utils() + source, options});
  } else if (auto w = tpc::window_kernel_text(a)) {
    if (l.by_library.try_emplace(w->library, l.kernels.size()).second)
      l.kernels.push_back({w->name, w->library, w->source, mx::fast::CompileOptions{}.serialize()});
  } else {
    throw std::invalid_argument(std::string("pipelines: the primitive is ") + a.primitive().name());
  }
}

void pipeline_list_graph(PipelineList& l, const ArrayList& outputs) {
  l.outputs.insert(l.outputs.end(), outputs.v.begin(), outputs.v.end());
  if (l.outputs.size() >= 1024) pipeline_list_flush(l);
}

void pipeline_list_flush(PipelineList& l) {
  SeenArrays arrays;                            // the nodes done
  std::unordered_set<std::uintptr_t> consumed;  // by a new operation, which evaluates them
  std::vector<const mx::array*> fresh;
  std::vector<std::pair<const mx::array*, bool>> stack;
  for (const auto& a : l.outputs) stack.emplace_back(&a, false);
  while (!stack.empty()) {
    auto [a, inputs_done] = stack.back();
    stack.pop_back();
    if (arrays.contains(a->id())) continue;
    if (!inputs_done && !computed(*a)) {
      stack.emplace_back(a, true);
      for (const auto& x : a->inputs()) stack.emplace_back(&x, false);
      continue;
    }
    arrays.emplace(a->id(), seen_of(*a, arrays));
    if (computed(*a) || !mlx_operation(a->primitive()) || !l.known.insert(signature(*a, arrays)).second) continue;
    fresh.push_back(a);
    for (const auto& x : a->inputs()) consumed.insert(x.id());
  }
  std::unordered_map<std::uintptr_t, mx::array> copies;
  for (const auto* a : fresh) {
    if (!consumed.contains(a->id())) l.operations.push_back(copy_of(l, *a, copies));
    // Two operations copy or not by the state of a buffer, which no graph tells: mx::contiguous when the buffer is
    // larger than the array (MLX's allocator may reuse such a one for any array), a slice update when something else
    // holds what it updates. On the shared zeros both copy, so take that form too.
    const std::string_view op = a->primitive().name();
    if (op == "Contiguous" || op == "SliceUpdate") {
      std::vector<mx::array> inputs;
      for (const auto& x : a->inputs()) inputs.push_back(zeros_like(l, x));
      l.operations.emplace_back(a->shape(), a->dtype(), a->primitive_ptr(), std::move(inputs));
    }
  }
  l.outputs.clear();
}

std::size_t pipeline_list_len(const PipelineList& l) { return l.kernels.size(); }

std::size_t pipeline_list_operations(const PipelineList& l) { return l.known.size(); }

std::unique_ptr<PipelineList> pipeline_list_renamed(const PipelineList& l, rust::Str suffix) {
  const std::string s(suffix.data(), suffix.size());
  auto out = std::make_unique<PipelineList>();
  for (auto k : l.kernels) {
    const std::string name = k.name + s;
    for (std::size_t at = 0; (at = k.source.find(k.name, at)) != std::string::npos; at += name.size())
      k.source.replace(at, k.name.size(), name);
    k.library += s;
    k.name = name;
    out->by_library.emplace(k.library, out->kernels.size());
    out->kernels.push_back(std::move(k));
  }
  return out;
}

PipelineBuild pipeline_list_build(PipelineList& l, std::size_t threads) {
  const uint64_t t0 = mach_absolute_time();
  auto& d = mx::metal::device(mx::Device::gpu);
  if (threads > 0) {
    std::atomic<std::size_t> next{0};
    std::mutex failed_mu;
    std::exception_ptr failed;
    std::vector<std::thread> workers;
    for (std::size_t t = 0; t < std::min(threads, l.kernels.size()); t++) {
      workers.emplace_back([&] {
        try {
          for (std::size_t i; (i = next++) < l.kernels.size();) compile(d.mtl_device(), l.kernels[i]);
        } catch (...) {
          std::lock_guard<std::mutex> lk(failed_mu);
          if (!failed) failed = std::current_exception();
          next = l.kernels.size();
        }
      });
    }
    for (auto& w : workers) w.join();
    if (failed) std::rethrow_exception(failed);
  }
  const uint64_t t1 = mach_absolute_time();
  for (const auto& k : l.kernels) {
    auto* lib = d.get_library(k.library, mx::fast::CompileOptions(k.options), [&] { return k.source; });
    auto* pipeline = d.get_kernel(k.name, lib);
    std::lock_guard<std::mutex> lk(mu);
    seen.insert(pipeline);
  }
  const uint64_t t2 = mach_absolute_time();
  std::size_t before;
  {
    std::lock_guard<std::mutex> lk(mu);
    before = fresh.size();
  }
  // In pieces, each dropped once it ran, so that few buffers live at once.
  while (!l.operations.empty()) {
    const auto from = l.operations.end() - std::min<std::ptrdiff_t>(32, l.operations.size());
    mx::eval(std::vector<mx::array>(std::make_move_iterator(from), std::make_move_iterator(l.operations.end())));
    l.operations.erase(from, l.operations.end());
  }
  l.zeros.reset();
  {
    std::lock_guard<std::mutex> lk(mu);
    fresh.erase(fresh.begin() + before, fresh.end());
    open_from = std::min(open_from, fresh.size());
  }
  return {ticks_ms(t1 - t0), ticks_ms(t2 - t1), ticks_ms(mach_absolute_time() - t2)};
}

void pipelines_record() {
  if (auto hook = leo_mlx_encode_hook_get(); hook && hook != &pipelines_hook)
    throw std::logic_error("pipeline recorder: MLX's encode hook is taken (the native timeline)");
  __atomic_store_n(&leo_mlx_encode_hook, &pipelines_hook, __ATOMIC_RELEASE);
}

rust::Vec<PipelineUse> pipelines_new() {
  std::lock_guard<std::mutex> lk(mu);
  rust::Vec<PipelineUse> out;
  for (const auto& u : fresh) out.push_back({rust::String(u.name), rust::String(u.primitive), u.ms});
  fresh.clear();
  open_from = 0;
  return out;
}

}  // namespace leo
