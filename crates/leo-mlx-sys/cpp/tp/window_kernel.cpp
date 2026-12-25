// WindowKernel: see window_kernel.h. It mirrors MLX v0.33.0's CustomKernel::eval_gpu
// (backend/metal/custom_kernel.cpp): the same library call (Device::get_library with the default
// CompileOptions, source = metal::utils() + the generated kernel source), the same input / output
// binding and dispatch_threads with min(threadgroup, grid). Then the window: set_output_array, so
// MLX's hazard tracking sees the window as written by this dispatch (device.cpp:419-444), and the
// seq is taken at encode time (as TpAllSum::eval_gpu does), not at graph build.
#include "window_kernel.h"

#include <atomic>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "mlx/allocator.h"
#include "mlx/backend/common/custom_kernel.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

#include "transport.h"

namespace tpc {

namespace {

using namespace mlx::core;

std::string& jit_prefix() {
  static std::string p;
  return p;
}

Dtype parse_dtype(const std::string& s) {
  if (s == "bfloat16") return bfloat16;
  if (s == "float16") return float16;
  if (s == "float32") return float32;
  if (s == "int32") return int32;
  if (s == "uint32") return uint32;
  if (s == "uint8") return uint8;
  throw std::invalid_argument("[tpc] window_kernel: unsupported output dtype " + s);
}

class WindowKernel : public Primitive {
 public:
  WindowKernel(Stream s, std::string name, std::string source, std::tuple<int, int, int> grid,
               std::tuple<int, int, int> tg, int role, bool unit, size_t n_kernel_inputs,
               std::shared_ptr<std::atomic<uint32_t>> producer_seq, uint32_t seq, uint64_t send_off,
               uint64_t recv_off, uint32_t maxpolls, uint32_t count_per_tg, uint32_t messages, uint32_t unit_stride,
               uint32_t unit_slots)
      : Primitive(s), name_(std::move(name)), source_(std::move(source)), grid_(grid), tg_(tg), role_(role),
        unit_(unit), n_kernel_inputs_(n_kernel_inputs), producer_seq_(std::move(producer_seq)), seq_fixed_(seq),
        send_off_(send_off), recv_off_(recv_off), maxpolls_(maxpolls), count_per_tg_(count_per_tg),
        messages_(messages), unit_stride_(unit_stride), unit_slots_(unit_slots),
        seq_(std::make_shared<std::atomic<uint32_t>>(0)) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("[tpc] WindowKernel has no CPU path");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    if (jit_prefix().empty()) throw std::runtime_error("[tpc] window_kernel: set_jit_prefix() was not called");

    // seq and the window: from the context (encode order), or as given (unit tests)
    uint32_t seq;
    uint64_t slot_off;
    uint32_t maxpolls, stride, nslots;
    array* win;  // bound as an output: the kernel writes it
    if (unit_) {
      seq = seq_fixed_;
      slot_off = role_ == ROLE_PRODUCE ? send_off_ : recv_off_;
      maxpolls = maxpolls_;
      stride = unit_stride_;
      nslots = unit_slots_;
      win = const_cast<array*>(&inputs.back());
    } else {
      auto& ctx = Context::require();
      const tpc_layout& L = ctx.layout();
      if (role_ == ROLE_PRODUCE) {
        seq = ctx.next_seq(messages_);  // throws when the context failed: nothing is encoded then
      } else {
        seq = producer_seq_ ? producer_seq_->load(std::memory_order_acquire) : 0;
        if (seq == 0) throw std::runtime_error("[tpc] window_kernel: consumer encoded before its producer");
        if (!ctx.ok()) ctx.check();
      }
      slot_off = role_ == ROLE_PRODUCE ? tpc_send_off(&L, seq) : tpc_recv_off(&L, seq);
      maxpolls = ctx.config().maxpolls;
      stride = L.stride / TPC_LINE;
      nslots = role_ == ROLE_PRODUCE ? L.ns : L.nr;
      win = &ctx.window();
    }
    seq_->store(seq, std::memory_order_release);

    for (auto& out : outputs) out.set_data(allocator::malloc(out.nbytes()));

    auto* lib = d.get_library(library(), fast::CompileOptions{}, [this] { return jit_prefix() + source_; });
    auto* kernel = d.get_kernel(name_, lib);
    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(kernel);
    int index = 0;
    for (size_t i = 0; i < n_kernel_inputs_; i++) {
      const array& in = inputs[i];
      if (!in.flags().row_contiguous)
        throw std::runtime_error("[tpc] window_kernel: input " + std::to_string(i) + " is not row-contiguous");
      enc.set_input_array(in, index++);
    }
    for (auto& out : outputs) enc.set_output_array(out, index++);
    const auto [gx, gy, gz] = grid_;
    const auto [tx, ty, tz] = tg_;
    // ntg: how many leo_fk_produce calls complete the dispatch's messages (threadgroups x producers per threadgroup)
    tpc_fk_params p = {seq, maxpolls,
                       static_cast<uint32_t>(((gx + tx - 1) / tx) * ((gy + ty - 1) / ty) * ((gz + tz - 1) / tz)) * count_per_tg_,
                       0u, messages_, stride, nslots};
    enc.set_output_array(*win, index);                                      // control words
    enc.set_output_array(*win, index + 1);                                  // atomics (stats, counter)
    enc.set_output_array(*win, index + 2, static_cast<int64_t>(slot_off));  // send / receive slot
    enc.set_bytes(p, index + 3);
    auto tg_size = tx * ty * tz;
    if (tg_size > static_cast<int>(kernel->maxTotalThreadsPerThreadgroup()))
      throw std::invalid_argument("[tpc] window_kernel: threadgroup larger than the pipeline allows");
    enc.dispatch_threads(MTL::Size(gx, gy, gz), MTL::Size(std::min(tx, gx), std::min(ty, gy), std::min(tz, gz)));
  }

  std::shared_ptr<std::atomic<uint32_t>> seq_cell() const { return seq_; }

  KernelText text() const { return {name_, library(), jit_prefix() + source_}; }

  DEFINE_NAME(WindowKernel)
  // is_equivalent stays false: two fused hand-offs are never merged.

 private:
  std::string library() const { return "leo_fk_" + std::to_string(std::hash<std::string>{}(source_)); }

  std::string name_, source_;
  std::tuple<int, int, int> grid_, tg_;
  int role_;
  bool unit_;
  size_t n_kernel_inputs_;
  std::shared_ptr<std::atomic<uint32_t>> producer_seq_;
  uint32_t seq_fixed_;
  uint64_t send_off_, recv_off_;
  uint32_t maxpolls_;
  uint32_t count_per_tg_;
  uint32_t messages_, unit_stride_, unit_slots_;
  std::shared_ptr<std::atomic<uint32_t>> seq_;
};

}  // namespace

void set_jit_prefix(const std::string& prefix) { jit_prefix() = prefix; }

std::optional<KernelText> window_kernel_text(const array& output) {
  auto* k = output.has_primitive() ? dynamic_cast<const WindowKernel*>(&output.primitive()) : nullptr;
  return k ? std::optional(k->text()) : std::nullopt;
}

std::vector<array> window_kernel(const std::string& name, const std::string& source, const std::vector<array>& inputs,
                                 const std::vector<std::vector<int>>& output_shapes,
                                 const std::vector<std::string>& output_dtypes, std::tuple<int, int, int> grid,
                                 std::tuple<int, int, int> threadgroup, int role, const std::optional<array>& window,
                                 const std::optional<array>& producer, uint32_t seq, uint64_t send_off,
                                 uint64_t recv_off, uint32_t maxpolls, uint32_t count_per_tg, uint32_t messages,
                                 uint32_t unit_stride, uint32_t unit_slots) {
  if (count_per_tg == 0) throw std::invalid_argument("[tpc] window_kernel: count_per_tg must be >= 1");
  if (messages == 0 || messages > TPC_MAX_MSGS)
    throw std::invalid_argument("[tpc] window_kernel: 1 ... TPC_MAX_MSGS messages per dispatch");
  if (role != ROLE_PRODUCE && role != ROLE_CONSUME) throw std::invalid_argument("[tpc] window_kernel: role");
  if (output_shapes.size() != output_dtypes.size() || output_shapes.empty())
    throw std::invalid_argument("[tpc] window_kernel: output shapes / dtypes");
  const bool unit = window.has_value();
  std::shared_ptr<std::atomic<uint32_t>> producer_seq;
  if (!unit) {
    auto& ctx = Context::require();
    if (!ctx.ok()) ctx.check();
    if (role == ROLE_CONSUME) {
      if (!producer) throw std::invalid_argument("[tpc] window_kernel: a consumer needs its producer's output");
      auto prim = std::dynamic_pointer_cast<WindowKernel>(producer->primitive_ptr());
      if (!prim) throw std::invalid_argument("[tpc] window_kernel: `producer` is not a window kernel output");
      producer_seq = prim->seq_cell();
    }
  }
  std::vector<array> all = inputs;
  if (unit) all.push_back(*window);
  std::vector<Shape> shapes;
  std::vector<Dtype> dtypes;
  for (size_t i = 0; i < output_shapes.size(); i++) {
    shapes.emplace_back(output_shapes[i].begin(), output_shapes[i].end());
    dtypes.push_back(parse_dtype(output_dtypes[i]));
  }
  auto s = to_stream(StreamOrDevice{});  // the default stream, as all_sum (the harness's generation stream)
  if (s.device != Device::gpu) throw std::invalid_argument("[tpc] window_kernel needs a GPU stream");
  return array::make_arrays(std::move(shapes), std::move(dtypes),
                            std::make_shared<WindowKernel>(s, name, source, grid, threadgroup, role, unit,
                                                           inputs.size(), producer_seq, seq, send_off, recv_off,
                                                           maxpolls, count_per_tg, messages, unit_stride,
                                                           unit_slots),
                            std::move(all));
}

}  // namespace tpc
