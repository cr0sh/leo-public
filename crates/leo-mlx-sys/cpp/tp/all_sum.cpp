// TpAllSum: see all_sum.h. eval_gpu encodes one kernel into MLX's current command buffer through
// metal::get_command_encoder(stream): no command buffer or queue of our own, and no
// CommandEncoder::commit here (commit timing stays with MLX_MAX_OPS_PER_BUFFER and the evals).
//
// What MLX does with the dispatch (mlx v0.33.0, backend/metal/device.cpp): CommandEncoder tracks
// inputs and outputs per MTLBuffer and inserts a memoryBarrier before a dispatch that touches a
// buffer an earlier dispatch of the epoch wrote. The window is registered as an OUTPUT, so MLX
// itself serialises consecutive all_sums (the ring re-arm rule in transport.cpp relies on it);
// x and out get the usual barriers against the kernels that make x and use out.
#include "all_sum.h"

#include <dlfcn.h>

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"

#include "signpost.h"
#include "transport.h"

namespace tpc {

namespace {

using namespace mlx::core;

// Directory of this extension, where its metallib lives (as oMLX's custom kernels find theirs).
std::string binary_dir() {
  static std::string dir = []() {
    Dl_info info;
    if (!dladdr(reinterpret_cast<void*>(&binary_dir), &info))
      throw std::runtime_error("[tpc] unable to locate the extension binary");
    return std::filesystem::path(info.dli_fname).parent_path().string();
  }();
  return dir;
}

// Index of the dtype's kernel (0 bfloat16, 1 float16, 2 float32), or -1.
int dtype_index(Dtype t) {
  if (t == bfloat16) return 0;
  if (t == float16) return 1;
  if (t == float32) return 2;
  return -1;
}

// Pipeline states, resolved once (MLX caches them by name, but the look-up by string is not free
// on the encode path): [dtype_index] tpc_one, [3 + dtype_index] tpc_two.
MTL::ComputePipelineState* const* kernels() {
  static MTL::ComputePipelineState* k[6] = {};
  static bool ready = [] {
    auto& d = metal::device(Device::gpu);
    auto* lib = d.get_library("tpc_kernels", binary_dir());
    const char* names[6] = {"tpc_one_bfloat16", "tpc_one_float16", "tpc_one_float32",
                            "tpc_two_bfloat16", "tpc_two_float16", "tpc_two_float32"};
    for (int i = 0; i < 6; i++) k[i] = d.get_kernel(names[i], lib);
    return true;
  }();
  (void)ready;
  return k;
}

// Fixed windows, seqs and rings instead of the transport's: the host-only test of the kernels (no peer).
// send_off / recv_off: the rings' first slots (the same in both windows); slots: ring slots of each (ns = nr);
// stride: bytes between slots; links: the rows split as the transport with that many links splits them, link 1's
// from seq1 in the third input.
struct UnitParams {
  uint32_t seq;
  int64_t send_off, recv_off;
  uint32_t maxpolls, msgs, slots, stride;
  uint32_t seq1, links;
};

// Messages of a payload: its bytes over one message's (the context's nbytes), or 0 when it is not a whole
// number of messages between 1 and TPC_MAX_MSGS.
uint32_t messages(size_t nbytes, uint32_t per) {
  if (per == 0 || nbytes % per) return 0;
  size_t m = nbytes / per;
  return m >= 1 && m <= TPC_MAX_MSGS ? static_cast<uint32_t>(m) : 0;
}

class TpAllSum : public Primitive {
 public:
  explicit TpAllSum(Stream s, std::optional<UnitParams> unit = std::nullopt) : Primitive(s), unit_(unit) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("[tpc] TpAllSum has no CPU path: evaluate it on a GPU stream");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    const array& x = inputs[0];
    array& out = outputs[0];
    if (!x.flags().row_contiguous) throw std::runtime_error("[tpc] TpAllSum: the input is not row-contiguous");
    uint32_t seq = 0, seq1 = 0, maxpolls, msgs, ns, nr, stride, links;
    int64_t send_off, recv_off;
    array *win, *win1;
    if (unit_) {
      seq = unit_->seq, seq1 = unit_->seq1, maxpolls = unit_->maxpolls, send_off = unit_->send_off;
      recv_off = unit_->recv_off, msgs = unit_->msgs, ns = nr = unit_->slots, stride = unit_->stride;
      links = unit_->links;
      win = const_cast<array*>(&inputs[1]);
      win1 = const_cast<array*>(&inputs[2]);
    } else {
      auto& ctx = Context::require();
      const tpc_layout& L = ctx.layout();
      msgs = messages(x.nbytes(), L.nbytes);
      if (msgs == 0) throw std::runtime_error("[tpc] TpAllSum: payload size changed");
      links = ctx.links();
      maxpolls = ctx.config().maxpolls;
      send_off = static_cast<int64_t>(L.off_send);
      recv_off = static_cast<int64_t>(L.off_recv);
      ns = L.ns, nr = L.nr, stride = L.stride;
      win = &ctx.window(0);
      win1 = &ctx.window(links > 1 ? 1 : 0);
    }
    // Rows 0 .. h - 1 LL on link 0, the rest dense on link 1 (tpc_shared.h): the same split on both ranks.
    const uint32_t h = tpc_split(msgs, links);
    if (!unit_) {
      // seqs = encode order, per link: both ranks evaluate the same graph in the same order. Throws when the
      // context has failed, before anything is encoded.
      auto& ctx = Context::require();
      if (h > 0) seq = ctx.next_seq(h, 0);
      if (h < msgs) seq1 = ctx.next_seq(msgs - h, 1);
    }
    out.set_data(allocator::malloc(out.nbytes()));

    const uint32_t n = static_cast<uint32_t>(x.size()) / msgs;
    const uint32_t lines = (n * static_cast<uint32_t>(x.itemsize()) + 7u) / 8u;
    const uint32_t frames = (lines + TPC_TG - 1) / TPC_TG;
    auto& enc = metal::get_command_encoder(stream());
    struct Pending {
      uint64_t token = 0;
      ~Pending() {
        if (token) signpost::end(token);
      }
    } pending;
    if (signpost::on() && !unit_) {
      static std::atomic<uint64_t> calls{0};
      if (calls.fetch_add(1, std::memory_order_relaxed) % 64 == 0) {
        // First encoded sequence on its link, like native-timeline's tpc_encode id.
        const uint64_t id = h ? seq : (1ull << 32) + seq1;
        pending.token = signpost::begin("tpc_all_sum", id, 0, msgs);
      }
    }
    if (h == msgs) {
      tpc_params p = {seq, lines, n, maxpolls, msgs, frames, stride / TPC_LINE, ns, nr};
      enc.set_compute_pipeline_state(kernels()[dtype_index(x.dtype())]);
      enc.set_output_array(*win, 0);  // control words: frame doorbells, poison
      enc.set_output_array(*win, 1);  // stats block (atomics)
      enc.set_output_array(*win, 2, send_off);  // send ring
      enc.set_input_array(*win, 3, recv_off);   // receive ring
      enc.set_input_array(x, 4);
      enc.set_output_array(out, 5);
      enc.set_bytes(p, 6);
    } else {
      // Both windows are outputs: MLX serialises this dispatch against every earlier one that wrote either (the
      // re-arm rule of each link relies on it).
      tpc_dense_params p = {seq, seq1, h, lines, n, maxpolls, msgs, frames, stride / TPC_LINE, ns, nr};
      enc.set_compute_pipeline_state(kernels()[3 + dtype_index(x.dtype())]);
      enc.set_output_array(*win, 0);   // link 0: control words (doorbells, poison)
      enc.set_output_array(*win, 1);   // stats block (atomics), link 0's
      enc.set_output_array(*win1, 2);  // link 1: control words, arrival words
      enc.set_output_array(*win, 3, send_off);
      enc.set_input_array(*win, 4, recv_off);
      enc.set_output_array(*win1, 5, send_off);
      enc.set_input_array(*win1, 6, recv_off);
      enc.set_input_array(x, 7);
      enc.set_output_array(out, 8);
      enc.set_bytes(p, 9);
    }
    enc.dispatch_threadgroups(MTL::Size(msgs * frames, 1, 1), MTL::Size(TPC_TG, 1, 1));
    if (pending.token) {
      enc.get_command_buffer()->addCompletedHandler([token = pending.token](MTL::CommandBuffer* cb) {
        signpost::end(token, 0, (uint64_t)cb->status());
      });
      pending.token = 0;
    }
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override { return {inputs[0].shape()}; }

  DEFINE_NAME(TpAllSum)
  // is_equivalent stays false (the default): two all_sums are two hand-offs, never merged.

 private:
  std::optional<UnitParams> unit_;
};

}  // namespace

array all_sum(const array& x, StreamOrDevice s_) {
  auto& ctx = Context::require();
  if (!ctx.ok()) ctx.check();
  auto s = to_stream(s_);
  if (s.device != Device::gpu) throw std::invalid_argument("[tpc] all_sum needs a GPU stream");
  if (dtype_index(x.dtype()) < 0) throw std::invalid_argument("[tpc] all_sum: dtype must be bfloat16, float16 or float32");
  if (messages(x.nbytes(), ctx.layout().nbytes) == 0)
    throw std::invalid_argument("[tpc] all_sum: x has " + std::to_string(x.nbytes()) + " bytes, not 1 ... " +
                                std::to_string(TPC_MAX_MSGS) + " messages of the context's " +
                                std::to_string(ctx.layout().nbytes));
  return array(x.shape(), x.dtype(), std::make_shared<TpAllSum>(s), {x});
}

array all_sum_unit(const array& x, const array& window, const array& window1, uint32_t seq, uint32_t seq1,
                   int64_t send_off, int64_t recv_off, uint32_t maxpolls, uint32_t msgs, uint32_t slots,
                   uint32_t stride, uint32_t links) {
  if (dtype_index(x.dtype()) < 0) throw std::invalid_argument("[tpc] all_sum_unit: dtype");
  if (msgs < 1 || msgs > TPC_MAX_MSGS || x.size() % msgs || slots < 1 || stride % TPC_LINE)
    throw std::invalid_argument("[tpc] all_sum_unit: msgs / slots / stride");
  if (links < 1 || links > TPC_MAX_LINKS) throw std::invalid_argument("[tpc] all_sum_unit: links");
  auto s = to_stream(StreamOrDevice{});
  return array(x.shape(), x.dtype(),
               std::make_shared<TpAllSum>(s, UnitParams{seq, send_off, recv_off, maxpolls, msgs, slots, stride, seq1,
                                                        links}),
               {x, window, window1});
}

uint32_t split(uint32_t msgs, uint32_t links) { return tpc_split(msgs, links); }

void warm_kernels() { kernels(); }

}  // namespace tpc
