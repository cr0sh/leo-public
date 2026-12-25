// The RDMA transport behind TpAllSum and the fused kernels: the GPU-spin windows, verbs
// and proxy threads as a process-wide context inside the MLX extension, independent of
// mx.distributed.
//
//   links    one per RDMA device (Config.devices: link 0, and link 1 when two are given), each with its own
//            UC QP, keep-alive QP, window, seq space and proxy thread, and one message length (a UC receive
//            takes only a message of the length it was posted for): link 0 carries LL messages (the fused
//            kernels, every TpAllSum below TPC_DENSE_MIN rows, and a split TpAllSum's first rows), link 1 dense
//            ones (a split TpAllSum's other rows; tpc_shared.h).
//   window   per link: posix_memalign -> memset -> ibv_reg_mr on that link's device -> mlx::core::array(void*,
//            ...) (no-copy MTLBuffer via allocator::make_buffer; since mlx 0.32.5 not in MLX's residency set,
//            the MR pins it and every dispatch binds it directly); never freed.
//   proxy    one thread per link (QoS USER_INTERACTIVE): spins on the doorbell words the GPU stores,
//            ibv_post_send, reaps both CQs, stores the arrival words, re-posts receives, watchdog, poison handling.
//   control  the TCP bootstrap connection stays open: 'A' = abort (either side), 'F' = orderly
//            end. A closed connection aborts.
//
// Threads: the thread that evaluates MLX graphs calls next_seq() from eval_gpu (all evaluations
// with sums must come from ONE thread at a time: the seq order is the encode order and must be
// the same on both ranks); every other entry point is thread-safe.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "mlx/array.h"

#include "rdma_common.h"
#include "tpc_shared.h"

namespace tpc {

struct Config {
  int rank = 0;            // 0 listens, 1 connects
  std::string peer;        // rank 1: IPv4 of rank 0 for the TCP control connection
  int port = 18541;
  uint32_t nbytes = 10240;  // payload bytes of every all_sum (one size per process pair)
  // ns: 4 dispatches of up to TPC_MAX_MSGS messages in flight; nr: the peer runs at most one dispatch ahead of
  // the re-arm rule (transport.cpp), which leaves 2 x TPC_MAX_MSGS slots of margin. Per link.
  uint32_t nr = 4 * TPC_MAX_MSGS, ns = 4 * TPC_MAX_MSGS;
  uint32_t maxpolls = 6000000;  // poll bound of every GPU spin (about 3.7e6 polls/s: about 1.6 s)
  double watchdog_ms = 5000;    // host: a send without its CQE, or a consumer without its message
  double idle_spin_ms = 200;    // proxy sleeps in 200 us steps after this long without work
  // Link keep-alive: while no all_sum is in flight on a link, its proxy sends a tiny 1-frame message on a
  // second UC QP of that link whenever its last send is this old (0 = off; both ranks must agree on on/off).
  // A sparse link pays ~4 us more per message (an earlier link study). Costs one more QP (2 CQs, 1 MR) per
  // link: with JACCL's QP on the same device that is all 3 a device allows; create_qp fails (init throws)
  // otherwise.
  double keepalive_us = 0;
  uint32_t keepalive_bytes = 64;
  double boot_timeout_s = 120;
  // RDMA devices to the peer, one link each (1 or 2; both ranks must agree on the count).
  std::vector<std::string> devices = {"rdma_en4"};
  int gid_index = 1;
};

// Wrap [base, base + len) as an MLX uint32 array without a copy; throws when MLX copied
// instead (array(void*, ...) silently falls back to a copy when the wrap fails).
mlx::core::array wrap_no_copy(void* base, size_t len);

class Context {
 public:
  // Process-wide instance: created once by create(), never destroyed (the windows, their MRs and
  // MTLBuffers must outlive every command buffer; never free/re-register an MR).
  static Context* instance();
  static Context& require();
  static Context& create(const Config& cfg);

  const Config& config() const { return cfg_; }
  const tpc_layout& layout() const { return L_; }  // every link's window has this layout
  uint32_t links() const { return static_cast<uint32_t>(links_.size()); }
  // Link `link`'s window (link 0: the fused kernels' window).
  mlx::core::array& window(uint32_t link = 0);

  // The first of the `count` consecutive seqs on `link` of the all_sum being encoded (from 1 per link; count = its
  // messages on that link). Throws when the context has failed or ended.
  uint32_t next_seq(uint32_t count = 1, uint32_t link = 0);
  uint32_t encoded(uint32_t link = 0) const;

  bool ok() const { return !failed_.load() && !ended_.load(); }
  // Throws with the abort reason when the context failed (also looks at the poison word).
  void check();
  void abort(const std::string& why, uint32_t seq = 0);
  void shutdown();
  // Failure test: link `link`'s proxy stops serving doorbells from seq on (silently), as a hung peer would.
  void inject_hang(uint32_t link, uint32_t seq);
  // Failure test: link `link`'s proxy serves doorbell `seq` but never posts it, as a message lost on the wire.
  void inject_drop(uint32_t link, uint32_t seq);

  std::string stats_json();

 private:
  struct Link;
  struct Hists;

  explicit Context(const Config& cfg);
  void open_link(Link& k, uint32_t index);
  void connect_link(Link& k);
  void probe_link(Link& k);
  void proxy_loop(Link& k);
  void control_loop();
  void on_poison();
  uint32_t wload0(uint32_t idx) const;

  Config cfg_;
  tpc_layout L_{};
  std::vector<std::unique_ptr<Link>> links_;
  int fd_ = -1;

  std::thread control_;
  std::atomic<bool> failed_{false}, ended_{false}, stop_{false}, peer_finished_{false}, peer_abort_seen_{false},
      poison_handled_{false};
  std::atomic<uint64_t> lost_wakeups_{0}, late_peers_{0}, transport_timeouts_{0}, unclassified_timeouts_{0},
      ring_skew_{0};
  mutable std::mutex mu_;  // fail_reason_ vs stats_json
  std::string fail_reason_;
  uint32_t fail_seq_ = 0;
};

}  // namespace tpc
