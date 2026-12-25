// The transport: see transport.h. The proxy loop, the ring rule, the abort and poison handling are
// those of earlier RDMA experiments, turned into a
// service: no observer thread, no expected values, watchdogs that only fire while an all_sum is
// pending, reduced to what the runtime uses. The links, the dense format and its arrival words are Leo's.
#include "transport.h"

#include <poll.h>
#include <pthread.h>
#include <sys/qos.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "stats.h"
#include "timeline.h"

namespace tpc {

namespace {

Context* g_ctx = nullptr;
std::mutex g_create_mu;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("[tpc] " + what); }

inline uint64_t ns_of(uint64_t ticks) { return (uint64_t)ticks_to_ns(ticks); }

// What both ranks must agree on before the first message.
struct Hello {
  uint32_t magic, nbytes, msg, nr, ns, rank, keepalive, links, dense_min, share_num, share_den, format;
};
constexpr uint32_t kHelloMagic = 0x4B545033u;  // "KTP3": refuses a peer running an older build
constexpr uint32_t kFormat = 3;                // link 0 LL, link 1 dense (raw row + {seq, seq} trailer, arrival words)
constexpr uint32_t kKaRing = 256;              // keep-alive receives kept posted
constexpr uint32_t kKaMaxInFlight = 64;        // keep-alive sends without their CQE
constexpr double kProbeTimeoutS = 10;          // how long a link may take to deliver its boot probe message

// After a GPU spin timeout the proxy keeps reaping the recv CQ this long before it classifies.
constexpr double kPoisonDrainMs = 20.0;

// The timeline's id of a message: its seq, link 1's with 2^32 added.
inline uint64_t tl_id(uint32_t link, uint32_t seq) { return (uint64_t)link << 32 | seq; }

}  // namespace

struct Context::Hists {
  hist period;    // doorbell(i) - doorbell(i-1): one chained all_sum including its kernels
  hist proxy;     // doorbell seen -> ibv_post_send returned
  hist send_cqe;  // post -> send CQE (a UC send completes when the peer took the data)
};

// One RDMA device to the peer: its QPs, its window and seq space, its proxy thread and counters.
struct Context::Link {
  uint32_t index = 0;
  std::string dev;
  RdmaCtx R{};               // the message QP
  ibv_mr* mr = nullptr;      // the window's MR
  RdmaCtx K{};               // keep-alive QP (same device and PD as R), when keepalive_us > 0
  ibv_mr* ka_mr = nullptr;   // 2 pages: [0] dummy send source, [1] dummy receive sink
  uint8_t* ka_buf = nullptr;
  uint8_t* W = nullptr;
  mlx::core::array* win = nullptr;  // heap: never destroyed
  std::thread proxy;
  std::atomic<bool> proxy_exited{false};
  std::atomic<uint32_t> encoded{0}, db_seen{0}, sent{0}, scqe{0}, rcqe{0}, reposted{0}, inject_hang{0}, inject_drop{0};
  std::atomic<uint32_t> recv_lowwater{0xFFFFFFFFu};
  std::atomic<uint64_t> host_timeouts{0}, cqe_errors{0}, send_overrun{0}, post_errors{0}, posted_anoms{0},
      proxy_sleeps{0}, ka_sent{0}, ka_recv{0};
  // when this link's proxy first saw the poison word, and how many recv CQEs it had reaped then; when the poisoned
  // seq's CQE came after it (on_poison)
  std::atomic<uint32_t> poison_rcqe{0};
  std::atomic<uint64_t> poison_t{0}, late_t{0};
  uint32_t len = 0;  // the link's one message length (link 0 LL, link 1 dense): sends, receives and the probe
  Hists H;

  uint32_t wload(uint32_t idx) const { return __atomic_load_n((uint32_t*)(W + 4 * (size_t)idx), __ATOMIC_ACQUIRE); }
  void wstore(uint32_t idx, uint32_t v) { __atomic_store_n((uint32_t*)(W + 4 * (size_t)idx), v, __ATOMIC_RELEASE); }
};

mlx::core::array wrap_no_copy(void* base, size_t len) {
  using namespace mlx::core;
  if (len % 4 != 0 || len / 4 > 0x7FFFFFFFu) fail("wrap_no_copy: bad length");
  array a(base, Shape{static_cast<ShapeElem>(len / 4)}, uint32, [](void*) {});
  // array(void*, ...) calls allocator::make_buffer (newBufferWithBytesNoCopy) and, when that
  // returns nothing, silently allocates and COPIES. A copy would detach the GPU from the MR.
  if (a.data<void>() != base) fail("the window was copied instead of wrapped (no-copy MTLBuffer failed)");
  return a;
}

Context* Context::instance() { return g_ctx; }

Context& Context::require() {
  if (!g_ctx) fail("not initialised: init the transport first");
  return *g_ctx;
}

Context& Context::create(const Config& cfg) {
  std::lock_guard<std::mutex> lk(g_create_mu);
  if (g_ctx) fail("already initialised (one context per process: an MR is never re-registered)");
  g_ctx = new Context(cfg);
  return *g_ctx;
}

uint32_t Context::wload0(uint32_t idx) const { return links_[0]->wload(idx); }

mlx::core::array& Context::window(uint32_t link) {
  if (link >= links_.size()) fail("window: no link " + std::to_string(link));
  return *links_[link]->win;
}

uint32_t Context::encoded(uint32_t link) const {
  if (link >= links_.size()) fail("encoded: no link " + std::to_string(link));
  return links_[link]->encoded.load(std::memory_order_relaxed);
}

void Context::inject_drop(uint32_t link, uint32_t seq) {
  if (link >= links_.size()) fail("inject_drop: no link " + std::to_string(link));
  links_[link]->inject_drop.store(seq);
}
void Context::inject_hang(uint32_t link, uint32_t seq) {
  if (link >= links_.size()) fail("inject_hang: no link " + std::to_string(link));
  links_[link]->inject_hang.store(seq);
}

// Device, PD and the link's QPs (message, keep-alive).
void Context::open_link(Link& k, uint32_t index) {
  k.index = index;
  k.dev = cfg_.devices[index];
  hist_reset(&k.H.period);
  hist_reset(&k.H.proxy);
  hist_reset(&k.H.send_cqe);
  rdma_open_device(&k.R, k.dev.c_str());
  rdma_create_qp(&k.R, cfg_.gid_index, 4095);
  if (cfg_.keepalive_us > 0) {  // a second UC QP + 2 CQs on the same device and PD (max_qp 3 per device)
    k.K.ctx = k.R.ctx;
    k.K.pd = k.R.pd;
    k.K.port = k.R.port;
    k.K.port_attr = k.R.port_attr;
    k.K.dev_attr = k.R.dev_attr;
    try {
      rdma_create_qp(&k.K, cfg_.gid_index, 2 * kKaRing);
    } catch (const std::exception& e) {  // fail loudly: never run without it when it was asked for
      fail(std::string("keep-alive QP (one more UC QP; max_qp is 3 per device across processes, JACCL and "
                       "TpAllSum hold 2): ") + e.what());
    }
    void* kb = nullptr;
    if (posix_memalign(&kb, TPC_PAGE, 2 * TPC_PAGE)) fail("posix_memalign (keep-alive) failed");
    memset(kb, 0, 2 * TPC_PAGE);
    k.ka_mr = ibv_reg_mr(k.R.pd, kb, 2 * TPC_PAGE, IBV_ACCESS_LOCAL_WRITE);
    if (!k.ka_mr) fail(std::string("ibv_reg_mr (keep-alive): ") + strerror(errno));
    k.ka_buf = (uint8_t*)kb;
  }
}

// One message of the link's length each way on its QP before the rings are posted: a dead or misaddressed link fails
// init here.
void Context::probe_link(Link& k) {
  int rc = rdma_post_recv_raw(&k.R, k.W + L_.off_recv, k.len, k.mr->lkey, 0);
  if (rc) fail("probe: post recv: " + std::to_string(rc));
  char b = 'p', pb = 0;  // both receives posted before either side sends
  boot_send(fd_, &b, 1);
  boot_recv(fd_, &pb, 1, cfg_.boot_timeout_s);
  if (pb != 'p') fail("probe barrier: unexpected byte from the peer");
  rc = rdma_post_send_raw(&k.R, k.W + L_.off_send, k.len, k.mr->lkey, 0);
  if (rc) fail("probe: post send: " + std::to_string(rc));
  bool sent = false, got = false;
  const double limit_s = cfg_.boot_timeout_s < kProbeTimeoutS ? cfg_.boot_timeout_s : kProbeTimeoutS;
  const uint64_t dl = now_ticks() + ms_to_ticks(limit_s * 1000);
  ibv_wc wc;
  while (!(sent && got)) {
    if (!sent && ibv_poll_cq(k.R.scq, 1, &wc) == 1) {
      if (wc.status != IBV_WC_SUCCESS) fail(std::string("probe send CQE: ") + ibv_wc_status_str(wc.status));
      sent = true;
    }
    if (!got && ibv_poll_cq(k.R.rcq, 1, &wc) == 1) {
      if (wc.status != IBV_WC_SUCCESS || wc.byte_len != k.len)
        fail(std::string("probe recv CQE: ") + ibv_wc_status_str(wc.status) + ", byte_len " +
             std::to_string(wc.byte_len));
      got = true;
    }
    if (now_ticks() > dl)
      fail(std::string("probe: no ") + (sent ? "message from the peer" : "send completion") + " within " +
           std::to_string((int)limit_s) + " s (link down, or its address missing: docs/ops.md section 1)");
    if (!(sent && got)) usleep(50);
  }
}

// QP connection, the probe, receives pre-posted in seq order, the keep-alive QP.
void Context::connect_link(Link& k) {
  rdma_connect(&k.R, fd_, cfg_.boot_timeout_s);
  probe_link(k);
  for (uint32_t j = 1; j <= L_.nr; j++) {
    int rc = rdma_post_recv_raw(&k.R, k.W + tpc_recv_off(&L_, j), k.len, k.mr->lkey, j);
    if (rc) fail("pre-post recv " + std::to_string(j) + ": " + std::to_string(rc));
  }
  if (k.ka_mr) {
    rdma_connect(&k.K, fd_, cfg_.boot_timeout_s);
    for (uint32_t j = 0; j < kKaRing; j++) {  // all into the same sink page: the content is ignored
      int rc = rdma_post_recv_raw(&k.K, k.ka_buf + TPC_PAGE, cfg_.keepalive_bytes, k.ka_mr->lkey, j);
      if (rc) fail("pre-post keep-alive recv: " + std::to_string(rc));
    }
  }
}

Context::Context(const Config& cfg) : cfg_(cfg) {
  if (cfg.rank != 0 && cfg.rank != 1) fail("rank must be 0 or 1");
  if (cfg.ns > 256) fail("ns must be <= 256");
  if (cfg.maxpolls == 0 || cfg.watchdog_ms <= 0) fail("maxpolls and watchdog_ms must be positive");
  if (cfg.devices.empty() || cfg.devices.size() > TPC_MAX_LINKS) fail("devices: 1 or 2 RDMA devices");
  if (cfg.devices.size() == 2 && cfg.devices[0] == cfg.devices[1]) fail("devices: a device is listed twice");
  const bool ka = cfg_.keepalive_us > 0;
  if (ka && (cfg_.keepalive_bytes < 8 || cfg_.keepalive_bytes > TPC_FRAME)) fail("keepalive_bytes must be 8..4096");

  // 1. control connection (before anything else: the peer may still be starting)
  fd_ = cfg.rank == 0 ? boot_listen(cfg.port, cfg.boot_timeout_s)
                      : boot_connect(cfg.peer.c_str(), cfg.port, cfg.boot_timeout_s);
  // every error names the link's device
  auto on_link = [](Link& k, auto&& step) {
    try {
      step();
    } catch (const std::exception& e) {
      fail("link " + std::to_string(k.index) + " (" + k.dev + "): " + e.what());
    }
  };
  try {
    // 2. per link: verbs device, PD, the UC QPs with their CQs
    uint32_t max_wr = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < cfg_.devices.size(); i++) {
      links_.push_back(std::make_unique<Link>());
      Link& k = *links_.back();
      k.index = i;
      k.dev = cfg_.devices[i];
      on_link(k, [&] { open_link(k, i); });
      uint32_t w = k.R.max_recv_wr < k.R.max_send_wr ? k.R.max_recv_wr : k.R.max_send_wr;
      if (w < max_wr) max_wr = w;
    }
    if (tpc_layout_make(&L_, cfg.nbytes, cfg.nr, cfg.ns, max_wr))
      fail("layout: nbytes " + std::to_string(cfg.nbytes) + " with nr " + std::to_string(cfg.nr) + " / ns " +
           std::to_string(cfg.ns) + " does not fit " + std::to_string(max_wr) + " frames of queue");

    // 3. per link, the window: one allocation, one MR (on that link's device), one MLX array (no-copy MTLBuffer);
    // never freed
    for (auto& kp : links_) {
      Link& k = *kp;
      on_link(k, [&] {
        void* base = nullptr;
        if (posix_memalign(&base, TPC_PAGE, L_.len)) fail("posix_memalign failed");
        memset(base, 0, L_.len);  // also faults the pages in before registration
        k.mr = ibv_reg_mr(k.R.pd, base, L_.len, IBV_ACCESS_LOCAL_WRITE);
        if (!k.mr) fail(std::string("ibv_reg_mr: ") + strerror(errno));
        k.W = (uint8_t*)base;
        k.win = new mlx::core::array(wrap_no_copy(base, L_.len));
        k.wstore(TPC_I_STATS + TPC_ST_TIMEOUT_FIRST, 0xFFFFFFFFu);
        k.len = k.index == 0 ? L_.msg : L_.raw;  // link 0 LL, link 1 dense
      });
    }

    // 4. handshake, per link: QP connection, probe, receives pre-posted in seq order; then the start barrier
    Hello me = {kHelloMagic,   L_.nbytes,        L_.msg,           L_.nr, L_.ns, (uint32_t)cfg.rank, ka ? 1u : 0u,
                links(),       TPC_DENSE_MIN,    TPC_LL_SHARE_NUM, TPC_LL_SHARE_DEN, kFormat},
          peer{};
    boot_send(fd_, &me, sizeof me);
    boot_recv(fd_, &peer, sizeof peer, cfg.boot_timeout_s);
    if (peer.magic != me.magic || peer.nbytes != me.nbytes || peer.msg != me.msg || peer.nr != me.nr ||
        peer.ns != me.ns || peer.rank == me.rank || peer.keepalive != me.keepalive || peer.links != me.links ||
        peer.dense_min != me.dense_min || peer.share_num != me.share_num || peer.share_den != me.share_den ||
        peer.format != me.format)
      fail("config mismatch with the peer (magic/nbytes/nr/ns/rank/keepalive/links " + std::to_string(me.links) +
           " vs " + std::to_string(peer.links) + "/dense_min/split/format): refusing to run");
    for (auto& kp : links_) on_link(*kp, [&] { connect_link(*kp); });
    char b = 'b', pb = 0;
    boot_send(fd_, &b, 1);
    boot_recv(fd_, &pb, 1, cfg.boot_timeout_s);
    if (pb != 'b') fail("bootstrap barrier: unexpected byte from the peer");
  } catch (...) {
    close(fd_);
    fd_ = -1;
    throw;
  }
  control_ = std::thread([this] { control_loop(); });
  for (auto& kp : links_) {
    Link* k = kp.get();
    k->proxy = std::thread([this, k] { proxy_loop(*k); });
  }
}

uint32_t Context::next_seq(uint32_t count, uint32_t link) {
  if (failed_.load(std::memory_order_relaxed)) check();
  if (ended_.load(std::memory_order_relaxed)) fail("all_sum after shutdown()");
  if (peer_finished_.load(std::memory_order_relaxed)) fail("all_sum after the peer ended its context");
  if (count == 0 || count > TPC_MAX_MSGS) fail("next_seq: 1 ... TPC_MAX_MSGS messages per all_sum");
  if (link >= links_.size()) fail("next_seq: no link " + std::to_string(link));
  Link& k = *links_[link];
  uint32_t s = k.encoded.load(std::memory_order_relaxed) + 1;
  if (s >= 0xFFFFFFF0u - count) fail("seq space exhausted (2^32 all_sums per process pair)");
  k.encoded.store(s + count - 1, std::memory_order_release);
  if (timeline::on()) {
    uint64_t t = now_ticks();
    for (uint32_t i = 0; i < count; i++)
      timeline::record(timeline::kTpcEncode, t, t, tl_id(link, s + i), k.len, count);
  }
  return s;
}

void Context::abort(const std::string& why, uint32_t seq) {
  if (failed_.exchange(true)) return;
  {
    std::lock_guard<std::mutex> lk(mu_);
    fail_reason_ = why;
    fail_seq_ = seq;
  }
  // Release every GPU spin on this rank (every window: a dense spin also reads link 1's), then tell the peer.
  for (auto& k : links_) k->wstore(TPC_I_ABORT, 1);
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  if (fd_ >= 0) (void)send(fd_, "A", 1, MSG_DONTWAIT);
  fprintf(stderr, "[tpc rank %d] ABORT (all_sum %u): %s\n", cfg_.rank, seq, why.c_str());
}

void Context::check() {
  if (!failed_.load() && wload0(TPC_I_POISON)) {
    // A GPU spin gave up; the proxy thread of its link classifies it (it owns the CQs). Give it a moment.
    uint32_t link = wload0(TPC_I_POISON_WHY) >> TPC_WHY_LINK_SHIFT;
    Link& k = *links_[link < links_.size() ? link : 0];
    for (int i = 0; i < 400 && !failed_.load(); i++) {
      if (k.proxy_exited.load()) on_poison();
      usleep(250);
    }
    if (!failed_.load()) on_poison();
  }
  if (failed_.load()) {
    std::lock_guard<std::mutex> lk(mu_);
    fail("aborted at all_sum " + std::to_string(fail_seq_) + ": " + fail_reason_);
  }
}

// A consumer's wait for all_sum `seq` (on the link POISON_WHY names) timed out. Why? The link's proxy noted how many
// recv CQEs it had reaped when it first saw the poison word (poison_rcqe, at poison_t):
//   lost wake-up  the message's recv CQE was reaped before the spin gave up, yet the consumer never saw the data
//                 (or its arrival word);
//   late peer     its recv CQE came after the spin gave up: the peer was slower than the spin bound;
//   transport     no recv CQE at all, and the proxy looked for it for kPoisonDrainMs: the message did not
//                 arrive (the peer is late, dead, or the message was lost);
//   unclassified  the proxy never saw the poison (it had exited): nobody can tell.
// Called by the link's proxy after it reaped for kPoisonDrainMs or when the late CQE came, or by check().
void Context::on_poison() {
  if (poison_handled_.exchange(true)) return;
  uint32_t seq = wload0(TPC_I_POISON), whyw = wload0(TPC_I_POISON_WHY);
  uint32_t why = whyw & ((1u << TPC_WHY_LINK_SHIFT) - 1u), link = whyw >> TPC_WHY_LINK_SHIFT;
  if (link >= links_.size()) link = 0;
  Link& k = *links_[link];
  uint32_t rcqe = k.rcqe.load();
  const uint64_t seen = k.poison_t.load();
  const uint32_t snap = k.poison_rcqe.load();
  std::string on = links_.size() > 1 ? " on link " + std::to_string(link) + " (" + k.dev + ")" : "";
  std::string w;
  if (why == TPC_WHY_SKEW) {
    ring_skew_++;
    w = "GPU consumer saw a seq ahead of its own" + on + " (ring skew; a message was lost)";
  } else {
    std::string what;
    if (seen && snap >= seq) {
      lost_wakeups_++;
      what = "LOST WAKE-UP (recv CQE reaped before the spin gave up, the consumer never saw the data)";
    } else if (seen && rcqe >= seq) {
      late_peers_++;
      char b[160];
      snprintf(b, sizeof b, "late peer (its message arrived %.1f ms after the spin gave up: the peer was slower than the "
               "spin bound)", ticks_to_ns(k.late_t.load() - seen) / 1e6);
      what = b;
    } else if (seen) {
      transport_timeouts_++;
      what = "no recv CQE (peer late or dead, or transport)";
    } else {
      unclassified_timeouts_++;
      what = "unclassified (the proxy thread was gone: nobody polled the CQ)";
    }
    w = "GPU spin timeout" + on + " (recv CQEs reaped: " + std::to_string(rcqe) + "): " + what;
  }
  abort(w, seq);
}

void Context::shutdown() {
  if (ended_.exchange(true)) return;
  // Let the last sends complete (their CQE means the peer took the data), bounded.
  uint64_t dl = now_ticks() + ms_to_ticks(1000);
  auto busy = [this] {
    for (auto& k : links_)
      if (!k->proxy_exited.load() && (k->scqe.load() < k->sent.load() || k->db_seen.load() < k->encoded.load()))
        return true;
    return false;
  };
  while (!failed_.load() && busy() && now_ticks() < dl) usleep(100);
  stop_.store(true);
  for (auto& k : links_)
    if (k->proxy.joinable()) k->proxy.join();
  if (fd_ >= 0) {
    (void)send(fd_, "F", 1, MSG_DONTWAIT);
    ::shutdown(fd_, SHUT_WR);
  }
  if (control_.joinable()) control_.join();  // bounded: see control_loop
  if (fd_ >= 0) close(fd_);
  fd_ = -1;
  // The windows, their MRs, their MTLBuffers and the QPs are deliberately kept until the process exits.
}

// ---- control thread: the peer's abort and end ----
void Context::control_loop() {
  uint64_t end_seen = 0;
  for (;;) {
    pollfd p = {fd_, POLLIN, 0};
    int r = poll(&p, 1, 100);
    if (ended_.load()) {
      if (!end_seen) end_seen = now_ticks();
      if (peer_finished_.load() || failed_.load() || now_ticks() - end_seen > ms_to_ticks(2000)) return;
    }
    if (r <= 0) continue;
    char c;
    ssize_t n = recv(fd_, &c, 1, 0);
    if (n <= 0) {
      if (!ended_.load() && !peer_finished_.load()) abort("control connection closed by the peer", 0);
      return;
    }
    if (c == 'A') {
      peer_abort_seen_.store(true);
      abort("the peer aborted", 0);
    } else if (c == 'F') {
      peer_finished_.store(true);
      if (ended_.load()) return;
    }
  }
}

// ---- proxy thread, one per link: doorbell -> ibv_post_send; reaps both CQs; arrival words; re-posts receives ----
void Context::proxy_loop(Link& k) {
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  const uint32_t li = k.index;
  ibv_wc wc[16];
  const uint64_t wd = ms_to_ticks(cfg_.watchdog_ms);
  const uint64_t idle_spin = cfg_.idle_spin_ms > 0 ? ms_to_ticks(cfg_.idle_spin_ms) : 0;
  uint32_t next_db = 1;             // next doorbell to serve
  uint32_t sent = 0, scqe = 0;      // sends posted / send CQEs reaped (wr_id of the next one: scqe + 1)
  uint32_t rcqe = 0, reposted = 0;  // recv CQEs reaped (= last all_sum received) / slots re-armed
  uint64_t t_prog = now_ticks(), t_work = t_prog, t_db_prev = 0, idle = 0;
  uint64_t ps_ring[256] = {0};      // post time by seq, for the send CQE leg (ns <= 256 in flight)
  uint32_t len_ring[256] = {0};     // posted length by seq (timeline)
  bool poison_pending = false;      // a GPU spin gave up: look for its recv CQE a little longer
  bool hung = false;                // failure test (inject_hang): stop serving doorbells
  uint32_t dropped = 0;              // failure test (inject_drop): the seq served but never posted
  uint64_t poison_deadline = 0;
  const uint64_t ka_t = cfg_.keepalive_us > 0 ? ms_to_ticks(cfg_.keepalive_us / 1000.0) : 0;
  uint64_t ka_sent = 0, ka_scqe = 0, ka_rcqe = 0, t_last_tx = 0;  // keep-alive sends / their CQEs / receives
  uint32_t ka_tick = 0;
  // the poison word (link 0's window) names this link
  auto poison_mine = [&] { return (wload0(TPC_I_POISON_WHY) >> TPC_WHY_LINK_SHIFT) == li; };
  for (;;) {
    bool progress = false;
    // A GPU spin gave up: note at once how many recv CQEs were reaped by then (on_poison tells a lost wake-up from
    // a late peer by it), stop serving doorbells, and keep reaping for kPoisonDrainMs.
    if (!poison_pending && wload0(TPC_I_POISON)) {
      poison_pending = true;
      const uint64_t t = now_ticks();
      poison_deadline = t + ms_to_ticks(kPoisonDrainMs);
      k.poison_rcqe.store(rcqe);
      k.poison_t.store(t);
    }
    if (!poison_pending && !hung) {
      // A fused producer rings TPC_I_POSTED once for the message (link 0); TpAllSum rings one doorbell per
      // frame of each message (the line group of its seq): a message is staged when EVERY frame rang.
      // A later dispatch's doorbell proves every earlier one's messages staged (MLX's barrier between
      // dispatches that write the window), so p >= next_db is enough to post next_db.
      uint32_t p = k.wload(TPC_I_POSTED);
      if (p < next_db) {
        uint32_t q = k.wload(TPC_I_TGDB(next_db, L_.frames, 0));
        for (uint32_t tg = 1; tg < L_.frames && q >= next_db; tg++) {
          uint32_t v = k.wload(TPC_I_TGDB(next_db, L_.frames, tg));
          if (v < q) q = v;
        }
        if (q > p) p = q;
      }
      if (p >= next_db) {
        uint64_t t = now_ticks();
        uint32_t i = next_db;
        if (p > i + TPC_MAX_MSGS) k.posted_anoms++;  // by protocol the GPU is at most one dispatch ahead
        uint32_t ih = k.inject_hang.load(std::memory_order_relaxed);
        if (ih && i >= ih) {
          hung = true;
          continue;
        }
        if (i > L_.ns && scqe < i - L_.ns) {
          k.send_overrun++;
          abort("send-slot overrun" + std::string(li ? " on link 1" : "") +
                    ": the slot's previous send has no CQE yet",
                i);
          break;
        }
        const uint32_t len = k.len;
        const bool tl = timeline::on();
        uint64_t t_pb = tl ? now_ticks() : 0;
        // failure test (inject_drop): serve the doorbell but never post, as a message lost on the wire
        const bool drop = i == k.inject_drop.load(std::memory_order_relaxed);
        int rc = drop ? 0 : rdma_post_send_raw(&k.R, k.W + tpc_send_off(&L_, i), len, k.mr->lkey, i);
        if (drop) dropped = i;
        if (rc) {
          k.post_errors++;
          abort("ibv_post_send failed: " + std::to_string(rc), i);
          break;
        }
        uint64_t t_ps = now_ticks();
        sent++;
        k.sent.store(sent, std::memory_order_relaxed);
        ps_ring[i & 255] = t_ps;
        len_ring[i & 255] = len;
        if (t_db_prev) hist_add(&k.H.period, ns_of(t - t_db_prev));
        hist_add(&k.H.proxy, ns_of(t_ps - t));
        if (tl) {  // after the post: recording never delays it
          timeline::record(timeline::kTpcDoorbell, t, t, tl_id(li, i), len, p);
          timeline::record(timeline::kTpcPost, t_pb, t_ps, tl_id(li, i), len, (i - 1) % L_.ns);
        }
        t_db_prev = t;
        next_db++;
        k.db_seen.store(i, std::memory_order_release);
        progress = true;
      }
    }
    if (dropped && scqe + 1 == dropped) {  // the dropped send has no CQE: count it done in its turn
      scqe++;
      dropped = 0;
      k.scqe.store(scqe, std::memory_order_relaxed);
    }
    int n = ibv_poll_cq(k.R.scq, 16, wc);
    // The timeline stamps once per poll that returned completions, never on an empty poll.
    uint64_t t_cq = n > 0 && timeline::on() ? now_ticks() : 0;
    if (n < 0) {
      abort("ibv_poll_cq(send) failed", scqe + 1);
      break;
    }
    bool bad = false;
    for (int c = 0; c < n && !bad; c++) {
      if (dropped && scqe + 1 == dropped) {
        scqe++;
        dropped = 0;
      }
      if (wc[c].status != IBV_WC_SUCCESS || wc[c].wr_id != (uint64_t)scqe + 1) {
        k.cqe_errors++;
        abort("send CQE: status " + std::string(ibv_wc_status_str(wc[c].status)) + ", wr_id " +
                  std::to_string(wc[c].wr_id) + " (expected " + std::to_string(scqe + 1) + ")",
              scqe + 1);
        bad = true;
        break;
      }
      scqe++;
      hist_add(&k.H.send_cqe, ns_of(now_ticks() - ps_ring[scqe & 255]));
      if (t_cq)
        timeline::record(timeline::kTpcSendCqe, t_cq, t_cq, tl_id(li, scqe), len_ring[scqe & 255],
                         (scqe - 1) % L_.ns);
      progress = true;
    }
    if (bad) break;
    if (n) k.scqe.store(scqe, std::memory_order_relaxed);
    n = ibv_poll_cq(k.R.rcq, 16, wc);
    t_cq = n > 0 && timeline::on() ? now_ticks() : 0;
    if (n < 0) {
      abort("ibv_poll_cq(recv) failed", rcqe + 1);
      break;
    }
    for (int c = 0; c < n && !bad; c++) {
      uint32_t i = rcqe + 1;
      // wr_id is the all_sum the receive was posted for: any other order, a failed status or a
      // length other than the link's means the ring no longer matches the seq numbers.
      if (wc[c].status != IBV_WC_SUCCESS || wc[c].wr_id != i || wc[c].byte_len != k.len) {
        if (wc[c].status == IBV_WC_SUCCESS) ring_skew_++;
        k.cqe_errors++;
        abort("recv CQE: status " + std::string(ibv_wc_status_str(wc[c].status)) + ", wr_id " +
                  std::to_string(wc[c].wr_id) + " (expected " + std::to_string(i) + "), byte_len " +
                  std::to_string(wc[c].byte_len),
              i);
        bad = true;
        break;
      }
      rcqe = i;
      // Link 1: the slot's arrival word (release), which the dense consumer waits for.
      const uint32_t slot = (i - 1) % L_.nr;
      if (li == 1) k.wstore(TPC_I_ARR + slot, i);
      if (t_cq) timeline::record(timeline::kTpcRecvCqe, t_cq, t_cq, tl_id(li, i), wc[c].byte_len, slot);
      progress = true;
    }
    if (bad) break;
    if (n) k.rcqe.store(rcqe, std::memory_order_release);
    // Re-arm slots in seq order: the slot of all_sum j serves j + nr once recv CQE j was reaped
    // and consumer(j) is done, which doorbell(j + TPC_MAX_MSGS) of this link proves: that seq is in a
    // later dispatch than j (a TpAllSum dispatch carries at most TPC_MAX_MSGS consecutive seqs of a link,
    // whose consumers may still spin while its later messages ring), and the GPU runs consumer(j) ->
    // the next dispatch's producer -> its doorbell in order, because MLX puts a barrier between
    // dispatches that write the window (all_sum.cpp, window_kernel.cpp; every TpAllSum writes link 0's)
    // and a fused producer reads its preceding consumer's output.
    while (reposted < rcqe && reposted + 1 + TPC_MAX_MSGS <= next_db - 1) {
      uint32_t j = reposted + 1;
      int rc = rdma_post_recv_raw(&k.R, k.W + tpc_recv_off(&L_, j), k.len, k.mr->lkey, (uint64_t)j + L_.nr);
      if (rc) {
        k.post_errors++;
        abort("ibv_post_recv failed: " + std::to_string(rc), j);
        bad = true;
        break;
      }
      reposted = j;
      k.reposted.store(reposted, std::memory_order_relaxed);
    }
    if (bad) break;
    if (n) {
      uint32_t armed = L_.nr + reposted - rcqe;
      if (armed < k.recv_lowwater.load(std::memory_order_relaxed))
        k.recv_lowwater.store(armed, std::memory_order_relaxed);
    }
    // Link keep-alive (cfg_.keepalive_us > 0; from an earlier link study): between all_sums, a tiny message
    // on the link's second QP whenever its last send is keepalive_us old, so the next real message does not pay
    // the sparse-link penalty. Never counts as progress; stops after idle_spin_ms without work.
    if (ka_t) {
      bool busy = sent != scqe || next_db - 1 > rcqe;
      if ((++ka_tick & (busy ? 63 : 15)) == 0) {  // its CQs need little attention (ring 256, <= 64 in flight)
        int m = ibv_poll_cq(k.K.scq, 16, wc);
        for (int c = 0; c < m && !bad; c++) {
          if (wc[c].status != IBV_WC_SUCCESS) {
            abort("keep-alive send CQE: status " + std::string(ibv_wc_status_str(wc[c].status)), scqe + 1);
            bad = true;
          }
          ka_scqe++;
        }
        m = ibv_poll_cq(k.K.rcq, 16, wc);
        for (int c = 0; c < m && !bad; c++) {
          if (wc[c].status != IBV_WC_SUCCESS ||
              rdma_post_recv_raw(&k.K, k.ka_buf + TPC_PAGE, cfg_.keepalive_bytes, k.ka_mr->lkey, wc[c].wr_id)) {
            abort("keep-alive recv CQE or re-post failed: status " + std::string(ibv_wc_status_str(wc[c].status)),
                  rcqe + 1);
            bad = true;
          }
          ka_rcqe++;
        }
        if (bad) break;
        if (m) k.ka_recv.store(ka_rcqe, std::memory_order_relaxed);
      }
      if (!busy) {
        uint64_t t = now_ticks();
        uint64_t last = t_last_tx > ps_ring[(next_db - 1) & 255] ? t_last_tx : ps_ring[(next_db - 1) & 255];
        if (t - last >= ka_t && ka_sent - ka_scqe < kKaMaxInFlight && (!idle_spin || t - t_work < idle_spin)) {
          if (rdma_post_send_raw(&k.K, k.ka_buf, cfg_.keepalive_bytes, k.ka_mr->lkey, ka_sent + 1)) {
            k.post_errors++;
            abort("keep-alive ibv_post_send failed", next_db - 1);
            break;
          }
          ka_sent++;
          k.ka_sent.store(ka_sent, std::memory_order_relaxed);
          t_last_tx = t;
        }
      }
    }
    // its CQE is here after the spin gave up: classify now (late, or lost when it was already reaped)
    if (poison_pending && poison_mine() && rcqe >= wload0(TPC_I_POISON)) {
      k.late_t.store(now_ticks());
      on_poison();
      break;
    }
    if (progress) {
      t_prog = t_work = now_ticks();
      idle = 0;
      continue;
    }
    if ((++idle & 255) != 0) continue;
    if (failed_.load(std::memory_order_relaxed) || stop_.load(std::memory_order_relaxed)) break;
    uint64_t t = now_ticks();
    if (poison_pending) {
      if (t > poison_deadline && poison_mine()) {  // another link's spin: its proxy classifies it
        on_poison();
        break;
      }
      continue;
    }
    // Pending work: a send without its CQE, or a doorbell whose all_sum has not received the
    // peer's message (its consumer is spinning, or about to).
    bool pending = sent != scqe || next_db - 1 > rcqe;
    if (!pending) {
      t_prog = t;
      if (idle_spin && t - t_work > idle_spin) {
        k.proxy_sleeps++;
        usleep(200);
      }
    } else if (t - t_prog > wd) {
      k.host_timeouts++;
      char w[240];
      snprintf(w, sizeof w,
               "proxy watchdog%s: no progress for %.0f ms (doorbells served %u, sends %u, send CQEs %u, recv CQEs %u)",
               li ? " (link 1)" : "", cfg_.watchdog_ms, next_db - 1, sent, scqe, rcqe);
      abort(w, next_db - 1);
      break;
    }
  }
  k.proxy_exited.store(true);
}

std::string Context::stats_json() {
  char* buf = nullptr;
  size_t len = 0;
  FILE* f = open_memstream(&buf, &len);
  if (!f) fail("open_memstream failed");
  auto gst = [this](uint32_t s) { return wload0(TPC_I_STATS + s); };
  std::string reason;
  uint32_t fseq;
  {
    std::lock_guard<std::mutex> lk(mu_);
    reason = fail_reason_;
    fseq = fail_seq_;
  }
  for (auto& ch : reason)
    if (ch == '"' || ch == '\\' || (unsigned char)ch < 32) ch = '\'';
  // per-link host counters, summed into "counts"
  auto sum = [this](std::atomic<uint64_t> Link::*m) {
    unsigned long long s = 0;
    for (auto& k : links_) s += (*k.*m).load();
    return s;
  };
  bool any_exited = false;
  for (auto& k : links_) any_exited |= k->proxy_exited.load();
  fprintf(f,
          "{\"rank\": %d, \"links\": %u, \"dense_min\": %u, \"ll_share\": \"%u/%u\", \"window\": {\"bytes\": %zu, "
          "\"nbytes\": %u, \"lines\": %u, \"msg_bytes\": %u, \"dense_bytes\": %u, \"frames_per_msg\": %u, "
          "\"slot_stride\": %u, \"nr\": %u, \"ns\": %u, \"off_send\": %zu, \"off_recv\": %zu, \"recv_frames_posted\": %u},\n",
          cfg_.rank, links(), TPC_DENSE_MIN, TPC_LL_SHARE_NUM, TPC_LL_SHARE_DEN, L_.len, L_.nbytes, L_.lines, L_.msg,
          L_.raw, L_.frames, L_.stride, L_.nr,
          L_.ns, L_.off_send, L_.off_recv, L_.nr * L_.frames);
  fprintf(f,
          " \"config\": {\"maxpolls\": %u, \"watchdog_ms\": %.0f, \"idle_spin_ms\": %.0f, \"keepalive_us\": %.1f, "
          "\"keepalive_bytes\": %u},\n",
          cfg_.maxpolls, cfg_.watchdog_ms, cfg_.idle_spin_ms, cfg_.keepalive_us, cfg_.keepalive_bytes);
  fprintf(f,
          " \"counts\": {\"aborted\": %d, \"ended\": %d, \"peer_finished\": %d, \"peer_abort_seen\": %d, "
          "\"abort_seq\": %u, \"abort_reason\": \"%s\", \"host_timeouts\": %llu, \"gpu_spin_timeouts\": %u, "
          "\"gpu_spin_timeout_first_seq\": %u, \"gpu_poison\": %u, \"gpu_poison_why\": %u, \"gpu_spin_aborted\": %u, "
          "\"gpu_polls_max\": %u, \"gpu_skew\": %u, \"lost_wakeups\": %llu, \"late_peers\": %llu, "
          "\"transport_timeouts\": %llu, \"unclassified_timeouts\": %llu, "
          "\"cqe_errors\": %llu, \"ring_skew\": %llu, \"send_overrun\": %llu, \"post_errors\": %llu, "
          "\"posted_anomalies\": %llu, \"proxy_sleeps\": %llu, \"proxy_exited\": %d},\n",
          (int)failed_.load(), (int)ended_.load(), (int)peer_finished_.load(), (int)peer_abort_seen_.load(), fseq,
          reason.c_str(), sum(&Link::host_timeouts), gst(TPC_ST_TIMEOUTS), gst(TPC_ST_TIMEOUT_FIRST),
          wload0(TPC_I_POISON), wload0(TPC_I_POISON_WHY), gst(TPC_ST_ABORTED), gst(TPC_ST_POLLS_MAX),
          gst(TPC_ST_SKEW), (unsigned long long)lost_wakeups_.load(), (unsigned long long)late_peers_.load(),
          (unsigned long long)transport_timeouts_.load(), (unsigned long long)unclassified_timeouts_.load(),
          sum(&Link::cqe_errors), (unsigned long long)ring_skew_.load(),
          sum(&Link::send_overrun), sum(&Link::post_errors), sum(&Link::posted_anoms), sum(&Link::proxy_sleeps),
          (int)any_exited);
  fprintf(f, " \"per_link\": [");
  for (size_t li = 0; li < links_.size(); li++) {
    Link& k = *links_[li];
    fprintf(f,
            "%s\n  {\"link\": %zu, \"device\": \"%s\", \"format\": \"%s\", \"msg_bytes\": %u, \"encoded\": %u, "
            "\"doorbells\": %u, \"sends\": %u, \"send_cqes\": %u, \"recv_cqes\": %u, "
            "\"recv_reposted\": %u, \"recv_lowwater\": %u, \"posted_anomalies\": %llu, \"proxy_sleeps\": %llu, "
            "\"host_timeouts\": %llu, \"proxy_exited\": %d, \"keepalive\": {\"sent\": %llu, \"recv\": %llu},\n",
            li ? "," : "", li, k.dev.c_str(), li ? "dense" : "ll", k.len, k.encoded.load(), k.db_seen.load(),
            k.sent.load(), k.scqe.load(), k.rcqe.load(), k.reposted.load(), k.recv_lowwater.load(),
            (unsigned long long)k.posted_anoms.load(), (unsigned long long)k.proxy_sleeps.load(),
            (unsigned long long)k.host_timeouts.load(), (int)k.proxy_exited.load(),
            (unsigned long long)k.ka_sent.load(), (unsigned long long)k.ka_recv.load());
    fprintf(f,
            "   \"device_limits\": {\"max_qp\": %d, \"max_cq\": %d, \"max_pd\": %d, \"max_mr\": %d, "
            "\"max_mr_size\": %llu, \"max_sge\": %d, \"max_qp_wr\": %d, \"max_cqe\": %d, \"granted_send_wr\": %u, "
            "\"granted_recv_wr\": %u, \"used\": {\"qp\": %d, \"cq\": %d, \"pd\": 1, \"mr\": %d}},\n",
            k.R.dev_attr.max_qp, k.R.dev_attr.max_cq, k.R.dev_attr.max_pd, k.R.dev_attr.max_mr,
            (unsigned long long)k.R.dev_attr.max_mr_size, k.R.dev_attr.max_sge, k.R.dev_attr.max_qp_wr,
            k.R.dev_attr.max_cqe, k.R.max_send_wr, k.R.max_recv_wr, k.ka_mr ? 2 : 1, k.ka_mr ? 4 : 2,
            k.ka_mr ? 2 : 1);
    // The proxy thread is the only writer of the histograms; a racy read may be off by one sample.
    fprintf(f, "   \"metrics\": {\"period\": ");
    hist_json(f, &k.H.period, 1);
    fprintf(f, ",\n    \"proxy\": ");
    hist_json(f, &k.H.proxy, 0);
    fprintf(f, ",\n    \"send_cqe\": ");
    hist_json(f, &k.H.send_cqe, 0);
    fprintf(f, "}}");
  }
  fprintf(f, "]}\n");
  fclose(f);
  std::string out(buf, len);
  free(buf);
  return out;
}

}  // namespace tpc
