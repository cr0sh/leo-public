// The native timeline: see timeline.h (it also defines every row).
#include "timeline.h"
#include "compute_pass.h"
#include "signpost.h"

#include <mach/mach_time.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#include <Metal/Metal.hpp>

#include "leo-mlx-sys/cpp/stage.h"
#include "mlx/backend/metal/device.h"

// The hooks of mlx-patches/0002-trace-hooks.patch (libmlx: device.cpp; libjaccl: rdma.cpp).
extern "C" {
typedef void (*leo_mlx_commit_hook_fn)(void* command_buffer, int stage, unsigned long long ops,
                                       unsigned long long bytes);
extern leo_mlx_commit_hook_fn leo_mlx_commit_hook;
typedef bool (*leo_mlx_pass_hook_fn)(void* command_buffer, void* compute_pass_descriptor);
extern leo_mlx_pass_hook_fn leo_mlx_pass_hook;
typedef void (*leo_jaccl_trace_fn)(int kind, uint64_t t0, uint64_t t1, uint64_t id, uint64_t bytes,
                                   uint64_t aux);
extern leo_jaccl_trace_fn leo_jaccl_trace;
typedef uint64_t (*leo_jaccl_begin_fn)(int, uint64_t, uint64_t*);
typedef void (*leo_jaccl_end_fn)(uint64_t);
extern leo_jaccl_begin_fn leo_jaccl_begin;
extern leo_jaccl_end_fn leo_jaccl_end;
}

namespace tpc::timeline {

std::atomic<bool> g_on{false};

namespace {

const char* const kNames[kKinds] = {
    "tpc_encode",     "tpc_doorbell",       "tpc_post",          "tpc_send_cqe",     "tpc_recv_cqe",
    "gpu_commit",     "gpu_command_buffer", "metal_kernel_schedule", "gpu_completed", "jaccl_all_sum",
    "jaccl_all_gather", "jaccl_post_send",  "jaccl_post_recv",   "jaccl_send_cqe",   "jaccl_recv_cqe",
    "engram_rows",    "engram_read",      "gpu_op",            "gpu_fence_wait",   "gpu_fence_update",
    "gpu_event_wait", "gpu_event_signal", "gpu_encoder_wait",  "gpu_encoder_end",  "cpu_fence_set",
    "cpu_fence_wait", "cpu_event_wait",   "cpu_event_signal",
    "engram_hash", "engram_hash_math", "engram_hash_advice", "engram_hash_pages",
    "engram_rows_advice", "engram_rows_pages", "engram_rows_copy", "gpu_compute_pass", "engram_rows_staged",
    "engram_rows_queue", "engram_retain", "engram_retain_queue",
    "gpu_dispatch", "gpu_barrier", "host_phase", "gpu_commit_reason",
    "engram_rows_wait", "engram_rows_fallback", "engram_ahead",
};

constexpr uint64_t kRingCap = 1u << 16;  // events per producing thread between two writer passes
constexpr uint64_t kDefaultMaxEvents = 4000000;
constexpr auto kWriterPeriod = std::chrono::milliseconds(20);

struct Dispatch {
  uint64_t kernel;
  uint32_t grid[3], group[3];
  uint32_t repeat;
};

struct Rec {
  uint64_t t0, t1, id, bytes, aux;
  Dispatch dispatch;  // kGpuDispatch only
  uint32_t kind;
  uint32_t in_ns;  // t0/t1 already in ns
  uint32_t stage;  // kGpuDispatch: the stage label's name id, 0 without one
};

// One producing thread's ring: that thread writes [head], the writer reads [tail, head).
struct Ring {
  Rec* r = nullptr;
  std::atomic<uint64_t> head{0}, tail{0};
  std::atomic<uint64_t> dropped{0}, drop_first_ns{0}, drop_last_ns{0};  // since the writer's last look
  std::atomic<bool> orphan{false};  // its thread exited: reusable once drained
};

// Never destroyed: Metal handlers, the proxy and the writer may run during and after exit().
struct State {
  std::mutex rings_mu;  // rings, free_rings (a thread's first event; the writer's pass)
  std::vector<Ring*> rings, free_rings;
  std::mutex write_mu;  // the file
  FILE* f = nullptr;
  uint64_t max_events = 0, written = 0, dropped = 0;
  bool limit_reached = false;
  bool closed = false;  // exit() is past the final flush: stdio may be gone, never touch f again
  std::mutex wake_mu;
  std::condition_variable wake;
  std::mutex names_mu;  // names, name_ids (a thread's first use of a name; the writer's pass)
  std::vector<std::string> names;  // gpu_op_name: id i + 1 is names[i]
  std::unordered_map<std::string, uint64_t> name_ids;
  size_t names_written = 0;  // under write_mu
};

std::atomic<State*> g_state{nullptr};  // set once by start()
// The timebase, read once (thread-safe static initialisation).
const mach_timebase_info_data_t& timebase() {
  static const mach_timebase_info_data_t tb = [] {
    mach_timebase_info_data_t t{};
    mach_timebase_info(&t);
    return t;
  }();
  return tb;
}
std::atomic<uint64_t> g_cbuf_ids{0}, g_jaccl_ops{0};
std::atomic<bool> g_packets{true};

uint64_t to_ns(uint64_t ticks) {
  const auto& tb = timebase();
  return (uint64_t)(((unsigned __int128)ticks * tb.numer) / tb.denom);
}

// A thread's encode state (gpu_* rows): MLX encodes a command buffer and commits it on one thread.
struct Local {
  std::unordered_map<void*, uint64_t> cb_ids;    // command buffer being encoded -> its id, until its commit
  std::unordered_map<void*, uint64_t> fence_cb;  // MTLFence -> id of the buffer whose encoder last updated it
  std::unordered_map<const char*, std::pair<std::string, uint64_t>> names;  // name() pointer -> (name, id)
  // Compute-pass timestamps of the buffers being encoded, until their commit: encoders created (the ordinal of
  // the next one) and the sampled ones. Slots still here when the thread exits are never freed (their buffer
  // may yet run): a bounded leak, never a reuse while the GPU may write.
  struct Passes {
    uint32_t encoders = 0;
    std::vector<pass::Pending> pending;
  };
  std::unordered_map<void*, Passes> passes;
  // Per command buffer being encoded, until its commit: the current encoder's ordinal and pipeline (gpu_op_name id).
  struct Encoding {
    uint64_t ordinal = 1, kernel = 0;
  };
  std::unordered_map<void*, Encoding> encoding;
  std::unordered_map<MTL::ComputePipelineState*, uint64_t> pipelines;  // -> gpu_op_name id
};

struct Holder {
  Ring* ring = nullptr;
  Local* local = nullptr;
  bool gone = false;  // the thread's TLS is being torn down: record nothing more from it
  ~Holder() {
    Ring* r = ring;
    ring = nullptr;
    gone = true;
    if (r) r->orphan.store(true, std::memory_order_release);
    delete local;
    local = nullptr;
  }
};
thread_local Holder tl_ring;

Ring* my_ring() {
  if (tl_ring.ring) return tl_ring.ring;
  if (tl_ring.gone) return nullptr;  // a later TLS destructor reached a hook: never take a ring again
  State* s = g_state.load(std::memory_order_acquire);
  if (!s) return nullptr;
  std::lock_guard<std::mutex> lk(s->rings_mu);
  Ring* r;
  if (!s->free_rings.empty()) {
    r = s->free_rings.back();
    s->free_rings.pop_back();
  } else {
    r = new Ring;
    r->r = static_cast<Rec*>(calloc(kRingCap, sizeof(Rec)));
    if (!r->r) {
      delete r;
      return nullptr;
    }
    s->rings.push_back(r);
  }
  tl_ring.ring = r;
  return r;
}

void push(Kind k, uint64_t t0, uint64_t t1, uint64_t id, uint64_t bytes, uint64_t aux, bool in_ns,
          const Dispatch& dispatch = {}, uint32_t stage = 0) {
  Ring* r = my_ring();
  if (!r) return;
  uint64_t h = r->head.load(std::memory_order_relaxed);
  if (h - r->tail.load(std::memory_order_acquire) >= kRingCap) {
    uint64_t t = in_ns ? t0 : to_ns(t0);
    uint64_t zero = 0;
    r->drop_first_ns.compare_exchange_strong(zero, t, std::memory_order_relaxed);
    r->drop_last_ns.store(t, std::memory_order_relaxed);
    r->dropped.fetch_add(1, std::memory_order_release);
    return;
  }
  r->r[h & (kRingCap - 1)] = Rec{t0, t1, id, bytes, aux, dispatch, (uint32_t)k, in_ns ? 1u : 0u, stage};
  r->head.store(h + 1, std::memory_order_release);
}

void row(FILE* f, const char* name, uint64_t t0, uint64_t t1, uint64_t id, uint64_t bytes, uint64_t aux,
         const Dispatch* d = nullptr, uint32_t stage = 0) {
  fprintf(f, "{\"name\":\"%s\",\"start_ns\":%llu,\"end_ns\":%llu,\"id\":%llu,\"bytes\":%llu,\"aux\":%llu",
          name, t0, t1, id, bytes, aux);
  if (stage) fprintf(f, ",\"stage\":%u", stage);
  if (d && d->repeat) fprintf(f, ",\"repeat\":%u", d->repeat);
  if (d) {
    fprintf(f, ",\"kernel\":%llu,\"grid\":[%u,%u,%u],\"tg\":[%u,%u,%u]", d->kernel, d->grid[0], d->grid[1],
            d->grid[2], d->group[0], d->group[1], d->group[2]);
  }
  fputs("}\n", f);
}

// A gpu_op_name row: the name as a JSON string (quote, backslash and control characters escaped).
void name_row(FILE* f, uint64_t t, uint64_t id, const std::string& name) {
  fprintf(f, "{\"name\":\"gpu_op_name\",\"start_ns\":%llu,\"end_ns\":%llu,\"id\":%llu,\"bytes\":0,\"aux\":0,\"op\":\"",
          (unsigned long long)t, (unsigned long long)t, (unsigned long long)id);
  for (unsigned char c : name) {
    if (c == '"' || c == '\\')
      fprintf(f, "\\%c", c);
    else if (c < 0x20)
      fprintf(f, "\\u%04x", c);
    else
      fputc(c, f);
  }
  fputs("\"}\n", f);
}

// One writer pass: every ring's events up to its head, and its drops. Under write_mu.
void drain(State* s) {
  std::vector<Ring*> rings;
  {
    std::lock_guard<std::mutex> lk(s->rings_mu);
    rings = s->rings;
  }
  uint64_t cut = UINT64_MAX, over = 0;
  for (Ring* r : rings) {
    uint64_t t = r->tail.load(std::memory_order_relaxed);
    uint64_t h = r->head.load(std::memory_order_acquire);
    for (; t < h; t++) {
      const Rec& e = r->r[t & (kRingCap - 1)];
      uint64_t t0 = e.in_ns ? e.t0 : to_ns(e.t0), t1 = e.in_ns ? e.t1 : to_ns(e.t1);
      if (s->written < s->max_events) {
        row(s->f, kNames[e.kind], t0, t1, e.id, e.bytes, e.aux,
            e.kind == kGpuDispatch ? &e.dispatch : nullptr, e.stage);
        s->written++;
      } else {
        over++;
        if (t0 < cut) cut = t0;
      }
    }
    r->tail.store(h, std::memory_order_release);
    if (uint64_t d = r->dropped.exchange(0, std::memory_order_acquire)) {
      uint64_t first = r->drop_first_ns.exchange(0, std::memory_order_relaxed);
      uint64_t last = r->drop_last_ns.load(std::memory_order_relaxed);
      row(s->f, "timeline_overflow", first, last > first ? last : first, 0, kRingCap, d);
      s->dropped += d;
    }
    if (r->orphan.load(std::memory_order_acquire) && r->tail.load() == r->head.load()) {
      r->orphan.store(false, std::memory_order_relaxed);
      std::lock_guard<std::mutex> lk(s->rings_mu);
      s->free_rings.push_back(r);
    }
  }
  {
    // Names after the events: each gpu_op read above was recorded after its name was interned.
    std::lock_guard<std::mutex> lk(s->names_mu);
    uint64_t t = s->names_written < s->names.size() ? now_ns() : 0;
    for (; s->names_written < s->names.size(); s->names_written++)
      name_row(s->f, t, s->names_written + 1, s->names[s->names_written]);
  }
  // The limit: recording stops in the pass that reaches it, which always writes one timeline_limit row (start_ns
  // the earliest event discarded in it, else now: nothing at or after it is recorded); later passes write one
  // only for events still discarded.
  bool first = !s->limit_reached && s->written >= s->max_events;
  if (first) {
    s->limit_reached = true;
    g_on.store(false);
    uint64_t t = now_ns();
    if (t < cut) cut = t;
  }
  if (first || over) row(s->f, "timeline_limit", cut, cut, 0, s->max_events, over);
}

void writer_loop(State* s) {
  for (;;) {
    {
      std::unique_lock<std::mutex> lk(s->wake_mu);
      s->wake.wait_for(lk, kWriterPeriod);
    }
    std::lock_guard<std::mutex> lk(s->write_mu);
    if (s->closed) return;
    drain(s);
    pass::write_meta(s->f, false);
    fflush(s->f);
  }
}

// ---- hooks (called by MLX and JACCL; never throw) ----

struct PendingCommit {
  void* cb = nullptr;
  uint64_t id = 0, t0 = 0;
};
thread_local PendingCommit tl_commit;

uint64_t seconds_to_ns(double s) { return s > 0 ? (uint64_t)std::llround(s * 1e9) : 0; }

void on_completed(MTL::CommandBuffer* c, uint64_t id, uint64_t th) {
  uint64_t status = (uint64_t)c->status();
  push(kGpuCommandBuffer, seconds_to_ns(c->GPUStartTime()), seconds_to_ns(c->GPUEndTime()), id, 0, status, true);
  push(kMetalKernelSchedule, seconds_to_ns(c->kernelStartTime()), seconds_to_ns(c->kernelEndTime()), id, 0, status,
       true);
  push(kGpuCompleted, th, th, id, 0, status, false);
}

extern "C" void commit_hook(void* cbp, int stage, unsigned long long ops, unsigned long long bytes) {
  if (stage == 0) {
    tl_commit.cb = nullptr;
    Local* l = tl_ring.gone ? nullptr : tl_ring.local;
    uint64_t id = 0;
    std::vector<pass::Pending> passes;  // sampled encoders: freed by the handler, also when nothing records
    if (l) {
      l->encoding.erase(cbp);
      if (auto it = l->cb_ids.find(cbp); it != l->cb_ids.end()) {
        id = it->second;
        l->cb_ids.erase(it);
      }
      if (auto it = l->passes.find(cbp); it != l->passes.end()) {
        passes = std::move(it->second.pending);
        l->passes.erase(it);
      }
    }
    const bool trace = on(), sign = signpost::on();
    if (!trace && !sign && passes.empty()) return;
    auto* cb = static_cast<MTL::CommandBuffer*>(cbp);
    if (!id) id = g_cbuf_ids.fetch_add(1, std::memory_order_relaxed) + 1;
    const uint64_t token = sign ? signpost::begin("gpu_command_buffer", id, 0, ops) : 0;
    cb->addCompletedHandler([id, token, passes = std::move(passes)](MTL::CommandBuffer* c) {
      const bool trace = on();
      const uint64_t th = trace ? mach_absolute_time() : 0;
      if (token) signpost::end(token, 0, (uint64_t)c->status());
      if (trace) on_completed(c, id, th);
      if (!passes.empty()) pass::complete(c, id, passes);
    });
    if (trace) tl_commit = {cbp, id, mach_absolute_time()};
  } else if (tl_commit.cb == cbp && cbp) {
    uint64_t t1 = mach_absolute_time();
    if (on()) push(kGpuCommit, tl_commit.t0, t1, tl_commit.id, bytes, ops, false);
    tl_commit.cb = nullptr;
  }
}

extern "C" void jaccl_hook(int kind, uint64_t t0, uint64_t t1, uint64_t id, uint64_t bytes, uint64_t aux) {
  if (!on() || kind < 0 || kind > 5) return;
  if (kind > 1 && !g_packets.load(std::memory_order_relaxed)) return;
  Kind k = (Kind)(kJacclAllSum + kind);
  if (!id && (k == kJacclAllSum || k == kJacclAllGather))
    id = g_jaccl_ops.fetch_add(1, std::memory_order_relaxed) + 1;
  push(k, t0, t1, id, bytes, aux, false);
}

uint64_t jaccl_signpost_begin(int kind, uint64_t bytes, uint64_t* id) {
  if (!signpost::on()) return 0;
  *id = g_jaccl_ops.fetch_add(1, std::memory_order_relaxed) + 1;
  static std::atomic<uint64_t> calls[2]{};
  // First and every 64th collective of each kind, not one event per transport message.
  if (calls[kind].fetch_add(1, std::memory_order_relaxed) % 64 != 0) return 0;
  return signpost::begin(kind == 0 ? "jaccl_all_sum" : "jaccl_all_gather", *id, 0, bytes);
}

void jaccl_signpost_end(uint64_t token) { signpost::end(token); }

Local* my_local() {
  if (tl_ring.gone) return nullptr;  // as my_ring
  if (!tl_ring.local) tl_ring.local = new Local;
  return tl_ring.local;
}

// The id of a command buffer this thread is encoding (gpu_commit's id; taken here at its first row).
uint64_t cb_id(Local* l, void* cb) {
  if (!l || !cb) return 0;
  auto [it, fresh] = l->cb_ids.try_emplace(cb, 0);
  if (fresh) it->second = g_cbuf_ids.fetch_add(1, std::memory_order_relaxed) + 1;
  return it->second;
}

// The gpu_op_name id of a name; a thread takes the lock once per name (name() may be a primitive's own string, so
// the cache checks the text, not only the pointer).
uint64_t name_id(Local* l, const char* name) {
  if (!l || !name) return 0;
  if (auto it = l->names.find(name); it != l->names.end() && it->second.first == name) return it->second.second;
  State* s = g_state.load(std::memory_order_acquire);
  if (!s) return 0;
  uint64_t id;
  {
    std::lock_guard<std::mutex> lk(s->names_mu);
    auto [g, fresh] = s->name_ids.try_emplace(name, 0);
    if (fresh) {
      s->names.push_back(name);
      g->second = s->names.size();
    }
    id = g->second;
  }
  if (l->names.size() >= 4096) l->names.clear();
  l->names[name] = {name, id};
  return id;
}

// The pass hook: a compute encoder is about to be created in `cb`; attach a sample pair to its descriptor.
extern "C" bool pass_hook(void* cb, void* desc) {
  if (!on()) return false;
  try {
    Local* l = my_local();
    if (!l || !cb) return false;
    cb_id(l, cb);  // the buffer's id from here on, as gpu_commit's
    Local::Passes& b = l->passes[cb];
    b.pending.reserve(b.pending.size() + 1);  // no allocation failure after a slot is taken
    pass::Pending p;
    if (!pass::attach(cb, desc, ++b.encoders, &p)) return false;
    b.pending.push_back(p);
    return true;
  } catch (...) {
    return false;
  }
}

extern "C" void encode_hook(int kind, void* cb, const char* name, unsigned long long t0, unsigned long long a,
                            unsigned long long b) {
  if (!on()) return;
  try {
    Local* l = my_local();
    uint64_t t = mach_absolute_time();
    switch (kind) {
      case LEO_MLX_COMMIT_REASON:
        push(kGpuCommitReason, t, t, cb_id(l, cb), 0, a | (b << 1), false);
        break;
      case LEO_MLX_PIPELINE: {
        if (!l) break;
        auto* pipeline = reinterpret_cast<MTL::ComputePipelineState*>(a);
        auto& id = l->pipelines[pipeline];
        if (!id) {
          auto& device = mlx::core::metal::device(mlx::core::Device::gpu);
          id = name_id(l, device.leo_kernel_name(pipeline).c_str());
        }
        l->encoding[cb].kernel = id;
        break;
      }
      case LEO_MLX_BARRIER:
        if (l) push(kGpuBarrier, t, t, cb_id(l, cb), l->encoding[cb].ordinal, 0, false);
        break;
      case LEO_MLX_DISPATCH: {
        if (!l) break;
        const auto& enc = l->encoding[cb];
        const auto& d = *reinterpret_cast<const LeoMlxDispatch*>(a);
        const auto &n = d.grid, &g = d.group;
        const bool groups = d.threadgroups;  // the grid counts threadgroups, not threads
        push(kGpuDispatch, t, t, cb_id(l, cb), enc.ordinal, b, false,
             {enc.kernel,
              {uint32_t(n.width * (groups ? g.width : 1)), uint32_t(n.height * (groups ? g.height : 1)),
               uint32_t(n.depth * (groups ? g.depth : 1))},
              {uint32_t(g.width), uint32_t(g.height), uint32_t(g.depth)},
              uint32_t(d.repeat)},
             name_id(l, leo::stage::current()));
        break;
      }
      case LEO_MLX_OP:
        push(kGpuOp, t0, t, cb_id(l, cb), a, name_id(l, name), false);
        break;
      case LEO_MLX_FENCE_WAIT:
      case LEO_MLX_FENCE_UPDATE:
      case LEO_MLX_EVENT_WAIT:
      case LEO_MLX_EVENT_SIGNAL: {
        Kind k = kind == LEO_MLX_FENCE_WAIT     ? kGpuFenceWait
                 : kind == LEO_MLX_FENCE_UPDATE ? kGpuFenceUpdate
                 : kind == LEO_MLX_EVENT_WAIT   ? kGpuEventWait
                                                : kGpuEventSignal;
        push(k, t, t, cb_id(l, cb), b, a, false);
        break;
      }
      case LEO_MLX_ENCODER_WAIT: {
        uint64_t from = 0;
        if (l) {
          if (auto it = l->fence_cb.find((void*)a); it != l->fence_cb.end()) from = it->second;
        }
        push(kGpuEncoderWait, t, t, cb_id(l, cb), from, b, false);
        break;
      }
      case LEO_MLX_ENCODER_END: {
        uint64_t id = cb_id(l, cb);
        if (l) {
          if (l->fence_cb.size() >= 65536) l->fence_cb.clear();  // bound: older producers become unknown (0)
          l->fence_cb[(void*)a] = id;
        }
        if (l) ++l->encoding[cb].ordinal;
        push(kGpuEncoderEnd, t, t, id, b, 0, false);
        break;
      }
      case LEO_MLX_CPU_FENCE_SET:
        push(kCpuFenceSet, t, t, a, b, 0, false);
        break;
      case LEO_MLX_CPU_FENCE_WAIT:
        push(kCpuFenceWait, t0, t, a, b, 0, false);
        break;
      case LEO_MLX_CPU_EVENT_WAIT:
        push(kCpuEventWait, t0, t, a, b, 0, false);
        break;
      case LEO_MLX_CPU_EVENT_SIGNAL:
        push(kCpuEventSignal, t, t, a, b, 0, false);
        break;
      default:
        break;
    }
  } catch (...) {
  }
}

// Every buffered event and a timeline_end row. Under write_mu, not yet closed.
void flush_locked(State* s) {
  drain(s);
  pass::write_meta(s->f, true);
  uint64_t t = now_ns();
  row(s->f, "timeline_end", t, t, (uint64_t)getpid(), s->written, s->dropped);
  fflush(s->f);
}

// The final flush and the close in one critical section: nothing is written after this footer.
void at_exit() {
  State* s = g_state.load(std::memory_order_acquire);
  if (!s) return;
  std::lock_guard<std::mutex> lk(s->write_mu);
  if (s->closed) return;
  g_on.store(false);
  flush_locked(s);
  s->closed = true;
}

// LEO_TIMELINE=1: start at process start (timeline.h).
__attribute__((constructor)) void start_from_env() {
  const char* on_env = getenv("LEO_TIMELINE");
  const char* passes_env = getenv("LEO_TIMELINE_PASSES");
  const bool passes = passes_env && strcmp(passes_env, "1") == 0;
  if (!on_env || strcmp(on_env, "1") != 0) {
    if (passes) fprintf(stderr, "[timeline] LEO_TIMELINE_PASSES=1 without LEO_TIMELINE=1: no compute-pass timing\n");
    return;
  }
  const char* dir = getenv("LEO_RUN_DIR");
  if (!dir || !*dir) {
    fprintf(stderr, "[timeline] LEO_TIMELINE=1 without LEO_RUN_DIR: the native timeline is off\n");
    return;
  }
  uint64_t max = 0;
  if (const char* m = getenv("LEO_TIMELINE_MAX_EVENTS")) max = strtoull(m, nullptr, 10);
  try {
    start(std::string(dir) + "/native-timeline.jsonl", max);
    if (passes) passes_start(0);
  } catch (const std::exception& e) {
    fprintf(stderr, "[timeline] %s: the native timeline is off\n", e.what());
  }
}

}  // namespace

void write_row(FILE* f, const char* name, uint64_t t0, uint64_t t1, uint64_t id, uint64_t bytes, uint64_t aux) {
  row(f, name, t0, t1, id, bytes, aux);
}

uint64_t ticks_to_ns(uint64_t ticks) {
  return to_ns(ticks);
}

uint64_t now_ns() { return ticks_to_ns(mach_absolute_time()); }

void record(Kind k, uint64_t t0, uint64_t t1, uint64_t id, uint64_t bytes, uint64_t aux) {
  push(k, t0, t1, id, bytes, aux, false);
}

void record_ns(Kind k, uint64_t t0_ns, uint64_t t1_ns, uint64_t id, uint64_t bytes, uint64_t aux) {
  push(k, t0_ns, t1_ns, id, bytes, aux, true);
}

void start(const std::string& path, uint64_t max_events) {
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  if (g_state.load()) throw std::runtime_error("native timeline: already started");
  FILE* f = fopen(path.c_str(), "w");
  if (!f) throw std::runtime_error("native timeline: cannot open " + path + ": " + strerror(errno));
  auto* s = new State;
  s->f = f;
  s->max_events = max_events ? max_events : kDefaultMaxEvents;
  uint64_t t = now_ns();
  row(f, "timeline_start", t, t, (uint64_t)getpid(), s->max_events, kRingCap);
  fflush(f);
  g_state.store(s, std::memory_order_release);
  g_on.store(true, std::memory_order_release);
  __atomic_store_n(&leo_mlx_commit_hook, &commit_hook, __ATOMIC_RELEASE);
  __atomic_store_n(&leo_mlx_encode_hook, &encode_hook, __ATOMIC_RELEASE);
  __atomic_store_n(&leo_jaccl_trace, &jaccl_hook, __ATOMIC_RELEASE);
  std::thread([s] { writer_loop(s); }).detach();
  atexit(at_exit);
}

void set_recording(bool enabled) {
  State* s = g_state.load(std::memory_order_acquire);
  if (!s) return;
  std::lock_guard<std::mutex> lk(s->write_mu);
  if (!s->closed && !s->limit_reached) g_on.store(enabled, std::memory_order_release);
}

void set_packets(bool enabled) { g_packets.store(enabled, std::memory_order_relaxed); }

void phase(const char* name, uint64_t start_ns, uint64_t end_ns) {
  if (on()) push(kHostPhase, start_ns, end_ns, 0, 0, name_id(my_local(), name), true);
}

void flush() {
  State* s = g_state.load(std::memory_order_acquire);
  if (!s) return;
  std::lock_guard<std::mutex> lk(s->write_mu);
  if (s->closed) return;
  flush_locked(s);
}

void passes_start(uint32_t pairs) {
  if (!g_state.load(std::memory_order_acquire)) throw std::runtime_error("compute-pass timestamps: no native timeline");
  pass::enable(pairs);
  __atomic_store_n(&leo_mlx_pass_hook, &pass_hook, __ATOMIC_RELEASE);
}

void install_signpost_hooks() {
  __atomic_store_n(&leo_mlx_commit_hook, &commit_hook, __ATOMIC_RELEASE);
  leo_jaccl_end = &jaccl_signpost_end;
  __atomic_store_n(&leo_jaccl_begin, &jaccl_signpost_begin, __ATOMIC_RELEASE);
}

bool hooks_installed() {
  return __atomic_load_n(&leo_mlx_commit_hook, __ATOMIC_ACQUIRE) ||
         __atomic_load_n(&leo_mlx_encode_hook, __ATOMIC_ACQUIRE) ||
         __atomic_load_n(&leo_jaccl_trace, __ATOMIC_ACQUIRE) ||
         __atomic_load_n(&leo_jaccl_begin, __ATOMIC_ACQUIRE) || __atomic_load_n(&leo_mlx_pass_hook, __ATOMIC_ACQUIRE);
}

void test_burst(uint64_t n) {
  for (uint64_t i = 1; i <= n && on(); i++) {
    uint64_t t = mach_absolute_time();
    record(kTpcEncode, t, t, i, 0, 0);
  }
}

namespace {

// f[0] release (host), f[1] started (GPU), f[2] poll bound, f[3] polls. The first block is MLX v0.33.0's
// kernels/fence.metal preamble (as in tpc.metal), for coherent(system) spins.
const char* kClockSource = R"(
#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
namespace metal {
constexpr constant metal::thread_scope thread_scope_system =
    static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);
}
#include <metal_atomic>
#include <metal_stdlib>
using namespace metal;
kernel void leo_timeline_clock(volatile coherent(system) device uint* f [[buffer(0)]],
                               uint tid [[thread_position_in_grid]]) {
  if (tid != 0) return;
  f[1] = 1u;
  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_system);
  uint n = 0;
  uint bound = f[2];
  while (n < bound) {  // a system-scope fence per poll, as tpc.metal's spins: else the host's store stays unseen
    metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_system);
    if (f[0] != 0u) break;
    n++;
  }
  f[3] = n;
  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_system);
}
)";

}  // namespace

ClockProbe clock_probe(double timeout_ms) {
  auto* pool = NS::AutoreleasePool::alloc()->init();
  ClockProbe p;
  MTL::Device* dev = mlx::core::metal::device(mlx::core::Device::gpu).mtl_device();
  NS::Error* err = nullptr;
  MTL::Library* lib = dev->newLibrary(NS::String::string(kClockSource, NS::UTF8StringEncoding), nullptr, &err);
  if (!lib) {
    pool->release();
    throw std::runtime_error(std::string("clock probe: library: ") +
                             (err ? err->localizedDescription()->utf8String() : ""));
  }
  MTL::Function* fn = lib->newFunction(NS::String::string("leo_timeline_clock", NS::UTF8StringEncoding));
  MTL::ComputePipelineState* pso = fn ? dev->newComputePipelineState(fn, &err) : nullptr;
  if (!pso) {
    if (fn) fn->release();
    lib->release();
    pool->release();
    throw std::runtime_error("clock probe: pipeline");
  }
  // Host memory wrapped without a copy, as the transport's window.
  void* mem = nullptr;
  const size_t page = (size_t)getpagesize();
  if (posix_memalign(&mem, page, page)) {
    pso->release();
    fn->release();
    lib->release();
    pool->release();
    throw std::runtime_error("clock probe: posix_memalign");
  }
  memset(mem, 0, page);
  auto* f = static_cast<uint32_t*>(mem);
  f[2] = 30000000u;  // ~10 s at ~3e6 fenced polls/s: only if the host's release never arrives
  MTL::Buffer* buf = dev->newBuffer(mem, page, MTL::ResourceStorageModeShared, nullptr);
  if (!buf) {
    free(mem);
    pso->release();
    fn->release();
    lib->release();
    pool->release();
    throw std::runtime_error("clock probe: no-copy buffer");
  }
  MTL::CommandQueue* q = dev->newCommandQueue();
  MTL::CommandBuffer* cb = q->commandBuffer();
  auto* done = new std::atomic<uint64_t>{0};  // the completed handler's stamp (ns); leaked if the handler is late
  cb->addCompletedHandler([done](MTL::CommandBuffer*) { done->store(now_ns(), std::memory_order_release); });
  // A stage-boundary sample pair on the kernel's encoder, when the device has one, and a clock pair before it.
  uint32_t samples = 2;
  pass::Reason reason = pass::kOk;
  MTL::CounterSampleBuffer* sb = pass::new_sample_buffer(dev, &samples, &reason);
  pass::Clock clock;
  uint64_t pair_cpu = 0, pair_gpu = 0;
  if (sb && pass::sample_pair(dev, &pair_cpu, &pair_gpu)) clock.add(pair_cpu, pair_gpu);
  MTL::ComputeCommandEncoder* enc = nullptr;
  if (sb && clock.have) {
    auto* desc = MTL::ComputePassDescriptor::alloc()->init();
    auto* a = desc->sampleBufferAttachments()->object(0);
    a->setSampleBuffer(sb);
    a->setStartOfEncoderSampleIndex(0);
    a->setEndOfEncoderSampleIndex(1);
    enc = cb->computeCommandEncoder(desc);
    desc->release();
  } else {
    enc = cb->computeCommandEncoder();
  }
  enc->setComputePipelineState(pso);
  enc->setBuffer(buf, 0, 0);
  enc->dispatchThreads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
  enc->endEncoding();
  p.commit_ns = now_ns();
  cb->commit();
  p.commit_return_ns = now_ns();
  uint64_t deadline = p.commit_return_ns + (uint64_t)(timeout_ms * 1e6);
  while (now_ns() < deadline) {
    if (__atomic_load_n(&f[1], __ATOMIC_ACQUIRE)) {
      p.started = true;
      break;
    }
  }
  p.started_seen_ns = now_ns();
  // Hold the kernel 1 ms past the start we saw, so the two host stamps sit well inside its GPU span.
  while (now_ns() < p.started_seen_ns + 1000000) {
  }
  p.release_ns = now_ns();
  __atomic_store_n(&f[0], 1u, __ATOMIC_RELEASE);
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  cb->waitUntilCompleted();
  uint64_t hdl_deadline = now_ns() + 1000000000ull;
  while (!done->load(std::memory_order_acquire) && now_ns() < hdl_deadline) usleep(100);
  p.completed_ns = done->load(std::memory_order_acquire);
  if (p.completed_ns) delete done;
  p.gpu_start_ns = (uint64_t)std::llround(cb->GPUStartTime() * 1e9);
  p.gpu_end_ns = (uint64_t)std::llround(cb->GPUEndTime() * 1e9);
  p.status = (uint64_t)cb->status();
  p.polls = __atomic_load_n(&f[3], __ATOMIC_ACQUIRE);
  if (sb && clock.have) {
    if (pass::sample_pair(dev, &pair_cpu, &pair_gpu)) clock.add(pair_cpu, pair_gpu);
    uint64_t g0 = 0, g1 = 0;
    if (pass::resolve_pair(sb, 0, &g0, &g1) && g0 && g1) {
      p.pass_start_ns = clock.map(g0);
      p.pass_end_ns = clock.map(g1);
    }
  }
  if (sb) sb->release();
  q->release();
  buf->release();
  free(mem);
  pso->release();
  fn->release();
  lib->release();
  pool->release();
  return p;
}

}  // namespace tpc::timeline
