// Compute-pass timestamps: see compute_pass.h.
#include "compute_pass.h"
#include "timeline.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <stdexcept>

#include <Metal/Metal.hpp>

// The pass hook of mlx-patches/0002-trace-hooks.patch (libmlx: device.cpp); timeline.cpp installs it.
extern "C" {
typedef bool (*leo_mlx_pass_hook_fn)(void* command_buffer, void* compute_pass_descriptor);
extern leo_mlx_pass_hook_fn leo_mlx_pass_hook;
}

namespace tpc::timeline::pass {

namespace {

constexpr uint64_t kClockPeriodNs = 1000000000;  // a writer pass takes a correlation pair about once a second
constexpr uint64_t kMinBaselineNs = 10000000;    // the slope is 1 until the pairs span 10 ms

uint64_t seconds_to_ns(double s) { return s > 0 ? (uint64_t)std::llround(s * 1e9) : 0; }

// Never destroyed: completed handlers and the writer may run during and after exit().
struct State {
  uint32_t requested = 0;
  std::once_flag init_once;
  std::atomic<int> status{0};  // 0 not yet initialised, 1 on, 2 unsupported (reason)
  Reason reason = kOk;         // written before status (release)
  MTL::Device* dev = nullptr;
  MTL::CounterSampleBuffer* sb = nullptr;
  uint32_t pairs = 0;
  std::atomic<uint64_t>* words = nullptr;  // slot bitmap: bit set = in use
  uint32_t nwords = 0;
  std::atomic<uint32_t> hint{0};
  uint64_t init_cpu = 0, init_gpu = 0;  // the pair taken at initialisation

  std::mutex clock_mu;  // clock: completed handlers and the writer, never the encoding thread
  Clock clock;

  std::atomic<uint64_t> recorded{0}, invalid{0}, dropped{0}, drop_first_ns{0}, drop_last_ns{0};
  // The writer's (under the timeline's file lock).
  bool start_written = false;
  uint64_t last_clock_ns = 0, invalid_seen = 0, dropped_total = 0;
};

std::atomic<State*> g_pass{nullptr};

uint64_t word_mask(const State* s, uint32_t w) {
  uint32_t bits = std::min<uint32_t>(64, s->pairs - w * 64);
  return bits == 64 ? ~0ull : (1ull << bits) - 1;
}

// A free slot, or -1. Lock-free: one CAS per taken slot.
int64_t take_slot(State* s) {
  const uint32_t start = s->hint.load(std::memory_order_relaxed);
  for (uint32_t i = 0; i < s->nwords; i++) {
    const uint32_t w = (start + i) % s->nwords;
    const uint64_t mask = word_mask(s, w);
    uint64_t v = s->words[w].load(std::memory_order_relaxed);
    while (~v & mask) {
      const int bit = __builtin_ctzll(~v & mask);
      if (s->words[w].compare_exchange_weak(v, v | (1ull << bit), std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
        s->hint.store(w, std::memory_order_relaxed);
        return (int64_t)w * 64 + bit;
      }
    }
  }
  return -1;
}

void free_slot(State* s, uint32_t slot) {
  s->words[slot / 64].fetch_and(~(1ull << (slot % 64)), std::memory_order_release);
}

// Initialisation on the first encoder's thread: the device of its command buffer.
void init(State* s, MTL::CommandBuffer* cb) {
  auto* pool = NS::AutoreleasePool::alloc()->init();
  Reason reason = kOk;
  MTL::Device* dev = cb->device();
  uint64_t cpu = 0, gpu = 0;
  uint32_t samples = 2 * s->requested;
  MTL::CounterSampleBuffer* sb = new_sample_buffer(dev, &samples, &reason);
  if (sb && !sample_pair(dev, &cpu, &gpu)) {
    sb->release();
    sb = nullptr;
    reason = kClockDomain;
  }
  if (sb) {
    s->dev = dev->retain();
    s->sb = sb;
    s->pairs = samples / 2;
    s->nwords = (s->pairs + 63) / 64;
    s->words = new std::atomic<uint64_t>[s->nwords];
    for (uint32_t i = 0; i < s->nwords; i++) s->words[i].store(0, std::memory_order_relaxed);
    s->init_cpu = cpu;
    s->init_gpu = gpu;
    {
      std::lock_guard<std::mutex> lk(s->clock_mu);
      s->clock.add(cpu, gpu);
    }
  }
  s->reason = reason;
  s->status.store(sb ? 1 : 2, std::memory_order_release);
  if (!sb) __atomic_store_n(&leo_mlx_pass_hook, nullptr, __ATOMIC_RELEASE);  // every later encoder as before
  pool->release();
}

}  // namespace

void Clock::add(uint64_t cpu_ns, uint64_t gpu_ts) {
  if (!have) {
    cpu0 = cpu_ns;
    gpu0 = gpu_ts;
    have = true;
  }
  cpu = cpu_ns;
  gpu = gpu_ts;
}

uint64_t Clock::map(uint64_t gpu_ts) const {
  double slope = 1.0;
  if (gpu > gpu0 && cpu - cpu0 >= kMinBaselineNs) slope = (double)(cpu - cpu0) / (double)(gpu - gpu0);
  const double d = (double)(int64_t)(gpu_ts - gpu) * slope;
  return (uint64_t)((int64_t)cpu + (int64_t)std::llround(d));
}

bool sample_pair(MTL::Device* dev, uint64_t* cpu_ns, uint64_t* gpu_ts) {
  MTL::Timestamp c = 0, g = 0;
  const uint64_t before = now_ns();
  dev->sampleTimestamps(&c, &g);
  const uint64_t after = now_ns();
  *cpu_ns = c;
  *gpu_ts = g;
  return before <= c && c <= after && g != 0;
}

MTL::CounterSampleBuffer* new_sample_buffer(MTL::Device* dev, uint32_t* samples, Reason* reason) {
  MTL::CounterSet* set = nullptr;
  NS::Array* sets = dev->counterSets();
  for (NS::UInteger i = 0; sets && i < sets->count(); i++) {
    auto* cs = sets->object<MTL::CounterSet>(i);
    if (cs->name()->isEqualToString(MTL::CommonCounterSetTimestamp)) set = cs;
  }
  if (!set) {
    *reason = kNoTimestampCounterSet;
    return nullptr;
  }
  if (!dev->supportsCounterSampling(MTL::CounterSamplingPointAtStageBoundary)) {
    *reason = kNoStageBoundarySampling;
    return nullptr;
  }
  auto* d = MTL::CounterSampleBufferDescriptor::alloc()->init();
  d->setCounterSet(set);
  d->setStorageMode(MTL::StorageModeShared);
  MTL::CounterSampleBuffer* sb = nullptr;
  for (uint32_t n = std::max<uint32_t>(*samples & ~1u, 2); !sb && n >= 2; n /= 2) {
    d->setSampleCount(n);
    NS::Error* err = nullptr;
    sb = dev->newCounterSampleBuffer(d, &err);
    if (sb) *samples = n;
    if (n == 2) break;
  }
  d->release();
  if (!sb) *reason = kSampleBufferFailed;
  return sb;
}

bool resolve_pair(MTL::CounterSampleBuffer* sb, uint32_t index, uint64_t* t0, uint64_t* t1) {
  NS::Data* data = sb->resolveCounterRange(NS::Range(index, 2));
  if (!data || data->length() < 2 * sizeof(MTL::CounterResultTimestamp)) return false;
  auto* r = static_cast<const MTL::CounterResultTimestamp*>(data->mutableBytes());
  *t0 = r[0].timestamp;
  *t1 = r[1].timestamp;
  return true;
}

void enable(uint32_t pairs) {
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  if (g_pass.load()) throw std::runtime_error("compute-pass timestamps: already on");
  auto* s = new State;
  s->requested = pairs ? pairs : kDefaultPairs;
  g_pass.store(s, std::memory_order_release);
}

bool enabled() { return g_pass.load(std::memory_order_acquire) != nullptr; }

bool attach(void* command_buffer, void* desc, uint32_t ordinal, Pending* out) {
  State* s = g_pass.load(std::memory_order_acquire);
  if (!s || !command_buffer || !desc) return false;
  if (s->status.load(std::memory_order_acquire) == 0)
    std::call_once(s->init_once, init, s, static_cast<MTL::CommandBuffer*>(command_buffer));
  if (s->status.load(std::memory_order_acquire) != 1) return false;
  const int64_t slot = take_slot(s);
  if (slot < 0) {
    const uint64_t t = now_ns();
    uint64_t zero = 0;
    s->drop_first_ns.compare_exchange_strong(zero, t, std::memory_order_relaxed);
    s->drop_last_ns.store(t, std::memory_order_relaxed);
    s->dropped.fetch_add(1, std::memory_order_release);
    return false;
  }
  auto* a = static_cast<MTL::ComputePassDescriptor*>(desc)->sampleBufferAttachments()->object(0);
  a->setSampleBuffer(s->sb);
  a->setStartOfEncoderSampleIndex(2 * (NS::UInteger)slot);
  a->setEndOfEncoderSampleIndex(2 * (NS::UInteger)slot + 1);
  *out = Pending{(uint32_t)slot, ordinal};
  return true;
}

void complete(MTL::CommandBuffer* c, uint64_t id, const std::vector<Pending>& passes) {
  State* s = g_pass.load(std::memory_order_acquire);
  if (!s || s->status.load(std::memory_order_acquire) != 1) return;
  if (on()) {
    auto* pool = NS::AutoreleasePool::alloc()->init();
    const uint64_t status = (uint64_t)c->status();
    const uint64_t gs = seconds_to_ns(c->GPUStartTime()), ge = seconds_to_ns(c->GPUEndTime());
    Clock clock;
    {
      std::lock_guard<std::mutex> lk(s->clock_mu);
      clock = s->clock;
    }
    uint64_t ok = 0, bad = 0;
    for (const Pending& p : passes) {
      uint64_t g0 = 0, g1 = 0;
      bool valid = status == (uint64_t)MTL::CommandBufferStatusCompleted && gs && ge &&
                   resolve_pair(s->sb, 2 * p.slot, &g0, &g1) && g0 && g1 && g0 != MTL::CounterErrorValue &&
                   g1 != MTL::CounterErrorValue && g0 <= g1;
      uint64_t t0 = 0, t1 = 0;
      if (valid) {
        t0 = clock.map(g0);
        t1 = clock.map(g1);
        valid = t0 + kToleranceNs >= gs && t1 <= ge + kToleranceNs;
      }
      if (valid) {
        record_ns(kGpuComputePass, t0, t1, id, p.ordinal, status);
        ok++;
      } else {
        bad++;
      }
    }
    if (ok) s->recorded.fetch_add(ok, std::memory_order_relaxed);
    if (bad) s->invalid.fetch_add(bad, std::memory_order_relaxed);
    pool->release();
  }
  for (const Pending& p : passes) free_slot(s, p.slot);
}

void write_meta(FILE* f, bool final) {
  State* s = g_pass.load(std::memory_order_acquire);
  if (!s) return;
  const int status = s->status.load(std::memory_order_acquire);
  if (status != 0 && !s->start_written) {
    s->start_written = true;
    const uint64_t t = now_ns();
    write_row(f, "timeline_pass_start", t, t, status == 1 ? 1 : 0, s->pairs, s->reason);
    if (status == 1) {
      write_row(f, "timeline_pass_clock", s->init_cpu, s->init_cpu, s->init_gpu, 0, 0);
      s->last_clock_ns = s->init_cpu;
    }
  }
  if (status == 1) {
    const uint64_t t = now_ns();
    uint64_t cpu = 0, gpu = 0;
    if ((final || t - s->last_clock_ns >= kClockPeriodNs) && sample_pair(s->dev, &cpu, &gpu)) {
      {
        std::lock_guard<std::mutex> lk(s->clock_mu);
        s->clock.add(cpu, gpu);
      }
      write_row(f, "timeline_pass_clock", cpu, cpu, gpu, 0, 0);
      s->last_clock_ns = cpu;
    }
    if (uint64_t d = s->dropped.exchange(0, std::memory_order_acquire)) {
      const uint64_t first = s->drop_first_ns.exchange(0, std::memory_order_relaxed);
      const uint64_t last = s->drop_last_ns.load(std::memory_order_relaxed);
      write_row(f, "timeline_pass_drop", first, last > first ? last : first, 0, s->pairs, d);
      s->dropped_total += d;
    }
    const uint64_t inv = s->invalid.load(std::memory_order_relaxed);
    if (inv > s->invalid_seen) {
      write_row(f, "timeline_pass_invalid", t, t, 0, s->pairs, inv - s->invalid_seen);
      s->invalid_seen = inv;
    }
  }
  if (final) {
    const uint64_t t = now_ns();
    write_row(f, "timeline_pass_end", t, t, s->recorded.load(std::memory_order_relaxed), s->dropped_total,
              s->invalid_seen);
  }
}

}  // namespace tpc::timeline::pass
