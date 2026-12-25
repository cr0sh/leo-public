#include "signpost.h"

#include <mach/mach_time.h>
#include <os/signpost.h>
#include <time.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>

#include "timeline.h"

namespace tpc::signpost {
std::atomic<bool> g_on{false};

namespace {

// Keep names as literals at the os_signpost sites; never use request data as a name or message.
#define LEO_PHASES(X)                 \
  X(host, serve_request)              \
  X(host, serve_schedule)             \
  X(host, serve_apply_prefill)        \
  X(host, serve_apply_prefill_batch)  \
  X(host, serve_apply_decode)         \
  X(host, serve_apply_spec)           \
  X(host, serve_prefill_batch)        \
  X(host, serve_prefill_slice)        \
  X(host, serve_batch_model)          \
  X(host, serve_pick_read)            \
  X(host, serve_spec_cycle)           \
  X(host, serve_spec_batch)           \
  X(host, verify_model)               \
  X(host, moe_bearing_pass)           \
  X(host, jaccl_all_sum)              \
  X(host, jaccl_all_gather)           \
  X(gpu, tpc_all_sum)                 \
  X(gpu, gpu_command_buffer)

#define ENUM(log, name) name,
enum class Phase { LEO_PHASES(ENUM) unknown };
#undef ENUM

Phase phase(std::string_view text) {
#define MATCH(log, name) if (text == #name) return Phase::name;
  LEO_PHASES(MATCH)
#undef MATCH
  return Phase::unknown;
}

using Number = unsigned long long;
struct Span {
  Phase phase;
  uint64_t id, request_id;
};
struct Capture {
  std::mutex mu;
  std::unordered_map<uint64_t, Span> active;
  Stats stats;
  uint64_t serial = 0;
  int32_t rank = -1;
  os_log_t host, gpu, clock;
  FILE* file = nullptr;
};

// Exists once, until process exit (including late Metal completion handlers).
Capture& capture() {
  static auto* state = new Capture{};
  return *state;
}

void clock_sync(const Capture& c, unsigned stop) {
  const auto ticks = mach_absolute_time();
  timespec real{};
  if (clock_gettime(CLOCK_REALTIME, &real) != 0) return;
  const auto mach_ns = (Number)timeline::ticks_to_ns(ticks);
  const auto wall_ns = (Number)real.tv_sec * 1000000000ull + (Number)real.tv_nsec;
  const int pid = getpid();
  os_signpost_event_emit(c.clock, OS_SIGNPOST_ID_EXCLUSIVE, "leo_clock_sync",
                         "rank=%{public}d pid=%{public}d mach_ns=%{public}llu wall_ns=%{public}llu stop=%{public}u",
                         c.rank, pid, mach_ns, wall_ns, stop);
  if (c.file) {
    fprintf(c.file,
            "{\"name\":\"leo_clock_sync\",\"rank\":%d,\"pid\":%d,\"mach_ns\":%llu,\"wall_ns\":%llu,\"stop\":%u}\n",
            c.rank, pid, mach_ns, wall_ns, stop);
    fflush(c.file);
  }
}

void emit_end(Capture& c, uint64_t token, Span span, uint64_t request_id, uint64_t count, unsigned truncated) {
  switch (span.phase) {
#define END(log, name) \
    case Phase::name: \
      os_signpost_interval_end(c.log, token, #name, \
          "id=%{public}llu request_id=%{public}llu count=%{public}llu truncated=%{public}u", \
          (Number)span.id, (Number)request_id, (Number)count, truncated); \
      break;
    LEO_PHASES(END)
#undef END
    case Phase::unknown: return;
  }
  ++c.stats.ends;
  if (span.phase == Phase::gpu_command_buffer) ++c.stats.gpu_ends;
  c.stats.truncated += truncated;
}
}  // namespace

void start(int32_t rank) {
  auto& c = capture();
  std::lock_guard lk(c.mu);
  if (c.host) return;
  c.rank = rank;
  c.host = os_log_create("leo", "host");
  c.gpu = os_log_create("leo", "gpu");
  c.clock = os_log_create("leo", "clock");
  if (const char* dir = getenv("LEO_RUN_DIR"); dir && *dir) {
    c.file = fopen((std::string(dir) + "/signpost-clock.jsonl").c_str(), "w");
    if (!c.file) perror("[signpost] opening signpost-clock.jsonl");
  }
  clock_sync(c, 0);
  g_on.store(true, std::memory_order_relaxed);
  timeline::install_signpost_hooks();
  atexit(stop);
}

void stop() {
  if (!on()) return;
  auto& c = capture();
  std::lock_guard lk(c.mu);
  if (!g_on.exchange(false, std::memory_order_relaxed)) return;
  for (const auto& [token, span] : c.active) emit_end(c, token, span, span.request_id, 0, 1);
  c.active.clear();
  clock_sync(c, 1);
  if (c.file) fclose(c.file);
  c.file = nullptr;
}

uint64_t begin(std::string_view name, uint64_t id, uint64_t request_id, uint64_t count) {
  if (!on()) return 0;
  auto p = phase(name);
  if (p == Phase::unknown) return 0;
  auto& c = capture();
  std::lock_guard lk(c.mu);
  if (!on()) return 0;
  const auto token = ++c.serial;
  try {
    c.active.emplace(token, Span{p, id, request_id});
  } catch (const std::bad_alloc&) {
    return 0;
  }
  switch (p) {
#define BEGIN(log, name) \
    case Phase::name: \
      os_signpost_interval_begin(c.log, token, #name, "id=%{public}llu request_id=%{public}llu count=%{public}llu", \
                                (Number)id, (Number)request_id, (Number)count); \
      break;
    LEO_PHASES(BEGIN)
#undef BEGIN
    case Phase::unknown: return 0;
  }
  ++c.stats.begins;
  if (p == Phase::gpu_command_buffer) ++c.stats.gpu_begins;
  return token;
}

void end(uint64_t token, uint64_t request_id, uint64_t count) {
  if (!token) return;
  auto& c = capture();
  std::lock_guard lk(c.mu);
  if (auto it = c.active.find(token); it != c.active.end()) {
    const auto span = it->second;
    emit_end(c, token, span, request_id ? request_id : span.request_id, count, 0);
    c.active.erase(it);
  }
}

void event(std::string_view name, uint64_t id, uint64_t request_id, uint64_t count, uint64_t aux) {
  if (!on() || name != "serve_spec_model_verify") return;
  auto& c = capture();
  std::lock_guard lk(c.mu);
  if (!on()) return;
  os_signpost_event_emit(c.host, OS_SIGNPOST_ID_EXCLUSIVE, "serve_spec_model_verify",
      "id=%{public}llu request_id=%{public}llu count=%{public}llu aux=%{public}llu",
      (Number)id, (Number)request_id, (Number)count, (Number)aux);
}

Stats stats() {
  auto& c = capture();
  std::lock_guard lk(c.mu);
  auto snapshot = c.stats;
  snapshot.active = c.active.size();
  return snapshot;
}

}  // namespace tpc::signpost
