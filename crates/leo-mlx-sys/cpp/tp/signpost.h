// Opt-in Instruments instrumentation. No Apple log objects, clocks, or hooks on the disabled path.
#pragma once

#include <atomic>
#include <cstdint>
#include <string_view>

namespace tpc::signpost {

extern std::atomic<bool> g_on;
inline bool on() { return g_on.load(std::memory_order_relaxed); }

void start(int32_t rank);
void stop();

// A zero token means no interval. Other tokens are process-unique, independent of the logical id
// (a tick can contain several overlapping instances of one phase). End may run on another thread.
uint64_t begin(std::string_view name, uint64_t id, uint64_t request_id = 0, uint64_t count = 0);
void end(uint64_t token, uint64_t request_id = 0, uint64_t count = 0);
void event(std::string_view name, uint64_t id, uint64_t request_id, uint64_t count, uint64_t aux);

// State for assertions without requiring Instruments to be attached.
struct Stats {
  uint64_t begins = 0, ends = 0, gpu_begins = 0, gpu_ends = 0, truncated = 0, active = 0;
};
Stats stats();

}  // namespace tpc::signpost
