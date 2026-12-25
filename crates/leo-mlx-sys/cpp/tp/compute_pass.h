// Compute-pass timestamps for the native timeline (timeline.h documents the rows): Metal's stage-boundary counter
// samples at the start and end of each compute encoder MLX creates, attached through the pass hook of
// mlx-patches/0002-trace-hooks.patch and resolved when the encoder's command buffer completed.
//
// On with LEO_TIMELINE_PASSES=1 (exactly) next to LEO_TIMELINE=1, or passes_start() after start() (tests). The
// first encoder after that initialises on the encoding thread, from that command buffer's device: the timestamp
// counter set, stage-boundary sampling and one shared counter sample buffer of `pairs` start/end pairs (halved
// until the device accepts it). If any of it is missing, the pass hook uninstalls itself and every encoder is
// created as before.
//
// A pair of samples is a slot of a lock-free bitmap: the encoding thread takes one per encoder (no free slot: the
// encoder is created unsampled and counted as a drop), its command buffer's completed handler resolves it and
// frees it. A slot is never reused before the buffer that wrote it completed. No lock on the encoding thread.
//
// Clock: Device::sampleTimestamps pairs (CPU in ns of now_ns()'s domain, measured; a device whose CPU stamp lies
// outside it is unsupported) map GPU timestamps to timeline ns: the latest pair is the anchor, the slope comes
// from the longest baseline (1 until the baseline reaches 10 ms). On the M5 Ultra the GPU timestamp equals the
// CPU one (slope 1, offset 0, measured 2026-12-16); the pairs are written as timeline_pass_clock rows so readers
// can check that per capture. A resolved pass is kept only when both samples are written, ordered and inside its
// buffer's [GPUStartTime, GPUEndTime] within kToleranceNs; anything else (a slot never written, a stale value
// from the slot's earlier use, a failed buffer) counts as invalid. Nothing is clamped.
#pragma once

#include <cstdint>
#include <cstdio>
#include <vector>

namespace MTL {
class CommandBuffer;
class CounterSampleBuffer;
class Device;
}  // namespace MTL

namespace tpc::timeline {

// One JSONL row, as timeline.cpp writes every row (the writer, under its file lock).
void write_row(FILE* f, const char* name, uint64_t t0, uint64_t t1, uint64_t id, uint64_t bytes, uint64_t aux);

namespace pass {

// Sample pairs (encoders in flight) by default; the device limit measured on the M5 Ultra is 4096 samples
// (32 KiB of 8-byte timestamps), 2026-12-16.
constexpr uint32_t kDefaultPairs = 2048;
// How far a sample may lie outside its buffer's [GPUStartTime, GPUEndTime]: the stage-boundary samples fall one
// GPU timer tick (41.7 ns) inside or outside those bounds (measured 2026-12-16); 1 us leaves room and is still far
// below a stale slot's distance (it precedes the buffer's commit).
constexpr uint64_t kToleranceNs = 1000;

// Why passes are off (timeline_pass_start's aux).
enum Reason : uint64_t {
  kOk = 0,
  kNoTimestampCounterSet = 1,
  kNoStageBoundarySampling = 2,
  kSampleBufferFailed = 3,
  kClockDomain = 4,  // sampleTimestamps' CPU stamp is not in now_ns()'s domain
};

// A sampled encoder: its slot (samples 2*slot, 2*slot + 1) and its ordinal in its command buffer (from 1).
struct Pending {
  uint32_t slot = 0, ordinal = 0;
};

// GPU timestamp -> ns of now_ns()'s domain, from correlation pairs.
struct Clock {
  uint64_t cpu0 = 0, gpu0 = 0, cpu = 0, gpu = 0;  // the first and the latest pair
  bool have = false;
  void add(uint64_t cpu_ns, uint64_t gpu_ts);
  uint64_t map(uint64_t gpu_ts) const;
};

// One correlation pair from `dev`; false when its CPU stamp is not within now_ns() taken around the call.
bool sample_pair(MTL::Device* dev, uint64_t* cpu_ns, uint64_t* gpu_ts);
// A shared counter sample buffer of the timestamp set for stage-boundary samples, of `*samples` samples halved
// until the device accepts it (at least 2), or null with `*reason`. Caller owns it. In an autorelease pool.
MTL::CounterSampleBuffer* new_sample_buffer(MTL::Device* dev, uint32_t* samples, Reason* reason);
// Two timestamps of `sb` from `index` (0 where unwritten). In an autorelease pool.
bool resolve_pair(MTL::CounterSampleBuffer* sb, uint32_t index, uint64_t* t0, uint64_t* t1);

// Turns passes on with `pairs` slots (0: kDefaultPairs); throws when already on.
void enable(uint32_t pairs);
bool enabled();
// The pass hook, on the encoding thread: initialises at the first call, then takes a slot and attaches its pair
// to the MTLComputePassDescriptor `desc`. False (nothing attached): unsupported or no free slot.
bool attach(void* command_buffer, void* desc, uint32_t ordinal, Pending* out);
// A completed command buffer's sampled encoders: gpu_compute_pass rows while the timeline records (invalid ones
// counted), then their slots freed, always.
void complete(MTL::CommandBuffer* c, uint64_t id, const std::vector<Pending>& passes);
// The writer, under the file lock, after each drain: timeline_pass_start (once), timeline_pass_clock (about once
// a second), timeline_pass_drop and timeline_pass_invalid; `final` (every flush) adds a clock pair and
// timeline_pass_end. Nothing when passes are off.
void write_meta(FILE* f, bool final);

}  // namespace pass
}  // namespace tpc::timeline
