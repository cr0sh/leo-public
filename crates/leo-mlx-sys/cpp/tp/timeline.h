// The native timeline: opt-in per-event host and GPU stamps of the transport, MLX's Metal command buffers and
// JACCL, written as JSONL.
//
// On when the process starts with LEO_TIMELINE=1 (exactly) and LEO_RUN_DIR set: hooks are installed into MLX's
// command-buffer commit, its encoding and waits, and JACCL (mlx-patches/0002-trace-hooks.patch) and a background
// thread appends $LEO_RUN_DIR/native-timeline.jsonl (truncated at start). With neither timeline nor Instruments
// signposts enabled, no hook is installed. Disabled checks are relaxed bool loads in the transport and atomic
// pointer loads at the MLX and JACCL hook sites.
// LEO_TIMELINE_MAX_EVENTS (default 4000000) caps the event rows written. LEO_TIMELINE_PASSES=1 (exactly) adds
// compute-pass timestamps (compute_pass.h; gpu_compute_pass and the timeline_pass_* rows below).
//
// Recording never blocks and takes no lock in steady state (a thread's first use of a pipeline or a name takes
// one): each producing thread owns a ring of 65536
// events (single producer; the writer thread, every 20 ms, is the single consumer); a full ring drops the event
// and counts it. A thread takes its ring under a lock once, at its first event (rings of exited threads are
// reused). The writer formats and writes off the hot threads. flush() (also run at exit) writes what is buffered
// and a timeline_end row.
//
// File: one JSON object per line, {"name","start_ns","end_ns","id","bytes","aux"}, every value but name an
// unsigned integer (gpu_op_name and gpu_dispatch have additional fields). Times are ns of the
// mach_absolute_time domain (ticks * numer / denom: ns since boot, the
// clock of CACurrentMediaTime and of Metal's GPUStartTime); start_ns == end_ns is a point event. Rows are in
// write order, not time order (per thread, then per writer pass): sort by time to read.
//
//   tpc_*              the transport's rows: id is the message's seq on its link, plus 2^32 on link 1 (each link
//                      has its own seq space and proxy thread); bytes the message's bytes on the wire (LL or dense).
//   tpc_encode         point, Context::next_seq on the evaluating thread (encode of the all_sum); one row per seq.
//                      id seq, bytes message bytes on the wire, aux messages of that all_sum.
//   tpc_doorbell       point, the proxy saw the seq's doorbell (all frames staged). id seq, bytes message bytes,
//                      aux the TPC_I_POSTED word it read (how far the GPU had rung).
//   tpc_post           interval, stamped right before ibv_post_send and after it returned. id seq, bytes message
//                      bytes, aux send slot ((seq - 1) % ns).
//   tpc_send_cqe       point, the stamp of the proxy's send-CQ poll that reaped it (one stamp per poll that
//                      returned completions). id seq (= wr_id), bytes message bytes, aux send slot.
//   tpc_recv_cqe       point, likewise for the recv CQ: when the proxy reaped the peer's message for seq, not when
//                      it arrived (<= one proxy loop later while it spins; up to ~200 us later after idle_spin_ms
//                      without work). id seq, bytes byte_len, aux recv slot ((seq - 1) % nr).
//   gpu_commit         interval around MTLCommandBuffer::commit in MLX's CommandEncoder::commit (every command
//                      buffer MLX commits, on every stream). id command-buffer id (process counter from 1, taken at
//                      the buffer's first gpu_* encode row below, else at its commit), bytes MLX's input-element count
//                      of the buffer, aux dispatches (ops; 0: an empty buffer).
//   gpu_commit_reason  only when needs_commit triggered: id command buffer, aux bit 0 ops, bit 1 element count.
//                      Otherwise the commit is explicit (such as the end of an eval).
//   gpu_command_buffer [GPUStartTime, GPUEndTime] from its completed handler: when the GPU ran the buffer. id as
//                      gpu_commit, aux MTLCommandBufferStatus (4 completed, 5 error). start_ns/end_ns 0: Metal
//                      reported no GPU time (unobserved, e.g. an empty buffer), never a span starting at boot;
//                      readers drop such rows.
//   metal_kernel_schedule  [kernelStartTime, kernelEndTime]: Metal's CPU-side (OS kernel) scheduling of the
//                      buffer, not shader execution. id, aux as gpu_command_buffer.
//   gpu_completed      point, when the completed handler ran (host). id, aux as gpu_command_buffer.
//   gpu_compute_pass   (LEO_TIMELINE_PASSES=1) [start, end] of one compute encoder on the GPU: Metal's
//                      stage-boundary timestamps at the encoder's start and end, mapped to timeline ns
//                      (compute_pass.h). The envelope of all its dispatches and fast-fence spins, not per dispatch;
//                      encoders of one buffer with no fence between them may overlap. id as gpu_commit, bytes the
//                      encoder's ordinal in that buffer from 1 (the bytes-th gpu_encoder_end row of the same id),
//                      aux MTLCommandBufferStatus (always 4: only completed buffers' passes are kept). Written only
//                      when both samples are inside [GPUStartTime, GPUEndTime] within 1 us; an event row (counts
//                      toward the limit).
//   jaccl_all_sum, jaccl_all_gather
//                      interval of the JACCL call on MLX's CPU communication stream (post to completion of the
//                      whole collective). id JACCL call counter from 1, bytes input bytes per rank, aux group size.
//   jaccl_post_send, jaccl_post_recv
//                      interval around ibv_post_send / ibv_post_recv inside JACCL. id wr_id, bytes SGE length.
//   jaccl_send_cqe, jaccl_recv_cqe
//                      point, the JACCL poll that returned it (one stamp per non-empty poll). id wr_id, bytes
//                      byte_len (recv; 0 for send), aux ibv_wc_status.
//   engram_rows        interval of one EngramRows evaluation on its MLX CPU stream (madvise and copy of the rows,
//                      decode included). id rows, bytes bytes read (weights and scales), aux thread CPU ns
//                      (0 also on captures from before CPU stamps). engram_rows_copy is the copy and scale decode
//                      only, same fields.
//   engram_hash       whole EngramHash evaluation on the CPU stream; engram_hash_math ends before page advice.
//                      id tokens, bytes number of hashed IDs across all tables, aux thread CPU ns.
//   engram_hash_advice, engram_rows_advice
//                      interval advising one tensor. id 2*table + tensor (0 weight, 1 scale; table=0 within one
//                      EngramRows call), bytes number of madvise calls, aux thread CPU ns. Advice time excludes
//                      mincore probes, which are counted in the outer interval.
//   engram_hash_pages, engram_rows_pages
//                      the corresponding advice interval's same timestamps; id page references advised (repeated
//                      pages counted again), bytes successful mincore samples, aux resident samples. Up to eight
//                      evenly spaced rows per tensor contribute one sampled page each, before that tensor's advice.
//                      This is mapping residency at the sample, not a count of cache misses or disk reads.
//   engram_read        interval of one prefill Engram staging job (engram_stage.h), from its staging to the reader's
//                      last read for it. id the chunk's first position, bytes bytes the reader read into the staging
//                      (the row op may have read the others), aux the Engram table (index in the config's Engram
//                      layers).
//   engram_ahead       the stager's reader bringing the pages of one hint, rows a request still in line will read, into
//                      the file cache: from its first batch to its end, the jobs read in between included. id the
//                      request, bytes pages advised (fewer than the hint's when the request left the line), aux the
//                      table.
//   engram_rows_wait   a split read's op with a staged job, waiting for its layout: from the op's start until the job
//                      is laid out, ends, or the op's deadline. id rows, bytes how it ended (0 the job was laid out or
//                      failed before it was, 1 it was dropped, 2 the deadline), aux thread CPU ns. engram_rows_copy of
//                      such an op covers the chunks it copied into the staging and the rows it took from there; what is
//                      then missing follows as engram_rows_advice, then engram_rows_fallback: their copy from the mmap
//                      (id rows, bytes bytes, aux thread CPU ns).
//   engram_rows_staged interval of a staged EngramRows evaluation's copy (of a split read's op: from the staging
//                      only). id rows, bytes rows copied from the mmap (not in the staging), aux 1 when the op gave
//                      no advice (the job was done at its start; a split read's op: the job had every row), else 0.
//   engram_rows_queue  interval from an EngramRows op's enqueue (its eval_cpu on the evaluating thread) to the start
//                      of its task on the CPU stream: the time it queued behind the stream's earlier tasks (the
//                      collectives and earlier row ops). id rows, bytes 0, aux 1 when the op carries a staged job
//                      (a prefill op that found one), else 0. Only for ops enqueued while the timeline was on.
//   engram_retain      peer-row insertion on the CPU stream. id rows, bytes weight + float32 scale bytes,
//                      aux thread CPU ns. engram_retain_queue spans enqueue to task start (id rows).
//
//   Per-buffer contents. MLX encodes on the thread that evaluates (mlx::core::eval_impl calls gpu::eval there;
//   command encoders are per thread and stream) and the CPU stream's tasks run on that stream's thread: the gpu_*
//   rows below are host stamps taken while encoding, in encode order on one thread, and carry the id of the
//   command buffer they went into (gpu_commit's id). Order within a buffer: start_ns (ties: file order). Fence
//   and event keys are object addresses (MLX's Fence, the MTLSharedEvent), reused after the object is freed:
//   match a wait to the nearest earlier set or signal with the same key and a value >= the wait's.
//   gpu_dispatch        encode point. id command buffer, bytes encoder ordinal from 1, aux automatic barrier
//                       (0/1); kernel gpu_op_name id, grid and tg in threads.
//                       repeat (probe only, absent otherwise): the n-th extra issue of the dispatch before it.
//                       stage (probe only, absent on unmarked work): gpu_op_name id of the label
//                       "chunk/half/stage" (cpp/stage.h).
//   gpu_barrier         explicit barrier point: id command buffer, bytes encoder ordinal. Not counted in aux above.
//   host_phase          supplied host span in ns, aux gpu_op_name id.
//   gpu_op             interval around one primitive's eval_gpu (encoding, not execution). id command buffer,
//                      bytes dispatches it encoded (0: no kernel, e.g. a no-copy reshape), aux name id.
//   gpu_op_name        one per op name, by the writer pass that writes the first gpu_op using it (or an earlier
//                      one); not an event row (no limit, not counted): id name id (from 1), bytes 0, aux 0, and one
//                      more field, "op": the primitive's name() string. A thread takes a lock at its first use of a
//                      name.
//   gpu_fence_wait     point, MLX's fast-fence wait kernel (MLX_METAL_FAST_SYNCH=1): the GPU spins until the fence
//                      reaches the value, set by a cpu_fence_set or gpu_fence_update. id command buffer, bytes value,
//                      aux fence key.
//   gpu_fence_update   point, the fast-fence update kernel that sets the value for a waiter on another stream. id
//                      command buffer, bytes value, aux fence key.
//   gpu_event_wait     point, MTLCommandBuffer encodeWait on a shared event. id command buffer, bytes value, aux event
//                      key.
//   gpu_event_signal   point, encodeSignalEvent. id command buffer, bytes value, aux event key.
//   gpu_encoder_wait   point, one per MTLFence the ending compute encoder waits for (MLX's cross-encoder hazard
//                      tracking: the encoder's dispatches start after that earlier encoder's). id command buffer,
//                      bytes the command buffer whose encoder updated that fence (0: unknown), aux 1 when only a
//                      spin wait's wait-for-everything-in-flight rule added it, else 0 (an input it produced).
//   gpu_encoder_end    point, a compute encoder ended: the waits above apply to the gpu_op and gpu_fence_* rows of
//                      the buffer since its previous gpu_encoder_end. id command buffer, bytes MTLFences it waits for.
//   cpu_fence_set      point, the CPU stream stored a fast-fence value (releases gpu_fence_wait). id fence key, bytes
//                      value.
//   cpu_fence_wait     interval, a CPU-stream task spinning until a fast-fence value (set by gpu_fence_update) was
//                      seen: [start, return]. id fence key, bytes value.
//   cpu_event_wait     interval, a CPU-stream task waiting for a shared event's value: [start, return]. id event key,
//                      bytes value.
//   cpu_event_signal   point, the CPU stream signalled a shared event. id event key, bytes value.
//
//   timeline_start     first row: id pid, bytes the event limit, aux ring capacity per thread.
//   timeline_overflow  a thread's ring was full: [first, last] drop time since the writer's last pass, bytes ring
//                      capacity, aux events dropped. Any such row: the capture has holes.
//   timeline_limit     the event limit was reached and recording stopped. The writer pass that reaches it always
//                      writes one (aux may be 0); later passes write one per pass that still discarded events.
//                      start_ns the earliest event discarded in that pass, else when recording stopped: the
//                      capture is complete only before the smallest start_ns of all timeline_limit rows. bytes
//                      the limit, aux events discarded in that pass.
//   timeline_end       written by every flush(): id pid, bytes event rows written so far, aux events dropped
//                      (overflow) so far. The last one is the total.
//   timeline_pass_start  (LEO_TIMELINE_PASSES=1) once, after the first compute encoder initialised sampling: id 1
//                      on, 0 unsupported (every encoder unsampled), bytes sample pairs (encoders in flight that can
//                      be sampled), aux the reason when off (1 no timestamp counter set, 2 no stage-boundary
//                      sampling, 3 no counter sample buffer, 4 the device's CPU stamp is not on this clock).
//   timeline_pass_clock  point, a correlation pair of Device::sampleTimestamps: start_ns = end_ns the CPU stamp (ns,
//                      this clock), id the GPU timestamp at that moment. One at start, about one a second, one per
//                      flush.
//   timeline_pass_drop   encoders created unsampled because every pair was in use: [first, last] such encoder since
//                      the writer's last pass, bytes sample pairs, aux encoders. Passes are missing, no row is.
//   timeline_pass_invalid  aux passes resolved since the writer's last pass whose samples failed the checks
//                      (unwritten, unordered, outside their buffer, or the buffer failed); none is written.
//   timeline_pass_end    every flush, before timeline_end: id gpu_compute_pass rows recorded, bytes encoders dropped,
//                      aux invalid passes, all so far. Pass drops are not in timeline_end's aux: the capture has
//                      no holes, only unsampled encoders.
#pragma once

#include <atomic>
#include <cstdint>
#include <string>

namespace tpc::timeline {

// Row names, in this order: kNames in timeline.cpp.
enum Kind : uint32_t {
  kTpcEncode,
  kTpcDoorbell,
  kTpcPost,
  kTpcSendCqe,
  kTpcRecvCqe,
  kGpuCommit,
  kGpuCommandBuffer,
  kMetalKernelSchedule,
  kGpuCompleted,
  kJacclAllSum,
  kJacclAllGather,
  kJacclPostSend,
  kJacclPostRecv,
  kJacclSendCqe,
  kJacclRecvCqe,
  kEngramRows,
  kEngramRead,
  kGpuOp,
  kGpuFenceWait,
  kGpuFenceUpdate,
  kGpuEventWait,
  kGpuEventSignal,
  kGpuEncoderWait,
  kGpuEncoderEnd,
  kCpuFenceSet,
  kCpuFenceWait,
  kCpuEventWait,
  kCpuEventSignal,
  kEngramHash,
  kEngramHashMath,
  kEngramHashAdvice,
  kEngramHashPages,
  kEngramRowsAdvice,
  kEngramRowsPages,
  kEngramRowsCopy,
  kGpuComputePass,
  kEngramRowsStaged,
  kEngramRowsQueue,
  kEngramRetain,
  kEngramRetainQueue,
  kGpuDispatch,
  kGpuBarrier,
  kHostPhase,
  kGpuCommitReason,
  kEngramRowsWait,
  kEngramRowsFallback,
  kEngramAhead,
  kKinds,
};

extern std::atomic<bool> g_on;

inline bool on() { return g_on.load(std::memory_order_relaxed); }

// One event, t0/t1 in mach_absolute_time ticks (t0 == t1: a point event). Call only when on().
void record(Kind k, uint64_t t0, uint64_t t1, uint64_t id, uint64_t bytes, uint64_t aux);
// The same with t0/t1 already in ns of the mach_absolute_time domain.
void record_ns(Kind k, uint64_t t0_ns, uint64_t t1_ns, uint64_t id, uint64_t bytes, uint64_t aux);

// mach_absolute_time in ns (ticks * numer / denom, exact integer arithmetic).
uint64_t now_ns();
uint64_t ticks_to_ns(uint64_t ticks);

// Starts recording into `path` (truncated) and installs the MLX and JACCL hooks. Done at process start from
// the environment; tests call it directly. max_events: rows written before the capture stops (0: the
// default). Throws when a capture already runs or the file cannot be opened.
void start(const std::string& path, uint64_t max_events = 0);
// Writes every buffered event and a timeline_end row, then flushes the file. Thread-safe; no-op when never
// started.
void flush();

// Toggle between synchronized evals. Neither starts a timeline nor revives a capped one.
void set_recording(bool enabled);
// Whether JACCL's packet rows (jaccl_post_*, jaccl_*_cqe) are recorded next to its call rows; on by default.
void set_packets(bool enabled);
void phase(const char* name, uint64_t start_ns, uint64_t end_ns);
// Install only the coarse MLX commit and JACCL hooks, without starting a native timeline.
void install_signpost_hooks();
// Whether any MLX or JACCL hook is installed (tests: none when both facilities are off).
bool hooks_installed();
// Turns compute-pass timestamps on (compute_pass.h) with `pairs` sample pairs (0: the default) and installs the
// pass hook; LEO_TIMELINE_PASSES=1 does it at process start. Throws without a started timeline or when already on.
void passes_start(uint32_t pairs);

// The clock check (tests/timeline.rs): one kernel on its own Metal queue spins until the host releases it. The
// host stamps after it saw the kernel's start flag and before it releases it; Metal's GPUStartTime/GPUEndTime and
// the completed handler's stamp come back in ns. The kernel's encoder also carries a stage-boundary sample pair
// when the device supports it, mapped with compute_pass.h's clock. Every host value is in the domain of now_ns().
struct ClockProbe {
  uint64_t commit_ns = 0, commit_return_ns = 0, started_seen_ns = 0, release_ns = 0, gpu_start_ns = 0,
           gpu_end_ns = 0, completed_ns = 0;
  uint32_t polls = 0;    // the kernel's spins before it saw the release
  bool started = false;  // the kernel's start flag was seen within timeout_ms
  uint64_t status = 0;   // MTLCommandBufferStatus
  uint64_t pass_start_ns = 0, pass_end_ns = 0;  // the encoder's samples (0: not sampled or unwritten)
};
ClockProbe clock_probe(double timeout_ms);
// Records n tpc_encode events (id 1..n) from the calling thread as fast as it can (tests: ring overflow).
void test_burst(uint64_t n);

}  // namespace tpc::timeline
