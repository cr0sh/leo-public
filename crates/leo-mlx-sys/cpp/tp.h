// The RDMA transport, TpAllSum, window kernels and Engram CPU ops (cpp/tp), and JACCL (src/tp.rs),
// as cxx functions.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "leo-mlx-sys/cpp/shim.h"
#include "mlx/distributed/distributed.h"

namespace leo {

struct TpInit;              // defined by the bridge
struct TimelineClockProbe;  // defined by the bridge
struct EngramStageCounters;  // defined by the bridge

// ---- Instruments signposts (tp/signpost.h) ----
struct SignpostStats;
bool signpost_enabled();
void signpost_start(std::int32_t rank);
void signpost_stop();
std::uint64_t signpost_begin(rust::Str name, std::uint64_t id, std::uint64_t request_id, std::uint64_t count);
void signpost_end(std::uint64_t token, std::uint64_t request_id, std::uint64_t count);
void signpost_event(rust::Str name, std::uint64_t id, std::uint64_t request_id, std::uint64_t count, std::uint64_t aux);
SignpostStats signpost_stats();

// ---- scoped Xcode GPU capture (tp/gpu_capture.h) ----
rust::String gpu_capture_unsupported();
void gpu_capture_start(rust::Str path);
void gpu_capture_stop();

// ---- the native timeline (tp/timeline.h) ----
std::uint64_t timeline_now_ns();
bool timeline_enabled();
void timeline_flush();
void timeline_start(rust::Str path, std::uint64_t max_events);
TimelineClockProbe timeline_clock_probe(double timeout_ms);
void timeline_test_burst(std::uint64_t n);
bool timeline_hooks_installed();
void timeline_passes_start(std::uint32_t pairs);

// ---- the transport (tpc::Context) and TpAllSum ----
void tp_load_metallib(rust::Str dir);
void tp_init(const TpInit& c);
void tp_check();
void tp_abort(rust::Str why);
void tp_shutdown();
std::uint32_t tp_encoded(std::uint32_t link);
std::uint32_t tp_split(std::uint32_t msgs, std::uint32_t links);
std::uint32_t tp_dense_min();
void tp_inject_hang(std::uint32_t link, std::uint32_t seq);
void tp_inject_drop(std::uint32_t link, std::uint32_t seq);
rust::String tp_stats_json();
std::unique_ptr<array> tp_all_sum(const array& x);
std::unique_ptr<array> tp_all_sum_unit(const array& x, const array& window, const array& window1,
                                       std::uint32_t seq, std::uint32_t seq1, std::int64_t send_off,
                                       std::int64_t recv_off, std::uint32_t maxpolls, std::uint32_t msgs,
                                       std::uint32_t slots, std::uint32_t stride, std::uint32_t links);

// ---- window kernels ----
void tp_set_jit_prefix(rust::Str prefix);
// `producer`: a consumer's producer (one array, its first output; the consumer depends on it in the graph), empty
// for a producer.
// Unit mode: `window` is the window; seq, offsets, poll bound and ring geometry as given.
std::unique_ptr<ArrayList> tp_window_kernel_unit(rust::Str name, rust::Str source, const KernelArgs& args,
                                                 std::int32_t role, const ArrayList& producer, const array& window,
                                                 std::uint32_t seq, std::uint64_t send_off, std::uint64_t recv_off,
                                                 std::uint32_t maxpolls, std::uint32_t count_per_tg,
                                                 std::uint32_t messages, std::uint32_t unit_stride,
                                                 std::uint32_t unit_slots);
// Context mode: the transport's window; a producer takes its seqs from the context, a consumer from `producer`
// (one array, its producer's first output; empty for a producer).
std::unique_ptr<ArrayList> tp_window_kernel_context(rust::Str name, rust::Str source, const KernelArgs& args,
                                                    std::int32_t role, const ArrayList& producer,
                                                    std::uint32_t count_per_tg, std::uint32_t messages);

// ---- JACCL (mlx::core::distributed) ----
struct Group {
  mlx::core::distributed::Group g;
};
std::unique_ptr<Group> jaccl_init();
std::int32_t group_rank(const Group& g);
std::int32_t group_size(const Group& g);
std::unique_ptr<array> group_all_sum(const array& x, const Group& g);
std::unique_ptr<array> group_all_gather(const array& x, const Group& g);

// ---- Engram CPU-stream ops (engram.cpp's Rows and Hasher, defined in its anonymous namespace) ----
struct EngramRows {
  std::shared_ptr<void> impl;  // Rows
};
struct EngramTables {
  std::vector<std::shared_ptr<void>> tables;  // Table, one per layer (the hash op's prefetch, the prefill stager)
};
struct EngramHasher {
  std::shared_ptr<void> impl;  // Hasher
};
struct EngramStager {
  std::shared_ptr<void> impl;  // engram_stage::Stager
};
std::unique_ptr<EngramRows> engram_rows_new(rust::Str path, std::int64_t w_off, std::int64_t w_rows,
                                            std::int64_t w_rowbytes, std::int64_t s_off,
                                            std::int64_t s_rowbytes, std::size_t cap);
std::unique_ptr<array> engram_retain(const EngramRows& r, rust::Slice<const std::int64_t> ids, std::size_t start,
                                    const array& w, const array& s);
std::size_t engram_retained_bytes(const EngramRows& r);
std::size_t engram_retained_hits(const EngramRows& r);
std::size_t engram_rows_pieces(const EngramRows& r);
void engram_rows_deactivate(const EngramRows& r, std::size_t piece);
std::unique_ptr<ArrayList> engram_rows_call(const EngramRows& r, const array& ids);
std::unique_ptr<ArrayList> engram_rows_call_joined(const EngramRows& r, const ArrayList& ids);
std::unique_ptr<ArrayList> engram_rows_call_staged(const EngramRows& r, const array& ids, const EngramStager& s,
                                                   std::int64_t key, bool owned);
std::unique_ptr<EngramStager> engram_stager_new(const EngramTables& t, std::size_t cap);
bool engram_stager_stage(const EngramStager& s, std::int32_t table, std::int64_t key,
                         rust::Slice<const std::int64_t> ids, bool carry);
void engram_stager_clear(const EngramStager& s, bool keep_carried);
bool engram_stager_discard(const EngramStager& s, std::int32_t table, std::int64_t key);
void engram_stager_set_line(const EngramStager& s, rust::Slice<const std::uint64_t> ids);
void engram_stager_ahead(const EngramStager& s, std::uint64_t id, std::int32_t table,
                         rust::Slice<const std::int64_t> rows);
std::size_t engram_stager_untaken(const EngramStager& s);
bool engram_stager_wait_idle(const EngramStager& s, std::int32_t ms);
EngramStageCounters engram_stager_counters(const EngramStager& s);
void engram_stage_test_fault(std::int32_t mode);
void engram_stage_test_wait(std::int32_t ms);
std::unique_ptr<EngramTables> engram_tables_new();
void engram_tables_push(EngramTables& t, const EngramRows& r);
std::unique_ptr<EngramHasher> engram_hasher_new(rust::Slice<const std::int64_t> token_map,
                                                rust::Slice<const std::int64_t> multipliers,
                                                rust::Slice<const std::int64_t> primes,
                                                rust::Slice<const std::int64_t> offsets, std::int64_t pad_id,
                                                std::int32_t layers, std::int32_t depth, std::int32_t heads,
                                                const EngramTables& prefetch);
std::unique_ptr<ArrayList> engram_hasher_call(const EngramHasher& h, const array& token, const array& history);

}  // namespace leo
