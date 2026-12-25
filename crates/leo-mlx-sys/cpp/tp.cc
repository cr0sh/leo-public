// The RDMA transport, TpAllSum, window kernels and Engram CPU ops (src/tp.rs) as cxx functions.
// engram.cpp is included here because its primitives live in its anonymous namespace.
#include "leo-mlx-sys/cpp/tp.h"

#include <optional>
#include <stdexcept>
#include <string>

#include "tp/all_sum.h"
#include "tp/engram.cpp"
#include "tp/gpu_capture.h"
#include "tp/transport.h"
#include "tp/signpost.h"
#include "tp/timeline.h"
#include "tp/window_kernel.h"
#include "leo-mlx-sys/src/tp.rs.h"
#include "mlx/backend/metal/device.h"
#include "mlx/distributed/ops.h"

namespace leo {

namespace {

std::string to_string(rust::Str s) { return std::string(s.data(), s.size()); }

std::unique_ptr<array> boxed(array a) { return std::make_unique<array>(std::move(a)); }

std::unique_ptr<ArrayList> listed(std::vector<array> v) {
  auto l = std::make_unique<ArrayList>();
  l->v = std::move(v);
  return l;
}

// The dtype names window_kernel parses.
std::string dtype_name(mlx::core::Dtype t) {
  using namespace mlx::core;
  if (t == bfloat16) return "bfloat16";
  if (t == float16) return "float16";
  if (t == float32) return "float32";
  if (t == int32) return "int32";
  if (t == uint32) return "uint32";
  if (t == uint8) return "uint8";
  throw std::invalid_argument("leo: window_kernel output dtype not supported by window_kernel");
}

struct WindowCall {
  std::vector<array> inputs;
  std::vector<std::vector<int>> shapes;
  std::vector<std::string> dtypes;
};

// The window kernels' argument preparation: every input made row-contiguous (mx.contiguous). A consumer
// (role CONSUME, `producer` = its producer's first output) also depends on its producer in the graph even when the
// producer's output is not one of its inputs: its inputs go through mx.depends, so evaluating the consumer always
// encodes the producer first. A producer takes no `producer`.
WindowCall window_call(const KernelArgs& a, std::int32_t role, const ArrayList& producer) {
  if (role != tpc::ROLE_PRODUCE && role != tpc::ROLE_CONSUME) throw std::invalid_argument("leo: window role");
  if (producer.v.size() != (role == tpc::ROLE_CONSUME ? 1u : 0u))
    throw std::invalid_argument("leo: a consumer takes its producer's output, a producer none");
  WindowCall c;
  for (const auto& x : a.inputs) c.inputs.push_back(mlx::core::contiguous(x));
  if (role == tpc::ROLE_CONSUME) {
    if (c.inputs.empty()) throw std::invalid_argument("leo: a window consumer needs an input");
    c.inputs = mlx::core::depends(c.inputs, producer.v);
  }
  for (const auto& s : a.out_shapes) c.shapes.emplace_back(s.begin(), s.end());
  for (const auto& t : a.out_dtypes) c.dtypes.push_back(dtype_name(t));
  return c;
}

}  // namespace

// ---- scoped Xcode GPU capture ----
rust::String gpu_capture_unsupported() { return rust::String(tpc::gpu_capture::unsupported_reason()); }
void gpu_capture_start(rust::Str path) { tpc::gpu_capture::start(to_string(path)); }
void gpu_capture_stop() { tpc::gpu_capture::stop(); }

// ---- Instruments signposts ----

bool signpost_enabled() { return tpc::signpost::on(); }
void signpost_start(std::int32_t rank) { tpc::signpost::start(rank); }
void signpost_stop() { tpc::signpost::stop(); }
std::uint64_t signpost_begin(rust::Str name, std::uint64_t id, std::uint64_t request_id, std::uint64_t count) {
  return tpc::signpost::begin({name.data(), name.size()}, id, request_id, count);
}
void signpost_end(std::uint64_t token, std::uint64_t request_id, std::uint64_t count) {
  tpc::signpost::end(token, request_id, count);
}
void signpost_event(rust::Str name, std::uint64_t id, std::uint64_t request_id,
                    std::uint64_t count, std::uint64_t aux) {
  tpc::signpost::event({name.data(), name.size()}, id, request_id, count, aux);
}
SignpostStats signpost_stats() {
  auto s = tpc::signpost::stats();
  return {s.begins, s.ends, s.gpu_begins, s.gpu_ends, s.truncated, s.active};
}

// ---- the native timeline ----

std::uint64_t timeline_now_ns() { return tpc::timeline::now_ns(); }
bool timeline_enabled() { return tpc::timeline::on(); }
void timeline_flush() { tpc::timeline::flush(); }
void timeline_start(rust::Str path, std::uint64_t max_events) { tpc::timeline::start(to_string(path), max_events); }
void timeline_test_burst(std::uint64_t n) { tpc::timeline::test_burst(n); }
bool timeline_hooks_installed() { return tpc::timeline::hooks_installed(); }
void timeline_passes_start(std::uint32_t pairs) { tpc::timeline::passes_start(pairs); }

TimelineClockProbe timeline_clock_probe(double timeout_ms) {
  auto p = tpc::timeline::clock_probe(timeout_ms);
  return TimelineClockProbe{p.commit_ns,  p.commit_return_ns, p.started_seen_ns, p.release_ns,    p.gpu_start_ns,
                            p.gpu_end_ns, p.completed_ns,     p.polls,           p.started,       p.status,
                            p.pass_start_ns, p.pass_end_ns};
}

// ---- the transport and TpAllSum ----

// MLX's Device::get_library returns a cached library by name before it looks at the path, so loading
// "tpc_kernels" from `dir` here makes all_sum.cpp's later get_library("tpc_kernels", binary_dir()) find it.
void tp_load_metallib(rust::Str dir) {
  mlx::core::metal::device(mlx::core::Device::gpu).get_library("tpc_kernels", to_string(dir));
  tpc::warm_kernels();
}

void tp_init(const TpInit& c) {
  tpc::Config cfg;
  cfg.rank = c.rank;
  cfg.peer = std::string(c.peer.data(), c.peer.size());
  cfg.port = c.port;
  cfg.nbytes = c.nbytes;
  cfg.maxpolls = c.maxpolls;
  cfg.watchdog_ms = c.watchdog_ms;
  cfg.boot_timeout_s = c.boot_timeout_s;
  cfg.keepalive_us = c.keepalive_us;
  cfg.devices.clear();
  for (const auto& d : c.devices) cfg.devices.emplace_back(d.data(), d.size());
  tpc::warm_kernels();
  tpc::Context::create(cfg);
}

void tp_check() { tpc::Context::require().check(); }
void tp_abort(rust::Str why) { tpc::Context::require().abort(to_string(why), 0); }

void tp_shutdown() {
  if (auto* c = tpc::Context::instance()) c->shutdown();
}

std::uint32_t tp_encoded(std::uint32_t link) { return tpc::Context::require().encoded(link); }
std::uint32_t tp_split(std::uint32_t msgs, std::uint32_t links) { return tpc::split(msgs, links); }
std::uint32_t tp_dense_min() { return TPC_DENSE_MIN; }
void tp_inject_hang(std::uint32_t link, std::uint32_t seq) { tpc::Context::require().inject_hang(link, seq); }
void tp_inject_drop(std::uint32_t link, std::uint32_t seq) { tpc::Context::require().inject_drop(link, seq); }
rust::String tp_stats_json() { return rust::String(tpc::Context::require().stats_json()); }
std::unique_ptr<array> tp_all_sum(const array& x) { return boxed(tpc::all_sum(x)); }

std::unique_ptr<array> tp_all_sum_unit(const array& x, const array& window, const array& window1,
                                       std::uint32_t seq, std::uint32_t seq1, std::int64_t send_off,
                                       std::int64_t recv_off, std::uint32_t maxpolls, std::uint32_t msgs,
                                       std::uint32_t slots, std::uint32_t stride, std::uint32_t links) {
  return boxed(tpc::all_sum_unit(x, window, window1, seq, seq1, send_off, recv_off, maxpolls, msgs, slots, stride,
                                 links));
}

// ---- window kernels ----

void tp_set_jit_prefix(rust::Str prefix) { tpc::set_jit_prefix(to_string(prefix)); }

std::unique_ptr<ArrayList> tp_window_kernel_unit(rust::Str name, rust::Str source, const KernelArgs& args,
                                                 std::int32_t role, const ArrayList& producer, const array& window,
                                                 std::uint32_t seq, std::uint64_t send_off, std::uint64_t recv_off,
                                                 std::uint32_t maxpolls, std::uint32_t count_per_tg,
                                                 std::uint32_t messages, std::uint32_t unit_stride,
                                                 std::uint32_t unit_slots) {
  auto c = window_call(args, role, producer);
  return listed(tpc::window_kernel(to_string(name), to_string(source), c.inputs, c.shapes, c.dtypes, args.grid,
                                   args.threadgroup, role, window, std::nullopt, seq, send_off, recv_off, maxpolls,
                                   count_per_tg, messages, unit_stride, unit_slots));
}

std::unique_ptr<ArrayList> tp_window_kernel_context(rust::Str name, rust::Str source, const KernelArgs& args,
                                                    std::int32_t role, const ArrayList& producer,
                                                    std::uint32_t count_per_tg, std::uint32_t messages) {
  auto c = window_call(args, role, producer);
  std::optional<array> prod;
  if (!producer.v.empty()) prod = producer.v[0];
  return listed(tpc::window_kernel(to_string(name), to_string(source), c.inputs, c.shapes, c.dtypes, args.grid,
                                   args.threadgroup, role, std::nullopt, prod, 0, 0, 0, 0, count_per_tg, messages));
}

// ---- JACCL ----

std::unique_ptr<Group> jaccl_init() {
  return std::make_unique<Group>(Group{mlx::core::distributed::init(/*strict=*/true, "jaccl")});
}

std::int32_t group_rank(const Group& g) { return g.g.rank(); }
std::int32_t group_size(const Group& g) { return g.g.size(); }

std::unique_ptr<array> group_all_sum(const array& x, const Group& g) {
  return boxed(mlx::core::distributed::all_sum(x, g.g));
}

std::unique_ptr<array> group_all_gather(const array& x, const Group& g) {
  return boxed(mlx::core::distributed::all_gather(x, g.g));
}

// ---- Engram ----

std::unique_ptr<EngramRows> engram_rows_new(rust::Str path, std::int64_t w_off, std::int64_t w_rows,
                                            std::int64_t w_rowbytes, std::int64_t s_off,
                                            std::int64_t s_rowbytes, std::size_t cap) {
  auto r = std::make_shared<Rows>(to_string(path), w_off, w_rows, w_rowbytes, s_off, w_rows, s_rowbytes);
  if (cap >= sizeof(engram_retained::Cache))
    r->t->retained = std::make_unique<engram_retained::Cache>(cap, w_rows, w_rowbytes, s_rowbytes);
  return std::make_unique<EngramRows>(EngramRows{std::move(r)});
}

std::size_t engram_retained_bytes(const EngramRows& r) {
  const auto& cache = static_cast<Rows*>(r.impl.get())->t->retained;
  return cache ? cache->bytes() : 0;
}

std::size_t engram_retained_hits(const EngramRows& r) {
  const auto& cache = static_cast<Rows*>(r.impl.get())->t->retained;
  return cache ? cache->hits() : 0;
}

std::size_t engram_rows_pieces(const EngramRows& r) { return static_cast<Rows*>(r.impl.get())->t->pieces(); }

void engram_rows_deactivate(const EngramRows& r, std::size_t piece) {
  static_cast<Rows*>(r.impl.get())->t->deactivate(piece);
}

std::unique_ptr<array> engram_retain(const EngramRows& r, rust::Slice<const std::int64_t> ids, std::size_t start,
                                    const array& w, const array& s) {
  auto t = static_cast<Rows*>(r.impl.get())->t;
  if (!t->retained || w.ndim() != 2 || s.ndim() != 2 || w.shape(0) != s.shape(0) ||
      w.shape(1) != t->w_rowbytes || s.shape(1) != t->s_rowbytes || w.dtype() != mx::uint8 ||
      s.dtype() != mx::float32 || start > size_t(w.shape(0)) || ids.size() > size_t(w.shape(0)) - start)
    throw std::invalid_argument("invalid Engram retention source");
  auto op = std::make_shared<RetainRows>(t, std::vector<int64_t>(ids.begin(), ids.end()), start);
  auto cpu = mx::default_stream(mx::Device::cpu);
  return boxed(array::make_arrays({{1}}, {mx::uint8}, std::move(op),
                                  {mx::contiguous(w, false, cpu), mx::contiguous(s, false, cpu)})[0]);
}

namespace {
// The Engram ops read their inputs' data as dense rows: `x` made row-contiguous, on the ops' own CPU stream. On the
// GPU stream (the default) this step, a no-op for dense arrays, would make the GPU wait for the CPU task before it.
array dense(const array& x) { return mx::contiguous(x, false, mx::default_stream(mx::Device::cpu)); }
}  // namespace

std::unique_ptr<ArrayList> engram_rows_call(const EngramRows& r, const array& ids) {
  return listed(static_cast<Rows*>(r.impl.get())->call(dense(ids)));
}

std::unique_ptr<ArrayList> engram_rows_call_joined(const EngramRows& r, const ArrayList& ids) {
  auto joined = mx::concatenate(ids.v, 1, mx::default_stream(mx::Device::cpu));
  return listed(static_cast<Rows*>(r.impl.get())->call(dense(joined)));
}

namespace {
engram_stage::Stager& stager(const EngramStager& s) { return *static_cast<engram_stage::Stager*>(s.impl.get()); }
}  // namespace

std::unique_ptr<ArrayList> engram_rows_call_staged(const EngramRows& r, const array& ids, const EngramStager& s,
                                                   std::int64_t key, bool owned) {
  auto* rows = static_cast<Rows*>(r.impl.get());
  // Only a job staged for this very table (the same mapping, strides and file) can feed its op.
  const int table = stager(s).index_of(rows->t.get());
  auto job = table < 0 ? nullptr : stager(s).take(table, key);
  return listed(rows->call(mlx::core::contiguous(ids), std::move(job), owned));
}

std::unique_ptr<EngramStager> engram_stager_new(const EngramTables& t, std::size_t cap) {
  std::vector<engram_stage::Source> sources;
  for (const auto& p : t.tables) {
    const auto& tb = *static_cast<const Table*>(p.get());
    sources.push_back({p, tb.base, tb.fd, tb.w_rows, tb.w_off, tb.w_rowbytes, tb.s_off, tb.s_rowbytes});
  }
  return std::make_unique<EngramStager>(
      EngramStager{std::make_shared<engram_stage::Stager>(std::move(sources), cap)});
}

bool engram_stager_stage(const EngramStager& s, std::int32_t table, std::int64_t key,
                         rust::Slice<const std::int64_t> ids, bool carry) {
  return stager(s).stage(table, key, ids.data(), ids.size(), carry);
}
void engram_stager_clear(const EngramStager& s, bool keep_carried) { stager(s).clear(keep_carried); }
bool engram_stager_discard(const EngramStager& s, std::int32_t table, std::int64_t key) {
  return stager(s).discard(table, key);
}
void engram_stager_set_line(const EngramStager& s, rust::Slice<const std::uint64_t> ids) {
  stager(s).set_line(ids.data(), ids.size());
}
void engram_stager_ahead(const EngramStager& s, std::uint64_t id, std::int32_t table,
                         rust::Slice<const std::int64_t> rows) {
  stager(s).ahead(id, table, rows.data(), rows.size());
}
std::size_t engram_stager_untaken(const EngramStager& s) { return stager(s).untaken(); }
bool engram_stager_wait_idle(const EngramStager& s, std::int32_t ms) { return stager(s).wait_idle(ms); }
EngramStageCounters engram_stager_counters(const EngramStager& s) {
  const auto& c = stager(s).counters();
  return {c.jobs.load(),        c.declined.load(),    c.dropped.load(),
          c.failed.load(),      c.extents.load(),     c.staged_rows.load(),
          c.copied_rows.load(), c.fallback_rows.load(), c.advised_rows.load(),
          c.wait_ns.load(),     c.timeouts.load(),    c.incomplete.load(),
          c.ahead_pages.load(), (std::uint64_t)std::max<std::int64_t>(0, c.live.load())};
}
void engram_stage_test_fault(std::int32_t mode) { engram_stage::test_fault() = mode; }
void engram_stage_test_wait(std::int32_t ms) { engram_stage::wait_ms() = ms; }

std::unique_ptr<EngramTables> engram_tables_new() { return std::make_unique<EngramTables>(); }

void engram_tables_push(EngramTables& t, const EngramRows& r) {
  t.tables.push_back(static_cast<Rows*>(r.impl.get())->t);
}

std::unique_ptr<EngramHasher> engram_hasher_new(rust::Slice<const std::int64_t> token_map,
                                                rust::Slice<const std::int64_t> multipliers,
                                                rust::Slice<const std::int64_t> primes,
                                                rust::Slice<const std::int64_t> offsets, std::int64_t pad_id,
                                                std::int32_t layers, std::int32_t depth, std::int32_t heads,
                                                const EngramTables& prefetch) {
  auto view = [](rust::Slice<const std::int64_t> s) { return std::span(s.data(), s.size()); };
  std::vector<std::shared_ptr<Table>> tables;
  for (const auto& t : prefetch.tables) tables.push_back(std::static_pointer_cast<Table>(t));
  auto h = std::make_shared<Hasher>(view(token_map), view(multipliers), view(primes), view(offsets), pad_id, layers,
                                    depth, heads, std::move(tables));
  return std::make_unique<EngramHasher>(EngramHasher{std::move(h)});
}

std::unique_ptr<ArrayList> engram_hasher_call(const EngramHasher& h, const array& token, const array& history) {
  return listed(static_cast<Hasher*>(h.impl.get())->call(dense(token), dense(history)));
}

}  // namespace leo
