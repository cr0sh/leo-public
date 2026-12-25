// Engram hash + row read as MLX CPU-stream primitives. A hash op made with the tables also madvises the rows of every
// table at once (a plain decode step's); without them it advises nothing, and each row op's own advice is the only one.
//
// Python builds step t+1 without reading the sampled token: EngramHash and EngramRows
// are graph nodes on MLX's CPU stream. The scheduler runs them when their input (the
// lazy token of step t, computed on the GPU) is ready; the GPU waits on the outputs at
// one event before the first Engram layer. No host synchronisation in Python.
//
// EngramHash(tokens [1,T], history [1,D] int64) -> (new history [1,D], ids_l [1,T,D*H] int64 per layer l)
//   T = 1 (a decode step) or the R tokens of a verify block (each token hashed over the history and the block's
//   tokens before it, as NgramHash.__call__ does for a [1, T] input).
//   token_map, rolling XOR hash, primes and offsets exactly as NgramHash.__call__ (B = 1).
// EngramRows(ids [1,1,N] int64) -> (weights uint8 [N, W], scales float32 [N, S])
//   N rows of a float8 table + E8M0 scales read from an mmap of the safetensors file
//   (madvise WILLNEED on all pages first); E8M0 e -> float32 2^(e-127) bit-exactly.
//   The fp8 decode and the scale multiply stay MLX ops in Python (same graph as the baseline).
//   A prefill op may carry the job its rows were staged into ahead of it (engram_stage.h): rows read into the
//   staging are copied from there, the rest from the mmap. A split read's op waits for the job's layout within a
//   bound, helps to copy its rows, and advises only what is then missing; any other op never waits and skips the
//   advice once the job is done.
//   With the native timeline on, each evaluation is an engram_rows row and an engram_rows_queue row (timeline.h).
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "mlx/mlx.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/primitives.h"

#include "engram_retained.h"
#include "engram_stage.h"
#include "timeline.h"

namespace mx = mlx::core;

namespace {

struct Table {
  std::unique_ptr<engram_retained::Cache> retained;
  uint8_t* base = nullptr;
  size_t size = 0;
  int fd = -1;  // the file that is mapped, for F_RDADVISE
  int64_t w_off, w_rows, w_rowbytes, s_off, s_rows, s_rowbytes;
  std::string path;
  ~Table() {
    if (base) munmap(base, size);
    if (fd >= 0) ::close(fd);
  }

  // The file in pieces of 1 GiB, whole pages, the last one shorter: what one call of deactivate takes.
  static constexpr size_t kPiece = size_t(1) << 30;
  size_t pieces() const { return (size + kPiece - 1) / kPiece; }

  // Moves piece `i`'s cached pages to the kernel's inactive list, where they count as available memory. It evicts and
  // reads nothing, and is only advice to the kernel: safe beside any reader. It has to be this mapping: the advice clears
  // the marks of use of the pages this process has mapped here, and no others. The marks of the reads made here outlive
  // the same advice through another mapping, those of an earlier process's reads outlive this one, and under memory
  // pressure the kernel puts marked pages back on the active list.
  void deactivate(size_t i) const {
    if (i >= pieces()) throw std::out_of_range("leo_engram.Rows: no piece " + std::to_string(i) + " in " + path);
    if (madvise(base + i * kPiece, std::min(kPiece, size - i * kPiece), MADV_DONTNEED))
      throw std::system_error(errno, std::generic_category(), "madvise " + path);
  }
};

namespace tl = tpc::timeline;

uint64_t cpu_ns() {
  timespec t{};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t)) return 0;
  return uint64_t(t.tv_sec) * 1'000'000'000 + t.tv_nsec;
}

struct CpuSpan {
  uint64_t wall = 0, cpu = 0;
  explicit CpuSpan(bool trace) {
    if (trace) {
      wall = tl::now_ns();
      cpu = cpu_ns();
    }
  }
  uint64_t finish(tl::Kind kind, uint64_t id, uint64_t bytes) const {
    const auto end_cpu = cpu_ns();
    const auto end = tl::now_ns();
    tl::record_ns(kind, wall, end, id, bytes, cpu && end_cpu >= cpu ? end_cpu - cpu : 0);
    return end;
  }
};

using engram_stage::page_extent;

// Advise the same ranges, in the same order, whether tracing or not. Without tracing no page counts,
// clocks or residency probes are taken. Trace up to eight page references per tensor, before advice.
void advise_rows(const Table& t, const int64_t* row, int64_t n, bool trace, bool hash, uint64_t table = 0) {
  const uintptr_t page = sysconf(_SC_PAGESIZE);
  auto advise = [&](int64_t off, int64_t rowbytes, uint64_t tensor) {
    auto extent = [&](int64_t i) { return page_extent((uintptr_t)(t.base + off + row[i] * rowbytes), rowbytes, page); };
    if (!trace) {
      for (int64_t i = 0; i < n; ++i) {
        const auto [base, len] = extent(i);
        madvise((void*)base, len, MADV_WILLNEED);
      }
      return;
    }
    uint64_t advised_bytes = 0, sampled = 0, resident = 0;
    const auto samples = std::min<int64_t>(n, 8);
    for (int64_t i = 0; i < samples; ++i) {
      const auto [base, len] = extent(i * n / samples);
      const auto p = base + page * (i % (len / page));
      char status = 0;
      if (mincore((void*)p, page, &status) == 0) {
        ++sampled;
        resident += (status & MINCORE_INCORE) != 0;
      }
    }
    const CpuSpan span(true);
    for (int64_t i = 0; i < n; ++i) {
      const auto [base, len] = extent(i);
      madvise((void*)base, len, MADV_WILLNEED);
      advised_bytes += len;
    }
    const auto end = span.finish(hash ? tl::kEngramHashAdvice : tl::kEngramRowsAdvice, 2 * table + tensor, n);
    tl::record_ns(hash ? tl::kEngramHashPages : tl::kEngramRowsPages, span.wall, end, advised_bytes / page, sampled, resident);
  };
  advise(t.w_off, t.w_rowbytes, 0);
  advise(t.s_off, t.s_rowbytes, 1);
}

struct HashConsts {
  std::vector<int64_t> token_map;
  std::vector<int64_t> mult;     // [L, D+1]
  std::vector<int64_t> primes;   // [L, D, H]
  std::vector<int64_t> offsets;  // [L, D*H]
  int64_t pad_id;
  int L, D, H;
  std::vector<std::shared_ptr<const Table>> prefetch;  // per layer; empty: no prefetch
};

inline int64_t floor_mod(int64_t a, int64_t b) {
  int64_t r = a % b;
  return (r != 0 && ((r < 0) != (b < 0))) ? r + b : r;
}

int64_t read_token(const mx::array& a, int64_t t) {
  switch (a.dtype()) {
    case mx::uint32: return a.data<uint32_t>()[t];
    case mx::int32: return a.data<int32_t>()[t];
    case mx::int64: return a.data<int64_t>()[t];
    case mx::uint8: return a.data<uint8_t>()[t];
    case mx::uint16: return a.data<uint16_t>()[t];
    case mx::int16: return a.data<int16_t>()[t];
    default: throw std::runtime_error("EngramHash: unsupported token dtype");
  }
}

class EngramHash : public mx::Primitive {
 public:
  EngramHash(mx::Stream s, std::shared_ptr<const HashConsts> c) : Primitive(s), c_(std::move(c)) {}

  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    for (auto& o : outputs) o.set_data(mx::allocator::malloc(o.nbytes()));
    auto& enc = mx::cpu::get_command_encoder(stream());
    enc.dispatch([c = c_, tok = inputs[0], hist = inputs[1], outs = outputs]() mutable {
      const int D = c->D, H = c->H, L = c->L;
      const int64_t T = tok.size();  // 1 (a decode step) or the R tokens of a verify block
      const bool trace = tl::on();
      const CpuSpan span(trace);
      if (!tok.flags().row_contiguous || !hist.flags().row_contiguous) {
        fprintf(stderr, "[leo_engram] EngramHash: tokens / history not row-contiguous\n");
        abort();
      }
      const int64_t* h = hist.data<int64_t>();
      std::vector<int64_t> joined(D + T);
      for (int i = 0; i < D; ++i) joined[i] = h[i];
      for (int64_t t = 0; t < T; ++t) {
        int64_t id = read_token(tok, t);
        if (id < 0 || id >= (int64_t)c->token_map.size()) {
          fprintf(stderr, "[leo_engram] token id %lld outside the Engram vocabulary\n", (long long)id);
          abort();
        }
        joined[D + t] = c->token_map[id];
      }
      int64_t* new_hist = outs[0].data<int64_t>();
      for (int i = 0; i < D; ++i) new_hist[i] = joined[T + i];
      std::vector<int64_t> look(D + 1);
      for (int64_t t = 0; t < T; ++t) {
        // lookback[shift] = joined[D + t - shift], padded once a -1 has been seen (blocked accumulates)
        bool blocked = false;
        for (int shift = 0; shift <= D; ++shift) {
          int64_t src = joined[D + t - shift];
          blocked |= (src == -1);
          look[shift] = blocked ? c->pad_id : src;
        }
        for (int l = 0; l < L; ++l) {
          int64_t* out = outs[1 + l].data<int64_t>() + t * D * H;
          const int64_t* m = &c->mult[l * (D + 1)];
          int64_t rolling = look[0] * m[0];
          for (int shift = 1; shift <= D; ++shift) {
            rolling ^= look[shift] * m[shift];
            for (int k = 0; k < H; ++k) {
              int idx = (shift - 1) * H + k;
              out[idx] = floor_mod(rolling, c->primes[(l * D + shift - 1) * H + k]) + c->offsets[l * D * H + idx];
            }
          }
        }
      }
      if (trace) span.finish(tl::kEngramHashMath, T, T * D * H * L);
      // Start the page reads of every table's rows now, so they overlap each other and the
      // GPU instead of queueing behind this layer's row copy on the stream thread.
      if (!c->prefetch.empty())
        for (int l = 0; l < L; ++l) {
          const auto& table = *c->prefetch[l];
          const auto* ids = outs[1 + l].data<int64_t>();
          if (table.retained) {
            std::vector<int64_t> misses;
            table.retained->lookup(ids, T * D * H, misses);
            advise_rows(table, misses.data(), misses.size(), trace, true, l);
          } else {
            advise_rows(table, ids, T * D * H, trace, true, l);
          }
        }
      if (trace) span.finish(tl::kEngramHash, T, T * D * H * L);
    });
  }
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("EngramHash runs on the CPU stream only");
  }
  const char* name() const override { return "EngramHash"; }

 private:
  std::shared_ptr<const HashConsts> c_;
};

// The gathers have already been submitted. This independent CPU-stream task
// consumes their buffers without a nested evaluation or a dependency from GPU takes.
class RetainRows : public mx::Primitive {
 public:
  RetainRows(std::shared_ptr<const Table> t, std::vector<int64_t> ids, size_t start)
      : Primitive(mx::default_stream(mx::Device::cpu)), table_(std::move(t)), ids_(std::move(ids)), start_(start) {}
  void eval_cpu(const std::vector<mx::array>& in, std::vector<mx::array>& out) override {
    out[0].set_data(mx::allocator::malloc(1));
    const uint64_t queued = tl::on() ? tl::now_ns() : 0;
    mx::cpu::get_command_encoder(stream()).dispatch(
        [t = table_, ids = std::move(ids_), start = start_, w = in[0], s = in[1], done = out[0], queued]() mutable {
          const CpuSpan span(queued != 0);
          t->retained->insert(ids, w.data<uint8_t>() + start * t->w_rowbytes, s.data<float>() + start * t->s_rowbytes);
          if (queued) {
            span.finish(tl::kEngramRetain, ids.size(), ids.size() * (t->w_rowbytes + sizeof(float) * t->s_rowbytes));
            tl::record_ns(tl::kEngramRetainQueue, queued, span.wall, ids.size(), 0, 0);
          }
          *done.data<uint8_t>() = 1;
        });
  }
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("RetainRows runs on the CPU stream only");
  }
  const char* name() const override { return "RetainRows"; }

 private:
  std::shared_ptr<const Table> table_;
  std::vector<int64_t> ids_;
  size_t start_;
};

// Row `i` of an op's outputs from a row's stored bytes, the mmap's or a staging's.
void put_row(const Table& t, const uint8_t* wr, const uint8_t* e, int64_t i, uint8_t* w, float* s) {
  std::memcpy(w + i * t.w_rowbytes, wr, t.w_rowbytes);
  for (int64_t k = 0; k < t.s_rowbytes; ++k) {
    // E8M0 byte e = 2^(e-127); e == 0 is the float32 denormal 2^-127; 255 is NaN.
    uint32_t bits = e[k] == 255 ? 0x7fc00000u : (e[k] == 0 ? 0x00400000u : ((uint32_t)e[k] << 23));
    std::memcpy(s + i * t.s_rowbytes + k, &bits, 4);
  }
}

void put_mapped_row(const Table& t, int64_t row, int64_t i, uint8_t* w, float* s) {
  put_row(t, t.base + t.w_off + row * t.w_rowbytes, t.base + t.s_off + row * t.s_rowbytes, i, w, s);
}

// The same from the staging of `job`, which is laid out; false for a row that is not there.
bool put_staged_row(const Table& t, const engram_stage::Job& job, int64_t row, int64_t i, uint8_t* w, float* s) {
  const size_t k = std::lower_bound(job.rows.begin(), job.rows.end(), row) - job.rows.begin();
  if (k == job.rows.size() || job.rows[k] != row || !job.staged(k)) return false;
  put_row(t, job.w.get() + k * t.w_rowbytes, job.s.get() + k * t.s_rowbytes, i, w, s);
  return true;
}

// A split read's op with a job, started at `start`: waits for the job's layout, copies chunks beside the reader,
// takes the finished ones, and advises and copies from the mmap only the other rows (engram_stage.h). `scratch`: 2 * n
// for their places and ids; nothing is allocated here.
void take_job(const Table& t, engram_stage::Job& job, std::chrono::steady_clock::time_point start, const int64_t* row,
              int64_t n, uint8_t* w, float* s, int64_t* scratch, bool trace) {
  auto& c = *job.counters;
  const auto relaxed = std::memory_order_relaxed;
  const CpuSpan wait(trace);
  const auto ended = job.wait(start + std::chrono::milliseconds(engram_stage::wait_ms().load()));
  const auto waited = std::chrono::steady_clock::now() - start;
  c.wait_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(waited).count(), relaxed);
  if (ended == engram_stage::Job::kDeadline) c.timeouts.fetch_add(1, relaxed);
  if (trace) wait.finish(tl::kEngramRowsWait, n, ended);

  const CpuSpan copy(trace);
  const bool laid_out = job.laid_out();
  if (laid_out) job.copy_chunks([](size_t) noexcept {});
  int64_t *const at = scratch, *const missing = scratch + n, m = 0;
  for (int64_t i = 0; i < n; ++i)
    if (!laid_out || !put_staged_row(t, job, row[i], i, w, s)) {
      at[m] = i;
      missing[m++] = row[i];
    }
  job.drop();  // only now, so that the reader could finish its last chunk; what it has not is read below
  const int64_t rowbytes = t.w_rowbytes + t.s_rowbytes;
  c.copied_rows.fetch_add(n - m, relaxed);
  if (trace) {
    const auto end = copy.finish(tl::kEngramRowsCopy, n - m, (n - m) * rowbytes);
    tl::record_ns(tl::kEngramRowsStaged, copy.wall, end, n, m, m == 0);
  }
  if (m == 0) return;
  c.incomplete.fetch_add(1, relaxed);
  c.advised_rows.fetch_add(m, relaxed);
  c.fallback_rows.fetch_add(m, relaxed);
  advise_rows(t, missing, m, trace, false);
  const CpuSpan fallback(trace);
  for (int64_t k = 0; k < m; ++k) put_mapped_row(t, missing[k], at[k], w, s);
  if (trace) fallback.finish(tl::kEngramRowsFallback, m, m * rowbytes);
}

class EngramRows : public mx::Primitive {
 public:
  EngramRows(mx::Stream s, std::shared_ptr<const Table> t, std::shared_ptr<engram_stage::Job> job, bool owned)
      : Primitive(s), t_(std::move(t)), job_(std::move(job)), owned_(owned) {}

  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    for (auto& o : outputs) o.set_data(mx::allocator::malloc(o.nbytes()));
    auto& enc = mx::cpu::get_command_encoder(stream());
    // eval_cpu runs on the evaluating thread when the op is enqueued; the task starts when the CPU stream reaches it.
    const uint64_t queued = tl::on() ? tl::now_ns() : 0;
    const bool carries = job_ != nullptr;
    // take_job's, allocated here so that the CPU stream's task has nothing to allocate
    std::shared_ptr<int64_t[]> scratch(owned_ && job_ ? new int64_t[2 * inputs[0].size()] : nullptr);
    enc.dispatch([t = t_, job = std::move(job_), scratch = std::move(scratch), ids = inputs[0], outs = outputs, queued,
                  carries, owned = owned_]() mutable {
      const auto start = std::chrono::steady_clock::now();
      const int64_t n = ids.size();
      const int64_t* row = ids.data<int64_t>();
      const bool trace = tl::on();
      const CpuSpan span(trace);
      if (trace && queued) tl::record_ns(tl::kEngramRowsQueue, queued, span.wall, n, 0, carries);
      for (int64_t i = 0; i < n; ++i) {
        if (row[i] < 0 || row[i] >= t->w_rows) {
          fprintf(stderr, "[leo_engram] Engram row %lld outside the table\n", (long long)row[i]);
          abort();
        }
      }
      uint8_t* w = outs[0].data<uint8_t>();
      float* s = outs[1].data<float>();
      const uint64_t bytes = n * (t->w_rowbytes + t->s_rowbytes);
      if (owned && job) {
        take_job(*t, *job, start, row, n, w, s, scratch.get(), trace);
        job.reset();  // the staging goes with the last reference (here, or the job's last read)
        if (trace) span.finish(tl::kEngramRows, n, bytes);
        return;
      }
      const bool done = job && job->done.load(std::memory_order_acquire);
      std::vector<uint8_t> hit;
      if (!owned && t->retained) {
        hit.resize(n);
        std::vector<int64_t> misses;
        t->retained->lookup(row, n, misses, w, s, hit.data());
        if (!done) advise_rows(*t, misses.data(), misses.size(), trace, false);
      } else if (!done) {
        advise_rows(*t, row, n, trace, false);
      }
      const CpuSpan copy(trace);
      const bool laid_out = job && job->laid_out();
      int64_t from_map = 0;
      for (int64_t i = 0; i < n; ++i) {
        if (!hit.empty() && hit[i]) continue;
        if (laid_out && put_staged_row(*t, *job, row[i], i, w, s)) continue;
        put_mapped_row(*t, row[i], i, w, s);
        ++from_map;
      }
      if (job) {
        job->counters->fallback_rows.fetch_add(from_map, std::memory_order_relaxed);
        if (trace) tl::record_ns(tl::kEngramRowsStaged, copy.wall, tl::now_ns(), n, from_map, done);
        job->drop();  // copied: its remaining reads are obsolete
        job.reset();
      }
      if (trace) {
        copy.finish(tl::kEngramRowsCopy, n, bytes);
        span.finish(tl::kEngramRows, n, bytes);
      }
    });
  }
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("EngramRows runs on the CPU stream only");
  }
  const char* name() const override { return "EngramRows"; }

 private:
  std::shared_ptr<const Table> t_;
  std::shared_ptr<engram_stage::Job> job_;
  bool owned_;
};

using i64s = std::span<const int64_t>;

std::vector<int64_t> to_vec(i64s a) { return {a.begin(), a.end()}; }

struct Hasher {
  std::shared_ptr<const HashConsts> c;
  Hasher(i64s token_map, i64s mult, i64s primes, i64s offsets, int64_t pad_id, int L, int D, int H,
         std::vector<std::shared_ptr<Table>> prefetch) {
    auto k = std::make_shared<HashConsts>();
    k->token_map = to_vec(token_map);
    k->mult = to_vec(mult);
    k->primes = to_vec(primes);
    k->offsets = to_vec(offsets);
    k->pad_id = pad_id;
    k->L = L; k->D = D; k->H = H;
    if (!prefetch.empty() && (int)prefetch.size() != L)
      throw std::invalid_argument("leo_engram.Hasher: prefetch needs one table per layer");
    for (auto& t : prefetch) k->prefetch.push_back(t);
    if ((int)k->mult.size() != L * (D + 1) || (int)k->primes.size() != L * D * H || (int)k->offsets.size() != L * D * H)
      throw std::invalid_argument("leo_engram.Hasher: constant shapes do not match L, D, H");
    c = k;
  }
  // (tokens [1,T] any int dtype, history [1,D] int64) -> [new history, ids_0 .. ids_{L-1}]
  std::vector<mx::array> call(const mx::array& token, const mx::array& hist) {
    std::vector<mx::Shape> shapes{{1, c->D}};
    std::vector<mx::Dtype> dtypes{mx::int64};
    const int t = static_cast<int>(token.size());
    for (int l = 0; l < c->L; ++l) { shapes.push_back({1, t, c->D * c->H}); dtypes.push_back(mx::int64); }
    return mx::array::make_arrays(
        shapes, dtypes, std::make_shared<EngramHash>(mx::default_stream(mx::Device::cpu), c), {token, hist});
  }
};

struct Rows {
  std::shared_ptr<Table> t;
  Rows(const std::string& path, int64_t w_off, int64_t w_rows, int64_t w_rowbytes, int64_t s_off, int64_t s_rows,
       int64_t s_rowbytes) {
    auto tb = std::make_shared<Table>();
    tb->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (tb->fd < 0) throw std::runtime_error("leo_engram.Rows: cannot open " + path);
    struct stat st;
    fstat(tb->fd, &st);
    tb->size = st.st_size;
    void* m = mmap(nullptr, tb->size, PROT_READ, MAP_SHARED, tb->fd, 0);
    if (m == MAP_FAILED) throw std::runtime_error("leo_engram.Rows: mmap failed for " + path);
    tb->base = (uint8_t*)m;
    tb->w_off = w_off; tb->w_rows = w_rows; tb->w_rowbytes = w_rowbytes;
    tb->s_off = s_off; tb->s_rows = s_rows; tb->s_rowbytes = s_rowbytes;
    tb->path = path;
    if (w_off + w_rows * w_rowbytes > (int64_t)tb->size || s_off + s_rows * s_rowbytes > (int64_t)tb->size)
      throw std::invalid_argument("leo_engram.Rows: tensor extends past the file");
    t = tb;
  }
  std::vector<mx::array> call(const mx::array& ids, std::shared_ptr<engram_stage::Job> job = nullptr,
                              bool owned = false) {
    int64_t n = ids.size();
    return mx::array::make_arrays(
        {{(int)n, (int)t->w_rowbytes}, {(int)n, (int)t->s_rowbytes}}, {mx::uint8, mx::float32},
        std::make_shared<EngramRows>(mx::default_stream(mx::Device::cpu), t, std::move(job), owned), {ids});
  }
};

}  // namespace
