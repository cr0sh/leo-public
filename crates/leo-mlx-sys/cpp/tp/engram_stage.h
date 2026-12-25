// The prefill Engram row read-ahead: retained staging with advice fallback (included by engram.cpp).
//
// The prefill stages each chunk's Engram rows ahead of the layer that needs them (docs/ops.md, "Engram rows staged
// ahead of the layer"). `Stager::stage` queues a job. The stager's one reader thread takes the jobs in staging order.
// It lays a job out: sorts and deduplicates its row ids and allocates its staging, the rows' 256 B weight bytes and 8
// raw scale bytes. Then it copies the rows from the table's own mapping into the staging, in ascending order, chunk by
// chunk (kChunkRows). The row op (`EngramRows` in engram.cpp) of the same table takes the job when it is built, and on
// MLX's CPU stream copies the rows of the finished chunks from the staging and the others from the mmap. Either way the
// bytes are the table file's.
//
// Who copies a chunk: the reader and a split read's op run the same loop (`Job::copy_chunks`) on two counters, the next
// chunk to advise and the next to copy. A chunk belongs to whoever claimed it. Its flag, set with release once both
// parts of all its rows are in the staging, is all that says so: a claim says nothing, nor does `done`.
// - Advice runs at most kAheadChunks chunks ahead of the next copy, so that the disk always has work and the first
//   chunks are soon there; no page is advised twice. A job with many pages missing is advised by F_RDADVISE, which
//   starts the read and returns; madvise waits in the kernel for a missing page. Of a resident page madvise is the
//   cheaper call: it also maps the page, which the copy would otherwise fault for (`Job::by_file`). Advice that fails
//   is no error: the copy faults the pages in.
// - A split read's op waits, asleep, until its job is laid out, done or dropped, at most `wait_ms` from its start.
//   Without a layout it reads every row itself. With one it claims and copies chunks beside the reader until none is
//   left, uses the finished chunks, drops the job, and advises and copies from the mmap the rest: usually nothing, or
//   the one chunk the reader still has in hand. It never waits for that one, so a stalled reader costs it one chunk.
// - Any other op never waits and claims nothing: while the job is unfinished it first advises every row's pages as it
//   does without a job, then uses the chunks finished by then. A finished job skips the advice, even when it failed and
//   rows are copied from the mmap without it.
// `done` says that the reader will write no more; only the reader ends a job. An op may still be copying chunks then.
//
// Bounds: at most `cap` (1..1024) staged jobs wait for their op (the prefill passes READS_AHEAD; a further one drops
// the oldest), and at most 2 * `cap` jobs are alive at all, untaken, taken by an op or still being read: a stage
// beyond that is declined (its op reads as without a job; the place is reserved atomically). Memory per job, as
// allocated, until its last reference: the staging (264 B per distinct row u), a flag byte per chunk and the row index,
// which keeps the capacity of the n input ids (8 B each). For the largest chunk of a prefill, 4,224 rows (n ≤ 101,376
// ids, u ≤ n), that is at most 27.6 MB. A split read's op has 16 B more per row it reads, for what it finds missing.
// A job's remaining reads stop once its op has copied, once it is dropped (replaced, over the cap, discarded), at
// `clear` (every job, taken or not: the run's end; only the next run's carried jobs, staged in its tail, read on into
// that run) and when the stager is destroyed; whoever copies checks before each row and each page range. Dropping frees
// nothing: the buffers go with the job's last reference. The destructor drops the queued work and joins the thread. A
// job holds its table, so an op that outlives the stager still copies from it.
//
// Requests still in line (docs/ops.md, "Engram pages read for the next requests in line"): `set_line` names them and
// `ahead` hands over rows one of them will read, as a hint: the reader only brings their pages into the file cache,
// nothing is staged. It takes hints, oldest first, while no job is queued, one batch of at most kAheadPages pages at a
// time: it advises the batch, then reads a byte of each page, so no more are ever in flight. A job, a dropped hint and
// the destructor therefore wait for one batch at most. `clear`, `discard`, `cap` and the live bound are the jobs' only.
// A hint ends once its pages are read, or when its request leaves the line; its row index (8 B per row) is freed when the
// reader gets to it, after the queued jobs and the hints before it.
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>

#include "timeline.h"

namespace engram_stage {

// Test hook (leo_tp::engram::stage_test_fault, tests only): 0 none, 1 the reader fails at the middle one of a job's
// rows, 2 it sleeps 20 ms between the halves (weights, scales) of each row's copy, 3 it holds a job before its layout
// until the mode changes (at most 10 s), and a hint's batch between its advice and its reads until then or until the
// hint is dropped, 4 it fails before a job is laid out, 5 page advice fails, 6 it holds the middle one of a job's rows
// half copied until the mode changes (at most 10 s). All but 5 act on the reader, never on an op's own copies.
// Process-wide.
inline std::atomic<int>& test_fault() {
  static std::atomic<int> f{0};
  return f;
}

// While the test hook is `mode`, at most 10 s.
inline void test_hold(int mode) {
  for (int ms = 0; test_fault().load() == mode && ms < 10000; ++ms)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

// The longest a split read's op waits for its job's layout, in ms from the op's start on the CPU stream: all that a
// stalled reader adds to what the op costs without a job. The job is laid out in a few ms once the reader gets to it,
// behind the jobs before it. Process-wide; only tests change it (leo_tp::engram::stage_test_wait).
inline std::atomic<int>& wait_ms() {
  static std::atomic<int> ms{350};
  return ms;
}

// The rows that are advised, claimed, copied and published together.
inline constexpr size_t kChunkRows = 128;
// The most chunks advised ahead of the next one to copy.
inline constexpr size_t kAheadChunks = 8;

// The whole pages under [address, address + len).
struct Extent {
  uintptr_t base, len;
};

inline Extent page_extent(uintptr_t address, uintptr_t len, uintptr_t page) {
  const auto base = address & ~(page - 1);
  return {base, ((address - base) + len + page - 1) & ~(page - 1)};
}

struct Counters {
  std::atomic<uint64_t> jobs{0}, declined{0}, dropped{0}, failed{0}, extents{0}, staged_rows{0}, copied_rows{0},
      fallback_rows{0}, advised_rows{0}, wait_ns{0}, timeouts{0}, incomplete{0}, ahead_pages{0};
  std::atomic<int64_t> live{0};  // jobs not yet freed
};

// One table: its identity (the mapped table; held, so it outlives every read), its mapping, the open file it was
// mapped from (the table's own) and its rows there.
struct Source {
  std::shared_ptr<const void> table;
  const uint8_t* base;
  int fd;
  int64_t rows, w_off, w_rowbytes, s_off, s_rowbytes;
};

struct Job {
  // The stager reserved this job's place among the live ones (Counters::live) before making it.
  Job(Source source, std::shared_ptr<Counters> c) : source(std::move(source)), counters(std::move(c)) {}
  ~Job() { counters->live.fetch_sub(1); }
  Job(const Job&) = delete;
  Job& operator=(const Job&) = delete;

  const Source source;
  int table = 0;
  int64_t key = 0;
  bool carry = false;  // staged for the next run (Stager::stage); guarded by the stager's mutex
  uint64_t submit_ns = 0;
  // The layout, the reader's alone until `publish`: the input ids, then the distinct rows, ascending; their staging,
  // [rows, w_rowbytes] and [rows, s_rowbytes] (raw E8M0); per chunk whether it is there; how pages are advised.
  std::vector<int64_t> rows;
  std::unique_ptr<uint8_t[]> w, s;
  std::unique_ptr<std::atomic<bool>[]> copied;
  bool by_file = false;  // by F_RDADVISE, else madvise
  // done: the reader will write no more. dropped: the remaining reads are skipped (replaced, over the cap, cleared, the
  // stager gone, or its op has copied).
  std::atomic<bool> done{false}, dropped{false};
  std::shared_ptr<Counters> counters;  // the stager's (shared: an op may outlive the stager)

  size_t chunks() const { return (rows.size() + kChunkRows - 1) / kChunkRows; }
  // Whether the layout is there; without it `rows` and the staging are the reader's.
  bool laid_out() const { return laid_out_.load(std::memory_order_acquire); }
  // Whether row `i` of `rows` is in the staging, both parts.
  bool staged(size_t i) const { return copied[i / kChunkRows].load(std::memory_order_acquire); }

  // How a wait ended (the timeline's engram_rows_wait): whichever came first of the layout, or the job's end without
  // one, and `drop`; or neither.
  enum Ended : uint8_t { kReady = 0, kDropped = 1, kDeadline = 2 };
  void publish() { end(laid_out_, kReady); }
  void finish() { end(done, kReady); }
  void drop() { end(dropped, kDropped); }
  // Sleeps until the job is laid out, done or dropped, at most until `deadline`.
  Ended wait(std::chrono::steady_clock::time_point deadline) {
    std::unique_lock<std::mutex> l(m_);
    cv_.wait_until(l, deadline, [&] { return ended_ != kDeadline; });
    return ended_;
  }

  // Copies chunks into the staging until every one is claimed or the job is dropped, and advises ahead of the copies.
  // The reader and an op run it side by side, once the job is laid out. Allocates nothing, throws only what
  // `between(i)` does, called between the halves of row i's copy. The rows of the chunks it finished.
  template <class Between>
  size_t copy_chunks(Between between) noexcept(noexcept(between(size_t{}))) {
    constexpr auto relaxed = std::memory_order_relaxed;
    const size_t n = chunks();
    size_t rows_copied = 0;
    while (!dropped.load(relaxed)) {
      size_t next = advised_.load(relaxed);
      if (next < n && next < claimed_.load(relaxed) + kAheadChunks) {
        if (advised_.compare_exchange_weak(next, next + 1, relaxed)) advise(next);
        continue;
      }
      const size_t c = claimed_.fetch_add(1, relaxed);
      if (c >= n) break;
      const size_t first = c * kChunkRows, end = std::min(rows.size(), first + kChunkRows);
      const uint8_t *from_w = source.base + source.w_off, *from_s = source.base + source.s_off;
      for (size_t i = first; i < end; ++i) {
        if (dropped.load(relaxed)) return rows_copied;
        std::memcpy(w.get() + i * source.w_rowbytes, from_w + rows[i] * source.w_rowbytes, source.w_rowbytes);
        between(i);
        std::memcpy(s.get() + i * source.s_rowbytes, from_s + rows[i] * source.s_rowbytes, source.s_rowbytes);
      }
      copied[c].store(true, std::memory_order_release);
      counters->staged_rows.fetch_add(end - first, relaxed);
      rows_copied += end - first;
    }
    return rows_copied;
  }

 private:
  void end(std::atomic<bool>& flag, Ended how) {
    {
      std::lock_guard<std::mutex> l(m_);  // so that a waiter cannot miss it between its check and its sleep
      flag.store(true);
      if (ended_ == kDeadline) ended_ = how;
    }
    cv_.notify_all();
  }

  void advise(size_t chunk) {
    const size_t weights = advise(chunk, source.w_off, source.w_rowbytes);
    const size_t scales = advise(chunk, source.s_off, source.s_rowbytes);
    counters->extents.fetch_add(weights + scales, std::memory_order_relaxed);
  }

  // Advises the pages of a chunk's rows of one tensor that no chunk before it has, touching ones as one extent; the
  // extents advised.
  size_t advise(size_t chunk, int64_t off, int64_t rowbytes) {
    const uintptr_t page = sysconf(_SC_PAGESIZE);
    const auto extent = [&](size_t i) {
      return page_extent((uintptr_t)(source.base + off + rows[i] * rowbytes), rowbytes, page);
    };
    const size_t first = chunk * kChunkRows, last = std::min(rows.size(), first + kChunkRows);
    uintptr_t from = 0, to = 0;
    if (first > 0) {
      const Extent before = extent(first - 1);
      from = to = before.base + before.len;
    }
    size_t extents = 0;
    const auto flush = [&] {
      if (to == from) return;
      advise(from, to - from);
      ++extents;
    };
    for (size_t i = first; i < last; ++i) {
      if (dropped.load(std::memory_order_relaxed)) return extents;
      const Extent e = extent(i);
      if (e.base > to) {
        flush();
        from = e.base;
      }
      to = std::max(to, e.base + e.len);  // rows ascend, so an extent ends no earlier than the one before
    }
    flush();
    return extents;
  }

  void advise(uintptr_t at, uintptr_t len) const {
    if (test_fault().load(std::memory_order_relaxed) == 5) return;
    if (by_file) {
      radvisory range{(off_t)(at - (uintptr_t)source.base), (int)len};
      fcntl(source.fd, F_RDADVISE, &range);
    } else {
      madvise((void*)at, len, MADV_WILLNEED);
    }
  }

  std::atomic<bool> laid_out_{false};
  std::atomic<size_t> advised_{0}, claimed_{0};  // the next chunk to advise, to copy
  std::mutex m_;  // taken after the stager's mutex or alone, never held while reading or taking another
  std::condition_variable cv_;
  Ended ended_ = kDeadline;  // until the job is laid out or ends
};

// Rows of one table that a request in line will read, ascending. All but `dropped` (set by `set_line` and the
// destructor) is the reader's.
struct Hint {
  uint64_t id;
  int table;
  std::vector<int64_t> rows;
  std::atomic<bool> dropped{false};
  bool scales = false;               // the tensor being read: the weights, then the scales
  size_t at = 0;                     // the first row of it with pages left
  uintptr_t next = 0;                // no page below this address is left
  uint64_t start_ns = 0, pages = 0;  // the timeline's row
};

class Stager {
 public:
  // The largest `cap`: the live bound (2 * cap) and the job list's pruning point (8 * cap) stay small and exact.
  static constexpr size_t kMaxCap = 1024;
  // The most pages of a hint in flight.
  static constexpr size_t kAheadPages = 256;

  // Throws std::invalid_argument for a `cap` outside [1, kMaxCap], std::system_error when the thread cannot start.
  Stager(std::vector<Source> sources, size_t cap) : src_(std::move(sources)), cap_(cap) {
    if (cap_ < 1 || cap_ > kMaxCap) throw std::invalid_argument("engram stager: cap outside [1, 1024]");
    reader_ = std::thread([this] { read_loop(); });
  }
  ~Stager() {
    {
      std::lock_guard<std::mutex> l(m_);
      stop_ = true;
      // Every job that may still have a waiting op: `all_` also has the one the reader holds now.
      for (auto& w : all_)
        if (auto j = w.lock()) j->drop();
      for (auto& h : hints_) h->dropped = true;
    }
    queued_cv_.notify_all();
    reader_.join();
  }
  Stager(const Stager&) = delete;
  Stager& operator=(const Stager&) = delete;

  // The stager's index of the mapped table `table`, -1 when it has none.
  int index_of(const void* table) const {
    for (size_t i = 0; i < src_.size(); ++i)
      if (src_[i].table.get() == table) return (int)i;
    return -1;
  }

  // Queues table `table`'s rows of `ids` for the op keyed `key` (the chunk's start); returns at once, true when the
  // job was queued. Declined when 2 * cap jobs are alive (the place is reserved atomically, so concurrent stages
  // cannot exceed it). A `carry` job (the next run's first reads, staged in this run's tail) survives this run's
  // `clear(true)` once, as an ordinary untaken job of the next run; any later clear drops it.
  bool stage(int table, int64_t key, const int64_t* ids, size_t n, bool carry = false) {
    if (table < 0 || table >= (int)src_.size() || n == 0) return false;
    int64_t live = counters_->live.load();
    do {
      if (live >= (int64_t)(2 * cap_)) {
        counters_->declined.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
    } while (!counters_->live.compare_exchange_weak(live, live + 1));
    std::shared_ptr<Job> j;
    try {
      j = std::make_shared<Job>(src_[table], counters_);
    } catch (...) {
      counters_->live.fetch_sub(1);  // no job owns the place yet
      throw;
    }
    j->table = table;
    j->key = key;
    j->rows.assign(ids, ids + n);
    if (tpc::timeline::on()) j->submit_ns = tpc::timeline::now_ns();
    {
      std::lock_guard<std::mutex> l(m_);
      j->carry = carry;
      for (auto it = untaken_.begin(); it != untaken_.end(); ++it)
        if ((*it)->table == table && (*it)->key == key) {
          drop(*it);
          untaken_.erase(it);
          break;
        }
      if (untaken_.size() >= cap_) {
        drop(untaken_.front());
        untaken_.pop_front();
      }
      if (all_.size() >= 8 * cap_)
        all_.erase(std::remove_if(all_.begin(), all_.end(), [](const auto& w) { return w.expired(); }), all_.end());
      all_.push_back(j);
      untaken_.push_back(j);
      queued_.push_back(j);
      ++busy_;
      counters_->jobs.fetch_add(1, std::memory_order_relaxed);
    }
    queued_cv_.notify_one();
    return true;
  }

  // The job staged for (table, key), removed from the untaken jobs; null when there is none.
  std::shared_ptr<Job> take(int table, int64_t key) {
    std::lock_guard<std::mutex> l(m_);
    for (auto it = untaken_.begin(); it != untaken_.end(); ++it)
      if ((*it)->table == table && (*it)->key == key) {
        auto j = std::move(*it);
        untaken_.erase(it);
        return j;
      }
    return nullptr;
  }

  // Ends the run's staging: drops every job no op has taken, and stops the remaining reads of every job, taken ones
  // included (an op that still runs uses the finished chunks and takes the rest from the mmap). With `keep_carried`,
  // the untaken `carry` jobs are kept (reading on) as ordinary jobs: the next clear drops them.
  void clear(bool keep_carried = false) {
    std::lock_guard<std::mutex> l(m_);
    std::deque<std::shared_ptr<Job>> kept;
    for (auto& j : untaken_) {
      if (keep_carried && j->carry) {
        j->carry = false;
        kept.push_back(j);
      } else {
        drop(j);
      }
    }
    untaken_ = std::move(kept);
    for (auto& w : all_)
      if (auto j = w.lock(); j && std::find(untaken_.begin(), untaken_.end(), j) == untaken_.end()) j->drop();
    all_.assign(untaken_.begin(), untaken_.end());
  }

  // Drops the untaken job staged for (table, key), if any (a carried job the run does not need); true when one was.
  bool discard(int table, int64_t key) {
    const auto j = take(table, key);
    if (j) drop(j);
    return j != nullptr;
  }

  // The requests in line from now on: every hint of another one is dropped.
  void set_line(const uint64_t* ids, size_t n) {
    std::lock_guard<std::mutex> l(m_);
    line_.assign(ids, ids + n);
    for (auto& h : hints_)
      if (!in_line(h->id)) h->dropped = true;
  }

  // Queues a hint: request `id` will read table `table`'s `rows` (ascending, inside the table). Ignored when the
  // request is not in line (the rows are hashed on a thread that may finish after it left), or the rows are not such.
  void ahead(uint64_t id, int table, const int64_t* rows, size_t n) {
    if (table < 0 || table >= (int)src_.size() || n == 0) return;
    if (rows[0] < 0 || rows[n - 1] >= src_[table].rows || !std::is_sorted(rows, rows + n)) return;
    auto h = std::make_shared<Hint>();
    h->id = id;
    h->table = table;
    h->rows.assign(rows, rows + n);
    {
      std::lock_guard<std::mutex> l(m_);
      if (!in_line(id)) return;
      hints_.push_back(std::move(h));
    }
    queued_cv_.notify_one();
  }

  size_t untaken() const {
    std::lock_guard<std::mutex> l(m_);
    return untaken_.size();
  }

  // Waits until no job or hint is queued or being read, at most `ms`; true when idle (tests and diagnostics).
  bool wait_idle(int ms) {
    std::unique_lock<std::mutex> l(m_);
    return idle_cv_.wait_for(l, std::chrono::milliseconds(ms), [&] { return busy_ == 0 && hints_.empty(); });
  }

  const Counters& counters() const { return *counters_; }

 private:
  void drop(const std::shared_ptr<Job>& j) {
    j->drop();
    counters_->dropped.fetch_add(1, std::memory_order_relaxed);
  }

  bool in_line(uint64_t id) const { return std::find(line_.begin(), line_.end(), id) != line_.end(); }

  void read_loop() {
    for (;;) {
      std::shared_ptr<Job> j;
      std::shared_ptr<Hint> h;
      {
        std::unique_lock<std::mutex> l(m_);
        queued_cv_.wait(l, [&] { return stop_ || !queued_.empty() || !hints_.empty(); });
        if (stop_) return;
        if (queued_.empty()) {
          h = hints_.front();
        } else {
          j = std::move(queued_.front());
          queued_.pop_front();
        }
      }
      if (h) {
        if (read_batch(*h)) continue;
        {
          std::lock_guard<std::mutex> l(m_);
          hints_.pop_front();  // `h`: only this thread takes hints out
        }
        idle_cv_.notify_all();
        continue;
      }
      try {
        read(*j);
      } catch (...) {  // out of memory: the job ends without the rows it has not read
        counters_->failed.fetch_add(1, std::memory_order_relaxed);
      }
      j->finish();
      j.reset();  // idle once the reference is released
      {
        std::lock_guard<std::mutex> l(m_);
        --busy_;
      }
      idle_cv_.notify_all();
    }
  }

  // Lays the job out and copies its rows into the staging, stopping early when it is dropped.
  static void read(Job& j) {
    test_hold(3);
    if (j.dropped) return;
    const Source& s = j.source;
    auto& rows = j.rows;
    std::erase_if(rows, [&](int64_t id) { return id < 0 || id >= s.rows; });
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    if (rows.empty()) return;
    j.w.reset(new uint8_t[rows.size() * s.w_rowbytes]);
    j.s.reset(new uint8_t[rows.size() * s.s_rowbytes]);
    j.copied.reset(new std::atomic<bool>[j.chunks()]());
    if (test_fault().load() == 4) throw std::bad_alloc();
    j.by_file = misses_pages(j);
    j.publish();
    const size_t copied = j.copy_chunks([&](size_t i) {
      const int fault = test_fault().load(std::memory_order_relaxed);
      if (fault == 2) std::this_thread::sleep_for(std::chrono::milliseconds(20));
      if (i != rows.size() / 2) return;
      if (fault == 1) throw std::bad_alloc();
      if (fault == 6) test_hold(6);
    });
    if (j.submit_ns)
      tpc::timeline::record_ns(tpc::timeline::kEngramRead, j.submit_ns, tpc::timeline::now_ns(), j.key,
                               copied * (s.w_rowbytes + s.s_rowbytes), j.table);
  }

  // Whether an eighth or more of the job's pages are not resident, by the weight and scale pages of 128 of its rows:
  // from about there F_RDADVISE is the faster advice.
  static bool misses_pages(const Job& j) {
    constexpr size_t kSamples = 128, kMissing = 2 * kSamples / 8;
    const Source& s = j.source;
    const uintptr_t page = sysconf(_SC_PAGESIZE);
    size_t missing = 0;
    for (size_t i = 0; i < kSamples; ++i) {
      const int64_t row = j.rows[i * j.rows.size() / kSamples];
      for (const uint8_t* at : {s.base + s.w_off + row * s.w_rowbytes, s.base + s.s_off + row * s.s_rowbytes}) {
        char status = MINCORE_INCORE;
        mincore((void*)((uintptr_t)at & ~(page - 1)), page, &status);
        missing += (status & MINCORE_INCORE) == 0;
      }
    }
    return missing >= kMissing;
  }

  // Reads the hint's next pages of one tensor into the file cache, at most kAheadPages: advises them, touching ones
  // together, then reads a byte of each. False once the hint has ended: every page read, or dropped.
  bool read_batch(Hint& h) {
    const bool on = tpc::timeline::on();
    if (on && h.start_ns == 0) h.start_ns = tpc::timeline::now_ns();
    const Source& s = src_[h.table];
    const uint8_t* tensor = s.base + (h.scales ? s.s_off : s.w_off);
    const int64_t rowbytes = h.scales ? s.s_rowbytes : s.w_rowbytes;
    const uintptr_t page = sysconf(_SC_PAGESIZE);
    uintptr_t pages[kAheadPages];
    size_t n = 0;
    while (h.at < h.rows.size() && n < kAheadPages) {
      const Extent e = page_extent((uintptr_t)(tensor + h.rows[h.at] * rowbytes), rowbytes, page);
      h.next = std::max(h.next, e.base);
      for (; h.next < e.base + e.len && n < kAheadPages; h.next += page) pages[n++] = h.next;
      if (h.next >= e.base + e.len) ++h.at;
    }
    for (size_t i = 0, k; i < n && !h.dropped; i = k) {
      for (k = i + 1; k < n && pages[k] == pages[k - 1] + page;) ++k;
      if (test_fault().load(std::memory_order_relaxed) != 5)
        madvise((void*)pages[i], (k - i) * page, MADV_WILLNEED);
      h.pages += k - i;
      counters_->ahead_pages.fetch_add(k - i, std::memory_order_relaxed);
    }
    for (int ms = 0; test_fault().load() == 3 && !h.dropped && ms < 10000; ++ms)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    for (size_t i = 0; i < n && !h.dropped; ++i) (void)*(const volatile uint8_t*)pages[i];
    if (h.at == h.rows.size() && !h.scales) {
      h.scales = true;
      h.at = h.next = 0;
    }
    if (!h.dropped && h.at < h.rows.size()) return true;
    if (on)
      tpc::timeline::record_ns(tpc::timeline::kEngramAhead, h.start_ns, tpc::timeline::now_ns(), h.id, h.pages,
                               h.table);
    return false;
  }

  std::vector<Source> src_;
  size_t cap_;
  std::shared_ptr<Counters> counters_ = std::make_shared<Counters>();
  mutable std::mutex m_;
  std::condition_variable queued_cv_, idle_cv_;
  std::deque<std::shared_ptr<Job>> untaken_;  // staged, not yet taken by an op (at most cap_)
  std::deque<std::shared_ptr<Job>> queued_;   // staged, not yet read, in staging order
  std::vector<std::weak_ptr<Job>> all_;       // every job staged since the last clear (to drop them)
  std::vector<uint64_t> line_;                // the requests in line
  std::deque<std::shared_ptr<Hint>> hints_;   // theirs, in order, and dropped ones the reader has not taken out yet
  int busy_ = 0;                              // jobs staged and not finished
  bool stop_ = false;
  std::thread reader_;  // starts in the constructor, once the members above exist
};

}  // namespace engram_stage
