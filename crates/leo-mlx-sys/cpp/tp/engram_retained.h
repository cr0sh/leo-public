// Peer rows already delivered by prefill. One index entry names one ring slot;
// a hash collision or a recycled slot can only turn a hit into a miss. Index
// and ring are allocated once. No pointer escapes the lock, including on eviction.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace engram_retained {
class Cache {
 public:
  Cache(size_t cap, size_t rows, size_t weights, size_t scales)
      : w_(weights), s_(scales * sizeof(float)), stride_(sizeof(int64_t) + w_ + s_),
        slots_(std::min({rows, size_t(UINT32_MAX), (cap - std::min(cap, sizeof(Cache))) /
                           (stride_ + kBuckets * sizeof(uint32_t))})),
        index_(new uint32_t[slots_ * kBuckets]{}), ring_(new uint8_t[slots_ * stride_]) {}

  size_t bytes() const { return sizeof(Cache) + slots_ * (stride_ + kBuckets * sizeof(uint32_t)); }
  size_t hits() const { std::lock_guard guard(mu_); return hits_; }

  void insert(const std::vector<int64_t>& ids, const uint8_t* w, const float* s) {
    if (!slots_) return;
    std::lock_guard guard(mu_);
    for (size_t i = 0; i < ids.size(); ++i) {
      auto* dst = ring_.get() + next_ * stride_;
      std::memcpy(dst, &ids[i], sizeof(int64_t));
      std::memcpy(dst + sizeof(int64_t), w + i * w_, w_);
      std::memcpy(dst + sizeof(int64_t) + w_, reinterpret_cast<const uint8_t*>(s) + i * s_, s_);
      index_[bucket(ids[i])] = static_cast<uint32_t>(next_ + 1);
      if (++next_ == slots_) next_ = 0;
    }
  }

  // For hash prefetch, only collect misses. For the row op copy hits under
  // the same lock as the lookup. Advice and mmap faults are always outside it.
  void lookup(const int64_t* ids, size_t n, std::vector<int64_t>& misses,
              uint8_t* w = nullptr, float* s = nullptr, uint8_t* hit = nullptr) {
    misses.reserve(n);
    std::lock_guard guard(mu_);
    for (size_t i = 0; i < n; ++i) {
      const auto slot = slots_ ? index_[bucket(ids[i])] : 0;
      if (slot) {
        const auto* src = ring_.get() + (slot - 1) * stride_;
        int64_t key;
        std::memcpy(&key, src, sizeof(key));
        if (key == ids[i]) {
          if (hit) {
            std::memcpy(w + i * w_, src + sizeof(key), w_);
            std::memcpy(reinterpret_cast<uint8_t*>(s) + i * s_, src + sizeof(key) + w_, s_);
            hit[i] = 1;
            ++hits_;
          }
          continue;
        }
      }
      misses.push_back(ids[i]);
    }
  }

 private:
  static constexpr size_t kBuckets = 4;
  size_t bucket(int64_t id) const {
    const uint64_t h = static_cast<uint64_t>(id) * 0x9e3779b97f4a7c15ULL;
    return (h ^ (h >> 32)) % (slots_ * kBuckets);
  }
  const size_t w_, s_, stride_, slots_;
  std::unique_ptr<uint32_t[]> index_;
  std::unique_ptr<uint8_t[]> ring_;
  mutable std::mutex mu_;
  size_t next_ = 0, hits_ = 0;
};
}  // namespace engram_retained
