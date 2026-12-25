// Log-bucket latency histogram (32 linear sub-buckets per power of two: bucket width <= 3.1 %
// of its value, values below 32 ns exact). One writer per histogram; readers may race (progress).
#ifndef MS_STATS_H
#define MS_STATS_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define HIST_SUB 5
#define HIST_N 2048

typedef struct hist {
  uint64_t b[HIST_N];
  uint64_t count, sum, min, max;
} hist;

static inline void hist_reset(hist *h) {
  memset(h, 0, sizeof *h);
  h->min = UINT64_MAX;
}

static inline int hist_idx(uint64_t v) {
  if (v < (1u << HIST_SUB)) return (int)v;
  int e = 63 - __builtin_clzll(v);
  int sub = (int)((v >> (e - HIST_SUB)) & ((1u << HIST_SUB) - 1));
  int i = (e - HIST_SUB + 1) * (1 << HIST_SUB) + sub;
  return i < HIST_N ? i : HIST_N - 1;
}

// Lower bound and width of bucket i.
static inline void hist_bounds(int i, uint64_t *lo, uint64_t *w) {
  if (i < (1 << HIST_SUB)) {
    *lo = (uint64_t)i;
    *w = 1;
    return;
  }
  int e = i / (1 << HIST_SUB) + HIST_SUB - 1;
  int sub = i % (1 << HIST_SUB);
  *lo = ((uint64_t)((1 << HIST_SUB) + sub)) << (e - HIST_SUB);
  *w = 1ull << (e - HIST_SUB);
}

static inline void hist_add(hist *h, uint64_t v) {
  h->b[hist_idx(v)]++;
  h->count++;
  h->sum += v;
  if (v < h->min) h->min = v;
  if (v > h->max) h->max = v;
}

// Value at quantile q (bucket midpoint, clamped to [min, max]).
static inline double hist_q(const hist *h, double q) {
  if (!h->count) return 0;
  uint64_t want = (uint64_t)(q * (double)h->count + 0.999999);
  if (want < 1) want = 1;
  uint64_t cum = 0;
  for (int i = 0; i < HIST_N; i++) {
    cum += h->b[i];
    if (cum >= want) {
      uint64_t lo, w;
      hist_bounds(i, &lo, &w);
      double v = (double)lo + (double)(w - 1) / 2.0;
      if (v < (double)h->min) v = (double)h->min;
      if (v > (double)h->max) v = (double)h->max;
      return v;
    }
  }
  return (double)h->max;
}

// JSON object: count, mean, min, p50.. max (in microseconds) and the nonzero buckets [lo_ns, n].
static inline void hist_json(FILE *f, const hist *h, int with_buckets) {
  double us = 1e-3;
  fprintf(f, "{\"count\": %llu", (unsigned long long)h->count);
  if (h->count) {
    fprintf(f,
            ", \"mean_us\": %.3f, \"min_us\": %.3f, \"p50_us\": %.3f, \"p90_us\": %.3f, "
            "\"p99_us\": %.3f, \"p999_us\": %.3f, \"p9999_us\": %.3f, \"max_us\": %.3f",
            (double)h->sum / (double)h->count * us, (double)h->min * us, hist_q(h, 0.5) * us,
            hist_q(h, 0.9) * us, hist_q(h, 0.99) * us, hist_q(h, 0.999) * us,
            hist_q(h, 0.9999) * us, (double)h->max * us);
  }
  if (with_buckets) {
    fprintf(f, ", \"buckets_ns\": [");
    int first = 1;
    for (int i = 0; i < HIST_N; i++)
      if (h->b[i]) {
        uint64_t lo, w;
        hist_bounds(i, &lo, &w);
        fprintf(f, "%s[%llu, %llu]", first ? "" : ", ", (unsigned long long)lo,
                (unsigned long long)h->b[i]);
        first = 0;
      }
    fprintf(f, "]");
  }
  fprintf(f, "}");
}

#endif
