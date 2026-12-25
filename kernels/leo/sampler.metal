// Leo's own kernel, outside the census (docs/kernels.md, "Leo's own kernels"): the fused sampler of
// crates/leo-model/src/kernels/sampler.rs.
//
// A row of V entries is split into G = ceil(V / CHUNK) chunks, one threadgroup of CTG threads each. Simdgroup s of
// chunk c owns the contiguous segment [c·CHUNK + s·SEG, +SEG), walked in tiles of 128 entries (4 consecutive entries
// per lane). Each kernel writes per-chunk partials; every simdgroup of the next kernels combines them in chunk order, so
// all threadgroups see the same values. Every sum is deterministic: sequential per lane, simd_sum /
// simd_prefix_exclusive_sum, then partials combined in index order (`fold`). No float atomics.
//
// A simdgroup loads a list of partials together, one entry per lane and round (`Column`), and combines them in its
// registers, so no thread waits for one load after another. The helpers that do so (they take `lane`) need all 32 lanes:
// call them outside of any branch on a thread.
//
// Kernels per sampled row (sampler.rs): max → sum (Σe, level 0) → level 1 → level 2 → compact → cut → write →
// draw; top_p = 1 runs max → sum → write → draw. A verify's accept rule runs asum → adraw (all its streams at once), the
// tests' reference draw over written weights (`draw_rows`) wsum → wdraw.

constant constexpr int TILE = 128;
constant constexpr int CTG = 256; // threads of a chunk threadgroup
constant constexpr int CSG = CTG / 32; // segments of a chunk
constant constexpr int SEG = 512; // entries of a segment (4 tiles)
constant constexpr int CHUNK = CSG * SEG;
constant constexpr int FTG = 1024; // threads of the cut kernel (one threadgroup per row)
constant constexpr int FSG = FTG / 32;
constant constexpr int NS = 16; // thresholds per selection level
constant constexpr int CAP = 2048; // entries the cut kernel sorts
constant constexpr int MAX_LEVELS = 16;
// Level 0's thresholds 2^-k (then 0).
constant int LEVEL0_EXP[NS - 1] = {1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 21, 24, 28};

template <int V>
struct Geo {
  enum : int { G = (V + CHUNK - 1) / CHUNK, NSEGS = G * CSG };
};

// 4 consecutive entries from index i (a multiple of 4); entries at or past V read as `pad`.
template <int V, typename P>
inline float4 load4(P r, int i, float pad) {
  if (V % 4 == 0) {
    if (i >= V) {
      return float4(pad);
    }
    return float4(r[i], r[i + 1], r[i + 2], r[i + 3]);
  }
  float4 v;
  for (int c = 0; c < 4; c++) {
    v[c] = i + c < V ? r[i + c] : pad;
  }
  return v;
}

inline bool nonfinite(float v) {
  return (as_type<uint>(v) & 0x7f800000u) == 0x7f800000u;
}

// The first entry of the lane's 4 in tile t of segment `seg` (global segment index).
inline int entry(int seg, int t, uint lane) {
  return seg * SEG + t * TILE + int(lane) * 4;
}

// Inclusive prefix of a tile in a fixed order: within the lane's 4 entries, then the lanes' exclusive prefix. `tt`
// is the tile's total, exactly the last entry's prefix.
struct TileScan {
  float4 loc;
  float tt;
};

inline TileScan tile_scan(float4 w) {
  float a = w.x;
  float b = a + w.y;
  float c = b + w.z;
  float d = c + w.w;
  float ex = simd_prefix_exclusive_sum(d);
  float4 loc = float4(ex + a, ex + b, ex + c, ex + d);
  return {loc, simd_broadcast(loc.w, 31)};
}

// Threadgroup reductions in a fixed order (every thread returns the same value); `sh` holds NSG entries.
template <int NSG>
inline float tg_sum(float v, threadgroup float* sh, uint lane, uint sg) {
  float s = simd_sum(v);
  if (lane == 0) {
    sh[sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (int i = 0; i < NSG; i++) {
    t += sh[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

template <int NSG>
inline float tg_max(float v, threadgroup float* sh, uint lane, uint sg) {
  float s = simd_max(v);
  if (lane == 0) {
    sh[sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = sh[0];
  for (int i = 1; i < NSG; i++) {
    t = max(t, sh[i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

template <int NSG>
inline int tg_max_int(int v, threadgroup int* sh, uint lane, uint sg) {
  int s = simd_max(v);
  if (lane == 0) {
    sh[sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int t = sh[0];
  for (int i = 1; i < NSG; i++) {
    t = max(t, sh[i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

// N entries of a list in a simdgroup's registers: lane l holds entries l, l + 32, ...; `pad` past the end.
template <int N, typename T>
struct Column {
  enum : int { ROUNDS = (N + 31) / 32 };
  T v[ROUNDS];
};

// The entries p[0], p[stride], ..., p[(N − 1) · stride].
template <int N, typename T, typename P>
inline Column<N, T> column(P p, int stride, T pad, uint lane) {
  Column<N, T> col;
  for (int k = 0; k < Column<N, T>::ROUNDS; k++) {
    int i = 32 * k + int(lane);
    col.v[k] = i < N ? T(p[i * stride]) : pad;
  }
  return col;
}

// ((0 + v_0) + v_1) + ..., in index order.
template <int N>
inline float fold(thread const Column<N, float>& col) {
  float s = 0.0f;
  for (int i = 0; i < N; i++) {
    s += simd_broadcast(col.v[i / 32], ushort(i % 32));
  }
  return s;
}

// The row's max and its non-finite flag, from the max kernel's partials [G, 2].
template <int V, typename P1>
inline float2 row_max(P1 part1, uint lane) {
  constexpr int G = Geo<V>::G;
  const auto maxima = column<G, float>(part1, 2, -INFINITY, lane);
  const auto flags = column<G, float>(part1 + 1, 2, 0.0f, lane);
  float m = -INFINITY;
  float bad = 0.0f;
  for (int k = 0; k < Column<G, float>::ROUNDS; k++) {
    m = max(m, maxima.v[k]);
    bad = max(bad, flags.v[k]);
  }
  return float2(simd_max(m), simd_max(bad));
}

// The sampling distribution's weights: p_i = kept_i ? e_i / M : 0, e_i = exp((x_i − max) / T); kept iff
// (key_i, −i) ≥ (key*, −idx*) with key = the bits of e (top_p = 1: key* = 0, idx* = V − 1, everything).
template <int V, typename X>
struct Probs {
  X x;
  float mx;
  float t;
  float m;
  uint key;
  int idx;
  inline float e(float xv) const {
    return metal::precise::exp(metal::precise::divide(xv - mx, t));
  }
  inline bool kept(uint k, int i) const {
    return k > key || (k == key && i <= idx);
  }
  inline float4 at(int i) const {
    float4 xv = load4<V>(x, i, -INFINITY);
    float4 p;
    for (int c = 0; c < 4; c++) {
      float ev = i + c < V ? e(xv[c]) : 0.0f;
      p[c] = kept(as_type<uint>(ev), i + c) ? metal::precise::divide(ev, m) : 0.0f;
    }
    return p;
  }
};

// Weight 1 at the entries whose e has key `pr.key` (the ties at the cutoff), 0 elsewhere.
template <int V, typename X>
struct Ties {
  Probs<V, X> pr;
  inline float4 at(int i) const {
    float4 xv = load4<V>(pr.x, i, -INFINITY);
    float4 w;
    for (int c = 0; c < 4; c++) {
      w[c] = i + c < V && as_type<uint>(pr.e(xv[c])) == pr.key ? 1.0f : 0.0f;
    }
    return w;
  }
};

// Weights read from a row (p in the accept rule, draw_rows).
template <int V, typename W>
struct Row {
  W w;
  inline float4 at(int i) const {
    return load4<V>(w, i, 0.0f);
  }
};

// ---------------------------------------------------------------------------------------------------------------
// The draw, in index order over weights w ≥ 0. cum_i = Pre_s + inseg_i: inseg is segment s's tile-wise inclusive
// prefix (the carry chained by tile totals), Pre_s the sum of the segments before s, added in order; total = the
// sum of all segments. The token is the first index with cum_i > r (r = u · total), which has w_i > 0 since cum is
// non-decreasing and starts at w_0; with none, the last positive weight; with none, 0. The write kernel computes the
// segment sums and last positives, the draw kernel (one simdgroup per row) the rest.

// Segment `seg`'s sum (its final carry) and its last positive index (−1 if none); writes the weights to `out`
// (row-relative) first when WRITE.
template <int V, bool WRITE, typename Weights>
inline float2 segment_sum(thread const Weights& w, device float* out, int seg, uint lane, thread int& last) {
  float carry = 0.0f;
  last = -1;
  for (int t = 0; t < SEG / TILE; t++) {
    int i = entry(seg, t, lane);
    float4 v = w.at(i);
    if (WRITE) {
      for (int c = 0; c < 4; c++) {
        if (i + c < V) {
          out[i + c] = v[c];
        }
      }
    }
    TileScan ts = tile_scan(v);
    carry += ts.tt;
    for (int c = 0; c < 4; c++) {
      if (v[c] > 0.0f) {
        last = i + c;
      }
    }
  }
  last = simd_max(last);
  return float2(carry, 0.0f);
}

// Where the draw at u falls: r = u · total, the segment that holds the first cum_i > r (NSEGS: none), Pre of that segment
// and the row's last positive index (−1: none). From every segment's sum and last positive index.
struct Place {
  float total;
  float r;
  int seg;
  float base;
  int last;
};

template <int V, typename PS, typename PL>
inline Place find_segment(PS segsum, PL seglast, float u, uint lane) {
  constexpr int NSEGS = Geo<V>::NSEGS;
  constexpr int ROUNDS = Column<NSEGS, float>::ROUNDS;
  const auto sums = column<NSEGS, float>(segsum, 1, 0.0f, lane);
  const auto lasts = column<NSEGS, int>(seglast, 1, -1, lane);
  float pre[ROUNDS]; // Pre of the lane's segments
  float total = 0.0f;
  for (int s = 0; s < NSEGS; s++) {
    if (s % 32 == int(lane)) {
      pre[s / 32] = total;
    }
    total += simd_broadcast(sums.v[s / 32], ushort(s % 32));
  }
  Place at{total, u * total, NSEGS, 0.0f, -1};
  for (int k = ROUNDS - 1; k >= 0; k--) {
    int s = 32 * k + int(lane);
    at.last = max(at.last, lasts.v[k]);
    if (s < NSEGS && pre[k] + sums.v[k] > at.r) {
      at.seg = s;
    }
  }
  at.last = simd_max(at.last);
  at.seg = simd_min(at.seg);
  if (at.seg < NSEGS) {
    at.base = simd_broadcast(pre[at.seg / 32], ushort(at.seg % 32));
  }
  return at;
}

// The token at a place, by one simdgroup.
template <int V, typename Weights>
inline int draw_at(thread const Weights& w, Place at, uint lane) {
  if (at.seg < Geo<V>::NSEGS) {
    float carry = 0.0f;
    for (int t = 0; t < SEG / TILE; t++) {
      int i = entry(at.seg, t, lane);
      TileScan ts = tile_scan(w.at(i));
      int mine = V;
      for (int c = 3; c >= 0; c--) {
        if (at.base + (carry + ts.loc[c]) > at.r) {
          mine = i + c;
        }
      }
      int found = simd_min(mine);
      if (found < V) {
        return found;
      }
      carry += ts.tt;
    }
  }
  return at.last >= 0 ? at.last : 0;
}

// ---------------------------------------------------------------------------------------------------------------
// The nucleus by selection. G(v) = Σ_{e_i > v} e_i; the cutoff e* is the smallest e whose G is below
// target = top_p · Σe, and the kept tokens are those above e* and the first n tokens (by index) at e*, n = the
// number of j ≥ 0 with G(e*) + j · e* < target (≥ 1): the sorted prefix (e descending, index ascending) whose mass
// before each entry is below the target, as plain sampling's rule.
//
// The search narrows a band [lo, hi) of keys (the bits of e, monotone in e) holding e*, with g = the mass of the
// keys ≥ hi: per level, the in-band mass and count at or above NS descending thresholds (the last = lo); the
// sub-band holding e* is the first whose g + mass ≥ target. Level 0 splits [0, key(1)] at powers of two, the next
// levels split the band's key range evenly. Levels 0–2 run over all chunks (per-chunk partials); once the band
// holds at most CAP entries they are compacted, sorted by (key desc, index asc) and the kept prefix counted. A band
// of one key with more entries (ties) takes n by the formula and the n-th tie by index; a band still wider after
// level 2 (flat rows) is refined further by the cut kernel alone.

enum BandState : int { REFINE = 0, NARROW = 1, KEEP_ALL = 2 };

struct Band {
  uint lo;
  uint hi;
  float g; // the mass of the keys ≥ hi
  uint count; // entries in [lo, hi)
  uint thr[NS]; // the next level's thresholds (REFINE)
  int state;
  int level; // the level that chose the band (for its per-chunk counts)
  int js; // the sub-band it chose there
  float m_all; // KEEP_ALL: the kept mass
};

inline void level0_thresholds(thread uint* thr) {
  for (int j = 0; j < NS - 1; j++) {
    thr[j] = uint(127 - LEVEL0_EXP[j]) << 23;
  }
  thr[NS - 1] = 0u;
}

inline Band band_init(uint v) {
  Band b;
  b.lo = 0u;
  b.hi = 0x3f800001u;
  b.g = 0.0f;
  b.count = v;
  level0_thresholds(b.thr);
  b.state = REFINE;
  b.level = -1;
  b.js = 0;
  b.m_all = 0.0f;
  return b;
}

// One level's choice from its totals (mass and count at or above each threshold, within the band).
inline void band_choose(thread Band& b, thread const float* acc, thread const uint* cnt, float target, int level) {
  int js = -1;
  for (int j = 0; j < NS; j++) {
    if (b.g + acc[j] >= target) {
      js = j;
      break;
    }
  }
  if (js < 0) {
    // rounding left the band short of the target: keep all of it
    b.state = KEEP_ALL;
    b.m_all = b.g + acc[NS - 1];
    return;
  }
  uint nhi = js == 0 ? b.hi : b.thr[js - 1];
  b.g = js == 0 ? b.g : b.g + acc[js - 1];
  b.count = cnt[js] - (js == 0 ? 0u : cnt[js - 1]);
  b.lo = b.thr[js];
  b.hi = nhi;
  b.level = level;
  b.js = js;
  if (b.count <= uint(CAP) || b.hi - b.lo <= 1u) {
    b.state = NARROW;
    return;
  }
  uint step = (b.hi - b.lo + uint(NS) - 1u) / uint(NS);
  for (int j = 0; j < NS - 1; j++) {
    uint d = step * uint(j + 1);
    b.thr[j] = b.hi - b.lo > d ? b.hi - d : b.lo;
  }
  b.thr[NS - 1] = b.lo;
}

// A level's per-chunk partials (lev f32 [G, NS], cnt u32 [G, NS]), shared among the NSG simdgroups of a threadgroup:
// simdgroup s holds the columns of the thresholds s, s + NSG, ...
template <int V, int NSG>
struct LevelColumns {
  enum : int { EACH = (NS + NSG - 1) / NSG };
  Column<Geo<V>::G, float> mass[EACH];
  Column<Geo<V>::G, uint> count[EACH];
};

template <int V, int NSG, typename PL, typename PC>
inline LevelColumns<V, NSG> level_columns(PL lev, PC cnt, uint lane, uint sg) {
  LevelColumns<V, NSG> cols;
  for (int k = 0; k < LevelColumns<V, NSG>::EACH; k++) {
    int j = int(sg) + k * NSG;
    if (j < NS) {
      cols.mass[k] = column<Geo<V>::G, float>(lev + j, NS, 0.0f, lane);
      cols.count[k] = column<Geo<V>::G, uint>(cnt + j, NS, 0u, lane);
    }
  }
  return cols;
}

// Every threshold's mass and count over the chunks, the masses added in chunk order. `sf` and `sc` hold NS entries.
template <int V, int NSG>
inline void level_totals(
    thread const LevelColumns<V, NSG>& cols,
    thread float* acc,
    thread uint* cn,
    threadgroup float* sf,
    threadgroup uint* sc,
    uint lane,
    uint sg) {
  for (int k = 0; k < LevelColumns<V, NSG>::EACH; k++) {
    int j = int(sg) + k * NSG;
    if (j < NS) {
      float mass = fold(cols.mass[k]);
      uint count = 0u;
      for (int i = 0; i < Column<Geo<V>::G, uint>::ROUNDS; i++) {
        count += cols.count[k].v[i];
      }
      count = simd_sum(count);
      if (lane == 0) {
        sf[j] = mass;
        sc[j] = count;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int j = 0; j < NS; j++) {
    acc[j] = sf[j];
    cn[j] = sc[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void level_acc(uint k, float ev, thread const Band& b, thread float* acc, thread uint* cnt) {
  if (k >= b.lo && k < b.hi) {
    for (int j = 0; j < NS; j++) {
      bool ge = k >= b.thr[j];
      acc[j] += ge ? ev : 0.0f;
      cnt[j] += ge ? 1u : 0u;
    }
  }
}

// A chunk's level partials, reduced over its threadgroup in a fixed order and written by thread 0.
inline void level_write(
    thread float* acc,
    thread uint* cnt,
    device float* lev,
    device uint* cn,
    threadgroup float* sh_lf,
    threadgroup uint* sh_lc,
    uint lid,
    uint lane,
    uint sg) {
  for (int j = 0; j < NS; j++) {
    float a = simd_sum(acc[j]);
    uint c = simd_sum(cnt[j]);
    if (lane == 0) {
      sh_lf[sg * NS + j] = a;
      sh_lc[sg * NS + j] = c;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid < uint(NS)) {
    float a = 0.0f;
    uint c = 0u;
    for (int s = 0; s < CSG; s++) {
      a += sh_lf[s * NS + lid];
      c += sh_lc[s * NS + lid];
    }
    lev[lid] = a;
    cn[lid] = c;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel bodies. `x`, `part1`, ... are row-relative; `c` is the chunk.

// max: part1[c] = (max, any non-finite).
template <int V, typename X>
inline void k_max(X x, device float* part1, int c, threadgroup float* sh, uint lane, uint sg) {
  float mx = -INFINITY;
  float bad = 0.0f;
  for (int t = 0; t < SEG / TILE; t++) {
    int i = entry(c * CSG + int(sg), t, lane);
    float4 xv = load4<V>(x, i, -INFINITY);
    for (int k = 0; k < 4; k++) {
      if (i + k < V) {
        mx = max(mx, xv[k]);
        bad = nonfinite(xv[k]) ? 1.0f : bad;
      }
    }
  }
  mx = tg_max<CSG>(mx, sh, lane, sg);
  bad = tg_max<CSG>(bad, sh, lane, sg);
  if (lane == 0 && sg == 0) {
    part1[2 * c] = mx;
    part1[2 * c + 1] = bad;
  }
}

// sum: esum[c] = Σe of the chunk; level 0's partials when top_p < 1.
template <int V, typename X, typename PP, typename P1>
inline void k_sum(
    X x,
    PP params,
    P1 part1,
    device float* esum,
    device float* lev0,
    device uint* cnt0,
    int c,
    threadgroup float* sh,
    threadgroup float* sh_lf,
    threadgroup uint* sh_lc,
    uint lid,
    uint lane,
    uint sg) {
  float2 mb = row_max<V>(part1, lane);
  Probs<V, X> pr{x, mb.x, params[0], 1.0f, 0u, V - 1};
  const bool nucleus = params[1] < 1.0f && mb.y == 0.0f;
  Band b = band_init(uint(V));
  float s = 0.0f;
  float acc[NS];
  uint cnt[NS];
  for (int j = 0; j < NS; j++) {
    acc[j] = 0.0f;
    cnt[j] = 0u;
  }
  for (int t = 0; t < SEG / TILE; t++) {
    int i = entry(c * CSG + int(sg), t, lane);
    float4 xv = load4<V>(x, i, -INFINITY);
    for (int k = 0; k < 4; k++) {
      if (i + k < V) {
        float ev = pr.e(xv[k]);
        s += ev;
        if (nucleus) {
          level_acc(as_type<uint>(ev), ev, b, acc, cnt);
        }
      }
    }
  }
  s = tg_sum<CSG>(s, sh, lane, sg);
  if (lid == 0) {
    esum[c] = s;
  }
  level_write(acc, cnt, lev0 + c * NS, cnt0 + c * NS, sh_lf, sh_lc, lid, lane, sg);
}

// The band after levels 0 … n−1 (1 ≤ n ≤ 3), from their partials, by a threadgroup of NSG simdgroups; the row's max and
// the target. A row without a nucleus to find (a non-finite entry, top_p = 1) keeps all: e* = 0, M = Σe.
template <int V, int NSG, typename PP, typename P1, typename PE, typename PL, typename PC>
inline Band derive_band(
    PP params,
    P1 part1,
    PE esum,
    PL lev0,
    PC cnt0,
    PL lev1,
    PC cnt1,
    PL lev2,
    PC cnt2,
    int n,
    thread float& mx,
    thread float& target,
    threadgroup float* sf,
    threadgroup uint* sc,
    uint lane,
    uint sg) {
  // all that most rows need, loaded before the first use of any of it
  const auto sums = column<Geo<V>::G, float>(esum, 1, 0.0f, lane);
  const auto first = level_columns<V, NSG>(lev0, cnt0, lane, sg);
  float2 mb = row_max<V>(part1, lane);
  float all = fold(sums);
  mx = mb.x;
  target = params[1] * all;
  Band b = band_init(uint(V));
  if (mb.y != 0.0f || params[1] >= 1.0f) {
    b.state = KEEP_ALL;
    b.m_all = all;
    return b;
  }
  float acc[NS];
  uint cn[NS];
  level_totals(first, acc, cn, sf, sc, lane, sg);
  band_choose(b, acc, cn, target, 0);
  if (n > 1 && b.state == REFINE) {
    level_totals(level_columns<V, NSG>(lev1, cnt1, lane, sg), acc, cn, sf, sc, lane, sg);
    band_choose(b, acc, cn, target, 1);
  }
  if (n > 2 && b.state == REFINE) {
    level_totals(level_columns<V, NSG>(lev2, cnt2, lane, sg), acc, cn, sf, sc, lane, sg);
    band_choose(b, acc, cn, target, 2);
  }
  return b;
}

// level n (1, 2): the partials of the band after levels < n (zeros once it is narrow).
template <int V, typename X, typename PP, typename P1, typename PE, typename PL, typename PC>
inline void k_level(
    X x,
    PP params,
    P1 part1,
    PE esum,
    PL lev0,
    PC cnt0,
    PL lev1,
    PC cnt1,
    int n,
    device float* lev,
    device uint* cn,
    int c,
    threadgroup float* sh_lf,
    threadgroup uint* sh_lc,
    uint lid,
    uint lane,
    uint sg) {
  float mx;
  float target;
  Band b = derive_band<V, CSG>(
      params, part1, esum, lev0, cnt0, lev1, cnt1, lev1, cnt1, n, mx, target, sh_lf, sh_lc, lane, sg);
  Probs<V, X> pr{x, mx, params[0], 1.0f, 0u, V - 1};
  float acc[NS];
  uint cnt[NS];
  for (int j = 0; j < NS; j++) {
    acc[j] = 0.0f;
    cnt[j] = 0u;
  }
  if (b.state == REFINE) {
    for (int t = 0; t < SEG / TILE; t++) {
      int i = entry(c * CSG + int(sg), t, lane);
      float4 xv = load4<V>(x, i, -INFINITY);
      for (int k = 0; k < 4; k++) {
        if (i + k < V) {
          float ev = pr.e(xv[k]);
          level_acc(as_type<uint>(ev), ev, b, acc, cnt);
        }
      }
    }
  }
  level_write(acc, cnt, lev, cn, sh_lf, sh_lc, lid, lane, sg);
}

// The band's entries in the chunks before c, from the level partials that chose it.
template <typename PC>
inline uint entries_before(PC cnt, int js, int c, uint lane) {
  uint n = 0u;
  for (int k = int(lane); k < c; k += 32) {
    n += cnt[k * NS + js] - (js == 0 ? 0u : cnt[k * NS + js - 1]);
  }
  return simd_sum(n);
}
// compact: a narrow band of at most CAP entries, each chunk's at its offset (the chunks before it): cand[slot] = (key,
// index). The order within a chunk is free: the cut sorts.
template <int V, typename X, typename PP, typename P1, typename PE, typename PL, typename PC>
inline void k_compact(
    X x,
    PP params,
    P1 part1,
    PE esum,
    PL lev0,
    PC cnt0,
    PL lev1,
    PC cnt1,
    PL lev2,
    PC cnt2,
    device uint* cand,
    int c,
    threadgroup atomic_uint* sh_n,
    threadgroup float* sh_lf,
    threadgroup uint* sh_lc,
    uint lid,
    uint lane,
    uint sg) {
  float mx;
  float target;
  Band b = derive_band<V, CSG>(
      params, part1, esum, lev0, cnt0, lev1, cnt1, lev2, cnt2, 3, mx, target, sh_lf, sh_lc, lane, sg);
  if (!(b.state == NARROW && b.count <= uint(CAP))) {
    return;
  }
  uint offset = entries_before(b.level == 0 ? cnt0 : (b.level == 1 ? cnt1 : cnt2), b.js, c, lane);
  if (lid == 0) {
    atomic_store_explicit(sh_n, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  Probs<V, X> pr{x, mx, params[0], 1.0f, 0u, V - 1};
  for (int t = 0; t < SEG / TILE; t++) {
    int i = entry(c * CSG + int(sg), t, lane);
    float4 xv = load4<V>(x, i, -INFINITY);
    for (int k = 0; k < 4; k++) {
      if (i + k < V) {
        uint key = as_type<uint>(pr.e(xv[k]));
        if (key >= b.lo && key < b.hi) {
          uint slot = offset + atomic_fetch_add_explicit(sh_n, 1u, memory_order_relaxed);
          cand[2 * slot] = key;
          cand[2 * slot + 1] = uint(i + k);
        }
      }
    }
  }
}

// The cut kernel's threadgroup memory.
struct CutShared {
  threadgroup float* f; // FSG
  threadgroup int* i; // FSG
  threadgroup float* lf; // FSG · NS
  threadgroup uint* lc; // FSG · NS
  threadgroup ulong* sort; // CAP
  threadgroup atomic_uint* n; // 1
};

// Sorts sh.sort[0, count) (the band's (key, ~index) words) descending and counts the kept prefix: returns
// (key*, idx*) and the kept mass M (the inclusive sorted prefix at the last kept entry, from g).
inline void sort_and_cut(
    thread const CutShared& sh,
    uint count,
    float g,
    float target,
    thread uint& key,
    thread int& idx,
    thread float& m,
    uint lid,
    uint lane,
    uint sg) {
  uint n2 = 1;
  while (n2 < count) {
    n2 <<= 1;
  }
  for (uint i = count + lid; i < n2; i += FTG) {
    sh.sort[i] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 2; k <= n2; k <<= 1) {
    for (uint j = k >> 1; j > 0; j >>= 1) {
      for (uint i = lid; i < n2; i += FTG) {
        uint ixj = i ^ j;
        if (ixj > i) {
          ulong a = sh.sort[i];
          ulong b = sh.sort[ixj];
          bool desc = (i & k) == 0;
          if (desc ? a < b : a > b) {
            sh.sort[i] = b;
            sh.sort[ixj] = a;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  // kept = 1 + #{k < count − 1 : cum_k < target}, cum_k = g + the inclusive sorted prefix (monotone)
  if (sg == 0) {
    float carry = 0.0f;
    uint below = 0;
    uint tiles = (count + TILE - 1) / TILE;
    for (uint t = 0; t < tiles; t++) {
      uint i = t * TILE + lane * 4;
      float4 w;
      for (int c = 0; c < 4; c++) {
        w[c] = i + c < count ? as_type<float>(uint(sh.sort[i + c] >> 32)) : 0.0f;
      }
      TileScan ts = tile_scan(w);
      for (int c = 0; c < 4; c++) {
        below += (i + c + 1 < count && g + (carry + ts.loc[c]) < target) ? 1u : 0u;
      }
      carry += ts.tt;
    }
    below = simd_sum(below);
    // M = cum_below, by the same chain
    carry = 0.0f;
    for (uint t = 0; t <= below / TILE; t++) {
      uint i = t * TILE + lane * 4;
      float4 w;
      for (int c = 0; c < 4; c++) {
        w[c] = i + c < count ? as_type<float>(uint(sh.sort[i + c] >> 32)) : 0.0f;
      }
      TileScan ts = tile_scan(w);
      for (int c = 0; c < 4; c++) {
        if (i + c == below) {
          sh.f[0] = g + (carry + ts.loc[c]);
        }
      }
      carry += ts.tt;
    }
    if (lane == 0) {
      ulong s = sh.sort[below];
      sh.i[0] = int(uint(s >> 32));
      sh.i[1] = int(0xffffffffu - uint(s));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  key = uint(sh.i[0]);
  idx = sh.i[1];
  m = sh.f[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The row walked by the cut kernel's whole threadgroup (the slow paths): FSG segments of L entries.
template <int V>
struct FLayout {
  enum : int { L = ((V + FSG * TILE - 1) / (FSG * TILE)) * TILE, NT = L / TILE };
};

// The n-th entry (1-based, by index) of key `pr.key`, by the cut threadgroup.
template <int V, typename X>
inline int nth_tie(thread const Probs<V, X>& pr, uint n, thread const CutShared& sh, uint lane, uint sg) {
  using Lay = FLayout<V>;
  Ties<V, X> w{pr};
  // per segment counts, then the segment holding the n-th, rescanned by simdgroup 0
  uint cnt = 0;
  for (int t = 0; t < Lay::NT; t++) {
    int i = int(sg) * Lay::L + t * TILE + int(lane) * 4;
    float4 v = w.at(i);
    cnt += uint(v.x + v.y + v.z + v.w);
  }
  cnt = simd_sum(cnt);
  if (lane == 0) {
    sh.lc[sg] = cnt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    uint before = 0;
    int seg = FSG - 1;
    for (int s = 0; s < FSG; s++) {
      if (before + sh.lc[s] >= n) {
        seg = s;
        break;
      }
      before += sh.lc[s];
    }
    int found = V - 1;
    for (int t = 0; t < Lay::NT; t++) {
      int i = seg * Lay::L + t * TILE + int(lane) * 4;
      float4 v = w.at(i);
      uint ex = simd_prefix_exclusive_sum(uint(v.x + v.y + v.z + v.w));
      int mine = V;
      uint run = before + ex;
      for (int c = 0; c < 4; c++) {
        run += uint(v[c]);
        if (mine == V && v[c] > 0.0f && run == n) {
          mine = i + c;
        }
      }
      int f = simd_min(mine);
      if (f < V) {
        found = f;
        break;
      }
      before += simd_sum(uint(v.x + v.y + v.z + v.w));
    }
    if (lane == 0) {
      sh.i[0] = found;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int r = sh.i[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return r;
}

// cut: (key*, idx*, M bits) of the row, from the narrowed band (refined further here when still wide).
template <int V, typename X, typename PP, typename P1, typename PE, typename PL, typename PC, typename PK>
inline void k_cut(
    X x,
    PP params,
    P1 part1,
    PE esum,
    PL lev0,
    PC cnt0,
    PL lev1,
    PC cnt1,
    PL lev2,
    PC cnt2,
    PK cand,
    device uint* cut,
    thread const CutShared& sh,
    uint lid,
    uint lane,
    uint sg) {
  using Lay = FLayout<V>;
  float mx;
  float target;
  Band b = derive_band<V, FSG>(
      params, part1, esum, lev0, cnt0, lev1, cnt1, lev2, cnt2, 3, mx, target, sh.lf, sh.lc, lane, sg);
  Probs<V, X> pr{x, mx, params[0], 1.0f, 0u, V - 1};
  // still wide (flat rows): more levels over the whole row by this threadgroup
  for (int level = 3; level < MAX_LEVELS && b.state == REFINE; level++) {
    float acc[NS];
    uint cnt[NS];
    for (int j = 0; j < NS; j++) {
      acc[j] = 0.0f;
      cnt[j] = 0u;
    }
    for (int t = 0; t < Lay::NT; t++) {
      int i = int(sg) * Lay::L + t * TILE + int(lane) * 4;
      float4 xv = load4<V>(x, i, -INFINITY);
      for (int k = 0; k < 4; k++) {
        if (i + k < V) {
          float ev = pr.e(xv[k]);
          level_acc(as_type<uint>(ev), ev, b, acc, cnt);
        }
      }
    }
    for (int j = 0; j < NS; j++) {
      float a = simd_sum(acc[j]);
      uint c = simd_sum(cnt[j]);
      if (lane == 0) {
        sh.lf[sg * NS + j] = a;
        sh.lc[sg * NS + j] = c;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < NS; j++) {
      float a = 0.0f;
      uint c = 0u;
      for (int s = 0; s < FSG; s++) {
        a += sh.lf[s * NS + j];
        c += sh.lc[s * NS + j];
      }
      acc[j] = a;
      cnt[j] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    band_choose(b, acc, cnt, target, level);
    if (b.state == NARROW && b.count <= uint(CAP)) {
      // compact here (the compact kernel only saw the band after level 2)
      if (lid == 0) {
        atomic_store_explicit(sh.n, 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int t = 0; t < Lay::NT; t++) {
        int i = int(sg) * Lay::L + t * TILE + int(lane) * 4;
        float4 xv = load4<V>(x, i, -INFINITY);
        for (int k = 0; k < 4; k++) {
          if (i + k < V) {
            uint key = as_type<uint>(pr.e(xv[k]));
            if (key >= b.lo && key < b.hi) {
              uint slot = atomic_fetch_add_explicit(sh.n, 1u, memory_order_relaxed);
              sh.sort[slot] = (ulong(key) << 32) | ulong(0xffffffffu - uint(i + k));
            }
          }
        }
      }
      b.level = -2; // compacted here
    }
  }
  uint key;
  int idx;
  float m;
  if (b.state == KEEP_ALL) {
    key = b.lo;
    idx = V - 1;
    m = b.m_all;
  } else if (b.count <= uint(CAP)) {
    if (b.level != -2) {
      for (uint i = lid; i < b.count; i += FTG) {
        sh.sort[i] = (ulong(cand[2 * i]) << 32) | ulong(0xffffffffu - cand[2 * i + 1]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sort_and_cut(sh, b.count, b.g, target, key, idx, m, lid, lane, sg);
  } else {
    // one key with more than CAP entries: n = #{j ≥ 0 : g + j · e* < target}, clamped to [1, count]
    float ev = as_type<float>(b.lo);
    uint n = b.count;
    if (ev > 0.0f) {
      float q = metal::precise::divide(target - b.g, ev);
      n = q >= float(b.count) ? b.count : uint(max(1.0f, ceil(q)));
      while (n > 1 && b.g + float(n - 1) * ev >= target) {
        n--;
      }
      while (n < b.count && b.g + float(n) * ev < target) {
        n++;
      }
    }
    key = b.lo;
    pr.key = b.lo;
    idx = nth_tie<V>(pr, n, sh, lane, sg);
    m = b.g + float(n) * ev;
  }
  if (lid == 0) {
    cut[0] = key;
    cut[1] = uint(idx);
    cut[2] = as_type<uint>(m);
  }
}

// The row's sampling weights (Probs) from the partials and the cut (top_p = 1: everything, M = Σe), and whether all its
// logits are finite.
template <int V, typename X, typename PP, typename P1, typename PE, typename PK>
inline Probs<V, X> row_probs(X x, PP params, P1 part1, PE esum, PK cut, thread bool& finite, uint lane) {
  float2 mb = row_max<V>(part1, lane);
  finite = mb.y == 0.0f;
  Probs<V, X> pr{x, mb.x, params[0], 0.0f, 0u, V - 1};
  if (params[1] < 1.0f) {
    pr.key = cut[0];
    pr.idx = int(cut[1]);
    pr.m = as_type<float>(uint(cut[2]));
  } else {
    pr.m = fold(column<Geo<V>::G, float>(esum, 1, 0.0f, lane));
  }
  return pr;
}

// write: p (when WRITE) and the chunk's segment sums and last positives; a non-finite row gets p = NaN. Returns whether
// the row is finite.
template <int V, bool WRITE, typename X, typename PP, typename P1, typename PE, typename PK>
inline bool k_write(
    X x,
    PP params,
    P1 part1,
    PE esum,
    PK cut,
    device float* p,
    device float* segsum,
    device int* seglast,
    int c,
    uint lane,
    uint sg) {
  int seg = c * CSG + int(sg);
  bool finite;
  Probs<V, X> pr = row_probs<V>(x, params, part1, esum, cut, finite, lane);
  if (!finite) {
    if (WRITE) {
      for (int t = 0; t < SEG / TILE; t++) {
        int i = entry(seg, t, lane);
        for (int k = 0; k < 4; k++) {
          if (i + k < V) {
            p[i + k] = NAN;
          }
        }
      }
    }
    if (lane == 0) {
      segsum[seg] = 0.0f;
      seglast[seg] = -1;
    }
    return false;
  }
  int last;
  float2 s = segment_sum<V, WRITE>(pr, p, seg, lane, last);
  if (lane == 0) {
    segsum[seg] = s.x;
    seglast[seg] = last;
  }
  return true;
}

// draw: the token from p (recomputed exactly as written) at u; a non-finite row draws 0.
template <int V, typename X, typename PP, typename P1, typename PE, typename PK, typename PS, typename PL>
inline int k_draw(X x, PP params, P1 part1, PE esum, PK cut, PS segsum, PL seglast, float u, uint lane) {
  bool finite;
  Probs<V, X> pr = row_probs<V>(x, params, part1, esum, cut, finite, lane);
  return finite ? draw_at<V>(pr, find_segment<V>(segsum, seglast, u, lane), lane) : 0;
}

// ---------------------------------------------------------------------------------------------------------------
// The accept rule of a stream's K drafts x_j (K ≥ 0) with the uniforms a_j, from the target's distributions
// p [K + 1, V] and the drafts' q [K, V] (stream-relative): draft j is accepted iff a_j · q_j(x_j) < p_j(x_j), m = the
// leading accepts. The next token is drawn from the residual max(0, p_m − q_m), or from p_m when that has no weight or
// m = K. m takes 2K reads, so every threadgroup finds it itself and no weights are written: asum writes the segment sums
// and last positives of both candidates (the residual's, then p_m's), adraw picks one, draws and writes the packet.
//
// A call holds B streams of any K, D drafts in all: `streams` [B, 2] gives each one's (drafts before it d, K). Stream
// b's rows of p start at d + b, its drafts at d, its packet at 2d + 3b.

template <int V, typename P, typename Q, typename X, typename A>
inline int leading_accepts(P p, Q q, X x, A a, int K) {
  int m = 0;
  while (m < K && a[m] * q[m * V + int(x[m])] < p[m * V + int(x[m])]) {
    m++;
  }
  return m;
}

// The residual's weights. A NaN stays (a draft row that was not finite): its sum is then not positive.
template <int V, typename P, typename Q>
struct Residual {
  P p;
  Q q;
  inline float4 at(int i) const {
    float4 d = load4<V>(p, i, 0.0f) - load4<V>(q, i, 0.0f);
    return select(d, float4(0.0f), d <= 0.0f);
  }
};

// asum: segment `seg` of both candidates; an empty residual when every draft is accepted.
template <int V, typename P, typename Q, typename X, typename A>
inline void k_accept_sum(P p, Q q, X x, A a, int K, device float* segsum, device int* seglast, int seg, uint lane) {
  constexpr int NSEGS = Geo<V>::NSEGS;
  int m = leading_accepts<V>(p, q, x, a, K);
  float2 s = float2(0.0f);
  int last = -1;
  if (m < K) {
    Residual<V, P, Q> rw{p + m * V, q + m * V};
    s = segment_sum<V, false>(rw, (device float*)nullptr, seg, lane, last);
  }
  Row<V, P> pw{p + m * V};
  int plast;
  float2 ps = segment_sum<V, false>(pw, (device float*)nullptr, seg, lane, plast);
  if (lane == 0) {
    segsum[seg] = s.x;
    seglast[seg] = last;
    segsum[NSEGS + seg] = ps.x;
    seglast[NSEGS + seg] = plast;
  }
}

// adraw: packet = [m, targets (K + 1): x_j for j < m then the drawn token, the drafts (K), 1 iff every row is finite].
template <int V, typename P, typename Q, typename X, typename A, typename PF, typename PS, typename PL>
inline void k_accept_draw(
    P p,
    Q q,
    X x,
    A a,
    int K,
    PF finite,
    PS segsum,
    PL seglast,
    float u,
    device int* packet,
    device int* targets,
    device int& accepted,
    device uint& anchor,
    uint lane) {
  constexpr int NSEGS = Geo<V>::NSEGS;
  int m = leading_accepts<V>(p, q, x, a, K);
  Place at = find_segment<V>(segsum, seglast, u, lane);
  int c;
  if (at.total > 0.0f) {
    Residual<V, P, Q> rw{p + m * V, q + m * V};
    c = draw_at<V>(rw, at, lane);
  } else {
    Row<V, P> pw{p + m * V};
    c = draw_at<V>(pw, find_segment<V>(segsum + NSEGS, seglast + NSEGS, u, lane), lane);
  }
  if (lane == 0) {
    int all_finite = 1;
    packet[0] = m;
    for (int j = 0; j <= K; j++) {
      targets[j] = j < m ? int(x[j]) : c;
      packet[1 + j] = targets[j];
      all_finite &= int(finite[j]);
    }
    for (int j = 0; j < K; j++) {
      packet[2 + K + j] = int(x[j]);
    }
    packet[2 + 2 * K] = all_finite;
    accepted = m;
    anchor = uint(c);
  }
}
