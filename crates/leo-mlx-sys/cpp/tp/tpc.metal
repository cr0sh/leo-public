// TpAllSum's kernels: the whole 2-rank all_sum of one decode partial (or of the R rows of a verify block, R
// messages) in one dispatch, encoded by TpAllSum::eval_gpu into MLX's own command buffer: tpc_one (LL format,
// link 0) below TPC_DENSE_MIN rows, tpc_two (dense format, rows split across the links) from there. The LL
// consumer comes from earlier RDMA experiments.
//
// MLX's unbounded `fence_wait` is not used: every spin is bounded (p.maxpolls) and leaves on the
// host's abort word and on the sticky poison word.

// ---- begin verbatim MLX v0.33.0 (kernels/fence.metal) ----
#pragma METAL internals : enable

#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
namespace metal {
constexpr constant metal::thread_scope thread_scope_system =
    static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);
}

#include <metal_atomic>
// ---- end verbatim MLX ----

#include <metal_stdlib>

#include "tpc_shared.h"
using namespace metal;

typedef volatile coherent(system) device uint* tpc_cptr;

static inline void tpc_fence() {
  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst,
                             metal::thread_scope_system);
}

static inline void tpc_count(device atomic_uint* st, uint id) {
  atomic_fetch_add_explicit(&st[TPC_I_STATS + id], 1u, memory_order_relaxed);
}

// True when every spin must leave: the host's abort word, or another spin's poison.
static inline bool tpc_dead(tpc_cptr ctl) {
  return ctl[TPC_I_ABORT] != 0u || ctl[TPC_I_POISON] != 0u;
}

// Sticky poison: after one spin gives up, every later spin leaves at its entry check, so a dead
// peer costs one poll bound, not one per pending all_sum. The pair (why, seq) is last-writer-wins: two spins that
// give up at once (on the same link or on both) may leave one's why with the other's seq; the host reports the pair as
// it reads it, and any of them is a failure.
static inline void tpc_poison(tpc_cptr ctl, uint seq, uint why) {
  ctl[TPC_I_POISON_WHY] = why;
  tpc_fence();
  ctl[TPC_I_POISON] = seq;
  tpc_fence();
}

// A seq ahead of ours in our slot: a message was lost and the ring is one slot off.
static inline bool tpc_ahead(uint v, uint seq) { return v > seq && v - seq < 0x40000000u; }

// EPW elements of x starting at element e, as their bit patterns (U), packed little-endian into
// one 32-bit data word; elements past n read as 0.
template <typename T, typename U, int EPW>
inline uint tpc_pack(const device T* x, uint e, uint n) {
  uint w = 0u;
  for (int k = 0; k < EPW; k++) {
    uint idx = e + uint(k);
    if (idx < n) {
      w |= uint(as_type<U>(x[idx])) << uint(k * (32 / EPW));
    }
  }
  return w;
}

// One data word of the peer's partial added to this rank's elements e .. e + EPW - 1. The sum is
// own + peer in the payload's dtype on both ranks: bf16 addition is commutative, so both ranks get
// the same bits (and the same bits as JACCL's all_sum, measured in mlx-gpu-collective).
template <typename T, typename U, int EPW>
inline void tpc_add(const device T* x, device T* out, uint w, uint e, uint n) {
  for (int k = 0; k < EPW; k++) {
    uint idx = e + uint(k);
    if (idx < n) {
      out[idx] = x[idx] + as_type<T>(U(w >> uint(k * (32 / EPW))));
    }
  }
}

// Every thread stores its line of the send slot (coherent(system) store + system-scope fence, as
// MLX's input_coherent kernel does to make GPU writes visible to the CPU); the threadgroup meets
// at a barrier and its thread 0 rings the frame's doorbell word: the host posts the send of a
// seq once every frame of its message has rung. Then every thread spins on its line of the
// receive slot until both seq words equal its message's seq, and adds the peer's data to its own.
// Message m of the dispatch (row m, seq p.seq + m) uses its seq's ring slots, so its wire format,
// slots and frame counts are those of a one-row all_sum of that seq.
// One LL message: frame f of row xm (seq `seq`), tx / rx the seq's send / receive slot. Every thread of the
// threadgroup calls it (it meets the others at a barrier).
template <typename T, typename U, int EPW>
inline void tpc_ll(tpc_cptr ctl, device atomic_uint* st, volatile coherent(system) device uint4* tx,
                   volatile coherent(system) device uint4* rx, const device T* xm, device T* om, uint seq, uint f,
                   uint t, uint lines, uint n, uint frames, uint maxpolls) {
  const uint g = f * TPC_TG + t;
  uint e = g * 2u * uint(EPW);
  if (g < lines) {
    tx[g] = uint4(tpc_pack<T, U, EPW>(xm, e, n), seq, tpc_pack<T, U, EPW>(xm, e + uint(EPW), n), seq);
    tpc_fence();
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (t == 0u) {
    ctl[TPC_I_TGDB(seq, frames, f)] = seq;
    tpc_fence();
  }
  if (g >= lines) {
    return;
  }
  if (tpc_dead(ctl)) {
    tpc_count(st, TPC_ST_ABORTED);
    return;
  }
  uint polls = 0u;
  bool ok = false;
  uint4 v = uint4(0u);
  while (1) {
    tpc_fence();
    v = rx[g];
    if (v.y == seq && v.w == seq) {
      ok = true;
      break;
    }
    if (v.y == v.w && tpc_ahead(v.y, seq)) {
      tpc_count(st, TPC_ST_SKEW);
      tpc_poison(ctl, seq, TPC_WHY_SKEW);
      break;
    }
    if (++polls >= maxpolls) {
      tpc_count(st, TPC_ST_TIMEOUTS);
      atomic_fetch_min_explicit(&st[TPC_I_STATS + TPC_ST_TIMEOUT_FIRST], seq, memory_order_relaxed);
      tpc_poison(ctl, seq, TPC_WHY_TIMEOUT);
      break;
    }
    if ((polls & 1023u) == 0u && tpc_dead(ctl)) {
      tpc_count(st, TPC_ST_ABORTED);
      break;
    }
  }
  atomic_fetch_max_explicit(&st[TPC_I_STATS + TPC_ST_POLLS_MAX], polls, memory_order_relaxed);
  if (!ok) {
    return;
  }
  tpc_add<T, U, EPW>(xm, om, v.x, e, n);
  tpc_add<T, U, EPW>(xm, om, v.z, e + uint(EPW), n);
}

template <typename T, typename U, int EPW>
[[kernel]] void tpc_one(
    tpc_cptr ctl [[buffer(0)]],
    device atomic_uint* st [[buffer(1)]],
    volatile coherent(system) device uint4* tx [[buffer(2)]],
    volatile coherent(system) device uint4* rx [[buffer(3)]],
    const device T* x [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant tpc_params& p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  // threadgroup tg = frame f of message m (row m of the payload, all_sum seq p.seq + m)
  const uint m = tg / p.frames, f = tg % p.frames, seq = p.seq + m;
  tpc_ll<T, U, EPW>(ctl, st, tx + ((seq - 1u) % p.ns) * p.stride, rx + ((seq - 1u) % p.nr) * p.stride, x + m * p.n,
                    out + m * p.n, seq, f, t, p.lines, p.n, p.frames, p.maxpolls);
}

// The striped kernel (R >= TPC_DENSE_MIN rows on two links; tpc_shared.h): rows m < p.h are LL messages on link 0
// (seq p.seq0 + m, exactly tpc_one's), rows m >= p.h dense messages on link 1 (seq p.seq1 + m - p.h). A dense
// message: every thread stores its 8 B of the row raw at word g of link 1's send slot (the bytes of the row, past n
// zero), and thread 0 of frame 0 the trailer {seq, seq} at word p.lines (UC drops a lost message silently: the next
// one would land in its receive with the right length); the threadgroup meets at a barrier and thread 0 rings the
// frame's doorbell in link 1's window, as LL does. Then thread 0 alone waits for the slot's arrival word (the proxy
// stores it after reaping the message's recv CQE) and checks the trailer: another seq there is ring skew (a message
// was lost) and poisons; the threadgroup meets again and every thread adds its 8 B of the peer's row to its own, the
// same dtype addition as tpc_one's, so the bits are tpc_one's. Spins are bounded and leave on the abort or poison word
// of either window; a dense spin that gives up poisons link 0's window (the fused kernels see it too) with its link-1
// seq and the link in POISON_WHY.
template <typename T, typename U, int EPW>
[[kernel]] void tpc_two(
    tpc_cptr ctl0 [[buffer(0)]],
    device atomic_uint* st [[buffer(1)]],
    tpc_cptr ctl1 [[buffer(2)]],
    volatile coherent(system) device uint4* tx0 [[buffer(3)]],
    volatile coherent(system) device uint4* rx0 [[buffer(4)]],
    volatile coherent(system) device uint2* tx1 [[buffer(5)]],
    volatile coherent(system) device uint2* rx1 [[buffer(6)]],
    const device T* x [[buffer(7)]],
    device T* out [[buffer(8)]],
    constant tpc_dense_params& p [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  threadgroup uint arrived;
  const uint m = tg / p.frames, f = tg % p.frames, g = f * TPC_TG + t;
  const device T* xm = x + m * p.n;
  device T* om = out + m * p.n;
  if (m < p.h) {  // LL on link 0 (uniform per threadgroup)
    const uint seq = p.seq0 + m;
    tpc_ll<T, U, EPW>(ctl0, st, tx0 + ((seq - 1u) % p.ns) * p.stride, rx0 + ((seq - 1u) % p.nr) * p.stride, xm, om,
                      seq, f, t, p.lines, p.n, p.frames, p.maxpolls);
    return;
  }
  const uint seq = p.seq1 + (m - p.h);
  // ring slots are p.stride 16 B lines apart: 2 uint2 per line
  volatile coherent(system) device uint2* tx = tx1 + ((seq - 1u) % p.ns) * p.stride * 2u;
  volatile coherent(system) device uint2* rx = rx1 + ((seq - 1u) % p.nr) * p.stride * 2u;
  uint e = g * 2u * uint(EPW);
  if (g < p.lines) {
    tx[g] = uint2(tpc_pack<T, U, EPW>(xm, e, p.n), tpc_pack<T, U, EPW>(xm, e + uint(EPW), p.n));
    if (g == 0u) {
      tx[p.lines] = uint2(seq, seq);  // the trailer: the message's seq, checked by the peer's consumer
    }
    tpc_fence();
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (t == 0u) {
    ctl1[TPC_I_TGDB(seq, p.frames, f)] = seq;
    tpc_fence();
    const uint slot = (seq - 1u) % p.nr;
    const uint why_link = 1u << TPC_WHY_LINK_SHIFT;
    uint polls = 0u, ok = 0u;
    if (tpc_dead(ctl0) || tpc_dead(ctl1)) {
      tpc_count(st, TPC_ST_ABORTED);
    } else {
      while (1) {
        tpc_fence();
        const uint a = ctl1[TPC_I_ARR + slot];
        if (a == seq) {
          // the message in the slot is this seq's (not the next one's after a lost message)
          tpc_fence();
          const uint2 tr = rx[p.lines];
          if (tr.x == seq && tr.y == seq) {
            ok = 1u;
          } else {
            tpc_count(st, TPC_ST_SKEW);
            tpc_poison(ctl0, seq, TPC_WHY_SKEW | why_link);
          }
          break;
        }
        if (tpc_ahead(a, seq)) {
          tpc_count(st, TPC_ST_SKEW);
          tpc_poison(ctl0, seq, TPC_WHY_SKEW | why_link);
          break;
        }
        if (++polls >= p.maxpolls) {
          tpc_count(st, TPC_ST_TIMEOUTS);
          atomic_fetch_min_explicit(&st[TPC_I_STATS + TPC_ST_TIMEOUT_FIRST], seq, memory_order_relaxed);
          tpc_poison(ctl0, seq, TPC_WHY_TIMEOUT | why_link);
          break;
        }
        if ((polls & 1023u) == 0u && (tpc_dead(ctl0) || tpc_dead(ctl1))) {
          tpc_count(st, TPC_ST_ABORTED);
          break;
        }
      }
      atomic_fetch_max_explicit(&st[TPC_I_STATS + TPC_ST_POLLS_MAX], polls, memory_order_relaxed);
    }
    arrived = ok;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (arrived == 0u || g >= p.lines) {
    return;
  }
  tpc_fence();
  const uint2 v = rx[g];
  tpc_add<T, U, EPW>(xm, om, v.x, e, p.n);
  tpc_add<T, U, EPW>(xm, om, v.y, e + uint(EPW), p.n);
}

// MLX's instantiate_kernel (kernels/defines.h).
#define instantiate_kernel(name, func, ...) \
  template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

instantiate_kernel("tpc_one_bfloat16", tpc_one, bfloat, ushort, 2)
instantiate_kernel("tpc_one_float16", tpc_one, half, ushort, 2)
instantiate_kernel("tpc_one_float32", tpc_one, float, uint, 1)
instantiate_kernel("tpc_two_bfloat16", tpc_two, bfloat, ushort, 2)
instantiate_kernel("tpc_two_float16", tpc_two, half, ushort, 2)
instantiate_kernel("tpc_two_float32", tpc_two, float, uint, 1)
