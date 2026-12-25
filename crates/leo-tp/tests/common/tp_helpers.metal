// ---- fused TpAllSum helpers ----
#pragma METAL internals : enable
namespace leo_fk {
constexpr constant metal::thread_scope scope_system = static_cast<metal::thread_scope>(3);
}
struct tpc_fk_params { uint seq; uint maxpolls; uint ntg; uint flags; uint msgs; uint stride; uint nslots; };
typedef volatile coherent(system) device uint* leo_cptr;
typedef volatile coherent(system) device uint4* leo_lptr;
static inline void leo_fence() {
  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, leo_fk::scope_system);
}
static inline bool leo_dead(leo_cptr ctl) { return ctl[4096u] != 0u || ctl[16u] != 0u; }
static inline void leo_count(device atomic_uint* st, uint id) {
  atomic_fetch_add_explicit(&st[32u + id], 1u, memory_order_relaxed);
}
static inline void leo_poison(leo_cptr ctl, uint seq, uint why) {
  ctl[17u] = why;
  leo_fence();
  ctl[16u] = seq;
  leo_fence();
}
static inline bool leo_ahead(uint v, uint seq) { return v > seq && v - seq < 0x40000000u; }
// Message m's slot (seq p.seq + m) from the bound slot of p.seq: `stride` lines on, modulo the ring.
static inline leo_lptr leo_msg_slot(leo_lptr slot, constant tpc_fk_params& p, uint m) {
  if (m == 0u) return slot;
  return (p.seq - 1u) % p.nslots + m < p.nslots ? slot + m * p.stride : slot - (p.nslots - m) * p.stride;
}
// Producer: line g of message m (seq p.seq + m) of this rank's dispatch; the producer call that completes the
// count (all messages' calls) rings the doorbell with the dispatch's last seq. Called by one thread per producer
// call, after its data is final.
static inline void leo_fk_produce_m(leo_cptr ctl, device atomic_uint* at, leo_lptr tx, constant tpc_fk_params& p,
                                     uint m, uint g, uint d0, uint d1) {
  const uint seq = p.seq + m;
  leo_msg_slot(tx, p, m)[g] = uint4(d0, seq, d1, seq);
  leo_fence();
  const uint prev = atomic_fetch_add_explicit(&at[48u], 1u, memory_order_relaxed);
  if (prev + 1u == p.ntg) {
    atomic_store_explicit(&at[48u], 0u, memory_order_relaxed);
    leo_fence();
    ctl[0u] = p.seq + p.msgs - 1u;
    leo_fence();
  }
}
static inline void leo_fk_produce(leo_cptr ctl, device atomic_uint* at, leo_lptr tx, constant tpc_fk_params& p,
                                   uint g, uint d0, uint d1) {
  leo_fk_produce_m(ctl, at, tx, p, 0u, g, d0, d1);
}
// Consumer: TpAllSum's bounded spin on line g of message m's receive slot; false = no data (the poll bound, the
// abort word, the poison word or a seq ahead of ours: the host's check() raises).
static inline bool leo_fk_wait_m(leo_cptr ctl, device atomic_uint* st, leo_lptr rx0, constant tpc_fk_params& p,
                                  uint m, uint g, thread uint4& v) {
  const uint seq = p.seq + m;
  const leo_lptr rx = leo_msg_slot(rx0, p, m);
  v = uint4(0u);
  if (leo_dead(ctl)) {
    leo_count(st, 3u);
    return false;
  }
  uint polls = 0u;
  bool ok = false;
  while (1) {
    leo_fence();
    v = rx[g];
    if (v.y == seq && v.w == seq) {
      ok = true;
      break;
    }
    if (v.y == v.w && leo_ahead(v.y, seq)) {
      leo_count(st, 4u);
      leo_poison(ctl, seq, 3u);
      break;
    }
    if (++polls >= p.maxpolls) {
      leo_count(st, 0u);
      atomic_fetch_min_explicit(&st[32u + 1u], seq, memory_order_relaxed);
      leo_poison(ctl, seq, 1u);
      break;
    }
    if ((polls & 1023u) == 0u && leo_dead(ctl)) {
      leo_count(st, 3u);
      break;
    }
  }
  atomic_fetch_max_explicit(&st[32u + 2u], polls, memory_order_relaxed);
  return ok;
}
static inline bool leo_fk_wait(leo_cptr ctl, device atomic_uint* st, leo_lptr rx, constant tpc_fk_params& p,
                                uint g, thread uint4& v) {
  return leo_fk_wait_m(ctl, st, rx, p, 0u, g, v);
}
// bf16 elements [base, base + n) of a threadgroup array, indexed by the global element (hc_post_value's `sub`)
struct leo_tg_view {
  threadgroup const bfloat16_t* p;
  uint base;
  bfloat16_t operator[](uint d) const { return p[d - base]; }
};
// ---- end fused TpAllSum helpers ----
