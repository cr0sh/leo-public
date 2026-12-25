// Window layout, wire formats and kernel parameters shared by the Metal kernels (tpc.metal, and the
// fused kernels' TpAllSum helpers in kernels/fused) and the host (transport.cpp, all_sum.cpp).
// The LL wire format, control words and ring rule come from earlier RDMA experiments; only what the runtime
// uses is kept. The dense format and the second link are Leo's own (TPC_DENSE_MIN).
#ifndef TPC_SHARED_H
#define TPC_SHARED_H

#ifdef __METAL_VERSION__
#define TPC_INLINE inline
#else
#include <stddef.h>
#include <stdint.h>
#define TPC_INLINE static inline
#endif

#define TPC_PAGE 16384u
#define TPC_FRAME 4096u  // RDMA-over-Thunderbolt frame
#define TPC_TG 256u      // threads per threadgroup = 16 B lines per frame
#define TPC_LINE 16u     // wire line {d0, seq, d1, seq}: 8 B of data, a seq word in every 8 B

// ---- windows: one per link (one allocation, one MR on that link's device, one MLX array / MTLBuffer) ----
// Control words (uint index from the window base). Page 0 is GPU-written, page 1 host-written. Link 0's window is
// the one the fused kernels use: their words (0, 16, 17, 32 ..., 48, 4096) never move.
#define TPC_I_POSTED 0u                   // doorbell of the fused producers: seq of the last staged message
#define TPC_I_POISON 16u                  // sticky: seq of the first GPU spin that gave up
#define TPC_I_POISON_WHY 17u              // why (TPC_WHY_*, plus the link << TPC_WHY_LINK_SHIFT), stored before it
#define TPC_I_STATS 32u                   // stats block (TPC_ST_*), relaxed atomics
#define TPC_I_FKCNT 48u                   // fused producer: producers done of the current seq
// TpAllSum: one doorbell line per frame of a message; the messages of one dispatch (consecutive seqs, at most
// TPC_MAX_MSGS) ring disjoint groups of lines, so a later message never stands in for an earlier one.
#define TPC_MAX_MSGS 32u                  // messages (= rows of the payload) one TpAllSum dispatch carries
#define TPC_I_TGDB(seq, frames, f) (64u + 16u * (((seq) - 1u) % TPC_MAX_MSGS * (frames) + (f)))
#define TPC_MAX_TG 240u                   // doorbell lines the control page holds (TPC_MAX_MSGS x frames <= 240)

#define TPC_I_ABORT 4096u                 // host: nonzero = every spin leaves now
// Arrival words (host, page 1, link 1's window): on reaping the recv CQE of seq j the proxy stores j at
// TPC_I_ARR + (j - 1) % nr: what the dense consumer waits for.
#define TPC_I_ARR (4096u + 64u)
#define TPC_OFF_RINGS (2u * TPC_PAGE)     // send ring, then recv ring

#define TPC_WHY_TIMEOUT 1u  // the spin reached its poll bound
#define TPC_WHY_SKEW 3u     // the spin saw a seq ahead of its own (a message was lost)
#define TPC_WHY_LINK_SHIFT 8u  // POISON_WHY = why | link << 8; the poison word holds that link's seq

// ---- the striped path ----
// Each link carries one message format, so its receives have one fixed length (Apple's UC receive takes only a
// message of the length it was posted for): link 0 the LL format (every fused kernel, every TpAllSum below
// TPC_DENSE_MIN rows), link 1 the dense format: the raw row, then one trailer {seq, seq} (8 B on the wire per 8 B of
// data, plus 8 B per message; LL sends 16). A TpAllSum of at least TPC_DENSE_MIN rows on two links sends rows
// 0 .. h - 1 LL on link 0 and rows h .. R - 1 dense on link 1, h = round(R * 2 / 5). Measured on two Macs
// (2026-12-05, docs/kernels.md "TpAllSum on two links"): the split pays from 2 rows, and 2/5 of the rows on link 0
// beat the byte-balanced 1/3 and 1/4 at 24 to 32 rows. Each link numbers its messages with its own seqs; a dense
// consumer waits for the arrival word of its message's slot, then checks the trailer (a lost message would put the
// next one in its slot). With one link: LL on link 0 for every R.
#define TPC_DENSE_MIN 2u
#define TPC_LL_SHARE_NUM 2u
#define TPC_LL_SHARE_DEN 5u
#define TPC_MAX_LINKS 2u

// Rows of a TpAllSum of `msgs` rows that go LL to link 0 (the rest go dense to link 1); msgs when it is not split.
TPC_INLINE unsigned int tpc_split(unsigned int msgs, unsigned int links) {
  if (msgs < TPC_DENSE_MIN || links < 2u) return msgs;
  return (msgs * TPC_LL_SHARE_NUM + TPC_LL_SHARE_DEN / 2u) / TPC_LL_SHARE_DEN;
}

// Stats words (GPU-written into link 0's window; the host reads them).
#define TPC_ST_TIMEOUTS 0       // spinning threads that hit their poll bound
#define TPC_ST_TIMEOUT_FIRST 1  // smallest seq of such a spin (host sets 0xFFFFFFFF)
#define TPC_ST_POLLS_MAX 2      // most polls any single spin needed
#define TPC_ST_ABORTED 3        // threads that left because of the abort word or the poison word
#define TPC_ST_SKEW 4           // threads that saw a seq ahead of theirs
#define TPC_ST_WORDS 8

// TpAllSum's per-dispatch parameters (setBytes). One dispatch carries `msgs` messages, seqs seq .. seq + msgs - 1,
// message k = row k of the payload in the ring slots of its own seq.
struct tpc_params {
  unsigned int seq;       // the dispatch's first all_sum (global counter from 1, in encode order)
  unsigned int lines;     // 16 B lines per message
  unsigned int n;         // elements of one message
  unsigned int maxpolls;  // poll bound of every GPU spin
  unsigned int msgs;      // messages in this dispatch (1 .. TPC_MAX_MSGS)
  unsigned int frames;    // threadgroups (= 4 KiB frames) per message
  unsigned int stride;    // 16 B lines between ring slots
  unsigned int ns, nr;    // send / receive ring slots
};

// The striped kernel's parameters: rows 0 .. h - 1 are link 0's LL messages from seq0, rows h .. msgs - 1 link 1's
// dense messages from seq1 (both links' rings have the geometry below).
struct tpc_dense_params {
  unsigned int seq0, seq1;  // the first seq on link 0 (unused when h == 0) / link 1
  unsigned int h;           // rows on link 0
  unsigned int lines;       // 8 B data words per message (each thread one)
  unsigned int n;           // elements of one message
  unsigned int maxpolls;    // poll bound of every GPU spin
  unsigned int msgs;        // rows in this dispatch (TPC_DENSE_MIN .. TPC_MAX_MSGS)
  unsigned int frames;      // threadgroups per message (both formats: the same doorbell lines)
  unsigned int stride;      // 16 B lines between ring slots
  unsigned int ns, nr;      // send / receive ring slots
};

// Fused kernels (WindowKernel, window_kernel.cpp): the parameters behind the window buffers.
// A dispatch carries `msgs` standard messages (seqs seq .. seq + msgs - 1, message m = row m of a verify block,
// for the fused verify sums); the bound slot is seq's, message m's is `stride` lines further on, modulo the `nslots`-slot ring.
struct tpc_fk_params {
  unsigned int seq;       // this all_sum (the dispatch's first)
  unsigned int maxpolls;  // poll bound of every spin (consume)
  unsigned int ntg;       // producer calls of the dispatch (produce: the last one rings TPC_I_POSTED)
  unsigned int flags;     // unused (0)
  unsigned int msgs;      // messages in the dispatch (1 ... TPC_MAX_MSGS)
  unsigned int stride;    // 16 B lines between ring slots
  unsigned int nslots;    // slots of the bound ring (send ring: produce, receive ring: consume)
};

#ifndef __METAL_VERSION__
// ---- host-only: window layout ----
typedef struct tpc_layout {
  uint32_t nbytes;  // payload bytes of one all_sum
  uint32_t lines;   // ceil(nbytes / 8)
  uint32_t msg;     // LL bytes on the wire = lines * 16 (= receive length: frame counts must match)
  uint32_t raw;     // dense bytes on the wire = lines * 8 + 8 (the row, then the trailer {seq, seq})
  uint32_t frames;  // 4 KiB frames per message
  uint32_t stride;  // bytes between ring slots (msg rounded up to a page)
  uint32_t nr, ns;  // recv / send ring slots
  size_t off_send, off_recv, len;
} tpc_layout;

// Returns 0, or -1 when the layout breaks a limit (frames queued > max_wr, too many threadgroups, more receive slots
// than arrival words).
TPC_INLINE int tpc_layout_make(tpc_layout *l, uint32_t nbytes, uint32_t nr, uint32_t ns, uint32_t max_wr) {
  l->nbytes = nbytes;
  l->lines = (nbytes + 7u) / 8u;
  l->msg = l->lines * TPC_LINE;
  l->raw = l->lines * 8u + 8u;
  l->frames = (l->msg + TPC_FRAME - 1u) / TPC_FRAME;
  l->stride = (l->msg + TPC_PAGE - 1u) / TPC_PAGE * TPC_PAGE;
  l->nr = nr;
  l->ns = ns;
  l->off_send = TPC_OFF_RINGS;
  l->off_recv = l->off_send + (size_t)ns * l->stride;
  l->len = l->off_recv + (size_t)nr * l->stride;
  if (nbytes == 0 || nr < 4 || ns < 4 || nr > 256u) return -1;
  if (l->frames * TPC_MAX_MSGS > TPC_MAX_TG) return -1;
  if ((uint64_t)nr * l->frames > max_wr || (uint64_t)ns * l->frames > max_wr) return -1;
  return 0;
}
// all_sum seq (1-based) always uses these slots: receives are consumed in posting order.
TPC_INLINE size_t tpc_recv_off(const tpc_layout *l, uint32_t seq) {
  return l->off_recv + (size_t)((seq - 1u) % l->nr) * l->stride;
}
TPC_INLINE size_t tpc_send_off(const tpc_layout *l, uint32_t seq) {
  return l->off_send + (size_t)((seq - 1u) % l->ns) * l->stride;
}
#endif

#endif
