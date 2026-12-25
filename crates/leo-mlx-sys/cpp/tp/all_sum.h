// TpAllSum: the 2-rank all_sum of a decode partial as an MLX primitive on the GPU stream.
#pragma once

#include "mlx/array.h"
#include "mlx/utils.h"

namespace tpc {

// x + (the peer's x of the same all_sum), same shape and dtype (bfloat16, float16 or float32;
// x.nbytes must be 1 ... TPC_MAX_MSGS times the context's nbytes: that many rows, each sent as one
// message with its own seq, all in one dispatch: LL messages on link 0 below TPC_DENSE_MIN rows or with one link,
// else the first rows LL on link 0 and the others dense on link 1, tpc_shared.h). Lazy: the hand-off happens when the graph is
// evaluated, in encode order. Both ranks must evaluate the same sequence of all_sums.
// x must be row-contiguous when evaluated (a fresh kernel output is; eval throws otherwise):
// a contiguous() node would cost a graph node per sum for nothing.
mlx::core::array all_sum(const mlx::core::array& x, mlx::core::StreamOrDevice s = {});

// Host-only test (no peer, no transport): the kernel against scratch windows with the first seq, the ring
// offsets (`slots` slots of `stride` bytes each), the messages (rows of x) and the poll bound given; the peer's
// lines (LL) or rows and arrival words (dense) are what the test wrote into the receive slots and control pages.
// The rows are split as the transport with `links` links splits them (tpc_split): link 0's LL messages in `window`
// from `seq`, link 1's dense messages in `window1` from `seq1` (one link or a short all_sum: LL in `window` only).
mlx::core::array all_sum_unit(const mlx::core::array& x, const mlx::core::array& window,
                              const mlx::core::array& window1, uint32_t seq, uint32_t seq1, int64_t send_off,
                              int64_t recv_off, uint32_t maxpolls, uint32_t msgs, uint32_t slots, uint32_t stride,
                              uint32_t links);

// tpc_split (tpc_shared.h): the rows of a `msgs`-row all_sum that go to link 0 with `links` links.
uint32_t split(uint32_t msgs, uint32_t links);

// Load the metallib and build the pipeline states (so the first all_sum does not compile inside
// a graph evaluation while the peer already spins).
void warm_kernels();

}  // namespace tpc
