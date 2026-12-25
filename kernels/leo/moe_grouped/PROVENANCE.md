# Provenance of kernels/leo/moe_grouped

Leo's expert-grouped routed MoE for the verify block and the batched draft pass
(`crates/leo-model/src/kernels/moe_grouped.rs`), outside the recorded census. It is derived from oMLX's batched decode
MoE kernels, `fused_decode_moe_nb` in `omlx/patches/deepseek_v41/decode_moe.py`, as the census exported them under
`kernels/omlx/dspark/`:

| | |
|---|---|
| upstream file | `omlx/patches/deepseek_v41/decode_moe.py` (1,205 lines): `_UP_NB` / `moe_up_nb` (built at :1086), `_UP_NB_MMA` / `moe_up_nb_mma` (:1096), `_DOWN_R_NB` / `moe_down_routed_nb` (:1089), `_DOWN_S_NB` / `moe_down_shared_nb` (:1094), `_DOWN_S_NB_MMA` / `moe_down_shared_nb_mma` (:1099), `_HEADER` |
| sha256 | `e56c8f5519458a59730d22e0840cbde680652725e073e37dc3dad181e6c3bf2a` |
| oMLX version | v0.8.4, commit `bc55984ab090682c2ea90876f5e64afe5cfd67a4` of https://github.com/jundot/omlx (the file at that commit has the sha256 above) |
| licence | the file carries `SPDX-License-Identifier: MIT`; the oMLX repository is Apache-2.0 (`kernels/omlx/LICENSE`, oMLX's `LICENSE` verbatim, sha256 `de69b4352c9952cd5f0f4b8cb4584782a07f02c9ba82aeb5d496aa2b7fe5457d`) |

The census texts it derives from (sha256 of the files in this tree; the five share one header):

| census file | sha256 |
|---|---|
| `kernels/omlx/dspark/v41_decode_moe_up_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal` | `e3870cd7efc4322321aeb127c0706cfe0259714712bf894de3a113f24ab72cd1` |
| `kernels/omlx/dspark/v41_decode_moe_up_nb_mma_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal` | `308e797fcdfbc67ed495c8573ec808614259de4046bcae960373e6dfc9e44ffa` |
| `kernels/omlx/dspark/v41_decode_moe_down_routed_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal` | `6ed0f847d9f530903734b9920e92feabcf8b1b0dbd84940b2279b7a4ef80dc0a` |
| `kernels/omlx/dspark/v41_decode_moe_down_shared_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal` | `025e71660f100ddd7c7ae5d849cfdb892dd79e56bb04106311b5e7c529b9daea` |
| `kernels/omlx/dspark/v41_decode_moe_down_shared_nb_mma_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal` | `0f6975c69450469cfbd7c0bc1657ded7bbedd8f49ca4899b1e974b8171410ffa` |
| `kernels/omlx/headers/decode_moe_fp4_fp8.h` (the header of all five) | `9d904032e1fec965bf52f052858c0950784bae369dfa8816f9d208a24c892526` |

Every kernel is built with the census `moe_up_nb` header (MXFP4 routed / MXFP8 shared format macros, `fp4_rows`,
`fp8_mma8` / `fp8_mma16`, `topk_select`, `act_quant_value`) followed by `moe_grouped.h`; the census header itself is
included unmodified (`include_str!` of the census file).

## Changes (modified by Leo, as listed)

| file | derived from | changes |
|---|---|---|
| `plan.metal` | `_UP_NB`'s routing prologue; the rest new | one threadgroup of 32 simdgroups: simdgroup b runs `topk_select` and the routing-weight expression once for row b and writes idx / weights for the row's slots (the census recomputes them in every (row, slot) threadgroup); then the routes are counted per expert (threadgroup atomics, prefix sums over the simdgroups) and written sorted by expert, ascending within an expert, and cut into work items of at most `CHU` (up) / `CHD` (down) routes of one expert, with their counts, so the host never syncs; the row count is read from `scores`' shape |
| `moe_grouped.h` | `fp4_rows`, `fp4_decode8`, `_UP_NB`, `_UP_NB_MMA`, `_DOWN_R_NB`, `_DOWN_S_NB`, `_DOWN_S_NB_MMA` | `fp4_decode8_grouped`: `fp4_decode8`'s fp16 bit patterns (the same values) with each half's magnitude and sign bits shifted from the packed word straight into place, 19 integer operations per word instead of 23; `fp4_rows_mnv`: `fp4_rows` for M matrices and NV vectors sharing each weight decode and each step's activation loads, the steps counted at compile time, the per-(matrix, row, vector) arithmetic (lane split, in-step order, group scaling, step order) unchanged, the weights decoded by `fp4_decode8_grouped`; `grouped_up_item` / `grouped_down_item`: `_UP_NB`'s SwiGLU, routing weight, bf16 rounding and act_quant (w1 and w3 in one pass) and `_DOWN_R_NB`'s per-route bf16 rounding on the NV routes of one work item; `shared_up_chunk`: `_UP_NB_MMA`'s shared column (4 row tiles × 2 K-halves, the same helpers, SwiGLU and act_quant) for at most 16 rows of a chunk; `shared_down_chunk`: `_DOWN_S_NB_MMA`'s tile for at most 16 rows of a chunk, written unrounded; `shared_up_rows_chunk`: `_UP_NB`'s shared column (8 simdgroups of 4 rows, `fp8_rows_nb`, the same SwiGLU, bf16 roundings and act_quant) for the rows of a chunk; `shared_down_rows_chunk`: `_DOWN_S_NB`'s `fp8_rows_nb` for the rows of a chunk, written unrounded |
| `up.metal` | `_UP_NB` | one threadgroup per (work item, 32 inter rows): up to 16 rows of the call 32 simdgroups of 1 row, from 17 rows 16 simdgroups of 2 rows; one instantiation per route count of the item |
| `shared_up.metal` | `_UP_NB_MMA` | the shared expert's up on the tiles, one threadgroup column per 16 rows (the last: the remaining rows) |
| `shared_up_rows.metal` | `_UP_NB` | the shared expert's up on the rows kernels' arithmetic, one threadgroup column per `CS` = 2 rows (the last of an odd count: its one row) instead of one column for all rows; the row count is read from `xq`'s shape |
| `down.metal` | `_DOWN_R_NB` | one threadgroup per (64 dim rows, work item), 8 simdgroups of 8 rows, writes each route's bf16-rounded output; the slot sum moves to `combine.metal` |
| `shared_down.metal` | `_DOWN_S_NB_MMA` | the shared expert's down on the tiles, per (8 dim rows, block of 16 rows), unrounded; the addition moves to `combine.metal` |
| `shared_down_rows.metal` | `_DOWN_S_NB` | the shared expert's down on the rows kernels' arithmetic, per (8 dim rows, block of `CS` = 2 rows), unrounded; the addition moves to `combine.metal` (`_DOWN_S_NB`'s output expression is `_DOWN_S_NB_MMA`'s); the row count is read from `hqs`' shape |
| `combine.metal` | `_DOWN_R_NB`'s slot sum and `_DOWN_S_NB_MMA`'s (and `_DOWN_S_NB`'s) output expression | each row's slots summed in slot order, then `bf16(partial + bf16(shared))`; the row count is read from `sd`'s shape |

Not ported: oMLX's Python launcher (re-implemented in `moe_grouped.rs`).

## Exactness

Every (row, slot) dot product keeps `fp4_rows`' arithmetic and every rounding point of the census kernels, and the
`_mma` helpers give a row the same value whatever column tile and block it is in. Which threadgroup computes a row,
how many routes share a weight decode and the dispatch order change nothing in any value. So the grouped path's
output is bitwise the `_mma` tiles' (`moe_up_nb_mma`, `moe_down_routed_nb`, `moe_down_shared_nb_mma`) on any block of
at most 16 rows holding the row, with the same routed experts. Tests (`kernels::moe_grouped::tests`): the reduced
model's dims through the gate (random and identical rows), 64 synthetic experts with chosen routes (all distinct,
every row on the same 6 experts, 5 hot experts, random), at 1-10, 12, 16, 17, 20, 24, 30 and 32 rows, each run twice
(the same bits); the same at 384 experts in the long check. `leo-rank probe moe` byte-compares the two paths on
replayed routes before it times them.

With the shared expert on the rows kernels' arithmetic (`shared_up_rows`, `shared_down_rows`; `MoePath::GroupedRows`,
the batched draft pass) the output is bitwise the rows kernels' (`moe_up_nb`, `moe_down_routed_nb`,
`moe_down_shared_nb`) at any row count: `fp8_rows_nb` gives a vector the single-vector result whatever other vectors
share its call, so a chunk of rows gets the bits of the census call of all rows (and of a 1-row call). Tests
(`kernels::moe_grouped::tests::grouped_rows_matches_rows`, `grouped_rows_matches_rows_chosen_routes`): the draft's
dims (128 experts, top 3) and the reduced dims through the gate, random and identical rows, and chosen routes (every
row on the same 3 experts, 2 hot experts, random) at 1-10, 12, 15, 16, 17, 20, 24, 25, 30, 32 and 40 rows, each
against the rows kernels on the same rows and run twice; and at every count from 1 to 40, on both dims, against one-row
calls of the rows kernels (`grouped_rows_at_every_row_count`).

## Work items and routes per weight pass

An expert with c routes gives ⌈c / 2⌉ up items and ⌈c / 4⌉ down items; every item is one threadgroup row of the
grid, so a heavily shared expert (up to 29 of the 180 routes at 30 rows on decode routes) spreads over many
threadgroups instead of running all its passes in one. The grids are sized for the most items B rows can give;
threadgroups past the count exit. Measured on one Mac (2026-12-05, `probe moe --weights synthetic`, 384 experts at
the per-rank shape, 6 sequences × 5 verify rows, ms per layer): one item per expert group with two routes per pass
(the previous kernel) 1.28; items of 2 routes in `up` and `down` 1.19; down items of 4 routes 1.15; the shared down
and slot sum in their own dispatches, off the critical path, 1.06; down threadgroups of 64 rows and `up` with w1 and
w3 in one pass, 2 rows per simdgroup, 1.03. More routes per up item (3, 4, 6, 8) were slower at every row count: one
instantiation per route count compiles every count into the kernel, and the largest sets its registers. Splitting
the weights' decode from the per-route products (one decode per step, the routes applied in a run-time loop) was 2×
slower.

Then (one Mac, 2026-12-05, the same method, the previous kernel and this one run alternately): the cheaper decode and
one `up` row per simdgroup up to 16 rows took 3.5–4.7 % less at 9–16 rows and 1.4–2.0 % less at 17–32 rows (v6x5
1.03 → 1.01 ms per layer). Prefetching the next step's loads, the row block fastest in the `up` grid, heavy items
first, a decode table, 4 rows per `up` simdgroup and activations staged in threadgroup memory were all slower or
unchanged (`docs/kernels.md`, "Expert-grouped MoE").
