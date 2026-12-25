# Provenance of kernels/leo/draft_head

`head_rows.metal` (`leo_head_rows`) is Leo's multi-row variant of oMLX's vocabulary projection kernel, loaded by
`crates/leo-model/src/kernels/dspark_draft.rs` (`DraftKernels::head_rows`) for the batched draft pass's head and
Markov head (`crates/leo-model/src/dspark/draft/batch.rs`), and by `crates/leo-model/src/head.rs`
(`half_logits_rows`, RW = 2, calls of at most 24 rows) for target head calls of 8 or more rows (verify blocks,
batched decode of 8 sequences), outside the recorded census. Where a launch qualified for the tensor unit, the head of
verifies and drafts of two or more streams with 9 or more rows runs on `kernels/leo/native_head/` instead.

| | |
|---|---|
| upstream file | `omlx/patches/deepseek_v41/head.py` (66 lines): `_SOURCE`, built as `v41_bf16_head_fp32_output` (:37) |
| sha256 | `5945eb9e74415e70d829117eb93c3e41c2aefb1a3f1e68c7e882f5ab65f7eb0b` |
| oMLX version | v0.8.4, commit `bc55984ab090682c2ea90876f5e64afe5cfd67a4` of https://github.com/jundot/omlx (the file at that commit has the sha256 above) |
| licence | the file carries `SPDX-License-Identifier: MIT`; the oMLX repository is Apache-2.0 (`kernels/omlx/LICENSE`, oMLX's `LICENSE` verbatim) |
| census text | `kernels/omlx/v41_bf16_head_fp32_output.metal`, sha256 `af186735e3b791b27de3093021affe4a1fc338583b7a6edbe0bf02325b7fecab` |

## Changes (modified by Leo)

- Each 16-lane group computes `RW` consecutive weight rows (a template argument) instead of one: per step it loads
  the `RW` weight float4s and each query's float4 once and forms all `RW x NQ` dot products, so a query load serves
  `RW` rows. The grid is `N / RW` groups of 16 lanes (`N % RW == 0`).
- The weight and query float4s are read with one vector load each (the same values as the census kernel's four
  scalar loads).
- The accumulators are `sum[RW][NQ]`; the shuffle-down reduction and the write run over both indices.

## Exactness

Per (row, query) the arithmetic is the census kernel's: lane `l` of the row's group sums `dot(a, b)` over
`k = 4 l, 4 l + 64, ...` in order, then the same shuffle-down tree over the 16 lanes; which group computes a row and
how many rows or queries share a thread change no value. `kernels::dspark_draft::tests::head_rows_kernel_matches_head`
compares every output bit for bit with the census kernel's one-query calls at RW = 1, 2, 4, 8 and NQ = 1 to 40, on
the head's width (5120) and the Markov head's (256).

## Measured (one Mac, 2026-12-05, `head_rows_timing`, [64640, 5120] bf16, best of 7)

| rows | census kernel, calls of at most 16 rows | RW = 1 | RW = 2 | RW = 4 |
|---|---|---|---|---|
| 10 (one call) | 1.66 ms | 1.52 | 0.94 | 1.27 |
| 15 (one call) | 1.37 | 1.42 | 1.09 | 1.57 |
| 30 (2 x 15) | 2.55 | 2.55 | 1.96 | 3.00 |
| 40 (2 x 20) | 3.65 | 3.52 | 2.43 | 5.50 |

One call of 30 or 40 rows was slower at every `RW` (30 rows, RW = 2: 4.18 ms): past about 20 queries the accumulators
cost occupancy faster than the shared loads save. A variant in which the two halves of a simdgroup take the same rows
and split the queries (the weight loads coinciding) was slower at every size and is not kept. The 30-row head stays
at about 2.3x the time one pass over the weights takes (0.67 ms per call at 5 rows): with fp32 products in this
order, the dot products themselves bound it.

The target head's calls (2026-12-12, one Mac, the same weight shape, two weight copies alternating, a chain of 4
calls, median of 10, ms per call): census kernel 0.77 / 0.95 / 1.13 / 1.35 at 8 / 12 / 14 / 16 rows against RW = 2
0.70 / 0.83 / 0.91 / 0.98; one RW = 2 call of 17 / 18 / 21 / 24 rows 1.01 / 1.07 / 1.22 / 1.40 (the census kernel
then needs two calls: 2.0 / 2.0 / 2.0 / 2.1 as the sum of its 16-row call and the rest, measured apart), two calls of
15 / 16 rows at 30 / 32 rows 1.86 / 1.94 (census, summed alike, 2.5 / 2.7); below 8 rows the two are within 2 %; RW = 1 and RW = 4 were slower from 8 rows, one call of 30 rows 4.1.
