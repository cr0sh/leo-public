# Provenance of kernels/leo/moe_rows

Leo's rows MoE for the verify block's per-slot path (`MoePath::Rows`,
`crates/leo-model/src/kernels/moe_rows.rs`), outside the recorded census. It is derived from oMLX's batched decode MoE
kernels, `fused_decode_moe_nb` in `omlx/patches/deepseek_v41/decode_moe.py`, as the census exported them under
`kernels/omlx/dspark/`:

| | |
|---|---|
| upstream file | `omlx/patches/deepseek_v41/decode_moe.py` (1,205 lines): `_UP_NB` / `moe_up_nb` (built at :1086), `_DOWN_R_NB` / `moe_down_routed_nb` (:1089), `_DOWN_S_NB` / `moe_down_shared_nb` (:1094), `_HEADER` |
| sha256 | `e56c8f5519458a59730d22e0840cbde680652725e073e37dc3dad181e6c3bf2a` |
| oMLX version | v0.8.4, commit `bc55984ab090682c2ea90876f5e64afe5cfd67a4` of https://github.com/jundot/omlx (the file at that commit has the sha256 above) |
| licence | the file carries `SPDX-License-Identifier: MIT`; the oMLX repository is Apache-2.0 (`kernels/omlx/LICENSE`, oMLX's `LICENSE` verbatim, sha256 `de69b4352c9952cd5f0f4b8cb4584782a07f02c9ba82aeb5d496aa2b7fe5457d`) |

The census texts it derives from (sha256 of the files in this tree):

| census file | sha256 |
|---|---|
| `kernels/omlx/dspark/v41_decode_moe_up_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal` | `e3870cd7efc4322321aeb127c0706cfe0259714712bf894de3a113f24ab72cd1` |
| `kernels/omlx/dspark/v41_decode_moe_down_routed_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal` | `6ed0f847d9f530903734b9920e92feabcf8b1b0dbd84940b2279b7a4ef80dc0a` |
| `kernels/omlx/dspark/v41_decode_moe_down_shared_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal` | `025e71660f100ddd7c7ae5d849cfdb892dd79e56bb04106311b5e7c529b9daea` |
| `kernels/omlx/headers/decode_moe_fp4_fp8.h` (the header of all three) | `9d904032e1fec965bf52f052858c0950784bae369dfa8816f9d208a24c892526` |

Both kernels are built with the census `moe_up_nb` header (MXFP4 routed / MXFP8 shared format macros, `fp4_rows`,
`fp8_rows_nb`, `topk_select`, `act_quant_value`) followed by `moe_rows.h`; the census header is included unmodified
(`include_str!` of the census file). The census kernels stay in the tree: `moe_up_nb`, `moe_down_routed_nb` and
`moe_down_shared_nb` are the byte references of this path's tests, and `moe_down_routed_nb` is still the tiles path's.

## Changes (modified by Leo, as listed)

| file | derived from | changes |
|---|---|---|
| `moe_rows.h` | `fp4_decode8`, `fp4_rows` | `fp4_decode8_x`: the fp16 bit pattern of code j (j < 3) built as `((p << (12 - 4 j)) & 0x80008000) \| ((p << (9 - 4 j)) & 0x0E000E00)`, and for j = 3 as `(p & 0x80008000) \| ((p >> 3) & 0x0E000E00)`, instead of shifting the word down and masking sign and magnitude bits apart (`((q & 0x00080008) << 12) \| ((q & 0x00070007) << 9)` with `q = p >> 4j`): the same 32-bit word for every `p` and j (a CPU test runs all 2^32 words), so the same decoded values; `fp4_rows_x`: `fp4_rows` calling `fp4_decode8_x`, the rest unchanged (lane split, in-step order, step order, group scaling) |
| `up.metal` | `_UP_NB` (the census `moe_up_nb` source) | the two `fp4_rows` calls (w1 and w3 of the routed expert) call `fp4_rows_x`; everything else byte for byte (the routing prologue, SwiGLU, routing weight, bf16 roundings, act_quant, the shared expert's `fp8_rows_nb`) |
| `down.metal` | `_DOWN_R_NB` and `_DOWN_S_NB` | the routed down and the shared down in one dispatch: a threadgroup is 4 output rows of a group of up to `G` input rows (`G = min(rows, 5)`, fewer at top-k above 6 so that `G * TOPK + 2` simdgroups fit 1,024 threads); one simdgroup per (row, slot) runs `fp4_rows_x` on the 4 rows and rounds each slot's sum to bf16, as `_DOWN_R_NB`; two more simdgroups split the shared expert's 4 rows (2 rows each, `fp8_rows_nb` over the group's rows, whose per-row, per-vector arithmetic does not depend on the row split or the vector count), rounding the accumulator to bf16; after one barrier each row's slots are summed in slot order from 0.0 and `bf16(total + shared)` is written, as `_DOWN_S_NB`'s `bf16(partial + float(bf16(acc)))`: the f32 partial of `_DOWN_R_NB` is never written or read |

Not ported: oMLX's Python launcher (re-implemented in `moe_rows.rs`).

## Exactness

Every (row, slot) dot product keeps `fp4_rows`' arithmetic and every rounding point of the census kernels; which
threadgroup or simdgroup computes a row, and how the shared expert's rows are split, change no value. Tests
(`kernels::moe_rows::tests`): the decode against the census decode over every 32-bit word; the rows path against the
census rows kernels (`moe_up_nb`, `moe_down_routed_nb`, `moe_down_shared_nb`) bit for bit on up's hq, hqs and idx and on the
output, at the reduced model's dims (1-7, 11 and 32 rows) and the draft's dims (128 experts, top 3; 1, 2, 5, 6, 13 and
32 rows), through the gate and on chosen routes (every row on the same experts, disjoint rows, hot experts).
