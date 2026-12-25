# Provenance of kernels/leo/verify_fold

Leo's folds of the verify block's kernels at 2 to 5 rows (`crates/leo-model/src/kernels/dspark_verify/fold.rs`), outside
the recorded census. The bodies follow decode's one-row folds (`kernels/fused/fold_*.metal`, Leo's); the arithmetic is
that of the verify kernels each fold replaces, most of them oMLX's as the census exported them under
`kernels/omlx/dspark/`:

| | |
|---|---|
| upstream | oMLX v0.8.4, commit `bc55984ab090682c2ea90876f5e64afe5cfd67a4` of https://github.com/jundot/omlx (the census texts, `kernels/omlx/PROVENANCE.md`) |
| licence | Apache-2.0 (`kernels/omlx/LICENSE`, oMLX's `LICENSE` verbatim, sha256 `de69b4352c9952cd5f0f4b8cb4584782a07f02c9ba82aeb5d496aa2b7fe5457d`) |

The texts it derives from (sha256 of the files in this tree):

| file | sha256 |
|---|---|
| `kernels/omlx/dspark/v41_decode_gemv_fp8_nb_m8g32_m8g32.metal` | `59432f4f236a4b228bdb9191d1fd5537a30307dd337fbc7403116365a1d9fa4e` |
| `kernels/omlx/dspark/v41_decode_moe_gate.metal` | `a3c15b4ecbb6c9ecb089167a0efaecab9f454166c9d9e59a65012f6c4aaf3289` |
| `kernels/omlx/dspark/v41_decode_attn_pv_bq.metal` | `c942c96c27b98eebad2d01aeab23fe9ab99a0fef1a901b0df2a3759df4a677f7` |
| `kernels/omlx/dspark/v41_decode_o_merge_bq.metal` | `eaf51b55e67ff366d14a130aa46522ef3f2927fcb677bb06480dd38b1e7e323d` |
| `kernels/omlx/headers/decode_helpers.h` (the header of `pair.metal`, `gate.metal` and `gate_inline.metal`) | `5cc2936f54ab60db37dab9fb550ee772bd0c424327d1c742d26328cb61a5d540` |
| `kernels/omlx/headers/decode_kv.h` (the header of `pv_merge.metal`) | `653befb68bf950e28acfe646343d47f8596545f60ed54b2aa3ef51b03ffe7a82` |
| `kernels/fused/dspark/verify_mix_final_parts.metal` | `db259a6f0d96426aa018e648f7240c9c9369ad3d9fe76a26a5930add5d6de954` |
| `kernels/fused/fold_attn_in_m8g32_m8g32.metal` | `5ec19f0134502a4667aea60656a4486a5fd309d39c5662287e4c8648f200b2c0` |
| `kernels/fused/fold_attn_pv_merge.metal` | `be883e758c4b187f197e48bc31715fccb18e90ca369706cea2b475c44cf58266` |
| `kernels/fused/fold_ffn_gate.metal` | `ce4d3eb82263ce9f0fb2935c50dc26e9a047bd4ca0eedb0c08985a89b2f1f80c` |

The census headers are included unmodified (`include_str!`); `pair.metal`, `gate.metal` and `gate_inline.metal` have
`verify_fold.h` after theirs.

## Changes (modified by Leo, as listed)

| file | derived from | changes |
|---|---|---|
| `verify_fold.h` | `verify_mix_final_parts.metal` | its partial sums and Sinkhorn coefficients of one token row, as functions both mix folds call |
| `pair.metal` | `fold_attn_in`, `gemv_fp8_nb`, `verify_mix_final_parts` | `fold_attn_in` for NR token rows: every matrix threadgroup norms and quantises all rows into threadgroup memory (bf16, which holds act_quant's values exactly); a simdgroup computes one output row for all token rows from one weight read (`fp8_rows_nb` with one matrix row, where `gemv_fp8_nb` takes four); one Sinkhorn threadgroup per token row, in the parts layout; the normed rows are written on request, each 1024-element chunk by one threadgroup |
| `pv_merge.metal` | `fold_attn_pv_merge`, `attn_pv_bq`, `o_merge_bq` | `fold_attn_pv_merge` with one grid layer per query and the bq kernels' inputs: the eight-column meta and the window, index, pooled, score and RoPE offsets of each query |
| `gate.metal` | `fold_ffn_gate`, `moe_gate`, `verify_mix_final_parts` | `fold_ffn_gate` for NR token rows: one weight read for all rows, one Sinkhorn threadgroup per row, scores and xq in `moe_gate`'s layout, act_quant's groups dealt out over the matrix threadgroups |
| `gate_inline.metal` | `gate.metal` | for 4 and 5 rows, whose normed values do not fit threadgroup memory together: nothing is kept there, each lane makes the normed values of its dots, and of its act_quant groups, from the mixed row, the norm weight and the row's inverse root mean square where it needs them |

## Exactness

Every rounding point and summation order of the replaced kernels is kept: the lane split and step order of each GEMV,
the four-part sum of the gate, the 64-key MMA tiles, the merge in block order. Which threadgroup computes a row, which
lane makes a normed value and how often, how many rows share a weight read and how many blocks a threadgroup holds change
no value. Tests
(`kernels::dspark_verify::fold::tests`): every output of each fold against the replaced kernels, bit for bit, at every
row count that takes it, on random and edge rows, and each row's bits whatever the other rows; the verify block against its
references (`dspark::verify::tests::verify_matches_reference`, `verify_tiles_at_r3_r4`) and against the batched verify,
which keeps the separate kernels from three rows.
