# Provenance of kernels/leo/native_proj

Leo's own kernels: the dense projections and the MoE's shared expert of a ragged verify on the tensor unit, and the
kernels that write their activations (`crates/leo-model/src/kernels/dspark_verify/native.rs`), outside the recorded
census. The products use Apple's Metal Performance Primitives (`matmul2d`, `tensor_blockwise`), which are part of the
Metal toolchain and not in this tree. `mix.metal`, `mid.metal` and `merge.metal` are derived from other kernels of this
tree, see below.

| file | what |
|---|---|
| `native_proj.h` | the product loop and the sum over its parts, shared by the kernels below |
| `pack.metal` | act_quant rows as MXFP8 codes and scale bytes |
| `engram_rows.metal` | Engram's decoded rows as MXFP8 codes and scale bytes, act_quant included |
| `sums.metal` | `wq_a` + `wkv`, `wo_b`, and Engram's `wkv` |
| `wqb_rope.metal` | `wq_b` + RoPE |
| `woa.metal` | `wo_a` + act_quant, written as `wo_b`'s operand |
| `shared_up.metal` | the shared expert's `w1` and `w3`, SwiGLU and act_quant, written as `w2`'s operand |
| `shared_down.metal` | the shared expert's `w2`, its sums in fp32 |
| `operand.h` | the store of an operand from act_quant values, shared by the next three |
| `mix.metal` | the end of the attention mix, its act_quant written as the operand of `wq_a` + `wkv` |
| `mid.metal` | `attn_mid`, its act_quant written as the operand of `wq_b` |
| `merge.metal` | the merge of the P·V partials, its act_quant written as the operand of `wo_a` |
| `weights.metal` | the start-up scan of the weights |
| `parts.metal` | the unrounded parts, for the tests only |

Every kernel but `weights.metal` is built with `kernels/fused/headers/decode_wide_mma.h` (sha256
`e79bbdbce009e2a706041af686e2d14db854c8b22c7aca48faa3fc406fb8f08d`), included unmodified (`include_str!`), followed by
`native_proj.h`. From it come `act_scale`, `round_e4m3` and `e4m3_code`, which are oMLX's (`kernels/fused/PROVENANCE.md`).
Two epilogues restate expressions of other kernels, so that the values round alike: `wqb_rope.metal` the pair rotation of
`kernels/fused/dspark/tile_wqb_rope.metal`, `woa.metal` the act_quant of `kernels/fused/dspark/tile_woa.metal`.
`engram_rows.metal` restates the act_quant of `kernels/omlx/v41_fp8_activation.metal` (sha256
`b7d89b1bf77f94ccc40ad22037a41008ccac80445443fdba186ed7a0359ff57f`, oMLX's), then the conversion of `pack.metal`.
`shared_up.metal` restates the clamps, the SwiGLU, the bf16 roundings and the act_quant of the shared expert in
`kernels/omlx/dspark/v41_decode_moe_up_nb_mma_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal` (sha256
`308e797fcdfbc67ed495c8573ec808614259de4046bcae960373e6dfc9e44ffa`, oMLX's, licence below), which the grouped MoE runs as
`shared_up_chunk` of `kernels/leo/moe_grouped/moe_grouped.h`, then `woa.metal`'s store.

The unit tests `sources_are_qualified` pin the sources of `pack.metal`, `sums.metal`, `wqb_rope.metal` and `woa.metal`
(in `native::engram::tests` those of `engram_rows.metal` and `sums.metal`, in `native::query::tests` that of
`sums.metal`, in `native::shared::tests` those of `pack.metal`, `shared_up.metal` and `shared_down.metal`) with
`native_proj.h` and the tile sizes. docs/kernels.md, "Dense projections on the tensor unit", has the exactness and says
what to run before changing the pins. The kernels below multiply nothing on the tensor unit and are not pinned.

## The kernels that write operands

Two of the three are derived from oMLX's kernels as the census exported them under `kernels/omlx/dspark/`:

| | |
|---|---|
| upstream | oMLX v0.8.4, commit `bc55984ab090682c2ea90876f5e64afe5cfd67a4` of https://github.com/jundot/omlx, `omlx/patches/deepseek_v41/decode_layer.py` (the census texts, `kernels/omlx/PROVENANCE.md`) |
| licence | Apache-2.0 (`kernels/omlx/LICENSE`, oMLX's `LICENSE` verbatim, sha256 `de69b4352c9952cd5f0f4b8cb4584782a07f02c9ba82aeb5d496aa2b7fe5457d`) |

The texts they derive from (sha256 of the files in this tree):

| file | sha256 |
|---|---|
| `kernels/omlx/dspark/v41_decode_attn_mid_b.metal` | `ec6ef7e131b1bd9cac3cbeb71408bfcc82f1bf0300331813b30759624cdf810b` |
| `kernels/omlx/dspark/v41_decode_o_merge_bq.metal` | `eaf51b55e67ff366d14a130aa46522ef3f2927fcb677bb06480dd38b1e7e323d` |
| `kernels/fused/dspark/verify_mix_final_parts.metal` | `43501a3749561d885ab04907b2e66efde5e6d72cbcb858f6db9f59d13aba6b0a` |

Changes (modified by Leo, as listed):

| file | derived from | changes |
|---|---|---|
| `mid.metal` | `v41_decode_attn_mid_b` | the output `qrq_all` replaced by the operand `y`, `ys` (`store_operand` of the same value); the number of rows an input |
| `merge.metal` | `v41_decode_o_merge_bq` | the output `oq_all` replaced by the operand `y`, `ys` (`store_operand` of the same value); the number of rows an input |
| `mix.metal` | `verify_mix_final_parts.metal` | the output `xq_all` replaced by the operand `xq`, `xqs` (`store_operand` of the same value); the number of rows an input |

Their headers are `decode_wide_mma.h`, `native_proj.h` and `operand.h`. `operand.h` restates `pack.metal`'s expressions:
an operand has the bytes that `pack.metal` gives for the fp32 output of the kernel it replaces, the padding included
(`mix_writes_the_packs_codes` and the tests after it in `kernels::dspark_verify::native::tests`).
