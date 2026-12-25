# Provenance of kernels/leo/draft_stage

The fused kernels of a one-stream draft, loaded by `crates/leo-model/src/kernels/draft_stage.rs` for
`crates/leo-model/src/dspark/draft/batch.rs`, outside the recorded census. The verify takes two of them: `taps.metal` for
every block and `last.metal` for a one-stream block. They replace chains of MLX primitives and census kernels and keep
every rounding point and summation order of the chain.

| derived from | sha256 | what is kept |
|---|---|---|
| MLX 0.33.0 `mlx/backend/metal/kernels/reduction/reduce_row.h` | `8045c77cb0dde4f97a77ddcdcfad825ccf855928d31369a1dc1832629a63da50` | `row_reduce_looped` / `row_reduce_simple`: the order within a thread, the simdgroup sums, the sum of those |
| MLX 0.33.0 `mlx/backend/metal/kernels/reduction/reduce_col.h` | `47d47a9a8b52e3dfd15b195f40cdb3623583e00f5ac11378cdc0a7fe49fe17cf` | `col_reduce_small`: a sum over the hyper-connection streams in their order, from 0 |
| MLX 0.33.0 `mlx/backend/metal/reduce.cpp` | `c3100b25f933023932dd47e4446e7cbda90fdda6f243b188564de9a2d79ca498` | `threadgroup_size_from_row_size`: 32, 320 and 1,024 threads for 512, 1,280 and 5,120 values |
| MLX 0.33.0 `mlx/backend/metal/kernels/softmax.h`, `softmax.cpp` | `cb233fe42a7358f5f658c9a1ef52cd2ee9dd3786ddfad01793a976d58f4d4051`, `388e5e1a882b25b7ba0f7c09463ea1a8ae207f13599a8f5f4fc0e8da4121d569` | `softmax_single_row` and its threadgroup size |
| MLX 0.33.0 `mlx/fast.cpp`, `mlx/backend/metal/matmul.cpp` | `859ea8300036dfff939682dfc97db84b4a145f5def4717094ce871c297d55e6d`, `31ac40a335977b7107f39f28dca4b1b41f4ec552b274bb12c364e017ed160383` | nothing copied: the steps of the unfused SDPA, and the operand strides that choose its two products |
| MLX 0.33.0 `mlx/backend/metal/kernels/gemv.h`, `mlx/backend/metal/matmul.cpp` | `a5ad17270da72cbac75c643bd828f4a013551b95bdf3919d4fe5d57bfb0ae696`, the sha256 above | `GEMVKernel` as `gemv_axbpy` instantiates it for one bf16 row against 1,024 rows of 4,096 values: 32 lanes of 4 products added in turn in f32, then shuffles down 16, 8, 4, 2, 1 |
| the same `gemv.h` and `matmul.cpp` | the sha256s above | `GemvWide` as `gemv_wide_config` instantiates it for 2 to 5 bf16 rows: 32 lanes, blocks of 8 `float4` dots summed on their own, then shuffles down 16, 8, 4, 2, 1 |
| MLX 0.33.0 `mlx/backend/metal/kernels/fp_quantized.h`, `mlx/backend/metal/quantized.cpp` | `16642787cc56ab70c603159f1844f477f8926beb95cecf00228413c5ccbfe32a`, `930c85e85e14ca21e4be8d60ea5914248f02fd69ce2cb69568a5144bcd670d81` | `fp_qmv_wide_impl` for MXFP8 and 2 or 3 rows: 16 lanes, each adding its scale groups' terms in turn, then shuffles down 8, 4, 2, 1 |
| `kernels/omlx/prefill/v41_mxfp8_gemv_rows.metal` | `4b512dfdf727fee03fb197fc3b893dd309a962177dbb66126add0f922f528e69` | the same sums for 4 and 5 rows |
| `kernels/omlx/v41_rope_activation.metal` | `a6fcdfab88633473b69b29c002a807e1519962a0907e048a7016b0660b270d82` | the rotation expression and its bf16 rounding |
| `kernels/omlx/v41_fp8_activation.metal` | `b7d89b1bf77f94ccc40ad22037a41008ccac80445443fdba186ed7a0359ff57f` | the act-quant's scale, grid step and rounding |
| `kernels/omlx/v41_bf16_head_fp32_output.metal` | `af186735e3b791b27de3093021affe4a1fc338583b7a6edbe0bf02325b7fecab` | a row's 16 lanes of `float4` dots and their shuffled sum |
| `kernels/omlx/v41_decode_woa.metal` with `kernels/omlx/headers/decode_helpers.h` | `ce7c3efe61de955e28fd842b4c0ff34b060909b60cf2dee5df3b9a2e52d49523`, `5cc2936f54ab60db37dab9fb550ee772bd0c424327d1c742d26328cb61a5d540` | the FP8 decode, the threadgroup's 8 simdgroups of 4 rows and the act-quant of their 32 outputs; not its sum (8 products per lane and scale, then `simd_sum`) |

MLX (https://github.com/ml-explore/mlx) is MIT licensed, Copyright © 2023 Apple Inc. The oMLX files' provenance and
licence are in `kernels/omlx/PROVENANCE.md` and `kernels/omlx/LICENSE`.

## Changes (modified by Leo)

| file | one dispatch for | layout |
|---|---|---|
| `norm.metal` | cast, square, sum, times 1 / W, plus eps, rsqrt, times x, times weight, cast; act-quant | one threadgroup per row, of MLX's thread count |
| `kv.metal` | the same for a key row, then RoPE, act-quant, the append to the ring and the cast to f32 | one simdgroup per row, ring rows and block rows in one grid; the ring's rows from its shape |
| `rope_q.metal` | RoPE, cast to f32, the SDPA's scale | 8 values per thread |
| `probs.metal` | the append behind the sink, softmax, NaN to 0, the slice behind the sink | MLX's threadgroup per row; the rows and keys from the scores' shape |
| `rope_o.metal` | transpose, cast to bf16, inverse RoPE, act-quant | 8 values per thread |
| `woa.metal` | the grouped einsum of one row, on weights in MXFP8; act-quant | one threadgroup per act-quant group of 32 outputs |
| `woa_rows.metal` | the same for 2 to 5 rows; act-quant | as `woa.metal`; a weight is decoded once for all rows |
| `pair.metal` | `wq_a` and `wkv` of a stage's 2 to 5 rows | one simdgroup per output row: the second half of its lanes takes every second scale group of the first half and hands over its term |
| `last.metal` | the streams times their weights, their sum, cast to bf16; the norm of `norm.metal` without the act-quant; cast to f32 | one threadgroup per row, of MLX's thread count |
| `markov.metal` | the gather of the embedding row, the head kernel for one query, plus the logits | the head kernel's: 16 lanes per output |
| `taps.metal` | per tap layer the bf16 sum over the streams and its product with 1 / HC; the join of the three | one value per thread |

`confidence.metal` replaces no chain: the checkpoint's confidence head on the mix of `last.metal` (bf16) and the Markov
embedding row, one f32 dot product per row. oMLX computes it as an MLX matmul, so the last bits differ. `width.metal` is
Leo's own: the rule of `crates/leo-model/src/dspark/survival.rs`.

## Exactness

- **Contraction.** Where MLX runs a multiply and an add as two dispatches, contraction is off, so the product is rounded
  first. The rotation and the head's dot are single expressions of census kernels, and stay as the compiler takes them
  there.
- **Mean.** MLX multiplies the sum by the value of 1 / W in the array's type; it does not divide by W. A bf16 sum rounds
  to bf16 at every step.
- **Products.** MLX chooses its matmul path from the operands' strides. At one row per head it packs both left operands
  itself, so the kernels write them packed. With more rows the probabilities keep the sink's place before each row;
  packed rows would run as another product.
- **Zeros.** The act-quant keeps the sign of a zero, as the census kernel does. `woa.metal`'s would drop the sign of a
  negative zero, but none reaches it: a zero sum is +0, since every lane starts at +0, here and in MLX's gemv, and a
  nonzero one is too large for bf16 to round it to a zero (next point).
- **`wo_a` in MXFP8.** `load::woa_mxfp8` compares every value of the copy with the bf16 weights bit for bit, the sign of
  zeros included, and refuses a mismatch at load. In a group of scale byte s every weight is a multiple of 2^(s − 136),
  and every act-quantized input one of 2^−31 (its group's scale is at least 2^−22). Both have at most 4 significant
  bits. From s = 41 on, products and sums are therefore multiples of 2^−126, so a nonzero one is never subnormal: the
  products are exact in f32, only the order of the additions decides a sum, and no sum becomes a zero in bf16. Up to
  s = 246 the kernel's factor 256 · 2^(s − 127) is finite. Groups of s = 114 to 119 hold weights of at most
  1.75, so a product could overflow only for an input above 2^127.
- **`wq_a` and `wkv` at 2 to 5 rows.** A scale group's term is its scale times its dots. The scale is a power of two, so
  the term is the same whether the scale or the decode's constant 2^8 comes first, as long as 256 times the scale is
  finite and the scale is not the subnormal 2^−127: scale bytes 1 to 246. The draft's load refuses others
  (`check_pair_scales`). In the served 1214 snapshot all six tensors have bytes 116 to 120. The kernel reads the f32
  act-quant that the mix writes, not the act-quant kernel's bf16: the two differ in the sign of a zero only, which no
  sum from +0 keeps.
- **The weights checked.** The test draft's `wo_a` is the 1017 snapshot's, bit for bit; the served 1214 snapshot's
  differs. Both were put through MLX's encoding and back on the CPU, three tensors of 1,048,576 groups each: every value
  returns with its bits, 416 negative zeros in the 1017 snapshot and 483 in the 1214 one included, and every group has
  s = 114 to 119. The kernel itself is compared with MLX's einsum on the test draft's weights.

`kernels::draft_stage::tests` compares each kernel with its chain bit for bit, on random rows and on zeros of either
sign, subnormal squares, large values, saturated act-quant groups and ties of the fp8 grid. The act-quant or the
rounding to bf16 would hide a last-bit difference in the norm's f32 sum and inverse, in `wo_a`'s f32 sums at one row and
in those of `wq_a` and `wkv`, so these are compared as well. For `wo_a` at 2 to 5 rows MLX has no f32 product with these
sums here (`mlx-patches/0003-fp32-matmul.patch`), so the bf16 sums are compared over 2 million outputs. Kernels that add
in another order must differ in the same tests.
`dspark::draft::batch::tests::one_stream` compares `wq_a` and `wkv` from the mix's rows, stages, whole drafts and the
verify's taps on the test draft's weights with the separate calls.
