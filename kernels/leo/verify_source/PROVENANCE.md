# Provenance of kernels/leo/verify_source

The compressor and index-key kernels of a one-stream verify's kv-source layers, loaded by
`crates/leo-model/src/kernels/dspark_verify/source.rs` for `crates/leo-model/src/dspark/verify/index.rs`, outside the
recorded census. They replace chains of MLX primitives and census kernels and keep every rounding point and summation
order of the chain. The norm and the rotation are those of `kernels/leo/draft_stage/draft_stage.h`, which is included
unmodified before `verify_source.h`.

| derived from | sha256 | what is kept |
|---|---|---|
| MLX 0.33.0 `mlx/backend/metal/kernels/gemv.h` | `a5ad17270da72cbac75c643bd828f4a013551b95bdf3919d4fe5d57bfb0ae696` | `GEMVKernel` for one row: a lane's four values of each 128 in order, fused into its sum, then the halving shuffles |
| MLX 0.33.0 `mlx/backend/metal/matmul.cpp` | `31ac40a335977b7107f39f28dca4b1b41f4ec552b274bb12c364e017ed160383` | nothing copied: the kernel's shape (one simdgroup, 4 values per lane) for a one-row product |
| MLX 0.33.0 `mlx/ops.cpp` | `e2143ee21ca1a6f38a33c5b8f35abc8156ff605b579c63fdeb4858b50923073c` | the steps of a softmax over an axis that is not the last: max, subtract, exp, sum, divide |
| MLX 0.33.0 `mlx/backend/metal/reduce.cpp` | `c3100b25f933023932dd47e4446e7cbda90fdda6f243b188564de9a2d79ca498` | nothing copied: `strided_reduce_small` gives each of the two rows a thread of its own |
| MLX 0.33.0 `mlx/backend/metal/kernels/reduction/reduce_col.h` | `47d47a9a8b52e3dfd15b195f40cdb3623583e00f5ac11378cdc0a7fe49fe17cf` | `col_reduce_small`: each row's total from 0, then row 1's combined into row 0's |
| MLX 0.33.0 `mlx/backend/metal/kernels/reduction/ops.h` | `78d06730fc9564a73944e7f1fe3897d25c8789b28a939bf418e1968db311da41` | `Max`: NaN if either value is, else row 1's only if it is the larger |
| MLX 0.33.0 `mlx/backend/metal/kernels/unary_ops.h` | `a0c07cf52aa5c35fa865b8f057727fc2518cffc695ba2a49b44366218bbc7681` | `Exp`: `metal::precise::exp` |
| `kernels/omlx/v41_pack_kv_exact.metal` | `3935839c298a18c6ba31f5c224bd8fae010d2212dcdf3ffa3b5d367d654471b1` | the 4-bit scales (e4m3 and powers of two), their bytes and floors, the codes and the row layout |
| `kernels/omlx/v41_rope_activation.metal` | `a6fcdfab88633473b69b29c002a807e1519962a0907e048a7016b0660b270d82` | the rotation expression and its bf16 rounding (in `draft_stage.h`) |

MLX (https://github.com/ml-explore/mlx) is MIT licensed, Copyright © 2023 Apple Inc. The oMLX files' provenance and
licence are in `kernels/omlx/PROVENANCE.md` and `kernels/omlx/LICENSE`; the norm's MLX sources in
`kernels/leo/draft_stage/PROVENANCE.md`.

## Changes (modified by Leo)

| file | one dispatch for | layout |
|---|---|---|
| `row.metal` | the softmax over a group's two gates, times the values, their sum, cast to bf16 (not at ratio 1); the norm; RoPE; the 4-bit pack in groups of 16 | one simdgroup per group, 4 values per lane and step; the first row of the first group may come from the pending rows |
| `key.metal` | `wk` on the latent, the norm, RoPE, the 4-bit pack in groups of 32 | one threadgroup of 32 simdgroups per key: each takes 4 weight rows, the first one then finishes the key |
| `proj.metal` | the compressor's projections of all rows, kv and gate, with the cast of the rows to f32 | one simdgroup per weight row, 2, 4 or 8 token rows (`CB`) from one read of the bf16 weights; the row count is read at run time, and slots past the last row sum it again, unwritten |

## Exactness

- **Contraction.** MLX's GEMV and the census rotation multiply and add in one expression, which the compiler fuses, and so
  they do here. Everywhere else the products and sums are dispatches of their own, so contraction is off.
- **Weights.** A bf16 weight has the value of its f32 copy, so the sums on either are the same.
- **Zeros.** MLX starts each row's total from 0, so two negative zeros sum to +0.
- **Pooled row.** It is rounded to bf16 before the norm, and the key before its norm, as the separate dispatches store
  them.
- **Largest magnitude.** The pack's maximum runs over a lane's four values first, then over the lanes, where the census
  kernel holds one value per lane. The bytes are the same, also for groups that mix numbers with NaNs.

`kernels::dspark_verify::source::tests` compares each kernel with its chain byte for byte, on random rows and on zeros of
either sign, subnormal, huge and infinite values and NaNs. The f32 values that the bf16 and 4-bit outputs would hide are
compared as well: the pool (over 2^24 gate differences down to -110, and on special values; the same comparison fails for a
pool that fuses its last product), the GEMV sums, the norm's sum and inverse.
`dspark::verify::index::source_tests` compares whole blocks, their rollbacks and the blocks after them on the reduced
model's weights with the separate dispatches.
