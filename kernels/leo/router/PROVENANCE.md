# Provenance of kernels/leo/router

`router.metal` and `router.h` (`leo_router`) are Leo's variant of MLX's dense tensor-unit matmul for the prefill
router, loaded by `crates/leo-model/src/kernels/prefill_router.rs`, outside the recorded census.

| | |
|---|---|
| upstream | MLX v0.33.0, https://github.com/ml-explore/mlx, commit `e3bfb83227c593f289824ee011d1e13e1f44ceb7`, MIT, Copyright © 2025 Apple Inc. |
| `mlx/backend/metal/kernels/steel/gemm/gemm_nax.h` (`gemm_loop`) | sha256 `8f8d11f3c29e30dbfcaa6799963edd5fb71b81f912c4f3494e294d3002e3d337` |
| `mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused_nax.h` (`gemm`) | sha256 `16964cfc9b20b8c2e3ffd0beac6e7d51b9041c7fa5a5e2efbf6fa0dfea237c41` |

The tile type and the tensor operation (`NAXTile`, `tile_matmad_nax`) are MLX's own (`steel/gemm/nax.h`), taken from the
pinned install by `crates/leo-mlx-sys/build.rs` (`MLX_NAX_HEADER`).

## Changes (modified by Leo)

- The instance follows `steel_gemm_fused_nax_nt_float32_float32_bm64_bn128_bk512_wm2_wn4`, the one MLX runs on an Ultra
  for more rows than columns. The tile sizes are constants, and there is no batch, no added matrix, no order of tiles by
  index and no remainder of K (K is a multiple of 512).
- Both operands are bf16, in memory and in the tensor operation, where MLX multiplies fp32 copies. The sums stay fp32.
- Each output is divided by the router's temperature before the store, where MLX runs a second kernel.
- The alignment of the rows and columns are template arguments instead of function constants.

## Exactness

A product of two bf16 values is exact in fp32, so both forms of the operation add the same terms: 16 x 32 outputs by 16 K
values a step, in the same order of K. That the tensor unit then gives the same fp32 sums for bf16 as for fp32 operands is
not documented; it is measured. `kernels::prefill_router::tests::matches_the_fp32_product` compares the bytes, special
values included.
