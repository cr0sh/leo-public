# Provenance of kernels/leo/swiglu

`swiglu.metal` (`leo_swiglu_fp8`) is Leo's wide variant of oMLX's SwiGLU activation kernel, loaded by
`crates/leo-model/src/kernels/prefill_ffn.rs` (`PrefillFfnKernels::swiglu`) for the prefill's routed and shared
experts, outside the recorded census.

| | |
|---|---|
| upstream file | `omlx/patches/deepseek_v41/activation.py`: `v41_swiglu_fp8_activation` (:112), `v41_rope_activation` (:222) |
| oMLX version | v0.8.4, commit `bc55984ab090682c2ea90876f5e64afe5cfd67a4` of https://github.com/jundot/omlx |
| licence | Apache-2.0 (`kernels/omlx/LICENSE`, oMLX's `LICENSE` verbatim) |
| census texts | `kernels/omlx/prefill/v41_swiglu_fp8_activation.metal`, sha256 `bc40822ecabd39a16812fa13889219c0ea77ea3ed82e26df06dbadd88a7c9013`; `kernels/omlx/prefill/v41_rope_activation.metal`, sha256 `a6fcdfab88633473b69b29c002a807e1519962a0907e048a7016b0660b270d82` |

## Changes (modified by Leo)

- A thread computes eight consecutive values instead of one, and the largest magnitude of a group of 32 comes from four
  adjacent lanes (`simd_shuffle_xor` by 1 and 2) instead of `simd_max` over 32: the layout of `v41_rope_activation`.
  The grid is an eighth of the elements, always a multiple of four lanes, so the bounds checks are gone.
- The maxima use `metal::precise::max`, which gives the other operand for a NaN, as `simd_max` does. The plain `max` of
  a kernel compiled from source is the fast one, whose result for a NaN is undefined.
- The route weight is read once per thread: its eight values lie in one row.

The expression of each value is the census kernel's, statement by statement. Both kernels are compiled from source by
MLX in the same safe math mode, and no statement has a multiply next to an add that could be fused.

## Exactness

The maximum does not depend on the order of its operands, so every group has the census kernel's scale and every value
its bits. `kernels::prefill_ffn::tests::wide_swiglu_*` compare the outputs byte for byte.
