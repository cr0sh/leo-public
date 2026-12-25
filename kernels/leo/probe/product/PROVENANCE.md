# Product probe kernels

Leo sources for `leo-rank probe batch-ceilings`. Not used in serving.

- `native.h`, `native.metal`: a tensor-unit product (`matmul2d` of Metal Performance Primitives) that reads MXFP8 or bf16
  weights where they lie.
- `pack.metal`, `epilogue.metal`: act_quant into the operands of `native.metal`; the shared expert's SwiGLU and act_quant after a
  product.
- `link.metal`: a copy that orders a chain of calls. `fill.metal`: synthetic weights in the checkpoint's formats.

All of them are Leo's own but for what follows these files:

| source | sha256 | used for |
|---|---|---|
| MLX 0.33.0 `mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_thin_nax.h` | `522427d40a251eb5d4bd5055d255d8eab7aa545ae6b97133027de388174870ba` | `native.metal` with `NEAR`: the order of the loads |
| `kernels/fused/headers/decode_wide_mma.h` | `e79bbdbce009e2a706041af686e2d14db854c8b22c7aca48faa3fc406fb8f08d` | `pack.metal`, `epilogue.metal`: `act_scale`, `round_e4m3`, `act_quant_value` and `e4m3_code`, the header included unchanged |
| `kernels/leo/moe_grouped/moe_grouped.h` | `61f581afe3cb11f32a9248345fcce0db63ad01aa91a17ebfbbfb0aa8f7202475` | `epilogue.metal`: the SwiGLU's formula |

Licences: MLX (https://github.com/ml-explore/mlx) is MIT licensed, the file Copyright © 2026 Apple Inc. For
`moe_grouped.h` see `kernels/leo/moe_grouped/PROVENANCE.md`.

Taken from MLX's `gemm_thin_nax`: threadgroups with the same weight rows are neighbours, the SIMD groups take K in turns of 64
columns with a `threadgroup_barrier(mem_none)` every fourth turn, the activations go through a cooperative tensor, the sums
are fp32. Changed:

- the result is written as computed, in f32, or rounded to bf16 (`T`); MLX always rounds to the operands' type;
- whole tiles only: `pack.metal` adds zero rows, so there is no masking at the edges;
- all SIMD groups' partial sums go through threadgroup memory and are added there; MLX's group 0 keeps its own;
- no `axpby`, no transposed or batched operands.
