# Provenance of kernels/leo/moe_nax

Leo's own adapted kernels, outside the recorded census (`kernels/fused/`, `kernels/omlx/`). The source is oMLX's
tensor-unit sorted `gather_qmm`, `omlx/patches/m5_gather_qmm_nax.py`, from oMLX v0.8.4:

| | |
|---|---|
| upstream file | `omlx/patches/m5_gather_qmm_nax.py` (2,173 lines) |
| sha256 | `a5ca8e9fdffd3a586554c648c4b6cb49e51a244c05e985ecbe112370f235b557` |
| oMLX version | v0.8.4 |
| oMLX commit | `bc55984ab090682c2ea90876f5e64afe5cfd67a4` (tag v0.8.4) of https://github.com/jundot/omlx: the file at that commit has the sha256 above (`curl -Ls https://raw.githubusercontent.com/jundot/omlx/bc55984ab090682c2ea90876f5e64afe5cfd67a4/omlx/patches/m5_gather_qmm_nax.py \| shasum -a 256`); it is also byte-identical at the ancestor `0d0e8896b1914ddeafc16852bc60d95911c91c4f` |
| MLX | 0.33.0 (the headers the kernels are built on: `steel/gemm/nax.h`, `fp4.h`, `fp8.h`, flattened by `crates/leo-mlx-sys/build.rs`; MIT, Copyright © 2023 Apple Inc., licence text in `crates/leo-mlx-sys/cpp/omlx/quant_matmul/MLX_LICENSE.txt`) |
| licence | Apache-2.0 (`SPDX-License-Identifier: Apache-2.0` in the file; oMLX's `LICENSE`, copied verbatim here as `LICENSE`, sha256 `de69b4352c9952cd5f0f4b8cb4584782a07f02c9ba82aeb5d496aa2b7fe5457d`, the same file as `crates/leo-mlx-sys/cpp/omlx/quant_matmul/LICENSE`) |

The files hold the Metal text of the module's string constants. Apache-2.0 section 4(b): these files were modified
by Leo, as listed.

| file | upstream | changes |
|---|---|---|
| `tile_scan.h` | `_SCAN_HEADER` | verbatim (leading newline dropped) |
| `tile_scan.metal` | `_SCAN_SOURCE` | verbatim (leading newline dropped) |
| `gqmm.h` | `_MM_HEADER` | `AffineQ` removed (Leo's experts are MXFP4); `ActArgs` and the activation epilogue `store_act` (`_ACT_HEADER`) replaced by `store_split`, which rounds the paired gate and up accumulators to T exactly as `store_act` does and stores them to two outputs instead of applying an activation (for any even number of 16-column fragments per row block); `gather_seg` / `gather_db` take the up output `yu` in place of `ActArgs` and call `store_split` (EPI > 0 now means the split store); `gather_staged` added: `gather_db`'s tiles, weight tiles and tensor operations on MLX 0.33.0's staged split (`fp_qmm_t_nax_staged_impl` in `fp_quantized_nax.h`: each simdgroup 16 rows by 64 columns, the next K step's activations read ahead into registers), with the same products in the same K order, so its bytes are `gather_db`'s, and in a tile of at most BM / 2 rows each simdgroup takes 16 rows by 32 columns; `Fp4Q::dq` (one code through MLX's `fp4_e2m1`) replaced by `decode8`, which shifts the codes of a packed word straight into fp16 patterns (the shifts of `kernels/leo/moe_rows/moe_rows.h`) and gives the same values for e8m0 scale bytes 1 to 240, `P` holding the scale times 2^14; `TileLoader` reads four packed words per load, and its 3-bit branch is removed; comments updated to match |
| `gate_up.metal` | `_ACT_SOURCE_TMPL` with `_FP_SPLIT_INIT` (the `fp_oai_map` kernel: split gate/up FP4 operands, row-mapped activations) | the instantiation fixed to `Fp4Q<GS>`, EPI 4, MAP and SPLIT; `ActArgs` replaced by the `yu` output; SCHED 2 runs `gather_staged` |
| `down.metal` | `_FP_SOURCE` (`_MM_SOURCE_TMPL`) | Python format escapes removed; SCHED 2 runs `gather_staged` |
| `LICENSE` | oMLX's `LICENSE` | verbatim |

Not ported: the Python launcher and plan (re-implemented in `crates/leo-mlx/src/moe_nax.rs`; `Plan::pick` is Leo's
own rule, measured at DeepSeek-V4.1's shapes, docs/kernels.md), the affine kernels, the SwiGLU / clamped / SwiGLU-OAI epilogues (EPI
1-3), the canary self-tests (replaced by byte comparisons against MLX's `gather_qmm(sorted_indices = true)` in
`crates/leo-mlx/tests/moe_nax.rs` and `crates/leo-mlx/examples/moe_nax_bench.rs`).
