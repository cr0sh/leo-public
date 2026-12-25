# Provenance of kernels/leo/prefill_attn

Kernels of the prefill's attention half, outside the recorded census (`crates/leo-model/src/kernels/prefill_attn/`,
`attn.rs`, `round.rs` and `norm.rs`). `helpers.h` is the header of the first two.

## attention.metal, round.metal, helpers.h

`leo_prefill_attention` is oMLX's tensor-unit sparse attention with the RoPE of its queries on the load and the inverse
RoPE and fp8 activation of its output on the store. `leo_prefill_round` is the fp8 activation alone, eight values per
thread. They are derived from two oMLX kernels as the census exported them:

| | |
|---|---|
| upstream | oMLX v0.8.4, commit `bc55984ab090682c2ea90876f5e64afe5cfd67a4` of https://github.com/jundot/omlx (the census texts, `kernels/omlx/PROVENANCE.md`) |
| licence | Apache-2.0 (`kernels/omlx/LICENSE`, oMLX's `LICENSE` verbatim, sha256 `de69b4352c9952cd5f0f4b8cb4584782a07f02c9ba82aeb5d496aa2b7fe5457d`) |

| file in this tree | upstream file | sha256 of the file in this tree |
|---|---|---|
| `kernels/omlx/prefill/omlx_dsv4_sparse_attention_nax.metal` | `omlx/patches/deepseek_v4/sparse_attention_nax.py` (:368) | `6f8e03de2e4749973c75c101ac731326748a54a7fde62cbc23c06c40874d5c1e` |
| `kernels/omlx/prefill/v41_rope_activation.metal` | `omlx/patches/deepseek_v41/activation.py` (:222) | `a6fcdfab88633473b69b29c002a807e1519962a0907e048a7016b0660b270d82` |
| `kernels/omlx/headers/mpp_tensor_ops.h` (the attention's header, included unmodified before `helpers.h`) | `omlx/patches/deepseek_v4/sparse_attention_nax.py` (:368) | `de26ebc9e90ed2ec207e3da812d68651305ba32aaa095cf1cef0124469e5b648` |

### Changes (modified by Leo, as listed)

| part | change |
|---|---|
| inputs and output | `cosv` and `sinv` [L, 32], the angles of the query rows; q is not rotated; the output is token-major [L, H, D] instead of heads-major [H, L, D] |
| Q K^T | each lane's values of q's last 64 dims are rotated as `v41_rope_activation` does, rounded to bf16, once before the tiles; the last four of the 32 steps read them |
| store | each value is rounded to bf16 as before, then rotated back (the last 64 dims), rounded, and round-tripped through fp8 per 32 columns, all as `v41_rope_activation` does with `INVERSE` and `QUANT`; a group's maximum is taken over the four lanes that hold it (xor 1 and 8 instead of xor 1 and 2) |
| `helpers.h` | the rotation, the fp8 scale and the fp8 rounding of `v41_rope_activation` as functions of four values; the two divisions of the rounding, by powers of two, are products with their reciprocals |
| `round.metal` | the rounding of `v41_rope_activation` without its rotation and its template: the shape is read at run time, and the group-major form maps (group, row) to (row, group) by the grid instead of by divisions |
| removed | the template flags `QT` (q is always token-major) and `PLO` (one fp16 part of the softmax weights), with the second part's threadgroup memory |

Everything else is the upstream text: the tiles, the product steps, the reductions and their order, the running
maximum and sum, the sinks.

## norm.metal

`leo_prefill_norm` is Leo's own text. It reproduces the order of MLX's row reduction (`row_reduce_simple` and
`row_reduce_looped`), so that its sums have the same bits:

| | |
|---|---|
| upstream | MLX 0.33.0, commit `e3bfb83227c593f289824ee011d1e13e1f44ceb7` of https://github.com/ml-explore/mlx |
| licence | MIT (Copyright © 2023 Apple Inc.) |
| `mlx/backend/metal/kernels/reduction/reduce_row.h` (`per_thread_row_reduce`, `threadgroup_reduce`) | sha256 `8045c77cb0dde4f97a77ddcdcfad825ccf855928d31369a1dc1832629a63da50` |
| `mlx/backend/metal/reduce.cpp` (`threadgroup_size_from_row_size`) | sha256 `c3100b25f933023932dd47e4446e7cbda90fdda6f243b188564de9a2d79ca498` |

It is built with `kernels/omlx/headers/no_contract.h`, unmodified.

## Exactness

`round.metal` and `norm.metal` are byte for byte what they replace, NaN, infinity, zero and subnormal inputs included
(`kernels::prefill_attn::exact`). So is `attention.metal`, for any key, when q's 448 unrotated dims hold no subnormal. When
they do:

- The RoPE pass wrote all of q and so flushed its subnormals to zero in all 512 dims. The kernel does so only in the 64 it
  rotates; the tensor unit reads the others as they are (`subnormal_queries_are_zero_to_the_old_kernels`). So a score has
  terms that it did not have, each at most 1.2e-38 times the key's magnitude.
- Against keys of ordinary size these terms vanish: beside ordinary terms they are rounded away, and a score of nothing
  else is so small that its exponential is that of 0. The bytes are equal, with subnormals among ordinary values and with
  almost nothing else, against keys up to 448 (`subnormal_terms_vanish_beside_finite_keys`).
- They show against an infinite key, where 0 · inf was NaN, and would against one of about 1e30. The norm excludes both.
- Every key, in the window and compressed, is packed right after an RMS norm over 512 values and RoPE. That bounds it by
  sqrt(512) times the norm's largest weight, plus 1/16 for the packing's rounding, whatever the activations are: the norm
  never gives an infinity, and a NaN is packed as a finite value (`keys_are_bounded_by_the_norm`). With the 1214 checkpoint
  no key is above 138: the largest weights are 5.72 in `kv_norm` (40 layers) and 1.20 in the compressor's norm (4 layers),
  read on 2026-12-23 from the bf16 tensors of its safetensors files.

All three equal what they replace on the recorded chunks of oMLX's prefill
(`prefill::attn::tests::core_and_half_match_omlx_bundle`).
