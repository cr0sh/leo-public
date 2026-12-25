# Provenance of kernels/leo/prefill_turn

The turn between two half-layers of the prefill on the four residual streams, outside the recorded census
(`crates/leo-model/src/kernels/prefill_attn/turn.rs`). The kernels are derived from oMLX's, as the census exported them:

| | |
|---|---|
| upstream | oMLX v0.8.4, commit `bc55984ab090682c2ea90876f5e64afe5cfd67a4` of https://github.com/jundot/omlx (the census texts, `kernels/omlx/PROVENANCE.md`) |
| licence | Apache-2.0 (`kernels/omlx/LICENSE`, oMLX's `LICENSE` verbatim, sha256 `de69b4352c9952cd5f0f4b8cb4584782a07f02c9ba82aeb5d496aa2b7fe5457d`) |

| census file | sha256 |
|---|---|
| `kernels/omlx/prefill/deepseek_v41_hc_post.metal` | `8abe0f93608c5a8314c56826122c23af33a1d285b83b703b98dcb2ffb5cb04b7` |
| `kernels/omlx/prefill/deepseek_v41_hc_pre_norm.metal` | `86423c834ac33817dd8b8a41664bbbc89809021552377b2e86a9fe098590acce` |
| `kernels/omlx/prefill/deepseek_v41_hc_projection_tiled.metal` | `a1fc47574a36e6552d4e25ee605aaec49d831261a7db982c50a0a348499c23a8` |
| `kernels/omlx/v41_fp8_activation.metal` | `b7d89b1bf77f94ccc40ad22037a41008ccac80445443fdba186ed7a0359ff57f` |

## Changes (modified by Leo, as listed)

| file | derived from | changes |
|---|---|---|
| `turn.h` | `hc_pre_norm`, `v41_fp8_activation` and the header `no_contract.h` | the reduction of the squares to a row's scale as a function; the fp8 round trip as a function of a SIMD group's values, its two divisions, by powers of two, written as products with the reciprocals |
| `project.metal` | `hc_post`, `hc_pre_norm`, `hc_projection_tiled` | `hc_projection_tiled` with `hc_post`'s values computed (and stored) in place of its loads, 64 values of a row at a time through threadgroup memory; four SIMD groups per 8 rows in place of 16 per 16, each running four of the 16 stripes, with a set of accumulators for each; `hc_pre_norm`'s weighted sum of the four streams taken from the values rounded to bf16, and stored |
| `norm.metal` | `hc_pre_norm`, `v41_fp8_activation` | `hc_pre_norm` from that stored sum on; the fp8 round trip of its result in the same pass, and the result itself only where asked for |

## Exactness

Every rounding to bf16, every explicit `fma` and the order of every sum are those of the census kernels: the four
products of a stream and of the pre mix, the 256 chains of squares and their two `simd_sum`, and the 16 stripes of the
projection and their serial sum. Contraction is off, as in `hc_post` and `hc_pre_norm`; `hc_projection_tiled` has no
product and sum of one expression that it could fuse. Tests: `kernels::prefill_attn::turn::tests` (bytes equal to the
census kernels one after another, on random and special values and on the recorded prefill of the reduced model).
