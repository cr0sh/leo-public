# Provenance of kernels/leo/index_int8

Leo's index scorer of the prefill with its dot products in int8 (`crates/leo-model/src/kernels/prefill_attn/index_int8.rs`),
outside the recorded census. `keys.metal` and `queries.metal` are Leo's own. `scores.metal` and `scores.h` are ported:

| | |
|---|---|
| ported kernel | `kernels/omlx/prefill/omlx_glm_dsa_indexer_scores_nax.metal`, sha256 `dcc7ec6f7515482570c67717412734bd4a3f742740919042277978b9d432e7f7`, with its header `kernels/omlx/headers/mpp_tensor_ops.h`, sha256 `de26ebc9e90ed2ec207e3da812d68651305ba32aaa095cf1cef0124469e5b648` |
| upstream | oMLX v0.8.4, commit `bc55984ab090682c2ea90876f5e64afe5cfd67a4` of https://github.com/jundot/omlx, `omlx/patches/glm_moe_dsa/indexer_nax.py` (line 188) |
| licence | Apache-2.0 (`kernels/omlx/LICENSE`) |

## Changes (modified by Leo)

- The template arguments are gone: bf16 queries and keys, bf16 output, every score rounded, 2 x 2 simdgroups to a
  threadgroup. So is the separate count of visible keys: the caller passes only those.
- The multiply loop is a function of the operand and accumulator types (`index_dots` in `scores.h`), so its cooperative
  tensors live only while it runs. With bf16 and fp32 it is the upstream loop.
- New inputs: each query and key vector in int8 with its scale. Per head a simdgroup (32 rows x 32 keys) checks that none of
  its scales is 0 and then multiplies in int8, sums in int32 and multiplies each sum by the two scales. Otherwise
  it multiplies the bf16 vectors.
- What follows a dot product is shared by both paths and unchanged: rounding to bf16, relu, the head weight in fp32,
  rounding, the sum in head order, the last rounding, -inf for a key that is not visible.

## The guard

A vector of 128 values fits when each is m · 2^e with a whole number m, |m| <= 127, and one e from -60 to 50. e is the
largest such exponent, at most 50, so a vector of zeros has e = 50. `keys.metal` and `queries.metal` write m and the scale
2^e, or zeros and the scale 0 for a vector that does not fit. NaN, infinities and subnormals other than 0 never fit. All
tests are on integers (the codes and scale bytes of a key, the bits of a bf16 value), so no compiler mode can remove them.

Index queries and keys are 4-bit values with a power-of-two scale for each 32 of them. They fit unless the four scales of a
vector are far apart. Such a vector sends its 32 rows of that head, or its 32 keys, to the bf16 path.

## Exactness

For two vectors that fit, m · 2^e and n · 2^f, every partial sum of their products in any order is a multiple of 2^(e+f)
and at most 128 · 127² = 2,064,512 < 2^21 times it. fp32 has 24 bits, and 2^(e+f) is between 2^-120 and 2^100, so the bf16
path's fp32 sum never rounds, overflows or leaves the normal range. The int32 sum is the same number of units, it converts to
fp32 exactly, and so is its product with the scales. A sum of zero is +0 or -0 in the bf16 path and +0 here; the
relu and the head sum, which starts from +0, give the same bits for both.

A pair with a vector outside the guard runs the bf16 path on the same bf16 values as the upstream kernel.

`kernels::prefill_attn::index_int8::tests` compares the prepared vectors with the guard's definition in Rust and the scores
bit for bit with the upstream kernel.
