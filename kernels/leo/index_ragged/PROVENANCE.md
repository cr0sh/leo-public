# Provenance of kernels/leo/index_ragged

Leo's ragged index scorer (`crates/leo-model/src/kernels/index_ragged.rs`), outside the recorded census. It is
Leo's own code, built on Leo's `kernels/leo/leo_packed_index_nax_cand.{metal,h}` (whose header it includes
unmodified, `include_str!`), and it reproduces the arithmetic of oMLX's `deepseek_v41_packed_index_mma` as the
census exported it:

| | |
|---|---|
| reproduced kernel | `kernels/omlx/deepseek_v41_packed_index_mma.metal`, sha256 `c1e5aef7162342b6b1b5a17e6a29bb38ca78596cff96b74d36ca3685e0120ce8` (the same text as `kernels/omlx/prefill/`), and its header `kernels/omlx/headers/fp4_fp8_decode.h`, sha256 `d8df842decccedd898676dd833e5387e3140effc4d3bd8ca9e771862f0f244ca` |
| upstream | oMLX v0.8.4, commit `bc55984ab090682c2ea90876f5e64afe5cfd67a4` of https://github.com/jundot/omlx (the census texts, `kernels/omlx/PROVENANCE.md`) |
| licence of the reproduced kernel | Apache-2.0 (`kernels/omlx/LICENSE`) |
| base | `kernels/leo/leo_packed_index_nax_cand.metal`, sha256 `616efff3e996d48b9de5a12804c1af87b9e4ae872d730ad83b6ff74ed751d15b`; `.h`, sha256 `3f3ff6be2c3332b4a0152dfa337a6e50bdf6a677eaeee3f02cb14c09751a5801` |

What is kept from the native kernel: the scores' rounding points (`bf16(relu(bf16(dot)) · w)` per head, the head
total rounded to bf16), the 8-head pairwise trees (lane bits xor 2, 4, 16), the cross-tree order (with 32 heads,
(heads 0-7 + 16-23) + (8-15 + 24-31)), and the -inf of invisible (`key_start + key >= (pos + 1) / ratio`), `-1` and
out-of-range keys. The dot products run on the NAX matmul (`matmul2d<16, 32, 16>`, bf16 inputs, f32 accumulation)
in nax_cand's layout; fp4 × fp4 products are exact in f32 and so is a 128-term dot in any order while its scale
groups' partial sums fit f32's 24-bit mantissa (nax_cand's caveat: beyond about 11 binades between a row's scale
groups the native kernel's sum depends on its order too, and this order differs).

| file | derived from | changes |
|---|---|---|
| `index_ragged.h` | nax_cand's epilogue | the meta layout, the stream's key input `leo_ir_keys`, `leo_ir_total` (nax_cand's per-head terms, trees and cross-tree sum as a function), `leo_ir_load_row` (a row's Q fragments in registers) |
| `cand.metal` | `leo_packed_index_nax_cand.metal` | the rows of up to 8 streams in one grid: each row's stream (its key input k0..k7, key count, key offset) and position come from meta, the candidate rows share one stride (the widest, padded with -1); the epilogue is `leo_ir_total` |
| `full.metal` | `leo_packed_index_nax_cand.metal` | full scans: one threadgroup per (stream, key chunk); each group of 64 keys is decoded once into threadgroup memory as bf16 (nax_cand's bit-built values, ldexp for scales outside 2..252) and read by every row of the stream, each simdgroup scoring its rows with the row's Q fragments in registers; columns past the stream's key count up to the output width are written -inf; the simdgroups per threadgroup are read from the dispatch and the key groups per threadgroup from meta, so neither has pipelines of its own |
