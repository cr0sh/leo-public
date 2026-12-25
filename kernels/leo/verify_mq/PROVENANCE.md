# Provenance of kernels/leo/verify_mq

Leo's multi-query verify attention (`crates/leo-model/src/kernels/verify_mq.rs`), outside the recorded census. It is
derived from oMLX's verify-block attention kernels (`v41_decode_attn_scores_bq`, `v41_decode_attn_pv_bq`,
`v41_decode_o_merge_bq`) as the census exported them under `kernels/omlx/dspark/`:

| | |
|---|---|
| upstream | oMLX v0.8.4, commit `bc55984ab090682c2ea90876f5e64afe5cfd67a4` of https://github.com/jundot/omlx (the census texts, `kernels/omlx/PROVENANCE.md`) |
| licence | Apache-2.0 (`kernels/omlx/LICENSE`, oMLX's `LICENSE` verbatim, sha256 `de69b4352c9952cd5f0f4b8cb4584782a07f02c9ba82aeb5d496aa2b7fe5457d`) |

The census texts it derives from (sha256 of the files in this tree):

| census file | sha256 |
|---|---|
| `kernels/omlx/dspark/v41_decode_attn_scores_bq.metal` | `ad87fb2415828fb513a1db525332ad9cd611557f637c27be7f13a8205301fc66` |
| `kernels/omlx/dspark/v41_decode_attn_pv_bq.metal` | `c942c96c27b98eebad2d01aeab23fe9ab99a0fef1a901b0df2a3759df4a677f7` |
| `kernels/omlx/dspark/v41_decode_o_merge_bq.metal` | `eaf51b55e67ff366d14a130aa46522ef3f2927fcb677bb06480dd38b1e7e323d` |
| `kernels/omlx/headers/decode_kv.h` (the header of `attn_scores_bq` and `attn_pv_bq`) | `653befb68bf950e28acfe646343d47f8596545f60ed54b2aa3ef51b03ffe7a82` |
| `kernels/omlx/headers/decode_helpers.h` (the header of `o_merge_bq`) | `5cc2936f54ab60db37dab9fb550ee772bd0c424327d1c742d26328cb61a5d540` |

Both kernels are built with the census `attn_scores_bq` header, included unmodified (`include_str!` of the census
file): the KV decode (`read_kv_run`). The merge is the census `o_merge_bq` itself, called on `pv.metal`'s output.

## Changes (modified by Leo, as listed)

| file | derived from | changes |
|---|---|---|
| `scores.metal` | `attn_scores_bq` | one threadgroup per (key block, query) for all heads (256 threads: 8 simdgroups, one per 8-key tile) in place of one per (8-head group, key block, query) (1024 threads: key tile × D-quarter): each simdgroup decodes its keys' quarter once and runs the census's 16 MMA steps for every 8-head group in turn, q staged one D-quarter at a time; the quarter partials summed in the census's order in registers; a ragged batch's inputs: each query's stream picks its window block from 8 inputs and its window starts at a meta row offset (the window indices are 0 .. window - 1, so the `wi` input is dropped); the pooled rows and indices are the batch's joined part; meta has 10 columns (cmax, nbmax, stream, window base) |
| `pv.metal` | `attn_pv_bq` | one threadgroup per (two 8-head groups, key block, query) in place of one per (8-head group, key block, query): each simdgroup decodes its V fragment once per tile and runs the census's MMAs for both head groups in turn; the same ragged inputs as `scores.metal`; PV and DEN in the census layout for `o_merge_bq` |

Not ported: oMLX's Python launcher (re-implemented in `verify_mq.rs`).

## Exactness

Every rounding point and summation order of the census kernels is kept: each (key, head) score is the same chain of
MMA steps on the same fragment positions, the quarter partials are summed in the same order, p and DEN_b are
computed by the same lanes and `simd_sum`, each P·V element is the same chain of MMAs over the 8 key tiles, and the
merge is `o_merge_bq`. So a query's S, BMAX and output are bit for bit the census kernels' on its stream alone,
whatever the other streams of the batch. Tests (`kernels::verify_mq::tests`): B = 2, 3, 6 and 8 streams of 1-6 rows
(up to 32), window-only, per-token and block compressed parts (pooled arrays of 0, 1, 511, 512 and 1000+ rows, index
counts under and at 512, unset and out-of-range indices) against `attn_scores_bq` and
`VerifyAttnKernels::window_attention` per stream; and batch independence (other stream orders and neighbours).
