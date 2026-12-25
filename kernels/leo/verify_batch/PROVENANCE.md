# Provenance of kernels/leo/verify_batch

The kernels of the kv-source and index-source layers of a verify of several streams, loaded by
`crates/leo-model/src/kernels/dspark_verify/source_batch.rs` for `crates/leo-model/src/dspark/verify/index.rs` and
`batch.rs`, outside the recorded census. They are Leo's own code. The first three run the one-stream kernels of
`kernels/leo/verify_source/` on the rows of up to eight streams: `draft_stage.h` and `verify_source.h` are included
unmodified before `verify_batch.h`, so the sums, the roundings and their order are those that
`kernels/leo/verify_source/PROVENANCE.md` traces to MLX and oMLX.

| derived from | sha256 | what is kept |
|---|---|---|
| `kernels/leo/verify_source/proj.metal` | `6ba7e707d961f599dc0fec381bad4542b01e73f9b03f29a06a59334b4cfd98fc` | one simdgroup per weight row, `CB` token rows from one read of it |
| `kernels/leo/verify_source/row.metal` | `8007a907ec4c5e2034976475ab17fe4968e56ede26dc49766412a7ca1b74511f` | the pool, the norm, RoPE and the pack of a group, one simdgroup each |
| `kernels/leo/verify_source/key.metal` | `519dfb057d830ec809b85e9b83f7adf0e830f1e45bebe121ededa3cdf469c4aa` | one threadgroup of 32 simdgroups per key |
| `kernels/leo/verify_source/verify_source.h` | `313b225f9bc96852479606d2484ef5d77e77c75f221ca593b83e7e3ec5fb92e1` | included |
| `kernels/leo/draft_stage/draft_stage.h` | `255477e6021f768dcd5c336873fd491a7a53c365a047983e373ee88efd27b498` | included |
| `kernels/omlx/deepseek_v41_tile_topk.metal` | `b72d8b115513911c1ab7df15fdc18f1f3d2133012c13fd5a501ed6e2f54d7e5c` | a block's largest score, and the rule that gives the newest visible key's block +inf |

oMLX (https://github.com/jundot/omlx) is Apache-2.0 licensed; the oMLX files' provenance and licence are in
`kernels/omlx/PROVENANCE.md` and `kernels/omlx/LICENSE`.

## Changes (modified by Leo)

| file | one dispatch for | against its source |
|---|---|---|
| `verify_batch.h` | | the streams' missing rows in `meta`, and their copy |
| `project.metal` | the projections of every stream's rows, and the join of each stream's pending row with them | each row goes to the place `meta` gives it: per stream the pending row, then its rows. The weight row's simdgroup copies the pending rows' values |
| `row.metal` | the latents and packed compressed rows of the groups that the streams complete, and the join of each stream's missing rows with its new ones | a group's rows are adjacent (the pending row is among the projections already), and `meta` gives the first one and the packed row's place; further simdgroups copy the rows that a stream's next buffer misses |
| `key.metal` | the same for the index keys | `meta` gives the packed key's place; further threadgroups copy the missing keys, a simdgroup each |
| `gather.metal` | the compressed rows that every stream's rows select, joined, and their indices | Leo's: MLX's `take` per stream, the validity of each id, the padding and the joins |
| `blocks.metal` | the maxima of the candidate blocks | the tile top-k's first step on rows at positions of their own, without its sort: `deepseek_v41_index_select` selects among the maxima |
| `expand.metal` | the key ids of the selected blocks | Leo's |

No count of rows, streams or keys is a template constant.

## Exactness

- **Selection.** The tile top-k sorts blocks by value, then by the lower id, merges the tiles' winners, and the caller
  replaces the blocks without a finite score by -1 and sorts the ids. `deepseek_v41_index_select` of the maxima gives the
  same ids in the same order: the best `count` with ties to the lower position, ascending, after a -1 for each that is
  -inf. It has no tiles, so nothing is merged at any width. Both take -0 and +0 as equal.
- **Streams of different widths.** The scores of a narrower stream are -inf past its own keys, and so are its maxima. They
  are never selected before its own blocks, whose ids are therefore the last ones of a row.
- **Copies** are of bytes, or of f32 values without arithmetic.

`kernels::dspark_verify::source_batch::tests` compares each kernel with what it replaces, stream by stream and byte for
byte. `dspark::verify::index::batch_tests` compares consecutive blocks of several streams, with rollbacks between them,
with each stream's own.
