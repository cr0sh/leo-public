# Kernels of the prefill path

The prefill census is the prefill half of the kernel census (`docs/kernels.md` has the decode half, the file formats
and how the census was recorded). It records every kernel of the reference runtime's prefill (its pipelined prefill,
scenario `ref`) on the reduced model, rank 1:

- `kernels/omlx/prefill/<key>.metal`, `.h`: each kernel's text, verbatim, as the census captured it (an
  `mx.fast.metal_kernel`: body in `.metal`, header in `.h`). A header that several of oMLX's kernels share, decode's
  included, is stored once in `kernels/omlx/headers/`; the manifest's `header` names it. A kernel that the decode
  census also has gets its own copy of the body here. The table below marks it "same text as decode's `<key>`": the
  `sha256` values in `kernels/manifest.json` and `kernels/manifest-prefill.json` are equal.
- `kernels/manifest-prefill.json`: every kernel and every call, in the format of `kernels/manifest.json`
  (`parts.prefill`).
- the `census:` blocks of this file, generated from that run; the prose and the host-decision list around them are
  hand-written and reference oMLX v0.8.4 and the reference runtime's package (`ref:`, as in `docs/kernels.md`).

Abbreviations: `LG` = `omlx:patches/deepseek_v41/language.py`, `K` = `omlx:patches/deepseek_v41/kernels.py`,
`PA` = `omlx:patches/deepseek_v41/packed_attention.py`, `Q` = `omlx:patches/deepseek_v41/quantization.py`,
`SW` = `omlx:patches/deepseek_v4/switch_layers.py`, `ST` = `omlx:patches/deepseek_v41/storage.py`,
`EN` = `omlx:patches/deepseek_v41/engram.py`; the reference runtime's prefill (`ref:prefill.py`) adds the Engram
carry, the pipelined prefill schedule and the split selection (sections at the end). The "role" column says what each
kernel does in the prefill.

**Rule for new kernels: no template value may follow the length of a chunk, of a prompt or of what is cached.** Metal
compiles a kernel again for every new value, before the first token, and decoding streams wait too: five variants of one
kernel cost a served cold prompt some 60 ms (docs/ops.md, "Pipelines at load"). Prompts end with a chunk of any length, so
such a value is new on most requests; a benchmark that repeats 8,192 rows does not show it. Instead:

- read the count at run time, from `<input>_shape` or from a parameter input of 8 values or more, or size the grid
  exactly and drop the guard;
- or let the value take one of a few forms (a block size, a tile, whole or cut) and build every one at the server's
  load: `served::prefill` lists the lengths they are built from;
- for a census kernel whose source must stay as it is: pass a bound above every length, if the source reads the value
  only as a bound (`index::rope_template`).

An input of fewer than 8 values is bound as another type, so it is another pipeline, and MLX's own operations change
kernels with the shape. `prefill::pipelines` (tests) fails with the kernel's name and the length when a prefill selects a
pipeline that the load did not build. docs/kernels.md, "Pipelines built at load", has the method and the forms.

The recording ran on one Mac (about 65 s wall and about 22 GiB MLX peak, see "Replay and its compare rule"), then
replayed every recorded call from the written files and the manifest entries alone and compared each written output
bit for bit. A difference, an unmapped primitive, a kernel with no role, a `CustomKernel` count that differs from the
recorded `metal_kernel` calls, or a difference between the sequential and pipelined prefill failed the run.

### Replay and its compare rule

Before replaying, the census ran each call's kernel twice on the recorded inputs, with the output buffers initialised
to 0 and to 1 (or, for a kernel with an `init_value`, to that value twice). An output that keeps the initial value in
both runs is `unwritten` (not compared; none found). Every other output must be bit-equal between the two runs, or
the run fails (the kernel writes it partially or nondeterministically), and is then compared bit for bit with the
recorded output. One kernel is the exception: `deepseek_v41_radix_topk` writes its `ids` in atomic order (the caller,
`K._radix_index_topk` / `ref._radix_nax64`, sorts them afterwards: `K:1194`), so its output is **unordered**: it is
listed in the manifest's `unordered_outputs` and compared as int32 rows sorted along the last axis (the two runs, and
recorded against replayed), bit for bit after sorting. Leo's radix-selection test must compare the same way. A second
exception is `deepseek_v4_mxfp4_block_builder_*` (oMLX's MoE block list below 1024 routes): it writes one
`[first route, expert, rows]` entry per block at a slot an atomic counter hands out and leaves the slots past
`block_count` unwritten (the native block kernels read the first `block_count` entries in any order), so its
`block_meta` is a **block list**: `BLOCK_LISTS` in the census, `"block_list": true` in the manifest, compared as its
first `block_count` entries sorted by first route. Totals of the committed run: 15,662 outputs exact, 32 unordered,
40 block lists, 0 unwritten; a radix kernel mutated to write 7 for every id failed all 30 radix calls of an earlier run.

Measured (2026-12-01, reduced model `tp2-random`, rank 1, one Mac, under the GPU test lock): about 65 s wall; MLX
peak per scenario stock 21.96 GiB, ref 22.05 GiB, ref-pipeline 17.36 GiB, primer 16.98 GiB, the short scenarios
13.5-13.8 GiB, longtail 20.56 GiB. The four original scenarios' entries were unchanged by adding the short ones, and
every earlier kernel, scenario and call entry was unchanged by adding `longtail`: the calls only gained `at` items of
`longtail` steps.

### Manifest fields (`kernels/manifest-prefill.json`, `parts.prefill`)

The kernel and call entries are in the format of `kernels/manifest.json` (`docs/kernels.md`); an output of a call may
also have `"unordered": true` (radix ids), `"block_list": true` (the block builder's `block_meta`) or `"unwritten": true`
(none now), and a call `"evaluated": false` when it was left lazy at the end of a chunk (in this run: the SwiGLU kernel
inside each `grouped_expert` of `rows5` / `rows3` / `tail1` / `longtail` c1-c3, 40 per chunk: the native primitive runs it, so the kernel node's own
output is never evaluated and not replayed; its arguments are recorded). Beyond the decode part's fields, `parts.prefill` holds:

| field | content |
|---|---|
| `provenance`, `rank`, `seed`, `chunk_rows`, `prompt_tokens` | MLX, oMLX, libmlx sha256 and model config as in decode; rank 1; the prompt seed; 4096; `{"long": 8193, "primer": 2048, "short": 160, "rows5": 6, "rows3": 4, "repeat1": 12, "repeat2": 12, "tail1": 7, "longtail": 4107}` |
| `unordered_outputs` | `{"deepseek_v41_radix_topk": ["ids"]}` |
| `kernels`, `calls` | kernel keys of this part; the deduplicated calls (`at` = `<step>:<stage>`, the steps being `<scenario>.c<k>`) |

## What is recorded

Random prompt of 2·4096 + 1 token ids; the rows prefilled are `ids[:-1]`, so **two chunks of 4096 rows**
(`ref.prefill_step()` = 4096). Each scenario starts from an empty cache:

| scenario | level | driven as | recorded |
|---|---|---|---|
| `stock` | fused decode block (no prefill hook) | per chunk `lm(chunk, cache=cache)`, then `mx.eval` of the cache state, as mlx-lm's loop does | calls + replay; the numerics the unfused decode references check |
| `ref` | pipelined prefill | per chunk inside `ref.prompt_chunk` (Engram carry stash + `engram_carry`); `Indexer.select` goes through `ref.indexer_select` (split selection as rank 1, NAX scorer `nax64`) | calls + replay |
| `ref-pipeline` | pipelined prefill | `ref.prefill_chunks(lm, cache, [c0, c1])` (the pipelined schedule) | call signatures only; they must equal `ref`'s as a multiset, and every cache slot must equal `ref`'s bit for bit |
| `primer` | pipelined prefill | 2,048 random ids → one chunk of 2,047 rows, `ref.prefill_chunks(lm, cache, [chunk])` (as the primer references were recorded) | calls + replay |
| `short` | pipelined prefill | 160 random ids → one chunk of 159 rows, as `primer` | calls + replay |
| `rows5`, `rows3` | pipelined prefill | 6 / 4 random ids → one chunk of 5 / 3 rows, as `primer` | calls + replay |
| `repeat1`, `repeat2` | pipelined prefill | 12 ids: one random id repeated / two alternating → one chunk of 11 rows, as `primer` | calls + replay |
| `tail1` | pipelined prefill | 7 random ids → chunks of 5 rows and 1 row, `ref.prefill_chunks` | calls + replay |
| `longtail` | pipelined prefill | 4,107 random ids → chunks of 4096, 5, 4 and 1 rows, `ref.prefill_chunks` | calls + replay |

Why these chunks:
- Chunk 0 (4096 rows, `start == 0`) covers the scan/tile selection on layers whose visible keys (`(start + rows) /
  ratio`) are below `K._RADIX_MIN_KEYS` = 4096 (layers 2, 8, 14), the radix selection divided by the split selection on layer 20
  (ratio 1, 4096 keys), and the candidate layers split at L/2.
- Chunk 1 is the only way to exercise `start > 0`: the window concatenation (`old_len` = 128), the compressor
  remainder, cache growth, index keys appended to a longer slot, and the radix selection on the ratio-2 layers (4096
  visible keys). Leo's prefill stages need these for prompts longer than one chunk.
- The `primer` scenario is the primer's case, which the two-chunk run does not reproduce: a 2,048-token prompt prefills
  2,047 rows, **one chunk of 2,047 rows at `start == 0`**, driven by `ref.prefill_chunks` with that one
  chunk (as the primer references were recorded: `long_ctx.prefill` calls `prefill_chunks`). There the
  visible keys never reach 4096, so **no radix selection runs**: layers 2, 8, 14 take the tile scan (NAX scorer,
  replicated), layer 20 takes the tile scan with candidate blocks (`tile_topk` with `BLOCK = 8`, `FORCE = true`), and
  the split selection gathers only on the candidate layers 24, 28, 32 and 36 (4 `all_gather`s of `[1024, 512]`). 80 `sum_ranks` of
  `[1, 2047, 5120]`, 938 recorded calls. A chunk of 2,047 rows is a short chunk, not a multiple of the group sizes;
  Leo's primer-prompt prefill must handle that shape.
- The short scenarios cover the shapes a short prompt or a short last chunk takes, where oMLX picks
  other kernels: `short` (159 rows, 954 routes < 1024) runs the MoE's native mxfp4 block kernels (the block builder,
  `mxfp4_gather_qmm_pair_concat_blocks`, `v41_paired_swiglu_fp8_activation`, `mxfp4_gather_qmm_blocks`); `rows5` and
  `rows3` (5 and 3 rows) run the MoE's decode-sized `grouped_expert` path, the Engram's row-by-row
  `mxfp8_gemv_each`, and at 5 rows `mxfp8_gemv`'s 4/5-row kernel for every dense MXFP8 projection (attention and shared
  expert; also the attention's short-chunk kernels); `repeat1` / `repeat2` (11 rows of a period-1 / period-2 prompt)
  give Engram tuples that dedupe to 4 and 5 rows, which `wkv` projects with `mxfp8_gemv`'s 4/5-row kernel. `tail1` is a prompt whose last chunk has one row
  (e.g. 4,098 tokens: 4,096 + 1 rows): the reference's pipelined prefill runs every chunk through its `_layers`, the generic
  block path, never `decode_fused`, so a 1-row chunk takes `grouped_expert` at 1 row, `mxfp8_gemv`'s one-row kernel for
  the dense MXFP8 projections with K >= 4096 and at most 8192 outputs, and the Engram's plain `wkv` (its 25,600 outputs
  are past the one-row kernel's limit). (oMLX's sequential loop would run a 1-row chunk as a decode step.)
- `longtail` is a prompt whose short chunks come after a full one (4,107 tokens: 4,096 + 5 + 4 + 1
  rows), as a long prompt's last chunks do. The short scenarios above all start at 0, where no layer sees 512 window +
  selected slots, so none of them reaches `fused_attention.fused_mma_attention`. Here every compressed layer does at
  5, 4 and 1 rows (fewer than 16 rows, so NAX returns `None`): `deepseek_v41_decode_rows_f32` + `deepseek_v41_fused_attention`
  on the ratio-2 layers 2-19 at 5 and 4 rows, and `deepseek_v41_decode_gather_f32` + `deepseek_v41_fused_attention_gathered`
  on the ratio-2 layers at 1 row and on the ratio-1 layers 20-39 at every short chunk (`L * (w + c) < nw + nc`). Layers
  0 and 1 (ratio 0: 128 window slots, below 512) keep `_fused_attention`. Chunk 0 repeats `stock`'s / `ref`'s first
  chunk under the pipelined schedule; the short chunks also add `mxfp8_gemv` and `grouped_expert` calls at `start > 0`.

**One Mac in place of two** (as in the decode census): `Block.sum_ranks` is the identity (the
real run does a JACCL `all_sum` of the [L, 5120] bf16 partial after each half layer, see the collective table), and
the split selection's `all_gather` (`ref:prefill.py:186`) returns zeros for rank 0's rows. Those rows' ids are then 0 and the values
that follow differ from a real run. The kernels, their arguments (shapes, templates, grids) and rank 1's own rows are
those of a real run. The attention and MoE inputs of the later layers are therefore not the real model's, and Leo
must not take values from this census: only sources, arguments and branches.

**Template values come from the reduced model.** It has 16 routed experts (the real model 384): `NE`, the gate
shapes and the number of tokens per expert in the recorded calls are the reduced model's. Every other dimension
is the real model's. Leo takes these values from `Config`, not from the manifest. The MoE thresholds below
are on the number of routes (L × 6), which the reduced model does not change.

### Calls per chunk, replay and Engram reads

A step is `<scenario>.c<chunk>`. The calls recorded but not evaluated are the SwiGLU nodes inside `grouped_expert`
(above).

<!-- census:prefill-steps -->
| step | start | rows | recorded calls | evaluated calls | native calls |
|---|---|---|---|---|---|
| `stock.c0` | 0 | 4096 | 981 | 981 | 0 |
| `stock.c1` | 4096 | 4096 | 930 | 930 | 0 |
| `ref.c0` | 0 | 4096 | 973 | 973 | 0 |
| `ref.c1` | 4096 | 4096 | 904 | 904 | 0 |
| `ref-pipeline.c0` | 0 | 4096 | 973 | 973 | 0 |
| `ref-pipeline.c1` | 4096 | 4096 | 904 | 904 | 0 |
| `primer.c0` | 0 | 2047 | 938 | 938 | 0 |
| `short.c0` | 0 | 159 | 931 | 931 | 80 |
| `rows5.c0` | 0 | 5 | 1101 | 1061 | 40 |
| `rows3.c0` | 0 | 3 | 853 | 813 | 40 |
| `repeat1.c0` | 0 | 11 | 849 | 849 | 0 |
| `repeat2.c0` | 0 | 11 | 849 | 849 | 0 |
| `tail1.c0` | 0 | 5 | 1101 | 1061 | 40 |
| `tail1.c1` | 5 | 1 | 971 | 931 | 40 |
| `longtail.c0` | 0 | 4096 | 973 | 973 | 0 |
| `longtail.c1` | 4096 | 5 | 1101 | 1061 | 40 |
| `longtail.c2` | 4101 | 4 | 1101 | 1061 | 40 |
| `longtail.c3` | 4105 | 1 | 971 | 931 | 40 |
<!-- /census:prefill-steps -->

Replayed outputs by compare rule (`ref-pipeline` is not replayed), and the Engram: `reads`, `prefetched` and
`prefetched_ids_equal` count the chunk reads and those served from an embed's prefetch slot (oMLX's own
`EngramPrefetch` fills it too: not evidence of the Engram carry); the carry counts are the reference runtime's own
`stash_next_chunk` / `engram_carry`, where `stashed` = kept the next chunk's ids and `carry_started` = put a read of
the next chunk's rows into an embed's prefetch slot (`ref`: chunk 0 → chunk 1).

<!-- census:prefill-scenarios -->
| scenario | exact | unordered | block lists | Engram reads | prefetched | ids equal | stash calls, stashed, carry calls, carry started |
|---|---|---|---|---|---|---|---|
| `stock` | 2014 | 20 | 0 | 4 | 4 | 4 | 0, 0, 0, 0 |
| `ref` | 1986 | 10 | 0 | 4 | 4 | 4 | 2, 1, 2, 1 |
| `ref-pipeline` | – | – | – | 4 | 4 | 4 | 0, 0, 0, 0 |
| `primer` | 1004 | 0 | 0 | 2 | 2 | 2 | 0, 0, 0, 0 |
| `short` | 974 | 0 | 40 | 2 | 2 | 2 | 0, 0, 0, 0 |
| `rows5` | 1062 | 0 | 0 | 2 | 2 | 2 | 0, 0, 0, 0 |
| `rows3` | 814 | 0 | 0 | 2 | 2 | 2 | 0, 0, 0, 0 |
| `repeat1` | 854 | 0 | 0 | 2 | 2 | 2 | 0, 0, 0, 0 |
| `repeat2` | 854 | 0 | 0 | 2 | 2 | 2 | 0, 0, 0, 0 |
| `tail1` | 1994 | 0 | 0 | 2 | 2 | 2 | 0, 0, 0, 0 |
| `longtail` | 4106 | 2 | 0 | 6 | 6 | 6 | 0, 0, 0, 0 |
<!-- /census:prefill-scenarios -->

## Kernels

<!-- census:prefill-kernels -->
| kernel | kind | origin | defined at | role | calls stock.c0 | calls stock.c1 | calls ref.c0 | calls ref.c1 | calls ref-pipeline.c0 | calls ref-pipeline.c1 | calls primer.c0 | calls short.c0 | calls rows5.c0 | calls rows3.c0 | calls repeat1.c0 | calls repeat2.c0 | calls tail1.c0 | calls tail1.c1 | calls longtail.c0 | calls longtail.c1 | calls longtail.c2 | calls longtail.c3 | same text as decode's |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `deepseek_v41_decode_gather_f32` | metal_kernel | omlx | `omlx:patches/deepseek_v41/fused_attention.py:183` | sparse attention: the selected packed KV rows gathered and decoded to f32 for `fused_mma_attention`'s gathered variant | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 20 | 38 | – |
| `deepseek_v41_decode_rows_f32` | metal_kernel | omlx | `omlx:patches/deepseek_v41/fused_attention.py:183` | sparse attention: packed window / pooled KV rows decoded to f32 for `fused_mma_attention` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | – |
| `deepseek_v41_fused_attention` | metal_kernel | omlx | `omlx:patches/deepseek_v41/fused_attention.py:183` | sparse attention, `fused_attention.fused_mma_attention` (simdgroup matrix kernel; short chunks on >= 512 slots) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | – |
| `deepseek_v41_fused_attention_gathered` | metal_kernel | omlx | `omlx:patches/deepseek_v41/fused_attention.py:183` | sparse attention, `fused_attention.fused_mma_attention` (simdgroup matrix kernel; short chunks on >= 512 slots) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 20 | 38 | – |
| `deepseek_v41_hc_post` | metal_kernel | omlx | `omlx:patches/deepseek_v41/hyper_connection.py:125` | `hc_post`, attn and ffn | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | – |
| `deepseek_v41_hc_pre_norm` | metal_kernel | omlx | `omlx:patches/deepseek_v41/hyper_connection.py:184` | `hc_pre_norm`, attn and ffn | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | – |
| `deepseek_v41_hc_projection_tiled` | metal_kernel | omlx | `omlx:patches/deepseek_v41/hyper_connection.py:292` | `hc_mixes` (`fused_hc_projection`), attn and ffn | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 0 | 80 | 80 | 80 | 0 | – |
| `deepseek_v41_index_select` | metal_kernel | omlx | `omlx:patches/deepseek_v41/kernels.py:1150` | top-k selection kernel (`kernels.index_select`) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 8 | 0 | 0 | 8 | 8 | 0 | 8 | 8 | 8 | `deepseek_v41_index_select` |
| `deepseek_v41_online_fused` | metal_kernel | omlx | `omlx:patches/deepseek_v41/packed_attention.py:307` | sparse attention, `kernels.packed_sparse_attention` (online softmax + merge) | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 40 | 40 | 40 | 40 | 40 | 40 | 2 | 2 | 2 | 2 | – |
| `deepseek_v41_online_merge` | metal_kernel | omlx | `omlx:patches/deepseek_v41/packed_attention.py:307` | sparse attention, `kernels.packed_sparse_attention` (online softmax + merge) | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 40 | 40 | 40 | 40 | 40 | 40 | 2 | 2 | 2 | 2 | – |
| `deepseek_v41_packed_index_mma` | metal_kernel | omlx | `omlx:patches/deepseek_v41/kernels.py:363` | index scores, native scorer (short groups, candidate layers) | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 8 | 8 | 8 | 8 | 8 | 8 | 4 | 8 | 8 | 8 | `deepseek_v41_packed_index_mma` |
| `deepseek_v41_radix_topk` | metal_kernel | omlx | `omlx:patches/deepseek_v41/kernels.py:1038` | radix top-k (full-scan layers, >= 4096 visible keys) | 4 | 16 | 2 | 8 | 2 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | – |
| `deepseek_v41_sinkhorn` | metal_kernel | omlx | `omlx:patches/deepseek_v41/hyper_connection.py:64` | `hc_mixes`: Sinkhorn of the comb matrix (`_hc_mix_weights`, inside `mx.compile`) | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 0 | 0 | 0 | 0 | 0 | 0 | 80 | 0 | 0 | 0 | – |
| `deepseek_v41_sinkhorn_lanes` | metal_kernel | omlx | `omlx:patches/deepseek_v41/hyper_connection.py:64` | `hc_mixes`: Sinkhorn of the comb matrix (`_hc_mix_weights`, inside `mx.compile`) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 80 | 80 | 80 | 80 | 80 | 80 | 0 | 80 | 80 | 80 | – |
| `deepseek_v41_sorted_topk_merge` | metal_kernel | omlx | `omlx:patches/deepseek_v41/kernels.py:759` | tile top-k merge across key tiles (scan path) | 15 | 0 | 15 | 0 | 15 | 0 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 15 | 0 | 0 | 0 | `deepseek_v41_sorted_topk_merge` |
| `deepseek_v41_tile_topk` | metal_kernel | omlx | `omlx:patches/deepseek_v41/kernels.py:687` | tile top-k (scan path; layer 20's candidate blocks) | 28 | 4 | 26 | 2 | 26 | 2 | 20 | 5 | 1 | 1 | 5 | 5 | 1 | 1 | 26 | 1 | 1 | 1 | `deepseek_v41_tile_topk` |
| `deepseek_v41_unpack_index_keys` | metal_kernel | omlx | `omlx:patches/deepseek_v41/kernels.py:448` | index scores: fp4 index keys unpacked for the NAX scorer | 28 | 16 | 26 | 8 | 26 | 8 | 16 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 26 | 0 | 0 | 0 | – |
| `deepseek_v41_unpack_kv_rows` | metal_kernel | omlx | `omlx:patches/deepseek_v41/packed_attention.py:234` | sparse attention: packed KV rows unpacked for the NAX kernel | 38 | 38 | 38 | 38 | 38 | 38 | 38 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 38 | 0 | 0 | 0 | – |
| `deepseek_v4_mxfp4_block_builder_e16_bm16` | metal_kernel | omlx | `omlx:patches/deepseek_v4/switch_layers.py:141` | MoE: block list of the sorted routes for the native mxfp4 block kernels (< 1024 routes) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | – |
| `omlx_dsv4_sparse_attention_nax` | metal_kernel | omlx | `omlx:patches/deepseek_v4/sparse_attention_nax.py:368` | sparse attention, `nax_packed_sparse_attention` | 38 | 38 | 38 | 38 | 38 | 38 | 38 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 38 | 0 | 0 | 0 | – |
| `omlx_glm_dsa_indexer_scores_nax` | metal_kernel | omlx | `omlx:patches/glm_moe_dsa/indexer_nax.py:188` | index scores on the tensor units (NAX scorer) | 28 | 16 | 26 | 8 | 26 | 8 | 16 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 26 | 0 | 0 | 0 | – |
| `v41_fp8_activation` | metal_kernel | omlx | `omlx:patches/deepseek_v41/activation.py:112` | fp8 act-quant of a `QuantizedProjection` input (wq_a/wkv, wq_b, Engram `wkv`, ...) | 170 | 170 | 170 | 170 | 170 | 170 | 170 | 170 | 170 | 170 | 170 | 170 | 170 | 170 | 170 | 170 | 170 | 170 | `v41_fp8_activation` |
| `v41_mxfp8_gemv_each_row` | metal_kernel | omlx | `omlx:patches/deepseek_v41/gemv.py:159` | MXFP8 projections of 1, 4 or 5 rows (`mxfp8_gemv`) and the Engram's 2-8 rows (`mxfp8_gemv_each`) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 0 | 0 | 2 | 0 | 0 | 2 | 2 | 0 | – |
| `v41_mxfp8_gemv_one_row` | metal_kernel | omlx | `omlx:patches/deepseek_v41/gemv.py:159` | MXFP8 projections of 1, 4 or 5 rows (`mxfp8_gemv`) and the Engram's 2-8 rows (`mxfp8_gemv_each`) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 200 | 0 | 0 | 0 | 200 | – |
| `v41_mxfp8_gemv_rows` | metal_kernel | omlx | `omlx:patches/deepseek_v41/gemv.py:159` | MXFP8 projections of 1, 4 or 5 rows (`mxfp8_gemv`) and the Engram's 2-8 rows (`mxfp8_gemv_each`) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 248 | 0 | 2 | 2 | 248 | 0 | 0 | 248 | 248 | 0 | – |
| `v41_pack_kv_exact` | metal_kernel | omlx | `omlx:patches/deepseek_v41/packed_kv.py:86` | window KV / compressed KV / index key packing (cache slots 1-3) | 48 | 48 | 48 | 48 | 48 | 48 | 48 | 48 | 48 | 48 | 48 | 48 | 48 | 48 | 48 | 48 | 48 | 48 | `v41_pack_kv_exact` |
| `v41_paired_swiglu_fp8_activation` | metal_kernel | omlx | `omlx:patches/deepseek_v41/activation.py:99` | MoE: SwiGLU + fp8 act-quant on the native pair kernel's concatenated gate/up rows (< 1024 routes) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | – |
| `v41_rope_activation` | metal_kernel | omlx | `omlx:patches/deepseek_v41/activation.py:222` | RoPE (q, window KV, compressed KV, index keys / queries; inverse RoPE + act-quant) | 136 | 136 | 136 | 136 | 136 | 136 | 136 | 136 | 136 | 136 | 136 | 136 | 136 | 136 | 136 | 136 | 136 | 136 | `v41_rope_activation` |
| `v41_swiglu_fp8_activation` | metal_kernel | omlx | `omlx:patches/deepseek_v41/activation.py:112` | MoE: SwiGLU + fp8 act-quant of the down projection's input | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 40 | 40 | 40 | 80 | 80 | 40 | 40 | 80 | 40 | 40 | 40 | – |
| `v41_unpermute_reduce` | metal_kernel | omlx | `omlx:patches/deepseek_v41/routing.py:22` | MoE: unpermute + fp32 combine of the sorted routed experts and the shared expert | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 40 | 0 | 0 | 0 | – |
<!-- /census:prefill-kernels -->

## Paths per layer and chunk

Which selection branch, attention kernel and MoE path each layer takes in each chunk, from the kernels recorded
per stage. The conditions are in the host-decision list below.

<!-- census:prefill-paths -->
| layer | ratio | stock c0 | stock c1 | ref c0 | ref c1 | primer c0 | short c0 | rows5 c0 | rows3 c0 | repeat1 c0 | repeat2 c0 | tail1 c0 | tail1 c1 | longtail c0 | longtail c1 | longtail c2 | longtail c3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert |
| 1 | 0 | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert |
| 2 | 2 | sel tile scan (NAX), replicated; attn NAX; MoE GatherQMM | sel radix (NAX), replicated; attn NAX; MoE GatherQMM | sel tile scan (NAX), replicated; attn NAX; MoE GatherQMM | sel radix (NAX), split, 1 gather; attn NAX; MoE GatherQMM | sel tile scan (NAX), replicated; attn NAX; MoE GatherQMM | sel tile scan (NAX), replicated; attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel tile scan (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (NAX), replicated; attn NAX; MoE GatherQMM | sel tile scan (native), replicated; attn fused_mma; MoE grouped_expert | sel tile scan (native), replicated; attn fused_mma; MoE grouped_expert | sel tile scan (native), replicated; attn fused_mma gathered; MoE grouped_expert |
| 3 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 4 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 5 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 6 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 7 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 8 | 2 | sel tile scan (NAX), replicated; attn NAX; MoE GatherQMM | sel radix (NAX), replicated; attn NAX; MoE GatherQMM | sel tile scan (NAX), replicated; attn NAX; MoE GatherQMM | sel radix (NAX), split, 1 gather; attn NAX; MoE GatherQMM | sel tile scan (NAX), replicated; attn NAX; MoE GatherQMM | sel tile scan (NAX), replicated; attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel tile scan (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (NAX), replicated; attn NAX; MoE GatherQMM | sel tile scan (native), replicated; attn fused_mma; MoE grouped_expert | sel tile scan (native), replicated; attn fused_mma; MoE grouped_expert | sel tile scan (native), replicated; attn fused_mma gathered; MoE grouped_expert |
| 9 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 10 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 11 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 12 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 13 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 14 | 2 | sel tile scan (NAX), replicated; attn NAX; MoE GatherQMM | sel radix (NAX), replicated; attn NAX; MoE GatherQMM | sel tile scan (NAX), replicated; attn NAX; MoE GatherQMM | sel radix (NAX), split, 1 gather; attn NAX; MoE GatherQMM | sel tile scan (NAX), replicated; attn NAX; MoE GatherQMM | sel tile scan (NAX), replicated; attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel tile scan (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (NAX), replicated; attn NAX; MoE GatherQMM | sel tile scan (native), replicated; attn fused_mma; MoE grouped_expert | sel tile scan (native), replicated; attn fused_mma; MoE grouped_expert | sel tile scan (native), replicated; attn fused_mma gathered; MoE grouped_expert |
| 15 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 16 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 17 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 18 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 19 | 2 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma; MoE grouped_expert | attn fused_mma; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 20 | 1 | sel radix (NAX), replicated; attn NAX; MoE GatherQMM | sel radix (NAX), replicated; attn NAX; MoE GatherQMM | sel radix (NAX), split, 2 gather; attn NAX; MoE GatherQMM | sel radix (NAX), split, 2 gather; attn NAX; MoE GatherQMM | sel tile scan (NAX), replicated; attn NAX; MoE GatherQMM | sel tile scan (NAX), replicated; attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel tile scan (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel tile scan (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel radix (NAX), split, 2 gather; attn NAX; MoE GatherQMM | sel tile scan (native), replicated; attn fused_mma gathered; MoE grouped_expert | sel tile scan (native), replicated; attn fused_mma gathered; MoE grouped_expert | sel tile scan (native), replicated; attn fused_mma gathered; MoE grouped_expert |
| 21 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 22 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 23 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 24 | 1 | sel candidates (native), replicated; attn NAX; MoE GatherQMM | sel candidates (native), replicated; attn NAX; MoE GatherQMM | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), replicated; attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel candidates (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), replicated; attn fused_mma gathered; MoE grouped_expert | sel candidates (native), replicated; attn fused_mma gathered; MoE grouped_expert | sel candidates (native), replicated; attn fused_mma gathered; MoE grouped_expert |
| 25 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 26 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 27 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 28 | 1 | sel candidates (native), replicated; attn NAX; MoE GatherQMM | sel candidates (native), replicated; attn NAX; MoE GatherQMM | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), replicated; attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel candidates (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), replicated; attn fused_mma gathered; MoE grouped_expert | sel candidates (native), replicated; attn fused_mma gathered; MoE grouped_expert | sel candidates (native), replicated; attn fused_mma gathered; MoE grouped_expert |
| 29 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 30 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 31 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 32 | 1 | sel candidates (native), replicated; attn NAX; MoE GatherQMM | sel candidates (native), replicated; attn NAX; MoE GatherQMM | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), replicated; attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel candidates (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), replicated; attn fused_mma gathered; MoE grouped_expert | sel candidates (native), replicated; attn fused_mma gathered; MoE grouped_expert | sel candidates (native), replicated; attn fused_mma gathered; MoE grouped_expert |
| 33 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 34 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 35 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 36 | 1 | sel candidates (native), replicated; attn NAX; MoE GatherQMM | sel candidates (native), replicated; attn NAX; MoE GatherQMM | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), replicated; attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel candidates (native), replicated; attn packed_sparse_attention; MoE GatherQMM | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), replicated; attn packed_sparse_attention; MoE grouped_expert | sel candidates (native), split, 1 gather; attn NAX; MoE GatherQMM | sel candidates (native), replicated; attn fused_mma gathered; MoE grouped_expert | sel candidates (native), replicated; attn fused_mma gathered; MoE grouped_expert | sel candidates (native), replicated; attn fused_mma gathered; MoE grouped_expert |
| 37 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 38 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
| 39 | 1 | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE GatherQMM | attn NAX; MoE mxfp4_gather_qmm_blocks, mxfp4_gather_qmm_pair_concat_blocks | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE GatherQMM | attn packed_sparse_attention; MoE grouped_expert | attn packed_sparse_attention; MoE grouped_expert | attn NAX; MoE GatherQMM | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert | attn fused_mma gathered; MoE grouped_expert |
<!-- /census:prefill-paths -->

## Primitives of the prefill graphs (`mx.export_to_dot`, per scenario)

`CustomKernel` nodes are the `metal_kernel` calls above (the run checks that their number equals the number of
evaluated recorded calls: a graph evaluated outside the recorder's wrappers, for example by a host read of a lazy
array, would show as a difference). Other primitives map to MLX's headers or to oMLX's native C++ extensions
(`omlx:custom_kernels/*/csrc`, marked `omlx`).

<!-- census:prefill-primitives -->
| primitive | kind | implemented at | nodes stock | nodes ref | nodes ref-pipeline | nodes primer | nodes short | nodes rows5 | nodes rows3 | nodes repeat1 | nodes repeat2 | nodes tail1 | nodes longtail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `Abs` | mlx | `mlx:include/mlx/primitives.h:171` | 92 | 92 | 92 | 82 | 82 | 82 | 82 | 82 | 82 | 92 | 112 |
| `Add` | mlx | `mlx:include/mlx/primitives.h:185` | 188 | 188 | 188 | 94 | 94 | 210 | 210 | 210 | 210 | 420 | 724 |
| `Arange` | mlx | `mlx:include/mlx/primitives.h:221` | 258 | 258 | 258 | 129 | 9 | 165 | 165 | 205 | 205 | 330 | 624 |
| `ArgSort` | mlx | `mlx:include/mlx/primitives.h:391` | 248 | 248 | 248 | 124 | 124 | 40 | 40 | 44 | 44 | 80 | 244 |
| `AsType` | mlx | `mlx:include/mlx/primitives.h:412` | 668 | 668 | 668 | 388 | 428 | 466 | 466 | 470 | 470 | 904 | 1542 |
| `BitwiseAnd` | mlx | `mlx:include/mlx/primitives.h:465` | 4 | 4 | 4 | 2 | 2 | 40 | 40 | 40 | 40 | 80 | 122 |
| `Broadcast` | mlx | `mlx:include/mlx/primitives.h:601` | 1303 | 1280 | 1280 | 788 | 703 | 1033 | 1033 | 1089 | 1089 | 1769 | 3022 |
| `CompiledAbsBroadcastGreaterBroadcastBroadcastGreaterEqualBroadcastBroadcastGreaterBroadcastBroadcastGreaterEqualBroadcastBroadcastGreaterBroadcastBroadcastGreaterEqualBroadcastBroadcastGreaterBroadcastSelectSelectSelectSelectSelectSelectSelectBroadcastLessAsTypeBroadcastLeftShiftBitwiseOr` | mlx | `mlx:include/mlx/primitives.h:654` | 72 | 72 | 72 | 72 | 72 | 72 | 72 | 72 | 72 | 72 | 72 |
| `CompiledAbsBroadcastMinimum` | mlx | `mlx:include/mlx/primitives.h:654` | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 |
| `CompiledAsTypeBroadcastLeftShift` | mlx | `mlx:include/mlx/primitives.h:654` | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 |
| `CompiledBroadcastAdd` | mlx | `mlx:include/mlx/primitives.h:654` | 160 | 160 | 160 | 80 | 80 | 80 | 80 | 80 | 80 | 160 | 320 |
| `CompiledBroadcastDivideBroadcastMaximumBroadcastMinimum` | mlx | `mlx:include/mlx/primitives.h:654` | 88 | 88 | 88 | 80 | 80 | 80 | 80 | 80 | 80 | 88 | 104 |
| `CompiledBroadcastLeftShiftBitwiseOr` | mlx | `mlx:include/mlx/primitives.h:654` | 72 | 72 | 72 | 72 | 72 | 72 | 72 | 72 | 72 | 72 | 72 |
| `CompiledBroadcastMaximumBroadcastDivide` | mlx | `mlx:include/mlx/primitives.h:654` | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 |
| `CompiledBroadcastMaximumBroadcastMultiply` | mlx | `mlx:include/mlx/primitives.h:654` | 52 | 52 | 52 | 44 | 44 | 44 | 44 | 44 | 44 | 52 | 68 |
| `CompiledBroadcastMultiplyBroadcastAdd` | mlx | `mlx:include/mlx/primitives.h:654` | 160 | 160 | 160 | 80 | 80 | 80 | 80 | 80 | 80 | 160 | 320 |
| `CompiledBroadcastMultiplyBroadcastAddRsqrtBroadcastMultiply` | mlx | `mlx:include/mlx/primitives.h:654` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 80 | 80 |
| `CompiledBroadcastMultiplyBroadcastAddRsqrtBroadcastMultiplyAsTypeBroadcastMultiplyAsType` | mlx | `mlx:include/mlx/primitives.h:654` | 176 | 176 | 176 | 88 | 88 | 88 | 88 | 88 | 88 | 176 | 352 |
| `CompiledBroadcastMultiplyBroadcastAddSigmoidBroadcastAdd` | mlx | `mlx:include/mlx/primitives.h:654` | 160 | 160 | 158 | 79 | 79 | 79 | 79 | 79 | 79 | 158 | 316 |
| `CompiledBroadcastMultiplyBroadcastAddSigmoidBroadcastMultiply` | mlx | `mlx:include/mlx/primitives.h:654` | 160 | 160 | 160 | 80 | 80 | 80 | 80 | 80 | 80 | 160 | 320 |
| `CompiledBroadcastRightShiftBroadcastBitwiseAndAsTypeBroadcastSubtractBroadcastBitwiseAndBroadcastNotEqualAsTypeAddAdd` | mlx | `mlx:include/mlx/primitives.h:654` | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 |
| `CompiledBroadcastRightShiftBroadcastBitwiseAndAsTypeBroadcastSubtractBroadcastBitwiseAndBroadcastNotEqualAsTypeAddAddAsTypeLeftShift` | mlx | `mlx:include/mlx/primitives.h:654` | 16 | 16 | 16 | 8 | 8 | 8 | 8 | 8 | 8 | 16 | 32 |
| `CompiledBroadcastRightShiftBroadcastBitwiseAndAsTypeBroadcastSubtractBroadcastSubtractBroadcastMaximumAddAsTypeLeftShift` | mlx | `mlx:include/mlx/primitives.h:654` | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 |
| `CompiledSignAbsBroadcastGreaterBroadcastBroadcastGreaterEqualBroadcastBroadcastGreaterBroadcastBroadcastGreaterEqualBroadcastBroadcastGreaterBroadcastBroadcastGreaterEqualBroadcastBroadcastGreaterBroadcastSelectSelectSelectSelectSelectSelectSelectMultiplyBroadcastMultiply` | mlx | `mlx:include/mlx/primitives.h:654` | 16 | 16 | 16 | 8 | 8 | 8 | 8 | 8 | 8 | 16 | 32 |
| `CompiledSignDivideRoundMultiplyBroadcastMinimumMultiply` | mlx | `mlx:include/mlx/primitives.h:654` | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 |
| `Concatenate` | mlx | `mlx:include/mlx/primitives.h:683` | 130 | 160 | 160 | 93 | 80 | 80 | 80 | 80 | 80 | 134 | 245 |
| `Contiguous` | mlx | `mlx:include/mlx/primitives.h:718` | 304 | 304 | 304 | 152 | 152 | 0 | 0 | 0 | 0 | 0 | 152 |
| `CustomKernel` | custom | `mlx:include/mlx/fast_primitives.h:545` | 1911 | 1877 | 1877 | 938 | 931 | 1061 | 813 | 849 | 849 | 1992 | 4026 |
| `Divide` | mlx | `mlx:include/mlx/primitives.h:920` | 166 | 166 | 166 | 83 | 83 | 83 | 83 | 83 | 83 | 166 | 332 |
| `Equal` | mlx | `mlx:include/mlx/primitives.h:988` | 6 | 6 | 6 | 3 | 3 | 3 | 3 | 3 | 3 | 6 | 12 |
| `Exp` | mlx | `mlx:include/mlx/primitives.h:1036` | 6 | 6 | 6 | 3 | 3 | 3 | 3 | 3 | 3 | 6 | 12 |
| `ExpandDims` | mlx | `mlx:include/mlx/primitives.h:1064` | 316 | 321 | 321 | 192 | 176 | 248 | 248 | 248 | 248 | 424 | 732 |
| `Flatten` | mlx | `mlx:include/mlx/primitives.h:1124` | 202 | 202 | 202 | 101 | 101 | 101 | 101 | 101 | 101 | 362 | 564 |
| `FloorDivide` | mlx | `mlx:include/mlx/primitives.h:1162` | 80 | 80 | 80 | 40 | 40 | 40 | 40 | 0 | 0 | 80 | 160 |
| `FromFP8` | mlx | `mlx:include/mlx/fast_primitives.h:394` | 4 | 4 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 4 | 8 |
| `Full` | mlx | `mlx:include/mlx/primitives.h:1176` | 459 | 464 | 464 | 377 | 322 | 326 | 326 | 326 | 326 | 395 | 594 |
| `Gather` | mlx | `mlx:include/mlx/primitives.h:1193` | 1038 | 1033 | 1031 | 510 | 482 | 240 | 240 | 242 | 242 | 480 | 1252 |
| `GatherAxis` | mlx | `mlx:include/mlx/primitives.h:1215` | 116 | 106 | 106 | 48 | 48 | 40 | 40 | 48 | 48 | 80 | 170 |
| `GatherQMM` | mlx | `mlx:include/mlx/primitives.h:1727` | 240 | 240 | 240 | 120 | 0 | 0 | 0 | 120 | 120 | 0 | 120 |
| `Greater` | mlx | `mlx:include/mlx/primitives.h:1235` | 60 | 46 | 46 | 24 | 9 | 1 | 1 | 9 | 9 | 2 | 35 |
| `GreaterEqual` | mlx | `mlx:include/mlx/primitives.h:1249` | 12 | 12 | 12 | 6 | 6 | 44 | 44 | 44 | 44 | 88 | 138 |
| `GroupedExpert` | omlx | `omlx:custom_kernels/quant_matmul/csrc/grouped_expert.cpp:49` | 0 | 0 | 0 | 0 | 0 | 40 | 40 | 0 | 0 | 80 | 120 |
| `LessEqual` | mlx | `mlx:include/mlx/primitives.h:1313` | 4 | 4 | 4 | 2 | 2 | 40 | 40 | 40 | 40 | 80 | 122 |
| `LogAddExp` | mlx | `mlx:include/mlx/primitives.h:1440` | 80 | 80 | 80 | 40 | 40 | 40 | 40 | 40 | 40 | 80 | 160 |
| `Matmul` | mlx | `mlx:include/mlx/primitives.h:1468` | 198 | 198 | 198 | 99 | 99 | 99 | 99 | 99 | 99 | 278 | 476 |
| `Max` | mlx | `mlx:include/mlx/primitives.h:1866` | 94 | 94 | 94 | 83 | 83 | 83 | 83 | 83 | 83 | 94 | 116 |
| `Maximum` | mlx | `mlx:include/mlx/primitives.h:1482` | 6 | 6 | 6 | 4 | 4 | 42 | 42 | 42 | 42 | 44 | 10 |
| `Multiply` | mlx | `mlx:include/mlx/primitives.h:1510` | 338 | 338 | 338 | 169 | 169 | 169 | 169 | 169 | 169 | 418 | 756 |
| `Mxfp4GatherBlocksPrimitive` | omlx | `omlx:custom_kernels/quant_matmul/csrc/gather_qmm.cpp:230` | 0 | 0 | 0 | 0 | 40 | 0 | 0 | 0 | 0 | 0 | 0 |
| `Mxfp4GatherPairBlocksPrimitive` | omlx | `omlx:custom_kernels/quant_matmul/csrc/gather_qmm.cpp:382` | 0 | 0 | 0 | 0 | 40 | 0 | 0 | 0 | 0 | 0 | 0 |
| `Negative` | mlx | `mlx:include/mlx/primitives.h:1524` | 88 | 88 | 88 | 44 | 44 | 40 | 40 | 44 | 44 | 80 | 164 |
| `QuantizedMatmul` | mlx | `mlx:include/mlx/primitives.h:1660` | 580 | 580 | 580 | 290 | 290 | 40 | 288 | 288 | 288 | 130 | 460 |
| `Reshape` | mlx | `mlx:include/mlx/primitives.h:1823` | 1030 | 1030 | 1030 | 587 | 587 | 631 | 631 | 587 | 587 | 1114 | 2044 |
| `Rsqrt` | mlx | `mlx:include/mlx/primitives.h:2339` | 8 | 8 | 8 | 4 | 4 | 4 | 4 | 4 | 4 | 8 | 16 |
| `Select` | mlx | `mlx:include/mlx/primitives.h:952` | 76 | 62 | 62 | 32 | 17 | 47 | 47 | 55 | 55 | 94 | 181 |
| `Sigmoid` | mlx | `mlx:include/mlx/primitives.h:2045` | 8 | 8 | 8 | 4 | 4 | 4 | 4 | 4 | 4 | 8 | 16 |
| `Sign` | mlx | `mlx:include/mlx/primitives.h:2059` | 4 | 4 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 4 | 8 |
| `Slice` | mlx | `mlx:include/mlx/primitives.h:2109` | 1393 | 1437 | 1427 | 790 | 722 | 682 | 682 | 682 | 682 | 1214 | 2541 |
| `SliceUpdate` | mlx | `mlx:include/mlx/primitives.h:2154` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| `Softmax` | mlx | `mlx:include/mlx/primitives.h:2228` | 160 | 160 | 160 | 80 | 80 | 80 | 80 | 80 | 80 | 160 | 320 |
| `Sort` | mlx | `mlx:include/mlx/primitives.h:2271` | 60 | 46 | 46 | 24 | 9 | 1 | 1 | 9 | 9 | 2 | 35 |
| `Split` | mlx | `mlx:include/mlx/primitives.h:2294` | 4 | 4 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 4 | 8 |
| `Sqrt` | mlx | `mlx:include/mlx/primitives.h:2341` | 84 | 84 | 84 | 42 | 42 | 42 | 42 | 42 | 42 | 84 | 168 |
| `Squeeze` | mlx | `mlx:include/mlx/primitives.h:2389` | 1204 | 1199 | 1197 | 629 | 601 | 401 | 401 | 403 | 403 | 730 | 1638 |
| `StopGradient` | mlx | `mlx:include/mlx/primitives.h:2357` | 6 | 6 | 6 | 3 | 3 | 3 | 3 | 3 | 3 | 6 | 12 |
| `Subtract` | mlx | `mlx:include/mlx/primitives.h:2374` | 14 | 14 | 14 | 7 | 7 | 83 | 83 | 83 | 83 | 166 | 256 |
| `Sum` | mlx | `mlx:include/mlx/primitives.h:1860` | 280 | 280 | 280 | 140 | 140 | 180 | 180 | 180 | 180 | 440 | 760 |
| `ToFP8` | mlx | `mlx:include/mlx/fast_primitives.h:392` | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 |
| `Transpose` | mlx | `mlx:include/mlx/primitives.h:2487` | 358 | 358 | 358 | 179 | 179 | 179 | 179 | 179 | 179 | 438 | 796 |
| `Unflatten` | mlx | `mlx:include/mlx/primitives.h:2442` | 118 | 118 | 118 | 59 | 59 | 59 | 59 | 59 | 59 | 198 | 316 |
| `View float32` | mlx | `mlx:include/mlx/primitives.h:2466` | 88 | 88 | 88 | 80 | 80 | 80 | 80 | 80 | 80 | 88 | 104 |
| `View uint32` | mlx | `mlx:include/mlx/primitives.h:2466` | 88 | 88 | 88 | 80 | 80 | 80 | 80 | 80 | 80 | 88 | 104 |
<!-- /census:prefill-primitives -->

## Native kernels (oMLX `custom_kernels`)

The functions of `omlx.custom_kernels.{quant_matmul,attention,sparse_index}.fast` that the prefill path calls. Leo
compiles them from `csrc` without `bindings.cpp` (docs/design.md, section 2); the prefill stages copy them, this table only
lists them. The census wraps every public function of those modules and records the function, its call site, the
input shapes and dtypes, the scalar arguments and the output shapes. In the 4096- and 2047-row chunks none runs:
the MoE goes through MLX's `GatherQMM` (`_nax_prefers_stock(24576)` is true) and the native attention path needs
`n_heads == 64`. The short scenarios run the MoE's: `mxfp4_gather_qmm_pair_concat_blocks` and `mxfp4_gather_qmm_blocks`
below 1024 routes (`short`), `grouped_expert` at 1..=8 rows (`rows5`, `rows3`, `tail1`, `longtail`); Leo compiles those from
`quant_matmul/csrc` (`crates/leo-mlx-sys/cpp/omlx/quant_matmul`). A native primitive in the table above with no
call recorded here is printed by the run as a warning (a `from ... import` call site would bypass the wrapper). The
device and feature probes that select a branch, and the thresholds read on the path, are listed with their recorded
values under "Machine facts that select branches".

<!-- census:prefill-native -->
| function | implemented at | call site | step | inputs (constants as values) | output | calls |
|---|---|---|---|---|---|---|
| `quant_matmul.fast.mxfp4_gather_qmm_blocks` | `omlx:custom_kernels/quant_matmul/csrc` | `omlx:patches/deepseek_v4/switch_layers.py:313 < omlx:patches/deepseek_v41/quantization.py:271 < omlx:patches/deepseek_v41/language.py:703` | short.c0 | [954, 1, 1152] bfloat16, [16, 5120, 144] uint32, [16, 5120, 36] uint8, [76, 3] int32, [1] int32, 1 | [954, 1, 5120] bfloat16 | 40 |
| `quant_matmul.fast.mxfp4_gather_qmm_pair_concat_blocks` | `omlx:custom_kernels/quant_matmul/csrc` | `omlx:patches/deepseek_v41/language.py:633 < ref:prefill.py:155 < ref:__init__.py:452` | short.c0 | [954, 1, 5120] bfloat16, [16, 1152, 640] uint32, [16, 1152, 160] uint8, [16, 1152, 640] uint32, [16, 1152, 160] uint8, [76, 3] int32, [1] int32, 1 | [954, 1, 2304] bfloat16 | 40 |
| `quant_matmul.fast.grouped_expert` | `omlx:custom_kernels/quant_matmul/csrc` | `omlx:patches/deepseek_v41/language.py:592 < ref:prefill.py:155 < ref:__init__.py:452` | rows5.c0 | [30, 1, 1152] bfloat16, [30, 1, 1152] bfloat16, [30, 1, 1152] bfloat16, [30, 1, 5120] bfloat16 | [30, 1, 5120] bfloat16 | 40 |
| `quant_matmul.fast.grouped_expert` | `omlx:custom_kernels/quant_matmul/csrc` | `omlx:patches/deepseek_v41/language.py:592 < ref:prefill.py:155 < ref:__init__.py:452` | rows3.c0 | [18, 1, 1152] bfloat16, [18, 1, 1152] bfloat16, [18, 1, 1152] bfloat16, [18, 1, 5120] bfloat16 | [18, 1, 5120] bfloat16 | 40 |
| `quant_matmul.fast.grouped_expert` | `omlx:custom_kernels/quant_matmul/csrc` | `omlx:patches/deepseek_v41/language.py:592 < ref:prefill.py:155 < ref:__init__.py:452` | tail1.c0 | [30, 1, 1152] bfloat16, [30, 1, 1152] bfloat16, [30, 1, 1152] bfloat16, [30, 1, 5120] bfloat16 | [30, 1, 5120] bfloat16 | 40 |
| `quant_matmul.fast.grouped_expert` | `omlx:custom_kernels/quant_matmul/csrc` | `omlx:patches/deepseek_v41/language.py:592 < ref:prefill.py:155 < ref:__init__.py:452` | tail1.c1 | [6, 1, 1152] bfloat16, [6, 1, 1152] bfloat16, [6, 1, 1152] bfloat16, [6, 1, 5120] bfloat16 | [6, 1, 5120] bfloat16 | 40 |
| `quant_matmul.fast.grouped_expert` | `omlx:custom_kernels/quant_matmul/csrc` | `omlx:patches/deepseek_v41/language.py:592 < ref:prefill.py:155 < ref:__init__.py:452` | longtail.c1 | [30, 1, 1152] bfloat16, [30, 1, 1152] bfloat16, [30, 1, 1152] bfloat16, [30, 1, 5120] bfloat16 | [30, 1, 5120] bfloat16 | 40 |
| `quant_matmul.fast.grouped_expert` | `omlx:custom_kernels/quant_matmul/csrc` | `omlx:patches/deepseek_v41/language.py:592 < ref:prefill.py:155 < ref:__init__.py:452` | longtail.c2 | [24, 1, 1152] bfloat16, [24, 1, 1152] bfloat16, [24, 1, 1152] bfloat16, [24, 1, 5120] bfloat16 | [24, 1, 5120] bfloat16 | 40 |
| `quant_matmul.fast.grouped_expert` | `omlx:custom_kernels/quant_matmul/csrc` | `omlx:patches/deepseek_v41/language.py:592 < ref:prefill.py:155 < ref:__init__.py:452` | longtail.c3 | [6, 1, 1152] bfloat16, [6, 1, 1152] bfloat16, [6, 1, 1152] bfloat16, [6, 1, 5120] bfloat16 | [6, 1, 5120] bfloat16 | 40 |
<!-- /census:prefill-native -->

## Collectives (one Mac: identity / zeros)

<!-- census:prefill-collectives -->
| collective (one Mac: stand-in) | site | shape | dtype | scenario | calls |
|---|---|---|---|---|---|
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 4096, 5120] | bfloat16 | stock | 160 |
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 4096, 5120] | bfloat16 | ref | 160 |
| all_gather | `ref:prefill.py:186` | [2048, 512] | int32 | ref | 14 |
| all_gather | `ref:prefill.py:186` | [2048, 1024] | int32 | ref | 1 |
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 4096, 5120] | bfloat16 | ref-pipeline | 160 |
| all_gather | `ref:prefill.py:186` | [2048, 512] | int32 | ref-pipeline | 14 |
| all_gather | `ref:prefill.py:186` | [2048, 1024] | int32 | ref-pipeline | 1 |
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 2047, 5120] | bfloat16 | primer | 80 |
| all_gather | `ref:prefill.py:186` | [1024, 512] | int32 | primer | 4 |
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 159, 5120] | bfloat16 | short | 80 |
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 5, 5120] | bfloat16 | rows5 | 80 |
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 3, 5120] | bfloat16 | rows3 | 80 |
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 11, 5120] | bfloat16 | repeat1 | 80 |
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 11, 5120] | bfloat16 | repeat2 | 80 |
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 5, 5120] | bfloat16 | tail1 | 80 |
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 1, 5120] | bfloat16 | tail1 | 80 |
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 4096, 5120] | bfloat16 | longtail | 80 |
| all_gather | `ref:prefill.py:186` | [2048, 512] | int32 | longtail | 6 |
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 5, 5120] | bfloat16 | longtail | 80 |
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 4, 5120] | bfloat16 | longtail | 80 |
| sum_ranks | `omlx:patches/deepseek_v41/language.py:986` | [1, 1, 5120] | bfloat16 | longtail | 80 |
<!-- /census:prefill-collectives -->

## Pipelined prefill schedule

The half-layer order of `ref:prefill._layers` in the `ref-pipeline` scenario, as `(chunk, layer, half)` (`a` =
the attention partial's sum, `f` = the MoE (ffn) partial's sum, then each chunk's last h), with `LAG`, the in-flight bound
and `READS_AHEAD`.

<!-- census:prefill-schedule -->
LAG = 20, at most 4 half-layers in flight, READS_AHEAD = 3. Order of `next()` on the two chunks' `_layers` generators (ref-pipeline, two 4096-row chunks), runs of one chunk collapsed:

| # | chunk | half-layers |
|---|---|---|
| 0 | 0 | 0a … 20a (41) |
| 1 | 1 | 0a |
| 2 | 0 | 20f |
| 3 | 1 | 0f |
| 4 | 0 | 21a |
| 5 | 1 | 1a |
| 6 | 0 | 21f |
| 7 | 1 | 1f |
| 8 | 0 | 22a |
| 9 | 1 | 2a |
| 10 | 0 | 22f |
| 11 | 1 | 2f |
| 12 | 0 | 23a |
| 13 | 1 | 3a |
| 14 | 0 | 23f |
| 15 | 1 | 3f |
| 16 | 0 | 24a |
| 17 | 1 | 4a |
| 18 | 0 | 24f |
| 19 | 1 | 4f |
| 20 | 0 | 25a |
| 21 | 1 | 5a |
| 22 | 0 | 25f |
| 23 | 1 | 5f |
| 24 | 0 | 26a |
| 25 | 1 | 6a |
| 26 | 0 | 26f |
| 27 | 1 | 6f |
| 28 | 0 | 27a |
| 29 | 1 | 7a |
| 30 | 0 | 27f |
| 31 | 1 | 7f |
| 32 | 0 | 28a |
| 33 | 1 | 8a |
| 34 | 0 | 28f |
| 35 | 1 | 8f |
| 36 | 0 | 29a |
| 37 | 1 | 9a |
| 38 | 0 | 29f |
| 39 | 1 | 9f |
| 40 | 0 | 30a |
| 41 | 1 | 10a |
| 42 | 0 | 30f |
| 43 | 1 | 10f |
| 44 | 0 | 31a |
| 45 | 1 | 11a |
| 46 | 0 | 31f |
| 47 | 1 | 11f |
| 48 | 0 | 32a |
| 49 | 1 | 12a |
| 50 | 0 | 32f |
| 51 | 1 | 12f |
| 52 | 0 | 33a |
| 53 | 1 | 13a |
| 54 | 0 | 33f |
| 55 | 1 | 13f |
| 56 | 0 | 34a |
| 57 | 1 | 14a |
| 58 | 0 | 34f |
| 59 | 1 | 14f |
| 60 | 0 | 35a |
| 61 | 1 | 15a |
| 62 | 0 | 35f |
| 63 | 1 | 15f |
| 64 | 0 | 36a |
| 65 | 1 | 16a |
| 66 | 0 | 36f |
| 67 | 1 | 16f |
| 68 | 0 | 37a |
| 69 | 1 | 17a |
| 70 | 0 | 37f |
| 71 | 1 | 17f |
| 72 | 0 | 38a |
| 73 | 1 | 18a |
| 74 | 0 | 38f |
| 75 | 1 | 18f |
| 76 | 0 | 39a |
| 77 | 1 | 19a |
| 78 | 0 | 39f |
| 79 | 1 | 19f |
| 80 | 0 | h |
| 81 | 1 | 20a … h (41) |
<!-- /census:prefill-schedule -->

`tail1` has the same order. `longtail` (four chunks) starts with the same 82 runs up to chunk 1's `20a`; each later
chunk then joins in the same way: chunk 2's `0a` follows chunk 1's `20f` and chunk 3's `0a` chunk 2's `20a`, and from
there the two chunks alternate half-layers until the earlier one's h (242 runs, 324 entries). A one-chunk scenario
runs its 81 entries in order.

## Host-side decisions of the prefill path (not kernel calls)

These are made in Python and change which kernels run, or with which arguments. Leo makes the same ones, except where
a bullet says "Leo:". File:line references are against oMLX v0.8.4 (`omlx/patches/deepseek_v41/`
for `LG` and the other `deepseek_v41` files) and the reference runtime's package (`ref:`, for
`__init__.py` and `prefill.py`).

### Chunking and submission

- **Rows per chunk.** mlx-lm's `BatchGenerator` feeds `prompt[:-1]` in chunks of `ref.prefill_step()` rows
  (`ref:__init__.py:279`: 4096 with the pipelined prefill, else 2048). The last prompt token is the first decode step, so a prompt of N
  tokens prefills N − 1 rows; a short last chunk has fewer rows (every threshold below is on the chunk's rows).
  mlx-lm evaluates **only the cache state**: `LG._stage_output` (`LG:1206`) builds the head projection, but nothing
  evaluates it, so no head kernel runs in a prefill (the census found no recorded kernel call left lazy at the end
  of a chunk: the lazy head builds only MLX primitives, no `metal_kernel`).
  With oMLX's SSD tier on, the chunk ends also lie on its snapshot grid (`ref:prefill.plan_rest`,
  `ref:prefill.py:462`); the census has no SSD tier. Leo: chunks end at multiples of 4096 positions, not of rows, and
  after a prefix-cache hit the last 128 cached rows run first as a chunk of their own, which appends no compressed row
  or index key (`Model::prefill_replay`).
- **Backpressure** (`LG._forward`, `LG:1630`–`1698`). `prefill_backpressure = end - begin >= 256`. Then the layer
  loop runs in `_prefill_cache_scope()` (`LG:860`: the MLX allocator cache limit is set to
  `min(8 GiB, max working set / 16)`, `LG:843`–`849`, restored when the last scope exits), and after each layer
  `mx.async_eval(h, pre)` is followed by `mx.eval(*lagged)` of the previous layer's `(h, pre)`: at most two
  layers of intermediates are alive. Below 256 rows, and for decode, only `async_eval` (and for decode only every
  `DECODE_EVAL_EVERY` layers, `LG:1695`). Leo: every chunk, of any row count, runs the pipelined schedule below, one
  submission per half-layer.
- **Embedding and streams** (`LG:1559`–`1587`). `h` = the embedding rows repeated to `hc_mult` = 4 streams;
  `pre` = one-hot on stream 0 (fp32), broadcast to `h.shape[:-1]`. The Engram hash/history come from
  `self._hasher(ids, rc[0][6], image_mask)` on the host (`LG:1583`; `decode_step` is false, so
  `ref.engram_decode` is not used and the rows are not graph nodes).
- **Masks and padding** (`LG:1496`, `1512`–`1529`). `cache[0].make_mask(L)` is `None` for one unpadded request
  (`mlx_lm.models.cache.ArraysCache.make_mask`; `DeepseekV41Cache.make_mask`, `cache.py:208`, only differs for
  row-backed batches), so `valid` is all ones and `begin, end = 0, L`. Padding must be contiguous
  (`LG:1528`). On a TP rank the prefill is one request per call, so no padding. Text only: `image_mask` is `None`.
- **Branches that are off on a TP rank.** CED (`c.ced_prefill`, `ced_chunk`, `ced_tail`, `skip_decoder`; `LG:1532`,
  `1608`–`1620`): `skip_decoder` needs `stage[0][1]._tensor_group is None`, and `ced_prefill` defaults to `False` (`config.py:158`, `loading.py:146`; `ref.pipelined_ok` also requires it off). No MTP verify
  state, no DSpark capture in the census (`capture` false). No pipeline stages (`pipeline_size == 1`; the
  `_receive_stage` / `_send_stage` / `_gather_stage` helpers at `LG:819`–`838` do not run).
- **Per layer, after its kernels** (`LG:1699`–`1715`; `ref:prefill._layers`, `ref:prefill.py:158`–`171`). Slot 0 =
  `[start + L]` (int32); layer 0 slot 6 = the new Engram history (`mx.array(history, mx.int64)`); every empty
  slot among 1–6 is filled with a zero-row array: slot 1 `pack_activation(zeros(1,0,head_dim))`, slot 2
  `pack_activation(..., 4, 16, True)`, slot 3 `pack_activation(zeros(1,0,index_head_dim), 4)`, slot 6
  `zeros((1,0), int64)`, slots 4–5 `zeros((1,0,head_dim))`. After the loop `item.adopt_rows(rows[i])` and
  `item.advance(L)` (`LG:1737`–`1741`).
- **Stage output.** `LG:1719`–`1736`: logits `mx.pad`ded to the chunk; unused in prefill (see above).

### Block and hyper-connection (`LG.Block.__call__`, `LG:988`)

- **Path choice.** The fused decode path needs `h.shape[1] == 1`, so it never runs in prefill (`LG:989`–`997`).
  Prefill takes the generic path (`LG:1045`–`1073`) with `ced_tail = None`: `hc_mixes(h, attn_*) → (ap, ao, ac)`;
  `x = hc_pre_norm(h, pre, attn_norm)`; `h = hc_post(sum_ranks(attn(x, …)), h, ao, ac)`;
  `fp, fo, fc = hc_mixes(h, ffn_*)`; `h = hc_post(sum_ranks(ffn(hc_pre_norm(h, ap, ffn_norm), None)), h, fo, fc)`;
  returns `(h, fp)`, and `fp` is the next layer's `pre`. (The ffn's `hc_pre_norm` uses the **attention** mixes'
  `ap`, the attention's the previous `pre`: `LG:1065`.)
- **`hc_mixes`** (`LG:894`). The fused projection `fused_hc_projection` (`omlx:patches/deepseek_v41/hyper_connection.py:301`)
  only when `x.ndim == 4`, `x.shape[1] >= 2`, `x.shape[-2] == hc_mult == 4`, bf16, `fn` fp32 of shape
  `(24, 4 * dim)`, `4 * dim % PROJECTION_WIDTH_MULTIPLE` = 0 (`hyper_connection.py:287`) and the GPU is the default
  device; then `_hc_mix_weights` (an `mx.compile` graph; its `deepseek_v41_sinkhorn` kernel is recorded by a shadow
  run, 80 calls per chunk). Otherwise the `mx.compile`d `_hc_mixes`
  (an MLX fp32 matmul; the comment at `LG:895` is why the one-row case keeps a GEMV).
- **`hc_pre_norm`** (`LG:921`). The fused kernel `fused_hc_pre_norm` (`hyper_connection.py:193`) when `x.ndim == 4`, 4
  streams, `x.shape[-1] <= 8192`, bf16/fp16/fp32, `pre` fp32 of `x.shape[:-1]`, weight of `x.shape[-1]`, GPU; else
  `norm(hc_pre(x, pre), weight, eps)`.
- **`hc_post`** (`LG:946`). The fused kernel `fused_hc_post` (`hyper_connection.py:134`) when `x.ndim == 3`, `post` and
  `comb` fp32 of the expected shapes, same dtype for `x` and the residual, GPU; else the `mx.compile`d reference.
- **Leo's turns.** Where a chunk goes from one half-layer straight to the next, Leo runs `hc_post`, the projection of
  the next `hc_mixes`, the next `hc_pre_norm` and the act-quant of its result in two kernels, `leo_prefill_turn_project`
  and `leo_prefill_turn_norm` (`kernels/leo/prefill_turn/`; `docs/kernels.md`). They are not in the census and are
  byte-identical to what they replace. The census kernels remain at a chunk's first half and last update, before the
  Engram layers and in chunks of one row.
- **`sum_ranks`** (`LG:983`). `ref.sum_ranks` (`ref:__init__.py:302`): TpAllSum only for a single decode partial
  (`x.size == x.shape[-1]`), so a prefill partial `[1, L, 5120]` always takes `mx.distributed.all_sum(x, group)`
  (JACCL).

### Attention (`LG.Attention.__call__`, `LG:385`–`496`)

- **Input projections** (`LG:370`). `dense_a8_pair` (A8) first: A8 is off (see MoE), so it returns `None` and
  the projections run as `QuantizedProjection`s: act-quant of `x` (`quantize_activation`, the
  `v41_fp8_activation` kernel) then `project_quantized` twice (`wq_a`, `wkv`) when both have
  `quantize_input`; else plain `wq_a(x), wkv(x)`. `project_quantized` (`Q:255`): `mxfp8` projections try
  `mxfp8_gemv` (`omlx:patches/deepseek_v41/gemv.py:168`), which only takes 1, 4 or 5 rows, so at L ≥ 6 it returns
  `None` and `mx.quantized_matmul` runs.
- **Leo's activation and norm kernels.** Leo runs the act-quant of the inputs of `wq_b` and `wo_b` on
  `leo_prefill_round`, eight values per thread, and `q_norm` and `kv_norm` on `leo_prefill_norm`, one kernel for their
  ten ops (`kernels/leo/prefill_attn/`; `docs/kernels.md`). The act-quant of a half's input, for `wq_a` / `wkv` or the
  MoE, is part of the turn, or `leo_prefill_round`'s where there is none. They are not in the census and are
  byte-identical to what they replace. The indexer's own `wq_b` and the Engram keep `v41_fp8_activation`.
- **Window KV** (`LG:399`–`406`). `old_len = min(start, window_size, rows held in slot 1)` (host ints, `int(old.shape[1])`);
  `kv = concat(old[:, :old_len], new)` if `old_len` else `new`; slot 1 = `kv[:, -window_size:]` (128 rows).
  `new` is `pack_activation(rope(kv_norm(kv_input)))`.
- **Local window indices** (`LG:408`–`414`; device arrays, not host). `start == 0`: `local = max(positions - 127, 0) + arange(min(L, 128))`;
  `start > 0`: `positions - 127 + arange(128)`; `valid = (local >= max(0, start - old_len)) & (local <= positions)`;
  `idx = where(valid, local - (start - old_len), -1)`, shape `[1, L, 128]` (`[1, L, min(L,128)]` at `start == 0`).
  Chunk 0 (`start == 0`) and chunk 1 (`start > 0`) therefore build different graphs.
- **Compressor** (`Compressor.__call__`, `LG:228`; only `kv_source_layers`, whose `compress_ratios[layer]` is non-zero).
  Ratio 1: `norm(wkv(x))`, every row emitted. Ratio ≥ 2: `wkv`/`wgate` on `x` cast to fp32; `rem = start % ratio` pending
  rows from slots 4/5 are concatenated in front; `cutoff = (rows + rem) // ratio * ratio`; slots 4/5 =
  the rows after `cutoff`; `None` when `cutoff == 0`; else a softmax-gated sum over groups of `ratio`, then `norm`.
  The rope positions of the emitted rows are `range(kv_start // ratio * ratio, (kv_start + L) // ratio * ratio, ratio)`
  (`LG:438`), packed fp4 (group 16, e4m3 scale, `LG:444`), appended to slot 2 through `growth.append` (`LG:447`).
  Slot 2 starts as an empty packed array (`LG:425`).
- **Cache growth** (`growth.append`, `omlx:patches/deepseek_v41/growth.py:38`; `_capacity`, `growth.py:25`). An
  append of more than `_MAX_ROWS` = 64 rows (a prefill chunk) allocates one exact buffer of capacity
  `ceil(max(end, 256) / 256) * 256`; a shorter append double-buffers with `end + max(4096, end / 16)` capacity.
  No effect on values; Leo's `Cache` implements its own growth.
- **Index keys** (`Indexer.update_keys`, `LG:264`; only `kv_source_layers`). `previous = cache[3][:, :kv_start // ratio]`
  (or an empty packed array); if the compressor emitted rows: `pack_activation(rope(k_norm(wk(latent)), pos), bits=4)`,
  appended through `growth.append(cache, 3, …)`; `shared["index_k"] = cache[3]`. Layers that are not
  `kv_source_layers` reuse the previous source layer's `shared["kv"]`, `shared["idx"]`, `shared["index_k"]`,
  `shared["candidates"]` (the `shared` dict lives for one chunk).
- **Indexer query** (`Indexer.__call__`, `LG:337`). `q = wq_b(qr)`, RoPE (compressed theta), then `quantize_activation(…, bits=4)`;
  `weights = (weights_proj(x) * scale).astype(x.dtype).astype(fp32)`; then `select`.
- **Sparse attention choice** (`LG:451`–`487`), in order:
  1. `nax_packed_sparse_attention` (`PA:243`) → the NAX kernel `sparse_topk_attention_nax`
     (`omlx:patches/deepseek_v4/sparse_attention_nax.py:388`), after `deepseek_v41_unpack_kv_rows` (`PA:233`)
     decodes the window and **all** pooled rows to bf16. It returns `None` unless the device has NAX
     (`nax_sparse_attention_available`, `:379`), `L >= 16` (`MIN_ROWS`), window row width 528, pooled width 288,
     at least one pooled row and one selected index, `L * 512 >= pooled rows` (`PA:261`: a short chunk on a long
     context is cheaper on the native kernel), plus the checks of `sparse_topk_attention_nax` (`:411`–`441`):
     heads a multiple of 32 (`_HEADS_PER_GROUP`; a TP rank has exactly 32), `head_dim == 512`, bf16 q, one
     request, `ci` uint32. Ratio-0 layers have no pooled rows, so they never take it. Output is heads-major. Leo:
     this path runs `leo_prefill_attention` instead, which also does q's RoPE before it and the inverse RoPE and
     act-quant after it ("Output" below), with the three kernels' bytes (docs/kernels.md has the one condition, on
     subnormals in q); and layers 0 and 1 take it too from 16 rows, with placeholders for the pooled rows and the
     selection (`takes_nax`; docs/kernels.md, "Prefill window-only attention on the tensor unit").
  2. `attention_fast.packed_sparse_attention` (oMLX native C++): needs `length > 8`, `n_heads == 64`,
     `head_dim == 512`, bf16 and the symbol. A TP rank has 32 heads, so it **never runs** (the reduced model
     is also 32 heads per rank); a call to it would show in the native-kernel table.
  3. `K.packed_sparse_attention` (`K:372`). bf16 q → `rounded_packed_attention` (`PA:316`): the matrix kernel
     `fused_attention.fused_mma_attention` (`omlx:patches/deepseek_v41/fused_attention.py:193`) when `heads >= 8`,
     `dim <= 512`, `window_slots + pooled_slots >= 512` and `fused_attention.supported` (`:188`; it also picks the
     `gathered` variant when `L * (w + c) < nw + nc`); else the single-dispatch `_fused_attention` (`PA:376`) when
     `<= 2048` slots; else the three-kernel scores/values/merge path. Non-bf16 q takes the `attention_mma` + merge
     kernels at `K:392`–`429`. The census records `fused_mma_attention` in `longtail` (short chunks after 4,096
     rows): `deepseek_v41_decode_rows_f32` (`D`; grid `(nw + nc) * D / 8`, threadgroup 256) +
     `deepseek_v41_fused_attention`, or `deepseek_v41_decode_gather_f32` (grid `L * (w + c) * D / 8`) +
     `deepseek_v41_fused_attention_gathered`; the matrix kernel with `D = 512, HT = 8, SL = 32, T = bfloat16`, grid
     `(heads / 8 * SL * 32, L, 1)`, threadgroup `SL * 32`. The other scenarios' short chunks start at 0 and stay
     below 512 slots (`_fused_attention`); their long chunks take NAX on the compressed layers.
- **Leo unpacks a source layer's compressed rows once per chunk.** Stock unpacks all visible compressed rows in every
  layer. Layers 2–7, 8–13, 14–19 and 20–39 each read one source layer's rows, so a chunk unpacks them 4 times instead of
  38. The window rows differ in every layer and are still unpacked there. The attention reads the same bytes.
  - **How long the rows live.** The first tensor-unit attention that reads a source's rows leaves them in the chunk's
    `Shared::unpacked`, 1,024 bytes a row. The last layer that reads them (7, 13, 19 or 39) takes them out, and the next
    source layer clears the field in any case. Nothing lives on into another chunk. Two chunks in flight each hold their
    own: 277 MB together for 8K rows after 129K, 524 MB after 250K (calculated).
  - **What does not share.** A chunk too short for the tensor unit reads the packed rows. A batched prefill unpacks in
    every layer, because up to 8 deep parts would hold their rows at once, up to about 2 GB (calculated).

  In place (2026-12-24, two Macs, the 1214 weights, both ways in one process, six mirrored pairs a prompt; residuals, taps
  and cache equal in every pass on both ranks; 95 % intervals), change per pass:

  | Prefill | Unpackings | GPU busy, rank 0 | GPU busy, rank 1 | Wall |
  |---|---:|---:|---:|---:|
  | 8K rows after 129K | 76 → 8 | −17.2 ± 0.9 of 2,167 ms | −17.5 ± 1.0 of 2,169 ms | −17.9 ± 2.0 of 2,211 ms |
  | 2,000 rows after 129K | 56 → 7 | −10.5 ± 0.2 of 716 ms | −10.7 ± 0.7 of 716 ms | −8.0 ± 1.2 of 751 ms |
  | 512 rows after 129K | 56 → 7 | −11.0 ± 0.4 of 347 ms | −11.8 ± 0.6 of 349 ms | −11.8 ± 1.1 of 353 ms |
  | 8K rows, nothing cached | 76 → 8 | −0.7 ± 0.3 of 1,938 ms | −0.6 ± 1.9 of 1,939 ms | −0.5 ± 2.0 of 1,981 ms |

  The rows live longer, but no measured pass needs more memory. MLX's peak above the bytes live before the pass, unpacking
  in every layer and once: 5,553 and 5,553 MB for 8K rows after 129K, 2,155 and 2,087 MB for 2,000, 1,114 and 1,114 MB
  for 512, 5,085 and 5,085 MB for 8K with nothing cached. For 8K rows after 250K, 6,057 and 5,950 MB (one pair; the cached
  rows repeated to that length). The admission prices stay as they are. 16K rows were not measured.
- **Output** (`LG:492`–`496`). Inverse RoPE with act-quant (`rope(out, …, inverse=True, quantize=True,
  heads_major=…)`, the `v41_rope_activation` kernel when `LG:170`–`178` holds, else the reference), reshape to
  `[1, L, o_groups, -1]`, `mx.einsum("bsgd,grd->bsgr", grouped, wo_a.weight.reshape(…))` with the **bf16** `wo_a`
  (an MLX matmul; the decode path's MXFP8 copy is not used), `wo_b` (`QuantizedProjection`), giving the
  `[1, L, 5120]` partial. A TP rank's `o_groups` are 4 local groups. The einsum's matmul runs per group and MLX
  transposes its product back to rows; Leo's activation of `wo_b`'s input reads the product by group and writes it by
  row, without the copy between them.
- **Rope tables** (`rope`, `LG:158`; `_rope_table`, `LG:133`; `_rope_freqs`, `LG:74`). As for decode: cos/sin on the
  host in float64 rounded once to fp32, YaRN from `original_seq_len` / `compress_rope_theta` for compressed layers.
  For prefill the positions are `range(start, start + L)`, so the table covers the chunk's rows.

### Indexer selection (`Indexer.select`, `LG:302`; `K.packed_index_topk`, `K:1219`)

- **Split hook first** (`LG:305`): `ref.indexer_select` (`ref:__init__.py:437`) returns `None` without the split selection or when
  `q.shape[1] <= 8`; else `ref:prefill.index_select` (`ref:prefill.py:231`, see "Split selection"). A `None` falls through to stock.
- **Stock selection** (`LG:308`–`335`). Layers `<= candidate_source_layer` (`not 0 <= candidate_source_layer < layer`)
  scan every visible key: `K.packed_index_topk(q, key, weights, start, ratio, index_topk,
  block_count = candidate_topk_blocks if layer == candidate_source_layer else 0, block_size = candidate_block_size)`;
  layer 20 also stores `shared["candidates"]`. Layers after the candidate source score only candidate rows:
  `candidate_rows(shared["candidates"])` (`LG:292`: block id × `candidate_block_size` + arange, −1 stays −1), then
  `packed_index_scores(..., candidates)`, `count = min(index_topk, n)`; for `L <= 8` `index_select` (kernel), for a
  prefill: `argsort(-scores)[:count]`, `take_along_axis`, `where(valid, idx, -1)`, `sort`. Leo: `index_select` at every
  row count, the same ids.
- **Scan / tile / radix choice** (`packed_index_topk`, `K:1241`–`1274`). `width = keys.shape[1]`,
  `count = min(count, width)`, `visible = min(width, (start + L) // ratio)`,
  `block_count = min(block_count, ceil(width / block_size))`. **Radix** iff `L > 8 and count and block_count <= 2048
  and visible >= max(_RADIX_MIN_KEYS = 4096 (K:1033), count, block_count * block_size)`; then `_radix_index_topk`
  (`K:1180`) on `keys[:, :visible]`. Otherwise the tiled scan: `query_chunk_size = min(512, max(16, 2^20 / width))`,
  `chunk_size = min(262144 (524288 for one row), 2^20 / min(L, query_chunk_size))` (rounded to the block size when
  blocks are wanted), per tile `packed_index_scores(key_start=first)`, `_tile_topk` (`K:794`), `_merge_topk`;
  `async_eval` after every second chunk, and `mx.eval(*pending)` before the next batch.
- **Radix groups** (`K:1185`). `group = min(1024, max(1, 64 MiB / (4 * width)))` query rows per group; per group
  `packed_index_scores`, `_radix_topk` (the `deepseek_v41_radix_topk` kernel, `K:1047`), `valid = score > -inf`,
  `sort(where(valid, ids, -1))`, and for the candidate source layer `_tile_topk(..., force_latest=True)` of the
  block maxima; one group is in flight (`async_eval` / `eval`). Kernel counts therefore depend on `ceil(L / group)`.
  Leo groups the rows otherwise and prepares the keys once for all groups (see "Split selection"). It stores the scores
  as bf16, to which both scorers round them, and selects without a sort: `deepseek_v41_index_select` on the scores for
  the keys, and on the block maxima (`leo_index_block_max`, docs/kernels.md) for the blocks. The result is the same;
  the radix kernel is only the tests' reference.
- **Scores kernel choice** (`K.packed_index_scores`, `K:484`). The NAX scorer (`_nax_index_scores`, `K:457`:
  `deepseek_v41_unpack_index_keys` plus `indexer_scores_nax` from `omlx:patches/glm_moe_dsa/indexer_nax.py`, kernel
  `omlx_glm_dsa_indexer_scores_nax`) when `candidates is None`, `dim == 128`,
  `length >= 64` (`_NAX_INDEX_MIN_ROWS`, `K:443`), bf16 q and `nax_indexer_available()`; else the native
  `index_mma` kernel (`dim <= 128 and heads >= 8`; `head_split` when `heads >= 32`, so 16 columns per threadgroup) or
  `index`. Candidate scoring never takes NAX. Leo: it takes `leo_packed_index_nax_cand`, bit for bit the native scores
  (docs/kernels.md).
- **`_tile_topk` path** (`K:794`). `count > 2048`: sort-based (`argpartition`), no kernel; else the tile top-k kernel
  with `tile = max(32, next pow2 of min(width, tile_limit))`, `tile_limit = max(1024, 2 * count)` (4096 for one
  row), then `_merge_topk` rounds with fan-in 4 (`count <= 512`) or 2.

### MoE and gate (`LG.MoE.__call__` `LG:755`; `LG.Gate` `LG:723`; `LG.Expert` `LG:524`)

- **Gate** (`LG:723`–`742`). `raw = (x.astype(fp32) @ weight.astype(fp32).T) / gate_temp` (an MLX fp32 matmul over
  all L rows, replicated on both ranks; from 1,707 rows Leo's `leo_router` gives the same bytes from the bf16 operands,
  `docs/kernels.md`, "Prefill router"); score function from the config (`softmax` / `sigmoid` / `sqrtsoftplus`
  = `sqrt(logaddexp(raw, 0))`; the checkpoint uses `sqrtsoftplus`); `idx = argsort(-(scores + bias))[:, :, :6]`
  (a full sort of the expert axis, not a top-k kernel), `weights = take_along_axis(scores, idx)`, divided by
  `sum + 1e-20` when `norm_topk_prob`, times `route_scale` (1.5). Rank 0 and rank 1 route identically. Leo selects
  the six experts and their weights in one kernel, `leo_route_select` (`docs/kernels.md`, "Prefill routes"; the same
  bytes).
- **Sorted path** (`LG:764`): `x.shape[1] >= 32 and idx.size >= 64`, i.e. L ≥ 32 (6 routes per row). Then
  `order = argsort(flat idx)`, `inverse = argsort(order)`, the rows are gathered to route order
  (`routed_input[order // 6]`) and `Expert.__call__(selected, flat[order], weights[order], sorted_indices=True,
  input_quantized=…)`. Below that, the unsorted `Expert.__call__` runs on `idx` directly; at 1 ≤ L ≤ 8 that is the
  decode-sized branch of `LG:538`–`594`: rows `[L, 1, dim]`, `lhs_indices = arange(6 L) // 6`, unsorted
  `mx.gather_qmm`s and the SwiGLU kernel joined by the native `quant_fast.grouped_expert` (same kernels, one primitive;
  census scenarios `rows5`, `rows3`, `tail1`, `longtail`). Leo keeps the first `argsort`; `leo_route_scatter` writes
  the inverse and the sorted tokens, experts and weights in one pass.
- **Quantized input.** The activation is quantized once, before routing duplicates the rows (`LG:760`): the
  `v41_fp8_activation` kernel when `Expert.quantizes_input` (`LG:518`; all of `w1`, `w3` are `QuantizedProjection` with
  `quantize_input`). The routed experts take the already-quantized rows.
- **Expert block kind** (`LG:597`–`610`). `p._native_block_kind(x, True)` (`Q:241` → `SW:289`) for each of `w1`, `w3`, `w2`:
  `None` when `_nax_prefers_stock(x.shape[0])` (`SW:42`: `routes >= _NAX_STOCK_MIN_ROUTES` = 1024 **and**
  `is_nax_available()`), else `"mxfp4"` (`SW:242`: sorted, `group_size == 32`, `bits == 4`, mode `mxfp4`, uint32 weights,
  uint8 scales, no biases, and `quant_fast.has_symbol("mxfp4_gather_qmm_blocks")`) or `"affine"` (`Q:226`: sorted,
  routes ≥ 1024, `_affine_blocks_beat_stock()` (`Q:23`: the GPU generation `applegpu_gNN` is below 15),
  `group_size == 64`, bits in {2,3,4,6,8}, bf16/fp16 metadata, symbol). **On an NAX machine (the M5) a 4096-row
  chunk has 24,576 routes, so every projection takes `mx.gather_qmm` (`SW:337`, `sorted_indices=True`) and none of the
  native block kernels run.** The native `block_builder` + `*_gather_qmm_blocks` kernels run only for chunks with
  32 ≤ L ≤ 170 rows (routes < 1024). `_block_config(routes, kind)` (`SW:169`) picks `(bm, variant)`: (32, 2) from
  16,384 routes (mxfp4; 8,192 for affine) else (16, 1); `_build_mxfp4_blocks` (`SW:150`) builds the block list
  (`deepseek_v4_mxfp4_block_builder_e{NE}_bm{bm}`).
- **Leo's tensor-unit expert kernels.** Leo runs `leo_mlx::moe_nax` on every sorted chunk (L ≥ 32),
  including the 32–170-row range where oMLX uses native blocks (`kernels/leo/moe_nax/`, ported from
  `omlx/patches/m5_gather_qmm_nax.py`; `docs/kernels.md`). It is not in the census. It is byte-identical to
  MLX's segmented sorted kernel, but rounds differently from native blocks and MLX's sparse `gather_qmv` path. A one-threadgroup
  pre-pass cuts the sorted routes into single-expert row tiles. One kernel then computes gate and up together,
  reading the act-quantized token rows through the route → token map, so the `routed_input[order // 6]` copy is
  gone. Leo's wide SwiGLU (`leo_swiglu_fp8`, the census kernel's bytes) runs on its two outputs, and down is the plain
  sorted product. The row tile depends on the mean routes per expert (`Plan::pick`), with no cliff at 64, so
  stock's `bm = 32` at a 4095-row tail (and step 1's padding around it) no longer applies. Reading the packed weights
  directly in the tensor unit was slower (`docs/kernels.md`, "Experts straight from the packed weights").
- **Gate/up pairing** (`LG:619`–`687`). `pair = quant_fast.mxfp4_gather_qmm_pair_concat_blocks` only when `block_plan` is not
  `None`, the kind is `mxfp4`, `w1`/`w3` share `quantize_input` and `output_dims`, and the symbol exists; the
  `affine_..._pair_concat_blocks` twin for `affine`; else the third branch: `w1.project_quantized(inp, indices, True,
  None)` and `w3...` (two `mx.gather_qmm`). `gate`/`up` are slices of `pair` when it was used.
- **Down projection and SwiGLU** (`LG:688`–`711`). When `w2` is a `QuantizedProjection` with `quantize_input` and the
  shapes fit: `quantize_swiglu_activation(gate, up, weights, dtype, swiglu_limit = 10)` (the fused
  clamp / SiLU / route-weight / act-quant kernel; `quantize_paired_swiglu_activation` on `pair`) and
  `w2.project_quantized(y, indices, True, block_plan)`. Otherwise the float reference (`LG:704`–`711`).
- **Shared expert.** `self.shared_experts(quantized, input_quantized=True)` with `indices = None`: dense
  `project_quantized`; MXFP8 projections try `mxfp8_gemv` (1, 4 or 5 rows only, K a multiple of 256: `w1`/`w3` take its
  one-row kernel at L = 1, census `tail1`, and its 4/5-row kernel at L = 4, 5, census `rows5`), else
  `mx.quantized_matmul`.
- **A8 is off.** `a8_prefill` is `False` by default (`config.py:161`; `loading.py:226`, enabled only by an explicit
  setting and only if every rank votes yes), so `routed_experts_a8`, `shared_expert_a8`, `dense_a8` and
  `dense_a8_pair` return `None` and the A16 path above runs (`MoE._a8_min_tokens = None`, `LG:753`).
- **Combine** (`LG:794`–`797`). `combine_sorted_experts` (`omlx:patches/deepseek_v41/routing.py:30`, the
  `v41_unpermute_reduce` kernel) when the GPU is default, `shared` is 3-d and non-empty, `routed` and `shared`
  are bf16, `inverse` is uint32 1-d, `routed.shape == (inverse.size, 1, dim)` and `inverse.size == 6 * rows`;
  it sums the six routed rows and adds the shared row in fp32. Otherwise `routed[inverse].reshape(...)` and the
  fp32 sum of `LG:808`.
- **TP slice.** Each rank holds half of every expert's neurons and of the shared expert; the
  result is the partial that `sum_ranks` adds. The census runs rank 1's shards.

### Engram (prefill)

- **Hash and history on the host** (`EN.NgramHash.__call__`, `EN:112`). NumPy int64: token ids → compressed ids
  (`token_map`, built by `build_compressed_token_map`, `EN:16`), the previous `engram_max_ngram_size − 1`
  compressed ids come from cache slot 6 of layer 0 (`-1` when absent), image positions would stop the lookback,
  the multiplier/prime layout is derived from `engram_layer_ids` and the config. Output `[1, L, layers, heads]` ids
  plus the new history. Raises on a token id outside the map. Done for the whole chunk before the layers
  (`LG:1583`); in the pipeline for every chunk before the first layer (`ref:prefill.py:315`–`324`).
- **Dedupe and rows** (`Engram.__call__`, `EN:168`; `ST.dedupe_tuple_ids`, `ST:374`). For `ids` given
  (prefill), `dedupe_tuple_ids` returns the unique 24-id tuples and an inverse when there are more than 8 rows and
  duplicates exist; the embedding is read for the unique rows, `wkv` runs on **those rows** (`kv = self.wkv(rows)`, whose
  `mxfp8_gemv` takes its 4/5-row kernel when the tuples dedupe to 4 or 5 rows: census `repeat1`, `repeat2`), then
  `kv[inverse]`. A chunk of 2..=8 rows is not deduplicated and takes the row-by-row projection of `EN:186`–`196`
  (`mxfp8_gemv_each`, census `rows5`, `rows3`). `wkv` is full
  on every rank, in Leo too (the Engram split `ref.engram_split` needs `ids is None`, i.e. decode, `EN:170`–`175`, and
  so does `engram_combine`, `EN:201`). Gate and residual: the unfused fp32 graph of `EN:206`–`222` (RMS terms, signed-sqrt gate,
  `sigmoid(0.001)` at `dot == 0`), no fused kernel. Leo runs `kv[inverse]`, the gate and the residual as one kernel
  with the same bits, `leo_engram_gate` (docs/kernels.md, "Prefill Engram gate and residual").
- **Row reads** (`ST.DiskEngramEmbedding.__call__`, `ST:495`). With the SSD tables, the rows come from
  `embed._prefetched` when its requested ids equal `host` exactly (`np.array_equal`), else a synchronous
  `_read_rows` (`ST:462`). A resident table (`_resident`) has no reads. The reduced model's tables are SSD-backed:
  the scenario table above counts the chunk reads served from an embed's prefetch slot, and that is every read in
  every scenario **including `stock`**, because oMLX's own `EngramPrefetch` fills that slot too. It is therefore not
  evidence of the Engram carry; its evidence is the carry counts (same table, and below). The reads themselves are
  host work, not kernel calls. Leo: for a request prefilled alone on two ranks each rank reads about half of a chunk's
  distinct rows and two `all_gather`s (packed rows, then scales) join them (`prefill/engram/split.rs`).
- **EngramPrefetch order** (`LG:1621`–`1658`; `ST:523`). `prefetch = self._engram_prefetch` (set by `loading.py:316` when
  the model has Engram tables). Before the layers `prefetch.submit(layers[first].engram.embed, hashes[first])`
  (`LG:1637`); at each Engram layer `mx.async_eval(h, pre)` (so the GPU works while the read finishes),
  `layer.engram(h, hashes)`, then submit the **following** Engram layer's read, or, after the last one,
  `ref.engram_carry(self)` (`LG:1658`). `submit` skips tables with `_resident`, skips a read already
  installed with equal ids, and skips reads over `PREFETCH_BYTES` = 64 MiB (`ST:520`); one pending read at a
  time (`drain` before a new one). The whole loop is inside `prefetch.forward()`, whose exit drains.
  `LM.prefetch_engram` (`LG:1135`) is oMLX's own next-chunk announce and runs only from oMLX's prefill helper
  (`omlx/prefill_helper/adapters/deepseek_v41.py:148`); the reference runtime's Engram carry replaces it on the TP path.
- **Layers and streams.** The Engram runs before blocks 1 and 14 (`config.engram_layer_ids`), updating `h`
  (all four streams) before the block. The pipelined schedule does the same inside `_layers` (`ref:prefill.py:144`–`146`).

### Engram carry (`ref:prefill.py:35`–`82`)

- `stash_next_chunk` runs in `ref.prompt_chunk` (`ref:__init__.py:419`; when the carry is on) before the chunk's
  forward: it needs a hasher, a non-empty current and following chunk; history = slot 6 of layer 0 (or `-1`s of
  shape `(1, depth)`) plus the current chunk's compressed ids, last `depth` kept.
- `engram_carry` (called at `LG:1658`) reads the next chunk's first Engram table (`first` = `lm._next_engram(stage, -1)`,
  i.e. layer 1): only if that embed is a `DiskEngramEmbedding` with `_resident is None` and no read already
  installed, and `selected_bytes + host.nbytes <= PREFETCH_BYTES`; the read runs on one
  `ThreadPoolExecutor(max_workers=1)` and is installed into `embed._prefetched`. The embed compares ids on use
  and re-reads on any mismatch. `PREFETCH_BYTES` = 64 MiB (`ST:520`).
- **Leo** carries in the pipeline, across slices of one prompt: once a run has built its last Engram read, it stages the
  first reads of the next run's chunks (`pipeline.rs`, `carry`).
- **Census evidence.** Scenario `ref` has `stash_calls 2, stashed 1, carry_calls 2, carry_started 1`: two chunks go
  through `prompt_chunk`, only chunk 0 has a following chunk to stash, and its carry started one read of chunk 1's
  first table. The same counts are 0 in `stock` (no hook), `ref-pipeline`, `primer` and the other scenarios
  (`prefill_chunks` never calls `prompt_chunk`; the pipelined schedule's `_Reads` does the reads). A one-chunk prompt
  therefore never runs the carry.

### Pipelined prefill (`ref:prefill.py:85`–`172`, `286`–`352`)

- **When.** `ref.prefill_chunks` (`ref:__init__.py:446`) runs only with the pipelined schedule on and `pipelined_ok` (`ref:prefill.py:286`):
  no CED, `pipeline_size == 1`, a hasher, one cache entry per layer, `cache[0].batch_size == 1`. mlx-lm's
  `prompt` wrapper (`ref:prefill.py:429`) additionally needs one request prefilling, nothing decoding, a chunk that
  does not end its segment (`plan_rest`). Otherwise the sequential loop above runs with `prompt_chunk`.
- **Schedule.** `LAG = 20` layers (`:87`; Leo runs 1, see docs/ops.md section 5, "Tensor-unit attention on layers 0–1 and a shorter pipeline lag"): chunk k + 1 enters when chunk k has done `2 * LAG` half-layers
  (`done[active[-1][0]] >= 2 * LAG`, `:330`), at most two chunks active; each loop round takes one half-layer from each
  active chunk (`next(gen)`), submits it with `mx.async_eval(out)` (`:336`), and keeps at most **4** submitted half-layers
  pending: beyond that `mx.eval(lagged.popleft())` (`:338`–`339`). A chunk's generator yields `2 * n_layers + 1` times
  (attention sum, MoE sum, per layer; then h), and the chunk ends at `done == 2 * len(layers) + 1`.
  `mx.eval([item.state for item in rc])` at the end, inside `M._prefill_cache_scope()` (`:328`).
  Both ranks build the same order, so their JACCL sums pair up.
- **`_layers` equals `LG._forward`'s per-layer code**, split at the sums (`:131`–`172`): the Engram before layers
  1 / 14, `hc_mixes`, `hc_pre_norm`, `blk.attn(x, rc[i], shared, start)`, `blk.sum_ranks`, `hc_post`, ffn the same, and
  the per-layer cache bookkeeping (slot 0, slot 6 at layer 0, empty slots). `shared = {}` is one per chunk. The
  census checks that its kernel call signatures equal the sequential run's.
- **Engram reads** (`_Reads`, `:91`). All `(chunk, table)` reads of the request in pipeline order, one thread, at most
  `READS_AHEAD = 3` queued (`:88`); `take(k, i)` installs the read into the embed's `_prefetched` before layer `i` runs;
  `drain()` cancels the rest. Hashes of every chunk are computed up front (`:315`–`324`). Leo: a chunk starts a table's
  read four layers before the Engram layer (`ENGRAM_READ_AHEAD`), or on its first half; a split read starts after
  layer 0's two rank sums at the earliest (`read_half`).
- **Rows** (`:307`–`312`, `:347`–`350`). `rc = [item.extract(0) …]`, all offsets must be equal; afterwards
  `item.adopt_rows([row])` and `item.advance(len(ids))` once per chunk. The head is never built.
- **DSpark taps** (`:147`, `:362`) are off in the census. Leo takes them on the chunks that reach the last 128 rows: the
  mean over the streams of the input of layers 37, 38 and 39.

### Split selection and the NAX scorer (`ref:prefill.py:175`–`283`)

- **Entry** (`index_select`, `:231`). `rows = q.shape[1]`; `full = not 0 <= candidate_source_layer < layer`. Returns `None`
  (stock replicated selection) when `rows < SPLIT_MIN_ROWS` = 256 (`:177`) and not (`nax64 and full`); `ref.indexer_select`
  already returns `None` for `rows <= 8` and without the split selection.
- **Full-scan layers** (`:248`–`273`): `width = key.shape[1]`, `count = min(index_topk, width)`,
  `blocks = candidate_topk_blocks` (clipped to `ceil(width / block_size)`) on the candidate source layer else 0,
  `visible = min(width, (start + rows) // ratio)`. `radix = rows > 8 and count and blocks <= 2048 and visible >=
  max(K._RADIX_MIN_KEYS, count, blocks * block_size)` — stock's radix condition; if it fails (the **scan/tile**
  layers), `None`: the selection stays replicated and stock's `packed_index_topk` runs on both ranks.
  Otherwise `group_rows = min(1024, max(1, 2^26 / (4 * visible)))`, `groups = ceil(rows / group_rows)`,
  `a = ceil(groups / 2) * group_rows` (a multiple of stock's query group; rank 0 takes the larger half),
  `split = rows >= 256 and a < rows`. Not split and not `nax64`: `None`. With `nax64` (the NAX scorer, always on in the recorded prefill) a
  non-split radix layer is **replicated** (`lo, hi = 0, rows`) but still uses `_radix_nax64`.
- **Per-rank rows**: rank 0 `[0, a)`, rank 1 `[a, rows)` (`:266`), `start + lo` as the query start, the whole chunk's
  visible keys (`key[:, :visible]`). `_radix_nax64` (`:200`): stock's `_radix_index_topk` with
  `group = max(64, min(1024, 2^26 / (4 * keys)))` rows and every group scored by `_nax_scores` (`:190`): the NAX
  scorer whenever `q.shape[-1] == 128`, bf16 and `nax_indexer_available()` (then `K._nax_index_scores`, `key_start = 0`,
  no 64-row minimum), else the native `packed_index_scores`. Not bit-identical to stock (the NAX scorer's head order).
- **Leo's split and groups.** Leo splits a radix layer where the reference's split does (from 256 rows and two groups; a
  chunk of one group is little to score, and a split costs a gather), but evenly, at a multiple of the NAX scorer's
  32-row block. A rank unpacks the visible keys once and scores its rows in groups of 64 MiB of bf16 scores, rounded up
  to whole blocks, and at most 1,024 rows (`nax_group`; 256 rows or 66 MiB at 135,168 keys, where `group_rows` is 124):
  the scorer works in blocks, and a shorter one costs as much. Rounding up adds at most a quarter up to 262,144 keys.
  Past them it can nearly double a group: 33 rows become 64 at 1,016,800 keys, 124 MiB, the most up to 1,048,576 keys.
  Which rows the native scorer takes stays stock's choice up to 262,144 visible keys, from the shape of the whole chunk
  (`native_rows`): the last `rows mod group_rows` when they are fewer than 64. They are the chunk's last rows, on
  whichever rank has them. A row's score depends on that row, the key and the scorer only, so the ids and the blocks are
  those of stock's groups bit for bit (`prefill::pipeline::tests::radix_selection_edges`,
  `split_selection_matches_stock`, `split_keeps_the_native_rows`, `the_native_scorer_ends_at_262144_keys`).

  GPU time of the full-scan layers' scoring and selection on the rank that takes longer. "Before" is the reference's
  split with stock's groups and selection kernels (2026-12-24, one Mac, the selection alone, without the gathers; real
  queries and keys, equal bytes; 95 % intervals over 11 blocks of mirrored rounds):

  | Prefill | Before | Even split, keys unpacked once | And selection without a sort, bf16 scores |
  |---|---:|---:|---:|
  | 8K rows after 129K, every chunk, layers 2, 8, 14 and 20 | 205.5 ± 0.3 ms | 189.8 ± 0.2 ms | 163.6 ± 0.1 ms |
  | One full chunk after 205K, the same layers (keys repeated to that length) | 156.4 ± 0.4 ms | 146.8 ± 0.4 ms | 126.8 ± 0.2 ms |

  The even split makes the last rank slower on its own, because it takes over rows: 181.7 to 189.8 ms in the first line,
  before the selection without a sort. That is intended. Both ranks join their rows after every such layer, so the
  pass waits for the slower one, which had 2,232 of a full chunk's 4,096 rows on the ratio-2 layers there.

  In place, 8K rows after 129K (2026-12-24, two Macs, the 1214 weights, six mirrored pairs in one process, equal bytes;
  95 % intervals), change per pass:

  | GPU busy, rank 0 | GPU busy, rank 1 | Wall |
  |---:|---:|---:|
  | −44.6 ± 0.5 of 2,518 ms | −18.7 ± 3.8 of 2,497 ms | −41.1 ± 10.4 of 2,573 ms |

  This is with the two chunks in series on the GPU (docs/design.md), where one computes while the other's rank sums
  travel. Before that, both waited for their sums together: the same change saved 41.6 and 14.6 ms of GPU time, but the
  wall time stayed (−0.7 ± 7.0 ms). A cold 8K prompt, measured then, has few keys to score and changed in neither.
- **Past 262,144 visible keys Leo scores every row on the tensor unit.** Stock scores every row natively there, because
  its groups of 64 MiB of fp32 scores have fewer than 64 rows. Leo's groups have their own size, so that reason does not
  apply. The formula and the number formats are the same, but the heads are summed in another order: ids can differ from
  stock's where two scores are almost equal. The tests check it at 262,145, 524,288, 1,016,800 and 1,048,576 keys
  against stock's NAX scorer (`the_native_scorer_ends_at_262144_keys`, `selection_at_the_longest_context`). The times are
  below ("Leo's int8 scorer"). Served, reading 1M uncached tokens went from 709 to 349 s (docs/ops.md section 8, "Prompts up
  to 1M tokens").
  - **On the real model the two scorers gave the same result** (2026-12-25, two Macs, the 1214 weights, two natural texts of
    311,296 and 614,400 tokens). Both continued from the same cache at 262,144 tokens, each with its own ids from there on.
    ΔNLL is 0, with an interval of 0 to 0, over tokens 294,912 to 311,296 of both texts and 598,016 to 614,400 of the
    longer one; the limit set beforehand was ±0.005 nats per token. All 401,408 rows after token 262,144 have equal logprob
    bits and the same 512 ids in every layer. One row has one other candidate block among its 2,048 in layer 20.
  - **Their scores do differ, rarely.** On equal inputs 25 of 2.6 billion bf16 scores differed (the longer text, every 16th
    block of 32 rows in slices of those stretches), each by one bf16 step, none among the 512 best of its row. Each head's
    term is already rounded to bf16, so the fp32 sum of 32 of them is mostly exact in any order.
  - **This does not guarantee equal bytes.** It is two texts, and the tests have made-up inputs on which the ids differ.
  - **The comparison sees an error:** on the reduced model, one head's weight off by a factor of 1 + 2^-6 changed 25 % of the scores
    and every logprob.
- **Leo's int8 scorer.** On the radix branch Leo computes the NAX scorer's scores with `leo_index_int8_scores`
  (`kernels/leo/index_int8/`): the same bytes, with the dot products in int8 where that is exact.
  - **The guard.** An index query or key is 128 4-bit values with a power-of-two scale for each 32 of them. It fits when
    every value is m · 2^e, with whole numbers |m| ≤ 127 and one e from −60 to 50 for the vector. Nearly every vector does.
    One whose four scales lie far apart does not, and neither do NaN, infinities or subnormals.
  - **Why it is exact.** Take a query m · 2^e and a key n · 2^f. Every partial sum of their products is a whole number of
    units 2^(e+f), and at most 128 · 127² = 2,064,512 < 2^21 of them. fp32 holds 24 bits, so stock's fp32 sum never rounds.
    The int32 sum is the same whole number. Times 2^(e+f) it is stock's sum, before the first rounding to bf16. All that
    follows is stock's: relu, weight, rounding, the sum in head order.
  - **The fallback.** A simdgroup scores 32 rows × 32 keys, head by head. If one of the 32 query vectors or one of the 32
    keys does not fit, that head is multiplied in bf16, as stock does. The kernel holds both ways. The share of the
    (32 rows, head, 32 keys) blocks that fall back, on the queries and keys of 8K rows after 129K (2026-12-24): layer 2
    9.3 %, layer 8 4.1 %, layer 14 16.9 %, layer 20 1.5 %.
  - **Preparation.** Keys and queries are prepared once per chunk and layer, before the groups, not kept in the cache. It
    is little work beside the scores. In the cache the int8 keys would take memory for all four layers as long as
    the cache lives, and would have to follow every append, truncation and prefix-cache read.
  - **Memory.** 132 bytes per visible key and 4,224 per query row, beside the 256 bytes per key of the bf16 keys, while
    the layer is selected: 27 MB for 2,048 rows and 135,168 keys, 36 MB for 208,896 keys. At the longest context, for
    2,048 rows:

    | Keys | bf16 keys | int8 keys and scales | int8 queries | scores of a group | peak, measured | native scorer's |
    |---|---:|---:|---:|---:|---:|---:|
    | 524,288, ratio 2 | 134 MB | 69 MB | 9 MB | 67 MB (64 rows) | 0.42 GB | 0.24 GB |
    | 1,016,800, ratio 1 with blocks | 260 MB | 134 MB | 9 MB | 130 MB (64 rows) | 0.85 GB | 0.29 GB |
    | 1,048,576, ratio 1 with blocks | 268 MB | 138 MB | 9 MB | 67 MB (32 rows) | 0.66 GB | 0.30 GB |

    The peaks (2026-12-25, one Mac, MLX's active memory during the selection alone) are those of the keys, the queries and
    three groups: two are submitted, and the buffers of the one before them may not be back yet. Two chunks do not hold
    prepared keys at once: they run one layer apart, the full-scan layers are 6 apart, and the older chunk's half is
    drained before the younger one builds the same layer's.

  GPU time of the full-scan layers' scoring and selection with the two scorers, on the rank that takes longer, preparation
  and fallback included (2026-12-24, one Mac, the selection alone, without the gathers; real queries and keys, equal
  bytes; 95 % intervals over 10 blocks of mirrored rounds):

  | | bf16 scorer | int8 scorer | Saves |
  |---|---:|---:|---:|
  | 8K rows after 129K, every chunk, layers 2, 8, 14 and 20 | 163.5 ± 0.2 ms | 131.9 ± 0.4 ms | 31.6 ± 0.3 ms |
  | of it layer 2 | 32.7 ms | 26.9 ms | 5.8 ± 0.1 ms |
  | of it layer 8 | 32.4 ms | 25.5 ms | 6.9 ± 0.1 ms |
  | of it layer 14 | 32.4 ms | 27.5 ms | 5.0 ± 0.1 ms |
  | of it layer 20 | 66.0 ms | 52.1 ms | 13.9 ± 0.2 ms |
  | One full chunk after 205K, the same layers (keys repeated to that length) | 126.3 ± 0.2 ms | 103.7 ± 0.1 ms | 22.5 ± 0.2 ms |

  The scorer alone runs 1.27 times as fast. With the guard and the bf16 path taken out, which gives wrong scores, it would
  save another 9 ms in the first line. Preparing 135,168 keys and 2,048 query rows in int8 takes under 0.1 ms.

  Past 262,144 keys, against the native scorer that took every row there before: 2,048 query rows (one rank's half of a
  full chunk), scoring and selection with the preparation, wall time (2026-12-25, one Mac, unthrottled, the selection
  alone; made-up 4-bit keys and queries; six mirrored pairs in one process after a warm-up; 95 % intervals). "Fallback"
  is the share of the (32 rows, head, 32 keys) blocks multiplied in bf16:

  | Ratio, blocks | Keys | Native scorer | int8 scorer, no fallback | int8 scorer, 17 % fallback |
  |---|---:|---:|---:|---:|
  | 1, 2,048 candidate blocks | 300,000 | 456.2 ± 2.7 ms | 56.1 ± 0.5 ms | 64.1 ± 0.7 ms |
  | 1, 2,048 candidate blocks | 600,000 | 914.9 ± 0.2 ms | 113.8 ± 0.3 ms | 130.2 ± 0.6 ms |
  | 1, 2,048 candidate blocks | 1,048,576 | 1,594.9 ± 31.9 ms | 238.6 ± 0.7 ms | 261.3 ± 0.5 ms |
  | 2, none | 300,000 | 450.7 ± 2.7 ms | 54.6 ± 0.3 ms | 63.2 ± 0.8 ms |
  | 2, none | 524,288 | 789.5 ± 0.2 ms | 94.0 ± 1.1 ms | 109.9 ± 1.0 ms |

  The native scorer's times are those of the inputs without fallback; with the others they are within 1 %. Interpolated
  over an uncached prompt of 1,046,517 tokens, whose selections past 262,144 keys are 192 at ratio 1 and 384 at ratio 2,
  the native scorer takes 418 s and the int8 scorer 53 to 61 s: an estimate of 357 to 365 s saved. Served, it was 360 s.

  Groups of 32 rows are slower than those of 64, by 28 % at 600,000 keys and 23 % at 1,048,576 (without fallback); 128 rows
  gain less than 1 % over 64. `nax_group` gives 32 rows only from 1,016,801 keys on, which concerns layer 20 in the last 8
  chunks of the longest context: some 0.3 s of a whole prompt, for half the scores in memory.

  In place (2026-12-24, two Macs, the 1214 weights, both scorers in mirrored pairs in one process: nine after 129K, six of
  each other prompt; residuals, taps and cache equal in every pass on both ranks; 95 % intervals), change per pass:

  | Prefill | GPU busy, rank 0 | GPU busy, rank 1 | Wall |
  |---|---:|---:|---:|
  | 8K rows after 129K | −33.2 ± 0.3 of 2,474 ms | −33.5 ± 0.7 of 2,480 ms | −33.6 ± 0.7 of 2,534 ms |
  | 2,000 rows after 129K | −8.4 ± 0.3 of 736 ms | −8.4 ± 1.9 of 737 ms | −8.6 ± 0.7 of 765 ms |
  | 8K rows, nothing cached | +0.3 ± 0.7 of 2,005 ms | −0.6 ± 1.0 of 2,007 ms | −0.4 ± 1.4 of 2,048 ms |

  The prompt without a cache was measured twice. In the first run host-a's GPU became 7 % slower between two passes, for
  both scorers, and its interval was too wide to say anything (+9 ± 543 ms). The table has the second run.
- **Join** (`_gather_rows`, `:180`). Each rank's `[1, n, k]` int32 rows are padded with **−1** to `m = max(a, rows − a)`
  rows, `mx.distributed.all_gather(x[0])` → `[2m, k]`, then `concat(g[:a], g[m:m + rows − a])` (JACCL needs equal
  shapes). On the candidate source layer `shared["candidates"]` is joined the same way.
- **Candidate layers** (`:274`–`283`; layers after `candidate_source_layer`, 24–36). `candidates = idx.candidate_rows(...)`,
  `count = min(index_topk, n_candidates)`, `a = rows // 2`; rank 0 rows `[0, a)`, rank 1 `[a, rows)`; the native
  `packed_index_scores(q[lo:hi], key, weights[lo:hi], start + lo, ratio, candidates[lo:hi])` (Leo: its NAX twin and
  `index_select`, see above), then
  `argsort(-scores)[..., :count]`, `take_along_axis`, `where(valid, ·, −1)`, `sort`, and `_gather_rows` with the same
  `a`. One `all_gather` per candidate layer plus one per radix layer (two on the candidate source layer: ids and
  candidate blocks). The census (collective table) has 14 gathers of `[2048, 512]` int32 and 1 of `[2048, 1024]` over both
  chunks: the ids are 512 wide (`index_topk`), the candidate blocks are `min(candidate_topk_blocks,
  ceil(width / candidate_block_size))` wide (inferred from the call counts: 13 id gathers + chunk 0's block gather = 14 at
  512, chunk 1's block gather = 1 at 1024), not a constant 2048.
- **The NAX scorer** also changes the numerics (the NAX and native scorers sum the heads in a different order); both ranks run
  the same code on the same rows, so they stay bit-identical to each other.

### Machine facts that select branches

The probes behind the branches above (recorded values below). Leo runs on the M5 only and takes the NAX side without
probing:
- `omlx.custom_kernels.nax.is_nax_available()`: the NAX sparse attention, `_nax_prefers_stock` (MoE on `mx.gather_qmm`
  at ≥ 1024 routes), and the NAX scorer (`K.nax_indexer_available()`).
- `mx.device_info()["architecture"]` `applegpu_gNN`, via `Q._affine_blocks_beat_stock()` (false for g15 and later).
- `quant_fast.has_symbol(...)`: `mxfp4_gather_qmm_blocks`, `mxfp4_gather_qmm_pair_concat_blocks`,
  `affine_gather_qmm_blocks`, `affine_gather_qmm_pair_concat_blocks`, `grouped_expert` (1..=8 rows);
  `attention_fast.has_symbol("packed_sparse_attention")` (never reached on TP).
- `mx.default_device() == mx.gpu` in every fused-kernel guard above.

<!-- census:prefill-probes -->
| probe | recorded value |
|---|---|
| `attention.fast.has_symbol("packed_sparse_attention")` | `true` |
| `deepseek_v4.switch_layers._block_config(24576, 'affine')` | `[32, 2]` |
| `deepseek_v4.switch_layers._block_config(24576, 'mxfp4')` | `[32, 2]` |
| `deepseek_v4.switch_layers._block_config(954, 'mxfp4')` | `[16, 1]` |
| `deepseek_v4.switch_layers._nax_prefers_stock(24576)` | `true` |
| `deepseek_v4.switch_layers._nax_prefers_stock(954)` | `false` |
| `deepseek_v41.kernels._RADIX_MIN_KEYS` | `4096` |
| `deepseek_v41.kernels.nax_indexer_available()` | `true` |
| `deepseek_v41.quantization._affine_blocks_beat_stock()` | `false` |
| `ref.prefill.LAG` | `20` |
| `ref.prefill.READS_AHEAD` | `3` |
| `ref.prefill.SPLIT_MIN_ROWS` | `256` |
| `ref.prefill.prefill_chunks in-flight half-layers` | `4` |
| `mx.device_info()['architecture']` | `"applegpu_g17d"` |
| `omlx.custom_kernels.nax.is_nax_available()` | `true` |
| `quant_matmul.fast.has_symbol("affine_gather_qmm_blocks")` | `true` |
| `quant_matmul.fast.has_symbol("affine_gather_qmm_pair_concat_blocks")` | `true` |
| `quant_matmul.fast.has_symbol("grouped_expert")` | `true` |
| `quant_matmul.fast.has_symbol("moe_weighted_sum")` | `true` |
| `quant_matmul.fast.has_symbol("mxfp4_gather_qmm_blocks")` | `true` |
| `quant_matmul.fast.has_symbol("mxfp4_gather_qmm_pair_blocks")` | `true` |
| `quant_matmul.fast.has_symbol("mxfp4_gather_qmm_pair_concat_blocks")` | `true` |
<!-- /census:prefill-probes -->
