# Kernels (the census)

Leo runs the kernels of the reference runtime it was checked against (an earlier internal Python runtime on oMLX and
MLX), called as that runtime called them. The census, the kernel texts and the recorded calls, was generated once by
an earlier internal tool from that runtime and is now maintained here by hand:

- `kernels/omlx/`, `kernels/fused/`: each kernel's text as the census captured it. An `mx.fast.metal_kernel` has its
  body in `<name>.metal` and its header in `<name>.h`, or in the tree's `headers/` when several of its kernels have the
  same header (the manifest's `header` names the file). A window kernel (the fused-sum kernels) is one complete source
  in `<name>.metal`: oMLX's kernel as MLX generates it, with the fusion edits. `kernels/omlx/` is oMLX's text,
  verbatim (its `PROVENANCE.md`); `kernels/fused/` holds the reference runtime's kernels, most derived from oMLX's
  (its `PROVENANCE.md` lists the changes). The two trees share no file.
- `kernels/leo/`: Leo's own hand-written or ported kernels, outside the census; a ported kernel's subdirectory has a
  `PROVENANCE.md` (section "Leo's own kernels").
- `kernels/manifest.json`: every kernel and every call. Per kernel: `kind`, `origin` (`omlx` or `leo`), the file
  names, `input_names` / `output_names`, `ensure_row_contiguous`, `atomic_outputs`, `compile_options`, `defined_at`,
  `called_from` (call chains), and its `sha256`. A window kernel also has `role` (produce / consume), `edit_of` (the
  oMLX kernel its text comes from, written next to it) and `generated_with` (that kernel's template). Per part
  (`parts.decode`, ...): the level, provenance (MLX, oMLX and libmlx sha256, the JIT prefix sha256, oMLX's kernel-text
  hashes the fusion edits are anchored to, the model's config sha256), and the deduplicated calls. A call has the
  kernel; its inputs (name, shape, dtype; `src` when the input is a model parameter or another recorded call's output,
  with `layers.{L}` for the current layer; `value` for small host-built constants such as eps or the attention `meta`
  row); its outputs (name, shape, dtype; `unwritten` for placeholder outputs the kernel never writes, e.g.
  `gemv_fp8`'s `yb` at `NB = 0`, `mix_partial_b`'s `hout` at `POST = false`, `attn_in`'s `xn` when unused); and
  `template`, `grid`, `threadgroup`, `init_value` (window kernels: `count_per_tg`, `messages`). `at` lists where the
  call ran: `<step>:<stage>`, where the stage is `L<layer>`, `E<layer>` (the Engram before that layer), `head` or
  `top`. An array of plain values is written on one line. The graph primitives, the collectives and each step's counts
  are in the tables below, not in the manifests.

Source locations: `omlx:<path>:<line>` is a file of oMLX's `omlx/` package (v0.8.4); `ref:<path>:<line>` is the
reference runtime's Python package (`ref:ext/src/...` its native sources, now `crates/leo-mlx-sys/cpp/tp/`); `mlx:`
is MLX 0.32.5. The reference runtime is not public: its locations name where a call came from, nothing more.

How the census was recorded. Each part ran its scenario on one Mac and recorded every kernel call (text, arguments,
inputs and outputs), wrote the files and its manifest entry, and then replayed: it re-ran every recorded call from
the written files and the manifest alone, on the recorded inputs, and compared every written output bit for bit (a
window kernel's control words and send slot too). Any difference, a primitive with no known source, or a kernel with
no row in the tables below failed the run.

Keeping it in step by hand. Leo's tests compare every kernel definition with its manifest entry and every recorded
call with the call Leo builds (`definitions_match_manifest`, `calls_match_recorded_calls` and their kin), and the
reference replays check the outputs. A kernel's `sha256` is that of its specification with the texts inlined:
`sha256(json.dumps(spec, sort_keys=True))` in Python's default formatting, where `spec` is `{kind, name, input_names,
output_names, source, header ("" when none), ensure_row_contiguous, atomic_outputs, compile_options}` for a
`metal_kernel` and `{kind, name, source, role}` for a window kernel. Change a text, a name or a buffer list only
together with its manifest entry, recompute that `sha256`, and keep a window kernel's `[[host_name("...")]]` equal to
its name (the WindowKernel looks the function up by it).

The kernels of the operator probes are outside this census: `kernels/leo/probe/`, and the sources inside
`leo_model::probe` and `leo-rank`'s probes (docs/ops.md, "Decode operator profile"). No serving path builds them, and a
source-walk test keeps it so. Of the variants of production kernels only `given` (routes chosen beforehand), the relaunches
(another number of matrix rows per SIMD group and of threads per threadgroup), the lean mixes (recorded coefficients) and
the grouped MoE's `variant`s (other work items) claim the same output bytes, and the probe checks them.

## Decode (part `decode`)

**What is recorded.** One decode step of `LanguageModel._forward` with the reference runtime's fused decode block,
rank 1 of the reduced model (`<data>/models/dsv41-reduced/tp2-random`, `leo_paths::reduced_model()`). Every layer
goes through `fused.decode_block(fold=True, regrouped_up=True)`: the fused sums, the mixfold and the regrouped MoE up.
The step also covers the compressor, indexer and Engram folds, the Engram wkv split, the two-dispatch attention, the
vocabulary-split head, and the Engram CPU ops. The wide index scans and the NAX decode are out of Leo's scope. Four
steps are recorded:
- `short0` and `short1`: 6 prompt tokens, so the window is still filling and every compressed layer has fewer keys
  than `index_topk`;
- `long0` and `long1`: 1,100 prompt tokens, so the window is full and every compressed layer selects its top 512.

The ratio-2 compressor emits a row on odd positions only, so each pair of steps covers both parities.

Calls per step (`huge0` is part `decode_long`'s, below):

<!-- census:decode-steps -->
| step | part | position | kernel calls | `metal_kernel` | window kernel |
|---|---|---|---|---|---|
| `short0` | decode | 6 | 568 | 408 | 160 |
| `short1` | decode | 7 | 580 | 420 | 160 |
| `long0` | decode | 1100 | 568 | 408 | 160 |
| `long1` | decode | 1101 | 580 | 420 | 160 |
| `huge0` | decode_long | 66000 | 570 | 410 | 160 |
<!-- /census:decode-steps -->

**One Mac in place of the two-Mac transport:**
- The fused producers and consumers run in unit mode (the window kernel with a scratch window). A consumer's receive
  slot holds a peer message of bf16 −0.0 at its seq, so it reads sum = own partial, bit for bit.
- The collectives return the identity: TpAllSum and `sum_ranks` give the own partial, and the head's `all_gather`
  returns zeros for rank 0's half. The collective table below lists them; in the real step they are TpAllSum and
  JACCL `all_gather`.
- The fake `all_gather` adds a zeros node and a `Concatenate` at the head, one each per step. They are not in the
  two-Mac graph.

**Template values come from the reduced model.** It has 16 routed experts; the real model has 384. So `NE` and the
gate shapes in the recorded calls are the reduced model's. Every other dimension is the real model's. Leo takes
these values from `Config`, not from the manifest.

<!-- census:decode-kernels -->
| kernel | kind | origin | defined at | role | calls per step |
|---|---|---|---|---|---|
| `deepseek_v41_index_select` | metal_kernel | omlx | `omlx:patches/deepseek_v41/kernels.py:1150` | top-512 selection (`kernels.index_select`) | 8 |
| `deepseek_v41_packed_index_mma` | metal_kernel | omlx | `omlx:patches/deepseek_v41/kernels.py:363` | index scores of the visible keys / layer 20's candidates (`kernels.packed_index_scores`) | 8 |
| `deepseek_v41_tile_topk` | metal_kernel | omlx | `omlx:patches/deepseek_v41/kernels.py:687` | top-512 of a full scan + layer 20's candidate blocks (`kernels.packed_index_topk`) | 1 |
| `leo_fkc_custom_kernel_v41_decode_hc_post_4_5120_bfloat16_t_bfloat16_t_floatc_float_bfloat16_t` | window_kernel | leo (edit of `v41_decode_hc_post`) | `ref:fused.py:180` | `hc_post` + consumer prologue (`fused.consume_moe`) | 40 |
| `leo_fkc_custom_kernel_v41_decode_mix_partial_b_4_5120_24_80_t_bfloat16_t_float_bfloat16_t_floatc_float_floatc_float_bfloat16_t_bfloat16_t` | window_kernel | leo (edit of `v41_decode_mix_partial_b`) | `ref:fused.py:216` | `mix_partial_b` ffn + consumer prologue (`fused.consume_attn_partial`) | 40 |
| `leo_fkp_custom_kernel_v41_decode_gemv_fp8_m8g32_m8g32_5120_0_4096_float_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t_bfloat16_t` | window_kernel | leo (edit of `v41_decode_gemv_fp8_m8g32_m8g32`) | `ref:fused.py:196` | `gemv_fp8` wo_b + producer epilogue (`fused.produce_attn`) | 40 |
| `leo_fkp_custom_kernel_v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32_6_5120_1152_float_int32_tc_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t` | window_kernel | leo (edit of `v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32`) | `ref:fused.py:166` | `_DOWN` + producer epilogue (`fused.produce_moe`) | 40 |
| `leo_fold_attn_in_m8g32_m8g32` | metal_kernel | leo | `ref:fold/mixfold.py:191` | `attn_in` = `mix_final_b` ⊕ wq_a/wkv GEMV (`fold/mixfold.attn_in`) | 40 |
| `leo_fold_attn_pv_merge` | metal_kernel | leo | `ref:fold/attention.py:119` | `attn_pv` ⊕ `o_merge` (`fold/attention`) | 40 |
| `leo_fold_ffn_gate` | metal_kernel | leo | `ref:fold/mixfold.py:183` | `ffn_gate` = `mix_final_b` ⊕ router GEMV (`fold/mixfold.ffn_gate`) | 40 |
| `leo_fold_moe_up_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32` | metal_kernel | leo | `ref:fold/moe.py:57` | MoE up, regrouped (`fold/moe.moe_up`) | 40 |
| `leo_fp4_act` | metal_kernel | leo | `ref:fold/indexer.py:70` | fp4 act-quant of the index query (`fold/indexer.quantize_fp4`) | 8 |
| `v41_bf16_head_fp32_output` | metal_kernel | omlx | `omlx:patches/deepseek_v41/head.py:37` | head: this rank's vocabulary half (`head.project` → oMLX `head.project_logits`) | 1 |
| `v41_decode_attn_mid` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_layer.py:702` | `attn_mid` (`decode_fused.attn_mid`) | 40 |
| `v41_decode_attn_scores` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_layer.py:702` | `attn_scores` (`decode_fused.split_attention` → `fold/attention`) | 40 |
| `v41_decode_gemv_fp8_m8g32_m8g32` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_layer.py:702` | the oMLX text of the wo_b producer (only its generated source is used) | 0 |
| `v41_decode_hc_post` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_layer.py:702` | the oMLX text of the `hc_post` consumer (only its generated source is used) | 0 |
| `v41_decode_mix_partial_b` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_layer.py:702` | `mix_partial_b` attn (`fold/mixfold.mix_partial`); its text is also #11's | 40 |
| `v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_moe.py:1157` | the oMLX text of the `_DOWN` producer (only its generated source is used) | 0 |
| `v41_decode_woa` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_layer.py:702` | `woa` (`decode_fused.woa`) | 40 |
| `v41_decode_wqb_rope_m8g32` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_layer.py:702` | `wqb_rope` (`decode_fused.wqb_rope`) | 40 |
| `v41_fp8_activation` | metal_kernel | omlx | `omlx:patches/deepseek_v41/activation.py:112` | fp8 act-quant of a QuantizedProjection input (indexer `wq_b`; Engram `wkv` rows) | 10 |
| `v41_pack_kv_exact` | metal_kernel | omlx | `omlx:patches/deepseek_v41/packed_kv.py:86` | fp4 packing of the compressed KV row (cache slot 2) and the index key (slot 3) | 5 |
| `v41_rope_activation` | metal_kernel | omlx | `omlx:patches/deepseek_v41/activation.py:222` | RoPE of the compressed KV row (`decode_fused.compress_index`), of the index key and query | 13 |
<!-- /census:decode-kernels -->

### Primitives of the decode graph (`mx.export_to_dot`, all four steps)

`CustomKernel` nodes are the `metal_kernel` calls above, and `WindowKernel` nodes are the window kernels. Each
other primitive maps to its definition: MLX's headers, oMLX's `custom_kernels/*/csrc`, or the reference runtime's
native ops (`ref:ext/src`, now Leo's `crates/leo-mlx-sys/cpp/tp`). A `Compiled…` node is an `mx.compile` fusion of
the ops in its name, from the reference's and oMLX's compiled helpers (e.g. `fold/engram_split`'s gate and residual).
Most `Contiguous` nodes are the window kernels' `mx.contiguous` on every window-kernel input. `EngramHash` and
`EngramRows` are CPU-stream primitives (`ref:ext/src/engram.cpp`, now `cpp/tp/engram.cpp`). The census marks
primitives of oMLX's native C++ extensions `omlx`; the decode step has none.

<!-- census:decode-primitives -->
| primitive | kind | implemented at | nodes (all steps) |
|---|---|---|---|
| `Add` | mlx | `mlx:include/mlx/primitives.h:185` | 4 |
| `Arange` | mlx | `mlx:include/mlx/primitives.h:221` | 8 |
| `AsType` | mlx | `mlx:include/mlx/primitives.h:412` | 94 |
| `Broadcast` | mlx | `mlx:include/mlx/primitives.h:601` | 136 |
| `CompiledAddRsqrtAddRsqrtMultiplyMultiplyBroadcastMultiplyBroadcastEqualSigmoidBroadcastSignAbsBroadcastMaximumSqrtMultiplySigmoidSelect` | mlx | `mlx:include/mlx/primitives.h:654` | 8 |
| `CompiledAsTypeBroadcastBroadcastMultiplyAddAsType` | mlx | `mlx:include/mlx/primitives.h:654` | 8 |
| `CompiledAsTypeBroadcastMultiply` | mlx | `mlx:include/mlx/primitives.h:654` | 4 |
| `CompiledAsTypeBroadcastMultiplyAsTypeAsType` | mlx | `mlx:include/mlx/primitives.h:654` | 32 |
| `CompiledBitwiseOrBitwiseOrBitwiseOr` | mlx | `mlx:include/mlx/primitives.h:654` | 8 |
| `CompiledBroadcastBroadcastRightShiftBroadcastBitwiseAndAsType` | mlx | `mlx:include/mlx/primitives.h:654` | 8 |
| `CompiledBroadcastLeftShift` | mlx | `mlx:include/mlx/primitives.h:654` | 8 |
| `CompiledBroadcastMultiply` | mlx | `mlx:include/mlx/primitives.h:654` | 16 |
| `CompiledBroadcastMultiplyBroadcastAddRsqrtBroadcastMultiplyAsTypeBroadcastMultiplyAsType` | mlx | `mlx:include/mlx/primitives.h:654` | 24 |
| `CompiledBroadcastMultiplyMultiply` | mlx | `mlx:include/mlx/primitives.h:654` | 8 |
| `Concatenate` | mlx | `mlx:include/mlx/primitives.h:683` | 204 |
| `Contiguous` | mlx | `mlx:include/mlx/primitives.h:718` | 4000 |
| `CustomKernel` | custom | `mlx:include/mlx/fast_primitives.h:545` | 1656 |
| `Divide` | mlx | `mlx:include/mlx/primitives.h:920` | 6 |
| `EngramHash` | ref | `ref:ext/src/engram.cpp:156` | 4 |
| `EngramRows` | ref | `ref:ext/src/engram.cpp:195` | 8 |
| `Equal` | mlx | `mlx:include/mlx/primitives.h:988` | 4 |
| `Exp` | mlx | `mlx:include/mlx/primitives.h:1036` | 6 |
| `ExpandDims` | mlx | `mlx:include/mlx/primitives.h:1064` | 52 |
| `Flatten` | mlx | `mlx:include/mlx/primitives.h:1124` | 78 |
| `FromFP8` | mlx | `mlx:include/mlx/fast_primitives.h:394` | 8 |
| `Full` | mlx | `mlx:include/mlx/primitives.h:1176` | 64 |
| `Gather` | mlx | `mlx:include/mlx/primitives.h:1193` | 4 |
| `Greater` | mlx | `mlx:include/mlx/primitives.h:1235` | 4 |
| `GreaterEqual` | mlx | `mlx:include/mlx/primitives.h:1249` | 4 |
| `Matmul` | mlx | `mlx:include/mlx/primitives.h:1468` | 70 |
| `Max` | mlx | `mlx:include/mlx/primitives.h:1866` | 6 |
| `Multiply` | mlx | `mlx:include/mlx/primitives.h:1510` | 58 |
| `Pad` | mlx | `mlx:include/mlx/primitives.h:1593` | 4 |
| `QuantizedMatmul` | mlx | `mlx:include/mlx/primitives.h:1660` | 40 |
| `Reshape` | mlx | `mlx:include/mlx/primitives.h:1823` | 3700 |
| `Select` | mlx | `mlx:include/mlx/primitives.h:952` | 8 |
| `Slice` | mlx | `mlx:include/mlx/primitives.h:2109` | 1140 |
| `SliceUpdate` | mlx | `mlx:include/mlx/primitives.h:2154` | 4 |
| `Sort` | mlx | `mlx:include/mlx/primitives.h:2271` | 4 |
| `Split` | mlx | `mlx:include/mlx/primitives.h:2294` | 8 |
| `Squeeze` | mlx | `mlx:include/mlx/primitives.h:2389` | 70 |
| `StopGradient` | mlx | `mlx:include/mlx/primitives.h:2357` | 6 |
| `Subtract` | mlx | `mlx:include/mlx/primitives.h:2374` | 6 |
| `Sum` | mlx | `mlx:include/mlx/primitives.h:1860` | 64 |
| `Transpose` | mlx | `mlx:include/mlx/primitives.h:2487` | 70 |
| `Unflatten` | mlx | `mlx:include/mlx/primitives.h:2442` | 70 |
| `View float32` | mlx | `mlx:include/mlx/primitives.h:2466` | 8 |
| `View uint32` | mlx | `mlx:include/mlx/primitives.h:2466` | 8 |
| `WindowKernel` | custom | `ref:ext/src/window_kernel.cpp:129` | 640 |
<!-- /census:decode-primitives -->

### Collectives (one Mac: identity)

<!-- census:decode-collectives -->
| collective (one Mac: identity) | site | shape | dtype | calls per step |
|---|---|---|---|---|
| TpAllSum | `ref:fold/engram_split.py:104` | [5120] | bfloat16 | 2 |
| all_gather | `ref:head.py:74` | [1, 64640] | float32 | 1 |
<!-- /census:decode-collectives -->

### Host-side decisions of the decode step (not kernel calls)

These are made in Python and change which kernels run, or with which arguments. Leo has to make the same ones.
`DF` = `omlx:patches/deepseek_v41/decode_fused.py`, `LG` = `omlx:patches/deepseek_v41/language.py`,
`ref:` = the reference runtime's Python package.

- **Path choice.**
  - `LG.Block.__call__` (`LG:988`) takes the fused path only for one token of one request with no image mask, no CED
    tail and no verify state, and only when `DF.supported` (`DF:895`) holds: hc_mult 4, `dim % 1024`,
    `head_dim % 256` and `n_heads % 8` all zero, MXFP8 or affine projections with FP8-quantized inputs, supported
    expert formats, and a wo_a that round-trips exactly through MXFP8. The result is cached on the block.
  - `DF._woa_mxfp8` (`DF:80`) quantizes the bf16 `wo_a` to MXFP8 once per layer and keeps it only if dequantizing
    gives the same bits. Leo builds this copy at load.
  - `ref.fused_decode_block` needs the fused sums and a TP group on the block. `ref._one_token` gates the
    compressor and indexer folds; `engram_split` needs one token; `split_attention` needs the two-dispatch attention.
- **Embedding and streams** (`LG._forward`, `LG:1584`).
  - h = the token's embedding row repeated to `hc_mult` streams.
  - `pre` = one-hot on stream 0, fp32.
  - The Engram history comes from cache slot 6 of layer 0. In a decode step it is built by
    `ref.engram_decode` → `ref:engram.py` (CPU-stream hash and row reads; `LG:1579`); otherwise
    `NgramHash.__call__` (`omlx:patches/deepseek_v41/engram.py:112`) builds it.
  - The compressed token map comes from `build_compressed_token_map(tokenizer)` (`engram.py:16`).
- **Per layer, before its kernels.**
  - The Engram runs before blocks 1 and 14 (`config.engram_layer_ids`).
  - The reference's transport check runs at the start of the step (`LG:1570`): the transport's error state, a host read only.
- **RoPE tables** (`DF._cos_sin`, `DF:32`; `LG._rope_table`, `LG:133`; `LG._rope_freqs`, `LG:74`).
  - cos/sin for position `start` are computed on the host in float64 and rounded once to fp32. The frequencies
    come from the YaRN ramp, with base^e correctly rounded (mpmath).
  - Compressed layers (ratio > 0) use `compress_rope_theta` and `original_seq_len`; the others use `rope_theta`
    and no YaRN.
  - Tables are cached per position range. The compressed-row and index-key RoPE (`LG.rope`) use the positions of
    the emitted rows.
- **Window KV** (`DF.attention_core`, `DF:449`).
  - `old_len = min(start, window_size, rows held)`. The new packed row is appended and the last `window_size`
    (128) rows are kept in slot 1.
  - The window indices come from `DF._window_idx` (`DF:48`): a host numpy array, `old_len - window + 1 + i`, with
    −1 for missing rows, cached per `old_len`.
- **Compressor and indexer bookkeeping** (`DF.compress_index`, `DF:220`; `ref:fold/compressor.py`, `ref:fold/indexer.py`).
  - Ratio 0 layers have no compressed rows: empty pooled and index arrays.
  - Layers in `kv_source_layers` (2, 8, 14, 20) run the compressor. A ratio-2 layer keeps `start % ratio` pending
    projections in slots 4 and 5 and emits a row once `ratio` are pooled (softmax-gated sum). Ratio 1 emits every
    token.
  - Layers in `index_source_layers` (2, 8, 14, 20, 24, 28, 32, 36) run the indexer. Every other layer reuses the
    previous source layer's arrays through the per-step `shared` dict (`kv`, `idx`, `index_k`, `candidates`).
  - Layers up to `candidate_source_layer` (20) scan every visible key: `packed_index_topk`, `min(index_topk, n)`.
    Layer 20 also picks `candidate_topk_blocks` blocks of `candidate_block_size`. Layers after 20 score only those
    candidates (`index_select`).
  - Emitted rows: RoPE at their positions, then fp4 packing (group 16, e4m3 scale for KV; 4-bit for index keys),
    appended through `growth.append`.
  - The fp32 copies of the compressor's `wkv` / `wgate` (`ref:fold/compressor._weights32`) are made once per layer.
- **Cache growth** (`omlx:patches/deepseek_v41/growth.py:38`).
  - Slots 2 and 3 are double-buffered: a short append writes into the idle buffer.
  - A new buffer's capacity is `_capacity(end, rows)` (`growth.py:25`): `end + max(4096, end / 16)` rounded up to
    256, or exact for appends over 64 rows.
  - This is a memory decision with no effect on values. Leo's `Cache` implements its own growth.
- **Attention arguments** (`DF.split_attention`, `DF:193`; `ref:fold/attention.py`).
  - `meta = [w, cc, nw, nc, nb]` (window and selected counts, rows held), with `nb = max(1, (w + cc + 63) / 64)`.
  - Empty index or row arrays are replaced by the 8-element dummy (`DF._dummy`, `DF:71`).
  - Small constants are materialized once (`DF._const`, `DF:56`): eps, hc_eps, the scale `head_dim^-0.5`, route
    scale 1.5, SwiGLU limit 10. Inputs under 8 elements would be passed in constant address space.
- **Coefficients.** The 24 hc coefficients of `attn_in` / `ffn_gate` are split host-side into pre [4], post [4] and
  comb [16] (`ref:fused.decode_block`). They are slices, not kernels.
- **MoE routing** (inside `leo_fold_moe_up`): top-6 of the scores plus bias, the weights normalized and × 1.5.
  Both ranks route identically (replicated).
- **Engram split** (`ref:fold/engram_split.py`).
  - Rank r keeps the `wkv` rows of streams 2r and 2r+1 plus the value rows. The concatenation is made once per layer.
  - Each rank's two fp32 gates go out as 8 bytes in bf16 slots of a −0.0 payload, summed by one TpAllSum.
  - The gate and residual are `mx.compile`d graphs.
- **Head** (`LG._stage_output`, `LG:1206`; `ref:head.py`).
  - `norm(hc_pre(h, pre))`, then this rank's half of the head rows (`head.weight[r V/2 : (r+1) V/2]`, made
    contiguous once at install).
  - The halves are joined in rank order after JACCL `all_gather`.
- **Submission cadence.** `async_eval(h, pre)` after every `DECODE_EVAL_EVERY` = 8 layers (`LG:1695`).
- **Cache offsets.** After each layer, slot 0 = `[start + 1]` (int32), and empty slots are filled with zero-row
  packed arrays (`LG:1699`-`1714`).

## Decode past one top-k tile (part `decode_long`)

**What is recorded.** The same decode step as above (the fused decode block, rank 1, one Mac), once, at position
66,000: the census prefilled a random 66,000-token prompt in 4,096-row chunks (not recorded) and recorded step
`huge0`. Layer 20 (ratio 1) then has 66,001 visible keys, so its candidate search
(`kernels._tile_topk(block_size=8, force_latest=True)`, count 2,048) covers 8,251 blocks in 3 tiles of 4,096, and
`deepseek_v41_sorted_topk_merge` merges their winners: grouped, FANIN 2, first 3 runs in 2 groups, then 2 runs. The
other selections stay on their single-chunk paths (`index_select` of the top 512). A 524,288-key scan chunk
(`packed_index_topk`'s `key_start`, tile top-k `offset`, the pair merge) needs a context of over 524K tokens and is
not recorded; Leo ports that path from stock and tests it against exact references. `parts.decode` is unchanged.

<!-- census:decode-long-kernels -->
| kernel | kind | origin | defined at | role | calls per step |
|---|---|---|---|---|---|
| `deepseek_v41_index_select` | metal_kernel | omlx | `omlx:patches/deepseek_v41/kernels.py:1150` | top-512 selection (`kernels.index_select`) | 8 |
| `deepseek_v41_packed_index_mma` | metal_kernel | omlx | `omlx:patches/deepseek_v41/kernels.py:363` | index scores of the visible keys / layer 20's candidates (`kernels.packed_index_scores`) | 8 |
| `deepseek_v41_sorted_topk_merge` | metal_kernel | omlx | `omlx:patches/deepseek_v41/kernels.py:759` | merge of tile top-k winners past one tile (`kernels._merge_topk`) | 2 |
| `deepseek_v41_tile_topk` | metal_kernel | omlx | `omlx:patches/deepseek_v41/kernels.py:687` | top-512 of a full scan + layer 20's candidate blocks (`kernels.packed_index_topk`) | 1 |
| `leo_fkc_custom_kernel_v41_decode_hc_post_4_5120_bfloat16_t_bfloat16_t_floatc_float_bfloat16_t` | window_kernel | leo (edit of `v41_decode_hc_post`) | `ref:fused.py:180` | `hc_post` + consumer prologue (`fused.consume_moe`) | 40 |
| `leo_fkc_custom_kernel_v41_decode_mix_partial_b_4_5120_24_80_t_bfloat16_t_float_bfloat16_t_floatc_float_floatc_float_bfloat16_t_bfloat16_t` | window_kernel | leo (edit of `v41_decode_mix_partial_b`) | `ref:fused.py:216` | `mix_partial_b` ffn + consumer prologue (`fused.consume_attn_partial`) | 40 |
| `leo_fkp_custom_kernel_v41_decode_gemv_fp8_m8g32_m8g32_5120_0_4096_float_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t_bfloat16_t` | window_kernel | leo (edit of `v41_decode_gemv_fp8_m8g32_m8g32`) | `ref:fused.py:196` | `gemv_fp8` wo_b + producer epilogue (`fused.produce_attn`) | 40 |
| `leo_fkp_custom_kernel_v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32_6_5120_1152_float_int32_tc_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t` | window_kernel | leo (edit of `v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32`) | `ref:fused.py:166` | `_DOWN` + producer epilogue (`fused.produce_moe`) | 40 |
| `leo_fold_attn_in_m8g32_m8g32` | metal_kernel | leo | `ref:fold/mixfold.py:191` | `attn_in` = `mix_final_b` ⊕ wq_a/wkv GEMV (`fold/mixfold.attn_in`) | 40 |
| `leo_fold_attn_pv_merge` | metal_kernel | leo | `ref:fold/attention.py:119` | `attn_pv` ⊕ `o_merge` (`fold/attention`) | 40 |
| `leo_fold_ffn_gate` | metal_kernel | leo | `ref:fold/mixfold.py:183` | `ffn_gate` = `mix_final_b` ⊕ router GEMV (`fold/mixfold.ffn_gate`) | 40 |
| `leo_fold_moe_up_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32` | metal_kernel | leo | `ref:fold/moe.py:57` | MoE up, regrouped (`fold/moe.moe_up`) | 40 |
| `leo_fp4_act` | metal_kernel | leo | `ref:fold/indexer.py:70` | fp4 act-quant of the index query (`fold/indexer.quantize_fp4`) | 8 |
| `v41_bf16_head_fp32_output` | metal_kernel | omlx | `omlx:patches/deepseek_v41/head.py:37` | head: this rank's vocabulary half (`head.project` → oMLX `head.project_logits`) | 1 |
| `v41_decode_attn_mid` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_layer.py:702` | `attn_mid` (`decode_fused.attn_mid`) | 40 |
| `v41_decode_attn_scores` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_layer.py:702` | `attn_scores` (`decode_fused.split_attention` → `fold/attention`) | 40 |
| `v41_decode_gemv_fp8_m8g32_m8g32` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_layer.py:702` | the oMLX text of the wo_b producer (only its generated source is used) | 0 |
| `v41_decode_hc_post` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_layer.py:702` | the oMLX text of the `hc_post` consumer (only its generated source is used) | 0 |
| `v41_decode_mix_partial_b` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_layer.py:702` | `mix_partial_b` attn (`fold/mixfold.mix_partial`); its text is also #11's | 40 |
| `v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_moe.py:1157` | the oMLX text of the `_DOWN` producer (only its generated source is used) | 0 |
| `v41_decode_woa` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_layer.py:702` | `woa` (`decode_fused.woa`) | 40 |
| `v41_decode_wqb_rope_m8g32` | metal_kernel | omlx | `omlx:patches/deepseek_v41/decode_layer.py:702` | `wqb_rope` (`decode_fused.wqb_rope`) | 40 |
| `v41_fp8_activation` | metal_kernel | omlx | `omlx:patches/deepseek_v41/activation.py:112` | fp8 act-quant of a QuantizedProjection input (indexer `wq_b`; Engram `wkv` rows) | 10 |
| `v41_pack_kv_exact` | metal_kernel | omlx | `omlx:patches/deepseek_v41/packed_kv.py:86` | fp4 packing of the compressed KV row (cache slot 2) and the index key (slot 3) | 2 |
| `v41_rope_activation` | metal_kernel | omlx | `omlx:patches/deepseek_v41/activation.py:222` | RoPE of the compressed KV row (`decode_fused.compress_index`), of the index key and query | 10 |
<!-- /census:decode-long-kernels -->

<!-- census:decode-long-primitives -->
| primitive | kind | implemented at | nodes (all steps) |
|---|---|---|---|
| `Add` | mlx | `mlx:include/mlx/primitives.h:185` | 1 |
| `Arange` | mlx | `mlx:include/mlx/primitives.h:221` | 2 |
| `AsType` | mlx | `mlx:include/mlx/primitives.h:412` | 19 |
| `Broadcast` | mlx | `mlx:include/mlx/primitives.h:601` | 29 |
| `CompiledAddRsqrtAddRsqrtMultiplyMultiplyBroadcastMultiplyBroadcastEqualSigmoidBroadcastSignAbsBroadcastMaximumSqrtMultiplySigmoidSelect` | mlx | `mlx:include/mlx/primitives.h:654` | 2 |
| `CompiledAsTypeBroadcastBroadcastMultiplyAddAsType` | mlx | `mlx:include/mlx/primitives.h:654` | 2 |
| `CompiledAsTypeBroadcastMultiply` | mlx | `mlx:include/mlx/primitives.h:654` | 1 |
| `CompiledAsTypeBroadcastMultiplyAsTypeAsType` | mlx | `mlx:include/mlx/primitives.h:654` | 8 |
| `CompiledBitwiseOrBitwiseOrBitwiseOr` | mlx | `mlx:include/mlx/primitives.h:654` | 2 |
| `CompiledBroadcastBroadcastRightShiftBroadcastBitwiseAndAsType` | mlx | `mlx:include/mlx/primitives.h:654` | 2 |
| `CompiledBroadcastLeftShift` | mlx | `mlx:include/mlx/primitives.h:654` | 2 |
| `CompiledBroadcastMultiply` | mlx | `mlx:include/mlx/primitives.h:654` | 4 |
| `CompiledBroadcastMultiplyBroadcastAddRsqrtBroadcastMultiplyAsTypeBroadcastMultiplyAsType` | mlx | `mlx:include/mlx/primitives.h:654` | 3 |
| `CompiledBroadcastMultiplyMultiply` | mlx | `mlx:include/mlx/primitives.h:654` | 2 |
| `Concatenate` | mlx | `mlx:include/mlx/primitives.h:683` | 45 |
| `Contiguous` | mlx | `mlx:include/mlx/primitives.h:718` | 1000 |
| `CustomKernel` | custom | `mlx:include/mlx/fast_primitives.h:545` | 410 |
| `EngramHash` | ref | `ref:ext/src/engram.cpp:156` | 1 |
| `EngramRows` | ref | `ref:ext/src/engram.cpp:195` | 2 |
| `Equal` | mlx | `mlx:include/mlx/primitives.h:988` | 1 |
| `ExpandDims` | mlx | `mlx:include/mlx/primitives.h:1064` | 13 |
| `Flatten` | mlx | `mlx:include/mlx/primitives.h:1124` | 18 |
| `FromFP8` | mlx | `mlx:include/mlx/fast_primitives.h:394` | 2 |
| `Full` | mlx | `mlx:include/mlx/primitives.h:1176` | 14 |
| `Gather` | mlx | `mlx:include/mlx/primitives.h:1193` | 1 |
| `Greater` | mlx | `mlx:include/mlx/primitives.h:1235` | 1 |
| `GreaterEqual` | mlx | `mlx:include/mlx/primitives.h:1249` | 1 |
| `Matmul` | mlx | `mlx:include/mlx/primitives.h:1468` | 16 |
| `Multiply` | mlx | `mlx:include/mlx/primitives.h:1510` | 10 |
| `Pad` | mlx | `mlx:include/mlx/primitives.h:1593` | 1 |
| `QuantizedMatmul` | mlx | `mlx:include/mlx/primitives.h:1660` | 10 |
| `Reshape` | mlx | `mlx:include/mlx/primitives.h:1823` | 922 |
| `Select` | mlx | `mlx:include/mlx/primitives.h:952` | 2 |
| `Slice` | mlx | `mlx:include/mlx/primitives.h:2109` | 298 |
| `Sort` | mlx | `mlx:include/mlx/primitives.h:2271` | 1 |
| `Split` | mlx | `mlx:include/mlx/primitives.h:2294` | 2 |
| `Squeeze` | mlx | `mlx:include/mlx/primitives.h:2389` | 16 |
| `Sum` | mlx | `mlx:include/mlx/primitives.h:1860` | 10 |
| `Transpose` | mlx | `mlx:include/mlx/primitives.h:2487` | 16 |
| `Unflatten` | mlx | `mlx:include/mlx/primitives.h:2442` | 16 |
| `View float32` | mlx | `mlx:include/mlx/primitives.h:2466` | 2 |
| `View uint32` | mlx | `mlx:include/mlx/primitives.h:2466` | 2 |
| `WindowKernel` | custom | `ref:ext/src/window_kernel.cpp:129` | 160 |
<!-- /census:decode-long-primitives -->

<!-- census:decode-long-collectives -->
| collective (one Mac: identity) | site | shape | dtype | calls per step |
|---|---|---|---|---|
| TpAllSum | `ref:fold/engram_split.py:104` | [5120] | bfloat16 | 2 |
| all_gather | `ref:head.py:74` | [1, 64640] | float32 | 1 |
<!-- /census:decode-long-collectives -->

## Prefill short-chunk kernels

On a short chunk stock runs a few kernels that long chunks never reach. The prefill census
(`kernels/manifest-prefill.json`, `docs/kernels-prefill.md`) first recorded 4096- and 2047-row chunks only. Later
short-chunk scenarios brought in `v41_mxfp8_gemv_rows` / `v41_mxfp8_gemv_one_row` (`gemv.mxfp8_gemv`) and
`deepseek_v41_sinkhorn_lanes`, and the scenario `longtail` (short chunks after a full one) brought in
`fused_attention.fused_mma_attention`.

- `fused_mma_attention` runs as stock: `kernels::prefill_attn::mma` (`deepseek_v41_decode_rows_f32` +
  `deepseek_v41_fused_attention`, or `deepseek_v41_decode_gather_f32` + `deepseek_v41_fused_attention_gathered`
  when `L · (W + C) < NW + NC`), chosen by `AttnKernels::attention` with stock's conditions (no tensor-unit path,
  ≥ 8 heads and a multiple of 8, bf16 q, dim ≤ 512, window + selected slots ≥ 512).
- `mxfp8_gemv` runs as stock: every MXFP8 projection of the attention side (`wq_a`, `wkv`, `wq_b`, `wo_b`, the
  indexer's `wq_b`) goes through `kernels::prefill_ffn::Mxfp8Gemv::project` (`prefill::index::project`), which takes
  the gemv kernels on 1, 4 or 5 rows and `quantized_matmul` otherwise, as `mxfp8_gemv` decides.
- The per-row Sinkhorn kernel stays the one substitute, for every row count, because it is measured bit-equal to
  stock's short-chunk kernel on every recorded shape. Each kernel has one path; there is no switch by row count.

The prefill attention oracle bundle (`tests/refs.lock` `prefill_attn`; the long run's chunks of 5, 4 and 1 rows at starts 4396,
4401 and 4405, on layers 0, 2, 20 and 24) checks them against stock: every attention output, projection, partial,
slot and h of all 41 full entries is byte-equal, including the 9 short-chunk entries on `fused_mma_attention` (2
with all rows decoded, 7 gathered) (`prefill::attn::tests::core_and_half_match_omlx_bundle`,
`kernels::prefill_attn::attn::tests::attention_matches_omlx_bundle`). The 4 window-only entries of 16 rows or
more (layer 0 of s2, s3 and the long run's chunks 0 and 1) are the exception: see the next section.

| shapes where stock runs it | stock kernel | in the census | Leo's attention side runs | measured against stock |
|---|---|---|---|---|
| ≤ 64 rows (`hyper_connection.sinkhorn`) | `deepseek_v41_sinkhorn_lanes` | yes | `deepseek_v41_sinkhorn` | bit-equal (the lanes repeat the per-row serial sums; checked in oMLX on 1, 5, 15 and 64 rows, and on the bundle's 1- to 15-row chunks). |

## Pipelines built at load

MLX compiles a kernel's source when it first encodes it for a set of template values and input types, and keeps the
pipeline for the process. A compile takes some 30 ms (the MoE kernels 40, `leo_index_ragged_full` 170), 0.3 ms when the
system's shader cache still holds it. The first decode call with a new row count therefore stalled every stream of the
call: a verify of a new row count from 17 built 7 to 11 pipelines. A prefill chunk of a new length built five, some
60 ms before the first token when served (docs/ops.md), and most prompts end with such a chunk.

**Rule.** A count that changes while serving (rows, streams, a ring's length, a position) is either read at run time, from
`<input>_shape` or from an input of 8 elements or more (MLX binds fewer as another type, so another pipeline; "Counts
read at run time" below lists them), or it is a template value whose every served value the load step builds. The tests
below fail otherwise; a call of a new form gets a line in `served::calls` or, for a prefill, in `served::prefill`.

**The load step** (`leo_model::served`; the server calls it before it takes requests, and other programs that load a
model do not pay for it):

- It builds the lazy graphs of the calls themselves on zeros, in `leo_mlx::pipelines::collect`: the decode calls
  (`decode_lazy`, `decode_batch`, `verify_batch`, the draft passes and the server's picks) and the prefills
  (`prefill_taps`, `prefill_replay`, `prefill_replay_hit`, `prefill_batch` and, with a router bias for image rows,
  `prefill_spans`). Nothing is evaluated in there: no Engram row is read, and the prefill's reader stages none
  (`PrefillEngram::stage`); no sequence number is taken, nothing sent. `served::calls` and `served::prefill` name the
  forms: row counts, contexts, picks.
- Each kernel those graphs call is built without a dispatch. Threads compile them on the Metal device first, because
  MLX holds one lock for a whole compile; MLX then takes them from the system's cache.
- MLX's own operations choose their pipelines while they are encoded, by shapes, strides and function constants. The
  distinct ones of those graphs are copied and run once, with zeros in place of any input that another primitive makes.
  `contiguous` and slice updates also copy or not by the state of a buffer, so both ways are taken.

Load times: docs/ops.md, "Pipelines at load".

**The tests.** `dspark::tests::pipelines` records every pipeline that MLX selects (`leo_mlx::test::pipelines_record`)
and fails, naming the kernel and the call, if a decode call selects one that the load step did not build. The routine
test takes one new verify and one new draft row count; the long ones take 1 to 8 streams, 1 to 32 verify rows, 1 to 40
draft rows, every kind of pick, filling and full windows, prompt taps of 1 to 4,096 rows, contexts to 131,073 tokens,
and wide verifies with and without the tensor unit. Routine and long ones run a sampled request alone (docs/dspark.md
section 5, "Drafting by survival") at 2 to 5 verify rows while its window fills and after, its blocks from the shortlist
with either head and from the whole vocabulary, and whole cycles of groups whose sampled requests go from blocks 4 deep,
from the shortlist or not, to 3 deep: three streams in the routine test, 2 to 8 of every kind of pick in the long one.
`prefill::pipelines` does the same for
prefills, as one of two ranks (split selection and Engram reads): the routine test takes a few lengths of each kind; the
long ones cold prompts of some 160 lengths from 1 to 9,000 rows, 22 row counts after each of 35 contexts to 600,000
tokens, the replay after a hit alone, with new rows and with the first new chunk in one forward, batched prefills of 2 to
8 parts, and image rows. Many of the lengths are random, so no form was built from them.
`crates/leo-rank/tests/pipelines.rs` does it for `RankModel`'s requests on one rank's half of the head.

What depends on a served count and is built for each value:

| Kernels | By |
|---|---|
| `v41_decode_moe_gate` | rows 1 to 32 (verify), 2 to 40 (draft): they size register arrays |
| `leo_moe_grouped_shared_up`, `_down` | verify rows 3 to 8, to 32 off the tensor unit: the tiles' vector masks |
| `leo_native_shared_up`, `_down` | verify rows up to 16, or more: two tile sizes |
| `leo_head_rows`, `v41_bf16_head_fp32_output` | rows of one head pass, 1 to 24 |
| `v41_mxfp8_gemv_*`, `v41_decode_*_nb`, `leo_tile_*`, `leo_moe_rows_*` | rows 1 to 8 |
| `leo_draft_pair`, `leo_draft_woa_rows` | rows of one stream's draft, 2 to 5: they size register arrays |
| `leo_verify_fold_pair`, `leo_verify_fold_gate`, `_gate_inline` | verify rows 2; 2 and 3; 4 and 5: they size arrays |
| `leo_sample_*` | fewer than 8 rows, drafts or streams, or more: the type of their small inputs |
| `leo_draft_last` | one row, or more: the type of the streams' weights |
| `leo_source_proj`, `leo_batch_project` | the token rows per read of the weights: 2, 4 or 8 |
| `deepseek_v41_tile_topk`, `_sorted_topk_merge`, `leo_verify_fold_pv_merge` | context length, by its power of two |

In a prefill, by the rows of the chunk unless the table says otherwise:

| Pipelines | By |
|---|---|
| `deepseek_v41_online_fused` | fewer than 16 rows: `NB`, 1 to 16 blocks of 32 selected slots, which follow the context up to 767 tokens |
| `deepseek_v41_tile_topk` | `TILE`, `THREADS`: keys or blocks, by their power of two from 32; past 1,024 keys only for a query group of one row |
| `deepseek_v41_sorted_topk_merge` | `GROUPED`, `FANIN`: more than one tile, more than one chunk of scores, more than 512 winners |
| `v41_mxfp8_gemv_one_row`, `_rows`, `_each_row` | 1, 4 or 5, and 2 to 8 rows; for the Engram the chunk's different rows |
| `leo_router` | `ALIGN_M`: from 1,707 rows, a multiple of 64 or not |
| any kernel with a small input | fewer than 8 values: chunks of 1 to 7 rows |
| MLX's `argsort` | 6 routes a row, from 32 rows: block sizes 64 to 512 (32, 43, 86, 171 rows), merging from 342 |
| MLX's `quantized_matmul`, `matmul` | the vector kernels to 11 rows, split products, rows a multiple of 32, 64 or 128 |
| MLX's elementwise operations and copies | 65,536 values or more |

Not covered: the vision encoder, and the prefix cache's copies and the ranks' votes, which select a few of MLX's own
pipelines at their first use. Not tested: decode contexts past 131,073 tokens (the load step's forms include one of
600,000); `TpAllSum` builds its six pipelines when it starts.

## Leo's own kernels (`kernels/leo/`)

`kernels/leo/` holds kernels Leo wrote itself or ported. They are not census output: no census records or replays
them, they have no entry in any `kernels/manifest*.json`, and they are edited by hand like any Leo source. A ported
kernel's subdirectory carries a `PROVENANCE.md` (upstream file, sha256, licence, list of changes). Each one replaces
a stock call chain (on the prefill, the batched decode step's ops, or a verify block's census kernels) only where it
gives the stock result bit for bit; its unit tests compare it with the kernel or ops it replaces, and the one-Mac
oracle tests of its stage still pass byte-equal. The exceptions are the dense projections on the tensor unit (below),
equal up to the order of fp32 sums and qualified by their own byte tests, the fused sampler (below), equal up to f32
rounding and checked statistically, and `leo_rope_rows`, rounding-equal to the wide tile's RoPE (below).

### Counts read at run time

These took a count that changes while serving as a template value until 2026-12-24 and now have one pipeline for all of
its values ("Pipelines built at load" above has the rule):

| kernel | count, and where it comes from now | pipelines | test over every count |
|---|---|---|---|
| `leo_moe_grouped_plan` | rows, `scores_shape`; 240 routes of threadgroup memory | 66 → 2 (experts, top-k) | `kernels::moe_grouped::tests::grouped_rows_at_every_row_count`: 1–40 rows on the reduced and the draft's dims, against one-row calls |
| `leo_moe_grouped_combine` | rows, `sd_shape` | 66 → 2 (top-k) | the same |
| `leo_moe_grouped_shared_{up,down}_rows` | rows, `xq_shape`, `hqs_shape`: two rows a column, or the last one | 76 → 2 | the same |
| `leo_verify_mix_final_parts` | rows, `y_all_shape` | 31 → 1 | `dspark_verify::attn::tests::mix_parts_at_every_row_count`: 1–32 rows, against `v41_decode_mix_final_b` |
| `leo_rope_rows` | rows: only a guard, which the exact grid makes needless | 16 → 1 | `dspark_verify::proj::tests::rope_rows_match_the_census_rope`: 1–32 rows, against `v41_rope_activation` |
| `v41_rope_activation` (decode, verify, draft and prefill) | the source is oMLX's, unchanged: `index::rope_template` passes the N and L of 32,768 rows, which it reads only as the end of the grid and as a modulus above every row | 182, and five per prompt length to 4,224 → 6 | `index::tests::rope_does_not_depend_on_its_bounds`: five counts of 1–40 rows (check-long `_long`: every one), 1,023, 4,095 and 4,096, against the recorded N and L; for the prefill's shapes to 4,224 rows, both directions, with and without the act-quant: `prefill_attn::attn::tests::rope_does_not_depend_on_its_bounds` |
| `leo_index_ragged_full` | simdgroups, `simdgroups_per_threadgroup`; key groups, `meta[3]` | 30 → 2 (ratio) | `index_ragged::tests::full_scan_at_every_width`: 1–8 rows, 1, 2 and 4 key groups, against the native scores |
| `leo_batch_window` | streams and rows: empty slots have 8 elements, `meta` 8 a stream | 7 → 1 | `batch_window::tests::block_matches_window_append`, `ragged_blocks_match_concatenate`: 1–8 streams |
| `leo_draft_kv`, `leo_draft_probs` | the ring's rows and the depth, `ring_shape`, `x_shape` | 128 → 1, 640 → 2 (one row or more) | `draft_stage::tests::every_ring_length_and_depth`: ring 1–128 × depth 1–5, against MLX's softmax and the chain |

**Cost** (one Mac, 2026-12-24; served per-rank dims, 384 and 128 experts, synthetic inputs; old and new source in one
process, 41 interleaved pairs of 40 dispatches chained by their outputs, GPU time of the command buffers, medians of the
paired differences times the dispatches of a call). At every count of the table the outputs of the two sources were the
same bytes. All changed kernels of a verify together, 16K keys in the index layers: +0.018 ms at 16 rows, +0.023 at 17,
+0.035 at 20, +0.008 at 32 (the 95 % intervals of the kernels, added up: ±0.015). Most of it is the mix, 5.5 → 5.9 µs per
dispatch, 80 a verify, wherever the kernel reads the count; the grouped `plan` is 0.1–0.9 µs faster. A draft pass:
+0.003 to +0.005 ms at 5, 17, 24 and 40 rows; a one-stream draft +0.001 at rings of 16 to 128 rows and depths 1, 4 and 5.

`plan` needed more than the shape: its loops over the routes had been unrolled whole, and with a run-time count it took
3.4 µs more at 17 rows and 6.9 at 32 (0.14 and 0.28 ms a verify). Now the routes per expert are counted with threadgroup
atomics instead of one loop per expert, and the loop that is left carries an unroll hint. Templates of the row count
rounded up to 4 or 8, the loops still whole, were slower at 17 rows (+0.9 and +1.9 µs per dispatch).

### Prefill index scoring and selection

| kernel | files | replaces in prefill | Leo call site | exactness evidence |
|---|---|---|---|---|
| `leo_packed_index_nax_cand` | `.metal` + `.h` | `deepseek_v41_packed_index_mma` in candidates mode (layers 24, 28, 32, 36 score only layer 20's candidate rows) | `IndexKernels::scores` → `nax_cand_scores` (bf16 queries, `D == 128`, 8 to 32 heads; anything else stays on the native kernel) | `nax_cand_scores_exact`, `nax_cand_scale_edges` (bytes equal to `native_scores` and its CPU reference: −1 and out-of-range candidates, widths off the 32-key tile, ratios 1 and 2, every e8m0 scale, the head-sum order case) |
| `leo_index_int8_keys`, `leo_index_int8_queries`, `leo_index_int8_scores` | `index_int8/keys.metal`, `queries.metal`, `scores.metal` + `scores.h`, `PROVENANCE.md` | `omlx_glm_dsa_indexer_scores_nax` on the radix branch (layers 2, 8, 14 and 20 from 4,096 visible keys) | `Int8Kernels` from `IndexStage::radix` | `kernels::prefill_attn::index_int8::tests` (the guard against its definition; bytes equal to the stock kernel at 1 to 500 rows, ratios 1 and 2, vectors that fit and that do not, NaN, infinities, subnormals, every e8m0 scale), `prefill::pipeline::tests::radix_selection_edges`, `the_native_scorer_ends_at_262144_keys` and `selection_at_the_longest_context` (up to 1,048,576 keys, against the stock kernel on 65,536 keys at a time) |
| `leo_index_block_max` | `.metal` | layer 20's candidate blocks on the radix branch: `deepseek_v41_tile_topk` of the block maxima, its merge rounds, the mask and the sort (with `deepseek_v41_index_select` on the maxima) | `IndexKernels::block_max` from `IndexStage::radix` | `block_max_exact` (its CPU reference: ties, a last block that is not full, rows that see no key), `prefill::pipeline::tests::radix_selection_edges` (the blocks of stock's kernels byte for byte) |

- **`leo_packed_index_nax_cand`.** One threadgroup per query row (`NSG = 4` simdgroups, each `TILES = 8` tiles of
  32 candidates; the fastest of 2/4/8 × 2..16 on one Mac). The row's Q is staged in threadgroup memory once and
  reused for every tile. The dot products run on the NAX matmul (`matmul2d<16, 32, 16>`, bf16 inputs, f32
  accumulation) over the gathered fp4 keys, built as bf16 from their codes and e8m0 scale (exact in bf16; a
  separate path covers scales outside 2..252). Products of fp4 values are exact in f32, and so is a 128-term
  dot in any order while its partial sums fit f32's 24-bit mantissa (the scale groups of a row within about 11
  binades; beyond that the native kernel's sum depends on its order too, and this kernel's order differs). The
  kernel keeps the
  native kernel's rounding points (`bf16(relu(bf16(dot)) · w)` per head), its 8-head pairwise trees (lane bits
  xor 2, 4, 16) and its cross-tree order, so its scores are the native kernel's bit for bit. Invisible, `-1` and
  out-of-range candidates score `-inf` as in the native kernel.
- **`leo_index_int8_*`.** Two kernels write the keys and queries as int8 with a scale for each vector, 0 for one that does
  not fit. The scorer multiplies in int8 where all vectors of a head's 32 × 32 block fit, else in bf16. The guard, the
  fallback and why the sums are exact: docs/kernels-prefill.md ("Leo's int8 scorer"). The loads go through pointers: with
  offsets added up as `uint`, which must wrap, the kernel ran at half the speed.
- **`leo_index_block_max`.** One thread per block and query row writes the largest of the block's eight bf16 scores.
  The block of the row's newest visible key is always a candidate, so it is written as +inf. `index_select` then
  gives what stock's sorted selection gives: ties go to the lower block, a block without a visible key (`-inf`)
  becomes `-1`, the `-1`s come first and the blocks ascend. Selecting the 2,048 blocks of 256 rows at 135,168 keys
  takes 114 µs of GPU time instead of 1,179 (2026-12-24, one Mac, alone, real keys and queries).
- Tried and dropped (no kernel in the tree): an earlier fused `norm()` (`q_norm`, `kv_norm`), 0.92× at D = 512, 1.83× at
  D = 1280, and not byte-equal. `leo_prefill_norm` (below) keeps MLX's sum order and is.

Prefill also reuses two census kernels in place of op chains, both bit-identical:

- **`leo_fp4_act`** (`kernels/fused/`, decode's fp4 act-quant of the index query) now also quantizes the prefill
  index query (`prefill::index`; formerly `quantize_fp4`, about 30 ops). The decode kernel's text is used verbatim;
  prefill launches it with 512 (else 256, else 32) threads per threadgroup. Its `simd_max` works per 32-lane
  simdgroup and `d % 32 == 0`, so any multiple of 32 gives the same bits. The unfused ops stay as the test
  reference.
- **`deepseek_v41_index_select`** (`kernels/omlx/`) now selects the candidate layers' top `count` on every chunk,
  not only on chunks of ≤ 8 rows as stock does (stock's longer chunks run `argsort(-scores)[:count]`, a gather and
  `sort(where(valid, idx, -1))`; `docs/kernels-prefill.md`). Layer 20's candidate rows are sorted ascending with
  the `-1`s first and a `-1` scores `-inf`, so the winners in ascending column order are stock's argsort result.
  On the radix branch it selects the full-scan layers' keys in place of `deepseek_v41_radix_topk`, whose ids
  come unordered and need a gather, a mask and a sort; and layer 20's blocks from `leo_index_block_max`. There its input
  is bf16: the kernel's text takes either type, and the scores are rounded to bf16 before they are stored.

One-Mac microbenchmarks (before the two-Mac A/B in `docs/ops.md`): candidate scoring 2048 × 16384
26.4 → 5.53 ms, 2048 × 4096 6.76 → 1.59 ms; `quantize_fp4` on `[1, 4096, 32, 128]` bf16 3.699 → 0.259 ms; candidate
selection on `[1, 2048, 16384]` 4.912 → 0.761 ms.

### Prefill attention, fp8 activation and norms (`kernels/leo/prefill_attn/`)

| kernel | files | replaces in prefill | Leo call site | exactness evidence |
|---|---|---|---|---|
| `leo_prefill_attention` | `attention.metal`, `helpers.h`, `PROVENANCE.md` (derived from oMLX's `omlx_dsv4_sparse_attention_nax` and `v41_rope_activation`), loaded by `crates/leo-model/src/kernels/prefill_attn/attn.rs` | on the tensor-unit path `v41_rope_activation` of q, `omlx_dsv4_sparse_attention_nax` and `v41_rope_activation` (inverse, act-quant, heads-major) | `AttnKernels::attention` → `nax_attention`, from `PrefillAttn::core_sel`; the short and long-context paths keep separate passes | `kernels::prefill_attn::exact::attention_matches_the_three_kernels` (bytes equal to the three: 16 to 4,224 rows, from position 0 to 132,000, with and without compressed rows, q with NaN, infinities, zeros and subnormals; keys/values that leave output groups of zeros, with a maximum just under and just over 1e-4, with one NaN and with one infinity among finite values, each asserted to occur; no subnormal q against an infinite key, see below), `subnormal_queries_are_zero_to_the_old_kernels`, `subnormal_terms_vanish_beside_finite_keys`, `keys_are_bounded_by_the_norm`, `rotations_keep_the_contraction` (both rotated values, on the load and on the store), `core_and_half_match_omlx_bundle` |
| `leo_prefill_round` | `round.metal`, `helpers.h`, `PROVENANCE.md` (derived from oMLX's `v41_rope_activation`), loaded by `crates/leo-model/src/kernels/prefill_attn/round.rs` | `v41_fp8_activation` on the inputs of `wq_b` and `wo_b`, for `wo_b` with the copy that lays `wo_a`'s product out by row; and on a half's normed input where no residual turn has done it (below) | `PrefillAttn::core_sel`, `prefill::turn::round_input` | `kernels::prefill_attn::exact::round_matches_fp8_act` (bytes equal to `v41_fp8_activation`: 1 to 4,224 rows, every bf16 value, NaN, infinities, zeros and subnormals), `core_and_half_match_omlx_bundle` |
| `leo_prefill_norm` | `norm.metal`, `PROVENANCE.md` (the order of MLX's row reduction), loaded by `crates/leo-model/src/kernels/prefill_attn/norm.rs` | the ten MLX ops of `q_norm` and `kv_norm` | `PrefillAttn::core_sel` | `kernels::prefill_attn::exact::norm_matches_ops` (bytes equal to the ops at widths 1280 and 512, the same rows and values), `core_and_half_match_omlx_bundle` |

- **`leo_prefill_attention`.** The tensor-unit attention, with the pass before it and the pass after it in the same
  dispatch: q is rotated as the kernel loads it, and the output is rotated back, activated and written by row as it
  stores. Two passes over q and the output, one of the largest intermediates of a chunk, are gone. It is oMLX's kernel
  with three additions:
  - Each lane rotates its share of q's last 64 dims once, before the loop over the slot tiles, and keeps it in registers.
  - A lane's output values hold whole rotated pairs, and the four lanes of a 32-column group sit in one simdgroup, so the
    inverse RoPE and the group's maximum need no threadgroup memory.
  - Every rounding stays: q to bf16 after its rotation, the output to bf16 before and after the inverse one, then fp8. The
    rotations are written as `v41_rope_activation`'s, since Metal's safe math mode, which MLX compiles these kernels in,
    fuses a product and a sum of one expression (`rotations_keep_the_contraction`).

  The bytes are the three kernels' for any key when q's unrotated dims hold no subnormal. The RoPE pass flushed q's
  subnormals in all 512 dims, this kernel only in the 64 it rotates, so with them a score has extra terms of at most
  1.2e-38 times the key. Those vanish beside ordinary terms, and alone they leave the exponential of 0
  (`subnormal_terms_vanish_beside_finite_keys`). They show against an infinite key or one of about 1e30, which the RMS norm
  before the packing excludes: it bounds a key by sqrt(512) times its largest weight and the packing's rounding, 138 with
  the 1214 checkpoint (`PROVENANCE.md`, "Exactness").
  The window-only layers take it too ("Prefill window-only attention on the tensor unit" below). oMLX's kernel and the
  heads-major RoPE behind it are the tests' reference (`kernels::prefill_attn::stock`): their recorded calls are still
  checked against the manifest, and they still give the recorded q and attention outputs.
- **`leo_prefill_round`.** The census kernel launches one GPU thread per value: millions for one projection's input on a
  full chunk. Here a thread takes eight, and four adjacent lanes hold a group of 32 and share its maximum. A
  group's scale and a value's E4M3 step are powers of two, so the products with their reciprocals are the census
  kernel's quotients. `wo_a`'s product comes out of its matmul by group, [1, G, L, D]; the kernel reads it so and writes
  [1, L, G, D], where stock transposes it and MLX copies it before the activation.
- **`leo_prefill_norm`.** The mean of squares is a sum in fp32, so its bits depend on its order. The kernel keeps that of
  MLX 0.33.0's row reduction for rows of more than 64 values: the same threads per row (32 at 512 values, 320 at 1280),
  each adding four values at a time, one `simd_sum` per simdgroup, and a second one over the simdgroups when there are
  several. MLX runs the ten ops as separate kernels, so contraction is off here, and there is one rounding to bf16 at the
  end. MLX takes another variant of the reduction below 32 rows, with the same order within a row. An MLX update that
  changes the reduction must change this kernel; `norm_matches_ops` fails then.
- **No pipeline depends on the chunk.** No template of these holds a row count, a context length or a position (shapes are
  read at run time), so a chunk length that has not been seen before compiles nothing for them
  (`pipelines_do_not_depend_on_the_chunk`). `v41_rope_activation`, which still rotates the keys/values, the compressed rows
  and the index keys and queries, has the row count in its template.
- **Compiled at load.** `PrefillAttn::new` runs all their pipelines and the residual turn's once on zeros (`warm`): the
  rounding in both layouts, the norm at both widths, the attention twice, the turn's projection, and its norm with and
  without x. MLX binds an input of fewer than 8 values as `constant`, so the window-only call, whose slot list is a
  placeholder of one value, has a pipeline of its own; no other input of these kernels gets that small at some row count
  (`probe::prefill_ops::tests::attention_kernels_are_built_at_load`).
- **What keeps the old ones.** The index query's activation, the Engram's, decode and the draft model stay on
  `v41_fp8_activation` (`kernels::engram::Fp8Act`), and the compressor's and the index keys' norms on the ops
  (`prefill::index::norm`).

**Alone** (2026-12-23, one Mac, unthrottled, 4,096 rows, 16 interleaved blocks, real weights, random activations), µs per
layer:

| | before | after |
|---|---:|---:|
| the four activations, with `wo_a`'s layout copy | 548 | 233 |
| attention with both rotations, nothing cached | 2,294 | 1,915 |
| the same with 131,072 tokens cached | 3,860 | 3,495 |
| both norms | 192 | 25 |

Rotating on the store only gives 2,151 with nothing cached, so q's rotation belongs in the kernel too. Whole passes on two
Macs: docs/ops.md, "Prefill attention half in fewer passes".

### Prefill residual turns (`kernels/leo/prefill_turn/`)

| kernel | files | replaces in prefill | Leo call site | exactness evidence |
|---|---|---|---|---|
| `leo_prefill_turn_project` | `project.metal`, `turn.h`, `PROVENANCE.md` (derived from oMLX's `hc_post`, `hc_pre_norm` and `hc_projection_tiled`), loaded by `crates/leo-model/src/kernels/prefill_attn/turn.rs` | `deepseek_v41_hc_post`, the weighted sum in `deepseek_v41_hc_pre_norm`, `deepseek_v41_hc_projection_tiled` | `PrefillAttn::start` (`prefill/turn.rs`) | `kernels::prefill_attn::turn::tests` (bytes equal to the four census kernels one after another: 2 to 4,224 rows of 19 kinds, among them cancelling sums, subnormals, overflow, infinities, NaNs and squares whose sum shows its order; the recorded prefill of the reduced model; and altered kernels, each of which must differ), `probe::prefill_ops::tests::turns_are_fused_where_halves_meet` |
| `leo_prefill_turn_norm` (template `WRITE_X`) | `norm.metal`, `turn.h`, the same `PROVENANCE.md` (derived from `hc_pre_norm` and `v41_fp8_activation`) | the rest of `deepseek_v41_hc_pre_norm`, `v41_fp8_activation` of its result | the same | the same |

Where a chunk goes from one half-layer to the next, four kernels walked its residual streams or their mix one after
another: `hc_post` added the ended half's rank sum, `hc_projection_tiled` multiplied the new streams for the next half's
mixes, `hc_pre_norm` mixed them into its input, and the fp8 activation rounded that. Now the first kernel computes the
new streams and uses them from threadgroup memory while it stores them, and the second norms the mixed input and rounds
it.

- **Two kernels, not one.** The norm needs a whole row's sum of squares before its first output. The wait that puts the
  two chunks in series also belongs between them (docs/design.md section 6): the update may run beside the other chunk.
- **`leo_prefill_turn_project`.** One threadgroup of four SIMD groups takes 8 rows, each group a quarter of the streams'
  values in blocks of 64. The projection keeps the census kernel's 16 stripes, each with its own accumulators and its
  place in the last sum, so its bits are the same.
- **What a half reads.** The projections and the experts read only the rounded input `a`. The normed input `x` itself
  goes to the router, the compressor and the indexer's query, so every MoE half keeps it and only the attention halves
  of layers with a compressor or an indexer do (`prefill::turn::Reader`); the others do not write it.
- **Where the separate kernels stay.** A chunk's first half, which has no sum to add; the attention halves of the Engram
  layers, whose gate comes between the update and the projection; a chunk's last update, with no half behind it; and
  chunks of one row, whose projection is another kernel in stock. In a batched prefill each request's rows turn by
  themselves, by the same rule.
- **Tried and dropped:** one set of accumulators per SIMD group in place of four. It adds the projection's terms in
  another order, so its results differ in the last bits, and it saved only another 19 ± 2 µs per turn at 4,096 rows (7 %
  of what the two kernels save). That is too little to give up equal bytes for.

**Alone** (2026-12-24, one Mac, unthrottled, 16 interleaved blocks in one process, real weights, random activations), µs
per turn with the mixes' small ops, medians, and the difference with its 95 % interval:

| | before | after | difference |
|---|---:|---:|---:|
| into a MoE half, 4,096 rows | 982 | 738 | −245 ± 3 |
| into an attention half, 4,096 rows | 981 | 689 | −291 ± 2 |
| into a MoE half, 2,048 rows | 471 | 379 | −94 ± 2 |
| into an attention half, 2,048 rows | 477 | 357 | −119 ± 2 |

**Whole passes** (2026-12-24, two Macs, unthrottled, resident 1214, `probe prefill-ops`: both sets of kernels in one
process, warm Engram pages, the two chunks in series on the GPU, six blocks of mirrored rounds a case; both sets with
the router still on fp32 copies). Every pass had equal bits in its residuals, draft taps and cache, on both ranks. Rank
0, with 95 % intervals; rank 1's differences are within 2 ms of these:

| | GPU time before | after | difference | wall time before | after | difference |
|---|---:|---:|---:|---:|---:|---:|
| 8,192 rows, cold | 2,006 ms | 1,966 ms | −40 ± 9 ms | 2,051 ms | 2,010 ms | −41 ± 3 ms |
| 8,192 rows after 129,024 cached | 2,497 ms | 2,459 ms | −38 ± 2 ms | 2,553 ms | 2,524 ms | −29 ± 3 ms |

After the cached prefix the wall time gains less than the GPU time, because the GPU waits longer for the rank sums: by 7
and 5 ms (rank 0 and 1) for the attention's and by 2 and 5 ms for the MoE's. On the cold prompt the wait for the
attention's sums did not change, and the one for the MoE's fell by 2 ms.

### Prefill Engram gate and residual (`kernels/leo/engram_gate/`)

| kernel | files | replaces in prefill | Leo call site | exactness evidence |
|---|---|---|---|---|
| `leo_engram_gate` (one threadgroup of 1,024 threads per (row, stream), grid (1024, hc, L), template `HC`, `DIM`) | `engram_gate.metal` (body only, with the census header `no_contract_no_reassociate.h`), loaded by `crates/leo-model/src/kernels/engram_gate.rs` | the fp32 MLX ops of `engram.py:206-222` (casts, two RMS norms, the weighted dot product, the signed-square-root sigmoid gate, the residual add) and the `take` that put the projected rows in token order | `prefill::engram::PrefillEngram::apply`, every chunk | bytes equal to those ops: `kernels::engram_gate::tests` (1 to 4,224 rows, with and without dedupe and image mask, wide exponents, cancelling dot products and residual adds, zeros, subnormals, overflow, infinities, NaNs) and `prefill::engram::tests` (`apply_matches_mlx_gate`, the oMLX bundle) |

- **Sum order.** MLX sums a row of 5,120 with 1,024 threads: each adds 4 consecutive values of every 4,096 to 0, one
  `simd_sum` per SIMD group, then a `simd_sum` of the 32 results. The kernel adds its three sums (x², key²,
  x · weight · key) in the same order, so it takes only a `dim` that MLX splits the same way (a multiple of 4 from
  4,096 to 8,192) and refuses any other. A sum in another order changes outputs.
- **Rounding points.** MLX ran each op as its own dispatch, so nothing was contracted: the kernel compiles with
  contraction and reassociation off, multiplies in the same order and rounds to bf16 once, at the output. The gate at
  `dot == 0` is the value MLX's `sigmoid(0.001)` gives, passed in as a constant.
- **Rows.** The projected rows are read through each row's index (the dedupe's inverse, or the row itself), checked
  against their count before the call. An image row's gate is 0, so it is still `x + 0 · value`.
- **Time** (2026-12-23, one Mac, GPU time per call in an encoder of its own, real weights, table rows and row indices,
  a synthetic residual, mean of layers 1 and 14 over 23 blocks), the MLX ops against the kernel: 7.42 → 0.53 ms at
  4,096 rows, 3.65 → 0.26 at 2,000, 0.82 → 0.07 at 512, 0.17 → 0.02 at 128.
  In a whole prefill of two Macs (warm pages, mirrored rounds in one launch, same bytes in every residual, tap and cache
  slot) GPU-busy time falls by 25.0 ± 1.7 / 28.5 ± 2.4 ms (rank 0 / 1) of 2,116 / 2,123 on a cold 8,192-row prompt and
  by 27.1 ± 5.3 / 26.2 ± 6.9 ms of 2,614 / 2,594 on 8,192 rows after 129,024 cached.

### Verify Engram gate and residual (`kernels/leo/verify_engram/`)

Loaded by `crates/leo-model/src/kernels/dspark_verify/engram.rs` for `dspark::verify::engram::forward_rows`, the Engram
before layers 1 and 14 of every verify block and of every batched decode step. R is the rows of all streams together, P the
streams of the residual whose keys a rank holds (`hc` / ranks).

| kernel | grid (threads, threads per threadgroup) | replaces |
|---|---|---|
| `leo_verify_engram_gate` (`gate.metal`, template `HC`, `DIM`, `PER`, `RANK`) | (1,024, P, R); 1,024 | the MLX ops before the rank sum: the casts to f32, two RMS norms, the weighted dot product, the signed square root, the sigmoid, the value at `dot == 0`, the gate's bytes as bf16 and the −0 around them |
| `leo_verify_engram_residual` (`residual.metal`, template `HC`, `DIM`) | (R · hc · dim / 4); 256 | the MLX ops after it: the bytes back to f32 gates, gate · value, the sum with the residual, the rounding to bf16 |

- **Why two kernels,** where the prefill needs one: there each rank projects every stream's key. Here a rank has only its
  own streams' keys, so the gates cross the rank sum in between.
- **The arithmetic is written twice.** The three sums and the gate's expression are those of the prefill's
  `engram_gate.metal`, above; its "Sum order" and "Rounding points" hold here too. A change to one must be made in the other.
- **Bits.** Every output is that of the decode Engram's separate MLX ops on the row alone (`EngramLayer::gate_payload`,
  `residual`), which stay as they are. Evidence: `kernels::dspark_verify::engram::tests` (1 to 24 rows on the ranks of one,
  two and four; cancelling dot products and residual sums, dot products about 0 and the 1e-6 floor, zeros of either sign,
  subnormals, overflow, infinities, NaNs), `dspark::verify::engram::tests` (the reduced model's layers at 1 to 6 and 8 rows
  of one stream and on 1 to 8 streams, whole and split over two ranks) and the verify and batch tests.
- **Rows** of the residual, the keys and the value are read by their strides: the keys and the value are slices of one
  projection, which MLX would otherwise copy first. Within a row the values must be adjacent, as in every caller: the
  kernels cannot check it, and would misread a broadcast or stepped view.
- **Row counts** are read at run time, so one pipeline of each kernel serves every block. `Engram::load` runs both once on
  zeros (`VerifyEngram::warm`); `blocks_reach_the_pipelines_compiled_at_load` holds the set to what 1 to 24 rows reach.
- **Time:** docs/design.md section 6, "Verify: Engram's gate and residual".

### Sorted MoE experts on the tensor units (`kernels/leo/moe_nax/`)

Stock uses three `mx.gather_qmm(sorted_indices=True)` projections from 1024 routes (L ≥ 171 at top-6),
with a `take` that copies every route's row. Leo uses `leo_mlx::moe_nax` on every sorted chunk
(L ≥ 32, `SORT_MIN_ROWS`) instead (`prefill::ffn::PrefillFfn::nax_experts`). It ports oMLX's
segmented tensor-unit `gather_qmm`, `omlx/patches/m5_gather_qmm_nax.py`, Apache-2.0; `PROVENANCE.md` lists the upstream file, its
sha256 and every change. It has three kernels:

- `tile_scan`: one threadgroup cuts the expert-sorted routes into tiles of at most `BM` rows of one expert,
  `(row_start, expert, rows)`, so no matmul threadgroup searches the expert list;
- `gate_up`: gate and up in one grid. Each 64-column tile pairs 32 gate with 32 up columns of the same expert, and
  the activation rows are read through the route → token map in place, so there is no gathered copy. It writes
  two bf16 outputs, rounded as MLX rounds. The SwiGLU (`leo_swiglu_fp8`, below) then runs on them;
- `down`: the plain sorted product of the SwiGLU rows.

They are `mx.fast.metal_kernel`s, JIT-compiled through `leo_mlx::MetalKernel`, on MLX 0.33.0's own tensor-unit tile
primitives (`steel/gemm/nax.h`) and FP4 types. The JIT preamble does not include these headers, so
`crates/leo-mlx-sys/build.rs` flattens them from the pinned MLX install into `leo_mlx_sys::MLX_NAX_HEADER`.

**Plans** (`moe_nax::Plan::pick`; a function of the mean routes per expert only, so both ranks pick the same one).
They were derived from sweeps at DeepSeek-V4.1's shapes, not oMLX's table; the 64-row `staged` plan replaced the
two `db` plans (64 rows below 48 routes per expert, 96 rows above) on 2026-12-17, after the real-route measurement
below:

| routes per expert | schedule | tile | K step | grid |
|---|---|---|---|---|
| < 96 (every chunk of the real model: a 4K chunk has 64) | `staged`: `db`'s weight tiles, each simdgroup 16 rows by 64 columns (by 32 in a tile at most half full), the next K step's activations read ahead | 64 × 64 | 64 | tile on x (32 per group) |
| ≥ 96 (the reduced model's 16 experts) | `seg`: MLX's segmented schedule, single buffer | 128 × 64 | 128 | tile on x, +8 KB threadgroup memory |

The schedules: `seg` dequantizes each weight tile between two barriers; `db` double-buffers 64-deep weight tiles with
one barrier per K step, each simdgroup 32 × 32 of the tile; `staged` is `db` on MLX 0.33.0's staged split
(`fp_qmm_t_nax_staged_impl`), each simdgroup 16 rows by all 64 columns, with the activation fragments of the next
K step read into a second register set while the tensor operations of this one run (the K loop unrolled by two so
the two sets alternate without a copy). A tile of at most 32 rows (40 % of a real 4096-row chunk's) would leave two or
three of the four simdgroups without tensor work, so there each takes 16 rows by 32 columns. `db` stays selectable for measurements. `seg` with 128-deep K steps and the
double-buffered schedules with 64-deep steps are the only combinations, because double buffering a 128-deep tile
does not fit. A 64-column tile at a 136-element padded row stride takes 64 × 136 × 2 B = 17,408 B per buffer, so two
take 34,816 B. That is over the 32,768 B `maxThreadgroupMemoryLength` of the M5 Ultra (queried from Metal,
2026-12-02), and `gather_db` / `gather_staged` assert 64-deep steps. The real model (384 experts, 64 routes per
expert at most in a 4096-row chunk) reaches only the `staged` plan; the `seg` plan serves larger mean counts, such
as the reduced model's. `PrefillFfn::new` runs every plan once on zero inputs (`warm`), so the JIT compiles happen at
load, not in the first long prefill.

Every schedule decodes the weights with `Fp4Q::decode8`: the bits of two codes at a time shifted into fp16 patterns,
then one fp32 product with the group's scale. It equals MLX's per-code conversion for e8m0 scale bytes 1 to 240
(2^-126 to 2^113); the checkpoint's are far inside (112 to 126 in a sample, none outside 1 to 240 in the 2.2 GB of
every eighth expert's scales, 2026-12-23).

**Exactness.** Every output element is the same `bf16(e8m0) · e2m1` dequantization and the same 16×32×16
tensor-unit products in ascending K order, accumulated in fp32 from 0 and rounded once, as MLX's kernel computes
it. Plans only move elements between threadgroups. NAX is byte-identical to MLX's segmented sorted
`gather_qmm`. MLX 0.33.0 selects per-route `gather_qmv` below 4 routes/expert (or B < 16), with
a different summation order; tests pad four dummy routes per expert to select the segmented reference.
Chunks of 32–170 rows differ from the former native block path by rounding only. This includes short prompts,
long-prompt remainder chunks and suffixes after prefix restore, including the first suffix chunk of a hit off the
4096 grid, which ends at the next grid line (docs/design.md, section 1, item 8). Chunks below 32 or at least 171 rows, decode,
verify and draft retain their bits; the prefix cache stores the global rows of full 4096-row chunks and of a
request's 128-aligned tail, and the chunk grid after a hit stays the absolute one.

- `crates/leo-mlx/tests/moe_nax.rs`: every plan, at tile-boundary counts of every tile height, with empty and hot
  experts, at the real dims; `pick_matches_former_db_picks`: the `staged` pick against the two `db` plans it replaced
  on chunk-shaped counts;
- `decodes_every_code_and_scale` there: every fp4 code at every scale byte from 1 to 240, on every plan's loader split;
- `prefill::ffn::tests::nax_matches_stock` (32 experts) and `nax_matches_stock_full` (check-long, 384 experts,
  2047 / 4095 / 6200 rows): the whole replaced chain;
- `matches_omlx_bundle` and `_all` replay the recorded native path; `nax_on_recorded_rows`
  compares the 159-row fixture against the segmented chain and bounds its rounding difference;
- `nax_matches_stock` and its full twin cover 32–170 rows at 32 and 384 experts, and sparse 0–3 routes/expert;
  the prefix-restore test compares a short suffix with the former path;
- the `moe_nax_bench` example, which byte-compares every case of its sweep at full size.

**Small chunks: where the routed kernels' time goes (2026-12-12, one Mac, `moe_nax_bench --real`, not adopted).**
One layer's tile scan + gate/up + down at 64 to 640 tokens, on routes whose distinct expert counts are fitted to real
prompts' (a Zipf-weighted model, hence only approximate: 78 / 149 / 207 / 228 distinct experts at 64 / 256 / 512 / 640
tokens, with one hot expert), and on 512 tokens of uniform routes (all 384 experts). The kernels stream the weights of
the distinct experts at 0.45 TB/s on the fitted routes and 0.59 TB/s on the uniform ones (512 tokens: 4.5 ms and
6.3 ms per layer; time follows the tile count, not the bytes). Measured, none worth a change:

- Plans: over the sweep (`db` 64 / 96 rows, `seg` 64 / 128 rows, 64- / 128-deep steps, grid layouts 0 / 8 / 32 / 64,
  0 / 8 KB padding) the best plan is within 2 % of the picked one at 256 to 640 tokens (all byte-equal to MLX); only
  at 64 tokens is the gap 10 % (grid layout noise included). A 32-row tile (`db`, `seg`) is 25 % slower, a 32-deep
  `db` step 8 % slower: the cost is per K step and per threadgroup, not padded tensor work.
- Grid bound: `ceil(R / BM) + min(E, R)` tiles against the real count (78 of 390 at 64 tokens, 234 of 432 at 512): the
  empty threadgroups cost 0.17 ms (64 tokens, down 0.17 of its 0.76 ms), 0.10 ms (512) and under 0.02 ms (640) per
  layer, 1 to 8 % of the routed time.
- Where the time sits (diagnostic copies of the `db` kernel, not kept; 512 tokens, gate+up / down): the weight loads
  alone take 1.8 / 0.9 ms (0.71 TB/s), loads plus dequantization 2.0 / 1.05 ms, the tensor operations and activation
  reads alone 0.45 / 0.33 ms, the whole kernel 2.8 / 1.4 ms. Loads, dequantization and tensor operations overlap little.
- The loads are limited by the 32 bytes per row per K step each simdgroup instruction covers (16 rows x 32 B):
  a loads-only kernel reading 128 B per row per instruction reaches 0.93 TB/s, 64 B does not help. Two attempts to
  use it in the kernel were slower: fetching the packed words two K steps ahead (no change: the loads-only rate is
  the same for 1 to 8 steps in flight), and 128-byte row reads with the words moved to the dequantizing lane
  by `simd_shuffle` (35 % slower; with the shuffles replaced by wrong data still 17 % slower: registers, not the
  shuffles). A schedule that wins needs the weight tile restaged through threadgroup memory without losing the
  residency of 3 threadgroups per core, which 18 KB tiles already limit (padding to 26 KB costs 20 %).
- Accounting and ceilings (2026-12-12, one Mac, measured during the quiet window (no pacing in the examples)).
  A 512-token chunk per rank and layer: 3072 routes over 201 distinct experts on the fitted routes (213 measured on
  real prompts on two Macs, 2026-12-13), 1.89 GB of MXFP4 expert weights at 9.40 MB per expert (2.00 GB at 213) and
  108.7 GFLOP (35.4 MFLOP per route: gate, up and down at hidden 5120, intermediate 1152). Ceilings (`moe_nax_bench
  --roofline`, wall time per call, median of 20 after 5 warm-ups, the read's best and median): a 2 GiB f32 read
  1.03 / 0.94 TB/s (a computed input, its sum checked); MLX's dense bf16 matmul at the gate+up / down shapes 68.9 /
  64.8 TFLOP/s; MLX's dense MXFP4 `quantized_matmul` (one expert, in cache) 58.3 / 61.4; the routed kernels on
  3072 routes over 16 experts (in cache) 56.0 / 53.8 (db) and 60.7 / 56.1 (seg). On the Metal command-buffer GPU
  timeline (`LEO_TIMELINE=1`, GPU time only) the routed kernels' time per layer (tile scan + gate+up + down) was
  1.29 / 1.65 / 2.48 / 3.34 / 3.82 / 4.37 / 5.77 ms at 64 / 128 / 256 / 384 / 512 / 640 / 1024 tokens (78 / 97 /
  144 / 190 / 201 / 227 / 270 experts) and 5.65 ms at 512 tokens of uniform routes (384 experts). A least-squares fit
  over these eight points, without a constant, t = bytes / 0.80 TB/s + FLOPs / 81 TFLOP/s (bytes: distinct experts x
  9.40 MB; FLOPs: routes x 35.4 MFLOP), is within 0.2 ms of each: the weight stream and the tensor work add rather
  than overlap (512 tokens: 2.36 + 1.34 ms). The fit is descriptive: 81 TFLOP/s is above every wall-time ceiling
  measured here, so it is not a rate the kernels reach. Inside a prefill pass the MoE block has no host syncs and no
  CPU-stream switches (one Mac, `Identity` collective, reduced model, `prefill_trace`: about one command buffer per
  layer, about 1 µs between command buffers; TP adds the block's `all_sum`, docs/ops.md).
- Larger served passes (not measured): thinking prompts (65-612 tokens) prefill in one pass each, below the 4096-token
  slice, so larger passes would need co-arriving prompts batched or arrivals held. From the fit, 512 to 1024 rows per
  pass would save about 31 ms of MoE per 512 tokens (estimate), against a longer decode stall per pass; the two-Mac
  prefill table (docs/ops.md, Engram read-ahead: 288.8 ms at 512 rows, 773.3 at 2048) shows the per-token
  amortisation.
- Prefill against verify on one basis, the bytes of the distinct experts a layer touches (2026-12-12, one Mac,
  measured during the quiet window (no pacing in the examples), `moe_nax_bench --real --quick`, the fitted real-like
  routes): the prefill's routed kernels read 0.47 TB/s at 256 tokens (144 experts), 0.44 at 512 (201), 0.44 at 640
  (227) and 0.41 at 1024 (270), down 3-9 % below gate+up at 256-512 tokens and equal at 1024. The verify block's
  grouped MoE reads 0.715 TB/s at 30 rows on the same basis (v6x5, two Macs, the model's weights) and 0.67-0.73 at
  30-32 rows on one Mac ("Expert-grouped MoE" below): about 1.6 times the prefill's rate, at a seventh of its products
  per byte. The 1.1-1.3 TB/s quoted for the verify MoE is `probe stages`' nominal figure (R = 30: `ffn_moe` 58.2 ms
  per 40 layers, 1.18 TB/s), which counts R x top-k experts per layer, repeats included, so it is not comparable with
  these.
- Packed staging (2026-12-12, one Mac, measured during the quiet window (no pacing in the examples), `moe_nax_bench
  --real --quick`; a scratch schedule, not kept): the packed MXFP4 words and scales of 4 K steps (each row's 128
  contiguous bytes, 8 lanes of 16 bytes) fetched into registers before the tensor ops of the current 4 steps and
  stored to a two-stage threadgroup ring (19 KB, the db tile's footprint) after them, one barrier per 4 steps, each
  simdgroup dequantizing its B fragments
  from the ring with `Fp4Q::dq`. Byte-equal to MLX on every case (gate, up and down), but 1.49x the db plan's routed
  time at 512 tokens (1.49x at 1024). Its parts: with the dequantization replaced by a bit cast (wrong values) it is
  0.92x (512) / 0.89x (1024); with the device loads removed and the exact dequantization kept 1.31x. The fetch does
  hide behind the rest, but dequantizing per fragment (each of a tile's lanes for its own 4-value runs, scale per
  run) costs more than the db loader's whole tile, and even with that cost at zero the loads and tensor ops overlap
  so little that the plan would gain at most 8-11 %. A cooperative dequantization of the ring into a bf16 tile would
  cost what db's loader does plus a barrier, in 28 KB of threadgroup memory (2 threadgroups per core): no gain left
  to win (estimate, not built).
- Native block-scaled operands (2026-12-12, one Mac, unpaced): MetalPerformancePrimitives' `matmul2d` on this
  SDK takes MXFP4 as stored (e2m1 codes, `tensor_blockwise<tensor_plane_scales, metal_fp8_ue8m0_format, 32>` scales
  along K, right operand transposed) only against a half (or fp4) left operand, and MXFP8 against MXFP8; no bf16 x
  fp4 mode, and a half operand cannot
  carry scales (`tensor: ElementType must be char, uchar or a format type`); f16 or f32 destinations. Dense at a
  512-token chunk's 3072 routes (median ms, TFLOP/s): gate/up [3072 x 5120] x [2304 x 5120]ᵀ bf16 1.201 (60.3),
  half 1.206 (60.1), half x MXFP4 1.309 (55.4), MXFP8 x MXFP8 1.377 (52.6); down [3072 x 1152] x [5120 x 1152]ᵀ
  bf16 1.142 (31.7), half 0.706 (51.3), half x MXFP4 0.839 (43.2), MXFP8 x MXFP8 0.812 (44.6). On the same exact
  values the block-scaled modes' largest relative error against f64 was 2.7e-5 / 2.1e-6 (256 sampled outputs),
  bf16 and half 3.5e-4 / 1.0e-5. The routed products on MXFP4 read straight from the expert weights (one
  `matmul2d` of 16, 32 or 64 rows per tile on views of the tile's own rows, half rows already in route order, no
  gather, so a ceiling; every tile's first and last row checked against an f64 reference, largest error 1.9e-7 of the
  products' magnitude) took 2.067 / 1.073 ms (gate+up / down) at 256 tokens, 2.969 / 1.558 at 512 and 4.550 / 2.288
  at 1024 (431 / 410 GB/s at 512), against the db plan's 1.911 / 1.044, 2.866 / 1.477 and 4.165 / 2.064
  (`moe_nax_bench --real --quick`, the same day) on the same route model: the tensor units stream MXFP4 no faster
  than the db plan's dequantized tiles, and multiply no faster than bf16.

**Real-route attribution and the staged plan (2026-12-17, one Mac, `prefill_moe_bench`, adopted).** The prefill
MoE of one chunk timed step by step at the per-rank shapes (TP = 2, random weights in two copies) on routes dumped
from real two-Mac prefills (`probe prefill --dump-routes`) of three natural-text prompts (code and documentation of
two repositories): each step as a chain over the 40 layers, GPU-busy time from the native timeline, links
subtracted. Per 4096-row call (one layer, the former `db` 96 pick; 14:13 UTC, `leoctl quiet status`: `throttle 80
(schedule)`): router matmul 0.36 ms, router tail 0.14, act-quant
0.16, shared expert 1.66, sort 0.11, tile scan 0.01, gate+up 8.45, SwiGLU 0.26, down 4.13, combine 0.31; the
whole call 15.53 ms (the steps sum to 15.59). The routed projections are 81 % of the call. Real 4096-row chunks
(six, of three prompts) touch 297 to 330 distinct experts per layer on average (single layers 231 to 371), the
busiest expert of a layer taking about 2,130 of the 4,096 tokens on average (1,547 to 2,476 per chunk, at most
4,071).

- Plans on those routes (scan + gate+up + SwiGLU + down, ms per call, median of 5 interleaved rounds; every plan
  byte-compared with the picked one on all 40 layers, 0 elements differing everywhere; 15:07 to 16:45 UTC, `leoctl
  quiet status`: `throttle none (override)`, an override of the quiet schedule that these measurements did not set):

  | route set | rows | `db` (former pick) | `staged` 64, gx 32 | saving |
  |---|---:|---:|---:|---:|
  | prompt 1, chunk 1 | 4096 | 12.891 | 12.331 | 0.559 |
  | prompt 1, chunk 3 | 4096 | 12.927 | 12.392 | 0.535 |
  | prompt 2, chunk 0 | 4096 | 13.010 | 12.419 | 0.591 |
  | prompt 2, chunk 2 | 4096 | 12.959 | 12.375 | 0.584 |
  | prompt 3, chunk 0 | 4096 | 12.887 | 12.334 | 0.553 |
  | prompt 3, chunk 2 | 4096 | 12.709 | 12.182 | 0.526 |
  | prompt 2 (one chunk) | 2047 | 8.175 | 7.628 | 0.547 |
  | prompt 3 (one chunk) | 2047 | 8.015 | 7.498 | 0.517 |
  | prompt 2 (one chunk) | 1024 | 5.559 | 5.096 | 0.463 |
  | prompt 3 (one chunk) | 1024 | 5.457 | 4.999 | 0.458 |
  | prompt 1, second chunk | 534 | 3.947 | 3.586 | 0.361 |
  | prompt 1, last chunk | 246 | 2.911 | 2.630 | 0.281 |
  | prompt 3, last chunk | 246 | 2.796 | 2.529 | 0.267 |

  The `db` column is the former pick (96 rows at 4096, 64 rows below). At 4096 rows the saving splits about evenly
  between gate+up (8.48 → 8.19 ms) and down (4.13 → 3.85): both plans' stage tables in one session on 2026-12-18,
  02:42 UTC, outside quiet hours (`throttle none (schedule)`), one route set, 5 reps; the steps then sum to 15.61 ms
  per call with `db` and 15.05 with `staged`. Without the read-ahead the 16 × 64 split saves
  0.22 ms; 96- and 128-row `staged` tiles are slower than the 64-row ones; grid layouts 0 / 8 / 16 / 32 / 64 give
  −0.8 / −2.5 / −3.7 / −4.4 / −4.3 % (64 rows, one route set). A 32 × 32 split with the read-ahead and a single
  register set copied each K step were both slower than `db` (register pressure) and are not kept.
- On synthetic uniform routes (64 per expert, all 384 experts) `staged` is slower: 12.354 against `db`'s 12.016
  ms. The plan rule sees only the mean count, so the gain depends on real routes' skew; every real route set measured
  (three prompts, 246 to 4096 rows) gains.
- Where the time sits (diagnostic copies of the kernels, not kept; one 4096-row route set, ms per call including
  scan and SwiGLU): `staged` whole 12.33, its weight-word loads alone 4.29, loads plus dequantization 6.03, tensor
  operations and activation reads alone (weights zeroed once) 9.99; `db` 12.89, 4.19, 5.41 and 10.69. The tensor
  work alone runs at about 90 TFLOP/s of useful products (about 100 issued, with the 16-row fragments' padding),
  so MLX's dense wall-time rates are not a ceiling for these kernels; about 2.3 ms per call of load and
  dequantization stays exposed.
- Counters: Instruments' Metal GPU Counters on the M5 Ultra exported one counter, RT Unit Active, all zero on
  GPU-bound prefill (docs/profiling.md), so no saturation claim rests on counters.
- Caveats: one Mac, isolated chains, timed during the scheduled quiet window (`leoctl quiet status` before and after
  each run, as labelled above); the two-Mac attribution and the served effect: docs/ops.md, "Prefill MoE at long
  prompts".

**Weight decode and short tiles (2026-12-23, one Mac, `prefill_moe_bench`, unthrottled, adopted).** The exposed
weight work was largely the arithmetic that turned each 4-bit code into bf16 (shift, mask, MLX's `fp4_e2m1`, fp32
product, one code at a time). `decode8`, one 16-byte load per lane instead of four words, and the scale built from
its exponent byte replace it; tiles of at most 32 rows are split over all simdgroups. Routed experts (scan, gate+up,
SwiGLU, down), ms per call, base / new / new / base runs, each a median of 5 rounds (the two runs of an arm within
0.005 ms):

| route set | rows | before | after | saving |
|---|---:|---:|---:|---:|
| prompt 4, chunk 0 | 4096 | 12.418 | 11.382 | 1.036 |
| prompt 4, chunk 1 | 4096 | 12.361 | 11.339 | 1.022 |
| prompt 1, chunk 0 | 4096 | 12.418 | 11.379 | 1.039 |
| prompt 2, chunk 0 | 4096 | 12.450 | 11.419 | 1.031 |
| prompt 3, chunk 2 | 4096 | 12.211 | 11.208 | 1.003 |
| prompt 5, chunk 4 | 4096 | 12.366 | 11.333 | 1.033 |
| prompt 3, last chunk | 246 | 2.543 | 2.314 | 0.229 |
| prompt 5, second chunk | 32 | 0.938 | 0.834 | 0.104 |

- By stage on prompt 4, chunk 0 (GPU ms per call): gate+up 8.24 → 7.46, down 3.86 → 3.62, the whole MoE 15.08 → 14.04;
  the other stages are unchanged. Of the 1.03 ms, the decode and the wide load give 0.80, the scale 0.12 and the short
  tiles 0.11 (0.02 to 0.06 at 32 to 2047 rows, before the scale change). Each step was byte-compared with the former
  kernel on all 40 layers of prompt 4, chunk 0: 0 elements differing.
- What is left: with a decode that only copies bits (wrong values) the call would take 11.08 ms, and without the
  weight loads 10.56. Tiles that are all full run at 91 TFLOP/s including scan and SwiGLU, against 91 to 103 for the
  tensor operations alone on register operands (16 × 32 × 16 and 16 × 32 × 32).
- Decode details matter. Slower than the former decode: one code at a time through fp16 patterns (+0.42 ms) and an
  integer-only decode (+1.3 to +3.0). Slower than the adopted one: the bf16 taken as the upper half of the fp32 word
  instead of a cast (+0.33), a bf16 instead of the fp32 product (+0.27).

Tried in the same sessions and not adopted (`staged` 64 rows, ms per 4096-row call against 12.42 unless noted):

- **Taller tiles for hot experts**: 128 and 256 rows are 0.32 and 2.40 ms slower than 64 even on routes whose tiles are
  all full (9.57), so sharing a weight tile between more rows does not pay for any expert; on real routes +1.07 and
  +4.01. With the new decode 128 rows stay 1.1 to 1.6 ms slower than 64, and 32 rows are 3.2 to 3.7 slower.
- **Tile order**: full and partial tiles interleaved, to run loads beside tensor work, +0.27; full tiles first +0.06;
  partial first +0.14.
- **Tensor operations**: accumulators kept in the cooperative tensors, or 32-deep operations (the same bytes): +0.06 each.
- **SwiGLU and act-quant in the gate+up store**: 0.04 to 0.07 ms faster than the SwiGLU of that time and not
  byte-identical (0.13 % of the down outputs differ); a byte-equal form is below.
- **Two chunks' experts in one call**: on the joined routes of prompt 4 (345 distinct experts, 986 tiles) 22.06 ms
  against 2 × 12.42, 2.8 ms less per layer. But one chunk's sum then no longer travels beside the other's experts. A
  schedule model with the traced 3.2 to 3.5 ms per 4096-row sum (an estimate, not a run) puts the plain join 23 to
  46 ms per 8192-token pass behind the two-chunk pipeline; with `down` cut into 2 or 4 column slices summed as they
  finish, between 63 ms ahead and 6 behind for 0 to 0.3 ms of overhead per slice. Not built.

The served effect: docs/ops.md, "Prefill MoE at long prompts".

**Taller tiles, the SwiGLU inside gate+up, the router's operands (2026-12-23, one Mac, host-a, not adopted).** Each
kernel alone on the real weights and the real routes of all 40 layers (two prompts, two chunks each), 4096 rows, GPU
time per layer, the variants interleaved in every block; mean paired differences with 95 % intervals. All outputs
were byte-equal on random activations.

- **`staged` tiles of 96 and 128 rows** (scan + gate+up + down): 11.500 and 12.011 ms against 11.040 at 64 rows,
  0.461 ± 0.011 and 0.972 ± 0.008 slower, and slower in every layer; at 512, 1024 and 2048 rows by 0.08, 0.13 and 0.21
  ms (96) and 0.20, 0.31 and 0.54 (128). With only full tiles the better of the two products runs at 49.8, 48.2 and
  46.7 × 10¹² multiply-adds per second at 64, 96 and 128 rows.
- **SwiGLU, route weight and fp8 round trip inside the gate+up store**, gate and up rounded to bf16 first: 0.043 ± 0.003
  ms slower than gate+up followed by `leo_swiglu_fp8` at 64 rows (7.610 against 7.567), 0.023 at 96 and 0.048 at 128.
- **The router's fp32 product on the bf16 operands**, widened in registers instead of copied: 0.309 against 0.358 ms,
  over the 0.295 set as the limit before the run. It would serve only 1,707 rows or more: below, MLX splits K and
  adds the parts in another order.

**Experts straight from the packed weights (2026-12-24, one Mac, host-a, not adopted).** The tensor unit read the FP4
codes from device memory, with one fp32 partial sum per 32-value scale group, which its scale then multiplied. No weight
was decoded or staged. The activations entered as half(x × 2⁷). That is exact below 512: the fp8 round trip leaves 4
significant bits and a last bit of at least 2⁻³¹, and the tensor unit keeps half subnormals. Rates of gate+up and down
together, 10¹² multiply-adds per second, two layers, 384 experts with 16, 32 or 64 routes each, then real routes at 4,096
rows; 12 interleaved blocks, alone on the GPU with a steady clock workload, but not under the timed lock:

| Rows x columns of a simdgroup | 16 | 32 | 64 | real routes |
|---|---:|---:|---:|---:|
| today (`staged` 64) | 22.6 | 36.7 | 48.9 | 39.5 |
| 16 x 32 | 23.8 | 31.8 | 35.5 | 31.8 |
| 16 x 64 | 21.4 | 29.9 | 32.4 | 28.9 |
| 32 x 32 | 21.1 | 34.5 | 41.5 | 36.0 |
| 32 x 32, the hardware's scale plane | 19.3 | 36.4 | 42.4 | — |
| 32 x 32, packed codes copied to threadgroup memory | 17.9 | 33.7 | 43.4 | 34.3 |
| one operation over all of K per 64 x 64 tile, scale plane | 10.4 | 20.3 | 44.4 | — |
| the same without scales (wrong values, a bound) | 12.5 | 24.5 | 47.7 | — |

On real routes the best form took 12.08 ms per layer (scan, gate+up, down) against 11.03. At 32 and 64 routes and on real
routes no form reached today's rate, with scales or (not run on real routes) without; at 16 routes the 16 x 32 form was
1.2 ahead. A cold 16-row tile reads 9.4 MB of weights for 283 million multiply-adds, so 30 × 10¹² per second would take
1 TB/s. Forms with 64 accumulators per thread spilled 1.8 to 1.9 KB per thread (the compiled pipeline's metadata) and ran
26 to 37 % slower at 64 routes than half as wide ones.

Errors against fp64, same day: 159 recorded rows on the reduced model's layers 3 and 20, 1,500 outputs each of gate, up and
down, for 16 x 64 and 32 x 32 with scales by hand and 16 x 64 with the scale plane, which gave the same figures. The other
forms were not measured; 16 x 32 and the copied codes add in the same order. Relative to Σ|x·w| the fp32 sums' largest error
was 2.7e-8, as today, and their RMS error 1.2e-9 to 3.6e-9 against 1.2e-9 to 3.8e-9. Relative to the outputs' RMS one
largest error was above today's: down in layer 3, 3.9e-7 against 3.5e-7. Rounded to bf16, the errors equal today's: at
most 9.5e-4 of Σ|x·w|.

**Small chunks: the sums and the router (2026-12-12, two Macs, TP=2, `probe prefill`, not adopted).** Two candidates
for a one-chunk prefill (fewer than 4096 rows, where the two-chunk pipeline has no other chunk to overlap a sum with),
measured in one `leoctl acquire`, no throttle, 5 timed reps after 2 warm-ups, p50 ms per pass of 40 layers (rank 1;
rank 0 within 1 ms):

- **Column-split sums** (a synthetic test): 80 stand-in halves in a chain, each `mm` [P, 5120] x [5120, 5120]
  bf16 products, then its `all_sum` whole or per column slice as each slice is built. With little GPU work per half
  (mm = 1, 0.29 ms at P = 512) two slices save 12.8 ms at P = 512 and 13.9 at 640, but only 1.7 at 256 and 0.9 at 64,
  and four slices are worse than two at 512. With GPU work per slice the size of half of a layer's routed `down` at
  512 tokens (mm = 4: 1.49 ms per half, 0.75 per slice; `down` is 1.4 ms, above) the whole sum costs only 0.16 ms of
  exposed time per half (132.3 against 119.6 ms without sums), and splitting it costs time: 177.5 ms with two slices,
  278.7 with four (P = 512; +8 and +37 % at 640). Each slice adds a GPU command-buffer commit and a CPU-stream task,
  and MLX bounds the tasks in flight (`MAX_ACTIVE_TASKS` = 10, `scheduler.cpp`); the likely cause: with four slices the
  host spends 260 of the 279 ms waiting while it builds (11 ms of CPU). A column-split MoE sum (`down` and
  `v41_unpermute_reduce` per slice) would sit in that regime, so it was not built.
- **Router and sort** (`--variants gate,sort`: the router, then also the two `argsort`s and the takes of the sorted
  path, then zeros and no sum): real GSM8K prompts, ctx 0 / 448. `gate - skip` is 4.4 / 4.9 ms at P = 64, 5.0 / 5.0 at
  256, 4.7 / 3.3 at 512 and 6.7 / 5.4 at 640; `sort - gate` at most 1.7 ms. Alone (`--paths gate,sort`, 40 layers):
  router 0.10 to 0.14 ms per layer, sort 0.01 to 0.04. The whole of both is at most 8.4 ms of a 306 to 364 ms pass, so
  a counting sort or a fused top-6 could save only part of that.

**Short-prefill measurements (2026-12-07).** Two Macs, TP=2, attached to the resident hold.
`probe prefill` used real workload prompts, context 0, 10 reps in native / NAX / native order;
times are p50 [p10–p90] ms. At 171 rows and above the old normal path
already used NAX, so these rows compare forced native, not the old default.

| rows | native A1 | own (NAX) | native A2 |
|---:|---|---|---|
| 32 | 129.20 [128.91–129.42] | 87.87 [87.40–88.03] | 129.27 [129.00–129.55] |
| 48 | 157.47 [157.21–157.64] | 103.05 [102.81–103.43] | 157.35 [156.97–157.60] |
| 64 | 177.88 [177.30–178.21] | 113.57 [113.47–113.87] | 177.93 [177.76–178.49] |
| 96 | 211.08 [210.27–211.40] | 134.90 [134.05–135.32] | 211.00 [210.64–211.23] |
| 128 | 241.74 [241.44–242.87] | 150.84 [150.34–151.40] | 240.94 [240.54–241.32] |
| 150 | 259.51 [259.22–259.81] | 161.43 [160.88–166.03] | 259.87 [259.55–260.15] |
| 170 | 273.32 [272.23–274.95] | 168.31 [168.04–169.18] | 273.46 [272.49–273.71] |
| 171 | 273.30 [272.95–273.55] | 169.27 [168.49–170.07] | 273.93 [273.43–274.75] |
| 256 | 342.92 [342.10–343.26] | 204.36 [204.07–205.15] | 343.00 [342.26–343.05] |
| 512 | 517.02 [516.01–517.12] | 290.52 [290.02–290.77] | 516.63 [516.45–516.77] |

NAX saves 41–105 ms at 32–170 rows.

**Symmetric exactness gate (2026-12-07).** Each path generated a greedy continuation of at most
128 tokens; both paths scored both texts. ΔNLL is new − old; symmetric is the mean of the two
token-weighted directional means. CI95 uses 10,000 paired text-bootstrap draws; gate ±0.005 nats/token.

| Set | Prompts | ΔNLL old text | ΔNLL new text | Symmetric [CI95] | max cache rel L2 / first-step logits rel L2 | top-1 | gate |
|---|---:|---:|---:|---|---|---|---|
| HumanEval | 40 | +0.003465 | −0.001964 | +0.000750 [−0.000302, +0.001850] | 0.342 / 0.228 | 34/40 | pass |
| MBPP | 36 | +0.001259 | −0.002321 | −0.000531 [−0.001703, +0.000618] | 0.349 / 0.278 | 33/36 | pass |
| pooled | 76 | +0.002482 | −0.002120 | +0.000181 [−0.000620, +0.000983] | 0.349 / 0.278 | 67/76 | pass |
| GSM8K repeatability (>170 rows, normal vs normal) | 6 | — | — | — | 0 / 0 | 6/6 | byte-equal |

Ranks were bit-identical. The six GSM8K controls run the normal path twice in one binary; they check
repeatability, not equality across builds. Separately, the old and new builds produced byte-identical
tokens and logprobs on 12 GSM8K bench records, fixed2048 and all three primers.

QET A/B/C on the new build matched the 2026-12-06 pre-change run digest for digest on both ranks
for all three prompts, including byte-identical raw B logprobs and identical C divergence results.
A also matched the pinned `primer_leo_prefill 66a5f1ab…` (280 slots): each primer prefills one
2047-row chunk, already NAX. Against the external reference, B passed (ΔNLL −1.65e-8 over 6144
tokens, 99.854% logprob bits equal) and C matched 2048/2048 tokens per primer.

### Prefill router (`kernels/leo/router/`)

| kernel | files | replaces | Leo call site | exactness evidence |
|---|---|---|---|---|
| `leo_router`: the bf16 rows by the bf16 gate weight as a tensor operation with fp32 sums, 64 x 128 outputs per threadgroup of 256 | `router.metal`, `router.h`, `PROVENANCE.md` (derived from MLX's `steel_gemm_fused_nax`), loaded by `crates/leo-model/src/kernels/prefill_router.rs` | the fp32 copies of both operands (84 MB for the rows of a 4,096-row chunk), MLX's fp32 matmul of them and the division by the temperature | `prefill::ffn::PrefillFfn::gate_logits` from 1,707 rows (`prefill_router::dense`) | `kernels::prefill_router::tests` (bytes equal to the fp32 product at 1,707 to 4,224 rows, 384 and 16 experts; NaN, infinities, zeros, subnormals, overflow and cancellation in the rows and the weight) |

**Same bytes, half the operand width.** Router rows and weight are bf16 already, and a product of two bf16 values is exact
in fp32, so the bf16 operation adds the terms of the fp32 one, in MLX's order of K. That the tensor unit rounds the sums
alike for both operand types is measured, not documented; hence the tests on special values and on ragged row counts. The
form tried first (above, 2026-12-23) read the same bf16 memory but widened the values to fp32 operands.

**Where it runs.** Only where MLX would run that dense kernel on the copies. At K 5120, 2 to 1,706 rows take MLX's split-K
kernel, which adds partial sums in another order, and one row takes its vector kernel: both keep the matmul on fp32
copies. The choice depends on the shape only, so both ranks make the same one.

**Time alone (2026-12-24, one Mac, host-a, timed lease).** Per layer, over the model's 40 gate weights on random rows, in
48 interleaved blocks, with 95 % intervals. The product includes the division; "before" is the matmul on fp32 copies.

| rows | before | `leo_router` | the form tried first |
|---:|---:|---:|---:|
| 4,096 | 350.0 ± 0.3 µs | 172.4 ± 0.5 µs | 296.3 ± 3.5 µs |
| 2,048 | 176.6 ± 0.1 µs | 116.4 ± 0.1 µs | 259.8 ± 0.3 µs |

**In place (2026-12-24, two Macs, TP=2, `probe prefill-ops` with the old product as an arm added for this run, timed
lease).** A cold prefill of 8,192 rows, old and new in three interleaved pairs of rounds, 95 % intervals: 27.9 ± 4.9 ms less
GPU time on rank 0 (2,004.8 to 1,976.9), 27.6 ± 6.4 on rank 1, and 27.8 ± 5.3 less wall time. One pair each, so without an
interval, GPU time on rank 0: 8,192 rows after 129,024 cached tokens 27 ms less, after 67,584 23, and 2,000 rows after
129,024 1. The cold gain is about twice the 14 ms the kernel saves alone (80 calls). On rank 0 the trace shows one compute
encoder less per call (1,025 to 945) and the two chunks overlapping for 619 ms of the pass instead of 430, but the router
shares its encoder with other stages, so the trace does not say where the rest comes from.

**Bytes on live rows, same run.** One more pass per prompt ran both products on the same rows in all 40 layers on both ranks
and compared every fp32 logit after the division: no difference. Values per rank: 251,658,240 in chunks of 4,096 rows,
125,829,120 of 2,048 and 30,720,000 of 2,000; the 5,898,240 of the 128-row replays take the matmul in both. Every timed
pass left the same residuals and caches.

**Regression gate, same day:** pass, ΔNLL 0.0 in plain decode and −1.5e-8 nats/token in two-row verification.

### Prefill routes (`kernels/leo/routes/`)

| kernel | files | replaces | Leo call site | exactness evidence |
|---|---|---|---|---|
| `leo_route_select`: one threadgroup of 128 threads per row (4 simdgroups, 3 of 384 experts per thread); inputs the f32 logits [1, L, E], `gate.bias`, for image rows `gate.bias_vl` and the row mask, and the route scale; outputs the ids and weights [1, L, K] | `select.metal`, `routes.h`, `PROVENANCE.md`, loaded by `crates/leo-model/src/kernels/prefill_routes.rs` | the router's ten dispatches after its matmul: `logaddexp`, `sqrt`, the bias, `negative`, the full `argsort` of each row's E scores, the take of the first K, their sum, and the normalisation (+ 1e-20, division, scale); with image rows also the `where` that picks each row's bias | `prefill::ffn::PrefillFfn::gate_routes_image`, at every row count | `kernels::prefill_routes::tests` (bytes equal to the ops at 1 to 4,224 rows, 384 and 16 experts, text and image rows; ties, signed zeros, NaN, infinities, subnormals, any f32 bits, special biases), `prefill::ffn::tests::matches_omlx_bundle` |
| `leo_route_scatter`: one thread per route | `scatter.metal` | the second `argsort` (the inverse permutation), the division and two takes of the sorted path | `PrefillFfn::sort_routes`, after the stable `argsort` of the expert ids | as above |

**Selection order.** The ops take the first K of a stable `argsort` of −(score + bias): the lower expert id first among
equal sums (the two zeros are equal), NaN last. The kernel maps each sum to an integer with that order. Each simdgroup
takes its K best in K rounds, writes them to threadgroup memory (312 B at K = 6), and a candidate's rank is the number of
better ones among the 4 K. The weights are the unbiased scores, added one by one from the best as MLX's reduction of a
row this short adds them. The scores use the precise `exp`, `log`, `min` and `max`, which MLX's compiled library uses.

Alone at 4096 rows on the real weights and random activations (2026-12-23, host-a, GPU time per layer over all 40
layers, old and new interleaved in 24 blocks): selection and sort together 257 → 86 µs, the selection 148 → 29 and the
sort 109 → 57.

### Prefill SwiGLU (`kernels/leo/swiglu/`)

| kernel | files | replaces | Leo call site | exactness evidence |
|---|---|---|---|---|
| `leo_swiglu_fp8`: eight consecutive values per thread (a 4,096-row chunk's routes: 3.5 million threads instead of 28.3 million), threadgroups of 256 | `swiglu.metal`, `PROVENANCE.md` (derived from oMLX's `v41_swiglu_fp8_activation` and `v41_rope_activation`), loaded by `crates/leo-model/src/kernels/prefill_ffn.rs` | the census's `v41_swiglu_fp8_activation`, one value per thread | `PrefillFfnKernels::swiglu`: the routed and the shared expert at every row count, inside `grouped_expert` too | `kernels::prefill_ffn::tests::wide_swiglu_*` (bytes equal to the census kernel at 1 to 4,224 rows, on every bf16 value, NaN, infinities, subnormals and half-way values), `prefill::ffn::tests::matches_omlx_bundle` |

The largest magnitude of a 32-value group comes from four adjacent lanes instead of a whole simdgroup. The paired form on
the native block path (`v41_paired_swiglu_fp8_activation`) is the census kernel still: that path is forced only for
probes, the exactness gate and native byte replay (`MoePath::Native`).

Alone at 4096 rows on the real weights and random activations (2026-12-23, host-a, GPU time per layer, old and new
interleaved in 24 blocks): routed and shared SwiGLU together 304 → 203 µs, the routed 259 → 167 and the shared 45 → 37.

**The routes and the SwiGLU in place (2026-12-23, two Macs, the 1214 weights).** Whole prefill passes of 8,192 rows, the
kernels they replace against both new ones, interleaved in one process; GPU-busy time per pass, mean paired difference
with a 95 % interval. Residuals, draft taps and cache slots were byte-equal in every pass, and so were 2.65 × 10⁹
values per rank of the three kernels' outputs on the live activations of all 40 layers.

| Pass | Pairs | Rank 0, ms | Rank 1, ms | Wall, ms |
|---|---:|---:|---:|---:|
| nothing cached | 6 | 2116.1 → 2093.3 (−22.7 ± 1.6) | 2120.5 → 2099.9 (−20.7 ± 1.8) | −10.8 ± 8.1 |
| 129,024 rows cached | 4 | 2610.9 → 2583.9 (−26.9 ± 1.1) | 2590.1 → 2562.0 (−28.0 ± 5.2) | −26.5 ± 9.4 |

A served prompt was not measured.

### Window blocks of several sequences (`kernels/leo/batch_window/`)

| kernel | files | replaces | Leo call site | exactness evidence |
|---|---|---|---|---|
| `leo_batch_window` (byte copy, grid (row, the most rows of a block, B), template `ROW`; inputs `s0`-`s7` the B cached windows, placeholders past B, `rows` the new rows u8 [N, row], `meta` i32 [B, 8]: per sequence its block's first row and rows, the rows it takes of its cached window, its first new row and their number) | `batch_window.metal` (body only), loaded by `crates/leo-model/src/kernels/batch_window.rs` | the batched step's per-sequence `window_append` (slice + concatenate) and the block's zero pad + concatenate + reshape: 3 to 4 ops per sequence and layer; the two copies per stream and layer of a ragged verify's window blocks | `batch::attn::window_block` (each new slot 1 a view of its block row); `dspark::verify::batch::window_blocks` for the streams with a full window of a call on the tensor unit's projections (each block, stash and new slot 1 a view of the joined blocks) | `kernels::batch_window::tests::block_matches_window_append` (bytes equal to the pad + concatenate build at B = 1 to 8: fresh, filling, full and over-held windows, windows that are views of a larger array), and `batch::tests::batched_attn_matches_loop` (slots and outputs against the per-sequence loop); `ragged_blocks_match_concatenate` (1 to 8 streams of 1 to 16 rows, every rollback's window) and `dspark::verify::index::batch_tests::consecutive_native_blocks_equal_each_streams` (consecutive calls against each stream's own, a rollback of every stream after each, streams leaving and joining) |

- **Who uses it:** plain batched decode for every stream; a ragged verify on the tensor unit's projections (two or more streams, 9
  to 32 rows) for the streams with a full window. A stream that still fills its window and all other verifies keep their own
  copies.
- **What a view keeps.** Behind the kernel a stream's cached window, its rollback state and every window after a rollback are
  views of the joined blocks. The view alone keeps all of them: at eight streams of 3 rows 553 KB per layer where the
  stream's own block has 69 KB, so 19 MB more over 40 layers. The stream's next step builds a new block and lets the old one
  go. `Cache::bytes` counts a view's own rows, and a saved cache holds only those
  (`dspark::verify::batch::tests::a_window_of_a_joined_block_is_saved_alone_and_let_go`).

### Fused sampler (`kernels/leo/sampler.metal`)

The only kernels here that are not bit-identical to what they replace, except `asum` and `adraw`, which are. The others are
equal up to f32 rounding: sampling has no reference-runtime or stock kernel to match, and the sums run in its own fixed
order.

| kernel | file | replaces | Leo call site | exactness evidence |
|---|---|---|---|---|
| `leo_sample_*` (13 kernels: max, sum, level1, level2, compact, cut, write(_p), draw; asum, adraw; wsum, wdraw, only for the tests and `probe spec-policy`) | `sampler.metal`, loaded by `crates/leo-model/src/kernels/sampler.rs` | the earlier MLX `probs` / `draw` graph (sort of the whole row for top-p) on the DSpark draft, activation and verify rows, and the host f64 sampler of plain sampled decode; `asum` and `adraw` the MLX accept rule of a sampled verify (about 25 primitives, with the drawn weights written out) | `dspark::sample::{probs_rows, pick_token, pick_token_rows, spec_accept}`, the batched draft's picks (`dspark::draft::batch`), `dspark::verify::sampled_heads`; `wsum` and `wdraw`: only the tests' reference draw, `dspark::sample::draw` | `dspark::sample::tests`: `kernel_matches_mlx_reference` (e bit-equal to MLX's, p within 4 ulp of one normalizer ratio, nucleus flips only within f32 summation rounding of the target), `selection_ties_and_degenerate_rows`, `pick_consistency_batch_and_determinism` (rank bit-identity proxy: batch = alone, 50 repeats), `pick_rows_matches_single`, chi-square `plain_sampled_distribution` and `plain_sampled_distribution_rows` against the host rule, `spec_sampling_is_lossless` and the reduced-model `sampled_distribution` (check-long `_long`); `asum` / `adraw` byte-equal to the MLX rule: `spec_accept_matches_mlx_bit_for_bit`, `spec_accept_matches_mlx_on_whole_rows`; streams of any K in one call byte-equal to each stream's own chain: `sampled_heads_match_each_stream(_on_whole_rows)`; the helpers that combine partials byte-equal to loops in index order: `kernels::sampler::tests::partial_folds_match_loops` |

A row is split into chunks of 4096 entries, one threadgroup each. Each kernel writes per-chunk partials, and the
next combines them in chunk order, so the outputs are a function of the row alone (no float atomics). Every simdgroup
does so in its registers: its lanes load the list together, one entry each, and the f32 sums add the entries by broadcast
in index order, exactly a loop's additions. A simdgroup of a level, compact or cut kernel totals only its share of the 16
thresholds and passes them on through threadgroup memory. Such a helper needs all 32 lanes, so it may not stand under a
branch on the thread. Top-p is found by selection over the bits of e rather than a sort; see docs/dspark.md §11 for the
rule, its tie and cutoff definition, and the measured costs.
The `params` input is f32 [R, 2], with a temperature and top_p per row. `write_p` also writes each row's finite flag,
from the non-finite check in the max kernel's partials.

A verify's accept rule is two dispatches for all its sampled streams, whatever their K: `asum` (one threadgroup per
stream and chunk) writes the segment sums and last positives of the residual `max(0, p_m − q_m)` and of p_m, `adraw`
(32 threads per stream) takes the residual's when it has any weight, else p_m's, draws, and writes the packet, its
targets, m and the anchor. m, the leading accepts, takes only 2K reads of p and q, so every threadgroup finds it itself.
The streams' rows, drafts and packets lie one after another in shared buffers; `streams` i32 [B, 2] gives each stream's
(drafts before it, K). K = 0 draws from p_0. The packet's last slot is 1 iff all of the stream's rows are finite.

### Wide verify blocks: grouped MoE from 3 rows, row RoPE from 17 (`kernels/leo/moe_grouped/`, `kernels/leo/wide_proj/`)

| kernel | files | replaces | Leo call site | exactness evidence |
|---|---|---|---|---|
| `leo_moe_grouped_{plan,shared_up,up,down,shared_down,combine}` (expert-grouped routed MoE, the shared expert on the `_mma` helpers) | `moe_grouped.h`, `plan.metal`, `shared_up.metal`, `up.metal`, `down.metal`, `shared_down.metal`, `combine.metal`, `PROVENANCE.md` (derived from oMLX's `moe_up_nb`, `moe_up_nb_mma`, `moe_down_routed_nb`, `moe_down_shared_nb_mma`), loaded by `crates/leo-model/src/kernels/moe_grouped.rs` | the `_mma` tiles' `moe_up_nb_mma` + `moe_down_routed_nb` + `moe_down_shared_nb_mma` from 3 rows; above 16 rows (where the tiles stop) the rows kernels | `VerifyFfnKernels::moe_on` with `MoePath::Grouped` (`MoePath::of`: `mma` and at least `GROUPED_ROWS_TILES` = 3 rows) | bitwise the tiles on any block of ≤ 16 rows (`kernels::moe_grouped::tests`, the long check at 384 experts, `probe moe`'s byte-compare); section "Expert-grouped MoE" |
| `leo_rope_rows` (the wide tile's RoPE epilogue on the rows of a matmul) | `wide_proj/rope_rows.metal` (body only), loaded by `crates/leo-model/src/kernels/dspark_verify/proj.rs` | from 17 rows the RoPE of `leo_tile_wqb_rope`, after wq_b ran on MLX's `quantized_matmul` | `ProjKernels::wqb_rope` | **rounding-equal, not bit-equal**: the same f32 rotation expression on bf16 values as the tile's epilogue, but its input is the matmul's bf16 product, summed in another order than the tile's (wq_b + RoPE rel L2 1.3–2.8e-6, 99.998 % of outputs equal; `proj` tests: rel L2 < 2e-4, equal share > 0.995, and each row independent of R within 17..32) |

### Verify MoE at 1-2 rows: shifted fp4 decode, fused down (`kernels/leo/moe_rows/`)

| kernel | files | replaces | Leo call site | exactness evidence |
|---|---|---|---|---|
| `leo_moe_rows_{up,down}` (`moe_up_nb` with `fp4_decode8_x`; the routed and shared expert's down in one dispatch) | `moe_rows.h`, `up.metal`, `down.metal`, `PROVENANCE.md` (derived from oMLX's `moe_up_nb`, `moe_down_routed_nb`, `moe_down_shared_nb`), loaded by `crates/leo-model/src/kernels/moe_rows.rs` | the three rows kernels of the verify MoE without `mma` below `GROUPED_ROWS_ROWS` = 3 rows, and of the draft pass below `GROUPED_DRAFT_ROWS` = 3 rows | `VerifyFfnKernels::moe_on` with `MoePath::Rows` | bitwise the oMLX rows kernels at 1-32 rows (`kernels::moe_rows::tests`, with an exhaustive check of the decode); docs/design.md, "One-stream rows MoE" |

### Blocks of 2 to 5 rows: mix + pair, P·V + merge and mix + gate folds (`kernels/leo/verify_fold/`)

| kernel | files | replaces | Leo call site | exactness evidence |
|---|---|---|---|---|
| `leo_verify_fold_pair` (58 × 1024 threads at two rows: 56 matrix threadgroups of one output row per simdgroup over both rows, 2 Sinkhorn threadgroups) | `verify_fold.h`, `pair.metal`, `PROVENANCE.md`, loaded by `crates/leo-model/src/kernels/dspark_verify/fold.rs` | `leo_verify_mix_final_parts` + `v41_decode_gemv_fp8_nb` (wq_a / wkv) | `dspark::verify::attn::project` at two rows without tiles (a batched decode step of two sequences and a ragged verify of two rows too); the normed rows are written only on the kv and index source layers | bitwise the kernels they replace, per row, and row independence: `kernels::dspark_verify::fold::tests`; `verify_matches_reference` |
| `leo_verify_fold_pv_merge` ((heads / 8) × (head_dim / 32) × rows threadgroups of 64·CB threads; CB the least of 4, 8 and 10 that holds the longest query's key blocks, else 10) | `pv_merge.metal` | `v41_decode_attn_pv_bq` + `v41_decode_o_merge_bq` | `dspark::verify::attn::attention`: one stream's block of 2 to 5 rows with a full window; the batched and ragged calls keep the bq kernels | as above, at every row count |
| `leo_verify_fold_gate` (R rows and 384 experts: 48 matrix threadgroups of 1024 threads, R Sinkhorn threadgroups) | `verify_fold.h`, `gate.metal` | `leo_verify_mix_final_parts` + `v41_decode_moe_gate` | `dspark::verify::ffn`: at two rows without tiles `ffn_block_one`, which one stream's block takes, and `ffn_block`, which batched decode and the ragged verify take; at three rows `ffn_block_one` only, with or without tiles | as above, at 2 and 3 rows and 384 experts |
| `leo_verify_fold_gate_inline` (the same threadgroups) | `verify_fold.h`, `gate_inline.metal` | the same, for the four and five rows whose normed values `leo_verify_fold_gate` cannot hold in 32 KB of threadgroup memory: each lane makes the values it reads from the mixed row, the norm weight and the row's scale | `ffn_block_one` at four and five rows, with or without tiles | as above, at 4 and 5 rows and 384 experts |

Equal bits cannot show which kernels a call ran; `probe::verify::tests::folds_by_block` counts them for one stream's blocks,
batched decode steps and ragged verifies.

The folds of 3 to 5 rows are for sampled blocks, which run the wide tiles from three rows. Greedy blocks of three and four
rows, on the rows kernels, take them too, with equal bits; these were not timed (docs/design.md section 6, "One-stream
verify: local folds at 3 to 5 rows").

### Source layers of a one-stream verify: compressor and index keys (`kernels/leo/verify_source/`)

Loaded by `crates/leo-model/src/kernels/dspark_verify/source.rs` for `dspark::verify::index::compress_block`: a kv-source
layer's compressor and index keys for all rows of a one-stream block after a full window, in modes B and C. Mode A,
plain decode and the mode B streams of batched verifies keep `token_step` and the batched GEMVs; the mode C streams of
batched verifies have the next section's kernels. R is the block's rows, E the groups of `ratio` rows it completes.

| kernel | grid (threads, threads per threadgroup) | replaces | pipelines |
|---|---|---|---|
| `leo_source_proj` | 512 × 32, twice that with the gate; 128 | the compressor's MLX GEMV per row and weight matrix (`wkv`, and at ratio 2 `wgate`), at ratio 2 with the casts to f32; one simdgroup per weight row reads it once for 2, 4 or 8 token rows (`CB`, the least that holds R; a longer block takes several reads of 8) | 6: `CB` × ratio 1 or 2 |
| `leo_source_row` | E × 32; 32 | at ratio 2 the softmax over the two gates, the weighted sum and the cast to bf16; the norm; `v41_rope_activation` and `v41_pack_kv_exact` of the compressed row | 3: ratio 1, ratio 2 with and without a pending row |
| `leo_source_key` | E × 1,024; 1,024 | `wk` on the latent (an MLX GEMV per row), the norm, `v41_rope_activation` and `v41_pack_kv_exact` of the index key | 1 |

- **Bits.** The kernels keep MLX's reduction trees and every rounding point of the separate steps (PROVENANCE.md). The
  projections read the checkpoint's bf16 weights: the f32 copies that MLX's GEMV reads hold the same values. Evidence:
  `kernels::dspark_verify::source::tests` (each kernel against its chain, the f32 values before a rounding included,
  with zeros of either sign, subnormals, infinities and NaNs; the projections at 1 to 9, 17, 24 and 32 rows with every
  `CB`) and
  `dspark::verify::index::source_tests` (blocks of 1 to 6 rows at both parities around every change of mode, every
  rollback and the blocks after it, against `token_step` and the separate block path; a part of them in the routine
  check, all in check-long).
- **Row counts** are read at run time, so the ten pipelines serve every block.
- **Compiled at load.** `Draft::load` runs all ten once on zeros (`SourceKernels::warm`): 334 ms on rank 0 and 302 on
  rank 1 at a new build's first launch, 2 ms once the system has them in its shader cache (2026-12-24, two Macs).
  `blocks_reach_the_pipelines_compiled_at_load` holds the set to what blocks of 1 to 6 rows reach. A server builds the
  other verify kernels in its load step ("Pipelines built at load" above).
- **Time:** docs/design.md section 6, "One-stream verify: the source layers' compressor and index keys".

### Source layers of a batched verify: one index chain (`kernels/leo/verify_batch/`)

Loaded by `crates/leo-model/src/kernels/dspark_verify/source_batch.rs` for the mode C streams of a ragged verify
(`dspark::verify::index::block_steps`): each step of a source layer in one dispatch for up to eight streams, where the
steps ran stream by stream between cuts and joins. N is the streams' rows, S those and the pending rows, E the groups of
`ratio` rows the streams complete, M the rows their next buffers of a slot miss, C the ids a row selects, B the blocks of 8
keys of the longest stream.

| kernel | grid (threads, threads per threadgroup) | replaces | pipelines |
|---|---|---|---|
| `leo_batch_project` | 512 × 32, twice that with the gate; 128 | the batched GEMVs of `wkv` and `wgate`, the cast of the rows to f32, and per stream the join of its pending row with its rows. The output holds the streams' rollback states as they are; the new pending rows are its slices | 6: `CB` × ratio 1 or 2 |
| `leo_batch_row` | (E + M) × 32; 32 | per stream the pool, the cast and the norm; the join of the latents; RoPE and pack; per stream the join of the rows its next buffer of slot 2 misses with the new ones | 2: ratio 1 or 2 |
| `leo_batch_key` | (E + M / 32) × 1,024; 1,024 | the batched GEMV of `wk`, the norm, RoPE and pack; the same join for slot 3 | 1 |
| `leo_batch_blocks` | B × N; 256 | layer 20, per stream: the block maxima of `deepseek_v41_tile_topk`, the newest visible key's block +inf | 1 |
| (`deepseek_v41_index_select` on the maxima) | N × 1,024; 1,024 | per stream the tile top-k's sort, its merges past 4,096 blocks, and the sort of the valid ids | the census kernel's |
| `leo_batch_expand` | 8 blocks × N; 256 | per stream the expansion of blocks to key ids | 1 |
| `leo_batch_gather` | C × N; 256 | `CompressedParts::concat`: per stream the ids' validity and the take of its selected compressed rows, then the joins | 1 |

- **Dispatches** for 8 streams of 2 rows at 16K keys, from the projected rows to the joined compressed part (one Mac,
  reduced model, 2026-12-24, counted by MLX's encode hook): 362 → 36 in each of layers 2, 8 and 14, 432 → 64 in layers 20
  and 24 together (layer 20's candidate blocks are evaluated with layer 24, their first reader). With 3 rows each:
  365 → 39 and 438 → 70. 16 of them are the slots' updates.
- **What stays per stream:** the update of the idle buffers of slots 2 and 3, one MLX `slice_update` each, in place under
  the same conditions as every append (`cache::Grown::update` says what an append writes, `Grown::write` writes it).
- **Not on this path:** one-stream verifies, modes A and B, plain decode. Below `INDEX_MIN_ROWS` rows, and for a stream of
  more than 524,288 keys, the scores and the selection stay per stream; the gather runs on their joined ids. A call with a
  mode B stream, or whose streams select different numbers of keys, joins the selected rows with `CompressedParts::concat`.
- **Bits.** The arithmetic is that of `verify_source.h`; why the selection is the tile top-k's at every width is in the
  directory's PROVENANCE.md. Evidence: `kernels::dspark_verify::source_batch::tests` (each kernel against its chain stream
  by stream: 1 to 32 rows with every mix of pending rows, streams without a group, 0 to 64 missing rows, ids outside a
  slot, and candidate blocks below, at and past the 2,048 kept and past 4,096, with ties across the tiles, the newest block
  among the best and not, and streams of very different widths; zeros of either sign, subnormals, infinities and NaNs) and
  `dspark::verify::index::batch_tests` (consecutive blocks with a rollback of every stream after each, streams leaving and
  joining, mixed modes; a part in the routine check, 48 blocks of 12 streams in check-long).
- **Pipelines.** The load step builds them with the other decode calls' ("Pipelines built at load" above): every count is
  read at run time but `CB`, the token rows `leo_batch_project` takes per read.

### Draft pass: grouped MoE on the rows arithmetic, multi-row head (`kernels/leo/moe_grouped/`, `kernels/leo/draft_head/`)

| kernel | files | replaces | Leo call site | exactness evidence |
|---|---|---|---|---|
| `leo_moe_grouped_{shared_up_rows,shared_down_rows}` with the grouped `plan`, `up`, `down`, `combine` (the shared expert on the rows kernels' `fp8_rows_nb`, in columns of 2 rows) | `shared_up_rows.metal`, `shared_down_rows.metal`, `moe_grouped.h`, `PROVENANCE.md` (derived from oMLX's `moe_up_nb` and `moe_down_shared_nb` as well), loaded by `crates/leo-model/src/kernels/moe_grouped.rs` | the rows kernels `moe_up_nb` + `moe_down_routed_nb` + `moe_down_shared_nb` of the draft pass from 3 rows and of the verify MoE without `mma` from 3 rows | `dspark::draft::batch` (`MoePath::GroupedRows`, `GROUPED_DRAFT_ROWS` = 3) and `MoePath::of` (`GROUPED_ROWS_ROWS` = 3) | bitwise the rows kernels per row at 1-40 rows (`kernels::moe_grouped::tests::grouped_rows_matches_rows*`) |
| `leo_head_rows` (the head kernel with 2 weight rows per 16-lane group) | `draft_head/head_rows.metal` (body only), `draft_head/PROVENANCE.md` (derived from oMLX's `v41_bf16_head_fp32_output`), loaded by `crates/leo-model/src/kernels/dspark_draft.rs` and `crates/leo-model/src/head.rs` | `v41_bf16_head_fp32_output` on the batched draft pass's head and Markov head rows when they are more than one block holds; and the target's head calls of 8 or more rows that the tensor unit does not take (`head::half_logits_rows`: verify blocks, batched decode of 8 sequences) | `DraftKernels::head_rows` from `Draft::head_calls`; `head::half_logits_rows` from `ROWS_FROM` = 8 rows, in balanced calls of at most 24 rows | bitwise the census kernel's 1-row calls at 1-40 rows (`kernels::dspark_draft::tests::head_rows_kernel_matches_head`, `head::tests::rows_equal_their_one_row_calls`) |

### Draft of one stream (`kernels/leo/draft_stage/`)

Loaded by `crates/leo-model/src/kernels/draft_stage.rs` for `dspark::draft::batch`, the verify's taps, and the final
norm of every verify. Every kernel is bitwise the dispatches it replaces (the two of the width rule replace none); K is
the draft's depth, S the ring's 128 rows, R the verify's rows.

| kernel | grid (threadgroups × threads) | replaces | rows |
|---|---|---|---|
| `leo_fold_attn_in_m8g32_m8g32` (decode's) | 57 × 1,024 | `mix_final_b`, act-quant, `wq_a` and `wkv` on the one-row GEMV | one |
| `leo_draft_pair` | 224 × 256 | act-quant, `wq_a` and `wkv` behind the mix `v41_decode_mix_final_b`, whose own f32 act-quant it reads: MLX's `quantized_matmul` at 2 and 3 rows, `v41_mxfp8_gemv_rows` at 4 and 5 | one stream, 2 to 5 |
| `leo_draft_norm` | K × 320 | q's norm (10 MLX ops) and act-quant | one stream |
| `leo_draft_kv` | (S + K) × 32 | the key's norm, RoPE, act-quant, the append to the S ring rows, the cast to f32 | one stream |
| `leo_draft_rope_q` | 8 K × 256 | q's RoPE, the cast to f32, the SDPA's scale | one stream |
| `leo_draft_probs` | 32 K × 64 | the SDPA's sink column, softmax, NaN mask and slice; MLX's two matmuls stay | one stream |
| `leo_draft_rope_o` | 8 K × 256 | transpose, cast to bf16, inverse RoPE, act-quant of the attention output | one stream |
| `leo_draft_woa` | 128 × 256 | the `wo_a` einsum (MLX's one-row bf16 gemv) and its act-quant, on an MXFP8 copy of the weights | one |
| `leo_draft_woa_rows` | 128 × 256 | the same einsum (MLX's `gemv_wide`) and act-quant of 2 to 5 rows, on the same copy | one stream, 2 to 5 |
| `leo_fold_ffn_gate` (decode's) | 17 × 1,024 | `mix_final_b`, the router and the experts' act-quant | one |
| `leo_draft_last` | rows × 1,024 | the mix of the hyper-connection streams after the last stage or layer, the norm (`head::final_norm`) and the head's cast to f32: 15 MLX dispatches. Its last step rounds to bf16, so every f32 value it returns is a bf16 value | one stream's draft; every verify, of one stream or several. Each kernel set passes the epsilon of its config, the same 1e-20 for both today. The row count is read from the grid. Plain decode, batched or not, and drafts of several streams keep the chain |
| `leo_draft_markov` | 32,320 × 64 | the previous token's embedding row, the Markov head (`v41_bf16_head_fp32_output`'s order) and its sum with the logits | one stream |
| `leo_draft_confidence` | K × 256 | the checkpoint's confidence head (a logit) from the last stage's streams and the Markov embedding of the token before the row; replaces nothing | the block of every sampled request at K ≥ 4 (`--decode`) (docs/dspark.md section 5), 4 rows of one drafted alone and 3 of one drafted in a group, a call per stream; `probe spec-policy` |
| `leo_draft_width` | 1 × 1 | the survival of each of the K rows and the width from the confidences, the confidence head and the K − 1 thresholds; replaces the keep rule's MLX ops with another rule | as `leo_draft_confidence` in serving |
| `leo_draft_taps` | 60 R × 256 | the means over the hyper-connection streams at the three tap layers and their join | every verify block and batched trunk |

Without a kernel of their own: the first residual takes each token's embedding row into the four streams with one gather
(one stream), and the committed rows' main norm runs on `leo_draft_norm` (one stream; a prompt's rows too). `main_proj`,
`wq_b`, `wo_b` and the committed keys' `wkv` keep `Mxfp8Gemv::project` (for `wo_b` the one-row GEMV at one row only). One
stream's block has at most five rows; a longer one would take the separate `wq_a`, `wkv` and `wo_a`. Several streams keep the
separate calls: their projections merge into other products anyway.

The checkpoint stores `wo_a` in FP8 and the segment dequantizes it to bf16. For `leo_draft_woa` and `leo_draft_woa_rows`
the draft's load derives an MXFP8 copy of each stage's half (`load::woa_mxfp8`, 52 MB per rank for the three), beside the
bf16 weights that several streams' passes read, and refuses a copy that does not give back every bit, the sign of zeros
included. Decode's `v41_decode_woa` reads the same format but adds in another order, so its bits are not the einsum's.
`leo_draft_pair` keeps the separate calls' bits for scale bytes 1 to 246 of `wq_a` and `wkv`; the load refuses others (the
served 1214 snapshot has 116 to 120).

The kernels keep MLX's rounding points and reduction trees; PROVENANCE.md there says which. Exactness evidence:
`kernels::draft_stage::tests` (each kernel against its MLX chain, edge values included; the norm's f32 sum and inverse and
the f32 sums of the one-row `wo_a` and of the pair too, which the act-quant or bf16 would hide, and 2 million bf16 sums of
`wo_a` at 2 to 5 rows; the pair on every stage of the test draft, `wo_a` on both ranks' halves as well) and
`dspark::draft::batch::tests::one_stream` on the test draft's weights, against the separate calls with the experts on the
rows kernels at every row count: the two decode folds, the pair on the mix's rows, single stages of 1 to 5 rows on edge
residuals, prepared drafts at R = 1–6 and depths 1 to 5, after-read drafts on full and filling rings, and several streams
of 3, 4 and 6 rows; and the taps from the verify's own residuals. The test draft holds the 1017 snapshot's `wo_a`, not
the served 1214 one's (PROVENANCE.md). For the verify's norm also
`dspark::verify::head::tests::head_matches_block_refs` (the recorded last layer at R = 4, 5 and 6),
`trunk_norm_matches_the_chain` (blocks of R = 1–6 against MLX's chain) and the verify's block references (R = 2–6). What
the kernels are worth: docs/design.md section 6. The verify's norm saves 43 µs (± 9, 95 %) of a 14.7 ms two-row verify,
and 30 / 35 µs per call alone (rank 0 / rank 1; 2026-12-24, two Macs).

### Draft from a shortlist (`kernels/leo/draft_list/`)

Loaded by `crates/leo-model/src/kernels/draft_list.rs` for `dspark::shortlist`: the block of a sampled request alone
(docs/dspark.md section 5, "Shortlist"). R is the block's rows (4), N the logits of a row (49,152 or 129,280).

| kernel | grid (threadgroups × threads) | does | instead of |
|---|---|---|---|
| `leo_list_head` | one 16-lane simdgroup per output | the head on the rows named by id | the head on this rank's half |
| `leo_list_keep` | a simdgroup per chunk, 64 R chunks | each chunk's 16 best of logit + mean Markov bias | nothing |
| `leo_list_pick` | R × 1,024 | the 256 best of those | nothing |
| `leo_list_draw` | 1 × 1,024 | per row, in turn: the entries, their exact logits, the top log-probability, the nucleus and the draw | per row: the Markov head and the sampler, on the whole vocabulary |
| `leo_list_successors` | a row × 1,024 | a token's 64 successors, at load | nothing |

The head's values and the Markov biases have the bits of the kernels they stand for, so an entry's logit is the one that
the loop on the whole vocabulary gives. The distribution is the sampler's rule on the entries, its sums in f32 in one
fixed order, the same on both ranks. `kernels::draft_list::tests` compares every kernel with the rule computed in f64:
random logits, equal scores, successors that the picks or the list hold or lack, nuclei cut and not cut, rows that are
not finite. `dspark::tests::listed` does it for real blocks.

### Ragged verify attention and index kernels (`kernels/leo/verify_mq/`, `kernels/leo/index_ragged/`)

A ragged batched verify (section "Ragged batched verify" below) of two or more streams runs its window attention and
its mode C streams' index scores on these kernels from a row minimum, instead of one bq call over the joined blocks
and one native scores call and select per stream.

| kernel | files | replaces | Leo call site | exactness evidence |
|---|---|---|---|---|
| `leo_vmq_scores`, `leo_vmq_pv` (+ the census `o_merge_bq`): multi-query window attention, one threadgroup per (key block, query) for all heads in the scores, two 8-head groups per P·V threadgroup; each stream's window block bound as it is (inputs `w0`-`w7`) | `verify_mq/scores.metal`, `verify_mq/pv.metal` (the census `attn_scores_bq` header unmodified), `PROVENANCE.md` (derived from oMLX's `attn_scores_bq`, `attn_pv_bq`, `o_merge_bq`), loaded by `crates/leo-model/src/kernels/verify_mq.rs` | the ragged bq call (`attn_scores_bq` + `attn_pv_bq` + `o_merge_bq` over the joined window blocks) | `VerifyAttnKernels::ragged_attention`: B ≥ 2 streams and N ≥ `MQ_MIN_ROWS` = 6 rows (16 or 32 heads per rank) | `kernels::verify_mq::tests::mq_attention_matches_bq` (S, BMAX and the output bitwise each stream's own `window_attention`: B 2-8, R 1-6, window-only, per-token and block parts, 0 to 1000+ pooled rows, -1 and out-of-range indices), `mq_attention_is_batch_independent` (a row's bits whatever the other streams and their order) |
| `leo_index_ragged_full`, `leo_index_ragged_cand`: the index scores of every stream's rows in one dispatch, each stream against its own packed keys (inputs `k0`-`k7`), as f32 [1, N, widest] padded with -inf | `index_ragged/full.metal`, `index_ragged/cand.metal`, `index_ragged/index_ragged.h` (with `leo_packed_index_nax_cand.h`), `PROVENANCE.md`, loaded by `crates/leo-model/src/kernels/index_ragged.rs` | per stream `deepseek_v41_packed_index_mma` and `deepseek_v41_index_select` (one select over the N rows instead) | `dspark::verify::index::select_rows` (`select_ragged`): B ≥ 2 mode C streams with N ≥ `INDEX_MIN_ROWS` = 6 rows in all, each of at most 524,288 keys (`MAX_KEYS`, one scores chunk; a stream past it selects alone, chunked); layer 20's candidate blocks from the same scores (`leo_batch_blocks`) | `kernels::index_ragged::tests::ragged_scores_match_native` (bitwise the native kernel per stream: full and candidate modes, ratios 1 and 2, B 1-8 × R 1-6, visibility across a ratio boundary, key offsets, widths off the tile, -1 candidates), `ragged_scale_edges` (every e8m0 scale, the head-sum order case), `ragged_select_matches_native` (one select over the padded rows gives each stream's own selection) |

**Exactness boundary.** Both are bitwise against the kernels they replace, per stream, and independent of the batch:

- the attention keeps every rounding point and summation order of the bq kernels (the same MMA steps per element,
  the census merge), so a query's output is its stream's own `window_attention` bit for bit whatever the other
  streams (the rank bit-identity proxy);
- the index scores keep the native kernel's rounding points, 8-head trees and cross-tree order (nax_cand's NAX layout,
  section "Prefill index scoring and selection"), so a row's scores are its stream's native scores bit for bit, with
  nax_cand's caveat: a 128-term fp4 dot is exact in f32 in any order only while its scale groups' partial sums fit
  24 bits (scale groups within about 11 binades); past that the native kernel's sum depends on its order too.

The whole path is tested over its range on the reduced model: `dspark::verify::batch::tests::
ragged_core_matches_each_stream` (N 4 to 32, the attention's row minimum and just below it) and
`ragged_index_matches_per_stream` (and its check-long twin with a 128K cache; the index row minimum and just below)
are bitwise each stream's own attention; `probe::verify_batch::tests::kernel_pins_give_the_same_bits` runs batches
of 3 to 18 rows with each kernel pinned on and off against bq and the native index: every stream bitwise.

**Rows served.** Only ragged calls of two or more streams: at least `MQ_MIN_ROWS` rows of mode B and C streams for the
attention, at least `INDEX_MIN_ROWS` mode C rows (without the streams past one scores chunk) for the index. That is a
function of the streams' rows and positions only, so both ranks choose the same. B = 1 (the single-stream verify), a
ragged call below the minimums, decode and batched decode are unchanged. `probe verify-batch --ragged-attn bq,mq
--ragged-index native,ragged` pins either kernel for every such call, to compare the two paths in one build
(docs/ops.md).

**Measured** (one Mac, 2026-12-05; `leo-rank probe verify-kernels`, synthetic inputs at the real per-rank dims, every
stream at the context, 40 layers (index: 8) chained, median of 15-21 reps, ms per verify cycle). The attention, bq
(`bq_all`, the joined blocks given) → mq (`mq_all`):

| layout (N) | 2K | 16K | 128K |
|---|---|---|---|
| 2 × 1 (2) | 1.85 → 2.64 | 2.60 → 2.12 | 1.48 → 2.06 |
| 2 × 2 (4) | 1.64 → 2.05 | 2.60 → 2.04 | 1.70 → 2.04 |
| 3-2 (5) | 1.98 → 2.10 | 1.98 → 2.10 | 2.02 → 2.09 |
| 3 × 2 (6) | 2.25 → 1.98 | 2.89 → 2.06 | 2.29 → 2.02 |
| 3 × 3 (9) | 3.28 → 2.46 | 3.27 → 2.46 | 2.84 → 2.46 |
| 4 × 4 (16) | 3.82 → 3.35 | 3.80 → 3.21 | 3.89 → 3.20 |
| 6-5-5-4-3-2 (25) | 5.67 → 4.31 | 5.71 → 4.30 | 5.84 → 4.30 |
| 6 × 5 (30) | 6.49 → 5.08 | 6.54 → 5.09 | 6.74 → 5.13 |

mq costs about 2 ms up to 6 rows (a launch floor). Below 6 rows bq is mostly the faster (at 16K one run gave it
2.6-2.8 ms at N = 2-4; single cases vary by up to 0.9 ms); from 6 rows mq is the faster, or within 0.05 ms, at every
context and layout measured (N = 6-30, two runs): hence `MQ_MIN_ROWS` = 6. The index, per stream (the
probe's `native`: each stream's scores, one select over the padded rows and layer 20's `tile_topk`, without the
padding join, which the per-stream path does not run; it runs B selects) → ragged (`index_scores`, `select`,
`tile_topk`), the 8 index layers:

| layout (N) | 2K | 16K | 128K |
|---|---|---|---|
| 2 × 1 (2) | 0.30 → 0.69 | 0.59 → 1.17 | 1.26 → 1.39 |
| 3 × 2 (6) | 0.37 → 0.61 | 0.94 → 1.38 | 2.57 → 1.79 |
| 4 × 2 (8) | 0.39 → 0.63 | 1.13 → 1.22 | 3.24 → 2.08 |
| 3 × 3 (9) | 0.39 → 0.57 | 1.14 → 0.94 | 3.37 → 1.95 |
| 2 × 5 (10) | 0.33 → 0.52 | 1.19 → 0.82 | 3.53 → 1.77 |
| 4 × 4 (16) | 0.47 → 0.57 | 1.81 → 1.04 | 5.46 → 2.58 |
| 6-5-5-4-3-2 (25) | 0.70 → 0.67 | 2.68 → 1.35 | 8.28 → 3.82 |
| 6 × 5 (30) | 0.73 → 0.65 | 3.13 → 1.38 | 9.71 → 4.12 |

In this probe the ragged candidate kernel has a floor of about 0.25 ms over the 4 candidate layers, so at 2K it gains
only from about 25 rows, at 16K from about 9 and at 128K from about 3. The probe's native side counts one select where
the per-stream path runs B, and leaves out the padding join of the per-stream scores (0.5-0.7 ms over the three
classes), which neither path runs. On two Macs, in the real verify (below), the ragged path is no slower from 6 rows
at any context, so `INDEX_MIN_ROWS` = 6.

**Two Macs** (2026-12-05; `probe verify-batch --part all,attn,index --ragged-attn bq,mq --ragged-index
native,ragged`, TP, attached to the resident segment, greedy, prefilled prompt text, 20 reps after 2 warm-up, wall
p50 ms; the four kernel pairs run one after another per case in one build, main's build before and after it in the
same session). `attn` is the one ragged window attention per layer over the 40 layers on inputs built beforehand,
`index` the rest of the attention core (window blocks, the streams' compressors and indexers with their selections);
the core is their sum. bq / native → mq / ragged:

| layout (N) | ctx | attn | index | core | whole cycle |
|---|---|---|---|---|---|
| 6 × 5 (30) | 2K | 6.24 → 4.58 | 5.26 → 4.94 | 11.50 → 9.52 | 66.9 → 64.5 |
| | 16K | 6.25 → 4.57 | 6.16 → 3.89 | 12.42 → 8.46 | 70.3 → 65.5 |
| | 128K | 6.23 → 4.58 | 13.70 → 7.39 | 19.93 → 11.97 | 80.4 → 69.2 |
| 5 × 6 (30) | 2K | 6.23 → 4.57 | 4.08 → 4.41 | 10.30 → 8.98 | 69.1 → 66.7 |
| | 16K | 6.22 → 4.54 | 5.90 → 3.66 | 12.12 → 8.20 | 72.3 → 67.7 |
| | 128K | 6.22 → 4.56 | 12.94 → 6.76 | 19.16 → 11.32 | 81.3 → 71.3 |
| 8 × 4 (32) | 2K | 6.63 → 4.85 | 6.49 → 5.72 | 13.12 → 10.57 | 68.1 → 65.5 |
| | 16K | 6.64 → 4.85 | 7.19 → 4.92 | 13.82 → 9.78 | 71.3 → 66.6 |
| | 128K | 6.64 → 4.84 | 16.39 → 8.70 | 23.02 → 13.55 | 81.4 → 70.9 |
| 6-5-5-4-3-2 (25) | 2K | 5.41 → 3.96 | 5.59 → 4.95 | 11.00 → 8.91 | 61.6 → 59.2 |
| | 16K | 5.42 → 3.96 | 5.74 → 4.19 | 11.16 → 8.14 | 64.5 → 60.5 |
| | 128K | 5.42 → 3.96 | 12.27 → 7.22 | 17.69 → 11.17 | 73.0 → 64.1 |
| 6 × 5, contexts 2K / 16K / 128K mixed | | 6.23 → 4.57 | 7.86 → 5.30 | 14.10 → 9.86 | 73.7 → 67.8 |
| 3 × 3 (9) | 2K / 16K / 128K | 2.47 → 1.87 | 2.67 / 2.86 / 5.39 → 2.71 / 2.40 / 3.59 | | 33.3 / 34.4 / 37.7 → 32.9 / 33.3 / 35.3 |
| 2 × 4 (8) | 2K / 16K / 128K | 2.20 → 1.71 | 2.00 / 2.04 / 4.05 → 2.09 / 2.06 / 2.95 | | 30.4 / 31.3 / 33.7 → 30.0 / 30.4 / 32.1 |
| 3 × 2 (6) | 2K / 16K / 128K | 1.84 → 1.40 | 2.44 / 2.59 / 4.34 → 2.44 / 2.15 / 3.36 | | 28.3 / 29.1 / 31.3 → 27.2 / 27.6 / 29.3 |

- Spread: attn p90 mostly within 0.05 ms of p50 (one case 0.5 ms; up to 0.7 ms at N ≤ 9), rank 1 within 0.2 ms of
  rank 0; index p90 up to 1.6 ms above p50 at 2K and 16K and up to 0.9 ms at 128K, rank 1 up to 1.6 ms above rank 0. Main's
  build before and after (whole cycle) within 0.6 ms of each other and of the bq / native pair of the new build.
- Saved at 25-32 rows: mq 1.5-1.8 ms whatever the context; the ragged index -0.3 to +0.8 ms at 2K (within that
  part's spread), 1.6-2.3 ms at 16K and 5.0-7.7 ms at 128K. At 6-9 rows: mq 0.45-0.6 ms, the ragged index -0.1 to
  +0.5 ms at 2K and 16K and 1.0-1.8 ms at 128K.
- Against the 4 ms budget for the ragged attention, compressor and indexer of six 5-row streams: the core is 9.5 ms
  (2K), 8.5 (16K) and 12.0 (128K). The attention alone is 4.6 ms: the bitwise kernels' P·V and merge (2.9 ms at
  8.3 TFLOPS on one Mac) and scores (1.75 ms at 13.8 TFLOPS) run on the SIMD-group MMAs; the tensor units would save
  11-24 % only (below). The rest is the index part: at 2K and 16K mostly the window blocks (about 1.2 ms) and the
  compressors' per-stream steps; at 128K the index scores' full scan (about 3 ms of the 7.4 at 31-34 TFLOPS) and
  layer 20's tile top-k (0.7 ms).
- Bitwise: every pair's outputs (the whole cycle's packets, log-probabilities and taps, and the attn and index parts'
  outputs) have the same `out_digest` in every case, and the same as main's build; the ranks agree in every case.
  `--check` against bq / native over 200 cases (rule / rule, rule / ragged, mq / rule, mq / ragged; 6 × 5, ragged,
  3 × 3, 3 × 2, 2 × 4; greedy and mixed heads; contexts 120 (mode A), 2K, 16K and 128K, and the three mixed in one
  batch): relative L2 0, |Δlp| 0, every target and every stream equal. `bench --nll-batch 6 --nll-verify-rows
  6,5,5,4,3,2` (24 texts, 2283 tokens): every record's log-probability bits equal to main's build and on both ranks
  (ΔNLL against each text alone +0.0015, as main). QET A, B and C pass (B: ΔNLL -1.6e-8, max |Δlp| 2.0e-4; C 90.4
  tok/s, no divergence).

**Measured and not adopted** (one Mac, 2026-12-05, at N = 30):

- a fused P·V + merge (one threadgroup per (dims, query) through every block, the partials kept on chip): bitwise,
  but 2.5-6× slower than `leo_vmq_pv` + `o_merge_bq`; so was packing all four head groups in one P·V threadgroup
  (two per threadgroup was the fastest of 1, 2 and 4);
- the products on the tensor units (bf16 operands, `omlx_dsv4_sparse_attention_nax`'s layout): rounding-only (rel L2
  ≤ 2e-3 against bq) and only 11-24 % faster than mq, under the 25 % that would have justified giving up bitwise
  equality.

## Batched decode (several sequences, `batch/`)

A batched decode step (`Model::decode_batch`, B = 2 to 8 sequences, each one token on its own cache at its own
position) builds its window block with `leo_batch_window`, which a ragged verify shares (section "Leo's own kernels"); the
projections, the MoE and the head run on the verify block's kernels: from 3 rows the projections on the tiles and the
MoE expert-grouped, its shared expert on the tiles from 5; at 2 rows the rows kernels with the mix folds. See design.md
§5. The attention core and the compressor / indexer run the B sequences at once, each row bit for bit its sequence
decoded alone; per layer:

### Attention core across sequences (`batch::attn`)

- One window block u8 [B, window + 1, window_row] in one dispatch (`leo_batch_window`): row b is sequence b's
  `window_append` kv, zero past it: the nw_b = min(position, window, held) + 1 rows its query reads (the cached
  window's first rows, then the new row; the zeros are never read: every wi entry is < nw_b), and wi i32
  [B, window], row b `window_idx(window, nw_b - 1)`. Each cache's new slot 1 is a view of its block row's last
  `window` rows, as `window_append` keeps them.
- The compressed part: each sequence's (compressed rows, selected ids) from the compressor / indexer (next
  section) on a layer that compresses or indexes, gathered as the verify block's mode B gathers its tokens'
  (`CompressedParts::per_token`, one `take` per sequence); a layer that does neither (it reads the last source
  layers' rows and selection) reuses them.
- The verify block's three bq kernels, `v41_decode_attn_scores_bq`, `v41_decode_attn_pv_bq` and
  `v41_decode_o_merge_bq` (`VerifyAttnKernels::seq_attention`), one request per sequence (grid.z, o_merge grid.y):
  template `WSTRIDE` = (window + 1) · window_row (each request's own window; the verify block uses one row) and
  `WIS` = window (each its own wi; the verify block 0), meta row b `[window, cs_b, nw_b, ncs_b, nb_b, offs_b, cmax,
  nbmax]`. The verify block's calls and specs are unchanged (`specs_match_every_recorded_call`).

The bq kernels do decode's split attention arithmetic in the same order (the same MMA scores and prefix maxima,
bf16 p, PV tiles, merge recurrence, sink, inverse RoPE and act_quant as `v41_decode_attn_scores` +
`leo_fold_attn_pv_merge`), so each row equals the split attention of its sequence alone. Tests:
`kernels::dspark_verify::attn::tests::seq_attention_matches_split` (B = 1 to 8; window fills of 1, 2, 15, 65, 128
and 129 rows; 0 to 512 indices with unset and out-of-range ones; 0 to 1000 pooled rows; with and without the
compressed part; every row's bits) and `batch::tests::batched_attn_matches_loop` (the core against the per-sequence
loop `attn_loop` on the reduced model, every layer's output and every cache slot bit for bit, one step at B = 2, 8;
in check-long `_three` runs 3 steps at B = 2, 3, 6, 8 over s1, s2, s3, the verify caches, a fresh cache and synthetic
caches at 2K and 16K positions; `_long` adds a 128K cache over 32 steps). Per layer the core is 3 attention dispatches for
the B sequences instead of 2 per sequence, plus the window block (one dispatch) and one cut of each new slot.

### Compressor and indexer across sequences (`batch::index`)

At B ≥ 2 the compressor / indexer layers run once for the B sequences instead of `token_step` per sequence. Every
GEMV (compressor wkv / wgate, index-key wk, head weights) is one batched GEMV `W @ x` with x [rows, K, 1]: MLX's
GEMV kernel with the same tiling as one row alone, so each row's sums are its own (`x @ W.T` with x [rows, K] takes
a matmul kernel and rounds differently; measured 2026-12-04, reduced model). Norms, RoPE (per-row cos / sin),
fp4 / fp8 packing and the index query's fp4 act-quant run over all rows; the index query's wq_b is one `each_row`
pass (a ragged verify's of 9 to 32 rows: one tensor-unit product, "Dense projections on the tensor unit"). Per sequence stay
the compressor's pending rows and group phase (sequences completing a group pool together),
the index scores (each sequence's own keys or candidates), and layer 20's candidate blocks (`tile_topk`, latest-key
rule). Selection: one `deepseek_v41_index_select` over the B rows' scores, each padded with -inf to the widest row
(candidate ids padded with -1), count = min(topk, widest); row b keeps the last min(topk, n_b) ids. The kernel
writes the unselected count's -1s first, then the selected ids in position order, and padding only adds -inf scores
past a row's own, so row b's ids equal its selection alone; a row past one scores chunk (524 288 keys) selects
alone. Exactness: `batch::index::tests::batched_index_matches_token_step` (check.sh: B = 2, 8, one step),
`_three` (check-long: s1 with fewer than top-k keys, s2 / s3 both ratio-2 parities, verify caches, fresh, synthetic
2K and 16K; B = 2, 3, 6, 8, 3 steps) and `_long` (check-long: also 128K, 8 steps) compare against `token_step`
per sequence: (kv, idx), token state and cache slots bit for bit.

**Selections known without scores.** A row of at most `index_topk` (512) keys, all visible, selects every one of
them: the select is `sort(where(score > -inf, id, -1))` of the top `min(topk, width)` scores, so on finite scores
its ids are `0 .. width` in order whatever the scores. `decode::index::known_selection` builds them on the host: on a
full-scan layer `0 .. width`; on the candidate source layer also its candidates, every block expanded (`0 .. blocks ·
block`, uncapped below `candidate_blocks`); on a candidate layer whose candidates hold at most `topk` ids (so they are
`0 .. n`) n - f -1s and then `0 .. f`, f of them below its visible keys. Such a row runs no index query, head
weights, scores or select, in the token step (`token_step`: mode A), in mode B's selection of a single-stream verify
(`token_parts`; the block's queries' `each_row` too when every row of it is known) and in the batched step
(`batch::index`: batched decode and the mode B waves of a batched verify; the queries and weights only when a row
needs its scores). Below 512 keys per layer (positions below 512 on the ratio-1 layers, below 1024 on the ratio-2
ones), as thinking replies to short prompts are, every index layer's selection is known. Exactness: the same ids bit
for bit as the scores and the select (`dspark::verify::index::tests::known_selection_is_the_scored_one`: one row of
random queries, weights and keys at 1 to 700 keys around the block and `topk`, both ratio-2 parities, a zero query,
layer 20's candidates and a candidate layer on them; None past 512); the reduced model's recorded verify bundles still
match (`verify_matches_reference`); `batched_index_matches_token_step` held against the scored `token_step` before the
token step took the same rule. A NaN score (a non-finite hidden state) would not be selected by the kernel; a known
row takes it.

Measured (two Macs, 2026-12-12, one `leoctl acquire`, no throttle; main's build, this one, main's again; `probe
verify-batch --streams 1..6 --rows 2..6` and six ragged mixes of 7-29 rows, sampled and greedy heads, TP, 20 reps,
wall p50; every case's `out_digest` equal across the three runs and on both ranks): the `index` part (window blocks,
compressors and indexers with their selections, timed alone) fell 45-49 % at a context of 256 tokens (0.9 / 1.9 / 2.9
/ 4.7 / 5.6 ms less at 2-3 / 4-8 / 9-16 / 17-24 / 25-30 rows; main's two runs within 1.3 % median) and 14-18 % at 512
(only the ratio-2 layers' rows have fewer than 512 keys there). Served d5, thinking at T 1.0 / top_p 0.95 (24 GSM8K
prompts per cell, 256 tokens, closed arrivals; three warm launches of each build alternating, each build's first launch
left out, launches within 0.3 %): aggregate +1.1 / +2.0 / +2.0 % at 1 / 4 / 6 streams (with the head change below);
code at T 1.0 +3.1 / +6.0 / +7.9 %, code greedy +3.2 / +5.4 / +4.8 %, GSM8K at T 1.0 +1.8 / +3.1 / +4.6 % (12
requests per cell). QET A-D passes with the same numbers as before (part B ΔNLL -1.6e-8, 99.854 % of the log-probability
bits equal).

### Measuring loop against batched

`probe batch --attn loop|batched` times whole batched steps (docs/ops.md, "Measurement tools"). The forced loop gives
the batched step's bits (`batch::tests::forced_attn_loop_is_the_step`), so the two differ in time only.

The parts of the core alone, measured 2026-12-04, real model, two Macs (rank 0's numbers; rank 1's differ by up to
28%, in the same direction: at 2K, B = 6, loop 8.79 and batched 4.47 ms): wall p50 of 20 reps per step of the 40
layers, blocking, random rows on deep copies of prefilled caches, at B = 6 / 8, the batched core still building its
window block by pad and concatenate. Window: the window appends, batched the window block; attn: window plus
attention, from prepared compressed rows; index: the compressor / indexer; compress: the compressor alone, per
sequence on both paths; mixed: the three contexts round-robin across the batch.

| context | part | loop B6 | batched B6 | loop B8 | batched B8 |
|---|---|---|---|---|---|
| 2K | all | 6.89 | 3.99 | 9.15 | 4.78 |
| 2K | window | 0.97 | 1.48 | 1.28 | 1.83 |
| 2K | attn (window + attention) | 4.09 | 2.96 | 5.18 | 3.57 |
| 2K | index (compressor + indexer) | 3.05 | 1.21 | 3.90 | 1.57 |
| 2K | compress (same code) | 0.86 | 0.86 | 0.96 | 0.99 |
| 16K | all | 7.35 | 4.20 | 9.95 | 5.51 |
| 16K | window | 0.95 | 1.46 | 1.28 | 1.86 |
| 16K | attn | 4.03 | 2.96 | 5.28 | 3.63 |
| 16K | index | 3.73 | 1.95 | 4.53 | 2.45 |
| 128K | all | 9.68 | 6.28 | 13.50 | 7.96 |
| 128K | window | 0.95 | 1.47 | 1.29 | 1.85 |
| 128K | attn | 4.00 | 2.97 | 5.41 | 3.79 |
| 128K | index | 6.01 | 4.03 | 7.40 | 5.20 |
| mixed 2K / 16K / 128K | all | 7.52 | 5.32 | 10.19 | 6.69 |
| mixed | attn | 3.90 | 2.94 | 5.17 | 3.61 |
| mixed | index | 4.16 | 3.15 | 5.11 | 2.97 |

Times in ms. That window block (window appends, pad and concatenate) cost more than the loop's appends and was about
half of the batched attention part from B = 4 (46-51%; 39-40% at B = 2). At B = 1 the batched core is slower (2K
all 1.27 against 1.56 ms) but never runs there: B = 1 is the decode step.

With the window block kernel (`leo_batch_window`, the same day and method, 10 reps, ms):

| context | B | window, batched | attn, loop / batched | all, loop / batched |
|---|---|---|---|---|
| 2K | 6 | 0.75 (was 1.48) | 4.16 / 2.36 (was 2.96) | 6.96 / 3.20 (was 3.99) |
| 2K | 8 | 0.90 (was 1.83) | 5.46 / 2.85 (was 3.57) | 9.47 / 3.89 (was 4.78) |
| 16K | 6 | 0.74 (was 1.46) | 4.13 / 2.35 (was 2.96) | 7.43 / 3.85 (was 4.20) |
| 16K | 8 | 0.77 (was 1.86) | 5.40 / 2.85 (was 3.63) | 10.17 / 4.86 (was 5.51) |
| 128K | 6 | 0.64 (was 1.47) | 4.01 / 2.35 (was 2.97) | 9.70 / 5.77 (was 6.28) |
| 128K | 8 | 0.73 (was 1.85) | 5.21 / 2.82 (was 3.79) | 13.63 / 7.62 (was 7.96) |
| mixed | 6 | 0.74 (was 1.41) | 4.15 / 2.36 (was 2.94) | 7.68 / 4.92 (was 5.32) |
| mixed | 8 | 0.76 (was 1.83) | 5.45 / 2.83 (was 3.61) | 10.32 / 5.99 (was 6.69) |

The window block is now 26-32% of the batched attention part and below the loop's appends (0.92-1.32 ms).

Whole steps, `probe batch --steps 48 --warmup 3 --attn loop|batched` (step wall p50, ms; per-stream tok/s):

| workload | B | loop | batched | tok/s per stream, loop / batched |
|---|---|---|---|---|
| code (humaneval, mbpp), 2K, greedy | 2 | 15.77 | 15.51 | 64.4 / 65.6 |
| | 4 | 25.65 | 24.13 | 39.8 / 42.1 |
| | 6 | 31.48 | 28.89 | 32.4 / 35.2 |
| | 8 | 34.97 | 32.01 | 28.9 / 31.9 |
| thinking, 16K, temperature 1, top-p 0.95 | 2 | 16.16 | 16.03 | 62.8 / 63.5 |
| | 4 | 26.80 | 24.56 | 37.7 / 41.5 |
| | 6 | 33.46 | 29.88 | 30.3 / 34.2 |
| | 8 | 36.35 | 32.85 | 27.8 / 31.2 |

The two cores gave the same per-step logits / token digests in every case, and the ranks the same digests. With
the batched core `bench --nll-batch 6` (27 texts, 3,051 row-steps) gave every row's log-probabilities bit for bit
as with the per-sequence core (mean ΔNLL against plain decode 3.8e-3 nats/token, unchanged); QET passed. With the
window block kernel, `probe batch --steps 32 --attn batched` gave the same digests again (ranks equal), at B = 6
28.67 ms (code) and 29.16 ms (thinking) per step, at B = 8 31.22 and 31.94 ms (35.9 / 35.1 and 33.0 / 32.2 tok/s per
stream): 0.2-0.9 ms below the pad and concatenate build, most of the core's saving overlapping other layers' GPU
work in the step.

### Four-row decode timeline

Measured 2026-12-04 on two Macs with both links, resident weights, no throttle. `probe batch` used HumanEval and
MBPP prompts, greedy picks, four warmups and 48 measured steps. TP p50 was 11.14/11.08 ms at B = 1 and
23.47/23.48 ms at B = 4 (rank 0/1); rank 0's rates were 91.7 and 43.3 tok/s per stream respectively, 173.3 tok/s
aggregate at B = 4. Trace-off/trace-on/trace-off B = 4 was 24.00/23.47/23.52 ms on rank 0. Thread CPU time at B = 4
was 7.80/9.66 ms, below the step period. Synthetic read peaked at 1.077/1.069 TB/s (best p50), copy at
1.039/1.036 TB/s.

| Isolated stage, B = 4 | Wall p50 ms (r0/r1) | Effective GB/s (r0/r1) | Dominant cost indicated |
|---|---:|---:|---|
| Attention projections, wide tiles | 4.88/4.87 | 591/591 | Mixed weight reads, mix and sum |
| Attention mix + norm (in projections) | 1.39/1.32 | 57/60 | Small, launch/latency-heavy |
| Attention/window and compressor/indexer (independent caches) | 2.46/3.16 | — | No comparable byte count |
| FFN mix | 1.31/1.35 | 60/59 | Small, launch/latency-heavy |
| MoE, per row (includes gate and sum) | 15.82/15.83 | 627/626 | Largest weight-traffic stage |
| Router gate (in MoE, top-k still in up) | 1.11/1.03 | 141/153 | Small, launch/latency-heavy |
| Engram (adjacent history proxy) | 0.81/0.81 | 241/239 | Small, latency-heavy |
| Plain head + greedy pick/logprob | 1.08/1.08 | 610/612 | Projection, gather and pick |

Isolated probes (`probe stages --stage-set all`, and the batched attention core timed alone on independent caches,
2K, ten reps) use analytic bytes, not a DRAM
counter. The head with sampling was 1.28 ms on either rank. The disjoint greedy stage proxies sum to 26.35/27.10 ms,
12–15% above in-step wall time, so the rows are not an exclusive timeline. The public Metal device does not expose
per-dispatch timestamps or ALU/occupancy counters; these are stage classifications, not hardware kernel limiters.

In one matched steady step per batch on both ranks, there were 82 TpAllSum groups (40 attention + 40 FFN + 2 Engram),
1/4 work requests per group at B = 1/4. Each request is 10 KiB payload and 20 KiB framed on the first link. B = 4
averaged 0.28 GB/s framed per rank per direction over the step. Local post to receive reap was 7.21/6.10 µs median
(B = 1: 5.46/5.08 µs). Its interval union over the graph-build-through-submit window was 1.083/1.166 ms at B = 4
and 0.476/0.465 ms at B = 1. All of it falls inside GPU command-buffer envelopes, which cover 99.6–99.7% of
those windows. Transport follows the producer's doorbell; the sum consumer depends on the receive. Because the
envelopes include GPU spins, that intersection cannot resolve overlap with useful compute or exposed GPU wait.
TP minus Identity was +1.51/−0.09 ms at B = 4 and +0.19/−0.42 ms at B = 1; different routes/caches and the
rank-local difference prevent interpreting that as pure transport overhead. B = 4 absolute rank post skew was
about 10 µs p50 and 27 µs p90 in the aligned bracket (offset uncertainty ±4.73 µs); B = 1 was about 1.4/3.0 µs,
below its ±4.71 µs uncertainty.

JACCL head input per rank rose from 259 kB (63/54 µs) to 1.034 MB (103/85 µs), entering its striped range (then from
512 KiB). The isolated 1/4 MiB gathers took 104/301 µs (10/14 GB/s); 40/80 KiB `TpAllSum` took 173/187 µs. Large
transfers benefit from bandwidth, but these measured rates give no evidence of a sustained TB5 bandwidth limit in steady
decode. Serving's prefill and scheduling overhead is measured separately in [ops.md](ops.md#decode-timeline).

### Decode variants tested and not adopted

Paired runs on 2026-12-04/05 used the same code prompts, resident weights and two links. `A/B/A′` is the baseline,
variant and baseline repeat, with no other performance change in an arm. See [ops.md](ops.md#decode-timeline)
for the serving changes. None of these variants is enabled.

- **Row-wise batched logprobs** (one f32 reduction and gather over the rows, rather than per-row reductions):
  the four-row serving trace's median pick build fell from 6.5 to 5.3 µs and final submit from 289 to 259 µs
  on rank 0. Four-row consecutive decode spacing was 23.44 → 23.52 ms and full-length serving aggregate was
  100.83 → 100.52 tok/s (baseline repeat 99.96); no throughput gain resolved. The decode-only probe does not
  evaluate served logprobs, so its wall-time movement here is a control, not a speedup.
- **Submit every eighth batched layer instead of every layer:** within one steady B = 4 graph-build/submit
  window rank 0 posted 132 command buffers, down from 165. Untraced B = 4 wall p50 was 23.71/24.03/23.45 ms
  `A/B/A′`; full-length B = 4 serving aggregate was 100.6/95.9/100.0 tok/s. The traced B arm was faster than the
  initial traced A (23.37 vs 24.00 ms), but not clearly faster than the untraced A repeat. The arm also had a
  slowdown at B = 1, whose code path did not change, so the untraced regression cannot be assigned to fewer
  submits. No consistent improvement.
- **Short-prefill threshold:** the earlier 384-route attempt differed on the 159-row oMLX fixture because
  native blocks and the segmented tensor-unit kernel sum in a different order. On 2026-12-06, layer 0's MoE
  partial differed in 1 of 1,628,160 bytes (rel L2 3.4e-6), its stage in 1 of 6,512,640 (5.2e-6);
  layer 20 differed in 1 byte (1.7e-6) and 2 bytes (9.8e-7). The 32-row threshold is now adopted.

Short-prompt prefills are a larger opportunity than these in-step changes: using the 80 alternating JACCL sums
as boundaries for 18 post-warmup prefills of up to 170 tokens, rank 0's median half-layer intervals totaled
about 40 ms for attention-side work, 185 ms for FFN-side work and 14 ms in JACCL calls. The intervals include
host scheduling and GPU work, not kernel timestamps, and each total is an independent median. Packing several
independent prefills to reuse weights is a candidate; it requires separate cache histories and exactness tests.
Layer-sliced prefill or publishing ready picks earlier could improve token latency without cutting prefill work.

## Verify blocks to 32 rows

A verify block (`Model::trunk`) takes up to 32 rows (`dspark::verify::MAX_ROWS`, the projections' `MAX_TILE_ROWS`).
A served cycle alone verifies at most 6 rows, a batched DSpark cycle up to 32 rows per block (docs/dspark.md section
12), and batched decode takes at most 8 sequences; every call of up to 8 rows (16 for the MoE) gives the same bits as
before, though the MoE from 3 rows and the head from 8 run other kernels. Wider calls are split, or switch kernel, by
row count only (no knob), the same on both ranks:

| piece | up to | above it | exactness |
|---|---|---|---|
| wide tiles (pair, wo_a), `each_row` | 8 rows per call | balanced chunks of 4–8 rows, concatenated | bit-equal: a row's bits are its own call's |
| wq_b + RoPE, wo_b (with tiles) | 16 rows: tile chunks | from 17 rows: MLX `quantized_matmul`, wq_b then `leo_rope_rows` | bit-equal within each band; rounding only across 16 / 17 |
| MoE (`mma`) | 2 rows: `_mma` tiles (only probes and tests call them there) | from `GROUPED_ROWS_TILES` = 3: expert-grouped MoE (`moe_grouped`) | bitwise the tiles on any block of ≤ 16 rows holding the row |
| MoE (no `mma`) | 2 rows: rows kernels | from `GROUPED_ROWS_ROWS` = 3: expert-grouped MoE, shared expert on the rows arithmetic (`MoePath::GroupedRows`) | bitwise the rows kernels per row |
| MoE shared expert (`mma`) | 16 rows: one threadgroup column | more columns of ≤ 16 rows in the same dispatch | bit-equal |
| head (`v41_bf16_head_fp32_output`) | 7 rows | from 8 rows `leo_head_rows`, calls of ≤ 24 rows (one weight pass up to 24) | bit-equal (each row's bits are the census kernel's one-row bits, whatever NQ) |
| TpAllSum (`Tp::sum_partial`) | 32 messages per dispatch (`TPC_MAX_MSGS`) | consecutive dispatches of ≤ 32 (never in a block: at most 32 rows) | exact (elementwise sum) |

So rows 0..s of a block of R rows are bit-equal to a block of s rows when both are below 17 rows or both are from 17
(`dspark::verify::tests::wide_blocks_keep_the_prefix_bits`: head input, logits, taps and every cache slot after the
rollback, on the three attention modes, greedy and sampled tile rows). Across the 17-row band they agree to rounding:
per layer on the same input rel L2 ≤ 3.6e-3 (h) and ≤ 7.5e-5 (pre) on the random reduced model, 2026-12-05.

The table is a single stream's block. A ragged verify of two or more streams runs the four projections, Engram's, the index
queries, the MoE's shared expert and the head of 9 to 32 rows on the tensor unit instead ("Dense projections on the tensor unit"
and "The head on the tensor unit" below), and as in the table on a machine or a checkpoint that does not qualify for it.

### Dense projections on the tensor unit (`kernels/leo/native_proj/`)

A ragged verify of two or more streams with 9 to 32 rows runs `wq_a` + `wkv`, `wq_b` + RoPE, `wo_a` + act_quant and `wo_b`
as one product dispatch each (`crates/leo-model/src/kernels/dspark_verify/native.rs`). The tensor unit (`matmul2d` of Metal
Performance Primitives) reads the checkpoint's MXFP8 weights and MXFP8 activations straight from memory: no decode
into registers, no row chunks and no joins.

| | `wq_a` + `wkv` | `wq_b` + RoPE | `wo_a` + act_quant | `wo_b` |
|---|---|---|---|---|
| kernel | `leo_native_sums` | `leo_native_wqb_rope` | `leo_native_woa` | `leo_native_sums` |
| matrix on one of two ranks | 1,792 × 5,120 | 16,384 × 1,280 | 4 × (1,024 × 4,096) | 5,120 × 4,096 |
| tile: rows × outputs × K per step | 16 × 32 × 64 | 32 × 32 × 32 | 16 × 32 × 32 | 32 × 32 × 32 |
| parts of K = SIMD groups per threadgroup | 8 | 4 | 4 | 4 |
| threadgroups for N rows | 56 × ⌈N / 16⌉ | 512 | 128 × ⌈N / 16⌉ | 160 |
| activations written by | `leo_native_mix` | `leo_native_mid` | `leo_native_merge` | `leo_native_woa` |

- **Operands.** E4M3 codes with one e8m0 scale byte per 32 values, always 32 rows; rows from N on are code 0 at scale byte
  127. The kernel before each product writes them: the end of the attention mix (`leo_native_mix`), `attn_mid` (`leo_native_mid`),
  the P·V merge (`leo_native_merge`), and `wo_a` for `wo_b`. The first three are `leo_verify_mix_final_parts`,
  `v41_decode_attn_mid_b` and `v41_decode_o_merge_bq` with another store. A layer has seven dispatches of these kernels.
- **The store** of those three finds the scale again from the quantised values. A group whose largest value act_quant rounds down to
  224 at its scale s then gets s / 2 and doubled codes: the same values, but other bytes than act_quant's own scale would give,
  and the bytes that are tested. The sign of a zero is kept, and the call's last row also writes the padding.
- **`leo_native_pack`** gives the same bytes from act_quant's fp32 rows, in a dispatch of its own. It serves the MoE's shared
  expert (below), `wo_a` in calls with a stream that still fills its window, whose attention runs token by token, and two
  probe settings that keep the bq attention kernels: a verify with them pinned, and a plain step on the tensor unit
  (`probe batch-ops --decode plain --kernels native`). For the tests it is the reference.
- **N is read at run time:** one pipeline and one tile set per operator for the whole band; the shared expert has two.
- **Sums.** Safe math, no relaxed precision. Each part starts at +0 and adds its steps by rising column in fp32; after one
  barrier the parts are added in fp32 from +0, part 0 first.
- **Roundings** are those of the wide tiles: every sum to bf16; `wq_b` then rotates the last `rope_dim` outputs of each head
  in adjacent pairs in fp32 and rounds to bf16 again; `wo_a` quantises 32 outputs per SIMD group.
- **Non-finite values.** A group with a NaN or an infinity, before or after act_quant, gets scale byte 255, which makes
  every output of that row NaN. The largest finite bf16 values are such a case: act_quant rounds them up to 2^128.

**Engram's `wkv`** (`native/engram.rs`; layers 1 and 14) takes the same path in the same calls, behind the same start-up
check: 15,360 × 6,144 on one of two ranks, one `leo_native_sums` on `wo_b`'s tile, 480 threadgroups for any N. Its operand
comes from `leo_native_engram_rows`, which takes the decoded bf16 rows and writes the pack's bytes of their act_quant. The
table's own codes would not do: act_quant's floor rounds some of them to zero. Two dispatches replace the 6 to 12 of
`each_row`'s chunks and their joins. The value rows are replicated, so their outputs are the same bytes on every rank.

One Mac, 2026-12-24, synthetic weights read from memory, GPU time of one call with its operand: 133 to 134 µs for any N,
against 196 / 227 / 289 / 381 / 427 / 565 µs for `each_row` at 9 / 12 / 16 / 21 / 24 / 32 rows. Tiles of 16 rows would take 128
up to 16 rows but 193 above.

In place (2026-12-24, two Macs, TP, no power limit, eight different real texts of 16,384 tokens; the cycle of "Measured in
place" below; 64 paired reps in two launches, the four projections on the tensor unit in both arms). ms saved per cycle, the
smaller of the two ranks' savings, ±0.05 (the spread of identical arms):

| rows | 9 | 12 | 16 | 21 | 24 | 32 | 7 streams × 3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| saved | 0.12 | 0.15 | 0.29 | 0.50 | 0.57 | 0.87 | 0.55 |

Which kernel ran is known from the first launch's trace, where the new one runs in its own arm only; the second launch has no
trace, and there only the outputs at 24 and 32 rows, which differ between the arms, show it. The seven-stream saving was
measured while MLX still ended such calls' buffers between the shared and the routed `up` (docs/design.md section 6).

Against fp64 sums (1,447 distinct real rows of each layer, both ranks' real matrices) the unrounded sums are slightly
less accurate than `each_row`'s: their RMS error is 1.171 times as large (limit 1.2 over both layers and ranks), 4.4e-10
against 3.8e-10 of the outputs' L2 norm. Layer 14 on rank 0 alone is at 1.207, the other three at 1.121 to 1.180. The
mean error is 0.02 % of the RMS error, 1.97 standard errors from zero (limit 2.81). The two kernels' unrounded sums
differ in 61 % of the outputs, the stored bf16 values in 8 of 100,000. These rarely reach a verify's outputs: in five of
the seven cells above they were byte-equal on both paths, although 7 to 28 of Engram's stored values per layer differ on
those rows. Equal outputs therefore do not show which kernel ran; `native_products_take_the_projections_calls`
counts the calls instead.

Paired NLL (2026-12-24, two Macs, the texts, method and limit of "Paired NLL" below; the batched rows of a build with this
kernel minus those of the same commit without it): +0.0010 nats per token at 9–16 rows (1,645 tokens, 95 % −0.0001 to
+0.0021) and +0.0009 at 17–32 (1,525 tokens, −0.0002 to +0.0019). Both bands pass ±0.005; the means lean slightly to the
worse side. Not counted: 1,039 tokens in calls of 9–16 rows of the 3-row run, +0.0024 (−0.0002 to +0.0049). A trace of each
build shows the operand's kernel twice per batched verify with it and never without. The ranks were bit-equal, and the
log-probabilities of each text alone were byte-equal between the builds.

**The index queries** (`native/query.rs`; `indexer.wq_b` of the eight index-source layers, 4,096 × 1,280, whole on every rank) take
the same path in the same calls, behind the same start-up check: one `leo_native_sums` on `wq_b`'s tile, 128 threadgroups for any
N, instead of the 2 to 4 chunks of `each_row` with their act_quant and joins. The operand is the one `leo_native_mid` writes for the
attention's `wq_b`: both project the same act-quantised rows, so there is no other dispatch. All rows of the call are projected and
the streams that select on their block take theirs; a call without such a stream (contexts under 1,023 tokens) does not run it.

In place (2026-12-25, two Macs, TP, no power limit, resident 1214, different real texts of 16,384 tokens; the cycle of "Measured in
place" below; both paths alternating in one process, 96 reps in two launches of opposite order). ms saved per cycle, the smaller of
the two ranks' savings, ±0.06 (the spread of identical arms):

| rows | 9 | 12 | 16 | 24 | 32 | 7 streams × 3 |
|---|---:|---:|---:|---:|---:|---:|
| saved | 0.15 | 0.18 | 0.16 | 0.26 | 0.36 | 0.25 |

At 24 rows this is more than one Mac's times of the calls alone suggested (0.18 ms per verify with a packing dispatch, 2026-12-24).
The difference is unexplained. A verify has 40 dispatches fewer at 16 rows, 64 at 24 and 88 at 32 (eight streams), so command
buffers end elsewhere in the index-source layers: in 28, 32 and 36, at 24 rows, no longer between `wq_b` and the attention's scores
but behind the FFN mix. What that changes was not measured apart. The ordinary layers keep their ends at eight streams, and none
falls between the shared and the routed `up`. A trace of every arm in both launches shows the new kernel eight times per verify in
its own arm only; the outputs were byte-equal in all six cells. Served speed was not measured.

How little differs (2026-12-25, both kernels on the same input in 125 batched verifies of 24 texts of 4,171 to 4,605 tokens, 9 to 24
rows): 1,380 of 73.0 million stored bf16 values, 9 values after RoPE and the fp4 act-quant, and 4 of 17,816 selections of 512 keys
out of 2,086 to 4,781.

Against fp64 sums (the 2,227 real rows per layer of those verifies, all distinct, and the real matrices of all eight layers) the
unrounded sums are slightly less accurate than `each_row`'s: their RMS error is 1.047 times as large (limit 1.2 over all layers),
1.041 to 1.053 by layer, 5.6e-10 against 5.3e-10 of the outputs' L2 norm. The mean error is 0.01 % of the RMS error, 0.7 standard
errors from zero (limit 2.81). 19 % of the unrounded sums differ between the two kernels.

Paired NLL (2026-12-25, two Macs, method and limit of "Paired NLL" below, but each of its 24 texts with 4,096 tokens of real text
before the question, because the texts alone are too short to select on their block): −0.0002 nats per token at 9–16 rows (1,719
tokens in 115 calls, 95 % −0.0005 to 0.0000) and −0.0002 at 17–32 (1,648 tokens in 72 calls, −0.0004 to 0.0000). About 5 % of these
tokens' log-probabilities differ at all. The ranks were bit-equal, and the texts alone byte-equal between the builds; at 2 rows per
text the base run again gave its bytes. Not counted: calls of up to 8 rows, which do not run the new kernel but differ too, +0.0013
(745 tokens, 0.0000 to +0.0031) in the 2-row run and −0.0007 (237 tokens, −0.0017 to +0.0005) in the 3-row run. We assume that comes
from the caches, which these texts' earlier, wider calls had written. In the 3-row run's calls of 9–16 rows: −0.0004 (579 tokens,
−0.0015 to +0.0003).

**The MoE's shared expert** (`native/shared.rs`, every layer) takes the same path in the same calls, behind the same start-up
check. On the SIMD units its matrices are read once per 16 rows, here once for all rows of the call:

| | `w1`, `w3` + SwiGLU + act_quant | `w2` |
|---|---|---|
| kernel | `leo_native_shared_up` | `leo_native_shared_down` |
| matrices on one of two ranks | 2 × (1,152 × 5,120) | 5,120 × 1,152 |
| tile up to 16 rows: rows × outputs × K per step | 16 × 32 × 32 | 16 × 32 × 32 |
| tile above | 32 × 32 × 32 | 32 × 32 × 32 |
| parts of K | 4, `w1` and `w3` on 4 SIMD groups each, side by side | 4 |
| threadgroups for any N | 36 | 160 |

- **The operand** of `w1` and `w3` is a `leo_native_pack` of the MoE gate's act-quantized rows; `leo_native_shared_up` writes that
  of `w2`. Clamps, SwiGLU, roundings and act_quant are the tiles' (`shared_up_chunk`), with the same `precise::exp`. The sums
  of `w2` stay in fp32: `combine` rounds and adds them as it does the tiles'.
- **One dispatch more per layer,** the pack: plan, pack, then shared `up` beside the routed `up`, then shared `down` beside the
  routed `down`, then `combine`. Shared `up` binds `plan`'s `counts` and never reads them, for the reason in "Dispatch order"
  below: behind `plan`'s barrier the two `up` run side by side.
- **Two tile sets.** A row has the same bits on both. That too is a tested property: `both_tile_sets_give_the_same_bits` runs both
  on the same rows, and the fixture of the start-up check compares calls of 9, 12 and 16 rows with calls of 17 to 32.
- **Non-finite rows.** Only rows with an infinity, or whose sums pass the fp32 range, may differ from the tiles' beyond rounding,
  because the outcome then depends on the order of the sums; a row with a NaN gives their values, and no row changes another.

In place (2026-12-25, two Macs, TP, no power limit, 16,384 tokens of context, sampled head, both paths alternating in one
process, two launches), before the index queries moved to the tensor unit: both paths ran `indexer.wq_b` on `each_row`. What the
two changes save together was not measured. ms saved per cycle, the smaller of the two ranks' savings, ±0.058:

| rows | 9 | 12 | 16 | 21 (seven streams) | 24 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| saved | 0.51 | 0.58 | 0.38 | 0.64 | 0.65 | 0.70 |

At 24 rows a cycle had 1,516 dispatches instead of 1,476 in those launches, and 100 command buffers on both paths; the index
queries have since taken 64 dispatches from both. A trace of two streams (2026-12-25,
both ranks, calls of 24 and of 16 rows) shows no buffer end between the shared and the routed `up` in any layer; for more streams
see docs/design.md section 6, "Batched verify: where command buffers end".

Against fp64 sums (2026-12-25, the MoE inputs of a two-Mac run: 24 real texts of 4,171 to 4,605 prompt tokens; 480 distinct
rows in each of the 40 layers, both ranks' real matrices) the unrounded sums are more accurate than the tiles': pooled over the
three matrices their RMS error is 0.881 times as large (limit 1.2), 9.9e-10 against 1.12e-9 of the outputs' L2 norm.

| matrix | RMS error, tiles | tensor unit | ratio | ratio by layer |
|---|---:|---:|---:|---|
| `w1` | 1.65e-9 | 1.41e-9 | 0.854 | 0.820 to 0.877 |
| `w3` | 1.74e-9 | 1.48e-9 | 0.853 | 0.812 to 0.877 |
| `w2` | 7.27e-10 | 6.87e-10 | 0.945 | 0.895 to 0.977 |

The mean error is 0.024 % of the tiles' RMS error, 2.57 standard errors from zero (limit 2.81; the tiles' 0.010 %, 0.90). Calls
of 16 and of 24 rows gave the same sums. On these rows 153 of 44 million values of `up` differ from the tiles', and 3.5 of
100,000 sums of `w2` once rounded to bf16.

Paired NLL (2026-12-25, two Macs, the index queries' texts and method): +0.0004 nats per token at 9–16 rows (1,719 tokens in 115
calls, 95 % −0.0008 to +0.0017) and +0.0004 at 17–32 (1,648 tokens in 72 calls, −0.0009 to +0.0017); the limit is 0.005. About
54 % of these tokens' log-probabilities differ. The ranks were bit-equal, and the texts alone byte-equal between the builds; at
2 rows per text the base run again gave its bytes. Not counted: calls of up to 8 rows, which do not run the new kernels but
differ too, −0.0029 (745 tokens, −0.0059 to −0.0001) in the 2-row run and −0.0005 (237 tokens, −0.0050 to +0.0053) in the 3-row
run. We assume that comes from the caches, which these texts' earlier, wider calls had written. In the 3-row run's calls of 9–16
rows: −0.0002 (579 tokens, −0.0021 to +0.0016).

**Exactness.** Only the order of the fp32 sums differs from the tiles and from `quantized_matmul`; formula, precision and
roundings are the same (docs/design.md section 5 allows this between row-count bands of batched calls). The kernels let no
value cross rows outside `matmul2d`. Inside it Apple documents neither the order of a step's sums nor that all places in
a tile are equal. That a row's bits depend on neither its place, its neighbours nor N is therefore a **tested property of
one implementation**: the GPU, the macOS build with its runtime Metal compiler, and the kernel sources. Leo pins it and
falls back to the tiles anywhere else.

**The start-up check** (`Model::qualify_tensor_unit`, in `Rank::open`) covers the four projections, Engram's, the index
queries, the shared expert and the head, whose own part is in its section below. A rank passes when

1. its GPU and macOS build are in the table `QUALIFIED` of `native/qualify.rs`;
2. a fixed synthetic fixture passes: all four operators, Engram, the index queries and the shared expert on their real shapes,
   a random and a cancelling row (2^16, 2^-18, -2^16 inside a step, across steps and across parts, where the order decides what
   is left) at every place in the tile, beside reversed, zero, large and non-finite rows, in eight calls at seven values of N,
   compared by bytes;
3. the weights of the projections, of Engram, of `indexer.wq_b` and of the shared expert keep the limits in every layer: no E4M3
   NaN code, scale bytes 41 to 246 (0 for a group of zeros, as `load::woa_mxfp8` writes it). In the 1214 weights the index
   queries' are 114 to 120, the shared expert's 114 to 121. While an activation's and a weight's scale byte sum to 146 ..= 351
   (an activation's is at least 105), every nonzero product is a normal fp32 value and no sum overflows. One GPU pass over the
   resident weights.

The ranks then exchange the results with one digest of all fixtures, the head's included. All must pass with the same digest,
else every rank keeps the tiles, `each_row` for Engram and the index queries, the grouped MoE's own shared expert and
`leo_head_rows`; one log line says which kernels run and why. Nothing of it runs in a served call.

**Requalifying** (another macOS build or GPU, or a change to the kernels or tiles). Until it is done, a changed machine runs
the tiles, and changed sources fail the unit test `sources_are_qualified`. On every host that is to run them:

1. pass all tests of `kernels::dspark_verify::native`, also the ignored ones (`every_part_is_independent`: the unrounded
   sum of every part, every product and every N; `both_tile_sets_give_the_same_bits_at_every_n`; `fixture_repeats_under_load`:
   200 repeats beside other GPU work). They run on an unqualified machine too. With `--nocapture` they print digests, which
   must be equal on all hosts;
2. pass `native_*` in `dspark::verify::batch::tests` and `dspark::tests`, and `sampled_distribution_batched_native_{16,24}`. The
   sampled tests' contexts are too short to run the index queries' product; `native_verify_batch_matches_each_stream`, the
   two `native_layers_match_the_packs*` and, on two ranks, `two_rank_step_batch_full_windows` (long) run it;
3. add the (GPU, macOS build) pair to `QUALIFIED`, or set the new hash in `sources_are_qualified`. It leaves out the kernels that
   write the operands: they run nothing on the tensor unit, and tests hold them to the pack's bytes;
4. when the outputs changed, compare the unrounded sums with fp64 ("Accuracy" below) and run the paired NLL of the build with
   the change against the one without it: `bench --reps 0 --nll-jsonl <data>/workloads/batch-nll.jsonl --nll-batch 8
   --nll-tokens 256` with `--nll-verify-rows 2` for 9–16 rows and `3` for 17–32. `bench` reports batched against alone, so
   pair the two runs' `nll.jsonl` token by token, and count only tokens whose call had that many rows: every stream gives 2
   (or 3) rows until its text ends. The mean and its whole 95 % interval over the texts must lie within ±0.005 nats per token.
   These texts are too short to run the index queries' product: for that, put some 4,000 tokens of real text before each question.

| test | what it compares |
|---|---|
| `{wq_a_and_wkv,wq_b,wo_a,wo_b}_rows_are_independent` | the stored outputs of two rows at every place and every N of 9 ..= 32 |
| `{wq_a,wq_b,wo_a,wo_b}_parts_are_independent`, `every_part_is_independent` | the same on every part's unrounded sum |
| `every_code_pair_is_exact` | each product of two E4M3 codes at both ends of the scale range |
| `sums_and_roundings` | the parts against f64 sums; the stores against the parts, rounded as the tiles round |
| `matches_the_tiles` | the outputs against the tiles and `quantized_matmul`, to rounding, on weights without a repeated row |
| `pack_keeps_every_value`, `wo_a_pads_its_operand`, `non_finite_rows` | operands and edge values; non-finite wherever the tiles are, in that row only |
| `{mix,mid,merge}_writes_the_packs_codes`, `{mix,mid,merge}_keeps_edge_values` | the operands of the kernels that write them, padding included, against the kernels they stand for and a pack, by bytes; also zeros of both signs, values at the roundings and non-finite groups |
| `producers_have_one_pipeline_each` | N is no template value of those kernels |
| `native_layers_match_the_packs`, `native_layers_match_the_packs_as_a_window_fills`, `native_merge_equals_the_bq_pin` | whole blocks against the path with a pack before each product: every operand, output, stash and cache |
| `native_takes_only_its_calls`, `native_needs_every_rank` | solo calls, calls of one stream and calls up to 8 rows keep their bytes; the fallback |
| `native::engram::tests` | the same for Engram, its operand against act_quant and the pack on every bf16 bit pattern, and its value rows between the ranks |
| `native::query::tests` | the same for the index queries; their parts against f64 sums are `wq_b`'s, with the same K, tile and product loop |
| `native::shared::tests` | the same for the shared expert, its two tile sets against each other, and `up`'s epilogue on chosen sums against one computed on the CPU |
| `native_shared_expert_changes_only_its_half` | the grouped MoE with it: every routed output keeps its bytes, and `combine` adds the unrounded sums |

`probe verify-batch --ragged-proj rule,tiles` times both paths paired in one launch, `rule,engram-rows` Engram's alone and
`rule,query-rows` the index queries alone. In `probe batch-ceilings` the operators `wq_a+wkv`, `wq_b` and `wo_a` no longer
contain a pack, so their numbers do not compare with those from before the producers wrote the operands (docs/ops.md). Its
`shared-up` and `shared-down` run these kernels from 9 to 32 rows since 2026-12-25, each with a pack; the verify has none
before shared `down`.

The measurements below are from before that too: each of the three products then had a pack in front of it. What the change
saves is in docs/design.md section 6, "Batched verify: packed operands and one window kernel".

**Accuracy** (2026-12-24, one rank's half of the 1214 weights). The unrounded fp32 sums of both paths were compared with fp64
sums, on the activations of a two-Mac run: eight different real texts at 16,384 tokens of context, nine layers (every layer
type), 16 and 24 rows, 1,137 to 1,728 distinct rows per matrix and row count. The tensor unit's RMS error is 1 to 3 % lower than the
tiles' and, at 24 rows, 25 % (`wq_b`) and 15 % (`wo_b`) lower than `quantized_matmul`'s. No mean error is distinguishable
from zero on either path. The largest single errors go either way.

**Paired NLL** (2026-12-24, two Macs, eight streams of 2 and of 3 rows; the batched rows of this path minus those of the same
commit without it; `<data>/workloads/batch-nll.jsonl`). Fixed before the run: the mean and its whole interval within ±0.005
nats per token. Both bands pass, 17–32 rows narrowly:

| texts | rows of the call | tokens | ΔNLL | 95 % over the texts |
|---|---:|---:|---:|---|
| 12 code, 12 GSM8K | 9–16 | 1,645 | −0.0022 | −0.0037 to −0.0006 |
| the same | 17–32 | 1,525 | −0.0023 | −0.0048 to +0.0002 |

- An earlier test on 16 forced long documents missed ±0.005 at 24 rows (−0.0080, −0.0209 to +0.0009), but cannot resolve it:
  the order of the sums alone moves their tokens by 0.42 nats (standard deviation), and the batched tiles miss it too, at 16.
- Only tokens whose call had that many rows count. Not counted: 1,039 tokens in calls of 9–16 rows of the 3-row run (−0.0050,
  −0.0150 to +0.0018), too wide an interval to decide anything.
- The ranks were bit-equal, and the log-probabilities of each text alone were byte-equal between the two builds.

**Measured in place** (2026-12-23, two Macs, TP, untraced, no power limit; `probe verify-batch --ragged-proj`, sampled
head). Eight streams at 16,384 tokens of context (one word repeated), all on copies of one prefilled cache, with fixed
drafts. Each number is one cycle without the draft: the batched verify, the host read and the rollbacks. In every rep
the paths ran in turn on the same caches; 84 paired reps per N, 42 in each of two launches. Wall ms on rank 0, medians
averaged over the two launches:

| N | wide tiles | tensor unit | saved, mean | without native `wq_b` |
|---:|---:|---:|---:|---:|
| 9 | 30.1 | 28.3 | 1.78 ± 0.05 | 0.41 ± 0.05 slower |
| 12 | 32.7 | 30.8 | 1.89 ± 0.06 | 0.46 ± 0.04 slower |
| 16 | 37.1 | 35.7 | 1.35 ± 0.05 | 0.34 ± 0.06 slower |
| 17 | 42.3 | 39.7 | 2.55 ± 0.05 | 0.20 ± 0.05 slower |
| 20 | 44.9 | 42.2 | 2.66 ± 0.06 | 0.24 ± 0.06 slower |
| 24 | 49.5 | 47.2 | 2.30 ± 0.05 | 0.23 ± 0.05 slower |

- "Wide tiles" includes `quantized_matmul` for `wq_b` and `wo_b` from 17 rows. The last column compares the tensor unit's path
  with the same path but `wq_b` left as before, in a probe build only.
- The ranges are 95 % intervals over the reps; they do not cover another day, context or other streams. Rank 1 saves the same
  within 0.05 ms. The outputs of each path had the same digest on both ranks and in both launches.
- At 16 rows part of the saving is not the projections' own time: on the tiles a command buffer ends between the two halves of
  `wo_a` (32 dispatches, below), which should run side by side. At a limit of 64 the tiles are 0.45 [−0.15, 1.06] / 0.25
  [0.13, 0.37] ms faster (rank 0 / 1, on the real texts below). This path has no such split there.

**Served** (2026-12-24, two Macs, untraced, no power limit; eight requests, thinking on, T 1.0, `top_p` 0.95, a set of short and
a set of 16K prompts; cycles in which all eight streams decode). Saved per cycle against the same main commit, by regression at
equal N, set and draft rows, with 95 % block-bootstrap intervals; three launches with this path, two without:

| rows of the verify | rank 0, ms | rank 1, ms | cycles with, without |
|---:|---:|---:|---:|
| 16 | 1.10 [0.74, 1.45] | 1.08 [0.73, 1.46] | 417, 208 |
| 17–20 | 1.72 [1.27, 2.17] | 1.62 [1.25, 1.94] | 461, 356 |
| 21–32 | 2.29 [1.03, 3.97] | 2.04 [0.62, 3.96] | 207, 156 |

- **Cycles are reliably shorter by about 1 to 2 ms; the exact size at 17–20 rows is known to about ±0.5 ms.** Two launches with
  this path are about that far apart, which the intervals do not cover.
- Left out: cycles above 1.5 times what their N lets expect, 32 of 1,117 with this path and 31 of 751 without. With them the
  intervals reach from a gain of 9 ms to a loss of 4 at 16–20 rows and decide nothing.
- Not counted: a third launch without this path, at 3.45 cores of foreign CPU load against a limit of 3. With it the savings
  read larger, 1.49 and 2.10 ms on rank 0.

**On real texts, and with seven streams** (2026-12-24, two Macs, TP, untraced, no power limit; a measurement build of
`probe verify-batch`). Every stream has another real text of 16,384 tokens and verifies its true next tokens; the cycle is
that of "Measured in place". Two launches of 40 reps, each rep on both paths and at two limits of MLX's dispatches per command
buffer, in balanced order on the same caches. Saved by the tensor unit, rank 0 / rank 1:

| rows of the streams | N | limit 32, ms | the two launches, rank 0 | limit 64, ms |
|---|---:|---:|---:|---:|
| 2 × 8 | 16 | 1.42 / 1.26 | 1.55, 1.29 | 1.27 / 1.05 |
| 5, 2 × 6 | 17 | 1.77 / 1.81 | 1.99, 1.54 | 2.76 / 2.73 |
| 6, 2 × 6 | 18 | 1.47 / 1.52 | 1.52, 1.41 | 2.92 / 2.89 |
| 4, 4, 3, 3, 2, 2, 2 | 20 | 1.72 / 1.76 | 2.29, 1.14 | 2.58 / 2.60 |
| 3 × 7 | 21 | 1.10 / 1.06 | 1.06, 1.13 | 2.66 / 2.69 |

- **Eight streams at 16 rows** save what they saved on the repeated word (1.35 above); the interval is [0.72, 2.12] on rank 0
  and [0.94, 1.58] on rank 1. The cycle takes 47 ms instead of 36.
- **Seven streams lost part of the saving** in this build. MLX ends a command buffer after more than 32 dispatches. In the 30
  ordinary layers (39 dispatches on this path then) that was after the MoE's shared `up`, so the routed `up`, which should run
  beside it, waited. The tiles' buffer ended between two parts of `wo_a`, which costs less. At a limit of 64 both ends disappear.
  Since the producers write the operands and one kernel builds the windows, such a layer has 24 dispatches and the limit no longer
  falls there (docs/design.md §6, "Batched verify: where command buffers end").
- **One dispatch moves that end.** MLX copies a TP sum's input when its buffer is more than 16 KiB too large; the end then comes
  before both `up`, where it does no harm. In the first launch that spared 22 of the 30 layers at 20 rows and 12–14 at 17, the
  two cells whose first launch saved more.
- **The limit stays at 32** (`MLX_MAX_OPS_PER_BUFFER`, set by `leoctl`): at 64 other calls get slower (the same entry).
- The outputs were equal on both ranks, at both limits and in both launches.

The start-up check of the four projections alone, without Engram's and the head's parts, took 1.3 and 1.5 s on the two ranks
at a build's first launch (1.2 and 1.5 s of it the fixture) and 0.04 to 0.05 s at the next launch, on the resident 1214
weights (the same runs). Both ranks passed with the same digest. With the head: "The head on the tensor unit" below. The whole
check with the shared expert took 0.92 and 1.14 s at a build's first launch (2026-12-25). With its pipelines built it took 71 to
76 ms on rank 0 and 74 to 76 on rank 1, against 60 to 62 and 59 to 63 in the build without the shared expert (the NLL runs'
launches).

### The head on the tensor unit (`kernels/leo/native_head/`)

The vocabulary head of a ragged verify of two or more streams with 9 to 32 rows, and of a draft pass of two or more streams
with 9 to 40, is one product dispatch (`leo_native_head`; `crates/leo-model/src/kernels/dspark_verify/native_head.rs`). The
tensor unit reads this rank's bf16 weights ([64,640, 5,120] on one of two ranks, 662 MB) where they lie in memory.
`leo_head_rows` reads them once per call of at most 24 (verify) or 20 (draft) rows and is bound by its fp32 dot products
(`kernels/leo/draft_head/PROVENANCE.md`). It still serves the other head calls from 8 rows on, the draft's from 6, the Markov
head, and all of them where the launch did not qualify.

- **Operand.** `leo_native_head_pack` copies the normed rows into whole tiles of 32 rows of bf16, zero from row N on. The
  verify's come as f32 from `leo_draft_last`, the draft's as bf16 from `head::final_norm`; both round to bf16 last, so every
  value is a bf16 value and the copy exact. Only a subnormal value given as f32 becomes zero.
- **Tile:** 32 rows × 32 outputs × 64 columns per step, four SIMD groups per threadgroup that take the steps in turns. The
  tiles of the same weight rows are neighbours, so that a draft of 33 to 40 rows, two tiles, shares its weight loads.
- **N and the number of outputs are read at run time:** one pipeline for every call, and the start-up fixture runs that
  pipeline on a small matrix.
- **Sums.** The tensor unit sums the products of one step from zero; each such sum is added to its SIMD group's in fp32 by
  rising column; the four parts are added in fp32 from +0, part 0 first. The logits are those fp32 sums. MLX's own matmul would
  round them to bf16.
- **Why a fresh sum per step.** `matmul2d` can also add its products straight onto a running sum. Each product is then
  rounded at the size of that sum, and on synthetic data the RMS error against fp64 was about twice `leo_head_rows`'. With a
  fresh sum it is 0.9 times `leo_head_rows`' on uniform random data and 0.7 times on data shaped like the head's, at the
  same speed (one Mac, 2026-12-24).

**Exactness** is that of the dense projections above: only the order of the fp32 sums differs from the other head kernels. That
a row's bits depend on neither its place, its neighbours nor N is tested, pinned and checked again at every start.

**The start-up check** is one with the projections' and Engram's: one result and one digest, all on or all off. The head's part
adds

1. a fixture on 128 synthetic outputs over the model's 5,120 columns: a random and a cancelling row at every place of two
   tiles, beside reversed, zero, large and non-finite rows, in eight calls at N = 9, 16, 24, 32, 33, 37 and 40, with bf16 and
   f32 operands in turn. It samples N; the tests below cover every N;
2. a scan of the head's weights and of both final norms' (the target's and the draft's): finite and below 2^56 in magnitude.
   A head row is r · n, with r a row over its root mean square and n the norm's weights. So Σ |r| ≤ K, and every partial sum
   stays below 2^56 · 2^56 · K < 2^125.

Its cost with the four projections and the head, on the resident 1214 weights (2026-12-24, two Macs): at a build's first
launch 0.32 s on rank 0 and 1.58 s on rank 1, 0.27 and 1.49 s of it the fixtures; at six later launches 46 to 58 ms, 22 to 33
of it the fixtures. Engram's part came in after that and is not in these times.

**Requalifying** is as for the projections, with all tests of `kernels::dspark_verify::native_head`, also the ignored one
(`fixture_repeats_under_load`: 200 repeats beside other GPU work), its own hash in `sources_are_qualified`, and
`sampled_distribution_draft_head_{16,24}` of `dspark::tests` beside the projections' sampled tests.

| test | what it compares |
|---|---|
| `rows_are_independent`, `parts_are_independent` | the logits, and every part's unrounded sum, of two rows at every place and every N of 9 ..= 40 |
| `every_significand_pair_is_exact` | each product of two bf16 significands up to the ends of the exponent range; subnormal operands count with their value, products below 2^-126 are zero |
| `sums_match_f64` | the parts against f64 sums; the logits against the parts |
| `agrees_with_head_rows` | the logits against `leo_head_rows`, on weights without a repeated row; the RMS error against f64 is at most 1.2 times its |
| `pack_keeps_every_value_and_pads`, `non_finite_rows`, `refuses_what_it_cannot_take` | the operand and edge values; non-finite wherever `leo_head_rows` is, in that row only |
| `native_takes_only_its_calls`, `native_needs_every_rank` | solo calls, calls of one stream and calls up to 8 rows keep their bytes; the fallback |
| `head_pin_compares_the_two_heads` (in `probe::verify_batch` and `probe::draft`) | nothing but the head changes, and by rounding only |

`probe verify-batch` and `probe draft` time both paths paired with `--ragged-head rule,rows` (docs/ops.md).

The measurements below are from before Engram's projection ran on the tensor unit, and from before the verify's rows came from
`leo_draft_last`: both heads then read them as bf16, `leo_head_rows` after a cast to f32.

**Measured in place** (2026-12-24, two Macs, TP, untraced, no power limit; `probe verify-batch` and `probe draft` with
`--ragged-head rule,rows`, sampled). Eight streams. In every rep both heads ran in turn on the same caches; the second of two
launches per probe had cases and paths in reverse order. A verify is one cycle without the draft, as for the projections, at
16,384 tokens of context (one word repeated), 240 reps per N; a draft is one whole pass at 512 tokens, 200 reps. Wall ms saved
per call, mean of the worse rank; in brackets the lowest and the highest end of the two ranks' 95 % intervals over the reps:

| rows | verify | draft |
|---:|---:|---:|
| 9 | 0.03 [0.00, 0.06] | 0.03 [0.02, 0.05] |
| 12 | 0.14 [0.12, 0.17] | 0.13 [0.11, 0.14] |
| 16 | 0.27 [0.25, 0.29] | 0.27 [0.25, 0.28] |
| 17 | 0.32 [0.30, 0.36] | |
| 20 | 0.46 [0.44, 0.49] | 0.45 [0.44, 0.47] |
| 24 | 0.67 [0.63, 0.70] | 0.88 [0.87, 0.90] |
| 32 | 1.12 [1.10, 1.14] | 1.15 [1.13, 1.16] |
| 40 | | 1.52 [1.50, 1.53] |

**Served** (2026-12-24, two Macs, untraced, no power limit; eight short requests, thinking on, T 1.0, `top_p` 0.95, a measurement
build that switched both heads from cycle to cycle in balanced order). Two pairs of launches with mirrored orders made the
same 890 calls with the same tokens, so every cycle is compared with itself. Saved per cycle, 95 % intervals from blocks of 8
calls:

| rows of the verify | cycle on `leo_head_rows`, ms | saved, rank 0 | saved, rank 1 | cycles |
|---:|---:|---:|---:|---:|
| 16 | 47.7 | 0.49 [0.44, 0.53] | 0.51 [0.45, 0.57] | 478 |
| 17–20 | 54.8 | 0.78 [0.70, 0.87] | 0.79 [0.70, 0.88] | 344 |
| 21–32 | 66.5 | 1.58 [1.25, 1.90] | 1.53 [1.18, 1.84] | 64 |

- Fixed before the run: at least 0.3 ms at 17–20 rows, the whole interval above zero, on both ranks. No cycle was left out as slow.
- Not measured: longer contexts and fewer than eight streams.

**Accuracy** (2026-12-24, one rank's half of the 1214 head). The fp32 logits of both kernels against fp64 sums, on the rows that went
into the two heads while eight different requests were served; 256 to 264 rows per case, all distinct:

| head | rows | RMS error, relative to `leo_head_rows`' | mean error, in standard errors |
|---|---:|---:|---:|
| verify | 16 | 0.913 | 1.36 |
| verify | 24 | 0.913 | −2.30 |
| draft | 16 | 0.904 | 0.18 |
| draft | 32 | 0.904 | 0.97 |

- Fixed before the run: at most 1.2, and within 2.50 standard errors (5 % for the four together). The mean at 24 rows, the
  closest to its limit, is 0.05 % of the RMS error of `leo_head_rows`.
- The largest single error is the higher one here in three of the four cases, by up to 30 %.
- All 1,032 rows, computed again in other calls than the served ones, had the served bits: with the same kernel a row's logits
  did not depend on the call on real weights either.

**Paired NLL** (2026-12-24, two Macs, method and texts of the projections' test above, against the same main commit). Mean
difference −2.3 · 10⁻⁹ nats per token in calls of 9–16 rows (1,645 tokens) and +1.3 · 10⁻⁹ in calls of 17–32 (1,525), both 95 %
intervals inside ±4.4 · 10⁻⁸, against a limit of ±0.005. About 5 % of the tokens differ at all, by 7.6 · 10⁻⁶ at most: the head feeds
nothing back into the caches. Tokens in calls of up to 8 rows, and the texts alone, are byte-equal.

**Sampled distributions** (2026-12-24, one Mac, the reduced model and the test draft). `sampled_distribution_draft_head_{16,24}`: eight
sampled requests per batch, 350 batches per row count, every tested draft from a batched pass with the head on the tensor unit. A bias
common to target and draft leaves the choice to eight tokens, so that drafts are accepted too. The first token after such a
draft, accepted or drawn from the residual, is compared with the target's distribution (χ², rejected below p = 0.001); seeds and
the minimum of 500 drafts of either kind were fixed before the runs:

| rows of the verify, of the draft | rejected | accepted | p at T 1, `top_p` 0.95 | p at T 0.6, `top_p` 1 |
|---:|---:|---:|---:|---:|
| 16, 24 | 2,018 | 782 | 0.82 | 0.36 |
| 24, 40 | 2,040 | 760 | 0.93 | 0.059 |

- With a wrong q reported for the drafts, on other seeds, the test rejects: p = 6 · 10⁻¹¹ for q halved, below 10⁻²⁷⁰ for the q of
  another request.
- `sampled_distribution_batched_native_{16,24}`, without the bias and on separate seeds, pass too (p 0.077 to 0.88). There 1,425
  second tokens follow a rejected draft of this head and 30 an accepted one.

### Wide projections

The census tiles (`leo_tile_pair`, `leo_tile_wqb_rope`, `leo_tile_woa`) take at most 8 rows. A wider block runs them
on balanced chunks (⌈R / 8⌉ calls, each of at least 4 rows), one weight pass per chunk. From 17 rows wq_b and wo_b run
on MLX 0.33.0's `quantized_matmul` instead: the act_quant rows cast to bf16 (exact) times the MXFP8 weights
(dequantized exactly to bf16), summed in fp32 and rounded once, so only the summation order differs from the tiles
(measured with MLX 0.32.5: wq_b + RoPE rel L2 1.3–2.8e-6, 99.998 % of outputs equal; wo_b 6.7e-7). For these
weights MLX runs a vector kernel up to 16 rows (the dispatch is the same in 0.32.5 and 0.33.0) and
its matrix kernel (the tensor units) above 16; the two sum in different orders, so the band starts at 17, where
every row's bits are independent of R (rows of M = 17..32 equal the M = 32 rows on all five weight shapes; M ≤ 16
differs in about 0.01 % of outputs). Padding 9–16 rows to 17 gave no gain once calls are chained, so 9–16 rows stay on
chunks. The pair and wo_a stay on chunks at every R: the matmul was slower for the pair (2.6–2.7 ms against 1.8–2.3)
and gained on wo_a only at 32 rows, before its act_quant step.

One Mac, 2026-12-05, real per-rank shapes, random MXFP8 weights in 12 copies cycled per layer, each call's input
depending on the previous call's output, median of 21 reps (spread ±1–2 %), ms per 40 layers:

| projection | R = 8 | 16 | 17 | 24 | 32 |
|---|---|---|---|---|---|
| wq_b + RoPE, chunks | 1.454 | 2.189 | 2.946 | 2.858 | 3.509 |
| wq_b + RoPE, matmul (used from 17) | — | — | 2.088 | 2.126 | 2.155 |
| wo_b, chunks | 1.535 | 2.341 | 3.220 | 3.079 | 3.980 |
| wo_b, matmul (used from 17) | — | — | 2.264 | 2.282 | 2.334 |
| pair, chunks (used) | 0.903 | — | 1.959 | 1.757 | 2.195 |
| all four as used | 4.912 | 7.530 | 9.04 | 8.72 | 9.97 |

Up to 8 rows the cost is unchanged (±0.3 %). On two Macs the attention-projection stage (mix, pair, attn_mid,
wq_b + RoPE, wo_a, wo_b and its sum) takes 4.77 / 8.65 / 12.32 / 14.24 ms at 8 / 16 / 24 / 32 rows: about 200 GB/s at
32 rows, three times its 8-row time (docs/ops.md, "Verify blocks to 32 rows").

**Measured, not adopted (2026-12-12, one Mac, real per-rank shapes, random MXFP8 weights in 12 copies cycled per
layer, each layer's input depending on the previous layer's output, the 40 layers' chain net of its links, median of
15 reps; scratch variants, not in the tree).** The four projections on tile chunks of at most 8 rows took 4.3 / 7.5 /
7.8 / 10.3 / 10.0 / 12.1 ms at 8 / 9 / 16 / 18 / 24 / 32 rows: the chunks are not bound by the weight stream but by
the tiles' fp32 simdgroup MMAs (a second chunk costs about what the first does).

- **16-vector tiles** (`wide_mma` with each decoded weight fragment multiplied into two 8-vector column tiles, the
  same K split, so bitwise the 8-row chunks; checked on all five outputs at 9-32 rows): no faster. The pair gained
  0-0.2 ms at 9-12 rows, wq_b + RoPE, wo_a and wo_b lost 0.1-0.6 ms each; at 18-24 rows (two 16-vector calls against
  three 8-row chunks) all four were slower (11.8-13.6 against 10.0-10.3 ms in all): the decode the second tile saves
  is small against the MMAs it adds, and the second tile's registers cost occupancy.
- **The four projections on the tensor units** (Leo's own kernel on MLX's NAX `matmul2d` 16 x 32 x 16 fragments,
  bf16 operands into fp32: rounding-only against the tiles, rel L2 below 1e-6 and 99.995 % of outputs equal at 32
  rows; weights dequantized into registers per 64-deep K step, K split over the simdgroups of a threadgroup): 14-15 ms
  for all four at 4-16 rows and 25 ms from 17 (about 200 GB/s), 11.6 / 16.5 ms with the loops unrolled: slower than
  the tiles at every row count. MLX's own NAX `quantized_matmul` (wq_b and wo_b from 17 rows, about 400 GB/s) is
  the faster tensor-unit path; a projection kernel near the weight stream's rate would need the weight tile staged
  through threadgroup memory with prefetch (as `moe_nax` does), not built.
- **`each_row` in one pass of up to 32 rows on the SIMD units** (2026-12-24, one Mac, synthetic weights, Engram's 15,360 x
  6,144; the same order of additions, so bitwise). The best layout decodes 4 outputs' weights once for 8 rows: 189 / 283 /
  388 µs of GPU time at 16 / 24 / 32 rows against 294 / 442 / 588 in chunks. The tensor unit takes about 134 at any of them
  (above), so batched calls run Engram there; everywhere else the calls stay at 8 rows.

### Expert-grouped MoE (`kernels/leo/moe_grouped/`)

The rows kernels and the `_mma` tiles run the routed experts per (row, slot), so an expert that several rows route to
is read once per route. The grouped MoE reads each touched expert once per work item of its routes (at most 2 routes in
`up`, 4 in `down`; below). A verify MoE on the tiles (`mma`) takes it from `GROUPED_ROWS_TILES` = 3 rows (2026-12-23),
and one without (`MoePath::GroupedRows`: the shared expert on the rows kernels' arithmetic) from `GROUPED_ROWS_ROWS` = 3
rows (2026-12-13; `MoePath::of`, "Small blocks" below); the draft takes the second form from `GROUPED_DRAFT_ROWS` = 3
rows (2026-12-24). Below its threshold a call runs the per-slot kernels. Six dispatches:

1. `plan` (one threadgroup): top-k and route weights, once per row; routes counted per expert and written in expert
   order; each expert's routes cut into work items of at most 2 routes (`up`) and 4 routes (`down`); all on the GPU
   (no host sync);
2. `shared_up`: the shared expert's up on the `_mma` helpers, 16 rows per threadgroup column (it also binds `plan`'s
   `counts`, unread, so it runs behind `plan`'s barrier beside `up` instead of holding `up` back; "Dispatch order"
   below);
3. `up`: per (work item, 32 inter rows), w1 and w3 against all of the item's routes in one weight pass;
4. `down`: per (work item, 64 dim rows), each route's bf16-rounded output;
5. `shared_down`: the shared expert's down on the `_mma` helpers, per block of ≤ 16 rows (it needs only `shared_up`'s
   output, so it does not wait for `up` or `down`);
6. `combine`: each row's slots summed in slot order, plus the shared down as `moe_down_shared_nb_mma` adds it.

In ragged verifies of two or more streams with 9 to 32 rows the shared `up` and `down` run on the tensor unit instead, behind a
seventh dispatch, a pack ("Dense projections on the tensor unit" above).

The work items spread a heavily shared expert (up to 29 of the 180 routes at 30 rows) over many threadgroups; with one
threadgroup per expert, as before, its passes ran one after another while the rest of the GPU idled.

**Exactness.** Every (row, slot) dot product keeps `fp4_rows`' arithmetic and every rounding point of the census
kernels, and the `_mma` helpers give a row the same value in any column tile and block, so the output is bitwise the
`_mma` tiles' on any block of ≤ 16 rows holding the row, with the same routed experts (`kernels::moe_grouped::tests`:
the reduced model's dims through the gate, 64 synthetic experts with all-distinct, all-shared, hot and random routes,
at 1–10, 12, 16, 17, 20, 24, 30 and 32 rows, each run twice for the same bits; 384 experts in the long check). `probe
moe` byte-compares the two on replayed routes before timing. Provenance: `kernels/leo/moe_grouped/PROVENANCE.md`.

**Gate (one Mac, 2026-12-05).** `probe moe --weights synthetic` on the 2026-12-03 route sets: real routes injected as
gate scores (the gate GEMV not timed), random MXFP4 routed and MXFP8 shared weights at the per-rank shape (384
experts, dim 5120, inter 1152, top-6) in 3 copies cycled by layer, each layer's input depending on the previous
layer's output, the paths interleaved, 20 reps, p50 ms per layer. `bR`: R independent decode streams at one step;
`vSxK`: S sequences × K adjacent rows of one verify block each (16 samples per set). The previous grouped kernel and
this one installed side by side and run previous, new, previous in one `leoctl acquire`; the two previous runs differ
by ≤ 0.8 % (p50) on every set. Rows and tiles from the new build's run (their kernels are unchanged). GB/s counts
distinct experts × 9.44 MB (routed bytes only).

| set | distinct | rows ms | tiles ms | previous grouped ms | grouped ms | change | previous GB/s | grouped GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| b10 | 39.6 | 0.601 | 0.581 | 0.578 | 0.501 | −13 % | 648 | 747 |
| v2x5 | 35.1 | 0.579 | 0.558 | 0.556 | 0.462 | −17 % | 596 | 716 |
| b12 | 41.7 | 0.699 | 0.662 | 0.655 | 0.563 | −14 % | 601 | 700 |
| v4x3 | 43.9 | 0.690 | 0.648 | 0.641 | 0.545 | −15 % | 646 | 760 |
| b16 | 51.4 | 0.905 | 0.807 | 0.783 | 0.676 | −14 % | 620 | 718 |
| v4x4 | 53.3 | 0.884 | 0.784 | 0.762 | 0.652 | −14 % | 659 | 771 |
| b17 | 47.5 | 1.052 | — | 0.842 | 0.672 | −20 % | 532 | 666 |
| b20 | 58.7 | 1.119 | — | 0.947 | 0.786 | −17 % | 585 | 705 |
| v4x5 | 59.3 | 1.100 | — | 0.912 | 0.753 | −17 % | 614 | 744 |
| b24 | 56.8 | 1.339 | — | 1.072 | 0.869 | −19 % | 500 | 616 |
| v6x4 | 67.8 | 1.320 | — | 1.042 | 0.869 | −17 % | 615 | 736 |
| b30 | 73.6 | 1.659 | — | 1.292 | 1.044 | −19 % | 537 | 665 |
| v6x5 | 78.0 | 1.645 | — | 1.274 | 1.026 | −19 % | 577 | 717 |
| b32 | 86.5 | 1.697 | — | 1.360 | 1.118 | −18 % | 601 | 730 |
| v8x4 | 82.6 | 1.661 | — | 1.339 | 1.084 | −19 % | 582 | 719 |

- From 9 to 16 rows grouped is 12–17 % faster than the tiles, and from 17 rows (where the tiles stop) 30–38 %
  faster than the rows kernels.
- On two Macs with the model's own weights (2026-12-05, `probe moe --weights model`, per rank, A/B/A): v6x5 41.2 ms
  per 40 layers (1.03 ms per layer, 715 GB/s routed) against 51.0 with the previous kernel; docs/ops.md, "Expert-grouped
  MoE work items". Every block output (`probe verify`'s `out_digest`, R = 8 to 32) is unchanged.
- Where the time goes at 30 rows (v6x5, the grouped path's prefixes): `plan` 0.010 ms, `up` with `shared_up` 0.68
  (0.72 TB/s on w1 and w3; the routed `up` alone 0.65), `down` 0.34 (0.72 TB/s on w2); `shared_down` and `combine` add
  nothing measurable. Two bounds of the same kernels (scratch variants, not in the tree, one Mac, 2026-12-05): with
  every expert's address folded onto two experts (the weights in cache, the same instructions) the routed `up` takes
  0.54 ms and `down` 0.31; with the decode and products replaced by an XOR of the loaded words (the same loads) 0.54
  and 0.29. Instruction issue and memory each account for 80–90 % of the time and overlap only in part, so removing
  either one alone saves at most a fifth; the access pattern alone reads about 0.9 TB/s.
- More routes per weight pass were slower at every row count (one instantiation per route count; the largest sets
  the registers of the whole kernel), as were 4-row `up` simdgroups with w1 and w3 in separate passes (+1 %), and
  the shared up as extra threadgroups of `up` (+0–4 %). The kernels have changed since (next paragraphs).

**Plain batched decode.** (Superseded: batched decode and a verify block now take the grouped MoE from 3
rows, "Small blocks" below; this paragraph is the 2026-12-05 state, when batched decode
(B ≤ 8) and a served cycle's own verify block kept the rows kernels and tiles.) At 9 rows (one Mac, 2026-12-05, inside `leoctl acquire`, 30 reps interleaved) grouped took 0.484 ms per layer
against the tiles' 0.551 on b9 and 0.444 against 0.528 on v3x3 (3 sequences × 3 verify rows), so `GROUPED_ROWS` is 9
(it was 10 with the previous grouped kernel, which tied the tiles at 9). At 8 rows grouped also measured faster
(0.435 against 0.460 on b8, 0.397 against 0.432 on v2x4), but 8 rows and below stay on the census kernels, unchanged
for serving.

**Decode and `up` rows per simdgroup (2026-12-05).** Two changes, neither of which changes a value:

- `fp4_decode8_grouped` (`moe_grouped.h`) builds the same fp16 bit patterns as the census `fp4_decode8`, with each
  half's magnitude and sign bits shifted straight from the packed word into place (19 integer operations per word
  instead of 23). `kernels::moe_grouped::tests::grouped_decode_matches_fp4_decode8` compares the two bit for bit on
  every 16-bit pattern in both halves of a word.
- Up to `UP_FEW_ROWS` = 16 rows, `up` runs one inter row per simdgroup (32 simdgroups, 1024 threads, on the same 32
  rows of an act_quant block); from 17 rows it keeps 2 rows per simdgroup. One row per simdgroup measured 3–7 %
  faster in `up` at 9–16 rows. In place on 2026-12-23 and 2026-12-24, it also made a verify faster at 17, 20 and 24 rows,
  but slower at 28 and 32, and a draft of 20 to 40 rows no faster; the threshold stays 16 (docs/design.md, "Grouped
  MoE: one output row per SIMD group").

One Mac, `probe moe --weights synthetic --copies 3` on the 2026-12-03 route sets (as above), the grouped path, 20
reps, the previous kernel and this one installed side by side and run previous / new three times alternating, p50 ms
per layer (range of the three runs; previous-to-previous spread ≤ 0.5 %):

| set | previous ms | new ms | change |
|---|---:|---:|---:|
| b9 | 0.483–0.486 | 0.461 | −4.7 % |
| v3x3 | 0.443–0.446 | 0.428–0.430 | −3.7 % |
| b12 | 0.562–0.565 | 0.540–0.543 | −4.0 % |
| b16 | 0.676 | 0.649–0.651 | −3.9 % |
| v4x4 | 0.653 | 0.630–0.631 | −3.5 % |
| b17 | 0.674 | 0.661–0.666 | −1.4 % |
| b20 | 0.791 | 0.775–0.781 | −1.7 % |
| v4x5 | 0.753–0.758 | 0.740–0.744 | −1.6 % |
| b24 | 0.867–0.872 | 0.856–0.859 | −1.5 % |
| v6x4 | 0.865–0.869 | 0.850–0.858 | −1.5 % |
| b30 | 1.045–1.050 | 1.028–1.031 | −1.8 % |
| v6x5 | 1.028–1.031 | 1.008–1.011 | −2.0 % |
| v8x4 | 1.083–1.085 | 1.065–1.066 | −1.6 % |
| b32 | 1.119–1.122 | 1.103–1.104 | −1.6 % |

On two Macs with the model's own weights (2026-12-05, `probe moe --weights model`, 10 reps, the previous build, this
build, the previous build again in one `leoctl acquire`; the two previous runs within 0.2 % on rank 0): grouped p50
per layer on rank 0 went from 0.446 to 0.427 ms on v3x3 (−4.3 %), 0.672 to 0.647 on b16 (−3.8 %), 0.752 to 0.742 on
v4x5 (−1.3 %), 1.027 to 1.008 on v6x5 (−1.9 %; 41.1 → 40.3 ms per 40 layers) and 1.079 to 1.059 on v8x4 (−1.9 %);
rank 1's changes the same or up to 2 points larger. `probe verify`'s `out_digest` is the same in both builds and on
both ranks at R = 8, 9, 10, 12, 16, 17, 20, 24, 30 and 32, contexts 512 and 16384.

**Measured, not adopted** (same method, one Mac, 2026-12-05; changes in ms per layer at v6x5 unless named; all bitwise
except where said):

- Prefetching the next step's weight words into registers: +13 %; the next step's activations: +15 %. Issuing both
  weight words of a step before their decode, with the arithmetic unchanged: +4.5 %. Each adds live registers.
- Explicit `float4` activation and `uint2` weight loads: no change (the compiler already vectorizes them).
- The `up` grid with the row block fastest within a work item (instead of the item fastest): no change at v6x5,
  +1 % at b16, also with the arithmetic replaced by an XOR of the loads.
- Heavy work items first (full items of every expert before the partial ones): +4 %. An expert's items run next to
  each other in expert order, and their second weight pass then reads from cache.
- A 256-entry decode table: in constant memory +30 %, in threadgroup memory +28 %.
- A light / heavy split of `up` (a kernel compiled for 1-route items only): its bound, the same work run with only
  the 1-route instantiation, is 1 % faster in `up` and no faster in `down`, below a split's extra dispatch.
- More routes per work item: `up` 3 routes +5 %, 4 routes +7 % (also with one row per simdgroup); `down` 3 routes
  +1.5 %, 6 routes +18 %.
- 4 rows per `up` simdgroup on 32 rows (8 simdgroups) +2 %, or on 64 rows (16 simdgroups, two act_quant blocks)
  +3.5 %; the activations staged in threadgroup memory for `down` +11 % of `down`; `down` with 4 or 16 simdgroups,
  or 4 or 16 rows per simdgroup: no gain (+0–2 %); `up` with the k half-steps as the outer loop (fewer live
  activations, more accumulators): +10 %.

Diagnostics (variants not in the tree, same method): replacing the decode and products by an XOR of the loaded words
cuts `up` by 15 %, replacing the activation loads by a constant by 9 % (`down` 3 %); forcing every `down` item to 4
routes nearly doubles `down`. The kernels are bound by instruction issue and by the registers that set how many
simdgroups run at once, not by the load width or the dispatch order.

**Dispatch order (2026-12-18; docs/design.md, "Grouped MoE weight loads and dispatch order").** shared_up takes plan's
`counts` as an input it never reads. Without it, shared_up reads only xq and MLX's concurrent encoder runs it beside
plan, so `up`, which reads plan's outputs, waits behind the barrier for the shared expert's longest dispatch; with it,
shared_up comes after plan's
barrier and runs beside `up`. Same kernels and values, bitwise. On two Macs with the model's weights and the served
dispatch layout, 8-16 rows: the grouped MoE 0.873-0.962 of before, `probe verify-batch` 2.8-9.0 % faster per call,
digests equal; served (untraced, thinking mode sampled, four streams, 4 ABBA pairs per window) +6.4 % tok/s short and
+4.6 % long, one and two streams +1.3 % and +3.2 %, QET A-D pass. (`probe moe` without its served-layout option
already ran shared_up beside `up`, so its grouped times lack this serialization.)

**Measured, not adopted (2026-12-18, same study; `probe moe`'s own layout, paired ratios against production, both
ranks).** All bitwise: paired 1-route up items 1.005-1.016; scale bytes loaded once as words 1.10-1.12; both weight
words before decode 1.02-1.04; one-step weight prefetch 1.02-1.04; a persistent loop over the up/down blocks (1-4 × 64
cores' worth of threadgroups) 1.08-1.71, worse as the threadgroup count falls; `up` split from its act_quant into
barrier-free 256- or 512-thread threadgroups plus a quant dispatch: no whole-path gain on the served layout (0.98-1.00;
its first run, 1.04-1.15, was confounded by a tape change that ran shared_up alone after `up`). Controls: grids sized
to the true item counts 0.966-0.980; no up→down dependency or no command-buffer commit after up 1.00-1.01.

**The neural accelerator (measured, not used).** A standalone test of the routed `up` (one Mac, 2026-12-05, on
the M5's tensor units through MetalPerformancePrimitives' `matmul2d`, synthetic MXFP4 weights, the same route sets):

- Precision: bf16 × bf16 operands with an f32 destination accumulate in true f32 (2²⁵ plus 4095 small addends stays
  within 1 f32 ulp; round to nearest; subnormals kept; deterministic, independent of the tile shape and of the other
  rows), so with today's bf16-valued activations and the fp4 weights decoded exactly to bf16 the result differs from
  the SIMD kernels only in summation order (rounding only). The native fp4-operand mode takes the MXFP4 weights and
  their e8m0 scales as stored but needs a half (or fp4) activation operand; dividing each activation block by a power
  of two makes the act_quant values exact halves (every block of the route sets was exact), so it is rounding only
  too.
- Speed: the best variant (native fp4, M = 8 rows per tile, split K over 4 simdgroups) took ×1.005 the SIMD `up`'s
  time at v6x5, ×1.04 at v8x4 and ×1.10–1.25 at b17, v4x5, b24, b30 and b32; the bf16-decode variant ×1.8–2.2. At
  about 2.2 routes per expert, padding to the tile's rows makes the native path compute-bound, and the bf16 variant is
  bound by the decode to bf16.

So no accelerator path is used: the grouped MoE stays bitwise the `_mma` tiles' at every row count (on any block of
≤ 16 rows holding the row), with each row's bits independent of the others in its block.

#### Small blocks: 2 to 8 rows (2026-12-13)

**Superseded in part (2026-12-23).** The tiles take the grouped MoE from 3 rows. The whole-block cells below that kept
the per-slot kernels at 3 and 4 rows on the tiles predate the dispatch order that runs `shared_up` beside `up`
("Dispatch order" above). Measured again with it, a sampled verify takes 6 % less time at 3 rows and 11 % less at 4
(docs/design.md section 6, "Grouped experts at 3 to 5 rows").

Whether the grouped MoE, which the 2026-12-05 sweep only measured from 8 rows, beats the census kernels at the 2 to
8 rows of verify blocks and batched decode, and where. Same arithmetic per band, so it is bit-neutral; the shared
expert is on the tiles' helpers on the `mma` band (`grouped` against `tiles`) and on the rows kernels' (`grouped-rows`
against `rows`), and only those pairs are compared.

*Kernel* (`probe moe --weights model`, both Macs, no throttle, 30 reps interleaved, p50 ms per layer; route sets cut
by `tools/route-sets.py` from the recorded d5 verify blocks of 2026-12-03, 32 samples each, mean distinct experts per
layer within 8 % of the verify-traffic measurement, docs/dspark.md section 13; rank 0, rank 1 within 2 points; the
in-probe byte-compare against the per-slot path passed on every set and rank). A single sequence of K rows (`v1xK`):

| rows | distinct | rows kernels | grouped-rows | gain | tiles | grouped | gain | `plan` share of grouped-rows |
|---|---|---|---|---|---|---|---|---|
| 2 | 9.9 | 0.157 | 0.161 | −2 % | (0.201) | (0.179) | (+11 %) | 4.3 % |
| 3 | 12.9 | 0.265 | 0.198 | +25 % | 0.250 | 0.210 | +16 % | 4.0 % |
| 4 | 15.9 | 0.297 | 0.233 | +22 % | 0.293 | 0.239 | +18 % | 3.4 % |
| 5 | 19.1 | 0.406 | 0.269 | +34 % | 0.335 | 0.272 | +19 % | 3.0 % |
| 6 | 22.7 | 0.420 | 0.307 | +27 % | 0.380 | 0.311 | +18 % | 2.7 % |
| 8 | 27.3 | 0.534 | 0.373 | +30 % | 0.422 | 0.360 | +15 % | 2.3 % |

Several sequences or independent rows at the same row count agree: 4 rows (2 sequences of 2, 17.6 distinct) +19 % /
+16 %, 6 rows (3 × 2, 23.6) +26 % / +17 %, 8 rows (4 × 2, 29.0) +28 % / +12 %; 3 to 8 independent decode rows (`b3` to
`b8`) +17 to +29 % (rows band) and +12 to +16 % (tiles). At 2 rows the rows band loses 1.5 to 2.7 % (the spreads
overlap on one set), and the tiles are not used at 2 rows. A single Mac with random weights gave the same picture
(±1.5 points per cell). The `plan` dispatch alone (`grouped-plan`) is 0.0070 to 0.0085 ms per layer on the two Macs,
2.0 to 4.5 % of the grouped-rows time and 2.0 to 4.0 % of the grouped time (the "`plan` share" column is of the band's
own grouped path: rows band `grouped-rows`, 2.3 to 4.3 % at 2 to 8 rows of one sequence; the tiles band's share is 2.3
to 3.9 %).

*Whole verify blocks* (`probe verify`, two Macs, TP, 15 reps (40 at 3 to 6 rows on the tiles), A/B/A of the build
before and after the dispatch change; `out_digest` equal in all runs and on both ranks at every case; pipelined ms per
block, new against the mean of the two old runs; 512 / 16 384 tokens of context. The 16 384 figures and the tiles
cells at 3 and 4 rows after the slash were measured on the first build (the grouped path from 3 rows on the tiles); the
final build differs from it only on the tiles at 3 and 4 rows, where it takes the per-slot kernels, so the 512-token
cells of those rows are the final build's and the other cells apply to both):

| rows | forced rows kernels, greedy | forced rows kernels, sampled | forced tiles, greedy | forced tiles, sampled |
|---|---|---|---|---|
| 2 | +0.1 / 0.0 % | +0.1 % | −0.2 / 0.0 % | −0.1 % |
| 3 | −13.2 / −12.9 % | −13.3 % | 0 / +1.7 % first build (not taken) | 0 % (not taken) |
| 4 | −12.5 / −12.4 % | −12.4 % | +0.1 / −0.6 % first build (not taken) | +0.1 % (not taken) |
| 5 | −17.5 / −17.5 % | −17.6 % | −1.4 / −1.0 % | −1.3 % |
| 6 | −15.4 / −15.3 % | −14.9 % | −2.2 / −2.0 % | −1.8 % |
| 8 | −15.3 / −15.3 % | −15.4 % | −6.0 / −6.8 % | −6.3 % |

With the grouped path from 3 rows on the tiles (the first build tried) a block took +1.5 % at 3 rows, −0.6 to −0.9 %
at 4 and −1.0 to −1.4 % at 5: the kernel's 16 % at 3 to 5 rows is 0.040 to 0.063 ms per layer (3 to 5 rows, `v1x3` to
`v1x5` and the `b` sets), which the block hides, so the tiles keep the census kernels below 5 rows. The rows band's
gain is also in graph-build time (the rows kernels' blocks build 2.3 to 5.7 ms slower per block), not only in the
kernels. One 4-stream block of 2 rows each (8 rows) took −18.6 % (greedy) and −18.8 % (sampled) and the ragged mix 6,
5, 5, 4, 3, 2 (25 rows, grouped before) ±0.5 %.

*Served* (thinking mode, `reasoning_effort` high, T 1.0, `top_p` 0.95, per-prompt seeds, 256-token cap, closed
arrivals; `concurrent_speed` set `thinking`, 6 requests at 1 stream and 8 at 4, each cell twice; `leoctl serve`
with the prefix cache off; before / after / before in one `acquire`; per-stream tok/s p50, before = mean of the two
runs): d5 1 stream 124.5 → 125.3 / 125.2 (+0.6 / +0.5 %), 4 streams 56.3 → 56.3 / 57.7 (0 %); d1 1 stream
106.1 / 107.5 → 107.3 / 107.5 (+1 / 0 %), 4 streams 48.0 / 49.1 → 48.6 / 51.2 (+1 / +4 %). The engine's per-sequence
token and f32-logprob-bit digests, token counts and finish reasons are the same multiset in all three launches on both
ranks. A first d5 session (the same cells, 1 and 4 streams, once; launches old, new, old) is not used: its 4-stream
per-stream tok/s p50 was 38.3 (old), 35.4 (new) and 56.3 (old), so the first two launches, one of each build, ran at
35 to 38 and the third and all six launches of the repeat at 56 to 58. The cause is unknown (nothing was observed).

*Plain batched decode* (`probe batch`, HumanEval, MBPP and GSM8K prompts, 48 steps, batched attention, two Macs,
A/B/A): step wall p50 ms (before = mean of the two runs) B = 2 15.26 → 15.14 (−0.8 %), 3 21.30 → 18.15 (−14.8 %), 4
23.07 → 20.17 (−12.6 %), 5 25.0 → 24.87 (−0.5 %), 6 27.5 → 26.95 (−2.1 %), 8 30.2 → 28.64 (−5.1 %); step digests
equal in all runs and on both ranks.

*Not built: a fused compact union planner.* The most it could remove is the whole `plan` dispatch: 0.0070 to 0.0085 ms
per layer, 2.0 to 4.5 % of the grouped time, 0.28 to 0.34 ms per block (about 2 % of a 2-row block, about 1 % at 8
rows), and only if routing and the work lists cost nothing once fused; the saving of the dispatch boundary alone was
not measured. The combine was not timed alone (grouped minus `grouped-down`, which also holds the shared down, is
0.001 to 0.019 ms over all sets and both ranks). At 2 rows `grouped-rows` already reads each distinct expert once (9.9
against 12 per-slot passes) and still loses 1.5 to 2.7 %, so that bound leaves at best about +2 % of the MoE kernel
over the rows kernels, about 0.1 ms of a 15 ms block, below the A/B/A spread. From 3 rows the grouped path already
wins, and a second kernel family for at most 1 to 2 % of a block was not built.

*Not built: a wider `up` pass (measured).* The grouped `up` takes at most 2 routes of one expert per weight pass, so
its weight passes exceed the distinct experts by 11 to 26 % (up passes per layer / distinct experts at one sequence of
3, 4, 5, 6 and 8 rows: 14.3 / 12.9, 18.0 / 15.9, 22.5 / 19.1, 26.7 / 22.7, 34.3 / 27.3), which a full union (one pass
per expert) would remove. A temporary build let `up` take 3, 4, 6 or 8 routes per item (the kernel's own instantiations
for 1 to 8 routes; the arithmetic per route unchanged, byte-compared against the tiles and the rows kernels in the
probe on every set and rank), and timed it against 2 on the real weights (two Macs, 30 reps interleaved, p50 ms per
layer, rank 0; rank 1 within 1.5 points):

| rows (set) | band | cap 2 (shipped) | cap 3 | cap 4 | cap 6 | cap 8 |
|---|---|---|---|---|---|---|
| 2 (`v1x2`) | rows | 0.161 | 0.161 | 0.161 | 0.161 | 0.162 |
| 3 (`v1x3`) | rows | 0.198 | 0.211 | 0.211 | 0.211 | 0.212 |
| 4 (`v1x4`) | rows | 0.232 | 0.250 | 0.274 | 0.276 | 0.260 |
| 5 (`v1x5`) | rows | 0.269 | 0.282 | 0.313 | 0.351 | 0.338 |
| 6 (`v1x6`) | rows | 0.308 | 0.321 | 0.346 | 0.622 | 0.598 |
| 8 (`v1x8`) | rows | 0.373 | 0.396 | 0.431 | 1.120 | 1.269 |
| 8 (`b8`) | rows | 0.399 | 0.415 | 0.436 | 0.578 | 0.584 |
| 3 (`v1x3`) | tiles | 0.209 | 0.225 | 0.224 | 0.226 | 0.225 |
| 5 (`v1x5`) | tiles | 0.273 | 0.290 | 0.320 | 0.359 | 0.345 |
| 8 (`v1x8`) | tiles | 0.359 | 0.386 | 0.422 | 1.101 | 1.251 |

Every larger cap is slower than 2 from 3 rows (equal at 2 rows) (2.5 to 8 % slower at cap 3 from 3 rows on, up to 3.5
times slower at cap 8 with 8 rows: the registers and the threadgroup block of the widest instantiation cost more than
the shared weight reads save, the finding of the 2026-12-05 sweep, now also on real verify routes at 3 to 8 rows). The
temporary variant was removed.

Not adopted, per the measurements above: the grouped MoE at 2 rows on the rows band (−1.5 to −2.7 % in the kernel, 0 %
per block) and, until 2026-12-23, at 3 and 4 rows on the tiles' band (+1.7 % to −0.9 % per block). QET parts A to D
(d1 and d5, 2 and 6 row blocks) pass on the final build on both ranks.

### TpAllSum of up to 32 messages

One TpAllSum dispatch carries up to `TPC_MAX_MSGS` = 32 messages (rows), so every sum of a verify block is one
dispatch, as it was up to 8 rows (`dspark::verify::MAX_ROWS` ≤ `tpc::MAX_MSGS` is a compile-time assertion). The
sum is elementwise and each message is still its own seq, slots and wire lines, so the bits are those of the earlier
split into dispatches of 8. `Tp::sum_partial` (`sum_in_dispatches`) passes a payload of up to 8 messages as it is,
makes a wider one row-contiguous (no copy when it is) and sums one of more than 32 messages in consecutive dispatches
of at most 32, joined. Tests: `all_sum::sums_lines_and_doorbells_for_1_to_32_messages` (the kernel in unit mode,
bitwise against MLX's addition, with its send lines and doorbells, R = 1..32 across the end of a 37-slot ring),
`all_sum::wide_and_strided_payloads_sum_in_dispatches` (16 and 70 strided messages, 33 contiguous, through the
split onto that kernel) and `tp::tests::splits_sums_into_dispatches_of_at_most_32_messages`. The fused window kernels
carry at most 4 verify rows or one decode message: Identity's loopback window keeps 8 slots (`LOOPBACK_MSGS`), and a
unit window refuses a dispatch of more messages than it has slots.

**The rings.** Each dispatch takes as many consecutive seqs as it has messages (`next_seq`). Both rings have
4 × `TPC_MAX_MSGS` = 128 slots (transport.h; the window is 8.0 MiB at 10 KiB rows). Send slot = (seq − 1) % `ns`;
the proxy posts seq i only once the send CQE of seq i − 128 is reaped, else it aborts ("send-slot overrun"; the lines
carry their seq, so an early overwrite is never read as valid). Every TpAllSum writes the window, so MLX puts a barrier
between dispatches: a dispatch's consumers wait for all of its peer messages before the next dispatch's producer
writes. Slot k is therefore reused only after the three following dispatches were received in full, several round
trips after its send. The receive ring re-arms slot j once its CQE is reaped and doorbell j + 32 has rung, which
proves consumer j done because no dispatch carries more than 32 consecutive seqs. The peer posts a dispatch only after
its previous one received ours, so it runs at most one dispatch (32 seqs) past this rank's doorbells: the armed
slots reach at least 63 seqs beyond what it can send (47 with 8 messages and 64 slots). The doorbell lines of a
dispatch are 32 × frames ≤ `TPC_MAX_TG` = 240 (160 at 5 frames per 10 KiB row; the layout refuses messages of more
than 7 frames). A 32-row sum runs 160 threadgroups that all store and ring before they spin, as the 40 of an
8-row sum did.

**Cost on one link** (two Macs, 2026-12-05; docs/ops.md, "TpAllSum on two links"). A chain of 82 sums (a verify
block's count) costs about 10.7 µs per sum plus 2.24 µs per row: a 10 KiB row is 20 KiB on the wire (the line format
carries a seq word in every 8 bytes), so the wire runs at 9.1 GB/s, about one TB5 link's rate. The dispatches of 8
added about 8.8 µs for each extra dispatch (a barrier and a round trip): 26.6 µs per sum at 30 rows, 2.2 ms per
30-row block. On one link (and below `TPC_DENSE_MIN` rows) the sums cost about 6.3 ms per 30-row block, 5.5 ms of it
wire time; the next section splits larger sums across both links.

### TpAllSum on two links

TpAllSum takes the launch's RDMA devices (`MLX_IBV_DEVICES`, the cell between the two ranks; `rdma_en4,rdma_en3` by
default): one link per device, each with its own UC QP, keep-alive QP, window (its own allocation and MR on its own
device), seq space and proxy thread. JACCL, TpAllSum and its keep-alive then hold all 3 QPs of each device. Both
ranks exchange the link count, `TPC_DENSE_MIN`, the split and a format version in their Hello and refuse to run on a
mismatch; at init each link sends one message of its own length each way and fails, naming the device, when it does
not arrive within 10 s.

**One length per link.** A UC receive on these Macs takes only a message of the length it was posted for (a 64 B
send into a 20 KiB receive completes with "local length error"; first two-Mac smoke, 2026-12-05), and receives are
posted up to 128 seqs ahead, before this rank knows what the peer will send. So each link carries one format:

- **Link 0 (en4): LL.** Every fused window kernel, every TpAllSum below `TPC_DENSE_MIN` rows, and the first
  h = round(2R/5) rows of a larger one, each exactly as before (`tpc_one`'s code, its window, seqs and words).
- **Link 1 (en3): dense.** The other rows as raw rows plus one 8-byte trailer {seq, seq} per message: 10 KiB + 8 B on
  the wire per 10 KiB row, no seq word in the row's lines. The producer stores the row's 8-byte words at their offsets
  in the send slot and the trailer after them, and rings the frame doorbells as LL does; the proxy posts `lines × 8 +
  8` bytes. On reaping the recv CQE of seq j the proxy stores j in the arrival word of j's slot (`TPC_I_ARR`, page 1
  of link 1's window); thread 0 of each consumer threadgroup spins on that word, then checks the trailer: UC has no
  retransmit, so after a lost message the next one lands in its receive with the right length and wr_id, and only
  the trailer tells (another seq there is ring skew). The threadgroup meets at a barrier, and every thread reads its
  8 bytes with a system-scope fence and coherent loads and adds them as `tpc_add` does, so the bits are `tpc_one`'s.
  An arrival word ahead of the seq is ring skew too; the spin is bounded and leaves on the abort or poison word of
  either window; a spin that gives up poisons link 0's window with its link-1 seq and the link in `POISON_WHY`
  (`why | link << 8`), so the fused kernels see it too. `failtest --case drop1` drops one link-1 message on purpose.

One dispatch (`tpc_two`) carries both parts; it binds both windows as outputs, so MLX serialises it against every
earlier window dispatch and each link's ring rules hold as on one link (receive slot j re-armed once its CQE is
reaped and doorbell j + 32 of the same link has rung). With one device (`--rdma-dev rdma_en4`) every sum is LL on
en4, as before. Tests: `striped_sum.rs` (R = 1..32 bitwise against MLX's addition and `tpc_one`, each link's send
slots and doorbells, an LL / striped / LL sequence on the same windows, every way a dense spin gives up within 1 s, a lost link-1
message caught by its seq trailer as ring skew) and
`tp::tests::splits_rows_across_the_links`.

**Threshold and split** (two Macs, 2026-12-05; docs/ops.md, "TpAllSum on two links"). With the split from 2 rows,
`tp_chain` at R = 2 averaged 14.6 µs per sum over six split runs (13.0–15.9) against 16.1 over four one-link runs
(15.0–16.6; small R is noisy), and the 2-row verify block was 0.1 ms faster in all four split runs (17.81–17.86 ms
against 17.92–18.14, tiles), so `TPC_DENSE_MIN` = 2. Of the LL shares tried at R = 24..32 (1/4, 1/3, 2/5 of the rows on en4), 2/5 was fastest (30
rows: 43.6 µs against 44.4 and 48.2), not the byte-balanced 1/3; likely a dense row costs more than half an LL one
(its arrival word adds a hop: recv CQE, proxy store, GPU poll; not measured apart). Per 30-row block the 82 sums cost 3.3–3.6 ms
against 6.3 ms on one link; the 3 ms goal is not reached. What is left: about 13 µs fixed per sum (1.1 ms per block)
and, with en4 limited to LL, about 240 KiB on en4 per 30-row sum at one link's rate (about 27 µs). Dense rows on en4
too would need a fourth QP on en4 or receives of the dense length there.

## Batched draft pass (several streams, `dspark/draft/batch.rs`)

The draft of B streams runs as one pass over the N = Σ depth_i rows of their blocks (docs/dspark.md section 2.4). One
stream has the bits of the single-stream calls, on the kernels of "Draft of one stream". With several, the pieces below
keep each stream's rows bit-equal to its single-stream draft, and the rest merges rounding-only (same formula and
precision, other rounding of the sums;
one Mac, 2026-12-05, `kernels::dspark_draft::tests`, `kernels::moe_grouped::tests`):

| piece | single stream | batched | exactness |
|---|---|---|---|
| MoE | `leo_moe_rows_{up,down}` (bitwise the rows kernels of `fused_decode_moe_nb(mma=False)`); at 3 to 5 rows as batched | from 3 rows `kernels::moe_grouped` with `shared_up_rows` / `shared_down_rows` (`MoePath::GroupedRows`): 30 rows 0.59 ms per stage against 0.83 on the rows kernels | bitwise the rows kernels per row, at 1-40 rows (`grouped_rows_matches_rows*`) |
| head, up to 8 rows or off the tensor unit ("The head on the tensor unit") | `v41_bf16_head_fp32_output`, NQ = depth | more rows than one block holds: `leo_head_rows` (2 weight rows per 16-lane group), calls of ≤ 20 rows: 30 rows 1.96 ms against 2.55 (census, 2 x 15), 40 rows 2.43 against 3.65 | bitwise the census kernel's 1-row calls at RW = 1-8, NQ = 1-40 (`head_rows_kernel_matches_head`) |
| Markov head | NQ = 1 per draft | one call per draft position for every stream (6 rows 0.31 ms against 6 calls 0.63) | a row's logits do not depend on NQ |
| `leo_sample_*` (`sample_rows_params`) | one row | one call per draft position | rows independent (probabilities and tokens) |
| MXFP8 projections | `Mxfp8Gemv::project` (4/5-row kernel, one-row kernel or `quantized_matmul`), or a kernel with its bits ("Draft of one stream") | one MLX `quantized_matmul` of all N rows; the committed keys' `main_proj` and `wkv` of every stream's whole taps likewise | rounding-only: relative L2 2e-8 to 3e-5 at 30 rows, 2 to 65 last-bit differences per projection (`merged_ops_round_only`) |
| fp32 SDPA with sinks (MLX) | one call | one call per set of streams of equal depth and keys (6 streams: 0.34 ms against 0.65 over 3 stages) | rounding-only: relative L2 6e-6 |
| `wo_a` einsum (MLX) | one call, on `leo_draft_woa` or `leo_draft_woa_rows` with its bits | one call of all N rows (0.07 ms against 0.38 over 3 stages) | rounding-only: relative L2 8e-5 |

The gemv row families that let the pass before share projection calls bit for bit (`v41_mxfp8_gemv_rows` in chunks of
≤ 10 rows, `v41_mxfp8_gemv_each_row` in chunks of ≤ 8, per-stream calls from 6 rows) are gone: one
`quantized_matmul` of 30 rows is 0.41 ms over the stage's four projections and 3 stages against 1.12.

## Ragged batched verify

`Model::verify_batch` (docs/dspark.md section 12) runs B streams' verify blocks, stream i of R_i rows on its own
cache, as one block of N = Σ R_i ≤ 32 rows. Every piece but the attention core runs once over the N rows on kernels
chosen by N only (`batch::Choice::of`): the bands of "Verify blocks to 32 rows" above, except that a block of 9 to 32
rows runs its projections and shared expert on the tensor unit ("Dense projections on the tensor unit" above) and that a
block of 3 or 4 rows runs the wide-tile projections with the expert-grouped MoE on the rows arithmetic (docs/dspark.md
section 12 has the table). Each stream's Engram ids are hashed after its own history; every table then reads the N rows at
once.

### Window attention across streams (`Windows::Ragged`)

The bq attention kernels (`v41_decode_attn_scores_bq`, `v41_decode_attn_pv_bq`, `o_merge_bq`) read each query's
window rows through its row of wi (window indices) into a window buffer with a per-query stride `WSTRIDE`. The ragged
layout joins the streams' window blocks into one buffer u8 [1, Σ (window + R_i), window_row] (stream i's block of its
window + R_i rows after the earlier streams'), sets `WSTRIDE` 0 and gives each query its own wi of **absolute** rows:
query j of stream i reads rows j + 1 … j + window of its stream's block, the rows and slot order of its stream's own
verify (`RaggedLayout`, built once per block). The compressed part of every query is the streams' parts joined
(`CompressedParts::concat`: pooled rows concatenated, each query's first pooled row shifted by the earlier streams'
rows, indices padded with -1 to the widest, never read past a query's own count). The change is in Rust only (the
kernel spec and template arguments): no kernel source or census sha256 changes. Mode A streams (fewer than `window`
rows before the block) keep their per-token attention; their rows are spliced back in stream order.

Exactness: `kernels::dspark_verify::attn` tests compare the ragged call with each stream's block-layout call bit for
bit, and `dspark::verify::batch::tests::ragged_core_matches_each_stream` the whole core (oq rows, cache slots 1–5 and
the stash) with each stream's own `attention()`, for mixed batches over the three attention modes (B up to 8, N up to
32).

From `MQ_MIN_ROWS` = 6 rows of two or more streams the call runs Leo's multi-query kernels instead, bit for bit the
same (section "Ragged verify attention and index kernels" above).

### Compressor and indexer across streams

The streams' compressors and indexers run together before the one ragged attention call, each stream on its own cache
and block state:
- mode C streams (`index::block_steps`): the compressor, the index keys, layer 20's candidate blocks and the join of the
  selected rows in one dispatch each (section "Source layers of a batched verify" above); the head weights as one batched
  GEMV (`batch::index::gemv`, each row's sums as that row alone); the index queries one `each_row` pass, or in calls of 9 to 32
  rows one tensor-unit product over all rows of the call, of which these streams take theirs; RoPE and the fp4 act-quant over
  all rows; the cache appends per stream;
- mode B streams (`token_waves`): wave j runs row j of every stream with more than j rows as one batched token step
  (`batch::index::step_projected`), each row with its stream's token state j.

Exactness: `dspark::verify::batch::tests::ragged_index_matches_per_stream` compares each stream's compressed part,
cache slots 2–5, block or token state and stash with its own `attention()` bit for bit (synthetic 2K and 16K caches
with both ratio-2 parities, modes A, B and C, a fresh cache, B up to 6); its check-long twin adds a 128K cache.
`dspark::verify::index::batch_tests` does so over consecutive blocks with rollbacks between them.

From `INDEX_MIN_ROWS` = 6 mode C rows of two or more streams the selection scores every stream's rows in one ragged
dispatch and selects once, bit for bit the per-stream scores and selects (section "Ragged verify attention and index
kernels" above).

### Measured

Two Macs, 2026-12-05 (`probe verify-batch --part`, docs/ops.md "Ragged batched verify"; TP, wall p50 ms over the 40
layers, on projections of random tokens). At B = 6 × R = 5 the core (window blocks, compressor / indexer, the ragged
attention) takes 11.1 ms at ctx 2048 and 14.4 ms at 16384: the ragged attention 6.2 and 6.3, the window blocks 1.2,
the compressors and indexers with them 5.2 (2048) and 6.1 (16384). The ragged mix `6,5,5,4,3,2` (25 rows) takes 10.2
and 13.1 ms, 2 × 5 4.6 and 5.5 ms. That is 2.8–3.6 times the 4 ms budget for the ragged attention, compressor and
indexer of six 5-row streams; the bq attention alone is above it (6.2 ms for 30 queries). The whole batched verify
of 6 × 5 is 62.6 ms (ctx 2048) and 62.7 ms (16384) below the same streams' single-stream verifies run one after the
other (88.8 against 151.4 ms, and 91.8 against 154.5 ms). The whole-verify times were measured before the faster
expert-grouped MoE (the core's are not affected: it has no MoE).

## Prefill window-only attention on the tensor unit

Layers 0 and 1 are window-only (compress ratio 0: no compressed rows, no selected slots). Stock's tensor-unit path
(`nax_packed_sparse_attention`) requires compressed rows and slots, so stock runs them on `_fused_attention`
(`deepseek_v41_online_fused` + `deepseek_v41_online_merge`, about 0.6 TFLOPS: about 55 ms per 4096-row chunk against
about 0.7 ms on the tensor unit, research estimate). Leo departs from stock's recorded calls here on purpose:
`kernels::prefill_attn::attn::takes_nax` also accepts window-only chunks (at least 16 rows, heads a multiple of 32,
window rows present), and `AttnKernels::nax_attention` runs `deepseek_v41_unpack_kv_rows` (no pooled rows: a
one-element u8 placeholder input) + `leo_prefill_attention` with K = 0, ratio 1 and one-element
placeholders for `pooled` (bf16 [1, 512]) and `topk` (u32 [1]). With K = 0 the kernel never reads `topk` and gives
no weight to `pooled`: every slot past the window is masked (row −1); a tile's padding slots may still load row 0
of `pooled`, which the one-row placeholder keeps in bounds, and the ratio only sets the visible compressed rows (1
avoids a division by zero). Chunks under 16 rows (and the 1-, 4- and 5-row tails) keep `_fused_attention`, as
stock.

The outputs are close to stock's but not byte-equal: `deepseek_v41_online_fused` rounds the softmax weights P to
bf16 before P·V, the tensor-unit kernel keeps P in fp16 (its `PLO = true` variant, ~22 bits, gives the same gap, so
Leo keeps stock's `PLO = false`). Not lower precision, so within the exactness policy (design decision, 2026-12-02);
the consequences on the real model are in docs/design.md section 5, "Rounding changes", and
docs/ops.md section 5, "Tensor-unit attention on layers 0–1 and a shorter pipeline lag". The tests treat it as a recorded departure: on the prefill attention oracle bundle's window-only entries the attention
output is within 8e-3 rel L2 / 5e-2 max |Δ| of stock's (measured 2.5e-3 / 1.6e-2), `fused_attention` still
reproduces stock byte for byte, everything before the attention (projections, q, window rows, indices), the slots,
the shared state and ap stay byte-equal, and out / grouped / partial / h are bounded at about 3× their measured
distance (`prefill::attn::tests::WINDOW_ONLY_TOL`). The reduced-model prefill references keep layer 0 byte-equal and
layer 1's window rows within 0.13 rel L2; later layers of that random-weight model diverge (its routers flip on any
change) and are checked for shapes, integer slots and finiteness only (`prefill::pipeline::tests::prefill_matches_refs`,
`long_run_matches_oracle`).

## GPU microbenchmark conclusions (one M5 Ultra)

- Tile staging and software pipelining (2026-12-13, unthrottled, synthetic inputs at the model's per-rank shapes,
  GPU time per dispatch): staging the prefill sparse attention's K/V rows or the routed MoE weights through
  threadgroup memory with ordinary loads is bitwise equal but never faster (attention 1.23-1.59x, MoE 1.31-1.34x
  slower), so the production kernels are unchanged.
- Cache retention (2026-12-12, throttled to 80 W, levels inferred from dependent-load timing): across dispatches, warm
  data of up to about 16 MiB is read from a shared level (about 312 ns per load, 377 ns cold), not the core-private one
  (about 92 ns), including after CPU idle gaps up to 10 ms. Streaming 16 MiB of other data leaves it intact and
  128 MiB or more evicts nearly all of it.
