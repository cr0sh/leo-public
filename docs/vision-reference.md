# Vision reference oracle and integration contract (DeepSeek-V4.1-Flash-1214)

Source of truth: `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `8108c1f477ea07125394e8be834696f6f9b13cfe`, files
`inference/image_processor.py`, `inference/vision.py`, `inference/model.py`, `inference/engram.py`,
`encoding/encoding.py`, `chat_template.jinja`, `config.json`, `tokenizer.json`. Everything below was read from those
files on 2026-12-21 and, where marked **(run)**, executed with the oracle in `tools/vision_reference/`. The runtime
that serves images from these weights is described in docs/vision-serving.md; nothing here changes runtime code.

## 1. Pipeline summary

```
image bytes --PIL--> RGB --plan grid--> pad/resize to (H,W) multiple of 14 --> normalise --> bf16 patches [N,588]
patches --ViT (32 blocks, 2D RoPE)--> [N,1024] --3x3 aligner--> [n_llm_h*n_llm_w, 5120]
span rows (see 3) overwrite the decoder's embedding rows; decoder runs unchanged (plain causal positions).
```

There is no tiling, no thumbnail, no dynamic-resolution tile set: one image is one grid. Single image, single span.

## 2. Preprocessing (`image_processor.py`)

| Step | Behaviour |
|---|---|
| Decode | `PIL.Image.open(BytesIO(bytes)).convert("RGB")`. Source: raw `data` bytes or base64, Anthropic `source`, `data:` URL, http(s) URL (30 s), or a file path. No EXIF transpose (`exif_transpose` is not called, orientation ignored). `convert("RGB")` drops alpha without compositing (no background colour); gray/palette/16-bit follow PIL's `convert`. Pillow behaviour is part of the contract: fixtures were produced with Pillow 13.0.0, torch 2.16.0. |
| Config | patch 14, downsample 3, `vision_max_n_token` 1024, `vision_min_pixels` 295936 (=544²), `vision_max_wh_ratio` null (aspect clamp disabled; the resize branch for it is dead in 1214). |
| Min pixels | if `0 < w*h < 295936`: `ratio=sqrt(min_pixels/(w*h))`, `w=int(w*ratio)`, `h=int(h*ratio)` (truncating). So a 1x1 image plans as 544x544 -> 546x546. |
| Round up | `best_w=ceil(w/14)*14`, `best_h=ceil(h/14)*14`. |
| Token cap | `n_llm=(ceil((best_h/14)/3), ceil((best_w/14)/3))`; if `num_image_tokens = n_llm_h*(n_llm_w+1)+2 > 1024`, solve a smaller size with `solve_resize_ratio` (floor-based, can collapse to one row/column) and re-derive. **The 1024 limit counts the whole span: the delimiter row of each token row (newline) and both specials, not just the grid area.** `plan_image_grid` is pure; `tools/vision_reference/test_plan.py` is a torch-free port that matches the 20 fixtures in `fixtures/plan.json` **(run)**. |
| Resize/pad | `ImageOps.pad(image, (best_w, best_h), color=(127,127,127))`: aspect-preserving resize to fit (this also **enlarges** small images), Pillow default BICUBIC, centred, grey 127 border. Resize happens on uint8 before rescale. In Pillow 13.0.0 `pad` calls `contain` (new side = Python `round()` of the aspect-scaled side, then `image.resize(size, resample=BICUBIC)` with no `reducing_gap`, so Pillow's antialiased support applies on downscale), then centres with `x = round((W - w) * 0.5)` (Python banker's rounding) via `paste` onto a grey canvas. The min-pixels ratio uses `** 0.5`, and `solve_resize_ratio` uses `math.sqrt`. (The `vision_max_wh_ratio` plain-`resize` branch is unreachable with the shipped config.) |
| Normalise | `x=float32(rgb)/255; x=((x-0.5)/0.5)`, i.e. mean 0.5, std 0.5 per channel, then cast to bf16 (rounding happens after the fp32 normalise). |
| Layout | CHW -> patches `[n_vit_h*n_vit_w, 3, 14, 14]`, row-major over the grid (h outer, w inner); `PatchEmbed` flattens each to `[588]` in (c, y, x) order. |

## 3. Placeholders, span rows, packing

* Text: image blocks (any message's content blocks, including images nested in `tool_result` content, which render as `<tool_result><｜deepseek_image｜></tool_result>`; order is the final prompt order after tool results are sorted by call order; images in `context` messages are dropped, since `context` is not rendered) render to the string `<｜deepseek_image｜>` (`IMAGE_PLACEHOLDER`), tokenized as the single id
  **129264** (non-special added token; `config.json: image_token_id`). Image blocks are separate content blocks;
  the placeholder inside user text is an error. Prompt order of placeholders = image order.
* Expansion (`prepare_vl_inputs`): each placeholder becomes `num_image_tokens` copies of id 129264 with a parallel
  token-type array (TEXT=-1, IMAGE_START=0, IMAGE=1, IMAGE_NEW_LINE=2, IMAGE_END=3):
  `[START] + ([IMAGE]*n_llm_w + [NEWLINE])*n_llm_h + [END]`. Count of placeholders must equal count of images.
* Embeddings (`Transformer.merge_image_embeddings`): after `embed(input_ids)` the span rows are overwritten:
  START <- `image_start`, END <- `image_end`, NEWLINE <- `image_newline` (each bf16 `[5120]`, top-level checkpoint
  tensors), IMAGE rows <- aligner output in row-major order, cast to the hidden dtype (bf16). All span rows are
  contiguous, `rows = n_llm_h*(n_llm_w+1)+2 <= 1024`, at most about 10 MiB bf16 per image.
* Positions: ordinary sequential absolute positions over the whole expanded sequence. No mrope, no 2D positions in
  the decoder (the 2D RoPE lives only inside the ViT). Attention is the standard causal/sliding/compressed attention,
  image rows get no special mask. **(source read; not yet run through a decoder.)**
* Masks derived from the span (`image_mask = token_types >= 0`, all four types incl. delimiters):
  * MoE gate: expert *selection* uses `gate.bias_vl` instead of `gate.bias` for these rows (routing weights still use
    the unbiased scores). `bias_vl` F32 `[384]` exists in all 40 layers (and `mtp.0..2`, `[128]`) **(run)**.
  * Engram: the engram gate is zeroed on these rows (no contribution), their compressed id becomes DEAD so n-gram
    look-back never crosses a span: the first up-to-3 text tokens after a span see `pad` (compressed id of token 2)
    for the slots that would fall inside the span.
* Single-chunk rule: the reference asserts `start_pos == 0` and the span lies inside the first prefill chunk.
  Chunked prefill across an image span is **unvalidated**; either keep spans inside one chunk or validate vs the oracle.
* Prefix/radix identity: ids are 129264 for every image, so a cache key over token ids alone collides across
  different images (even different grids hash the same prefix run). Key on image identity (e.g. sha256 of the bf16
  patch bytes plus the grid, or of the span rows).
* Draft/MTP: `forward_spec` receives no image mask or sidecar; behaviour of speculation across spans is untested
  upstream, treat as unsupported.

## 4. Vision tower (`vision.py`, 309 tensors spread over 45 of the 48 shards)

| Part | Detail |
|---|---|
| `vision.patch_embed.proj` | Linear 588->1024, bf16, weight `[1024,588]`, bias. |
| `vision.blocks.0..31` | per block: `norm1.weight[1024]`, `attn.wqkv` `[3072,1024]`+bias, `attn.wo` `[1024,1024]`+bias, `norm2.weight`, `mlp.w1` `[5632,1024]` (no bias; chunk -> gate,up), `mlp.w2` `[1024,2816]`. All bf16 in the checkpoint. |
| Block | `x += attn(rms(x)); x += w2(silu(gate)*up)`. RMSNorm eps 1e-6, computed in fp32, weight fp32 (checkpoint bf16 loaded into the fp32 param), result cast to input dtype. |
| Attention | 16 heads x 64, full bidirectional over the single image (`F.scaled_dot_product_attention`, no mask, default scale 1/8), 2D RoPE on q,k: `rope_dim=32` (all 64 head dims rotate as 32 pairs (i, i+32); angles 0-15 come from the row position, 16-31 from the column position); `inv_freq=1/10000^(arange(0,32,2)/32)` (16 values); freqs = `[h_pos, w_pos] x inv_freq` -> 32 angles, applied half-split (`x1,x2 = chunk(2)`; `[x1c-x2s, x2c+x1s]`) in fp32 then cast. cos/sin built in fp32. |
| Final | `vision.norm` RMSNorm. No CLS token, no pooling. |
| Aligner | `aligner.w1` `[5120,9216]`+bias, `aligner.w2` `[5120,5120]`+bias, bf16. View `[n_vit_h,n_vit_w,1024]`->CHW, zero-pad right/bottom to a multiple of 3, `unfold` 3x3 stride 3 (feature order: channel-major over the 3x3 window, i.e. index `c*9 + dy*3 + dx`), `w2(gelu(w1(x)))` with exact (erf) GELU. Output rows `[n_llm_h*n_llm_w, 5120]` in row-major order. Partial windows are zero padded (the padded grid is only rounded to 14, not 42). |

These weights are not in Leo's segment (docs/design.md); Leo's weight conversion must add them (dtype bf16, no FP8 scales).

## 5. Oracle and fixtures (`tools/vision_reference/`)

* `extract_vision_weights.py SNAP OUT` (stdlib; run on host-a) copies the 309 vision/aligner/`image_*`/`bias_vl`
  tensors (about 0.97 GB) byte-for-byte into a small safetensors file. Nothing is committed.
* `oracle.py plan|expand|stages` imports the snapshot's own `image_processor.py`/`vision.py` (copied from the pinned
  snapshot into a scratch dir with `inference/ encoding/ config.json tokenizer.json`), needs torch, Pillow,
  safetensors, transformers. `stages` runs the real tower on CPU: about 50 s for three small images.
* `fixtures/patches.json` (`oracle.py patches`, no weights): pixel-patch sha256/stats for upscale, downscale (1920x1080, 1080x1920), over-cap extremes (3000x100, 100x3000), 1x1, and RGBA, palette and gray PNG sources.
* `fixtures/engram.json` (`oracle.py engram`, CPU, no weights): runs the snapshot's `EngramLayout`/`NgramHashState` on the `expand.json` prompts and records the image mask, sha256 of the full mask and hash-id arrays, and the explicit mask, token and hash-id rows around each span (4 rows before, first 3 rows, last 3 rows, 5 rows after), plus a 13-token hand-built prompt with a tiny span recorded in full (positions are `range(n)`: sequential). Shows the n-gram look-back stops at span rows (pad ids after the span).
* `test_plan.py`: torch-free grid-plan check against `fixtures/plan.json`.
* Fixtures (small JSON, committed): `plan.json` (20 sizes, square/wide/tall/extreme/over-cap/tiny),
  `expand.json` (two-image chat and thinking prompts: token counts, span starts/rows, sha256 of the expanded token
  array and type array, first 24 ids), `stages.json` (three deterministic synthetic images 60x40, 112x84, 200x150:
  per stage sha256 + mean/absmean/std/min/max/first 8 values for the patches, patch embed, RoPE tables, blocks
  0/1/15/30/31, final norm, aligner output; the three delimiter embeddings; bias_vl layer list).
  Images come from `synth_image()` (integer-only generator, deterministic across machines); PNG bytes are
  reproducible from it, so no image is stored.
* Tolerances: stage hashes are exact only for the same Pillow/torch/CPU kernels; the CPU bf16 path differs in
  reduction order from MLX/Metal. Compare statistics with a relative tolerance, pixel patches and plans exactly
  (patches depend on Pillow's bicubic; a different resizer needs its own validation against `patches.sha256`).

## 6. Unknowns

1. Decoder logits through real weights are not generated here: the reference decoder needs CUDA/tilelang kernels (fp8 and
   fp4 experts). Leo's integration check is: image rows injected into Leo's own decoder vs. text-only runs of the
   same prefix, plus the masks in section 3, against the reduced model; end-to-end logits remain open.
2. Chunked prefill with spans, speculative/draft behaviour over spans (section 3).
3. Pillow version sensitivity of bicubic resize; EXIF, CMYK/16-bit inputs use PIL defaults.
4. Whether the served tokenizer's 129264 spelling stays stable across revisions (the reference trusts config, not text).
