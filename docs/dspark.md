# DSpark speculative decoding

DSpark is the checkpoint's own draft model (`mtp.0` – `mtp.2`): it proposes K tokens, one verify forward of
R = K + 1 rows checks them, and the matched prefix is kept. Leo ports the reference runtime's serving configuration,
**DSpark d5**, and d1. Both ranks draft, verify, accept and roll back identically, with no draft broadcast. This file
describes the cycle, its state, its host-side decisions, exactness, the Leo files of the draft, the verify and
rollback, the cycle driver, speculative sampling (section 11), fused sampling, adaptive depth, sampled efficiency, the
shortlist (sections 5 and 14), and the reference bundle. The tables in section 7 come from the census.

**Sources.** oMLX line numbers are those of oMLX v0.8.4 (`bc55984a`) as patched by the reference runtime, the tree the
references were recorded with (`docs/kernels.md`). Functions of the reference runtime itself are named without a
path. Abbreviations:

| short | file |
|---|---|
| `OD` | `omlx:patches/deepseek_v41/dspark.py` (draft stages) |
| `MTP` | `omlx:patches/deepseek_v41/mtp.py` (`DSparkMixin`: rollback, verify stash) |
| `LG`, `DF` | `omlx:patches/deepseek_v41/language.py`, `decode_fused.py` |
| `BG` | `omlx:patches/mlx_lm_mtp/batch_generator.py` (the singleton chain cycle) |
| `DV4` | `omlx:patches/mlx_lm_mtp/deepseek_v4_dspark.py` (`DSparkContextCache`, prompt capture) |

The reference runtime's wide decode index selection is not DSpark: it belongs to the long-context variants, which are
out of Leo's scope (`docs/design.md` §1).

## 1. The features Leo ports

The served configuration is cumulative: the replicated cycle plus every feature below. Leo builds the end state, not
each step. Measured numbers are the reference runtime's, two Macs.

| feature | what it changed | bits | measured (reference runtime) |
|---|---|---|---|
| replicated cycle | the cycle on both ranks; draft replicated, verify on oMLX's rows kernels | = plain greedy | 72.9 vs 89.8 tok/s at 128 tokens, d1 |
| TpAllSum verify sums + lazy rollback | verify sums over TpAllSum (R messages per dispatch), split head on R rows, Engram as CPU ops, no per-row copies, lazy rollback | = replicated cycle | −2.0 ms per step at d1 |
| matrix-tile verify (R ≥ 5) | R ≥ `TILE_ROWS` = 5: dense projections on oMLX's matrix tiles | differs at R ≥ 5 | −4.7 ms per step at d5 code |
| split draft head, split draft stages | draft head split by vocabulary; draft stages split as the target's layers | drafts change (split stages), output does not | −0.63 / −0.29 ms at d1 |
| small per-row work | the block's small per-row work as decode's (`small`) | = split draft stages | 18.65 → 18.30 ms at d1 |
| fused verify sums (R < 5) | both sums of each layer fused into the rows kernels, R messages per producer; R < 5 only | = small per-row work | 0.1 – 0.6 ms per step at R = 2 |
| keep rule | verify width from draft confidence (`draft_keep`, `KEEP_FIT`, `KEEP_TAU`) | widths change, output as matrix-tile verify | +14 % at 32K, +1.4 % code |
| folded draft stages | split draft's mixes, norms, hc_post and MoE on the target's decode kernels (`_folded`) | drafts change | −0.38 ms draft at K = 1 |
| prepared next block | next draft block queued before the host read (`prepare_block`) | = folded draft stages | see the split-vocabulary row |
| one-pass row GEMVs | verify's indexer `wq_b` and Engram split `wkv` rows in one weight pass (`rowgemv`) | = prepared next block | see the split-vocabulary row |
| split-vocabulary targets | verify targets from the two vocabulary halves' maxima (`project_targets`) | = one-pass row GEMVs | folded draft stages → split-vocabulary targets: 128 tokens d1 89.43 → 92.25 tok/s (plain decode 90.68), code d5 147.31 → 151.31 |
| **wide-tile verify projections** | R ≥ 5: `wq_a`/`wkv`, `wq_b` + RoPE, `wo_a` + act_quant, `wo_b` on wide tiles (`tilegemv`) | differs from split-vocabulary targets at R ≥ 5 | d5 code 148.12 → 160.84 tok/s, GSM8K 124.49 → 128.06, d1 91.01 → 91.41; R = 6 step −2.62 ms [−2.96, −2.12] |

The configuration Leo serves: depth K = 5 (d5), d1 selectable, for greedy and sampled requests alike. The reference
runtime speculated only for greedy requests (`mtp_eligible`); Leo's sampled requests speculate too, with
speculative sampling (section 11). From `[serve] dspark_batch_from` DSpark requests on (default 2), the engine runs
them in batched cycles (sections 5 and 12).

## 2. The cycle

### 2.1 Activation: prompt to first block

1. **Prefill** with prompt-tap capture: for every prompt chunk, the taps of the positions reaching into the last 128
   positions go through the ring append into a fresh ring (`MTP:298`-`307` → `DV4:154`-`200`; with the pipelined
   prefill the reference runtime's `prefill_chunks` records them inside the pipeline). The prompt's logits give
   `main_tok`.
2. **One plain decode step** of `main_tok` with tap capture (`BG:3552`-`3558`); its logits give `next_main`
   (greedy). The cache now holds the prompt and `main_tok`.
3. **Take the primed ring** (`BG:3626`-`3637`, `DV4:203`-`218`): valid only when the ring ends one position before
   the cache (`expected_target_offset == target_offset - 1`); else a fresh empty ring.
4. **First draft, after a host read** (`BG:3643`-`3649` → `BG:3158`): append `main_tok`'s tap to the ring, draft K
   tokens from anchor `next_main`. `main_tok` and `next_main` are emitted.

Invariant from here on, at the start of every cycle: the ring offset equals the target cache offset (every forwarded
committed position has its tap in the ring), and the anchor `next_main` is the token at that position, not yet
forwarded.

### 2.2 One cycle at DSpark d5 (both ranks, the same steps)

`BG._run_verify_cycle_chain` (`BG:4611`). Steps 2 – 6 build lazy graphs; the host waits at step 1 for the keep count
(K ≥ 2: until the draft has run) and at step 7 for the packet.

1. **Width (host).** With the keep rule at K ≥ 2, the drafts (prepared or drafted after the read) carry a lazy keep
   count; the host reads it and clips the drafts to `keep` (`BG:4660`-`4664`, the reference runtime's `draft_keep`).
   K = the clipped count, R = K + 1. Not on a copy cycle; at d1 there is no count and no read.
   A sampled request at K ≥ 4 gets its count from another rule and drafts 4 or 3 deep (section 5, "Drafting by survival").
2. **Verify forward** of `ids = [next_main, d1 … dK]` (`BG:4671`, `BG:4689`-`4696`), R rows through 40 layers
   (`LG:1598`-`1604` → `DF.decode_block_verify` → the reference runtime's `verify_block`). Per layer (Engram before
   layers 1 and 14):
   - Engram (one-pass row GEMVs): the block's hash and rows as CPU-stream ops (`LG:1572`-`1581`), the split `wkv`
     key rows for the R rows with the R gate payloads in one TpAllSum of R messages (`engram_split`). Leo computes the
     gates with their payloads in one dispatch before the sum and the residual in one after it, with the same bits, also
     for the joined rows of several streams (`kernels/leo/verify_engram/`, docs/kernels.md). The hash advises no page:
     each table's row op asks for its own rows, layer 1's first, so they do not wait for the advice of layer 14's.
   - Taps: before layers 37, 38, 39, `mean(h, axis = hc streams)` of the layer's input (`LG:1659`-`1664`).
   - `mix` (attn): `mix_partial_b` + `leo_verify_mix_final_parts`, the coefficients stored as [pre | post | comb]
     of every row.
   - `wq_a`/`wkv`: rows kernel `gemv_fp8_nb` (R < 5) or wide tile `gemv_pair` (R ≥ 5).
   - RoPE: one table range for the R positions (`_cos_sin_rows`); `attn_mid_nb`.
   - `wq_b` + RoPE: `wqb_rope_nb` or wide `wqb_rope`.
   - Attention: the R windows read in place from `block = [kept 128 rows | R new rows]`
     (query j attends rows j + 1 … j + 128; `WSTRIDE` = one row), `attn_scores_bq`, `attn_pv_bq`, `o_merge_bq`.
     Compressed part: block path (`_compress_index`) when `block_index_ok(start)`, else token by token with the
     one-token compressor/indexer folds (`_token_parts`); the indexer's `wq_b` for all R rows in one pass (one-pass
     row GEMVs). A window still filling (start < 128) takes oMLX's per-token path (`DF:777`).
     Leo runs a kv-source layer's compressor and index keys on the block in both paths, with the same bits
     (`kernels/leo/verify_source/`, docs/kernels.md); token by token is then only the selection.
   - `wo_a` + act_quant: `woa_nb` or wide `woa`.
   - R < 5 (fused verify sums): `produce_attn_rows` (`wo_b`, R messages) → `consume_attn_rows`
     (`mix_partial_b` consumer) → `mix_final` (ffn) → `produce_moe_rows` (MoE, `_DOWN_S_NB` producer) →
     `consume_moe_rows` (`hc_post_b`).
   - R ≥ 5: wide `wo_b` → `sum_ranks` (TpAllSum, R messages) → `mix` (ffn, POST) →
     `fused_decode_moe_nb(mma=True)` → `sum_ranks` → `hc_post_nb`.
   - Leo's single-stream verify has no fused form: at every R each layer launches two TpAllSum dispatches of R messages,
     `wo_b` → sum → `mix_partial_b` (ffn, POST) and the MoE's down (or the grouped path's combine) → sum → `hc_post_b`.
     The Engram layers 1 and 14 add one for the gate payloads. Only plain decode fuses the layers' sums into its kernels.
   - `async_eval(h, pre)` after every verify layer (`LG:1695`-`1698`); slot 0 = start + R (`LG:1699`).
3. **Head** (`LG._stage_output`): `norm(hc_pre(h, pre))`, this rank's vocabulary half on the R rows, kept for the
   split-vocabulary targets, and one JACCL `all_gather` of [R, V/2] joined in rank order. The gathered rows only feed
   the log-probabilities `rows − logsumexp(rows)` (`BG:4718`) and the fallback.
4. **Targets (split-vocabulary)** (`BG:4763`): each rank packs (max, first index of it, largest value
   before it) of its half of every row, logit biases added per half, as bytes in one TpAllSum message; both ranks
   decode the same targets [R] and an `exact` flag. The payload sum is queued before the gather.
5. **Accept in-graph** (`BG:4765`-`4769`): `m = cumprod(targets[:K] == drafts).sum()`; packet =
   `[m, targets (R), drafts (K), exact]` int32.
6. **Next draft queued (prepared next block)** (`BG:4780`-`4790` → `BG:3119`-`3155`), from the in-graph
   m and anchor `targets[m]`, when the ring can take it (section 5):
   - committed rows: `main_proj` → `main_norm` → each stage's `append_context` on the verify's R tap rows, once per
     row class of 1 … R rows, the class of m + 1 picked on the GPU (`committed_rows`);
   - merged into each stage's full 128-slot ring at physical slot `position % 128` where the row index ≤ m
     (`merge_rows`);
   - the draft block's RoPE rows (positions offset + 1 + m + j) gathered by m (`draft_rope`);
   - the draft (section 2.4) and, for a greedy cycle with no processors or only logit biases, the sampling loop and
     the keep count (`sample_drafts`).
   The packet is committed first (`async_eval`), then the block (`BG:3152`-`3154`).
7. **One host read** of the packet (`BG:4795`). If `exact` is 0 (a near tie, NaN or inf: 0 of 7 330 d1 and 1 149 d5
   cycles), both ranks take `argmax` of the gathered log-probability rows, recompute m and drop the
   prepared block (`BG:4796`-`4803`).
8. **Clamps (host)** lower m (`BG:4881`-`4918`, section 5). Emit `d1 … dm` and `emit_last` = `targets[m]` (after a
   clamp: `drafts[m]`, which equals `targets[m]` there) (`BG:5049`-`5054`). `mtp_cycle`: transport check and the
   (K, m) record (`BG:4927`).
9. **Rollback** to m (section 4) (`BG:5068`-`5078`): nothing when m = K (`_clear_rollback`), else
   `mtp_partial_rollback`, left lazy.
10. **Next draft** (`BG:4979`-`5044`): adopt the prepared block when the final m equals the in-graph m, no context
    copy was proposed and its depth matches (`BG:5029`, `BG:3194`-`3212`); else run the
    draft after the read on `taps[:, :m + 1]` (`BG:3202`-`3207`, `MTP:89`-`94`). `next_main = emit_last`.

The d1 draft and verify cannot overlap: the draft needs the verify's taps and m. Only the ring keys of the committed rows
need the taps alone. **For one sampled stream Leo makes them inside the verify, while the head's `all_gather` runs**
(`verify::Beside`, `head::gather_beside`): in one evaluation the GPU gets the head's half and its hand-over to the CPU, then
`committed_keys` of all R tap rows, then the wait for the gathered rows and the sampler. The packet reaches the host later by
what the keys take longer than the gather; the draft behind it is shorter by all of them (docs/design.md section 6, "One
sampled stream: the next draft's keys beside the gather"). Every host decision still follows the read. No keys are made where
step 6 prepares nothing: in a context copy's cycle and while the rings fill. Greedy cycles, a joined request's first cycle (one
row) and calls of several streams make them in the draft, as before.

### 2.3 d1 and d5

| | d1 | d5 |
|---|---|---|
| drafts K, verify rows R | 1, 2 | 1 … 5 (keep-rule width), 2 … 6 |
| keep count, its host read | none | lazy count from the drafts' top log-probs, read at step 1 |
| verify projections | rows kernels | rows kernels for R < 5, wide tiles for R ≥ 5; Leo's sampled verify takes the tiles from R = 3, a batched verify of 9 to 32 rows the tensor unit, as for Engram's, the index queries, the MoE's shared expert and the head (section 12) |
| verify sums, reference runtime | fused into the rows kernels, R messages per producer (fused verify sums) | fused for R < 5; for R ≥ 5 separate TpAllSum dispatches of R messages (`sum_ranks`) |
| verify sums, Leo | separate TpAllSum dispatches of R messages | the same, at every R |
| committed-row classes (prepared next block) | {1, 2} | R = 2…5: {1, R}; R = 6: {1, 5, 6} |
| bits vs plain greedy | identical | identical while every block has R ≤ 4 |

The reference runtime's fused-or-not choice depends on R, not on the depth: it fuses when the fused verify sums are on
and `tiles = R >= TILE_ROWS` is false, so the fused branch runs only without tiles. In Leo, R switches the projections'
and the shared expert's kernels (greedy at 5 rows, sampled at 3) and the routed experts' (grouped from 3 rows in both;
section 5), and never the form of the sums.

### 2.4 The draft step (split draft stages + folded draft stages + split draft head)

`OD.proposal_forward` (`OD:228`-`257`), with the reference runtime's split draft swapped in for the stages:

- Input: `ids = [anchor, noise × (K − 1)]`, noise = `dspark_noise_token_id` (128799); `h` = embedding repeated to
  `hc_mult` streams, `pre` one-hot on stream 0 (`OD:236`-`254`).
- Three stages (`DSparkBlock`, `OD:126`-`159`; uncompressed local attention, no Engram, MoE with
  `dspark_n_routed_experts` 128, top `dspark_num_experts_per_tok` 3). Per stage:
  `DF.mix_nb` (attn) → split `DSparkAttention` (`OD:46`-`99`: `wq_a`, `q_norm`, `wq_b`, RoPE; the block's own kv
  `act_quant(rope(kv_norm(wkv(x))))`; fp32 SDPA with sinks over `[ring (128) | block kv (K)]`, non-causal; inverse
  RoPE; act_quant per output group; `wo_a` einsum; `wo_b`) → TpAllSum (K messages) → `DF.mix_nb` (ffn) →
  `fused_decode_moe_nb(mma=False)` → TpAllSum → `DF.hc_post_nb`. Six sums per draft pass.
- Split (split draft stages): query heads, sink, output groups, `wo_b` columns, routed and shared expert
  neurons. Replicated: `wq_a`, `wkv` and its norms (so the rings), the hc mixes, the MoE gate, `main_proj` /
  `main_norm`, the last stage's norm and Markov head.
- Head: `hc_pre`, the last stage's norm, the target's head split by vocabulary, one JACCL `all_gather` of [K, V/2]
  (`draft_logits`).
- Sampling loop (`BG:3232`-`3257`, or `sample_drafts` in the prepared block): for j < K, bias = Markov head of the
  previous token (`OD:102`-`113`, rank-256 embedding and its own full `[V, 256]` head), `logits[j] + bias`,
  processors, log-probs, argmax; then `draft_keep`. The reference runtime's cycle does not use the confidence head
  (`OD:116`-`123`, only `OD.forward_spec` does); Leo's does for sampled requests (section 5, "Drafting by survival").
- Ring append (`MTP:83`-`87`, `OD:21`-`28`): `main_norm(main_proj(taps))` [n, dim], then per stage
  `act_quant(rope(kv_norm(wkv(x)), positions))` appended to its ring.

Not folded in the folded draft stages (MLX ops in the reference runtime): the draft attention, the ring append and
the head + Markov loop. Leo runs one stream's draft on fused kernels with the bits of those calls (`kernels/leo/draft_stage/`,
and at depth 1 decode's two mix folds): the steps around MLX's products in the attention, `wo_a` with its act-quant, from
two rows `wq_a` and `wkv` in one call, the committed rows' main norm, the first residual, the last norm and the Markov
head, and for every verify the three taps in one call and the final norm (docs/kernels.md, "Draft of one stream"; what it
saves: docs/design.md section 6). Drafts of several streams keep the separate calls.

Projections: every draft MXFP8 projection (`main_proj`, the stages' `wq_a`, `wkv`, `wq_b`, `wo_b`) goes through oMLX's
`mxfp8_gemv` (`omlx:patches/deepseek_v41/gemv.py:185`-`199`): one row on `v41_mxfp8_gemv_one_row` when N % 8 = 0,
N ≤ 8192 and K ≥ 4096, 4 or 5 rows on `v41_mxfp8_gemv_rows`; every other shape is MLX's `QuantizedMatmul`: one row of
the stages' `wq_b` (N = 16 384: every d1 draft) and `main_proj` / `wkv` of 2, 3 or 6 committed rows (the ring append
after the read, and `committed_rows`' classes at R = 2, 3 and 6). One stream's `wq_a` and `wkv` run on kernels with these
calls' bits instead: decode's fold at one row, `leo_draft_pair` at 2 to 5.

**Several streams in one pass** (`dspark/draft/batch.rs`). `Draft::prepare_batch` / `draft_batch` draft B streams
(ragged depths, greedy and sampled picks mixed) in one pass over the N = Σ depth_i rows of their blocks.
`prepare_with` / `draft_with` are this pass with one stream, which has the bits of the single-stream calls, on the kernels
of docs/kernels.md, "Draft of one stream" (the table's "one stream" column names the calls whose bits are kept), so B = 1
is bit for bit the single-stream draft (QET, served == bench). With two or more streams the pass also merges ops
whose sums round differently with the rows beside them: the same formula and precision, only the rounding of the
sums changes, as batched decode allows (docs/design.md section 5). A stream's block at B >= 2 is therefore its
single-stream block up to that rounding, and depends on its companions at that level; both ranks stay bit-identical
(the same calls on the same rows). Per pass: 6 `sum_partial`s of [N, dim] and one `all_gather` of [1, N · V/2],
whatever B is. How each op runs:

| op | one stream | several streams | bits of a stream's rows |
|---|---|---|---|
| embedding, `mix_nb`, `hc_post`, RoPE, fp8 act-quant, the norms (`rms`, `final_norm`) | its rows | all N rows, one call | the single-stream bits (per row or elementwise) |
| MoE (`fused_decode_moe_nb(mma=False)`) | the rows kernels; at 3 to 5 rows as for several | from 3 rows in all the expert-grouped MoE with the shared expert on the rows kernels' arithmetic (`MoePath::GroupedRows`, `kernels::moe_grouped`) | the single-stream bits (each row bitwise the rows kernels') |
| head, up to 8 rows; Markov head | `v41_bf16_head_fp32_output`, one call | more rows than one block holds: `leo_head_rows` (2 weight rows per lane group), calls of ≤ 20 rows | the single-stream bits (the census reduction order per row) |
| head, 9 to 40 rows | – | one product on the tensor unit (docs/kernels.md, "The head on the tensor unit"); as the line above where the launch did not qualify | rounding-only; a row's logits still depend on no other row |
| sampling loop | per draft position | step j: the streams deeper than j, one Markov call; `logsumexp` / `argmax` / `max` and `sample_rows_params` on their rows | the single-stream bits given the same logits (per-row reductions and sampler rows) |
| MXFP8 projections (`wq_a`, `wq_b`, `wkv`, `wo_b`) | `Mxfp8Gemv::project` (oMLX's `mxfp8_gemv` choice); `wq_a` and `wkv` together in one kernel (decode's fold at depth 1, else `leo_draft_pair`), bit for bit | one MLX `quantized_matmul` of all N rows | rounding-only |
| fp32 SDPA with sinks | one call | one call per set of streams of equal depth and key count | rounding-only |
| `wo_a` einsum | one call, with its act-quant on an MXFP8 copy of the weights (`leo_draft_woa` at depth 1, else `leo_draft_woa_rows`), bit for bit | one call of all N rows | rounding-only |
| committed keys (`main_proj`, `wkv`) | prepared, greedy: one projection per row class (bit parity with the reference runtime); prepared, sampled: the R tap rows; after the read: the m + 1 committed rows | every stream's whole taps (after the read its committed ones; no row classes) in one `quantized_matmul` per projection | rounding-only |

The rounding-only merges against the per-stream calls, on random inputs at the draft's shapes (one Mac, 2026-12-05,
`kernels::dspark_draft::tests::merged_ops_round_only`, 6 streams of 5 rows): relative L2 2e-8 to 3e-5 for the
projections (`main_proj`, `wq_a`, `wkv`, `wq_b`, `wo_b`: 2 to 65 bf16 outputs of 15 360 to 491 520 differ by a
last bit), 6e-6 for the SDPA, 8e-5 for the `wo_a` einsum. Through the pass the draft's fp8 act-quant turns such a
last-bit difference into a bucket step of that element and a moved MoE route (top 3 of 128) into another expert, so a
stream's gap grows over the three stages: on the test draft with random taps and target embedding
(`batch::tests::prepare_batch_matches_prepare_with`, `draft_batch_matches_draft_with`), relative L2 of h at most
0.03 after the first stage and up to 0.5 after the third and in the logits, prepared ring keys ≤ 1e-3, and 145 of 150
greedy drafts equal (the real model's gap on real text is in the two-Mac table below). Sampled drafts stay
distributed as the q their block reports, which the accept rule reads, so speculative sampling stays lossless
(section 11; `batch::tests::batched_sampled_drafts_follow_q`).

One Mac, 2026-12-05, the test draft (rank 1's split, half head, identity sums: no transport), prepared d5 greedy
R = 6, build + eval, best of 5 (`batched_draft_timing`), serial / batched in ms:

| B | serial | batched, the pass before | bit-equal pieces (grouped MoE, `leo_head_rows`) | with the merges |
|---|---|---|---|---|
| 1 | 4.3 | 4.4 | 4.4 | 4.3 |
| 2 | 7.2 | 5.1 | 5.0 | 4.1 |
| 3 | 10.3 | – | 6.0 | 4.9 |
| 4 | 14.2 | 8.1 | 7.1 | 5.7 |
| 6 | 20.7 | 11.5 | 9.8 | 7.3 |
| 8 | 28.4 | – | 11.9 | 8.7 |

Where the batched B = 6 pass goes (same setup, `batched_draft_breakdown`: each piece alone on the pass's own inputs,
ten copies per evaluation; the pass before in brackets): MoE, 3 stages, 30 rows 1.76 ms (rows kernels 2.49); head,
two calls of 15 rows on `leo_head_rows` 1.82 (census kernel 2.72); attention 1.26 (2.22), of which projections 0.41
(1.12), SDPA 0.34 (0.65), `wo_a` 0.07 (0.38); committed keys and merge 0.53 (2.05), of which `main_proj` 0.22
(classes per stream 1.47); mixes and `hc_post` 0.21; sampling loop 0.65 (Markov 0.21); graph build 0.28 (0.54); the
whole pass 7.29 (11.6). Each merge alone, B = 6 (whole pass, from 9.80 with the bit-equal pieces): projections and
committed keys on `quantized_matmul` 7.95, committed keys from whole taps 8.52, SDPA 9.45, `wo_a` 9.56, all four
7.28. The MoE's 90 routes per stage met 28, 34 and 31 distinct experts (random taps): about 290 MB of routed weights
per stage at 0.59 ms, about 500 GB/s; the head is bound by its fp32 dot products in the census order (one weight pass
of 662 MB takes 0.67 ms at 5 rows; kernels/leo/draft_head/PROVENANCE.md).

How the merges are validated. `bench --nll-batch` does not apply: it teacher-forces the target in batched decode or
batched verify blocks and never runs the draft, and a draft never reaches the emitted tokens (greedy output is the
target's argmax; sampled output follows the accept rule against the target's p). What the merges can change is which
drafts are proposed, and so how many are accepted, and for sampled requests the q the accept rule reads. Acceptance
was not measured end to end (batched serving against solo).

Test assertions (check.sh unless marked):
- `kernels::dspark_draft::tests::merged_ops_round_only`: each merged op against its per-stream call, relative L2
  < 1e-2 and fewer than half the values differing.
- `batch::tests::prepare_batch_matches_prepare_with`, `draft_batch_matches_draft_with` (test draft): one stream bit
  for bit; several streams against their single-stream passes with the first stage's h and pre and the prepared or
  appended ring keys within relative L2 0.05, the later stages and the logits within 1.0, and at least 75 % of the
  greedy drafts equal.
- `batch::tests::batched_sampled_drafts_follow_q`: each sampled draft of a merged pass distributed as the q its block
  reports (chi-square p ≥ 1e-3; the control must give p < 1e-3), q_0 the same in every pass and within relative L2
  1.0 of the single-stream q_0.
- `dspark::tests::sampled_distribution_batched_trimmed` (check-long): batched sampled cycles emit plain
  sampling's distribution (section 11).

Observed values, not gates: the merged ops' relative L2 2e-8 to 8e-5 (one Mac); on the test draft at most 0.03 after
the first stage, up to 0.5 in the logits, ring keys ≤ 1e-3, 145 of 150 greedy drafts equal; on the real model on real
text (`probe draft`'s `vs_serial`, recorded but not asserted; the two-Mac table below) draft logits relative L2 at most
0.088 and greedy drafts 97-100 % equal. B = 1 is bit for bit the single-stream draft (asserted).

Measured, not adopted:
- `leo_head_rows` with 4 or 8 weight rows per lane group, one call of 30 or 40 rows, and the two halves of a
  simdgroup splitting the queries over the same rows: slower at every size (draft_head PROVENANCE.md).
- Split-vocabulary picks (each rank's argmax / logsumexp over its half before the gather): the picks need the
  gathered rows anyway for the Markov bias and the sampled q, and the split would add a collective per draft
  position (about 0.19 ms each on two Macs: the pass's 7 collectives cost 1.32 ms) to save part of a 0.65 ms loop;
  not built.
- The shared expert of the grouped MoE in columns of 4 to 16 rows, or one column of all rows (the census shape):
  0.60-0.64 and 0.80 ms against 0.58 with columns of 2 (30 rows).

Two Macs, 2026-12-05 (host-a and host-b, TP, attached to the resident segment, no throttle; `probe draft --streams
1,...,8 --depths 5 --ctx 512 --reps 30 --warmup 3`, serial and batched interleaved in each repetition). Main's build
(the pass before: A) and this one (B) installed side by side and run A/B/A in one `leoctl acquire`; rank 0's wall
p50 in ms, rank 1 within 0.05 ms; the serial passes of all three runs within 0.4 ms of each other:

| B (depth 5) | greedy prepared: serial | batched A1 / B / A2 | greedy after-read: batched A1 / B / A2 | sampled prepared: batched A1 / B / A2 | sampled after-read: batched A1 / B / A2 |
|---|---|---|---|---|---|
| 1 | 4.41 | 4.44 / 4.41 / 4.47 | 4.21 / 4.08 / 4.21 | 4.64 / 4.62 / 4.66 | 4.74 / 4.63 / 4.78 |
| 2 | 7.54 | 5.47 / 4.43 / 5.34 | 4.98 / 4.28 / 4.85 | 5.45 / 4.92 / 5.31 | 5.35 / 4.77 / 5.39 |
| 3 | 10.63 | 7.38 / 5.06 / 7.33 | 6.81 / 5.10 / 6.63 | 7.43 / 5.64 / 7.23 | 7.15 / 5.54 / 7.19 |
| 4 | 14.79 | 8.78 / 6.06 / 8.84 | 7.77 / 5.97 / 7.75 | 8.31 / 6.53 / 8.50 | 8.31 / 6.59 / 8.36 |
| 5 | 19.02 | 11.63 / 7.13 / 11.47 | 10.44 / 7.03 / 10.44 | 11.00 / 7.74 / 11.12 | 10.94 / 7.58 / 10.94 |
| 6 | 23.35 | 12.35 / 8.05 / 12.49 | 11.23 / 7.84 / 11.32 | 12.09 / 8.45 / 11.90 | 11.80 / 8.19 / 11.93 |
| 7 | 27.35 | 16.06 / 8.77 / 15.92 | 14.61 / 8.56 / 14.78 | 15.40 / 9.44 / 15.23 | 15.34 / 9.07 / 15.10 |
| 8 | 32.37 | 16.50 / 9.52 / 16.33 | 14.86 / 9.41 / 14.84 | 15.59 / 10.15 / 15.53 | 15.51 / 9.94 / 15.38 |

- Spread (B, p10-p90 of the batched pass): 0.1-0.2 ms at every B (B = 6 greedy prepared 7.93-8.15).
- Ragged depths at B = 6, prepared, batched A1 / B / A2: 5,5,1,5,1,5 greedy 10.28 / 6.88 / 10.26, sampled
  9.67 / 7.34 / 9.74; 1,2,3,4,5,3 (A1 / B only) greedy 9.03 / 6.16, sampled 8.73 / 6.54.
- Collectives (TP − Identity, B's batched pass, prepared): 0.28 ms at B = 1, 0.98 at B = 6 and 1.33 at B = 8 greedy
  (sampled 0.31, 1.01, 1.41). Graph build: 0.20 ms at B = 1, 0.34 at B = 6, 0.40 at B = 8.
- B = 1: `out_digest` equal serial / batched in every run, and equal across the three runs (the same calls); every
  serial pass's digest equal across the three runs; both ranks equal in every case.
- B >= 2 against serial (`vs_serial`, the real model on real text): draft logits relative L2 at most 0.032 (B = 2) to
  0.088 (B >= 5), mean 0.030 to 0.049 over the streams; greedy drafts equal 10 of 10 (B = 2), 29 of 30 (B = 6),
  39 of 40 (B = 8), 22 of 22 and 17 of 18 in the ragged cases. Sampled drafts are redrawn from the moved q (from 13
  of 15 at B = 3 to 20 of 40 at B = 8 equal) and stay distributed as their q (section 11).
- Distinct routed experts per stage on real text (routes in brackets): B = 1 7, 9, 6 (15); B = 6 27, 20, 11 (90).
- The draft of a B = 6 d5 cycle thus costs 8.1 ms (greedy) and 8.5 ms (sampled), measured, against 12.4 and 12.0
  before and 23 to 26 serial; 6.2 to 8.5 ms with the after-read and ragged cases. The 5 ms budget of 80 tok/s x 6 is
  not met. What the B = 6 pass spends (one Mac, the breakdown above, plus the collectives): head 1.8 ms, MoE 1.8,
  attention 1.3, collectives 1.0, sampling loop 0.65, committed keys 0.5, mixes 0.2, graph build 0.3. The head
  (fp32 dot products in the census order) and the MoE (about 500 GB/s on the routed weights) are near their kernels'
  limits; going further would need the head on the matrix units (rounding-only, not built: an estimated 1 ms less)
  and fewer distinct experts per pass.

## 3. State

| state | per | content | after a cycle with m accepted of K | source |
|---|---|---|---|---|
| target cache slot 0 | layer | offset | before + m + 1 | `MTP:230` |
| slot 1 (window KV) | layer | last 128 packed rows | rows `[max(0, e − 128), e)` of the verify's window block, e = min(before, 128) + m + 1 | `MTP:216`-`219` |
| slots 2, 3 (compressed KV, index keys) | kv-source layer | packed fp4 rows | truncated to (before + m + 1) // ratio rows | `MTP:220`-`223` |
| slots 4, 5 (compressor pending kv, gate) | kv-source layer, ratio > 1 | pending projections | `kv[:, cutoff:p]`, p = before % ratio + m + 1, cutoff = p // ratio · ratio, of the verify state's rows | `MTP:224`-`229` |
| slot 6 (Engram history) | layer 0 | hash history | re-hashed over `ids[:m + 1]` from the pre-verify history | `MTP:209`-`211`, `MTP:231`-`232` |
| verify stash | request | `(ids, slot snapshots, before, per-layer {window, compressor})` | consumed by the rollback; dropped when m = K | `MTP:264`-`292`, `BG:2320` |
| draft rings | stage × 3 | `DSparkContextCache`: keys [1, 1, ≤ 128, D], offset; full ring in physical order `position % 128` | + the m + 1 committed rows' taps; never rolled back | `DV4:47`-`112` |
| prepared block | request | logits, new ring keys, ring offset, sampled drafts, keep | adopted (rings ← keys, offset += m + 1) or dropped | the reference runtime's `prepare_block` |
| cycle | request | `next_main`, drafts, draft log-probs, keep | `next_main = emit_last` | `BG:5043` |

Candidate blocks and selected ids live in the per-step `shared` dict; nothing is kept. The table is the reference
runtime's, with the stash and the prepared block added.

### Prefix-cache hits

A prefix-cache hit (docs/design.md section 1, item 8) restores the **global target caches only**: slots 2 and 3
(compressed global KV and index keys) of KV-source layers at a hit point `P`, any multiple of the 128-token prefix
unit (on the 4096 grid or not). SWA windows (slot 1),
compressor pending slots (4–5), Engram history (slot 6), and the draft rings are not stored.

**SWA Bounded Replay:** for a hit at `P`, the engine replays the trailing 128 cached tokens `[P - 128, P)`
before any uncached suffix, on the absolute chunk grid. `P` and the grid are multiples of 128, so the window never
crosses a grid line; the suffix's first chunk runs to the next grid line, so it can be short when `P` is just below
one (under 32 rows it takes the MoE's other path: rounding only, exactly as for a co-arriving tail below). A replay query at position `i` sees
SWA positions `[max(P - 128, i - 127), i]` and only causal global keys. Replay rebuilds the SWA windows and
mapped Engram history, without overwriting restored global rows. DSpark primes its rings from the resulting
replay and suffix taps covering the prompt tail (only replay taps on a full-context hit, which now ends at most 127
tokens before the context's end), then activates as
usual on the last prompt token. This is the model report's prefix-hit policy, not a cold-prefill equality
guarantee; rank 0 and rank 1 still agree bit for bit. A planned hit never shares a batched prefill pass. With
no planned hit, taps from a co-arriving tail under 32 rows can round differently if batching changes its MoE
path (docs/design.md, "Batched prefill"). The first decode tick consumes the recorded taps as usual.

## 4. Accept rule and rollback

- **Targets.** oMLX's greedy target of a row is `argmax(rows − logsumexp(rows))` in fp32, the first index on ties
  (`BG:1755`-`1759`). The split-vocabulary targets reproduce it from the halves' maxima: the larger max wins, rank 0's
  on equal maxima. It is exact when the max is finite, no half holds a NaN, and max − (largest logit before the
  target) > EPS = 2^-20: within 16 of the logsumexp fp32 values are ≤ 2^-20 apart, so no earlier, smaller logit can
  round onto the target's log-probability.
- **Accepted count.** `m = Σ cumprod(targets[j] == drafts[j]), j < K` (`BG:4765`-`4766`). The emitted tokens are
  `drafts[:m]` and `targets[m]`: m + 1 per cycle.
- **Rollback by m** (`MTP:191`-`239`), per layer, from the stash: the slices of section 3, then `advance(m + 1)`.
  m = K: nothing to undo (`BG:5070`-`5071`). With the lazy rollback the next forward evaluates it (`MTP:235`-`238`,
  `lazy_rollback`). Rollback leaves the bytes the plain decode of the m + 1 tokens would leave where the verify rows
  are bit-identical to decode (R ≤ 4).
- **Draft ring commit.** Only committed positions enter the ring, so it needs no rollback: the prepared block's merged
  keys are adopted with offset + m + 1, or the m + 1 rows are appended after the read (`DV4:47`-`57`).

## 5. Host-side decisions

Decisions Leo makes in Rust on the host, the same on both ranks (as audited for the reference runtime).

- **Eligibility:** the reference runtime speculates only for one greedy request (`mtp_eligible`). Leo
  speculates for every request in the `d<K>` modes, greedy (sections 2 and 4) or sampled (`temperature` > 0, thinking
  mode included: section 11); `--decode plain` never does. The engine runs DSpark requests one cycle at a time
  (docs/design.md section 4, "Several requests in flight"), each cycle on one sequence, below `[serve]
  dspark_batch_from` DSpark requests (default 2); from it on, they share one batched cycle per tick
  (`Cycle::step_batch`, section 12; docs/design.md section 4, "Batched DSpark"); a request still starting joins at
  once (`Cycle::join`: its first cycle verifies its last prompt token as one row of the call and emits `main_tok`; no
  activation decodes, no cycle alone). A sampled request at K ≥ 4 drafts by survival, 4 or 3 deep; for the others at
  K ≥ 2, adaptive depth moves between K and 1. Neither parks or switches to plain. Both rules are deterministic functions
  of replicated values and send no control message (below).
- **Drafting by survival (`dspark::survival`):** a sampled request at K ≥ 4 verifies the leading rows of its blocks that
  are likely enough to be accepted. Its blocks are 4 deep when a call of one stream drafts them, the first one of a
  request that starts alone included, and 3 deep when a call of two to eight does. Greedy requests and K < 4 keep the
  adaptive depth and the keep rule below.
  - **Estimate:** draft j is accepted, once those before it were, with probability π_j = σ(c0 + c1 f + c2 max(f, 0) +
    c3 [j = 2] + c4 [j ≥ 3] + c5 h). f = lp − ln(1 − e^lp) of the row's top log-probability (lp ≤ −1e-6), clipped to
    −4 … 12; h is the checkpoint's confidence head (`mtp.2.confidence_head.proj.weight`, 10,752 bytes per Mac, required
    at load), clipped to −8 … 12. The values are in `survival::ESTIMATE`.
  - **Width:** row 1 always; row j while π_1 ⋯ π_j ≥ τ_j, up to the *first* row that fails.
    - **Drafted alone:** τ = 0.51, 0.265, 0.3025 for rows 2, 3, 4.
    - **Drafted by a call of B ≥ 2 streams:** τ = min(0.1 + 0.08 · B, 0.6) for rows 2 and 3: 0.26, 0.34, 0.42, 0.50,
      0.58 and, at 7 and 8, 0.60. A row is worth its time while its survival exceeds that time multiplied by the call's
      tokens per ms, which grow with the streams. B counts every stream of the call: also a greedy one, or one that only
      emits its activation's tokens.
  - **Exactness:** row j's estimate depends only on the drafts before it, and its threshold on B, which is known before
    the block is drafted; so the emitted tokens keep the target's distribution. Counting the passing rows would break
    that when the thresholds differ: row 3 can pass its lower threshold behind a failed row 2, and then draft 2 itself
    has decided whether row 2 is verified. So would a threshold priced by the call's own estimates or outcomes
    (`survival::tests::distribution`). The 32-row cap (section 12) never takes one of a stream's first three drafts:
    eight streams with three each fit, and it takes the rows beyond from the widest blocks first.
  - **In the graph:** two dispatches behind the last draw (`leo_draft_confidence`, `leo_draft_width`; docs/kernels.md).
    The host reads the width with the confidences, as before: no further read and no exchange. A server builds both at
    load with the other decode pipelines (docs/kernels.md, "Pipelines built at load").
  - **When streams join or leave,** the rule travels with the block: the call that drafts it fixes its depth and its
    thresholds, and it is verified by them in a call of any size; each call then drafts by its own rule. The adaptive
    depth does not see the cycles of these blocks. A context copy is as long as the call's blocks are deep, 4 tokens or
    3, and is verified whole.
  - **Served, several streams:** +2.35 % speed over the adaptive depth and the keep rule before it (95 % interval +1.64 to
    +3.07; the average of eight cells of two to eight streams, two Macs, 2026-12-25). By cell +0.7 to +5.8 %, most at
    two streams. **At eight short streams no gain is shown:** +0.7 % with thinking (−0.5 to 2.0) and +1.1 % without (−0.5 to
    2.7). The p95 gap between tokens is shorter in seven cells and 2.3 ms longer at eight streams of 16K tokens. Three and
    five streams were not measured; they follow the rule because the counts beside them gain. Table and method:
    docs/ops.md, "Several requests: drafting by survival".
  - **Served, one stream:** +4.2 % tok/s over the rule before (95 % interval 1.4 to 7.1; geometric mean of the ratios of
    22 pairs of requests of 640 tokens; two Macs, 2026-12-24, one stream, thinking on, T 1.0, top_p 0.95). **Prose shows
    no gain:** −1.6 % (−5.8 to 2.7) over its seven pairs. The interval excludes 0, but it does not show that the true
    gain is at least 1.5 %. 2.17 tokens per cycle against 1.85. The gaps between streamed pieces of text are longer at
    p95 (25.3 ms against 22.6) and shorter at p99 (27.1 against 28.1). Method and kinds of text: docs/ops.md, "One
    request alone: drafting by survival".
  - **The one-stream rule was chosen** on 2026-12-24 (same setting) by replaying policies over recorded requests (`probe
    spec-policy`, `tools/spec-policy-replay.py`; docs/ops.md): fitted on 12 prompts, then scored once on 24 others.
    **Projected** there: +3.7 % tok/s (95 % interval +2.7 to +4.6), 2.22 tokens per cycle against 1.90, inter-token gaps
    p95 / p99 26.2 / 27.5 ms against 22.9 / 28.5. At the costs of the served comparison's own cycles the same training
    would pick τ = 0.515, 0.2725, 0.270; the thresholds in use give up nothing measurable against those.
  - **The head alone was as good on those 24 prompts:** π_j = σ(h) with nothing fitted and thresholds 0.445, 0.225,
    0.2575 also gives +3.7 % (+2.8 to +4.7). The fitted form was the choice made before they were opened. Without the
    head +3.1 %, at depth 3 +2.4 %, the adaptive depth with new costs and `KEEP_TAU` lowered to 0.22 +1.8 % (all
    projected).
  - **At top_p 1** the one-stream rule was replayed on training prompts only (section 14.4). **Not measured:** other
    sampling settings, and groups at 64K tokens of context. They use the same constants, which may cost speed but not
    exactness. So do the blocks of depth 3: the estimate was fitted to blocks of depth 4.
- **Shortlist (`dspark::shortlist`):** a block that a call of one stream drafts by survival (above), at T ≤ 1, any top_p
  and without logit biases, is drawn from at most 320 tokens per row instead of the whole vocabulary. Every other block
  takes the path it had and keeps its bits, also every block that a call of several streams drafts, even when only one of
  them drafts in a pass.
  - **Head:** the draft's head scores the 49,152 ids at the front of a fixed order (control tokens, then the most frequent
    tokens of code and English text; `shortlist/README.md` has the sources), or the whole vocabulary when 3 or more of the
    last 64 known tokens are outside that list. Known are the committed tokens when the block is encoded: the prompt and
    what earlier cycles emitted, not what the block's own cycle emits. Both ranks know the same.
  - **Entries of a row:** the 256 best of 64 × 16 candidates (the scored positions are dealt to 64 chunks in runs of 32),
    ranked by the exact logit plus the *mean Markov bias*, the head's bias averaged over previous tokens by their
    frequency; and the 64 *successors* with the largest Markov bias behind the token before the row, as far as the head
    scored them.
  - **Draws:** the four rows' exact Markov biases, top log-probabilities, nuclei (top_p of the entries' own mass; at
    top_p 1 every entry) and draws run in one dispatch. Head, two for the picks, draws: four dispatches (docs/kernels.md),
    then the width's two.
  - **Exactness:** row j's entries depend on row j's logits, on fixed tables and on the drafts before it, never on draft j.
    The verify accepts and resamples with the same q_j, zero outside the entries, over the whole vocabulary. So the
    emitted tokens keep the target's distribution whatever the lists hold (`shortlist::tests::distribution`); a poor list
    costs accepted drafts only. The same seed gives other tokens than without the list.
  - **When streams join or leave,** the block carries its own q, as it carries its rule, through joins, leaves, trims and
    drops. A request that is alone again drafts from the list again; the tokens it emitted beside others count among its
    last 64.
  - **Tables:** the successors u32 [V, 64], the mean bias and the places of the list, computed at load from the
    checkpoint: 1.7 s of a start, 35 MB kept per Mac and 266 MB more while they are built (two Macs, resident weights,
    2026-12-24). The ranks compare a digest of them before they serve; a difference fails the load. A checkpoint with
    another vocabulary size has no list, on both ranks. Each Mac reads rows of the whole head, not only of its half: from
    the resident segment without a copy. A rank that loads files instead keeps the whole head, 1.3 GB, beside its half.
  - **At a model change** the order must be rebuilt if the tokenizer changes; a forgotten rebuild costs accepted drafts,
    never a wrong text (steps: `crates/leo-model/src/dspark/shortlist/README.md`, "At a model change").
  - **Served:** +2.8 % tok/s over the whole vocabulary (95 % interval 1.4 to 4.3; geometric mean of the ratios of 40 pairs
    of requests of 640 tokens; two Macs, 2026-12-24, one stream, thinking on, T 1.0, top_p 0.95). At top_p 1 the gain is
    projected, +3.1 %. How it was measured and chosen: section 14.
  - **Not measured:** T < 1, and top_p other than 0.95 and 1, which take the list, too.
- **Adaptive depth** (greedy requests and sampled ones at K < 4)**:** at depth K, after `WINDOW` = 16 observations,
  compare running tokens-per-cycle `tau` with the running mean of `cost(R)` multiplied by `(1 + first)`, where `first`
  estimates d1's acceptance and `cost(R)` is the measured K-cycle/d1-cycle cost ratio for that verify width (`adapt.rs`
  `self.cost`). Drop to d1 when `tau` is lower. At d1, probe K after 32 cycles; the interval doubles to at most 512
  after a probe drops again, and resets to 32 after a probe stays. A probe decides after `PROBE_WINDOW` = 8 K cycles.
  The decision uses replicated R and accepted count m, not a control message; it changes the next block's depth, not the
  block currently being verified. Adaptive greedy may therefore differ from pure d5's tokens, like choosing a different
  decode mode.
  - **Sampled-only additions:** greedy keeps `D1_CYCLE_MS = 17.9`, `CYCLE_MS = [20.15, 28.2, 30.3, 31.2, 32.6]`, and
    blind backoff (guarded by `adapt::tests::greedy_frozen_hash`, FNV-1a `0xf521c1e97c67394d`). Sampled requests
    (`Adapt::new(k, true)`) use: (a) a sampled cost table measured 2026-12-03 on two Macs (cycle-count-weighted median
    pooled over sampled thinking and T 0.6 requests): `D1_CYCLE_MS_SAMPLED = 17.67` (n = 16,920) and
    `CYCLE_MS_SAMPLED = [19.88, 24.85, 27.53, 30.05, 32.53]` (n = 4,662 / 1,676 / 1,032 / 714 / 2,122); and (b) d1
    early recovery: a 14-cycle sliding bitmask of `[m ≥ 1]` triggers an immediate probe at `≥ 13/14`
    (`D1_PROBE_WINDOW = 14`, `D1_PROBE_THRESH = 13`; binomial false-probe tail `0.81%` at `p = 0.60`), recovering
    across reasoning→code transitions without waiting out long backoffs. Offline replay (with estimated post-wide-tile
    R = 3, 4 costs) predicted `+2.3–2.8%` on GSM8K and `+2.9–6.2%` on synthetic reasoning→code transitions; measured
    2026-12-03 on two Macs (before vs after enabling early recovery and the sampled cost table): thinking d1 share
    `72% → 53%`, `τ 1.96 → 2.14`, pooled ms/tok `−2.8%` (`−3.6%` baseline → final), served thinking `107 → 114 tok/s`, T 0.6 neutral. Shorter
    backoffs (`16..128`, `16..64`, `24..128`), alternative windows (`12/14`, `11/12`, `10/11`, `15/16`), and a sampled
    `draft_keep` expected-tok/ms refit (`+0.26%` optimistic upper bound on thinking) were rejected by offline replay on
    the 2026-12-03 traces (all alternative recovery variants regressed thinking by `−0.27%` to `−1.79%`).
  - **In a batched cycle** (`Cycle::step_batch` with two or more verifying streams): the verify cost follows the
    call's total rows N, so a stream's cost is what its rows cost the whole call. Its cycle's cost is `c = T / T'`
    (`adapt::call_inputs`): T the call's modeled time, T' the same call with this stream at depth 1 (2 verify rows, 1
    draft row). The model (`adapt.rs` `verify_ms`, `draft_ms`, `call_ms`) is least squares over the two-Mac probe
    grid of 2026-12-09 (main; TP, greedy and sampled pooled): verify = `VERIFY_MS0` · max(1, N / 32) + `VERIFY_MS_ROW` ·
    N = 18.134 · max(1, N / 32) + 1.3913 · N ms (`probe verify-batch`, B = 2-8, R = 2-6, N ≤ 32, and the ragged 6, 5,
    5, 4, 3, 2, 6, 6, 5, 5, 5, 5 and 2, 6, 2, 6; 50 cases, RMS residual 1.35 ms; the 2026-12-06 fit was 18.06 + 1.604 ·
    N: the same fixed cost and 13 % less per row), draft = `DRAFT_MS0` + `DRAFT_MS_ROW` · rows = 2.641 + 0.1767 · rows
    ms (`probe draft`, B = 1-8 at depths 1 and 5 and B = 6 at 5, 5, 1, 5, 1, 5 and 1, 2, 3, 4, 5, 3; 28 cases, RMS
    residual 0.39 ms; a per-stream term fits to −0.04 ms and is dropped; the 2026-12-06 fit was 2.63 + 0.185 · rows +
    0.006 · streams). Calls of up to 8 streams never verify more than 32 rows (section 12: the widest streams verify
    fewer drafts), so the second-block term only prices calls of more than 8 streams, and it prices them low: a
    second block costs a block's full fixed cost and the model spreads it fractionally (36 rows: 70.5 ms modeled
    against 89.4 measured, docs/ops.md section 8, 2026-12-09). The refit moves the break-even tokens per cycle of a
    stream at depth 5 beside streams at depth 5 (first-token acceptance 0.85) by −0.07 to −0.18 at 2-8 streams. It is
    smooth on purpose: the measured times step at kernel-band edges, and a step would make a full-acceptance
    stream's rows look dearer than its tokens. A fourth running mean, `others`, tracks
    the tokens the call's other streams emitted (o). The rule becomes: drop when `others + tau < cost · (others + 1
    + first)`, i.e. when the call's tokens per modeled ms would rise with this stream at depth 1. Alone o = 0 and the
    cost is the solo table's, so the arithmetic and every decision are the rule above bit for bit
    (`adapt::tests::batch_alone_is_observe`, the frozen hash). Inputs: every stream's R, final m and next depth, in
    the call's stream order, and the compiled constants; no clock.
  - **Replay** (`tools/dspark-trace.py --replay` over the traces of the 2026-12-05 serving session, 29 cells of set
    × streams, code, GSM8K and thinking at 1-8 streams; group tok/s over the best of four variants): the rule above
    0.9988 on average; without the `others` term 0.9967; fixed depth K 0.9986; fixed depth 1 0.916 (worst 0.667).
    At two or more streams the rule is never more than 0.7 % behind the best variant (its worst cell, 1.9 % behind,
    is thinking alone, the unchanged solo rule); the `others` term is worth 0.4-0.7 % where depth 1 happens
    (GSM8K at 2, 6 and 8 streams, thinking at 6). Caveat: the traces were recorded under the rule, so where it had
    dropped to depth 1 the acceptance at depth K is not observed, and the fixed-K replay there is an extrapolation.
    The rule with the `others` term stays. Refreshing the constants: docs/ops.md section 8, "Batched DSpark
    serving".
- **Joint width allocation (evaluated 2026-12-13, offline; not built into the cycle).** The question: in a batched
  call, choose every stream's verify width K_i (≥ 1 draft each; 0 for a joined stream's first cycle) to maximize the
  call's expected emitted tokens per modeled ms, `(Σ_i 1 + Σ_{j ≤ K_i} S_ij) / call_ms(Σ_i (K_i + 1), draft rows)`, S_ij
  the survival P(m_i ≥ j) from the keep fit's per-draft acceptance (`KEEP_FIT` applied to the draft's `conf`, cumulated;
  decreasing in j), instead of each stream's own keep count at the fixed `KEEP_TAU` = 0.45 and the 32-row trim
  (`capped_widths`). With the linear call model (`adapt.rs`, one verify row costs `VERIFY_MS_ROW` = 1.3913 ms, the
  draft rows fixed by the depths already chosen) the optimum is a threshold: verify row j of stream i iff S_ij >
  (the call's tokens per ms) × 1.3913 ms, filled in descending S with ties to the lower stream index; each stream's
  best response to the others is that same width. Every input is replicated (confidences, the draft's own
  log-probabilities, are read with the keep count; the model constants are compiled), so both ranks would decide
  alike with no clock and no read of the verify's result; widening or narrowing is lossless as the keep count is (the
  rows' bits follow the call's rows N as section 12 says), so the greedy and sampling contracts are those of any keep
  count. Break-even survival at the batched traces' rates (modeled call times): B = 2 0.30, 3 0.39, 4 0.42, 6 0.50, 8 0.55,
  against the keep rule's fixed 0.45: the rule is the break-even of a 4-5-stream call.
  - **Replay** (`tools/dspark-trace.py --alloc-replay`; the batched greedy d5 serving traces of 2026-12-10, four
    runs, B = 2-8, 30,851 stream-cycles with confidences; modeled times, not measured): only narrowing is
    replayable, since a trace holds confidences for the drafts it verified and none beyond its keep count (nor the
    outcome of an unverified draft). Each stream takes its best-response width against the other streams' mean
    tokens at that B; tokens are min(m, K) + 1; the time is the modeled call time shared by its streams, less the
    whole saving of the rows it does not verify (the call is shared wall time: when every stream of a call narrows
    the charges sum to the narrowed call's time, `--self-test`). Group rate against the keep rule: B = 2, 3 ±0.00 %
    (nothing narrowed), B = 4 +0.04 %, 5 +0.25 %, 6 -0.24 %, 7 +0.61 %, 8 -0.56 %; all -0.40 % (9-14 % of the
    cycles narrowed at B ≥ 6). The sign changes between B, and every cell is within ±0.6 %: not a robust win. The keep
    fit underestimates the acceptance of the rows it keeps at low confidence (observed conditional acceptance
    0.43-0.56 at predicted 0.1-0.3 and 0.61-0.68 at 0.4-0.6; the estimate matches above 0.7), so the allocator cuts
    rows that would have paid: with every acceptance estimate raised by 0.1 the result is -0.04 % overall (±0.1 % per
    B), by 0.2 it narrows almost nothing. Taking the observed acceptance per bin of the fit instead (in sample, so
    optimistic): -0.10 % overall, B = 7 +0.46 %, the others within ±0.06 %.
  - **Widening** (verifying drafts past the keep count, up to the draft depth) is the other direction, where the B = 2-3
    break-even is below 0.45. It is not replayable (no trace holds the confidences or outcomes there) and is
    unmeasured. An estimate under the keep fit: only rows with survival between the break-even and 0.45 gain, each by
    (S - break-even) tokens, a few percent of the rows of a 2-3-stream call, about +0.5 % of its tokens, none at
    B ≥ 4. That is not a bound: the fit underestimates low-confidence acceptance (observed 0.43-0.60 at predicted
    0.1-0.5), so rows beyond the keep count may survive more often than it says and widening at 2-3 streams may gain
    more.
  - **Decision: the keep rule and the trim stay unchanged; no allocator is in the cycle** and no serving run was made.
    Narrowing is mixed (±0.6 % per B, both signs, -0.40 % pooled), not a robust win, and widening is unmeasured.
    Reopen with a measured session that records the confidences and outcomes of drafts verified past the keep count
    at 2-3 streams (a widened-width serving trace); the replay's `best_width` is the rule to build then. B = 1 and
    `Cycle::step` are unchanged by any of this.
- **Verify width (keep rule; not of blocks drafted by survival, above):** keep = max(1, Σ [cumprod(σ(b0 + b1 lp_j + b2
  log(1 − e^lp_j))) ≥ τ]), lp_j = draft j's top log-probability clamped to ≤ −1e-6, `KEEP_FIT` = (−0.2948, 0.9149,
  −0.6451), `KEEP_TAU` = 0.45; computed on the GPU, read by the host only when K ≥ 2 (`BG:4660`-`4664`).
- **Accept rule and split-vocabulary fallback:** section 4; `exact == 0` → gathered-row argmax, prepared block
  dropped (`BG:4796`-`4803`). The split-vocabulary targets apply only when the processors are absent or all logit
  biases.
- **Clamps of m** (`BG:4881`-`4918`): `mtp_clamp_accept` (not defined on V4.1), `_omlx_mtp_commit_align` (0 on V4.1),
  `max_tokens` (m ≤ remaining − 1), the stop matcher over `drafts[:m] + [emit_last]`. Leo's engine
  decides EOS, `max_tokens` and stop ids on both ranks (`docs/design.md` §4); it must clamp m the same way.
- **Prepare the next block (prepared next block)** only when (`BG:3123`-`3125`):
  the cycle does not verify a context copy, depth ≥ 1, the three rings are full (offset ≥ 128), R < 128, and the rings'
  offsets agree. **Adopt** only when the final m equals the in-graph m, no copy is proposed for the next cycle and the
  depths match (`BG:5029`, `BG:3194`); else drop it (it has already run on both ranks alike) and draft after the read.
- **Row classes** of the committed rows' projections (greedy only): 1 row; 2 … 5 rows; 6 or more rows, because oMLX's
  MXFP8 GEMV rounds each class differently (`_row_class`). Sampled `Draft::prepare_with` skips row classes and projects
  all R tap rows once (`committed_keys`), letting `merge_rows` mask rows `≤ accepted`.
- **Compressor / indexer path:** `block_index_ok(start)` (`DF:339`): every compressed ratio r has
  (start + 1) // r ≥ `index_topk`, i.e. from 1 023 tokens of context with ratio 2; else token by
  token. A window still filling (start < 128) takes oMLX's per-token attention.
- **`TILE_ROWS` = 5 / `SAMPLED_TILE_ROWS` = 3**: greedy verify (`Model::verify`) takes wide tiles from
  `R ≥ TILE_ROWS = 5` (preserving greedy bit-parity with plain decode at `R ≤ 4`), while sampled verify
  (`Model::verify_sampled`) takes the wide tiles from `R ≥ SAMPLED_TILE_ROWS = 3` (the tiles' `fits()`: MXFP8 group
  32, at most 8 rows per call). Wide-tile row bits are independent of `R` (verified bit-identical across `R ≥ 3` and
  independent of trailing draft tokens on `tp2-random`); lowering the sampled threshold cut `d5R3` by `−3.0 ms`
  (~28.0 → 25.0 ms) and `d5R4` by `−2.1 ms` (~29.8 → 27.7 ms) on two Macs (2026-12-03).
- **Row limits of a verify block** (`dspark::verify::MAX_ROWS` = 32; a cycle alone verifies at most `K + 1` = 6 rows,
  and every call of up to 8 rows keeps its bits). Serving runs wider blocks only as batched DSpark
  cycles (section 12: up to 32 rows over several streams); `probe verify` and `probe stages` measure them. The bands
  are a function of R only (docs/kernels.md, "Verify blocks to 32 rows"):
  - projections: the census tiles (and `each_row`) on balanced chunks of at most 8 rows; from `MATMUL_ROWS` = 17,
    wq_b + RoPE and wo_b on MLX's `quantized_matmul` (its matrix kernel runs above 16 rows), then `leo_rope_rows`;
    the pair and wo_a stay on chunks. Measured and not taken: fp32 simdgroup-MMA tiles for 32 vectors (slower than
    the chunks: at 8 rows the tiles already run at the MMA rate) and the matmul below 17 rows (padded to 17) and for
    the pair (no faster than the chunks);
  - MoE: on the tiles' band the expert-grouped MoE from `GROUPED_ROWS_TILES` = 3, so in every served call (bitwise
    the `_mma` tiles on blocks of ≤ 16 rows), the shared expert in columns of ≤ 16 rows of one dispatch; on the rows
    kernels' band the rows kernels below `GROUPED_ROWS_ROWS` = 3, the expert-grouped MoE with the rows arithmetic
    from 3 (bitwise the rows kernels per row);
  - head: the census kernel below 8 rows, from 8 rows `leo_head_rows` in calls of ≤ 24 rows (the same bits per row);
  - sums: one TpAllSum dispatch of R messages per sum (up to 32), the split-vocabulary maxima payload one message (24 R
    ≤ dim slots).

  **Exactness:** each row's bits are those of any call holding it, so within a band (the wide tiles' rows up to 16, or
  17 ≤ R ≤ 32) rows 0..s of an R-row block are bit-equal to an s-row block: logits, taps and every cache slot after the
  rollback (`verify::tests::wide_blocks_keep_the_prefix_bits`). Across the 17-row band wq_b and wo_b sum in another fp32
  order: rounding only (per layer rel L2 ≤ 3.6e-3 on the random reduced model's h, amplified by its 40 chained
  layers end to end).
- **Context-copy drafts** (`BG:4531`-`4578`, `BG:5021`-`5042`): a host prompt-lookup over the committed tokens; with
  DSpark only a copy of exactly K tokens replaces the draft block. The copy cycle appends the ring only (depth 0,
  `BG:3183`-`3189`), skips the keep clip and prepares no block. Port: in the cycle driver, after the core cycle (the
  copy is the cycle driver's host decision); not in the census references.
- **Engram history on rollback:** the hash over the accepted ids is host-side in oMLX (`MTP:209`-`211`); Leo uses the
  CPU-stream hasher (`leo_tp::engram::EngramHasher`), as the verify the one that advises no pages; here no row is read.

**Sliced by host counts.**
- K (after the keep read) fixes R and with it every verify kernel's row count, grid and template, the choice of tiles,
  the sums' message counts and the committed-row classes.
- `before` (the cache offset) fixes the RoPE table range, `old_len`, `block_index_ok`, `start % ratio`,
  `start // ratio` and the compressed-row positions of the verify.
- m (after the read and the clamps) slices the rollback: the window range `[max(0, e − 128), e)`, `end // ratio`
  for slots 2 and 3, `cutoff` / `projected_end` for slots 4 and 5, `ids[:m + 1]` for the Engram history; and, on the
  draft-after-read path, `taps[:, :m + 1]`, the committed ids and the ring offset.
- The ring offset fixes `merge_rows`' slot map (built on the host) and `draft_rope`'s table range.
- In-graph instead (prepared next block): m and `targets[m]` select the committed-row class, the merge mask and the
  draft RoPE rows, so the next block does not wait for the read. Building the next verify before the read would need
  a GPU-side rollback; the reference runtime did not build it.

## 6. Exactness

- **Below 5 rows the verify is plain decode.** Each verify row runs single-token arithmetic; the reference runtime
  found no op whose bits differ between R = 2 … 6 rows and one row on the rows kernels. The features from the TpAllSum
  verify sums to the split-vocabulary targets add nothing that changes bits (each "bit-identical" in section 1). So
  **d1 output equals plain greedy decode**, tokens and logprob bits: the reference runtime's identity run is ALL EQUAL
  with the split-vocabulary targets and with the wide-tile verify projections at d1.
- **From 5 rows it is not.** The matrix tiles and the wide tiles sum in another fp32 order: the split-vocabulary
  targets at d5 already differ from the reference runtime's plain decode (identity DIFFERS with the keep rule and
  with the folded draft stages at d5), and the wide-tile verify projections at d5 differ from the split-vocabulary
  targets at d5. The reference runtime's measurement, wide-tile d5 against split-vocabulary d5 on 60 prompts: logprob
  bits differ on all 60, tokens on 18, first differing token 4 … 139, max |Δlogprob| 0.376; teacher-forced ΔNLL
  +0.0027 nats/token, 95 % bootstrap [−0.0051, +0.0102] over tokens, [−0.0030, +0.0093] over documents; −0.0027
  [−0.0157, +0.0089] against its plain decode.
- **What Leo checks.** d1 (and any d5 run whose blocks all have R ≤ 4): token- and bit-identical to Leo's own plain
  greedy decode. d5: report the first divergence, max / mean |Δlogprob| on the shared prefix and the teacher-forced
  ΔNLL against plain decode, as the reference runtime does (its NLL verify, verify blocks of 6 rows). Split-vocabulary
  d5 would be bit-identical only to the reference runtime's split-vocabulary d5, not to plain decode; Leo builds it
  only if it costs nothing.
- **Ranks.** Both ranks bit-identical in every state, token and (R, m) sequence; the drafts too (the split draft adds
  the same two bf16 partials on both ranks). A divergence would desynchronise the sums (spin bound, abort).
- **Drafts only move acceptance.** The draft's bits (the split stages' sums, the folded stages) never reach the
  output.
- **The batched draft is the single-stream draft up to rounding.** With one stream `prepare_batch` / `draft_batch`
  are `prepare_with` / `draft_with` bit for bit. With several, the grouped MoE, `leo_head_rows`, the sampling loop and
  the elementwise ops keep each row's bits, and the projections, the SDPA, the `wo_a` einsum, the head from 9 rows and the
  committed keys merge rounding-only (section 2.4): a stream's block (drafts, log-probabilities, keep, conf, sampled
  distributions, logits, ring keys) is its own up to that rounding. Greedy output is the target's either way; a sampled draft is
  drawn from the q its block reports, so speculative sampling stays lossless (section 11).
- **Context length: the index selection.** Mode C selects a block's R rows (`verify::index::select_rows`) with
  decode's `full_select` on those rows: up to one scores chunk (524,288 keys) one `index_select` of the visible keys'
  scores (and the candidate blocks' tile top-k), past it decode's chunked scan (each chunk's tile top-k merged into
  a running top-k). The ids are the exact top-k either way (value descending, ties to the lower id), so a row's ids
  and candidate rows equal decode's for the same row alone, and up to one chunk the kernel calls are the same as
  before the chunked scan existed here. Layer 20 (ratio 1) reaches the chunk at 524,288 tokens of context, the
  ratio-2 index layers not below 1,048,576, and the candidate layers score a fixed 16,384 candidate keys, so DSpark
  serves to the model's context limit (`max_position_embeddings`, 1,048,576). Tested one-Mac (2026-12-07) against
  exact host references and against decode's selection row by row, to 539,288 keys
  (`decode::index::tests::chunked_selection_matches_reference`,
  `dspark::verify::index::tests::select_rows_past_one_chunk_matches_decode`); past 524,288 tokens a request is above
  the memory guard in practice, so the chunked branch is tested one-Mac only, as plain decode's is.

## 7. Census tables

These tables follow the manifest `kernels/manifest-dspark.json` (recorded once from the reference runtime by an
earlier internal tool, now maintained here by hand: `docs/kernels.md`). Its two parts are the recorded
configurations: `wide-tile-d1` and `wide-tile-d5` (wide-tile verify projections at d1 and d5, the served
configuration). Of the reference runtime's fused verify sums only the `wo_b` producers are listed: Leo runs these sums
unfused, and a test checks its rows kernel against those three texts. At R < 5 the `src` of two
inputs of `leo_verify_mix_final_parts` (`partial_all`, `y_all`) names the fused consumer that wrote them in the
reference runtime. A `ref:` site is a line of the reference runtime. Kernel sources
live under `kernels/fused/dspark/` and `kernels/omlx/dspark/`, split by origin because the oMLX license lives in
`kernels/omlx/`; a kernel byte-identical to one in `kernels/manifest.json` is referenced, not copied, and a header
several kernels of a tree share is stored once in `kernels/fused/headers/` or `kernels/omlx/headers/`.

### Kernels

<!-- census:dspark-kernels -->
| kernel | kind | origin | file | defined at | in the cycle | calls wide-tile-d1 | calls wide-tile-d5 |
|---|---|---|---|---|---|---|---|
| `deepseek_v41_index_select` | metal_kernel | omlx | `omlx/deepseek_v41_index_select.metal (manifest.json)` | `omlx:patches/deepseek_v41/kernels.py:1150` | top-512 selection (decode, verify's indexer) | 88 | 552 |
| `deepseek_v41_packed_index_mma` | metal_kernel | omlx | `omlx/deepseek_v41_packed_index_mma.metal (manifest.json)` | `omlx:patches/deepseek_v41/kernels.py:363` | index scores of the visible keys (decode, verify's indexer) | 88 | 552 |
| `deepseek_v41_tile_topk` | metal_kernel | omlx | `omlx/deepseek_v41_tile_topk.metal (manifest.json)` | `omlx:patches/deepseek_v41/kernels.py:687` | top-512 of a full index scan (decode, verify's indexer) | 11 | 69 |
| `leo_fkc_custom_kernel_v41_decode_hc_post_4_5120_bfloat16_t_bfloat16_t_floatc_float_bfloat16_t` | window_kernel | leo (edit of `v41_decode_hc_post`) | `fused/fkc_custom_kernel_v41_decode_hc_post_4_5120_bfloat16_t_bfloat16_t_floatc_float_bfloat16_t.metal (manifest.json)` | `ref:fused.py:180` | decode: `hc_post` + consumer prologue (`fused.consume_moe`) | 160 | 160 |
| `leo_fkc_custom_kernel_v41_decode_mix_partial_b_4_5120_24_80_t_bfloat16_t_float_bfloat16_t_floatc_float_floatc_float_bfloat16_t_bfloat16_t` | window_kernel | leo (edit of `v41_decode_mix_partial_b`) | `fused/fkc_custom_kernel_v41_decode_mix_partial_b_4_5120_24_80_t_bfloat16_t_float_bfloat16_t_floatc_float_floatc_float_bfloat16_t_bfloat16_t.metal (manifest.json)` | `ref:fused.py:216` | decode: ffn `mix_partial_b` + consumer prologue (`fused.consume_attn_partial`) | 160 | 160 |
| `leo_fkp_custom_kernel_v41_decode_gemv_fp8_m8g32_m8g32_5120_0_4096_float_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t_bfloat16_t` | window_kernel | leo (edit of `v41_decode_gemv_fp8_m8g32_m8g32`) | `fused/fkp_custom_kernel_v41_decode_gemv_fp8_m8g32_m8g32_5120_0_4096_float_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t_bfloat16_t.metal (manifest.json)` | `ref:fused.py:196` | decode: `wo_b` + producer epilogue (`fused.produce_attn`) | 160 | 160 |
| `leo_fkp_custom_kernel_v41_decode_gemv_fp8_nb_m8g32_m8g32_5120_0_4096_2_float_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t_bfloat16_t` | window_kernel | leo (edit of `v41_decode_gemv_fp8_nb_m8g32_m8g32`) | `fused/dspark/fkp_custom_kernel_v41_decode_gemv_fp8_nb_m8g32_m8g32_5120_0_4096_2_float_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t_bfloat16_t.metal` | `ref:fused.py:337` | fused verify sums: `wo_b` of the R rows (`gemv_fp8_nb`) + producer epilogue, message b = row b (`fused.produce_attn_rows`) | 160 | 160 |
| `leo_fkp_custom_kernel_v41_decode_gemv_fp8_nb_m8g32_m8g32_5120_0_4096_3_float_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t_bfloat16_t` | window_kernel | leo (edit of `v41_decode_gemv_fp8_nb_m8g32_m8g32`) | `fused/dspark/fkp_custom_kernel_v41_decode_gemv_fp8_nb_m8g32_m8g32_5120_0_4096_3_float_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t_bfloat16_t.metal` | `ref:fused.py:337` | fused verify sums: `wo_b` of the R rows (`gemv_fp8_nb`) + producer epilogue, message b = row b (`fused.produce_attn_rows`) |  | 160 |
| `leo_fkp_custom_kernel_v41_decode_gemv_fp8_nb_m8g32_m8g32_5120_0_4096_4_float_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t_bfloat16_t` | window_kernel | leo (edit of `v41_decode_gemv_fp8_nb_m8g32_m8g32`) | `fused/dspark/fkp_custom_kernel_v41_decode_gemv_fp8_nb_m8g32_m8g32_5120_0_4096_4_float_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t_bfloat16_t.metal` | `ref:fused.py:337` | fused verify sums: `wo_b` of the R rows (`gemv_fp8_nb`) + producer epilogue, message b = row b (`fused.produce_attn_rows`) |  | 160 |
| `leo_fkp_custom_kernel_v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32_6_5120_1152_float_int32_tc_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t` | window_kernel | leo (edit of `v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32`) | `fused/fkp_custom_kernel_v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32_6_5120_1152_float_int32_tc_uint32_t_uint8_t_float_uint32_t_uint8_t_float_bfloat16_t.metal (manifest.json)` | `ref:fused.py:166` | decode: MoE `_DOWN` + producer epilogue (`fused.produce_moe`) | 160 | 160 |
| `leo_fold_attn_in_m8g32_m8g32` | metal_kernel | leo | `fused/fold_attn_in_m8g32_m8g32.metal (manifest.json)` | `ref:fold/mixfold.py:191` | decode: `mix_final_b` + wq_a / wkv GEMV (`fold/mixfold.attn_in`) | 160 | 160 |
| `leo_fold_attn_pv_merge` | metal_kernel | leo | `fused/fold_attn_pv_merge.metal (manifest.json)` | `ref:fold/attention.py:119` | decode attention `attn_pv` + `o_merge` (fused decode block, `fold/attention`); also the verify block's token-by-token path through the reference runtime's `split_attention` | 320 | 1760 |
| `leo_fold_ffn_gate` | metal_kernel | leo | `fused/fold_ffn_gate.metal (manifest.json)` | `ref:fold/mixfold.py:183` | decode: `mix_final_b` + router GEMV (`fold/mixfold.ffn_gate`) | 160 | 160 |
| `leo_fold_moe_up_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32` | metal_kernel | leo | `fused/fold_moe_up_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal (manifest.json)` | `ref:fold/moe.py:57` | decode: MoE up, regrouped (`fold/moe.moe_up`) | 160 | 160 |
| `leo_fp4_act` | metal_kernel | leo | `fused/fp4_act.metal (manifest.json)` | `ref:fold/indexer.py:70` | fp4 act-quant of the index query (`fold/indexer.quantize_fp4`; decode and verify) | 88 | 552 |
| `leo_tile_pair` | metal_kernel | leo | `fused/dspark/tile_pair.metal` | `ref:fold/tilegemv.py:173` | wide tiles (R >= 5): wq_a / wkv pair and `wo_b` (`fold/tilegemv.gemv_pair`) |  | 640 |
| `leo_tile_woa` | metal_kernel | leo | `fused/dspark/tile_woa.metal` | `ref:fold/tilegemv.py:173` | wide tiles (R >= 5): `wo_a` + act_quant (`fold/tilegemv`) |  | 320 |
| `leo_tile_wqb_rope` | metal_kernel | leo | `fused/dspark/tile_wqb_rope.metal` | `ref:fold/tilegemv.py:173` | wide tiles (R >= 5): `wq_b` + RoPE (`fold/tilegemv`) |  | 320 |
| `leo_verify_mix_final_parts` | metal_kernel | leo | `fused/dspark/verify_mix_final_parts.metal` | `ref:fold/verify.py:60` | verify: `mix_final` of the R rows from the parts layout (`fold/verify.mix_final`) | 320 | 1600 |
| `v41_bf16_head_fp32_output` | metal_kernel | omlx | `omlx/v41_bf16_head_fp32_output.metal (manifest.json)` | `omlx:patches/deepseek_v41/head.py:37` | bf16 head GEMV, fp32 out: this rank's vocabulary half (`head.project`) for the decode row, the R verify rows (kept for the split-vocabulary targets) and the K draft rows (split draft head); the Markov head's full rank-256 projection of the previous draft token (`MarkovHead`, in the sampling loop) | 28 | 228 |
| `v41_decode_attn_mid` | metal_kernel | omlx | `omlx/v41_decode_attn_mid.metal (manifest.json)` | `omlx:patches/deepseek_v41/decode_layer.py:702` | decode: `attn_mid` | 160 | 160 |
| `v41_decode_attn_mid_b` | metal_kernel | omlx | `omlx/dspark/v41_decode_attn_mid_b.metal` | `omlx:patches/deepseek_v41/decode_layer.py:702` | verify: `attn_mid` of the R rows (`decode_fused` via `fold/verify.py`) | 160 | 800 |
| `v41_decode_attn_pv_bq` | metal_kernel | omlx | `omlx/dspark/v41_decode_attn_pv_bq.metal` | `omlx:patches/deepseek_v41/decode_layer.py:702` | verify: window attention P·V of the R queries (`fold/verify._window_attention`) | 80 | 400 |
| `v41_decode_attn_scores` | metal_kernel | omlx | `omlx/v41_decode_attn_scores.metal (manifest.json)` | `omlx:patches/deepseek_v41/decode_layer.py:702` | decode attention scores (fused decode block); also the verify block's compressed-key attention | 320 | 1760 |
| `v41_decode_attn_scores_bq` | metal_kernel | omlx | `omlx/dspark/v41_decode_attn_scores_bq.metal` | `omlx:patches/deepseek_v41/decode_layer.py:702` | verify: window attention scores of the R queries (`fold/verify._window_attention`) | 80 | 400 |
| `v41_decode_gemv_fp8_m8g32_m8g32` | metal_kernel | omlx | `omlx/v41_decode_gemv_fp8_m8g32_m8g32.metal (manifest.json)` | `omlx:patches/deepseek_v41/decode_layer.py:702` | decode: the oMLX text of the `wo_b` producer (only its generated source is used) |  |  |
| `v41_decode_gemv_fp8_nb_m8g32_m8g32` | metal_kernel | omlx | `omlx/dspark/v41_decode_gemv_fp8_nb_m8g32_m8g32.metal` | `omlx:patches/deepseek_v41/decode_layer.py:702` | verify rows kernel (R < 5): wq_a / wkv pair; its text is also the fused verify sums' `wo_b` producer's | 160 | 480 |
| `v41_decode_hc_post` | metal_kernel | omlx | `omlx/v41_decode_hc_post.metal (manifest.json)` | `omlx:patches/deepseek_v41/decode_layer.py:702` | decode: the oMLX text of the `hc_post` consumer (only its generated source is used) |  |  |
| `v41_decode_hc_post_b` | metal_kernel | omlx | `omlx/dspark/v41_decode_hc_post_b.metal` | `omlx:patches/deepseek_v41/decode_layer.py:702` | `hc_post_b`: the verify block's R rows (sums unfused, R >= 5) and the folded draft stages' K rows (folded draft stages) | 30 | 422 |
| `v41_decode_mix_final_b` | metal_kernel | omlx | `omlx/dspark/v41_decode_mix_final_b.metal` | `omlx:patches/deepseek_v41/decode_layer.py:702` | folded draft stages: `mix_final_b` of the K rows (folded draft stages, `decode_fused.mix_nb`) | 60 | 204 |
| `v41_decode_mix_partial_b` | metal_kernel | omlx | `omlx/v41_decode_mix_partial_b.metal (manifest.json)` | `omlx:patches/deepseek_v41/decode_layer.py:702` | `mix_partial_b`: decode, the verify block's R rows (`fold/verify.mix`) and the folded draft stages' K rows (folded draft stages, `decode_fused.mix_nb`) | 380 | 1484 |
| `v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32` | metal_kernel | omlx | `omlx/v41_decode_moe_down_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal (manifest.json)` | `omlx:patches/deepseek_v41/decode_moe.py:1157` | decode: the oMLX text of the `_DOWN` producer (only its generated source is used) |  |  |
| `v41_decode_moe_down_routed_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32` | metal_kernel | omlx | `omlx/dspark/v41_decode_moe_down_routed_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal` | `omlx:patches/deepseek_v41/decode_moe.py:1089` | MoE routed down of R verify rows / K draft rows | 190 | 902 |
| `v41_decode_moe_down_shared_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32` | metal_kernel | omlx | `omlx/dspark/v41_decode_moe_down_shared_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal` | `omlx:patches/deepseek_v41/decode_moe.py:1092` | MoE shared down + sum of the K draft rows (folded draft stages) | 30 | 102 |
| `v41_decode_moe_down_shared_nb_mma_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32` | metal_kernel | omlx | `omlx/dspark/v41_decode_moe_down_shared_nb_mma_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal` | `omlx:patches/deepseek_v41/decode_moe.py:1099` | matrix tiles (R >= 5): MoE shared down + sum of the R rows |  | 320 |
| `v41_decode_moe_gate` | metal_kernel | omlx | `omlx/dspark/v41_decode_moe_gate.metal` | `omlx:patches/deepseek_v41/decode_moe.py:1059` | MoE gate of R verify rows / K draft rows (`decode_moe.fused_decode_moe_nb`) | 190 | 902 |
| `v41_decode_moe_up_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32` | metal_kernel | omlx | `omlx/dspark/v41_decode_moe_up_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal` | `omlx:patches/deepseek_v41/decode_moe.py:1086` | MoE up of R verify rows (rows kernels; R < 5 inside `fused.produce_moe_rows`) and of the K draft rows (folded draft stages) | 190 | 582 |
| `v41_decode_moe_up_nb_mma_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32` | metal_kernel | omlx | `omlx/dspark/v41_decode_moe_up_nb_mma_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32.metal` | `omlx:patches/deepseek_v41/decode_moe.py:1096` | matrix tiles (R >= 5): MoE up of the R rows |  | 320 |
| `v41_decode_o_merge_bq` | metal_kernel | omlx | `omlx/dspark/v41_decode_o_merge_bq.metal` | `omlx:patches/deepseek_v41/decode_layer.py:702` | verify: merge of the window and compressed attention outputs of the R queries | 80 | 400 |
| `v41_decode_woa` | metal_kernel | omlx | `omlx/v41_decode_woa.metal (manifest.json)` | `omlx:patches/deepseek_v41/decode_layer.py:702` | decode: `wo_a` | 160 | 160 |
| `v41_decode_woa_nb` | metal_kernel | omlx | `omlx/dspark/v41_decode_woa_nb.metal` | `omlx:patches/deepseek_v41/decode_layer.py:702` | verify rows kernel (R < 5): `wo_a` | 160 | 480 |
| `v41_decode_wqb_rope_m8g32` | metal_kernel | omlx | `omlx/v41_decode_wqb_rope_m8g32.metal (manifest.json)` | `omlx:patches/deepseek_v41/decode_layer.py:702` | decode: `wq_b` + RoPE | 160 | 160 |
| `v41_decode_wqb_rope_nb_m8g32` | metal_kernel | omlx | `omlx/dspark/v41_decode_wqb_rope_nb_m8g32.metal` | `omlx:patches/deepseek_v41/decode_layer.py:702` | verify rows kernel (R < 5): `wq_b` + RoPE | 160 | 480 |
| `v41_fp8_activation` | metal_kernel | omlx | `omlx/v41_fp8_activation.metal (manifest.json)` | `omlx:patches/deepseek_v41/activation.py:112` | fp8 act-quant of a `QuantizedProjection` input (indexer `wq_b`, Engram `wkv`, draft projections) | 360 | 1414 |
| `v41_mxfp8_gemv_each_row` | metal_kernel | omlx | `omlx/dspark/v41_mxfp8_gemv_each_row.metal` | `omlx:patches/deepseek_v41/gemv.py:159` | one-pass row GEMVs, `rowgemv`: the R rows' indexer `wq_b` and Engram split `wkv` rows in one weight pass (`fold/rowgemv.py`) | 24 | 120 |
| `v41_mxfp8_gemv_one_row` | metal_kernel | omlx | `omlx/dspark/v41_mxfp8_gemv_one_row.metal` | `omlx:patches/deepseek_v41/gemv.py:159` | draft MXFP8 projection of one row where N % 8 = 0, N <= 8192 and K >= 4096 (`mxfp8_gemv`: `main_proj`, the stages' `wq_a` / `wkv` / `wo_b`; row class 1 of `committed_rows`); else MLX's `QuantizedMatmul` | 114 | 56 |
| `v41_mxfp8_gemv_rows` | metal_kernel | omlx | `omlx/dspark/v41_mxfp8_gemv_rows.metal` | `omlx:patches/deepseek_v41/gemv.py:159` | draft MXFP8 projection of exactly 4 or 5 rows (`mxfp8_gemv`, M = 4 or 5: the K = 5 draft rows, `main_proj` / `wkv` of 4 or 5 committed rows); 2, 3 and 6 or more rows are MLX's `QuantizedMatmul` |  | 464 |
| `v41_pack_kv_exact` | metal_kernel | omlx | `omlx/v41_pack_kv_exact.metal (manifest.json)` | `omlx:patches/deepseek_v41/packed_kv.py:86` | fp4 packing of the compressed KV row and the index key (decode, verify) | 58 | 366 |
| `v41_rope_activation` | metal_kernel | omlx | `omlx/v41_rope_activation.metal (manifest.json)` | `omlx:patches/deepseek_v41/activation.py:222` | RoPE: compressed KV / index rows (decode, verify) and the draft attention's queries and keys (`DSparkAttention`; the prepared block: `PreparedRing.rope`) | 272 | 1362 |
<!-- /census:dspark-kernels -->

### Steps

Kernel calls per recorded step at each depth (`d<depth>`), `metal_kernel` + window kernel calls, all fused verify sums
included. `draft_n<n>` drafts after n committed rows; `cycle_R<r>` is the cycle's work after the verify, with the
prepared next block at d300 and d1101. The steps `fallback_R<r>` (the gathered-row argmax) and `rollback_R<r>_m<m>` (m
= 0 … r − 2), recorded at every depth and R, call no custom kernel.

<!-- census:dspark-steps -->
| part | step | d40 | d125 | d300 | d1101 |
|---|---|---|---|---|---|
| wide-tile-d1 | `decode` | 408 + 160 | 420 + 160 | 408 + 160 | 420 + 160 |
| wide-tile-d1 | `draft_n1` | 79 | 79 | 79 | 79 |
| wide-tile-d1 | `draft_n2` | 75 | 75 | 75 | 75 |
| wide-tile-d1 | `verify_R2` | 667 + 160 | 667 + 160 | 627 + 160 | 590 + 160 |
| wide-tile-d1 | `cycle_R2` | 0 | 0 | 89 | 89 |
| wide-tile-d5 | `decode` | 408 + 160 | 420 + 160 | 408 + 160 | 420 + 160 |
| wide-tile-d5 | `draft_n1` | 86 | 86 | 86 | 86 |
| wide-tile-d5 | `draft_n2` | 82 | 82 | 82 | 82 |
| wide-tile-d5 | `draft_n3` | 82 | 82 | 82 | 82 |
| wide-tile-d5 | `draft_n4` | 86 | 86 | 86 | 86 |
| wide-tile-d5 | `draft_n5` | 86 | 86 | 86 | 86 |
| wide-tile-d5 | `draft_n6` | 82 | 82 | 82 | 82 |
| wide-tile-d5 | `verify_R2` | 667 + 160 | 667 + 160 | 627 + 160 | 590 + 160 |
| wide-tile-d5 | `verify_R3` | 804 + 160 | 792 + 160 | 676 + 160 | 590 + 160 |
| wide-tile-d5 | `verify_R4` | 929 + 160 | 929 + 160 | 713 + 160 | 590 + 160 |
| wide-tile-d5 | `verify_R5` | 1226 | 1214 | 922 | 750 |
| wide-tile-d5 | `verify_R6` | 1351 | 1351 | 959 | 750 |
| wide-tile-d5 | `cycle_R2` | 0 | 0 | 96 | 96 |
| wide-tile-d5 | `cycle_R3` | 0 | 0 | 96 | 96 |
| wide-tile-d5 | `cycle_R4` | 0 | 0 | 100 | 100 |
| wide-tile-d5 | `cycle_R5` | 0 | 0 | 100 | 100 |
| wide-tile-d5 | `cycle_R6` | 0 | 0 | 110 | 110 |
<!-- /census:dspark-steps -->

### Primitives

<!-- census:dspark-primitives -->
| primitive | kind | implemented at | nodes wide-tile-d1 | nodes wide-tile-d5 |
|---|---|---|---|---|
| `Add` | mlx | `mlx:include/mlx/primitives.h:185` | 25 | 329 |
| `And` | mlx | `mlx:include/mlx/primitives.h:1856` | 4 | 20 |
| `Arange` | mlx | `mlx:include/mlx/primitives.h:221` | 35 | 157 |
| `ArgReduce` | mlx | `mlx:include/mlx/primitives.h:369` | 14 | 190 |
| `AsType` | mlx | `mlx:include/mlx/primitives.h:412` | 545 | 2355 |
| `BitwiseAnd` | mlx | `mlx:include/mlx/primitives.h:465` | 8 | 40 |
| `Broadcast` | mlx | `mlx:include/mlx/primitives.h:601` | 613 | 3352 |
| `CompiledAddRsqrtAddRsqrtMultiplyMultiplyBroadcastMultiplyBroadcastEqualSigmoidBroadcastSignAbsBroadcastMaximumSqrtMultiplySigmoidSelect` | mlx | `mlx:include/mlx/primitives.h:654` | 16 | 48 |
| `CompiledAddSelect` | mlx | `mlx:include/mlx/primitives.h:654` | 4 | 20 |
| `CompiledAsTypeBroadcastBroadcastMultiplyAddAsType` | mlx | `mlx:include/mlx/primitives.h:654` | 16 | 48 |
| `CompiledAsTypeBroadcastMultiply` | mlx | `mlx:include/mlx/primitives.h:654` | 18 | 58 |
| `CompiledAsTypeBroadcastMultiplyAsTypeAsType` | mlx | `mlx:include/mlx/primitives.h:654` | 88 | 552 |
| `CompiledBitwiseOrBitwiseOrBitwiseOr` | mlx | `mlx:include/mlx/primitives.h:654` | 20 | 68 |
| `CompiledBroadcastBroadcastLessBroadcastSelect` | mlx | `mlx:include/mlx/primitives.h:654` | 4 | 20 |
| `CompiledBroadcastBroadcastRightShiftBroadcastBitwiseAndAsType` | mlx | `mlx:include/mlx/primitives.h:654` | 20 | 68 |
| `CompiledBroadcastEqualBroadcastBroadcastSelect` | mlx | `mlx:include/mlx/primitives.h:654` | 4 | 20 |
| `CompiledBroadcastLeftShift` | mlx | `mlx:include/mlx/primitives.h:654` | 20 | 68 |
| `CompiledBroadcastMinimum` | mlx | `mlx:include/mlx/primitives.h:654` | 4 | 20 |
| `CompiledBroadcastMultiply` | mlx | `mlx:include/mlx/primitives.h:654` | 32 | 96 |
| `CompiledBroadcastMultiplyBroadcastAddRsqrtBroadcastMultiplyAsTypeBroadcastMultiplyAsType` | mlx | `mlx:include/mlx/primitives.h:654` | 184 | 812 |
| `CompiledBroadcastMultiplyMultiply` | mlx | `mlx:include/mlx/primitives.h:654` | 16 | 48 |
| `CompiledBroadcastSelect` | mlx | `mlx:include/mlx/primitives.h:654` | 4 | 20 |
| `CompiledNotEqualLogicalNotNotEqualLogicalNotBitwiseAndSelectAbsBroadcastLessBitwiseAndMaximumSelectSubtractBroadcastGreaterBitwiseAnd` | mlx | `mlx:include/mlx/primitives.h:654` | 4 | 20 |
| `Concatenate` | mlx | `mlx:include/mlx/primitives.h:683` | 892 | 5531 |
| `Contiguous` | mlx | `mlx:include/mlx/primitives.h:718` | 7528 | 14600 |
| `CumProd` | mlx | `mlx:include/mlx/primitives.h:1923` | 8 | 74 |
| `CustomKernel` | custom | `mlx:include/mlx/fast_primitives.h:545` | 5001 | 21773 |
| `Divide` | mlx | `mlx:include/mlx/primitives.h:920` | 18 | 114 |
| `EngramHash` | ref | `ref:ext/src/engram.cpp:156` | 8 | 24 |
| `EngramRows` | ref | `ref:ext/src/engram.cpp:195` | 16 | 48 |
| `Equal` | mlx | `mlx:include/mlx/primitives.h:988` | 26 | 98 |
| `Exp` | mlx | `mlx:include/mlx/primitives.h:1036` | 18 | 148 |
| `ExpandDims` | mlx | `mlx:include/mlx/primitives.h:1064` | 518 | 3106 |
| `Flatten` | mlx | `mlx:include/mlx/primitives.h:1124` | 286 | 1722 |
| `FromFP8` | mlx | `mlx:include/mlx/fast_primitives.h:394` | 16 | 48 |
| `Full` | mlx | `mlx:include/mlx/primitives.h:1176` | 213 | 1112 |
| `Gather` | mlx | `mlx:include/mlx/primitives.h:1193` | 784 | 7688 |
| `Greater` | mlx | `mlx:include/mlx/primitives.h:1235` | 11 | 69 |
| `GreaterEqual` | mlx | `mlx:include/mlx/primitives.h:1249` | 25 | 175 |
| `Less` | mlx | `mlx:include/mlx/primitives.h:1299` | 8 | 40 |
| `LessEqual` | mlx | `mlx:include/mlx/primitives.h:1313` | 6 | 30 |
| `Log1p` | mlx | `mlx:include/mlx/primitives.h:1385` |  | 34 |
| `LogSumExp` | mlx | `mlx:include/mlx/primitives.h:1454` | 18 | 210 |
| `Matmul` | mlx | `mlx:include/mlx/primitives.h:1468` | 300 | 1776 |
| `Max` | mlx | `mlx:include/mlx/primitives.h:1866` | 26 | 324 |
| `Maximum` | mlx | `mlx:include/mlx/primitives.h:1482` |  | 34 |
| `Min` | mlx | `mlx:include/mlx/primitives.h:1864` | 4 | 20 |
| `Minimum` | mlx | `mlx:include/mlx/primitives.h:1496` |  | 34 |
| `Multiply` | mlx | `mlx:include/mlx/primitives.h:1510` | 315 | 1381 |
| `Negative` | mlx | `mlx:include/mlx/primitives.h:1524` |  | 34 |
| `NotEqual` | mlx | `mlx:include/mlx/primitives.h:1538` | 4 | 20 |
| `Or` | mlx | `mlx:include/mlx/primitives.h:1858` | 4 | 20 |
| `Pad` | mlx | `mlx:include/mlx/primitives.h:1593` | 39 | 213 |
| `QuantizedMatmul` | mlx | `mlx:include/mlx/primitives.h:1660` | 126 | 432 |
| `Reshape` | mlx | `mlx:include/mlx/primitives.h:1823` | 9085 | 36841 |
| `Select` | mlx | `mlx:include/mlx/primitives.h:952` | 50 | 284 |
| `Sigmoid` | mlx | `mlx:include/mlx/primitives.h:2045` |  | 34 |
| `Slice` | mlx | `mlx:include/mlx/primitives.h:2109` | 3018 | 14098 |
| `SliceUpdate` | mlx | `mlx:include/mlx/primitives.h:2154` |  | 75 |
| `Softmax` | mlx | `mlx:include/mlx/primitives.h:2228` | 30 | 102 |
| `Sort` | mlx | `mlx:include/mlx/primitives.h:2271` | 11 | 69 |
| `Split` | mlx | `mlx:include/mlx/primitives.h:2294` | 16 | 48 |
| `Squeeze` | mlx | `mlx:include/mlx/primitives.h:2389` | 1110 | 9674 |
| `StopGradient` | mlx | `mlx:include/mlx/primitives.h:2357` | 18 | 114 |
| `Subtract` | mlx | `mlx:include/mlx/primitives.h:2374` | 36 | 324 |
| `Sum` | mlx | `mlx:include/mlx/primitives.h:1860` | 310 | 1380 |
| `Transpose` | mlx | `mlx:include/mlx/primitives.h:2487` | 400 | 2166 |
| `Unflatten` | mlx | `mlx:include/mlx/primitives.h:2442` | 270 | 1674 |
| `View float32` | mlx | `mlx:include/mlx/primitives.h:2466` | 24 | 88 |
| `View uint32` | mlx | `mlx:include/mlx/primitives.h:2466` | 24 | 88 |
| `WindowKernel` | custom | `ref:ext/src/window_kernel.cpp:129` | 1280 | 2560 |
<!-- /census:dspark-primitives -->

### Collectives (one Mac: identity)

<!-- census:dspark-collectives -->
| part | collective (one Mac: identity) | step kind | site | shape | dtype | calls |
|---|---|---|---|---|---|---|
| wide-tile-d1 | TpAllSum | cycle | `ref:draft.py:57` | [1, 1, 5120] | bfloat16 | 6 |
| wide-tile-d1 | TpAllSum | cycle | `ref:draft.py:62` | [1, 1, 5120] | bfloat16 | 6 |
| wide-tile-d1 | TpAllSum | cycle | `ref:head.py:176` | [5120] | bfloat16 | 4 |
| wide-tile-d1 | TpAllSum | decode | `ref:fold/engram_split.py:104` | [5120] | bfloat16 | 8 |
| wide-tile-d1 | TpAllSum | draft | `ref:draft.py:57` | [1, 1, 5120] | bfloat16 | 24 |
| wide-tile-d1 | TpAllSum | draft | `ref:draft.py:62` | [1, 1, 5120] | bfloat16 | 24 |
| wide-tile-d1 | TpAllSum | verify | `ref:fold/engram_split.py:124` | [2, 5120] | bfloat16 | 8 |
| wide-tile-d1 | all_gather | cycle | `ref:head.py:74` | [1, 64640] | float32 | 2 |
| wide-tile-d1 | all_gather | decode | `ref:head.py:74` | [1, 64640] | float32 | 4 |
| wide-tile-d1 | all_gather | draft | `ref:head.py:74` | [1, 64640] | float32 | 8 |
| wide-tile-d1 | all_gather | verify | `ref:head.py:74` | [1, 129280] | float32 | 4 |
| wide-tile-d5 | TpAllSum | cycle | `ref:draft.py:57` | [1, 5, 5120] | bfloat16 | 30 |
| wide-tile-d5 | TpAllSum | cycle | `ref:draft.py:62` | [1, 5, 5120] | bfloat16 | 30 |
| wide-tile-d5 | TpAllSum | cycle | `ref:head.py:176` | [5120] | bfloat16 | 20 |
| wide-tile-d5 | TpAllSum | decode | `ref:fold/engram_split.py:104` | [5120] | bfloat16 | 8 |
| wide-tile-d5 | TpAllSum | draft | `ref:draft.py:57` | [1, 5, 5120] | bfloat16 | 72 |
| wide-tile-d5 | TpAllSum | draft | `ref:draft.py:62` | [1, 5, 5120] | bfloat16 | 72 |
| wide-tile-d5 | TpAllSum | verify | `ref:fold/engram_split.py:124` | [2, 5120] | bfloat16 | 8 |
| wide-tile-d5 | TpAllSum | verify | `ref:fold/engram_split.py:124` | [3, 5120] | bfloat16 | 8 |
| wide-tile-d5 | TpAllSum | verify | `ref:fold/engram_split.py:124` | [4, 5120] | bfloat16 | 8 |
| wide-tile-d5 | TpAllSum | verify | `ref:fold/engram_split.py:124` | [5, 5120] | bfloat16 | 8 |
| wide-tile-d5 | TpAllSum | verify | `ref:fold/engram_split.py:124` | [6, 5120] | bfloat16 | 8 |
| wide-tile-d5 | all_gather | cycle | `ref:head.py:74` | [1, 323200] | float32 | 10 |
| wide-tile-d5 | all_gather | decode | `ref:head.py:74` | [1, 64640] | float32 | 4 |
| wide-tile-d5 | all_gather | draft | `ref:head.py:74` | [1, 323200] | float32 | 24 |
| wide-tile-d5 | all_gather | verify | `ref:head.py:74` | [1, 129280] | float32 | 4 |
| wide-tile-d5 | all_gather | verify | `ref:head.py:74` | [1, 193920] | float32 | 4 |
| wide-tile-d5 | all_gather | verify | `ref:head.py:74` | [1, 258560] | float32 | 4 |
| wide-tile-d5 | all_gather | verify | `ref:head.py:74` | [1, 323200] | float32 | 4 |
| wide-tile-d5 | all_gather | verify | `ref:head.py:74` | [1, 387840] | float32 | 4 |
| wide-tile-d5 | sum_ranks | verify | `omlx:patches/deepseek_v41/language.py:986` | [5, 5120] | bfloat16 | 320 |
| wide-tile-d5 | sum_ranks | verify | `omlx:patches/deepseek_v41/language.py:986` | [6, 5120] | bfloat16 | 320 |
<!-- /census:dspark-collectives -->

## 8. Leo files and interfaces

| part | files | content |
|---|---|---|
| draft | `crates/leo-model/src/dspark/draft.rs`, `src/kernels/dspark_draft.rs` | draft weights (tp2-dspark, segment or files), the split stages, rings, ring append, prompt priming, the draft step (prepared and after-read), the sampling loop, `draft_keep` |
| batched draft | `crates/leo-model/src/dspark/draft/batch.rs` (+ `batch/tests.rs`, `batch/tests/one_stream.rs`), `src/kernels/draft_stage.rs`, `kernels/leo/draft_stage/`, `src/kernels/moe_grouped.rs` (`Shared::Rows`), `src/kernels/dspark_draft.rs` (`head_rows`), `kernels/leo/draft_head/`, `src/probe/draft.rs`, `crates/leo-rank/src/probe/draft.rs` | the draft pass of several streams (section 2.4): `PrepareReq` / `DraftReq`, `prepare_batch` / `draft_batch`, the single-stream entries through the same pass (on fused kernels, bit for bit), several streams rounding-only; `probe draft --mode serial,batched` |
| verify and rollback | `crates/leo-model/src/dspark/verify/` (`mod.rs` driver and API, `attn.rs` + `index.rs` + `index/{source,batch}_tests.rs` attention, compressor and indexer, `ffn.rs`, `engram.rs`, `head.rs` head, targets and accept, `rollback.rs` stash and rollback), `src/kernels/dspark_verify/` (`proj.rs`, `attn.rs`, `ffn.rs`, `fold.rs`, `source.rs`, `source_batch.rs`, `engram.rs`), `kernels/leo/verify_fold/`, `kernels/leo/verify_source/`, `kernels/leo/verify_batch/`, `kernels/leo/verify_engram/` | the verify block (40 layers, rows kernels, the mix + pair fold of two rows, the P·V + merge and mix + gate folds of 2 to 5, the source layers' compressor and index keys, wide tiles, R-row Engram with its gate and residual kernels, taps; sums unfused for every R, the fused verify sums for R < 5 not ported), head halves and maxima targets, the accept rule, the stash and the rollback |
| cycle driver | `crates/leo-model/src/dspark/mod.rs` (the cycle driver `Cycle`), `dspark/copy.rs` (context copy), `dspark/tests.rs`; `decode/mod.rs` + `lib.rs` (`Model::decode_lazy_taps`, additive); leo-engine and leo-rank integration | the cycle (sections 2.1, 2.2), clamps, adopt / drop, context copy, records of (R, m); eligibility and bench modes in leo-engine / leo-rank |
| serving decode modes | `crates/leo-rank/src/{serve.rs,main.rs,rank.rs,bench.rs,identity.rs}`, `tests/{dspark.rs,http_e2e.rs}` | serving's `--decode` (default d5: `rank::DEFAULT_SERVE_MODE`; `plain`, `d<K>`), one decode-mode type (`rank::Mode`, `rank::decode_model`), `bench --identity-config d<K>` (DSpark identity and primer references as served), the HTTP client's exact rule and workload, filler and sampled tests (docs/ops.md section 8) |
| drafting by survival | `crates/leo-model/src/dspark/survival.rs` (+ `survival/tests.rs`, `tests/{alone,groups}.rs`), `Draft::{with_confidence, by_survival}` in `dspark/draft.rs`, `kernels/leo/draft_stage/{confidence,width}.metal`, `crates/leo-model/tests/fixtures/speculation_width.json`; `probe spec-policy` and `tools/spec-policy-replay.py` | the estimate, the depth and thresholds by the streams of a call and the width of a sampled request's blocks (section 5), what they were chosen from |
| shortlist | `crates/leo-model/src/dspark/shortlist.rs` (+ `shortlist/{README.md,order.bin,tests.rs}`, `tests/listed.rs`), `crates/leo-model/src/kernels/draft_list.rs`, `kernels/leo/draft_list/`, `Draft::listed` in `dspark/draft/batch.rs` | the order and tables, the gate, the head by id, the entries and draws of a block drafted alone (section 5, "Shortlist") |
| speculative sampling | `crates/leo-model/src/dspark/{sample.rs,sample/tests.rs}`, `dspark/{mod.rs,draft.rs,tests.rs,verify/mod.rs,verify/head.rs}`; `crates/leo-engine/src/{model.rs,engine.rs}`, `tests/{loopback.rs,fake/mod.rs}`; `crates/leo-rank/src/{rank.rs,bench.rs}`, `tests/{dspark.rs,http_e2e.rs}` | speculative sampling (section 11): `dspark::Sampling`, `sample::{probs_rows, pick_token, spec_accept, finite, uniform}`, `Model::verify_sampled` + `SampledVerify`, sampled draft picks (`DraftBlock::probs`); `StepModel::spec_start(params)`; bench sampling options and sampled serving (docs/ops.md section 8) |
| fused sampler and adaptive depth | `crates/leo-model/src/kernels/sampler.rs`, `kernels/leo/sampler.metal`, `crates/leo-model/src/kernels/mod.rs`, `crates/leo-model/src/dspark/{sample.rs,sample/tests.rs,draft.rs,mod.rs,adapt.rs,tests.rs}`, `crates/leo-engine/src/{engine.rs,model.rs,sampling.rs}`, `crates/leo-engine/tests/{fake/mod.rs,loopback.rs}`, `crates/leo-rank/src/{bench.rs,identity.rs,rank.rs}`, `crates/leo-rank/tests/{dspark.rs,http_e2e.rs,rank.rs}` | fused GPU sampler, plain sampled lookahead, adaptive depth and its measured session (section 11; docs/ops.md §8) |
| sampled efficiency | `crates/leo-model/src/kernels/dspark_verify/mod.rs`, `crates/leo-model/src/dspark/{verify/mod.rs,sample.rs,draft.rs,adapt.rs,mod.rs,tests.rs}`, `crates/leo-rank/src/rank.rs`, `tools/dspark-trace.py` | sampled-only efficiency (sections 5, 11; docs/ops.md §8): `SAMPLED_TILE_ROWS = 3`, verify/draft graph pruning (single-row residual, gathered `lps`, overflow-safe `finite`, scalar `draft_keep_from_maxes`, single `committed_keys` projection), sampled adaptive cost table + 13/14 d1 early recovery, per-request `dspark_request` cycle log, offline trace analyzer/replayer |
| batched DSpark serving | `crates/leo-engine/src/{control.rs,engine.rs,sched.rs,model.rs,timeline.rs}`, `crates/leo-rank/src/{rank.rs,env.rs,serve.rs}`, `crates/leo-model/src/dspark/{mod.rs,adapt.rs,tests.rs}`, `tools/{dspark-trace.py,batching-session.sh,batching-report.py}` | `Work::Spec` and `StepModel::spec_step_batch` (one `Cycle::step_batch` per tick, phase times `BatchTimes`), `[serve] dspark_batch_from`, the adaptive depth by the call's cost (section 5), the batched trace fields and their replay (sections 5, 11, 12; docs/design.md section 4, "Batched DSpark") |

The boundary between the draft and the verify: neither file uses the other's types; they meet only in plain `Array`s
and integers, and the cycle driver glues them. Both extend it only additively.

```rust
// dspark/verify/mod.rs, as built: `leo_model::dspark::verify::{VerifyOut, VerifyStash}`
pub struct VerifyOut {
    pub packet: Array,   // i32 [1 + R + K + 1] = [m, targets (R), drafts (K), exact]: the cycle's one host read
    pub accepted: Array, // i32 [1], the in-graph m (cumprod rule)
    pub anchor: Array,   // u32 [1], targets[m]
    pub taps: Array,     // bf16 [1, R, 3 * dim]: mean over hc of the inputs of layers 37, 38, 39
    pub logprobs: Array, // f32 [R, V], gathered rows − logsumexp: emitted logprobs and the exact == 0 fallback
    pub lps: Option<Array>,   // f32 [R], sampled: the emitted log-probabilities at the targets
    pub probs: Option<Array>, // f32 [R, V], sampled: p; dropped before the evaluation unless the cycle keeps it
    pub keys: Option<Vec<Array>>, // sampled, one stream: each stage's ring keys of the R tap rows, made beside the gather
}
#[derive(Clone)]
pub struct VerifyStash { .. } // ids [1, R], before, layer 0's pre-verify history, per layer the window block
                              // [1, min(before, 128) + R, 528] and (ratio 2) the compressor rows; fields crate-private
impl Model {
    /// next_main u32 [1], drafts u32 [K], K >= 1: R = K + 1 rows; both lazy. biases: logit biases (index, value),
    /// added at their indices in this rank's half only. Advances every layer's offset by R. comm.size() is 1 or 2.
    pub fn verify(&self, next_main: &Array, drafts: &Array, biases: &[(u32, f32)], cache: &mut Cache,
                  comm: &dyn Collective) -> Result<(VerifyOut, VerifyStash)>;
    /// exact == 0: the packet (same layout, exact = 1) from the gathered rows' argmax (first index on ties).
    pub fn verify_fallback(&self, out: &VerifyOut, drafts: &Array) -> Result<Array>;
    /// m = the final accepted count (host, after the clamps); m == K keeps the cache. Lazy; refuses (and changes
    /// nothing) unless the cache is the one the block left.
    pub fn rollback(&self, cache: &mut Cache, stash: VerifyStash, m: usize) -> Result<()>;
}

// dspark/draft.rs
pub struct Draft;        // the three split stages, main_proj / main_norm, Markov head; the target head is shared
pub struct Rings;        // 3 × DSparkContextCache: keys, offset (physical slot position % 128 once full)
impl Rings { pub fn offset(&self) -> i64; pub fn keys(&self) -> &[Option<Array>]; }  // [1, 1, n <= 128, D] bf16
pub struct DraftBlock {
    pub drafts: Array,        // u32 [depth]
    pub lps: Vec<Array>,      // f32 [V] per draft (the keep rule's input)
    pub probs: Option<Array>, // f32 [depth, V], sampled requests: q, the distributions the drafts were drawn from
    pub keep: Option<Array>,  // the verify width, one i32: the keep rule's or `survival`'s; depth >= 2 only
    pub conf: Option<Array>,  // f32 [depth]: each draft's max(lp), depth >= 2 only
    pub head: Option<Array>,  // f32 [depth]: the confidence head's logits, of a block drafted by survival (section 5)
    pub listed: Option<Rows>, // the rows the head scored for a block of the shortlist (section 5, "Shortlist")
    pub logits: Array,        // f32 [depth, V], the draft logits before the Markov bias; on the shortlist its ids' only
    pub stages: Vec<(Array, Array)>, // each stage's output (h bf16 [depth, hc, dim], pre f32 [depth, hc])
    rings: Option<(Vec<Array>, i64)>, // a prepared block's merged ring keys and the ring offset it was prepared
                                      // at (adopt commits them; Err if the rings moved since)
}
impl DraftBlock { pub fn arrays(&self) -> Vec<&Array>; }  // drafts, lps, keep, conf, probs, head, ring keys: to async_eval
// one stream of a batched pass: the arguments of prepare_with / draft_with
pub struct PrepareReq<'a> { pub rings: &'a Rings, pub taps: &'a Array, pub accepted: &'a Array,
                            pub anchor: &'a Array, pub depth: usize, pub biases: &'a [(u32, f32)],
                            pub pick: DraftPick<'a>,
                            pub keys: Option<&'a [Array]> }  // `VerifyOut::keys`; None: the pass makes them
pub struct DraftReq<'a> { pub rings: &'a mut Rings, pub taps: &'a Array, pub anchor: &'a Array, pub depth: usize,
                          pub biases: &'a [(u32, f32)], pub pick: DraftPick<'a> }
pub enum DraftPick<'a> { Greedy, Sampled { temperature: f32, top_p: f32, uniforms: &'a [f32] },
                         Listed { temperature: f32, top_p: f32, uniforms: &'a [f32], rows: Rows } } // one stream, no biases
impl Draft {
    /// The model's embedding and head rows are shared (no copy); the draft weights come from `w` (a dir with the
    /// stages: tp2-dspark), sliced for this rank. `load_parts` takes them explicitly (tests: the reduced target's).
    pub fn load(w: &dyn WeightSource, model: &Model, comm: &dyn Collective) -> Result<Self>;
    pub fn load_parts(w: &dyn WeightSource, cfg: &Config, embed: Array, head: Array, rank: usize, size: usize)
                      -> Result<Self>;
    /// sha256 of the shortlist's tables, zeros without one: `load` attaches it, `load_parts` does not. The ranks compare it.
    pub fn shortlist_digest(&self) -> [u8; 32];
    pub fn rings(&self) -> Rings;  // empty rings
    /// Prompt taps of one capture call (positions start ..) appended into the rings. Each call is projected whole,
    /// as recorded: the projection's rounding depends on the call's row count, so cutting a call to its last 128
    /// rows changes the ring keys.
    pub fn prime(&self, rings: &mut Rings, taps: &Array, start: i64) -> Result<()>;
    /// After the read: append taps [1, n, 3 dim] (n = m + 1 committed rows), draft from anchor.
    pub fn draft(&self, rings: &mut Rings, taps: &Array, anchor: &Array, depth: usize, biases: &[(u32, f32)],
                 comm: &dyn Collective) -> Result<DraftBlock>;
    /// Prepared next block: from the verify's R tap rows and the in-graph accepted / anchor; None when the rings
    /// cannot take it.
    pub fn prepare(&self, rings: &Rings, taps: &Array, accepted: &Array, anchor: &Array, depth: usize,
                   biases: &[(u32, f32)], comm: &dyn Collective) -> Result<Option<DraftBlock>>;
    pub fn adopt(&self, rings: &mut Rings, block: &mut DraftBlock, committed: usize) -> Result<()>;
    /// Added for several streams (additive; the single-stream entries keep their signatures and bits): entry i is
    /// `prepare_with` / `draft_with` of request i, one batched pass (6 sums and one gather), any depths and picks.
    pub fn prepare_batch(&self, reqs: &[PrepareReq<'_>], comm: &dyn Collective)
                         -> Result<Vec<Option<DraftBlock>>>;
    pub fn draft_batch(&self, reqs: &mut [DraftReq<'_>], comm: &dyn Collective) -> Result<Vec<DraftBlock>>;
}
```

Needed from other parts of Leo (additive):
- **Model load:** a dir with the stages lists the draft's names in its index and
  `quantized_modules`; `load::check_index` / `check_quantized` accept them (`dspark::draft::draft_names`).
- **leo-mlx:** `ops::cumprod`, `ops::einsum`, `ops::scaled_dot_product_attention` (with sinks) for the
  draft attention and `draft_keep`.
- **Prefill:** the taps of layers 37 – 39 of every prompt chunk that reaches into the last 128
  positions, whole per chunk, for `Draft::prime`.
- **Cache:** slot views and truncation for the rollback (`growth.truncate` of slots 2 and 3, `MTP:222`-`223`).
- **Head:** the R-row half head with its half kept and the joined gather.
- **Collective (leo-tp):** `sum_partial` of [R, dim] as R messages (already the trait's contract), window kernels with
  `messages = R` (`WindowRole::Producer { messages }`).
- **Engine:** a step that emits m + 1 tokens, and greedy / sampled dispatch (the cycle driver).

Both ranks run the same code with no extra communication; the cycle driver compares the (R, m) sequences of both
ranks.

**The verify as built, for the cycle driver.** One cycle on both ranks: `verify` (lazy) → read `packet` once (the
only host wait) →
if `packet[last]` (exact) is 0, `verify_fallback(&out, drafts)` and read that packet instead (and drop a prepared
block) → clamp m (section 5) → `rollback(cache, stash, m)` (lazy; keep the stash alive until then, then it is
consumed) → emit `drafts[:m]` and `targets[m]`. The verify kernels are built on the first `verify` and kept for
the process (one model per process). Under one Mac (`Identity`, size 1, whole head) `verify` packs both vocabulary
halves' maxima itself, as the reference runtime's one-Mac `one_mac_targets`; on two Macs each rank packs its half and
the payload is one `sum_partial`. The tests (`dspark::verify::tests`) check every case of section 9 at R = 2 … 6 bit for
bit: head input, logits, taps, maxima payload, targets, exact, packet, log-probabilities, the caches after the verify
and after the rollback to every a; R = 2 is the d1 sweep. For R ≥ 5 they print each rollback's gap to the reference
runtime's plain decode caches (QET thresholds, informational: on the random target it fails, as `meta.json` records).
The chained cycle tests replay the reference runtime's own cycles (`cycles/s2-oracle-d5`, `s1-oracle-d5` whole, the
first 8 of `s2-oracle-d1`)
from `cache_start` with the recorded EOS bias: per cycle the in-graph m, targets, exact and taps, the rollback to
the final m (clamps included), the offset and the saved `cache_c<n>` caches. They cover what single blocks do not:
mode B with a pending compressor row at an odd offset, and the window crossing its edge from cycle to cycle.

**The cycle driver as built (leo-model).** `Model::decode_lazy_taps(token, cache, comm) -> (Logits, taps bf16 [1, 1, 3
dim])` is the one decode step with its taps as an optional output (`decode` / `decode_lazy` build no tap ops).
`dspark::Cycle`, one per greedy request, both ranks making the same calls:
`Cycle::start(m, d, cache, prompt, prompt_taps, policy, biases, sampling, comm)` (`policy`: the depth K, or a `Policy {
depth, survival }` whose `survival: false` keeps a sampled request on the adaptive depth) takes the cache at
`prompt[..n − 1]` and the prefill's capture calls (none until the prefill records them: the rings then start at the last
prompt token), runs section 2.1 lazily, and its first `step` emits `main_tok` and `next_main`; every later
`step(m, d, cache, &Limits { max_emit, stop }, comm) -> Emitted { tokens, logprobs, ended }` is one cycle of section
2.2 (width read, verify, lps, prepared next block, one host read, fallback, clamps, rollback, emit, next drafts) and
pushes a `CycleRecord { rows, depth, accepted, accepted_in_graph, prepared, adopted, exact, copy, ms, conf, head,
survival, call_rows, call_streams, others, call_draft_rows }` (the last four describe the call it ran in: section 5).
Every step emits 1 ... `max_emit` tokens and ends right after the first stop token, the activation's two included.
Emitted logprobs are the verify's gathered rows − logsumexp with the request's biases. Every cycle checks the invariant
(ring offset = cache position). Context copy (section 5): `dspark::copy::ContextCopy` ports oMLX's
`ContextCopy(wide_window=False)`; after the read, a copy cycle's outcome is observed, then the copier proposes
`min(room, depth)` tokens over the committed history (prompt + emitted), and only a copy of exactly `depth` tokens is
taken: the prepared block is dropped, the m + 1 committed taps go into the rings (`Draft::prime` at the ring offset, the
reference runtime's depth-0 append) and the next verify checks the copy whole (no keep read, no prepare). Tests
(`dspark::tests`, one Mac, `Identity::new(0, 1)`): the activation's decode taps equal the reference runtime's
(`cycles/prime` and `start.taps`) and its cache `cache_start`; every `cycles/` run (natural d1 / d5, keep d5 with the
recorded widths, oracle d1 / d5 with the recorded drafts) replays from the refs bundle's prefill cache through
`Cycle::start` with R, m, drafts, targets, exact, prepared / adopted, offsets, ring keys, taps, emitted tokens and the
saved caches equal (d1: the refs bundle's plain ids); clamps inside the activation and inside a block; copy cycles on a
repeated history, deterministic across two runs. The copier itself is checked against oMLX on
`tests/fixtures/context_copy.json` (recorded once from oMLX's Python proposer). On the random target the natural runs
have no copy cycle (the reference runtime's records neither), so no reference covers a copy cycle's verify.

## 9. Reference bundle

One bundle at `<data>/dspark-refs/<sha>/` (Leo's data dir, `leo_paths::Paths::bundle`), pinned by
the line `dspark-refs <sha>` in `tests/refs.lock` (the lock's convention: kind `dspark-refs` → `<data>/dspark-refs/`;
the `refs` line is untouched). Recorded once from the reference runtime by an earlier internal tool, which also
checked it without the GPU. Nothing time-dependent is recorded: a second recording reproduced the same sha. Caches
are snapshot files (keys `<layer>.<slot>`, per-layer metadata), as in the `refs` bundle.

| part | contents | used by | comparison |
|---|---|---|---|
| `meta.json` | provenance (reference runtime revision, libmlx and JIT prefix sha, model and draft config sha), the `refs` bundle used, the one-Mac setup, every case's and run's summary, the recorders' cross-checks | all | – |
| `verify/<depth>-<kind>/` | the reference runtime's verify-test cases with the wide-tile verify projections (depths 40, 125, 300, 300 repeated, 1 101; the test's seed and prompts): `prefill.safetensors`; `decode_<j>.safetensors` (caches after decoding j = 1 … 6 block tokens) and `decode.safetensors` (their logits, taps, head inputs); `block_R<r>.safetensors`, r = 2 … 6 (ids, fp32 logits, taps, head input, targets and their logprobs, split-vocabulary maxima payload, targets and `exact`; every layer's `h3` / `pre` for r = 4, 5, 6); `rollback_R<r>_a<a>.safetensors` for r = 5, 6 and every a; `tokens.json` | verify | blocks and layers bitwise; caches with `Cache::compare`; for r ≤ 4 the rows are the decode rows and the rollback caches are `decode_<a + 1>` (checked when recorded) |
| `cycles/<seq>-<config>-d<K>/` | the reference runtime's own cycle (mlx-lm `BatchGenerator`, oMLX's chain cycle, EOS logit bias −100) on the `refs` bundle's s1 / s2 / s3 prompts (16, 160, 1 100 tokens), 130 tokens; configs `natural` and `oracle` at d1 and d5, `keep` at d5 (widths forced 1 … 5 in turn). `cycles.json`: tokens, per cycle R, m (final and in-graph), `next_main`, drafts proposed and verified, draft logprobs, keep, targets, `exact`, emitted tokens, prepared / adopted, cache and ring offsets, sha256 of the ring keys, taps and draft logprob rows. `cycles.safetensors`: taps of cycles 1 … 16 and the last; ring keys after cycles 0 (the primed ring) … 8 and the last. `drafts.safetensors`: each stage's output and the draft logits of the first draft blocks (`d0`; `d1` after the read or `p1` prepared). `cache_start` and `cache_c<n>` after cycles 1, 4, 8 and the last | draft (rings, taps, drafts, stage outputs), verify (caches), cycle driver ((R, m) and token sequences) | ring keys, taps and drafts bitwise (sha256 where only the digest is stored); caches with `Cache::compare`; (R, m) and token sequences equal |
| `cycles/prime/<seq>.safetensors` | the input of the prompt's ring priming (`Draft::prime`), the same in every run of the sequence: `call<i>.taps` [n, 3 dim], the taps of layers 37 – 39 of each prompt-capture append, whole (the prefill's call over positions 0 … len − 2, then the last prompt token's decode step). The ring projection's rounding depends on the call's row count: s3's 1 099-row call cut to its last 128 rows gives other ring keys, so `prime` must project the call as recorded. `meta.json` (`cycles.prime`) lists each call's first position, rows and sha256 | draft | appended in order to fresh rings at their positions, they give the runs' primed ring (`c0.ring<s>`) bit for bit (checked when recorded) |

What the recording checks (it stops on a failure): a plain-decode twin with the wide-tile verify projections gives the
`refs` bundle's output ids and its step 1 / 8 / 130 caches; every d1 run emits those output ids and every saved d1
cache equals the twin's after as many tokens; verify rows with R ≤ 4 equal decode rows bit for bit and their rollbacks
equal the decode caches; the split-vocabulary targets equal the wide-tile verify projections at R = 4 and differ at
R = 5 (the wide tiles); oracle runs see every m = 0 … K, the keep run every R = 2 … 6; the
prompt taps are the same in every run of a sequence and rebuild each run's primed ring bit for bit. The d5
oracle runs use their own tokens as the reference (blocks of 6 rows on the wide tiles leave the plain tokens at once
on the random target): the run is repeated with the previous attempt's tokens until it follows them (two attempts).
At d5 the divergence from plain decode is recorded in `meta.json`, not checked (section 6).

## 10. One-Mac setup and its caveats

The census and references run on one Mac (the build host), one process, rank 1's shard, as the reference runtime's
DSpark tests do (its verify, decode and fused-rows tests):

- Target: the reduced model `<data>/models/dsv41-reduced/tp2-random` (`leo_paths::reduced_model()`; 40 layers, 16
  routed experts, real dimensions) with the draft shards of the tp2-dspark dir (`dspark-0000{1,2}-of-00002.safetensors`,
  rank 1) in an overlay directory with a merged config. The draft is real, the target random.
- Sums are the identity; fused producers and consumers run in unit mode with R-message windows (peer message
  −0.0); the head is the full vocabulary (no `all_gather`); the Engram uses the whole `wkv` (as the `refs` bundle),
  while the census also records the one-pass row GEMVs' split rows, which have no value references; the split draft
  stages add only this rank's partial.
- One-Mac drafts therefore differ from two-Mac drafts. Only acceptance changes, never the verified output; two-Mac
  draft equality is not checkable from this bundle (the cycle driver checks rank agreement on two Macs).
- The random target never matches the real draft (acceptance ≈ 0, `draft_keep` keeps ~1 row), so the references force
  coverage: oracle drafts make every m = 0 … K occur, forced widths make R = 2 … 6 (and the wide tiles) occur.
- Template values with the expert count (16 instead of 384) are the reduced model's; Leo takes them from `Config`.

## 11. Speculative sampling

A sampled request (`temperature` > 0; thinking mode forces temperature 1.0, top_p ≥ 0.95) runs the same cycle as a
greedy one in the `d<K>` modes (section 2.2: width, verify, prepared next block, one host read, clamps, rollback, adopt
or draft, context copy). Only the picks differ: drafts are sampled from the draft, and the accept rule is speculative
sampling (Leviathan et al. 2023, Chen et al. 2023), so every emitted token is distributed as plain sampling's, up to
f32 rounding. The reference runtime has no sampled cycle; this one is Leo's
(`crates/leo-model/src/dspark/{mod.rs,sample.rs}`, module docs).

**The distribution.** `sample::probs_rows` (one row of it written `probs(logits, T, top_p)` below; the function
`sample::probs` is the tests') computes f32 temperature softmax, then top-p selection and
renormalization. The fused Metal sampler avoids sorting the full ~129K vocabulary: deterministic key-band selection
narrows candidates, then a bitonic sort of the small band orders `(probability descending, index ascending)`. The
nucleus is the shortest such ordered prefix whose inclusive cumulative mass reaches `top_p · total`; ties at the cutoff
are admitted by index order. A fixed-order partial reduction is used throughout, with no float atomics, so both ranks
get identical outputs. Draws walk the written p values in index order, selecting the first positive entry whose
inclusive cumulative mass is `> u · total`; otherwise the last positive entry. An all-zero or NaN row yields token 0.
top_k is unsupported.

**The sampled cycle** (`dspark::Sampling::Sampled { temperature, top_p, rng }`, the request's ChaCha stream of
`leo_engine::sampling::rng(seed)`):
- Activation (2.1): `main_tok` and `next_main` are drawn from `probs` of their (biased) logits instead of the argmax.
- Draft (2.4): row j's draft is drawn from q_j = `probs` of its biased logits, the Markov bias of the previous
  (drawn) token included, so the K rows stay sequential. The q rows are kept (`DraftBlock::probs`) for the accept.
  Sampled `Draft::sample` skips materializing the `[1, V]` log-probability row `lp` (`DraftBlock::lps` is empty when
  sampled) and computes `draft_keep` from scalar `max(l) − logsumexp(l)` per draft (`draft_keep_from_maxes`, skipped
  when `depth == 1`); `Draft::prepare_with` projects all R tap rows once (`committed_keys`) instead of once per greedy
  row class. The keep fit stays the reference runtime's greedy one (`KEEP_FIT`, `KEEP_TAU = 0.45`; an expected-tok/ms
  refit was evaluated on 2026-12-03 `conf` traces and rejected at `+0.26%` optimistic upper bound on thinking). A draft
  temperature sweep (`β = 0.9, 1.1`, two Macs, 2026-12-03) gave no gain (`106.7` / `104.9` vs `107.0 tok/s` served
  thinking) and was not kept.
- Verify: `Model::verify_sampled` runs the same layers and head halves as `Model::verify` with wide tiles from
  `SAMPLED_TILE_ROWS = 3` (section 5), then on the gathered rows p = `probs(rows, T, top_p)` and the rule of
  `sample::spec_accept(p, q, drafts, a, v, finite)` (`verify::sampled_heads`, one pass for every sampled stream of a
  batched verify, section 12):
  - draft j is accepted iff `a_j · q_j(x_j) < p_j(x_j)`; m = the number of leading accepts;
  - for m < K the token at m is drawn (uniform v) from the residual `max(0, p_m − q_m)` normalized, falling back to
    `p_m` when the residual is all zero; for m = K the bonus token is drawn from `p_K`;
  - two kernels do all of this without writing the weights drawn from (docs/kernels.md, "Fused sampler");
  - the packet keeps the greedy layout `[m, targets (R), drafts (K), flag]`, with `targets[m]` the residual or bonus
    token, so the clamps, rollback, adopt and copy logic are the greedy ones.
- Context copy (section 5): a copied block has no draft distribution; its q is one-hot at the copied tokens, so a
  copied token is accepted iff `a < p(x)`, and the residual is p without it.
- The finite flag: the packet's last slot is 1 iff every logit of the stream's rows is finite: the sampler's own check
  of each row (`sample::probs_rows`), combined over the stream's rows by the accept kernel. Greedy's `exact == 0` falls
  back to the gathered argmax; a sampled block with a non-finite row has no distribution to fall back to, so the step
  fails and the request ends with an error on both ranks (plain sampling refuses non-finite logits too; the activation
  checks its two rows the same way). A non-finite draft row (q all NaN) is never accepted (the comparison is false) and
  its token comes from p alone, so the draft needs no check.
- Emitted logprobs are the model's (`rows − logsumexp(rows)`, biases included), not tempered, as plain sampling's.
  The sampled heads gather `rows` at `targets` before subtracting `lse` (`VerifyOut::lps`), avoiding evaluating
  the full `[R, V]` logprob matrix for emitted logprobs.
- Per-request cycle log: `leo-rank` logs one `{"event":"dspark_request",...}` JSON line per finished or cancelled served
  request (`dspark_request_summary`) containing the request's `rule` (`survival` or `adapt`, section 5), per-draft
  `conf` and `head` (the confidence head's logits, empty where the block has none) and a per-cycle `trace` of 8 fields
  `[depth, rows, accepted, ms, call_rows, streams, others, draft_rows]`: the verified block's depth, its rows R, the
  final m, the host ms from the cycle's begin to its record (in a batched call about the call's time), then the call's
  total verify rows, its verifying streams, the tokens the other streams emitted and the call's draft rows (alone: R, 1,
  0 and this request's next depth). Analyzed and replayed offline by `tools/dspark-trace.py` (it pools the batched
  cycles' ms by call rows). The line carries the engine's request id (`id`, as `sequence ended`; 0 outside serving),
  which `tools/batching-report.py` uses to link it to the client's response. A joined request's first trace entry is
  `[0, 1, m, …]`: depth 0, one row. With `rule` `survival` a cycle's depth says which call drafted its block: 4 one of a
  single stream, 3 one of several. How many follows from the entry before: its `streams`, plus those of that call that
  verified nothing (none in serving, where every stream joins with a row).

**RNG order.** Uniforms are drawn on the host before a step's graph is built; adaptive depth consumes the same stream
in the established order. For cycles whose verified block depths are `depth_i`, and whose next block has depth
`depth_next`, the count is `2 + Σ_i (2 · depth_i + 1) + depth_next`: two activation uniforms, the initial draft
uniforms, then each cycle's accept uniforms, residual/bonus uniform, and next draft uniforms. A seed is reproducible
within a decode mode and across ranks, but same-seed outputs can differ from the previous sampler: kernel f32 rounding
can alter boundary choices, and plain sampled decode now uses a 24-bit uniform and index-order walk instead of the
former 53-bit uniform and probability-ordered walk. These sampling paths preserve the distribution, not token-for-token
RNG mapping.

**No new collective.** The verify head already `all_gather`s the full [R, V] rows every cycle (`head::gather`, for
the emitted logprobs), and the draft head its [K, V] rows, so p and q are exact and replicated on both ranks for
free; the uniforms come from the replicated RNG. The sampled verify skips the split-vocabulary maxima TpAllSum (it needs
no targets), on both ranks alike. A collective of normalizers and candidates would only pay off if the gather went away.

**Exactness.** Greedy requests are untouched: the sampled path sits behind `Sampling::Sampled` and `verify_sampled`
(the speculative-sampling session's greedy records equal the earlier ones bit for bit, below). For sampled requests the
claim is distributional: each emitted token is distributed as plain sampling's would be at its position, up to rounding:
- `probs` runs in f32 on the GPU, plain's rule in f64 on the host: nucleus membership can differ only for a token
  whose sorted mass before it lies within f32 summation rounding (about V · 2^-24 · total) of `top_p · total`; ties
  are ordered by index, as plain's sort orders them;
- d5's sampled verify rows take the rows kernels below `SAMPLED_TILE_ROWS = 3` and the wide tiles from `R ≥ 3` (`R ≥ 5`
  for greedy; section 6). Which kernel computes `p` follows the block width `R`, which `draft_keep` picks from the
  draft's confidences (and those depend on the sampled draft tokens for `j ≥ 1`), so a position's `p` is either the
  rows' or the tiles' rounding of the same target — the claim stays "distributed as plain sampling's would be, up to
  rounding", as for `R ≥ 5` (`tiles_match_rows_kernels`: `rel_l2 ≤ 3.1e-5`, `≥ 99.95 %` equal bits
  per projection on the reduced model). The distribution tests therefore check each path against its own reference
  (forced widths against the wide-tile reference; unforced, context-determined widths against plain's rows), because
  `tp2-random`'s random router amplifies a 1-ULP difference over 40 layers into O(1) logit changes, making a direct
  rows-vs-tiles comparison unusable there.

No statistical test can see either. Both ranks stay bit-identical (same rows, same uniforms, same graphs).

**Tests.**
- `sample::tests` (GPU, one Mac): `probs` against plain's f64 rule (V = 1000 batched and one full-vocabulary row;
  T 0.25, 1, 3; top_p 1, 0.95, 0.5, 1e-6), ties at the nucleus boundary, `draw`'s edges, the finite flag,
  `spec_accept` on hand-built dyadic p and q (every f32 operation exact), a NaN draft row, tempered rows against a
  host rule, and byte for byte against the MLX rule it replaced (K = 1 to 5, the full vocabulary, NaN rows, denormals).
  `sampled_heads_match_each_stream`: the joined heads of up to 8 streams (9 to 32 rows, K = 0 to 5, each its own T and
  top_p, a stream with a non-finite row among them) byte for byte each stream's own chain, in any order and company.
  `spec_sampling_is_lossless`: synthetic p (R = 4) and q (K = 3) over V = 8 at {T 1, top_p 1},
  {T 0.3, top_p 0.9}, {T 2.5, top_p 0.7}, B = 2^18 trials each; 21 chi-square tests (the token at j given m ≥ j
  against p_j, and P(m ≥ j) = Π Σ min(p_i, q_i)), each at α = 2e-3 / 21 (Bonferroni: family-wise ≤ 2e-3),
  n ≥ 50 000 per position; power ≈ 0.999 per test against a TV shift of 0.01; the same harness with the residual
  replaced by p must fail in every setting.
- `dspark::tests` (reduced model, one Mac): `sampled_cycle_mechanics` and `sampled_cycle_mechanics_r3_r4` (the RNG's
  draw count per step, a dropped prepared block, a copy cycle, adoption, and forced `R = 3, 4` wide-tile cycles; same
  seed → same tokens, logprob bits, records and cache; greedy draws nothing), `sampled_clamps_inside_a_block`, and
  `sampled_distribution`: the whole cycle's first two emitted tokens against plain's rule (or `biased_logits_tiles` on
  wide-tile cycles), equal-mass bins, chi-square at α = 1e-3 per test, 4 tests (t0, t1 × {T 1 / top_p 0.95, T 0.6 /
  top_p 1}); both in check-long (trimmed: 200 seeds, 10 bins; full: 3000 seeds, 20 bins; power ≈ 0.94
  against a mass shift of 0.02). Two variants cover both paths cleanly: `sampled_distribution_r3_r4_{trimmed,long}`
  forces widths `R = 3, 4` (`test.widths = [2, 3]`, independent of sampled drafts `x_j` and RNG) so every seed's
  reference is fixed to the wide-tile distribution; unforced `sampled_distribution_{trimmed,long}` restricts `t1 | t0`
  to context-determined widths (`accept(conf[0]) < KEEP_TAU` or deterministic copy proposals), because when
  `accept(conf[0]) ≥ KEEP_TAU` `draft_keep` reads `markov(x_0)` and conditioning the reference on the realized width
  would condition on `x_0` (filtering on `conf[0]` / copy depends only on `t0`, zero bias on `t1 | t0`). On the random
  reduced target the draft is almost never accepted, so this test mostly covers the residual path;
  `spec_sampling_is_lossless` covers acceptance.
- `dspark::survival::tests`, `dspark::tests::alone` and `dspark::tests::groups` (drafting by survival, section 5):
  `distribution` enumerates every block of a three-token vocabulary at every width, with stops and token limits inside a
  block, for blocks drafted by calls of 1, 2, 5 and 8 streams and for a request whose calls have these sizes in turn:
  total variation to plain sampling below 1e-12, and above 1e-3 for the controls, a width that reads one row ahead, one
  that follows from the whole block's estimates and, where the thresholds differ, the count of passing rows.
  `widths_are_the_replays` compares the kernel with the replay that chose the one-stream rule on 321 recorded blocks,
  `group_widths_are_the_rules` their first three rows at the thresholds of 2 to 8 streams. On the reduced model: every
  width with every accepted count and its rollback, alone (`every_width_rolls_back`) and in calls that streams join and
  leave (`every_width_rolls_back_in_a_group`); calls of 1, 2, 7, 8, 8, 7, 2 and 1 streams, a greedy one and starting
  ones among them, in which every block has the width of the call that drafted it (`a_group_grows_and_shrinks`; on two
  ranks in check-long, `two_rank_step_batch_{alone,groups}`); context copies and a greedy request beside such blocks
  (`copies_and_greedy_requests_beside_groups`); `dspark::tests::the_cap_leaves_three_drafts`; and, in check-long,
  `sampled_distribution_alone_{trimmed,long}` and `sampled_distribution_groups`, which leaves the widths to the blocks.
- `dspark::shortlist::tests`, `dspark::tests::listed` and `kernels::draft_list::tests` (section 5, "Shortlist"):
  `distribution` enumerates complete outputs of a small vocabulary with lists that miss tokens, at every width, against
  plain sampling, and two wrong rules that must fail. On the reduced model, with either head: a block's entries, q and
  drafts against the rule in f64 (`a_block_is_drawn_from_its_entries`), every width with every accepted count and its
  rollback, the gate over committed text for prepared and after-read blocks, a copy that drops a listed block, the
  hand-over to and from calls of two and three streams, which verify listed blocks and draft none
  (`a_second_stream_joins_a_listed_one`, `groups::one_stream_that_drafts_in_a_shared_call`; on two ranks in check-long,
  `two_rank_step_batch_listed`), the unchanged bits of every request the list does not take
  (`other_requests_keep_their_bits`), and the distribution of the first token
  (`sampled_distribution_listed_{trimmed,long,whole_long}`, check-long). `leo-rank`'s
  `a_load_fails_on_different_shortlists`: two ranks with other tables, or only one with any, do not start.
- `dspark::draft::batch::tests::batched_sampled_drafts_follow_q` (test draft, one Mac): the batched draft pass of
  several streams (rounding-only merges, section 2.4) still draws each sampled draft from the q its block reports, the
  distribution the accept rule reads: three sampled streams and a greedy one in one pass, 80 passes in check.sh,
  160 in check-long (`_long`, figures below) with fresh
  uniforms, the randomized probability integral transform of every draft under its q row uniform (chi-square over 20
  bins at α = 1e-3: 1 600 drafts, p = 0.84); the same transform with another stream's draft must fail (p < 1e-300);
  q_0 is the same in every pass and the single-stream q_0 up to rounding (asserted within relative L2 1.0; observed
  at most 1.2e-2).
- leo-engine `tests/loopback.rs` (fake model): speculative sampled requests ending at a cycle's edges, cancels at
  cycle boundaries, rank 1 against a hand-driven rank 0; plain sampled decode pinned to its tokens since the GPU
  sampler.
- leo-rank `tests/dspark.rs` `serving_d5_samples_on_the_engine_path`: the engine path's sampled d5; the same seed
  bit-identical, another seed other tokens, every token in plain's nucleus, logprobs the model's.

**Speculative sampling measured** (two Macs, 2026-12-02, `leo-rank bench` sampled runs and served requests; the fused
sampler's comparison in `docs/ops.md` §8). Sampled bench, 60 workload prompts (GSM8K, HumanEval, MBPP × 20), 384
tokens, seed 1234; acceptance length = tokens per cycle (mean accepted + 1), exact; tok/s single runs, ± 10–15 % run
to run. QET passes; greedy records equal the earlier ones bit for bit. Results:

| setting | d5 acceptance GSM8K / HumanEval / MBPP | d1 | d5 tok/s (all) | plain tok/s (all) |
|---|---|---|---|---|
| greedy (reference) | 3.71 / 5.29 / 4.87 | – | – | – |
| T 1.0, top_p 0.95 | 3.55 / 5.14 / 4.68 | 1.89 / 1.97 / 1.92 | 129.1 | 58.1 |
| T 0.6, top_p 0.95 | 3.60 / 5.20 / 4.81 | 1.90 / 1.97 / 1.94 | 134.9 | 59.1 |
| T 0.7, top_p 1.0 | 3.57 / 5.16 / 4.81 | 1.90 / 1.98 / 1.93 | 146.2 | 76.5 |

On these math and code prompts sampling costs little acceptance: d5 at T 1.0 keeps 96–97 % of its greedy acceptance
length. Served (`sampled_speed`, the per-request span rate, median tok/s), d5 against `--decode plain`: code 162 vs 77
(2.1×), GSM8K 130–137 vs 75 (1.7–1.8×), prose 82–83 vs 76 (1.1×) at T 0.6 / 0.7; thinking mode (T 1.0) code 110 vs
75 and GSM8K 109 vs 75 (1.5×), prose 81 vs 75 (1.08×), pooled 92 vs 75 (1.22×) (two serving runs, d5 and plain).
Prose gains least, and thinking mode less than non-thinking requests on the same prompts.

**Fused sampler and adaptive depth measured** (two Macs, 2026-12-02: an initial session and a confirmation session).
Plain sampled serving in the initial session reached 88.0 tok/s thinking T1/top_p .95, 89–90 tok/s at T0.6/top_p 1
and T0.7/top_p 1 (the A/B against the previous build in `docs/ops.md` §8). The adaptive policy constants use
measured greedy cycle costs, with sampled costs within ±0.4 ms:

| cycle | R=2 | R=3 | R=4 | R=5 | R=6 |
|---|---:|---:|---:|---:|---:|
| d1 (ms) | 17.9 | — | — | — | — |
| d5 (ms) | 20.15 | 28.2 | 30.3 | 31.2 | 32.6 |

`WINDOW` 16 and `PROBE_WINDOW` 8 were selected by offline replay; probe backoff is 32→512. In the confirmation
session the chosen policy cut the greedy GSM8K depth-1 share from 63% (the previous rule) to 10%, and sampled GSM8K
from 68% to 11–19%. QET passed and the ranks remained equal in the confirmation session; see `docs/ops.md` §8 for
detailed results.


**Sampled efficiency measured** (two Macs, 2026-12-03; full tables in `docs/ops.md` §8). Lowering sampled wide tiles to
`SAMPLED_TILE_ROWS = 3` cut `d5R3` by `−3.0 ms` and `d5R4` by `−2.1 ms`; adding sampled adaptive d1 recovery (`13/14`)
and the sampled cost table shifted thinking d1 share from `72%` to `53%`, `τ` from `1.96` to `2.14`, pooled ms/tok by
`−2.8%` (`−3.6%` baseline → final), and served thinking from `107` to `114 tok/s`, with T 0.6 neutral and QET / greedy identity unchanged.

## 12. Ragged batched verify

Several DSpark requests verify in one block: `Model::verify_batch` (`crates/leo-model/src/dspark/verify/batch.rs`)
takes B ≤ `MAX_BATCH` (8) streams, stream i a block of R_i = K_i + 1 ≥ 1 rows (`next_main`, then its K_i drafts) on its
own cache, Σ R_i = N ≤ 32 rows (`MAX_BATCH_ROWS`, the verify trunk's widest block; the caller splits more into
consecutive calls). B = 1 with K ≥ 1 is the single-stream `verify` / `verify_sampled`, bit for bit.

```rust
pub struct VerifyStream<'a> {
    pub next_main: &'a Array,                   // u32 [1]
    pub drafts: &'a Array,                      // u32 [K], K >= 0 (R = K + 1)
    pub biases: &'a [(u32, f32)],               // this stream's logit biases
    pub sampled: Option<SampledVerify<'a>>,     // None: greedy
    pub cache: &'a mut Cache,
}
impl Model {
    /// Lazy; one (VerifyOut, VerifyStash) per stream, in VerifyOut's single-stream layout.
    pub fn verify_batch(&self, streams: &mut [VerifyStream<'_>], comm: &dyn Collective)
        -> Result<Vec<(VerifyOut, VerifyStash)>>;
}
```

**Layout.** Stream i's rows are contiguous at offset o_i = Σ_{i'<i} R_i'; row (i, j) sits at position before_i + j
(before_i its cache's position). The kernels are chosen by N only (`batch::Choice::of`, as batched decode chooses
them), so both ranks pick the same kernels whatever the mix of R_i:

| N | projections | MoE | the same band as |
|---|---|---|---|
| 1–2 | rows kernels; at 2 rows the mix + pair fold | rows kernels; at 2 rows after the mix + gate fold | a single-sequence greedy block of 1–4 rows |
| 3–4 | wide tiles | expert-grouped, shared expert on the rows arithmetic | no single-sequence block (it moves both at once: greedy from 5 rows, sampled from 3); a batched decode step of 3–4 rows |
| 5–8 | wide tiles | expert-grouped, shared expert on the tiles | a single-sequence block of 5–16 rows (sampled: 3–16) |
| 9–32, B ≥ 2 | tensor unit, weights read in place, Engram's and the index queries too (`kernels::dspark_verify::native`), and so the head (`native_head`) | expert-grouped, shared expert on the tensor unit (`native::shared`) | no single-sequence block |

**The projections, Engram's, the index queries, the shared expert and the head on the tensor unit.** From 9 rows of two or more
streams `wq_a` + `wkv`, `wq_b` + RoPE, `wo_a`, `wo_b`, Engram's `wkv`, the MoE's shared `up` and `down` and, when a stream
selects on its block, the indexer's `wq_b` run as one product dispatch each (docs/kernels.md, "Dense projections on the tensor
unit"), and so does the head ("The head on the tensor unit" there), if every rank passed the start-up check
(`Model::qualify_tensor_unit`, called by `Rank::open`; its log line says which kernels run, and why). If not, every rank runs
those calls as before: the wide tiles in chunks of at most 8 rows and, from 17 rows, `quantized_matmul` for wq_b and wo_b, the
bands of a single-sequence block of 9–16 and of 17–32 rows; Engram and the index queries on `each_row` in chunks of at most 8
rows; the shared expert on the tiles in blocks of at most 16; and the head on `leo_head_rows` in calls of at most 24 rows. A
single stream's verify never takes the tensor unit, at any row count.

Each sum is one TpAllSum dispatch at every N (docs/kernels.md, "Verify blocks to 32 rows").

**Once over the N rows:** the embedding, the Engram, the mixes, the projections, the MoE and the head's logits. For
the Engram each stream is hashed after its own history; then each table reads the N rows' entries in one row op on the
streams' joined ids, which also gives the only page advice (`batch::engram`), as in a single stream's verify. Hashes
and reads stay on MLX's CPU stream, one evaluation per table, the first Engram layer's first: the GPU waits for a
table's rows only at that table's layer. A stream's history and rows are those of its single-stream block, byte for
byte.

**Per stream, then together: the attention core** (`batch::ragged_core`). Each stream runs the single-sequence
functions on its own rows and cache up to the window attention (`attn::prepare`: the window block and the rollback state;
on the tensor unit's projections one dispatch builds the blocks of all streams whose window is full,
`batch::window_blocks`, `leo_batch_window`); a stream in mode A (fewer than `window` rows before the block) runs its
whole per-token attention there. The streams' compressors and indexers then run together, each stream on its own cache
and block state: the mode C streams' with one dispatch per step for all of them (`kernels/leo/verify_batch/`), the mode B
streams' rows in waves of batched token steps (docs/kernels.md, "Ragged batched verify"). Then one ragged window attention
(`VerifyAttnKernels::ragged_attention`) takes every mode B / C query: each reads the same window rows and compressed rows, in the same order, as in its
stream's own verify, so each stream's rows, cache slots and stash equal its single-stream block's (`batch::tests`).
From `MQ_MIN_ROWS` rows that call runs Leo's multi-query kernels and, from `INDEX_MIN_ROWS`, the mode C streams'
selections Leo's ragged index scores (one dispatch for every stream); both are bitwise the per-stream kernels
(docs/kernels.md, "Ragged verify attention and index kernels"), and B = 1 never takes them. The ragged index scores
take streams of up to one scores chunk (524,288 keys); a stream past it selects alone with decode's chunked scan
(section 6, "Context length"), the others stay ragged.

**Head.** The logits once over N rows without biases, then each stream's biases on its own rows (an f32 add on those
elements only). Up to 8 rows, and off the tensor unit, a row's logits are the single-stream head's bit for bit; on it they
differ in rounding and depend on no other row. Greedy streams share one maxima payload
over the N rows, then targets, `exact` and the accept rule per stream. The sampled streams share one chain
(`verify::sampled_heads`): one `logsumexp`, one `sample::probs_rows` with each row at its stream's temperature and
top_p, one accept call (`sampler::accept_rows`) that takes every stream's own q, drafts, uniforms and K (0 included),
and one gather for the emitted log-probabilities. When every stream is sampled it reads the gathered rows as they are;
beside greedy streams, the sampled streams' rows are joined first. Each stream's packet, accepted count, anchor and
log-probabilities are views of the shared outputs, with the bits its own chain gives: every kernel works row by row or
stream by stream, so a non-finite row clears only its own stream's flag. A single-stream verify runs the same code with
one stream. All of it is lazy, so the cycle submits every stream's outputs at once and reads them in one host read.

**Stash and rollback.** One `VerifyStash` per stream (its ids, before_i, history and per layer its window block and
compressor rows); `Model::rollback(cache_i, stash_i, m_i)` is unchanged.

**Exactness.** A batched stream's rows run on N's kernels, not on its own R_i's. Rows are independent within a band
(row by row kernels, tile calls and, tested, the tensor unit's products), so a stream in a call of 5–8 rows has the bits
of its own block run on the tiles (`tile_rows` 1; its solo verify runs those from 5 rows, sampled from 3), and one in a
call of 1–2 rows the bits of its own block on the rows kernels. A call of 3–4 rows mixes the tile projections with the
rows kernels' MoE arithmetic, which no single-sequence block runs, and neither does one run the tensor unit's
products of a call of 9–32 rows: these agree with the single-sequence bands to rounding only (docs/kernels.md). A
stream's bits thus depend on which band its call is in, and not on the streams beside it, their order or N inside the
band (`native_verify_batch_matches_each_stream`, against solo blocks put on the same kernels by the test). A rollback
leaves the cache of a call without the rejected rows (`native_rollback_leaves_the_shorter_calls_caches`). The attention
core is bitwise each stream's own (`ragged_core_matches_each_stream`), and a single-sequence block of up to 32 rows is
bitwise the same rows run as chained 8-row and 1-row blocks (`wide_core_matches_chained_blocks`, three attention modes;
every R to 32 in check-long).

**The cycle across streams:** `Cycle::step_batch(streams, model, draft, comm)` (`dspark/mod.rs`), with
`CycleStream { cycle, cache, lim }`. `Cycle::step` runs one verify cycle as phases, with the same calls in the same
order as before the split: `begin` (the depth, the draws, the width and drafts), the verify, `queue` (the emitted
log-probabilities), one `async_eval` of them and the packet, `prepare` (the prepared next block), the host read of the
packet and log-probabilities, `settle` (the fallback, the clamps, the rollback, the emitted tokens, the next drafts but
the after-read draft), `draft_after` (that draft, when the cycle needs one) and `finish` (the record). `step_batch` runs
`begin` for every stream (each reads its keep count, so the first one waits for the last draft pass), one
`verify_batch` per consecutive group of at most 8 streams and 32 rows, `queue` per stream and one `async_eval` for the
group, one batched prepare for every stream not on a copy cycle, one host read of every stream's packet and
log-probabilities, `settle` per stream, one batched after-read draft, then `finish` per stream. A stream whose block is
drafted by survival (section 5) also queues the confidence head and the width behind either draft pass. A group of up to 8
streams whose widths would pass 32 rows verifies fewer drafts of its widest streams, one at a time (the later stream on
a tie), until it fits one block (`capped_widths`; as a smaller keep count would, so lossless): served 6-stream cycles of
33 rows took 114 ms against 91 ms at 32 (median, two Macs, 2026-12-06), the second block's fixed cost; measured directly
on 2026-12-09 (`probe verify-batch --chained`, docs/ops.md section 8): a second block costs what a block of its own rows
costs alone (5 × 6 rows plus 3 rows 85.8 ms against 62.6 for the 30 rows, a 3-row block alone 23.7). Each stream keeps
its own RNG, clamps, stops, rollback and records; a stream due its activation step emits without a verify, a joined one
(`Cycle::join`) verifies its last prompt token as a 1-row stream; one stream's error ends that stream only. B = 1 is
`step`.

**The draft across streams.** `step_batch` drafts at two marked places, each one batched draft pass (section 2.4):
"DRAFT LOOP 1: prepare next blocks for all streams" (before the read; `Draft::prepare_batch` over the streams that
are not on a copy cycle, from each stream's `VerifyOut`: taps bf16 [1, R_i, 3 · dim], `accepted`, `anchor`) and
"DRAFT LOOP 2: draft after the read" (`Draft::draft_batch` over the streams whose settled cycle needs a draft: the
committed taps and the anchor). With one stream entry i is its `prepare_with` / `draft_with` bit for bit; with
several, up to the rounding of the merged sums (section 2.4), so a stream's blocks depend on the streams beside it at
that level; `step` keeps the per-stream calls. A failed pass fails the streams in it only.

**In serving** (docs/design.md section 4, "Batched DSpark"). The engine's `Work::Spec` tick calls
`StepModel::spec_step_batch` once; `RankModel` (`leo-rank` `rank.rs`) turns its rows into `CycleStream`s, runs one
`Cycle::step_batch_timed` (`step_batch` with the host wall time of each phase, `BatchTimes`: begin, verify, prepare,
read, settle, draft, finish; none enters a decision) and checks, per stream, the token count and the cache-position
invariant that `spec_step` checks alone. The phase times go to the serving timeline as `serve_spec_model_<phase>`
(docs/ops.md section 5, "Decode timeline"). A stream joins its first call at once (`StepModel::spec_join`,
`Cycle::join`), so every stream of a served call verifies. Against a stream taking its own
tick first, joining gave an equal or higher aggregate in 15 of 16 cells (a lower one in 1: code 2 closed, 136 against 137)
and a lower TTFT p50 in 14 (a higher one in 2: GSM8K at 6 and 8 streams) (two Macs, 2026-12-09, docs/ops.md section 8). One stream's error is the call's error and ends the
engine, as a single cycle's does; the model-level isolation above is not used in serving. After all streams settled,
`step_batch` computes each one's (cost, others) for the adaptive depth from the call's rows, depths and tokens, in
stream order (section 5); streams that draft by survival count in it but do not use it.

**Tests of the cycle.** `dspark::tests::step_batch_b1_is_step` (B = 1 is `step`: tokens, log-probabilities, records,
draws, cache); `dspark::tests::batched_greedy_mechanics` (five mixed streams against their solo runs on the same
kernel band: the greedy ones bit for bit; the sampled ones, whose draft q is rounding-equal, by their draws, widths
and stop rule; `native_batched_greedy_mechanics` two greedy streams for one cycle of 11 rows on the tensor unit's
projections, and `batched_greedy_mechanics_long` the five streams in calls of 9–32 rows on them);
`dspark::tests::step_batch_splits` (more than 8 streams run as consecutive blocks, each narrowed
to 32 rows, bit for bit the same streams' subsets run alone; `capped_widths_fit_one_block` the narrowing);
`dspark::tests::join_mechanics` (a joined request: one row, depth 0, one token in its first cycle, the cache
invariant, greedy tokens equal to `Cycle::start`'s, draws) and `sampled_distribution_joined_{trimmed,long}` (its
first token distributed as plain sampling's, χ²; both in check-long);
`dspark::tests::a_non_finite_stream_ends_alone` (a sampled
stream with a NaN logit bias fails and ends alone; the two greedy streams beside it are bit for bit their solo runs);
`dspark::verify::batch::tests::one_row_streams_match_decode_batch` (2–4 streams of one row each give a batched decode
step's logits bit for bit, the reference for calls of 3 and 4 rows);
`sample::tests::sampled_heads_match_each_stream` (the joined sampled heads against each stream's own chain, bit for bit).
Lossless sampling: `sample::tests::spec_sampling_is_lossless_ragged` computes p for four streams with K = 1, 2, 3, 5,
each with its own temperature, top_p and draft distribution, in one `probs_rows` call and takes every trial of all four
in one ragged `accept_rows` call (2^18 trials per stream, χ² per position and on P(m ≥ j); the broken residual still
fails); `dspark::tests::sampled_distribution_batched` checks the emitted tokens'
distribution of batched sampled cycles (6 mixed streams) against the logits of each row's band (the table above), run as
`sampled_distribution_batched_trimmed` (check-long: 200 batches, 10 bins), the same with the projections, Engram's, the shared
expert and both heads on the tensor unit and 16 and 24 rows in the first call (`sampled_distribution_batched_native_{16,24}`;
its contexts are too short to select on the block, so the index queries' product does not run), and without the tensor unit as
`sampled_distribution_batched_long` (check-long: 3000 batches, 20 bins). Those reject nearly every draft;
`sampled_distribution_draft_head_{16,24}` (check-long: 350 batches) checks the first token after a draft of the tensor unit's
head with about a quarter of the drafts accepted.

**Measured** (two Macs, 2026-12-05; `probe verify-batch` and `bench --nll-verify-rows`, docs/ops.md "Ragged batched
verify"). The cycle minus the draft (the batched verify, one host read, the rollbacks) of 6 streams of 5 rows takes
88.8 ms at ctx 2048 and 91.8 ms at 16384, against 151.4 and 154.5 ms for the same streams' single-stream verifies one
after the other; the ragged `6,5,5,4,3,2` 78.1 against 142.4 ms (2048). It follows N as one sequence's block of N
rows does. Of it the attention core is 11.1 ms (2048) and 14.4 ms (16384): the ragged attention 6.2 and 6.3, the
window blocks and compressors / indexers 5.2 and 6.1 (docs/kernels.md). B = 1 is unchanged (probe and bench digests,
QET, served == bench). Paired NLL of 24 code and GSM8K texts in ragged batches of 6 against each text alone: ΔNLL
+0.0015 nats/token (95 % CI +0.00003 … +0.0029), inside the ±0.005 gate. These times were measured before the faster
expert-grouped MoE (blocks of 10 or more rows ran the earlier grouped MoE).
With it and the batched draft (two Macs, 2026-12-05, main with the ragged batched verify, the batched draft and the
expert-grouped MoE; `probe verify-batch`, ctx 2048, TP, wall p50): 6 × 5 rows 67.0 ms (Identity 60.4), the ragged
`6,5,5,4,3,2` 61.6, 8 × 4 68.3, 2 × 5 34.3; the batched draft at depth 5 5.4 ms at B = 2 and 12.3 at B = 6. The
adaptive depth's cost constants were fitted again on 2026-12-09 (section 5; the grid is in docs/ops.md section 8, "The
join against the row cap alone, and the refit"); the served cycles and their split are in docs/ops.md section 8,
"Batched DSpark serving".

## 13. Verification MoE traffic (measurement)

**Question.** How many routed-expert weight bytes does one target verification pass ask for per emitted token, and how
much of it could one pass per distinct expert save, at the widths and stream counts that serving actually reaches?

**What is observed.** Only target-verify blocks of live DSpark serving: no draft passes, activation steps, plain
decode, prefill or replays. `leo-rank serve --verify-moe-trace` (opt-in; off costs one flag check) writes
`rank<r>/verify-moe.jsonl` per rank from the router results the MoE dispatch already computes, so the routes are the
real ones. Per block and layer: the expert histogram `c_e` (S = Σ c_e = N · top_k routes, U = distinct experts), the
actual weight passes of the path taken (rows/tiles: S up and S down; grouped: Σ⌈c_e/2⌉ up and Σ⌈c_e/4⌉ down), the
per-slot bound (S passes) and the one-pass-per-expert bound (U passes), and the fixed-route prefix growth per row.
Per stream: width, accepted and emitted (accepted + 1), and the cycle time; per call: the call time.

**Bytes.** Logical, per rank, TP2 local slice: one up pass 6,266,880 B (w1 + w3), one down pass 3,133,440 B (w2), one
expert 9,400,320 B, MXFP4 values and scales. The shared expert (MXFP8) and the router matrix are reported separately.
Activations, routing metadata, padding, KV and the other rank's slice are excluded. They are analytic and are never
multiplied by streams or ranks. "Saved" is per-slot minus actual; "headroom" is actual minus unique-pass, a floor for
traffic inside one call, not a promise of DRAM bytes or time saved. Physical DRAM counters: none is available (the
device exposes only the timestamp `MTLCounterSet`; see the preflight in the results), so they are reported
`unavailable`, never zero.

**Clients.** `http_e2e` `verify_moe_cells` (ignored; needs a live launch): thinking-mode (`reasoning_effort` high,
`top_p` 0.95, temperature 1.0 by the chat recipe), code (HumanEval/MBPP in turn) and prose cells at 1 and 4 streams
(`LEO_E2E_VERIFY_SETS`, `_STREAMS`, `_TOKENS`, `_WAVES`), fixed seeds, logprobs, 128-token cap, one uncounted warm-up
request. Run against d1 and d5 launches in turn with the same prompts and seeds; one launch at a time, under
`leoctl acquire`, outside quiet hours.

**Report.** `tools/verify-moe-report.py <run dir>` (`--self-test` runs its fixtures): rank 0 against rank 1 routes,
digests, widths and accepts; coverage, drops, truncation and missing outcomes (an incomplete block is excluded from
every sum, and counted); Σ logical bytes / Σ emitted pooled over blocks, not a mean of per-block ratios; width and
acceptance histograms; per path (rows, tiles, grouped) actual, per-slot and unique-pass bytes with saved and headroom
per emitted token; marginal bytes of one more row; p50/p90 of stream-cycle and call times by stream count and width.
All comparisons between strata are observational (the strata are not randomized); latency is host wall time of the
scope named, never attributed to a layer or block.

**Results (two Macs, 2026-12-13).** Method: `leoctl serve -- --decode d1|d5 --prefix-mem-gib 0 --prefix-ssd-gib 0
--verify-moe-trace` on resident weights, one launch at a time, each launch a fresh server; `verify_moe_cells` with
thinking mode (`reasoning_effort` high, T 1.0, `top_p` 0.95, per-prompt seeds), 128 output tokens, one uncounted
warm-up request, six waves per cell (1 stream: 6 requests; 4 streams: 24 requests, 4 in flight, refilled as they
finish), code (HumanEval and MBPP alternating) and prose, each set in its own launch so the two stay separable. Release
build of the tree that added the probe; outside the quiet hours, no throttle (`leoctl quiet status` before and after
each session). The warm-up request (request id 1, 57 d5 code blocks, 126 verified emitted tokens per launch) is traced
too: every table below excludes it (`--exclude-ids 1`; it drops its calls whole). Samples after that: 674 + 853 d5 and
844 + 959 d1 target-verify blocks (code + prose), 100 % complete on both ranks, no drops, truncation, unread or failed
blocks; rank 0 and rank 1 agree on every route digest, width and accept count. The report's integrity checks (headers,
writer summaries, per-call and total block counts, zero drops, unread, failed and truncated, rank pairing) pass on all
four traces. These traces predate the writer's `clean`, `interrupted` and `budget_*` summary keys; summaries written by
the current writer carry them as well. Everything below is
logical bytes per rank, analytic, not DRAM.

*Gates.* QET parts A-D on the build: pass on both ranks, cross-rank digests equal (332 s). Probe off, on, off (d5): the
sampled request (seed 1234, 64 tokens) gave three identical answers (tokens and logprobs), each also the same twice in
its launch. For all 10 requests of the 1- and 4-stream parity cells (same seeds) the engine's token and f32-logprob-bit
digests (`TokenDigest`) and the finish reasons match across the three launches and both ranks (256 and 1 001 tokens);
the raw per-token arrays of the batched requests were not compared one by one. The one-Mac fixture test (trace off/on:
same packets, logprob bits and cache) is `verify_traffic_off_on` in `leo-model`'s tests.

*Width and acceptance* (verified streams, code + prose pooled). d5: width R (K + 1) 1 / 2 / 3 / 4 / 5 / 6 =
48 / 2 767 / 415 / 202 / 92 / 180, accepted drafts 0 / 1 / 2 / 3 / 4 / 5 = 1 177 / 1 846 / 341 / 158 / 61 / 121 (mean
1.04), 7 555 emitted (accepted + 1) in 1 527 blocks. d1: R 1 / 2 = 48 / 4 425, accepted 0 / 1 = 1 371 / 3 102 (mean
0.69), 7 575 emitted in 1 803 blocks. The adaptive depth sat mostly at R = 2 on these 128-token thinking prefixes, so
wide d5 verifies are the minority (R ≥ 4: 474 of 3 704 stream-cycles).

*Logical expert bytes per emitted token* (GB per rank, Σ bytes / Σ emitted pooled over blocks; shared expert and router
excluded; "saved" = per-slot − actual, "headroom" = actual − unique-pass; "unique" is a within-block floor, not a
promise of DRAM bytes or time):

| Launch | actual | per-slot | unique-pass | saved | headroom | shared expert (separate) |
|---|---|---|---|---|---|---|
| d5 code | 2.080 | 2.637 | 1.619 | 0.557 | 0.462 | 0.133 |
| d5 prose | 2.425 | 2.840 | 1.906 | 0.415 | 0.519 | 0.163 |
| d5 pooled | 2.255 | 2.740 | 1.764 | 0.485 | 0.491 | 0.148 |
| d1 code | 2.523 | 2.523 | 1.747 | 0 | 0.776 | 0.164 |
| d1 prose | 2.775 | 2.775 | 1.966 | 0 | 0.809 | 0.183 |
| d1 pooled | 2.650 | 2.650 | 1.858 | 0 | 0.793 | 0.174 |

By the path the block actually took (pooled code + prose; blocks, emitted, GB per emitted token):

| Launch | Path | Blocks | Emitted | actual | per-slot | unique-pass | saved | headroom |
|---|---|---|---|---|---|---|---|---|
| d5 | rows | 637 | 1 088 | 2.750 | 2.750 | 2.243 | 0 | 0.506 |
| d5 | tiles | 430 | 2 262 | 2.769 | 2.769 | 1.861 | 0 | 0.908 |
| d5 | grouped (N ≥ 9) | 460 | 4 205 | 1.851 | 2.722 | 1.588 | 0.871 | 0.263 |
| d1 | rows | 903 | 1 559 | 2.666 | 2.666 | 2.184 | 0 | 0.482 |
| d1 | tiles | 900 | 6 016 | 2.646 | 2.646 | 1.773 | 0 | 0.873 |

Rows and tiles read one weight pass per (row, slot) and save nothing; the grouped path takes 68 % of the per-slot bytes
and leaves 0.26 GB per token above the unique-pass floor. All 4-stream d1 verifies have N ≤ 8 and take rows or tiles, so
d1 at 4 streams has the largest headroom within d1 (0.87 GB per token on tiles); d5 tiles has the largest overall (0.91).

*Grouped coverage.* The 460 d5 grouped blocks (244 code, 216 prose) have N = 9 to 20 (code 9-20, prose 9-17); 459 are
ragged (widths differ between streams) and 1 (prose) is uniform. 438 of them (code 225, prose 213) carry exactly four
streams; 22 (code 19, prose 3) are wave tails with two or three streams. The extra B = 6 wave was therefore not needed;
nothing above N = 20 was observed.

*By call size.* The call's stream count is not the client cell's: the tails of a 4-stream cell, and its requests that
arrive while others finish, run in smaller calls, down to solo. By the number of streams in the call (d5, code / prose;
blocks, emitted, GB per emitted token actual / per-slot / unique-pass): 1 stream 323 / 428 blocks, 718 / 764 emitted,
2.602 / 2.850 (rows and tiles, equal to per-slot), unique 1.973 / 2.246; 2 streams 38 / 8, 157 / 26, 2.809 / 2.863,
unique 1.950 / 2.201; 3 streams 31 / 28, 256 / 140, 1.982 / 2.915 (per-slot 2.547 / 3.062), unique 1.537 / 2.114; 4
streams 282 / 389, 2 596 / 2 898, 1.902 / 2.285 (per-slot 2.643 / 2.826), unique 1.509 / 1.803. Most of the saving
therefore comes from the 4-stream calls (3-stream calls save too, the 2-stream calls little); the 2- and 3-stream calls
are small samples (the tails). d1 has no saving at any call
size (actual = per-slot, 2.4-2.9 GB per token).

*Marginal bytes of one more row* (fixed-route prefix delta at the block's own path, MB per layer; each row index is the
mean over the blocks and layers that have that row, n shown by the report, so later rows are not diluted by shorter
blocks; multiply by 40 layers for a block; actual / unique-pass; d5 code unless stated). The first row costs 56.4 / 56.4
(6 distinct experts, 9.4 MB each). On tiles every later row costs the full 56.4 actual (one pass per route), against a
unique-pass cost that falls as the block's experts overlap: rows 2-8 cost 37.4, 37.7, 30.4, 30.7, 25.0, 26.6, 24.3
unique (n = 6 640 layers-blocks for rows 2-3, 5 440, 4 840, 4 200, 2 840, 2 200 for rows 4-8; prose: 36.5, 45.0, 31.2,
42.3, 29.0, 37.6, 26.0). On grouped (n = 9 760 up to the ninth row) the second to ninth rows cost 37.0, 45.3, 35.8, 39.6,
34.5, 37.3, 34.6, 34.8 actual against 37.0, 41.0, 32.5, 33.0, 27.9, 29.5, 27.1, 26.1 unique-pass; rows 10-12 cost
32.6 / 23.3, 33.0 / 22.9, 32.0 / 21.9 (n = 7 840, 5 800, 4 200); prose: 35.6, 48.8, 35.3, 42.1, 35.5, 37.5, 36.1, 33.4
actual against 35.6, 46.3, 33.2, 37.6, 31.3, 31.1, 30.1, 25.2. A grouped row therefore costs about 0.6-0.8 of a tiles
row (33-45 against 56.4 MB) and 1.1-1.5× the unique-pass cost of the new experts. The rows path is mostly N ≤ 2, but some measured calls also use it at N = 4, so rows 3-4 exist in
few blocks (n = 720) and cost the full 56.4. The row order is the block's stream order, not a statistic over random row
choices.

*Latency* (observational, host wall time of the scope shown, d5 code; stream-cycle times overlap the other streams of a
block; not attributed to layers; p50 / p90 ms; the strata differ in context and acceptance, so differences between rows
are not causal): by calls of 1 / 2 / 3 / 4 streams 19.5 / 28.6 (n = 323), 30.4 / 34.5 (38), 41.5 / 49.4 (31), 45.6 /
53.4 (282). Stream cycles in 1-stream calls by width R = 2 / 3 / 4 / 5 / 6: 18.8 / 20.1 (n = 246), 24.8 / 25.9 (30),
27.1 / 28.1 (15), 30.6 / 31.0 (6), 31.7 / 33.2 (26) (rows at R = 2, tiles from R = 3); in 4-stream calls on grouped
ragged blocks, R = 2 / 3 / 4 / 5 / 6: 44.7 / 51.3 (519), 43.6 / 51.0 (141), 46.8 / 52.8 (99), 48.4 / 56.8 (44),
50.4 / 58.7 (84). d1 code: 1-stream calls 17.0 / 17.6 (n = 405), 4-stream calls (tiles, N ≤ 8) 34.1 / 36.6 (397). Served
rates (client cells of the same launches, so including their smaller-call tails; pooled tokens/s per request p50): d5
1 stream code 106 / prose 95, 4 streams 43 / 39; d1 1 stream 106 / 93, 4 streams 46 / 43 (the probe is on in all of
them; prose runs slower, with fewer accepted drafts).

*Probe overhead* (d5, same prompts and seeds, identical tokens; cell wall s, probe off / on / off again, launches in
this order within one session): code 1 stream 5.14 / 4.92 / 4.93, code 4 streams 13.73 / 12.27 / 12.28, prose 1 stream
6.28 / 5.85 / 5.85, prose 4 streams 13.86 / 13.15 / 13.16. The first launch of a session is slower than both later ones
(also 117.9 vs 119.6 / 120.1 tokens/s in the parity session), so the fair pair is probe on against the later off: the
difference is at most 0.01 s in 4.9-13.2 s (below 0.2 %, under run-to-run noise). Writer volume is about 5 MB per rank
for the 344-block parity run (~14 KB per block with 40 layers of sparse counts).

*Physical counters: unavailable.* macOS 27.2.1 / Xcode 27.2 on the Mac Studio: `MTLDevice.counterSets` lists only the
timestamp set (stage-boundary sampling, no DRAM read/write bytes), the Metal GPU Counters instrument's table shows one
non-memory counter (`RT Unit Active`), and IOReport / SMC in `leo-obs` give power and energy, not bytes. The report
therefore prints `unavailable` for measured DRAM traffic; no external-memory counter was validated, so there is no
read-bandwidth control and no GB/s. The logical bytes above are what the kernels are asked to read (MXFP4 values and
scales), not what the memory system moved: caches, the L2 / SLC and the GPU's coalescing can make the measured
traffic lower (for example when the same expert is touched by several rows in one dispatch).

*Reproduce.* `tools/verify-moe-report.py <run dir> --exclude-ids 1` on a launch's run dir; `--mode solo|batch` and
`--call-streams 1,4` slice by call, and the JSON has a `by_call_streams` split. Estimates in this section: none; the
numbers are measured counts or analytic byte sums, except the ratios in the marginal-bytes paragraph, which are rounded
from the values listed.

**Follow-up (2026-12-13): the grouped MoE at 3 to 8 rows.** The headroom above (a block's per-slot bytes against its
unique-pass floor) invited a union path for the 2 to 8 rows of one verify block. The grouped MoE already is one: a
two-Mac `probe moe` on route sets cut from recorded d5 verify blocks, whose distinct experts per layer for 2 to 8 rows
(9.9, 12.9, 15.9, 19.1, 22.7, 27.3 at 2, 3, 4, 5, 6, 8 rows; the 8-row set is cut from adjacent plain decode rows, d5
blocks have at most 6) sit within 8 % of the unique-pass figures above, found it
12 to 34 % faster per layer than the per-slot kernels from 3 rows (a time saving smaller than the byte saving: the
per-slot kernels already hit the cache on repeated experts), and 1.5 to 2.7 % slower at 2 rows on the rows band. Whole
verify blocks measured as the dispatch table of docs/kernels.md ("Small blocks") records them: the rows band takes
the grouped path from 3 rows (12 to 18 % less time per block, greedy R = 3 and 4, batched decode B = 3 and 4), the
tiles from 5 rows (1 to 7 %: the sampled head's R = 5 and above), and the sampled R = 2 block and the tiles at 3 and
4 rows stayed on the per-slot kernels (the tiles until 2026-12-23: grouped from 3 rows since, docs/design.md
section 6). Served thinking-mode throughput (d5 and d1, 1 and 4 streams) moved by 0 to +4 % with identical token and
logprob digests: most d5 blocks are R = 2 here (width table above), which this does not touch. A fused planner kernel
(no `plan` dispatch) was not built, and neither was a wider `up` pass (more routes of one expert per weight read): both
are measured negative or too small, docs/kernels.md, "Small blocks".

## 14. The shortlist: evidence

Section 5, "Shortlist", says what it is, when it is used and why the emitted tokens keep the target's distribution. This
section says what it is worth, how that was measured and what did not work. Unless noted, everything is from 2026-12-24,
on two Macs, with one stream alone that drafts by survival (section 5) at T 1.0 and top_p 0.95.

**Question.** A four-row draft scored all 129,280 tokens in every row: it read each Mac's half of the output head
(662 MB), then took four dependent steps, each a Markov bias, a top log-probability and a draw over the whole
vocabulary. Is one stream faster if the draft scores fewer tokens?

**Answer: yes. A served stream gets 2.8 % more tokens per second** (95 % interval 1.4 to 4.3, 40 pairs of requests).

| Evidence | tok/s | 95 % interval |
|---|---:|---|
| **Served: 40 pairs of requests (14.1)** | **+2.8 %** | 1.4 to 4.3 |
| Savings measured in served cycles, acceptance replayed on fresh prompts (14.1) | +3.2 % | 3.1 to 3.3, the error of the savings alone |
| Replay on 24 fresh prompts, savings measured on one Mac (14.3) | +3.2 % | 2.8 to 3.6 |
| top_p 1.0: replay on 16 training prompts, savings measured in served cycles (14.4) | +3.1 % | 2.7 to 3.4 |

### 14.1 Served

**Against the whole vocabulary: +2.8 % tok/s** (95 % interval 1.4 to 4.3), the geometric mean of the ratios of 40 pairs of
requests of 640 tokens, its interval by Student's t on their logarithms. Each pair is one prompt and seed, decoded with
and without the shortlist in one process, the order balanced; four launches, unthrottled, measured at the client. The
shortlist was faster in 29 pairs, and the +3.2 % that the replays had projected lies inside the interval.

| | tok/s, pooled | tokens per cycle | gap between pieces of text, p95 / p99 / longest |
|---|---:|---:|---:|
| whole vocabulary | 111.4 | 2.171 | 24.5 / 26.4 / 52 ms |
| shortlist | 114.6 | 2.142 | 23.8 / 25.6 / 47 ms |

By kind of prompt, where so few pairs are only indicative. The intervals of the two long lengths include 0:

| | code, 12 pairs | prose, 12 | 4.6K tokens, 8 | 16.6K tokens, 8 |
|---|---:|---:|---:|---:|
| Gain, tok/s | +3.2 % | +2.9 % | +3.3 % | +1.7 % |
| 95 % interval | 0.7 to 5.7 | 0.1 to 5.8 | −0.9 to 7.6 | −2.7 to 6.4 |

**What one draft saves.** In 18 other requests of 640 tokens a coin chose the path of every block: the whole vocabulary
(40 %), the shortlist (40 %) or the shortlist with its head forced to the whole vocabulary (20 %). A fit over 3,406 cycles
at top_p 0.95 and 1,648 at 1.0 compares the times between cycle starts within each request, at equal width, misses and
path of the block verified. Milliseconds saved per draft (95 % interval):

| | top_p 0.95: head over the list | over the vocabulary | top_p 1.0: list | vocabulary |
|---|---:|---:|---:|---:|
| Served cycles | **0.759** (0.732 to 0.785) | 0.332 (0.292 to 0.372) | 0.645 (0.628 to 0.662) | 0.274 (0.221 to 0.327) |
| Whole drafts, one Mac | 0.738 | 0.362 | 0.589 | 0.212 |

With these savings the acceptance of 14.3's replay gives **+3.2 %**: a served price on a replayed acceptance, not a
measured speed. The cycle that verifies such a draft shows no clear change at top_p 0.95: −0.018 ± 0.015 ms behind the
list's head, −0.007 ± 0.018 behind the vocabulary's (standard errors). Counting these in gives +3.3 %.

- **Build** of the pairs and of the coin: main at 762b5238 with the shortlist and, for the measurement only, a switch
  between the paths. Later changes to one stream's decode (docs/design.md section 6) are in neither arm: the draft steps
  that bb72c417 joined, the verify folds at 3 to 5 rows and the draft's keys made beside the verify's gather.
- **A first run of the 18 requests was void** by a rule set beforehand: shaders were compiled within 100 ms of a counted
  request, for the next prompt's prefill. No rate or saving was computed from it. The numbers are from its only repeat,
  on a build that has those kernels ready at load.

### 14.2 One recording scores every list

- **Why it works:** the hidden rows of a block do not depend on the tokens it drafts. A drafted token enters later rows
  only through the Markov bias and the confidence head's term for the previous token, both products with its embedding
  row. So q of any list, the overlap Σ min(p, q), the law of a rejected draft, proportional to (q − p)+, and the
  confidences behind it can be recomputed from stored values: the hidden rows (BF16) of a block at every position of a
  text, and the target's p.
- **Replayed** as in docs/ops.md ("One request alone: drafting by survival"), each list with its own q and widths, with
  the cycle times of the recorder's build. That build, main at 4fb53aa7, is older than the one of 14.1: at depth 4 it
  still computed the keep rule's width beside the confidence head, and its sampler was slower. So the tokens per second
  of the replays are not today's. The gains hardly depend on it (14.3, 14.4).
- **Checks:** with all tokens in the list the scorer reproduces the GPU's values within tolerance, and the live accept
  bits fit the recorded probabilities. A separately written implementation gave the same headline gains and intervals
  (14.1, 14.3, 14.4) and the same per-draft savings from the served cycles in 14.1, to the precision shown. It did not
  repeat every list of 14.3 and 14.5.
- **Prompts:** *training*, up to 640 tokens each: the 12 of section 5's fit, and one each in Chinese, Korean, Arabic and
  Russian. *Fresh*, up to 512 tokens each, scored once: 4 code, 4 prose, 4 with 4.6K and 4 with 16.6K prompt tokens, 8 in
  six other languages. "All" weighs code and prose 1/3 each, the two long lengths 1/6 each; other languages count apart.
- **The 8 fresh prompts in other languages** ran with thinking off at top_p 0.95 and stayed in their languages (91 to 100 %
  of the tokens with a letter). They test scripts, not a served setting: a server samples such requests at top_p 1.0
  (14.4).

### 14.3 Fresh prompts, top_p 0.95

| | All | Code | Prose | 4.6K | 16.6K | Other languages |
|---|---:|---:|---:|---:|---:|---:|
| Gain, tok/s | **+3.2 %** (2.8 to 3.6) | +2.9 % | +3.6 % | +3.3 % | +3.3 % | +2.0 % |

108.3 → 111.9 tok/s on the recorder's build, 2.214 → 2.204 tokens per cycle, inter-token gaps p95 / p99 25.6 / 26.8 →
24.8 / 26.0 ms. With 0.22 ms off every draft on both sides, for the faster sampler, the gain is +3.3 %.

The lists scored. "Entries" are the at most 320 tokens per row of section 5; without them the full sampler runs behind the
head. "Saved" is per draft, on one Mac, before the kernels were in the cycle: the tail of a draft (head, gather, loop,
confidence head) against today's, standard errors at most 0.004 ms. "Equal cost" is the change if nothing were saved:

| List | Saved, ms | Gain | Equal cost | Other languages |
|---|---:|---:|---:|---:|
| 49,152 ids, else the vocabulary | 0.490 | +1.9 % | −0.4 % | 0.0 % |
| 49,152 ids and 1,024 places for the text's own tokens, else the vocabulary | 0.472 | +2.1 % | −0.2 % | 0.0 % |
| The vocabulary, entries | 0.380 | +1.8 % | −0.1 % | +2.0 % |
| **49,152 ids, else the vocabulary; entries (the shortlist)** | 0.767, else 0.380 | **+3.2 %** | −0.5 % | +2.0 % |
| 49,152 ids, the text's own tokens, else the vocabulary; entries | 0.737, else 0.380 | +3.4 % | −0.3 % | +2.0 % |

93 % of the drafts for code, prose and long prompts scored the 49,152 ids. In other languages none did; their gain comes
from the entries alone.

### 14.4 top_p 1.0

Requests with thinking off always sample at top_p 1.0, others unless they name another value. A second recording of the
16 training prompts scores the shortlist there. **It is a diagnostic,** as the choice had seen these prompts. Nothing was
tuned on it, and the bar was set before: at least +1 %, no kind of text below −1 %.

| | All | Code | Prose | 4.6K | 16.6K | Other languages |
|---|---:|---:|---:|---:|---:|---:|
| Gain, tok/s | **+3.1 %** | +3.3 % | +3.2 % | +3.1 % | +2.4 % | +1.4 % |
| 95 % interval | 2.7 to 3.4 | 3.1 to 3.4 | 2.6 to 3.7 | 2.9 to 3.3 | 1.5 to 3.3 | 1.2 to 1.6 |

107.0 → 110.3 tok/s on the recorder's older build (14.2); with 1 ms off every cycle the gain is +3.2 %. At equal cost the
change is −0.15 % (−0.5 to +0.1). The long lengths have two prompts each. On the same recording, with the same cycle
times, section 5's one-stream rule gains +4.2 % (2.3 to 6.1) over the rule before it.

### 14.5 What did not work

Short lists, at equal cost, on the fresh prompts (other languages in brackets):

| List | 4,096 | 8,192 | 16,384 | 32,768 |
|---|---:|---:|---:|---:|
| Most frequent tokens | −20.4 % (−40.1) | −13.7 % (−38.8) | −8.2 % (−35.6) | −1.7 % (−33.1) |
| Tokens of the context, recently likely ones, then frequent ones | −8.1 % (−17.2) | −5.4 % (−16.4) | −3.3 % (−14.2) | −0.8 % (−12.8) |
| Chosen per row by a first pass of rank 256 | −7.3 % (−8.0) | −4.3 % (−4.7) | −2.2 % (−2.9) | −1.0 % (−1.4) |

At 32,768 ids a draft would have to save 0.74, 0.56 and 0.60 ms for +2 %. The first pass's own cost was not measured.

**The entries lose almost nothing.** They are picked from exact logits, so no language is shut out beforehand, though
single tokens can still be missing. A nucleus has 6 tokens at the median; 3.8 % have more than 320 (1,200 training rows).
The logits do not show the Markov bias: without the 64 successors the mean overlap falls by 0.014 to 0.056, with them it
changes by −0.004 to +0.005.

### 14.6 The choice

- **Rule:** the simplest list within 0.5 points of the best that gains at least 2.5 % itself on the training prompts. List,
  thresholds (0.47, 0.225, 0.3025) and prices were fixed; then the fresh prompts were recorded and scored, once: +3.3 %
  (2.9 to 3.6). With section 5's thresholds, which the cycle uses, it is the +3.2 % of 14.3.
- **Changed after the first training scores,** before the fresh prompts were recorded: the first plan had only lists
  without entries. Its rule would have taken the 49,152 ids with 1,024 places for the text's own tokens (+2.6 % on the
  training prompts at the prices of that time, +2.1 % at the later ones). Entries had been scored but had no price. They
  showed no loss, so they became candidates before the second price run.
