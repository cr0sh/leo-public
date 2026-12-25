# Leo design

Rust + MLX TP inference runtime for DeepSeek-V4.1-Flash (serving 1214) on two Mac Studio M5 Ultra over TB5 RDMA.
Leo is a standalone runtime. Some historical measurements and reduced-model fixtures below came from an earlier
internal runtime ("the reference runtime"). `omlx:` = oMLX v0.8.4 (https://github.com/jundot/omlx, commit `bc55984a`).

The two Macs are called host-a (rank 0) and host-b (rank 1, the build and lock host) below. Host names, addresses
and paths of a given installation live in its `leo.toml` (docs/ops.md section 1).

## 1. Done means
1. **The numerical regression gate passes** against a pinned Leo build on the served checkpoint (section 5).
   Rank 0 and rank 1 are bit-identical in every state and token. Fusion, reordering, tiling and chunking are
   allowed; lowering precision or adding quantization beyond the checkpoint is not.
2. **Decode speed:** ≥ 90 tok/s in the in-rank harness and ≥ 88 tok/s over HTTP, with a 128-token prompt. The
   reference runtime measured, for comparison, 92.5 tok/s (its fused decode block) and 90.5–91.5 tok/s (its plain
   decode) in its harness, and 88–90 tok/s served. This is plain decode's target: plain decode (`leoctl serve --
   --decode plain`) and d1 (token-identical to plain) meet the HTTP target (measured 2026-12-01: plain 91.67, d1
   94.05 tok/s; an earlier acceptance run the same day: plain 91.51). The serving default, DSpark d5 (item 7), does
   not on this 128-token filler prompt, by design: the draft is accepted for only about 2 tokens per cycle on filler
   prose, so d5 trades a few % there (same session: HTTP 87.53 tok/s, runs 82.6–91.6; harness 84.46 vs plain 89.37)
   for the large gains on code and GSM8K (design decision 2026-12-01, on the measurements of item 7). All medians of 5
   timed runs, 256 tokens, streamed with logprobs.
3. **Prefill speed:** time to first token within 15 % of the recorded served baseline for plain decode:
   2,048 tokens 0.99 s, 16,384 tokens 6.59 s, 131,072 tokens 75.6 s.
4. **Leases:** `leoctl` admits scoped work under a committed lease epoch ([docs/leases.md](leases.md)).
5. **Persistent weights:**
   - `leoctl hold` keeps the rank weights resident;
   - a relaunch attaches with no reload;
   - launch → ready is measured, target ≤ 6 s (the reference runtime: 11.2 s).
6. **Serving and failure:**
   - OpenAI-compatible HTTP: `/v1/models`, `/v1/completions`, `/v1/chat/completions`, streamed and not;
     `/v1/models` advertises `input_modalities` (`["text", "image"]` when the vision encoder is loaded, the default for 1214);
   - a killed peer ends both ranks within the spin bound;
   - `leoctl stop` leaves no rank process on either Mac.
7. **DSpark (speculative decode, greedy and sampled) at depth 5 is the serving default** (design decision
   2026-12-01):
   - `leoctl serve` decodes greedy (`temperature: 0`) requests with DSpark at depth 5; `leoctl serve -- --decode
     plain` and `-- --decode d1` are one flag away (`leo-rank --decode`, docs/ops.md section 6). Sampled requests
     (thinking mode included) use DSpark's speculative sampling in the `d<K>` modes (docs/dspark.md "Speculative
     sampling"): each token distributed as plain sampling's; greedy decode is unchanged. A sampled request drafts 4 deep
     when it runs alone and 3 deep beside others, and chooses how many drafts to verify by their estimated survival; alone
     and at a temperature of at most 1 its drafts come from a short list of tokens per row (docs/dspark.md section 5,
     "Drafting by survival" and "Shortlist"). In groups of two to eight the depth and the choice serve +2.35 % speed over
     the rule before (95 % interval 1.64 to 3.07, average of eight cells, 2026-12-25; docs/ops.md section 8); at eight
     short streams no gain is shown.
   - d1 is token-identical to plain greedy decode. d5 uses wide-tile verify projections: its verify GEMVs
     (R ≥ 5) are not bit-identical to plain decode, so its greedy tokens may diverge from plain's.
     Rank 0 = rank 1 holds in every mode.
   - At B = 1 without prefix hits, served greedy output equals `leo-rank bench`'s output of the same mode bit for
     bit (identity, regression and workload prompts; docs/ops.md section 8). Under load, see "Serving" in section 5.
   - ΔNLL of d5 against plain decode (teacher-forced, verify blocks of R = 6 against plain decode, 95 % paired
     bootstrap over tokens, 10k resamples: the reference runtime's bit-breaking method; measured 2026-12-01, two
     Macs):

     | Set | Tokens | ΔNLL | 95 % interval |
     |---|---|---|---|
     | primers p1 / p2 / p3 | 6144 | +0.0154 / +0.0181 / +0.0011; pooled +0.01151 | [+0.00854, +0.01453] |
     | code (humaneval + mbpp) | 2910 | +0.00056 | [−0.00036, +0.00152] |
     | GSM8K | 2229 | +0.00311 | [+0.00136, +0.00496] |
     | the reference runtime's bit-breaking text set (its −0.0027 result) | 8192 | −0.00265 | [−0.01048, +0.00529] |

     On that text set Leo matches the reference runtime's recorded plain and d5 NLLs to 6 digits. For the code and
     GSM8K sets the forced text is plain greedy's own continuation (up to 384 tokens), and d1 equals plain there
     (40/40, 20/20; primers 3/3).
   - Served speed (tok/s; the reference runtime's served formula, per request (n − 1) / (t_last − t_first), median
     over requests; 20 prompts per set, up to 512 tokens), measured 2026-12-01 in one session (a default serve, a
     `--decode plain` serve, and the harness through the same formula over its records):

     | Workload | Leo served d5 (default) | Leo served plain | Leo harness d5 (same session) | reference served d5 (folded draft stages) | reference harness d5 |
     |---|---|---|---|---|---|
     | code (humaneval + mbpp) | 163.3 (HumanEval 171.0, MBPP 156.9) | 89.0 | 161.4 (HumanEval 167.2, MBPP 149.0) | HumanEval 149.4, MBPP 138.0 | 160.84 |
     | GSM8K | 134.1 | 88.3 | 129.3 | 120.3 | 128.06 |
     | filler, 128-token prompt | 84.5 | 88.3 | 84.46 (bench timed runs, 256 tokens) | 79.6 | – |

     Served d5 is above the reference runtime's served numbers on every row (HumanEval +14 %, MBPP +14 %, GSM8K
     +11 %, filler +6 %) and at or above Leo's own harness (served pooled: code 167.4, GSM8K 134.1). The reference
     runtime's served table is of its folded-draft-stages build; it never served the wide-tile verify build. A
     same-session harness comparison: Leo d5 167.74 / 134.2 (code / GSM8K), the reference runtime 163.32 / 130.5.
     Method differences: the reference runtime's client ran on rank 0's host against its loopback and biased EOS on
     the filler; Leo's runs on host-b through the `ssh -L` forward, with logprobs on and no bias (every filler answer
     ran its 512 tokens).
   - TTFT, default vs plain in the same session (2K: median of 3; 16K and 128K: 1 run each): 1.025 vs 0.999 s,
     6.94 vs 6.37 s, 48.14 vs 47.46 s; all within item 3's bound (reference + 15 %: 1.216 / 7.48 / 62.7 s).
   - Launch → ready with the draft: 5.40–5.62 s over 4 default launches (`--decode plain` 5.49 s); rank `load_s`
     4.33–4.97 s (item 5's target ≤ 6 s holds).
   - Memory on host-b: available after the load 71.9 GB with the draft vs 83.1 GB plain (`init.json`). The same
     session saw free + inactive memory fall to 18.2 GB (d5) and 21.3 GB (plain) during the 128K prefill, below the
     24 GB floor (host-a 21.7 / 24.2 GB). The cause was MLX's unbounded buffer cache (28 GB in one 128K prefill, 37 GB
     over a served session), fixed with a 20 GB cache limit (TTFT 16K +0.6 % / +1.3 %, 128K −0.8 % / −0.5 %) and a
     request-time guard (HTTP 413) backed by a periodically refreshed idle memory sample from both ranks.
     Numbers: docs/ops.md section 8, "The 128K prefill's memory".
8. **Prefix cache, checkpointed segments, with SWA Bounded Replay** (docs/ops.md section 6, "Prefix cache"):
   - A stored segment is a full 4096-token block (`leo_model::PREFIX_BLOCK`) or the one unit-aligned tail of a request
     (`PREFIX_UNIT` = 128 tokens, a multiple of every compress ratio, so no compressor row is pending at a checkpoint).
     It stores only the KV-source layers' compressed global KV and index rows of its tokens: 3,645,440 bytes per rank
     per full block (890 B/token). The SWA windows and Engram history are omitted. Prefill records only completed
     block ranges; insertion reads those ranges, and the tail `[nB, floor(ctx / 128) * 128)`, from the live cache at
     request end. The token-chain key includes the format, weights layout, config, build ID (the sha256 of `leo`,
     section 2), block size, TP rank and size. The global-only, checkpointed format (v3) invalidates older files.
   - Rows are causal, so the first `k` rows of a segment are valid for any prompt that shares its first `k` tokens.
     Every segment therefore carries a checkpoint key every 128 tokens (`ck(n, j) = sha256(key_{n-1} || tokens of the
     block's first j units)`; the last one is the chain key of a full block, unchanged). A segment is stored under its
     last checkpoint; the shorter ones are aliases (persisted in the file header, indexed in memory), and a hit cuts the
     segment's rows at the checkpoint. A hit therefore ends at any multiple of 128 up to `floor(ctx / 128) * 128`
     (at least `MIN_HIT` = 128), not only on the block grid.
   - A hit follows the encoder prefix-hit rule in [SWA Bounded Replay](https://arxiv.org/html/2609.19969#S3.SS2.SSS2).
     For a restored prefix ending at `P`, replay `[P - 128, P)` at the original positions, then process the suffix.
     `P` may be off the 4096 grid (a multiple of 128 never lets the window cross a grid line). At query position `i`,
     SWA sees only `[max(P - 128, i - 127), i]`. Replay uses the restored causal global KV/index rows without rewriting
     them; only the suffix appends global rows. Replay rebuilds the SWA KV and mapped Engram history and supplies DSpark's
     draft taps.
     The replay rule, its window and the restored rows are the on-grid ones; the one difference from an on-grid hit
     is where the suffix is cut into chunks, which changes rounding only. There are two cuts:
     - *on the grid*: the replay is a chunk of its own, the first suffix chunk runs to the next grid line and later
       chunks are the cold chunks;
     - *from the hit*: the replay and the first 4096 new tokens are one forward of 4,224 rows, and the chunks after it
       are 4096 rows each, counted from `P`. That forward reads the restored rows and compresses and appends only the
       rows from `P` on. This makes one or two chunks fewer than the grid, whose replay is a chunk of its own and whose
       first suffix chunk is partial.

     `leo_model::hit_origin` picks the cut. From the hit: a text hit at `P` >= 65,536, off the grid, with at least 4096
     new tokens, when they make an even number of chunks. Chunks run in pairs, each hiding the other's rank sums; one left
     over runs without a partner and exposes its sums, which costs about what the saved chunks gain, or more. For example,
     after a hit 2048 past a grid line, 5000 new tokens are two chunks and are cut from the hit; 10,240 and 12,288 are
     three and stay on the grid. The last chunk counted from the hit must also have a row per 512 tokens of the context,
     unless it is whole. A shorter one would leave the tensor-unit attention, which decodes every compressed row up to the
     chunk's end, for the kernels that round the softmax weights to bf16. The shortest last chunk is thus 137 rows, and
     every chunk of such a prefill takes the tensor-unit path at both compress ratios, up to the longest context.

     Memory (2026-12-24, two Macs). The criterion, set before the run: the cut from the hit raises neither MLX's active
     peak nor, by more than 0.3 GB, the drop in available memory (with half the file cache counted as available). It was
     **missed on the peak by 0.12 GB**: 5.97 against 5.85 GB with three requests at once, about 8K new tokens each on
     129,024 and 161,280 cached, at the 4 GB cache limit; probably the first forward's 128 extra rows. The drop is
     undecided: repeats of one cut differ by up to 1.3 GB. The cut is used all the same, because the admission price
     (`MemoryGuard`) covered it: at 112,640 cached, 5,000 to 16,384 new tokens, one request at a time and the 20 GB limit,
     the price was 25.0 GB and the most used 24.2 GB (on the grid 22.7 GB; sampled every 2 s, so a short peak can be
     missed), and at least 34 GB stayed available. Counted every 3 ms, 16,384 new tokens there lowered the counted figure by
     5.90 GB beyond the cache, 0.87 more than the price, with at most 3.99 GB really taken (docs/ops.md, "What the 20 GB
     entry misses"). Hits past 131,072 tokens, to the end of a 1M context, were measured at the 4 and the 20 GB limit since and
     have prices of their own ("Hits past the envelope" and "Prompts up to 1M tokens", there). Not measured from the hit: 12 and
     8 GB limits, vision.

     Counting from the hit computes the same formula, and no stored or intermediate format gets fewer significant digits.
     But some kernels are chosen by a chunk's size, so some rows take another existing path (read from the code,
     2026-12-24):
     - *long products*: with few rows MLX splits each sum into more fp32 parts, so the replay's rows and those of a short
       last chunk add the same terms in another order. These are the products of 5,120 inputs (`wq_a`, `wkv`, the shared
       expert's `w1` and `w3`, the router, the compressor, the indexer's `weights_proj`, the draft's `wkv` over the
       prompt), the indexer's `wq_b` and its key projection;
     - *index scores*: the last query group of a chunk, if it has under 64 rows, is scored off the tensor unit. That kernel
       sums the heads as a tree instead of in order. A head's dot is the same exact sum in both when the query and the
       key fit int8, which nearly all do (docs/kernels-prefill.md, "Leo's int8 scorer"). For the others it is added up 8
       terms at a time instead of 16, before it is rounded to bf16. The cut decides which rows are in that group. Past
       262,144 compressed rows every row is scored on the tensor unit, under either cut;
     - *attention*: a grid chunk with fewer rows than one per 512 compressed rows takes the kernels with bf16 softmax
       weights. This is the replay (at ratio 1, and at ratio 2 past 131,072 cached tokens), and a short first or last
       piece of the suffix. From the hit, all these rows take the tensor unit's fp16 weights, as in every full chunk:
       more significant digits, but a smaller exponent range, so the smallest weights lose digits or become 0. The
       condition on the last chunk rules out the reverse;
     - *the Engram projection* runs once per distinct id tuple of a chunk, so its kernel follows their number and not the
       rows. A chunk with only a few distinct ones (a long run of one token) takes a small-chunk kernel, under either cut.

     A grid chunk of under 65 rows can take further small-chunk kernels; no chunk counted from a hit is that short. In
     chunks of 65 rows and more, every operation not named here adds its terms in the same order whatever the chunk.

     The cut depends on the agreed hit, the context's length and whether the request has images, and on nothing else, so
     the same request on the same hit rounds alike under any load. Blocks are stored on the absolute grid under both
     cuts. The two cuts of one suffix store rows that round differently; a block's lineage keeps them apart as it does
     warm from cold ones.
   - Hits are approximate relative to a cold prefill; the two ranks must still be bit-identical.
     Cold prefill at B = 1, the regression gate and single-request served-vs-bench equality without hits are unchanged.
     Leo runs the same replay rule through all layers on a hit; it does not enable the report's separate
     decoder-tail truncation policy.
   - Design decision (2026-12-07): retain the official 128-token replay window without requiring ±0.005 nats/token
     against cold or a strictly monotone sweep across lookbacks. On two Macs, pooled symmetric ΔNLL was −0.0345
     [−0.0459, −0.0237] (95 % interval), with −0.0074 on cold-generated text and −0.0616 on hit-generated text.
     The matched sweep at 128 / 512 / 1024 / 2048 / 4096 was −0.01864 / −0.00598 / −0.00208 / −0.00278 / 0.
     Full-span controls, rank identity, QET and no-hit serve/bench equality still hold. Payload shrank from
     6.35 to 3.65 MB per rank per block; median hit TTFT rose from 240 to 336 ms, with no established change in
     cold TTFT (measurement and limits in docs/ops.md, "Prefix cache").
     The waiver is scoped to that measurement: hits at `P` = 4096. Off-grid hits are gated separately (docs/ops.md,
     "Prefix cache", "Sub-block hits"): against cold, with a full-span lookback they must be exact when the suffix is
     empty and within ±0.005 nats/token when it is not (chunk rounding is the only difference); at the 128 window they are
     reported next to the on-grid figure above.
   - Rank 0 plans from its own index at admission (full blocks, then the checkpoints of the first missing block from
     the top) and sends the plan, a token count, in the request's `Admit` (section 2); every rank loads the planned
     segments, validates `parent_state_id` lineage (`state_id = sha256(parent_state_id || payload)`), cuts the last one
     at the checkpoint, and votes on the longest common coherent chain across ranks; the partial element's vote word
     is its state ID combined with the kept rows, so ranks agree on both the generation and the length. A miss,
     corruption, a missing alias or a differing generation on one rank costs hits, never a desync. Two requests
     sharing a prefix that run at once both miss on it: each one's plan was made before the other's insert. Each rank
     stores a full copy of each segment: the global KV cache is replicated, there is no TP half.
   - Two tiers per rank (`leo-rank` `prefix/store.rs`): host memory (default 4 GiB, off the memory guard) and SSD
     (default 64 GiB, `<data>/prefix-cache/<layout sha>/rank<r>/`, checksummed files written asynchronously),
     both LRU. A writer thread drains every new segment to SSD on its own (bounded: dirty blocks in memory share
     its budget, those evicted before their write are held up to a spill bound, a full disk or failed write
     retries with a backoff); a clean stop writes what is left within its deadline. A start indexes SSD and checks
     the headers before serving, so a same-build restart hits, also below the block grid. Every new build starts
     empty, and its janitor deletes other builds' files. Reported as `usage.prompt_tokens_details.cached_tokens`;
     restart reuse as `reopened_tokens`.
   - Segments come from standalone prefills, including the newly computed suffix of a hit (a straddling block's rows
     are read from the live cache: the restored part plus the new part). The lineage links each segment to the actual
     generation it used. A new tail removes older tails of the same request chain whose own key is one of its
     checkpoints, so a growing session keeps one tail.
   - A batched prefill captures no block ranges and needs no cached rows: a part is the sequence's whole remaining
     context of fewer than `PREFIX_BLOCK` rows, starting on the chunk grid, so it never completes a block (its
     tail is still stored when the request ends, from the live cache). Full chunks run as standalone prefills and are
     captured as before. A sequence whose plan restores from the prefix cache (plan > 0) prefills alone (restore,
     128-token replay, suffix) and never joins a batched pass, even if the restore vote later reduces the hit.
   - Reply tokens are not cached: the next prompt shares the previous prompt, not its decoded reply (offline estimate
     2026-12-12: caching the decoded rows would add under 1 % of context tokens on an agent trace, none without tools,
     where the chat template drops earlier reasoning).
   - Image requests use the same cache. Each image span's position and identity (the caller's digest of the
     image and its recipe) are keyed into the block chain from the span's start on (text keys are unchanged), so a
     hit never crosses an image it was not stored with. A hit at `P` needs projected rows only for spans ending after
     `P - L`, `L = window + Engram depth` (`StepModel::image_row_lookback`; 131): the replay and the n-gram mask reach
     that far. Rank 0 submits optimistically with the rows it has; when the plan (or, after the restore, the voted
     hit) is below `max(end + L)` over the spans sent without rows, the request ends with `vision::ROWS_NEEDED`
     before any token, on both ranks at a tick boundary, and is resubmitted once with all rows. An image covered by
     the KV cache outside that lookback is therefore not encoded again. Image requests prefill alone, one chunk per
     slice, with every provided row on every slice; images may sit anywhere in the prompt.
9. **Batched serving** (section 4, "Batched decode" and "Batched DSpark"; docs/ops.md section 8, "Batched serving"
   and "Batched DSpark serving"): the B = 1 decode path is unchanged (items 1 and 7). Measured 2026-12-05
   (docs/ops.md section 8, "Batched DSpark serving"): batched DSpark beats DSpark requests taking turns from 2 streams
   on (geometric mean 1.24× per stream at 2, 1.71× at 6) and batched plain at every count to 8 (1.27× at 6, 1.04× at
   8). The 80 × 6 = 480 tok/s goal is not met: at 6 streams 36-40 tok/s per stream served and 142-156 aggregate
   (code, GSM8K, thinking), 59.5 per stream in steady state on code; the best served aggregate is 167.1 tok/s
   (thinking, 8 streams). Batched plain alone (2026-12-04) reached 118-143 aggregate at 6 streams.

**Not in scope:**
- the long-context decode scans (the wide index and NAX decode variants, both off);
- a per-sequence batching policy (by measured
  acceptance, say) and depth 0 in a batched DSpark cycle (section 4, "Batched DSpark"); more than 8 streams run
  (split into groups) but are not measured;
- daemonization.

## 2. Key technical choices (fixed)
- **MLX binding: our own thin C++ shim (`cxx` crate).**
  - It links MLX 0.33.0, built from the pinned source by `leo-mlx-sys`'s build.rs as a static library (JACCL
    included; cached in `~/.cache/leo/mlx`). The default `mlx.metallib` is embedded in each MLX-linking binary and
    loaded from memory through a small documented build-time patch to MLX (`crates/leo-mlx-sys/mlx-patches`), so no
    MLX file is needed at run time.
    Another patch adds opt-in Metal command-buffer and JACCL trace hooks; the hooks are unset in normal runs.
    A compatibility patch keeps small FP32 matmuls off the new wide GEMV path so prefill gating keeps its
    existing summation order. It changes neither the operand types nor the FP16/BF16 dispatch.
    The JACCL mesh patch adds the no-progress timeout and fatal exit described below. Another lowers the size from
    which JACCL takes both links to one row of a rank's logits.
  - The shim exposes `mlx::core` ops, arrays, streams, `fast::metal_kernel` (`mlx/fast.h:99`) and
    `distributed` (JACCL).
  - Never use another MLX version or other MLX build options. `mlx-rs`/`mlx-c` are not used: they build MLX
    their own way, pin other versions, and cannot host Leo's custom primitives.
- **The TpAllSum transport, the fused decode window and the Engram reader are Leo's own C++ and Metal** in
  `crates/leo-mlx-sys/cpp/tp/` (`transport`, `rdma_common`, `all_sum`, `window_kernel`, `engram`, `tpc.metal`,
  `tpc_shared.h`, `stats.h`), first written for the reference runtime and maintained here; the prefill's Engram
  staging (`engram_stage.h`, docs/ops.md "Engram rows staged ahead of the layer") was added here, and so was its
  carry of the next prefill slice's first reads into the slice before (docs/ops.md "Engram reads carried into the
  next slice").
  - `tpc_kernels.metallib` is built in `build.rs` (`xcrun metal`, on the build host).
  - The JIT prefix is MLX's own `metal::utils()` (what `CustomKernel` prepends), called through the shim from the
    static build; its sha256 is checked against the pin in `kernels/manifest.json` and logged.
- **The oMLX native C++ kernels the prefill path uses** are compiled into the shim from
  `omlx:custom_kernels/*/csrc` without their nanobind `bindings.cpp` (`crates/leo-mlx-sys/cpp/omlx/`).
- **Kernel sources are recorded artifacts.** Each one is recorded with its call arguments under `kernels/omlx/`,
  `kernels/fused/` and `kernels/manifest*.json`, and loaded with `include_str!` (docs/kernels.md says how they were
  recorded). The decode path is the fused decode block: folded projections and the regrouped up-projection.
- **Async runtime and HTTP:** tokio + axum.
  - Language-model MLX work runs on one dedicated OS thread per rank at QoS user-interactive. The transport
    needs one encoding thread (`crates/leo-mlx-sys/cpp/tp/transport.h`). With vision enabled, a second MLX worker
    on rank 0 owns and evaluates the vision encoder on its own stream. Only projected BF16 row bytes leave it.
  - Rank 1 serves no HTTP. It reads a TCP control channel from rank 0 (framing and conversation in
    `leo-engine/src/control.rs`):
    - Rank 0 sends `Hello`, then one `Tick` per engine tick (section 4, "Several requests in flight"), and
      `Shutdown` at a clean end, with no sequence running.
    - `SampleMemory { id: u64, give_back: bool, trim: u64 }` asks rank 1 for its local available-memory sample between
      ticks, with no sequences running or being admitted; with `give_back`, after it gave its file cache back; with a
      `trim` above 0, after it cut its MLX cache to that many bytes. It does not advance the tick counter or change the
      digest.
    - `Tick { t, digest, admit, cancel, work, gap_us, throttle, ahead }`: `t` counts 1, 2, 3, … consecutively; `digest`
      is rank 0's `SetDigest` of its set of running sequences after tick `t − 1`; `admit` the requests joining the set
      (`Admit { request, plan: PrefixPlan, throttle }`); `cancel` the sequences ending as cancelled before the
      work; `work` is `Idle`, `Prefill { id, tokens }` (one slice) or `Decode { ids }` (one decode step or DSpark
      cycle of each listed sequence); `ahead` the next two requests in line, a hint (section 4).
    - No lookahead: rank 0 sends tick `t` after it ran tick `t − 1` and before it runs `t`. Rank 1 reads only
      between ticks.
    - **Desync check:** rank 1 compares each tick with its own set (the counter, the digest, new admitted ids,
      running cancelled ids, the work's ids and phases, a slice on the grid and within the context) and fails with
      "desync at tick t" on any difference; the serving process then aborts the collective and exits, and rank 0
      fails on the closed channel or the collective. `Shutdown` with sequences still running is a desync too.
    - `Throttle { watts: Option<u16> }` is a power target in GPU watts per Mac (None: unthrottled): in `Admit` the
      target the request started under (its rows' label), in `Tick` the engine-wide target of that tick.
    - `gap_us` is the rest both ranks take before the tick's work once their GPU queue has drained. Rank 0's power
      controller decides it; it is 0 unthrottled. The controller's sleep ratio stays on rank 0 and reaches rank 1
      only as these gaps.
    - **The back path:** after the Hello, rank 1's report thread sends `Report::Power { energy: Option<Energy> }`
      every power window (~1 s). The model thread queues `Report::Memory(MemoryReport { id, available })` with
      the sample id and available bytes, without waiting for the writer. The writer closes the report half of the
      channel on a write error or timeout. For a tick that admits image requests, the model thread also queues
      `Report::ImageReady { t }` once it has validated and received every image frame of tick `t`; failing to queue
      it is fatal. Rank 0 reads all three on a separate thread and bounds its wait for a memory reply to two seconds
      (missing samples leave the previous budget in place) and for an image acknowledgement to the image I/O timeout
      (a missing or stale one stops the engine before the tick is applied).
    - Power control and pacing are described in `docs/ops.md` section 12.
- **Chat format: behind one interface, `leo_server::ChatFormat`.** Everything model-specific about
  `/v1/chat/completions` (request conversion, the prompt, the stop/EOS ids and `max_tokens`, parsing the output into
  reasoning, content and tool calls) sits behind `ChatFormat` and its per-request `ChatParser` (section 4). DeepSeek
  V4.1 through DeepSeek's official deepseek-recipe 0.2.0 crates (`leo-rank/src/chat.rs`, `DeepseekV41Chat`) is the
  only implementation, and leo-rank the only crate that depends on deepseek-recipe: no recipe type reaches
  leo-server or leo-engine, and the OpenAI JSON at the HTTP edge is Leo's own. Future non-DeepSeek models add a
  `chat_template` (Jinja) implementation of the same interface; none exists now. Rank 0 does all of it; rank 1
  still receives token ids and sampling values only.
  - deepseek-recipe 0.2.0 turns on the `tokenizers` crate's `http` feature (hf-hub, ureq, rustls, ring)
    unconditionally. Leo never downloads anything with it; those crates are in Cargo.lock only because of that.
- **Weights:** come from the pinned HF snapshot (served: `deepseek-ai/DeepSeek-V4.1-Flash-1214` @
  `8108c1f477ea07125394e8be834696f6f9b13cfe`; `deepseek-ai/DeepSeek-V4.1-Flash-1017` @
  `08c8657f02291e11b6f6b63e0e16014f8e748518`, same layout, is kept for rollback, docs/ops.md section 4),
  converted by Leo (`leo-shm::hf`) straight into the held segment; no pre-sliced checkpoint dir exists.
  - Conversion: renames (`X` → `language_model.X`, `.scale` → `.scales`), rank slicing, expert stacking, FP8 scale-row
    repeat (×32, cut to the rows) and byte reinterpretation (FP8/FP4 as U32). The only arithmetic is the FP8 → BF16
    dequant of `attn.wo_a`, exact (bit-identical to MLX's). The draft is the snapshot's `mtp.*` tensors. Vision, aligner
    and the Engram tables are not in the segment (Engram is read from SSD, below). Vision is read from the snapshot
    on rank 0 (leo.toml's `hf_snapshot`) and paired with the model directory by provenance: same repository,
    revision and per-file hashes (docs/vision-serving.md).
  - Layout: the 1566 `(name, dtype, shape)` rows in `leo-shm/src/hf/layout-dsv41-tp2-dspark.tsv` give the segment's
    tensor order. It is V4.1's canonical layout, taken from the legacy file segment (whose order was MLX's hash order)
    so that content hashes compare across the two. It depends on the architecture and TP size, not the weights. A new
    architecture needs a new layout file, with a generated canonical order (e.g. sorted by name), not an MLX save order.
  - Provenance: the manifest header records the HF repo, the revision, the LFS sha256 of every source file used and
    Leo's conversion version (`hf::CONVERSION_VERSION`, bumped when the conversion's output could change).
    `leo-weights` compares it with the metadata dir's `provenance.json` (written by `leo-shmd hf-meta`) and refuses
    a mismatch (exit 7): a segment from another revision or conversion version is never attached silently.
  - Load-time derived tensors (`leo-model`) are outside the segment. The draft derives an MXFP8 copy of each stage's
    `wo_a` for one stream's drafts (52 MB per rank), as every layer does for decode; a copy that does not give back every bit
    fails the load. So does a scale of the draft's `wq_a` or `wkv` outside the range in which their joint kernel is exact.
  - The KSHMW01 segment format (segment format v1, `crates/leo-shm`): a manifest TSV v1, the SCM_RIGHTS greeting,
    BYE/EOF → exit 3.
  - `leoctl hold` holds and fills the segment under a fill lease (docs/leases.md section 12): rank 1's part
    in its own process on the lock host, rank 0's in `leo lease-hold` on the other host. A holder always mlocks the
    segment after the fill and the hash, before it advertises it (no flag; a failed mlock fails the hold), and refuses
    every attach while any of the segment's pages are compressed.
  - Load policy: under an attach lease a rank maps the generation the lease is bound to (`leo_weights::open_leased`);
    every other launch loads the model dir's safetensors with MLX. Nothing falls back from one to the other.
    Refuse with exit 7 (`Refused`) if the generation is not the model dir's, the segment fails an attach or
    tensor check (greeting magic; header magic, layout version, ready state or sizes; header, embedded manifest and
    manifest file hashes; its provenance against the metadata dir's, an unreadable provenance included; for a legacy
    file-mode segment without provenance, the model dir's own files as its sources: realpath, dtype, shape, size
    and offset from their safetensors headers; a tensor missing by name), or
    loading files would leave < 24 GB or the model dir has none (a metadata dir). A segment refusal is one line: the
    failed check with both values, the segment's model dir and holder pid, and the fix `leoctl hold --replace`. Not
    reaching the holder (no socket, no greeting) is an ordinary error; holder death after attach is exit 3.
  - `leoctl hold` fills from the snapshot by default (rank 0's host converts rank 0; a sender in its `leo lease-hold`
    converts rank 1 and streams it over TCP on en4 to rank 1's holder, which checks a sha256 per tensor);
    `--model-dir D` holds a pre-sliced dir's files instead. See ops.md §4.
  - `leoctl hold` refuses while a generation is resident (exit 1) and names `--replace`. `leoctl hold --replace
    [--model-dir D] [--ttl S]` asks the resident generation's holders to release, waits for its users to end on both
    Macs, then fills a new generation as plain `hold` does (one hold path).
- **Leases:** `leoctl` admits work on the lock host under a committed epoch (docs/leases.md). A grant covers
  specific hosts, a timed-lock mode and optional attachment to a resident generation. A remote anchor holds
  its host's locks; ranks verify inherited authority before starting. A timed run excludes shared check work.
  With no epoch only bootstrap and diagnostic commands run. Begin and end require the freeze and `--frozen`
  (docs/leases.md sections 6–8); two guards protect the canonical lock names used by older builds.
- **One executable.** The ranks, the weight tools and the control tool are one multicall executable `leo`
  (crate `leo`); `leo-rank`, `leo-shmd` and `leoctl` are relative symlinks to it in the same directory, and the
  name it is started by (argv[0]) picks the tool, so process names, `ps` patterns and help texts stay the tools'
  own (`leo rank|shmd|ctl ARGS` is the same as the named forms). A rename of `leo` into place switches all three
  names at once; running processes keep their inode. The build ID (Hello, launch preflight, prefix-cache key) is
  the sha256 of the whole `leo`, so a change to any of the three tools, leoctl alone included, is a new build: it
  needs a `leoctl sync` and starts with an empty prefix cache. The first start of a newly copied `leo` takes about
  1.3-1.5 s, comparable to the separate leo-rank executable's first start; later starts of the same file stay under
  9 ms (host-b, 2026-12-11, command timing of `--help`-style starts without GPU work, 3 fresh copies each, in the
  80 W quiet hours). `leoctl sync` pays it on each host with its `--help` check of the copy.
- **Launcher:** `leoctl run|serve|stop|sync` uses ssh to the en4 aliases and no Python.
  - It sets the JACCL environment that `mlx.launch` sets for the jaccl backend (read
    `mlx/_distributed_utils/launch.py`). It unsets `JACCL_RING` and `MLX_JACCL_RING` in the rank shell: either
    name, even with an empty value, would select ring instead of the patched mesh.
  - It adds `MLX_METAL_FAST_SYNCH=1`, `MLX_MAX_OPS_PER_BUFFER=32` and `MLX_MAX_MB_PER_BUFFER=512`.
  - It checks the en4 aliases (exit 5 if missing) and that ≥ 24 GB is available on the lock host.
  - It reads `iogpu.disable_wired_collector` on every host and warns (does not refuse) for each host where it is
    not `1` (docs/ops.md); the value goes into `launch.json`/`status.json` per rank, and each rank also records it
    in `init.json`.
  - It never busy-waits.
- **TP generality:**
  - Shapes come from `Collective::size()` and hosts from the config (leo.toml).
  - TpAllSum is point-to-point and asserts size 2.
- **Two-link JACCL.** `leo.toml`'s ordered `rdma_dev = "rdma_en4,rdma_en3"` is passed through `MLX_IBV_DEVICES`
  to JACCL's mesh backend. It stripes each `all_sum`, `all_gather`, send and receive over both wires from 258,560 bytes
  per rank, one row of a rank's logits (MLX's own limit is 512 KiB; `mlx-patches/README.md`, 0006, lists what lies
  between); smaller messages use the first-listed wire (en4). TpAllSum reads the same device list (`Tp::init`, at most two):
  one link per device, each with its own UC QP, keep-alive QP, window, seq space, proxy thread and one message length
  (a UC receive takes only a message of the length it was posted for). The first link carries LL messages: every fused
  window kernel, every TpAllSum below `TPC_DENSE_MIN` rows, and the first 2/5 of a larger TpAllSum's rows; the second
  carries the rest as dense messages, raw rows with one seq trailer each (docs/kernels.md, "TpAllSum on two links").
  The per-device QP limit is 3: JACCL, TpAllSum and its keep-alive take one each on each device (6 QPs per Mac).
  `--rdma-dev rdma_en4` runs everything on one link.
- **JACCL no-progress policy.** The MLX mesh patch allows 60 s without a successful completion during an
  operation, including the wait for its first completion once empty polling detects a stall. Completions on
  either wire count, including final send completions; an idle wire cannot time out a moving operation. The
  clock is checked on the empty-poll path, not for every completion. There is no launch-time timeout setting.
  A timeout or detected completion-queue/queue-pair failure emits one fatal line in the rank log with the
  reason and progress context, then calls `_exit(6)`. Throwing on MLX's CPU stream is unsafe: MLX can store
  the exception and still run the fast-fence update, releasing GPU consumers of an incomplete result. The
  failed rank does not unwind or flush the prefix cache. The launcher keeps the first failure status and
  uses its normal peer stop (SIGTERM, then SIGKILL after 5 s if still running).

  | Mode | What can delay the next completion |
  |---|---|
  | Launch / first build | Agreement gathers follow model load and compilation. The startup memory gather can wait for prefix indexing: up to 20 s **after** the unbounded directory scan. File-mode loading and first-use compilation have no hard bound. Separate weight fill and JACCL bootstrap are outside the watchdog. |
  | Vision | Encoder initialization and deferred image encoding are outside the collective. On an image tick, rank 1 can enter work while rank 0 waits for the TCP image ACK (10 s bound). |
  | Cold / 128K prefill | Many sums and gathers, not one wait spanning the prompt (48.2 s cold 128K TTFT, one served d5 `--mem-trace` run on 2026-12-14; docs/ops.md §8). Cold Engram reads or first-use compilation can delay an individual operation. |
  | Prefix restore / vote | Both ranks load and check the planned prefix before voting. A fast hit or early miss can wait on the peer's SSD chain (up to about 117 MB per rank for 128K, no I/O deadline). |
  | Quiet-hours pacing | Decode rests up to 1 s and prefill up to 15 s, after draining work on both ranks. The prefill coordination gather finishes before the rest. |
  | Idle / drain / preemption | Idle rank coordination is TCP, with no collective running. Drain disables pacing and can finish in-flight work; shutdown and the clean-stop prefix flush follow it. |
  | Probe / bench / regression | Agreement gathers can wait for the peer's local preparation, output or hashing. In particular, configurable local-only probe sweeps before a digest gather have no hard skew bound. |
  | Xcode / Instruments | Xcode GPU capture is single-process, with no JACCL. Instruments attaches externally; a debugger suspension or profiling delay can exceed the limit. |

  Sixty seconds leaves 40 s beyond the largest deliberate asymmetric wait (startup indexing), unlike the
  10 s margin a 30 s limit would leave. It is a policy, not a worst-case bound on a filesystem, compilation
  or offline probe. Those look like a stalled peer if they prevent completions for long enough. This bound
  does not cover JACCL's TCP setup or replace TpAllSum's separate watchdog.

## 3. Project tree
```
leo/
  Cargo.toml, Cargo.lock, rust-toolchain.toml   workspace; Cargo.lock fixes the versions of its plain requirements
  leo.example.toml                              hosts, RDMA devices, lock host, model paths and runtime settings
  AGENTS.md                                     project conventions
  kernels/{omlx,fused,leo}/, manifest*.json     recorded kernel sources + call args (+ oMLX LICENSE); leo/: Leo's own kernels
  crates/
    leo-mlx-sys/   C++ shim (cxx); cpp/tp/ the TpAllSum transport, window kernel, Engram reader and prefill staging; cpp/omlx/ oMLX native prefill kernels
    leo-mlx/       safe API: Array, Dtype, ops, MetalKernel, eval/async_eval, external no-copy arrays, gpu_lock;
                   pipelines (built at a server's load), tap, stage + graph (the operator probes' hooks)
    leo-tp/        Collective; Tp (TpAllSum + keep-alive + JACCL), window kernels, Identity (one-Mac)
    leo-shm/       KSHMW01 format, client + BYE watcher, holder (scoped.rs: a lease's part), repack, hf/ (HF conversion +
                   layout), net (fill stream); cli.rs: the leo-shmd tool (repack, hf-*)
    leo-weights/   WeightSource: open (files), open_leased (the lease's segment), provenance check, safetensors
                   header checks
    leo-model/     DeepSeek-V4.1: config, load + derived tensors, Cache (+growth, snapshots, compare), decode/, prefill/
    leo-engine/    rank-symmetric loop, control channel, sampling, PrefixCache trait, pacer.rs (power control)
    leo-server/    OpenAI HTTP (axum, SSE); the ChatFormat interface (chat.rs)
    leo-obs/       shared tracing subscriber, batched OTLP traces and ClickHouse metric rows; thermal.rs (SMC fans,
                   temperatures, thermal pressure) and power.rs (IOReport GPU energy, SMC whole-Mac power)
    leo-quiet/     quiet hours: leo.toml [quiet], the override file, the effective target
    leo-paths/     Leo's config, data, state and cache dirs (XDG) and their shell forms; what the tools share about
                   hosts: host.rs (signals, ssh, atomic writes), config.rs ([[hosts]], lock_host), install.rs (sync record)
    leo-lock/      epoch, anchors and scoped lease protocol
    leo-vision/    image input, preprocessing and projected-row caching
    leo-rank/      one rank (weights, TP, model, engine; rank 0 HTTP and vision encoder); prefix/ the block cache;
                   chat.rs: DeepSeek V4.1's ChatFormat (deepseek-recipe); cli.rs: serve mode and bench, regression,
                   failtest, hello, jaccl-bench, storage-bench, probe
    leoctl/        acquire, status, request-release, segment, hold, run, serve, stop, sync, epoch, lease verify,
                   quiet, thermal (status includes the prefix cache)
    leo-check/     test dispatch, fixture staging and the local GPU check lock
    leo/           multicall binary: dispatch by argv[0] or `leo rank|shmd|ctl`; internal lease applets and CLI tests
  tools/           install/link scripts, check.sh, check-long.sh, check-vision.sh, gpu-test.sh, check helpers,
                   session/report scripts and vision_reference/ (oracle tooling)
  ops/             ClickHouse schema and Grafana dashboard
  tests/refs.lock  sha256 of the reference bundles in <data>/<kind>/<sha>/ (not in git)
  docs/            design.md, ops.md, leases.md, lease-recovery.md, kernels.md, kernels-prefill.md, dspark.md,
                   profiling.md, check-performance.md and the vision encoder, reference and serving docs
```
Outside git:
- The installed executable `leo` from `cargo install` (`~/.cargo/bin`) and its alias symlinks `leo-rank`, `leo-shmd`,
  `leoctl` (tools/install.sh), copied to the other Mac by `leoctl sync`, which records each host's absolute path of
  `leo` in `<state>/install.txt` (the aliases are its siblings).
- The config `${XDG_CONFIG_HOME:-~/.config}/leo/leo.toml` (`--config`, `$LEO_CONFIG`), synced to every host.
- `<data>` = `${XDG_DATA_HOME:-~/.local/share}/leo/`: reference bundles, workloads, prefix cache, shm
  manifests, and the reduced test model `models/dsv41-reduced/tp2-random`.
- `<state>` = `${XDG_STATE_HOME:-~/.local/state}/leo/`: `runs/<UTC stamp>-<label>/`, launch and service status, the
  locks. `~/.cache/leo/`: the MLX build cache (docs/ops.md section 2 has the full table).

## 4. Interfaces
The interfaces between the crates, as they are. An interface has no unused methods, and a change to one says why.
A trait method has a default body only where an implementor relies on it.

For test dispatch the `leo-check` executable links `leoctl::run_check`, which adds a single internal invocation
for the routine check to the ordinary client. It calls `leo_lock::Admission::try_check_share` with both inherited
lock descriptors and the peer link. A normal queued acquisition could wait behind a timed run that needs this
check to finish. The immediate try keeps that exception out of installed commands (docs/leases.md §10).
```rust
// leo-mlx
pub struct Array;  pub enum Dtype { Bool, U8, U16, U32, I32, I64, F16, BF16, F32 }
impl Array { fn from_slice<T>(v:&[T], shape:&[i32])->Self;
  unsafe fn from_external(p:*const u8, shape:&[i32], dt:Dtype, owner:Arc<dyn Send+Sync>)->Result<Self>; // no-copy or error
  fn shape(&self)->Vec<i32>; fn dtype(&self)->Dtype; fn to_vec<T>(&self)->Result<Vec<T>>; }
pub fn eval(a:&[&Array])->Result<()>; pub fn async_eval(a:&[&Array])->Result<()>;
pub mod ops { /* reshape, slice, slice_update, concatenate, astype, take, add, multiply, matmul, quantized_matmul,
                 argmax, logsumexp, zeros, ... (the census's primitive list) */
  fn after_gpu_work(a:&Array)->Result<()>; // a's operation starts on the GPU when all work before it has ended
}
pub struct MetalKernel { /* name, inputs, outputs, source, header, row_contiguous, atomic_outputs */ }
pub struct KernelCall<'a> { inputs:&'a [&'a Array], template:&'a [(&'a str, TArg)], grid:[u32;3], threadgroup:[u32;3],
                            out_shapes:&'a [&'a [i32]], out_dtypes:&'a [Dtype], init_value:Option<f32> }
impl MetalKernel { fn call(&self, c:&KernelCall)->Result<Vec<Array>>;
                   fn build_untapped(&self, c:&KernelCall)->Result<Vec<Array>>; }
// `call` has two interception points. `tap`, which only the operator probe arms (docs/ops.md, "Decode operator
// profile"): unarmed it is one relaxed atomic load; `build_untapped` is the probe's own way past an armed one. And
// `pipelines::note`: outside `collect` one look at a thread-local.
// added so that a server builds its calls' pipelines at load, from the calls themselves (docs/kernels.md,
// "Pipelines built at load"). While `collect`'s closure runs, on its thread only: `eval` and `async_eval` take the graph
// of their arrays instead of computing it, `to_vec` of an array that is not computed fails, and `MetalKernel::call` and
// leo-tp's `window_kernel` note their kernel. `build` compiles the kernels without running them, on `threads` threads
// ahead of MLX, and runs MLX's own operations of those graphs once on zeros
pub mod pipelines { pub struct Pipelines; pub struct PipelineBuild { compile_ms:f64, mlx_ms:f64, operations_ms:f64 }
  fn collect(f:impl FnOnce()->Result<()>)->Result<Pipelines>;
  fn note(k:&MetalKernel, c:&KernelCall, outputs:&[Array])->Result<()>;
  fn collecting()->bool /* for work beside the graph on other threads: the prefill's Engram reader stages nothing */;
  impl Pipelines { fn len(&self)->usize; fn is_empty(&self)->bool; fn operations(&self)->usize;
    fn build(self, threads:usize)->Result<PipelineBuild>;
    fn renamed(&self, suffix:&str)->Self /* tests: under names no shader cache holds */; } }
// tests only: `test::pipelines_record()` starts a recorder on MLX's encode hook, for the rest of the process;
// `test::pipelines_new()` takes the pipelines first selected since its last call, but those a `build` made

// leo-tp
pub trait Collective: Send { fn rank(&self)->usize; fn size(&self)->usize;
  fn sum_partial(&self, x:&Array)->Result<Array>;   // decode partial(s) [R, dim] bf16, TpAllSum
  fn all_sum(&self, x:&Array)->Result<Array>;       // any size, JACCL (prefill)
  fn all_gather(&self, x:&Array)->Result<Array>;    // JACCL
  fn exchanges(&self)->bool;                       // false for Identity: never split work that needs the peer's rows
  fn window(&self)->WindowCtx;                      // fused producer/consumer kernels (seq, slot offsets)
  fn check(&self)->Result<()>; }
pub struct Tp;        // Tp::init(&TpConfig): JACCL, TpAllSum + keep-alive on each MLX_IBV_DEVICES link (en4 + en3: 3 + 3 QPs/Mac)
pub struct Identity;  // one Mac: sums = own partial; the window's peer slot is a loopback, so fused kernels run unchanged
pub enum WindowRole { Producer, Consumer { producer_seq:u32 } }
pub fn window_kernel(k:&MetalKernel, c:&KernelCall, w:&WindowCtx, role:WindowRole)->Result<Vec<Array>>;

// leo-shm / leo-weights
pub struct Client; impl Client { fn attach_leased(sock:&Path, manifest:&Path, users:RawFd)->Result<Self>; // users: the grant's users lock
  fn tensor(&self, name:&str)->Result<TensorRef>; fn segment_manifest(&self)->&[u8]; fn layout_sha(&self)->[u8;32];
  fn exit_on_bye(&self); }
pub trait WeightSource: Send+Sync { fn get(&self, name:&str)->Result<Array>; fn layout_sha(&self)->[u8;32];
  fn names(&self)->Option<Vec<String>> /* a segment's own names; None: the model dir's index */; }
pub fn open(model_dir:&Path)->Result<Box<dyn WeightSource>>;                            // the model dir's files
pub fn open_leased(model_dir:&Path, segment:&SegmentLease)->Result<Box<dyn WeightSource>>; // the lease's segment

// leo-model
pub struct Config; pub struct Model; pub struct Cache; pub struct Logits(pub Array); // [vocab] f32, replicated
impl Model { fn load(w:&dyn WeightSource, comm:&dyn Collective, cfg:&Config)->Result<Self>;
  fn new_cache(&self)->Cache;
  fn prefill(&self, tokens:&[u32], cache:&mut Cache, comm:&dyn Collective)->Result<()>;  // 4096-row chunks, pipelined
  fn decode(&self, token:u32, cache:&mut Cache, comm:&dyn Collective)->Result<Logits>; }
impl Cache { fn save(&self, p:&Path)->Result<()>; fn load(p:&Path, m:&Model)->Result<Self>;   // cache snapshots
  fn compare(&self, other:&Cache)->CacheReport; fn digest(&self)->[u8;32]; }                  // per layer/slot, dequantized
// added for batch > 1: one decode step of B <= MAX_BATCH sequences, each at its own cache's position; slot order is
// the caller's, the same on every rank; B = 1 is decode_lazy; kernel choice by B only
pub const MAX_BATCH:usize = 8; pub struct BatchLogits(pub Array); // [B, vocab] f32, replicated; row b = caches[b]
impl Model { fn decode_batch(&self, tokens:&[&Array] /* u32 [1] each, may be lazy */, caches:&mut [&mut Cache],
    comm:&dyn Collective)->Result<BatchLogits>; }
// added for batched calls on the tensor unit (the verify's projections, Engram's, index queries, shared expert and head, the
// draft's head): every rank once after its load (Rank::open), with its draft; whether they are on
impl Model { fn qualify_tensor_unit(&self, draft:Option<&mut Draft>, comm:&dyn Collective)->Result<bool>; }
// added so that no prefill or decode call compiles a kernel: a server's ranks each once, after qualify_tensor_unit and before the first
// request, exchanging nothing (`comm`: the rank and size only); `d` when it speculates; `picks` submits its picks of the
// logits it is given, f32 [V] or [B, V]
pub mod served { pub type Picks<'a> = &'a dyn Fn(&Array)->Result<()>;
  pub struct Built { kernels:usize, operations:usize, graphs_ms:f64, build:PipelineBuild }
  fn build(m:&Model, d:Option<&Draft>, comm:Identity, picks:Picks)->Result<Built>; }
// added for co-arriving prompts: K prompt slices in one forward, each at its own cache's position, Σ rows <= 4096; the
// routed experts run once per layer for all rows; parts in the caller's order, the same on every rank; captures no
// prefix block ("Batched prefill" below)
pub const PREFILL_BATCH_ROWS:usize = 4096; pub struct PrefillPart<'a> { tokens:&'a [u32], cache:&'a mut Cache, taps:bool }
impl Model { fn prefill_batch(&self, parts:&mut [PrefillPart], comm:&dyn Collective)
    ->Result<Vec<Prefilled> /* per part: taps (with taps, as prefill_taps), blocks always empty */>; }
// dspark::sample (batch > 1): one token per row with that row's (temperature, top_p) and uniform u f32 [B]; T = 0: argmax
pub fn pick_token_rows(logits:&Array /* f32 [B, V] */, params:&[(f32, f32)], u:&Array)->Result<Array>; // i32 [B], lazy
// one file per stage: decode/{attn,index,ffn,engram,hc}.rs, prefill/{attn,index,ffn,engram,pipeline,batch}.rs

// leo-engine
pub struct SamplingParams { temperature:f32, top_p:f32, seed:u64, max_tokens:u32, stop_token_ids:Vec<u32>, logprobs:bool,
  top_logprobs:u16 /* only counts greater than 1 request a ranked list */, ignore_eos:bool }
pub struct Request { id:u64, prompt:Vec<u32>, params:SamplingParams, priority:i32 /* lower is served earlier, negative uses the priority lane */ }
pub const DEFAULT_DSPARK_BATCH_FROM:usize = 2;  // [serve] dspark_batch_from
pub const DEFAULT_PREFILL_BATCH_FROM:usize = 2;  // [serve] prefill_batch_from
pub const DEFAULT_PREFILL_BATCH_ROWS:usize = 4096;  // [serve] prefill_batch_rows
pub enum Event { Token{id,step,token,logprob,top:Vec<(u32,f32)>}, Done{id,reason,prompt_tokens,completion_tokens,cached_tokens}, Error{id,msg} }
pub enum Control { Hello(Hello{config_sha,layout_sha,build}), Tick(Tick), SampleMemory{id:u64, give_back:bool, trim:u64 /* 0: no trim */}, Shutdown } // rank0 -> rank1
pub struct Tick { t:u64, digest:u64 /* SetDigest after t-1 */, admit:Vec<Admit>, cancel:Vec<u64>, work:Work, gap_us:u32, throttle:Throttle,
  cache_limit:u64 /* engine-wide MLX cache limit, 0: unmanaged */, ahead:Vec<Ahead> /* the next two requests in line, a hint */ }
pub struct Ahead { id:u64, tokens:Vec<u32> /* what its first two chunks read; only in the first tick that names it */ }
pub struct Admit { request:Request, plan:PrefixPlan{tokens:u32}, throttle:Throttle{watts:Option<u16>},
  image_bytes:Option<u64> /* Some iff a rows frame follows */, images:Option<Vec<ImageSpan>> /* an image request's whole layout */ }
pub enum Work { Idle, Prefill{id:u64, tokens:u32, origin:Option<u32>}, Decode{ids:Vec<u64>}, Spec{ids:Vec<u64>}, PrefillBatch{ids:Vec<u64>} }
  // Prefill: one slice; Decode: one step/cycle or one batched plain step; Spec: one batched cycle;
  // PrefillBatch: each member's whole remaining context, in id-list order
pub struct SetDigest; // FNV-1a over t and, per sequence in admission order: id, PhaseCode, cached ctx tokens, ticks, tokens reported, token digest
pub enum Report { Power{energy:Option<Energy>}, Memory(MemoryReport), ImageReady{t:u64} } // rank1 -> rank0 after the Hello
pub struct Energy { joules:f64, secs:f64 } // cumulative GPU energy, every ~1 s
pub struct MemoryReport { id:u64, available:u64, steady:u64, cache:u64, prefix_free:u64 } // matching sample id, available bytes, the
  // MLX cache that figure credits and the prefix tier's room
pub enum RowPick { Greedy, Sampled { temperature:f32, top_p:f32, u:f32 } }   // as greedy_lazy / sample_lazy
pub struct SpecRow<'a, S, C> { spec:&'a mut S, cache:&'a mut C, max_emit:usize, stop:&'a dyn Fn(u32)->bool }  // spec_step's arguments
pub struct PrefillRow<'a, C> { tokens:&'a [u32], cache:&'a mut C }
pub trait StepModel { type Cache:Clone; type Logits:Logits; type Pick; type Spec; // leo-rank's RankModel over leo-model; faked in tests
  fn eos_token_ids(&self)->&[u32]; fn new_cache(&mut self)->Result<Cache>;
  fn cache_bytes(&self, cache:&Cache)->u64;                                   // the KV gauge
  // prefill: one call per slice, slices end on the chunk_tokens() grid
  fn chunk_tokens(&self)->usize; fn prefill(&mut self, tokens:&[u32], cache:&mut Cache)->Result<()>;
  fn prefix_replay_tokens(&self)->usize; fn replay_only(&mut self, cache:&mut Cache)->Result<()>;  // after a prefix hit
  // chunks counted from an off-grid hit (defaults: never): the model's rule, asked once per request after the vote; its slices
  fn hit_origin(&self, cached:usize, ctx:usize, image:bool)->Option<usize>;
  fn prefill_hit(&mut self, tokens:&[u32], origin:usize, cache:&mut Cache)->Result<()>;
  fn max_prefill_batch(&self)->usize /* 1: never batches prefills */; fn prefill_batch(&mut self, parts:&mut [PrefillRow<Cache>])->Result<()>;
  fn image_token_id(&self)->Option<u32> /* None: no image requests */; fn image_row_lookback(&self)->usize;
  fn prefill_image(&mut self, tokens:&[u32] /* empty: replay only */, layout:&[ImageSpan], rows:Option<&ImageSpans>, cache:&mut Cache)->Result<()>;
  fn set_prefill_next(&mut self, next:Option<&[u32]>); fn drop_prefill_carry(&mut self);           // "The prefill carry" below
  fn read_ahead(&mut self, line:&[Ahead]);                                    // before every tick; "The requests in line" below
  // plain decode with the one-step lookahead; picks are queued, only read_pick / read_top wait
  fn decode(&mut self, token:u32, cache:&mut Cache)->Result<Logits>; fn decode_pick(&mut self, pick:&Pick, cache:&mut Cache)->Result<Logits>;
  fn greedy_lazy(&mut self, logits:&Logits)->Result<Pick>; fn sample_lazy(&mut self, logits:&Logits, temperature:f32, top_p:f32, u:f32)->Result<Pick>;
  fn read_pick(&mut self, pick:&Pick)->Result<(u32, f32)>;
  fn top_lazy(&mut self, logits:&Logits, pick:&mut Pick, k:usize)->Result<()>; fn read_top(&mut self, pick:&Pick)->Result<Vec<(u32, f32)>>; // rank 0 only
  // one batched plain step: row b = decode_pick of inputs[b] on caches[b], then its pick, queued; B = 1 is the single path;
  // tops: Some on rank 0 only, when a row wants alternatives (tops[b] >= 2)
  fn max_batch(&self)->usize /* 1: never groups */;
  fn decode_batch(&mut self, inputs:&[&Pick], caches:&mut [&mut Cache], picks:&[RowPick], tops:Option<&[u16]>, trace:TickTrace)->Result<Vec<Pick>>;
  // speculative decode (DSpark); None from spec_start / spec_join: the request decodes plainly
  fn set_request(&mut self, id:u64) { }                                       // whom the next spec_start / spec_join is for
  fn spec_start(&mut self, input:u32, cache:&mut Cache, params:&SamplingParams)->Result<Option<Spec>>;
  fn spec_join(&mut self, input:u32, cache:&mut Cache, params:&SamplingParams)->Result<Option<Spec>> { /* spec_start */ } // its first cycle runs in this tick's spec_step_batch
  fn spec_step(&mut self, spec:&mut Spec, cache:&mut Cache, max_emit:usize, stop:&dyn Fn(u32)->bool)->Result<Vec<(u32, f32)>>;
  fn take_spec_top(&mut self, spec:&mut Spec)->Vec<Vec<(u32, f32)>>;          // rank 0 only
  fn max_spec_batch(&self)->usize /* 1: never groups DSpark */;               // row b emits what spec_step of row b would, up to the batched rounding
  fn spec_step_batch(&mut self, rows:&mut [SpecRow<Spec, Cache>], trace:TickTrace)->Result<Vec<Vec<(u32, f32)>>>;
  // pacing, and the idle memory sample (normalized local bytes; their steady part; the MLX cache they credit; the prefix
  // tier's room)
  fn set_pace(&mut self, pace:Option<PrefillPace>); fn sync(&mut self)->Result<()> /* drain the GPU queue */; fn rest(&mut self, gap:Duration) { /* sleep */ }
  // give_back_file_cache: on every rank, right before a sample: reclaimable file cache goes where the sample counts it
  fn give_back_file_cache(&mut self) { }
  // trim_cache: on every rank, right before a sample: the MLX cache is cut to `bytes` now; the next tick sets its own limit
  fn trim_cache(&mut self, bytes:u64) { }
  fn idle_available(&mut self)->Result<Option<u64>>; fn idle_steady(&mut self)->Result<u64> { Ok(0) }
  fn idle_cache(&mut self)->Result<u64> { Ok(0) } fn idle_prefix_free(&mut self)->Result<u64> { Ok(0) }
  fn set_cache_limit(&mut self, bytes:u64); }
pub trait PrefixCache<C> { // checkpointed segments (hit = a multiple of 128); NoCache; ctx = prompt[..n-1]; images: &[] for text
  fn plan(&mut self, ctx:&[u32], images:&[ImageSpan])->Result<u32>;                                  // rank 0 only, at admission; travels in Admit
  fn restore(&mut self, id:u64, ctx:&[u32], images:&[ImageSpan], planned:u32)->Result<Option<Hit<C>>>; // every rank; min-over-ranks vote when planned > 0
  fn insert(&mut self, id:u64, ctx:&[u32], images:&[ImageSpan], c:&C)->Result<()>; }                 // every rank, after the sequence ended
pub struct Submission { events:Result<Receiver<Event>, Refusal>, max_prompt_tokens:Option<u32> /* from the budget the decision used */ }
pub trait Engine: Send+Sync { // what the HTTP server calls; EngineHandle, leo-rank's DrainEngine around it, test fakes
  // refused when it does not fit even alone, after its wait for memory; dropping the future takes the request back
  fn submit_checked(&self, r:Request, ctx:Ctx)->CheckedSubmit /* future of Submission */;
  fn submit_image_checked(&self, r:Request, images:vision::ImageRequest /* layout + rows of a subset */, ctx:Ctx)->CheckedSubmit { /* error: unsupported */ }
  fn max_prompt_tokens(&self)->Option<u32> { None }                                                  // the longest cold text prompt that fits, at most the context
  fn cancel(&self, id:u64); }
pub struct EngineHandle; impl EngineHandle { fn unpace(&self) /* a drain stops pacing */;
  fn submit(&self, r:Request)->Receiver<Event>; }  // tests: no wait for the admission decision
pub fn channel(max_sequences:NonZeroUsize, ledger:Ledger)->(EngineHandle, Inbox);
impl Inbox { // each optional
  fn with_priority_slots(self, n:usize)->Self;                  // places beyond max_sequences for negative priorities; without it 0
  fn with_patience(self, patience:Patience)->Self;              // "Waiting for memory" below; without it nothing waits
  fn with_dspark_batching(self, from:usize)->Self;              // without it DSpark never groups
  fn with_prefill_batching(self, from:usize, rows:usize)->Self; // without it prefills run solo
  fn with_throttle(self, source:ThrottleSource)->Self; fn with_power(self, source:PowerSource)->Self; // rank 0's target and power
  fn with_timeline(self, timeline:Option<ServeTimeline>)->Self; }
pub fn run_leader(model:&mut M, prefix:&mut P, ctl:TcpStream, hello:&Hello, inbox:Inbox)->Result<()>;
pub fn run_follower(model:&mut M, prefix:&mut P, ctl:TcpStream, hello:&Hello, power:Option<PowerSource>, timeline:Option<&ServeTimeline>)->Result<()>;
pub struct Ledger { guard:MemoryGuard, kv_per_token:u64, context_tokens:usize } // rank 0's admission ledger
pub struct Patience { wait:Duration, most:u64 /* the most bytes a sample can ever count */ }
pub enum Verdict { Fits(usize /* level */), Wait(Refusal), Refuse(Refusal) }
impl Ledger { fn judge(&self, prompt:usize, max_tokens:u32, p:Prefill, patience:Patience, waited:Duration)->Verdict;
  fn trim_level(&self, prompt:usize, max_tokens:u32, p:Prefill)->Option<usize>; // the limit a trim of the MLX cache would make it fit at
  fn offers(&self, running:Option<usize /* level */>, t:&Together)->Vec<(usize, Offer)>; // what a request or a set may run at, the best first
  fn max_prompt(&self)->usize; }                                        // the longest cold text prompt that fits, at most the context
pub struct MemoryGuard { available, steady /* the deep hits' budget */, floor, fixed, per_token:u64, calibration:Option<&'static Calibration>, cache:u64 /* the credited MLX cache */,
  prefix_free:u64 /* the prefix tier's room */ }
// Calibration: the cache-limit ladder, the measured growth per row step, the prefix tier's block size and spill allowance,
// a KV line for prompts past the envelope, their own steps (DeepStep: rows, end, an optional growth per limit), the steps' end for
// a request whose output could pass the context, and how many requests at once those prices add up for, per limit;
// without one the pricing is the fixed cost and the per-token slope.

// leo-rank codec.rs: the tokenizer, and TokCodec, leo-server's Codec over it (the chat encoding and completion parsing
// live in the ChatFormat below)
pub struct Tokenizer; impl Tokenizer { fn encode(&self, s:&str)->Result<Vec<u32>>; fn decode(&self, ids:&[u32])->Result<String>; }

// leo-server: the model's chat format; leo-rank's DeepseekV41Chat is the one implementation
// leo-server: DeepseekV41Chat prepares text; the rank-0 VisionChat (on by default for 1214) wraps it.
// A text-only implementation needs only prepare and keeps its refusal path.
pub trait ChatFormat: Send+Sync {
  fn prepare(&self, request:&serde_json::Value, context_tokens:u32)->Result<Prepared, ChatError>;
  fn vision_enabled(&self)->bool; // defaults to false
  fn prepare_vision(&self, request:&serde_json::Value, context_tokens:u32, cancelled:&AtomicBool)
    ->Result<(Prepared, Option<ResolvedImages>), ChatError>; // defaults to prepare with no images
}
pub struct ResolvedImages { spans:ImageSpans, hits:usize, misses:usize } // distinct images for the response counters
pub trait ChatParser: Send { fn push(&mut self, tokens:&[u32], logprobs:Option<&[f32]>); fn finish(&mut self, r:EngineFinish);
  fn next_delta(&mut self)->DeltaFuture<'_>; }  // -> Option<Result<ChatDelta, String>>
// ChatParser::push_ranked(token, logprob, top) adds alternatives to a token (defaults to push without alternatives).
pub enum ChatDelta { Reasoning{text,logprobs}, Content{text,logprobs}, ToolCall{name}, ToolCallArguments{arguments},
  Finish{reason:ChatFinish /* Stop|Length|ToolCalls|StopSequence */, reasoning_tokens:Option<u32>} }
pub enum ChatError { Invalid{param,message}, ContextLength{message}, Internal{message} } // HTTP 400, 400, 500
pub trait Codec { fn encode(..); fn eos_ids(..); fn token_bytes(..); fn decoder(..); }  // /v1/completions
pub fn router(engine:Arc<dyn Engine>, codec:Arc<dyn Codec>, chat:Arc<dyn ChatFormat>, config:ServerConfig, timeline:Option<ServeTimeline>)->Router;
// ServerConfig { model, aliases, default_max_tokens /* completions */, context_tokens, max_top_logprobs }

// leo-lock: Layout supplies journal, admission and host roots; the command and descriptor
// contracts for scoped admission, verification and end are in docs/leases.md §§10–15.
```

**The control channel.**
- The Hello compares the config sha, the layout sha and the build id (the sha256 of the running executable) and refuses
  on any difference, so both ranks run the same binary and no message carries a version. The checks after it (frame
  length, magic, tick, id, layout, digest) catch a desync.
- `Control::SampleMemory { id, give_back, trim }` asks for rank 1's idle memory sample; its `Report::Memory` echoes the
  id, so a late report never answers a later request. Rank 1's reports (power, memory, image ready) share one stream
  after the Hello. `give_back` and `trim` are rank 0's decisions, from the budget both ranks agreed on: each rank then
  calls `StepModel::give_back_file_cache`, or `StepModel::trim_cache` with `trim` bytes (0: no trim), before its sample.
- `Tick::cache_limit` is the engine-wide MLX buffer cache limit, set on both ranks before the tick's work (0:
  unmanaged).

**Image requests.**
- `Admit::images` is the request's whole layout: every span's start, rows and identity. Both fields for images are
  omitted for text. `Admit::image_bytes` is present exactly when a binary LIMG frame with projected rows follows the
  `Tick`: one frame per such admission, in admission order, carrying only the spans sent with rows (a subset of the
  layout, checked by rank 1). Rank 1 answers a tick with frames with one `Report::ImageReady { t }` before either rank
  applies it. Text-only ticks, and image requests sent without rows, need neither frame nor report.
- They plan, restore and insert through the prefix cache by their layout, may place images anywhere in the prompt,
  prefill alone, one chunk per slice, and decode without drafts or taps. Every slice and a full hit's replay call
  receive the layout and all rows sent. The rows count against a per-rank budget (`vision::MAX_LIVE_IMAGE_BYTES`)
  until prefill ends, cancellation or failure. The admission ledger counts their prefix insert like text's.
- The request's row floor is `vision::ImageRequest::row_floor` with `StepModel::image_row_lookback`. Rank 0
  refuses a plan below it with `vision::ROWS_NEEDED`; a voted shrink below it cancels on both ranks at the next
  tick, before any slice runs, and does not requeue the request. Both ranks check the floor before each image
  model call.

**The prefill carry.** Before every prefill slice, both ranks pass the model the context after it
(`StepModel::set_prefill_next`: at most two chunks of the grid; None for the last slice). The model may stage the next
slice's first Engram reads in this slice's tail (`leo_model::with_prefill_next`, `leo_tp::engram::EngramStager::carry`);
its results never depend on it. A sequence cancelled between its slices, and every idle tick, call
`drop_prefill_carry`.

**The requests in line.** `Tick::ahead` names the next at most two text requests whose first prefill slice has not run
and does not run in this tick: running ones, then queued ones. The first tick that names a request also carries the
prompt tokens its first two chunks read: from `image_row_lookback` before the hit rank 0 planned to two chunks after it.
A tick names at most one new request; a second one follows in the next tick.
Both ranks pass the line to the model before every tick (`StepModel::read_ahead`), which may read from disk ahead for
those requests (docs/ops.md "Engram pages read for the next requests in line") and stops for one that is no longer named.
It is a hint: it is not in the digest, rank 1 checks nothing of it, and no result or collective may depend on it.

**The serving timeline.** `Inbox::with_timeline`, `run_follower` and `router` take the optional sink. It observes the
protocol and the sampling work and changes neither.

**The DSpark draft for several streams.** `Draft::prepare_batch` / `draft_batch` take one `PrepareReq` / `DraftReq`
per stream and return what each stream's `prepare_with` / `draft_with` would: bit for bit with one stream, up to the
rounding of the merged sums with several (docs/dspark.md section 2.4).

**Engine determinism.**
- Both ranks run the same ticks on the same tokens: rank 0 decides each tick and sends it before running it, rank 1
  checks it against its own set and runs it, both through the same code (`apply_tick`).
- EOS, `max_tokens` and stop ids are decided on both ranks, per sequence, inside its tick.
- Stop strings and client disconnects are decided on rank 0, which ends the sequence in the `cancel` list of its
  next tick, before that tick's work: at a tick boundary, after the tokens it has reported. Rank 1 reads the control
  socket only between ticks.
- Sampled requests use a ChaCha RNG seeded by rank 0, run on the identical replicated logits; under DSpark (`d<K>`)
  the cycle draws its uniforms in a fixed order (docs/dspark.md "Speculative sampling"), so a seed reproduces the
  output within one decode mode, not across modes. Greedy is unchanged. Each sequence has its own stream and draw
  order, in a batched step or cycle too, so a batched cycle's accept/resample is lossless against the probabilities
  of the verify it ran in. What it draws from depends on the sequences beside it (rounding, depth), so a sampled
  request is reproducible from its seed and its schedule, not from its seed alone.
- logprob = `logits − logsumexp(logits)`.
  Requested top lists for N > 1 are computed on rank 0 from the same model output, not from the sampling
  distribution. They don't feed token selection, the schedule or the token digest.
- A request that runs decode as single ticks (alone, or a DSpark one taking turns below `dspark_batch_from`)
  has the same tokens and logprob bits as served alone, unless a batched prefill changed the routed-expert path
  of its context tail. Only tails under 32 rows can change paths; their first-token logits and DSpark taps can
  then round differently. In a batched step or cycle (two or more ids) its
  rows are the same computation, exact up to the batched rounding (section 5, "Batched decode"; docs/dspark.md
  section 12), and a DSpark sequence's depth schedule may depend on the sequences beside it (docs/dspark.md
  section 5); the mode a request runs in depends on the load, so the same request may differ between a busy and an
  idle server. The two ranks stay bit-identical to each other in every mode.
- What the two ranks must agree on, and how:

  | Decision | Source | How rank 1 gets it |
  |---|---|---|
  | the sequences a tick runs, their order, the regime (`Decode` / `Spec`), admits, cancels, the rest | rank 0's scheduler and `[serve]` | the `Tick`, checked by `check_tick` (ids running, phases, group sizes) and the `SetDigest` |
  | which tails share a `PrefillBatch` pass and in what order | rank 0's scheduler and `[serve]` | the `Tick`, checked by `check_tick` (phases, ordered ids, whole tails on the grid, no planned restores, row cap, no throttle) and the `SetDigest` |
  | where a prefill counts its chunks from after a hit | `StepModel::hit_origin` of the voted hit, the context's length and the image flag | computed on each rank; the `Tick` carries rank 0's (`Work::Prefill::origin`) and `check_tick` requires the same one: a slice to the context's end has one length under both cuts, and the model cannot see an origin off by whole chunks |
  | per sequence: keep count, in-graph m, fallback, clamps, stops, context copies, RNG draws | replicated arrays, request parameters | computed on each rank; a difference changes the reported tokens and fails the next tick |
  | the verify blocks of a batched cycle (≤ 8 streams, ≤ 32 rows each) and their kernel band | the streams' widths in `ids` order | computed on each rank (`Cycle::step_batch`, `Choice::of(N)`) |
  | whether batched verifies of 9 to 32 rows run their projections, Engram's, the index queries, the MoE's shared expert and their head, and batched drafts of 9 to 40 rows their head, on the tensor unit | each rank's start-up check | `all_gather` at launch (`Model::qualify_tensor_unit`): all on, only if every rank passed with the same digest, or all off |
  | each DSpark sequence's next depth, and a sampled one's verify width | its (R, m) and those of its call's other streams, compiled cost constants; of a sampled one the number of `ids` and its draft's confidences | computed on each rank in `ids` order; no config, no clock |
  | tokens and logprob bits | replicated logits | the token digest in the `SetDigest`, and the `sequence ended` lines |

  Nothing measured at run time (wall clock, GPU time) enters a decision.

- Rank 1 also checks that the tick number is next, admits are new and cancels name running sequences. It verifies
  legal work, not which unit the scheduler would have picked. Ended sequences contribute their final digest once
  more. When nothing remains rank 0 sends a no-work, no-rest tick to check final tokens before idle or shutdown.
  Shutdown with live sequences is a desync. Rank 1 fails by the tick after a divergence; rank 0 sees the loss on
  the collective or its next send (possibly after idle).
- A model, prefix-cache or channel error is fatal: the ranks may have diverged. Running and queued requests and
  later submits fail with `Event::Error`, and the loop returns its error.

**Several requests in flight** (`leo-engine` `engine.rs`, `sched.rs`, `control.rs`). Rank 0's engine keeps a set
of running sequences, each with its own cache, sampler stream, DSpark state and stop handling, and runs them one
tick at a time, interleaved; a tick is one sequence's step, or a batched step or cycle of a group ("Batched decode"
and "Batched DSpark" below):
- **Cap and queue.** Rank 0 caps ordinary admission at leo.toml's `[serve] max_sequences` (default 4, at least 1).
  The queue is ordered by ascending `priority` (default 0), FIFO within one. Only the head can join, and only
  with a free place and enough remaining budget; it blocks the requests behind it (new higher priorities can
  still move ahead). A request that does not fit even alone waits for memory, and the others pass it ("Waiting for
  memory" below). When its time is up, or at once when waiting cannot help, it is refused (HTTP 413,
  `param: "prompt"` if the prompt alone cannot fit, otherwise `param: "max_tokens"` with the largest accepted
  output cap); one that was accepted before the budget fell ends with `Event::Error` instead. Negative priorities
  bypass these refusals, not the ledger: they wait at the head until it admits them or until they cancel or
  disconnect. Invalid requests end with `Event::Error` on rank 0 only.
- **Waiting for memory** (`Inbox::with_patience`, leo.toml's `[memory] wait_s`, default 60 s; 0: refused at once). A
  request that does not fit even alone is *short*. `Ledger::judge` decides: what fits is the ledger's answer alone, so
  waiting changes when the server gives up, never what is safe.
  - *Never.* A request that is longer than the context is refused at once, and so is one that would not fit in the most
    memory there can be: each Mac's memory less what MLX holds after the load (the weights), the smaller of the ranks',
    with every cache empty. Other programs' memory counts as available there, since they can end.
  - *Freeing.* While the engine is idle and a request is short, both ranks give file cache back as below. Where that is
    not enough they trim the MLX cache, but only to a limit at which the first such request in line would fit once the
    released pages are counted (`Ledger::trim_level`, the largest such limit). No trim runs while a request before it
    can start. Each is a step before a sample, and the ordinary admission decides on that sample. Pages that are not
    back yet are not counted, so the request waits for a later sample. Trims are at least 5 s apart. Right after rank 0
    has sent one, before its own trim and sample, it takes the released bytes out of the shared budget, so a missing
    answer leaves the careful figure. Without a calibration the limit is not managed, and nothing is trimmed.
  - *Order.* A short request keeps its place, and those behind it that fit pass it. It can only be helped by a sample,
    and samples need an idle engine. So once others have run for half its patience without one, nothing behind it starts
    until the engine was idle and asked for one. The price: under a steady load the requests behind it can wait up to
    `wait_s / 2` once per such stretch. A short request that waits when the engine becomes idle gets a sample before
    anything starts. Long streams that do not end in time still cost it its 413, and small requests that start after its
    trim can fill the cache again.
  - *The price of a trim for others.* Until the released pages count again, the budget is lower by them. A small request
    that arrives right after a trim can then get a lower cache limit, or become short and wait itself, although it would
    have fitted before the trim.
  - *Judged again* on every new sample, with a new prefix plan, since the cache may hold more of the prompt by then. The
    time counts only while it is short. A client that leaves takes its request along at the next round (20 ms when
    idle). The image preparation slot is free as soon as the engine has the request.
- **Priority lane.** A request with a negative `priority` (the `Request::priority` field; HTTP `priority`) may also
  take one of `[serve] priority_slots` places beyond `max_sequences` (default 1; `Inbox::with_priority_slots`; the
  engine's own default is 0), still through the memory ledger with its own reservation (it waits at the head when it
  does not fit). `sched::schedule` runs the units of such sequences alone while any exist, with a pick key of their
  own, and leaves the others' pick key where it was: the others' units, rotation and batches are those they would
  have without the urgent ones, so an urgent request only takes its turn earlier. It never shares a batched
  prefill pass or a decode group with a non-urgent sequence (batched tails round differently from solo prefill,
  and a non-urgent pass must not depend on an urgent request being around); two urgent ones may share with each
  other. A tick in progress finishes first: at most one slice or step of the others' work (a sequence that ran
  alone slices up to 4 chunks). With `priority_slots = 0` this lane still runs, but takes no extra places.
  Rank 1 needs no knowledge of priorities: it follows the ticks. With no negative priority the schedule is
  that of the rules below, bit for bit.
- **Ticks.** A tick admits requests into the set, ends cancelled sequences, rests (pacing), then runs its work: one
  prefill slice or batched prefill pass, one decode step (plain) or DSpark cycle of one sequence, one batched plain
  step of a group of two or more sequences, or one batched DSpark cycle of such a group.
- **Round-robin.** The units are the decoding groups and single sequences, and a prefill unit keyed by the oldest
  prefilling sequence. A unit's key is its smallest admission ordinal. A tick picks the first key greater than
  the last one, or wraps to the first key. A round gives every decoding sequence one step or DSpark cycle and the
  prefill unit one slice or pass.
- **Prefill slices.** A sequence's context `prompt[..n-1]` is prefilled in slices that end on the model's chunk grid
  (`StepModel::chunk_tokens`, 4096 tokens = `PREFIX_BLOCK`) or at the context's end: one chunk per slice while
  other sequences run in the selected lane, up to 4 chunks (`SOLO_SLICE_CHUNKS`) for a lone text sequence.
  One exception: when exactly five grid pieces remain after a prefix hit off the grid (the hit the ranks agreed on),
  the last one at least a quarter chunk, an unpaced prefill runs them as 3 + 2, so that the last piece has a chunk to
  overlap with. After a hit whose chunks count from itself (section 1, item 8) every slice is whole chunks from the hit
  instead, by the same rule of one or four and never 3 + 2, paced or not.
  A request arriving meanwhile waits at most one slice to reach the next admission boundary. Slices on
  the grid, or on the hit's chunks, make the same chunks as one call over the whole context, so
  the cache is the same; each slice is its own `prefill` call, so the pipeline's chunk overlap does not cross a
  slice boundary. While a slice runs, the decoding sequences wait for it: a running stream stalls for one chunk's
  prefill per interleaved slice. A sequence whose plan restores from the prefix cache gets an empty first slice
  (the restore), since rank 0 learns the hit only from the restore's vote. A slice that has a next one stages that
  slice's first Engram reads in its tail (`StepModel::set_prefill_next`, docs/ops.md "Engram reads carried into
  the next slice"); the next slice takes them only where its first reads match exactly.
  Images always prefill alone in one-chunk slices, even if no other sequence runs. A full hit replays on
  the restore tick; every rank votes on the restore with the plan sent by rank 0.
- **Batched prefill policy.** No arrival wait. The oldest prefilling sequence leads. If it has no planned restore
  and its whole remaining context starts on the chunk grid and is shorter than a chunk, the scheduler considers
  later prefilling sequences in admission order. It skips ineligible ones and stops at the first eligible tail
  that would exceed `prefill_batch_rows` (range 1–4096, default 4096) or `StepModel::max_prefill_batch()`.
  It never splits a part. If at least `prefill_batch_from` members (default and minimum 2) fit, they share one
  pass; otherwise the head takes its standalone slice. A `prefill_batch_from` or `dspark_batch_from` above
  `max_sequences + priority_slots` is never reached, which turns that batching off. No prompt
  with a planned restore, full chunk or empty context joins; images never join, and neither does a prompt of more than 131,072
  tokens: the scratch of a short last chunk grows with its position, a pass holds several at once, and none with such a tail was
  measured. A power target disables batching;
  only standalone slices support paced rests. After the pass each sequence has its cache and taps ready for its
  first decode tick.
- **Memory ledger** (`leo_engine::Ledger`, `serve.rs` `KV_BYTES_PER_TOKEN`). Rank 0 plans the prefix hit before
  checking the request against the memory floor (leo.toml's `[memory] floor_gb`, default 16 GB; the ranks compare it at
  start) plus the 480 MB retained-row and applicable vision reserves.
  Each running sequence reserves its KV for `min(prompt + max_tokens, context)` tokens: 3 KB per token (its compressed KV and index
  rows, 890 B, plus windows and growth buffers; measured 1.9–2.8 KB, docs/ops.md section 8), for a prompt past the
  131,072-token envelope 160 MB + 2.3 KB per token where that is less and the output cannot pass the context
  (`Calibration::kv_line`). The queue's
  head joins only while the fixed part (the chosen MLX cache limit where the prefill was measured, else 23 GB) plus all
  reservations, its own and the prefill transient (the measured growth of the limit, else the per-row slope) fit the budget
  (latest idle available memory minus the floor). The transient is the largest standalone prefill transient (the
  newcomer's or a still-prefilling sequence's): inside the envelope the measured growth of the cache limit it runs under, else
  the old pricing, `PREFILL_BYTES_PER_TOKEN − KV_BYTES_PER_TOKEN` per uncached or replayed token on at least 131,073 rows. Text
  prompts past the envelope have measured growths too (`Calibration::deep`, `serve.rs` `DEEP_GROWTH`), by the rows they compute,
  the position they end at and the cache limit; the smallest entry that covers a prefill is its price. A request whose output could
  pass the context (`/v1/completions` does not check) has only the entries it had before the 1M ones.
- **Offers** (`Ledger::offers`). One function lists what a request alone or a set may run at, the best first; one offer that fits
  is enough, and choosing a limit, joining, the check after a restore, the trim and the refusal text all use that list. There are
  three kinds, so nothing that fits by the old pricing is refused:
  - *by its rows*: every prefill in the set by its own entry, on `MemoryGuard::steady`, the part of the idle sample's available
    bytes that lasts when the kernel re-sorts its file cache (`leo-rank` `steady.rs`). Only with a prefix hit past the envelope in
    the set, and only with a steady figure;
  - *by its prompt*: hits past the envelope at the entry of the same prompt cold, on the available bytes. A hit takes no more than
    that, so it may run wherever the prompt may run cold;
  - *without entries*: the envelope's prices, or the old pricing at the largest limit.

  From idle a request chooses the engine's cache limit: up to the envelope the largest that fits; a hit or an image past it the old
  pricing at 20 GB, then its rows and its prompt at 4 GB; a cold prompt past it 4 GB first and the old pricing last, which would
  reserve 49 to 54 GB for 1M tokens and hold 20 GB of cache for minutes. The 20 GB entries only price what joins an engine that
  runs at 20 GB: a hit that started there by one could come back shorter from its restore and then fit nowhere.
- **More than two at once** (the measurements inside the envelope ran one and two) must also fit the old pricing,
  `Ledger::fits_fallback`. Where they do not, up to nine add up by the measured prices at the 4 and at the 20 GB limit if one of
  them has a prompt past the envelope, every prefill still running was measured at that limit and no output could pass the
  context: the limit, the largest growth but at least 3 GB (short streams hold up to 0.14 GB of KV each beyond their reservation),
  all KV and all blocks.
- **Sums.** Requests that run together add up their KV and blocks and share the largest transient of those that still
  prefill. What requests that ended since the last idle sample inserted (`Together::ended`) counts beside an entry and in a sum of
  more than two, and only to delay: a head of the queue held back by it alone gets a new sample at once. With batching enabled and two
  or more cold prefills of up to 131,072 tokens in flight the transient is at least the pass's price, `Ledger::batched_transient`:
  the larger of the measured growth of their summed rows (up to the pass's rows) and the old pricing's 3 GB beyond the cache.
- **After a restore** rank 0 prices the voted hit again, at the limit the engine runs under and beside what runs then. If a smaller
  hit no longer fits, both ranks cancel it before suffix prefill. A request that fits alone goes back to the head of its
  priority in the queue with what came back as its plan. Nothing was sent to its client yet. It is priced by that plan from then
  on, so only a still shorter restore cancels it again. A negative priority goes back even if it does not fit alone; a text request
  with one is planned afresh. Any other fails. Image rows stay with the sequence until its cancel and then move back to the queued
  request, so they count once against the live-row budget; the next admission sends them to rank 1 again.
- **Samples.** Live projected image rows are charged twice against the shared snapshot, for the host buffer and a model-side
  copy (only the rows sent). The batched transient allowance stays under throttle: a drain can unpace without a
  new admission. Each choice is logged as `admission memory`.
  The ranks vote on available memory after loading (docs/ops.md section 8). About once per second at an idle
  boundary, rank 0 takes the minimum of its local sample and rank 1's matching TCP report, keeping the last
  budget if the report misses the two-second deadline. When that budget is short, the sample asks both ranks to first
  move the Engram tables' cached pages to where the sample counts them (`leo-rank` `table_cache.rs`; the counting rule
  and the floor are unchanged), for about 0.45 s; the next move goes on where it stopped. Short means that some request
  does not fit `max_sequences` times (cold, by `Ledger::fits_fallback`): each queued one, or with an empty queue, once a
  request was admitted, a prompt of the calibration's envelope without output. Moves are five seconds apart, unless
  requests wait and the last one raised the budget by 1 GB or more: then the next follows at once. A first move for
  waiting requests tests what short says; a second and a third, the last in a row, only whether those that really wait
  do not fit together, also priced cold: a hit past the envelope can wait for them although it fits. An admission ends
  the series. A sample that only now finds the budget short is repeated at once with the move, before anything is
  admitted, and a request that arrives on an idle engine and needs it gets such a sample (docs/ops.md section 8, "Warm
  Engram tables"). A move changes the counted bytes, not the memory the steady ones are made of: it can end what held
  those down, but not lift their own limit. Rank 0 freezes the snapshot while busy;
  request rows retain the cold prompt-only limit from the same budget checked at admission. The cache limit is a ladder
  (20 / 12 / 8 / 4 GB): an admission to an idle engine takes the first at which it fits ("Offers", above), rank 0 sends the
  engine-wide limit in every tick (chosen only when nothing runs, shared by whatever then runs, back to 20 GB at the next tick
  after idle), and a lowered limit credits only the part of the MLX cache it keeps; an admission at a lowered limit also takes the
  trimmed cache out of the budget for what joins it at once, until a real sample replaces it. Whether a request that arrives
  meanwhile fits alone is judged on the sample as it was: it starts when the engine is idle, and a new sample counts those pages
  again. The prefix tier's room is not withheld from the sample: a request is charged
  the smaller of the blocks it and the running requests may insert and the room (the tier's room plus, with an SSD tier,
  its spill allowance, since an insert grows the tier and its spill by at most its own bytes); on the old pricing, beyond
  the envelope without a measured growth, all of the tier's room (docs/ops.md section 8, "Cold and warm prefill peaks").
- **Per-sequence ends.** EOS, stop ids and `max_tokens` end one sequence inside its tick on both ranks; a stop
  string or a disconnect cancels one sequence at a tick boundary; the others run on. A drain (SIGUSR1,
  `--drain-grace`) stops acceptance and lets the running and queued requests finish within the grace, then cancels
  each one still open, including requests awaiting admission. A queued explicit cancel returns
  `Done { Cancelled, completion_tokens: 0 }` on rank 0 only (a disconnect returns nothing); rank 1 never sees it.
  A cancelled plain sequence retains its last queued lookahead step; a cancelled DSpark one ends at a cycle
  boundary. When a sequence with a cache ends, `prompt[..have]` is inserted: the whole context, or just the
  prefilled part after a mid-prefill cancel. A sequence that never ran a tick does not touch the cache. `Done.cached_tokens`
  counts restored tokens. Concurrent requests cannot hit inserts that happen after their plans. A batched tail
  completes no prefix-cache block; earlier full slices still capture blocks.
- **Protocol.** One `Tick` per tick, no lookahead, with the tick counter and the `SetDigest` of rank 0's set (it
  includes each sequence's token digest, "Batched decode"); rank 1 fails with "desync at tick t" on any difference (section 2).
- **Ordering of collective work.** The ranks' collectives pair by issue order. Interleaving is safe because every
  `StepModel` call returns with the collective work it built evaluated or queued (a lazy pick is queued, a
  batched step queues every row's pick, a DSpark cycle `async_eval`s its draft blocks, a prefill slice and a
  restore drain), so a graph built for one sequence is never evaluated inside another's call.
- **Throttle.** The power target is engine-wide: rank 0 asks its throttle source at each admission and holds the
  answer until the next; request rows carry their admission target. Each tick under a target carries rank 0's
  gap, and both ranks rest before its work. Standalone prefill slices also pace inside the model
  (`StepModel::set_pace`); a drain unpaces the engine (zero gap and no target, `EngineHandle::unpace`).
  See docs/ops.md section 12.
- **Observability.** A request's `requests` row gets `concurrency`, the legacy admission snapshot: the set's size
  (running and prefilling sequences) when it joined, itself included (1: it started alone; 0: it never joined), and
  `queue_ms`, its wait in the queue, and of that `memory_wait_ms`, its wait for memory. Its decode rates are per
  stream: their wall time includes the other sequences' ticks. The KV gauge is the sum of `cache_bytes` over the set.
  Decode concurrency is measured on tick boundaries instead (`load.rs`, `obs.rs`): at each tick rank 0 counts the
  live decoding streams and the prefilling sequences (with the power target, the tick's load key); `load_intervals`
  rows sum the reported tokens and computed prefill rows of runs of ticks with one key (idle time is in no
  interval; aggregate tokens/s is taken over wall-clock windows, idle included), and each stream's `stream_segments` cut its experienced decode speed where its
  key changes, from the end of its first-token tick; the request's row gets their time-weighted `streams_mean`,
  `streams_min`, `streams_max` (NULL = unknown). Bookkeeping only: no tick, digest or model call changes
  (docs/ops.md section 10).
  Rank 0 opens the request's engine span under its request span at admission and carries that context into
  its ticks; rank 1 uses a root engine span with the same id. The ranks record prefill slices, decode spans
  (entered each tick, aggregates at end), and the prefix plan, restore and insert operations. `prefill_ms`
  spans the first slice's start to the last slice's end. The KV gauge is published after prefills and sequence ends.

**Batched decode** (`engine.rs` `batch_tick`, `sched.rs`; `Model::decode_batch`, section 5). Rank 0's policy decides
which sequences decode together and in which mode, and sends it in the tick:
- **`Work::Decode { ids }`.** One id is exactly the single-sequence tick: a DSpark cycle, a plain step, or a start
  that may start DSpark. This is the B = 1 path (see "Engine determinism" for its equality conditions). Two or more ids
  (at most `StepModel::max_batch()`, `MAX_BATCH` = 8, every one past its first plain step; checked on both ranks) are
  **one batched plain step**: one `decode_batch` call, one row per member in `ids` order, each on its own cache. A
  member's row is built from its pending pick with the same one-step lookahead as alone (no row when `max_tokens`
  rules it out); then each member's token is read and judged in order (EOS, stop ids, `max_tokens`, the snapshot
  restore on a stop), and the members it ends end after the step.
- **Plain lookahead.** At step 0 decode the final prompt token; thereafter decode the previous token. First
  decide from `max_tokens` alone whether to queue step `s + 1` using the pending GPU pick, then read and judge
  token `s`. Both ranks may run collectives for a step built in vain; on EOS (unless `ignore_eos`) or a stop id,
  restore the snapshot inside the same tick. Snapshots never outlive the tick. A stop token is not reported.
  Each built step draws one uniform in order for sampling, including a step discarded on stop.
- **Index keys.** A batched step queues the index keys it appends, as a verify does: until a row's selection needs their
  scores (from position 512 on the ratio-1 layer, 1,025 on the ratio-2 ones) nothing else evaluates them, and they would
  pile up. It has no measurable cost: −0.013 ms per step [−0.025, −0.001] (two Macs, 2026-12-24, the same eight streams,
  alternating every 8 steps, 510 steps each). How long the first scored step took before was not measured.
- **Policy.** Group text sequences that have run a plain step whenever the model supports batches, independent
  of config threshold. Split in admission order into `ceil(n / max)` near-equal groups (no singleton for
  `n >= 2`, except when max is 2; larger groups first). A singleton, an ungrouped sequence and an image
  sequence use the single path. A not-yet-started sequence cannot join a plain group: its first decode tick
  is its own or the DSpark group it joins. The first decode tick decides the mode, which stays fixed; plain
  and DSpark sequences never share a call.
- **Sampling streams.** A sampled sequence draws its uniforms in a batch from the same stream of its seed as alone,
  one per step built, in step order.
- **Rank agreement.** Each sequence keeps a running digest of its reported (token, logprob bits), folded into the
  `SetDigest`: a token that differs between the ranks fails the next tick as a desync. Both ranks also log it when
  the sequence ends, `sequence ended` with id, tokens, digest, mode (`plain` or `dspark`), batched
  steps and the largest batch, DSpark cycles, batched DSpark cycles and the largest DSpark group; the two ranks'
  lines must be equal.
- **Why this shape.** The group size carries the meaning, so the scheduler's tick abstraction and the wire format
  stay, and B = 1 stays on today's code path.
- **Crossover** of batched plain against time-sliced DSpark (served per-stream tok/s, median over requests, two Macs,
  2026-12-04):

  | streams | code batched / sliced | GSM8K batched / sliced | thinking batched / sliced | geometric mean ratio |
  |---|---|---|---|---|
  | 2 | 65.6 / 73.5 | 56.6 / 64.0 | 57.3 / 59.3 | 0.913 |
  | 3 | 43.2 / 48.3 | 41.1 / 43.8 | 42.2 / 40.9 | 0.953 |
  | 4 | 37.7 / 35.6 | 36.7 / 30.8 | 38.4 / 31.0 | 1.160 |

  Batched DSpark (below) beats both at these counts.

**Batched DSpark** (`engine.rs` `spec_batch_tick`, `sched.rs`; `RankModel::spec_step_batch`, one
`Cycle::step_batch` per tick, docs/dspark.md section 12):
- **`Work::Spec { ids }`.** Two or more sequences, each in DSpark or not started yet, at most
  `StepModel::max_spec_batch()` (`MAX_BATCH` = 8 with a draft, 1 without), checked on both ranks (no repeats, every
  id in its DSpark or start phase): **one batched DSpark cycle**. A member that has not started starts first
  (`StepModel::spec_join`; DSpark defers the start to the call, whose first
  cycle verifies the last prompt token as one row, `Cycle::join`); one the model decodes plainly runs its first
  plain step alone in the tick and leaves the group. Then one `spec_step_batch` call with one row per member in
  `ids` order, each with its own cycle state, cache and limits (the tokens left to `max_tokens`, its EOS and stop
  ids). Then each member's tokens are judged and reported in order as a cycle alone, and the members they end end
  after the tick. A group of one is never sent: a lone DSpark sequence is `Work::Decode { [id] }`, the B = 1 path.
  A single DSpark tick starts and runs cycle 0 on the first step, then runs one cycle per tick without the
  plain lookahead. Each cycle emits one or more tokens with consecutive step numbers, limited by remaining
  length and stops. A batched cycle verifies at most 32 rows; reduce the widest members' draft counts when
  the group would exceed that limit (docs/dspark.md section 12).
- **Policy.** For text sequences in the chosen lane, let S be those in DSpark or not started. Once
  `|S| >= dspark_batch_from` (default and minimum 2) and `max_spec_batch >= 2`, split S into near-equal
  admission-order groups as above at `max_spec_batch`; a singleton runs alone. An unstarted sequence can join
  directly in its first decode tick. A solo first tick stalled the group 25-29 ms per arrival (2026-12-06).
  Below the threshold or without model support they take turns; plain sequences never join.
- **Cancels and errors.** A batched cycle is one tick, so a cancel lands at a cycle boundary, at most one batched
  cycle later, and the cache ends at a cycle boundary as alone; the group re-forms from the remaining members next
  tick, and a lone member continues on the single path. The drain and `leoctl acquire`'s preemption use the same
  cancels. An error in any member is fatal to the engine, as a single cycle's.
- **Sampling.** Each member keeps its own random stream and draw order, and accepts or resamples against the
  probabilities of the verify it ran in, so speculative sampling stays lossless. A sampled request is reproducible
  from its seed and its schedule.
- **Depth.** The adaptive depth of a member in a batched cycle weighs its rows against the whole call's cost and the
  other members' tokens (docs/dspark.md section 5). Sampled members follow another rule, which depends on the number of
  members only; a block keeps the rule of the call that drafted it when members join or leave.
- **Defaults** (served per-stream tok/s, median over requests, two Macs, 2026-12-05; the geometric mean over the
  code, GSM8K and thinking sets; details in docs/ops.md section 8, "Batched DSpark serving"):

  | streams | batched DSpark / time-sliced | batched DSpark / batched plain |
  |---|---|---|
  | 2 | 1.243 | 1.372 |
  | 3 | 1.377 | 1.442 |
  | 4 | 1.587 | 1.390 |
  | 6 | 1.713 | 1.275 |
  | 8 | – | 1.044 |

  `dspark_batch_from` is the smallest S where batched DSpark / time-sliced reaches 1: 2. Batched plain is behind at
  every count up to 8 streams; nine or more are not measured. Thinking at 8 streams is the one cell where
  batched plain is ahead per stream (27.5 against 26.4); on 2026-12-24 it no longer was on short sampled prompts
  (section 6, "Eight short sampled streams keep speculating").

**Batched prefill** (`leo-model` `prefill/batch.rs`; `Model::prefill_batch`). The engine runs K eligible prompt
tails (parts) as one forward, each at its own cache position. The pass has at most `PREFILL_BATCH_ROWS` (4096)
rows, so the ledger prices its transient at no more than one prefill chunk.
- **Per layer**, each part runs its own attention half exactly as its single prefill's chunk (its own cache, the
  window-only layers on the tensor unit, the split selection, the Engram, the taps); then one MoE over the joined rows
  `[P_1 … P_K]` (`PrefillFfn::moe_joint`) and one `all_sum`, split back into each part's consumer. The routed experts
  run once for all the rows, on the path of the total row count (grouped to 8 rows, unsorted below 32,
  the tensor unit from 32). The router, the activation's fp8 round trip and the shared expert
  run per part, as the part's own MoE runs them: MLX's dense `quantized_matmul` picks kernels by row count (measured
  on the reduced model, 2026-12-06: the shared expert's down projection rounds a few elements differently from 17
  and from 65 rows), so a joint shared expert would change a part's bits even on an unchanged routed path.
- **Exactness.** A part's cache and taps are its single prefill's bits when the total row count takes the part's
  routed-expert path; they never depend on the other parts' contents, only on the shapes. Tested one Mac on the
  reduced model (`prefill/batch/tests.rs`): one part equals `prefill` / `prefill_taps` byte for byte at 1 to 300
  rows, fresh and mid-cache; 2 to 4 parts are byte-equal on every unchanged path. When the path changes, only the
  MoE is bounded, per layer: a part's MoE rows within 2.5e-3 rel L2 of its own MoE's (measured 2026-12-06 at most
  2.8e-4, unsorted → native blocks; 2.5e-5, native blocks → tensor unit; equal bits, grouped → unsorted). The
  reduced model's random weights amplify that end to end (cache-slot rel L2 0.19–0.77 at layers 38–39,
  2026-12-06). In the 2026-12-10 unthrottled two-Mac `bench --nll-prefill-batch` runs, all same-path controls
  were byte-equal, taps included. The symmetric paired ΔNLL gate pools code and GSM8K by MoE transition, with at
  least 100 distinct parts and a paired 95% text-bootstrap interval within ±0.005 nats/token. Grouped → NAX:
  −0.00118 [−0.00387, +0.00164] (122 parts); grouped → unsorted: exactly zero (122); unsorted → NAX:
  +0.00048 [−0.00091, +0.00187] (222). First-step logits differed by up to 0.67 relative L2 and taps by up to
  0.54. See docs/ops.md, "Batched prefill serving", for the cohorts and per-set interval examples.
- **Rank agreement.** The collectives are built in an order fixed by the parts' shapes: per layer each part's
  attention collectives (its split-selection gathers and its sum) in part order, then the joint sum; tested with a
  recording collective (the same sequence for other contents and on either rank).
- **Not part of it:** prefix-cache block insertion (section 1, item 8), pacing, chunk timings or the Engram row
  staging (each part's Engram row reads still start a few layers ahead, as in a single prefill, advised and copied
  from the mmap on a retained-row miss).
  The pass advances each member's prefilled context and appends its DSpark taps; previously captured blocks and
  the restored-prefix state are untouched.
- **Why a batched prefill and no prefill + verify pass.** A pass that let a speculative group's verify rows ride on a
  prompt's prefill was planned and not built. The prompt's MoE half is not a fixed cost but the stream of the
  experts the prompt touches (docs/ops.md section 5, "Prefill attribution": 106–145 of 384 experts per layer at
  72–170 rows), and the experts a group's verify rows need are mostly others. Estimate from the component
  measurements of 2026-12-06, code at 6 streams:

  | component | ms or count | source |
  |---|---|---|
  | a prompt's prefill at 72 / 128 / 170 rows (MoE half) | 191 / 242 / 273 (150 / 193 / 219) | measured |
  | experts per layer, prompt of 72–170 rows / 30 verify rows | 106–145 / about 140 | measured / estimate |
  | the verify cycle the pass would save | 87–104 | measured 2026-12-05 |
  | the verify rows' own attention side in the pass | 30–40 | estimate |
  | experts the verify rows add (about 35 % overlap): 60–95 per layer, 24–38 GB | 45–70 on NAX | estimate |
  | cost of the verify rows in the pass (δ) | 80–105 | estimate |
  | saved per prompt (cycle − δ) | 0–25 | estimate |

  That is about +0.5–1 tok/s per stream at code 6 streams (estimate), against the most complex change and the
  largest exactness risk (the verify rows on another MoE and sum). Co-arriving prompts can instead share the
  routed experts and one sum with independent attention. On 2026-12-10, `probe prefill --parts batch` on two Macs,
  unthrottled, timed real code prompts with taps on (20 reps, wall p50). For 2 / 4 / 6 / 8 parts of 72 rows, the
  solo sums were 205 / 412 / 616 / 822 ms, against 145 / 223 / 310 / 380 ms batched: about 60–63 ms saved per
  additional part. Both paths now use NAX; the earlier 135 ms saving was against solo prefill before it used NAX
  for these short prompts. In served bursts the first request can still prefill alone if it wakes the engine
  before its peers are admitted. No arrival hold is used.

## 5. Exactness and numerical regression

**Policy.** Leo may fuse, reorder, tile or chunk operations. Do not lower precision or add quantization beyond
the checkpoint. Rank 0 and rank 1 must be bit-identical in every state and token. Across builds, rounding may
change. Rank agreement and served-vs-bench equality alone cannot catch a regression shared by both paths.

**Two-Mac gate (`leo-rank regression`).** Compare the resident 1214 checkpoint against a known-good Leo build.
The baseline in `tests/regression/` is compiled into Leo and pinned in `tests/refs.lock`. It must match the
checkpoint repository, revision, conversion and the SHA-256 of `prompts.json`. That file fixes the token ids of
three prompts and their continuations (a letter from notes, Rust code and arithmetic). The texts are authored
before recording; neither build chooses the targets. Prefill all but the last prompt token into a fresh cache.

- Teacher-force each continuation with plain decode. Pool all 4,364 tokens across the three prompts. Against the
  recorded plain logprobs, require mean |Δlogprob| ≤ 0.01 and |ΔNLL| ≤ 0.005 nats/token (ΔNLL is the mean
  baseline logprob minus the mean candidate logprob).
- Separately pool the first 512 tokens per continuation scored with two-row verification (R = 2). Apply both
  limits against the same baseline's plain scores on those tokens. Also require DSpark depth 1 to reproduce
  this build's plain greedy tokens for 256 steps per prompt with EOS suppressed.
- Any cross-rank difference in cache digests, tokens, logprob bits or DSpark cycles fails. Across builds, prefill and final
  cache digest equality, the fraction of identical logprob bits and maximum absolute error are diagnostics,
  not gates. The comparison of verification with this run's plain scores is also diagnostic.

Changing either threshold or replacing the baseline requires a design decision. See docs/ops.md section 5 for
running the gate and recording a baseline. Historical results marked QET used a different test and corpus.

**Rounding changes (history).**
- **2026-12-02:** window-only layers 0 and 1 switched prefill attention to the tensor unit
  (`omlx_dsv4_sparse_attention_nax`, K = 0). It keeps softmax weights P in fp16 (11 bits) before P·V instead
  of rounding to bf16 (8 bits). This did not reduce precision but changed 53 of 280 cache slots on each of
  three prompts. On a natural 16K prompt the first token's logprob moved −1.6837 → −1.5938 and greedy decode
  diverged after 3 of 16 tokens. Teacher-forced ΔNLL on the bit-breaking text set was −0.0128 nats/token
  (95 % interval [−0.0219, −0.0040]; docs/ops.md "Tensor-unit attention on layers 0–1").
- **2026-12-07:** sorted prefill chunks of 32–170 rows switched to NAX. The same formula rounds in a different
  order, without lower precision; both ranks remained bit-identical. The symmetric real-weight gate passed for
  HumanEval, MBPP and pooled (95 % intervals within ±0.005 nats/token; docs/ops.md). Short prompts, remainder
  chunks and restored-prefix suffixes could change; captured 4096-row blocks, other chunk sizes, decode and
  verify did not.

**One-Mac references (reduced model `<data>/models/dsv41-reduced/tp2-random`, `leo_paths::reduced_model()`; rank 1,
identity sums).**
- Recorded from the reference runtime's unfused reference decode for 3 short sequences: per-layer cache states
  after a prefill chunk and after 1, 8 and 130 decode steps.
- Leo runs the same with the `Identity` collective and compares with `Cache::compare`. The fused kernels compute
  stock's values, so a mismatch is localized to its layer and slot. The exception is the prefill attention of the
  window-only layers (above): layer 0's slots stay byte-equal, layer 1's window rows are within a recorded
  tolerance, and the later layers of this random-weight model only keep shapes and integer slots (docs/kernels.md,
  "Prefill window-only attention on the tensor unit").

**Batched decode (`Model::decode_batch`, batch > 1): exact up to rounding.**
- Each row computes the decode step's formula. The rows share the weight reads: the embedding, the Engram (each
  sequence hashed on its own history, one read per table for all sequences' rows as in the ragged verify,
  docs/dspark.md section 12, one projection for all rows), the mixes, the attention projections, the MoE and
  the head run on the verify block's row kernels. The attention core runs the B sequences at once, each on its own
  cache: the window block in one dispatch (`leo_batch_window`, each slot 1 a view of its block row), the compressor /
  indexer of the B rows together (batched GEMVs that keep each row's sums, one selection over the rows padded with
  -inf; pending rows, scores and candidate blocks per sequence), and one call of the verify block's bq attention
  kernels with one window, wi and compressed-row set per sequence (docs/kernels.md, "Batched decode"). Each row of
  the core is bit for bit the per-sequence loop (window append, `token_step`, decode's split attention), measured on
  the reduced model, one Mac (2026-12-04,
  `batch::tests::batched_attn_matches_loop`, `batch::index::tests::batched_index_matches_token_step`: every layer's
  output and every cache slot over mixed batches of B = 2-8 at positions up to 128K). On the real model, two Macs
  (2026-12-04): `probe batch --attn loop|batched` gave the same per-step digests at B = 2-8, and `bench --nll-batch 6`
  the same log-probabilities bit for bit as with the per-sequence core.
- Kernel choice depends only on B, never on the data, so both ranks run the same kernels: the projections on the
  rows kernels below 3 rows and the wide tiles from 3; the MoE's shared expert on the matrix tiles from 5. B = 1 is
  the decode step itself (served == bench unchanged).
- Measured on the reduced model, one Mac (2026-12-04, `batch::tests`; teacher-forced, every sequence against itself
  decoded alone):
  - on the rows kernels every row equals its sequence decoded alone bit for bit (logits, taps, caches) at every
    B = 2-8, over 129 steps, a fresh cache included; B = 2 runs them by default;
  - the tiles change each layer's output by fp32 summation order only: rel L2 of a layer's output rows ≤ 2.5e-3,
    of the next mix weights ≤ 7e-5 against the rows kernels on the same input (B = 3-8). The random weights amplify
    this over 40 layers: end to end, logits rel L2 0.17-0.29 against alone at the first step and about 1 after a few
    steps, so the reduced model gates the per-layer gap and only reports the end-to-end values;
  - a row's bits do not depend on its slot or its companions at a given B (on every kernel choice; on one Mac):
    served output at a given B is independent of the batch's composition, but not of B.
- Measured on the real model, two Macs (2026-12-04, `bench --nll-batch 2`, 27 texts, 3,051 row-steps, B = 2 on the
  rows kernels, teacher-forced against each text decoded alone): 3,036 row-steps bit-equal; 15 differ, logits rel L2
  4.4e-6 to 1.2e-4, one logprob bit, ΔNLL about 1e-7 nats/token. The differing steps are isolated (the next steps
  are bit-equal again). Cause open: the reduced model on one Mac does not show it, and the MoE rows kernels are
  per-row exact at the real expert count (384) as well. The one-Mac runs cannot exercise the cross-rank sums
  (TpAllSum of the B rows against decode's fused producer / consumer sums) or the real model's index selection.
  So the bit-equality above is a one-Mac result; on two Macs the B = 2 rows are exact up to rare last-bit differences.
- Rows from B = 3 on (tiles) drift from alone at the level of the accepted d5-against-plain precedent (section 1).
- The real model's gate is the paired ΔNLL of batched rows against the single-stream path (two Macs, `nll`).
- **Serving.** A plain request served beside other plain ones is a batched row: exact up to this rounding,
  not bit-equal to bench from B = 3 on (and rarely at B = 2). The two ranks stay
  bit-identical (the token digest; equal for all 333 sequences of the 2026-12-04 session). Without a prefix hit, a
  request whose decode ran in single ticks is bit-equal to bench unless its context's tail of under 32 rows shared
  a batched prefill and changed MoE path. This can change the first-token logits and DSpark prompt taps even when
  the subsequent decode runs alone. In the 2026-12-10 two-Mac prefill comparison (section 4), first-step logits
  reached 0.67 relative L2 on 8-row parts, while all three pooled paired ΔNLL intervals stayed within ±0.005
  nats/token. QET A–D passed, and B = 1 `served_equals_bench` passed with batched prefill enabled.
  A batched DSpark cycle is within the NLL gates (below).
  Measured (2026-12-04, two Macs): ΔNLL of batched rows against alone +0.0040 nats/token at B = 8 (95 % CI
  [+0.0003, +0.0081]) and +0.0046 at B = 4, logits relative L2 up to 0.88 (B = 8) and 0.73 (B = 4); batched answers
  at 8 streams mostly differ from bench's (docs/ops.md section 8, "Batched serving").
- **Batched DSpark serving.** A DSpark request in a batched cycle (from `dspark_batch_from` on) verifies on the
  call's kernel band (docs/dspark.md section 12): exact up to that rounding, with a depth schedule that may depend on
  the requests beside it. Measured (2026-12-05, two Macs, the serving session of docs/ops.md section 8, "Batched
  DSpark serving"): paired ΔNLL of ragged verify rows against alone +0.0012 nats/token (6 streams of 6, 5, 5, 4, 3,
  2 rows, 95 % CI [+0.0001, +0.0022]) and +0.0004 (6 × 5 rows); concurrent answers at 8 streams first differ from
  bench's (logprob bits) at position 2-87, mean |Δlogprob| over the common prefix 0.001-0.053; the two ranks'
  `sequence ended` lines equal in every phase; B = 1 bits equal to the build before batched DSpark.

## 6. Decisions and negative results

The full experiment reports are in the tree at `d5907ca`.

### Four-stream reference run (2026-12-19)

Direct, served, two Macs, resident 1214, unthrottled, memory prefix tier at its default and SSD tier off. Each burst
released four distinct short prompts together (thinking, T 1.0, `top_p` 0.95, fixed per-prompt seeds, `max_tokens`
2048 except W at 128). The **steady window** starts at the latest first-token stamp plus two median cycle gaps and
ends at the earliest last-token stamp minus two median cycle gaps (cycle gaps are token gaps above 2 ms). Validate
against `leo.load_intervals`: four decoding, zero prefilling, 4.00 rows per tick in the window. **Steady aggregate**
is the total tokens stamped inside that window divided by its duration, not a rate over all requests' lifetimes.

Accepted pair 1, arm U (unchanged `f03b94c`): after resetting the two Engram tables to zero residency, launch 1
ran W, discarded A, then measured B and C (state P, a controlled cold-restart proxy, not representative serving).
Launch 2 repeated the same prompts and seeds (state Wm); it started at 22.72 GB resident, with 0.0 GB faulted in
by the warm measured bursts. P's B and C faulted in 6.09 and 5.51 GB. Both launches held four-way occupancy
(share 1.000 at 4.00 rows per tick), with no gap above 300 ms in the measured windows. Available memory start
gates were 71.3 / 66.5 GB (host-b / host-a).

| Burst | State P steady aggregate tok/s | State Wm steady aggregate tok/s |
|---|---|---|
| B | 215.3 | 226.6 |
| C | 210.0 | 220.3 |

This run was the baseline of the Engram CPU-stream hand-off, arm H, which moved Engram's contiguous input copies off the
GPU. Direct matched-residency comparison with accepted pair 1: steady aggregate +1.34 % Wm and +0.82 % P (paired ratios
across B and C). The other pair was rejected for foreign CPU load; even the accepted pair had unmatched background CPU
that could favour the candidate. With one accepted pair there is no interval, and +1.34 % misses the 1.5 % warm floor.
Do not ship; this does not establish no effect. The copies moved to the CPU stream later, together with one row read per
table for all streams (below, "Batched Engram rows").

### One-stream decode profile

2026-12-18, two Macs, resident 1214, unthrottled: two untraced single-flight launches, thinking high,
T 1.0, top_p 0.95, fixed seeds, cap 1,024, logprobs off. Pooled delivered tok/s at short / 4.6K / 16.6K were
95.47 [93.00, 97.78] / 100.84 [99.02, 102.74] / 96.94 [94.45, 99.56] (descriptive 95 % bootstrap over prompt
IDs, two distinct prompts in each long cell); p95 all-gap inter-token latency was 24.33 / 27.58 / 26.17 ms.
Most cycles verified two rows; routed MoE was the largest isolated cost. Every measured 1K crossing took
79–120 ms. Prioritize exact two-row MoE tests and the crossing spike; the matched-token recovery forecast
was 0.23–1.12 ms per cycle depending on context, not a measured saving.

### One-stream decode interventions

2026-12-18, two Macs, resident 1214, unthrottled single-stream thinking, T 1.0, top_p 0.95, fixed seeds.
Queueing pending compressed index keys for asynchronous evaluation after the verify packet moved work out of the
crossing cycle without changing values. Three valid warmed crossover pairs (two candidate-first, one base-first;
four short crossing prompts per arm, cap 1,100) saved 62.8–76.2 ms at all 12 crossings of position 1,023 and
0.300–0.331 ms per short cycle on the delivered clock. Steady attribution is supportive, not a gate pass:
the fourth pair was invalid. Adopt index-key queueing; exact R2 reuse stopped at its gate and the solo draft
path stayed unchanged (the keep-read to verify boundary was not measured).

### One-stream rows MoE

2026-12-18 and 2026-12-19, resident 1214, both Macs, unthrottled: two dispatches instead of three and a cheaper fp4 decode
saved 0.0050–0.0063 ms per layer in isolated R2 MoE with resident weights. Served, matched-token thinking A/B
(high, top_p 0.95, fixed seeds, 1,024-token cap, eight short requests per arm, four pairs balanced by order):
−0.210 ms per cycle and +1.17 % on the rank-0 cycle clock. The 4.6K and 16.6K estimates were inconclusive against
order and control spread. Keep the bit-identical rows kernel; the controls did not expose a larger recoverable
share of the read roofline.

### One-stream decode operators and dispatch boundaries

2026-12-23, two Macs, resident 1214, unthrottled, thinking T 1.0, top_p 0.95, one stream; served launches untraced and
traced, and operators replaced in place on a replayed served cycle (docs/ops.md, "Decode operator profile"). Cycles that
verify a depth-1 draft at R = 2 were 68 % of decode time. Of their 16.9 ms the GPU spent 13.7 in the verify's layers, 2.0
in the draft and 0.85 in the head and sampling, and idled 0.12. MoE up and down took 5.7 ms of a 15.0 ms verify, at 0.87 of
a plain read of the same bytes; no launch shape read faster on the real routes, and more threads made up slower.

- Port plain decode's folds to R rows first, and time each step at R = 2: at R = 1 plain decode's ordinary layer is
  25.6 ± 4.7 µs shorter than the verify's 258 (GPU time, bit-equal hidden state), most of it from the folds. The next
  two entries take that saving apart and have the folds at R = 2. The fused kernels use one link only.
- Value a dispatch boundary at 0.2–2.9 µs (16 edges of an ordinary layer, 0.9 ms per verify if they added up). A fold
  also removes a launch and a tail: plain decode's five save about 4 µs per dispatch at R = 1, boundary included, but
  at R = 2 the three local ones save about 2 each, and of the two sums one saves 3 and the other costs 3. Time each
  one.
- Leave the command-buffer limits: raising them removes the split after every MoE up and saves 0.05 ms per verify of one
  stream. For several streams see "Batched verify: where command buffers end".
- Do not precompute the top-k routes, raise up's threads per group, or use the native tensor multiply at two rows: at
  most 6 % of up, slower, and 1.8 times slower.
- A TP sum exposes about 2.5 µs of exchange and 5–6 µs of local work, twice per layer.

Compare variants inside one process only: launches doing identical work differed by 0.4–0.9 ms per cycle, cause unknown.
Operators do not add up in wall time (−3.7 to −4.9 ms over a verify), because a block of stubs waits for the host; in GPU
time the ordinary layers leave no resolved residual.

### Two-row verify: local folds

2026-12-23, two Macs, resident 1214, unthrottled; one replayed served cycle (depth 1, R = 2, position 275), variants
interleaved in one process, four launches in two mirrored pairs, bits equal through every rollback. The three folds of
`kernels/leo/verify_fold/` (mix + pair, P·V + merge, mix + gate) shorten an ordinary layer by 5.3–6.1 µs of 318 (GPU
time) and the verify by 0.22–0.28 ms of 15.0–15.2 (wall): about half of what they were built for, and too little for a
served comparison to show. Alone, mix + pair saves 1.4–1.7 µs, P·V + merge 1.8–2.0 and mix + gate nothing resolved; beside
the other two mix + gate saves 1.6–2.1. Keep all three at two rows. P·V + merge at R = 3 saved 0.17 ± 0.03 ms of 20.3 in one
launch (before the grouped experts below) and had no valid repeat; the next entry has 3 to 5 rows.

### One-stream verify: local folds at 3 to 5 rows

2026-12-24, two Macs, resident 1214, unthrottled, bits equal through every rollback. **One stream's verify of 3 to 5 rows
takes P·V + merge and mix + gate in one dispatch each** (`kernels/leo/verify_fold/`), 80 dispatches fewer. In one replayed
cycle per shape this saves 0.44 ms of 18.1 at 3 rows, 0.20 of 19.4 at 4 (0.22 of 20.3 in a longer context) and 0.10 of 21.0
at 5. Batched decode steps and ragged verifies keep their kernels.

P·V + merge and, at 3 rows, the gate are the two-row kernels. From 4 rows the normed rows no longer fit threadgroup memory
(41,668 bytes at 4 rows; the limit is 32,768), so there every lane makes the normed values that it reads
(`leo_verify_fold_gate_inline`).

Method: a served cycle of a sampled stream (T 1.0, top_p 0.95), one snapshot per shape, replayed as whole verifies; wall
time from the start of the build until the packet is read; every variant in every round, two launches per shape, the second
with the order mirrored, pooled over blocks of two mirrored rounds. µs, differences to the separate kernels on rank 0 with
95 % intervals; rank 1's agree within 1 µs. All eight launches were valid by the rules set before the runs, with at most 0.7
cores of foreign load on average, and no round was left out. The bar, set with them: at 4 rows near position 300 at least
100 µs, by each launch within its interval, and no loss in the long context nor at 3 and 5 rows (mean at most 0, upper end
at most +30).

| rows, position | blocks | separate kernels | the same again | P·V + merge | both folds, as adopted | the gate's part of it | both, the gate part after part |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3, 432 | 150 | 18,144 | −17 ± 29 | −421 ± 28 | −443 ± 32 | −23 ± 34 | – |
| 4, 306 | 300 | 19,438 | −7 ± 18 | −82 ± 20 | −203 ± 20 | −121 ± 20 | +64 ± 21 |
| 4, 4,780 | 150 | 20,255 | −9 ± 29 | −99 ± 34 | −217 ± 32 | −118 ± 36 | +9 ± 31 |
| 5, 318 | 150 | 20,997 | −30 ± 32 | −32 ± 32 | −102 ± 30 | −70 ± 29 | +266 ± 43 |

- **The bar is met.** The two launches at 4 rows and position 306 saved 186 ± 27 and 220 ± 29.
- **Not resolved on their own:** the gate at 3 rows, which stays because the rule set beforehand keeps it when it is not
  slower on average; and P·V + merge at 5 rows.
- **Unexplained: P·V + merge saves about five times as much at 3 rows as at 4.** One launch of 2026-12-23, before the
  grouped experts, had 167 ± 29 at 3 rows. With one snapshot per shape, the saving of other cycles may differ.
- **Not adopted: the gate part after part.** A threadgroup holds half of each normed row, sums the two parts of the dots that
  read it, then takes the other half; twice the experts per threadgroup, bits equal. It is slower than the two dispatches it
  replaces: beside P·V + merge it gives back more than that fold saves. Why was not traced. The kernel is not in the tree.
- Not timed: a served cycle; greedy blocks of 3 and 4 rows, which run on the rows kernels and take the folds too; a window
  that still fills, where only the gate folds; 6 rows, which keep the separate kernels; and making the normed values where
  they are read at 2 and 3 rows.

### Two-row verify: TP sums inside their neighbouring kernels

2026-12-23, two Macs, resident 1214, unthrottled; one replayed served position (275), variants interleaved in one
process, bits equal to the separate kernels. GPU time per ordinary layer, 95 % intervals. **Not adopted at two rows:
with the peer's messages already in place, fusing both sums changes a layer of 305–307 µs by −0.5 ± 0.4 µs on rank 0
and +0.3 ± 1.9 on rank 1, against a stop line of 4 µs saved.** `wo_b` and the MoE's `down` also staged the messages,
the FFN's mix and `hc_post` also received them, row 0 with a seq in every line on link 0 and row 1 dense on link 1.

- Sum 0 alone saves 3.1 ± 0.5 / 3.3 ± 1.3 µs (0.15 ms of a verify's wall time), sum 1 alone costs 3.5 ± 0.5 / 3.3 ±
  1.3, cause unknown. One launch, not repeated.
- Not measured: with real sums a layer takes 6–8 µs longer than with the peer's messages in place, and a fused sender,
  which stages its message earlier, may hide part of that. Only a transport that carries fused messages on both links
  could show it.
- **Where plain decode's saving at one row comes from:** in two mirrored launches its layer was 22.7–24.2 µs shorter
  than the verify's one-row layer. Switched into that layer, its five folds together save 19–21 µs, and committing
  every eighth layer instead of every one accounts for 2–3 more. One at a time: mix + pair 4.0–5.0, P·V + merge
  3.4–3.9, mix + gate 2.2–2.7, sum 0 6.2–6.6; and, against the layer that already has decode's `up`, sum 1 2.7–3.0 and
  both sums 8.2–8.9. These are the ranges over launches and ranks; the 95 % half-widths are 0.5–2.2. Decode's unfused
  `wo_b` and `down` with separate sums save nothing, so the sums' part is the hand-off. Diagnostic only: the variants
  with a fused sum also made extra copies of the residual, and what these cost is not resolved.
- Those copies are the window kernels' `contiguous` on their inputs, which copies a buffer that MLX's allocator handed
  out with more than 16 KiB of slack. Plain decode made up to 69 per step (medians 46–67) in that probe, but almost
  none in a traced served launch: 89 and 17 on the two ranks over 1,024 steps. A probe of the window kernels has to
  count them.

### Two-row verify: the shared expert in `up`, the pair fold's loads

2026-12-23, two Macs, resident 1214, unthrottled; variants interleaved in one process, two mirrored launches each. Not
adopted:

- **`leo_moe_rows_up` has no slow shared-expert tail:** without that branch, up + down take 11.4–12.9 µs less per layer
  of 147–160 (wall, served routes), about what reading its 12.2 MB should cost (11 µs at 1.09 TB/s, estimate).
- **Faster loads in `leo_verify_fold_pair`** (one replayed cycle, position 275, bits equal), against a bar of 2 µs per
  ordinary layer of 313 (GPU time): four steps in flight +0.2 ± 0.5 / +0.8 ± 0.6; the final mix and the pair at 224 ×
  256 threads as two dispatches −0.6 ± 0.4 / −0.3 ± 0.7.

### Two-row verify: accept kernels, Engram projections, source-layer GEMVs

2026-12-23, two Macs, resident 1214, unthrottled; one replayed served cycle each of a short and a long request (depth 1,
R = 2, positions 275 and 4,768), variants interleaved in one process, bits equal through every rollback. Wall times: four
launches in two mirrored pairs, 288 untraced rounds each, pooled, 95 % intervals. GPU times by layer: four earlier traced
launches. Both savings below are resolved, but neither is shown to lie above its line: they clear it by 5–10 µs, with
intervals of ±19.

- **Accept rule in two kernels** (docs/kernels.md, "Fused sampler"): takes 45 ± 19 µs off the verify; line 40. Kept.
- **Engram projections ahead of their layers:** each table's rows in an evaluation of its own, layer 1's projection
  beside layer 0, layer 14's beside layer 2. Kept. With the row ids handed over on the CPU stream ("Batched Engram rows",
  below) they take 88 ± 19 µs off the verify (line 80); the hand-over alone 38 ± 19, the rest over it 50 ± 20 (line 40).
  The replay reads the same table rows every round, so they were always warm; cold rows were not measured. The steps
  were not resolved one by one. By GPU time, the whole set takes 168–182 µs out of layer 1 and 102–107 out of layer 14,
  and costs layer 2 81–90. Layer 1's own share is not shown: its projection slows layer 0 by about as much as it saves
  (layers 0 and 1 together: −18 ± 39).
- **The source layers' compressor and head-weight GEMVs once for both rows,** not adopted on a timing that was wrong: it
  evaluated only the selected ids and the pending rows, so at position 275 MLX never ran the pooled rows, their norm, RoPE
  and pack or the index keys. Its "1–12 % of that branch" does not stand. The compressor's part was measured again with
  every output ("One-stream verify: the source layers' compressor and index keys", below), the head weights' part was not.

For another attempt at side work: a command buffer that waits for a shared event holds back every later buffer of its
queue, one whose inputs are ready passes earlier ones that wait for a fence, and MLX's `where` flushes bf16 denormals.
The second of these is not reliable: the next draft's keys never passed ("One sampled stream: the next draft's keys beside
the gather", below).

### Two-row verify: idle memory time

2026-12-23 and 24, resident 1214, unthrottled; one replayed served cycle (depth 1, R = 2, position 275), variants
interleaved in one process, two mirrored launches each, bits equal. GPU time per ordinary layer of 312–313 µs on two
Macs; docs/ops.md, "Decode operator profile", has every variant. Nothing adopted:

- Do not read the next dense weights (wq_b, wo_a, wo_b) ahead: the best of ten placements saves 1.6–2.0 µs against a bar
  of 4. Their lines survive 40–60 MB of other reads and do help, but fetching them early costs more than that.
- Do not run the two rows as two lagged one-row chains: 1.24–1.25 ± 0.07 times the two-row layer (one Mac, no peer, not
  the served activations). The second chain adds 137–138 µs per layer, the second row 64–65, or 79 with its sums staged
  as the chains stage theirs.
- Do not give wq_b a threadgroup per head: 1.24–1.30 times today's GPU-busy time alone, 2.1–2.5 µs slower in place
  (resolved in one launch of two).
- Open: the hyper-connection coefficients off the critical path. With recorded coefficients, and the attention's mixed
  row made inside the pair fold, a layer is 6.6–6.8 ± 0.4 µs shorter. That is an upper bound: a real form computes the
  coefficients beside other work, which should leave about 4.7 (1–7, estimate) against a bar of 6. Before building it,
  time that work live with the coefficients still recorded.

What this layer can still reach at equal bits is about 309 µs (306–313, estimate): some 4 µs from less work per slot in
the MoE's up (both matrices in one loop, a cheaper route choice, bf16 activations; not tested together) and nothing
booked for the open item.

### Grouped experts at 3 to 5 rows

2026-12-23, two Macs, resident 1214, unthrottled, bit-identical outputs. Paths interleaved in one process, two launches,
routes and blocks from served requests. **A verify on the tiles takes the grouped experts from 3 rows (was 5), a draft
pass from 5 rows (was 6; from 3 since 2026-12-24, below).** Against the tiles they save 38–41 µs per layer at 3 rows and
54–55 at 4; a whole sampled verify takes 1.2–1.3 ms (6 %) and 2.4–2.5 ms (11 %) less, a whole five-row draft
0.64–0.67 ms (13 %). With no expert shared between rows, the worst case for grouping, they still save 39–40 and 48 µs
per layer (one launch).
Served one-stream thinking (T 1.0, top_p 0.95, 12 fixed prompts, 6,263 cycles), one launch against two with the old
thresholds, all with identical tokens and cycles: −0.26 ms per cycle on average (95 % interval −0.31 to −0.19, bootstrap
over requests), after subtracting each request's change in its two-row cycles at depth 1, which these thresholds do not
touch.

Measured the same way at 2 rows and not adopted: the grouped experts, about 10 µs per layer slower; one `up` loop over
w1 and w3 with a single activation load, 2.9–3.5 µs faster, under the 4 µs bar; one step of weight lookahead in `up`,
under 1 µs; `down` with 8 output rows per threadgroup, 4 µs slower. Reading `up`'s expert bytes takes 85–89 µs per
layer whether the kernel finds an expert by its index or has it bound in advance (86–89): addressing costs nothing
measurable, and no saving follows from it. The candidate kernels and their probe arms are not in the tree.

**A draft pass takes the grouped experts from 3 rows (2026-12-24, was 5).** One Mac, unthrottled, the test draft's trained
weights with random residuals and head rows, sums and the gather stubbed; queued chains of whole prepared drafts, sampled at
R = 2 (depth 5: R = 6), paths interleaved in one process, two processes with the order mirrored. Medians, the differences
paired, bits equal; the 95 % intervals of the differences reach at most 0.01 ms from the median at 3 and 4 rows and 0.02 at 5.
The threshold counts the rows of all streams, so passes whose rows share few experts were measured too: they gain as well,
0.16 ms with three streams and 0.07 with four.

| pass | distinct experts per stage | rows kernels, wall, ms | grouped − rows, wall, ms | grouped − rows, GPU busy, ms |
|---|---:|---:|---:|---:|
| one stream, depth 3 | 6.8 of 9 | 2.72 / 2.72 | −0.160 / −0.160 | −0.144 / −0.155 |
| one stream, depth 4 | 7.0 of 12 | 2.85 / 2.85 | −0.039 / −0.039 | −0.046 / −0.036 |
| one stream, depth 5: the control, grouped before | 8.3 of 15 | 3.71 / 3.71 | −0.622 / −0.609 | −0.609 / −0.611 |
| 3 streams, depth 1 | 8.7 of 9 | 2.63 / 2.63 | −0.162 / −0.159 | −0.165 / −0.164 |
| 4 streams, depth 1 | 11.2 of 12 | 2.73 / 2.72 | −0.073 / −0.071 | −0.078 / −0.076 |
| the three stages' experts alone, 3 rows | 9 of 9 | 0.615 / 0.610 | −0.180 / −0.179 | −0.182 / −0.181 |
| the three stages' experts alone, 4 rows | 12 of 12 | 0.584 / 0.584 | −0.077 / −0.076 | −0.079 / −0.080 |

0.20 ms per four-row draft was the bar set first; a rehearsal suggested it would be missed, and before the timed runs it was
changed to 0.10 ms at three rows, a resolved saving at four and nothing slower. The first bar was indeed missed; the second
is met. Not measured: a served cycle, two Macs, the served weights, and 2 rows.

### One-stream draft: exact fusions

2026-12-23, one Mac, unthrottled, test draft with random residuals and head rows, sums and the gather stubbed; queued chains
of dependent work with an uncounted lead-in, variants interleaved in one process, two processes each; GPU-busy time,
medians, bits equal. **One stream's draft runs on fused kernels (docs/kernels.md, "Draft of one stream"): a depth-1 draft
at R = 2 encodes 129 dispatches instead of 277 and takes 195 / 200 µs less of 1,916 / 1,898** (added from the medians of
paired differences). Not measured in a served cycle.

- Within the stages, five fusions take a depth-1 stage from 56 to 19 dispatches and save 38.3 / 38.6 µs of 283, about 1 µs
  per dispatch removed. That is under the 50 µs set beforehand as worth more work, so no further stage fusion. A depth-5
  stage saves 21 of 668. Each of the five costs 4–27 µs to take out of the set, RoPE with the casts too, which alone is
  8 µs slower than the separate calls.
- Around the stages, taken out of the set: the last norm 29 / 28 µs, the committed rows' main norm 11 / 11, the taps in one
  call 7 / 7, the Markov head with its gather and sum 6 / 5. The first residual by one gather saves 25 / 25 alone but costs
  an unresolved 2 / 2 to take out, so it overlaps with the others; kept, because this set as a whole is what was measured.
- Not adopted: the committed keys fused with their merge into the ring (+1.6 [−0.9, 4.0] / −1.5 [−3.5, 0.4] µs to take out)
  and the FFN's `hc_post` folded into the next stage's mix (1–2 µs, and it couples two stages).
- At depth 1 `wo_a` and its act-quant run in one dispatch on an MXFP8 copy of the weights that holds every bit
  (docs/kernels.md), which brings a draft from 129 to 126 dispatches. 2026-12-24, same method, the baseline the fused
  kernels with `wo_a` in bf16: 35 / 37 µs less GPU-busy time per depth-1 draft, of 1,693 / 1,696. Every interval of
  depth 5 and of two depth-5 streams holds 0. Two earlier runs under heavy foreign CPU load read 38 / 38. Its
  served effect was not measured on its own. Two to five rows have a kernel of their own since: the entry after the next.

Keep the GPU busy between samples. With one blocking evaluation per stage the same stage took 504 µs instead of 283, probably
because the GPU's clock drops in the gaps, and the fusions seemed to save 83.

### Sampler: partials combined in registers

2026-12-24, one Mac, unthrottled, bit-identical outputs. **The sampler's kernels load the lists of per-chunk partials together,
one entry per lane, and add them in the registers in the same order** (docs/kernels.md, "Fused sampler"), where every thread
used to loop over the lists itself. Same dispatches, except that a drafted token is now viewed as u32 instead of cast by a dispatch
of its own. A four-row draft takes 0.21 ms (7 %) less on rows as sharp as recorded drafts', a verify's sampler and a plain pick
0.05 ms less.

Method: both versions in one process, interleaved in mirrored rounds; queued chains of whole prepared drafts of one stream at
R = 2, T 1.0, top_p 0.95, on the test draft's trained weights with random residuals, sums and the gather stubbed. Wall time,
medians of paired differences with 95 % intervals, µs; two processes, the second with every round's halves swapped. The same
version against itself stayed within 4 µs. The bar, set beforehand: 100 µs per four-row draft on sharp and on random rows in both
processes, and nothing slower.

| | before | new − before, first process | second process |
|---|---:|---:|---:|
| draft of 4 rows, sharp | 2,777 | −209 [−215, −199] | −207 [−209, −203] |
| draft of 4 rows, random | 2,828 | −241 [−249, −239] | −229 [−241, −225] |
| draft of 1 row, sharp | 1,766 | −50 [−51, −48] | −52 [−54, −50] |
| draft of 3 rows, sharp | 2,546 | −160 [−163, −156] | −156 [−159, −154] |
| draft of 5 rows, sharp | 3,008 | −272 [−275, −268] | −263 [−268, −261] |
| draft of 4 rows, wide | 3,011 | −337 [−338, −332] | – |
| a verify's sampler and accept rule, 2 / 4 / 5 rows | 143 / 143 / 148 | −51 / −49 / −49 | – |
| a plain pick, no probabilities written | 139 | −51 [−51, −50] | – |

- **The rows.** Sharp: whole logit rows of the target, picked so that their top probability follows recorded drafts' at each
  position. Random: 64 random head rows over and over, which the trained Markov bias peaks. On both the selection's levels 1 and 2
  find nothing to do. Wide: the target's rows that leave most entries after level 0 (6,258 to 8,517), so that level 1 works.
- **The draw alone,** the new draw behind the old kernels, saved nothing resolved on sharp rows (−2 [−6, 7] per four-row draft) and
  32 [27, 43] on random ones. On rows as sharp as recorded ones the saving therefore comes from the kernels before it: the sum,
  the selection levels, compact, cut and the write. It was not split among them.
- **Why,** as far as this shows it: the gain per call is the same for a verify's 2 and 5 rows and for one plain pick, so it does
  not grow with the data. That fits threads that waited for their loads in a long loop, but the loads themselves were not measured.
- Not measured: a served cycle, two Macs, the served weights, several streams.

### One-stream draft: `wq_a` + `wkv` and `wo_a` at 2 to 5 rows

2026-12-24, one Mac, unthrottled, bit-identical outputs. **From two rows, one stream's draft stages take `wq_a` and `wkv` in one
dispatch that reads the act-quant from the mix itself, and `wo_a` with its act-quant in one dispatch on the MXFP8 weights**
(docs/kernels.md, "Draft of one stream"). Timed one at a time, they take 0.076 and 0.048 ms off a four-row draft of 2.57 ms.
**The two together, as they run now, were not timed.**

Method: as for the sampler (above), on the new sampler: every version in one process, interleaved with the old kernels; whole
prepared drafts, behind R = 2 unless noted. Wall time, medians of paired differences with 95 % intervals, µs. One process; no
second one has confirmed it. The old kernels against themselves stayed within 5 µs. The bar, set beforehand, per four-row draft
on sharp and on random rows: 40 µs for the pair, 25 for `wo_a`, 15 for the committed keys, and no row count from 2 to 5 slower.

| draft | before | pair, from the act-quant's rows | pair, from the mix's rows | `wo_a` | committed keys |
|---|---:|---:|---:|---:|---:|
| 4 rows, sharp | 2,569 | −56 [−58, −53] | −76 [−78, −74] | −48 [−52, −46] | +4 [2, 9] |
| 4 rows, random | 2,583 | −62 [−65, −59] | −78 [−81, −73] | −54 [−57, −49] | +8 [5, 12] |
| 4 rows, sharp, behind R = 5 | 2,601 | −54 [−62, −50] | −76 [−79, −71] | −43 [−48, −38] | −6 [−12, 1] |
| 2 rows, sharp | 2,102 | −17 [−19, −13] | −29 [−32, −26] | −47 [−52, −46] | −2 [−6, 0] |
| 3 rows, sharp | 2,372 | −56 [−57, −53] | −77 [−80, −71] | −46 [−49, −43] | −4 [−8, −2] |
| 5 rows, sharp | 2,752 | −55 [−56, −49] | −74 [−79, −70] | −10 [−13, −3] | −6 [−13, −2] |

- **The combination.** The nearest one timed had the pair on the act-quant's rows, `wo_a` and the joined committed keys: −129
  [−132, −127] on sharp and −133 [−137, −127] on random rows at 4 rows, −85 at 2, −127 at 3 and −79 at 5.
- **The pair reads the mix's f32 rows,** which hold the act-quant already: 16 to 20 µs more per four-row draft than from the
  act-quant's bf16 rows, and that dispatch goes.
- **`wo_a` gains only 10 µs at 5 rows.** Not explained.
- **Not adopted: the committed rows' three `wkv` in one dispatch.** It missed its bar and made four-row drafts slower by 4 and 8 µs.
- Not measured: a served cycle, two Macs, the served weights.

### Batched verify: P·V and the merge in one kernel

2026-12-24, two Macs, resident 1214, one replayed eight-stream call, 48 interleaved rounds, equal bits: at 16 / 17 rows
the verify (48.2 / 52.9 ms of GPU time) took 0.39 / 0.61 ms more with the two-row fold's grid, and 0.10 / 0.29 more with
the best of three grids that keep the running sums in registers. Not adopted; the kernels are not in the tree.

### Batched verify: dense projections on the tensor unit

2026-12-23 and 24, two Macs, resident 1214, unthrottled. Verifies of two or more streams with 9 to 32 rows run `wq_a` +
`wkv`, `wq_b`, `wo_a` and `wo_b` as one tensor-unit product each and read the MXFP8 weights in place. Solo blocks, single
streams, plain decode and calls of up to 8 rows keep their kernels and bits. Adopted; docs/kernels.md, "Dense projections
on the tensor unit", has the kernels, the measurements and what did not count.

- **Exactness.** Only the order of the fp32 sums differs. That a row's bits do not depend on its place, its neighbours or N
  is tested, not documented by Apple, so it is pinned to the GPU, the macOS build and the kernel sources. A start-up check
  repeats it on every rank; unless all pass with the same digest, every rank keeps the tiles.
- **In place,** eight streams: 1.35, 2.55 and 2.66 ms off a verify at 16, 17 and 20 rows.
- **Served,** eight streams, thinking, T 1.0, `top_p` 0.95: cycles are reliably shorter by about 1 to 2 ms; the exact size at
  17–20 rows is known to about ±0.5 ms. Cycles with fewer streams were not evaluated.
- **Seven streams,** in place on real texts, 17–21 rows: 1.1–1.8 ms at MLX's limit of 32 dispatches per command buffer,
  2.6–2.9 at 64. At 32 the buffer then ended between the shared and the routed `up` (next entry).
- **NLL** on the standard texts, limit ±0.005 nats per token for the mean and its whole 95 % interval: −0.0022 at 9–16 rows,
  −0.0023 at 17–32. An earlier test on forced long documents missed it at 24 rows but cannot resolve it (0.42 nats of spread
  per token); the batched tiles miss it too, at 16.
- **Accuracy** against fp64 sums, real weights and activations: RMS error 1–3 % below the tiles', 15–25 % below
  `quantized_matmul`'s.
- **Not taken: a second tile set for 9–16 rows.** One set for the whole band costs about 0.3 ms per verify there (one Mac, the
  operators alone) and passes without it.
- **Not taken: `wq_b` on its old kernels.** It makes the verify 0.2–0.5 ms slower at 9–24 rows.
- **Not taken: Engram and the index query in one pass on the SIMD units,** which keeps every bit. One Mac, 24 rows, per verify:
  0.13 ms saved against 0.77 on the tensor unit (wall time, in the probe). The layout timed there took 376 µs per Engram call.
  The best one took 283 µs of GPU time in a separate bench; `each_row` took 444 µs in the probe and 442 in the bench. The
  tensor unit takes 133 µs of GPU time, so even with that layout Engram's two calls would cost 2 × 150 µs = 0.3 ms more.
- **Engram's `wkv`** (layers 1 and 14) runs there too since 2026-12-24, in the same calls: 0.12, 0.29, 0.57 and 0.87 ms less per
  verify at 9, 16, 24 and 32 rows, in place, the smaller of the two ranks' savings. The RMS error of its sums is 1.17 times
  `each_row`'s. NLL as above: +0.0010 at 9–16 rows, +0.0009 at 17–32.
- **The index queries** (`indexer.wq_b`, eight layers) run there too since 2026-12-25, in the same calls when a stream selects
  on its block, on the operand that `attn_mid` already writes: 0.15, 0.16, 0.26 and 0.36 ms less per verify at 9, 16, 24 and
  32 rows and 0.25 at 7 × 3, in place at 16K tokens, the smaller of the two ranks' savings (limit 0.10 at 24 rows). Served
  speed was not measured. That is more than one-Mac times of the calls suggested (0.18 at 24 rows), and the difference is
  unexplained: the ends of command buffers move in layers 28, 32 and 36, but what that is worth was not separated.
  The RMS error of the sums is 1.05 times `each_row`'s. NLL: −0.0002 in both bands, limit as above; the standard texts are too
  short to select on their block, so each got 4,096 tokens of real text in front.
- **The MoE's shared expert** runs there too since 2026-12-25, in the same calls and every layer: 0.51, 0.38, 0.65 and 0.70 ms
  less per cycle at 9, 16, 24 and 32 rows, in place, the smaller of the two ranks' savings. That was before the index queries
  moved there, with both paths on `each_row` for them; together the two were not measured. The RMS error of its sums is 0.88
  times the tiles'. It has two tile sets, up to 16 rows and above, with the same bits. The saving at 24 rows is about twice the
  0.32 ms of a one-Mac bench, and the reason is not known: it is not the ends of command buffers, which are the same on both
  paths, and in the bench the saving grows with the number of distinct routed experts (24 rows: −0.04 ms with 24 distinct
  experts per layer, 0.45 with 80, 0.82 with 144; 2026-12-25, one Mac, production's buffer limits, an eval per layer).
  NLL on the index queries' texts: +0.0004 in both bands, limit as above.

### Batched verify: where command buffers end

2026-12-24, two Macs, resident 1214, unthrottled, whole verifies of 16K contexts, every path on the same caches in one process,
equal outputs. MLX ends a command buffer behind the first dispatch over its limit of 32, whatever runs side by side there.

- **The limit stays 32** for the process. At 64, on the wide tiles (50 rounds), a verify gained 0.09 ms at 8 streams × 16 rows and
  0.11 at 7 × 20, but lost 0.06 at 8 × 20, 0.10 / 0.12 at 8 × 32 and 0.15 at 7 × 16 (rank 0 / rank 1, or both). The rule set
  before allowed 0.05. On the tensor unit 8 × 20 lost 0.30 / 0.26.
- **The place counts, not the number of buffers.** At 8 × 16 a limit of 32 ends the tiles' buffer between two parts of `wo_a` that
  run side by side. Limits of 31 and 33 move that end by one dispatch and gain 0.22 and 0.16–0.17 ms.
- **Seven streams on the tensor unit: an end of their own behind the attention's sum. Adopted, and removed on the same day** (last
  bullets). Dispatch 33 of their ordinary layers was the MoE's shared `up`, and the routed `up` beside it had to wait. Nothing
  runs beside the sum. Saved per verify in ms with 95 % intervals, 64 reps in two launches of opposite order; at 8 × 16 and
  8 × 20 about 156, with a third launch:

| Streams × rows | Verify | Rank 0 | Rank 1 |
|---|---:|---:|---:|
| 7 × 17 | 51 | 1.49 [1.41, 1.56] | 1.45 [1.42, 1.49] |
| 7 × 20 | 56 | 1.55 [1.48, 1.63] | 1.57 [1.53, 1.61] |
| 7 × 21 | 57 | 1.57 [1.49, 1.65] | 1.61 [1.57, 1.66] |
| 8 × 16 | 46 | −0.02 [−0.07, 0.03] | −0.02 [−0.04, 0.00] |
| 8 × 20 | 55 | −0.10 [−0.14, −0.05] | −0.08 [−0.10, −0.05] |
| 8 × 32 | 74 | 0.03 [−0.05, 0.11] | 0.00 [−0.04, 0.04] |

- **Only there.** The measured build ended the buffer for every batched call. With eight streams the limit parted nothing that ran
  side by side, and 8 × 20 lost more than the 0.05 allowed. So a call ended it only when the shared `up` could be dispatch 33: with
  B streams whose windows were full it was dispatch 19 + 2B, or one later when MLX first copies the attention sum's input, which
  it does when that buffer is more than 16 KiB too large.
- **Removed.** With the packed operands and one window kernel (next entry) the shared `up` of such a layer is dispatch 17 at any
  number of streams, 18 with the copy, and the layer has 23 or 24 (since 2026-12-25 one more each, the shared expert's pack). The
  limit no longer reaches the two `up`, and the end cost 0.11 ms [0.09, 0.14] at 7 × 3.
  `the_limit_never_parts_shared_and_routed_up` counts the dispatches of the reduced model at 2 to 8 streams and 9 to 32 rows, and
  fails when enough are added for the limit to reach the two.
- **Index sources, by counting (2026-12-25).** When every stream selects on its block, the limit does fall between the two `up` in
  layers 28, 32 and 36 of a call of four streams, or of three when MLX copies the sum's input. Without the shared expert's pack
  it was five streams, or four. Three such layers are an estimated 0.15 ms per verify (1.5 ms were 30 layers); not measured. In
  layers 2 to 20 the count changes with the contexts too: in a traced run of two streams the shared `up` of layer 2 was dispatch
  49 in one call and 37 in the next. At the one length that `the_limit_parts_the_two_up_in_few_index_sources` counts, the limit
  falls there in layers 2, 8 and 20 of four streams with the copy. In that trace (both ranks, no copy) it parted the two in no
  layer.
- **Not covered by these tests:** index sources at other context lengths, or when not all streams select on their block; calls
  off the tensor unit, up to 8 rows or when the start-up check fails (at 8 × 1 their shared `up` is dispatch 32, or 33 with
  the copy); and calls with a stream that still fills its window. Of 89
  such calls counted on the reduced model (2 to 8 streams, 9 to 32 rows, the attention's sum added) the limit can part the two
  `up` in six. That changes a call's time, not its bits.
- Another launch does not count: 13 cores of foreign CPU load on host-b, against a limit of 4. Served speed was not measured.
- **Unknown:** why an end inside a layer can gain or lose when it parts nothing.

### Batched verify: packed operands and one window kernel

2026-12-24, two Macs, resident 1214, unthrottled. Two changes that keep every bit, both adopted:

- **Packed operands.** `wq_a` + `wkv`, `wq_b` and `wo_a` on the tensor unit each had a dispatch in front that turned act_quant's
  values into codes and scale bytes. The attention mix, `attn_mid` and the P·V merge now write those themselves
  (docs/kernels.md, "Dense projections on the tensor unit").
- **One window kernel.** In the same calls the window blocks of all streams with a full window come from one `leo_batch_window`
  instead of two copies per stream (docs/kernels.md, "Window blocks of several sequences").

An ordinary layer of a call with full windows goes from 41 dispatches to 23 at eight streams and from 39 to 23 at seven.

**Together they save 0.43 ms per cycle** on the slower rank, the mean of 8 × 2, 7 × 3 and 8 × 3 rows. Verify, host read and
rollback on 16K contexts, another real text for every stream; the arms alternated on the same caches in one process; two
launches in opposite order, 200 rounds per cell, 120 at 9, 12 and 32 rows; equal outputs in every arm and on both ranks. ms
saved per cycle against the tree before both:

| Streams × rows each | Rank 0 | Rank 1 |
|---|---:|---:|
| 8 × 2 | 0.40 | 0.45 |
| 7 × 3 | 0.43 | 0.45 |
| 8 × 3 | 0.46 | 0.47 |
| 8 × 4 | 0.41 | 0.45 |
| 3 × 3 | 0.28 | 0.28 |
| 4 × 3 | 0.29 | 0.29 |

| Mean of the first three, slower rank | ms saved |
|---|---:|
| both | 0.43 [0.41, 0.45] |
| packed operands alone | 0.27 |
| window kernel alone | 0.16 |
| packed operands, on top of the window kernel | 0.27 |
| window kernel, on top of the packed operands | 0.15 [0.13, 0.17] |

- **Short prompts save less.** With 512-token prompts, 8 × 2 rows and 120 rounds, both save 0.23 / 0.17 ms, all of it from the
  packed operands. The window kernel on top of them changes +0.02 [−0.06, 0.10] / −0.06 [−0.10, −0.02]. Alone it makes the cycle
  0.15 [0.07, 0.22] / 0.13 [0.09, 0.17] ms slower. A possible reason, not tested: below 1,023 tokens the source layers run token
  by token, and in the layers with other work the buffer ends that separate side-by-side work rise from 25 to 36 per cycle.
- **The window kernel runs only beside the packed operands,** in calls of 9 to 32 rows. Alone it loses in most smaller calls (below).
- **On an older tree the packed operands alone missed their limit** of 0.2 ms at 21 to 24 rows: 0.19 [0.15, 0.22], before the source
  layers ran one index chain, because the ends of the command buffers moved.
- **Memory.** Behind such a call a stream's cached window is a view of the block that was built for all of its streams. When the
  others stop, the one left keeps the whole block until its next step: at most about 19 MB more for each such call. Plain batched
  decode already did that. The prefix cache stores no windows.
- **A stream that still fills its window** (fewer than 128 tokens) attends token by token. A call with one keeps a pack for `wo_a` and
  that stream's own copies. In served runs with short prompts these were 275 of 2,797 calls of 9 to 32 rows, all within the first
  24 calls; at 16K and 64K there were none.
- **Served speed** was not measured: two launches of one build differ by more than this gain.

**Calls of 2 to 8 rows keep their own copies.** They run off the tensor unit, so they have no packed operands and the window kernel
would have to pay alone. It was allowed to lose at most 0.05 ms in any cell. 2026-12-25, two Macs, resident 1214, unthrottled, 60
rounds in each of two launches in opposite order, equal outputs. ms saved per cycle, rank 0 / rank 1, 95 % half widths 0.02 to
0.07:

| Streams × rows each | 16K contexts | 512-token prompts |
|---|---:|---:|
| 2 × 2 | 1.18 / 1.20 | 1.09 / 1.11 |
| 4 × 2 | −0.21 / −0.21 | 0.03 / 0.01 |
| 2 × 4 | −0.43 / −0.45 | −0.38 / −0.39 |
| 8 × 1 | −0.12 / −0.17 | −0.06 / −0.11 |

**Left open: 2 × 2 gains 1.1 to 1.2 ms** of a cycle of 22.6 ms (16K) and 22.0 (512). Calls of several streams with 2 to 5 rows run
the bq attention, which joins the streams' blocks once more; behind the kernel they are joined already. Whether that is the cause
was not tested.

### Batched verify and draft: the head on the tensor unit

2026-12-24. The vocabulary head of verifies of two or more streams with 9 to 32 rows, and of drafts of two or more streams
with 9 to 40, is one tensor-unit product that reads the bf16 weights in place, once for all rows. `leo_head_rows` reads them
once per call of at most 24 (verify) or 20 (draft) rows. The Markov head, single streams, plain decode and calls of up to 8 rows
keep their kernels and bits. docs/kernels.md, "The head on the tensor unit", has the kernels and their tests.

- **Exactness.** As for the projections: only the order of the fp32 sums differs, row independence is tested and pinned, and one
  start-up result covers the projections, Engram's, the index queries, the shared expert and both heads.
- **A fresh sum per step.** The products of 64 columns are summed from zero, then added. With one running sum per part the
  RMS error against fp64 was about twice `leo_head_rows`'; with fresh sums it is lower than `leo_head_rows`', at the same speed.
- **In place,** eight streams: a verify is 0.27 ms shorter at 16 rows, 0.46 at 20 and 1.12 at 32, a draft pass 0.27, 0.45 and 1.15
  (lines 0.25 at 20 and 0.7 at 32, for each head). At 9 rows either saves 0.03 ms, so the path starts there.
- **Served,** eight short requests, both heads switched from cycle to cycle, every cycle compared with itself: 0.78 ms
  [0.70, 0.88] off a cycle of 54.8 ms at 17–20 rows (line 0.3), 0.49 at 16 and 1.5 to 1.6 above 20.
- **Accuracy:** the RMS error against fp64 on real rows is 0.90 to 0.91 times `leo_head_rows`' (limit 1.2). The paired NLL is unchanged
  to 10⁻⁷ nats per token (limit 0.005).
- Not timed: longer contexts and fewer than eight streams.

### One-stream verify head: both links, one norm

Two changes that keep every bit. Measured on 2026-12-24 on two Macs, resident 1214, unthrottled; served speed was not
measured.

- **The logits gather takes both links.** At R = 2 a rank sends 517,120 bytes, just under the 512 KiB from which MLX splits a
  message, and a one-row draft or step sends 258,560. The limit is now 258,560 bytes. It also moves short prefill slices'
  sums, small split index selections and part of the prefill's Engram gathers (list:
  `crates/leo-mlx-sys/mlx-patches/README.md`, 0006).
- **The final norm is one dispatch** instead of 15: `leo_draft_last`, for a one-stream verify of any width. Batched verifies
  use it too ("Batched verify: one index chain" below); plain decode keeps MLX's chain; prefill has no final norm.

**Method.** A measuring build switched the limit and the norm inside one process, because launches differ by more than the
effect; the switch is not in the tree. The build predates the prefill kernels for routes, SwiGLU and attention, the prefill
chunks in series and the verify's Engram projections ahead of their layers, all of the same day; both sides then lacked them.
Seven launches: four of the collectives, two of the verify, one of prefills. Other processes used at most 0.5 cores on
host-a and 2.7 to 3.6 on host-b, a mean per launch.

- The collectives and the prefills ran in blocks of four evaluations: old, new, new, old, or the mirror image. The order was
  fixed within a launch of the collectives, two launches each way, and alternated from block to block in the prefills.
- The verify ran five settings once a round: before, before again, the norm, the gather, both. Their order was shuffled,
  together with three runs of the norm alone, and the next round reversed it.
- A/A is the difference between two evaluations of the same setting.
- The ranks wait for each other, so their values for a whole verify or prefill are one measurement seen twice, not two.

**Whole two-row verify**, a recorded one replayed 288 times per setting and launch; µs, mean of two launches with 95 %
intervals:

| | Rank 0 | Rank 1 |
|---|---:|---:|
| before | 14,715 ± 8 | 14,714 ± 8 |
| A/A | −0.2 ± 10.2 | −0.9 ± 10.0 |
| the norm | −43.1 ± 9.1 | −43.1 ± 9.0 |
| the gather | −19.3 ± 8.5 | −16.6 ± 8.6 |
| both | −62.4 ± 8.4 | −59.7 ± 8.3 |
| the norm alone, per call | −29.6 ± 0.2 | −34.5 ± 0.6 |

The effect of the norm is averaged over both limits and that of the gather over both norms, so "both" is their sum by
construction, not a separate confirmation. The gather's effect by launch, rank 0 / rank 1: −13.8 ± 14.3 / −11.1 ± 14.3 in the
first, which alone does not resolve it, and −24.7 ± 9.3 / −22.1 ± 9.4 in the second. The norm saves more inside the verify
than alone; why was not examined.

**Whole prefills** from an empty cache, one launch; ms. Both ranks gave the same values to the digits shown:

| Rows | Before, median | Difference, mean with 95 % interval | Largest A/A, median | Blocks |
|---:|---:|---:|---:|---:|
| 26 | 102.4 | −0.75 ± 0.10 | 0.07 | 26 |
| 40 | 78.7 | −0.52 ± 0.08 | 0.09 | 32 |
| 51 | 82.9 | −0.53 ± 0.05 | 0.04 | 74 |

26 rows take longer than 51. Below 32 rows the MoE runs MLX's unsorted `gather_qmm`, from 32 the sorted tensor-unit kernels
(`MoePath::of`). That is the likely reason, but the two paths were not timed here.

**The collectives alone**, `jaccl-bench`'s loop, 300 blocks per size and launch; µs, rank 0 / rank 1, means of the four
launches' medians, and the largest A/A of a launch:

| Message | Bytes per rank | From 512 KiB | From 258,560 bytes | Difference | A/A |
|---|---:|---:|---:|---:|---:|
| gather, one row of logits | 258,560 | 92.6 / 56.6 | 82.8 / 43.5 | −10.0 / −13.6 | 23.4 / 2.3 |
| gather, two rows of logits | 517,120 | 169.0 / 92.1 | 140.0 / 63.1 | −21.8 / −29.2 | 36.9 / 4.4 |
| gather, index selection | 262,144 | 98.7 / 60.0 | 84.2 / 44.2 | −10.5 / −15.9 | 21.7 / 4.2 |
| the same | 393,216 | 144.0 / 88.0 | 111.4 / 59.1 | −22.7 / −29.3 | 34.1 / 4.2 |
| the same | 522,240 | 165.8 / 91.5 | 129.1 / 62.4 | −17.2 / −29.0 | 24.0 / 3.9 |
| sum, 26 prefill rows | 266,240 | 96.4 / 83.1 | 72.4 / 57.0 | −24.1 / −25.1 | 8.0 / 0.8 |
| sum, 40 prefill rows | 409,600 | 110.3 / 85.4 | 82.5 / 58.2 | −26.3 / −27.6 | 15.7 / 3.5 |
| sum, 51 prefill rows | 522,240 | 123.7 / 98.1 | 93.6 / 68.8 | −27.6 / −30.0 | 20.5 / 9.7 |
| control: gather, both links under either limit | 1,048,576 | 259.4 / 149.4 | 244.8 / 149.6 | +2.4 / −0.5 | 93.6 / 2.4 |

- **One rule set before the run was missed.** The two-row gather had to save at least 15 µs on both ranks, which it did on
  average, and to be faster in every launch. Rank 1 was (−28.7 to −29.9 µs); rank 0 gave −45.5, −28.6, −21.8 and +8.5.
- **Rank 0's bench is noisy.** In launches 1 and 4 its two-row gathers took about twice as long as in the other two. Its
  control, which should not move, moved by −55 µs in launch 1 and +61 in launch 4, both within the A/A of the launch (91 and
  94). Launch 4 also had the most foreign load, 3.6 cores on host-b; above 3 cores a launch counted only if its control
  stayed within its A/A, which so large an A/A makes easy. The control's average near zero is two large errors that cancel,
  so rank 0's column shows a direction, not a size.
- **Possible explanation, not tested:** launch 1 had the new limit in the middle of each block and launch 4 at its ends. In
  both, the control was slower at the ends, so the place in the block would favour the new limit in one and the old in the
  other.
- **The limit was accepted after seeing the data,** on the whole verify and the whole prefills, which got faster, and without
  repeating the bench. That both ranks show it there is one measurement, not two (above). No size that now takes both links
  was slower on average.

### One-stream verify: the source layers' compressor and index keys

The four kv-source layers (2, 8, 14, 20) ran their compressor and index keys as chains of short dispatches: a GEMV per row
and weight matrix, the softmax over two gates, the weighted sum, a norm, RoPE and the 4-bit pack, then the index key's GEMV,
norm, RoPE and pack. Each step waits for the one before it. Three kernels now do this (`kernels/leo/verify_source/`;
docs/kernels.md has the table): the projections of all rows from one pass over both weight matrices, the pooled and packed
compressed row, and the packed index key. At R = 2 the four layers' compressor and indexer take 94 dispatches in 30 stages
instead of 269 in 122 at position 275, and 116 in 43 instead of 262 in 148 at 4,768. Every bit stays the same. It runs in
one-stream verifies whose window is full (128 tokens or more before the block); a filling window, plain decode and batched
verifies keep the separate steps.

**The branch alone.** 2026-12-24, one Mac, unthrottled, the reduced model's weights, whose source layers have the served
shapes; R = 2, four layers with everything a verify reads of them evaluated. Variants interleaved in one process, 240
timed rounds. A first process chose the variant by a rule fixed beforehand, a second one in mirrored order judged it. Its
wall time saved, µs per verify with 95 % intervals:

| Position | Before | A/A | Both projections side by side | Kernels on MLX's one-row GEMVs | Kernels on batched GEMVs | Kernels, one pass over the weights |
|---:|---:|---:|---:|---:|---:|---:|
| 275 | 579 | 4 ± 7 | 24 ± 7 | 271 ± 7 | 260 ± 7 | **326 ± 7 (56 %)** |
| 276 | 571 | −4 ± 7 | 6 ± 8 | 260 ± 6 | 274 ± 5 | **316 ± 5 (55 %)** |
| 4,768 | 704 | −1 ± 4 | 37 ± 4 | 248 ± 3 | 266 ± 3 | **304 ± 3 (43 %)** |
| 4,769 | 701 | −1 ± 3 | 32 ± 4 | 231 ± 6 | 231 ± 5 | **286 ± 5 (41 %)** |

- **Not adopted:** only encoding the two projections side by side, which saves 6 to 37 µs, and the new kernels on MLX's
  one-row or batched GEMVs, which save 38 to 66 µs less than the one pass.
- **One of the lines set before the run was missed.** At 275 the branch had to be at least 25 % and 0.10 ms faster, and it
  was. At about 4,700 it had to save at least as much as at 275, within the A/A half-width of 2.3 µs: it saved 295 ± 4 (mean
  of 4,768 and 4,769) against 326 ± 7.
- **Going on was decided after seeing these data.** The line assumed that the saving is the same at every length, and was
  there to catch a gain that disappears in long contexts; 295 µs is no such case. In GPU-busy time the long positions save
  as much as the short ones: 297 and 274 µs against 285 and 265.
- **R = 4 at 275, reported only:** 675 ± 17 of 993 µs, against 575 ± 17 on the one-row GEMVs and 615 ± 17 on the batched.
- The projection kernel measured here had the row count as a template constant. It now reads it at run time.

**Whole verifies,** with the kernels as they are now. 2026-12-24, two Macs, resident 1214, unthrottled; replayed served
cycles, before, before again and the new kernels interleaved in one process. Two mirrored launches per row, 260 rounds
each (R = 4: 210), wall time from the two thirds of the rounds without a trace, GPU-busy time from the others. µs, rank 0 /
rank 1, with 95 % intervals:

| Verify | Before | A/A | Wall time saved | GPU-busy time saved |
|---|---:|---:|---:|---:|
| R = 2 at 275 | 16,809 / 16,788 | −32 ± 44 / −33 ± 44 | **200 ± 37 / 200 ± 37** | 273 ± 47 / 273 ± 47 |
| R = 2 at 4,768 | 17,361 / 17,339 | −13 ± 32 / −15 ± 32 | **227 ± 36 / 224 ± 36** | 288 ± 40 / 287 ± 40 |
| R = 4 at 299, reported only | 22,322 / 22,312 | −2 ± 46 / −2 ± 45 | 412 ± 43 / 415 ± 43 | 461 ± 55 / 463 ± 55 |

- **All lines set before the run were met:** at R = 2, at both positions and on both ranks, at least 100 µs saved, an
  interval above zero and more than the A/A half-width. Kept.
- **The order of the variants matters in a single launch.** At 4,768 the A/A was off in both launches, in opposite
  directions: +47 ± 44 µs and, mirrored, −73 ± 46 / −77 ± 47. Pooled it is clean, which was the rule set beforehand. The same
  two launches save 260 ± 55 / 259 ± 54 and 195 ± 48 / 190 ± 47.
- **Both ranks time the same verifies** and wait for each other, so their values are one measurement seen twice, not two.
- **Bits:** before each launch's rounds the packet, log-probabilities, taps, every cache slot and every rollback were equal
  to the old path's on the served weights, on both ranks.
- **No shader was compiled** on either Mac during the rounds. Foreign processes used at most 1.0 cores, a mean per launch.
- Not measured: served tokens per second.

### Verify: Engram's gate and residual

The Engram before layers 1 and 14 computes one gate per row and residual stream: two RMS norms, a weighted dot product, its
signed square root and a sigmoid. Each rank does this for its own streams, the gates cross the rank sum as bytes, and then
gate · value is added to the residual. The ops are tiny, but most waited for the one before: 37 dispatches in 21 stages per
layer besides the projection and the sum. Now one kernel runs before the sum and one after it
(`kernels/leo/verify_engram/`; docs/kernels.md has the table). Every bit stays the same. Several streams share the path: a
batched verify and a batched decode step join their rows and run the same two kernels. Plain decode of one stream keeps the
separate ops, which are the tests' reference.

The line set for this change had two alternatives: at R = 2, on both ranks, at least 30 µs of wall time saved per whole
verify, resolved against an A/A variant; or the Engram branch alone at least 25 % faster on one Mac. Before the runs this was
narrowed to the whole verify alone. That run was invalid, so the branch decided.

**The branch alone** decided. 2026-12-24, one Mac, unthrottled, the reduced model's weights, whose Engram layers have the
served shapes; what layers 1 and 14 run after their projection, the rank sum replaced by a copy. Before, before again and the
kernels interleaved in one process, 360 timed rounds, graphs built outside the timed part. µs per verify with 95 % intervals:

| Rows | Before | A/A | Wall time saved | GPU-busy time saved |
|---:|---:|---:|---:|---:|
| 2 | 140.7 | 0.9 ± 1.7 | 71.6 ± 2.4 (51 %) | 87.8 ± 0.2 of 104.9 |
| 4 | 142.1 | −0.7 ± 1.9 | 73.7 ± 2.0 (52 %) | 90.5 ± 0.2 of 108.1 |
| 8 | 146.6 | −0.1 ± 1.5 | 77.8 ± 2.1 (53 %) | 94.6 ± 0.1 of 112.4 |
| 16 | 161.3 | −0.4 ± 1.1 | 92.7 ± 1.9 (57 %) | 109.5 ± 0.2 of 128.0 |
| 24 | 173.1 | −0.6 ± 1.1 | 105.1 ± 1.9 (61 %) | 118.0 ± 0.3 of 139.5 |
| 2, with the projection | 341.7 | −0.5 ± 0.4 | **97.4 ± 0.6 (28.5 %)** | 90.4 ± 0.8 of 308.3 |

- **Kept:** the branch is more than 25 % faster at R = 2 even with its projection counted, which now runs ahead of the layer.
- **Several streams keep the kernels at every row count.** The line set before the run: at 8, 16 and 24 rows (8 streams of 1
  to 3 rows) no slower than before, beyond the A/A half-width.
- Foreign processes used 2.4 cores in the mean, against a limit of 4. No shader was compiled during the rounds.

**Whole verifies: an invalid run, which is no measure of the gain.** 2026-12-24, two Macs, resident 1214, unthrottled; replayed
served cycles, the same three variants interleaved in one process, two mirrored launches per row of 1,000 rounds each (R = 4:
210). Two of the rules set before the run failed at R = 2:

- **Foreign load on host-b** was 5.0 and 4.2 cores in the mean of the two launches, against a limit of 4.
- **The A/A was off:** its 99 % interval, 31 ± 21 / 32 ± 21 µs (rank 0 / rank 1), excludes zero. The cause was not found.

Its values, for the record, in µs, rank 0 / rank 1, with 95 % intervals:

| Verify | Before | A/A | Wall time, before less kernels |
|---|---:|---:|---:|
| R = 2 at 275 | 16,657 / 16,615 | 31 ± 16 / 32 ± 16 | 117 ± 16 / 118 ± 16 |
| R = 4 at 299 | 21,910 / 21,882 | 18 ± 37 / 17 ± 37 | 88 ± 39 / 88 ± 39 |

- **Deciding on the branch was settled after seeing both runs.** The whole verify was not timed again: even against the A/A
  variant, the faster of the two old ones, the kernels were about 86 µs ahead at R = 2, where 30 were asked.
- **Bits,** which the load does not affect: before each launch's rounds the packet, log-probabilities, taps, every cache slot
  and every rollback were equal to the old path's on the served weights, on both ranks.
- **Compiling the two pipelines** took 78 / 87 ms at a new build's first launch and 2 / 5 ms afterwards (rank 0 / rank 1).
- Not measured: a valid time of the whole verify, other context lengths (the work removed does not depend on them), and served
  tokens per second.

### One-stream decode redesign, served

2026-12-24, two Macs, resident 1214, unthrottled, untraced; one stream, thinking, T 1.0, top_p 0.95, depth 5, the 12
prompts and seeds of `tools/decode-profile.py`, up to 384 tokens each. The tree before the grouped experts and the
two-row folds against the tree with the Engram gate's kernels, both with the speculation rule of that time (depth 5 or
1). Launches alternated in mirrored order; every cycle is compared with itself, and the 95 % intervals are over seven
pairs of launches.

**Together the one-stream changes between the two trees take 1.12 ± 0.06 ms off a depth-1, R = 2 cycle (16.88 to 15.76)
and deliver 7.9 % [7.5, 8.3] more tokens per second (102.4 to 110.6),** 7.4 % on short prompts, 9.3 at 4.6K and 8.8 at
16.6K. Text, digests and cycles are bit-identical, and the regression gate passes. Plain decode changes by +0.2 % (one
lease, two launches of each tree).

- **Where it comes from** (two traced pairs of launches, by layer and phase; the split is inferred): the local folds
  0.26 ms, the draft 0.25, head and sampling 0.10, and the source and Engram layers 0.50. The changes' own measurements
  add up to about 0.95. The excess of 0.09–0.16 ms is in the source and Engram layers; part of it is probably less
  waiting for the table rows, which the replays had always warm. Not isolated.
- **A removed dispatch saves about 2 µs at two rows,** its boundary (1.6 ± 0.4 µs, 13 edges) included; plain decode's
  folds at one row had suggested 4 to 5.
- **Warm the Engram pages before comparing launches.** A plain-decode launch that read 74,000 and 124,000 pages from the
  SSD on the two Macs ran 3.8 % slower than later launches of the same build. With the prompts' pages resident in both
  launches and every kernel compiled before, pairs scattered by 0.07 ms per cycle; the first profile saw 0.4–0.9 ms
  between identical launches. Five of twelve pairs were dropped because their launches differed by more than 500 pages,
  a limit set beforehand. They showed 0.87 to 1.44 ms.

Not in these numbers: the later rule that always drafts 4 deep, and the sampler that combines its partials in registers
(all together in the next entry). Longer answers, whose cycles are more often at depth 1, were not measured (about
7.7 %, estimate).

### One sampled stream, 23 against 25 December, served

2026-12-25, two Macs, resident 1214, unthrottled, untraced, prefix cache off; one stream, thinking, T 1.0. The tree
before the grouped experts and the two-row folds (`34d72a78`) against the one that asks for a verify's Engram rows once
(`9790d6a1`). Between them lie the redesign, the sampler, the joined draft steps and the folds at 3 to 5 rows (all
above), the keys beside the gather and the Engram rows (below), the rule that always drafts 4 deep and the shortlist
(docs/dspark.md section 5), and prefill changes. 40 new prompts (12 code, 12 prose, 8 of 4,552 and 8 of 16,415 tokens),
448 tokens each, one seed per prompt, 20 of them also at `top_p` 0.95; four launches per tree in balanced order. The
texts differ between the trees, so prompts are compared, not cycles: changes are geometric means of the ratios with 95 %
t intervals over prompts, tokens per second are pooled.

| One stream | Tokens per second | Change | Tokens per cycle | Gaps p95, ms | p99, ms |
|---|---|---|---|---|---|
| **`top_p` 1.0, 40 prompts** | 99.3 → 120.6 | **+21.5 % [19.0, 24.1]** | 1.841 → 2.181 | 24.4 → 22.8 | 27.9 → 24.5 |
| code | 100.7 → 122.5 | +21.8 % [17.8, 25.9] | 1.820 → 2.176 | 23.6 → 22.1 | 27.5 → 23.5 |
| prose | 95.7 → 113.0 | +18.2 % [14.6, 22.0] | 1.724 → 1.970 | 23.7 → 21.8 | 26.7 → 23.6 |
| 4.6K prompts | 102.2 → 125.7 | +22.6 % [12.1, 34.2] | 1.950 → 2.359 | 24.9 → 23.8 | 28.7 → 24.5 |
| 16.6K prompts | 100.1 → 125.3 | +25.2 % [20.2, 30.5] | 1.964 → 2.394 | 25.3 → 24.1 | 28.6 → 24.8 |
| `top_p` 0.95, 20 prompts | 98.5 → 118.8 | +20.8 % [17.7, 24.0] | 1.863 → 2.142 | 25.1 → 22.8 | 28.3 → 24.5 |

- **More tokens per cycle bring +18.5 % [14.6, 22.4], cycles per second 2.6 % [1.1, 4.1].** The kernels save more than
  the second figure suggests: a cycle now always drafts 4 deep and verifies more rows. With two rows it takes 16.1 ms,
  against 17.2 at depth 1 and 19.0 at depth 5 before.
- **The gain is not seen to depend on `top_p`.** On the 20 prompts that ran at both, it is 1.0 point larger at 1.0
  [−2.4, 4.4]. The rule's thresholds were fitted at 0.95, but 2, 3, 4 and 5 rows are verified in 66.1, 7.5, 14.5 and
  11.9 % of the cycles at 1.0 and in 67.3, 6.6, 14.4 and 11.7 % at 0.95.
- **More than the product of the three parts measured served** (7.9, 4.2 and 2.8 %: 15.6 % [12.1, 19.2]), by 4.5 %
  [0.4, 8.9] at 0.95. The changes that were only replayed would add about 3 % (estimate). The parts were measured on
  other prompts, and what each contributes here was not isolated.
- **Missing Engram pages cost 1.1 % [0.8, 1.3] before and 0.4 % [0.2, 0.7] now.** The prompts' pages were read into
  memory before each launch, the answers' were not. Ten prompts, repeated with those read in too, gave the same texts
  that much faster. With this factor the main result is +20.8 % (estimate).
- **First token,** median: 1,677 → 1,357 ms at 4.6K and 4,849 → 4,260 at 16.6K, from the prefill changes. Two of 71
  short requests on the later tree waited about 330 ms longer than the others: they arrived while the server was giving
  the tables' file cache back to its budget (docs/ops.md section 8, "Warm Engram tables").
- **No kernel compiled during a counted request:** the earlier tree, which compiles at first use, had run every prompt
  length and row count before. The regression gate passes on the later tree.
- **The pages to warm follow from a prompt's tokens** (the n-gram hash and each rank's stripe). Ten of these prompts,
  two of them with 16.6K tokens, take 12 to 13 GB per Mac, all 40 take 34.

Not measured: answers beyond 448 tokens, prompts in other languages, several streams.

### One sampled stream: the next draft's keys beside the gather

The draft of the next cycle starts with the ring keys of the rows just verified: `main_proj` and three `wkv`, 43 small
dispatches, about 155 to 195 µs. They need the verify's taps, which are ready before its last layer, and nothing of its
result. While the ranks exchange the logits, the GPU has nothing else to do. The keys now run there
(`head::gather_beside`; docs/dspark.md section 2.2). Every bit stays the same.

**Submitting them early was not enough.** The first version queued the keys on their own right behind the verify's packet.
They never ran beside anything: the GPU started them only when the verify's last command buffer, which holds the head, the
gather's wait and the sampler, had ended.

- One Mac, 2026-12-24, depths 4 and 1: 0 of 70 traced cycles overlapped, though the keys were queued about 4 ms before that
  buffer ended, waited for no fence of it, and their last input was ready 1.3 ms before its end.
- Two Macs, 2026-12-24, an older build, mostly depth 1: of the 1,141 buffers with the keys that were looked at in one rank's
  trace, none overlapped it. That trace holds four variants and does not say which buffer belongs to which.
- Other small buffers, such as the index keys, do pass. Why these do not is not known.

**The order that works** is inside one evaluation: the head's half and its hand-over to the CPU, the keys, the GPU's wait for
the gathered rows, the sampler. It takes no more command buffers and two more dispatches per cycle. The CPU sees the half
about 2 µs before the head's encoder ends, so the exchange starts as early as before. The sampler starts 4 µs after the
keys: MLX's fence wait also waits for all earlier work. So the saving comes from the exchange alone, and the packet reaches
the host later by about what the keys take longer than it.

**One Mac with a stand-in for the exchange.** 2026-12-24, unthrottled, the reduced model and the test draft on random weights,
no rank sums. The gather ran on MLX's CPU stream as the real one does and took the real one's time by a spin: 57, 96, 96 and
157 µs for R = 2, 3, 4 and 5, the medians of the calls in one traced served launch of the same day (two Macs, resident 1214;
428, 39, 20 and 9 verifies per rank). With it the sampler started 60, 99, 99 and 160 µs after the head, as in that launch
(60–62, 99–101, 99–100, 159–162). Depth 4, five consecutive cycles from a saved state per sample, before, before again and the
keys beside the gather interleaved in one process, mirrored orders, two processes of 104 rounds, the second reversed. Wall time
per cycle, µs, process 1 / process 2, medians with 95 % intervals; "all" weights R = 2 / 3 / 4 / 5 by 65 / 8 / 14 / 14, the
served policy's shares:

| Verify | Before, ms | A/A | Change |
|---|---:|---:|---:|
| R = 2 | 15.8 / 15.7 | 2 [−10, 14] / −5 [−11, 0] | −63 [−80, −51] / −63 [−73, −54] |
| R = 3 | 19.0 / 19.0 | 1 [−10, 16] / 8 [−4, 21] | −125 [−135, −101] / −97 [−109, −92] |
| R = 4 | 20.0 / 20.0 | −7 [−14, 7] / 2 [−10, 11] | −98 [−108, −88] / −99 [−112, −83] |
| R = 5 | 21.1 / 21.1 | −4 [−13, 5] / 1 [−13, 11] | −161 [−183, −146] / −164 [−177, −149] |
| **all** | | 3 [−4, 8] / −4 [−9, 5] | **−91 [−102, −78] / −87 [−91, −81]** |

- The line set before the run, at least 40 µs over all in both processes, was met.
- The packet came 80 [66, 100] / 97 [80, 107] µs later, which these times include.
- Foreign processes used 0.7 and 1.1 cores in the mean, against a limit of 4.
- What it cannot show: a real peer, whose gather also waits for the slower rank, and real sums before it.

**Two Macs.** 2026-12-24, resident 1214, unthrottled; the order before, before again and the keys beside the gather
interleaved in one process, with mirrored orders, two launches, the second reversed. One request was replayed: a short prompt,
thinking, T 1.0, top_p 0.95. A sample is five consecutive cycles from a saved state. At depth 4, as served, there are six
states, chosen by a rule fixed before the run so that their verify rows come near the served policy's mix (16, 2, 3 and 3
cycles of R = 2, 3, 4 and 5), and R is weighted by its shares as above. At depth 1 there is one state. Wall time per cycle
from the 62 rounds of a launch without a trace, µs, rank 0 / rank 1, medians of the paired differences with 95 % intervals:

| | Before, ms | A/A | Change |
|---|---:|---:|---:|
| **depth 4**, launch 1 | 18.56 / 18.56 | −5 [−11, 3] / −4 [−9, 1] | **−100 [−106, −87] / −101 [−104, −83]** |
| **depth 4**, launch 2 | 18.56 / 18.56 | 6 [−2, 13] / 6 [−2, 11] | **−94 [−106, −78] / −97 [−106, −73]** |
| depth 1, launch 1 | 15.46 / 15.46 | 0 [−7, 12] / 1 [−6, 9] | −45 [−49, −37] / −46 [−50, −36] |
| depth 1, launch 2 | 15.45 / 15.46 | 9 [−1, 15] / 4 [−4, 12] | −43 [−49, −34] / −41 [−47, −33] |

- **The lines set before the run were met:** at depth 4 at least 20 µs saved on both ranks in both launches, no interval with
  0 in it, and depth 1 not slower. Kept.
- **The packet returns later,** which the changes above include: at depth 4, weighted by the same shares, by 84 [72, 101] /
  87 [73, 108] and 96 [70, 123] / 95 [74, 124] µs, at depth 1 by 116 [81, 148] / 118 [92, 151] and 132 [104, 197] / 127
  [96, 203]. It is the return of a sample's first cycle.
- **The real exchange** took 54–60 µs at R = 2, 89–93 at 3, 94–98 at 4 and 155–159 at 5 (medians by rank and launch, traced
  rounds, the order before), about what the stand-in took. The keys ran beside all of it and ended 159 to 194 µs after its
  start; the sampler waited for them.
- **Bits:** before each launch's rounds the tokens, log-probabilities, next block, rings and every cache slot after five
  cycles were equal to the old order's on the served weights, on both ranks, also for two streams in one call.
- **Both ranks time the same cycles** and wait for each other, so their values are one measurement seen twice, not two.
- Foreign processes used at most 0.7 cores, a mean per launch and Mac.
- Not measured: served tokens per second, other requests, long contexts.

### Batched verify: one sampling chain

2026-12-24, two Macs, resident 1214, unthrottled. Served: eight short requests decoding together (depth 5, thinking
on, T 1.0, top_p 0.95, vision off), one build with both paths, which changed from call to call in balanced blocks. Two
launches with mirrored orders made the same 456 calls, 16 to 32 rows, with the same tokens and log-probabilities, so
every cycle is compared with itself. 95 % intervals, bootstrap over blocks of 8 calls.

- **One chain and one submission for all sampled streams** (docs/dspark.md §12, "Head") take 0.42 ms [0.38, 0.46] off
  a cycle of 57.4 ms, 0.47 at 16 rows, 0.41 at 17 to 20 and 0.32 above; line 0.2. Kept.
- **The sampled head alone** (one Mac, synthetic logits, 216 pairs per case): for eight streams at 16 to 32 rows 0.61
  to 0.66 ms less GPU time than one chain per stream. One stream takes no longer: wall time −5 µs [−10, 0.5] with one
  draft and −10 [−16, −4.5] with five; GPU time +2.4 µs [1.8, 3.0] of 148 and −0.2 [−0.9, 0.5].
- Not timed: longer contexts, calls with greedy streams, fewer than eight streams.

### Batched verify: one index chain

2026-12-24, two Macs, resident 1214, unthrottled, eight sampled streams (T 1.0, `top_p` 0.95). The source layers 2, 8, 14
and 20 ran their compressor, index keys and candidate blocks mostly stream by stream, and every index layer gathered the
selected compressed rows that way. Now each step is one dispatch for all streams, except the caches' own updates
(docs/kernels.md, "Source layers of a batched verify"). Every bit stays the same. Adopted.

**Where it applies.** Only to streams with at least 1,023 tokens before the block, long prompts or long answers. Below that
a stream has fewer than 512 keys to choose from in the layers of ratio 2; its tokens keep going through in waves, or one by
one while it has fewer than 128.

**In place.** Verify, host read and rollback, wall time; both paths in one process on caches that live on from verify to
verify, two launches in mirrored order, 96 pairs per cell, equal output digests in every one. The streams are copies of one
cache, so the times are shorter than served ones. Median foreign load 2.5 cores at most. ms saved, rank 0 / rank 1, 95 %
intervals:

| Tokens | Rows | Before | Index chain | Final norm in one dispatch |
|---:|---:|---:|---:|---:|
| 16K | 16 | 34.8 | **1.04 ± 0.07 / 1.04 ± 0.05** | 0.03 ± 0.05 / 0.03 ± 0.04 |
| 16K | 21 | 44.6 | 1.14 ± 0.07 / 1.14 ± 0.05 | 0.00 ± 0.05 / 0.04 ± 0.04 |
| 16K | 24 | 48.1 | **1.20 ± 0.07 / 1.16 ± 0.05** | 0.05 ± 0.06 / 0.01 ± 0.04 |
| 16K | 32 | 57.6 | 1.43 ± 0.06 / 1.42 ± 0.04 | 0.06 ± 0.05 / 0.07 ± 0.03 |
| 64K | 16 | 35.6 | 1.11 ± 0.06 / 1.10 ± 0.04 | 0.04 ± 0.06 / 0.00 ± 0.04 |
| 64K | 24 | 49.0 | 1.30 ± 0.06 / 1.26 ± 0.04 | 0.07 ± 0.07 / 0.07 ± 0.05 |

- **The line was 0.4 ms** at 16K with 16 and with 24 rows. The old path against itself, at 16 rows: within 0.01 ± 0.07 at
  both lengths.
- **Dispatches** per verify: 3,570 → 1,920 at 16 rows; layer 2 395 → 77, layer 24 258 → 69.
- **GPU-busy time saved,** traced, two launches with 16 and 32 pairs per cell. At 16 rows −0.7 ± 2.4 on rank 0 (one verify
  17 ms off) / 0.95 ± 0.30 ms, then 0.54 ± 0.47 / 0.92 ± 0.46; at 24 rows 1.25 ± 0.31 / 1.27 ± 0.22, then 0.59 ± 0.59 /
  1.17 ± 0.32. The protocol also wanted it above zero in both cells: met on rank 1, not strictly on rank 0, where the first
  launch at 16 rows and the second at 24 reach zero. Its medians there are 0.7 to 1.2 ms.
- **The wall time gains more** than an earlier estimate from replacing the small operations by copies (0.8–0.9 ms), which
  left the dispatches in place: part of it is probably their encoding.

**Served.** Eight 16K requests decoding together, depth 5, thinking on; one build with both paths, which changed from call to
call in balanced blocks. Two pairs of mirrored launches, each pair with the same 130 calls, tokens and log-probabilities, so
every cycle is compared with itself. 95 % intervals, bootstrap over blocks. A cycle of 59.2 ms is **1.25 ms shorter**
([1.21, 1.30] / [1.20, 1.31]): 1.27 / 1.21 at 16 rows, 1.18 / 1.17 at 17 to 20, 1.33 / 1.36 at 21 to 32. No slow cycles.

**The final norm** (`leo_draft_last` in place of 15 dispatches):
- **Batched verify: kept.** The mean of the six cells above is 0.041 ± 0.024 / 0.037 ± 0.016 ms, and none loses.
- **Drafts of several streams: not adopted.** 0.03 ms saved at 16 rows, 0.01 to 0.02 at 24, neither resolved on both ranks,
  and 0.03 ± 0.02 ms lost at 40 rows on rank 1.
- **Plain batched step: not adopted, not resolved.** One of its two launches failed at its start on a timeout between the
  Macs; the other gave 0.04 ± 0.07 / 0.02 ± 0.02 ms at 512 tokens and nothing readable at 16K.

**Left alone: whole copies of a cache buffer.** At 16K a stream's index keys in layer 20 were at times copied whole at every
second append (90 copies in 65 cycles). Nothing else holds the buffer: MLX updates in place only if the allocation is at most
16 KiB larger than the array, and its pool can return one page more. The cost, about 3 MB per cycle, cannot be told from zero.

Not measured: fewer than seven streams, greedy streams, calls that mix long and short streams.

### Four-stream decode profile

2026-12-17, two Macs, served 1214, untraced and unthrottled, thinking T 1.0, top_p 0.95, cap 2048. Four launches,
seven short and six long bursts with steady windows of at least 15 s. Median steady aggregate: 202.2 [182.7–208.1]
and 211.3 [203.7–239.7] tok/s (observed ranges); median tick 43.8 and 45.5 ms. The largest hypotheses were work
above the isolated probes and the step from 8 to 9 verify rows; the short steady gain forecast was
+1.6 / +9.8 / +26 % (low / central / high, not measurements). Test the hypotheses on same-input replay and
served routes before choosing a change.

### Four-stream decode interventions

2026-12-18, two Macs, unthrottled, four served thinking requests, T 1.0, top_p 0.95. On short prompts the
serving stack was about 0.04 ms and served minus same-input replay 0.2–0.4 ms per tick (traced); longer prompts
were unresolved. In the probe on reconstructed count-matched routes, the MoE's excess at 9 rows was only
0.20 / 0.16 ms (rank 0 / 1); tested bitwise one-pass projections did not meet the 0.5 ms bar. The Engram CPU
hand-off gained 0.6–1.1 ms of tick period per mix in one warm traced pair. In the untraced short block steady
aggregate rose +1.0 to +1.4 %, below the 1.5 % floor; long and warm blocks were within base spread. No change
shipped: residency was uncontrolled, and dropping page advice only helped on warm tables. The hand-off shipped later,
together with one row read per table for all streams (below, "Batched Engram rows").

### Four-stream bandwidth and tensor-unit roofline

2026-12-17 and 2026-12-18, two Macs, unthrottled 1214: captured served routes, then isolated kernels and read
controls with resident weights. At served row widths, routed MoE and attention projections ran at 78–84 % and 56–73 %
of their matched sustained read rates (logical bytes over probe time, not DRAM traffic); the MoE loads-only control retained
94–96 % of time. At 8–16 rows, the verify uses NAX only for ragged index scoring past 512 keys (source, not
utilization). No hardware counters were available. Do not infer DRAM saturation or count isolated residuals as
additive served gains; prioritize the grouped load and dispatch controls.

### Combined decode validation

2026-12-19, served untraced 1214 on two Macs, unthrottled, thinking T 1.0, top_p 0.95, fixed seeds, two interleaved
order-balanced pairs with identical tokens, cycles and rank digests. Against the profiles' decode path, the warm pair
gained +2.96 / +1.47 / +1.53 % pooled tok/s at short / 4.6K / 16.6K with one stream, and +4.39 / +5.14 % steady
aggregate in four-stream sets A / B. The colder first lease is less trustworthy. The changes (including index-key queueing,
the rows MoE and the grouped shared-up dependency) met both gates; the short one-stream saving exceeded the
implemented forecast and the four-stream gains lay between its low and central forecasts. Use the combined
measurement, not the sum of the separate changes.

### Grouped MoE weight loads and dispatch order

2026-12-18, two Macs, unthrottled, resident 1214, served untraced four-stream thinking T 1.0, top_p 0.95, fixed seeds,
four ABBA pairs per window. Each arm measured two cold sets and a warm repeat.
Keep the unused plan-counts dependency on `shared_up`: it puts the shared expert beside routed `up` after
the plan barrier instead of delaying it. Steady aggregate gained +13.2 [+12.0, +14.9] tok/s (+6.4 %) short
and +9.6 [+5.0, +13.3] (+4.6 %) long (paired bootstrap 95 % CIs); kernel digests equal, QET A–D passed.
The served-layout probe took 0.873–0.962 of base time at 8–16 rows. This restored the probe-layout 0.78–0.84 of the
in-lease matched read rate (logical), not the 0.95 target; no load-path, persistent or split-kernel variant passed.

### Grouped MoE shared expert

2026-12-19, two Macs, unthrottled 1214, against the overlap-fixed base. Removing the shared-up epilogue barriers
was bit-exact at fixed inputs; the best probe savings, 0.39–0.40 ms at 12 and 16 rows with 512-token contexts, were
close to drift. Served warm (with prefix hits), thinking T 1.0, top_p 0.95, fixed seeds, four streams, one complete
ABBA block per context (two matched pairs): steady aggregate changed −3.78 [−7.28, −0.27] tok/s (−1.74 %) short
and −1.58 [−3.14, −0.01] (−0.72 %) long (observed pair ranges, not confidence intervals). Residency differed.
Keep the overlap fix alone; no other kernel shape justified a served sweep, and indirect dispatch was not measured.

Not taken: the shared expert of the rows kernels in columns of 4 rows instead of 2, with equal bits. It is slower at every
count from 3 to 40 rows: 0.13 ms per three draft stages at 24 rows and 0.24 at 40 (one Mac, 2026-12-24, synthetic weights).

### Grouped MoE: one output row per SIMD group

2026-12-23 and 2026-12-24, two Macs, resident 1214, unthrottled. Up to 16 rows the grouped `up` gives each SIMD group one
output row, from 17 rows two. One row at 17 rows and more, measured in place on the real routes of replayed eight-stream
calls: both forms interleaved in one process, GPU-busy time, 95 % intervals, byte-identical outputs. Time saved by one
row, ms per pass, rank 0 / rank 1 (negative: slower):

| Pass and rows | Whole pass, ms | First call, 2026-12-23 | Second call, 2026-12-24 |
|---|---:|---:|---:|
| verify, 17 | 51 | 0.78 ± 0.17 / 0.82 ± 0.08 | 0.60 ± 0.09 / 0.60 ± 0.08 |
| verify, 20 | 55 | 0.65 ± 0.21 / 0.61 ± 0.21 | 0.40 ± 0.09 / 0.40 ± 0.08 |
| verify, 24 | 61 | not measured | 0.18 ± 0.10 / 0.19 ± 0.06 |
| verify, 28 | 68 | not measured | −0.18 ± 0.13 / −0.20 ± 0.12 |
| verify, 32 | 73 | not measured | −0.35 ± 0.08 / −0.35 ± 0.08 |
| draft, 20 | 6.2 | not measured | −0.056 ± 0.048 / −0.042 ± 0.045 |
| draft, 32 | 7.8 | not measured | −0.030 ± 0.036 / −0.041 ± 0.034 |
| draft, 40 | 9.2 | not measured | 0.009 ± 0.037 / 0.005 ± 0.033 |

The whole-pass times are from 2026-12-24, when the drafts were measured on another call than the verifies. The draft is no
better at any width; at 20 rows on rank 1, at 32 on rank 0 and at 40 on both, the interval includes zero.

Not adopted: the threshold stays 16. The bar, fixed beforehand, was 0.4 ms at both 17 and 20 verify rows on both ranks;
the second call missed it at 20 rows by 0.003 ms on one rank. The change would add a second threshold, the verify's apart
from the draft's, and remove no code. Verifies of 17 to 23 rows are the common ones since groups draft three tokens per
stream; "Eight-stream decode after its redesign" below says what one row would save with them.

### Eight-stream decode profile

2026-12-23 and 24, two Macs, resident 1214, unthrottled, served d5, thinking T 1.0, top_p 0.95, 32-row cap. Unless
noted, on a tree before the batched Engram rows, the single sampling chain and the tensor-unit projections. Untraced, two
launches: 229 / 223 / 240 tok/s on short, 16K and 64K prompts (16K: 209 and 238 by launch, the first with 4 % slow
cycles), cycle p50 65 / 65 / 68 ms; 80 % of the cycles have 16 to 20 verify rows.

In place, one replayed 16K call, GPU-busy ms saved by stubbing the operator (mean of the ranks; exposed work over a
copy, so the rows do not add up; simultaneous 95 % intervals ± 0.1–0.7):

| | 16 rows | 17 rows | 20 rows (own launch) |
|---|---:|---:|---:|
| the verify | 48.3 | 53.0 | 57.2 |
| routed `up` / `down` | 13.9 / 8.3 | 16.1 / 8.8 | 17.6 / 9.5 |
| `wo_a` and `wo_b` | 3.2 | 4.1 | 4.1 |
| `wq_a+wkv` and `wq_b` | 2.1 | 2.7 | 2.4 |
| 82 TP sums, of it the exchange | 1.7, 1.25 | 1.8 | 1.9, 1.5 |
| scores and P·V | 1.6 | 1.7 | 1.9 |
| shared `up`, head | 0.8, 0.9 | 1.2, 1.0 | 1.1, 1.1 |

- Nine groups that cover every operator sum to 42.9 / 46.3 ms at 16 / 17 rows against 42.5 / 46.9 stubbed together.
  Within ±3 % with the whole interval only on rank 1 at 17 rows. With everything stubbed 5.8–6.0 ms stay, about 2.4 of
  them the stubs' own copies (estimate).
- With constants and limits frozen beforehand from the 16- and 17-row tables, another 16K call at 20 rows met all 18
  predictions (the verify within 3 %, its parts within 10 %, at least 0.28 ms). There the nine groups close: 0.7 / 0.6
  ms short of the union, inside ±3 % with the whole interval.
- Boundaries at 16 rows, two copy stubs against one with the same outputs: eight in the attention chain save 0.23–0.48
  ms each, inside the MoE none is resolved. The eight must not be added. MLX ends a command buffer after 32 dispatches,
  here between the two halves of `wo_a`; a merge before that point moves the end behind both, which very likely
  explains most of the savings (inference; arms with only an extra copy there save 0.15–0.23 ms). Putting shared `down`
  and `combine` into one dispatch cost 5.3 ms, because shared `up` then ran behind the routed `up` instead of beside
  it.
- Routed experts alone on one Mac, served routes: `up` / `down` take 399 / 225 µs per layer at 16 rows and 497 / 256 at
  20; the best plain read of the same bytes 381 / 189 and 434 / 211. At most 2.2 / 4.3 ms per verify are left at 16 /
  20 rows. On subsets of real rows a distinct expert costs 3.7 / 2.1 µs, a further pass 1.4 / 0.4, the rest goes with
  the rows.
- The head alone, synthetic weights: 918 / 1,887 / 2,244 µs at 16 / 32 / 40 rows; a tensor-unit product with an f32
  result 631 / 635 / 657, a plain read about 590. It changes last bits. Not tried in place.
- The draft takes 3.6 ms at 8 draft rows and 9.1 at 40; its two heads grow from 0.9 to 2.9. The first stream of depth 5
  costs 1.3 ms, half of it the five draws in a row.
- In place, the four attention projections on the tensor unit save 1.4 / 2.7 / 2.6 ms at 16 / 17 / 20 rows, and one
  output row per SIMD group in `up` 0.8 / 0.6 at 17 / 20. Both together 3.5 / 3.3 at 17 / 20. The projections change
  last bits.
- Plain decode against d5, with the batched Engram rows, unseen prompts, cap 256, order d5, plain, plain, d5: 286
  against 250 tok/s on short prompts (1.13 and 1.15 by pair). On 16K 261 against 245, undecided (1.17 and 0.95). On
  short prompts a cycle at 16 rows takes 50.8 ms for 13.6 tokens, a plain step 28.0 for 8. Speculation has since
  overtaken it ("Eight short sampled streams keep speculating" below).

docs/ops.md section 5 has the probes, the reports and the noise gate.

### Eight short sampled streams keep speculating

Tried and not taken: a call of eight streams that all sample, with prompts under 1,024 tokens, decodes plainly inside
the speculative group, and the group stays plain at seven. It is lossless, but slower than speculation. Served,
2026-12-24 17:01 to 18:52 UTC, two Macs, resident 1214, unthrottled, no vision, no prefix cache, prompts of 78 to 942
tokens with thinking and 52 to 916 without, at most 1,200 tokens per response, batched projections on the tensor unit.
Three arms alternated by cohort in mirrored order inside one launch, two launches per setting, 124 s per arm and
setting; no kernel compiled in a window. tok/s, and the p95 token gap in ms:

| | the rule | speculation | always plain |
|---|---:|---:|---:|
| thinking on, T 1.0, top_p 0.95 | 270.3, 30.7 | **280.6**, 74.1 | 270.0, 31.1 |
| server defaults, no thinking (T 1, top_p 1) | 262.2, 31.5 | **268.7**, 72.3 | 260.9, 31.3 |

- **Decision:** the bar set beforehand was 97 % of the fastest arm in both settings. The rule reached 96.3 % with thinking
  and 97.6 % without.
- **Steps:** a plain step of eight streams took 29.4 ms with thinking and 29.8 without (means). At seven streams it took
  27.1 and 27.3, above the 26.8 at which speculation would be equal (a computed break-even), so staying plain at seven
  would not pay either.
- **Why plain was ahead before** (286 against 250 tok/s earlier the same day, with shorter responses; "Eight-stream decode
  profile" above): since then the projections of speculation moved to the tensor unit, its streams share one sampling
  chain and no call compiles kernels any more. The parts were not measured separately.
- **What the rule does better:** its tokens come evenly spaced, at 2.4 to 3.7 % less speed.
- **Not measured:** other stream counts, and the rule beside the one-stream speculation rule (docs/dspark.md section 5,
  "Drafting by survival").

### Plain eight-stream step

2026-12-24, two Macs, resident 1214, unthrottled, eight streams, thinking T 1.0, top_p 0.95. Untraced 27.9 / 28.0 ms
per step on short prompts (two launches, positions below 512) and 30.6 / 30.8 on 16K.

- **Wall clock** (served, traced, from pick to pick). Between two steps the GPU waits for nothing: the next step's
  first buffer is committed 2.2 ms before the pick ends. It idles at layer 1 for Engram's rows, 1.0–1.1 ms on short
  prompts and 0.8 on 16K, because the lookup needs the picked token: the rows are there 1.3–1.6 ms after it, layer 0
  is done after 0.6. About half the weight pages of never-seen text are not in memory; with all of them there the read
  takes 0.2–0.3 ms. The TP sums wait 0.8 / 0.5 ms by rank for the peer (by the transport's stamps), the gather 0.17.
- **In place,** one replayed 16K step, ms of 30.0: routed `up` / `down` 7.9 / 4.7, the four projections 3.7, scores to
  merge 2.4, index, compressor and Engram projection 2.3, 82 TP sums 1.1 (of it the exchange 0.7), head, gather and
  pick 1.1, mixes and `hc_post` 1.0. Nine sets sum to 27.0 against 26.9 / 26.8 stubbed together, which closes within
  ±3 % on both ranks.
- **Experts:** 48 routes per layer reach 40.6 distinct ones on short prompts and 36.6 on 16K. `up` reads them at 1.16
  TB/s in place, about the best plain read; `down` at 0.97 has at most 0.5 ms per step left (estimate).
- **Tensor-unit projections lose:** +1.0 ms per step at 8 rows on short prompts and +0.8 on 16K, +0.8 to +1.6 at 2 to
  6 rows. They stay from 9 rows on. Each of `wq_a` + `wkv`, `wq_b` and `wo_a` then had a pack in front; since the mix and
  `attn_mid` write their operands, only `wo_a` has one in such a step, which was not measured again.
- **Grouped experts pay from 3 rows,** where they start: against the kernels per slot −2.5 ms per step at 3 rows, −2.8
  at 4, −2.3 at 6, −1.7 at 8 (−2.2 on 16K); at 2 rows +0.4.
- **Command buffers:** an ordinary layer has 23 dispatches; its first buffer ends behind routed `up` by size, never by
  the count of 32. A layer with index work has 99 to 189 at 16K, mostly small MLX operations, and costs up to 0.7 ms
  more than an ordinary one, 3.1 ms per step for all eight.
- **Against speculation.** Served with thinking and answers of up to 1,200 tokens, plain decode made 270 tok/s against
  281 with speculation. Its steps took 28.2 ms with all streams below 512 tokens of context and 30.0 past it
  (fit over 16,360 steps). Drawing level needs about 1.1 ms less, 290 tok/s 2.0; what these numbers leave room for is
  well under 1 ms on short prompts (estimate), so eight streams keep speculating.
- A token reaches the client 22–26 ms after its pick: the host first builds the next step, held up by MLX's limit of
  ten tasks in flight, and reads the pick after it.

One captured step per prompt set, from before a step queued its index keys (section 4). docs/ops.md section 5 has the probe
(`batch-ops --decode plain`) and the reports.

### Eight-stream decode after its redesign, served and in place

2026-12-25, two Macs, resident 1214, unthrottled, no vision, prefix cache in memory. The build before the first change of the
batched path (2026-12-23) against one with all of them: joined Engram reads, the projections, Engram's `wkv` and the heads on
the tensor unit, packed operands, one window kernel, one index and one sampling chain, pipelines built at load, the survival
rule for groups; not yet the index queries and the shared expert on the tensor unit. Eight streams, thinking, T 1.0, tokens per
second from the moment all decode until the first one ends. Four pairs of launches, old first in two of them, new seeds in each
pair at `top_p` 1.0; the 0.95 cells ran in three.

| Eight streams | Before | After | All pairs (range) | No compile in either build (range) |
|---|---:|---:|---:|---:|
| short, `top_p` 1.0 | 239 | 281 | +17.6 % (14.7 to 21.5) | **+14.8 %** (14.7 to 14.9) |
| 16K, `top_p` 1.0 | 237 | 303 | +28.8 % (17.5 to 60.0) | **+19.6 %** (17.0 to 22.4) |
| short, 0.95 | 237 | 289 | +21.9 % (19.1 to 24.9) | +20.4 % (19.1 to 21.7) |
| 64K, 0.95 | 248 | 303 | +22.2 % (17.4 to 25.9) | +21.6 % (17.4 to 25.9) |
| never served before, 0.95 | 245 | 288 | +17.6 % (15.9 to 20.4) | the same |

- **The old build compiled kernels while serving,** and "all pairs" contains that as users met it. Without compiles both short
  pairs at 1.0 ran the new build first; the old one is about 1.3 ms per cycle faster when it runs second, so 14.8 % is the low
  end. The new build compiled nothing after its load, its first launch ever included.
- **At equal verify rows,** slow cycles left out, a cycle is 6.5 ms shorter at 16 rows, 9.7 at 20 and 13.2 at 24. With three
  drafts per stream 18 rows are the most common count; 24 are 2 % of the cycles, and 32 came up once.
- **Not all of it belongs to these changes.** Engram's folded gate and the sampler's joined partials, made for one stream, run
  here too: about 0.3 ms per cycle (estimate from their own measurements).
- **Three slow cycles** (84 to 94 ms at 16 and 19 rows, within half a second) in 6,665 of the new build. Cause not found: no
  compile, no other load, no request joined or ended.
- **Against plain decode,** one build, the modes alternating in one launch, two launches, `top_p` 1.0: 279 against 280 tok/s on
  short prompts (−0.5 %; from the texts alone 95 % −2.3 to 1.3), 304 against 261 on 16K, 290 against 265 with four of each. The
  short set has prompts of 76 to 98 tokens; with the longer ones of "Eight short sampled streams keep speculating" speculation
  was ahead.
- **Other loads.** One and four streams, plain decode with eight, prefill and p95 gaps: no loss. Two streams −2.4 to +14.7 % by
  pair, and 1.5 ms less per cycle at equal rows. Active memory +1.4 GB per Mac, from the one-stream shortlist.
- **With the index queries and the shared expert too,** one launch beside one of the new build, both prompt sets at `top_p` 1.0:
  nothing compiled after the load, no slow cycle in 1,338. A cycle was 0.35 ms shorter at equal rows, but two launches of one
  build differ by 0.45 (standard deviation), so this shows that it works, not the size of the gain.
- **Exactness.** `regression` passes on both ranks. Paired NLL of all changed fp32 sums together, 24 texts behind about 4,100
  tokens, limit ±0.005 nats per token: −0.0010 [−0.0023, 0.0004] at 9–16 rows, −0.0017 [−0.0033, −0.0001] at 17–32.

**In place,** one replayed 16K call, GPU-busy time, mean of the ranks. The verify takes 41.0, 44.2 and 47.8 ms at 16, 17 and 20
rows; another call of the same set took 48.3, 53.0 and 57.2 on 2026-12-23.

- **The nine sets close** within ±3 % with the whole interval only on rank 1 at 20 rows. The gaps are 0.1 to 1.2 ms, their
  intervals ±0.9 to 2.0.
- **A dispatch costs** about 0.22 µs beside others, 1.11 µs when the next one waits for it, 1.85 µs per added barrier: estimates
  from empty dispatches between a stubbed verify's copies (`--twice`, docs/ops.md section 5), not limits. They leave out idle
  cores at a real kernel's end and the memory traffic a fusion saves, and buffer ends move. From 9 rows, fusing two dependent
  steps in all 40 layers saves about 0.07 to 0.1 ms per verify (estimate); at 3 to 5 the folds saved more ("One-stream verify:
  local folds at 3 to 5 rows"). An ordinary layer has 23 dispatches here, none MLX's own; of eleven boundaries none is resolved
  on both ranks with the buffer ends kept. No fusion inside an ordinary layer currently justifies a trial of its own.
- **The draft pass** of 24 rows takes 5.5 ms; 709 of its 828 dispatches are MLX's own. Copies in place of the small ones save
  0.41 / 0.47 ms, the most that folding them can bring.
- **Engram's rows at layer 1.** Traced, text never served before, all 339 steady cycles: the GPU waits 1.9 ms per cycle for them
  on rank 0 and 1.3 on rank 1, the trace's page probes included (about 0.1), with 34 and 27 % of the pages not in memory. Half
  the rows per Mac would save 1.5 to 1.8 ms per cycle on such text and leave about 0.5 (estimate with an exchange of 0.05 to
  0.15 ms; 1.1 saved if half the rows take only 35 % off the read), and little on known text.
- **Contexts under 1,023 tokens.** Their source layers still work token by token, with 300 to 346 dispatches each instead of
  about 62. In the same trace the four layers together take 0.8 ms more per verify than at 16K (0.6 to 1.2 by row count).
- **One output row per SIMD group in `up`** ("Grouped MoE" above), weighted with the row counts served now: 0.34 to 0.42 ms per
  cycle, up to 23 rows (computed from the savings of 2026-12-24). The draft of eight streams has 24 rows, so one threshold would
  serve both. Not tried since.

### Batched Engram rows

2026-12-23, two Macs, resident 1214, unthrottled, served d5 with eight streams, thinking T 1.0, top_p 0.95, fixed
seeds. Each stream used to hash and read its own Engram rows, with GPU no-ops between those CPU tasks and page advice
given twice, and the GPU waited for them before layer 0, which needs no Engram row. Now one read per table takes all
streams' rows, the no-ops run on the CPU stream (also with one stream), and each table is an evaluation of its own
(docs/dspark.md section 12). Traced, the mean time from a verify's first hash to layer 0 on the GPU (16–20 rows; the
trace's own page probes lengthen it) was 6.9 / 10.0 ms before (rank 0 / 1), and 2.4 / 2.4 before against 0.2 / 0.3
after in a later launch on warm text, whose pages are resident: warm text has little to gain.

A measurement build changed the path from call to call in balanced blocks; mirrored launches gave the same cycle another
path. Saving per cycle with 16–20 verify rows (plain: 8), 95 % block-bootstrap intervals, paired on the same cycle for short
text and plain decode and by regression within each launch for the others:

| Eight streams | Saving, ms | Cycle before, ms | p95 |
|---|---|---|---|
| Short, warm, first block | 1.52 [1.36, 1.68] | 57.2 | −2.9 % |
| Short, warm, second block | 1.55 [1.46, 1.64] | 56.8 | −2.6 % |
| 16K prompts | 3.18 [2.84, 3.50] | 61.6 | −5.3 % |
| Not served before (one launch, about 70 calls per path) | 6.65 [2.51, 14.43] | 68.7 | −5.2 % |
| the same without three stalls of 0.2–0.5 s | 3.92 [3.02, 4.81] | 62.1 | −5.4 % |
| Plain, short | 0.36 [−0.07, 1.22] | 29.5 | +0.1 % |
| the same without one slow step | −0.03 [−0.09, 0.03] | 29.1 | +0.3 % |

Builds without the measurement code, in the order before, after, after, before, with equal texts, made 231.8, 269.4,
268.0 and 262.2 tok/s on short text and 252.9, 287.8, 287.6 and 280.6 plain (all streams, steady window). The first
launch of each four ran partly cold, and the two before the change differ by more than the effect: they show no loss,
and no size.

- **One stream** (a second block with other prompts decided alone, 1,542 calls per path): 18.27 → 18.24 ms, 0.03 saved
  [0.02, 0.04], p95 +0.1 %. The first block, shorter and not warmed, read 19.08 → 19.16 ms, 0.08 slower [0.02, 0.14],
  p95 +1.7 %, and failed the rule then in force: no loss with its whole interval above 0.
- **The bar changed twice.** Set beforehand: ship at 2.5 ms on warm short text, stop below 1.5. The discarded block
  below read "stop"; the first valid one lay between the lines. After it, and before the other texts were read, the bar
  became a second short block with its whole interval above 1.0 ms, and no loss elsewhere. One stream's rule changed
  after its first block: the interval's upper end below a loss of 0.5 % of a cycle, and p95 at most 2 % worse.
- **Not counted:** a short block under foreign CPU load on rank 1's Mac, recognised only after its result was known
  (0.37 [−0.77, 1.67] ms); one of three launches of the first block, at 3.17 cores of foreign CPU against a limit of 3
  (with it: 1.54 [1.45, 1.64]); and a lease in which the server admitted only two of the eight streams, from which
  nothing was computed.
- **Residency.** Rank 1's Engram tables were nearly cold at the start of every launch series of this day, because builds
  and tests on that Mac evict them; rank 0 held 34–57 GB. The 16K and new texts ran after a warm-up, with 12–19 GB
  resident on rank 1. Compare later numbers only at a known residency.
- **16K texts differ between launches**, on the old path too: requests are admitted in another order, and the kernels
  depend on the row count.
- **Reading ahead during the draft pass,** not adopted: a thread asked for the pages of each stream's next main token once a
  call had settled. On top of the change above it saved 2.30 ms [1.96, 2.65] per cycle on 16K prompts, 2.35 [1.63, 3.20] on
  new text without the three stalls, and 0.07 [−0.02, 0.17] on warm text, at the low residency above. It broke a limit set
  beforehand, 2 % on a prefill's row read. Rank 0's Mac alone, 2026-12-24, pairs in alternating order, each after an
  uncounted read: a request for 384 rows with 38 % of their pages absent, made just before the read, added 1.91 ms
  [1.68, 2.13] to a 4,096-token chunk's fully resident read (one table on one rank, 46.0 ms; 260 pairs), 4 %. It added
  0.93 ms [0.55, 1.31] to 5,000 rows with 40 % of the pages absent (60 pairs; limit 3.85, 2 % of a chunk's read in that
  state). An earlier run, whose analysis did not allow for the order, decided neither. So the saving at the residency of a
  long-running server was not measured, nor the share at which it ends. Plain decode has no such window: a step is queued
  before the host knows its token.

### One stream's Engram rows asked for once

2026-12-25, two Macs, resident 1214, unthrottled, served d5 with one stream, thinking T 1.0, top_p 0.95, fixed seeds. The
verify's hash used to advise the pages of both tables, and each table's row read then advised its own again. `madvise`
sleeps for a missing page, so layer 1's rows waited behind layer 14's advice. Now the hash advises nothing, as with several
streams, and each read asks for its own rows, layer 1's first (docs/dspark.md section 2).

**Was there a wait?** In a trace of 2026-12-24 with 8K prompts and pages missing on both Macs (531 cycles of one stream, the
trace's own page probes taken off), the GPU waited 0.22 ms per cycle for layer 1's rows on host-a and 0.98 ms on host-b. With
all pages in memory (481 cycles of another launch) it was 0.01 and 0.02 ms. A trace cannot say how much of that the second
request causes: a slow second advice may also be a read still under way.

One launch of a measurement build, untraced, changed the path from cycle to cycle in mirrored blocks of four, the same on both
ranks. Ten texts that no launch had generated, 1,000 tokens each, ran once new and then at once again with every cycle on the
other path. Saving per cycle (start to next start, rank 0, adjusted for depth, verify rows and draft rows), 95 %
block-bootstrap intervals:

| One stream | Saving, ms | Cycle before → after, plain means, ms | Cycles per path |
|---|---|---|---|
| New texts | 0.310 [0.286, 0.335] | 18.90 → 18.61 | 2,484 / 2,485 |
| the first five | 0.285 [0.246, 0.327] | | 1,212 / 1,213 |
| the last five | 0.335 [0.305, 0.363] | | 1,272 / 1,272 |
| The same texts again, their pages in memory | −0.005 [−0.019, 0.010] | 18.11 → 18.10 | 2,485 / 2,484 |

- **The bar, set beforehand:** 0.05 ms on new texts with the interval above 0, and on the repeats an interval that rules out a
  loss of 0.05 ms. Every one of the ten texts gained, 0.27 to 0.38 ms. Tokens were equal between the passes and the ranks.
- **Residency was very low,** as after a restart: at the start 12,000 of a table's 6.2 million pages in memory (layer 14's on
  host-a: 1.74 million), at the end 399,000 (1.98 million). Counts of the night before ranged from almost none to about 2.5
  million per table. The saving with more pages in memory was not measured. It ends where all of them are.
- **Nothing else read the tables:** the prefill's reader did no work during the measured cycles, and no page went back
  between the requests.
- **Plain decode** still advises in the hash and again in the read; it was not measured.

### Prefill tails

2026-12-19, two Macs, resident 1214, unthrottled single flight, no prefix hits, thinking high at T 1.0,
top_p 0.95, d5, cap 16. Absorbing a short final slice alone did not establish a gain; fusing its routed experts
with those of the preceding chunk passed the warm-repeat test (combined saving 81.8 [60.2, 136.3] / 61.6
[26.1, 132.9] ms at 16,630 / 32,930 tokens; 95 % CI, 12 blocks). The representative warm/cold test did not
pass: candidate minus base +11.3 [−218.1, +286.2] / +243.8 [−24.7, +708.7] ms (95 % CI, eight blocks).
Residency and thermal state varied; no representative gain was established, not a measured regression.
Keep the standalone tail, whose traced slice boundary costs under 1.2 ms.

### Cumulative prefill and exposed TP sums

2026-12-19, two Macs, resident 1214, one request at a time, SSD tier off, thinking high, T 1.0, top_p 0.95,
cap 16. The rebuild comparison (six order-balanced cold-light, cold-heavy and warm blocks; warm residency not
matched) measures the stager, carry, four-part reader and staged MoE changes together. For 4,630 / 16,630 /
32,930 tokens, mean of strata in rank-0 served prefill time: −3.13 % [−3.98, −2.27] / −7.48 % [−8.01, −6.95] /
−10.39 % [−10.62, −10.17] (stratified block bootstrap 95 % CI). Do not chain single-change gains or use the
unmatched historical comparison. In separate cold traces, 57–73 % of the critical rank's exposed transfer and
host overhead would remain even at the measured wire floor. Host-side tuning did not act on that cause;
split-selection gather queueing was entirely under GPU work (0 ms exposed). No TP overlap change shipped then; the
next entry is one.

### The two prefill chunks in series on the GPU

2026-12-23. **A half-layer's attention or MoE starts on the GPU when the other chunk's half submitted before it has
computed its partial** (`prefill/pipeline.rs`, `follows_other_chunk`; `leo_mlx::ops::after_gpu_work`). The two halves
read nothing of each other, so Metal used to run them side by side: both partials were ready close together, and the
GPU then idled while both rank sums travelled. In series, one half computes while the other's sum travels. The wait is
a fence between encoders. The host does not wait, and the host's order, the kernels and every result stay the same.

- **At the pre-norm** (`leo_prefill_turn_norm`; `hc_pre_norm` where a half starts without a fused turn,
  docs/kernels.md), the first operation that only the attention or MoE needs. The short work before it (the update of
  the streams with the chunk's last sum, the projection and the mixes, the Engram rows) can still run beside the other
  chunk. With the wait at the update, where a half starts, that work is held back too: on the cold prompt that saved
  less, after the cached prefix the two did not differ beyond the intervals.
- **Not after a chunk's last half.** That half also consumes its own rank sum, so waiting for its GPU work would be
  waiting for the sum.

Probe, two Macs, resident 1214, warm Engram pages, unthrottled, traced, all passes bit-identical: 8,192 rows, the arms
interleaved in one process in mirrored rounds, one launch per case (6 and 8 blocks). Change of the pass's wall time on
the slower rank, 95 % intervals:

| Case | Before | Wait at the pre-norm (kept) | Wait at the update |
|---|---:|---:|---:|
| tool output after 129,024 cached tokens | 3,078 ms | −291 ± 26 ms | −271 ± 52 ms |
| cold prompt | 2,212 ms | −23 ± 4 ms | −7 ± 6 ms |

With the wait at the pre-norm the GPU's idle and spin time fell from 465 to 141 ms and from 96 to 54 ms (rank 0), for 35
and 18 ms more GPU time.

Served, 2026-12-24, two Macs, resident 1214, unthrottled: one server that ordered the halves for some requests and not for
others, the same texts in both arms with warm Engram pages, `prefill_ms` of the slower rank, 95 % intervals over the
texts. Output tokens, top-5 logprobs and cache digests were the same in both arms and on both ranks:

| Request | Before | Change | Texts |
|---|---:|---:|---:|
| 8,192 rows after 120,832 cached tokens | 2,943 ms | −235 ± 6 ms | 12 |
| 6,000 rows after 30,720 cached tokens | 2,097 ms | −62 ± 31 ms | 6 |
| cold prompt of 5,596 rows | 1,745 ms | −244 ± 4 ms | 6 |

With cold pages the first case gained 239 ± 54 ms (six pairs of different texts). The probe and the first case ran before
the attention's rotations, roundings and norms were fused (docs/kernels.md), and the first case without 4 of its 310 waits
(those after a half that reads its own Engram rows). The other two cases ran with the fused kernels and the rule above.
All of them ran before the residual turns were fused. 129,024 cached tokens were not served: the request was refused for
memory.

### First-slice Engram reads

2026-12-17, both Macs, unthrottled, served 1214, thinking T 1.0, top_p 0.95, cap 16, uncached: split each prefill
staging job into 4 parts per reader thread instead of 1. Cold same-set pairs (16 pairs, four sessions) changed
−1.5 / −0.9 / −0.6 % at 4,630 / 16,630 / 32,930 tokens (15 of 16 faster at each length); no single session
cleared the spread bar. The first traced job took 317–341 ms, versus 415 ms on rank 1 with one part per thread.
Bounded waiting, takeover, 48 readers and strictly serial jobs did not improve it. Superseded 2026-12-23 by one
reader on the table's mapping (below).
The 2026-12-19 desk follow-up to cold and uncontrolled-residency traces found 153–391 ms of first-use stall
even though reads started within 2.1 ms. Starting sooner, reordering GPU work and unblocking the next row op
missed the trace-model gate; no further change shipped. The cumulative gain is set-dependent, not a chain of
the individual estimates.

2026-12-23: **do not prefetch both scale tensors at load**. Sequential buffered reads into 4 MiB of scratch
warmed 6.14 GB of reclaimable file cache per host in 492–500 ms in isolation. Both Macs, unthrottled,
served 1214 with vision off, thinking T 1.0,
top_p 0.95, cap 16, no prefix hits: two sets of eight 8,192-row prompts, opposite launch orders. Cold means
both tables evicted and verified ≤0.1 % resident on both hosts before each launch, then fixed warmups and one
pass, not eviction per request. All 16 rank-0 prefills improved, but the median paired saving was **106 ms
(3.4 %)**, below the required 150 ms and 5 %. Repeats saved 38 ms; 4,630 / 16,630 controls saved 182 / 290 ms
(median paired, only two pairs per control length). Separate traces on three held-out prompts put critical-rank
GPU idle at the Engram row op at 484 / 1,034 / 1,207 ms before and 355 / 772 / 990 ms after. The benefit fades:
scales account for 46 % of distinct 16 KiB pages counting jobs independently, but only 18 % of new pages over
the passes after warmup (prompt id census assuming no eviction); paired savings fell from 174 ms in the first
four positions to 53 ms in the last four (medians; different prompts).

On both SSDs, cold random aligned 16 KiB reads peaked at 16 synchronous readers among 1/8/16/32: 166–173k
reads/s buffered, 167–174k with `F_NOCACHE`, versus 586–598k buffered warm at 16 and 12–14 GB/s cold sequential
(1 MiB reads, one reader). At the buffered random peak, 2.7–2.8 GB/s used 2.1–2.7 CPU cores (process CPU
seconds per wall second), suggesting a random I/O limit rather than sequential bandwidth or CPU saturation.
In standalone stager replays of three prompts, scale prefetch cut first-job time by
32–33 % and reading alternate sorted distinct rows by 46–47 % (paired medians per host). The latter omits peer
exchange and synchronization, so it is not a served estimate. Caching every row from either eight-prompt set covered
only 19–20 % of the other's per-job distinct rows; that screens out a static cache for this mix, not all workloads.

**Keep synchronous readers.** On host-b, unthrottled, 2026-12-23, two opposite-order sweeps of disjoint
cold 16 KiB weight pages (98,304 per cell, `mincore` checked), 16 `pread` threads reached 170k reads/s.
`EVFILT_AIO` worked via `SIGEV_KEVENT`, but the best AIO result (64 in flight) was 160.6k at 1.39× the CPU
per read (both `F_NOCACHE`). Buffered `dispatch_io` reached 16.1k (12,288 pages per cell). The stager has since
moved to one mapped reader (next paragraph).

**Read layer 1's rows after layer 0's sums, wait for the job, use one mapped reader.** How it works: docs/ops.md,
"Engram rows staged ahead of the layer". 2026-12-23, two Macs, resident 1214, unthrottled, one request at a time, SSD
tier off, thinking high, T 1.0, top_p 0.95, cap 16. Four arms alternated request by request inside each launch, in
balanced order, over groups of four never-sent prompts of one length and kind, one prompt per arm; each prompt's warm
repeat followed. Served prefill, median difference within groups against the build before, ms [95 % bootstrap over
groups]:

| case (groups) | before | later start | and the wait, 16 `pread` threads | and the wait, one mapped reader |
|---|---:|---:|---:|---:|
| 8,192 rows, cold (12) | 2,475 | −65 [−173, −38] | −42 [−152, −12] | **−90 [−175, −65]** |
| 8,192 rows, warm (12) | 2,276 | −21 [−39, −8] | +11 [−10, +20] | **−35 [−75, −23]** |
| 512 rows, cold (6) | 316 | −15 [−154, +7] | −11 [−151, +4] | −16 [−159, +1] |
| 512 rows, warm (6) | 287 | +3 [−3, +12] | +4 [−3, +9] | −3 [−13, +6] |
| 8,192 more at 67,584 cached, cold (3) | 3,017 | −55 | −41 | −78 |
| the same, warm (3) | 2,895 | −10 | −17 | −14 |

The prompts of the arm before happened to bring in more new pages. Corrected for new pages (least squares, one effect
per group), one mapped reader saves 81 [52, 110] ms on 8,192 cold rows. Against 16 threads with the same wait it saves
39 [12, 70] ms cold and 39 [8, 100] warm: with warm pages its first job took 16–25 ms, theirs 56–63 (one trace). No wait
reached the 350 ms limit. Cold prompts of 32,768 rows and suffixes at 129,024 cached tokens were not measured.

**Advise missing pages by F_RDADVISE, and let the waiting row op copy** (2026-12-25; replaces the reader and the wait of
the paragraph above, docs/ops.md has how it works and what it saves). With very cold tables that reader was slower than the
16 threads: one thread's `madvise` sleeps for each missing page and brought in 41–75k pages/s, `fcntl(F_RDADVISE)`
207–262k (one job's 50–59k pages, all missing, two runs per Mac, 2026-12-24). On two Macs without GPU, the sum of the four
row ops' durations of an 8,192-token prompt on the slower Mac, paired, mean ± 95 %, decided against:

- **F_RDADVISE for every job:** +26 ± 4 ms with all pages in memory, when the first op starts 30 ms after its staging.
- **F_RDADVISE for the weights, `madvise` for the scales:** +536 ± 132 ms with very cold tables.
- **A second reader thread,** with the op asleep: −14 ± 10 ms at normal use over all 24 pairs, −9 ± 6 over the 7 with at most 4
  cores of other load, for about 185 ms more CPU per prompt.
- **A wait for the reader's last chunk:** no difference (−1 ± 13 ms), and a stalled reader would hold the op.
- **`madvise` on 1 or 2 threads, `pread` on 4 to 16:** slower with very cold pages, `pread` with warm ones too. `madvise` on 4
  threads came close to F_RDADVISE on one, for three more threads.

**Split the reads, keep the peer's rows.** For every standalone prefill chunk, including tails, with two
ranks and `Collective::exchanges()`, the owner is
`floor(id × depth × size / logical_table_rows) % size` (six ranges on 1214). Unlike alternating sorted
rows, a row keeps its owner when other ids change. Neither tensor starts on a 16 KiB boundary: one weight row
in 64 straddles two pages and alternating nominal 2,048-row pages splits nearly every physical scale page.
In an offline census
of 64 jobs on the two eight-prompt sets, six ranges cut independent page counts per rank from 5.59 M to
2.80 M and new pages over the launches from 3.01 M to 1.50 M (ten duplicate pages; at most five rows'
imbalance per job). This estimates cache coverage, not device reads.

Stage, carry and advise only owned ids; keep the full ids for matching a carry. The row op waits until its staged job
is laid out, asleep and at most 350 ms, then copies chunks of it beside the reader: advice of its own for every row
would compete with the job for the same pages. For what the job then lacks it uses its own immutable mmap. Page state
decides only where bytes are copied from and when, never a collective. Layer 1's row op is submitted after the chunk's
two layer 0 sums, not before them: they share the CPU stream, so the first sums would wait for the table's pages. With
each row op the model thread submits two JACCL gathers on the same CPU stream as the sums and selection gathers,
weights (`u8`) first, then decoded scale bits (`f32`), each with its own `async_eval`. Both ranks derive the same
counts from the full hash. Send sorted distinct rows padded to the larger count by repeating a local row (zeros for an
empty owner); both gathers always run. At the layer, two takes restore tuple order before decoding. Staging, cache
hits and cancellation of speculative reads never choose a collective. A dead peer fails the run; a live stall in a
gather is subject to the 60 s no-progress exit (§2), not local fallback.

A separate CPU-stream op copies the peer's unpadded rows into a per-table FIFO ring, not a dependency of
the GPU takes. A direct-mapped index names a slot whose full row id must match; collisions and eviction mean
misses. Decode, verify and batched prefill remain unsplit, checking retained rows before advice and mmap;
split reads bypass them. One-host runs read locally. The admission guard reserves 480 MB per rank including
the index. Without retention, copying earlier prompt text could fault the other half back in: on eight
8,192-row pairs with 1,024 output tokens, median paired decode time rose 1.8 % despite faster prefill.

2026-12-23, both Macs unthrottled, 1214 and the same cold protocol as above, rank-0 median paired
`prefill_ms` savings. Splitting full chunks alone saved **575 ms (18.7 %)** on 16 pairs (802 / 370 ms in
positions 1–4 / 5–8); 1,024-token prompts after long ones regressed 3.6 % (three pairs, one order).
Splitting all standalone chunks with retention saved **535 ms (17.5 %)** on eight pairs in one launch
order (base then split): 724 / 342 ms in positions 1–4 / 5–8. The third pass saved
42 ms (1.9 %). After long warmups, 24 pairs per length in opposite orders saved 16.6 / 3.2 %
at 1,024 / 64 tokens, 2.2 / 0.8 % warm. Four pairs each at 4,630 / 16,630 / 32,930 and two concurrent 8K
requests saved 10.1 / 10.2 / 4.2 / 10.9 %. Batched parts can still fault both halves locally.

On eight new cold pairs in opposite orders (fixed seeds, 1,024 generated tokens), decode rose 0.2 %, prefill
plus decode fell 6.4 %. Six copied heavily (64–94 % of emitted tokens in matching runs of at least eight;
decode +0.2 %), the other two decoded 3.75 / 0.18 % slower. Follow-ups restored 8,192 tokens each. Their
prefill savings reversed with set and order (+196 / −194 ms); pooled slowdown 19.7 %, not isolated from order.
Separate cold traces put critical-rank GPU idle at the row op at 479 / 1,056 / 1,207 → 201 / 358 / 387 ms,
with 1.4 / 2.0 / 2.3 ms exposed in the new gathers. In isolation, `jaccl-bench --engram` (40 reps after five
warmups) took 1.98 ms p50 at 6.4 MB/rank and 2.39 ms p90 at 8.9 MB on rank 0, including packing and takes
but not retention; with rank 1 delayed 10 or 100 ms, p50 less the actual injected delay rose by at most 0.5 ms.

Before retention had its own trace event (`engram_retain`), the CPU-stream signals bracketing it put its
cost at about 0.5 ms per job (0.2–0.8 ms), with up to 0.9 ms per prompt overlapping a ready collective
and thus potentially delaying it.

2026-12-23, with the JACCL no-progress bound and retention tracing available, the same eight pairs in
the same single launch order (base then split) saved **548 ms (17.9 %)** cold (721 / 356 ms in positions
1–4 / 5–8) and **55 ms (2.4 %)** on the third pass. All eight were faster on both passes. Both ranks
matched the pinned regression digests for prefill and decode.

### Prefill operators and dispatch boundaries

2026-12-23, two Macs, resident 1214, unthrottled; served launches cold and with warm Engram pages, and served slices
replayed in process with one stage at a time issued twice in every layer, bytes equal (docs/ops.md, "Prefill operator
profile" and "Prefill operators alone"). A cold 8,192-row prompt took 2.42 s and 8,192 rows after a hit at 129,024 took
3.05 s (served, medians); cold pages were 0.11 and 0.05 s of that, nearly all of it the first Engram read of the slice. Of
the prompt's 2.12 s of GPU time the added costs explain 96 %: the routed experts 42 % (gate and up 28, down 14), the
attention projections 23, the shared expert 6, the attention kernel 9, the three hyper-connection stages 6.

- Rank stages by their added cost. Dividing overlapped time by the number of running stages charged the shared expert 2.5
  times its cost, because it runs beside gate and up.
- Do not store dense weights decoded to bf16: the MXFP8 products run at 0.93–0.98 of the same products in bf16 at 4,096
  rows (equal bytes), about 1 % of a pass. All tensor products run at 39–46 T multiply-adds/s.
- Do not run two full chunks' experts in one pass for speed: 8,192 rows cost 4 % less than twice 4,096. The part of the
  experts' time that does not depend on the rows is 1.75 ms per layer, 16 % at 4,096 rows and 27 % at 2,048.
- Do not add reader threads for the Engram tables: random reads peak at 16 (175,000/s), buffered or direct.
- Fuse for the bytes, not for the boundary. A barrier or a split costs 1.2–2.1 µs at any row count; writing and reading an
  intermediate costs 440 µs for down's output, 276 for the residual and 201 for the queries at 4,096 rows, and at most 18
  at 500, where it stays in the cache.
- Do not launch one thread per element: 3.7 ps per thread, half of the FP8 activation's time and 40 % of SwiGLU's.
- Index selection grows from about 54 ms per chunk and rank at 33K cached tokens to 127 at 131K, 49 of it layer 20
  (estimate: three of the eight index layers timed alone on random keys, times each layer's calls). In place, scoring
  adds 0.20 s to the 2.61 s of GPU time of 8,192 rows at 129K; the routed experts add 1.06 s there, in four chunks.
- Two chunks on the GPU at once hide each other's rank sums badly when their rows differ: running the halves one after
  another took 8 % off the slice at 129K (bytes equal, in process) and nothing off two full chunks. These numbers are
  from before production ordered the two chunks ("The two prefill chunks in series on the GPU" above).

### M5 Metal capability census

2026-12-12, Xcode 27.2, Metal 4.1: source probes and offline translation for g17d (inferred M5 Ultra target,
not confirmed). Scoped fences and ordinary threadgroup barriers lowered; the relaxed barrier translated to the
same bytes as no barrier. Prefetch and non-temporal hints were dropped, and the hidden work-group copy builtins
compiled but did not lower. G17 translation is not runtime-pipeline support or a speed measurement; no GPU code
was run. Keep explicit cooperative staging and public barriers; do not rely on private async copies or
relaxed precision.

### GPU residency set
- **Why it existed.** macOS's IOGPU wired-memory collector unwires GPU buffers that MLX does not keep in its
  own residency sets, which includes the no-copy buffers over the weight segment and the TpAllSum window. After a
  prefill of 8K tokens or more, the first decode step spent 1.0–1.5 s re-wiring them. A residency set put every
  external buffer and the window into one `MTLResidencySet`, attached to MLX's GPU queue during each prefill only.
- **Why it was dropped.** With the collector off (`sudo sysctl iogpu.disable_wired_collector=1` on both
  Macs, docs/ops.md), the set is not needed, and it hurts: it caused a ~155 GB IOGPU in-use plateau and missed the
  16K gate. Measured 2026-12-01, two Macs, both with the collector off:

  | | prefill-only set | no set |
  |---|---|---|
  | 16K TTFT | 7.46–8.77 s (gate 7.476 s, miss) | 6.16–6.19 s (pass) |
  | first decode step after 8K/16K | 11.6–26 ms | 11.5–16.2 ms |
  | 128-token TTFT | 281–301 ms | 237–240 ms |
  | decode at 128 tokens | 91.0 tok/s | 91.3 tok/s |
  | plateau launches | 4 of 8 | 0 of 4 |

- **Now.** No residency set. The sysctl is the fix; it does not survive a reboot, so `leoctl run`/`serve` warn
  when it is off on any host.

### DFly2 drafter
- **What it was.** An opt-in second speculative drafter beside DSpark: the block-parallel checkpoint that Tencent's
  AngelSpec trains for this target (`AngelSlim/DS-V4.1-Flash-DFly2-B6`, Apache-2.0; three draft layers, a block of
  an anchor and five drafts). It ran as the decode modes `dfly2` and `dfly2-pf` (the same drafter with a low-rank
  prefilter in front of the head), was verified by DSpark's verify block, and kept its weights in a second resident
  segment per host.
- **Result.** The faster mode, `dfly2-pf`, ran at 0.86 to 1.04 of DSpark d5's tokens per second and reached d5 only on
  GSM8K. Measured 2026-12-11, two Macs, TP-2, not throttled, one session; not measured on the 1214 revision:

  | tok/s relative to d5 | `dfly2` | `dfly2-pf` |
  |---|---|---|
  | `bench`, one stream, seven prompt sets, greedy and sampled (T 1.0, top_p 0.95) | 0.81–0.98 | 0.87–1.04 |
  | served, 1, 4, 5 and 6 streams, code, GSM8K and thinking | 0.86–0.97 | 0.86–1.03 |

- **Why it was removed.** It did not beat the default. A lease epoch does not admit a second segment, so under the
  epoch committed on 2026-12-21 the modes could not run in production. Keeping them meant about 24,000 lines across
  the model, the rank, the conversion, the hold, kernels, tools, tests and docs. Removed 2026-12-22.
- **Now.** No DFly2 code, tool or config key; a leo.toml that still sets `dfly2_snapshot`, `dfly2_dir`,
  `dfly2_prefilter` or `dfly2_prefilter_k` loads, and the keys are ignored. An epoch still guards the lock name
  `<state>/dfly2-lock` beside `<state>/lock`, because its journal names both (docs/leases.md section 4). The
  complete measurements are in `dfly2-last:docs/dfly2.md`.
