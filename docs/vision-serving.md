# Vision serving

DeepSeek-V4.1-Flash-1214 accepts inline JPEG, PNG and WebP image parts at `POST /v1/chat/completions`. Vision is on
by default whenever the launch serves the pinned 1214 checkpoint (`8108c1f477ea07125394e8be834696f6f9b13cfe`): each
rank decides the same way from its own inputs, and rank 0 loads the encoder from the HF snapshot named by leo.toml's
`hf_snapshot`. `/v1/models` lists the model's `input_modalities`: `["text", "image"]` when the encoder is loaded,
else `["text"]`.

```sh
leoctl serve                           # 1214: text and images
leoctl serve -- --no-vision            # text only
leoctl serve -- --vision-weights DIR   # override: load the vision weights from DIR
```

## Choosing vision

Both ranks decide from the same inputs: the arguments, leo.toml's text and the model directory's `provenance.json`
(written by `leo-shmd hf-meta`, and the same on both Macs). Rank 1 never reads the snapshot, so host-b needs no copy.

| Launch | Result |
|---|---|
| no flag; the model directory records the pinned 1214 checkpoint and leo.toml sets `hf_snapshot` | vision on; rank 0 loads the encoder from `hf_snapshot` |
| no flag; legacy file-mode model directory (no `provenance.json`, such as the reduced test model) | text only, logged as `vision off` |
| no flag; the model directory records another checkpoint | text only, logged as `vision off` |
| no flag; 1214 at another revision than the pin | error (exit 1): `vision: the model dir is <repo>@<rev>, but the vision encoder is pinned to <repo>@<pin>; pass --no-vision for text only, or serve the pinned checkpoint's model dir` |
| no flag; the pinned 1214 but no `hf_snapshot` in leo.toml | error (exit 1): `leo.toml has no hf_snapshot to load the vision encoder from`, naming `--no-vision` and `--vision-weights DIR` as the other fixes |
| `--no-vision` | text only, whatever the model directory |
| `--vision-weights DIR` | vision on, loaded from `DIR`; accepted with the pinned 1214 or a file-mode model directory, an error (exit 1) for any other checkpoint |

There is no silent fallback: a 1214 launch either serves images or fails naming the fix, so a deployment never
advertises text only by accident.

- `--no-vision` conflicts with `--vision-weights` and `--vision-cache-mib` (a usage error, exit 2). Use it for text
  benchmarks that must stay comparable with earlier results, which have no vision reserve (see Memory).
- `--vision-weights DIR` is for an extracted bundle (`tools/vision_reference/extract_vision_weights.py`) or another
  snapshot. A leading `~` expands against rank 0's `$HOME`; the path must then be absolute. When `DIR` is an HF
  snapshot (it has `model.safetensors.index.json`) it is paired with the model directory like `hf_snapshot` (skipped
  for a file-mode model directory); a bundle gets the layout check only. `~user/` is not expanded (it is refused as
  relative): only an absolute path or `~/`.
- `--vision-cache-mib N` (0 to 256, default 256) works with the automatic choice and with `--vision-weights`. When
  vision ends up off it is an error (exit 1), never silently ignored: `--vision-cache-mib needs vision, which is off
  here (...); drop the flag`.
- `hf_snapshot` in leo.toml is `leoctl hold`'s snapshot too, and rank 0 reads it the way `hold` does: on the lock
  host, `~/...`, an absolute path under the lock host's home, or a path relative to the directory `leoctl` runs in
  (the launcher passes its home and directory to the ranks); the part below the lock host's home is then taken under
  rank 0's own home, so the two hosts' user names may differ. Prefer `~/...`: a relative path depends on where
  `leoctl` was started. A path outside the lock host's home is an error (exit 1) only when vision needs it.

Every launch's two ranks each read the model directory's `provenance.json` at start; an unreadable file exits 7 even
with `--no-vision`. Each rank logs one line with its decision and its rank, without paths:

- `vision off (--no-vision)`
- `vision off (file-mode model dir)`
- `vision off (model dir is <repo>@<rev>)`
- `vision on (leo.toml hf_snapshot; rank 0 loads it)`
- `vision on (--vision-weights; rank 0 loads it)`

When vision is on, rank 0 first checks the source, before the decoder loads, and logs `vision source checked` with
`dir=`. It checks that the snapshot is the one the model directory was converted from (same repository, revision and
every weight file's LFS hash; the conversion version is ignored), then reads the vision tensors' headers (266 BF16
tensors, 970,536,960 bytes, no gaps), then that the tokenizer has an image token. A pairing or layout failure exits 7
as `refused: vision: ...; fix: ...`, naming the fix: point `hf_snapshot` (or `--vision-weights`) at the right
snapshot, run `leo-shmd hf-meta` again, or pass `--no-vision`. A tokenizer without the image token is an error
(exit 1). Rank 0 loads and warms the encoder after the engine is up and before HTTP binds. The vision weights are
separate from the resident decoder segment.

Exit codes: 1 for a decision error (flags, leo.toml, the model directory's checkpoint, the tokenizer, or memory:
`insufficient rank 0 memory for vision: ...; pass --no-vision for text only`), 2 for a flag conflict, 7 for the
source refusals above and an unreadable `provenance.json`.

The ranks compare their decision on every launch, text only included, and stop on a mismatch (the digest covers the
choice, never paths): `the ranks disagree on vision (this rank: ...); both need the same flags, leo.toml and model dir
checkpoint`.

## Memory

Because vision is on by default, every 1214 launch pays for it unless it passes `--no-vision`: rank 0 loads and
hashes the 0.97 GB of vision weights before HTTP binds, and holds the reserve below, which lowers
`x-leo-max-prompt-tokens`. Measured 2026-12-21 (plain decode, prefix tiers off, 24 GB floor; the table under Acceptance):
890,531 tokens with vision off and 596,518 with it on. A host near its memory floor therefore fails to start with a
message naming `--no-vision` instead of serving text.

Rank 0 keeps a fixed vision reserve on top of the memory floor (leo.toml's `[memory] floor_gb`, default 16 GB;
[ops.md](ops.md) section 8), about 6 GiB (6.07 GiB), the sum of these parts, each bounded at its peak concurrency:

| Part | Bytes | Bound |
|---|---|---|
| Encoder process footprint, weights included | 4.5 GB | measured at the maximum grid ([vision-encoder.md](vision-encoder.md)); one job (one decode and one encode) at a time on one worker |
| Projected-row cache | 256 MiB | `--vision-cache-mib`, capped at 256 |
| Live projected rows | 2 × 64 MiB | the engine's live-row budget (requests beyond it are refused), plus one request's rows being encoded under the single preparation slot |
| Held image files | 4 × 32 MiB | at most 4 requests keep files for a re-encode (a fifth gets 503), each at most the per-request file limit |
| Decode working set, HTTP and host buffers, uncertainty | 1408 MiB | one decode at a time (448 MiB at most); four upload slots of at most 2 MiB each (a longer text body comes out of the floor, as on a text-only server) |

The reserve stays in the prefill guard's floor (it also covers the weights after they become resident). Rank 1 has
no encoder, cache or files and no reserve: it holds only the rows rank 0 sends for requests it admitted under the
live-row budget, and the scheduler's row charges price live rows against the tighter Mac. The prefix memory tier is
checked separately.

The longest prompt a vision launch admits is set by memory, not only by the model's context length. The reserve comes off what
the prices of [ops.md](ops.md) section 8 may use: with the default 16 GB floor an uncached text prompt of 1M tokens needs 33.4 GB
of available memory with images off and 39.9 GB with images on. A prompt with images of more than 131,072 tokens has the older
price: the guard admits `T` tokens without output when `available − floor − 480 MB of Engram rows − reserve − 23 GB − prefix tier
room ≥ 22,000 B × T + KV`, where KV is 3,000 B × `T`, or 160 MB + 2,300 B × `T` where that is less, and `available` is the tighter
Mac's available memory at the last idle sample. For example, at 68.3 GB available, a 4 GiB prefix memory tier with room left and
the 6.07 GiB reserve, about 18.0 GB remain: about 734,000 tokens (10.0 GB and 405,000 tokens with a 24 GB floor). With an earlier
flat 16 GiB reserve and the 24 GB floor the same Mac admitted only a few hundred tokens. `/v1/models` reports the current limit
for text in `x-leo-max-prompt-tokens`; a longer prompt is a 413.

## Request and limits

A user message can contain an ordered list of text and image parts. Replace `<base64 PNG>` with the actual
base64 encoding of the file (without line breaks):

```json
{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,<base64 PNG>"}},
    {"type": "text", "text": "What is in this image?"}
  ]}]
}
```

Use `data:image/jpeg;base64,` for JPEG and `data:image/webp;base64,` for WebP (lossy or lossless, with or without
alpha; alpha is dropped without compositing, as for PNG; metadata chunks are ignored; animated WebP is refused).
Leo does not fetch remote URLs or read paths from requests. File parts, images in assistant messages, mismatched
formats and corrupt images are refused. A follow-up must resend the message history, including the original images
in their original order.

- HTTP: at most 2 MiB of raw JSON (including base64) for a request with images; without images as much as on a text-only
  launch (8,454,144 bytes, [ops.md](ops.md) section 8, "Prompts up to 1M tokens"). Four upload and validation
  slots bound buffered request bodies. The 15 s deadline includes waiting for a slot and reading the body (408 on
  timeout). A body over 2 MiB gives its slot back after the first 2 MiB and waits, without a deadline, until no other such body
  is read; the rest then has 15 s of its own. Image preparation uses a separate slot, held through checked
  submission or until cancelled preparation exits; it returns 503 if busy. At most four image requests keep their files
  for a possible re-encode (from preparation until their first token); a fifth gets 503. The raw body limit is stricter
  than the file budgets below.
- Per image: at most 20 MiB of file data (before base64), 8192 pixels per side, 24 Mi pixels, 448 MiB of decode
  working set and 1024 projected rows (including delimiters and row separators).
- Per request: at most 8 image parts, 32 MiB of total file data and 64 Mi pixels; the nominal volume of their
  projected rows must fit within 64 MiB. Images may sit anywhere in the prompt, including late in a long
  conversation and across a prefill chunk boundary. Admission may also refuse a request when serving memory is
  tight.

Rank 0 keeps an in-memory LRU of projected rows (256 MiB; `--vision-cache-mib N`, 0 to 256, lowers it, 0 turns it
off; larger values are refused, since the vision reserve accounts for at most 256 MiB). Image
requests use the KV prefix cache like text: a block's key covers each image span's position and identity, so a
repeated or continued conversation restores the image's KV instead of prefilling it, and an image's identity mixes
in the loaded vision model's identity (a hash of the vision weights and the encoder version, with the file's digest
and the preprocessing recipe), so blocks stored under other vision weights are never reused.

Admission is optimistic: rank 0 first submits the layout with rows only for the images its row cache holds and
encodes nothing. If the KV prefix hit covers every image sent without rows, no image is encoded, even after the row
cache evicted it. Otherwise the engine answers that rows are needed before anything runs; rank 0 then encodes the
missing images and resubmits the same request once with every row. No output reaches the client before this
settles: a JSON response is sent only with the outcome, so a second refusal is a retryable 503; an SSE response
sends its headers (and keep-alives) at once, like text, but its role chunk and content only after the first token,
so a second refusal is the stream's only event, an error frame followed by `[DONE]`. If the client goes away during
the encode or the resubmission, the encode stops and the resubmitted request is cancelled. Image requests decode
without speculative draft tokens.

Every image request's counters are in rank 0's `vision: request images` log line; a successful JSON response also
carries them as headers (an SSE response's headers go out before they are known, so it carries none):

| Header | Meaning |
|---|---|
| `x-leo-vision-images` | image spans in the prompt |
| `x-leo-vision-hits` | distinct images whose rows came from the row cache |
| `x-leo-vision-misses` | distinct images encoded for this request |
| `x-leo-vision-kv-only` | spans the accepted submission sent without rows (taken from the KV prefix cache) |
| `x-leo-vision-retries` | resubmissions after the engine asked for rows (0 or 1) |

The same image in two positions supplies rows at both positions but counts once in hits and misses. A hit skips
decoding and encoding the image, not delivery of its rows to rank 1.

Bad input is a request-local error. A failed image transfer or acknowledgement, or a TP failure after admission,
is not a request-local refusal; it can stop both ranks. Do not use fault injection as a serving smoke test.

## Functional smoke

Use a fresh non-cooperative two-rank launch of the pinned 1214 decoder (vision is then on by default). Run only in a maintenance
window when no service or rank launch is running. On the lock host, check `leoctl epoch status`, installed build
and aliases, and the generation `G` of the already-resident matching decoder segment. Do not change the epoch,
refill or replace the segment, purge caches, or edit the standing configuration. Record `leoctl quiet status`
before and after and keep the rank logs and launch settings with the reports.

Use the installed lease authority, attach to that exact generation, and leave time inside the lease for cleanup:

```sh
leoctl acquire --hosts all --timed exclusive --shm attach --generation "$G" \
  --timeout "$WAIT_SECONDS" --duration "$RUN_SECONDS" -- "$SESSION_COMMAND"
```

`SESSION_COMMAND` is an operator-prepared command that keeps the lease for launch, testing, stop and any restore.
If the test build is already installed and matched on both hosts, no sync is needed. To try a staged compatible
build and then restore the standing build, record and back up the original executable, config, aliases and install
records on both hosts before the window. Verify the staging directory's multicall aliases (see
[release dirs on PATH](ops.md#2-build-and-install)). The first command **inside** the lease is `leoctl sync` with the staged
build first on `PATH`. This temporarily updates the shared remote installation, so do not do this while a
cooperative service is active or if there is no time to restore it.

Within that session, launch with the test build first on `PATH`:

```sh
leoctl --json serve --label vision-smoke --throttle quiet -- \
  --decode plain --prefix-mem-gib 0 --prefix-ssd-gib 0
```

The launch has vision on by default from `hf_snapshot`; to test other vision weights add
`--vision-weights "$VISION_DIR"`. (The 2026-12-21 results below were recorded with that flag, before vision became
the default.)

Disable **both** KV prefix tiers when testing an experimental build, including the vision-off control: otherwise
the experimental build's janitor could remove the existing build's disk entries. If collecting the optional
vision-off control, run it first with the same rank flags plus `--no-vision`, stop it under the lease, and
then launch the enabled run. Use `leoctl stop` inside the same lease for each of your launches and verify both
ranks have stopped. If a staged build was synced, restore with `leoctl sync` using the original build first on
`PATH`, before releasing the lease. Verify both hosts' original executable hashes, config and aliases, and the
original build, paths and other semantic fields in their install records (the sync timestamp changes). If sync is
interrupted, follow [Sync and install under an epoch](leases.md#136-sync-and-install-under-an-epoch) rather
than treating a partly synced install as ready.

Once the test launch emits `ready`, run the client using that launch's URL, not a standing service endpoint:

```sh
python3 tools/vision-smoke.py --base-url "$TEST_URL" --out "$RUN_DIR"
```

Before any chat request the client reads `GET /v1/models` and requires `data[0].input_modalities` to be
`["text", "image"]` (`["text"]` with `--vision-off`); it records the value in the report as `input_modalities`.

The client needs only Python 3.9+ on macOS or Linux and its standard library. It makes bounded requests with
`temperature: 0` and thinking disabled. It does not launch, stop or restart Leo and it does not retry failures.
The run is functional, not a performance benchmark. The cold-cache checks require a fresh rank 0 before the
first image request. `vision-smoke.json` in the chosen output directory contains the expected results, sent
requests, responses, status and cache headers, including any first failure. The client will not overwrite a report.

The checks are:

1. The same prompt and 256×256 dimensions, with solid red versus solid blue pixels, yield `red` and `blue`; each
   is a miss. Repeating the red file is a hit. The same transcription prompt and 432×176 dimensions, with
   different large black-on-white bitmap text, yield `7421` and `2147` exactly; each is a miss. A solid green
   256×256 lossless WebP yields `green` and is a miss.
2. Each order of the two colors is sent in an initial user turn. The model replies `READY`, then the client resends
   the original user turn and that actual assistant reply, followed by a text-only follow-up asking for the first
   image's color. The answer follows the order, and both images are hits in both turns. Repeating the same image at
   two positions counts as one hit. The answer checks accept case, whitespace and a final period, not extra words.
3. The client closes a long streaming request after its first nonterminal content delta, not just HTTP headers or
   the initial role frame. The report includes the completion ID and frames read before close. Check that ID in the
   server's request records for `client_disconnect: true`, and retain both ranks' logs for the same launch. A client
   disconnect alone does not show when the server stopped generation. A text request immediately afterward must work.
4. A remote URL, a valid 8193-pixel-wide PNG and a PNG with valid headers but corrupt pixel data each return HTTP
   400 for the expected reason. The text probe after the refusals must give exactly the same answer as before the
   image traffic. Cache headers must be absent on these refusals, on all text probes and on the SSE request.

To collect the optional control, run the same client against a separate vision-disabled launch made with the same
build and serving settings plus `--no-vision`, passing the client `--vision-off` and a different output directory.
It checks that the image is refused and records the deterministic text answer. Use `--compare-vision-off
/path/to/baseline/vision-smoke.json` on the enabled launch to require identical text. Use an isolated endpoint for
both runs and keep the rank logs and launch settings with the reports.

These end-to-end checks are evidence of functional behavior, not numerical equivalence to the source checkpoint
runtime. The encoder passed the f32 and reference-noise-floor comparisons but failed the original direct BF16
aligner threshold; see [Encoder numerics and results](vision-encoder.md#measured-comparison).

### Two-host result, 2026-12-21

Two Mac Studio M5 Ultras, scoped exclusive attach lease on the pinned 1214 segment, unthrottled before and after.
The vision-disabled control and all 17 enabled probes passed with the same build, plain greedy decode, thinking
and both KV prefix tiers off. The first cold red and blue requests returned `Red` and `Blue` (0 hits, 1 miss each);
repeated red was a hit. Both image orders returned `READY` initially, then `Red` and `Blue` respectively in the
follow-up (2 hits, 0 misses each). The identical image in two positions counted as one hit. The same-size text
images returned `7421` and `2147` (0 hits, 1 miss each). The earlier, smaller mixed-character fixture `LEO 7421`
was misread as `LED 7421`; the numeric pair does not establish general OCR accuracy.

The 14 admitted sequences had identical terminal token counts, digests and finish reasons in both rank logs.
The SSE disconnect ended as `Cancelled` after two tokens on both ranks. All three refusals returned 400; text
still returned `4` after the disconnect and the refusals, matching the disabled control. The original installed
build, config and aliases were verified on both hosts after restore; reported KV prefix state was unchanged.

That smoke did not cover thinking mode, a DSpark launch, overlapping an encode with an unrelated
request's generation, or running with either KV prefix tier enabled.

Vision on by default, 2026-12-21: two hosts, a scoped exclusive attach lease on the pinned 1214 segment, the
default decode (d5), both KV prefix tiers off, unthrottled. The default launch, with no vision flag, advertised
`["text","image"]` and passed all 17 functional probes, with text identical to a `--no-vision` control
(`["text"]`, image refused). Both ranks logged the same decision and ended identical sequences, and the original
install was verified after restore. Time to ready was 9.0 s with vision and 6.9 s without (vision load and hash 2.6 s).
`x-leo-max-prompt-tokens` was 395,863 with vision and 689,424 without.

## KV reuse smoke

This checks image-aware KV prefix reuse on two hosts with the KV prefix tiers on, in an isolated cache so the
standing prefix cache is never read, written or cleaned. Run it in the same kind of session as the functional
smoke (lease, attach to the resident segment, staged build synced as the first command and restored before the
lease ends; both hosts must run the same synced build). Pick a fresh absolute directory that is valid on both hosts
and used by nothing else, for example `KV_DIR=/tmp/leo-kv-smoke-<UTC stamp>`; `--prefix-dir` makes both ranks keep
their prefix cache there (its janitor touches only that directory). Use a fresh launch for each part, so rank 0's
row cache starts empty.

Part A, the default row cache:

```sh
leoctl --json serve --label vision-kv --throttle quiet -- --decode plain --prefix-mem-gib 4 --prefix-ssd-gib 8 \
  --prefix-dir "$KV_DIR/a"
python3 tools/vision-smoke.py --base-url "$TEST_URL" --out "$RUN_DIR/kv-a" --kv --timeout 180
leoctl stop
```

Part B, no row cache (every warm image must come from the KV prefix cache with zero encodes):

```sh
leoctl --json serve --label vision-kv-evicted --throttle quiet -- --decode plain --prefix-mem-gib 4 \
  --prefix-ssd-gib 8 --prefix-dir "$KV_DIR/b" --vision-cache-mib 0
python3 tools/vision-smoke.py --base-url "$TEST_URL" --out "$RUN_DIR/kv-b" --kv-evicted --timeout 180
leoctl stop
```

After each part, check that both ranks agree on every request's restored prefix, from the launch's `prefix.jsonl`
of each rank (rank 1's is in its run directory on host-b; copy it next to rank 0's first):

```sh
python3 tools/vision-smoke.py --out "$RUN_DIR/kv-a-ranks" --prefix-logs rank0/prefix.jsonl rank1/prefix.jsonl
```

Then stop every launch, verify both ranks have stopped, remove `$KV_DIR` on both hosts by its exact path, and
restore the standing build as in the functional smoke. The standing `prefix-cache` directory is not touched.

The `--kv` client sends temperature-0, non-thinking requests. Each image prompt is numbered padding, the image, 30
more padding lines and the question: a prefix hit ends on a multiple of 128 within the prefilled context (the prompt
but its last token), so the trailing padding puts the furthest hit, `floor((prompt_tokens - 1) / 128) * 128`, past
the image's end plus the 131-token row lookback, where a warm image needs no rows. Expectations come from each cold
request's recorded prompt tokens; zero encodes are expected only when that hit covers the image plus the lookback.
The client records in `vision-smoke.json` every case's answer, `cached_tokens`, prompt tokens, the five
`x-leo-vision-*` counters, the estimated image span and expected hit, and, where marked, the sampled tokens'
logprobs. It runs every case even when one fails, lists each failed check under `failures`, and exits non-zero at
the end if any failed. It checks:

1. A long text prompt repeated hits the prefix cache.
2. A cold red image: 1 encode and 1 retry. Its warm repeat answers `red` with `cached_tokens` the furthest hit; with
   the row cache (part A) the rows come from it (1 hit, no retry), without it (part B) the image is KV-only with 0
   encodes and no retry. `vs_cold` records the cold-vs-warm answers and logprob differences, `vs_warm` those of two
   warm runs, which should be bit-identical. A hit with the bounded replay is not bit-equal to cold.
3. A text follow-up turn after the image keeps the image prefix (no encode in part B).
4. A different image of the same size at the same place answers `blue`, is encoded, and hits only up to the last
   checkpoint before its start.
5. An image after token 4096 (green) and one estimated to cross the 4096-token prefill chunk boundary
   (yellow) answer correctly cold and warm, and the warm repeat reaches the furthest hit. Positions are estimated
   from prompt token counts (a padding line is about 13 tokens, a 256×256 image 185 rows), checked against each
   cold prompt's token count and recorded as `estimated_span`.

`--prefix-logs` requires every request to appear in both logs with the same `ctx`, `planned` and `agreed`.

### Two-host result, 2026-12-21

Two Mac Studio M5 Ultras, scoped exclusive attach lease on the pinned 1214 segment, unthrottled before and after, the
same staged build in both parts, plain greedy decode, prefix tiers 4 GiB memory and 8 GiB SSD in an isolated
directory, each part a fresh launch. Both parts passed every check (13 requests each, no failures).

| Case | Prompt tokens | `cached_tokens` | Part A hits / misses / kv-only / retries | Part B hits / misses / kv-only / retries | Answer |
|---|---:|---:|---|---|---|
| long text cold, warm | 1968 | 0, 1920 | – | – | `4` |
| red cold (image at 1302-1487, estimated) | 1892 | 1280 | 0 / 1 / 0 / 1 | 0 / 1 / 0 / 1 | `Red` |
| red warm, warm again | 1892 | 1792 | 1 / 0 / 0 / 0 | 0 / 0 / 1 / 0 | `Red` |
| red text follow-up | 1914 | 1792 | 1 / 0 / 0 / 0 | 0 / 0 / 1 / 0 | `Red` |
| blue, same size and place | 1892 | 1280 | 0 / 1 / 0 / 1 | 0 / 1 / 0 / 1 | `Blue` |
| green after token 4096 (4305-4490), cold | 4895 | 1920 | 0 / 1 / 0 / 1 | 0 / 1 / 0 / 1 | `Green` |
| green warm | 4895 | 4864 | 1 / 0 / 0 / 0 | 0 / 0 / 1 / 0 | `Green` |
| yellow across 4096 (4006-4191), cold | 4596 | 3968 | 0 / 1 / 0 / 1 | 0 / 1 / 0 / 1 | `Yellow` |
| yellow warm | 4596 | 4480 | 1 / 0 / 0 / 0 | 0 / 0 / 1 / 0 | `Yellow` |

Every warm hit was the furthest one, `floor((prompt_tokens - 1) / 128) * 128`; without the row cache every warm
image and the follow-up needed 0 encodes. The different same-size image hit only the text before it (1280, the
last checkpoint before its start). Each answer was one token with the same text cold and warm, and both parts gave
the same logprobs. Cold versus warm sampled-token logprob: red −0.05726 / −0.00036 (difference 0.0569), green
−0.04436 / −0.00117 (0.0432), yellow −0.18407 / −0.00882 (0.1753); not bit-equal, as expected of the bounded
replay. The two warm red runs were bit-identical. Both ranks' `prefix.jsonl` listed the same 13 requests in each
part with equal `ctx`, `planned` and `agreed` (26,368 agreed tokens per part).

Memory available (the launch preflight's count: free, speculative, purgeable and reusable pages plus the inactive
file cache), GB, sampled about once a second during the client:

| Point | host-a (rank 0), part A / B | host-b (rank 1), part A / B |
|---|---|---|
| segment held, before the launch | 71.9 | 83.4 |
| launch ready | 68.3 / 68.3 | 80.7 / 81.9 |
| lowest during the client (at its end, after the 4.6k-4.9k-token image prompts) | 52.2 / 52.1 | 67.4 / 67.3 |
| after the stop | 71.9 / 71.6 | 84.6 / 84.2 |

The largest prompt was 4895 tokens. At launch, rank 0 logged `prefill memory guard available=69232421138
max_prompt_tokens=456967` (part B: 456,928); `/v1/models` reported `x-leo-max-prompt-tokens` 427,837 / 426,820 at
ready and 418,674 / 417,482 after the client. The original installed build, config and aliases were verified on
both hosts after restore; the standing prefix cache's reported state was unchanged.

Not covered: thinking mode, a DSpark launch, prompts beyond about 5k tokens, and hits restored from the SSD tier
after a restart.

## Acceptance (2026-12-21)

These checks were made when vision was still opt-in (launches used `--vision-weights`; "vision off" means a launch
without it, what `--no-vision` now selects). The final checks of the vision build on two Mac Studio M5 Ultras, 2026-12-21, 08:50–09:22 UTC. The
quiet status was `throttle none` (schedule) before and after every block, and every launch used `--throttle none`.
The candidate is main with the `input_modalities` advertisement. The pre-vision baseline is a release build of
10b4607, the last main commit before the vision changes.

**Method.** Two scoped 1214 generations were filled with `leoctl hold --ttl 3600`: one (39.5 s) for the smoke, KV,
replay and default-decode blocks, and one (39.4 s, after QET) for the A/B. Each was released once no other lease or
launch was attached. Each block below ran as its own
`leoctl acquire --hosts all --timed exclusive --shm attach --generation G` session (1.3–4.5 min each):

- The session's first command syncs the staged candidate.
- It makes one or more fresh launches, each stopped with `leoctl stop` and checked as stopped.
- It ends with a `leoctl sync` of the standing build and a check that both hosts' `leo` sha256, config sha256,
  aliases and install records match the backups taken before the session.

Both KV prefix tiers were off unless a block says otherwise. Available memory was sampled on both hosts about once
a second, by the launch preflight's count (as in the KV reuse smoke above).

Rank agreement was checked on every launch of every block below: both ranks' `sequence ended` log lines (id,
tokens, digest, mode, reason) were identical in each one.

**Advertisement.** `/v1/models` returned `data[0].input_modalities` `["text"]` on the vision-off launch, read at
ready. It returned `["text", "image"]` on these `--vision-weights` launches, each read at ready and after the
client: the smoke's vision-on launch, KV parts A and B, and the default-decode launch. The two replay launches were
read once each, by the client before its request, and also returned `["text", "image"]`. The vision-on A/B arm was
not read.

**Functional smoke** ("Functional smoke" above; `--decode plain`, prefix tiers off). The vision-off control
(`tools/vision-smoke.py --vision-off`, 3 cases) and the enabled run (`--compare-vision-off`, 17 cases) passed with
no failures.

**Greedy text against the pre-vision build.** A fixed probe ran on the candidate's vision-off launch and then on the
10b4607 build, launched with the same flags (`--decode plain`, prefix tiers off). It sent four chat prompts one at
a time, non-thinking, temperature 0, `max_tokens` 64: 17 × 23 with the steps, an iterative Fibonacci function in
Python, the water cycle in three sentences, and the first ten primes. The two builds gave identical content, finish
reasons and token counts (40, 64, 64 and 28 completion tokens).

**KV reuse** ("KV reuse smoke" above: parts A and B, `--decode plain --prefix-mem-gib 4 --prefix-ssd-gib 8`, an
isolated `--prefix-dir` removed afterwards). Both parts passed all 13 requests with no failures. The
`cached_tokens` values equal the earlier table: red warm 1792, the text follow-up 1792, blue 1280, green warm 4864,
yellow warm 4480. `--prefix-logs` found both ranks' `prefix.jsonl` equal in `ctx`, `planned` and `agreed` (26,368
agreed tokens per part).

**Replay across a restart** (`--decode plain`, prefix tiers 4 GiB memory and 8 GiB SSD). One isolated
`--prefix-dir` was used for two launches in a row, the second after `leoctl stop`. Each launch got the same
1,100-token request: 100 padding lines, a solid red 256×256 PNG, then a question, at temperature 0.

- First launch: `cached_tokens` 0, answer `Red`.
- Second launch: `cached_tokens` 1024, restored from the SSD tier (rank log `from_ssd=1 agreed=1024`), same
  answer.
- The image was encoded again on the second launch (1 miss, 1 retry). The 1024-token hit stops short of the
  image's end plus the 131-token row lookback, so rows were still needed. This is expected for this prompt shape.

**Production default decode with thinking.** One launch with `--vision-weights`, prefix tiers off and the default
decode (`d5`), no `--decode` flag:

- A thinking image request (`reasoning_effort: high`, the red PNG, "What color is this image?") answered `Red`:
  32 tokens, 30 of them reasoning, 2.05 s.
- Its text follow-up, sending the history again with the image, answered `Red` (17 tokens).
- A 25,935-token text prompt (temperature 0, `max_tokens` 16) was admitted and answered in 9.5 s.

The rank logs show both image requests in `mode="plain"`: image requests decode without draft tokens. The text
prompt ran in `mode="dspark"`.

**Limits and memory.** `x-leo-max-prompt-tokens` and available memory (GB) by launch:

| Launch | `x-leo-max-prompt-tokens` at ready / after the client | host-a at ready / lowest | host-b at ready / lowest |
|---|---|---|---|
| vision off, plain | 890,531 / – | 69.05 / 68.57 | 81.96 / 81.26 |
| vision on, plain (smoke) | 596,518 / 588,417 | 68.23 / 61.35 | 81.64 / 77.41 |
| vision on, plain, prefix tiers on (KV part A / B) | 428,163 / 418,738; 428,221 / 418,508 | 68.31 / 53.29; 68.32 / 52.36 | 81.62 / 68.49; 81.91 / 67.84 |
| vision on, default `d5`, with the 25.9k-token prompt | 444,262 / 393,057 | 64.45 / 46.01 | 78.02 / 60.91 |

With the first generation held and no launch, before the smoke, KV, default-decode and replay launches, host-a had
71.0–71.9 GB and host-b 83.3–84.7 GB available. Before the A/B launches, on the second generation, host-a had
68.4–69.4 GB and host-b 79.1–81.6 GB. The lowest sampled value across the served launches was 46.01 GB on host-a,
during the 25.9k-token prefill. The QET session was not sampled.

**Encoder oracle** ("Running the hardware test" in [vision-encoder.md](vision-encoder.md): `oracle_stages` and
`max_grid_memory_and_time` under `leoctl acquire --hosts host-b --timed none`, against the per-stage dumps and the
extracted vision subset). Every stage value equals the one recorded in [Measured comparison](vision-encoder.md#measured-comparison).

- **The original direct BF16 aligner threshold (`relF(leo, torch_bf16) <= 3e-2` and every row's cosine `>= 0.999`)
  is not met on any image.** The aligner's relF against torch-bf16 and its minimum row cosine:
  - 60x40: 2.231e-2 and 0.9930;
  - 112x84: 6.846e-2 and 0.7395;
  - 200x150: 2.445e-2 and 0.9626;
  - 1920x1080: 3.380e-2 and 0.8959.
- The f32 criterion (`relF(leo, f32) <= 1.5 · relF(torch_bf16, f32) + 1e-3`) passes on every stage of every image.
  For the aligner: 2.849e-2 ≤ 5.251e-2, 7.882e-2 ≤ 8.124e-2, 4.366e-2 ≤ 5.209e-2 and 6.401e-2 ≤ 9.618e-2.
- The noise-floor criterion passes as well. Aligner relF against its bound: 2.231e-2 ≤ 4.036e-2, 6.846e-2 ≤
  1.258e-1, 2.445e-2 ≤ 5.228e-2 and 3.380e-2 ≤ 6.046e-2. Rows with cosine below 0.99, against their bound: 0 ≤ 2,
  2 ≤ 8, 1 ≤ 4 and 6 ≤ 14.
- The test reported no failures.
- The maximum grid (3x3063, 9,189 patches, 1,024 span rows) took 0.28 s with a peak of 2.28 GB.

**Historical QET.** This acceptance used the QET gate's 1017 references (docs/design.md section 5).
The candidate run followed this procedure:

1. Under an exclusive lease, sync the candidate with the 1017 config as `LEO_CONFIG`. Host-b's `leo.toml` was not
   edited. Host-a's `leo.toml` held the 1017 config from this sync until the restore sync, and its sha256 was
   verified afterwards.
2. Fill a 1017 generation (39.5 s).
3. Under an attach lease, the historical QET gate ran for 149 s. The same lease restored the standing build and
   the 1214 config by sync, and checked both hosts' sha256 against the backups.

Results on both ranks: parts A, B and C, primers p1–p3, pass, with `cross_rank: true`.

- Part A: 0 failing slots against the pinned prefill reference. The 53 of 280 slots that differ from the primer's
  own prefill are the recorded departure.
- Part B, over 6,144 tokens: ΔNLL −1.645e-8, mean \|Δlogprob\| 6.05e-8, max 1.96e-4, 99.85 % of logprob bits
  equal.
- Part C: no divergence on any primer.

**Text-only served throughput against the pre-vision build.** Two blocks, each a separate lease in the order A B B A.
A is 10b4607 and B is the candidate. Each arm was a fresh launch with the default decode (`d5`), prefix tiers off
and vision off. The client was `crates/leo-rank/tests/http_e2e.rs` `concurrent_speed`, built at 10b4607,
run with:

- `LEO_E2E_CONFIG=leo@d5`, `LEO_E2E_SPEED_SETS=thinking`, `LEO_E2E_SPEED_STREAMS=1,4`;
- `LEO_E2E_WORKLOADS=<data>/workloads/workloads.jsonl`.

That set is thinking at temperature 1.0 and top_p 0.95, with fixed seeds and at most 1,024 tokens, under closed
arrivals: 6 requests at 1 stream, 8 at 4 streams, after one warm-up. `tools/ab-guard.py --expect none` accepted
every arm's run dir. Every arm produced the same token totals (1,065 and 1,321), and no request failed. A first A/B
lease (3.0 min) produced no data: the client's `LEO_E2E_WORKLOADS` was unset, so it exited before sending a request.

The primary metric is the per-stream served decode rate (tok/s, p50) at 1 stream. Aggregate tok/s and TTFT p50 in
ms follow in parentheses:

| Block | Streams | A (1st) | B (2nd) | B (3rd) | A (4th) |
|---|---|---|---|---|---|
| 1 | 1 | 132.7 (100.8, 452) | 137.7 (103.0, 473) | 137.7 (110.1, 328) | 137.7 (110.2, 327) |
| 1 | 4 | 54.4 (151.1, 772) | 27.7 (91.2, 1246) | 56.9 (164.1, 671) | 56.9 (164.4, 669) |
| 2 | 1 | 137.7 (110.0, 328) | 137.7 (110.1, 326) | 137.6 (110.0, 328) | 137.7 (110.0, 328) |
| 2 | 4 | 56.9 (164.2, 670) | 57.0 (164.1, 674) | 57.0 (164.3, 667) | 56.9 (164.2, 673) |

By arm means at 1 stream, B is +1.8 % in block 1 (137.7 against 135.2) and −0.04 % in block 2 (137.65 against
137.7). This is within the 2 % regression bound fixed before the run.

Block 1 has two noisy cells, both reported as measured, not repeated:

- Its first arm was slower at 1 stream (132.7 tok/s, TTFT p50 452 ms).
- Its second arm's 4-stream cell (27.7 tok/s): every one of the 8 requests was slow, at 19–84 tok/s, with TTFT
  up to 1.5 s. Its cause was not identified.

At 4 streams in block 2, the arms differ by 0.1 tok/s.

**Vision-on text cost.** In one more lease, the candidate was launched with `--vision-weights` and then 10b4607 was
launched without vision, with the same client:

| Arm | 1 stream | 4 streams |
|---|---|---|
| candidate, vision on | 137.7 (110.0, 327) | 56.9 (164.0, 674) |
| 10b4607 | 137.6 (110.0, 328) | 57.0 (164.3, 669) |

**Limitations.**

- QET's references are 1017 weights; no 1214 QET references exist. On 1214 the exactness evidence is rank agreement
  and greedy equality with the pre-vision build.
- Image requests decode without speculative draft tokens, also under the default `d5`.
- The encoder fails the original direct BF16 aligner threshold on every image. It passes the f32 and noise-floor
  criteria.
- A prefix hit that stops before an image's end plus the 131-token lookback still encodes that image, as in the
  replay case.
- The throughput figures are from 2026-12-21, with throttle `none`, one Mac pair, thinking-mode prompts at 1 and 4
  streams. Other loads and power states are not measured.
- Not covered: overlapping an encode with an unrelated request's generation, and more than one image request in
  flight under the default decode.
