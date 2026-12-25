# Vision encoder in MLX (DeepSeek-V4.1-Flash-1214)

`crates/leo-rank/src/vision_encoder/` runs the checkpoint's vision tower (ViT, 32 blocks, 2D RoPE), its 3x3 aligner
and the packing of one image's span rows in MLX on rank 0. It mirrors the snapshot's own `inference/vision.py`
(`deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `8108c1f477ea07125394e8be834696f6f9b13cfe`) op for op and keeps its rounding
points. The weights come from `leo_weights::vision::VisionWeights` (the HF snapshot or its extracted vision
subset, on by default for 1214, rank 0 only). See [Vision serving](vision-serving.md) for the HTTP path and functional smoke.

## API

```rust
pub const PATCH_LEN: usize = 588;      // 3*14*14, (c, y, x) per patch
pub const MAX_SPAN_ROWS: usize = 1024; // the whole span, delimiters included

/// Rows of one image's span: n_llm_h * (n_llm_w + 1) + 2, with n_llm = ceil(n_vit / 3); None for an empty grid
/// or a count that overflows.
pub fn span_rows_len(n_vit_h: u32, n_vit_w: u32) -> Option<usize>;

impl VisionEncoder {
    /// Rank 0 only. Shape-checks every tensor; no compute.
    pub fn new(weights: &VisionWeights) -> anyhow::Result<Self>;
    /// patches: LE bf16 bytes [n_vit_h*n_vit_w, 588], row-major grid. Evaluated bf16 [span_rows_len, 5120]:
    /// START, then per grid row n_llm_w IMAGE rows + NEWLINE, then END.
    pub fn span_rows(&self, patches: &[u8], n_vit_h: u32, n_vit_w: u32) -> anyhow::Result<Array>;
    /// The aligner output alone, bf16 [n_llm_h*n_llm_w, 5120], lazy.
    pub fn encode(&self, patches: &[u8], n_vit_h: u32, n_vit_w: u32) -> anyhow::Result<Array>;
    /// The one forward path; `tap` sees the lazy stages "rope_cos", "rope_sin" (f32 [N,32]), "patch_embed",
    /// "block_0".."block_31", "vit_norm", "aligner".
    pub fn encode_with(&self, patches: &[u8], n_vit_h: u32, n_vit_w: u32,
                       tap: &mut dyn FnMut(&str, &Array) -> anyhow::Result<()>) -> anyhow::Result<Array>;
    /// Packs aligner rows with image_start / image_newline / image_end. Rejects non-bf16 rows, an empty grid and a
    /// span over MAX_SPAN_ROWS.
    pub fn pack(&self, image_rows: &Array, n_llm_h: u32, n_llm_w: u32) -> anyhow::Result<Array>;
}
```

Input is checked before any MLX work: a grid of at least 1x1, `patches.len() == n * 588 * 2`, and
`span_rows_len <= MAX_SPAN_ROWS` (which bounds the GPU work: at most 93x93 or 3x3063 patches). Errors name the
tensor whose shape does not match.

## Numerics

The reference runs on CPU torch in bf16 with fp32 accumulation. Leo keeps every rounding point; it never lowers
precision.

| Op | MLX form | Why |
|---|---|---|
| Linear with bias (patch_embed, wqkv, wo, aligner w1/w2) | `addmm(b, x, wᵀ)`, bf16 | One rounding after the f32 accumulate and the bias, like torch's CPU bf16 addmm (matmul then add would round twice) |
| Linear without bias (MLP w1, w2) | `matmul(x, wᵀ)` | |
| RMSNorm | `rms_norm(f32(x), f32(w), 1e-6)` then bf16 | The reference keeps an f32 weight and computes in f32 with one cast; MLX's bf16 kernel rounds before the weight multiply |
| 2D RoPE | Tables built on the CPU in f32 as torch does: `inv = 1/10000^(arange(0,32,2)/32)`, angles `[h·inv (16), w·inv (16)]` per patch, h outer; q, k in f32, `x1 = ..32`, `x2 = 32..`, `cat(x1·cos − x2·sin, x2·cos + x1·sin)` then bf16 | `fast::rope` cannot take 2D positions |
| Attention | qkv split in thirds, each [N,16,64]; `scaled_dot_product_attention(q, k, v, 0.125, no mask)` | Full bidirectional attention over one image |
| MLP | `h = x·w1ᵀ`; gate = h[:, :2816], up = h[:, 2816:]; SiLU in f32 then bf16; `·up` in bf16; `·w2ᵀ` | torch's SiLU computes in f32 and rounds once |
| Aligner | [N,1024] → [h,w,C], zero pad bottom/right to a multiple of 3, 3x3 windows to [H3·W3, 9C] (feature c·9+dy·3+dx, `F.unfold`'s order), addmm w1, exact GELU in f32 (`0.5x(1+erf(x/√2))`) then bf16, addmm w2 | `vision.py`'s `Aligner` |
| Packing | image rows → [H3,W3,5120], newline appended per row, flattened, START and END around | `[START] + ([IMAGE]·n_llm_w + [NEWLINE])·n_llm_h + [END]` |

Patches enter as bytes viewed as bf16 (bit-exact). The encoder does not start threads or evaluate between
blocks. Serving builds and evaluates it on rank 0's dedicated vision worker, separate from the decoder thread.

## Tests

| Layer | Where | Runs |
|---|---|---|
| Shim ops `erf`, `addmm` (single rounding) | leo-mlx op tests | `tools/check.sh` |
| RoPE tables, the 3x3 unfold, `pack` layout, a tiny-config forward against an f32 CPU reference, input errors, determinism | `vision_encoder/tests.rs` | `tools/check.sh`; focused: `tools/gpu-test.sh -p leo-rank --lib vision_encoder` |
| Real weights against the reference's per-stage dumps; max-grid memory and time | `vision_encoder/oracle_tests.rs` (`#[ignore]`, hardware) | only under `leoctl acquire`, below |

### Oracle dumps

The dumps come from the snapshot's own `vision.py` on CPU (torch 2.16.0, Pillow 13.0.0), driven by the reference
oracle's helpers (`import_official`, `load_args`, `synth_image`, `png_bytes`): for the synthetic images 60x40,
112x84 and 200x150 (the oracle's `stages` set) it writes per image

- `patches.bf16` ([N, 588] LE bf16), `meta.json` (n_vit, n_llm, stage shapes);
- every stage (`patch_embed`, `block_0`..`block_31`, `vit_norm`, `aligner`) as raw LE bf16 from the reference's own
  bf16 path (`<stage>.bf16`), checked against the oracle's recorded sha256 for every stage it lists;
- the same stages from a second pass in f32 (`torch.set_default_dtype(float32)`, the same bf16 weights and the same
  bf16 patches upcast; `<stage>.f32`): the truth both bf16 paths are measured against;
- `rope_cos.f32`, `rope_sin.f32` ([N, 32]);
- `noise_floor.json`: the reference's own bf16 noise floor per stage (below, "Reference noise floor"), written by
  the variant script in the appendix. `oracle_stages` requires it.

The script is listed in the appendix. It needs the snapshot's `inference/` and `encoding/` and the extracted vision
tensors (`vision.*`, `aligner.*`, `image_*`); about 15 s of CPU per image for the bf16 pass, under 1 s for f32
(2026-12-21, host-b).

### Pass criterion

Fixed before the first run:

- Every bf16 stage: `relF(leo, f32) <= 1.5 · relF(torch_bf16, f32) + 1e-3`, where `relF(a, b) = ‖a − b‖_F / ‖b‖_F`.
  Leo's bf16 path must be no less accurate than the reference's own bf16 path; CPU torch and Metal reduce in
  different orders, so bit equality is not expected past the first matmul.
- `aligner`: `relF(leo, torch_bf16) <= 3e-2` and every row's cosine to torch_bf16 `>= 0.999`.
- RoPE tables: max abs error `<= 1e-6` against the reference's f32 tables.
- `span_rows`: START, NEWLINE and END bit-equal to `image_start`, `image_newline`, `image_end`; the IMAGE rows
  bit-equal to `encode`'s output; the row count `n_llm_h · (n_llm_w + 1) + 2`.

The aligner bound (the second item) failed on every image (below). It was replaced, not loosened after looking at
Leo: a criterion derived only from the reference's own bf16 noise floor was written down and posted before any
variant result existed (2026-12-21), and the test now asserts it instead of the aligner bound (which it still prints
and reports):

- **2'.** For every bf16 stage s, with F(s) the largest relF and N(s) the largest count of rows with cosine below
  0.99 of the reference variants against the default torch-bf16 path: `relF(Leo, torch_bf16) <= 2 · F(s) + 1e-3`
  and `rows(cos(Leo, torch_bf16) < 0.99) <= 2 · N(s) + 2`. The variants are equally valid bf16 implementations of
  `vision.py` that differ only in reduction order or keep fp32 inside one op ("Reference noise floor"). Leo differs
  from torch in every op at once while each variant differs in one, hence the factor 2.

### Running the hardware test

Build on host-b: `cargo test -p leo-rank --lib --no-run` (note the test executable path). `tools/gpu-test.sh` does not
run ignored tests; they run under a scoped lease:

```
# host-b, the extracted vision subset (a directory holding vision_1214.safetensors)
leoctl acquire --hosts host-b --timed none --timeout 300 --duration 600 --purpose "vision encoder oracle" -- \
  env LEO_VISION_SNAPSHOT=<dir> LEO_VISION_ORACLE=<scratch>/oracle LEO_VISION_REPORT=<scratch>/report.json \
  <test exe> --ignored --exact vision_encoder::oracle_tests::oracle_stages --nocapture
# the same with ...::max_grid_memory_and_time (LEO_VISION_SNAPSHOT only): 93x93 and 3x3063 synthetic patches
```

On host-a the test runs against the pinned snapshot itself (`hf_snapshot` of the 1214 config). Copy the test
executable and the dumps to host-a first (rsync over the en4 alias; copying needs no lease). The command must run on
host-a through `leo lease-exec` with an offer of the grant, never over plain ssh: under
`leoctl acquire --hosts host-a --timed none ...`, a small script writes `{"host":0,"claim_ms":60000}` to the offer
descriptor in `$LEO_LEASE_OFFER`, reads one reply line, and writes only its `capability` object as the first line of
the standard input of `ssh -T -o BatchMode=yes <host-a> 'exec <host-a recorded leo> lease-exec --host 0 -- /bin/bash -c
<command>'`, keeping that standard input open until ssh returns (lease-exec stops its command when its standard input
ends). The recorded `leo` path is host-a's `<state>/install.txt`. The capability never goes into an argument, a file
or a log. The appendix lists the script. `LEO_VISION_SNAPSHOT` on host-a is the `hf_snapshot` directory of the 1214
config (revision `8108c1f4…`); `VisionWeights::load` reads only the 266 vision, aligner and image tensors from it.

The test prints, per image and stage, the errors against torch-bf16 (max abs, relF, minimum row cosine, fraction of
bit-equal bf16 elements) and against the f32 truth for both Leo and torch-bf16. For `block_12`, `block_31`,
`vit_norm` and `aligner` it also counts the rows whose cosine to the truth is below 0.99, for Leo and torch-bf16
and both, and lists the eight worst rows by Leo's cosine with torch-bf16's cosine on the same row and the truth
row's norm. `LEO_VISION_REPORT` gets all of it as JSON.

## Measured comparison

2026-12-21, host-a (M5 Ultra), the pinned 1214 snapshot through `VisionWeights::load`, the oracle dumps above (torch
2.16.0 CPU); `oracle_stages` under `leoctl acquire --hosts host-a --timed none` through `lease-exec`: two runs of a
first build of the test (the three small images, then 1920x1080), one of a second build (all four), and one of the
final build with the noise-floor criterion (all four, after the encoder's input-check changes); every stage number
they share is identical. Throttle state
`none` before and after every run. relF = `‖a − b‖_F / ‖b‖_F`; "exact" = bit-equal bf16 elements against
torch-bf16; bound = `1.5 · relF(torch_bf16, f32) + 1e-3`. Selected stages (the JSON report has all 35 per image):

| Image (n_vit) | Stage | relF vs torch-bf16 | min row cos vs torch-bf16 | exact | relF(Leo, f32) | relF(torch-bf16, f32) | bound | criterion 1 |
|---|---|---|---|---|---|---|---|---|
| 60x40 (32x48) | patch_embed | 2.1e-5 | 1.0000 | 99.96% | 1.60e-3 | 1.60e-3 | 3.39e-3 | pass |
| | block_0 | 2.24e-3 | 1.0000 | 69.3% | 4.82e-3 | 4.80e-3 | 8.21e-3 | pass |
| | block_11 | 1.11e-2 | 0.9988 | 19.6% | 1.65e-2 | 1.61e-2 | 2.52e-2 | pass |
| | block_12 | 2.12e-2 | 0.8466 | 18.5% | 3.13e-2 | 3.07e-2 | 4.70e-2 | pass |
| | block_15 | 2.11e-2 | 0.6872 | 15.7% | 3.13e-2 | 3.03e-2 | 4.64e-2 | pass |
| | block_31 | 4.26e-2 | 0.9922 | 11.4% | 9.73e-2 | 1.02e-1 | 1.54e-1 | pass |
| | vit_norm | 3.57e-2 | 0.9157 | 7.8% | 4.68e-2 | 5.48e-2 | 8.31e-2 | pass |
| | aligner | 2.23e-2 | 0.9930 | 11.9% | 2.85e-2 | 3.43e-2 | 5.25e-2 | pass |
| 112x84 (34x45) | patch_embed | 1.8e-5 | 1.0000 | 99.97% | 1.61e-3 | 1.61e-3 | 3.41e-3 | pass |
| | block_0 | 2.10e-3 | 1.0000 | 70.9% | 4.41e-3 | 4.41e-3 | 7.62e-3 | pass |
| | block_11 | 1.14e-2 | 0.9994 | 19.4% | 1.52e-2 | 1.59e-2 | 2.49e-2 | pass |
| | block_12 | 2.52e-2 | 0.5331 | 18.2% | 2.80e-2 | 2.80e-2 | 4.31e-2 | pass |
| | block_15 | 2.51e-2 | 0.8340 | 15.0% | 2.86e-2 | 2.79e-2 | 4.28e-2 | pass |
| | block_31 | 3.22e-2 | 0.1724 | 10.8% | 5.09e-2 | 4.89e-2 | 7.43e-2 | pass |
| | vit_norm | 9.81e-2 | 0.4357 | 7.3% | 1.17e-1 | 8.55e-2 | 1.29e-1 | pass |
| | aligner | 6.85e-2 | 0.7395 | 11.6% | 7.88e-2 | 5.35e-2 | 8.12e-2 | pass |
| 200x150 (34x45) | patch_embed | 2.9e-5 | 1.0000 | 99.97% | 1.61e-3 | 1.61e-3 | 3.42e-3 | pass |
| | block_0 | 1.99e-3 | 1.0000 | 71.7% | 4.23e-3 | 4.23e-3 | 7.34e-3 | pass |
| | block_11 | 1.13e-2 | 0.9996 | 19.6% | 1.44e-2 | 1.44e-2 | 2.26e-2 | pass |
| | block_12 | 2.35e-2 | 0.9759 | 18.7% | 3.10e-2 | 3.06e-2 | 4.70e-2 | pass |
| | block_15 | 2.32e-2 | 0.9863 | 15.5% | 3.11e-2 | 3.06e-2 | 4.69e-2 | pass |
| | block_31 | 8.03e-2 | −0.9791 | 11.4% | 8.80e-2 | 7.37e-2 | 1.12e-1 | pass |
| | vit_norm | 3.87e-2 | 0.2301 | 7.8% | 7.13e-2 | 5.85e-2 | 8.88e-2 | pass |
| | aligner | 2.45e-2 | 0.9626 | 12.0% | 4.37e-2 | 3.41e-2 | 5.21e-2 | pass |
| 1920x1080 (69x122) | patch_embed | 2e-5 | 1.0000 | 99.96% | 1.60e-3 | 1.60e-3 | 3.40e-3 | pass |
| | block_0 | 1.88e-3 | 1.0000 | 71.2% | 4.23e-3 | 4.23e-3 | 7.35e-3 | pass |
| | block_11 | 1.31e-2 | 0.9971 | 18.1% | 2.14e-2 | 2.13e-2 | 3.30e-2 | pass |
| | block_12 | 2.78e-2 | 0.7528 | 16.6% | 4.71e-2 | 4.84e-2 | 7.35e-2 | pass |
| | block_15 | 2.75e-2 | 0.7563 | 12.9% | 4.75e-2 | 4.86e-2 | 7.39e-2 | pass |
| | block_31 | 7.04e-2 | −0.9784 | 9.3% | 1.03e-1 | 1.04e-1 | 1.57e-1 | pass |
| | vit_norm | 5.61e-2 | 0.1387 | 6.4% | 1.07e-1 | 1.06e-1 | 1.60e-1 | pass |
| | aligner | 3.38e-2 | 0.8959 | 9.2% | 6.40e-2 | 6.35e-2 | 9.62e-2 | pass |

The 1920x1080 image is not in the oracle's recorded digests (its dumps are not checked against `stages.json`); the
other three are.

Result against the pre-registered criterion:

| Criterion | Result |
|---|---|
| 1. Every stage, `relF(Leo, f32) <= 1.5 · relF(torch_bf16, f32) + 1e-3` | **pass**: 4 images x 33 bf16 stages. Largest ratio relF(Leo, f32) / relF(torch_bf16, f32): 1.47 (112x84 aligner, 7.88e-2 against 5.35e-2), then 1.37 (112x84 vit_norm), 1.28 (200x150 aligner); 60x40's aligner is 0.83, 1920x1080's 1.01 |
| 2. `aligner`: `relF(Leo, torch_bf16) <= 3e-2` and min row cosine `>= 0.999` | **fail** on every image: relF 2.23e-2 / 6.85e-2 / 2.45e-2 / 3.38e-2, min row cosine 0.9930 / 0.7395 / 0.9626 / 0.8959 (60x40 / 112x84 / 200x150 / 1920x1080) |
| 3. RoPE tables, max abs `<= 1e-6` | **pass**: 5.96e-8 for every image |
| 4. `span_rows`: delimiters bit-equal, IMAGE rows bit-equal to `encode`, row count | **pass**: 189 / 194 / 194 / 968 rows |

Where the two bf16 paths part, per row against the f32 truth (rows with cosine below 0.99; the minimum cosine):

| Image | Stage | rows | Leo < 0.99 | torch-bf16 < 0.99 | both | Leo min cos | torch-bf16 min cos |
|---|---|---|---|---|---|---|---|
| 60x40 | block_12 | 1536 | 3 | 8 | 3 | 0.714 | 0.958 |
| | block_31 | 1536 | 1 | 2 | 1 | −0.982 | −0.980 |
| | vit_norm | 1536 | 18 | 25 | 12 | 0.080 | 0.176 |
| | aligner | 176 | 0 | 2 | 0 | 0.993 | 0.978 |
| 112x84 | block_12 | 1530 | 6 | 7 | 5 | 0.498 | 0.656 |
| | block_31 | 1530 | 7 | 6 | 6 | −0.977 | −0.978 |
| | vit_norm | 1530 | 26 | 29 | 22 | 0.154 | 0.152 |
| | aligner | 180 | 3 | 3 | 2 | 0.726 | 0.917 |
| 200x150 | block_12 | 1530 | 4 | 4 | 3 | 0.911 | 0.800 |
| | block_31 | 1530 | 8 | 4 | 4 | −0.980 | −0.978 |
| | vit_norm | 1530 | 23 | 18 | 13 | 0.106 | 0.055 |
| | aligner | 180 | 3 | 2 | 2 | 0.900 | 0.974 |
| 1920x1080 | block_12 | 8418 | 43 | 31 | 26 | 0.328 | 0.408 |
| | block_31 | 8418 | 41 | 40 | 28 | −0.979 | −0.979 |
| | vit_norm | 8418 | 339 | 369 | 251 | 0.065 | 0.137 |
| | aligner | 943 | 29 | 25 | 19 | 0.713 | 0.714 |

The bad rows are few and mostly the same for both paths. They are the tower's massive-activation tokens: at
block_31 the worst rows' truth norms are 250–470 against a median of about 160 (e.g. 60x40 patch 977, 112x84 patch
108, 200x150 patches 843 and 1380, 1920x1080 patch 1500), and on those both bf16 paths point the opposite way from
the truth (cosine about −0.98): these tokens are fragile under any bf16 rounding, not only Leo's. The final RMSNorm
scales them down (row norm about 0.1 against a median of 0.15), and the aligner mixes them into their 3x3 window.
On single rows one bf16 path can be worse than the other in either direction: 112x84's worst aligner row (row 4,
window rows 0–2, columns 12–14) contains patch 57, where Leo's block_31 cosine to the truth is −0.40 and
torch-bf16's 0.72; on 200x150 patch 1373 it is −0.98 for Leo and 1.00 for torch-bf16, and 1920x1080 patches 3103
and 4137 go the same way, while 60x40 patch 15 and 112x84 patch 68 at block_12 go the other (Leo 0.71 / 0.66,
torch-bf16 0.98 / 0.99). Up to block_11 Leo's error against the truth equals torch-bf16's within 5% on every image
(within 1% through block_10); the paths part at block_12, where single elements of a few tokens differ by up to
28–47 between the two.

### Reference noise floor and criterion 2'

2026-12-21, host-b CPU, torch 2.16.0, the same weights and bf16 patches as the dumps. Each variant reruns the
reference forward in bf16 and is compared with the default torch-bf16 dump at every stage:

- `threads1`: `torch.set_num_threads(1)` (small images only; 1920x1080 would take hours);
- `sdpa_math`: attention through `SDPBackend.MATH` instead of the default CPU kernel;
- `attn_f32`: QKᵀ, softmax and P·V in fp32 with one rounding to bf16, as a fused attention kernel keeps it;
- `linear_chunked`: every `nn.Linear` as bf16 inputs with fp32 accumulation over K in chunks of 128, the bias added
  in fp32 and one rounding (another summation order of the same op).

A rerun of the default path is bit-identical to the dumps, and so is `threads1` (torch's CPU kernels here do not
depend on the thread count). The other three move away from the default path about as far as Leo does:

| Image | Stage | sdpa_math | attn_f32 | linear_chunked | F (max) | Leo | bound 2F+1e-3 | N (rows < 0.99) | Leo rows | bound 2N+2 |
|---|---|---|---|---|---|---|---|---|---|---|
| 60x40 | patch_embed | 0 | 0 | 9.1e-6 | 9.1e-6 | 2.2e-5 | 1.02e-3 | 0 | 0 | 2 |
| | block_0 | 1.75e-3 | 1.75e-3 | 8.6e-4 | 1.75e-3 | 2.24e-3 | 4.49e-3 | 0 | 0 | 2 |
| | block_11 | 1.05e-2 | 1.02e-2 | 9.9e-3 | 1.05e-2 | 1.11e-2 | 2.21e-2 | 0 | 0 | 2 |
| | block_12 | 1.68e-2 | 1.64e-2 | 1.46e-2 | 1.68e-2 | 2.12e-2 | 3.47e-2 | 4 | 3 | 10 |
| | block_31 | 5.41e-2 | 8.20e-2 | 6.11e-2 | 8.20e-2 | 4.26e-2 | 1.65e-1 | 2 | 0 | 6 |
| | vit_norm | 3.07e-2 | 3.20e-2 | 2.61e-2 | 3.20e-2 | 3.57e-2 | 6.51e-2 | 8 | 15 | 18 |
| | aligner | 1.97e-2 | 1.95e-2 | 1.51e-2 | 1.97e-2 | 2.23e-2 | 4.04e-2 | 0 | 0 | 2 |
| 112x84 | patch_embed | 0 | 0 | 9.8e-6 | 9.8e-6 | 1.8e-5 | 1.02e-3 | 0 | 0 | 2 |
| | block_0 | 1.74e-3 | 1.74e-3 | 8.6e-4 | 1.74e-3 | 2.10e-3 | 4.48e-3 | 0 | 0 | 2 |
| | block_11 | 1.07e-2 | 1.10e-2 | 9.9e-3 | 1.10e-2 | 1.14e-2 | 2.30e-2 | 0 | 0 | 2 |
| | block_12 | 1.81e-2 | 1.93e-2 | 1.94e-2 | 1.94e-2 | 2.52e-2 | 3.99e-2 | 7 | 5 | 16 |
| | block_31 | 4.44e-2 | 4.61e-2 | 3.44e-2 | 4.61e-2 | 3.22e-2 | 9.33e-2 | 8 | 4 | 18 |
| | vit_norm | 9.10e-2 | 9.23e-2 | 7.47e-2 | 9.23e-2 | 9.81e-2 | 1.86e-1 | 17 | 12 | 36 |
| | aligner | 5.94e-2 | 6.24e-2 | 4.68e-2 | 6.24e-2 | 6.85e-2 | 1.26e-1 | 3 | 2 | 8 |
| 200x150 | patch_embed | 0 | 0 | 2.2e-5 | 2.2e-5 | 3.0e-5 | 1.04e-3 | 0 | 0 | 2 |
| | block_0 | 1.72e-3 | 1.72e-3 | 9.2e-4 | 1.72e-3 | 1.99e-3 | 4.45e-3 | 0 | 0 | 2 |
| | block_11 | 1.10e-2 | 1.06e-2 | 9.9e-3 | 1.10e-2 | 1.13e-2 | 2.31e-2 | 0 | 0 | 2 |
| | block_12 | 2.50e-2 | 1.91e-2 | 2.50e-2 | 2.50e-2 | 2.35e-2 | 5.11e-2 | 3 | 1 | 8 |
| | block_31 | 5.36e-2 | 4.33e-2 | 4.74e-2 | 5.36e-2 | 8.03e-2 | 1.08e-1 | 1 | 2 | 4 |
| | vit_norm | 5.07e-2 | 2.78e-2 | 2.78e-2 | 5.07e-2 | 3.87e-2 | 1.02e-1 | 5 | 9 | 12 |
| | aligner | 2.56e-2 | 1.67e-2 | 1.64e-2 | 2.56e-2 | 2.44e-2 | 5.23e-2 | 1 | 1 | 4 |
| 1920x1080 | patch_embed | 0 | 0 | 1.7e-5 | 1.7e-5 | 1.6e-5 | 1.03e-3 | 0 | 0 | 2 |
| | block_0 | 1.42e-3 | 1.42e-3 | 8.1e-4 | 1.42e-3 | 1.88e-3 | 3.85e-3 | 0 | 0 | 2 |
| | block_11 | 1.12e-2 | 1.12e-2 | 1.01e-2 | 1.12e-2 | 1.31e-2 | 2.35e-2 | 0 | 0 | 2 |
| | block_12 | 2.49e-2 | 2.42e-2 | 2.02e-2 | 2.49e-2 | 2.78e-2 | 5.09e-2 | 26 | 15 | 54 |
| | block_31 | 5.00e-2 | 5.52e-2 | 3.67e-2 | 5.52e-2 | 7.04e-2 | 1.11e-1 | 7 | 12 | 16 |
| | vit_norm | 4.44e-2 | 4.97e-2 | 4.06e-2 | 4.97e-2 | 5.61e-2 | 1.00e-1 | 66 | 96 | 134 |
| | aligner | 2.62e-2 | 2.97e-2 | 2.41e-2 | 2.97e-2 | 3.38e-2 | 6.05e-2 | 6 | 6 | 14 |

The variant columns are relF against torch-bf16 (`threads1` is 0 everywhere and left out). Every variant's aligner
also misses the original aligner bound: minimum row cosine to torch-bf16 0.880 (`sdpa_math`, 112x84), 0.883
(`attn_f32`, 112x84), 0.927 (`linear_chunked`, 112x84); relF up to 6.2e-2.

**Result of 2' (host-a, 2026-12-21, final build of the test, all four images): pass at every stage of every image.**
The closest stages: relF at 0.74 of its bound (200x150 block_31), rows at 0.83 of its bound (60x40 vit_norm, 15
against 18). Over blocks 0–31 Leo's relF against torch-bf16 is 0.52–1.5x the largest single variant's, which is
what one expects of a path that differs from torch in every op while each variant differs in one. As a sensitivity
check, not the verdict: without `attn_f32` in the floor, one stage would fail (60x40 vit_norm, 15 rows against a bound
of 14); everything else still passes. Criterion 1 passed again in the same run.

## Memory and time

Same runs. `span_rows` timed from the call to the end of `eval`, after `memory::reset_peak()`; peak and active are
MLX's allocator counters and include the 0.97 GB of resident vision weights. "First" is the first call in the test
process, "warm" the second call with the same grid.

| Grid (n_vit) | Patches | Span rows | First (s) | Warm (s) | Peak (GB) | Active after (GB) |
|---|---|---|---|---|---|---|
| 32x48 (60x40) | 1536 | 189 | 0.049 | 0.026 | 2.28 | 0.99 |
| 34x45 (112x84, 200x150) | 1530 | 194 | 0.042 | 0.027 | 2.28 | 0.99 |
| 69x122 (1920x1080) | 8418 | 968 | 0.258 | 0.231 | 2.38 | 1.07 |
| 93x93 (synthetic) | 8649 | 994 | 0.269 | 0.240 | 2.20 | 0.98 |
| 3x3063 (synthetic) | 9189 | 1024 | 0.280 | 0.268 | 2.28 | 1.08 |

The very first call of a fresh build on host-a took 0.52 s (Metal pipeline creation); later processes 0.04–0.05 s.
The transient peak is about 1.2–1.4 GB above the weights at every grid, so attention does not materialise an N² f32
score matrix (that would be 5.4 GB for 9189 patches). The whole `oracle_stages` process (weights, every stage kept for
the comparison, host copies) peaked at a 3.5 GB footprint for the small images and 3.8 GB for 1920x1080;
`max_grid_memory_and_time` at 4.5 GB. Lease occupancy per run on host-a: 9–14 s.

## Failures and deviations

- **Criterion 2 failed** (aligner against torch-bf16 within relF 3e-2 and row cosine 0.999) on all four images; it
  was fixed before the first run and its failure stands. torch-bf16 itself misses it against the f32 truth (aligner
  relF 3.4e-2 / 5.3e-2 / 3.4e-2 / 6.3e-2, minimum row cosine 0.978 / 0.917 / 0.974 / 0.714), and the reference's own
  equally valid bf16 variants miss it against torch-bf16 ("Reference noise floor"): the bound sits below the
  reference's bf16 noise. It was replaced by criterion 2', derived from that noise floor before its results were
  known; 2' passes everywhere. Criterion 1, which measures both paths against the truth, passes everywhere; the
  evidence above points to bf16 sensitivity on a few massive-activation tokens, not to a layout or rounding-point
  error (those would show from patch_embed or block_0 on, where Leo is 99.96% and about 70% bit-equal to
  torch-bf16).
- 112x84 is the closest to criterion 1's bound: Leo's aligner error against the truth is 1.47x torch-bf16's
  (bound 1.5x + 1e-3) and vit_norm's 1.37x. Across the four images the ratio goes both ways (0.83x to 1.47x). The
  attention's rounding is one candidate: the reference with fp32 attention (`attn_f32`) moves 6.2e-2 away from
  torch-bf16 at 112x84's aligner, close to Leo's 6.9e-2. No f32-attention run of Leo itself was made.
- The comparison ran on host-a only. A host-b run with the extracted vision subset was queued first and stopped
  before it was admitted (the host was busy); host-a, the required host, ran the real snapshot.
- Not covered by the stage comparison: images through the full serving path (see the separate
  [functional smoke](vision-serving.md#functional-smoke)) and preprocessing (`leo-vision`'s own patch fixtures).

## Appendix: dump script

Run with the oracle's venv (torch 2.16.0, Pillow 13.0.0, safetensors):
`python dump_stages.py --oracle-py <oracle.py> --stages-json <fixtures/stages.json> --snapshot <snapshot> --weights <vision subset .safetensors> --out <scratch>/oracle`.

```python
#!/usr/bin/env python3
"""Per-stage oracle dumps for the MLX vision encoder comparison.

Runs the snapshot's own inference/vision.py (via tools/vision_reference/oracle.py helpers) on CPU, twice:
  1. bf16 (the reference path, as oracle.py `stages`): every stage written as raw LE bf16 (<stage>.bf16);
     its sha256 must equal the recorded fixtures/stages.json for every listed stage.
  2. f32 (weights upcast, the same bf16 patches upcast): every stage written as raw LE f32 (<stage>.f32), the truth.
RoPE tables are f32 [N, 32] (rope_cos.f32, rope_sin.f32). patches.bf16 is [N, 588] (c, y, x per patch).

    dump_stages.py --oracle-py DIR/oracle.py --stages-json DIR/fixtures/stages.json \
        --snapshot SNAP --weights W.safetensors --out OUT [--sizes 60x40,112x84,200x150] [--no-check]
"""
import argparse, hashlib, importlib.util, json, os, sys, time

p = argparse.ArgumentParser()
p.add_argument("--oracle-py", required=True)
p.add_argument("--stages-json", required=True)
p.add_argument("--snapshot", required=True)
p.add_argument("--weights", required=True)
p.add_argument("--out", required=True)
p.add_argument("--sizes", default="60x40,112x84,200x150")
p.add_argument("--no-check", action="store_true", help="sizes not in stages.json (no digest to check)")
a = p.parse_args()

spec = importlib.util.spec_from_file_location("oracle", a.oracle_py)
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)

import torch
from safetensors.torch import load_file

ip, vis = oracle.import_official(a.snapshot)
args = oracle.load_args(a.snapshot)
sd = load_file(a.weights)
recorded = {(s["width"], s["height"]): s for s in json.load(open(a.stages_json))["stages"]}


def build(dtype):
    torch.set_default_dtype(dtype)
    tower, aligner = vis.ViT(args), vis.Aligner(args)
    tower.load_state_dict({k[7:]: v for k, v in sd.items() if k.startswith("vision.")})
    aligner.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("aligner.")})
    tower.eval(); aligner.eval()
    return tower, aligner


def raw(t):
    t = t.detach().cpu().contiguous()
    return t.view({torch.bfloat16: torch.int16, torch.float32: torch.int32}[t.dtype]).numpy().tobytes()


def run(tower, aligner, patches, nvh, nvw, dtype):
    """Yields (name, tensor) in forward order, exactly the oracle's stage calls."""
    with torch.inference_mode():
        x = tower.patch_embed(patches.to(dtype)); yield "patch_embed", x
        vis.get_vision_cos_sin.cache_clear()
        cos, sin = vis.get_vision_cos_sin(nvh, nvw, tower.rope_dim, tower.rope_theta)
        yield "rope_cos", cos.reshape(cos.shape[0], -1); yield "rope_sin", sin.reshape(sin.shape[0], -1)
        for i, b in enumerate(tower.blocks):
            x = b(x, cos, sin); yield f"block_{i}", x
        x = tower.norm(x); yield "vit_norm", x
        yield "aligner", aligner(x, nvh, nvw)


os.makedirs(a.out, exist_ok=True)
images = []
models = {torch.bfloat16: build(torch.bfloat16), torch.float32: build(torch.float32)}
for size in a.sizes.split(","):
    w, h = map(int, size.split("x"))
    png = oracle.png_bytes(oracle.synth_image(w, h))
    torch.set_default_dtype(torch.bfloat16)
    patches, nvh, nvw, nlh, nlw = ip.load_image({"data": png}, args)
    d = os.path.join(a.out, f"{w}x{h}")
    os.makedirs(d, exist_ok=True)
    n = nvh * nvw
    assert patches.dtype == torch.bfloat16 and tuple(patches.shape) == (n, 3, 14, 14)
    open(os.path.join(d, "patches.bf16"), "wb").write(raw(patches.reshape(n, 588)))
    meta = dict(width=w, height=h, png_sha256=oracle.sha(png), n_vit=[nvh, nvw], n_llm=[nlh, nlw], stages={})
    ref = recorded.get((w, h))
    if not a.no_check:
        assert ref is not None, f"{w}x{h} not in stages.json"
        assert ref["n_vit"] == [nvh, nvw] and ref["n_llm"] == [nlh, nlw]
        assert ref["patches"]["sha256"] == oracle.sha(raw(patches)), "patches digest"
    checked = []
    for dtype, ext in ((torch.bfloat16, "bf16"), (torch.float32, "f32")):
        t0 = time.time()
        tower, aligner = models[dtype]
        torch.set_default_dtype(dtype)
        for name, t in run(tower, aligner, patches, nvh, nvw, dtype):
            b = raw(t)
            is_rope = name.startswith("rope_")
            if is_rope and ext == "bf16":
                assert t.dtype == torch.float32
                fname = f"{name}.f32"  # the tables are f32 in both passes; keep the bf16 pass's copy
            elif is_rope:
                continue
            else:
                assert t.dtype == dtype, (name, t.dtype)
                fname = f"{name}.{ext}"
            open(os.path.join(d, fname), "wb").write(b)
            e = meta["stages"].setdefault(name, dict(shape=list(t.shape)))
            e["f32" if (ext == "f32" or is_rope) else "bf16"] = fname
            if ext == "bf16" and not a.no_check and name in ref:
                # stages.json digests rope as [N,1,32]: same bytes as [N,32].
                assert ref[name]["sha256"] == oracle.sha(b), f"{w}x{h} {name}: digest differs from stages.json"
                checked.append(name)
        meta[f"cpu_seconds_{ext}"] = round(time.time() - t0, 1)
    meta["checked_against_stages_json"] = checked
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    images.append(dict(dir=f"{w}x{h}", n_vit=[nvh, nvw], n_llm=[nlh, nlw], checked=checked))
    print(f"{w}x{h}: n_vit {nvh}x{nvw}, n_llm {nlh}x{nlw}, checked {checked}, "
          f"cpu bf16 {meta['cpu_seconds_bf16']}s f32 {meta['cpu_seconds_f32']}s", flush=True)

index_path = os.path.join(a.out, "index.json")
old = json.load(open(index_path))["images"] if os.path.exists(index_path) else []
keep = [i for i in old if i["dir"] not in {x["dir"] for x in images}]
json.dump(dict(torch=torch.__version__, images=keep + images), open(index_path, "w"), indent=1)
```

The host-a dispatch, run on host-b as
`leoctl acquire --hosts host-a --timed none --timeout 600 --duration 300 --purpose "vision encoder oracle" -- ./run-on-a.sh '<command>'`
(`<host-a>` is host-a's en4 ssh alias):

```bash
#!/bin/bash
# Runs one command on host-a (leo.toml rank 0) under the current grant, through lease-exec.
# The capability is only ever written to ssh's standard input.
set -euo pipefail
script=${1:?usage: run-on-a.sh '<bash script>'}
alias=<host-a>
host=0
fd=${LEO_LEASE_OFFER:?not under leoctl acquire --hosts}

leo=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$alias" "awk '\$1==\"file\" && \$2==\"leo\" {print \$NF}' ~/.local/state/leo/install.txt")
[ -n "$leo" ] || { echo "run-on-a: no recorded leo on $alias" >&2; exit 2; }

printf '{"host":%d,"claim_ms":60000}\n' "$host" >&"$fd"
IFS= read -r -t 20 reply <&"$fd" || { echo "run-on-a: no offer reply" >&2; exit 2; }
if jq -e 'has("refused")' >/dev/null <<<"$reply"; then
  echo "run-on-a: refused: $(jq -r .refused <<<"$reply")" >&2; exit 2
fi
cap=$(jq -c '.capability // empty' <<<"$reply")
reply=
[ -n "$cap" ] || { echo "run-on-a: offer without a capability" >&2; exit 2; }

q=$(printf '%q' "$script")
pidf=$(mktemp "${TMPDIR:-/tmp}/run-on-a.XXXXXX")
# ssh's stdin: the capability line, then held open by a sleep whose pid goes to $pidf, so it can be stopped
# once ssh returns (lease-exec stops its command when its stdin ends)
set +e
ssh -T -o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=QUIET -o ServerAliveInterval=15 \
  -o ServerAliveCountMax=3 "$alias" "exec '$leo' lease-exec --host $host -- /bin/bash -c $q" \
  < <(printf '%s\n' "$cap"; exec /bin/sh -c 'echo $$ >"$1"; exec sleep 1200' sh "$pidf")
rc=$?
set -e
cap=
[ -s "$pidf" ] && kill "$(cat "$pidf")" 2>/dev/null || true
rm -f "$pidf"
exit $rc
```

A first version kept ssh's standard input open with a background pipeline (`{ printf ...; sleep & wait; } | ssh ...
&`, then `wait` on ssh's pid) under macOS's bash 3.2; its dry run held the grant until `--duration` ran out (120 s
instead of about 1 s), most likely because the wait covered the whole pipeline. The process substitution above
returns as soon as ssh does.

The noise-floor variants (`--variant default|threads1|sdpa_math|attn_f32|linear_chunked`, one process each, the same
arguments as the dump script plus `--dumps <scratch>/oracle --out <variant>.json`), then `make_floor.py <scratch>/oracle
<variant>.json...` writes each image's `noise_floor.json` (the `default` report is the determinism check and is not
part of the floor):

```python
#!/usr/bin/env python3
"""Noise floor of the reference's own bf16 path: rerun vision.py's ViT/Aligner in bf16 on CPU under variants that only
change reduction order (or keep more precision inside one op), and compare every stage with the default torch-bf16
dump (<stage>.bf16) and the f32 truth (<stage>.f32), with the same metrics as the Leo test.

    variants.py --oracle-py ORACLE --snapshot SNAP --weights W --dumps DIR --variant NAME [--sizes ...] --out F
variants: default, threads1, sdpa_math, attn_f32, linear_chunked
"""
import argparse, importlib.util, json, os, time
import numpy as np

p = argparse.ArgumentParser()
for a in ("--oracle-py", "--snapshot", "--weights", "--dumps", "--variant", "--out"):
    p.add_argument(a, required=True)
p.add_argument("--sizes", default="60x40,112x84,200x150")
a = p.parse_args()

spec = importlib.util.spec_from_file_location("oracle", a.oracle_py)
oracle = importlib.util.module_from_spec(spec); spec.loader.exec_module(oracle)
import torch
import torch.nn.functional as F
from torch import nn
from safetensors.torch import load_file

ip, vis = oracle.import_official(a.snapshot)
args = oracle.load_args(a.snapshot)
torch.set_default_dtype(torch.bfloat16)
sd = load_file(a.weights)
tower, aligner = vis.ViT(args), vis.Aligner(args)
tower.load_state_dict({k[7:]: v for k, v in sd.items() if k.startswith("vision.")})
aligner.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("aligner.")})
tower.eval(); aligner.eval()

v = a.variant
if v == "threads1":
    torch.set_num_threads(1)
elif v == "attn_f32":
    # attention with fp32 scores, softmax and P@V, one rounding to bf16 (what a fused kernel keeps)
    def fwd(self, x, cos, sin):
        n = x.size(0)
        q, k, vv = (t.view(n, self.n_heads, self.head_dim) for t in self.wqkv(x).chunk(3, dim=-1))
        q = vis.apply_rotary(q, cos, sin); k = vis.apply_rotary(k, cos, sin)
        q, k, vv = (t.transpose(0, 1).float() for t in (q, k, vv))
        s = (q @ k.transpose(-1, -2)) * self.head_dim ** -0.5
        o = (s.softmax(-1) @ vv).to(torch.bfloat16)
        return self.wo(o.transpose(0, 1).reshape(n, -1))
    vis.Attention.forward = fwd
elif v == "linear_chunked":
    # every linear as bf16 inputs, fp32 accumulation over K in chunks of 128 (another summation order), + bias, one
    # rounding
    def lin(self, x):
        w = self.weight
        acc = None
        for c in range(0, w.shape[1], 128):
            part = x[:, c:c + 128].float() @ w[:, c:c + 128].float().T
            acc = part if acc is None else acc + part
        if self.bias is not None:
            acc = acc + self.bias.float()
        return acc.to(torch.bfloat16)
    nn.Linear.forward = lin
elif v != "default" and v != "sdpa_math":
    raise SystemExit(f"unknown variant {v}")


def run(patches, nvh, nvw):
    with torch.inference_mode():
        x = tower.patch_embed(patches); yield "patch_embed", x
        vis.get_vision_cos_sin.cache_clear()
        cos, sin = vis.get_vision_cos_sin(nvh, nvw, tower.rope_dim, tower.rope_theta)
        for i, b in enumerate(tower.blocks):
            x = b(x, cos, sin); yield f"block_{i}", x
        x = tower.norm(x); yield "vit_norm", x
        yield "aligner", aligner(x, nvh, nvw)


def bf16_file(path):
    raw = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
    return raw.view(np.float32)


def metrics(x, r, cols):
    x = x.reshape(-1, cols).astype(np.float64); r = r.reshape(-1, cols).astype(np.float64)
    d = x - r
    relf = float(np.sqrt((d * d).sum() / (r * r).sum()))
    xx = np.sqrt((x * x).sum(1)); rr = np.sqrt((r * r).sum(1))
    cos = (x * r).sum(1) / np.where(xx * rr == 0, 1, xx * rr)
    cos = np.where((xx == 0) & (rr == 0), 1.0, cos)
    return dict(rel_f=relf, max_abs=float(np.abs(d).max()), min_row_cos=float(cos.min()),
                rows_below_099=int((cos < 0.99).sum()), rows=int(len(cos)),
                exact=None), cos


out = {"variant": v, "torch": torch.__version__, "threads": torch.get_num_threads(), "images": []}
for size in a.sizes.split(","):
    w, h = map(int, size.split("x"))
    png = oracle.png_bytes(oracle.synth_image(w, h))
    patches, nvh, nvw, nlh, nlw = ip.load_image({"data": png}, args)
    d = os.path.join(a.dumps, f"{w}x{h}")
    t0 = time.time()
    stages = []
    if v == "sdpa_math":
        from torch.nn.attention import sdpa_kernel, SDPBackend
        ctx = sdpa_kernel(SDPBackend.MATH)
    else:
        import contextlib
        ctx = contextlib.nullcontext()
    with ctx:
        for name, t in run(patches, nvh, nvw):
            assert t.dtype == torch.bfloat16
            x = t.float().numpy()
            cols = x.shape[-1]
            tb = bf16_file(os.path.join(d, f"{name}.bf16"))
            truth = np.fromfile(os.path.join(d, f"{name}.f32"), dtype=np.float32)
            vs_tb, _ = metrics(x, tb, cols)
            vs_tb["exact"] = float((t.contiguous().view(torch.int16).numpy().reshape(-1).astype(np.uint16)
                                    == np.fromfile(os.path.join(d, f"{name}.bf16"), dtype=np.uint16)).mean())
            vs_truth, _ = metrics(x, truth, cols)
            stages.append(dict(stage=name, vs_torch_bf16=vs_tb, vs_f32=vs_truth))
    secs = time.time() - t0
    out["images"].append(dict(image=f"{w}x{h}", seconds=round(secs, 1), stages=stages))
    al = stages[-1]
    print(f"{v} {w}x{h} {secs:.0f}s: aligner vs torch-bf16 relF {al['vs_torch_bf16']['rel_f']:.3e} "
          f"cos {al['vs_torch_bf16']['min_row_cos']:.4f} exact {al['vs_torch_bf16']['exact']:.3f}; "
          f"block_0 exact {stages[1]['vs_torch_bf16']['exact']:.3f}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
```

```python
#!/usr/bin/env python3
"""noise_floor.json per image from the variant reports: per stage, the max over variants of relF(V, torch_bf16) and
of the count of rows with cos(V, torch_bf16) < 0.99. Usage: make_floor.py DUMPS_DIR VARIANT_JSON..."""
import json, os, sys

dumps, files = sys.argv[1], sys.argv[2:]
floor = {}
for f in files:
    r = json.load(open(f))
    if r["variant"] == "default":
        continue
    for img in r["images"]:
        fl = floor.setdefault(img["image"], {})
        for s in img["stages"]:
            e = fl.setdefault(s["stage"], {"rel_f": 0.0, "rows_below_099": 0, "by_variant": {}})
            t = s["vs_torch_bf16"]
            e["rel_f"] = max(e["rel_f"], t["rel_f"])
            e["rows_below_099"] = max(e["rows_below_099"], t["rows_below_099"])
            e["by_variant"][r["variant"]] = {"rel_f": t["rel_f"], "rows_below_099": t["rows_below_099"],
                                            "min_row_cos": t["min_row_cos"], "exact": t["exact"]}
for img, fl in floor.items():
    d = os.path.join(dumps, img)
    assert os.path.isdir(d), d
    json.dump(fl, open(os.path.join(d, "noise_floor.json"), "w"), indent=1)
    print(img, "variants", sorted(next(iter(fl.values()))["by_variant"]))
```
