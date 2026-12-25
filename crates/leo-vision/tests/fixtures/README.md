# Reference fixtures

Outputs of the vision reference oracle (`tools/vision_reference/oracle.py`, documented in
`docs/vision-reference.md`), which runs DeepSeek-V4.1-Flash-1214's own preprocessing with Pillow 13.0.0 and
torch 2.16.0:

- `stages_patches.json`: from `tools/vision_reference/fixtures/stages.json`, only what this crate produces: for each
  of the three synthetic images (`synth_image(w, h)`, ported in `tests/reference.rs`), its grids and the `patches`
  digest (shape, dtype, sha256 of the little-endian bf16 bytes, first values). The later stages belong to the encoder.
- `palette_120x90.png`: the `palette_120x90` input of `patch_inputs()`, made by Pillow 13.0.0's adaptive quantizer,
  which the test does not reimplement; its sha256 equals the fixture's `png_sha256`.
- `expand.json`: from `tools/vision_reference/fixtures/expand.json`, the `chat` case without its prompt text and
  full-token hash (the test builds the 15-token prompt from its first ids and the placeholder positions).

The tests read two of the oracle's outputs where it keeps them, in `tools/vision_reference/fixtures/`:

- `plan.json`: the reference config and 20 grid plans.
- `patches.json`: grids and patch digests of the oracle's `patch_inputs()` (RGB images from 1x1 to 3000x100,
  downscales and over-cap extremes; RGBA, 32-colour palette and gray PNGs), each with the sha256 of its PNG file.

Not from the reference, generated locally with Pillow 13.0.0 (which bundles libjpeg-turbo 3.2.0):

- the two sha256 values in `tests/reference.rs`'s `pad_matches_pillow`: `ImageOps.pad` of `synth_image`, for cases
  the reference inputs do not reach;
- `jpeg/`: JPEG files and, in `tests/decode.rs`'s `PILLOW_JPEG`, the sha256 of Pillow's
  `Image.open(…).convert("RGB")` of each. Pillow wrote the `synth_*` files from `synth_image` (`save(…, "JPEG",
  quality=…, subsampling=…, progressive=…)`, as their names say; the gray one from `convert("L")`); jpeg-encoder
  0.7.1 wrote `37x129_411_separate_scans.jpg` (4:1:1, quality 92, restart interval 3), whose components come in
  separate scans. No patch values are recorded for them: the step from RGB to patches is pinned by the reference
  fixtures above. The 1x1 file decodes to the same pixel as the oracle's `rgb_1x1` input, so its test compares its
  patches with that entry of the oracle's `patches.json`.

## WebP inputs

`webp/` contains synthetic images encoded by Pillow 13.0.0 with libwebp 1.6.0.
The three opaque lossy images use the simple `VP8 ` layout, the lossy alpha
image uses `VP8X` + `ALPH` + `VP8 `, and the two lossless images use `VP8L`.
The metadata image has ICC and EXIF chunks (Little CMS 2.19 for the sRGB
profile). The two-frame lossless animation is a rejection fixture.

The still-image references in `tests/vision_webp.rs` are based on Pillow's
packed RGB bytes, without compositing alpha or applying the ICC profile. To
reproduce the files and print the RGB SHA-256 digests, run from the repository root:

```sh
PYTHONPATH=tools/vision_reference uv run --no-project --with pillow==13.0.0 \
  python -B - crates/leo-vision/tests/fixtures/webp <<'PY'
from hashlib import sha256
from pathlib import Path
from sys import argv

from PIL import Image, ImageCms, __version__, features
from oracle import synth_image

assert __version__ == "13.0.0"
assert features.version("webp") == "1.6.0"
assert features.version("littlecms2") == "2.19"
out = Path(argv[1])
out.mkdir(parents=True, exist_ok=True)


def with_alpha(w, h):
    img = synth_image(w, h)
    alpha = bytes((0, 73, 255)[(x + 2 * y) % 3] for y in range(h) for x in range(w))
    img.putalpha(Image.frombytes("L", (w, h), alpha))
    return img


def save(name, img, **kwargs):
    path = out / name
    img.save(path, "WEBP", **kwargs)
    with Image.open(path) as decoded:
        digest = "animated" if decoded.is_animated else sha256(decoded.convert("RGB").tobytes()).hexdigest()
        print(f"| `{name}` | {path.stat().st_size} | {digest} |")


save("synth_61x43_q90.webp", synth_image(61, 43), quality=90)
save("synth_1x1_q95.webp", synth_image(1, 1), quality=95)
save("synth_200x150_q75_m6.webp", synth_image(200, 150), quality=75, method=6)
save("synth_37x29_alpha_q90.webp", with_alpha(37, 29), quality=90, exact=True)
save("synth_33x17_lossless.webp", synth_image(33, 17), lossless=True)
save("synth_33x17_lossless_alpha.webp", with_alpha(33, 17), lossless=True, exact=True)

# ICC dateTimeNumber at byte 24 (six big-endian u16s): 2000-01-01 00:00:00.
icc = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
icc[24:36] = bytes.fromhex("07d0 0001 0001 0000 0000 0000")
exif = Image.Exif()
exif[0x010E] = "Synthetic RGB gradient"
save("synth_61x43_meta_q90.webp", synth_image(61, 43), quality=90,
     icc_profile=bytes(icc), exif=exif.tobytes())

save("anim_2frames.webp", synth_image(17, 13), save_all=True,
     append_images=[synth_image(17, 13, seed=8)], lossless=True, duration=100, loop=0)
PY
```
