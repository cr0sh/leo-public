//! Inline WebP via the public load and deferred inspection APIs.

use base64::Engine;
use image_webp::{ColorType, WebPEncoder};
use leo_vision::{EncodedImage, ImageFormat, Limits, Recipe, RequestBudget, RgbImage, VisionError};
use sha2::{Digest, Sha256};

const RECIPE: Recipe = Recipe::FLASH_1214;
const VP8: &[u8] = include_bytes!("fixtures/webp/synth_61x43_q90.webp");
const VP8_ONE: &[u8] = include_bytes!("fixtures/webp/synth_1x1_q95.webp");
const VP8_M6: &[u8] = include_bytes!("fixtures/webp/synth_200x150_q75_m6.webp");
const VP8_ALPHA: &[u8] = include_bytes!("fixtures/webp/synth_37x29_alpha_q90.webp");
const VP8L: &[u8] = include_bytes!("fixtures/webp/synth_33x17_lossless.webp");
const VP8L_ALPHA: &[u8] = include_bytes!("fixtures/webp/synth_33x17_lossless_alpha.webp");
const METADATA: &[u8] = include_bytes!("fixtures/webp/synth_61x43_meta_q90.webp");
const ANIMATED: &[u8] = include_bytes!("fixtures/webp/anim_2frames.webp");

fn url(file: &[u8]) -> String {
    let payload = base64::engine::general_purpose::STANDARD.encode(file);
    format!("data:image/webp;base64,{payload}")
}

fn load(limits: Limits, file: &[u8]) -> Result<RgbImage, VisionError> {
    RequestBudget::new(limits).load(&url(file))
}

fn inspect(limits: Limits, file: &[u8]) -> Result<EncodedImage, VisionError> {
    RequestBudget::new(limits).inspect(&url(file), &RECIPE)
}

/// Derive the declared bound without decoding pixels.
fn working_set(file: &[u8]) -> u64 {
    let limits = Limits {
        max_decoded_bytes: 0,
        ..Limits::default()
    };
    match inspect(limits, file) {
        Err(VisionError::DecodedTooLarge { bytes, limit: 0 }) => bytes,
        other => panic!("expected a decoded-byte limit error, got {other:?}"),
    }
}

// SHA-256 of Pillow 13.0.0 / libwebp 1.6.0's packed RGB result; see fixtures/README.md.
const PILLOW_WEBP: &[(&[u8], (u32, u32), &str)] = &[
    (
        VP8,
        (61, 43),
        "6114040aeb6f9491ff28719fbe6361caa4a4079a4a8ba09d8ba25cf556d378e5",
    ),
    (
        VP8_ONE,
        (1, 1),
        "259ced2a65e0def737a753f4576b887e39baf78026686bb78563d8c0c70167de",
    ),
    (
        VP8_M6,
        (200, 150),
        "2f98d2b0a769a8ae7143d0e9d4b97cdec465339a90f3f35edab0b58dc21fd55d",
    ),
    (
        VP8_ALPHA,
        (37, 29),
        "bb856a24db731129d2a01287ce5a01320fc8fcea12f9ab86028ceb46711425e2",
    ),
    (
        VP8L,
        (33, 17),
        "e7b760071ce8283045dac316e52343793c9975214cabc5eb6e24194dbee34f1a",
    ),
    (
        VP8L_ALPHA,
        (33, 17),
        "e7b760071ce8283045dac316e52343793c9975214cabc5eb6e24194dbee34f1a",
    ),
    (
        METADATA,
        (61, 43),
        "6114040aeb6f9491ff28719fbe6361caa4a4079a4a8ba09d8ba25cf556d378e5",
    ),
];

#[test]
fn vision_webp_matches_pillow_rgb() {
    for &(file, size, hex) in PILLOW_WEBP {
        let rgb = load(Limits::default(), file).unwrap();
        assert_eq!((rgb.width(), rgb.height()), size);
        assert_eq!(hex::encode(Sha256::digest(rgb.pixels())), hex, "{size:?}");
    }
}

#[test]
fn vision_webp_lossless_alpha_is_dropped_not_composited() {
    let (width, height) = (5, 3);
    let rgb: Vec<u8> = (0..width * height)
        .flat_map(|i| [i as u8, 42, 91])
        .collect();
    let rgba: Vec<u8> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(i, p)| [p[0], p[1], p[2], [0, 73, 255][i % 3]])
        .collect();
    for (pixels, color) in [(&rgb, ColorType::Rgb8), (&rgba, ColorType::Rgba8)] {
        let mut file = Vec::new();
        WebPEncoder::new(&mut file)
            .encode(pixels, width, height, color)
            .unwrap();
        let decoded = load(Limits::default(), &file).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (width, height));
        assert_eq!(decoded.pixels(), rgb);
    }
}

#[test]
fn vision_webp_inspect_and_prepare_agree() {
    let mut budget = RequestBudget::new(Limits::default());
    let data_url = url(VP8L);
    let inspected = budget.inspect(&data_url, &RECIPE).unwrap();
    let eager = budget.prepare(&data_url, &RECIPE).unwrap();
    assert_eq!(inspected.encoded_len(), VP8L.len());
    assert_eq!(inspected.plan(), eager.plan);
    assert_eq!(inspected.patches().unwrap(), eager.patches);
    assert_ne!(inspected.digest().0, eager.digest.0);

    // Different encodings of the same RGB pixels have distinct encoded-file keys.
    let alpha = budget.inspect(&url(VP8L_ALPHA), &RECIPE).unwrap();
    assert_ne!(alpha.digest(), inspected.digest());
    assert_eq!(alpha.patches().unwrap(), eager.patches);
}

#[test]
fn vision_webp_checks_magic_and_refuses_animation() {
    let limits = Limits::default();
    assert_eq!(
        inspect(limits, b"not an image").unwrap_err(),
        VisionError::FormatMismatch {
            declared: ImageFormat::Webp
        },
    );
    let mut animated_flag = VP8_ALPHA.to_vec();
    animated_flag[20] |= 0x02; // VP8X flags
    for file in [ANIMATED, &animated_flag] {
        assert_eq!(
            inspect(limits, file).unwrap_err(),
            VisionError::UnsupportedImage {
                format: ImageFormat::Webp,
                reason: "animated WebP"
            },
        );
    }
}

#[test]
fn vision_webp_working_set_and_dimension_limits_apply_at_inspect() {
    for (file, width, height) in [(VP8, 61, 43), (VP8_ALPHA, 37, 29), (VP8L, 33, 17)] {
        let mut limits = Limits {
            max_width: width - 1,
            ..Limits::default()
        };
        assert!(matches!(
            inspect(limits, file),
            Err(VisionError::DimensionsTooLarge { width: w, height: h, .. }) if (w, h) == (width, height)
        ));
        limits.max_width = width;
        let bound = working_set(file);
        assert!(bound > u64::from(width) * u64::from(height) * 3);
        limits.max_decoded_bytes = bound - 1;
        assert_eq!(
            inspect(limits, file).unwrap_err(),
            VisionError::DecodedTooLarge {
                bytes: bound,
                limit: bound - 1
            },
        );
        limits.max_decoded_bytes = bound;
        let rgb = load(limits, file).unwrap();
        assert_eq!((rgb.width(), rgb.height()), (width, height));
    }
}

#[test]
fn vision_webp_metadata_is_not_decoded() {
    let bound = working_set(METADATA);
    // Charge the original file conservatively for the essentials copy, but no extra metadata state.
    assert_eq!(
        bound - working_set(VP8),
        (METADATA.len() - VP8.len()) as u64
    );
    let limits = Limits {
        max_decoded_bytes: bound,
        ..Limits::default()
    };
    assert_eq!(load(limits, METADATA).unwrap(), load(limits, VP8).unwrap());
}

fn set_riff_size(file: &mut [u8]) {
    let size = u32::try_from(file.len() - 8).unwrap();
    file[4..8].copy_from_slice(&size.to_le_bytes());
}

#[test]
fn vision_webp_rejects_inconsistent_containers() {
    let limits = Limits::default();
    let mut wrong_riff_size = VP8.to_vec();
    wrong_riff_size[4..8].copy_from_slice(&(VP8.len() as u32 - 6).to_le_bytes());
    let mut wrong_chunk_size = VP8.to_vec();
    wrong_chunk_size[16..20].copy_from_slice(&(VP8.len() as u32 - 18).to_le_bytes());
    let mut wrong_canvas = VP8_ALPHA.to_vec();
    wrong_canvas[24] += 1; // VP8X canvas width, leaving the VP8 dimensions unchanged

    // The extended fixture begins with VP8X, then ALPH, then VP8. Put ALPH after VP8 instead.
    let canvas_end = 30;
    let alpha_size = u32::from_le_bytes(VP8_ALPHA[34..38].try_into().unwrap()) as usize;
    let alpha_end = canvas_end + 8 + alpha_size.next_multiple_of(2);
    let wrong_order = [
        &VP8_ALPHA[..canvas_end],
        &VP8_ALPHA[alpha_end..],
        &VP8_ALPHA[canvas_end..alpha_end],
    ]
    .concat();
    for (case, file) in [
        ("RIFF length", wrong_riff_size),
        ("chunk length", wrong_chunk_size),
        ("canvas", wrong_canvas),
        ("ALPH order", wrong_order),
    ] {
        assert!(
            matches!(
                inspect(limits, &file),
                Err(VisionError::Decode {
                    format: ImageFormat::Webp,
                    ..
                })
            ),
            "accepted malformed {case}"
        );
    }

    let mut trailing = VP8.to_vec();
    trailing.extend_from_slice(b"outside the declared RIFF body");
    assert_eq!(load(limits, &trailing).unwrap(), load(limits, VP8).unwrap());
}

#[test]
fn vision_webp_rejects_truncated_files() {
    for file in [VP8_ONE, VP8_ALPHA, VP8L] {
        for cut in 0..file.len() {
            assert!(
                load(Limits::default(), &file[..cut]).is_err(),
                "accepted prefix {cut}"
            );
        }
    }
    // Flip one framing byte at a time. Corrupt magic and first chunk labels are
    // rejected during inspection; this does not mutate the compressed bitstream.
    let mut file = VP8_ONE.to_vec();
    for offset in (0..4).chain(8..16) {
        file[offset] ^= 0xff;
        assert!(
            inspect(Limits::default(), &file).is_err(),
            "accepted framing corruption at {offset}"
        );
        file[offset] ^= 0xff;
    }
}

#[test]
fn vision_webp_failed_deferred_decode_stays_charged() {
    // Leave the VP8L dimensions intact, but remove the compressed pixels. The container
    // still frames the shortened chunk, so the pixels are charged at inspect, before decode.
    let mut cut = VP8L[..25].to_vec();
    cut.push(0); // odd-sized payload padding
    cut[16..20].copy_from_slice(&5u32.to_le_bytes());
    set_riff_size(&mut cut);
    let pixels = 33 * 17;
    let mut budget = RequestBudget::new(Limits {
        max_request_pixels: pixels,
        ..Limits::default()
    });
    let pending = budget.inspect(&url(&cut), &RECIPE).unwrap();
    assert!(matches!(
        pending.patches(),
        Err(VisionError::Decode {
            format: ImageFormat::Webp,
            ..
        })
    ));
    assert_eq!(
        budget.inspect(&url(VP8L), &RECIPE).unwrap_err(),
        VisionError::RequestPixelsTooLarge {
            pixels: 2 * pixels,
            limit: pixels
        },
    );
}
