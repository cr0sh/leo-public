//! Decoding and limits through the public API, with every image made in the test: PNGs by the png crate's encoder
//! (and by hand where it has no writer: Adam7 interlacing, absurd headers), JPEGs by jpeg-encoder.

use base64::Engine;
use leo_vision::{
    ImageFormat, Limits, PreparedImage, Recipe, RequestBudget, RgbImage, VisionError,
};
use sha2::{Digest, Sha256};

fn url(media_type: &str, file: &[u8]) -> String {
    let payload = base64::engine::general_purpose::STANDARD.encode(file);
    format!("data:{media_type};base64,{payload}")
}

fn load_with(limits: Limits, media_type: &str, file: &[u8]) -> Result<RgbImage, VisionError> {
    RequestBudget::new(limits).load(&url(media_type, file))
}

fn load_png(file: &[u8]) -> Result<RgbImage, VisionError> {
    load_with(Limits::default(), "image/png", file)
}

fn load_jpeg(file: &[u8]) -> Result<RgbImage, VisionError> {
    load_with(Limits::default(), "image/jpeg", file)
}

/// Every limit at its maximum.
fn unlimited() -> Limits {
    Limits {
        max_encoded_bytes: u64::MAX,
        max_decoded_bytes: u64::MAX,
        max_width: u32::MAX,
        max_height: u32::MAX,
        max_pixels: u64::MAX,
        max_images: u32::MAX,
        max_request_encoded_bytes: u64::MAX,
        max_request_pixels: u64::MAX,
    }
}

/// The working set the budget computes for a file: what a decoded-byte limit of zero refuses it with.
fn working_set(media_type: &str, file: &[u8]) -> u64 {
    let limits = Limits {
        max_decoded_bytes: 0,
        ..Limits::default()
    };
    match load_with(limits, media_type, file) {
        Err(VisionError::DecodedTooLarge { bytes, limit: 0 }) => bytes,
        other => panic!("{other:?}"),
    }
}

/// A PNG from the png crate's encoder.
fn png(
    width: u32,
    height: u32,
    color: png::ColorType,
    depth: png::BitDepth,
    data: &[u8],
    setup: impl FnOnce(&mut png::Encoder<&mut Vec<u8>>),
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(color);
    encoder.set_depth(depth);
    setup(&mut encoder);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(data).unwrap();
    writer.finish().unwrap();
    out
}

fn rgb8(width: u32, height: u32, data: &[u8]) -> Vec<u8> {
    png(
        width,
        height,
        png::ColorType::Rgb,
        png::BitDepth::Eight,
        data,
        |_| {},
    )
}

/// 2x2 test pixels.
const RGB: [u8; 12] = [255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30];

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// zlib of `data` in stored (uncompressed) blocks.
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = if data.is_empty() {
        vec![&[]]
    } else {
        data.chunks(65535).collect()
    };
    for (i, block) in blocks.iter().enumerate() {
        out.push(u8::from(i + 1 == blocks.len()));
        out.extend_from_slice(&(block.len() as u16).to_le_bytes());
        out.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        out.extend_from_slice(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    out.extend_from_slice(&((b << 16) | a).to_be_bytes());
    out
}

/// A hand-written 8-bit RGB PNG with the given IHDR dimensions and interlace flag, and `idat` as its image data.
fn raw_png(width: u32, height: u32, interlaced: bool, idat: &[u8]) -> Vec<u8> {
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, u8::from(interlaced)]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &zlib_stored(idat));
    chunk(&mut out, b"IEND", &[]);
    out
}

/// An Adam7-interlaced 8-bit RGB PNG of `rgb` (filter type 0 on every row).
fn interlaced_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    const PASSES: [(u32, u32, u32, u32); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];
    let mut data = Vec::new();
    for (x0, y0, dx, dy) in PASSES {
        if x0 >= width || y0 >= height {
            continue;
        }
        for y in (y0..height).step_by(dy as usize) {
            data.push(0);
            for x in (x0..width).step_by(dx as usize) {
                let at = ((y * width + x) * 3) as usize;
                data.extend_from_slice(&rgb[at..at + 3]);
            }
        }
    }
    raw_png(width, height, true, &data)
}

fn jpeg(
    width: u16,
    height: u16,
    data: &[u8],
    color: jpeg_encoder::ColorType,
    progressive: bool,
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = jpeg_encoder::Encoder::new(&mut out, 95);
    encoder.set_progressive(progressive);
    encoder.encode(data, width, height, color).unwrap();
    out
}

#[test]
fn png_rgb_and_alpha() {
    let image = load_png(&rgb8(2, 2, &RGB)).unwrap();
    assert_eq!(
        (image.width(), image.height(), image.pixels()),
        (2, 2, &RGB[..])
    );

    // Alpha is dropped without compositing, whatever its value.
    let rgba: Vec<u8> = RGB
        .chunks(3)
        .zip([0u8, 64, 128, 255])
        .flat_map(|(p, a)| [p[0], p[1], p[2], a])
        .collect();
    let file = png(
        2,
        2,
        png::ColorType::Rgba,
        png::BitDepth::Eight,
        &rgba,
        |_| {},
    );
    assert_eq!(load_png(&file).unwrap().pixels(), RGB);

    // A tRNS colour key changes nothing.
    let file = png(2, 2, png::ColorType::Rgb, png::BitDepth::Eight, &RGB, |e| {
        e.set_trns(vec![0, 255, 0, 0, 0, 255])
    });
    assert_eq!(load_png(&file).unwrap().pixels(), RGB);
}

#[test]
fn png_gray() {
    let gray = [0u8, 100, 200, 255];
    let expect: Vec<u8> = gray.iter().flat_map(|&v| [v, v, v]).collect();
    let file = png(
        2,
        2,
        png::ColorType::Grayscale,
        png::BitDepth::Eight,
        &gray,
        |_| {},
    );
    assert_eq!(load_png(&file).unwrap().pixels(), expect);
    let ga = [0u8, 0, 100, 9, 200, 99, 255, 255];
    let file = png(
        2,
        2,
        png::ColorType::GrayscaleAlpha,
        png::BitDepth::Eight,
        &ga,
        |_| {},
    );
    assert_eq!(load_png(&file).unwrap().pixels(), expect);
    let file = png(
        2,
        2,
        png::ColorType::Grayscale,
        png::BitDepth::Eight,
        &gray,
        |e| e.set_trns(vec![0, 100]),
    );
    assert_eq!(load_png(&file).unwrap().pixels(), expect);

    // Low bit depths scale to 8 bits as Pillow's unpackers do: 1 bit x255, 2 bits x85, 4 bits x17.
    for (depth, packed, values) in [
        (png::BitDepth::One, vec![0b1010_0000], [255u8, 0, 255, 0]),
        (png::BitDepth::Two, vec![0b0001_1011], [0, 85, 170, 255]),
        (png::BitDepth::Four, vec![0x0f, 0x7a], [0, 255, 119, 170]),
    ] {
        let file = png(4, 1, png::ColorType::Grayscale, depth, &packed, |_| {});
        let expect: Vec<u8> = values.iter().flat_map(|&v| [v, v, v]).collect();
        assert_eq!(load_png(&file).unwrap().pixels(), expect, "{depth:?}");
    }
}

#[test]
fn png_palette() {
    let palette = vec![1, 2, 3, 40, 50, 60, 70, 80, 90];
    let expect = [1u8, 2, 3, 40, 50, 60, 70, 80, 90, 0, 0, 0];
    // Index 3 is past the palette's end: black, as in Pillow's zero-filled palette.
    let file = png(
        4,
        1,
        png::ColorType::Indexed,
        png::BitDepth::Eight,
        &[0, 1, 2, 3],
        |e| e.set_palette(palette.clone()),
    );
    assert_eq!(load_png(&file).unwrap().pixels(), expect);
    // Transparency is dropped; packed indices unpack.
    let file = png(
        4,
        1,
        png::ColorType::Indexed,
        png::BitDepth::Two,
        &[0b0001_1011],
        |e| {
            e.set_palette(palette.clone());
            e.set_trns(vec![0, 128]);
        },
    );
    assert_eq!(load_png(&file).unwrap().pixels(), expect);
}

#[test]
fn png_16_bit_keeps_the_high_byte() {
    let samples: Vec<u16> = vec![0xffff, 0x0100, 0x80ff, 0x1234, 0x00ff, 0xfe01];
    let be: Vec<u8> = samples.iter().flat_map(|s| s.to_be_bytes()).collect();
    let file = png(
        2,
        1,
        png::ColorType::Rgb,
        png::BitDepth::Sixteen,
        &be,
        |_| {},
    );
    assert_eq!(
        load_png(&file).unwrap().pixels(),
        [0xff, 0x01, 0x80, 0x12, 0x00, 0xfe]
    );

    let rgba: Vec<u8> = [0x1111u16, 0x2222, 0x3333, 0, 0x4444, 0x5555, 0x6666, 0xffff]
        .iter()
        .flat_map(|s| s.to_be_bytes())
        .collect();
    let file = png(
        2,
        1,
        png::ColorType::Rgba,
        png::BitDepth::Sixteen,
        &rgba,
        |_| {},
    );
    assert_eq!(
        load_png(&file).unwrap().pixels(),
        [0x11, 0x22, 0x33, 0x44, 0x55, 0x66]
    );

    let ga: Vec<u8> = [0xab00u16, 0, 0x01ff, 0xffff]
        .iter()
        .flat_map(|s| s.to_be_bytes())
        .collect();
    let file = png(
        2,
        1,
        png::ColorType::GrayscaleAlpha,
        png::BitDepth::Sixteen,
        &ga,
        |_| {},
    );
    assert_eq!(
        load_png(&file).unwrap().pixels(),
        [0xab, 0xab, 0xab, 0x01, 0x01, 0x01]
    );

    // 16-bit gray opens as Pillow's I;16, whose conversion is not part of the reference.
    let file = png(
        2,
        1,
        png::ColorType::Grayscale,
        png::BitDepth::Sixteen,
        &[0, 1, 2, 3],
        |_| {},
    );
    assert_eq!(
        load_png(&file).err(),
        Some(VisionError::UnsupportedImage {
            format: ImageFormat::Png,
            reason: "16-bit grayscale"
        })
    );
}

#[test]
fn png_interlaced() {
    let (w, h) = (11, 9);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
    let image = load_png(&interlaced_png(w, h, &rgb)).unwrap();
    assert_eq!((image.width(), image.height()), (w, h));
    assert_eq!(image.pixels(), rgb);
    // The hand-written writer is right: the same rows without interlacing.
    let flat: Vec<u8> = rgb
        .chunks(w as usize * 3)
        .flat_map(|row| [&[0u8][..], row].concat())
        .collect();
    assert_eq!(
        load_png(&raw_png(w, h, false, &flat)).unwrap().pixels(),
        rgb
    );
}

#[test]
fn png_animated_is_refused() {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, 2, 2);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_animated(2, 0).unwrap();
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&RGB).unwrap();
    writer.write_image_data(&RGB).unwrap();
    writer.finish().unwrap();
    assert_eq!(
        load_png(&out).err(),
        Some(VisionError::UnsupportedImage {
            format: ImageFormat::Png,
            reason: "animated PNG"
        })
    );
}

/// A 16x16 image of flat 8x8 blocks, so a lossy round trip stays close.
fn blocks() -> Vec<u8> {
    (0..16 * 16)
        .flat_map(|i| {
            let (x, y) = (i % 16 / 8, i / 16 / 8);
            [
                [200u8, 40, 40],
                [40, 200, 40],
                [40, 40, 200],
                [128, 128, 128],
            ][x + 2 * y]
        })
        .collect()
}

/// JPEG files and the sha256 of what Pillow 13.0.0 (libjpeg-turbo 3.2.0) decodes them to with
/// `Image.open(…).convert("RGB")`: `tests/fixtures/jpeg`, generated locally (see the fixtures README). Pillow wrote
/// the `synth_*` files from the reference oracle's `synth_image`, jpeg-encoder the 4:1:1 one, whose components come
/// in separate scans. No patch values are recorded for them: the step from RGB to patches is pinned by the
/// reference fixtures (`tests/reference.rs`).
const PILLOW_JPEG: [(&str, &str); 5] = [
    (
        "synth_61x43_420_q90.jpg",
        "4519ed195b4e75d24dc4bbb0a2a1b8ec29297852e18b7cc3d165a70f263533bf",
    ),
    (
        "synth_200x150_422_q75_progressive.jpg",
        "d9620c9d8d0934bd9540d090fa9388e2507991585bc6e0d3da7d4426a225f87a",
    ),
    (
        "synth_17x33_gray_q90.jpg",
        "a97b86ddb63d14272a29a516c59eaa9885a3971ef2c21c8dcdc3177e97b66bdf",
    ),
    (
        "synth_1x1_444_q95.jpg",
        "fceb21d430b7f4bc474a368dd37056dc881304c15b85dfc67a9be7030ebbfd5d",
    ),
    (
        "37x129_411_separate_scans.jpg",
        "0431dfe229ed336175fb3318e4422a8cb2104238ae213cbcb636caa648436042",
    ),
];

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("tests/fixtures/{name}")).unwrap()
}

#[test]
fn jpeg_matches_pillow() {
    for (name, rgb_sha256) in PILLOW_JPEG {
        let image = load_jpeg(&fixture(&format!("jpeg/{name}"))).unwrap();
        assert_eq!(sha256_hex(image.pixels()), rgb_sha256, "{name}");
    }
    // The 1x1 file decodes to the same pixel as the oracle's `rgb_1x1` input, so its patches are the oracle's.
    let inputs: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tools/vision_reference/fixtures/patches.json"
    ))
    .unwrap();
    let oracle = inputs["images"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["name"] == "rgb_1x1")
        .unwrap();
    let image = load_jpeg(&fixture("jpeg/synth_1x1_444_q95.jpg")).unwrap();
    let prepared = PreparedImage::new(&image, &Recipe::FLASH_1214).unwrap();
    assert_eq!(
        sha256_hex(prepared.patches.as_bytes()),
        oracle["patches"]["sha256"].as_str().unwrap()
    );
}

#[test]
fn jpeg_cmyk_and_ycck_are_refused() {
    let cmyk = vec![10u8; 8 * 8 * 4];
    for color in [
        jpeg_encoder::ColorType::Cmyk,
        jpeg_encoder::ColorType::CmykAsYcck,
    ] {
        assert!(matches!(
            load_jpeg(&jpeg(8, 8, &cmyk, color, false)),
            Err(VisionError::UnsupportedImage {
                format: ImageFormat::Jpeg,
                ..
            })
        ));
    }
}

#[test]
fn truncated_files_are_refused() {
    let file = rgb8(2, 2, &RGB);
    // Cut inside the header, the image data, its CRC and IEND (a cut inside the signature fails the magic check).
    for cut in [9, 20, 33, 45, file.len() - 13, file.len() - 1] {
        assert!(
            matches!(
                load_png(&file[..cut]),
                Err(VisionError::Decode {
                    format: ImageFormat::Png,
                    ..
                })
            ),
            "{cut}"
        );
    }
    let file = jpeg(16, 16, &blocks(), jpeg_encoder::ColorType::Rgb, false);
    for cut in [3, 40, file.len() / 2, file.len() - 2] {
        assert!(
            matches!(
                load_jpeg(&file[..cut]),
                Err(VisionError::Decode {
                    format: ImageFormat::Jpeg,
                    ..
                })
            ),
            "{cut}"
        );
    }
    // A corrupted PNG checksum.
    let mut file = rgb8(2, 2, &RGB);
    let at = file.len() - 20;
    file[at] ^= 0xff;
    assert!(matches!(load_png(&file), Err(VisionError::Decode { .. })));
}

#[test]
fn sources_and_media_types() {
    let budget = || RequestBudget::new(Limits::default());
    assert_eq!(
        budget().load("https://example.com/cat.png").err(),
        Some(VisionError::UnsupportedSource)
    );
    assert_eq!(
        budget().load("file:///etc/passwd").err(),
        Some(VisionError::UnsupportedSource)
    );
    assert!(matches!(
        budget().load("data:image/png;base64,iVBOR w0K"),
        Err(VisionError::InvalidBase64(_))
    ));
    // The declared type must match the content.
    let file = rgb8(2, 2, &RGB);
    assert_eq!(
        load_with(Limits::default(), "image/jpeg", &file).err(),
        Some(VisionError::FormatMismatch {
            declared: ImageFormat::Jpeg
        })
    );
    let file = jpeg(16, 16, &blocks(), jpeg_encoder::ColorType::Rgb, false);
    assert_eq!(
        load_with(Limits::default(), "image/png", &file).err(),
        Some(VisionError::FormatMismatch {
            declared: ImageFormat::Png
        })
    );
}

#[test]
fn per_image_limits() {
    let file = rgb8(2, 2, &RGB);
    let limits = Limits {
        max_encoded_bytes: file.len() as u64 - 1,
        ..Limits::default()
    };
    assert_eq!(
        load_with(limits, "image/png", &file).err(),
        Some(VisionError::EncodedTooLarge {
            bytes: file.len() as u64,
            limit: file.len() as u64 - 1
        })
    );
    // Checked from the base64 length alone: an oversized payload that is not even valid base64 is refused as
    // oversized, before it is decoded.
    let limits = Limits {
        max_encoded_bytes: 30,
        ..Limits::default()
    };
    let huge = format!("data:image/png;base64,{}", "*".repeat(1 << 20));
    assert!(matches!(
        RequestBudget::new(limits).load(&huge),
        Err(VisionError::EncodedTooLarge { .. })
    ));

    let limits = Limits {
        max_width: 1,
        ..Limits::default()
    };
    assert!(matches!(
        load_with(limits, "image/png", &file),
        Err(VisionError::DimensionsTooLarge { width: 2, .. })
    ));
    let limits = Limits {
        max_pixels: 3,
        ..Limits::default()
    };
    assert!(matches!(
        load_with(limits, "image/png", &file),
        Err(VisionError::DimensionsTooLarge { .. })
    ));
    // The working set, checked before decoding, is refused one byte over the limit and accepted at it.
    let bound = working_set("image/png", &file);
    assert!(bound > 2 * 2 * 7, "{bound}");
    let limits = Limits {
        max_decoded_bytes: bound - 1,
        ..Limits::default()
    };
    assert_eq!(
        load_with(limits, "image/png", &file).err(),
        Some(VisionError::DecodedTooLarge {
            bytes: bound,
            limit: bound - 1
        })
    );
    let limits = Limits {
        max_decoded_bytes: bound,
        ..Limits::default()
    };
    assert!(load_with(limits, "image/png", &file).is_ok());
    let jpeg_file = jpeg(16, 16, &blocks(), jpeg_encoder::ColorType::Rgb, false);
    let limits = Limits {
        max_height: 15,
        ..Limits::default()
    };
    assert!(matches!(
        load_with(limits, "image/jpeg", &jpeg_file),
        Err(VisionError::DimensionsTooLarge {
            width: 16,
            height: 16,
            ..
        })
    ));
}

#[test]
fn huge_headers_are_refused_before_allocation() {
    // 60000 x 60000 claimed (10.8 GB of RGB) over a few bytes of data. The refusal is the header check's typed error
    // (with the declared size), so it happens before the decoder allocates anything for the pixels.
    let file = raw_png(60_000, 60_000, false, &[0; 16]);
    let error = load_png(&file).unwrap_err();
    assert!(
        matches!(
            error,
            VisionError::DimensionsTooLarge {
                width: 60_000,
                height: 60_000,
                ..
            }
        ),
        "{error}"
    );
    // Still refused with every per-image limit lifted except the working-set one.
    let limits = Limits {
        max_width: u32::MAX,
        max_height: u32::MAX,
        max_pixels: u64::MAX,
        ..Limits::default()
    };
    assert!(matches!(
        load_with(limits, "image/png", &file),
        Err(VisionError::DecodedTooLarge { .. })
    ));
    // With no limits at all, sizes that overflow or that no allocation could hold are still refused.
    let file = raw_png(i32::MAX as u32, i32::MAX as u32, false, &[0; 16]);
    assert_eq!(
        load_with(unlimited(), "image/png", &file).err(),
        Some(VisionError::DecodedTooLarge {
            bytes: u64::MAX,
            limit: u64::MAX
        })
    );
    assert_eq!(RgbImage::new(u32::MAX, u32::MAX, Vec::new()), None);
    assert_eq!(RgbImage::new(1 << 31, 1 << 31, Vec::new()), None);
    assert!(matches!(
        load_png(&raw_png(0, 5, false, &[])),
        Err(VisionError::Decode { .. } | VisionError::EmptyImage)
    ));

    // A JPEG frame header claiming 65000 x 65000.
    let mut file = jpeg(16, 16, &blocks(), jpeg_encoder::ColorType::Rgb, false);
    let sof = file.windows(2).position(|w| w == [0xff, 0xc0]).unwrap();
    file[sof + 5..sof + 9].copy_from_slice(&[0xfd, 0xe8, 0xfd, 0xe8]);
    assert!(matches!(
        load_jpeg(&file),
        Err(VisionError::DimensionsTooLarge {
            width: 65_000,
            height: 65_000,
            ..
        })
    ));
}

#[test]
fn request_limits() {
    check_request_limits(|budget, url| budget.load(url).map(|_| ()));
}

#[test]
fn vision_inspection_request_limits() {
    check_request_limits(|budget, url| budget.inspect(url, &Recipe::FLASH_1214).map(|_| ()));
}

fn check_request_limits(mut load: impl FnMut(&mut RequestBudget, &str) -> Result<(), VisionError>) {
    let file = rgb8(2, 2, &RGB);
    let one = url("image/png", &file);

    let mut budget = RequestBudget::new(Limits {
        max_images: 2,
        ..Limits::default()
    });
    load(&mut budget, &one).unwrap();
    load(&mut budget, &one).unwrap();
    assert_eq!(
        load(&mut budget, &one).err(),
        Some(VisionError::TooManyImages { limit: 2 })
    );

    let bytes = file.len() as u64;
    let mut budget = RequestBudget::new(Limits {
        max_request_encoded_bytes: 2 * bytes + 1,
        ..Limits::default()
    });
    load(&mut budget, &one).unwrap();
    load(&mut budget, &one).unwrap();
    assert_eq!(
        load(&mut budget, &one).err(),
        Some(VisionError::RequestEncodedTooLarge {
            bytes: 3 * bytes,
            limit: 2 * bytes + 1
        })
    );

    let mut budget = RequestBudget::new(Limits {
        max_request_pixels: 9,
        ..Limits::default()
    });
    load(&mut budget, &one).unwrap();
    load(&mut budget, &one).unwrap();
    assert_eq!(
        load(&mut budget, &one).err(),
        Some(VisionError::RequestPixelsTooLarge {
            pixels: 12,
            limit: 9
        })
    );
}

#[test]
fn progressive_jpeg_coefficients_are_counted() {
    // A progressive JPEG holds every component's coefficients (2 bytes each) besides its RGB output: a limit that
    // fits the RGB output, 3 bytes per pixel, but not those is refused before decoding.
    let (w, h) = (64u16, 48u16);
    let rgb: Vec<u8> = (0..usize::from(w) * usize::from(h) * 3)
        .map(|i| (i * 37 % 251) as u8)
        .collect();
    let progressive = jpeg(w, h, &rgb, jpeg_encoder::ColorType::Rgb, true);
    let baseline = jpeg(w, h, &rgb, jpeg_encoder::ColorType::Rgb, false);
    let pixels = u64::from(w) * u64::from(h);
    let bound = working_set("image/jpeg", &progressive);
    // The essentials copy, at most the file.
    let metadata = |file: &[u8]| file.len() as u64;
    assert_eq!(
        (bound - metadata(&progressive))
            - (working_set("image/jpeg", &baseline) - metadata(&baseline)),
        3 * pixels * 2
    );
    assert!(bound - 1 > pixels * 3);
    let limits = Limits {
        max_decoded_bytes: bound - 1,
        ..Limits::default()
    };
    assert_eq!(
        load_with(limits, "image/jpeg", &progressive).err(),
        Some(VisionError::DecodedTooLarge {
            bytes: bound,
            limit: bound - 1
        })
    );
    let limits = Limits {
        max_decoded_bytes: bound,
        ..Limits::default()
    };
    let image = load_with(limits, "image/jpeg", &progressive).unwrap();
    assert_eq!((image.width(), image.height()), (64, 48));
}

#[test]
fn refused_images_stay_charged() {
    let file = rgb8(2, 2, &RGB);
    let good = url("image/png", &file);
    // Same length, broken after the header: refused once its pixels are charged.
    let mut broken = file.clone();
    let at = broken.len() - 20;
    broken[at] ^= 0xff;
    let broken = url("image/png", &broken);

    let mut budget = RequestBudget::new(Limits {
        max_images: 3,
        ..Limits::default()
    });
    assert_eq!(
        budget.load("https://example.com/a.png").err(),
        Some(VisionError::UnsupportedSource)
    );
    assert!(matches!(
        budget.load(&url("image/jpeg", &file)),
        Err(VisionError::FormatMismatch { .. })
    ));
    budget.load(&good).unwrap();
    assert_eq!(
        budget.load(&good).err(),
        Some(VisionError::TooManyImages { limit: 3 })
    );

    let bytes = file.len() as u64;
    let mut budget = RequestBudget::new(Limits {
        max_request_encoded_bytes: 2 * bytes,
        ..Limits::default()
    });
    assert!(matches!(
        budget.load(&broken),
        Err(VisionError::Decode { .. })
    ));
    budget.load(&good).unwrap();
    assert_eq!(
        budget.load(&good).err(),
        Some(VisionError::RequestEncodedTooLarge {
            bytes: 3 * bytes,
            limit: 2 * bytes
        })
    );
    // Over the limit stays over it: the refused file's bytes are kept.
    assert!(matches!(
        budget.load(&good),
        Err(VisionError::RequestEncodedTooLarge { .. })
    ));

    let mut budget = RequestBudget::new(Limits {
        max_request_pixels: 8,
        ..Limits::default()
    });
    assert!(matches!(
        budget.load(&broken),
        Err(VisionError::Decode { .. })
    ));
    budget.load(&good).unwrap();
    assert_eq!(
        budget.load(&good).err(),
        Some(VisionError::RequestPixelsTooLarge {
            pixels: 12,
            limit: 8
        })
    );
}

#[test]
fn unlimited_budgets_still_load() {
    // Limits at their maximum change nothing for ordinary images; the sums cannot wrap.
    let one = url("image/png", &rgb8(2, 2, &RGB));
    let mut budget = RequestBudget::new(unlimited());
    for _ in 0..3 {
        assert_eq!(budget.load(&one).unwrap().pixels(), RGB);
    }
}

/// `file` with `extra` spliced in at `at`.
fn spliced(file: &[u8], at: usize, extra: &[u8]) -> Vec<u8> {
    [&file[..at], extra, &file[at..]].concat()
}

#[test]
fn metadata_is_not_decoded() {
    // A tiny image carrying megabytes of metadata decodes to the same pixels, and its working set grows by the
    // file's length only (the essentials copy), not by what the decoders would keep of the metadata.
    let png_file = rgb8(2, 2, &RGB);
    let mut metadata = Vec::new();
    chunk(&mut metadata, b"eXIf", &[b'M'; 1 << 20]);
    chunk(
        &mut metadata,
        b"iTXt",
        &[[b'k', 0, 0, 0, 0, 0].as_slice(), &[b't'; 1 << 20]].concat(),
    );
    chunk(
        &mut metadata,
        b"iCCP",
        &[[b'p', 0, 0].as_slice(), &[0x78; 1 << 20]].concat(),
    );
    chunk(&mut metadata, b"gAMA", &100_000u32.to_be_bytes());
    // After the 8-byte signature and the 25-byte IHDR chunk.
    let heavy = spliced(&png_file, 33, &metadata);

    let segment = |marker: u8, body: &[u8]| {
        let mut out = vec![0xff, marker];
        out.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
        out.extend_from_slice(body);
        out
    };
    let jpeg_file = jpeg(16, 16, &blocks(), jpeg_encoder::ColorType::Rgb, true);
    let mut metadata = Vec::new();
    for i in 1..=20u8 {
        let body = [b"ICC_PROFILE\0".as_slice(), &[i, 20], &[7; 65_000]].concat();
        metadata.extend(segment(0xe2, &body));
    }
    metadata.extend(segment(
        0xe1,
        &[b"Exif\0\0".as_slice(), &[0; 65_000]].concat(),
    ));
    metadata.extend(segment(0xfe, &[b'c'; 65_000]));
    // After SOI.
    let jpeg_heavy = spliced(&jpeg_file, 2, &metadata);

    for (media_type, light, heavy) in [
        ("image/png", &png_file, &heavy),
        ("image/jpeg", &jpeg_file, &jpeg_heavy),
    ] {
        let bound = working_set(media_type, heavy);
        assert_eq!(
            bound - working_set(media_type, light),
            (heavy.len() - light.len()) as u64,
            "{media_type}"
        );
        let limits = Limits {
            max_decoded_bytes: bound,
            ..Limits::default()
        };
        let decoded = load_with(limits, media_type, heavy).unwrap();
        assert_eq!(
            decoded,
            load_with(limits, media_type, light).unwrap(),
            "{media_type}"
        );
    }
}

#[test]
fn structure_is_not_stripped_with_the_metadata() {
    // Only metadata is dropped before decoding: an unknown critical PNG chunk or a hierarchical JPEG marker is
    // refused, as the decoders refuse them, not stripped into an acceptable file.
    let png_file = rgb8(2, 2, &RGB);
    let mut critical = Vec::new();
    chunk(&mut critical, b"QUUX", &[1, 2, 3]);
    assert_eq!(
        load_png(&spliced(&png_file, 33, &critical)).err(),
        Some(VisionError::UnsupportedImage {
            format: ImageFormat::Png,
            reason: "unknown critical chunk"
        })
    );
    let jpeg_file = jpeg(16, 16, &blocks(), jpeg_encoder::ColorType::Rgb, false);
    let dhp = [0xff, 0xde, 0, 2];
    assert!(matches!(
        load_jpeg(&spliced(&jpeg_file, 2, &dhp)),
        Err(VisionError::UnsupportedImage {
            format: ImageFormat::Jpeg,
            ..
        })
    ));
}

#[test]
fn vision_inspected_files_match_eager_preparation() {
    let recipe = Recipe::FLASH_1214;
    for (media_type, name) in [
        ("image/png", "palette_120x90.png"),
        ("image/jpeg", "jpeg/synth_61x43_420_q90.jpg"),
    ] {
        let file = fixture(name);
        let data_url = url(media_type, &file);
        let mut budget = RequestBudget::new(Limits::default());
        let pending = budget.inspect(&data_url, &recipe).unwrap();
        let eager = budget.prepare(&data_url, &recipe).unwrap();
        assert_eq!(pending.encoded_len(), file.len());
        assert_eq!(pending.plan(), eager.plan);
        assert_eq!(pending.patches().unwrap(), eager.patches);
        assert_ne!(pending.digest().0, eager.digest.0);
    }
}

#[test]
fn vision_encoded_digest_is_pinned_to_the_file_not_its_url() {
    let file = fixture("palette_120x90.png");
    let mut budget = RequestBudget::new(Limits::default());
    for media_type in ["image/png", "IMAGE/PNG"] {
        let pending = budget
            .inspect(&url(media_type, &file), &Recipe::FLASH_1214)
            .unwrap();
        assert_eq!(
            hex::encode(pending.digest().0),
            "5955f1b45b248193ea4bdad0bc7483a777e9702b14c9b0f44e4379ff3b078174"
        );
    }
}

#[test]
fn vision_inspection_charges_pixels_before_decode_and_rejects_corruption_on_a_miss() {
    let file = rgb8(2, 2, &RGB);
    let truncated = url("image/png", &file[..file.len() - 1]); // missing last IEND byte
    let mut budget = RequestBudget::new(Limits {
        max_request_pixels: 4,
        ..Limits::default()
    });
    let pending = budget.inspect(&truncated, &Recipe::FLASH_1214).unwrap();
    assert!(matches!(
        pending.patches(),
        Err(VisionError::Decode {
            format: ImageFormat::Png,
            ..
        })
    ));
    // Both APIs draw on the same budget, and the failed decode doesn't undo the inspection's charge.
    assert_eq!(
        budget.load(&url("image/png", &file)).unwrap_err(),
        VisionError::RequestPixelsTooLarge {
            pixels: 8,
            limit: 4
        }
    );
}

#[test]
fn vision_inspection_checks_source_and_per_image_bounds() {
    let recipe = &Recipe::FLASH_1214;
    let inspect = |data_url: &str, limits| RequestBudget::new(limits).inspect(data_url, recipe);
    let file = raw_png(60_000, 60_000, false, &[]);
    let data_url = url("image/png", &file);
    assert_eq!(
        inspect("https://example.com/a.png", Limits::default()).unwrap_err(),
        VisionError::UnsupportedSource,
    );
    assert_eq!(
        inspect(&url("image/jpeg", &file), Limits::default()).unwrap_err(),
        VisionError::FormatMismatch {
            declared: ImageFormat::Jpeg
        },
    );
    // An invalid payload is refused for its length before base64 validation.
    assert_eq!(
        inspect(
            "data:image/png;base64,****",
            Limits {
                max_encoded_bytes: 2,
                ..Limits::default()
            }
        )
        .unwrap_err(),
        VisionError::EncodedTooLarge { bytes: 3, limit: 2 }
    );
    assert!(matches!(
        inspect(&data_url, Limits::default()),
        Err(VisionError::DimensionsTooLarge {
            width: 60_000,
            height: 60_000,
            ..
        })
    ));
    assert!(matches!(
        inspect(
            &data_url,
            Limits {
                max_width: u32::MAX,
                max_height: u32::MAX,
                max_pixels: u64::MAX,
                ..Limits::default()
            }
        ),
        Err(VisionError::DecodedTooLarge { .. })
    ));
}
