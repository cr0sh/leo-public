//! Bounded decoding of PNG, JPEG or WebP files to 8-bit RGB, meant to equal Pillow 13.0.0's
//! `Image.open(…).convert("RGB")`. That equality is shown on a tested corpus (below), not proven for every input.
//!
//! Before the decoder allocates anything that grows with the image, the header is read here (not by the decoder) and
//! checked against [`Limits`]: the dimensions, and the decode's working set (an upper bound of what the decode holds
//! at once, derived from the decoders' source; see [`Limits::max_decoded_bytes`]). The decoder then reads only the
//! file's essentials, without its metadata ([`filter`](crate::filter)); the PNG decoder's own memory limit is set to
//! the working set as well.
//!
//! PNG, from Pillow's source (`PngImagePlugin.py`, `Unpack.c`, `Convert.c`):
//! - 8-bit gray, RGB, and gray or RGB with alpha: alpha is dropped, without compositing; gray is replicated to R, G
//!   and B. A `tRNS` colour key is ignored, as `convert("RGB")` ignores it.
//! - 1-, 2- and 4-bit gray: scaled to 8 bits (x255, x85, x17), as Pillow's unpackers do.
//! - Palette (any bit depth): each index looked up in `PLTE`; `tRNS` alpha dropped; indices past the palette's end
//!   read as black (Pillow's palette is zero-filled to 256 entries).
//! - 16-bit RGB, RGBA and gray with alpha: the high byte of each sample (Pillow's `RGB;16B`, `RGBA;16B` and `LA;16B`
//!   unpackers truncate the same way).
//! - Interlaced (Adam7) images are supported; gamma, `sRGB`, `iCCP`, `cHRM`, EXIF and text chunks are ignored, as
//!   Pillow's conversion ignores them.
//!
//! JPEG: Huffman-coded baseline, extended sequential and progressive frames of 8-bit samples, gray or three
//! components (YCbCr, or RGB by Adobe transform or component ids), any sampling factors from 1 to 4, interleaved or
//! separate component scans, restart intervals; EXIF orientation is ignored, as the reference ignores it.
//!
//! Tested equality with Pillow 13.0.0 (libjpeg-turbo 3.2.0), byte for byte on the decoded RGB, during development:
//! 162 PNG files of every colour type and bit depth, interlaced or not, with `tRNS`, short palettes and large
//! ancillary chunks; 803 JPEG files from Pillow, macOS `sips` and jpeg-encoder: sizes from 1x1 to 3000x2000, odd
//! and non-square, every sampling factor pair (4:4:4, 4:2:2, 4:2:0, 4:4:0, 4:1:1, 4:1:0, …), baseline and
//! progressive, qualities 5 to 100, restart markers, large APP1, APP2 and COM segments, JFIF-less and Adobe files.
//! In the repository, `tests/decode.rs` pins Pillow's output for a few PNG layouts (from Pillow's unpacking rules)
//! and for the JPEG files in `tests/fixtures/jpeg`.
//!
//! WebP: still VP8 (lossy) and VP8L (lossless), including VP8X containers and raw or compressed ALPH.
//! ICC, EXIF, XMP and unknown chunks are ignored; alpha is dropped without compositing. The lossy
//! decoder uses fancy (bilinear) chroma upsampling, as libwebp does by default. Against Pillow 13.0.0
//! (libwebp 1.6.0), all 200 generated still images compared byte-for-byte equal (~79.4 million RGB bytes),
//! with odd sizes, lossless and lossy encodings, alpha and metadata. This does not establish equality
//! for every encoder/bitstream; `tests/vision_webp.rs` pins representative RGB results.
//! WebP requires a complete RIFF container with one still bitstream, at most one ALPH, and matching
//! canvas and bitstream sizes. Animation is rejected, not flattened to its first frame. The decoder's
//! separate VP8L Huffman budget also bounds compressed ALPH; see `webp.rs` and the vendored decoder's
//! provenance notes.
//!
//! Leo's restrictions: these inputs are valid, and the reference's `convert("RGB")` would accept them, but this
//! crate refuses them ([`VisionError::UnsupportedImage`]) rather than reproduce a conversion it has not verified:
//! 16-bit gray PNG without alpha (Pillow's mode `I;16`), animated PNG (APNG), CMYK and YCCK JPEG, 12-bit, lossless,
//! hierarchical and arithmetic-coded JPEG. Files cut short anywhere, even after the last image data (Pillow decodes
//! a PNG whose trailing CRC or `IEND` is missing), are refused as [`VisionError::Decode`]. The other way round, this
//! crate decodes some files Pillow refuses for their metadata (an `iCCP` or compressed text chunk over Pillow's
//! 1 MiB decompression limit), since it never reads that metadata.

use std::io::Cursor;

use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::filter::{PngHeader, jpeg_essentials, png_essentials};
use crate::jpeg::Frame;
use crate::webp;
use crate::{ImageFormat, Limits, VisionError};

/// A decoded image: 8-bit RGB, row-major, `width * height * 3` bytes without padding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl RgbImage {
    /// `pixels` must hold exactly `width * height * 3` bytes, else `None`.
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Option<Self> {
        let len = u64::from(width)
            .checked_mul(u64::from(height))?
            .checked_mul(3)?;
        (pixels.len() as u64 == len).then_some(RgbImage {
            width,
            height,
            pixels,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }
}

/// A file whose header was read and passed the per-image limits, its working set included; nothing that grows with
/// the image is allocated yet.
pub(crate) struct Decoder {
    format: ImageFormat,
    width: u32,
    height: u32,
    /// The decode's working-set bound, which passed `max_decoded_bytes`.
    working_set: usize,
    file: Vec<u8>,
}

impl Decoder {
    pub fn new(format: ImageFormat, file: Vec<u8>, limits: &Limits) -> Result<Self, VisionError> {
        let file_len = file.len() as u64;
        let (width, height, working_set) = match format {
            ImageFormat::Png => {
                // Read here, not by the decoder: it only ever sees the essentials.
                let header = PngHeader::read(&file)?;
                if header.bit_depth == 16 && header.color_type == 0 {
                    return Err(png_unsupported("16-bit grayscale"));
                }
                (
                    header.width,
                    header.height,
                    png_working_set(&header, file_len),
                )
            }
            ImageFormat::Jpeg => {
                let frame = Frame::read(&file)?;
                (frame.width, frame.height, frame.working_set(file_len))
            }
            ImageFormat::Webp => {
                let header = webp::Header::read(&file)?;
                (header.width, header.height, header.working_set(file_len))
            }
        };
        check_dimensions(width, height, limits)?;
        let working_set = check_working_set(working_set, limits)?;
        Ok(Decoder {
            format,
            width,
            height,
            working_set,
            file,
        })
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn file(&self) -> &[u8] {
        &self.file
    }

    pub fn format(&self) -> ImageFormat {
        self.format
    }

    /// Decodes the file's essentials: the decoders never see the metadata.
    pub fn decode(&self) -> Result<RgbImage, VisionError> {
        let (pixels, channels) = match self.format {
            ImageFormat::Png => png_pixels(
                &png_essentials(&self.file)?,
                self.working_set,
                self.dimensions(),
            )?,
            ImageFormat::Jpeg => {
                jpeg_pixels(&jpeg_essentials(&self.file)?, self.width, self.height)?
            }
            ImageFormat::Webp => {
                webp::Header::read(&self.file)?.pixels(self.dimensions(), self.working_set)?
            }
        };
        // Both factors passed the dimension limits and the working set, which counts more than this.
        let pixel_count = self.width as usize * self.height as usize;
        if pixels.len() != pixel_count * channels {
            return Err(VisionError::UnsupportedImage {
                format: self.format,
                reason: "unexpected decoder output size",
            });
        }
        Ok(RgbImage {
            width: self.width,
            height: self.height,
            pixels: to_rgb(pixels, channels),
        })
    }
}

fn check_dimensions(width: u32, height: u32, limits: &Limits) -> Result<(), VisionError> {
    if width == 0 || height == 0 {
        return Err(VisionError::EmptyImage);
    }
    let pixels = u64::from(width) * u64::from(height);
    if width > limits.max_width || height > limits.max_height || pixels > limits.max_pixels {
        return Err(VisionError::DimensionsTooLarge {
            width,
            height,
            max_width: limits.max_width,
            max_height: limits.max_height,
            max_pixels: limits.max_pixels,
        });
    }
    Ok(())
}

/// Refuses a working set over `max_decoded_bytes`, or one that overflowed (`None`) or that no allocation could hold
/// (over `isize::MAX`), whatever the limits say.
fn check_working_set(bytes: Option<u64>, limits: &Limits) -> Result<usize, VisionError> {
    let bytes = bytes.unwrap_or(u64::MAX);
    match usize::try_from(bytes) {
        Ok(size) if bytes <= limits.max_decoded_bytes && size <= isize::MAX as usize => Ok(size),
        _ => Err(VisionError::DecodedTooLarge {
            bytes,
            limit: limits.max_decoded_bytes,
        }),
    }
}

/// An upper bound, in bytes, of what a PNG decode holds at once, the RGB result included, or `None` on overflow.
/// Derived from png 0.18.1 and this module:
/// - the decoder's output buffer, at most 4 bytes per pixel after expansion to 8 bits (`tRNS` may add an alpha
///   channel, which IHDR does not tell), and the RGB result converted from it, 3 bytes per pixel;
/// - the decoder's row buffers (`decoder/unfiltering_buffer.rs`: the inflated-data buffer, which shifts back past
///   128 KiB or 4 raw rows; the previous and current rows; an Adam7 pass row): 16 raw rows
///   (`ceil(width * channels * depth / 8) + 1` bytes each) and 1 MiB, which also covers the 32 KiB inflate window
///   (`decoder/zlib.rs`), fixed state, and the only chunks it buffers (`stream.rs`, `raw_bytes`): `PLTE` (at most
///   768 bytes) and `tRNS` (at most 256), all [`png_essentials`] passes besides `IHDR`, `IDAT` and `IEND`;
/// - the essentials copy itself, at most the file's length.
fn png_working_set(header: &PngHeader, file_len: u64) -> Option<u64> {
    let (w, h) = (u64::from(header.width), u64::from(header.height));
    let channels: u64 = match header.color_type {
        2 => 3,
        4 => 2,
        6 => 4,
        _ => 1,
    };
    let raw_row = w
        .checked_mul(channels)?
        .checked_mul(u64::from(header.bit_depth))?
        .div_ceil(8)
        .checked_add(1)?;
    w.checked_mul(h)?
        .checked_mul(4 + 3)?
        .checked_add(raw_row.checked_mul(16)?)?
        .checked_add(1 << 20)?
        .checked_add(file_len)
}

fn png_error(e: png::DecodingError) -> VisionError {
    VisionError::Decode {
        format: ImageFormat::Png,
        message: e.to_string(),
    }
}

fn png_unsupported(reason: &'static str) -> VisionError {
    VisionError::UnsupportedImage {
        format: ImageFormat::Png,
        reason,
    }
}

/// The pixels as 8-bit gray, gray+alpha, RGB or RGBA, and their channel count. The decoder's own memory limit is
/// the working set too.
fn png_pixels(
    essentials: &[u8],
    working_set: usize,
    dimensions: (u32, u32),
) -> Result<(Vec<u8>, usize), VisionError> {
    let mut decoder =
        png::Decoder::new_with_limits(Cursor::new(essentials), png::Limits { bytes: working_set });
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    // Reads the chunks up to the first IDAT; it allocates row buffers, which the working set counts.
    let mut reader = decoder.read_info().map_err(png_error)?;
    let size = reader
        .output_buffer_size()
        .filter(|&size| size <= working_set)
        .ok_or_else(|| png_unsupported("unexpected decoder output size"))?;
    let mut buffer = vec![0; size];
    let frame = reader.next_frame(&mut buffer).map_err(png_error)?;
    if (frame.width, frame.height) != dimensions {
        return Err(png_unsupported("frame the decoder reads differently"));
    }
    buffer.truncate(frame.buffer_size());
    // Up to IEND: a file cut anywhere is refused, not only one cut inside the image data.
    reader.finish().map_err(png_error)?;
    let channels = match frame.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => return Err(png_unsupported("palette not expanded")),
    };
    if frame.bit_depth != png::BitDepth::Eight {
        return Err(png_unsupported("unexpected decoder output depth"));
    }
    Ok((buffer, channels))
}

fn jpeg_error(e: zune_jpeg::errors::DecodeErrors) -> VisionError {
    VisionError::Decode {
        format: ImageFormat::Jpeg,
        message: e.to_string(),
    }
}

/// Decodes a JPEG whose [`Frame`] was read and checked: the decoder must agree with it on the size and see gray,
/// YCbCr or RGB.
fn jpeg_pixels(file: &[u8], width: u32, height: u32) -> Result<(Vec<u8>, usize), VisionError> {
    let options = DecoderOptions::default()
        .set_strict_mode(true)
        .set_max_width(width as usize)
        .set_max_height(height as usize)
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(file), options);
    decoder.decode_headers().map_err(jpeg_error)?;
    let agrees = decoder
        .info()
        .is_some_and(|info| (u32::from(info.width), u32::from(info.height)) == (width, height));
    let colour = matches!(
        decoder.input_colorspace(),
        Some(ColorSpace::YCbCr | ColorSpace::Luma | ColorSpace::RGB)
    );
    if !agrees || !colour {
        return Err(VisionError::UnsupportedImage {
            format: ImageFormat::Jpeg,
            reason: "frame the decoder reads differently",
        });
    }
    Ok((decoder.decode().map_err(jpeg_error)?, 3))
}

/// 8-bit pixels of 1 to 4 channels (gray, gray+alpha, RGB, RGBA) to RGB: gray replicated, alpha dropped.
fn to_rgb(pixels: Vec<u8>, channels: usize) -> Vec<u8> {
    match channels {
        3 => pixels,
        1 => pixels.iter().flat_map(|&v| [v, v, v]).collect(),
        2 => pixels
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&[g, _]| [g, g, g])
            .collect(),
        _ => {
            // Allocate exactly the RGB size, as counted in the decode working set.
            let rgba = pixels.as_chunks::<4>().0;
            let mut rgb = Vec::with_capacity(rgba.len() * 3);
            for &[r, g, b, _] in rgba {
                rgb.extend_from_slice(&[r, g, b]);
            }
            rgb
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_png_decoded_dimensions_must_match_the_inspected_header() {
        let file = include_bytes!("../tests/fixtures/palette_120x90.png").to_vec();
        let mut decoder = Decoder::new(ImageFormat::Png, file, &Limits::default()).unwrap();
        assert_eq!(decoder.dimensions(), (120, 90));
        // Simulate disagreement between the checked header and the decoder. Both sizes have the same
        // pixel count, so a byte-length check alone cannot detect the discrepancy.
        (decoder.width, decoder.height) = (90, 120);
        assert_eq!(
            decoder.decode().unwrap_err(),
            png_unsupported("frame the decoder reads differently")
        );
    }
}
