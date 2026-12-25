//! Check the RIFF container and its still bitstream's dimensions before invoking image-webp.

use std::io::Cursor;

use image_webp::WebPDecoder;

use crate::{ImageFormat, VisionError};

const ALPHA_FLAG: u8 = 0x10;
const ANIMATION_FLAG: u8 = 0x02;
// Reserved before decode and enforced before each group/table allocation in the vendored decoder.
const LOSSLESS_HUFFMAN_BYTES: usize = 64 << 20;

pub(crate) struct Header<'a> {
    pub width: u32,
    pub height: u32,
    riff_header: &'a [u8; 12],
    canvas: Option<&'a [u8]>,
    image: Chunk<'a>,
    alpha: Option<Chunk<'a>>,
}

struct Chunk<'a> {
    tag: &'a [u8; 4],
    payload: &'a [u8],
    wire: &'a [u8],
}

impl<'a> Chunk<'a> {
    /// Takes one whole chunk (including its pad byte) off the front of the RIFF body.
    fn take(chunks: &mut &'a [u8]) -> Result<Self, VisionError> {
        let Some((tag, rest)) = chunks.split_first_chunk::<4>() else {
            return Err(invalid("truncated chunk header"));
        };
        let Some((len, rest)) = rest.split_first_chunk::<4>() else {
            return Err(invalid("truncated chunk header"));
        };
        let len = u32::from_le_bytes(*len) as usize;
        let (payload, mut rest) = rest
            .split_at_checked(len)
            .ok_or_else(|| invalid("chunk exceeds RIFF size"))?;
        if !len.is_multiple_of(2) {
            let Some((&0, tail)) = rest.split_first() else {
                return Err(invalid("missing or nonzero chunk padding"));
            };
            rest = tail;
        }
        let wire = &chunks[..chunks.len() - rest.len()];
        *chunks = rest;
        Ok(Self { tag, payload, wire })
    }
}

impl<'a> Header<'a> {
    pub fn read(file: &'a [u8]) -> Result<Self, VisionError> {
        let (riff_header, body) = file
            .split_first_chunk::<12>()
            .filter(|_| ImageFormat::Webp.matches(file))
            .ok_or_else(|| invalid("missing RIFF/WEBP header"))?;
        let riff_size = u32::from_le_bytes([file[4], file[5], file[6], file[7]]) as usize;
        // The RIFF length includes WEBP and all chunks (with padding), but not the first eight bytes.
        // Ignore bytes after its declared end, as libwebp does.
        let mut chunks = riff_size
            .checked_sub(4)
            .and_then(|size| body.get(..size))
            .ok_or_else(|| invalid("invalid RIFF size"))?;
        let first = Chunk::take(&mut chunks)?;
        let mut canvas = None;
        let mut image = None;
        let mut alpha = None;
        match first.tag {
            b"VP8X" => {
                if first.payload.len() != 10 {
                    return Err(invalid("VP8X header is not 10 bytes"));
                }
                if first.payload[0] & ANIMATION_FLAG != 0 {
                    return Err(unsupported("animated WebP"));
                }
                canvas = Some(first.payload);
            }
            b"VP8 " | b"VP8L" => image = Some(first),
            b"ANIM" | b"ANMF" => return Err(unsupported("animated WebP")),
            _ => return Err(invalid("first chunk is not VP8, VP8L or VP8X")),
        }
        while !chunks.is_empty() {
            let chunk = Chunk::take(&mut chunks)?;
            match chunk.tag {
                b"ANIM" | b"ANMF" => return Err(unsupported("animated WebP")),
                b"VP8X" => return Err(invalid("unexpected VP8X chunk")),
                b"VP8 " | b"VP8L" if image.is_none() => image = Some(chunk),
                b"VP8 " | b"VP8L" => return Err(invalid("multiple image bitstreams")),
                b"ALPH" if canvas.is_some() && alpha.is_none() && image.is_none() => {
                    alpha = Some(chunk);
                }
                b"ALPH" => return Err(invalid("unexpected ALPH chunk")),
                // Metadata and unrecognised chunks are checked for framing, never passed to the decoder.
                _ => {}
            }
        }
        let image = image.ok_or_else(|| invalid("missing image bitstream"))?;
        let (width, height) = if image.tag == b"VP8L" {
            // VP8L carries its own alpha channel; libwebp ignores a separate ALPH in this layout.
            alpha = None;
            vp8l_dimensions(image.payload)?
        } else {
            vp8_dimensions(image.payload)?
        };
        if let Some(canvas) = canvas {
            let w = le24([canvas[4], canvas[5], canvas[6]]) + 1;
            let h = le24([canvas[7], canvas[8], canvas[9]]) + 1;
            if (w, h) != (width, height) {
                return Err(invalid("container and bitstream sizes differ"));
            }
        }
        if let Some(chunk) = &alpha {
            let Some(&flags) = chunk.payload.first() else {
                return Err(invalid("missing ALPH header"));
            };
            match flags & 3 {
                0 if (chunk.payload.len() - 1) as u64 != u64::from(width) * u64::from(height) => {
                    return Err(invalid("uncompressed ALPH size differs from canvas"));
                }
                0 | 1 => {}
                _ => return Err(invalid("invalid ALPH compression method")),
            }
        }
        Ok(Self {
            width,
            height,
            riff_header,
            canvas,
            image,
            alpha,
        })
    }

    /// Rebuild the smallest container that preserves the pixel data. This never grows the file:
    /// only VP8 with ALPH needs a VP8X chunk. VP8L's alpha presence is read from its own header.
    fn essentials(&self) -> Vec<u8> {
        let alpha_len = self.alpha.as_ref().map_or(0, |chunk| chunk.wire.len());
        let canvas_len = if self.alpha.is_some() { 18 } else { 0 };
        let len = 12 + canvas_len + alpha_len + self.image.wire.len();
        let mut file = Vec::with_capacity(len);
        file.extend_from_slice(self.riff_header);
        file[4..8].copy_from_slice(&((len - 8) as u32).to_le_bytes());
        if let (Some(canvas), Some(alpha)) = (self.canvas, &self.alpha) {
            // Keep dimensions and the alpha flag only, not animation or metadata flags.
            file.extend_from_slice(b"VP8X\x0a\0\0\0");
            file.extend_from_slice(&[ALPHA_FLAG, 0, 0, 0]);
            file.extend_from_slice(&canvas[4..]);
            file.extend_from_slice(alpha.wire);
        }
        file.extend_from_slice(self.image.wire);
        file
    }

    /// Count the worst of the decode phases and the conversion from RGBA to RGB. `file_len` covers
    /// the (possibly smaller) essentials copy. The original file is charged as encoded bytes.
    pub fn working_set(&self, file_len: u64) -> Option<u64> {
        let w = u64::from(self.width);
        let h = u64::from(self.height);
        let pixels = w.checked_mul(h)?;
        let rgb = pixels.checked_mul(3)?;
        let rgba = pixels.checked_mul(4)?;
        let fixed = 1 << 20; // decoder objects, headers, and fixed-size row/partition state
        if self.image.tag == b"VP8L" {
            return rgb
                .checked_add(rgba)?
                .checked_add(vp8l_scratch(w, h)?)?
                .checked_add(file_len)?
                .checked_add(fixed);
        }

        // image-webp 0.2.5, lossy/mod.rs:543–559: padded Y, U and V planes (256+64+64 bytes per
        // macroblock) and per-column prediction state/borders (less than 128 bytes per MB column).
        let mb_width = w.div_ceil(16);
        let planes = mb_width.checked_mul(h.div_ceil(16))?.checked_mul(384)?;
        // MacroBlock (21 bytes) per macroblock, including both allocations during Vec growth
        // (lossy/mod.rs:113–120,1280). Round up 3 * 21 to 64 bytes per macroblock.
        let macroblocks = mb_width.checked_mul(h.div_ceil(16))?.checked_mul(64)?;
        let columns = mb_width.checked_mul(128)?;
        // lossy/mod.rs:367–395, 561–565: retained aligned partitions, plus the final partition's
        // Vec read-to-end staging (including its growth). Up to one bad u24 declared length can
        // allocate 16 MiB before read_exact fails; preceding reads must have fit in this VP8 chunk.
        let vp8_len = self.image.payload.len() as u64;
        let partitions = vp8_len.checked_mul(3)?.max(vp8_len.checked_add(1 << 24)?);
        let output = if self.alpha.is_some() { rgba } else { rgb };
        let vp8_peak = output
            .checked_add(planes)?
            .checked_add(columns)?
            .checked_add(macroblocks)?
            .checked_add(partitions)?;
        let mut peak = vp8_peak;
        if let Some(alpha) = &self.alpha {
            // decoder.rs:705–734, extended.rs: the YUV frame outlives the partition decoder and
            // is still live during ALPH decode. ALPH reads directly from a checked chunk range.
            let mut alpha_scratch = pixels;
            if alpha.payload[0] & 3 == 1 {
                alpha_scratch = alpha_scratch
                    .checked_add(rgba)?
                    .checked_add(vp8l_scratch(w, h)?)?;
            }
            peak = peak
                .max(output.checked_add(planes)?.checked_add(alpha_scratch)?)
                .max(rgba.checked_add(rgb)?);
        }
        peak.checked_add(file_len)?.checked_add(fixed)
    }

    pub fn pixels(
        &self,
        dimensions: (u32, u32),
        working_set: usize,
    ) -> Result<(Vec<u8>, usize), VisionError> {
        let file = self.essentials();
        let mut decoder = WebPDecoder::new(Cursor::new(file.as_slice())).map_err(decode_error)?;
        decoder.set_memory_limit(working_set);
        decoder.set_lossless_huffman_limit(LOSSLESS_HUFFMAN_BYTES);
        if decoder.dimensions() != dimensions || decoder.is_animated() {
            return Err(unsupported("frame the decoder reads differently"));
        }
        let channels = if decoder.has_alpha() { 4 } else { 3 };
        let size = decoder
            .output_buffer_size()
            .filter(|&size| {
                size <= working_set
                    && Some(size)
                        == (dimensions.0 as usize)
                            .checked_mul(dimensions.1 as usize)
                            .and_then(|pixels| pixels.checked_mul(channels))
            })
            .ok_or_else(|| unsupported("unexpected decoder output size"))?;
        let mut output = vec![0; size];
        decoder.read_image(&mut output).map_err(decode_error)?;
        Ok((output, channels))
    }
}

// image-webp 0.2.5 lossless/decoder/mod.rs (read_transforms, read_huffman_codes): at most two
// retained 4-byte predictor/colour transform images with minimum 4x4 subsampling blocks.
// The entropy sub-image is at most the same size and can coexist with its 2-byte/group-index
// map. The fixed allowance covers the palette, row scratch, colour cache (8 KiB), Huffman code
// length/sort scratch and the vendored decoder's 8 KiB stack staging for secondary tables.
fn vp8l_scratch(width: u64, height: u64) -> Option<u64> {
    width
        .div_ceil(4)
        .checked_mul(height.div_ceil(4))?
        .checked_mul(4 + 4 + 4 + 2)?
        .checked_add(LOSSLESS_HUFFMAN_BYTES as u64)
}

fn vp8_dimensions(payload: &[u8]) -> Result<(u32, u32), VisionError> {
    let (header, body) = payload
        .split_first_chunk::<10>()
        .ok_or_else(|| invalid("truncated VP8 header"))?;
    let tag = le24([header[0], header[1], header[2]]);
    if tag & 1 != 0 || (tag >> 1) & 7 > 3 || header[3..6] != [0x9d, 0x01, 0x2a] {
        return Err(invalid("invalid VP8 keyframe header"));
    }
    if (tag >> 5) as usize > body.len() {
        return Err(invalid("VP8 first partition exceeds chunk size"));
    }
    let w = u16::from_le_bytes([header[6], header[7]]) & 0x3fff;
    let h = u16::from_le_bytes([header[8], header[9]]) & 0x3fff;
    Ok((w.into(), h.into()))
}

fn vp8l_dimensions(payload: &[u8]) -> Result<(u32, u32), VisionError> {
    let Some((&0x2f, rest)) = payload.split_first() else {
        return Err(invalid("invalid VP8L signature"));
    };
    let (header, _) = rest
        .split_first_chunk::<4>()
        .ok_or_else(|| invalid("truncated VP8L header"))?;
    let header = u32::from_le_bytes(*header);
    if header >> 29 != 0 {
        return Err(invalid("invalid VP8L version"));
    }
    Ok(((header & 0x3fff) + 1, ((header >> 14) & 0x3fff) + 1))
}

fn le24([a, b, c]: [u8; 3]) -> u32 {
    u32::from_le_bytes([a, b, c, 0])
}

fn invalid(message: &str) -> VisionError {
    VisionError::Decode {
        format: ImageFormat::Webp,
        message: message.to_owned(),
    }
}

fn unsupported(reason: &'static str) -> VisionError {
    VisionError::UnsupportedImage {
        format: ImageFormat::Webp,
        reason,
    }
}

fn decode_error(error: image_webp::DecodingError) -> VisionError {
    invalid(&error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_webp_lossless_huffman_budget_applies_to_images_and_alpha() {
        for file in [
            include_bytes!("../tests/fixtures/webp/synth_33x17_lossless.webp").as_slice(),
            include_bytes!("../tests/fixtures/webp/synth_37x29_alpha_q90.webp").as_slice(),
        ] {
            let header = Header::read(file).unwrap();
            if let Some(alpha) = &header.alpha {
                // Exercise the VP8L alpha path, not a raw ALPH plane.
                assert_eq!(alpha.payload[0] & 3, 1);
            }
            let essentials = header.essentials();
            let mut decoder = WebPDecoder::new(Cursor::new(&essentials)).unwrap();
            let mut output = vec![0; decoder.output_buffer_size().unwrap()];
            decoder.set_lossless_huffman_limit(0);
            assert!(matches!(
                decoder.read_image(&mut output),
                Err(image_webp::DecodingError::MemoryLimitExceeded)
            ));
            decoder.set_lossless_huffman_limit(LOSSLESS_HUFFMAN_BYTES);
            decoder.read_image(&mut output).unwrap();
        }
    }

    #[test]
    fn vision_webp_decoded_dimensions_must_match_inspection() {
        let file = include_bytes!("../tests/fixtures/webp/synth_61x43_q90.webp");
        let header = Header::read(file).unwrap();
        let working_set = header.working_set(file.len() as u64).unwrap() as usize;
        assert_eq!(
            header.pixels((43, 61), working_set).unwrap_err(),
            unsupported("frame the decoder reads differently")
        );
    }
}
