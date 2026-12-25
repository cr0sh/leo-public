//! The bytes a decoder is given: the file without the metadata that does not change the pixels.
//!
//! The decoders keep copies of metadata they parse (png 0.18.1 keeps `eXIf`, text and ICC chunks in its `Info` while
//! its chunk buffer keeps its doubled capacity; zune-jpeg 0.5.17 keeps every APP2 ICC segment and its records), which
//! could make a small image with large metadata take several times its file in memory. So the decoders only see what
//! decoding needs; the copy is at most the file's length, and it is what the working set charges for metadata.
//! Pillow's `convert("RGB")` uses none of what is dropped (no gamma, colour management or EXIF orientation), so the
//! pixels are the same.

use crate::{ImageFormat, VisionError};

fn malformed(format: ImageFormat, message: &str) -> VisionError {
    VisionError::Decode {
        format,
        message: message.to_owned(),
    }
}

/// The CRC-32 of PNG chunks (ISO 3309), table-driven.
const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[n] = c;
        n += 1;
    }
    table
};

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |c, &b| {
        CRC_TABLE[usize::from((c as u8) ^ b)] ^ (c >> 8)
    })
}

/// What a PNG's IHDR says, read without the decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PngHeader {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    /// 0 gray, 2 RGB, 3 palette, 4 gray and alpha, 6 RGB and alpha.
    pub color_type: u8,
}

impl PngHeader {
    /// The signature and the IHDR chunk that must follow it, checked (CRC, field values) as the decoder would.
    pub fn read(file: &[u8]) -> Result<PngHeader, VisionError> {
        let bad = |message| malformed(ImageFormat::Png, message);
        let head = file.get(..33).ok_or_else(|| bad("file ends inside IHDR"))?;
        if &head[..8] != b"\x89PNG\r\n\x1a\n" {
            return Err(bad("no signature"));
        }
        if head[8..16] != *b"\0\0\0\x0dIHDR" {
            return Err(bad("first chunk is not a 13-byte IHDR"));
        }
        if crc32(&head[12..29]) != u32::from_be_bytes([head[29], head[30], head[31], head[32]]) {
            return Err(bad("chunk CRC mismatch"));
        }
        let field =
            |at: usize| u32::from_be_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
        let (width, height) = (field(16), field(20));
        let [bit_depth, color_type, compression, filter, interlace] =
            [24, 25, 26, 27, 28].map(|at| head[at]);
        let depth_ok = match color_type {
            0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
            3 => matches!(bit_depth, 1 | 2 | 4 | 8),
            2 | 4 | 6 => matches!(bit_depth, 8 | 16),
            _ => false,
        };
        if !depth_ok
            || compression != 0
            || filter != 0
            || interlace > 1
            || width > i32::MAX as u32
            || height > i32::MAX as u32
        {
            return Err(bad("invalid IHDR"));
        }
        Ok(PngHeader {
            width,
            height,
            bit_depth,
            color_type,
        })
    }
}

/// The PNG signature and its `IHDR`, `PLTE`, `tRNS`, `IDAT` and `IEND` chunks, in order. Only ancillary chunks
/// (lowercase first letter) are dropped, after their CRC is checked (Pillow refuses a file with a bad CRC in any
/// chunk); nothing the decoder would have refused on the whole file is hidden from it:
/// - an unknown critical chunk is refused here, as png 0.18.1 refuses it (`stream.rs`, `start_chunk`);
/// - `IDAT` chunks must be consecutive in the file itself, not only once the chunks between them are dropped;
/// - every critical chunk is passed on in order, so the decoder still checks `IHDR` coming first and once, `PLTE`
///   at most once and before `IDAT`, `tRNS` placement (it is passed on too) and that `IDAT` exists.
///
/// Also refused: an animated PNG (`acTL`), a chunk type that is not four ASCII letters, and a file that ends before
/// `IEND`. Anything after `IEND` is ignored, as both the decoder and Pillow ignore it.
pub(crate) fn png_essentials(file: &[u8]) -> Result<Vec<u8>, VisionError> {
    let bad = |message| malformed(ImageFormat::Png, message);
    let (signature, mut rest) = file
        .split_at_checked(8)
        .ok_or_else(|| bad("no signature"))?;
    // One allocation of the file's length: the copy never grows past what the working set charges for it.
    let mut out = Vec::with_capacity(file.len());
    out.extend_from_slice(signature);
    let mut first = true;
    // Whether IDAT chunks have started, and whether another chunk came after them.
    let (mut in_idat, mut after_idat) = (false, false);
    loop {
        let (head, _) = rest
            .split_at_checked(8)
            .ok_or_else(|| bad("file ends inside a chunk header"))?;
        let length = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let kind: [u8; 4] = [head[4], head[5], head[6], head[7]];
        let (chunk, tail) = rest
            .split_at_checked(
                length
                    .checked_add(12)
                    .ok_or_else(|| bad("chunk too long"))?,
            )
            .ok_or_else(|| bad("file ends inside a chunk"))?;
        rest = tail;
        if !kind.iter().all(u8::is_ascii_alphabetic) {
            return Err(bad("chunk type is not four letters"));
        }
        let crc = u32::from_be_bytes([
            chunk[8 + length],
            chunk[9 + length],
            chunk[10 + length],
            chunk[11 + length],
        ]);
        if crc32(&chunk[4..8 + length]) != crc {
            return Err(bad("chunk CRC mismatch"));
        }
        if first && &kind != b"IHDR" {
            return Err(bad("first chunk is not IHDR"));
        }
        first = false;
        if &kind == b"IDAT" {
            if after_idat {
                return Err(bad("IDAT chunks are not consecutive"));
            }
            in_idat = true;
        } else if in_idat {
            after_idat = true;
        }
        match &kind {
            b"acTL" => {
                return Err(VisionError::UnsupportedImage {
                    format: ImageFormat::Png,
                    reason: "animated PNG",
                });
            }
            b"IHDR" | b"PLTE" | b"tRNS" | b"IDAT" => out.extend_from_slice(chunk),
            b"IEND" => {
                if !in_idat {
                    return Err(bad("no IDAT chunk"));
                }
                out.extend_from_slice(chunk);
                return Ok(out);
            }
            // Ancillary: bit 5 of the first letter set (lowercase).
            _ if kind[0] & 0x20 != 0 => {}
            _ => {
                return Err(VisionError::UnsupportedImage {
                    format: ImageFormat::Png,
                    reason: "unknown critical chunk",
                });
            }
        }
    }
}

/// What a JPEG marker is to the filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JpegMarker {
    /// Decoding needs it: DQT, DHT, SOF0–2, DRI, DNL, SOS, APP0 (JFIF makes three components YCbCr), APP14 (the
    /// Adobe colour transform). Passed on, so the decoder checks its place and count (one SOF, before SOS, …).
    Kept,
    /// Metadata that does not change the pixels: APP1–13, APP15, COM.
    Dropped,
    /// Anything else: SOF3, SOF5–7, SOF9–11, SOF13–15 (lossless, hierarchical, arithmetic-coded), DHP and EXP
    /// (hierarchical), DAC (arithmetic coding), JPG and JPGn, TEM, a second SOI, reserved codes. Refused, never
    /// stripped.
    Refused,
}

fn jpeg_marker(code: u8) -> JpegMarker {
    match code {
        0xdb | 0xc4 | 0xc0..=0xc2 | 0xdd | 0xdc | 0xda | 0xe0 | 0xee => JpegMarker::Kept,
        0xe1..=0xed | 0xef | 0xfe => JpegMarker::Dropped,
        _ => JpegMarker::Refused,
    }
}

/// The JPEG's markers that decoding needs ([`JpegMarker::Kept`]), with its entropy-coded data (restart markers
/// included) and EOI; metadata segments ([`JpegMarker::Dropped`]) are left out, wherever they are, and any other
/// marker is refused. Data between segments and fill bytes are passed on as they are. Anything after EOI is ignored,
/// as both the decoder and Pillow ignore it; a file without EOI is passed on as it ends, for the decoder to refuse.
pub(crate) fn jpeg_essentials(file: &[u8]) -> Result<Vec<u8>, VisionError> {
    let bad = |message| malformed(ImageFormat::Jpeg, message);
    if !file.starts_with(&[0xff, 0xd8]) {
        return Err(bad("no start-of-image marker"));
    }
    let mut out = Vec::with_capacity(file.len());
    out.extend_from_slice(&[0xff, 0xd8]);
    let mut at = 2;
    loop {
        // Scan data, if any, runs to the next marker: 0xFF not followed by 0x00 (a stuffed byte), a restart marker
        // or a fill 0xFF.
        let start = at;
        let marker = loop {
            let Some(&byte) = file.get(at) else {
                out.extend_from_slice(&file[start..]);
                return Ok(out);
            };
            if byte != 0xff {
                at += 1;
                continue;
            }
            let mut next = at + 1;
            while file.get(next) == Some(&0xff) {
                next += 1;
            }
            match file.get(next) {
                Some(0x00 | 0xd0..=0xd7) => at = next + 1,
                Some(&marker) => {
                    out.extend_from_slice(&file[start..at]);
                    at = next + 1;
                    break marker;
                }
                None => {
                    out.extend_from_slice(&file[start..]);
                    return Ok(out);
                }
            }
        };
        if marker == 0xd9 {
            out.extend_from_slice(&[0xff, 0xd9]);
            return Ok(out);
        }
        if jpeg_marker(marker) == JpegMarker::Refused {
            return Err(VisionError::UnsupportedImage {
                format: ImageFormat::Jpeg,
                reason: "marker of an unsupported JPEG mode, or out of place",
            });
        }
        let length = file
            .get(at..at + 2)
            .map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])))
            .ok_or_else(|| bad("file ends in a segment length"))?;
        let segment = file
            .get(at..at + length)
            .filter(|_| length >= 2)
            .ok_or_else(|| bad("segment runs past the end of the file"))?;
        at += length;
        if jpeg_marker(marker) == JpegMarker::Kept {
            out.extend_from_slice(&[0xff, marker]);
            out.extend_from_slice(segment);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = (data.len() as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let crc = crc32(&out[4..]);
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

    #[test]
    fn png_header_is_read_and_checked() {
        let ihdr = |w: u32, h: u32, depth: u8, colour: u8| {
            let mut data = w.to_be_bytes().to_vec();
            data.extend_from_slice(&h.to_be_bytes());
            data.extend_from_slice(&[depth, colour, 0, 0, 0]);
            [b"\x89PNG\r\n\x1a\n".to_vec(), chunk(b"IHDR", &data)].concat()
        };
        assert_eq!(
            PngHeader::read(&ihdr(640, 480, 16, 6)).unwrap(),
            PngHeader {
                width: 640,
                height: 480,
                bit_depth: 16,
                color_type: 6
            }
        );
        let bad = |file: &[u8]| matches!(PngHeader::read(file), Err(VisionError::Decode { .. }));
        assert!(bad(&ihdr(1, 1, 16, 3)));
        assert!(bad(&ihdr(1, 1, 4, 2)));
        assert!(bad(&ihdr(1, 1, 8, 5)));
        assert!(bad(&ihdr(1 << 31, 1, 8, 2)));
        let mut file = ihdr(1, 1, 8, 2);
        file[20] ^= 1;
        assert!(bad(&file));
        assert!(bad(&ihdr(1, 1, 8, 2)[..32]));
    }

    #[test]
    fn crc_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn png_keeps_what_decoding_needs() {
        let sig = b"\x89PNG\r\n\x1a\n".to_vec();
        let ihdr = chunk(b"IHDR", &[0; 13]);
        let idat = chunk(b"IDAT", &[1, 2, 3]);
        let iend = chunk(b"IEND", &[]);
        let file = [
            sig.clone(),
            ihdr.clone(),
            chunk(b"gAMA", &[0; 4]),
            chunk(b"eXIf", &[7; 1000]),
            idat.clone(),
            chunk(b"tEXt", b"a\0b"),
            iend.clone(),
            b"trailing".to_vec(),
        ]
        .concat();
        assert_eq!(
            png_essentials(&file).unwrap(),
            [sig.clone(), ihdr.clone(), idat.clone(), iend.clone()].concat()
        );

        let animated = [
            sig.clone(),
            ihdr.clone(),
            chunk(b"acTL", &[0; 8]),
            idat.clone(),
            iend.clone(),
        ]
        .concat();
        assert!(matches!(
            png_essentials(&animated),
            Err(VisionError::UnsupportedImage { .. })
        ));
        let mut broken = [
            sig.clone(),
            ihdr.clone(),
            chunk(b"tEXt", b"a\0b"),
            idat.clone(),
            iend.clone(),
        ]
        .concat();
        let at = sig.len() + ihdr.len() + 9;
        broken[at] ^= 1;
        assert!(matches!(
            png_essentials(&broken),
            Err(VisionError::Decode { .. })
        ));
        let no_end = [sig.clone(), ihdr.clone(), idat.clone()].concat();
        assert!(matches!(
            png_essentials(&no_end),
            Err(VisionError::Decode { .. })
        ));
        let not_first = [sig.clone(), idat.clone(), ihdr.clone(), iend.clone()].concat();
        assert!(matches!(
            png_essentials(&not_first),
            Err(VisionError::Decode { .. })
        ));
    }

    #[test]
    fn png_structure_is_not_hidden() {
        let sig = b"\x89PNG\r\n\x1a\n".to_vec();
        let ihdr = chunk(b"IHDR", &[0; 13]);
        let idat = chunk(b"IDAT", &[1, 2, 3]);
        let iend = chunk(b"IEND", &[]);
        let file = |middle: &[Vec<u8>]| {
            [
                &[sig.clone(), ihdr.clone()],
                middle,
                std::slice::from_ref(&iend),
            ]
            .concat()
            .concat()
        };
        // An unknown critical chunk is refused, wherever it is; an unknown ancillary one is dropped.
        for at in 0..2 {
            let mut middle = vec![idat.clone()];
            middle.insert(at, chunk(b"QUUX", &[1]));
            assert_eq!(
                png_essentials(&file(&middle)).err(),
                Some(VisionError::UnsupportedImage {
                    format: ImageFormat::Png,
                    reason: "unknown critical chunk"
                })
            );
        }
        let dropped = file(&[chunk(b"quUx", &[1]), idat.clone()]);
        assert_eq!(
            png_essentials(&dropped).unwrap(),
            file(std::slice::from_ref(&idat))
        );
        // IDAT runs must be consecutive in the file, even when what separates them would be dropped.
        let split = file(&[idat.clone(), chunk(b"tEXt", b"a\0b"), idat.clone()]);
        assert!(matches!(
            png_essentials(&split),
            Err(VisionError::Decode { .. })
        ));
        let split = file(&[idat.clone(), chunk(b"PLTE", &[0; 3]), idat.clone()]);
        assert!(matches!(
            png_essentials(&split),
            Err(VisionError::Decode { .. })
        ));
        assert!(png_essentials(&file(&[idat.clone(), idat.clone()])).is_ok());
        // No image data at all.
        assert!(matches!(
            png_essentials(&file(&[chunk(b"tEXt", b"a\0b")])),
            Err(VisionError::Decode { .. })
        ));
        // A chunk type that is not four letters.
        assert!(matches!(
            png_essentials(&file(&[chunk(b"a1bc", &[]), idat.clone()])),
            Err(VisionError::Decode { .. })
        ));
        // Critical chunks are passed on as they come, for the decoder's own order checks (a second IHDR here).
        let twice = file(&[ihdr.clone(), idat.clone()]);
        assert_eq!(png_essentials(&twice).unwrap(), twice);
    }

    #[test]
    fn jpeg_keeps_what_decoding_needs() {
        let segment = |marker: u8, body: &[u8]| {
            let mut out = vec![0xff, marker];
            out.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
            out.extend_from_slice(body);
            out
        };
        let app0 = segment(0xe0, b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0");
        let dqt = segment(0xdb, &[0; 65]);
        let sof = segment(0xc0, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        let sos = segment(0xda, &[1, 1, 0, 0, 63, 0]);
        // Scan data with a stuffed 0xFF, a restart marker and fill bytes before the next marker.
        let scan = vec![0x12, 0xff, 0x00, 0x34, 0xff, 0xd0, 0x56];
        let file = [
            vec![0xff, 0xd8],
            app0.clone(),
            segment(0xe1, &[9; 3000]),
            segment(0xe2, &[9; 3000]),
            dqt.clone(),
            segment(0xfe, b"comment"),
            sof.clone(),
            sos.clone(),
            scan.clone(),
            vec![0xff, 0xff],
            segment(0xed, &[1; 10]),
            vec![0xff, 0xd9, 1, 2, 3],
        ]
        .concat();
        let kept = [
            vec![0xff, 0xd8],
            app0,
            dqt,
            sof,
            sos,
            scan,
            vec![0xff, 0xd9],
        ]
        .concat();
        assert_eq!(jpeg_essentials(&file).unwrap(), kept);
        // Without EOI the file is passed on as it ends.
        assert_eq!(
            jpeg_essentials(&kept[..kept.len() - 2]).unwrap(),
            kept[..kept.len() - 2]
        );
        assert!(jpeg_essentials(&[0xff, 0xd8, 0xff, 0xe1, 0, 9]).is_err());
    }

    #[test]
    fn jpeg_structure_is_not_stripped() {
        let segment = |marker: u8, body: &[u8]| {
            let mut out = vec![0xff, marker];
            out.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
            out.extend_from_slice(body);
            out
        };
        let sof = segment(0xc0, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        let sos = segment(0xda, &[1, 1, 0, 0, 63, 0]);
        let scan = vec![0x12, 0x34];
        // DHP, EXP, SOF3, SOF5–7, SOF9–11, SOF13–15, DAC, JPG, JPGn, TEM, a second SOI, reserved codes: before the
        // frame, between scans and after the last scan.
        for code in [
            0xde, 0xdf, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf, 0xcc, 0xc8,
            0xf0, 0xfd, 0x01, 0xd8, 0x02, 0xbf,
        ] {
            let marker = segment(code, &[0, 0]);
            for file in [
                [
                    vec![0xff, 0xd8],
                    marker.clone(),
                    sof.clone(),
                    sos.clone(),
                    scan.clone(),
                ]
                .concat(),
                [
                    vec![0xff, 0xd8],
                    sof.clone(),
                    sos.clone(),
                    scan.clone(),
                    marker.clone(),
                    sos.clone(),
                ]
                .concat(),
                [
                    vec![0xff, 0xd8],
                    sof.clone(),
                    sos.clone(),
                    scan.clone(),
                    marker.clone(),
                    vec![0xff, 0xd9],
                ]
                .concat(),
            ] {
                assert!(
                    matches!(
                        jpeg_essentials(&file),
                        Err(VisionError::UnsupportedImage { .. })
                    ),
                    "{code:#x}"
                );
            }
        }
        // Kept markers stay where they are, a second SOF included, for the decoder to judge.
        let twice = [
            vec![0xff, 0xd8],
            sof.clone(),
            sof.clone(),
            sos.clone(),
            scan.clone(),
            vec![0xff, 0xd9],
        ]
        .concat();
        assert_eq!(jpeg_essentials(&twice).unwrap(), twice);
        let late = [
            vec![0xff, 0xd8],
            sos.clone(),
            scan.clone(),
            sof.clone(),
            vec![0xff, 0xd9],
        ]
        .concat();
        assert_eq!(jpeg_essentials(&late).unwrap(), late);
        // Every metadata marker is dropped, between scans too.
        for code in (0xe1..=0xed).chain([0xef, 0xfe]) {
            let file = [
                vec![0xff, 0xd8],
                sof.clone(),
                sos.clone(),
                scan.clone(),
                segment(code, &[7; 5]),
                sos.clone(),
                scan.clone(),
                vec![0xff, 0xd9],
            ]
            .concat();
            let kept = [
                vec![0xff, 0xd8],
                sof.clone(),
                sos.clone(),
                scan.clone(),
                sos.clone(),
                scan.clone(),
                vec![0xff, 0xd9],
            ]
            .concat();
            assert_eq!(jpeg_essentials(&file).unwrap(), kept, "{code:#x}");
        }
    }
}
