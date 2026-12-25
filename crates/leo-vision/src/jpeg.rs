//! A JPEG's frame facts, read by walking its markers up to the first scan, without the decoder: they decide whether
//! the file is accepted and how much memory its decode may take before the decoder allocates anything.

use crate::{ImageFormat, VisionError};

/// What the frame header (SOF) and the first scan header (SOS) say.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Frame {
    pub width: u32,
    pub height: u32,
    /// SOF2 rather than SOF0/SOF1.
    pub progressive: bool,
    /// Each component's horizontal and vertical sampling factors, 1 to 4.
    pub sampling: Vec<(u32, u32)>,
    /// Whether the first scan holds every component; a sequential frame whose components come in separate scans
    /// has all its coefficients buffered.
    pub interleaved: bool,
}

fn malformed(message: &str) -> VisionError {
    VisionError::Decode {
        format: ImageFormat::Jpeg,
        message: message.to_owned(),
    }
}

fn unsupported(reason: &'static str) -> VisionError {
    VisionError::UnsupportedImage {
        format: ImageFormat::Jpeg,
        reason,
    }
}

impl Frame {
    /// Reads the markers from SOI to the first SOS. Accepts Huffman-coded baseline, extended sequential and
    /// progressive frames of 8-bit samples with one (gray) or three (YCbCr or RGB) components.
    pub fn read(file: &[u8]) -> Result<Frame, VisionError> {
        if !file.starts_with(&[0xff, 0xd8]) {
            return Err(malformed("no start-of-image marker"));
        }
        let mut at = 2;
        let mut frame: Option<Frame> = None;
        loop {
            // A marker: 0xFF, optional 0xFF fill bytes, the marker code.
            if file.get(at) != Some(&0xff) {
                return Err(malformed("expected a marker"));
            }
            while file.get(at) == Some(&0xff) {
                at += 1;
            }
            let marker = *file
                .get(at)
                .ok_or_else(|| malformed("file ends in a marker"))?;
            at += 1;
            if matches!(marker, 0x00 | 0x01 | 0xd0..=0xd9) {
                return Err(malformed("unexpected marker before the first scan"));
            }
            let length = file
                .get(at..at + 2)
                .map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])))
                .ok_or_else(|| malformed("file ends in a segment length"))?;
            let segment = length
                .checked_sub(2)
                .and_then(|n| file.get(at + 2..at + 2 + n))
                .ok_or_else(|| malformed("segment runs past the end of the file"))?;
            at += length;
            match marker {
                0xc0..=0xc2 => {
                    if frame.is_some() {
                        return Err(malformed("more than one frame header"));
                    }
                    frame = Some(Self::sof(segment, marker == 0xc2)?);
                }
                0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf => {
                    return Err(unsupported(
                        "lossless, hierarchical or arithmetic-coded JPEG",
                    ));
                }
                0xda => {
                    let mut frame =
                        frame.ok_or_else(|| malformed("scan before the frame header"))?;
                    let ns = usize::from(
                        *segment
                            .first()
                            .ok_or_else(|| malformed("empty scan header"))?,
                    );
                    if ns == 0 || ns > frame.sampling.len() {
                        return Err(malformed("bad scan component count"));
                    }
                    frame.interleaved = ns == frame.sampling.len();
                    return Ok(frame);
                }
                _ => {}
            }
        }
    }

    fn sof(segment: &[u8], progressive: bool) -> Result<Frame, VisionError> {
        let [precision, h0, h1, w0, w1, count, ref components @ ..] = *segment else {
            return Err(malformed("short frame header"));
        };
        if precision != 8 {
            return Err(unsupported("sample precision other than 8 bits"));
        }
        let count = usize::from(count);
        if count != 1 && count != 3 {
            // 4 components are CMYK or YCCK; 2 has no colour interpretation.
            return Err(unsupported(
                "component count other than 1 (gray) or 3 (YCbCr or RGB)",
            ));
        }
        if components.len() < 3 * count {
            return Err(malformed("short frame header"));
        }
        let sampling = components
            .chunks(3)
            .take(count)
            .map(|c| (u32::from(c[1] >> 4), u32::from(c[1] & 15)))
            .collect::<Vec<_>>();
        if sampling
            .iter()
            .any(|&(h, v)| !(1..=4).contains(&h) || !(1..=4).contains(&v))
        {
            return Err(malformed("sampling factor outside 1 to 4"));
        }
        Ok(Frame {
            width: u32::from(u16::from_be_bytes([w0, w1])),
            height: u32::from(u16::from_be_bytes([h0, h1])),
            progressive,
            sampling,
            interleaved: false,
        })
    }

    /// An upper bound, in bytes, of what the JPEG decode holds at once for this frame, the RGB output included, or
    /// `None` on overflow. Derived from zune-jpeg 0.5.17, decoding the file's essentials ([`jpeg_essentials`]):
    /// - the RGB output, `width * height * 3` (`decoder.rs`, `decode`);
    /// - coefficient planes, one per component, for a progressive frame (`i16`, `mcu_prog.rs`) and for a sequential
    ///   one whose components come in separate scans (`i32`, `mcu.rs`, `prepare_baseline_coefficients`):
    ///   `ceil(w / 8hmax) * ceil(h / 8vmax) * h * v` blocks of 64 coefficients, the component's blocks in the
    ///   MCU-padded frame (a frame without subsampling, or a gray one, counts `ceil(w / 8) * ceil(h / 8)`, the same
    ///   or fewer); an interleaved sequential frame decodes one MCU row at a time;
    /// - row buffers (one MCU row of coefficients per component, upsampling rows and scratch): bounded by
    ///   `(components + 1) * 256 * vmax * (padded width + 16)` bytes, about 16 two-byte rows per pixel row of an MCU
    ///   row;
    /// - the essentials copy, at most the file's length; and 1 MiB for the tables, the reused segment-body buffer
    ///   (at most 64 KiB: only DQT, DHT, SOF, DRI, DNL, SOS, APP0 and APP14 segments reach the decoder, none of which
    ///   it keeps a copy of) and fixed state.
    ///
    /// [`jpeg_essentials`]: crate::filter::jpeg_essentials
    pub fn working_set(&self, file_len: u64) -> Option<u64> {
        let (w, h) = (u64::from(self.width), u64::from(self.height));
        let hmax = u64::from(self.sampling.iter().map(|s| s.0).max()?);
        let vmax = u64::from(self.sampling.iter().map(|s| s.1).max()?);
        let mcux = w.div_ceil(8 * hmax);
        let mcuy = h.div_ceil(8 * vmax);
        let coefficient_bytes = if self.progressive {
            2
        } else if self.interleaved {
            0
        } else {
            4
        };
        let mut total = w.checked_mul(h)?.checked_mul(3)?;
        for &(hc, vc) in &self.sampling {
            let plane = mcux
                .checked_mul(mcuy)?
                .checked_mul(u64::from(hc * vc))?
                .checked_mul(64 * coefficient_bytes)?;
            total = total.checked_add(plane)?;
        }
        let padded_w = mcux.checked_mul(8 * hmax)?;
        let rows = (self.sampling.len() as u64 + 1)
            .checked_mul(256 * vmax)?
            .checked_mul(padded_w.checked_add(16)?)?;
        total
            .checked_add(rows)?
            .checked_add(file_len)?
            .checked_add(1 << 20)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SOI, an SOF of the given kind, and an SOS naming `ns` components.
    fn file(sof: u8, precision: u8, w: u16, h: u16, sampling: &[u8], ns: u8) -> Vec<u8> {
        let mut out = vec![0xff, 0xd8, 0xff, 0xe0, 0, 4, 0, 0];
        let mut segment = vec![precision];
        segment.extend_from_slice(&h.to_be_bytes());
        segment.extend_from_slice(&w.to_be_bytes());
        segment.push(sampling.len() as u8);
        for (i, &s) in sampling.iter().enumerate() {
            segment.extend_from_slice(&[i as u8 + 1, s, 0]);
        }
        out.extend_from_slice(&[0xff, sof]);
        out.extend_from_slice(&(segment.len() as u16 + 2).to_be_bytes());
        out.extend_from_slice(&segment);
        out.extend_from_slice(&[0xff, 0xff, 0xda, 0, 3, ns]);
        out
    }

    #[test]
    fn reads_frames() {
        let f = Frame::read(&file(0xc2, 8, 61, 43, &[0x22, 0x11, 0x11], 1)).unwrap();
        assert_eq!(
            f,
            Frame {
                width: 61,
                height: 43,
                progressive: true,
                sampling: vec![(2, 2), (1, 1), (1, 1)],
                interleaved: false,
            }
        );
        let f = Frame::read(&file(0xc0, 8, 1, 1, &[0x11], 1)).unwrap();
        assert!(!f.progressive && f.interleaved);
    }

    #[test]
    fn refuses_other_frames() {
        let unsupported =
            |f: &[u8]| matches!(Frame::read(f), Err(VisionError::UnsupportedImage { .. }));
        assert!(unsupported(&file(0xc3, 8, 8, 8, &[0x11], 1)));
        assert!(unsupported(&file(0xc9, 8, 8, 8, &[0x11], 1)));
        assert!(unsupported(&file(0xc1, 12, 8, 8, &[0x11], 1)));
        assert!(unsupported(&file(0xc0, 8, 8, 8, &[0x11; 4], 4)));
        assert!(unsupported(&file(0xc0, 8, 8, 8, &[0x11; 2], 2)));
        let malformed = |f: &[u8]| matches!(Frame::read(f), Err(VisionError::Decode { .. }));
        assert!(malformed(&file(0xc0, 8, 8, 8, &[0x51], 1)));
        assert!(malformed(&file(0xc0, 8, 8, 8, &[0x10], 1)));
        assert!(malformed(&file(0xc0, 8, 8, 8, &[0x11], 0)));
        let whole = file(0xc0, 8, 8, 8, &[0x11], 1);
        for cut in 0..whole.len() - 1 {
            assert!(malformed(&whole[..cut]), "{cut}");
        }
    }

    #[test]
    fn working_set_counts_coefficient_planes() {
        let rgb = 64 * 48 * 3;
        let progressive = Frame::read(&file(0xc2, 8, 64, 48, &[0x11; 3], 3)).unwrap();
        let baseline = Frame::read(&file(0xc0, 8, 64, 48, &[0x11; 3], 3)).unwrap();
        let separate = Frame::read(&file(0xc0, 8, 64, 48, &[0x11; 3], 1)).unwrap();
        let rows = 4 * 256 * 64 + 4 * 256 * 16;
        let fixed = rgb + rows + (1 << 20);
        assert_eq!(baseline.working_set(0), Some(fixed));
        assert_eq!(progressive.working_set(0), Some(fixed + 3 * 64 * 48 * 2));
        assert_eq!(separate.working_set(0), Some(fixed + 3 * 64 * 48 * 4));
        assert_eq!(baseline.working_set(10), Some(fixed + 10));
        // 4:2:0 at 6000x4000: luma 375 x 250 MCUs of 4 blocks, chroma one block each.
        let f = Frame::read(&file(0xc2, 8, 6000, 4000, &[0x22, 0x11, 0x11], 1)).unwrap();
        let coefficients = 375 * 250 * (4 + 1 + 1) * 64 * 2;
        let rows = 4 * 256 * 2 * (6000 + 16);
        assert_eq!(
            f.working_set(0),
            Some(6000 * 4000 * 3 + coefficients + rows + (1 << 20))
        );
    }

    /// The largest working set of any JPEG within the default dimension, pixel and file limits, over every
    /// accepted layout: sizes at the limits (and one short of an MCU, for the most padding), every sampling factor.
    fn largest_default_working_set() -> u64 {
        let limits = crate::Limits::default();
        let mut sizes = Vec::new();
        for w in [
            limits.max_width,
            limits.max_width - 31,
            6000,
            5016,
            4097,
            3073,
            33,
            1,
        ] {
            let h = (limits.max_pixels / u64::from(w)).min(u64::from(limits.max_height)) as u32;
            for h in [h, h - 31] {
                sizes.extend([(w, h), (h, w)]);
            }
        }
        let factors: Vec<(u32, u32)> = (1..=4).flat_map(|h| (1..=4).map(move |v| (h, v))).collect();
        let mut samplings: Vec<Vec<(u32, u32)>> = factors.iter().map(|&f| vec![f]).collect();
        for &a in &factors {
            for &b in &factors {
                for &c in &factors {
                    samplings.push(vec![a, b, c]);
                }
            }
        }
        let mut largest = 0;
        for &(width, height) in &sizes {
            for sampling in &samplings {
                for (progressive, interleaved) in [(true, true), (false, true), (false, false)] {
                    let frame = Frame {
                        width,
                        height,
                        progressive,
                        sampling: sampling.clone(),
                        interleaved,
                    };
                    largest = largest.max(frame.working_set(limits.max_encoded_bytes).unwrap());
                }
            }
        }
        largest
    }

    #[test]
    fn default_limits_admit_every_accepted_jpeg() {
        let largest = largest_default_working_set();
        assert!(
            largest <= crate::Limits::default().max_decoded_bytes,
            "{largest}"
        );
        // A separate-scan baseline frame of 3x4 sampling factors, 8161 x 3083: 3 bytes of RGB and 12 of coefficients
        // per padded pixel, and tall MCU rows.
        assert!(largest > 400 << 20, "{largest}");
    }
}
