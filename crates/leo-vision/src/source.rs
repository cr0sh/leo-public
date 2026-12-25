//! Data URL parsing: inline base64-encoded PNG, JPEG and WebP only.
//!
//! The scheme, media type and `base64` parameter are matched without regard to ASCII case (RFC 2397 and RFC 2045
//! make them case-insensitive); no other parameter (`charset=`, `name=`, …) and no whitespace anywhere is accepted.
//! The payload is the standard base64 alphabet with canonical padding. The declared media type must agree with the
//! file's magic bytes: a JPEG sent as `image/png` is refused rather than sniffed, so the request says what it holds.

use std::fmt;

use base64::Engine;

use crate::VisionError;

/// The image file formats accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageFormat {
    Png,
    Jpeg,
    Webp,
}

impl ImageFormat {
    pub(crate) fn matches(self, bytes: &[u8]) -> bool {
        match self {
            ImageFormat::Png => bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
            ImageFormat::Jpeg => bytes.starts_with(b"\xff\xd8\xff"),
            ImageFormat::Webp => bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP"),
        }
    }
}

impl fmt::Display for ImageFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ImageFormat::Png => "PNG",
            ImageFormat::Jpeg => "JPEG",
            ImageFormat::Webp => "WebP",
        })
    }
}

/// The longest `data:` URL header (before the comma) looked at; the accepted ones are far shorter.
const MAX_HEADER: usize = 64;

/// A parsed data URL whose payload is not decoded yet.
pub(crate) struct DataUrl<'a> {
    pub format: ImageFormat,
    payload: &'a str,
}

impl<'a> DataUrl<'a> {
    pub fn parse(url: &'a str) -> Result<Self, VisionError> {
        let Some(rest) = strip_prefix_ignore_case(url, "data:") else {
            return Err(VisionError::UnsupportedSource);
        };
        let header_end = rest
            .bytes()
            .take(MAX_HEADER + 1)
            .position(|b| b == b',')
            .ok_or(VisionError::MalformedDataUrl("no comma within the header"))?;
        let (header, payload) = (&rest[..header_end], &rest[header_end + 1..]);
        let (media_type, params) = header.split_once(';').unwrap_or((header, ""));
        let format = if media_type.eq_ignore_ascii_case("image/png") {
            ImageFormat::Png
        } else if media_type.eq_ignore_ascii_case("image/jpeg") {
            ImageFormat::Jpeg
        } else if media_type.eq_ignore_ascii_case("image/webp") {
            ImageFormat::Webp
        } else {
            return Err(VisionError::UnsupportedMediaType(media_type.to_owned()));
        };
        if !params.eq_ignore_ascii_case("base64") {
            return Err(VisionError::MalformedDataUrl(
                "expected exactly one parameter, ;base64",
            ));
        }
        Ok(DataUrl { format, payload })
    }

    /// The exact length of the decoded file, from the payload's length and padding alone.
    pub fn decoded_len(&self) -> Result<u64, VisionError> {
        let len = self.payload.len();
        if !len.is_multiple_of(4) {
            return Err(VisionError::InvalidBase64(
                "length is not a multiple of 4".to_owned(),
            ));
        }
        let padding = self
            .payload
            .bytes()
            .rev()
            .take(2)
            .take_while(|&b| b == b'=')
            .count();
        Ok((len / 4 * 3 - padding) as u64)
    }

    /// The file's bytes, checked to start with the declared format's magic. Call only after charging
    /// [`decoded_len`](Self::decoded_len) against the limits: this allocates exactly that much, once.
    pub fn decode(&self) -> Result<Vec<u8>, VisionError> {
        let invalid = |message: String| VisionError::InvalidBase64(message);
        let len = usize::try_from(self.decoded_len()?)
            .map_err(|_| invalid("payload too long".to_owned()))?;
        let mut bytes = vec![0; len];
        let written = base64::engine::general_purpose::STANDARD
            .decode_slice(self.payload, &mut bytes)
            .map_err(|e| invalid(e.to_string()))?;
        if written != len {
            return Err(invalid("padding does not match the payload".to_owned()));
        }
        if !self.format.matches(&bytes) {
            return Err(VisionError::FormatMismatch {
                declared: self.format,
            });
        }
        Ok(bytes)
    }
}

fn strip_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix)
        .then(|| &s[prefix.len()..])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(url: &str) -> Result<DataUrl<'_>, VisionError> {
        DataUrl::parse(url)
    }

    #[test]
    fn accepts_png_jpeg_and_webp_any_case() {
        assert_eq!(
            parse("data:image/png;base64,AAAA").unwrap().format,
            ImageFormat::Png
        );
        assert_eq!(
            parse("DATA:Image/JPEG;BASE64,AAAA").unwrap().format,
            ImageFormat::Jpeg
        );
        assert_eq!(
            parse("Data:IMAGE/WebP;Base64,AAAA").unwrap().format,
            ImageFormat::Webp
        );
    }

    #[test]
    fn refuses_other_sources() {
        for url in [
            "https://example.com/a.png",
            "http://example.com/a.png",
            "file:///a.png",
            "/a.png",
            "a.png",
            " data:image/png;base64,AAAA",
            "",
        ] {
            assert_eq!(
                parse(url).err(),
                Some(VisionError::UnsupportedSource),
                "{url}"
            );
        }
    }

    #[test]
    fn refuses_other_media_types_and_parameters() {
        assert_eq!(
            parse("data:image/gif;base64,AAAA").err(),
            Some(VisionError::UnsupportedMediaType("image/gif".to_owned()))
        );
        assert_eq!(
            parse("data:image/jpg;base64,AAAA").err(),
            Some(VisionError::UnsupportedMediaType("image/jpg".to_owned()))
        );
        assert_eq!(
            parse("data:;base64,AAAA").err(),
            Some(VisionError::UnsupportedMediaType(String::new()))
        );
        for url in [
            "data:image/png,AAAA",
            "data:image/png;charset=utf-8;base64,AAAA",
            "data:image/png;base64;x=y,AAAA",
            "data:image/png; base64,AAAA",
        ] {
            assert!(
                matches!(parse(url), Err(VisionError::MalformedDataUrl(_))),
                "{url}"
            );
        }
        let long = format!("data:image/png;{},AAAA", "x".repeat(MAX_HEADER));
        assert!(matches!(
            parse(&long),
            Err(VisionError::MalformedDataUrl(_))
        ));
        assert!(matches!(
            parse("data:image/png;base64"),
            Err(VisionError::MalformedDataUrl(_))
        ));
    }

    #[test]
    fn decoded_len_is_exact() {
        for (payload, len) in [
            ("", 0),
            ("AAAA", 3),
            ("AAA=", 2),
            ("AA==", 1),
            ("AAAAAA==", 4),
        ] {
            let url = format!("data:image/png;base64,{payload}");
            assert_eq!(
                parse(&url).unwrap().decoded_len().unwrap(),
                len,
                "{payload}"
            );
        }
        assert!(matches!(
            parse("data:image/png;base64,AAA").unwrap().decoded_len(),
            Err(VisionError::InvalidBase64(_))
        ));
    }

    #[test]
    fn refuses_bad_base64_and_wrong_magic() {
        for payload in ["AA AA", "AA\nAA", "A=AA", "AAA*", "AB==", "-_-_"] {
            let url = format!("data:image/png;base64,{payload}");
            assert!(
                matches!(
                    parse(&url).unwrap().decode(),
                    Err(VisionError::InvalidBase64(_))
                ),
                "{payload}"
            );
        }
        let png_magic = "iVBORw0KGgo="; // the 8-byte PNG signature
        let url = format!("data:image/jpeg;base64,{png_magic}");
        assert_eq!(
            parse(&url).unwrap().decode().err(),
            Some(VisionError::FormatMismatch {
                declared: ImageFormat::Jpeg
            })
        );
        let url = format!("data:image/png;base64,{png_magic}");
        assert_eq!(parse(&url).unwrap().decode().unwrap(), b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn checks_webp_magic_at_both_offsets() {
        let riff = b"RIFF\x04\x00\x00\x00WEBP";
        for (mime, bytes, declared) in [
            ("image/png", riff.as_slice(), ImageFormat::Png),
            ("image/webp", b"\x89PNG\r\n\x1a\n", ImageFormat::Webp),
            ("image/webp", b"RIFF\x04\x00\x00\x00WAVE", ImageFormat::Webp),
            ("image/webp", b"RIFX\x04\x00\x00\x00WEBP", ImageFormat::Webp),
        ] {
            let payload = base64::engine::general_purpose::STANDARD.encode(bytes);
            let url = format!("data:{mime};base64,{payload}");
            assert_eq!(
                parse(&url).unwrap().decode().unwrap_err(),
                VisionError::FormatMismatch { declared },
            );
        }
        let payload = base64::engine::general_purpose::STANDARD.encode(riff);
        let url = format!("data:image/webp;base64,{payload}");
        assert_eq!(parse(&url).unwrap().decode().unwrap(), riff);
    }
}
