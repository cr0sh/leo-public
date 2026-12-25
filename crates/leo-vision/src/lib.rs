//! leo-vision: the CPU side of image input, between the chat layer and the vision encoder. No GPU, no network, no
//! filesystem: every image arrives inline as a `data:` URL in the request. The semantics are DeepSeek-V4.1-Flash-1214's
//! reference preprocessing (`Image.open(…).convert("RGB")`, Pillow's `ImageOps.pad`, mean/std 0.5 normalisation to
//! bf16, 14-pixel patches, 3x3 aligner windows).
//!
//! For the chat layer, per request:
//! - [`RequestBudget::prepare`] takes an inline PNG, JPEG or WebP `data:` URL with `;base64`, checks it
//!   against the per-image and per-request [`Limits`] before each allocation that grows with the input, decodes it
//!   ([`RequestBudget::load`], to an [`RgbImage`]) and prepares it for the encoder ([`PreparedImage`]: its
//!   [`GridPlan`], its bf16 [`Patches`] and its [`ImageDigest`]). Remote (`http(s)://`) and file sources are refused.
//! - To defer pixel work until an encoder cache miss, use [`RequestBudget::inspect`] instead. It applies the
//!   same limits up through header validation and returns the grid plan and [`FileDigest`] without decoding
//!   pixels. Use [`EncodedImage::patches`] on a miss and cache only after successful decoding and encoding.
//! - [`expand_placeholders`] replaces each image placeholder token of the prompt with the image's span and returns
//!   the token types; each [`Span`] says which embedding fills each of its rows ([`Slot`]).
//!
//! The pieces are public for the encoder and its tests: [`GridPlan::new`], [`pad`], [`Patches::new`],
//! [`RgbImage::digest`]. [`Recipe::FLASH_1214`] holds every parameter, and all of it is in the digest.
//!
//! Exactness: the grid plan, resizing and padding (a port of Pillow 13.0.0, see `src/PROVENANCE.md`), normalisation
//! and the patch layout match the reference's fixtures bit for bit. Decoding equals Pillow 13.0.0's on the tested
//! corpus and the pinned fixtures; `decode.rs` says what was tested, and which valid inputs Leo refuses.
//!
//! Decoding is strict and never panics on malformed input: every failure is a [`VisionError`]. Image headers are
//! read and checked, the decode's working set included, before the decoder allocates anything that grows with the
//! image.
//!
//! Memory per image, at most: the file (`max_encoded_bytes`); the decode's working set, the RGB result included
//! (`max_decoded_bytes`, see there; 448 MiB by default); after decoding, besides the RGB result, one resize
//! intermediate of up to about `max(input pixels, padded pixels) x 3` bytes, the padded image (at most 1 801 044
//! pixels, 5.4 MB, for FLASH_1214) and its patches (at most 10.8 MB).

mod decode;
mod digest;
mod expand;
mod filter;
mod jpeg;
mod limits;
mod patches;
mod plan;
mod recipe;
mod resize;
mod source;
mod webp;

pub use decode::RgbImage;
pub use digest::{FileDigest, ImageDigest};
pub use expand::{Expanded, Slot, Span, TokenType, expand_placeholders};
pub use limits::{EncodedImage, Limits, RequestBudget};
pub use patches::{Patches, PreparedImage};
pub use plan::GridPlan;
pub use recipe::Recipe;
pub use resize::pad;
pub use source::ImageFormat;

/// Why an image or prompt was refused. Every variant but [`VisionError::PaddedSize`] (a caller's mistake) is a
/// problem with the request.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum VisionError {
    #[error("only inline data: URLs are supported; remote and file image sources are not")]
    UnsupportedSource,
    #[error("malformed data: URL: {0}")]
    MalformedDataUrl(&'static str),
    #[error("unsupported image media type {0:?}; expected image/png, image/jpeg or image/webp")]
    UnsupportedMediaType(String),
    #[error("invalid base64 in data: URL: {0}")]
    InvalidBase64(String),
    #[error("image content is not a {declared} file")]
    FormatMismatch { declared: ImageFormat },
    #[error("too many images in the request (limit {limit})")]
    TooManyImages { limit: u32 },
    #[error("image file is {bytes} bytes, over the {limit}-byte limit")]
    EncodedTooLarge { bytes: u64, limit: u64 },
    #[error("images in the request total {bytes} bytes, over the {limit}-byte limit")]
    RequestEncodedTooLarge { bytes: u64, limit: u64 },
    #[error(
        "image is {width}x{height}, over the limits ({max_width}x{max_height}, {max_pixels} pixels)"
    )]
    DimensionsTooLarge {
        width: u32,
        height: u32,
        max_width: u32,
        max_height: u32,
        max_pixels: u64,
    },
    #[error("image would decode to {bytes} bytes, over the {limit}-byte limit")]
    DecodedTooLarge { bytes: u64, limit: u64 },
    #[error("images in the request total {pixels} pixels, over the {limit}-pixel limit")]
    RequestPixelsTooLarge { pixels: u64, limit: u64 },
    #[error("image has no pixels")]
    EmptyImage,
    #[error("unsupported {format} image: {reason}")]
    UnsupportedImage {
        format: ImageFormat,
        reason: &'static str,
    },
    #[error("no grid plan fits a {width}x{height} image within the recipe's token limit")]
    NoGridPlan { width: u32, height: u32 },
    #[error("image is {width}x{height}, not its plan's padded size")]
    PaddedSize { width: u32, height: u32 },
    #[error("the prompt has {placeholders} image placeholders for {images} images")]
    PlaceholderCount { placeholders: usize, images: usize },
    #[error("invalid {format} image: {message}")]
    Decode {
        format: ImageFormat,
        message: String,
    },
}
