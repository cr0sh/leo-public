//! Per-image and per-request limits, and the per-request tracker that enforces them while images are loaded.

use std::fmt;

use crate::decode::Decoder;
use crate::source::DataUrl;
use crate::{FileDigest, GridPlan, Patches, PreparedImage, Recipe, RgbImage, VisionError};

/// Bounds on the images of one request. "Encoded bytes" are the image file's bytes (after base64).
///
/// The defaults are sized for chat requests, not taken from the model: images up to 8192 pixels a side, 24
/// megapixels and 20 MiB; a request of 16 images, at most 64 MiB of files and 64 megapixels in all. The default
/// [`max_decoded_bytes`](Self::max_decoded_bytes), 448 MiB, admits every accepted image within the other per-image
/// defaults. By its formula, a PNG takes at most 7 bytes per pixel plus its file (190 MiB at 24 megapixels and
/// 20 MiB); a progressive JPEG 3 bytes per pixel plus 2 per coefficient (a 6000x4000 one with a 20 MiB file: 233 MiB
/// at 4:4:4, 170 MiB at 4:2:0); the most is a sequential JPEG whose components come in separate scans, with large
/// sampling factors (4 bytes per coefficient and MCU rows up to 32 pixels tall: about 417 MiB at the limits).
/// For WebP, the largest decode phase is compressed VP8 alpha, under 362 MiB at the defaults, including
/// the 64 MiB reservation for lossless Huffman groups and tables.
///
/// Any value is safe, `u64::MAX` included: sizes are computed with checked arithmetic, and a working set no
/// allocation could hold is refused whatever the limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Most bytes of one image file. Default 20 MiB.
    pub max_encoded_bytes: u64,
    /// Most bytes one image's decode may hold at once, by this crate's accounting, checked from the header before
    /// the decoder allocates anything that grows with the image. It counts the decoded RGB result, the decoder's
    /// output buffer (PNG: 4 bytes per pixel), its coefficient planes (JPEG: 64 coefficients per 8x8 block of each
    /// component in the MCU-padded frame, 2 bytes each in a progressive frame and 4 in a sequential one whose
    /// components come in separate scans), row buffers, WebP padded YUV planes, partition/transform buffers
    /// and a 64 MiB cap on lossless WebP Huffman allocations, the copy of the file's essentials (at most the
    /// file's length; metadata is dropped), and 1 MiB of fixed state. The bounds are derived from the decoder
    /// sources (png 0.18.1, zune-jpeg 0.5.17, vendored image-webp 0.2.5); see `png_working_set` in `decode.rs`
    /// and `working_set` in `jpeg.rs` and `webp.rs`. Not counted: the file itself (charged as encoded bytes),
    /// and what comes after decoding (resizing, patches), which the recipe bounds. Default 448 MiB.
    pub max_decoded_bytes: u64,
    /// Widest image, in pixels. Default 8192.
    pub max_width: u32,
    /// Tallest image, in pixels. Default 8192.
    pub max_height: u32,
    /// Most pixels (width x height) of one image. Default 24 Mi (25 165 824).
    pub max_pixels: u64,
    /// Most images in one request. Default 16.
    pub max_images: u32,
    /// Most image-file bytes in one request, all images together. Default 64 MiB.
    pub max_request_encoded_bytes: u64,
    /// Most pixels in one request, all images together. Default 64 Mi (67 108 864).
    pub max_request_pixels: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_encoded_bytes: 20 << 20,
            max_decoded_bytes: 448 << 20,
            max_width: 8192,
            max_height: 8192,
            max_pixels: 24 << 20,
            max_images: 16,
            max_request_encoded_bytes: 64 << 20,
            max_request_pixels: 64 << 20,
        }
    }
}

/// Adds `amount` to a request total and refuses it when the sum passes `limit` or overflows. The charge stays
/// either way (an overflow saturates), so a refused image still counts.
fn charge(total: &mut u64, amount: u64, limit: u64) -> Result<(), u64> {
    let sum = total.checked_add(amount);
    *total = sum.unwrap_or(u64::MAX);
    match sum {
        Some(sum) if sum <= limit => Ok(()),
        _ => Err(*total),
    }
}

/// What one request has used of its [`Limits`] so far. The chat layer makes one per request and loads every image
/// through it, in order: each image is charged before the allocations it would cause, so image N is refused before
/// its base64 or pixels are decoded once the request's totals would pass the limits.
///
/// Charges are never taken back: an image refused for any reason still counts as an image, its file bytes count
/// once known (from the base64 length, before anything else is checked), and its pixels once its header has passed
/// the per-image checks. So a client cannot retry its way past the request totals.
#[derive(Debug)]
pub struct RequestBudget {
    limits: Limits,
    images: u32,
    encoded_bytes: u64,
    pixels: u64,
}

impl RequestBudget {
    pub fn new(limits: Limits) -> Self {
        RequestBudget {
            limits,
            images: 0,
            encoded_bytes: 0,
            pixels: 0,
        }
    }

    pub fn limits(&self) -> &Limits {
        &self.limits
    }

    /// Loads one `data:` URL image ([`load`](Self::load)) and prepares it for the encoder under `recipe`.
    pub fn prepare(&mut self, url: &str, recipe: &Recipe) -> Result<PreparedImage, VisionError> {
        PreparedImage::new(&self.load(url)?, recipe)
    }

    /// Charges and checks the URL and image header as in [`load`](Self::load), but does not decode pixels.
    /// Returns the grid and an encoded-file cache key. A successful inspection does not prove the image
    /// body is valid; [`EncodedImage::patches`] can still refuse it on a cache miss.
    pub fn inspect(&mut self, url: &str, recipe: &Recipe) -> Result<EncodedImage, VisionError> {
        let decoder = self.checked_file(url)?;
        let (width, height) = decoder.dimensions();
        let plan = GridPlan::new(width, height, recipe)?;
        let digest = FileDigest::new(decoder.format(), decoder.file(), recipe);
        Ok(EncodedImage {
            decoder,
            plan,
            digest,
            recipe: *recipe,
        })
    }

    /// Parses, checks and decodes one `data:` URL image, charging it to this request. In order: the image count;
    /// the URL's syntax and media type; the file size (exact, from the base64 length), charged then checked against
    /// the request and per-image limits; base64 decoding (into a buffer of exactly that size) and the magic bytes;
    /// the header, checked against the per-image dimension and working-set limits; the pixels, charged then
    /// checked against the request limit; then the decode.
    pub fn load(&mut self, url: &str) -> Result<RgbImage, VisionError> {
        self.checked_file(url)?.decode()
    }

    fn checked_file(&mut self, url: &str) -> Result<Decoder, VisionError> {
        let limits = self.limits;
        if self.images >= limits.max_images {
            return Err(VisionError::TooManyImages {
                limit: limits.max_images,
            });
        }
        self.images += 1;

        let source = DataUrl::parse(url)?;
        let bytes = source.decoded_len()?;
        charge(
            &mut self.encoded_bytes,
            bytes,
            limits.max_request_encoded_bytes,
        )
        .map_err(|total| VisionError::RequestEncodedTooLarge {
            bytes: total,
            limit: limits.max_request_encoded_bytes,
        })?;
        if bytes > limits.max_encoded_bytes {
            return Err(VisionError::EncodedTooLarge {
                bytes,
                limit: limits.max_encoded_bytes,
            });
        }
        let file = source.decode()?;

        let decoder = Decoder::new(source.format, file, &limits)?;
        let (width, height) = decoder.dimensions();
        let pixels = u64::from(width) * u64::from(height);
        charge(&mut self.pixels, pixels, limits.max_request_pixels).map_err(|total| {
            VisionError::RequestPixelsTooLarge {
                pixels: total,
                limit: limits.max_request_pixels,
            }
        })?;
        Ok(decoder)
    }
}

/// An inline image file with a checked header, planned under a specific recipe. Holds the file and its
/// validated decode bound, but no pixels. Construct with [`RequestBudget::inspect`].
pub struct EncodedImage {
    decoder: Decoder,
    plan: GridPlan,
    digest: FileDigest,
    recipe: Recipe,
}

impl EncodedImage {
    /// The grid planned from the checked header.
    pub fn plan(&self) -> GridPlan {
        self.plan
    }

    /// The encoder cache key usable before pixel decoding.
    pub fn digest(&self) -> FileDigest {
        self.digest
    }

    /// Bytes in the image file, after base64 decoding.
    pub fn encoded_len(&self) -> usize {
        self.decoder.file().len()
    }

    /// Decodes within the inspected bound, verifies the decoded size against the header, and creates the
    /// encoder patches using the existing plan. Call on a cache miss; do not cache failed results.
    /// The decode bound is per image, so callers must limit concurrent materializations.
    pub fn patches(&self) -> Result<Patches, VisionError> {
        let image = self.decoder.decode()?;
        Patches::from_image(&image, &self.plan, &self.recipe)
    }
}

impl fmt::Debug for EncodedImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncodedImage")
            .field("format", &self.decoder.format())
            .field("encoded_len", &self.encoded_len())
            .field("plan", &self.plan)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::charge;

    #[test]
    fn charges_stay_and_never_wrap() {
        let mut total = 5;
        assert_eq!(charge(&mut total, 5, 10), Ok(()));
        assert_eq!(charge(&mut total, 1, 10), Err(11));
        assert_eq!(total, 11);
        // An overflow saturates and is refused even without a limit.
        let mut total = u64::MAX - 1;
        assert_eq!(charge(&mut total, 1, u64::MAX), Ok(()));
        assert_eq!(charge(&mut total, 1, u64::MAX), Err(u64::MAX));
        assert_eq!(charge(&mut total, 0, u64::MAX), Ok(()));
        let mut total = u64::MAX - 1;
        assert_eq!(charge(&mut total, 2, u64::MAX), Err(u64::MAX));
        assert_eq!(total, u64::MAX);
    }
}
