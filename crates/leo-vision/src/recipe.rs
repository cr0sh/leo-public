//! The preprocessing recipe: every parameter that turns decoded pixels into the encoder's input and the prompt's
//! image span.

use sha2::{Digest, Sha256};

/// One model's vision preprocessing. All of it is hashed into [`ImageDigest`](crate::ImageDigest), so two images
/// share an encoder cache entry only when they share every parameter. Construct it from a constant
/// ([`Recipe::FLASH_1214`]); fields may be added (the struct is `#[non_exhaustive]`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Recipe {
    /// Names the recipe and the fixed parts of its algorithm (decoding, resampling); changes whenever they do.
    pub id: &'static str,
    /// Side of a square ViT patch, in pixels.
    pub patch_size: u32,
    /// Side of the aligner's window, in patches: one LLM token per `downsample x downsample` patches.
    pub downsample: u32,
    /// Most rows of one image span, delimiters included.
    pub max_tokens: u32,
    /// Images with fewer pixels than this are planned as if enlarged to about this many.
    pub min_pixels: u64,
    /// Colour of the border around the resized image.
    pub pad_color: [u8; 3],
    /// Normalisation: `(x / 255 - mean) / std`, per channel alike.
    pub mean: f32,
    pub std: f32,
    /// The prompt placeholder of one image, and the id of every row of its expanded span.
    pub image_token_id: u32,
}

impl Recipe {
    /// DeepSeek-V4.1-Flash-1214: images decoded as Pillow's `Image.open(…).convert("RGB")` does (alpha dropped
    /// without compositing, no EXIF orientation), resized and padded as Pillow 13.0.0's
    /// `ImageOps.pad(image, size, color=(127, 127, 127))` (bicubic, centred).
    pub const FLASH_1214: Recipe = Recipe {
        id: "deepseek-v4.1-flash-1214 vision; decode=convert-rgb; resize=pillow-13.0.0-pad-bicubic",
        patch_size: 14,
        downsample: 3,
        max_tokens: 1024,
        min_pixels: 295_936,
        pad_color: [127, 127, 127],
        mean: 0.5,
        std: 0.5,
        image_token_id: 129_264,
    };

    /// Hashes every field, each length-prefixed. The destructuring below fails to compile when a field is added
    /// without being hashed.
    pub fn digest_into(&self, hasher: &mut Sha256) {
        let Recipe {
            id,
            patch_size,
            downsample,
            max_tokens,
            min_pixels,
            pad_color,
            mean,
            std,
            image_token_id,
        } = self;
        field(hasher, b"recipe");
        field(hasher, id.as_bytes());
        field(hasher, &patch_size.to_le_bytes());
        field(hasher, &downsample.to_le_bytes());
        field(hasher, &max_tokens.to_le_bytes());
        field(hasher, &min_pixels.to_le_bytes());
        field(hasher, pad_color);
        field(hasher, &mean.to_bits().to_le_bytes());
        field(hasher, &std.to_bits().to_le_bytes());
        field(hasher, &image_token_id.to_le_bytes());
    }
}

/// One field of a digest: its length (u64, little-endian), then its bytes.
pub(crate) fn field(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}
