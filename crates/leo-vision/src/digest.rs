//! Cache keys for an image's encoder output, based on either its pixels or its encoded file.
//!
//! The pixel digest covers the decoded pixels and their dimensions, not the file's bytes, so two encodings
//! of the same pixels (a re-saved PNG, other compression settings) share an entry. It includes the whole recipe,
//! so any change to preprocessing changes every key. SHA-256 over length-prefixed fields: the domain tag,
//! the recipe's fields ([`Recipe::digest_into`]), width and height (u32, little-endian), and RGB bytes.

use std::fmt;

use sha2::{Digest, Sha256};

use crate::recipe::field;
use crate::{ImageFormat, Recipe, RgbImage};

const DOMAIN: &[u8] = b"leo-vision image digest v1";

/// sha256 of an image's pixels under a recipe; shown as lowercase hex.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageDigest(pub [u8; 32]);

impl fmt::Display for ImageDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&hex::encode(self.0))
    }
}

impl RgbImage {
    /// The image's [`ImageDigest`] under `recipe`.
    pub fn digest(&self, recipe: &Recipe) -> ImageDigest {
        let mut hasher = Sha256::new();
        field(&mut hasher, DOMAIN);
        recipe.digest_into(&mut hasher);
        field(&mut hasher, &self.width().to_le_bytes());
        field(&mut hasher, &self.height().to_le_bytes());
        field(&mut hasher, self.pixels());
        ImageDigest(hasher.finalize().into())
    }
}

/// SHA-256 cache key available before pixel decode. It hashes length-prefixed fields: a versioned domain distinct
/// from [`ImageDigest`], the whole recipe, the format tag, and the file's bytes (after base64 decoding).
/// Re-encoding the same pixels can result in a cache miss.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FileDigest(pub [u8; 32]);

impl FileDigest {
    pub(crate) fn new(format: ImageFormat, file: &[u8], recipe: &Recipe) -> Self {
        let mut hasher = Sha256::new();
        field(&mut hasher, b"leo-vision encoded-file digest v1");
        recipe.digest_into(&mut hasher);
        field(
            &mut hasher,
            match format {
                ImageFormat::Png => b"PNG",
                ImageFormat::Jpeg => b"JPEG",
                ImageFormat::Webp => b"WEBP",
            },
        );
        field(&mut hasher, file);
        Self(hasher.finalize().into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_file_digest_covers_format_bytes_and_recipe() {
        let recipe = Recipe::FLASH_1214;
        let file = b"file bytes";
        let base = FileDigest::new(ImageFormat::Png, file, &recipe);
        assert_ne!(FileDigest::new(ImageFormat::Jpeg, file, &recipe), base);
        assert_ne!(FileDigest::new(ImageFormat::Webp, file, &recipe), base);
        assert_ne!(
            FileDigest::new(ImageFormat::Png, b"File bytes", &recipe),
            base
        );

        for other in [
            Recipe {
                id: "another",
                ..recipe
            },
            Recipe {
                patch_size: 16,
                ..recipe
            },
            Recipe {
                downsample: 2,
                ..recipe
            },
            Recipe {
                max_tokens: 512,
                ..recipe
            },
            Recipe {
                min_pixels: 10_000,
                ..recipe
            },
            Recipe {
                pad_color: [0; 3],
                ..recipe
            },
            Recipe {
                mean: 0.25,
                ..recipe
            },
            Recipe {
                std: 0.25,
                ..recipe
            },
            Recipe {
                image_token_id: 129_265,
                ..recipe
            },
        ] {
            assert_ne!(
                FileDigest::new(ImageFormat::Png, file, &other),
                base,
                "{other:?}"
            );
        }
    }

    fn image(width: u32, height: u32, seed: u8) -> RgbImage {
        let pixels = (0..width * height * 3)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
            .collect();
        RgbImage::new(width, height, pixels).unwrap()
    }

    #[test]
    fn digest_is_pinned() {
        // Changes only with the digest's encoding or FLASH_1214's parameters; either invalidates every cache key.
        assert_eq!(
            image(3, 2, 0).digest(&Recipe::FLASH_1214).to_string(),
            "b50f84aa0339e0edc6f88264c2d262d8ee0c57e8764e94c5ae26d193e56ac6c0"
        );
    }

    #[test]
    fn digest_covers_pixels_dimensions_and_recipe() {
        let recipe = Recipe::FLASH_1214;
        let base = image(3, 2, 0).digest(&recipe);
        assert_ne!(image(3, 2, 1).digest(&recipe), base);
        // Same bytes, other shape.
        assert_ne!(image(2, 3, 0).digest(&recipe), base);
        assert_ne!(image(6, 1, 0).digest(&recipe), base);
        let mut other = recipe;
        other.pad_color = [0, 0, 0];
        assert_ne!(image(3, 2, 0).digest(&other), base);
        let mut other = recipe;
        other.id = "another";
        assert_ne!(image(3, 2, 0).digest(&other), base);
        let mut other = recipe;
        other.mean = 0.25;
        assert_ne!(image(3, 2, 0).digest(&other), base);
        assert_eq!(image(3, 2, 0).digest(&recipe), base);
    }
}
