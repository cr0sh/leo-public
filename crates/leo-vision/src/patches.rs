//! The encoder's input: the padded image normalised to bf16 and cut into flattened patches.

use half::bf16;

use crate::resize::pad;
use crate::{GridPlan, ImageDigest, Recipe, RgbImage, VisionError};

/// ViT input: `n_patches` rows of `3 * patch * patch` bf16 values, little-endian. Patches are row-major over the
/// grid (`n_vit_h` outer, `n_vit_w` inner) and each is flattened channel, then row, then column: the reference's
/// `[n_vit_h * n_vit_w, 3, patch, patch]` tensor, contiguous.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Patches {
    n_patches: usize,
    patch_len: usize,
    bytes: Vec<u8>,
}

impl Patches {
    /// Normalises every channel value `v` of `padded` as `(f32(v) / 255 - mean) / std` in f32, rounded to the
    /// nearest bf16 (ties to even), and lays the values out as patches. `padded` must be `plan.padded_w x
    /// plan.padded_h` ([`pad`]); a different size is refused as [`VisionError::PaddedSize`].
    pub fn new(
        padded: &RgbImage,
        plan: &GridPlan,
        recipe: &Recipe,
    ) -> Result<Patches, VisionError> {
        if (padded.width(), padded.height()) != (plan.padded_w, plan.padded_h)
            || plan.padded_w != plan.n_vit_w * recipe.patch_size
            || plan.padded_h != plan.n_vit_h * recipe.patch_size
        {
            return Err(VisionError::PaddedSize {
                width: padded.width(),
                height: padded.height(),
            });
        }
        let lut: Vec<[u8; 2]> = (0..=255u8)
            .map(|v| {
                let x = f32::from(v) / 255.0;
                bf16::from_f32((x - recipe.mean) / recipe.std)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        let p = recipe.patch_size as usize;
        let width = padded.width() as usize;
        let pixels = padded.pixels();
        let n_patches = plan.n_patches() as usize;
        let patch_len = 3 * p * p;
        let mut bytes = Vec::with_capacity(n_patches * patch_len * 2);
        for gy in 0..plan.n_vit_h as usize {
            for gx in 0..plan.n_vit_w as usize {
                for c in 0..3 {
                    for y in 0..p {
                        let row = (gy * p + y) * width + gx * p;
                        for x in 0..p {
                            bytes.extend_from_slice(&lut[usize::from(pixels[(row + x) * 3 + c])]);
                        }
                    }
                }
            }
        }
        Ok(Patches {
            n_patches,
            patch_len,
            bytes,
        })
    }

    /// `[n_patches, 3 * patch * patch]`.
    pub fn shape(&self) -> [usize; 2] {
        [self.n_patches, self.patch_len]
    }

    /// The values as little-endian bf16, `n_patches * patch_len * 2` bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The `i`-th value in layout order.
    pub fn get(&self, i: usize) -> bf16 {
        bf16::from_bits(u16::from_le_bytes([
            self.bytes[2 * i],
            self.bytes[2 * i + 1],
        ]))
    }

    pub(crate) fn from_image(
        image: &RgbImage,
        plan: &GridPlan,
        recipe: &Recipe,
    ) -> Result<Self, VisionError> {
        let padded = pad(image, plan.padded_w, plan.padded_h, recipe.pad_color);
        Self::new(&padded, plan, recipe)
    }
}

/// One image ready for the encoder: its grid plan, its patches, and its cache key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedImage {
    pub plan: GridPlan,
    pub patches: Patches,
    /// Of the decoded image (before resizing) under the recipe: see [`ImageDigest`].
    pub digest: ImageDigest,
}

impl PreparedImage {
    /// Plans, pads ([`pad`]) and patchifies a decoded image.
    pub fn new(image: &RgbImage, recipe: &Recipe) -> Result<PreparedImage, VisionError> {
        let plan = GridPlan::new(image.width(), image.height(), recipe)?;
        let patches = Patches::from_image(image, &plan, recipe)?;
        Ok(PreparedImage {
            plan,
            patches,
            digest: image.digest(recipe),
        })
    }
}
