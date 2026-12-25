//! The grid plan: how large an image is drawn for the encoder and how many prompt rows it takes. A port of the
//! reference's `plan_image_grid`, in the same f64 arithmetic in the same order.

use crate::{Recipe, VisionError};

/// One image's grid. The image is resized and padded to `padded_w x padded_h` pixels (both multiples of the patch
/// size), cut into `n_vit_h x n_vit_w` ViT patches, and merged by the aligner into `n_llm_h x n_llm_w` LLM tokens
/// (the aligner's last window row and column may be partial).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GridPlan {
    pub n_llm_h: u32,
    pub n_llm_w: u32,
    pub padded_h: u32,
    pub padded_w: u32,
    pub n_vit_h: u32,
    pub n_vit_w: u32,
}

impl GridPlan {
    /// Rows of the image's prompt span: a start row, `n_llm_h` rows of `n_llm_w` image tokens each followed by a
    /// newline row, and an end row.
    pub fn n_tokens(&self) -> u32 {
        self.n_llm_h * (self.n_llm_w + 1) + 2
    }

    /// ViT patches, `n_vit_h * n_vit_w`.
    pub fn n_patches(&self) -> u32 {
        self.n_vit_h * self.n_vit_w
    }

    /// Aligner output rows (the span's image tokens), `n_llm_h * n_llm_w`.
    pub fn n_image_tokens(&self) -> u32 {
        self.n_llm_h * self.n_llm_w
    }

    /// Plans a `width x height` image. Images below `recipe.min_pixels` are planned enlarged (each side scaled by
    /// `sqrt(min_pixels / (w * h))` and truncated); sides are rounded up to the patch size; a plan over
    /// `recipe.max_tokens` rows is shrunk to the largest that fits, which for extreme aspect ratios collapses to a
    /// single row or column of LLM tokens.
    ///
    /// The span is at most `max_tokens` rows, so the plan holds at most `n_llm_h * n_llm_w <= max_tokens - 3`
    /// tokens and `9 * (max_tokens - 3)` patches (9189 for FLASH_1214: 1 801 044 pixels, 10.8 MB of bf16 patches);
    /// a side reaches at most `(max_tokens - 3) * 3 * patch_size` pixels (42 882), the other side then being one
    /// aligner window.
    pub fn new(width: u32, height: u32, recipe: &Recipe) -> Result<GridPlan, VisionError> {
        if width == 0 || height == 0 {
            return Err(VisionError::EmptyImage);
        }
        let patch = f64::from(recipe.patch_size);
        let (mut w, mut h) = (u64::from(width), u64::from(height));
        let area = w * h;
        if area < recipe.min_pixels {
            // Python's `** 0.5` is C's pow(), as f64::powf is; not sqrt().
            let ratio = (recipe.min_pixels as f64 / area as f64).powf(0.5);
            w = (w as f64 * ratio) as u64;
            h = (h as f64 * ratio) as u64;
        }
        let mut best_w = (w as f64 / patch).ceil() as u64 * u64::from(recipe.patch_size);
        let mut best_h = (h as f64 / patch).ceil() as u64 * u64::from(recipe.patch_size);
        let (mut n_llm_h, mut n_llm_w) = llm_grid(best_h, best_w, recipe);
        if span_rows(n_llm_h, n_llm_w) > u64::from(recipe.max_tokens) {
            (best_h, best_w) = solve_resize(h as f64, w as f64, recipe);
            (n_llm_h, n_llm_w) = llm_grid(best_h, best_w, recipe);
        }
        let too_large = || VisionError::NoGridPlan { width, height };
        if span_rows(n_llm_h, n_llm_w) > u64::from(recipe.max_tokens) {
            return Err(too_large());
        }
        let n = |v: u64| u32::try_from(v).map_err(|_| too_large());
        Ok(GridPlan {
            n_llm_h: n(n_llm_h)?,
            n_llm_w: n(n_llm_w)?,
            padded_h: n(best_h)?,
            padded_w: n(best_w)?,
            n_vit_h: n(best_h / u64::from(recipe.patch_size))?,
            n_vit_w: n(best_w / u64::from(recipe.patch_size))?,
        })
    }
}

fn span_rows(n_llm_h: u64, n_llm_w: u64) -> u64 {
    n_llm_h * (n_llm_w + 1) + 2
}

/// `(ceil((best_h // P) / R), ceil((best_w // P) / R))`.
fn llm_grid(best_h: u64, best_w: u64, recipe: &Recipe) -> (u64, u64) {
    let cells = |side: u64| {
        ((side / u64::from(recipe.patch_size)) as f64 / f64::from(recipe.downsample)).ceil() as u64
    };
    (cells(best_h), cells(best_w))
}

/// The reference's `solve_resize_ratio`: the largest padded `(height, width)` whose span fits `max_tokens`.
fn solve_resize(h: f64, w: f64, recipe: &Recipe) -> (u64, u64) {
    let max = f64::from(recipe.max_tokens);
    let patch = u64::from(recipe.patch_size);
    let cell = patch * u64::from(recipe.downsample);
    let r = h / w;
    let mw = ((max - 2.0) / r + 0.25).sqrt() - 0.5;
    let mh = mw * r;
    if mw < 1.0 {
        return ((u64::from(recipe.max_tokens) - 2) / 2 * cell, cell);
    }
    if mh < 1.0 {
        return (cell, (u64::from(recipe.max_tokens) - 3) * cell);
    }
    let beta = f64::min(
        (mw.floor() as u64 * cell) as f64 / w,
        (mh.floor() as u64 * cell) as f64 / h,
    );
    let side = |v: f64| (v * beta / patch as f64).floor() as u64 * patch;
    (side(h), side(w))
}
