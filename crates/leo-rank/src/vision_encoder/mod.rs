//! Rank 0's vision encoder: the ViT, the aligner and the packing of one image's span rows, in MLX.
//!
//! It mirrors the checkpoint's reference `vision.py` op for op and keeps its rounding points: bf16 linears with
//! one rounding after the bias add, f32 RMSNorm, 2D RoPE, SiLU and exact GELU, each cast back to bf16 once.
//! The output feeds the decoder's embedding rows for an image span:
//! `[START] + ([IMAGE] * n_llm_w + [NEWLINE]) * n_llm_h + [END]`.

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, ops};

#[cfg(test)]
mod oracle_tests;
#[cfg(test)]
mod tests;

/// Values per patch: 3 channels of 14x14 pixels, ordered (c, y, x).
pub const PATCH_LEN: usize = 588;
/// The most rows one image's span may have, delimiters included.
pub const MAX_SPAN_ROWS: usize = 1024;

/// The aligner merges 3x3 ViT patches into one decoder row.
const MERGE: usize = 3;

/// Rows of one image's span: n_llm_h * (n_llm_w + 1) + 2, with n_llm = ceil(n_vit / 3). None for an empty grid.
pub fn span_rows_len(n_vit_h: u32, n_vit_w: u32) -> Option<usize> {
    if n_vit_h == 0 || n_vit_w == 0 {
        return None;
    }
    let (h, w) = llm_grid(n_vit_h, n_vit_w);
    packed_rows(h, w)
}

fn llm_grid(n_vit_h: u32, n_vit_w: u32) -> (usize, usize) {
    (
        (n_vit_h as usize).div_ceil(MERGE),
        (n_vit_w as usize).div_ceil(MERGE),
    )
}

/// Rows of the span of an h x w grid of decoder rows, None on overflow.
fn packed_rows(h: usize, w: usize) -> Option<usize> {
    h.checked_mul(w.checked_add(1)?)?.checked_add(2)
}

/// An MLX dimension.
fn dim(v: usize) -> Result<i32> {
    i32::try_from(v).with_context(|| format!("dimension {v} is over i32"))
}

/// The tower's shape. `head_dim` is `dim / heads`; RoPE covers all of it, half per axis.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Config {
    pub dim: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub blocks: usize,
    pub inter: usize,
    pub out_dim: usize,
    pub eps: f32,
    pub theta: f32,
}

impl Config {
    /// DeepSeek-V4.1-Flash-1214's vision tower.
    pub const V1214: Config = Config {
        dim: 1024,
        heads: 16,
        head_dim: 64,
        blocks: 32,
        inter: 2816,
        out_dim: 5120,
        eps: 1e-6,
        theta: 10000.0,
    };
}

struct Block {
    norm1: Array, // f32
    wqkv_t: Array,
    bqkv: Array,
    wo_t: Array,
    bo: Array,
    norm2: Array, // f32
    w1_t: Array,
    w2_t: Array,
}

/// The vision tower, aligner and span delimiters, as cheap clones of the bf16 weight arrays.
pub struct VisionEncoder {
    cfg: Config,
    patch_w_t: Array,
    patch_b: Array,
    blocks: Vec<Block>,
    norm: Array, // f32
    aligner_w1_t: Array,
    aligner_b1: Array,
    aligner_w2_t: Array,
    aligner_b2: Array,
    image_start: Array,
    image_newline: Array,
    image_end: Array,
}

impl VisionEncoder {
    /// Rank 0 only. Shape-checks every tensor; no compute.
    pub fn new(weights: &leo_weights::vision::VisionWeights) -> Result<Self> {
        Self::from_lookup(Config::V1214, |name| weights.get(name).cloned())
    }

    /// Builds the encoder from `get`, which returns the bf16 tensor of a checkpoint name. Every tensor must be
    /// bf16 of the shape `cfg` implies; norm weights are upcast to f32 (lazily) as the reference keeps them.
    pub(crate) fn from_lookup(
        cfg: Config,
        mut get: impl FnMut(&str) -> Result<Array>,
    ) -> Result<Self> {
        ensure!(
            cfg.heads * cfg.head_dim == cfg.dim && cfg.head_dim.is_multiple_of(4),
            "bad vision config {cfg:?}"
        );
        let mut take = |name: &str, shape: &[usize]| -> Result<Array> {
            let a = get(name)?;
            let want: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
            ensure!(
                a.dtype() == Dtype::BF16 && a.shape() == want,
                "{name}: expected BF16 {want:?}, found {:?} {:?}",
                a.dtype(),
                a.shape()
            );
            Ok(a)
        };
        let t = |a: Array| ops::transpose(&a, &[1, 0]);
        let f32 = |a: Array| ops::astype(&a, Dtype::F32);
        let Config {
            dim,
            inter,
            out_dim,
            ..
        } = cfg;
        let mut blocks = Vec::with_capacity(cfg.blocks);
        for i in 0..cfg.blocks {
            let p = format!("vision.blocks.{i}.");
            blocks.push(Block {
                norm1: f32(take(&format!("{p}norm1.weight"), &[dim])?)?,
                wqkv_t: t(take(&format!("{p}attn.wqkv.weight"), &[3 * dim, dim])?)?,
                bqkv: take(&format!("{p}attn.wqkv.bias"), &[3 * dim])?,
                wo_t: t(take(&format!("{p}attn.wo.weight"), &[dim, dim])?)?,
                bo: take(&format!("{p}attn.wo.bias"), &[dim])?,
                norm2: f32(take(&format!("{p}norm2.weight"), &[dim])?)?,
                w1_t: t(take(&format!("{p}mlp.w1.weight"), &[2 * inter, dim])?)?,
                w2_t: t(take(&format!("{p}mlp.w2.weight"), &[dim, inter])?)?,
            });
        }
        let merged = MERGE * MERGE * dim;
        Ok(Self {
            cfg,
            patch_w_t: t(take("vision.patch_embed.proj.weight", &[dim, PATCH_LEN])?)?,
            patch_b: take("vision.patch_embed.proj.bias", &[dim])?,
            blocks,
            norm: f32(take("vision.norm.weight", &[dim])?)?,
            aligner_w1_t: t(take("aligner.w1.weight", &[out_dim, merged])?)?,
            aligner_b1: take("aligner.w1.bias", &[out_dim])?,
            aligner_w2_t: t(take("aligner.w2.weight", &[out_dim, out_dim])?)?,
            aligner_b2: take("aligner.w2.bias", &[out_dim])?,
            image_start: take("image_start", &[out_dim])?,
            image_newline: take("image_newline", &[out_dim])?,
            image_end: take("image_end", &[out_dim])?,
        })
    }

    /// patches: little-endian bf16 bytes [n_vit_h*n_vit_w, 588] (leo-vision's `Patches` bytes), row-major grid.
    /// Returns the span rows, evaluated, bf16 [span_rows_len, 5120]:
    /// START, then per grid row n_llm_w IMAGE rows + NEWLINE, then END.
    /// Errors: empty grid, wrong byte length, span over MAX_SPAN_ROWS.
    pub fn span_rows(&self, patches: &[u8], n_vit_h: u32, n_vit_w: u32) -> Result<Array> {
        let rows = self.encode(patches, n_vit_h, n_vit_w)?;
        let (h, w) = llm_grid(n_vit_h, n_vit_w);
        // encode bounded the grid by MAX_SPAN_ROWS, so both fit in u32.
        let span = self.pack(&rows, h as u32, w as u32)?;
        leo_mlx::eval(&[&span])?;
        Ok(span)
    }

    /// The aligner output alone, bf16 [n_llm_h*n_llm_w, 5120], lazy.
    pub fn encode(&self, patches: &[u8], n_vit_h: u32, n_vit_w: u32) -> Result<Array> {
        self.encode_with(patches, n_vit_h, n_vit_w, &mut |_, _| Ok(()))
    }

    /// The one forward path: `encode` and `span_rows` call it with a no-op tap. `tap` sees lazy arrays named as in
    /// the oracle's stages.json: "rope_cos", "rope_sin" (f32 [N,32]), "patch_embed", "block_0".."block_31",
    /// "vit_norm", "aligner".
    pub fn encode_with(
        &self,
        patches: &[u8],
        n_vit_h: u32,
        n_vit_w: u32,
        tap: &mut dyn FnMut(&str, &Array) -> Result<()>,
    ) -> Result<Array> {
        ensure!(
            n_vit_h >= 1 && n_vit_w >= 1,
            "empty patch grid {n_vit_h}x{n_vit_w}"
        );
        // The span bound comes first: it caps the grid (n <= 9 * MAX_SPAN_ROWS), so nothing below overflows.
        let span = span_rows_len(n_vit_h, n_vit_w).filter(|&s| s <= MAX_SPAN_ROWS);
        ensure!(
            span.is_some(),
            "image span for a {n_vit_h}x{n_vit_w} grid is over {MAX_SPAN_ROWS} rows"
        );
        let n = n_vit_h as usize * n_vit_w as usize;
        let bytes = n * PATCH_LEN * 2;
        ensure!(
            patches.len() == bytes,
            "patch bytes: expected {bytes} for a {n_vit_h}x{n_vit_w} grid, found {}",
            patches.len()
        );
        let cfg = &self.cfg;
        let (dim, heads, hd) = (cfg.dim as i32, cfg.heads as i32, cfg.head_dim as i32);
        let ni = n as i32;

        let raw = Array::from_slice(patches, &[ni, (PATCH_LEN * 2) as i32]);
        let mut x = ops::view(&raw, Dtype::BF16)?;

        let (cos, sin) = rope_tables(n_vit_h, n_vit_w, cfg.head_dim, cfg.theta);
        let half = hd / 2;
        let cos = Array::from_slice(&cos, &[ni, half]);
        let sin = Array::from_slice(&sin, &[ni, half]);
        tap("rope_cos", &cos)?;
        tap("rope_sin", &sin)?;
        let cos = ops::reshape(&cos, &[ni, 1, half])?;
        let sin = ops::reshape(&sin, &[ni, 1, half])?;
        // torch's apply_rotary: x1, x2 = halves of the head in f32; [x1 cos - x2 sin, x2 cos + x1 sin] -> bf16.
        let rotary = |t: &Array| -> Result<Array> {
            let t = ops::astype(t, Dtype::F32)?;
            let x1 = ops::slice(&t, &[0, 0, 0], &[ni, heads, half], &[1, 1, 1])?;
            let x2 = ops::slice(&t, &[0, 0, half], &[ni, heads, hd], &[1, 1, 1])?;
            let a = ops::subtract(&ops::multiply(&x1, &cos)?, &ops::multiply(&x2, &sin)?)?;
            let b = ops::add(&ops::multiply(&x2, &cos)?, &ops::multiply(&x1, &sin)?)?;
            ops::astype(&ops::concatenate(&[&a, &b], -1)?, Dtype::BF16)
        };
        // [N, H*D] -> [1, H, N, D]
        let heads_first = |t: &Array| -> Result<Array> {
            ops::transpose(&ops::reshape(t, &[1, ni, heads, hd])?, &[0, 2, 1, 3])
        };
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let inter = cfg.inter as i32;

        x = ops::addmm(&self.patch_b, &x, &self.patch_w_t)?;
        tap("patch_embed", &x)?;
        for (i, b) in self.blocks.iter().enumerate() {
            let h = self.rms_norm(&x, &b.norm1)?;
            let qkv = ops::addmm(&b.bqkv, &h, &b.wqkv_t)?;
            let qkv = ops::split(&qkv, 3, -1)?;
            let q = rotary(&ops::reshape(&qkv[0], &[ni, heads, hd])?)?;
            let k = rotary(&ops::reshape(&qkv[1], &[ni, heads, hd])?)?;
            let o = ops::scaled_dot_product_attention(
                &heads_first(&q)?,
                &heads_first(&k)?,
                &heads_first(&qkv[2])?,
                scale,
                None,
            )?;
            let o = ops::reshape(&ops::transpose(&o, &[0, 2, 1, 3])?, &[ni, dim])?;
            x = ops::add(&x, &ops::addmm(&b.bo, &o, &b.wo_t)?)?;

            let h = self.rms_norm(&x, &b.norm2)?;
            let gu = ops::matmul(&h, &b.w1_t)?;
            let gate = ops::slice(&gu, &[0, 0], &[ni, inter], &[1, 1])?;
            let up = ops::slice(&gu, &[0, inter], &[ni, 2 * inter], &[1, 1])?;
            // torch's silu on bf16 computes g * sigmoid(g) in f32 and rounds once.
            let g = ops::astype(&gate, Dtype::F32)?;
            let act = ops::astype(&ops::multiply(&g, &ops::sigmoid(&g)?)?, Dtype::BF16)?;
            x = ops::add(&x, &ops::matmul(&ops::multiply(&act, &up)?, &b.w2_t)?)?;
            tap(&format!("block_{i}"), &x)?;
        }
        x = self.rms_norm(&x, &self.norm)?;
        tap("vit_norm", &x)?;

        let merged = unfold3(&x, n_vit_h, n_vit_w)?;
        let y = ops::addmm(&self.aligner_b1, &merged, &self.aligner_w1_t)?;
        // Exact GELU in f32 as torch computes it for bf16: x * 0.5 * (1 + erf(x * (1/sqrt 2))), one rounding.
        let y = ops::astype(&y, Dtype::F32)?;
        let scalar = |v: f64| ops::full(&[], v, Dtype::F32);
        let e = ops::erf(&ops::multiply(
            &y,
            &scalar(std::f64::consts::FRAC_1_SQRT_2)?,
        )?)?;
        let y = ops::multiply(
            &ops::multiply(&y, &scalar(0.5)?)?,
            &ops::add(&scalar(1.0)?, &e)?,
        )?;
        let y = ops::astype(&y, Dtype::BF16)?;
        let out = ops::addmm(&self.aligner_b2, &y, &self.aligner_w2_t)?;
        tap("aligner", &out)?;
        Ok(out)
    }

    /// Packs the aligner rows with image_start / image_newline / image_end. Errors: rows that are not bf16
    /// [n_llm_h*n_llm_w, out_dim], an empty grid, a span over MAX_SPAN_ROWS.
    pub fn pack(&self, image_rows: &Array, n_llm_h: u32, n_llm_w: u32) -> Result<Array> {
        let span = packed_rows(n_llm_h as usize, n_llm_w as usize)
            .filter(|&s| n_llm_h >= 1 && n_llm_w >= 1 && s <= MAX_SPAN_ROWS);
        ensure!(
            span.is_some(),
            "pack: a {n_llm_h}x{n_llm_w} grid is empty or its span is over {MAX_SPAN_ROWS} rows"
        );
        // Bounded by MAX_SPAN_ROWS above.
        let (h, w, d) = (n_llm_h as i32, n_llm_w as i32, self.cfg.out_dim as i32);
        ensure!(
            image_rows.dtype() == Dtype::BF16 && image_rows.shape() == [h * w, d],
            "image rows {:?} {:?} are not BF16 [{}, {d}] for a {n_llm_h}x{n_llm_w} grid",
            image_rows.dtype(),
            image_rows.shape(),
            h * w
        );
        let grid = ops::reshape(image_rows, &[h, w, d])?;
        let newline =
            ops::broadcast_to(&ops::reshape(&self.image_newline, &[1, 1, d])?, &[h, 1, d])?;
        let rows = ops::reshape(&ops::concatenate(&[&grid, &newline], 1)?, &[h * (w + 1), d])?;
        let start = ops::reshape(&self.image_start, &[1, d])?;
        let end = ops::reshape(&self.image_end, &[1, d])?;
        ops::concatenate(&[&start, &rows, &end], 0)
    }

    /// The reference RMSNorm: f32 compute with the f32 weight, one cast back to bf16.
    fn rms_norm(&self, x: &Array, weight: &Array) -> Result<Array> {
        let y = ops::rms_norm(&ops::astype(x, Dtype::F32)?, Some(weight), self.cfg.eps)?;
        ops::astype(&y, Dtype::BF16)
    }
}

/// The 2D RoPE tables, f32 [n_vit_h*n_vit_w, head_dim/2] each (cos, sin), computed as torch does: per patch
/// (row-major, h outer) the angles are `[h * inv (head_dim/4), w * inv (head_dim/4)]` with
/// `inv[i] = 1 / theta^(2i / (head_dim/2))`.
pub(crate) fn rope_tables(
    n_vit_h: u32,
    n_vit_w: u32,
    head_dim: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let rope_dim = head_dim / 2;
    let inv: Vec<f32> = (0..rope_dim / 2)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / rope_dim as f32))
        .collect();
    let n = n_vit_h as usize * n_vit_w as usize;
    let (mut cos, mut sin) = (
        Vec::with_capacity(n * rope_dim),
        Vec::with_capacity(n * rope_dim),
    );
    for h in 0..n_vit_h {
        for w in 0..n_vit_w {
            for pos in [h as f32, w as f32] {
                for &f in &inv {
                    let a = pos * f;
                    cos.push(a.cos());
                    sin.push(a.sin());
                }
            }
        }
    }
    (cos, sin)
}

/// torch's `F.unfold(pad(x), 3, stride=3)` over the [h, w, C] patch grid: zero-pads bottom and right to a
/// multiple of 3 and returns [ceil(h/3) * ceil(w/3), 9C], windows row-major, feature `c * 9 + dy * 3 + dx`.
pub(crate) fn unfold3(x: &Array, h: u32, w: u32) -> Result<Array> {
    let shape = x.shape();
    ensure!(
        shape.len() == 2 && shape[0] as i64 == h as i64 * w as i64,
        "unfold3: {shape:?} is not a {h}x{w} grid"
    );
    let c = shape[1];
    let (h3, w3) = llm_grid(h, w);
    let m = MERGE as i32;
    let (pad_h, pad_w) = (dim(h3 * MERGE - h as usize)?, dim(w3 * MERGE - w as usize)?);
    let (h, w, h3, w3) = (dim(h as usize)?, dim(w as usize)?, dim(h3)?, dim(w3)?);
    let merged = dim(MERGE * MERGE * c as usize)?;
    let grid = ops::reshape(x, &[h, w, c])?;
    let zero = ops::zeros(&[], x.dtype())?;
    let padded =
        ops::pad(&grid, &[0, 1], &[0, 0], &[pad_h, pad_w], &zero).context("unfold3 pad")?;
    let win = ops::reshape(&padded, &[h3, m, w3, m, c])?;
    let win = ops::transpose(&win, &[0, 2, 4, 1, 3])?;
    ops::reshape(&win, &[dim(h3 as usize * w3 as usize)?, merged])
}
