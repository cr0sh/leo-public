//! Pillow's `ImageOps.pad(image, size, color=…)` for 8-bit RGB with the default bicubic filter, ported from Pillow
//! 13.0.0 so the result is bit-identical (see PROVENANCE.md beside this file): `ImageOps.contain`'s size choice,
//! `Image.resize` (libImaging `Resample.c`, the 8-bit two-pass path, box = the whole image, no reducing gap), and
//! the centred paste onto a canvas of the pad colour.
//!
//! Memory: the result is `width x height x 3` bytes; one intermediate image of either the output width by at most
//! the input height or the input width by the output height (so at most about `max(input pixels, output pixels) x 3`
//! bytes, aspect ratio being preserved); coefficient tables of about `(2 * ceil(2 * scale) + 1) * output side`
//! values per axis.

use crate::RgbImage;

/// `ImageOps.pad(image, (width, height), color=color)` with BICUBIC and centring (0.5, 0.5).
pub fn pad(image: &RgbImage, width: u32, height: u32, color: [u8; 3]) -> RgbImage {
    let (rw, rh) = contain_size(image.width(), image.height(), width, height);
    let resized = if rw == 0 || rh == 0 {
        RgbImage::new(rw, rh, Vec::new()).expect("empty image")
    } else {
        resize(image, rw, rh)
    };
    if (rw, rh) == (width, height) {
        return resized;
    }
    let (x0, y0) = if rw != width {
        (round_half_even(f64::from(width - rw) * 0.5), 0)
    } else {
        (0, round_half_even(f64::from(height - rh) * 0.5))
    };
    let mut out: Vec<u8> = color
        .iter()
        .copied()
        .cycle()
        .take(width as usize * height as usize * 3)
        .collect();
    let row = rw as usize * 3;
    for y in 0..rh as usize {
        let at = ((y0 as usize + y) * width as usize + x0 as usize) * 3;
        out[at..at + row].copy_from_slice(&resized.pixels()[y * row..(y + 1) * row]);
    }
    RgbImage::new(width, height, out).expect("canvas size")
}

/// `ImageOps.contain`'s target size: the largest size within `(width, height)` with the image's aspect ratio, one
/// side exactly the box's.
fn contain_size(iw: u32, ih: u32, width: u32, height: u32) -> (u32, u32) {
    let im_ratio = f64::from(iw) / f64::from(ih);
    let dest_ratio = f64::from(width) / f64::from(height);
    if im_ratio > dest_ratio {
        (
            width,
            round_half_even(f64::from(ih) / f64::from(iw) * f64::from(width)),
        )
    } else if im_ratio < dest_ratio {
        (
            round_half_even(f64::from(iw) / f64::from(ih) * f64::from(height)),
            height,
        )
    } else {
        (width, height)
    }
}

/// Python's `round()` of a non-negative float to an int: halves to even.
fn round_half_even(v: f64) -> u32 {
    v.round_ties_even() as u32
}

/// `PRECISION_BITS`: 8 bits of result, 2 bits of headroom for the filter's negative lobes.
const PRECISION_BITS: u32 = 32 - 8 - 2;

/// libImaging's bicubic filter (a = -0.5), support 2.
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = if x < 0.0 { -x } else { x };
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

const BICUBIC_SUPPORT: f64 = 2.0;

/// One axis's resampling: for each output position, the first input index, the tap count, and `ksize` fixed-point
/// coefficients (`precompute_coeffs` then `normalize_coeffs_8bpc`).
struct Coeffs {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    kk: Vec<i32>,
}

impl Coeffs {
    fn new(in_size: u32, out_size: u32) -> Coeffs {
        // The box is (0, 0, width, height) as C floats.
        let (in0, in1) = (0.0f32, in_size as f32);
        let scale = f64::from(in1 - in0) / f64::from(out_size);
        let filterscale = if scale < 1.0 { 1.0 } else { scale };
        let support = BICUBIC_SUPPORT * filterscale;
        let ksize = support.ceil() as usize * 2 + 1;
        let inv_filterscale = 1.0 / filterscale;
        let mut bounds = Vec::with_capacity(out_size as usize);
        let mut kk = vec![0i32; out_size as usize * ksize];
        let mut k = vec![0f64; ksize];
        for xx in 0..out_size as usize {
            let center = f64::from(in0) + (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i32).max(0);
            let xmax = ((center + support + 0.5) as i32).min(in_size as i32) - xmin;
            let taps = xmax.max(0) as usize;
            let mut ww = 0.0;
            for (x, w) in k.iter_mut().enumerate().take(taps) {
                *w = bicubic(((x as i32 + xmin) as f64 - center + 0.5) * inv_filterscale);
                ww += *w;
            }
            for (x, out) in kk[xx * ksize..xx * ksize + taps].iter_mut().enumerate() {
                let w = if ww != 0.0 { k[x] / ww } else { k[x] };
                *out = if w < 0.0 {
                    (-0.5 + w * f64::from(1u32 << PRECISION_BITS)) as i32
                } else {
                    (0.5 + w * f64::from(1u32 << PRECISION_BITS)) as i32
                };
            }
            bounds.push((xmin as usize, taps));
        }
        Coeffs { ksize, bounds, kk }
    }

    fn taps(&self, out: usize) -> (usize, &[i32]) {
        let (min, n) = self.bounds[out];
        (min, &self.kk[out * self.ksize..out * self.ksize + n])
    }
}

fn clip8(v: i32) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

/// `_ImagingResampleHorizontal_8bpc` of the packed RGB rows `offset..offset + height` of `src` (`src_width` wide).
fn horizontal(
    src: &[u8],
    src_width: usize,
    out_width: usize,
    height: usize,
    offset: usize,
    c: &Coeffs,
) -> Vec<u8> {
    let mut pixels = vec![0u8; out_width * height * 3];
    for (yy, out_row) in pixels.chunks_exact_mut(out_width * 3).enumerate() {
        let in_row = &src[(yy + offset) * src_width * 3..][..src_width * 3];
        for (xx, out) in out_row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let (xmin, k) = c.taps(xx);
            let mut ss = [1i32 << (PRECISION_BITS - 1); 3];
            for (x, &kx) in k.iter().enumerate() {
                let p = &in_row[(x + xmin) * 3..][..3];
                for (s, &v) in ss.iter_mut().zip(p) {
                    *s += i32::from(v) * kx;
                }
            }
            for (o, s) in out.iter_mut().zip(ss) {
                *o = clip8(s);
            }
        }
    }
    pixels
}

/// `_ImagingResampleVertical_8bpc` of packed RGB `src` (`width` wide).
fn vertical(src: &[u8], width: usize, out_height: usize, c: &Coeffs) -> Vec<u8> {
    let row = width * 3;
    let mut pixels = vec![0u8; row * out_height];
    for (yy, out_row) in pixels.chunks_exact_mut(row).enumerate() {
        let (ymin, k) = c.taps(yy);
        for (i, out) in out_row.iter_mut().enumerate() {
            let mut ss = 1i32 << (PRECISION_BITS - 1);
            for (y, &ky) in k.iter().enumerate() {
                ss += i32::from(src[(y + ymin) * row + i]) * ky;
            }
            *out = clip8(ss);
        }
    }
    pixels
}

/// `Image.resize((width, height), BICUBIC)` of an RGB image (`ImagingResampleInner`), both sizes non-zero.
pub fn resize(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    let (in_w, in_h) = (image.width(), image.height());
    let src = image.pixels();
    let need_horizontal = width != in_w;
    let need_vertical = height != in_h;
    // Scale the height first when it shrinks by more than twice as many pixels as the width does.
    let horizontal_first = !(in_h > height
        && i64::from(in_h) - i64::from(height) > (i64::from(in_w) - i64::from(width)) * 2);
    let (w, h) = (width as usize, height as usize);
    let pixels = match (need_horizontal, need_vertical, horizontal_first) {
        (false, false, _) => src.to_vec(),
        (false, true, _) => vertical(src, in_w as usize, h, &Coeffs::new(in_h, height)),
        (true, _, true) => {
            // The vertical coefficients bound the input rows the horizontal pass needs, even with no vertical pass.
            let mut vert = Coeffs::new(in_h, height);
            let first = vert.bounds[0].0;
            let (last_min, last_n) = vert.bounds[h - 1];
            for b in &mut vert.bounds {
                b.0 -= first;
            }
            let horiz = Coeffs::new(in_w, width);
            let tmp = horizontal(
                src,
                in_w as usize,
                w,
                last_min + last_n - first,
                first,
                &horiz,
            );
            if need_vertical {
                vertical(&tmp, w, h, &vert)
            } else {
                tmp
            }
        }
        (true, _, false) => {
            let tmp = vertical(src, in_w as usize, h, &Coeffs::new(in_h, height));
            horizontal(&tmp, in_w as usize, w, h, 0, &Coeffs::new(in_w, width))
        }
    };
    RgbImage::new(width, height, pixels).expect("resampled size")
}
