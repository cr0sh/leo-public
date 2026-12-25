//! Cache comparison and digest.
//!
//! [`Cache::compare`] localises a mismatch by layer and slot: packed fp8/fp4 rows (slots 1-3) are
//! dequantized on the host as `omlx:patches/deepseek_v41/quantization.py` `unpack_activation` does,
//! float slots (4, 5) are compared as values, integer slots (0, 6) must be equal. [`Cache::digest`]
//! hashes raw bytes for bitwise cache identity checks.

use std::fmt;

use anyhow::Result;
use leo_mlx::{Array, Dtype};
use sha2::{Digest, Sha256};

use crate::Cache;
use crate::cache::{INDEX_PACKING, KV_PACKING, WINDOW_PACKING, host_bytes};

/// A packed activation row format (`quantization.py` `_pack_activation`): each row is the value
/// bytes (fp8 e4m3fn, or two fp4 e2m1 codes per byte, low nibble first) followed by one scale byte
/// per group (E8M0, or e4m3fn when `e4m3_scale`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packing {
    pub bits: usize,
    pub group: usize,
    pub e4m3_scale: bool,
}

impl Packing {
    /// Bytes of a packed row of `width` values.
    pub const fn row_bytes(self, width: usize) -> usize {
        width * self.bits / 8 + width / self.group
    }

    /// The values of packed rows (`unpack_activation`, in f32): `packed.len()` is a multiple of
    /// `row` bytes. Panics otherwise.
    pub fn dequantize(self, packed: &[u8], row: usize) -> Vec<f32> {
        assert_eq!(
            packed.len() % row,
            0,
            "{} bytes are not rows of {row}",
            packed.len()
        );
        let groups = row / (self.group * self.bits / 8 + 1);
        let width = groups * self.group;
        let nbytes = width * self.bits / 8;
        let mut out = Vec::with_capacity(packed.len() / row * width);
        for r in packed.chunks_exact(row) {
            let (values, scales) = r.split_at(nbytes);
            for (g, &s) in scales[..groups].iter().enumerate() {
                let scale = if self.e4m3_scale { e4m3(s) } else { e8m0(s) };
                for i in g * self.group..(g + 1) * self.group {
                    let v = if self.bits == 8 {
                        e4m3(values[i])
                    } else {
                        let b = values[i / 2];
                        fp4(if i % 2 == 0 { b & 15 } else { b >> 4 })
                    };
                    out.push(v * scale);
                }
            }
        }
        out
    }
}

/// An fp8 e4m3fn byte (bias 7, no infinities, 0x7f / 0xff are NaN).
pub fn e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((b >> 3) & 15);
    let m = f32::from(b & 7);
    let v = if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else if e == 15 && m == 7.0 {
        f32::NAN
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    sign * v
}

/// An E8M0 scale byte: 2^(b - 127), built from the exponent bits as `_normal_power_of_two` does
/// (0 is 0.0, 255 is inf).
pub fn e8m0(b: u8) -> f32 {
    f32::from_bits(u32::from(b) << 23)
}

/// An fp4 e2m1 code (bit 3 is the sign).
pub fn fp4(code: u8) -> f32 {
    const LEVELS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = LEVELS[usize::from(code & 7)];
    if code & 8 != 0 { -v } else { v }
}

/// Default per-slot tolerances for snapshot comparisons.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thresholds {
    /// Least fraction of equal bytes.
    pub min_bytes_equal: f64,
    /// Largest relative L2 error of the (dequantized) values.
    pub max_rel_l2: f64,
}

impl Default for Thresholds {
    fn default() -> Self {
        Thresholds {
            min_bytes_equal: 0.99,
            max_rel_l2: 1e-2,
        }
    }
}

/// One (layer, slot) of a comparison of `a` (the cache compared) with `b` (the reference).
#[derive(Clone, Debug, PartialEq)]
pub struct SlotReport {
    pub layer: usize,
    pub slot: usize,
    pub a: (Dtype, Vec<i32>),
    pub b: (Dtype, Vec<i32>),
    /// Same dtype and shape. The other fields are 0 / infinite when not.
    pub shape_equal: bool,
    /// Fraction of equal bytes (1 for an empty slot).
    pub bytes_equal_frac: f64,
    /// `|a - b| / |b|` over the dequantized (packed slots) or plain values (0 if both are 0).
    pub rel_l2: f64,
    /// Integer slots (0, 6): every element equal. None for the others.
    pub int_equal: Option<bool>,
}

impl SlotReport {
    pub fn passes(&self, t: Thresholds) -> bool {
        self.shape_equal
            && self.int_equal != Some(false)
            && self.bytes_equal_frac >= t.min_bytes_equal
            && self.rel_l2 <= t.max_rel_l2
    }

    /// Larger is worse: failing entries first, then by relative error, then by unequal bytes.
    fn badness(&self) -> (bool, bool, f64, f64) {
        let rel = if self.rel_l2.is_nan() {
            f64::INFINITY
        } else {
            self.rel_l2
        };
        (
            !self.shape_equal,
            self.int_equal == Some(false),
            rel,
            1.0 - self.bytes_equal_frac,
        )
    }
}

/// The result of [`Cache::compare`]: one entry per (layer, slot) of the common layers.
#[derive(Clone, Debug, PartialEq)]
pub struct CacheReport {
    /// Layer counts of the two caches.
    pub layers: (usize, usize),
    pub slots: Vec<SlotReport>,
}

impl CacheReport {
    /// The worst entry (shape and integer mismatches first, then the largest relative error).
    pub fn worst(&self) -> Option<&SlotReport> {
        self.sorted().into_iter().next()
    }

    /// Same layer count and every slot within `t`.
    pub fn passes(&self, t: Thresholds) -> bool {
        self.layers.0 == self.layers.1 && self.slots.iter().all(|s| s.passes(t))
    }

    fn sorted(&self) -> Vec<&SlotReport> {
        let mut v: Vec<&SlotReport> = self.slots.iter().collect();
        v.sort_by(|x, y| y.badness().partial_cmp(&x.badness()).expect("no NaN"));
        v
    }
}

impl fmt::Display for CacheReport {
    /// A summary line, then the worst ten entries (failing ones at the default thresholds marked).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let t = Thresholds::default();
        let failing = self.slots.iter().filter(|s| !s.passes(t)).count();
        writeln!(
            f,
            "cache compare: {} vs {} layers, {} slots, {failing} failing (bytes >= {}, rel L2 <= {})",
            self.layers.0,
            self.layers.1,
            self.slots.len(),
            t.min_bytes_equal,
            t.max_rel_l2
        )?;
        for s in self.sorted().into_iter().take(10) {
            write!(
                f,
                "{} layer {:2} slot {}: bytes {:.6} rel_l2 {:.3e}",
                if s.passes(t) { " " } else { "!" },
                s.layer,
                s.slot,
                s.bytes_equal_frac,
                s.rel_l2
            )?;
            if let Some(eq) = s.int_equal {
                write!(f, " ints {}", if eq { "equal" } else { "DIFFER" })?;
            }
            if s.shape_equal {
                writeln!(f, " {:?} {:?}", s.a.0, s.a.1)?;
            } else {
                writeln!(f, " {:?} {:?} vs {:?} {:?}", s.a.0, s.a.1, s.b.0, s.b.1)?;
            }
        }
        Ok(())
    }
}

fn le<const N: usize>(b: &[u8], f: impl Fn([u8; N]) -> f32) -> Vec<f32> {
    b.as_chunks::<N>().0.iter().map(|c| f(*c)).collect()
}
/// The slot's values as f32 (packed slots dequantized), for the relative error.
fn values(slot: usize, dt: Dtype, shape: &[i32], b: &[u8]) -> Vec<f32> {
    let row = *shape.last().unwrap_or(&1) as usize;
    match (slot, dt) {
        (1, Dtype::U8) => WINDOW_PACKING.dequantize(b, row),
        (2, Dtype::U8) => KV_PACKING.dequantize(b, row),
        (3, Dtype::U8) => INDEX_PACKING.dequantize(b, row),
        (_, Dtype::F32) => le(b, f32::from_le_bytes),
        (_, Dtype::BF16) => le(b, |c| half::bf16::from_le_bytes(c).to_f32()),
        (_, Dtype::I32) => le(b, |c| i32::from_le_bytes(c) as f32),
        (_, Dtype::I64) => le(b, |c| i64::from_le_bytes(c) as f32),
        _ => panic!("no cache slot {slot} of {dt:?}"),
    }
}

fn compare_slot(layer: usize, slot: usize, a: &Array, b: &Array) -> Result<SlotReport> {
    let (adt, ash, bdt, bsh) = (a.dtype(), a.shape(), b.dtype(), b.shape());
    let mut r = SlotReport {
        layer,
        slot,
        a: (adt, ash.clone()),
        b: (bdt, bsh.clone()),
        shape_equal: adt == bdt && ash == bsh,
        bytes_equal_frac: 0.0,
        rel_l2: f64::INFINITY,
        int_equal: matches!(slot, 0 | 6).then_some(false),
    };
    if !r.shape_equal {
        return Ok(r);
    }
    let (ab, bb) = (host_bytes(a)?, host_bytes(b)?);
    let equal = ab.iter().zip(&bb).filter(|(x, y)| x == y).count();
    r.bytes_equal_frac = if ab.is_empty() {
        1.0
    } else {
        equal as f64 / ab.len() as f64
    };
    if r.int_equal.is_some() {
        r.int_equal = Some(ab == bb);
    }
    let (av, bv) = (values(slot, adt, &ash, &ab), values(slot, bdt, &bsh, &bb));
    let (mut diff, mut norm) = (0f64, 0f64);
    for (&x, &y) in av.iter().zip(&bv) {
        let (x, y) = (f64::from(x), f64::from(y));
        diff += (x - y) * (x - y);
        norm += y * y;
    }
    r.rel_l2 = if diff == 0.0 {
        0.0
    } else {
        diff.sqrt() / norm.sqrt()
    };
    Ok(r)
}

impl Cache {
    /// Compares this cache with `reference`, per layer and slot.
    /// Panics if an array cannot be evaluated.
    pub fn compare(&self, reference: &Cache) -> CacheReport {
        let mut slots = vec![];
        for (l, (a, b)) in self.layers.iter().zip(&reference.layers).enumerate() {
            for (s, (x, y)) in a.slots().iter().zip(b.slots().iter()).enumerate() {
                slots.push(
                    compare_slot(l, s, x, y)
                        .unwrap_or_else(|e| panic!("compare layer {l} slot {s}: {e:#}")),
                );
            }
        }
        CacheReport {
            layers: (self.layers.len(), reference.layers.len()),
            slots,
        }
    }

    /// sha256 over every layer's ratio and every slot's dtype, shape and raw bytes (valid rows
    /// only), in layer then slot order. Equal caches give equal digests on both ranks. Panics if an
    /// array cannot be evaluated.
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update((self.layers.len() as u64).to_le_bytes());
        for (l, layer) in self.layers.iter().enumerate() {
            h.update((l as u64).to_le_bytes());
            h.update((layer.ratio as u64).to_le_bytes());
            for (s, a) in layer.slots().iter().enumerate() {
                let shape = a.shape();
                let bytes =
                    host_bytes(a).unwrap_or_else(|e| panic!("digest layer {l} slot {s}: {e:#}"));
                h.update((s as u64).to_le_bytes());
                h.update(format!("{:?}\0", a.dtype()).as_bytes());
                h.update((shape.len() as u64).to_le_bytes());
                for d in shape {
                    h.update(i64::from(d).to_le_bytes());
                }
                h.update((bytes.len() as u64).to_le_bytes());
                h.update(&bytes);
            }
        }
        h.finalize().into()
    }
}
