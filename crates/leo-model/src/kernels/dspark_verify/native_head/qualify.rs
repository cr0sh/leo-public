//! The head's part of the start-up check ([`crate::Model::qualify_tensor_unit`]): the byte fixture on a small matrix, in the
//! pipelines that serve, and the scan of the weights.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, eval, ops};
use sha2::Sha256;

use super::{NativeHead, PARTS, STEP, TILE_OUTPUTS};
use crate::kernels::def::{KernelDef, Spec, int_template, kernel_file};
use crate::kernels::dspark_verify::native::qualify::{
    Call, KINDS,
    Row::{self, Cancel, Large, NonFinite, Random, Reverse, Zero},
    mix, same_rows,
};
use crate::kernels::dspark_verify::proj::{int, threads, v};

const WEIGHTS: KernelDef = KernelDef {
    name: "leo_native_head_weights",
    inputs: &["w"],
    outputs: &["bad"],
    source: kernel_file!("leo/native_head/weights.metal"),
    header: None,
};

/// The head's weights and the weights of the final norms before it are finite and below 2^LIMIT in magnitude. Then no
/// sum, whole or partial, can overflow for any row the head gets. Such a row is x = r · n (`head::final_norm`): r a row
/// divided by its root mean square, or by more, and n the norm's weights. So over K columns
/// Σ |x w| ≤ max |n| · max |w| · Σ |r| ≤ 2^LIMIT · 2^LIMIT · K (Σ |r| ≤ √K · ‖r‖₂ ≤ K). With K < 2^13 that is below
/// 2^125, and the roundings of the norm (relative errors below 2^-7) leave it far below 2^128.
const LIMIT: usize = 56;

/// The scan of bf16 weights for values that are not finite or not below 2^[`LIMIT`].
pub(super) struct Weights(MetalKernel);

impl Weights {
    pub fn new() -> Result<Self> {
        Ok(Self(WEIGHTS.build()?))
    }

    /// Lazy: u32 counts, whose sum is `w`'s values outside the limit.
    pub fn bad(&self, w: &Array) -> Result<Array> {
        const GROUP: usize = 1024;
        let n: usize = w.shape().iter().map(|&n| n as usize).product();
        let spec = Spec {
            inputs: vec![(w.shape(), Dtype::BF16)],
            template: int_template([("LIMIT", int(LIMIT))]),
            grid: [threads(n), 1, 1],
            threadgroup: [threads(GROUP), 1, 1],
            outputs: vec![v(&[n.div_ceil(GROUP)], Dtype::U32)],
        };
        Ok(spec.call(&self.0, &[w])?.remove(0))
    }
}

/// Err naming the first of `weights` (a name each) outside the limit, or when `head` does not fit the tile.
pub(crate) fn check(head: &Array, norms: &[(&str, &Array)]) -> Result<()> {
    NativeHead::check(&head.shape())?;
    let k = head.shape()[1];
    ensure!(k < 1 << 13, "head rows of {k} columns");
    let scan = Weights::new()?;
    let mut bad = vec![("the head", scan.bad(head)?)];
    for (what, w) in norms {
        bad.push((what, scan.bad(w)?));
    }
    eval(&bad.iter().map(|b| &b.1).collect::<Vec<_>>())?;
    for (what, b) in bad {
        let n: u32 = b.to_vec::<u32>()?.iter().sum();
        ensure!(n == 0, "{what}: {n} weights outside the limit");
    }
    Ok(())
}

/// The fixture's calls ([`Call`]). The first holds the two rows whose bytes every later occurrence must have; the next two
/// have both at every place of two tiles.
const CALLS: [Call; 8] = [
    (9, &[Random, Zero, Zero, Zero, Cancel, Zero, Zero, Zero]),
    (40, &[Random, Cancel]),
    (40, &[Cancel, Random]),
    (16, &[NonFinite, Random, Large, Cancel]),
    (33, &[Cancel, Reverse, Random, NonFinite]),
    (24, &[Large, Cancel, NonFinite, Random, Reverse]),
    (37, &[Random, NonFinite, Cancel]),
    (32, &[Zero, Cancel, Large, Random, Reverse]),
];

/// A random bf16 value with eight significant bits, of magnitude 2^-6 to 2^2.
pub(super) fn random(i: usize) -> f32 {
    let z = mix(i);
    let m = 1.0 + (z & 127) as f32 / 128.0;
    let v = m * 2f32.powi((z >> 7 & 7) as i32 - 6);
    if z >> 10 & 1 == 1 { -v } else { v }
}

/// The [`KINDS`] of head rows of `k` columns: bf16 values as f32 [6, k].
pub(super) fn rows(k: usize) -> Array {
    let value = |kind: Row, j: usize| match kind {
        Random => random(j),
        Cancel => [256.0, 2f32.powi(-9), -256.0][j % 3],
        Reverse => random(k - 1 - j),
        Zero => 0.0,
        Large => 1.9921875 * 2f32.powi(60) * if j.is_multiple_of(2) { 1.0 } else { -1.0 },
        NonFinite => match j % (k / 4) {
            37 => f32::NAN,
            1000 => f32::INFINITY,
            _ => random(j),
        },
    };
    let x: Vec<f32> = KINDS
        .iter()
        .flat_map(|&kind| (0..k).map(move |j| value(kind, j)))
        .collect();
    Array::from_slice(&x, &[KINDS.len() as i32, int(k)])
}

/// One row of weights for [`Row::Cancel`]: zeros but for three triples 2^8, 2^-9, 2^8 at columns 0, 1 and 2 (mod 3), whose
/// products are 2^16, 2^-18 and -2^16: one within a step of a part, one across its steps, one across parts.
fn cancelling(row: usize, k: usize) -> Vec<f32> {
    let mut w = vec![0f32; k];
    let steps = k / (STEP * PARTS);
    // a column of step `step` of part `part`, with room for the shift below
    let at = |step: usize, part: usize, i: usize| {
        (step * PARTS + part) * STEP + mix(row * 11 + i) as usize % (STEP - 15)
    };
    let mut put = |at: [usize; 3]| {
        for (class, (at, v)) in at
            .into_iter()
            .zip([256.0, 2f32.powi(-9), 256.0])
            .enumerate()
        {
            // the next column of the class
            w[at + (class + 3 - at % 3) % 3] = v;
        }
    };
    let (first, part) = (mix(row) as usize % steps, row % PARTS);
    let near = at(first, part, 0);
    put([near, near + 6, near + 12]);
    let later = |i: usize| (first + i * (1 + row % (steps / 2 - 1))) % steps;
    put([0, 1, 2].map(|i| at(later(i), part, 1 + i)));
    put([0, 1, 2].map(|i| at(later(i), (part + 1 + i) % PARTS, 4 + i)));
    w
}

/// Weights bf16 [n, k]: tiles of 32 random rows and of 32 [`cancelling`] rows in turn, no two rows alike.
pub(super) fn weights(n: usize, k: usize) -> Result<Array> {
    let row = |r: usize| match (r / TILE_OUTPUTS).is_multiple_of(2) {
        true => (0..k).map(|j| random(r * k + j + 104_729)).collect(),
        false => cancelling(r, k),
    };
    let w: Vec<f32> = (0..n).flat_map(row).collect();
    let w = ops::astype(&Array::from_slice(&w, &[int(n), int(k)]), Dtype::BF16)?;
    eval(&[&w])?;
    Ok(w)
}

/// Runs [`CALLS`] on fixed weights of `k` columns and compares, by bytes, every occurrence of [`Row::Random`] and
/// [`Row::Cancel`] with the first ([`same_rows`]), whose outputs go into `digest`. The rows come as bf16 and as f32 in turn.
pub(crate) fn fixture(head: &NativeHead, k: usize, digest: &mut Sha256) -> Result<()> {
    let w = weights(4 * TILE_OUTPUTS, k)?;
    let calls = std::cell::Cell::new(0);
    same_rows("the head", &rows(k), &CALLS, digest, |x, _| {
        let dtype = [Dtype::BF16, Dtype::F32][calls.replace(calls.get() + 1) % 2];
        Ok(vec![head.call(&ops::astype(x, dtype)?, &w)?])
    })
}
