//! The vocabulary head of a batched verify or draft on the tensor unit (`kernels/leo/native_head/`, Leo's own, outside the
//! census): this rank's logits of all rows in one product, which reads the bf16 weights where they lie in memory, once
//! whatever the row count. It takes the calls of two or more streams with [`NATIVE_ROWS`](super::native::NATIVE_ROWS)
//! rows (verify) or [`DRAFT_ROWS`] (draft); every other head call runs on `leo_head_rows` or the census kernel
//! (`crate::head`).
//!
//! - An operand has whole tiles of [`TILE_ROWS`] rows, those past the call's N zero. The kernels read N and the number of
//!   outputs at run time: one pipeline each for every call, and for the small matrix of the start-up fixture.
//! - The formula and the precision are those of the other head kernels, and the result is fp32; only the order of the sums
//!   differs. The tensor unit sums the products of one step of [`STEP`] columns from zero, and fp32 additions collect
//!   those sums, so that few roundings happen at the size of a long partial sum.
//! - That a row's bits depend on neither its place, its neighbours nor N is a tested property of one implementation, as for
//!   the dense projections ([`super::native`]): [`qualify`] tests it again at every start, and the calls take these kernels
//!   only when every rank has passed ([`crate::Model::qualify_tensor_unit`]).

pub(crate) mod qualify;
#[cfg(test)]
pub(crate) mod tests;

use std::cell::Cell;
use std::ops::RangeInclusive;

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel};

use super::proj::{int, threads, v};
use crate::kernels::def::{KernelDef, Spec, int_template, kernel_file};

/// The rows of the batched drafts that take these kernels: up to eight streams at depth 5.
pub(crate) const DRAFT_ROWS: RangeInclusive<usize> = 9..=40;
/// A tile (`native_head.h`): rows of the operand by outputs, one threadgroup of [`PARTS`] simdgroups, which take the
/// columns in turns of [`STEP`].
const TILE_ROWS: usize = 32;
const TILE_OUTPUTS: usize = 32;
const STEP: usize = 64;
const PARTS: usize = 4;

const HEADER: (&str, &str) = kernel_file!("leo/native_head/native_head.h");

const PACK: KernelDef = KernelDef {
    name: "leo_native_head_pack",
    inputs: &["x", "dims"],
    outputs: &["y"],
    source: kernel_file!("leo/native_head/pack.metal"),
    header: None,
};

const SUMS: KernelDef = KernelDef {
    name: "leo_native_head",
    inputs: &["x", "w", "dims"],
    outputs: &["y"],
    source: kernel_file!("leo/native_head/sums.metal"),
    header: Some(HEADER),
};

/// Rows as the product reads them: bf16 [whole tiles, K], zero from row `rows` on.
struct Operand {
    x: Array,
    rows: usize,
}

/// The kernels.
pub(crate) struct NativeHead {
    pack: MetalKernel,
    sums: MetalKernel,
    /// Keeps the calls off these kernels, to compare the two paths in one build (`probe verify-batch --ragged-head rows`,
    /// `probe draft --ragged-head rows`).
    pub off: Cell<bool>,
}

impl NativeHead {
    pub fn new() -> Result<Self> {
        Ok(Self {
            pack: PACK.build()?,
            sums: SUMS.build()?,
            off: Cell::new(false),
        })
    }

    /// `head`'s kernels for a call whose shape takes them (`native`), if this launch runs them.
    pub fn of(head: &Option<Self>, native: bool) -> Option<&Self> {
        head.as_ref().filter(|h| native && !h.off.get())
    }

    /// Err unless whole tiles cover weights of this shape.
    pub fn check(w: &[i32]) -> Result<()> {
        ensure!(
            matches!(w, [n, k] if *n > 0 && *k > 0
                && (*n as usize).is_multiple_of(TILE_OUTPUTS)
                && (*k as usize).is_multiple_of(STEP * PARTS)),
            "a head of weights {w:?} does not fit the tile"
        );
        Ok(())
    }

    /// The logits f32 [N, O] of the rows x [.., N, K], bf16 values as bf16 or f32, on this rank's head rows w bf16
    /// [O, K]. Both types give the same bits, but that a subnormal value given as f32 counts as zero.
    pub fn call(&self, x: &Array, w: &Array) -> Result<Array> {
        self.sums(&self.pack(x)?, w)
    }

    fn pack(&self, x: &Array) -> Result<Operand> {
        let s = x.shape();
        let k = s.last().map_or(0, |&k| k as usize);
        let rows: usize = s.iter().rev().skip(1).map(|&n| n as usize).product();
        ensure!(
            rows > 0 && k > 0 && matches!(x.dtype(), Dtype::BF16 | Dtype::F32),
            "head rows {s:?} {:?}",
            x.dtype()
        );
        let padded = rows.next_multiple_of(TILE_ROWS);
        let spec = Spec {
            inputs: vec![(s, x.dtype()), v(&[2], Dtype::I32)],
            template: int_template([("K", int(k))]),
            grid: [threads(padded * k), 1, 1],
            threadgroup: [256, 1, 1],
            outputs: vec![v(&[padded, k], Dtype::BF16)],
        };
        let x = dispatch(&spec, &self.pack, &[x, &dims(rows, 0)])?;
        Ok(Operand { x, rows })
    }

    fn sums(&self, x: &Operand, w: &Array) -> Result<Array> {
        let spec = sums_spec(x, w)?;
        let outputs = w.shape()[0] as usize;
        dispatch(&spec, &self.sums, &[&x.x, w, &dims(x.rows, outputs)])
    }
}

/// What the kernels read at run time: N and the number of outputs.
fn dims(rows: usize, outputs: usize) -> Array {
    Array::from_slice(&[int(rows), int(outputs)], &[2])
}

fn sums_spec(x: &Operand, w: &Array) -> Result<Spec> {
    let ws = w.shape();
    NativeHead::check(&ws)?;
    let (outputs, k) = (ws[0] as usize, ws[1] as usize);
    let tiles = x.rows.div_ceil(TILE_ROWS);
    let group = PARTS * 32;
    Ok(Spec {
        inputs: vec![
            v(&[tiles * TILE_ROWS, k], Dtype::BF16),
            v(&[outputs, k], Dtype::BF16),
            v(&[2], Dtype::I32),
        ],
        template: int_template([("K", int(k))]),
        grid: [threads(outputs / TILE_OUTPUTS * tiles * group), 1, 1],
        threadgroup: [threads(group), 1, 1],
        outputs: vec![v(&[x.rows, outputs], Dtype::F32)],
    })
}

/// One dispatch. Every call of the kernels goes through here: the tests count them.
fn dispatch(spec: &Spec, kernel: &MetalKernel, inputs: &[&Array]) -> Result<Array> {
    #[cfg(test)]
    tests::CALLS.set(tests::CALLS.get() + 1);
    Ok(spec.call(kernel, inputs)?.remove(0))
}
