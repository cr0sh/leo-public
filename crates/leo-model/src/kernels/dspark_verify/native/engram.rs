//! Engram's projection on the tensor unit: this rank's `wkv` rows (its streams' keys, then the value) times all rows of
//! a ragged verify, one product over the weights instead of one per 8 rows. Two dispatches: the operand from the decoded
//! rows ([`ROWS`]), then the product loop and the rounding of the other projections ([`SUMS`](super::SUMS)).
//!
//! It runs exactly where they do: calls of two or more streams with [`NATIVE_ROWS`](super::NATIVE_ROWS) rows, once every
//! rank has passed the start-up check, to which [`qualify`] adds Engram's matrices. Everywhere else
//! [`ProjKernels::each_row`] runs.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, ops};
use sha2::{Digest, Sha256};

use super::qualify::{CALLS, one_shape, rows, same_rows, weights};
use super::{
    HEADER, NativeProj, OPERAND_ROWS, Operand, Projections, Tile, dispatch, operand, sums_spec,
    tile,
};
use crate::kernels::def::{KernelDef, Spec, int_template, kernel_file};
use crate::kernels::dspark_verify::VerifyKernels;
use crate::kernels::dspark_verify::proj::{ProjKernels, int, threads, v};
use crate::load::Proj;

#[cfg(test)]
mod tests;

/// `wkv`: one tile for every N, because a row's bits must not depend on N.
const ENGRAM: Tile = tile(32, 32, 4);
/// Its name in the errors.
const WKV: &str = "Engram's wkv";

/// The operand from rows that are not yet act-quantized.
pub(super) const ROWS: KernelDef = KernelDef {
    name: "leo_native_engram_rows",
    inputs: &["x", "rows"],
    outputs: &["y", "ys"],
    source: kernel_file!("leo/native_proj/engram_rows.metal"),
    header: Some(HEADER),
};

fn rows_spec(r: usize, k: usize) -> Spec {
    Spec {
        inputs: vec![v(&[r, k], Dtype::BF16), v(&[1], Dtype::I32)],
        template: int_template([("X", int(k))]),
        grid: [threads(OPERAND_ROWS * k), 1, 1],
        threadgroup: [256, 1, 1],
        outputs: operand(k).to_vec(),
    }
}

impl NativeProj {
    /// The rows x bf16 [N, K], act-quantized, as an operand: the bytes of [`NativeProj::pack`] on the output of
    /// [`Fp8Act`](crate::kernels::engram::Fp8Act). Never the table's own codes: act_quant's floor rounds some to zero.
    fn engram_operand(&self, x: &Array) -> Result<Operand> {
        let s = x.shape();
        ensure!(
            s.len() == 2 && (1..=int(OPERAND_ROWS)).contains(&s[0]) && s[1] > 0 && s[1] % 32 == 0,
            "an operand of Engram rows {s:?}"
        );
        let (r, k) = (s[0] as usize, s[1] as usize);
        let inputs = [x, &self.rows[r]];
        let [codes, scales] = dispatch(&rows_spec(r, k), &self.engram_rows, &inputs)?;
        Ok(Operand {
            codes,
            scales,
            rows: r,
        })
    }

    /// [`ProjKernels::each_row`] of Engram's rows x bf16 [N, K] on this rank's `wkv` [outputs, K] -> bf16 [N, outputs].
    pub fn engram(&self, x: &Array, wkv: &Proj) -> Result<Array> {
        let (n, k) = ENGRAM.covers(WKV, wkv)?;
        let x = self.engram_operand(x)?;
        let (w, s) = (&wkv.weight, &wkv.scales);
        let inputs = [&x.codes, &x.scales, w, s, w, s, &self.rows[x.rows]];
        let spec = sums_spec(&ENGRAM, k, n, 0, x.rows);
        let [y, _] = dispatch(&spec, &self.sums, &inputs)?;
        Ok(y)
    }
}

/// The start-up check of Engram's matrices `wkv`, each with its layer: their limits, and the fixture on their shape.
/// Returns `digest`, that of the other fixtures, extended by this one's.
pub(super) fn qualify(k: &NativeProj, wkv: &[(usize, Proj)], digest: [u8; 32]) -> Result<[u8; 32]> {
    let wkv: Vec<_> = wkv.iter().map(|(l, w)| (*l, w)).collect();
    let Some((n, columns)) = one_shape(WKV, &ENGRAM, &wkv)? else {
        return Ok(digest);
    };
    let mut d = Sha256::new();
    d.update(digest);
    fixture(k, n, columns, &mut d)?;
    Ok(d.finalize().into())
}

/// The start-up fixture on a matrix [n, columns].
fn fixture(k: &NativeProj, n: usize, columns: usize, digest: &mut Sha256) -> Result<()> {
    let w = weights(n, columns)?;
    same_rows("Engram", &rows(columns), &CALLS, digest, |x, _| {
        Ok(vec![k.engram(&ops::astype(x, Dtype::BF16)?, &w)?])
    })
}

/// The kernels of a block's Engram projections.
#[derive(Clone, Copy)]
pub(crate) struct EngramProj<'a> {
    each_row: &'a ProjKernels,
    native: Option<&'a NativeProj>,
}

impl<'a> From<&'a ProjKernels> for EngramProj<'a> {
    fn from(each_row: &'a ProjKernels) -> Self {
        Self {
            each_row,
            native: None,
        }
    }
}

impl EngramProj<'_> {
    /// The rows x bf16 [N, K] (not yet act-quantized) on this rank's `wkv` rows: bf16 [N, outputs].
    pub fn project(&self, x: &Array, wkv: &Proj) -> Result<Array> {
        match self.native {
            Some(n) => n.engram(x, wkv),
            None => self.each_row.each_row(x, wkv),
        }
    }
}

impl VerifyKernels {
    /// Engram's projection in a block whose projections take `path`: on the tensor unit when they do.
    pub fn engram<'a>(&'a self, path: Projections<'a>) -> EngramProj<'a> {
        EngramProj {
            each_row: &self.proj,
            native: match path {
                Projections::Native(n) if !self.engram_off => Some(n),
                _ => None,
            },
        }
    }
}
