//! The index queries on the tensor unit: an index-source layer's `indexer.wq_b` (4,096 x 1,280) times all rows of a ragged
//! verify, one product over the weights instead of one per 8 rows ([`SUMS`](super::SUMS)). It reads the operand that
//! `attn_mid` writes for the attention's `wq_b` ([`NativeProj::mid`]): both project the act-quantized qr.
//!
//! It runs exactly where the other projections do: calls of two or more streams with [`NATIVE_ROWS`](super::NATIVE_ROWS)
//! rows, once every rank has passed the start-up check, to which [`qualify`] adds these matrices; and in them for the
//! streams that select on the block. Everywhere else
//! [`ProjKernels::each_row`](crate::kernels::dspark_verify::proj::ProjKernels::each_row) runs.

use anyhow::Result;
use leo_mlx::Array;
use sha2::{Digest, Sha256};

use super::qualify::{CALLS, one_shape, rows, same_rows, weights};
use super::{NativeProj, Operand, Tile, dispatch, sums_spec, tile};
use crate::load::Proj;

#[cfg(test)]
mod tests;

/// `indexer.wq_b`: one tile for every N, because a row's bits must not depend on N.
const QUERY: Tile = tile(32, 32, 4);
/// Its name in the errors.
const WQ_B: &str = "indexer.wq_b";

impl NativeProj {
    /// [`ProjKernels::each_row`](crate::kernels::dspark_verify::proj::ProjKernels::each_row) of the rows x of q_lora
    /// columns on an indexer's `wq_b` [outputs, q_lora] -> bf16 [N, outputs].
    pub fn index_query(&self, x: &Operand, wq_b: &Proj) -> Result<Array> {
        let (n, k) = QUERY.covers(WQ_B, wq_b)?;
        let (w, s) = (&wq_b.weight, &wq_b.scales);
        let inputs = [&x.codes, &x.scales, w, s, w, s, &self.rows[x.rows]];
        let spec = sums_spec(&QUERY, k, n, 0, x.rows);
        let [y, _] = dispatch(&spec, &self.sums, &inputs)?;
        Ok(y)
    }
}

/// The start-up check of the index-source layers' matrices `wq_b`, each with its layer: their limits, and the fixture on
/// their shape. Returns `digest`, that of the other fixtures, extended by this one's.
pub(super) fn qualify(
    k: &NativeProj,
    wq_b: &[(usize, &Proj)],
    digest: [u8; 32],
) -> Result<[u8; 32]> {
    let Some((n, columns)) = one_shape(WQ_B, &QUERY, wq_b)? else {
        return Ok(digest);
    };
    let mut d = Sha256::new();
    d.update(digest);
    let w = weights(n, columns)?;
    same_rows(
        "the index queries",
        &rows(columns),
        &CALLS,
        &mut d,
        |x, _| Ok(vec![k.index_query(&k.pack(x)?, &w)?]),
    )?;
    Ok(d.finalize().into())
}
