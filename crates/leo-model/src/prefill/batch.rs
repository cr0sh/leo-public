//! The batched prefill ([`crate::Model::prefill_batch`]): K prompt slices (parts), each on its own cache, through one
//! forward, so the routed experts stream once for all their rows.
//!
//! Per layer:
//! 1. each part runs its own attention half, as its solo prefill's chunk (`Chunk::half`: Engram, taps,
//!    `PrefillAttn::half_sum` on its own cache, with the split selection), but unpacks its compressed rows in every
//!    layer;
//! 2. one MoE over the joined rows [P_1 … P_K] (`PrefillFfn::moe_joint`: the routed experts once, on the path of the
//!    total row count; the router, the activation's fp8 round trip and the shared expert per part, as its own MoE
//!    runs them) and one rank sum (`all_sum`), split back into each part's consumer (`Chunk::moe_finish`).
//!
//! Exactness: a part runs every piece of its solo prefill on its solo ops but the routed experts, so its cache and
//! taps are its solo prefill's bits when the total row count takes the part's routed-expert path (grouped, unsorted,
//! tensor unit: `MoePath::of`; a part of 32 rows or more keeps its path in any pass), never dependent on the other
//! parts' contents. When the path changes, only the MoE rows are bounded, per layer (tests: within 2.5e-3 rel L2 of
//! the part's own MoE, measured at most 2.8e-4 on the reduced model); the random reduced model amplifies that end to
//! end. On real weights, all pooled paired ΔNLL intervals passed the ±0.005 nats/token gate (2026-12-10,
//! two Macs; docs/design.md section 4, "Batched prefill").
//! MLX's dense `quantized_matmul` picks kernels by row count (measured on the reduced model: the shared expert's down
//! projection rounds differently from 17 and from 65 rows), so the shared expert runs per part.
//!
//! Rank agreement: the collectives (each part's attention sum and split-selection gathers, then the joint sum) are
//! built in one order fixed by the parts' shapes: layer by layer, the parts in order, then the joint sum.
//!
//! Text only: a part has no image row spans, so its router never reads `gate.bias_vl` (image prompts take
//! `Model::prefill_spans`).
//!
//! A batched prefill captures no prefix-cache blocks (blocks come from standalone prefills only), is never paced,
//! records no chunk timings, and runs no page-cache warming of the Engram rows (each part still starts its Engram row
//! reads a few layers ahead, in `Chunk::half`).

use anyhow::{Result, ensure};
use leo_mlx::{Array, async_eval, eval};
use leo_tp::Collective;

use super::CHUNK;
use super::index::rows;
use super::pipeline::{Chunk, Window};
use crate::blocks::Prefilled;
use crate::{Cache, Model};

#[cfg(test)]
mod tests;

/// The most rows (Σ over the parts) one [`crate::Model::prefill_batch`] takes: one prefill chunk, so the pass's
/// transient is bounded as a prefill's.
pub const PREFILL_BATCH_ROWS: usize = CHUNK;

/// One prompt slice of a [`crate::Model::prefill_batch`]: `tokens` prefilled at `cache`'s position.
pub struct PrefillPart<'a> {
    /// At least one token.
    pub tokens: &'a [u32],
    pub cache: &'a mut Cache,
    /// Record the DSpark taps of all the part's rows ([`crate::Model::prefill_taps`] of a prompt of these tokens).
    pub taps: bool,
}

/// Checks a pass of parts of `part_rows` rows.
fn check(part_rows: &[usize]) -> Result<()> {
    ensure!(!part_rows.is_empty(), "a batched prefill without a part");
    ensure!(
        part_rows.iter().all(|&r| r >= 1),
        "a prefill part without tokens ({part_rows:?})"
    );
    let p: usize = part_rows.iter().sum();
    ensure!(
        p <= PREFILL_BATCH_ROWS,
        "a batched prefill of {p} rows (at most {PREFILL_BATCH_ROWS})"
    );
    Ok(())
}

/// Rows lo .. lo + n of a [1, L, dim] array.
fn slice_rows(a: &Array, lo: usize, n: usize) -> Result<Array> {
    rows(a, i32::try_from(lo)?, i32::try_from(lo + n)?)
}

/// [`crate::Model::prefill_batch`].
pub(crate) fn run(
    m: &Model,
    parts: &mut [PrefillPart<'_>],
    comm: &dyn Collective,
) -> Result<Vec<Prefilled>> {
    let part_rows: Vec<usize> = parts.iter().map(|p| p.tokens.len()).collect();
    check(&part_rows)?;
    let rows = part_rows.iter().sum::<usize>();
    let _span = tracing::info_span!("prefill.batch", parts = parts.len(), rows).entered();
    let _pass = leo_mlx::signpost::Span::begin("moe_bearing_pass", rows as u64);

    let mut chunks = Vec::with_capacity(parts.len());
    let mut ends = Vec::with_capacity(parts.len());
    for p in parts.iter() {
        let start = crate::decode::position(p.cache)?;
        let slot = &p.cache.layers[0].history;
        let history = (slot.shape().last() != Some(&0))
            .then(|| slot.to_vec::<i64>())
            .transpose()?;
        let mut ch = Chunk::new(m, p.tokens, start, history.as_deref(), &[], None)?;
        if p.taps {
            ch.tap();
        }
        ends.push(start + i32::try_from(p.tokens.len())?);
        chunks.push(ch);
    }

    // the halves in flight, bounded as a prefill's
    let mut window: Window<Vec<Array>> = Window::new();
    let mut submit = |out: Vec<Array>| -> Result<()> {
        async_eval(&out.iter().collect::<Vec<_>>())?;
        if let Some(old) = window.push(out) {
            eval(&old.iter().collect::<Vec<_>>())?;
        }
        Ok(())
    };
    for l in 0..m.cfg.n_layers() {
        // the attention halves, the parts in order
        let out = chunks
            .iter_mut()
            .zip(parts.iter_mut())
            .map(|(ch, p)| {
                let out = ch.half(m, 2 * l, p.cache, comm, false);
                // Kept, the rows of up to 8 deep parts would be alive at once, up to about 2 GB: more than the time
                // they save is worth.
                ch.drop_unpacked();
                out
            })
            .collect::<Result<Vec<_>>>()?;
        submit(out)?;
        // one MoE over every row (the routed experts once) and one rank sum, split back to each part
        let xs = chunks
            .iter_mut()
            .map(|ch| ch.moe_input(m, l))
            .collect::<Result<Vec<_>>>()?;
        let sum = m
            .prefill
            .ffn
            .stage_sum_joint(&m.stages.ffn_w[l], &xs, comm)?;
        if let ([ch], [p]) = (chunks.as_mut_slice(), &mut *parts) {
            ch.moe_finish(l, sum.clone(), p.cache)?;
        } else {
            let mut at = 0;
            for (ch, p) in chunks.iter_mut().zip(parts.iter_mut()) {
                let r = ch.rows();
                ch.moe_finish(l, slice_rows(&sum, at, r)?, p.cache)?;
                at += r;
            }
        }
        submit(vec![sum])?;
    }

    let mut prefilled = Vec::with_capacity(chunks.len());
    let mut slots: Vec<Array> = Vec::new();
    for ((ch, p), end) in chunks.iter_mut().zip(parts.iter()).zip(ends) {
        let taps: Vec<(i64, Array)> = ch.take_taps(m)?.into_iter().collect();
        slots.extend(p.cache.layers.iter().flat_map(|l| l.slots()));
        slots.extend(taps.iter().map(|t| t.1.clone()));
        let at = crate::decode::position(p.cache)?;
        ensure!(at == end, "a prefill part ended at {at}, not {end}");
        prefilled.push(Prefilled {
            taps,
            blocks: Vec::new(),
        });
    }
    eval(&slots.iter().collect::<Vec<_>>())?;
    Ok(prefilled)
}
