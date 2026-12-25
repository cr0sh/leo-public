//! The forced kernels of `probe batch` and `batch-ops --decode plain`: one batched decode step ([`Model::decode_batch`])
//! with the projections', the MoE's and the attention core's kernels chosen by the caller instead of by B, so one run can
//! compare them. Measurement only; serving takes `Model::decode_batch`, whose choice depends on B alone.

use anyhow::{Result, ensure};
use leo_mlx::Array;
use leo_tp::Collective;

use super::verify_batch::tensor_unit_qualified;
use crate::batch::{self, Choice, Routed};
use crate::{BatchLogits, Cache, Model};

/// The projections' kernels (wq_a / wkv, wq_b + RoPE, wo_a, wo_b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proj {
    /// The rows kernels (each row as decoded alone).
    Rows,
    /// The wide tiles (the step's choice from 3 rows).
    Tiles,
    /// The ragged verify's on the tensor unit, whatever B: an error where the launch does not run them
    /// ([`Model::qualify_tensor_unit`]).
    Native,
}

/// The MoE's kernels: the shared expert's, or the routed experts'.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moe {
    /// The rows kernels (each row as decoded alone).
    Rows,
    /// The `_mma` tiles (the step's choice from 5 rows).
    Mma,
    /// The routed experts slot by slot (the step's choice at 2 rows), the shared one as the step's.
    Slots,
    /// The routed experts grouped by expert (the step's choice from 3 rows), the shared one as the step's.
    Grouped,
}

/// The attention core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attn {
    /// Sequence by sequence: window append, compressor / indexer and decode's split attention per sequence (the core
    /// before the batched one).
    Loop,
    /// The batched core (the step's choice): the B sequences' attention in one pass.
    Batched,
}

/// The kernels of a forced step; None: the step's own choice for that B.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Force {
    pub proj: Option<Proj>,
    pub moe: Option<Moe>,
    pub attn: Option<Attn>,
}

impl Force {
    /// The kernels of a step of `b` rows.
    pub(crate) fn choice(self, model: &Model, b: usize) -> Result<Choice> {
        let by_b = Choice::of(b);
        let native = self.proj == Some(Proj::Native);
        ensure!(
            !native || tensor_unit_qualified(model)?,
            "this launch does not run projections on the tensor unit"
        );
        Ok(Choice {
            tiles: self.proj.map_or(by_b.tiles, |p| p == Proj::Tiles),
            native,
            mma: match self.moe {
                Some(Moe::Rows) => false,
                Some(Moe::Mma) => true,
                Some(Moe::Slots | Moe::Grouped) | None => by_b.mma,
            },
            attn_loop: self.attn == Some(Attn::Loop),
            routed: match self.moe {
                Some(Moe::Slots) => Some(Routed::Slots),
                Some(Moe::Grouped) => Some(Routed::Grouped),
                _ => None,
            },
        })
    }
}

/// One decode step of the B = `tokens.len()` sequences (1 ..= `MAX_BATCH`, as [`Model::decode_batch`]) on the
/// kernels of `force`. With nothing forced this is [`Model::decode_batch`] itself (B = 1 the plain decode step);
/// with any choice forced, every B runs the batched path, B = 1 included.
pub fn step(
    model: &Model,
    tokens: &[&Array],
    caches: &mut [&mut Cache],
    comm: &dyn Collective,
    force: Force,
) -> Result<BatchLogits> {
    if force == Force::default() {
        return model.decode_batch(tokens, caches, comm);
    }
    let choice = force.choice(model, tokens.len())?;
    batch::forced(model, tokens, caches, comm, choice)
}
