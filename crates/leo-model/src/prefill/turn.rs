//! The start of a prefill half-layer on the four residual streams: what the chunk's last half left ([`Pending`]) goes
//! into the streams, and the half gets its normed input and its mixes ([`PrefillAttn::start`]).
//!
//! With an update pending, the streams go straight from one half to the next, and both ends run in two kernels
//! ([`TurnKernels`](crate::kernels::prefill_attn::turn::TurnKernels)). The separate kernels, with the same bytes,
//! remain where that is not so:
//! - a chunk's first half, which has nothing pending;
//! - the attention half of an Engram layer, whose gate comes in between: the caller applies the update
//!   ([`PrefillAttn::update`]) and the gate first;
//! - a chunk of one row, whose mixes stock projects by another kernel (`HcKernels::hc_mixes`).
//!
//! A chunk's last update has no half behind it ([`PrefillAttn::update`]).

use anyhow::Result;
use leo_mlx::tap::stage;
use leo_mlx::{Array, ops};

use super::attn::PrefillAttn;
use crate::kernels::prefill_attn::hc::{HcWeights, Mixes};
use crate::kernels::prefill_attn::round::RoundKernel;
use crate::kernels::prefill_attn::turn::{HalfInput, Update};
use crate::load::{AttnWeights, FfnWeights};

/// A half's rank sum and the mixes of its update of the streams, `hc_post(sum, h, post, comb)`.
pub(crate) struct Pending {
    pub sum: Array,
    pub post: Array,
    pub comb: Array,
}

/// How a half reads the streams.
pub(crate) struct Reader<'a> {
    hc: HcWeights<'a>,
    norm: &'a Array,
    /// Whether it reads its normed input itself, not only the fp8 round trip.
    keep_x: bool,
}

impl<'a> Reader<'a> {
    /// An attention half: the compressor and the indexer's query read x, every layer's projections its round trip.
    pub(crate) fn attn(w: &'a AttnWeights) -> Self {
        Self {
            hc: HcWeights {
                fn_: &w.hc_attn_fn,
                scale: &w.hc_attn_scale,
                base: &w.hc_attn_base,
            },
            norm: &w.attn_norm,
            keep_x: w.compressor.is_some() || w.indexer.is_some(),
        }
    }

    /// A MoE half: the router reads x, the experts its round trip.
    pub(crate) fn ffn(w: &'a FfnWeights) -> Self {
        Self {
            hc: HcWeights {
                fn_: &w.hc_ffn_fn,
                scale: &w.hc_ffn_scale,
                base: &w.hc_ffn_base,
            },
            norm: &w.ffn_norm,
            keep_x: true,
        }
    }
}

/// The input of a half from its normed x bf16 [1, L, D], with the fp8 round trip in a kernel of its own.
pub(crate) fn round_input(k: &RoundKernel, x: Array, keep_x: bool) -> Result<HalfInput> {
    let a = k.call(&x)?;
    stage("act_x", &[&a])?;
    Ok(HalfInput {
        a,
        x: keep_x.then_some(x),
    })
}

impl PrefillAttn {
    /// The streams bf16 [1, L, 4, D] after a half: `h` with `p` in it.
    pub(crate) fn update(&self, h: &Array, p: &Pending) -> Result<Array> {
        let h = self.hc.hc_post(&p.sum, h, &p.post, &p.comb)?;
        stage("hc_post", &[&h])?;
        Ok(h)
    }

    /// Starts the half that reads the streams by `r`: applies `pending` to `h`, then gives the half's normed input,
    /// mixed by `pre` f32 [1, L, 4], and the half's own mixes. `pre` comes from the last half's mixes, as `pending`'s
    /// post and comb do; a chunk's first half has the embedding's.
    ///
    /// With `after_gpu_work` the norm and all that follows from it wait on the GPU for the work submitted before
    /// ([`ops::after_gpu_work`]); the update and the mixes do not.
    pub(crate) fn start(
        &self,
        h: &mut Array,
        pending: Option<Pending>,
        pre: &Array,
        r: &Reader,
        after_gpu_work: bool,
    ) -> Result<(HalfInput, Mixes)> {
        let eps = self.hcd.norm_eps;
        // The norm is marked after the wait, which puts an operation of its own in the place of the one before.
        let normed = |outputs: &[&Array]| {
            if after_gpu_work {
                ops::after_gpu_work(outputs[0])?;
            }
            stage("hc_norm", outputs)
        };
        match pending {
            Some(p) if h.shape()[1] >= 2 => {
                let update = Update {
                    sum: &p.sum,
                    h,
                    post: &p.post,
                    comb: &p.comb,
                };
                let t = self.turn.project(update, pre, r.hc.fn_, eps)?;
                stage("hc_turn", &[&t.next, &t.mix, &t.mixes])?;
                *h = t.next;
                let mixes = self
                    .hc
                    .mix_weights(&t.mixes, r.hc.scale, r.hc.base, &self.hcd)?;
                stage("hc_mixes", &[&mixes.pre, &mixes.post, &mixes.comb])?;
                let input = self.turn.norm(&t.mix, r.norm, eps, r.keep_x)?;
                let outputs: Vec<&Array> = std::iter::once(&input.a).chain(&input.x).collect();
                normed(&outputs)?;
                Ok((input, mixes))
            }
            pending => {
                if let Some(p) = pending {
                    *h = self.update(h, &p)?;
                }
                let mixes = self.hc.hc_mixes(h, &r.hc, &self.hcd)?;
                let x = self.hc.hc_pre_norm(h, pre, r.norm, eps)?;
                normed(&[&x])?;
                Ok((round_input(&self.round, x, r.keep_x)?, mixes))
            }
        }
    }
}
