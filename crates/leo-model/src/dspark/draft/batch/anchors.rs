//! Draft blocks at any position of a known text, and the sampled draft's rows given their previous tokens: for the
//! measurement of the depth and width policy (`probe::spec_policy`), never called by serving. The pass, the Markov
//! head and the sampler are the serving draft's.

use anyhow::{Context, anyhow};

use super::super::{axis2, chronological, physical};
use super::*;
use crate::dspark::probe_replay::KeptRows;
use leo_mlx::eval;

/// Kept cycles whose ring keys are evaluated at once.
const KEYS_EVERY: usize = 32;

/// The ring keys of consecutive committed positions from `start` on: per stage bf16 [1, 1, n, head_dim], oldest first.
pub(crate) struct RingHistory {
    window: usize,
    start: i64,
    keys: Vec<Array>,
}

impl RingHistory {
    /// The rings of a cycle at position `offset`: they hold the last `window` committed rows before it, each in the
    /// slot the live rings keep it in.
    pub(crate) fn rings(&self, offset: i64) -> Result<Rings> {
        let end = i32::try_from(offset - self.start)?;
        let size = self.window as i32;
        let keys = self
            .keys
            .iter()
            .map(|k| {
                ensure!(
                    (1..=k.shape()[2]).contains(&end),
                    "rings at {offset}: the history has {} rows from {}",
                    k.shape()[2],
                    self.start
                );
                let rows = axis2(k, (end - size).max(0), end)?;
                Ok(Some(physical(&rows, offset, size)?))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Rings {
            window: self.window,
            offset,
            keys,
        })
    }
}

/// The blocks of one pass, their rows one block after the other (N = blocks · depth).
pub(crate) struct AnchorBlocks {
    /// f32 [N, V]: the logits before the Markov bias.
    pub logits: Array,
    /// The last stage's h bf16 [N, hc, dim] and pre f32 [N, hc]: the confidence head's input.
    pub last: (Array, Array),
}

/// The sampled draft at rows whose previous tokens are given, lazy.
pub(crate) struct DraftRows {
    /// f32 [N, V]: q, the distribution the draft draws the row from.
    pub q: Array,
    /// f32 [N]: the top log-probability after the Markov bias (the cycle's confidence), and the second one.
    pub top: Array,
    pub second: Array,
    /// f32 [N]: the checkpoint's confidence head (a logit).
    pub head: Array,
    /// i32 [N]: the draws, with uniforms given.
    pub token: Option<Array>,
}

impl Draft {
    /// The keys behind the rings of every later cycle: `rings` (after an activation, before the first verify cycle)
    /// and the `kept` rows of the verify cycles since, in order. Evaluated.
    pub(crate) fn ring_history(&self, rings: &Rings, kept: &[KeptRows]) -> Result<RingHistory> {
        let size = self.window as i32;
        let mut parts = rings
            .keys
            .iter()
            .map(|k| {
                let k = k.as_ref().context("a ring history of empty rings")?;
                Ok(vec![chronological(k, rings.offset, size)?])
            })
            .collect::<Result<Vec<_>>>()?;
        let start = rings.offset - i64::from(parts[0][0].shape()[2]);
        let mut next = rings.offset;
        for (i, rows) in kept.iter().enumerate() {
            ensure!(rows.at == next, "kept rows at {}, expected {next}", rows.at);
            for (part, key) in parts.iter_mut().zip(self.committed_keys(&rows.taps, next)?) {
                part.push(axis2(&key, 0, rows.committed as i32)?);
            }
            next += i64::try_from(rows.committed)?;
            if i % KEYS_EVERY == KEYS_EVERY - 1 {
                eval(
                    &parts
                        .iter()
                        .flat_map(|p| p.iter().rev().take(KEYS_EVERY))
                        .collect::<Vec<_>>(),
                )?;
            }
        }
        let keys = parts
            .iter()
            .map(|p| join(p, 2))
            .collect::<Result<Vec<_>>>()?;
        eval(&keys.iter().collect::<Vec<_>>())?;
        Ok(RingHistory {
            window: self.window,
            start,
            keys,
        })
    }

    /// The vocabulary's size V.
    pub(crate) fn vocab(&self) -> i32 {
        self.embed.shape()[0]
    }

    /// The blocks of `depth` over `rings[i]` from the token `anchors[i]` at their offset, in one pass, lazy.
    pub(crate) fn anchor_blocks(
        &self,
        rings: &[Rings],
        anchors: &[u32],
        depth: usize,
        comm: &dyn Collective,
    ) -> Result<AnchorBlocks> {
        ensure!(
            !rings.is_empty() && rings.len() == anchors.len(),
            "{} rings for {} anchors",
            rings.len(),
            anchors.len()
        );
        self.check_depth(depth)?;
        let anchors: Vec<Array> = anchors
            .iter()
            .map(|&t| Array::from_slice(&[t], &[1]))
            .collect();
        let items = rings
            .iter()
            .zip(&anchors)
            .map(|(r, a)| self.item(r, a, depth, &[], DraftPick::Greedy)) // the pass ends before the picks
            .collect::<Result<Vec<_>>>()?;
        let (x, stages) = self.propose(&items, &vec![depth; items.len()], comm)?;
        let logits = self.head_rows(&x, items.len() >= 2, comm)?;
        let last = stages
            .into_iter()
            .map(|mut s| s.pop().ok_or_else(|| anyhow!("a draft without stages")))
            .collect::<Result<Vec<_>>>()?;
        let (h, pre): (Vec<Array>, Vec<Array>) = last.into_iter().unzip();
        Ok(AnchorBlocks {
            logits,
            last: (join(&h, 0)?, join(&pre, 0)?),
        })
    }

    /// The sampled draft's rows from their `logits` before the bias f32 [N, V] and the `last` stage's rows, after the
    /// tokens `previous` u32 [N], at (`temperature`, `top_p`); drawn at `uniforms` f32 [N] when given.
    pub(crate) fn draft_rows(
        &self,
        logits: &Array,
        last: (&Array, &Array),
        previous: &Array,
        (temperature, top_p): (f32, f32),
        uniforms: Option<&Array>,
    ) -> Result<DraftRows> {
        let l = self.biased_rows(logits, previous)?;
        let n = l.shape()[0];
        let params = [temperature, top_p].repeat(n as usize);
        let (q, token) = sampler::sample_rows_params(&l, &params, uniforms, true)?;
        let best = ops::expand_dims(&ops::argmax(&l, -1, false)?, &[-1])?;
        let out = ops::full(&[n, 1], f64::NEG_INFINITY, Dtype::F32)?;
        let rest = ops::scatter_add_axis(&l, &best, &out, 1)?;
        let second = ops::subtract(
            &ops::max(&rest, &[1], false)?,
            &ops::logsumexp(&l, -1, false)?,
        )?;
        let (e, w) = (&self.markov_embed, &self.confidence);
        let head = self.k.stage.confidence(last, None, previous, e, w)?;
        Ok(DraftRows {
            q: q.context("draft rows: no distributions")?,
            top: top_lp(&l)?,
            second,
            head,
            token,
        })
    }
}
