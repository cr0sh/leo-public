//! One plain step of a batch of streams ([`Model::decode_batch`] and the pick of its tokens), for `probe batch-ops
//! --decode plain`: a snapshot of the streams right before the step, from which blocks are cut: the first of them, on the
//! step's own kernels or on forced ones.
//!
//! **What a step leaves to the next one.** A served step evaluates its layers, its picks, the Engram histories and the index
//! keys that it appended. Of the cache it leaves lazy:
//! - views of buffers that it computed: the windows, and the compressor's pending rows where a stream completed a row;
//! - on a layer of ratio > 1 where no stream completed one, the compressor's two products: the next step computes them for
//!   it. A block computes them at its own end ([`StepBlock::step`]), so it holds one step's work whatever step it is.

use anyhow::{Result, ensure};
use leo_mlx::{Array, async_eval, eval, tap};
use leo_tp::Collective;

use super::{
    batch::Force,
    cycle::fork_cache,
    cycle_batch::{own, written},
};
use crate::{
    Cache, MAX_BATCH, Model,
    batch::{Choice, forced},
};

/// The names of a pick's arrays, in order.
const PICK: [&str; 3] = ["token", "logprob", "finite"];

/// What the launch picks from a step's logits f32 [B, vocab] and queues: per stream, the arrays of [`PICK`].
type Pick = dyn Fn(&Array) -> Result<Vec<Vec<Array>>>;

/// The streams right before a step.
pub struct StepSnapshot {
    tokens: Vec<Array>,
    caches: Vec<Cache>,
    pick: Box<Pick>,
    pub positions: Vec<u32>,
    pub ids: Vec<u32>,
}

/// The step of a snapshot's first streams.
pub struct StepBlock<'a> {
    snapshot: &'a StepSnapshot,
    pub streams: usize,
    choice: Choice,
    /// The streams whose token completes a row of the compressors of ratio > 1.
    pub completing: usize,
}

impl StepSnapshot {
    /// The next step of live streams, without advancing them: their pending tokens, their caches, and the pick of its
    /// logits, or of the first streams' of them.
    pub fn take(
        tokens: &[&Array],
        caches: &[&Cache],
        pick: impl Fn(&Array) -> Result<Vec<Vec<Array>>> + 'static,
    ) -> Result<Self> {
        ensure!(tokens.len() == caches.len(), "one cache per stream");
        eval(tokens)?;
        let ids = tokens.iter().map(|t| Ok(t.to_vec::<u32>()?[0]));
        let (caches, positions) = own(caches)?;
        Ok(Self {
            ids: ids.collect::<Result<_>>()?,
            tokens: tokens.iter().map(|&t| t.clone()).collect(),
            caches,
            pick: Box::new(pick),
            positions,
        })
    }

    /// The step of the first `streams` streams, on the kernels of `force`.
    pub fn block(&self, model: &Model, streams: usize, force: Force) -> Result<StepBlock<'_>> {
        ensure!(
            (2..=self.caches.len().min(MAX_BATCH)).contains(&streams),
            "a batched step of {streams} streams of {}",
            self.caches.len()
        );
        let completes = |c: &&Cache| {
            let mut pooled = c.layers.iter().filter(|l| l.ratio > 1);
            pooled.any(|l| (l.offset as usize + 1).is_multiple_of(l.ratio))
        };
        Ok(StepBlock {
            snapshot: self,
            streams,
            choice: force.choice(model, streams)?,
            completing: self.caches[..streams].iter().filter(completes).count(),
        })
    }
}

impl StepBlock<'_> {
    /// Whether `other` is the same step: as many streams, on the same kernels.
    pub fn same(&self, other: &StepBlock<'_>) -> Result<bool> {
        // The routed experts by the path that they take.
        let kernels = |b: &StepBlock<'_>| -> Result<_> {
            let own = Choice {
                routed: None,
                ..b.choice
            };
            Ok((b.streams, own, b.choice.moe(b.streams)?))
        };
        Ok(kernels(self)? == kernels(other)?)
    }

    pub(crate) fn fork(&self) -> Result<Vec<Cache>> {
        let caches = self.snapshot.caches[..self.streams].iter();
        caches.map(|c| fork_cache(c, false)).collect()
    }

    pub(crate) fn written(&self, caches: &[Cache]) -> Result<Vec<Array>> {
        written(caches, &self.snapshot.caches)
    }

    /// Each stream's token and its logprob, from a run of the step.
    pub fn picks(&self, m: &Model, comm: &dyn Collective) -> Result<Vec<(u32, f32)>> {
        let out = self.step(m, &mut self.fork()?, comm)?;
        eval(&out.iter().collect::<Vec<_>>())?;
        comm.check()?;
        let picks = out.chunks(PICK.len());
        let picks = picks.map(|p| Ok((p[0].to_vec::<u32>()?[0], p[1].to_vec::<f32>()?[0])));
        picks.collect()
    }

    /// The step as serving builds and queues it, and with it what it would leave to the next one (the module's text).
    /// Returns the picks' arrays, stream by stream.
    pub(crate) fn step(
        &self,
        m: &Model,
        caches: &mut [Cache],
        comm: &dyn Collective,
    ) -> Result<Vec<Array>> {
        let layers = m.cfg.n_layers();
        tap::layer(layers + 1); // the prologue, before layer 0
        let tokens: Vec<_> = self.snapshot.tokens[..self.streams].iter().collect();
        let mut refs: Vec<_> = caches.iter_mut().collect();
        let logits = forced(m, &tokens, &mut refs, comm, self.choice)?.0;
        tap::part("sampling", 0);
        let mut picks = (self.snapshot.pick)(&logits)?;
        ensure!(
            picks.len() == self.streams && picks.iter().all(|p| p.len() == PICK.len()),
            "a sampled pick per stream"
        );
        for (i, pick) in picks.iter_mut().enumerate() {
            tap::part("sampling", i);
            for (name, a) in PICK.iter().zip(pick) {
                tap::root(name, a)?;
            }
        }
        let picks: Vec<Array> = picks.into_iter().flatten().collect();
        let mut queue: Vec<_> = picks.iter().collect();
        if self.completing == 0 {
            let pooled = caches.iter().flat_map(|c| &c.layers);
            let pooled = pooled.filter(|l| l.ratio > 1);
            queue.extend(pooled.flat_map(|l| [&l.pend_kv, &l.pend_gate]));
        }
        async_eval(&queue)?;
        Ok(picks)
    }
}

#[cfg(test)]
mod tests;
