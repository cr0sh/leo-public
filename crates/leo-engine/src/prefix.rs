//! Prefix caching: reuse the cache of a prompt prefix seen before.
//!
//! Rank 0 plans, both ranks restore and insert (see [`PrefixCache`]): the engine makes the same `restore` and
//! `insert` calls on both ranks, in the same order, with rank 0's plan. Implementations can restore a
//! checkpoint between prefill chunk boundaries, but the hit must end up
//! equal on both ranks, or the ranks would desync; that is the implementation's vote, not the engine's.

use anyhow::{Result, ensure};

use crate::vision::ImageSpan;

/// A restored prefix: `cache` holds exactly the first `tokens` tokens of the sequence passed to `restore`.
pub struct Hit<C> {
    pub tokens: usize,
    pub cache: C,
}

/// The prefix cache, in three calls per request. Rank 0 alone decides how much to reuse ([`plan`]); the
/// decision travels in the tick's `Admit`, and every rank then tries to [`restore`] those tokens and [`insert`]s
/// what the request produced. `ctx` is always the prompt without its last token (the part that is prefilled).
/// `images` is an image request's layout (empty for text), whose rows replace the token embeddings at their
/// positions: a hit past an image's start must have been stored with the same image (same position and identity).
///
/// Both ranks must leave `restore` with the same answer, or the next collective desyncs them. So `restore`
/// is collective whenever `planned > 0` (and only then, so both ranks take or skip it alike): an
/// implementation loads the segments it can, then votes on a common prefix. Ranks that disagree in length or
/// contents cost hits on both ranks, never a desync. Errors are fatal to the engine, never skipped.
///
/// [`plan`]: PrefixCache::plan
/// [`restore`]: PrefixCache::restore
/// [`insert`]: PrefixCache::insert
pub trait PrefixCache<C> {
    /// Rank 0 only: how many leading tokens of `ctx` to restore (at most `ctx.len()`), judged from rank 0's own
    /// index alone. Rank 1 never calls it.
    fn plan(&mut self, ctx: &[u32], images: &[ImageSpan]) -> Result<u32>;
    /// Every rank, with rank 0's `planned`: the cache of the leading `Hit.tokens` tokens of `ctx`, with
    /// `Hit.tokens <= planned <= ctx.len()`, or `None` for a cold start. Collective when `planned > 0`.
    fn restore(
        &mut self,
        id: u64,
        ctx: &[u32],
        images: &[ImageSpan],
        planned: u32,
    ) -> Result<Option<Hit<C>>>;
    /// Every rank, after request `id` ended (however it ended): offer `c`, the request's cache, whose first
    /// `ctx.len()` tokens are `ctx` (it may hold decoded tokens beyond them); `images` are the spans `ctx` reaches.
    fn insert(&mut self, id: u64, ctx: &[u32], images: &[ImageSpan], c: &C) -> Result<()>;
}

/// No prefix caching: plans nothing, restores nothing, keeps nothing.
pub struct NoCache;

impl<C> PrefixCache<C> for NoCache {
    fn plan(&mut self, _ctx: &[u32], _images: &[ImageSpan]) -> Result<u32> {
        Ok(0)
    }

    fn restore(
        &mut self,
        _id: u64,
        _ctx: &[u32],
        _images: &[ImageSpan],
        planned: u32,
    ) -> Result<Option<Hit<C>>> {
        ensure!(
            planned == 0,
            "NoCache cannot restore a plan of {planned} tokens"
        );
        Ok(None)
    }

    fn insert(&mut self, _id: u64, _ctx: &[u32], _images: &[ImageSpan], _c: &C) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_cache_never_hits() {
        let image = [ImageSpan {
            start: 0,
            rows: 1,
            identity: [1; 32],
        }];
        let ctx = [1, 2, 3];
        for images in [&[][..], &image] {
            let p: &mut dyn PrefixCache<Vec<u32>> = &mut NoCache;
            p.insert(1, &ctx, images, &ctx.to_vec()).unwrap();
            assert_eq!(p.plan(&ctx, images).unwrap(), 0);
            assert!(p.restore(1, &ctx, images, 0).unwrap().is_none());
            assert!(p.restore(1, &ctx, images, 2).is_err());
        }
    }
}
