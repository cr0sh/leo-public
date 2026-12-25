//! The model as the engine drives it: a sequence's prefill in slices on the model's chunk grid, then one decode per
//! step (or one DSpark cycle per tick).
//!
//! leo-rank adapts leo-model's `Model` (with its `Collective`) to [`StepModel`]; tests use a fake. Every call
//! runs on the engine's thread, the same sequence on both ranks; the collectives inside `prefill`/`decode`
//! couple the ranks step by step. Several sequences interleave call by call (the engine's ticks), each on its own
//! cache, so a call must leave no collective work of its sequence unqueued when it returns: what it built is
//! evaluated or queued for evaluation (a lazy pick's `queue`, a cycle's `async_eval`), and a graph built for one
//! sequence is never evaluated in another's call.
//!
//! Plain requests, greedy and sampled, decode with a one-step lookahead: [`StepModel::greedy_lazy`] or
//! [`StepModel::sample_lazy`] queues a step's pick without reading it, [`StepModel::decode_pick`] builds the next
//! step from it, and only then [`StepModel::read_pick`] waits for the pick on the host.
//!
//! A model with a draft (DSpark) decodes speculatively instead: [`StepModel::spec_start`] starts the decode for
//! the request's sampling parameters, then each [`StepModel::spec_step`] runs one cycle that emits one or more
//! tokens: greedy ones for a greedy request, sampled ones (speculative sampling) for a sampled request. The model
//! decides which requests it decodes speculatively; the others decode plainly.
//!
//! A model with a batched step ([`StepModel::max_batch`] > 1) decodes several plain sequences in one call
//! ([`StepModel::decode_batch`]): one row per sequence, each decoding its previous step's pick on its own cache, each
//! row's pick queued as the single path's. The call couples the ranks like a single step: it returns with every row's
//! work queued.
//!
//! A model with a batched speculative step ([`StepModel::max_spec_batch`] > 1) also runs one DSpark cycle of several
//! speculative sequences in one call ([`StepModel::spec_step_batch`]): one [`SpecRow`] per sequence, each on its own
//! cache and cycle state, each emitting what its own cycle emits.

use anyhow::Result;

use crate::SamplingParams;
use crate::control::Ahead;
use crate::timeline::TickTrace;
use crate::vision::{ImageSpan, ImageSpans};

/// The logits of one decode step, `[vocab]`, replicated: bit-identical on every rank.
pub trait Logits {
    /// The greedy token (the first index of the maximum) and its logprob `logit − logsumexp(logits)`.
    /// The real model computes this on the GPU without copying the logits out.
    fn greedy(&self) -> Result<(u32, f32)>;
}

/// How a batched row picks its token ([`StepModel::decode_batch`]): as [`StepModel::greedy_lazy`], or as
/// [`StepModel::sample_lazy`] with these arguments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RowPick {
    Greedy,
    Sampled {
        temperature: f32,
        top_p: f32,
        u: f32,
    },
}

/// One sequence of a batched DSpark cycle ([`StepModel::spec_step_batch`]): its cycle state and cache, and the
/// limits [`StepModel::spec_step`] takes.
pub struct SpecRow<'a, S, C> {
    pub spec: &'a mut S,
    pub cache: &'a mut C,
    /// The most tokens its cycle may emit (at least 1).
    pub max_emit: usize,
    /// The tokens that end its request (EOS unless `ignore_eos`, and its stop ids).
    pub stop: &'a dyn Fn(u32) -> bool,
}

/// A sequence's whole remaining context and its cache in a batched prefill pass.
pub struct PrefillRow<'a, C> {
    pub tokens: &'a [u32],
    pub cache: &'a mut C,
}

/// Model calls shared by both ranks of the engine.
pub trait StepModel {
    /// The KV/state cache of one sequence. A clone is a snapshot: decoding into the original leaves the
    /// clone's state unchanged (the engine keeps one across a single lookahead step, to restore it).
    type Cache: Clone;
    type Logits: Logits;
    /// A pick that may not be computed yet, on the device: a greedy one ([`StepModel::greedy_lazy`]) or a
    /// sampled one ([`StepModel::sample_lazy`]), its token and logprob.
    type Pick;

    /// The tokens that end a request with `FinishReason::Stop` unless `ignore_eos` is set.
    fn eos_token_ids(&self) -> &[u32];
    /// An empty cache.
    fn new_cache(&mut self) -> Result<Self::Cache>;
    /// Append `tokens` (never empty) to `cache`. The engine prefills a context in slices that end on the
    /// [`StepModel::chunk_tokens`] grid (or at the context's end), one call per slice; the cache after the last slice
    /// must equal the cache of one call over the whole context on a cold run. The first slice after a partial hit
    /// may also rebuild local state from the cached context.
    fn prefill(&mut self, tokens: &[u32], cache: &mut Self::Cache) -> Result<()>;
    /// The position a prefill counts its chunks from after a prefix hit of `cached` of the `ctx` context tokens:
    /// `Some(cached)`, or None for the absolute grid. Asked once per request on every rank, right after the
    /// restore's vote. The two cuts may round differently, so the answer must depend on the arguments alone: not on
    /// the rank, the load, the pacing or the slices.
    fn hit_origin(&self, _cached: usize, _ctx: usize, _image: bool) -> Option<usize> {
        None
    }
    /// [`StepModel::prefill`] for a text request whose [`StepModel::hit_origin`] is `origin`: `tokens` (never empty)
    /// start a whole number of [`StepModel::chunk_tokens`] past `origin`, and end so or at the context's end. The
    /// first slice also rebuilds the local state. The cache after the last slice must equal the cache of one call over
    /// everything after `origin`.
    fn prefill_hit(
        &mut self,
        _tokens: &[u32],
        _origin: usize,
        _cache: &mut Self::Cache,
    ) -> Result<()> {
        anyhow::bail!("this model counts no prefill from a hit")
    }
    /// The expanded prompt's image placeholder ID, or `None` if this rank cannot prefill images.
    fn image_token_id(&self) -> Option<u32>;
    /// Append one prefill slice of an image request (always prefilled alone) using its unchanged token IDs: the
    /// image counterpart of [`StepModel::prefill`], with the same slice grid and the same partial-hit replay.
    /// `tokens` empty is the image counterpart of [`StepModel::replay_only`] after a hit covering the whole context.
    ///
    /// `layout` is the request's whole image layout (every span, absolute positions), the same on every call of the
    /// request. `rows` is the request's provided set of projected rows (a subset of `layout`, absolute positions),
    /// passed whole on every computed or replay-only slice of the request; `None` when no span has rows. The model
    /// uses exactly the rows of the positions this call computes or replays (a span cut by the slice start or end
    /// uses its matching row sub-range), and masks by `layout` the image positions in the lookback before the call's
    /// first position ([`StepModel::image_row_lookback`]), whether or not their rows are present. A layout position
    /// the call computes or replays whose rows are absent is an error, never a text fallback. Spans wholly outside
    /// are ignored. Ordinary text requests use [`StepModel::prefill`] instead.
    fn prefill_image(
        &mut self,
        tokens: &[u32],
        layout: &[ImageSpan],
        rows: Option<&ImageSpans>,
        cache: &mut Self::Cache,
    ) -> Result<()>;
    /// How far before a prefix hit an image span still needs its projected rows: with a hit of `P` tokens, every
    /// span ending after `P - image_row_lookback()` is replayed or seen by the replay's local state (window and
    /// n-gram depth), so it needs rows; spans ending at or before it need only their identity in the prefix keys.
    fn image_row_lookback(&self) -> usize;
    /// After a hit that covers the whole context, rebuild anything the prefix cache does not store, without
    /// appending tokens. Called on both ranks on the restore tick, before decode can use the cache.
    fn replay_only(&mut self, cache: &mut Self::Cache) -> Result<()>;
    /// Extra prefill rows computed on a prefix hit, for the memory ledger. Zero for models that need no replay.
    fn prefix_replay_tokens(&self) -> usize;
    /// The prefill grid in tokens (> 0): every prefill slice the engine runs ends on a multiple of it, or at the
    /// end of the context.
    fn chunk_tokens(&self) -> usize;
    /// The most sequences one prefill pass takes. 1: the engine never batches prefills.
    fn max_prefill_batch(&self) -> usize;
    /// Append each part's remaining context, in this order on every rank. Parts are nonempty, start on the
    /// chunk grid, and are shorter than one chunk. No prefix replay is needed. B = 1 must be exactly the single
    /// path.
    fn prefill_batch(&mut self, parts: &mut [PrefillRow<'_, Self::Cache>]) -> Result<()>;
    /// The memory `cache` holds (its KV and state), for the KV gauge (`leo_obs::resources::set_kv_bytes`, the sum
    /// over the running sequences).
    fn cache_bytes(&self, cache: &Self::Cache) -> u64;
    /// Append `token` to `cache` and return the logits of the next position.
    fn decode(&mut self, token: u32, cache: &mut Self::Cache) -> Result<Self::Logits>;
    /// [`Logits::greedy`] of `logits`, queued for evaluation; nothing waits for it.
    fn greedy_lazy(&mut self, logits: &Self::Logits) -> Result<Self::Pick>;
    /// The token [`crate::sampling::sample_at`]`(logits, temperature, top_p, u)` draws (the same rule, up to the
    /// model's f32 rounding) and its logprob `logit − logsumexp(logits)`, queued for evaluation; nothing waits for
    /// it. `u` is the step's uniform ([`crate::sampling::uniform`]). The token is in the vocabulary whatever the
    /// logits, so the next step can be built from it before the pick is read.
    fn sample_lazy(
        &mut self,
        logits: &Self::Logits,
        temperature: f32,
        top_p: f32,
        u: f32,
    ) -> Result<Self::Pick>;
    /// [`StepModel::decode`] of the pick's token, built without waiting for it.
    fn decode_pick(&mut self, pick: &Self::Pick, cache: &mut Self::Cache) -> Result<Self::Logits>;
    /// Waits for the pick and returns its token and logprob, as [`Logits::greedy`] (a greedy pick) or
    /// [`crate::sampling::sample_at`] (a sampled one) would. A sampled pick of non-finite logits is an error, as
    /// `sample_at`'s.
    fn read_pick(&mut self, pick: &Self::Pick) -> Result<(u32, f32)>;

    /// Attach the raw top `k` alternatives to a plain pick, without changing its token or logprob.
    /// Called only on the reporting rank, with `k >= 2`. May queue rank-local work but must not wait or run
    /// collectives.
    fn top_lazy(&mut self, logits: &Self::Logits, pick: &mut Self::Pick, k: usize) -> Result<()>;

    /// Read the alternatives previously attached to `pick` by [`StepModel::top_lazy`].
    fn read_top(&mut self, pick: &Self::Pick) -> Result<Vec<(u32, f32)>>;

    /// The most rows one [`StepModel::decode_batch`] takes. 1: the model has no batched step, so the engine never
    /// groups sequences.
    fn max_batch(&self) -> usize;

    /// One decode step of B = `inputs.len()` sequences, 1 ..= [`StepModel::max_batch`], and each row's pick, queued
    /// for evaluation (nothing waits): row b is [`StepModel::decode_pick`] of `inputs[b]`, its sequence's previous
    /// pick, on `caches[b]`, then [`StepModel::greedy_lazy`] / [`StepModel::sample_lazy`] as `picks[b]` says, up to the
    /// model's batched rounding. B = 1 must be exactly the single path. Every rank calls it with the same rows in
    /// the same order.
    ///
    /// `tops` is `Some` on the reporting rank only, one count per row: a row with `tops[b] >= 2` also gets its
    /// alternatives ([`StepModel::top_lazy`]), without changing the batch (its rounding or collectives). `trace` lets
    /// the model time its graph build and its queuing apart.
    fn decode_batch(
        &mut self,
        inputs: &[&Self::Pick],
        caches: &mut [&mut Self::Cache],
        picks: &[RowPick],
        tops: Option<&[u16]>,
        trace: TickTrace<'_>,
    ) -> Result<Vec<Self::Pick>>;

    /// The prefill pacing of the slice about to run ([`crate::pacer::PrefillPace`]), called on every rank before
    /// each prefill slice, Some for a throttled engine on every rank alike, and with None after a paced slice. The
    /// model rests after each prefill chunk as rank 0's `gap` says.
    fn set_pace(&mut self, pace: Option<crate::pacer::PrefillPace>);
    /// The context that follows the prefill slice about to run, as far as the engine knows it: called on every rank
    /// before each prefill slice ([`StepModel::prefill`], [`StepModel::replay_only`]), with the tokens from the slice's
    /// end (at most two [`StepModel::chunk_tokens`] of them) while more context follows, else None. The next slice of
    /// the sequence usually starts with them, unless another sequence's work runs first or the sequence ends. The
    /// model may start reading what that slice needs in this slice's tail; its results must not depend on it.
    fn set_prefill_next(&mut self, next: Option<&[u32]>);
    /// Whatever a slice started for its next slice ([`StepModel::set_prefill_next`]) will not be used: its sequence
    /// ended before that slice, or the engine has no work. Called on every rank alike, between ticks' model calls.
    fn drop_prefill_carry(&mut self);
    /// The requests next in line to prefill ([`Ahead`]), whose first slice may start with one of the next ticks: called
    /// on every rank before each tick, empty when none waits. The model may start reading from disk what their first
    /// chunks need, off this thread and behind the reads of running work, and stops for a request that is no longer
    /// named. A hint: it must return at once and cannot fail, and no result may depend on it.
    fn read_ahead(&mut self, line: &[Ahead]);
    /// Waits until all queued GPU work has finished ([`crate::pacer`]: before every rest).
    fn sync(&mut self) -> Result<()>;
    /// Moves file cache that this rank knows to be clean and reclaimable to where [`StepModel::idle_available`] counts
    /// it, when there is enough of it. Called on every rank alike at an idle boundary, right before the sample, when
    /// rank 0 finds the agreed budget short. It evicts nothing and changes no result; on a failure the sample is what
    /// it was. The default does nothing.
    fn give_back_file_cache(&mut self) {}
    /// Sample this rank's available memory at an idle boundary, without GPU collectives or waiting for the peer.
    /// The engine asks for it on both model threads; `None` (sampling is not configured) is an error there.
    fn idle_available(&mut self) -> Result<Option<u64>>;
    /// The part of the last [`StepModel::idle_available`] that lasts when the kernel moves file cache between its queues, from
    /// the same counts and with the same credit: the budget deep prefix hits are judged by
    /// ([`crate::MemoryGuard::steady`]). 0, the default: not known, and no deep step applies.
    fn idle_steady(&mut self) -> Result<u64> {
        Ok(0)
    }
    /// The MLX buffer cache bytes this rank's [`StepModel::idle_available`] credits as available: freed buffers the
    /// allocator keeps and will refill after a prefill. The leader's admission lowers the credit to the part a lowered
    /// cache limit keeps. The default credits none.
    fn idle_cache(&mut self) -> Result<u64> {
        Ok(0)
    }
    /// The bytes this rank's prefix tier may still grow by: its budget less what it holds. The memory the tier holds
    /// is in [`StepModel::idle_available`]'s raw sample already; what it may still take is not subtracted from it, and
    /// the ledger charges it per request instead ([`crate::MemoryGuard::prefix_free`]). The default is none.
    fn idle_prefix_free(&mut self) -> Result<u64> {
        Ok(0)
    }
    /// Sets the allocator's buffer cache limit (`bytes`, never 0) before a tick's work, on every rank alike: rank 0
    /// chooses it when an admission starts from an idle engine and restores it at the next tick after idle
    /// ([`crate::guard::Calibration`]).
    /// A lower limit trims the cache at the next allocation, and the pages it releases return to the system late; it
    /// never changes a result.
    fn set_cache_limit(&mut self, bytes: u64);
    /// Sets the buffer cache limit to `bytes` (never 0) and releases what the cache holds above it now, not at the next
    /// allocation. Called on every rank alike at an idle boundary, right before a sample, when a request that waits for
    /// memory would fit with the smaller cache. The next tick sets its own limit again. The default does nothing.
    fn trim_cache(&mut self, _bytes: u64) {}
    /// Rests `gap` with the GPU queue drained ([`crate::pacer`]); the fakes record it instead.
    fn rest(&mut self, gap: std::time::Duration) {
        std::thread::sleep(gap);
    }

    /// The state of one speculative decode (DSpark's cycle driver), kept between cycles. A model without a draft
    /// sets it to `std::convert::Infallible`.
    type Spec;

    /// Starts a speculative decode from `input`, the last prompt token, with `cache` holding the prompt before
    /// it, or `None` (nothing run, `cache` unchanged): the engine then decodes plainly. `params` are the
    /// request's: `temperature == 0` asks for greedy tokens, `temperature > 0` for tokens sampled with
    /// `temperature`, `top_p` and the random stream of `seed` ([`crate::sampling::rng`]); the model decides
    /// whether it decodes either kind speculatively. Called in the sequence's first decode tick, which then runs
    /// cycle 0, so it may run work of the first cycle. Its answer must be the same on every rank (it may only depend on
    /// `params` and replicated state).
    fn spec_start(
        &mut self,
        input: u32,
        cache: &mut Self::Cache,
        params: &SamplingParams,
    ) -> Result<Option<Self::Spec>>;

    /// Starts a speculative decode as [`StepModel::spec_start`] does, for a sequence that joins a batched cycle
    /// ([`StepModel::spec_step_batch`]) in this tick instead of running its first cycle alone: the model may defer
    /// all of the start's work to that call (DSpark: the first cycle verifies `input` as one row of the call). The
    /// same contract otherwise: `None` decodes plainly, the answer is the same on every rank. The default is
    /// [`StepModel::spec_start`] (the batched call then runs the first cycle the start leaves).
    fn spec_join(
        &mut self,
        input: u32,
        cache: &mut Self::Cache,
        params: &SamplingParams,
    ) -> Result<Option<Self::Spec>> {
        self.spec_start(input, cache, params)
    }

    /// The request the next [`StepModel::spec_start`] or [`StepModel::spec_join`] is for (the engine's id, the same
    /// on every rank), for the model's own records. The default ignores it.
    fn set_request(&mut self, id: u64) {
        let _ = id;
    }

    /// One cycle of the speculative decode: the next tokens of the request with their logprobs, at least one
    /// and at most `max_emit`. For a greedy request they are the tokens (and logprobs) plain greedy decode would
    /// pick, up to the model's exactness. For a sampled request they are distributed as plain sampling's
    /// ([`crate::sampling::sample_at`] with the same temperature and top_p), not equal to them: the same seed draws
    /// different tokens than plain decode; the logprobs are the model's (`logit − logsumexp(logits)`), as plain's.
    /// The cycle ends early after the first token `stop` is true for (EOS unless `ignore_eos`, and the request's
    /// stop ids), which is then the last one returned. Every rank calls it with the same arguments and must
    /// return the same tokens; the collectives inside couple the ranks cycle by cycle, so how many tokens a cycle
    /// emits may only depend on values replicated on every rank.
    ///
    /// The engine only passes `cache` through: it takes no snapshot of it on this path and drops it when the
    /// request ends, so where a cycle that ends the request leaves it is the model's business.
    fn spec_step(
        &mut self,
        spec: &mut Self::Spec,
        cache: &mut Self::Cache,
        max_emit: usize,
        stop: &dyn Fn(u32) -> bool,
    ) -> Result<Vec<(u32, f32)>>;

    /// Take the last cycle's raw logprob alternatives in emitted token order (including any terminal token).
    /// Called only on the reporting rank, for a request with `top_logprobs >= 2`.
    fn take_spec_top(&mut self, spec: &mut Self::Spec) -> Vec<Vec<(u32, f32)>>;

    /// The most rows one [`StepModel::spec_step_batch`] takes. 1: the model has no batched speculative step, so the
    /// engine never groups speculative sequences.
    fn max_spec_batch(&self) -> usize;

    /// One DSpark cycle of B = `rows.len()` speculative sequences, 1 ..= [`StepModel::max_spec_batch`], each past
    /// its first cycle or started by [`StepModel::spec_join`] in this tick (whose first cycle this is): row b's
    /// tokens are what [`StepModel::spec_step`] of row b's `spec`, `cache`, `max_emit` and
    /// `stop` emits (the same contract), up to the model's batched rounding, which may only depend on the rows of
    /// the call (their order, their depths and the tokens they verify), never on time. Every rank calls it with the
    /// same rows in the same order; the collectives inside couple the ranks call by call, and the call returns with
    /// every row's next work queued, as a single cycle does. An error in any row is the call's error. Returns one
    /// token list per row, in order.
    fn spec_step_batch(
        &mut self,
        rows: &mut [SpecRow<'_, Self::Spec, Self::Cache>],
        trace: TickTrace<'_>,
    ) -> Result<Vec<Vec<(u32, f32)>>>;
}
