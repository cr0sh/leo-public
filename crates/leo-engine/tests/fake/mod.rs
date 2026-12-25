//! A deterministic fake [`StepModel`] for engine tests.
//!
//! - Logits are a hash of the sequence so far (prompt and decoded tokens), the same on every rank, coarse
//!   enough to tie often (ties exercise the first-index rule), with EOS and stop tokens coming up regularly.
//! - A pair of fakes is coupled like the real ranks: every prefill and decode exchanges the sequence digest
//!   with the peer and waits for the peer's, so neither rank completes a step before the other has started it,
//!   and any divergence (different tokens, or one rank running a step the other does not) is an error, after
//!   a bounded wait.
//! - Each fake records what it ran: one [`Run`] per sequence cache (the prefilled tokens and every decode input),
//!   and what the cache held at its end (the decode inputs committed to it); and every model call in order
//!   ([`FakeModel::ops`], [`Op`]), so the ranks' interleavings can be compared.
//! - The prefill grid ([`FakeModel::chunk`]) is small, so short prompts are prefilled in several slices. The live
//!   sequence caches are counted ([`FakeModel::live`]: snapshots count with their sequence).
//! - Picks (greedy, and sampled by [`sampling::sample_at`] at the engine's uniforms) are computed at once; the
//!   lazy API ([`StepModel::greedy_lazy`], [`StepModel::sample_lazy`]) only carries them. [`Run::uniforms`]
//!   records the uniforms a request's sampled picks took.
//! - With `spec` set, every request [`FakeModel::decline`] does not decline decodes speculatively (a declined one
//!   decodes plainly, as on a model without `spec`): each [`StepModel::spec_step`] emits the plain greedy
//!   tokens (greedy requests) or tokens the fake's own sampler draws (sampled requests: [`sampling::sample_at`] on
//!   the random stream of [`spec_seed`], so the same seed gives other tokens than plain sampled decode, as the
//!   real speculative sampler does), as many per cycle as [`cycle_len`] of the digest at the cycle's start (a
//!   stand-in for the accepted count, replicated like the real one), cut by `max_emit` and after a stop token,
//!   and exchanges the digest once per cycle. [`Run::cycles`] records each cycle's count.
//! - The pacing calls (`set_pace`, `sync`, `rest`) are recorded in order in [`FakeModel::pacing`] ([`Pacing`]); `rest`
//!   records its gap instead of sleeping.
//! - With [`FakeModel::max_batch`] above 1 the fake takes batched steps: each row is exactly the single step
//!   (decode_pick, then the pick), so a sequence's tokens in a batch equal its tokens alone; the batch is
//!   recorded as one [`Op::Batch`] (its rows' decodes are not recorded as [`Op::Decode`] too).
//! - With [`FakeModel::max_spec_batch`] above 1 the fake takes batched speculative cycles: each row runs exactly its
//!   single cycle (a speculative sequence's tokens do not depend on its group), the call is recorded as one
//!   [`Op::SpecBatch`] (not as [`Op::Cycle`]s) and exchanges one digest over all its rows.

pub mod pair;

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use anyhow::{Result, anyhow, bail, ensure};
use leo_engine::timeline::TickTrace;
use leo_engine::vision::{ImageSpan, ImageSpans};
use leo_engine::{
    Ahead, CheckedSubmit, Engine, EngineHandle, Event, FinishReason, Hit, Ledger, Logits,
    MemoryGuard, PrefixCache, Request, RowPick, SamplingParams, SpecRow, StepModel, Submission,
    sampling,
};
use leo_obs::request::Ctx;
use rand_chacha::ChaCha20Rng;
use tokio::sync::mpsc::UnboundedReceiver;

pub const VOCAB: u32 = 32;
pub const EOS: u32 = 31;
/// How long a rank waits for its peer at a step before declaring a desync.
const EXCHANGE_TIMEOUT: Duration = Duration::from_secs(10);
const SEED: u64 = 0x5eed;

pub fn mix(h: u64, x: u64) -> u64 {
    let mut z = h ^ x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The logits after the sequence with digest `h`.
pub fn logits(h: u64) -> Vec<f32> {
    (0..VOCAB)
        .map(|i| ((mix(h, i as u64 + 1) >> 40) % 40) as f32 * 0.25 - 5.0)
        .collect()
}

/// What one rank ran for one request.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    /// The leading context tokens restored from the prefix cache instead of prefilled.
    pub restored: Vec<u32>,
    pub prefill: Vec<u32>,
    pub image_slices: Vec<ImageSlice>,
    /// Every decode run, in order, including a lookahead step discarded afterwards.
    pub decodes: Vec<u32>,
    /// The uniforms of the plain sampled picks queued, in order, including a lookahead step's.
    pub uniforms: Vec<f32>,
    /// The decode inputs the request's cache held when the engine dropped it: the steps committed. Written by
    /// every [`FakeCache`] (snapshots too) as it drops; the engine's cache outlives its snapshots, so the last
    /// write is its own.
    pub cache: Vec<u32>,
    /// The tokens each speculative cycle emitted; `None` if no speculative decode started.
    pub cycles: Option<Vec<usize>>,
}

impl Run {
    /// The context this run's cache was built on (restored and prefilled).
    pub fn ctx(&self) -> Vec<u32> {
        let mut p = self.restored.clone();
        p.extend_from_slice(&self.prefill);
        p
    }

    /// The prompt this run served (it decoded at least once).
    pub fn prompt(&self) -> Vec<u32> {
        let mut p = self.ctx();
        p.push(self.decodes[0]);
        p
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageSlice {
    /// The cache's length before the call (the restored or prefilled context).
    pub offset: usize,
    /// The call replayed the window before `offset` (the first slice after a prefix hit).
    pub replay: bool,
    pub tokens: Vec<u32>,
    /// The whole layout the call got.
    pub layout: Vec<ImageSpan>,
    /// The rows the call got (the request's provided set).
    pub rows: Vec<(ImageSpan, Vec<u8>)>,
}

pub type Log = Arc<Mutex<Vec<Run>>>;

/// One model call, with the [`Run`] it worked on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    Prefill {
        run: usize,
        tokens: usize,
    },
    /// A slice counted from the hit at `origin`; the first one's replay is part of it.
    PrefillHit {
        run: usize,
        tokens: usize,
        origin: usize,
    },
    PrefillBatch {
        runs: Vec<usize>,
        tokens: Vec<usize>,
    },
    Replay {
        run: usize,
    },
    Decode {
        run: usize,
    },
    Cycle {
        run: usize,
    },
    /// One batched step: its rows' runs, in row order.
    Batch {
        runs: Vec<usize>,
    },
    /// One batched speculative cycle: its rows' runs, in row order.
    SpecBatch {
        runs: Vec<usize>,
    },
}

impl Op {
    /// The run it worked on (a batch: its first row's).
    pub fn run(&self) -> usize {
        match self {
            Op::Prefill { run, .. }
            | Op::PrefillHit { run, .. }
            | Op::Replay { run }
            | Op::Decode { run }
            | Op::Cycle { run } => *run,
            Op::PrefillBatch { runs, .. } | Op::Batch { runs } | Op::SpecBatch { runs } => runs[0],
        }
    }
}

pub type Ops = Arc<Mutex<Vec<Op>>>;

/// The live sequence caches: clones per run, and the most runs alive at once.
#[derive(Debug, Default)]
pub struct LiveCaches {
    clones: HashMap<usize, usize>,
    pub max: usize,
}

impl LiveCaches {
    pub fn is_empty(&self) -> bool {
        self.clones.is_empty()
    }
}

pub type Live = Arc<Mutex<LiveCaches>>;

fn live_add(live: &Live, run: usize) {
    let mut l = live.lock().unwrap();
    *l.clones.entry(run).or_default() += 1;
    l.max = l.max.max(l.clones.len());
}

/// One pacing call the engine made to a [`FakeModel`].
#[derive(Clone, Debug, PartialEq)]
pub enum Pacing {
    /// `set_pace`: the request's target (None: unthrottled or ended).
    Pace(Option<u16>),
    Sync,
    Rest(Duration),
}

pub type PacingLog = Arc<Mutex<Vec<Pacing>>>;

/// One call the engine made to a [`FakeModel`] about the next prefill slice.
#[derive(Clone, Debug, PartialEq)]
pub enum Carry {
    /// `set_prefill_next`: the context after the slice about to run.
    Next(Option<Vec<u32>>),
    /// `drop_prefill_carry`, with the number of [`Op`]s recorded before it (where it falls among the model calls).
    Drop { ops: usize },
}

pub type CarryLog = Arc<Mutex<Vec<Carry>>>;
/// The line of every `read_ahead` call, in order: one per tick.
pub type AheadLog = Arc<Mutex<Vec<Vec<Ahead>>>>;

pub struct FakeCache {
    h: u64,
    run: usize,
    /// Context tokens in this cache.
    len: usize,
    replay_pending: bool,
    /// The decode inputs committed to this cache.
    decodes: Vec<u32>,
    log: Log,
    live: Live,
}

impl Clone for FakeCache {
    fn clone(&self) -> Self {
        live_add(&self.live, self.run);
        FakeCache {
            h: self.h,
            run: self.run,
            len: self.len,
            replay_pending: self.replay_pending,
            decodes: self.decodes.clone(),
            log: self.log.clone(),
            live: self.live.clone(),
        }
    }
}

impl Drop for FakeCache {
    fn drop(&mut self) {
        if let Ok(mut log) = self.log.lock() {
            log[self.run].cache = self.decodes.clone();
        }
        if let Ok(mut l) = self.live.lock() {
            let n = l.clones.get_mut(&self.run).unwrap();
            *n -= 1;
            if *n == 0 {
                l.clones.remove(&self.run);
            }
        }
    }
}

/// The logits of one step, and the [`Run`] they belong to.
pub struct FakeLogits(Vec<f32>, usize);

impl Logits for FakeLogits {
    fn greedy(&self) -> Result<(u32, f32)> {
        sampling::greedy(&self.0)
    }
}

/// One queued pick, plus optional rank-local reporting data.
pub struct FakePick {
    picked: (u32, f32),
    top: Vec<(u32, f32)>,
}

impl FakePick {
    fn new(picked: (u32, f32)) -> Self {
        Self {
            picked,
            top: Vec::new(),
        }
    }
}

struct Link {
    tx: Sender<u64>,
    rx: Receiver<u64>,
}

/// A ledger that admits everything: every request is priced at 0 bytes, with no floor.
pub fn open_ledger() -> Ledger {
    Ledger {
        guard: MemoryGuard {
            available: u64::MAX,
            steady: 0,
            floor: 0,
            fixed: 0,
            per_token: 0,
            calibration: None,
            cache: 0,
            prefix_free: 0,
        },
        kv_per_token: 0,
        context_tokens: usize::MAX,
    }
}

/// Polls `submit` once: the request is in the engine's queue when this returns. The returned future waits for its
/// admission decision, which that poll may already have got.
pub fn queued<'a>(mut submit: CheckedSubmit<'a>) -> impl Future<Output = Submission> + 'a {
    let first = submit
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()));
    async move {
        match first {
            Poll::Ready(s) => s,
            Poll::Pending => submit.await,
        }
    }
}

/// Submits `r` with an observability context ([`queued`]); the returned future gives the events of a request that
/// fits alone.
pub fn enqueue(
    handle: &EngineHandle,
    r: &Request,
) -> impl Future<Output = UnboundedReceiver<Event>> {
    let ctx = Ctx::new(tracing::Span::none(), "test");
    let submission = queued(handle.submit_checked(r.clone(), ctx));
    async move { submission.await.events.expect("the request fits alone") }
}

pub struct FakeModel {
    rank: usize,
    /// The tokens that end a request (EOS).
    pub eos: Vec<u32>,
    link: Option<Link>,
    log: Log,
    decodes: usize,
    /// Fail the decode with this (0-based, over the model's life) index.
    pub fail_at_decode: Option<usize>,
    /// Decode requests speculatively (those [`FakeModel::decline`] does not decline).
    pub spec: bool,
    /// The requests a `spec` model declines to decode speculatively (`spec_start` and `spec_join` return None).
    pub decline: fn(&SamplingParams) -> bool,
    /// The prefill grid.
    pub chunk: usize,
    /// The local state to rebuild after a prefix hit (0 when none is needed).
    pub replay: usize,
    /// The shallowest off-grid text hit whose prefill may count its chunks from the hit (None: never). As in the real
    /// model it takes a chunk of new tokens, and two chunks fewer than on the grid or an even number of them.
    pub origin_min: Option<usize>,
    /// The most rows of a batched step (1: none).
    pub max_batch: usize,
    /// The most parts of a batched prefill pass (1: none).
    pub max_prefill_batch: usize,
    /// The most rows of a batched speculative cycle (1: none).
    pub max_spec_batch: usize,
    /// Skew the logprob of the pick this (0-based, over the model's life) read returns: a token the ranks report
    /// differently while their caches stay alike.
    pub skew_read: Option<usize>,
    reads: usize,
    /// Skew the logprob of the first token of the last row of this (0-based, over the model's life) batched
    /// speculative cycle: a token the ranks report differently while their caches stay alike.
    pub skew_spec_batch: Option<usize>,
    spec_batches: usize,
    /// How long each prefill call takes.
    pub prefill_delay: Duration,
    /// A one-shot gate before the first prefill finishes.
    pub prefill_gate: Option<Box<dyn FnOnce() + Send>>,
    /// A gate invoked by each solo prefill, after recording the inputs but before returning.
    pub prefill_gate_each: Option<Box<dyn FnMut() + Send>>,
    pub image_token: Option<u32>,
    pub fail_image_prefill: bool,
    /// `image_row_lookback`; None: `replay`.
    pub image_lookback: Option<usize>,
    /// The simulated local sample of the available bytes, only allowed with no live caches; None: `u64::MAX`.
    pub sample_memory: Option<Box<dyn FnMut() -> Result<u64> + Send>>,
    /// The steady part of its idle samples ([`StepModel::idle_steady`]); None: the test ledger's.
    pub sample_steady: Option<Box<dyn FnMut() -> Result<u64> + Send>>,
    /// The MLX cache its samples credit, and the prefix tier's room.
    pub idle_cache: u64,
    pub idle_prefix_free: u64,
    /// What `give_back_file_cache` does, only allowed with no live caches.
    pub give_back: Option<Box<dyn FnMut() + Send>>,
    /// The limits `trim_cache` was called with, in order: it cuts `idle_cache` to them, only with no live caches.
    pub trims: Arc<Mutex<Vec<u64>>>,
    /// What else a trim does, given the bytes it releases.
    pub on_trim: Option<Box<dyn FnMut(u64) + Send>>,
    /// The cache limits `set_cache_limit` was called with, in order.
    pub limits: Arc<Mutex<Vec<u64>>>,
    /// The pacing calls, in order.
    pub pacing: PacingLog,
    /// The next-slice calls, in order.
    pub carry: CarryLog,
    pub ahead: AheadLog,
    /// Every prefill, decode and cycle, in order.
    pub ops: Ops,
    pub live: Live,
}

impl FakeModel {
    fn new(rank: usize, link: Option<Link>) -> Self {
        FakeModel {
            rank,
            eos: vec![EOS],
            link,
            log: Log::default(),
            decodes: 0,
            fail_at_decode: None,
            spec: false,
            decline: |_| false,
            chunk: 4,
            replay: 0,
            origin_min: None,
            max_batch: 1,
            max_spec_batch: 1,
            max_prefill_batch: 1,
            skew_read: None,
            reads: 0,
            skew_spec_batch: None,
            spec_batches: 0,
            prefill_delay: Duration::ZERO,
            prefill_gate: None,
            prefill_gate_each: None,
            image_token: None,
            fail_image_prefill: false,
            image_lookback: None,
            sample_memory: None,
            sample_steady: None,
            give_back: None,
            trims: Arc::default(),
            on_trim: None,
            idle_cache: 0,
            idle_prefix_free: 0,
            limits: Arc::default(),
            pacing: PacingLog::default(),
            carry: CarryLog::default(),
            ahead: AheadLog::default(),
            ops: Ops::default(),
            live: Live::default(),
        }
    }

    /// Rank 0 and rank 1, coupled step by step.
    pub fn pair() -> (FakeModel, FakeModel) {
        let (tx0, rx1) = channel();
        let (tx1, rx0) = channel();
        (
            FakeModel::new(0, Some(Link { tx: tx0, rx: rx0 })),
            FakeModel::new(1, Some(Link { tx: tx1, rx: rx1 })),
        )
    }

    /// One uncoupled rank (runs freely).
    pub fn solo() -> FakeModel {
        FakeModel::new(1, None)
    }

    pub fn log(&self) -> Log {
        self.log.clone()
    }

    fn exchange(&self, h: u64) -> Result<()> {
        let Some(link) = &self.link else {
            return Ok(());
        };
        let rank = self.rank;
        link.tx
            .send(h)
            .map_err(|_| anyhow!("rank {rank}: peer gone"))?;
        let peer = link
            .rx
            .recv_timeout(EXCHANGE_TIMEOUT)
            .map_err(|e| anyhow!("rank {rank}: no peer step: {e}"))?;
        ensure!(peer == h, "rank {rank}: desync, sequence digests differ");
        Ok(())
    }

    /// Appends one slice, recorded as `op`.
    fn run_prefill(&mut self, tokens: &[u32], c: &mut FakeCache, op: Op) -> Result<()> {
        assert!(!tokens.is_empty());
        self.ops.lock().unwrap().push(op);
        self.append_prefill(tokens, c);
        if let Some(gate) = self.prefill_gate.take() {
            gate();
        }
        if let Some(gate) = &mut self.prefill_gate_each {
            gate();
        }
        std::thread::sleep(self.prefill_delay);
        self.exchange(c.h)
    }
    /// One decode step of `c` (the caller records the op).
    fn step(&mut self, token: u32, c: &mut FakeCache) -> Result<FakeLogits> {
        ensure!(!c.replay_pending, "decode before prefix replay");
        if self.fail_at_decode == Some(self.decodes) {
            bail!("rank {}: injected decode failure", self.rank);
        }
        self.decodes += 1;
        self.log.lock().unwrap()[c.run].decodes.push(token);
        c.decodes.push(token);
        c.h = mix(c.h, token as u64);
        // Uneven step times, so either rank may lead.
        std::thread::sleep(Duration::from_micros(mix(c.h, 77 + self.rank as u64) % 150));
        self.exchange(c.h)?;
        Ok(FakeLogits(logits(c.h), c.run))
    }
}

impl StepModel for FakeModel {
    type Cache = FakeCache;
    type Logits = FakeLogits;
    type Pick = FakePick;
    type Spec = FakeSpec;

    fn give_back_file_cache(&mut self) {
        assert!(
            self.live.lock().unwrap().clones.is_empty(),
            "give-back during a live request"
        );
        if let Some(give_back) = &mut self.give_back {
            give_back();
        }
    }
    fn trim_cache(&mut self, bytes: u64) {
        assert!(
            self.live.lock().unwrap().clones.is_empty(),
            "trim during a live request"
        );
        self.trims.lock().unwrap().push(bytes);
        let released = self.idle_cache.saturating_sub(bytes);
        self.idle_cache -= released;
        if let Some(on_trim) = &mut self.on_trim {
            on_trim(released);
        }
    }
    fn idle_available(&mut self) -> Result<Option<u64>> {
        assert!(
            self.live.lock().unwrap().clones.is_empty(),
            "sample during a live request"
        );
        match &mut self.sample_memory {
            Some(sample) => sample().map(Some),
            None => Ok(Some(u64::MAX)),
        }
    }
    fn idle_steady(&mut self) -> Result<u64> {
        self.sample_steady.as_mut().map_or(Ok(0), |sample| sample())
    }
    fn idle_cache(&mut self) -> Result<u64> {
        Ok(self.idle_cache)
    }
    fn idle_prefix_free(&mut self) -> Result<u64> {
        Ok(self.idle_prefix_free)
    }
    fn set_cache_limit(&mut self, bytes: u64) {
        self.limits.lock().unwrap().push(bytes);
    }
    fn eos_token_ids(&self) -> &[u32] {
        &self.eos
    }

    fn new_cache(&mut self) -> Result<FakeCache> {
        let mut log = self.log.lock().unwrap();
        log.push(Run {
            restored: vec![],
            prefill: vec![],
            image_slices: vec![],
            decodes: vec![],
            uniforms: vec![],
            cache: vec![],
            cycles: None,
        });
        let run = log.len() - 1;
        live_add(&self.live, run);
        Ok(FakeCache {
            h: SEED,
            run,
            len: 0,
            replay_pending: false,
            decodes: vec![],
            log: self.log.clone(),
            live: self.live.clone(),
        })
    }

    fn prefix_replay_tokens(&self) -> usize {
        self.replay
    }

    fn replay_only(&mut self, c: &mut FakeCache) -> Result<()> {
        if c.replay_pending {
            self.ops.lock().unwrap().push(Op::Replay { run: c.run });
            self.exchange(c.h)?;
            c.replay_pending = false;
        }
        Ok(())
    }

    fn prefill(&mut self, tokens: &[u32], c: &mut FakeCache) -> Result<()> {
        self.replay_only(c)?;
        let (run, tokens_n) = (c.run, tokens.len());
        self.run_prefill(
            tokens,
            c,
            Op::Prefill {
                run,
                tokens: tokens_n,
            },
        )
    }

    fn hit_origin(&self, cached: usize, ctx: usize, image: bool) -> Option<usize> {
        let (chunk, new) = (self.chunk, ctx - cached);
        let deep = self.origin_min.is_some_and(|min| cached >= min);
        let paired = new >= chunk && new.div_ceil(chunk).is_multiple_of(2);
        (deep && !image && !cached.is_multiple_of(chunk) && paired).then_some(cached)
    }

    fn prefill_hit(&mut self, tokens: &[u32], origin: usize, c: &mut FakeCache) -> Result<()> {
        assert_eq!(c.replay_pending, self.replay > 0 && c.len == origin);
        assert!((c.len - origin).is_multiple_of(self.chunk));
        c.replay_pending = false;
        let op = Op::PrefillHit {
            run: c.run,
            tokens: tokens.len(),
            origin,
        };
        self.run_prefill(tokens, c, op)
    }

    fn image_token_id(&self) -> Option<u32> {
        self.image_token
    }

    fn image_row_lookback(&self) -> usize {
        self.image_lookback.unwrap_or(self.replay)
    }

    /// Checks the real model's contract: every layout span the call computes or replays (the lookback before the
    /// cache's end on the first slice after a hit) has its rows.
    fn prefill_image(
        &mut self,
        tokens: &[u32],
        layout: &[ImageSpan],
        images: Option<&ImageSpans>,
        cache: &mut FakeCache,
    ) -> Result<()> {
        ensure!(!layout.is_empty(), "image prefill without a layout");
        let replay = cache.replay_pending;
        self.log.lock().unwrap()[cache.run]
            .image_slices
            .push(ImageSlice {
                offset: cache.len,
                replay,
                tokens: tokens.to_vec(),
                layout: layout.to_vec(),
                rows: images
                    .into_iter()
                    .flat_map(ImageSpans::iter)
                    .map(|(span, projected)| (*span, projected.bytes().to_vec()))
                    .collect(),
            });
        let from = if replay {
            cache.len.saturating_sub(self.image_row_lookback())
        } else {
            cache.len
        };
        let to = cache.len + tokens.len();
        let present = images.map_or(&[][..], ImageSpans::spans);
        for s in layout {
            let (start, end) = (s.start as usize, s.end().unwrap() as usize);
            ensure!(
                start >= to || end <= from || present.contains(s),
                "image span {start}..{end} has no rows for positions {from}..{to}"
            );
        }
        if tokens.is_empty() {
            return self.replay_only(cache);
        }
        // Exchange first so a failure test exercises both ranks after the admission ACK is delivered.
        self.prefill(tokens, cache)?;
        ensure!(!self.fail_image_prefill, "injected image prefill failure");
        Ok(())
    }

    fn max_prefill_batch(&self) -> usize {
        self.max_prefill_batch
    }

    fn prefill_batch(&mut self, parts: &mut [leo_engine::PrefillRow<'_, FakeCache>]) -> Result<()> {
        assert!((2..=self.max_prefill_batch).contains(&parts.len()));
        self.ops.lock().unwrap().push(Op::PrefillBatch {
            runs: parts.iter().map(|p| p.cache.run).collect(),
            tokens: parts.iter().map(|p| p.tokens.len()).collect(),
        });
        let mut digest = 0;
        for part in parts {
            assert!(!part.cache.replay_pending);
            self.append_prefill(part.tokens, part.cache);
            digest = mix(digest, part.cache.h);
        }
        self.exchange(digest)
    }
    fn chunk_tokens(&self) -> usize {
        self.chunk
    }

    fn cache_bytes(&self, c: &FakeCache) -> u64 {
        (c.len + c.decodes.len()) as u64
    }

    fn decode(&mut self, token: u32, c: &mut FakeCache) -> Result<FakeLogits> {
        self.ops.lock().unwrap().push(Op::Decode { run: c.run });
        self.step(token, c)
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn decode_batch(
        &mut self,
        inputs: &[&FakePick],
        caches: &mut [&mut FakeCache],
        picks: &[RowPick],
        tops: Option<&[u16]>,
        _trace: TickTrace<'_>,
    ) -> Result<Vec<FakePick>> {
        if let Some(tops) = tops {
            assert_eq!(self.rank, 0);
            assert_eq!(tops.len(), inputs.len());
        }
        ensure!(
            (1..=self.max_batch).contains(&inputs.len())
                && inputs.len() == caches.len()
                && inputs.len() == picks.len(),
            "a batch of {} rows",
            inputs.len()
        );
        let runs = caches.iter().map(|c| c.run).collect();
        self.ops.lock().unwrap().push(Op::Batch { runs });
        let mut out = vec![];
        for (i, ((input, c), pick)) in inputs.iter().zip(caches.iter_mut()).zip(picks).enumerate() {
            let l = self.step(input.picked.0, c)?;
            let mut picked = match *pick {
                RowPick::Greedy => self.greedy_lazy(&l)?,
                RowPick::Sampled {
                    temperature,
                    top_p,
                    u,
                } => self.sample_lazy(&l, temperature, top_p, u)?,
            };
            let k = tops.map_or(0, |t| t[i]);
            if k >= 2 {
                self.top_lazy(&l, &mut picked, k.into())?;
            }
            out.push(picked);
        }
        Ok(out)
    }

    fn greedy_lazy(&mut self, l: &FakeLogits) -> Result<FakePick> {
        Ok(FakePick::new(l.greedy()?))
    }

    fn decode_pick(&mut self, pick: &FakePick, c: &mut FakeCache) -> Result<FakeLogits> {
        self.decode(pick.picked.0, c)
    }

    fn sample_lazy(
        &mut self,
        l: &FakeLogits,
        temperature: f32,
        top_p: f32,
        u: f32,
    ) -> Result<FakePick> {
        self.log.lock().unwrap()[l.1].uniforms.push(u);
        Ok(FakePick::new(sampling::sample_at(
            &l.0,
            temperature,
            top_p,
            u,
        )?))
    }

    fn top_lazy(&mut self, l: &FakeLogits, pick: &mut FakePick, k: usize) -> Result<()> {
        assert_eq!(self.rank, 0);
        assert!(k >= 2);
        pick.top = sampling::top_logprobs(&l.0, k)?;
        Ok(())
    }

    fn read_top(&mut self, pick: &FakePick) -> Result<Vec<(u32, f32)>> {
        assert_eq!(self.rank, 0);
        assert!(!pick.top.is_empty());
        Ok(pick.top.clone())
    }

    fn set_pace(&mut self, pace: Option<leo_engine::PrefillPace>) {
        let watts = pace.map(|p| p.watts);
        self.pacing.lock().unwrap().push(Pacing::Pace(watts));
    }

    fn set_prefill_next(&mut self, next: Option<&[u32]>) {
        let next = next.map(<[u32]>::to_vec);
        self.carry.lock().unwrap().push(Carry::Next(next));
    }

    fn drop_prefill_carry(&mut self) {
        let ops = self.ops.lock().unwrap().len();
        self.carry.lock().unwrap().push(Carry::Drop { ops });
    }

    fn read_ahead(&mut self, line: &[Ahead]) {
        self.ahead.lock().unwrap().push(line.to_vec());
    }
    fn sync(&mut self) -> Result<()> {
        self.pacing.lock().unwrap().push(Pacing::Sync);
        Ok(())
    }

    fn rest(&mut self, gap: Duration) {
        self.pacing.lock().unwrap().push(Pacing::Rest(gap));
    }

    fn read_pick(&mut self, pick: &FakePick) -> Result<(u32, f32)> {
        let skew = self.skew_read == Some(self.reads);
        self.reads += 1;
        let (t, lp) = pick.picked;
        Ok((t, if skew { lp - 1.0 } else { lp }))
    }

    fn spec_start(
        &mut self,
        input: u32,
        c: &mut FakeCache,
        p: &SamplingParams,
    ) -> Result<Option<FakeSpec>> {
        if !self.spec || (self.decline)(p) {
            return Ok(None);
        }
        self.log.lock().unwrap()[c.run].cycles = Some(vec![]);
        let sampler = (p.temperature > 0.0).then(|| Sampler {
            temperature: p.temperature,
            top_p: p.top_p,
            rng: sampling::rng(spec_seed(p.seed)),
        });
        let k = if self.rank == 0 && p.top_logprobs >= 2 {
            p.top_logprobs.into()
        } else {
            0
        };
        Ok(Some(FakeSpec {
            input,
            sampler,
            k,
            tops: Vec::new(),
        }))
    }

    fn spec_step(
        &mut self,
        s: &mut FakeSpec,
        c: &mut FakeCache,
        max_emit: usize,
        stop: &dyn Fn(u32) -> bool,
    ) -> Result<Vec<(u32, f32)>> {
        self.ops.lock().unwrap().push(Op::Cycle { run: c.run });
        let out = self.cycle(s, c, max_emit, stop)?;
        std::thread::sleep(Duration::from_micros(mix(c.h, 78 + self.rank as u64) % 300));
        self.exchange(c.h)?;
        Ok(out)
    }

    fn take_spec_top(&mut self, s: &mut FakeSpec) -> Vec<Vec<(u32, f32)>> {
        assert_eq!(self.rank, 0);
        assert!(s.k >= 2 && !s.tops.is_empty());
        std::mem::take(&mut s.tops)
    }

    fn max_spec_batch(&self) -> usize {
        self.max_spec_batch
    }

    fn spec_step_batch(
        &mut self,
        rows: &mut [SpecRow<'_, FakeSpec, FakeCache>],
        _trace: TickTrace<'_>,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        ensure!(
            (1..=self.max_spec_batch).contains(&rows.len()),
            "a batched cycle of {} rows",
            rows.len()
        );
        let runs = rows.iter().map(|r| r.cache.run).collect();
        self.ops.lock().unwrap().push(Op::SpecBatch { runs });
        let mut out = vec![];
        let mut h = SEED;
        for r in rows.iter_mut() {
            out.push(self.cycle(r.spec, r.cache, r.max_emit, r.stop)?);
            h = mix(h, r.cache.h);
        }
        if self.skew_spec_batch == Some(self.spec_batches) {
            let last = out.last_mut().unwrap();
            last[0].1 -= 1.0;
        }
        self.spec_batches += 1;
        std::thread::sleep(Duration::from_micros(mix(h, 78 + self.rank as u64) % 300));
        self.exchange(h)?;
        Ok(out)
    }
}

impl FakeModel {
    fn append_prefill(&mut self, tokens: &[u32], c: &mut FakeCache) {
        self.log.lock().unwrap()[c.run]
            .prefill
            .extend_from_slice(tokens);
        for &t in tokens {
            c.h = mix(c.h, t as u64);
        }
        c.len += tokens.len();
    }
    /// One speculative cycle of `c` (the caller records the op and exchanges).
    fn cycle(
        &mut self,
        s: &mut FakeSpec,
        c: &mut FakeCache,
        max_emit: usize,
        stop: &dyn Fn(u32) -> bool,
    ) -> Result<Vec<(u32, f32)>> {
        let n = cycle_len(c.h).min(max_emit);
        let mut out = vec![];
        assert!(
            s.tops.is_empty(),
            "the previous cycle's alternatives were not consumed"
        );
        while out.len() < n {
            self.log.lock().unwrap()[c.run].decodes.push(s.input);
            c.decodes.push(s.input);
            c.h = mix(c.h, s.input as u64);
            let l = logits(c.h);
            let picked = match &mut s.sampler {
                Some(x) => {
                    sampling::sample_at(&l, x.temperature, x.top_p, sampling::uniform(&mut x.rng))?
                }
                None => sampling::greedy(&l)?,
            };
            out.push(picked);
            if s.k >= 2 {
                s.tops.push(sampling::top_logprobs(&l, s.k)?);
            }
            s.input = picked.0;
            if stop(picked.0) {
                break;
            }
        }
        let mut log = self.log.lock().unwrap();
        log[c.run].cycles.as_mut().unwrap().push(out.len());
        Ok(out)
    }
}

/// A speculative decode of the fake: the next decode input, and a sampled request's sampler.
pub struct FakeSpec {
    input: u32,
    sampler: Option<Sampler>,
    k: usize,
    tops: Vec<Vec<(u32, f32)>>,
}

struct Sampler {
    temperature: f32,
    top_p: f32,
    rng: ChaCha20Rng,
}

/// The seed of the random stream a sampled speculative decode of the fake draws from, for the request's `seed`.
pub fn spec_seed(seed: u64) -> u64 {
    mix(seed, 0x5bec)
}

/// The tokens a speculative cycle starting at digest `h` emits unless cut: 1 to 6, as the real d5 cycle's R.
pub fn cycle_len(h: u64) -> usize {
    1 + (mix(h, 0xc7c1e) % 6) as usize
}

/// What the engine must produce for `prompt` with nothing cancelled.
pub struct Expected {
    pub tokens: Vec<(u32, f32)>,
    pub reason: FinishReason,
    /// Decode steps run.
    pub steps: u32,
}

/// The speculative cycles of `prompt` with nothing cancelled: per cycle, ([`cycle_len`], tokens emitted).
pub fn spec_reference(prompt: &[u32], p: &SamplingParams) -> Vec<(usize, usize)> {
    let exp = spec_expected(prompt, p);
    // The model emits the reported tokens and the stop token; their decode inputs start at the last prompt one.
    let emitted = exp.steps as usize;
    let inputs: Vec<u32> = std::iter::once(*prompt.last().unwrap())
        .chain(exp.tokens.iter().map(|t| t.0))
        .collect();
    let mut h = digest(&prompt[..prompt.len() - 1]);
    let mut cycles = vec![];
    let mut done = 0;
    while done < emitted {
        let natural = cycle_len(h);
        let n = natural.min(emitted - done);
        for &t in &inputs[done..done + n] {
            h = mix(h, t as u64);
        }
        cycles.push((natural, n));
        done += n;
    }
    cycles
}

pub fn digest(tokens: &[u32]) -> u64 {
    tokens.iter().fold(SEED, |h, &t| mix(h, t as u64))
}

/// What a speculative decode of the fake must produce for `prompt` with nothing cancelled: [`reference`] for a
/// greedy request; for a sampled one the plain sampler's tokens on the stream of [`spec_seed`].
pub fn spec_expected(prompt: &[u32], p: &SamplingParams) -> Expected {
    if p.temperature > 0.0 {
        let p = SamplingParams {
            seed: spec_seed(p.seed),
            ..p.clone()
        };
        reference(prompt, &p)
    } else {
        reference(prompt, p)
    }
}

pub fn reference(prompt: &[u32], p: &SamplingParams) -> Expected {
    let mut rng = sampling::rng(p.seed);
    let mut h = digest(&prompt[..prompt.len() - 1]);
    let mut input = *prompt.last().unwrap();
    let mut tokens = vec![];
    loop {
        h = mix(h, input as u64);
        let l = logits(h);
        let (t, lp) = if p.temperature > 0.0 {
            sampling::sample_at(&l, p.temperature, p.top_p, sampling::uniform(&mut rng)).unwrap()
        } else {
            sampling::greedy(&l).unwrap()
        };
        let steps = tokens.len() as u32 + 1;
        if (!p.ignore_eos && t == EOS) || p.stop_token_ids.contains(&t) {
            return Expected {
                tokens,
                reason: FinishReason::Stop,
                steps,
            };
        }
        tokens.push((t, lp));
        if steps == p.max_tokens {
            return Expected {
                tokens,
                reason: FinishReason::Length,
                steps,
            };
        }
        input = t;
    }
}

/// One call the engine made to a [`FakePrefix`].
#[derive(Clone, Debug, PartialEq)]
pub enum Call {
    Plan {
        ctx: Vec<u32>,
    },
    /// `got` is the restored tokens after the vote.
    Restore {
        id: u64,
        planned: u32,
        got: usize,
    },
    /// The min-over-ranks vote, with this rank's own count.
    Vote {
        own: usize,
    },
    /// The cache's committed decode steps when it was offered.
    Insert {
        id: u64,
        ctx: Vec<u32>,
        decodes: usize,
    },
    /// An image request's plan, with its layout.
    PlanImages {
        ctx: Vec<u32>,
        images: Vec<ImageSpan>,
    },
    /// An image request's restore, with its layout (its vote and restore follow as for text).
    RestoreImages {
        id: u64,
        images: Vec<ImageSpan>,
    },
    /// An image request's insert, with the spans its context reaches.
    InsertImages {
        id: u64,
        ctx: Vec<u32>,
        images: Vec<ImageSpan>,
        decodes: usize,
    },
}

pub type Calls = Arc<Mutex<Vec<Call>>>;

/// A prefix cache over [`FakeCache`]: any prefix is "stored" and rebuilt from the tokens. `plan_tokens` is what
/// this rank would plan (rank 0 only calls it) and `loadable` how many of the planned tokens this rank can
/// load; a coupled pair votes the minimum, treating all loaded blocks as the same generation.
pub type PlanFn = Box<dyn Fn(&[u32]) -> u32 + Send>;
pub type LoadFn = Box<dyn Fn(&[u32], u32) -> usize + Send>;
/// What rank 0 plans for an image request (its context and layout).
pub type PlanImagesFn = Box<dyn Fn(&[u32], &[ImageSpan]) -> u32 + Send>;

pub struct FakePrefix {
    log: Log,
    live: Live,
    replay_pending: bool,
    link: Option<Link2>,
    pub plan_tokens: PlanFn,
    pub plan_image_tokens: PlanImagesFn,
    pub loadable: LoadFn,
    pub calls: Calls,
}

struct Link2 {
    tx: Sender<usize>,
    rx: Receiver<usize>,
}

impl FakePrefix {
    fn new(m: &FakeModel, link: Option<Link2>) -> Self {
        FakePrefix {
            log: m.log(),
            live: m.live.clone(),
            replay_pending: m.replay > 0,
            link,
            plan_tokens: Box::new(|_| 0),
            plan_image_tokens: Box::new(|_, _| 0),
            loadable: Box::new(|_, planned| planned as usize),
            calls: Calls::default(),
        }
    }

    /// One uncoupled rank's, for the model `m`.
    pub fn solo(m: &FakeModel) -> FakePrefix {
        FakePrefix::new(m, None)
    }
    /// Rank 0's and rank 1's, voting with each other; `m0` and `m1` are the ranks' models.
    pub fn pair(m0: &FakeModel, m1: &FakeModel) -> (FakePrefix, FakePrefix) {
        let (tx0, rx1) = channel();
        let (tx1, rx0) = channel();
        (
            FakePrefix::new(m0, Some(Link2 { tx: tx0, rx: rx0 })),
            FakePrefix::new(m1, Some(Link2 { tx: tx1, rx: rx1 })),
        )
    }

    fn vote(&self, own: usize) -> Result<usize> {
        self.calls.lock().unwrap().push(Call::Vote { own });
        let Some(link) = &self.link else {
            return Ok(own);
        };
        link.tx.send(own).map_err(|_| anyhow!("vote: peer gone"))?;
        let peer = link
            .rx
            .recv_timeout(EXCHANGE_TIMEOUT)
            .map_err(|e| anyhow!("vote: no peer: {e}"))?;
        Ok(own.min(peer))
    }
}

impl PrefixCache<FakeCache> for FakePrefix {
    fn plan(&mut self, ctx: &[u32], images: &[ImageSpan]) -> Result<u32> {
        let ctx_vec = ctx.to_vec();
        if images.is_empty() {
            self.calls.lock().unwrap().push(Call::Plan { ctx: ctx_vec });
            return Ok((self.plan_tokens)(ctx));
        }
        self.calls.lock().unwrap().push(Call::PlanImages {
            ctx: ctx_vec,
            images: images.to_vec(),
        });
        Ok((self.plan_image_tokens)(ctx, images))
    }

    fn restore(
        &mut self,
        id: u64,
        ctx: &[u32],
        images: &[ImageSpan],
        planned: u32,
    ) -> Result<Option<Hit<FakeCache>>> {
        if !images.is_empty() {
            self.calls.lock().unwrap().push(Call::RestoreImages {
                id,
                images: images.to_vec(),
            });
        }
        let got = if planned == 0 {
            0
        } else {
            let own = (self.loadable)(ctx, planned).min(planned as usize);
            self.vote(own)?
        };
        self.calls
            .lock()
            .unwrap()
            .push(Call::Restore { id, planned, got });
        if got == 0 {
            return Ok(None);
        }
        let mut log = self.log.lock().unwrap();
        log.push(Run {
            restored: ctx[..got].to_vec(),
            prefill: vec![],
            image_slices: vec![],
            decodes: vec![],
            uniforms: vec![],
            cache: vec![],
            cycles: None,
        });
        let run = log.len() - 1;
        live_add(&self.live, run);
        Ok(Some(Hit {
            tokens: got,
            cache: FakeCache {
                h: digest(&ctx[..got]),
                run,
                len: got,
                replay_pending: self.replay_pending,
                decodes: vec![],
                log: self.log.clone(),
                live: self.live.clone(),
            },
        }))
    }

    fn insert(&mut self, id: u64, ctx: &[u32], images: &[ImageSpan], c: &FakeCache) -> Result<()> {
        assert!(self.live.lock().unwrap().clones.contains_key(&c.run));
        assert_eq!(ctx.len(), c.len);
        if c.decodes.is_empty() {
            assert_eq!(
                digest(ctx),
                c.h,
                "read completed prefill state from the live cache"
            );
        }
        assert!(images.iter().all(|s| (s.start as usize) < ctx.len()));
        let (ctx, decodes) = (ctx.to_vec(), c.decodes.len());
        self.calls.lock().unwrap().push(if images.is_empty() {
            Call::Insert { id, ctx, decodes }
        } else {
            Call::InsertImages {
                id,
                ctx,
                images: images.to_vec(),
                decodes,
            }
        });
        Ok(())
    }
}
