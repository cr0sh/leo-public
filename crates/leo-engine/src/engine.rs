//! Applies rank 0's ticks on both ranks' MLX threads. See docs/design.md section 4, "Engine determinism",
//! "Several requests in flight" and the batching rules.
//!
//! Rank 0 sends each tick before applying it; rank 1 validates it before making model calls. Collectives pair
//! by issue order, so every `StepModel` call must queue or evaluate all the collective work it builds before
//! returning. A plain lookahead snapshot never outlives its tick. The ended sequences' final digest is
//! checked even when the next tick has no work. A model, prefix-cache or channel error is fatal.

use std::collections::VecDeque;
use std::net::{Shutdown, TcpStream};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use leo_obs::request::{Ctx, Current};
use rand_chacha::ChaCha20Rng;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::oneshot;
use tracing::Span;
use tracing::span::EnteredSpan;

use crate::control::{
    self, Admit, Ahead, Conn, Control, Hello, MemoryReport, PhaseCode, PrefixPlan, Recv, Report,
    SetDigest, Throttle, Tick, TokenDigest, Work,
};
use crate::guard::{Ledger, MemoryGuard, Patience, Prefill, Together, Verdict};
use crate::load::{self, Key, Meter, Tally, TickLoad, Unit};
use crate::model::{PrefillRow, RowPick, SpecRow, StepModel};
use crate::obs::{self, DecodeObs};
use crate::pacer::{
    Governor, MAX_PREFILL_GAP, Pacer, PeerPower, PowerSource, PrefillPace, gap, lock_governor,
};
use crate::prefix::PrefixCache;
use crate::sched::{self, Batching, Fill, Picks, View};
use crate::timeline::{ServeTimeline, SignpostSpan, TickTrace};
use crate::vision::{
    ImageLayout, ImageRequest, ImageSpan, MAX_LIVE_IMAGE_BYTES, ROW_BYTES, ROWS_NEEDED,
    check_subset,
};
use crate::{
    CheckedSubmit, Engine, Event, FinishReason, Refusal, Request, SamplingParams, Submission,
    sampling, submission_error,
};

/// The documented default of leo.toml's `[serve] max_sequences`: requests the engine runs at once.
pub const DEFAULT_MAX_SEQUENCES: usize = 4;
/// The documented default of leo.toml's `[serve] priority_slots`: the places beyond `max_sequences` that requests
/// with a negative `priority` may take.
pub const DEFAULT_PRIORITY_SLOTS: usize = 1;
/// Default minimum DSpark-eligible streams for grouping (`[serve] dspark_batch_from`).
/// See docs/design.md section 4, "Batched DSpark", for the policy and its measurements.
pub const DEFAULT_DSPARK_BATCH_FROM: usize = 2;
/// Default minimum tails in a pass (`[serve] prefill_batch_from`): the smallest group that can share the pass.
/// On two Macs (2026-12-10, `batching-session.sh --only prefill`), sharing cut TTFT from B = 4 up in both
/// arrival modes. At B = 2 the first arrival often prefills alone; the scheduler does not hold it.
pub const DEFAULT_PREFILL_BATCH_FROM: usize = 2;
/// Default maximum total rows per pass (`[serve] prefill_batch_rows`): one prefill chunk.
/// The 1024-row cap did not consistently narrow the B = 6 gap to steady-state throughput (two Macs, 2026-12-10,
/// `batching-session.sh --only prefill`).
pub const DEFAULT_PREFILL_BATCH_ROWS: usize = 4096;

enum Cmd {
    Submit(Box<Job>),
    Cancel(u64),
}

/// Set once the leader loop has stopped: why. Guarded with the send side, so no submit is lost.
type Dead = Arc<Mutex<Option<String>>>;

fn lock(d: &Dead) -> std::sync::MutexGuard<'_, Option<String>> {
    d.lock().unwrap_or_else(|e| e.into_inner())
}

const MEMORY_REFRESH: Duration = Duration::from_secs(1);
const MEMORY_REPLY_TIMEOUT: Duration = Duration::from_secs(2);
/// The least time between two requests to give file cache back that nobody waits for, or that did not pay: each can hold
/// the ranks for half a second (docs/ops.md section 8, "Warm Engram tables").
const GIVE_BACK_INTERVAL: Duration = Duration::from_secs(5);
/// What a give-back must raise the agreed budget by for the next one to follow at once while requests wait. Each is only
/// a part of a round, so one is often not enough.
const GIVE_BACK_PAYS: u64 = 1_000_000_000;
/// How many follow each other before the waiting requests are admitted as they fit.
const GIVE_BACKS_IN_A_ROW: u32 = 3;
/// The least time between two trims of the MLX cache: the pages one releases are counted again only some seconds later
/// (docs/ops.md section 8, "When memory is short"), and until then the budget would ask for another one.
const TRIM_INTERVAL: Duration = Duration::from_secs(5);
/// How often an idle engine looks at requests that wait for memory: whether their clients are still there, and the time.
const IDLE_POLL: Duration = Duration::from_millis(20);

/// The prompt that stands in for the next request while nobody waits, in tokens, when the ledger has no calibration.
const STAND_IN: usize = 131_072;

/// Whether `ledger` has no room for requests that hold `kv` bytes and prefill at most `rows` rows, cold and by the pricing
/// a third request must fit.
fn short_of(ledger: &Ledger, rows: usize, kv: u64) -> bool {
    !ledger.fits_fallback(&Together {
        prefills: vec![ledger.prefill(rows, 0, 0, 0, false)],
        pass_rows: None,
        reserved: kv,
        inserts: 0,
        ended: 0,
        running: 1,
        sums: false,
    })
}

/// [`short_of`] for `times` requests of `prompt` tokens and `max_tokens` at once.
fn short_for(ledger: &Ledger, times: usize, prompt: usize, max_tokens: u32) -> bool {
    let kv = ledger.reservation(prompt, max_tokens);
    short_of(ledger, prompt, kv.saturating_mul(times as u64))
}

/// [`STAND_IN`], or the longest prompt whose price was measured; at most the context.
fn stand_in(ledger: &Ledger) -> usize {
    let measured = ledger.guard.calibration.map(|c| c.envelope());
    measured.unwrap_or(STAND_IN).min(ledger.context_tokens)
}

/// The last request to both ranks to give file cache back.
#[derive(Clone, Copy)]
struct GiveBack {
    at: Instant,
    /// How much it raised the agreed budget; 0 without an answer, and once a request was admitted after it: the next one
    /// then waits like any other, or requests that come one by one on a short budget would each start one.
    raised: u64,
    /// It and those right before it while requests waited; 0 when none did.
    in_a_row: u32,
}

/// The give-backs already made for the requests that wait: [`GiveBack::in_a_row`], until [`GIVE_BACK_INTERVAL`] has passed.
fn made(last: Option<GiveBack>, now: Instant) -> u32 {
    last.filter(|g| now.saturating_duration_since(g.at) < GIVE_BACK_INTERVAL)
        .map_or(0, |g| g.in_a_row)
}

/// Whether an idle sample may ask both ranks to give file cache back first: some time after the last one, or at once while
/// requests wait and it pays. That ends by itself, since each has to raise the budget, and in any case after
/// [`GIVE_BACKS_IN_A_ROW`].
fn give_back_due(last: Option<GiveBack>, now: Instant, waiting: bool) -> bool {
    last.is_none_or(|g| {
        let pays = g.raised >= GIVE_BACK_PAYS && g.in_a_row < GIVE_BACKS_IN_A_ROW;
        now.saturating_duration_since(g.at) >= GIVE_BACK_INTERVAL || waiting && pays
    })
}

fn memory_reply(
    samples: &mpsc::Receiver<MemoryReport>,
    id: u64,
    deadline: Instant,
) -> Option<MemoryReport> {
    loop {
        let remaining = deadline.checked_duration_since(Instant::now())?;
        let sample = samples.recv_timeout(remaining).ok()?;
        if sample.id == id && Instant::now() <= deadline {
            return Some(sample);
        }
    }
}

#[test]
fn short_is_no_room_for_the_measured_envelope_as_often_as_the_cap_allows() {
    static MEASURED: crate::Calibration = crate::Calibration {
        ladder: [90, 60, 40, 20],
        growth: [(4, [1; 4]), (8, [2; 4]), (64, [10; 4])],
        kv_line: (u64::MAX, 0),
        prefix_block_tokens: 0,
        prefix_block_bytes: 0,
        prefix_spill_bytes: 0,
        deep: &[],
        open_end: 0,
        at_once: [2; 4],
    };
    let ledger = |available, calibration, context_tokens| Ledger {
        guard: MemoryGuard {
            available,
            steady: 0,
            floor: 0,
            fixed: 100,
            per_token: 3,
            calibration,
            cache: 0,
            prefix_free: 0,
        },
        kv_per_token: 1,
        context_tokens,
    };
    let at = |available| ledger(available, Some(&MEASURED), 1_000);
    assert_eq!(stand_in(&at(0)), 64);
    // 100 fixed, 64 held by each of two and 2 for each of 64 rows; a prompt of the whole context needs 3,100.
    let short = |l: &Ledger| short_for(l, 2, stand_in(l), 0);
    assert!(!short(&at(356)) && short(&at(355)));
    assert!(at(356).max_prompt() < 1_000);
    // Two different ones hold 64 and 10, and prefill one at a time.
    assert!(!short_of(&at(302), 64, 74) && short_of(&at(301), 64, 74));
    assert!(!short_for(&at(292), 1, 64, 0) && short_for(&at(291), 1, 64, 0));
    assert!(!short_for(&at(376), 2, 64, 10) && short_for(&at(375), 2, 64, 10));
    assert_eq!(stand_in(&ledger(0, None, 1_000_000)), 131_072);
    assert_eq!(stand_in(&ledger(0, None, 8)), 8);
}

#[test]
fn give_backs_are_five_seconds_apart_unless_they_pay_while_requests_wait() {
    let t = Instant::now();
    let after = |ms| t + Duration::from_millis(ms);
    let last = |raised, in_a_row| {
        Some(GiveBack {
            at: t,
            raised,
            in_a_row,
        })
    };
    assert_eq!(made(None, t), 0);
    assert_eq!(made(last(0, 2), after(4_999)), 2);
    assert_eq!(made(last(0, 2), after(5_000)), 0);
    const PAYS: u64 = GIVE_BACK_PAYS;
    for waiting in [false, true] {
        assert!(give_back_due(None, t, waiting));
        for (raised, in_a_row) in [(0, 1), (PAYS - 1, 1), (PAYS, 3), (9 * PAYS, 3)] {
            assert!(!give_back_due(
                last(raised, in_a_row),
                after(4_999),
                waiting
            ));
            assert!(give_back_due(last(raised, in_a_row), after(5_000), waiting));
        }
        for in_a_row in [0, 1, 2] {
            assert_eq!(give_back_due(last(PAYS, in_a_row), t, waiting), waiting);
        }
    }
}

#[test]
fn memory_reply_ignores_the_previous_samples_report() {
    let (send, samples) = mpsc::channel();
    let report = MemoryReport {
        id: 42,
        available: 160,
        steady: 150,
        cache: 12,
        prefix_free: 3,
    };
    send.send(MemoryReport {
        id: 41,
        available: 0,
        steady: 0,
        cache: 0,
        prefix_free: 0,
    })
    .unwrap();
    send.send(report).unwrap();
    let deadline = Instant::now() + Duration::from_secs(1);
    assert_eq!(memory_reply(&samples, 42, deadline), Some(report));
}

#[test]
fn a_report_past_its_deadline_does_not_replace_the_budget() {
    let (send, reports) = mpsc::channel();
    send.send(MemoryReport {
        id: 20,
        available: 0,
        steady: 0,
        cache: 0,
        prefix_free: 0,
    })
    .unwrap();
    assert_eq!(
        memory_reply(&reports, 20, Instant::now() - Duration::from_millis(1)),
        None
    );
    // A timed-out wait must not consume the frame; the next wait can discard it by id.
    assert_eq!(reports.try_recv().unwrap().id, 20);
}

/// The idle samples both ranks agreed on: the lower available and steady bytes and the larger credited cache.
struct Refreshed {
    available: AtomicU64,
    steady: AtomicU64,
    cache: AtomicU64,
    prefix_free: AtomicU64,
    /// The lowest cache limit the engine ran under or trimmed to since the sample ([`Leader::credit_only_what_the_level_keeps`]);
    /// `u64::MAX`: none.
    kept: AtomicU64,
}

/// The fixed ledger coefficients and the idle budget the handle and the leader share.
#[derive(Clone)]
struct AdmissionMemory {
    ledger: Ledger,
    refreshed: Arc<Refreshed>,
}

impl AdmissionMemory {
    fn new(ledger: Ledger) -> Self {
        Self {
            ledger,
            refreshed: Arc::new(Refreshed {
                available: AtomicU64::new(ledger.guard.available),
                steady: AtomicU64::new(ledger.guard.steady),
                cache: AtomicU64::new(ledger.guard.cache),
                prefix_free: AtomicU64::new(ledger.guard.prefix_free),
                kept: AtomicU64::new(u64::MAX),
            }),
        }
    }

    /// The budget as both ranks sampled it. While a request runs, whether another one fits alone is judged by it: that one starts
    /// when the engine is idle again, and then a new sample counts the pages a lowered limit released.
    fn as_sampled(&self) -> Ledger {
        let mut ledger = self.ledger;
        let r = &self.refreshed;
        ledger.guard.available = r.available.load(Ordering::Relaxed);
        ledger.guard.steady = r.steady.load(Ordering::Relaxed);
        ledger.guard.cache = r.cache.load(Ordering::Relaxed);
        ledger.guard.prefix_free = r.prefix_free.load(Ordering::Relaxed);
        ledger
    }

    /// The budget for what starts now: `available` and `steady` lose what a lowered limit released since the sample, and the
    /// credited cache is at most that limit.
    fn snapshot(&self) -> Ledger {
        let mut ledger = self.as_sampled();
        let guard = &mut ledger.guard;
        let kept = guard.cache.min(self.refreshed.kept.load(Ordering::Relaxed));
        let released = guard.cache - kept;
        guard.available = guard.available.saturating_sub(released);
        guard.steady = guard.steady.saturating_sub(released);
        guard.cache = kept;
        ledger
    }
}

/// Account for retained host rows and one model-side array copy. The snapshot may already include
/// some of these bytes; this allowance is deliberately conservative.
fn charge_images(mut guard: MemoryGuard, bytes: u64) -> MemoryGuard {
    let bytes = bytes.saturating_mul(2);
    guard.available = guard.available.saturating_sub(bytes);
    guard.steady = guard.steady.saturating_sub(bytes);
    guard
}

#[test]
fn images_are_taken_off_the_steady_bytes_as_off_the_available_ones() {
    let guard = |available, steady| MemoryGuard {
        available,
        steady,
        floor: 0,
        fixed: 0,
        per_token: 0,
        calibration: None,
        cache: 0,
        prefix_free: 0,
    };
    assert_eq!(charge_images(guard(100, 70), 10), guard(80, 50));
    assert_eq!(charge_images(guard(100, 70), 40), guard(20, 0));
}

type ImageBudget = Arc<AtomicU64>;

struct ImagePermit {
    budget: ImageBudget,
    bytes: u64,
}

impl ImagePermit {
    fn new(budget: &ImageBudget, bytes: u64) -> Option<Self> {
        budget
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(bytes)
                    .filter(|&n| n <= MAX_LIVE_IMAGE_BYTES)
            })
            .ok()?;
        Some(Self {
            budget: budget.clone(),
            bytes,
        })
    }
}

impl Drop for ImagePermit {
    fn drop(&mut self) {
        self.budget.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// An image request's layout and the rows it was sent with: the one owner that moves from submission into the
/// sequence, which keeps it until its prefill ends (every computed slice gets the rows), or drops on refusal or
/// cancel. A request that is queued again ([`LeaderSeq::requeue`]) takes it back.
struct ImageRows {
    request: ImageRequest,
    // Rank 1 has no queued submissions; it checks the whole tick's receive budget before allocating.
    _permit: Option<ImagePermit>,
}

impl ImageRows {
    /// The payload bytes of the image frame that carries its rows: None when it was sent with none (no frame).
    fn frame_bytes(&self) -> Option<u64> {
        self.request.rows().map(|r| r.layout().payload_bytes())
    }
}

fn prompt_limit(ledger: &Ledger) -> u32 {
    u32::try_from(ledger.max_prompt()).unwrap_or(u32::MAX)
}

struct HandleInner {
    tx: mpsc::Sender<Cmd>,
    dead: Dead,
    images: ImageBudget,
    memory: AdmissionMemory,
    /// Set by [`EngineHandle::unpace`]; read by the leader.
    unpace: Arc<AtomicBool>,
}

/// Rank 0's engine as the server sees it; cheap to clone. [`run_leader`] stops once every handle is dropped
/// and the accepted requests have ended.
#[derive(Clone)]
pub struct EngineHandle {
    inner: Arc<HandleInner>,
}

/// Rank 0's throttle source: the GPU power target (watts per Mac) from the next admission on (None: unthrottled).
pub type ThrottleSource = Box<dyn FnMut() -> Option<u16> + Send>;

/// The receiving end of an [`EngineHandle`], consumed by [`run_leader`].
pub struct Inbox {
    rx: mpsc::Receiver<Cmd>,
    dead: Dead,
    images: ImageBudget,
    unpace: Arc<AtomicBool>,
    throttle: Option<ThrottleSource>,
    power: Option<PowerSource>,
    max_sequences: NonZeroUsize,
    priority_slots: usize,
    memory: AdmissionMemory,
    patience: Patience,
    dspark_batch_from: usize,
    prefill_batch_from: usize,
    prefill_batch_rows: usize,
    timeline: Option<ServeTimeline>,
}

impl Inbox {
    /// Add the rank-local opt-in serving trace.
    pub fn with_timeline(mut self, timeline: Option<ServeTimeline>) -> Self {
        self.timeline = timeline;
        self
    }
    /// The inbox whose engine takes its power target from `source`, asked at each admission (0 is unthrottled).
    /// Without one the engine runs unthrottled.
    pub fn with_throttle(self, source: ThrottleSource) -> Self {
        Inbox {
            throttle: Some(source),
            ..self
        }
    }

    /// Rank 0's own GPU power, for its power controller (with rank 1's reports). Without one only rank 1's count.
    pub fn with_power(self, source: PowerSource) -> Self {
        Inbox {
            power: Some(source),
            ..self
        }
    }

    /// The inbox whose engine admits requests with a negative priority into `slots` places beyond `max_sequences`
    /// (docs/design.md section 4, "Several requests in flight"; [`DEFAULT_PRIORITY_SLOTS`]).
    /// Without it they take free ordinary places only.
    pub fn with_priority_slots(self, slots: usize) -> Self {
        Inbox {
            priority_slots: slots,
            ..self
        }
    }

    /// The inbox whose engine lets a request that does not fit in memory wait instead of refusing it at once, and frees the
    /// ranks' own caches for it (docs/design.md section 4, "Waiting for memory"). Without it nothing waits.
    pub fn with_patience(self, patience: Patience) -> Self {
        Inbox { patience, ..self }
    }

    /// The inbox whose engine runs the DSpark sequences' cycles batched ([`StepModel::spec_step_batch`]) once
    /// `from` (at least 2) DSpark or not started sequences run (docs/design.md section 4, "Batched DSpark";
    /// [`DEFAULT_DSPARK_BATCH_FROM`]). Without it DSpark sequences take turns, one cycle per tick.
    pub fn with_dspark_batching(self, from: usize) -> Self {
        Inbox {
            dspark_batch_from: from,
            ..self
        }
    }

    /// Batch co-arriving prefill tails from `from` sequences on, at most `rows` total context tokens per pass.
    /// Without it, prefill always runs one sequence at a time.
    pub fn with_prefill_batching(self, from: usize, rows: usize) -> Self {
        Inbox {
            prefill_batch_from: from,
            prefill_batch_rows: rows,
            ..self
        }
    }
}

/// A handle for the server and the inbox for rank 0's engine thread. The normal cap is `max_sequences`; every
/// admission also needs room in `ledger`. Both model threads refresh the available bytes while idle; the initial
/// ledger must already have an agreed sample.
pub fn channel(max_sequences: NonZeroUsize, ledger: Ledger) -> (EngineHandle, Inbox) {
    let (tx, rx) = mpsc::channel();
    let memory = AdmissionMemory::new(ledger);
    let dead = Dead::default();
    let images = ImageBudget::default();
    let unpace = Arc::new(AtomicBool::new(false));
    let inner = Arc::new(HandleInner {
        tx,
        dead: dead.clone(),
        images: images.clone(),
        memory: memory.clone(),
        unpace: unpace.clone(),
    });
    (
        EngineHandle { inner },
        Inbox {
            rx,
            dead,
            images,
            unpace,
            throttle: None,
            power: None,
            max_sequences,
            priority_slots: 0,
            memory,
            patience: Patience::default(),
            dspark_batch_from: usize::MAX,
            prefill_batch_from: usize::MAX,
            prefill_batch_rows: 0,
            timeline: None,
        },
    )
}

fn stopped(id: u64, why: &str) -> Event {
    Event::Error {
        id,
        msg: format!("engine stopped: {why}"),
    }
}

impl EngineHandle {
    /// Stops pacing (a drain): from now on rank 0 sends gaps of 0 and no target, so a throttled engine does not
    /// stretch a preemption. (The prefill's agreement has its own switch, `leo_model::set_prefill_unpace`.)
    pub fn unpace(&self) {
        self.inner.unpace.store(true, Ordering::Relaxed);
    }

    /// Queues `r` and returns its events at once, without waiting for the admission decision and without an
    /// observability context (tests; the server uses [`Engine::submit_checked`]). A request that does not fit even
    /// alone ends with `Event::Error`, after its wait for memory if it may wait ([`Inbox::with_patience`]).
    pub fn submit(&self, r: Request) -> UnboundedReceiver<Event> {
        self.submit_job(r, None, None, None)
    }

    fn submit_job(
        &self,
        req: Request,
        ctx: Option<Ctx>,
        reply: Option<AdmissionSender>,
        image: Option<ImageRows>,
    ) -> UnboundedReceiver<Event> {
        let (events, rx) = unbounded_channel();
        let dead = lock(&self.inner.dead);
        if let Some(why) = dead.as_ref() {
            drop(image);
            let _ = events.send(stopped(req.id, why));
        } else {
            let job = Job {
                req,
                events,
                ctx,
                queued: Instant::now(),
                reply,
                plan: None,
                short: None,
                waited: Duration::ZERO,
                requeued: None,
                image,
            };
            if let Err(mpsc::SendError(Cmd::Submit(job))) =
                self.inner.tx.send(Cmd::Submit(Box::new(job)))
            {
                job.stopped("engine thread gone");
            }
        }
        rx
    }

    async fn checked_job(&self, r: Request, ctx: Ctx, image: Option<ImageRows>) -> Submission {
        let (tx, rx) = oneshot::channel();
        let events = self.submit_job(r, Some(ctx), Some(tx), image);
        // Invalid requests and a stopped engine report their error on the normal event stream.
        let (decision, max_prompt_tokens) = rx.await.unwrap_or((Ok(()), None));
        Submission {
            events: decision.map(|()| events),
            max_prompt_tokens,
        }
    }

    pub fn cancel(&self, id: u64) {
        let _ = self.inner.tx.send(Cmd::Cancel(id));
    }
}

impl Engine for EngineHandle {
    fn submit_checked(&self, r: Request, ctx: Ctx) -> CheckedSubmit<'_> {
        Box::pin(self.checked_job(r, ctx, None))
    }

    fn submit_image_checked(
        &self,
        r: Request,
        images: ImageRequest,
        ctx: Ctx,
    ) -> CheckedSubmit<'_> {
        Box::pin(async move {
            let Some(permit) = ImagePermit::new(&self.inner.images, images.heap_bytes()) else {
                drop(images);
                return submission_error(r.id, "live projected image byte budget exceeded");
            };
            let image = ImageRows {
                request: images,
                _permit: Some(permit),
            };
            self.checked_job(r, ctx, Some(image)).await
        })
    }

    fn max_prompt_tokens(&self) -> Option<u32> {
        Some(prompt_limit(&self.inner.memory.as_sampled()))
    }

    fn cancel(&self, id: u64) {
        EngineHandle::cancel(self, id)
    }
}

/// Why rank 0 refuses to run `r`, if it does.
fn check(r: &Request) -> std::result::Result<(), String> {
    if r.prompt.is_empty() {
        return Err("empty prompt".to_string());
    }
    sampling::validate(&r.params)
}

fn image_ctx_len(prompt: &[u32]) -> Result<u32> {
    let n = prompt.len().checked_sub(1).context("empty image prompt")?;
    u32::try_from(n).context("image context length does not fit in u32")
}

/// Whether `layout` (an image request's whole layout) fits `prompt`: the context bounds agree, and the image
/// placeholder is exactly at the spans' positions. Spans may sit anywhere in the context.
fn check_image_layout(
    prompt: &[u32],
    layout: &ImageLayout,
    image_token: Option<u32>,
) -> Result<()> {
    let image_token = image_token.context("model does not support image requests")?;
    let ctx = image_ctx_len(prompt)?;
    ensure!(
        layout.ctx_len() == ctx,
        "image layout context length {} differs from prompt context length {ctx}",
        layout.ctx_len()
    );
    let mut spans = layout.spans().iter().peekable();
    for (i, &token) in prompt.iter().enumerate() {
        while spans.peek().is_some_and(|s| i >= s.end().unwrap() as usize) {
            spans.next();
        }
        let covered = spans.peek().is_some_and(|s| i >= s.start as usize);
        ensure!(
            (token == image_token) == covered,
            "image placeholder and span coverage differ at prompt position {i}"
        );
    }
    Ok(())
}

// ---- The set of running sequences and the tick executor, the same on both ranks ----

/// The guards a sequence's tick runs under.
struct Entered {
    // Declared first: the span is exited before the request context is restored.
    _span: EnteredSpan,
    _ctx: Option<Current>,
}

/// What differs between the ranks for one sequence.
trait SeqSide {
    /// Makes the sequence current for its tick: its `engine` span entered (rank 0: its request context too).
    fn enter(&self) -> Entered;
    /// Rank 0 alone reports alternatives to the client.
    fn wants_top(&self) -> bool {
        false
    }
    /// Token `step` was reported.
    fn token(
        &mut self,
        trace: TickTrace<'_>,
        step: u32,
        token: u32,
        logprob: Option<f32>,
        top: Vec<(u32, f32)>,
    ) {
        let _ = (trace, step, token, logprob, top);
    }
    /// Before each decode tick of the sequence with the unit's rows (1 alone, the group's size in a batched step
    /// or cycle), and once more with 0 when a cancel ends its decode.
    fn decode_tick(&mut self, rows: u32) {
        let _ = rows;
    }
    /// A prefill call computed `rows` prompt rows of the sequence (a slice, a replay, its tail in a batched pass).
    fn computed(&mut self, rows: u32) {
        let _ = rows;
    }
    /// The decode is speculative (DSpark).
    fn spec_started(&mut self) {}
    /// The decode ended; `span` is its `decode` span, open until this returns.
    fn decoded(&mut self, span: &Span) {
        let _ = span;
    }
    /// The sequence ended (its cache insert done and dropped) with `done`; `image`: the rows of an image request whose prefill had
    /// not ended.
    fn ended(self, trace: TickTrace<'_>, done: Event, image: Option<ImageRows>);
}

/// A sequence's place in its life.
enum Phase<M: StepModel> {
    /// Its context is not all in its cache yet.
    Prefill,
    /// Prefilled; its first decode tick decides plain or speculative.
    Start,
    /// Plain decode: the pick of step `step`, built and not read yet; the request's sampler stream when sampled.
    Plain {
        rng: Option<Box<ChaCha20Rng>>,
        pick: M::Pick,
        step: u32,
    },
    /// Speculative decode: the cycle driver's state.
    Spec { spec: M::Spec },
}

/// What a decode tick left of a sequence.
enum Step<M: StepModel> {
    Next(Phase<M>),
    End(FinishReason),
}

/// How a sequence decoded, for its end line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// It never decoded.
    None,
    Plain,
    Spec,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Mode::None => "none",
            Mode::Plain => "plain",
            Mode::Spec => "dspark",
        }
    }
}

/// What a sequence reported so far.
#[derive(Default)]
struct Reported {
    /// Tokens reported.
    n: u32,
    digest: TokenDigest,
}

/// Local state and projected rows for a tick's admission, moved into the sequence on apply.
struct Admitting<S> {
    side: S,
    image: Option<ImageRows>,
}

/// One running sequence (both ranks alike, but for `side`).
struct Seq<M: StepModel, S> {
    req: Request,
    _request_span: Option<SignpostSpan>,
    /// Rank 0's prefix-cache plan.
    plan: u32,
    /// The target it started under (its spans' label).
    watts: Option<u16>,
    /// None until its first tick.
    cache: Option<M::Cache>,
    /// Context tokens in its cache (restored and prefilled).
    have: usize,
    /// Context tokens restored from the prefix cache.
    cached: u32,
    /// [`StepModel::hit_origin`] of that hit.
    origin: Option<u32>,
    phase: Phase<M>,
    reported: Reported,
    /// Work ticks it ran (prefill and decode).
    ticks: u32,
    /// When its first prefill slice started.
    prefill_start: Option<Instant>,
    /// Its `decode` span, from its first decode tick.
    decode_span: Option<Span>,
    mode: Mode,
    /// Batched plain steps it was a row of, and the largest batch.
    batched: u32,
    max_b: usize,
    /// DSpark cycles it ran (alone or in a batched cycle).
    cycles: u32,
    /// Batched DSpark cycles it was a row of, and the largest of them.
    spec_batched: u32,
    max_spec_b: usize,
    /// An image request (its admit carried a layout).
    image: bool,
    /// An image request's whole layout (empty for text): its prefix keys, for the whole request.
    images: Vec<ImageSpan>,
    /// An image request's layout and the rows it was sent with, until its prefill ends.
    image_rows: Option<ImageRows>,
    side: S,
}

impl<M: StepModel, S> Seq<M, S> {
    fn new(a: &Admit, local: Admitting<S>, trace: TickTrace<'_>) -> Self {
        Seq {
            req: a.request.clone(),
            _request_span: trace.signpost(
                "serve_request",
                Some(a.request.id),
                a.request.prompt.len() as u64,
            ),
            plan: a.plan.tokens,
            watts: a.throttle.watts,
            cache: None,
            have: 0,
            cached: 0,
            origin: None,
            phase: Phase::Prefill,
            reported: Reported::default(),
            ticks: 0,
            prefill_start: None,
            decode_span: None,
            mode: Mode::None,
            batched: 0,
            max_b: 0,
            cycles: 0,
            spec_batched: 0,
            max_spec_b: 0,
            image: a.images.is_some(),
            images: a.images.clone().unwrap_or_default(),
            image_rows: local.image,
            side: local.side,
        }
    }

    /// The context: the prompt without its last token.
    fn ctx_len(&self) -> usize {
        self.req.prompt.len() - 1
    }

    fn code(&self) -> PhaseCode {
        match self.phase {
            Phase::Prefill => PhaseCode::Prefill,
            Phase::Start => PhaseCode::Start,
            Phase::Plain { .. } => PhaseCode::Plain,
            Phase::Spec { .. } => PhaseCode::Spec,
        }
    }

    fn fill(&self) -> Fill {
        Fill {
            image: self.image,
            started: self.cache.is_some(),
            plan: self.plan,
            have: self.have,
            ctx: self.ctx_len(),
            origin: self.origin,
        }
    }
}

/// The running sequences in admission order and the last tick run.
struct Set<M: StepModel, S> {
    seqs: Vec<Seq<M, S>>,
    t: u64,
    /// The sequences tick `t` ended, in order: their ids and final token digests, for the next tick's digest.
    ended: Vec<(u64, u64)>,
}

impl<M: StepModel, S> Set<M, S> {
    fn new() -> Self {
        Set {
            seqs: Vec::new(),
            t: 0,
            ended: Vec::new(),
        }
    }

    /// The [`SetDigest`] after tick `t`: the running sequences, then the ones tick `t` ended.
    fn digest(&self) -> u64 {
        let running = self.seqs.iter().fold(SetDigest::new(self.t), |d, s| {
            d.seq(s.req.id, s.code(), s.have as u64, s.ticks, s.reported.n)
                .tokens(s.reported.digest.get())
        });
        self.ended
            .iter()
            .fold(running, |d, &(id, tokens)| d.ended(id, tokens))
            .finish()
    }

    fn index(&self, id: u64) -> Result<usize> {
        self.seqs
            .iter()
            .position(|s| s.req.id == id)
            .with_context(|| format!("request {id} is not running"))
    }
}

/// The largest plain, speculative and prefill groups the model accepts.
#[derive(Clone, Copy)]
struct ModelLimits {
    decode: usize,
    spec: usize,
    prefill: usize,
    image_token: Option<u32>,
}

impl ModelLimits {
    fn of(model: &impl StepModel) -> Self {
        Self {
            decode: model.max_batch().max(1),
            spec: model.max_spec_batch().max(1),
            prefill: model.max_prefill_batch().max(1),
            image_token: model.image_token_id(),
        }
    }
}

/// Whether `tick` follows from `set` (docs/design.md section 4, "Engine determinism"). Rank 1 checks every tick it
/// gets; rank 0 checks every tick its scheduler makes, before sending it.
fn check_tick<M: StepModel, S>(
    set: &Set<M, S>,
    tick: &Tick,
    chunk: usize,
    limits: ModelLimits,
    trace: TickTrace<'_>,
) -> Result<()> {
    let check = trace.start();
    let result = check_tick_inner(set, tick, chunk, limits, trace)
        .with_context(|| format!("desync at tick {}", tick.t));
    check.end("serve_tick_check", 0, 0);
    result
}

fn check_tick_inner<M: StepModel, S>(
    set: &Set<M, S>,
    tick: &Tick,
    chunk: usize,
    ModelLimits {
        decode: max_batch,
        spec: max_spec,
        prefill: max_prefill,
        image_token,
    }: ModelLimits,
    trace: TickTrace<'_>,
) -> Result<()> {
    ensure!(
        tick.t == set.t + 1,
        "tick {} follows tick {}",
        tick.t,
        set.t
    );
    let digest = trace.start();
    let own = set.digest();
    digest.end("serve_digest_check", 0, 0);
    ensure!(
        tick.digest == own,
        "the set digests differ (rank 0 {:016x}, this rank {own:016x}): the ranks ended or advanced different \
         sequences",
        tick.digest
    );
    let mut ids: Vec<u64> = set.seqs.iter().map(|s| s.req.id).collect();
    for a in &tick.admit {
        let id = a.request.id;
        ensure!(!ids.contains(&id), "request {id} admitted while running");
        ensure!(
            !a.request.prompt.is_empty(),
            "request {id} admitted with an empty prompt"
        );
        ensure!(
            (a.plan.tokens as usize) < a.request.prompt.len(),
            "request {id}: prefix plan of {} > {} tokens",
            a.plan.tokens,
            a.request.prompt.len() - 1
        );
        ensure!(
            a.image_bytes.is_none() || a.images.is_some(),
            "request {id} announces an image frame without an image layout"
        );
        if let Some(spans) = &a.images {
            ensure!(
                image_token.is_some(),
                "model does not support image requests"
            );
            check(&a.request).map_err(anyhow::Error::msg)?;
            let layout = ImageLayout::new(image_ctx_len(&a.request.prompt)?, spans.clone())
                .with_context(|| format!("image request {id}"))?;
            check_image_layout(&a.request.prompt, &layout, image_token)
                .with_context(|| format!("image request {id}"))?;
            if let Some(bytes) = a.image_bytes {
                ensure!(
                    bytes > 0
                        && bytes <= MAX_LIVE_IMAGE_BYTES
                        && bytes.is_multiple_of(ROW_BYTES as u64)
                        && bytes <= layout.payload_bytes(),
                    "image request {id} advertises invalid payload size {bytes}"
                );
            }
        }
        ids.push(id);
    }
    let mut cancelled: Vec<u64> = Vec::new();
    for &id in &tick.cancel {
        ensure!(
            ids.contains(&id) && !cancelled.contains(&id),
            "cancel of request {id}, which is not running"
        );
        cancelled.push(id);
    }
    // A live sequence's phase and prefill progress.
    let state = |id: u64| -> Result<(PhaseCode, Fill)> {
        ensure!(!cancelled.contains(&id), "work for request {id}, cancelled");
        if let Some(s) = set.seqs.iter().find(|s| s.req.id == id) {
            return Ok((s.code(), s.fill()));
        }
        let a = tick
            .admit
            .iter()
            .find(|a| a.request.id == id)
            .with_context(|| format!("work for request {id}, which is not running"))?;
        let fill = Fill {
            image: a.images.is_some(),
            started: false,
            plan: a.plan.tokens,
            have: 0,
            ctx: a.request.prompt.len() - 1,
            origin: None,
        };
        Ok((PhaseCode::Prefill, fill))
    };
    match &tick.work {
        Work::Idle => {}
        &Work::Prefill { id, tokens, origin } => {
            let (code, f) = state(id)?;
            ensure!(
                code == PhaseCode::Prefill,
                "prefill of request {id} in phase {code:?}"
            );
            ensure!(
                origin == f.origin,
                "the slice of request {id} counts its chunks from {origin:?}, this rank's hit says {:?}",
                f.origin
            );
            let tokens = tokens as usize;
            ensure!(
                !f.image || tokens <= chunk,
                "a slice of image request {id} has {tokens} tokens, more than one chunk of {chunk}"
            );
            if !f.started && f.plan > 0 {
                ensure!(
                    tokens == 0,
                    "the first slice of request {id} has {tokens} tokens before its restore"
                );
            } else {
                let end = f.have + tokens;
                ensure!(
                    end <= f.ctx,
                    "the slice of request {id} ends at {end}, past its context of {}",
                    f.ctx
                );
                ensure!(
                    tokens > 0 || (!f.started && end == f.ctx),
                    "an empty slice of request {id}"
                );
                ensure!(
                    (end - origin.unwrap_or(0) as usize).is_multiple_of(chunk) || end == f.ctx,
                    "the slice of request {id} ends at {end}, off the grid of {chunk} from {}",
                    origin.unwrap_or(0)
                );
            }
        }
        Work::PrefillBatch { ids } => {
            ensure!(
                (2..=max_prefill).contains(&ids.len()),
                "a batched prefill of {} requests, allowed 2..={max_prefill}",
                ids.len()
            );
            ensure!(
                tick.throttle.watts.is_none(),
                "a batched prefill under throttle"
            );
            let mut left = chunk;
            for (i, &id) in ids.iter().enumerate() {
                ensure!(
                    !ids[..i].contains(&id),
                    "request {id} twice in a batched prefill"
                );
                let (code, f) = state(id)?;
                ensure!(
                    code == PhaseCode::Prefill,
                    "batched prefill of request {id} in phase {code:?}"
                );
                let rows = sched::batch_rows(&f, chunk).with_context(|| {
                    format!("batched prefill of request {id}: not a nonempty grid-aligned tail without a prefix plan")
                })?;
                left = left
                    .checked_sub(rows)
                    .context("batched prefill exceeds the chunk row limit")?;
            }
        }
        Work::Decode { ids } => {
            ensure!(!ids.is_empty(), "a decode of no request");
            ensure!(
                ids.len() <= max_batch,
                "a decode of {} requests, more than the model's batch of {max_batch}",
                ids.len()
            );
            for (i, &id) in ids.iter().enumerate() {
                ensure!(!ids[..i].contains(&id), "request {id} twice in a decode");
                let (code, f) = state(id)?;
                ensure!(
                    !f.image || ids.len() == 1,
                    "image request {id} in a decode batch"
                );
                ensure!(
                    code != PhaseCode::Prefill,
                    "decode of request {id} before its prefill ended"
                );
                ensure!(
                    ids.len() == 1 || code == PhaseCode::Plain,
                    "batched decode of request {id} in phase {code:?}"
                );
            }
        }
        Work::Spec { ids } => {
            ensure!(
                (2..=max_spec).contains(&ids.len()),
                "a batched DSpark cycle of {} requests, allowed 2..={max_spec}",
                ids.len()
            );
            for (i, &id) in ids.iter().enumerate() {
                ensure!(
                    !ids[..i].contains(&id),
                    "request {id} twice in a batched DSpark cycle"
                );
                let (code, f) = state(id)?;
                ensure!(!f.image, "image request {id} in a batched DSpark cycle");
                ensure!(
                    matches!(code, PhaseCode::Spec | PhaseCode::Start),
                    "batched DSpark cycle of request {id} in phase {code:?}"
                );
            }
        }
    }
    Ok(())
}

/// Runs `tick` on this rank (it passed [`check_tick`]): admits its requests (with this rank's `sides`, in order),
/// ends its cancels, rests its gap, then runs its work; a prefill slice under `pace`. Publishes the KV gauge.
fn apply_tick<M: StepModel, P: PrefixCache<M::Cache>, S: SeqSide>(
    model: &mut M,
    prefix: &mut P,
    set: &mut Set<M, S>,
    tick: &Tick,
    sides: Vec<Admitting<S>>,
    pace: Option<PrefillPace>,
    trace: TickTrace<'_>,
) -> Result<()> {
    ensure!(
        sides.len() == tick.admit.len(),
        "tick admission state count mismatch"
    );
    ensure!(
        tick.admit.iter().zip(&sides).all(|(a, local)| {
            a.image_bytes == local.image.as_ref().and_then(ImageRows::frame_bytes)
                && a.images.as_deref()
                    == local
                        .image
                        .as_ref()
                        .map(|image| image.request.layout().spans())
        }),
        "tick admission image mismatch"
    );
    let (name, n, request) = match &tick.work {
        Work::Idle => ("serve_apply_idle", 0, None),
        &Work::Prefill { id, tokens, .. } => ("serve_apply_prefill", tokens.into(), Some(id)),
        Work::PrefillBatch { ids } => ("serve_apply_prefill_batch", ids.len() as u64, None),
        Work::Decode { ids } => (
            "serve_apply_decode",
            ids.len() as u64,
            ids.first().copied().filter(|_| ids.len() == 1),
        ),
        Work::Spec { ids } => ("serve_apply_spec", ids.len() as u64, None),
    };
    let apply = trace.phase(name, request, n);
    if tick.cache_limit != 0 {
        model.set_cache_limit(tick.cache_limit);
    }
    set.t = tick.t;
    set.ended.clear();
    for (a, side) in tick.admit.iter().zip(sides) {
        set.seqs.push(Seq::new(a, side, trace));
    }
    let mut gauge = false;
    for &id in &tick.cancel {
        let i = set.index(id)?;
        tracing::debug!(id, t = tick.t, "cancel");
        let seq = &set.seqs[i];
        if seq.cache.is_some() && seq.have < seq.ctx_len() {
            // ended between its prefill slices: what its last slice read ahead for the next one goes unused
            model.drop_prefill_carry();
        }
        end_seq(prefix, set, i, FinishReason::Cancelled, trace)?;
        gauge = true;
    }
    if tick.gap_us > 0 {
        let pace = trace.start();
        model.sync()?;
        model.rest(Duration::from_micros(u64::from(tick.gap_us)));
        pace.end("serve_pace", 0, tick.gap_us.into());
    }
    match &tick.work {
        Work::Idle => model.drop_prefill_carry(),
        &Work::Prefill { id, tokens, .. } => {
            let i = set.index(id)?;
            prefill_tick(model, prefix, &mut set.seqs[i], tokens, pace, trace)?;
            gauge = true;
        }
        Work::PrefillBatch { ids } => {
            prefill_batch_tick(model, prefix, set, ids, trace)?;
            gauge = true;
        }
        Work::Decode { ids } if ids.len() == 1 => {
            let i = set.index(ids[0])?;
            if let Some(reason) = decode_tick(model, &mut set.seqs[i], trace)? {
                end_seq(prefix, set, i, reason, trace)?;
                gauge = true;
            }
        }
        Work::Decode { ids } => {
            for (id, reason) in batch_tick(model, set, ids, trace)? {
                end_seq(prefix, set, set.index(id)?, reason, trace)?;
                gauge = true;
            }
        }
        Work::Spec { ids } => {
            for (id, reason) in spec_batch_tick(model, set, ids, trace)? {
                end_seq(prefix, set, set.index(id)?, reason, trace)?;
                gauge = true;
            }
        }
    }
    if gauge {
        let bytes = set
            .seqs
            .iter()
            .filter_map(|s| s.cache.as_ref())
            .map(|c| model.cache_bytes(c))
            .sum();
        leo_obs::resources::set_kv_bytes(bytes);
    }
    apply.end(n, tick.gap_us.into());
    Ok(())
}

/// Ends sequence `i` of `set` with `reason`: closes its decode, offers its cache to the prefix cache with the context
/// it holds, drops it, then tells its side.
fn end_seq<M: StepModel, P: PrefixCache<M::Cache>, S: SeqSide>(
    prefix: &mut P,
    set: &mut Set<M, S>,
    i: usize,
    reason: FinishReason,
    trace: TickTrace<'_>,
) -> Result<()> {
    let seq = &mut set.seqs[i];
    set.ended.push((seq.req.id, seq.reported.digest.get()));
    {
        let _entered = seq.side.enter();
        if let Some(span) = seq.decode_span.take() {
            if reason == FinishReason::Cancelled {
                // A tick boundary: the last cycle (or step) is complete.
                seq.side.decode_tick(0);
            }
            span.record("tokens", seq.reported.n);
            seq.side.decoded(&span);
        }
        if let Some(cache) = &seq.cache {
            let ctx = &seq.req.prompt[..seq.have];
            // The spans the cached context reaches (a request that ended mid-prefill may cut the last one).
            let images = &seq.images[..seq
                .images
                .partition_point(|s| (s.start as usize) < ctx.len())];
            tracing::info_span!("prefix.insert")
                .in_scope(|| prefix.insert(seq.req.id, ctx, images, cache))?;
        }
    }
    tracing::info!(
        id = seq.req.id,
        tokens = seq.reported.n,
        digest = %format_args!("{:016x}", seq.reported.digest.get()),
        mode = seq.mode.label(),
        batched_steps = seq.batched,
        max_b = seq.max_b,
        cycles = seq.cycles,
        batched_cycles = seq.spec_batched,
        max_spec_b = seq.max_spec_b,
        reason = ?reason,
        "sequence ended"
    );
    let Seq {
        req,
        cache,
        phase,
        reported,
        cached,
        image_rows,
        side,
        ..
    } = set.seqs.remove(i);
    drop((phase, cache));
    side.ended(
        trace,
        Event::Done {
            id: req.id,
            reason,
            prompt_tokens: req.prompt.len() as u32,
            completion_tokens: reported.n,
            cached_tokens: cached,
        },
        image_rows,
    );
    Ok(())
}

/// Create the prefill cache on the first tick, restoring the planned prefix if available.
fn open_prefill_cache<M: StepModel, P: PrefixCache<M::Cache>, S>(
    model: &mut M,
    prefix: &mut P,
    seq: &mut Seq<M, S>,
    id: u64,
    n: usize,
    trace: TickTrace<'_>,
) -> Result<()> {
    if seq.cache.is_none() {
        let restore = trace.start();
        let ctx = &seq.req.prompt[..n];
        let (cache, have) = match prefix.restore(id, ctx, &seq.images, seq.plan)? {
            Some(hit) => {
                ensure!(
                    hit.tokens <= seq.plan as usize,
                    "prefix hit of {} > planned {} tokens",
                    hit.tokens,
                    seq.plan
                );
                (hit.cache, hit.tokens)
            }
            None => (model.new_cache()?, 0),
        };
        seq.cache = Some(cache);
        seq.have = have;
        seq.cached = have as u32;
        let origin = model.hit_origin(have, n, seq.image);
        ensure!(
            origin.is_none_or(|o| o == have),
            "request {id}: a hit of {have} tokens counts its chunks from {origin:?}"
        );
        seq.origin = origin.map(|o| o as u32);
        restore.end_request("serve_cache_restore", have as u64, 0, Some(id));
    }
    Ok(())
}

/// One prefill slice of `seq`, `tokens` long; on its first tick its cache is created first (restore or new).
fn prefill_tick<M: StepModel, P: PrefixCache<M::Cache>, S: SeqSide>(
    model: &mut M,
    prefix: &mut P,
    seq: &mut Seq<M, S>,
    tokens: u32,
    pace: Option<PrefillPace>,
    trace: TickTrace<'_>,
) -> Result<()> {
    let _entered = seq.side.enter();
    seq.ticks += 1;
    let (id, n) = (seq.req.id, seq.ctx_len());
    open_prefill_cache(model, prefix, seq, id, n, trace)?;
    let Some(cache) = seq.cache.as_mut() else {
        unreachable!("created above")
    };
    let cached = seq.cached as usize;
    let replay = cached.min(model.prefix_replay_tokens());
    let replay_only = tokens == 0 && seq.cached > 0 && seq.have == n;
    if tokens > 0 || replay_only {
        let (start, end) = (seq.have, seq.have + tokens as usize);
        ensure!(end <= n, "request {id}: slice to {end} past {n} tokens");
        let first_hit_slice = cached > 0 && start == cached;
        let computed_start = if first_hit_slice {
            start - replay
        } else {
            start
        };
        let rows = end - computed_start;
        let _span = tracing::info_span!(
            "prefill",
            ctx_start = computed_start,
            rows,
            throttle = %leo_obs::throttle_label(seq.watts)
        )
        .entered();
        seq.prefill_start.get_or_insert_with(Instant::now);
        let image = if seq.image {
            let image = seq.image_rows.as_ref().with_context(|| {
                format!("request {id}: image rows released before its prefill ended")
            })?;
            // The leader cancels a restore below the floor before any slice runs (`reprice_restore`); a
            // symmetric check on both ranks, never a silent text fallback.
            let floor = image.request.row_floor(model.image_row_lookback());
            ensure!(
                cached >= floor,
                "request {id}: a prefix hit of {cached} tokens does not reach its image row floor of {floor}"
            );
            Some(image.request.rows())
        } else {
            None
        };
        let paced = pace.is_some();
        model.set_pace(pace);
        let next_end = n.min(end.saturating_add(2 * model.chunk_tokens()));
        model.set_prefill_next((end < n).then(|| &seq.req.prompt[end..next_end]));
        let prefill = trace.phase("serve_prefill_slice", Some(id), rows as u64);
        let done = if let Some(rows) = image {
            model.prefill_image(&seq.req.prompt[start..end], &seq.images, rows, cache)
        } else if replay_only {
            model.replay_only(cache)
        } else if let Some(origin) = seq.origin {
            model.prefill_hit(&seq.req.prompt[start..end], origin as usize, cache)
        } else {
            model.prefill(&seq.req.prompt[start..end], cache)
        };
        prefill.end(rows as u64, computed_start as u64);
        if paced {
            model.set_pace(None);
        }
        done?;
        if end == n {
            drop(seq.image_rows.take());
        }
        seq.side.computed(rows as u32);
        seq.have = end;
    }
    if seq.have == n {
        if let Some(t0) = seq.prefill_start {
            let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
            leo_obs::request::with_current(|r| r.prefill_ms = prefill_ms);
        }
        let computed = (seq.req.prompt.len() - cached + replay) as u32;
        leo_obs::request::with_current(|r| r.computed_tokens = computed);
        seq.phase = Phase::Start;
    }
    Ok(())
}

/// One pass of cold, whole tails. Cache creation still records plan-0 misses for each request, but the pass
/// crosses no block boundaries. Its members all start decoding on later ticks, just as after their last slice.
fn prefill_batch_tick<M: StepModel, P: PrefixCache<M::Cache>, S: SeqSide>(
    model: &mut M,
    prefix: &mut P,
    set: &mut Set<M, S>,
    ids: &[u64],
    trace: TickTrace<'_>,
) -> Result<()> {
    let mut seqs = members_of(set, ids)?;
    for seq in &mut seqs {
        let _entered = seq.side.enter();
        seq.ticks += 1;
        let (id, n) = (seq.req.id, seq.ctx_len());
        open_prefill_cache(model, prefix, seq, id, n, trace)?;
    }
    let mut slices = Vec::with_capacity(seqs.len());
    let mut parts = Vec::with_capacity(seqs.len());
    let mut total_rows = 0;
    for seq in &mut seqs {
        let _entered = seq.side.enter();
        let end = seq.ctx_len();
        let start = seq.have;
        let rows = end - start;
        let span = tracing::info_span!(
            "prefill",
            ctx_start = start,
            rows,
            batch = ids.len(),
            throttle = %leo_obs::throttle_label(seq.watts)
        );
        seq.prefill_start.get_or_insert_with(Instant::now);
        let slice = trace.phase("serve_prefill_slice", Some(seq.req.id), rows as u64);
        slices.push((span, slice, start, rows));
        let cache = seq
            .cache
            .as_mut()
            .context("batched prefill cache was not created")?;
        parts.push(PrefillRow {
            tokens: &seq.req.prompt[start..end],
            cache,
        });
        total_rows += rows;
    }
    let pass = trace.phase("serve_prefill_batch", None, total_rows as u64);
    let done = model.prefill_batch(&mut parts);
    pass.end(ids.len() as u64, total_rows as u64);
    done?;
    for (seq, (span, slice, start, rows)) in seqs.into_iter().zip(slices) {
        let _entered = seq.side.enter();
        let _span = span.enter();
        slice.end(rows as u64, start as u64);
        seq.side.computed(rows as u32);
        seq.have = seq.ctx_len();
        let prefill_ms = seq
            .prefill_start
            .expect("began the batch")
            .elapsed()
            .as_secs_f64()
            * 1e3;
        let computed = seq.req.prompt.len() as u32;
        leo_obs::request::with_current(|r| {
            r.prefill_ms = prefill_ms;
            r.computed_tokens = computed;
        });
        seq.phase = Phase::Start;
    }
    Ok(())
}

/// One decode tick of `seq` alone: a plain step or a DSpark cycle; Some when it ended the
/// sequence.
fn decode_tick<M: StepModel, S: SeqSide>(
    model: &mut M,
    seq: &mut Seq<M, S>,
    trace: TickTrace<'_>,
) -> Result<Option<FinishReason>> {
    let _entered = seq.side.enter();
    seq.ticks += 1;
    seq.side.decode_tick(1);
    let watts = seq.watts;
    let span = seq
        .decode_span
        .get_or_insert_with(|| obs::decode_span(&leo_obs::throttle_label(watts)))
        .clone();
    let _in_decode = span.enter();
    let Seq {
        req,
        cache,
        phase,
        reported,
        side,
        mode,
        cycles,
        image,
        ..
    } = seq;
    let cache = cache.as_mut().context("decode before the prefill")?;
    let p = &req.params;
    let step = match std::mem::replace(phase, Phase::Start) {
        Phase::Start => {
            let input = *req.prompt.last().context("empty prompt")?;
            model.set_request(req.id);
            let spec = if *image {
                None
            } else {
                model.spec_start(input, cache, p)?
            };
            match spec {
                Some(spec) => {
                    *mode = Mode::Spec;
                    side.spec_started();
                    *cycles += 1;
                    spec_cycle(model, p, side, reported, spec, cache, trace)?
                }
                None => {
                    *mode = Mode::Plain;
                    plain_start(model, p, side, reported, input, cache, trace)?
                }
            }
        }
        Phase::Plain { rng, pick, step } => {
            plain_step(model, p, side, reported, (rng, pick, step), cache, trace)?
        }
        Phase::Spec { spec } => {
            *cycles += 1;
            spec_cycle(model, p, side, reported, spec, cache, trace)?
        }
        Phase::Prefill => bail!("request {}: decode before its prefill ended", req.id),
    };
    Ok(match step {
        Step::Next(next) => {
            *phase = next;
            None
        }
        Step::End(reason) => Some(reason),
    })
}

/// The first plain step of a sequence the model decodes plainly: decodes `input` (the last prompt token), queues the
/// pick of step 0 (the request's sampler stream when sampled), then [`plain_step`].
fn plain_start<M: StepModel>(
    model: &mut M,
    p: &SamplingParams,
    side: &mut impl SeqSide,
    reported: &mut Reported,
    input: u32,
    cache: &mut M::Cache,
    trace: TickTrace<'_>,
) -> Result<Step<M>> {
    let mut rng = (p.temperature > 0.0).then(|| Box::new(sampling::rng(p.seed)));
    let build = trace.start();
    let logits = model.decode(input, cache)?;
    build.end("serve_decode_build", 1, 0);
    let submit = trace.start();
    let pick = pick_of(model, p, &mut rng, &logits, top_count(p, side))?;
    submit.end("serve_decode_pick_queue", 1, 0);
    plain_step(model, p, side, reported, (rng, pick, 0), cache, trace)
}

/// One member of a batched step.
struct Member<M: StepModel> {
    rng: Option<Box<ChaCha20Rng>>,
    /// Its pending pick of step `step`, read and judged after the batch.
    pick: M::Pick,
    step: u32,
    /// It has a row (step `step + 1`, built from the pick) unless `max_tokens` rules it out.
    row: bool,
    /// Its cache's snapshot from before its row, restored if its pending token ends it.
    kept: Option<M::Cache>,
}

/// The members of the group `ids`, in this order.
fn members_of<'s, M: StepModel, S>(
    set: &'s mut Set<M, S>,
    ids: &[u64],
) -> Result<Vec<&'s mut Seq<M, S>>> {
    let mut slots: Vec<Option<&mut Seq<M, S>>> = ids.iter().map(|_| None).collect();
    for s in set.seqs.iter_mut() {
        if let Some(k) = ids.iter().position(|&id| id == s.req.id) {
            slots[k] = Some(s);
        }
    }
    slots
        .into_iter()
        .zip(ids)
        .map(|(s, id)| s.with_context(|| format!("request {id} is not running")))
        .collect()
}

/// One batched plain step of the group `ids` (two or more plain sequences, in this order). Each member gets a row:
/// step `s + 1` from its pending pick (none when `max_tokens` rules it out). One
/// [`StepModel::decode_batch`] call runs the rows; then each member's pending token is read and judged in `ids` order,
/// as [`plain_step`] does. Returns the members it ended, in `ids` order.
fn batch_tick<M: StepModel, S: SeqSide>(
    model: &mut M,
    set: &mut Set<M, S>,
    ids: &[u64],
    trace: TickTrace<'_>,
) -> Result<Vec<(u64, FinishReason)>> {
    let prepare = trace.start();
    let mut seqs = members_of(set, ids)?;
    // Each member's tick, and its pending pick.
    let mut members: Vec<Member<M>> = Vec::with_capacity(seqs.len());
    for seq in seqs.iter_mut() {
        let _entered = seq.side.enter();
        seq.ticks += 1;
        seq.side.decode_tick(ids.len() as u32);
        let Phase::Plain { rng, pick, step } = std::mem::replace(&mut seq.phase, Phase::Start)
        else {
            bail!(
                "request {}: a batched plain step outside its plain decode",
                seq.req.id
            );
        };
        members.push(Member {
            rng,
            pick,
            step,
            row: step + 1 < seq.req.params.max_tokens,
            kept: None,
        });
    }
    // The rows: snapshots of the members' caches, and each row's pick (its uniform drawn now).
    let mut picks = Vec::with_capacity(members.len());
    for (seq, m) in seqs.iter_mut().zip(&mut members) {
        if !m.row {
            continue;
        }
        let cache = seq.cache.as_mut().context("decode before the prefill")?;
        let snapshot = trace.start();
        m.kept = Some(cache.clone());
        snapshot.end_request("serve_cache_snapshot", 1, 0, Some(seq.req.id));
        let p = &seq.req.params;
        picks.push(match &mut m.rng {
            Some(rng) => RowPick::Sampled {
                temperature: p.temperature,
                top_p: p.top_p,
                u: sampling::uniform(rng),
            },
            None => RowPick::Greedy,
        });
    }
    let rows = picks.len();
    prepare.end("serve_batch_prepare", rows as u64, ids.len() as u64);
    let mut next = if rows == 0 {
        Vec::new()
    } else {
        let mut inputs = Vec::with_capacity(rows);
        let mut tops = None;
        let mut caches = Vec::with_capacity(rows);
        for (seq, m) in seqs.iter_mut().zip(&members) {
            if !m.row {
                continue;
            }
            let k = top_count(&seq.req.params, &seq.side);
            if k >= 2 {
                tops.get_or_insert_with(|| vec![0; rows])[inputs.len()] = k;
            }
            inputs.push(&m.pick);
            caches.push(seq.cache.as_mut().context("decode before the prefill")?);
        }
        let _span = tracing::info_span!("decode_batch", rows).entered();
        let model_step = trace.phase("serve_batch_model", None, rows as u64);
        let next = model.decode_batch(&inputs, &mut caches, &picks, tops.as_deref(), trace)?;
        model_step.end(rows as u64, 0);
        ensure!(
            next.len() == rows,
            "a batch of {rows} rows returned {} picks",
            next.len()
        );
        next
    }
    .into_iter();
    // Judge the pending tokens, in order.
    let judge = trace.start();
    let mut ends = Vec::new();
    for (seq, m) in seqs.into_iter().zip(members) {
        let _entered = seq.side.enter();
        let span = seq.decode_span.clone();
        let _in_decode = span.as_ref().map(Span::enter);
        if m.row {
            seq.batched += 1;
            seq.max_b = seq.max_b.max(rows);
        }
        let next_pick = if m.row { next.next() } else { None };
        let Seq {
            req,
            cache,
            phase,
            reported,
            side,
            ..
        } = seq;
        let cache = cache.as_mut().context("decode before the prefill")?;
        let step = plain_judge(
            model,
            &req.params,
            side,
            reported,
            (m.rng, m.pick, m.step),
            m.kept.zip(next_pick),
            cache,
            trace,
        )?;
        match step {
            Step::Next(p) => *phase = p,
            Step::End(reason) => ends.push((req.id, reason)),
        }
    }
    judge.end("serve_batch_judge", ids.len() as u64, rows as u64);
    Ok(ends)
}

fn top_count(p: &SamplingParams, side: &impl SeqSide) -> u16 {
    if p.top_logprobs >= 2 && side.wants_top() {
        p.top_logprobs
    } else {
        0
    }
}

/// The lazy pick of `logits`: sampled with the request's next uniform when it has a sampler stream, else greedy.
fn pick_of<M: StepModel>(
    model: &mut M,
    p: &SamplingParams,
    rng: &mut Option<Box<ChaCha20Rng>>,
    logits: &M::Logits,
    k: u16,
) -> Result<M::Pick> {
    let mut pick = match rng {
        Some(rng) => model.sample_lazy(logits, p.temperature, p.top_p, sampling::uniform(rng)),
        None => model.greedy_lazy(logits),
    }?;
    if k >= 2 {
        model.top_lazy(logits, &mut pick, k.into())?;
    }
    Ok(pick)
}

fn is_stop<M: StepModel>(model: &M, p: &SamplingParams, token: u32) -> bool {
    (!p.ignore_eos && model.eos_token_ids().contains(&token)) || p.stop_token_ids.contains(&token)
}

/// Report a non-terminal token and update the rank-symmetric state with only the original pick.
fn report(
    p: &SamplingParams,
    side: &mut impl SeqSide,
    reported: &mut Reported,
    (token, logprob): (u32, f32),
    top: Vec<(u32, f32)>,
    trace: TickTrace<'_>,
) {
    side.token(trace, reported.n, token, p.logprobs.then_some(logprob), top);
    reported.n += 1;
    reported.digest.add(token, logprob);
}

/// One plain step with the lookahead: `pending` is the sampler stream, the pending pick and its step
/// `s`. Step `s + 1` is built from the pick unless `max_tokens` rules it out, then token `s` is read and judged
/// ([`plain_judge`]).
fn plain_step<M: StepModel>(
    model: &mut M,
    p: &SamplingParams,
    side: &mut impl SeqSide,
    reported: &mut Reported,
    (mut rng, pick, step): (Option<Box<ChaCha20Rng>>, M::Pick, u32),
    cache: &mut M::Cache,
    trace: TickTrace<'_>,
) -> Result<Step<M>> {
    let ahead = if step + 1 < p.max_tokens {
        let snapshot = trace.start();
        let kept = cache.clone();
        snapshot.end("serve_cache_snapshot", 1, 0);
        let build = trace.start();
        let logits = model.decode_pick(&pick, cache)?;
        build.end("serve_decode_build", 1, 0);
        let submit = trace.start();
        let next = pick_of(model, p, &mut rng, &logits, top_count(p, side))?;
        submit.end("serve_decode_pick_queue", 1, 0);
        Some((kept, next))
    } else {
        None
    };
    plain_judge(
        model,
        p,
        side,
        reported,
        (rng, pick, step),
        ahead,
        cache,
        trace,
    )
}

/// The second half of a plain step: `ahead` is step `s + 1` built (the cache snapshot from before it and its pick),
/// if it was. Token `s` of the pending pick is read and judged; when it ends the request, `cache` is restored to the
/// snapshot.
#[expect(
    clippy::too_many_arguments,
    reason = "the optional trace is independent of decode state"
)]
fn plain_judge<M: StepModel>(
    model: &mut M,
    p: &SamplingParams,
    side: &mut impl SeqSide,
    reported: &mut Reported,
    (rng, pick, step): (Option<Box<ChaCha20Rng>>, M::Pick, u32),
    ahead: Option<(M::Cache, M::Pick)>,
    cache: &mut M::Cache,
    trace: TickTrace<'_>,
) -> Result<Step<M>> {
    let read = trace.phase("serve_pick_read", None, 1);
    let picked = model.read_pick(&pick)?;
    read.end(1, step.into());
    if is_stop(model, p, picked.0) {
        if let Some((kept, _)) = ahead {
            *cache = kept;
        }
        return Ok(Step::End(FinishReason::Stop));
    }
    let top = if top_count(p, side) >= 2 {
        model.read_top(&pick)?
    } else {
        Vec::new()
    };
    report(p, side, reported, picked, top, trace);
    let Some((kept, next_pick)) = ahead else {
        return Ok(Step::End(FinishReason::Length));
    };
    // Not kept past this tick: a snapshot alive at the sequence's next append would defeat its in-place update.
    drop(kept);
    Ok(Step::Next(Phase::Plain {
        rng,
        pick: next_pick,
        step: step + 1,
    }))
}

/// The tokens that end a request of `p` inside a DSpark cycle: its stop ids, and EOS unless `ignore_eos`.
fn ends_of<M: StepModel>(model: &M, p: &SamplingParams) -> Vec<u32> {
    let mut ends = p.stop_token_ids.clone();
    if !p.ignore_eos {
        ends.extend_from_slice(model.eos_token_ids());
    }
    ends
}

/// One DSpark cycle: at most as many tokens as `max_tokens` leaves, each judged and reported as plain
/// decode's would be.
fn spec_cycle<M: StepModel>(
    model: &mut M,
    p: &SamplingParams,
    side: &mut impl SeqSide,
    reported: &mut Reported,
    mut spec: M::Spec,
    cache: &mut M::Cache,
    trace: TickTrace<'_>,
) -> Result<Step<M>> {
    let ends = ends_of(model, p);
    let max_emit = (p.max_tokens - reported.n) as usize;
    let cycle = trace.phase("serve_spec_cycle", None, 1);
    let tokens = model.spec_step(&mut spec, cache, max_emit, &|t| ends.contains(&t))?;
    cycle.end(tokens.len() as u64, 0);
    spec_judge(model, p, side, reported, spec, tokens, trace)
}

/// Judges and reports the tokens one DSpark cycle of the sequence emitted, which `max_tokens` allowed
/// (`max_tokens − reported.n`) before them: at least one, at most that many; the first stop token ends the request.
fn spec_judge<M: StepModel>(
    model: &mut M,
    p: &SamplingParams,
    side: &mut impl SeqSide,
    reported: &mut Reported,
    mut spec: M::Spec,
    tokens: Vec<(u32, f32)>,
    trace: TickTrace<'_>,
) -> Result<Step<M>> {
    let max_emit = (p.max_tokens - reported.n) as usize;
    ensure!(
        (1..=max_emit).contains(&tokens.len()),
        "a cycle emitted {} tokens, allowed 1..={max_emit}",
        tokens.len()
    );
    let tops = if top_count(p, side) >= 2 {
        let tops = model.take_spec_top(&mut spec);
        ensure!(
            tops.is_empty() || tops.len() == tokens.len(),
            "speculative top logprobs do not match the emitted tokens"
        );
        tops
    } else {
        Vec::new()
    };
    let mut tops = tops.into_iter();
    for picked in tokens {
        if is_stop(model, p, picked.0) {
            return Ok(Step::End(FinishReason::Stop));
        }
        report(
            p,
            side,
            reported,
            picked,
            tops.next().unwrap_or_default(),
            trace,
        );
    }
    if reported.n == p.max_tokens {
        return Ok(Step::End(FinishReason::Length));
    }
    Ok(Step::Next(Phase::Spec { spec }))
}

/// One batched DSpark cycle of the group `ids` (two or more DSpark sequences, in this order). Each member's tick
/// starts as alone; a member that has not decoded yet starts first
/// ([`StepModel::spec_join`]; one the model decodes plainly runs its first plain step alone instead, and leaves the
/// call). One [`StepModel::spec_step_batch`] call runs every member's cycle with the limits [`spec_cycle`] would
/// pass it; then each member's tokens are judged in `ids` order, as [`spec_cycle`] does. Returns the members it
/// ended: those a plain first step ended, then the call's, each in `ids` order.
fn spec_batch_tick<M: StepModel, S: SeqSide>(
    model: &mut M,
    set: &mut Set<M, S>,
    ids: &[u64],
    trace: TickTrace<'_>,
) -> Result<Vec<(u64, FinishReason)>> {
    let prepare = trace.start();
    let seqs = members_of(set, ids)?;
    let mut ends = Vec::new();
    let mut members = Vec::with_capacity(seqs.len());
    let mut specs = Vec::with_capacity(seqs.len());
    let mut limits = Vec::with_capacity(seqs.len());
    for seq in seqs {
        let _entered = seq.side.enter();
        seq.ticks += 1;
        seq.side.decode_tick(ids.len() as u32);
        let watts = seq.watts;
        let span = seq
            .decode_span
            .get_or_insert_with(|| obs::decode_span(&leo_obs::throttle_label(watts)))
            .clone();
        let spec = match std::mem::replace(&mut seq.phase, Phase::Start) {
            Phase::Spec { spec } => spec,
            Phase::Start => {
                let _in_decode = span.enter();
                let input = *seq.req.prompt.last().context("empty prompt")?;
                let cache = seq.cache.as_mut().context("decode before the prefill")?;
                let p = &seq.req.params;
                model.set_request(seq.req.id);
                match model.spec_join(input, cache, p)? {
                    Some(spec) => {
                        seq.mode = Mode::Spec;
                        seq.side.spec_started();
                        spec
                    }
                    None => {
                        seq.mode = Mode::Plain;
                        let (side, reported) = (&mut seq.side, &mut seq.reported);
                        match plain_start(model, p, side, reported, input, cache, trace)? {
                            Step::Next(next) => seq.phase = next,
                            Step::End(reason) => ends.push((seq.req.id, reason)),
                        }
                        continue;
                    }
                }
            }
            _ => bail!(
                "request {}: a batched DSpark cycle outside its speculative decode",
                seq.req.id
            ),
        };
        seq.cycles += 1;
        specs.push(spec);
        let p = &seq.req.params;
        limits.push(((p.max_tokens - seq.reported.n) as usize, ends_of(model, p)));
        members.push(seq);
    }
    let n = members.len();
    prepare.end("serve_spec_batch_prepare", n as u64, 0);
    let stops: Vec<_> = limits
        .iter()
        .map(|(_, ends)| move |t: u32| ends.contains(&t))
        .collect();
    let out = {
        let mut rows = Vec::with_capacity(n);
        for (((seq, spec), &(max_emit, _)), stop) in
            members.iter_mut().zip(&mut specs).zip(&limits).zip(&stops)
        {
            rows.push(SpecRow {
                spec,
                cache: seq.cache.as_mut().context("decode before the prefill")?,
                max_emit,
                stop,
            });
        }
        let _span = tracing::info_span!("spec_batch", rows = n).entered();
        let cycle = trace.phase("serve_spec_batch", None, n as u64);
        let out = if n > 0 {
            model.spec_step_batch(&mut rows, trace)?
        } else {
            vec![]
        };
        let emitted: usize = out.iter().map(Vec::len).sum();
        cycle.end(n as u64, emitted as u64);
        out
    };
    ensure!(
        out.len() == n,
        "a batched DSpark cycle of {n} sequences returned {} token lists",
        out.len()
    );
    let judge = trace.start();
    for ((seq, spec), tokens) in members.into_iter().zip(specs).zip(out) {
        let _entered = seq.side.enter();
        let span = seq.decode_span.clone();
        let _in_decode = span.as_ref().map(Span::enter);
        seq.spec_batched += 1;
        seq.max_spec_b = seq.max_spec_b.max(n);
        let Seq {
            req,
            phase,
            reported,
            side,
            ..
        } = seq;
        match spec_judge(model, &req.params, side, reported, spec, tokens, trace)? {
            Step::Next(next) => *phase = next,
            Step::End(reason) => ends.push((req.id, reason)),
        }
    }
    judge.end("serve_spec_batch_judge", n as u64, 0);
    Ok(ends)
}

// ---- Rank 0 ----

type AdmissionSender = oneshot::Sender<(Result<(), Refusal>, Option<u32>)>;

/// A request's wait for memory ([`Job::short`]).
#[derive(Clone, Copy)]
struct Short {
    since: Instant,
    /// The sample it was last judged on ([`Leader::samples`]).
    sample: u64,
}

struct Job {
    req: Request,
    events: UnboundedSender<Event>,
    /// The request's observability context (rank 0's `requests` row and span), if the server gave one.
    ctx: Option<Ctx>,
    /// When it was submitted.
    queued: Instant,
    reply: Option<AdmissionSender>,
    /// Kept while queued so the same plan used for standalone fit reaches both ranks.
    plan: Option<PrefixPlan>,
    /// Set while it does not fit even alone and waits for memory (a *short* request). The others pass it.
    short: Option<Short>,
    /// How long it was short before: its patience is for all of it together, however often it fits in between.
    waited: Duration,
    image: Option<ImageRows>,
    /// The arrival key of a job that came back from a run ([`LeaderSeq::requeue`]): the ordinal of its first admission,
    /// the same over any number of retries; None for a new request.
    requeued: Option<u64>,
}

impl Job {
    fn error(self, msg: String) {
        drop(self.image);
        let _ = self.events.send(Event::Error {
            id: self.req.id,
            msg,
        });
    }

    fn stopped(self, why: &str) {
        drop(self.image);
        let _ = self.events.send(stopped(self.req.id, why));
    }

    /// How long it has waited for memory at `now`.
    fn waited(&self, now: Instant) -> Duration {
        self.short.map_or(self.waited, |short| {
            self.waited + now.saturating_duration_since(short.since)
        })
    }

    /// It does not fit, by `refusal` on `sample`, and waits, while `running` others run.
    fn wait_for_memory(&mut self, refusal: &Refusal, sample: u64, running: usize, now: Instant) {
        if let Some(short) = &mut self.short {
            short.sample = sample;
            return;
        }
        self.short = Some(Short { since: now, sample });
        tracing::info!(
            id = self.req.id,
            prompt = refusal.tokens,
            cached = refusal.cached,
            max_tokens = self.req.params.max_tokens,
            need = refusal.need(),
            budget = refusal.budget,
            running,
            "waiting for memory"
        );
    }

    /// Its wait for memory, if it was in one, ended with `outcome`.
    fn end_wait(&mut self, outcome: &str, now: Instant) {
        self.waited = self.waited(now);
        if self.short.take().is_none() {
            return;
        }
        let waited_ms = load::ms(self.waited);
        if let Some(ctx) = &self.ctx {
            ctx.update(|r| r.memory_wait_ms = waited_ms);
        }
        tracing::info!(id = self.req.id, outcome, waited_ms, "waited for memory");
    }

    fn plan<C, P: PrefixCache<C>>(&mut self, prefix: &mut P) -> Result<PrefixPlan> {
        if let Some(plan) = self.plan {
            return Ok(plan);
        }
        let ctx = &self.req.prompt[..self.req.prompt.len() - 1];
        let _current = self.ctx.as_ref().map(Ctx::enter);
        let _span = self.ctx.as_ref().map(|c| c.span().enter());
        let images = self
            .image
            .as_ref()
            .map_or(&[][..], |i| i.request.layout().spans());
        let tokens = prefix.plan(ctx, images)?;
        ensure!(
            tokens as usize <= ctx.len(),
            "request {}: prefix plan of {tokens} > {} tokens",
            self.req.id,
            ctx.len()
        );
        let plan = PrefixPlan { tokens };
        self.plan = Some(plan);
        Ok(plan)
    }

    /// An image request whose plan does not reach the floor its rows allow ([`ImageRequest::row_floor`]).
    fn below_row_floor(&self, plan: PrefixPlan, lookback: usize) -> bool {
        self.image
            .as_ref()
            .is_some_and(|i| (plan.tokens as usize) < i.request.row_floor(lookback))
    }
}
/// Rank 0's side of a running sequence.
struct LeaderSeq {
    id: u64,
    /// Its admission ordinal (the scheduler's round-robin order).
    ord: u64,
    /// Where the request stands in arrival order: its first admission's ordinal, kept over any requeue.
    arrival: u64,
    events: UnboundedSender<Event>,
    ctx: Option<Ctx>,
    /// Its `engine` span.
    span: Span,
    /// Its decode accounting, when it has an observability context.
    obs: Option<DecodeObs>,
    cancel_requested: bool,
    restore_error: Option<String>,
    /// A request whose restored prefix shrank too far to fit where it runs, if it fits alone or its priority is negative:
    /// when its cancel ends it, this job goes back to the head of the queue (into `requeued`) instead of the request failing.
    requeue: Option<Job>,
    requeued: Requeued,
    /// [`Job::queued`] and [`Job::waited`], for that job.
    queued: Instant,
    waited: Duration,
    /// Its memory ledger reservation, bytes.
    reserve: u64,
    /// What the ledger prices its prefill by (counted while it prefills).
    prefill: Prefill,
    /// The most it adds to the prefix tier when it ends (`Ledger::insert_bound` of its prompt).
    inserts: u64,
    /// [`Leader::ended_inserts`].
    ended_inserts: Arc<AtomicU64>,
    /// The engine's load tally (module `load`).
    tally: Arc<Tally>,
    /// It reported a token; its current decode tick is its first-token tick so far (no token before it).
    reported: bool,
    startup: bool,
}

impl SeqSide for LeaderSeq {
    fn enter(&self) -> Entered {
        Entered {
            _span: self.span.clone().entered(),
            _ctx: self.ctx.as_ref().map(Ctx::enter),
        }
    }

    fn wants_top(&self) -> bool {
        true
    }

    fn token(
        &mut self,
        trace: TickTrace<'_>,
        step: u32,
        token: u32,
        logprob: Option<f32>,
        top: Vec<(u32, f32)>,
    ) {
        let send = trace.start();
        let _ = self.events.send(Event::Token {
            id: self.id,
            step,
            token,
            logprob,
            top,
        });
        send.end_request("serve_event_send", 0, step.into(), Some(self.id));
        self.reported = true;
        self.tally.token(self.startup);
        if let Some(o) = &mut self.obs {
            o.token();
        }
    }

    fn decode_tick(&mut self, rows: u32) {
        if rows > 0 {
            self.startup = !self.reported;
        }
        if let Some(o) = &mut self.obs {
            o.before_step(rows);
        }
    }

    fn computed(&mut self, rows: u32) {
        self.tally.computed(rows);
    }

    fn spec_started(&mut self) {
        if let Some(o) = &mut self.obs {
            o.spec_started();
        }
    }

    fn decoded(&mut self, span: &Span) {
        if let Some(o) = self.obs.take() {
            o.finish(span);
        }
    }

    fn ended(self, trace: TickTrace<'_>, done: Event, image: Option<ImageRows>) {
        self.ended_inserts
            .fetch_add(self.inserts, Ordering::Relaxed);
        obs::request_end(self.ctx.as_ref(), self.id);
        if let Some(mut job) = self.requeue {
            job.image = image;
            self.requeued
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(job);
            return;
        }
        // Before the client hears of it: its bytes are free for the next request.
        drop(image);
        let done = self
            .restore_error
            .map_or(done, |msg| Event::Error { id: self.id, msg });
        let send = trace.start();
        let _ = self.events.send(done);
        send.end_request("serve_done_send", 0, 0, Some(self.id));
    }
}

/// Where a request of `priority` goes in `queue` (ordered by priority): after the entries of its priority, or, for
/// one that had been admitted already (`requeued`: its admission ordinal), before the new requests of its priority
/// and after the requeued ones admitted earlier, so such requests keep their arrival order.
fn queue_position(queue: &VecDeque<Job>, priority: i32, requeued: Option<u64>) -> usize {
    queue.partition_point(|j| match requeued {
        None => j.req.priority <= priority,
        Some(ord) => {
            j.req.priority < priority
                || (j.req.priority == priority && j.requeued.is_some_and(|o| o < ord))
        }
    })
}

/// Jobs that ended their first run without a result and wait for the leader to queue them again.
type Requeued = Arc<Mutex<Vec<Job>>>;

struct Leader<M: StepModel> {
    rx: mpsc::Receiver<Cmd>,
    requeued: Requeued,
    /// Some handle may still send.
    open: bool,
    queue: VecDeque<Job>,
    set: Set<M, LeaderSeq>,
    /// The sequences the tick being sent admits, until they join the set.
    admitting: Vec<Admitting<LeaderSeq>>,
    /// The requests the last tick sent named as next in line ([`Tick::ahead`]).
    line: Vec<u64>,
    images: ImageBudget,
    max_sequences: usize,
    priority_slots: usize,
    memory: AdmissionMemory,
    /// How decoding and prefilling sequences group (module `sched`).
    batching: Batching,
    next_ord: u64,
    /// The unit key the scheduler picked last.
    last_pick: Picks,
    /// [`EngineHandle::unpace`]'s flag.
    unpace: Arc<AtomicBool>,
    throttle: Option<ThrottleSource>,
    /// The engine-wide power target, asked at the last admission.
    target: Option<u16>,
    /// The power target of the last admission (None before the first), to log changes.
    last_throttle: Option<Option<u16>>,
    /// The power controller, shared with the prefill pacing.
    governor: Arc<Mutex<Governor>>,
    pacer: Pacer,
    /// The load meter (module `load`).
    meter: Meter,
    /// The engine-wide MLX cache limit's ladder level ([`Calibration`]; 0 is the largest): chosen by the admission that
    /// starts from an idle engine (a lower one when the largest does not fit), shared by what runs beside it, back to
    /// 0 when the engine is idle.
    cache_level: usize,
    /// The most the requests that ended since the last idle sample added to the prefix tier ([`Together::ended`]). Only a
    /// sample both ranks answered sets it back to 0.
    ended_inserts: Arc<AtomicU64>,
    /// The head of the queue waits for an idle sample alone: take one now.
    sample_now: bool,
    /// How long short requests ([`Job::short`]) wait.
    patience: Patience,
    /// The idle samples both ranks answered.
    samples: u64,
    /// When the last idle sample was asked for, answered or not.
    last_ask: Instant,
    /// The earliest next trim of the MLX cache ([`TRIM_INTERVAL`]).
    next_trim: Instant,
}

impl<M: StepModel> Leader<M> {
    /// A tick's boundary at `now` (module `load`): the meter closes the last tick's interval and opens this one's;
    /// each decoding stream's segments follow (`cancel`: the streams this tick ends).
    fn boundary(&mut self, now: Instant, load: TickLoad, cancel: &[u64]) {
        let begin = self.meter.begin(now, load);
        if let Some(row) = begin.row {
            leo_obs::rows::push(row);
        }
        for s in &mut self.set.seqs {
            if let Some(o) = &mut s.side.obs {
                let decoding = !matches!(s.phase, Phase::Prefill) && !cancel.contains(&s.req.id);
                o.boundary(now, begin.closed, decoding.then_some(load.key));
            }
        }
    }

    fn running(&self) -> impl Iterator<Item = &LeaderSeq> {
        self.set
            .seqs
            .iter()
            .map(|s| &s.side)
            .chain(self.admitting.iter().map(|s| &s.side))
    }

    /// Queues again the requests that ended their first run for a shrunk restore (`LeaderSeq::requeue`): ahead of
    /// the equal priorities they were admitted before, behind the more urgent ones. Runs before any command is
    /// taken, so the id of such a request is always registered (running or queued) when a command looks for it.
    fn take_requeued(&mut self) {
        let back: Vec<Job> =
            std::mem::take(&mut *self.requeued.lock().unwrap_or_else(|e| e.into_inner()));
        for job in back {
            let at = queue_position(&self.queue, job.req.priority, job.requeued);
            self.queue.insert(at, job);
        }
    }

    fn command(&mut self, c: Cmd) {
        self.take_requeued();
        match c {
            Cmd::Submit(job) => {
                let job = *job;
                let id = job.req.id;
                let busy =
                    self.running().any(|s| s.id == id) || self.queue.iter().any(|j| j.req.id == id);
                if busy {
                    let msg = format!("request id {id} is already in use");
                    job.error(msg);
                } else {
                    let at = queue_position(&self.queue, job.req.priority, None);
                    self.queue.insert(at, job);
                }
            }
            Cmd::Cancel(id) => {
                if let Some(s) = self.set.seqs.iter_mut().find(|s| s.req.id == id) {
                    s.side.cancel_requested = true;
                    // A client cancel wins over a requeue: the request ends cancelled, as any running one.
                    s.side.requeue = None;
                } else if let Some(i) = self.queue.iter().position(|j| j.req.id == id) {
                    let mut job = self.queue.remove(i).unwrap();
                    job.end_wait("cancelled", Instant::now());
                    drop(job.image);
                    let _ = job.events.send(Event::Done {
                        id,
                        reason: FinishReason::Cancelled,
                        prompt_tokens: job.req.prompt.len() as u32,
                        completion_tokens: 0,
                        cached_tokens: 0,
                    });
                }
            }
        }
    }

    /// Take every pending command without waiting.
    fn drain(&mut self) {
        while self.open {
            match self.rx.try_recv() {
                Ok(c) => self.command(c),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => self.open = false,
            }
        }
    }

    /// The power target from this admission on: the throttle source's (0 is unthrottled), None once unpaced; the
    /// governor's target from now on. Logs a change.
    fn throttle(&mut self) -> Option<u16> {
        let watts = match &mut self.throttle {
            Some(source) if !self.unpace.load(Ordering::Relaxed) => source().filter(|&w| w > 0),
            _ => None,
        };
        if self.last_throttle != Some(watts) {
            tracing::info!(throttle = %leo_obs::throttle_label(watts), "throttle changed");
            self.last_throttle = Some(watts);
        }
        lock_governor(&self.governor).set_target(watts);
        self.target = watts;
        watts
    }

    /// The prefills in flight and in `extra`, for the ledger to price; and, where a batched pass can form (two or more
    /// cold prefills), the summed cold rows, up to the pass's: the pass is unmeasured, so it is never priced below the
    /// old pricing's 3 GB beyond the cache ([`Ledger::batched_transient`]). Keep that allowance under throttle too:
    /// unpacing can enable a batch without a new admission. Each item is `(eligible for cold batching, its prefill)`
    /// ([`sched::batchable`]).
    fn prefills(
        &self,
        extra: impl IntoIterator<Item = (bool, Prefill)>,
    ) -> (Vec<Prefill>, Option<usize>) {
        let min = self.batching.prefill_from.max(2);
        let can_batch =
            (self.max_sequences + self.priority_slots).min(self.batching.prefill_max) >= min;
        let all: Vec<(bool, Prefill)> = self
            .set
            .seqs
            .iter()
            .filter(|s| matches!(s.phase, Phase::Prefill))
            .map(|s| {
                let batchable = sched::batchable(s.image, s.plan, s.req.prompt.len());
                (batchable, s.side.prefill)
            })
            .chain(extra)
            .collect();
        let cold = all.iter().filter(|(batchable, _)| *batchable);
        let pass_rows = (can_batch && cold.clone().count() >= min).then(|| {
            cold.fold(0usize, |a, (_, p)| a.saturating_add(p.old_rows))
                .min(self.batching.prefill_rows)
        });
        (all.into_iter().map(|(_, p)| p).collect(), pass_rows)
    }

    /// An admission at a lowered cache limit: the shared sample credited a cache it no longer will (the pages a
    /// lower limit releases return late, so they are never counted). Write that beside it now, so the next admission
    /// before a real sample is not priced against the stale credit ([`AdmissionMemory::snapshot`]). Only a later sample
    /// takes it back.
    fn credit_only_what_the_level_keeps(&self, limit: u64) {
        let kept = &self.memory.refreshed.kept;
        kept.fetch_min(limit, Ordering::Relaxed);
    }

    /// Whether both ranks should give file cache back before an idle sample: one is due after `last`, and requests would not
    /// all run on the budget last agreed on. The ranks are held meanwhile, so nobody waits for what only others need.
    ///
    /// The first one has to foresee, since a burst arrives over some milliseconds and the budget is frozen once its first
    /// request runs: some request does not fit `max_sequences` times, each queued one, or with an empty queue one of the
    /// measured envelope's length without output ([`stand_in`]). By the next one the burst is here: only what really
    /// waits counts, as many as run at once, together.
    ///
    /// A short request ([`Job::short`]) is reason enough at any time.
    ///
    /// With an empty queue, not before the first admission. File cache that only an earlier server used keeps its marks
    /// of use until this one has used it, and pages with a mark can go back to the active list when free memory runs
    /// out. That holds for later moves too, but in a new server it is most of the file cache, and worth it only for a
    /// request that waits.
    fn give_back_helps(&self, last: Option<GiveBack>, now: Instant) -> bool {
        if !give_back_due(last, now, !self.queue.is_empty()) {
            return false;
        }
        if self.queue.iter().any(|job| job.short.is_some()) {
            return true;
        }
        let mut ledger = self.memory.snapshot();
        ledger.guard = charge_images(ledger.guard, self.images.load(Ordering::Relaxed));
        let requests = self.queue.iter().map(|job| &job.req);
        let mut requests = requests.map(|r| (r.prompt.len(), r.params.max_tokens));
        if self.queue.is_empty() {
            self.next_ord > 0 && short_for(&ledger, self.max_sequences, stand_in(&ledger), 0)
        } else if made(last, now) == 0 {
            requests.any(|(prompt, most)| short_for(&ledger, self.max_sequences, prompt, most))
        } else {
            let first = requests.take(self.max_sequences);
            let (rows, kv) = first.fold((0, 0u64), |(rows, kv), (prompt, most)| {
                let need = ledger.reservation(prompt, most);
                (prompt.max(rows), kv.saturating_add(need))
            });
            short_of(&ledger, rows, kv)
        }
    }

    /// The limit both ranks should trim the MLX cache to, for the first request in line that does not fit alone and would
    /// after a trim ([`Ledger::trim_level`]). A lowered limit alone does not help it: the pages the limit releases come back
    /// late and so are never counted ([`MemoryGuard::budget_at`]). None while a request before it fits or was not looked at yet:
    /// that one runs first.
    fn trim_limit(&self, replay: usize, now: Instant) -> Option<u64> {
        if self.patience.wait.is_zero() || now < self.next_trim {
            return None;
        }
        let mut memory = self.memory.snapshot();
        memory.guard = charge_images(memory.guard, self.images.load(Ordering::Relaxed));
        for job in self.queue.iter().filter(|job| !job.events.is_closed()) {
            let (prompt, max_tokens) = (job.req.prompt.len(), job.req.params.max_tokens);
            let cached = job.plan?.tokens as usize;
            let image = job.image.is_some();
            let prefill = memory.prefill(prompt, max_tokens, cached, replay, image);
            if memory.level(prompt, max_tokens, prefill).is_some() {
                return None;
            }
            if let Some(level) = memory.trim_level(prompt, max_tokens, prefill) {
                return Some(memory.guard.cache_limit(level));
            }
            if job.req.priority < 0 {
                // Nothing behind it can start.
                return None;
            }
        }
        None
    }

    /// Where in the queue the next request to admit is: the first that is not short ([`Job::short`]). While others run, a
    /// short one lets them pass only until half its patience has gone by without an idle sample, the only thing that can
    /// make it fit: then nothing behind it starts until the engine was idle once and asked for one.
    fn next_in_line(&self, now: Instant) -> Option<usize> {
        let busy = !(self.set.seqs.is_empty() && self.admitting.is_empty());
        for (i, job) in self.queue.iter().enumerate() {
            let Some(short) = job.short else {
                return Some(i);
            };
            let since = short.since.max(self.last_ask);
            if busy && now.saturating_duration_since(since) >= self.patience.wait / 2 {
                return None;
            }
        }
        None
    }

    /// Nothing runs any more: idle time is in no load interval (module `load`) and no busy time of the pacer.
    fn went_idle(&mut self) {
        if let Some(row) = self.meter.idle(Instant::now()) {
            leo_obs::rows::push(row);
        }
        self.pacer.idle();
    }

    /// Moves queued requests into `admitting` (priority order, the cap, the memory ledger), with rank 0's
    /// prefix-cache plans; their [`Admit`]s for the next tick. Drops disconnected and fails invalid heads, and image
    /// requests whose plan does not reach their row floor (with `lookback`, [`StepModel::image_row_lookback`]). Requests
    /// that do not fit even alone are refused or become short ([`Ledger::judge`]).
    fn admit<P: PrefixCache<M::Cache>>(
        &mut self,
        prefix: &mut P,
        replay: usize,
        lookback: usize,
        image_token: Option<u32>,
    ) -> Result<Vec<Admit>> {
        let memory_base = self.memory.snapshot();
        let now = Instant::now();
        let running = self.set.seqs.len();
        // Decide standalone fit for new checked submissions even when there is no free slot or the FIFO head
        // cannot fit beside the current set. HTTP only waits for this decision, not for its turn to run. Short ones are
        // judged again on every new sample, with a new plan (the prefix cache changes meanwhile), and when their time is up.
        let mut i = 0;
        while i < self.queue.len() {
            let job = &mut self.queue[i];
            let undecided = job.reply.is_some() || job.short.is_some();
            if (undecided || job.image.is_some()) && job.events.is_closed() {
                job.end_wait("client gone", now);
                self.queue.remove(i);
                continue;
            }
            let judged = job.short.is_some_and(|s| s.sample == self.samples);
            if !undecided || judged && job.waited(now) < self.patience.wait {
                i += 1;
                continue;
            }
            if job.short.is_some() && !judged {
                job.plan = None;
            }
            let valid = check(&job.req).and_then(|()| {
                if let Some(image) = &job.image {
                    check_image_layout(&job.req.prompt, image.request.layout(), image_token)
                        .map_err(|e| e.to_string())?;
                }
                Ok(())
            });
            if let Err(msg) = valid {
                self.queue.remove(i).unwrap().error(msg);
                continue;
            }
            let plan = job.plan(prefix)?;
            if job.below_row_floor(plan, lookback) {
                // Before the reply: the caller sees the error on the stream and resubmits with every span's rows.
                job.end_wait("image rows needed", now);
                self.queue.remove(i).unwrap().error(ROWS_NEEDED.to_string());
                continue;
            }
            let prompt = job.req.prompt.len();
            let mut memory = if running > 0 {
                self.memory.as_sampled()
            } else {
                memory_base
            };
            memory.guard = charge_images(memory.guard, self.images.load(Ordering::Relaxed));
            let cached = plan.tokens as usize;
            let (max_tokens, waited) = (job.req.params.max_tokens, job.waited(now));
            let image = job.image.is_some();
            let prefill = memory.prefill(prompt, max_tokens, cached, replay, image);
            let verdict = memory.judge(prompt, max_tokens, prefill, self.patience, waited);
            let decision = match verdict {
                // A negative priority is never refused for memory: it waits at the head until it fits.
                _ if job.req.priority < 0 => Ok(()),
                Verdict::Fits(_) => Ok(()),
                Verdict::Wait(refusal) => {
                    job.wait_for_memory(&refusal, self.samples, running, now);
                    i += 1;
                    continue;
                }
                Verdict::Refuse(refusal) => Err(refusal),
            };
            let outcome = if decision.is_ok() {
                "accepted"
            } else {
                "refused"
            };
            job.end_wait(outcome, now);
            let limit = Some(prompt_limit(&memory));
            let reply = job.reply.take();
            match decision {
                Ok(()) => {
                    if reply.is_none_or(|reply| reply.send((Ok(()), limit)).is_ok()) {
                        i += 1;
                    } else {
                        self.queue.remove(i);
                    }
                }
                Err(refusal) => {
                    let job = self.queue.remove(i).unwrap();
                    let Some(reply) = reply else {
                        job.error(refusal.to_string());
                        continue;
                    };
                    drop(job);
                    let _ = reply.send((Err(refusal), limit));
                }
            }
        }
        let mut admits = Vec::new();
        // A request with a negative priority may also take the priority slots beyond `max_sequences`.
        while let Some(at) = self.next_in_line(now) {
            let job = &mut self.queue[at];
            let urgent = job.req.priority < 0;
            let cap = self.max_sequences + if urgent { self.priority_slots } else { 0 };
            if self.set.seqs.len() + self.admitting.len() >= cap {
                break;
            }
            let id = job.req.id;
            if job.events.is_closed() {
                self.queue.remove(at);
                tracing::debug!(id, "client gone before start");
                continue;
            }
            if let Err(msg) = check(&job.req) {
                let job = self.queue.remove(at).unwrap();
                job.error(msg);
                continue;
            }
            let plan = job.plan(prefix)?;
            if job.below_row_floor(plan, lookback) {
                let job = self.queue.remove(at).unwrap();
                job.error(ROWS_NEEDED.to_string());
                continue;
            }
            let cached = plan.tokens as usize;
            let image = job.image.is_some();
            let mut memory = memory_base;
            memory.guard = charge_images(memory.guard, self.images.load(Ordering::Relaxed));
            let (prompt, max_tokens) = (job.req.prompt.len(), job.req.params.max_tokens);
            let reserve = memory.reservation(prompt, max_tokens);
            let prefill = memory.prefill(prompt, max_tokens, cached, replay, image);
            // An image request inserts its blocks like text: the same bound.
            let insert = memory.insert_bound(prompt);
            let reserved = self
                .running()
                .fold(0u64, |a, s| a.saturating_add(s.reserve));
            let inserts = self
                .running()
                .fold(insert, |a, s| a.saturating_add(s.inserts));
            let running = self.set.seqs.len() + self.admitting.len();
            // The cache limit is chosen only when nothing runs: while a request runs its cache has filled to the level
            // it started under, which no other level can be credited against; the engine returns to the largest when
            // it is idle. Whatever else runs shares that level.
            let busy = running > 0;
            let extra = self
                .admitting
                .iter()
                .zip(&admits)
                .map(|(s, a): (&Admitting<LeaderSeq>, &Admit)| {
                    let batchable =
                        sched::batchable(s.image.is_some(), a.plan.tokens, a.request.prompt.len());
                    (batchable, s.side.prefill)
                })
                .chain([(sched::batchable(image, plan.tokens, prompt), prefill)]);
            let (prefills, pass_rows) = self.prefills(extra);
            let together = Together {
                prefills,
                pass_rows,
                reserved: reserved.saturating_add(reserve),
                inserts,
                ended: self.ended_inserts.load(Ordering::Relaxed),
                running: running + 1,
                sums: Prefill::sum(self.running().map(|s| s.prefill).chain([prefill])),
            };
            let offers = memory.offers(busy.then_some(self.cache_level), &together);
            let chosen = offers.into_iter().find(|(_, offer)| offer.fits());
            let Some((level, offer)) = chosen else {
                if running > 0 || urgent {
                    break;
                }
                let mut sampled = self.memory.as_sampled();
                sampled.guard = charge_images(sampled.guard, self.images.load(Ordering::Relaxed));
                let since = together.ended > 0 || sampled.guard.cache > memory.guard.cache;
                if since && sampled.level(prompt, max_tokens, prefill).is_some() {
                    // Only what ended requests inserted since the last idle sample is in the way, or the pages that a lowered
                    // limit released: a new one counts both.
                    self.sample_now = true;
                    break;
                }
                // The budget can have fallen since HTTP admission: this one cannot run now even alone.
                let job = &mut self.queue[at];
                let waited = job.waited(now);
                let msg = match memory.judge(prompt, max_tokens, prefill, self.patience, waited) {
                    Verdict::Fits(_) => "the request does not fit in memory even alone".to_string(),
                    Verdict::Wait(refusal) => {
                        job.wait_for_memory(&refusal, self.samples, running, now);
                        continue;
                    }
                    Verdict::Refuse(refusal) => refusal.to_string(),
                };
                self.queue.remove(at).unwrap().error(msg);
                continue;
            };
            tracing::info!(
                id,
                prompt,
                cached,
                rows = prefill.rows,
                old_rows = prefill.old_rows,
                max_tokens,
                cache_limit = memory.guard.cache_limit(level),
                need = offer.need.total(),
                prefix_free = memory.guard.prefix_free,
                inserts,
                budget = offer.budget,
                steady = offer.steady,
                "admission memory"
            );
            if level > 0 {
                self.credit_only_what_the_level_keeps(memory.guard.cache_limit(level));
            }
            if level > self.cache_level {
                tracing::info!(
                    from = memory.guard.cache_limit(self.cache_level),
                    to = memory.guard.cache_limit(level),
                    "cache limit lowered"
                );
                self.cache_level = level;
            }
            let job = self.queue.remove(at).unwrap();
            let watts = self.throttle();
            let concurrency = (running + 1) as u32;
            let _current = job.ctx.as_ref().map(Ctx::enter);
            let span = obs::engine_span(
                job.ctx.as_ref(),
                id,
                job.queued,
                job.waited,
                watts,
                concurrency,
                job.req.priority,
            );
            let ord = self.next_ord;
            self.next_ord += 1;
            let side = LeaderSeq {
                id,
                ord,
                arrival: job.requeued.unwrap_or(ord),
                events: job.events,
                obs: job.ctx.as_ref().map(|c| DecodeObs::new(c, &job.req, watts)),
                ctx: job.ctx.clone(),
                span,
                cancel_requested: false,
                restore_error: None,
                requeue: None,
                requeued: self.requeued.clone(),
                queued: job.queued,
                waited: job.waited,
                reserve,
                prefill,
                inserts: insert,
                ended_inserts: self.ended_inserts.clone(),
                tally: self.meter.tally(),
                reported: false,
                startup: false,
            };
            admits.push(Admit {
                image_bytes: job.image.as_ref().and_then(ImageRows::frame_bytes),
                images: job
                    .image
                    .as_ref()
                    .map(|i| i.request.layout().spans().to_vec()),
                request: job.req,
                plan,
                throttle: Throttle { watts },
            });
            self.admitting.push(Admitting {
                side,
                image: job.image,
            });
        }
        Ok(admits)
    }

    /// A planned hit's first tick restores and votes (a full hit also replays). An image request whose voted hit
    /// does not reach its row floor (with `lookback`) is cancelled on the next tick on both ranks, before any slice
    /// runs, and fails with [`ROWS_NEEDED`]. Otherwise reprice the transient now, and cancel on the next tick on
    /// both ranks if that suffix would not fit; a request that fits alone is queued again.
    fn reprice_restore(&mut self, id: u64, replay: usize, lookback: usize) -> Result<()> {
        let i = self.set.index(id)?;
        let s = &mut self.set.seqs[i];
        if let Some(image) = &s.image_rows
            && (s.cached as usize) < image.request.row_floor(lookback)
        {
            tracing::info!(
                id,
                cached = s.cached,
                plan = s.plan,
                "image rows needed below the voted hit"
            );
            s.side.cancel_requested = true;
            s.side.restore_error = Some(ROWS_NEEDED.to_string());
            return Ok(());
        }
        if s.cached == s.plan {
            return Ok(());
        }
        let mut l = self.memory.snapshot();
        l.guard = charge_images(l.guard, self.images.load(Ordering::Relaxed));
        let (prompt, max_tokens, cached) = (
            s.req.prompt.len(),
            s.req.params.max_tokens,
            s.cached as usize,
        );
        let prefill = l.prefill(prompt, max_tokens, cached, replay, s.image);
        s.side.prefill = prefill;
        let (prefills, pass_rows) = self.prefills([]);
        let together = Together {
            prefills,
            pass_rows,
            reserved: self
                .running()
                .fold(0u64, |a, s| a.saturating_add(s.reserve)),
            inserts: self
                .running()
                .fold(0u64, |a, s| a.saturating_add(s.inserts)),
            ended: self.ended_inserts.load(Ordering::Relaxed),
            running: self.running().count(),
            sums: Prefill::sum(self.running().map(|s| s.prefill)),
        };
        // At the limit the engine runs under: it may not change while a request runs.
        let offers = l.offers(Some(self.cache_level), &together);
        if offers.iter().any(|(_, offer)| offer.fits()) {
            return Ok(());
        }
        let mut sampled = self.memory.as_sampled();
        sampled.guard = charge_images(sampled.guard, self.images.load(Ordering::Relaxed));
        let alone = sampled.level(prompt, max_tokens, prefill).is_some();
        let detail = match l.choose_prefill(prompt, max_tokens, prefill) {
            Err(r) => r.to_string(),
            Ok(_) => {
                "the uncached suffix does not fit under the running cache limit or beside other running requests; \
                 retry later"
                    .to_string()
            }
        };
        let s = &mut self.set.seqs[i];
        s.side.cancel_requested = true;
        let urgent = s.req.priority < 0;
        if urgent || alone {
            tracing::info!(
                id,
                cached,
                plan = s.plan,
                "restored less than planned: queued again"
            );
            // Nothing was sent for it yet. An urgent one never fails for memory and is planned afresh. Any other keeps what came
            // back as its plan: it is priced by that until it fits, and only a still shorter restore can bring it here again.
            // An urgent one with images does too: a new plan could miss its row floor, or send its rows for the same restore
            // over and over.
            let plan = (!urgent || s.image).then_some(PrefixPlan {
                tokens: cached as u32,
            });
            s.side.requeue = Some(Job {
                req: s.req.clone(),
                events: s.side.events.clone(),
                ctx: s.side.ctx.clone(),
                queued: s.side.queued,
                reply: None,
                plan,
                short: None,
                waited: s.side.waited,
                requeued: Some(s.side.arrival),
                // Its rows stay with the sequence, whose cancel hands them over ([`SeqSide::ended`]).
                image: None,
            });
            return Ok(());
        }
        s.side.restore_error = Some(format!(
            "prefix cache restored {cached} of {} planned tokens: {detail}",
            s.plan
        ));
        Ok(())
    }
    /// The prefill pacing under `watts`: the governor's ratio times the chunk's busy time, at most
    /// `MAX_PREFILL_GAP`; 0 once unpaced (the model's own unpace switch then stops the rests).
    fn prefill_pace(&self, watts: u16) -> PrefillPace {
        let governor = self.governor.clone();
        let unpace = self.unpace.clone();
        PrefillPace {
            watts,
            gap: Arc::new(move |busy| {
                if unpace.load(Ordering::Relaxed) {
                    return Duration::ZERO;
                }
                gap(busy, lock_governor(&governor).ratio(), MAX_PREFILL_GAP)
            }),
        }
    }

    /// [`Tick::ahead`] of the tick about to be sent, with these `admit`, `cancel` and `work`: the first two text
    /// requests whose first slice this tick does not run, in the order they should prefill (running, admitted,
    /// queued). A queued job without a plan yet or that waits for memory is passed over. At most one of them is new, which
    /// bounds what tokens cost a tick: a second one follows in the next tick.
    fn line_up(
        &mut self,
        admit: &[Admit],
        cancel: &[u64],
        work: &Work,
        chunk: usize,
        lookback: usize,
    ) -> Vec<Ahead> {
        let starts = |id: u64| match work {
            Work::Prefill { id: i, tokens, .. } => *i == id && *tokens > 0,
            Work::PrefillBatch { ids } => ids.contains(&id),
            _ => false,
        };
        let running = self.set.seqs.iter().filter(|s| {
            matches!(s.phase, Phase::Prefill)
                && s.prefill_start.is_none()
                && !s.image
                && !cancel.contains(&s.req.id)
        });
        let admitted = admit.iter().filter(|a| a.images.is_none());
        let queued = self
            .queue
            .iter()
            .filter(|j| j.image.is_none() && j.short.is_none() && !j.events.is_closed());
        let mut ahead: Vec<Ahead> = running
            .map(|s| (&s.req, s.plan))
            .chain(admitted.map(|a| (&a.request, a.plan.tokens)))
            .chain(queued.filter_map(|j| Some((&j.req, j.plan?.tokens))))
            .filter(|(r, _)| !starts(r.id))
            .filter_map(|(r, plan)| {
                let plan = plan as usize;
                let end = (r.prompt.len() - 1).min(plan.saturating_add(2 * chunk));
                let reads = plan.saturating_sub(lookback)..end;
                let tokens = if self.line.contains(&r.id) {
                    Vec::new()
                } else {
                    r.prompt[reads.clone()].to_vec()
                };
                (!reads.is_empty()).then_some(Ahead { id: r.id, tokens })
            })
            .take(2)
            .collect();
        if ahead.iter().all(|a| !a.tokens.is_empty()) {
            ahead.truncate(1);
        }
        self.line = ahead.iter().map(|a| a.id).collect();
        ahead
    }

    fn serve<P: PrefixCache<M::Cache>>(
        &mut self,
        model: &mut M,
        prefix: &mut P,
        conn: &mut Conn,
        (samples, image_ready): (mpsc::Receiver<MemoryReport>, mpsc::Receiver<u64>),
        timeline: Option<&ServeTimeline>,
    ) -> Result<()> {
        let chunk = model.chunk_tokens();
        let limits = ModelLimits::of(model);
        ensure!(chunk > 0, "the model's prefill grid is 0 tokens");
        let replay = model.prefix_replay_tokens();
        let lookback = model.image_row_lookback();
        let shared = self.memory.refreshed.clone();
        let mut next_sample = Instant::now() + MEMORY_REFRESH;
        let mut sample_id = 0;
        let mut missed_sample = false;
        let mut given_back: Option<GiveBack> = None;
        // Whether the budget is from after the last work, and whether one was asked for since.
        let mut fresh = true;
        let mut asked = true;
        loop {
            let trace = TickTrace::new(timeline, self.set.t + 1);
            let schedule = trace.phase("serve_schedule", None, 0);
            self.take_requeued();
            self.drain();
            // A follower handles the sample only between ticks; this never overlaps a prefix restore or step.
            let idle = self.set.seqs.is_empty() && self.admitting.is_empty();
            if idle {
                self.cache_level = 0;
            }
            // Rank 0 alone decides, from the budget both ranks agreed on, so both do the same.
            let now = Instant::now();
            let waiting = !self.queue.is_empty();
            let wanted = idle && self.give_back_helps(given_back, now);
            // An older budget would hide what the give-back gains: then a sample without one comes first.
            fresh &= idle;
            asked &= idle;
            let give_back = wanted && fresh;
            // Trimming the MLX cache slows the next prompts down, so what a give-back gains is counted first.
            let trim = (idle && fresh && !wanted)
                .then(|| self.trim_limit(replay, now))
                .flatten();
            // A request that waits for memory gets a sample as soon as the engine is idle, before anything else starts.
            let short = !asked && self.queue.iter().any(|job| job.short.is_some());
            // A request that arrived since the last sample and needs the memory does not wait for the next one.
            let at_once = wanted && waiting || trim.is_some() || short;
            let due = std::mem::take(&mut self.sample_now) || now >= next_sample || at_once;
            if idle && (self.open || waiting) && due {
                sample_id += 1;
                (asked, self.last_ask) = (true, now);
                let deadline = now + MEMORY_REPLY_TIMEOUT;
                conn.send_with_timeout(
                    &Control::SampleMemory {
                        id: sample_id,
                        give_back,
                        trim: trim.unwrap_or(0),
                    },
                    MEMORY_REPLY_TIMEOUT,
                )?;
                if let Some(limit) = trim {
                    let from = self.memory.snapshot().guard.cache;
                    tracing::info!(from, to = limit, "trimming the MLX cache for a request");
                    self.next_trim = now + TRIM_INTERVAL;
                    // The sample below replaces this. Without rank 1's answer it stays: that rank may have trimmed.
                    self.credit_only_what_the_level_keeps(limit);
                    model.trim_cache(limit);
                }
                let before = self.memory.snapshot().guard.available;
                if give_back {
                    given_back = Some(GiveBack {
                        at: now,
                        raised: 0,
                        in_a_row: made(given_back, now) + u32::from(waiting),
                    });
                    model.give_back_file_cache();
                }
                let local = model
                    .idle_available()?
                    .context("memory sampling is not configured on rank 0")?;
                let local_steady = model.idle_steady()?;
                let local_cache = model.idle_cache()?;
                let local_free = model.idle_prefix_free()?;
                if let Some(peer) = memory_reply(&samples, sample_id, deadline) {
                    self.ended_inserts.store(0, Ordering::Relaxed);
                    self.samples += 1;
                    let available = local.min(peer.available);
                    shared.available.store(available, Ordering::Relaxed);
                    shared
                        .steady
                        .store(local_steady.min(peer.steady), Ordering::Relaxed);
                    shared
                        .cache
                        .store(local_cache.max(peer.cache), Ordering::Relaxed);
                    shared
                        .prefix_free
                        .store(local_free.max(peer.prefix_free), Ordering::Relaxed);
                    shared.kept.store(u64::MAX, Ordering::Relaxed);
                    fresh = true;
                    if give_back && let Some(g) = &mut given_back {
                        g.raised = available.saturating_sub(before);
                    }
                    // The budget turned out short only now (the last one was from before the work that filled the file
                    // cache), or is still short after a give-back that paid: once more before anything is admitted. The
                    // rest of a burst arrived meanwhile. The same when only a trim is left to try.
                    self.drain();
                    if self.give_back_helps(given_back, now)
                        || self.trim_limit(replay, now).is_some()
                    {
                        next_sample = Instant::now();
                        continue;
                    }
                } else {
                    // Not again at once: each try can take the whole timeout.
                    given_back = Some(GiveBack {
                        at: now,
                        raised: 0,
                        in_a_row: 0,
                    });
                    self.next_trim = now + TRIM_INTERVAL;
                    if !missed_sample {
                        missed_sample = true;
                        tracing::warn!(
                            "rank 1 did not report idle memory in time; keeping the last budget and retrying later"
                        );
                    }
                }
                next_sample = Instant::now() + MEMORY_REFRESH;
            }
            // Wait for work once nothing runs and the last ends' token digests went out (docs/design.md section 4,
            // "Engine determinism").
            if idle && self.queue.is_empty() && self.set.ended.is_empty() {
                self.went_idle();
                if !self.open {
                    break;
                }
                let wait = next_sample.saturating_duration_since(Instant::now());
                match self.rx.recv_timeout(wait) {
                    Ok(c) => self.command(c),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => self.open = false,
                }
                continue;
            }
            let admission = trace.start();
            let admit = self.admit(prefix, replay, lookback, limits.image_token)?;
            if !admit.is_empty() {
                admission.end("serve_admit", admit.len() as u64, 0);
                if let Some(g) = &mut given_back {
                    g.raised = 0;
                }
            }
            let cancel: Vec<u64> = self
                .set
                .seqs
                .iter()
                .filter(|s| s.side.cancel_requested || s.side.events.is_closed())
                .map(|s| s.req.id)
                .collect();
            let views: Vec<View> = self
                .set
                .seqs
                .iter()
                .filter(|s| !cancel.contains(&s.req.id))
                .map(|s| View {
                    ord: s.side.ord,
                    id: s.req.id,
                    image: s.image,
                    prefill: matches!(s.phase, Phase::Prefill).then(|| s.fill()),
                    plain: matches!(s.phase, Phase::Plain { .. }),
                    urgent: s.req.priority < 0,
                })
                .chain(self.admitting.iter().zip(&admit).map(|(s, a)| View {
                    ord: s.side.ord,
                    id: s.side.id,
                    image: a.images.is_some(),
                    prefill: Some(Fill {
                        image: a.images.is_some(),
                        started: false,
                        plan: a.plan.tokens,
                        have: 0,
                        ctx: a.request.prompt.len() - 1,
                        origin: None,
                    }),
                    plain: false,
                    urgent: a.request.priority < 0,
                }))
                .collect();
            let target = self.target.filter(|_| !self.unpace.load(Ordering::Relaxed));
            let batching = if target.is_some() {
                Batching {
                    prefill_max: 1,
                    paced: true,
                    ..self.batching
                }
            } else {
                self.batching
            };
            let (work, last) = sched::schedule(&views, self.last_pick, chunk, batching);
            // A tick with nothing to do is sent only to carry the token digests of the sequences the last tick
            // ended (docs/design.md section 4, "Engine determinism"); it rests no gap and leaves the pacer alone.
            let flush = admit.is_empty() && cancel.is_empty() && work == Work::Idle;
            if flush && self.set.ended.is_empty() {
                if self.set.seqs.is_empty() && !self.queue.is_empty() {
                    // Only requests waiting for memory get here, short ones, one with a negative priority or one that needs a
                    // new idle sample: wait for a command or that sample instead of spinning.
                    self.went_idle();
                    match self.rx.recv_timeout(IDLE_POLL) {
                        Ok(c) => self.command(c),
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            self.open = false;
                            std::thread::sleep(IDLE_POLL);
                        }
                    }
                }
                continue;
            }
            self.last_pick = last;
            let decoding = views.iter().filter(|v| v.prefill.is_none()).count();
            let count = |n: usize| u16::try_from(n).unwrap_or(u16::MAX);
            let load = TickLoad {
                key: Key {
                    decoding: count(decoding),
                    prefilling: count(views.len() - decoding),
                    throttle: target,
                },
                queued: count(self.queue.len()),
                unit: Unit::of(&work),
            };
            self.boundary(Instant::now(), load, &cancel);
            let governor = self.governor.clone();
            let gap_us = if flush {
                0
            } else {
                self.pacer
                    .decide(target.is_some(), || lock_governor(&governor).ratio())
            };
            schedule.end(admit.len() as u64, cancel.len() as u64);
            let digest = trace.start();
            let current_digest = self.set.digest();
            digest.end("serve_digest", 0, 0);
            let ahead = self.line_up(&admit, &cancel, &work, chunk, lookback);
            let tick = Tick {
                t: self.set.t + 1,
                digest: current_digest,
                admit,
                cancel,
                work,
                gap_us,
                throttle: Throttle { watts: target },
                cache_limit: self.memory.ledger.guard.cache_limit(self.cache_level),
                ahead,
            };
            check_tick(&self.set, &tick, chunk, limits, trace)?;
            let with_images = tick.admit.iter().any(|a| a.image_bytes.is_some());
            let msg = Control::Tick(tick);
            let send = trace.start();
            if with_images {
                conn.send_with_timeout(&msg, control::IMAGE_IO_TIMEOUT)?;
            } else {
                conn.send(&msg)?;
            }
            send.end("serve_control_send", 0, 0);
            let Control::Tick(tick) = msg else {
                unreachable!()
            };
            if with_images {
                for local in &self.admitting {
                    if let Some(rows) = local.image.as_ref().and_then(|i| i.request.rows()) {
                        conn.send_admitted_image(tick.t, local.side.id, rows)?;
                    }
                }
                let ready = image_ready
                    .recv_timeout(control::IMAGE_IO_TIMEOUT)
                    .with_context(|| format!("waiting for image ready at tick {}", tick.t))?;
                ensure!(
                    ready == tick.t,
                    "image ready for tick {ready}, expected {}",
                    tick.t
                );
            }
            let sides = std::mem::take(&mut self.admitting);
            let pace = target.map(|w| self.prefill_pace(w));
            model.read_ahead(&tick.ahead);
            apply_tick(model, prefix, &mut self.set, &tick, sides, pace, trace)?;
            if let Work::Prefill { id, tokens: 0, .. } = tick.work {
                self.reprice_restore(id, replay, lookback)?;
            }
            if target.is_some() && matches!(tick.work, Work::Prefill { .. }) {
                self.pacer.restart();
            }
        }
        conn.send(&Control::Shutdown)
    }

    /// After a fatal error: fail everything accepted and everything submitted from now on.
    fn fail(&mut self, dead: &Dead, why: &str) {
        let mut d = lock(dead);
        *d = Some(why.to_string());
        let running = self.set.seqs.drain(..).map(|Seq { side, .. }| side);
        let admitting = self.admitting.drain(..).map(|Admitting { side, .. }| side);
        for s in running.chain(admitting) {
            let _ = s.events.send(stopped(s.id, why));
        }
        self.take_requeued();
        for j in self.queue.drain(..) {
            j.stopped(why);
        }
        while let Ok(c) = self.rx.try_recv() {
            if let Cmd::Submit(j) = c {
                j.stopped(why);
            }
        }
    }
}

/// Rank 0: the Hello exchange over `ctl` (connected to rank 1), then serve `inbox` until every
/// [`EngineHandle`] is dropped and the accepted requests have ended; then `Shutdown` rank 1. Run it on the
/// rank's MLX thread. On error, every request accepted or submitted later ends with `Event::Error`. Rank 1's
/// reports are read on a thread of their own from the Hello on ([`control::read_reports`]); at the end rank 0
/// stops writing (rank 1 sees the end of the channel), and the reader ends once rank 1 closes its end.
/// On a fatal error close both halves: an image tick may be waiting for a frame or report.
pub fn run_leader<M: StepModel, P: PrefixCache<M::Cache>>(
    model: &mut M,
    prefix: &mut P,
    ctl: TcpStream,
    hello: &Hello,
    inbox: Inbox,
) -> Result<()> {
    let Inbox {
        rx,
        dead,
        images,
        unpace,
        throttle,
        power,
        max_sequences,
        priority_slots,
        memory,
        patience,
        dspark_batch_from,
        prefill_batch_from,
        prefill_batch_rows,
        timeline,
    } = inbox;
    let peer = PeerPower::default();
    let limits = ModelLimits::of(model);
    let mut leader = Leader {
        rx,
        open: true,
        queue: VecDeque::new(),
        requeued: Requeued::default(),
        set: Set::new(),
        admitting: Vec::new(),
        line: Vec::new(),
        images,
        max_sequences: max_sequences.get(),
        priority_slots,
        memory,
        batching: Batching {
            max: limits.decode,
            spec_from: dspark_batch_from,
            spec_max: limits.spec,
            prefill_from: prefill_batch_from,
            prefill_max: limits.prefill,
            prefill_rows: prefill_batch_rows.min(model.chunk_tokens()),
            paced: false,
        },
        next_ord: 0,
        last_pick: Picks::default(),
        unpace,
        throttle,
        target: None,
        last_throttle: None,
        governor: Arc::new(Mutex::new(Governor::new(power, peer.clone()))),
        pacer: Pacer::default(),
        meter: Meter::new(),
        cache_level: 0,
        ended_inserts: Arc::default(),
        sample_now: false,
        patience,
        samples: 0,
        last_ask: Instant::now(),
        next_trim: Instant::now(),
    };
    let r = Conn::new(ctl).and_then(|mut conn| {
        let r = (|| {
            control::hello_leader(&mut conn, hello)?;
            let reports = control::read_reports(conn.report_reader()?, peer)?;
            tracing::info!(
                max_sequences = leader.max_sequences,
                dspark_batch_from = leader.batching.spec_from,
                prefill_batch_from = leader.batching.prefill_from,
                prefill_batch_rows = leader.batching.prefill_rows,
                max_spec_batch = leader.batching.spec_max,
                max_batch = leader.batching.max,
                "rank 0 engine running"
            );
            leader.serve(model, prefix, &mut conn, reports, timeline.as_ref())
        })();
        conn.shutdown(if r.is_err() {
            Shutdown::Both
        } else {
            Shutdown::Write
        });
        r
    });
    if let Err(e) = &r {
        leader.fail(&dead, &format!("{e:#}"));
    }
    r
}

// ---- Rank 1 ----

/// Rank 1's side of a running sequence: its root `engine` span.
struct FollowerSeq {
    span: Span,
}

impl SeqSide for FollowerSeq {
    fn enter(&self) -> Entered {
        Entered {
            _span: self.span.clone().entered(),
            _ctx: None,
        }
    }

    fn ended(self, _trace: TickTrace<'_>, _done: Event, _image: Option<ImageRows>) {}
}

/// Check the whole bundle before the first allocation. Cancels are applied after the ACK, so
/// their sidecars still count here.
fn check_receive_budget<M: StepModel>(set: &Set<M, FollowerSeq>, tick: &Tick) -> Result<()> {
    let held = set
        .seqs
        .iter()
        .filter_map(|s| s.image_rows.as_ref())
        .map(|i| i.request.heap_bytes());
    let advertised = tick.admit.iter().filter_map(|a| a.image_bytes);
    held.chain(advertised)
        .try_fold(0u64, |total, bytes| {
            total
                .checked_add(bytes)
                .filter(|&n| n <= MAX_LIVE_IMAGE_BYTES)
                .context("live projected image byte budget exceeded on rank 1")
        })
        .map(|_| ())
}

/// Rank 1: the Hello exchange over `ctl` (connected to rank 0), then run the ticks rank 0 sends, each checked against
/// this rank's own set first (docs/design.md section 4, "Engine determinism"), until `Shutdown` or the channel closes
/// with no sequence running. Run it on the rank's MLX thread. A separate thread sends idle memory and optional power
/// reports after Hello ([`control::write_reports`]); text ticks don't wait for reports. Image admissions require a
/// ready report after all of the tick's projected rows have been checked and received. `timeline` is this rank's opt-in
/// serving trace.
pub fn run_follower<M: StepModel, P: PrefixCache<M::Cache>>(
    model: &mut M,
    prefix: &mut P,
    ctl: TcpStream,
    hello: &Hello,
    power: Option<PowerSource>,
    timeline: Option<&ServeTimeline>,
) -> Result<()> {
    let mut conn = Conn::new(ctl)?;
    let end = conn.try_clone_stream()?;
    let r = (|| {
        control::hello_follower(&mut conn, hello)?;
        let reports = control::write_reports(conn.try_clone_stream()?, power)?;
        tracing::info!("rank 1 engine running");
        let chunk = model.chunk_tokens();
        let limits = ModelLimits::of(model);
        ensure!(chunk > 0, "the model's prefill grid is 0 tokens");
        let mut set: Set<M, FollowerSeq> = Set::new();
        loop {
            let trace = TickTrace::new(timeline, set.t + 1);
            let recv = trace.start();
            match conn.recv()? {
                Recv::Msg(Control::Tick(tick)) => {
                    recv.end("serve_control_recv", 0, 0);
                    check_tick(&set, &tick, chunk, limits, trace)?;
                    let with_images = tick.admit.iter().any(|a| a.image_bytes.is_some());
                    if with_images {
                        check_receive_budget(&set, &tick)?;
                    }
                    let mut sides = Vec::with_capacity(tick.admit.len());
                    for a in &tick.admit {
                        let image = if let Some(spans) = &a.images {
                            // check_tick validated the whole layout against the prompt; the frame carries a subset
                            // of its spans (the ones sent with rows), whose placeholders that check covered.
                            let ctx = image_ctx_len(&a.request.prompt)?;
                            let layout = ImageLayout::new(ctx, spans.clone())?;
                            let rows = match a.image_bytes {
                                Some(bytes) => Some(conn.recv_admitted_image(
                                    tick.t,
                                    a.request.id,
                                    ctx,
                                    bytes,
                                    |sub| check_subset(&layout, sub),
                                )?),
                                None => None,
                            };
                            Some(ImageRows {
                                request: ImageRequest::new(layout, rows)?,
                                _permit: None,
                            })
                        } else {
                            None
                        };
                        sides.push(Admitting {
                            image,
                            side: FollowerSeq {
                                span: obs::follower_span(a.request.id, a.throttle.watts),
                            },
                        });
                    }
                    if with_images {
                        reports
                            .try_send(Report::ImageReady { t: tick.t })
                            .map_err(|e| {
                                anyhow::anyhow!("reporting image ready at tick {}: {e}", tick.t)
                            })?;
                    }
                    // Rank 1's own gaps are never used (every rank rests rank 0's): 0.
                    let pace = tick.throttle.watts.map(|watts| PrefillPace {
                        watts,
                        gap: Arc::new(|_| Duration::ZERO),
                    });
                    model.read_ahead(&tick.ahead);
                    apply_tick(model, prefix, &mut set, &tick, sides, pace, trace)?;
                }
                Recv::Msg(Control::SampleMemory {
                    id,
                    give_back,
                    trim,
                }) => {
                    ensure!(
                        set.seqs.is_empty(),
                        "memory sample requested with live sequences after tick {}",
                        set.t
                    );
                    if trim > 0 {
                        model.trim_cache(trim);
                    }
                    if give_back {
                        model.give_back_file_cache();
                    }
                    let available = model
                        .idle_available()?
                        .context("memory sampling is not configured on rank 1")?;
                    let steady = model.idle_steady()?;
                    let cache = model.idle_cache()?;
                    let prefix_free = model.idle_prefix_free()?;
                    // If the writer is busy or closed, rank 0 keeps its previous budget.
                    let _ = reports.try_send(Report::Memory(MemoryReport {
                        id,
                        available,
                        steady,
                        cache,
                        prefix_free,
                    }));
                }
                Recv::Msg(Control::Shutdown) => {
                    ensure!(
                        set.seqs.is_empty(),
                        "desync at shutdown after tick {}: {} sequences still running here",
                        set.t,
                        set.seqs.len()
                    );
                    return Ok(());
                }
                Recv::Msg(Control::Hello(_)) => bail!("unexpected hello after the handshake"),
                Recv::Eof => {
                    ensure!(
                        set.seqs.is_empty(),
                        "rank 0 closed the control channel mid-request"
                    );
                    return Ok(());
                }
            }
        }
    })();
    let _ = end.shutdown(Shutdown::Both);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(id: u64, priority: i32) -> Job {
        let (events, _) = unbounded_channel();
        Job {
            req: Request {
                id,
                prompt: vec![1],
                params: SamplingParams {
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: 0,
                    max_tokens: 1,
                    stop_token_ids: vec![],
                    logprobs: false,
                    top_logprobs: 0,
                    ignore_eos: false,
                },
                priority,
            },
            events,
            ctx: None,
            queued: Instant::now(),
            reply: None,
            plan: None,
            short: None,
            waited: Duration::ZERO,
            requeued: None,
            image: None,
        }
    }

    fn ids(q: &VecDeque<Job>) -> Vec<u64> {
        q.iter().map(|j| j.req.id).collect()
    }

    #[test]
    fn the_queue_orders_by_priority_and_a_requeued_request_goes_ahead_of_its_equals() {
        let mut q = VecDeque::new();
        for (id, p) in [(1, 5), (2, 0), (3, -1), (4, 0), (5, -1), (6, -5)] {
            let at = queue_position(&q, p, None);
            q.insert(at, job(id, p));
        }
        let requeue = |q: &mut VecDeque<Job>, id, p, ord| {
            let at = queue_position(q, p, Some(ord));
            let mut j = job(id, p);
            j.requeued = Some(ord);
            q.insert(at, j);
        };
        assert_eq!(ids(&q), [6, 3, 5, 2, 4, 1], "priority, then arrival");
        // Admitted before the waiting -1s: ahead of them, behind the -5.
        requeue(&mut q, 7, -1, 20);
        assert_eq!(ids(&q), [6, 7, 3, 5, 2, 4, 1]);
        // Several requeued ones keep their admission order, whatever order they come back in.
        requeue(&mut q, 10, -1, 30);
        requeue(&mut q, 11, -1, 10);
        assert_eq!(ids(&q), [6, 11, 7, 10, 3, 5, 2, 4, 1]);
        // Alone in its priority, or the most urgent: nothing to pass.
        // A request requeued again keeps its key (20 here, however many runs it has had): it stays ahead of later ones.
        q.remove(1); // The requeued 11 is admitted again ...
        requeue(&mut q, 11, -1, 10); // ... and fails again: same key, same place.
        assert_eq!(ids(&q), [6, 11, 7, 10, 3, 5, 2, 4, 1]);
        requeue(&mut q, 8, -9, 5);
        requeue(&mut q, 9, 9, 6);
        assert_eq!(ids(&q), [8, 6, 11, 7, 10, 3, 5, 2, 4, 1, 9]);
    }
}
