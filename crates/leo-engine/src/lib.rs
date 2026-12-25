//! leo-engine: the rank-symmetric request loop (docs/design.md section 4, "Engine determinism").
//!
//! The types below are shared with leo-server (rank 0 HTTP) and leo-rank. The loop, the control channel,
//! sampling and the prefix cache are implemented in this crate's other modules:
//! - [`control`]: the rank 0 → rank 1 TCP control channel (framing, [`Control`], [`Tick`], [`Hello`]);
//! - [`engine`]: the loop over the set of running sequences, [`run_leader`] (rank 0, behind an [`EngineHandle`])
//!   and [`run_follower`] (rank 1);
//! - [`guard`]: the prefill memory guard rank 0 applies before a request is queued (and its admission ledger);
//! - [`model`]: the [`StepModel`] the loop drives (leo-rank adapts leo-model's `Model` to it);
//! - [`pacer`]: power control under the engine's [`Throttle`]: the PI controller and the gaps;
//! - [`prefix`]: the [`PrefixCache`] trait and [`NoCache`];
//! - [`sampling`]: greedy and temperature/top-p sampling, logprobs;
//! - `sched`: rank 0's admission and tick policy;
//! - [`vision`]: image spans of a request and their projected rows ([`vision::ImageRequest`]: the layout and the
//!   rows of some of its spans, [`Engine::submit_image_checked`]);
//! - [`vision_cache`]: the byte-bounded LRU [`VisionCache`] of projected rows by image identity (separate from the
//!   KV prefix cache).
//!
//! Observability: a request submitted with its [`leo_obs::request::Ctx`] ([`Engine::submit_checked`]) gets its
//! engine spans under the request's span and rank 0's part of its `requests` row, plus `decode_blocks` rows
//! (module `obs`, [`BLOCK_TOKENS`]) and `stream_segments` rows (its decode speed by live concurrency). Rank 0 also
//! writes the engine's `load_intervals` rows (module `load`: aggregate decode and prefill throughput, live
//! concurrency). Rank 1 has no request context: its spans are roots carrying the request id, and it writes no rows.

use serde::{Deserialize, Serialize};
use std::{future::Future, pin::Pin};
use tokio::sync::mpsc::UnboundedReceiver;

pub mod control;
pub mod engine;
pub mod guard;
mod load;
pub mod model;
mod obs;
pub mod pacer;
pub mod prefix;
pub mod sampling;
mod sched;
pub mod timeline;
pub mod vision;
pub mod vision_cache;

pub use control::{
    Admit, Ahead, Control, Hello, PhaseCode, PrefixPlan, SetDigest, Throttle, Tick, TokenDigest,
    Work,
};
pub use engine::{
    DEFAULT_DSPARK_BATCH_FROM, DEFAULT_MAX_SEQUENCES, DEFAULT_PREFILL_BATCH_FROM,
    DEFAULT_PREFILL_BATCH_ROWS, DEFAULT_PRIORITY_SLOTS, EngineHandle, Inbox, ThrottleSource,
    channel, run_follower, run_leader,
};
pub use guard::{
    Calibration, DeepStep, GaveUp, LADDER, Ledger, MemoryGuard, Offer, OldPrice, Parts, Patience,
    Prefill, Refusal, STEPS, Together, Verdict,
};
pub use model::{Logits, PrefillRow, RowPick, SpecRow, StepModel};
pub use obs::BLOCK_TOKENS;
pub use pacer::{PowerSource, PrefillPace};
pub use prefix::{Hit, NoCache, PrefixCache};
pub use sched::SOLO_SLICE_CHUNKS;
pub use vision_cache::VisionCache;

/// The id of request `id` in rows and spans: `<run>/<id>` (`leo_obs::set_context`'s run), or `<id>` without a run.
/// Rank 0 and rank 1 share the run id, so the ranks' spans of one request carry the same id.
pub fn request_id(id: u64) -> String {
    let run = leo_obs::context().run;
    if run.is_empty() {
        id.to_string()
    } else {
        format!("{run}/{id}")
    }
}

/// Hard limit on how many alternatives a request can ask for per token.
pub const MAX_TOP_LOGPROBS: u16 = 256;

/// Sampling parameters of one request. Greedy when `temperature == 0.0`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub max_tokens: u32,
    pub stop_token_ids: Vec<u32>,
    pub logprobs: bool,
    /// Number of alternatives. The engine collects them only when this is greater than one.
    pub top_logprobs: u16,
    pub ignore_eos: bool,
}

/// One generation request: an already-encoded prompt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Request {
    pub id: u64,
    pub prompt: Vec<u32>,
    pub params: SamplingParams,
    /// Queue priority: lower is served earlier, FIFO within a priority (docs/design.md section 4, "Several requests in
    /// flight"). A negative value also admits past `max_sequences` (up to `priority_slots`) and runs ahead of the other
    /// requests' work.
    pub priority: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// EOS or a stop token id.
    Stop,
    /// `max_tokens` reached.
    Length,
    /// Cancelled (client disconnect or a stop string decided on rank 0).
    Cancelled,
}

/// What the engine reports for a request, in order: tokens, then exactly one `Done` or `Error`.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Token {
        id: u64,
        step: u32,
        token: u32,
        logprob: Option<f32>,
        /// Raw (token id, logprob) alternatives, descending by logprob; empty when not collected.
        top: Vec<(u32, f32)>,
    },
    Done {
        id: u64,
        reason: FinishReason,
        prompt_tokens: u32,
        completion_tokens: u32,
        /// Leading prompt tokens restored from the prefix cache instead of prefilled.
        cached_tokens: u32,
    },
    Error {
        id: u64,
        msg: String,
    },
}

/// A checked submission's stream or standalone memory refusal, with the cold limit at the decision.
pub struct Submission {
    pub events: Result<UnboundedReceiver<Event>, Refusal>,
    pub max_prompt_tokens: Option<u32>,
}

pub type CheckedSubmit<'a> = Pin<Box<dyn Future<Output = Submission> + Send + 'a>>;

fn submission_error(id: u64, msg: impl Into<String>) -> Submission {
    let (tx, events) = tokio::sync::mpsc::unbounded_channel();
    let _ = tx.send(Event::Error {
        id,
        msg: msg.into(),
    });
    Submission {
        events: Ok(events),
        max_prompt_tokens: None,
    }
}

/// The engine as rank 0's HTTP server sees it. Implemented by the real engine and by test fakes.
pub trait Engine: Send + Sync {
    /// Submit if the request fits on its own, with the prefix-cache hit its prompt gets; it may still wait in the
    /// queue for other requests to finish. An engine may let one that does not fit wait for memory before it decides
    /// ([`Patience`]); dropping the future takes the request back. The engine fills its part of the request's `requests`
    /// row and span in `ctx`, and holds `ctx` until the request ends.
    fn submit_checked(&self, r: Request, ctx: leo_obs::request::Ctx) -> CheckedSubmit<'_>;
    /// Submit an expanded prompt with its image layout and the projected rows of some of its spans. A supporting
    /// engine applies the same checked admission as for text and the prefix cache keyed by the images; when the hit
    /// it can take does not cover the spans sent without rows, the stream's only event is the
    /// [`vision::ROWS_NEEDED`] error ([`vision::is_rows_needed`]), and the caller resubmits once with every span's rows.
    /// The first poll takes the images under the engine's own budget.
    /// The default, for engines that take text only, answers with an error.
    fn submit_image_checked(
        &self,
        r: Request,
        images: vision::ImageRequest,
        ctx: leo_obs::request::Ctx,
    ) -> CheckedSubmit<'_> {
        drop((images, ctx));
        Box::pin(async move { submission_error(r.id, "engine does not support image requests") })
    }
    /// The longest cold text prompt that memory allows, before reserving completion tokens; at most the model's context.
    /// `None` (the default) means this engine does not report a limit; `Some(0)` means no nonempty prompt fits.
    fn max_prompt_tokens(&self) -> Option<u32> {
        None
    }
    /// Cancel a request; its stream ends with `Done { reason: Cancelled }`.
    fn cancel(&self, id: u64);
}
