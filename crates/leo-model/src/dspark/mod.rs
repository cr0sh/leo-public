//! DSpark speculative decoding (docs/dspark.md): the draft, the verify block and rollback, and the cycle driver
//! [`Cycle`] that glues them.
//!
//! # The cycle driver
//!
//! One [`Cycle`] per request (greedy, or sampled), owned by the caller; both ranks make the same calls with the
//! same arguments, and every host decision below is a function of replicated values (the verify packet, the keep
//! count, the history, the limits), so the ranks stay bit-identical with no extra exchange.
//!
//! ```text
//! impl Model {
//!     pub fn decode_lazy_taps(&self, token: &Array, cache: &mut Cache, comm: &dyn Collective)
//!         -> Result<(Logits, Array)>;   // + taps bf16 [1, 1, 3·dim]
//! }
//! pub struct Limits<'a> { pub max_emit: usize, pub stop: &'a dyn Fn(u32) -> bool }
//! pub struct Emitted { pub tokens: Vec<u32>, pub logprobs: Vec<f32>, pub ended: bool }
//! pub struct CycleRecord { pub rows, pub depth, pub accepted, pub accepted_in_graph: usize,
//!                          pub prepared, pub adopted, pub exact, pub copy: bool, pub ms: f64,
//!                          pub conf: Vec<f32>, pub head: Vec<f32>, pub survival: bool,
//!                          pub call_rows, pub call_streams, pub others, pub call_draft_rows: usize }
//! pub enum Sampling { Greedy, Sampled { temperature: f32, top_p: f32, rng: ChaCha20Rng } }
//! pub struct Policy { pub depth: usize, pub survival: bool }   // From<usize>: survival true
//! impl Cycle {
//!     pub fn start(m: &Model, d: &Draft, cache: &mut Cache, prompt: &[u32], prompt_taps: &[(i64, Array)],
//!                  policy: impl Into<Policy>, biases: &[(u32, f32)], sampling: Sampling, comm: &dyn Collective)
//!         -> Result<Cycle>;
//!     pub fn start_with_top(/* start's arguments */, top: bool, comm: &dyn Collective) -> Result<Cycle>;
//!     pub fn join(m: &Model, d: &Draft, cache: &Cache, prompt: &[u32], prompt_taps: &[(i64, Array)],
//!                 policy: impl Into<Policy>, biases: &[(u32, f32)], sampling: Sampling) -> Result<Cycle>;
//!     pub fn from_parts(d: &Draft, rings: Rings, taps: &Array, next_main: &Array, history: Vec<u32>,
//!                       policy: impl Into<Policy>, biases: &[(u32, f32)], sampling: Sampling, comm: &dyn Collective)
//!         -> Result<Cycle>;
//!     pub fn step(&mut self, m: &Model, d: &Draft, cache: &mut Cache, lim: &Limits, comm: &dyn Collective)
//!         -> Result<Emitted>;
//!     pub fn step_batch(streams: &mut [CycleStream], m: &Model, d: &Draft, comm: &dyn Collective)
//!         -> Result<Vec<Result<Emitted>>>;   // CycleStream { cycle, cache, lim }
//!     pub fn step_batch_timed(streams: &mut [CycleStream], m: &Model, d: &Draft, comm: &dyn Collective)
//!         -> Result<(Vec<Result<Emitted>>, BatchTimes)>;
//!     pub fn records(&self) -> &[CycleRecord];
//!     pub fn rule(&self) -> &'static str;
//!     pub fn keep_top_rows(&mut self) -> Result<()>;   // a joined cycle's `top`
//!     pub fn take_top_rows(&mut self) -> Vec<Array>;   // f32 [V] per emitted token since the last call
//! }
//! ```
//!
//! **Top rows** ([`Cycle::start_with_top`], [`Cycle::keep_top_rows`]): the reporting rank of a request that asks for
//! top logprobs keeps, per emitted token, the log-probability row its logprob was taken from (the activation pick's
//! `logits − logsumexp`, the verify's gathered row), lazy, for [`Cycle::take_top_rows`]. Nothing else changes: the
//! rows are the graph's own (no extra collective or pick), only referenced. Refused with logit biases (the rows would
//! not be the model's raw distribution).
//!
//! **Activation** ([`Cycle::start`], §2.1): the cache holds `prompt[..n − 1]`; decode `prompt[n − 1]` with taps
//! (its greedy pick is `main_tok`), decode `main_tok` with taps (pick `next_main`); prime the rings with the
//! prefill's capture calls and the last prompt token's tap; draft the first block from `main_tok`'s tap and anchor
//! `next_main` ([`Cycle::from_parts`]). All lazy. The first [`Cycle::step`] reads and emits `main_tok` and
//! `next_main`.
//!
//! **Joining** ([`Cycle::join`]): a request that starts beside others in a batched call skips the activation's two
//! decodes. Only the rings are primed (with the prefill's capture calls), and `next_main` is the last prompt token, not
//! yet forwarded: the invariant of a verify cycle. Its first cycle verifies that token alone (K = 0, R = 1 row of the
//! call's ragged verify) and emits its pick `main_tok`; from there it runs the steps below like any cycle, drafting
//! its first block in step 4 or 9. Its record has depth 0 (the policy does not observe it).
//!
//! **One verify cycle** ([`Cycle::step`], §2.2). Invariant at its start: the rings' offset is the cache position and
//! `next_main` is the token at it, not yet forwarded.
//! 1. Width: at depth ≥ 2 read the block's keep count (host) and verify its first K = keep drafts; d1: K = 1. A
//!    context copy (step 9) is verified whole (K = depth), without the read.
//! 2. `Model::verify(next_main, drafts)`: R = K + 1 rows, lazy. One sampled stream's verify (R ≥ 2) also makes the
//!    ring keys of its R tap rows for step 4, while its gather exchanges the halves ([`verify::Beside`]); not in a copy
//!    cycle or while the rings fill, where step 4 prepares nothing.
//! 3. The emitted log-probabilities (the gathered rows at the targets), lazy; `async_eval(packet, lps)` (in a batched
//!    call one for all streams of a verify block).
//! 4. Prepared next block: `Draft::prepare` the next block from the in-graph m and anchor; `async_eval` it. Not on a
//!    copy cycle.
//! 5. One host read of the packet (and lps). `exact == 0`: `verify_fallback`, read again, drop the prepared block.
//! 6. Clamps: m ≤ max_emit − 1; the first stop token among `targets[..=m]` ends the request there.
//! 7. `Model::rollback(cache, stash, m)`, lazy.
//! 8. Emit `targets[..=m]` (= `drafts[..m]` and `targets[m]`) with their log-probabilities.
//! 9. Next drafts. A copy cycle's outcome goes to the copier (`observe`). The context copy ([`copy::ContextCopy`],
//!    a host prompt lookup over the committed tokens) proposes `min(room, depth)` tokens, room = the tokens left
//!    after this cycle − 1; only a copy of exactly `depth` tokens is taken. Then: no copy and m equals the in-graph
//!    m → adopt the prepared block; a copy → drop it, append the m + 1 committed taps to the rings (no draft) and
//!    verify the copy next; else, unless the request ended, append the m + 1 committed taps and draft from anchor
//!    `targets[m]`. `next_main = targets[m]`.
//! 10. Push the [`CycleRecord`]; the depth policy observes R and m.
//!
//! The cycle runs in phases: `begin` (steps 0–1: the depth, the uniforms, the drafts), the verify, `queue`
//! (step 3), `prepare` (step 4), the host read, `settle` (steps 5–9 but the after-read draft), `draft_after`,
//! `finish` (step 10). [`Cycle::step`] runs them for one request; [`Cycle::step_batch`] runs each phase for B
//! requests around ragged [`Model::verify_batch`] blocks (≤ 32 rows each), one batched draft pass for the prepared
//! blocks and one for the after-read drafts ([`Draft::prepare_batch`], [`Draft::draft_batch`]: entry i is the
//! stream's own draft, bit for bit with one stream and up to the rounding of the merged sums with several) and one
//! host read for all, with each request's calls in the same order as its own step's, so its RNG order and draw counts
//! are unchanged. A block holds up to `MAX_BATCH` consecutive streams; when their rows would pass 32, the call
//! verifies fewer drafts of its widest streams (one at a time, the later stream on a tie) until the block fits one
//! verify call, as a smaller keep count would: a second verify block costs about a block's fixed time more than the
//! trailing drafts are worth (served 6-stream cycles, two Macs, 2026-12-06, median: 32 rows 91 ms, 33 rows 114 ms).
//!
//! # Drafting by survival
//!
//! A sampled request of depth K ≥ [`survival::DEPTH`] (4) verifies the leading rows of its blocks whose estimated
//! survival is high enough ([`survival`]: from the draft's confidences and the checkpoint's confidence head, both
//! computed in the draft's graph and read with the keep count). How deep its blocks are and how high is enough follow
//! from the number of streams of the call that drafts them ([`survival::Rule`]): 4 deep in [`Cycle::step`] or a
//! [`Cycle::step_batch`] of one stream, 3 deep in a call of several, whose streams all count, also a greedy one or one in
//! its activation step. A context copy proposes that many tokens and is verified whole. Greedy requests and K < 4 are
//! ruled as below.
//!
//! **The rule travels with the block:** the call that drafts a block decides its depth and its width, the call that
//! verifies it does not. So the block a request drafted alone is verified 4 deep in the first call it shares, one of a
//! call of eight at that call's threshold in a call of seven, and one of a shared call 3 deep when its stream is alone
//! again. Nor does the row cap change a width that a shared call's rule gave: up to eight streams fit 32 rows with 3
//! drafts each, and the cap takes the rows beyond from wider blocks.
//!
//! The adaptive depth does not observe the cycles of these blocks and keeps its state across them.
//!
//! A block drafted alone at a temperature of at most 1 and without logit biases is drawn from a short list of entries per
//! row instead of the whole vocabulary ([`shortlist`]); one that a call of several streams drafts never is.
//!
//! # Adaptive depth
//!
//! Of the other requests: one at depth K ≥ 2 ([`adapt::Adapt`]) drops to depth 1 while its drafts pay less than d1's
//! would (its average tokens per cycle over its average cycle cost, from the measured cost by R, below d1's rate
//! estimated from K's first-draft acceptance) and probes depth K again after 32, 64, …, 512 depth-1 cycles. The policy
//! sees only each cycle's R and final m, replicated, so both ranks agree with no exchange. The depth
//! is decided at the start of a verify cycle: the cycle verifies the block drafted at the old depth (its record's
//! `depth`) and drafts the next one (prepared next block, after-read draft, context copy) at the new depth. A greedy
//! request's tokens may so differ from fixed-depth d5's, as d1's and d5's do (the verify rows' rounding classes
//! differ); `--decode d1` and plain decoding are unchanged.
//!
//! In [`Cycle::step_batch`] a stream's cycle is priced by what its rows cost the whole call (the call's total rows,
//! the batched draft pass) and weighed beside the tokens the other streams of the call emitted ([`adapt`], "In a
//! batch"); the inputs are the call's streams' R, final m and depth, in stream order. A call where one stream
//! verifies, and [`Cycle::step`], observe as above.
//!
//! # Speculative sampling
//!
//! With [`Sampling::Sampled`] every emitted token is distributed as plain sampling's (`softmax(logits / T)` in the
//! top-p nucleus: `probs`, [`sample::probs_rows`]), up to f32 rounding; the steps above are unchanged, the picks
//! differ:
//! - Activation: `main_tok` and `next_main` are drawn from `probs` of their (biased) logits; a non-finite row fails
//!   the first step.
//! - Draft: row j's draft is drawn from q_j = `probs` of its biased logits (Markov bias included), kept in
//!   `DraftBlock::probs`; the keep count (the keep rule) is computed from the log-probability rows as greedy.
//! - Verify: [`Model::verify_sampled`]: p = `probs` of the gathered rows, the packet of [`sample::spec_accept`] in
//!   the greedy layout (accept `a_j · q_j(x_j) < p_j(x_j)`, m the leading accepts, `targets[m]` the residual or
//!   bonus draw); its last slot is the rows' finite flag: 0 fails the step and ends the request (no fallback). A
//!   context copy's q is one-hot. The gathered rows are already replicated, so no extra collective.
//! - RNG order (one `next_u64` per uniform, [`sample::uniform`]): `start` takes `main_tok`'s, then `next_main`'s,
//!   then the first block's `depth` draft uniforms ([`Cycle::from_parts`] takes only the last). Each verify cycle
//!   takes, before any graph is built, `depth_c` accept uniforms (the depth of the block it verifies; the first K
//!   used), one residual / bonus uniform, and the next block's `depth_{c+1}` draft uniforms (for the prepared
//!   block or the after-read draft, whichever is used; a copy cycle's go unused): after c cycles
//!   2 + Σ_{i<c} (2 · depth_i + 1) + depth_c (depth_c: the next block's), whatever the outcomes. A joined request
//!   ([`Cycle::join`]) takes nothing at the start; its first cycle verifies a block of depth 0 (no accept uniforms;
//!   `main_tok` is drawn with the residual uniform, as the bonus of a block of K drafts): 2 fewer than the formula.
//! - The same seed under plain decoding and DSpark gives different (equally distributed) tokens.

pub mod adapt;
pub mod copy;
pub mod draft;
pub(crate) mod probe_replay;
pub mod sample;
pub mod shortlist;
pub mod survival;
pub mod verify;

#[cfg(test)]
pub(crate) mod tests;

use std::time::Instant;

use anyhow::{Result, anyhow, bail, ensure};
use leo_mlx::{Array, Dtype, async_eval, eval, ops};
use leo_tp::Collective;
use rand_chacha::ChaCha20Rng;

use crate::{Cache, Model, verify_traffic};
use adapt::Adapt;
use copy::ContextCopy;
use draft::{Draft, DraftBlock, DraftPick, DraftReq, PrepareReq, Rings};
pub(crate) use probe_replay::{ProbeBatch, ProbeInputs, ProbeVerify};
use shortlist::Shortlist;
use survival::Rule;
use verify::batch::MAX_BATCH_ROWS;
use verify::{SampledVerify, VerifyOut, VerifyStash, VerifyStream};

/// How a request picks its tokens.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // one per request; the RNG stays inline so the API takes it by value
pub enum Sampling {
    /// `temperature == 0`: the argmax (the reference runtime's cycle, bit for bit).
    Greedy,
    /// Speculative sampling: every emitted token is distributed as plain sampling's
    /// (`leo_engine::sampling::sample_at`: `softmax(logits / temperature)` in the top-`top_p` nucleus), not equal to
    /// it. `rng` is the request's (`leo_engine::sampling::rng(seed)`); the cycle takes its uniforms in a fixed
    /// order (module docs). `temperature` finite and > 0, `top_p` in (0, 1].
    Sampled {
        temperature: f32,
        top_p: f32,
        rng: ChaCha20Rng,
    },
}

impl Sampling {
    /// (temperature, top_p) when sampled.
    pub(crate) fn params(&self) -> Option<(f32, f32)> {
        match self {
            Sampling::Greedy => None,
            Sampling::Sampled {
                temperature, top_p, ..
            } => Some((*temperature, *top_p)),
        }
    }

    /// `n` uniforms of the request's RNG, one `next_u64` each (none when greedy).
    pub(crate) fn uniforms(&mut self, n: usize) -> Vec<f32> {
        match self {
            Sampling::Greedy => vec![],
            Sampling::Sampled { rng, .. } => (0..n).map(|_| sample::uniform(rng)).collect(),
        }
    }
}

/// How deep a request drafts, and by which rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    /// The depth K: 1 ..= the draft's block size.
    pub depth: usize,
    /// A sampled request of depth K ≥ [`survival::DEPTH`] drafts and verifies by [`survival`] (module docs, "Drafting by
    /// survival"); false keeps it on [`adapt`], for the measurement of the policy (`probe::spec_policy`).
    pub survival: bool,
}

impl From<usize> for Policy {
    fn from(depth: usize) -> Self {
        Self {
            depth,
            survival: true,
        }
    }
}

impl Policy {
    fn by_survival(&self, sampling: &Sampling) -> bool {
        self.survival && sampling.params().is_some() && self.depth >= survival::DEPTH
    }
}

/// What the measurement of the depth and width policy decides for one verify cycle in the policy's place
/// ([`Cycle::forced_step`]); context copies are off. Serving passes none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Forced {
    /// The depth of the block this cycle drafts.
    pub next_depth: usize,
    /// The drafts K it verifies, 1 ..= the depth of its block.
    pub width: usize,
    /// Read the draft's confidences (and keep count) before the verify is built, as serving does at depth ≥ 2.
    pub read: bool,
}

/// The uniforms of one sampled verify cycle, drawn before any graph is built: the accept draws (the first K are
/// used), the residual / bonus draw, the next block's draft draws.
#[derive(Clone)]
struct Draws {
    accept: Vec<f32>,
    residual: f32,
    draft: Vec<f32>,
}

/// The K drafts a cycle verifies.
#[derive(Clone)]
struct Proposed {
    /// u32 [K].
    drafts: Array,
    /// Their distributions f32 [K, V], sampled only.
    q: Option<Array>,
    /// They are a context copy.
    copy: bool,
    /// Their `max(lp)` and confidence-head logits, where the block has them (none at depth 1 or of a copy).
    conf: Vec<f32>,
    head: Vec<f32>,
}

impl Proposed {
    fn k(&self) -> usize {
        self.drafts.shape()[0] as usize
    }

    /// Verifies only the first `k` (≤ K) drafts: a narrower block, as a smaller keep count would give.
    fn trim(&mut self, k: usize) -> Result<()> {
        let have = self.k();
        ensure!(k <= have, "trimming {have} drafts to {k}");
        if k == have {
            return Ok(());
        }
        let first = |a: &Array| -> Result<Array> {
            let mut stop = a.shape();
            stop[0] = k as i32;
            ops::slice(a, &vec![0; stop.len()], &stop, &vec![1; stop.len()])
        };
        self.drafts = first(&self.drafts)?;
        self.q = self.q.as_ref().map(first).transpose()?;
        self.conf.truncate(k);
        self.head.truncate(k);
        Ok(())
    }
}

/// A verify cycle after [`Cycle::begin`]: the depth decided, the uniforms drawn, the drafts to verify.
#[derive(Clone)]
struct Pending {
    t0: Instant,
    /// The depth of the block verified.
    block_depth: usize,
    /// Sampled only.
    draws: Option<Draws>,
    proposed: Proposed,
    /// The copier may propose the next drafts (not in a [`Forced`] cycle).
    copies: bool,
    /// The rules of the block verified and of the next one, None for the adaptive depth.
    rules: [Option<Rule>; 2],
}

impl Pending {
    fn k(&self) -> usize {
        self.proposed.k()
    }

    /// The next block's draft uniforms (empty when greedy).
    fn draft_uniforms(&self) -> &[f32] {
        self.draws.as_ref().map_or(&[][..], |w| &w.draft)
    }
}

/// A verify cycle after [`Cycle::queue`]: the verify's outputs, its emitted log-probabilities f32 [R] (submitted with
/// the packet) and the prepared next block, if any.
struct Queued {
    p: Pending,
    out: VerifyOut,
    stash: VerifyStash,
    lps: Array,
    prepared: Option<DraftBlock>,
}

/// The draft a settled cycle still needs: from the committed taps bf16 [1, m + 1, 3 · dim], anchored at `anchor`,
/// with the cycle's draft uniforms.
struct AfterRead {
    taps: Array,
    anchor: u32,
    uniforms: Vec<f32>,
}

/// A verify cycle after [`Cycle::settle`]: what it emits, the after-read draft it needs, its record (time unset).
struct Settled {
    t0: Instant,
    emitted: Emitted,
    after: Option<AfterRead>,
    record: CycleRecord,
}

/// What one [`Cycle::step`] may emit.
pub struct Limits<'a> {
    /// Tokens this step may emit at most (≥ 1): the request's `max_tokens` minus the tokens already emitted.
    pub max_emit: usize,
    /// Stop tokens (EOS unless ignored, the request's stop ids): the first one emitted is the request's last token.
    pub stop: &'a dyn Fn(u32) -> bool,
}

/// One request of [`Cycle::step_batch`]: its cycle, its cache and this step's limits.
pub struct CycleStream<'a> {
    pub cycle: &'a mut Cycle,
    pub cache: &'a mut Cache,
    pub lim: &'a Limits<'a>,
}

/// The tokens of one [`Cycle::step`].
#[derive(Clone, Debug, PartialEq)]
pub struct Emitted {
    /// 1 ..= `max_emit` tokens, in order.
    pub tokens: Vec<u32>,
    /// Their log-probabilities, the request's logit biases applied (the verify's gathered rows − logsumexp).
    pub logprobs: Vec<f32>,
    /// `max_emit` reached or a stop token emitted: the cycle takes no further step.
    pub ended: bool,
}

/// One verify cycle, for reporting and cross-rank identity checks.
#[derive(Clone, Debug, PartialEq)]
pub struct CycleRecord {
    /// Verify rows R = K + 1.
    pub rows: usize,
    /// The depth of the block verified: 4 or 3 by [`survival`] (drafted alone, or in a call of several streams), else
    /// the request's depth, or 1 while the adaptive depth has dropped.
    pub depth: usize,
    /// The final accepted count m (after the clamps): m + 1 tokens emitted.
    pub accepted: usize,
    /// The verify's in-graph m (the fallback's when `exact` is false is in `accepted`).
    pub accepted_in_graph: usize,
    /// A next block was prepared before the read.
    pub prepared: bool,
    /// The prepared block was adopted (final m = in-graph m, no copy proposed).
    pub adopted: bool,
    /// The split-vocabulary targets were exact (false: the argmax fallback ran).
    pub exact: bool,
    /// The verified drafts were a context copy.
    pub copy: bool,
    /// Host wall time of the step, in milliseconds.
    pub ms: f64,
    /// Per-draft `max(lp)` for the first `k = rows - 1` drafts of a depth >= 2 non-copy block; empty at depth 1 or
    /// on context-copy cycles.
    pub conf: Vec<f32>,
    /// The confidence-head logits of the same drafts, for a block that has them ([`survival`]'s); else empty.
    pub head: Vec<f32>,
    /// The block verified was drafted by [`survival`].
    pub survival: bool,
    /// The verify rows of the call the cycle ran in: Σ R over its verifying streams ([`Cycle::step_batch`]; `rows`
    /// alone).
    pub call_rows: usize,
    /// The streams that verified in that call (1 alone).
    pub call_streams: usize,
    /// The tokens (m + 1) the other streams of the call emitted (0 alone).
    pub others: usize,
    /// The call's draft rows: Σ the next blocks' depths over its verifying streams (this request's alone).
    pub call_draft_rows: usize,
}

/// Host wall time of one [`Cycle::step_batch_timed`] call by phase, ms (none enters a decision). `begin`: depths,
/// uniforms and keep-count reads; `verify`: building and queueing the verify blocks; `prepare`: the prepared-block
/// draft pass; `read`: the wait for the one host read; `settle`: fallbacks, clamps, rollbacks, next drafts but the
/// after-read one; `draft`: the after-read draft pass; `finish`: the records and the depth policy. A call of one
/// stream runs [`Cycle::step`] and has only `total`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BatchTimes {
    pub begin: f64,
    pub verify: f64,
    pub prepare: f64,
    pub read: f64,
    pub settle: f64,
    pub draft: f64,
    pub finish: f64,
    pub total: f64,
    /// Verify blocks the call ran (0 when nothing verified).
    pub blocks: usize,
}

/// The `index_k` views (slot 3) of the kv-source layers, which hold the compressor's index keys.
///
/// Below the first block that scores a selection (`index_topk` compressed rows; position 511 for the ratio-1 layer,
/// 1,023 for the ratio-2 layers) nothing reads these keys: the selection is known without them
/// (`known_selection`), and the packet does not depend on them. Each cycle's appended rows would stay a lazy graph, and
/// the first scoring block would evaluate all of them at once (about 40,000 ops, 90 ms, at position 1,023). Queueing
/// them after the verify spreads that work over the cycles (a few dozen small ops each). A batched decode step
/// (`batch::rows_step`) queues them alike: there a selection is known up to `index_topk` rows, so the first scored one is
/// at position 512 or 1,025.
pub(crate) fn index_key_views<'a>(m: &Model, cache: &'a Cache) -> Vec<&'a Array> {
    m.cfg
        .kv_source_layers()
        .iter()
        .map(|&l| cache.layers[l].index_k.view())
        .collect()
}

/// The verify widths K_i of a call's streams, in order, capped so that every run of `MAX_BATCH` consecutive streams
/// (one verify block's) has at most `MAX_BATCH_ROWS` rows Σ (K_i + 1): one draft fewer at a time, from the widest
/// stream (the later one on a tie), never below K = 0. A second verify block costs about a block's fixed time more
/// than the rows it adds, more than the trailing drafts it would verify are worth (docs/dspark.md section 2.4).
fn capped_widths(ks: &[usize]) -> Vec<usize> {
    widths_within(ks, MAX_BATCH_ROWS)
}

/// [`capped_widths`] for at most `cap` rows.
fn widths_within(ks: &[usize], cap: usize) -> Vec<usize> {
    let mut out = ks.to_vec();
    for group in out.chunks_mut(crate::batch::MAX_BATCH) {
        let mut rows: usize = group.iter().map(|k| k + 1).sum();
        while rows > cap.max(group.len()) {
            let (i, _) = group
                .iter()
                .enumerate()
                .max_by_key(|&(i, &k)| (k, i))
                .expect("a group of streams");
            group[i] -= 1;
            rows -= 1;
        }
    }
    out
}

/// The verify blocks of streams with verify rows `rows`, in order: consecutive streams, at most `MAX_BATCH_ROWS`
/// rows and `MAX_BATCH` streams each; returns each block's stream count.
pub(crate) fn verify_blocks(rows: &[usize]) -> Vec<usize> {
    let mut blocks: Vec<usize> = vec![];
    let mut n = 0;
    for &r in rows {
        match blocks.last_mut() {
            Some(b) if n + r <= MAX_BATCH_ROWS && *b < crate::batch::MAX_BATCH => {
                *b += 1;
                n += r;
            }
            _ => {
                blocks.push(1);
                n = r;
            }
        }
    }
    blocks
}

/// The drafts of the next verify: a draft block, a context copy of `depth` tokens, or none (a joined request's first
/// cycle, [`Cycle::join`]: it verifies `next_main` alone).
#[derive(Clone)]
enum Proposal {
    Block(DraftBlock),
    Copy(Vec<u32>),
    Join,
}

/// The activation's picks (token u32 [], logprob f32 []) of `main_tok` and `next_main`; sampled, with the finite
/// flag (i32 [1]) of both picks' logits; with top rows kept ([`Cycle::start_with_top`]), the picks' log-probability
/// rows f32 [V].
#[derive(Clone)]
struct Picks {
    picks: [(Array, Array); 2],
    finite: Option<Array>,
    rows: Option<[Array; 2]>,
}

/// One request's DSpark state (docs/dspark.md §3).
#[derive(Clone)]
pub struct Cycle {
    /// The depth of the next block (the one in `next`).
    depth: usize,
    /// The depth policy (module docs).
    adapt: Adapt,
    /// The request drafts by [`survival`].
    survival: bool,
    /// The rule of the block or copy in `next`, None for the adaptive depth.
    next_rule: Option<Rule>,
    biases: Vec<(u32, f32)>,
    rings: Rings,
    /// The drafts the next verify checks.
    next: Proposal,
    /// u32 [1]: the token at the cache position, not yet forwarded.
    next_main: Array,
    /// The committed tokens: prompt and emitted (the context copy's input).
    history: Vec<u32>,
    copier: ContextCopy,
    /// The activation's picks of `main_tok` and `next_main`, emitted by the first step.
    first: Option<Picks>,
    sampling: Sampling,
    records: Vec<CycleRecord>,
    ended: bool,
    /// The log-probability rows f32 [V] of the tokens emitted since [`Cycle::take_top_rows`], in order; None unless
    /// kept ([`Cycle::start_with_top`], [`Cycle::keep_top_rows`]).
    top: Option<Vec<Array>>,
    /// The committed rows of the verify cycles since [`Cycle::take_rows`], in order; None unless kept
    /// ([`Cycle::keep_rows`]).
    rows: Option<Vec<probe_replay::KeptRows>>,
    /// The blocks drafted next get the confidence head's logits though no rule reads them ([`Cycle::forced_step`]).
    head: bool,
    #[cfg(test)]
    test: tests::Hooks,
}

/// Logits f32 [V] with the logit biases added, lazy.
pub(crate) fn biased(logits: &Array, biases: &[(u32, f32)]) -> Result<Array> {
    let s = logits.shape();
    ensure!(s.len() == 1, "logits {s:?}, expected [vocab]");
    let mut x = logits.clone();
    for &(index, value) in biases {
        let i = i32::try_from(index)?;
        ensure!(i < s[0], "logit bias index {index} outside the vocabulary");
        let cell = ops::add(
            &ops::slice(&x, &[i], &[i + 1], &[1])?,
            &Array::from_slice(&[value], &[1]),
        )?;
        x = ops::slice_update(&x, &cell, &[i], &[i + 1], &[1])?;
    }
    Ok(x)
}

/// The sampled pick of logits f32 [V] with the logit biases added, at uniform `u`: (token u32 [] drawn from
/// `probs` (`sample`), its biased logprob f32 [], the logits' finite flag i32 [1], and the log-probability row f32 [V]
/// the logprob is taken from), lazy. The row is an intermediate unless the caller keeps it.
pub(crate) fn pick_sampled_rows(
    logits: &Array,
    biases: &[(u32, f32)],
    temperature: f32,
    top_p: f32,
    u: f32,
) -> Result<(Array, Array, Array, Array)> {
    let x = biased(logits, biases)?;
    let lp = ops::subtract(&x, &ops::logsumexp(&x, 0, true)?)?;
    let token = sample::pick_token(&x, temperature, top_p, &Array::from_slice(&[u], &[]))?;
    let at = ops::take(&lp, &token, 0)?;
    Ok((
        ops::astype(&token, Dtype::U32)?,
        at,
        sample::finite(&x)?,
        lp,
    ))
}

/// f32 [K, V]: one-hot rows of `ids` (a context copy's q: the copy is drawn from a point mass).
pub(crate) fn one_hot(ids: &[u32], vocab: usize) -> Result<Array> {
    let ids: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
    let iota = ops::arange(0.0, vocab as f64, 1.0, Dtype::I32)?;
    let rows = Array::from_slice(&ids, &[ids.len() as i32, 1]);
    ops::astype(&ops::equal(&iota, &rows)?, Dtype::F32)
}

/// The greedy pick of logits f32 [V] with the logit biases added: (token u32 [], its biased logprob f32 []), lazy.
/// The target rule of the verify (`argmax(logits − logsumexp(logits))`, first index on ties).
#[cfg(test)]
pub(crate) fn pick(logits: &Array, biases: &[(u32, f32)]) -> Result<(Array, Array)> {
    let (token, at, _) = pick_rows(logits, biases)?;
    Ok((token, at))
}

/// The greedy pick (the verify's target rule) of logits f32 [V] with the logit biases added: (token u32 [], its
/// biased logprob f32 [], the log-probability row f32 [V] the logprob is taken from), lazy. The row is an
/// intermediate unless the caller keeps it.
pub(crate) fn pick_rows(logits: &Array, biases: &[(u32, f32)]) -> Result<(Array, Array, Array)> {
    let x = biased(logits, biases)?;
    let lp = ops::subtract(&x, &ops::logsumexp(&x, 0, true)?)?;
    let token = ops::argmax(&lp, 0, false)?;
    let at = ops::take(&lp, &token, 0)?;
    Ok((ops::astype(&token, Dtype::U32)?, at, lp))
}

/// Refuses top rows for a request with logit biases: its log-probability rows are of the biased logits, not the
/// model's raw distribution.
pub(crate) fn check_top_biases(biases: &[(u32, f32)]) -> Result<()> {
    ensure!(
        biases.is_empty(),
        "top logprobs of a request with logit biases: its rows are not the raw distribution"
    );
    Ok(())
}

/// Row `j` f32 [V] of log-probability rows f32 [R, V], lazy.
pub(crate) fn top_row(rows: &Array, j: usize) -> Result<Array> {
    let s = rows.shape();
    ensure!(s.len() == 2, "log-probability rows {s:?}, expected [R, V]");
    let j = i32::try_from(j)?;
    ensure!(j < s[0], "row {j} of {} log-probability rows", s[0]);
    ops::reshape(
        &ops::slice(rows, &[j, 0], &[j + 1, s[1]], &[1, 1])?,
        &[s[1]],
    )
}

/// The log-probabilities f32 [R] of the gathered rows f32 [R, V] at `targets` (i32 [R]), lazy.
pub(crate) fn target_lps(logprobs: &Array, targets: &Array) -> Result<Array> {
    let r = targets.shape()[0];
    let at = ops::take_along_axis(logprobs, &ops::reshape(targets, &[r, 1])?, 1)?;
    ops::reshape(&at, &[r])
}

/// The clamps of §5 on the final m: m ≤ max_emit − 1, then the first stop token among `targets[..=m]` ends there.
/// Returns (m, ended).
pub(crate) fn clamp(targets: &[u32], m: usize, lim: &Limits) -> (usize, bool) {
    let mut m = m.min(lim.max_emit - 1);
    let mut ended = m + 1 == lim.max_emit;
    if let Some(i) = targets[..=m].iter().position(|&t| (lim.stop)(t)) {
        m = i;
        ended = true;
    }
    (m, ended)
}

/// Refuses sampling parameters the sampler would refuse (before anything is drafted or decoded).
pub(crate) fn check_sampling(s: &Sampling) -> Result<()> {
    if let Some((temperature, top_p)) = s.params() {
        ensure!(
            temperature.is_finite() && temperature > 0.0,
            "sampled request at temperature {temperature}: expected finite and > 0"
        );
        ensure!(
            top_p > 0.0 && top_p <= 1.0,
            "sampled request at top_p {top_p}: expected in (0, 1]"
        );
    }
    Ok(())
}

/// The draft's pick for (temperature, top_p) when sampled, with the block's draft uniforms.
pub(crate) fn draft_pick(params: Option<(f32, f32)>, uniforms: &[f32]) -> DraftPick<'_> {
    match params {
        None => DraftPick::Greedy,
        Some((temperature, top_p)) => DraftPick::Sampled {
            temperature,
            top_p,
            uniforms,
        },
    }
}

/// The pick of a block of [`Rule::Alone`]: from the draft's shortlist ([`shortlist`]) when it takes the request's
/// temperature and there are no logit biases, else [`draft_pick`]'s. `history`: the request's committed tokens.
fn alone_pick<'a>(
    d: &Draft,
    params: Option<(f32, f32)>,
    biases: &[(u32, f32)],
    history: &[u32],
    uniforms: &'a [f32],
) -> DraftPick<'a> {
    match (params, d.shortlist()) {
        (Some((temperature, top_p)), Some(list))
            if Shortlist::takes(temperature) && biases.is_empty() =>
        {
            DraftPick::Listed {
                temperature,
                top_p,
                uniforms,
                rows: list.rows(history),
            }
        }
        _ => draft_pick(params, uniforms),
    }
}

impl Cycle {
    /// Activation (docs/dspark.md §2.1). `cache` holds `prompt[..n − 1]`; `prompt_taps` are the prefill's capture
    /// calls (first position, taps bf16 [rows, 3 · dim] or [1, rows, 3 · dim]) ending at position n − 2, in order;
    /// empty when the prefill records none (the rings then start at the last prompt token). Decodes `prompt[n − 1]`
    /// and its pick `main_tok`, both with taps (the cache ends at n + 1); primes the rings; drafts the first
    /// block. All lazy: the first [`Cycle::step`] emits `main_tok` and `next_main`. `depth`: 1 ..= the draft's block
    /// size; `biases`: logit biases (index, value) of every pick; `sampling`: greedy or the request's sampling (its
    /// RNG gives `main_tok`'s, then `next_main`'s uniform, then the first block's `depth` draft uniforms).
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        m: &Model,
        d: &Draft,
        cache: &mut Cache,
        prompt: &[u32],
        prompt_taps: &[(i64, Array)],
        policy: impl Into<Policy>,
        biases: &[(u32, f32)],
        sampling: Sampling,
        comm: &dyn Collective,
    ) -> Result<Cycle> {
        Self::start_with_top(
            m,
            d,
            cache,
            prompt,
            prompt_taps,
            policy,
            biases,
            sampling,
            false,
            comm,
        )
    }

    /// [`Cycle::start`], with `top` keeping the log-probability rows of every emitted token for
    /// [`Cycle::take_top_rows`] (the reporting rank of a request that asks for top logprobs; refused with logit
    /// biases). The graph and every pick are [`Cycle::start`]'s: the activation's rows are the picks' own, kept.
    #[allow(clippy::too_many_arguments)]
    pub fn start_with_top(
        m: &Model,
        d: &Draft,
        cache: &mut Cache,
        prompt: &[u32],
        prompt_taps: &[(i64, Array)],
        policy: impl Into<Policy>,
        biases: &[(u32, f32)],
        mut sampling: Sampling,
        top: bool,
        comm: &dyn Collective,
    ) -> Result<Cycle> {
        if top {
            check_top_biases(biases)?;
        }
        let n = prompt.len();
        ensure!(n >= 1, "an empty prompt");
        check_sampling(&sampling)?;
        let pos = crate::decode::position(cache)?;
        ensure!(
            usize::try_from(pos)? + 1 == n,
            "the cache is at {pos}, the prompt has {n} tokens: expected the prompt but its last token"
        );
        let last = prompt[n - 1];
        ensure!(
            (last as usize) < m.cfg.vocab(),
            "token {last} outside the vocabulary of {}",
            m.cfg.vocab()
        );
        let (logits, last_taps) =
            m.decode_lazy_taps(&Array::from_slice(&[last], &[1]), cache, comm)?;
        let u = sampling.uniforms(2);
        let pick_at = |logits: &Array, j: usize| -> Result<(Array, Array, Option<Array>, Array)> {
            Ok(match sampling.params() {
                None => {
                    let (t, l, row) = pick_rows(logits, biases)?;
                    (t, l, None, row)
                }
                Some((temperature, top_p)) => {
                    let (t, l, f, row) =
                        pick_sampled_rows(logits, biases, temperature, top_p, u[j])?;
                    (t, l, Some(f), row)
                }
            })
        };
        let main = pick_at(&logits.0, 0)?;
        let (logits, main_taps) = m.decode_lazy_taps(&main.0, cache, comm)?;
        let next = pick_at(&logits.0, 1)?;
        let finite = match (&main.2, &next.2) {
            (Some(a), Some(b)) => Some(ops::minimum(a, b)?),
            _ => None,
        };
        // the rows are kept only when asked; otherwise they are dropped before the evaluation, intermediates as before
        let rows = if top {
            Some([main.3, next.3])
        } else {
            drop((main.3, next.3));
            None
        };
        let (main, next) = ((main.0, main.1), (next.0, next.1));
        let mut queued = vec![&main.0, &main.1, &next.0, &next.1];
        queued.extend(finite.iter());
        async_eval(&queued)?;
        let mut rings = d.rings();
        for (start, taps) in prompt_taps {
            d.prime(&mut rings, taps, *start)?;
        }
        d.prime(&mut rings, &last_taps, i64::try_from(n - 1)?)?;
        let next_main = ops::reshape(&next.0, &[1])?;
        let mut c = Cycle::from_parts(
            d,
            rings,
            &main_taps,
            &next_main,
            prompt.to_vec(),
            policy,
            biases,
            sampling,
            comm,
        )?;
        c.first = Some(Picks {
            picks: [main, next],
            finite,
            rows,
        });
        c.top = top.then(Vec::new);
        Ok(c)
    }

    /// A request that joins a batched call without an activation of its own (module docs, "Joining"): `cache`
    /// holds `prompt[..n − 1]`, `prompt_taps` (not empty) are the prefill's capture calls ending at position n − 2.
    /// Primes the rings with them and runs nothing on the GPU: the first [`Cycle::step`] (or batched step) verifies
    /// `prompt[n − 1]` alone (R = 1, no drafts), emits its pick `main_tok` and drafts the first block at `depth`, as
    /// every later cycle drafts its next one. Greedy, its tokens are those of [`Cycle::start`] up to the verify rows'
    /// rounding; sampled, `main_tok` takes the cycle's residual uniform (module docs, RNG order).
    #[allow(clippy::too_many_arguments)]
    pub fn join(
        m: &Model,
        d: &Draft,
        cache: &Cache,
        prompt: &[u32],
        prompt_taps: &[(i64, Array)],
        policy: impl Into<Policy>,
        biases: &[(u32, f32)],
        sampling: Sampling,
    ) -> Result<Cycle> {
        let n = prompt.len();
        ensure!(n >= 1, "an empty prompt");
        ensure!(
            !prompt_taps.is_empty(),
            "a joined request needs the prefill's taps"
        );
        check_sampling(&sampling)?;
        let pos = crate::decode::position(cache)?;
        ensure!(
            usize::try_from(pos)? + 1 == n,
            "the cache is at {pos}, the prompt has {n} tokens: expected the prompt but its last token"
        );
        let last = prompt[n - 1];
        ensure!(
            (last as usize) < m.cfg.vocab(),
            "token {last} outside the vocabulary of {}",
            m.cfg.vocab()
        );
        let mut rings = d.rings();
        for (start, taps) in prompt_taps {
            d.prime(&mut rings, taps, *start)?;
        }
        ensure!(
            rings.offset() == i64::from(pos),
            "the prompt taps end at {}, the cache at {pos}",
            rings.offset()
        );
        let policy = policy.into();
        Ok(Cycle {
            depth: policy.depth,
            adapt: Adapt::new(policy.depth, sampling.params().is_some()),
            survival: policy.by_survival(&sampling),
            next_rule: None,
            biases: biases.to_vec(),
            rings,
            next: Proposal::Join,
            next_main: Array::from_slice(&[last], &[1]),
            history: prompt.to_vec(),
            copier: ContextCopy::new(),
            first: None,
            sampling,
            records: vec![],
            ended: false,
            top: None,
            rows: None,
            head: false,
            #[cfg(test)]
            test: tests::Hooks::default(),
        })
    }

    /// The state an activation leaves, from its parts: `rings` primed up to the position before `taps`' (taps
    /// bf16 [1, 1, 3 · dim] of the token before `next_main`, at the rings' offset), `next_main` u32 [1] (lazy or
    /// not; the token at the cache position, not yet forwarded), `history` the committed tokens (prompt and
    /// emitted). Appends `taps` and drafts the first block (sampled: with the RNG's next `depth` uniforms). No
    /// tokens are pending: the first [`Cycle::step`] verifies.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        d: &Draft,
        mut rings: Rings,
        taps: &Array,
        next_main: &Array,
        history: Vec<u32>,
        policy: impl Into<Policy>,
        biases: &[(u32, f32)],
        mut sampling: Sampling,
        comm: &dyn Collective,
    ) -> Result<Cycle> {
        check_sampling(&sampling)?;
        ensure!(
            next_main.shape() == [1],
            "next_main {:?}, expected [1]",
            next_main.shape()
        );
        let next_main = ops::astype(next_main, Dtype::U32)?;
        let policy = policy.into();
        let survival = policy.by_survival(&sampling);
        let rule = survival.then_some(Rule::Alone);
        let depth = rule.map_or(policy.depth, Rule::depth);
        let uniforms = sampling.uniforms(depth);
        let pick = match rule {
            Some(Rule::Alone) => alone_pick(d, sampling.params(), biases, &history, &uniforms),
            Some(Rule::Group(_)) | None => draft_pick(sampling.params(), &uniforms),
        };
        let mut block = d.draft_with(&mut rings, taps, &next_main, depth, biases, pick, comm)?;
        if let Some(rule) = rule {
            d.by_survival(&mut block, &next_main, rule)?;
        }
        async_eval(&block.arrays())?;
        Ok(Cycle {
            depth,
            adapt: Adapt::new(policy.depth, sampling.params().is_some()),
            survival,
            next_rule: rule,
            biases: biases.to_vec(),
            rings,
            next: Proposal::Block(block),
            next_main,
            history,
            copier: ContextCopy::new(),
            first: None,
            sampling,
            records: vec![],
            ended: false,
            top: None,
            rows: None,
            head: false,
            #[cfg(test)]
            test: tests::Hooks::default(),
        })
    }

    /// The rule the request drafts by: `survival` or `adapt` (modules).
    pub fn rule(&self) -> &'static str {
        match self.survival {
            true => "survival",
            false => "adapt",
        }
    }

    /// One record per verify cycle so far (the activation's step has none).
    pub fn records(&self) -> &[CycleRecord] {
        &self.records
    }

    /// Keeps the log-probability rows of every token emitted from now on, for [`Cycle::take_top_rows`] (the
    /// reporting rank of a request that asks for top logprobs). For a joined cycle ([`Cycle::join`]), whose first
    /// tokens come from a verify; a started one keeps its activation's rows with [`Cycle::start_with_top`]. Refused
    /// with logit biases, or once the activation's picks are pending without their rows.
    pub fn keep_top_rows(&mut self) -> Result<()> {
        check_top_biases(&self.biases)?;
        ensure!(
            self.first.as_ref().is_none_or(|p| p.rows.is_some()),
            "top rows of a started cycle: start it with `start_with_top`"
        );
        self.top.get_or_insert_with(Vec::new);
        Ok(())
    }

    /// The log-probability rows f32 [V] (lazy, the model's `logits − logsumexp`: the emitted logprobs are their
    /// entries at the tokens) of the tokens emitted since the last call, in order; empty unless kept.
    pub fn take_top_rows(&mut self) -> Vec<Array> {
        self.top.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// The next step, on both ranks alike: the first step after [`Cycle::start`] emits `main_tok` and `next_main`,
    /// every other one runs one verify cycle (module docs). Refused once a step `ended`.
    pub fn step(
        &mut self,
        m: &Model,
        d: &Draft,
        cache: &mut Cache,
        lim: &Limits,
        comm: &dyn Collective,
    ) -> Result<Emitted> {
        self.ready(lim)?;
        let out = match self.first.take() {
            Some(picks) => self.activation(picks, lim)?,
            None => self.verify_cycle(m, d, cache, lim, None, comm)?,
        };
        Ok(self.commit(out))
    }

    /// [`Cycle::step`] for B requests at once, on both ranks alike (the same streams in the same order): each stream
    /// keeps its own depth, uniforms (its own RNG, in its own fixed order), accept/resample, clamps, stops, rollback,
    /// emitted tokens, next drafts and records, as its own [`Cycle::step`] would; the verify rows of every stream
    /// due a verify cycle go through [`Model::verify_batch`] (consecutive ragged blocks of at most
    /// `MAX_BATCH_ROWS` rows and `MAX_BATCH` streams), with one host read for all of them. B = 1 is
    /// [`Cycle::step`]. A stream due its activation step emits without a verify. A batched stream's rows run on the
    /// kernels of its block's row count N, so its tokens may differ from its solo cycle's as rounding classes do.
    ///
    /// Returns each stream's outcome, in order: one stream's error (an ended request, non-finite sampled rows, a
    /// failed verify block or a failed batched draft pass for the streams in it) is that stream's only. The outer
    /// error is the shared host read's.
    pub fn step_batch(
        streams: &mut [CycleStream<'_>],
        m: &Model,
        d: &Draft,
        comm: &dyn Collective,
    ) -> Result<Vec<Result<Emitted>>> {
        Self::step_batch_timed(streams, m, d, comm).map(|(out, _)| out)
    }

    /// [`Cycle::step_batch`] with its host wall time by phase ([`BatchTimes`]), for the serving logs.
    pub fn step_batch_timed(
        streams: &mut [CycleStream<'_>],
        m: &Model,
        d: &Draft,
        comm: &dyn Collective,
    ) -> Result<(Vec<Result<Emitted>>, BatchTimes)> {
        let t_start = Instant::now();
        let mut times = BatchTimes::default();
        let mut lap = t_start;
        let mut split = |into: &mut f64| {
            let now = Instant::now();
            *into = (now - lap).as_secs_f64() * 1e3;
            lap = now;
        };
        if let [s] = streams {
            let out = vec![s.cycle.step(m, d, s.cache, s.lim, comm)];
            times.total = t_start.elapsed().as_secs_f64() * 1e3;
            return Ok((out, times));
        }
        let n = streams.len();
        let mut done: Vec<Option<Result<Emitted>>> = (0..n).map(|_| None).collect();
        // activation steps and refusals emit without a verify; the others begin their verify cycle
        let mut pending: Vec<Option<Pending>> = (0..n).map(|_| None).collect();
        for (i, s) in streams.iter_mut().enumerate() {
            let c = &mut *s.cycle;
            if let Err(e) = c.ready(s.lim) {
                done[i] = Some(Err(e));
                continue;
            }
            match c.first.take() {
                Some(picks) => done[i] = Some(c.activation(picks, s.lim).map(|e| c.commit(e))),
                None => match c.begin(m, s.cache, n, None) {
                    Ok(p) => pending[i] = Some(p),
                    Err(e) => done[i] = Some(Err(e)),
                },
            }
        }
        split(&mut times.begin);
        // the verify blocks: consecutive streams, at most MAX_BATCH_ROWS rows and MAX_BATCH streams each, a block's
        // widest streams narrowed to fit one (`capped_widths`)
        let ids: Vec<usize> = (0..n).filter(|&i| pending[i].is_some()).collect();
        let widths: Vec<usize> = ids
            .iter()
            .map(|&i| pending[i].as_ref().expect("pending").k())
            .collect();
        let capped = capped_widths(&widths);
        for (&i, &k) in ids.iter().zip(&capped) {
            pending[i].as_mut().expect("pending").proposed.trim(k)?;
        }
        let rows: Vec<usize> = capped.iter().map(|k| k + 1).collect();
        let mut blocks: Vec<&[usize]> = vec![];
        let mut at = 0;
        for b in verify_blocks(&rows) {
            blocks.push(&ids[at..at + b]);
            at += b;
        }
        times.blocks = blocks.len();
        let mut queued: Vec<Option<Queued>> = (0..n).map(|_| None).collect();
        let mut first = 0;
        for (b, block) in blocks.iter().enumerate() {
            if verify_traffic::enabled() {
                let slots = block
                    .iter()
                    .enumerate()
                    .map(|(j, &i)| {
                        let s = &streams[i];
                        let (width, uncapped) = (rows[first + j], widths[first + j] + 1);
                        s.cycle.traffic_slot(i, width, uncapped, s.cache)
                    })
                    .collect();
                verify_traffic::open(b, slots);
            }
            first += block.len();
            let ps: Vec<(usize, Pending)> = block
                .iter()
                .map(|&i| (i, pending[i].take().expect("a pending stream")))
                .collect();
            let verified = {
                let mut vs = Vec::with_capacity(ps.len());
                let mut want = ps.iter().peekable();
                for (i, s) in streams.iter_mut().enumerate() {
                    let Some(&&(j, ref p)) = want.peek() else {
                        break;
                    };
                    if i != j {
                        continue;
                    }
                    want.next();
                    let c: &Cycle = s.cycle;
                    vs.push((c, p, &mut *s.cache));
                }
                let v = Self::verify_block(m, vs, comm);
                verify_traffic::close(v.is_ok());
                v
            };
            match verified {
                Ok(outs) => {
                    #[cfg(test)]
                    {
                        let n = ps.iter().map(|(_, p)| p.k() + 1).sum();
                        for (i, _) in &ps {
                            streams[*i].cycle.test.block_rows.push(n);
                        }
                    }
                    #[cfg(test)]
                    for &(i, _) in &ps {
                        let views = index_key_views(m, streams[i].cache);
                        streams[i].cycle.test.index_views = views.into_iter().cloned().collect();
                    }
                    let ids: Vec<usize> = ps.iter().map(|&(i, _)| i).collect();
                    for ((i, p), (out, stash)) in ps.into_iter().zip(outs) {
                        match streams[i].cycle.queue(p, out, stash) {
                            Ok(q) => queued[i] = Some(q),
                            Err(e) => done[i] = Some(Err(e)),
                        }
                    }
                    // the streams that queued: their packets and log-probabilities go to the GPU in one submit, then
                    // their index keys; a failure fails these streams only
                    let live: Vec<usize> =
                        ids.into_iter().filter(|&i| queued[i].is_some()).collect();
                    let outs: Vec<&Array> = live
                        .iter()
                        .filter_map(|&i| queued[i].as_ref())
                        .flat_map(|q| [&q.out.packet, &q.lps])
                        .collect();
                    let views: Vec<&Array> = live
                        .iter()
                        .flat_map(|&i| index_key_views(m, &*streams[i].cache))
                        .collect();
                    let submitted = async_eval(&outs).and_then(|()| async_eval(&views));
                    if let Err(e) = submitted {
                        for &i in &live {
                            queued[i] = None;
                            done[i] = Some(Err(anyhow!("{e:#}")));
                        }
                    }
                }
                Err(e) => {
                    for (i, _) in ps {
                        done[i] = Some(Err(anyhow!("{e:#}")));
                    }
                }
            }
        }
        split(&mut times.verify);
        // DRAFT LOOP 1: prepare next blocks for all streams (before the read), one batched draft pass; none on a
        // copy cycle (entry i is the stream's `prepare_with`)
        let at: Vec<usize> = (0..n)
            .filter(|&i| queued[i].as_ref().is_some_and(|q| !q.p.proposed.copy))
            .collect();
        if !at.is_empty() {
            let reqs: Vec<PrepareReq> = at
                .iter()
                .map(|&i| {
                    streams[i]
                        .cycle
                        .prepare_req(d, queued[i].as_ref().expect("queued"))
                })
                .collect();
            match d.prepare_batch(&reqs, comm) {
                Ok(blocks) => {
                    for (&i, mut b) in at.iter().zip(blocks) {
                        let q = queued[i].as_mut().expect("queued");
                        if let Some(b) = &mut b
                            && let Err(e) = (streams[i].cycle)
                                .confide(d, b, &q.out.anchor, q.p.rules[1])
                                .and_then(|()| async_eval(&b.arrays()))
                        {
                            queued[i] = None;
                            done[i] = Some(Err(e));
                            continue;
                        }
                        q.prepared = b;
                    }
                }
                Err(e) => {
                    for &i in &at {
                        queued[i] = None;
                        done[i] = Some(Err(anyhow!("{e:#}")));
                    }
                }
            }
        }
        split(&mut times.prepare);
        // the one host read
        let reads: Vec<&Array> = queued
            .iter()
            .flatten()
            .flat_map(|q| [&q.out.packet, &q.lps])
            .collect();
        if !reads.is_empty() {
            eval(&reads)?;
            // the routes of the blocks one of whose streams was read
            verify_traffic::read(|b| blocks[b].iter().any(|&i| queued[i].is_some()));
        }
        split(&mut times.read);
        let mut settled: Vec<Option<Settled>> = (0..n).map(|_| None).collect();
        for (i, s) in streams.iter_mut().enumerate() {
            let Some(q) = queued[i].take() else { continue };
            match s.cycle.settle(m, d, q, s.cache, s.lim) {
                Ok(x) => settled[i] = Some(x),
                Err(e) => done[i] = Some(Err(e)),
            }
        }
        // the depth policy's view of the call: every settled stream's R, final m and next depth, in order
        let call: Vec<(usize, adapt::CallRow)> = (0..n)
            .filter_map(|i| {
                let x = settled[i].as_ref()?;
                Some((
                    i,
                    adapt::CallRow {
                        rows: x.record.rows,
                        accepted: x.record.accepted,
                        depth: streams[i].cycle.depth,
                    },
                ))
            })
            .collect();
        let mut inputs: Vec<Option<(f64, f64)>> = vec![None; n];
        if call.len() >= 2 {
            let rows: Vec<adapt::CallRow> = call.iter().map(|&(_, r)| r).collect();
            let (call_rows, draft_rows) = (
                rows.iter().map(|r| r.rows).sum(),
                rows.iter().map(|r| r.depth).sum(),
            );
            for (&(i, _), input) in call.iter().zip(adapt::call_inputs(&rows)) {
                let r = &mut settled[i].as_mut().expect("settled").record;
                r.call_rows = call_rows;
                r.call_streams = rows.len();
                r.others = input.1 as usize;
                r.call_draft_rows = draft_rows;
                inputs[i] = Some(input);
            }
        }
        split(&mut times.settle);
        // DRAFT LOOP 2: draft after the read for the streams that need it, one batched draft pass (entry i is the
        // stream's `draft_with`)
        let at: Vec<usize> = (0..n)
            .filter(|&i| settled[i].as_ref().is_some_and(|x| x.after.is_some()))
            .collect();
        if !at.is_empty() {
            let afters: Vec<&AfterRead> = at
                .iter()
                .map(|&i| {
                    settled[i]
                        .as_ref()
                        .and_then(|x| x.after.as_ref())
                        .expect("after")
                })
                .collect();
            let anchors: Vec<Array> = afters
                .iter()
                .map(|a| Array::from_slice(&[a.anchor], &[1]))
                .collect();
            let mut want = at.iter().zip(afters.iter().zip(&anchors)).peekable();
            let mut reqs: Vec<DraftReq> = Vec::with_capacity(at.len());
            for (i, s) in streams.iter_mut().enumerate() {
                let Some(&(&j, (a, anchor))) = want.peek() else {
                    break;
                };
                if i != j {
                    continue;
                }
                want.next();
                let c = &mut *s.cycle;
                reqs.push(DraftReq {
                    rings: &mut c.rings,
                    taps: &a.taps,
                    anchor,
                    depth: c.depth,
                    biases: &c.biases,
                    pick: draft_pick(c.sampling.params(), &a.uniforms),
                });
            }
            let drafted = d.draft_batch(&mut reqs, comm);
            drop(reqs);
            match drafted {
                Ok(blocks) => {
                    for ((&i, mut block), anchor) in at.iter().zip(blocks).zip(&anchors) {
                        let c = &mut *streams[i].cycle;
                        let confided = c.confide(d, &mut block, anchor, c.next_rule);
                        match confided.and_then(|()| async_eval(&block.arrays())) {
                            Ok(()) => c.next = Proposal::Block(block),
                            Err(e) => {
                                settled[i] = None;
                                done[i] = Some(Err(e));
                            }
                        }
                    }
                }
                Err(e) => {
                    for &i in &at {
                        settled[i] = None;
                        done[i] = Some(Err(anyhow!("{e:#}")));
                    }
                }
            }
        }
        split(&mut times.draft);
        for (i, s) in streams.iter_mut().enumerate() {
            if let Some(x) = settled[i].take() {
                let e = s.cycle.finish(x, inputs[i]);
                done[i] = Some(Ok(s.cycle.commit(e)));
            }
        }
        split(&mut times.finish);
        times.total = t_start.elapsed().as_secs_f64() * 1e3;
        let out = done
            .into_iter()
            .map(|o| o.expect("every stream has an outcome"))
            .collect();
        Ok((out, times))
    }

    /// One ragged verify block of `streams` (each: its cycle, its pending cycle, its cache), lazy.
    fn verify_block(
        m: &Model,
        streams: Vec<(&Cycle, &Pending, &mut Cache)>,
        comm: &dyn Collective,
    ) -> Result<Vec<(VerifyOut, VerifyStash)>> {
        let mut vs = Vec::with_capacity(streams.len());
        for (c, p, cache) in streams {
            vs.push(VerifyStream {
                next_main: &c.next_main,
                drafts: &p.proposed.drafts,
                biases: &c.biases,
                sampled: c.sampled_verify(p)?,
                cache,
            });
        }
        m.verify_batch(&mut vs, comm)
    }

    /// This stream's entry in a captured verify block ([`verify_traffic`]): call slot `slot`, `width` rows verified,
    /// `uncapped` before the batch cap, at `cache`'s position.
    fn traffic_slot(
        &self,
        slot: usize,
        width: usize,
        uncapped: usize,
        cache: &Cache,
    ) -> verify_traffic::StreamSlot {
        verify_traffic::StreamSlot {
            slot,
            width,
            uncapped,
            context: crate::decode::position(cache)
                .ok()
                .and_then(|p| usize::try_from(p).ok()),
            sampled: self.sampling.params().is_some(),
        }
    }

    /// Refuses a step once the request ended, or one that may emit no token.
    fn ready(&self, lim: &Limits) -> Result<()> {
        ensure!(!self.ended, "the request has ended");
        ensure!(lim.max_emit >= 1, "a step that may emit no token");
        Ok(())
    }

    /// A step's emitted tokens join the history; `ended` ends the request.
    fn commit(&mut self, out: Emitted) -> Emitted {
        self.history.extend(&out.tokens);
        self.ended = out.ended;
        out
    }

    /// The first step after `start`: reads and emits `main_tok` and `next_main`, clamped. Sampled: non-finite logits
    /// fail the step (and end the request), as plain sampling's.
    fn activation(&mut self, picks: Picks, lim: &Limits) -> Result<Emitted> {
        let [(t0, l0), (t1, l1)] = &picks.picks;
        eval(&[t0, l0, t1, l1])?;
        if let Some(f) = &picks.finite
            && f.to_vec::<i32>()?[0] == 0
        {
            self.ended = true;
            bail!("non-finite logits at the activation of a sampled request");
        }
        let read = |t: &Array, l: &Array| -> Result<(u32, f32)> {
            Ok((t.to_vec::<u32>()?[0], l.to_vec::<f32>()?[0]))
        };
        let targets = [read(t0, l0)?, read(t1, l1)?];
        let ids: Vec<u32> = targets.iter().map(|t| t.0).collect();
        let (m, ended) = clamp(&ids, 1, lim);
        if let (Some(top), Some(rows)) = (&mut self.top, picks.rows) {
            top.extend(rows.into_iter().take(m + 1));
        }
        Ok(Emitted {
            tokens: ids[..=m].to_vec(),
            logprobs: targets[..=m].iter().map(|t| t.1).collect(),
            ended,
        })
    }

    /// The drafts to verify: the test hooks', else a copy whole, else the block's first K, K = the block's keep count
    /// (host read) at depth ≥ 2 (or the test hooks' or `forced`'s width), else 1. A copy's (and the hooks') q is
    /// one-hot.
    fn drafts(&mut self, vocab: usize, forced: Option<Forced>) -> Result<Proposed> {
        let sampled = self.sampling.params().is_some();
        let copied = |ids: &[u32], copy: bool| -> Result<Proposed> {
            let q = match sampled {
                true => Some(one_hot(ids, vocab)?),
                false => None,
            };
            Ok(Proposed {
                drafts: Array::from_slice(ids, &[ids.len() as i32]),
                q,
                copy,
                conf: vec![],
                head: vec![],
            })
        };
        if matches!(self.next, Proposal::Join) {
            return copied(&[], false);
        }
        #[cfg(test)]
        if let Some(ids) = self.test.drafts.pop_front() {
            return copied(&ids, false);
        }
        let block = match &self.next {
            Proposal::Copy(ids) => return copied(ids, true),
            Proposal::Block(b) => b,
            Proposal::Join => unreachable!("returned above"),
        };
        #[cfg(test)]
        let hook = self.test.widths.pop_front();
        #[cfg(not(test))]
        let hook: Option<usize> = None;
        let depth = block.drafts.shape()[0] as usize;
        let (k, mut conf) = match (hook, &block.keep, &block.conf) {
            // nothing of the draft is read: the verify is built while the draft runs
            _ if forced.is_some_and(|f| !f.read) => (1, vec![]),
            (Some(k), _, Some(conf)) => (k, conf.to_vec::<f32>()?),
            (Some(k), _, None) => (k, vec![]),
            (None, None, _) => (1, vec![]),
            (None, Some(keep), Some(conf)) => {
                let keep = if keep.dtype() == Dtype::I32 {
                    keep.clone()
                } else {
                    ops::astype(keep, Dtype::I32)?
                };
                let mut read = vec![&keep, conf];
                read.extend(&block.head);
                eval(&read)?;
                let k = usize::try_from(keep.to_vec::<i32>()?[0].max(1))?.min(depth);
                (k, conf.to_vec::<f32>()?)
            }
            (None, Some(keep), None) => {
                let keep = ops::astype(keep, Dtype::I32)?.to_vec::<i32>()?[0];
                (usize::try_from(keep.max(1))?.min(depth), vec![])
            }
        };
        let k = match forced {
            None => k,
            Some(f) => {
                ensure!(
                    (1..=depth).contains(&f.width),
                    "a forced width of {} drafts in a block of depth {depth}",
                    f.width
                );
                f.width
            }
        };
        // read above with the confidences
        let mut head = match (&block.head, conf.is_empty()) {
            (Some(h), false) => h.to_vec::<f32>()?,
            _ => vec![],
        };
        conf.truncate(k);
        head.truncate(k);
        let first = |a: &Array| -> Result<Array> {
            if k == depth {
                return Ok(a.clone());
            }
            let mut stop = a.shape();
            stop[0] = k as i32;
            ops::slice(a, &vec![0; stop.len()], &stop, &vec![1; stop.len()])
        };
        let q = match (&block.probs, sampled) {
            (Some(p), true) => Some(first(p)?),
            (None, false) => None,
            _ => bail!("a draft block picked otherwise than the request samples"),
        };
        Ok(Proposed {
            drafts: first(&block.drafts)?,
            q,
            copy: false,
            conf,
            head,
        })
    }

    /// One verify cycle (§2.2; the steps of the module docs): [`Cycle::begin`], the verify, [`Cycle::queue`], the
    /// prepared next block, the host read, [`Cycle::settle`], the after-read draft, [`Cycle::finish`].
    fn verify_cycle(
        &mut self,
        m: &Model,
        d: &Draft,
        cache: &mut Cache,
        lim: &Limits,
        forced: Option<Forced>,
        comm: &dyn Collective,
    ) -> Result<Emitted> {
        // The phases of [`BatchTimes`], as spans of the native timeline.
        let mut lap = ops::timeline_enabled().then(ops::timeline_now_ns);
        let mut phase = |name| {
            if let Some(start) = lap {
                let end = ops::timeline_now_ns();
                ops::timeline_phase(name, start, end);
                lap = Some(end);
            }
        };
        let p = self.begin(m, cache, 1, forced)?;
        phase("serve_spec_model_begin");
        if verify_traffic::enabled() {
            let r = p.k() + 1;
            verify_traffic::open(0, vec![self.traffic_slot(0, r, r, cache)]);
        }
        let verified = self.verify(m, Some(d), &p, cache, comm);
        verify_traffic::close(verified.is_ok());
        let (out, stash) = verified?;
        #[cfg(test)]
        {
            self.test.block_rows.push(p.k() + 1);
            self.test.keys_beside.push(out.keys.is_some());
            self.test.index_views = index_key_views(m, cache).into_iter().cloned().collect();
        }
        let mut q = self.queue(p, out, stash)?;
        async_eval(&[&q.out.packet, &q.lps])?;
        async_eval(&index_key_views(m, cache))?;
        phase("serve_spec_model_verify");
        q.prepared = self.prepare(d, &q, comm)?;
        phase("serve_spec_model_prepare");
        // 5. the host read
        eval(&[&q.out.packet, &q.lps])?;
        phase("serve_spec_model_read");
        verify_traffic::read(|_| true);
        let s = self.settle(m, d, q, cache, lim)?;
        phase("serve_spec_model_settle");
        if let Some(a) = &s.after {
            self.draft_after(d, a, comm)?;
        }
        phase("serve_spec_model_draft");
        let out = self.finish(s, None);
        phase("serve_spec_model_finish");
        Ok(out)
    }

    /// Steps 0–1, before any graph: the depth, the sampled cycle's uniforms in their fixed order, the drafts to verify.
    /// `streams`: how many the call has, on which the next block's rule depends if it is [`survival`]'s. `forced` decides
    /// the next depth and the width in the policy's place.
    fn begin(
        &mut self,
        m: &Model,
        cache: &Cache,
        streams: usize,
        forced: Option<Forced>,
    ) -> Result<Pending> {
        let t0 = Instant::now();
        let before = crate::decode::position(cache)?;
        ensure!(
            self.rings.offset() == i64::from(before),
            "the rings are at {}, the cache at {before}",
            self.rings.offset()
        );
        // 0. the depth: the block in `next` was drafted at `self.depth` (a joined request's first cycle verifies none:
        // depth 0); the policy picks the next block's
        let block_depth = if matches!(self.next, Proposal::Join) {
            0
        } else {
            self.depth
        };
        #[cfg(test)]
        let fixed = self.test.fixed_depth;
        #[cfg(not(test))]
        let fixed = false;
        let by_survival = self.survival && forced.is_none() && !fixed;
        let rule = by_survival.then(|| Rule::of(streams));
        if let Some(f) = forced {
            self.depth = f.next_depth;
        } else if let Some(rule) = rule {
            self.depth = rule.depth();
        } else if !fixed {
            self.depth = self.adapt.depth();
        }
        // sampled: this cycle's uniforms, in their fixed order, before any graph
        let draws = self.sampling.params().map(|_| {
            let accept = self.sampling.uniforms(block_depth);
            let residual = self.sampling.uniforms(1)[0];
            let draft = self.sampling.uniforms(self.depth);
            Draws {
                accept,
                residual,
                draft,
            }
        });
        // 1. width
        let proposed = self.drafts(m.cfg.vocab(), forced)?;
        let k = proposed.k();
        ensure!(
            (usize::from(block_depth > 0)..=block_depth).contains(&k),
            "{k} drafts for a block of depth {block_depth}"
        );
        Ok(Pending {
            t0,
            block_depth,
            draws,
            proposed,
            copies: forced.is_none(),
            rules: [self.next_rule, rule],
        })
    }

    /// The sampled verify's settings for `p` (its first K accept uniforms), None when greedy.
    fn sampled_verify<'a>(&self, p: &'a Pending) -> Result<Option<SampledVerify<'a>>> {
        match (self.sampling.params(), &p.draws, &p.proposed.q) {
            (Some((temperature, top_p)), Some(w), Some(q)) => Ok(Some(SampledVerify {
                q,
                temperature,
                top_p,
                accept: &w.accept[..p.k()],
                residual: w.residual,
            })),
            (None, ..) => Ok(None),
            _ => bail!("a sampled verify without its uniforms or draft distributions"),
        }
    }

    /// 2. The verify of `p`'s drafts, R = K + 1 rows, lazy.
    ///
    /// A joined request's first cycle (K = 0) is a ragged verify of one stream (`Model::verify` takes K >= 1). With `d` a
    /// sampled verify also makes the committed rows' keys of the block [`Cycle::prepare`] prepares next, where it will.
    fn verify(
        &self,
        m: &Model,
        d: Option<&Draft>,
        p: &Pending,
        cache: &mut Cache,
        comm: &dyn Collective,
    ) -> Result<(VerifyOut, VerifyStash)> {
        if p.k() == 0 {
            let mut one = [VerifyStream {
                next_main: &self.next_main,
                drafts: &p.proposed.drafts,
                biases: &self.biases,
                sampled: self.sampled_verify(p)?,
                cache,
            }];
            return m
                .verify_batch(&mut one, comm)?
                .pop()
                .ok_or_else(|| anyhow!("a ragged verify of one stream returned nothing"));
        }
        #[cfg(test)]
        if let Some(t) = self.test.tile_rows {
            let s = self.sampled_verify(p)?;
            let (next, biases) = (&self.next_main, &self.biases);
            return m.verify_tiles(next, &p.proposed.drafts, biases, s.as_ref(), cache, comm, t);
        }
        match self.sampled_verify(p)? {
            Some(s) => {
                let d = d.filter(|_| !p.proposed.copy);
                #[cfg(test)]
                let d = d.filter(|_| !self.test.keys_behind);
                let keys = d.and_then(|d| d.keys_beside(&self.rings, p.k() + 1));
                m.verify_sampled(
                    &self.next_main,
                    &p.proposed.drafts,
                    &self.biases,
                    &s,
                    cache,
                    comm,
                    keys.as_ref().map(|k| k as verify::Beside<'_>),
                )
            }
            None => m.verify(
                &self.next_main,
                &p.proposed.drafts,
                &self.biases,
                cache,
                comm,
            ),
        }
    }

    /// 3. The emitted log-probabilities, lazy; the caller submits them with the packet. No prepared block yet.
    fn queue(&self, p: Pending, mut out: VerifyOut, stash: VerifyStash) -> Result<Queued> {
        if self.rows.is_none() {
            out.probs = None; // an intermediate again, before the evaluation
        }
        let r = p.k() + 1;
        let lps = match &out.lps {
            Some(lps) => lps.clone(),
            None => target_lps(
                &out.logprobs,
                &ops::slice(&out.packet, &[1], &[1 + r as i32], &[1])?,
            )?,
        };
        Ok(Queued {
            p,
            out,
            stash,
            lps,
            prepared: None,
        })
    }

    /// The next block's request (`Draft::prepare_batch`), alone or in a batched draft pass.
    fn prepare_req<'a>(&'a self, d: &Draft, q: &'a Queued) -> PrepareReq<'a> {
        PrepareReq {
            rings: &self.rings,
            taps: &q.out.taps,
            accepted: &q.out.accepted,
            anchor: &q.out.anchor,
            depth: self.depth,
            biases: &self.biases,
            pick: self.next_pick(d, q.p.draft_uniforms(), q.p.rules[1]),
            keys: q.out.keys.as_deref(),
        }
    }

    /// The pick of the next block, whose `rule` is given: only one that a call of one stream drafts may come from the
    /// shortlist ([`alone_pick`]). One that a call of several streams drafts never does, even as the only one of its pass.
    fn next_pick<'a>(&self, d: &Draft, uniforms: &'a [f32], rule: Option<Rule>) -> DraftPick<'a> {
        let params = self.sampling.params();
        match rule {
            Some(Rule::Alone) => alone_pick(d, params, &self.biases, &self.history, uniforms),
            Some(Rule::Group(_)) | None => draft_pick(params, uniforms),
        }
    }

    /// The confidence head of a `block` just drafted from `anchor`, and the width that its `rule` gives, if it has one.
    fn confide(
        &self,
        d: &Draft,
        block: &mut DraftBlock,
        anchor: &Array,
        rule: Option<Rule>,
    ) -> Result<()> {
        if let Some(rule) = rule {
            d.by_survival(block, anchor, rule)
        } else if self.head {
            d.with_confidence(block, anchor)
        } else {
            Ok(())
        }
    }

    /// 4. The prepared next block from the in-graph m and anchor, queued (`async_eval`); none on a copy cycle.
    fn prepare(&self, d: &Draft, q: &Queued, comm: &dyn Collective) -> Result<Option<DraftBlock>> {
        if q.p.proposed.copy {
            return Ok(None);
        }
        let mut p = d.prepare_batch(&[self.prepare_req(d, q)], comm)?.remove(0);
        if let Some(p) = &mut p {
            self.confide(d, p, &q.out.anchor, q.p.rules[1])?;
            async_eval(&p.arrays())?;
        }
        Ok(p)
    }

    /// Steps 5–9 after the host read (the packet and lps evaluated): the fallback, the clamps, the rollback, the
    /// emitted tokens and the next drafts but the after-read draft, which it returns (`after`) for
    /// [`Cycle::draft_after`]. A sampled verify with non-finite rows fails and ends the request.
    fn settle(
        &mut self,
        m: &Model,
        d: &Draft,
        q: Queued,
        cache: &mut Cache,
        lim: &Limits,
    ) -> Result<Settled> {
        let Queued {
            p,
            out,
            stash,
            lps,
            mut prepared,
        } = q;
        let k = p.k();
        let r = k + 1;
        let was_prepared = prepared.is_some();
        let mut packet = out.packet.to_vec::<i32>()?;
        let mut lp = lps.to_vec::<f32>()?;
        ensure!(
            packet.len() == 2 + r + k,
            "packet of {} for R = {r}",
            packet.len()
        );
        let in_graph = usize::try_from(packet[0])?;
        let exact = packet[1 + r + k] != 0;
        if !exact && self.sampling.params().is_some() {
            // the sampled packet's last slot: all verify rows finite (plain sampling refuses them too)
            self.ended = true;
            bail!("non-finite logits in a sampled verify");
        }
        if !exact {
            let fallback = m.verify_fallback(&out, &p.proposed.drafts)?;
            let lps = target_lps(
                &out.logprobs,
                &ops::slice(&fallback, &[1], &[1 + r as i32], &[1])?,
            )?;
            eval(&[&fallback, &lps])?;
            packet = fallback.to_vec::<i32>()?;
            lp = lps.to_vec::<f32>()?;
            prepared = None;
        }
        let targets = packet[1..=r]
            .iter()
            .map(|&t| u32::try_from(t))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let accepted = usize::try_from(packet[0])?;
        ensure!(accepted <= k, "m = {accepted} of {k} drafts");
        // 6. clamps
        let (accepted, ended) = clamp(&targets, accepted, lim);
        // 7. rollback
        m.rollback(cache, stash, accepted)?;
        // 8. emit
        let tokens = targets[..=accepted].to_vec();
        let logprobs = lp[..=accepted].to_vec();
        if let Some(top) = &mut self.top {
            for j in 0..=accepted {
                top.push(top_row(&out.logprobs, j)?);
            }
        }
        // 9. the next drafts
        if p.proposed.copy {
            self.copier.observe(accepted, k);
        }
        let left = lim.max_emit - (accepted + 1);
        let copied = match p.copies {
            true => self.copier.drafts(&self.history, &tokens, left, self.depth),
            false => None,
        };
        #[cfg(test)]
        let copied = self.test.copy.take().or(copied);
        let anchor = targets[accepted];
        let adopted = prepared.is_some() && accepted == in_graph && copied.is_none();
        let s = out.taps.shape();
        let committed = || {
            ops::slice(
                &out.taps,
                &[0, 0, 0],
                &[1, accepted as i32 + 1, s[2]],
                &[1, 1, 1],
            )
        };
        if let Some(rows) = &mut self.rows {
            rows.push(probe_replay::KeptRows {
                at: self.rings.offset(),
                committed: accepted + 1,
                probs: out
                    .probs
                    .clone()
                    .ok_or_else(|| anyhow!("a kept cycle without its distributions"))?,
                taps: match adopted {
                    true => out.taps.clone(),
                    false => committed()?,
                },
            });
        }
        self.next_rule = p.rules[1];
        let mut after = None;
        match (prepared, copied) {
            (Some(mut b), None) if adopted => {
                d.adopt(&mut self.rings, &mut b, accepted + 1)?;
                self.next = Proposal::Block(b);
            }
            _ if ended => {}
            (_, Some(ids)) => {
                // the ring takes the committed rows only (the reference runtime's depth-0 append); the copy is the next
                // block
                let at = self.rings.offset();
                d.prime(&mut self.rings, &committed()?, at)?;
                for k in self.rings.keys().iter().flatten() {
                    async_eval(&[k])?;
                }
                self.next = Proposal::Copy(ids);
            }
            _ => {
                after = Some(AfterRead {
                    taps: committed()?,
                    anchor,
                    uniforms: p.draft_uniforms().to_vec(),
                })
            }
        }
        self.next_main = Array::from_slice(&[anchor], &[1]);
        #[cfg(test)]
        {
            self.test.last = Some(tests::Last {
                drafts: packet[1 + r..1 + r + k].iter().map(|&t| t as u32).collect(),
                targets: targets.clone(),
                taps: out.taps.clone(),
            });
        }
        Ok(Settled {
            t0: p.t0,
            emitted: Emitted {
                tokens,
                logprobs,
                ended,
            },
            after,
            record: CycleRecord {
                rows: r,
                depth: p.block_depth,
                accepted,
                accepted_in_graph: in_graph,
                prepared: was_prepared,
                adopted,
                exact,
                copy: p.proposed.copy,
                ms: 0.0,
                conf: p.proposed.conf,
                head: p.proposed.head,
                survival: p.rules[0].is_some(),
                call_rows: r,
                call_streams: 1,
                others: 0,
                call_draft_rows: self.depth,
            },
        })
    }

    /// The after-read draft [`Cycle::settle`] asked for: drafts the next block from the committed taps and anchor.
    fn draft_after(&mut self, d: &Draft, a: &AfterRead, comm: &dyn Collective) -> Result<()> {
        let anchor = Array::from_slice(&[a.anchor], &[1]);
        let pick = self.next_pick(d, &a.uniforms, self.next_rule);
        let mut block = d.draft_with(
            &mut self.rings,
            &a.taps,
            &anchor,
            self.depth,
            &self.biases,
            pick,
            comm,
        )?;
        self.confide(d, &mut block, &anchor, self.next_rule)?;
        async_eval(&block.arrays())?;
        self.next = Proposal::Block(block);
        Ok(())
    }

    /// 10. The record (its time now); the adaptive depth sees R and the final m.
    ///
    /// It sees nothing of a block that [`survival`] drafted, and keeps its state across those.
    /// Alone, or at a batched call's (cost, others) when two or more streams verified in it
    /// ([`adapt::call_inputs`]).
    fn finish(&mut self, s: Settled, batch: Option<(f64, f64)>) -> Emitted {
        let mut record = s.record;
        match batch {
            _ if record.survival => {}
            None => self
                .adapt
                .observe(record.depth, record.rows, record.accepted),
            Some((cost, others)) => {
                self.adapt
                    .observe_batch(record.depth, record.accepted, cost, others)
            }
        }
        record.ms = s.t0.elapsed().as_secs_f64() * 1e3;
        self.records.push(record);
        s.emitted
    }
}
