//! Two engines (rank 0 and rank 1) over loopback TCP, driving coupled fake models.
//!
//! Every wait is bounded: a hang fails the test instead of blocking it.

mod fake;
#[path = "loopback/patience.rs"]
mod patience;
#[path = "loopback/vision.rs"]
mod vision;

use std::collections::HashSet;
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use anyhow::Result;
use fake::pair::{
    Admission, Pair, WAIT, cap, finish, hello, next, result, start_inbox, start_with,
};
use fake::{
    Call, Calls, Carry, EOS, FakeModel, FakePrefix, Log, Op, Ops, Pacing, Run, VOCAB, enqueue,
    open_ledger, reference, spec_expected, spec_reference,
};
use leo_engine::control::{Conn, HelloReply, Recv};
use leo_engine::control::{MemoryReport, Report, hello_follower};
use leo_engine::engine::ThrottleSource;
use leo_engine::pacer::{Energy, MAX_DECODE_GAP};
use leo_engine::timeline::ServeTimeline;
use leo_engine::{
    Admit, Ahead, Calibration, Control, DeepStep, Engine, EngineHandle, Event, FinishReason, Hello,
    Ledger, MemoryGuard, NoCache, PhaseCode, PowerSource, PrefixPlan, Request, SamplingParams,
    SetDigest, Throttle, Tick, TokenDigest, Work, sampling,
};
use rand_chacha::ChaCha20Rng;
use rand_core::{Rng, SeedableRng};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::timeout;

fn start(h0: Hello, h1: Hello, m0: FakeModel, m1: FakeModel) -> Pair {
    start_with(h0, h1, m0, m1, NoCache, NoCache, cap(1))
}

fn runs(log: &Log) -> Vec<Run> {
    log.lock().unwrap().clone()
}

fn ops(o: &Ops) -> Vec<Op> {
    o.lock().unwrap().clone()
}

/// Waits until a prefill slice of run `run` started on the rank of `o`.
async fn wait_for_prefill(o: &Ops, run: usize) {
    let deadline = Instant::now() + WAIT;
    while !ops(o)
        .iter()
        .any(|op| matches!(op, &Op::Prefill { run: r, .. } if r == run))
    {
        assert!(Instant::now() < deadline, "no prefill of run {run}");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// The number of times the model calls return to a run after working on another: 0 when the runs ran one after
/// the other.
fn returns(ops: &[Op]) -> usize {
    let mut seen = HashSet::new();
    let mut n = 0;
    for (i, op) in ops.iter().enumerate() {
        let r = op.run();
        if i > 0 && ops[i - 1].run() != r && seen.contains(&r) {
            n += 1;
        }
        seen.insert(r);
    }
    n
}

/// What the test client does with a request.
#[derive(Clone, Copy, Debug)]
enum Client {
    /// Read everything.
    Read,
    /// `cancel()` once this many tokens arrived (0: right after submit, often while queued).
    CancelAfter(usize),
    /// A stop string: `cancel()` when this token shows up.
    StopOn(u32),
    /// A two-token stop string.
    StopOnPair(u32, u32),
    /// Drop the receiver once this many tokens arrived (0: right after submit).
    Disconnect(usize),
    /// Sends parameters the engine refuses.
    Invalid,
}

struct Seen {
    events: Vec<Event>,
    /// Tokens seen when the client cancelled or disconnected.
    acted_at: Option<usize>,
}

async fn consume(
    handle: EngineHandle,
    id: u64,
    client: Client,
    mut rx: UnboundedReceiver<Event>,
) -> Seen {
    let mut events = vec![];
    let mut tokens = vec![];
    let mut acted_at = None;
    if let Client::CancelAfter(0) = client {
        handle.cancel(id);
        acted_at = Some(0);
    }
    if let Client::Disconnect(0) = client {
        return Seen {
            events,
            acted_at: Some(0),
        };
    }
    while let Some(ev) = next(&mut rx).await {
        let end = !matches!(ev, Event::Token { .. });
        if let Event::Token { token, .. } = ev {
            tokens.push(token);
        }
        events.push(ev);
        if end {
            break;
        }
        let n = tokens.len();
        let fire = match client {
            Client::CancelAfter(k) => n == k,
            Client::StopOn(t) => tokens[n - 1] == t,
            Client::StopOnPair(a, b) => n >= 2 && tokens[n - 2..] == [a, b],
            Client::Disconnect(k) => {
                if n == k {
                    return Seen {
                        events,
                        acted_at: Some(n),
                    };
                }
                false
            }
            Client::Read | Client::Invalid => false,
        };
        if fire && acted_at.is_none() {
            handle.cancel(id);
            acted_at = Some(n);
        }
    }
    Seen { events, acted_at }
}

fn below(rng: &mut ChaCha20Rng, n: u64) -> u64 {
    rng.next_u64() % n
}

fn random_request(
    rng: &mut ChaCha20Rng,
    id: u64,
    used: &mut HashSet<Vec<u32>>,
) -> (Request, Client) {
    let prompt = loop {
        let len = if below(rng, 8) == 0 {
            1
        } else {
            1 + below(rng, 40) as usize
        };
        let p: Vec<u32> = (0..len).map(|_| below(rng, VOCAB as u64) as u32).collect();
        if used.insert(p.clone()) {
            break p;
        }
    };
    let sampled = below(rng, 2) == 0;
    let params = SamplingParams {
        temperature: if sampled {
            0.3 + below(rng, 15) as f32 * 0.1
        } else {
            0.0
        },
        top_p: if below(rng, 2) == 0 {
            1.0
        } else {
            0.5 + below(rng, 5) as f32 * 0.1
        },
        seed: rng.next_u64(),
        max_tokens: 1 + below(rng, 48) as u32,
        stop_token_ids: (0..below(rng, 3))
            .map(|_| below(rng, VOCAB as u64) as u32)
            .collect(),
        logprobs: below(rng, 2) == 0,
        top_logprobs: 0,
        ignore_eos: below(rng, 6) == 0,
    };
    let client = match below(rng, 20) {
        0..=6 => Client::Read,
        7..=9 => Client::CancelAfter(below(rng, 12) as usize),
        10..=11 => Client::StopOn(below(rng, VOCAB as u64) as u32),
        12 => Client::StopOnPair(
            below(rng, VOCAB as u64) as u32,
            below(rng, VOCAB as u64) as u32,
        ),
        13..=15 => Client::Disconnect(below(rng, 10) as usize),
        16 => Client::CancelAfter(0),
        17 => Client::Disconnect(0),
        _ => {
            if below(rng, 3) == 0 {
                Client::Invalid
            } else {
                Client::Read
            }
        }
    };
    let mut r = Request {
        id,
        prompt,
        params,
        priority: 0,
    };
    if let Client::Invalid = client {
        match below(rng, 3) {
            0 => r.params.top_p = 0.0,
            1 => r.params.max_tokens = 0,
            _ => r.prompt.clear(),
        }
    }
    (r, client)
}

#[derive(Default, Debug)]
struct Stats {
    runs: usize,
    decode_steps: usize,
    stop: usize,
    length: usize,
    cancelled_running: usize,
    /// Cancelled or disconnected after their cache was made and before their first decode tick.
    cancelled_before_decode: usize,
    cancelled_queued: usize,
    disconnected_running: usize,
    disconnected_unstarted: usize,
    invalid: usize,
    /// Lookahead steps run and not committed.
    discarded: usize,
    /// Speculative cycles run.
    cycles: usize,
    /// Speculative cycles that emitted more than one token.
    multi_token_cycles: usize,
    /// Speculative requests whose last cycle a stop token or `max_tokens` cut short.
    cut_cycles: usize,
    /// Sampled requests that ran speculatively, and those of them a cancel ended.
    sampled_spec: usize,
    sampled_spec_cancelled: usize,
    /// Sampled requests that ran plainly, and their lookahead steps run and not committed.
    sampled_plain: usize,
    sampled_discarded: usize,
    /// Times the model calls returned to a sequence after another's ([`returns`]).
    returns: usize,
    /// Batched steps run.
    batches: usize,
    /// Batched DSpark cycles run.
    spec_batches: usize,
    /// Requests a speculative model decoded plainly (it declined them).
    declined: usize,
    /// The most sequence caches alive at once.
    max_live: usize,
}

/// Whether `run` is the run of `r`: built on its context (a part of it, when it ended mid-prefill), and (once it
/// decoded) from its last token.
fn run_of(run: &Run, r: &Request) -> bool {
    let n = r.prompt.len();
    let ctx = run.ctx();
    match run.decodes.first() {
        Some(&d) => ctx == r.prompt[..n - 1] && d == r.prompt[n - 1],
        // A first slice is never empty (no prefix cache here): only an empty context leaves an empty run.
        None => r.prompt[..n - 1].starts_with(&ctx) && ctx.is_empty() == (n == 1),
    }
}

/// Check one request's events (if read) and its run (if started) against the reference. `spec`: the models decode it
/// speculatively.
fn check_request(
    r: &Request,
    client: Client,
    seen: &Seen,
    run: Option<&Run>,
    spec: bool,
    stats: &mut Stats,
) {
    let id = r.id;
    if let Client::Invalid = client {
        assert!(
            matches!(seen.events[..], [Event::Error { id: e, .. }] if e == id),
            "{id}: {:?}",
            seen.events
        );
        assert!(run.is_none(), "{id}: invalid request ran");
        stats.invalid += 1;
        return;
    }
    let exp = if spec {
        spec_expected(&r.prompt, &r.params)
    } else {
        reference(&r.prompt, &r.params)
    };
    // Plain decode at its end: a lookahead step and the step built ahead on a cancel.
    let plain_end = run.is_some_and(|r| r.cycles.is_none());
    // The run, when there is one: committed decode inputs follow the reference and stop no later than it does.
    // Only a plain request (greedy or sampled) that stops (EOS, stop id) before `max_tokens` runs one step more,
    // the lookahead step it builds before reading its stop token; that step is not committed. A cancelled plain
    // one commits the step its last tick built ahead. A speculative one runs whole cycles of the reference's
    // (`spec_reference`), as many as it ran, and commits every token it emitted. A plain sampled one takes one
    // uniform of its seed's stream per step run, in order; nothing else takes the plain picks' uniforms.
    if let Some(run) = run {
        let (c, d) = (&run.cache, &run.decodes);
        assert!(run_of(run, r), "{id}");
        assert!(
            c.len() as u32 <= exp.steps,
            "{id}: committed {} steps, natural end {}",
            c.len(),
            exp.steps
        );
        for (i, &t) in c.iter().enumerate().skip(1) {
            assert_eq!(t, exp.tokens[i - 1].0, "{id}: decode input {i}");
        }
        assert!(d.len() >= c.len() && d[..c.len()] == c[..], "{id}");
        let greedy = r.params.temperature == 0.0;
        if d.is_empty() {
            assert!(run.cycles.is_none(), "{id}");
            stats.cancelled_before_decode += 1;
        } else {
            assert_eq!(run.cycles.is_some(), spec, "{id}: speculative decode");
        }
        if let Some(cycles) = &run.cycles {
            let want = spec_reference(&r.prompt, &r.params);
            let emitted: Vec<usize> = want.iter().map(|w| w.1).collect();
            assert!(
                cycles.len() <= want.len() && cycles[..] == emitted[..cycles.len()],
                "{id}: cycles {cycles:?}, reference {want:?}"
            );
            assert_eq!(
                cycles.iter().sum::<usize>(),
                d.len(),
                "{id}: tokens of the cycles"
            );
            stats.cycles += cycles.len();
            if !greedy {
                stats.sampled_spec += 1;
            }
            stats.multi_token_cycles += cycles.iter().filter(|&&n| n > 1).count();
            let last = want[want.len() - 1];
            if cycles.len() == want.len() && last.1 < last.0 {
                stats.cut_cycles += 1;
            }
        }
        let plain_sampled = !greedy && run.cycles.is_none() && !d.is_empty();
        let want_u: Vec<f32> = if plain_sampled {
            let mut rng = sampling::rng(r.params.seed);
            (0..d.len()).map(|_| sampling::uniform(&mut rng)).collect()
        } else {
            vec![]
        };
        assert_eq!(run.uniforms, want_u, "{id}: uniforms taken");
        let lookahead = plain_end
            && exp.reason == FinishReason::Stop
            && exp.steps < r.params.max_tokens
            && c.len() as u32 == exp.steps;
        let extra = d.len() - c.len();
        assert!(
            extra == 0 || (extra == 1 && lookahead),
            "{id}: ran {} steps, committed {}",
            d.len(),
            c.len()
        );
        if let Client::Read = client {
            assert_eq!(extra == 1, lookahead, "{id}: lookahead step");
        }
        stats.runs += 1;
        stats.decode_steps += d.len();
        stats.discarded += extra;
        if plain_sampled {
            stats.sampled_plain += 1;
            stats.sampled_discarded += extra;
        }
    }
    let disconnected = matches!(client, Client::Disconnect(_))
        && seen
            .events
            .last()
            .is_none_or(|e| matches!(e, Event::Token { .. }));
    // Events: tokens with steps 0, 1, ... matching the reference, then (unless disconnected) one Done.
    let tokens: Vec<_> = seen
        .events
        .iter()
        .filter_map(|e| match e {
            Event::Token {
                id: i,
                step,
                token,
                logprob,
                ..
            } => Some((*i, *step, *token, *logprob)),
            _ => None,
        })
        .collect();
    for (k, &(i, step, token, logprob)) in tokens.iter().enumerate() {
        assert_eq!((i, step), (id, k as u32), "{id}: token event {k}");
        assert_eq!(token, exp.tokens[k].0, "{id}: token {k}");
        assert_eq!(
            logprob,
            r.params.logprobs.then_some(exp.tokens[k].1),
            "{id}: logprob {k}"
        );
    }
    if disconnected {
        assert_eq!(seen.events.len(), tokens.len(), "{id}");
        if run.is_some() {
            stats.disconnected_running += 1;
        } else {
            stats.disconnected_unstarted += 1;
        }
        return;
    }
    let n = tokens.len();
    assert_eq!(seen.events.len(), n + 1, "{id}: {:?}", seen.events.last());
    let Some(&Event::Done {
        id: did,
        reason,
        prompt_tokens,
        completion_tokens,
        cached_tokens,
    }) = seen.events.last()
    else {
        panic!("{id}: ends with {:?}", seen.events.last());
    };
    assert_eq!(
        (did, prompt_tokens, completion_tokens, cached_tokens),
        (id, r.prompt.len() as u32, n as u32, 0),
        "{id}"
    );
    match reason {
        FinishReason::Cancelled => {
            let acted = seen
                .acted_at
                .unwrap_or_else(|| panic!("{id}: cancelled without a cancel"));
            assert!(n >= acted, "{id}: {n} tokens < {acted} seen at cancel");
            match run {
                Some(run) => {
                    // At a tick boundary: a plain sequence holds the step its last tick built ahead.
                    let committed = match (run.decodes.is_empty(), plain_end) {
                        (true, _) => 0,
                        (false, false) => n,
                        (false, true) => n + 1,
                    };
                    assert_eq!(
                        (run.cache.len(), run.decodes.len()),
                        (committed, committed),
                        "{id}: cancelled steps"
                    );
                    stats.cancelled_running += 1;
                    if run.cycles.is_some() && r.params.temperature > 0.0 {
                        stats.sampled_spec_cancelled += 1;
                    }
                }
                None => {
                    assert_eq!(n, 0, "{id}");
                    stats.cancelled_queued += 1;
                }
            }
        }
        natural => {
            assert_eq!(natural, exp.reason, "{id}");
            assert_eq!(n, exp.tokens.len(), "{id}");
            let run = run.unwrap_or_else(|| panic!("{id}: finished without running"));
            assert_eq!(run.cache.len() as u32, exp.steps, "{id}");
            match natural {
                FinishReason::Stop => stats.stop += 1,
                _ => stats.length += 1,
            }
        }
    }
    if let Client::Read = client {
        assert_ne!(reason, FinishReason::Cancelled, "{id}");
    }
}

/// The batched steps of a workload: the models' `max_batch` and `max_spec_batch`, and rank 0's `dspark_batch_from`
/// (None: not set); and the requests the models decline to decode speculatively.
#[derive(Clone, Copy, Debug)]
struct Batch {
    max: usize,
    spec_max: usize,
    spec_from: Option<usize>,
    decline: fn(&SamplingParams) -> bool,
}

/// A model without a batched step.
const UNBATCHED: Batch = Batch {
    max: 1,
    spec_max: 1,
    spec_from: None,
    decline: |_| false,
};

/// Many requests with random parameters and clients, up to `cap` at once; both ranks must run identical steps and
/// tokens, every request those of the reference (as if alone). `spec`: the models decode every request
/// speculatively that `batch.decline` does not decline; `batch`: how they batch.
async fn run_workload(seed: u64, count: u64, spec: bool, cap: usize, batch: Batch) -> Stats {
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.spec, m1.spec) = (spec, spec);
    (m0.decline, m1.decline) = (batch.decline, batch.decline);
    (m0.max_batch, m1.max_batch) = (batch.max, batch.max);
    (m0.max_spec_batch, m1.max_spec_batch) = (batch.spec_max, batch.spec_max);
    // Priority slots on, as configured by default: with every priority 0 they are never used.
    let admission = Admission {
        dspark_batch_from: batch.spec_from,
        priority_slots: Some(leo_engine::DEFAULT_PRIORITY_SLOTS),
        ..self::cap(cap)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    let engine = pair.handle.clone();
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let mut used = HashSet::new();
    let mut tasks = vec![];
    let mut reqs = vec![];
    for id in 0..count {
        let (r, client) = random_request(&mut rng, id, &mut used);
        let rx = engine.submit(r.clone());
        tasks.push(tokio::spawn(consume(engine.clone(), id, client, rx)));
        reqs.push((r, client));
        // Bursts and pauses: requests queue up, and the engine also goes idle.
        if below(&mut rng, 6) == 0 {
            tokio::time::sleep(Duration::from_millis(below(&mut rng, 8))).await;
        }
    }
    let mut seen = vec![];
    for t in tasks {
        seen.push(timeout(WAIT, t).await.expect("client timed out").unwrap());
    }
    let (logs, calls, live) = (pair.logs.clone(), pair.ops.clone(), pair.live.clone());
    drop(engine);
    finish(pair);

    let runs0 = runs(&logs[0]);
    let runs1 = runs(&logs[1]);
    assert_eq!(runs0.len(), runs1.len(), "per-rank request counts");
    for (i, (a, b)) in runs0.iter().zip(&runs1).enumerate() {
        assert_eq!(a, b, "run {i}: ranks differ");
    }
    let ops0 = ops(&calls[0]);
    assert_eq!(ops0, ops(&calls[1]), "the ranks' model calls differ");
    // Runs start in submission order (FIFO admission, FIFO prefill).
    let mut next_run = 0;
    let mut stats = Stats::default();
    for ((r, client), seen) in reqs.iter().zip(&seen) {
        let run = match (client, runs0.get(next_run)) {
            (Client::Invalid, _) => None,
            (_, Some(run)) if run_of(run, r) => {
                next_run += 1;
                Some(run)
            }
            _ => None,
        };
        let spec_run = spec && !(batch.decline)(&r.params);
        check_request(r, *client, seen, run, spec_run, &mut stats);
        stats.declined +=
            usize::from(spec && run.is_some_and(|r| !r.decodes.is_empty() && !spec_run));
    }
    assert_eq!(next_run, runs0.len(), "every run belongs to a request");
    stats.returns = returns(&ops0);
    stats.batches = ops0
        .iter()
        .filter(|o| matches!(o, Op::Batch { .. }))
        .count();
    stats.spec_batches = ops0
        .iter()
        .filter(|o| matches!(o, Op::SpecBatch { .. }))
        .count();
    if batch.max == 1 {
        assert_eq!(stats.batches, 0, "{stats:?}");
    }
    if batch.spec_max == 1 || batch.spec_from.is_none() {
        assert_eq!(stats.spec_batches, 0, "{stats:?}");
    }
    stats.max_live = live[0].lock().unwrap().max;
    assert_eq!(stats.max_live, live[1].lock().unwrap().max);
    assert!(stats.max_live <= cap, "{stats:?}");
    if cap == 1 {
        assert_eq!(stats.returns, 0, "one at a time: no interleaving");
    }
    stats
}

/// The sums of `run_workload` over seeds `1000..1004`, 150 requests each, up to `cap` at once.
async fn workloads(spec: bool, cap: usize, batch: Batch) -> Stats {
    let mut total = Stats::default();
    for seed in 0..4 {
        let s = run_workload(1000 + seed, 150, spec, cap, batch).await;
        eprintln!("seed {seed}: {s:?}");
        total.runs += s.runs;
        total.cancelled_running += s.cancelled_running;
        total.cancelled_before_decode += s.cancelled_before_decode;
        total.cancelled_queued += s.cancelled_queued;
        total.disconnected_running += s.disconnected_running;
        total.stop += s.stop;
        total.length += s.length;
        total.discarded += s.discarded;
        total.cycles += s.cycles;
        total.multi_token_cycles += s.multi_token_cycles;
        total.cut_cycles += s.cut_cycles;
        total.sampled_spec += s.sampled_spec;
        total.sampled_spec_cancelled += s.sampled_spec_cancelled;
        total.sampled_plain += s.sampled_plain;
        total.sampled_discarded += s.sampled_discarded;
        total.returns += s.returns;
        total.batches += s.batches;
        total.spec_batches += s.spec_batches;
        total.declined += s.declined;
        total.max_live = total.max_live.max(s.max_live);
    }
    // The workload exercises every path.
    assert!(total.stop > 20 && total.length > 20, "{total:?}");
    assert!(
        total.cancelled_running > 20 && total.disconnected_running > 10,
        "{total:?}"
    );
    if cap > 1 {
        assert!(total.returns > 100 && total.max_live == cap, "{total:?}");
    } else {
        assert!(total.cancelled_queued > 0, "{total:?}");
    }
    total
}

fn assert_plain(total: &Stats) {
    assert!(total.discarded > 10, "{total:?}");
    assert!(
        total.sampled_plain > 100 && total.sampled_discarded > 5,
        "{total:?}"
    );
    assert_eq!(total.cycles, 0, "{total:?}");
}

/// The same workloads with speculative decode: every request, greedy or sampled, runs the reference's cycles (cut
/// by `max_tokens` and stop tokens, ended early only by cancels at a tick boundary) and reports the reference's
/// tokens (plain greedy's, or the fake's speculative sampler's); nothing runs in vain.
fn assert_spec(total: &Stats) {
    assert_eq!(total.discarded, 0, "{total:?}");
    assert!(
        total.multi_token_cycles > 100 && total.cut_cycles > 20,
        "{total:?}"
    );
    assert!(
        total.sampled_spec > 100 && total.sampled_spec_cancelled > 10,
        "{total:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn random_workloads_run_identically_on_both_ranks() {
    assert_plain(&workloads(false, 1, UNBATCHED).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn random_interleaved_workloads_equal_the_reference_on_both_ranks() {
    let total = workloads(false, 4, UNBATCHED).await;
    assert_plain(&total);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn random_speculative_workloads_run_identically_on_both_ranks() {
    assert_spec(&workloads(true, 1, UNBATCHED).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn random_interleaved_speculative_workloads_equal_the_reference_on_both_ranks() {
    assert_spec(&workloads(true, 4, UNBATCHED).await);
}

/// The batched configurations of the random workloads: (cap, max_batch).
const BATCHED: [(usize, usize); 2] = [(4, 4), (8, 8)];

/// Plain workloads with batched steps: every request, greedy or sampled, reports its reference's events as alone,
/// runs and commits the same steps, and takes the same uniforms, on both ranks alike (the fake's rows are exact).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "check-long: runs the full randomized plain batching matrix on two loopback ranks"]
async fn random_batched_workloads_equal_the_reference_on_both_ranks_long() {
    for (cap, max) in BATCHED {
        let batch = Batch { max, ..UNBATCHED };
        let total = workloads(false, cap, batch).await;
        assert_plain(&total);
        assert!(total.batches > 200, "{batch:?}: {total:?}");
    }
}

/// The requests a model declines in the workloads that mix DSpark and plain decode: one in three.
fn one_in_three(p: &SamplingParams) -> bool {
    p.seed.is_multiple_of(3)
}

/// Speculative workloads whose model declines some requests, with both batched steps: the declined ones share plain
/// batches, the others DSpark cycles. Each reports the reference of how it decodes, runs its steps or cycles as
/// alone and takes the same uniforms; both ranks alike.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "check-long: runs the full randomized speculative batching matrix on two loopback ranks"]
async fn random_batched_speculative_workloads_equal_their_reference_on_both_ranks_long() {
    for (cap, max) in [(4, 4), (6, 3)] {
        let batch = Batch {
            max,
            spec_max: max,
            spec_from: Some(2),
            decline: one_in_three,
        };
        let total = workloads(true, cap, batch).await;
        assert!(
            total.batches > 200
                && total.spec_batches > 200
                && total.declined > 20
                && total.discarded > 10
                && total.cycles > 100,
            "{batch:?}: {total:?}"
        );
    }
}

/// Speculative workloads with batched DSpark cycles: requests start alone (their first cycle), then share
/// batched cycles; every one reports its reference's events and runs the reference's cycles, as alone, on both
/// ranks alike (the fake's batched cycle runs each row's own cycle). No request of a model that decodes all of them
/// speculatively runs in a plain batched step; those a model declines do, beside the others' cycles.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn random_batched_dspark_workloads_equal_their_reference_on_both_ranks() {
    let all = Batch {
        max: 4,
        spec_max: 4,
        spec_from: Some(2),
        ..UNBATCHED
    };
    let total = workloads(true, 4, all).await;
    assert_spec(&total);
    assert!(
        total.spec_batches > 200 && total.batches == 0 && total.declined == 0,
        "{all:?}: {total:?}"
    );
    let mixed = Batch {
        decline: one_in_three,
        spec_max: 2,
        ..all
    };
    let total = workloads(true, 4, mixed).await;
    assert!(
        total.spec_batches > 40 && total.batches > 200 && total.declined > 20 && total.cycles > 100,
        "{mixed:?}: {total:?}"
    );
}

fn refused(h1: Hello, field: &str) {
    let (m0, m1) = FakeModel::pair();
    let pair = start(hello(), h1, m0, m1);
    let e0 = result(&pair.leader, "rank 0").expect_err("rank 0 accepted a mismatched hello");
    let e1 = result(&pair.follower, "rank 1").expect_err("rank 1 accepted a mismatched hello");
    for e in [&e0, &e1] {
        let msg = format!("{e:#}");
        assert!(msg.contains("refused") && msg.contains(field), "{msg}");
    }
    assert!(runs(&pair.logs[0]).is_empty() && runs(&pair.logs[1]).is_empty());
    let mut rx = pair.handle.submit(Request {
        id: 1,
        prompt: vec![1, 2],
        params: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            max_tokens: 4,
            stop_token_ids: vec![],
            logprobs: false,
            top_logprobs: 0,
            ignore_eos: false,
        },
        priority: 0,
    });
    assert!(matches!(rx.try_recv(), Ok(Event::Error { id: 1, .. })));
}

#[test]
fn hello_mismatch_is_refused_on_both_ranks() {
    let h = hello();
    refused(
        Hello {
            config_sha: [8; 32],
            ..h.clone()
        },
        "config_sha",
    );
    refused(
        Hello {
            layout_sha: [8; 32],
            ..h.clone()
        },
        "layout_sha",
    );
    refused(
        Hello {
            build: "other".into(),
            ..h.clone()
        },
        "build",
    );
}

fn long_request(id: u64) -> Request {
    Request {
        id,
        prompt: vec![3, 1, 4, 1, 5],
        params: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            max_tokens: 1_000_000,
            stop_token_ids: vec![],
            logprobs: false,
            top_logprobs: 0,
            ignore_eos: true,
        },
        priority: 0,
    }
}

/// A greedy request for `prompt`.
fn greedy_request(id: u64, prompt: Vec<u32>, max_tokens: u32, stop_token_ids: Vec<u32>) -> Request {
    Request {
        id,
        prompt,
        params: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            max_tokens,
            stop_token_ids,
            logprobs: true,
            top_logprobs: 0,
            ignore_eos: false,
        },
        priority: 0,
    }
}

/// [`greedy_request`] at `temperature` (seed 0; sampled for `temperature > 0`).
fn request_at(
    id: u64,
    prompt: Vec<u32>,
    max_tokens: u32,
    stop_token_ids: Vec<u32>,
    temperature: f32,
) -> Request {
    let mut r = greedy_request(id, prompt, max_tokens, stop_token_ids);
    r.params.temperature = temperature;
    r
}

/// A two- or three-token prompt whose decode at `temperature` picks EOS at step `steps - 1` (`steps` steps, EOS
/// not reported).
fn eos_prompt(steps: u32, temperature: f32) -> Vec<u32> {
    let two = (0..VOCAB * VOCAB).map(|i| vec![i / VOCAB, i % VOCAB]);
    let three =
        (0..VOCAB * VOCAB * VOCAB).map(|i| vec![i / VOCAB / VOCAB, i / VOCAB % VOCAB, i % VOCAB]);
    two.chain(three)
        .find(|p| {
            let e = reference(
                p,
                &request_at(0, p.clone(), 1000, vec![], temperature).params,
            );
            e.reason == FinishReason::Stop && e.steps == steps
        })
        .unwrap_or_else(|| panic!("no prompt stops at EOS after {steps} steps"))
}

/// The events of `r` with nothing cancelled: the reference's tokens (`spec`: a speculative decode's,
/// [`spec_expected`]), then `Done`.
fn expected_events(r: &Request, spec: bool) -> Vec<Event> {
    let exp = if spec {
        spec_expected(&r.prompt, &r.params)
    } else {
        reference(&r.prompt, &r.params)
    };
    let mut want: Vec<Event> = exp
        .tokens
        .iter()
        .enumerate()
        .map(|(step, &(token, lp))| Event::Token {
            id: r.id,
            step: step as u32,
            token,
            logprob: r.params.logprobs.then_some(lp),
            top: vec![],
        })
        .collect();
    want.push(Event::Done {
        id: r.id,
        reason: exp.reason,
        prompt_tokens: r.prompt.len() as u32,
        completion_tokens: exp.tokens.len() as u32,
        cached_tokens: 0,
    });
    want
}

async fn collect(rx: &mut UnboundedReceiver<Event>) -> Vec<Event> {
    let mut events = vec![];
    while let Some(ev) = next(rx).await {
        events.push(ev);
    }
    events
}

#[tokio::test]
async fn serving_timeline_correlates_both_ranks_without_changing_events() {
    fn clock() -> u64 {
        use std::sync::atomic::{AtomicU64, Ordering};
        static CLOCK: AtomicU64 = AtomicU64::new(1);
        CLOCK.fetch_add(1, Ordering::Relaxed)
    }

    let files = [0, 1].map(|rank| {
        std::env::temp_dir().join(format!(
            "leo-engine-timeline-{}-rank{rank}.jsonl",
            std::process::id()
        ))
    });
    let [trace0, trace1] = files
        .each_ref()
        .map(|path| ServeTimeline::open(path, clock).unwrap());
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.max_batch, m1.max_batch) = (4, 4);
    m0.prefill_delay = Duration::from_millis(5);
    let pair = start_inbox(
        hello(),
        hello(),
        m0,
        m1,
        NoCache,
        NoCache,
        cap(2),
        None,
        [None, None],
        [Some(trace0.clone()), Some(trace1.clone())],
    );
    let requests = [1, 2].map(|id| {
        let mut request = request_at(id, vec![1, 2, 3, 4], 16, vec![], 0.9);
        request.params.ignore_eos = true;
        request
    });
    let [mut a, mut b] = requests.each_ref().map(|r| pair.handle.submit(r.clone()));
    let (a, b) = tokio::join!(collect(&mut a), collect(&mut b));
    assert_eq!(a, expected_events(&requests[0], false));
    assert_eq!(b, expected_events(&requests[1], false));
    finish(pair);

    for trace in [trace0, trace1] {
        assert!(trace.flush(WAIT));
    }
    let rows = files.map(|path| {
        let data = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        data.lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .collect::<Vec<_>>()
    });
    let select = |rank: usize, prefix: &str| {
        rows[rank]
            .iter()
            .filter(|row| row["name"].as_str().unwrap().starts_with(prefix))
            .map(|row| {
                (
                    row["id"].as_u64().unwrap(),
                    row["name"].as_str().unwrap(),
                    row["bytes"].as_u64().unwrap(),
                )
            })
            .collect::<Vec<_>>()
    };
    let ticks = select(0, "serve_apply_");
    assert!(
        ticks
            .iter()
            .any(|&(_, phase, _)| phase == "serve_apply_prefill")
    );
    assert!(
        ticks
            .iter()
            .any(|&(_, phase, n)| phase == "serve_apply_decode" && n == 2)
    );
    assert!(
        ticks
            .iter()
            .enumerate()
            .all(|(i, &(tick, _, _))| tick == (i + 1) as u64)
    );
    assert_eq!(ticks, select(1, "serve_apply_"));
    for (rank, phase) in ["serve_control_send", "serve_control_recv"]
        .into_iter()
        .enumerate()
    {
        assert_eq!(select(rank, phase).len(), ticks.len());
        assert!(
            rows[rank]
                .iter()
                .all(|row| row["start_ns"].as_u64() <= row["end_ns"].as_u64())
        );
        assert_eq!(
            select(rank, "serve_event_send").len(),
            if rank == 0 { 32 } else { 0 }
        );
    }
}

/// Plain requests, greedy and sampled, that end at step n by EOS, a stop id or `max_tokens` commit exactly the
/// steps plain decode runs, on both ranks: the lookahead step built after an EOS or stop id runs (on both ranks)
/// and is discarded; none is built past `max_tokens`. The reported tokens and reasons are the reference's; a
/// sampled request took one uniform per step run. The same holds with every case and a long request running
/// interleaved: the ends in the middle of the set leave the others unchanged; and batched, every case's steps in
/// batched steps, its ends in the middle of a batch.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plain_lookahead_commits_exactly_the_steps_up_to_the_end() {
    for temperature in [0.0, 0.9] {
        for (concurrent, batched) in [(false, false), (true, false), (true, true)] {
            lookahead_cases(temperature, concurrent, batched).await;
        }
    }
}

async fn lookahead_cases(temperature: f32, concurrent: bool, batched: bool) {
    let req = |id, prompt, max_tokens| request_at(id, prompt, max_tokens, vec![], temperature);
    let eos = eos_prompt(4, temperature);
    let mut stop_id = req(1, vec![2, 7, 1], 1000);
    stop_id.params.ignore_eos = true;
    let third = reference(&stop_id.prompt, &stop_id.params).tokens[2].0;
    stop_id.params.stop_token_ids = vec![third];
    let mut length = req(2, vec![3, 3], 5);
    length.params.ignore_eos = true;
    // (request, reason, steps committed, steps run)
    let cases = [
        (req(0, eos.clone(), 1000), FinishReason::Stop, 4, 5),
        // EOS at the last step `max_tokens` allows: no lookahead step to discard.
        (req(3, eos.clone(), 4), FinishReason::Stop, 4, 4),
        // `max_tokens` one past the EOS step: the lookahead step is built and discarded.
        (req(4, eos, 5), FinishReason::Stop, 4, 5),
        (length, FinishReason::Length, 5, 5),
    ];
    let stop_steps = reference(&stop_id.prompt, &stop_id.params).steps as usize;
    assert!(stop_steps <= 3, "stop id at step {}", stop_steps - 1);
    let cases: Vec<_> = cases
        .into_iter()
        .chain([(stop_id, FinishReason::Stop, stop_steps, stop_steps + 1)])
        .collect();

    let (mut m0, mut m1) = FakeModel::pair();
    if batched {
        (m0.max_batch, m1.max_batch) = (8, 8);
    }
    let admission = if concurrent {
        cap(cases.len() + 1)
    } else {
        cap(1)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    let what = format!("at {temperature}, concurrent {concurrent}, batched {batched}");
    // Interleaved: a long request runs throughout.
    let mut background = req(99, vec![6, 6, 6, 6, 6, 6], 60);
    background.params.ignore_eos = true;
    let mut bg = concurrent.then(|| pair.handle.submit(background.clone()));
    let mut rxs: Vec<_> = vec![];
    for (r, _, _, _) in &cases {
        let rx = pair.handle.submit(r.clone());
        if concurrent {
            rxs.push(rx);
        } else {
            let mut rx = rx;
            rxs.push(unbounded_closed(collect(&mut rx).await));
        }
    }
    for ((r, reason, _, _), rx) in cases.iter().zip(&mut rxs) {
        let events = collect(rx).await;
        let exp = reference(&r.prompt, &r.params);
        assert_eq!(exp.reason, *reason, "{} {what}", r.id);
        assert_eq!(events, expected_events(r, false), "{} {what}", r.id);
    }
    if let Some(bg) = &mut bg {
        assert_eq!(collect(bg).await, expected_events(&background, false));
    }
    let Pair {
        handle,
        leader,
        follower,
        logs,
        ops: o,
        ..
    } = pair;
    drop(handle);
    result(&leader, "rank 0").expect("rank 0");
    result(&follower, "rank 1").expect("rank 1");
    assert_eq!(ops(&o[0]), ops(&o[1]), "{what}");
    if batched {
        // Every case (runs 1..) decoded in batched steps beside another sequence.
        let all = ops(&o[0]);
        for run in 1..=cases.len() {
            assert!(
                all.iter().any(
                    |op| matches!(op, Op::Batch { runs } if runs.len() > 1 && runs.contains(&run))
                ),
                "{what}: run {run} never batched: {all:?}"
            );
        }
    } else if concurrent {
        assert!(returns(&ops(&o[0])) > 0, "{what}: no interleaving");
    }
    for log in &logs {
        let runs = runs(log);
        let runs = &runs[usize::from(concurrent)..];
        assert_eq!(runs.len(), cases.len());
        for (run, (r, _, committed, ran)) in runs.iter().zip(&cases) {
            assert_eq!(
                (run.cache.len(), run.decodes.len()),
                (*committed, *ran),
                "request {} {what}: (committed, run) steps",
                r.id
            );
            assert_eq!(run.decodes[..*committed], run.cache[..], "{}", r.id);
            let uniforms = if temperature > 0.0 { *ran } else { 0 };
            assert_eq!(run.uniforms.len(), uniforms, "{} {what}", r.id);
        }
    }
}

/// A receiver that yields `events` and ends.
fn unbounded_closed(events: Vec<Event>) -> UnboundedReceiver<Event> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    for e in events {
        tx.send(e).unwrap();
    }
    rx
}

/// A request at `temperature` (EOS ignored) whose last speculative cycle a stop id (`stop`) or `max_tokens` cuts
/// after its second token, where the cycle would emit three or more.
fn cut_inside_cycle(id: u64, stop: bool, temperature: f32) -> Request {
    for i in 0..VOCAB * VOCAB {
        let mut r = greedy_request(id, vec![i / VOCAB, i % VOCAB], 40, vec![]);
        r.params.ignore_eos = true;
        r.params.temperature = temperature;
        let tokens: Vec<u32> = spec_expected(&r.prompt, &r.params)
            .tokens
            .iter()
            .map(|t| t.0)
            .collect();
        let mut start = 0;
        for (natural, n) in spec_reference(&r.prompt, &r.params) {
            let second = tokens[start + 1];
            if natural >= 3 && n == natural && !tokens[..start + 1].contains(&second) {
                if stop {
                    r.params.stop_token_ids = vec![second];
                } else {
                    r.params.max_tokens = start as u32 + 2;
                }
                let cycles = spec_reference(&r.prompt, &r.params);
                assert_eq!(cycles.last(), Some(&(natural, 2)));
                return r;
            }
            start += n;
            if start + 1 >= tokens.len() {
                break;
            }
        }
    }
    panic!("no prompt cuts a cycle inside");
}

/// Speculative requests ending at the edges of a cycle report exactly the reference's events, on both ranks:
/// EOS on the first or second token, `max_tokens` 1, 2 and 3, a stop id and `max_tokens` inside a cycle, greedy
/// and sampled; one at a time and all at once. Each rank runs the reference's cycles and commits every token they
/// emit. Greedy requests report the events of plain greedy decode; sampled ones those of the fake's speculative
/// sampler, and plainly decoded (without spec) those of plain sampling.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn speculative_requests_report_the_reference_events() {
    let mut reqs = vec![
        greedy_request(0, eos_prompt(1, 0.0), 1000, vec![]),
        greedy_request(1, eos_prompt(2, 0.0), 1000, vec![]),
    ];
    for (id, max_tokens) in [(2, 1), (3, 2), (4, 3)] {
        let mut r = greedy_request(id, vec![5, 9, 2], max_tokens, vec![]);
        r.params.ignore_eos = true;
        reqs.push(r);
    }
    reqs.push(cut_inside_cycle(5, true, 0.0));
    reqs.push(cut_inside_cycle(6, false, 0.0));
    let mut sampled = greedy_request(7, vec![4, 4, 4], 20, vec![]);
    sampled.params.temperature = 0.8;
    reqs.push(sampled);
    for (id, max_tokens) in [(8, 1), (9, 2), (10, 3)] {
        let mut r = greedy_request(id, vec![5, 9, 2], max_tokens, vec![]);
        (r.params.ignore_eos, r.params.temperature, r.params.top_p) = (true, 1.3, 0.8);
        reqs.push(r);
    }
    reqs.push(cut_inside_cycle(11, true, 0.7));
    reqs.push(cut_inside_cycle(12, false, 1.1));
    // A sampled request that ends at EOS.
    let eos = (0..VOCAB * VOCAB)
        .map(|i| {
            let mut r = greedy_request(13, vec![i / VOCAB, i % VOCAB], 1000, vec![]);
            (r.params.temperature, r.params.seed) = (0.9, 77);
            r
        })
        .find(|r| spec_expected(&r.prompt, &r.params).reason == FinishReason::Stop)
        .unwrap();
    reqs.push(eos);

    let mut events = vec![];
    for concurrent in [false, true] {
        for spec in [false, true] {
            let (mut m0, mut m1) = FakeModel::pair();
            (m0.spec, m1.spec) = (spec, spec);
            let admission = if concurrent { cap(6) } else { cap(1) };
            let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
            let mut got = vec![];
            let mut rxs = vec![];
            for r in &reqs {
                let mut rx = pair.handle.submit(r.clone());
                if !concurrent {
                    rx = unbounded_closed(collect(&mut rx).await);
                }
                rxs.push(rx);
            }
            for (r, rx) in reqs.iter().zip(&mut rxs) {
                let one = collect(rx).await;
                assert_eq!(
                    one,
                    expected_events(r, spec),
                    "request {}, spec {spec}, concurrent {concurrent}",
                    r.id
                );
                got.push(one);
            }
            let logs = pair.logs.clone();
            finish(pair);
            let runs0 = runs(&logs[0]);
            assert_eq!(runs0, runs(&logs[1]), "spec {spec}: ranks differ");
            assert_eq!(runs0.len(), reqs.len());
            for (run, r) in runs0.iter().zip(&reqs) {
                let want = spec.then(|| {
                    spec_reference(&r.prompt, &r.params)
                        .iter()
                        .map(|w| w.1)
                        .collect()
                });
                assert_eq!(run.cycles, want, "request {}: cycles", r.id);
                if want.is_some() {
                    let steps = spec_expected(&r.prompt, &r.params).steps as usize;
                    assert_eq!(run.cache.len(), steps, "request {}", r.id);
                    assert_eq!(run.decodes, run.cache, "request {}", r.id);
                }
            }
            events.push(got);
        }
    }
    for (i, r) in reqs.iter().enumerate() {
        if r.params.temperature == 0.0 {
            assert_eq!(
                events[0][i], events[1][i],
                "request {}: speculative vs plain",
                r.id
            );
        }
    }
}

/// Plain sampled decode (a model without spec) is pinned: a seed's tokens and logprobs are those of
/// `sampling::sample_at` at the seed's uniforms ([`sampling::uniform`]), one per step, in step order.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plain_sampled_decode_keeps_a_seeds_tokens() {
    let mut r = greedy_request(1, vec![4, 4, 4], 12, vec![]);
    (r.params.temperature, r.params.top_p, r.params.seed) = (0.8, 0.9, 1234);
    r.params.ignore_eos = true;
    let (m0, m1) = FakeModel::pair();
    let pair = start(hello(), hello(), m0, m1);
    let mut rx = pair.handle.submit(r.clone());
    let mut tokens = vec![];
    while let Some(ev) = next(&mut rx).await {
        if let Event::Token { token, .. } = ev {
            tokens.push(token);
        }
    }
    assert_eq!(tokens, PINNED_SAMPLED);
    let logs = pair.logs.clone();
    finish(pair);
    let runs0 = runs(&logs[0]);
    assert_eq!(runs0, runs(&logs[1]));
    assert_eq!(runs0[0].cycles, None);
    assert_eq!(runs0[0].decodes.len(), 12);
    assert_eq!(runs0[0].uniforms.len(), 12);
}

/// [`plain_sampled_decode_keeps_a_seeds_tokens`]'s tokens, recorded when plain sampled decode moved to the GPU with
/// the lookahead (24-bit uniforms, the draw in index order). Before, a 53-bit uniform walked the nucleus in
/// probability order and the same seed gave [29, 1, 27, 11, 22, 5, 1, 23, 31, 20, 28, 21].
const PINNED_SAMPLED: [u32; 12] = [7, 31, 0, 11, 30, 8, 25, 25, 29, 6, 15, 8];

/// Four requests at once (cap 4), plain and speculative, greedy and sampled, with contexts of 9, 2, 13 and 1
/// tokens on a grid of 4: each reports the reference's events (as alone), and both ranks make the same model calls.
/// The first request runs alone while the others queue (its slow prefill), so the schedule is the policy's:
/// prefills run one at a time in admission order, each slice ends on the grid (a lone sequence's spans several
/// chunks), and once every sequence decodes, the ticks go round-robin in admission order, skipping the ended ones.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn interleaved_requests_tick_round_robin_and_equal_running_alone() {
    for spec in [false, true] {
        let (mut m0, mut m1) = FakeModel::pair();
        (m0.spec, m1.spec) = (spec, spec);
        (m0.prefill_delay, m1.prefill_delay) =
            (Duration::from_millis(40), Duration::from_millis(40));
        let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, cap(4));
        let reqs: Vec<Request> = [10usize, 3, 14, 2]
            .iter()
            .enumerate()
            .map(|(i, &len)| {
                let prompt = (0..len as u32)
                    .map(|k| (k * 5 + i as u32) % VOCAB)
                    .collect();
                let mut r = request_at(20 + i as u64, prompt, 9 + 3 * i as u32, vec![], 0.0);
                r.params.ignore_eos = true;
                if i % 2 == 1 {
                    (r.params.temperature, r.params.seed) = (0.8, 5 + i as u64);
                }
                r
            })
            .collect();
        // The first alone; the others once its prefill runs.
        let mut rxs = vec![pair.handle.submit(reqs[0].clone())];
        wait_for_prefill(&pair.ops[0], 0).await;
        rxs.extend(reqs[1..].iter().map(|r| pair.handle.submit(r.clone())));
        for (r, rx) in reqs.iter().zip(&mut rxs) {
            assert_eq!(
                collect(rx).await,
                expected_events(r, spec),
                "{} spec {spec}",
                r.id
            );
        }
        let (o, logs) = (pair.ops.clone(), pair.logs.clone());
        finish(pair);
        let all = ops(&o[0]);
        assert_eq!(all, ops(&o[1]), "spec {spec}: the ranks' calls differ");
        assert_eq!(runs(&logs[0]), runs(&logs[1]));
        // Prefills: FIFO, on the grid; the first alone in one slice of 9.
        let ctx: Vec<usize> = reqs.iter().map(|r| r.prompt.len() - 1).collect();
        let mut filled = vec![0; reqs.len()];
        let mut slices = vec![vec![]; reqs.len()];
        for op in &all {
            if let &Op::Prefill { run, tokens } = op {
                assert!(
                    (0..run).all(|e| filled[e] == ctx[e]),
                    "spec {spec}: run {run} prefilled before an earlier one: {all:?}"
                );
                filled[run] += tokens;
                slices[run].push(tokens);
                assert!(
                    filled[run].is_multiple_of(4) || filled[run] == ctx[run],
                    "{all:?}"
                );
            }
        }
        assert_eq!(filled, ctx);
        assert_eq!(
            slices,
            [vec![9], vec![2], vec![4, 4, 4, 1], vec![1]],
            "{all:?}"
        );
        // After the last prefill: one tick per call run (a plain first tick makes two calls), round-robin.
        let last_prefill = all
            .iter()
            .rposition(|o| matches!(o, Op::Prefill { .. }))
            .unwrap();
        let mut ticks: Vec<usize> = all[last_prefill + 1..].iter().map(Op::run).collect();
        ticks.dedup();
        for (k, w) in ticks.windows(2).enumerate() {
            let later: HashSet<usize> = ticks[k + 1..].iter().copied().collect();
            let want = (1..=reqs.len())
                .map(|d| (w[0] + d) % reqs.len())
                .find(|r| later.contains(r))
                .unwrap();
            assert_eq!(w[1], want, "spec {spec}: tick {k} of {ticks:?}");
        }
        assert!(ticks.len() > 4, "{ticks:?}");
    }
}

/// With a cap of 2, five requests queue FIFO: at most two caches live at once on each rank, the runs start in
/// submission order, the queued ones report their wait (`queue_ms`) and every row its `concurrency` (the first
/// ran alone at its start, the others joined one running request). A request cancelled while queued ends there,
/// with no run on either rank.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_cap_queues_requests_fifo() {
    let rows = leo_obs::rows::capture();
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.prefill_delay, m1.prefill_delay) = (Duration::from_millis(30), Duration::from_millis(30));
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, cap(2));
    let reqs: Vec<Request> = (0..5)
        .map(|i| {
            let mut r = request_at(47_100 + i, vec![1, 2, 3, 4, i as u32], 10, vec![], 0.0);
            r.params.ignore_eos = true;
            r
        })
        .collect();
    let rxs: Vec<_> = reqs.iter().map(|r| enqueue(&pair.handle, r)).collect();
    let queued = request_at(47_199, vec![9, 9], 10, vec![], 0.0);
    let mut rq = pair.handle.submit(queued.clone());
    pair.handle.cancel(queued.id);
    assert!(matches!(
        collect(&mut rq).await[..],
        [Event::Done {
            reason: FinishReason::Cancelled,
            completion_tokens: 0,
            ..
        }]
    ));
    for (r, rx) in reqs.iter().zip(rxs) {
        let got = collect(&mut rx.await).await;
        assert_eq!(got, expected_events(r, false), "{}", r.id);
    }
    let (logs, live) = (pair.logs.clone(), pair.live.clone());
    finish(pair);
    for rank in 0..2 {
        let runs = runs(&logs[rank]);
        assert_eq!(
            runs.len(),
            reqs.len(),
            "rank {rank}: the queued cancel never ran"
        );
        for (run, r) in runs.iter().zip(&reqs) {
            assert_eq!(run.prompt(), r.prompt, "rank {rank}: FIFO");
        }
        assert_eq!(live[rank].lock().unwrap().max, 2, "rank {rank}");
    }
    let all = rows.take_table("requests");
    let row = |id: u64| {
        all.iter()
            .find(|r| r["request_id"] == id.to_string().as_str())
            .unwrap_or_else(|| panic!("no row for {id}"))
            .clone()
    };
    let concurrency: Vec<u64> = reqs
        .iter()
        .map(|r| row(r.id)["concurrency"].as_u64().unwrap())
        .collect();
    assert_eq!(concurrency, [1, 2, 2, 2, 2]);
    for r in &reqs[2..] {
        let q = row(r.id)["queue_ms"].as_f64().unwrap();
        assert!(q > 10.0, "{}: queue_ms {q}", r.id);
    }
}

/// A request cancelled in the middle of its sliced prefill (while another decodes): it ends with no tokens, both
/// ranks insert the context prefilled so far (on the grid), and the other request is unchanged.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cancel_mid_prefill_inserts_the_part_prefilled() {
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.prefill_delay, m1.prefill_delay) = (Duration::from_millis(30), Duration::from_millis(30));
    let (p0, p1) = FakePrefix::pair(&m0, &m1);
    let calls = [p0.calls.clone(), p1.calls.clone()];
    let pair = start_with(hello(), hello(), m0, m1, p0, p1, cap(2));
    let mut short = greedy_request(1, vec![3, 3, 3], 400, vec![]);
    short.params.ignore_eos = true;
    let mut rs = pair.handle.submit(short.clone());
    assert!(matches!(next(&mut rs).await, Some(Event::Token { .. })));
    let long = greedy_request(2, (0..41).map(|i| i % VOCAB).collect(), 10, vec![]);
    let mut rl = pair.handle.submit(long.clone());
    // Cancel once its first slice ran (run 1).
    wait_for_prefill(&pair.ops[0], 1).await;
    pair.handle.cancel(2);
    assert_eq!(
        collect(&mut rl).await,
        [Event::Done {
            id: 2,
            reason: FinishReason::Cancelled,
            prompt_tokens: 41,
            completion_tokens: 0,
            cached_tokens: 0,
        }]
    );
    let mut rest = collect(&mut rs).await;
    rest.insert(0, expected_events(&short, false)[0].clone());
    assert_eq!(rest, expected_events(&short, false));
    finish(pair);
    let inserts: Vec<Vec<Call>> = calls
        .iter()
        .map(|c| {
            c.lock()
                .unwrap()
                .iter()
                .filter(|c| matches!(c, Call::Insert { id: 2, .. }))
                .cloned()
                .collect()
        })
        .collect();
    assert_eq!(inserts[0], inserts[1]);
    let [Call::Insert { ctx, decodes, .. }] = &inserts[0][..] else {
        panic!("{inserts:?}");
    };
    assert_eq!(*decodes, 0);
    assert!(
        ctx.len() >= 4 && ctx.len() < 40 && ctx.len().is_multiple_of(4),
        "inserted {} tokens",
        ctx.len()
    );
    assert_eq!(ctx[..], long.prompt[..ctx.len()]);
}

/// Cancels and disconnects in the middle of decoding, with other requests running interleaved or batched, plain
/// (greedy and sampled) and speculative: each lands at the next tick on both ranks, after the tokens the client saw;
/// the cancelled sequence's cache holds what its last tick built; the others report the reference's events.
async fn cancel_mid_decode(spec: bool, batched: bool, temperature: f32) {
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.spec, m1.spec) = (spec, spec);
    if batched {
        (m0.max_batch, m1.max_batch) = (4, 4);
        (m0.max_spec_batch, m1.max_spec_batch) = (4, 4);
    }
    let admission = if batched && spec {
        spec_batched(3, 2)
    } else {
        cap(3)
    };
    // The first prefill ends once all three are queued, so they decode together whatever the clients' timing.
    let (release, gate) = mpsc::channel();
    m0.prefill_gate = Some(Box::new(move || gate.recv_timeout(WAIT).unwrap()));
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    let engine = pair.handle.clone();
    let mut reqs = [long_request(1), long_request(2), long_request(3)];
    for (i, r) in reqs.iter_mut().enumerate() {
        r.prompt[0] = i as u32;
        (r.params.temperature, r.params.seed) = (temperature, 40 + i as u64);
    }
    reqs[2].params.max_tokens = 30;
    let clients = [Client::CancelAfter(5), Client::Disconnect(4), Client::Read];
    let tasks: Vec<_> = reqs
        .iter()
        .zip(clients)
        .map(|(r, c)| {
            let rx = engine.submit(r.clone());
            tokio::spawn(consume(engine.clone(), r.id, c, rx))
        })
        .collect();
    release.send(()).unwrap();
    let mut seen = vec![];
    for t in tasks {
        seen.push(timeout(WAIT, t).await.expect("client").unwrap());
    }
    let (logs, o) = (pair.logs.clone(), pair.ops.clone());
    drop(engine);
    finish(pair);
    let what = format!("spec {spec}, batched {batched}, temperature {temperature}");
    let runs0 = runs(&logs[0]);
    assert_eq!(runs0, runs(&logs[1]), "{what}");
    let all = ops(&o[0]);
    assert_eq!(all, ops(&o[1]), "{what}");
    if batched {
        assert!(
            all.iter().any(|op| match op {
                Op::Batch { runs } if !spec => runs.len() >= 2,
                Op::SpecBatch { runs } if spec => runs.len() >= 2,
                _ => false,
            }),
            "{what}: not batched: {all:?}"
        );
    } else {
        assert!(returns(&all) > 0, "{what}: not interleaved");
    }
    let mut stats = Stats::default();
    for ((r, c), (s, run)) in reqs.iter().zip(clients).zip(seen.iter().zip(&runs0)) {
        check_request(r, c, s, Some(run), spec, &mut stats);
    }
    assert_eq!(
        (
            stats.cancelled_running,
            stats.disconnected_running,
            stats.length
        ),
        (1, 1, 1),
        "{what}: {stats:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancels_mid_decode_plain_interleaved_greedy() {
    cancel_mid_decode(false, false, 0.0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancels_mid_decode_plain_interleaved_sampled() {
    cancel_mid_decode(false, false, 0.9).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancels_mid_decode_plain_batched_greedy() {
    cancel_mid_decode(false, true, 0.0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancels_mid_decode_plain_batched_sampled() {
    cancel_mid_decode(false, true, 0.9).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancels_mid_decode_spec_interleaved_greedy() {
    cancel_mid_decode(true, false, 0.0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancels_mid_decode_spec_interleaved_sampled() {
    cancel_mid_decode(true, false, 0.9).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancels_mid_decode_spec_batched_greedy() {
    cancel_mid_decode(true, true, 0.0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancels_mid_decode_spec_batched_sampled() {
    cancel_mid_decode(true, true, 0.9).await;
}

/// Rank 1 decides EOS differently (its model has an extra EOS token): it ends the request a tick early, and the
/// next tick's digest exposes the desync on rank 1, which fails with it (not with the fake's exchange timeout).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rank_that_ends_a_sequence_differently_fails_with_a_desync() {
    let (m0, mut m1) = FakeModel::pair();
    // A prompt whose greedy decode runs long before EOS.
    let r = (0..VOCAB * VOCAB)
        .map(|i| greedy_request(5, vec![i / VOCAB, i % VOCAB, 1], 40, vec![]))
        .find(|r| {
            let t = reference(&r.prompt, &r.params).tokens;
            t.len() > 8 && t[..2].iter().all(|x| x.0 != t[2].0)
        })
        .unwrap();
    let exp = reference(&r.prompt, &r.params);
    assert!(exp.tokens.len() > 4, "{:?}", exp.tokens);
    let third = exp.tokens[2].0;
    assert!(exp.tokens[..2].iter().all(|t| t.0 != third));
    m1.eos = vec![EOS, third];
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, cap(2));
    let mut other = long_request(6);
    other.params.max_tokens = 50;
    let mut rx = pair.handle.submit(r);
    let mut ro = pair.handle.submit(other);
    let e1 = result(&pair.follower, "rank 1").expect_err("rank 1 missed the desync");
    let msg = format!("{e1:#}");
    assert!(
        msg.contains("desync at tick") && msg.contains("digests differ"),
        "{msg}"
    );
    result(&pair.leader, "rank 0").expect_err("rank 0 went on");
    for rx in [&mut rx, &mut ro] {
        let ev = collect(rx).await;
        assert!(matches!(ev.last(), Some(Event::Error { .. })), "{ev:?}");
    }
}

/// The memory ledger: two requests whose reservations together exceed the budget run one after the other (the
/// second waits in the queue), where under a ledger that admits everything they interleave. A short prompt with a
/// large `max_tokens` runs when it fits alone and is refused when even alone it does not: by the checked submission
/// (the server's 413), and with an error if submitted unchecked, instead of waiting forever.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_memory_ledger_queues_what_does_not_fit_beside_the_running() {
    // 1000 bytes to use; 10 per token: a 5-token prompt with 50 tokens reserves 550.
    let ledger = |context_tokens| Ledger {
        guard: MemoryGuard {
            available: 1000,
            steady: 0,
            floor: 0,
            fixed: 0,
            per_token: 10,
            calibration: None,
            cache: 0,
            prefix_free: 0,
        },
        kv_per_token: 10,
        context_tokens,
    };
    // A context of 40 tokens caps each reservation at 400: then they fit together.
    for (memory, together) in [
        (ledger(1_000_000), false),
        (ledger(40), true),
        (open_ledger(), true),
    ] {
        let (mut m0, mut m1) = FakeModel::pair();
        (m0.prefill_delay, m1.prefill_delay) =
            (Duration::from_millis(30), Duration::from_millis(30));
        let admission = Admission { memory, ..cap(4) };
        let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
        let mut a = long_request(1);
        a.params.max_tokens = 50;
        let mut b = long_request(2);
        b.prompt[0] = 9;
        b.params.max_tokens = 50;
        // Alone: 10 · (5 + 95) = 1000 fits exactly; one more token does not (unless the context caps it).
        let mut fits = long_request(3);
        (fits.prompt[0], fits.params.max_tokens) = (8, 95);
        let mut big = long_request(4);
        (big.prompt[0], big.params.max_tokens) = (7, 96);
        let mut ra = pair.handle.submit(a.clone());
        let mut rb = checked(&pair.handle, b.clone()).await.events.unwrap();
        assert_eq!(collect(&mut ra).await, expected_events(&a, false));
        assert_eq!(collect(&mut rb).await, expected_events(&b, false));
        let mut rf = checked(&pair.handle, fits.clone()).await.events.unwrap();
        assert_eq!(collect(&mut rf).await, expected_events(&fits, false));
        let mut rbig = pair.handle.submit(big.clone());
        let got = collect(&mut rbig).await;
        let asked = checked(&pair.handle, big.clone()).await.events;
        if !together {
            let r = asked.expect_err("refused alone");
            assert_eq!((r.completion, r.max_tokens), (Some(96), 95), "{r}");
            assert!(
                matches!(&got[..], [Event::Error { msg, .. }] if msg.contains("max_tokens 96 is refused")),
                "{got:?}"
            );
        } else {
            assert_eq!(got, expected_events(&big, false));
            assert_eq!(collect(&mut asked.unwrap()).await, got);
        }
        let o = pair.ops.clone();
        finish(pair);
        let all = ops(&o[0]);
        assert_eq!(all, ops(&o[1]));
        if together {
            assert!(returns(&all) > 0, "{memory:?}: they did not interleave");
        } else {
            assert_eq!(returns(&all), 0, "the ledger let them run together");
        }
    }
}

/// The engine-wide cache limit: both ranks get the same limit in every tick; a request that does not fit at the
/// largest limit runs under a lower one, chosen only when nothing runs; a request that comes while another runs keeps
/// the engine's limit and waits for room (it never lowers the limit under a running cache); the engine goes back to
/// the largest when it is idle.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_cache_limit_is_engine_wide_chosen_when_idle_and_restored_when_idle() {
    // Limits 90 / 60 / 40 / 20 with a growth of 1 (up to 4 rows), 2 (up to 8) or 10 / 12 / 14 / 16 (up to 64 rows):
    // a 10-row prompt reserving 15 needs 90 + 15 + 10 = 115, 60 + 15 + 12 = 87, 40 + 15 + 14 = 69 or 20 + 15 + 16 = 51 of 100.
    const CALIBRATION: Calibration = Calibration {
        ladder: [90, 60, 40, 20],
        growth: [(4, [1; 4]), (8, [2; 4]), (64, [10, 12, 14, 16])],
        kv_line: (u64::MAX, 0),
        prefix_block_tokens: 0,
        prefix_block_bytes: 0,
        prefix_spill_bytes: 0,
        deep: &[],
        open_end: 0,
        at_once: [2; 4],
    };
    let ledger = Ledger {
        guard: MemoryGuard {
            available: 100,
            steady: 0,
            floor: 0,
            fixed: 1000,
            per_token: 10,
            calibration: Some(&CALIBRATION),
            cache: 0,
            prefix_free: 0,
        },
        kv_per_token: 1,
        context_tokens: 1_000_000,
    };
    let request = |id: u64, rows: usize| {
        let mut r = long_request(id);
        r.prompt = vec![3 + id as u32; rows];
        r.params.max_tokens = 5;
        r
    };
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.prefill_delay, m1.prefill_delay) = (Duration::from_millis(30), Duration::from_millis(30));
    let limits = [m0.limits.clone(), m1.limits.clone()];
    let admission = Admission {
        memory: ledger,
        ..cap(4)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    let o = pair.ops.clone();
    let (a, b) = (request(1, 10), request(2, 10));
    let mut ra = pair.handle.submit(a.clone());
    let mut rb = pair.handle.submit(b.clone());
    assert_eq!(collect(&mut ra).await, expected_events(&a, false));
    assert_eq!(collect(&mut rb).await, expected_events(&b, false));
    // Idle again: a 2-row prompt fits at the largest limit (90 + 3 + 1 = 94).
    let d = request(3, 2);
    let mut rd = pair.handle.submit(d.clone());
    assert_eq!(collect(&mut rd).await, expected_events(&d, false));
    finish(pair);
    assert_eq!(returns(&ops(&o[0])), 0, "b waited for a to finish");
    let seen = limits.map(|l| {
        let mut v = l.lock().unwrap().clone();
        v.dedup();
        v
    });
    // a at 60 (115 > 100 at 90); b beside it: 60 + 15 + 15 + 12 = 102 > 100 and the limit may not change under a, so
    // it waited until a ended and then ran alone at 60; d, after the idle, at 90.
    assert_eq!(seen[0], [60, 90]);
    assert_eq!(
        seen[1], seen[0],
        "both ranks set the same limits in the same order"
    );
}

/// Limits 90 / 60 / 40 / 20 with a growth of 1 (up to 4 rows), 2 (up to 8) or 10 / 12 / 14 / 16 (up to 64 rows).
const CALIBRATION: Calibration = Calibration {
    ladder: [90, 60, 40, 20],
    growth: [(4, [1; 4]), (8, [2; 4]), (64, [10, 12, 14, 16])],
    kv_line: (u64::MAX, 0),
    prefix_block_tokens: 0,
    prefix_block_bytes: 0,
    prefix_spill_bytes: 0,
    deep: &[],
    open_end: 0,
    at_once: [2; 4],
};

/// A calibrated ledger of `available` bytes, `cache` of them credited MLX cache. The old pricing is 100 fixed (10 beyond
/// the largest cache limit) and 1 byte per row above the KV.
fn calibrated_ledger(available: u64, cache: u64) -> Ledger {
    Ledger {
        guard: MemoryGuard {
            available,
            steady: 0,
            floor: 0,
            fixed: 100,
            per_token: 2,
            calibration: Some(&CALIBRATION),
            cache,
            prefix_free: 0,
        },
        kv_per_token: 1,
        context_tokens: 1_000_000,
    }
}

fn rows_request(id: u64, rows: usize, max_tokens: u32) -> Request {
    let mut r = long_request(id);
    r.prompt = vec![3 + id as u32; rows];
    r.params.max_tokens = max_tokens;
    r
}

/// An admission at a lowered limit takes the cache that limit trims out of the shared snapshot: the next admission,
/// before any new sample, is not priced against the stale credit. The snapshot credits 75 of cache in 110: the
/// 10-row request does not fit at the largest limit (115), runs at 60 (87 of the 95 left once 15 of cache are not
/// credited), and the next one, a 3-row prompt, fits the stale 110 at the largest limit (99) but not the 95 that remain.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lowered_limit_takes_its_trimmed_cache_out_of_the_snapshot_at_once() {
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.prefill_delay, m1.prefill_delay) = (Duration::from_millis(30), Duration::from_millis(30));
    // The first request does not fit as often as the cap allows, so it gets a sample with a give-back, which finds the same
    // memory. The next one is not due within this test: neither that, a second later, nor another give-back.
    let limits = [m0.limits.clone(), m1.limits.clone()];
    let admission = Admission {
        memory: calibrated_ledger(110, 75),
        ..cap(4)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    for r in [rows_request(1, 10, 5), rows_request(2, 3, 5)] {
        let mut rx = pair.handle.submit(r.clone());
        assert_eq!(collect(&mut rx).await, expected_events(&r, false));
    }
    finish(pair);
    let seen = limits.map(|l| {
        let mut v = l.lock().unwrap().clone();
        v.dedup();
        v
    });
    // Each request's ticks at its limit, and the tick that flushes its end back at the largest (idle) limit.
    assert_eq!(
        seen[0],
        [60, 90, 60, 90],
        "the second request ran at the largest limit"
    );
    assert_eq!(seen[1], seen[0]);
}

/// A batched prefill pass is unmeasured, so two cold prefills that can form one are charged at least the old
/// pricing's 10 beyond the cache, not their 1 each: 90 + 4 + 4 + 10 = 108 admits both together (and the scheduler
/// batches them); 107 holds the second until the first's prefill is done.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_batched_prefill_pass_is_admitted_exactly_at_its_price() {
    for (available, together) in [(108, true), (107, false)] {
        let (mut m0, mut m1) = FakeModel::pair();
        (m0.prefill_delay, m1.prefill_delay) =
            (Duration::from_millis(30), Duration::from_millis(30));
        (m0.max_prefill_batch, m1.max_prefill_batch) = (8, 8);
        let admission = Admission {
            memory: calibrated_ledger(available, 0),
            prefill_batch: Some((2, 4096)),
            ..cap(4)
        };
        let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
        let o = pair.ops.clone();
        let reqs = [rows_request(1, 3, 1), rows_request(2, 3, 1)];
        let mut rx: Vec<_> = reqs.iter().map(|r| pair.handle.submit(r.clone())).collect();
        for (r, rx) in reqs.iter().zip(&mut rx) {
            assert_eq!(collect(rx).await, expected_events(r, false));
        }
        finish(pair);
        let all = ops(&o[0]);
        assert_eq!(all, ops(&o[1]));
        assert_eq!(
            all.iter().any(|op| matches!(op, Op::PrefillBatch { .. })),
            together,
            "{available}: {all:?}"
        );
    }
}

/// The calibration measured one request and two at once: a third must also fit the old pricing. Each request reserves
/// 13 (3 prompt + 10 completion): three fit the calibrated 90 + 39 + 1 = 130 of 135, but the old pricing (100 + 26 + 13
/// + 3 rows = 142) refuses a third beside two, so it waits until one ends.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_third_request_must_also_fit_the_old_pricing() {
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.prefill_delay, m1.prefill_delay) = (Duration::from_millis(30), Duration::from_millis(30));
    let admission = Admission {
        memory: calibrated_ledger(135, 0),
        ..cap(4)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    let live = pair.live.clone();
    let reqs: Vec<_> = (1..=3).map(|id| rows_request(id, 3, 10)).collect();
    let mut rx: Vec<_> = reqs.iter().map(|r| pair.handle.submit(r.clone())).collect();
    for (r, rx) in reqs.iter().zip(&mut rx) {
        assert_eq!(collect(rx).await, expected_events(r, false));
    }
    finish(pair);
    assert_eq!(live[0].lock().unwrap().max, 2, "the third ran beside two");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "check-long: waits through bilateral sampling windows and a live request on two loopback ranks"]
async fn idle_memory_refresh_is_bilateral_and_rechecks_the_queued_head_long() {
    let (mut m0, mut m1) = FakeModel::pair();
    let peer_memory = Arc::new(AtomicU64::new(40));
    let (sampled, samples) = mpsc::channel();
    m0.sample_memory = Some(Box::new(|| Ok(140)));
    let peer = peer_memory.clone();
    m1.sample_memory = Some(Box::new(move || {
        let local = peer.load(Ordering::Relaxed);
        sampled.send(local)?;
        Ok(local)
    }));
    let (prefilling, busy) = mpsc::channel();
    let (release, gated) = mpsc::channel();
    m0.prefill_gate = Some(Box::new(move || {
        prefilling.send(()).unwrap();
        gated.recv_timeout(WAIT).unwrap();
    }));
    let ledger = Ledger {
        guard: MemoryGuard {
            available: 0,
            steady: 0,
            floor: 20,
            fixed: 20,
            per_token: 10,
            calibration: None,
            cache: 0,
            prefix_free: 0,
        },
        kv_per_token: 5,
        context_tokens: 100,
    };
    let pair = start_with(
        hello(),
        hello(),
        m0,
        m1,
        NoCache,
        NoCache,
        Admission {
            memory: ledger,
            ..cap(1)
        },
    );
    let within = Duration::from_secs(5);

    let mut running = long_request(1);
    running.params.max_tokens = 2;
    let initial = checked(&pair.handle, running.clone()).await;
    assert_eq!(initial.max_prompt_tokens, Some(0));
    assert!(
        initial
            .events
            .unwrap_err()
            .to_string()
            .contains("retry later if memory frees")
    );
    // Even with rank 0 healthy, rank 1's low sample still gives no room for tokens.
    assert_eq!(samples.recv_timeout(within).unwrap(), 40);
    assert_eq!(pair.handle.max_prompt_tokens(), Some(0));

    peer_memory.store(100, Ordering::Relaxed);
    let deadline = Instant::now() + within;
    while pair.handle.max_prompt_tokens() != Some(6) {
        assert!(Instant::now() < deadline, "the budget did not recover");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(samples.try_recv().unwrap(), 100);
    let mut too_many = running.clone();
    too_many.params.max_tokens = 3;
    let too_many = checked(&pair.handle, too_many).await;
    assert_eq!(too_many.max_prompt_tokens, Some(6));
    assert_eq!(too_many.events.unwrap_err().completion, Some(3));

    let accepted = checked(&pair.handle, running.clone()).await;
    assert_eq!(accepted.max_prompt_tokens, Some(6));
    let mut active = accepted.events.unwrap();
    busy.recv_timeout(within).unwrap();
    peer_memory.store(55, Ordering::Relaxed);
    let mut waiting = long_request(2);
    waiting.params.max_tokens = 2;
    // Accepted when the leader gets to it, still beside the running request: the budget is frozen while busy.
    let behind = enqueue(&pair.handle, &waiting);
    // Make the next sample due before the active sequence ends. Neither rank samples with a live cache.
    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert!(matches!(samples.try_recv(), Err(mpsc::TryRecvError::Empty)));
    assert_eq!(pair.handle.max_prompt_tokens(), Some(6));
    release.send(()).unwrap();
    assert_eq!(collect(&mut active).await, expected_events(&running, false));
    let refused = collect(&mut behind.await).await;
    assert!(
        matches!(&refused[..], [Event::Error { id: 2, msg }] if msg.contains("retry later if memory frees")),
        "{refused:?}"
    );
    assert_eq!(samples.try_recv().unwrap(), 55);
    assert_eq!(pair.handle.max_prompt_tokens(), Some(1));

    let mut small = long_request(3);
    small.prompt.truncate(1);
    small.params.max_tokens = 1;
    let mut last = checked(&pair.handle, small.clone()).await.events.unwrap();
    assert_eq!(collect(&mut last).await, expected_events(&small, false));
    finish(pair);
}

/// A ledger that is short of memory below 100 available at a cap of one: a prompt of the whole context (8 tokens), which
/// stands in for the next request, needs that much (20 fixed + 64 held + 16).
fn small_context(available: u64) -> Ledger {
    Ledger {
        guard: MemoryGuard {
            available,
            steady: 0,
            floor: 0,
            fixed: 20,
            per_token: 10,
            calibration: None,
            cache: 0,
            prefix_free: 0,
        },
        kv_per_token: 8,
        context_tokens: 8,
    }
}

/// One rank's idle memory calls in order: the available bytes of a sample, None for a give-back, and when.
type MemoryCalls = Arc<Mutex<Vec<(Option<u64>, Instant)>>>;

/// Records `m`'s idle memory calls. Its samples are `available`; a give-back sets that to `after`.
fn record_memory(m: &mut FakeModel, available: &Arc<AtomicU64>, after: u64) -> MemoryCalls {
    record_give_backs(m, available, move |_| after)
}

/// [`record_memory`] with what a give-back makes of the available bytes.
fn record_give_backs(
    m: &mut FakeModel,
    available: &Arc<AtomicU64>,
    after: impl Fn(u64) -> u64 + Send + 'static,
) -> MemoryCalls {
    let calls = MemoryCalls::default();
    let (log, now) = (calls.clone(), available.clone());
    m.sample_memory = Some(Box::new(move || {
        let bytes = now.load(Ordering::Relaxed);
        log.lock().unwrap().push((Some(bytes), Instant::now()));
        Ok(bytes)
    }));
    let (log, now) = (calls.clone(), available.clone());
    m.give_back = Some(Box::new(move || {
        log.lock().unwrap().push((None, Instant::now()));
        now.store(after(now.load(Ordering::Relaxed)), Ordering::Relaxed);
    }));
    calls
}

/// Where in `calls` the give-backs are.
fn give_backs(calls: &MemoryCalls) -> Vec<usize> {
    let calls = calls.lock().unwrap();
    (0..calls.len()).filter(|&i| calls[i].0.is_none()).collect()
}

/// File cache filled while a request ran leaves rank 1 with 60 of the 100 bytes the last budget says, with `next` queued
/// behind it. It is served, and then the engine is idle until the ranks gave the file cache back. Returns how long after
/// the first sample of 60 that was.
async fn file_cache_filled_before(next: Request) -> Duration {
    let (mut m0, mut m1) = FakeModel::pair();
    let available = [0, 1].map(|_| Arc::new(AtomicU64::new(100)));
    let calls = [
        record_memory(&mut m0, &available[0], 100),
        record_memory(&mut m1, &available[1], 100),
    ];
    let (prefilling, busy) = mpsc::channel();
    let (release, gated) = mpsc::channel();
    m0.prefill_gate = Some(Box::new(move || {
        prefilling.send(()).unwrap();
        gated.recv_timeout(WAIT).unwrap();
    }));
    let admission = Admission {
        memory: small_context(100),
        ..cap(1)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    let first = rows_request(1, 5, 3);
    let mut running = pair.handle.submit(first.clone());
    busy.recv_timeout(WAIT).unwrap();
    available[1].store(60, Ordering::Relaxed);
    let queued = enqueue(&pair.handle, &next);
    // The next sample is due before the request ends.
    tokio::time::sleep(Duration::from_millis(1100)).await;
    release.send(()).unwrap();
    assert_eq!(collect(&mut running).await, expected_events(&first, false));
    let events = collect(&mut queued.await).await;
    assert_eq!(events, expected_events(&next, false));
    let deadline = Instant::now() + WAIT;
    while calls.iter().any(|c| give_backs(c).is_empty()) {
        assert!(Instant::now() < deadline, "no give-back");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    finish(pair);
    let at = give_backs(&calls[0]);
    assert_eq!(at.len(), 1);
    assert_eq!(give_backs(&calls[1]), at, "both ranks alike");
    let around = |c: &MemoryCalls| {
        let c = c.lock().unwrap();
        [c[at[0] - 1].0, c[at[0]].0, c[at[0] + 1].0]
    };
    assert_eq!(around(&calls[0]), [Some(100), None, Some(100)]);
    assert_eq!(around(&calls[1]), [Some(60), None, Some(100)]);
    let calls = calls[1].lock().unwrap();
    let filled = calls.iter().find(|c| c.0 == Some(60)).unwrap();
    calls[at[0]].1 - filled.1
}

/// The request does not fit in 60 (20 fixed + 64 held + 10), so the sample that finds that out is repeated at once with a
/// give-back: else it would be refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_queued_request_is_admitted_after_the_file_cache_was_given_back() {
    file_cache_filled_before(rows_request(2, 5, 3)).await;
}

/// The request fits in 60 (20 fixed + 32 held + 4), so it does not wait for a give-back. With nobody waiting, the next
/// regular sample has one: 60 is short of the stand-in's 100.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_that_fits_does_not_wait_for_a_give_back() {
    let after = file_cache_filled_before(rows_request(2, 2, 2)).await;
    assert!(after >= Duration::from_millis(900), "{after:?}");
}

/// A request that arrives on an idle engine before its next sample, at a budget that a give-back raises to 100: one that
/// does not fit as often as the cap allows has both ranks give back at once and is then admitted, one that does is
/// admitted without a sample. (2, 2) needs 56 once and 88 twice, (5, 3) 94 once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_arrival_between_two_samples_waits_only_for_the_memory_it_needs() {
    for (request, sequences, budget, moves) in [
        (rows_request(1, 5, 3), 1, 60, true),
        (rows_request(1, 2, 2), 1, 60, false),
        (rows_request(1, 2, 2), 2, 80, true),
    ] {
        let (mut m0, mut m1) = FakeModel::pair();
        let available = [0, 1].map(|_| Arc::new(AtomicU64::new(budget)));
        let calls = [
            record_memory(&mut m0, &available[0], 100),
            record_memory(&mut m1, &available[1], 100),
        ];
        let admission = Admission {
            memory: small_context(budget),
            ..cap(sequences)
        };
        // The first regular sample is a second after the engine's start.
        let started = Instant::now();
        let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
        let submitted = checked(&pair.handle, request.clone()).await;
        let events = collect(&mut submitted.events.unwrap()).await;
        assert_eq!(events, expected_events(&request, false));
        let served = Instant::now();
        finish(pair);
        for calls in &calls {
            let calls = calls.lock().unwrap();
            if moves {
                assert!(calls.len() >= 2 && calls[1].1 < served, "{calls:?}");
                let got: Vec<_> = calls.iter().take(2).map(|c| c.0).collect();
                assert_eq!(got, [None, Some(100)]);
            } else {
                let regular = started + Duration::from_secs(1);
                assert!(calls.iter().all(|c| c.1 >= regular), "{calls:?}");
            }
        }
    }
}

const GB: u64 = 1_000_000_000;

/// A pair at a cap of two whose budget is `gb` GB and rises by `part` GB with each give-back, up to `most`; `during` runs
/// in rank 0's. The prices are [`small_context`]'s in GB: a (2, 2) request needs 56 once and 88 twice.
fn start_giving_back_in_parts(
    gb: u64,
    part: u64,
    most: u64,
    during: impl Fn() + Send + 'static,
) -> (Pair, [MemoryCalls; 2]) {
    let bytes = small_context(gb);
    let ledger = Ledger {
        guard: MemoryGuard {
            available: gb * GB,
            fixed: bytes.guard.fixed * GB,
            per_token: bytes.guard.per_token * GB,
            ..bytes.guard
        },
        kv_per_token: bytes.kv_per_token * GB,
        ..bytes
    };
    let (mut m0, mut m1) = FakeModel::pair();
    // Time for a test to queue more behind a running request.
    (m0.prefill_delay, m1.prefill_delay) = (Duration::from_millis(30), Duration::from_millis(30));
    let available = [0, 1].map(|_| Arc::new(AtomicU64::new(gb * GB)));
    let after = move |now: u64| (now + part * GB).min(most * GB);
    let calls = [
        record_give_backs(&mut m0, &available[0], move |now| {
            during();
            after(now)
        }),
        record_give_backs(&mut m1, &available[1], after),
    ];
    let admission = Admission {
        memory: ledger,
        ..cap(2)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    (pair, calls)
}

/// Rank 0's calls from the first give-back up to the last sample before `until`, in GB, which rank 1's equal.
fn agreed_calls(calls: &[MemoryCalls; 2], until: Instant) -> Vec<Option<u64>> {
    let [zero, one] = [0, 1].map(|rank| {
        let calls = calls[rank].lock().unwrap();
        let calls = calls.iter().filter(|c| c.1 < until);
        let gb = calls.map(|c| c.0.map(|bytes| bytes / GB));
        gb.skip_while(Option::is_some).collect::<Vec<_>>()
    });
    assert_eq!(zero, one, "both ranks alike");
    zero
}

/// Two requests at a budget of 60 that need 88 together; the second one arrives while the ranks give back for the first.
/// Each give-back raises the budget by `part`. Returns the ranks' calls until both were served, and whether they ran
/// together.
async fn burst_beside_partial_give_backs(part: u64) -> (Vec<Option<u64>>, bool) {
    let (submitted, second) = mpsc::channel::<()>();
    let (started, giving) = mpsc::channel();
    let (pair, calls) = start_giving_back_in_parts(60, part, 200, move || {
        let _ = started.send(());
        let _ = second.recv_timeout(WAIT);
    });
    let live = pair.live.clone();
    let burst = [rows_request(1, 2, 2), rows_request(2, 2, 2)];
    let first = enqueue(&pair.handle, &burst[0]);
    giving.recv_timeout(WAIT).unwrap();
    let queued = [first, enqueue(&pair.handle, &burst[1])];
    drop(submitted);
    for (r, events) in burst.iter().zip(queued) {
        assert_eq!(collect(&mut events.await).await, expected_events(r, false));
    }
    let served = Instant::now();
    finish(pair);
    let together = live[0].lock().unwrap().max == 2;
    (agreed_calls(&calls, served), together)
}

/// Give-backs that pay follow each other until all that wait fit together, also those that arrived meanwhile, but at most
/// three.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_burst_waits_for_up_to_three_give_backs_that_pay() {
    let (calls, together) = burst_beside_partial_give_backs(15).await;
    assert_eq!(calls, [None, Some(75), None, Some(90)]);
    assert!(together);
    let (calls, together) = burst_beside_partial_give_backs(10).await;
    assert_eq!(calls, [None, Some(70), None, Some(80), None, Some(90)]);
    assert!(together);
    // A fourth would pay as well, but the burst is admitted as it fits, one after the other, and the second one does not
    // start more.
    let (calls, together) = burst_beside_partial_give_backs(5).await;
    let three = [None, Some(65), None, Some(70), None, Some(75)];
    assert_eq!(calls[..6], three, "{calls:?}");
    assert!(calls[6..].iter().all(Option::is_some), "{calls:?}");
    assert!(!together);
}

/// One request waits alone. The first give-back foresees a second one like it, for which 65 is still too little; but this
/// one fits, so it does not wait for another.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lone_request_waits_for_one_give_back_only() {
    let (pair, calls) = start_giving_back_in_parts(60, 5, 200, || ());
    let r = rows_request(1, 2, 2);
    let mut events = checked(&pair.handle, r.clone()).await.events.unwrap();
    assert_eq!(collect(&mut events).await, expected_events(&r, false));
    let served = Instant::now();
    finish(pair);
    assert_eq!(agreed_calls(&calls, served), [None, Some(65)]);
}

/// Requests that come one after the other, each fitting alone, on a budget that stays short for two of them although every
/// give-back pays: the first one starts one, the others are admitted without, for five seconds.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "check-long: waits for the least time between two give-backs"]
async fn lone_requests_in_a_row_start_a_give_back_every_five_seconds_long() {
    let (pair, calls) = start_giving_back_in_parts(60, 2, 200, || ());
    let deadline = Instant::now() + WAIT;
    let mut id = 0;
    while give_backs(&calls[1]).len() < 2 {
        assert!(Instant::now() < deadline, "no second give-back");
        id += 1;
        let r = rows_request(id, 2, 2);
        let mut events = checked(&pair.handle, r.clone()).await.events.unwrap();
        assert_eq!(collect(&mut events).await, expected_events(&r, false));
    }
    finish(pair);
    assert!(id > 10, "{id}");
    let at = give_backs(&calls[0]);
    assert_eq!(give_backs(&calls[1]), at, "both ranks alike");
    let zero = calls[0].lock().unwrap();
    let apart = zero[at[1]].1 - zero[at[0]].1;
    assert!(apart >= Duration::from_secs(5), "{apart:?}");
}

/// Rank 1 answers no sample. After a run the budget is old, so the first of two requests that a give-back could help has
/// the engine ask for a sample and wait for it in vain. The second one, within five seconds, does not wait again.
#[tokio::test]
#[ignore = "check-long: waits for an actual memory report timeout on two loopback ranks"]
async fn a_sample_without_an_answer_is_no_reason_to_ask_again_before_a_give_back_long() {
    // The first request fits twice (20 fixed + 2 x 24 + 4 = 72), the others only once (88), and none beside another.
    let requests = [(1, 1), (2, 2), (3, 2)].map(|(id, most)| rows_request(id, 2, most));
    let (handle, inbox) = leo_engine::channel(NonZeroUsize::new(2).unwrap(), small_context(75));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (peer, _) = listener.accept().unwrap();
    let (prefilling, busy) = mpsc::channel();
    let (release, gated) = mpsc::channel();
    let (leader_done, leader_result) = mpsc::channel();
    let leader = std::thread::spawn(move || {
        let mut model = FakeModel::solo();
        model.sample_memory = Some(Box::new(|| Ok(75)));
        model.prefill_gate = Some(Box::new(move || {
            prefilling.send(()).unwrap();
            gated.recv_timeout(WAIT).unwrap();
        }));
        let _ = leader_done.send(leo_engine::run_leader(
            &mut model,
            &mut NoCache,
            stream,
            &hello(),
            inbox,
        ));
    });
    // The samples asked for up to each admission.
    let follower = std::thread::spawn(move || {
        let mut conn = Conn::new(peer).unwrap();
        hello_follower(&mut conn, &hello()).unwrap();
        let (mut samples, mut admitted) = (0, vec![]);
        loop {
            match conn.recv::<Control>().unwrap() {
                Recv::Msg(Control::SampleMemory { .. }) => samples += 1,
                Recv::Msg(Control::Tick(t)) => admitted.extend(t.admit.iter().map(|_| samples)),
                Recv::Msg(Control::Shutdown) => return admitted,
                other => panic!("unexpected control: {other:?}"),
            }
        }
    });
    let mut events = vec![handle.submit(requests[0].clone())];
    busy.recv_timeout(WAIT).unwrap();
    events.extend(requests[1..].iter().map(|r| handle.submit(r.clone())));
    release.send(()).unwrap();
    for (r, events) in requests.iter().zip(&mut events) {
        let got = timeout(WAIT, collect(events)).await.unwrap();
        assert_eq!(got, expected_events(r, false));
    }
    drop(handle);
    result(&leader_result, "rank 0").unwrap();
    leader.join().unwrap();
    assert_eq!(follower.join().unwrap(), [0, 1, 1]);
}

/// A request got its give-back, which paid, and was admitted: that ends the series. Two more that queue behind it do not
/// fit together, but run one after the other instead of starting the next within five seconds.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_burst_behind_an_admission_waits_for_no_further_give_back() {
    let (pair, calls) = start_giving_back_in_parts(60, 5, 200, || ());
    let live = pair.live.clone();
    let requests = [1, 2, 3].map(|id| rows_request(id, 2, 2));
    let first = checked(&pair.handle, requests[0].clone()).await;
    let mut events = vec![first.events.unwrap()];
    let behind = [1, 2].map(|i| enqueue(&pair.handle, &requests[i]));
    for queued in behind {
        events.push(queued.await);
    }
    for (r, events) in requests.iter().zip(&mut events) {
        assert_eq!(collect(events).await, expected_events(r, false));
    }
    let served = Instant::now();
    finish(pair);
    assert_eq!(live[0].lock().unwrap().max, 1);
    let calls = agreed_calls(&calls, served);
    assert_eq!(calls[..2], [None, Some(65)]);
    assert!(calls[2..].iter().all(Option::is_some), "{calls:?}");
}

/// Without a gain there is no second give-back within five seconds: a waiting request is refused or admitted on the budget
/// as it is.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_give_back_without_a_gain_is_not_repeated_for_a_waiting_request() {
    let (pair, calls) = start_giving_back_in_parts(60, 0, 60, || ());
    let started = Instant::now();
    let refused = checked(&pair.handle, rows_request(1, 5, 3)).await;
    assert_eq!(refused.events.unwrap_err().budget, 60 * GB);
    let fits = rows_request(2, 2, 2);
    let mut events = checked(&pair.handle, fits.clone()).await.events.unwrap();
    assert_eq!(collect(&mut events).await, expected_events(&fits, false));
    let served = Instant::now();
    finish(pair);
    let calls = agreed_calls(&calls, served.min(started + Duration::from_secs(4)));
    assert_eq!(calls.iter().filter(|c| c.is_none()).count(), 1, "{calls:?}");
}

/// Runs `r` to its end.
async fn serve_one(handle: &EngineHandle, r: &Request) {
    let mut events = checked(handle, r.clone()).await.events.unwrap();
    let events = timeout(WAIT, collect(&mut events)).await.unwrap();
    assert_eq!(events, expected_events(r, false));
}

/// A new engine on a budget that is short from the start only takes samples while nobody waits. The first burst has it give
/// back, before its admission.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_new_engine_gives_back_only_for_a_request_that_waits() {
    let (pair, calls) = start_giving_back_in_parts(60, 30, 200, || ());
    let live = pair.live.clone();
    let deadline = Instant::now() + WAIT;
    while calls.iter().any(|c| c.lock().unwrap().is_empty()) {
        assert!(Instant::now() < deadline, "no sample while idle");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(calls.iter().all(|c| give_backs(c).is_empty()));
    let burst = [rows_request(1, 2, 2), rows_request(2, 2, 2)];
    let queued: Vec<_> = burst.iter().map(|r| enqueue(&pair.handle, r)).collect();
    for (r, events) in burst.iter().zip(queued) {
        assert_eq!(collect(&mut events.await).await, expected_events(r, false));
    }
    let served = Instant::now();
    finish(pair);
    assert_eq!(live[0].lock().unwrap().max, 2, "the burst ran together");
    assert_eq!(agreed_calls(&calls, served)[..2], [None, Some(90)]);
}

/// An idle server that has served a request gave back once, which paid but was not enough. A request that arrives a second
/// later gets the next ones at once instead of after five seconds.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_arrival_after_a_give_back_that_paid_gets_the_next_at_once() {
    let (pair, calls) = start_giving_back_in_parts(60, 15, 200, || ());
    // It fits twice (20 fixed + 2 x 16 + 2 = 54), so it needs none itself.
    serve_one(&pair.handle, &rows_request(9, 1, 1)).await;
    let deadline = Instant::now() + WAIT;
    while give_backs(&calls[1]).is_empty() {
        assert!(Instant::now() < deadline, "no give-back while idle");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(1100)).await;
    let r = rows_request(1, 2, 2);
    let mut events = checked(&pair.handle, r.clone()).await.events.unwrap();
    assert_eq!(collect(&mut events).await, expected_events(&r, false));
    let served = Instant::now();
    finish(pair);
    let mut seen = agreed_calls(&calls, served);
    seen.dedup();
    assert_eq!(seen, [None, Some(75), None, Some(90)]);
    let zero = calls[0].lock().unwrap();
    let at: Vec<_> = zero.iter().filter(|c| c.0.is_none()).map(|c| c.1).collect();
    let apart = at[1] - at[0];
    assert!(
        apart > Duration::from_secs(1) && apart < Duration::from_secs(5),
        "{apart:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "check-long: waits through idle sampling windows and the least time between two give-backs"]
async fn file_cache_is_given_back_only_when_short_and_every_five_seconds_long() {
    // The stand-in for the next request is 131,072 tokens: 20 fixed + 8 held and 2 more for each. The context is longer, and
    // the first budget would refuse a prompt of all of it (10,000,020).
    const NEED: u64 = 20 + 10 * 131_072;
    let ledger = Ledger {
        context_tokens: 1_000_000,
        ..small_context(NEED)
    };
    let (mut m0, mut m1) = FakeModel::pair();
    // Giving back does not help here, so the budget stays short.
    let available = [0, 1].map(|_| Arc::new(AtomicU64::new(NEED)));
    let calls = [
        record_memory(&mut m0, &available[0], NEED - 1),
        record_memory(&mut m1, &available[1], NEED - 1),
    ];
    let admission = Admission {
        memory: ledger,
        ..cap(1)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    serve_one(&pair.handle, &rows_request(1, 1, 1)).await;
    tokio::time::sleep(Duration::from_millis(2500)).await;
    for calls in &calls {
        assert!(calls.lock().unwrap().len() >= 2);
        assert!(give_backs(calls).is_empty(), "enough for the stand-in");
    }
    available[0].store(NEED - 1, Ordering::Relaxed);
    let deadline = Instant::now() + WAIT;
    while calls.iter().any(|c| give_backs(c).len() < 2) {
        assert!(Instant::now() < deadline, "no second give-back");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    finish(pair);
    let at = give_backs(&calls[0]);
    assert_eq!(give_backs(&calls[1]), at, "both ranks alike");
    for calls in &calls {
        let calls = calls.lock().unwrap();
        // Rank 0 spaces them; rank 1 may start one a little later than the next.
        let apart = calls[at[1]].1 - calls[at[0]].1;
        assert!(apart > Duration::from_millis(4500), "{apart:?}");
        assert!(at[1] - at[0] > 2, "samples between them: {calls:?}");
    }
}

/// Rank 1 answers the sample that finds the budget short, but not the one with the give-back that follows at once: the
/// first one's budget stands, requests are served, and the next sample replaces it.
#[tokio::test]
#[ignore = "check-long: waits for an actual memory report timeout on two loopback ranks"]
async fn an_unanswered_give_back_keeps_the_sample_before_it_long() {
    let (handle, inbox) = leo_engine::channel(NonZeroUsize::MIN, small_context(140));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (peer, _) = listener.accept().unwrap();
    let (leader_done, leader_result) = mpsc::channel();
    let leader = std::thread::spawn(move || {
        let mut model = FakeModel::solo();
        model.sample_memory = Some(Box::new(|| Ok(140)));
        let _ = leader_done.send(leo_engine::run_leader(
            &mut model,
            &mut NoCache,
            stream,
            &hello(),
            inbox,
        ));
    });
    let (asked, give_back) = tokio::sync::oneshot::channel();
    let recover = Arc::new(AtomicU64::new(0));
    let later = recover.clone();
    let follower = std::thread::spawn(move || {
        let mut conn = Conn::new(peer).unwrap();
        hello_follower(&mut conn, &hello()).unwrap();
        let mut asked = Some(asked);
        loop {
            match conn.recv::<Control>().unwrap() {
                Recv::Msg(Control::SampleMemory { id, give_back, .. }) => {
                    if give_back && let Some(asked) = asked.take() {
                        asked.send(id).unwrap();
                        continue;
                    }
                    let report = MemoryReport {
                        id,
                        available: 50 + later.load(Ordering::Relaxed),
                        steady: 0,
                        cache: 0,
                        prefix_free: 0,
                    };
                    conn.send(&Report::Memory(report)).unwrap();
                }
                Recv::Msg(Control::Tick(_)) => {}
                Recv::Msg(Control::Shutdown) => break,
                other => panic!("unexpected control: {other:?}"),
            }
        }
    });
    // The memory is enough for more, the context is not.
    assert_eq!(handle.max_prompt_tokens(), Some(8));
    // With an empty queue there is none before the first request.
    serve_one(&handle, &rows_request(9, 2, 1)).await;
    let id = timeout(WAIT, give_back).await.unwrap().unwrap();
    assert!(id >= 2, "a sample found the budget short first");
    assert_eq!(handle.max_prompt_tokens(), Some(3));
    let r = rows_request(1, 2, 1);
    let mut events = handle.submit(r.clone());
    assert_eq!(
        timeout(WAIT, collect(&mut events)).await.unwrap(),
        expected_events(&r, false)
    );
    assert_eq!(handle.max_prompt_tokens(), Some(3));
    recover.store(90, Ordering::Relaxed);
    let deadline = Instant::now() + WAIT;
    while handle.max_prompt_tokens() != Some(8) {
        assert!(Instant::now() < deadline, "the budget did not recover");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    drop(handle);
    result(&leader_result, "rank 0").unwrap();
    leader.join().unwrap();
    follower.join().unwrap();
}
#[tokio::test]
#[ignore = "check-long: waits for an actual memory report timeout on two loopback ranks"]
async fn idle_memory_report_timeout_keeps_serving_with_previous_budget_long() {
    idle_memory_report_timeout(false).await;
}

#[tokio::test]
#[ignore = "check-long: waits through a real memory report timeout and the next sampling interval"]
async fn late_idle_memory_report_does_not_replace_the_next_sample_long() {
    idle_memory_report_timeout(true).await;
}

async fn idle_memory_report_timeout(send_late: bool) {
    let ledger = Ledger {
        guard: MemoryGuard {
            available: 100,
            steady: 0,
            floor: 20,
            fixed: 20,
            per_token: 10,
            calibration: None,
            cache: 0,
            prefix_free: 0,
        },
        kv_per_token: 5,
        context_tokens: 100,
    };
    let (handle, inbox) = leo_engine::channel(NonZeroUsize::MIN, ledger);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (peer, _) = listener.accept().unwrap();
    let (sampled, first_sample) = tokio::sync::oneshot::channel();
    let (leader_done, leader_result) = mpsc::channel();
    let leader = std::thread::spawn(move || {
        let mut model = FakeModel::solo();
        model.sample_memory = Some(Box::new(|| Ok(140)));
        let _ = leader_done.send(leo_engine::run_leader(
            &mut model,
            &mut NoCache,
            stream,
            &hello(),
            inbox,
        ));
    });
    let follower = std::thread::spawn(move || {
        let mut conn = Conn::new(peer).unwrap();
        hello_follower(&mut conn, &hello()).unwrap();
        let mut sample = Some(sampled);
        let mut expired = None;
        loop {
            match conn.recv::<Control>().unwrap() {
                Recv::Msg(Control::SampleMemory { id, .. }) => {
                    if let Some(sample) = sample.take() {
                        expired = Some(id);
                        sample.send(()).unwrap();
                    } else if send_late {
                        if let Some(expired) = expired.take() {
                            conn.send(&Report::Memory(MemoryReport {
                                id: expired,
                                available: 0,
                                steady: 0,
                                cache: 0,
                                prefix_free: 0,
                            }))
                            .unwrap();
                        }
                        conn.send(&Report::Memory(MemoryReport {
                            id,
                            available: 160,
                            steady: 0,
                            cache: 0,
                            prefix_free: 0,
                        }))
                        .unwrap();
                    }
                }
                Recv::Msg(Control::Tick(_)) => {}
                Recv::Msg(Control::Shutdown) => break,
                other => panic!("unexpected control: {other:?}"),
            }
        }
    });
    let within = Duration::from_secs(7);
    timeout(within, first_sample).await.unwrap().unwrap();
    let mut r = long_request(1);
    r.params.max_tokens = 1;
    let mut events = handle.submit(r.clone());
    assert_eq!(
        timeout(within, collect(&mut events)).await.unwrap(),
        expected_events(&r, false)
    );
    assert_eq!(handle.max_prompt_tokens(), Some(6));
    if send_late {
        timeout(within, async {
            while handle.max_prompt_tokens() == Some(6) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(handle.max_prompt_tokens(), Some(10));
    }
    drop(handle);
    result(&leader_result, "rank 0").unwrap();
    leader.join().unwrap();
    follower.join().unwrap();
}
/// Rank 1 against a hand-driven rank 0.
struct Raw {
    conn: Conn,
    rx: mpsc::Receiver<Result<()>>,
    log: Log,
    t: u64,
}

impl Raw {
    fn new(spec: bool) -> Raw {
        let (conn, rx, log) = raw_leader_with(spec);
        Raw {
            conn,
            rx,
            log,
            t: 0,
        }
    }

    /// Sends the next tick, with `digest` (the set after the previous tick).
    fn tick(&mut self, digest: u64, admit: Vec<Request>, cancel: Vec<u64>, work: Work) {
        self.t += 1;
        self.send_tick(self.t, digest, admit, cancel, work);
    }

    fn send_tick(
        &mut self,
        t: u64,
        digest: u64,
        admit: Vec<Request>,
        cancel: Vec<u64>,
        work: Work,
    ) {
        let admit = admit
            .into_iter()
            .map(|request| Admit {
                request,
                image_bytes: None,
                images: None,
                plan: PrefixPlan::default(),
                throttle: Throttle::default(),
            })
            .collect();
        self.conn
            .send(&Control::Tick(Tick {
                t,
                digest,
                admit,
                cancel,
                work,
                gap_us: 0,
                throttle: Throttle::default(),
                cache_limit: 0,
                ahead: vec![],
            }))
            .unwrap();
    }

    fn decodes(&self) -> usize {
        runs(&self.log).iter().map(|r| r.decodes.len()).sum()
    }

    /// Waits until rank 1 has run `n` decodes (or emitted `n` tokens in cycles), and checks it runs no more.
    fn settles_at(&self, n: usize) {
        let deadline = Instant::now() + WAIT;
        while self.decodes() < n {
            assert!(
                Instant::now() < deadline,
                "rank 1 did not reach {n} decodes"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(self.decodes(), n, "rank 1 ran ahead of its ticks");
    }
}

/// A sequence as the set digest sees it: (id, phase, context in cache, ticks, reported tokens).
type SeqState<'a> = (u64, PhaseCode, u64, u32, &'a [(u32, f32)]);

/// The token digest of `tokens` reported.
fn token_digest(tokens: &[(u32, f32)]) -> u64 {
    let mut td = TokenDigest::default();
    for &(token, logprob) in tokens {
        td.add(token, logprob);
    }
    td.get()
}

/// The digest of a set after tick `t`, one [`SeqState`] per sequence.
fn dig(t: u64, seqs: &[SeqState]) -> u64 {
    dig_ended(t, seqs, &[])
}

/// [`dig`] of a set whose tick `t` ended the sequences `ended` (id and reported tokens).
fn dig_ended(t: u64, seqs: &[SeqState], ended: &[(u64, &[(u32, f32)])]) -> u64 {
    let running = seqs.iter().fold(SetDigest::new(t), |d, &(id, p, h, k, r)| {
        d.seq(id, p, h, k, r.len() as u32).tokens(token_digest(r))
    });
    ended
        .iter()
        .fold(running, |d, &(id, r)| d.ended(id, token_digest(r)))
        .finish()
}

/// A slice on the grid.
fn prefill(id: u64, tokens: u32) -> Work {
    Work::Prefill {
        id,
        tokens,
        origin: None,
    }
}
fn decode(id: u64) -> Work {
    Work::Decode { ids: vec![id] }
}

/// Rank 1 runs exactly the ticks it gets, plain greedy and sampled: the prefill, the first decode tick (step 0 and
/// the lookahead of step 1), one step per further tick; a cancel ends the sequence at its tick with the step built
/// ahead committed; a next request runs to its length.
#[test]
fn rank1_runs_exactly_the_ticks_rank0_sends() {
    for temperature in [0.0, 0.9] {
        let mut raw = Raw::new(false);
        let mut a = long_request(5);
        a.params.temperature = temperature;
        let ta = reference(&a.prompt, &a.params).tokens;
        raw.tick(dig(0, &[]), vec![a.clone()], vec![], prefill(5, 4));
        raw.tick(
            dig(1, &[(5, PhaseCode::Start, 4, 1, &[])]),
            vec![],
            vec![],
            decode(5),
        );
        raw.settles_at(2);
        raw.tick(
            dig(2, &[(5, PhaseCode::Plain, 4, 2, &ta[..1])]),
            vec![],
            vec![],
            decode(5),
        );
        raw.settles_at(3);
        raw.tick(
            dig(3, &[(5, PhaseCode::Plain, 4, 3, &ta[..2])]),
            vec![],
            vec![5],
            Work::Idle,
        );
        let mut b = long_request(6);
        (b.params.max_tokens, b.params.temperature) = (3, temperature);
        let tb = reference(&b.prompt, &b.params).tokens;
        raw.tick(
            dig_ended(4, &[], &[(5, &ta[..2])]),
            vec![b],
            vec![],
            prefill(6, 4),
        );
        for (t, k) in [(5, 0), (6, 1), (7, 2)] {
            let code = if k == 0 {
                PhaseCode::Start
            } else {
                PhaseCode::Plain
            };
            let d = dig(t, &[(6, code, 4, k + 1, &tb[..k as usize])]);
            raw.tick(d, vec![], vec![], decode(6));
        }
        // Ended at its length: the set is empty.
        raw.tick(dig_ended(8, &[], &[(6, &tb)]), vec![], vec![], Work::Idle);
        raw.conn.send(&Control::Shutdown).unwrap();
        result(&raw.rx, "rank 1").expect("rank 1");
        let r = runs(&raw.log);
        let got: Vec<_> = r.iter().map(|r| (r.cache.len(), r.decodes.len())).collect();
        assert_eq!(got, [(3, 3), (3, 3)], "temperature {temperature}");
        let want_u = if temperature > 0.0 { 3 } else { 0 };
        assert_eq!((r[0].uniforms.len(), r[1].uniforms.len()), (want_u, want_u));
        let exp = reference(&a.prompt, &a.params);
        assert_eq!(r[0].cache[1..], [exp.tokens[0].0, exp.tokens[1].0]);
    }
}

/// Rank 1 runs one DSpark cycle per decode tick, greedy and sampled; a cancel ends it after exactly the cycles
/// run, every token they emitted committed.
#[test]
fn rank1_runs_one_cycle_per_tick() {
    for temperature in [0.0, 0.9] {
        let mut raw = Raw::new(true);
        let mut r = long_request(5);
        (r.params.max_tokens, r.params.temperature) = (100, temperature);
        let te = spec_expected(&r.prompt, &r.params).tokens;
        let want: Vec<usize> = spec_reference(&r.prompt, &r.params)
            .iter()
            .take(3)
            .map(|w| w.1)
            .collect();
        raw.tick(dig(0, &[]), vec![r.clone()], vec![], prefill(5, 4));
        raw.tick(
            dig(1, &[(5, PhaseCode::Start, 4, 1, &[])]),
            vec![],
            vec![],
            decode(5),
        );
        raw.settles_at(want[0]);
        let mut reported = want[0] as u32;
        for (k, &n) in want.iter().enumerate().skip(1) {
            let d = dig(
                1 + k as u64,
                &[(
                    5,
                    PhaseCode::Spec,
                    4,
                    1 + k as u32,
                    &te[..reported as usize],
                )],
            );
            raw.tick(d, vec![], vec![], decode(5));
            reported += n as u32;
            raw.settles_at(reported as usize);
        }
        raw.tick(
            dig(4, &[(5, PhaseCode::Spec, 4, 4, &te[..reported as usize])]),
            vec![],
            vec![5],
            Work::Idle,
        );
        raw.conn.send(&Control::Shutdown).unwrap();
        result(&raw.rx, "rank 1").expect("rank 1");
        let run = &runs(&raw.log)[0];
        assert_eq!(
            run.cycles.as_ref(),
            Some(&want),
            "temperature {temperature}"
        );
        assert_eq!(run.cache.len(), reported as usize);
        assert_eq!(run.decodes, run.cache);
        let exp = spec_expected(&r.prompt, &r.params);
        let inputs: Vec<u32> = exp.tokens[..reported as usize - 1]
            .iter()
            .map(|t| t.0)
            .collect();
        assert_eq!(run.cache[1..], inputs[..], "temperature {temperature}");
    }
}

/// Every tick that does not follow from rank 1's own set fails rank 1 with a desync naming the difference: a
/// skipped tick, a wrong digest, work for an unknown or cancelled sequence, a decode before the prefill ended, a
/// slice off the grid or past the context, a prefill of a decoding sequence, an id admitted twice, a cancel of an
/// unknown sequence, a decode of more sequences than the model batches, and a shutdown with a sequence still
/// running.
#[test]
fn rank1_fails_on_a_desync() {
    type Case = (&'static str, fn(&mut Raw));
    let cases: [Case; 12] = [
        ("tick 2 follows tick 0", |raw| {
            raw.send_tick(2, dig(1, &[]), vec![], vec![], Work::Idle)
        }),
        ("digests differ", |raw| {
            raw.tick(123, vec![], vec![], Work::Idle)
        }),
        ("not running", |raw| {
            raw.tick(dig(0, &[]), vec![], vec![], decode(99))
        }),
        ("cancelled", |raw| {
            raw.tick(dig(0, &[]), vec![long_request(5)], vec![5], decode(5))
        }),
        ("before its prefill ended", |raw| {
            raw.tick(dig(0, &[]), vec![long_request(5)], vec![], decode(5))
        }),
        ("off the grid", |raw| {
            raw.tick(dig(0, &[]), vec![long_request(5)], vec![], prefill(5, 3))
        }),
        ("past its context", |raw| {
            raw.tick(dig(0, &[]), vec![long_request(5)], vec![], prefill(5, 8))
        }),
        ("in phase Start", |raw| {
            raw.tick(dig(0, &[]), vec![long_request(5)], vec![], prefill(5, 4));
            let d = dig(1, &[(5, PhaseCode::Start, 4, 1, &[])]);
            raw.tick(d, vec![], vec![], prefill(5, 0));
        }),
        ("admitted while running", |raw| {
            raw.tick(
                dig(0, &[]),
                vec![long_request(5), long_request(5)],
                vec![],
                Work::Idle,
            )
        }),
        ("cancel of request 7", |raw| {
            raw.tick(dig(0, &[]), vec![], vec![7], Work::Idle)
        }),
        ("more than the model's batch of 1", |raw| {
            let ids = vec![5, 6];
            raw.tick(dig(0, &[]), vec![], vec![], Work::Decode { ids })
        }),
        ("desync at shutdown", |raw| {
            raw.tick(dig(0, &[]), vec![long_request(5)], vec![], prefill(5, 4));
            raw.conn.send(&Control::Shutdown).unwrap();
        }),
    ];
    for (want, send) in cases {
        let mut raw = Raw::new(false);
        send(&mut raw);
        let e = result(&raw.rx, "rank 1").expect_err(want);
        let msg = format!("{e:#}");
        assert!(
            msg.contains("desync") && msg.contains(want),
            "{want}: {msg}"
        );
    }
}

/// After a restore, rank 1 refuses a slice whose origin is not the one its own hit gives, before it runs anything:
/// one off by whole chunks, and one that covers the whole suffix, whose length is the same on the grid. A slice that
/// ends off the origin's chunks and an empty one are refused too, and an origin on the restore tick.
#[test]
fn rank1_refuses_another_origin() {
    let slice = |tokens, origin| Work::Prefill {
        id: 5,
        tokens,
        origin,
    };
    // (rank 1's rule, the restore tick's origin, the slice after it, the refusal; None: it runs)
    for (min, restore, work, want) in [
        (Some(6), None, slice(16, Some(6)), None),
        (Some(6), None, slice(8, Some(6)), None),
        (None, None, slice(16, None), None),
        (Some(6), None, slice(16, None), Some("from None")),
        (Some(6), None, slice(16, Some(2)), Some("from Some(2)")),
        (Some(6), None, slice(16, Some(10)), Some("from Some(10)")),
        (None, None, slice(16, Some(6)), Some("from Some(6)")),
        (Some(6), None, slice(6, Some(6)), Some("off the grid")),
        (Some(6), None, slice(0, Some(6)), Some("an empty slice")),
        (Some(6), None, slice(20, Some(6)), Some("past its context")),
        (Some(6), Some(6), slice(16, Some(6)), Some("from Some(6)")),
    ] {
        let label = format!("{min:?}, {restore:?}, {work:?}");
        let mut model = FakeModel::solo();
        (model.replay, model.origin_min) = (2, min);
        let ops = model.ops.clone();
        let prefix = fake::FakePrefix::solo(&model);
        let (mut conn, rx, _) = raw_leader_of(model, prefix);
        let r = greedy_request(5, (0..23).collect(), 3, vec![]);
        let mut send = |t, digest, admit, work| {
            let tick = Tick {
                t,
                digest,
                admit,
                cancel: vec![],
                work,
                gap_us: 0,
                throttle: Throttle::default(),
                cache_limit: 0,
                ahead: vec![],
            };
            conn.send(&Control::Tick(tick)).unwrap();
        };
        let admit = Admit {
            request: r,
            image_bytes: None,
            images: None,
            plan: PrefixPlan { tokens: 6 },
            throttle: Throttle::default(),
        };
        send(1, dig(0, &[]), vec![admit], slice(0, restore));
        let d = dig(1, &[(5, PhaseCode::Prefill, 6, 1, &[])]);
        send(2, d, vec![], work);
        // A tick out of turn ends rank 1 after a slice it accepted.
        send(9, 0, vec![], Work::Idle);
        let e = result(&rx, "rank 1").expect_err(&label);
        let msg = format!("{e:#}");
        assert!(msg.contains("desync"), "{label}: {msg}");
        assert!(
            msg.contains(want.unwrap_or("tick 9 follows tick 2")),
            "{label}: {msg}"
        );
        let ran = ops.lock().unwrap().len();
        assert_eq!(ran > 0, want.is_none(), "{label}: rank 1 ran {ran} calls");
    }
}
#[test]
fn rank1_fails_when_rank0_vanishes_mid_request_and_stops_cleanly_otherwise() {
    let mut raw = Raw::new(false);
    raw.tick(dig(0, &[]), vec![long_request(5)], vec![], prefill(5, 4));
    std::thread::sleep(Duration::from_millis(20));
    let Raw { conn, rx, .. } = raw;
    drop(conn);
    let e = result(&rx, "rank 1").expect_err("rank 1");
    assert!(format!("{e:#}").contains("mid-request"), "{e:#}");

    let mut raw = Raw::new(false);
    let mut short = long_request(6);
    short.params.max_tokens = 1;
    raw.tick(dig(0, &[]), vec![short], vec![], prefill(6, 4));
    raw.tick(
        dig(1, &[(6, PhaseCode::Start, 4, 1, &[])]),
        vec![],
        vec![],
        decode(6),
    );
    raw.conn.send(&Control::Shutdown).unwrap();
    result(&raw.rx, "rank 1").expect("shutdown");

    let raw = Raw::new(false);
    drop(raw.conn);
    result(&raw.rx, "rank 1").expect("eof while idle");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_error_fails_the_running_queued_and_later_requests() {
    let (mut m0, m1) = FakeModel::pair();
    m0.fail_at_decode = Some(20);
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, cap(2));
    let mut rxs: Vec<_> = (0..3)
        .map(|id| {
            let mut r = long_request(id);
            r.prompt.push(id as u32);
            pair.handle.submit(r)
        })
        .collect();
    let e0 = result(&pair.leader, "rank 0").expect_err("rank 0");
    assert!(format!("{e0:#}").contains("injected"), "{e0:#}");
    let e1 = result(&pair.follower, "rank 1").expect_err("rank 1");
    assert!(format!("{e1:#}").contains("peer"), "{e1:#}");
    for (id, rx) in rxs.iter_mut().enumerate() {
        let mut last = None;
        while let Some(ev) = next(rx).await {
            last = Some(ev);
        }
        assert!(
            matches!(last, Some(Event::Error { id: i, .. }) if i == id as u64),
            "{id}: {last:?}"
        );
    }
    let mut late = pair.handle.submit(long_request(9));
    assert!(matches!(
        next(&mut late).await,
        Some(Event::Error { id: 9, .. })
    ));
    let decodes: usize = runs(&pair.logs[0]).iter().map(|r| r.decodes.len()).sum();
    assert_eq!(decodes, 20);
}

#[tokio::test]
#[ignore = "check-long: fills the report socket and waits for the production write timeout"]
async fn rank1_keeps_processing_controls_when_report_writes_stall_long() {
    let client = tokio::net::TcpSocket::new_v4().unwrap();
    client.set_recv_buffer_size(8192).unwrap();
    let server = tokio::net::TcpSocket::new_v4().unwrap();
    server.set_send_buffer_size(8192).unwrap();
    server.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let listener = server.listen(1).unwrap();
    let peer = client
        .connect(listener.local_addr().unwrap())
        .await
        .unwrap()
        .into_std()
        .unwrap();
    let (stream, _) = listener.accept().await.unwrap();
    let stream = stream.into_std().unwrap();
    let send = tokio::net::TcpSocket::from_std_stream(stream.try_clone().unwrap());
    send.set_send_buffer_size(8192).unwrap();
    let recv = tokio::net::TcpSocket::from_std_stream(peer.try_clone().unwrap());
    recv.set_recv_buffer_size(8192).unwrap();
    drop((send, recv));
    let mut probe = stream.try_clone().unwrap();
    let (sampled, samples) = mpsc::channel();
    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || {
        let mut model = FakeModel::solo();
        model.sample_memory = Some(Box::new(move || {
            sampled.send(())?;
            Ok(42)
        }));
        let _ = done.send(leo_engine::run_follower(
            &mut model,
            &mut NoCache,
            stream,
            &hello(),
            None,
            None,
        ));
    });
    let mut conn = Conn::new(peer).unwrap();
    leo_engine::control::hello_leader(&mut conn, &hello()).unwrap();
    // Fill the small report socket with real samples, without ever reading after the Hello.
    // Far more than the two 8 KiB socket buffers can hold even with best-effort report drops.
    const SAMPLES: u64 = 100_000;
    let deadline = Instant::now() + Duration::from_secs(10);
    for id in 1..=SAMPLES {
        conn.send(&Control::SampleMemory {
            id,
            give_back: false,
            trim: 0,
        })
        .unwrap();
        samples.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(
            Instant::now() < deadline,
            "sending memory sample {id} took too long"
        );
    }

    conn.send(&Control::Tick(Tick {
        t: 1,
        digest: dig(0, &[]),
        admit: vec![],
        cancel: vec![],
        work: Work::Idle,
        gap_us: 0,
        throttle: Throttle::default(),
        cache_limit: 0,
        ahead: vec![],
    }))
    .unwrap();
    conn.send(&Control::SampleMemory {
        id: SAMPLES + 1,
        give_back: false,
        trim: 0,
    })
    .unwrap();
    // The next control must be handled without waiting for the two-second report write deadline.
    samples.recv_timeout(Duration::from_secs(1)).unwrap();

    // Without rank 0 reading any reports, the stalled writer must half-close the connection.
    std::thread::sleep(Duration::from_millis(2300));
    probe
        .set_write_timeout(Some(Duration::from_millis(300)))
        .unwrap();
    let state = probe.write(&[0]);
    assert!(
        matches!(&state, Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe),
        "{state:?}"
    );
    conn.send(&Control::SampleMemory {
        id: SAMPLES + 2,
        give_back: false,
        trim: 0,
    })
    .unwrap();
    samples.recv_timeout(Duration::from_secs(1)).unwrap();
    conn.send(&Control::Shutdown).unwrap();
    finished
        .recv_timeout(Duration::from_secs(1))
        .unwrap()
        .unwrap();
}
/// The seed of a request [`raw_leader_with`]'s speculative model declines.
const DECLINED: u64 = 1;

/// Rank 1 against a hand-driven rank 0 (an uncoupled model, so only the control channel paces it), with the model
/// decoding requests speculatively (but for a [`DECLINED`] one), in batched cycles and plain steps of up to 8 too,
/// when `spec`.
fn raw_leader_with(spec: bool) -> (Conn, mpsc::Receiver<Result<()>>, Log) {
    let mut model = FakeModel::solo();
    model.spec = spec;
    model.max_prefill_batch = 8;
    if spec {
        model.decline = |p| p.seed == DECLINED;
        (model.max_batch, model.max_spec_batch) = (8, 8);
    }
    raw_leader_of(model, NoCache)
}

/// Rank 1 running `model` and `prefix` against a hand-driven rank 0.
fn raw_leader_of(
    mut model: FakeModel,
    mut prefix: impl leo_engine::PrefixCache<fake::FakeCache> + Send + 'static,
) -> (Conn, mpsc::Receiver<Result<()>>, Log) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = mpsc::channel();
    let log = model.log();
    std::thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        let _ = tx.send(leo_engine::run_follower(
            &mut model,
            &mut prefix,
            s,
            &hello(),
            None,
            None,
        ));
    });
    let mut conn = Conn::new(TcpStream::connect(addr).unwrap()).unwrap();
    conn.send(&Control::Hello(hello())).unwrap();
    assert_eq!(
        conn.recv::<HelloReply>().unwrap(),
        Recv::Msg(HelloReply::Ok)
    );
    (conn, rx, log)
}

#[test]
fn rank1_refuses_garbage_instead_of_hello() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        let _ = tx.send(leo_engine::run_follower(
            &mut FakeModel::solo(),
            &mut NoCache,
            s,
            &hello(),
            None,
            None,
        ));
    });
    let mut s = TcpStream::connect(addr).unwrap();
    s.write_all(&[0, 0, 0, 2, b'4', b'2']).unwrap();
    assert!(result(&rx, "rank 1").is_err());
}

/// Rank 0 against a hand-driven rank 1 that answers the Hello and then reads nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_whose_tick_cannot_be_sent_ends_with_an_error() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (handle, inbox) = leo_engine::channel(NonZeroUsize::MIN, open_ledger());
    let (ltx, leader) = mpsc::channel();
    std::thread::spawn(move || {
        let s = TcpStream::connect(addr).unwrap();
        let r = leo_engine::run_leader(&mut FakeModel::solo(), &mut NoCache, s, &hello(), inbox);
        let _ = ltx.send(r);
    });
    let (s, _) = listener.accept().unwrap();
    let mut rank1 = Conn::new(s).unwrap();
    assert!(matches!(
        rank1.recv::<Control>().unwrap(),
        Recv::Msg(Control::Hello(_))
    ));
    rank1.send(&HelloReply::Ok).unwrap();

    let mut one = long_request(1);
    one.params.max_tokens = 4;
    let mut rx = handle.submit(one);
    let mut last = None;
    while let Some(ev) = next(&mut rx).await {
        last = Some(ev);
    }
    assert!(
        matches!(
            last,
            Some(Event::Done {
                id: 1,
                reason: FinishReason::Length,
                ..
            })
        ),
        "{last:?}"
    );

    // Closing with unread bytes (the ticks) resets the connection: rank 0's next write fails.
    drop(rank1);
    tokio::time::sleep(Duration::from_millis(100)).await;
    let mut rx = handle.submit(long_request(2));
    let mut last = None;
    while let Some(ev) = next(&mut rx).await {
        last = Some(ev);
    }
    assert!(matches!(last, Some(Event::Error { id: 2, .. })), "{last:?}");
    assert!(result(&leader, "rank 0").is_err());
}

// ---- Prefix cache: rank 0 plans, both ranks restore, insert after the request ----

const LONG_PREFIX: u32 = 71 * 4096;

async fn checked(handle: &EngineHandle, request: Request) -> leo_engine::Submission {
    let ctx = leo_obs::request::Ctx::new(tracing::Span::none(), "test");
    timeout(WAIT, handle.submit_checked(request, ctx))
        .await
        .unwrap()
}

fn start_long_prefix(loadable_on_peer: usize) -> (Pair, [Calls; 2]) {
    start_long_prefix_replanned(loadable_on_peer, LONG_PREFIX)
}

/// [`start_long_prefix`] where rank 0 plans `LONG_PREFIX` the first time and `later` for every plan after it (a cache
/// that has since lost blocks).
fn start_long_prefix_replanned(loadable_on_peer: usize, later: u32) -> (Pair, [Calls; 2]) {
    start_long_prefix_with(loadable_on_peer, later, |_, _, _| {})
}

/// [`start_long_prefix_replanned`], with `configure` adjusting the models and rank 0's cache before the start.
fn start_long_prefix_with(
    loadable_on_peer: usize,
    later: u32,
    configure: impl FnOnce(&mut FakeModel, &mut FakeModel, &mut FakePrefix),
) -> (Pair, [Calls; 2]) {
    let plans = Arc::new(AtomicU64::new(0));
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.chunk, m1.chunk) = (4096, 4096);
    (m0.replay, m1.replay) = (128, 128);
    let (mut p0, mut p1) = FakePrefix::pair(&m0, &m1);
    p0.plan_tokens = Box::new(move |ctx| {
        if ctx.len() == 299_999 && ctx[0] == 1 {
            if plans.fetch_add(1, Ordering::Relaxed) == 0 {
                LONG_PREFIX
            } else {
                later
            }
        } else {
            0
        }
    });
    p1.loadable = Box::new(move |_, _| loadable_on_peer);
    configure(&mut m0, &mut m1, &mut p0);
    let calls = [p0.calls.clone(), p1.calls.clone()];
    let ledger = Ledger {
        guard: MemoryGuard {
            available: 35_000_000_000,
            steady: 0,
            floor: 24_000_000_000,
            fixed: 6_000_000_000,
            per_token: 100_000,
            calibration: None,
            cache: 0,
            prefix_free: 0,
        },
        kv_per_token: 12_000,
        context_tokens: 1_000_000,
    };
    let admission = Admission {
        memory: ledger,
        ..cap(1)
    };
    (
        start_with(hello(), hello(), m0, m1, p0, p1, admission),
        calls,
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn checked_admission_prices_only_the_uncached_suffix() {
    let (pair, calls_by_rank) = start_long_prefix(LONG_PREFIX as usize);
    let invalid = checked(&pair.handle, greedy_request(0, vec![], 1, vec![])).await;
    assert_eq!(invalid.max_prompt_tokens, None);
    assert!(matches!(
        next(&mut invalid.events.unwrap()).await,
        Some(Event::Error { id: 0, .. })
    ));
    let cold = greedy_request(1, vec![2; 300_000], 1, vec![]);
    let warm = greedy_request(2, vec![1; 300_000], 1, vec![]);
    let refused = checked(&pair.handle, cold).await;
    assert_eq!(refused.max_prompt_tokens, Some(50_000));
    let error = refused.events.unwrap_err();
    assert_eq!(
        (error.tokens, error.completion, error.max_tokens),
        (300_000, None, 50_000)
    );
    assert!(!error.to_string().contains("accepted max_tokens"));
    let accepted = checked(&pair.handle, warm.clone()).await;
    assert_eq!(accepted.max_prompt_tokens, Some(50_000));
    assert_eq!(
        collect(&mut accepted.events.unwrap()).await,
        expected_cached(&warm, LONG_PREFIX)
    );
    for (log, rank_calls) in pair.logs.iter().zip(&calls_by_rank) {
        let runs = runs(log);
        assert_eq!(runs.len(), 1, "only the warm request should run");
        assert_eq!(runs[0].restored.len(), LONG_PREFIX as usize);
        assert_eq!(
            runs[0].prefill.len(),
            warm.prompt.len() - 1 - LONG_PREFIX as usize
        );
        assert!(calls(rank_calls).contains(&Call::Restore {
            id: warm.id,
            planned: LONG_PREFIX,
            got: LONG_PREFIX as usize,
        }));
    }
    assert_eq!(
        calls(&calls_by_rank[0])
            .iter()
            .filter(|c| matches!(c, Call::Plan { .. }))
            .count(),
        2,
        "exactly one plan per request"
    );
    finish(pair);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shrunk_restore_that_does_not_fit_cancels_before_suffix_prefill() {
    let actual = 64 * 4096;
    let (pair, calls_by_rank) = start_long_prefix(actual);
    let warm = greedy_request(1, vec![1; 300_000], 1, vec![]);
    let mut events = checked(&pair.handle, warm.clone()).await.events.unwrap();
    let got = collect(&mut events).await;
    assert!(
        matches!(&got[..], [Event::Error { id: 1, msg }] if
            msg.contains("restored 262144 of 290816 planned tokens") && msg.contains("retry later")),
        "{got:?}"
    );
    for (log, rank_calls) in pair.logs.iter().zip(&calls_by_rank) {
        let runs = runs(log);
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].restored.len(), actual);
        assert!(runs[0].prefill.is_empty() && runs[0].decodes.is_empty());
        assert!(calls(rank_calls).contains(&Call::Restore {
            id: warm.id,
            planned: LONG_PREFIX,
            got: actual,
        }));
    }
    let next = prefix_request(2);
    let mut events = checked(&pair.handle, next.clone()).await.events.unwrap();
    assert_eq!(collect(&mut events).await, expected_cached(&next, 0));
    finish(pair);
}

/// A 71-token prompt planned as a hit of 68 tokens, past a 64-row envelope; rank 1 can only load `loadable` of them.
/// Deep steps of 4 and 12 rows cost 5 and 8 beyond the limits `measured` names; all of `available` is steady. Returns the
/// request's events, the tokens each rank prefilled after its restore and the cache limits each rank was set to.
async fn deep_hit_that_shrinks(
    available: u64,
    loadable: usize,
    measured: &'static [DeepStep],
) -> (Vec<Event>, [usize; 2], Vec<u64>) {
    let (m0, m1) = FakeModel::pair();
    let models = [m0, m1].map(|mut m| {
        (m.chunk, m.replay) = (4096, 2);
        m
    });
    let limits = [models[0].limits.clone(), models[1].limits.clone()];
    let [m0, m1] = models;
    let (mut p0, mut p1) = FakePrefix::pair(&m0, &m1);
    p0.plan_tokens = Box::new(|ctx| if ctx.len() == 70 { 68 } else { 0 });
    p1.loadable = Box::new(move |_, _| loadable);
    let mut memory = calibrated_ledger(available, 0);
    memory.guard.steady = available;
    memory.guard.calibration = Some(Box::leak(Box::new(Calibration {
        deep: measured,
        open_end: 70,
        ..CALIBRATION
    })));
    let admission = Admission { memory, ..cap(1) };
    let pair = start_with(hello(), hello(), m0, m1, p0, p1, admission);
    let r = greedy_request(1, vec![1; 71], 1, vec![]);
    let events = collect(&mut checked(&pair.handle, r.clone()).await.events.unwrap()).await;
    let prefilled = [0, 1].map(|rank| {
        let runs = runs(&pair.logs[rank]);
        assert_eq!((runs.len(), runs[0].restored.len()), (1, loadable));
        runs[0].prefill.len()
    });
    finish(pair);
    let [seen, other] = limits.map(|l| l.lock().unwrap().clone());
    assert_eq!(seen, other, "both ranks set the same limits");
    if matches!(events[..], [Event::Token { .. }, ..]) {
        assert_eq!(events, expected_cached(&r, loadable as u32));
    }
    (events, prefilled, seen)
}

/// A deep hit that comes back smaller after the vote is priced again at the limit it runs under. The request reserves 72;
/// the old rule needs 100 + 72 + 65 = 237, at the largest limit only.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_deep_hit_that_shrinks_after_the_vote_is_priced_at_the_running_limit() {
    const SMALLEST: &[DeepStep] = &[
        DeepStep {
            rows: 4,
            end: 70,
            growth: [None, None, None, Some(5)],
        },
        DeepStep {
            rows: 12,
            end: 70,
            growth: [None, None, None, Some(8)],
        },
    ];
    let cancelled = |(events, prefilled, _): &(Vec<Event>, [usize; 2], Vec<u64>), got: usize| {
        assert_eq!(*prefilled, [0, 0], "cancelled before the suffix");
        assert!(
            matches!(&events[..], [Event::Error { id: 1, msg }]
                if msg.contains(&format!("restored {got} of 68 planned tokens"))),
            "{events:?}"
        );
    };
    // To the 12-row step at the smallest limit: 20 + 72 + 5 = 97 admits it, the 12 rows need 100.
    let run = deep_hit_that_shrinks(100, 60, SMALLEST).await;
    assert_eq!(run.1, [10, 10]);
    assert_eq!(run.2[0], 20);
    cancelled(&deep_hit_that_shrinks(99, 60, SMALLEST).await, 60);
    // To 32 rows, which no step covers: the old rule does not exist at the smallest limit, whatever is available there.
    cancelled(&deep_hit_that_shrinks(236, 40, SMALLEST).await, 40);
    // At the largest limit the old rule started it (237). Nothing came back, so its 71 rows need 243 by that rule. The step
    // there prices them too, now that the limit is chosen: 90 + 72 + 75.
    const fn largest(growth: u64) -> [DeepStep; 1] {
        [DeepStep {
            rows: 71,
            end: 70,
            growth: [Some(growth), None, None, None],
        }]
    }
    const FITS: &[DeepStep] = &largest(75);
    let run = deep_hit_that_shrinks(237, 0, FITS).await;
    assert_eq!(run.1, [70, 70]);
    assert_eq!(run.2[0], 90);
    const TOO_LARGE: &[DeepStep] = &largest(76);
    cancelled(&deep_hit_that_shrinks(237, 0, TOO_LARGE).await, 0);
}

/// `calibrated_ledger` with deep steps of 4 and 12 rows at 5 and 8 beyond the smallest limit, for prompts of 71 tokens.
fn deep_ledger(available: u64, steady: u64, cache: u64) -> Ledger {
    const STEPS: &[DeepStep] = &[
        DeepStep {
            rows: 4,
            end: 70,
            growth: [None, None, None, Some(5)],
        },
        DeepStep {
            rows: 12,
            end: 70,
            growth: [None, None, None, Some(8)],
        },
    ];
    const DEEP: Calibration = Calibration {
        deep: STEPS,
        open_end: 70,
        ..CALIBRATION
    };
    let mut l = calibrated_ledger(available, cache);
    (l.guard.steady, l.guard.calibration) = (steady, Some(&DEEP));
    l
}

/// Prefix caches that plan and load 68 tokens of a 71-token prompt: a deep hit of 4 rows for [`deep_ledger`].
fn deep_hits(m0: &mut FakeModel, m1: &mut FakeModel) -> (FakePrefix, FakePrefix) {
    (m0.chunk, m1.chunk) = (4096, 4096);
    (m0.replay, m1.replay) = (2, 2);
    let (mut p0, p1) = FakePrefix::pair(m0, m1);
    p0.plan_tokens = Box::new(|ctx| if ctx.len() == 70 { 68 } else { 0 });
    (p0, p1)
}

fn deep_request(id: u64) -> Request {
    greedy_request(id, vec![id as u32; 71], 1, vec![])
}

/// Beside a deep hit that decodes, a new one is judged by the steady bytes with its own growth alone, and a new shallow
/// prefill by the available ones: the first hit's growth ended with its prefill.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_decoding_deep_hit_leaves_only_its_kv_and_a_new_one_needs_steady_memory() {
    let mut first = deep_request(1);
    first.params = long_request(1).params;
    let shallow = rows_request(2, 10, 5);
    let l = calibrated_ledger(0, 0);
    let reserved = |r: &Request| l.reservation(r.prompt.len(), r.params.max_tokens);
    // At the limit of 20: 5 for the new deep hit out of the steady bytes, 16 for 10 cold rows out of the available ones.
    for (new, restored, available, steady, fits) in [
        (deep_request(2), 68, 60, 5, true),
        (deep_request(2), 68, 60, 4, false),
        (shallow.clone(), 0, 16, 0, true),
        (shallow.clone(), 0, 15, 15, false),
    ] {
        let both = 20 + reserved(&first) + reserved(&new);
        // The first one runs in any case.
        let alone = 20 + reserved(&first) + 5;
        let (mut m0, mut m1) = FakeModel::pair();
        let (p0, p1) = deep_hits(&mut m0, &mut m1);
        let limits = m0.limits.clone();
        let admission = Admission {
            memory: deep_ledger(both + available, (both + steady).max(alone), 0),
            ..cap(4)
        };
        let pair = start_with(hello(), hello(), m0, m1, p0, p1, admission);
        let mut running = pair.handle.submit(first.clone());
        assert!(matches!(
            next(&mut running).await,
            Some(Event::Token { .. })
        ));
        assert_eq!(limits.lock().unwrap()[0], 20);
        let mut rx = pair.handle.submit(new.clone());
        if !fits {
            assert!(silent(&mut rx).await, "{available}, {steady}");
            pair.handle.cancel(1);
        }
        assert_eq!(
            collect(&mut rx).await,
            expected_cached(&new, restored),
            "{available}, {steady}"
        );
        pair.handle.cancel(1);
        collect(&mut running).await;
        finish(pair);
    }
}

/// The steady bytes are the lower of the two ranks', sampled when idle, and 0 on one rank takes the deep steps away: the
/// request needs 20 + 72 + 5 = 97 of them; without a step it would need 237 available bytes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_deep_hit_needs_steady_memory_on_both_ranks() {
    let (mut m0, mut m1) = FakeModel::pair();
    let (p0, p1) = deep_hits(&mut m0, &mut m1);
    let peer = Arc::new(AtomicU64::new(0));
    m0.sample_steady = Some(Box::new(|| Ok(97)));
    let sampled = peer.clone();
    m1.sample_steady = Some(Box::new(move || Ok(sampled.load(Ordering::Relaxed))));
    let admission = Admission {
        memory: deep_ledger(200, 0, 0),
        ..cap(1)
    };
    let pair = start_with(hello(), hello(), m0, m1, p0, p1, admission);
    let r = deep_request(1);
    // Not sampled yet: today's rule, which names the available bytes.
    let refused = checked(&pair.handle, r.clone()).await.events.unwrap_err();
    assert_eq!(
        (refused.need(), refused.budget, refused.steady),
        (236, 200, false)
    );
    // Rank 1 is short by one, then has enough.
    for (steady, fits) in [(96, false), (97, true)] {
        peer.store(steady, Ordering::Relaxed);
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            match checked(&pair.handle, r.clone()).await.events {
                Ok(mut events) => {
                    assert!(fits, "admitted with {steady}");
                    assert_eq!(collect(&mut events).await, expected_cached(&r, 68));
                    break;
                }
                Err(e) if !fits && e.steady => {
                    assert_eq!((e.budget, e.need()), (96, 97));
                    assert!(e.to_string().contains("of steadily available memory"));
                    break;
                }
                Err(e) => {
                    assert!(Instant::now() < deadline, "no new sample: {e}");
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            }
        }
    }
    finish(pair);
}

/// The steady bytes lose at once what a lowered limit trims: the snapshot credits 75 of cache. A shallow request (90 + 60 + 10
/// = 160 of 159 available) runs at the limit of 60, which takes 15 off; the deep one that follows it before any new sample
/// needs 97 of the steady bytes left at 20: 152 - 15 - 40.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lowered_limit_takes_its_trimmed_cache_out_of_the_steady_bytes_too() {
    for (steady, fits) in [(152, true), (151, false)] {
        let (mut m0, mut m1) = FakeModel::pair();
        let (p0, p1) = deep_hits(&mut m0, &mut m1);
        let limits = m0.limits.clone();
        let admission = Admission {
            memory: deep_ledger(159, steady, 75),
            ..cap(4)
        };
        let pair = start_with(hello(), hello(), m0, m1, p0, p1, admission);
        let shallow = rows_request(2, 10, 50);
        let mut rx = pair.handle.submit(shallow.clone());
        assert_eq!(collect(&mut rx).await, expected_events(&shallow, false));
        assert_eq!(limits.lock().unwrap()[0], 60);
        let r = deep_request(1);
        match checked(&pair.handle, r.clone()).await.events {
            Ok(mut events) => {
                assert!(fits);
                assert_eq!(collect(&mut events).await, expected_cached(&r, 68));
            }
            Err(e) => assert_eq!((fits, e.steady, e.budget, e.need()), (false, true, 96, 97)),
        }
        finish(pair);
    }
}

/// What a lowered limit takes off the sample delays a request that runs beside it, but refuses none: when the first one ends a
/// new sample counts those pages again. The first runs at 60 (90 + r + 10 is one more than there is), which takes 15 off.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lowered_limit_refuses_nothing_that_fits_when_the_engine_is_idle() {
    let l = calibrated_ledger(0, 0);
    let mut first = rows_request(1, 10, 1);
    first.params = long_request(1).params;
    let available = 90 + l.reservation(10, first.params.max_tokens) + 10 - 1;
    // Past the envelope, so only the old pricing at the largest limit: 100 + 65 rows + the reservation. All there is, or one more.
    let room = (available - 100 - 65) as u32;
    for (reserved, fits) in [(room, true), (room + 1, false)] {
        let (m0, m1) = FakeModel::pair();
        let limits = m0.limits.clone();
        let admission = Admission {
            memory: calibrated_ledger(available, 75),
            ..cap(4)
        };
        let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
        let mut running = pair.handle.submit(first.clone());
        assert!(matches!(
            next(&mut running).await,
            Some(Event::Token { .. })
        ));
        assert_eq!(limits.lock().unwrap()[0], 60);
        let submission = checked(&pair.handle, rows_request(2, 65, reserved - 65)).await;
        assert_eq!(submission.events.is_ok(), fits);
        if let Ok(mut rx) = submission.events {
            assert!(silent(&mut rx).await, "not beside the first one");
            pair.handle.cancel(1);
            assert!(matches!(next(&mut rx).await, Some(Event::Token { .. })));
        }
        for id in [1, 2] {
            pair.handle.cancel(id);
        }
        collect(&mut running).await;
        finish(pair);
    }
}

/// Deep hits at the limit of 20, where the old pricing never fits: as many run at once as the measured prices add up for. Beside
/// decoding ones a hit counts 10, what the old pricing has beyond the cache, not its own 5; the last one lacks the room.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deep_hits_add_up_to_as_many_as_were_measured_at_once() {
    let endless = |id| {
        let mut r = deep_request(id);
        r.params.max_tokens = 100_000;
        r.params.ignore_eos = true;
        r
    };
    let reserved = calibrated_ledger(0, 0).reservation(71, 100_000);
    for (at_once, room, runs) in [(4, 10, 4), (3, 10, 3), (2, 10, 2), (4, 9, 3)] {
        let (mut m0, mut m1) = FakeModel::pair();
        let (p0, p1) = deep_hits(&mut m0, &mut m1);
        let bytes = 20 + 4 * reserved + room;
        let mut memory = deep_ledger(bytes, bytes, 0);
        // The old pricing charges all of the tier's room.
        memory.guard.prefix_free = 1 << 40;
        memory.guard.calibration = memory.guard.calibration.map(|c| -> &'static Calibration {
            let at_once = [2, 2, 2, at_once];
            Box::leak(Box::new(Calibration { at_once, ..*c }))
        });
        let admission = Admission { memory, ..cap(4) };
        let pair = start_with(hello(), hello(), m0, m1, p0, p1, admission);
        let mut streams = Vec::new();
        for n in 1..=4 {
            let mut rx = pair.handle.submit(endless(n));
            if n <= runs {
                assert!(matches!(next(&mut rx).await, Some(Event::Token { .. })));
            } else {
                assert!(silent(&mut rx).await, "{at_once} {room}: {n}");
            }
            streams.push(rx);
        }
        for id in 1..=4 {
            pair.handle.cancel(id);
        }
        for mut rx in streams {
            collect(&mut rx).await;
        }
        finish(pair);
    }
}

/// [`deep_ledger`] with prefix blocks of 10 tokens and one byte (a 71-token prompt inserts at most 8) in a tier with so much
/// room that the old rule, which charges all of it, never fits.
fn deep_ledger_with_blocks(available: u64, steady: u64) -> Ledger {
    let mut l = deep_ledger(available, steady, 0);
    l.guard.prefix_free = 1 << 40;
    l.guard.calibration = l.guard.calibration.map(|c| -> &'static Calibration {
        Box::leak(Box::new(Calibration {
            prefix_block_tokens: 10,
            prefix_block_bytes: 1,
            ..*c
        }))
    });
    l
}

/// What a deep hit inserted when it ended is charged to the next one until an idle sample: beside a running request that one
/// waits, though it would fit by the running requests alone, until that one ends.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inserts_of_ended_requests_delay_a_deep_hit_until_the_next_idle_sample() {
    let endless = |mut r: Request| {
        r.params = long_request(r.id).params;
        r
    };
    let first = endless(deep_request(1));
    let beside = endless(rows_request(2, 10, 1));
    let next_one = deep_request(3);
    let l = calibrated_ledger(0, 0);
    let reserved = |r: &Request| l.reservation(r.prompt.len(), r.params.max_tokens);
    // The third beside the second: 5 of growth, 8 and 1 of inserts; the first one's 8 are what is missing.
    let steady = 20 + reserved(&beside) + reserved(&next_one) + 5 + 8 + 1;
    let available = 20 + reserved(&first) + reserved(&beside) + 16 + 8 + 1;
    for (more, waits) in [(0, true), (7, true), (8, false)] {
        let (mut m0, mut m1) = FakeModel::pair();
        let (p0, p1) = deep_hits(&mut m0, &mut m1);
        let samples = Arc::new(AtomicU64::new(0));
        let taken = samples.clone();
        m1.sample_steady = Some(Box::new(move || {
            taken.fetch_add(1, Ordering::Relaxed);
            Ok(steady + more)
        }));
        let admission = Admission {
            memory: deep_ledger_with_blocks(available, steady + more),
            ..cap(4)
        };
        let pair = start_with(hello(), hello(), m0, m1, p0, p1, admission);
        let mut rx = [&first, &beside].map(|r| pair.handle.submit(r.clone()));
        for events in &mut rx {
            assert!(matches!(next(events).await, Some(Event::Token { .. })));
        }
        // From here on one runs all the time; a slow start may have been sampled.
        let before = samples.load(Ordering::Relaxed);
        pair.handle.cancel(1);
        collect(&mut rx[0]).await;
        // Its own decision over HTTP does not know the ended ones: accepted.
        let accepted = enqueue(&pair.handle, &next_one).await;
        let mut events = accepted;
        if waits {
            assert!(silent(&mut events).await, "{more}");
            assert_eq!(
                samples.load(Ordering::Relaxed),
                before,
                "nothing is sampled while busy"
            );
            pair.handle.cancel(2);
        }
        assert_eq!(
            collect(&mut events).await,
            expected_cached(&next_one, 68),
            "{more}"
        );
        pair.handle.cancel(2);
        collect(&mut rx[1]).await;
        finish(pair);
    }
}

/// When nothing runs and only the inserts of ended requests are in the way, a sample is taken at once, which knows them: the
/// request waits for that, not for the next regular one, and is not refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_idle_engine_samples_at_once_for_a_deep_hit_that_ended_inserts_hold_back() {
    let steady = 20 + 72 + 5 + 8;
    // The first request gets a sample when it arrives, since it does not fit cold. The next regular one is due a second later,
    // so another before that was asked for. A slow machine may miss that second.
    for last in [false, false, true] {
        let (mut m0, mut m1) = FakeModel::pair();
        let (p0, p1) = deep_hits(&mut m0, &mut m1);
        let (sampled, samples) = mpsc::channel();
        m1.sample_steady = Some(Box::new(move || {
            sampled.send(Instant::now())?;
            Ok(steady)
        }));
        let admission = Admission {
            memory: deep_ledger_with_blocks(steady, steady),
            ..cap(1)
        };
        let pair = start_with(hello(), hello(), m0, m1, p0, p1, admission);
        for id in [1, 2] {
            let r = deep_request(id);
            let mut events = checked(&pair.handle, r.clone()).await.events.unwrap();
            assert_eq!(collect(&mut events).await, expected_cached(&r, 68));
        }
        finish(pair);
        let arrival = samples.try_recv().unwrap();
        let second = samples
            .try_recv()
            .expect("the second request needs a sample");
        if second - arrival < Duration::from_secs(1) {
            return;
        }
        assert!(!last, "only regular samples");
    }
}

/// A sample rank 1 does not answer in time leaves the ended requests' inserts charged: the next deep hit waits for one it does
/// answer, and is never refused for them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "check-long: waits for a memory report that comes too late"]
async fn a_missed_idle_sample_keeps_the_inserts_of_ended_requests_charged_long() {
    let (mut m0, mut m1) = FakeModel::pair();
    let (p0, p1) = deep_hits(&mut m0, &mut m1);
    let steady = 20 + 72 + 5 + 8;
    let samples = Arc::new(AtomicU64::new(0));
    let taken = samples.clone();
    m1.sample_steady = Some(Box::new(move || {
        // The first is for the first request's arrival.
        if taken.fetch_add(1, Ordering::Relaxed) == 1 {
            std::thread::sleep(Duration::from_millis(2_300));
        }
        Ok(steady)
    }));
    let admission = Admission {
        memory: deep_ledger_with_blocks(steady, steady),
        ..cap(1)
    };
    let pair = start_with(hello(), hello(), m0, m1, p0, p1, admission);
    for id in [1, 2] {
        let started = Instant::now();
        let r = deep_request(id);
        let mut events = checked(&pair.handle, r.clone()).await.events.unwrap();
        assert_eq!(collect(&mut events).await, expected_cached(&r, 68));
        assert_eq!(started.elapsed() > Duration::from_secs(2), id == 2);
    }
    // That one, the missed one and the one that let the request run; one between them is lost when rank 1 still writes its late
    // report.
    assert!(samples.load(Ordering::Relaxed) >= 3);
    finish(pair);
}

/// While a request runs neither rank samples, so a deep hit that comes then is judged by the steady bytes from before it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "check-long: waits through sampling windows on two loopback ranks"]
async fn the_steady_bytes_are_frozen_while_busy_long() {
    let (mut m0, mut m1) = FakeModel::pair();
    let (p0, p1) = deep_hits(&mut m0, &mut m1);
    let mut running = deep_request(1);
    running.params = long_request(1).params;
    let l = calibrated_ledger(0, 0);
    let r = deep_request(2);
    let steady = 20 + l.reservation(71, running.params.max_tokens) + l.reservation(71, 1) + 5;
    let peer = Arc::new(AtomicU64::new(steady));
    let sampled = peer.clone();
    m1.sample_steady = Some(Box::new(move || Ok(sampled.load(Ordering::Relaxed))));
    let admission = Admission {
        memory: deep_ledger(steady + 50, steady, 0),
        ..cap(4)
    };
    let pair = start_with(hello(), hello(), m0, m1, p0, p1, admission);
    let mut first = pair.handle.submit(running);
    assert!(matches!(next(&mut first).await, Some(Event::Token { .. })));
    peer.store(0, Ordering::Relaxed);
    tokio::time::sleep(Duration::from_millis(1_200)).await;
    let mut events = checked(&pair.handle, r.clone()).await.events.unwrap();
    assert_eq!(collect(&mut events).await, expected_cached(&r, 68));
    pair.handle.cancel(1);
    collect(&mut first).await;
    // Idle again: the next sample has no steady bytes, and a request that only fits by its step is refused.
    let mut long = deep_request(3);
    long.params = long_request(3).params;
    let deadline = Instant::now() + Duration::from_secs(5);
    while let Ok(mut events) = checked(&pair.handle, long.clone()).await.events {
        assert!(Instant::now() < deadline, "no new sample");
        pair.handle.cancel(3);
        collect(&mut events).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    finish(pair);
}

/// A third request whose hit shrinks after the vote must fit the old pricing again, as at its admission. Beside two
/// decoding ones, a 40-token prompt planned as a hit of 36 runs 5 rows, 31 once only 10 tokens are restored: the old
/// pricing asks 100 + the reservations + the rows, more than the calibrated 90 + the reservations + 10.
/// Where it does not it waits, like one whose planned rows do not fit, and then runs with what came back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_third_request_that_shrinks_after_the_vote_must_fit_the_old_pricing_again() {
    let running = [1, 2].map(|id| endless_request(id, 0));
    let hit = greedy_request(3, vec![3; 40], 1, vec![]);
    let l = calibrated_ledger(0, 0);
    let reserved: u64 = running
        .iter()
        .chain([&hit])
        .map(|r| l.reservation(r.prompt.len(), r.params.max_tokens))
        .sum();
    for (spare, runs) in [(31, true), (30, false), (5, false), (4, false)] {
        let (mut m0, mut m1) = FakeModel::pair();
        (m0.replay, m1.replay) = (2, 2);
        let (mut p0, mut p1) = FakePrefix::pair(&m0, &m1);
        p0.plan_tokens = Box::new(|ctx| if ctx.len() == 39 { 36 } else { 0 });
        p1.loadable = Box::new(|_, planned| planned.min(10) as usize);
        let admission = Admission {
            memory: calibrated_ledger(100 + reserved + spare, 0),
            ..cap(4)
        };
        let pair = start_with(hello(), hello(), m0, m1, p0, p1, admission);
        let mut others = running.clone().map(|r| pair.handle.submit(r));
        for rx in &mut others {
            assert!(matches!(next(rx).await, Some(Event::Token { .. })));
        }
        let mut rx = pair.handle.submit(hit.clone());
        if !runs {
            // It waits until one of the two ends, then its suffix runs.
            assert!(silent(&mut rx).await, "{spare}");
            pair.handle.cancel(1);
        }
        assert_eq!(collect(&mut rx).await, expected_cached(&hit, 10), "{spare}");
        for id in [1, 2] {
            pair.handle.cancel(id);
        }
        for mut rx in others {
            collect(&mut rx).await;
        }
        finish(pair);
    }
}

/// Four at once, each reserving 28: a hit of 36 of 40 tokens beside three decoding streams. The old pricing asks 100, the
/// reservations and the rows: 217 as planned, 243 with the 10 tokens that come back, 215 once one stream ended, 220 with the 5
/// that come back then; two at once need less than 218 whatever it computes. Each time it no longer fits it goes back to the head
/// of the queue, before the request that arrived after it, with what came back as its plan. Its client hears nothing, and can
/// cancel or leave.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_hit_that_shrinks_twice_beside_others_waits_twice_at_the_head_of_the_queue() {
    let start = || {
        let (mut m0, mut m1) = FakeModel::pair();
        (m0.replay, m1.replay) = (2, 2);
        let (mut p0, mut p1) = FakePrefix::pair(&m0, &m1);
        p0.plan_tokens = Box::new(|ctx| if ctx.len() == 39 { 36 } else { 0 });
        p1.loadable = Box::new(|_, planned| match planned {
            36 => 10,
            10 => 5,
            n => n as usize,
        });
        let calls = [p0.calls.clone(), p1.calls.clone()];
        let mut memory = calibrated_ledger(218, 0);
        memory.context_tokens = 28;
        let admission = Admission { memory, ..cap(4) };
        let pair = start_with(hello(), hello(), m0, m1, p0, p1, admission);
        (pair, calls)
    };
    let hit = greedy_request(43, vec![3; 40], 1, vec![]);
    let after = greedy_request(44, vec![4; 3], 1, vec![]);
    #[derive(Clone, Copy, PartialEq)]
    enum End {
        Runs,
        Cancelled,
        ClientGone,
    }
    for end in [End::Runs, End::Cancelled, End::ClientGone] {
        let rows = leo_obs::rows::capture();
        let (pair, calls_by_rank) = start();
        let mut streams = [1, 2, 3].map(|id| pair.handle.submit(endless_request(id, 0)));
        for rx in &mut streams {
            assert!(matches!(next(rx).await, Some(Event::Token { .. })));
        }
        let mut rx = checked(&pair.handle, hit.clone()).await.events.unwrap();
        assert!(silent(&mut rx).await, "no error");
        let mut later = pair.handle.submit(after.clone());
        match end {
            End::Runs => {
                pair.handle.cancel(1);
                assert!(silent(&mut rx).await, "no error the second time");
                assert!(silent(&mut later).await, "behind it");
                pair.handle.cancel(2);
                assert_eq!(collect(&mut rx).await, expected_cached(&hit, 5));
            }
            End::Cancelled => {
                pair.handle.cancel(hit.id);
                assert!(matches!(
                    collect(&mut rx).await[..],
                    [Event::Done {
                        reason: FinishReason::Cancelled,
                        completion_tokens: 0,
                        ..
                    }]
                ));
            }
            End::ClientGone => drop(rx),
        }
        assert_eq!(collect(&mut later).await, expected_events(&after, false));
        for id in [1, 2, 3] {
            pair.handle.cancel(id);
        }
        for rx in &mut streams {
            collect(rx).await;
        }
        let logs = pair.logs.clone();
        finish(pair);
        let planned = if end == End::Runs {
            &[(36, 10), (10, 5), (5, 5)][..]
        } else {
            &[(36, 10)]
        };
        for (calls_of, log) in calls_by_rank.iter().zip(&logs) {
            let restores: Vec<_> = calls(calls_of)
                .into_iter()
                .filter_map(|c| match c {
                    Call::Restore { id, planned, got } => {
                        (id == hit.id).then_some((planned as usize, got))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(restores, planned, "both ranks restore the same each time");
            // The runs that ended before a slice computed nothing.
            let hits = runs(log).into_iter().filter(|r| !r.restored.is_empty());
            let computed: Vec<usize> = hits.map(|r| r.prefill.len()).collect();
            let last = if end == End::Runs { 34 } else { 0 };
            assert_eq!(computed.iter().sum::<usize>(), last, "{computed:?}");
        }
        let plans = calls(&calls_by_rank[0]);
        let plans = plans
            .iter()
            .filter(|c| matches!(c, Call::Plan { ctx } if ctx.len() == 39));
        assert_eq!(plans.count(), 1, "planned once");
        if end == End::Runs {
            let all = rows.take_table("requests");
            let queued = all.iter().filter_map(|r| r["queue_ms"].as_f64());
            // Its waits, from its arrival on: at least the two silences.
            assert!(queued.fold(0.0, f64::max) >= 800.0, "{all:?}");
        }
    }
}

/// A pair with prefix caches; the calls each rank's cache saw are returned too.
fn start_prefix(configure: impl FnOnce(&mut FakePrefix, &mut FakePrefix)) -> (Pair, [Calls; 2]) {
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.replay, m1.replay) = (2, 2);
    let (mut p0, mut p1) = FakePrefix::pair(&m0, &m1);
    configure(&mut p0, &mut p1);
    let calls = [p0.calls.clone(), p1.calls.clone()];
    (start_with(hello(), hello(), m0, m1, p0, p1, cap(1)), calls)
}

fn calls(c: &Calls) -> Vec<Call> {
    c.lock().unwrap().clone()
}

/// The events of `r` with nothing cancelled and `cached` tokens restored.
fn expected_cached(r: &Request, cached: u32) -> Vec<Event> {
    let mut want = expected_events(r, false);
    let Some(Event::Done { cached_tokens, .. }) = want.last_mut() else {
        unreachable!()
    };
    *cached_tokens = cached;
    want
}

fn prefix_request(id: u64) -> Request {
    let prompt = (0..20).map(|i| (i * 7 + id as u32) % VOCAB).collect();
    greedy_request(id, prompt, 12, vec![])
}

/// Rank 0's plan travels in the request's admission: rank 1, whose own cache would plan differently, restores
/// rank 0's number. A hit's events equal a cold run's (the reference), prefill starts at `have` on both ranks, and
/// `Done` reports the restored tokens.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rank0_plan_reaches_rank1_and_a_hit_equals_a_cold_run() {
    let (pair, c) = start_prefix(|p0, p1| {
        p0.plan_tokens = Box::new(|_| 12);
        p1.plan_tokens = Box::new(|_| 3);
    });
    let r = prefix_request(1);
    let mut rx = pair.handle.submit(r.clone());
    assert_eq!(collect(&mut rx).await, expected_cached(&r, 12));
    let ctx = r.prompt[..19].to_vec();
    for (rank, log) in pair.logs.iter().enumerate() {
        let run = &runs(log)[0];
        assert_eq!(run.restored, ctx[..12], "rank {rank}");
        assert_eq!(
            run.prefill,
            ctx[12..],
            "rank {rank}: prefill starts at have"
        );
        assert_eq!(run.prompt(), r.prompt, "rank {rank}");
    }
    let restore = Call::Restore {
        id: 1,
        planned: 12,
        got: 12,
    };
    assert!(calls(&c[0]).contains(&restore));
    assert!(calls(&c[1]).contains(&restore));
    assert!(
        !calls(&c[1]).iter().any(|c| matches!(c, Call::Plan { .. })),
        "rank 1 never plans"
    );
    finish(pair);
}

/// A rank that loads fewer blocks than planned lowers the hit on both ranks: no desync, same output.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_vote_reduces_the_hit_to_the_smaller_load() {
    for slow_rank in [0, 1] {
        let (pair, c) = start_prefix(|p0, p1| {
            p0.plan_tokens = Box::new(|_| 15);
            let slow = if slow_rank == 0 { p0 } else { p1 };
            slow.loadable = Box::new(|_, _| 6);
        });
        let r = prefix_request(2);
        let mut rx = pair.handle.submit(r.clone());
        assert_eq!(
            collect(&mut rx).await,
            expected_cached(&r, 6),
            "{slow_rank}"
        );
        for (rank, log) in pair.logs.iter().enumerate() {
            let run = &runs(log)[0];
            assert_eq!(run.restored.len(), 6, "rank {rank}");
            assert_eq!(run.prefill, r.prompt[6..19], "rank {rank}");
            let ops = ops(&pair.ops[rank]);
            assert!(matches!(
                ops.as_slice(),
                [Op::Replay { run: 0 }, Op::Prefill { run: 0, .. }, ..]
            ));
            assert_eq!(
                ops.iter()
                    .filter(|op| matches!(op, Op::Replay { .. }))
                    .count(),
                1
            );
        }
        for (rank, c) in c.iter().enumerate() {
            let own = if rank == slow_rank { 6 } else { 15 };
            let got = calls(c);
            assert!(got.contains(&Call::Vote { own }), "rank {rank}: {got:?}");
            assert!(
                got.contains(&Call::Restore {
                    id: 2,
                    planned: 15,
                    got: 6
                }),
                "rank {rank}: {got:?}"
            );
        }
        finish(pair);
    }
}

/// A full-context hit replays local state on both ranks before decode, without appending any context.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_context_hit_replays_before_decode() {
    let rows = leo_obs::rows::capture();
    let id = 46_128;
    let (pair, c) = start_prefix(|p0, _| p0.plan_tokens = Box::new(|ctx| ctx.len() as u32));
    let req = greedy_request(id, vec![3; 17], 3, vec![]);
    let mut rx = enqueue(&pair.handle, &req).await;
    assert_eq!(collect(&mut rx).await, expected_cached(&req, 16));
    for ((log, ops_log), calls_log) in pair.logs.iter().zip(&pair.ops).zip(c) {
        let run = &runs(log)[0];
        assert_eq!(run.restored, req.prompt[..16]);
        assert!(run.prefill.is_empty());
        let ops = ops(ops_log);
        assert!(matches!(
            ops.as_slice(),
            [Op::Replay { run: 0 }, Op::Decode { run: 0 }, ..]
        ));
        assert!(ops[1..].iter().all(|op| matches!(op, Op::Decode { .. })));
        assert!(calls(&calls_log).contains(&Call::Restore {
            id,
            planned: 16,
            got: 16
        }));
    }
    finish(pair);

    let request_id = id.to_string();
    let requests: Vec<_> = rows
        .take_table("requests")
        .into_iter()
        .filter(|row| row["request_id"] == request_id)
        .collect();
    assert_eq!(requests.len(), 1);
    // The fake replays two rows, plus the last prompt token (the decode anchor).
    assert_eq!(requests[0]["computed_tokens"], 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_prefill_inserts_completed_slices_from_live_cache() {
    let (mut m0, m1) = FakeModel::pair();
    let (prefilling, busy) = mpsc::channel();
    let (release, gated) = mpsc::channel();
    m0.prefill_gate = Some(Box::new(move || {
        prefilling.send(()).unwrap();
        gated.recv_timeout(WAIT).unwrap();
    }));
    let (p0, p1) = FakePrefix::pair(&m0, &m1);
    let calls_by_rank = [p0.calls.clone(), p1.calls.clone()];
    let pair = start_with(hello(), hello(), m0, m1, p0, p1, cap(1));
    let req = greedy_request(43, vec![3; 33], 3, vec![]);
    let mut rx = pair.handle.submit(req.clone());
    busy.recv_timeout(WAIT).unwrap();
    pair.handle.cancel(req.id);
    release.send(()).unwrap();

    assert!(matches!(
        collect(&mut rx).await.as_slice(),
        [Event::Done {
            reason: FinishReason::Cancelled,
            completion_tokens: 0,
            ..
        }]
    ));
    let logs = pair.logs.clone();
    finish(pair);
    for (log, calls_log) in logs.iter().zip(calls_by_rank) {
        let run = &runs(log)[0];
        assert_eq!(run.prefill, req.prompt[..16]);
        assert!(run.decodes.is_empty());
        let recorded = calls(&calls_log);
        assert_eq!(
            recorded.last(),
            Some(&Call::Insert {
                id: req.id,
                ctx: req.prompt[..16].to_vec(),
                decodes: 0,
            })
        );
    }
}

/// A pair on a grid of 4 whose rank 0 plans `plan` tokens of a context of 22 or more (0 of a shorter one), of which
/// rank 1 loads at most `peer`. Hits from `origin_min` on count their chunks from the hit. With `gate`, rank 0's
/// first prefill call waits in it.
fn start_five_pieces(
    origin_min: Option<usize>,
    (plan, peer): (u32, usize),
    gate: Option<Box<dyn FnOnce() + Send>>,
    throttle: Option<u16>,
) -> (Pair, [Calls; 2]) {
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.replay, m1.replay) = (2, 2);
    (m0.origin_min, m1.origin_min) = (origin_min, origin_min);
    m0.prefill_gate = gate;
    let (mut p0, mut p1) = FakePrefix::pair(&m0, &m1);
    p0.plan_tokens = Box::new(move |ctx| if ctx.len() >= 22 { plan } else { 0 });
    p1.loadable = Box::new(move |_, planned| peer.min(planned as usize));
    let calls = [p0.calls.clone(), p1.calls.clone()];
    let pair = start_inbox(
        hello(),
        hello(),
        m0,
        m1,
        p0,
        p1,
        cap(2),
        Some(Box::new(move || throttle)),
        [None, None],
        [None, None],
    );
    (pair, calls)
}

/// The tokens of each prefill slice of run `run`.
fn slices(o: &Ops, run: usize) -> Vec<usize> {
    ops(o)
        .iter()
        .filter_map(|op| match *op {
            Op::Prefill { run: r, tokens } if r == run => Some(tokens),
            _ => None,
        })
        .collect()
}

/// A lone prefill with five grid pieces left after a hit off the grid runs in slices of 3 + 2 pieces on both ranks,
/// decided by the hit the ranks agreed on and not by rank 0's plan. A hit on the grid and a paced prefill keep
/// 4 + 1. The events are the reference's either way.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn five_pieces_after_an_off_grid_hit_run_as_three_and_two() {
    for (hit, throttle, want) in [
        ((6, 6), None, [10, 6]),
        ((15, 6), None, [10, 6]),
        ((6, 4), None, [16, 2]),
        ((4, 4), None, [16, 2]),
        ((6, 6), Some(100), [14, 2]),
    ] {
        let (pair, _) = start_five_pieces(None, hit, None, throttle);
        let r = greedy_request(1, (0..23).collect(), 3, vec![]);
        let mut rx = pair.handle.submit(r.clone());
        let cached = hit.1 as u32;
        assert_eq!(collect(&mut rx).await, expected_cached(&r, cached));
        let ops = pair.ops.clone();
        finish(pair);
        for (rank, o) in ops.iter().enumerate() {
            let label = format!("{hit:?}, {throttle:?}, rank {rank}");
            assert_eq!(slices(o, 0), want, "{label}");
        }
    }
}

/// Between the 3 + 2 slices: a request that arrives turns the rest into slices of one chunk, and a cancel ends the
/// prefill with the first slice's context inserted, on both ranks.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_or_a_cancel_between_the_three_and_two_slices() {
    for cancel in [false, true] {
        let (prefilling, busy) = mpsc::channel();
        let (release, gated) = mpsc::channel();
        let gate = Box::new(move || {
            prefilling.send(()).unwrap();
            gated.recv_timeout(WAIT).unwrap();
        });
        let (pair, c) = start_five_pieces(None, (6, 6), Some(gate), None);
        let first = greedy_request(1, (0..23).collect(), 3, vec![]);
        let second = greedy_request(2, (0..10).rev().collect(), 3, vec![]);
        let mut rx = pair.handle.submit(first.clone());
        busy.recv_timeout(WAIT).unwrap();
        let mut other = None;
        if cancel {
            pair.handle.cancel(1);
        } else {
            other = Some(pair.handle.submit(second.clone()));
        }
        release.send(()).unwrap();
        let got = collect(&mut rx).await;
        if let Some(rx) = &mut other {
            assert_eq!(got, expected_cached(&first, 6));
            assert_eq!(collect(rx).await, expected_cached(&second, 0));
        } else {
            assert!(
                matches!(
                    got[..],
                    [Event::Done {
                        reason: FinishReason::Cancelled,
                        completion_tokens: 0,
                        cached_tokens: 6,
                        ..
                    }]
                ),
                "{got:?}"
            );
        }
        let o = pair.ops.clone();
        finish(pair);
        assert_eq!(ops(&o[0]), ops(&o[1]));
        let (want, have) = if cancel {
            (vec![10], 16)
        } else {
            (vec![10, 4, 2], 22)
        };
        assert_eq!(slices(&o[0], 0), want);
        for (rank, c) in c.iter().enumerate() {
            let got = calls(c);
            assert!(
                got.iter()
                    .any(|c| matches!(c, Call::Insert { id: 1, ctx, .. }
                    if ctx[..] == first.prompt[..have])),
                "rank {rank}: {got:?}"
            );
        }
    }
}

/// A slice of run 0 counted from a hit of `origin`.
fn from_hit(tokens: usize, origin: usize) -> Op {
    Op::PrefillHit {
        run: 0,
        tokens,
        origin,
    }
}

/// The prefill calls of a lone request with a context of `ctx` tokens, the same on both ranks, and its events
/// checked against the reference.
async fn prefill_ops(
    origin_min: Option<usize>,
    hit: (u32, usize),
    ctx: u32,
    throttle: Option<u16>,
) -> Vec<Op> {
    let (pair, _) = start_five_pieces(origin_min, hit, None, throttle);
    let r = greedy_request(1, (0..=ctx).collect(), 3, vec![]);
    let mut rx = pair.handle.submit(r.clone());
    let cached = (hit.0 as usize).min(hit.1) as u32;
    assert_eq!(collect(&mut rx).await, expected_cached(&r, cached));
    let o = pair.ops.clone();
    finish(pair);
    let [a, b] = [&o[0], &o[1]].map(ops);
    assert_eq!(a, b);
    a.into_iter()
        .filter(|op| !matches!(op, Op::Decode { .. }))
        .collect()
}

/// A hit the model counts from runs in slices of four whole chunks past it on both ranks, its replay in the first
/// one, paced or not. The hit is the one the ranks agreed on, not rank 0's plan.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_deep_off_grid_hit_slices_from_the_hit() {
    for (hit, throttle) in [((6, 6), None), ((6, 6), Some(100)), ((15, 6), None)] {
        let got = prefill_ops(Some(6), hit, 29, throttle).await;
        let want = [from_hit(16, 6), from_hit(7, 6)];
        assert_eq!(got, want, "{hit:?}, {throttle:?}");
    }
    // A chunk and a token are enough, and the rule sees the context's exact length: one token less here and one more
    // below are cases of `other_hits_keep_the_grid`.
    let got = prefill_ops(Some(6), (18, 18), 23, None).await;
    assert_eq!(got, [from_hit(5, 18)]);
    let got = prefill_ops(Some(6), (6, 6), 22, None).await;
    assert_eq!(got, [from_hit(16, 6)]);
}

/// A hit the vote shrinks onto the grid or under the model's floor, one on the grid, one with less than a chunk after
/// it, a full one, a miss, and those whose one or five chunks would leave one without a partner make the calls of a
/// model that never counts from a hit. The last is cut 3 + 2.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn other_hits_keep_the_grid() {
    for (hit, ctx) in [
        ((6, 4), 22),
        ((15, 5), 22),
        ((8, 8), 22),
        ((19, 19), 22),
        ((22, 22), 22),
        ((0, 0), 22),
        ((18, 18), 22),
        ((6, 6), 23),
    ] {
        let got = prefill_ops(Some(6), hit, ctx, None).await;
        assert_eq!(got, prefill_ops(None, hit, ctx, None).await, "{hit:?}");
        let on_grid = |op: &Op| !matches!(op, Op::PrefillHit { .. });
        assert!(got.iter().all(on_grid), "{hit:?}: {got:?}");
        if ctx == 23 {
            let slice = |tokens| Op::Prefill { run: 0, tokens };
            assert_eq!(got, [Op::Replay { run: 0 }, slice(10), slice(7)]);
        }
    }
}

/// Between two slices counted from a hit: a request that arrives turns the rest into slices of one chunk, an urgent one
/// runs whole before the rest goes on alone, both still counted from the hit, and a cancel inserts the off-grid context
/// that the first slice left. Both ranks alike.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_or_a_cancel_between_slices_from_a_hit() {
    // the priority of the request that arrives (None: a cancel), and the first request's slices
    for (arrival, want) in [
        (Some(0), vec![16, 4, 3]),
        (Some(-1), vec![16, 7]),
        (None, vec![16]),
    ] {
        let (prefilling, busy) = mpsc::channel();
        let (release, gated) = mpsc::channel();
        let gate = Box::new(move || {
            prefilling.send(()).unwrap();
            gated.recv_timeout(WAIT).unwrap();
        });
        let (pair, c) = start_five_pieces(Some(6), (6, 6), Some(gate), None);
        let first = greedy_request(1, (0..30).collect(), 3, vec![]);
        let mut rx = pair.handle.submit(first.clone());
        busy.recv_timeout(WAIT).unwrap();
        let mut other = None;
        if let Some(priority) = arrival {
            let mut second = greedy_request(2, (0..10).rev().collect(), 3, vec![]);
            second.priority = priority;
            other = Some((pair.handle.submit(second.clone()), second));
        } else {
            pair.handle.cancel(1);
        }
        release.send(()).unwrap();
        let got = collect(&mut rx).await;
        if let Some((rx, second)) = &mut other {
            assert_eq!(got, expected_cached(&first, 6));
            assert_eq!(collect(rx).await, expected_cached(second, 0));
        }
        let o = pair.ops.clone();
        finish(pair);
        assert_eq!(ops(&o[0]), ops(&o[1]));
        let all = ops(&o[0]);
        let own: Vec<Op> = all
            .iter()
            .filter(|op| matches!(op, Op::PrefillHit { .. }))
            .cloned()
            .collect();
        let have = 6 + want.iter().sum::<usize>();
        let want: Vec<Op> = want.into_iter().map(|n| from_hit(n, 6)).collect();
        assert_eq!(own, want, "{arrival:?}");
        if arrival == Some(-1) {
            let last = all.iter().rposition(|op| op.run() == 1).unwrap();
            assert_eq!(all[last + 1], want[1], "{all:?}");
        }
        for (rank, c) in c.iter().enumerate() {
            let got = calls(c);
            assert!(
                got.iter()
                    .any(|c| matches!(c, Call::Insert { id: 1, ctx, .. }
                    if ctx[..] == first.prompt[..have])),
                "rank {rank}: {got:?}"
            );
        }
    }
}

/// Before every prefill slice both ranks tell the model the context after it (at most two chunks; None for the
/// last slice); an idle engine drops what a slice carried, and so does a sequence cancelled between its slices, also
/// in a tick whose work is another sequence's decode.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prefill_next_names_the_next_slice() {
    let is_drop = |c: &Carry| matches!(c, Carry::Drop { .. });
    // The log from the first slice on: drops before it are idle ticks before the request came.
    let from_first_slice = |log: &[Carry], rank: usize| -> Vec<Carry> {
        let at = log.iter().position(|c| !is_drop(c));
        let at = at.unwrap_or_else(|| panic!("rank {rank}: no slice: {log:?}"));
        log[at..].to_vec()
    };

    // 39 context tokens on a grid of 4, alone: slices of 16, 16 and 7; then the engine idles
    let (m0, m1) = FakeModel::pair();
    let carry = [m0.carry.clone(), m1.carry.clone()];
    let pair = start(hello(), hello(), m0, m1);
    let req = greedy_request(44, (0..40).map(|t| t % VOCAB).collect(), 2, vec![]);
    let mut rx = pair.handle.submit(req.clone());
    collect(&mut rx).await;
    finish(pair);
    let p = &req.prompt;
    let want = [
        Carry::Next(Some(p[16..24].to_vec())),
        Carry::Next(Some(p[32..39].to_vec())),
        Carry::Next(None),
    ];
    for (rank, log) in carry.iter().enumerate() {
        let log = from_first_slice(&log.lock().unwrap(), rank);
        assert_eq!(
            log[..want.len().min(log.len())],
            want,
            "rank {rank}: {log:?}"
        );
        let idle = &log[want.len()..];
        assert!(
            !idle.is_empty() && idle.iter().all(is_drop),
            "rank {rank}: no idle drop after the last slice: {log:?}"
        );
    }

    // cancelled after its first slice of two
    let (mut m0, m1) = FakeModel::pair();
    let carry = [m0.carry.clone(), m1.carry.clone()];
    let (prefilling, busy) = mpsc::channel();
    let (release, gated) = mpsc::channel();
    m0.prefill_gate = Some(Box::new(move || {
        prefilling.send(()).unwrap();
        gated.recv_timeout(WAIT).unwrap();
    }));
    let pair = start(hello(), hello(), m0, m1);
    let req = greedy_request(45, vec![3; 33], 3, vec![]);
    let mut rx = pair.handle.submit(req.clone());
    busy.recv_timeout(WAIT).unwrap();
    pair.handle.cancel(req.id);
    release.send(()).unwrap();
    collect(&mut rx).await;
    finish(pair);
    for (rank, log) in carry.iter().enumerate() {
        let log = from_first_slice(&log.lock().unwrap(), rank);
        assert_eq!(
            log[0],
            Carry::Next(Some(vec![3; 8])),
            "rank {rank}: {log:?}"
        );
        assert!(
            log.len() > 1 && log[1..].iter().all(is_drop),
            "rank {rank}: {log:?}"
        );
    }

    // cancelled between its slices while another sequence decodes: the cancelling tick is not idle, and the drop
    // comes before that sequence's later decodes
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.prefill_delay, m1.prefill_delay) = (Duration::from_millis(10), Duration::from_millis(10));
    let carry = [m0.carry.clone(), m1.carry.clone()];
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, cap(2));
    let mut decoding = pair.handle.submit(long_request(46));
    wait_for_op(&pair.ops[0], "a decode", |o| {
        matches!(o, Op::Decode { run: 0 })
    })
    .await;
    let mut prefilling = pair
        .handle
        .submit(greedy_request(47, vec![3; 201], 3, vec![]));
    wait_for_prefill(&pair.ops[0], 1).await;
    pair.handle.cancel(47);
    assert!(matches!(
        collect(&mut prefilling).await.as_slice(),
        [Event::Done {
            reason: FinishReason::Cancelled,
            ..
        }]
    ));
    // the other sequence decodes on after the cancel tick: three more ops on rank 0 (its decodes, the cancelled one
    // being gone), then rank 1 at the same point (both ranks run the same ticks)
    let after = ops(&pair.ops[0]).len() + 3;
    for o in &pair.ops {
        let deadline = Instant::now() + WAIT;
        while ops(o).len() < after {
            assert!(Instant::now() < deadline, "no decode after the cancel");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }
    pair.handle.cancel(46);
    collect(&mut decoding).await;
    let o = pair.ops.clone();
    finish(pair);
    for (rank, log) in carry.iter().enumerate() {
        let (log, ops) = (log.lock().unwrap().clone(), ops(&o[rank]));
        let sliced = ops
            .iter()
            .rposition(|o| matches!(o, Op::Prefill { run: 1, .. }))
            .unwrap();
        assert!(
            ops[sliced + 1..].iter().all(|o| o.run() == 0),
            "rank {rank}: the cancelled sequence ran on: {ops:?}"
        );
        assert!(
            log.iter().any(|c| matches!(c, &Carry::Drop { ops: n }
                if n > sliced && ops[n..].iter().any(|o| matches!(o, Op::Decode { run: 0 })))),
            "rank {rank}: no drop at the cancel: {log:?} {ops:?}"
        );
    }
}

/// Every tick names the at most two text requests next in line, on both ranks alike: queued ones in order and running
/// ones before their first slice, each with the tokens its first two chunks read (cold: from the start; after a planned
/// hit: from the lookback before it) in the first tick that names it, one new request a tick. A request on an idle
/// server, an image request and a queued one without a plan are never named, and one that starts or is cancelled is
/// named no longer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ticks_name_the_next_requests_in_line() {
    const HIT: u32 = 9; // the first token of a prompt with 12 planned tokens
    // Rank 0's prefill calls each wait for a `release`, until it is dropped.
    let start = |max: usize| {
        let (prefilling, slice) = mpsc::channel();
        let (release, gated) = mpsc::channel::<()>();
        let (mut m0, mut m1) = FakeModel::pair();
        for m in [&mut m0, &mut m1] {
            m.image_token = Some(vision::IMAGE);
            (m.replay, m.image_lookback) = (2, Some(3));
        }
        m0.prefill_gate_each = Some(Box::new(move || {
            let _ = prefilling.send(());
            let _ = gated.recv_timeout(WAIT);
        }));
        let ahead = [m0.ahead.clone(), m1.ahead.clone()];
        let (mut p0, p1) = FakePrefix::pair(&m0, &m1);
        p0.plan_tokens = Box::new(|ctx| if ctx[0] == HIT { 12 } else { 0 });
        let pair = start_with(hello(), hello(), m0, m1, p0, p1, cap(max));
        (pair, slice, release, ahead)
    };
    let next_slice = |slice: &mpsc::Receiver<()>| slice.recv_timeout(WAIT).unwrap();
    let prompt = |first: u32, n: u32| -> Vec<u32> { (0..n).map(|i| (first + i) % 31).collect() };
    let text = |id: u64, first: u32, n: u32| greedy_request(id, prompt(first, n), 3, vec![]);
    let named = |id: u64, tokens: Vec<u32>| Ahead { id, tokens };
    let again = |id: u64| named(id, vec![]);
    // Both ranks' lines, without repeats.
    let lines = |ahead: &[fake::AheadLog; 2]| {
        let [a, b] = ahead.each_ref().map(|l| l.lock().unwrap().clone());
        assert_eq!(a, b, "the ranks' lines differ");
        let mut lines = a;
        lines.dedup();
        lines
    };

    // One place: 40 context tokens in three slices, and the others queued behind them.
    let (pair, slice, release, ahead) = start(1);
    let mut events = vec![pair.handle.submit(text(1, 0, 41))];
    next_slice(&slice);
    events.push(pair.handle.submit(text(2, 2, 9))); // no plan before its admission
    let image = fake::queued(vision::submit(
        &pair.handle,
        vision::request(3),
        vision::projected(1, &[(0, 1, 1)], 0),
    ));
    let waiting = [
        text(4, 4, 20),
        text(5, HIT, 20),
        text(6, 6, 7),
        text(7, 7, 6),
    ];
    let queued = waiting.each_ref().map(|r| enqueue(&pair.handle, r));
    release.send(()).unwrap();
    next_slice(&slice);
    release.send(()).unwrap();
    next_slice(&slice);
    pair.handle.cancel(4);
    drop(release);
    events.push(image.await.events.unwrap());
    for rx in queued {
        events.push(rx.await);
    }
    for rx in &mut events {
        assert!(matches!(collect(rx).await.last(), Some(Event::Done { .. })));
    }
    finish(pair);
    let hit = named(5, prompt(HIT, 20)[9..19].to_vec());
    assert_eq!(
        lines(&ahead),
        [
            vec![],
            vec![named(4, prompt(4, 8))],
            vec![again(4), hit],
            vec![again(5), named(6, prompt(6, 6))],
            vec![again(5), again(6)], // also while 5 restores its hit
            vec![again(6), named(7, prompt(7, 5))],
            vec![again(6), again(7)],
            vec![again(7)],
            vec![],
        ]
    );

    // Two places: the second request runs, but its first slice waits behind the first one's.
    let (pair, slice, release, ahead) = start(2);
    let mut first = pair.handle.submit(text(1, 0, 41));
    next_slice(&slice);
    let mut second = pair.handle.submit(text(2, 2, 9));
    release.send(()).unwrap();
    next_slice(&slice);
    release.send(()).unwrap();
    next_slice(&slice);
    pair.handle.cancel(2);
    drop(release);
    collect(&mut first).await;
    collect(&mut second).await;
    finish(pair);
    let got = lines(&ahead);
    assert_eq!(
        got,
        [vec![], vec![named(2, prompt(2, 8))], vec![again(2)], vec![]]
    );
}
/// A planned 0 never votes, and prefills everything.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_plan_of_zero_never_votes() {
    let (pair, c) = start_prefix(|_, _| {});
    let r = prefix_request(3);
    let mut rx = pair.handle.submit(r.clone());
    assert_eq!(collect(&mut rx).await, expected_cached(&r, 0));
    for (rank, log) in pair.logs.iter().enumerate() {
        let run = &runs(log)[0];
        assert!(run.restored.is_empty(), "rank {rank}");
        assert_eq!(run.prefill, r.prompt[..19], "rank {rank}");
    }
    for c in &c {
        assert!(!calls(c).iter().any(|c| matches!(c, Call::Vote { .. })));
        assert!(calls(c).contains(&Call::Restore {
            id: 3,
            planned: 0,
            got: 0
        }));
    }
    finish(pair);
}

/// `insert` runs once per started request, after its last token and with its context, also when it was
/// cancelled; a request cancelled while queued touches the cache not at all.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn insert_runs_once_per_started_request_after_its_last_token() {
    let (pair, c) = start_prefix(|p0, _| p0.plan_tokens = Box::new(|ctx| ctx.len() as u32 / 2));
    let long = long_request(1);
    let mut rx1 = pair.handle.submit(long.clone());
    let mut rx2 = pair.handle.submit(prefix_request(2));
    pair.handle.cancel(2);
    let mut tokens = 0;
    while tokens < 3 {
        match next(&mut rx1).await {
            Some(Event::Token { .. }) => tokens += 1,
            other => panic!("{other:?}"),
        }
    }
    pair.handle.cancel(1);
    let ev1 = collect(&mut rx1).await;
    assert!(matches!(
        ev1.last(),
        Some(Event::Done {
            id: 1,
            reason: FinishReason::Cancelled,
            cached_tokens: 2,
            ..
        })
    ));
    let ev2 = collect(&mut rx2).await;
    assert!(matches!(
        ev2[..],
        [Event::Done {
            id: 2,
            reason: FinishReason::Cancelled,
            completion_tokens: 0,
            cached_tokens: 0,
            ..
        }]
    ));
    // A third request ends normally; rank 0's insert is recorded before its Done.
    let r3 = prefix_request(3);
    let mut rx3 = pair.handle.submit(r3.clone());
    assert_eq!(collect(&mut rx3).await, expected_cached(&r3, 9));
    assert!(
        calls(&c[0])
            .iter()
            .any(|c| matches!(c, Call::Insert { id: 3, .. }))
    );
    let logs = pair.logs.clone();
    finish(pair);
    for (rank, c) in c.iter().enumerate() {
        let got = calls(c);
        assert!(
            got.iter().all(|c| match c {
                Call::Plan { .. } => rank == 0,
                Call::Vote { .. } => true,
                Call::Restore { id, .. } | Call::Insert { id, .. } => *id != 2,
                Call::PlanImages { .. }
                | Call::RestoreImages { .. }
                | Call::InsertImages { .. } => {
                    false
                }
            }),
            "rank {rank}: {got:?}"
        );
        let inserts: Vec<_> = got
            .iter()
            .filter_map(|c| match c {
                Call::Insert { id, ctx, decodes } => Some((*id, ctx.clone(), *decodes)),
                _ => None,
            })
            .collect();
        let cache_runs = runs(&logs[rank]);
        assert_eq!(inserts.len(), 2, "rank {rank}: {got:?}");
        assert_eq!(inserts[0].0, 1);
        assert_eq!(inserts[0].1, long.prompt[..4]);
        assert!(inserts[0].2 >= 3, "after the last token: {inserts:?}");
        assert_eq!(inserts[0].2, cache_runs[0].cache.len(), "committed steps");
        let reported = 3 + ev1.len() - 1;
        assert_eq!(inserts[0].2, reported + 1, "the step built ahead");
        assert_eq!(inserts[1].0, 3);
        assert_eq!(inserts[1].1, r3.prompt[..19]);
        assert_eq!(inserts[1].2, 12, "all tokens decoded before the insert");
        // Insert is the request's last call.
        for id in [1, 3] {
            let last = got
                .iter()
                .rev()
                .find(|c| match c {
                    Call::Restore { id: i, .. } | Call::Insert { id: i, .. } => *i == id,
                    _ => false,
                })
                .unwrap();
            assert!(matches!(last, Call::Insert { .. }), "rank {rank}: {got:?}");
        }
    }
}

/// A plan beyond the context is a bug in rank 0: fatal, the request ends with an error.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_plan_longer_than_the_context_is_fatal() {
    let (pair, _) = start_prefix(|p0, _| p0.plan_tokens = Box::new(|ctx| ctx.len() as u32 + 1));
    let mut rx = pair.handle.submit(prefix_request(4));
    let ev = collect(&mut rx).await;
    assert!(matches!(ev[..], [Event::Error { id: 4, .. }]), "{ev:?}");
    assert!(result(&pair.leader, "rank 0").is_err());
}

/// Gate the first solo slice so later arrivals and a disconnect are visible together at the next tick.
#[tokio::test]
async fn batched_prefill_preserves_tails_prefix_bookkeeping_and_spec_joins() {
    for (from, watts, batch) in [(2, None, true), (3, None, false), (2, Some(90), false)] {
        let (mut m0, mut m1) = spec_pair(8);
        (m0.max_prefill_batch, m1.max_prefill_batch) = (8, 8);
        (m0.chunk, m1.chunk) = (8, 8);
        let pacing = m0.pacing.clone();
        let (started, start) = mpsc::channel();
        let (release, proceed) = mpsc::channel();
        m0.prefill_gate = Some(Box::new(move || {
            started.send(()).unwrap();
            proceed.recv_timeout(WAIT).unwrap();
        }));
        let (mut p0, p1) = FakePrefix::pair(&m0, &m1);
        p0.plan_tokens = Box::new(|ctx| u32::from(ctx.first() == Some(&7)));
        let prefix = [p0.calls.clone(), p1.calls.clone()];
        let pair = start_inbox(
            hello(),
            hello(),
            m0,
            m1,
            p0,
            p1,
            Admission {
                prefill_batch: Some((from, 4)),
                ..spec_batched(6, 2)
            },
            Some(Box::new(move || watts)),
            [None, None],
            [None, None],
        );
        let reqs = [
            greedy_request(1, vec![1; 34], 12, vec![]),
            greedy_request(2, vec![7; 3], 12, vec![]), // Plan 1: never joins.
            greedy_request(3, vec![3; 3], 12, vec![]),
            greedy_request(4, vec![4; 3], 12, vec![]), // Does not fit after 1 and 3.
            greedy_request(5, vec![5; 2], 12, vec![]),
        ];
        let mut rx = vec![pair.handle.submit(reqs[0].clone())];
        start.recv_timeout(WAIT).unwrap();
        drop(
            pair.handle
                .submit(greedy_request(6, vec![6; 2], 12, vec![])),
        );
        rx.extend(reqs[1..].iter().map(|r| pair.handle.submit(r.clone())));
        release.send(()).unwrap();

        for (r, rx) in reqs.iter().zip(&mut rx) {
            let mut want = expected_events(r, true);
            if r.id == 2
                && let Some(Event::Done { cached_tokens, .. }) = want.last_mut()
            {
                *cached_tokens = 1;
            }
            assert_eq!(collect(rx).await, want);
        }
        let [o0, o1] = pair.ops.clone();
        let [l0, l1] = pair.logs.clone();
        finish(pair);
        assert_eq!(runs(&l0), runs(&l1));
        let all = ops(&o0);
        assert_eq!(ops(&o1), all);
        let passes: Vec<_> = all
            .iter()
            .filter_map(|op| match op {
                Op::PrefillBatch { runs, tokens } => Some((runs, tokens)),
                _ => None,
            })
            .collect();
        if batch {
            // First pass picks 1 and 3; 2 restores alone; then 4 and 5 share the next pass.
            assert_eq!(
                passes,
                [(&vec![0, 1], &vec![1, 2]), (&vec![3, 4], &vec![2, 1])]
            );
            assert_eq!(
                first_decode(&all, 0),
                Some(&Op::SpecBatch { runs: vec![0, 1] })
            );
        } else {
            assert!(passes.is_empty(), "{all:?}");
        }
        for c in &prefix {
            let c = calls(c);
            for r in &reqs {
                let planned = u32::from(r.id == 2);
                assert!(c.contains(&Call::Restore {
                    id: r.id,
                    planned,
                    got: planned as usize
                }));
                assert!(
                    c.iter()
                        .any(|call| matches!(call, Call::Insert { id, ctx, .. }
                    if *id == r.id && ctx == &r.prompt[..r.prompt.len() - 1]))
                );
            }
            assert_eq!(
                c.iter()
                    .filter(|call| matches!(call, Call::Vote { .. }))
                    .count(),
                1
            );
            assert!(
                !c.iter()
                    .any(|call| matches!(call, Call::Restore { id: 6, .. }))
            );
        }
        if watts.is_some() {
            assert!(pacing.lock().unwrap().contains(&Pacing::Pace(Some(90))));
        }
    }
}

#[test]
fn rank1_checks_batched_prefill_before_running_it() {
    for (ids, sizes, planned, watts, want) in [
        (vec![5], [1, 1], 0, None, "allowed 2..=8"),
        (vec![5, 5], [1, 1], 0, None, "twice in a batched prefill"),
        (vec![5, 6], [1, 1], 1, None, "without a prefix plan"),
        (vec![5, 6], [4, 1], 0, None, "grid-aligned tail"),
        (vec![5, 6], [3, 2], 0, None, "exceeds the chunk row limit"),
        (vec![5, 6], [1, 1], 0, Some(90), "under throttle"),
    ] {
        let mut raw = Raw::new(false);
        let admit = sizes
            .into_iter()
            .enumerate()
            .map(|(i, rows)| Admit {
                image_bytes: None,
                images: None,
                request: greedy_request(5 + i as u64, vec![3; rows + 1], 2, vec![]),
                plan: PrefixPlan {
                    tokens: if i == 0 { planned } else { 0 },
                },
                throttle: Throttle::default(),
            })
            .collect();
        raw.conn
            .send(&Control::Tick(Tick {
                t: 1,
                digest: dig(0, &[]),
                admit,
                cancel: vec![],
                work: Work::PrefillBatch { ids },
                gap_us: 0,
                throttle: Throttle { watts },
                cache_limit: 0,
                ahead: vec![],
            }))
            .unwrap();
        let e = result(&raw.rx, "rank 1").expect_err(want);
        let msg = format!("{e:#}");
        assert!(msg.contains("desync") && msg.contains(want), "{msg}");
        assert!(runs(&raw.log).is_empty());
    }
    let mut raw = Raw::new(false);
    raw.tick(
        dig(0, &[]),
        vec![greedy_request(5, vec![1; 2], 2, vec![])],
        vec![],
        prefill(5, 1),
    );
    raw.tick(
        dig(1, &[(5, PhaseCode::Start, 1, 1, &[])]),
        vec![greedy_request(6, vec![2; 2], 2, vec![])],
        vec![],
        Work::PrefillBatch { ids: vec![5, 6] },
    );
    let e = result(&raw.rx, "rank 1").expect_err("batch member already at Start");
    assert!(format!("{e:#}").contains("in phase Start"), "{e:#}");
}

#[tokio::test]
async fn admission_reserves_memory_for_the_batch_transient() {
    // After the first short prefill, its sequence still reserves 15 bytes. Joining both arrivals needs 40 bytes
    // of KV and a 20-byte (4-row) transient. The single-prefill rule would take both with only 15 transient bytes.
    for (available, expect_batch) in [(72, false), (75, true)] {
        let (mut m0, mut m1) = FakeModel::pair();
        (m0.max_prefill_batch, m1.max_prefill_batch) = (8, 8);
        let (started, start) = mpsc::channel();
        let (release, proceed) = mpsc::channel();
        m0.prefill_gate = Some(Box::new(move || {
            started.send(()).unwrap();
            proceed.recv_timeout(WAIT).unwrap();
        }));
        let ledger = Ledger {
            guard: MemoryGuard {
                available,
                steady: 0,
                fixed: 0,
                floor: 0,
                per_token: 10,
                calibration: None,
                cache: 0,
                prefix_free: 0,
            },
            kv_per_token: 5,
            context_tokens: 100,
        };
        let pair = start_with(
            hello(),
            hello(),
            m0,
            m1,
            NoCache,
            NoCache,
            Admission {
                memory: ledger,
                prefill_batch: Some((2, 4)),
                ..cap(3)
            },
        );
        let first = greedy_request(1, vec![1; 2], 1, vec![]);
        let mut first_rx = pair.handle.submit(first.clone());
        start.recv_timeout(WAIT).unwrap();
        let second = greedy_request(2, vec![2; 3], 1, vec![]);
        let third = greedy_request(3, vec![3; 3], 1, vec![]);
        let mut second_rx = pair.handle.submit(second.clone());
        let mut third_rx = pair.handle.submit(third.clone());
        release.send(()).unwrap();
        for (r, rx) in [
            (&first, &mut first_rx),
            (&second, &mut second_rx),
            (&third, &mut third_rx),
        ] {
            assert_eq!(collect(rx).await, expected_events(r, false));
        }
        let o = pair.ops.clone();
        finish(pair);
        let all = ops(&o[0]);
        assert_eq!(ops(&o[1]), all);
        assert_eq!(
            all.iter().any(|op| matches!(op, Op::PrefillBatch { .. })),
            expect_batch,
            "{all:?}"
        );
    }
}

/// Element `k − 1`: the cycles of `emitted` (tokens per cycle) that accepted draft `k`.
fn by_depth(emitted: impl IntoIterator<Item = usize>) -> Vec<u32> {
    let mut out = vec![];
    for n in emitted {
        let m = n - 1;
        if out.len() < m {
            out.resize(m, 0);
        }
        for d in &mut out[..m] {
            *d += 1;
        }
    }
    out
}

type BlockWant = (u32, u32, u32, Option<u32>, Option<u32>, Vec<u32>, u32);

/// Expected `decode_blocks` of a request reporting `tokens` tokens after a prompt of `prompt`, in `cycles` (spec;
/// tokens emitted per cycle, the last one cut) or plainly (`None`): per block (ctx_start, ctx_end, tokens,
/// cycles, accepted, accepted_by_depth, cut_cycles).
fn expected_blocks(prompt: u32, tokens: u32, cycles: Option<&[usize]>) -> Vec<BlockWant> {
    let block = leo_engine::BLOCK_TOKENS;
    let mut out: Vec<BlockWant> = (0..tokens.div_ceil(block))
        .map(|b| {
            let (s, e) = (b * block, ((b + 1) * block).min(tokens));
            let spec = cycles.map(|_| 0);
            (prompt + s, prompt + e, e - s, spec, spec, vec![], 0)
        })
        .collect();
    if let Some(cycles) = cycles {
        let mut per_block: Vec<Vec<usize>> = vec![vec![]; out.len()];
        let mut end = 0;
        for (i, &n) in cycles.iter().enumerate() {
            end += n as u32;
            // A cycle counts in the block holding its last token.
            let b = ((end - 1) / block) as usize;
            if i + 1 == cycles.len() {
                out[b].6 += 1;
            } else {
                per_block[b].push(n);
            }
        }
        for (o, ns) in out.iter_mut().zip(per_block) {
            o.3 = Some(ns.len() as u32);
            o.4 = Some(ns.iter().map(|&n| n as u32 - 1).sum::<u32>());
            o.5 = by_depth(ns);
        }
    }
    out
}

/// Rank 0 writes one `decode_blocks` row per 128 reported tokens plus the final partial block, with the
/// DSpark cycle counts of a speculative decode (each cycle in the block of its last token, the cut last cycle in
/// `cut_cycles` only), and fills its part of the request's row (totals, timings, concurrency); also while another
/// request runs interleaved (the rows are per request). A request without a context writes no rows, and rank 1
/// none at all.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rank0_writes_decode_blocks_and_cycle_counts() {
    let cap_rows = leo_obs::rows::capture();
    static SPANS: std::sync::Mutex<SpanLog> = std::sync::Mutex::new(vec![]);
    tracing::subscriber::set_global_default(Spans(&SPANS)).expect("the only global subscriber");
    for spec in [false, true] {
        let (mut m0, mut m1) = FakeModel::pair();
        (m0.spec, m1.spec) = (spec, spec);
        let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, cap(2));
        let id = 46_000 + u64::from(spec);
        let mut r = greedy_request(id, vec![5, 9, 2], 300, vec![]);
        r.params.ignore_eos = true;
        // A bare request running beside it.
        let bare = Request {
            id: id + 10,
            prompt: vec![7, 7],
            ..r.clone()
        };
        let mut rb = pair.handle.submit(bare.clone());
        let rx = enqueue(&pair.handle, &r);
        assert_eq!(collect(&mut rx.await).await, expected_events(&r, spec));
        assert_eq!(collect(&mut rb).await, expected_events(&bare, spec));
        // Rows are pushed once the engine has let go of the request.
        let o = pair.ops.clone();
        finish(pair);
        assert!(returns(&ops(&o[0])) > 0, "not interleaved");

        let all = cap_rows.take();
        let rows = |table: &str, id: u64| -> Vec<serde_json::Value> {
            let key = id.to_string();
            all.iter()
                .filter(|c| c.table == table && c.row["request_id"] == key.as_str())
                .map(|c| c.row.clone())
                .collect()
        };
        let mut blocks = rows("decode_blocks", id);
        blocks.sort_by_key(|b| b["block"].as_u64());
        let cycles: Vec<usize> = spec_reference(&r.prompt, &r.params)
            .iter()
            .map(|c| c.1)
            .collect();
        // The prompt is chosen so a cycle straddles a block edge (it counts in the later block).
        let ends: Vec<usize> = cycles
            .iter()
            .scan(0, |e, n| {
                *e += n;
                Some(*e)
            })
            .collect();
        let block = leo_engine::BLOCK_TOKENS as usize;
        assert!(
            ends.windows(2)
                .any(|w| w[0] / block != w[1] / block && w[1] % block != 0),
            "no cycle straddles a block edge"
        );
        let want = expected_blocks(3, 300, spec.then_some(cycles.as_slice()));
        let got: Vec<BlockWant> = blocks
            .iter()
            .map(|b| {
                let u = |k: &str| b[k].as_u64().map(|v| v as u32);
                (
                    u("ctx_start").unwrap(),
                    u("ctx_end").unwrap(),
                    u("tokens").unwrap(),
                    u("cycles"),
                    u("accepted"),
                    serde_json::from_value(b["accepted_by_depth"].clone()).unwrap(),
                    u("cut_cycles").unwrap(),
                )
            })
            .collect();
        assert_eq!(got, want, "spec {spec}");
        for (i, b) in blocks.iter().enumerate() {
            assert_eq!(b["block"], i as u64);
            assert_eq!(b["sampled"], false);
            assert!(b["wall_ms"].as_f64().unwrap() >= 0.0);
        }

        let req = rows("requests", id);
        assert_eq!(req.len(), 1, "spec {spec}");
        let req = &req[0];
        assert_eq!(req["computed_tokens"], 3);
        assert_eq!(req["concurrency"], 2, "joined the bare request");
        assert!(req["first_step_ms"].as_f64().is_some());
        assert!(req["prefill_ms"].as_f64().unwrap() >= 0.0);
        assert!(req["queue_ms"].as_f64().unwrap() >= 0.0);
        if spec {
            assert!(cycles.len() > 2);
            let complete = &cycles[..cycles.len() - 1];
            let accepted: usize = complete.iter().map(|n| n - 1).sum();
            assert_eq!(req["cycles"], complete.len());
            assert_eq!(req["accepted"], accepted);
            let mean = req["mean_per_cycle"].as_f64().unwrap();
            assert!((mean - (accepted as f64 / complete.len() as f64 + 1.0)).abs() < 1e-9);
            let depth: Vec<u32> = serde_json::from_value(req["accepted_by_depth"].clone()).unwrap();
            assert_eq!(depth, by_depth(complete.iter().copied()));
            // The `decode` span carries the same totals, recorded once at its end.
            let spans = SPANS.lock().unwrap();
            let field = |s: &(&'static str, Vec<(&'static str, String)>), k: &str| {
                s.1.iter().find(|f| f.0 == k).map(|f| f.1.clone())
            };
            let decode: Vec<_> = spans
                .iter()
                .filter(|s| s.0 == "decode" && field(s, "cycles").is_some())
                .collect();
            assert_eq!(decode.len(), 1, "{decode:?}");
            let d = decode[0];
            assert_eq!(field(d, "tokens").as_deref(), Some("300"));
            assert_eq!(field(d, "cycles"), Some(complete.len().to_string()));
            assert_eq!(field(d, "accepted"), Some(accepted.to_string()));
            assert_eq!(field(d, "cut_cycles").as_deref(), Some("1"));
            // A recorded &str is seen through its Debug form.
            let want = format!("{:?}", by_depth(complete.iter().copied()));
            assert_eq!(field(d, "accepted_by_depth"), Some(format!("{want:?}")));
            assert!(field(d, "decode_ms").is_some() && field(d, "mean_per_cycle").is_some());
        } else {
            assert!(req["cycles"].is_null() && req["mean_per_cycle"].is_null());
        }
        assert!(rows("decode_blocks", id + 10).is_empty());
        assert!(rows("requests", id + 10).is_empty());
    }
}

type SpanLog = Vec<(&'static str, Vec<(&'static str, String)>)>;

/// A subscriber that records each span's name and its fields (given and recorded, through their Debug form; span
/// ids are 1-based indices). The binary's global default: a scoped one races the other tests' callsite interest.
struct Spans(&'static std::sync::Mutex<SpanLog>);

struct Fields<'a>(&'a mut Vec<(&'static str, String)>);

impl tracing::field::Visit for Fields<'_> {
    fn record_debug(&mut self, f: &tracing::field::Field, v: &dyn std::fmt::Debug) {
        self.0.push((f.name(), format!("{v:?}")));
    }
}

impl tracing::Subscriber for Spans {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, a: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        let mut fields = vec![];
        a.record(&mut Fields(&mut fields));
        let mut s = self.0.lock().unwrap();
        s.push((a.metadata().name(), fields));
        tracing::span::Id::from_u64(s.len() as u64)
    }
    fn record(&self, id: &tracing::span::Id, v: &tracing::span::Record<'_>) {
        let mut s = self.0.lock().unwrap();
        v.record(&mut Fields(&mut s[id.into_u64() as usize - 1].1));
    }
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// Throttled requests (a GPU power target of 100 W from rank 0's throttle source; rank 1's GPU draws 10 W)
/// report the unthrottled events, plain and speculative, greedy and sampled, one at a time and interleaved, and a
/// cancel mid-request leaves both ranks with the same runs. A first request runs 1.5 s, so the controller has whole
/// power windows to measure. Both ranks make the same pacing calls: each prefill slice under `set_pace(100)`, then
/// `set_pace(None)`; with rank 0 over target (300 W) rests before ticks, each right after a `sync`, none above
/// `MAX_DECODE_GAP`; under target (40 W) none and no sync. Unthrottled, the model gets `set_pace(None)` only.
async fn throttled_requests_decode_alike(spec: bool, level: Option<u16>, own: f64) {
    let mut greedy = greedy_request(1, vec![2, 7, 1], 40, vec![]);
    greedy.params.ignore_eos = true;
    let mut sampled = greedy_request(2, vec![4, 4, 4], 30, vec![]);
    (sampled.params.temperature, sampled.params.ignore_eos) = (0.8, true);
    let eos = greedy_request(3, eos_prompt(4, 0.0), 1000, vec![]);
    let reqs = [greedy, sampled, eos];

    let (mut m0, mut m1) = FakeModel::pair();
    (m0.spec, m1.spec) = (spec, spec);
    let pacing = [m0.pacing.clone(), m1.pacing.clone()];
    let source: ThrottleSource = Box::new(move || level);
    // Cumulative energy over the whole 1 s windows elapsed, at a constant draw.
    let draw = |w: f64| -> PowerSource {
        let t0 = Instant::now();
        Box::new(move || {
            let secs = t0.elapsed().as_secs_f64().floor();
            Some(Energy {
                joules: w * secs,
                secs,
            })
        })
    };
    let power = [Some(draw(own)), Some(draw(10.0))];
    let pair = start_inbox(
        hello(),
        hello(),
        m0,
        m1,
        NoCache,
        NoCache,
        cap(3),
        Some(source),
        power,
        [None, None],
    );
    let level = (level, own);
    // The warm-up: a long request cancelled after 1.5 s.
    let mut rx = pair.handle.submit(long_request(98));
    let t0 = Instant::now();
    while let Some(ev) = next(&mut rx).await {
        if matches!(ev, Event::Token { .. }) && t0.elapsed() > Duration::from_millis(1500) {
            pair.handle.cancel(98);
        }
    }
    let mark = pacing[0].lock().unwrap().len();
    for concurrent in [false, true] {
        let mut rxs = vec![];
        for r in &reqs {
            let mut rx = pair.handle.submit(r.clone());
            if !concurrent {
                rx = unbounded_closed(collect(&mut rx).await);
            }
            rxs.push(rx);
        }
        for (r, rx) in reqs.iter().zip(&mut rxs) {
            let want = expected_events(r, spec);
            assert_eq!(
                collect(rx).await,
                want,
                "request {}, spec {spec}, {level:?}",
                r.id
            );
        }
    }
    // A cancel mid-request.
    let mut rx = pair.handle.submit(long_request(4));
    let (mut tokens, mut end) = (0, vec![]);
    while let Some(ev) = next(&mut rx).await {
        if matches!(ev, Event::Token { .. }) {
            tokens += 1;
            if tokens == 15 {
                pair.handle.cancel(4);
            }
        } else {
            end.push(ev);
        }
    }
    assert!(
        matches!(
            end[..],
            [Event::Done {
                reason: FinishReason::Cancelled,
                ..
            }]
        ),
        "{end:?}"
    );
    let logs = pair.logs.clone();
    finish(pair);
    assert_eq!(
        runs(&logs[0]),
        runs(&logs[1]),
        "spec {spec}, {level:?}: runs differ"
    );
    let p0 = pacing[0].lock().unwrap().clone();
    let p1 = pacing[1].lock().unwrap().clone();
    assert_eq!(
        p0, p1,
        "spec {spec}, {level:?}: the ranks paced differently"
    );
    for (j, p) in p0.iter().enumerate() {
        match p {
            Pacing::Pace(Some(w)) => {
                assert_eq!(Some(*w), level.0, "{p0:?}");
                assert_eq!(p0.get(j + 1), Some(&Pacing::Pace(None)), "{p0:?}");
            }
            Pacing::Pace(None) => {}
            Pacing::Sync => assert_eq!(
                p0.get(j + 1).map(|p| matches!(p, Pacing::Rest(_))),
                Some(true)
            ),
            Pacing::Rest(gap) => {
                assert_eq!(p0[j - 1], Pacing::Sync, "rest unsynced");
                assert!(!gap.is_zero() && *gap <= MAX_DECODE_GAP, "{gap:?}");
            }
        }
    }
    let paces = p0.iter().filter(|p| matches!(p, Pacing::Pace(_))).count();
    assert!(paces >= 2 * reqs.len(), "a pace per prefill slice: {p0:?}");
    let rests = p0[mark..]
        .iter()
        .filter(|p| matches!(p, Pacing::Rest(_)))
        .count();
    if level.0.is_some() && level.1 > 100.0 {
        assert!(rests > 20, "spec {spec}, {level:?}: {rests} rests");
    } else {
        assert_eq!(rests, 0, "spec {spec}, {level:?}: rests");
        assert!(!p0.contains(&Pacing::Sync));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn throttled_requests_plain_off() {
    throttled_requests_decode_alike(false, None, 300.0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn throttled_requests_plain_over_budget() {
    throttled_requests_decode_alike(false, Some(100), 300.0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn throttled_requests_plain_under_budget() {
    throttled_requests_decode_alike(false, Some(100), 40.0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn throttled_requests_spec_off() {
    throttled_requests_decode_alike(true, None, 300.0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn throttled_requests_spec_over_budget() {
    throttled_requests_decode_alike(true, Some(100), 300.0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn throttled_requests_spec_under_budget() {
    throttled_requests_decode_alike(true, Some(100), 40.0).await;
}

/// Waits until rank 0 ran an op `pred` matches (bounded).
async fn wait_for_op(o: &Ops, what: &str, pred: impl Fn(&Op) -> bool) {
    let deadline = Instant::now() + WAIT;
    while !ops(o).iter().any(&pred) {
        assert!(Instant::now() < deadline, "no {what}");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// A request that has not decoded yet runs its first decode tick alone (step 0 and the lookahead of step 1), beside
/// a running group, and shares the group's batched steps from its next tick on. Every request reports the reference's
/// events as alone, greedy and sampled, and both ranks run the same steps.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_new_request_joins_a_running_group() {
    for temperature in [0.0, 0.9] {
        let (mut m0, mut m1) = FakeModel::pair();
        (m0.max_batch, m1.max_batch) = (8, 8);
        let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, cap(4));
        let reqs: Vec<Request> = (0..3)
            .map(|i| {
                let mut r = request_at(60 + i, vec![2, 4, 6, i as u32], 40, vec![], temperature);
                (r.params.ignore_eos, r.params.seed) = (true, 9 + i);
                r
            })
            .collect();
        let mut rxs: Vec<_> = reqs[..2]
            .iter()
            .map(|r| pair.handle.submit(r.clone()))
            .collect();
        wait_for_op(
            &pair.ops[0],
            "group of two",
            |op| matches!(op, Op::Batch { runs } if runs.len() == 2),
        )
        .await;
        rxs.push(pair.handle.submit(reqs[2].clone()));
        for (r, rx) in reqs.iter().zip(&mut rxs) {
            assert_eq!(collect(rx).await, expected_events(r, false), "{}", r.id);
        }
        let (o, logs) = (pair.ops.clone(), pair.logs.clone());
        finish(pair);
        let all = ops(&o[0]);
        assert_eq!(all, ops(&o[1]));
        assert_eq!(runs(&logs[0]), runs(&logs[1]));
        for (run, group) in [(1, vec![0, 1]), (2, vec![0, 1, 2])] {
            let own: Vec<&Op> = all
                .iter()
                .filter(|&op| first_decode(std::slice::from_ref(op), run).is_some())
                .take(3)
                .collect();
            let alone = Op::Decode { run };
            assert_eq!(
                own,
                [&alone, &alone, &Op::Batch { runs: group }],
                "run {run}: {all:?}"
            );
        }
    }
}

/// The first decode op (a step, a cycle or a batch) of run `run`.
fn first_decode(all: &[Op], run: usize) -> Option<&Op> {
    all.iter().find(|op| match op {
        Op::Decode { run: r } | Op::Cycle { run: r } => *r == run,
        Op::Batch { runs } | Op::SpecBatch { runs } => runs.contains(&run),
        Op::Prefill { .. }
        | Op::PrefillHit { .. }
        | Op::PrefillBatch { .. }
        | Op::Replay { .. } => false,
    })
}

/// A token the ranks report differently (rank 1's logprob of one step differs; its cache does not, so the models'
/// own exchange sees nothing) fails rank 1 at the next tick with a desync of the set digests, through the token
/// digest; rank 0 then fails too and the request ends with an error.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_token_the_ranks_report_differently_fails_with_a_desync() {
    let (m0, mut m1) = FakeModel::pair();
    // Read 3: the token of step 3, read in the request's fourth decode tick (tick 5, after the prefill).
    m1.skew_read = Some(3);
    let pair = start(hello(), hello(), m0, m1);
    let mut r = long_request(5);
    r.params.max_tokens = 50;
    let mut rx = pair.handle.submit(r);
    let e1 = result(&pair.follower, "rank 1").expect_err("rank 1 missed the desync");
    let msg = format!("{e1:#}");
    assert!(
        msg.contains("desync at tick 6") && msg.contains("digests differ"),
        "{msg}"
    );
    result(&pair.leader, "rank 0").expect_err("rank 0 went on");
    let ev = collect(&mut rx).await;
    assert!(matches!(ev.last(), Some(Event::Error { .. })), "{ev:?}");
    // Rank 1 ran the ticks up to the one that reported the token, and no further: 2 decodes, then 1 per tick.
    let decodes: usize = runs(&pair.logs[1]).iter().map(|r| r.decodes.len()).sum();
    assert_eq!(decodes, 5);
}

/// The same for a request's last token (here its last before `max_tokens`): it ends in the tick that reports it,
/// and its end leaves nothing running, so rank 0 sends one tick with no work that carries its final token digest,
/// and rank 1 fails on it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_last_token_the_ranks_report_differently_fails_with_a_desync() {
    let (m0, mut m1) = FakeModel::pair();
    // Read 3: the last token of a request of 4, read in tick 5 (after the prefill), which ends it.
    m1.skew_read = Some(3);
    let pair = start(hello(), hello(), m0, m1);
    let mut r = long_request(5);
    r.params.max_tokens = 4;
    let mut rx = pair.handle.submit(r.clone());
    // Rank 0 saw nothing wrong: the client got the whole answer.
    assert_eq!(collect(&mut rx).await, expected_events(&r, false));
    let e1 = result(&pair.follower, "rank 1").expect_err("rank 1 missed the desync");
    let msg = format!("{e1:#}");
    assert!(
        msg.contains("desync at tick 6") && msg.contains("digests differ"),
        "{msg}"
    );
    let decodes: usize = runs(&pair.logs[1]).iter().map(|r| r.decodes.len()).sum();
    assert_eq!(decodes, 4);
    // Rank 0 learns of it when it next sends (here: the shutdown); whether that write fails is up to timing.
    let Pair { handle, leader, .. } = pair;
    drop(handle);
    let _ = result(&leader, "rank 0");
}

// ---- Batched DSpark cycles ----

/// [`cap`] with batched DSpark cycles from `spec_from` DSpark (or not started) sequences on.
fn spec_batched(n: usize, spec_from: usize) -> Admission {
    Admission {
        dspark_batch_from: Some(spec_from),
        ..cap(n)
    }
}

/// A coupled pair of speculative fakes with batched cycles of up to `max`.
fn spec_pair(max: usize) -> (FakeModel, FakeModel) {
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.spec, m1.spec) = (true, true);
    (m0.max_spec_batch, m1.max_spec_batch) = (max, max);
    (m0, m1)
}

/// Reporting extra alternatives leaves the picked tokens, their exact logprob bits, and the model's
/// calls, RNG draws and committed cache unchanged. Test both ranks with mixed counts in the same batch.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn top_logprobs_preserve_plain_and_speculative_steps() {
    for spec in [false, true] {
        for batch in [false, true] {
            for temperature in [0.0, 0.9] {
                let mut baseline = None;
                for counts in [[0, 0, 0], [1, 1, 1], [0, 5, leo_engine::MAX_TOP_LOGPROBS]] {
                    let (mut m0, mut m1) = if spec {
                        spec_pair(3)
                    } else {
                        FakeModel::pair()
                    };
                    if !spec && batch {
                        (m0.max_batch, m1.max_batch) = (3, 3);
                    }
                    // Ensure both additional requests are already queued when the first prefill completes.
                    let (release, gate) = mpsc::channel();
                    m0.prefill_gate = Some(Box::new(move || gate.recv_timeout(WAIT).unwrap()));
                    let admission = match (spec, batch) {
                        (false, true) => cap(3),
                        (true, true) => spec_batched(3, 2),
                        (_, false) => cap(1),
                    };
                    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
                    let requests = std::array::from_fn::<_, 3, _>(|i| {
                        let mut r = request_at(
                            i as u64,
                            vec![2, 7, 1, 8, i as u32],
                            [1, 8, 9][i],
                            vec![],
                            temperature,
                        );
                        r.params.ignore_eos = true;
                        r.params.seed = i as u64 + 5;
                        r.params.top_p = 0.9;
                        r.params.top_logprobs = counts[i];
                        if i == 1 {
                            let tokens = if spec {
                                spec_expected(&r.prompt, &r.params)
                            } else {
                                reference(&r.prompt, &r.params)
                            }
                            .tokens;
                            let stop = tokens
                                .iter()
                                .enumerate()
                                .skip(2)
                                .find(|&(j, t)| !tokens[..j].iter().any(|p| p.0 == t.0))
                                .unwrap()
                                .1
                                .0;
                            r.params.stop_token_ids.push(stop);
                        }
                        r
                    });
                    let mut streams = vec![pair.handle.submit(requests[0].clone())];
                    wait_for_prefill(&pair.ops[0], 0).await;
                    streams.extend(requests[1..].iter().map(|r| pair.handle.submit(r.clone())));
                    release.send(()).unwrap();
                    for (r, stream) in requests.iter().zip(&mut streams) {
                        let mut got = collect(stream).await;
                        let expected = expected_events(r, spec);
                        assert_eq!(got.len(), expected.len());
                        let mut digest = fake::digest(&r.prompt);
                        for (actual, want) in got.iter_mut().zip(&expected) {
                            let Event::Token {
                                token,
                                logprob,
                                top,
                                ..
                            } = actual
                            else {
                                continue;
                            };
                            let Event::Token {
                                logprob: want_lp, ..
                            } = want
                            else {
                                panic!("expected a token");
                            };
                            assert_eq!(logprob.map(f32::to_bits), want_lp.map(f32::to_bits));
                            let k = r.params.top_logprobs as usize;
                            if k >= 2 {
                                let want_top =
                                    sampling::top_logprobs(&fake::logits(digest), k).unwrap();
                                assert_eq!(*top, want_top);
                                if let Some((_, lp)) = top.iter().find(|(t, _)| t == token) {
                                    assert_eq!(lp.to_bits(), logprob.unwrap().to_bits());
                                }
                            } else {
                                assert!(top.is_empty());
                            }
                            top.clear();
                            digest = fake::mix(digest, u64::from(*token));
                        }
                        assert_eq!(got, expected);
                    }
                    let (logs, operations) = (pair.logs.clone(), pair.ops.clone());
                    finish(pair);
                    let run0 = (runs(&logs[0]), ops(&operations[0]));
                    assert_eq!(run0, (runs(&logs[1]), ops(&operations[1])));
                    if batch {
                        assert!(run0.1.iter().any(|op| match op {
                            Op::SpecBatch { runs } if spec => runs.len() > 1,
                            Op::Batch { runs } if !spec => runs.len() > 1,
                            _ => false,
                        }));
                    }
                    if let Some(base) = &baseline {
                        assert_eq!(&run0, base);
                    } else {
                        baseline = Some(run0);
                    }
                }
            }
        }
    }
}
/// A request that has not started joins a running DSpark group at once: its first cycle is a row of the group's
/// batched cycle (no tick of its own). Every request reports the reference's events and runs the reference's cycles,
/// as alone, greedy and sampled; both ranks run the same calls.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_new_request_joins_a_running_dspark_group() {
    for temperature in [0.0, 0.9] {
        let (m0, m1) = spec_pair(8);
        let pair = start_with(
            hello(),
            hello(),
            m0,
            m1,
            NoCache,
            NoCache,
            spec_batched(4, 2),
        );
        let reqs: Vec<Request> = (0..3)
            .map(|i| {
                let mut r = request_at(80 + i, vec![2, 7, 1, i as u32], 60, vec![], temperature);
                (r.params.ignore_eos, r.params.seed) = (true, 5 + i);
                r
            })
            .collect();
        let mut rxs: Vec<_> = reqs[..2]
            .iter()
            .map(|r| pair.handle.submit(r.clone()))
            .collect();
        wait_for_op(
            &pair.ops[0],
            "a batched cycle of two",
            |op| matches!(op, Op::SpecBatch { runs } if runs.len() == 2),
        )
        .await;
        rxs.push(pair.handle.submit(reqs[2].clone()));
        let mut seen = vec![];
        for (r, rx) in reqs.iter().zip(&mut rxs) {
            let events = collect(rx).await;
            assert_eq!(events, expected_events(r, true), "{}", r.id);
            seen.push(Seen {
                events,
                acted_at: None,
            });
        }
        let (o, logs) = (pair.ops.clone(), pair.logs.clone());
        finish(pair);
        let all = ops(&o[0]);
        assert_eq!(all, ops(&o[1]));
        let runs0 = runs(&logs[0]);
        assert_eq!(runs0, runs(&logs[1]));
        let mut stats = Stats::default();
        for ((r, s), run) in reqs.iter().zip(&seen).zip(&runs0) {
            check_request(r, Client::Read, s, Some(run), true, &mut stats);
        }
        assert_eq!(stats.length, 3, "{stats:?}");
        assert!(
            !all.iter().any(|op| matches!(op, Op::Batch { .. })),
            "{all:?}"
        );
        // The third joined the group in its first decode tick (a cycle alone only once the others ended).
        let want = Op::SpecBatch {
            runs: vec![0, 1, 2],
        };
        assert_eq!(first_decode(&all, 2), Some(&want), "{all:?}");
        assert!(
            all.contains(&Op::SpecBatch {
                runs: vec![0, 1, 2]
            }),
            "{all:?}"
        );
    }
}

/// A cancel lands between batched cycles: the cancelled sequence's cache holds exactly the tokens it reported (a
/// cycle boundary), the others run on exactly in the remaining group, and a group that shrinks to one continues on
/// the single path. Greedy and sampled; both ranks alike.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancels_between_batched_cycles_leave_the_others_exact() {
    for temperature in [0.0, 0.9] {
        for clients in [
            vec![Client::Read, Client::CancelAfter(10), Client::Read],
            vec![Client::Read, Client::StopOn(EOS + 1)],
            vec![Client::CancelAfter(8), Client::Read],
        ] {
            let (m0, m1) = spec_pair(8);
            let pair = start_with(
                hello(),
                hello(),
                m0,
                m1,
                NoCache,
                NoCache,
                spec_batched(4, 2),
            );
            let engine = pair.handle.clone();
            let reqs: Vec<Request> = (0..clients.len() as u64)
                .map(|i| {
                    let mut r =
                        request_at(90 + i, vec![4, 4, 2, i as u32], 80, vec![], temperature);
                    (r.params.ignore_eos, r.params.seed) = (true, 11 + i);
                    r
                })
                .collect();
            let tasks: Vec<_> = reqs
                .iter()
                .zip(&clients)
                .map(|(r, &c)| {
                    let rx = engine.submit(r.clone());
                    tokio::spawn(consume(engine.clone(), r.id, c, rx))
                })
                .collect();
            let mut seen = vec![];
            for t in tasks {
                seen.push(timeout(WAIT, t).await.expect("client timed out").unwrap());
            }
            drop(engine);
            let (o, logs) = (pair.ops.clone(), pair.logs.clone());
            finish(pair);
            let all = ops(&o[0]);
            assert_eq!(all, ops(&o[1]));
            let runs0 = runs(&logs[0]);
            assert_eq!(runs0, runs(&logs[1]));
            let mut stats = Stats::default();
            for (((r, s), run), &c) in reqs.iter().zip(&seen).zip(&runs0).zip(&clients) {
                check_request(r, c, s, Some(run), true, &mut stats);
            }
            let cancelled = clients
                .iter()
                .filter(|c| matches!(c, Client::CancelAfter(_)))
                .count();
            assert_eq!(stats.cancelled_running, cancelled, "{stats:?}");
            let n = reqs.len();
            assert!(
                all.contains(&Op::SpecBatch {
                    runs: (0..n).collect()
                }),
                "{clients:?}: {all:?}"
            );
            if n == 3 {
                // The group re-formed without the cancelled one.
                assert!(all.contains(&Op::SpecBatch { runs: vec![0, 2] }), "{all:?}");
            } else {
                // The survivor continued alone, on the single path, after the last batched cycle.
                let last = all
                    .iter()
                    .rposition(|op| matches!(op, Op::SpecBatch { .. }))
                    .unwrap();
                let tail = &all[last + 1..];
                let survivor = usize::from(matches!(clients[0], Client::CancelAfter(_)));
                assert!(
                    !tail.is_empty() && tail.iter().all(|op| *op == Op::Cycle { run: survivor }),
                    "{clients:?}: {all:?}"
                );
            }
        }
    }
}

/// A prefill interleaves with a running DSpark group in round-robin order: a batched cycle, a slice, a batched
/// cycle, ... while the new request prefills; then it joins the group's next batched cycle.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_prefill_takes_turns_with_a_dspark_group() {
    let (m0, m1) = spec_pair(8);
    let pair = start_with(
        hello(),
        hello(),
        m0,
        m1,
        NoCache,
        NoCache,
        spec_batched(4, 2),
    );
    let mut reqs: Vec<Request> = (0..2)
        .map(|i| {
            let mut r = request_at(100 + i, vec![6, 2, 6, i as u32], 200, vec![], 0.0);
            r.params.ignore_eos = true;
            r
        })
        .collect();
    let mut rxs: Vec<_> = reqs.iter().map(|r| pair.handle.submit(r.clone())).collect();
    wait_for_op(
        &pair.ops[0],
        "a batched cycle of two",
        |op| matches!(op, Op::SpecBatch { runs } if runs.len() == 2),
    )
    .await;
    let mut long = request_at(102, (0..41).map(|t| t % VOCAB).collect(), 20, vec![], 0.0);
    long.params.ignore_eos = true;
    rxs.push(pair.handle.submit(long.clone()));
    reqs.push(long);
    for (r, rx) in reqs.iter().zip(&mut rxs) {
        assert_eq!(collect(rx).await, expected_events(r, true), "{}", r.id);
    }
    let o = pair.ops.clone();
    finish(pair);
    let all = ops(&o[0]);
    assert_eq!(all, ops(&o[1]));
    let slices: Vec<usize> = all
        .iter()
        .enumerate()
        .filter(|(_, op)| matches!(op, Op::Prefill { run: 2, .. }))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(slices.len(), 10, "{all:?}");
    for w in slices.windows(2) {
        assert_eq!(
            &all[w[0] + 1..w[1]],
            [Op::SpecBatch { runs: vec![0, 1] }],
            "{all:?}"
        );
    }
    assert_eq!(
        first_decode(&all, 2),
        Some(&Op::SpecBatch {
            runs: vec![0, 1, 2]
        }),
        "{all:?}"
    );
    assert!(
        all.contains(&Op::SpecBatch {
            runs: vec![0, 1, 2]
        }),
        "{all:?}"
    );
}

/// A speculative model with both batched steps that declines some requests: a declined one runs its first plain step
/// alone, on the single path (run 0: `spec_start`) or inside the DSpark group's tick (runs 2 and 4: `spec_join`), and
/// shares plain batches with the other declined ones from its next tick on, while the DSpark ones (1 and 3) share
/// cycles, the two groups taking turns. Every request reports its reference's events and runs its steps or cycles
/// as alone, greedy and sampled; both ranks alike.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn declined_requests_share_plain_batches_beside_a_dspark_group() {
    let declined = |p: &SamplingParams| p.seed.is_multiple_of(2);
    for temperature in [0.0, 0.9] {
        let (mut m0, mut m1) = spec_pair(8);
        (m0.max_batch, m1.max_batch) = (8, 8);
        (m0.decline, m1.decline) = (declined, declined);
        // The first prefill ends once all the requests are queued: the ticks do not depend on arrival times.
        let (release, gate) = mpsc::channel();
        m0.prefill_gate = Some(Box::new(move || gate.recv_timeout(WAIT).unwrap()));
        let pair = start_with(
            hello(),
            hello(),
            m0,
            m1,
            NoCache,
            NoCache,
            spec_batched(5, 2),
        );
        let reqs: Vec<Request> = (0..5)
            .map(|i| {
                // Run 1 takes two prefill slices: run 0 starts between them, alone.
                let mut prompt = vec![3, 5, 7, i as u32];
                if i == 1 {
                    prompt.extend([2, 4, 6]);
                }
                let mut r = request_at(110 + i, prompt, 60, vec![], temperature);
                (r.params.ignore_eos, r.params.seed) = (true, i);
                r
            })
            .collect();
        let mut rxs = vec![pair.handle.submit(reqs[0].clone())];
        wait_for_prefill(&pair.ops[0], 0).await;
        rxs.extend(reqs[1..].iter().map(|r| pair.handle.submit(r.clone())));
        release.send(()).unwrap();
        let mut seen = vec![];
        for (r, rx) in reqs.iter().zip(&mut rxs) {
            let events = collect(rx).await;
            let spec = !declined(&r.params);
            assert_eq!(events, expected_events(r, spec), "{}", r.id);
            seen.push(Seen {
                events,
                acted_at: None,
            });
        }
        let (o, logs) = (pair.ops.clone(), pair.logs.clone());
        finish(pair);
        let all = ops(&o[0]);
        assert_eq!(all, ops(&o[1]));
        let runs0 = runs(&logs[0]);
        assert_eq!(runs0, runs(&logs[1]));
        let mut stats = Stats::default();
        for ((r, s), run) in reqs.iter().zip(&seen).zip(&runs0) {
            let spec = !declined(&r.params);
            check_request(r, Client::Read, s, Some(run), spec, &mut stats);
        }
        assert_eq!((stats.runs, stats.length), (5, 5), "{stats:?}");
        let prefill = |run, tokens| Op::Prefill { run, tokens };
        let step = |run| Op::Decode { run };
        let plain = Op::Batch {
            runs: vec![0, 2, 4],
        };
        let cycle = Op::SpecBatch { runs: vec![1, 3] };
        let want = [
            prefill(0, 3),
            prefill(1, 4),
            // Run 0's first tick: declined, step 0 and the lookahead of step 1.
            step(0),
            step(0),
            prefill(1, 2),
            prefill(2, 3),
            prefill(3, 3),
            prefill(4, 3),
            // Its second: the only plain one yet.
            step(0),
            // One tick of the group of runs 1 to 4: 2 and 4 are declined, 1 and 3 run their first cycles.
            step(2),
            step(2),
            step(4),
            step(4),
            cycle.clone(),
            // Then the two groups take turns.
            plain.clone(),
            cycle.clone(),
            plain,
            cycle,
        ];
        assert_eq!(all[..want.len()], want, "{all:?}");
    }
}

/// A DSpark sequence's reference tokens and the tokens of its first cycle.
type Started = (Vec<(u32, f32)>, usize);

/// Rank 1 driven by hand up to two started DSpark sequences 5 and 6: the digest after the last tick, and per
/// sequence its tokens and first cycle's count.
fn dspark_two(raw: &mut Raw) -> (u64, [Started; 2]) {
    let reqs: Vec<Request> = [5, 6]
        .into_iter()
        .map(|id| {
            let mut r = long_request(id);
            (r.prompt[0], r.params.max_tokens) = (id as u32, 100);
            r
        })
        .collect();
    let exp = |r: &Request| {
        (
            spec_expected(&r.prompt, &r.params).tokens,
            spec_reference(&r.prompt, &r.params)[0].1,
        )
    };
    let [(t5, w5), (t6, w6)] = [exp(&reqs[0]), exp(&reqs[1])];
    raw.tick(dig(0, &[]), reqs.clone(), vec![], prefill(5, 4));
    raw.tick(
        dig(
            1,
            &[
                (5, PhaseCode::Start, 4, 1, &[]),
                (6, PhaseCode::Prefill, 0, 0, &[]),
            ],
        ),
        vec![],
        vec![],
        prefill(6, 4),
    );
    raw.tick(
        dig(
            2,
            &[
                (5, PhaseCode::Start, 4, 1, &[]),
                (6, PhaseCode::Start, 4, 1, &[]),
            ],
        ),
        vec![],
        vec![],
        decode(5),
    );
    let d = dig(
        3,
        &[
            (5, PhaseCode::Spec, 4, 2, &t5[..w5]),
            (6, PhaseCode::Start, 4, 1, &[]),
        ],
    );
    raw.tick(d, vec![], vec![], decode(6));
    let d = dig(
        4,
        &[
            (5, PhaseCode::Spec, 4, 2, &t5[..w5]),
            (6, PhaseCode::Spec, 4, 2, &t6[..w6]),
        ],
    );
    (d, [(t5, w5), (t6, w6)])
}

/// Rank 1 runs a batched DSpark cycle tick: each row's own next cycle, in the tick's order; a cancel then ends both
/// with exactly the tokens of the cycles run.
#[test]
fn rank1_runs_a_batched_dspark_cycle_per_tick() {
    let mut raw = Raw::new(true);
    let (d, [(t5, w5), (t6, w6)]) = dspark_two(&mut raw);
    raw.settles_at(w5 + w6);
    raw.tick(d, vec![], vec![], Work::Spec { ids: vec![6, 5] });
    let want = |id: u64| {
        let mut r = long_request(id);
        (r.prompt[0], r.params.max_tokens) = (id as u32, 100);
        spec_reference(&r.prompt, &r.params)
    };
    let (c5, c6) = (want(5)[1].1, want(6)[1].1);
    raw.settles_at(w5 + w6 + c5 + c6);
    raw.tick(
        dig(
            5,
            &[
                (5, PhaseCode::Spec, 4, 3, &t5[..w5 + c5]),
                (6, PhaseCode::Spec, 4, 3, &t6[..w6 + c6]),
            ],
        ),
        vec![],
        vec![5, 6],
        Work::Idle,
    );
    raw.conn.send(&Control::Shutdown).unwrap();
    result(&raw.rx, "rank 1").expect("rank 1");
    let r = runs(&raw.log);
    assert_eq!(r[0].cycles, Some(vec![w5, c5]));
    assert_eq!(r[1].cycles, Some(vec![w6, c6]));
    assert_eq!((r[0].cache.len(), r[1].cache.len()), (w5 + c5, w6 + c6));
}

/// Rank 1 refuses a batched DSpark cycle that does not follow from its own set: a group of one, a repeated id, an
/// id not running or cancelled, a member still prefilling, more members than its model batches, and any group on a
/// model without a batched speculative step. (A member that has not started is a member: the cycle starts it.)
#[test]
fn rank1_refuses_a_batched_dspark_cycle_of_the_wrong_sequences() {
    type Case = (&'static str, fn(&mut Raw));
    let cases: [Case; 6] = [
        ("allowed 2..=8", |raw| {
            let (d, _) = dspark_two(raw);
            raw.tick(d, vec![], vec![], Work::Spec { ids: vec![5] })
        }),
        ("request 5 twice", |raw| {
            let (d, _) = dspark_two(raw);
            raw.tick(d, vec![], vec![], Work::Spec { ids: vec![5, 5] })
        }),
        ("request 99, which is not running", |raw| {
            let (d, _) = dspark_two(raw);
            raw.tick(d, vec![], vec![], Work::Spec { ids: vec![5, 99] })
        }),
        ("work for request 6, cancelled", |raw| {
            let (d, _) = dspark_two(raw);
            raw.tick(d, vec![], vec![6], Work::Spec { ids: vec![5, 6] })
        }),
        ("request 6 in phase Prefill", |raw| {
            raw.tick(
                dig(0, &[]),
                vec![long_request(5), long_request(6)],
                vec![],
                prefill(5, 4),
            );
            let d = dig(
                1,
                &[
                    (5, PhaseCode::Start, 4, 1, &[]),
                    (6, PhaseCode::Prefill, 0, 0, &[]),
                ],
            );
            raw.tick(d, vec![], vec![], Work::Spec { ids: vec![6, 5] })
        }),
        ("allowed 2..=8", |raw| {
            let (d, _) = dspark_two(raw);
            raw.tick(
                d,
                vec![],
                vec![],
                Work::Spec {
                    ids: (0..9).collect(),
                },
            )
        }),
    ];
    for (want, send) in cases {
        let mut raw = Raw::new(true);
        send(&mut raw);
        let e = result(&raw.rx, "rank 1").expect_err(want);
        let msg = format!("{e:#}");
        assert!(
            msg.contains("desync") && msg.contains(want),
            "{want}: {msg}"
        );
    }
    // A model without a batched speculative step.
    let mut raw = Raw::new(false);
    raw.tick(dig(0, &[]), vec![], vec![], Work::Spec { ids: vec![5, 6] });
    let e = result(&raw.rx, "rank 1").expect_err("no batched cycles");
    assert!(format!("{e:#}").contains("allowed 2..=1"), "{e:#}");
}

/// Rank 1 refuses a batched plain step with a member that does not decode plainly yet or at all (it has not started,
/// or it decodes speculatively), whatever its place in the group, and runs nothing of it.
#[test]
fn rank1_refuses_a_batched_plain_step_of_a_sequence_not_decoding_plainly() {
    // Request 5 decodes plainly (the model declines it), request 6 speculatively.
    let (mut plain, mut spec) = (long_request(5), long_request(6));
    (plain.params.seed, plain.params.max_tokens) = (DECLINED, 100);
    (spec.prompt[0], spec.params.max_tokens) = (6, 100);
    let plain_tokens = reference(&plain.prompt, &plain.params).tokens;
    let spec_tokens = spec_expected(&spec.prompt, &spec.params).tokens;
    let first = spec_reference(&spec.prompt, &spec.params)[0].1;
    // How many of the two have had their first decode tick, the ids of the batched step, and the member refused.
    for (started, ids, want) in [
        (0, vec![5, 6], "request 5 in phase Start"),
        (1, vec![5, 6], "request 6 in phase Start"),
        (1, vec![6, 5], "request 6 in phase Start"),
        (2, vec![5, 6], "request 6 in phase Spec"),
        (2, vec![6, 5], "request 6 in phase Spec"),
    ] {
        let mut raw = Raw::new(true);
        let admit = vec![plain.clone(), spec.clone()];
        raw.tick(dig(0, &[]), admit, vec![], prefill(5, 4));
        let start: SeqState = (5, PhaseCode::Start, 4, 1, &[]);
        let d = dig(1, &[start, (6, PhaseCode::Prefill, 0, 0, &[])]);
        raw.tick(d, vec![], vec![], prefill(6, 4));
        let mut states = [start, (6, PhaseCode::Start, 4, 1, &[])];
        let mut decodes = 0;
        if started >= 1 {
            raw.tick(dig(2, &states), vec![], vec![], decode(5));
            states[0] = (5, PhaseCode::Plain, 4, 2, &plain_tokens[..1]);
            decodes += 2;
        }
        if started >= 2 {
            raw.tick(dig(3, &states), vec![], vec![], decode(6));
            states[1] = (6, PhaseCode::Spec, 4, 2, &spec_tokens[..first]);
            decodes += first;
        }
        let d = dig(2 + started, &states);
        raw.tick(d, vec![], vec![], Work::Decode { ids });
        let e = result(&raw.rx, "rank 1").expect_err(want);
        let msg = format!("{e:#}");
        assert!(
            msg.contains("desync") && msg.contains(&format!("batched decode of {want}")),
            "{want}: {msg}"
        );
        assert_eq!(
            raw.decodes(),
            decodes,
            "{want}: rank 1 ran the refused step"
        );
    }
}

/// A token the ranks report differently in a batched DSpark cycle (rank 1's logprob of one row's token differs; its
/// cache does not) fails rank 1 at the next tick with a desync of the set digests; rank 0 then fails too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_token_a_batched_cycle_reports_differently_fails_with_a_desync() {
    let (m0, mut m1) = spec_pair(8);
    m1.skew_spec_batch = Some(0);
    let pair = start_with(
        hello(),
        hello(),
        m0,
        m1,
        NoCache,
        NoCache,
        spec_batched(4, 2),
    );
    let mut rxs: Vec<_> = [5, 6]
        .into_iter()
        .map(|id| {
            let mut r = long_request(id);
            r.prompt[0] = id as u32;
            r.params.max_tokens = 200;
            pair.handle.submit(r)
        })
        .collect();
    let e1 = result(&pair.follower, "rank 1").expect_err("rank 1 missed the desync");
    let msg = format!("{e1:#}");
    assert!(
        msg.contains("desync at tick") && msg.contains("digests differ"),
        "{msg}"
    );
    result(&pair.leader, "rank 0").expect_err("rank 0 went on");
    for rx in &mut rxs {
        let ev = collect(rx).await;
        assert!(matches!(ev.last(), Some(Event::Error { .. })), "{ev:?}");
    }
    let o = pair.ops.clone();
    assert_eq!(
        ops(&o[1])
            .iter()
            .filter(|op| matches!(op, Op::SpecBatch { .. }))
            .count(),
        1
    );
}

/// A short greedy request with `priority` (its prompt starts with `id`, so the runs tell the requests apart).
fn priority_request(id: u64, priority: i32, max_tokens: u32) -> Request {
    let mut r = greedy_request(id, vec![id as u32, 2, 3, 4, 5], max_tokens, vec![]);
    r.params.ignore_eos = true;
    r.priority = priority;
    r
}

/// A request that decodes until cancelled.
fn endless_request(id: u64, priority: i32) -> Request {
    let mut r = long_request(id);
    r.prompt[0] = id as u32;
    r.priority = priority;
    r
}

/// Whether `rx` stays silent for a while.
async fn silent(rx: &mut UnboundedReceiver<Event>) -> bool {
    timeout(Duration::from_millis(400), rx.recv())
        .await
        .is_err()
}

/// The queue admits by priority, FIFO within one: with a cap of 1 and no priority slots, even a negative priority
/// only goes first in the queue.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_queue_orders_by_priority_then_fifo() {
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.prefill_delay, m1.prefill_delay) = (Duration::from_millis(30), Duration::from_millis(30));
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, cap(1));
    let mut occupier = pair.handle.submit(endless_request(1, 0));
    assert!(matches!(
        next(&mut occupier).await,
        Some(Event::Token { .. })
    ));
    let queued: Vec<Request> = [(2, 5), (3, 0), (4, 0), (5, -1), (6, 5)]
        .into_iter()
        .map(|(id, p)| priority_request(id, p, 3))
        .collect();
    let mut rxs: Vec<_> = queued
        .iter()
        .map(|r| pair.handle.submit(r.clone()))
        .collect();
    pair.handle.cancel(1);
    for (r, rx) in queued.iter().zip(&mut rxs) {
        assert_eq!(collect(rx).await, expected_events(r, false), "{}", r.id);
    }
    collect(&mut occupier).await;
    let (logs, live) = (pair.logs.clone(), pair.live.clone());
    finish(pair);
    for rank in 0..2 {
        let order: Vec<u32> = runs(&logs[rank]).iter().map(|r| r.prompt()[0]).collect();
        assert_eq!(order, [1, 5, 3, 4, 2, 6], "rank {rank}");
        assert_eq!(live[rank].lock().unwrap().max, 1, "rank {rank}");
    }
}

/// A negative priority is admitted past a full `max_sequences`, up to `priority_slots` places; a second one waits
/// for a place, and a request of priority 0 does not take them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_negative_priority_takes_a_priority_slot() {
    let (m0, m1) = FakeModel::pair();
    let admission = Admission {
        priority_slots: Some(1),
        ..cap(1)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    let mut occupier = pair.handle.submit(endless_request(1, 0));
    assert!(matches!(
        next(&mut occupier).await,
        Some(Event::Token { .. })
    ));
    let mut plain = pair.handle.submit(priority_request(4, 0, 3));
    let mut first = pair.handle.submit(endless_request(2, -1));
    assert!(
        matches!(next(&mut first).await, Some(Event::Token { .. })),
        "past the cap"
    );
    let second = priority_request(3, -3, 3);
    let mut rs = pair.handle.submit(second.clone());
    assert!(silent(&mut rs).await, "the one slot is taken");
    assert!(silent(&mut plain).await, "priority 0 never takes a slot");
    pair.handle.cancel(2);
    assert_eq!(collect(&mut rs).await, expected_events(&second, false));
    assert!(silent(&mut plain).await);
    pair.handle.cancel(1);
    assert_eq!(
        collect(&mut plain).await,
        expected_events(&priority_request(4, 0, 3), false)
    );
    collect(&mut first).await;
    collect(&mut occupier).await;
    let live = pair.live.clone();
    finish(pair);
    for l in &live {
        assert_eq!(l.lock().unwrap().max, 2);
    }
}

/// A request with a negative priority still waits for the memory ledger, at the head of the queue (it is not
/// refused), sized by its own prompt and `max_tokens`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_memory_guard_holds_back_a_negative_priority() {
    // 10 MB; 10 per token: 5 + 600000 tokens reserve 6000050 (two of them do not fit), 5 + 10 tokens 150.
    let ledger = Ledger {
        guard: MemoryGuard {
            available: 10_000_000,
            steady: 0,
            floor: 0,
            fixed: 0,
            per_token: 10,
            calibration: None,
            cache: 0,
            prefix_free: 0,
        },
        kv_per_token: 10,
        context_tokens: 1_000_000,
    };
    let (m0, m1) = FakeModel::pair();
    let admission = Admission {
        memory: ledger,
        priority_slots: Some(1),
        ..cap(1)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    let mut occupier_request = endless_request(1, 0);
    occupier_request.params.max_tokens = 600_000;
    let mut occupier = pair.handle.submit(occupier_request);
    assert!(matches!(
        next(&mut occupier).await,
        Some(Event::Token { .. })
    ));
    let big = endless_request(2, -1);
    let mut big_request = big.clone();
    big_request.params.max_tokens = 600_000;
    let mut rb = pair.handle.submit(big_request);
    let got = timeout(Duration::from_millis(400), rb.recv()).await;
    assert!(got.is_err(), "two such reservations do not fit: {got:?}");
    let small = priority_request(3, -1, 10);
    let mut rs = pair.handle.submit(small.clone());
    assert!(silent(&mut rs).await, "the head of the queue holds it back");
    pair.handle.cancel(1);
    assert!(matches!(next(&mut rb).await, Some(Event::Token { .. })));
    assert_eq!(collect(&mut rs).await, expected_events(&small, false));
    pair.handle.cancel(2);
    collect(&mut rb).await;
    collect(&mut occupier).await;
    finish(pair);
    // The small one fits beside the occupier.
    let (m0, m1) = FakeModel::pair();
    let admission = Admission {
        memory: ledger,
        priority_slots: Some(1),
        ..cap(1)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    let mut occupier_request = endless_request(1, 0);
    occupier_request.params.max_tokens = 600_000;
    let mut occupier = pair.handle.submit(occupier_request);
    assert!(matches!(
        next(&mut occupier).await,
        Some(Event::Token { .. })
    ));
    let mut rs = pair.handle.submit(small.clone());
    assert_eq!(collect(&mut rs).await, expected_events(&small, false));
    pair.handle.cancel(1);
    collect(&mut occupier).await;
    finish(pair);
}

/// The priority lane: a short negative-priority request arriving beside two running ones takes every tick from its
/// admission to its end (the others' work waits), both ranks run the same calls, and its output is what it is alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_negative_priority_runs_ahead_of_the_running_requests() {
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.prefill_delay, m1.prefill_delay) = (Duration::from_millis(10), Duration::from_millis(10));
    let admission = Admission {
        priority_slots: Some(1),
        ..cap(2)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    let mut rs: Vec<_> = [1, 2]
        .into_iter()
        .map(|id| pair.handle.submit(endless_request(id, 0)))
        .collect();
    for rx in &mut rs {
        assert!(matches!(next(rx).await, Some(Event::Token { .. })));
    }
    let mut urgent = greedy_request(3, (0..30).map(|i| (i + 3) % VOCAB).collect(), 6, vec![]);
    urgent.params.ignore_eos = true;
    urgent.priority = -1;
    let mut ru = pair.handle.submit(urgent.clone());
    assert_eq!(collect(&mut ru).await, expected_events(&urgent, false));
    pair.handle.cancel(1);
    pair.handle.cancel(2);
    for rx in &mut rs {
        collect(rx).await;
    }
    let (o, logs) = (pair.ops.clone(), pair.logs.clone());
    finish(pair);
    let all = ops(&o[0]);
    assert_eq!(all, ops(&o[1]));
    let mine: Vec<usize> = (0..all.len()).filter(|&i| all[i].run() == 2).collect();
    assert!(mine.len() > 6, "{all:?}");
    assert_eq!(
        mine.last().unwrap() - mine[0] + 1,
        mine.len(),
        "others' work ran inside the priority request's: {all:?}"
    );
    for log in &logs {
        assert_eq!(runs(log)[2].prompt(), urgent.prompt);
    }
}

/// Priority 0 and positive priorities never take a priority slot: with a cap of 2 and 3 slots, a mixed burst
/// never has more than 2 live caches, every request's events are its reference's, and the ranks agree.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn zero_and_positive_priorities_never_take_priority_slots() {
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.prefill_delay, m1.prefill_delay) = (Duration::from_millis(5), Duration::from_millis(5));
    let admission = Admission {
        priority_slots: Some(3),
        ..cap(2)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    let reqs: Vec<Request> = (0..12)
        .map(|i| {
            let mut r = priority_request(10 + i, [0, 3, 0, 1, 7][i as usize % 5], 6);
            r.prompt.extend((0..i as u32 * 3).map(|t| t % VOCAB));
            r
        })
        .collect();
    let mut rxs: Vec<_> = reqs.iter().map(|r| pair.handle.submit(r.clone())).collect();
    for (r, rx) in reqs.iter().zip(&mut rxs) {
        assert_eq!(collect(rx).await, expected_events(r, false), "{}", r.id);
    }
    let (live, o) = (pair.live.clone(), pair.ops.clone());
    finish(pair);
    assert_eq!(ops(&o[0]), ops(&o[1]));
    for l in &live {
        assert!(l.lock().unwrap().max <= 2);
    }
}

/// A negative-priority request is never refused for memory: not at admission (a request that would not fit even
/// alone), and not later; it waits at the head of the queue. A priority-0 request that never fits is still refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_negative_priority_that_never_fits_waits_instead_of_being_refused() {
    let ledger = Ledger {
        guard: MemoryGuard {
            available: 1000,
            steady: 0,
            floor: 0,
            fixed: 0,
            per_token: 10,
            calibration: None,
            cache: 0,
            prefix_free: 0,
        },
        kv_per_token: 10,
        context_tokens: 1_000_000,
    };
    let (m0, m1) = FakeModel::pair();
    let admission = Admission {
        memory: ledger,
        priority_slots: Some(1),
        ..cap(2)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    // 10 · (5 + 96) > 1000: it does not fit even alone.
    let mut zero = priority_request(1, 0, 96);
    zero.params.ignore_eos = true;
    let sub = checked(&pair.handle, zero).await;
    assert!(sub.events.is_err(), "priority 0: refused alone");
    let mut urgent = priority_request(2, -1, 96);
    urgent.params.ignore_eos = true;
    let sub = checked(&pair.handle, urgent.clone()).await;
    let mut rx = sub.events.expect("a negative priority is accepted");
    assert!(silent(&mut rx).await, "it waits");
    // Another request behind it is blocked by it (it is the head).
    let mut behind = pair.handle.submit(priority_request(3, 0, 3));
    assert!(silent(&mut behind).await, "the head holds the queue");
    pair.handle.cancel(2);
    assert!(matches!(
        collect(&mut rx).await[..],
        [Event::Done {
            reason: FinishReason::Cancelled,
            ..
        }]
    ));
    assert_eq!(
        collect(&mut behind).await,
        expected_events(&priority_request(3, 0, 3), false)
    );
    finish(pair);
}

/// A pair whose rank 1 reports `peer_memory` as its idle memory (rank 0 reports 140), under a small ledger with a
/// priority slot: a 5-token prompt with 2 tokens needs a budget of 100 (35 reserved each, 60 above the floor).
fn memory_pair(
    peer_memory: &Arc<AtomicU64>,
    gate: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>,
) -> Pair {
    let (mut m0, mut m1) = FakeModel::pair();
    m0.sample_memory = Some(Box::new(|| Ok(140)));
    let peer = peer_memory.clone();
    m1.sample_memory = Some(Box::new(move || Ok(peer.load(Ordering::Relaxed))));
    if let Some((prefilling, gated)) = gate {
        m0.prefill_gate = Some(Box::new(move || {
            let _ = prefilling.send(());
            let _ = gated.recv_timeout(WAIT);
        }));
    }
    let ledger = Ledger {
        guard: MemoryGuard {
            available: 0,
            steady: 0,
            floor: 20,
            fixed: 20,
            per_token: 10,
            calibration: None,
            cache: 0,
            prefix_free: 0,
        },
        kv_per_token: 5,
        context_tokens: 100,
    };
    let admission = Admission {
        memory: ledger,
        priority_slots: Some(1),
        ..cap(1)
    };
    start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission)
}

/// A negative-priority head that does not fit even alone (the budget is too low) is accepted and waits; once the
/// idle memory refresh raises the budget it is admitted and runs. A priority-0 request in the same state is refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_negative_priority_head_runs_once_the_budget_rises() {
    let peer_memory = Arc::new(AtomicU64::new(40));
    let pair = memory_pair(&peer_memory, None);
    let mut urgent = long_request(1);
    urgent.params.max_tokens = 2;
    urgent.priority = -1;
    let mut plain = urgent.clone();
    (plain.id, plain.priority) = (2, 0);
    assert!(
        checked(&pair.handle, plain.clone()).await.events.is_err(),
        "priority 0 does not fit alone: refused"
    );
    let mut rx = checked(&pair.handle, urgent.clone())
        .await
        .events
        .expect("a negative priority is accepted");
    assert!(silent(&mut rx).await, "it waits for memory");
    peer_memory.store(100, Ordering::Relaxed);
    assert_eq!(collect(&mut rx).await, expected_events(&urgent, false));
    finish(pair);
}

/// The budget falls after a negative-priority request was accepted and queued behind a running one: it stays
/// waiting (a priority-0 request in that state fails with "retry later"), and runs when the budget recovers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "check-long: waits through memory sampling windows and replays the queued request on two ranks"]
async fn a_negative_priority_head_keeps_waiting_when_the_budget_drops_long() {
    let peer_memory = Arc::new(AtomicU64::new(100));
    let (prefilling, busy) = mpsc::channel();
    let (release, gated) = mpsc::channel();
    let pair = memory_pair(&peer_memory, Some((prefilling, gated)));
    let within = Duration::from_secs(5);
    let deadline = Instant::now() + within;
    while pair.handle.max_prompt_tokens() != Some(6) {
        assert!(Instant::now() < deadline, "the budget did not arrive");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let mut running = long_request(1);
    running.params.max_tokens = 2;
    let mut active = pair.handle.submit(running.clone());
    busy.recv_timeout(within).unwrap();
    let mut urgent = long_request(2);
    urgent.params.max_tokens = 2;
    urgent.priority = -1;
    let mut waiting = pair.handle.submit(urgent.clone());
    peer_memory.store(55, Ordering::Relaxed);
    // The next sample is due before the running request ends (the engine samples only when idle).
    tokio::time::sleep(Duration::from_millis(1100)).await;
    release.send(()).unwrap();
    assert_eq!(collect(&mut active).await, expected_events(&running, false));
    // Idle now: the sample of 55 arrives; the head does not fit alone, and is neither refused nor run.
    let deadline = Instant::now() + within;
    while pair.handle.max_prompt_tokens() == Some(6) {
        assert!(Instant::now() < deadline, "the budget did not drop");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(silent(&mut waiting).await, "it waits at the head");
    peer_memory.store(100, Ordering::Relaxed);
    let _ = release.send(());
    assert_eq!(collect(&mut waiting).await, expected_events(&urgent, false));
    finish(pair);
}

/// A restore that comes back smaller than planned and then does not fit ends a priority-0 request with an error
/// (the test above); a negative-priority request is not failed: it is cancelled before any suffix prefill and queued
/// again at the head, planned afresh, and waits there (it does not fit even alone).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_shrunk_restore_that_does_not_fit_requeues_a_negative_priority() {
    let actual = 64 * 4096;
    let (pair, calls_by_rank) = start_long_prefix_replanned(actual, actual as u32);
    let mut warm = greedy_request(1, vec![1; 300_000], 1, vec![]);
    warm.priority = -1;
    let mut events = checked(&pair.handle, warm.clone()).await.events.unwrap();
    assert!(silent(&mut events).await, "no error: it waits at the head");
    pair.handle.cancel(1);
    let got = collect(&mut events).await;
    assert!(
        matches!(
            &got[..],
            [Event::Done {
                id: 1,
                reason: FinishReason::Cancelled,
                completion_tokens: 0,
                ..
            }]
        ),
        "{got:?}"
    );
    for (log, rank_calls) in pair.logs.iter().zip(&calls_by_rank) {
        let runs = runs(log);
        assert_eq!(runs.len(), 1, "the first run restored and was cancelled");
        assert!(runs[0].prefill.is_empty() && runs[0].decodes.is_empty());
        assert!(calls(rank_calls).contains(&Call::Restore {
            id: 1,
            planned: LONG_PREFIX,
            got: actual,
        }));
    }
    assert!(
        calls(&calls_by_rank[0])
            .iter()
            .filter(|c| matches!(c, Call::Plan { .. }))
            .count()
            >= 2,
        "planned again after the requeue"
    );
    finish(pair);
}

/// A request that waits in the queue after its restore shrank (a negative priority, the cache's blocks lost), as the
/// tests below set it up: returns the pair and its events; `peer_memory` is rank 1's idle memory.
async fn requeued_after_shrunk_restore(
    peer_memory: &Arc<AtomicU64>,
) -> (Pair, [Calls; 2], Request, UnboundedReceiver<Event>) {
    let actual = 64 * 4096;
    let peer = peer_memory.clone();
    let (pair, calls_by_rank) = start_long_prefix_with(actual, actual as u32, move |m0, m1, _| {
        m0.sample_memory = Some(Box::new(|| Ok(40_000_000_000)));
        m1.sample_memory = Some(Box::new(move || Ok(peer.load(Ordering::Relaxed))));
    });
    let mut warm = greedy_request(1, vec![1; 300_000], 1, vec![]);
    warm.priority = -1;
    let mut events = checked(&pair.handle, warm.clone()).await.events.unwrap();
    assert!(silent(&mut events).await, "no error: it waits at the head");
    (pair, calls_by_rank, warm, events)
}

/// The shrunk request waits queued with its id registered: another request with that id is refused, and the client's
/// cancel ends it. After the budget rises it would have run: here it is cancelled first.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_requeued_request_keeps_its_id_and_can_be_cancelled() {
    let peer_memory = Arc::new(AtomicU64::new(35_000_000_000));
    let (pair, _, warm, mut events) = requeued_after_shrunk_restore(&peer_memory).await;
    let mut dup = pair.handle.submit(greedy_request(1, vec![2; 5], 1, vec![]));
    assert!(
        matches!(&collect(&mut dup).await[..], [Event::Error { id: 1, msg }] if msg.contains("already in use"))
    );
    assert!(silent(&mut events).await, "the original still waits");
    pair.handle.cancel(warm.id);
    assert!(matches!(
        &collect(&mut events).await[..],
        [Event::Done {
            id: 1,
            reason: FinishReason::Cancelled,
            completion_tokens: 0,
            ..
        }]
    ));
    finish(pair);
}

/// The restore shrinks once and the suffix does not fit; the request waits (negative priority), the budget rises
/// at an idle refresh, and it runs: its events are the reference's with the shrunk hit.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_requeued_request_runs_when_the_budget_rises() {
    let peer_memory = Arc::new(AtomicU64::new(35_000_000_000));
    let (pair, calls_by_rank, warm, mut events) = requeued_after_shrunk_restore(&peer_memory).await;
    peer_memory.store(40_000_000_000, Ordering::Relaxed);
    assert_eq!(
        collect(&mut events).await,
        expected_cached(&warm, 64 * 4096)
    );
    for log in &pair.logs {
        let runs = runs(log);
        assert_eq!(runs.len(), 2, "the cancelled first run, then the real one");
        assert!(runs[0].prefill.is_empty() && runs[0].decodes.is_empty());
        assert_eq!(runs[1].restored.len(), 64 * 4096);
        assert_eq!(runs[1].prompt(), warm.prompt);
    }
    assert!(
        calls(&calls_by_rank[0])
            .iter()
            .filter(|c| matches!(c, Call::Plan { .. }))
            .count()
            >= 2,
        "rank 0 planned again after the requeue"
    );
    finish(pair);
}

/// A client cancel that reaches the engine in the same tick the shrunk restore is found (the restore is held until
/// the cancel is queued) wins: the request ends cancelled, is not queued again, and its id is free afterwards.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cancel_during_the_requeue_transition_ends_the_request() {
    let actual = 64 * 4096;
    let (restoring, at_restore) = mpsc::channel();
    let (release, proceed) = mpsc::channel();
    let (pair, _) = start_long_prefix_with(actual, actual as u32, move |_, _, p0| {
        p0.loadable = Box::new(move |_, planned| {
            let _ = restoring.send(());
            let _ = proceed.recv_timeout(WAIT);
            planned as usize
        });
    });
    let mut warm = greedy_request(1, vec![1; 300_000], 1, vec![]);
    warm.priority = -1;
    let mut events = pair.handle.submit(warm.clone());
    at_restore.recv_timeout(WAIT).unwrap();
    pair.handle.cancel(1);
    let mut dup = pair.handle.submit(greedy_request(1, vec![2; 5], 1, vec![]));
    release.send(()).unwrap();
    assert!(matches!(
        &collect(&mut events).await[..],
        [Event::Done {
            id: 1,
            reason: FinishReason::Cancelled,
            ..
        }]
    ));
    assert!(
        matches!(&collect(&mut dup).await[..], [Event::Error { id: 1, msg }] if msg.contains("already in use")),
        "the id was taken until its request ended"
    );
    let again = greedy_request(1, vec![2; 5], 2, vec![]);
    let mut rx = pair.handle.submit(again.clone());
    assert_eq!(collect(&mut rx).await, expected_events(&again, false));
    finish(pair);
}
