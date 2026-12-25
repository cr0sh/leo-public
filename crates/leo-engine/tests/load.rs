//! Rank 0's load telemetry over a real engine pair (loopback TCP, coupled fake models): `load_intervals`,
//! `stream_segments` and the requests' `streams_*` columns. Structure and conservation only, never rates (the fake's
//! step times are noisy).
//!
//! `load_intervals` rows carry no request id and the row capture is process-wide, so this file is its own test
//! binary and its tests run one at a time ([`serial`]).

#[allow(dead_code)]
mod fake;

use std::sync::mpsc;
use std::time::{Duration, Instant};

use fake::pair::{Admission, WAIT, cap, finish, hello, next, start_with};
use fake::{FakeModel, FakePrefix, Op, VOCAB, enqueue};
use leo_engine::{EngineHandle, Event, NoCache, Request, SamplingParams};
use leo_obs::rows::Captured;
use serde_json::Value;
use tokio::sync::mpsc::UnboundedReceiver;

/// One test at a time: the rows they check are the whole process's.
async fn serial() -> tokio::sync::MutexGuard<'static, ()> {
    static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    LOCK.lock().await
}

fn request(id: u64, prompt: Vec<u32>, max_tokens: u32, ignore_eos: bool) -> Request {
    Request {
        id,
        prompt,
        params: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            max_tokens,
            stop_token_ids: vec![],
            logprobs: false,
            top_logprobs: 0,
            ignore_eos,
        },
        priority: 0,
    }
}

fn prompt(id: u64, len: u32) -> Vec<u32> {
    (0..len).map(|i| (i * 7 + id as u32) % VOCAB).collect()
}

/// Submits `reqs` in order, all queued before any admission is awaited.
async fn enqueue_all(h: &EngineHandle, reqs: &[Request]) -> Vec<UnboundedReceiver<Event>> {
    let queued: Vec<_> = reqs.iter().map(|r| enqueue(h, r)).collect();
    let mut rx = Vec::new();
    for q in queued {
        rx.push(q.await);
    }
    rx
}

/// The request's completion tokens (from its `Done`).
async fn done(rx: &mut UnboundedReceiver<Event>) -> u32 {
    while let Some(ev) = next(rx).await {
        match ev {
            Event::Done {
                completion_tokens, ..
            } => return completion_tokens,
            Event::Error { msg, .. } => panic!("{msg}"),
            Event::Token { .. } => {}
        }
    }
    panic!("no Done")
}

/// Waits for `n` tokens.
async fn tokens(rx: &mut UnboundedReceiver<Event>, n: usize) {
    for _ in 0..n {
        assert!(matches!(next(rx).await, Some(Event::Token { .. })));
    }
}

fn table<'a>(all: &'a [Captured], name: &str) -> Vec<&'a Value> {
    all.iter()
        .filter(|c| c.table == name)
        .map(|c| &c.row)
        .collect()
}

fn sum(rows: &[&Value], col: &str) -> u64 {
    rows.iter().map(|r| r[col].as_u64().unwrap()).sum()
}

fn of<'a>(rows: &[&'a Value], id: u64) -> Vec<&'a Value> {
    let id = id.to_string();
    rows.iter()
        .filter(|r| r["request_id"] == id.as_str())
        .copied()
        .collect()
}

/// The invariants every run keeps: reported tokens add up across the tables (rank 0 only: nothing counted twice),
/// every stream's tokens after its first-token tick are in its segments, and each row's load is one the cap allows.
fn check_conservation(all: &[Captured], completions: &[(u64, u32)], cap: u64) {
    let intervals = table(all, "load_intervals");
    let segments = table(all, "stream_segments");
    let requests = table(all, "requests");
    let completed: u64 = completions.iter().map(|&(_, n)| u64::from(n)).sum();
    assert_eq!(
        sum(&intervals, "decode_tokens"),
        completed,
        "{intervals:#?}"
    );
    assert_eq!(
        sum(&segments, "tokens") + sum(&intervals, "startup_tokens"),
        completed
    );
    assert_eq!(sum(&table(all, "decode_blocks"), "tokens"), completed);
    for r in &intervals {
        let (d, p) = (
            r["decoding"].as_u64().unwrap(),
            r["prefilling"].as_u64().unwrap(),
        );
        assert!(d + p >= 1 && d + p <= cap, "{r}");
        assert!(
            r["decode_ticks"].as_u64().unwrap() + r["prefill_ticks"].as_u64().unwrap()
                <= r["ticks"].as_u64().unwrap()
        );
        assert!(r["decode_rows"].as_u64().unwrap() >= r["decode_ticks"].as_u64().unwrap());
        assert!(
            r["wall_ms"].as_f64().unwrap() >= 0.0 && r["rank"] == 0,
            "{r}"
        );
    }
    for r in &segments {
        let d = r["decoding"].as_u64().unwrap();
        assert!(d >= 1 && d <= cap, "{r}");
    }
    for &(id, n) in completions {
        let row = of(&requests, id);
        assert_eq!(row.len(), 1, "request {id}");
        let segs = of(&segments, id);
        if segs.is_empty() {
            assert!(row[0]["streams_max"].is_null(), "{}", row[0]);
        } else {
            let max = segs.iter().map(|r| r["decoding"].as_u64().unwrap()).max();
            assert_eq!(row[0]["streams_max"].as_u64(), max, "request {id}");
            assert!(
                n >= 2,
                "request {id}: a segment needs a token after the first"
            );
        }
    }
}

/// Staggered plain requests at a cap of 3 (a fourth queues), one cancelled mid-decode: the tables conserve the
/// tokens, the live streams stay within the cap and every stream's speed is cut on its load.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn staggered_streams_conserve_tokens_and_stay_within_the_cap() {
    let _serial = serial().await;
    let rows = leo_obs::rows::capture();
    let (m0, m1) = FakeModel::pair();
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, cap(3));
    let reqs: Vec<Request> = (1..=4)
        .map(|id| request(id, prompt(id, 9), 400, true))
        .collect();
    let mut rx1 = enqueue(&pair.handle, &reqs[0]).await;
    tokens(&mut rx1, 5).await;
    let mut rx2 = enqueue(&pair.handle, &reqs[1]).await;
    tokens(&mut rx2, 3).await;
    let mut rx3 = enqueue(&pair.handle, &reqs[2]).await;
    let mut rx4 = enqueue(&pair.handle, &reqs[3]).await;
    tokens(&mut rx3, 2).await;
    pair.handle.cancel(2);
    let mut completions = Vec::new();
    for (id, rx) in [(1, &mut rx1), (2, &mut rx2), (3, &mut rx3), (4, &mut rx4)] {
        completions.push((id, done(rx).await));
    }
    finish(pair);
    let all = rows.take();
    // The tokens each client saw before its Done: 5, 3, 2 and 0 were read above.
    let seen: Vec<u32> = completions.iter().map(|&(_, n)| n).collect();
    assert_eq!((seen[0], seen[2], seen[3]), (400, 400, 400));
    assert!(
        seen[1] >= 3 && seen[1] < 400,
        "cancelled after {} tokens",
        seen[1]
    );
    check_conservation(&all, &completions, 3);
    let intervals = table(&all, "load_intervals");
    let counts: std::collections::BTreeSet<u64> = intervals
        .iter()
        .map(|r| r["decoding"].as_u64().unwrap())
        .collect();
    assert!(counts.contains(&1) && counts.contains(&3), "{counts:?}");
    assert_eq!(sum(&intervals, "prefill_tokens"), 4 * 8);
    // Startup: one token per plain stream (its first-token tick reports one).
    assert_eq!(sum(&intervals, "startup_tokens"), 4);
    let segments = table(&all, "stream_segments");
    assert!(of(&segments, 2).iter().any(|r| r["closed_by"] == "cancel"));
    assert!(of(&segments, 1).iter().any(|r| r["decoding"] == 1));
}

/// DSpark streams (batched cycles): a cycle's tokens count once each; the first cycle's are startup tokens.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn speculative_streams_count_each_reported_token_once() {
    let _serial = serial().await;
    let rows = leo_obs::rows::capture();
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.spec, m1.spec) = (true, true);
    (m0.max_spec_batch, m1.max_spec_batch) = (4, 4);
    let admission = Admission {
        dspark_batch_from: Some(2),
        ..cap(3)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    let reqs: Vec<Request> = (1..=3)
        .map(|id| request(id, prompt(id, 6), 30, true))
        .collect();
    let mut rx = enqueue_all(&pair.handle, &reqs).await;
    let mut completions = Vec::new();
    for (r, rx) in reqs.iter().zip(&mut rx) {
        completions.push((r.id, done(rx).await));
    }
    finish(pair);
    let all = rows.take();
    check_conservation(&all, &completions, 3);
    assert!(completions.iter().all(|&(_, n)| n == 30));
    let startup = sum(&table(&all, "load_intervals"), "startup_tokens");
    assert!(startup >= 3, "{startup}");
}

/// Prefill rows: a prefix hit counts its computed suffix and replay, not its restored tokens; a batched pass counts
/// each tail; a request cancelled mid-prefill counts the slices it ran. Each fully prefilled request's rows add up
/// to its `computed_tokens` − 1.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prefill_rows_are_the_computed_ones() {
    let _serial = serial().await;
    // A hit (12 of 19 context tokens restored, 2 replayed) then a cold request.
    let rows = leo_obs::rows::capture();
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.replay, m1.replay) = (2, 2);
    let (mut p0, p1) = FakePrefix::pair(&m0, &m1);
    p0.plan_tokens = Box::new(|ctx| if ctx[0] == 1 { 12 } else { 0 });
    let pair = start_with(hello(), hello(), m0, m1, p0, p1, cap(1));
    let hit = request(1, prompt(1, 20), 4, true);
    let cold = request(2, prompt(2, 20), 4, true);
    let mut c = Vec::new();
    for r in [&hit, &cold] {
        let mut rx = enqueue(&pair.handle, r).await;
        c.push((r.id, done(&mut rx).await));
    }
    finish(pair);
    let all = rows.take();
    check_conservation(&all, &c, 1);
    let requests = table(&all, "requests");
    let computed: u64 = [1, 2]
        .iter()
        .map(|&id| of(&requests, id)[0]["computed_tokens"].as_u64().unwrap() - 1)
        .sum();
    let intervals = table(&all, "load_intervals");
    assert_eq!(computed, (20 - 12 + 2 - 1) + 19);
    assert_eq!(sum(&intervals, "prefill_tokens"), computed);

    // A batched pass of three short tails, held until all three are queued.
    let rows = leo_obs::rows::capture();
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.max_prefill_batch, m1.max_prefill_batch) = (8, 8);
    (m0.chunk, m1.chunk) = (8, 8);
    let (started, start_rx) = mpsc::channel();
    let (release, proceed) = mpsc::channel::<()>();
    m0.prefill_gate = Some(Box::new(move || {
        started.send(()).unwrap();
        proceed.recv_timeout(WAIT).unwrap();
    }));
    let admission = Admission {
        prefill_batch: Some((2, 8)),
        ..cap(4)
    };
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission);
    let first = request(1, prompt(1, 20), 4, true);
    let first = enqueue(&pair.handle, &first);
    start_rx.recv_timeout(WAIT).unwrap();
    let tails: Vec<Request> = (2..=4)
        .map(|id| request(id, prompt(id, 3), 4, true))
        .collect();
    let tails: Vec<_> = tails.iter().map(|r| enqueue(&pair.handle, r)).collect();
    release.send(()).unwrap();
    let mut rx = vec![first.await];
    for tail in tails {
        rx.push(tail.await);
    }
    let mut c = Vec::new();
    for (id, rx) in (1..=4).zip(&mut rx) {
        c.push((id, done(rx).await));
    }
    let ops = pair.ops[0].lock().unwrap().clone();
    finish(pair);
    assert!(
        ops.iter().any(|o| matches!(o, Op::PrefillBatch { .. })),
        "{ops:?}"
    );
    let all = rows.take();
    check_conservation(&all, &c, 4);
    assert_eq!(
        sum(&table(&all, "load_intervals"), "prefill_tokens"),
        19 + 3 * 2
    );

    // A long prompt cancelled after its first slice, beside a decoding stream.
    let rows = leo_obs::rows::capture();
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.prefill_delay, m1.prefill_delay) = (Duration::from_millis(30), Duration::from_millis(30));
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, cap(2));
    let short = request(1, vec![3, 3, 3], 400, true);
    let mut rs = enqueue(&pair.handle, &short).await;
    tokens(&mut rs, 1).await;
    let long = request(2, prompt(2, 41), 10, true);
    let mut rl = enqueue(&pair.handle, &long).await;
    let deadline = Instant::now() + WAIT;
    while !pair.ops[0]
        .lock()
        .unwrap()
        .iter()
        .any(|o| matches!(o, Op::Prefill { run: 1, .. }))
    {
        assert!(Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    pair.handle.cancel(2);
    let c = vec![(1, done(&mut rs).await), (2, done(&mut rl).await)];
    let ops = pair.ops[0].lock().unwrap().clone();
    finish(pair);
    let ran: usize = ops
        .iter()
        .map(|o| match o {
            Op::Prefill { tokens, .. } => *tokens,
            _ => 0,
        })
        .sum();
    let all = rows.take();
    let intervals = table(&all, "load_intervals");
    assert_eq!(c[1].1, 0);
    assert_eq!(sum(&intervals, "prefill_tokens"), ran as u64);
    assert!(ran > 2 && ran < 2 + 40, "{ran}");
    check_conservation(&all, &c, 2);
    assert!(
        table(&all, "stream_segments")
            .iter()
            .all(|r| r["request_id"] == "1")
    );
    assert!(of(&table(&all, "requests"), 2)[0]["streams_max"].is_null());
}

/// Idle time between two waves of requests is in no interval: the rows' wall time adds up to less than the elapsed
/// time minus the gap, and no row ends inside the gap but the last of the first wave.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn idle_time_between_waves_is_in_no_interval() {
    let _serial = serial().await;
    let rows = leo_obs::rows::capture();
    let (m0, m1) = FakeModel::pair();
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, cap(2));
    let t0 = Instant::now();
    let mut c = Vec::new();
    for wave in [[1, 2], [3, 4]] {
        let reqs: Vec<Request> = wave
            .iter()
            .map(|&id| request(id, prompt(id, 6), 20, true))
            .collect();
        let mut rx = enqueue_all(&pair.handle, &reqs).await;
        for (r, rx) in reqs.iter().zip(&mut rx) {
            c.push((r.id, done(rx).await));
        }
        if wave[0] == 1 {
            tokio::time::sleep(Duration::from_millis(400)).await;
        }
    }
    finish(pair);
    let elapsed = t0.elapsed().as_secs_f64() * 1e3;
    let all = rows.take();
    check_conservation(&all, &c, 2);
    let intervals = table(&all, "load_intervals");
    let busy: f64 = intervals
        .iter()
        .map(|r| r["wall_ms"].as_f64().unwrap())
        .sum();
    assert!(busy < elapsed - 400.0, "busy {busy} ms of {elapsed} ms");
    assert!(
        intervals
            .iter()
            .all(|r| r["wall_ms"].as_f64().unwrap() < 400.0),
        "{intervals:#?}"
    );
}
