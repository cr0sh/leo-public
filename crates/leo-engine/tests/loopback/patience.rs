//! Requests that do not fit in memory even alone and wait for it. The prices are those of `CALIBRATION`: a 10-row request
//! with 5 tokens of output needs 115, 87, 69 or 51 under the limits 90, 60, 40 and 20.

use std::sync::atomic::AtomicBool;

use leo_engine::{GaveUp, Patience, Refusal, Submission};
use leo_obs::request::Ctx;
use serde_json::Value;

use super::*;

/// More than any test here has.
const MOST: u64 = 1_000;

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

fn patient(memory: Ledger, wait: Duration) -> Admission {
    Admission {
        memory,
        patience: Some(Patience { wait, most: MOST }),
        ..cap(4)
    }
}

/// What two Macs with the same memory were asked to do.
struct Macs {
    /// What their idle samples count, released pages included.
    available: Arc<AtomicU64>,
    trims: [Arc<Mutex<Vec<u64>>>; 2],
    limits: [Arc<Mutex<Vec<u64>>>; 2],
}

impl Macs {
    fn trims(&self) -> Vec<u64> {
        let [zero, one] = [0, 1].map(|rank| self.trims[rank].lock().unwrap().clone());
        assert_eq!(zero, one, "both ranks alike");
        zero
    }

    /// The cache limit of the first tick.
    fn first_limit(&self) -> u64 {
        let [zero, one] = [0, 1].map(|rank| self.limits[rank].lock().unwrap()[0]);
        assert_eq!(zero, one, "both ranks alike");
        zero
    }
}

/// Two models whose samples count `available`, but miss the pages a trim released in the first `late` samples after it.
fn macs(available: u64, late: u32) -> (FakeModel, FakeModel, Macs) {
    let (mut m0, mut m1) = FakeModel::pair();
    let available = Arc::new(AtomicU64::new(available));
    for m in [&mut m0, &mut m1] {
        let away = Arc::new(Mutex::new((0, 0)));
        let (counted, missing) = (available.clone(), away.clone());
        m.on_trim = Some(Box::new(move |released| {
            *away.lock().unwrap() = (released, late)
        }));
        m.sample_memory = Some(Box::new(move || {
            let mut missing = missing.lock().unwrap();
            let bytes = if missing.1 > 0 { missing.0 } else { 0 };
            missing.1 = missing.1.saturating_sub(1);
            Ok(counted.load(Ordering::Relaxed) - bytes)
        }));
    }
    let macs = Macs {
        available,
        trims: [m0.trims.clone(), m1.trims.clone()],
        limits: [m0.limits.clone(), m1.limits.clone()],
    };
    (m0, m1, macs)
}

fn start_macs(m0: FakeModel, m1: FakeModel, admission: Admission) -> Pair {
    start_with(hello(), hello(), m0, m1, NoCache, NoCache, admission)
}

/// A context whose row carries the request's id, as the server's does.
fn ctx(id: u64) -> Ctx {
    let ctx = Ctx::new(tracing::Span::none(), "test");
    ctx.update(|r| r.request_id = id.to_string());
    ctx
}

async fn asked(handle: &EngineHandle, r: &Request) -> Submission {
    let submission = handle.submit_checked(r.clone(), ctx(r.id));
    timeout(WAIT, submission).await.unwrap()
}

/// [`asked`] and served to its end.
async fn served(handle: &EngineHandle, r: &Request) {
    let mut events = asked(handle, r).await.events.unwrap();
    let events = timeout(WAIT, collect(&mut events)).await.unwrap();
    assert_eq!(events, expected_events(r, false));
}

async fn refused(handle: &EngineHandle, r: &Request) -> Refusal {
    asked(handle, r).await.events.unwrap_err()
}

/// The one `requests` row of `id`.
fn row(rows: &leo_obs::rows::Capture, id: u64) -> Value {
    let mut rows = rows.take_table("requests");
    rows.retain(|r| r["request_id"] == id.to_string().as_str());
    assert_eq!(rows.len(), 1, "{rows:?}");
    rows.remove(0)
}

fn memory_wait_ms(row: &Value) -> f64 {
    row["memory_wait_ms"].as_f64().unwrap()
}

/// A full MLX cache holds the memory the request needs. No lower limit fits, since what it would release is not counted.
/// Without patience the request is refused at once, as ever. With it both ranks trim to the largest limit that is enough,
/// and the request runs under that one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_full_cache_is_trimmed_for_a_request_that_fits_without_it() {
    let r = rows_request(1, 10, 5);
    for (available, limit) in [(100, 60), (80, 40), (60, 20)] {
        let memory = calibrated_ledger(available, 90);
        let (m0, m1, macs) = self::macs(available, 0);
        let pair = start_macs(m0, m1, patient(memory, Duration::ZERO));
        let refusal = refused(&pair.handle, &r).await;
        assert_eq!(refusal.gave_up, None);
        let text = refusal.to_string();
        let end = "; retry later if memory frees, or shorten the request";
        assert!(text.ends_with(end), "{text}");
        finish(pair);
        assert!(macs.trims().is_empty());

        let (m0, m1, macs) = self::macs(available, 0);
        let pair = start_macs(m0, m1, patient(memory, ms(3_000)));
        let started = Instant::now();
        served(&pair.handle, &r).await;
        assert!(started.elapsed() < ms(900), "it waited for a sample");
        finish(pair);
        assert_eq!(macs.trims(), [limit]);
        assert_eq!(macs.first_limit(), limit);
    }
}

/// A cold prompt past the envelope on a server whose cache is full. The old pricing asks 100 + 71 + 72; the step at the limit of 20
/// asks 20 + 30 + 72 = 122 of the 192 there are, 70 of which the cache above that limit holds. Both ranks trim to 20, and the
/// prompt runs once the pages count again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_full_cache_is_trimmed_for_a_cold_prompt_past_the_envelope() {
    const STEP: &[DeepStep] = &[DeepStep {
        rows: usize::MAX,
        end: 70,
        growth: [None, None, None, Some(30)],
    }];
    const LONG: Calibration = Calibration {
        deep: STEP,
        ..CALIBRATION
    };
    for (available, wait, trims) in [(191, 3_000, &[20][..]), (191, 0, &[]), (192, 3_000, &[])] {
        let mut memory = calibrated_ledger(available, 90);
        memory.guard.calibration = Some(&LONG);
        let (m0, m1, macs) = self::macs(available, 1);
        let pair = start_macs(m0, m1, patient(memory, ms(wait)));
        let r = rows_request(48_020, 71, 1);
        if wait == 0 {
            let r = refused(&pair.handle, &r).await;
            assert_eq!((r.need(), r.budget), (122, 121), "{r}");
        } else {
            served(&pair.handle, &r).await;
            assert_eq!(macs.first_limit(), 20);
        }
        finish(pair);
        assert_eq!(macs.trims(), trims);
    }
}

/// The pages a trim releases are missing in the sample right after it. The request waits for the next one, without another
/// trim.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_waits_until_the_trimmed_pages_are_counted() {
    let (m0, m1, macs) = self::macs(100, 1);
    let pair = start_macs(m0, m1, patient(calibrated_ledger(100, 90), ms(3_000)));
    let rows = leo_obs::rows::capture();
    let r = rows_request(48_001, 10, 5);
    served(&pair.handle, &r).await;
    finish(pair);
    assert_eq!(macs.trims(), [60]);
    assert_eq!(macs.first_limit(), 60);
    let row = row(&rows, r.id);
    let waited = memory_wait_ms(&row);
    assert!((900.0..2_500.0).contains(&waited), "{row}");
    assert!(row["queue_ms"].as_f64().unwrap() >= waited, "{row}");
}

/// A small request arrives after a trim for a large one, while the released pages are missing. It would have fitted before
/// the trim (110 at 90) and does not now, with 80 counted (82 at 60). It waits for the pages like the large one, and both are
/// served.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_small_request_right_after_a_trim_waits_for_the_pages_too() {
    let memory = calibrated_ledger(110, 90);
    let (large, small) = (rows_request(48_008, 10, 5), rows_request(48_009, 9, 1));
    assert!(memory.check(10, 5).is_err());
    assert!(memory.check(9, 1).is_ok());
    let (m0, m1, macs) = self::macs(110, 1);
    let pair = start_macs(m0, m1, patient(memory, ms(3_000)));
    let rows = leo_obs::rows::capture();
    let waiting = fake::queued(pair.handle.submit_checked(large.clone(), ctx(large.id)));
    while macs.trims[1].lock().unwrap().is_empty() {
        tokio::time::sleep(ms(1)).await;
    }
    served(&pair.handle, &small).await;
    let mut events = waiting.await.events.unwrap();
    assert_eq!(collect(&mut events).await, expected_events(&large, false));
    finish(pair);
    assert_eq!(macs.trims(), [60]);
    let rows = rows.take_table("requests");
    for id in [large.id, small.id] {
        let name = id.to_string();
        let row = rows.iter().find(|r| r["request_id"] == name.as_str());
        let waited = memory_wait_ms(row.unwrap());
        assert!((500.0..2_500.0).contains(&waited), "{id}: {waited}");
    }
}

/// Without a calibration the cache limit is not managed, so there is nothing to trim to. The urgent request fails the cold
/// check of its prompt (20 fixed + 100), but fits by what it may hold in a context of 8 (20 + 64 + 20).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nothing_is_trimmed_without_a_calibration() {
    let mut memory = small_context(110);
    memory.guard.cache = 50;
    let (mut m0, m1, macs) = self::macs(110, 0);
    let (prefilling, busy) = mpsc::channel();
    let (release, gated) = mpsc::channel();
    m0.prefill_gate = Some(Box::new(move || {
        prefilling.send(()).unwrap();
        gated.recv_timeout(WAIT).unwrap();
    }));
    let admission = Admission {
        cap: 1,
        ..patient(memory, ms(3_000))
    };
    let pair = start_macs(m0, m1, admission);
    let (running, mut urgent) = (rows_request(1, 4, 1), rows_request(2, 10, 1));
    urgent.priority = -1;
    let mut first = pair.handle.submit(running.clone());
    busy.recv_timeout(WAIT).unwrap();
    let waiting = enqueue(&pair.handle, &urgent);
    // The next sample is due when the first request ends. The urgent one has a plan by then.
    tokio::time::sleep(ms(1_050)).await;
    release.send(()).unwrap();
    assert_eq!(collect(&mut first).await, expected_events(&running, false));
    let mut events = waiting.await;
    assert_eq!(collect(&mut events).await, expected_events(&urgent, false));
    finish(pair);
    assert!(macs.trims().is_empty());
}

/// Another program held the memory and ends: nothing of the server's is in the way, so nothing is trimmed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_waits_out_a_shortage_that_passes() {
    let (m0, m1, macs) = self::macs(40, 0);
    let pair = start_macs(m0, m1, patient(calibrated_ledger(40, 0), ms(3_000)));
    let r = rows_request(1, 10, 5);
    let submission = asked(&pair.handle, &r);
    let passes = async {
        tokio::time::sleep(ms(200)).await;
        macs.available.store(200, Ordering::Relaxed);
    };
    let (submission, ()) = tokio::join!(submission, passes);
    let events = collect(&mut submission.events.unwrap()).await;
    assert_eq!(events, expected_events(&r, false));
    finish(pair);
    assert!(macs.trims().is_empty());
}

/// A shortage that stays: the request is refused when its time is up, with the same numbers and why. The cache stays as it
/// is, since even the smallest limit would not be enough. A request nobody waits on at admission ends with the same text.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_shortage_that_stays_refuses_the_request_when_its_time_is_up() {
    let (m0, m1, macs) = self::macs(40, 0);
    let pair = start_macs(m0, m1, patient(calibrated_ledger(40, 90), ms(600)));
    let rows = leo_obs::rows::capture();
    let r = rows_request(48_002, 10, 5);
    let mut plain = pair.handle.submit(rows_request(48_003, 10, 5));
    let refusal = refused(&pair.handle, &r).await;
    assert_eq!(refusal.gave_up, Some(GaveUp::After(1)));
    let text = refusal.to_string();
    assert!(text.contains("it waited 1 s for memory"), "{text}");
    assert!(text.contains("retry later"), "{text}");
    let events = collect(&mut plain).await;
    assert!(
        matches!(&events[..], [Event::Error { msg, .. }] if msg.contains("it waited 1 s for memory")),
        "{events:?}"
    );
    finish(pair);
    assert!(macs.trims().is_empty());
    let row = row(&rows, r.id);
    assert!((600.0..2_000.0).contains(&memory_wait_ms(&row)), "{row}");
    assert_eq!(row["queue_ms"], 0.0, "it never started");
}

/// What can never fit does not wait: too much for all the memory there is, or longer than the context.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_that_can_never_fit_is_refused_at_once() {
    // 124 of KV, 20 of cache and 16 of growth: 160 at least.
    let r = rows_request(48_004, 64, 60);
    for (most, context_tokens, gave_up, says) in [
        (159, 1_000_000, Some(GaveUp::Never), "nothing else running"),
        (MOST, 60, None, "exceeds the model's context"),
    ] {
        let (m0, m1, macs) = self::macs(150, 0);
        let mut admission = patient(calibrated_ledger(150, 90), ms(10_000));
        admission.memory.context_tokens = context_tokens;
        admission.patience = Some(Patience {
            wait: ms(10_000),
            most,
        });
        if context_tokens == 60 {
            admission.memory.guard.available = 50;
            macs.available.store(50, Ordering::Relaxed);
        }
        let pair = start_macs(m0, m1, admission);
        let rows = leo_obs::rows::capture();
        let started = Instant::now();
        let refusal = refused(&pair.handle, &r).await;
        assert!(started.elapsed() < ms(900));
        assert_eq!(refusal.gave_up, gave_up);
        let text = refusal.to_string();
        assert!(
            text.contains(says) && text.contains("retrying cannot help"),
            "{text}"
        );
        finish(pair);
        assert!(macs.trims().is_empty());
        assert_eq!(memory_wait_ms(&row(&rows, r.id)), 0.0);
    }
}

/// A client that leaves while its request waits takes it along, and so does a cancel: the engine ends without them long
/// before their time is up. Rank 1 never hears of either.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_whose_client_leaves_stops_waiting() {
    let (m0, m1, macs) = self::macs(40, 0);
    let pair = start_macs(m0, m1, patient(calibrated_ledger(40, 0), ms(30_000)));
    let rows = leo_obs::rows::capture();
    let (gone, cancelled) = (rows_request(48_005, 10, 5), rows_request(48_006, 10, 5));
    {
        let left = fake::queued(pair.handle.submit_checked(gone.clone(), ctx(gone.id)));
        let cancel = fake::queued(
            pair.handle
                .submit_checked(cancelled.clone(), ctx(cancelled.id)),
        );
        tokio::time::sleep(ms(150)).await;
        drop(left);
        pair.handle.cancel(cancelled.id);
        let events = collect(&mut cancel.await.events.unwrap()).await;
        assert!(
            matches!(
                events[..],
                [Event::Done {
                    reason: FinishReason::Cancelled,
                    ..
                }]
            ),
            "{events:?}"
        );
    }
    let small = rows_request(1, 1, 1);
    served(&pair.handle, &small).await;
    let log = pair.logs[1].clone();
    let started = Instant::now();
    finish(pair);
    assert!(started.elapsed() < ms(2_000));
    assert_eq!(runs(&log).len(), 1, "only the small one ran");
    assert!(macs.trims().is_empty());
    let rows = rows.take_table("requests");
    for id in [gone.id, cancelled.id] {
        let name = id.to_string();
        let row = rows.iter().find(|r| r["request_id"] == name.as_str());
        let waited = memory_wait_ms(row.unwrap());
        assert!((100.0..2_000.0).contains(&waited), "{id}: {waited}");
    }
}

/// Small requests pass a large one that waits, and overlap, so the engine is never idle by itself. After half its patience
/// nothing behind the large one starts until the engine was idle once: its sample finds the memory another program gave up.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn requests_that_pass_a_waiting_one_do_not_keep_it_from_its_sample() {
    let (mut m0, mut m1, macs) = self::macs(60, 0);
    (m0.prefill_delay, m1.prefill_delay) = (ms(20), ms(20));
    let pair = start_macs(m0, m1, patient(calibrated_ledger(60, 0), ms(2_000)));
    // Two small ones fit at once (40 + 4 or 5 each and 1), the large one needs 81.
    let (open, ended) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    let stop = Arc::new(AtomicBool::new(false));
    let feed = {
        let (handle, open, ended, stop) = (
            pair.handle.clone(),
            open.clone(),
            ended.clone(),
            stop.clone(),
        );
        tokio::spawn(async move {
            for id in 100.. {
                while open.load(Ordering::Relaxed) >= 4 {
                    tokio::time::sleep(ms(1)).await;
                }
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                open.fetch_add(1, Ordering::Relaxed);
                let r = rows_request(id, 2, 2 + (id % 2) as u32);
                let mut events = handle.submit(r.clone());
                let (open, ended) = (open.clone(), ended.clone());
                tokio::spawn(async move {
                    assert_eq!(collect(&mut events).await, expected_events(&r, false));
                    open.fetch_sub(1, Ordering::Relaxed);
                    ended.fetch_add(1, Ordering::Relaxed);
                });
            }
        })
    };
    while ended.load(Ordering::Relaxed) == 0 {
        tokio::time::sleep(ms(1)).await;
    }
    macs.available.store(200, Ordering::Relaxed);
    let (before, started) = (ended.load(Ordering::Relaxed), Instant::now());
    let large = rows_request(1, 40, 5);
    let submission = asked(&pair.handle, &large).await;
    let (waited, passed) = (started.elapsed(), ended.load(Ordering::Relaxed) - before);
    let events = submission.events.unwrap_or_else(|r| panic!("{r}"));
    assert_eq!(
        collect(&mut { events }).await,
        expected_events(&large, false)
    );
    stop.store(true, Ordering::Relaxed);
    feed.await.unwrap();
    while open.load(Ordering::Relaxed) > 0 {
        tokio::time::sleep(ms(1)).await;
    }
    finish(pair);
    assert!(passed >= 10, "{passed} passed in {waited:?}");
    assert!(waited < ms(1_900), "{waited:?}");
}

/// A request that waits while another runs gets a sample as soon as the engine is idle, not only when the next is due.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_waiting_request_gets_its_sample_when_the_running_one_ends() {
    let (mut m0, m1, macs) = self::macs(60, 0);
    let (prefilling, busy) = mpsc::channel();
    let (release, gated) = mpsc::channel();
    m0.prefill_gate = Some(Box::new(move || {
        prefilling.send(()).unwrap();
        gated.recv_timeout(WAIT).unwrap();
    }));
    let started = Instant::now();
    let pair = start_macs(m0, m1, patient(calibrated_ledger(60, 0), ms(3_000)));
    let running = rows_request(1, 3, 2);
    let mut events = pair.handle.submit(running.clone());
    busy.recv_timeout(WAIT).unwrap();
    let large = rows_request(2, 40, 5);
    let waiting = fake::queued(pair.handle.submit_checked(large.clone(), ctx(2)));
    macs.available.store(200, Ordering::Relaxed);
    tokio::time::sleep(ms(100)).await;
    release.send(()).unwrap();
    assert_eq!(collect(&mut events).await, expected_events(&running, false));
    let mut events = waiting.await.events.unwrap();
    assert!(started.elapsed() < ms(900), "{:?}", started.elapsed());
    assert_eq!(collect(&mut events).await, expected_events(&large, false));
    finish(pair);
}

/// A negative priority is accepted at once and waits at the head however long it takes; the cache is trimmed for it too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_cache_is_trimmed_for_an_urgent_request_too() {
    let (m0, m1, macs) = self::macs(100, 0);
    let pair = start_macs(m0, m1, patient(calibrated_ledger(100, 90), ms(600)));
    let mut r = rows_request(1, 10, 5);
    r.priority = -1;
    let mut events = asked(&pair.handle, &r).await.events.unwrap();
    let events = timeout(ms(3_000), collect(&mut events)).await.unwrap();
    assert_eq!(events, expected_events(&r, false));
    finish(pair);
    assert_eq!(macs.trims(), [60]);
}

/// A request was accepted, but when its turn comes the budget has fallen and it no longer fits alone. It waits then, instead
/// of failing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_accepted_request_waits_when_the_budget_falls_before_its_turn() {
    let (mut m0, m1, macs) = self::macs(100, 0);
    let (prefilling, busy) = mpsc::channel();
    let (release, gated) = mpsc::channel();
    m0.prefill_gate = Some(Box::new(move || {
        prefilling.send(()).unwrap();
        gated.recv_timeout(WAIT).unwrap();
    }));
    let admission = Admission {
        cap: 1,
        ..patient(calibrated_ledger(100, 0), ms(3_000))
    };
    let pair = start_macs(m0, m1, admission);
    let rows = leo_obs::rows::capture();
    let (first, r) = (rows_request(1, 10, 5), rows_request(48_007, 10, 5));
    let mut running = pair.handle.submit(first.clone());
    busy.recv_timeout(WAIT).unwrap();
    let waiting = fake::queued(pair.handle.submit_checked(r.clone(), ctx(r.id)));
    macs.available.store(40, Ordering::Relaxed);
    // The next sample is due when the first request ends.
    tokio::time::sleep(ms(1_050)).await;
    release.send(()).unwrap();
    assert_eq!(collect(&mut running).await, expected_events(&first, false));
    // Accepted beside the running one, whose budget is frozen.
    let mut events = waiting.await.events.unwrap();
    tokio::time::sleep(ms(100)).await;
    assert!(events.try_recv().is_err());
    macs.available.store(100, Ordering::Relaxed);
    assert_eq!(collect(&mut events).await, expected_events(&r, false));
    finish(pair);
    let row = row(&rows, r.id);
    // The time behind the first request is queueing, not waiting for memory.
    let waited = memory_wait_ms(&row);
    assert!((500.0..1_500.0).contains(&waited), "{row}");
    assert!(row["queue_ms"].as_f64().unwrap() >= waited + 900.0, "{row}");
}

/// A waiting request is planned again on each new sample: the prefix cache holds more of it by then (40 is enough for the
/// 36 that two uncached rows need).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_waiting_request_is_judged_with_the_prefix_cache_of_the_moment() {
    let (m0, m1, _macs) = self::macs(40, 0);
    let (mut p0, p1) = FakePrefix::pair(&m0, &m1);
    let plans = AtomicU64::new(0);
    p0.plan_tokens = Box::new(move |_| 8 * plans.fetch_add(1, Ordering::Relaxed).min(1) as u32);
    let admission = patient(calibrated_ledger(40, 0), ms(3_000));
    let pair = start_with(hello(), hello(), m0, m1, p0, p1, admission);
    let r = rows_request(1, 10, 5);
    let mut events = asked(&pair.handle, &r).await.events.unwrap();
    let events = collect(&mut events).await;
    assert!(
        matches!(
            events.last(),
            Some(Event::Done {
                cached_tokens: 8,
                ..
            })
        ),
        "{events:?}"
    );
    finish(pair);
}

/// Rank 1 takes the trim but does not answer. The budget is the careful one then, without the trimmed pages: the next
/// request runs at 60, where the stale budget would allow 90. The trim is not repeated, and the one that waits is refused.
#[tokio::test]
async fn a_trim_without_an_answer_leaves_the_careful_budget() {
    let (handle, inbox) =
        leo_engine::channel(NonZeroUsize::new(4).unwrap(), calibrated_ledger(100, 90));
    let inbox = inbox.with_patience(Patience {
        wait: ms(1_000),
        most: MOST,
    });
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (peer, _) = listener.accept().unwrap();
    let (leader_done, leader_result) = mpsc::channel();
    let leader = std::thread::spawn(move || {
        let mut model = FakeModel::solo();
        model.idle_cache = 90;
        model.sample_memory = Some(Box::new(|| Ok(100)));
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
        let (mut trims, mut limits) = (vec![], vec![]);
        loop {
            match conn.recv::<Control>().unwrap() {
                Recv::Msg(Control::SampleMemory { id, trim, .. }) => {
                    if trim > 0 {
                        trims.push(trim);
                    }
                    if trims.is_empty() {
                        let report = MemoryReport {
                            id,
                            available: 100,
                            steady: 0,
                            cache: 90,
                            prefix_free: 0,
                        };
                        conn.send(&Report::Memory(report)).unwrap();
                    }
                }
                Recv::Msg(Control::Tick(t)) => limits.extend(t.admit.iter().map(|_| t.cache_limit)),
                Recv::Msg(Control::Shutdown) => return (trims, limits),
                other => panic!("unexpected control: {other:?}"),
            }
        }
    });
    let refusal = refused(&handle, &rows_request(1, 10, 5)).await;
    assert!(
        matches!(refusal.gave_up, Some(GaveUp::After(_))),
        "{refusal}"
    );
    served(&handle, &rows_request(2, 2, 2)).await;
    drop(handle);
    result(&leader_result, "rank 0").unwrap();
    leader.join().unwrap();
    assert_eq!(follower.join().unwrap(), (vec![60], vec![60]));
}
