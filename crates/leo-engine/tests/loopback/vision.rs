use std::net::Shutdown;
use std::task::{Poll, Waker};

use fake::{ImageSlice, queued};
use leo_engine::CheckedSubmit;
use leo_engine::control::hello_leader;
use leo_engine::vision::{
    ImageLayout, ImageRequest, ImageSpan, ImageSpans, MAX_IMAGE_ROWS, MAX_LIVE_IMAGE_BYTES,
    ProjectedRows, ROW_BYTES, ROWS_NEEDED, is_rows_needed,
};
use leo_obs::request::Ctx;

use super::*;

pub(super) const IMAGE: u32 = 129_264;
const BUDGET: usize = MAX_LIVE_IMAGE_BYTES as usize;

fn image_pair() -> (FakeModel, FakeModel) {
    let (mut m0, mut m1) = FakeModel::pair();
    (m0.image_token, m1.image_token) = (Some(IMAGE), Some(IMAGE));
    (m0.spec, m1.spec) = (true, true);
    (m0.max_batch, m1.max_batch) = (4, 4);
    (m0.max_spec_batch, m1.max_spec_batch) = (4, 4);
    (m0.max_prefill_batch, m1.max_prefill_batch) = (4, 4);
    (m0, m1)
}

pub(super) fn projected(ctx: u32, spans: &[(u32, u32, u8)], capacity: usize) -> ImageSpans {
    let layout = ImageLayout::new(
        ctx,
        spans
            .iter()
            .map(|&(start, rows, seed)| ImageSpan {
                start,
                rows,
                identity: [seed; 32],
            })
            .collect(),
    )
    .unwrap();
    let payloads = spans
        .iter()
        .map(|&(_, rows, seed)| {
            let len = rows as usize * ROW_BYTES;
            let mut bytes = Vec::with_capacity(len.max(capacity));
            bytes.extend(
                (0..len).map(|i| seed.wrapping_add((i / 2) as u8) ^ ((i % 2) as u8 * 0x80)),
            );
            ProjectedRows::new(rows, bytes).unwrap()
        })
        .collect();
    ImageSpans::new(layout, payloads).unwrap()
}

pub(super) fn request(id: u64) -> Request {
    greedy_request(id, vec![IMAGE, 7], 1, vec![])
}

pub(super) fn submit(handle: &EngineHandle, req: Request, images: ImageSpans) -> CheckedSubmit<'_> {
    submit_request(handle, req, ImageRequest::full(images))
}

fn submit_request(handle: &EngineHandle, req: Request, images: ImageRequest) -> CheckedSubmit<'_> {
    handle.submit_image_checked(req, images, Ctx::new(tracing::Span::none(), "test"))
}

async fn submitted(future: CheckedSubmit<'_>) -> UnboundedReceiver<Event> {
    timeout(WAIT, future)
        .await
        .expect("standalone admission timed out")
        .events
        .unwrap()
}

fn enqueued(mut future: CheckedSubmit<'_>) -> CheckedSubmit<'_> {
    assert!(matches!(
        future
            .as_mut()
            .poll(&mut std::task::Context::from_waker(Waker::noop())),
        Poll::Pending
    ));
    future
}

async fn error(mut events: UnboundedReceiver<Event>, id: u64, want: &str) {
    let Some(Event::Error { id: actual, msg }) = next(&mut events).await else {
        panic!("request {id}: expected terminal error {want:?}")
    };
    assert_eq!(actual, id);
    assert!(msg.contains(want), "{msg:?} does not contain {want:?}");
    assert_eq!(next(&mut events).await, None);
}

async fn cancelled(mut events: UnboundedReceiver<Event>, id: u64) {
    assert_eq!(
        collect(&mut events).await,
        [Event::Done {
            id,
            reason: FinishReason::Cancelled,
            prompt_tokens: 2,
            completion_tokens: 0,
            cached_tokens: 0,
        }]
    );
}

// Pause a known number of rank-0 slices at a deterministic tick boundary, not for a timer.
fn gate_prefills(
    model: &mut FakeModel,
    mut count: usize,
) -> (mpsc::Receiver<()>, mpsc::Sender<()>) {
    let (started, at_gate) = mpsc::channel();
    let (resume, release) = mpsc::channel();
    model.prefill_gate_each = Some(Box::new(move || {
        if count > 0 {
            count -= 1;
            started.send(()).unwrap();
            release.recv_timeout(WAIT).unwrap();
        }
    }));
    (at_gate, resume)
}

#[tokio::test]
async fn vision_loopback_identical_rows_and_last_token() {
    let (m0, m1) = image_pair();
    let (mut p0, p1) = FakePrefix::pair(&m0, &m1);
    // A text cache hit still votes/restores. An image prompt is planned with its layout (nothing stored here).
    p0.plan_tokens = Box::new(|_| 1);
    let prefix = [p0.calls.clone(), p1.calls.clone()];
    let pair = start_with(hello(), hello(), m0, m1, p0, p1, spec_batched(4, 2));
    let mut image = request_at(1, vec![2, IMAGE, IMAGE, IMAGE, 5, 6, 7], 5, vec![], 1.0);
    image.params.ignore_eos = true;
    image.params.top_p = 0.95;
    let rows = projected(6, &[(1, 2, 0), (3, 1, 23)], 0);
    let given: Vec<_> = rows
        .iter()
        .map(|(span, rows)| (*span, rows.bytes().to_vec()))
        .collect();
    // Every computed slice gets the whole layout and every provided row (the model clips them).
    let expected_slices = [
        ImageSlice {
            offset: 0,
            replay: false,
            tokens: image.prompt[..4].to_vec(),
            layout: rows.spans().to_vec(),
            rows: given.clone(),
        },
        ImageSlice {
            offset: 4,
            replay: false,
            tokens: image.prompt[4..6].to_vec(),
            layout: rows.spans().to_vec(),
            rows: given,
        },
    ];
    let spans = rows.spans().to_vec();
    let mut events = submitted(submit(&pair.handle, image.clone(), rows)).await;
    let actual = collect(&mut events).await;
    let expected = expected_events(&image, false);
    assert_eq!(actual, expected);
    let logprobs = |events: &[Event]| {
        events
            .iter()
            .filter_map(|ev| match ev {
                Event::Token {
                    logprob: Some(lp), ..
                } => Some(lp.to_bits()),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(logprobs(&actual), logprobs(&expected));

    let text = request_at(2, vec![3, 4, 5], 4, vec![], 0.9);
    let mut expected = expected_events(&text, true);
    if let Some(Event::Done { cached_tokens, .. }) = expected.last_mut() {
        *cached_tokens = 1;
    }
    assert_eq!(
        collect(&mut pair.handle.submit(text.clone())).await,
        expected
    );
    let [l0, l1] = pair.logs.clone();
    finish(pair); // Includes a final digest comparison of tokens and logprob bits on both ranks.
    let all = runs(&l0);
    assert_eq!(all, runs(&l1));
    assert_eq!(all.len(), 2);
    assert_eq!(all[0].image_slices, expected_slices);
    assert_eq!(all[0].prompt(), image.prompt);
    let mut inputs = vec![*image.prompt.last().unwrap()];
    inputs.extend(
        actual
            .iter()
            .filter_map(|ev| match ev {
                Event::Token { token, .. } => Some(*token),
                _ => None,
            })
            .take(image.params.max_tokens as usize - 1),
    );
    assert_eq!(all[0].decodes, inputs);
    assert_eq!(all[0].cycles, None);
    assert!(all[1].cycles.is_some());
    for (rank, c) in prefix.iter().enumerate() {
        let mut want = if rank == 0 {
            vec![Call::PlanImages {
                ctx: image.prompt[..6].to_vec(),
                images: spans.clone(),
            }]
        } else {
            vec![]
        };
        want.push(Call::RestoreImages {
            id: 1,
            images: spans.clone(),
        });
        want.extend([Call::Restore {
            id: 1,
            planned: 0,
            got: 0,
        }]);
        want.push(Call::InsertImages {
            id: 1,
            ctx: image.prompt[..6].to_vec(),
            images: spans.clone(),
            decodes: all[0].cache.len(),
        });
        if rank == 0 {
            want.push(Call::Plan { ctx: vec![3, 4] });
        }
        want.extend([
            Call::Vote { own: 1 },
            Call::Restore {
                id: 2,
                planned: 1,
                got: 1,
            },
            Call::Insert {
                id: 2,
                ctx: vec![3, 4],
                decodes: all[1].cache.len(),
            },
        ]);
        assert_eq!(calls(c), want);
    }
}

#[tokio::test]
async fn vision_queued_and_live_cancel_release_budget() {
    // First exercise the queue behind an ordinary head while there is no sequence slot.
    let (mut m0, m1) = image_pair();
    let (gate, resume) = gate_prefills(&mut m0, 4);
    let pair = start(hello(), hello(), m0, m1);
    let large = || projected(1, &[(0, 1, 5)], BUDGET);
    let mut first = pair
        .handle
        .submit(greedy_request(1, vec![1; 65], 1, vec![]));
    gate.recv_timeout(WAIT).unwrap();
    let mut head = pair.handle.submit(greedy_request(2, vec![2; 2], 1, vec![]));

    // A dropped, still pending submit future releases its allocation when the leader drains/sweeps.
    drop(enqueued(submit(&pair.handle, request(3), large())));
    let mut urgent = request(4);
    urgent.priority = -1;
    // Must refuse before enqueue despite a blocked engine, shared across handles and priorities.
    let other = pair.handle.clone();
    error(
        submitted(submit(&other, urgent, projected(1, &[(0, 1, 0)], 0))).await,
        4,
        "image byte budget",
    )
    .await;
    drop(other);
    resume.send(()).unwrap();
    gate.recv_timeout(WAIT).unwrap();

    let pending = enqueued(submit(&pair.handle, request(5), large()));
    resume.send(()).unwrap();
    let disconnected = submitted(pending).await;
    gate.recv_timeout(WAIT).unwrap();
    // This receiver got its standalone decision and is now behind the blocked text head.
    drop(disconnected);
    resume.send(()).unwrap();
    gate.recv_timeout(WAIT).unwrap();

    let pending = enqueued(submit(&pair.handle, request(6), large()));
    pair.handle.cancel(6);
    resume.send(()).unwrap();
    cancelled(submitted(pending).await, 6).await;
    let mut after_cancel = submitted(submit(&pair.handle, request(7), large())).await;
    assert_eq!(
        collect(&mut after_cancel).await,
        expected_events(&request(7), false)
    );
    assert!(matches!(
        collect(&mut first).await.last(),
        Some(Event::Done { .. })
    ));
    assert!(matches!(
        collect(&mut head).await.last(),
        Some(Event::Done { .. })
    ));
    let [l0, l1] = pair.logs.clone();
    finish(pair);
    assert_eq!(runs(&l0), runs(&l1));
    assert_eq!(runs(&l0).len(), 3); // First text, queued head, and image 7 only.

    // With a second slot, image admission/ACK happens before slice 2 of the oldest text request.
    let (mut m0, m1) = image_pair();
    let (gate, resume) = gate_prefills(&mut m0, 2);
    let pair = start_with(hello(), hello(), m0, m1, NoCache, NoCache, cap(2));
    let mut first = pair
        .handle
        .submit(greedy_request(10, vec![1; 23], 1, vec![]));
    gate.recv_timeout(WAIT).unwrap();
    let pending = enqueued(submit(&pair.handle, request(11), large()));
    resume.send(()).unwrap();
    let live = submitted(pending).await;
    gate.recv_timeout(WAIT).unwrap(); // Image 11 is now live on both ranks, not yet prefilled.
    error(
        submitted(submit(
            &pair.handle,
            request(12),
            projected(1, &[(0, 1, 0)], 0),
        ))
        .await,
        12,
        "image byte budget",
    )
    .await;
    pair.handle.cancel(11);
    resume.send(()).unwrap();
    cancelled(live, 11).await;
    for id in [13, 14] {
        let mut events = submitted(submit(&pair.handle, request(id), large())).await;
        assert_eq!(
            collect(&mut events).await,
            expected_events(&request(id), false)
        );
    }
    assert!(matches!(
        collect(&mut first).await.last(),
        Some(Event::Done { .. })
    ));
    let [l0, l1] = pair.logs.clone();
    finish(pair);
    assert_eq!(runs(&l0), runs(&l1));
    assert_eq!(runs(&l0).len(), 3); // No cache or prefill was created for image 11.
}

/// The rows stay held (and charged) over every prefill slice, since every slice gets them, and are released when the
/// prefill ends.
#[tokio::test]
async fn vision_rows_held_until_prefill_ends() {
    let (mut m0, m1) = image_pair();
    let (gate, resume) = gate_prefills(&mut m0, 2);
    let pair = start(hello(), hello(), m0, m1);
    let a = Request {
        prompt: vec![IMAGE, 3, 4, 5, 6, 7],
        ..request(1)
    };
    let mut a_events = submitted(submit(
        &pair.handle,
        a.clone(),
        projected(5, &[(0, 1, 5)], BUDGET),
    ))
    .await;
    for id in [2, 3] {
        gate.recv_timeout(WAIT).unwrap(); // This image slice has not returned.
        error(
            submitted(submit(
                &pair.handle,
                request(id),
                projected(1, &[(0, 1, 0)], 0),
            ))
            .await,
            id,
            "image byte budget",
        )
        .await;
        resume.send(()).unwrap();
    }
    assert_eq!(collect(&mut a_events).await, expected_events(&a, false));
    let mut b = submitted(submit(
        &pair.handle,
        request(4),
        projected(1, &[(0, 1, 7)], BUDGET),
    ))
    .await;
    assert_eq!(collect(&mut b).await, expected_events(&request(4), false));
    let [l0, _] = pair.logs.clone();
    finish(pair);
    let slices = &runs(&l0)[0].image_slices;
    assert_eq!(slices.len(), 2);
    assert!(slices.iter().all(|s| s.rows.len() == 1));
}

#[tokio::test]
async fn vision_checked_memory_refusal_releases_capacity() {
    let (m0, m1) = image_pair();
    let ledger = Ledger {
        guard: MemoryGuard {
            // Enough for small images but not for the spare capacity of a full-size reservation.
            available: 3 * ROW_BYTES as u64,
            steady: 0,
            floor: 0,
            fixed: 0,
            per_token: 1,
            calibration: None,
            cache: 0,
            prefix_free: 0,
        },
        kv_per_token: 1,
        context_tokens: 16,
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
    for id in [1, 2] {
        // The second full-capacity request must reach the memory ledger, not get a cap error.
        let refusal = timeout(
            WAIT,
            submit(
                &pair.handle,
                request(id),
                projected(1, &[(0, 1, 5)], BUDGET),
            ),
        )
        .await
        .unwrap()
        .events
        .expect_err("retained capacity must count against the ledger");
        assert_eq!(refusal.budget, 0);
    }
    let mut events = submitted(submit(
        &pair.handle,
        request(3),
        projected(1, &[(0, 1, 7)], 0),
    ))
    .await;
    assert_eq!(
        collect(&mut events).await,
        expected_events(&request(3), false)
    );
    finish(pair);
}

#[tokio::test]
async fn vision_invalid_layout_never_admits() {
    let (m0, m1) = image_pair();
    let (p0, p1) = FakePrefix::pair(&m0, &m1);
    let spies = [p0.calls.clone(), p1.calls.clone()];
    let pair = start_with(hello(), hello(), m0, m1, p0, p1, cap(1));
    for (prompt, layout, want) in [
        (
            vec![IMAGE, IMAGE],
            projected(1, &[(0, 1, 3)], 0),
            "position 1",
        ),
        (
            vec![IMAGE, IMAGE, 7],
            projected(2, &[(0, 1, 3)], 0),
            "position 1",
        ),
        (vec![6, 7], projected(1, &[(0, 1, 3)], 0), "position 0"),
        (
            vec![IMAGE, 7],
            projected(2, &[(0, 1, 3)], 0),
            "differs from prompt context",
        ),
        (
            vec![IMAGE, 7],
            projected(1, &[(0, 1, 3)], BUDGET + 1),
            "image byte budget",
        ),
    ] {
        let r = Request {
            prompt,
            ..request(1)
        };
        error(submitted(submit(&pair.handle, r, layout)).await, 1, want).await;
    }
    assert!(pair.logs.iter().all(|l| runs(l).is_empty()));
    assert!(spies.iter().all(|c| calls(c).is_empty()));
    let mut events = submitted(submit(
        &pair.handle,
        request(2),
        projected(1, &[(0, 1, 5)], BUDGET),
    ))
    .await;
    assert_eq!(
        collect(&mut events).await,
        expected_events(&request(2), false)
    );
    finish(pair);

    let (m0, m1) = FakeModel::pair();
    let pair = start(hello(), hello(), m0, m1);
    error(
        submitted(submit(
            &pair.handle,
            request(3),
            projected(1, &[(0, 1, 5)], 0),
        ))
        .await,
        3,
        "model does not support image",
    )
    .await;
    assert!(pair.logs.iter().all(|l| runs(l).is_empty()));
    finish(pair);
}

#[tokio::test]
async fn vision_a_disconnected_peer_never_runs_tick() {
    vision_missing_ready(false).await;
}

#[tokio::test]
#[ignore = "check-long: waits for the production image ACK deadline"]
async fn vision_bad_peer_never_runs_tick_long() {
    vision_missing_ready(true).await;
}

async fn vision_missing_ready(leave_report_channel_open: bool) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let ctl = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (peer, _) = listener.accept().unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(15)))
        .unwrap();
    let (handle, inbox) = leo_engine::channel(NonZeroUsize::MIN, open_ledger());
    let mut model = FakeModel::solo();
    model.image_token = Some(IMAGE);
    let log = model.log();
    let (stopped, failure) = mpsc::channel();
    let leader = std::thread::spawn(move || {
        stopped
            .send(leo_engine::run_leader(
                &mut model,
                &mut NoCache,
                ctl,
                &hello(),
                inbox,
            ))
            .unwrap();
    });
    let mut raw = Conn::new(peer).unwrap();
    hello_follower(&mut raw, &hello()).unwrap();
    let image = queued(submit(
        &handle,
        request(1),
        projected(1, &[(0, 1, 5)], BUDGET / 2),
    ));
    // On a slow machine an idle memory sample may come first; the leader waits for its report before it admits.
    let tick = loop {
        match raw.recv().unwrap() {
            Recv::Msg(Control::Tick(tick)) => break tick,
            Recv::Msg(Control::SampleMemory { id, .. }) => raw
                .send(&Report::Memory(MemoryReport {
                    id,
                    available: u64::MAX,
                    steady: 0,
                    cache: 0,
                    prefix_free: 0,
                }))
                .unwrap(),
            other => panic!("no admission tick: {other:?}"),
        }
    };
    let mut image = submitted(Box::pin(image)).await;
    assert_eq!(tick.admit[0].image_bytes, Some(ROW_BYTES as u64));
    raw.recv_admitted_image(tick.t, 1, 1, ROW_BYTES as u64, |_| Ok(()))
        .unwrap();
    let queued = enqueued(submit(
        &handle,
        request(2),
        projected(1, &[(0, 1, 4)], BUDGET / 2),
    ));
    assert!(matches!(
        image.try_recv(),
        Err(tokio::sync::mpsc::error::TryRecvError::Empty)
    ));
    // Neither a disconnected reporter nor one that stays open with no ACK may cause a model call or extra tick.
    if !leave_report_channel_open {
        raw.shutdown(std::net::Shutdown::Write);
    }
    assert!(matches!(raw.recv::<Control>().unwrap(), Recv::Eof));
    let why = result(&failure, "rank 0").expect_err("missing image ready");
    assert!(format!("{why:#}").contains("waiting for image ready"));
    assert!(runs(&log).is_empty());
    error(image, 1, "waiting for image ready").await;
    error(submitted(queued).await, 2, "waiting for image ready").await;
    error(
        submitted(submit(
            &handle,
            request(3),
            projected(1, &[(0, 1, 6)], BUDGET),
        ))
        .await,
        3,
        "engine stopped",
    )
    .await; // Budget is empty again despite accepted and queued owners.
    leader.join().unwrap();
}

#[tokio::test]
async fn vision_prefill_failure_drops_both_caches_and_budget() {
    let (mut m0, mut m1) = image_pair();
    (m0.fail_image_prefill, m1.fail_image_prefill) = (true, true);
    let pair = start(hello(), hello(), m0, m1);
    let events = submitted(submit(
        &pair.handle,
        request(1),
        projected(1, &[(0, 1, 5)], BUDGET),
    ))
    .await;
    for (rank, stopped) in [(0, &pair.leader), (1, &pair.follower)] {
        let why = result(stopped, "rank").expect_err("image prefill error");
        assert!(format!("{why:#}").contains("image prefill failure"));
        let all = runs(&pair.logs[rank]);
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].image_slices.len(), 1);
        assert!(all[0].decodes.is_empty());
        assert!(pair.live[rank].lock().unwrap().is_empty());
    }
    error(events, 1, "image prefill failure").await;
    error(
        submitted(submit(
            &pair.handle,
            request(2),
            projected(1, &[(0, 1, 6)], BUDGET),
        ))
        .await,
        2,
        "engine stopped",
    )
    .await;
}

fn raw_follower(model: FakeModel) -> (Conn, mpsc::Receiver<Result<()>>, Log) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let ctl = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (peer, _) = listener.accept().unwrap();
    ctl.set_read_timeout(Some(WAIT)).unwrap();
    let log = model.log();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut model = model;
        let _ = tx.send(leo_engine::run_follower(
            &mut model,
            &mut NoCache,
            peer,
            &hello(),
            None,
            None,
        ));
    });
    let mut conn = Conn::new(ctl).unwrap();
    hello_leader(&mut conn, &hello()).unwrap();
    (conn, rx, log)
}

/// An image admit whose layout covers positions `0..rows` (spans of at most [`MAX_IMAGE_ROWS`] rows, identity 7),
/// all sent with rows.
fn marked(request: Request, rows: usize) -> Admit {
    let spans = (0..rows as u32)
        .step_by(MAX_IMAGE_ROWS as usize)
        .map(|start| ImageSpan {
            start,
            rows: (rows as u32 - start).min(MAX_IMAGE_ROWS),
            identity: [7; 32],
        })
        .collect();
    Admit {
        request,
        plan: PrefixPlan::default(),
        throttle: Throttle::default(),
        image_bytes: Some((rows * ROW_BYTES) as u64),
        images: Some(spans),
    }
}

/// How the follower test's first admit goes wrong.
#[derive(Clone, Copy, PartialEq)]
enum Bad {
    /// Only the tick is wrong.
    Tick,
    /// The prompt's placeholder is missing where the layout has a span.
    Token,
    /// The frame carries a span the layout does not have.
    Frame,
    /// No rows are sent (no frame), but a cold prefill needs them.
    Rowless,
}

#[test]
fn vision_follower_rejects_work_and_bad_layout_before_ack() {
    for (work, plan, bad, want) in [
        (prefill(1, 0), 0, Bad::Tick, "an empty slice"),
        (prefill(1, 1), 1, Bad::Tick, "1 tokens before its restore"),
        (prefill(1, 1), 0, Bad::Token, "coverage differ"),
        (prefill(1, 1), 0, Bad::Frame, "not a span of the layout"),
        (prefill(1, 1), 0, Bad::Rowless, "image row floor"),
        (
            Work::PrefillBatch { ids: vec![1, 2] },
            0,
            Bad::Tick,
            "grid-aligned tail",
        ),
    ] {
        let mut model = FakeModel::solo();
        model.image_token = Some(IMAGE);
        model.max_prefill_batch = 2;
        let (mut conn, stopped, log) = raw_follower(model);
        let mut a = marked(request(1), 1);
        a.plan.tokens = plan;
        if bad == Bad::Token {
            a.request.prompt[0] = 5;
        }
        if bad == Bad::Rowless {
            a.image_bytes = None;
        }
        let mut b = marked(request(2), 1);
        (b.image_bytes, b.images) = (None, None);
        b.request.prompt[0] = 2;
        conn.send(&Control::Tick(Tick {
            t: 1,
            digest: dig(0, &[]),
            admit: vec![a, b],
            cancel: vec![],
            work,
            gap_us: 0,
            throttle: Throttle::default(),
            cache_limit: 0,
            ahead: vec![],
        }))
        .unwrap();
        match bad {
            Bad::Token => {
                let _ = conn.send_admitted_image(1, 1, &projected(1, &[(0, 1, 7)], 0));
            }
            Bad::Frame => {
                let _ = conn.send_admitted_image(1, 1, &projected(1, &[(0, 1, 9)], 0));
            }
            Bad::Tick | Bad::Rowless => {}
        }
        let wrong_token = matches!(bad, Bad::Token | Bad::Frame);
        let why = result(&stopped, "rank 1").expect_err(want);
        assert!(format!("{why:#}").contains(want), "{why:#}");
        match conn.recv::<Report>() {
            Ok(Recv::Eof) => {}
            // Rejecting the layout before reading its rows can reset the socket instead of sending EOF.
            Err(e)
                if wrong_token
                    && e.downcast_ref::<std::io::Error>()
                        .is_some_and(|e| e.kind() == std::io::ErrorKind::ConnectionReset) => {}
            other => panic!("expected close without an image-ready report, got {other:?}"),
        }
        // A rowless cold prefill fails on its symmetric floor check after creating its cache, before any model call.
        assert!(
            runs(&log)
                .iter()
                .all(|r| r.prefill.is_empty() && r.image_slices.is_empty())
        );
        if bad != Bad::Rowless {
            assert!(runs(&log).is_empty());
        }
    }
}

#[test]
fn vision_follower_budget_does_not_credit_same_tick_cancel() {
    let rows = BUDGET / ROW_BYTES;
    let mut model = FakeModel::solo();
    model.image_token = Some(IMAGE);
    model.chunk = rows;
    let (mut conn, stopped, log) = raw_follower(model);
    conn.send(&Control::Tick(Tick {
        t: 1,
        digest: dig(0, &[]),
        admit: vec![marked(request(1), 1)],
        cancel: vec![],
        work: Work::Idle,
        gap_us: 0,
        throttle: Throttle::default(),
        cache_limit: 0,
        ahead: vec![],
    }))
    .unwrap();
    conn.send_admitted_image(1, 1, &projected(1, &[(0, 1, 7)], 0))
        .unwrap();
    assert!(matches!(
        conn.recv::<Report>().unwrap(),
        Recv::Msg(Report::ImageReady { t: 1 })
    ));
    let mut prompt = vec![IMAGE; rows];
    prompt.push(7);
    conn.send(&Control::Tick(Tick {
        t: 2,
        digest: dig(1, &[(1, PhaseCode::Prefill, 0, 0, &[])]),
        admit: vec![marked(
            Request {
                prompt,
                ..request(2)
            },
            rows,
        )],
        cancel: vec![1],
        work: Work::Idle,
        gap_us: 0,
        throttle: Throttle::default(),
        cache_limit: 0,
        ahead: vec![],
    }))
    .unwrap();
    // No new frame is sent: the full advertised charge fails before any receive, even though 1 is to be cancelled.
    let why = result(&stopped, "rank 1").expect_err("receive budget");
    assert!(
        format!("{why:#}").contains("image byte budget exceeded on rank 1"),
        "{why:#}"
    );
    assert!(runs(&log).is_empty());
    conn.shutdown(Shutdown::Both);
}

// ---- Prefix reuse of image requests ----

/// An image request's descriptors without any rows.
fn descriptors(spans: &ImageSpans) -> ImageRequest {
    ImageRequest::new(spans.layout().clone(), None).unwrap()
}

/// The prompt of `len` tokens (`ctx = len - 1`): text tokens from `seed`, the image placeholder at the spans.
fn image_prompt(len: usize, spans: &[(u32, u32, u8)], seed: u32) -> Vec<u32> {
    (0..len)
        .map(|i| {
            let image = spans
                .iter()
                .any(|&(s, r, _)| (s as usize..(s + r) as usize).contains(&i));
            if image {
                IMAGE
            } else {
                (i as u32 * 7 + seed) % VOCAB
            }
        })
        .collect()
}

/// How much of `ctx` with `images` a store holding `stored` (inserted with `stored_images`) reuses: the common
/// prefix, cut before the first image span the two layouts do not share, on the grid of `block` (or all of it
/// when the whole stored context matches).
fn stored_hit(
    ctx: &[u32],
    images: &[ImageSpan],
    stored: &[u32],
    stored_images: &[ImageSpan],
    block: usize,
) -> usize {
    let mut n = ctx.iter().zip(stored).take_while(|(a, b)| a == b).count();
    for (s, other) in [(images, stored_images), (stored_images, images)] {
        for span in s {
            if (span.start as usize) < n && !other.contains(span) {
                n = span.start as usize;
            }
        }
    }
    if n == ctx.len() && n == stored.len() {
        n
    } else {
        n / block * block
    }
}

/// Rank 0's image plan over what this rank's prefix cache was offered (its `InsertImages` calls).
fn image_store(spy: Calls, block: usize) -> fake::PlanImagesFn {
    Box::new(move |ctx, images| {
        calls(&spy)
            .iter()
            .filter_map(|c| match c {
                Call::InsertImages {
                    ctx: stored,
                    images: stored_images,
                    ..
                } => Some(stored_hit(ctx, images, stored, stored_images, block)),
                _ => None,
            })
            .max()
            .unwrap_or(0) as u32
    })
}

/// A coupled pair with a prefix replay of `replay` tokens and an image row lookback of `lookback`, and rank 0's
/// prefix cache planning images over what it stored (on the grid of `block`).
fn image_reuse_pair(
    replay: usize,
    lookback: usize,
    chunk: usize,
    block: usize,
) -> (FakeModel, FakeModel, FakePrefix, FakePrefix) {
    let (mut m0, mut m1) = image_pair();
    for m in [&mut m0, &mut m1] {
        m.replay = replay;
        m.image_lookback = Some(lookback);
        m.chunk = chunk;
        // only a text hit may count its chunks from the hit
        m.origin_min = Some(1);
    }
    let (mut p0, p1) = FakePrefix::pair(&m0, &m1);
    p0.plan_image_tokens = image_store(p0.calls.clone(), block);
    (m0, m1, p0, p1)
}

async fn rows_needed(future: CheckedSubmit<'_>, id: u64) {
    let mut events = submitted(future).await;
    let first = next(&mut events).await.expect("an event");
    assert!(is_rows_needed(&first), "{first:?}");
    assert_eq!(
        first,
        Event::Error {
            id,
            msg: ROWS_NEEDED.to_string()
        }
    );
    assert_eq!(next(&mut events).await, None);
}

/// The image slices of the run that served `r` on this rank (its last run with that prompt).
fn slices_of(log: &Log, r: &Request) -> Vec<ImageSlice> {
    runs(log)
        .iter()
        .rev()
        .find(|run| {
            run.decodes.first() == r.prompt.last() && run.ctx() == r.prompt[..r.prompt.len() - 1]
        })
        .map(|run| run.image_slices.clone())
        .unwrap_or_default()
}

/// Cold descriptors fail with ROWS_NEEDED before anything runs; the full resubmit runs cold and is stored; a warm
/// request with descriptors only hits without any rows (no frame, no acknowledgement); another image of the same
/// size at the same place does not hit past the image's start; a hit whose lookback reaches a span needs that span's
/// rows, which its replay slice then gets.
#[tokio::test]
async fn vision_prefix_hits_reuse_kv_without_rows() {
    let (m0, m1, p0, p1) = image_reuse_pair(2, 3, 4, 4);
    let spies = [p0.calls.clone(), p1.calls.clone()];
    let pair = start_with(hello(), hello(), m0, m1, p0, p1, cap(1));
    let [l0, l1] = pair.logs.clone();
    let image = &[(2, 2, 4)];
    let p1_prompt = image_prompt(13, image, 1);
    let rows = projected(12, image, 0);
    let r = |id| greedy_request(id, p1_prompt.clone(), 2, vec![]);

    rows_needed(submit_request(&pair.handle, r(1), descriptors(&rows)), 1).await;
    assert!(runs(&l0).is_empty() && runs(&l1).is_empty());
    assert!(calls(&spies[1]).is_empty(), "nothing reached rank 1");

    let mut cold = submitted(submit(&pair.handle, r(1), rows.clone())).await;
    assert_eq!(collect(&mut cold).await, expected_events(&r(1), false));

    // Warm, descriptors only: a full hit, replayed without rows.
    let mut warm = submitted(submit_request(&pair.handle, r(2), descriptors(&rows))).await;
    assert_eq!(collect(&mut warm).await, expected_cached(&r(2), 12));
    let replay_only = vec![ImageSlice {
        offset: 12,
        replay: true,
        tokens: vec![],
        layout: rows.spans().to_vec(),
        rows: vec![],
    }];
    for log in [&l0, &l1] {
        assert_eq!(slices_of(log, &r(2)), replay_only);
    }

    // Another image of the same size at the same place: no hit past its start, so its rows are needed.
    let other = projected(12, &[(2, 2, 5)], 0);
    rows_needed(submit_request(&pair.handle, r(3), descriptors(&other)), 3).await;

    // A follow-up sharing 8 tokens: the span ends 3 + 1 tokens before the hit, so no rows.
    let mut follow = p1_prompt[..8].to_vec();
    follow.extend([20, 21, 22, 23].map(|t| t % VOCAB));
    let follow = greedy_request(4, follow, 2, vec![]);
    let mut events = submitted(submit_request(
        &pair.handle,
        follow.clone(),
        ImageRequest::new(ImageLayout::new(11, rows.spans().to_vec()).unwrap(), None).unwrap(),
    ))
    .await;
    assert_eq!(collect(&mut events).await, expected_cached(&follow, 8));
    for log in [&l0, &l1] {
        let s = slices_of(log, &follow);
        assert_eq!(s.len(), 1);
        assert_eq!((s[0].offset, s[0].replay, s[0].rows.len()), (8, true, 0));
    }

    // A span within the lookback of the hit: descriptors alone are refused, the full resubmit replays with rows.
    let near = &[(4, 2, 6)];
    let near_prompt = image_prompt(13, near, 1);
    let near_rows = projected(12, near, 0);
    let n = |id, prompt: &[u32]| greedy_request(id, prompt.to_vec(), 2, vec![]);
    let mut stored = submitted(submit(&pair.handle, n(5, &near_prompt), near_rows.clone())).await;
    assert_eq!(
        collect(&mut stored).await,
        expected_events(&n(5, &near_prompt), false)
    );
    let mut near_follow = near_prompt[..8].to_vec();
    near_follow.extend([30, 31, 32, 33].map(|t| t % VOCAB));
    let layout = ImageLayout::new(11, near_rows.spans().to_vec()).unwrap();
    let with_rows = ImageSpans::new(layout.clone(), near_rows.rows().to_vec()).unwrap();
    rows_needed(
        submit_request(
            &pair.handle,
            n(6, &near_follow),
            ImageRequest::new(layout, None).unwrap(),
        ),
        6,
    )
    .await;
    let mut events = submitted(submit(&pair.handle, n(6, &near_follow), with_rows)).await;
    assert_eq!(
        collect(&mut events).await,
        expected_cached(&n(6, &near_follow), 8)
    );
    for log in [&l0, &l1] {
        let s = slices_of(log, &n(6, &near_follow));
        assert_eq!(s.len(), 1);
        assert_eq!((s[0].offset, s[0].replay, s[0].rows.len()), (8, true, 1));
    }
    finish(pair);
    assert_eq!(runs(&l0), runs(&l1));
    // Every image request offered its cache with its layout, on both ranks alike.
    let inserted = |c: &Calls| {
        calls(c)
            .into_iter()
            .filter_map(|c| match c {
                Call::InsertImages { id, images, .. } => Some((id, images)),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(inserted(&spies[0]), inserted(&spies[1]));
    let ids: Vec<u64> = inserted(&spies[0]).iter().map(|(id, _)| *id).collect();
    assert_eq!(ids, [1, 2, 4, 5, 6]);
}

/// Rank 1 restores less than planned: below the row floor both ranks cancel at the next tick, before any slice, and
/// rank 0 reports ROWS_NEEDED; at or above the floor the request runs on its smaller hit. Text is served after.
#[tokio::test]
async fn vision_vote_shrink_below_the_floor_cancels_on_both_ranks() {
    let (m0, m1, p0, mut p1) = image_reuse_pair(2, 3, 4, 4);
    let limit = Arc::new(AtomicU64::new(u64::MAX));
    let l = limit.clone();
    p1.loadable =
        Box::new(move |_, planned| (planned as u64).min(l.load(Ordering::Relaxed)) as usize);
    let pair = start_with(hello(), hello(), m0, m1, p0, p1, cap(1));
    let [l0, l1] = pair.logs.clone();
    let image = &[(2, 2, 4)];
    let prompt = image_prompt(13, image, 1);
    let rows = projected(12, image, 0);
    let r = |id| greedy_request(id, prompt.clone(), 2, vec![]);
    let mut cold = submitted(submit(&pair.handle, r(1), rows.clone())).await;
    assert_eq!(collect(&mut cold).await, expected_events(&r(1), false));

    // Planned 12 (floor 2 + 2 + 3 = 7), voted 4.
    limit.store(4, Ordering::Relaxed);
    rows_needed(submit_request(&pair.handle, r(2), descriptors(&rows)), 2).await;
    for log in [&l0, &l1] {
        let all = runs(log);
        let last = all.last().unwrap();
        assert_eq!(last.restored.len(), 4);
        assert!(last.prefill.is_empty() && last.image_slices.is_empty() && last.decodes.is_empty());
    }
    let text = greedy_request(3, vec![3, 4, 5], 2, vec![]);
    assert_eq!(
        collect(&mut pair.handle.submit(text.clone())).await,
        expected_events(&text, false)
    );

    // Voted 7: exactly the floor, so it runs from there without rows.
    limit.store(7, Ordering::Relaxed);
    let mut events = submitted(submit_request(&pair.handle, r(4), descriptors(&rows))).await;
    assert_eq!(collect(&mut events).await, expected_cached(&r(4), 7));
    for log in [&l0, &l1] {
        let s = slices_of(log, &r(4));
        assert_eq!(s.iter().map(|s| s.offset).collect::<Vec<_>>(), [7, 8]);
        assert!(s.iter().all(|s| s.rows.is_empty()));
    }
    finish(pair);
    assert_eq!(runs(&l0), runs(&l1));
}

/// How the request of [`shrinks_beside_three`] goes on.
#[derive(Clone, Copy, Debug, PartialEq)]
enum After {
    /// Two streams end one after the other: it comes back shorter a second time, waits again and runs.
    Runs {
        priority: i32,
    },
    /// The same without rows: the second time it comes back below its row floor.
    BelowTheFloor,
    /// The client cancels it while it waits, or during the first restore, or leaves.
    Cancelled {
        restoring: bool,
    },
    ClientGone,
    /// Another request's prefill fails and ends the engine.
    Fails,
}

/// Beside three endless streams a hit is planned at 36 of 39 tokens and comes back with 10, then with 5: the numbers of
/// `a_hit_that_shrinks_twice_beside_others_waits_twice_at_the_head_of_the_queue`, and the image rows on top.
async fn shrinks_beside_three(after: After) {
    let given = after != After::BelowTheFloor;
    // Computed in the end where its rows are sent, restored each time where they are not. The rows take the whole budget, but
    // for the engine's failure, which is told from a full budget by a request that needs all of it.
    let span = if given { (20, 3, 6) } else { (2, 2, 6) };
    let capacity = if after == After::Fails { 0 } else { BUDGET };
    let rows = projected(39, &[span], capacity);
    let held = if given { rows.heap_bytes() } else { 0 };
    let (mut m0, mut m1, mut p0, mut p1) = image_reuse_pair(2, 3, 4, 4);
    (m0.spec, m1.spec) = (false, false);
    let fails = after == After::Fails;
    (m0.fail_image_prefill, m1.fail_image_prefill) = (fails, fails);
    p0.plan_image_tokens = Box::new(|ctx, _| match ctx.len() {
        39 => 36,
        12 => 8,
        _ => 0,
    });
    let gated = after == After::Cancelled { restoring: true };
    let (restoring, at_restore) = mpsc::channel();
    let (release, proceed) = mpsc::channel();
    p0.loadable = Box::new(move |_, planned| {
        if gated && planned == 36 {
            restoring.send(()).unwrap();
            proceed.recv_timeout(WAIT).unwrap();
        }
        planned as usize
    });
    p1.loadable = Box::new(|_, planned| match planned {
        36 => 10,
        10 => 5,
        n => n as usize,
    });
    let calls_by_rank = [p0.calls.clone(), p1.calls.clone()];
    let mut memory = calibrated_ledger(218 + 2 * held, 0);
    memory.context_tokens = 28;
    let admission = Admission { memory, ..cap(4) };
    let pair = start_with(hello(), hello(), m0, m1, p0, p1, admission);
    let mut streams = [1, 2, 3].map(|id| pair.handle.submit(endless_request(id, 0)));
    for rx in &mut streams {
        assert!(matches!(next(rx).await, Some(Event::Token { .. })));
    }
    let mut hit = greedy_request(43, image_prompt(40, &[span], 1), 1, vec![]);
    if let After::Runs { priority } = after {
        hit.priority = priority;
    }
    let images = if given {
        ImageRequest::full(rows.clone())
    } else {
        descriptors(&rows)
    };
    let mut events = submitted(submit_request(&pair.handle, hit.clone(), images)).await;
    if gated {
        at_restore.recv_timeout(WAIT).unwrap();
        pair.handle.cancel(hit.id);
        release.send(()).unwrap();
    } else {
        assert!(silent(&mut events).await, "{after:?}: no error");
    }
    if held == BUDGET as u64 && !gated {
        let one = projected(1, &[(0, 1, 0)], 0);
        let refused = submitted(submit(&pair.handle, request(44), one)).await;
        error(refused, 44, "image byte budget").await;
    }
    let cancelled_first = |got: &[Event]| {
        let [
            Event::Done {
                reason,
                completion_tokens: 0,
                ..
            },
        ] = got
        else {
            panic!("{got:?}")
        };
        assert_eq!(*reason, FinishReason::Cancelled);
    };
    match after {
        After::Runs { .. } | After::BelowTheFloor => {
            pair.handle.cancel(1);
            if given {
                assert!(silent(&mut events).await, "no error the second time");
                pair.handle.cancel(2);
                assert_eq!(collect(&mut events).await, expected_cached(&hit, 5));
            } else {
                let got = collect(&mut events).await;
                assert!(matches!(&got[..], [e] if is_rows_needed(e)), "{got:?}");
            }
        }
        After::Cancelled { restoring } => {
            if !restoring {
                pair.handle.cancel(hit.id);
            }
            cancelled_first(&collect(&mut events).await);
        }
        After::ClientGone => drop(events),
        After::Fails => {
            // A hit of 8 of 12 tokens goes ahead and fails in its first slice.
            let image = &[(2, 2, 4)];
            let mut urgent = greedy_request(45, image_prompt(13, image, 1), 2, vec![]);
            urgent.priority = -1;
            let rows = descriptors(&projected(12, image, 0));
            let failed = submitted(submit_request(&pair.handle, urgent, rows)).await;
            error(failed, 45, "image prefill failure").await;
            error(events, hit.id, "image prefill failure").await;
            for stopped in [&pair.leader, &pair.follower] {
                result(stopped, "rank").expect_err("image prefill error");
            }
            // The budget is asked first: all of it is free again.
            let all = projected(1, &[(0, 1, 5)], BUDGET);
            let late = submitted(submit(&pair.handle, request(46), all)).await;
            error(late, 46, "engine stopped").await;
            return;
        }
    }
    for id in [1, 2, 3] {
        pair.handle.cancel(id);
    }
    for rx in &mut streams {
        collect(rx).await;
    }
    if given {
        // Nothing of its rows is counted any more: a request that takes the whole budget runs on both ranks.
        let all = projected(1, &[(0, 1, 5)], BUDGET);
        let mut events = submitted(submit(&pair.handle, request(46), all)).await;
        assert_eq!(
            collect(&mut events).await,
            expected_events(&request(46), false)
        );
    }
    let logs = pair.logs.clone();
    finish(pair); // Compares the ranks' digests.
    assert_eq!(runs(&logs[0]), runs(&logs[1]));
    let planned = match after {
        After::Runs { .. } => &[(36, 10), (10, 5), (5, 5)][..],
        After::BelowTheFloor => &[(36, 10), (10, 5)],
        _ => &[(36, 10)],
    };
    for (calls_of, log) in calls_by_rank.iter().zip(&logs) {
        let restores: Vec<_> = calls(calls_of)
            .into_iter()
            .filter_map(|c| match c {
                Call::Restore {
                    id: 43,
                    planned,
                    got,
                } => Some((planned, got)),
                _ => None,
            })
            .collect();
        assert_eq!(restores, planned, "{after:?}");
        let all = runs(log);
        let hits: Vec<_> = all.iter().filter(|r| !r.restored.is_empty()).collect();
        let (last, first) = hits.split_last().unwrap();
        assert!(first.iter().all(|r| r.image_slices.is_empty()));
        if !matches!(after, After::Runs { .. }) {
            assert!(last.image_slices.is_empty() && last.decodes.is_empty());
            continue;
        }
        // The third admission computes the prompt from token 5 on, every slice with the layout and the rows as submitted.
        assert_eq!(last.prompt(), hit.prompt);
        let sent = (rows.spans()[0], rows.rows()[0].bytes().to_vec());
        let computed: Vec<u32> = last
            .image_slices
            .iter()
            .flat_map(|s| s.tokens.clone())
            .collect();
        assert_eq!(computed, hit.prompt[5..39]);
        for s in &last.image_slices {
            assert_eq!(
                (&s.layout[..], &s.rows[..]),
                (rows.spans(), &[sent.clone()][..])
            );
        }
    }
    let plans = calls(&calls_by_rank[0]);
    let plans = plans
        .iter()
        .filter(|c| matches!(c, Call::PlanImages { ctx, .. } if ctx.len() == 39));
    assert_eq!(plans.count(), 1, "planned once");
}

/// An image hit that comes back too short to run beside the others is queued again, as text is, with its rows: both ranks get
/// them anew, they count once, and they are given back however the request ends.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vision_hit_that_shrinks_twice_waits_twice_with_its_rows() {
    for priority in [0, -1] {
        shrinks_beside_three(After::Runs { priority }).await;
    }
    shrinks_beside_three(After::BelowTheFloor).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vision_hit_queued_again_gives_its_rows_back_when_it_ends() {
    for restoring in [false, true] {
        shrinks_beside_three(After::Cancelled { restoring }).await;
    }
    shrinks_beside_three(After::ClientGone).await;
    shrinks_beside_three(After::Fails).await;
}
/// Images anywhere in a long prompt: past the first chunk, and one span crossing a chunk boundary. Every computed
/// slice gets the whole layout and every provided row; a warm follow-up with a new image sends only that image's
/// rows.
#[tokio::test]
async fn vision_images_past_the_first_chunk_and_across_a_boundary() {
    const CHUNK: usize = 4096;
    let (m0, m1, p0, p1) = image_reuse_pair(128, 131, CHUNK, CHUNK);
    let pair = start_with(hello(), hello(), m0, m1, p0, p1, cap(1));
    let [l0, l1] = pair.logs.clone();
    let images = [(4090, 10, 1), (6000, 8, 2)];
    let prompt = image_prompt(9001, &images, 3);
    let rows = projected(9000, &images, 0);
    let r = |id, p: &[u32]| greedy_request(id, p.to_vec(), 2, vec![]);
    let mut cold = submitted(submit(&pair.handle, r(1, &prompt), rows.clone())).await;
    assert_eq!(
        collect(&mut cold).await,
        expected_events(&r(1, &prompt), false)
    );
    for log in [&l0, &l1] {
        let s = slices_of(log, &r(1, &prompt));
        assert_eq!(
            s.iter()
                .map(|s| (s.offset, s.tokens.len()))
                .collect::<Vec<_>>(),
            [(0, 4096), (4096, 4096), (8192, 808)]
        );
        assert!(
            s.iter()
                .all(|s| s.rows.len() == 2 && s.layout == rows.spans())
        );
    }

    // A follow-up keeping the first 8192 tokens and adding an image at 8200: rows for the new image only.
    let new = (8200, 4, 9);
    let all_spans = [images[0], images[1], new];
    let mut follow = prompt[..8192].to_vec();
    follow.extend(&image_prompt(9301, &all_spans, 3)[8192..]);
    let full = projected(9300, &all_spans, 0);
    let layout = full.layout().clone();
    rows_needed(
        submit_request(
            &pair.handle,
            r(2, &follow),
            ImageRequest::new(layout.clone(), None).unwrap(),
        ),
        2,
    )
    .await;
    let only_new = ImageSpans::new(
        ImageLayout::new(9300, vec![full.spans()[2]]).unwrap(),
        vec![full.rows()[2].clone()],
    )
    .unwrap();
    let request = ImageRequest::new(layout, Some(only_new)).unwrap();
    assert_eq!(request.row_floor(131), 6008 + 131);
    let mut events = submitted(submit_request(&pair.handle, r(3, &follow), request)).await;
    assert_eq!(
        collect(&mut events).await,
        expected_cached(&r(3, &follow), 8192)
    );
    for log in [&l0, &l1] {
        let s = slices_of(log, &r(3, &follow));
        assert_eq!(s.len(), 1);
        assert_eq!(
            (s[0].offset, s[0].replay, s[0].tokens.len()),
            (8192, true, 1108)
        );
        assert_eq!(s[0].rows.len(), 1);
        assert_eq!(s[0].rows[0].0, full.spans()[2]);
        assert_eq!(s[0].layout, full.spans());
    }
    finish(pair);
    assert_eq!(runs(&l0), runs(&l1));
}

/// An image hit and two text requests arrive together: the text requests still prefill in one batched pass, the
/// image request prefills alone.
#[tokio::test]
async fn vision_image_hit_beside_text_keeps_text_batching() {
    let (mut m0, m1, mut p0, p1) = image_reuse_pair(2, 3, 4, 4);
    // Pretend the image's first 8 tokens are stored.
    p0.plan_image_tokens = Box::new(|_, _| 8);
    let (gate, resume) = gate_prefills(&mut m0, 1);
    let pair = start_with(
        hello(),
        hello(),
        m0,
        m1,
        p0,
        p1,
        Admission {
            prefill_batch: Some((2, 4)),
            ..cap(4)
        },
    );
    let first = greedy_request(1, vec![1, 2, 3], 2, vec![]);
    let mut first_rx = pair.handle.submit(first.clone());
    gate.recv_timeout(WAIT).unwrap();
    let image = &[(2, 2, 4)];
    let prompt = image_prompt(13, image, 1);
    let hit = greedy_request(2, prompt, 2, vec![]);
    let pending = enqueued(submit_request(
        &pair.handle,
        hit.clone(),
        descriptors(&projected(12, image, 0)),
    ));
    let a = greedy_request(3, vec![4, 5, 6], 2, vec![]);
    let b = greedy_request(4, vec![7, 8, 9], 2, vec![]);
    let mut a_rx = pair.handle.submit(a.clone());
    let mut b_rx = pair.handle.submit(b.clone());
    resume.send(()).unwrap();
    let mut hit_rx = submitted(pending).await;
    assert_eq!(collect(&mut hit_rx).await, expected_cached(&hit, 8));
    for (r, rx) in [(&first, &mut first_rx), (&a, &mut a_rx), (&b, &mut b_rx)] {
        assert_eq!(collect(rx).await, expected_events(r, false));
    }
    let o = pair.ops.clone();
    let [l0, _] = pair.logs.clone();
    finish(pair);
    let all = ops(&o[0]);
    assert_eq!(ops(&o[1]), all);
    let image_run = runs(&l0)
        .iter()
        .position(|run| !run.image_slices.is_empty())
        .unwrap();
    let batches: Vec<_> = all
        .iter()
        .filter_map(|op| match op {
            Op::PrefillBatch { runs, .. } => Some(runs.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(batches.len(), 1, "{all:?}");
    assert_eq!(batches[0].len(), 2);
    assert!(!batches[0].contains(&image_run));
    assert!(
        all.contains(&Op::Prefill {
            run: image_run,
            tokens: 4
        }),
        "{all:?}"
    );
}
