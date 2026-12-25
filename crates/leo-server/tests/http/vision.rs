use super::*;
use leo_engine::vision::{
    ImageLayout, ImageRequest, ImageSpan, ImageSpans, ProjectedRows, ROW_BYTES, ROWS_NEEDED,
};
use leo_server::{EncodeImages, PreparedImages, ResolvedImages};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};
use tokio::sync::Notify;

const PATH: &str = "/v1/chat/completions";
const INLINE: &str = "data:image/png;base64,AAAA";
const IMAGE_TOKEN: u32 = 129264;
const WAIT: Duration = Duration::from_secs(3);

/// How the fake engine answers an image submission.
#[derive(Clone, Copy, PartialEq)]
enum Rows {
    /// Its KV prefix cache covers every span: rows are never needed.
    Covered,
    /// Cold: `ROWS_NEEDED` unless every span has its rows.
    Needed,
    /// `ROWS_NEEDED` every time (a vote that keeps shrinking).
    Always,
}

struct VisionEngine {
    text: Arc<FakeEngine>,
    rows: Rows,
    /// Every image submission: its request id and how many spans came with rows.
    submissions: Mutex<Vec<(u64, usize)>>,
    /// Notified when a submission with every row arrives, which then never completes.
    hold_full: Mutex<Option<Arc<Notify>>>,
}

impl VisionEngine {
    fn submissions(&self) -> Vec<(u64, usize)> {
        self.submissions.lock().unwrap().clone()
    }
}

impl Engine for VisionEngine {
    fn submit_checked(&self, request: Request, ctx: leo_obs::request::Ctx) -> CheckedSubmit<'_> {
        assert!(!request.prompt.contains(&IMAGE_TOKEN));
        self.text.submit_checked(request, ctx)
    }

    fn submit_image_checked(
        &self,
        request: Request,
        images: ImageRequest,
        _: leo_obs::request::Ctx,
    ) -> CheckedSubmit<'_> {
        Box::pin(async move {
            assert_eq!(request.prompt[0], IMAGE_TOKEN);
            let layout = images.layout();
            assert_eq!(layout.ctx_len() as usize, request.prompt.len() - 1);
            assert_eq!(layout.spans()[0].identity, [42; 32]);
            let with_rows = images.rows().map_or(0, |r| r.spans().len());
            self.submissions
                .lock()
                .unwrap()
                .push((request.id, with_rows));
            let complete = with_rows == layout.spans().len();
            let hold = self.hold_full.lock().unwrap().take_if(|_| complete);
            if let Some(entered) = hold {
                entered.notify_one();
                std::future::pending::<()>().await;
            }
            let needed = match self.rows {
                Rows::Covered => false,
                Rows::Needed => !complete,
                Rows::Always => true,
            };
            let events = if needed {
                let (tx, rx) = unbounded_channel();
                tx.send(Event::Error {
                    id: request.id,
                    msg: ROWS_NEEDED.into(),
                })
                .unwrap();
                rx
            } else {
                self.text.play(request)
            };
            Submission {
                events: Ok(events),
                max_prompt_tokens: None,
            }
        })
    }

    fn cancel(&self, id: u64) {
        self.text.cancel(id);
    }
}

struct Hold {
    entered: Arc<Notify>,
    cancelled: Arc<Notify>,
    finish: mpsc::Receiver<()>,
}

/// Holds an encode until the request is cancelled, like [`Hold`] for preparation.
#[derive(Clone)]
struct EncodeHold {
    entered: Arc<Notify>,
    cancelled: Arc<Notify>,
}

struct VisionChat {
    text: Arc<FakeChat>,
    hold: Mutex<Option<Hold>>,
    /// Whether the fake vision cache holds the image (rows sent on the optimistic pass).
    cached: AtomicBool,
    /// Encodes run (deferred encodes called).
    encodes: Arc<AtomicUsize>,
    encode_hold: Mutex<Option<EncodeHold>>,
}

struct FakeEncoder {
    layout: ImageLayout,
    encodes: Arc<AtomicUsize>,
    hold: Option<EncodeHold>,
}

fn image_rows() -> ProjectedRows {
    ProjectedRows::new(1, vec![7; ROW_BYTES]).unwrap()
}

impl EncodeImages for FakeEncoder {
    fn encode(self: Box<Self>, cancelled: &AtomicBool) -> Result<ResolvedImages, ChatError> {
        self.encodes.fetch_add(1, Ordering::SeqCst);
        if let Some(hold) = self.hold {
            hold.entered.notify_one();
            let until = Instant::now() + WAIT;
            while !cancelled.load(Ordering::Relaxed) && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(cancelled.load(Ordering::Relaxed));
            hold.cancelled.notify_one();
            return Err(ChatError::Internal {
                message: "request cancelled".into(),
            });
        }
        let spans = ImageSpans::new(self.layout, vec![image_rows()]).unwrap();
        Ok(ResolvedImages {
            spans,
            hits: 0,
            misses: 1,
        })
    }
}

impl ChatFormat for VisionChat {
    fn vision_enabled(&self) -> bool {
        true
    }

    fn prepare(&self, body: &Value, context: u32) -> Result<Prepared, ChatError> {
        self.text.prepare(body, context)
    }

    fn prepare_vision(
        &self,
        body: &Value,
        context: u32,
        cancelled: &AtomicBool,
    ) -> Result<(Prepared, Option<PreparedImages>), ChatError> {
        match body["messages"][0]["content"][0]["image_url"]["url"].as_str() {
            Some(INLINE) => {}
            Some("data:image/png;base64,FAIL") => {
                return Err(ChatError::Internal {
                    message: "encoder failed".into(),
                });
            }
            _ => return Err(invalid("expected an inline image")),
        }
        let hold = self.hold.lock().unwrap().take();
        if let Some(hold) = hold {
            hold.entered.notify_one();
            let until = Instant::now() + WAIT;
            while !cancelled.load(Ordering::Relaxed) && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(cancelled.load(Ordering::Relaxed));
            hold.cancelled.notify_one();
            hold.finish.recv_timeout(WAIT).unwrap();
            return Err(ChatError::Internal {
                message: "request cancelled".into(),
            });
        }
        let mut text = body.clone();
        text["messages"][0]["content"] = json!("test");
        let mut prepared = self.text.prepare(&text, context)?;
        prepared.prompt[0] = IMAGE_TOKEN;
        let layout = ImageLayout::new(
            (prepared.prompt.len() - 1) as u32,
            vec![ImageSpan {
                start: 0,
                rows: 1,
                identity: [42; 32],
            }],
        )
        .unwrap();
        let images = if self.cached.load(Ordering::SeqCst) {
            let spans = ImageSpans::new(layout, vec![image_rows()]).unwrap();
            PreparedImages {
                request: ImageRequest::full(spans),
                hits: 1,
                encoder: None,
            }
        } else {
            PreparedImages {
                request: ImageRequest::new(layout.clone(), None).unwrap(),
                hits: 0,
                encoder: Some(Box::new(FakeEncoder {
                    layout,
                    encodes: self.encodes.clone(),
                    hold: self.encode_hold.lock().unwrap().take(),
                })),
            }
        };
        Ok((prepared, Some(images)))
    }
}

fn vision_app_with(
    script: Script,
    rows: Rows,
    hold: Option<Hold>,
) -> (Router, Arc<VisionEngine>, Arc<VisionChat>) {
    let engine = Arc::new(VisionEngine {
        text: FakeEngine::new(script),
        rows,
        submissions: Default::default(),
        hold_full: Mutex::new(None),
    });
    let chat = Arc::new(VisionChat {
        text: FakeChat::new(),
        hold: Mutex::new(hold),
        cached: AtomicBool::new(false),
        encodes: Default::default(),
        encode_hold: Mutex::new(None),
    });
    (
        router(
            engine.clone(),
            Arc::new(FakeCodec),
            chat.clone(),
            config(1000),
            None,
        ),
        engine,
        chat,
    )
}

fn vision_app(script: Script, hold: Option<Hold>) -> (Router, Arc<VisionEngine>) {
    let (app, engine, _) = vision_app_with(script, Rows::Needed, hold);
    (app, engine)
}

fn image(stream: bool, part: Value) -> HttpRequest<Body> {
    post(
        PATH,
        json!({"stream": stream, "messages": [{"role": "user", "content": [part]}]}),
    )
}

fn inline(stream: bool) -> HttpRequest<Body> {
    image(
        stream,
        json!({"type": "image_url", "image_url": {"url": INLINE}}),
    )
}

fn text_chat() -> HttpRequest<Body> {
    post(
        PATH,
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "image_url"}]}]}),
    )
}

const VISION_HEADERS: [&str; 5] = [
    "x-leo-vision-images",
    "x-leo-vision-hits",
    "x-leo-vision-misses",
    "x-leo-vision-kv-only",
    "x-leo-vision-retries",
];

fn no_vision_headers(r: &axum::response::Response) {
    for h in VISION_HEADERS {
        assert!(!r.headers().contains_key(h), "{h}");
    }
}

/// The counters `[images, hits, misses (encoded), kv_only, retries]` of a response.
fn vision_counts(r: &axum::response::Response) -> [u64; 5] {
    VISION_HEADERS.map(|h| r.headers()[h].to_str().unwrap().parse().unwrap())
}

/// One successful image request, its body checked to answer `ok` exactly once (one role chunk and one `ok` in SSE):
/// its counters for JSON; SSE carries none (they are in the log line only).
async fn answer(app: &Router, stream: bool) -> Option<[u64; 5]> {
    let r = app.clone().oneshot(inline(stream)).await.unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    if stream {
        no_vision_headers(&r);
        assert_eq!(r.headers()["content-type"], "text/event-stream");
        let body = to_bytes(r.into_body(), 1 << 16).await.unwrap();
        let data = sse_data(std::str::from_utf8(&body).unwrap());
        assert_eq!(data.last().unwrap(), "[DONE]");
        let chunks: Vec<Value> = data[..data.len() - 1]
            .iter()
            .map(|d| serde_json::from_str(d).unwrap())
            .collect();
        let ids: HashSet<_> = chunks.iter().map(|c| c["id"].clone()).collect();
        assert_eq!(ids.len(), 1);
        let roles = chunks
            .iter()
            .filter(|c| c["choices"][0]["delta"].get("role").is_some())
            .count();
        assert_eq!(roles, 1);
        assert_eq!(delta_text(&chunks, "content"), "ok");
        assert!(chunks.iter().all(|c| c.get("error").is_none()));
        None
    } else {
        let counts = vision_counts(&r);
        let (_, body) = json_of(r).await;
        assert_eq!(body["choices"][0]["message"]["content"], "ok");
        Some(counts)
    }
}

/// The engine takes the spans from its KV prefix cache: no encode, every span KV-only, one submission.
#[tokio::test]
async fn covered_images_are_never_encoded() {
    let (app, engine, chat) =
        vision_app_with(Script::Text("ok", FinishReason::Stop), Rows::Covered, None);
    for stream in [false, true, false] {
        let counts = answer(&app, stream).await;
        assert_eq!(counts, (!stream).then_some([1, 0, 0, 1, 0]));
    }
    assert_eq!(chat.encodes.load(Ordering::SeqCst), 0);
    assert!(engine.submissions().iter().all(|&(_, rows)| rows == 0));
    assert_eq!(engine.submissions().len(), 3);
    // The text path is unchanged and reports no image counters.
    for request in [
        text_chat(),
        post("/v1/completions", json!({"prompt": "image_url"})),
        HttpRequest::get("/v1/models").body(Body::empty()).unwrap(),
    ] {
        let r = app.clone().oneshot(request).await.unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        no_vision_headers(&r);
        if let (_, body) = json_of(r).await
            && body["object"] == "list"
        {
            assert_eq!(body["data"][0].as_object().unwrap().len(), 5);
            assert_eq!(
                body["data"][0]["input_modalities"],
                json!(["text", "image"])
            );
        }
    }
}

/// A cold request: `ROWS_NEEDED`, one encode, one resubmission of the same id with every row; the client sees a
/// single answer (one role chunk in SSE) and the retry in its counters. With the rows cached, the next request
/// sends them up front: no encode, no retry.
#[tokio::test]
async fn rows_needed_encodes_once_and_resubmits_the_same_request() {
    let (app, engine, chat) =
        vision_app_with(Script::Text("ok", FinishReason::Stop), Rows::Needed, None);
    for (n, stream) in [false, true].into_iter().enumerate() {
        let counts = answer(&app, stream).await;
        assert_eq!(counts, (!stream).then_some([1, 0, 1, 0, 1]));
        assert_eq!(chat.encodes.load(Ordering::SeqCst), n + 1);
        let s = engine.submissions();
        let (first, second) = (s[2 * n], s[2 * n + 1]);
        assert_eq!((first.1, second.1), (0, 1));
        assert_eq!(first.0, second.0);
    }
    assert_eq!(engine.text.seen.lock().unwrap().len(), 2);
    assert!(engine.text.cancelled.lock().unwrap().is_empty());

    chat.cached.store(true, Ordering::SeqCst);
    for stream in [false, true] {
        let counts = answer(&app, stream).await;
        assert_eq!(counts, (!stream).then_some([1, 1, 0, 0, 0]));
    }
    assert_eq!(chat.encodes.load(Ordering::SeqCst), 2);
    assert_eq!(engine.submissions().len(), 6);
}

/// Follow-ups whose image the vision cache evicted (a zero-byte cache) but the KV prefix cache covers: zero
/// encodes however many turns.
#[tokio::test]
async fn evicted_images_follow_ups_need_no_encode() {
    let (app, _, chat) =
        vision_app_with(Script::Text("ok", FinishReason::Stop), Rows::Covered, None);
    let mut kv_only = 0;
    for _ in 0..4 {
        let [_, hits, misses, kv, retries] = answer(&app, false).await.unwrap();
        assert_eq!((hits, misses, retries), (0, 0, 0));
        kv_only += kv;
    }
    assert_eq!(kv_only, 4);
    assert_eq!(chat.encodes.load(Ordering::SeqCst), 0);
}

/// A second `ROWS_NEEDED` is a retryable 503 with no counters (JSON); in SSE, whose headers went out at once, it is
/// the stream's only event, an error, with no role chunk before it.
#[tokio::test]
async fn a_second_rows_needed_is_503() {
    let (app, engine, chat) =
        vision_app_with(Script::Text("ok", FinishReason::Stop), Rows::Always, None);
    let r = app.clone().oneshot(inline(false)).await.unwrap();
    no_vision_headers(&r);
    let (status, body) = json_of(r).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["error"]["type"], "server_error");

    let r = app.clone().oneshot(inline(true)).await.unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    assert_eq!(r.headers()["content-type"], "text/event-stream");
    no_vision_headers(&r);
    let body = to_bytes(r.into_body(), 1 << 16).await.unwrap();
    let data = sse_data(std::str::from_utf8(&body).unwrap());
    assert_eq!(data.len(), 2, "{data:?}");
    let error: Value = serde_json::from_str(&data[0]).unwrap();
    assert_eq!(error["error"]["type"], "server_error");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("retry")
    );
    assert_eq!(data[1], "[DONE]");

    assert_eq!(chat.encodes.load(Ordering::SeqCst), 2);
    assert_eq!(engine.submissions().len(), 4);
    assert!(engine.text.seen.lock().unwrap().is_empty());
    // A request that already sent every row cannot be helped by a retry: one submission, then 503.
    chat.cached.store(true, Ordering::SeqCst);
    let r = app.clone().oneshot(inline(false)).await.unwrap();
    assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(engine.submissions().len(), 5);
    assert_eq!(chat.encodes.load(Ordering::SeqCst), 2);
    let text = app.clone().oneshot(text_chat()).await.unwrap();
    assert_eq!(text.status(), StatusCode::OK);
}

/// SSE headers go out before the retry's encode; a client gone during that encode cancels it; nothing is
/// resubmitted; the encode keeps the preparation slot until it exits, and the next image request is served.
#[tokio::test]
async fn cancel_during_the_retry_encode() {
    let (app, engine, chat) =
        vision_app_with(Script::Text("ok", FinishReason::Stop), Rows::Needed, None);
    let entered = Arc::new(Notify::new());
    let cancelled = Arc::new(Notify::new());
    *chat.encode_hold.lock().unwrap() = Some(EncodeHold {
        entered: entered.clone(),
        cancelled: cancelled.clone(),
    });
    let r = app.clone().oneshot(inline(true)).await.unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    assert_eq!(r.headers()["content-type"], "text/event-stream");
    let body = tokio::spawn(to_bytes(r.into_body(), 1 << 16));
    tokio::time::timeout(WAIT, entered.notified())
        .await
        .unwrap();
    body.abort();
    tokio::time::timeout(WAIT, cancelled.notified())
        .await
        .unwrap();
    assert_eq!(engine.submissions().len(), 1);
    let served = tokio::time::timeout(WAIT, async {
        loop {
            let r = app.clone().oneshot(inline(false)).await.unwrap();
            if r.status() != StatusCode::SERVICE_UNAVAILABLE {
                break r;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(served.status(), StatusCode::OK);
    assert_eq!(vision_counts(&served), [1, 0, 1, 0, 1]);
    assert_eq!(chat.encodes.load(Ordering::SeqCst), 2);
}

/// A client gone while the resubmission itself is pending cancels the resubmitted request on the engine.
#[tokio::test]
async fn cancel_during_the_resubmission() {
    let (app, engine, _) =
        vision_app_with(Script::Text("ok", FinishReason::Stop), Rows::Needed, None);
    let entered = Arc::new(Notify::new());
    *engine.hold_full.lock().unwrap() = Some(entered.clone());
    let request = tokio::spawn(app.clone().oneshot(inline(false)));
    tokio::time::timeout(WAIT, entered.notified())
        .await
        .unwrap();
    request.abort();
    let id = engine.submissions()[1].0;
    tokio::time::timeout(WAIT, async {
        while !engine.text.cancelled.lock().unwrap().contains(&id) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
}

/// The engine may let an image request wait for memory. Meanwhile others can prepare and submit their images, whether the
/// first one waits with its first submission or after an encode.
#[tokio::test]
async fn a_waiting_image_request_does_not_block_the_next_ones() {
    for cached in [true, false] {
        let (app, engine, chat) =
            vision_app_with(Script::Text("ok", FinishReason::Stop), Rows::Needed, None);
        chat.cached.store(cached, Ordering::SeqCst);
        let entered = Arc::new(Notify::new());
        *engine.hold_full.lock().unwrap() = Some(entered.clone());
        let waiting = tokio::spawn(app.clone().oneshot(inline(false)));
        tokio::time::timeout(WAIT, entered.notified())
            .await
            .unwrap();
        let next = app.clone().oneshot(inline(false));
        let next = tokio::time::timeout(WAIT, next).await.unwrap().unwrap();
        assert_eq!(next.status(), StatusCode::OK, "cached: {cached}");
        assert!(!waiting.is_finished());
        waiting.abort();
    }
}
#[tokio::test]
async fn disabled_malformed_and_failed_images_are_not_submitted() {
    let old_engine = FakeEngine::new(Script::Fail);
    let r = app(&old_engine).oneshot(inline(false)).await.unwrap();
    assert_eq!(r.status(), StatusCode::BAD_REQUEST);
    no_vision_headers(&r);
    assert!(old_engine.seen.lock().unwrap().is_empty());

    let (app, engine) = vision_app(Script::Fail, None);
    for (part, status, message) in [
        (
            json!({"type": "image_url"}),
            StatusCode::BAD_REQUEST,
            "expected an inline image",
        ),
        (
            json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}),
            StatusCode::BAD_REQUEST,
            "expected an inline image",
        ),
        (
            json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,FAIL"}}),
            StatusCode::INTERNAL_SERVER_ERROR,
            "encoder failed",
        ),
    ] {
        let r = app.clone().oneshot(image(false, part)).await.unwrap();
        no_vision_headers(&r);
        let (actual, body) = json_of(r).await;
        assert_eq!(actual, status);
        assert_eq!(body["error"]["message"], message);
    }
    assert!(engine.submissions().is_empty());
    assert!(engine.text.seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn cancelling_preparation_keeps_its_permit_until_worker_exits() {
    use tokio::io::AsyncWriteExt;
    let entered = Arc::new(Notify::new());
    let cancelled = Arc::new(Notify::new());
    let (release, finish) = mpsc::channel();
    let (app, engine) = vision_app(
        Script::Text("ok", FinishReason::Stop),
        Some(Hold {
            entered: entered.clone(),
            cancelled: cancelled.clone(),
            finish,
        }),
    );
    let listener = leo_server::bind(0).await.unwrap();
    let mut client = tokio::net::TcpStream::connect(listener.local_addr().unwrap())
        .await
        .unwrap();
    let served = app.clone();
    let server = tokio::spawn(async move { axum::serve(listener, served).await });
    let body = to_bytes(inline(false).into_body(), 4096).await.unwrap();
    let request = format!(
        "POST {PATH} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    client.write_all(request.as_bytes()).await.unwrap();
    client.write_all(&body).await.unwrap();
    tokio::time::timeout(WAIT, entered.notified())
        .await
        .unwrap();
    drop(client);
    tokio::time::timeout(WAIT, cancelled.notified())
        .await
        .unwrap();

    let busy = app.clone().oneshot(inline(false)).await.unwrap();
    assert_eq!(busy.status(), StatusCode::SERVICE_UNAVAILABLE);
    no_vision_headers(&busy);
    let text = app.clone().oneshot(text_chat()).await.unwrap();
    assert_eq!(text.status(), StatusCode::OK);
    assert!(engine.submissions().is_empty());
    release.send(()).unwrap();
    let retry = tokio::time::timeout(WAIT, async {
        loop {
            let response = app.clone().oneshot(inline(false)).await.unwrap();
            if response.status() != StatusCode::SERVICE_UNAVAILABLE {
                break response;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(retry.status(), StatusCode::OK);
    assert_eq!(engine.submissions().len(), 2);
    server.abort();
}

/// With images a body has at most 2 MiB, without them as much as on a text-only server.
#[tokio::test]
async fn vision_ingress_bounds_body_bytes() {
    let (app, engine) = vision_app(Script::Text("ok", FinishReason::Stop), None);
    let padded = |request: HttpRequest<Body>, len: usize| {
        let app = app.clone();
        async move {
            let mut body = to_bytes(request.into_body(), 4096).await.unwrap().to_vec();
            body.resize(len, b' ');
            let request = HttpRequest::post(PATH).body(Body::from(body)).unwrap();
            app.oneshot(request).await.unwrap().status()
        }
    };
    assert_eq!(padded(inline(false), 2 << 20).await, StatusCode::OK);
    let images = engine.submissions().len();
    for (request, len, status) in [
        (inline(false), (2 << 20) + 1, StatusCode::PAYLOAD_TOO_LARGE),
        (text_chat(), (2 << 20) + 1, StatusCode::OK),
        (text_chat(), super::LARGE_BODY, StatusCode::OK),
        (
            text_chat(),
            super::LARGE_BODY + 1,
            StatusCode::PAYLOAD_TOO_LARGE,
        ),
    ] {
        assert_eq!(padded(request, len).await, status, "{len}");
    }
    assert_eq!(engine.submissions().len(), images, "no image got through");
}

/// Five long bodies whose rest takes 14 s each, once it is asked for. They have one turn after the other, the last one after 56 s:
/// the wait counts neither against their 15 s nor against the upload slots.
#[tokio::test(start_paused = true)]
async fn vision_ingress_long_bodies_wait_for_their_turn_without_a_slot_or_a_deadline() {
    let (app, _) = vision_app(Script::Text("ok", FinishReason::Stop), None);
    let text = to_bytes(text_chat().into_body(), 4096).await.unwrap();
    let start = tokio::time::Instant::now();
    let waiting = Arc::new(tokio::sync::Semaphore::new(0));
    let long = |_| {
        let (text, waiting) = (text.clone(), waiting.clone());
        let head = futures::stream::once(async move {
            waiting.add_permits(1);
            Ok::<_, std::io::Error>(vec![b' '; (2 << 20) + 1].into())
        });
        let rest = futures::stream::once(async move {
            tokio::time::sleep(Duration::from_secs(14)).await;
            Ok(text)
        });
        let body = Body::from_stream(futures::StreamExt::chain(head, rest));
        let request = HttpRequest::post(PATH).body(body).unwrap();
        tokio::spawn(app.clone().oneshot(request))
    };
    let tasks: Vec<_> = (0..5).map(long).collect();
    drop(waiting.acquire_many(5).await.unwrap());
    let short = app.clone().oneshot(text_chat()).await.unwrap();
    assert_eq!(short.status(), StatusCode::OK);
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "no slot was taken"
    );
    for task in tasks {
        assert_eq!(task.await.unwrap().unwrap().status(), StatusCode::OK);
    }
    let took = start.elapsed().as_secs();
    assert!((70..72).contains(&took), "one at a time: {took} s");
}
#[tokio::test]
async fn vision_ingress_queues_text_uploads_without_reading_waiting_bodies() {
    let (app, _) = vision_app(Script::Text("ok", FinishReason::Stop), None);
    let text = to_bytes(text_chat().into_body(), 4096).await.unwrap();
    let mut uploads = Vec::new();
    for _ in 0..4 {
        let polled = Arc::new(Notify::new());
        let notify = polled.clone();
        let (release, ready) = tokio::sync::oneshot::channel();
        let text = text.clone();
        let body = Body::from_stream(futures::stream::once(async move {
            notify.notify_one();
            ready.await.map_err(std::io::Error::other)?;
            Ok::<_, std::io::Error>(text)
        }));
        let request = HttpRequest::post(PATH).body(body).unwrap();
        let task = tokio::spawn(app.clone().oneshot(request));
        tokio::time::timeout(WAIT, polled.notified()).await.unwrap();
        uploads.push((release, task));
    }
    let polled = Arc::new(AtomicBool::new(false));
    let body_polled = polled.clone();
    let fifth_body = Body::from_stream(futures::stream::once(async move {
        body_polled.store(true, Ordering::Relaxed);
        Ok::<_, std::io::Error>(text)
    }));
    let fifth = HttpRequest::post(PATH).body(fifth_body).unwrap();
    let mut fifth = std::pin::pin!(app.oneshot(fifth));
    assert!(
        futures::poll!(&mut fifth).is_pending(),
        "fifth text upload must wait"
    );
    assert!(
        !polled.load(Ordering::Relaxed),
        "queued body must not be read"
    );

    // Release one slot, so the fifth upload can finish while the other three are still stalled.
    let (release, task) = uploads.pop().unwrap();
    release.send(()).unwrap();
    let response = tokio::time::timeout(WAIT, fifth).await.unwrap().unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(polled.load(Ordering::Relaxed));
    let remaining = uploads.into_iter().map(|(release, task)| {
        release.send(()).unwrap();
        task
    });
    for task in std::iter::once(task).chain(remaining) {
        assert_eq!(
            tokio::time::timeout(WAIT, task)
                .await
                .unwrap()
                .unwrap()
                .unwrap()
                .status(),
            StatusCode::OK
        );
    }
}
