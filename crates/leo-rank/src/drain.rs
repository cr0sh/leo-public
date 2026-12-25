//! Graceful HTTP drain and a transparent, cancellable engine-event relay.

use std::{future::Future, sync::Arc, time::Duration};

use leo_engine::vision::ImageRequest;
use leo_engine::{CheckedSubmit, Engine, Event, Request, Submission};
use tokio::sync::{mpsc, watch};
use tokio::time::Instant;

const SHUTDOWN: &str = "server shutting down (preempted by a timed run); retry later";

async fn drain_deadline(mut deadline: watch::Receiver<Option<Instant>>) {
    loop {
        let at = *deadline.borrow_and_update();
        if let Some(at) = at {
            tokio::time::sleep_until(at).await;
            return;
        }
        if deadline.changed().await.is_err() {
            return std::future::pending().await;
        }
    }
}

#[derive(Clone)]
pub struct DrainEngine {
    inner: Arc<dyn Engine>,
    deadline: watch::Receiver<Option<Instant>>,
}

impl DrainEngine {
    pub fn new(inner: Arc<dyn Engine>) -> (Self, watch::Sender<Option<Instant>>) {
        let (tx, deadline) = watch::channel(None);
        (Self { inner, deadline }, tx)
    }
}

impl Engine for DrainEngine {
    fn max_prompt_tokens(&self) -> Option<u32> {
        self.inner.max_prompt_tokens()
    }

    fn cancel(&self, id: u64) {
        self.inner.cancel(id);
    }

    /// Forwards the request's observability context, so the engine fills its row and spans.
    fn submit_checked(&self, request: Request, ctx: leo_obs::request::Ctx) -> CheckedSubmit<'_> {
        let id = request.id;
        self.checked(id, move || self.inner.submit_checked(request, ctx))
    }

    fn submit_image_checked(
        &self,
        request: Request,
        images: ImageRequest,
        ctx: leo_obs::request::Ctx,
    ) -> CheckedSubmit<'_> {
        let id = request.id;
        self.checked(id, move || {
            self.inner.submit_image_checked(request, images, ctx)
        })
    }
}

impl DrainEngine {
    fn checked<'a>(
        &'a self,
        id: u64,
        submit: impl FnOnce() -> CheckedSubmit<'a> + Send + 'a,
    ) -> CheckedSubmit<'a> {
        Box::pin(async move {
            tokio::select! {
                biased;
                _ = drain_deadline(self.deadline.clone()) => {
                    self.inner.cancel(id);
                    let (tx, rx) = mpsc::unbounded_channel();
                    let _ = tx.send(Event::Error { id, msg: SHUTDOWN.into() });
                    Submission { events: Ok(rx), max_prompt_tokens: None }
                }
                mut submission = submit() => {
                    submission.events = submission.events.map(|input| self.relay(id, input));
                    submission
                }
            }
        })
    }

    /// Relays request `id`'s events from `input`, ending it with an error at the drain deadline.
    fn relay(
        &self,
        id: u64,
        mut input: mpsc::UnboundedReceiver<Event>,
    ) -> mpsc::UnboundedReceiver<Event> {
        let inner = self.inner.clone();
        let deadline = drain_deadline(self.deadline.clone());
        let (tx, rx) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            tokio::pin!(deadline);
            loop {
                tokio::select! {
                    biased;
                    _ = tx.closed() => break,
                    _ = &mut deadline => {
                        let _ = tx.send(Event::Error { id, msg: SHUTDOWN.into() });
                        inner.cancel(id);
                        break;
                    }
                    event = input.recv() => {
                        let Some(event) = event else { break };
                        let terminal = matches!(event, Event::Done { .. } | Event::Error { .. });
                        if tx.send(event).is_err() || terminal { break; }
                    }
                }
            }
        });
        rx
    }
}

/// Stop accepting at the signal, allow the grace period, and bound stalled HTTP connections.
pub async fn serve(
    listener: tokio::net::TcpListener,
    app: axum::Router,
    deadline: watch::Sender<Option<Instant>>,
    grace: Duration,
    signal: impl Future<Output = ()>,
) -> std::io::Result<()> {
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel();
    let server = async {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stop_rx.await;
            })
            .await
    };
    tokio::pin!(server);
    tokio::pin!(signal);
    tokio::select! {
        result = &mut server => result,
        _ = &mut signal => {
            let span = tracing::info_span!("drain", grace_s = grace.as_secs_f64());
            span.in_scope(|| tracing::info!("draining: no new requests"));
            let at = Instant::now() + grace;
            deadline.send_replace(Some(at));
            let _ = stop_tx.send(());
            let drained = tokio::time::timeout_at(at + Duration::from_secs(5), &mut server);
            match tracing::Instrument::instrument(drained, span).await {
                Ok(result) => result,
                Err(_) => Ok(()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use leo_engine::{FinishReason, SamplingParams};
    use leo_obs::request::Ctx;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn accepted<'a>(events: mpsc::UnboundedReceiver<Event>) -> CheckedSubmit<'a> {
        Box::pin(std::future::ready(Submission {
            events: Ok(events),
            max_prompt_tokens: None,
        }))
    }

    /// Submits [`request`] through `engine`, which accepts it.
    async fn submit(engine: &DrainEngine) -> mpsc::UnboundedReceiver<Event> {
        let ctx = Ctx::new(tracing::Span::none(), "test");
        engine.submit_checked(request(), ctx).await.events.unwrap()
    }
    struct Fake {
        cancelled: Arc<AtomicBool>,
        short: bool,
    }
    impl Engine for Fake {
        fn submit_checked(&self, r: Request, _: Ctx) -> CheckedSubmit<'_> {
            let (tx, rx) = mpsc::unbounded_channel();
            let short = self.short;
            tokio::spawn(async move {
                let _ = tx.send(Event::Token {
                    id: r.id,
                    step: 0,
                    token: 1,
                    logprob: Some(-0.5),
                    top: vec![],
                });
                if short {
                    let _ = tx.send(Event::Done {
                        id: r.id,
                        reason: FinishReason::Length,
                        prompt_tokens: 1,
                        completion_tokens: 1,
                        cached_tokens: 0,
                    });
                } else {
                    tx.closed().await;
                }
            });
            accepted(rx)
        }
        fn cancel(&self, _: u64) {
            self.cancelled.store(true, Ordering::SeqCst);
        }
    }
    fn request() -> Request {
        Request {
            id: 7,
            prompt: vec![1],
            params: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                seed: 0,
                max_tokens: 5,
                stop_token_ids: vec![],
                logprobs: false,
                top_logprobs: 0,
                ignore_eos: false,
            },
            priority: 0,
        }
    }
    #[tokio::test]
    async fn relay_preserves_completed_events() {
        let (engine, deadline) = DrainEngine::new(Arc::new(Fake {
            cancelled: Arc::new(AtomicBool::new(false)),
            short: true,
        }));
        deadline.send_replace(Some(Instant::now() + Duration::from_secs(1)));
        let mut rx = submit(&engine).await;
        assert_eq!(
            rx.recv().await,
            Some(Event::Token {
                id: 7,
                step: 0,
                token: 1,
                logprob: Some(-0.5),
                top: vec![],
            })
        );
        assert!(matches!(rx.recv().await, Some(Event::Done { id: 7, .. })));
        assert_eq!(rx.recv().await, None);
    }
    #[tokio::test]
    async fn deadline_cancels_after_forwarding() {
        let cancelled = Arc::new(AtomicBool::new(false));
        let (engine, deadline) = DrainEngine::new(Arc::new(Fake {
            cancelled: cancelled.clone(),
            short: false,
        }));
        let mut rx = submit(&engine).await;
        assert!(matches!(rx.recv().await, Some(Event::Token { .. })));
        deadline.send_replace(Some(Instant::now()));
        assert_eq!(
            rx.recv().await,
            Some(Event::Error {
                id: 7,
                msg: SHUTDOWN.into()
            })
        );
        assert!(cancelled.load(Ordering::SeqCst));
        assert_eq!(rx.recv().await, None);
    }

    #[tokio::test]
    async fn deadline_cancels_pending_checked_submission() {
        use leo_engine::vision::{ImageLayout, ImageSpan, ImageSpans, ProjectedRows, ROW_BYTES};
        #[derive(Default)]
        struct Pending {
            entered: tokio::sync::Notify,
            cancelled: AtomicBool,
        }
        impl Engine for Pending {
            fn cancel(&self, id: u64) {
                assert_eq!(id, 7);
                self.cancelled.store(true, Ordering::SeqCst);
            }
            fn max_prompt_tokens(&self) -> Option<u32> {
                Some(123)
            }
            fn submit_checked(&self, _: Request, _: Ctx) -> CheckedSubmit<'_> {
                Box::pin(async move {
                    self.entered.notify_one();
                    std::future::pending().await
                })
            }
            fn submit_image_checked(
                &self,
                r: Request,
                images: ImageRequest,
                ctx: Ctx,
            ) -> CheckedSubmit<'_> {
                assert_eq!(images.layout().spans()[0].identity, [42; 32]);
                assert!(images.rows().is_some());
                self.submit_checked(r, ctx)
            }
        }
        let layout = ImageLayout::new(
            1,
            vec![ImageSpan {
                start: 0,
                rows: 1,
                identity: [42; 32],
            }],
        )
        .unwrap();
        let images = ImageRequest::full(
            ImageSpans::new(
                layout,
                vec![ProjectedRows::new(1, vec![0; ROW_BYTES]).unwrap()],
            )
            .unwrap(),
        );
        for images in [None, Some(images)] {
            let pending = Arc::new(Pending::default());
            let (engine, deadline) = DrainEngine::new(pending.clone());
            let submit = tokio::spawn(async move {
                let ctx = Ctx::new(tracing::Span::none(), "test");
                if let Some(images) = images {
                    engine.submit_image_checked(request(), images, ctx).await
                } else {
                    engine.submit_checked(request(), ctx).await
                }
            });
            let within = Duration::from_secs(2);
            tokio::time::timeout(within, pending.entered.notified())
                .await
                .unwrap();
            deadline.send_replace(Some(Instant::now()));
            let submission = tokio::time::timeout(within, submit).await.unwrap().unwrap();
            assert_eq!(submission.max_prompt_tokens, None);
            let mut rx = submission.events.unwrap();
            assert_eq!(
                rx.recv().await,
                Some(Event::Error {
                    id: 7,
                    msg: SHUTDOWN.into()
                })
            );
            assert!(pending.cancelled.load(Ordering::SeqCst));
            assert_eq!(rx.recv().await, None);
        }
    }
    #[tokio::test]
    async fn disconnect_drops_inner_receiver() {
        struct Closed(Arc<tokio::sync::Notify>);
        impl Engine for Closed {
            fn submit_checked(&self, _: Request, _: Ctx) -> CheckedSubmit<'_> {
                let (tx, rx) = mpsc::unbounded_channel();
                let notify = self.0.clone();
                tokio::spawn(async move {
                    tx.closed().await;
                    notify.notify_one();
                });
                accepted(rx)
            }
            fn cancel(&self, _: u64) {}
        }
        let notify = Arc::new(tokio::sync::Notify::new());
        let (engine, _deadline) = DrainEngine::new(Arc::new(Closed(notify.clone())));
        drop(submit(&engine).await);
        tokio::time::timeout(Duration::from_secs(1), notify.notified())
            .await
            .unwrap();
    }
    struct Codec;
    impl leo_server::Codec for Codec {
        fn encode(&self, _: &str) -> Result<Vec<u32>, String> {
            Ok(vec![1])
        }
        fn eos_ids(&self) -> Vec<u32> {
            vec![]
        }
        fn token_bytes(&self, _: u32) -> Vec<u8> {
            b"x".to_vec()
        }
        fn decoder(&self) -> Box<dyn leo_server::TokenDecoder> {
            Box::new(Decoder)
        }
    }
    struct Chat;
    impl leo_server::ChatFormat for Chat {
        fn prepare(
            &self,
            _: &serde_json::Value,
            _: u32,
        ) -> Result<leo_server::Prepared, leo_server::ChatError> {
            unreachable!("completion test does not use chat")
        }
    }
    struct Decoder;
    impl leo_server::TokenDecoder for Decoder {
        fn push(&mut self, _: u32) -> String {
            "x".into()
        }
        fn pending_bytes(&self) -> usize {
            0
        }
        fn flush(&mut self) -> String {
            String::new()
        }
    }
    /// The server over `engine`, for text completions only; its rows name `model`.
    fn app(engine: DrainEngine, model: &str) -> axum::Router {
        leo_server::router(
            Arc::new(engine),
            Arc::new(Codec),
            Arc::new(Chat),
            leo_server::ServerConfig {
                model: model.into(),
                aliases: vec![],
                context_tokens: 4096,
                default_max_tokens: 10,
                max_top_logprobs: crate::env::DEFAULT_MAX_TOP_LOGPROBS,
            },
            None,
        )
    }

    const COMPLETION: &str = r#"{"prompt":"x","stream":true}"#;

    /// Connects to `addr` and sends a completion request.
    async fn post_completion(addr: std::net::SocketAddr) -> tokio::net::TcpStream {
        use tokio::io::AsyncWriteExt;
        let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
        let head = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            COMPLETION.len()
        );
        client.write_all(head.as_bytes()).await.unwrap();
        client.write_all(COMPLETION.as_bytes()).await.unwrap();
        client
    }

    /// A client that closes its connection while its request waits for the engine's answer, before any status line: the
    /// submission is dropped, which takes the request back, and the row says why.
    #[tokio::test]
    async fn a_disconnect_before_the_status_line_drops_the_submission() {
        #[derive(Default)]
        struct Waiting {
            entered: tokio::sync::Notify,
            dropped: Arc<tokio::sync::Notify>,
        }
        struct Dropped(Arc<tokio::sync::Notify>);
        impl Drop for Dropped {
            fn drop(&mut self) {
                self.0.notify_one();
            }
        }
        impl Engine for Waiting {
            fn submit_checked(&self, _: Request, ctx: Ctx) -> CheckedSubmit<'_> {
                let dropped = Dropped(self.dropped.clone());
                Box::pin(async move {
                    let _held = (ctx, dropped);
                    self.entered.notify_one();
                    std::future::pending().await
                })
            }
            fn cancel(&self, _: u64) {}
        }
        let rows = leo_obs::rows::capture();
        let waiting = Arc::new(Waiting::default());
        let (engine, _deadline) = DrainEngine::new(waiting.clone());
        let listener = leo_server::bind(0).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = app(engine, "disconnect-while-waiting");
        let server = tokio::spawn(async move { axum::serve(listener, app).await });
        let client = post_completion(addr).await;
        let within = Duration::from_secs(2);
        tokio::time::timeout(within, waiting.entered.notified())
            .await
            .unwrap();
        drop(client);
        tokio::time::timeout(within, waiting.dropped.notified())
            .await
            .unwrap();
        let row = tokio::time::timeout(within, async {
            loop {
                let mut rows = rows.take_table("requests");
                rows.retain(|r| r["model"] == "disconnect-while-waiting");
                if let Some(row) = rows.pop() {
                    break row;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(row["client_disconnect"], true, "{row}");
        server.abort();
    }
    #[tokio::test]
    async fn http_drain_emits_error_done_and_closes_listener() {
        use tokio::io::AsyncReadExt;
        let cancelled = Arc::new(AtomicBool::new(false));
        let (engine, deadline) = DrainEngine::new(Arc::new(Fake {
            cancelled: cancelled.clone(),
            short: false,
        }));
        let app = app(engine, "test");
        let listener = leo_server::bind(0).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (trigger, signal) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(serve(
            listener,
            app,
            deadline,
            Duration::from_millis(100),
            async {
                let _ = signal.await;
            },
        ));
        let mut client = post_completion(addr).await;
        let mut first = [0; 4096];
        let n = tokio::time::timeout(Duration::from_secs(2), client.read(&mut first))
            .await
            .unwrap()
            .unwrap();
        assert!(n > 0);
        trigger.send(()).unwrap();
        let mut rest = Vec::new();
        tokio::time::timeout(Duration::from_secs(2), client.read_to_end(&mut rest))
            .await
            .unwrap()
            .unwrap();
        let response = format!(
            "{}{}",
            String::from_utf8_lossy(&first[..n]),
            String::from_utf8_lossy(&rest)
        );
        assert!(response.contains(SHUTDOWN), "{response}");
        assert!(response.contains("data: [DONE]"), "{response}");
        assert!(response.find(SHUTDOWN) < response.find("data: [DONE]"));
        assert!(cancelled.load(Ordering::SeqCst));
        tokio::time::timeout(Duration::from_secs(1), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(tokio::net::TcpStream::connect(addr).await.is_err());
    }
}
