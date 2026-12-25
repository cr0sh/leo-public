//! leo-server: the OpenAI-compatible HTTP API on rank 0 (`/v1/models`, `/v1/completions`,
//! `/v1/chat/completions`), streaming over SSE or as one JSON response.
//!
//! The server owns text. Completions: it encodes prompts, detokenizes and matches stop strings. Chat: the model's
//! [`ChatFormat`] renders the request into prompt ids and its parser turns the output into reasoning, content and
//! tool calls (and matches the request's stop sequences). The server cancels the engine when a stop sequence ends
//! the output or the client disconnects (the response future or stream is dropped). On request Leo reports the
//! sampled token's raw logprob and ranked alternatives.
//!
//! Observability: every request on the two generation endpoints gets a `request` span (with an `encode` or
//! `chat.encode` child; the engine's spans hang below it) and one `requests` row, errors before the engine
//! included ([`generation::Track`]). No prompt or output text goes into either.

mod api;
mod chat;
mod codec;
mod generation;
mod render;
mod stop;
mod vision;

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::Router;
use axum::body::{Body, BodyDataStream, HttpBody};
use axum::extract::{Request as HttpRequest, State};
use axum::http::{HeaderValue, StatusCode};
use axum::response::sse::{Event as Sse, KeepAlive};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures::{StreamExt, stream};
use leo_engine::timeline::ServeTimeline;
use leo_engine::{Engine, MAX_TOP_LOGPROBS, Request, SamplingParams};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, SemaphorePermit};

pub use api::ApiError;
pub use chat::{
    ChatDelta, ChatError, ChatFinish, ChatFormat, ChatParser, DeltaFuture, EncodeImages,
    EngineFinish, Prepared, PreparedImages, ResolvedImages, TokenLogprob, TopLogprob,
};
pub use codec::{Codec, TokenDecoder};

use api::{ChatRequest, CompletionRequest};
use generation::{Generation, NO_TOKEN_STEP, Piece, Step, Text, Track};
use render::{Kind, Meta, Output};

pub struct ServerConfig {
    /// Model id reported by `/v1/models` and echoed in responses.
    pub model: String,
    /// Other model names a chat request may name (e.g. the checkpoint's); any other name gets a 404.
    pub aliases: Vec<String>,
    /// `max_tokens` of a completion request that has none (chat takes the chat format's default).
    pub default_max_tokens: u32,
    /// The model's context length (prompt plus completion), passed to the chat format.
    pub context_tokens: u32,
    /// Maximum number of ranked alternatives a request can ask for.
    pub max_top_logprobs: u32,
}

struct AppState {
    engine: Arc<dyn Engine>,
    codec: Arc<dyn Codec>,
    chat: Arc<dyn ChatFormat>,
    config: ServerConfig,
    next_id: AtomicU64,
    vision: Option<VisionGate>,
    /// The one body over [`BODY`] that is read, parsed and tokenized.
    large: Arc<Semaphore>,
    timeline: Option<ServeTimeline>,
}

struct VisionGate {
    /// Bodies of up to [`BODY`] that are buffered or parsed at once. A longer one gives its slot back for `AppState::large`.
    uploads: Semaphore,
    prepare: Arc<Semaphore>,
    /// Requests that keep their image files for a possible retry (from preparation until their first event).
    held: Arc<Semaphore>,
}

/// The longest body that any number of requests may send at once, and the longest one with images.
const BODY: usize = 2 << 20;
/// The longest body: 8 bytes for each token of a context of 1M, and 64 KiB for the rest of the request. A token of prose or code
/// takes 2.8 to 4.2 bytes, one of Chinese or Russian 6 to 7, a token id with a comma and a space 8 at most. Text whose client
/// escapes everything but ASCII as `\uXXXX` can need more: then the prompt has to be shorter. Reading, parsing and tokenizing
/// one takes memory that no price covers (0.4 GB for 1M tokens, 2.2 at worst, docs/ops.md section 8, "Prompts up to 1M
/// tokens"), so one is taken at a time.
const LARGE_BODY: usize = (8 << 20) + (64 << 10);
/// How long an upload may take: with vision on that of the first [`BODY`] bytes, with the wait for a slot; of a longer body the
/// rest, from its turn on.
const UPLOAD_LIMIT: Duration = Duration::from_secs(15);

/// How many requests may keep image files for a retry at once (each up to the chat format's per-request file
/// limit).
pub const HELD_IMAGE_REQUESTS: usize = 4;

// An in-flight image must remain the only one being prepared until it moves under the engine's image budget.
struct ImageSubmission {
    images: PreparedImages,
    permit: OwnedSemaphorePermit,
    held: OwnedSemaphorePermit,
}

/// The HTTP API over `engine`, optionally recording the SSE boundary in the rank's clock domain.
pub fn router(
    engine: Arc<dyn Engine>,
    codec: Arc<dyn Codec>,
    chat: Arc<dyn ChatFormat>,
    config: ServerConfig,
    timeline: Option<ServeTimeline>,
) -> Router {
    let vision = chat.vision_enabled().then(|| VisionGate {
        uploads: Semaphore::new(4),
        prepare: Arc::new(Semaphore::new(1)),
        held: Arc::new(Semaphore::new(HELD_IMAGE_REQUESTS)),
    });
    let chat_route = if vision.is_some() {
        post(chat_with_vision)
    } else {
        post(chat_completions)
    };
    let state = Arc::new(AppState {
        engine,
        codec,
        chat,
        config,
        next_id: AtomicU64::new(1),
        vision,
        large: Arc::new(Semaphore::new(1)),
        timeline,
    });
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", chat_route)
        .with_state(state)
}

/// Bind 127.0.0.1:`port` (0 picks a free port).
pub async fn bind(port: u16) -> std::io::Result<tokio::net::TcpListener> {
    tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], port))).await
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

async fn models(State(st): State<Arc<AppState>>) -> Response {
    // Image input is advertised only when the vision route is live (weights loaded at startup).
    let input_modalities = if st.vision.is_some() {
        json!(["text", "image"])
    } else {
        json!(["text"])
    };
    let mut response = Json(json!({
        "object": "list",
        "data": [{"id": st.config.model, "object": "model", "created": now(), "owned_by": "leo",
                  "input_modalities": input_modalities}],
    }))
    .into_response();
    if let Some(limit) = st.engine.max_prompt_tokens() {
        response
            .headers_mut()
            .insert("x-leo-max-prompt-tokens", HeaderValue::from(limit));
    }
    response
}

fn bad_body(e: serde_json::Error) -> ApiError {
    ApiError {
        status: axum::http::StatusCode::BAD_REQUEST,
        kind: "invalid_request_error",
        message: format!("invalid request body: {e}"),
        param: None,
        code: None,
    }
}

fn parse<T: DeserializeOwned>(body: &[u8]) -> Result<T, ApiError> {
    serde_json::from_slice(body).map_err(bad_body)
}

/// A request's body. Whoever has it drops `large` once the prompt is tokenized.
struct Upload<'a> {
    body: Vec<u8>,
    /// Set for one of up to [`BODY`] that needed a slot.
    slot: Option<SemaphorePermit<'a>>,
    /// Set for one over [`BODY`].
    large: Option<OwnedSemaphorePermit>,
}

/// Reads `stream` to its end, or until `body` is longer than `most`.
async fn fill(
    stream: &mut BodyDataStream,
    body: &mut Vec<u8>,
    most: usize,
) -> Result<(), ApiError> {
    while body.len() <= most
        && let Some(chunk) = stream.next().await
    {
        let chunk =
            chunk.map_err(|e| ApiError::invalid("body", format!("reading the body: {e}")))?;
        body.extend_from_slice(&chunk);
    }
    Ok(())
}

/// `read`, or a 408 after [`UPLOAD_LIMIT`].
async fn in_time<T>(read: impl Future<Output = Result<T, ApiError>>) -> Result<T, ApiError> {
    let timed_out = |_| ApiError {
        status: StatusCode::REQUEST_TIMEOUT,
        ..ApiError::invalid("body", "the upload timed out")
    };
    tokio::time::timeout(UPLOAD_LIMIT, read)
        .await
        .map_err(timed_out)?
}

/// The body of a request, up to [`LARGE_BODY`] (else 413), read in one of `slots` if there are any. One over [`BODY`] waits after
/// that many bytes until no other is read or tokenized. It does so without a slot, for shorter ones to go on, and
/// without a deadline.
async fn upload<'a>(
    st: &AppState,
    body: Body,
    slots: Option<&'a Semaphore>,
) -> Result<Upload<'a>, ApiError> {
    let too_large = || {
        let message = format!("the request body is longer than {LARGE_BODY} bytes");
        ApiError::too_large("body", message)
    };
    if body.size_hint().lower() > LARGE_BODY as u64 {
        return Err(too_large());
    }
    let mut stream = body.into_data_stream();
    let mut body = Vec::new();
    let slot = match slots {
        Some(slots) => {
            let start = async {
                let slot = slots.acquire().await.expect("upload gate stays open");
                fill(&mut stream, &mut body, BODY).await?;
                Ok(slot)
            };
            Some(in_time(start).await?)
        }
        None => {
            fill(&mut stream, &mut body, BODY).await?;
            None
        }
    };
    if body.len() <= BODY {
        let large = None;
        return Ok(Upload { body, slot, large });
    }
    drop(slot);
    let large = st.large.clone().acquire_owned().await;
    let large = Some(large.expect("the gate stays open"));
    in_time(fill(&mut stream, &mut body, LARGE_BODY)).await?;
    if body.len() > LARGE_BODY {
        return Err(too_large());
    }
    let slot = None;
    Ok(Upload { body, slot, large })
}

/// What the engine runs, after validation.
struct Plan {
    kind: Kind,
    prompt: Vec<u32>,
    temperature: f32,
    top_p: f32,
    seed: Option<u64>,
    max_tokens: u32,
    priority: i32,
    stop_token_ids: Vec<u32>,
    logprobs: bool,
    top_logprobs: u16,
    stream: bool,
    include_usage: bool,
    text: Text,
    image: Option<ImageSubmission>,
}

async fn completions(
    State(st): State<Arc<AppState>>,
    request: HttpRequest,
) -> Result<Response, ApiError> {
    let upload = upload(&st, request.into_body(), None).await?;
    let track = Track::new(&st.config.model, "completions");
    ended(&track, completion(st, upload, track.clone()).await)
}

/// Records a failed request's status and error kind (the message may quote the request) in its row.
fn ended(track: &Track, r: Result<Response, ApiError>) -> Result<Response, ApiError> {
    if let Err(e) = &r {
        let mut kind = e.kind.to_string();
        for part in [e.param.as_deref(), e.code].into_iter().flatten() {
            kind = format!("{kind}: {part}");
        }
        track.failed(e.status.as_u16(), &kind);
    }
    r
}

/// Runs `f` (encoding the prompt) in `span` and records its time.
fn encode<T>(track: &Track, span: tracing::Span, f: impl FnOnce() -> T) -> T {
    let t0 = Instant::now();
    let out = span.in_scope(f);
    let encode_ms = t0.elapsed().as_secs_f64() * 1e3;
    track.ctx.update(|r| r.encode_ms = encode_ms);
    out
}

fn top_count(n: i64, param: &str, config: &ServerConfig) -> Result<u16, ApiError> {
    let cap = config.max_top_logprobs.min(u32::from(MAX_TOP_LOGPROBS));
    if n < 0 {
        return Err(ApiError::invalid(
            param,
            format!("{param} must be nonnegative"),
        ));
    }
    if n > i64::from(cap) {
        return Err(ApiError::invalid(
            param,
            format!("{param} must be at most {cap}"),
        ));
    }
    Ok(n as u16)
}

async fn completion(
    st: Arc<AppState>,
    upload: Upload<'_>,
    track: Track,
) -> Result<Response, ApiError> {
    let Upload { body, large, .. } = upload;
    let req: CompletionRequest = parse(&body)?;
    drop(body);
    let top_logprobs = top_count(req.logprobs.unwrap_or(0), "logprobs", &st.config)?;
    let common = req.common;
    let prompt = match req.prompt.single()? {
        Ok(text) => {
            let span = tracing::info_span!(parent: track.ctx.span(), "encode");
            encode(&track, span, || st.codec.encode(&text))
                .map_err(|e| ApiError::invalid("prompt", e))?
        }
        Err(tokens) => tokens,
    };
    drop(large);
    let s = common.validate(st.config.default_max_tokens)?;
    let plan = Plan {
        kind: Kind::Completion,
        prompt,
        temperature: s.temperature,
        top_p: s.top_p,
        seed: s.seed,
        max_tokens: s.max_tokens,
        priority: s.priority,
        stop_token_ids: st.codec.eos_ids(),
        logprobs: req.logprobs.is_some(),
        top_logprobs,
        stream: common.stream,
        include_usage: common.include_usage(),
        text: Text::Plain { stops: s.stops },
        image: None,
    };
    run(&st, plan, track).await
}

/// Order: the server's own validation, the model name (404), the chat format (400, including the context limit),
/// then the memory guard in `run` (413).
async fn chat_completions(
    State(st): State<Arc<AppState>>,
    request: HttpRequest,
) -> Result<Response, ApiError> {
    let upload = upload(&st, request.into_body(), None).await?;
    let track = Track::new(&st.config.model, "chat_completions");
    ended(&track, chat(&st, upload, track.clone()).await)
}

// Gate before extraction: until JSON is parsed, text and image uploads are indistinguishable.
async fn chat_with_vision(
    State(st): State<Arc<AppState>>,
    request: HttpRequest,
) -> Result<Response, ApiError> {
    let gate = st.vision.as_ref().expect("vision-enabled route");
    let upload = upload(&st, request.into_body(), Some(&gate.uploads)).await?;
    let track = Track::new(&st.config.model, "chat_completions");
    ended(&track, chat(&st, upload, track.clone()).await)
}

fn has_image(body: &Value) -> bool {
    body["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["content"].as_array())
        .flatten()
        .any(|part| part["type"] == "image_url")
}

async fn prepare_image(
    st: &AppState,
    raw: Value,
    track: Track,
    span: tracing::Span,
    permit: OwnedSemaphorePermit,
    held: OwnedSemaphorePermit,
) -> Result<(Prepared, ImageSubmission), ApiError> {
    let cancel = vision::CancelPreparation(Arc::new(AtomicBool::new(false)));
    let flag = cancel.0.clone();
    let chat = st.chat.clone();
    let context_tokens = st.config.context_tokens;
    let (result, permit) = tokio::task::spawn_blocking(move || {
        // Keep the permit in the worker even if the client drops its request future.
        let result = encode(&track, span, || {
            chat.prepare_vision(&raw, context_tokens, &flag)
        });
        (result, permit)
    })
    .await
    .map_err(|e| {
        tracing::warn!(panic = e.is_panic(), "vision preparation worker failed");
        ApiError::server("vision preparation worker failed")
    })?;
    let (prepared, images) = result?;
    let images =
        images.ok_or_else(|| ApiError::invalid("messages", "image content is not supported"))?;
    Ok((
        prepared,
        ImageSubmission {
            images,
            permit,
            held,
        },
    ))
}

async fn chat(st: &AppState, upload: Upload<'_>, track: Track) -> Result<Response, ApiError> {
    let Upload { body, slot, large } = upload;
    let mut raw: Value = parse(&body)?;
    drop(body);
    let req: ChatRequest = serde_json::from_value(raw.clone()).map_err(bad_body)?;
    if let Some(model) = &req.model
        && *model != st.config.model
        && !st.config.aliases.contains(model)
    {
        return Err(ApiError::model_not_found(model));
    }
    if req.messages.is_empty() {
        return Err(ApiError::invalid("messages", "messages must not be empty"));
    }
    drop(req.messages);
    // Omission preserves the historical singleton; an explicit zero asks for no alternatives.
    let top_logprobs = match req.top_logprobs {
        Some(n) => top_count(n, "top_logprobs", &st.config)?,
        None => 1,
    };
    if top_logprobs >= 2 && !req.logprobs {
        return Err(ApiError::invalid(
            "top_logprobs",
            "top_logprobs above 1 requires logprobs: true",
        ));
    }
    let common = req.common;
    let s = common.validate(st.config.default_max_tokens)?;
    if let Some(m) = common.max_completion_tokens {
        raw["max_tokens"] = json!(m);
    }
    // Top count belongs to the server; the model's chat recipe may impose a different API cap.
    if let Some(fields) = raw.as_object_mut() {
        fields.shift_remove("top_logprobs");
    }
    let span = tracing::info_span!(parent: track.ctx.span(), "chat.encode");
    let (p, image) = if let Some(gate) = &st.vision
        && has_image(&raw)
    {
        if large.is_some() {
            let message = format!("a request with images may have at most {BODY} bytes");
            return Err(ApiError::too_large("body", message));
        }
        let busy = || ApiError::unavailable("image preparation is busy; retry later");
        let held = gate.held.clone().try_acquire_owned().map_err(|_| busy())?;
        let permit = gate
            .prepare
            .clone()
            .try_acquire_owned()
            .map_err(|_| busy())?;
        // The preparation permit now bounds the parsed image body. Free the upload slot for other requests.
        drop(slot);
        let (prepared, image) = prepare_image(st, raw, track.clone(), span, permit, held).await?;
        (prepared, Some(image))
    } else {
        let prepared = encode(&track, span, || {
            st.chat.prepare(&raw, st.config.context_tokens)
        })?;
        drop(raw);
        drop((slot, large));
        (prepared, None)
    };
    let plan = Plan {
        kind: Kind::Chat,
        prompt: p.prompt,
        temperature: p.temperature,
        top_p: p.top_p,
        seed: s.seed,
        max_tokens: p.max_tokens,
        priority: s.priority,
        stop_token_ids: p.stop_token_ids,
        logprobs: req.logprobs,
        top_logprobs,
        stream: common.stream,
        include_usage: common.include_usage(),
        text: Text::Chat(p.parser),
        image,
    };
    run(st, plan, track).await
}

async fn run(st: &AppState, plan: Plan, track: Track) -> Result<Response, ApiError> {
    track.ctx.update(|r| {
        r.stream = plan.stream;
        r.sampled = plan.temperature > 0.0;
        r.temperature = Some(f64::from(plan.temperature));
        r.priority = plan.priority;
        r.prompt_tokens = plan.prompt.len() as u32;
    });
    track.ctx.span().record("stream", plan.stream);
    if plan.prompt.is_empty() {
        return Err(ApiError::invalid("prompt", "the prompt is empty"));
    }
    let id = st.next_id.fetch_add(1, Ordering::Relaxed);
    let seed = plan.seed.unwrap_or_else(|| {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos() as u64);
        ns ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
    });
    let request_id = leo_engine::request_id(id);
    track.ctx.span().record("request_id", request_id.as_str());
    track.ctx.update(|r| r.request_id = request_id);
    let request = Request {
        id,
        prompt: plan.prompt,
        params: SamplingParams {
            temperature: plan.temperature,
            top_p: plan.top_p,
            seed,
            max_tokens: plan.max_tokens,
            stop_token_ids: plan.stop_token_ids,
            logprobs: plan.logprobs,
            top_logprobs: if plan.top_logprobs >= 2 {
                plan.top_logprobs
            } else {
                0
            },
            ignore_eos: false,
        },
        priority: plan.priority,
    };
    let ctx = track.ctx.clone();
    // Until the engine answers, which can take as long as it lets a request wait for memory, only a client that leaves ends
    // this function.
    track.ctx.update(|r| r.client_disconnect = true);
    let (submission, pending) = if let Some(image) = plan.image {
        let ImageSubmission {
            images,
            permit,
            held,
        } = image;
        let PreparedImages {
            request: images,
            hits,
            encoder,
        } = images;
        let spans = images.layout().spans().len();
        let counts = vision::Counts {
            images: spans,
            hits,
            kv_only: spans - images.rows().map_or(0, |r| r.spans().len()),
            ..Default::default()
        };
        // Without an encoder every span has its rows: no retry, and no file kept.
        let retry = encoder.map(|encoder| vision::Retry {
            engine: st.engine.clone(),
            request: request.clone(),
            ctx: ctx.clone(),
            encoder,
            prepare: st.vision.as_ref().expect("vision enabled").prepare.clone(),
            _held: held,
        });
        let submit = st.engine.submit_image_checked(request, images, ctx);
        let submission = vision::submitted(submit, permit).await;
        (submission, Some(vision::Pending { retry, counts }))
    } else {
        (st.engine.submit_checked(request, ctx).await, None)
    };
    track.ctx.update(|r| {
        r.client_disconnect = false;
        r.max_prompt_tokens = submission.max_prompt_tokens;
    });
    let rx = submission.events.map_err(refused)?;
    track.ctx.update(|r| r.http_status = 200);
    track.ctx.span().record("http_status", 200);
    let mut gen_ = Generation::new(
        st.engine.clone(),
        st.codec.clone(),
        id,
        rx,
        plan.text,
        track,
    );
    // An image request's output waits for its first event to settle a retry. JSON waits here (real statuses, the
    // counters in headers); SSE sends its headers at once and waits before its role chunk (`stream_response`).
    if let Some(pending) = pending {
        gen_ = gen_.with_images(pending);
    }
    let counts = if plan.stream {
        None
    } else {
        gen_.ready().await?
    };
    let meta = Meta {
        kind: plan.kind,
        id: plan.kind.id_prefix(id),
        created: now(),
        model: st.config.model.clone(),
        logprobs: plan.logprobs,
        top_logprobs: plan.top_logprobs,
    };
    let mut response = if plan.stream {
        stream_response(
            gen_.with_timeline(st.timeline.clone()),
            meta,
            plan.include_usage,
            id,
        )
    } else {
        full_response(gen_, meta).await?
    };
    if let Some(counts) = counts {
        counts.headers(response.headers_mut());
    }
    Ok(response)
}

/// A checked submission's memory refusal: a 413 naming what does not fit.
pub(crate) fn refused(r: leo_engine::Refusal) -> ApiError {
    let param = if r.completion.is_some() {
        "max_tokens"
    } else {
        "prompt"
    };
    ApiError::too_large(param, r.to_string())
}

async fn full_response(mut gen_: Generation, meta: Meta) -> Result<Response, ApiError> {
    let mut out = Output::default();
    while let Some(step) = gen_.next().await {
        match step {
            Step::Delta(piece) => out.add(piece),
            Step::Finish {
                text,
                logprobs,
                reason,
                usage,
            } => {
                out.add(Piece::Content { text, logprobs });
                return Ok(Json(meta.full(&out, reason, usage)).into_response());
            }
            Step::Error(msg) => return Err(ApiError::server(msg)),
        }
    }
    Err(ApiError::server("no result"))
}

struct StreamState {
    gen_: Generation,
    meta: Meta,
    include_usage: bool,
    /// Byte offset of a completion's text so far.
    offset: usize,
    started: bool,
    pending: std::collections::VecDeque<(String, u64)>,
    request_id: u64,
    finished: bool,
}

fn stream_response(gen_: Generation, meta: Meta, include_usage: bool, request_id: u64) -> Response {
    let state = StreamState {
        gen_,
        meta,
        include_usage,
        offset: 0,
        started: false,
        pending: Default::default(),
        request_id,
        finished: false,
    };
    let events = stream::unfold(state, |mut s| async move {
        loop {
            let request = Some(s.request_id);
            if let Some((data, step)) = s.pending.pop_front() {
                let trace = s.gen_.timeline();
                let frame = trace.start();
                let len = data.len() as u64;
                let event = Sse::default().data(data);
                frame.end_request("http_sse_frame", len, step, request);
                // Axum returns the SSE frame from this poll. Hyper/socket flushing is not observable here.
                trace.instant("http_sse_yield", len, step, request);
                return Some((Ok::<_, Infallible>(event), s));
            }
            if s.finished {
                return None;
            }
            if !s.started {
                s.started = true;
                // An image request: nothing (no role chunk) before its first event settles a retry; a failure is
                // the stream's only event.
                if let Err(e) = s.gen_.ready().await {
                    s.pending.push_back((e.body().to_string(), NO_TOKEN_STEP));
                    s.pending.push_back(("[DONE]".into(), NO_TOKEN_STEP));
                    s.finished = true;
                    continue;
                }
                let serialize = s.gen_.timeline().start();
                if let Some(first) = s.meta.first_chunk() {
                    let data = first.to_string();
                    serialize.end_request(
                        "http_sse_serialize",
                        data.len() as u64,
                        NO_TOKEN_STEP,
                        request,
                    );
                    s.pending.push_back((data, NO_TOKEN_STEP));
                }
            }
            match s.gen_.next().await {
                Some(Step::Delta(piece)) => {
                    let lps = match &piece {
                        Piece::Content { text, logprobs } | Piece::Reasoning { text, logprobs } => {
                            if text.is_empty() && logprobs.is_empty() {
                                continue;
                            }
                            logprobs
                        }
                        _ => &vec![],
                    };
                    let step = s.gen_.last_token_step();
                    let serialize = s.gen_.timeline().start();
                    let chunk = s.meta.chunk(&piece, s.offset);
                    if let Piece::Content { .. } = piece {
                        s.offset += lps.iter().map(|l| l.bytes.len()).sum::<usize>();
                    }
                    let data = chunk.to_string();
                    serialize.end_request("http_sse_serialize", data.len() as u64, step, request);
                    s.pending.push_back((data, step));
                }
                Some(Step::Finish {
                    text,
                    logprobs,
                    reason,
                    usage,
                }) => {
                    let serialize = s.gen_.timeline().start();
                    let data = s
                        .meta
                        .content_chunk(&text, &logprobs, s.offset, Some(reason))
                        .to_string();
                    serialize.end_request(
                        "http_sse_serialize",
                        data.len() as u64,
                        NO_TOKEN_STEP,
                        request,
                    );
                    s.pending.push_back((data, NO_TOKEN_STEP));
                    if s.include_usage {
                        let serialize = s.gen_.timeline().start();
                        let data = s.meta.usage_chunk(usage).to_string();
                        serialize.end_request(
                            "http_sse_serialize",
                            data.len() as u64,
                            NO_TOKEN_STEP,
                            request,
                        );
                        s.pending.push_back((data, NO_TOKEN_STEP));
                    }
                    s.pending.push_back(("[DONE]".into(), NO_TOKEN_STEP));
                    s.finished = true;
                }
                Some(Step::Error(msg)) => {
                    let serialize = s.gen_.timeline().start();
                    let data = ApiError::server(msg).body().to_string();
                    serialize.end_request(
                        "http_sse_serialize",
                        data.len() as u64,
                        NO_TOKEN_STEP,
                        request,
                    );
                    s.pending.push_back((data, NO_TOKEN_STEP));
                    s.pending.push_back(("[DONE]".into(), NO_TOKEN_STEP));
                    s.finished = true;
                }
                None => s.finished = true,
            }
        }
    });
    axum::response::Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
}
