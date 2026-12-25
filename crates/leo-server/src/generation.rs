//! One request's event stream as output pieces, and cancel-on-drop.
//!
//! Completions detokenize and match stop strings here ([`StopMatcher`]); chat hands the tokens to the chat format's
//! parser, which decodes, matches the request's stop sequences and splits reasoning, content and tool calls.
//! Either way the engine is cancelled when a stop sequence ends the output or the client goes away.
//!
//! [`Track`] is the request's observability on the server side: its `requests` row and span, the token
//! arrival times (TTFT, decode tok/s), the outcome, and whether the client went away first.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use leo_engine::timeline::{ServeTimeline, TickTrace};
use leo_engine::{Engine, Event, FinishReason};
use leo_obs::request::Ctx;
use tokio::sync::mpsc::UnboundedReceiver;
use tracing::field::Empty;

use crate::api::ApiError;
use crate::chat::{ChatDelta, ChatFinish, ChatParser, EngineFinish, TokenLogprob, TopLogprob};
use crate::codec::{Codec, TokenDecoder};
use crate::stop::StopMatcher;
use crate::vision::{self, Counts, Pending};

/// HTTP chunk not associated with an engine token step (never a valid zero-based step).
pub const NO_TOKEN_STEP: u64 = u32::MAX as u64;

#[derive(Clone, Copy, Debug)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// Chat in thinking mode only.
    pub reasoning_tokens: Option<u32>,
    /// Prompt tokens restored from the prefix cache (`usage.prompt_tokens_details.cached_tokens`).
    pub cached_tokens: u32,
}

/// A piece of output, with the logprobs of the tokens that produced its text.
#[derive(Clone, Debug)]
pub enum Piece {
    Content {
        text: String,
        logprobs: Vec<TokenLogprob>,
    },
    Reasoning {
        text: String,
        logprobs: Vec<TokenLogprob>,
    },
    ToolCall {
        index: u32,
        id: String,
        name: String,
    },
    ToolCallArguments {
        index: u32,
        arguments: String,
    },
}

pub enum Step {
    Delta(Piece),
    /// The final step: any remaining content (completions only), the reason and the usage.
    Finish {
        text: String,
        logprobs: Vec<TokenLogprob>,
        reason: &'static str,
        usage: Usage,
    },
    Error(String),
}

/// How a request's tokens become text.
pub enum Text {
    /// Completions: detokenize, then match these stop strings.
    Plain { stops: Vec<String> },
    /// Chat: the chat format's parser.
    Chat(Box<dyn ChatParser>),
}

/// A request's `requests` row and span as the server fills them (module doc). Cheap to clone; the row is written
/// once the server's and the engine's clones are all dropped.
#[derive(Clone)]
pub struct Track {
    pub ctx: Ctx,
    /// When the handler started.
    start: Instant,
}

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

impl Track {
    /// A new request on `endpoint` (`completions`, `chat_completions`) of `model`: its `request` span and row.
    pub fn new(model: &str, endpoint: &'static str) -> Track {
        let span = tracing::info_span!(
            "request",
            endpoint,
            model,
            decode_mode = Empty,
            request_id = Empty,
            stream = Empty,
            prompt_tokens = Empty,
            cached_tokens = Empty,
            completion_tokens = Empty,
            finish_reason = Empty,
            http_status = Empty,
        );
        let ctx = Ctx::new(span, endpoint);
        let mut mode = String::new();
        ctx.update(|r| {
            r.model = model.to_string();
            mode = r.decode_mode.clone();
        });
        ctx.span().record("decode_mode", mode);
        Track {
            ctx,
            start: Instant::now(),
        }
    }

    /// Milliseconds since the handler started.
    pub fn elapsed_ms(&self) -> f64 {
        ms(self.start.elapsed())
    }

    /// The request failed with HTTP `status` and `error` (a kind, never request or output text), unless an
    /// earlier failure was recorded.
    pub fn failed(&self, status: u16, error: &str) {
        let total = self.elapsed_ms();
        self.ctx.update(|r| {
            if r.error.is_empty() {
                r.error = error.to_string();
            }
            if r.http_status == 0 || r.http_status == 200 {
                r.http_status = status;
            }
            if r.total_ms == 0.0 {
                r.total_ms = total;
            }
        });
        self.ctx.span().record("http_status", status);
    }
}

struct Core {
    id: u64,
    timeline: Option<ServeTimeline>,
    last_step: Option<u32>,
    engine: Arc<dyn Engine>,
    rx: UnboundedReceiver<Event>,
    /// An event taken from `rx` before the first step ([`Generation::ready`]), returned first.
    peeked: Option<Event>,
    cancel_sent: bool,
    /// The engine sent its last event (or its channel closed).
    engine_done: bool,
    /// The last step (`Finish` or `Error`) was returned.
    finished: bool,
    track: Track,
    /// Arrival of the first and the last token, and the tokens so far.
    first: Option<Instant>,
    last: Option<Instant>,
    tokens: u32,
}

impl Core {
    fn cancel(&mut self) {
        if !self.cancel_sent && !self.engine_done {
            self.cancel_sent = true;
            self.engine.cancel(self.id);
        }
    }

    /// The engine's next event; stamps token arrivals.
    async fn recv(&mut self) -> Option<Event> {
        if let Some(ev) = self.peeked.take() {
            return Some(ev);
        }
        let ev = self.rx.recv().await;
        if let Some(Event::Token { step, .. }) = ev {
            if self.timeline.is_some() {
                self.last_step = Some(step);
                TickTrace::new(self.timeline.as_ref(), 0).instant(
                    "http_event_recv",
                    0,
                    step.into(),
                    Some(self.id),
                );
            }
            let now = Instant::now();
            self.first.get_or_insert(now);
            self.last = Some(now);
            self.tokens += 1;
        }
        ev
    }

    /// Ends the request with `msg`; `error` is what the row records (`msg` unless it may hold output text).
    fn fail(&mut self, msg: String, error: &str) -> Option<Step> {
        self.finished = true;
        self.track.ctx.update(|r| r.error = error.to_string());
        Some(Step::Error(msg))
    }

    fn engine_failed(&mut self, msg: String) -> Option<Step> {
        let error = msg.clone();
        self.fail(msg, &error)
    }

    /// The final step: the outcome into the row and span.
    fn finish(&mut self, reason: &'static str, usage: &Usage, chat: bool) {
        self.track.ctx.update(|r| {
            r.finish_reason = reason.to_string();
            r.prompt_tokens = usage.prompt_tokens;
            r.cached_tokens = usage.cached_tokens;
            r.completion_tokens = usage.completion_tokens;
            r.reasoning_tokens = usage.reasoning_tokens;
            r.thinking = chat.then_some(usage.reasoning_tokens.is_some());
        });
        let span = self.track.ctx.span();
        span.record("finish_reason", reason);
        span.record("prompt_tokens", usage.prompt_tokens);
        span.record("cached_tokens", usage.cached_tokens);
        span.record("completion_tokens", usage.completion_tokens);
    }
}

impl Drop for Core {
    /// The server's part ends: timings, and whether the client went away before the last step.
    fn drop(&mut self) {
        let total = self.track.elapsed_ms();
        let start = self.track.start;
        let (first, last, n, finished) = (self.first, self.last, self.tokens, self.finished);
        self.track.ctx.update(|r| {
            r.total_ms = total;
            r.client_disconnect = !finished;
            if let Some(first) = first {
                r.ttft_ms = Some(ms(first.duration_since(start)));
            }
            if let (Some(first), Some(last)) = (first, last) {
                let d = last.duration_since(first);
                r.decode_ms = ms(d);
                if n >= 2 && !d.is_zero() {
                    r.decode_tok_s = Some(f64::from(n - 1) / d.as_secs_f64());
                }
            }
        });
    }
}

pub struct Generation {
    core: Core,
    mode: Mode,
    /// An image request until [`Generation::ready`] resolved its first event.
    images: Option<Pending>,
}

enum Mode {
    Plain(Plain),
    Chat(Chat),
}

impl Generation {
    pub fn new(
        engine: Arc<dyn Engine>,
        codec: Arc<dyn Codec>,
        id: u64,
        rx: UnboundedReceiver<Event>,
        text: Text,
        track: Track,
    ) -> Self {
        let mode = match text {
            Text::Plain { stops } => Mode::Plain(Plain {
                decoder: codec.decoder(),
                codec,
                matcher: StopMatcher::new(stops),
                held: VecDeque::new(),
                credit: 0,
                stop_hit: false,
            }),
            Text::Chat(parser) => Mode::Chat(Chat {
                parser,
                finish: None,
                done: None,
                tool_calls: 0,
                id_seed: SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64)
                    ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            }),
        };
        Self {
            core: Core {
                id,
                timeline: None,
                last_step: None,
                engine,
                rx,
                peeked: None,
                cancel_sent: false,
                engine_done: false,
                finished: false,
                track,
                first: None,
                last: None,
                tokens: 0,
            },
            mode,
            images: None,
        }
    }

    pub fn with_timeline(mut self, timeline: Option<ServeTimeline>) -> Self {
        self.core.timeline = timeline;
        self
    }

    pub fn timeline(&self) -> TickTrace<'_> {
        TickTrace::new(self.core.timeline.as_ref(), 0)
    }

    /// Latest token consumed; a rendered piece can parse/buffer output from several tokens.
    pub fn last_token_step(&self) -> u64 {
        self.core.last_step.map_or(NO_TOKEN_STEP, u64::from)
    }

    /// Makes this an image request whose first `ROWS_NEEDED` [`Generation::ready`] answers with `pending`.
    pub(crate) fn with_images(mut self, pending: Pending) -> Self {
        self.images = Some(pending);
        self
    }

    /// Ends an image request that failed before any output: its row records the status and kind.
    fn refuse(&mut self, e: ApiError) -> ApiError {
        self.core.finished = true;
        self.core.track.failed(e.status.as_u16(), e.kind);
        e
    }

    /// For an image request, waits for the engine's first event; on `ROWS_NEEDED` it encodes the images and
    /// resubmits once (module [`crate::vision`]), so no step exists before the retry is resolved. Returns the
    /// request's image counters (`None` for text, or once returned). An error ends the request.
    pub(crate) async fn ready(&mut self) -> Result<Option<Counts>, ApiError> {
        let Some(mut pending) = self.images.take() else {
            return Ok(None);
        };
        let mut first = self.core.recv().await;
        if vision::rows_needed(&first) {
            // The engine ended that submission; nothing of it reached the client.
            self.core.engine_done = true;
            let rx = match pending.retry.take() {
                Some(retry) => retry.run(&mut pending.counts).await,
                None => Err(vision::rows_refused()),
            };
            let rx = match rx {
                Ok(rx) => rx,
                Err(e) => return Err(self.refuse(e)),
            };
            self.core.rx = rx;
            self.core.engine_done = false;
            first = self.core.recv().await;
            if vision::rows_needed(&first) {
                self.core.engine_done = true;
                return Err(self.refuse(vision::rows_refused()));
            }
        }
        // Frees the image files kept for a retry.
        drop(pending.retry);
        self.core.peeked = first;
        let c = pending.counts;
        tracing::info!(
            request_id = self.core.id,
            images = c.images,
            vision_cache_hits = c.hits,
            encoded = c.encoded,
            kv_only = c.kv_only,
            retries = c.retries,
            "vision: request images"
        );
        Ok(Some(c))
    }

    /// The next step, or `None` after `Finish` or `Error`.
    pub async fn next(&mut self) -> Option<Step> {
        if self.images.is_some()
            && let Err(e) = self.ready().await
        {
            return Some(Step::Error(e.message));
        }
        if self.core.finished {
            return None;
        }
        let chat = matches!(self.mode, Mode::Chat(_));
        let step = match &mut self.mode {
            Mode::Plain(p) => p.next(&mut self.core).await,
            Mode::Chat(c) => c.next(&mut self.core).await,
        };
        if let Some(Step::Finish { reason, usage, .. }) = &step {
            self.core.finish(reason, usage, chat);
        }
        step
    }
}

impl Drop for Generation {
    /// Dropped before the engine finished: the client went away.
    fn drop(&mut self) {
        self.core.cancel();
    }
}

struct Plain {
    codec: Arc<dyn Codec>,
    decoder: Box<dyn TokenDecoder>,
    matcher: StopMatcher,
    /// Logprobs of tokens whose text is not (fully) emitted yet, with their text length in bytes.
    held: VecDeque<(TokenLogprob, usize, bool)>,
    /// Bytes of emitted text not yet matched to released tokens.
    credit: usize,
    stop_hit: bool,
}

impl Plain {
    /// Release the logprobs of tokens whose text is now entirely emitted. `emitted` is the text
    /// just emitted; a token that is only partly emitted (a stop string starts inside it) waits
    /// until the rest is emitted, and is dropped on a stop hit.
    fn release(&mut self, emitted: usize) -> Vec<TokenLogprob> {
        self.credit += emitted;
        let mut sum = 0;
        let mut n = 0;
        for (i, (_, len, glue)) in self.held.iter().enumerate() {
            sum += len;
            if sum > self.credit {
                break;
            }
            if *len > 0 && !glue {
                n = i + 1;
            }
        }
        let out: Vec<_> = self.held.drain(..n).collect();
        self.credit -= out.iter().map(|(_, l, _)| l).sum::<usize>();
        out.into_iter().map(|(lp, _, _)| lp).collect()
    }

    async fn next(&mut self, core: &mut Core) -> Option<Step> {
        loop {
            match core.recv().await {
                None => {
                    core.engine_done = true;
                    return core.engine_failed("engine stopped without finishing".into());
                }
                Some(Event::Token {
                    token,
                    logprob,
                    top,
                    ..
                }) => {
                    if self.stop_hit {
                        continue;
                    }
                    let pending_before = self.decoder.pending_bytes();
                    let t = self.decoder.push(token);
                    let pending_after = self.decoder.pending_bytes();
                    if let Some(logprob) = logprob {
                        let bytes = self.codec.token_bytes(token);
                        let top = top
                            .into_iter()
                            .map(|(id, logprob)| TopLogprob {
                                bytes: self.codec.token_bytes(id),
                                logprob,
                            })
                            .collect();
                        // A token that completes or starts a split character is glued to the
                        // next one: its bytes are not all in the emitted text yet.
                        let glue = pending_before > 0 || pending_after > 0;
                        self.held.push_back((
                            TokenLogprob {
                                bytes,
                                logprob,
                                top,
                            },
                            t.len(),
                            glue,
                        ));
                    }
                    let (text, hit) = self.matcher.push(&t);
                    let logprobs = self.release(text.len());
                    if hit {
                        self.stop_hit = true;
                        self.held.clear();
                        core.cancel();
                    }
                    return Some(Step::Delta(Piece::Content { text, logprobs }));
                }
                Some(Event::Done {
                    reason,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    ..
                }) => {
                    core.engine_done = true;
                    core.finished = true;
                    let mut text = String::new();
                    let mut logprobs = vec![];
                    if !self.stop_hit {
                        let tail = self.decoder.flush();
                        let (t, hit) = self.matcher.push(&tail);
                        text = t;
                        if hit {
                            self.stop_hit = true;
                        } else {
                            text += &self.matcher.finish();
                        }
                        logprobs = if self.stop_hit {
                            self.release(text.len())
                        } else {
                            self.held.drain(..).map(|(l, _, _)| l).collect()
                        };
                    }
                    let reason = match (self.stop_hit, reason) {
                        (true, _) | (_, FinishReason::Stop) => "stop",
                        (_, FinishReason::Length) => "length",
                        (_, FinishReason::Cancelled) => "cancelled",
                    };
                    return Some(Step::Finish {
                        text,
                        logprobs,
                        reason,
                        usage: Usage {
                            prompt_tokens,
                            completion_tokens,
                            reasoning_tokens: None,
                            cached_tokens,
                        },
                    });
                }
                Some(Event::Error { msg, .. }) => {
                    core.engine_done = true;
                    return core.engine_failed(msg);
                }
            }
        }
    }
}

struct Chat {
    parser: Box<dyn ChatParser>,
    /// The parser's `Finish`: its reason and reasoning tokens.
    finish: Option<(ChatFinish, Option<u32>)>,
    /// The engine's `Done`: its reason, prompt, completion and cached prompt tokens.
    done: Option<(FinishReason, u32, u32, u32)>,
    tool_calls: u32,
    id_seed: u64,
}

/// splitmix64: well-mixed bits for tool-call ids (unique, not secret).
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Chat {
    fn piece(&mut self, delta: ChatDelta) -> Piece {
        match delta {
            ChatDelta::Content { text, logprobs } => Piece::Content { text, logprobs },
            ChatDelta::Reasoning { text, logprobs } => Piece::Reasoning { text, logprobs },
            ChatDelta::ToolCall { name } => {
                let index = self.tool_calls;
                self.tool_calls += 1;
                let a = mix(self.id_seed ^ u64::from(index));
                let b = mix(a);
                Piece::ToolCall {
                    index,
                    id: format!("call_{a:016x}{:08x}", b >> 32),
                    name,
                }
            }
            ChatDelta::ToolCallArguments { arguments } => Piece::ToolCallArguments {
                index: self.tool_calls.saturating_sub(1),
                arguments,
            },
            ChatDelta::Finish { .. } => unreachable!("handled by the caller"),
        }
    }

    async fn next(&mut self, core: &mut Core) -> Option<Step> {
        loop {
            if let (
                Some((finish, reasoning_tokens)),
                Some((engine, prompt_tokens, completion_tokens, cached_tokens)),
            ) = (self.finish, self.done)
            {
                core.finished = true;
                let reason = match (finish, engine) {
                    (ChatFinish::StopSequence, _) => "stop",
                    (_, FinishReason::Cancelled) => "cancelled",
                    (ChatFinish::Stop, _) => "stop",
                    (ChatFinish::Length, _) => "length",
                    (ChatFinish::ToolCalls, _) => "tool_calls",
                };
                return Some(Step::Finish {
                    text: String::new(),
                    logprobs: vec![],
                    reason,
                    usage: Usage {
                        prompt_tokens,
                        completion_tokens,
                        reasoning_tokens,
                        cached_tokens,
                    },
                });
            }
            tokio::select! {
                biased;
                delta = self.parser.next_delta(), if self.finish.is_none() => match delta {
                    None => return core.engine_failed("the chat parser ended without finishing".into()),
                    // The parser's message may quote output text: the row records only that it failed.
                    Some(Err(msg)) => return core.fail(msg, "the chat parser failed"),
                    Some(Ok(ChatDelta::Finish { reason, reasoning_tokens })) => {
                        self.finish = Some((reason, reasoning_tokens));
                        // A stop sequence ended the output before the engine did.
                        core.cancel();
                    }
                    Some(Ok(delta)) => return Some(Step::Delta(self.piece(delta))),
                },
                ev = core.recv(), if self.done.is_none() => match ev {
                    None => {
                        core.engine_done = true;
                        return core.engine_failed("engine stopped without finishing".into());
                    }
                    Some(Event::Token { token, logprob, top, .. }) => {
                        if self.finish.is_none() {
                            match logprob {
                                Some(lp) if !top.is_empty() => self.parser.push_ranked(token, lp, &top),
                                _ => self.parser.push(&[token], logprob.as_ref().map(std::slice::from_ref)),
                            }
                        }
                    }
                    Some(Event::Done { reason, prompt_tokens, completion_tokens, cached_tokens, .. }) => {
                        core.engine_done = true;
                        self.done = Some((reason, prompt_tokens, completion_tokens, cached_tokens));
                        if self.finish.is_none() {
                            self.parser.finish(match reason {
                                FinishReason::Length => EngineFinish::Length,
                                FinishReason::Stop | FinishReason::Cancelled => EngineFinish::Stop,
                            });
                        }
                    }
                    Some(Event::Error { msg, .. }) => {
                        core.engine_done = true;
                        return core.engine_failed(msg);
                    }
                },
            }
        }
    }
}
