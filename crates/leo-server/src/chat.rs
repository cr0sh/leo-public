//! The model's chat format: everything model-specific about `/v1/chat/completions`.
//!
//! The server parses and validates the OpenAI request for its own HTTP behaviour (stream, logprobs, n, seed) and
//! hands the raw request JSON to a [`ChatFormat`], which converts and renders it into prompt token ids and decides
//! the generation settings. The per-request [`ChatParser`] turns the generated token ids into reasoning, content and
//! tool-call deltas. Only Leo's own types cross this boundary; DeepSeek V4.1 (in leo-rank) is the one
//! implementation, and a future model adds another implementation of the same traits.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::AtomicBool;

use leo_engine::vision::{ImageRequest, ImageSpans};

/// One alternative from the raw distribution, in descending logprob order within the top list.
#[derive(Clone, Debug, PartialEq)]
pub struct TopLogprob {
    pub bytes: Vec<u8>,
    pub logprob: f32,
}

/// The logprob of one generated token.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    /// The token's bytes (lossy as text when it splits a UTF-8 character).
    pub bytes: Vec<u8>,
    pub logprob: f32,
    /// Ranked alternatives, empty when none were computed.
    pub top: Vec<TopLogprob>,
}

impl TopLogprob {
    pub fn token(&self) -> String {
        String::from_utf8_lossy(&self.bytes).into_owned()
    }
}

impl TokenLogprob {
    pub fn token(&self) -> String {
        String::from_utf8_lossy(&self.bytes).into_owned()
    }
}

/// Why the chat format could not prepare a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChatError {
    /// The request is invalid or unsupported (e.g. image content). `param` names the request field when known.
    Invalid {
        param: Option<String>,
        message: String,
    },
    /// The prompt plus the requested completion do not fit the context (code `context_length_exceeded`).
    ContextLength { message: String },
    /// A server-side vision processing failure (500).
    Internal { message: String },
}

/// A request turned into what the engine runs, and the parser for its output.
pub struct Prepared {
    pub prompt: Vec<u32>,
    /// Token ids that end generation (EOS); they go to `SamplingParams`, so both ranks decide alike. The engine
    /// never emits them as tokens, so they never reach the parser.
    pub stop_token_ids: Vec<u32>,
    /// The resolved completion budget (the request's, or the format's default; within the context).
    pub max_tokens: u32,
    /// Final sampling values (the request's, or what the format forces, e.g. in thinking mode).
    pub temperature: f32,
    pub top_p: f32,
    pub parser: Box<dyn ChatParser>,
}

/// Every span bound to its projected rows, with request-local projection cache counts (one count per distinct
/// image): `hits` came from the vision cache, `misses` were encoded.
pub struct ResolvedImages {
    pub spans: ImageSpans,
    pub hits: usize,
    pub misses: usize,
}

/// A request's images after the optimistic pass, which runs no encoder: the full layout, with rows only for the
/// images the vision cache already holds. The engine may take the rest from its KV prefix cache; when it cannot,
/// it answers [`leo_engine::vision::ROWS_NEEDED`] and the server calls `encoder` once and resubmits every row.
pub struct PreparedImages {
    /// The layout and the rows found in the vision cache.
    pub request: ImageRequest,
    /// Distinct images whose rows came from the vision cache.
    pub hits: usize,
    /// Resolves every span (cache, else encode). `None` when every span already has its rows.
    pub encoder: Option<Box<dyn EncodeImages>>,
}

/// The deferred encode of a request's images (see [`PreparedImages`]). It keeps the request's image files alive.
pub trait EncodeImages: Send {
    /// Binds every span to its rows: from the vision cache, else decoded and encoded. Blocking (call it on a
    /// blocking worker); checks `cancelled` between images. Errors as [`ChatFormat::prepare_vision`]'s.
    fn encode(self: Box<Self>, cancelled: &AtomicBool) -> Result<ResolvedImages, ChatError>;
}

/// How the engine ended generation, as the parser sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineFinish {
    /// A stop/EOS token (not pushed to the parser).
    Stop,
    /// `max_tokens` reached.
    Length,
}

/// Why the output ended, after parsing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatFinish {
    Stop,
    Length,
    /// The engine stopped and the output contained a tool call.
    ToolCalls,
    /// The parser matched one of the request's stop sequences; the server cancels the engine.
    StopSequence,
}

/// A parsed piece of output.
#[derive(Clone, Debug, PartialEq)]
pub enum ChatDelta {
    Reasoning {
        text: String,
        logprobs: Vec<TokenLogprob>,
    },
    Content {
        text: String,
        logprobs: Vec<TokenLogprob>,
    },
    /// A tool call starts, its name complete; the server assigns its index and id.
    ToolCall { name: String },
    /// A piece of the JSON arguments of the latest tool call.
    ToolCallArguments { arguments: String },
    /// The last delta.
    Finish {
        reason: ChatFinish,
        /// Tokens of the reasoning content; `Some` exactly in thinking mode.
        reasoning_tokens: Option<u32>,
    },
}

/// The next delta, `None` once [`ChatDelta::Finish`] has been yielded, or an error message (a 500).
pub type DeltaFuture<'a> =
    Pin<Box<dyn Future<Output = Option<Result<ChatDelta, String>>> + Send + 'a>>;

/// Parses one request's output. Tokens go in as the engine produces them; deltas come out asynchronously.
///
/// Logprobs: each pushed token's logprob is reported at most once, on a delta carrying (the end of) its text, and
/// only when all of its text was returned; tokens of markup (e.g. `</think>`, tool-call syntax) and tokens whose text
/// a stop sequence or markup cuts have none reported.
pub trait ChatParser: Send {
    /// Generated tokens in order; `logprobs` has one entry per token when the request asked for them.
    fn push(&mut self, tokens: &[u32], logprobs: Option<&[f32]>);
    /// One generated token with ranked alternatives. Parsers without ranking support keep the sampled logprob.
    fn push_ranked(&mut self, token: u32, logprob: f32, _top: &[(u32, f32)]) {
        self.push(&[token], Some(&[logprob]));
    }
    /// The engine finished; no more tokens follow. The parser flushes and ends with `Finish`.
    fn finish(&mut self, reason: EngineFinish);
    /// The next delta. Must be cancel-safe: the server polls it in a `select!` against the engine's events and
    /// may drop the future before it completes. Before `finish` it may stay pending without waking (the server
    /// polls it again after every `push`); after `finish` it must complete.
    fn next_delta(&mut self) -> DeltaFuture<'_>;
}

pub trait ChatFormat: Send + Sync {
    /// Opt in to preparing inline images at `/v1/chat/completions` only.
    fn vision_enabled(&self) -> bool {
        false
    }

    /// Prepare chat with images on a blocking worker, running no encoder ([`PreparedImages`]). Check `cancelled`
    /// between expensive steps. The default is the text-only path.
    fn prepare_vision(
        &self,
        body: &serde_json::Value,
        context_tokens: u32,
        _cancelled: &AtomicBool,
    ) -> Result<(Prepared, Option<PreparedImages>), ChatError> {
        self.prepare(body, context_tokens).map(|p| (p, None))
    }

    /// Convert, render and tokenize the request JSON, resolve `max_tokens` against `context_tokens`, and build
    /// the output parser. The server has mapped `max_completion_tokens` to `max_tokens` and removed its own
    /// `top_logprobs` setting. The request's stop sequences are the parser's to match.
    fn prepare(
        &self,
        request: &serde_json::Value,
        context_tokens: u32,
    ) -> Result<Prepared, ChatError>;
}
