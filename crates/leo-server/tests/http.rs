//! HTTP tests over a FakeEngine: JSON shapes, SSE framing, cancel, errors.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::http::{Request as HttpRequest, StatusCode};
use futures::StreamExt;
use leo_engine::{
    CheckedSubmit, Engine, Event, FinishReason, Ledger, MemoryGuard, Request, Submission,
};
use leo_server::{
    ChatDelta, ChatError, ChatFinish, ChatFormat, ChatParser, Codec, DeltaFuture, EngineFinish,
    Prepared, ServerConfig, TokenDecoder, TokenLogprob, TopLogprob, router,
};
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tower::ServiceExt;

#[path = "http/vision.rs"]
mod vision;

/// Token ids are chars: token t is the char with code t. Ids `RAW + b` are the single byte b
/// (a UTF-8 character can be split over tokens).
const RAW: u32 = 0x10_0000;
/// Ids `WORD + i` are multi-character tokens.
const WORD: u32 = 0x20_0000;
const WORDS: [&str; 4] = ["aEND", "b", "aEN", "x"];
/// The bytes "a" and the first byte of "é": the decoder emits "a" and buffers the rest.
const PREFIXED: u32 = 0x30_0000;
/// The bytes a9 c3: completes one character and starts another.
const CHAIN: u32 = 0x30_0001;
struct FakeCodec;
struct FakeDecoder(Vec<u8>);

impl TokenDecoder for FakeDecoder {
    fn push(&mut self, t: u32) -> String {
        if t == PREFIXED {
            self.0.push(0xc3);
            return "a".into();
        }
        if t == CHAIN {
            self.0.push(0xa9);
            let s = String::from_utf8(std::mem::take(&mut self.0)).unwrap();
            self.0.push(0xc3);
            return s;
        }
        if t >= WORD {
            return WORDS[(t - WORD) as usize].to_string();
        }
        if t >= RAW {
            self.0.push((t - RAW) as u8);
            return match std::str::from_utf8(&self.0) {
                Ok(s) => {
                    let s = s.to_string();
                    self.0.clear();
                    s
                }
                Err(_) => String::new(),
            };
        }
        char::from_u32(t).unwrap().to_string()
    }
    fn pending_bytes(&self) -> usize {
        self.0.len()
    }
    fn flush(&mut self) -> String {
        String::new()
    }
}

impl Codec for FakeCodec {
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(text.chars().map(|c| c as u32).collect())
    }
    fn eos_ids(&self) -> Vec<u32> {
        vec![0]
    }
    fn token_bytes(&self, t: u32) -> Vec<u8> {
        if t == PREFIXED {
            return vec![97, 0xc3];
        }
        if t == CHAIN {
            return vec![0xa9, 0xc3];
        }
        if t >= WORD {
            return WORDS[(t - WORD) as usize].as_bytes().to_vec();
        }
        if t >= RAW {
            return vec![(t - RAW) as u8];
        }
        char::from_u32(t).unwrap().to_string().into_bytes()
    }
    fn decoder(&self) -> Box<dyn TokenDecoder> {
        Box::new(FakeDecoder(vec![]))
    }
}

/// A chat format with fake markup. Prompt: `<role>content` per message (`§name|args§` per assistant tool call,
/// `<tool:id>` for tool results), then `‹` in thinking mode. Output: in thinking mode, reasoning until `›`; then
/// content, where `§name|args§` is a tool call. Default max_tokens 64; the context covers prompt + max_tokens.
struct FakeChat {
    seen: Mutex<Vec<Value>>,
}

const THINK_START: char = '‹';
const THINK_END: char = '›';
const CALL: char = '§';
const FAKE_STOP_IDS: [u32; 2] = [0, 9];

impl FakeChat {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            seen: Default::default(),
        })
    }
}

fn invalid(message: &str) -> ChatError {
    ChatError::Invalid {
        param: Some("messages".into()),
        message: message.into(),
    }
}

impl ChatFormat for FakeChat {
    fn prepare(&self, body: &Value, context_tokens: u32) -> Result<Prepared, ChatError> {
        self.seen.lock().unwrap().push(body.clone());
        let thinking = body["thinking"]["type"] == "enabled"
            || body["reasoning_effort"]
                .as_str()
                .is_some_and(|e| e != "none");
        let mut prompt = String::new();
        for m in body["messages"].as_array().unwrap() {
            let role = m["role"].as_str().ok_or_else(|| invalid("role"))?;
            match role {
                "tool" => prompt += &format!("<tool:{}>", m["tool_call_id"].as_str().unwrap()),
                _ => prompt += &format!("<{role}>"),
            }
            match &m["content"] {
                Value::String(s) => prompt += s,
                Value::Array(parts) => {
                    for p in parts {
                        match p["type"].as_str() {
                            Some("text") => prompt += p["text"].as_str().unwrap(),
                            _ => return Err(invalid("image content is not supported")),
                        }
                    }
                }
                _ => {}
            }
            for c in m["tool_calls"].as_array().into_iter().flatten() {
                let f = &c["function"];
                prompt += &format!(
                    "{CALL}{}|{}{CALL}",
                    f["name"].as_str().unwrap(),
                    f["arguments"].as_str().unwrap()
                );
            }
        }
        if thinking {
            prompt.push(THINK_START);
        }
        let prompt: Vec<u32> = prompt.chars().map(|c| c as u32).collect();
        let max_tokens = body["max_tokens"].as_u64().map_or(64, |m| m as u32);
        if prompt.len() as u32 + max_tokens > context_tokens {
            return Err(ChatError::ContextLength {
                message: format!(
                    "{} prompt + {max_tokens} completion tokens exceed the context of {context_tokens}",
                    prompt.len()
                ),
            });
        }
        let stops = match &body["stop"] {
            Value::String(s) => vec![s.clone()],
            Value::Array(v) => v.iter().map(|s| s.as_str().unwrap().to_string()).collect(),
            _ => vec![],
        };
        let (temperature, top_p) = if thinking {
            (1.0, 0.95)
        } else {
            (
                body["temperature"].as_f64().unwrap_or(1.0) as f32,
                body["top_p"].as_f64().unwrap_or(1.0) as f32,
            )
        };
        let (tx, rx) = unbounded_channel();
        Ok(Prepared {
            prompt,
            stop_token_ids: FAKE_STOP_IDS.to_vec(),
            max_tokens,
            temperature,
            top_p,
            parser: Box::new(FakeParser {
                tx: Some(tx),
                rx,
                decoder: FakeDecoder(vec![]),
                state: if thinking {
                    ParseState::Reasoning
                } else {
                    ParseState::Content
                },
                thinking,
                reasoning_tokens: 0,
                held: vec![],
                stops,
                pending: String::new(),
                pending_lps: vec![],
                calls: false,
            }),
        })
    }
}

enum ParseState {
    Reasoning,
    Content,
    Name(String),
    Args,
    Done,
}

/// Deltas go through a channel, as an asynchronous parser's would.
struct FakeParser {
    tx: Option<UnboundedSender<Result<ChatDelta, String>>>,
    rx: UnboundedReceiver<Result<ChatDelta, String>>,
    decoder: FakeDecoder,
    state: ParseState,
    thinking: bool,
    reasoning_tokens: u32,
    /// Logprobs of tokens whose text is incomplete (split characters).
    held: Vec<TokenLogprob>,
    stops: Vec<String>,
    /// Content that could still become a stop sequence, and its tokens' logprobs.
    pending: String,
    pending_lps: Vec<TokenLogprob>,
    calls: bool,
}

impl FakeParser {
    fn send(&self, d: ChatDelta) {
        let _ = self.tx.as_ref().unwrap().send(Ok(d));
    }

    fn flush_content(&mut self) {
        if !self.pending.is_empty() || !self.pending_lps.is_empty() {
            let d = ChatDelta::Content {
                text: std::mem::take(&mut self.pending),
                logprobs: std::mem::take(&mut self.pending_lps),
            };
            self.send(d);
        }
    }

    fn end(&mut self, reason: ChatFinish) {
        self.send(ChatDelta::Finish {
            reason,
            reasoning_tokens: self.thinking.then_some(self.reasoning_tokens),
        });
        self.tx = None;
        self.state = ParseState::Done;
    }

    fn content(&mut self, text: String, lps: Vec<TokenLogprob>) {
        self.pending += &text;
        self.pending_lps.extend(lps);
        if let Some(pos) = self
            .stops
            .iter()
            .filter_map(|s| self.pending.find(s.as_str()))
            .min()
        {
            // Text before the stop sequence; the logprobs of the tokens it cut are not reported.
            let before = self.pending[..pos].to_string();
            self.pending.clear();
            self.pending_lps.clear();
            if !before.is_empty() {
                self.send(ChatDelta::Content {
                    text: before,
                    logprobs: vec![],
                });
            }
            self.end(ChatFinish::StopSequence);
            return;
        }
        let holds = self.stops.iter().any(|s| {
            s.char_indices()
                .skip(1)
                .any(|(i, _)| self.pending.ends_with(&s[..i]))
        });
        if !holds {
            self.flush_content();
        }
    }
}

impl FakeParser {
    fn push_with_top(&mut self, tokens: &[u32], logprobs: Option<&[f32]>, top: &[(u32, f32)]) {
        for (i, &t) in tokens.iter().enumerate() {
            if let ParseState::Done = self.state {
                return;
            }
            if let Some(lp) = logprobs {
                self.held.push(TokenLogprob {
                    bytes: FakeCodec.token_bytes(t),
                    logprob: lp[i],
                    top: top
                        .iter()
                        .map(|&(id, logprob)| TopLogprob {
                            bytes: FakeCodec.token_bytes(id),
                            logprob,
                        })
                        .collect(),
                });
            }
            let text = self.decoder.push(t);
            if text.is_empty() {
                continue;
            }
            let lps = std::mem::take(&mut self.held);
            let c = text.chars().next().unwrap();
            match &mut self.state {
                ParseState::Reasoning if c == THINK_END => self.state = ParseState::Content,
                ParseState::Reasoning => {
                    self.reasoning_tokens += 1;
                    self.send(ChatDelta::Reasoning {
                        text,
                        logprobs: lps,
                    });
                }
                ParseState::Content if c == CALL => {
                    self.flush_content();
                    self.state = ParseState::Name(String::new());
                }
                ParseState::Content => self.content(text, lps),
                ParseState::Name(name) if c == '|' => {
                    let name = std::mem::take(name);
                    self.calls = true;
                    self.send(ChatDelta::ToolCall { name });
                    self.state = ParseState::Args;
                }
                ParseState::Name(name) => *name += &text,
                ParseState::Args if c == CALL => self.state = ParseState::Content,
                ParseState::Args => self.send(ChatDelta::ToolCallArguments { arguments: text }),
                ParseState::Done => {}
            }
        }
    }
}

impl ChatParser for FakeParser {
    fn push(&mut self, tokens: &[u32], logprobs: Option<&[f32]>) {
        self.push_with_top(tokens, logprobs, &[]);
    }

    fn push_ranked(&mut self, token: u32, logprob: f32, top: &[(u32, f32)]) {
        self.push_with_top(&[token], Some(&[logprob]), top);
    }
    fn finish(&mut self, reason: EngineFinish) {
        if let ParseState::Done = self.state {
            return;
        }
        self.flush_content();
        self.end(match reason {
            EngineFinish::Stop if self.calls => ChatFinish::ToolCalls,
            EngineFinish::Stop => ChatFinish::Stop,
            EngineFinish::Length => ChatFinish::Length,
        });
    }

    fn next_delta(&mut self) -> DeltaFuture<'_> {
        Box::pin(self.rx.recv())
    }
}

enum Script {
    /// Emit the text's chars then Done with this reason.
    Text(&'static str, FinishReason),
    /// Emit the text's chars, then keep the stream open (until cancelled).
    Hang(&'static str),
    Fail,
    /// Emit these token ids, then Done.
    Tokens(&'static [u32]),
}

struct FakeEngine {
    script: Script,
    seen: Mutex<Vec<Request>>,
    cancelled: Mutex<Vec<u64>>,
    open: Mutex<Vec<UnboundedSender<Event>>>,
    /// The `cached_tokens` every `Done` of a finished script reports.
    cached: u32,
    /// Refuses requests that do not fit it alone; a prompt starting with `a` has the prefix hit `cached`.
    ledger: Option<Ledger>,
}

impl FakeEngine {
    fn new(script: Script) -> Arc<Self> {
        Arc::new(Self {
            script,
            seen: Default::default(),
            cancelled: Default::default(),
            open: Default::default(),
            cached: 0,
            ledger: None,
        })
    }

    /// A FakeEngine whose finished requests report `cached` prompt tokens restored from the prefix cache.
    fn cached(script: Script, cached: u32) -> Arc<Self> {
        let mut e = Self::new(script);
        Arc::get_mut(&mut e).unwrap().cached = cached;
        e
    }

    /// This engine behind `ledger`.
    fn behind(mut self: Arc<Self>, ledger: Ledger) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().ledger = Some(ledger);
        self
    }
}
/// Sampled `z` is outside the top list; other sampled tokens rank first.
fn ranked(n: u16, sampled: u32, logprob: f32) -> Vec<(u32, f32)> {
    let count = usize::from(n);
    if count < 2 {
        return vec![];
    }
    (sampled != u32::from('z'))
        .then_some((sampled, logprob))
        .into_iter()
        // The first two alternatives have the same lossy text but different bytes and probabilities.
        .chain([(RAW + 0x80, -3.0), (RAW + 0x81, -4.0)])
        .chain((0..).map(|i| (0x100 + i, -5.0 - (i / 2) as f32)))
        .filter(|&(id, lp)| id != sampled || lp == logprob)
        .take(count)
        .collect()
}
impl FakeEngine {
    /// Runs `r`'s script.
    fn play(&self, r: Request) -> UnboundedReceiver<Event> {
        let (tx, rx) = unbounded_channel();
        let id = r.id;
        let n = r.prompt.len() as u32;
        let text = match &self.script {
            Script::Text(t, _) | Script::Hang(t) => *t,
            Script::Fail | Script::Tokens(_) => "",
        };
        if let Script::Tokens(ts) = &self.script {
            for (step, &token) in ts.iter().enumerate() {
                let _ = tx.send(Event::Token {
                    id,
                    step: step as u32,
                    token,
                    logprob: r.params.logprobs.then_some(-0.25),
                    top: ranked(r.params.top_logprobs, token, -0.25),
                });
            }
            let _ = tx.send(Event::Done {
                id,
                reason: FinishReason::Length,
                prompt_tokens: n,
                completion_tokens: ts.len() as u32,
                cached_tokens: self.cached,
            });
        }
        for (step, c) in text.chars().enumerate() {
            let logprob = if c == 'z' { -1000.0 } else { -0.5 };
            let _ = tx.send(Event::Token {
                id,
                step: step as u32,
                token: c as u32,
                logprob: r.params.logprobs.then_some(logprob),
                top: ranked(r.params.top_logprobs, c as u32, logprob),
            });
        }
        match &self.script {
            Script::Text(t, reason) => {
                let _ = tx.send(Event::Done {
                    id,
                    reason: *reason,
                    prompt_tokens: n,
                    completion_tokens: t.chars().count() as u32,
                    cached_tokens: self.cached,
                });
            }
            Script::Hang(_) => self.open.lock().unwrap().push(tx),
            Script::Tokens(_) => {}
            Script::Fail => {
                let _ = tx.send(Event::Error {
                    id,
                    msg: "boom".into(),
                });
            }
        }
        self.seen.lock().unwrap().push(r);
        rx
    }
}

impl Engine for FakeEngine {
    fn submit_checked(&self, r: Request, _: leo_obs::request::Ctx) -> CheckedSubmit<'_> {
        let hit = r.prompt.first() == Some(&u32::from('a'));
        let cached = if hit { self.cached as usize } else { 0 };
        let checked = self.ledger.map_or(Ok(()), |l| {
            l.check_cached(r.prompt.len(), r.params.max_tokens, cached)
        });
        Box::pin(std::future::ready(Submission {
            events: checked.map(|()| self.play(r)),
            max_prompt_tokens: self.max_prompt_tokens(),
        }))
    }

    fn max_prompt_tokens(&self) -> Option<u32> {
        self.ledger.map(|l| l.max_prompt() as u32)
    }
    fn cancel(&self, id: u64) {
        self.cancelled.lock().unwrap().push(id);
        for tx in self.open.lock().unwrap().iter() {
            let _ = tx.send(Event::Done {
                id,
                reason: FinishReason::Cancelled,
                prompt_tokens: 1,
                completion_tokens: 1,
                cached_tokens: 0,
            });
        }
    }
}

fn config(context_tokens: u32) -> ServerConfig {
    ServerConfig {
        model: "leo-test".into(),
        aliases: vec!["leo-checkpoint".into()],
        default_max_tokens: 64,
        context_tokens,
        max_top_logprobs: 20,
    }
}

fn app(e: &Arc<FakeEngine>) -> Router {
    app_with(e, &FakeChat::new())
}

fn app_with(e: &Arc<FakeEngine>, chat: &Arc<FakeChat>) -> Router {
    router(
        e.clone(),
        Arc::new(FakeCodec),
        chat.clone(),
        config(1000),
        None,
    )
}

fn post(path: &str, body: Value) -> HttpRequest<Body> {
    HttpRequest::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn json_of(r: axum::response::Response) -> (StatusCode, Value) {
    let st = r.status();
    let b = to_bytes(r.into_body(), 1 << 20).await.unwrap();
    (st, serde_json::from_slice(&b).unwrap())
}

/// Data payloads of an SSE body.
fn sse_data(body: &str) -> Vec<String> {
    body.split("\n\n")
        .filter(|f| !f.trim().is_empty())
        .map(|f| f.strip_prefix("data: ").expect("data frame").to_string())
        .collect()
}

#[tokio::test]
async fn models() {
    let e = FakeEngine::new(Script::Fail);
    let r = app(&e)
        .oneshot(HttpRequest::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert!(!r.headers().contains_key("x-leo-max-prompt-tokens"));
    let (st, v) = json_of(r).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(v["object"], "list");
    assert_eq!(v["data"][0]["id"], "leo-test");
    // A text-only server never advertises image input.
    assert_eq!(v["data"][0]["input_modalities"], json!(["text"]));
}

#[tokio::test]
async fn completion_full() {
    let e = FakeEngine::new(Script::Text("hello", FinishReason::Length));
    let body = json!({"prompt": "hi", "max_tokens": 5, "temperature": 0.5, "top_p": 0.9,
                      "seed": 7, "logprobs": 1});
    let (st, v) = json_of(
        app(&e)
            .oneshot(post("/v1/completions", body))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(v["object"], "text_completion");
    assert_eq!(v["model"], "leo-test");
    assert_eq!(v["choices"][0]["text"], "hello");
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(
        v["usage"],
        json!({"prompt_tokens": 2, "completion_tokens": 5, "total_tokens": 7,
               "prompt_tokens_details": {"cached_tokens": 0}})
    );
    let lp = &v["choices"][0]["logprobs"];
    assert_eq!(lp["tokens"], json!(["h", "e", "l", "l", "o"]));
    assert_eq!(lp["token_logprobs"][0], -0.5);
    assert_eq!(lp["top_logprobs"][0], json!({"h": -0.5}));
    assert_eq!(lp["text_offset"], json!([0, 1, 2, 3, 4]));
    let seen = e.seen.lock().unwrap();
    let p = &seen[0].params;
    assert_eq!(seen[0].prompt, vec![104, 105]);
    assert_eq!(
        (p.temperature, p.top_p, p.seed, p.max_tokens),
        (0.5, 0.9, 7, 5)
    );
    assert_eq!(p.stop_token_ids, vec![0]);
    assert!(p.logprobs);
}

#[tokio::test]
async fn chat_full() {
    let e = FakeEngine::new(Script::Text("ok", FinishReason::Stop));
    let body = json!({"model": "leo-test", "messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": [{"type": "text", "text": "u"}]}], "logprobs": true});
    let (st, v) = json_of(
        app(&e)
            .oneshot(post("/v1/chat/completions", body))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(
        v["choices"][0]["message"],
        json!({"role": "assistant", "content": "ok"})
    );
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(v["choices"][0]["logprobs"]["content"][1]["token"], "k");
    assert_eq!(
        v["choices"][0]["logprobs"]["content"][0]["top_logprobs"][0]["logprob"],
        -0.5
    );
    let seen = e.seen.lock().unwrap();
    let prompt: String = seen[0]
        .prompt
        .iter()
        .map(|&t| char::from_u32(t).unwrap())
        .collect();
    assert_eq!(prompt, "<system>s<user>u");
    assert_eq!(seen[0].params.max_tokens, 64);
    assert!(seen[0].params.logprobs);
}

#[tokio::test]
async fn chat_top_logprobs() {
    let e = FakeEngine::new(Script::Text("az", FinishReason::Length));
    for count in [None, Some(0), Some(1), Some(5), Some(20), Some(256)] {
        let mut cfg = config(1000);
        if count == Some(256) {
            cfg.max_top_logprobs = 256;
        }
        let chat = FakeChat::new();
        let app = router(e.clone(), Arc::new(FakeCodec), chat.clone(), cfg, None);
        let mut body = json!({"messages": [{"role": "user", "content": "q"}], "logprobs": true});
        if let Some(n) = count {
            body["top_logprobs"] = json!(n);
        }
        let (status, v) = chat_full_body(app, body).await;
        assert_eq!(status, StatusCode::OK);
        assert!(chat.seen.lock().unwrap()[0].get("top_logprobs").is_none());
        let content = v["choices"][0]["logprobs"]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        let n = count.unwrap_or(1);
        for (entry, (token, lp, bytes)) in
            content.iter().zip([("a", -0.5, 97), ("z", -1000.0, 122)])
        {
            assert_eq!(entry["token"], token);
            assert_eq!(entry["logprob"], lp);
            assert_eq!(entry["bytes"], json!([bytes]));
            let top = entry["top_logprobs"].as_array().unwrap();
            assert_eq!(top.len(), n);
            if n == 1 || (n >= 2 && token == "a") {
                assert_eq!(
                    top[0],
                    json!({"token": token, "logprob": lp, "bytes": [bytes]})
                );
            } else {
                assert!(top.iter().all(|a| a["token"] != token));
            }
            let values: Vec<_> = top.iter().map(|a| a["logprob"].as_f64().unwrap()).collect();
            assert!(values.windows(2).all(|p| p[0] >= p[1]));
            assert!(values.iter().map(|v| v.exp()).sum::<f64>() <= 1.0 + 1e-4);
        }
        if n >= 5 {
            let a = &content[0]["top_logprobs"];
            assert_eq!(a[1], json!({"token": "�", "logprob": -3.0, "bytes": [128]}));
            assert_eq!(a[2], json!({"token": "�", "logprob": -4.0, "bytes": [129]}));
            assert_eq!(
                a[3],
                json!({"token": "Ā", "logprob": -5.0, "bytes": [196, 128]})
            );
            assert_eq!(
                a[4],
                json!({"token": "ā", "logprob": -5.0, "bytes": [196, 129]})
            );
        }
        let seen = e.seen.lock().unwrap();
        let p = &seen.last().unwrap().params;
        assert!(p.logprobs);
        assert_eq!(p.top_logprobs, if n >= 2 { n as u16 } else { 0 });
    }
}

#[tokio::test]
async fn completion_top_logprobs_legacy_shape() {
    let e = FakeEngine::new(Script::Text("az", FinishReason::Length));
    for (count, include) in [
        (None, false),
        (None, true),
        (Some(0), true),
        (Some(1), true),
        (Some(5), true),
        (Some(20), true),
    ] {
        let mut body = json!({"prompt": "hi"});
        if include {
            body["logprobs"] = json!(count);
        }
        let (status, v) = json_of(
            app(&e)
                .oneshot(post("/v1/completions", body))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let lp = &v["choices"][0]["logprobs"];
        let Some(count) = count else {
            assert!(lp.is_null());
            continue;
        };
        assert_eq!(lp["tokens"], json!(["a", "z"]));
        assert_eq!(lp["token_logprobs"], json!([-0.5, -1000.0]));
        if count <= 1 {
            assert_eq!(lp["top_logprobs"], json!([{"a": -0.5}, {"z": -1000.0}]));
            assert_eq!(
                e.seen.lock().unwrap().last().unwrap().params.top_logprobs,
                0
            );
            continue;
        }
        let a = lp["top_logprobs"][0].as_object().unwrap();
        assert_eq!(a.len(), count - 1); // Two alternatives decode to "�".
        assert_eq!(a["a"], -0.5);
        assert_eq!(a["�"], -3.0);
        let z = lp["top_logprobs"][1].as_object().unwrap();
        assert_eq!(z.len(), count); // Same collision, plus the sampled token outside top N.
        assert_eq!(z["z"], -1000.0);
        assert_eq!(z["�"], -3.0);
        assert_eq!(z.keys().next_back().unwrap(), "z");
        assert!(
            z.values()
                .map(|v| v.as_f64().unwrap())
                .zip(z.values().skip(1).map(|v| v.as_f64().unwrap()))
                .all(|(a, b)| a >= b)
        );
    }
}

#[tokio::test]
async fn top_logprobs_validation() {
    let e = FakeEngine::new(Script::Text("a", FinishReason::Length));
    let app_with_cap = |cap| {
        router(
            e.clone(),
            Arc::new(FakeCodec),
            FakeChat::new(),
            ServerConfig {
                max_top_logprobs: cap,
                ..config(1000)
            },
            None,
        )
    };
    for (cap, count, enabled) in [(20, -1, true), (20, 21, true), (20, 2, false), (3, 4, true)] {
        let body = json!({"messages": [{"role": "user", "content": "q"}],
                          "logprobs": enabled, "top_logprobs": count});
        let (status, v) = chat_full_body(app_with_cap(cap), body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["param"], "top_logprobs");
    }
    for (cap, count) in [(20, -1), (20, 21), (3, 4)] {
        let body = json!({"prompt": "hi", "logprobs": count});
        let r = app_with_cap(cap)
            .oneshot(post("/v1/completions", body))
            .await
            .unwrap();
        let (status, v) = json_of(r).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["param"], "logprobs");
    }
    assert!(e.seen.lock().unwrap().is_empty());
    let body = json!({"messages": [{"role": "user", "content": "q"}], "top_logprobs": 1});
    let (status, v) = chat_full_body(app_with_cap(3), body).await;
    assert_eq!(status, StatusCode::OK);
    assert!(v["choices"][0]["logprobs"].is_null());
}

/// `priority`: absent is 0; an integer (negative too) reaches the engine; anything else is a 400.
#[tokio::test]
async fn priority_field() {
    let e = FakeEngine::new(Script::Text("a", FinishReason::Length));
    let chat = |priority: Option<Value>| {
        let mut body = json!({"messages": [{"role": "user", "content": "q"}]});
        if let Some(p) = priority {
            body["priority"] = p;
        }
        body
    };
    for (given, want) in [
        (None, 0),
        (Some(json!(0)), 0),
        (Some(json!(-2)), -2),
        (Some(json!(7)), 7),
        (Some(json!(null)), 0),
    ] {
        let (status, _) = chat_full_body(app(&e), chat(given.clone())).await;
        assert_eq!(status, StatusCode::OK, "{given:?}");
        let mut body = json!({"prompt": "hi"});
        if let Some(p) = &given {
            body["priority"] = p.clone();
        }
        let r = app(&e)
            .oneshot(post("/v1/completions", body))
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK, "{given:?}");
        let seen = e.seen.lock().unwrap();
        let [.., chat_seen, completion_seen] = &seen[..] else {
            panic!("{} requests", seen.len());
        };
        assert_eq!(chat_seen.priority, want, "{given:?}");
        assert_eq!(completion_seen.priority, want, "{given:?}");
    }
    let before = e.seen.lock().unwrap().len();
    for bad in [
        json!(1.5),
        json!("high"),
        json!(true),
        json!([1]),
        json!(2_147_483_648_i64),
        json!(-2_147_483_649_i64),
    ] {
        let (status, v) = chat_full_body(app(&e), chat(Some(bad.clone()))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{bad}");
        let r = app(&e)
            .oneshot(post(
                "/v1/completions",
                json!({"prompt": "hi", "priority": bad}),
            ))
            .await
            .unwrap();
        let (status, v) = json_of(r).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{bad}");
    }
    assert_eq!(
        e.seen.lock().unwrap().len(),
        before,
        "none reached the engine"
    );
}
#[tokio::test]
async fn completion_stream_framing() {
    let e = FakeEngine::new(Script::Text("ab", FinishReason::Stop));
    let body = json!({"prompt": "hi", "stream": true, "stream_options": {"include_usage": true}});
    let r = app(&e)
        .oneshot(post("/v1/completions", body))
        .await
        .unwrap();
    assert_eq!(r.headers()["content-type"], "text/event-stream");
    let b = to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let frames = sse_data(std::str::from_utf8(&b).unwrap());
    assert_eq!(frames.last().unwrap(), "[DONE]");
    let v: Vec<Value> = frames[..frames.len() - 1]
        .iter()
        .map(|f| serde_json::from_str(f).unwrap())
        .collect();
    assert_eq!(v.len(), 4); // a, b, finish, usage
    assert_eq!(v[0]["choices"][0]["text"], "a");
    assert_eq!(v[1]["choices"][0]["text"], "b");
    assert_eq!(v[2]["choices"][0]["finish_reason"], "stop");
    assert_eq!(v[3]["choices"], json!([]));
    assert_eq!(v[3]["usage"]["total_tokens"], 4);
}

#[tokio::test]
async fn sse_timeline_stamps_application_yields() {
    fn clock() -> u64 {
        use std::sync::atomic::{AtomicU64, Ordering};
        static CLOCK: AtomicU64 = AtomicU64::new(1);
        CLOCK.fetch_add(1, Ordering::Relaxed)
    }
    let path = std::env::temp_dir().join(format!("leo-http-timeline-{}.jsonl", std::process::id()));
    let trace = leo_engine::timeline::ServeTimeline::open(&path, clock).unwrap();
    let e = FakeEngine::new(Script::Text("ab", FinishReason::Stop));
    let app = router(
        e,
        Arc::new(FakeCodec),
        FakeChat::new(),
        config(1000),
        Some(trace.clone()),
    );
    let r = app
        .oneshot(post(
            "/v1/completions",
            json!({"prompt": "hi", "stream": true}),
        ))
        .await
        .unwrap();
    let body = to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let frames = sse_data(std::str::from_utf8(&body).unwrap());
    assert_eq!(frames.len(), 4); // Two tokens, finish, [DONE].
    assert_eq!(frames.last().unwrap(), "[DONE]");
    assert!(trace.flush(std::time::Duration::from_secs(2)));
    let rows = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let rows: Vec<Value> = rows
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(rows.iter().all(|r| r["id"] == 0 && r["request_id"] == 1));
    for step in [0, 1] {
        let phase = |name| {
            rows.iter()
                .find(|r| r["name"] == name && r["aux"] == step)
                .unwrap()
        };
        let ns = |r: &Value, key| r[key].as_u64().unwrap();
        let rx = phase("http_event_recv");
        let ser = phase("http_sse_serialize");
        let sse = phase("http_sse_frame");
        let y = phase("http_sse_yield");
        assert_eq!(rx["start_ns"], rx["end_ns"]);
        assert!(ns(rx, "end_ns") <= ns(ser, "start_ns"));
        assert!(ns(ser, "end_ns") <= ns(sse, "start_ns"));
        assert!(ns(sse, "end_ns") <= ns(y, "start_ns"));
        assert_eq!(y["start_ns"], y["end_ns"]);
    }
    assert_eq!(
        rows.iter()
            .filter(|r| r["name"] == "http_sse_yield")
            .count(),
        frames.len()
    );
}

#[tokio::test]
async fn chat_stream_framing() {
    let e = FakeEngine::new(Script::Text("ab", FinishReason::Length));
    let body = json!({"messages": [{"role": "user", "content": "q"}], "stream": true});
    let r = app(&e)
        .oneshot(post("/v1/chat/completions", body))
        .await
        .unwrap();
    let b = to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let frames = sse_data(std::str::from_utf8(&b).unwrap());
    let v: Vec<Value> = frames[..frames.len() - 1]
        .iter()
        .map(|f| serde_json::from_str(f).unwrap())
        .collect();
    assert_eq!(frames.last().unwrap(), "[DONE]");
    assert_eq!(v.len(), 4); // role, a, b, finish (no usage chunk unless asked)
    assert_eq!(v[0]["object"], "chat.completion.chunk");
    assert_eq!(v[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(v[1]["choices"][0]["delta"]["content"], "a");
    assert_eq!(v[3]["choices"][0]["finish_reason"], "length");
    assert!(v[3].get("usage").is_none());
}

#[tokio::test]
async fn stop_string_cancels_and_truncates() {
    let e = FakeEngine::new(Script::Hang("abENDxyz"));
    let body = json!({"prompt": "hi", "stop": ["END"]});
    let (st, v) = json_of(
        app(&e)
            .oneshot(post("/v1/completions", body))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(v["choices"][0]["text"], "ab");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(e.cancelled.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn stop_string_streaming_holds_back_prefix() {
    let e = FakeEngine::new(Script::Hang("aENDb"));
    let body = json!({"prompt": "hi", "stop": "END", "stream": true});
    let r = app(&e)
        .oneshot(post("/v1/completions", body))
        .await
        .unwrap();
    let b = to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let frames = sse_data(std::str::from_utf8(&b).unwrap());
    let text: String = frames[..frames.len() - 1]
        .iter()
        .map(|f| {
            let v: Value = serde_json::from_str(f).unwrap();
            v["choices"][0]["text"].as_str().unwrap().to_string()
        })
        .collect();
    assert_eq!(text, "a");
}

#[tokio::test]
async fn disconnect_cancels() {
    let e = FakeEngine::new(Script::Hang("ab"));
    let body = json!({"prompt": "hi", "stream": true});
    let r = app(&e)
        .oneshot(post("/v1/completions", body))
        .await
        .unwrap();
    let mut s = r.into_body().into_data_stream();
    let first = s.next().await.unwrap().unwrap();
    assert!(std::str::from_utf8(&first).unwrap().contains("\"a\""));
    assert!(e.cancelled.lock().unwrap().is_empty());
    drop(s);
    assert_eq!(e.cancelled.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn finished_request_is_not_cancelled() {
    let e = FakeEngine::new(Script::Text("a", FinishReason::Stop));
    let r = app(&e)
        .oneshot(post("/v1/completions", json!({"prompt": "hi"})))
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    drop(r);
    assert!(e.cancelled.lock().unwrap().is_empty());
}

#[tokio::test]
async fn errors() {
    let e = FakeEngine::new(Script::Fail);
    let cases = [
        (
            "/v1/completions",
            json!({"prompt": "hi", "temperature": 3}),
            "temperature",
        ),
        ("/v1/completions", json!({"prompt": "hi", "n": 2}), "n"),
        (
            "/v1/completions",
            json!({"prompt": "hi", "max_tokens": 0}),
            "max_tokens",
        ),
        (
            "/v1/completions",
            json!({"prompt": "hi", "top_p": 0}),
            "top_p",
        ),
        ("/v1/completions", json!({"prompt": ["a", "b"]}), "prompt"),
        (
            "/v1/completions",
            json!({"prompt": "hi", "logprobs": 21}),
            "logprobs",
        ),
        (
            "/v1/completions",
            json!({"prompt": "hi", "stop": ["a", "b", "c", "d", "e"]}),
            "stop",
        ),
        ("/v1/chat/completions", json!({"messages": []}), "messages"),
    ];
    for (path, body, param) in cases {
        let (st, v) = json_of(app(&e).oneshot(post(path, body.clone())).await.unwrap()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["param"], param, "{body}");
    }
    let r = app(&e)
        .oneshot(
            HttpRequest::post("/v1/completions")
                .body(Body::from("{not json"))
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, v) = json_of(r).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("invalid request body")
    );
    assert!(e.seen.lock().unwrap().is_empty());
}

/// The longest body, on both routes: 8 bytes for each of 1,048,576 tokens and 64 KiB.
const LARGE_BODY: usize = (8 << 20) + (64 << 10);

/// `body` with spaces up to `len` bytes, sent as a stream (no length ahead) or whole.
fn padded(path: &str, body: &Value, len: usize, streamed: bool) -> HttpRequest<Body> {
    let mut bytes = body.to_string().into_bytes();
    assert!(bytes.len() <= len, "{} bytes", bytes.len());
    bytes.resize(len, b' ');
    let body = if streamed {
        let chunks: Vec<_> = bytes.chunks(1 << 20).map(<[u8]>::to_vec).collect();
        Body::from_stream(futures::stream::iter(
            chunks.into_iter().map(Ok::<_, std::io::Error>),
        ))
    } else {
        Body::from(bytes)
    };
    HttpRequest::post(path).body(body).unwrap()
}

#[tokio::test]
async fn a_body_carries_a_prompt_of_the_whole_context_and_no_more() {
    const TOKENS: usize = 1 << 20;
    let e = FakeEngine::new(Script::Text("ok", FinishReason::Length));
    let app = router(
        e.clone(),
        Arc::new(FakeCodec),
        FakeChat::new(),
        config(2 * TOKENS as u32),
        None,
    );
    // Six digits each, the most a token id has, and written as Python does.
    let ids = format!(
        "{{\"prompt\": [{}], \"max_tokens\": 5}}",
        vec!["100123"; TOKENS].join(", ")
    );
    assert!(ids.len() > 8 << 20 && ids.len() < LARGE_BODY);
    let request = HttpRequest::post("/v1/completions").body(Body::from(ids));
    let response = app.clone().oneshot(request.unwrap()).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let text = "word ".repeat(TOKENS / 5);
    let chat = json!({"messages": [{"role": "user", "content": text}], "max_tokens": 5});
    let completion = json!({"prompt": text, "max_tokens": 5});
    for (path, body) in [
        ("/v1/completions", &completion),
        ("/v1/chat/completions", &chat),
    ] {
        for streamed in [false, true] {
            for (len, status) in [
                (LARGE_BODY, StatusCode::OK),
                (LARGE_BODY + 1, StatusCode::PAYLOAD_TOO_LARGE),
            ] {
                let request = padded(path, body, len, streamed);
                let response = app.clone().oneshot(request).await.unwrap();
                let (got, answer) = json_of(response).await;
                assert_eq!(got, status, "{path} {streamed} {len}: {answer}");
                if status != StatusCode::OK {
                    assert_eq!(answer["error"]["param"], "body");
                    let message = answer["error"]["message"].as_str().unwrap();
                    assert!(message.contains(&LARGE_BODY.to_string()), "{message}");
                }
            }
        }
    }
    let seen = e.seen.lock().unwrap();
    assert_eq!(seen.len(), 5, "nothing refused reached the engine");
    assert_eq!(seen[0].prompt, vec![100_123; TOKENS]);
    assert!(seen[1..].iter().all(|r| r.prompt.len() >= TOKENS / 5 * 5));
}

/// A body over 2 MiB is read on only when no other one is read or tokenized; shorter ones pass it.
#[tokio::test]
async fn long_bodies_are_taken_one_at_a_time() {
    let e = FakeEngine::new(Script::Text("ok", FinishReason::Length));
    let app = app(&e);
    let long = |ready: tokio::sync::oneshot::Receiver<()>| {
        let polled = Arc::new(tokio::sync::Notify::new());
        let body = json!({"prompt": "hi", "max_tokens": 5})
            .to_string()
            .into_bytes();
        let (first, last) = (polled.clone(), polled.clone());
        let spaces = vec![b' '; (2 << 20) + 1];
        let head = futures::stream::once(async move {
            first.notify_one();
            Ok::<_, std::io::Error>(spaces)
        });
        let rest = futures::stream::once(async move {
            last.notify_one();
            ready.await.map_err(std::io::Error::other)?;
            Ok(body)
        });
        let body = Body::from_stream(futures::StreamExt::chain(head, rest));
        let request = HttpRequest::post("/v1/completions").body(body).unwrap();
        (polled, tokio::spawn(app.clone().oneshot(request)))
    };
    let ((release, ready), (release_second, ready_second)) = (
        tokio::sync::oneshot::channel(),
        tokio::sync::oneshot::channel(),
    );
    let (first, first_done) = long(ready);
    first.notified().await;
    // Its rest is asked for, so it has the turn.
    first.notified().await;
    let (second, second_done) = long(ready_second);
    second.notified().await;
    let short = app
        .clone()
        .oneshot(post("/v1/completions", json!({"prompt": "hi"})));
    assert_eq!(short.await.unwrap().status(), StatusCode::OK);
    let waits = tokio::time::timeout(Duration::from_millis(100), second.notified()).await;
    assert!(waits.is_err(), "the second one is not read on");
    release.send(()).unwrap();
    assert_eq!(first_done.await.unwrap().unwrap().status(), StatusCode::OK);
    second.notified().await;
    release_second.send(()).unwrap();
    assert_eq!(second_done.await.unwrap().unwrap().status(), StatusCode::OK);
}
#[tokio::test]
async fn engine_error() {
    let e = FakeEngine::new(Script::Fail);
    let (st, v) = json_of(
        app(&e)
            .oneshot(post("/v1/completions", json!({"prompt": "hi"})))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(v["error"]["message"], "boom");

    let r = app(&e)
        .oneshot(post(
            "/v1/completions",
            json!({"prompt": "hi", "stream": true}),
        ))
        .await
        .unwrap();
    let b = to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let frames = sse_data(std::str::from_utf8(&b).unwrap());
    assert_eq!(frames.len(), 2);
    assert!(frames[0].contains("boom"));
    assert_eq!(frames[1], "[DONE]");
    assert!(e.cancelled.lock().unwrap().is_empty());
}

#[tokio::test]
async fn binds_loopback() {
    let l = leo_server::bind(0).await.unwrap();
    assert!(l.local_addr().unwrap().ip().is_loopback());
}

const SPLIT: &[u32] = &[97, RAW + 0xc3, RAW + 0xa9, 98];

#[tokio::test]
async fn logprobs_exclude_withheld_stop_text() {
    // "aENDb": the stop string hits on the third token; only "a" is emitted.
    let e = FakeEngine::new(Script::Hang("aENDb"));
    let body = json!({"prompt": "hi", "stop": "END", "logprobs": 5});
    let (_, v) = json_of(
        app(&e)
            .oneshot(post("/v1/completions", body))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(v["choices"][0]["text"], "a");
    assert_eq!(v["choices"][0]["logprobs"]["tokens"], json!(["a"]));
    let top = &v["choices"][0]["logprobs"]["top_logprobs"];
    assert_eq!(top.as_array().unwrap().len(), 1);
    assert_eq!(top[0]["a"], -0.5);

    let e = FakeEngine::new(Script::Hang("aENDb"));
    let body = json!({"prompt": "hi", "stop": "END", "logprobs": 5, "stream": true});
    let r = app(&e)
        .oneshot(post("/v1/completions", body))
        .await
        .unwrap();
    let b = to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let frames = sse_data(std::str::from_utf8(&b).unwrap());
    let mut tokens = vec![];
    let mut streamed_top = vec![];
    for f in &frames[..frames.len() - 1] {
        let v: Value = serde_json::from_str(f).unwrap();
        streamed_top.extend(
            v["choices"][0]["logprobs"]["top_logprobs"]
                .as_array()
                .unwrap()
                .iter()
                .cloned(),
        );
        tokens.extend(
            v["choices"][0]["logprobs"]["tokens"]
                .as_array()
                .cloned()
                .unwrap_or_default(),
        );
    }
    assert_eq!(tokens, vec![json!("a")]);
    assert_eq!(&streamed_top, top.as_array().unwrap());
}

#[tokio::test]
async fn logprobs_of_tokens_splitting_a_character() {
    let e = FakeEngine::new(Script::Tokens(SPLIT));
    let body = json!({"messages": [{"role": "user", "content": "q"}], "logprobs": true, "top_logprobs": 5});
    let (_, v) = chat_full_body(app(&e), body.clone()).await;
    assert_eq!(v["choices"][0]["message"]["content"], "a\u{e9}b");
    let c = v["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(c.len(), 4);
    assert_eq!(c[1]["bytes"], json!([0xc3]));
    assert_eq!(c[2]["bytes"], json!([0xa9]));
    for (entry, &token) in c.iter().zip(SPLIT) {
        let top = entry["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 5);
        assert_eq!(top[0]["bytes"], json!(FakeCodec.token_bytes(token)));
    }
    let chunks = chat_chunks(app(&e), body).await;
    let split_delta = chunks
        .iter()
        .find(|chunk| chunk["choices"][0]["delta"]["content"] == "é")
        .unwrap();
    assert_eq!(
        split_delta["choices"][0]["logprobs"]["content"],
        json!(c[1..3])
    );

    let e = FakeEngine::new(Script::Tokens(SPLIT));
    let body = json!({"prompt": "hi", "logprobs": 5});
    let (_, v) = json_of(
        app(&e)
            .oneshot(post("/v1/completions", body))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(v["choices"][0]["text"], "a\u{e9}b");
    assert_eq!(
        v["choices"][0]["logprobs"]["text_offset"],
        json!([0, 1, 2, 3])
    );

    let e = FakeEngine::new(Script::Tokens(SPLIT));
    let body = json!({"prompt": "hi", "logprobs": 5, "stream": true});
    let r = app(&e)
        .oneshot(post("/v1/completions", body))
        .await
        .unwrap();
    let b = to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let frames = sse_data(std::str::from_utf8(&b).unwrap());
    let mut text = String::new();
    let mut offsets = vec![];
    let mut top = vec![];
    for f in &frames[..frames.len() - 1] {
        let v: Value = serde_json::from_str(f).unwrap();
        text += v["choices"][0]["text"].as_str().unwrap();
        top.extend(
            v["choices"][0]["logprobs"]["top_logprobs"]
                .as_array()
                .unwrap()
                .iter()
                .cloned(),
        );
        offsets.extend(
            v["choices"][0]["logprobs"]["text_offset"]
                .as_array()
                .cloned()
                .unwrap_or_default(),
        );
    }
    assert_eq!(text, "a\u{e9}b");
    assert_eq!(offsets, vec![json!(0), json!(1), json!(2), json!(3)]);
    assert_eq!(
        &top,
        v["choices"][0]["logprobs"]["top_logprobs"]
            .as_array()
            .unwrap()
    );
}

async fn collect_tokens(e: &Arc<FakeEngine>, mut body: Value) -> (Value, Vec<Value>) {
    let (_, full) = json_of(
        app(e)
            .oneshot(post("/v1/completions", body.clone()))
            .await
            .unwrap(),
    )
    .await;
    body["stream"] = json!(true);
    let r = app(e).oneshot(post("/v1/completions", body)).await.unwrap();
    let b = to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let frames = sse_data(std::str::from_utf8(&b).unwrap());
    let mut tokens = vec![];
    for f in &frames[..frames.len() - 1] {
        let v: Value = serde_json::from_str(f).unwrap();
        tokens.extend(
            v["choices"][0]["logprobs"]["tokens"]
                .as_array()
                .cloned()
                .unwrap_or_default(),
        );
    }
    (full, tokens)
}

#[tokio::test]
async fn stop_inside_a_token_hides_its_logprob() {
    // Token "aEND" with stop "END": text "a" is emitted, the token is not reported.
    let e = FakeEngine::new(Script::Tokens(&[WORD, WORD + 1]));
    let body = json!({"prompt": "hi", "stop": "END", "logprobs": 1});
    let (full, streamed) = collect_tokens(&e, body).await;
    assert_eq!(full["choices"][0]["text"], "a");
    assert_eq!(full["choices"][0]["logprobs"]["tokens"], json!([]));
    assert!(streamed.is_empty());
}

#[tokio::test]
async fn false_stop_prefix_inside_a_token_is_reported_later() {
    let e = FakeEngine::new(Script::Tokens(&[WORD + 2, WORD + 3]));
    let body = json!({"prompt": "hi", "stop": "END", "logprobs": 1});
    let (full, streamed) = collect_tokens(&e, body).await;
    assert_eq!(full["choices"][0]["text"], "aENx");
    assert_eq!(
        full["choices"][0]["logprobs"]["tokens"],
        json!(["aEN", "x"])
    );
    assert_eq!(streamed, vec![json!("aEN"), json!("x")]);
}

#[tokio::test]
async fn stop_after_a_partial_character_hides_the_token() {
    // Token 1 decodes to "a" and buffers a lead byte; token 2 completes "é", which is the stop.
    let e = FakeEngine::new(Script::Tokens(&[PREFIXED, RAW + 0xa9]));
    let body = json!({"prompt": "hi", "stop": "\u{e9}", "logprobs": 1});
    let (full, streamed) = collect_tokens(&e, body).await;
    assert_eq!(full["choices"][0]["text"], "a");
    assert_eq!(full["choices"][0]["logprobs"]["tokens"], json!([]));
    assert!(streamed.is_empty());
}

#[tokio::test]
async fn stop_after_chained_split_characters_hides_tokens() {
    // "a", [c3] [a9 + c3] [a9]: the middle token completes "é" and starts another one.
    // With stop "é" + "é" matched at the end, only "a" is emitted and no token is reported.
    let e = FakeEngine::new(Script::Tokens(&[97, RAW + 0xc3, CHAIN, RAW + 0xa9]));
    let body = json!({"prompt": "hi", "stop": "\u{e9}\u{e9}", "logprobs": 1});
    let (full, streamed) = collect_tokens(&e, body).await;
    assert_eq!(full["choices"][0]["text"], "a");
    assert_eq!(full["choices"][0]["logprobs"]["tokens"], json!(["a"]));
    assert_eq!(streamed, vec![json!("a")]);
}

/// A ledger that prices only the prompt: 2 GB per token above a floor of 24 GB (the codec's tokens are chars).
fn prompt_ledger(available: u64) -> Ledger {
    Ledger {
        guard: MemoryGuard {
            available,
            steady: 0,
            floor: 24_000_000_000,
            fixed: 0,
            per_token: 2_000_000_000,
            calibration: None,
            cache: 0,
            prefix_free: 0,
        },
        kv_per_token: 0,
        context_tokens: 1000,
    }
}
#[tokio::test]
async fn refused_prompt_is_413_before_the_engine() {
    let e = FakeEngine::new(Script::Text("ok", FinishReason::Stop))
        .behind(prompt_ledger(30_000_000_000));
    let app = || {
        router(
            e.clone(),
            Arc::new(FakeCodec),
            FakeChat::new(),
            config(1000),
            None,
        )
    };
    // Streamed or not, completions or chat: the status is the error's, not a 200 with an error event.
    for (path, body) in [
        ("/v1/completions", json!({"prompt": "hello"})),
        (
            "/v1/completions",
            json!({"prompt": "hello", "stream": true}),
        ),
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hello"}]}),
        ),
    ] {
        let (st, v) = json_of(app().oneshot(post(path, body.clone())).await.unwrap()).await;
        assert_eq!(st, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["param"], "prompt");
        let m = v["error"]["message"].as_str().unwrap();
        assert!(
            m.contains("refused") && m.contains("longest accepted prompt is 3 tokens"),
            "{m}"
        );
    }
    assert!(
        e.seen.lock().unwrap().is_empty(),
        "the engine saw a refused request"
    );
    // A prompt within the budget passes.
    let (st, v) = json_of(
        app()
            .oneshot(post("/v1/completions", json!({"prompt": "hi"})))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(v["choices"][0]["text"], "ok");
    assert_eq!(e.seen.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn cold_prompt_is_413_but_prefix_hit_with_same_budget_streams() {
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
    let e = FakeEngine::cached(Script::Text("x", FinishReason::Length), 71 * 4096).behind(ledger);
    let app = router(
        e.clone(),
        Arc::new(FakeCodec),
        FakeChat::new(),
        config(ledger.context_tokens as u32),
        None,
    );
    let request = |ch: &str| {
        post(
            "/v1/completions",
            json!({
                "prompt": ch.repeat(300_000), "max_tokens": 1, "stream": true,
                "stream_options": {"include_usage": true},
            }),
        )
    };
    let (status, body) = json_of(app.clone().oneshot(request("b")).await.unwrap()).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(body["error"]["param"], "prompt");
    assert!(
        !body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("accepted max_tokens")
    );
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("retry later")
    );
    assert!(e.seen.lock().unwrap().is_empty());

    let over_output = post(
        "/v1/completions",
        json!({
            "prompt": "b".repeat(50_000), "max_tokens": 1, "stream": true,
        }),
    );
    let (status, body) = json_of(app.clone().oneshot(over_output).await.unwrap()).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(body["error"]["param"], "max_tokens");
    assert!(e.seen.lock().unwrap().is_empty());
    let response = app.oneshot(request("a")).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    let frames = sse_data(std::str::from_utf8(&body).unwrap());
    assert_eq!(frames.last().unwrap(), "[DONE]");
    let usage: Value = serde_json::from_str(&frames[frames.len() - 2]).unwrap();
    assert_eq!(usage["usage"]["prompt_tokens"], 300_000);
    assert_eq!(
        usage["usage"]["prompt_tokens_details"]["cached_tokens"],
        290_816
    );
    assert_eq!(e.seen.lock().unwrap().len(), 1);
}

/// A streamed chat response's chunks (without `[DONE]`).
async fn chat_chunks(app: Router, mut body: Value) -> Vec<Value> {
    body["stream"] = json!(true);
    let r = app
        .oneshot(post("/v1/chat/completions", body))
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    let b = to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let frames = sse_data(std::str::from_utf8(&b).unwrap());
    assert_eq!(frames.last().unwrap(), "[DONE]");
    frames[..frames.len() - 1]
        .iter()
        .map(|f| serde_json::from_str(f).unwrap())
        .collect()
}

async fn chat_full_body(app: Router, body: Value) -> (StatusCode, Value) {
    json_of(
        app.oneshot(post("/v1/chat/completions", body))
            .await
            .unwrap(),
    )
    .await
}

/// The concatenated string field `key` of the chunks' deltas.
fn delta_text(chunks: &[Value], key: &str) -> String {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"][key].as_str())
        .collect()
}

#[tokio::test]
async fn thinking_full_and_streamed() {
    let body = json!({"messages": [{"role": "user", "content": "q"}],
                      "thinking": {"type": "enabled"}, "temperature": 0.3,
                      "logprobs": true, "top_logprobs": 5});
    let e = FakeEngine::new(Script::Text("hmm\u{203a}ok", FinishReason::Stop));
    let (st, v) = chat_full_body(app(&e), body.clone()).await;
    assert_eq!(st, StatusCode::OK);
    let c = &v["choices"][0];
    assert_eq!(
        c["message"],
        json!({"role": "assistant", "content": "ok", "reasoning_content": "hmm"})
    );
    assert_eq!(c["finish_reason"], "stop");
    assert_eq!(c["logprobs"]["content"].as_array().unwrap().len(), 2);
    assert_eq!(
        c["logprobs"]["reasoning_content"].as_array().unwrap().len(),
        3
    );
    assert_eq!(c["logprobs"]["reasoning_content"][0]["token"], "h");
    assert_eq!(
        v["usage"],
        json!({"prompt_tokens": 8, "completion_tokens": 6, "total_tokens": 14,
               "prompt_tokens_details": {"cached_tokens": 0},
               "completion_tokens_details": {"reasoning_tokens": 3}})
    );
    // The format's sampling values and stop ids reach the engine (thinking forces temperature 1, top_p 0.95).
    {
        let seen = e.seen.lock().unwrap();
        let p = &seen[0].params;
        assert_eq!((p.temperature, p.top_p), (1.0, 0.95));
        assert_eq!(p.stop_token_ids, FAKE_STOP_IDS.to_vec());
        assert_eq!(*seen[0].prompt.last().unwrap(), THINK_START as u32);
    }

    let e = FakeEngine::new(Script::Text("hmm\u{203a}ok", FinishReason::Stop));
    let mut sbody = body.clone();
    sbody["stream_options"] = json!({"include_usage": true});
    let chunks = chat_chunks(app(&e), sbody).await;
    // role, 3 reasoning, 2 content, finish, usage
    assert_eq!(chunks.len(), 8, "{chunks:?}");
    assert_eq!(
        chunks[1]["choices"][0]["delta"],
        json!({"reasoning_content": "h"})
    );
    assert_eq!(
        chunks[1]["choices"][0]["logprobs"]["reasoning_content"][0]["token"],
        "h"
    );
    assert_eq!(delta_text(&chunks, "reasoning_content"), "hmm");
    assert_eq!(delta_text(&chunks, "content"), "ok");
    assert_eq!(chunks[6]["choices"][0]["finish_reason"], "stop");
    for key in ["content", "reasoning_content"] {
        let full = c["logprobs"][key].as_array().unwrap();
        let streamed: Vec<_> = chunks
            .iter()
            .filter_map(|chunk| chunk["choices"][0]["logprobs"][key].as_array())
            .flatten()
            .collect();
        assert_eq!(streamed, full.iter().collect::<Vec<_>>());
        assert!(
            full.iter()
                .all(|t| t["top_logprobs"].as_array().unwrap().len() == 5)
        );
    }
    assert_eq!(
        chunks[7]["usage"]["completion_tokens_details"]["reasoning_tokens"],
        3
    );

    // Plain chat: no thinking fields.
    let e = FakeEngine::new(Script::Text("ok", FinishReason::Stop));
    let (_, v) = chat_full_body(
        app(&e),
        json!({"messages": [{"role": "user", "content": "q"}], "logprobs": true}),
    )
    .await;
    assert_eq!(
        v["choices"][0]["message"],
        json!({"role": "assistant", "content": "ok"})
    );
    assert!(
        v["choices"][0]["logprobs"]
            .get("reasoning_content")
            .is_none()
    );
    assert!(v["usage"].get("completion_tokens_details").is_none());
}

const TOOL_OUTPUT: &str =
    "I'll check.\u{a7}get_weather|{\"city\":\"Seoul\"}\u{a7}\u{a7}get_time|{}\u{a7}";

#[tokio::test]
async fn tool_calls_full_and_streamed() {
    let body = json!({"messages": [{"role": "user", "content": "Weather in Seoul?"}],
                      "tools": [{"type": "function", "function": {"name": "get_weather"}}]});
    let e = FakeEngine::new(Script::Text(TOOL_OUTPUT, FinishReason::Stop));
    let (st, v) = chat_full_body(app(&e), body.clone()).await;
    assert_eq!(st, StatusCode::OK);
    let c = &v["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls");
    assert_eq!(c["message"]["content"], "I'll check.");
    let calls = c["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 2);
    let id0 = calls[0]["id"].as_str().unwrap();
    assert!(id0.starts_with("call_") && id0.len() > 10, "{id0}");
    assert_ne!(calls[0]["id"], calls[1]["id"]);
    assert_eq!(
        calls[0],
        json!({"id": id0, "type": "function",
               "function": {"name": "get_weather", "arguments": "{\"city\":\"Seoul\"}"}})
    );
    assert_eq!(
        calls[1]["function"],
        json!({"name": "get_time", "arguments": "{}"})
    );

    let e = FakeEngine::new(Script::Text(TOOL_OUTPUT, FinishReason::Stop));
    let chunks = chat_chunks(app(&e), body).await;
    assert_eq!(delta_text(&chunks, "content"), "I'll check.");
    let mut names = vec![];
    let mut args = [String::new(), String::new()];
    for ch in &chunks {
        for tc in ch["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let i = tc["index"].as_u64().unwrap() as usize;
            if tc.get("id").is_some() {
                // The first chunk of a call: id, type, name, empty arguments.
                assert_eq!(tc["type"], "function");
                assert!(tc["id"].as_str().unwrap().starts_with("call_"));
                assert_eq!(tc["function"]["arguments"], "");
                names.push((i, tc["function"]["name"].as_str().unwrap().to_string()));
            } else {
                assert!(tc["function"].get("name").is_none());
                args[i] += tc["function"]["arguments"].as_str().unwrap();
            }
        }
    }
    assert_eq!(
        names,
        vec![(0, "get_weather".to_string()), (1, "get_time".to_string())]
    );
    assert_eq!(args, ["{\"city\":\"Seoul\"}".to_string(), "{}".to_string()]);
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");

    // Only a tool call: content is null.
    let e = FakeEngine::new(Script::Text("\u{a7}f|{}\u{a7}", FinishReason::Stop));
    let (_, v) = chat_full_body(
        app(&e),
        json!({"messages": [{"role": "user", "content": "q"}]}),
    )
    .await;
    assert_eq!(v["choices"][0]["message"]["content"], Value::Null);
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
}

#[tokio::test]
async fn tool_follow_up_reaches_the_format() {
    let messages = json!([
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\":\"Seoul\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\":3}"}]);
    let tools = json!([{"type": "function", "function": {"name": "get_weather"}}]);
    let body = json!({"messages": messages, "tools": tools, "tool_choice": "auto",
                      "max_completion_tokens": 7});
    let e = FakeEngine::new(Script::Text("It is 3C.", FinishReason::Stop));
    let chat = FakeChat::new();
    let (st, v) = chat_full_body(app_with(&e, &chat), body).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(v["choices"][0]["message"]["content"], "It is 3C.");
    let seen = chat.seen.lock().unwrap();
    assert_eq!(seen[0]["messages"], messages);
    assert_eq!(seen[0]["tools"], tools);
    assert_eq!(seen[0]["tool_choice"], "auto");
    // max_completion_tokens is handed over as max_tokens.
    assert_eq!(seen[0]["max_tokens"], 7);
    let req = &e.seen.lock().unwrap()[0];
    let prompt: String = req
        .prompt
        .iter()
        .map(|&t| char::from_u32(t).unwrap())
        .collect();
    assert_eq!(
        prompt,
        "<user>Weather?<assistant>\u{a7}get_weather|{\"city\":\"Seoul\"}\u{a7}<tool:call_1>{\"temp_c\":3}"
    );
    assert_eq!(req.params.max_tokens, 7);
}

#[tokio::test]
async fn format_error_is_400() {
    let e = FakeEngine::new(Script::Text("ok", FinishReason::Stop));
    let body = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]});
    let (st, v) = chat_full_body(app(&e), body).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(
        v["error"],
        json!({"message": "image content is not supported", "type": "invalid_request_error",
               "param": "messages", "code": null})
    );
    assert!(e.seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn context_limit_is_400_before_the_memory_guard() {
    let e = FakeEngine::new(Script::Text("ok", FinishReason::Stop))
        .behind(prompt_ledger(30_000_000_000));
    let app = || {
        router(
            e.clone(),
            Arc::new(FakeCodec),
            FakeChat::new(),
            config(20),
            None,
        )
    };
    // "<user>hello" is 11 tokens: with the default 64 it exceeds the context of 20 (and the guard's 3 tokens).
    let msgs = json!([{"role": "user", "content": "hello"}]);
    for stream in [false, true] {
        let body = json!({"messages": msgs, "stream": stream});
        let (st, v) = chat_full_body(app(), body).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"]["code"], "context_length_exceeded");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(v["error"]["message"].as_str().unwrap().contains("context"));
    }
    // Within the context, the memory guard still refuses it.
    let (st, v) = chat_full_body(app(), json!({"messages": msgs, "max_tokens": 5})).await;
    assert_eq!(st, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(v["error"]["param"], "prompt");
    assert!(e.seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn chat_stop_sequence_cancels() {
    let body = json!({"messages": [{"role": "user", "content": "q"}], "stop": ["END"],
                      "logprobs": true});
    let e = FakeEngine::new(Script::Hang("abENDxyz"));
    let (st, v) = chat_full_body(app(&e), body.clone()).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(v["choices"][0]["message"]["content"], "ab");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(*e.cancelled.lock().unwrap(), vec![1]);
    let lps = v["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(lps.len(), 2);

    let e = FakeEngine::new(Script::Hang("abENDxyz"));
    let chunks = chat_chunks(app(&e), body).await;
    assert_eq!(delta_text(&chunks, "content"), "ab");
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "stop"
    );
    assert_eq!(e.cancelled.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn chat_logprobs_follow_their_text() {
    // "a", [c3] [a9], "b": the split character's tokens are reported once, with the text they complete.
    let e = FakeEngine::new(Script::Tokens(SPLIT));
    let body = json!({"messages": [{"role": "user", "content": "q"}], "logprobs": true});
    let chunks = chat_chunks(app(&e), body).await;
    let (mut text, mut lp_bytes) = (Vec::new(), Vec::new());
    for ch in &chunks {
        let c = &ch["choices"][0];
        text.extend(c["delta"]["content"].as_str().unwrap_or("").bytes());
        for l in c["logprobs"]["content"].as_array().into_iter().flatten() {
            lp_bytes.extend(
                l["bytes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|b| b.as_u64().unwrap() as u8),
            );
        }
        // Never ahead of the text.
        assert!(text.starts_with(&lp_bytes), "{chunks:?}");
    }
    assert_eq!(text, "a\u{e9}b".as_bytes());
    assert_eq!(lp_bytes, text);
}

#[tokio::test]
async fn unknown_model_is_404() {
    let e = FakeEngine::new(Script::Text("ok", FinishReason::Stop));
    let msgs = json!([{"role": "user", "content": "q"}]);
    let (st, v) = chat_full_body(app(&e), json!({"model": "gpt-4o", "messages": msgs})).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_eq!(
        v["error"],
        json!({"message": "The model `gpt-4o` does not exist", "type": "invalid_request_error",
               "param": "model", "code": "model_not_found"})
    );
    assert!(e.seen.lock().unwrap().is_empty());
    for model in ["leo-test", "leo-checkpoint"] {
        let (st, v) = chat_full_body(app(&e), json!({"model": model, "messages": msgs})).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["model"], "leo-test");
    }
}

#[tokio::test]
async fn body_keys_keep_their_written_order() {
    // Bodies are byte-compared against earlier records: keys come in the order written, not sorted.
    let e = FakeEngine::new(Script::Text("ok", FinishReason::Stop));
    let r = app(&e)
        .oneshot(post(
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "q"}]}),
        ))
        .await
        .unwrap();
    let b = to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let s = std::str::from_utf8(&b).unwrap();
    assert!(
        s.starts_with(r#"{"id":"chatcmpl-1","object":"chat.completion","created":"#),
        "{s}"
    );
    assert!(
        s.contains(r#""choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"logprobs":null,"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9,"prompt_tokens_details":{"cached_tokens":0}}}"#),
        "{s}"
    );
}

#[tokio::test]
async fn usage_reports_cached_tokens() {
    // Non-stream, both endpoints.
    for (path, body) in [
        ("/v1/completions", json!({"prompt": "hi"})),
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "u"}]}),
        ),
    ] {
        let e = FakeEngine::cached(Script::Text("ok", FinishReason::Stop), 4096);
        let (st, v) = json_of(app(&e).oneshot(post(path, body)).await.unwrap()).await;
        assert_eq!(st, StatusCode::OK, "{path}");
        assert_eq!(
            v["usage"]["prompt_tokens_details"],
            json!({"cached_tokens": 4096}),
            "{path}"
        );
    }
    // Streamed with include_usage, both endpoints: the trailing usage chunk.
    for (path, mut body) in [
        ("/v1/completions", json!({"prompt": "hi"})),
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "u"}]}),
        ),
    ] {
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": true});
        let e = FakeEngine::cached(Script::Text("ok", FinishReason::Stop), 8192);
        let r = app(&e).oneshot(post(path, body)).await.unwrap();
        let b = to_bytes(r.into_body(), 1 << 20).await.unwrap();
        let frames = sse_data(std::str::from_utf8(&b).unwrap());
        assert_eq!(frames.last().unwrap(), "[DONE]", "{path}");
        let last: Value = serde_json::from_str(&frames[frames.len() - 2]).unwrap();
        assert_eq!(last["choices"], json!([]), "{path}");
        assert_eq!(
            last["usage"]["prompt_tokens_details"]["cached_tokens"], 8192,
            "{path}"
        );
    }
}

// ---- observability: one `requests` row and a `request` span per request.

/// An app whose model name is `model`: tests run in parallel in one process and every request row is captured,
/// so each test names its own model and filters on it.
fn app_named(e: &Arc<FakeEngine>, model: &str) -> Router {
    let mut c = config(1000);
    c.model = model.into();
    router(e.clone(), Arc::new(FakeCodec), FakeChat::new(), c, None)
}

fn request_rows(cap: &leo_obs::rows::Capture, model: &str) -> Vec<Value> {
    cap.take_table("requests")
        .into_iter()
        .filter(|r| r["model"] == model)
        .collect()
}

#[tokio::test]
async fn admission_limit_is_reported_in_models_and_request_rows() {
    let cap = leo_obs::rows::capture();
    let model = "obs-memory-limit";
    for (available, limit, status) in [
        (30_000_000_000, 3, StatusCode::OK),
        (24_000_000_000, 0, StatusCode::PAYLOAD_TOO_LARGE),
    ] {
        let e = FakeEngine::new(Script::Text("ok", FinishReason::Stop))
            .behind(prompt_ledger(available));
        let app = app_named(&e, model);
        let models = app
            .clone()
            .oneshot(HttpRequest::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(
            models.headers()["x-leo-max-prompt-tokens"],
            limit.to_string()
        );
        let (st, body) = json_of(models).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["data"][0]["id"], model);
        assert!(body["data"][0].get("max_prompt_tokens").is_none());

        let response = app
            .clone()
            .oneshot(post("/v1/completions", json!({"prompt": "hi"})))
            .await
            .unwrap();
        let (st, body) = json_of(response).await;
        assert_eq!(st, status);
        if status == StatusCode::PAYLOAD_TOO_LARGE {
            let message = body["error"]["message"].as_str().unwrap();
            assert!(message.contains("retry later if memory frees"));
        }
        let rows = request_rows(&cap, model);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["http_status"], status.as_u16());
        assert_eq!(rows[0]["max_prompt_tokens"], limit);

        let invalid = app
            .oneshot(post(
                "/v1/completions",
                json!({"prompt": "hi", "temperature": 3}),
            ))
            .await
            .unwrap();
        assert_eq!(invalid.status(), StatusCode::BAD_REQUEST);
        let rows = request_rows(&cap, model);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["max_prompt_tokens"], Value::Null);
        let ran = usize::from(status == StatusCode::OK);
        assert_eq!(e.seen.lock().unwrap().len(), ran);
    }
}

#[tokio::test]
async fn a_finished_request_writes_one_row() {
    let cap = leo_obs::rows::capture();
    let model = "obs-finished";
    let e = FakeEngine::cached(Script::Text("hello", FinishReason::Length), 1);
    let body = json!({"prompt": "hi", "max_tokens": 5, "temperature": 0.5});
    let (st, _) = json_of(
        app_named(&e, model)
            .oneshot(post("/v1/completions", body))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let rows = request_rows(&cap, model);
    assert_eq!(rows.len(), 1, "{rows:?}");
    let r = &rows[0];
    assert_eq!(r["endpoint"], "completions");
    assert_eq!(r["http_status"], 200);
    assert_eq!(r["request_id"], "1");
    assert_eq!(r["finish_reason"], "length");
    assert_eq!(
        (
            &r["prompt_tokens"],
            &r["cached_tokens"],
            &r["completion_tokens"]
        ),
        (&json!(2), &json!(1), &json!(5))
    );
    assert_eq!(
        (&r["sampled"], &r["temperature"]),
        (&json!(true), &json!(0.5))
    );
    assert_eq!(
        (&r["stream"], &r["thinking"]),
        (&json!(false), &Value::Null)
    );
    assert_eq!(
        (&r["client_disconnect"], &r["error"]),
        (&json!(false), &json!(""))
    );
    assert!(r["ttft_ms"].as_f64().unwrap() >= 0.0);
    assert!(r["decode_tok_s"].is_null() || r["decode_tok_s"].as_f64().unwrap() > 0.0);
    assert!(r["total_ms"].as_f64().unwrap() >= r["ttft_ms"].as_f64().unwrap());
    assert!(r["encode_ms"].as_f64().unwrap() >= 0.0);
}

#[tokio::test]
async fn a_thinking_chat_stream_writes_one_row() {
    let cap = leo_obs::rows::capture();
    let model = "obs-thinking";
    let e = FakeEngine::new(Script::Text("hmm\u{203a}ok", FinishReason::Stop));
    let body = json!({"messages": [{"role": "user", "content": "q"}],
                      "thinking": {"type": "enabled"}, "stream": true});
    let r = app_named(&e, model)
        .oneshot(post("/v1/chat/completions", body))
        .await
        .unwrap();
    to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let rows = request_rows(&cap, model);
    assert_eq!(rows.len(), 1, "{rows:?}");
    let r = &rows[0];
    assert_eq!(r["endpoint"], "chat_completions");
    assert_eq!((&r["stream"], &r["thinking"]), (&json!(true), &json!(true)));
    assert_eq!(r["reasoning_tokens"], 3);
    assert_eq!(r["finish_reason"], "stop");
    assert_eq!(r["client_disconnect"], false);
}

#[tokio::test]
async fn a_client_disconnect_is_recorded() {
    let cap = leo_obs::rows::capture();
    let model = "obs-disconnect";
    let e = FakeEngine::new(Script::Hang("ab"));
    let r = app_named(&e, model)
        .oneshot(post(
            "/v1/completions",
            json!({"prompt": "hi", "stream": true}),
        ))
        .await
        .unwrap();
    let mut s = r.into_body().into_data_stream();
    s.next().await.unwrap().unwrap();
    assert!(
        request_rows(&cap, model).is_empty(),
        "written before the end"
    );
    drop(s);
    let rows = request_rows(&cap, model);
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["client_disconnect"], true);
    assert_eq!(rows[0]["finish_reason"], "");
    assert!(rows[0]["ttft_ms"].as_f64().is_some());
}

#[tokio::test]
async fn errors_write_a_row_with_their_status() {
    let cap = leo_obs::rows::capture();
    let model = "obs-errors";
    let e = FakeEngine::new(Script::Fail);
    let cases = [
        (
            json!({"prompt": "hi", "temperature": 3}),
            400,
            "invalid_request_error: temperature",
        ),
        (json!({"prompt": "hi"}), 500, "boom"),
    ];
    for (body, status, error) in cases {
        app_named(&e, model)
            .oneshot(post("/v1/completions", body.clone()))
            .await
            .unwrap();
        let rows = request_rows(&cap, model);
        assert_eq!(rows.len(), 1, "{body}: {rows:?}");
        assert_eq!(rows[0]["http_status"], status, "{body}");
        assert_eq!(rows[0]["error"], error, "{body}");
        assert!(rows[0]["total_ms"].as_f64().unwrap() >= 0.0);
    }
    let r = app_named(&e, model)
        .oneshot(post(
            "/v1/chat/completions",
            json!({"model": "nope", "messages": [{"role": "user", "content": "u"}]}),
        ))
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::NOT_FOUND);
    let rows = request_rows(&cap, model);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["http_status"], 404);
    assert_eq!(rows[0]["endpoint"], "chat_completions");
}

type SpanLog = Vec<(&'static str, Option<u64>, Vec<(&'static str, String)>)>;

/// A subscriber that records each span's name, explicit parent id and recorded fields (ids are 1-based
/// indices). Installed as the binary's global default (a scoped one races the other tests' callsite interest).
struct Spans(&'static Mutex<SpanLog>);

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
        let parent = a.parent().map(|p| p.into_u64());
        let mut s = self.0.lock().unwrap();
        s.push((a.metadata().name(), parent, fields));
        tracing::span::Id::from_u64(s.len() as u64)
    }
    fn record(&self, id: &tracing::span::Id, v: &tracing::span::Record<'_>) {
        let mut s = self.0.lock().unwrap();
        v.record(&mut Fields(&mut s[id.into_u64() as usize - 1].2));
    }
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

#[tokio::test]
async fn a_request_has_a_span_with_an_encode_child() {
    static LOG: Mutex<SpanLog> = Mutex::new(vec![]);
    tracing::subscriber::set_global_default(Spans(&LOG)).expect("the only global subscriber");
    let e = FakeEngine::new(Script::Text("ok", FinishReason::Stop));
    let r = app_named(&e, "obs-span")
        .oneshot(post("/v1/completions", json!({"prompt": "hi"})))
        .await
        .unwrap();
    to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let s = LOG.lock().unwrap();
    let requests: Vec<_> = s
        .iter()
        .enumerate()
        .filter(|(_, s)| s.0 == "request" && s.2.contains(&("model", "\"obs-span\"".to_string())))
        .collect();
    assert_eq!(requests.len(), 1, "{s:?}");
    let (i, (_, _, fields)) = requests[0];
    let field = |k: &str| fields.iter().find(|f| f.0 == k).map(|f| f.1.as_str());
    assert_eq!(field("endpoint"), Some("\"completions\""));
    assert_eq!(field("finish_reason"), Some("\"stop\""));
    assert_eq!(field("completion_tokens"), Some("2"));
    assert_eq!(field("http_status"), Some("200"));
    for f in ["request_id", "stream", "prompt_tokens", "cached_tokens"] {
        assert!(field(f).is_some(), "{f}: {fields:?}");
    }
    let id = i as u64 + 1;
    assert!(
        s.iter().any(|s| s.0 == "encode" && s.1 == Some(id)),
        "no encode span under the request: {s:?}"
    );
}
