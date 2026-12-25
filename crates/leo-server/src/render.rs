//! JSON bodies of both endpoints, full and chunked.

use serde_json::{Map, Value, json};

use crate::chat::TokenLogprob;
use crate::generation::{Piece, Usage};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Completion,
    Chat,
}

impl Kind {
    pub fn id_prefix(self, id: u64) -> String {
        match self {
            Kind::Completion => format!("cmpl-{id}"),
            Kind::Chat => format!("chatcmpl-{id}"),
        }
    }
}

pub struct Meta {
    pub kind: Kind,
    pub id: String,
    pub created: u64,
    pub model: String,
    pub logprobs: bool,
    pub top_logprobs: u16,
}

/// A whole response's output, gathered from its pieces.
#[derive(Default)]
pub struct Output {
    pub content: String,
    pub content_logprobs: Vec<TokenLogprob>,
    pub reasoning: String,
    pub reasoning_logprobs: Vec<TokenLogprob>,
    /// id, name, arguments.
    pub tool_calls: Vec<(String, String, String)>,
}

impl Output {
    pub fn add(&mut self, piece: Piece) {
        match piece {
            Piece::Content { text, logprobs } => {
                self.content += &text;
                self.content_logprobs.extend(logprobs);
            }
            Piece::Reasoning { text, logprobs } => {
                self.reasoning += &text;
                self.reasoning_logprobs.extend(logprobs);
            }
            Piece::ToolCall { id, name, .. } => self.tool_calls.push((id, name, String::new())),
            Piece::ToolCallArguments { index, arguments } => {
                if let Some(call) = self.tool_calls.get_mut(index as usize) {
                    call.2 += &arguments;
                }
            }
        }
    }
}

fn usage_json(u: Usage) -> Value {
    let mut v = json!({
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "total_tokens": u.prompt_tokens + u.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": u.cached_tokens},
    });
    if let Some(r) = u.reasoning_tokens {
        v["completion_tokens_details"] = json!({ "reasoning_tokens": r });
    }
    v
}

/// Chat logprob entries (OpenAI shape).
fn chat_entries(lps: &[TokenLogprob], top: u16) -> Vec<Value> {
    lps.iter()
        .map(|l| {
            let mut entry = json!({"token": l.token(), "logprob": l.logprob, "bytes": l.bytes});
            let alternatives = match top {
                0 => vec![],
                1 => vec![entry.clone()],
                _ => l
                    .top
                    .iter()
                    .map(|a| {
                        json!({
                            "token": a.token(), "logprob": a.logprob, "bytes": a.bytes
                        })
                    })
                    .collect(),
            };
            entry["top_logprobs"] = Value::Array(alternatives);
            entry
        })
        .collect()
}

/// Legacy completions include the sampled token even if it was outside the ranked alternatives.
fn legacy_top(l: &TokenLogprob) -> Value {
    if l.top.is_empty() {
        return json!({ l.token(): l.logprob });
    }
    let mut top = Map::new();
    // Token text can be lossy. Keep the highest logprob for each key.
    for a in &l.top {
        top.entry(a.token()).or_insert_with(|| json!(a.logprob));
    }
    top.entry(l.token()).or_insert_with(|| json!(l.logprob));
    Value::Object(top)
}

impl Meta {
    fn envelope(&self, object: &str, choices: Value) -> Value {
        json!({
            "id": self.id, "object": object, "created": self.created,
            "model": self.model, "choices": choices,
        })
    }

    /// Content logprobs: `{"content": [...]}` for chat, the legacy shape for completions.
    fn logprobs_json(&self, lps: &[TokenLogprob], offset: usize) -> Value {
        if !self.logprobs {
            return Value::Null;
        }
        match self.kind {
            Kind::Completion => {
                let mut off = offset;
                let offsets: Vec<usize> = lps
                    .iter()
                    .map(|l| {
                        let o = off;
                        off += l.bytes.len();
                        o
                    })
                    .collect();
                json!({
                    "tokens": lps.iter().map(|l| l.token()).collect::<Vec<_>>(),
                    "token_logprobs": lps.iter().map(|l| l.logprob).collect::<Vec<_>>(),
                    "top_logprobs": lps.iter().map(legacy_top).collect::<Vec<_>>(),
                    "text_offset": offsets, // byte offsets
                })
            }
            Kind::Chat => json!({ "content": chat_entries(lps, self.top_logprobs) }),
        }
    }

    /// A chat stream starts with a role-only delta; completions have no such chunk.
    pub fn first_chunk(&self) -> Option<Value> {
        (self.kind == Kind::Chat).then(|| {
            self.envelope(
                "chat.completion.chunk",
                json!([{"index": 0, "delta": {"role": "assistant", "content": ""},
                        "logprobs": null, "finish_reason": null}]),
            )
        })
    }

    fn chat_chunk(&self, delta: Value, logprobs: Value, finish: Option<&str>) -> Value {
        self.envelope(
            "chat.completion.chunk",
            json!([{"index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": finish}]),
        )
    }

    /// The chunk of one piece; `offset` is the byte offset of a completion's text so far.
    pub fn chunk(&self, piece: &Piece, offset: usize) -> Value {
        match (self.kind, piece) {
            (_, Piece::Content { text, logprobs }) => {
                self.content_chunk(text, logprobs, offset, None)
            }
            (Kind::Chat, Piece::Reasoning { text, logprobs }) => {
                let lp = if self.logprobs {
                    json!({"content": null, "reasoning_content": chat_entries(logprobs, self.top_logprobs)})
                } else {
                    Value::Null
                };
                self.chat_chunk(json!({ "reasoning_content": text }), lp, None)
            }
            (Kind::Chat, Piece::ToolCall { index, id, name }) => self.chat_chunk(
                json!({"tool_calls": [{"index": index, "id": id, "type": "function",
                                       "function": {"name": name, "arguments": ""}}]}),
                Value::Null,
                None,
            ),
            (Kind::Chat, Piece::ToolCallArguments { index, arguments }) => self.chat_chunk(
                json!({"tool_calls": [{"index": index, "function": {"arguments": arguments}}]}),
                Value::Null,
                None,
            ),
            (Kind::Completion, _) => unreachable!("completions produce content only"),
        }
    }

    /// A content chunk; the last one carries the finish reason.
    pub fn content_chunk(
        &self,
        text: &str,
        lps: &[TokenLogprob],
        offset: usize,
        finish: Option<&str>,
    ) -> Value {
        let lp = self.logprobs_json(lps, offset);
        match self.kind {
            Kind::Completion => self.envelope(
                "text_completion",
                json!([{"index": 0, "text": text, "logprobs": lp, "finish_reason": finish}]),
            ),
            Kind::Chat => self.chat_chunk(json!({ "content": text }), lp, finish),
        }
    }

    /// The trailing chunk of `stream_options.include_usage`: no choices.
    pub fn usage_chunk(&self, usage: Usage) -> Value {
        let object = match self.kind {
            Kind::Completion => "text_completion",
            Kind::Chat => "chat.completion.chunk",
        };
        let mut v = self.envelope(object, json!([]));
        v["usage"] = usage_json(usage);
        v
    }

    /// The whole response. Chat adds `reasoning_content` (and its logprobs) in thinking mode, and `tool_calls`
    /// when the output has any (then `content` is null when empty).
    pub fn full(&self, out: &Output, reason: &str, usage: Usage) -> Value {
        let mut lp = self.logprobs_json(&out.content_logprobs, 0);
        let thinking = usage.reasoning_tokens.is_some();
        let mut v = match self.kind {
            Kind::Completion => self.envelope(
                "text_completion",
                json!([{"index": 0, "text": out.content, "logprobs": lp, "finish_reason": reason}]),
            ),
            Kind::Chat => {
                let mut message = json!({"role": "assistant", "content": out.content});
                if thinking {
                    message["reasoning_content"] = json!(out.reasoning);
                    if self.logprobs {
                        lp["reasoning_content"] =
                            json!(chat_entries(&out.reasoning_logprobs, self.top_logprobs));
                    }
                }
                if !out.tool_calls.is_empty() {
                    if out.content.is_empty() {
                        message["content"] = Value::Null;
                    }
                    message["tool_calls"] = out
                        .tool_calls
                        .iter()
                        .map(|(id, name, args)| {
                            json!({"id": id, "type": "function",
                                   "function": {"name": name, "arguments": args}})
                        })
                        .collect();
                }
                self.envelope(
                    "chat.completion",
                    json!([{"index": 0, "message": message, "logprobs": lp, "finish_reason": reason}]),
                )
            }
        };
        v["usage"] = usage_json(usage);
        v
    }
}
