//! Request parsing and validation, and the error type (OpenAI-shaped JSON errors).

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::chat::ChatError;

#[derive(Debug)]
pub struct ApiError {
    pub status: StatusCode,
    pub kind: &'static str,
    pub message: String,
    pub param: Option<String>,
    pub code: Option<&'static str>,
}

impl ApiError {
    pub fn invalid(param: &str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            message: message.into(),
            param: Some(param.into()),
            code: None,
        }
    }

    /// 413: the request is understood but too large for the memory the server may use.
    pub fn too_large(param: &str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            ..Self::invalid(param, message)
        }
    }

    /// 404: a model the server does not serve.
    pub fn model_not_found(model: &str) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            code: Some("model_not_found"),
            ..Self::invalid("model", format!("The model `{model}` does not exist"))
        }
    }

    pub fn server(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            kind: "server_error",
            message: message.into(),
            param: None,
            code: None,
        }
    }

    /// 503: the server cannot serve the request now; the client may retry it.
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            ..Self::server(message)
        }
    }

    pub fn body(&self) -> Value {
        json!({"error": {"message": self.message, "type": self.kind, "param": self.param, "code": self.code}})
    }
}

impl From<ChatError> for ApiError {
    fn from(e: ChatError) -> Self {
        match e {
            ChatError::Invalid { param, message } => Self {
                param,
                ..Self::invalid("", message)
            },
            ChatError::ContextLength { message } => Self {
                code: Some("context_length_exceeded"),
                ..Self::invalid("messages", message)
            },
            ChatError::Internal { message } => Self::server(message),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

/// Fields shared by both endpoints.
#[derive(Deserialize)]
pub struct Common {
    pub max_tokens: Option<i64>,
    pub max_completion_tokens: Option<i64>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub seed: Option<i64>,
    /// Queue priority, as vLLM's: an integer, default 0, lower is served earlier. A negative one also runs ahead of
    /// the other requests (docs/design.md, "Cap and queue").
    pub priority: Option<i64>,
    pub stop: Option<Stop>,
    pub n: Option<i64>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum Prompt {
    Text(String),
    Tokens(Vec<u32>),
    Texts(Vec<String>),
    TokenLists(Vec<Vec<u32>>),
}

#[derive(Deserialize)]
pub struct CompletionRequest {
    pub prompt: Prompt,
    /// Number of logprobs requested; 0 and 1 report the sampled token only.
    pub logprobs: Option<i64>,
    #[serde(flatten)]
    pub common: Common,
}

/// What the server reads of a chat request for its own HTTP behaviour; the chat format reads the whole request
/// (messages, tools, thinking, ...) from the raw JSON.
#[derive(Deserialize)]
pub struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<Value>,
    #[serde(default)]
    pub logprobs: bool,
    pub top_logprobs: Option<i64>,
    #[serde(flatten)]
    pub common: Common,
}

impl Prompt {
    /// The prompt as text or token ids (a single prompt only).
    pub fn single(self) -> Result<Result<String, Vec<u32>>, ApiError> {
        match self {
            Prompt::Text(s) => Ok(Ok(s)),
            Prompt::Tokens(t) => Ok(Err(t)),
            Prompt::Texts(mut v) if v.len() == 1 => Ok(Ok(v.remove(0))),
            Prompt::TokenLists(mut v) if v.len() == 1 => Ok(Err(v.remove(0))),
            _ => Err(ApiError::invalid(
                "prompt",
                "exactly one prompt is supported",
            )),
        }
    }
}

/// Sampling settings after validation.
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: Option<u64>,
    pub max_tokens: u32,
    pub priority: i32,
    pub stops: Vec<String>,
}

impl Common {
    pub fn validate(&self, default_max_tokens: u32) -> Result<Sampling, ApiError> {
        if self.n.is_some_and(|n| n != 1) {
            return Err(ApiError::invalid("n", "only n = 1 is supported"));
        }
        let temperature = self.temperature.unwrap_or(1.0);
        if !(0.0..=2.0).contains(&temperature) {
            return Err(ApiError::invalid(
                "temperature",
                "temperature must be in [0, 2]",
            ));
        }
        let top_p = self.top_p.unwrap_or(1.0);
        if !(top_p > 0.0 && top_p <= 1.0) {
            return Err(ApiError::invalid("top_p", "top_p must be in (0, 1]"));
        }
        let max_tokens = match self.max_completion_tokens.or(self.max_tokens) {
            None => default_max_tokens,
            Some(m) if (1..=i64::from(u32::MAX)).contains(&m) => m as u32,
            Some(_) => {
                return Err(ApiError::invalid("max_tokens", "max_tokens must be >= 1"));
            }
        };
        let priority = match self.priority {
            None => 0,
            Some(p) => i32::try_from(p)
                .map_err(|_| ApiError::invalid("priority", "priority must fit a 32-bit integer"))?,
        };
        let stops = match &self.stop {
            None => vec![],
            Some(Stop::One(s)) => vec![s.clone()],
            Some(Stop::Many(v)) => v.clone(),
        };
        if stops.len() > 4 || stops.iter().any(|s| s.is_empty()) {
            return Err(ApiError::invalid(
                "stop",
                "stop takes up to 4 non-empty strings",
            ));
        }
        Ok(Sampling {
            temperature: temperature as f32,
            top_p: top_p as f32,
            seed: self.seed.map(|s| s as u64),
            max_tokens,
            priority,
            stops,
        })
    }

    pub fn include_usage(&self) -> bool {
        self.stream_options
            .as_ref()
            .is_some_and(|o| o.include_usage)
    }
}
