//! [`DeepseekV41Chat`]: DeepSeek-V4.1's chat format through DeepSeek's official deepseek-recipe crates, the one
//! implementation of leo-server's [`ChatFormat`]. Every deepseek-recipe type stays in this module; rank 0 runs it,
//! and rank 1 only ever sees the token ids and sampling values it produces (and, for images, the projected rows).
//!
//! - **Conversion:** the OpenAI Chat Completions body becomes the recipe's `ConversationRequest`
//!   (`ChatCompletionRequest::convert`): thinking mode and `reasoning_effort`, `tools` / `tool_choice`, `tool`
//!   messages, stop sequences, `response_format`. A request naming neither `thinking` nor a `reasoning_effort` is
//!   plain chat (non-thinking), Leo's default. In thinking mode the recipe forces temperature 1.0 (and `top_p` ≥
//!   0.95); [`Prepared`] carries those final values.
//! - **Rendering:** `DeepseekV41Encoding` with the recipe's `PromptTokenizer` attached. Only the template's own
//!   control tokens are encoded as special tokens; a special-token spelling inside message text is encoded as plain
//!   characters, so user text cannot inject a turn.
//! - **Images:** [`ChatFormat::prepare`] and [`DeepseekV41Chat::render`] refuse image content (a 400). The opt-in
//!   [`DeepseekV41Chat::prepare_multimodal`] accepts it when called by `VisionChat`; see "Images" below.
//! - **`max_tokens`:** `resolve_max_tokens` against the context limit: the recipe's defaults when unset (8192
//!   plain, 65536 thinking, 131072 at effort max), lowered to the context left after the prompt; a request that
//!   cannot fit is a [`ChatError::ContextLength`].
//! - **`response_format`:** rendered into the prompt as the recipe does. The recipe's `OutputConstraint` is NOT
//!   enforced: Leo has no constrained decoding, so the output is not guaranteed to match the format.
//! - **Parsing:** [`Parser`] runs the recipe's `StreamProcessor` over the generated ids: reasoning, content and
//!   tool calls, the request's stop sequences (matched in content only, not in reasoning or tool-call markup), and
//!   `reasoning_tokens`. An output cut short (`finish: length` inside reasoning or a tool call) ends with what was
//!   parsed so far, never an error.
//!
//! # Images (opt-in)
//!
//! [`DeepseekV41Chat::prepare_multimodal`] prepares a request whose system, user and tool messages hold
//! `image_url` parts with inline `data:image/png;base64,…`, `data:image/jpeg;base64,…` or
//! `data:image/webp;base64,…` URLs, for DeepSeek-V4.1-Flash-1214's vision recipe ([`Recipe::FLASH_1214`]). It
//! returns the usual [`Prepared`], whose prompt holds the expanded image spans, and an [`ImageInput`]: the checked
//! [`ImageLayout`] and the encoded image files. Planning needs only each image's header, so the layout and the
//! identities are known without decoding a pixel; pixels are decoded only when the serving side asks for an image's
//! patches ([`ImageInput::patches`]), which it does only on a cache miss.
//!
//! - **Order.** The recipe's converter and renderer decide where every image goes (adjacent user messages merge,
//!   tool results are sorted by their calls' order): the rendered prompt's image sources are the only order used.
//!   Before conversion every `image_url` URL is swapped for a private numbered marker
//!   (`https://leo-image-<n>.invalid/`, an external URL to the recipe, which never reads or resolves it), so the
//!   converter never scans an image payload; the markers come back in prompt order and are mapped to the original
//!   URLs. Every marker must come back exactly once and every source must be a marker, else the request fails
//!   (never a panic): an image part the template would drop (a system message the recipe drops as empty) is
//!   refused, not silently skipped. Text that spells a marker stays text; text that spells the image token is
//!   encoded as plain characters (only the recipe's own placeholders become id 129 264), and the expanded prompt
//!   must hold exactly one placeholder per image.
//! - **Refused before conversion** (400, naming the part, never echoing its payload): an `image_url` that is not a
//!   `data:` URL (`http(s)`, `file:`, anything else), a `file` part (`file_data` or `file_id`), an image in an
//!   assistant message, more images than [`Limits::max_images`]. `detail` is ignored, as the reference does.
//! - **Limits.** One [`RequestBudget`] per request inspects the images in prompt order: count, the URL's form and
//!   media type (PNG, JPEG or WebP only), file bytes, header dimensions and decode working set, and pixels, each
//!   charged before the allocation it would cause. A refusal is a 400. The same image sent twice counts twice
//!   against every limit, but its file is kept once.
//! - **Identity.** Each span's [`ImageSpan::identity`] is [`span_identity`]: SHA-256 over a versioned domain, the
//!   caller's vision model identity (the encoder weights and anything else that changes the projected rows) and the
//!   encoded file's digest ([`EncodedImage::digest`]: the file's bytes, its format and the preprocessing recipe).
//!   Every image row has the same token id, so only the identity tells images apart: it is the vision cache's key,
//!   and the prefix cache's image key is `ImageIdentity { position: span.start, digest: span.identity }`, so a KV
//!   block stored under one vision model is never reused under another. The same file at two positions has one
//!   identity; the same pixels in a re-encoded file are a different identity (a cache miss, never a wrong hit).
//! - **Context.** `max_tokens` is resolved against the expanded prompt; the layout's `ctx_len` is
//!   `prompt.len() - 1` (the prefilled length), and every span ends within it.
//!
//! What the serving side must do with an [`ImageInput`] (none of it is enforced here):
//! - Images may sit anywhere in the prompt, a span may cross a prefill chunk boundary; bound the request's total
//!   rows (the engine's live image budget) instead.
//! - Resolve the layout through the vision cache ([`leo_engine::VisionCache::resolve_layout`]) with a callback that
//!   calls [`ImageInput::patches`] and the encoder: only misses decode and encode, and only successful encodes are
//!   cached. A [`leo_vision::VisionError`] in the callback's error chain (a file that is corrupt past its header)
//!   is the client's fault: answer 400; the failed image is not cached (spans resolved before it may be). Rank 1
//!   holds no vision cache: every row the engine needs goes to it in the image frame.
//! - Keep one vision cache per loaded encoder, and pass that encoder's identity: the identity has no position (rows
//!   are reused at any position).
//! - Bound the decodes in flight across requests: one decode may hold up to `Limits::max_decoded_bytes` (448 MiB by
//!   default) besides the patches; the per-request limits do not bound concurrent requests.
//! - Never run speculative or multi-token-prediction drafts over an image span: unsupported upstream. Assume
//!   nothing about the cache contents before the lookup.

use std::collections::VecDeque;
use std::mem;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};

use anyhow::{Context, Result, anyhow};
use deepseek_recipe::openai::ChatCompletionRequest;
use deepseek_recipe::openai::chat_completion::request::{
    ChatCompletionRequestContent, ChatCompletionRequestContentBlock, ChatCompletionRequestMessage,
};
use deepseek_recipe::request::{
    ConversationRequest, ConversionOptions, ModelVersion, ProtocolRequest,
};
use deepseek_recipe::stream::{
    ChunkGenerator, FinishReason, InferenceChunk, InferenceFinishReason, InferenceTokenLogprob,
    OutputChunk, StreamError, StreamProcessor,
};
use deepseek_recipe_core::messages::InputMessage;
use deepseek_recipe_core::multimodal::ImageSource;
use deepseek_recipe_core::special_tokens::SpecialTokensMap;
use deepseek_recipe_encoding::dsv41::DeepseekV41Encoding;
use deepseek_recipe_encoding::{PromptEncoding, PromptTokenizer, TokenizerEncoder};
use futures::Stream;
use futures::channel::mpsc::{UnboundedSender, unbounded};
use leo_engine::vision::{ImageLayout, ImageSpan};
use leo_server::{
    ChatDelta, ChatError, ChatFinish, ChatFormat, ChatParser, DeltaFuture, EngineFinish, Prepared,
    TokenLogprob,
};
use leo_vision::{
    EncodedImage, GridPlan, Limits, Patches, Recipe, RequestBudget, VisionError,
    expand_placeholders,
};
use serde_json::{Value, json};

use crate::codec::Tokenizer;

/// The model name Leo serves (`/v1/models`), accepted in a request's `model`.
pub const MODEL_ID: &str = "deepseek-v4.1-flash";
/// The checkpoint's name in deepseek-recipe, also accepted in a request's `model`.
pub const CHECKPOINT_NAME: &str = "DeepSeek-V4.1-Flash";

/// The vision preprocessing [`DeepseekV41Chat::prepare_multimodal`] uses.
const RECIPE: Recipe = Recipe::FLASH_1214;
/// The tokenizer's spelling of the image placeholder, id 129 264 (an added token; the recipe's default spelling,
/// `<｜image｜>`, is not in the vocabulary).
const IMAGE_TOKEN: &str = "<｜deepseek_image｜>";
/// An image part's URL is swapped for `MARKER_PREFIX <n> MARKER_SUFFIX` before conversion (see the module doc).
/// `.invalid` is reserved (RFC 2606): the name resolves nowhere, and nothing here resolves it anyway.
const MARKER_PREFIX: &str = "https://leo-image-";
const MARKER_SUFFIX: &str = ".invalid/";

/// DeepSeek-V4.1's chat format (see the module doc).
pub struct DeepseekV41Chat {
    encoding: DeepseekV41Encoding,
    /// The encoding's tokenizer, shared, to encode a prompt rendered once.
    prompt_tokenizer: Arc<PromptTokenizer>,
    tokenizer: Arc<tokenizers::Tokenizer>,
    eos: u32,
    /// [`IMAGE_TOKEN`]'s id in the added vocabulary, if it is there.
    image_token_id: Option<u32>,
}

impl DeepseekV41Chat {
    /// The chat format over the checkpoint's `tokenizer.json`; `eos` is the config's EOS id (the engine's stop id).
    pub fn from_file(path: &Path, eos: u32) -> Result<Self> {
        Ok(Self::new(&Tokenizer::from_file(path)?, eos))
    }

    /// [`Self::from_file`] over a loaded tokenizer.
    pub fn new(tokenizer: &Tokenizer, eos: u32) -> Self {
        let tokenizer = tokenizer.inner.clone();
        let prompt_tokenizer = Arc::new(PromptTokenizer::new(&tokenizer));
        // The id the prompt tokenizer gives the spelling: its added vocabulary's.
        let image_token_id = tokenizer
            .get_added_vocabulary()
            .get_vocab()
            .get(IMAGE_TOKEN)
            .copied();
        let encoding = DeepseekV41Encoding::new().with_tokenizer(prompt_tokenizer.clone());
        Self {
            encoding,
            prompt_tokenizer,
            tokenizer,
            eos,
            image_token_id,
        }
    }

    /// The recipe's conversion options: the served and the checkpoint name are V4.1-Flash, and a request that
    /// asks for neither `thinking` nor a `reasoning_effort` is plain chat.
    fn options() -> ConversionOptions {
        ConversionOptions::new()
            .with_model_versions_by_name([
                (MODEL_ID, ModelVersion::DeepseekV41Flash),
                (CHECKPOINT_NAME, ModelVersion::DeepseekV41Flash),
            ])
            .with_default_thinking_mode(false)
    }

    /// [`Self::options`] with the tokenizer's spelling of the image placeholder.
    fn vision_options() -> ConversionOptions {
        Self::options().with_special_tokens(SpecialTokensMap {
            image: IMAGE_TOKEN.into(),
            ..SpecialTokensMap::default()
        })
    }

    /// Parse a Chat Completions body; a missing `model` is the served name.
    fn request(body: &Value) -> Result<ChatCompletionRequest, ChatError> {
        let mut body = body.clone();
        if let Some(o) = body.as_object_mut() {
            o.entry("model").or_insert_with(|| json!(MODEL_ID));
        }
        serde_json::from_value(body).map_err(|e| invalid(None, e.to_string()))
    }

    /// Convert a Chat Completions body and refuse image content.
    fn convert(body: &Value) -> Result<ConversationRequest, ChatError> {
        Self::convert_text(Self::request(body)?)
    }

    fn convert_text(request: ChatCompletionRequest) -> Result<ConversationRequest, ChatError> {
        let request = request
            .convert(Self::options())
            .map_err(|e| invalid(None, e.to_string()))?;
        let images = request.conversation.messages.iter().any(|m| match m {
            InputMessage::System { image_sources, .. }
            | InputMessage::User { image_sources, .. }
            | InputMessage::Tool { image_sources, .. } => !image_sources.is_empty(),
            _ => false,
        });
        if images {
            return Err(invalid(
                Some("messages"),
                "image content is not supported".into(),
            ));
        }
        Ok(request)
    }

    fn encode(&self, request: &ConversationRequest) -> Result<Vec<u32>, ChatError> {
        self.encoding
            .encode(&request.conversation)
            .map_err(|e| invalid(Some("messages"), e.to_string()))
    }

    /// The rendered prompt text and its token ids for a Chat Completions body (tests and tools).
    pub fn render(&self, body: &Value) -> Result<(String, Vec<u32>)> {
        let request = Self::convert(body).map_err(|e| anyhow!("{e:?}"))?;
        let prompt = self
            .encoding
            .render_conversation(&request.conversation)
            .prompt;
        let ids = self.encode(&request).map_err(|e| anyhow!("{e:?}"))?;
        Ok((prompt, ids))
    }

    /// Token ids of `content` as one user message, plain chat (the bench prompts).
    pub fn user_chat_ids(&self, content: &str) -> Result<Vec<u32>> {
        let body = json!({"messages": [{"role": "user", "content": content}]});
        self.render(&body)
            .map(|(_, ids)| ids)
            .context("rendering a user message")
    }

    /// Whether the tokenizer spells the image placeholder with the vision recipe's id (129 264), which
    /// [`Self::prepare_multimodal`] needs; without it every image request is refused.
    pub fn supports_images(&self) -> bool {
        self.image_token_id == Some(RECIPE.image_token_id)
    }

    /// Prepares a request that may hold images (see the module doc, "Images"): the [`Prepared`] request, whose
    /// prompt holds the expanded image spans, and its images, `None` when it has no image part (then the result
    /// is [`ChatFormat::prepare`]'s). `limits` bound this request's images; the recipe is [`Recipe::FLASH_1214`];
    /// `vision_id` identifies the vision model that projects the rows ([`span_identity`]). Decodes no pixels.
    pub fn prepare_multimodal(
        &self,
        body: &Value,
        context_tokens: u32,
        limits: Limits,
        vision_id: &[u8; 32],
    ) -> Result<(Prepared, Option<ImageInput>), ChatError> {
        let mut request = Self::request(body)?;
        let parts = take_image_parts(&mut request.messages, limits.max_images)?;
        if parts.is_empty() {
            let request = Self::convert_text(request)?;
            let prompt = self.encode(&request)?;
            return Ok((self.prepared(request, prompt, context_tokens)?, None));
        }
        if self.image_token_id != Some(RECIPE.image_token_id) {
            return Err(invalid(
                Some("messages"),
                "image content is not supported by this model's tokenizer".into(),
            ));
        }
        let request = request
            .convert(Self::vision_options())
            .map_err(|e| invalid(None, e.to_string()))?;
        let rendered = self.encoding.render_conversation(&request.conversation);
        let order = marker_order(&rendered.image_sources, &parts)?;

        // Inspect in prompt order through one budget; keep each distinct file once.
        let mut budget = RequestBudget::new(limits);
        let mut images: Vec<EncodedImage> = Vec::new();
        let mut planned = Vec::with_capacity(order.len());
        for k in order {
            let part = &parts[k];
            let image = budget
                .inspect(&part.url, &RECIPE)
                .map_err(|e| invalid(Some(&part.param), e.to_string()))?;
            let file = image.digest().0;
            planned.push((image.plan(), span_identity(vision_id, &file)));
            if !images.iter().any(|i| i.digest().0 == file) {
                images.push(image);
            }
        }
        drop(parts);

        let ids = self
            .prompt_tokenizer
            .encode_ids(&rendered.prompt, &rendered.special_ranges)
            .map_err(|e| invalid(Some("messages"), e))?;
        drop(rendered);
        let plans: Vec<GridPlan> = planned.iter().map(|&(plan, _)| plan).collect();
        let expanded = expand_placeholders(&ids, &plans, &RECIPE).map_err(|e| {
            invalid(
                Some("messages"),
                format!("the prompt's image placeholders do not match its images: {e}"),
            )
        })?;
        drop(ids);
        let mut spans = Vec::with_capacity(planned.len());
        for (span, &(plan, identity)) in expanded.spans.iter().zip(&planned) {
            let start = u32::try_from(span.start)
                .ok()
                .filter(|_| span.plan == plan)
                .ok_or_else(|| invalid(Some("messages"), "inconsistent image span".into()))?;
            spans.push(ImageSpan {
                start,
                rows: plan.n_tokens(),
                identity,
            });
        }
        // The prefilled length: every position but the last, which the first decode step feeds.
        let ctx_len = expanded
            .ids
            .len()
            .checked_sub(1)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| invalid(Some("messages"), "the prompt is too long".into()))?;
        let prepared = self.prepared(request, expanded.ids, context_tokens)?;
        let layout = ImageLayout::new(ctx_len, spans).map_err(|e| {
            invalid(
                Some("messages"),
                format!("the images do not fit the prompt: {e}"),
            )
        })?;
        Ok((
            prepared,
            Some(ImageInput {
                layout,
                images,
                vision_id: *vision_id,
            }),
        ))
    }

    /// The [`Prepared`] request for `prompt`: `max_tokens` against the context, the final sampling values, the
    /// parser.
    fn prepared(
        &self,
        request: ConversationRequest,
        prompt: Vec<u32>,
        context_tokens: u32,
    ) -> Result<Prepared, ChatError> {
        let prompt_tokens = u32::try_from(prompt.len()).unwrap_or(u32::MAX);
        let max_tokens = request
            .resolve_max_tokens(prompt_tokens, context_tokens)
            .map_err(|e| ChatError::ContextLength {
                message: e.to_string(),
            })?;
        let options = &request.inference_options;
        let temperature = options.temperature.unwrap_or(1.0);
        let top_p = options.top_p.unwrap_or(1.0);
        let parser = Parser::new(
            StreamProcessor::new(Deltas::default(), request.parsing_options)
                .with_tokenizer(self.tokenizer.clone()),
        );
        Ok(Prepared {
            prompt,
            stop_token_ids: vec![self.eos],
            max_tokens,
            temperature,
            top_p,
            parser: Box::new(parser),
        })
    }
}

impl ChatFormat for DeepseekV41Chat {
    fn prepare(&self, body: &Value, context_tokens: u32) -> Result<Prepared, ChatError> {
        let request = Self::convert(body)?;
        let prompt = self.encode(&request)?;
        self.prepared(request, prompt, context_tokens)
    }
}

/// The identity of an image span ([`ImageSpan::identity`]): SHA-256 over the length-prefixed domain
/// `leo-image-v1`, the vision model identity `vision_id` and the encoded file's digest `file` (which covers the
/// file's bytes, its format and the preprocessing recipe). A change to the encoder's weights or to its code that
/// changes the rows must change `vision_id`.
pub fn span_identity(vision_id: &[u8; 32], file: &[u8; 32]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for field in [&b"leo-image-v1"[..], vision_id, file] {
        h.update((field.len() as u64).to_le_bytes());
        h.update(field);
    }
    h.finalize().into()
}

/// A request's images, from [`DeepseekV41Chat::prepare_multimodal`]: the checked layout of their spans in the
/// prepared prompt, and each distinct encoded file, not yet decoded.
#[derive(Debug)]
pub struct ImageInput {
    layout: ImageLayout,
    /// One per distinct file, in first-appearance order.
    images: Vec<EncodedImage>,
    vision_id: [u8; 32],
}

impl ImageInput {
    /// The spans in prompt order, at absolute prompt positions; `ctx_len` is `prompt.len() - 1`, and each
    /// identity is [`span_identity`] of the image's file. The prefix cache's image keys are
    /// `ImageIdentity { position: span.start, digest: span.identity }`.
    pub fn layout(&self) -> &ImageLayout {
        &self.layout
    }

    /// The image file bytes this value keeps alive (decoded from base64): each distinct file once, however many
    /// times the request repeats it. The request's limits counted every repeat.
    pub fn encoded_bytes(&self) -> usize {
        self.images.iter().map(EncodedImage::encoded_len).sum()
    }

    /// Decodes the image of `span` and returns its grid and its patches, the encoder's input
    /// (`patches.as_bytes()`, `plan.n_vit_h`, `plan.n_vit_w`). For the miss callback of
    /// [`leo_engine::VisionCache::resolve_layout`]: the image is found by `span.identity` and checked to plan
    /// `span.rows` rows; `span.start` plays no part, since the patches do not depend on the position. Decodes on
    /// every call (nothing is kept). A [`VisionError`] (a file that is corrupt past its checked header) stays in
    /// the error's chain, for `downcast_ref`: a client error. A span of no image here is the caller's error.
    pub fn patches(&self, span: &ImageSpan) -> Result<(GridPlan, Patches)> {
        let image = self
            .images
            .iter()
            .find(|i| span_identity(&self.vision_id, &i.digest().0) == span.identity)
            .ok_or_else(|| {
                anyhow!(
                    "no image of this request has identity {}",
                    hex::encode(span.identity)
                )
            })?;
        let plan = image.plan();
        anyhow::ensure!(
            plan.n_tokens() == span.rows,
            "image {} plans {} rows, the span has {}",
            hex::encode(span.identity),
            plan.n_tokens(),
            span.rows
        );
        let patches = image.patches().map_err(anyhow::Error::new)?;
        Ok((plan, patches))
    }
}

/// An image part taken out of the request before conversion: its URL and where it was.
struct ImagePart {
    url: String,
    param: String,
}

fn marker(n: usize) -> String {
    format!("{MARKER_PREFIX}{n}{MARKER_SUFFIX}")
}

/// The `n` of a URL that is exactly `marker(n)`.
fn marker_index(url: &str) -> Option<usize> {
    let n = url
        .strip_prefix(MARKER_PREFIX)?
        .strip_suffix(MARKER_SUFFIX)?
        .parse()
        .ok()?;
    (marker(n) == url).then_some(n)
}

/// Swaps the URL of every `image_url` part for its marker and returns the parts in request order. Refuses, naming
/// the part and never quoting it: a `file` part, an image in an assistant message, a URL that is not `data:`,
/// more than `max_images` image parts.
fn take_image_parts(
    messages: &mut [ChatCompletionRequestMessage],
    max_images: u32,
) -> Result<Vec<ImagePart>, ChatError> {
    let mut parts = Vec::new();
    for (i, message) in messages.iter_mut().enumerate() {
        let (content, assistant) = match message {
            ChatCompletionRequestMessage::System { content, .. }
            | ChatCompletionRequestMessage::User { content, .. }
            | ChatCompletionRequestMessage::Tool { content, .. } => (Some(content), false),
            ChatCompletionRequestMessage::Assistant { content, .. } => (content.as_mut(), true),
            ChatCompletionRequestMessage::LatestReminder { .. } => (None, false),
        };
        let Some(ChatCompletionRequestContent::List(blocks)) = content else {
            continue;
        };
        for (j, block) in blocks.iter_mut().enumerate() {
            let refuse = |what: &str, message: String| {
                invalid(Some(&format!("messages[{i}].content[{j}]{what}")), message)
            };
            match block {
                ChatCompletionRequestContentBlock::Text { .. } => {}
                ChatCompletionRequestContentBlock::File { .. } => {
                    return Err(refuse(
                        "",
                        "file content parts are not supported; send an image as an image_url part with a data: URL"
                            .into(),
                    ));
                }
                ChatCompletionRequestContentBlock::ImageUrl { .. } if assistant => {
                    return Err(refuse(
                        "",
                        "image content in an assistant message is not supported".into(),
                    ));
                }
                ChatCompletionRequestContentBlock::ImageUrl { image_url } => {
                    let data = image_url
                        .url
                        .get(..5)
                        .is_some_and(|scheme| scheme.eq_ignore_ascii_case("data:"));
                    if !data {
                        return Err(refuse(
                            ".image_url.url",
                            VisionError::UnsupportedSource.to_string(),
                        ));
                    }
                    if parts.len() >= max_images as usize {
                        return Err(refuse(
                            "",
                            VisionError::TooManyImages { limit: max_images }.to_string(),
                        ));
                    }
                    let url = mem::replace(&mut image_url.url, marker(parts.len()));
                    parts.push(ImagePart {
                        url,
                        param: format!("messages[{i}].content[{j}].image_url"),
                    });
                }
            }
        }
    }
    Ok(parts)
}

/// The part index of each rendered image source, in prompt order. Each source must be the marker of one of
/// `parts`, and each part's marker must come back exactly once: a part the template dropped is refused.
fn marker_order(sources: &[ImageSource], parts: &[ImagePart]) -> Result<Vec<usize>, ChatError> {
    let mut seen = vec![false; parts.len()];
    let mut order = Vec::with_capacity(sources.len());
    for source in sources {
        let n = match source {
            ImageSource::Url { url, .. } => marker_index(url),
            _ => None,
        }
        .filter(|&n| n < parts.len() && !mem::replace(&mut seen[n], true))
        .ok_or_else(|| invalid(Some("messages"), "inconsistent image sources".into()))?;
        order.push(n);
    }
    if let Some(n) = seen.iter().position(|&s| !s) {
        return Err(invalid(
            Some(&parts[n].param),
            "the chat template drops this image (its message renders as empty)".into(),
        ));
    }
    Ok(order)
}

fn invalid(param: Option<&str>, message: String) -> ChatError {
    ChatError::Invalid {
        param: param.map(Into::into),
        message,
    }
}

type Item = Result<Result<ChatDelta, String>, StreamError>;

/// The recipe's `StreamProcessor` driven synchronously: `push` and `finish` feed its input channel and poll its
/// output (with a no-op waker) until it waits for more input, buffering the deltas. The processor waits only on
/// its input (the generator, [`Deltas`], is always ready), so after `push` or `finish` returns every delta it
/// produced is buffered: `next_delta` is ready while the buffer holds one or the output has ended, and otherwise
/// pending until the server pushes more (it polls `next_delta` against the engine's events, so nothing needs a
/// wake-up).
struct Parser {
    input: Option<UnboundedSender<InferenceChunk>>,
    output: Pin<Box<dyn Stream<Item = Item> + Send>>,
    buffered: VecDeque<Result<ChatDelta, String>>,
    /// The processor's output ended (after its `Finish`, or an error).
    ended: bool,
}

impl Parser {
    fn new(processor: StreamProcessor<Deltas>) -> Self {
        let (tx, rx) = unbounded();
        Parser {
            input: Some(tx),
            output: Box::pin(processor.into_protocol_stream(rx)),
            buffered: VecDeque::new(),
            ended: false,
        }
    }

    fn send(&mut self, chunk: InferenceChunk) {
        // The processor may have ended already (a stop sequence); later input is moot.
        if let Some(tx) = &self.input
            && tx.unbounded_send(chunk).is_err()
        {
            self.input = None;
        }
        self.drain();
    }

    fn drain(&mut self) {
        let mut cx = TaskContext::from_waker(futures::task::noop_waker_ref());
        while !self.ended {
            match self.output.as_mut().poll_next(&mut cx) {
                Poll::Ready(Some(Ok(delta))) => self.buffered.push_back(delta),
                Poll::Ready(Some(Err(e))) => {
                    self.buffered
                        .push_back(Err(format!("parsing the output: {e}")));
                    self.ended = true;
                }
                Poll::Ready(None) => self.ended = true,
                Poll::Pending => break,
            }
        }
    }
}

impl ChatParser for Parser {
    fn push(&mut self, tokens: &[u32], logprobs: Option<&[f32]>) {
        let logprobs = logprobs.map(|l| {
            l.iter()
                .map(|&logprob| InferenceTokenLogprob {
                    logprob,
                    top_logprobs: Vec::new(),
                })
                .collect()
        });
        self.send(InferenceChunk::Tokens {
            token_ids: tokens.to_vec(),
            logprobs,
        });
    }

    fn push_ranked(&mut self, token: u32, logprob: f32, top: &[(u32, f32)]) {
        self.send(InferenceChunk::Tokens {
            token_ids: vec![token],
            logprobs: Some(vec![InferenceTokenLogprob {
                logprob,
                top_logprobs: top.to_vec(),
            }]),
        });
    }

    fn finish(&mut self, reason: EngineFinish) {
        let finish_reason = match reason {
            EngineFinish::Stop => InferenceFinishReason::Stop,
            EngineFinish::Length => InferenceFinishReason::Length,
        };
        self.send(InferenceChunk::Finish { finish_reason });
        self.input = None;
        self.drain();
    }

    fn next_delta(&mut self) -> DeltaFuture<'_> {
        Box::pin(futures::future::poll_fn(move |_| {
            match self.buffered.pop_front() {
                Some(delta) => Poll::Ready(Some(delta)),
                None if self.ended => Poll::Ready(None),
                None => Poll::Pending,
            }
        }))
    }
}

/// The recipe's output chunks as Leo's [`ChatDelta`]s.
///
/// Logprobs: the recipe attaches one decoded text's logprobs (its tokens') to every piece split from it, including
/// pieces it then hides (a stop sequence, markup). A decoded text's logprobs are reported once, on the delta that
/// completes its text, and only when all of its bytes were emitted as reasoning or content: a token cut by a stop
/// sequence or hidden in markup gets none, and no logprob is reported ahead of (or beyond) the returned text.
#[derive(Default)]
struct Deltas {
    pending: Option<PendingLogprobs>,
}

/// The logprobs of the decoded text being emitted, and how much of it has been.
struct PendingLogprobs {
    logprobs: Arc<[deepseek_recipe::stream::TokenLogprob]>,
    /// The decoded text's length: its tokens' bytes.
    len: usize,
    emitted: usize,
    reported: bool,
}

impl Deltas {
    /// The logprobs to report with `text`, emitted from the decoded text `logprobs` belongs to.
    fn logprobs(
        &mut self,
        logprobs: Option<Arc<[deepseek_recipe::stream::TokenLogprob]>>,
        text: &str,
    ) -> Vec<TokenLogprob> {
        let Some(l) = logprobs else {
            return Vec::new();
        };
        // A new decoded text: the previous one, if not all emitted, was cut and is never reported.
        if !self
            .pending
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(&p.logprobs, &l))
        {
            self.pending = Some(PendingLogprobs {
                len: l.iter().map(|t| t.bytes.len()).sum(),
                logprobs: l,
                emitted: 0,
                reported: false,
            });
        }
        let p = self.pending.as_mut().expect("set above");
        p.emitted += text.len();
        if p.reported || p.emitted != p.len {
            return Vec::new();
        }
        p.reported = true;
        p.logprobs
            .iter()
            .map(|t| TokenLogprob {
                bytes: t.bytes.clone(),
                logprob: t.logprob,
                top: t
                    .top_logprobs
                    .iter()
                    .map(|a| leo_server::TopLogprob {
                        bytes: a.bytes.clone(),
                        logprob: a.logprob,
                    })
                    .collect(),
            })
            .collect()
    }

    fn delta(&mut self, chunk: OutputChunk) -> Option<Result<ChatDelta, String>> {
        Some(Ok(match chunk {
            OutputChunk::Start { .. } | OutputChunk::ToolCallBegin => return None,
            OutputChunk::Content { content, logprobs } => {
                let logprobs = self.logprobs(logprobs, &content);
                if content.is_empty() && logprobs.is_empty() {
                    return None;
                }
                ChatDelta::Content {
                    text: content,
                    logprobs,
                }
            }
            OutputChunk::Reasoning { content, logprobs } => {
                let logprobs = self.logprobs(logprobs, &content);
                if content.is_empty() && logprobs.is_empty() {
                    return None;
                }
                ChatDelta::Reasoning {
                    text: content,
                    logprobs,
                }
            }
            OutputChunk::ToolCallNamed { tool_name } => ChatDelta::ToolCall { name: tool_name },
            OutputChunk::ToolCallArgumentsDelta { arguments } => {
                ChatDelta::ToolCallArguments { arguments }
            }
            OutputChunk::Finish {
                finish_reason,
                completion_usage,
                ..
            } => {
                let reason = match finish_reason {
                    FinishReason::Stop => ChatFinish::Stop,
                    FinishReason::Length => ChatFinish::Length,
                    FinishReason::ToolCalls => ChatFinish::ToolCalls,
                    FinishReason::StopSequence => ChatFinish::StopSequence,
                    // Leo sends no content filter, and always a finish chunk.
                    other => return Some(Err(format!("unexpected finish reason {other:?}"))),
                };
                ChatDelta::Finish {
                    reason,
                    reasoning_tokens: completion_usage
                        .reasoning_tokens
                        .map(|n| u32::try_from(n).unwrap_or(u32::MAX)),
                }
            }
        }))
    }
}

impl ChunkGenerator for Deltas {
    type Chunk = Result<ChatDelta, String>;

    fn generate(&mut self, chunk: OutputChunk) -> impl Future<Output = Vec<Self::Chunk>> + Send {
        let out: Vec<_> = self.delta(chunk).into_iter().collect();
        async move { out }
    }
}

#[cfg(test)]
mod vision_tests {
    use deepseek_recipe_core::multimodal::ImageDetail;

    use super::*;

    fn url(url: &str) -> ImageSource {
        ImageSource::Url {
            url: url.into(),
            detail: ImageDetail::default(),
            path: String::new(),
        }
    }

    fn parts(n: usize) -> Vec<ImagePart> {
        (0..n)
            .map(|i| ImagePart {
                url: String::new(),
                param: format!("part{i}"),
            })
            .collect()
    }

    #[test]
    fn markers_are_exact() {
        assert_eq!(marker(7), "https://leo-image-7.invalid/");
        assert_eq!(marker_index(&marker(0)), Some(0));
        assert_eq!(marker_index(&marker(15)), Some(15));
        for not in [
            "https://leo-image-07.invalid/",
            "https://leo-image-+1.invalid/",
            "https://leo-image-.invalid/",
            "https://leo-image-1.invalid",
            "HTTPS://leo-image-1.invalid/",
            "https://leo-image-1.invalid/x",
            "data:image/png;base64,AAAA",
        ] {
            assert_eq!(marker_index(not), None, "{not}");
        }
    }

    #[test]
    fn marker_order_follows_the_sources_and_fails_closed() {
        let order = marker_order(
            &[url(&marker(2)), url(&marker(0)), url(&marker(1))],
            &parts(3),
        );
        assert_eq!(order, Ok(vec![2, 0, 1]));
        let refused = |sources: &[ImageSource], n: usize| match marker_order(sources, &parts(n)) {
            Err(ChatError::Invalid { param, message }) => (param.unwrap(), message),
            other => panic!("{other:?}"),
        };
        let inconsistent = (
            "messages".to_owned(),
            "inconsistent image sources".to_owned(),
        );
        // A repeated marker, a marker past the parts, a foreign URL, a source of another kind.
        assert_eq!(
            refused(&[url(&marker(0)), url(&marker(0))], 2),
            inconsistent
        );
        assert_eq!(refused(&[url(&marker(1))], 1), inconsistent);
        assert_eq!(
            refused(&[url("https://example.com/a.png")], 1),
            inconsistent
        );
        let data = ImageSource::DataUrl {
            data_url: "data:image/png;base64,AAAA".into(),
            detail: ImageDetail::default(),
            path: String::new(),
        };
        assert_eq!(refused(&[data], 1), inconsistent);
        // A part whose marker never came back (dropped by the template) is named.
        let (param, message) = refused(&[url(&marker(0)), url(&marker(2))], 3);
        assert_eq!(param, "part1");
        assert!(message.contains("drops this image"), "{message}");
    }
}
