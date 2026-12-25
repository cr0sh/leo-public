//! Rank 0's opt-in image admission: [`VisionChat`] wraps [`DeepseekV41Chat`] so `/v1/chat/completions` accepts
//! inline images, and owns the encoder worker that turns them into projected rows.
//!
//! - **Text** goes through [`DeepseekV41Chat`] unchanged ([`ChatFormat::prepare`] delegates).
//! - **Checks before any pixel is decoded:** [`DeepseekV41Chat::prepare_multimodal`] under [`LIMITS`] (count,
//!   media type, file bytes, header dimensions, decode working set), then the expanded prompt against the
//!   scheduler's contract: `ctx_len == prompt.len() - 1`, the last token is text, every covered position is the
//!   image token, and the request's projected rows fit [`MAX_LIVE_IMAGE_BYTES`]. Images may sit anywhere in the
//!   prompt (a follow-up late in a long conversation), and a span may cross a prefill chunk boundary. A refusal is
//!   a 400 ([`ChatError::Invalid`]).
//! - **Optimistic pass:** [`ChatFormat::prepare_vision`] runs no encoder. It returns the full layout with rows only
//!   for the images the cache holds ([`VisionCache::contains`], then [`VisionCache::get`]), and the deferred
//!   encode ([`EncodeImages`]) the server calls only when the engine's KV prefix cache does not cover the spans
//!   sent without rows. A visual prefix the KV cache covers needs no encode, even after this cache evicted it.
//! - **Identity:** the worker derives the vision model identity from the loaded weights (every tensor's name,
//!   dtype, shape and bytes) and [`ENCODER_VERSION`]; every span's identity mixes it in
//!   ([`crate::chat::span_identity`]), so the vision cache and the KV prefix cache never reuse rows or blocks
//!   across vision weights.
//! - **The worker:** one thread, started by [`VisionChat::new`], loads the encoder weights, builds the
//!   [`VisionEncoder`] and owns the [`VisionCache`]. MLX gives each thread its own default GPU stream and evaluates
//!   an unevaluated array only on the thread that built it (leo-mlx's `ops` docs), so every encoder array
//!   is built, evaluated and read on this thread: its work goes to its own Metal queue, never the engine's, and
//!   only host bytes (little-endian BF16 rows) leave it. Jobs run one at a time, so at most one image is decoded and
//!   encoded at once.
//! - **Cache:** a byte budget ([`CACHE_BYTES`] by default) of projected rows, keyed by the span identity; only
//!   misses decode and encode, and only completed encodes are cached.
//! - **Errors:** a [`leo_vision::VisionError`] while decoding (a file corrupt past its header) is the client's
//!   fault, a 400 with the error's own text; a cancelled job, an encoder failure or a stopped worker is
//!   [`ChatError::Internal`] with a generic message (the detail goes to the log, never image content or paths).
//! - **Cancellation:** the server sets `cancelled` when the client goes away. The worker checks it before each
//!   image's decode and before its encode; [`EncodeImages::encode`] returns only once the worker has left the
//!   job, so the caller's permit covers the GPU work.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use half::bf16;
use leo_engine::VisionCache;
use leo_engine::vision::{
    ImageLayout, ImageRequest, ImageSpans, MAX_LIVE_IMAGE_BYTES, ProjectedRows, ROW_BYTES,
};
use leo_server::{ChatError, ChatFormat, EncodeImages, Prepared, PreparedImages, ResolvedImages};
use leo_vision::{Limits, Recipe, VisionError};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::chat::{DeepseekV41Chat, ImageInput};
use crate::vision_encoder::{PATCH_LEN, VisionEncoder};

/// The per-request image limits: leo-vision's defaults, with fewer images and file bytes per request.
pub const LIMITS: Limits = Limits {
    max_encoded_bytes: 20 << 20,
    max_decoded_bytes: 448 << 20,
    max_width: 8192,
    max_height: 8192,
    max_pixels: 24 << 20,
    max_images: 8,
    max_request_encoded_bytes: 32 << 20,
    max_request_pixels: 64 << 20,
};

/// The default heap bytes of projected rows the worker's cache keeps (about 25 of the largest images).
pub const CACHE_BYTES: usize = 256 << 20;

/// The encoder code's part of the vision model identity: change it when the encoder or its preprocessing changes
/// the rows it projects from the same weights and file.
pub const ENCODER_VERSION: &str = "leo-vision-encoder v1";

/// The recipe `prepare_multimodal` plans with: its image token fills every image span.
const RECIPE: Recipe = Recipe::FLASH_1214;

/// How often a waiting request looks at its cancel flag.
const CANCEL_POLL: Duration = Duration::from_millis(20);

/// Encodes one image: its patches (`n_vit_h` x `n_vit_w` grid) into `rows` projected rows. Lives on the worker.
type Encode = Box<dyn FnMut(&[u8], u32, u32, u32) -> Result<ProjectedRows>>;

/// The chat format with images (see the module doc).
pub struct VisionChat {
    chat: DeepseekV41Chat,
    jobs: mpsc::Sender<Job>,
    /// The loaded vision model's identity, mixed into every span identity.
    vision_id: [u8; 32],
}

enum Job {
    /// The rows the cache holds for a layout's spans; never encodes.
    Lookup {
        layout: ImageLayout,
        reply: mpsc::SyncSender<Lookup>,
    },
    /// Every span's rows: from the cache, else decoded and encoded.
    Resolve {
        input: ImageInput,
        cancel: Arc<AtomicBool>,
        reply: mpsc::SyncSender<Outcome>,
    },
}

/// A lookup's answer: the spans the cache held, bound to their rows, and how many distinct images they are.
struct Lookup {
    rows: Result<Option<ImageSpans>>,
    hits: usize,
}

type Outcome = std::result::Result<ResolvedImages, JobError>;

enum JobError {
    /// A client error (a [`VisionError`]), its text.
    Client(String),
    Cancelled,
    Internal,
}

/// The worker's marker in an error chain: the job was cancelled.
#[derive(Debug)]
struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

impl VisionChat {
    /// Starts the worker, which loads the vision weights from `weights_dir` (the HF snapshot), derives the vision
    /// model identity from them and checks the encoder with one tiny encode; returns once it is ready. The worker's
    /// cache keeps at most `cache_bytes` of projected rows (0: none). Errors: a tokenizer without the image token,
    /// weights that fail to load or shape-check, a failed warm-up.
    pub fn new(chat: DeepseekV41Chat, weights_dir: &Path, cache_bytes: usize) -> Result<Self> {
        let dir: PathBuf = weights_dir.to_path_buf();
        Self::spawn(chat, cache_bytes, move || real_encoder(&dir))
    }

    /// [`Self::new`] with the encoder and the vision model identity built by `make` on the worker thread.
    fn spawn(
        chat: DeepseekV41Chat,
        cache_bytes: usize,
        make: impl FnOnce() -> Result<(Encode, [u8; 32])> + Send + 'static,
    ) -> Result<Self> {
        ensure!(
            chat.supports_images(),
            "vision: the tokenizer has no image token {}",
            RECIPE.image_token_id
        );
        let (jobs, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<[u8; 32]>>(1);
        std::thread::Builder::new()
            .name("leo-vision".into())
            .spawn(move || match make() {
                Ok((encode, id)) => {
                    let _ = ready_tx.send(Ok(id));
                    run(encode, VisionCache::new(cache_bytes), rx);
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                }
            })
            .context("vision: starting the encoder thread")?;
        let vision_id = ready_rx
            .recv()
            .context("vision: the encoder thread stopped while starting")??;
        tracing::info!(
            vision_id = hex::encode(vision_id),
            cache_mib = cache_bytes >> 20,
            "vision: ready"
        );
        Ok(VisionChat {
            chat,
            jobs,
            vision_id,
        })
    }
}

/// Loads the weights, derives the vision model identity, builds the encoder and runs one 1x1-patch encode, all on
/// the calling (worker) thread.
fn real_encoder(dir: &Path) -> Result<(Encode, [u8; 32])> {
    let started = Instant::now();
    let weights =
        leo_weights::vision::VisionWeights::load(dir).context("vision: loading weights")?;
    let id = weights_identity(dir, &weights).context("vision: hashing the weights")?;
    let hashed_ms = started.elapsed().as_millis() as u64;
    let encoder = VisionEncoder::new(&weights).context("vision: building the encoder")?;
    drop(weights);
    let mut encode: Encode = Box::new(move |patches, n_vit_h, n_vit_w, rows| {
        let span = encoder.span_rows(patches, n_vit_h, n_vit_w)?;
        let values = span.to_vec::<bf16>()?;
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        ProjectedRows::new(rows, bytes)
    });
    // A 1x1 grid packs into 1 * (1 + 1) + 2 rows; this evaluates every weight once and checks the GPU path.
    encode(&vec![0; PATCH_LEN * 2], 1, 1, 4).context("vision: encoder warm-up")?;
    tracing::info!(
        ms = started.elapsed().as_millis() as u64,
        load_and_hash_ms = hashed_ms,
        "vision: encoder ready"
    );
    Ok((encode, id))
}

/// SHA-256 over [`ENCODER_VERSION`] and every vision tensor (sorted by name): its name, dtype, shape and bytes.
fn weights_identity(dir: &Path, weights: &leo_weights::vision::VisionWeights) -> Result<[u8; 32]> {
    fn field(h: &mut Sha256, bytes: &[u8]) {
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    }
    let mut h = Sha256::new();
    field(&mut h, ENCODER_VERSION.as_bytes());
    let mut buf = Vec::with_capacity(1 << 17);
    for row in leo_weights::vision::inspect(dir)? {
        field(&mut h, row.name.as_bytes());
        field(&mut h, row.dtype.as_bytes());
        let shape: Vec<u8> = row.shape.iter().flat_map(|d| d.to_le_bytes()).collect();
        field(&mut h, &shape);
        let values = weights.get(&row.name)?.to_vec::<bf16>()?;
        h.update(((values.len() * 2) as u64).to_le_bytes());
        for chunk in values.chunks(1 << 16) {
            buf.clear();
            buf.extend(chunk.iter().flat_map(|v| v.to_le_bytes()));
            h.update(&buf);
        }
    }
    Ok(h.finalize().into())
}

/// The worker loop: one job at a time until every sender is gone.
fn run(mut encode: Encode, mut cache: VisionCache, jobs: mpsc::Receiver<Job>) {
    for job in jobs {
        match job {
            Job::Lookup { layout, reply } => {
                let _ = reply.send(lookup(&mut cache, &layout));
            }
            Job::Resolve {
                input,
                cancel,
                reply,
            } => {
                let outcome = resolve(&mut cache, &mut encode, &input, &cancel);
                // The job's files and patches are dropped before the reply, so the next job starts clean.
                drop(input);
                let _ = reply.send(outcome);
            }
        }
    }
}

/// The spans of `layout` whose image the cache holds, bound to its rows (a repeat shares the buffer); never
/// encodes. `hits` counts distinct images.
fn lookup(cache: &mut VisionCache, layout: &ImageLayout) -> Lookup {
    let mut seen: HashMap<([u8; 32], u32), Option<ProjectedRows>> = HashMap::new();
    let mut spans = Vec::new();
    let mut rows = Vec::new();
    for span in layout.spans() {
        let found = seen
            .entry((span.identity, span.rows))
            .or_insert_with(|| {
                if cache.contains(&span.identity) {
                    cache.get(span)
                } else {
                    None
                }
            })
            .clone();
        if let Some(r) = found {
            spans.push(*span);
            rows.push(r);
        }
    }
    let hits = seen.values().filter(|r| r.is_some()).count();
    tracing::info!(
        images = layout.spans().len(),
        hit = hits,
        spans_with_rows = spans.len(),
        "vision: images looked up"
    );
    let rows = if spans.is_empty() {
        Ok(None)
    } else {
        ImageLayout::new(layout.ctx_len(), spans)
            .and_then(|l| ImageSpans::new(l, rows))
            .map(Some)
    };
    Lookup { rows, hits }
}

fn resolve(
    cache: &mut VisionCache,
    encode: &mut Encode,
    input: &ImageInput,
    cancel: &AtomicBool,
) -> Outcome {
    let started = Instant::now();
    let check = || -> Result<()> {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow::Error::new(Cancelled));
        }
        Ok(())
    };
    let resolved = check().and_then(|()| {
        cache.resolve_layout(input.layout().clone(), |span| {
            check()?;
            let (plan, patches) = input.patches(span)?;
            check()?;
            encode(patches.as_bytes(), plan.n_vit_h, plan.n_vit_w, span.rows)
        })
    });
    let stats = cache.stats();
    match resolved {
        Ok(r) => {
            tracing::info!(
                images = r.spans.spans().len(),
                hit = r.cached,
                miss = r.encoded,
                rows = r.spans.layout().total_rows(),
                encode_ms = started.elapsed().as_millis() as u64,
                cache_entries = stats.entries,
                cache_mib = stats.resident_bytes >> 20,
                cache_hits = stats.hits,
                cache_misses = stats.misses,
                cache_evictions = stats.evictions,
                "vision: images resolved"
            );
            Ok(ResolvedImages {
                hits: r.cached as usize,
                misses: r.encoded as usize,
                spans: r.spans,
            })
        }
        Err(e) if e.chain().any(|c| c.is::<Cancelled>()) => {
            tracing::info!(
                ms = started.elapsed().as_millis() as u64,
                "vision: image request cancelled"
            );
            Err(JobError::Cancelled)
        }
        Err(e) => match e.chain().find_map(|c| c.downcast_ref::<VisionError>()) {
            Some(v) => Err(JobError::Client(v.to_string())),
            None => {
                tracing::error!("vision: encoding failed: {e:#}");
                Err(JobError::Internal)
            }
        },
    }
}

fn invalid(message: String) -> ChatError {
    ChatError::Invalid {
        param: Some("messages".into()),
        message,
    }
}

fn internal(message: &str) -> ChatError {
    ChatError::Internal {
        message: message.into(),
    }
}

fn stopped() -> ChatError {
    tracing::error!("vision: the encoder thread has stopped");
    internal("image encoding is unavailable")
}

/// The scheduler's contract on an image prompt, checked before anything is decoded (see the module doc).
fn admit(prompt: &[u32], input: &ImageInput) -> Result<(), ChatError> {
    let layout = input.layout();
    let ctx_len = layout.ctx_len();
    if prompt.len() != ctx_len as usize + 1 {
        tracing::error!(
            prompt = prompt.len(),
            ctx_len,
            "vision: image layout does not match its prompt"
        );
        return Err(internal("the image layout does not match its prompt"));
    }
    let covered = layout.spans().iter().all(|s| {
        prompt[s.start as usize..(s.start + s.rows) as usize]
            .iter()
            .all(|&t| t == RECIPE.image_token_id)
    });
    let image_tokens = prompt
        .iter()
        .filter(|&&t| t == RECIPE.image_token_id)
        .count() as u64;
    if !covered || image_tokens != layout.total_rows() {
        tracing::error!("vision: image tokens do not match the layout");
        return Err(internal("the image layout does not match its prompt"));
    }
    if prompt.last() == Some(&RECIPE.image_token_id) {
        return Err(invalid(
            "the prompt must end with text after its images".into(),
        ));
    }
    if layout.payload_bytes() > MAX_LIVE_IMAGE_BYTES {
        return Err(invalid(format!(
            "the images project to {} rows, over the {} rows one request may hold",
            layout.total_rows(),
            MAX_LIVE_IMAGE_BYTES / ROW_BYTES as u64
        )));
    }
    Ok(())
}

/// The deferred encode of one request's images: its files and the worker.
struct Deferred {
    input: ImageInput,
    jobs: mpsc::Sender<Job>,
}

impl EncodeImages for Deferred {
    fn encode(self: Box<Self>, cancelled: &AtomicBool) -> Result<ResolvedImages, ChatError> {
        if cancelled.load(Ordering::Relaxed) {
            return Err(internal("request cancelled"));
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let (reply, outcome) = mpsc::sync_channel(1);
        let job = Job::Resolve {
            input: self.input,
            cancel: cancel.clone(),
            reply,
        };
        if self.jobs.send(job).is_err() {
            return Err(stopped());
        }
        // Wait for the worker to finish the job, passing a cancellation on: it stops at the next image.
        let outcome = loop {
            match outcome.recv_timeout(CANCEL_POLL) {
                Ok(o) => break o,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if cancelled.load(Ordering::Relaxed) {
                        cancel.store(true, Ordering::Relaxed);
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(stopped()),
            }
        };
        match outcome {
            Ok(images) => Ok(images),
            Err(JobError::Client(message)) => Err(invalid(message)),
            Err(JobError::Cancelled) => Err(internal("request cancelled")),
            Err(JobError::Internal) => Err(internal("image encoding failed")),
        }
    }
}

impl ChatFormat for VisionChat {
    fn prepare(&self, request: &Value, context_tokens: u32) -> Result<Prepared, ChatError> {
        self.chat.prepare(request, context_tokens)
    }

    fn vision_enabled(&self) -> bool {
        true
    }

    fn prepare_vision(
        &self,
        request: &Value,
        context_tokens: u32,
        cancelled: &AtomicBool,
    ) -> Result<(Prepared, Option<PreparedImages>), ChatError> {
        let (prepared, input) =
            self.chat
                .prepare_multimodal(request, context_tokens, LIMITS, &self.vision_id)?;
        let Some(input) = input else {
            return Ok((prepared, None));
        };
        admit(&prepared.prompt, &input)?;
        if cancelled.load(Ordering::Relaxed) {
            return Err(internal("request cancelled"));
        }
        let (reply, answer) = mpsc::sync_channel(1);
        let job = Job::Lookup {
            layout: input.layout().clone(),
            reply,
        };
        if self.jobs.send(job).is_err() {
            return Err(stopped());
        }
        let Lookup { rows, hits } = answer.recv().map_err(|_| stopped())?;
        let request = rows
            .and_then(|rows| ImageRequest::new(input.layout().clone(), rows))
            .map_err(|e| {
                tracing::error!("vision: binding cached rows failed: {e:#}");
                internal("image preparation failed")
            })?;
        let complete = request
            .rows()
            .is_some_and(|r| r.spans().len() == request.layout().spans().len());
        let encoder = (!complete).then(|| {
            Box::new(Deferred {
                input,
                jobs: self.jobs.clone(),
            }) as Box<dyn EncodeImages>
        });
        Ok((
            prepared,
            Some(PreparedImages {
                request,
                hits,
                encoder,
            }),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Mutex, OnceLock};

    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use serde_json::json;

    use super::*;

    /// The chat format over the metadata dir's tokenizer (as in tests/chat.rs; a missing file fails).
    fn chat() -> DeepseekV41Chat {
        let path = std::env::var_os("LEO_TOKENIZER_JSON")
            .map(PathBuf::from)
            .unwrap_or_else(|| leo_paths::model_meta().join("tokenizer.json"));
        DeepseekV41Chat::from_file(&path, 1).unwrap()
    }

    /// Each test loads its own chat format (the worker takes it by value); this lock keeps the loads from running
    /// all at once.
    fn load_lock() -> &'static Mutex<()> {
        static L: OnceLock<Mutex<()>> = OnceLock::new();
        L.get_or_init(|| Mutex::new(()))
    }

    fn png_url(w: u32, h: u32, seed: u8) -> String {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, w, h);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        let pixels: Vec<u8> = (0..w * h * 3)
            .map(|i| (i % 251) as u8 ^ seed.wrapping_mul(37))
            .collect();
        writer.write_image_data(&pixels).unwrap();
        writer.finish().unwrap();
        data_url(&out)
    }

    fn data_url(file: &[u8]) -> String {
        format!("data:image/png;base64,{}", STANDARD.encode(file))
    }

    /// A request of `parts` (image URLs, or text when not a `data:` URL) in one user message.
    fn body(parts: &[&str]) -> Value {
        let content: Vec<Value> = parts
            .iter()
            .map(|p| {
                if p.starts_with("data:") {
                    json!({"type": "image_url", "image_url": {"url": p}})
                } else {
                    json!({"type": "text", "text": p})
                }
            })
            .collect();
        json!({"messages": [{"role": "user", "content": content}]})
    }

    /// The first call's "started" signal and its go-ahead.
    type Gate = (mpsc::SyncSender<()>, Arc<Mutex<mpsc::Receiver<()>>>);
    /// What the fake encoder does on a call.
    #[derive(Clone)]
    struct Fake {
        calls: Arc<AtomicUsize>,
        /// Fail every call with an internal (non-client) error.
        fail: Arc<AtomicBool>,
        /// Tells the test that the first call started, then waits for its go-ahead.
        gate: Option<Gate>,
        /// The vision model identity the fake reports.
        id: [u8; 32],
    }

    impl Fake {
        fn new() -> Self {
            Fake {
                calls: Arc::new(AtomicUsize::new(0)),
                fail: Arc::new(AtomicBool::new(false)),
                gate: None,
                id: [5; 32],
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }

        fn encoder(self) -> Encode {
            Box::new(move |patches, h, w, rows| {
                let call = self.calls.fetch_add(1, Ordering::SeqCst);
                assert_eq!(patches.len(), (h * w) as usize * PATCH_LEN * 2);
                if call == 0
                    && let Some((started, go)) = &self.gate
                {
                    started.send(()).unwrap();
                    go.lock().unwrap().recv().unwrap();
                }
                ensure!(!self.fail.load(Ordering::SeqCst), "fake encoder failure");
                ProjectedRows::new(rows, vec![h as u8; rows as usize * ROW_BYTES])
            })
        }
    }

    fn vision(fake: &Fake, cache_bytes: usize) -> VisionChat {
        let chat = {
            let _l = load_lock().lock().unwrap();
            chat()
        };
        let fake = fake.clone();
        VisionChat::spawn(chat, cache_bytes, move || {
            let id = fake.id;
            Ok((fake.encoder(), id))
        })
        .unwrap()
    }

    fn prepare(v: &VisionChat, b: &Value) -> Result<(Prepared, Option<PreparedImages>), ChatError> {
        v.prepare_vision(b, 1 << 20, &AtomicBool::new(false))
    }

    /// The optimistic pass of `b`: its prompt and images.
    fn optimistic(v: &VisionChat, b: &Value) -> (Vec<u32>, PreparedImages) {
        let (p, images) = prepare(v, b).unwrap();
        (p.prompt, images.unwrap())
    }

    /// The engine asked for the rows: the deferred encode.
    fn encode(images: PreparedImages) -> Result<ResolvedImages, ChatError> {
        images
            .encoder
            .expect("an encoder for missing rows")
            .encode(&AtomicBool::new(false))
    }

    fn rows_sent(images: &PreparedImages) -> usize {
        images.request.rows().map_or(0, |r| r.spans().len())
    }

    fn counts(r: &ResolvedImages) -> (usize, usize) {
        (r.hits, r.misses)
    }

    /// Text requests are the plain chat format's, with no images.
    #[test]
    fn text_is_unchanged() {
        let v = vision(&Fake::new(), CACHE_BYTES);
        let b = body(&["hello"]);
        let (p, images) = prepare(&v, &b).unwrap();
        assert!(images.is_none());
        assert_eq!(p.prompt, chat().prepare(&b, 1 << 20).unwrap().prompt);
        assert_eq!(v.prepare(&b, 1 << 20).unwrap().prompt, p.prompt);
        assert!(v.vision_enabled());
    }

    /// The optimistic pass never encodes: a cold image goes without rows; the deferred encode encodes the miss; a
    /// repeat then carries its cached rows and needs no encoder. A file twice in one request is looked up and
    /// encoded once.
    #[test]
    fn optimistic_pass_sends_cached_rows_only() {
        let fake = Fake::new();
        let v = vision(&fake, CACHE_BYTES);
        let (red, blue) = (png_url(64, 48, 1), png_url(64, 48, 2));
        let (prompt, images) = optimistic(&v, &body(&[&red, "what colour?"]));
        assert_eq!(images.request.layout().ctx_len() as usize, prompt.len() - 1);
        assert_eq!((images.hits, rows_sent(&images)), (0, 0));
        assert_eq!(fake.calls(), 0);
        let resolved = encode(images).unwrap();
        assert_eq!(counts(&resolved), (0, 1));
        assert_eq!(fake.calls(), 1);

        let (_, images) = optimistic(&v, &body(&[&red, "again?"]));
        assert_eq!((images.hits, rows_sent(&images)), (1, 1));
        assert!(images.encoder.is_none());

        let (_, images) = optimistic(&v, &body(&[&red, &blue, "and", &red, "?"]));
        assert_eq!(images.request.layout().spans().len(), 3);
        // Both red spans carry the cached rows; blue has none.
        assert_eq!((images.hits, rows_sent(&images)), (1, 2));
        assert_eq!(fake.calls(), 1);
        let resolved = encode(images).unwrap();
        assert_eq!(counts(&resolved), (1, 1));
        assert_eq!(resolved.spans.rows().len(), 3);
        assert_eq!(fake.calls(), 2);
    }

    /// With a zero-byte cache nothing is ever cached: a request the engine accepts without rows (its KV prefix
    /// cache covers the image) runs no encoder; only a deferred encode does.
    #[test]
    fn evicted_images_need_no_encode_when_the_engine_accepts() {
        let fake = Fake::new();
        let v = vision(&fake, 0);
        let red = png_url(64, 48, 1);
        let (_, images) = optimistic(&v, &body(&[&red, "?"]));
        assert_eq!(counts(&encode(images).unwrap()), (0, 1));
        for _ in 0..3 {
            let (_, images) = optimistic(&v, &body(&[&red, "follow-up?"]));
            assert_eq!((images.hits, rows_sent(&images)), (0, 0));
            assert!(images.encoder.is_some());
        }
        assert_eq!(fake.calls(), 1);
    }

    /// The span identity covers the vision model: the same file under another model is another identity (and so
    /// another prefix-cache key); under the same model it is stable.
    #[test]
    fn identities_cover_the_vision_model() {
        let red = png_url(64, 48, 1);
        let b = body(&[&red, "?"]);
        let a = vision(&Fake::new(), CACHE_BYTES);
        let mut other = Fake::new();
        other.id = [6; 32];
        let o = vision(&other, CACHE_BYTES);
        let id = |v: &VisionChat| optimistic(v, &b).1.request.layout().spans()[0].identity;
        assert_eq!(id(&a), id(&a));
        assert_ne!(id(&a), id(&o));
        assert_ne!(
            crate::chat::span_identity(&[5; 32], &[1; 32]),
            crate::chat::span_identity(&[6; 32], &[1; 32])
        );
    }

    /// The token count of the prompt prefix before the first image when `n` filler words precede it.
    fn filler(n: usize) -> String {
        "lorem ".repeat(n)
    }

    /// Images are accepted anywhere: after the first 4096 prompt tokens and across a 4096-token boundary, each laid
    /// out over image tokens, encoded and bound to rows.
    #[test]
    fn images_are_accepted_past_and_across_a_chunk_boundary() {
        let fake = Fake::new();
        let v = vision(&fake, CACHE_BYTES);
        let url = png_url(64, 48, 1);
        let start = |n: usize| {
            let (_, images) = optimistic(&v, &body(&[&filler(n), &url, "?"]));
            images.request.layout().spans()[0]
        };
        let (a, b) = (start(100), start(200));
        let per_word = (b.start - a.start) as f64 / 100.0;
        assert!(per_word > 0.0);
        let at = |target: u32| 100 + ((target as f64 - a.start as f64) / per_word).round() as usize;
        // Late: wholly past 4096. Crossing: start a few rows before 4096 so the span covers the boundary.
        let late = at(5000);
        let mut crossing = at(4096 - a.rows / 2);
        while start(crossing).start + start(crossing).rows <= 4096 {
            crossing += 1;
        }
        while start(crossing).start >= 4096 {
            crossing -= 1;
        }
        for n in [late, crossing] {
            let b = body(&[&filler(n), &url, "what is it?"]);
            let (prompt, images) = optimistic(&v, &b);
            let span = images.request.layout().spans()[0];
            if n == late {
                assert!(span.start > 4096, "{span:?}");
            } else {
                assert!(
                    span.start < 4096 && span.start + span.rows > 4096,
                    "{span:?}"
                );
            }
            let range = span.start as usize..(span.start + span.rows) as usize;
            assert!(
                prompt[range.clone()]
                    .iter()
                    .all(|&t| t == RECIPE.image_token_id)
            );
            assert_ne!(prompt[range.start - 1], RECIPE.image_token_id);
            assert_ne!(prompt[range.end], RECIPE.image_token_id);
            let resolved = match images.encoder {
                Some(_) => encode(images).unwrap(),
                None => {
                    let rows = images.request.rows().unwrap().clone();
                    ResolvedImages {
                        spans: rows,
                        hits: 1,
                        misses: 0,
                    }
                }
            };
            assert_eq!(resolved.spans.spans(), &[span]);
            assert_eq!(resolved.spans.rows()[0].rows(), span.rows);
        }
        assert_eq!(fake.calls(), 1);
    }

    /// A file corrupt past its header passes the optimistic pass (nothing is decoded), then is a 400 with
    /// leo-vision's text when it must be encoded; it never reaches the encoder and is not cached; the worker
    /// serves the next request.
    #[test]
    fn corrupt_files_are_client_errors() {
        let fake = Fake::new();
        let v = vision(&fake, CACHE_BYTES);
        let mut file = STANDARD
            .decode(png_url(64, 48, 1).trim_start_matches("data:image/png;base64,"))
            .unwrap();
        let idat = file.windows(4).position(|w| w == b"IDAT").unwrap();
        let end = file.len() - 12; // before IEND
        for b in &mut file[idat + 4..end - 4] {
            *b = 0x5a;
        }
        let url = data_url(&file);
        for _ in 0..2 {
            let (_, images) = optimistic(&v, &body(&[&url, "?"]));
            match encode(images) {
                Err(ChatError::Invalid { param, message }) => {
                    assert_eq!(param.as_deref(), Some("messages"));
                    assert!(!message.contains("base64"), "{message}");
                }
                other => panic!("{:?}", other.err()),
            }
        }
        assert_eq!(fake.calls(), 0);
        let (_, images) = optimistic(&v, &body(&[&png_url(64, 48, 3), "?"]));
        assert_eq!(counts(&encode(images).unwrap()), (0, 1));
    }

    /// An encoder failure is internal, caches nothing, and leaves the worker serving.
    #[test]
    fn encoder_failures_are_internal_and_not_cached() {
        let fake = Fake::new();
        let v = vision(&fake, CACHE_BYTES);
        let url = png_url(64, 48, 1);
        fake.fail.store(true, Ordering::SeqCst);
        match encode(optimistic(&v, &body(&[&url, "?"])).1) {
            Err(ChatError::Internal { message }) => assert_eq!(message, "image encoding failed"),
            other => panic!("{:?}", other.err()),
        }
        fake.fail.store(false, Ordering::SeqCst);
        let (_, images) = optimistic(&v, &body(&[&url, "?"]));
        assert_eq!(rows_sent(&images), 0);
        assert_eq!(counts(&encode(images).unwrap()), (0, 1));
        assert_eq!(fake.calls(), 2);
    }

    /// A cancellation during the first image of a deferred encode stops the job before the second; the call
    /// returns only once the worker is free; the finished image is cached, the other is not.
    #[test]
    fn cancellation_stops_between_images() {
        let (started_tx, started) = mpsc::sync_channel(1);
        let (go, go_rx) = mpsc::sync_channel(1);
        let mut fake = Fake::new();
        fake.gate = Some((started_tx, Arc::new(Mutex::new(go_rx))));
        let v = Arc::new(vision(&fake, CACHE_BYTES));
        let (a, b) = (png_url(64, 48, 1), png_url(64, 48, 2));
        let cancelled = Arc::new(AtomicBool::new(false));
        let (_, images) = optimistic(&v, &body(&[&a, &b, "?"]));
        let request = {
            let cancelled = cancelled.clone();
            let encoder = images.encoder.unwrap();
            std::thread::spawn(move || encoder.encode(&cancelled).map(|_| ()))
        };
        started.recv().unwrap();
        cancelled.store(true, Ordering::SeqCst);
        // Let the cancel flag reach the worker before the encode returns.
        std::thread::sleep(CANCEL_POLL * 5);
        go.send(()).unwrap();
        match request.join().unwrap() {
            Err(ChatError::Internal { message }) => assert_eq!(message, "request cancelled"),
            other => panic!("{other:?}"),
        }
        assert_eq!(fake.calls(), 1);

        let (_, images) = optimistic(&v, &body(&[&a, "?"]));
        assert_eq!((images.hits, rows_sent(&images)), (1, 1));
        let (_, images) = optimistic(&v, &body(&[&b, "?"]));
        assert_eq!(counts(&encode(images).unwrap()), (0, 1));
        assert_eq!(fake.calls(), 2);
    }

    /// A request already cancelled never reaches the worker.
    #[test]
    fn cancelled_requests_are_not_started() {
        let fake = Fake::new();
        let v = vision(&fake, CACHE_BYTES);
        let r = v.prepare_vision(
            &body(&[&png_url(64, 48, 1), "?"]),
            1 << 20,
            &AtomicBool::new(true),
        );
        assert!(matches!(r, Err(ChatError::Internal { .. })));
        let (_, images) = optimistic(&v, &body(&[&png_url(64, 48, 1), "?"]));
        let r = images.encoder.unwrap().encode(&AtomicBool::new(true));
        assert!(matches!(r, Err(ChatError::Internal { .. })));
        assert_eq!(fake.calls(), 0);
    }

    /// A worker that cannot start fails `new`.
    #[test]
    fn start_failures_fail_new() {
        let chat = {
            let _l = load_lock().lock().unwrap();
            chat()
        };
        let e = VisionChat::spawn(chat, CACHE_BYTES, || Err(anyhow::anyhow!("no weights")))
            .err()
            .unwrap();
        assert!(format!("{e:#}").contains("no weights"));
    }
}
