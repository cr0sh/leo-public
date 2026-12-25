//! Image requests on the server side: the optimistic submit and its one retry.
//!
//! The chat format's optimistic pass ([`crate::ChatFormat::prepare_vision`]) runs no encoder: it sends the full
//! layout with rows only for the images its vision cache holds. The engine takes the other spans from its KV prefix
//! cache when the hit covers them; otherwise the submission's first and only event is
//! [`leo_engine::vision::ROWS_NEEDED`]. Then, before any output (a JSON response, or an SSE stream's role chunk;
//! SSE headers and keep-alives go out at once), the server encodes the request's images ([`crate::EncodeImages`])
//! and resubmits the same request (same id) once with every span's rows; with all rows every hit is usable, so a
//! second `ROWS_NEEDED` is a retryable 503 (JSON), or the stream's only event, an error. [`Counts`] are the
//! request's image counters, in its log line and, for JSON, its response headers.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::Poll;

use axum::http::{HeaderMap, HeaderValue};
use leo_engine::vision::ImageRequest;
use leo_engine::{CheckedSubmit, Engine, Event, Request, Submission};
use leo_obs::request::Ctx;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::api::ApiError;
use crate::chat::{EncodeImages, ResolvedImages};

/// Sets the flag when dropped: a blocking preparation or encode whose caller went away stops at its next check.
pub(crate) struct CancelPreparation(pub Arc<AtomicBool>);

impl Drop for CancelPreparation {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Cancels request `id` on the engine when dropped while armed.
struct CancelOnDrop {
    engine: Arc<dyn Engine>,
    id: u64,
    armed: bool,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.engine.cancel(self.id);
        }
    }
}

/// One image request's counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Image spans in the prompt.
    pub images: usize,
    /// Distinct images whose rows came from the vision cache for the accepted submission.
    pub hits: usize,
    /// Distinct images encoded for this request.
    pub encoded: usize,
    /// Spans the accepted submission sent without rows: the engine took them from its KV prefix cache.
    pub kv_only: usize,
    /// Resubmissions after `ROWS_NEEDED` (0 or 1).
    pub retries: usize,
}

impl Counts {
    /// The response headers: `x-leo-vision-hits` and `x-leo-vision-misses` (encoded), and the others by name.
    pub fn headers(&self, headers: &mut HeaderMap) {
        for (name, value) in [
            ("x-leo-vision-images", self.images),
            ("x-leo-vision-hits", self.hits),
            ("x-leo-vision-misses", self.encoded),
            ("x-leo-vision-kv-only", self.kv_only),
            ("x-leo-vision-retries", self.retries),
        ] {
            headers.insert(name, HeaderValue::from(value));
        }
    }
}

/// `submit` (an image submission), with the preparation slot held only until its first poll has taken the images under the
/// engine's budget: the engine may let the request wait for memory, and others must be able to prepare theirs meanwhile.
pub(crate) async fn submitted(
    mut submit: CheckedSubmit<'_>,
    permit: OwnedSemaphorePermit,
) -> Submission {
    let first = futures::poll!(&mut submit);
    drop(permit);
    match first {
        Poll::Ready(submission) => submission,
        Poll::Pending => submit.await,
    }
}

/// What a resubmission needs.
pub(crate) struct Retry {
    pub engine: Arc<dyn Engine>,
    pub request: Request,
    pub ctx: Ctx,
    pub encoder: Box<dyn EncodeImages>,
    /// The preparation slot, taken again for the encode and held until the engine has the resubmission.
    pub prepare: Arc<Semaphore>,
    /// One of the slots that bound how many requests keep their image files for a retry.
    pub _held: OwnedSemaphorePermit,
}

/// An image request until its first event is known.
pub(crate) struct Pending {
    /// `None` when the first submission already held every row.
    pub retry: Option<Retry>,
    pub counts: Counts,
}

impl Retry {
    /// Encodes every image (waiting for the preparation slot) and resubmits with all rows. A refusal is a 413; a
    /// failed encode is the chat format's error (a corrupt image is a 400). The second submission's events.
    pub async fn run(self, counts: &mut Counts) -> Result<UnboundedReceiver<Event>, ApiError> {
        let Retry {
            engine,
            request,
            ctx,
            encoder,
            prepare,
            _held,
        } = self;
        let permit = prepare
            .acquire_owned()
            .await
            .expect("the preparation gate stays open");
        let cancel = CancelPreparation(Arc::new(AtomicBool::new(false)));
        let flag = cancel.0.clone();
        // The permit stays with the worker until it exits, also when this future is dropped.
        let (result, permit) = tokio::task::spawn_blocking(move || (encoder.encode(&flag), permit))
            .await
            .map_err(|e| {
                tracing::warn!(panic = e.is_panic(), "vision encode worker failed");
                ApiError::server("vision encode worker failed")
            })?;
        drop(cancel);
        let ResolvedImages {
            spans,
            hits,
            misses,
        } = result?;
        *counts = Counts {
            hits,
            encoded: misses,
            kv_only: 0,
            retries: counts.retries + 1,
            ..*counts
        };
        drop(_held);
        // Dropped while the resubmission is pending (the client went away), the engine may already hold the
        // request: cancel it. Disarmed once the caller owns the new stream (whose own drop cancels).
        let mut guard = CancelOnDrop {
            engine: engine.clone(),
            id: request.id,
            armed: true,
        };
        let submit = engine.submit_image_checked(request, ImageRequest::full(spans), ctx);
        let submission = submitted(submit, permit).await;
        guard.armed = false;
        submission.events.map_err(crate::refused)
    }
}

/// Whether `ev` asks for the rows (`None`, a closed stream, does not).
pub(crate) fn rows_needed(ev: &Option<Event>) -> bool {
    ev.as_ref().is_some_and(leo_engine::vision::is_rows_needed)
}

/// The 503 of a `ROWS_NEEDED` that a retry cannot fix: the second one, or one for a request that sent every row.
pub(crate) fn rows_refused() -> ApiError {
    ApiError::unavailable("the image rows were not accepted; retry the request")
}
