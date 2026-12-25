//! Opt-in serving phases on a rank's local monotonic clock. Producers enqueue fixed-size records without
//! waiting for the disk; one writer thread serializes them to JSONL. No clock calls or allocation when off.
//!
//! Every row has `name,start_ns,end_ns,id,bytes,aux`, plus `request_id` where known. Engine/model rows use the
//! control tick number as `id`; `bytes` is a phase-specific count rather than a memory or transport counter:
//! - `serve_schedule`: admissions and cancellations (`aux`), including command drain and admission.
//! - `serve_apply_*` (`idle`, `prefill`, `decode`, `spec`): prefill tokens, scheduled decode sequences (or a batched
//!   DSpark cycle's sequences), or 0 for idle. `serve_apply_prefill_batch` counts the pass's members.
//!   For all apply rows, `aux` is the pacing gap in µs.
//! - `serve_prefill_batch`: members of a batched pass and its total rows (`aux`).
//! - `serve_prefill_slice`: computed tokens and starting cache position (`aux`). A batched part's slice span
//!   covers the whole pass. `serve_cache_restore` counts hits in tokens.
//! - `serve_batch_prepare/model/build/pick_build/submit`: actual rows, which can be fewer than scheduled
//!   sequences; `serve_batch_prepare` also records the scheduled count in `aux`.
//! - `serve_batch_judge`: scheduled sequences and actual rows (`aux`), including pick reads and event sends.
//! - `serve_spec_cycle`: one DSpark cycle alone, its tokens emitted. A batched DSpark cycle (`serve_apply_spec`):
//!   `serve_spec_batch_prepare` and `serve_spec_batch_judge` count its sequences; `serve_spec_batch`, the model call,
//!   counts its sequences and the tokens they emitted (`aux`). Inside it the rank model records one instant
//!   `serve_spec_model_<phase>` per phase of the call (`begin`, `verify`, `prepare`, `read`, `settle`, `draft`,
//!   `finish`): `bytes` the call's sequences (the verify blocks for `verify`), `aux` the phase's host wall time in µs.
//! - `serve_pick_read`, `serve_event_send`: zero-based token step in `aux`; a pick read may wait for GPU work.
//!
//! Follower control receive includes time waiting for the next tick, not only decoding the TCP frame. HTTP rows
//! are rank 0 application observations, tick 0 with `request_id` and the latest consumed engine token step in
//! `aux` (4294967295 means no associated step). Parsing may split or merge pieces; SSE rows count data payload
//! bytes and `http_sse_yield` marks handing off the event, not flushing the socket. Spans can nest and overlap.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use serde::Serialize;

/// Installed once by the rank only on an Instruments opt-in. No Metal dependency in the engine.
pub struct SignpostHooks {
    pub begin: fn(&str, u64, u64, u64) -> u64,
    pub end: fn(u64, u64, u64),
    pub event: fn(&str, u64, u64, u64, u64),
}

static SIGNPOSTS: OnceLock<SignpostHooks> = OnceLock::new();

pub fn install_signposts(hooks: SignpostHooks) {
    let _ = SIGNPOSTS.set(hooks);
}

pub(crate) struct SignpostSpan {
    hooks: &'static SignpostHooks,
    token: u64,
}

impl SignpostSpan {
    fn finish(&mut self, count: u64) {
        if self.token != 0 {
            (self.hooks.end)(std::mem::take(&mut self.token), 0, count);
        }
    }
}

impl Drop for SignpostSpan {
    fn drop(&mut self) {
        self.finish(0);
    }
}

const QUEUE: usize = 4096;
const WRITE_INTERVAL: Duration = Duration::from_millis(50);

#[derive(Serialize)]
struct Record {
    name: &'static str,
    start_ns: u64,
    end_ns: u64,
    id: u64,
    bytes: u64,
    aux: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    request_id: Option<u64>,
}

enum Message {
    Record(Record),
    Flush(SyncSender<bool>),
}

struct Sink {
    now: fn() -> u64,
    queue: SyncSender<Message>,
    overflow: AtomicBool,
}

#[derive(Clone)]
pub struct ServeTimeline(Arc<Sink>);

impl ServeTimeline {
    /// Open a rank-local sink in the caller's clock domain.
    pub fn open(path: &Path, now: fn() -> u64) -> io::Result<Self> {
        let file = File::create(path)?;
        let (queue, rx) = mpsc::sync_channel(QUEUE);
        std::thread::Builder::new()
            .name("leo-serve-timeline".into())
            .spawn(move || {
                if let Err(e) = write_records(file, rx) {
                    tracing::warn!(%e, "serve timeline writer stopped");
                }
            })?;
        Ok(Self(Arc::new(Sink {
            queue,
            now,
            overflow: AtomicBool::new(false),
        })))
    }

    /// Flush all records queued before this call, even if the process is about to exit without destructors.
    /// A stalled writer must not delay shutdown indefinitely.
    pub fn flush(&self, timeout: Duration) -> bool {
        let end = Instant::now() + timeout;
        let (tx, rx) = mpsc::sync_channel(1);
        let mut msg = Message::Flush(tx);
        loop {
            match self.0.queue.try_send(msg) {
                Ok(()) => {
                    return rx
                        .recv_timeout(end.saturating_duration_since(Instant::now()))
                        .unwrap_or(false);
                }
                Err(TrySendError::Full(pending)) if Instant::now() < end => {
                    msg = pending;
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(_) => return false,
            }
        }
    }
}

fn write_records(file: File, rx: Receiver<Message>) -> io::Result<()> {
    let mut out = BufWriter::new(file);
    let mut next_flush = Instant::now() + WRITE_INTERVAL;
    loop {
        if Instant::now() >= next_flush {
            out.flush()?;
            next_flush = Instant::now() + WRITE_INTERVAL;
        }
        match rx.recv_timeout(next_flush.saturating_duration_since(Instant::now())) {
            Ok(Message::Record(record)) => {
                serde_json::to_writer(&mut out, &record)?;
                out.write_all(b"\n")?;
            }
            Ok(Message::Flush(reply)) => {
                let r = out.flush();
                let _ = reply.send(r.is_ok());
                r?;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return out.flush(),
        }
    }
}

/// `id` is the common rank-independent control tick. HTTP, which can buffer/split pieces, uses tick 0 and
/// joins to engine token events by `(request_id, aux)` when a token step is known.
#[derive(Clone, Copy, Default)]
pub struct TickTrace<'a> {
    sink: Option<&'a ServeTimeline>,
    signposts: Option<&'static SignpostHooks>,
    id: u64,
}

impl<'a> TickTrace<'a> {
    #[inline]
    pub fn new(sink: Option<&'a ServeTimeline>, id: u64) -> Self {
        Self {
            sink,
            id,
            signposts: SIGNPOSTS.get(),
        }
    }

    #[inline]
    pub fn start(self) -> Stamp<'a> {
        Stamp {
            trace: self,
            start_ns: self.sink.map_or(0, |s| (s.0.now)()),
        }
    }

    /// Begin a named coarse phase (the name is needed up front for Instruments).
    #[inline]
    pub(crate) fn phase(
        self,
        name: &'static str,
        request_id: Option<u64>,
        count: u64,
    ) -> PhaseStamp<'a> {
        PhaseStamp {
            stamp: self.start(),
            signpost: self.signpost(name, request_id, count),
            name,
            request_id,
        }
    }

    #[inline]
    pub(crate) fn signpost(
        self,
        name: &'static str,
        request_id: Option<u64>,
        count: u64,
    ) -> Option<SignpostSpan> {
        self.signposts.map(|hooks| SignpostSpan {
            hooks,
            token: (hooks.begin)(name, self.id, request_id.unwrap_or_default(), count),
        })
    }

    /// Record an instantaneous event (one clock read if the JSONL sink is open).
    #[inline]
    pub fn instant(self, name: &'static str, bytes: u64, aux: u64, request_id: Option<u64>) {
        if let Some(hooks) = self.signposts {
            (hooks.event)(name, self.id, request_id.unwrap_or_default(), bytes, aux);
        }
        self.start().record(name, bytes, aux, request_id, true);
    }
}

pub(crate) struct PhaseStamp<'a> {
    stamp: Stamp<'a>,
    signpost: Option<SignpostSpan>,
    name: &'static str,
    request_id: Option<u64>,
}

impl PhaseStamp<'_> {
    #[inline]
    pub(crate) fn end(mut self, bytes: u64, aux: u64) {
        self.stamp
            .end_request(self.name, bytes, aux, self.request_id);
        if let Some(mut signpost) = self.signpost.take() {
            signpost.finish(bytes);
        }
    }
}

pub struct Stamp<'a> {
    trace: TickTrace<'a>,
    start_ns: u64,
}

impl Stamp<'_> {
    #[inline]
    pub fn end(self, name: &'static str, bytes: u64, aux: u64) {
        self.end_request(name, bytes, aux, None);
    }

    #[inline]
    pub fn end_request(self, name: &'static str, bytes: u64, aux: u64, request_id: Option<u64>) {
        self.record(name, bytes, aux, request_id, false);
    }

    #[inline]
    fn record(
        self,
        name: &'static str,
        bytes: u64,
        aux: u64,
        request_id: Option<u64>,
        instant: bool,
    ) {
        if let Some(s) = self.trace.sink {
            let result = s.0.queue.try_send(Message::Record(Record {
                name,
                start_ns: self.start_ns,
                end_ns: if instant { self.start_ns } else { (s.0.now)() },
                id: self.trace.id,
                bytes,
                aux,
                request_id,
            }));
            if matches!(result, Err(TrySendError::Full(_)))
                && !s.0.overflow.swap(true, Ordering::Relaxed)
            {
                tracing::warn!("serve timeline queue full; records may be missing");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[derive(Debug, PartialEq, Eq)]
    enum Call {
        Begin(String, u64, u64, u64),
        End(u64, u64),
        Event(String, u64, u64, u64, u64),
    }

    #[test]
    fn named_phase_pairs_and_records_events_without_a_jsonl_sink() {
        static CALLS: Mutex<Vec<Call>> = Mutex::new(Vec::new());
        static HOOKS: SignpostHooks = SignpostHooks {
            begin: |name, id, req, count| {
                let mut calls = CALLS.lock().unwrap();
                calls.push(Call::Begin(name.into(), id, req, count));
                calls.len() as u64
            },
            end: |token, _, count| CALLS.lock().unwrap().push(Call::End(token, count)),
            event: |name, id, req, count, aux| {
                CALLS
                    .lock()
                    .unwrap()
                    .push(Call::Event(name.into(), id, req, count, aux));
            },
        };
        let off = TickTrace::default();
        off.phase("serve_spec_batch", None, 1).end(1, 0);
        off.instant("serve_spec_model_verify", 1, 0, None);
        assert!(CALLS.lock().unwrap().is_empty());

        let on = TickTrace {
            sink: None,
            signposts: Some(&HOOKS),
            id: 42,
        };
        let slice = on.phase("serve_prefill_slice", Some(7), 64);
        on.instant("serve_spec_model_verify", 12, 30, None);
        // Dropping an unfinished phase (as on an error path) still ends its own interval.
        drop(on.phase("serve_spec_cycle", None, 1));
        slice.end(64, 10);
        assert_eq!(
            *CALLS.lock().unwrap(),
            [
                Call::Begin("serve_prefill_slice".into(), 42, 7, 64),
                Call::Event("serve_spec_model_verify".into(), 42, 0, 12, 30),
                Call::Begin("serve_spec_cycle".into(), 42, 0, 1),
                Call::End(3, 0),
                Call::End(1, 64),
            ]
        );
    }
}
