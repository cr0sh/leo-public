//! `serve --verify-moe-trace`: the routed-expert traffic of every DSpark target-verify block this rank runs, one
//! JSON line per block in `$LEO_RUN_DIR/verify-moe.jsonl` (the rank's run dir, `<run>/rank<r>/`).
//!
//! The model thread arms `leo_model::verify_traffic` around each speculative step ([`VerifyMoeTrace::arm`]), drains
//! the blocks it read, joins them with the step's outcomes (request id, cycle ordinal, the fresh `CycleRecord`) and
//! hands the call to a writer thread through a bounded queue without waiting: a full queue drops the call (counted).
//! The writer accounts the routes (`verify_traffic::layer_stats`), serializes and writes whole calls only: the file
//! never passes [`MAX_BYTES`] (a reserve is kept for the summary); a call that would is skipped and counted, and the
//! model thread stops arming once the budget is spent (`truncated`). At stop ([`finish`], from the stop paths) no
//! further call is armed or accepted, the writer drains its queue and writes the summary line; a traced call still in
//! flight then is lost and marks the summary `interrupted`. Off (no flag), nothing of this exists: the model checks an
//! `Option`.
//!
//! Lines (schema version [`VERSION`]; bytes are logical weight bytes of this rank, times host wall ms):
//! - `header`: dims, the bytes of one pass of each weight, caps and budget;
//! - `call`: one per traced step: mode, stream counts, phase times;
//! - `block`: one per verify block: its streams with their outcomes, every layer's routes accounted, totals, bytes and
//!   a digest of the routes (equal on both ranks);
//! - `summary`: counts of what was written, dropped, skipped, unread and failed, and whether the file is `clean`
//!   (complete: nothing truncated, interrupted, dropped or failed to write).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use leo_model::Model;
use leo_model::dspark::{BatchTimes, CycleRecord};
use leo_model::verify_traffic::{
    self, BlockRoutes, CallRoutes, DOWN_ROUTES, GROUPED_ROWS_ROWS, GROUPED_ROWS_TILES, MoeDims,
    PassBytes, SHARED_ROWS, SHARED_ROWS_ROWS, UP_ROUTES,
};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

/// The file in the rank's run dir.
pub const FILE: &str = "verify-moe.jsonl";
/// The schema version every line carries.
pub const VERSION: u32 = 1;
/// The most bytes the file takes, the summary line included.
pub const MAX_BYTES: u64 = 1 << 30;
/// The bytes kept for the summary line under the budget.
const SUMMARY_RESERVE: u64 = 4096;
/// The calls the writer queue holds.
pub const QUEUE: usize = 256;
/// How often the writer flushes an idle file and checks for the stop.
const POLL: Duration = Duration::from_millis(50);

/// One stream's outcome of a traced verify block.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamOutcome {
    /// The engine's request id.
    pub id: u64,
    /// The 0-based ordinal of this verify cycle among the request's (its record's index), when it recorded one.
    pub cycle: Option<usize>,
    /// Its record, when the cycle settled.
    pub record: Option<CycleRecord>,
    /// The stream's error, when it failed.
    pub error: Option<String>,
}

/// One traced step.
#[derive(Clone, Debug)]
pub struct CallTrace {
    /// Streams in the call.
    pub streams: usize,
    /// Streams that emitted their activation (no verify).
    pub activations: usize,
    /// The call's own error.
    pub error: Option<String>,
    /// A batched call's phase times (None for one stream: only `total`).
    pub times: Option<BatchTimes>,
    /// Host wall time of the call, ms.
    pub total_ms: f64,
    pub routes: CallRoutes,
    /// Per call slot (the streams' order in the call).
    pub outcomes: Vec<StreamOutcome>,
}

#[derive(Default)]
struct Counters {
    /// Calls and blocks written.
    calls: AtomicU64,
    blocks: AtomicU64,
    /// Calls (and their blocks) dropped on a full queue.
    dropped_calls: AtomicU64,
    dropped_blocks: AtomicU64,
    /// Steps not armed: the budget was spent.
    skipped_calls: AtomicU64,
    /// Calls (and their blocks) the writer skipped: they would have passed the budget.
    budget_calls: AtomicU64,
    budget_blocks: AtomicU64,
    /// Steps refused or calls dropped after the stop began.
    after_stop_calls: AtomicU64,
    unread: AtomicU64,
    failed_blocks: AtomicU64,
    bytes: AtomicU64,
    /// Failed writes and flushes.
    write_errors: AtomicU64,
    /// Armed steps whose call is not yet handed over.
    in_flight: AtomicI64,
}

/// The writer's stop handshake: `finish` asks, the writer answers `done` with whether the summary is on disk.
#[derive(Default)]
struct Stop {
    finish: AtomicBool,
    done: Mutex<Option<bool>>,
    cv: Condvar,
    /// A write or flush failed: the writer stopped, the file may end in a partial line and has no summary.
    failed: AtomicBool,
}

struct Shared {
    n: Counters,
    stop: Stop,
    /// The file's byte budget ([`MAX_BYTES`]).
    max_bytes: u64,
}

/// The open trace's writer, for the stop paths ([`finish`]).
static WRITER: Mutex<Option<Arc<Shared>>> = Mutex::new(None);

/// The model thread's end of the trace.
pub struct VerifyMoeTrace {
    tx: SyncSender<CallTrace>,
    shared: Arc<Shared>,
}

/// What the header line says.
#[derive(Clone, Debug)]
pub struct Header {
    pub rank: usize,
    pub size: usize,
    pub run: String,
    pub dims: MoeDims,
    pub bytes: PassBytes,
}

impl Header {
    pub fn of(m: &Model, run: String) -> Self {
        Self {
            rank: m.rank,
            size: m.size,
            run,
            dims: MoeDims::of(m),
            bytes: PassBytes::of_model(m),
        }
    }

    fn line(&self) -> Value {
        let (d, b) = (&self.dims, &self.bytes);
        json!({
            "v": VERSION,
            "kind": "header",
            "rank": self.rank,
            "size": self.size,
            "run": (!self.run.is_empty()).then_some(&self.run),
            "model": {
                "layers": d.layers,
                "n_experts": d.n_experts,
                "topk": d.topk,
                "dim": d.dim,
                "inter_local": d.inter,
                "grouped_rows": GROUPED_ROWS_TILES,
                "grouped_rows_rows": GROUPED_ROWS_ROWS,
                "caps": {"up": UP_ROUTES, "down": DOWN_ROUTES},
                "shared_rows_per_pass": SHARED_ROWS,
                "shared_rows_per_pass_rows": SHARED_ROWS_ROWS,
            },
            "bytes": {
                "up_item": b.up_item,
                "down_item": b.down_item,
                "expert": b.expert(),
                "shared_up": b.shared_up,
                "shared_down": b.shared_down,
                "router": b.router,
            },
            "budget": {"max_bytes": MAX_BYTES, "queue": QUEUE},
        })
    }
}

impl VerifyMoeTrace {
    /// Creates `dir`/[`FILE`] and starts its writer thread (the stop paths [`finish`] the last one opened).
    pub fn open(dir: &Path, header: Header) -> Result<Self> {
        let path = dir.join(FILE);
        let file = File::create(&path).with_context(|| format!("creating {}", path.display()))?;
        let t = Self::spawn(Box::new(BufWriter::new(file)), header, MAX_BYTES)?;
        *WRITER.lock().unwrap_or_else(|e| e.into_inner()) = Some(t.shared.clone());
        Ok(t)
    }

    /// The trace writing to `out` within `max_bytes`.
    fn spawn(out: Box<dyn Write + Send>, header: Header, max_bytes: u64) -> Result<Self> {
        let shared = Arc::new(Shared {
            n: Counters::default(),
            stop: Stop::default(),
            max_bytes,
        });
        let (tx, rx) = sync_channel(QUEUE);
        let w = shared.clone();
        std::thread::Builder::new()
            .name("leo-verify-moe".into())
            .spawn(move || write_loop(out, header, rx, &w))
            .context("starting the verify MoE writer")?;
        Ok(Self { tx, shared })
    }

    /// Whether the next step is traced: not once the stop began or the writer failed, nor once the budget is spent
    /// (counted). Arms the calling thread's capture when it is; the caller then hands the step to
    /// [`VerifyMoeTrace::submit`].
    pub fn arm(&self) -> bool {
        let (n, stop) = (&self.shared.n, &self.shared.stop);
        // in flight before the stop check: a stop that misses this step sees it in flight ([`write_loop`])
        n.in_flight.fetch_add(1, Ordering::SeqCst);
        let refused = if stop.finish.load(Ordering::SeqCst) || stop.failed.load(Ordering::SeqCst) {
            Some(&n.after_stop_calls)
        } else if n.bytes.load(Ordering::Relaxed) + SUMMARY_RESERVE >= self.shared.max_bytes {
            Some(&n.skipped_calls)
        } else {
            None
        };
        if let Some(count) = refused {
            count.fetch_add(1, Ordering::Relaxed);
            n.in_flight.fetch_sub(1, Ordering::SeqCst);
            return false;
        }
        verify_traffic::set_verify_traffic(true);
        true
    }

    /// Disarms the capture and drains what the step captured.
    pub fn disarm() -> CallRoutes {
        let routes = verify_traffic::take_verify_traffic();
        verify_traffic::set_verify_traffic(false);
        routes
    }

    /// Hands an armed step's call to the writer without waiting; a call with no block, nothing unread or failed and no
    /// error (activations only) writes nothing. Refused (counted) once the stop began.
    pub fn submit(&self, call: CallTrace) {
        let (n, stop) = (&self.shared.n, &self.shared.stop);
        let r = &call.routes;
        let blocks = r.blocks.len() as u64;
        let empty = r.blocks.is_empty() && r.unread == 0 && r.failed == 0 && call.error.is_none();
        if stop.finish.load(Ordering::SeqCst) {
            if !empty {
                n.after_stop_calls.fetch_add(1, Ordering::Relaxed);
            }
        } else if !empty && self.tx.try_send(call).is_err() {
            n.dropped_calls.fetch_add(1, Ordering::Relaxed);
            n.dropped_blocks.fetch_add(blocks, Ordering::Relaxed);
        }
        // after the send: a stop that drained before it still sees the call in flight
        n.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Asks the writer to drain its queue and write the summary, waiting at most `timeout`; true when the summary is on
/// disk (flushed), or no trace is open. For the stop paths.
pub fn finish(timeout: Duration) -> bool {
    let w = WRITER.lock().unwrap_or_else(|e| e.into_inner()).clone();
    w.is_none_or(|w| w.finish(timeout))
}

impl Shared {
    fn finish(&self, timeout: Duration) -> bool {
        self.stop.finish.store(true, Ordering::SeqCst);
        self.wait_done(timeout)
    }

    /// Waits at most `timeout` for the writer's end: whether its summary is on disk.
    fn wait_done(&self, timeout: Duration) -> bool {
        let done = self.stop.done.lock().unwrap_or_else(|e| e.into_inner());
        let (done, _) = self
            .stop
            .cv
            .wait_timeout_while(done, timeout, |d| d.is_none())
            .unwrap_or_else(|e| e.into_inner());
        *done == Some(true)
    }

    /// A failed write or flush: counted and logged; the writer stops ([`Stop::failed`]).
    fn write_error(&self, what: &str, e: &std::io::Error) {
        self.n.write_errors.fetch_add(1, Ordering::Relaxed);
        self.stop.failed.store(true, Ordering::SeqCst);
        tracing::error!("verify MoE trace: {what} failed, the trace stops incomplete: {e}");
    }
}

/// The writer: the header, every call that fits the budget whole, then (at the stop or when the trace is dropped)
/// the summary and a final flush; [`Shared::wait_done`] reports whether the summary is on disk. The first failed write
/// or flush (possibly after a partial write, its bytes unknown) stops it at once: no further line, no summary, the
/// trace marked failed and refusing new steps.
fn write_loop(mut out: Box<dyn Write + Send>, header: Header, rx: Receiver<CallTrace>, w: &Shared) {
    let n = &w.n;
    let put = |out: &mut Box<dyn Write + Send>, text: &str| match out.write_all(text.as_bytes()) {
        Ok(()) => {
            n.bytes.fetch_add(text.len() as u64, Ordering::Relaxed);
            true
        }
        Err(e) => {
            w.write_error("write", &e);
            false
        }
    };
    let mut call_no = 0u64;
    // false once a write failed
    let mut write_call = |out: &mut Box<dyn Write + Send>, call: CallTrace| -> bool {
        let r = &call.routes;
        n.unread.fetch_add(r.unread as u64, Ordering::Relaxed);
        n.failed_blocks
            .fetch_add(r.failed as u64, Ordering::Relaxed);
        let text: String = call_lines(&header, call_no, &call)
            .iter()
            .map(|v| format!("{v}\n"))
            .collect();
        let blocks = r.blocks.len() as u64;
        if n.bytes.load(Ordering::Relaxed) + text.len() as u64 + SUMMARY_RESERVE > w.max_bytes {
            n.budget_calls.fetch_add(1, Ordering::Relaxed);
            n.budget_blocks.fetch_add(blocks, Ordering::Relaxed);
            return true;
        }
        if !put(out, &text) {
            return false;
        }
        n.calls.fetch_add(1, Ordering::Relaxed);
        n.blocks.fetch_add(blocks, Ordering::Relaxed);
        call_no += 1;
        true
    };
    let done = |ok: bool| {
        *w.stop.done.lock().unwrap_or_else(|e| e.into_inner()) = Some(ok);
        w.stop.cv.notify_all();
    };
    if !put(&mut out, &format!("{}\n", header.line())) {
        return done(false);
    }
    // at a stop, the steps armed and not yet handed over: their calls may be lost
    let mut in_flight = 0;
    loop {
        let ok = match rx.recv_timeout(POLL) {
            Ok(call) => write_call(&mut out, call),
            Err(RecvTimeoutError::Timeout) => match out.flush() {
                Ok(()) => true,
                Err(e) => {
                    w.write_error("flush", &e);
                    false
                }
            },
            Err(RecvTimeoutError::Disconnected) => break,
        };
        if !ok {
            return done(false);
        }
        if w.stop.finish.load(Ordering::SeqCst) {
            // read after the stop flag: a step armed later is refused; a step counted 0 here has sent its call
            // already (it leaves the count after its send), so the drain below writes it
            in_flight = n.in_flight.load(Ordering::SeqCst);
            while let Ok(call) = rx.try_recv() {
                if !write_call(&mut out, call) {
                    return done(false);
                }
            }
            break;
        }
    }
    let interrupted = in_flight > 0 || n.after_stop_calls.load(Ordering::Relaxed) > 0;
    if !put(
        &mut out,
        &format!("{}\n", summary(header.rank, n, interrupted)),
    ) {
        return done(false);
    }
    match out.flush() {
        Ok(()) => done(true),
        Err(e) => {
            w.write_error("the final flush", &e);
            done(false)
        }
    }
}

fn summary(rank: usize, n: &Counters, interrupted: bool) -> Value {
    let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let truncated = get(&n.skipped_calls) > 0 || get(&n.budget_calls) > 0;
    let clean = !truncated
        && !interrupted
        && get(&n.dropped_calls) == 0
        && get(&n.after_stop_calls) == 0
        && get(&n.unread) == 0
        && get(&n.failed_blocks) == 0
        && get(&n.write_errors) == 0;
    json!({
        "v": VERSION,
        "kind": "summary",
        "rank": rank,
        "calls": get(&n.calls),
        "blocks": get(&n.blocks),
        "dropped_calls": get(&n.dropped_calls),
        "dropped_blocks": get(&n.dropped_blocks),
        "skipped_calls": get(&n.skipped_calls),
        "budget_calls": get(&n.budget_calls),
        "budget_blocks": get(&n.budget_blocks),
        "after_stop_calls": get(&n.after_stop_calls),
        "unread": get(&n.unread),
        "failed_blocks": get(&n.failed_blocks),
        "write_errors": get(&n.write_errors),
        "bytes_written": get(&n.bytes),
        "truncated": truncated,
        "interrupted": interrupted,
        "clean": clean,
    })
}

fn r3(v: f64) -> f64 {
    (v * 1e3).round() / 1e3
}

/// The `call` line and one `block` line per block of the call numbered `call_no`.
pub fn call_lines(h: &Header, call_no: u64, call: &CallTrace) -> Vec<Value> {
    let times = match &call.times {
        Some(t) => json!({
            "scope": "call", "total": r3(call.total_ms), "begin": r3(t.begin), "verify": r3(t.verify),
            "prepare": r3(t.prepare), "read": r3(t.read), "settle": r3(t.settle), "draft": r3(t.draft),
            "finish": r3(t.finish),
        }),
        None => json!({"scope": "call", "total": r3(call.total_ms)}),
    };
    let r = &call.routes;
    let verified: usize = r.blocks.iter().map(|b| b.streams.len()).sum();
    let mut lines = vec![json!({
        "v": VERSION,
        "kind": "call",
        "rank": h.rank,
        "call": call_no,
        "mode": if call.streams >= 2 { "batch" } else { "solo" },
        "streams": call.streams,
        "verified": verified,
        "activations": call.activations,
        "blocks": r.blocks.len(),
        "unread": r.unread,
        "failed_blocks": r.failed,
        "ok": call.error.is_none(),
        "error": call.error,
        "times_ms": times,
    })];
    for b in &r.blocks {
        lines.push(block_line(h, call_no, b, &call.outcomes));
    }
    lines
}

fn block_line(h: &Header, call_no: u64, b: &BlockRoutes, outcomes: &[StreamOutcome]) -> Value {
    let (d, bytes) = (&h.dims, &h.bytes);
    let streams: Vec<Value> = b
        .streams
        .iter()
        .map(|s| {
            let o = outcomes.get(s.slot);
            let outcome = o.and_then(|o| o.record.as_ref()).map(|r| {
                json!({
                    "accepted": r.accepted,
                    "in_graph": r.accepted_in_graph,
                    "emitted": r.accepted + 1,
                    "exact": r.exact,
                    "copy": r.copy,
                    "prepared": r.prepared,
                    "adopted": r.adopted,
                    "depth": r.depth,
                    "ms": r3(r.ms),
                })
            });
            let error = match (o, &outcome) {
                (None, _) => Some("no outcome for the slot".to_string()),
                (Some(o), None) => Some(
                    o.error
                        .clone()
                        .unwrap_or_else(|| "no cycle record".to_string()),
                ),
                (Some(o), Some(_)) => o.error.clone(),
            };
            json!({
                "slot": s.slot,
                "id": o.map(|o| o.id),
                "cycle": o.and_then(|o| o.cycle),
                "width": s.width,
                "uncapped": s.uncapped,
                "context": s.context,
                "sampled": s.sampled,
                "outcome": outcome,
                "error": error,
            })
        })
        .collect();
    let mut hash = Sha256::new();
    let mut tot = [0u64; 6];
    let mut layers = Vec::with_capacity(b.layers.len());
    let mut path = None;
    let mut errors = vec![];
    for l in &b.layers {
        hash.update((l.layer as u32).to_le_bytes());
        for e in &l.ids {
            hash.update(e.to_le_bytes());
        }
        path.get_or_insert(l.path);
        match verify_traffic::layer_stats(&l.ids, b.rows, d.topk, d.n_experts, l.path) {
            Ok(s) => {
                for (t, v) in tot
                    .iter_mut()
                    .zip([s.slots, s.unique, s.up, s.down, s.shared, s.shared])
                {
                    *t += v;
                }
                let counts: Map<String, Value> = s
                    .counts
                    .iter()
                    .map(|&(e, c)| (e.to_string(), json!(c)))
                    .collect();
                layers.push(json!({
                    "l": l.layer,
                    "path": l.path.as_str(),
                    "counts": counts,
                    "slots": s.slots,
                    "unique": s.unique,
                    "up": s.up,
                    "down": s.down,
                    "shared_up": s.shared,
                    "shared_down": s.shared,
                    "prefix": {"unique": s.prefix_unique, "up": s.prefix_up, "down": s.prefix_down},
                }));
            }
            Err(e) => errors.push(format!("layer {}: {e:#}", l.layer)),
        }
    }
    let [slots, unique, up, down, shared_up, shared_down] = tot;
    let digest = hash.finalize();
    json!({
        "v": VERSION,
        "kind": "block",
        "rank": h.rank,
        "call": call_no,
        "block": b.block,
        "n": b.rows,
        "path": path.map(|p| p.as_str()),
        "streams": streams,
        "digest": hex::encode(&digest[..16]),
        "totals": {
            "slots": slots, "unique": unique, "up": up, "down": down,
            "shared_up": shared_up, "shared_down": shared_down,
        },
        "bytes": {
            "up": up * bytes.up_item,
            "down": down * bytes.down_item,
            "actual": up * bytes.up_item + down * bytes.down_item,
            "slot": slots * bytes.expert(),
            "unique": unique * bytes.expert(),
            "shared": shared_up * bytes.shared_up + shared_down * bytes.shared_down,
            "router": b.layers.len() as u64 * bytes.router,
        },
        "errors": errors,
        "layers": layers,
    })
}

#[cfg(test)]
mod tests;
