//! The control channel: rank 0 → rank 1 over one TCP connection (rank 1 serves no HTTP), and rank 1's reports back.
//!
//! Wire format: frames of a 4-byte big-endian length followed by that many bytes of JSON (serde's externally
//! tagged enums, e.g. `{"Tick":{"t":7,...}}`). JSON round-trips f32 exactly, so both ranks see bit-identical
//! sampling parameters.
//!
//! Conversation:
//! 1. rank 0 sends `Control::Hello`; rank 1 compares it with its own and answers one [`HelloReply`]. On `Refuse`
//!    both ranks fail and run nothing.
//! 2. rank 0 sends one [`Tick`] per engine tick, `t = 1, 2, 3, …`, each before it runs it and after it ran the
//!    previous one (no lookahead): the requests joining the set of running sequences ([`Admit`]: the request, rank
//!    0's [`PrefixPlan`] and the [`Throttle`] it started under), the sequences it ends as cancelled, the work
//!    ([`Work`]: one prefill slice or batched pass, one decode step / DSpark cycle of one sequence, one batched plain
//!    step or one batched DSpark cycle of a group), the rest before the work and the engine-wide throttle, and
//!    the [`SetDigest`] of rank 0's set after tick `t − 1`. Rank 1 checks the tick against its own set (counter,
//!    digest, ids, phases, group sizes, slice grid) and fails on any difference (a desync). An image request's admit
//!    carries its whole layout (`images`); for each admit with `image_bytes` (some spans sent with rows), rank 0
//!    then sends one image frame in admit order. Before running the tick, rank 1 checks the layouts against the
//!    prompts and the frames against announced lengths and as subsets of the layouts, then queues one
//!    `Report::ImageReady { t }`. Rank 0 waits for that report before running the tick. A tick without frames
//!    (text only, or images sent without rows) uses neither frames nor ACK.
//!    `Shutdown` when rank 0 stops cleanly, with every sequence ended. Rank 1 reads only between ticks.
//!    The rest of the tick, `ahead`, only announces requests that will prefill soon ([`Ahead`]). It is not in the
//!    digest, rank 1 checks nothing of it, and a rank may ignore it.
//! 3. After the Hello, rank 1's single report writer sends power every [`crate::pacer::WINDOW`] and any idle
//!    memory samples and image acknowledgements queued by its model thread. A stuck writer closes the report
//!    half without stopping control reads. Rank 0's report reader demultiplexes these three reports.
//!
//! The projected rows of one request's images ([`ImageSpans`]) travel outside JSON, as one binary frame on the
//! same connection. The 4-byte big-endian word is [`IMAGE_FRAME_MARK`] | the body length, so a JSON reader
//! refuses it at once (it reads a length over [`MAX_FRAME`]); the body, integers big-endian:
//! - header ([`IMAGE_FRAME_HEADER`] bytes): magic `LIMG`, tick `t` (u64), request id (u64), the context bound
//!   `ctx_len` (u32), the span count (u32);
//! - per span ([`IMAGE_SPAN_BYTES`]): start (u32), rows (u32), identity (32 bytes);
//! - the spans' rows, in span order, raw ([`crate::vision`]).
//!
//! The body length is exactly what the descriptors imply. Any difference (a JSON frame, magic, tick, id, bound,
//! count, layout or length, or a short read) is an error, and the connection is unusable after it.
//!
//! No message carries a version: the Hello refuses a peer whose build differs, so both ends run the same binary.

use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::Request;
use crate::pacer::{Energy, PeerPower, PowerSource, WINDOW};
use crate::vision::{
    ImageLayout, ImageSpan, ImageSpans, MAX_LIVE_IMAGE_BYTES, ProjectedRows, ROW_BYTES,
    frame_body_len,
};

/// The largest frame accepted (a prompt of millions of tokens fits).
pub const MAX_FRAME: usize = 256 << 20;
/// The bit of a frame's length word that marks an image frame (module doc).
pub const IMAGE_FRAME_MARK: u32 = 1 << 31;
/// The image frame body's magic.
pub const IMAGE_FRAME_MAGIC: [u8; 4] = *b"LIMG";
/// Bytes of the image frame body's header: magic, tick, request id, context bound, span count.
pub const IMAGE_FRAME_HEADER: usize = 4 + 8 + 8 + 4 + 4;
/// Bytes of one span descriptor: start, rows, identity.
pub const IMAGE_SPAN_BYTES: usize = 4 + 4 + 32;
/// How long the Hello exchange may take once both ranks are connected.
pub const HELLO_TIMEOUT: Duration = Duration::from_secs(120);
/// Total time allowed to send or receive one admitted image frame, or to wait for the ready report.
pub(crate) const IMAGE_IO_TIMEOUT: Duration = Duration::from_secs(10);

/// What must match between the ranks before they run anything.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hello {
    /// sha256 of the model config (leo-model's `Config`).
    pub config_sha: [u8; 32],
    /// The weight layout sha (`WeightSource::layout_sha`).
    pub layout_sha: [u8; 32],
    /// The build identity (git rev and profile).
    pub build: String,
}

impl Hello {
    pub fn new(config_sha: [u8; 32], layout_sha: [u8; 32], build: impl Into<String>) -> Self {
        Hello {
            config_sha,
            layout_sha,
            build: build.into(),
        }
    }

    /// The first field that differs, as (name, ours, theirs).
    pub fn mismatch(&self, theirs: &Hello) -> Option<(&'static str, String, String)> {
        let hex = |s: &[u8; 32]| s.iter().map(|b| format!("{b:02x}")).collect::<String>();
        if self.config_sha != theirs.config_sha {
            return Some(("config_sha", hex(&self.config_sha), hex(&theirs.config_sha)));
        }
        if self.layout_sha != theirs.layout_sha {
            return Some(("layout_sha", hex(&self.layout_sha), hex(&theirs.layout_sha)));
        }
        if self.build != theirs.build {
            return Some(("build", self.build.clone(), theirs.build.clone()));
        }
        None
    }
}

/// Rank 0's prefix-cache decision for a request, which rank 1 follows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixPlan {
    /// How many leading tokens of the prefilled part (`prompt[..n-1]`) to restore.
    pub tokens: u32,
}

/// Rank 0's power target, which rank 1 follows: `watts` is the GPU power per Mac the controller holds
/// ([`crate::pacer`]), None unthrottled. In [`Admit`] the target the request started under (its rows' label); in
/// [`Tick`] the engine-wide target of the tick (its prefill pacing). The sleep ratio is rank 0's live state and
/// reaches rank 1 only as the gaps rank 0 sends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Throttle {
    pub watts: Option<u16>,
}

/// Rank 1 → rank 0 after the Hello.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Report {
    /// Cumulative GPU energy, every [`WINDOW`] (None without a reading).
    Power {
        energy: Option<Energy>,
    },
    Memory(MemoryReport),
    /// All image sidecars for tick `t` have been validated and received.
    ImageReady {
        t: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryReport {
    pub id: u64,
    pub available: u64,
    /// The part of it that lasts when the kernel re-sorts its file cache (`StepModel::idle_steady`).
    pub steady: u64,
    /// The MLX cache bytes `available` credits on this rank (`StepModel::idle_cache`).
    pub cache: u64,
    /// The bytes this rank's prefix tier may still grow by (`StepModel::idle_prefix_free`).
    pub prefix_free: u64,
}

/// A request joining the set of running sequences.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Admit {
    pub request: Request,
    /// Rank 0's prefix-cache decision, restored at the sequence's first prefill tick.
    pub plan: PrefixPlan,
    /// The target the request starts under.
    pub throttle: Throttle,
    /// Logical row bytes in this request's following image frame, if any: Some exactly when a frame follows (an
    /// image request whose rows are all absent has none).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_bytes: Option<u64>,
    /// An image request's whole layout (every span's position and identity, rows or not), for its prefix keys
    /// and masks; None for a text request. The frame's spans are a subset of these.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<ImageSpan>>,
}

/// The work of one tick.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Work {
    /// Nothing runs (the tick only admits or cancels).
    Idle,
    /// One prefill slice of sequence `id`: on its first tick its cache is created (the prefix-cache restore of its
    /// plan, else an empty cache), then `tokens` more context tokens are prefilled. A slice ends on the
    /// [`crate::StepModel::chunk_tokens`] grid or at the end of the context. `tokens` is 0 only on a first tick: when
    /// the plan restores something (rank 0 cannot know the hit before the vote) or nothing is left to prefill.
    /// If a hit covers the full context, this tick also replays local state the cache did not store.
    ///
    /// `origin` is the sequence's [`crate::StepModel::hit_origin`] once its restore has run: its slices then end a
    /// whole number of chunks past it instead of on the grid. Each rank decides it alone from the hit they agreed on,
    /// and the tick carries rank 0's: a slice that ends at the context's end has the same length either way, and the
    /// model cannot tell an origin off by whole chunks.
    Prefill {
        id: u64,
        tokens: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        origin: Option<u32>,
    },
    /// One batched prefill pass ([`crate::StepModel::prefill_batch`]). Each id contributes its whole remaining
    /// context, shorter than one chunk and starting on the grid, with no prefix restore planned.
    PrefillBatch { ids: Vec<u64> },
    /// Decode work. One id: that sequence's next decode tick alone, a plain step or a DSpark cycle (its first tick
    /// decides which). Two or more: one batched plain step of the group ([`crate::StepModel::decode_batch`]), rows
    /// in this order, each already decoding plainly; at most [`crate::StepModel::max_batch`] ids.
    Decode { ids: Vec<u64> },
    /// One batched DSpark cycle of the group `ids` ([`crate::StepModel::spec_step_batch`]), rows in this order:
    /// two or more sequences, each decoding speculatively or not started yet (the cycle starts it,
    /// [`crate::StepModel::spec_join`]), at most [`crate::StepModel::max_spec_batch`].
    Spec { ids: Vec<u64> },
}

/// One of the at most two requests next in line to prefill when a tick is sent: running ones whose first slice has not
/// run, then queued ones; text requests only. An id the next tick does not list again has started, ended or been
/// overtaken, and what a rank still does for it can stop.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ahead {
    pub id: u64,
    /// The prompt tokens whose Engram rows its first two chunks read, by rank 0's prefix plan: from
    /// [`crate::StepModel::image_row_lookback`] before the planned hit (the replayed rows and their history) to two
    /// [`crate::StepModel::chunk_tokens`] after it. Only in the first tick that lists the id; empty in the next ones.
    #[serde(with = "packed", default, skip_serializing_if = "Vec::is_empty")]
    pub tokens: Vec<u32>,
}

/// Tokens as one base64 string of little-endian words: a tick's thread writes and reads it in about a third of the
/// time a JSON list of numbers takes.
mod packed {
    use base64::{Engine, engine::general_purpose::STANDARD};
    use serde::{Deserialize, Deserializer, Serializer, de::Error};

    pub fn serialize<S: Serializer>(tokens: &[u32], s: S) -> Result<S::Ok, S::Error> {
        let words: Vec<[u8; 4]> = tokens.iter().map(|t| t.to_le_bytes()).collect();
        s.serialize_str(&STANDARD.encode(words.as_flattened()))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u32>, D::Error> {
        let bytes = STANDARD
            .decode(String::deserialize(d)?)
            .map_err(D::Error::custom)?;
        let (words, rest) = bytes.as_chunks::<4>();
        if !rest.is_empty() {
            return Err(D::Error::custom("tokens cut inside a word"));
        }
        Ok(words.iter().map(|&w| u32::from_le_bytes(w)).collect())
    }
}

/// One engine tick, rank 0 → rank 1 (module doc).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tick {
    /// 1, 2, 3, … consecutive.
    pub t: u64,
    /// Rank 0's [`SetDigest`] after tick `t − 1`.
    pub digest: u64,
    /// Requests joining the set, in this order, before the work.
    pub admit: Vec<Admit>,
    /// Sequences ending as cancelled before the work (they do not run in it).
    pub cancel: Vec<u64>,
    pub work: Work,
    /// The rest before the work, in microseconds, with the GPU queue drained first; 0: no drain, no rest.
    pub gap_us: u32,
    /// The engine-wide power target now (the prefill pacing of this tick).
    pub throttle: Throttle,
    /// The engine-wide MLX buffer cache limit from this tick on (`StepModel::set_cache_limit`), in bytes; 0: the
    /// limit is not managed.
    pub cache_limit: u64,
    /// The requests next in line, in order, at most two (module doc).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ahead: Vec<Ahead>,
}

/// Rank 0 → rank 1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Control {
    Hello(Hello),
    Tick(Tick),
    /// Request a local available-memory sample between requests. The report echoes `id`. With `give_back`, rank 1 first
    /// moves its file cache to where the sample counts it (`StepModel::give_back_file_cache`), as rank 0 does; and before
    /// that it trims its MLX buffer cache to `trim` bytes (`StepModel::trim_cache`; 0: no trim).
    SampleMemory {
        id: u64,
        give_back: bool,
        trim: u64,
    },
    /// Rank 0 stops; no sequence is running.
    Shutdown,
}

/// A sequence's phase as the digest sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseCode {
    /// Admitted, its context not all in its cache yet.
    Prefill = 0,
    /// Prefilled; its first decode tick has not run.
    Start = 1,
    /// Decoding plainly.
    Plain = 2,
    /// Decoding speculatively (DSpark).
    Spec = 3,
}

/// The state of the set of running sequences both ranks compare at every tick: FNV-1a (64-bit) over the previous
/// tick's number and, per sequence in admission order, its id, phase, context tokens in its cache, ticks run and
/// tokens reported ([`SetDigest::seq`]), then the digest of its reported tokens ([`SetDigest::tokens`]); then, per
/// sequence the previous tick ended, its id and final token digest ([`SetDigest::ended`]). Stable across builds and
/// platforms (not `std`'s hasher).
#[derive(Clone, Copy, Debug)]
pub struct SetDigest(u64);

impl SetDigest {
    /// The digest after tick `t` (0: before the first tick), before any sequence.
    pub fn new(t: u64) -> Self {
        let mut d = SetDigest(0xcbf2_9ce4_8422_2325);
        d.word(t);
        d
    }

    fn word(&mut self, x: u64) {
        for b in x.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    /// The next sequence of the set.
    pub fn seq(mut self, id: u64, phase: PhaseCode, have: u64, ticks: u32, reported: u32) -> Self {
        for x in [
            id,
            phase as u64,
            have,
            u64::from(ticks),
            u64::from(reported),
        ] {
            self.word(x);
        }
        self
    }

    /// The digest of the reported tokens of the sequence [`SetDigest::seq`] just added (its running
    /// [`TokenDigest`]), so a token the ranks picked differently is a desync at the next tick.
    pub fn tokens(mut self, digest: u64) -> Self {
        self.word(digest);
        self
    }

    /// A sequence the previous tick ended (after the running ones, in order): its id and the final digest of its
    /// reported tokens, so a difference in its last token is a desync too.
    pub fn ended(mut self, id: u64, tokens: u64) -> Self {
        self.word(id);
        self.word(tokens);
        self
    }

    pub fn finish(self) -> u64 {
        self.0
    }
}

/// A sequence's running digest of its reported tokens: FNV-1a (64-bit) over each token and its logprob's bits, in
/// order. Logged when the sequence ends, so two ranks' logs compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenDigest(u64);

impl Default for TokenDigest {
    fn default() -> Self {
        TokenDigest(0xcbf2_9ce4_8422_2325)
    }
}

impl TokenDigest {
    /// The digest with `token` and `logprob` reported next.
    pub fn add(&mut self, token: u32, logprob: f32) {
        let x = u64::from(token) | (u64::from(logprob.to_bits()) << 32);
        for b in x.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    pub fn get(self) -> u64 {
        self.0
    }
}

/// Rank 1 → rank 0, once, in answer to `Control::Hello`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HelloReply {
    Ok,
    Refuse {
        field: String,
        rank0: String,
        rank1: String,
    },
}

/// What a receive got.
#[derive(Debug, PartialEq)]
pub enum Recv<T> {
    Msg(T),
    /// The peer closed the connection at a frame boundary.
    Eof,
}

/// One end of the control connection: framed send and receive.
pub struct Conn {
    stream: TcpStream,
    buf: Vec<u8>,
    eof: bool,
}

impl Conn {
    pub fn new(stream: TcpStream) -> Result<Self> {
        stream.set_nodelay(true)?;
        stream.set_nonblocking(false)?;
        Ok(Conn {
            stream,
            buf: Vec::new(),
            eof: false,
        })
    }

    pub fn send<T: Serialize>(&mut self, msg: &T) -> Result<()> {
        let body = serde_json::to_vec(msg)?;
        if body.len() > MAX_FRAME {
            bail!("control frame of {} bytes exceeds {MAX_FRAME}", body.len());
        }
        let mut frame = Vec::with_capacity(4 + body.len());
        frame.extend_from_slice(&(body.len() as u32).to_be_bytes());
        frame.extend_from_slice(&body);
        self.stream
            .write_all(&frame)
            .context("control channel write")?;
        self.stream.flush()?;
        Ok(())
    }

    pub(crate) fn send_with_timeout<T: Serialize>(
        &mut self,
        msg: &T,
        timeout: Duration,
    ) -> Result<()> {
        self.stream.set_write_timeout(Some(timeout))?;
        let result = self.send(msg);
        self.stream.set_write_timeout(None)?;
        result
    }
    /// A complete buffered frame, if any.
    fn take<T: DeserializeOwned>(&mut self) -> Result<Option<T>> {
        if self.buf.len() < 4 {
            return Ok(None);
        }
        let len = u32::from_be_bytes(self.buf[..4].try_into().unwrap()) as usize;
        if len > MAX_FRAME {
            bail!("control frame of {len} bytes exceeds {MAX_FRAME}");
        }
        if self.buf.len() < 4 + len {
            return Ok(None);
        }
        let msg = serde_json::from_slice(&self.buf[4..4 + len]).context("bad control frame")?;
        self.buf.drain(..4 + len);
        Ok(Some(msg))
    }

    /// Wait for more bytes.
    fn fill(&mut self, max: usize, deadline: Option<Instant>) -> Result<()> {
        let mut chunk = [0u8; 64 * 1024];
        let len = max.min(chunk.len());
        let n = self.read_bytes(&mut chunk[..len], deadline)?;
        if n == 0 {
            self.eof = true;
        } else {
            self.buf.extend_from_slice(&chunk[..n]);
        }
        Ok(())
    }

    /// Wait for the next message (a buffered one returns at once).
    pub fn recv<T: DeserializeOwned>(&mut self) -> Result<Recv<T>> {
        loop {
            if let Some(m) = self.take()? {
                return Ok(Recv::Msg(m));
            }
            if self.eof {
                if !self.buf.is_empty() {
                    bail!("control channel closed inside a frame");
                }
                return Ok(Recv::Eof);
            }
            self.fill(usize::MAX, None)?;
        }
    }

    /// Send the image spans of request `id` for tick `t` as one image frame (module doc): the header and
    /// descriptors, then each buffer's bytes as they are, without copying them into the frame. A frame that is not
    /// written within `IMAGE_IO_TIMEOUT` is an error, and any error closes the connection.
    pub fn send_admitted_image(&mut self, t: u64, id: u64, spans: &ImageSpans) -> Result<()> {
        let previous = self.stream.write_timeout()?;
        let deadline = Instant::now() + IMAGE_IO_TIMEOUT;
        let result = self.send_image_frame(t, id, spans, deadline);
        let reset = self.stream.set_write_timeout(previous);
        let result = result.and(reset.map_err(anyhow::Error::from));
        if result.is_err() {
            self.shutdown(Shutdown::Both);
        }
        result.with_context(|| format!("sending image frame of request {id} at tick {t}"))
    }

    fn send_image_frame(
        &mut self,
        t: u64,
        id: u64,
        spans: &ImageSpans,
        deadline: Instant,
    ) -> Result<()> {
        let head = image_frame_head(t, id, spans)?;
        self.write_image_bytes(&head, deadline)?;
        for rows in spans.rows() {
            self.write_image_bytes(rows.bytes(), deadline)?;
        }
        self.stream.flush()?;
        Ok(())
    }

    fn write_image_bytes(&mut self, mut bytes: &[u8], deadline: Instant) -> Result<()> {
        while !bytes.is_empty() {
            self.stream
                .set_write_timeout(Some(image_io_remaining(deadline)?))?;
            match self.stream.write(bytes) {
                Ok(0) => bail!("control channel closed during image write"),
                Ok(n) => bytes = &bytes[n..],
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e).context("control channel write"),
            }
        }
        Ok(())
    }

    /// Read the image frame of request `id` at tick `t` for a context bound of `ctx_len` (module doc), which must be
    /// the next frame and hold the `expected_bytes` of rows its admission announced. Buffered bytes come first, then
    /// the rows are read straight into their own buffers; a frame after it stays buffered. Everything but the rows,
    /// the caller's `check_layout` included, is checked before the rows are allocated. A frame that does not arrive
    /// within `IMAGE_IO_TIMEOUT` is an error, and any error closes the connection.
    pub fn recv_admitted_image(
        &mut self,
        t: u64,
        id: u64,
        ctx_len: u32,
        expected_bytes: u64,
        check_layout: impl FnOnce(&ImageLayout) -> Result<()>,
    ) -> Result<ImageSpans> {
        let previous = self.stream.read_timeout()?;
        let deadline = Instant::now() + IMAGE_IO_TIMEOUT;
        let result = self.recv_image_frame(t, id, ctx_len, expected_bytes, deadline, check_layout);
        let reset = self.stream.set_read_timeout(previous);
        let result = result.and_then(|images| {
            reset?;
            Ok(images)
        });
        if result.is_err() {
            self.shutdown(Shutdown::Both);
        }
        result
    }

    fn recv_image_frame(
        &mut self,
        t: u64,
        id: u64,
        ctx_len: u32,
        bytes: u64,
        deadline: Instant,
        check_layout: impl FnOnce(&ImageLayout) -> Result<()>,
    ) -> Result<ImageSpans> {
        let what = || format!("image frame of request {id} at tick {t}");
        self.fill_to(4, deadline).with_context(what)?;
        let word = be_u32(&self.buf, 0);
        if word & IMAGE_FRAME_MARK == 0 {
            bail!("expected the {}, got a JSON frame", what());
        }
        let len = (word & !IMAGE_FRAME_MARK) as usize;
        if !(IMAGE_FRAME_HEADER..=MAX_FRAME).contains(&len) {
            bail!("{}: body of {len} bytes", what());
        }
        let rows = bytes / ROW_BYTES as u64;
        if bytes == 0 || bytes > MAX_LIVE_IMAGE_BYTES || !bytes.is_multiple_of(ROW_BYTES as u64) {
            bail!("{}: invalid announced payload of {bytes} bytes", what());
        }
        // With at least one row per span, the row count bounds the number of descriptors.
        if !(frame_body_len(1, rows)..=frame_body_len(rows, rows)).contains(&(len as u64)) {
            bail!(
                "{}: body of {len} bytes cannot hold an announced payload of {bytes} bytes",
                what()
            );
        }
        self.fill_to(4 + IMAGE_FRAME_HEADER, deadline)
            .with_context(what)?;
        let h = &self.buf[4..4 + IMAGE_FRAME_HEADER];
        if h[..4] != IMAGE_FRAME_MAGIC {
            bail!("{}: bad magic {:02x?}", what(), &h[..4]);
        }
        let (got_t, got_id) = (be_u64(h, 4), be_u64(h, 12));
        let (got_ctx, count) = (be_u32(h, 20), be_u32(h, 24) as usize);
        if (got_t, got_id, got_ctx) != (t, id, ctx_len) {
            bail!(
                "{}: got tick {got_t}, request {got_id}, context {got_ctx}; expected context {ctx_len}",
                what()
            );
        }
        // Every span holds at least one row, so the length bounds the count before the descriptors are read.
        if count == 0 || count > (len - IMAGE_FRAME_HEADER) / (IMAGE_SPAN_BYTES + ROW_BYTES) {
            bail!("{}: {count} spans in {len} bytes", what());
        }
        let head = IMAGE_FRAME_HEADER + count * IMAGE_SPAN_BYTES;
        self.fill_to(4 + head, deadline).with_context(what)?;
        let spans = self.buf[4 + IMAGE_FRAME_HEADER..4 + head]
            .as_chunks::<IMAGE_SPAN_BYTES>()
            .0
            .iter()
            .map(|d| ImageSpan {
                start: be_u32(d, 0),
                rows: be_u32(d, 4),
                identity: d[8..].try_into().unwrap(),
            })
            .collect();
        let layout = ImageLayout::new(ctx_len, spans).with_context(what)?;
        if layout.frame_body_len() != len as u64 {
            bail!(
                "{}: body of {len} bytes, its spans need {}",
                what(),
                layout.frame_body_len()
            );
        }
        if layout.payload_bytes() != bytes {
            bail!(
                "{}: layout holds {} bytes, announced {bytes}",
                what(),
                layout.payload_bytes()
            );
        }
        check_layout(&layout).with_context(what)?;
        self.buf.drain(..4 + head);
        let mut rows = Vec::with_capacity(count);
        for s in layout.spans() {
            let mut bytes = vec![0; s.rows as usize * ROW_BYTES];
            self.read_into(&mut bytes, deadline).with_context(what)?;
            rows.push(ProjectedRows::new(s.rows, bytes)?);
        }
        ImageSpans::new(layout, rows)
    }

    /// Wait until `n` bytes are buffered; the channel closing first is an error.
    fn fill_to(&mut self, n: usize, deadline: Instant) -> Result<()> {
        while self.buf.len() < n {
            if self.eof {
                bail!("control channel closed inside a frame");
            }
            self.fill(n - self.buf.len(), Some(deadline))?;
        }
        Ok(())
    }

    /// Fill exactly `out`, using buffered bytes first, then reading directly into the rest of the slice.
    fn read_into(&mut self, out: &mut [u8], deadline: Instant) -> Result<()> {
        let k = out.len().min(self.buf.len());
        out[..k].copy_from_slice(&self.buf[..k]);
        self.buf.drain(..k);
        let mut rest = &mut out[k..];
        while !rest.is_empty() {
            let n = self.read_bytes(rest, Some(deadline))?;
            if n == 0 {
                self.eof = true;
                bail!("control channel closed inside a frame");
            }
            rest = &mut rest[n..];
        }
        Ok(())
    }

    fn read_bytes(&mut self, out: &mut [u8], deadline: Option<Instant>) -> Result<usize> {
        loop {
            if let Some(deadline) = deadline {
                self.stream
                    .set_read_timeout(Some(image_io_remaining(deadline)?))?;
            }
            match self.stream.read(out) {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    bail!("control channel read timed out")
                }
                Err(e) => return Err(e).context("control channel read"),
            }
        }
    }

    fn with_timeout<R>(&mut self, f: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        self.stream.set_read_timeout(Some(HELLO_TIMEOUT))?;
        let r = f(self);
        self.stream.set_read_timeout(None)?;
        r
    }

    /// Another handle on the connection (for the power report threads).
    pub fn try_clone_stream(&self) -> Result<TcpStream> {
        Ok(self.stream.try_clone()?)
    }

    /// The report reader takes over any bytes received with the rank 1 Hello reply.
    pub(crate) fn report_reader(&mut self) -> Result<Conn> {
        Ok(Conn {
            stream: self.try_clone_stream()?,
            buf: std::mem::take(&mut self.buf),
            eof: self.eof,
        })
    }

    /// Shuts the connection down `how`, for every handle on it (an error is ignored: it may be closed already).
    pub fn shutdown(&self, how: Shutdown) {
        let _ = self.stream.shutdown(how);
    }
}

fn image_io_remaining(deadline: Instant) -> Result<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .context("control image transfer timed out")
}

/// The length word, header and descriptors of the image frame carrying `spans` (module doc).
fn image_frame_head(t: u64, id: u64, spans: &ImageSpans) -> Result<Vec<u8>> {
    let layout = spans.layout();
    let len = layout.frame_body_len();
    // ImageLayout keeps every frame within MAX_FRAME; checked here so no write starts otherwise.
    if len > MAX_FRAME as u64 {
        bail!("image frame of {len} bytes exceeds {MAX_FRAME}");
    }
    let n = layout.spans().len();
    let mut head = Vec::with_capacity(4 + IMAGE_FRAME_HEADER + n * IMAGE_SPAN_BYTES);
    head.extend_from_slice(&(IMAGE_FRAME_MARK | len as u32).to_be_bytes());
    head.extend_from_slice(&IMAGE_FRAME_MAGIC);
    head.extend_from_slice(&t.to_be_bytes());
    head.extend_from_slice(&id.to_be_bytes());
    head.extend_from_slice(&layout.ctx_len().to_be_bytes());
    head.extend_from_slice(&(n as u32).to_be_bytes());
    for s in layout.spans() {
        head.extend_from_slice(&s.start.to_be_bytes());
        head.extend_from_slice(&s.rows.to_be_bytes());
        head.extend_from_slice(&s.identity);
    }
    Ok(head)
}

fn be_u32(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(b[at..at + 4].try_into().unwrap())
}

fn be_u64(b: &[u8], at: usize) -> u64 {
    u64::from_be_bytes(b[at..at + 8].try_into().unwrap())
}

/// What to do about a Hello mismatch in `field`: the ranks run different binaries after a build that was not
/// synced.
fn fix_hint(field: &str) -> &'static str {
    match field {
        "build" => "; run `leoctl sync` so every host runs the same leo-rank",
        _ => "",
    }
}

/// Rank 0's side of the Hello exchange.
pub fn hello_leader(conn: &mut Conn, ours: &Hello) -> Result<()> {
    conn.send(&Control::Hello(ours.clone()))?;
    let reply = conn.with_timeout(|c| c.recv::<HelloReply>())?;
    match reply {
        Recv::Msg(HelloReply::Ok) => Ok(()),
        Recv::Msg(HelloReply::Refuse {
            field,
            rank0,
            rank1,
        }) => {
            bail!(
                "hello refused by rank 1: {field} differs (rank 0 {rank0}, rank 1 {rank1}){}",
                fix_hint(&field)
            )
        }
        Recv::Eof => bail!("rank 1 closed the control channel during hello"),
    }
}

/// Rank 1's side of the Hello exchange: refuse (and fail) unless rank 0's Hello equals ours.
pub fn hello_follower(conn: &mut Conn, ours: &Hello) -> Result<()> {
    let first = conn.with_timeout(|c| c.recv::<Control>())?;
    let theirs = match first {
        Recv::Msg(Control::Hello(h)) => h,
        Recv::Msg(other) => bail!("expected hello from rank 0, got {other:?}"),
        Recv::Eof => bail!("rank 0 closed the control channel before hello"),
    };
    match theirs.mismatch(ours) {
        None => conn.send(&HelloReply::Ok),
        Some((field, rank0, rank1)) => {
            conn.send(&HelloReply::Refuse {
                field: field.to_string(),
                rank0: rank0.clone(),
                rank1: rank1.clone(),
            })?;
            bail!(
                "hello refused: {field} differs (rank 0 {rank0}, rank 1 {rank1}){}",
                fix_hint(field)
            )
        }
    }
}

/// Rank 1: one writer for power, memory and image-ready frames. The model thread queues reports without
/// waiting for the socket. Memory is best-effort; failure to queue an image ACK is fatal to the tick.
pub(crate) fn write_reports(
    stream: TcpStream,
    power: Option<PowerSource>,
) -> Result<mpsc::SyncSender<Report>> {
    write_reports_at_interval(stream, power, WINDOW)
}

fn write_reports_at_interval(
    stream: TcpStream,
    mut power: Option<PowerSource>,
    interval: Duration,
) -> Result<mpsc::SyncSender<Report>> {
    let mut conn = Conn::new(stream)?;
    conn.stream
        .set_write_timeout(Some(Duration::from_secs(2)))?;
    let (samples, queue) = mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name("control-report-writer".into())
        .spawn(move || {
            let mut next_power = Instant::now() + interval;
            loop {
                let report = if let Some(source) = &mut power {
                    let wait = next_power.saturating_duration_since(Instant::now());
                    let sample = if wait.is_zero() {
                        Err(mpsc::RecvTimeoutError::Timeout)
                    } else {
                        queue.recv_timeout(wait)
                    };
                    match sample {
                        Ok(report) => report,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            let energy =
                                source().filter(|e| e.joules.is_finite() && e.secs.is_finite());
                            next_power = Instant::now() + interval;
                            Report::Power { energy }
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                } else {
                    let Ok(report) = queue.recv() else { break };
                    report
                };
                if let Err(e) = conn.send(&report) {
                    // A partial frame makes the report stream unusable. Leave the control read half open.
                    conn.shutdown(Shutdown::Write);
                    tracing::warn!("stopping rank 1 control report writes: {e:#}");
                    break;
                }
            }
        })?;
    Ok(samples)
}

/// Rank 0: read power into `into` with its arrival time, and forward memory and image-ready reports.
/// At most one image tick may wait for an ACK: if the inbox is full, the peer has violated the protocol.
pub(crate) fn read_reports(
    mut conn: Conn,
    into: PeerPower,
) -> Result<(mpsc::Receiver<MemoryReport>, mpsc::Receiver<u64>)> {
    let (memory, samples) = mpsc::channel();
    let (ready, ticks) = mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name("control-reports".into())
        .spawn(move || {
            loop {
                match conn.recv() {
                    Ok(Recv::Msg(Report::Power { energy })) => {
                        if let Some(e) = energy {
                            *into.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some((e, Instant::now()));
                        }
                    }
                    Ok(Recv::Msg(Report::Memory(sample))) => {
                        let _ = memory.send(sample);
                    }
                    Ok(Recv::Msg(Report::ImageReady { t })) => {
                        if let Err(e) = ready.try_send(t) {
                            tracing::warn!(t, "rank 1 image-ready inbox: {e}");
                            conn.shutdown(Shutdown::Both);
                            break;
                        }
                    }
                    Ok(Recv::Eof) => break,
                    Err(e) => {
                        tracing::warn!("rank 1's control reports stopped: {e:#}");
                        break;
                    }
                }
            }
        })?;
    Ok((samples, ticks))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SamplingParams;
    use crate::vision::MAX_IMAGE_ROWS;
    use std::net::TcpListener;

    fn pair() -> (TcpStream, TcpStream) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let a = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (b, _) = l.accept().unwrap();
        (a, b)
    }

    fn request() -> Request {
        Request {
            id: 9,
            prompt: vec![1, 2, 3, u32::MAX],
            params: SamplingParams {
                temperature: 0.7 + f32::EPSILON,
                top_p: 0.123_456_79,
                seed: u64::MAX - 1,
                max_tokens: 17,
                stop_token_ids: vec![5],
                logprobs: true,
                top_logprobs: 20,
                ignore_eos: false,
            },
            priority: 0,
        }
    }

    /// ACKs use the same writer as power and memory and each reaches its own inbox. Power without a finite
    /// reading keeps the previous one, and the reader ends with the connection.
    #[test]
    fn vision_report_ready_demux() {
        let (a, b) = pair();
        let peer = PeerPower::default();
        let (samples, ready) = read_reports(Conn::new(a).unwrap(), peer.clone()).unwrap();
        let e = |j: f64| Energy {
            joules: j,
            secs: 2.0,
        };
        let readings = std::sync::Mutex::new(
            vec![Some(e(120.5)), None, Some(e(f64::NAN)), Some(e(80.0))].into_iter(),
        );
        let started = Instant::now();
        let b2 = b.try_clone().unwrap();
        let interval = Duration::from_millis(250);
        let reports = write_reports_at_interval(
            b,
            Some(Box::new(move || readings.lock().unwrap().next().flatten())),
            interval,
        )
        .unwrap();
        let sample = MemoryReport {
            id: 21,
            available: 42,
            steady: 41,
            cache: 7,
            prefix_free: 9,
        };
        reports.try_send(Report::Memory(sample)).unwrap();
        assert_eq!(
            samples.recv_timeout(Duration::from_secs(2)).unwrap(),
            sample
        );
        reports.try_send(Report::ImageReady { t: 17 }).unwrap();
        assert_eq!(ready.recv_timeout(Duration::from_secs(2)).unwrap(), 17);
        assert!(matches!(samples.try_recv(), Err(mpsc::TryRecvError::Empty)));
        let latest = |want: f64| {
            let t0 = Instant::now();
            loop {
                if let Some((got, at)) = *peer.lock().unwrap()
                    && got == e(want)
                {
                    return at;
                }
                assert!(
                    t0.elapsed() < Duration::from_secs(10),
                    "no report of {want}"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        let first = latest(120.5);
        assert!(first.duration_since(started) >= interval);
        let second = latest(80.0);
        assert!(second.duration_since(first) >= 3 * interval - Duration::from_millis(50));
        b2.shutdown(Shutdown::Both).unwrap();
        assert_eq!(
            ready.recv_timeout(Duration::from_secs(2)),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
    }

    #[test]
    fn vision_ready_inbox_overflow_closes_connection() {
        let (a, b) = pair();
        let mut leader = Conn::new(a).unwrap();
        let (memory, ready) =
            read_reports(leader.report_reader().unwrap(), PeerPower::default()).unwrap();
        let mut tx = Conn::new(b).unwrap();
        tx.send(&Report::ImageReady { t: 1 }).unwrap();
        tx.send(&Report::ImageReady { t: 2 }).unwrap();
        // Wait for the reader to exit without draining the ACK inbox first.
        let wait = Duration::from_secs(2);
        assert_eq!(
            memory.recv_timeout(wait),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
        assert_eq!(ready.try_recv(), Ok(1));
        assert_eq!(
            ready.recv_timeout(wait),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
        tx.stream.set_read_timeout(Some(wait)).unwrap();
        assert_eq!(tx.recv::<Control>().unwrap(), Recv::Eof);
        drop(leader);
    }

    #[test]
    fn vision_admit_keeps_text_json() {
        let admit = Admit {
            request: request(),
            plan: PrefixPlan::default(),
            throttle: Throttle::default(),
            image_bytes: None,
            images: None,
        };
        let text = serde_json::json!({
            "request": admit.request,
            "plan": admit.plan,
            "throttle": admit.throttle,
        });
        assert_eq!(serde_json::to_value(&admit).unwrap(), text);
        assert_eq!(serde_json::from_value::<Admit>(text).unwrap(), admit);
        let span = ImageSpan {
            start: 1,
            rows: 2,
            identity: [7; 32],
        };
        let marked = Admit {
            image_bytes: Some(ROW_BYTES as u64),
            images: Some(vec![span]),
            ..admit.clone()
        };
        let value = serde_json::to_value(&marked).unwrap();
        assert_eq!(value["image_bytes"], ROW_BYTES);
        assert_eq!(value["images"][0]["start"], 1);
        assert_eq!(serde_json::from_value::<Admit>(value).unwrap(), marked);
        // An image request whose rows are all absent: descriptors only, no frame announced.
        let rowless = Admit {
            images: Some(vec![span]),
            ..admit
        };
        let value = serde_json::to_value(&rowless).unwrap();
        assert!(value.get("image_bytes").is_none());
        assert_eq!(serde_json::from_value::<Admit>(value).unwrap(), rowless);
    }

    #[test]
    fn frames_round_trip_exactly() {
        let (a, b) = pair();
        let mut tx = Conn::new(a).unwrap();
        let mut rx = Conn::new(b).unwrap();
        let tick = |t: u64, work: Work| Tick {
            t,
            digest: u64::MAX - t,
            admit: vec![],
            cancel: vec![],
            work,
            gap_us: 0,
            throttle: Throttle::default(),
            cache_limit: 0,
            ahead: vec![],
        };
        let msgs = vec![
            Control::Hello(Hello::new([1; 32], [2; 32], "rev")),
            Control::Tick(Tick {
                admit: vec![
                    Admit {
                        request: request(),
                        plan: PrefixPlan { tokens: 4096 },
                        throttle: Throttle { watts: Some(120) },
                        image_bytes: None,
                        images: None,
                    },
                    Admit {
                        request: Request {
                            id: 10,
                            ..request()
                        },
                        plan: PrefixPlan::default(),
                        throttle: Throttle::default(),
                        image_bytes: None,
                        images: None,
                    },
                ],
                cancel: vec![3, 4],
                gap_us: u32::MAX,
                throttle: Throttle { watts: Some(90) },
                cache_limit: 0,
                ahead: vec![
                    Ahead {
                        id: 11,
                        tokens: vec![1, 129_279, u32::MAX],
                    },
                    Ahead {
                        id: 12,
                        tokens: vec![],
                    },
                ],
                ..tick(
                    1,
                    Work::Prefill {
                        id: 9,
                        tokens: 0,
                        origin: None,
                    },
                )
            }),
            Control::Tick(tick(2, Work::Decode { ids: vec![9] })),
            Control::Tick(tick(3, Work::Idle)),
            Control::Tick(tick(4, Work::Spec { ids: vec![10, 9] })),
            Control::Tick(tick(5, Work::PrefillBatch { ids: vec![10, 9] })),
            Control::Tick(tick(
                6,
                Work::Prefill {
                    id: 9,
                    tokens: 8192,
                    origin: Some(129_024),
                },
            )),
            Control::SampleMemory {
                id: 11,
                give_back: true,
                trim: 0,
            },
            Control::SampleMemory {
                id: 12,
                give_back: false,
                trim: 12_000_000_000,
            },
            Control::Shutdown,
        ];
        for m in &msgs {
            tx.send(m).unwrap();
        }
        drop(tx);
        for m in &msgs {
            assert_eq!(rx.recv::<Control>().unwrap(), Recv::Msg(m.clone()));
        }
        assert_eq!(rx.recv::<Control>().unwrap(), Recv::Eof);
        // The wire spelling.
        let j = |m: &Control| serde_json::to_string(m).unwrap();
        assert!(
            j(&msgs[1]).contains(r#""plan":{"tokens":4096},"throttle":{"watts":120}}"#),
            "{}",
            j(&msgs[1])
        );
        assert!(
            j(&msgs[1]).contains(r#""ahead":[{"id":11,"tokens":"AQAAAP/4AQD/////"},{"id":12}]"#),
            "{}",
            j(&msgs[1])
        );
        assert_eq!(
            j(&msgs[2]),
            format!(
                r#"{{"Tick":{{"t":2,"digest":{},"admit":[],"cancel":[],"work":{{"Decode":{{"ids":[9]}}}},"gap_us":0,"throttle":{{"watts":null}},"cache_limit":0}}}}"#,
                u64::MAX - 2
            )
        );
        assert!(j(&msgs[1]).contains(r#""work":{"Prefill":{"id":9,"tokens":0}}"#));
        assert!(
            j(&msgs[6]).contains(r#""work":{"Prefill":{"id":9,"tokens":8192,"origin":129024}}"#)
        );
        assert!(j(&msgs[3]).contains(r#""work":"Idle""#));
        assert!(j(&msgs[4]).contains(r#""work":{"Spec":{"ids":[10,9]}}"#));
        assert_eq!(
            j(&msgs[7]),
            r#"{"SampleMemory":{"id":11,"give_back":true,"trim":0}}"#
        );
        // f32 survive bit-exactly.
        let Control::Tick(t) = &msgs[1] else {
            unreachable!()
        };
        let r = &t.admit[0].request;
        let j = serde_json::to_vec(r).unwrap();
        let back: Request = serde_json::from_slice(&j).unwrap();
        assert_eq!(
            back.params.temperature.to_bits(),
            r.params.temperature.to_bits()
        );
        assert_eq!(back.params.top_p.to_bits(), r.params.top_p.to_bits());
    }

    /// The digest is a pinned function of its inputs: order, phase and every counter count.
    #[test]
    fn set_digests_are_stable_and_see_every_field() {
        let d = |t, seqs: &[(u64, PhaseCode, u64, u32, u32)]| {
            seqs.iter()
                .fold(SetDigest::new(t), |d, &(id, p, h, k, r)| {
                    d.seq(id, p, h, k, r)
                })
                .finish()
        };
        // FNV-1a of eight zero bytes.
        assert_eq!(d(0, &[]), 0xa8c7_f832_281a_39c5);
        let base = [
            (7, PhaseCode::Plain, 40, 3, 2),
            (9, PhaseCode::Prefill, 8, 2, 0),
        ];
        let all = [
            d(1, &base),
            d(2, &base),
            d(1, &[base[1], base[0]]),
            d(1, &[(8, PhaseCode::Plain, 40, 3, 2), base[1]]),
            d(1, &[(7, PhaseCode::Spec, 40, 3, 2), base[1]]),
            d(1, &[(7, PhaseCode::Plain, 41, 3, 2), base[1]]),
            d(1, &[(7, PhaseCode::Plain, 40, 4, 2), base[1]]),
            d(1, &[(7, PhaseCode::Plain, 40, 3, 3), base[1]]),
            d(1, &base[..1]),
        ];
        let distinct: std::collections::HashSet<u64> = all.iter().copied().collect();
        assert_eq!(distinct.len(), all.len(), "{all:x?}");
        assert_eq!(d(1, &base), d(1, &base));
        // The token digest of each sequence counts too.
        let mut t = TokenDigest::default();
        let s = |t: TokenDigest| {
            SetDigest::new(1)
                .seq(7, PhaseCode::Plain, 40, 3, 2)
                .tokens(t.get())
                .finish()
        };
        let empty = s(t);
        t.add(5, -0.25);
        let one = s(t);
        let mut u = TokenDigest::default();
        u.add(5, -0.5);
        let mut v = TokenDigest::default();
        v.add(6, -0.25);
        // And the sequences the previous tick ended, with their final token digests.
        let e = |id, t: u64| SetDigest::new(1).ended(id, t).finish();
        let all = [
            empty,
            one,
            s(u),
            s(v),
            d(1, &base[..1]),
            d(1, &[]),
            e(7, u.get()),
            e(7, v.get()),
            e(8, u.get()),
        ];
        let distinct: std::collections::HashSet<u64> = all.iter().copied().collect();
        assert_eq!(distinct.len(), all.len(), "{all:x?}");
    }

    #[test]
    fn recv_reassembles_partial_frames() {
        let (mut a, b) = pair();
        let mut rx = Conn::new(b).unwrap();
        let msg = Control::Tick(Tick {
            t: 1,
            digest: 2,
            admit: vec![],
            cancel: vec![3],
            work: Work::Idle,
            gap_us: 0,
            throttle: Throttle::default(),
            cache_limit: 0,
            ahead: vec![],
        });
        let body = serde_json::to_vec(&msg).unwrap();
        let mut frame = (body.len() as u32).to_be_bytes().to_vec();
        frame.extend_from_slice(&body);
        // Two frames written in three pieces, split inside the length and inside the body.
        let mut two = frame.clone();
        two.extend_from_slice(&frame);
        let writer = std::thread::spawn(move || {
            for part in [&two[..3], &two[3..frame.len() + 5], &two[frame.len() + 5..]] {
                a.write_all(part).unwrap();
                a.flush().unwrap();
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        assert_eq!(rx.recv::<Control>().unwrap(), Recv::Msg(msg.clone()));
        assert_eq!(rx.recv::<Control>().unwrap(), Recv::Msg(msg));
        writer.join().unwrap();
        assert_eq!(rx.recv::<Control>().unwrap(), Recv::Eof);
    }

    #[test]
    fn bad_frames_are_errors() {
        let (mut a, b) = pair();
        let mut rx = Conn::new(b).unwrap();
        a.write_all(&(MAX_FRAME as u32 + 1).to_be_bytes()).unwrap();
        assert!(rx.recv::<Control>().is_err());

        let (mut a, b) = pair();
        let mut rx = Conn::new(b).unwrap();
        a.write_all(&[0, 0, 0, 10, b'{']).unwrap();
        drop(a);
        assert!(rx.recv::<Control>().is_err(), "eof inside a frame");

        let (mut a, b) = pair();
        let mut rx = Conn::new(b).unwrap();
        a.write_all(&[0, 0, 0, 2, b'{', b'}']).unwrap();
        assert!(rx.recv::<Control>().is_err(), "not a Control");
    }

    /// Rows whose bytes depend on their offset and `seed`.
    fn image(rows: u32, seed: u8) -> ProjectedRows {
        let bytes = (0..rows as usize * ROW_BYTES)
            .map(|i| (i as u8).wrapping_mul(31) ^ (i >> 8) as u8 ^ seed)
            .collect();
        ProjectedRows::new(rows, bytes).unwrap()
    }

    /// A bound set from (start, rows, identity byte).
    fn images(ctx_len: u32, list: &[(u32, &ProjectedRows, u8)]) -> ImageSpans {
        let spans = list
            .iter()
            .map(|&(start, r, id)| ImageSpan {
                start,
                rows: r.rows(),
                identity: [id; 32],
            })
            .collect();
        let rows = list.iter().map(|&(_, r, _)| r.clone()).collect();
        ImageSpans::new(ImageLayout::new(ctx_len, spans).unwrap(), rows).unwrap()
    }

    /// Received spans equal the sent ones byte for byte, each in a buffer of exactly its size.
    fn assert_same(got: &ImageSpans, sent: &ImageSpans) {
        assert_eq!(got.layout(), sent.layout());
        for (g, s) in got.rows().iter().zip(sent.rows()) {
            assert_eq!(g.rows(), s.rows());
            assert!(g.bytes() == s.bytes(), "row bytes differ");
            assert_eq!(g.heap_bytes(), g.len());
        }
    }

    /// The frame of request `id` at tick `t`, announced as `rows` rows.
    fn recv_image(rx: &mut Conn, t: u64, id: u64, ctx_len: u32, rows: u32) -> Result<ImageSpans> {
        rx.recv_admitted_image(t, id, ctx_len, u64::from(rows) * ROW_BYTES as u64, |_| {
            Ok(())
        })
    }

    fn idle(t: u64) -> Control {
        Control::Tick(Tick {
            t,
            digest: t,
            admit: vec![],
            cancel: vec![],
            work: Work::Idle,
            gap_us: 0,
            throttle: Throttle::default(),
            cache_limit: 0,
            ahead: vec![],
        })
    }

    /// JSON and image frames interleave on one connection: images over the 64 KiB read chunk, several per frame,
    /// one buffer bound twice, read partly from the bytes a JSON receive buffered ahead.
    #[test]
    fn vision_admitted_frames_interleave_with_json() {
        let (a, b) = pair();
        let mut tx = Conn::new(a).unwrap();
        let mut rx = Conn::new(b).unwrap();
        let (big, small) = (image(7, 1), image(1, 2));
        assert!(big.len() > 64 * 1024);
        let first = images(100, &[(2, &big, 1), (9, &small, 2), (10, &big, 1)]);
        let second = images(20, &[(0, &small, 3)]);
        let Control::Tick(mut tick) = idle(1) else {
            unreachable!()
        };
        for (id, spans) in [(9, &first), (10, &second)] {
            tick.admit.push(Admit {
                request: Request { id, ..request() },
                plan: PrefixPlan::default(),
                throttle: Throttle::default(),
                image_bytes: Some(spans.layout().payload_bytes()),
                images: Some(spans.spans().to_vec()),
            });
        }
        let tick = Control::Tick(tick);
        let sent_tick = tick.clone();
        let (s1, s2) = (first.clone(), second.clone());
        let writer = std::thread::spawn(move || {
            tx.send(&sent_tick).unwrap();
            tx.send_admitted_image(1, 9, &s1).unwrap();
            tx.send_admitted_image(1, 10, &s2).unwrap();
            assert_eq!(tx.stream.write_timeout().unwrap(), None);
            tx.send(&Control::Shutdown).unwrap();
        });
        assert_eq!(rx.recv::<Control>().unwrap(), Recv::Msg(tick));
        for (id, sent) in [(9, &first), (10, &second)] {
            let layout = sent.layout();
            let got = rx
                .recv_admitted_image(1, id, layout.ctx_len(), layout.payload_bytes(), |got| {
                    assert_eq!(got, layout);
                    Ok(())
                })
                .unwrap();
            assert_same(&got, sent);
        }
        assert_eq!(rx.stream.read_timeout().unwrap(), None);
        assert_eq!(rx.recv::<Control>().unwrap(), Recv::Msg(Control::Shutdown));
        writer.join().unwrap();
        assert_eq!(rx.recv::<Control>().unwrap(), Recv::Eof);
    }

    /// A whole image frame already buffered (and the JSON frame after it) is taken from the buffer.
    #[test]
    fn buffered_image_frames_keep_the_next_frame() {
        let (a, b) = pair();
        let mut tx = Conn::new(a).unwrap();
        let mut rx = Conn::new(b).unwrap();
        let one = images(5, &[(3, &image(1, 4), 7)]);
        tx.send(&idle(1)).unwrap();
        tx.send_admitted_image(1, 9, &one).unwrap();
        tx.send(&idle(2)).unwrap();
        drop(tx);
        while !rx.eof {
            rx.fill(usize::MAX, None).unwrap();
        }
        assert_eq!(rx.recv::<Control>().unwrap(), Recv::Msg(idle(1)));
        assert_same(&recv_image(&mut rx, 1, 9, 5, 1).unwrap(), &one);
        assert_eq!(rx.recv::<Control>().unwrap(), Recv::Msg(idle(2)));
        assert_eq!(rx.recv::<Control>().unwrap(), Recv::Eof);
    }

    /// An image frame arriving in pieces split inside the length word, the header, a descriptor and the rows.
    #[test]
    fn image_frames_reassemble_from_pieces() {
        let (mut a, b) = pair();
        let mut rx = Conn::new(b).unwrap();
        let sent = images(40, &[(0, &image(2, 5), 1), (30, &image(3, 6), 2)]);
        let mut bytes = image_frame_head(4, 9, &sent).unwrap();
        let head = bytes.len();
        for r in sent.rows() {
            bytes.extend_from_slice(r.bytes());
        }
        let json = serde_json::to_vec(&Control::Shutdown).unwrap();
        bytes.extend_from_slice(&(json.len() as u32).to_be_bytes());
        bytes.extend_from_slice(&json);
        let cuts = [
            2,
            4 + 10,
            head - 5,
            head + 100,
            head + 2 * ROW_BYTES + 1,
            bytes.len() - 3,
        ];
        let writer = std::thread::spawn(move || {
            let mut at = 0;
            for cut in cuts.into_iter().chain([bytes.len()]) {
                a.write_all(&bytes[at..cut]).unwrap();
                a.flush().unwrap();
                at = cut;
                std::thread::sleep(Duration::from_millis(10));
            }
        });
        assert_same(&recv_image(&mut rx, 4, 9, 40, 5).unwrap(), &sent);
        assert_eq!(rx.recv::<Control>().unwrap(), Recv::Msg(Control::Shutdown));
        writer.join().unwrap();
    }

    /// The text frames' bytes are what they were: a 4-byte length without the image mark, then JSON.
    #[test]
    fn json_frames_are_unchanged() {
        let (a, mut b) = pair();
        let mut tx = Conn::new(a).unwrap();
        tx.send(&Control::Shutdown).unwrap();
        drop(tx);
        let mut got = Vec::new();
        b.read_to_end(&mut got).unwrap();
        assert_eq!(got, b"\0\0\0\x0a\"Shutdown\"");
    }

    /// A raw image frame: `count` as given, descriptors (start, rows), and the body length `len` (None: what the
    /// descriptors need), with that many row bytes after the descriptors (up to the length).
    fn raw_frame(ctx_len: u32, count: u32, descs: &[(u32, u32)], len: Option<usize>) -> Vec<u8> {
        let rows: usize = descs.iter().map(|&(_, r)| r as usize).sum();
        let need = IMAGE_FRAME_HEADER + descs.len() * IMAGE_SPAN_BYTES + rows * ROW_BYTES;
        let len = len.unwrap_or(need);
        let mut f = (IMAGE_FRAME_MARK | len as u32).to_be_bytes().to_vec();
        f.extend_from_slice(b"LIMG");
        f.extend_from_slice(&1u64.to_be_bytes());
        f.extend_from_slice(&9u64.to_be_bytes());
        f.extend_from_slice(&ctx_len.to_be_bytes());
        f.extend_from_slice(&count.to_be_bytes());
        for &(start, rows) in descs {
            f.extend_from_slice(&start.to_be_bytes());
            f.extend_from_slice(&rows.to_be_bytes());
            f.extend_from_slice(&[0; 32]);
        }
        f.resize(4 + len.min(need), 0);
        f
    }

    #[test]
    fn vision_admit_checks_expected_layout_before_payload() {
        fn refusal(
            prefix: &[u8],
            bytes: u64,
            guard: impl FnOnce(&ImageLayout) -> Result<()>,
        ) -> String {
            let (mut a, b) = pair();
            let mut rx = Conn::new(b).unwrap();
            a.write_all(prefix).unwrap();
            // Keep the write side open but send no rows. A later rejection would report a timeout instead.
            let got = rx.recv_admitted_image(1, 9, 300, bytes, guard).unwrap_err();
            a.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            assert_eq!(
                a.read(&mut [0]).unwrap(),
                0,
                "bad image frame must close the connection"
            );
            format!("{got:#}")
        }
        let row_bytes = ROW_BYTES as u64;
        let mut f = raw_frame(300, 1, &[(3, 2)], None);
        let never = |_: &ImageLayout| panic!("guard called for invalid image frame");
        assert!(refusal(&f[..4], row_bytes, never).contains("cannot hold an announced payload"));
        f[16..24].copy_from_slice(&10u64.to_be_bytes());
        assert!(refusal(&f[..4 + IMAGE_FRAME_HEADER], 2 * row_bytes, never).contains("request 10"));
        f[16..24].copy_from_slice(&9u64.to_be_bytes());
        let error = refusal(
            &f[..4 + IMAGE_FRAME_HEADER + IMAGE_SPAN_BYTES],
            2 * row_bytes,
            |l| {
                assert_eq!(l.spans()[0].start, 3);
                bail!("image span does not match the prompt")
            },
        );
        assert!(error.contains("image span does not match the prompt"));

        // A length check alone is insufficient: one missing row is exactly 256 extra descriptors' worth of bytes.
        let descs = (0..257).map(|i| (i, 1)).collect::<Vec<_>>();
        let f = raw_frame(300, 257, &descs, None);
        let head = 4 + IMAGE_FRAME_HEADER + 257 * IMAGE_SPAN_BYTES;
        assert!(refusal(&f[..head], 258 * row_bytes, never).contains("layout holds"));
    }

    /// What receiving `bytes`, then end of stream, as request 9's image frame of `rows` rows at tick 1 (bound 100)
    /// says.
    fn refusal(bytes: &[u8], rows: u32) -> String {
        let (mut a, b) = pair();
        let mut rx = Conn::new(b).unwrap();
        let bytes = bytes.to_vec();
        // A writer thread: a frame larger than the socket buffers waits for the reader, which may stop early.
        let writer = std::thread::spawn(move || {
            let _ = a.write_all(&bytes);
        });
        let got = format!("{:#}", recv_image(&mut rx, 1, 9, 100, rows).unwrap_err());
        drop(rx);
        writer.join().unwrap();
        got
    }

    #[test]
    fn raw_frames_match_what_send_writes() {
        let sent = images(100, &[(3, &image(2, 0), 0)]);
        let mut ours = image_frame_head(1, 9, &sent).unwrap();
        ours.extend_from_slice(sent.rows()[0].bytes());
        let theirs = raw_frame(100, 1, &[(3, 2)], None);
        assert_eq!(
            &ours[..ours.len() - 2 * ROW_BYTES],
            &theirs[..theirs.len() - 2 * ROW_BYTES]
        );
        assert_eq!(ours.len(), theirs.len());
    }

    /// Anything but the expected, well-formed image frame is an error, decided before rows are allocated where
    /// the header or descriptors are wrong.
    #[test]
    fn bad_image_frames_are_errors() {
        let ok = raw_frame(100, 1, &[(3, 2)], None);
        let patch = |at: usize, with: &[u8]| {
            let mut f = ok.clone();
            f[at..at + with.len()].copy_from_slice(with);
            f
        };
        // Of an announced two rows.
        let cases: Vec<(Vec<u8>, &str)> = vec![
            // Missing or partial.
            (vec![], "closed inside a frame"),
            (ok[..3].to_vec(), "closed inside a frame"),
            (ok[..4 + 20].to_vec(), "closed inside a frame"),
            (ok[..ok.len() - 1].to_vec(), "closed inside a frame"),
            // A JSON frame where an image is expected.
            (
                [&[0, 0, 0, 10][..], b"\"Shutdown\""].concat(),
                "got a JSON frame",
            ),
            // Wrong kind or association.
            (patch(4, b"LIMH"), "bad magic"),
            (patch(8, &2u64.to_be_bytes()), "got tick 2"),
            (patch(16, &10u64.to_be_bytes()), "request 10"),
            (patch(24, &99u32.to_be_bytes()), "context 99"),
            // Impossible lengths and counts.
            (
                patch(0, &(IMAGE_FRAME_MARK | 10).to_be_bytes()),
                "body of 10 bytes",
            ),
            (
                patch(
                    0,
                    &(IMAGE_FRAME_MARK | (MAX_FRAME as u32 + 1)).to_be_bytes(),
                ),
                "body of",
            ),
            (patch(0, &u32::MAX.to_be_bytes()), "body of"),
            (patch(28, &0u32.to_be_bytes()), "0 spans"),
            (patch(28, &u32::MAX.to_be_bytes()), "4294967295 spans"),
            (patch(28, &3u32.to_be_bytes()), "3 spans"),
            (
                raw_frame(100, 1, &[(3, 2)], Some(ok.len() - 4 + 1)),
                "its spans need",
            ),
            (
                raw_frame(
                    100,
                    2,
                    &[(3, 1), (4, 1)],
                    Some(ok.len() - 4 + IMAGE_SPAN_BYTES + 1),
                ),
                "cannot hold an announced payload",
            ),
            // Bad layouts.
            (raw_frame(100, 1, &[(99, 2)], None), "past the context"),
        ];
        let other_rows: Vec<(Vec<u8>, u32, &str)> = vec![
            (
                raw_frame(
                    100,
                    2,
                    &[(3, 1), (4, 2)],
                    Some(IMAGE_FRAME_HEADER + 2 * IMAGE_SPAN_BYTES + 3 * ROW_BYTES + 1),
                ),
                3,
                "its spans need",
            ),
            (raw_frame(100, 2, &[(3, 2), (4, 1)], None), 3, "before"),
            (
                raw_frame(
                    100,
                    1,
                    &[(3, 0)],
                    Some(IMAGE_FRAME_HEADER + IMAGE_SPAN_BYTES + ROW_BYTES),
                ),
                1,
                "zero rows",
            ),
            (
                raw_frame(2000, 1, &[(0, MAX_IMAGE_ROWS + 1)], None),
                MAX_IMAGE_ROWS + 1,
                "context 2000",
            ),
        ];
        let cases = cases.into_iter().map(|(bytes, want)| (bytes, 2, want));
        for (bytes, rows, want) in cases.chain(other_rows) {
            let got = refusal(&bytes, rows);
            assert!(got.contains(want), "want {want:?}, got {got:?}");
        }
        // The per-image cap is checked from the descriptor.
        let (mut a, b) = pair();
        let mut rx = Conn::new(b).unwrap();
        let head = 4 + IMAGE_FRAME_HEADER + IMAGE_SPAN_BYTES;
        a.write_all(&raw_frame(2000, 1, &[(0, MAX_IMAGE_ROWS + 1)], None)[..head])
            .unwrap();
        let got = format!(
            "{:#}",
            recv_image(&mut rx, 1, 9, 2000, MAX_IMAGE_ROWS + 1).unwrap_err()
        );
        assert!(got.contains("more than 1024"), "{got}");
        // An image frame where JSON is expected.
        let (mut a, b) = pair();
        let mut rx = Conn::new(b).unwrap();
        a.write_all(&ok).unwrap();
        assert!(rx.recv::<Control>().is_err());
    }

    /// The receive fails on a frame for an earlier tick or another request, the way a stale or reordered image
    /// would arrive, without waiting for its rows.
    #[test]
    fn stale_image_frames_are_errors() {
        let sent = images(100, &[(3, &image(2, 0), 0)]);
        for (t, id, ctx) in [(2, 9, 100), (1, 8, 100), (1, 9, 101)] {
            let (a, b) = pair();
            let mut tx = Conn::new(a).unwrap();
            let mut rx = Conn::new(b).unwrap();
            tx.send_admitted_image(1, 9, &sent).unwrap();
            let got = format!("{:#}", recv_image(&mut rx, t, id, ctx, 2).unwrap_err());
            assert!(got.contains("got tick 1, request 9, context 100"), "{got}");
        }
    }
}
