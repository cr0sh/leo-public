//! Rank 0's observability of a running sequence: its `engine` span, rank 0's part of its `requests` row, and
//! its `decode_blocks` and `stream_segments` rows, built from the engine's per-sequence callbacks. Rank 1 writes no
//! rows.
//!
//! Decode blocks: every [`BLOCK_TOKENS`] reported tokens, plus the final partial block. A block's wall time runs
//! from the previous block's last token (block 0: the sequence's first decode tick, so it holds the first step) to
//! its own last token; `ctx_start` / `ctx_end` are the prompt plus the tokens reported before / by its end. Under
//! interleaving the wall time includes the other sequences' ticks: the rates are per stream.
//!
//! DSpark cycles (after [`DecodeObs::spec_started`]): each decode tick of the sequence runs one cycle, so the tokens
//! reported between two of its ticks are one cycle's, `accepted + 1` of them. Depth `k` accepted ⇔ `accepted ≥ k`.
//! A cycle counts in the block that holds its last token. The request's last cycle ends with a stop or
//! `max_tokens`, which may have cut it: it counts in `cut_cycles` only, never in `cycles` / `accepted` / the
//! depth histogram (a cancel ends at a tick boundary, so it leaves no open cycle). `mean_per_cycle` is tokens per
//! complete cycle, `accepted / cycles + 1` (as `leo-rank bench`).
//!
//! Stream segments: the decode speed a stream experiences, by the load it ran under (module `load`: tick
//! boundaries, the load key). The stream's rate clock starts at the end of its first-token tick (the tick that
//! reports its first token: a plain stream's second decode tick, a DSpark stream's first cycle); that tick's tokens
//! are in no segment. From then on, at each tick boundary ([`DecodeObs::boundary`]) its open segment closes when
//! the key changes (`change`, and the next opens there), when it reaches [`SEGMENT_CUT`] or [`BLOCK_TOKENS`]
//! tokens (`limit`, and the next opens there with the same key), or when the tick cancels the stream (`cancel`, at
//! that boundary); the stream's end closes it (`finish`, at the end). A segment holds the tokens reported in its
//! ticks' intervals, its decode ticks and their widths (rows of the unit), and the wall time of prefill ticks
//! inside it. At the end the request's row gets the stream-time-weighted mean, the min and the max of its segments'
//! live streams and their summed prefill time; all None when it wrote no segment (0 or 1 token, a cancel before its
//! clock started).
//!
//! Cost: per reported token a counter and a compare; `Instant::now` at the decode's start, its first token and
//! block edges only; one row per block. Per tick boundary a compare per decoding stream; one row per segment.

use std::time::{Duration, Instant};

use leo_obs::request::Ctx;
use leo_obs::rows::{self, DecodeBlockRow, StreamSegmentRow};
use tracing::Span;

use crate::Request;
use crate::load::{ClosedTick, Key, ms, wall_at};

/// Generated tokens per `decode_blocks` row (a request's last block may hold fewer), and the most a stream segment
/// holds before its cut.
pub const BLOCK_TOKENS: u32 = 128;

/// The longest a stream segment runs before its cut (it closes at the first boundary past it).
pub(crate) const SEGMENT_CUT: Duration = Duration::from_millis(2000);

/// Rank 0's `engine` span of request `id`, under the request's span when it has a context, built when the request
/// joins the set of running sequences: records the time it waited in the queue since `queued` (`memory_wait` of it for
/// memory, which its row has already), the power target it starts under and `concurrency` (the set's size with it) in its
/// row, and samples resources (`request_start`). It carries the request's `throttle` and `priority`.
pub(crate) fn engine_span(
    ctx: Option<&Ctx>,
    id: u64,
    queued: Instant,
    memory_wait: Duration,
    throttle: Option<u16>,
    concurrency: u32,
    priority: i32,
) -> Span {
    let throttle = leo_obs::throttle_label(throttle);
    let Some(ctx) = ctx else {
        return tracing::info_span!("engine", request_id = id, throttle = %throttle, concurrency, priority);
    };
    let request_id = crate::request_id(id);
    let queue_ms = ms(queued.elapsed());
    let memory_wait_ms = ms(memory_wait);
    ctx.update(|r| {
        r.queue_ms = queue_ms;
        r.concurrency = concurrency;
        r.throttle.clone_from(&throttle);
        if r.request_id.is_empty() {
            r.request_id = request_id.clone();
        }
    });
    leo_obs::resources::sample_now("request_start", &request_id);
    tracing::info_span!(parent: ctx.span(), "engine", request_id, queue_ms, memory_wait_ms, throttle = %throttle, concurrency, priority)
}

/// A sequence ended: sample resources with the live KV estimate it still counts in.
pub(crate) fn request_end(ctx: Option<&Ctx>, id: u64) {
    if ctx.is_some() {
        leo_obs::resources::sample_now("request_end", &crate::request_id(id));
    }
}

/// Rank 1's `engine` span of request `id`: a root, carrying the request id and the throttle rank 0's spans carry.
pub(crate) fn follower_span(id: u64, throttle: Option<u16>) -> Span {
    tracing::info_span!(
        "engine",
        request_id = crate::request_id(id),
        rank = 1,
        throttle = %leo_obs::throttle_label(throttle)
    )
}

/// The `decode` span of a request (both ranks). Its aggregates are recorded once, at the end: `tokens` on both
/// ranks, the rest on rank 0 for a request with a context ([`DecodeObs::finish`]); nothing per step.
pub(crate) fn decode_span(throttle: &str) -> Span {
    use tracing::field::Empty;
    tracing::info_span!(
        "decode",
        throttle,
        tokens = Empty,
        decode_ms = Empty,
        tok_s = Empty,
        cycles = Empty,
        accepted = Empty,
        mean_per_cycle = Empty,
        accepted_by_depth = Empty,
        cut_cycles = Empty,
    )
}

/// DSpark cycle counts.
#[derive(Default)]
struct Accept {
    cycles: u32,
    accepted: u32,
    /// Element `k − 1`: cycles that accepted draft `k`.
    by_depth: Vec<u32>,
    cut: u32,
}

impl Accept {
    /// A complete cycle that emitted `tokens` (≥ 1).
    fn add(&mut self, tokens: u32) {
        let m = tokens.saturating_sub(1);
        self.cycles += 1;
        self.accepted += m;
        if self.by_depth.len() < m as usize {
            self.by_depth.resize(m as usize, 0);
        }
        for d in &mut self.by_depth[..m as usize] {
            *d += 1;
        }
    }

    fn mean(&self) -> Option<f64> {
        (self.cycles > 0).then(|| f64::from(self.accepted) / f64::from(self.cycles) + 1.0)
    }
}

/// A stream's rate clock (module doc, "Stream segments").
enum Clock {
    /// No token reported yet.
    Before,
    /// The current tick reported its first token: the clock starts at the next boundary.
    Startup,
    Open(Segment),
    /// Cancelled: no more segments.
    Stopped,
}

/// An open stream segment.
struct Segment {
    start: Instant,
    key: Key,
    ctx_start: u32,
    tokens: u32,
    ticks: u32,
    width_sum: u32,
    prefill_ms: f64,
}

/// The request's segments so far, for its row.
#[derive(Default)]
struct Streams {
    segs: u32,
    wall_ms: f64,
    /// Σ live streams × wall_ms, and Σ live streams (for zero walls).
    weighted: f64,
    plain: f64,
    min: u16,
    max: u16,
    prefill_ms: f64,
}

/// One request's decode accounting on rank 0 (module doc).
pub(crate) struct DecodeObs {
    ctx: Ctx,
    request_id: String,
    decode_mode: String,
    /// The request's throttle label.
    throttle: String,
    sampled: bool,
    prompt: u32,
    /// The sequence's first decode tick.
    start: Option<Instant>,
    first_step_ms: Option<f64>,
    /// Its decode is speculative (it counts cycles, and its rows carry them).
    spec: bool,
    /// Tokens reported so far.
    tokens: u32,
    /// Tokens reported since the last cycle boundary.
    cycle_tokens: u32,
    block: u32,
    /// The current block's first token index and start.
    block_start: (u32, Instant),
    /// Spec only: the current block is full, at this instant; it is written once the cycle holding its last token
    /// has ended.
    edge: Option<Instant>,
    blk: Accept,
    total: Accept,
    clock: Clock,
    streams: Streams,
}

impl DecodeObs {
    pub(crate) fn new(ctx: &Ctx, req: &Request, throttle: Option<u16>) -> DecodeObs {
        let (mut request_id, mut decode_mode) = (String::new(), String::new());
        ctx.update(|r| {
            request_id = r.request_id.clone();
            decode_mode = r.decode_mode.clone();
        });
        DecodeObs {
            ctx: ctx.clone(),
            request_id,
            decode_mode,
            throttle: leo_obs::throttle_label(throttle),
            sampled: req.params.temperature > 0.0,
            prompt: req.prompt.len() as u32,
            start: None,
            first_step_ms: None,
            spec: false,
            tokens: 0,
            cycle_tokens: 0,
            block: 0,
            block_start: (0, Instant::now()),
            edge: None,
            blk: Accept::default(),
            total: Accept::default(),
            clock: Clock::Before,
            streams: Streams::default(),
        }
    }

    /// Before every decode tick of the sequence (a step, or a cycle) with the unit's `rows`, and once more with 0
    /// when it is cancelled (not a tick).
    pub(crate) fn before_step(&mut self, rows: u32) {
        if self.start.is_none() {
            let now = Instant::now();
            self.start = Some(now);
            self.block_start = (0, now);
        } else if self.spec {
            self.cycle_end(false);
        }
        if let Clock::Open(s) = &mut self.clock
            && rows > 0
        {
            s.ticks += 1;
            s.width_sum += rows;
        }
    }

    /// A tick boundary at `now` (module `load`): `closed` is the tick whose interval it ends, `next` the key of the
    /// tick it starts while the stream decodes in it (None: the tick cancels the stream, or it is not decoding).
    pub(crate) fn boundary(&mut self, now: Instant, closed: Option<ClosedTick>, next: Option<Key>) {
        if let (Clock::Open(s), Some(c)) = (&mut self.clock, closed)
            && c.prefill
        {
            s.prefill_ms += c.ms;
        }
        let reopen = match (&self.clock, next) {
            (Clock::Before | Clock::Stopped, _) => return,
            (Clock::Startup, Some(key)) => Some(key),
            (Clock::Startup, None) => None,
            (Clock::Open(_), None) => {
                self.close_segment(now, "cancel");
                None
            }
            (Clock::Open(s), Some(key)) if s.key != key => {
                self.close_segment(now, "change");
                Some(key)
            }
            (Clock::Open(s), Some(key)) => {
                if now.saturating_duration_since(s.start) < SEGMENT_CUT && s.tokens < BLOCK_TOKENS {
                    return;
                }
                self.close_segment(now, "limit");
                Some(key)
            }
        };
        self.clock = match reopen {
            Some(key) => Clock::Open(Segment {
                start: now,
                key,
                ctx_start: self.prompt + self.tokens,
                tokens: 0,
                ticks: 0,
                width_sum: 0,
                prefill_ms: 0.0,
            }),
            None => Clock::Stopped,
        };
    }

    /// Writes the open segment, ending at `end`, closed by `by`.
    fn close_segment(&mut self, end: Instant, by: &str) {
        let Clock::Open(s) = std::mem::replace(&mut self.clock, Clock::Stopped) else {
            return;
        };
        let wall = end.saturating_duration_since(s.start);
        let st = &mut self.streams;
        let n = s.key.decoding;
        (st.min, st.max) = if st.segs == 0 {
            (n, n)
        } else {
            (st.min.min(n), st.max.max(n))
        };
        st.segs += 1;
        st.wall_ms += ms(wall);
        st.weighted += f64::from(n) * ms(wall);
        st.plain += f64::from(n);
        st.prefill_ms += s.prefill_ms;
        rows::push(StreamSegmentRow {
            at: Some(wall_at(end)),
            request_id: self.request_id.clone(),
            seg: st.segs - 1,
            decoding: n,
            prefilling: s.key.prefilling,
            ctx_start: s.ctx_start,
            tokens: s.tokens,
            wall_ms: ms(wall),
            tok_s: if wall.is_zero() {
                0.0
            } else {
                f64::from(s.tokens) / wall.as_secs_f64()
            },
            ticks: s.ticks,
            width_sum: s.width_sum,
            prefill_ms: s.prefill_ms,
            closed_by: by.to_string(),
            decode_mode: self.decode_mode.clone(),
            sampled: self.sampled,
            throttle: leo_obs::throttle_label(s.key.throttle),
            ..Default::default()
        });
    }

    /// The decode is speculative (DSpark): count cycles.
    pub(crate) fn spec_started(&mut self) {
        self.spec = true;
    }

    /// A token was reported.
    pub(crate) fn token(&mut self) {
        self.tokens += 1;
        self.cycle_tokens += 1;
        match &mut self.clock {
            Clock::Before => self.clock = Clock::Startup,
            Clock::Open(s) => s.tokens += 1,
            Clock::Startup | Clock::Stopped => {}
        }
        if self.tokens == 1
            && let Some(s) = self.start
        {
            self.first_step_ms = Some(ms(s.elapsed()));
        }
        if self.tokens - self.block_start.0 == BLOCK_TOKENS {
            let now = Instant::now();
            if self.spec {
                self.edge = Some(now);
            } else {
                self.push_block(self.tokens, now);
            }
        }
    }

    /// A cycle boundary: the tokens since the last one were one cycle's; `cut` for the request's last cycle.
    fn cycle_end(&mut self, cut: bool) {
        let n = std::mem::take(&mut self.cycle_tokens);
        if n == 0 {
            return;
        }
        let full_end = self.block_start.0 + BLOCK_TOKENS;
        // A full block whose last token is not this cycle's: the cycle ends in the next block.
        if let Some(edge) = self.edge
            && self.tokens != full_end
        {
            self.edge = None;
            self.push_block(full_end, edge);
        }
        if cut {
            self.blk.cut += 1;
            self.total.cut += 1;
        } else {
            self.blk.add(n);
            self.total.add(n);
        }
        if let Some(edge) = self.edge.take() {
            self.push_block(full_end, edge);
        }
    }

    /// Write the current block, ending after token `end` (exclusive index) at `at`.
    fn push_block(&mut self, end: u32, at: Instant) {
        let (start, t0) = self.block_start;
        let wall = at.saturating_duration_since(t0);
        let tokens = end - start;
        let blk = std::mem::take(&mut self.blk);
        let spec = self.spec;
        rows::push(DecodeBlockRow {
            request_id: self.request_id.clone(),
            block: self.block,
            ctx_start: self.prompt + start,
            ctx_end: self.prompt + end,
            tokens,
            wall_ms: ms(wall),
            tok_s: if wall.is_zero() {
                0.0
            } else {
                f64::from(tokens) / wall.as_secs_f64()
            },
            decode_mode: self.decode_mode.clone(),
            sampled: self.sampled,
            cycles: spec.then_some(blk.cycles),
            accepted: spec.then_some(blk.accepted),
            mean_per_cycle: blk.mean(),
            accepted_by_depth: blk.by_depth,
            cut_cycles: blk.cut,
            throttle: self.throttle.clone(),
            ..Default::default()
        });
        self.block += 1;
        self.block_start = (end, at);
    }

    /// The decode ended: the last cycle (cut), the last block, the last segment, the request's totals into its row
    /// and onto `span` (its `decode` span: wall time and tok/s from the first decode tick, DSpark counts).
    pub(crate) fn finish(self, span: &Span) {
        self.finish_at(span, Instant::now());
    }

    /// [`DecodeObs::finish`] at `now`.
    pub(crate) fn finish_at(mut self, span: &Span, now: Instant) {
        self.close_segment(now, "finish");
        if self.spec {
            self.cycle_end(true);
        }
        if let Some(edge) = self.edge.take() {
            self.push_block(self.block_start.0 + BLOCK_TOKENS, edge);
        }
        if self.tokens > self.block_start.0 {
            self.push_block(self.tokens, now);
        }
        let t = std::mem::take(&mut self.total);
        let (spec, first) = (self.spec, self.first_step_ms);
        if let Some(start) = self.start {
            let wall = now.saturating_duration_since(start);
            span.record("decode_ms", ms(wall));
            if !wall.is_zero() {
                span.record("tok_s", f64::from(self.tokens) / wall.as_secs_f64());
            }
        }
        if spec {
            span.record("cycles", t.cycles);
            span.record("accepted", t.accepted);
            if let Some(m) = t.mean() {
                span.record("mean_per_cycle", m);
            }
            span.record("accepted_by_depth", format!("{:?}", t.by_depth).as_str());
            span.record("cut_cycles", t.cut);
        }
        let st = std::mem::take(&mut self.streams);
        self.ctx.update(|r| {
            r.first_step_ms = first;
            if spec {
                r.cycles = Some(t.cycles);
                r.accepted = Some(t.accepted);
                r.mean_per_cycle = t.mean();
                r.accepted_by_depth = t.by_depth;
            }
            if st.segs > 0 {
                r.streams_mean = Some(if st.wall_ms > 0.0 {
                    st.weighted / st.wall_ms
                } else {
                    st.plain / f64::from(st.segs)
                });
                r.streams_min = Some(st.min);
                r.streams_max = Some(st.max);
                r.competing_prefill_ms = Some(st.prefill_ms);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SamplingParams;
    use crate::load::{Meter, TickLoad, Unit};

    fn request(prompt: usize, temperature: f32) -> Request {
        Request {
            id: 1,
            prompt: vec![1; prompt],
            params: SamplingParams {
                temperature,
                top_p: 1.0,
                seed: 0,
                max_tokens: 10_000,
                stop_token_ids: vec![],
                logprobs: false,
                top_logprobs: 0,
                ignore_eos: true,
            },
            priority: 0,
        }
    }

    /// A request's context and decode accounting, its rows filed under `id`.
    fn stream(id: &str, prompt: usize) -> (Ctx, DecodeObs) {
        let ctx = Ctx::new(Span::none(), "test");
        ctx.update(|r| r.request_id = id.to_string());
        let o = DecodeObs::new(&ctx, &request(prompt, 1.0), None);
        (ctx, o)
    }

    fn key(decoding: u16, prefilling: u16) -> Option<Key> {
        Some(Key {
            decoding,
            prefilling,
            throttle: None,
        })
    }

    const MS: Duration = Duration::from_millis(1);

    /// Synthetic ticks, as the leader runs them: a boundary for every stream, then the tick's work.
    struct Sim {
        now: Instant,
        prev: Option<ClosedTick>,
    }

    impl Sim {
        fn new() -> Sim {
            Sim {
                now: Instant::now(),
                prev: None,
            }
        }

        /// A tick of `len` with the streams' `keys`, decoding `(stream, tokens)` in one unit (none: a prefill tick).
        fn tick(
            &mut self,
            streams: &mut [&mut DecodeObs],
            keys: &[Option<Key>],
            decode: &[(usize, u32)],
            len: Duration,
        ) {
            for (o, &k) in streams.iter_mut().zip(keys) {
                o.boundary(self.now, self.prev, k);
            }
            for &(i, tokens) in decode {
                streams[i].before_step(decode.len() as u32);
                (0..tokens).for_each(|_| streams[i].token());
            }
            self.prev = Some(ClosedTick {
                ms: ms(len),
                prefill: decode.is_empty(),
            });
            self.now += len;
        }
    }

    fn rows_of(all: &[leo_obs::rows::Captured], table: &str, id: &str) -> Vec<serde_json::Value> {
        all.iter()
            .filter(|c| c.table == table && c.row["request_id"] == id)
            .map(|c| c.row.clone())
            .collect()
    }

    fn num(v: &serde_json::Value) -> f64 {
        v.as_f64().unwrap()
    }

    /// Two streams with known tokens and times: a join splits the first stream's segment at the boundary where its
    /// load changes (a prefill tick between, then two live streams), each segment's rate is exact, and the request
    /// rows get the time-weighted live streams.
    #[test]
    fn segments_split_where_the_load_changes_and_rates_are_exact() {
        let cap = leo_obs::rows::capture();
        let (ca, mut a) = stream("obs-seg-a", 100);
        let (cb, mut b) = stream("obs-seg-b", 50);
        let mut sim = Sim::new();
        let mut s = [&mut a, &mut b];
        let alone = [key(1, 0), None];
        // A alone: its lookahead tick, its first-token tick, then four ticks in its first segment.
        sim.tick(&mut s, &alone, &[(0, 0)], 10 * MS);
        sim.tick(&mut s, &alone, &[(0, 1)], 10 * MS);
        for _ in 0..4 {
            sim.tick(&mut s, &alone, &[(0, 1)], 10 * MS);
        }
        // B is admitted and prefills (30 ms) beside A.
        sim.tick(&mut s, &[key(1, 1), None], &[], 30 * MS);
        // Both decode, taking turns: B's lookahead tick, then its first token at its second tick.
        let both = [key(2, 0), key(2, 0)];
        for i in 0..8 {
            let who = i % 2;
            let tokens = u32::from(!(who == 1 && i == 1));
            sim.tick(&mut s, &both, &[(who, tokens)], 10 * MS);
        }
        let end = sim.now;
        a.finish_at(&Span::none(), end);
        b.finish_at(&Span::none(), end);
        drop((ca, cb));
        let all = cap.take();

        let segs = rows_of(&all, "stream_segments", "obs-seg-a");
        let got: Vec<_> = segs
            .iter()
            .map(|r| {
                (
                    r["decoding"].as_u64().unwrap(),
                    r["prefilling"].as_u64().unwrap(),
                    r["tokens"].as_u64().unwrap(),
                    num(&r["wall_ms"]),
                    num(&r["tok_s"]),
                    r["closed_by"].as_str().unwrap().to_string(),
                )
            })
            .collect();
        let want = [
            (1, 0, 4, 40.0, 100.0, "change"),
            (1, 1, 0, 30.0, 0.0, "change"),
            (2, 0, 4, 80.0, 50.0, "finish"),
        ];
        assert_eq!(got.len(), want.len(), "{segs:?}");
        for (g, w) in got.iter().zip(want) {
            assert_eq!((g.0, g.1, g.2, g.5.as_str()), (w.0, w.1, w.2, w.5), "{g:?}");
            assert!(
                (g.3 - w.3).abs() < 1e-6 && (g.4 - w.4).abs() < 1e-6,
                "{g:?}"
            );
        }
        // Ctx: prompt + the first token; the prefill tick inside the second segment; the widths and seg numbers.
        assert_eq!(segs[0]["ctx_start"], 101);
        assert_eq!(
            (num(&segs[1]["prefill_ms"]), num(&segs[2]["prefill_ms"])),
            (30.0, 0.0)
        );
        assert_eq!(
            (&segs[2]["ticks"], &segs[2]["width_sum"]),
            (&4.into(), &4.into())
        );
        assert_eq!(
            segs.iter()
                .map(|r| r["seg"].as_u64().unwrap())
                .collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert!(
            segs.iter()
                .all(|r| r["sampled"] == true && r["at"].is_string())
        );

        let b_segs = rows_of(&all, "stream_segments", "obs-seg-b");
        assert_eq!(b_segs.len(), 1, "{b_segs:?}");
        assert_eq!(
            (&b_segs[0]["tokens"], &b_segs[0]["ctx_start"]),
            (&2.into(), &51.into())
        );
        assert_eq!(
            (num(&b_segs[0]["wall_ms"]), num(&b_segs[0]["tok_s"])),
            (40.0, 50.0)
        );

        let ra = &rows_of(&all, "requests", "obs-seg-a")[0];
        assert!(
            (num(&ra["streams_mean"]) - 230.0 / 150.0).abs() < 1e-9,
            "{ra}"
        );
        assert_eq!(
            (&ra["streams_min"], &ra["streams_max"]),
            (&1.into(), &2.into())
        );
        assert_eq!(num(&ra["competing_prefill_ms"]), 30.0);
        let rb = &rows_of(&all, "requests", "obs-seg-b")[0];
        assert_eq!(
            (num(&rb["streams_mean"]), num(&rb["competing_prefill_ms"])),
            (2.0, 0.0)
        );
    }

    /// The first-token tick's tokens are in no segment (a DSpark first cycle of 3); a request that reports one token
    /// writes no segment and leaves its live streams unknown (null), as does one cancelled before its clock started.
    #[test]
    fn the_rate_clock_starts_after_the_first_token_tick() {
        let cap = leo_obs::rows::capture();
        let mut sim = Sim::new();
        let (c1, mut spec) = stream("obs-first-spec", 10);
        let (c2, mut one) = stream("obs-first-one", 10);
        let (c3, mut cancelled) = stream("obs-first-cancel", 10);
        let k = [key(3, 0); 3];
        // DSpark: the first cycle reports 3 tokens, the next two cycles 2 each.
        let mut s = [&mut spec, &mut one, &mut cancelled];
        s[0].before_step(1);
        s[0].spec_started();
        (0..3).for_each(|_| s[0].token());
        sim.prev = Some(ClosedTick {
            ms: 10.0,
            prefill: false,
        });
        sim.now += 10 * MS;
        sim.tick(&mut s, &k, &[(0, 2)], 10 * MS);
        sim.tick(&mut s, &k, &[(1, 1)], 10 * MS);
        sim.tick(&mut s, &k, &[(0, 2)], 10 * MS);
        sim.tick(&mut s, &k, &[(2, 1)], 10 * MS);
        // The third stream is cancelled at the next boundary, in its startup state.
        sim.tick(&mut s, &[key(2, 0), key(2, 0), None], &[(1, 0)], 10 * MS);
        cancelled.before_step(0);
        let end = sim.now;
        spec.finish_at(&Span::none(), end);
        cancelled.finish_at(&Span::none(), end);
        // The one-token stream ends inside its first-token tick.
        let (c4, mut single) = stream("obs-first-single", 10);
        single.before_step(1);
        single.token();
        single.finish_at(&Span::none(), end);
        drop(one);
        drop((c1, c2, c3, c4));
        let all = cap.take();

        let segs = rows_of(&all, "stream_segments", "obs-first-spec");
        assert_eq!(segs.len(), 2, "{segs:?}");
        assert_eq!(
            (&segs[0]["tokens"], &segs[0]["ctx_start"]),
            (&4.into(), &13.into())
        );
        assert_eq!(num(&segs[0]["wall_ms"]), 40.0);
        assert_eq!(segs[0]["closed_by"], "change");
        assert_eq!(
            (&segs[1]["tokens"], &segs[1]["closed_by"]),
            (&0.into(), &"finish".into())
        );
        let blocks = rows_of(&all, "decode_blocks", "obs-first-spec");
        assert_eq!(blocks[0]["tokens"], 7, "decode_blocks keep every token");
        for id in ["obs-first-single", "obs-first-cancel"] {
            assert!(rows_of(&all, "stream_segments", id).is_empty(), "{id}");
            let r = &rows_of(&all, "requests", id)[0];
            for col in [
                "streams_mean",
                "streams_min",
                "streams_max",
                "competing_prefill_ms",
            ] {
                assert!(r[col].is_null(), "{id} {col}: {r}");
            }
        }
    }

    /// The cut closes a segment at the first boundary past 128 tokens or 2000 ms and opens the next with the same
    /// key; a cancel at a boundary closes the open segment at that boundary, not at the later end.
    #[test]
    fn long_segments_are_cut_and_cancels_close_at_the_boundary() {
        let cap = leo_obs::rows::capture();
        let alone = [key(1, 0)];
        // 10 tokens per 1 ms tick after the first-token tick: cut at 130 tokens, then 50 more.
        let (c1, mut tok) = stream("obs-cut-tokens", 10);
        let mut sim = Sim::new();
        for i in 0..19 {
            let tokens = if i == 0 { 1 } else { 10 };
            sim.tick(&mut [&mut tok], &alone, &[(0, tokens)], MS);
        }
        tok.finish_at(&Span::none(), sim.now);
        // 1 token per 300 ms tick: cut after 2100 ms twice, then cancelled at a boundary 900 ms later.
        let (c2, mut slow) = stream("obs-cut-wall", 10);
        let mut sim = Sim::new();
        for _ in 0..18 {
            sim.tick(&mut [&mut slow], &alone, &[(0, 1)], 300 * MS);
        }
        sim.tick(&mut [&mut slow], &[None], &[], MS);
        slow.before_step(0);
        slow.finish_at(&Span::none(), sim.now + Duration::from_secs(5));
        drop((c1, c2));
        let all = cap.take();

        let t = rows_of(&all, "stream_segments", "obs-cut-tokens");
        let got: Vec<_> = t
            .iter()
            .map(|r| {
                (
                    r["closed_by"].as_str().unwrap(),
                    r["tokens"].as_u64().unwrap(),
                )
            })
            .collect();
        assert_eq!(got, [("limit", 130), ("finish", 50)], "{t:?}");
        assert_eq!(t[1]["ctx_start"], 10 + 131);
        let w = rows_of(&all, "stream_segments", "obs-cut-wall");
        let got: Vec<_> = w
            .iter()
            .map(|r| {
                let by = r["closed_by"].as_str().unwrap();
                (by, r["tokens"].as_u64().unwrap(), num(&r["wall_ms"]))
            })
            .collect();
        assert_eq!(
            got,
            [
                ("limit", 7, 2100.0),
                ("limit", 7, 2100.0),
                ("cancel", 3, 900.0)
            ],
            "{w:?}"
        );
        let r = &rows_of(&all, "requests", "obs-cut-wall")[0];
        assert_eq!(
            (num(&r["streams_mean"]), &r["streams_max"]),
            (1.0, &1.into())
        );
    }

    /// The per-tick bookkeeping on rank 0 (the meter and one boundary per decoding stream) over 10 000 synthetic
    /// ticks of 8 streams; run with `--nocapture` for the figure. A very loose bound: a regression guard only.
    #[test]
    fn the_per_tick_bookkeeping_is_cheap() {
        let ctxs: Vec<_> = (0..8)
            .map(|i| stream(&format!("obs-overhead-{i}"), 1000))
            .collect();
        let mut streams: Vec<DecodeObs> = Vec::new();
        let mut keep = Vec::new();
        for (c, o) in ctxs {
            keep.push(c);
            streams.push(o);
        }
        let mut meter = Meter::new();
        let tally = meter.tally();
        let load = TickLoad {
            key: Key {
                decoding: 8,
                prefilling: 0,
                throttle: None,
            },
            queued: 0,
            unit: Unit::Decode { rows: 1 },
        };
        let mut now = Instant::now();
        let mut written = 0;
        let started = Instant::now();
        let ticks = 10_000;
        for t in 0..ticks {
            let b = meter.begin(now, load);
            written += usize::from(b.row.is_some());
            for o in &mut streams {
                o.boundary(now, b.closed, Some(load.key));
            }
            let o = &mut streams[t % 8];
            o.before_step(1);
            o.token();
            tally.token(false);
            now += 20 * MS;
        }
        let per_tick = started.elapsed() / ticks as u32;
        println!("per-tick bookkeeping: {per_tick:?} over {ticks} ticks of 8 streams");
        assert!(written > 0);
        assert!(per_tick < Duration::from_micros(50), "{per_tick:?}");
        drop(streams);
        drop(keep);
    }
}
