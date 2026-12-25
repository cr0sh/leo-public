//! Rank 0's load meter: the `load_intervals` rows (aggregate decode and prefill throughput over wall-clock
//! windows, live concurrency over time), and the load key every decoding stream's `stream_segments` are cut on
//! (module `obs`). Bookkeeping only: it never changes a tick.
//!
//! - **Tick boundary:** the instant rank 0 takes right after scheduling a tick, before sending it. A tick's
//!   interval runs from its boundary to the next tick's, or to the instant the engine goes idle (no sequence, no
//!   queued request) when none follows. Intervals tile the engine's busy wall time (admission, scheduling, the
//!   send, the work and its rests: what a stream waits through); idle time is in none.
//! - **Load key** of a tick: the live decoding streams (sequences past their prefill and not cancelled by the tick,
//!   counted at its boundary, those that have not reported a token yet included), the sequences in the prefill
//!   phase (the ones it admits included) and the engine-wide power target. Queued requests are not in it.
//! - **Unit:** what the tick runs: a decode unit of `rows` sequences (a step, a cycle, a batched step or cycle;
//!   its width may differ from the live streams), a prefill unit (a slice or a batched pass), or nothing.
//! - **Rows:** consecutive ticks with the same key form a run, written as one row when the key changes, when its
//!   wall time reaches [`INTERVAL_CUT`] (rows stay short; dashboards spread each over the windows it overlaps), or
//!   when the engine goes idle. Runs with no decoding and no prefilling sequence (a tick that only carries the last
//!   ended sequences' digests, or only cancels) are not written. The row's `at` is its end.
//! - **Counts** ([`Tally`]): `decode_tokens` are the tokens rank 0 reported (sent to clients) in the run's ticks:
//!   no rejected draft, no stop token, no lookahead step built in vain, and a cancelled request's tokens up to its
//!   cancel. `startup_tokens` are those of them reported by a stream's first-token tick (the tick that reports its
//!   first token: a plain stream's second decode tick, a DSpark stream's first cycle), which no per-stream rate
//!   counts. `prefill_tokens` are the prompt rows the ticks' prefill calls computed: restored prefix tokens are
//!   not, the replay after a prefix hit is, the decode anchor (the last prompt token, decoded by the first decode
//!   step) is not; for a request prefilled whole they add up to its `computed_tokens` − 1.
//!
//! Cost per tick: one `Instant::now`, a few counter updates and one call per decoding stream (module `obs`); per
//! token one relaxed atomic add. At most one row per [`INTERVAL_CUT`] plus one per load change.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant, SystemTime};

use leo_obs::rows::{At, LoadIntervalRow};

use crate::control::Work;

/// The longest run one `load_intervals` row covers (it closes at the first boundary past it).
pub(crate) const INTERVAL_CUT: Duration = Duration::from_millis(1000);

pub(crate) fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// The wall-clock time of `i` (rows carry wall-clock times; the meter works on `Instant`s).
pub(crate) fn wall_at(i: Instant) -> At {
    let (now, sys) = (Instant::now(), SystemTime::now());
    At(match i.checked_duration_since(now) {
        Some(ahead) => sys + ahead,
        None => sys - now.duration_since(i),
    })
}

/// What the engine's ticks reported, since the meter last took it: shared by the meter and every running
/// sequence's side on rank 0.
#[derive(Debug, Default)]
pub(crate) struct Tally {
    decode: AtomicU32,
    startup: AtomicU32,
    prefill: AtomicU32,
}

impl Tally {
    /// A token was reported; `startup`: in the stream's first-token tick.
    pub(crate) fn token(&self, startup: bool) {
        self.decode.fetch_add(1, Ordering::Relaxed);
        if startup {
            self.startup.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// A prefill call computed `rows` prompt rows.
    pub(crate) fn computed(&self, rows: u32) {
        self.prefill.fetch_add(rows, Ordering::Relaxed);
    }

    /// (decode, startup, prefill) since the last take.
    fn take(&self) -> (u32, u32, u32) {
        (
            self.decode.swap(0, Ordering::Relaxed),
            self.startup.swap(0, Ordering::Relaxed),
            self.prefill.swap(0, Ordering::Relaxed),
        )
    }
}

/// What a tick runs (module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unit {
    Idle,
    Decode { rows: u32 },
    Prefill,
}

impl Unit {
    pub(crate) fn of(work: &Work) -> Unit {
        match work {
            Work::Idle => Unit::Idle,
            Work::Prefill { .. } | Work::PrefillBatch { .. } => Unit::Prefill,
            Work::Decode { ids } | Work::Spec { ids } => Unit::Decode {
                rows: ids.len() as u32,
            },
        }
    }
}

/// A tick's load key (module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Key {
    pub decoding: u16,
    pub prefilling: u16,
    /// The engine-wide power target (None: unthrottled).
    pub throttle: Option<u16>,
}

/// A tick as the meter sees it at its boundary.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TickLoad {
    pub key: Key,
    /// Requests waiting for admission.
    pub queued: u16,
    pub unit: Unit,
}

/// The tick whose interval a boundary closed: its wall time and whether it ran a prefill unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ClosedTick {
    pub ms: f64,
    pub prefill: bool,
}

/// What [`Meter::begin`] did: the tick it closed, and the run row to write, if any.
#[derive(Debug)]
pub(crate) struct Begin {
    pub closed: Option<ClosedTick>,
    pub row: Option<LoadIntervalRow>,
}

struct OpenTick {
    start: Instant,
    unit: Unit,
}

/// A run of ticks with one key; its sums cover its closed ticks.
struct Run {
    key: Key,
    wall: Duration,
    queued_max: u16,
    ticks: u32,
    decode_ticks: u32,
    decode_rows: u32,
    prefill_ticks: u32,
    decode: Duration,
    prefill: Duration,
    decode_tokens: u32,
    startup_tokens: u32,
    prefill_tokens: u32,
}

impl Run {
    fn new(key: Key) -> Run {
        Run {
            key,
            wall: Duration::ZERO,
            queued_max: 0,
            ticks: 0,
            decode_ticks: 0,
            decode_rows: 0,
            prefill_ticks: 0,
            decode: Duration::ZERO,
            prefill: Duration::ZERO,
            decode_tokens: 0,
            startup_tokens: 0,
            prefill_tokens: 0,
        }
    }
}

/// Rank 0's load meter (module doc). Pure but for the [`Tally`] it drains: the caller passes the instants and
/// writes the rows.
pub(crate) struct Meter {
    tally: Arc<Tally>,
    tick: Option<OpenTick>,
    run: Option<Run>,
    /// Rows written so far (the next row's `seq`).
    seq: u64,
}

impl Meter {
    pub(crate) fn new() -> Meter {
        Meter {
            tally: Arc::default(),
            tick: None,
            run: None,
            seq: 0,
        }
    }

    /// The tally the running sequences report into.
    pub(crate) fn tally(&self) -> Arc<Tally> {
        self.tally.clone()
    }

    /// A tick's boundary at `now`: closes the previous tick's interval, writes its run if `load`'s key differs or
    /// the run reached [`INTERVAL_CUT`], and opens the tick.
    pub(crate) fn begin(&mut self, now: Instant, load: TickLoad) -> Begin {
        let closed = self.close_tick(now);
        let row = match &self.run {
            Some(run) if run.key != load.key || run.wall >= INTERVAL_CUT => self.end_run(now),
            _ => None,
        };
        let run = self.run.get_or_insert_with(|| Run::new(load.key));
        run.queued_max = run.queued_max.max(load.queued);
        self.tick = Some(OpenTick {
            start: now,
            unit: load.unit,
        });
        Begin { closed, row }
    }

    /// The engine went idle at `now`: closes the last tick's interval and its run. Idempotent.
    pub(crate) fn idle(&mut self, now: Instant) -> Option<LoadIntervalRow> {
        self.close_tick(now);
        self.end_run(now)
    }

    fn close_tick(&mut self, now: Instant) -> Option<ClosedTick> {
        let tick = self.tick.take()?;
        let run = self.run.as_mut().expect("an open tick has a run");
        let d = now.saturating_duration_since(tick.start);
        run.wall += d;
        run.ticks += 1;
        match tick.unit {
            Unit::Idle => {}
            Unit::Decode { rows } => {
                run.decode_ticks += 1;
                run.decode_rows += rows;
                run.decode += d;
            }
            Unit::Prefill => {
                run.prefill_ticks += 1;
                run.prefill += d;
            }
        }
        let (decode, startup, prefill) = self.tally.take();
        run.decode_tokens += decode;
        run.startup_tokens += startup;
        run.prefill_tokens += prefill;
        Some(ClosedTick {
            ms: ms(d),
            prefill: tick.unit == Unit::Prefill,
        })
    }

    /// Ends the open run at `end` (its last tick closed): its row, unless it had no decoding or prefilling sequence.
    fn end_run(&mut self, end: Instant) -> Option<LoadIntervalRow> {
        let run = self.run.take()?;
        if run.key.decoding == 0 && run.key.prefilling == 0 {
            return None;
        }
        let seq = self.seq;
        self.seq += 1;
        Some(LoadIntervalRow {
            at: Some(wall_at(end)),
            seq,
            wall_ms: ms(run.wall),
            decoding: run.key.decoding,
            prefilling: run.key.prefilling,
            queued_max: run.queued_max,
            ticks: run.ticks,
            decode_ticks: run.decode_ticks,
            decode_rows: run.decode_rows,
            prefill_ticks: run.prefill_ticks,
            decode_ms: ms(run.decode),
            prefill_ms: ms(run.prefill),
            decode_tokens: run.decode_tokens,
            startup_tokens: run.startup_tokens,
            prefill_tokens: run.prefill_tokens,
            decode_mode: leo_obs::context().decode_mode,
            throttle: leo_obs::throttle_label(run.key.throttle),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    fn key(decoding: u16, prefilling: u16) -> Key {
        Key {
            decoding,
            prefilling,
            throttle: None,
        }
    }

    fn decode(decoding: u16, rows: u32) -> TickLoad {
        TickLoad {
            key: key(decoding, 0),
            queued: 0,
            unit: Unit::Decode { rows },
        }
    }

    /// Drives a meter over ticks `(length, load, tokens, prefill rows)` from `t0`, then idles: the rows written.
    fn drive(
        meter: &mut Meter,
        t0: Instant,
        ticks: &[(Duration, TickLoad, u32, u32)],
    ) -> (Vec<LoadIntervalRow>, Instant) {
        let tally = meter.tally();
        let (mut now, mut rows) = (t0, Vec::new());
        for &(len, load, tokens, prefill) in ticks {
            rows.extend(meter.begin(now, load).row);
            (0..tokens).for_each(|_| tally.token(false));
            tally.computed(prefill);
            now += len;
        }
        rows.extend(meter.idle(now));
        (rows, now)
    }

    fn total(rows: &[LoadIntervalRow], f: impl Fn(&LoadIntervalRow) -> f64) -> f64 {
        rows.iter().map(f).sum()
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    /// Two streams decoding through a constant load: one row holding every tick, token and millisecond.
    #[test]
    fn overlapping_streams_at_a_constant_load_are_one_run() {
        let mut m = Meter::new();
        let ticks: Vec<_> = (0..20).map(|_| (20 * MS, decode(2, 1), 1, 0)).collect();
        let (rows, _) = drive(&mut m, Instant::now(), &ticks);
        assert_eq!(rows.len(), 1);
        let r = &rows[0];
        assert_eq!((r.decoding, r.prefilling, r.ticks), (2, 0, 20));
        assert_eq!(
            (r.decode_ticks, r.decode_rows, r.decode_tokens),
            (20, 20, 20)
        );
        assert!(
            close(r.wall_ms, 400.0) && close(r.decode_ms, 400.0),
            "{r:?}"
        );
        assert_eq!((r.prefill_ticks, r.prefill_tokens, r.seq), (0, 0, 0));
        assert_eq!(r.throttle, "none");
    }

    /// 1 → 2 → 3 → 2 streams: the rows split exactly where the count changes, and the stream-milliseconds add up.
    #[test]
    fn a_changing_load_splits_at_the_boundary_of_the_change() {
        let mut m = Meter::new();
        let mut ticks = Vec::new();
        for (n, count) in [(1, 3), (2, 4), (3, 6), (2, 2)] {
            ticks.extend((0..count).map(|_| (10 * MS, decode(n, 1), 1, 0)));
        }
        let (rows, _) = drive(&mut m, Instant::now(), &ticks);
        let got: Vec<_> = rows.iter().map(|r| (r.decoding, r.ticks)).collect();
        assert_eq!(got, [(1, 3), (2, 4), (3, 6), (2, 2)]);
        let stream_ms = total(&rows, |r| f64::from(r.decoding) * r.wall_ms);
        assert!(close(
            stream_ms,
            10.0 * f64::from(3 + 2 * 4 + 3 * 6 + 2 * 2)
        ));
        assert_eq!(rows.iter().map(|r| r.seq).collect::<Vec<_>>(), [0, 1, 2, 3]);
    }

    /// Prefill ticks beside a decoding stream: their own key, their wall time and the rows they computed.
    #[test]
    fn prefill_ticks_have_their_own_key_time_and_rows() {
        let mut m = Meter::new();
        let prefill = TickLoad {
            key: key(1, 1),
            queued: 2,
            unit: Unit::Prefill,
        };
        let mixed_decode = TickLoad {
            unit: Unit::Decode { rows: 1 },
            ..prefill
        };
        let ticks = [
            (10 * MS, decode(1, 1), 1, 0),
            (50 * MS, prefill, 0, 64),
            (10 * MS, mixed_decode, 1, 0),
            (50 * MS, prefill, 0, 30),
            (10 * MS, decode(2, 2), 2, 0),
        ];
        let (rows, _) = drive(&mut m, Instant::now(), &ticks);
        assert_eq!(rows.len(), 3);
        let p = &rows[1];
        assert_eq!((p.decoding, p.prefilling, p.queued_max), (1, 1, 2));
        assert_eq!((p.ticks, p.prefill_ticks, p.decode_ticks), (3, 2, 1));
        assert_eq!((p.prefill_tokens, p.decode_tokens), (94, 1));
        assert!(close(p.prefill_ms, 100.0) && close(p.decode_ms, 10.0) && close(p.wall_ms, 110.0));
        assert_eq!((rows[0].prefill_tokens, rows[2].prefill_tokens), (0, 0));
        assert_eq!((rows[2].decoding, rows[2].prefilling), (2, 0));
    }

    /// Three live streams decoded in units of 2 and 1 (a split batch): the width is rows per decode tick.
    #[test]
    fn batch_width_differs_from_the_live_streams() {
        let mut m = Meter::new();
        let ticks: Vec<_> = (0..10)
            .map(|i| (10 * MS, decode(3, if i % 2 == 0 { 2 } else { 1 }), 0, 0))
            .collect();
        let (rows, _) = drive(&mut m, Instant::now(), &ticks);
        assert_eq!(rows.len(), 1);
        let r = &rows[0];
        assert_eq!(r.decoding, 3);
        assert!(close(
            f64::from(r.decode_rows) / f64::from(r.decode_ticks),
            1.5
        ));
    }

    /// Idle time is in no row: the run closes at the idle instant, a long gap adds nothing, and the digest-only tick
    /// after the last end writes nothing.
    #[test]
    fn idle_time_and_digest_ticks_write_nothing() {
        let mut m = Meter::new();
        let t0 = Instant::now();
        let flush = TickLoad {
            key: key(0, 0),
            queued: 0,
            unit: Unit::Idle,
        };
        let wave = [
            (20 * MS, decode(1, 1), 1, 0),
            (20 * MS, decode(1, 1), 1, 0),
            (MS, flush, 0, 0),
        ];
        let (mut rows, end) = drive(&mut m, t0, &wave);
        assert!(m.idle(end + 5 * MS).is_none(), "idle is idempotent");
        let gap = Duration::from_secs(600);
        let (more, last) = drive(&mut m, end + gap, &wave);
        rows.extend(more);
        assert_eq!(rows.len(), 2, "{rows:?}");
        assert!(
            rows.iter()
                .all(|r| r.decoding == 1 && close(r.wall_ms, 40.0))
        );
        let busy = total(&rows, |r| r.wall_ms);
        assert!(busy < ms(last - t0 - gap));
        assert_eq!(total(&rows, |r| f64::from(r.decode_tokens)), 4.0);
    }

    /// A long run is cut at the first boundary past 1000 ms, with every sum conserved.
    #[test]
    fn the_cut_splits_a_long_run_and_conserves_its_sums() {
        let mut m = Meter::new();
        let ticks: Vec<_> = (0..100).map(|_| (30 * MS, decode(2, 2), 2, 0)).collect();
        let (rows, _) = drive(&mut m, Instant::now(), &ticks);
        assert_eq!(rows.len(), 3, "{rows:?}");
        assert!(rows.iter().all(|r| r.wall_ms <= 1000.0 + 30.0 + 1e-6));
        assert_eq!(rows.iter().map(|r| r.ticks).sum::<u32>(), 100);
        assert_eq!(rows.iter().map(|r| r.decode_tokens).sum::<u32>(), 200);
        assert!(close(total(&rows, |r| r.wall_ms), 3000.0));
    }

    /// A change of the power target splits the run; startup tokens are counted beside the decoded ones.
    #[test]
    fn a_throttle_change_splits_the_key_and_startup_tokens_are_counted() {
        let mut m = Meter::new();
        let tally = m.tally();
        let t0 = Instant::now();
        let mut throttled = decode(1, 1);
        throttled.key.throttle = Some(120);
        assert!(m.begin(t0, decode(1, 1)).row.is_none());
        tally.token(true);
        tally.token(true);
        let first = m.begin(t0 + 10 * MS, throttled);
        assert_eq!(
            first.closed,
            Some(ClosedTick {
                ms: 10.0,
                prefill: false
            })
        );
        let r = first.row.unwrap();
        assert_eq!(
            (r.throttle.as_str(), r.decode_tokens, r.startup_tokens),
            ("none", 2, 2)
        );
        tally.token(false);
        let r = m.idle(t0 + 30 * MS).unwrap();
        assert_eq!(
            (r.throttle.as_str(), r.decode_tokens, r.startup_tokens),
            ("120", 1, 0)
        );
        assert_eq!(r.seq, 1);
    }

    #[test]
    fn wall_at_maps_instants_to_wall_clock() {
        let now = Instant::now();
        let a = wall_at(now - Duration::from_secs(10)).0;
        let b = wall_at(now + Duration::from_secs(10)).0;
        let d = b.duration_since(a).unwrap();
        assert!(
            d >= Duration::from_millis(19_990) && d <= Duration::from_millis(20_010),
            "{d:?}"
        );
    }
}
