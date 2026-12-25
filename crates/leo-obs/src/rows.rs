//! Metric rows for ClickHouse (`ops/clickhouse/leo.sql`): one struct per table, with every column. `push` stamps
//! the process context (`at` when unset, `run`, `host` and `rank` when empty) and hands the JSON line to the
//! writer thread; it never blocks beyond a mutex push and never fails. No prompt or completion text, ever.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Serialize, Serializer};

/// A table's row.
pub trait Row: Serialize {
    const TABLE: &'static str;
}

/// A point in time, written as ClickHouse's `DateTime64(3, 'UTC')` text (`2026-12-02 05:12:08.841`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct At(pub SystemTime);

impl At {
    pub fn now() -> At {
        At(SystemTime::now())
    }
}

impl Serialize for At {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&datetime64(self.0))
    }
}

/// `YYYY-MM-DD hh:mm:ss.mmm` in UTC (times before 1970 clamp to the epoch).
pub fn datetime64(t: SystemTime) -> String {
    let ms = t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis()) as i64;
    let [y, mo, d, h, mi, s] = leo_paths::host::utc_fields(ms.div_euclid(1000));
    let milli = ms.rem_euclid(1000);
    format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{s:02}.{milli:03}")
}

/// `requests`: one row per HTTP request, written when the last clone of its `request::Ctx` drops.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RequestRow {
    pub at: Option<At>,
    pub run: String,
    pub host: String,
    pub rank: Option<u8>,
    /// `<run>/<engine request id>`.
    pub request_id: String,
    pub trace_id: String,
    pub model: String,
    /// `completions` / `chat_completions`.
    pub endpoint: String,
    /// `plain` / `d5` / ... (the serve mode).
    pub decode_mode: String,
    /// temperature > 0.
    pub sampled: bool,
    pub thinking: Option<bool>,
    pub temperature: Option<f64>,
    pub stream: bool,
    pub prompt_tokens: u32,
    /// The prompt-only memory limit observed at admission, if measured.
    pub max_prompt_tokens: Option<u32>,
    pub cached_tokens: u32,
    /// Prompt tokens minus restored tokens, plus the restored tokens replayed. Includes the decode anchor.
    pub computed_tokens: u32,
    pub completion_tokens: u32,
    pub reasoning_tokens: Option<u32>,
    // Prefix cache.
    pub cap_blocks: u32,
    pub planned_blocks: u32,
    pub hit_mem_blocks: u32,
    pub hit_ssd_blocks: u32,
    pub missed_blocks: u32,
    /// `` (no miss) / `too_short` / `no_entry` / `evicted` / `rejected` / `vanished` / `vote_reduced`.
    pub miss_cause: String,
    pub restore_mem_ms: f64,
    pub restore_ssd_ms: f64,
    pub restore_build_ms: f64,
    pub vote_ms: f64,
    pub ssd_read_bytes: u64,
    /// Restored tokens (after the vote) read from SSD files an earlier process wrote: reuse across a restart.
    /// None from a build before this column (unknown).
    pub reopened_tokens: Option<u32>,
    // Timing (ms).
    pub encode_ms: f64,
    /// From its submission to the engine to its start, the wait for memory included.
    pub queue_ms: f64,
    /// How long it waited for memory because it did not fit even alone; 0 when it did not. Also set when it was then
    /// refused or its client left.
    pub memory_wait_ms: f64,
    pub prefill_ms: f64,
    pub first_step_ms: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub decode_ms: f64,
    /// (n − 1) / (t_last − t_first).
    pub decode_tok_s: Option<f64>,
    pub total_ms: f64,
    // DSpark (None in plain modes).
    pub cycles: Option<u32>,
    pub accepted: Option<u32>,
    pub mean_per_cycle: Option<f64>,
    /// Element k − 1: cycles that accepted draft k.
    pub accepted_by_depth: Vec<u32>,
    pub finish_reason: String,
    pub error: String,
    pub client_disconnect: bool,
    pub http_status: u16,
    /// The request's `priority` field (0 when absent): lower is served earlier, negative runs ahead of the others.
    pub priority: i32,
    /// The power target the request ran under: `none` or the target GPU watts per Mac (`120`); see
    /// `crate::throttle_label`.
    pub throttle: String,
    /// Legacy admission snapshot: the engine's set (running and prefilling sequences, itself included) when the
    /// request joined it; 0 for a request that never joined (or a row from before the column). Not the decode
    /// concurrency the request ran under: see `streams_*` and the `stream_segments` table.
    pub concurrency: u32,
    /// Live decoding streams over the request's rate clock (its `stream_segments`): the stream-time-weighted mean,
    /// the min and the max. None when it never reached a rate clock (0 or 1 token) or from a build before these
    /// columns (unknown, never 1).
    pub streams_mean: Option<f64>,
    pub streams_min: Option<u16>,
    pub streams_max: Option<u16>,
    /// Wall time of prefill ticks other sequences ran inside its segments (ms); None as `streams_mean`.
    pub competing_prefill_ms: Option<f64>,
}

impl Row for RequestRow {
    const TABLE: &'static str = "requests";
}

/// `prefill_chunks`: one row per computed prefill chunk or restored prefix block.
#[derive(Clone, Debug, Default, Serialize)]
pub struct PrefillChunkRow {
    pub at: Option<At>,
    pub run: String,
    pub host: String,
    pub rank: Option<u8>,
    pub request_id: String,
    pub chunk: u32,
    /// `compute` / `memory` / `ssd`.
    pub source: String,
    pub ctx_start: u32,
    pub rows: u32,
    pub wall_ms: f64,
    /// Since the previous chunk ended (steady throughput); None for the first.
    pub interval_ms: Option<f64>,
    pub tok_s: f64,
    /// Bytes read (restored blocks).
    pub bytes: Option<u64>,
    /// The request's throttle (`none` / `50`).
    pub throttle: String,
}

impl Row for PrefillChunkRow {
    const TABLE: &'static str = "prefill_chunks";
}

/// `decode_blocks`: one row per block of decode steps (every 128 generated tokens, plus the final partial one).
#[derive(Clone, Debug, Default, Serialize)]
pub struct DecodeBlockRow {
    pub at: Option<At>,
    pub run: String,
    pub host: String,
    pub rank: Option<u8>,
    pub request_id: String,
    pub block: u32,
    pub ctx_start: u32,
    pub ctx_end: u32,
    pub tokens: u32,
    pub wall_ms: f64,
    pub tok_s: f64,
    pub decode_mode: String,
    pub sampled: bool,
    pub cycles: Option<u32>,
    pub accepted: Option<u32>,
    pub mean_per_cycle: Option<f64>,
    pub accepted_by_depth: Vec<u32>,
    /// Cycles cut short by stop or max_tokens; they are left out of cycles, accepted and accepted_by_depth.
    pub cut_cycles: u32,
    /// The request's throttle (`none` / `50`).
    pub throttle: String,
}

impl Row for DecodeBlockRow {
    const TABLE: &'static str = "decode_blocks";
}

/// `resources`: a per-rank sample of memory, disk and thermals, every `resources_interval_s` and at request
/// boundaries. Counters are cumulative since the process started.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ResourceRow {
    pub at: Option<At>,
    pub run: String,
    pub host: String,
    pub rank: Option<u8>,
    /// `interval` / `request_start` / `request_end`.
    pub reason: String,
    pub request_id: String,
    pub footprint: Option<u64>,
    pub rss: Option<u64>,
    pub mlx_active: Option<u64>,
    pub mlx_cache: Option<u64>,
    pub mlx_peak: Option<u64>,
    pub iogpu_in_use: Option<u64>,
    pub sys_available: Option<u64>,
    pub kv_live_bytes: Option<u64>,
    pub prefix_mem_bytes: Option<u64>,
    pub prefix_mem_blocks: Option<u64>,
    pub prefix_ssd_bytes: Option<u64>,
    pub prefix_ssd_blocks: Option<u64>,
    pub ssd_free_bytes: Option<u64>,
    pub segment_bytes: Option<u64>,
    pub inserts: Option<u64>,
    pub mem_evictions: Option<u64>,
    pub mem_evicted_bytes: Option<u64>,
    pub ssd_evictions: Option<u64>,
    pub ssd_evicted_bytes: Option<u64>,
    pub ssd_writes: Option<u64>,
    pub ssd_write_bytes: Option<u64>,
    pub ssd_write_ms: Option<f64>,
    pub ssd_write_skips: Option<u64>,
    pub pending: Option<u64>,
    /// Dirty blocks' payload bytes (pending), and of them the spilled ones (evicted from memory, held for the
    /// writer).
    pub prefix_dirty_bytes: Option<u64>,
    pub prefix_spilled_bytes: Option<u64>,
    /// Dirty blocks waiting to retry a skipped or failed write.
    pub ssd_retrying: Option<u64>,
    /// Spilled blocks dropped unwritten (over the spill bound), cumulative.
    pub ssd_spill_drops: Option<u64>,
    pub ssd_spill_dropped_bytes: Option<u64>,
    /// SSD files found at open and still held, and the loads of them (restart reuse), cumulative.
    pub ssd_reopened_blocks: Option<u64>,
    pub ssd_reopened_hits: Option<u64>,
    /// The open's SSD index: files indexed, of them with a compatible header, and the header scan's ms (None
    /// while it runs).
    pub ssd_startup_files: Option<u64>,
    pub ssd_startup_compatible: Option<u64>,
    pub ssd_index_ms: Option<f64>,
    /// Files deleted as another build's, another domain's (layout, config, format, TP position), or damaged.
    pub ssd_invalid_build: Option<u64>,
    pub ssd_invalid_foreign: Option<u64>,
    pub ssd_invalid_damaged: Option<u64>,
    /// The fastest of the Mac's fans (RPM); None when unread.
    pub fan_rpm: Option<f64>,
    /// The slowest of the Mac's fans (RPM); None when unread.
    pub fan_rpm_min: Option<f64>,
    /// A die temperature (°C); None when unread.
    pub temp_c: Option<f64>,
    /// `nominal` / `moderate` / `heavy` / `trapping` / `sleeping`; empty when unread.
    pub thermal_pressure: String,
    /// The GPU's mean power over the latest ~1 s window (IOReport `GPU Energy`), W; None when unread.
    pub gpu_w: Option<f64>,
    /// The whole Mac's mean power over that window (SMC `PD0R`, DC input), W; None when unread.
    pub package_w: Option<f64>,
}

impl Row for ResourceRow {
    const TABLE: &'static str = "resources";
}

/// `cache_events`: prefix-cache inserts, flushes (stop, preemption) and rejected files.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CacheEventRow {
    pub at: Option<At>,
    pub run: String,
    pub host: String,
    pub rank: Option<u8>,
    /// `insert` / `flush` / `reject`.
    pub kind: String,
    pub reason: String,
    pub request_id: String,
    /// Segments inserted; for a flush, blocks written (and `bytes` their file bytes).
    pub blocks: u32,
    pub bytes: u64,
    pub ms: f64,
    pub mem_evicted: u32,
    pub ssd_evicted: u32,
    /// Blocks still dirty after a flush (lost at exit).
    pub left: Option<u32>,
    /// A flush: `drained` (nothing left), `deadline` (time ran out) or `failed` (writes skipped or failed).
    pub outcome: String,
    /// A flush: write attempts skipped (free-disk reserve) or failed, and spilled blocks dropped.
    pub skipped: Option<u32>,
    pub dropped: Option<u32>,
}

impl Row for CacheEventRow {
    const TABLE: &'static str = "cache_events";
}

/// `launches`: leoctl's launch, ready, drain, preempt, stop and exit.
#[derive(Clone, Debug, Default, Serialize)]
pub struct LaunchRow {
    pub at: Option<At>,
    pub run: String,
    pub host: String,
    pub rank: Option<u8>,
    /// `launch` / `ready` / `drain` / `preempt` / `stop` / `exit`.
    pub event: String,
    /// `run` / `serve` / `cooperative`.
    pub kind: String,
    pub label: String,
    pub decode_mode: String,
    pub since_launch_ms: Option<f64>,
    pub exit_code: Option<i32>,
    /// The launch's throttle (`none` / `50`); see `crate::throttle_label`.
    pub throttle: String,
}

impl Row for LaunchRow {
    const TABLE: &'static str = "launches";
}

/// `load_intervals` (rank 0): one row per run of scheduler ticks with the same load key (live decoding streams,
/// prefilling sequences, throttle), cut at 1000 ms. `at` is the interval's end. Idle time is in no row.
#[derive(Clone, Debug, Default, Serialize)]
pub struct LoadIntervalRow {
    pub at: Option<At>,
    pub run: String,
    pub host: String,
    pub rank: Option<u8>,
    /// The interval's ordinal within the process.
    pub seq: u64,
    pub wall_ms: f64,
    /// Live decoding streams (prefilled, not ended) when each tick was scheduled.
    pub decoding: u16,
    /// Sequences in the prefill phase when each tick was scheduled.
    pub prefilling: u16,
    /// The most requests waiting for admission at any of its ticks.
    pub queued_max: u16,
    pub ticks: u32,
    /// Ticks that ran a decode unit, and the rows (sequences) of those units.
    pub decode_ticks: u32,
    pub decode_rows: u32,
    pub prefill_ticks: u32,
    /// Wall time of the ticks that ran a decode / prefill unit (ms).
    pub decode_ms: f64,
    pub prefill_ms: f64,
    /// Tokens reported (delivered) by its ticks; of them, the ones reported by a stream's first-token tick.
    pub decode_tokens: u32,
    pub startup_tokens: u32,
    /// Prompt rows computed by its prefill ticks (restored tokens excluded, replay included).
    pub prefill_tokens: u32,
    pub decode_mode: String,
    /// The engine's power target at its ticks (`none` / `50`); see `crate::throttle_label`.
    pub throttle: String,
}

impl Row for LoadIntervalRow {
    const TABLE: &'static str = "load_intervals";
}

/// `stream_segments` (rank 0): one row per segment of a decoding stream's rate clock: a run of ticks with the same
/// load key, cut at 2000 ms or 128 tokens. `at` is the segment's end.
#[derive(Clone, Debug, Default, Serialize)]
pub struct StreamSegmentRow {
    pub at: Option<At>,
    pub run: String,
    pub host: String,
    pub rank: Option<u8>,
    pub request_id: String,
    pub seg: u32,
    /// Live decoding streams (itself included) and prefilling sequences over the segment.
    pub decoding: u16,
    pub prefilling: u16,
    /// Prompt plus tokens reported when the segment opened.
    pub ctx_start: u32,
    pub tokens: u32,
    pub wall_ms: f64,
    /// tokens / wall (0 for a zero wall).
    pub tok_s: f64,
    /// Decode ticks the stream took part in, and the summed widths (rows) of those units.
    pub ticks: u32,
    pub width_sum: u32,
    /// Wall time of prefill ticks inside the segment (ms).
    pub prefill_ms: f64,
    /// `change` / `limit` / `finish` / `cancel`.
    pub closed_by: String,
    pub decode_mode: String,
    pub sampled: bool,
    /// The engine's power target over the segment (`none` / `50`).
    pub throttle: String,
}

impl Row for StreamSegmentRow {
    const TABLE: &'static str = "stream_segments";
}

/// Hand a row to the writer: stamped with the context, serialized here, sent by the writer thread. A no-op when
/// rows are off (unless a `Capture` is live).
pub fn push<R: Row>(r: R) {
    let capturing = CAPTURES.load(Ordering::Relaxed) > 0;
    let writer = crate::writer();
    if !capturing && writer.is_none() {
        return;
    }
    let Some(line) = to_line(&r) else { return };
    if capturing {
        capture_line(R::TABLE, &line);
    }
    if let Some(w) = writer {
        w.push(R::TABLE, line);
    }
}

/// The row's JSON line, with the context stamped in.
fn to_line<R: Row>(r: &R) -> Option<String> {
    let mut v = match serde_json::to_value(r) {
        Ok(serde_json::Value::Object(m)) => m,
        _ => return None,
    };
    let ctx = crate::context();
    if v.get("at").is_none_or(|a| a.is_null()) {
        v.insert("at".into(), datetime64(SystemTime::now()).into());
    }
    for (k, val) in [("run", &ctx.run), ("host", &ctx.host)] {
        if v.get(k).and_then(|s| s.as_str()).is_none_or(str::is_empty) {
            v.insert(k.into(), val.clone().into());
        }
    }
    if v.get("rank").is_none_or(|r| r.is_null()) {
        v.insert("rank".into(), ctx.rank.unwrap_or(0).into());
    }
    serde_json::to_string(&v).ok()
}

// ---------------------------------------------------------------- test hook

static CAPTURES: AtomicUsize = AtomicUsize::new(0);
type Sink = Arc<Mutex<Vec<Captured>>>;
static SINKS: Mutex<Vec<Sink>> = Mutex::new(Vec::new());

/// A pushed row, as the writer would send it.
#[derive(Clone, Debug)]
pub struct Captured {
    pub table: &'static str,
    pub row: serde_json::Value,
}

/// Records every row pushed (from any thread) while it lives, whether or not rows are on: for tests. Tests run in
/// parallel, so filter by your own request ids.
pub struct Capture(Sink);

/// Start capturing pushed rows.
pub fn capture() -> Capture {
    let s: Sink = Arc::default();
    SINKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(s.clone());
    CAPTURES.fetch_add(1, Ordering::Relaxed);
    Capture(s)
}

impl Capture {
    /// The rows captured so far (and clears them).
    pub fn take(&self) -> Vec<Captured> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// The rows of `table` captured so far (others are kept).
    pub fn take_table(&self, table: &str) -> Vec<serde_json::Value> {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, rest) = std::mem::take(&mut *all)
            .into_iter()
            .partition::<Vec<_>, _>(|c| c.table == table);
        *all = rest;
        mine.into_iter().map(|c| c.row).collect()
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        SINKS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|s| !Arc::ptr_eq(s, &self.0));
        CAPTURES.fetch_sub(1, Ordering::Relaxed);
    }
}

fn capture_line(table: &'static str, line: &str) {
    let Ok(row) = serde_json::from_str(line) else {
        return;
    };
    for s in SINKS.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        s.lock().unwrap_or_else(|e| e.into_inner()).push(Captured {
            table,
            row: Clone::clone(&row),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn datetime64_is_utc_millis() {
        assert_eq!(datetime64(UNIX_EPOCH), "1970-01-01 00:00:00.000");
        let t = UNIX_EPOCH + Duration::from_millis(1_795_929_128_841);
        assert_eq!(datetime64(t), "2026-11-29 05:12:08.841");
        let leap = UNIX_EPOCH + Duration::from_secs(951_782_400); // 2000-02-29
        assert_eq!(datetime64(leap), "2000-02-29 00:00:00.000");
    }

    #[test]
    fn push_stamps_context_and_keeps_given_fields() {
        let cap = capture();
        push(LaunchRow {
            label: "rowtest-launch".into(),
            host: "host-a".into(),
            event: "ready".into(),
            ..Default::default()
        });
        let rows = cap.take_table("launches");
        let r = rows
            .iter()
            .find(|r| r["label"] == "rowtest-launch")
            .unwrap();
        assert_eq!(r["host"], "host-a");
        assert_eq!(r["rank"], 0);
        assert!(r["at"].as_str().unwrap().len() == 23, "{r}");
        assert!(r["since_launch_ms"].is_null());
    }

    #[test]
    fn rows_carry_throttle_and_thermals() {
        let t = crate::throttle_label(Some(50));
        let lines = [
            serde_json::to_value(RequestRow {
                throttle: t.clone(),
                ..Default::default()
            }),
            serde_json::to_value(PrefillChunkRow {
                throttle: t.clone(),
                ..Default::default()
            }),
            serde_json::to_value(DecodeBlockRow {
                throttle: t.clone(),
                ..Default::default()
            }),
            serde_json::to_value(LaunchRow {
                throttle: t.clone(),
                ..Default::default()
            }),
        ];
        for v in lines {
            let v = v.unwrap();
            assert_eq!(v["throttle"], "50", "{v}");
            assert!(v.get("quiet").is_none(), "{v}");
        }
        let r = serde_json::to_value(ResourceRow {
            fan_rpm: Some(2100.0),
            thermal_pressure: "nominal".into(),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(r["fan_rpm"], 2100.0);
        assert!(r["fan_rpm_min"].is_null() && r["temp_c"].is_null(), "{r}");
        assert_eq!(r["thermal_pressure"], "nominal");
    }

    type Schema =
        std::collections::BTreeMap<&'static str, std::collections::BTreeSet<&'static str>>;

    /// ops/clickhouse/leo.sql's columns by table (created or added).
    fn schema() -> Schema {
        let sql = include_str!("../../../ops/clickhouse/leo.sql");
        let mut columns = Schema::new();
        let mut table = None;
        for line in sql.lines() {
            let line = line.trim();
            if let Some(t) = line.strip_prefix("CREATE TABLE IF NOT EXISTS leo.") {
                table = Some(t);
            } else if line.starts_with(')') {
                table = None;
            } else if let Some(rest) = line.strip_prefix("ALTER TABLE leo.") {
                let (t, add) = rest.split_once(' ').unwrap();
                let col = add.strip_prefix("ADD COLUMN IF NOT EXISTS ").unwrap();
                columns
                    .entry(t)
                    .or_default()
                    .insert(col.split(' ').next().unwrap());
            } else if let Some(t) = table
                && !line.starts_with("--")
                && line != "("
            {
                columns
                    .entry(t)
                    .or_default()
                    .insert(line.split(' ').next().unwrap());
            }
        }
        columns
    }

    /// SQL words a dashboard query may use besides columns, aliases, tables and functions.
    const SQL_WORDS: &[&str] = &[
        "select",
        "from",
        "where",
        "and",
        "or",
        "not",
        "as",
        "by",
        "group",
        "order",
        "final",
        "is",
        "null",
        "in",
        "left",
        "join",
        "on",
        "using",
        "union",
        "all",
        "with",
        "fill",
        "to",
        "step",
        "interval",
        "second",
        "minute",
        "hour",
        "day",
        "desc",
        "asc",
        "limit",
        "over",
        "case",
        "when",
        "then",
        "else",
        "end",
        "distinct",
        "having",
        "true",
        "false",
        "inner",
        "any",
        "like",
        "window",
        "partition",
    ];

    /// A strict lint of one dashboard query: (the `leo.` tables it reads, the words that name neither a column of
    /// those tables, an alias it defines, a function, a table, a qualifier, a macro nor an SQL word).
    fn lint(sql: &str, columns: &Schema) -> (Vec<String>, Vec<String>) {
        // Blank out string literals, backtick names and macros (`$__timeFilter`, `${var}`, `$var`).
        let mut clean = String::new();
        let mut quote = None;
        let mut chars = sql.chars().peekable();
        while let Some(c) = chars.next() {
            match (quote, c) {
                (Some(q), c) if c == q => quote = None,
                (Some(_), _) => clean.push(' '),
                (None, '\'' | '`') => {
                    quote = Some(c);
                    clean.push(' ');
                }
                (None, '$') => {
                    if chars.peek() == Some(&'{') {
                        while chars.next().is_some_and(|c| c != '}') {}
                    } else {
                        while chars
                            .next_if(|c| c.is_ascii_alphanumeric() || *c == '_')
                            .is_some()
                        {}
                    }
                    clean.push(' ');
                }
                (None, c) => clean.push(c),
            }
        }
        // Words, with the characters around them.
        let bytes = clean.as_bytes();
        let mut words = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let before = clean[..start].trim_end().chars().last();
                let after = clean[i..].trim_start().chars().next();
                words.push((&clean[start..i], before, after));
            } else {
                i += 1;
            }
        }
        let aliases: std::collections::BTreeSet<&str> = words
            .windows(2)
            .filter(|w| {
                ["as", "window"]
                    .iter()
                    .any(|k| w[0].0.eq_ignore_ascii_case(k))
            })
            .map(|w| w[1].0)
            .collect();
        let mut tables = Vec::new();
        let mut unknown = Vec::new();
        for (k, &(word, before, _)) in words.iter().enumerate() {
            if before == Some('.') && k > 0 && words[k - 1].0 == "leo" {
                tables.push(word.to_string());
            }
        }
        let allowed: std::collections::BTreeSet<&str> = tables
            .iter()
            .filter_map(|t| columns.get(t.as_str()))
            .flatten()
            .copied()
            .collect();
        for (k, &(word, before, after)) in words.iter().enumerate() {
            let skip = word.starts_with(|c: char| c.is_ascii_digit())
                || after == Some('.')
                || after == Some('(')
                || (before == Some('.') && k > 0 && words[k - 1].0 == "leo")
                || aliases.contains(word)
                || SQL_WORDS.contains(&word.to_ascii_lowercase().as_str());
            if !skip && !allowed.contains(word) {
                unknown.push(word.to_string());
            }
        }
        (tables, unknown)
    }

    #[test]
    fn the_lint_catches_a_misspelled_column() {
        let s = schema();
        let sql = "SELECT $__timeInterval(at) AS time, sum(decode_token) / $__interval_s AS `x y`, s.tok_s\n\
                   FROM leo.load_intervals FINAL WHERE $__timeFilter(at) AND throttle = 'none' AND ticks >= ${min_ticks}";
        let (tables, unknown) = lint(sql, &s);
        assert_eq!(tables, ["load_intervals"]);
        assert_eq!(unknown, ["decode_token", "tok_s"]);
    }

    /// The dashboard parses, its panel ids are unique, every table its queries read exists and every other word of
    /// them is a column of a table the query reads (or an alias, function, macro or SQL word). The concurrency
    /// panels never read the legacy `concurrency` snapshot nor turn unknown live streams into a number, and the
    /// unknown line of the request-level cross-check exists. Time series over `load_intervals` spread each row over
    /// the windows it overlaps (never the whole row in the window of its end), and every per-stream table of
    /// `stream_segments` splits on competing prefill.
    #[test]
    fn the_dashboard_names_only_schema_columns() {
        let d: serde_json::Value =
            serde_json::from_str(include_str!("../../../ops/grafana/leo.json")).unwrap();
        let panels = d["panels"].as_array().unwrap();
        let ids: std::collections::BTreeSet<u64> =
            panels.iter().map(|p| p["id"].as_u64().unwrap()).collect();
        assert_eq!(ids.len(), panels.len(), "duplicate panel ids");
        let columns = schema();
        let (mut unknown_line, mut bad) = (false, Vec::new());
        for p in panels {
            for t in p["targets"].as_array().into_iter().flatten() {
                let sql = t["rawSql"].as_str().unwrap();
                let (tables, unknown) = lint(sql, &columns);
                assert!(
                    !tables.is_empty(),
                    "panel {}: reads no leo table",
                    p["title"]
                );
                for t in &tables {
                    assert!(
                        columns.contains_key(t.as_str()),
                        "panel {}: no table {t}",
                        p["title"]
                    );
                }
                if !unknown.is_empty() {
                    bad.push(format!("panel {}: not columns: {unknown:?}", p["title"]));
                }
                let concurrency = tables
                    .iter()
                    .any(|t| t == "load_intervals" || t == "stream_segments")
                    || sql.contains("streams_");
                if concurrency {
                    let words: Vec<&str> = sql
                        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                        .collect();
                    assert!(!words.contains(&"concurrency"), "panel {}", p["title"]);
                    for bad in ["ifNull(streams", "coalesce(streams"] {
                        assert!(!sql.contains(bad), "panel {}: {bad}", p["title"]);
                    }
                }
                unknown_line |= sql.contains("countIf(streams_max IS NULL)");
                if p["type"] == "timeseries" && tables.iter().any(|t| t == "load_intervals") {
                    // Spread by overlap, clipped to the range; edge windows divided by their in-range length;
                    // every row that starts before the range's end read, however long.
                    for part in [
                        "least(e, toFloat64(b + step_ms), to_ms) - greatest(s, toFloat64(b), from_ms)",
                        "least(toFloat64(b + step_ms), to_ms) - greatest(toFloat64(b), from_ms) AS win",
                        "max(win)",
                        "at >= $__fromTime AND toFloat64(toUnixTimestamp64Milli(at)) - wall_ms <= to_ms",
                    ] {
                        assert!(sql.contains(part), "panel {}: no {part}", p["title"]);
                    }
                    for part in ["$__timeInterval(at)", "$__toTime +"] {
                        assert!(!sql.contains(part), "panel {}: {part}", p["title"]);
                    }
                }
                if p["type"] == "table" && tables.iter().any(|t| t == "stream_segments") {
                    assert!(
                        sql.contains("`competing prefill`"),
                        "panel {}: no competing prefill split",
                        p["title"]
                    );
                }
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
        assert!(
            unknown_line,
            "no panel counts the requests with unknown live streams"
        );
    }

    /// `query` with the ClickHouse datasource's macros expanded as the plugin does, for the range [`from`, `to`]
    /// (Unix seconds) and windows of `step` seconds; `${min_ticks}` is 8.
    fn expand(query: &str, from: u64, to: u64, step: u64) -> String {
        let mut sql = query.to_string();
        for name in ["$__timeFilter(", "$__timeInterval("] {
            while let Some(i) = sql.find(name) {
                let j = i + name.len();
                let k = j + sql[j..].find(')').unwrap();
                let col = sql[j..k].to_string();
                let with = if name == "$__timeFilter(" {
                    format!("{col} >= toDateTime({from}) AND {col} <= toDateTime({to})")
                } else {
                    format!("toStartOfInterval(toDateTime({col}), INTERVAL {step} second)")
                };
                sql.replace_range(i..=k, &with);
            }
        }
        let sql = sql
            .replace("$__interval_s", &step.to_string())
            .replace("$__fromTime", &format!("toDateTime({from})"))
            .replace("$__toTime", &format!("toDateTime({to})"))
            .replace("${min_ticks}", "8");
        assert!(!sql.contains('$'), "{sql}");
        sql
    }

    /// Every dashboard query runs on ClickHouse against the committed schema, and the `load_intervals` time series
    /// attribute time and tokens exactly: a range whose edges are off the 30 s windows, an interval crossing its
    /// start, a long prefill interval that ends 510 s after its end, a row with no wall time, idle windows, and rows
    /// wholly before or after it. Needs `clickhouse` (`clickhouse local`), or the program `LEO_CLICKHOUSE` names.
    #[test]
    #[ignore = "needs a clickhouse binary (clickhouse local); run with --ignored, LEO_CLICKHOUSE=<program>"]
    fn dashboard_queries_run_and_spread_intervals_over_the_range() {
        use std::io::Write;
        const T0: u64 = 1_797_033_600; // 2026-12-12 00:00:00 UTC, on the window grid.
        let (from, to, step) = (T0 + 15, T0 + 290, 30);
        // (end s after T0, wall ms, decoding, prefilling, decode tokens, prefill tokens)
        let rows = [
            (20, 20_000, 2, 0, 200, 0),      // crosses the start: 5 s of 20 in range
            (800, 600_000, 0, 1, 0, 60_000), // from 200 s on at 100 tok/s, ends 510 s after the range
            (10, 5_000, 3, 0, 999, 0),       // wholly before the range
            (400, 5_000, 3, 0, 999, 0),      // wholly after it
            (100, 0, 1, 0, 30, 0),           // no wall time
        ];
        let mut input = include_str!("../../../ops/clickhouse/leo.sql").to_string();
        for (i, (end, wall, d, p, dt, pt)) in rows.iter().enumerate() {
            input += &format!(
                "INSERT INTO leo.load_intervals (at, run, host, rank, seq, wall_ms, decoding, prefilling, \
                 decode_tokens, startup_tokens, prefill_tokens, decode_mode) VALUES \
                 (toDateTime64({}, 3, 'UTC'), 'r', 'h', 0, {i}, {wall}, {d}, {p}, {dt}, 0, {pt}, 'd5');\n",
                T0 + end
            );
        }
        let mut queries = 0;
        let d: serde_json::Value =
            serde_json::from_str(include_str!("../../../ops/grafana/leo.json")).unwrap();
        for p in d["panels"].as_array().unwrap() {
            for t in p["targets"].as_array().into_iter().flatten() {
                let sql = expand(t["rawSql"].as_str().unwrap(), from, to, step);
                input += &format!("SELECT '=== {}' FORMAT TSV;\n{sql}\nFORMAT TSV;\n", p["id"]);
                queries += 1;
            }
        }
        let program = std::env::var("LEO_CLICKHOUSE").unwrap_or_else(|_| "clickhouse".into());
        let mut child = std::process::Command::new(&program)
            .args(["local", "--multiquery"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("{program}: {e}"));
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(input.as_bytes()).unwrap();
        drop(stdin);
        let out = child.wait_with_output().unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{stderr}\n{stdout}");
        let mut panels: std::collections::BTreeMap<String, Vec<Vec<&str>>> = Default::default();
        let mut current = String::new();
        for line in stdout.lines() {
            if let Some(id) = line.strip_prefix("=== ") {
                current = id.to_string();
                panels.entry(current.clone()).or_default();
            } else {
                panels
                    .get_mut(&current)
                    .unwrap()
                    .push(line.split('\t').collect());
            }
        }
        assert_eq!(
            panels.len(),
            queries,
            "every query ran: {:?}",
            panels.keys()
        );
        let at = |s: u64| datetime64(UNIX_EPOCH + Duration::from_secs(T0 + s))[..19].to_string();
        // Rows of (window start s after T0, the expected values of `columns`); other windows are all 0.
        let check = |id: &str, columns: [usize; 3], want: &[(u64, [f64; 3])]| {
            let got = &panels[id];
            // Zero-filled windows from the one holding the range's start to its end.
            assert_eq!(got.len(), 10, "panel {id}: {got:?}");
            for (row, k) in got.iter().zip(0..) {
                let w = want
                    .iter()
                    .find(|(s, _)| *s == k * step)
                    .map_or([0.0; 3], |w| w.1);
                assert_eq!(row[0], at(k * step), "panel {id}");
                for (c, w) in columns.iter().zip(w) {
                    let v: f64 = row[*c].parse().unwrap();
                    assert!(
                        (v - w).abs() < 1e-9,
                        "panel {id} at {}: column {c} {v} != {w}",
                        row[0]
                    );
                }
            }
        };
        // Live concurrency: mean decoding streams, mean prefilling sequences, busy fraction.
        check(
            "35",
            [1, 2, 4],
            &[
                (0, [2.0 * 5.0 / 15.0, 0.0, 5.0 / 15.0]),
                (180, [0.0, 10.0 / 30.0, 10.0 / 30.0]),
                (210, [0.0, 1.0, 1.0]),
                (240, [0.0, 1.0, 1.0]),
                (270, [0.0, 1.0, 1.0]),
            ],
        );
        // Decoded, decoded after first tokens, computed prefill (tok/s).
        check(
            "36",
            [1, 2, 3],
            &[
                (0, [50.0 / 15.0, 50.0 / 15.0, 0.0]),
                (90, [1.0, 1.0, 0.0]),
                (180, [0.0, 0.0, 1000.0 / 30.0]),
                (210, [0.0, 0.0, 100.0]),
                (240, [0.0, 0.0, 100.0]),
                (270, [0.0, 0.0, 100.0]),
            ],
        );
    }
    /// Every row's fields are exactly its table's columns in ops/clickhouse/leo.sql (created or added), so the
    /// writer never sends a field the schema refuses and the schema has no column no row fills.
    #[test]
    fn rows_match_the_clickhouse_schema() {
        let columns = schema();
        fn fields<R: Row + Default>() -> (&'static str, Vec<String>) {
            let v = serde_json::to_value(R::default()).unwrap();
            (R::TABLE, v.as_object().unwrap().keys().cloned().collect())
        }
        let rows = [
            fields::<RequestRow>(),
            fields::<PrefillChunkRow>(),
            fields::<DecodeBlockRow>(),
            fields::<ResourceRow>(),
            fields::<CacheEventRow>(),
            fields::<LaunchRow>(),
            fields::<LoadIntervalRow>(),
            fields::<StreamSegmentRow>(),
        ];
        assert_eq!(rows.len(), columns.len(), "{:?}", columns.keys());
        for (t, f) in rows {
            let f: std::collections::BTreeSet<&str> = f.iter().map(String::as_str).collect();
            assert_eq!(f, columns[t], "table {t}");
        }
    }

    /// The decode-concurrency columns added to `requests` are Nullable, so rows from before them read as NULL
    /// (unknown), never as a count; a default row sends them as null. The legacy `concurrency` column is unchanged.
    #[test]
    fn new_request_columns_are_nullable_so_history_is_unknown() {
        let sql = include_str!("../../../ops/clickhouse/leo.sql");
        let alter = |col: &str| {
            let head = format!("ALTER TABLE leo.requests ADD COLUMN IF NOT EXISTS {col} ");
            let line = sql.lines().find_map(|l| l.strip_prefix(head.as_str()));
            line.unwrap_or_else(|| panic!("no ALTER for {col}"))
        };
        let v = serde_json::to_value(RequestRow::default()).unwrap();
        for col in [
            "streams_mean",
            "streams_min",
            "streams_max",
            "competing_prefill_ms",
        ] {
            assert!(alter(col).starts_with("Nullable("), "{col}");
            assert!(v[col].is_null(), "{col}: {v}");
        }
        assert_eq!(alter("concurrency"), "UInt32 DEFAULT 0;");
    }

    /// tools/clickhouse-apply.sh drops full-line `--` comments, joins the rest and splits on `;`: every statement
    /// must be idempotent (re-applying the file is safe), and code lines carry no comment and no inner `;`.
    #[test]
    fn the_schema_applies_again_and_splits_cleanly() {
        let sql = include_str!("../../../ops/clickhouse/leo.sql");
        let code: Vec<&str> = sql
            .lines()
            .filter(|l| !l.trim_start().starts_with("--"))
            .collect();
        for l in &code {
            assert!(!l.contains("--"), "inline comment: {l}");
            assert!(
                l.find(';').is_none_or(|i| i + 1 == l.trim_end().len()),
                "inner ';': {l}"
            );
        }
        let joined = code.join(" ");
        let statements: Vec<&str> = joined
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        assert!(statements.len() > 10);
        for s in statements {
            let ok = s.starts_with("CREATE DATABASE IF NOT EXISTS ")
                || s.starts_with("CREATE TABLE IF NOT EXISTS ")
                || (s.starts_with("ALTER TABLE ") && s.contains(" ADD COLUMN IF NOT EXISTS "));
            assert!(ok, "not idempotent: {s}");
        }
    }
}
