-- Leo's metric rows, written by leo-obs's batched writer (rank 0, rank 1's own `resources`, leoctl's
-- `launches`). Apply with tools/clickhouse-apply.sh: one statement per HTTP request.
-- Every table: ReplacingMergeTree (retried inserts carry the same insert_deduplication_token; read with FINAL for
-- exact counts), times in UTC with milliseconds, and `run`, `host`, `rank` of the writing process. Missing numbers
-- are NULL, missing strings "". No prompt or completion text, ever.

CREATE DATABASE IF NOT EXISTS leo;

-- One row per HTTP request: tokens, prefix-cache hits by tier, timings, DSpark totals, outcome.
CREATE TABLE IF NOT EXISTS leo.requests
(
    at DateTime64(3, 'UTC'),
    run String,
    host LowCardinality(String),
    rank UInt8,
    request_id String,
    trace_id String,
    model LowCardinality(String),
    endpoint LowCardinality(String),
    decode_mode LowCardinality(String),
    sampled Bool,
    thinking Nullable(Bool),
    temperature Nullable(Float64),
    stream Bool,
    prompt_tokens UInt32,
    max_prompt_tokens Nullable(UInt32),
    cached_tokens UInt32,
    computed_tokens UInt32,
    completion_tokens UInt32,
    reasoning_tokens Nullable(UInt32),
    -- Prefix cache: the cap (blocks the prompt could reuse), planned, hit per tier, missed and why.
    cap_blocks UInt32,
    planned_blocks UInt32,
    hit_mem_blocks UInt32,
    hit_ssd_blocks UInt32,
    missed_blocks UInt32,
    miss_cause LowCardinality(String),
    restore_mem_ms Float64,
    restore_ssd_ms Float64,
    restore_build_ms Float64,
    vote_ms Float64,
    ssd_read_bytes UInt64,
    -- Restored tokens read from SSD files an earlier process wrote (reuse across a restart); NULL from older
    -- builds (unknown).
    reopened_tokens Nullable(UInt32),
    -- Timing (ms). decode_tok_s = (completion − 1) / (t_last − t_first).
    encode_ms Float64,
    queue_ms Float64,
    -- Waiting for memory because it did not fit even alone (part of queue_ms once it ran); 0 when it did not wait, and
    -- from older builds. Also set when it was then refused or its client left.
    memory_wait_ms Float64 DEFAULT 0,
    prefill_ms Float64,
    first_step_ms Nullable(Float64),
    ttft_ms Nullable(Float64),
    decode_ms Float64,
    decode_tok_s Nullable(Float64),
    total_ms Float64,
    -- DSpark (NULL in plain modes). accepted_by_depth[k] = cycles that accepted draft k.
    cycles Nullable(UInt32),
    accepted Nullable(UInt32),
    mean_per_cycle Nullable(Float64),
    accepted_by_depth Array(UInt32),
    finish_reason LowCardinality(String),
    error String,
    client_disconnect Bool,
    http_status UInt16,
    -- The request's priority field (0 when absent): lower is served earlier, negative runs ahead of the others.
    priority Int32 DEFAULT 0,
    -- The power target (quiet hours): 'none' or the target GPU watts per Mac ('120').
    throttle LowCardinality(String) DEFAULT 'none',
    -- Legacy admission snapshot: the engine's set (running and prefilling sequences, itself included) when the
    -- request joined it; 0 when it never joined. Not decode concurrency: see streams_* and leo.stream_segments.
    concurrency UInt32 DEFAULT 0,
    -- Live decoding streams over the request's rate clock (its stream_segments): stream-time-weighted mean, min,
    -- max, and the wall of prefill ticks inside its segments. NULL = unknown (no rate clock, or an older build).
    streams_mean Nullable(Float64),
    streams_min Nullable(UInt16),
    streams_max Nullable(UInt16),
    competing_prefill_ms Nullable(Float64)
)
ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMM(at)
ORDER BY (at, request_id)
SETTINGS non_replicated_deduplication_window = 1000;

-- One row per computed prefill chunk (source compute) or restored prefix block (source memory / ssd).
-- Compute wall_ms runs from first-half submit to final drain (chunks overlap); interval_ms is since the previous
-- chunk drained. Compute tok_s = 1000 * rows / coalesce(interval_ms, wall_ms), or 0 for a zero denominator.
-- Restore tok_s uses wall_ms. These are per-chunk estimates, not end-to-end prefill throughput.
CREATE TABLE IF NOT EXISTS leo.prefill_chunks
(
    at DateTime64(3, 'UTC'),
    run String,
    host LowCardinality(String),
    rank UInt8,
    request_id String,
    chunk UInt32,
    source LowCardinality(String),
    ctx_start UInt32,
    rows UInt32,
    wall_ms Float64,
    interval_ms Nullable(Float64),
    tok_s Float64,
    bytes Nullable(UInt64),
    -- The power target (quiet hours): 'none' or the target GPU watts per Mac ('120').
    throttle LowCardinality(String) DEFAULT 'none'
)
ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMM(at)
ORDER BY (request_id, source, chunk)
SETTINGS non_replicated_deduplication_window = 1000;

-- One row per block of decode steps (every 128 generated tokens, plus the final partial block).
CREATE TABLE IF NOT EXISTS leo.decode_blocks
(
    at DateTime64(3, 'UTC'),
    run String,
    host LowCardinality(String),
    rank UInt8,
    request_id String,
    block UInt32,
    ctx_start UInt32,
    ctx_end UInt32,
    tokens UInt32,
    wall_ms Float64,
    tok_s Float64,
    decode_mode LowCardinality(String),
    sampled Bool,
    cycles Nullable(UInt32),
    accepted Nullable(UInt32),
    mean_per_cycle Nullable(Float64),
    accepted_by_depth Array(UInt32),
    -- Cycles cut short by stop or max_tokens; not counted in cycles, accepted or accepted_by_depth.
    cut_cycles UInt32,
    -- The power target (quiet hours): 'none' or the target GPU watts per Mac ('120').
    throttle LowCardinality(String) DEFAULT 'none'
)
ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMM(at)
ORDER BY (request_id, block)
SETTINGS non_replicated_deduplication_window = 1000;

-- Per-rank memory and disk samples: every resources_interval_s (reason interval) and at request boundaries.
-- The counters (inserts .. pending) are cumulative since the rank started.
-- kv_live_bytes is a logical cache plus captured-block estimate at prefill end, not updated during decode;
-- request_end snapshots it before clearing. Rank 1 clears it at request end.
CREATE TABLE IF NOT EXISTS leo.resources
(
    at DateTime64(3, 'UTC'),
    run String,
    host LowCardinality(String),
    rank UInt8,
    reason LowCardinality(String),
    request_id String,
    footprint Nullable(UInt64),
    rss Nullable(UInt64),
    mlx_active Nullable(UInt64),
    mlx_cache Nullable(UInt64),
    mlx_peak Nullable(UInt64),
    iogpu_in_use Nullable(UInt64),
    sys_available Nullable(UInt64),
    kv_live_bytes Nullable(UInt64),
    prefix_mem_bytes Nullable(UInt64),
    prefix_mem_blocks Nullable(UInt64),
    prefix_ssd_bytes Nullable(UInt64),
    prefix_ssd_blocks Nullable(UInt64),
    ssd_free_bytes Nullable(UInt64),
    segment_bytes Nullable(UInt64),
    inserts Nullable(UInt64),
    mem_evictions Nullable(UInt64),
    mem_evicted_bytes Nullable(UInt64),
    ssd_evictions Nullable(UInt64),
    ssd_evicted_bytes Nullable(UInt64),
    ssd_writes Nullable(UInt64),
    ssd_write_bytes Nullable(UInt64),
    ssd_write_ms Nullable(Float64),
    ssd_write_skips Nullable(UInt64),
    pending Nullable(UInt64),
    -- SSD writeback: dirty payload bytes, of them spilled (evicted from memory, held for the writer), blocks
    -- waiting to retry a skipped or failed write, spilled blocks dropped unwritten (cumulative).
    prefix_dirty_bytes Nullable(UInt64),
    prefix_spilled_bytes Nullable(UInt64),
    ssd_retrying Nullable(UInt64),
    ssd_spill_drops Nullable(UInt64),
    ssd_spill_dropped_bytes Nullable(UInt64),
    -- Restart reuse: SSD files found at open and still held, loads of them (cumulative); the open's index (files,
    -- of them compatible, header scan ms, NULL while it runs) and files deleted by reason (cumulative).
    ssd_reopened_blocks Nullable(UInt64),
    ssd_reopened_hits Nullable(UInt64),
    ssd_startup_files Nullable(UInt64),
    ssd_startup_compatible Nullable(UInt64),
    ssd_index_ms Nullable(Float64),
    ssd_invalid_build Nullable(UInt64),
    ssd_invalid_foreign Nullable(UInt64),
    ssd_invalid_damaged Nullable(UInt64),
    -- Thermals: the fastest and slowest fan (RPM), a die temperature (°C), the thermal pressure
    -- (nominal / moderate / heavy / trapping / sleeping); NULL or '' when unread.
    fan_rpm Nullable(Float64),
    fan_rpm_min Nullable(Float64),
    temp_c Nullable(Float64),
    thermal_pressure LowCardinality(String),
    -- Power: mean W over the latest ~1 s window: the GPU (IOReport) and the whole Mac (SMC DC input).
    gpu_w Nullable(Float64),
    package_w Nullable(Float64)
)
ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMM(at)
ORDER BY (host, rank, at, reason)
SETTINGS non_replicated_deduplication_window = 1000;

-- Prefix-cache events: insert (with the evictions it caused), flush (stop, preemption), reject (a bad file).
-- A flush row: blocks/bytes written, left (still dirty, lost at exit), outcome (drained / deadline / failed),
-- skipped (write attempts under the free-disk reserve or failed) and dropped (spilled blocks over the bound).
CREATE TABLE IF NOT EXISTS leo.cache_events
(
    at DateTime64(3, 'UTC'),
    run String,
    host LowCardinality(String),
    rank UInt8,
    kind LowCardinality(String),
    reason LowCardinality(String),
    request_id String,
    blocks UInt32,
    bytes UInt64,
    ms Float64,
    mem_evicted UInt32,
    ssd_evicted UInt32,
    left Nullable(UInt32),
    outcome LowCardinality(String) DEFAULT '',
    skipped Nullable(UInt32),
    dropped Nullable(UInt32)
)
ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMM(at)
ORDER BY (host, rank, at, kind, request_id)
SETTINGS non_replicated_deduplication_window = 1000;

-- leoctl run/serve: launch, ready, drain, preempt, stop, exit.
-- leoctl rows use rank 0; decode_mode is empty when the default mode is selected.
CREATE TABLE IF NOT EXISTS leo.launches
(
    at DateTime64(3, 'UTC'),
    run String,
    host LowCardinality(String),
    rank UInt8,
    event LowCardinality(String),
    kind LowCardinality(String),
    label String,
    decode_mode LowCardinality(String),
    since_launch_ms Nullable(Float64),
    exit_code Nullable(Int32),
    -- The power target (quiet hours): 'none' or the target GPU watts per Mac ('120').
    throttle LowCardinality(String) DEFAULT 'none'
)
ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMM(at)
ORDER BY (at, run, event)
SETTINGS non_replicated_deduplication_window = 1000;

-- Rank 0, one row per run of scheduler ticks with the same load key (decoding, prefilling, throttle), cut at
-- 1000 ms; at = the run's end. A tick's interval runs from its scheduling instant to the next tick's (or to the
-- instant the engine goes idle): intervals tile busy wall time, idle time is in no row. decoding = live decoding
-- streams (prefilled, not ended) at the tick, prefilling = sequences in the prefill phase. decode_rows /
-- decode_ticks = batch width. decode_tokens = tokens reported to clients (useful tokens: no rejected drafts, no
-- stop token), startup_tokens = of them, those of a stream's first-token tick. prefill_tokens = prompt rows
-- computed (restored tokens excluded, replay included, decode anchor excluded). A row covers [at - wall_ms, at];
-- aggregate rates spread each row over the windows it overlaps, by overlap, and divide by the window's wall time
-- (idle included).
CREATE TABLE IF NOT EXISTS leo.load_intervals
(
    at DateTime64(3, 'UTC'),
    run String,
    host LowCardinality(String),
    rank UInt8,
    seq UInt64,
    wall_ms Float64,
    decoding UInt16,
    prefilling UInt16,
    queued_max UInt16,
    ticks UInt32,
    decode_ticks UInt32,
    decode_rows UInt32,
    prefill_ticks UInt32,
    decode_ms Float64,
    prefill_ms Float64,
    decode_tokens UInt32,
    startup_tokens UInt32,
    prefill_tokens UInt32,
    decode_mode LowCardinality(String),
    -- The engine's power target at the ticks (quiet hours): 'none' or the target GPU watts per Mac ('120').
    throttle LowCardinality(String) DEFAULT 'none'
)
ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMM(at)
ORDER BY (at, run, seq)
SETTINGS non_replicated_deduplication_window = 1000;

-- Rank 0, one row per segment of a decoding stream: a run of its tick intervals with the same load key, cut at
-- 2000 ms or 128 tokens; at = the segment's end. The rate clock starts at the end of the tick that reported the
-- stream's first token (that tick's tokens are not in any segment). closed_by: change (the load key changed),
-- limit (the cut), finish (the stream ended), cancel (cancelled at a tick boundary). tok_s = tokens / wall;
-- width_sum / ticks = the mean batch width of its decode ticks; prefill_ms = wall of prefill ticks inside it.
CREATE TABLE IF NOT EXISTS leo.stream_segments
(
    at DateTime64(3, 'UTC'),
    run String,
    host LowCardinality(String),
    rank UInt8,
    request_id String,
    seg UInt32,
    decoding UInt16,
    prefilling UInt16,
    ctx_start UInt32,
    tokens UInt32,
    wall_ms Float64,
    tok_s Float64,
    ticks UInt32,
    width_sum UInt32,
    prefill_ms Float64,
    closed_by LowCardinality(String),
    decode_mode LowCardinality(String),
    sampled Bool,
    -- The engine's power target over the segment (quiet hours): 'none' or the target GPU watts per Mac ('120').
    throttle LowCardinality(String) DEFAULT 'none'
)
ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMM(at)
ORDER BY (request_id, seg)
SETTINGS non_replicated_deduplication_window = 1000;

-- Columns added after the tables were first created. Idempotent, so applying this file again is safe on old
-- and new tables alike. Apply before syncing binaries that write them: until then the server drops the new values, or
-- refuses the inserts (input_format_skip_unknown_fields = 0).
ALTER TABLE leo.requests ADD COLUMN IF NOT EXISTS throttle LowCardinality(String) DEFAULT 'none';
ALTER TABLE leo.prefill_chunks ADD COLUMN IF NOT EXISTS throttle LowCardinality(String) DEFAULT 'none';
ALTER TABLE leo.decode_blocks ADD COLUMN IF NOT EXISTS throttle LowCardinality(String) DEFAULT 'none';
ALTER TABLE leo.launches ADD COLUMN IF NOT EXISTS throttle LowCardinality(String) DEFAULT 'none';
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS fan_rpm Nullable(Float64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS fan_rpm_min Nullable(Float64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS temp_c Nullable(Float64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS thermal_pressure LowCardinality(String);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS gpu_w Nullable(Float64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS package_w Nullable(Float64);
ALTER TABLE leo.requests ADD COLUMN IF NOT EXISTS concurrency UInt32 DEFAULT 0;
ALTER TABLE leo.requests ADD COLUMN IF NOT EXISTS max_prompt_tokens Nullable(UInt32);
ALTER TABLE leo.requests ADD COLUMN IF NOT EXISTS reopened_tokens Nullable(UInt32);
ALTER TABLE leo.requests ADD COLUMN IF NOT EXISTS priority Int32 DEFAULT 0;
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS prefix_dirty_bytes Nullable(UInt64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS prefix_spilled_bytes Nullable(UInt64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS ssd_retrying Nullable(UInt64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS ssd_spill_drops Nullable(UInt64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS ssd_spill_dropped_bytes Nullable(UInt64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS ssd_reopened_blocks Nullable(UInt64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS ssd_reopened_hits Nullable(UInt64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS ssd_startup_files Nullable(UInt64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS ssd_startup_compatible Nullable(UInt64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS ssd_index_ms Nullable(Float64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS ssd_invalid_build Nullable(UInt64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS ssd_invalid_foreign Nullable(UInt64);
ALTER TABLE leo.resources ADD COLUMN IF NOT EXISTS ssd_invalid_damaged Nullable(UInt64);
ALTER TABLE leo.cache_events ADD COLUMN IF NOT EXISTS outcome LowCardinality(String) DEFAULT '';
ALTER TABLE leo.cache_events ADD COLUMN IF NOT EXISTS skipped Nullable(UInt32);
ALTER TABLE leo.cache_events ADD COLUMN IF NOT EXISTS dropped Nullable(UInt32);
ALTER TABLE leo.requests ADD COLUMN IF NOT EXISTS streams_mean Nullable(Float64);
ALTER TABLE leo.requests ADD COLUMN IF NOT EXISTS streams_min Nullable(UInt16);
ALTER TABLE leo.requests ADD COLUMN IF NOT EXISTS streams_max Nullable(UInt16);
ALTER TABLE leo.requests ADD COLUMN IF NOT EXISTS competing_prefill_ms Nullable(Float64);
ALTER TABLE leo.requests ADD COLUMN IF NOT EXISTS memory_wait_ms Float64 DEFAULT 0;
