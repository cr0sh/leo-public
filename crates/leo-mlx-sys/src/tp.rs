//! The bridge for the RDMA transport, TpAllSum, window kernels and Engram CPU ops (cpp/tp; cpp/tp.{h,cc}),
//! and JACCL. leo-tp wraps it.
//!
//! TpAllSum's metallib (`tpc_kernels.metallib`, built by build.rs) is embedded ([`TPC_METALLIB`]). cpp/tp's
//! all_sum.cpp loads it by name from the directory of its own binary; `tp_load_metallib` loads it first from the
//! directory given, and MLX's library cache (keyed by name) then serves all_sum.cpp's look-up.

/// The window roles of `window_kernel` (window_kernel.h `WindowRole`).
pub const ROLE_PRODUCE: i32 = 0;
pub const ROLE_CONSUME: i32 = 1;

/// The file name of TpAllSum's metallib.
pub const METALLIB: &str = "tpc_kernels.metallib";

/// TpAllSum's metallib (cpp/tp/tpc.metal).
pub const TPC_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tpc_kernels.metallib"));

#[cxx::bridge(namespace = "leo")]
pub mod ffi {
    /// The `tpc::Config` fields set at init (the rest keep their defaults).
    struct TpInit {
        /// 0 listens, 1 connects.
        rank: i32,
        /// Rank 1: the IPv4 of rank 0 for the TCP control connection.
        peer: String,
        port: i32,
        /// Payload bytes of one message.
        nbytes: u32,
        /// Poll bound of every GPU spin.
        maxpolls: u32,
        watchdog_ms: f64,
        boot_timeout_s: f64,
        /// Link keep-alive period (0 = off).
        keepalive_us: f64,
        /// RDMA devices to the peer, one link each (1 or 2).
        devices: Vec<String>,
    }

    /// The prefill Engram stager's counters since it was made (`engram_stager_counters`).
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    struct EngramStageCounters {
        /// Jobs staged; stages declined because 2 * cap jobs were alive; jobs dropped before an op took them
        /// (replaced, over the cap, cleared, or the stager gone); jobs the reader failed.
        jobs: u64,
        declined: u64,
        dropped: u64,
        failed: u64,
        /// Page extents advised for jobs.
        extents: u64,
        /// Rows of the chunks read into staging, by the reader and by the split reads' ops.
        staged_rows: u64,
        /// Rows the split reads' ops copied from it.
        copied_rows: u64,
        /// Rows ops with a job copied from the mmap instead (not staged in time, or failed).
        fallback_rows: u64,
        /// Rows the split reads' ops with a job advised.
        advised_rows: u64,
        /// Of the split reads' ops with a job: the time from their start to the end of their wait for its layout, how
        /// many waits hit the deadline, and how many ops found rows missing.
        wait_ns: u64,
        timeouts: u64,
        incomplete: u64,
        /// Pages advised for the requests in line (`Stager::ahead`).
        ahead_pages: u64,
        /// Jobs alive now (untaken, held by an op, or finishing their reads).
        live: u64,
    }
    /// The native timeline's clock check (`timeline_clock_probe`; cpp/tp/timeline.h `ClockProbe`): every value
    /// is in ns of the mach-absolute-time domain ([`timeline_now_ns`]).
    #[derive(Debug, Clone, Copy)]
    struct TimelineClockProbe {
        /// Host stamps around `commit`.
        commit_ns: u64,
        commit_return_ns: u64,
        /// The host saw the kernel's start flag.
        started_seen_ns: u64,
        /// The host released the kernel (1 ms after `started_seen_ns`).
        release_ns: u64,
        /// `MTLCommandBuffer.GPUStartTime` / `GPUEndTime`.
        gpu_start_ns: u64,
        gpu_end_ns: u64,
        /// The completed handler ran (0: not within 1 s of the wait's return).
        completed_ns: u64,
        /// The kernel's spins before it saw the release.
        polls: u32,
        /// The start flag was seen within the timeout.
        started: bool,
        /// `MTLCommandBufferStatus` (4 = completed).
        status: u64,
        /// The kernel's encoder's stage-boundary samples, mapped to this clock (0: the device cannot sample).
        pass_start_ns: u64,
        pass_end_ns: u64,
    }

    /// Logical pairing counts; usable in tests without a recording session.
    #[derive(Debug, Clone, Copy)]
    struct SignpostStats {
        begins: u64,
        ends: u64,
        gpu_begins: u64,
        gpu_ends: u64,
        truncated: u64,
        active: u64,
    }

    unsafe extern "C++" {
        include!("leo-mlx-sys/cpp/tp.h");

        #[namespace = "mlx::core"]
        #[cxx_name = "array"]
        type MlxArray = crate::shim::MlxArray;
        type ArrayList = crate::shim::ArrayList;
        type KernelArgs = crate::shim::KernelArgs;

        /// A JACCL group.
        type Group;
        /// engram.cpp's `Rows` (one Engram table's rows from an mmap of its safetensors file).
        type EngramRows;
        /// Engram tables, one per layer (the hash op's prefetch, the prefill's stager).
        type EngramTables;
        /// engram.cpp's `Hasher` (the Engram n-gram hash).
        type EngramHasher;
        /// engram_stage.h's `Stager` (the prefill's Engram rows staged ahead of their ops).
        type EngramStager;

        /// Empty when a GPU trace document capture can start in this process, else why not.
        fn gpu_capture_unsupported() -> String;
        /// Starts a capture of the GPU queue into the absolute `path` (see cpp/tp/gpu_capture.h).
        fn gpu_capture_start(path: &str) -> Result<()>;
        fn gpu_capture_stop() -> Result<()>;

        /// The rank explicitly enabled Instruments instrumentation.
        fn signpost_enabled() -> bool;
        fn signpost_start(rank: i32);
        fn signpost_stop();
        /// Returns an interval token (0 when disabled or not an allowlisted phase).
        fn signpost_begin(name: &str, id: u64, request_id: u64, count: u64) -> u64;
        fn signpost_end(token: u64, request_id: u64, count: u64);
        fn signpost_event(name: &str, id: u64, request_id: u64, count: u64, aux: u64);
        fn signpost_stats() -> SignpostStats;

        /// Now in ns of the mach-absolute-time domain (ticks × numer / denom): the native timeline's clock
        /// (cpp/tp/timeline.h defines the rows). Usable whether or not the timeline is on.
        fn timeline_now_ns() -> u64;
        /// The native timeline records (`LEO_TIMELINE=1` at process start, or `timeline_start`), and has not
        /// reached its event limit.
        fn timeline_enabled() -> bool;
        /// Writes every buffered timeline event and a `timeline_end` row to the file. Thread-safe; call it on
        /// orderly ends that skip `exit` handlers (a signal-driven stop). No-op when the timeline never started.
        fn timeline_flush();
        /// Starts the native timeline into `path` (normally done at process start from `LEO_TIMELINE=1`,
        /// `LEO_RUN_DIR`, `LEO_TIMELINE_MAX_EVENTS`); `max_events` 0 = the default. Fails when already started.
        fn timeline_start(path: &str, max_events: u64) -> Result<()>;
        /// The GPU/host clock check: one spin kernel on its own Metal queue, released by the host.
        fn timeline_clock_probe(timeout_ms: f64) -> Result<TimelineClockProbe>;
        /// Tests: records `n` `tpc_encode` rows from the calling thread back to back.
        fn timeline_test_burst(n: u64);
        /// Whether any MLX or JACCL timeline/signpost hook is installed.
        fn timeline_hooks_installed() -> bool;
        /// Turns compute-pass timestamps on (normally `LEO_TIMELINE_PASSES=1` at process start) with `pairs`
        /// sample pairs (0 = the default) after [`timeline_start`]; cpp/tp/compute_pass.h. Fails without a started
        /// timeline or when already on.
        fn timeline_passes_start(pairs: u32) -> Result<()>;
        /// Loads `dir`/tpc_kernels.metallib into MLX's library cache as "tpc_kernels" and builds TpAllSum's
        /// pipelines (`warm_kernels`). Before any TpAllSum.
        fn tp_load_metallib(dir: &str) -> Result<()>;
        /// Connects to the peer (blocks until it is there). After `tp_load_metallib`.
        fn tp_init(c: &TpInit) -> Result<()>;
        fn tp_check() -> Result<()>;
        fn tp_abort(why: &str) -> Result<()>;
        fn tp_shutdown();
        /// The last seq encoded on `link`.
        fn tp_encoded(link: u32) -> Result<u32>;
        /// `tpc_split`: the rows of a `msgs`-row TpAllSum that go LL to link 0 with `links` links, the rest dense to
        /// link 1 (all of them below [`tp_dense_min`] rows or with one link).
        fn tp_split(msgs: u32, links: u32) -> u32;
        /// `TPC_DENSE_MIN`: the rows from which a TpAllSum on two links is split, its later rows dense on link 1.
        fn tp_dense_min() -> u32;
        fn tp_inject_hang(link: u32, seq: u32) -> Result<()>;
        fn tp_inject_drop(link: u32, seq: u32) -> Result<()>;
        fn tp_stats_json() -> Result<String>;
        fn tp_all_sum(x: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        #[allow(clippy::too_many_arguments)]
        fn tp_all_sum_unit(
            x: &MlxArray,
            window: &MlxArray,
            window1: &MlxArray,
            seq: u32,
            seq1: u32,
            send_off: i64,
            recv_off: i64,
            maxpolls: u32,
            msgs: u32,
            slots: u32,
            stride: u32,
            links: u32,
        ) -> Result<UniquePtr<MlxArray>>;

        fn tp_set_jit_prefix(prefix: &str);
        #[allow(clippy::too_many_arguments)]
        fn tp_window_kernel_unit(
            name: &str,
            source: &str,
            args: &KernelArgs,
            role: i32,
            producer: &ArrayList,
            window: &MlxArray,
            seq: u32,
            send_off: u64,
            recv_off: u64,
            maxpolls: u32,
            count_per_tg: u32,
            messages: u32,
            unit_stride: u32,
            unit_slots: u32,
        ) -> Result<UniquePtr<ArrayList>>;
        fn tp_window_kernel_context(
            name: &str,
            source: &str,
            args: &KernelArgs,
            role: i32,
            producer: &ArrayList,
            count_per_tg: u32,
            messages: u32,
        ) -> Result<UniquePtr<ArrayList>>;

        fn jaccl_init() -> Result<UniquePtr<Group>>;
        fn group_rank(g: &Group) -> i32;
        fn group_size(g: &Group) -> i32;
        fn group_all_sum(x: &MlxArray, g: &Group) -> Result<UniquePtr<MlxArray>>;
        fn group_all_gather(x: &MlxArray, g: &Group) -> Result<UniquePtr<MlxArray>>;

        fn engram_rows_new(
            path: &str,
            w_off: i64,
            w_rows: i64,
            w_rowbytes: i64,
            s_off: i64,
            s_rowbytes: i64,
            cap: usize,
        ) -> Result<UniquePtr<EngramRows>>;
        fn engram_retain(
            r: &EngramRows,
            ids: &[i64],
            start: usize,
            w: &MlxArray,
            s: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;
        fn engram_retained_bytes(r: &EngramRows) -> usize;
        fn engram_retained_hits(r: &EngramRows) -> usize;
        /// The file's pieces of 1 GiB, and moving one's cached pages to the kernel's inactive list (engram.cpp
        /// `Table::deactivate`).
        fn engram_rows_pieces(r: &EngramRows) -> usize;
        fn engram_rows_deactivate(r: &EngramRows, piece: usize) -> Result<()>;
        fn engram_rows_call(r: &EngramRows, ids: &MlxArray) -> Result<UniquePtr<ArrayList>>;
        /// One row op for the ids of every array of `ids` (at least one, i64 [1, R_i, E]), in order.
        fn engram_rows_call_joined(r: &EngramRows, ids: &ArrayList)
        -> Result<UniquePtr<ArrayList>>;
        /// The row op with the job `s` staged for this table (`r` itself, as `s` was made with it) and `key`, if any
        /// (cpp/tp/engram_stage.h).
        fn engram_rows_call_staged(
            r: &EngramRows,
            ids: &MlxArray,
            s: &EngramStager,
            key: i64,
            owned: bool,
        ) -> Result<UniquePtr<ArrayList>>;
        /// A stager of `tables`' rows keeping at most `cap` untaken jobs and 2 * `cap` live ones; fails when its
        /// thread cannot start.
        fn engram_stager_new(tables: &EngramTables, cap: usize) -> Result<UniquePtr<EngramStager>>;
        /// Queues a job; true when queued (engram_stage.h `Stager::stage`).
        fn engram_stager_stage(
            s: &EngramStager,
            table: i32,
            key: i64,
            ids: &[i64],
            carry: bool,
        ) -> bool;
        fn engram_stager_clear(s: &EngramStager, keep_carried: bool);
        fn engram_stager_discard(s: &EngramStager, table: i32, key: i64) -> bool;
        /// The requests in line, and rows one of them will read, ascending (engram_stage.h `Stager::ahead`).
        fn engram_stager_set_line(s: &EngramStager, ids: &[u64]);
        fn engram_stager_ahead(s: &EngramStager, id: u64, table: i32, rows: &[i64]);
        fn engram_stager_untaken(s: &EngramStager) -> usize;
        fn engram_stager_wait_idle(s: &EngramStager, ms: i32) -> bool;
        fn engram_stager_counters(s: &EngramStager) -> EngramStageCounters;
        /// Test hook: injected faults of every stager in the process (engram_stage.h `test_fault`).
        fn engram_stage_test_fault(mode: i32);
        /// Test hook: the longest a split read's op waits for its job's layout (engram_stage.h `wait_ms`).
        fn engram_stage_test_wait(ms: i32);
        fn engram_tables_new() -> UniquePtr<EngramTables>;
        fn engram_tables_push(t: Pin<&mut EngramTables>, r: &EngramRows);
        #[allow(clippy::too_many_arguments)]
        fn engram_hasher_new(
            token_map: &[i64],
            multipliers: &[i64],
            primes: &[i64],
            offsets: &[i64],
            pad_id: i64,
            layers: i32,
            depth: i32,
            heads: i32,
            prefetch: &EngramTables,
        ) -> Result<UniquePtr<EngramHasher>>;
        fn engram_hasher_call(
            h: &EngramHasher,
            token: &MlxArray,
            history: &MlxArray,
        ) -> Result<UniquePtr<ArrayList>>;
    }
}

pub use ffi::*;
