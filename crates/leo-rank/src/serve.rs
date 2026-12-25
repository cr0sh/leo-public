//! Serving mode (`leo-rank [--decode MODE]` with no subcommand), started on both hosts by `leoctl serve` (which
//! passes `leoctl serve -- <args>` to both ranks alike):
//!
//! 0. `--decode` ([`Args`]) picks how requests decode: `d5` (the default, [`DEFAULT_SERVE_MODE`]: DSpark d5,
//!    the draft loaded), `d<K>` (DSpark with K drafts per cycle; greedy `d1` is token-identical to plain) or `plain`
//!    (no draft loaded). DSpark runs greedy requests (temperature 0) speculatively with plain's tokens, and sampled
//!    ones by speculative sampling (plain sampling's distribution, other tokens for the same seed). No logit bias
//!    in either mode.
//! 1. Both ranks load on their MLX thread ([`Rank::open`]: TP init, weights, model and the draft for a DSpark mode).
//!    Rank 0 loads its codec and chat format (`<model_dir>/tokenizer.json`, [`DeepseekV41Chat`]) and the context
//!    limit ([`context_tokens`]) first, so a bad tokenizer fails before the load. Rank 1 does no text processing:
//!    it only ever receives token ids and sampling values.
//!    Image input ([`crate::vision_choice`]): both ranks decide it alike from the flags, leo.toml and the model dir's
//!    `provenance.json`: on by default for the pinned 1214 checkpoint (rank 0 loads the encoder from leo.toml's
//!    `hf_snapshot`), off for a file-mode model dir or another checkpoint; `--no-vision` turns it off and
//!    `--vision-weights DIR` names the weights instead. Rank 0 checks its source (pairing with the model dir's
//!    provenance, the layout from the headers) before the load too; rank 1 never reads it. Once loaded, both ranks
//!    confirm they agree on it (`same_on_ranks`, every launch) and on the memory floor ([`RankEnv::floor_bytes`]) before
//!    the engine starts.
//! 2. The control channel: rank 0 listens on `rank0_addr:ports.control` and accepts one connection; rank 1
//!    connects, retrying for up to [`CONNECT_LIMIT`].
//! 3. The engine runs on the MLX thread: rank 0 `run_leader` (behind an `EngineHandle`), rank 1
//!    `run_follower`; the Hello exchange (config, layout, build) comes first.
//! 4. The prefix cache ([`crate::prefix`]): both ranks open their own `BlockCache` under `prefix-cache` in
//!    Leo's data dir (`leo_paths::prefix_cache_dir`; `--prefix-dir` names another directory, e.g. an isolated
//!    test cache) with the budgets `--prefix-mem-gib` and `--prefix-ssd-gib`
//!    (0 turns a tier off; both 0 serve with `NoCache` and no capture), vote on block lineage, and flush the
//!    memory tier to SSD on a clean stop ([`crate::stop`]). The memory budget comes off the prefill memory guard's
//!    available memory.
//! 5. Rank 0 serves HTTP on `127.0.0.1:ports.http` from its main thread, bound only once the model has loaded
//!    and, with vision on, the vision encoder has loaded and warmed up (`/v1/models` then lists image input;
//!    `leoctl serve`'s readiness probe is `GET /v1/models`). Rank 1 serves no HTTP.
//!    SIGUSR1 stops acceptance and drains requests for `--drain-grace` seconds before cancellation; the drain also
//!    stops the pacing (below), so the remaining work runs at full speed.
//! 6. `--throttle none|N|quiet` ([`ThrottleArg`]): rank 0's engine asks it for the engine-wide GPU power target
//!    (watts per Mac) at each admission (`quiet`: [`quiet_watts`] of leo.toml `[quiet]` and `quiet.json` in
//!    the state dir, in `$TZ`'s local time) and sends it to rank 1 in its ticks. Both ranks sample their GPU
//!    power (`leo_obs::power`); rank 1 reports its own to rank 0, whose controller turns the higher of the two
//!    into the gaps both ranks rest (`leo_engine::pacer`). Rank 1 ignores the flag.
//! 7. Rank 0's engine runs up to leo.toml's `[serve] max_sequences` requests at once ([`RankEnv::max_sequences`]),
//!    interleaved (and up to `[serve] priority_slots` more requests with a negative `priority`), admitting a queued one only while its memory [`Ledger`] has room: the prefill guard's budget,
//!    [`KV_BYTES_PER_TOKEN`] per prompt and `max_tokens` token of every running request (at most the context),
//!    and the prefill's transient above the KV for uncached and replayed tokens.
//!    Plain sequences decode together in batched plain steps ([`RankModel`](crate::rank::RankModel)'s `decode_batch`),
//!    and speculative ones in batched cycles once `[serve] dspark_batch_from` of them run
//!    ([`RankEnv::dspark_batch_from`]; `RankModel`'s `spec_step_batch` calls `Cycle::step_batch`), else they take turns.
//!    Unthrottled prefill can batch whole grid-aligned tails with no planned prefix restore, from
//!    [`RankEnv::prefill_batch_from`] tails on and at most [`RankEnv::prefill_batch_rows`] total rows.
//!
//! Errors: a failure on the MLX thread aborts the transport (the peer's spins end within their bound), logs
//! it and exits the process: 7 for a refused weights choice, else 1. Rank 1 exits 0 when rank 0 shuts the
//! engine down or closes the channel while idle. An HTTP server error exits 1.

use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use leo_engine::timeline::ServeTimeline;
use leo_engine::{
    Calibration, DeepStep, Engine, EngineHandle, Hello, LADDER, Ledger, MemoryGuard, NoCache,
    Patience, PowerSource, PrefixCache, STEPS, StepModel, ThrottleSource, run_follower, run_leader,
};
use leo_model::{BlockState, Config, PREFIX_BLOCK};
use leo_server::ServerConfig;
use leo_tp::Collective;

use crate::chat::{CHECKPOINT_NAME, DeepseekV41Chat, MODEL_ID};
use crate::codec::TokCodec;
use crate::env::RankEnv;
use crate::prefix::{BlockCache, StoreConfig, agree_on_ranks};
use crate::rank::{
    DEFAULT_SERVE_MODE, Drafts, MLX_CACHE_LIMIT, Mode, Rank, RankCache, RankModel, build_pipelines,
    exit_code, min_on_ranks, run_on_mlx_thread, same_on_ranks,
};
use crate::vision_choice::{VisionChoice, choose};

/// How long one rank waits for the other's end of the control channel once it has loaded.
pub const CONNECT_LIMIT: Duration = Duration::from_secs(120);
/// `max_tokens` of a `/v1/completions` request that names none (chat takes the chat format's default).
pub const DEFAULT_MAX_TOKENS: u32 = 4096;
/// The largest projected-row cache, MiB: the one [`VISION_RESERVE_BYTES`] accounts for (`--vision-cache-mib`'s cap).
const VISION_CACHE_MAX_MIB: u64 = (crate::vision_admit::CACHE_BYTES >> 20) as u64;
/// Rank 0's vision encoder process footprint at the maximum grid, weights (0.97 GB) included: the standalone
/// measurement in docs/vision-encoder.md (2.38 GB MLX peak, 4.5 GB process footprint).
const VISION_ENCODER_BYTES: u64 = 4_500_000_000;
/// Projected rows outside the cache: the engine's live-row budget ([`leo_engine::vision::MAX_LIVE_IMAGE_BYTES`],
/// queued and running image requests together) and one request's rows being encoded for a resubmission (under the
/// single preparation slot, before they move under that budget).
const VISION_PERMIT_BYTES: u64 = 2 * leo_engine::vision::MAX_LIVE_IMAGE_BYTES;
/// Image files kept for a re-encode: [`leo_server::HELD_IMAGE_REQUESTS`] requests of at most the per-request file
/// limit.
const VISION_HELD_FILE_BYTES: u64 =
    leo_server::HELD_IMAGE_REQUESTS as u64 * crate::vision_admit::LIMITS.max_request_encoded_bytes;
/// The decode working set ([`crate::vision_admit::LIMITS`]' `max_decoded_bytes`, 448 MiB: one image decoded at a
/// time), the buffered HTTP bodies (four upload slots of at most 2 MiB, the most with images; a longer text body comes out of the
/// floor, vision or not), host image buffers and uncertainty (with the held files, about 1.5 GiB).
const VISION_SLACK_BYTES: u64 = 1408 << 20;
/// Rank 0's fixed headroom for vision (about 6 GiB), the sum of its parts: the encoder footprint, the projected-row
/// cache cap ([`VISION_CACHE_MAX_MIB`]; `--vision-cache-mib` may only lower it), the live rows, the held files and the
/// slack. Each is bounded at its peak concurrency: the encoder worker runs one job (one decode and one encode) at a
/// time; one preparation runs at a time; at most [`leo_server::HELD_IMAGE_REQUESTS`] requests keep files for a
/// re-encode; the engine refuses an image request whose rows exceed its live budget. It stays in the guard's floor
/// across idle resampling (so it also reserves the weights after they become resident and appear in memory
/// samples); scheduler image-row charges remain separate. Rank 1 has no encoder, cache or files and no reserve: it
/// holds only the rows it receives in image frames for requests rank 0 admitted under its live-row budget (it checks
/// each tick's frames against the same cap), and the leader's row charges price live rows against the tighter Mac's
/// availability.
const VISION_RESERVE_BYTES: u64 = VISION_ENCODER_BYTES
    + (VISION_CACHE_MAX_MIB << 20)
    + VISION_PERMIT_BYTES
    + VISION_HELD_FILE_BYTES
    + VISION_SLACK_BYTES;

/// `floor` ([`RankEnv::floor_bytes`]) and, with vision on, rank 0's reserve.
fn vision_floor(floor: u64, enabled: bool) -> u64 {
    floor.saturating_add(if enabled { VISION_RESERVE_BYTES } else { 0 })
}

// The peer-row cache can fill after the idle sample. Reserve its full
// payload and index at every calibrated cache level and in the fallback.
fn prefill_floor(floor: u64, vision: bool) -> u64 {
    vision_floor(floor, vision) + leo_tp::engram::RETAINED_BYTES as u64
}
fn vision_startup_fits(floor: u64, available: u64, prefix_budget: u64) -> bool {
    available >= vision_floor(floor, true).saturating_add(prefix_budget)
}
/// The prefill memory model of [`leo_engine::MemoryGuard`]: the prefill takes `PREFILL_FIXED_BYTES +
/// PREFILL_BYTES_PER_TOKEN · tokens` of the memory available at the last idle sample. Measured in
/// docs/ops.md section 8.
///
/// This is the fallback pricing (the full 20 GB MLX cache limit, 3 GB beyond the cache and a per-row slope), used beside
/// [`DEEP_GROWTH`] for prompts beyond [`PREFILL_GROWTH`]'s envelope, alone where that has no entry, and by anything without
/// a calibration.
pub const PREFILL_FIXED_BYTES: u64 = 23_000_000_000;
pub const PREFILL_BYTES_PER_TOKEN: u64 = 25_000;
/// The MLX buffer cache limits the engine may run prefills under, largest first (the first is [`MLX_CACHE_LIMIT`],
/// what a rank opens with). Lowering a limit trims the cache at the next allocation; ops.md section 8 measured the
/// prefill's cost at each.
pub const CACHE_LADDER: [u64; LADDER] = [
    MLX_CACHE_LIMIT as u64,
    12_000_000_000,
    8_000_000_000,
    4_000_000_000,
];
/// The most memory a prefill took beyond the refill of its cache, per prefill-row step and cache limit
/// ([`CACHE_LADDER`]): the largest measured values (2026-12-14, both ranks, natural text, ops.md section 8) times
/// 1.1, rounded up to 0.1 GB. Up to 704 rows (a prefix hit's suffix and replay window), up to 2,048 rows, up to
/// 131,072 rows (the longest measured prompt). 2,048-row prompts were measured at the 20 GB limit only; the lower
/// limits take the larger steps' values.
///
/// Known gap: on 2026-12-24, counted every 3 ms, hits inside the last step at 20 GB lowered the counted available bytes by
/// up to 5.90 GB beyond the refill, more than this entry and their KV and blocks (5.03 GB). At most 4.03 GB was memory
/// really taken; the rest was file cache the kernel moved to its active queue (docs/ops.md, "What the 20 GB entry misses").
pub const PREFILL_GROWTH: [(usize, [u64; LADDER]); STEPS] = [
    (704, [1_200_000_000; LADDER]),
    (
        2_048,
        [2_300_000_000, 4_900_000_000, 5_500_000_000, 6_500_000_000],
    ),
    (
        131_072,
        [4_500_000_000, 4_900_000_000, 5_500_000_000, 6_500_000_000],
    ),
];
/// The growth of text prompts past [`PREFILL_GROWTH`]'s envelope, by computed rows (with the 128-row replay of a hit),
/// last prefilled position and cache limit ([`CACHE_LADDER`]). None: not measured at that limit. An entry is max(1.15 g,
/// g + 0.5 GB) of the largest growth g measured on either Mac, rounded up to 0.1 GB; of the entries that cover a prefill
/// the smallest is its price. A hit priced by its own rows is judged by the steady part of the idle samples
/// ([`crate::steady`]). docs/ops.md section 8, "Hits past the envelope" and "Prompts up to 1M tokens", has the measurements;
/// below, cached + new tokens and g in GB, as recorded: some starts were counted too low, and "Measured again" there says why
/// the entries stay.
pub const DEEP_GROWTH: &[DeepStep] = &[
    // 2026-12-24: 262,016 + 576, 1.83.
    DeepStep {
        rows: 704,
        end: DEEP_END,
        growth: [None, None, None, Some(2_400_000_000)],
    },
    // 2026-12-24: 262,016 + 2,036, 2.41.
    DeepStep {
        rows: 2_176,
        end: DEEP_END,
        growth: [None, None, None, Some(3_000_000_000)],
    },
    // 2026-12-24: 161,280 + 8,153 and + 8,133 at once with a third queued, 5.17.
    DeepStep {
        rows: 16_512,
        end: DEEP_END,
        growth: [None, None, None, Some(6_000_000_000)],
    },
    // 2026-12-25, any number of rows, cold prompts too. 20 GB: a cold prompt of 291,383 tokens, 5.43. 4 GB: 487,424 +
    // 65,520, 5.95.
    DeepStep {
        rows: usize::MAX,
        end: 552_960,
        growth: [Some(6_300_000_000), None, None, Some(6_900_000_000)],
    },
    // 2026-12-25: 1,046,400 + 576, 2.70 at 20 GB and 2.64 at 4 GB.
    DeepStep {
        rows: 704,
        end: CONTEXT,
        growth: [Some(3_200_000_000), None, None, Some(3_200_000_000)],
    },
    // 2026-12-25. 20 GB: 1,046,400 + 2,047, 5.66. 4 GB: 1,044,480 + 2,036, 4.50.
    DeepStep {
        rows: 2_176,
        end: CONTEXT,
        growth: [Some(6_600_000_000), None, None, Some(5_200_000_000)],
    },
    // 2026-12-25: 1,028,096 + 16,370 and 999,424 + 16,360 at once with a third queued, 7.59 at 20 GB and 7.93 at 4 GB. A cold
    // prompt of 1,046,518 tokens took 7.24 and 6.95.
    DeepStep {
        rows: usize::MAX,
        end: CONTEXT,
        growth: [Some(8_800_000_000), None, None, Some(9_200_000_000)],
    },
];
/// The last position the hits of 2026-12-24 covered.
pub const DEEP_END: usize = 266_240;
/// The context the prompts of 2026-12-25 were measured to.
const CONTEXT: usize = 1_048_576;
/// How many requests at once the measured growths and [`KV_LINE`] add up for, per cache limit, with a prompt past the
/// envelope among them: nine near 1M took 22.5 GB beyond the 4 GB limit where the sum is 32.3 (2026-12-25, docs/ops.md
/// section 8, "Prompts up to 1M tokens").
const AT_ONCE: [usize; LADDER] = [9, 2, 2, 9];
/// What rank 0's guard prices a prefill by: the tables above, the KV bytes per token, and the prefix tier's
/// blocks: [`PREFIX_BLOCK`] tokens each, `block_bytes` the length of one full block in a rank's memory tier
/// (`BlockState::byte_len` of the model's layout, which `run_engine` takes from the model's config) with a quarter
/// added. A request inserts at most `ceil(prompt / PREFIX_BLOCK)` blocks when it ends. With an SSD tier the writer may
/// also hold `spill_bytes` of evicted blocks beyond the memory budget ([`StoreConfig::SPILL`]): an insert grows the
/// memory tier and the spill together by at most its own bytes, so the spill only adds to the room those inserts may
/// fill. Built once per process.
pub fn calibration(block_bytes: u64, spill_bytes: u64) -> &'static Calibration {
    Box::leak(Box::new(Calibration {
        ladder: CACHE_LADDER,
        growth: PREFILL_GROWTH,
        kv_line: KV_LINE,
        prefix_block_tokens: PREFIX_BLOCK,
        prefix_block_bytes: block_bytes.saturating_add(block_bytes / 4),
        prefix_spill_bytes: spill_bytes,
        deep: DEEP_GROWTH,
        open_end: DEEP_END,
        at_once: AT_ONCE,
    }))
}
/// Resident memory reserved by the admission [`Ledger`] per token a sequence may hold: its compressed KV and
/// index rows (890 B/token), windows and growth buffers, measured at 2,779 B/token after a 16K prompt and
/// 1,925 B/token after 128K (docs/ops.md section 8), rounded up to 3,000. Prefix capture keeps only range metadata.
/// The rest of [`PREFILL_BYTES_PER_TOKEN`] is the transient of the uncached and replayed tokens,
/// counted for one prefill at a time.
///
/// Below some 118,000 tokens a sequence can hold more than this, at most 0.14 GB (at 4,100 tokens): what a last chunk leaves
/// does not depend on the prompt's length. It is not priced (docs/ops.md section 8, "Prompts up to 1M tokens").
pub const KV_BYTES_PER_TOKEN: u64 = 3_000;
/// `(bytes, bytes per token)`: what a prompt past the envelope and its output are charged instead of
/// [`KV_BYTES_PER_TOKEN`] once they have more than 228,571 tokens, unless the output could pass the context: nothing stops
/// it there.
/// Both buffers of every slot, one more of the largest layer's while they grow, and what the last chunk leaves need at
/// most 157.6 MB + 2,300 B per token at every length up to 1M (computed from `leo_model`'s growth rule, 2026-12-25);
/// measured 1,899 B per token at 1M.
const KV_LINE: (u64, u64) = (160_000_000, 2_300);
/// The interval between connect / accept attempts.
const POLL: Duration = Duration::from_millis(100);
/// How long the exit paths give buffered spans and rows (leoctl stop waits 5 s before SIGKILL).
const OBS_SHUTDOWN: Duration = Duration::from_secs(2);
/// The most a start waits for the prefix store's header index before serving (each rank, in parallel; inside
/// [`CONNECT_LIMIT`]). A full 64 GiB SSD tier is about 19,000 full-block files: one small header read each.
const STARTUP_INDEX_WAIT: Duration = Duration::from_secs(20);

/// Serving's flags (`leo-rank` with no subcommand).
#[derive(clap::Args, Clone, Debug)]
pub struct Args {
    /// How requests decode: `d<K>` (DSpark with K drafts per cycle; loads the draft, needs the tp2-dspark
    /// model dir) or `plain`.
    #[arg(long, default_value_t = DEFAULT_SERVE_MODE)]
    pub decode: Mode,
    /// Print the MLX memory trace of every prefill to stderr (the rank log), one line per half-layer.
    #[arg(long)]
    pub mem_trace: bool,
    /// Trace the routed experts of every DSpark target-verify block, with its streams' outcomes, to this rank's
    /// `$LEO_RUN_DIR/verify-moe.jsonl` (measurement only: the outputs are unchanged). Needs a `d<K>` decode and a
    /// run dir (`leoctl serve -- --verify-moe-trace`).
    #[arg(long)]
    pub verify_moe_trace: bool,
    /// Seconds accepted requests get to finish after SIGUSR1.
    #[arg(long, default_value_t = 30)]
    pub drain_grace: u64,
    /// The prefix cache's memory tier on each rank, GiB (0: off). Comes off the prefill memory guard.
    #[arg(long, default_value_t = 4)]
    pub prefix_mem_gib: u64,
    /// The prefix cache's SSD tier on each rank, GiB, under the data dir's prefix-cache (0: off).
    #[arg(long, default_value_t = 64)]
    pub prefix_ssd_gib: u64,
    /// The prefix cache's directory on each rank (an absolute path), instead of the data dir's prefix-cache: an
    /// isolated cache for a test launch, whose janitor never touches the standing cache.
    #[arg(long, value_name = "DIR")]
    pub prefix_dir: Option<std::path::PathBuf>,
    /// Text only: no image input, even for the pinned 1214 checkpoint (whose launches serve images by default, the
    /// vision encoder loaded on rank 0 from leo.toml's `hf_snapshot`).
    #[arg(long, conflicts_with_all = ["vision_weights", "vision_cache_mib"])]
    pub no_vision: bool,
    /// Load rank 0's vision encoder from DIR (an extracted 1214 vision bundle or an HF snapshot) instead of leo.toml's
    /// `hf_snapshot`; also turns image input on for a file-mode model dir. A leading `~` is rank 0's home.
    #[arg(long, value_name = "DIR")]
    pub vision_weights: Option<std::path::PathBuf>,
    /// Rank 0's cache of projected image rows, MiB, 0..=256 (default 256; 0: none; images the KV prefix cache does
    /// not cover are encoded for every request). At most the 256 MiB the vision reserve accounts for. An error when
    /// vision is off.
    #[arg(
        long,
        value_parser = clap::value_parser!(u64).range(..=VISION_CACHE_MAX_MIB)
    )]
    pub vision_cache_mib: Option<u64>,
    /// The GPU power target of requests, decided on rank 0 per request as it starts: `none`, `N` (GPU watts
    /// per Mac, 1..=2000, for every request) or `quiet` (the effective quiet state: the override
    /// `quiet.json` in the state dir, else leo.toml `[quiet]`'s schedule in the process's local time zone, `$TZ`).
    #[arg(long, default_value_t = ThrottleArg::None)]
    pub throttle: ThrottleArg,
}

/// `--throttle`'s value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThrottleArg {
    None,
    Watts(leo_quiet::Watts),
    Quiet,
}

impl std::str::FromStr for ThrottleArg {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "none" => Ok(ThrottleArg::None),
            "quiet" => Ok(ThrottleArg::Quiet),
            n => n
                .parse()
                .map(ThrottleArg::Watts)
                .map_err(|e| format!("--throttle {n:?}: none, quiet or GPU watts ({e})")),
        }
    }
}

impl std::fmt::Display for ThrottleArg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ThrottleArg::None => f.write_str("none"),
            ThrottleArg::Watts(l) => write!(f, "{l}"),
            ThrottleArg::Quiet => f.write_str("quiet"),
        }
    }
}

impl ThrottleArg {
    /// Rank 0's throttle source for the engine (`Inbox::with_throttle`); None for `none`. `quiet` reads leo.toml's
    /// `[quiet]` now (an invalid one fails the start) and, per request, the override file `quiet`.
    pub fn source(self, quiet: &std::path::Path) -> Result<Option<ThrottleSource>> {
        Ok(match self {
            ThrottleArg::None => None,
            ThrottleArg::Watts(l) => Some(Box::new(move || Some(l.get())) as ThrottleSource),
            ThrottleArg::Quiet => {
                let cfg = leo_quiet::QuietConfig::load()?;
                let path = quiet.to_path_buf();
                tracing::info!(
                    hours = %cfg.hours.map_or_else(|| "unset".into(), |w| w.to_string()),
                    watts = %cfg.watts.map_or_else(|| "unset".into(), |l| l.to_string()),
                    "quiet throttle"
                );
                Some(Box::new(move || quiet_watts(&cfg, &path, unix_now())))
            }
        })
    }
}

fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

/// The quiet throttle at `now`: `leo_quiet::effective` of `cfg` and the override at `path` (an unreadable
/// override is logged and ignored), in the process's local time.
pub fn quiet_watts(cfg: &leo_quiet::QuietConfig, path: &std::path::Path, now: i64) -> Option<u16> {
    let ov = leo_quiet::Override::read(path).unwrap_or_else(|e| {
        tracing::warn!("quiet override ignored: {e}");
        None
    });
    leo_quiet::effective(cfg, ov.as_ref(), now, &leo_quiet::local_minute).throttle
}

impl Args {
    /// The prefix cache's budgets; None (no prefix cache) when both tiers are off.
    pub fn prefix(&self) -> Option<StoreConfig> {
        let gib = |n: u64| n.saturating_mul(1 << 30);
        let (mem, ssd) = (gib(self.prefix_mem_gib), gib(self.prefix_ssd_gib));
        (mem > 0 || ssd > 0).then(|| StoreConfig::new(mem, ssd))
    }
}

pub fn run(args: Args) -> Result<()> {
    let mode = args.decode;
    let prefix = match args.prefix() {
        Some(budgets) => {
            let root = match &args.prefix_dir {
                Some(dir) => {
                    ensure!(dir.is_absolute(), "--prefix-dir must be an absolute path");
                    dir.clone()
                }
                None => leo_paths::Paths::from_env()?.prefix_cache_dir(),
            };
            Some((budgets, root))
        }
        None => None,
    };
    let vision_cache_bytes = usize::try_from(args.vision_cache_mib.unwrap_or(VISION_CACHE_MAX_MIB))
        .ok()
        .and_then(|m| m.checked_mul(1 << 20))
        .context("--vision-cache-mib is too large")?;
    let throttle = args.throttle;
    let prefix_budget = prefix.as_ref().map_or(0, |(p, _)| p.mem_budget);
    leo_model::set_mem_trace(args.mem_trace);
    let env = RankEnv::from_env()?;
    let provenance = leo_shm::hf::Provenance::read_meta(&env.model_dir).map_err(|e| {
        let md = env.model_dir.display();
        leo_weights::Refused(format!(
            "provenance of {md} unreadable: {e:#}; fix: rewrite {md}/{} (leo-shmd hf-meta --out {md})",
            leo_shm::hf::PROVENANCE_FILE
        ))
    })?;
    let home = PathBuf::from(std::env::var_os("HOME").context("HOME is not set")?);
    let vision = choose(
        args.no_vision,
        args.vision_weights.as_deref(),
        args.vision_cache_mib,
        provenance.as_ref(),
        env.hf_snapshot
            .as_ref()
            .map(|s| s.as_deref().map_err(String::as_str)),
        &home,
    )?;
    let vision_enabled = vision.enabled();
    let verify_moe = args.verify_moe_trace;
    if verify_moe {
        ensure!(
            mode.is_dspark(),
            "--verify-moe-trace takes a DSpark decode (d<K>), not {mode}"
        );
        ensure!(
            env.run_dir.is_some(),
            "--verify-moe-trace requires LEO_RUN_DIR"
        );
        crate::stop::install_verify_moe()?;
    }
    let timeline = if std::env::var_os("LEO_TIMELINE").is_some_and(|v| v == "1") {
        let path = env
            .run_dir
            .as_ref()
            .context("LEO_TIMELINE=1 requires LEO_RUN_DIR")?
            .join("serve-timeline.jsonl");
        let trace = ServeTimeline::open(&path, leo_mlx_sys::tp::timeline_now_ns)
            .with_context(|| format!("opening {}", path.display()))?;
        crate::stop::install_timeline(trace.clone())?;
        Some(trace)
    } else {
        None
    };
    // Rows carry the run (as leoctl's rows name it, the same on both ranks) and the serve mode (`d5`, `plain`).
    leo_obs::set_context(&run_id(env.run_dir.as_deref()), &mode.to_string());
    let rank: usize = std::env::var("MLX_RANK")
        .context("MLX_RANK is not set (run under leoctl serve)")?
        .parse()
        .context("MLX_RANK")?;
    tracing::info!(rank, "{vision}");
    let floor = env.floor_bytes;
    tracing::info!(rank, floor_bytes = floor, "memory floor");
    if rank != 0 {
        let mlx = run_on_mlx_thread(move || {
            engine(env, mode, prefix, None, timeline, (verify_moe, vision))
        })?;
        // `engine` exits the process itself; a return here is a panic.
        return match mlx.join() {
            Ok(()) => Ok(()),
            Err(p) => std::panic::resume_unwind(p),
        };
    }
    // Register before loading: an early SIGUSR1 must not terminate the process.
    let runtime = tokio::runtime::Runtime::new()?;
    let mut signal = {
        let _guard = runtime.enter();
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::user_defined1())?
    };
    let cfg = Config::from_dir(&env.model_dir)?;
    let codec = TokCodec::from_file(
        &env.model_dir.join("tokenizer.json"),
        vec![cfg.eos_token_id],
    )?;
    let chat = DeepseekV41Chat::new(codec.tokenizer(), cfg.eos_token_id);
    let context_tokens = context_tokens(&env.model_dir)?;
    // Broken vision weights fail here, before the model loads, never by falling back to text.
    vision.check_rank0(provenance.as_ref(), &chat)?;
    if let Some(dir) = vision.dir() {
        tracing::info!(dir = %dir.display(), "vision source checked");
    }
    let http = env.http;
    let max_top_logprobs = env.max_top_logprobs;
    let source = throttle.source(&leo_paths::Paths::from_env()?.quiet_override())?;
    tracing::info!(%throttle, "throttle");
    let (tx, rx) = std::sync::mpsc::channel();
    let zero = RankZero {
        ready: tx,
        throttle: source,
        vision_enabled,
    };
    let engine_timeline = timeline.clone();
    let engine_vision = vision.clone();
    let mlx = run_on_mlx_thread(move || {
        engine(
            env,
            mode,
            prefix,
            Some(zero),
            engine_timeline,
            (verify_moe, engine_vision),
        )
    })?;
    let Ok(handle) = rx.recv() else {
        return match mlx.join() {
            Ok(()) => Err(anyhow!("the MLX thread ended before the engine started")),
            Err(p) => std::panic::resume_unwind(p),
        };
    };
    if vision_enabled {
        let available = leo_shm::holder::available_bytes();
        ensure!(
            vision_startup_fits(floor, available, prefix_budget),
            "insufficient rank 0 memory for vision: available {available}, floor {}, prefix budget {prefix_budget}; \
             pass --no-vision for text only",
            vision_floor(floor, true)
        );
    }
    let chat = chat_format(chat, &vision, vision_cache_bytes)?;
    let unpace = handle.clone();
    let (handle, deadline) = crate::drain::DrainEngine::new(std::sync::Arc::new(handle));
    let app = leo_server::router(
        std::sync::Arc::new(handle),
        std::sync::Arc::new(codec),
        chat,
        ServerConfig {
            model: MODEL_ID.into(),
            aliases: vec![CHECKPOINT_NAME.into()],
            default_max_tokens: DEFAULT_MAX_TOKENS,
            context_tokens,
            max_top_logprobs,
        },
        timeline,
    );
    runtime.block_on(async move {
        let listener = leo_server::bind(http)
            .await
            .with_context(|| format!("binding 127.0.0.1:{http}"))?;
        tracing::info!(http, "rank 0 serving HTTP");
        crate::drain::serve(
            listener,
            app,
            deadline,
            Duration::from_secs(args.drain_grace),
            async {
                signal.recv().await;
                // A drain runs the remaining work unthrottled, so a quiet-hours request does not stretch a
                // preemption: decode gaps 0 from now, the prefill's agreement stops its rests.
                unpace.unpace();
                leo_model::set_prefill_unpace(true);
            },
        )
        .await?;
        Ok::<_, anyhow::Error>(())
    })?;
    drop(runtime);
    let until = Instant::now() + Duration::from_secs(30);
    while !mlx.is_finished() && Instant::now() < until {
        std::thread::sleep(POLL);
    }
    if !mlx.is_finished() {
        bail!("engine did not shut down within 30 seconds");
    }
    match mlx.join() {
        Ok(()) => Ok(()),
        Err(p) => std::panic::resume_unwind(p),
    }
}

/// The run id of rows and spans from the rank's run dir: leoctl runs rank `r` in `<runs>/<stamp>-<label>/rank<r>`
/// and its own rows name the run `<stamp>-<label>`, so a `rank<N>` dir names its parent; any other dir itself.
/// "" without one.
pub fn run_id(run_dir: Option<&std::path::Path>) -> String {
    let name = |p: &std::path::Path| p.file_name().map(|n| n.to_string_lossy().into_owned());
    let Some(dir) = run_dir else {
        return String::new();
    };
    let base = name(dir).unwrap_or_default();
    let is_rank = base
        .strip_prefix("rank")
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
    if is_rank {
        dir.parent().and_then(name).unwrap_or(base)
    } else {
        base
    }
}

/// The model's context length, `text_config.max_position_embeddings` in `<model_dir>/config.json`: the chat
/// format's limit for prompt plus completion. Read here rather than through `leo_model::Config`, so `Config::sha`
/// (in the ranks' Hello) is unchanged; only rank 0 reads it, since it only validates requests. The prefill memory
/// guard still bounds the prompt far below it.
pub fn context_tokens(model_dir: &std::path::Path) -> Result<u32> {
    let path = model_dir.join("config.json");
    let config: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
    )
    .with_context(|| format!("parsing {}", path.display()))?;
    let n = config["text_config"]["max_position_embeddings"]
        .as_u64()
        .with_context(|| format!("{}: no text_config.max_position_embeddings", path.display()))?;
    u32::try_from(n).context("max_position_embeddings exceeds u32")
}

/// Rank 0's chat format: with vision on, [`crate::vision_admit::VisionChat`] over `chat`, its encoder loaded from the
/// choice's directory (`cache_bytes` of projected rows); else `chat` itself. `/v1/models` advertises image input
/// exactly when it is the former (`ChatFormat::vision_enabled`), so the advertisement follows the choice.
fn chat_format(
    chat: DeepseekV41Chat,
    vision: &VisionChoice,
    cache_bytes: usize,
) -> Result<std::sync::Arc<dyn leo_server::ChatFormat>> {
    Ok(match vision.dir() {
        Some(dir) => std::sync::Arc::new(
            crate::vision_admit::VisionChat::new(chat, dir, cache_bytes)
                .with_context(|| format!("loading vision weights from {}", dir.display()))?,
        ),
        None => std::sync::Arc::new(chat),
    })
}

/// What rank 0's MLX thread gets from its main thread: where to send the engine's handle once the model has loaded
/// and the channel is connected, and the throttle source (`--throttle`).
struct RankZero {
    ready: std::sync::mpsc::Sender<EngineHandle>,
    throttle: Option<ThrottleSource>,
    vision_enabled: bool,
}

/// The MLX thread: load, connect the control channel, run the engine in `mode`; never returns. Rank 0 passes
/// `zero` ([`RankZero`]). `prefix`: the prefix cache's budgets, None for none. `flags`: `--verify-moe-trace` and the
/// launch's vision.
fn engine(
    env: RankEnv,
    mode: Mode,
    prefix: Option<(StoreConfig, PathBuf)>,
    zero: Option<RankZero>,
    timeline: Option<ServeTimeline>,
    flags: (bool, VisionChoice),
) {
    let load = tracing::info_span!("load", decode = %mode);
    let r = load.in_scope(|| Rank::open(env, Drafts::for_modes([mode])));
    drop(load);
    let r = r.and_then(|rank| {
        let r = drive(&rank, mode, prefix, zero, timeline.as_ref(), flags);
        if let Err(e) = &r
            && let Err(abort) = rank.tp.abort(&format!("{e:#}"))
        {
            tracing::error!("tp abort: {abort:#}");
        }
        r
    });
    // an engine that ended gives the verify MoE trace's writer longer than a stop signal does
    crate::verify_moe::finish(Duration::from_secs(2));
    crate::stop::flush_timeline();
    match r {
        Ok(()) => {
            tracing::info!("engine ended");
            leo_obs::shutdown(OBS_SHUTDOWN);
            std::process::exit(0)
        }
        Err(e) => {
            tracing::error!("engine failed: {e:#}");
            leo_obs::shutdown(OBS_SHUTDOWN);
            std::process::exit(exit_code(&e))
        }
    }
}

/// Fails on every rank unless all keep the same floor: rank 0 admits by its own, but each rank's steady bytes
/// ([`crate::steady`]) are figured with that rank's.
fn agree_on_floor(comm: &dyn Collective, floor: u64) -> Result<()> {
    let least = min_on_ranks(comm, floor)?;
    let most = !min_on_ranks(comm, !floor)?;
    let gb = |bytes: u64| bytes as f64 / 1e9;
    ensure!(
        least == most,
        "the ranks' memory floors differ: {} GB and {} GB (rank {}: {} GB); both hosts' leo.toml need the same \
         [memory] floor_gb (edit it on the lock host, then `leoctl sync`)",
        gb(least),
        gb(most),
        comm.rank(),
        gb(floor)
    );
    Ok(())
}

fn drive(
    rank: &Rank,
    mode: Mode,
    prefix: Option<(StoreConfig, PathBuf)>,
    zero: Option<RankZero>,
    timeline: Option<&ServeTimeline>,
    (verify_moe, vision): (bool, VisionChoice),
) -> Result<()> {
    build_pipelines(&rank.model, rank.draft.as_ref())?;
    let mut model = rank.decode_model(mode, &[])?;
    // Every launch, text only too: the ranks must agree before any collective that only vision runs.
    ensure!(
        same_on_ranks(&rank.tp, vision.agreement_digest())?,
        "the ranks disagree on vision (this rank: {vision}); both need the same flags, leo.toml and model dir \
         checkpoint"
    );
    let floor = rank.env.floor_bytes;
    agree_on_floor(&rank.tp, floor)?;
    if vision.enabled() {
        let compatible = !rank.model.layers.is_empty()
            && rank
                .model
                .layers
                .iter()
                .all(|layer| layer.ffn.gate_bias_vl.is_some());
        ensure!(
            min_on_ranks(&rank.tp, u64::from(compatible))? == 1,
            "vision requires ffn.gate.bias_vl on every model layer on every rank"
        );
    }
    if verify_moe {
        let dir = rank
            .env
            .run_dir
            .as_deref()
            .context("--verify-moe-trace requires LEO_RUN_DIR")?;
        let header = crate::verify_moe::Header::of(&rank.model, run_id(Some(dir)));
        model = model.with_verify_moe(crate::verify_moe::VerifyMoeTrace::open(dir, header)?);
        tracing::info!(file = crate::verify_moe::FILE, "verify MoE trace on");
    }
    tracing::info!(decode = %mode.name(), "decoding");
    let Some((budgets, root)) = prefix else {
        tracing::info!("prefix cache off");
        crate::resources::start(rank.weights.as_ref(), None);
        return run_engine(
            rank,
            model.with_idle_memory(0, None, floor),
            &mut NoCache,
            rank.hello(),
            zero,
            timeline,
            (mode == DEFAULT_SERVE_MODE).then_some(0),
        );
    };
    let cfg = &rank.model.cfg;
    let domain = crate::prefix::domain(
        cfg,
        rank.weights.layout_sha(),
        &rank.build,
        rank.rank(),
        rank.size(),
    )?;
    let spill = if budgets.ssd_budget > 0 {
        StoreConfig::SPILL
    } else {
        0
    };
    tracing::info!(
        mem_bytes = budgets.mem_budget,
        ssd_bytes = budgets.ssd_budget,
        root = %root.display(),
        "prefix cache on"
    );
    let prefix_budget = budgets.mem_budget;
    let mut cache = BlockCache::open(
        cfg,
        domain,
        &root,
        budgets,
        Box::new(|states| agree_on_ranks(&rank.tp, states)),
        rank.env.run_dir.as_deref(),
    )?;
    // Serve only once the reopened SSD files' checkpoints are registered, so the first request after a restart can
    // hit below the block grid too. Bounded: past it, the index finishes in the background.
    let t = Instant::now();
    let indexed = cache.store().wait_indexed(t + STARTUP_INDEX_WAIT);
    let st = cache.stats();
    tracing::info!(
        indexed,
        ms = t.elapsed().as_secs_f64() * 1e3,
        files = st.startup.files,
        compatible = st.startup.compatible,
        invalid_build = st.invalid.build,
        invalid_foreign = st.invalid.foreign() - st.invalid.build,
        invalid_damaged = st.invalid.damaged,
        "prefix cache SSD index"
    );
    let flusher = cache.flusher();
    crate::stop::install(flusher.clone())?;
    crate::resources::start(rank.weights.as_ref(), Some(flusher.clone()));
    let model = model
        .with_capture()
        .with_idle_memory(prefix_budget, Some(flusher), floor);
    run_engine(
        rank,
        model,
        &mut cache,
        rank.hello(),
        zero,
        timeline,
        (mode == DEFAULT_SERVE_MODE).then_some(spill),
    )?;
    crate::stop::flush_now("the engine ended");
    Ok(())
}

/// Connects the control channel and runs the engine with `prefix`: rank 0 the leader (its guarded handle sent
/// to `zero.ready`; its inbox with `zero.throttle`), rank 1 the follower; `hello` is what the ranks must agree on
/// ([`Rank::hello`]). `calibrated` is Some for the decode mode the memory calibration measured (the default, d5),
/// with the SSD tier's spill allowance in bytes (0 without one); any other mode is priced without it.
fn run_engine<P: PrefixCache<RankCache>>(
    rank: &Rank,
    mut model: RankModel<'_>,
    prefix: &mut P,
    hello: Hello,
    zero: Option<RankZero>,
    timeline: Option<&ServeTimeline>,
    calibrated: Option<u64>,
) -> Result<()> {
    // Keep the blocking bilateral vote at startup, before either rank starts serving.
    model.sync()?;
    let local = model
        .idle_available()?
        .context("initial memory sample is not configured")?;
    let available = min_on_ranks(&rank.tp, local)?;
    let steady = min_on_ranks(&rank.tp, model.idle_steady()?)?;
    // The weights and the draft stay as long as the server runs. Other programs may end, so their memory is not taken off.
    let loaded = leo_mlx::memory::active() as u64;
    let most = leo_lock::mem::physical_bytes().saturating_sub(loaded);
    let most = min_on_ranks(&rank.tp, most)?;
    let addr: SocketAddr = format!("{}:{}", rank.env.rank0_addr, rank.env.control)
        .parse()
        .context("control address")?;
    if rank.rank() == 0 {
        let zero = zero.context("rank 0 without a ready channel")?;
        let ctl = accept_one(addr)?;
        let guard = MemoryGuard {
            available,
            steady,
            floor: prefill_floor(rank.env.floor_bytes, zero.vision_enabled),
            fixed: PREFILL_FIXED_BYTES,
            per_token: PREFILL_BYTES_PER_TOKEN,
            // The measurements are of the default decode (d5): any other mode is priced as before, at the full cache
            // limit, with all the prefix tier's room charged.
            calibration: match calibrated {
                Some(prefix_spill) => Some(calibration(
                    BlockState::byte_len(&rank.model.cfg, 0, PREFIX_BLOCK)? as u64,
                    prefix_spill,
                )),
                None => None,
            },
            // Until the first idle sample: the most the sample can credit, and all of the tier's room.
            cache: MLX_CACHE_LIMIT as u64,
            prefix_free: model.idle_prefix_free()?,
        };
        let ledger = Ledger {
            guard,
            kv_per_token: KV_BYTES_PER_TOKEN,
            context_tokens: context_tokens(&rank.env.model_dir)? as usize,
        };
        let max_sequences = rank.env.max_sequences;
        let priority_slots = rank.env.priority_slots;
        let dspark_batch_from = rank.env.dspark_batch_from;
        let prefill_batch_from = rank.env.prefill_batch_from;
        let prefill_batch_rows = rank.env.prefill_batch_rows;
        let patience = Patience {
            wait: rank.env.memory_wait,
            most,
        };
        tracing::info!(
            max_sequences = max_sequences.get(),
            priority_slots,
            dspark_batch_from,
            prefill_batch_from,
            prefill_batch_rows,
            max_prefill_batch = model.max_prefill_batch(),
            max_batch = model.max_batch(),
            max_spec_batch = model.max_spec_batch(),
            kv_per_token = ledger.kv_per_token,
            context_tokens = ledger.context_tokens,
            memory_wait_s = patience.wait.as_secs(),
            most_bytes = most,
            "admission"
        );
        let (handle, inbox) = leo_engine::channel(max_sequences, ledger);
        let inbox = inbox
            .with_power(gpu_power())
            .with_timeline(timeline.cloned())
            .with_patience(patience)
            .with_priority_slots(priority_slots)
            .with_dspark_batching(dspark_batch_from)
            .with_prefill_batching(prefill_batch_from, prefill_batch_rows);
        let inbox = match zero.throttle {
            Some(source) => inbox.with_throttle(source),
            None => inbox,
        };
        tracing::info!(
            available,
            max_prompt_tokens = handle.max_prompt_tokens().unwrap_or_default(),
            "prefill memory guard"
        );
        zero.ready
            .send(handle)
            .context("the main thread is gone (HTTP not started)")?;
        run_leader(&mut model, prefix, ctl, &hello, inbox)
    } else {
        let ctl = connect(addr)?;
        run_follower(&mut model, prefix, ctl, &hello, Some(gpu_power()), timeline)
    }
}

/// This rank's GPU energy for the power controller: the process-wide sampler's cumulative totals
/// (`leo_obs::power`, started here if the resources probe has not).
fn gpu_power() -> PowerSource {
    let power = leo_obs::power::start(leo_obs::power::WINDOW);
    Box::new(move || {
        power.totals().map(|t| leo_engine::pacer::Energy {
            joules: t.gpu_j,
            secs: t.secs,
        })
    })
}
/// Rank 0: listen on `addr` and accept rank 1's connection, within [`CONNECT_LIMIT`].
fn accept_one(addr: SocketAddr) -> Result<TcpStream> {
    let listener = TcpListener::bind(addr).with_context(|| format!("binding control {addr}"))?;
    listener.set_nonblocking(true)?;
    let t0 = Instant::now();
    loop {
        match listener.accept() {
            Ok((s, peer)) => {
                tracing::info!(%peer, "control channel accepted");
                s.set_nonblocking(false)?;
                s.set_nodelay(true)?;
                return Ok(s);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if t0.elapsed() > CONNECT_LIMIT {
                    bail!("rank 1 did not connect to control {addr} within {CONNECT_LIMIT:?}");
                }
                std::thread::sleep(POLL);
            }
            Err(e) => return Err(e).with_context(|| format!("accept on control {addr}")),
        }
    }
}

/// Rank 1: connect to rank 0's control port, retrying within [`CONNECT_LIMIT`].
fn connect(addr: SocketAddr) -> Result<TcpStream> {
    let t0 = Instant::now();
    loop {
        match TcpStream::connect_timeout(&addr, Duration::from_secs(5)) {
            Ok(s) => {
                tracing::info!(%addr, "control channel connected");
                s.set_nodelay(true)?;
                return Ok(s);
            }
            Err(e) if t0.elapsed() > CONNECT_LIMIT => {
                return Err(e).with_context(|| {
                    format!("connecting to control {addr} for {CONNECT_LIMIT:?}")
                });
            }
            Err(_) => std::thread::sleep(POLL),
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        a: Args,
    }

    fn decode(args: &[&str]) -> Result<Mode, clap::Error> {
        Cli::try_parse_from(std::iter::once("leo-rank").chain(args.iter().copied()))
            .map(|c| c.a.decode)
    }

    fn prefix(args: &[&str]) -> Result<Option<StoreConfig>, clap::Error> {
        Cli::try_parse_from(std::iter::once("leo-rank").chain(args.iter().copied()))
            .map(|c| c.a.prefix())
    }

    #[test]
    fn vision_headroom_is_persistent() {
        const FLOOR: u64 = 24_000_000_000;
        assert_eq!(vision_floor(FLOOR, false), FLOOR);
        assert_eq!(vision_floor(FLOOR, true), FLOOR + VISION_RESERVE_BYTES);
        assert_eq!(prefill_floor(FLOOR, false), FLOOR + 480_000_000);
        assert_eq!(
            prefill_floor(FLOOR, true),
            vision_floor(FLOOR, true) + 480_000_000
        );
        // The reserve is its itemized parts, about 6 GiB, and covers each of them.
        let parts = [
            VISION_ENCODER_BYTES,
            256 << 20,
            2 * (64 << 20),
            4 * (32 << 20),
            VISION_SLACK_BYTES,
        ];
        assert_eq!(VISION_RESERVE_BYTES, parts.iter().sum::<u64>());
        assert_eq!(
            (
                VISION_CACHE_MAX_MIB << 20,
                VISION_PERMIT_BYTES,
                VISION_HELD_FILE_BYTES
            ),
            (parts[1], parts[2], parts[3])
        );
        const {
            assert!(
                VISION_RESERVE_BYTES >= 6 << 30 && VISION_RESERVE_BYTES < (6 << 30) + (128 << 20)
            )
        };
        // Each part covers its bounded source: the measured encoder footprint, the cache flag's cap, the engine's
        // live-row budget twice, the held-request limit times the per-request file cap.
        const { assert!(VISION_ENCODER_BYTES >= 4_500_000_000) };
        assert_eq!(
            VISION_CACHE_MAX_MIB << 20,
            crate::vision_admit::CACHE_BYTES as u64
        );
        assert_eq!(
            VISION_PERMIT_BYTES,
            2 * leo_engine::vision::MAX_LIVE_IMAGE_BYTES
        );
        assert_eq!(
            VISION_HELD_FILE_BYTES,
            leo_server::HELD_IMAGE_REQUESTS as u64
                * crate::vision_admit::LIMITS.max_request_encoded_bytes
        );
        // The decode working set of the one image decoded at a time fits the slack.
        const { assert!(VISION_SLACK_BYTES >= crate::vision_admit::LIMITS.max_decoded_bytes) };
        let needed = vision_floor(FLOOR, true) + (4 << 30);
        assert!(!vision_startup_fits(FLOOR, needed - 1, 4 << 30));
        assert!(vision_startup_fits(FLOOR, needed, 4 << 30));
        assert!(!vision_startup_fits(FLOOR, u64::MAX - 1, u64::MAX));
    }

    #[test]
    fn ranks_with_different_memory_floors_do_not_start() {
        use leo_mlx::Array;
        /// One of two ranks; the other one is given `peer`.
        struct Pair {
            rank: usize,
            own: u64,
            peer: u64,
        }
        impl Collective for Pair {
            fn rank(&self) -> usize {
                self.rank
            }
            fn size(&self) -> usize {
                2
            }
            fn sum_partial(&self, _: &Array) -> Result<Array> {
                unreachable!("no sum")
            }
            fn all_sum(&self, _: &Array) -> Result<Array> {
                unreachable!("no sum")
            }
            /// The other rank does the same with its floor: it sends that when this one does, else the complement.
            fn all_gather(&self, x: &Array) -> Result<Array> {
                let words = |v: u64| [v as u32 as i32, (v >> 32) as u32 as i32];
                let mine = x.to_vec::<i32>()?;
                let peer = if mine == words(self.own) {
                    words(self.peer)
                } else {
                    assert_eq!(mine, words(!self.own));
                    words(!self.peer)
                };
                let mut rows = [mine, peer.to_vec()];
                rows.rotate_left(self.rank);
                Ok(Array::from_slice(&rows.concat(), &[2, 2]))
            }
            fn window(&self) -> leo_tp::WindowCtx {
                unreachable!("no window")
            }
            fn check(&self) -> Result<()> {
                Ok(())
            }
        }
        let _gpu = leo_mlx::test::gpu_lock();
        let start = |rank, own: u64, peer: u64| {
            let (own, peer) = (own * 1_000_000_000, peer * 1_000_000_000);
            agree_on_floor(&Pair { rank, own, peer }, own)
        };
        for gb in [8, 16, 24, 64] {
            start(0, gb, gb).unwrap();
            start(1, gb, gb).unwrap();
        }
        for (zero, one) in [(16, 24), (24, 16)] {
            for (rank, own, peer) in [(0, zero, one), (1, one, zero)] {
                let e = start(rank, own, peer).unwrap_err().to_string();
                assert!(
                    e.contains("memory floors differ: 16 GB and 24 GB")
                        && e.contains(&format!("(rank {rank}: {own} GB)"))
                        && e.contains("[memory] floor_gb")
                        && e.contains("leoctl sync"),
                    "{e}"
                );
            }
        }
    }

    /// With the vision reserve, rank 0's guard at a representative availability (68.3 GB, a host-a idle sample) still
    /// admits long prompts, in both pricings (plain: fixed + per token; the calibrated default decode).
    #[test]
    fn vision_reserve_leaves_room_for_long_prompts() {
        let longest = |calibration| {
            let guard = MemoryGuard {
                available: 68_300_000_000,
                steady: 0,
                floor: prefill_floor(24_000_000_000, true),
                fixed: PREFILL_FIXED_BYTES,
                per_token: PREFILL_BYTES_PER_TOKEN,
                calibration,
                cache: MLX_CACHE_LIMIT as u64,
                prefix_free: 4 << 30,
            };
            let ledger = Ledger {
                guard,
                kv_per_token: KV_BYTES_PER_TOKEN,
                context_tokens: CONTEXT,
            };
            ledger.max_prompt()
        };
        let plain = longest(None);
        let calibrated = longest(Some(calibration(3_645_440, StoreConfig::SPILL)));
        assert!(plain > 100_000, "{plain}");
        assert!(calibrated > 9_000, "{calibrated} {plain}");
    }

    /// The row cache size is unset by default (256 MiB at use) and parses without `--vision-weights` (the default path
    /// takes it too); `--prefix-dir` is optional.
    #[test]
    fn vision_cache_and_prefix_dir_parse() {
        let parse = |args: &[&str]| {
            Cli::try_parse_from(std::iter::once("leo-rank").chain(args.iter().copied()))
                .map(|c| c.a)
        };
        let a = parse(&[]).unwrap();
        assert_eq!(a.vision_cache_mib, None);
        assert!(!a.no_vision && a.vision_weights.is_none());
        assert!(a.prefix_dir.is_none());
        let a = parse(&[
            "--vision-weights",
            "w",
            "--vision-cache-mib",
            "0",
            "--prefix-dir",
            "/p",
        ])
        .unwrap();
        assert_eq!(a.vision_weights, Some("w".into()));
        assert_eq!(a.vision_cache_mib, Some(0));
        assert_eq!(a.prefix_dir, Some("/p".into()));
        assert_eq!(
            parse(&["--vision-cache-mib", "0"])
                .unwrap()
                .vision_cache_mib,
            Some(0)
        );
        // Capped at the 256 MiB the vision reserve accounts for.
        let cache = |mib: &str| parse(&["--vision-cache-mib", mib]);
        assert_eq!(cache("256").unwrap().vision_cache_mib, Some(256));
        let e = cache("257").err().unwrap().to_string();
        assert!(e.contains("--vision-cache-mib") && e.contains("256"), "{e}");
    }

    /// `--no-vision` takes neither `--vision-weights` nor `--vision-cache-mib` (a usage error, exit 2).
    #[test]
    fn vision_flags_conflict() {
        let parse = |args: &[&str]| {
            Cli::try_parse_from(std::iter::once("leo-rank").chain(args.iter().copied()))
                .map(|c| c.a)
        };
        assert!(parse(&["--no-vision"]).unwrap().no_vision);
        for bad in [
            &["--no-vision", "--vision-weights", "w"][..],
            &["--vision-weights", "w", "--no-vision"],
            &["--no-vision", "--vision-cache-mib", "0"],
        ] {
            let e = parse(bad).err().unwrap();
            assert_eq!(
                e.kind(),
                clap::error::ErrorKind::ArgumentConflict,
                "{bad:?}"
            );
            assert_eq!(e.exit_code(), 2);
            assert!(e.to_string().contains("--no-vision"), "{e}");
        }
    }

    /// `/v1/models` advertises image input only when the chat format is the vision one: off gives the plain chat
    /// (text only); on never falls back to it when the weights do not load.
    #[test]
    fn vision_advertisement_follows_the_choice() {
        use crate::vision_choice::Off;
        let chat = || {
            DeepseekV41Chat::from_file(&leo_paths::reduced_model().join("tokenizer.json"), 1)
                .unwrap()
        };
        for off in [Off::NoVision, Off::FileMode] {
            let c = chat_format(chat(), &VisionChoice::Off(off), 1 << 20).unwrap();
            assert!(!c.vision_enabled());
        }
        let missing = tempfile::tempdir().unwrap().path().join("missing");
        assert!(chat_format(chat(), &VisionChoice::Snapshot(missing), 1 << 20).is_err());
    }
    #[test]
    fn prefix_budgets_default_and_parse() {
        let budgets = |p: Option<StoreConfig>| p.map(|c| (c.mem_budget, c.ssd_budget));
        assert_eq!(budgets(prefix(&[]).unwrap()), Some((4 << 30, 64 << 30)));
        assert_eq!(
            budgets(prefix(&["--prefix-mem-gib", "8", "--prefix-ssd-gib=128"]).unwrap()),
            Some((8 << 30, 128 << 30))
        );
        assert_eq!(
            budgets(prefix(&["--prefix-mem-gib", "0"]).unwrap()),
            Some((0, 64 << 30))
        );
        assert_eq!(
            budgets(prefix(&["--prefix-ssd-gib", "0"]).unwrap()),
            Some((4 << 30, 0))
        );
        assert!(
            prefix(&["--prefix-mem-gib", "0", "--prefix-ssd-gib", "0"])
                .unwrap()
                .is_none()
        );
        for bad in ["-1", "1.5", "x", ""] {
            assert!(prefix(&["--prefix-mem-gib", bad]).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn run_id_is_leoctls_run_name() {
        let id = |p: &str| run_id(Some(std::path::Path::new(p)));
        assert_eq!(
            id("/h/.local/state/leo/runs/20261202T060000Z-serve/rank0"),
            "20261202T060000Z-serve"
        );
        assert_eq!(
            id("/h/.local/state/leo/runs/20261202T060000Z-serve/rank1"),
            "20261202T060000Z-serve"
        );
        assert_eq!(id("/h/runs/x-label"), "x-label");
        assert_eq!(id("/h/runs/x/rankfile"), "rankfile");
        assert_eq!(run_id(None), "");
    }

    #[test]
    fn verify_moe_trace_is_off_by_default() {
        let parse = |args: &[&str]| {
            Cli::try_parse_from(std::iter::once("leo-rank").chain(args.iter().copied()))
                .map(|c| c.a.verify_moe_trace)
                .unwrap()
        };
        assert!(!parse(&[]));
        assert!(parse(&["--verify-moe-trace"]));
        assert!(parse(&["--decode", "d1", "--verify-moe-trace"]));
    }

    #[test]
    fn decode_defaults_to_d5() {
        assert_eq!(DEFAULT_SERVE_MODE, Mode::DSpark(5));
        assert_eq!(decode(&[]).unwrap(), DEFAULT_SERVE_MODE);
        assert_eq!(DEFAULT_SERVE_MODE.name(), "leo@d5");
    }

    #[test]
    fn context_tokens_is_max_position_embeddings() {
        let dir = leo_paths::reduced_model();
        assert_eq!(context_tokens(&dir).unwrap(), 1_048_576);
        assert!(context_tokens(&dir.join("no-such-model-dir")).is_err());
    }

    fn throttle(args: &[&str]) -> Result<ThrottleArg, clap::Error> {
        Cli::try_parse_from(std::iter::once("leo-rank").chain(args.iter().copied()))
            .map(|c| c.a.throttle)
    }

    #[test]
    fn throttle_parses_none_watts_and_quiet() {
        let watts = |n| ThrottleArg::Watts(leo_quiet::Watts::new(n).unwrap());
        assert_eq!(throttle(&[]).unwrap(), ThrottleArg::None, "default");
        assert_eq!(
            throttle(&["--throttle", "none"]).unwrap(),
            ThrottleArg::None
        );
        assert_eq!(throttle(&["--throttle=quiet"]).unwrap(), ThrottleArg::Quiet);
        assert_eq!(throttle(&["--throttle", "50"]).unwrap(), watts(50));
        assert_eq!(throttle(&["--throttle", "10"]).unwrap(), watts(10));
        for bad in ["0", "2001", "-5", "x", "", "50W", "Quiet"] {
            assert!(throttle(&["--throttle", bad]).is_err(), "{bad:?}");
        }
        for t in [ThrottleArg::None, ThrottleArg::Quiet, watts(25)] {
            assert_eq!(t.to_string().parse::<ThrottleArg>().unwrap(), t);
        }
    }

    #[test]
    fn throttle_sources() {
        let home = tempfile::tempdir().unwrap();
        assert!(ThrottleArg::None.source(home.path()).unwrap().is_none());
        let mut fixed = ThrottleArg::Watts(leo_quiet::Watts::new(40).unwrap())
            .source(home.path())
            .unwrap()
            .unwrap();
        assert_eq!((fixed(), fixed()), (Some(40), Some(40)));
    }

    /// `quiet`: the override file decides per request (read each time), else the schedule; nothing without either.
    #[test]
    fn quiet_watts_follows_the_override_and_the_schedule() {
        use leo_quiet::{Mode, Override, QuietConfig, Watts};
        let home = tempfile::tempdir().unwrap();
        let path = home.path().join("quiet.json");
        let now = 1_800_000_000;
        let none = QuietConfig::default();
        assert_eq!(
            quiet_watts(&none, &path, now),
            None,
            "no config, no override"
        );
        let on = |watts: Option<u16>, until: Option<i64>| Override {
            mode: Mode::On,
            watts: watts.map(|w| Watts::new(w.into()).unwrap()),
            until,
            set_at: now - 10,
        };
        on(Some(30), None).write(&path).unwrap();
        assert_eq!(quiet_watts(&none, &path, now), Some(30));
        on(Some(30), Some(now)).write(&path).unwrap();
        assert_eq!(quiet_watts(&none, &path, now), None, "expired");
        let watts_only = QuietConfig {
            hours: None,
            watts: Some(Watts::new(60).unwrap()),
        };
        on(None, Some(now + 60)).write(&path).unwrap();
        assert_eq!(
            quiet_watts(&watts_only, &path, now),
            Some(60),
            "[quiet] watts"
        );
        // Hours of just the current local minute, and of every minute but it: in and out of hours now, whatever
        // the local zone.
        let local = leo_quiet::local_minute(now);
        let all_but_now = leo_quiet::Window::new((local + 1) % 1440, local).unwrap();
        assert!(!all_but_now.contains(local));
        let in_hours = QuietConfig {
            hours: Some(leo_quiet::Window::new(local, (local + 1) % 1440).unwrap()),
            watts: Some(Watts::new(50).unwrap()),
        };
        Override::remove(&path).unwrap();
        assert_eq!(quiet_watts(&in_hours, &path, now), Some(50), "in hours");
        let outside = QuietConfig {
            hours: Some(all_but_now),
            ..in_hours
        };
        assert_eq!(quiet_watts(&outside, &path, now), None, "out of hours");
        Override {
            mode: Mode::Off,
            watts: None,
            until: None,
            set_at: now,
        }
        .write(&path)
        .unwrap();
        assert_eq!(quiet_watts(&in_hours, &path, now), None, "off override");
        std::fs::write(&path, "not json").unwrap();
        assert_eq!(
            quiet_watts(&in_hours, &path, now),
            Some(50),
            "bad override ignored"
        );
    }

    #[test]
    fn decode_parses_plain_and_depths() {
        assert_eq!(decode(&["--decode", "plain"]).unwrap(), Mode::Plain);
        assert_eq!(decode(&["--decode", "d1"]).unwrap(), Mode::DSpark(1));
        assert_eq!(decode(&["--decode=d5"]).unwrap(), Mode::DSpark(5));
        for bad in [
            "d0",
            "x",
            "leo",
            "leo@d5",
            "",
            "dfly",
            "dfly3",
            "dfly2x",
            "dfly2",
            "dfly2-pf",
            "dfly2-",
            "dfly2-onehot",
        ] {
            assert!(decode(&["--decode", bad]).is_err(), "{bad:?}");
        }
        // Display is the flag spelling FromStr reads back.
        for m in [Mode::Plain, Mode::DSpark(1), Mode::DSpark(5)] {
            assert_eq!(m.to_string().parse::<Mode>().unwrap(), m);
        }
        assert!(!Mode::Plain.is_dspark() && Mode::DSpark(1).is_dspark());
    }
}
