//! What a rank reads from its launch: the config (`$LEO_CONFIG`, else `${XDG_CONFIG_HOME:-~/.config}/leo/leo.toml`,
//! `leo_paths::config_file`; `leoctl run|serve` set `$LEO_CONFIG` to the host's synced config) and `$LEO_RUN_DIR`
//! (the rank's output dir).
//! The optional top-level `hf_snapshot` (the HF snapshot `leoctl hold` converts) is where rank 0 loads the vision
//! encoder from when serving the pinned 1214 checkpoint ([`crate::vision_choice`]). It is read as `leoctl hold` reads
//! it on the lock host ([`leo_paths::under_home`] with the launcher's `$HOME` and working directory, which `leoctl
//! run|serve` pass as `LEO_LOCK_HOST_HOME` and `LEO_LOCK_HOST_CWD`; without them this rank's home for both): `~/...`,
//! an absolute path under the lock host's home, or a path relative to the launcher's directory; the part below the
//! lock host's home is then taken under this rank's home ([`snapshot_on_this_host`]). Rank 1 never reads the path
//! (its host has no snapshot).
//!
//! Serving keys (optional table `[serve]`, leo.example.toml): `max_sequences`, the requests rank 0's engine runs at
//! once, interleaved (the others wait in its FIFO queue); default [`leo_engine::DEFAULT_MAX_SEQUENCES`], at least 1.
//! `dspark_batch_from`, the DSpark (or not started) sequences from which on the DSpark ones share batched cycles
//! instead of taking turns (docs/design.md section 4, "Batched DSpark"); default
//! [`leo_engine::DEFAULT_DSPARK_BATCH_FROM`], at least 2. `prefill_batch_from`, at least 2, and `prefill_batch_rows`,
//! from 1 to one chunk, bound unthrottled prefill passes. Defaults: [`leo_engine::DEFAULT_PREFILL_BATCH_FROM`] and
//! [`leo_engine::DEFAULT_PREFILL_BATCH_ROWS`]. `priority_slots`, the places beyond `max_sequences` that requests with a
//! negative `priority` may take (default [`leo_engine::DEFAULT_PRIORITY_SLOTS`]; 0 is allowed). A threshold above
//! `max_sequences + priority_slots` turns that regime off. `max_top_logprobs` is the HTTP cap on reported alternatives,
//! from 1 to 256 (default 20). Only rank 0 uses these keys.
//!
//! Memory keys (optional table `[memory]`): `floor_gb` (both ranks), the memory the server keeps available on each Mac, in
//! whole GB (1e9 bytes) from 8 to 64; default 16. Loading the weights and the GPU tests keep a floor of their own.
//! `wait_s` (rank 0 only), how long a request that does not fit in memory waits for it before it is refused, in whole
//! seconds from 0 (refused at once) to 600; default 60 ([`leo_engine::Patience`]).

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use leo_paths::config::{Host, validate};
use serde::Deserialize;

/// Default HTTP cap on logprob alternatives per generated token.
pub(crate) const DEFAULT_MAX_TOP_LOGPROBS: u32 = 20;

const GB: u64 = 1_000_000_000;
/// `[memory] floor_gb` without an entry.
const DEFAULT_FLOOR_GB: u64 = 16;
/// The `[memory] floor_gb` a start accepts. Below 8 GB, half the default, macOS and other programs have too little left,
/// as the counted memory can end 0.9 GB below the floor. Above 64 GB even a short prompt no longer fits once the MLX cache
/// is full: with images on rank 0 needs over 92 GB for it, that cache's 20 GB credited, and an idle Mac with the weights
/// resident had 70 to 82 (docs/ops.md section 8).
const FLOOR_GB: std::ops::RangeInclusive<u64> = 8..=64;
/// `[memory] wait_s` without an entry: longer than the pages of a trimmed cache took to be counted again when they came
/// back at all (19 to 22 s, docs/ops.md section 8), and within the minutes that HTTP clients usually give a request.
const DEFAULT_WAIT_S: u64 = 60;
/// The `[memory] wait_s` a start accepts.
const WAIT_S: std::ops::RangeInclusive<u64> = 0..=600;

/// The launch settings of one rank.
#[derive(Clone, Debug)]
pub struct RankEnv {
    /// The model checkpoint dir (`model_dir`, `~` expanded).
    pub model_dir: PathBuf,
    /// The HF snapshot on this host (`hf_snapshot`, [`snapshot_on_this_host`]), when the config has one; Err when it
    /// is not a path under the lock host's home. Rank 0 loads the vision encoder from it ([`crate::vision_choice`],
    /// which reports the Err only when it needs the path); rank 1 never reads the path.
    pub hf_snapshot: Option<std::result::Result<PathBuf, String>>,
    /// The verified attach of an attach lease (`crate::lease::entry`): the resident segment this rank maps. `None`: the
    /// files.
    pub(crate) attach: Option<crate::lease::Attach>,
    /// Rank 0's en4 address (the host with rank 0).
    pub rank0_addr: String,
    /// Rank 0's HTTP port (on 127.0.0.1).
    pub http: u16,
    /// The rank control channel's port (rank 0 listens on `rank0_addr`).
    pub control: u16,
    /// `$LEO_RUN_DIR`, when set.
    pub run_dir: Option<PathBuf>,
    /// `[serve] max_sequences`: the requests the engine runs at once.
    pub max_sequences: NonZeroUsize,
    /// `[serve] priority_slots`: the places beyond `max_sequences` for requests with a negative priority.
    pub priority_slots: usize,
    /// `[serve] max_top_logprobs`: the cap on alternatives requested via HTTP.
    pub max_top_logprobs: u32,
    /// `[serve] dspark_batch_from`: the DSpark sequences from which on they share batched cycles (at least 2).
    pub dspark_batch_from: usize,
    /// `[serve] prefill_batch_from`: the minimum number of eligible tails per pass (at least 2).
    pub prefill_batch_from: usize,
    /// `[serve] prefill_batch_rows`: the maximum total rows of a batched prefill pass.
    pub prefill_batch_rows: usize,
    /// `[memory] floor_gb` in bytes: what the server keeps available on this Mac. The ranks compare it at start.
    pub floor_bytes: u64,
    /// `[memory] wait_s`: how long a request waits for memory before it is refused.
    pub memory_wait: Duration,
}

#[derive(Deserialize)]
struct LeoToml {
    model_dir: String,
    hf_snapshot: Option<String>,
    #[serde(default)]
    lock_host: String,
    hosts: Vec<Host>,
    ports: Ports,
    #[serde(default)]
    serve: Serve,
    #[serde(default)]
    memory: Memory,
}

#[derive(Deserialize)]
struct Ports {
    http: u16,
    control: u16,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Serve {
    max_sequences: Option<usize>,
    priority_slots: Option<usize>,
    max_top_logprobs: Option<u32>,
    dspark_batch_from: Option<usize>,
    prefill_batch_from: Option<usize>,
    prefill_batch_rows: Option<usize>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Memory {
    // Any value, so that each wrong one gets the same message.
    floor_gb: Option<toml::Value>,
    wait_s: Option<toml::Value>,
}

impl Memory {
    fn floor_bytes(&self) -> Result<u64> {
        let gb = whole("floor_gb", &self.floor_gb, "GB", FLOOR_GB)?;
        Ok(gb.unwrap_or(DEFAULT_FLOOR_GB) * GB)
    }

    fn wait(&self) -> Result<Duration> {
        let seconds = whole("wait_s", &self.wait_s, "seconds", WAIT_S)?;
        Ok(Duration::from_secs(seconds.unwrap_or(DEFAULT_WAIT_S)))
    }
}

/// The `[memory]` entry `key`: None without one, an error unless it is a whole number in `range`.
fn whole(
    key: &str,
    value: &Option<toml::Value>,
    unit: &str,
    range: std::ops::RangeInclusive<u64>,
) -> Result<Option<u64>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let n = value.as_integer().and_then(|n| u64::try_from(n).ok());
    let n = n.filter(|n| range.contains(n)).with_context(|| {
        let (least, most) = (range.start(), range.end());
        format!(
            "[memory] {key} is {value}; it must be a whole number of {unit} in {least}..={most} \
             (leo.example.toml)"
        )
    })?;
    Ok(Some(n))
}

impl RankEnv {
    /// From the config (`leo_paths::config_file`), `$LEO_RUN_DIR`, `$HOME` and the lease verified at entry
    /// (`crate::lease`).
    pub fn from_env() -> Result<Self> {
        let paths = leo_paths::Paths::from_env()?;
        let path = paths.config_file();
        let text = std::fs::read_to_string(path).with_context(|| {
            format!(
                "reading {} (the config; `leoctl sync` installs it)",
                path.display()
            )
        })?;
        let home = PathBuf::from(std::env::var_os("HOME").context("HOME is not set")?);
        let run_dir = std::env::var_os("LEO_RUN_DIR")
            .filter(|d| !d.is_empty())
            .map(PathBuf::from);
        let var = |k: &str| {
            std::env::var_os(k)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        };
        let lock_home = var(leo_paths::LOCK_HOST_HOME_ENV).unwrap_or_else(|| home.clone());
        let lock_cwd = var(leo_paths::LOCK_HOST_CWD_ENV).unwrap_or_else(|| home.clone());
        let mut env = Self::parse_on(&text, &home, (&lock_home, &lock_cwd), run_dir)
            .with_context(|| format!("parsing {}", path.display()))?;
        env.attach = crate::lease::recorded();
        Ok(env)
    }

    /// The segment of an attach lease: the manifest is the one `leoctl hold` writes for this model dir
    /// (`<data>/shm/manifest-<model dir name>.tsv`).
    pub(crate) fn segment_lease(
        &self,
        a: &crate::lease::Attach,
    ) -> Result<leo_weights::SegmentLease> {
        let name = self
            .model_dir
            .file_name()
            .and_then(|n| n.to_str())
            .context("the model dir has no name")?;
        let paths = leo_paths::Paths::from_env()?;
        Ok(leo_weights::SegmentLease {
            generation: a.generation.clone(),
            roots: a.roots.clone(),
            users_fd: a.users_fd,
            manifest: paths.shm_data_dir().join(format!("manifest-{name}.tsv")),
        })
    }

    /// From leo.toml's text, with `~` expanded to `home`; `hf_snapshot` as a launch on this host from `home` reads it
    /// ([`Self::parse_on`] with `home` as the lock host's home and directory).
    pub fn parse(text: &str, home: &Path, run_dir: Option<PathBuf>) -> Result<Self> {
        Self::parse_on(text, home, (home, home), run_dir)
    }

    /// [`Self::parse`], with `hf_snapshot` read against `lock_dirs`, the lock host's home and the launcher's working
    /// directory ([`snapshot_on_this_host`]).
    pub fn parse_on(
        text: &str,
        home: &Path,
        lock_dirs: (&Path, &Path),
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let mut t: LeoToml = toml::from_str(text)?;
        validate(&mut t.hosts, &t.lock_host).map_err(anyhow::Error::msg)?;
        let max_sequences = t
            .serve
            .max_sequences
            .unwrap_or(leo_engine::DEFAULT_MAX_SEQUENCES);
        let max_sequences = NonZeroUsize::new(max_sequences)
            .context("[serve] max_sequences is 0; it must be at least 1 (leo.example.toml)")?;
        let priority_slots = t
            .serve
            .priority_slots
            .unwrap_or(leo_engine::DEFAULT_PRIORITY_SLOTS);
        let max_top_logprobs = t.serve.max_top_logprobs.unwrap_or(DEFAULT_MAX_TOP_LOGPROBS);
        let cap = u32::from(leo_engine::MAX_TOP_LOGPROBS);
        ensure!(
            (1..=cap).contains(&max_top_logprobs),
            "[serve] max_top_logprobs is {max_top_logprobs}; it must be in 1..={cap} (leo.example.toml)"
        );
        let dspark_batch_from = t
            .serve
            .dspark_batch_from
            .unwrap_or(leo_engine::DEFAULT_DSPARK_BATCH_FROM);
        ensure!(
            dspark_batch_from >= 2,
            "[serve] dspark_batch_from is {dspark_batch_from}; it must be at least 2 (leo.example.toml)"
        );
        let prefill_batch_from = t
            .serve
            .prefill_batch_from
            .unwrap_or(leo_engine::DEFAULT_PREFILL_BATCH_FROM);
        ensure!(
            prefill_batch_from >= 2,
            "[serve] prefill_batch_from is {prefill_batch_from}; it must be at least 2 (leo.example.toml)"
        );
        let prefill_batch_rows = t
            .serve
            .prefill_batch_rows
            .unwrap_or(leo_engine::DEFAULT_PREFILL_BATCH_ROWS);
        let cap = leo_model::PREFILL_BATCH_ROWS;
        ensure!(
            (1..=cap).contains(&prefill_batch_rows),
            "[serve] prefill_batch_rows is {prefill_batch_rows}; it must be in 1..={cap} (leo.example.toml)"
        );
        let floor_bytes = t.memory.floor_bytes()?;
        let memory_wait = t.memory.wait()?;
        Ok(RankEnv {
            model_dir: expand(&t.model_dir, home),
            hf_snapshot: t
                .hf_snapshot
                .as_deref()
                .map(|d| snapshot_on_this_host(d, home, lock_dirs)),
            attach: None,
            rank0_addr: t.hosts[0].addr.clone(),
            http: t.ports.http,
            control: t.ports.control,
            run_dir,
            max_sequences,
            priority_slots,
            max_top_logprobs,
            dspark_batch_from,
            prefill_batch_from,
            prefill_batch_rows,
            floor_bytes,
            memory_wait,
        })
    }
}

/// leo.toml's `hf_snapshot` text `p` on this host: read on the lock host as `leoctl hold` reads it
/// ([`leo_paths::under_home`] with `lock_dirs`, the lock host's home and the launcher's working directory), then the
/// same part below that home under this host's `home`. Err (the reason) when it does not lie under the lock host's
/// home.
pub fn snapshot_on_this_host(
    p: &str,
    home: &Path,
    (lock_home, lock_cwd): (&Path, &Path),
) -> std::result::Result<PathBuf, String> {
    let (_, rel) =
        leo_paths::under_home(Path::new(p), lock_home, lock_cwd, "leo.toml hf_snapshot")?;
    Ok(home.join(rel))
}

/// `p` with a leading `~` replaced by `home`.
pub(crate) fn expand(p: &str, home: &Path) -> PathBuf {
    match Path::new(p).strip_prefix("~") {
        Ok(rest) => home.join(rest),
        Err(_) => PathBuf::from(p),
    }
}
