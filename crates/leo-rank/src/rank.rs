//! One rank: the TP group, the config, the weights, the model and the draft ([`Rank::open`]), the model as the
//! engine drives it ([`RankModel`], [`RankCache`], [`GpuLogits`]) in a decode [`Mode`] ([`decode_model`]), and the
//! helpers every mode shares: the MLX thread, the decode loops ([`lookahead`], [`spec_generate`]), the cross-rank
//! check and the build id.
//!
//! With DSpark (`d<K>`, [`Cycle`]) text requests decode speculatively (`spec_start`, `spec_step`,
//! `spec_step_batch`). Each writes a `dspark_request` line to the rank log when it ends.

use std::collections::BTreeMap;
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use leo_engine::sampling::select_top;
use leo_engine::timeline::TickTrace;
use leo_engine::vision::{ImageSpan, ImageSpans, ProjectedRows, ROW_BYTES, ROW_WIDTH};
use leo_engine::{Ahead, Hello, Logits, PrefillPace, RowPick, SamplingParams, SpecRow, StepModel};
use leo_mlx::ops::{argmax, astype, logsumexp, reshape, slice, slice_update, subtract, take};
use leo_mlx::{Array, Dtype, async_eval, eval};
use leo_model::dspark::draft::Draft;
use leo_model::dspark::{
    BatchTimes, Cycle, CycleRecord, CycleStream, Emitted, Limits, Policy, Sampling, sample,
};
use leo_model::{
    BlockRange, Cache, Config, MAX_BATCH, Model, PREFIX_BLOCK, PrefillPart, Prefilled, RowSpan,
    served,
};
use leo_tp::{Collective, Identity, Tp, TpConfig};
use leo_weights::{Refused, WeightSource};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::identity::CONFIG;
use crate::prefix::{Flusher, StateId};
use crate::probe::spec_policy::Stopped;
use crate::steady::Sample;
use crate::table_cache::TableCache;
use crate::verify_moe::{CallTrace, StreamOutcome, VerifyMoeTrace};

/// Bench rule: EOS's logit is lowered by this much before the greedy pick (EOS is never chosen).
pub const EOS_BIAS: f32 = -100.0;

/// The MLX buffer cache limit (bytes), set when a rank opens: MLX keeps freed buffers for reuse up to this much and
/// frees the least recently used ones beyond it. Unbounded (MLX's default, 1.5× the recommended working set), the
/// cache kept every buffer size the prefill chunks allocated and grew to 28 GB in one 128K prefill and 37 GB over a
/// serving session of 16K and 128K requests. A 16K prefill's recurring buffers fill about 20 GB: at 16 GB its TTFT
/// is 4 % up, at 20 GB 1.4 % (docs/ops.md section 8). The largest limit of the serving ladder
/// ([`crate::serve::CACHE_LADDER`]), which the engine lowers, from idle, for a request that does not fit at it.
pub const MLX_CACHE_LIMIT: usize = 20_000_000_000;

/// Sets MLX's buffer cache limit to `bytes` and releases what the cache holds above it: its bytes before and after. MLX trims
/// inside an allocation only, so this makes one: an array of host data allocates at once, without the GPU.
fn trim_mlx_cache(bytes: u64) -> (usize, usize) {
    use leo_mlx::memory;
    let before = memory::cache();
    memory::set_cache_limit(usize::try_from(bytes).unwrap_or(usize::MAX));
    drop(Array::from_slice(&[0i32], &[1]));
    (before, memory::cache())
}

/// Normalizes an idle sample to an empty MLX cache: the cache the guard charges back in full (up to
/// [`MLX_CACHE_LIMIT`]) is credited. The prefix tier's memory is in `raw` as it is used; what it may still grow by
/// is not subtracted here, the ledger charges it per request ([`prefix_free`]). A zero raw sample cannot grant
/// credit.
fn normalized_available(raw: u64, mlx_cache: u64) -> u64 {
    if raw == 0 {
        return 0;
    }
    let effective = u128::from(raw) + u128::from(mlx_cache.min(MLX_CACHE_LIMIT as u64));
    u64::try_from(effective).unwrap_or(u64::MAX)
}

/// Both figures of an idle sample with the MLX cache credited, `(available, steady)`: what the guard and the ledger use.
fn credited(sample: Sample, mlx_cache: u64) -> (u64, u64) {
    let credit = |bytes| normalized_available(bytes, mlx_cache);
    (credit(sample.counted), credit(sample.steady))
}
/// What the prefix tier may still grow by: its budget less what it holds.
fn prefix_free(prefix_budget: u64, prefix_used: u64) -> u64 {
    prefix_budget.saturating_sub(prefix_used)
}

/// How requests decode: serving's `--decode` and bench's configs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Plain decode: greedy or sampled, with the one-step lookahead (`plain`, named `leo`).
    Plain,
    /// DSpark with K drafts per cycle (`d<K>`, named `leo@d<K>`; needs the draft).
    DSpark(usize),
}

/// Serving's decode mode when `--decode` is not given: DSpark d5 (a design decision, docs/design.md §1).
pub const DEFAULT_SERVE_MODE: Mode = Mode::DSpark(5);

impl FromStr for Mode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        let s = s.trim();
        if s == "plain" {
            return Ok(Mode::Plain);
        }
        match s.strip_prefix('d').map(str::parse::<usize>) {
            Some(Ok(k)) if k >= 1 => Ok(Mode::DSpark(k)),
            _ => Err(format!(
                "unknown config {s:?} (want plain or d<K> (K >= 1))"
            )),
        }
    }
}

/// The flag spelling `FromStr` reads back: `plain` or `d<K>`.
impl std::fmt::Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Mode::Plain => f.write_str("plain"),
            Mode::DSpark(k) => write!(f, "d{k}"),
        }
    }
}

impl Mode {
    /// The config's name in the records.
    pub fn name(self) -> String {
        match self {
            Mode::Plain => CONFIG.to_string(),
            Mode::DSpark(k) => format!("{CONFIG}@d{k}"),
        }
    }

    /// Whether this mode needs the DSpark draft.
    pub fn is_dspark(self) -> bool {
        matches!(self, Mode::DSpark(_))
    }
}

/// Whether the launch loads the DSpark draft ([`Rank::open`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Drafts {
    pub dspark: bool,
}

impl Drafts {
    /// Whether any of the modes needs the draft.
    pub fn for_modes(modes: impl IntoIterator<Item = Mode>) -> Self {
        Self {
            dspark: modes.into_iter().any(Mode::is_dspark),
        }
    }
}

/// The model as the engine drives it in `mode`: plain ([`RankModel::new`]: the picks are the caller's, `biases` are
/// not used) or DSpark with K drafts per cycle and logit `biases` on every pick. Err for DSpark without the draft
/// or with K outside `1 ..= dspark_block_size`.
pub fn decode_model<'a>(
    model: &'a Model,
    comm: &'a dyn Collective,
    draft: Option<&'a Draft>,
    mode: Mode,
    biases: &[(u32, f32)],
) -> Result<RankModel<'a>> {
    let m = RankModel::new(model, comm);
    match mode {
        Mode::Plain => Ok(m),
        Mode::DSpark(depth) => m.with_dspark(DSpark {
            draft: draft.context("DSpark needs the draft: the rank was opened without it")?,
            depth,
            survival: true,
            biases: biases.to_vec(),
        }),
    }
}

/// Builds the Metal pipelines of the prefill and decode calls ([`served::build`]; the speculative ones with `draft`), so
/// that no request waits for a compile. For a server, before it takes requests, on the MLX thread; nothing is exchanged,
/// so the ranks need not wait for each other.
pub fn build_pipelines(model: &Model, draft: Option<&Draft>) -> Result<()> {
    let t = Instant::now();
    let comm = Identity::new(model.rank, model.size);
    let built = served::build(model, draft, comm, &served_picks)?;
    tracing::info!(
        kernels = built.kernels,
        operations = built.operations,
        graphs_ms = built.graphs_ms,
        compile_ms = built.build.compile_ms,
        mlx_ms = built.build.mlx_ms,
        operations_ms = built.build.operations_ms,
        ms = t.elapsed().as_secs_f64() * 1e3,
        "prefill and decode pipelines built"
    );
    Ok(())
}

/// The process exit code of a failed run: 7 when the weights choice was refused (`leo_weights::Refused`), a probe's own
/// when it stopped itself ([`Stopped`]), else 1.
pub fn exit_code(e: &anyhow::Error) -> i32 {
    if e.chain().any(|c| c.is::<Refused>()) {
        leo_weights::EXIT_REFUSED
    } else if let Some(s) = e.chain().find_map(|c| c.downcast_ref::<Stopped>()) {
        s.code
    } else {
        1
    }
}

/// Spawns the rank's one MLX thread (all MLX work and the transport's encoding run on it) at QoS
/// user-interactive, and runs `f` there.
pub fn run_on_mlx_thread<T, F>(f: F) -> Result<JoinHandle<T>>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    std::thread::Builder::new()
        .name("mlx".into())
        .spawn(move || {
            // SAFETY: sets the calling thread's own QoS class; no pointers.
            let rc = unsafe {
                libc::pthread_set_qos_class_self_np(
                    libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE,
                    0,
                )
            };
            tracing::info!(
                rc,
                "mlx thread: pthread_set_qos_class_self_np(USER_INTERACTIVE)"
            );
            f()
        })
        .context("spawning the MLX thread")
}

/// Runs `f` on the MLX thread ([`run_on_mlx_thread`]) and waits for it; a panic there is resumed here.
pub fn on_mlx_thread<T, F>(f: F) -> Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T> + Send + 'static,
{
    match run_on_mlx_thread(f)?.join() {
        Ok(r) => r,
        Err(p) => std::panic::resume_unwind(p),
    }
}

/// sha256 (hex) of this executable: Hello's build identity (both ranks run the binary `leoctl sync` copied).
pub fn build_id() -> Result<String> {
    let exe = std::env::current_exe().context("current_exe")?;
    let bytes = std::fs::read(&exe).with_context(|| format!("reading {}", exe.display()))?;
    Ok(hex::encode(Sha256::digest(&bytes)))
}

/// Whether every rank passed the same `digest`: an `all_gather` of it as a `[1, 8]` i32 row. With
/// `Identity` of size > 1 the other ranks' rows are zeros, so it is true only for an all-zero digest.
pub fn same_on_ranks(comm: &dyn Collective, digest: [u8; 32]) -> Result<bool> {
    let words: Vec<i32> = digest
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| i32::from_le_bytes(*w))
        .collect();
    let g = comm.all_gather(&Array::from_slice(&words, &[1, 8]))?;
    eval(&[&g])?;
    let n = comm.size();
    ensure!(
        g.shape() == [n as i32, 8],
        "all_gather shape {:?}, want [{n}, 8]",
        g.shape()
    );
    let rows = g.to_vec::<i32>()?;
    Ok(rows.as_chunks::<8>().0.iter().all(|r| r[..] == words[..]))
}

/// Fails unless every rank drafts from the same tables ([`Draft::shortlist_digest`]), or none does.
fn agree_on_shortlist(comm: &dyn Collective, digest: [u8; 32]) -> Result<()> {
    ensure!(
        same_on_ranks(comm, digest)?,
        "the ranks' draft shortlists differ (rank {}: {})",
        comm.rank(),
        hex::encode(digest)
    );
    Ok(())
}

/// The smallest `value` over the ranks: an `all_gather` of it as a `[1, 2]` i32 row (low and high word). With
/// `Identity` of size > 1 the other ranks' rows are zeros, so the answer is 0.
pub fn min_on_ranks(comm: &dyn Collective, value: u64) -> Result<u64> {
    let words = [value as u32 as i32, (value >> 32) as u32 as i32];
    let g = comm.all_gather(&Array::from_slice(&words, &[1, 2]))?;
    eval(&[&g])?;
    let n = comm.size();
    ensure!(
        g.shape() == [n as i32, 2],
        "all_gather shape {:?}, want [{n}, 2]",
        g.shape()
    );
    let rows = g.to_vec::<i32>()?;
    Ok(rows
        .as_chunks::<2>()
        .0
        .iter()
        .map(|r| u64::from(r[0] as u32) | u64::from(r[1] as u32) << 32)
        .min()
        .unwrap_or(0))
}

/// The digest of a [`Hello`]'s fields the ranks compare in the line-up.
pub fn line_up_digest(h: &Hello) -> [u8; 32] {
    let mut d = Sha256::new();
    d.update(h.config_sha);
    d.update(h.layout_sha);
    d.update(h.build.as_bytes());
    d.finalize().into()
}

/// Whether every rank of `comm` holds the same [`Hello`] fields as `h`.
pub fn line_up(comm: &dyn Collective, h: &Hello) -> Result<bool> {
    same_on_ranks(comm, line_up_digest(h))
}

/// One rank of the launch. Fields drop in order: the model and draft before the weights they use, the transport last.
pub struct Rank {
    pub model: Model,
    /// The DSpark draft, when the launch asked for it ([`Rank::open`]'s `drafts`).
    pub draft: Option<Draft>,
    pub weights: Box<dyn WeightSource>,
    pub tp: Tp,
    pub env: crate::env::RankEnv,
    /// [`build_id`].
    pub build: String,
    /// Seconds from the start of `open` to the loaded model (TP init included).
    pub load_s: f64,
}

impl Rank {
    /// Config, TP group (JACCL + TpAllSum + keep-alive; blocks until the peer is there), weights (the resident
    /// segment, else the files; `Refused` maps to exit 7 via [`exit_code`]), the model and, when requested, the
    /// DSpark draft. With the draft, the model dir must have its stages (`tp2-dspark`), and its split tensors are
    /// this rank's copies (about 8 GB). Then the ranks agree on the kernels of batched calls
    /// ([`Model::qualify_tensor_unit`]).
    /// Writes `$LEO_RUN_DIR/init.json`. Call it on the MLX thread.
    pub fn open(env: crate::env::RankEnv, drafts: Drafts) -> Result<Rank> {
        let t0 = Instant::now();
        leo_mlx::memory::set_cache_limit(MLX_CACHE_LIMIT);
        let build = build_id()?;
        let cfg = Config::from_dir(&env.model_dir)?;
        let nbytes = u32::try_from(cfg.dim() * 2)?;
        let tp = Tp::init(&TpConfig::new(&env.rank0_addr, nbytes))?;
        tracing::info!(rank = tp.rank(), size = tp.size(), "tp ready");
        let weights = match &env.attach {
            Some(a) => leo_weights::open_leased(&env.model_dir, &env.segment_lease(a)?)?,
            None => leo_weights::open(&env.model_dir)?,
        };
        let model = Model::load(weights.as_ref(), &tp, &cfg)?;
        let draft = if drafts.dspark {
            let d =
                Draft::load(weights.as_ref(), &model, &tp).context("loading the DSpark draft")?;
            tracing::info!(
                depth = d.dc.dspark_block_size,
                available = leo_shm::holder::available_bytes(),
                "DSpark draft loaded"
            );
            Some(d)
        } else {
            None
        };
        let load_s = t0.elapsed().as_secs_f64();
        let mut rank = Rank {
            model,
            draft,
            weights,
            tp,
            env,
            build,
            load_s,
        };
        tracing::info!(load_s, "model loaded");
        rank.model
            .qualify_tensor_unit(rank.draft.as_mut(), &rank.tp)
            .context("agreeing on the kernels of batched calls")?;
        if let Some(d) = &rank.draft {
            agree_on_shortlist(&rank.tp, d.shortlist_digest())?;
        }
        if let Some(dir) = &rank.env.run_dir {
            rank.write_init(dir)?;
        }
        Ok(rank)
    }

    pub fn rank(&self) -> usize {
        self.tp.rank()
    }

    pub fn size(&self) -> usize {
        self.tp.size()
    }

    /// What must match between the ranks: config, weight layout and build.
    pub fn hello(&self) -> Hello {
        Hello::new(
            self.model.cfg.sha(),
            self.weights.layout_sha(),
            self.build.clone(),
        )
    }

    /// The line-up after [`Rank::open`]: blocks until every rank has loaded (so load skew cannot time out the
    /// first decode's window spin) and fails unless all hold the same [`Rank::hello`] fields.
    pub fn line_up(&self) -> Result<()> {
        let h = self.hello();
        ensure!(
            line_up(&self.tp, &h)?,
            "the ranks differ in config, weight layout or build (rank {}: config {}, layout {}, build {})",
            self.rank(),
            hex::encode(h.config_sha),
            hex::encode(h.layout_sha),
            h.build
        );
        Ok(())
    }

    /// The model with this rank's transport, as the engine drives it: plain greedy decode.
    pub fn step_model(&self) -> RankModel<'_> {
        RankModel::new(&self.model, &self.tp)
    }

    /// [`decode_model`] with this rank's model, transport and draft.
    pub fn decode_model(&self, mode: Mode, biases: &[(u32, f32)]) -> Result<RankModel<'_>> {
        decode_model(&self.model, &self.tp, self.draft.as_ref(), mode, biases)
    }

    /// [`Rank::decode_model`] in DSpark mode at `depth` drafts per cycle, with logit `biases` on every pick; Err
    /// without the draft (opened without `dspark`) or with a depth outside `1 ..= dspark_block_size`.
    pub fn dspark_model(&self, depth: usize, biases: &[(u32, f32)]) -> Result<RankModel<'_>> {
        self.decode_model(Mode::DSpark(depth), biases)
    }

    /// `init.json`: rank, host, pid, load time, the MLX_*/JACCL_* env, build id, config and layout shas, the
    /// memory available after the load and `iogpu.disable_wired_collector` ([`wired_collector_sysctl`]).
    fn write_init(&self, dir: &Path) -> Result<()> {
        let env: BTreeMap<String, String> = std::env::vars()
            .filter(|(k, _)| k.starts_with("MLX_") || k.starts_with("JACCL_"))
            .collect();
        let available = leo_shm::holder::available_bytes();
        let floor = self.env.floor_bytes;
        if available < floor {
            let gb = floor as f64 / 1e9;
            tracing::warn!(
                available,
                "less than the {gb} GB floor available after the load"
            );
        }
        let v = json!({
            "rank": self.rank(),
            "size": self.size(),
            "host": leo_paths::host::hostname(),
            "pid": std::process::id(),
            "load_s": self.load_s,
            "model_dir": self.env.model_dir,
            "build": self.build,
            "config_sha": hex::encode(self.model.cfg.sha()),
            "layout_sha": hex::encode(self.weights.layout_sha()),
            "available_bytes": available,
            "iogpu_disable_wired_collector": wired_collector_sysctl(),
            "dspark_block_size": self.draft.as_ref().map(|d| d.dc.dspark_block_size),
            "env": env,
        });
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let path = dir.join("init.json");
        std::fs::write(&path, format!("{v:#}\n"))
            .with_context(|| format!("writing {}", path.display()))
    }
}

/// `sysctl -n iogpu.disable_wired_collector` on this Mac (`1`: macOS's IOGPU wired collector is off, as runs want;
/// docs/ops.md), or None when it cannot be read.
fn wired_collector_sysctl() -> Option<String> {
    let o = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "iogpu.disable_wired_collector"])
        .stdin(std::process::Stdio::null())
        .output()
        .ok()?;
    o.status
        .success()
        .then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

/// The DSpark settings of a [`RankModel`]: requests (greedy and sampled) decode in cycles ([`Cycle`]) of `depth`
/// drafts.
pub struct DSpark<'a> {
    pub draft: &'a Draft,
    /// Drafts per cycle: 1 ..= the draft's block size.
    pub depth: usize,
    /// Sampled requests of `depth` 4 or more draft and verify by `leo_model::dspark::survival` (`Policy::survival`).
    pub survival: bool,
    /// Logit biases (index, value) of every pick (bench: EOS [`EOS_BIAS`]; serving: none).
    pub biases: Vec<(u32, f32)>,
}

impl DSpark<'_> {
    fn policy(&self) -> Policy {
        Policy {
            depth: self.depth,
            survival: self.survival,
        }
    }
}

/// One request's speculative cycle, as [`RankModel`] hands it to the engine. Emits one
/// `{"event":"dspark_request",...}` JSON line to the rank log on drop (request end, cancel included).
pub struct RankSpec {
    cycle: Box<Cycle>,
    rank: usize,
    /// The engine's request id ([`StepModel::set_request`]; 0 outside serving).
    id: u64,
    tokens: usize,
    /// The raw top-k of every emitted token this rank reports (`params.top_logprobs` ≥ 2 on rank 0), else 0.
    top: usize,
    /// The cycle's log-probability rows of the tokens emitted but not read yet (one per token).
    top_rows: Vec<Array>,
    /// The top-k alternatives read, one list per emitted token, until [`StepModel::take_spec_top`] takes them.
    tops: Vec<Vec<(u32, f32)>>,
}

impl RankSpec {
    /// [`RankSpec::cycle`], for the policy probe, which steps it itself and passes what it emits to
    /// [`RankSpec::emitted`].
    pub(crate) fn cycle_mut(&mut self) -> &mut Cycle {
        &mut self.cycle
    }

    /// The request's DSpark state, for the operator probe.
    pub(crate) fn cycle(&self) -> &Cycle {
        &self.cycle
    }

    /// A request's verify cycles recorded so far (in order; empty until the first verify step).
    pub fn records(&self) -> &[CycleRecord] {
        self.cycle.records()
    }

    /// The number of verify cycles recorded so far.
    fn cycles(&self) -> usize {
        self.records().len()
    }

    /// Counts one cycle's tokens and checks the cycle invariant: between cycles the cache holds the prefill, the
    /// prompt's last token and every emitted token but the last. Returns the tokens with their logprobs.
    pub(crate) fn emitted(&mut self, cache: &RankCache, out: Emitted) -> Result<Vec<(u32, f32)>> {
        self.tokens += out.tokens.len();
        if self.top >= 2 {
            let rows = self.cycle.take_top_rows();
            ensure!(
                rows.len() == out.tokens.len(),
                "a cycle kept {} log-probability rows for {} tokens",
                rows.len(),
                out.tokens.len()
            );
            self.top_rows.extend(rows);
        }
        if !out.ended {
            let pos = cache.position()?;
            ensure!(
                pos == cache.prefilled.len() + self.tokens,
                "after a cycle the cache holds {pos} tokens, want {} prefilled + {} emitted",
                cache.prefilled.len(),
                self.tokens
            );
        }
        Ok(out.tokens.into_iter().zip(out.logprobs).collect())
    }
}

/// Reads the log-probability rows the requests' cycles kept for their emitted tokens ([`RankSpec::emitted`]; one
/// evaluation for all) and keeps each token's raw top k ([`select_top`]) for [`StepModel::take_spec_top`]. Only the
/// reporting rank keeps rows; the rows are the verify's and the activation's own, so this adds no collective.
fn read_spec_tops<'s>(specs: impl IntoIterator<Item = &'s mut RankSpec>) -> Result<()> {
    let mut specs: Vec<&mut RankSpec> = specs
        .into_iter()
        .filter(|s| !s.top_rows.is_empty())
        .collect();
    if specs.is_empty() {
        return Ok(());
    }
    eval(&specs.iter().flat_map(|s| &s.top_rows).collect::<Vec<_>>())?;
    for s in &mut specs {
        for row in std::mem::take(&mut s.top_rows) {
            s.tops.push(select_top(&row.to_vec::<f32>()?, s.top));
        }
    }
    Ok(())
}

/// [`read_spec_tops`] of a batched cycle's rows, when one of them reports top logprobs.
fn read_batch_tops(rows: &mut [SpecRow<'_, RankSpec, RankCache>]) -> Result<()> {
    if !rows.iter().any(|r| r.spec.top >= 2) {
        return Ok(());
    }
    read_spec_tops(rows.iter_mut().map(|r| &mut *r.spec))
}

impl Drop for RankSpec {
    fn drop(&mut self) {
        leo_obs::data_line(dspark_request_summary(
            self.rank,
            self.id,
            self.tokens,
            self.cycle.rule(),
            self.records(),
        ));
    }
}

/// One [`Cycle::step_batch_timed`] call's phase times on the serving timeline (inside the engine's
/// `serve_spec_batch` span): an instant `serve_spec_model_<phase>` per phase, `bytes` the call's rows (the verify
/// blocks for `verify`), `aux` the phase's host wall time in µs. A call of one row runs `Cycle::step` and records
/// none.
fn trace_batch_times(trace: TickTrace<'_>, rows: usize, t: &BatchTimes) {
    if rows < 2 {
        return;
    }
    let us = |ms: f64| (ms * 1e3).round() as u64;
    let rows = rows as u64;
    for (name, ms) in [
        ("serve_spec_model_begin", t.begin),
        ("serve_spec_model_prepare", t.prepare),
        ("serve_spec_model_read", t.read),
        ("serve_spec_model_settle", t.settle),
        ("serve_spec_model_draft", t.draft),
        ("serve_spec_model_finish", t.finish),
    ] {
        trace.instant(name, rows, us(ms), None);
    }
    trace.instant(
        "serve_spec_model_verify",
        t.blocks as u64,
        us(t.verify),
        None,
    );
}

/// One traced DSpark step for the verify MoE trace: disarms the capture and joins its blocks with each call slot's
/// (request id, records now, records before the call, the stream's error): a slot whose request gained a record
/// verified that cycle (its ordinal the old count); one with neither a record, an error nor a block emitted its
/// activation. `error` is the call's own.
fn traced_call(
    t0: Instant,
    times: Option<BatchTimes>,
    slots: Vec<(u64, &[CycleRecord], usize, Option<String>)>,
    error: Option<String>,
) -> CallTrace {
    let routes = VerifyMoeTrace::disarm();
    let streams = slots.len();
    let outcomes: Vec<StreamOutcome> = slots
        .into_iter()
        .map(|(id, records, before, error)| {
            let record = records.get(before).cloned();
            StreamOutcome {
                id,
                cycle: record.as_ref().map(|_| before),
                record,
                error,
            }
        })
        .collect();
    let in_block = |slot: usize| {
        routes
            .blocks
            .iter()
            .any(|b| b.streams.iter().any(|s| s.slot == slot))
    };
    let activations = outcomes
        .iter()
        .enumerate()
        .filter(|(i, o)| o.record.is_none() && o.error.is_none() && !in_block(*i))
        .count();
    CallTrace {
        streams,
        activations,
        error,
        times,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
        routes,
        outcomes,
    }
}

/// Summary and full per-cycle trace of one DSpark request, as [`RankSpec::drop`] writes it to the rank log.
pub fn dspark_request_summary(
    rank: usize,
    id: u64,
    tokens: usize,
    rule: &str,
    records: &[CycleRecord],
) -> Value {
    let mut r_hist: BTreeMap<usize, usize> = BTreeMap::new();
    let mut depth_hist: BTreeMap<usize, usize> = BTreeMap::new();
    let mut ms_groups: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut trace = Vec::with_capacity(records.len());
    let mut conf = Vec::with_capacity(records.len());
    let mut head = Vec::with_capacity(records.len());
    let logged = |v: &[f32]| -> Vec<Option<f64>> {
        v.iter()
            .map(|&c| c.is_finite().then(|| round4(f64::from(c))))
            .collect()
    };
    let mut cycle_tokens = 0usize;

    for r in records {
        *r_hist.entry(r.rows).or_default() += 1;
        *depth_hist.entry(r.depth).or_default() += 1;
        ms_groups
            .entry(format!("d{}R{}", r.depth, r.rows))
            .or_default()
            .push(r.ms);
        cycle_tokens += r.accepted + 1;
        trace.push(json!([
            r.depth,
            r.rows,
            r.accepted,
            round3(r.ms),
            r.call_rows,
            r.call_streams,
            r.others,
            r.call_draft_rows
        ]));
        conf.push(logged(&r.conf));
        head.push(logged(&r.head));
    }

    let ms_by: BTreeMap<String, Value> = ms_groups
        .into_iter()
        .map(|(k, v)| {
            let s = crate::bench::stats(&v).ok();
            let p50 = s.as_ref().map(|s| round3(s.p50));
            let mean = s.as_ref().map(|s| round3(s.mean));
            (k, json!({"n": v.len(), "p50": p50, "mean": mean}))
        })
        .collect();

    let tau = (!records.is_empty()).then(|| round4(cycle_tokens as f64 / records.len() as f64));

    json!({
        "event": "dspark_request",
        "rank": rank,
        "id": id,
        "rule": rule,
        "tokens": tokens,
        "cycles": records.len(),
        "tau": tau,
        "r_hist": r_hist,
        "depth_hist": depth_hist,
        "ms_by": ms_by,
        "trace": trace,
        "conf": conf,
        "head": head,
    })
}

fn round3(v: f64) -> f64 {
    (v * 1e3).round() / 1e3
}

fn round4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}

/// The cache a [`RankModel`] keeps for a request: the model's [`Cache`], the tokens prefilled into it (the DSpark
/// cycle's history, and the check that the cache holds the prompt but its last token), and the prefill's draft tap
/// capture calls (first position, taps), which prime the draft's rings: recorded only by a [`RankModel`] with
/// [`DSpark`] (`Model::prefill_taps`; a plain model's prefill builds none), empty for cache snapshots and before a
/// prefix hit's replay. Captured block ranges sit behind an `Arc` so lookahead snapshots share the metadata.
#[derive(Clone)]
pub struct RankCache {
    pub cache: Cache,
    /// The tokens the prefill fed, in order (decode steps are not added).
    pub prefilled: Vec<u32>,
    /// The prefill's capture calls: (first position, taps bf16 [1, rows, 3 · dim]), in order.
    pub prompt_taps: Vec<(i64, Array)>,
    /// Full [`PREFIX_BLOCK`] ranges completed by prefill (including a block straddling a restored
    /// checkpoint), in order. Empty unless capture is on.
    pub blocks: Arc<Vec<BlockRange>>,
    /// End and state ID of the last restored **full** block (zero/root if only a partial was restored).
    /// A partial hit may be extended into that next block; it is never its own parent.
    pub(crate) restored_prefix: Option<(usize, StateId)>,
    /// A global-only hit must replay its tail before ordinary prefill or decode.
    replay_pending: bool,
    /// The hit its prefill counts its chunks from ([`leo_model::hit_origin`]), set by each slice.
    origin: Option<usize>,
}

impl RankCache {
    pub fn new(cache: Cache) -> Self {
        RankCache {
            cache,
            prefilled: Vec::new(),
            prompt_taps: Vec::new(),
            blocks: Arc::default(),
            restored_prefix: None,
            replay_pending: false,
            origin: None,
        }
    }

    /// A cache snapshot that holds `prefilled`, with no prompt taps.
    pub fn snapshot(cache: Cache, prefilled: &[u32]) -> Result<Self> {
        let mut c = Self::new(cache);
        c.prefilled = prefilled.to_vec();
        c.check_position()?;
        Ok(c)
    }

    pub(crate) fn prefix_hit(
        cache: Cache,
        prefilled: &[u32],
        full_parent: StateId,
    ) -> Result<Self> {
        let mut c = Self::snapshot(cache, prefilled)?;
        let full_end = prefilled.len() / PREFIX_BLOCK * PREFIX_BLOCK;
        c.restored_prefix = Some((full_end, full_parent));
        c.replay_pending = true;
        Ok(c)
    }

    /// The model cache's bytes (not prompt taps or range metadata).
    pub fn bytes(&self) -> u64 {
        self.cache.bytes()
    }

    /// The tokens in the cache (its offset).
    pub fn position(&self) -> Result<usize> {
        let l = self
            .cache
            .layers
            .first()
            .context("a cache without layers")?;
        Ok(usize::try_from(l.offset)?)
    }

    fn check_position(&self) -> Result<()> {
        let pos = self.position()?;
        ensure!(
            pos == self.prefilled.len(),
            "the cache holds {pos} tokens, {} were prefilled",
            self.prefilled.len()
        );
        Ok(())
    }
}

/// What a serving rank makes its idle memory samples with ([`RankModel::with_idle_memory`]).
struct IdleMemory {
    /// The reserved host prefix tier and its actual occupancy.
    prefix_budget: u64,
    store: Option<Flusher>,
    /// The bytes the server keeps available (`RankEnv::floor_bytes`).
    floor: u64,
}

/// leo-model's `Model` with a collective, as [`StepModel`]: prefill is `Model::prefill`, decode `Model::decode`,
/// the lookahead's decode `Model::decode_lazy` of a pick ([`LazyPick`]: the token and logprob of [`Logits::greedy`],
/// or of [`GpuLogits::sample_lazy`], as lazy GPU scalars), a cache snapshot `RankCache::clone` (it shares the arrays,
/// which a later step never changes),
/// EOS the config's `eos_token_id`. Image requests prefill with `Model::prefill_spans` (or
/// `Model::prefill_replay_spans` after a prefix hit), capturing prefix blocks as text does but without draft taps,
/// and the engine decodes them plainly. With [`DSpark`] settings text requests decode speculatively: `spec_start`
/// is [`Cycle::start`] from the prefilled cache, `spec_step` one [`Cycle::step`], and `spec_step_batch` one
/// [`Cycle::step_batch`] of up to [`MAX_BATCH`] requests; without, they decode plainly. With
/// capture on ([`RankModel::with_capture`]) a prefill also captures the prefix cache's blocks.
pub struct RankModel<'a> {
    pub model: &'a Model,
    pub comm: &'a dyn Collective,
    pub dspark: Option<DSpark<'a>>,
    /// Whether prefills capture prefix-cache blocks into [`RankCache::blocks`].
    pub capture: bool,
    /// The running request's prefill pacing (`StepModel::set_pace`): its prefills run under
    /// `leo_model::with_prefill_pace`.
    pub pace: Option<PrefillPace>,
    /// The context after the next prefill slice (`StepModel::set_prefill_next`): that slice runs under
    /// `leo_model::with_prefill_next`, which takes it.
    prefill_next: Option<Vec<u32>>,
    /// What the idle samples are made with; configured only for serving.
    idle_memory: Option<IdleMemory>,
    /// The steady part of the last idle sample ([`crate::steady`]), with its cache credit.
    idle_steady: u64,
    /// When this rank gives the Engram tables' cached pages back at idle.
    table_cache: TableCache,
    /// The sample taken right after such a move, for the `idle_available` that follows it.
    after_move: Option<Sample>,
    eos: [u32; 1],
    /// The request the next speculative start is for (`StepModel::set_request`): its `dspark_request` line's id.
    request: u64,
    /// The DSpark verify blocks' routed-expert trace (`serve --verify-moe-trace`), None off.
    verify_moe: Option<VerifyMoeTrace>,
}

impl<'a> RankModel<'a> {
    pub fn new(model: &'a Model, comm: &'a dyn Collective) -> Self {
        RankModel {
            model,
            comm,
            dspark: None,
            capture: false,
            pace: None,
            prefill_next: None,
            idle_memory: None,
            idle_steady: 0,
            table_cache: TableCache::default(),
            after_move: None,
            eos: [model.cfg.eos_token_id],
            request: 0,
            verify_moe: None,
        }
    }

    /// This model with prefix-cache capture on: a prefill appends the blocks of the [`PREFIX_BLOCK`] grid it completes
    /// to [`RankCache::blocks`] (from 0, after a prefix-cache hit on or off the grid, or counted from one). The same
    /// prefill: the cache and taps are those without capture.
    pub fn with_capture(mut self) -> Self {
        self.capture = true;
        self
    }

    /// This model tracing its DSpark verify blocks' routed experts to `trace` ([`crate::verify_moe`]).
    pub fn with_verify_moe(mut self, trace: VerifyMoeTrace) -> Self {
        self.verify_moe = Some(trace);
        self
    }

    /// Enables the serving memory vote; without a prefix LRU, the first two arguments should be zero/None. `floor`: the
    /// bytes the server keeps available, for the samples' steady part ([`crate::steady`]).
    pub fn with_idle_memory(
        mut self,
        prefix_budget: u64,
        store: Option<Flusher>,
        floor: u64,
    ) -> Self {
        self.idle_memory = Some(IdleMemory {
            prefix_budget,
            store,
            floor,
        });
        self
    }

    /// This model with DSpark decode; Err for a depth outside `1 ..= dspark_block_size`.
    pub fn with_dspark(mut self, d: DSpark<'a>) -> Result<Self> {
        let max = d.draft.dc.dspark_block_size;
        ensure!(
            (1..=max).contains(&d.depth),
            "DSpark depth {} outside 1..={max}",
            d.depth
        );
        self.dspark = Some(d);
        Ok(self)
    }
}

impl RankModel<'_> {
    /// The engine's handle on a started cycle, labelled with the request [`StepModel::set_request`] named. `top`: the
    /// request's top-k this rank reports ([`RankModel::spec_top`]).
    fn spec(&self, cycle: Cycle, top: usize) -> RankSpec {
        RankSpec {
            cycle: Box::new(cycle),
            rank: self.comm.rank(),
            id: self.request,
            tokens: 0,
            top,
            top_rows: Vec::new(),
            tops: Vec::new(),
        }
    }

    /// The top-k a speculative request's cycle keeps rows for: `params.top_logprobs` when it asks for alternatives
    /// (≥ 2) on the reporting rank (rank 0), else 0. Decided before the cycle starts; the cycle's tokens, picks and
    /// collectives do not depend on it.
    fn spec_top(&self, params: &SamplingParams) -> usize {
        if params.top_logprobs >= 2 && self.comm.rank() == 0 {
            usize::from(params.top_logprobs)
        } else {
            0
        }
    }

    fn has_image_router_bias(&self) -> bool {
        self.model
            .layers
            .iter()
            .all(|layer| layer.ffn.gate_bias_vl.is_some())
    }

    /// The Engram n-gram lookback in positions (`engram_max_ngram_size - 1`): the positions before a call whose
    /// image mask its first positions' hashes read.
    fn engram_depth(&self) -> usize {
        self.model
            .cfg
            .text_config
            .engram_max_ngram_size
            .saturating_sub(1)
    }

    /// The row spans of an image request's call over the positions `[lo, hi)`, as absolute [`RowSpan`]s: every
    /// part of a `layout` span inside them, cut at `lo` and `hi`. A part inside `[need, hi)` (the positions the call
    /// computes or replays) takes its rows from `rows`, an error when that span's rows are absent. A part inside
    /// `[lo, need)` (the Engram lookback before a replay, read only for its image mask) takes its rows when
    /// present, else zeros of its shape, which nothing reads. Row bytes are copied into owned MLX arrays on the
    /// inference thread.
    fn image_rows(
        layout: &[ImageSpan],
        rows: Option<&ImageSpans>,
        lo: usize,
        need: usize,
        hi: usize,
    ) -> Result<Vec<RowSpan>> {
        const { assert!(cfg!(target_endian = "little")) };
        let present: Vec<(&ImageSpan, &ProjectedRows)> =
            rows.map_or(Vec::new(), |r| r.iter().collect());
        for (s, _) in &present {
            ensure!(
                layout.contains(s),
                "image rows at {} ({} rows) are not a span of the request's layout",
                s.start,
                s.rows
            );
        }
        let mut out = Vec::new();
        for (i, span) in layout.iter().enumerate() {
            let start = span.start as usize;
            let end = span
                .end()
                .with_context(|| format!("image span {i}: its end overflows"))?
                as usize;
            let (a, b) = (start.max(lo), end.min(hi));
            if a >= b {
                continue;
            }
            let n = i32::try_from(b - a)?;
            let payload = present.iter().find(|(s, _)| *s == span).map(|(_, r)| *r);
            let rows = match payload {
                Some(p) => {
                    let bytes = &p.bytes()[(a - start) * ROW_BYTES..(b - start) * ROW_BYTES];
                    let bytes = Array::from_slice(bytes, &[n, ROW_BYTES as i32]);
                    leo_mlx::ops::view(&bytes, Dtype::BF16)?
                }
                None => {
                    ensure!(
                        b <= need,
                        "image span {i} [{start}, {end}): positions [{}, {b}) are computed here but its rows \
                         were not sent",
                        a.max(need)
                    );
                    leo_mlx::ops::zeros(&[n, ROW_WIDTH as i32], Dtype::BF16)?
                }
            };
            out.push(RowSpan { start: a, rows });
        }
        Ok(out)
    }

    /// Appends new context tokens. `image_rows` is `Some` for every call of an image request (the rows of its
    /// computed positions, [`Self::image_rows`]), which never takes draft taps; text requests pass `None`. `origin`:
    /// the hit a text prefill counts its chunks from, the same for every slice after a restore.
    fn prefill_slice(
        &mut self,
        tokens: &[u32],
        cache: &mut RankCache,
        image_rows: Option<&[RowSpan]>,
        origin: Option<usize>,
    ) -> Result<()> {
        ensure!(
            cache.replay_pending || cache.origin == origin,
            "a prefill slice counted from {origin:?} after one counted from {:?}",
            cache.origin
        );
        cache.origin = origin;
        let first = cache.position()?;
        let pace = self.pace.as_ref().map(|p| leo_model::PrefillPace {
            throttle: p.watts.to_string(),
            gap: p.gap.clone(),
        });
        let next = self.prefill_next.take();
        let out = leo_model::with_prefill_pace(pace, || {
            leo_model::with_prefill_next(next.as_deref(), || match image_rows {
                Some(rows) => self.run_prefill(tokens, cache, first, false, rows),
                None => self.run_prefill(tokens, cache, first, self.dspark.is_some(), &[]),
            })
        })?;
        self.record_prefill(tokens, cache, out)?;
        let timings = leo_model::cache::take_chunk_timings();
        if self.comm.rank() == 0 {
            let mut request_id = String::new();
            leo_obs::request::with_current(|r| request_id.clone_from(&r.request_id));
            if !request_id.is_empty() {
                for t in timings {
                    leo_obs::rows::push(leo_obs::rows::PrefillChunkRow {
                        request_id: request_id.clone(),
                        chunk: t.ctx_start / PREFIX_BLOCK as u32,
                        source: "compute".into(),
                        ctx_start: t.ctx_start,
                        rows: t.rows,
                        wall_ms: t.wall_ms,
                        interval_ms: t.interval_ms,
                        tok_s: prefill_rate(t.rows, t.wall_ms, t.interval_ms),
                        throttle: leo_obs::throttle_label(self.pace.as_ref().map(|p| p.watts)),
                        ..Default::default()
                    });
                }
            }
        }
        Ok(())
    }

    /// The model call of [`Self::prefill_slice`]: a replay after a global-only hit, a capturing prefill, one with
    /// DSpark taps, or the plain one; on the block grid, or counted from the cache's origin when it has one.
    /// `spans` replace the embedding rows of their positions (an image request's:
    /// inside the replayed and new positions, plus the Engram lookback before a replay); empty for text, where each
    /// call is exactly the text call (`Model::prefill_spans` and `Model::prefill_replay_spans` with no spans).
    fn run_prefill(
        &self,
        tokens: &[u32],
        cache: &mut RankCache,
        first: usize,
        taps: bool,
        spans: &[RowSpan],
    ) -> Result<Prefilled> {
        Ok(if cache.replay_pending {
            cache.check_position()?;
            let mut prompt = Vec::with_capacity(first + tokens.len());
            prompt.extend_from_slice(&cache.prefilled);
            prompt.extend_from_slice(tokens);
            if let Some(origin) = cache.origin {
                return self.model.prefill_replay_hit(
                    &prompt,
                    origin,
                    &mut cache.cache,
                    self.comm,
                    taps,
                    self.capture,
                );
            }
            self.model.prefill_replay_spans(
                &prompt,
                spans,
                &mut cache.cache,
                self.comm,
                taps,
                self.capture,
            )?
        } else if let Some(origin) = cache.origin {
            self.model.prefill_hit(
                tokens,
                origin,
                &mut cache.cache,
                self.comm,
                taps,
                self.capture,
            )?
        } else if spans.is_empty() {
            if self.capture && first.is_multiple_of(PREFIX_BLOCK) {
                self.model
                    .prefill_capture(tokens, &mut cache.cache, self.comm, taps)?
            } else if taps {
                Prefilled {
                    taps: self
                        .model
                        .prefill_taps(tokens, &mut cache.cache, self.comm)?,
                    blocks: Vec::new(),
                }
            } else {
                self.model.prefill(tokens, &mut cache.cache, self.comm)?;
                Prefilled::default()
            }
        } else {
            self.model.prefill_spans(
                tokens,
                spans,
                &mut cache.cache,
                self.comm,
                taps,
                self.capture && first.is_multiple_of(PREFIX_BLOCK),
            )?
        })
    }
}

impl RankModel<'_> {
    fn record_prefill(&self, tokens: &[u32], cache: &mut RankCache, out: Prefilled) -> Result<()> {
        cache.replay_pending = false;
        cache.prompt_taps.extend(out.taps);
        if !out.blocks.is_empty() {
            Arc::make_mut(&mut cache.blocks).extend(out.blocks);
        }
        cache.prefilled.extend_from_slice(tokens);
        let tap_from = i64::try_from(cache.prefilled.len())? - self.model.cfg.window() as i64;
        cache
            .prompt_taps
            .retain(|(start, t)| start + i64::from(t.shape()[1]) > tap_from);
        Ok(())
    }
}
/// A DSpark request's sampling: [`Sampling::Greedy`] for `temperature` 0, else [`Sampling::Sampled`] with its
/// temperature, top_p and the random stream of its seed (`leo_engine::sampling::rng`, as plain sampling's).
fn sampling_of(params: &SamplingParams) -> Sampling {
    if params.temperature > 0.0 {
        Sampling::Sampled {
            temperature: params.temperature,
            top_p: params.top_p,
            rng: leo_engine::sampling::rng(params.seed),
        }
    } else {
        Sampling::Greedy
    }
}

impl StepModel for RankModel<'_> {
    type Cache = RankCache;
    type Logits = GpuLogits;
    type Pick = LazyPick;
    type Spec = RankSpec;

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos
    }

    fn new_cache(&mut self) -> Result<RankCache> {
        Ok(RankCache::new(self.model.new_cache()))
    }

    fn prefill(&mut self, tokens: &[u32], cache: &mut RankCache) -> Result<()> {
        ensure!(!tokens.is_empty(), "cannot prefill an empty slice");
        self.prefill_slice(tokens, cache, None, None)
    }

    fn hit_origin(&self, cached: usize, ctx: usize, image: bool) -> Option<usize> {
        leo_model::hit_origin(cached, ctx, image)
    }

    fn prefill_hit(&mut self, tokens: &[u32], origin: usize, cache: &mut RankCache) -> Result<()> {
        self.prefill_slice(tokens, cache, None, Some(origin))
    }

    fn image_token_id(&self) -> Option<u32> {
        // DeepSeek-V4.1-Flash-1214's expanded image placeholder, not an encoder dependency.
        const IMAGE_TOKEN_ID: u32 = 129_264;
        (self.model.cfg.dim() == ROW_WIDTH
            && (IMAGE_TOKEN_ID as usize) < self.model.cfg.vocab()
            && self.has_image_router_bias())
        .then_some(IMAGE_TOKEN_ID)
    }

    /// One call of an image request: the computed positions are the call's tokens, plus the bounded replay before
    /// them after a prefix hit (`Model::prefill_replay_spans`, whose seeded Engram history also takes the image mask
    /// of the `depth` positions before the replay); a later slice continues from the cache, whose Engram history
    /// already holds the mask of the positions before it. Each call clips the layout to those positions
    /// ([`Self::image_rows`]) and captures prefix blocks as text does; it never takes draft taps (image requests
    /// decode plainly). Empty `tokens`: the replay-only call of a hit covering the whole context (nothing to do
    /// without a pending replay).
    fn prefill_image(
        &mut self,
        tokens: &[u32],
        layout: &[ImageSpan],
        rows: Option<&ImageSpans>,
        cache: &mut RankCache,
    ) -> Result<()> {
        ensure!(
            self.model.cfg.dim() == ROW_WIDTH,
            "image row width differs from decoder width"
        );
        ensure!(
            self.has_image_router_bias(),
            "image prefill requires ffn.gate.bias_vl on every layer"
        );
        if tokens.is_empty() && !cache.replay_pending {
            return Ok(());
        }
        cache.check_position()?;
        let first = cache.prefilled.len();
        let (lo, need) = if cache.replay_pending {
            let s = first.saturating_sub(self.model.cfg.window());
            (s.saturating_sub(self.engram_depth()), s)
        } else {
            (first, first)
        };
        let spans = Self::image_rows(layout, rows, lo, need, first + tokens.len())?;
        self.prefill_slice(tokens, cache, Some(&spans), None)
    }

    /// The window and the Engram depth: a span ending after `P - image_row_lookback()` is replayed after a hit at
    /// `P` or masks the replay's seeded Engram history, so it needs its rows.
    fn image_row_lookback(&self) -> usize {
        self.model.cfg.window() + self.engram_depth()
    }

    fn max_prefill_batch(&self) -> usize {
        MAX_BATCH
    }

    fn prefill_batch(&mut self, parts: &mut [leo_engine::PrefillRow<'_, RankCache>]) -> Result<()> {
        if let [part] = parts {
            return self.prefill(part.tokens, part.cache);
        }
        ensure!(
            (2..=MAX_BATCH).contains(&parts.len()),
            "a batched prefill of {} parts (2 ..= {MAX_BATCH})",
            parts.len()
        );
        ensure!(self.pace.is_none(), "batched prefill cannot be paced");
        let taps = self.dspark.is_some();
        let mut model_parts = Vec::with_capacity(parts.len());
        for part in parts.iter_mut() {
            let cache = &mut *part.cache;
            ensure!(
                (1..PREFIX_BLOCK).contains(&part.tokens.len()),
                "a batched prefill part must be a nonempty tail shorter than one chunk"
            );
            ensure!(
                !cache.replay_pending && cache.restored_prefix.is_none(),
                "batched prefill cannot follow a prefix restore"
            );
            cache.check_position()?;
            let first = cache.prefilled.len();
            ensure!(
                first.is_multiple_of(PREFIX_BLOCK),
                "batched prefill at {first}, off the chunk grid"
            );
            model_parts.push(PrefillPart {
                tokens: part.tokens,
                cache: &mut cache.cache,
                taps,
            });
        }
        let out = self.model.prefill_batch(&mut model_parts, self.comm);
        // Batched passes have no per-chunk timing rows. Do not leak any into a later solo slice.
        leo_model::cache::take_chunk_timings();
        for (part, out) in parts.iter_mut().zip(out?) {
            ensure!(out.blocks.is_empty(), "batched prefill captured a block");
            self.record_prefill(part.tokens, part.cache, out)?;
        }
        Ok(())
    }
    fn replay_only(&mut self, cache: &mut RankCache) -> Result<()> {
        if cache.replay_pending {
            self.prefill_slice(&[], cache, None, None)?;
        }
        Ok(())
    }

    fn prefix_replay_tokens(&self) -> usize {
        self.model.cfg.window()
    }

    /// The prefill chunk, [`PREFIX_BLOCK`] tokens: the engine's slices end on its grid, or so many past a hit
    /// ([`StepModel::hit_origin`]).
    fn chunk_tokens(&self) -> usize {
        PREFIX_BLOCK
    }

    /// The model cache's array bytes; captured prefix ranges keep no arrays.
    fn cache_bytes(&self, cache: &RankCache) -> u64 {
        cache.bytes()
    }

    fn decode(&mut self, token: u32, cache: &mut RankCache) -> Result<GpuLogits> {
        Ok(GpuLogits(
            self.model.decode(token, &mut cache.cache, self.comm)?.0,
        ))
    }

    fn greedy_lazy(&mut self, logits: &GpuLogits) -> Result<LazyPick> {
        logits.vocab()?;
        let pick = logits.pick_lazy(&logits.0)?;
        pick.queue()?;
        Ok(pick)
    }

    fn sample_lazy(
        &mut self,
        logits: &GpuLogits,
        temperature: f32,
        top_p: f32,
        u: f32,
    ) -> Result<LazyPick> {
        let pick = logits.sample_lazy(temperature, top_p, u)?;
        pick.queue()?;
        Ok(pick)
    }

    fn decode_pick(&mut self, pick: &LazyPick, cache: &mut RankCache) -> Result<GpuLogits> {
        Ok(GpuLogits(
            self.model
                .decode_lazy(&pick.token, &mut cache.cache, self.comm)?
                .0,
        ))
    }

    /// [`MAX_BATCH`]: `Model::decode_batch`'s rows.
    fn max_batch(&self) -> usize {
        MAX_BATCH
    }

    /// B = 1 is the single path itself (`decode_pick`, then `greedy_lazy` / `sample_lazy`). From B = 2, one
    /// `Model::decode_batch` over the rows (each a pick's lazy token), then one pick over the [B, V] logits
    /// ([`sample::pick_token_rows`]: the row argmax for a greedy row, the sampled rule at the row's uniform for a
    /// sampled one), and per row the single path's logprob ([`GpuLogits::logprob_at`] of the row's logits) and, for a
    /// sampled row, [`sample::finite`] of them; every pick is queued at once. Each row b where `tops[b] ≥ 2` also
    /// queues its [`GpuLogits::logprob_row`] with the picks ([`StepModel::top_lazy`] at B = 1) for
    /// [`LazyPick::read_top`]; the graph is otherwise the same.
    fn decode_batch(
        &mut self,
        inputs: &[&LazyPick],
        caches: &mut [&mut RankCache],
        picks: &[RowPick],
        tops: Option<&[u16]>,
        trace: TickTrace<'_>,
    ) -> Result<Vec<LazyPick>> {
        let build = trace.start();
        let b = inputs.len();
        // no tops, on the stack; a batch past MAX_BATCH is refused by the check below
        let none = [0u16; MAX_BATCH];
        let tops = tops.unwrap_or(&none[..b.min(MAX_BATCH)]);
        ensure!(
            (1..=MAX_BATCH).contains(&b)
                && caches.len() == b
                && picks.len() == b
                && tops.len() == b,
            "a batch of {b} inputs, {} caches, {} picks and {} tops (1 ..= {MAX_BATCH} of each)",
            caches.len(),
            picks.len(),
            tops.len()
        );
        if b == 1 {
            let logits = self.decode_pick(inputs[0], caches[0])?;
            build.end("serve_batch_build", 1, 0);
            let queue = trace.start();
            let mut pick = match picks[0] {
                RowPick::Greedy => self.greedy_lazy(&logits)?,
                RowPick::Sampled {
                    temperature,
                    top_p,
                    u,
                } => self.sample_lazy(&logits, temperature, top_p, u)?,
            };
            if tops[0] >= 2 {
                self.top_lazy(&logits, &mut pick, usize::from(tops[0]))?;
            }
            queue.end("serve_decode_pick_queue", 1, 0);
            return Ok(vec![pick]);
        }
        let tokens: Vec<&Array> = inputs.iter().map(|p| &p.token).collect();
        let mut cs: Vec<&mut Cache> = caches.iter_mut().map(|c| &mut c.cache).collect();
        let logits = self.model.decode_batch(&tokens, &mut cs, self.comm)?.0;
        let v = match logits.shape()[..] {
            [rows, v] if rows == b as i32 => v,
            ref s => return Err(anyhow!("batched logits of shape {s:?}, want [{b}, vocab]")),
        };
        build.end("serve_batch_build", b as u64, 0);
        let pick_build = trace.start();
        let out = batch_picks(&logits, v, picks, tops)?;
        let arrays = out
            .iter()
            .flat_map(|p| p.arrays().into_iter().chain(p.top.as_ref().map(|t| &t.0)))
            .collect::<Vec<_>>();
        pick_build.end("serve_batch_pick_build", b as u64, 0);
        let submit = trace.start();
        let queued = async_eval(&arrays);
        submit.end("serve_batch_submit", b as u64, 0);
        queued?;
        Ok(out)
    }

    fn set_pace(&mut self, pace: Option<PrefillPace>) {
        self.pace = pace;
    }

    /// Kept for the next prefill slice, which stages the Engram reads of the slice after it in its tail
    /// (`leo_model::with_prefill_next`).
    fn set_prefill_next(&mut self, next: Option<&[u32]>) {
        self.prefill_next = next.map(<[u32]>::to_vec);
    }

    fn drop_prefill_carry(&mut self) {
        self.prefill_next = None;
        self.model.drop_prefill_carry();
    }

    fn read_ahead(&mut self, line: &[Ahead]) {
        let line: Vec<_> = line.iter().map(|a| (a.id, &a.tokens[..])).collect();
        self.model.read_ahead(&line, self.comm);
    }

    /// Drains this thread's GPU and CPU streams (`leo_mlx::synchronize`): the step in flight, its collectives
    /// included.
    fn sync(&mut self) -> Result<()> {
        leo_mlx::synchronize()
    }

    /// Moves the Engram tables' cached pages to where `idle_available` counts them ([`TableCache`]).
    fn give_back_file_cache(&mut self) {
        if let Some(IdleMemory { floor, .. }) = self.idle_memory {
            let counts = self
                .table_cache
                .give_back(|from, stop| self.model.deactivate_engram_tables(from, stop));
            self.after_move = counts.map(|v| Sample::live(v, floor));
        }
    }

    fn idle_available(&mut self) -> Result<Option<u64>> {
        let Some(IdleMemory {
            prefix_budget,
            store,
            floor,
        }) = &self.idle_memory
        else {
            return Ok(None);
        };
        let sample = self
            .after_move
            .take()
            .unwrap_or_else(|| Sample::now(*floor));
        let (raw, raw_steady) = (sample.counted, sample.steady);
        let mlx_cache = leo_mlx::memory::cache() as u64;
        let stats = store.as_ref().map(|s| s.stats());
        let prefix_used = stats.as_ref().map_or(0, |s| s.memory.bytes);
        let (pending, spilled) = stats
            .as_ref()
            .map_or((0, 0), |s| (s.pending_bytes, s.spilled_bytes));
        let (effective, steady) = credited(sample, mlx_cache);
        // Measurement: the sample's parts, at info when a raw figure, the MLX cache or the effective value moved by more
        // than 0.25 GB since the last sample.
        static LAST: std::sync::Mutex<[u64; 4]> = std::sync::Mutex::new([0; 4]);
        let now = [raw, raw_steady, mlx_cache, effective];
        let last = std::mem::replace(&mut *LAST.lock().expect("idle sample state"), now);
        let moved = now
            .iter()
            .zip(last)
            .any(|(n, l)| n.abs_diff(l) > 250_000_000);
        let (mlx_active, prefix_budget) = (leo_mlx::memory::active() as u64, *prefix_budget);
        if moved {
            tracing::info!(
                raw,
                mlx_cache,
                mlx_active,
                prefix_used,
                prefix_budget,
                prefix_free = prefix_free(prefix_budget, prefix_used),
                pending,
                spilled,
                effective,
                raw_steady,
                steady,
                "idle memory sample"
            );
        } else {
            tracing::debug!(
                raw,
                mlx_cache,
                mlx_active,
                prefix_used,
                prefix_budget,
                prefix_free = prefix_free(prefix_budget, prefix_used),
                pending,
                spilled,
                effective,
                raw_steady,
                steady,
                "idle memory sample"
            );
        }
        self.idle_steady = steady;
        Ok(Some(effective))
    }

    /// The steady part of the last sample, 0 before the first one.
    fn idle_steady(&mut self) -> Result<u64> {
        Ok(self.idle_steady)
    }

    /// The MLX cache `idle_available` credits: the same capped bytes.
    fn idle_cache(&mut self) -> Result<u64> {
        Ok(match self.idle_memory {
            Some(_) => (leo_mlx::memory::cache() as u64).min(MLX_CACHE_LIMIT as u64),
            None => 0,
        })
    }

    /// The prefix tier's budget less its occupancy: what the ledger may charge per request.
    fn idle_prefix_free(&mut self) -> Result<u64> {
        Ok(match &self.idle_memory {
            Some(IdleMemory {
                prefix_budget,
                store,
                ..
            }) => {
                let used = store.as_ref().map_or(0, |s| s.stats().memory.bytes);
                prefix_free(*prefix_budget, used)
            }
            None => 0,
        })
    }

    /// Takes effect at the allocator's next allocation, which trims the cache to it; no results change.
    fn set_cache_limit(&mut self, bytes: u64) {
        leo_mlx::memory::set_cache_limit(usize::try_from(bytes).unwrap_or(usize::MAX));
    }

    fn trim_cache(&mut self, bytes: u64) {
        let started = Instant::now();
        let (before, after) = trim_mlx_cache(bytes);
        let ms = started.elapsed().as_secs_f64() * 1e3;
        tracing::info!(before, after, ms, "MLX cache trimmed");
    }

    /// The logits' [`GpuLogits::logprob_row`], queued beside the pick (rank-local: no collective) for
    /// [`LazyPick::read_top`]; the pick itself is untouched.
    fn top_lazy(&mut self, logits: &GpuLogits, pick: &mut LazyPick, k: usize) -> Result<()> {
        ensure!(k >= 2, "top logprobs of {k} alternatives");
        let row = logits.logprob_row()?;
        async_eval(&[&row])?;
        pick.top = Some((row, k));
        Ok(())
    }

    fn read_top(&mut self, pick: &LazyPick) -> Result<Vec<(u32, f32)>> {
        pick.read_top()
    }

    fn take_spec_top(&mut self, spec: &mut RankSpec) -> Vec<Vec<(u32, f32)>> {
        std::mem::take(&mut spec.tops)
    }

    fn read_pick(&mut self, pick: &LazyPick) -> Result<(u32, f32)> {
        pick.read()
    }

    /// Greedy and sampled requests alike: [`Cycle::start`] with [`Sampling::Greedy`] for
    /// `temperature` 0, else [`Sampling::Sampled`] with the request's temperature, top_p and the random stream of its
    /// seed (`leo_engine::sampling::rng`, as plain sampling's).
    fn spec_start(
        &mut self,
        input: u32,
        cache: &mut RankCache,
        params: &SamplingParams,
    ) -> Result<Option<RankSpec>> {
        let Some(d) = &self.dspark else {
            return Ok(None);
        };
        cache.check_position()?;
        let mut prompt = cache.prefilled.clone();
        prompt.push(input);
        let top = self.spec_top(params);
        let c = Cycle::start_with_top(
            self.model,
            d.draft,
            &mut cache.cache,
            &prompt,
            &cache.prompt_taps,
            d.policy(),
            &d.biases,
            sampling_of(params),
            top >= 2,
            self.comm,
        )?;
        Ok(Some(self.spec(c, top)))
    }

    /// DSpark: [`Cycle::join`] (nothing runs now: the batched call's first cycle verifies `input` as one row of the
    /// call), for greedy and sampled requests as [`StepModel::spec_start`]; a cache without prompt taps (a snapshot)
    /// starts as [`StepModel::spec_start`] does.
    fn spec_join(
        &mut self,
        input: u32,
        cache: &mut RankCache,
        params: &SamplingParams,
    ) -> Result<Option<RankSpec>> {
        let Some(d) = &self.dspark else {
            return Ok(None);
        };
        if cache.prompt_taps.is_empty() {
            return self.spec_start(input, cache, params);
        }
        cache.check_position()?;
        let mut prompt = cache.prefilled.clone();
        prompt.push(input);
        let top = self.spec_top(params);
        let mut c = Cycle::join(
            self.model,
            d.draft,
            &cache.cache,
            &prompt,
            &cache.prompt_taps,
            d.policy(),
            &d.biases,
            sampling_of(params),
        )?;
        if top >= 2 {
            c.keep_top_rows()?;
        }
        Ok(Some(self.spec(c, top)))
    }

    fn set_request(&mut self, id: u64) {
        self.request = id;
    }

    fn spec_step(
        &mut self,
        spec: &mut RankSpec,
        cache: &mut RankCache,
        max_emit: usize,
        stop: &dyn Fn(u32) -> bool,
    ) -> Result<Vec<(u32, f32)>> {
        let lim = Limits { max_emit, stop };
        let c = &mut spec.cycle;
        let d = self
            .dspark
            .as_ref()
            .context("spec_step on a model without DSpark")?;
        let traced = self.verify_moe.as_ref().filter(|t| t.arm());
        let start = traced.map(|_| (Instant::now(), c.records().len()));
        let out = c.step(self.model, d.draft, &mut cache.cache, &lim, self.comm);
        if let (Some(t), Some((t0, before))) = (traced, start) {
            let error = out.as_ref().err().map(|e| format!("{e:#}"));
            let row = (spec.id, c.records(), before, error.clone());
            t.submit(traced_call(t0, None, vec![row], error));
        }
        let out = spec.emitted(cache, out?)?;
        if spec.top >= 2 {
            read_spec_tops([&mut *spec])?;
        }
        Ok(out)
    }

    /// [`MAX_BATCH`] with [`DSpark`] settings (one batched call's verify block), else 1.
    fn max_spec_batch(&self) -> usize {
        if self.dspark.is_some() { MAX_BATCH } else { 1 }
    }

    /// One [`Cycle::step_batch`] of the rows in order, then per row what [`StepModel::spec_step`] checks: the emitted
    /// count and the cache position between cycles. Any row's error is the call's. Host wall time by phase goes to
    /// the serving timeline ([`trace_batch_times`]).
    fn spec_step_batch(
        &mut self,
        rows: &mut [SpecRow<'_, RankSpec, RankCache>],
        trace: TickTrace<'_>,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let d = self
            .dspark
            .as_ref()
            .context("spec_step_batch on a model without DSpark")?;
        let n = rows.len();
        ensure!(
            (1..=MAX_BATCH).contains(&n),
            "a batched DSpark cycle of {n} rows (1 ..= {MAX_BATCH})"
        );
        let lims: Vec<Limits<'_>> = rows
            .iter()
            .map(|r| Limits {
                max_emit: r.max_emit,
                stop: r.stop,
            })
            .collect();
        // with the verify MoE trace: each request's records before the call, to find the cycle it adds
        let before: Option<Vec<usize>> = self
            .verify_moe
            .as_ref()
            .map(|_| rows.iter().map(|r| r.spec.records().len()).collect());
        let (res, traced) = {
            let mut streams: Vec<CycleStream<'_>> = rows
                .iter_mut()
                .zip(&lims)
                .map(|(r, lim)| CycleStream {
                    cycle: &mut r.spec.cycle,
                    cache: &mut r.cache.cache,
                    lim,
                })
                .collect();
            let traced = self
                .verify_moe
                .as_ref()
                .filter(|t| t.arm())
                .map(|t| (t, Instant::now()));
            let res = Cycle::step_batch_timed(&mut streams, self.model, d.draft, self.comm);
            (res, traced)
        };
        if let (Some((t, t0)), Some(before)) = (traced, before) {
            let (outs, times) = match &res {
                Ok((outs, times)) => (Some(outs), Some(*times)),
                Err(_) => (None, None),
            };
            let error = res.as_ref().err().map(|e| format!("{e:#}"));
            let streams = rows
                .iter()
                .zip(before)
                .enumerate()
                .map(|(i, (r, before))| {
                    let e = match outs.and_then(|o| o.get(i)) {
                        Some(Err(e)) => Some(format!("{e:#}")),
                        Some(Ok(_)) => None,
                        None => error.clone(),
                    };
                    (r.spec.id, r.spec.records(), before, e)
                })
                .collect();
            t.submit(traced_call(t0, times.filter(|_| n >= 2), streams, error));
        }
        let (outs, times) = res?;
        ensure!(
            outs.len() == n,
            "a batched DSpark cycle of {n} rows returned {} outcomes",
            outs.len()
        );
        trace_batch_times(trace, n, &times);
        let emitted = rows
            .iter_mut()
            .zip(outs)
            .enumerate()
            .map(|(i, (r, out))| {
                let out =
                    out.with_context(|| format!("row {i} of a batched DSpark cycle of {n}"))?;
                r.spec.emitted(r.cache, out)
            })
            .collect::<Result<Vec<_>>>()?;
        read_batch_tops(rows)?;
        Ok(emitted)
    }
}

/// The picks of the rows of logits f32 [B, `v`], as `picks` asks (`StepModel::decode_batch`), each with its
/// log-probability row where `tops` asks for alternatives; lazy.
pub(crate) fn batch_picks(
    logits: &Array,
    v: i32,
    picks: &[RowPick],
    tops: &[u16],
) -> Result<Vec<LazyPick>> {
    let b = picks.len();
    let mut params = Vec::with_capacity(b);
    let mut us = Vec::with_capacity(b);
    for p in picks {
        let (t, top_p, u) = match *p {
            RowPick::Greedy => (0.0, 1.0, 0.0),
            RowPick::Sampled {
                temperature,
                top_p,
                u,
            } => {
                // as the single path's sample_lazy: temperature 0 would be a greedy row
                ensure!(
                    temperature > 0.0,
                    "a sampled row at temperature {temperature}"
                );
                (temperature, top_p, u)
            }
        };
        params.push((t, top_p));
        us.push(u);
    }
    let token = astype(
        &sample::pick_token_rows(logits, &params, &Array::from_slice(&us, &[b as i32]))?,
        Dtype::U32,
    )?;
    let mut out = Vec::with_capacity(b);
    for (r, (p, &k)) in picks.iter().zip(tops).enumerate() {
        let r = r as i32;
        let row = GpuLogits(reshape(
            &slice(logits, &[r, 0], &[r + 1, v], &[1, 1])?,
            &[v],
        )?);
        let token = reshape(&slice(&token, &[r], &[r + 1], &[1])?, &[])?;
        let logprob = row.logprob_at(&token)?;
        let finite = match p {
            RowPick::Greedy => None,
            RowPick::Sampled { .. } => Some(sample::finite(&row.0)?),
        };
        let top = match k {
            0 | 1 => None,
            k => Some((row.logprob_row()?, usize::from(k))),
        };
        out.push(LazyPick {
            token,
            logprob,
            finite,
            top,
        });
    }
    Ok(out)
}

/// Every kind of pick of a plain step's logits, f32 [vocab] or [B, vocab], queued: what the load step takes the picks'
/// pipelines from ([`build_pipelines`]).
fn served_picks(logits: &Array) -> Result<()> {
    let sampled = RowPick::Sampled {
        temperature: 1.0,
        top_p: 0.95,
        u: 0.5,
    };
    let [b, v] = logits.shape()[..] else {
        let logits = GpuLogits(logits.clone());
        logits.pick_lazy(&logits.0)?.queue()?;
        logits.sample_lazy(1.0, 0.95, 0.5)?.queue()?;
        return async_eval(&[&logits.logprob_row()?]);
    };
    // all sampled, and with greedy rows between them
    for greedy in [usize::MAX, 2] {
        let picks: Vec<RowPick> = (1..=b as usize)
            .map(|r| match r % greedy {
                0 => RowPick::Greedy,
                _ => sampled,
            })
            .collect();
        for pick in batch_picks(logits, v, &picks, &vec![2; picks.len()])? {
            pick.queue()?;
            async_eval(&pick.top.iter().map(|(row, _)| row).collect::<Vec<_>>())?;
        }
    }
    Ok(())
}
/// The logits of one step, f32 `[vocab]`, replicated (bit-identical on every rank); kept on the GPU.
pub struct GpuLogits(pub Array);

impl GpuLogits {
    /// `logits[token] − logsumexp(logits)`, lazy: a scalar f32 (teacher forcing keeps it and evaluates later).
    pub fn logprob_of(&self, token: u32) -> Result<Array> {
        self.logprob_at(&Array::from_slice(&[token], &[]))
    }

    /// Bench rule: the greedy token with EOS's logit lowered by [`EOS_BIAS`] (EOS is never chosen), and its
    /// unbiased logprob, lazy.
    pub fn greedy_eos_biased_lazy(&self, eos: u32) -> Result<LazyPick> {
        let x = &self.0;
        let e = i32::try_from(eos)?;
        let n = self.vocab()?;
        ensure!(e < n, "eos {eos} outside the vocab of {n}");
        let at = slice(x, &[e], &[e + 1], &[1])?;
        let low = subtract(&at, &Array::from_slice(&[-EOS_BIAS], &[1]))?;
        let biased = slice_update(x, &low, &[e], &[e + 1], &[1])?;
        self.pick_lazy(&biased)
    }

    /// The sampled pick at uniform `u` (`leo_engine::sampling::sample_at`'s rule; `temperature > 0`, `top_p` in
    /// (0, 1]), lazy: the token of [`sample::pick_token`] (in the vocabulary whatever the logits), its logprob, and
    /// [`sample::finite`] of the logits, which [`LazyPick::read`] checks.
    pub fn sample_lazy(&self, temperature: f32, top_p: f32, u: f32) -> Result<LazyPick> {
        self.vocab()?;
        let u = Array::from_slice(&[u], &[]);
        let token = astype(
            &sample::pick_token(&self.0, temperature, top_p, &u)?,
            Dtype::U32,
        )?;
        let logprob = self.logprob_at(&token)?;
        Ok(LazyPick {
            token,
            logprob,
            finite: Some(sample::finite(&self.0)?),
            top: None,
        })
    }

    fn vocab(&self) -> Result<i32> {
        match self.0.shape()[..] {
            [n] => Ok(n),
            ref s => Err(anyhow!("logits of shape {s:?}, want [vocab]")),
        }
    }

    /// The logprob of the token at `index` (a u32 scalar array), lazy.
    fn logprob_at(&self, index: &Array) -> Result<Array> {
        let x = &self.0;
        subtract(&take(x, index, 0)?, &logsumexp(x, 0, false)?)
    }

    /// The log-probability row `logits − logsumexp(logits)` f32 [vocab], lazy: entry i is bit for bit
    /// [`GpuLogits::logprob_of`]`(i)` (the same f32 subtraction of the same logsumexp), the picks' logprobs among them.
    pub fn logprob_row(&self) -> Result<Array> {
        self.vocab()?;
        let x = &self.0;
        subtract(x, &logsumexp(x, 0, false)?)
    }

    /// The first index of the maximum of `scores` and the unbiased logprob there, lazy.
    fn pick_lazy(&self, scores: &Array) -> Result<LazyPick> {
        let token = argmax(scores, 0, false)?;
        let logprob = self.logprob_at(&token)?;
        Ok(LazyPick {
            token,
            logprob,
            finite: None,
            top: None,
        })
    }
}

/// A pick of one step's logits, lazy: greedy ([`GpuLogits::greedy_eos_biased_lazy`], `RankModel`'s `greedy_lazy`)
/// or sampled ([`GpuLogits::sample_lazy`]).
pub struct LazyPick {
    /// The token, a u32 scalar, which [`Model::decode_lazy`] takes.
    pub token: Array,
    /// Its unbiased logprob, an f32 scalar.
    pub logprob: Array,
    /// A sampled pick's check that the logits are finite: i32 [1], 1 iff they are.
    pub finite: Option<Array>,
    /// The raw top-k request of the reporting rank ([`StepModel::top_lazy`]): the logits' log-probability row
    /// ([`GpuLogits::logprob_row`]) and k (≥ 2); None otherwise. Not part of the pick: [`LazyPick::read`] leaves it.
    top: Option<(Array, usize)>,
}

impl LazyPick {
    /// What [`LazyPick::queue`] evaluates.
    pub(crate) fn arrays(&self) -> Vec<&Array> {
        [&self.token, &self.logprob]
            .into_iter()
            .chain(self.finite.as_ref())
            .collect()
    }

    /// Queues the pick for evaluation; nothing waits for it.
    pub fn queue(&self) -> Result<()> {
        async_eval(&self.arrays())
    }

    /// Evaluates the pick and reads its token and logprob; Err for a sampled pick of non-finite logits.
    pub fn read(&self) -> Result<(u32, f32)> {
        eval(&self.arrays())?;
        if let Some(f) = &self.finite {
            ensure!(f.to_vec::<i32>()?[0] == 1, "non-finite logits");
        }
        Ok((
            self.token.to_vec::<u32>()?[0],
            self.logprob.to_vec::<f32>()?[0],
        ))
    }

    /// The top `k` alternatives of [`StepModel::top_lazy`]'s row, read on the host ([`select_top`]: logprob
    /// descending, ties by id); empty without one.
    pub fn read_top(&self) -> Result<Vec<(u32, f32)>> {
        let Some((row, k)) = &self.top else {
            return Ok(Vec::new());
        };
        Ok(select_top(&row.to_vec::<f32>()?, *k))
    }
}

/// How [`lookahead`] picks each step's token.
pub enum PickRule {
    /// The greedy token; with `eos_bias` the bench rule ([`GpuLogits::greedy_eos_biased_lazy`]: EOS lowered by
    /// [`EOS_BIAS`]), without it the plain argmax.
    Greedy { eos_bias: Option<u32> },
    /// Sampled at `temperature` and `top_p` ([`GpuLogits::sample_lazy`]) at the uniforms of `seed`'s stream
    /// (`leo_engine::sampling::uniform` of `leo_engine::sampling::rng(seed)`), one per step, in order: the engine's
    /// plain sampled decode.
    Sampled {
        temperature: f32,
        top_p: f32,
        seed: u64,
    },
}

/// [`lookahead`] with [`PickRule::Greedy`].
#[allow(clippy::too_many_arguments)]
pub fn greedy_lookahead(
    model: &Model,
    comm: &dyn Collective,
    cache: &mut Cache,
    first: u32,
    steps: usize,
    eos_bias: Option<u32>,
    on_token: impl FnMut(u32, f32) -> bool,
) -> Result<()> {
    let rule = PickRule::Greedy { eos_bias };
    lookahead(model, comm, cache, first, steps, rule, on_token)
}

/// Plain decoding with the one-step lookahead: each step's token stays a lazy GPU scalar that the next step's
/// embedding and Engram hash read ([`Model::decode_lazy`]), so the host builds and queues step k + 1 before it reads
/// token k back, and the GPU never waits for the host between steps. The tokens are picked by `rule`; the logprob is
/// the unbiased one. Decodes up to `steps` tokens from `first` into `cache`; `on_token(token, logprob)` runs for
/// each in order, as soon as it is on the host, and returning false ends the decode there (the step after it was
/// already queued: the cache then holds one step more). The tokens and cache are the ones a step-by-step loop gives.
/// A sampled pick of non-finite logits is an error.
pub fn lookahead(
    model: &Model,
    comm: &dyn Collective,
    cache: &mut Cache,
    first: u32,
    steps: usize,
    rule: PickRule,
    mut on_token: impl FnMut(u32, f32) -> bool,
) -> Result<()> {
    ensure!(
        (first as usize) < model.cfg.vocab(),
        "token {first} outside the vocabulary"
    );
    let mut rng = match rule {
        PickRule::Sampled { seed, .. } => Some(leo_engine::sampling::rng(seed)),
        PickRule::Greedy { .. } => None,
    };
    let mut input = Array::from_slice(&[first], &[1]);
    let mut pending: Option<LazyPick> = None;
    for _ in 0..steps {
        let logits = GpuLogits(model.decode_lazy(&input, cache, comm)?.0);
        let pick = match (&rule, &mut rng) {
            (
                PickRule::Greedy {
                    eos_bias: Some(eos),
                },
                _,
            ) => logits.greedy_eos_biased_lazy(*eos)?,
            (
                PickRule::Sampled {
                    temperature, top_p, ..
                },
                Some(rng),
            ) => logits.sample_lazy(*temperature, *top_p, leo_engine::sampling::uniform(rng))?,
            _ => logits.pick_lazy(&logits.0)?,
        };
        pick.queue()?;
        input = pick.token.clone();
        if let Some(prev) = pending.replace(pick) {
            let (t, l) = prev.read()?;
            if !on_token(t, l) {
                return comm.check();
            }
        }
    }
    if let Some(last) = pending {
        let (t, l) = last.read()?;
        on_token(t, l);
    }
    comm.check()
}

/// A speculative decode ([`spec_generate`]).
pub struct SpecRun {
    pub tokens: Vec<u32>,
    /// The tokens' logprobs (the cycle's biases applied).
    pub logprobs: Vec<f32>,
    /// When each token was on the host: a cycle's tokens share one stamp (bursts).
    pub stamps: Vec<Instant>,
    /// Each verify cycle's record and the stamp of its end. The activation step has none.
    pub cycles: Vec<(CycleRecord, Instant)>,
}

/// Speculative decode of up to `count` tokens on a [`RankModel`] with [`DSpark`] settings, as the
/// engine's speculative path runs a request with `params` ([`StepModel::spec_start`] from `last`, the prompt's last
/// token, with `cache` holding the rest, then [`StepModel::spec_step`] with the tokens left as `max_emit`): greedy, or
/// sampled for `temperature > 0` (only `temperature`, `top_p` and `seed` of `params` are read; [`decode_params`]);
/// ends after `count` tokens or the first `stop` token (included).
pub fn spec_generate(
    model: &mut RankModel<'_>,
    cache: &mut RankCache,
    last: u32,
    count: usize,
    stop: &dyn Fn(u32) -> bool,
    params: &SamplingParams,
) -> Result<SpecRun> {
    ensure!(count >= 1, "a decode of no tokens");
    let mut spec = model
        .spec_start(last, cache, params)?
        .context("a speculative decode on a model without the DSpark draft")?;
    let mut run = SpecRun {
        tokens: Vec::with_capacity(count),
        logprobs: Vec::with_capacity(count),
        stamps: Vec::with_capacity(count),
        cycles: Vec::new(),
    };
    let mut ends = Vec::new();
    while run.tokens.len() < count {
        let before = spec.cycles();
        let out = model.spec_step(&mut spec, cache, count - run.tokens.len(), stop)?;
        let now = Instant::now();
        if spec.cycles() > before {
            ends.push(now);
        }
        let stopped = out.last().is_some_and(|&(t, _)| stop(t));
        for (t, l) in out {
            run.tokens.push(t);
            run.logprobs.push(l);
            run.stamps.push(now);
        }
        if stopped {
            break;
        }
    }
    model.comm.check()?;
    let records = spec.records().to_vec();
    ensure!(
        records.len() == ends.len(),
        "{} cycle records for {} verify steps",
        records.len(),
        ends.len()
    );
    run.cycles = records.into_iter().zip(ends).collect();
    Ok(run)
}

/// A request's sampling parameters for a decode the caller bounds itself ([`spec_generate`], bench): greedy for
/// `temperature` 0, else sampled with `temperature`, `top_p` and the random stream of `seed`; no `max_tokens`,
/// stop ids or EOS rule of its own.
pub fn decode_params(temperature: f32, top_p: f32, seed: u64) -> SamplingParams {
    SamplingParams {
        temperature,
        top_p,
        seed,
        max_tokens: u32::MAX,
        stop_token_ids: Vec::new(),
        logprobs: true,
        top_logprobs: 0,
        ignore_eos: true,
    }
}

impl Logits for GpuLogits {
    fn greedy(&self) -> Result<(u32, f32)> {
        self.vocab()?;
        self.pick_lazy(&self.0)?.read()
    }
}

fn prefill_rate(rows: u32, wall_ms: f64, interval_ms: Option<f64>) -> f64 {
    let ms = interval_ms.unwrap_or(wall_ms);
    if ms > 0.0 {
        f64::from(rows) * 1000.0 / ms
    } else {
        0.0
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// A load stops when the other rank drafts from other tables, or from none, on both ranks.
    #[test]
    fn a_load_fails_on_different_shortlists() {
        /// One of two ranks; the other sends its digest.
        struct Pair(Identity, [u8; 32]);
        impl Collective for Pair {
            fn rank(&self) -> usize {
                self.0.rank()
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
            fn all_gather(&self, x: &Array) -> Result<Array> {
                let words: Vec<i32> = self
                    .1
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| i32::from_le_bytes(*w))
                    .collect();
                let peer = Array::from_slice(&words, &[1, 8]);
                match self.rank() {
                    0 => leo_mlx::ops::concatenate(&[x, &peer], 0),
                    _ => leo_mlx::ops::concatenate(&[&peer, x], 0),
                }
            }
            fn window(&self) -> leo_tp::WindowCtx {
                unreachable!("no window")
            }
            fn check(&self) -> Result<()> {
                Ok(())
            }
        }
        let _g = leo_mlx::test::gpu_lock();
        let own: [u8; 32] = std::array::from_fn(|i| i as u8 + 1);
        let mut other = own;
        other[31] ^= 1;
        for rank in [0, 1] {
            let load = |own, peer| agree_on_shortlist(&Pair(Identity::new(rank, 2), peer), own);
            load(own, own).unwrap();
            load([0; 32], [0; 32]).unwrap();
            for (mine, peer) in [(own, other), (own, [0; 32]), ([0; 32], own)] {
                let e = format!("{:#}", load(mine, peer).unwrap_err());
                assert!(e.contains("draft shortlists differ"), "{e}");
            }
        }
    }

    /// What a text slice counted from a hit is refused on: a cold cache, a hit too shallow for the model, a cache whose
    /// slices count from another hit or from the grid, and a grid slice after one from a hit.
    #[test]
    fn prefill_hit_refuses_another_cache() {
        let _g = leo_mlx::test::gpu_lock();
        let m = leo_model::fixtures::Weights::reduced().unwrap().model(1);
        let (m, comm) = (m.unwrap(), leo_tp::Identity::new(1, 2));
        let mut model = RankModel::new(&m, &comm);
        let hit = 640;
        let tokens = leo_model::fixtures::token_ids(hit + PREFIX_BLOCK, 5, m.cfg.vocab());
        let (prefix, new) = tokens.split_at(hit);
        let bytes = vec![7; leo_model::BlockState::byte_len(&m.cfg, 0, hit).unwrap()];
        let block = leo_model::BlockState::from_bytes(&m.cfg, 0, hit, &bytes).unwrap();
        let restored = Cache::from_blocks(&m.cfg, &[block]).unwrap();
        let restored = RankCache::prefix_hit(restored, prefix, StateId::default()).unwrap();
        let mut refused = |cache: &RankCache, origin: Option<usize>, want: &str| {
            let mut c = cache.clone();
            let got = match origin {
                Some(origin) => model.prefill_hit(new, origin, &mut c),
                None => model.prefill(new, &mut c),
            };
            let e = format!("{:#}", got.unwrap_err());
            assert!(e.contains(want), "{origin:?}: {e}");
            assert_eq!(c.position().unwrap(), cache.position().unwrap());
        };
        refused(
            &RankCache::new(m.new_cache()),
            Some(0),
            "counted from Some(0)",
        );
        refused(&restored, Some(hit), "a hit at 640, under the 65536");
        let mut running = restored.clone();
        (running.replay_pending, running.origin) = (false, Some(hit));
        refused(&running, Some(hit + 128), "counted from Some(768)");
        refused(&running, None, "counted from None");
        running.origin = None;
        refused(&running, Some(hit), "counted from Some(640)");
    }
    /// A traced step's slots: a request that gained a record verified its cycle (the old count its ordinal), one
    /// with no record, error or block was an activation, an error is the slot's; the capture is disarmed.
    #[test]
    fn traced_call_joins_records() {
        std::thread::spawn(|| {
            let rec = |rows| CycleRecord {
                rows,
                depth: 5,
                accepted: 1,
                accepted_in_graph: 1,
                prepared: false,
                adopted: false,
                exact: true,
                copy: false,
                ms: 1.0,
                conf: vec![],
                head: vec![],
                survival: false,
                call_rows: rows,
                call_streams: 1,
                others: 0,
                call_draft_rows: 5,
            };
            let (two, none) = ([rec(3), rec(4)], []);
            leo_model::verify_traffic::set_verify_traffic(true);
            let c = traced_call(
                Instant::now(),
                None,
                vec![
                    (11, &two[..], 1, None),
                    (12, &two[..], 2, None),
                    (13, &none[..], 0, Some("refused".into())),
                ],
                None,
            );
            assert_eq!((c.streams, c.activations), (3, 1));
            assert_eq!(c.outcomes[0].cycle, Some(1));
            assert_eq!(c.outcomes[0].record.as_ref().map(|r| r.rows), Some(4));
            assert_eq!((c.outcomes[1].cycle, c.outcomes[1].id), (None, 12));
            assert_eq!(c.outcomes[2].error.as_deref(), Some("refused"));
            // disarmed: a later take is empty and the capture is off
            assert_eq!(
                leo_model::verify_traffic::take_verify_traffic(),
                Default::default()
            );
        })
        .join()
        .unwrap();
    }

    #[test]
    fn default_serve_mode_matches_cli_schema() {
        assert_eq!(
            DEFAULT_SERVE_MODE.to_string(),
            "d5",
            "leoctl obs::DEFAULT_DECODE and docs/ops.md §11 name it"
        );
    }

    #[test]
    fn pipelined_rate_uses_completion_interval() {
        assert_eq!(prefill_rate(4096, 2000.0, Some(1000.0)), 4096.0);
        assert_eq!(prefill_rate(4096, 2000.0, None), 2048.0);
        assert_eq!(prefill_rate(4096, 2000.0, Some(0.0)), 0.0);
    }

    #[test]
    fn engine_and_model_uniforms_agree() {
        let (mut a, mut b) = (leo_engine::sampling::rng(77), leo_engine::sampling::rng(77));
        for _ in 0..10_000 {
            let (x, y) = (
                leo_engine::sampling::uniform(&mut a),
                sample::uniform(&mut b),
            );
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    /// The serving ledger at `available` bytes with `cache` credited (what rank 0 builds in `serve.rs`).
    /// A prefix block's bytes in a rank's memory tier: 36.1 MB held 40,631 prompt tokens (9 blocks and a tail), a
    /// full block 3.65 MB (2026-12-14); [`prefix_block_bytes_come_from_the_model_layout`] derives it.
    const TIER_BLOCK: u64 = 3_650_000;

    /// The memory floor of the ledgers here: the one the measurements and refusals were taken under.
    const FLOOR_BYTES: u64 = 24_000_000_000;

    fn serving_ledger(
        available: u64,
        cache: u64,
        prefix_free: u64,
        calibrated: bool,
    ) -> leo_engine::Ledger {
        serving_ledger_ssd(available, cache, prefix_free, 0, calibrated)
    }

    /// [`serving_ledger`] with an SSD tier whose writer may hold `spill` bytes of evicted blocks.
    fn serving_ledger_ssd(
        available: u64,
        cache: u64,
        prefix_free: u64,
        spill: u64,
        calibrated: bool,
    ) -> leo_engine::Ledger {
        leo_engine::Ledger {
            guard: leo_engine::MemoryGuard {
                available,
                steady: 0,
                floor: FLOOR_BYTES,
                fixed: crate::serve::PREFILL_FIXED_BYTES,
                per_token: crate::serve::PREFILL_BYTES_PER_TOKEN,
                calibration: calibrated.then(|| crate::serve::calibration(TIER_BLOCK, spill)),
                cache,
                prefix_free,
            },
            kv_per_token: crate::serve::KV_BYTES_PER_TOKEN,
            context_tokens: 1_048_576,
        }
    }

    #[test]
    fn the_calibration_never_charges_less_than_a_measured_prefill_took() {
        const GB: f64 = 1e9;
        let ladder = crate::serve::CACHE_LADDER;
        assert_eq!(ladder[0], MLX_CACHE_LIMIT as u64);
        assert!(ladder.windows(2).all(|w| w[0] > w[1]));
        let growth = crate::serve::PREFILL_GROWTH;
        for (a, b) in growth.iter().zip(&growth[1..]) {
            assert!(a.0 < b.0, "steps ascend in rows");
            assert!(
                (0..leo_engine::LADDER).all(|i| a.1[i] <= b.1[i]),
                "growth never falls with rows"
            );
        }
        for step in growth {
            assert!(
                step.1.windows(2).all(|w| w[0] <= w[1]),
                "growth never falls with a lower limit"
            );
        }
        // 2026-12-14, both ranks (docs/ops.md section 8): (limit GB, cache before GB, uncached rows, prompt, the
        // largest drop of the raw available figure over both ranks, GB). The one measurement left out is the first
        // 128K prefill on rank 1 at the 20 GB limit, whose 35.0 GB drop included 10.6 GB of Engram file cache.
        let measured: [(usize, f64, usize, usize, f64); 20] = [
            (0, 0.16, 40_632, 40_632, 21.9),
            (0, 20.1, 40_632, 40_632, 1.8),
            (0, 20.1, 696, 41_144, 0.4),
            (0, 20.1, 2_048, 2_048, 2.1),
            (0, 20.1, 40_632, 42_680, 3.9),
            (0, 0.16, 2_048, 2_048, 5.6),
            (0, 20.1, 131_072, 131_072, 3.7),
            (0, 5.07, 131_072, 131_072, 19.1),
            (0, 0.16, 16_384, 16_384, 17.6),
            (1, 0.16, 40_632, 40_632, 16.4),
            (1, 0.16, 696, 41_144, 12.9),
            (1, 11.8, 131_072, 131_072, 4.6),
            (2, 0.16, 40_632, 40_632, 12.9),
            (2, 8.0, 696, 41_144, 0.4),
            (2, 8.0, 131_072, 131_072, 4.4),
            (3, 0.16, 40_632, 40_632, 9.9),
            (3, 4.0, 696, 41_144, 0.3),
            (3, 4.1, 131_072, 131_072, 5.8),
            (1, 12.0, 696, 41_144, 0.3),
            (3, 4.0, 40_632, 40_632, 5.8),
        ];
        let l = serving_ledger(0, 0, 0, true);
        for (i, cache, rows, prompt, drop) in measured {
            let limit = ladder[i] as f64 / GB;
            let charge = (l.fixed_at(i, rows).unwrap()
                + l.transient_at(i, rows)
                + l.reservation(prompt, 0)) as f64
                / GB
                - cache.min(limit);
            assert!(
                charge >= drop,
                "limit {limit} cache {cache} rows {rows}: charged {charge:.2} GB, measured {drop} GB"
            );
        }
    }

    /// The replay window of a prefix hit.
    const WINDOW: usize = 128;

    /// One deep hit on one Mac, at ladder limit `limit`: the MLX cache held before it, and `drop`, the most that fell until its
    /// blocks were inserted, GB: of the free memory and the whole file cache together, with what other processes gave back
    /// meanwhile added.
    struct DeepCell {
        limit: usize,
        rank: usize,
        cache: f64,
        prompt: usize,
        cached: usize,
        max_tokens: u32,
        drop: f64,
    }

    /// The measurements `DEEP_GROWTH`'s entries to `DEEP_END` rest on (2026-12-24), both ranks of every request (docs/ops.md
    /// section 8). [`FAR_CELLS`] has the others'.
    const DEEP_CELLS: &[DeepCell] = &[
        // 704 rows: 262,016 + 576, and 265,728 + 512 to the measured end.
        DeepCell {
            limit: 3,
            rank: 0,
            cache: 4.033,
            prompt: 262_593,
            cached: 262_016,
            max_tokens: 16,
            drop: 1.4354,
        },
        DeepCell {
            limit: 3,
            rank: 1,
            cache: 4.0343,
            prompt: 262_593,
            cached: 262_016,
            max_tokens: 16,
            drop: 1.8282,
        },
        DeepCell {
            limit: 3,
            rank: 0,
            cache: 4.0357,
            prompt: 266_241,
            cached: 265_728,
            max_tokens: 16,
            drop: 1.3439,
        },
        DeepCell {
            limit: 3,
            rank: 1,
            cache: 4.0009,
            prompt: 266_241,
            cached: 265_728,
            max_tokens: 16,
            drop: 1.1698,
        },
        // 2,176 rows: 262,016 + 2,036, and 264,192 + 2,048 to the end.
        DeepCell {
            limit: 3,
            rank: 0,
            cache: 4.0371,
            prompt: 264_053,
            cached: 262_016,
            max_tokens: 16,
            drop: 2.3796,
        },
        DeepCell {
            limit: 3,
            rank: 1,
            cache: 4.0234,
            prompt: 264_053,
            cached: 262_016,
            max_tokens: 16,
            drop: 2.4144,
        },
        DeepCell {
            limit: 3,
            rank: 0,
            cache: 4.014,
            prompt: 266_241,
            cached: 264_192,
            max_tokens: 16,
            drop: 1.3515,
        },
        DeepCell {
            limit: 3,
            rank: 1,
            cache: 4.0142,
            prompt: 266_241,
            cached: 264_192,
            max_tokens: 16,
            drop: 1.3459,
        },
        // 16,512 rows: two hits at once at 161,280 + 8,153 and + 8,133 with a third queued at 129,024 + 8,187 (the whole
        // group's fall, given here as the first's), and 249,984 + 16,256 to the end.
        DeepCell {
            limit: 3,
            rank: 0,
            cache: 4.0501,
            prompt: 169_434,
            cached: 161_280,
            max_tokens: 257,
            drop: 5.0842,
        },
        DeepCell {
            limit: 3,
            rank: 1,
            cache: 4.0045,
            prompt: 169_434,
            cached: 161_280,
            max_tokens: 257,
            drop: 5.173,
        },
        DeepCell {
            limit: 3,
            rank: 0,
            cache: 4.0001,
            prompt: 266_241,
            cached: 249_984,
            max_tokens: 16,
            drop: 4.7145,
        },
        DeepCell {
            limit: 3,
            rank: 1,
            cache: 4.0178,
            prompt: 266_241,
            cached: 249_984,
            max_tokens: 16,
            drop: 4.5974,
        },
    ];

    /// What the serving calibration charges, with the layout's block size and the SSD tier's spill allowance; all of `available`
    /// is steady.
    fn production(available: u64, cache: u64, prefix_free: u64) -> leo_engine::Ledger {
        let cfg = leo_model::Config::from_dir(&leo_paths::model_meta()).unwrap();
        let block = leo_model::BlockState::byte_len(&cfg, 0, PREFIX_BLOCK).unwrap() as u64;
        let mut l = serving_ledger(available, cache, prefix_free, false);
        let spill = crate::prefix::StoreConfig::SPILL;
        l.guard.calibration = Some(crate::serve::calibration(block, spill));
        l.guard.steady = available;
        l
    }

    /// Over a grid of samples and requests: what fits is decided as without patience, at the same level. The rest waits,
    /// or is refused when its time is up or when it would not fit in all the memory there is either. Where a trim is chosen
    /// the request fits at the trimmed limit once the pages are back, and while they are missing nothing has changed.
    #[allow(clippy::print_stdout)] // the counts
    fn waiting_changes_no_decision(floor_gb: u64) {
        use leo_engine::{GaveUp, Patience, Verdict};
        const GB: u64 = 1_000_000_000;
        let ladder = crate::serve::CACHE_LADDER;
        let calibrated = production(0, 0, 0);
        let plain = serving_ledger(0, 0, 0, false);
        let wait = Duration::from_secs(60);
        let (mut fits, mut waits, mut trims) = (0u64, 0u64, [0u64; 4]);
        // Refused at once: longer than the context, too large for the memory.
        let (mut too_long, mut too_large) = (0u64, 0u64);
        let mut check = |l: &leo_engine::Ledger, most, prompt: usize, cached: usize, max_tokens| {
            let p = l.prefill(prompt, max_tokens, cached, WINDOW, false);
            let today = l.choose(prompt, max_tokens, cached, WINDOW);
            let judge =
                |wait, waited| l.judge(prompt, max_tokens, p, Patience { wait, most }, waited);
            let late = [judge(wait, wait), judge(wait, wait * 2)];
            let (at_once, first) = (judge(Duration::ZERO, wait), judge(wait, Duration::ZERO));
            let almost = judge(wait, wait - Duration::from_millis(1));
            let mut best = *l;
            (best.guard.available, best.guard.steady) = (most, most);
            (best.guard.cache, best.guard.prefix_free) = (0, 0);
            let can_fit = best.choose(prompt, max_tokens, cached, WINDOW).is_ok();
            let trim = l.trim_level(prompt, max_tokens, p);
            if l.guard.calibration.is_none() || prompt > l.context_tokens {
                assert_eq!(trim, None);
            }
            let refusal = match today {
                Ok(level) => {
                    assert!(can_fit);
                    for v in late.iter().chain([&at_once, &first, &almost]) {
                        assert_eq!(*v, Verdict::Fits(level));
                    }
                    fits += 1;
                    return;
                }
                Err(refusal) => refusal,
            };
            assert_eq!(at_once, Verdict::Refuse(refusal.clone()));
            let gave_up = |why| {
                let gave_up = refusal.context.is_none().then_some(why);
                Verdict::Refuse(leo_engine::Refusal {
                    gave_up,
                    ..refusal.clone()
                })
            };
            if !can_fit || refusal.context.is_some() {
                for v in late.iter().chain([&first, &almost]) {
                    assert_eq!(*v, gave_up(GaveUp::Never));
                }
                if refusal.context.is_some() {
                    too_long += 1;
                } else {
                    too_large += 1;
                }
                return;
            }
            waits += 1;
            assert_eq!(first, Verdict::Wait(refusal.clone()));
            assert_eq!(almost, first);
            assert_eq!(late, [60, 120].map(|s| gave_up(GaveUp::After(s))));

            let trimmed = |i: usize, back: bool| {
                let mut t = *l;
                t.guard.cache = ladder[i];
                if !back {
                    let away = l.guard.cache - ladder[i];
                    t.guard.available -= away;
                    t.guard.steady = t.guard.steady.saturating_sub(away);
                }
                t.choose(prompt, max_tokens, cached, WINDOW)
            };
            let below = (0..l.guard.levels()).filter(|&i| ladder[i] < l.guard.cache);
            match trim {
                Some(i) => {
                    assert!(ladder[i] < l.guard.cache);
                    assert_eq!(trimmed(i, true), Ok(i));
                    assert!(trimmed(i, false).is_err());
                    trims[i] += 1;
                }
                None => {
                    // Not at another level either.
                    for i in below {
                        assert!(trimmed(i, true).is_err());
                    }
                }
            }
        };
        for (base, available, cache) in [&calibrated, &plain].into_iter().flat_map(|base| {
            let caches = [0, 4 * GB, 11 * GB, 12 * GB, 20 * GB];
            (10..=130).step_by(6).flat_map(move |gb| {
                let caches = caches.into_iter().filter(move |&c| c <= gb * GB);
                caches.map(move |c| (base, gb * GB, c))
            })
        }) {
            for (steady, tier) in [0, cache.max(available / 2), available]
                .into_iter()
                .flat_map(|s| [(s, 0), (s, 4 << 30)])
            {
                let mut l = *base;
                (l.guard.available, l.guard.steady) = (available, steady);
                (l.guard.cache, l.guard.prefix_free) = (cache, tier);
                l.guard.floor = floor_gb * GB + 480_000_000;
                for prompt in [
                    1usize, 700, 2_048, 28_496, 107_778, 131_072, 131_073, 137_217, 266_241,
                    1_048_576, 1_048_577,
                ] {
                    let end = prompt - 1;
                    for cached in [0, end / 2, end.saturating_sub(4_000), end] {
                        for max_tokens in [0, 16, 65_536] {
                            // All the memory there is: no more than now, or far more.
                            for most in [available, 350 * GB] {
                                check(&l, most, prompt, cached / WINDOW * WINDOW, max_tokens);
                            }
                        }
                    }
                }
            }
        }
        println!(
            "{fits} fit, {waits} wait, {too_large} too large, {too_long} too long; trims by level {trims:?}"
        );
        assert!(fits > 0 && waits > 0 && too_large > 0 && too_long > 0);
        assert!(
            trims[0] == 0 && trims[1..].iter().all(|&n| n > 0),
            "{trims:?}"
        );
    }

    #[test]
    fn waiting_changes_no_decision_at_a_floor_of_8() {
        waiting_changes_no_decision(8);
    }

    #[test]
    fn waiting_changes_no_decision_at_a_floor_of_16() {
        waiting_changes_no_decision(16);
    }

    #[test]
    fn waiting_changes_no_decision_at_a_floor_of_24() {
        waiting_changes_no_decision(24);
    }

    /// A trim releases what the cache holds above the new limit at once and keeps the rest, also when the cache has a buffer of
    /// the size that the trim itself allocates.
    #[test]
    fn a_trim_releases_the_mlx_cache_down_to_the_limit() {
        use leo_mlx::{memory, ops};
        const ARRAY: usize = 64 << 20;
        let _gpu = leo_mlx::test::gpu_lock();
        let ones = ops::ones(&[1 << 24], Dtype::F32).unwrap();
        let arrays: Vec<Array> = (0..8).map(|_| ops::add(&ones, &ones).unwrap()).collect();
        eval(&arrays.iter().collect::<Vec<_>>()).unwrap();
        leo_mlx::synchronize().unwrap();
        drop(arrays);
        let small: Vec<Array> = (0..4).map(|i| Array::from_slice(&[i], &[1])).collect();
        drop(small);
        let started = Instant::now();
        while memory::cache() < 8 * ARRAY && started.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(5));
        }
        let limit = 3 * ARRAY + ARRAY / 2;
        let (before, after) = trim_mlx_cache(limit as u64);
        assert!(before >= 8 * ARRAY, "{before}");
        // The allocation of the trim itself may be in the cache again.
        assert!(after <= limit + 16_384 && after >= 2 * ARRAY, "{after}");
        assert_eq!(memory::cache(), after);
    }

    /// `l` with no deep step: only the fallback prices a request past the envelope.
    fn without_entries(mut l: leo_engine::Ledger) -> leo_engine::Ledger {
        l.guard.calibration = Some(Box::leak(Box::new(leo_engine::Calibration {
            deep: &[],
            ..*l.guard.calibration.unwrap()
        })));
        l
    }

    /// Whether the steps of `l` to its open end rest on `cells`: an entry has requests of its step at its limit on both ranks, and
    /// is at least max(1.15 g, g + 0.5 GB) for the growth `g` of each (its drop less the cache's refill); each is charged
    /// at least its drop; and the covered end is no deeper than the deepest one every such step and limit was measured at.
    fn deep_entries_hold(l: &leo_engine::Ledger, cells: &[DeepCell]) -> Result<(), String> {
        let c = l.guard.calibration.ok_or("no calibration")?;
        let gb = |bytes: u64| bytes as f64 / 1e9;
        let mut fewest = 0;
        for step in c.deep.iter().filter(|s| s.end == c.open_end) {
            for (limit, entry) in step.growth.iter().enumerate() {
                let Some(entry) = entry else { continue };
                let at = format!("{} rows at limit {limit}", step.rows);
                let own: Vec<&DeepCell> = cells
                    .iter()
                    .filter(|m| {
                        let rows = m.prompt - 1 - m.cached + WINDOW;
                        m.limit == limit && (fewest + 1..=step.rows).contains(&rows)
                    })
                    .collect();
                for rank in 0..2 {
                    let deepest = own.iter().filter(|m| m.rank == rank).map(|m| m.prompt - 1);
                    match deepest.max() {
                        None => return Err(format!("{at}: not measured on rank {rank}")),
                        Some(end) if end < step.end => {
                            return Err(format!("{at}: measured to {end} on rank {rank}"));
                        }
                        Some(_) => {}
                    }
                }
                for m in own {
                    let held = m.cache.min(gb(c.ladder[limit]));
                    let refill = gb(c.ladder[limit]) - held;
                    let growth = m.drop - refill;
                    if gb(*entry) < (1.15 * growth).max(growth + 0.5) {
                        return Err(format!("{at}: {:.1} for a growth of {growth}", gb(*entry)));
                    }
                    let request = leo_engine::Together {
                        prefills: vec![l.prefill(m.prompt, m.max_tokens, m.cached, WINDOW, false)],
                        pass_rows: None,
                        reserved: l.reservation(m.prompt, m.max_tokens),
                        inserts: l.insert_bound(m.prompt),
                        ended: 0,
                        running: 1,
                        sums: false,
                    };
                    let need = l.deep_need_at(limit, &request, false).ok_or("no price")?;
                    let need = need.total();
                    if gb(need) - held < m.drop {
                        return Err(format!(
                            "{at}: {:.2} for a drop of {}",
                            gb(need) - held,
                            m.drop
                        ));
                    }
                }
            }
            fewest = step.rows;
        }
        Ok(())
    }

    #[test]
    fn every_deep_entry_rests_on_measurements_and_covers_them() {
        use crate::serve::{CACHE_LADDER, DEEP_END, DEEP_GROWTH, PREFILL_FIXED_BYTES};
        const NONE: [Option<u64>; leo_engine::LADDER] = [None; leo_engine::LADDER];
        deep_entries_hold(&production(1, 0, 0), DEEP_CELLS).unwrap();
        let near: Vec<_> = DEEP_GROWTH.iter().filter(|s| s.end == DEEP_END).collect();
        for w in near.windows(2) {
            assert!(w[0].rows < w[1].rows);
            for (a, b) in w[0].growth.iter().zip(w[1].growth) {
                assert!(a.is_none() || b.is_none() || *a <= b, "{w:?}");
            }
        }
        // The steps are 576, 2,048 and 16,384 new rows with the replay. Without an entry the fallback prices them.
        let new: Vec<usize> = near.iter().map(|s| s.rows - WINDOW).collect();
        assert_eq!(new, [576, 2_048, 16_384]);
        for step in near {
            let (prompt, cached) = (DEEP_END + 1, DEEP_END + WINDOW - step.rows);
            let need = PREFILL_FIXED_BYTES + 22_000 * 131_073 + 160_000_000 + 2_300 * prompt as u64;
            let at = |available| {
                without_entries(production(available, CACHE_LADDER[0], 0))
                    .choose(prompt, 0, cached, WINDOW)
            };
            assert_eq!(at(FLOOR_BYTES + need).unwrap(), 0);
            assert!(at(FLOOR_BYTES + need - 1).is_err());
        }

        // The rule itself, on an entry of 5 GB for up to 704 rows at the smallest limit, measured to 200,000.
        let with = |entry, end| {
            let mut l = production(1, 0, 0);
            let mut growth = NONE;
            growth[3] = Some(entry);
            let deep = Box::leak(Box::new([leo_engine::DeepStep {
                rows: 704,
                end,
                growth,
            }]));
            l.guard.calibration = Some(Box::leak(Box::new(leo_engine::Calibration {
                deep,
                open_end: end,
                ..*l.guard.calibration.unwrap()
            })));
            l
        };
        let cell = |rank, end: usize, drop| DeepCell {
            limit: 3,
            rank,
            cache: 1.0,
            prompt: end + 1,
            cached: end - 576,
            max_tokens: 16,
            drop,
        };
        let l = with(5_000_000_000, 200_000);
        // 3 GB of the drop refilled the cache; 4.3 x 1.15 is 4.95, 4.4 x 1.15 is 5.06.
        let good = [cell(0, 200_000, 7.3), cell(1, 200_000, 7.0)];
        deep_entries_hold(&l, &good).unwrap();
        let fails = |l: &leo_engine::Ledger, cells: &[DeepCell], why: &str| {
            let e = deep_entries_hold(l, cells).unwrap_err();
            assert!(e.contains(why), "{e}");
        };
        fails(&l, &[], "not measured on rank 0");
        fails(&l, &good[..1], "not measured on rank 1");
        fails(
            &l,
            &[cell(0, 200_000, 7.4), cell(1, 200_000, 7.0)],
            "for a growth of 4.4",
        );
        fails(
            &l,
            &[cell(0, 199_999, 7.0), cell(1, 200_000, 7.0)],
            "measured to 199999 on rank 0",
        );
    }

    /// The request that was refused on 2026-12-23, on its recorded sample: 30.37 GB to use with a full 20 GB cache credited
    /// and 4.17 GB of the prefix tier free. 137,217 tokens, 129,024 of them cached, 16 to generate.
    #[test]
    fn the_refused_deep_hit_is_admitted_once_its_size_is_measured() {
        use crate::serve::CACHE_LADDER;
        let budget = 30_372_287_232;
        let l = production(FLOOR_BYTES + budget, CACHE_LADDER[0], 4_166_351_616);
        let r = without_entries(l).choose(137_217, 16, 129_024, WINDOW);
        let r = r.unwrap_err();
        assert_eq!((r.need(), r.budget), (30_461_608_616, budget));
        assert_eq!(l.choose(137_217, 16, 129_024, WINDOW).unwrap(), 3);
    }

    #[test]
    fn the_reported_refusal_is_admitted_with_the_prefix_tier_priced_per_request() {
        const GB: u64 = 1_000_000_000;
        // The rank that refused: 29.68 GB raw available, a warm 20 GB MLX cache credited, the 4 GiB prefix tier
        // holding 63 MB (so 4.232 GB of room), a 40,632-token prompt with 15,104 tokens cached.
        let (available, tier) = (49_678_000_000, 4_232_000_000);
        for (cached, max_tokens) in [(15_104, 4_096), (0, 4_096), (15_104, 65_536), (0, 65_536)] {
            // As the refusal was: the old pricing, which withheld all the tier's room, refuses.
            let old = serving_ledger(available, 20 * GB, tier, false);
            let r = old.choose(40_632, max_tokens, cached, 128).unwrap_err();
            let text = r.to_string();
            let (need, limit) = if cached == 0 {
                ("28.2", "0")
            } else {
                ("27.9", "0")
            };
            assert!(
                text.contains(&format!("about {need} GB"))
                    && text.contains(&format!("is {limit} tokens")),
                "{text}"
            );
            assert!(text.contains("25.7 GB can be used"), "{text}");
            // With the calibration it fits at the largest limit: 20 GB of cache, 4.5 GB of growth (25.6K to 40.6K
            // rows), 3 KB per token of KV, and the tier's growth: at most 10 blocks of the prompt, not 4.2 GB.
            let ledger = serving_ledger(available, 20 * GB, tier, true);
            assert_eq!(ledger.choose(40_632, max_tokens, cached, 128).unwrap(), 0);
            let kv = 3_000 * (40_632 + u64::from(max_tokens));
            let blocks = 10 * (TIER_BLOCK + TIER_BLOCK / 4);
            let need = 20 * GB + 4_500_000_000 + kv + blocks;
            let at = |available| serving_ledger(available, 20 * GB, tier, true);
            let fits = |available: u64| {
                at(available)
                    .choose(40_632, max_tokens, cached, 128)
                    .is_ok()
            };
            assert!(fits(FLOOR_BYTES + need));
            assert!(!fits(FLOOR_BYTES + need - 1));
            // The headroom above the floor after the prefill and the tier's growth, with the model's margins.
            assert!(available - FLOOR_BYTES - tier.min(blocks) - need + blocks > 0);
        }
        // The cold limit is the whole envelope here (131,072), not 0: the budget pays for the longest measured
        // prompt at the 20 GB limit (20 + 4.5 + 0.39 + 0.15 of 25.7).
        assert_eq!(
            serving_ledger(available, 20 * GB, tier, true).max_prompt(),
            131_072
        );
        // With the SSD tier on (production's default; 1 GiB of spill) an insert still grows the tier and its spill by
        // at most what it inserts, so the verdict is the same: 45.6 MB for the 10 blocks, inside the room.
        let ssd = |available| {
            serving_ledger_ssd(
                available,
                20 * GB,
                tier,
                crate::prefix::StoreConfig::SPILL,
                true,
            )
        };
        let need =
            20 * GB + 4_500_000_000 + 3_000 * (40_632 + 4_096) + 10 * (TIER_BLOCK + TIER_BLOCK / 4);
        assert_eq!(ssd(available).choose(40_632, 4_096, 0, 128).unwrap(), 0);
        assert!(
            ssd(FLOOR_BYTES + need)
                .choose(40_632, 4_096, 0, 128)
                .is_ok()
        );
        assert!(
            ssd(FLOOR_BYTES + need - 1)
                .choose(40_632, 4_096, 0, 128)
                .is_err()
        );
        // With the tier full (no room left) the SSD tier still takes the inserts into its spill: charged, where the
        // memory-only tier is not.
        let full = |spill| serving_ledger_ssd(available, 20 * GB, 0, spill, true);
        assert!(full(0).choose(40_632, 4_096, 0, 128).is_ok());
        let without = 20 * GB + 4_500_000_000 + 3_000 * (40_632 + 4_096);
        let at = |spill, avail| {
            serving_ledger_ssd(avail, 20 * GB, 0, spill, true)
                .choose(40_632, 4_096, 0, 128)
                .is_ok()
        };
        assert!(at(0, FLOOR_BYTES + without));
        assert!(!at(
            crate::prefix::StoreConfig::SPILL,
            FLOOR_BYTES + without
        ));
        assert!(at(
            crate::prefix::StoreConfig::SPILL,
            FLOOR_BYTES + without + 10 * (TIER_BLOCK + TIER_BLOCK / 4)
        ));
        // A cold MLX cache credits nothing, so with 17.5 GB to use the largest limit does not fit and the 12 GB one
        // does, where the old pricing refuses.
        let cold = serving_ledger(41_500_000_000, 0, tier, true);
        assert_eq!(cold.choose(40_632, 4_096, 0, 128).unwrap(), 1);
        assert!(
            serving_ledger(41_500_000_000, 0, tier, false)
                .check(40_632, 4_096)
                .is_err()
        );
    }

    #[test]
    fn prefix_block_bytes_come_from_the_model_layout() {
        // One full block of 4,096 tokens in a rank's memory tier, from the real model's layout; the measured tier
        // held 36.1 MB for the 9 blocks and tail of a 40,631-token context (2026-12-14).
        let cfg = leo_model::Config::from_dir(&leo_paths::model_meta()).unwrap();
        let block =
            leo_model::BlockState::byte_len(&cfg, 0, leo_model::PREFIX_BLOCK).unwrap() as u64;
        assert!(
            (TIER_BLOCK * 99 / 100..=TIER_BLOCK * 101 / 100).contains(&block),
            "{block}"
        );
        // The bound of that prompt: 10 blocks, with a quarter of margin, over the measured 36.1 MB.
        let bound = serving_ledger(0, 0, 0, true).insert_bound(40_632);
        assert!(bound >= 36_112_640 + 36_112_640 / 4, "{bound}");
    }

    /// The refused request (137,217 tokens, 129,024 of them cached) under the vision floor: its price at the smallest limit
    /// (6.0 GB, [`DEEP_GROWTH`]) fits on both recorded samples. Without a steady figure the price of the same prompt cold
    /// (6.9 GB) admits it, on the counted bytes.
    #[test]
    fn the_refused_request_is_admitted_on_the_steady_samples_of_both_macs() {
        let gb = |bytes: u64| bytes as f64 / 1e9;
        use crate::steady::tests::{BEFORE_A_DROP, REFUSED, of};
        for (sample, room) in [(REFUSED, 14.38), (BEFORE_A_DROP, 13.4425)] {
            let (counted, steady) = of(sample, FLOOR_BYTES);
            let credit = |bytes| normalized_available(bytes, MLX_CACHE_LIMIT as u64);
            let mut l = production(credit(counted), MLX_CACHE_LIMIT as u64, 4_166_351_616);
            l.guard.steady = credit(steady);
            l.guard.floor = 30_990_000_000;
            assert!(
                (gb(l.guard.steady_budget_at(3)) - room).abs() < 0.01,
                "{}",
                gb(l.guard.steady_budget_at(3))
            );
            let alone = leo_engine::Together {
                prefills: vec![l.prefill(137_217, 16, 129_024, WINDOW, false)],
                pass_rows: None,
                reserved: l.reservation(137_217, 16),
                inserts: l.insert_bound(137_217),
                ended: 0,
                running: 1,
                sums: false,
            };
            let offers = |l: &leo_engine::Ledger| -> Vec<_> {
                let offers = l.offers(Some(3), &alone).into_iter();
                let shape = |o: leo_engine::Offer| (o.steady, o.fits(), gb(o.need.total()));
                offers.map(|(_, offer)| shape(offer)).collect()
            };
            let price = |total: f64| (total * 100.0).round() / 100.0;
            let shape = |v: Vec<(bool, bool, f64)>| -> Vec<_> {
                v.into_iter().map(|(s, f, n)| (s, f, price(n))).collect()
            };
            let cold = (false, true, 11.47);
            assert_eq!(shape(offers(&l)), [(true, true, 10.57), cold]);
            let mut unknown = l;
            unknown.guard.steady = 0;
            assert_eq!(shape(offers(&unknown)), [cold]);
            if room == 14.38 {
                assert_eq!(l.choose(137_217, 16, 129_024, WINDOW).unwrap(), 3);
                assert_eq!(unknown.choose(137_217, 16, 129_024, WINDOW).unwrap(), 3);
            }
        }
    }

    #[test]
    fn idle_memory_credits_the_mlx_cache_only() {
        const GB: u64 = 1_000_000_000;
        let raw = 58 * GB;
        assert_eq!(normalized_available(raw, 0), raw);
        // A warm cache is credited up to the limit it is charged back at, and no more.
        assert_eq!(normalized_available(raw, 20 * GB), raw + 20 * GB);
        assert_eq!(normalized_available(raw, u64::MAX), raw + 20 * GB);
        assert_eq!(normalized_available(0, 20 * GB), 0);
        assert_eq!(normalized_available(u64::MAX, 20 * GB), u64::MAX);
        // Both figures of a sample get the same credit; no steady figure stays none, whatever the cache holds.
        let sample = |counted, steady| Sample { counted, steady };
        assert_eq!(
            credited(sample(raw, 40 * GB), 5 * GB),
            (raw + 5 * GB, 45 * GB)
        );
        assert_eq!(
            credited(sample(raw, 40 * GB), 30 * GB),
            (raw + 20 * GB, 60 * GB)
        );
        assert_eq!(credited(sample(raw, 0), 20 * GB), (raw + 20 * GB, 0));
        assert_eq!(credited(sample(0, 0), 20 * GB), (0, 0));
        // The tier's room is its budget less its occupancy, never negative.
        assert_eq!(prefix_free(4 << 30, 0), 4 << 30);
        assert_eq!(prefix_free(4 << 30, 3 << 30), 1 << 30);
        assert_eq!(prefix_free(0, 5), 0);
        assert_eq!(prefix_free(1 << 30, u64::MAX), 0);
        // Beyond the measured envelope the fallback pricing charges all of that room, as the old normalization
        // withheld it from `available`: 23 GB fixed, 25 KB per token and the tier's whole room, calibrated or not.
        let tier = 4 << 30;
        let prompt = 200_000;
        let need = crate::serve::PREFILL_FIXED_BYTES
            + crate::serve::PREFILL_BYTES_PER_TOKEN * prompt as u64
            + tier;
        for calibrated in [false, true] {
            let at = |available| {
                let l = serving_ledger(available, 20 * GB, tier, calibrated);
                if calibrated { without_entries(l) } else { l }
            };
            assert!(at(FLOOR_BYTES + need).check(prompt, 0).is_ok());
            assert!(at(FLOOR_BYTES + need - 1).check(prompt, 0).is_err());
        }
    }

    /// The picks of a plain step select no Metal pipeline once those of [`served_picks`] are built, whichever rows sample,
    /// at whatever parameters.
    #[test]
    fn picks_build_nothing_after_the_load() {
        use leo_mlx::test::{pipelines_new, pipelines_record};
        let _gpu = leo_mlx::test::gpu_lock();
        const V: i32 = 129_280;
        pipelines_record().unwrap();
        let list = leo_mlx::pipelines::collect(|| {
            served_picks(&leo_mlx::ops::zeros(&[V], Dtype::F32)?)?;
            for b in 2..=MAX_BATCH as i32 {
                served_picks(&leo_mlx::ops::zeros(&[b, V], Dtype::F32)?)?;
            }
            Ok(())
        })
        .unwrap();
        list.build(0).unwrap();
        pipelines_new();
        let row: Vec<f32> = (0..V).map(|i| (i * 37 % 1009) as f32 * 0.01).collect();
        let one = GpuLogits(Array::from_slice(&row, &[V]));
        one.pick_lazy(&one.0).unwrap().read().unwrap();
        one.sample_lazy(0.7, 1.0, 0.1).unwrap().read().unwrap();
        eval(&[&one.logprob_row().unwrap()]).unwrap();
        for b in 2..=MAX_BATCH {
            let logits = Array::from_slice(&row.repeat(b), &[b as i32, V]);
            let tops: Vec<u16> = (0..b as u16).collect();
            for sampled in [0, 1, b / 2, b] {
                let picks: Vec<RowPick> = (0..b)
                    .map(|r| match r < sampled {
                        true => RowPick::Sampled {
                            temperature: 0.5 + r as f32,
                            top_p: 1.0 - 0.1 * r as f32,
                            u: 0.1 * r as f32,
                        },
                        false => RowPick::Greedy,
                    })
                    .collect();
                for (p, &k) in batch_picks(&logits, V, &picks, &tops)
                    .unwrap()
                    .iter()
                    .zip(&tops)
                {
                    p.read().unwrap();
                    assert_eq!(
                        p.read_top().unwrap().len(),
                        if k < 2 { 0 } else { k as usize }
                    );
                }
            }
        }
        let new = pipelines_new();
        assert!(new.is_empty(), "{new:?}");
    }
    #[test]
    fn min_on_ranks_of_one_rank_is_its_value() {
        let _gpu = leo_mlx::test::gpu_lock();
        let comm = leo_tp::Identity::new(0, 1);
        for v in [0, 1, 24_000_000_000, u64::from(u32::MAX) + 1, u64::MAX >> 1] {
            assert_eq!(min_on_ranks(&comm, v).unwrap(), v);
        }
    }

    fn rec(depth: usize, rows: usize, accepted: usize, ms: f64, conf: Vec<f32>) -> CycleRecord {
        CycleRecord {
            rows,
            depth,
            accepted,
            accepted_in_graph: accepted,
            prepared: false,
            adopted: false,
            exact: true,
            copy: false,
            ms,
            conf,
            head: vec![],
            survival: false,
            call_rows: rows,
            call_streams: 1,
            others: 0,
            call_draft_rows: depth,
        }
    }

    #[test]
    fn dspark_request_summary_aggregates_and_formats() {
        let recs = vec![
            rec(5, 6, 4, 32.1234, vec![-0.12345, -0.5, -1.0, -2.0, -3.0]),
            rec(5, 6, 2, 30.0, vec![-0.25, -0.75, -1.25, -1.5, -2.5]),
            rec(5, 3, 1, 28.5, vec![-0.1, -0.9]),
            rec(1, 2, 0, 17.9, vec![]),
        ];
        // 2 activation tokens + (5 + 3 + 2 + 1) = 13 total tokens
        let v = dspark_request_summary(1, 7, 13, "adapt", &recs);
        assert_eq!(v["id"], 7);
        assert_eq!(v["event"], "dspark_request");
        assert_eq!(v["rank"], 1);
        assert_eq!(v["tokens"], 13);
        assert_eq!(v["cycles"], 4);
        assert_eq!(v["tau"], 2.75);
        assert_eq!(v["r_hist"], json!({"2": 1, "3": 1, "6": 2}));
        assert_eq!(v["depth_hist"], json!({"1": 1, "5": 3}));
        assert_eq!(
            v["ms_by"]["d5R6"],
            json!({"n": 2, "p50": 31.062, "mean": 31.062})
        );
        assert_eq!(
            v["ms_by"]["d5R3"],
            json!({"n": 1, "p50": 28.5, "mean": 28.5})
        );
        assert_eq!(
            v["ms_by"]["d1R2"],
            json!({"n": 1, "p50": 17.9, "mean": 17.9})
        );
        assert_eq!(
            v["trace"],
            json!([
                [5, 6, 4, 32.123, 6, 1, 0, 5],
                [5, 6, 2, 30.0, 6, 1, 0, 5],
                [5, 3, 1, 28.5, 3, 1, 0, 5],
                [1, 2, 0, 17.9, 2, 1, 0, 1],
            ])
        );
        assert_eq!(
            v["conf"],
            json!([
                [-0.1235, -0.5, -1.0, -2.0, -3.0],
                [-0.25, -0.75, -1.25, -1.5, -2.5],
                [-0.1, -0.9],
                [],
            ])
        );
    }

    #[test]
    fn dspark_request_summary_empty_records() {
        let v = dspark_request_summary(0, 0, 2, "adapt", &[]);
        assert_eq!(v["event"], "dspark_request");
        assert_eq!(v["rank"], 0);
        assert_eq!(v["tokens"], 2);
        assert_eq!(v["cycles"], 0);
        assert!(v["tau"].is_null());
        assert_eq!(v["r_hist"], json!({}));
        assert_eq!(v["depth_hist"], json!({}));
        assert_eq!(v["ms_by"], json!({}));
        assert_eq!(v["trace"], json!([]));
        assert_eq!(v["conf"], json!([]));
        assert_eq!((&v["head"], &v["rule"]), (&json!([]), &json!("adapt")));
    }

    #[test]
    fn drafts_follow_the_modes() {
        let d = |modes: &[Mode]| Drafts::for_modes(modes.iter().copied());
        assert_eq!(d(&[]), Drafts::default());
        assert_eq!(d(&[Mode::Plain]), Drafts::default());
        assert_eq!(d(&[Mode::DSpark(5)]), Drafts { dspark: true });
        assert_eq!(d(&[Mode::Plain, Mode::DSpark(5)]), Drafts { dspark: true });
    }

    #[test]
    fn modes_parse_print_and_name() {
        for m in [Mode::Plain, Mode::DSpark(1), Mode::DSpark(5)] {
            assert_eq!(m.to_string().parse::<Mode>().unwrap(), m);
        }
        assert_eq!(Mode::DSpark(5).name(), format!("{CONFIG}@d5"));
        assert_eq!(Mode::Plain.name(), CONFIG);
        for bad in [
            "dfly2",
            "dfly2-pf",
            "dfly",
            "dfly3",
            "dfly2x",
            "d",
            "dfly2-",
            "dfly2-onehot",
            "dfly2-pf-",
            "dfly2pf",
            "d0",
            "",
        ] {
            let e = bad.parse::<Mode>().unwrap_err();
            assert!(e.contains("plain") && e.contains("d<K>"), "{bad:?}: {e}");
        }
        assert!(Mode::DSpark(5).is_dspark() && !Mode::Plain.is_dspark());
        assert_eq!("d5".parse::<Mode>().unwrap(), Mode::DSpark(5));
        assert_eq!("plain".parse::<Mode>().unwrap(), Mode::Plain);
        assert_eq!(DEFAULT_SERVE_MODE.to_string(), "d5");
    }
}
