//! `probe decode-ops`: replay one served DSpark request to a cycle, then interleave measurements from that snapshot
//! (docs/ops.md, "Decode operator profile").
//!
//! Records, by `kind`: `unit_check` (a TP sum's preloaded unit against the sum; `error` null when the bytes agree);
//! `fold_check`; `census` (one per recorded call: `probe::arms::Dispatch`); `snapshot` (the cycle, its class and the
//! replayed cycles as [depth, R, accepted, draft rows]); `unsupported` (an arm left out, and the `reason`); `time`; and
//! `end`. A `time` record is one arm in the untraced or the traced rounds (`trace`): `pass`, `arm`, `key`, `members`,
//! `layers`, `setting` (OPS:MB), `occurrences` replaced or chained, `bytes` a control reads, and per round `round`,
//! `wall_us`, `build_us` (of it, building the graph) and `window_ns` (on the native timeline's clock). `arm: "cycle"` is a
//! live cycle: its class, `ms`, and `since_switch`, its place in the block of four.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use clap::ValueEnum;
use leo_engine::{SamplingParams, StepModel};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, eval, ops};
use leo_mlx_sys::tp::{timeline_enabled, timeline_now_ns};
use leo_model::dspark::CycleRecord;
use leo_model::dspark::draft::Draft;
use leo_model::probe::arms::{
    self, Arm, Arms, AttentionMix, Dense, Dispatch, Insert, Lines, Measurement, Pass, Place,
    chained, has_skeleton, relaunches, select,
};
use leo_model::probe::controls::{self, Control};
use leo_model::probe::controls_batch::variants;
use leo_model::probe::cycle::{Snapshot, next_block, next_class};
use leo_model::probe::verify::Fold;
use leo_model::{Config, Model};
use leo_server::ChatFormat;
use leo_tp::Collective;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::Sink;
use crate::chat::{DeepseekV41Chat, MODEL_ID};
use crate::rank::{
    DEFAULT_SERVE_MODE, Rank, RankCache, RankModel, RankSpec, min_on_ranks, same_on_ranks,
};

/// The request as `tools/decode-profile.py run` sends it by default.
const NONCE: &str = "base";
const MAX_TOKENS: u32 = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(super) enum Kind {
    Limits,
    Cadence,
    Full,
    Repeat,
    Null,
    Allstub,
    /// Every working group of MLX primitives as one copy each.
    Natives,
    Loo,
    Skeleton,
    SkeletonZero,
    Relaunch,
    Lean,
    LeanBound,
    Fold,
    Merge,
    InsEmpty,
    InsEnc,
    InsCommit,
    Iso,
    /// The copies that order `iso`'s calls, alone.
    IsoLinks,
    Hot,
    StubChain,
    /// `stub-chain` with outputs of one element.
    StubTiny,
    SumUnit,
    Roof,
    RoofOnce,
    RoofBest,
    Loads,
    Incache,
    Given,
    SelectorGiven,
    Hollow,
    /// Other kernels of the same bits, in place and alone.
    Variant,
    /// The grouped MoE alone on subsets of the rows of the block with the most (`batch-ops`).
    MoeSubsets,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(super) enum Block {
    Verify,
    Draft,
    /// A plain step (`batch-ops --decode plain`).
    #[value(skip)]
    Step,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Class(usize, usize, usize);

impl std::str::FromStr for Class {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        let parts = s
            .split(',')
            .map(str::parse::<NonZeroUsize>)
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(
            (2..=3).contains(&parts.len()),
            "expected depth,rows[,draft_rows]"
        );
        Ok(Self(
            parts[0].get(),
            parts[1].get(),
            parts.get(2).unwrap_or(&parts[0]).get(),
        ))
    }
}

#[derive(Clone)]
pub(super) struct Group {
    pub(super) name: String,
    pub(super) keys: Vec<String>,
}

impl Group {
    fn includes(&self, d: &Dispatch) -> bool {
        self.keys.iter().any(|member| {
            let (layer, key) = select(member);
            layer.is_none_or(|l| l == d.layer)
                && (d.key == key || d.native.iter().any(|n| n == key))
        })
    }
}

impl std::str::FromStr for Group {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        let (name, keys) = s.split_once('=').context("expected NAME=KEY,KEY,...")?;
        let name = name.trim().to_owned();
        let keys = keys
            .split(',')
            .map(|k| k.trim().to_owned())
            .collect::<Vec<_>>();
        ensure!(
            !name.is_empty() && keys.iter().all(|k| !k.is_empty()),
            "empty group name or member"
        );
        ensure!(
            keys.iter().collect::<BTreeSet<_>>().len() == keys.len(),
            "duplicate member in group {name}"
        );
        Ok(Self { name, keys })
    }
}

/// `--touch`: weights read ahead, and where.
#[derive(Clone)]
pub(super) struct Ahead {
    arm: &'static str,
    label: String,
    lines: Lines,
    weights: Vec<Dense>,
    place: Place,
}

impl std::str::FromStr for Ahead {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        let (lines, at) = s.split_once(':').context("expected LINES:WEIGHTS@PLACE")?;
        let (arm, lines) = match lines {
            "next" => ("touch-next", Lines::Next),
            "other" => ("touch-other", Lines::Other),
            "none" => ("touch-none", Lines::Nothing),
            _ => anyhow::bail!("{lines:?} is not next, other or none"),
        };
        let (weights, place) = at.split_once('@').context("expected WEIGHTS@PLACE")?;
        let weights = weights
            .split('+')
            .map(|w| {
                Ok(match w {
                    "wq_b" => Dense::WqB,
                    "wo_a" => Dense::WoA,
                    "wo_b" => Dense::WoB,
                    _ => anyhow::bail!("{w:?} is not wq_b, wo_a or wo_b"),
                })
            })
            .collect::<Result<_>>()?;
        let place = if place == "ahead" {
            Place::Ahead
        } else {
            let (key, ahead) = place
                .rsplit_once('+')
                .context("expected ahead or [in:]KEY+N")?;
            let ahead = ahead.parse()?;
            match key.strip_prefix("in:") {
                Some(key) => Place::Beside {
                    key: key.to_owned(),
                    ahead,
                },
                None => Place::After {
                    key: key.to_owned(),
                    ahead,
                },
            }
        };
        Ok(Self {
            arm,
            label: at.to_owned(),
            lines,
            weights,
            place,
        })
    }
}

#[derive(clap::Args, Clone)]
pub struct Args {
    /// Cases of `tools/decode-profile.py workload`.
    #[arg(long)]
    workload: PathBuf,
    /// The case to replay.
    #[arg(long)]
    case: String,
    /// Run directory of a served launch of the whole workload in order, after two warm-ups: compare the cycles.
    #[arg(long)]
    expect_trace: Option<PathBuf>,
    /// The cycle to measure: depth, R and draft rows (default: the depth).
    #[arg(long, default_value = "1,2")]
    class: Class,
    /// Take the first such cycle from this verify on (from 0; the activation is none).
    #[arg(long, default_value_t = 1)]
    min_cycle: usize,
    #[arg(long, value_delimiter = ',', default_value = "verify")]
    passes: Vec<Block>,
    #[command(flatten)]
    select: Selection,
    #[command(flatten)]
    schedule: Schedule,
    /// MLX buffer limits OPS:MB for `--arms limits` (verify and draft).
    #[arg(long, value_delimiter = ',')]
    limits: Vec<Limits>,
    /// LINES:WEIGHTS@PLACE: once per layer, touch wq_b, wo_a and wo_b (joined by `+`). LINES: the `next` that the layer
    /// reads, `other` ones, or `none`. PLACE: `ahead` (submitted a layer before), for the layer N after KEY's own, behind the
    /// operator KEY in a command buffer of its own (KEY+N) or beside it in the block's (in:KEY+N). Repeatable.
    #[arg(long = "touch")]
    touches: Vec<Ahead>,
}

/// The arms to run on a recorded block.
#[derive(clap::Args, Clone)]
pub(super) struct Selection {
    #[arg(long, value_delimiter = ',', default_value = "full")]
    pub(super) arms: Vec<Kind>,
    /// Census keys for the arms that take one; `all`: with the groups of MLX primitives, `sums`: the TP sums. For
    /// merges, the second operator.
    #[arg(long, value_delimiter = ',', default_value = "all")]
    pub(super) keys: Vec<String>,
    /// NAME=KEY,KEY,...: replace these together, besides `--keys`. LAYER:KEY takes one layer only. Repeatable.
    #[arg(long = "group")]
    pub(super) groups: Vec<Group>,
    /// How many arms `repeat` adds.
    #[arg(long, default_value = "1")]
    pub(super) repeats: NonZeroUsize,
    /// Arms take operators by name instead of single calls.
    #[arg(skip)]
    pub(super) by_operator: bool,
}

impl Selection {
    pub(super) fn check(&self) -> Result<()> {
        let names = self.groups.iter().map(|g| &g.name).collect::<BTreeSet<_>>();
        ensure!(names.len() == self.groups.len(), "duplicate --group name");
        Ok(())
    }
}

/// The rounds that all cases of a run share.
#[derive(clap::Args, Clone)]
pub(super) struct Schedule {
    #[arg(long, default_value = "30")]
    rounds: NonZeroUsize,
    /// Start no further round after this much time.
    #[arg(long, default_value_t = 180)]
    budget_s: u64,
    /// Blocks of four consecutive real cycles per setting, spaced through the rounds.
    #[arg(long, default_value_t = 0)]
    pub(super) cycle_blocks: usize,
    /// Trace the middle third of the rounds only (needs LEO_TIMELINE=1).
    #[arg(long)]
    trace_toggle: bool,
    /// With --trace-toggle: this many traced rounds instead of a third; even, as rounds are paired.
    #[arg(long, requires = "trace_toggle")]
    traced_rounds: Option<usize>,
    /// Mirror the order within each round, for a replication.
    #[arg(long)]
    pub(super) reverse: bool,
}

impl Schedule {
    pub(super) fn rounds(&self) -> usize {
        self.rounds.get()
    }

    /// Refuse what cannot run, and stop the trace that `--trace-toggle` turns on later.
    pub(super) fn begin(&self) -> Result<()> {
        let rounds = self.rounds();
        ensure!(self.cycle_blocks <= rounds, "more cycle blocks than rounds");
        ensure!(
            self.traced_rounds
                .is_none_or(|n| (2..=rounds).contains(&n) && n % 2 == 0),
            "--traced-rounds takes an even number within the rounds"
        );
        ensure!(
            !self.trace_toggle || (timeline_enabled() && rounds >= 3),
            "--trace-toggle needs LEO_TIMELINE=1 and at least three rounds"
        );
        if self.trace_toggle {
            recording(false)?;
        }
        Ok(())
    }

    /// The rounds to trace: a third from the middle, or from an even round on, so that mirrored pairs stay together.
    fn traced(&self) -> std::ops::Range<usize> {
        let rounds = self.rounds();
        match self.traced_rounds {
            Some(n) => {
                let from = (rounds - n) / 4 * 2;
                from..from + n
            }
            None => rounds / 3..2 * rounds / 3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Limits(i32, i32);

impl std::str::FromStr for Limits {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        let (ops, mb) = s.split_once(':').context("expected OPS:MB")?;
        let limits = Self(ops.parse()?, mb.parse()?);
        ensure!(limits.0 > 0 && limits.1 > 0, "both limits must be positive");
        Ok(limits)
    }
}

impl Limits {
    /// The launch's own.
    pub(super) fn served() -> Result<Self> {
        Ok(Self(
            std::env::var("MLX_MAX_OPS_PER_BUFFER")?.parse()?,
            std::env::var("MLX_MAX_MB_PER_BUFFER")?.parse()?,
        ))
    }

    pub(super) fn label(self) -> String {
        format!("{}:{}", self.0, self.1)
    }

    /// Run `f` under these limits. They act on the encoder in use, so nothing may be in flight at either switch.
    fn with<T>(self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        leo_mlx::synchronize()?;
        leo_mlx::ops::set_buffer_limits(self.0, self.1);
        let result = f();
        let drain = leo_mlx::synchronize();
        leo_mlx::ops::set_buffer_limits(0, 0);
        drain?;
        result
    }
}

#[derive(Deserialize)]
struct Workload {
    id: String,
    content: String,
    seed: u64,
}

/// A chat request as the server prepares it: thinking (which fixes T 1.0), top_p 0.95.
pub(super) fn prepare(
    dir: &Path,
    cfg: &Config,
    content: &str,
    seed: u64,
    max_tokens: u32,
) -> Result<(Vec<u32>, SamplingParams)> {
    let body = json!({"model": MODEL_ID,"reasoning_effort":"high","top_p":0.95,"seed":seed,
        "max_tokens":max_tokens,"stream":true,"stream_options":{"include_usage":true},
        "messages":[{"role":"user","content":content}]});
    let chat = DeepseekV41Chat::from_file(&dir.join("tokenizer.json"), cfg.eos_token_id)?;
    let p = chat
        .prepare(&body, crate::serve::context_tokens(dir)?)
        .map_err(|e| anyhow!("{e:?}"))?;
    ensure!(
        p.temperature == 1.0 && p.top_p == 0.95 && p.max_tokens == max_tokens,
        "the chat format changed the sampling"
    );
    let params = SamplingParams {
        temperature: p.temperature,
        top_p: p.top_p,
        seed,
        max_tokens: p.max_tokens,
        stop_token_ids: p.stop_token_ids,
        logprobs: false,
        top_logprobs: 0,
        ignore_eos: false,
    };
    Ok((p.prompt, params))
}

/// A workload line's index, prompt and sampling.
pub(super) fn request(
    dir: &Path,
    cfg: &Config,
    workload: &Path,
    id: &str,
) -> Result<(usize, Vec<u32>, SamplingParams)> {
    let mut cases = BufReader::new(File::open(workload)?).lines().enumerate();
    let (ordinal, case) = loop {
        let (index, line) = cases.next().context("case absent from workload")?;
        let case: Workload = serde_json::from_str(&line?)?;
        if case.id == id {
            break (index, case);
        }
    };
    let content = format!("Document index: {}/{}.\n\n{}", NONCE, case.id, case.content);
    let (prompt, params) = prepare(dir, cfg, &content, case.seed, MAX_TOKENS)?;
    Ok((ordinal, prompt, params))
}

type Trace = Vec<[usize; 4]>;

fn expected(dir: &Path, rank: usize, ordinal: usize) -> Result<Trace> {
    let path = dir.join(format!("rank{rank}/log"));
    let mut skip = 2 + ordinal;
    for line in
        BufReader::new(File::open(&path).with_context(|| path.display().to_string())?).lines()
    {
        let line = line?;
        if !line.starts_with("{\"event\":\"dspark_request\"") {
            continue;
        }
        if skip > 0 {
            skip -= 1;
            continue;
        }
        let row: Value = serde_json::from_str(&line)?;
        ensure!(row["rank"] == rank, "wrong rank in served log");
        return row["trace"]
            .as_array()
            .context("missing served trace")?
            .iter()
            .map(|r| {
                ensure!(r[5] == 1 && r[6] == 0, "expected one served stream");
                let field = |i: usize| -> Result<usize> {
                    Ok(usize::try_from(r[i].as_u64().context("bad cycle trace")?)?)
                };
                Ok([field(0)?, field(1)?, field(2)?, field(7)?])
            })
            .collect();
    }
    anyhow::bail!("no served trace for workload line {}", ordinal + 1)
}

pub(super) fn fields(r: &CycleRecord) -> [usize; 4] {
    [r.depth, r.rows, r.accepted, r.call_draft_rows]
}

/// Prefill `tokens` as the engine does, in its chunks.
pub(super) fn prefill(
    model: &mut RankModel<'_>,
    tokens: &[u32],
    cache: &mut RankCache,
) -> Result<()> {
    let chunk = model.chunk_tokens();
    for (i, part) in tokens.chunks(chunk).enumerate() {
        let end = i * chunk + part.len();
        let next = &tokens[end..tokens.len().min(end + 2 * chunk)];
        model.set_prefill_next((!next.is_empty()).then_some(next));
        model.prefill(part, cache)?;
    }
    Ok(())
}

/// The tokens that end a request.
pub(super) fn ends(model: &RankModel<'_>, params: &SamplingParams) -> Vec<u32> {
    let mut ends = params.stop_token_ids.clone();
    if !params.ignore_eos {
        ends.extend_from_slice(model.eos_token_ids());
    }
    ends
}

struct Replay<'a> {
    model: RankModel<'a>,
    cache: RankCache,
    spec: RankSpec,
    left: usize,
    ends: Vec<u32>,
}

impl<'a> Replay<'a> {
    fn start(mut model: RankModel<'a>, prompt: &[u32], params: &SamplingParams) -> Result<Self> {
        let (&input, prefix) = prompt.split_last().context("empty prompt")?;
        let mut cache = model.new_cache()?;
        prefill(&mut model, prefix, &mut cache)?;
        let ends = ends(&model, params);
        let spec = model
            .spec_start(input, &mut cache, params)?
            .context("DSpark required")?;
        let mut replay = Self {
            model,
            cache,
            spec,
            left: params.max_tokens as usize,
            ends,
        };
        replay.step()?; // Activation emits the first two tokens without a verify.
        Ok(replay)
    }

    fn step(&mut self) -> Result<()> {
        ensure!(self.left > 0, "replay ended before requested cycles");
        let tokens = self
            .model
            .spec_step(&mut self.spec, &mut self.cache, self.left, &|t| {
                self.ends.contains(&t)
            })?;
        self.left -= tokens.len();
        if tokens.iter().any(|(t, _)| self.ends.contains(t)) {
            self.left = 0;
        }
        Ok(())
    }

    /// Snapshot the wanted cycle, then run it too: its accepted count enters the comparison with the served trace.
    fn select(&mut self, model: &Model, a: &Args) -> Result<Snapshot> {
        while self.left > 0 {
            let index = self.spec.records().len();
            if index >= a.min_cycle {
                let (cycle, cache) = (self.spec.cycle(), &self.cache.cache);
                let (d, r, next) = next_class(cycle, model, cache)?;
                if Class(d, r, next) == a.class {
                    let snap = next_block(cycle, model, cache)?;
                    self.step()?;
                    let r = &self.spec.records()[index];
                    ensure!(
                        Class(r.depth, r.rows, r.call_draft_rows) == a.class,
                        "snapshot differs from live cycle"
                    );
                    return Ok(snap);
                }
            }
            self.step()?;
        }
        anyhow::bail!("no {:?} from verify {} on", a.class, a.min_cycle)
    }
}

/// A seeded permutation for each pair of rounds, mirrored in the second, so every arm has the same mean position in
/// every pair.
pub(super) fn order(n: usize, round: usize, seed: u64, reverse: bool) -> Vec<usize> {
    let mut ids = (0..n).collect::<Vec<_>>();
    ids.sort_by_cached_key(|i| {
        Sha256::digest(
            [
                seed.to_le_bytes(),
                ((round / 2) as u64).to_le_bytes(),
                (*i as u64).to_le_bytes(),
            ]
            .concat(),
        )
    });
    if reverse ^ !round.is_multiple_of(2) {
        ids.reverse();
    }
    ids
}

pub(super) enum Work {
    Fold(Fold),
    Graph(Arm),
    Control(Vec<Control>),
}

/// One arm of one recorded block (`pass`: which).
pub(super) struct Case {
    pub(super) pass: usize,
    pub(super) name: &'static str,
    pub(super) key: String,
    layers: Vec<usize>,
    limits: Option<Limits>,
    work: Work,
    samples: Vec<Sample>,
}

/// The model, its draft and the ranks.
#[derive(Clone, Copy)]
pub(super) struct On<'a> {
    pub(super) model: &'a Model,
    pub(super) draft: &'a Draft,
    pub(super) comm: &'a dyn Collective,
}

/// A recorded block, its pass, and what its records say besides (`tags`; none for one stream).
pub(super) struct Recorded<'a> {
    pub(super) graph: Arms<'a>,
    pub(super) pass: &'static str,
    pub(super) tags: Map<String, Value>,
}

impl Case {
    pub(super) fn new(
        pass: usize,
        name: &'static str,
        key: String,
        layers: Vec<usize>,
        work: Work,
    ) -> Self {
        Self {
            pass,
            name,
            key,
            layers,
            limits: None,
            work,
            samples: Vec::new(),
        }
    }
}

impl<'a> Recorded<'a> {
    /// Record `block` and write its census; `units`: with the check of its sums' units.
    pub(super) fn new(
        on: On<'a>,
        block: impl Into<arms::Block<'a>>,
        pass: Block,
        tags: Map<String, Value>,
        units: bool,
        sink: &mut Sink,
    ) -> Result<Self> {
        let mut new = Self {
            graph: Arms::record(on.model, on.draft, block, on.comm, pass.pass())?,
            pass: pass.name(),
            tags,
        };
        if units {
            new.write_units(sink)?;
        }
        agree(on.comm, new.graph.digest(), "plain output digest")?;
        let label = new.label();
        for d in new.graph.census() {
            let row = new.row("census", serde_json::to_value(d)?)?;
            sink.quiet(&format!("{label}:{}:{}:{}", d.layer, d.ord, d.key), row)?;
        }
        Ok(new)
    }

    /// The pass and the tags' values, for the ranks' comparison of the cases.
    fn label(&self) -> String {
        let tags = self.tags.values().map(|v| format!(":{v}"));
        std::iter::once(self.pass.to_owned()).chain(tags).collect()
    }

    /// `row` with the kind, the pass and the tags.
    pub(super) fn row(&self, kind: &str, mut row: Value) -> Result<Value> {
        let fields = row.as_object_mut().context("not an object")?;
        fields.insert("kind".into(), json!(kind));
        fields.insert("pass".into(), json!(self.pass));
        fields.extend(self.tags.clone());
        Ok(row)
    }

    fn write_units(&mut self, sink: &mut Sink) -> Result<()> {
        let label = self.label();
        let mut rows = Vec::new();
        for check in self.graph.calibrate_units()? {
            rows.push((check.ord, serde_json::to_value(check)?));
        }
        for (ord, row) in rows {
            let row = self.row("unit_check", row)?;
            sink.case(&format!("unit_check:{label}:{ord}"), row)?;
        }
        Ok(())
    }
}

pub(super) struct Sample {
    round: usize,
    trace: bool,
    window: [u64; 2],
    m: Measurement,
}

/// What runs right before every measurement: twelve reads of `2 * dim * 32 * 128` words (160 MiB at dim 5120), each
/// followed by a two-row TP sum. An arm then starts on a busy GPU, with the ranks in step, as a live cycle does.
pub(super) struct LeadIn<'a> {
    comm: &'a dyn Collective,
    read: MetalKernel,
    data: Array,
    seed: Array,
    dim: i32,
    /// When the last one ended (timeline clock).
    ended: Cell<u64>,
}

impl<'a> LeadIn<'a> {
    pub(super) fn new(comm: &'a dyn Collective, dim: usize) -> Result<Self> {
        let dim = i32::try_from(dim)?;
        let read = MetalKernel::new(
            "decode_lead_read",
            &["data", "prev"],
            &["partial"],
            r"
            const uint tid = thread_position_in_grid.x;
            const uint row = tid / 32;
            uint acc = 0;
            for (uint j = 0; j < 128; ++j)
                acc += data[tid + j * threads_per_grid.x];
            uint sum = simd_sum(acc);
            if (thread_index_in_simdgroup == 0)
                partial[row] = bfloat(float(prev[row]) + float(sum & 255));
        ",
            "",
            true,
            false,
        )?;
        let n = 2 * dim * 32 * 128;
        let words = (0..n as u32)
            .map(|i| i.wrapping_mul(0x9e37_79b9))
            .collect::<Vec<_>>();
        let data = Array::from_slice(&words, &[n]);
        let seed = ops::zeros(&[2, dim], Dtype::BF16)?;
        eval(&[&data, &seed])?;
        Ok(Self {
            comm,
            read,
            data,
            seed,
            dim,
            ended: Cell::new(0),
        })
    }

    pub(super) fn ended(&self) -> u64 {
        self.ended.get()
    }

    pub(super) fn run(&self) -> Result<()> {
        let mut x = self.seed.clone();
        for _ in 0..12 {
            let out = self.read.call(&KernelCall {
                inputs: &[&self.data, &x],
                template: &[],
                grid: [2 * self.dim as u32 * 32, 1, 1],
                threadgroup: [256, 1, 1],
                out_shapes: &[&[2, self.dim]],
                out_dtypes: &[Dtype::BF16],
                init_value: None,
            })?;
            x = self.comm.sum_partial(&out[0])?;
        }
        eval(&[&x])?;
        self.ended.set(timeline_now_ns());
        Ok(())
    }
}

impl Case {
    fn members(&self) -> Option<&[String]> {
        match &self.work {
            Work::Graph(Arm::Loo { keys }) if self.name == "loo-set" => Some(keys),
            _ => None,
        }
    }

    fn id(&self) -> String {
        let (pass, name, key) = (self.pass, self.name, &self.key);
        format!("{pass}:{name}:{key}:{:?}:{:?}", self.limits, self.members())
    }

    fn measure(
        &self,
        graph: &mut Arms<'_>,
        lead: &LeadIn<'_>,
        model: &Model,
    ) -> Result<Measurement> {
        match &self.work {
            Work::Fold(path) => {
                let snapshot = graph.block().one().context("the folds take one stream")?;
                path.run_after(model, snapshot, lead.comm, || lead.run())
                    .map(|(m, _)| m)
            }
            Work::Graph(arm) => match self.limits {
                Some(limits) => limits.with(|| graph.run_after(arm, &|| lead.run())),
                None => graph.run_after(arm, &|| lead.run()),
            },
            Work::Control(chain) => {
                lead.run()?;
                let start = Instant::now();
                let mut last = None;
                for read in chain {
                    last = Some(read.call(last.as_ref())?);
                }
                let build_us = start.elapsed().as_secs_f64() * 1e6;
                eval(&[last.as_ref().context("empty control chain")?])?;
                Ok(Measurement {
                    wall_us: start.elapsed().as_secs_f64() * 1e6,
                    build_us,
                    digest_ok: true,
                    occurrences: chain.len(),
                })
            }
        }
    }

    /// The first run, untimed: it checks the outputs. Why the case is left out, if either rank cannot run it.
    fn warm(
        &self,
        graph: &mut Arms<'_>,
        lead: &LeadIn<'_>,
        model: &Model,
    ) -> Result<Option<String>> {
        let mut broken = None;
        match &self.work {
            Work::Control(chain) => {
                let mut calls = Vec::<Vec<Array>>::new();
                for read in chain {
                    read.validate()?;
                    let out = read.call(calls.last().map(|last| &last[0]))?;
                    calls.push(vec![out]);
                }
                broken = chained(&calls).err().map(|e| e.to_string());
            }
            Work::Graph(arm) => graph.compile(arm)?,
            Work::Fold(_) => (),
        }
        // Checksums over every layer's weights, or compiling, can leave the ranks further apart than a GPU spin waits for
        // the peer's sum. This vote gathers on the host, so both ranks are ready when the lead-in starts.
        if let Some(reason) = self.refused(graph, broken, lead.comm)? {
            return Ok(Some(reason));
        }
        let m = self.measure(graph, lead, model)?;
        let refused = self.refused(graph, None, lead.comm)?;
        ensure!(m.digest_ok || refused.is_some(), "digest mismatch");
        Ok(refused)
    }

    fn refused(
        &self,
        graph: &Arms<'_>,
        broken: Option<String>,
        comm: &dyn Collective,
    ) -> Result<Option<String>> {
        let own = match &self.work {
            Work::Graph(arm) => graph.unsupported_reason(arm),
            _ => broken,
        };
        let both = min_on_ranks(comm, u64::from(own.is_none()))? == 1;
        Ok((!both).then(|| own.unwrap_or_else(|| "unsupported on the peer".into())))
    }

    fn write(&self, sink: &mut Sink, block: &Recorded<'_>, defaults: Limits) -> Result<()> {
        let bytes = match &self.work {
            Work::Control(chain) => Some(chain.iter().map(Control::bytes).sum::<usize>()),
            _ => None,
        };
        let copied = match &self.work {
            Work::Graph(arm) => Some(block.graph.copied(arm)?),
            _ => None,
        };
        for trace in [false, true] {
            let samples = self
                .samples
                .iter()
                .filter(|s| s.trace == trace)
                .collect::<Vec<_>>();
            let Some(first) = samples.first() else {
                continue;
            };
            let values = |f: fn(&Sample) -> Value| samples.iter().map(|s| f(s)).collect::<Vec<_>>();
            let row = json!({"arm":self.name,"key":self.key,"members":self.members(),
                "layers":self.layers,"setting":self.limits.unwrap_or(defaults).label(),"trace":u8::from(trace),
                "occurrences":first.m.occurrences,"bytes":bytes,"copied_bytes":copied,"digest_ok":samples.iter().all(|s| s.m.digest_ok),
                "round":values(|s| json!(s.round)),"window_ns":values(|s| json!(s.window)),
                "wall_us":values(|s| json!(s.m.wall_us)),"build_us":values(|s| json!(s.m.build_us))});
            let label = block.label();
            sink.case(
                &format!("{label}:{}:{trace}:{}", self.id(), samples.len()),
                block.row("time", row)?,
            )?;
        }
        Ok(())
    }
}

pub(super) fn catalog(
    a: &Selection,
    limits: &[Limits],
    touches: &[Ahead],
    pass: usize,
    block: Block,
    census: &[Dispatch],
) -> Vec<Case> {
    // With the layers of the model.
    let verify = block != Block::Draft;
    let wanted = |kind| a.arms.contains(&kind);
    let mut cases = Vec::new();
    let mut add = |name, key: String, layers, limits, work| {
        cases.push(Case {
            limits,
            ..Case::new(pass, name, key, layers, work)
        });
    };
    if wanted(Kind::Fold) && verify {
        for (key, path) in [("verify", Fold::Verify), ("plain", Fold::Plain)] {
            add("fold", key.into(), vec![], None, Work::Fold(path));
        }
    }
    for &limits in limits {
        let work = Work::Graph(Arm::Full);
        add("limits", limits.label(), vec![], Some(limits), work);
    }
    if wanted(Kind::Cadence) && verify {
        for every in [1, 4, 8] {
            let work = Work::Graph(Arm::Cadence { every });
            add("cadence", every.to_string(), vec![], None, work);
        }
    }
    let mut add = |name, key: String, layers, arm| add(name, key, layers, None, Work::Graph(arm));
    if wanted(Kind::Repeat) {
        for i in 0..a.repeats.get() {
            let key = if i == 0 { String::new() } else { i.to_string() };
            add("repeat", key, vec![], Arm::Full);
        }
    }
    for (kind, name, arm) in [
        (Kind::Full, "full", Arm::Full),
        (Kind::Null, "null", Arm::Null),
        (Kind::Allstub, "allstub", Arm::AllStub),
        (Kind::Natives, "natives", Arm::Natives),
    ] {
        if wanted(kind) {
            add(name, String::new(), vec![], arm);
        }
    }
    if verify {
        for t in touches {
            let arm = Arm::Lookahead {
                weights: t.weights.clone(),
                place: t.place.clone(),
                lines: t.lines,
            };
            add(t.arm, t.label.clone(), vec![], arm);
        }
        for (kind, key, attention) in [
            (Kind::Lean, "ffn", AttentionMix::Whole),
            (Kind::Lean, "both", AttentionMix::Lean),
            (Kind::LeanBound, "deep", AttentionMix::Gone),
            (Kind::LeanBound, "fold", AttentionMix::Folded),
        ] {
            if wanted(kind) {
                add("lean", key.into(), vec![], Arm::Lean(attention));
            }
        }
    }
    let layers_of = |fits: &dyn Fn(&Dispatch) -> bool| {
        let layers = census.iter().filter(|d| fits(d)).map(|d| d.layer);
        layers
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>()
    };
    for group in &a.groups {
        let keys = group.keys.clone();
        let layers = layers_of(&|d| group.includes(d));
        add("loo-set", group.name.clone(), layers, Arm::Loo { keys });
    }
    let skeletons = [
        (Kind::Skeleton, "skeleton", true),
        (Kind::SkeletonZero, "skeleton-zero", false),
    ];
    for (kind, name, touch) in skeletons {
        if wanted(kind) && verify && a.keys.iter().any(|k| k == "all") {
            let layers = layers_of(&|d| has_skeleton(&d.key));
            add(
                name,
                "all".into(),
                layers,
                Arm::Skeleton { key: None, touch },
            );
        }
    }
    // The name that the arms take a call by: its operator's, or its own (always, when --keys has it).
    let named = |d: &'_ Dispatch| -> Option<String> {
        let sums = d.kernel == "sum_partial" && a.keys.iter().any(|k| k == "sums");
        let has = |key: &String| a.keys.contains(key);
        let all = sums || a.keys.iter().any(|k| k == "all");
        if a.by_operator && (all || has(&d.op)) {
            return Some(d.op.clone());
        }
        (has(&d.key) || all).then(|| d.key.clone())
    };
    let mut keys = BTreeMap::<String, (BTreeSet<usize>, &str)>::new();
    for d in census {
        if d.kernel != "native"
            && let Some(name) = named(d)
        {
            let entry = keys.entry(name).or_insert((BTreeSet::new(), &d.kernel));
            entry.0.insert(d.layer);
        }
        for (i, key) in d.native.iter().enumerate() {
            // Views dispatch nothing: a copy in their place would only add work.
            let group = d.groups.get(i).filter(|g| !g.views);
            if group.is_none() && !d.groups.is_empty() {
                continue;
            }
            let name = group.filter(|_| a.by_operator).map_or(key, |g| &g.op);
            if a.keys.iter().any(|k| k == "all" || k == name) {
                let entry = keys
                    .entry(name.clone())
                    .or_insert((BTreeSet::new(), "native"));
                entry.0.insert(d.layer);
            }
        }
    }
    for (k, (layers, of)) in keys {
        let native = of == "native";
        let sum = of == "sum_partial";
        let kernel = !native && !sum && of != "all_gather";
        for kind in &a.arms {
            let key = k.clone();
            if *kind == Kind::Variant {
                for name in variants(of) {
                    let (name, key) = ((*name).to_owned(), k.clone());
                    let (at, layers) = (format!("{k}/{name}"), layers.iter().copied());
                    let alone = Arm::VariantAlone {
                        key: key.clone(),
                        name: name.clone(),
                    };
                    let arm = Arm::Variant { key, name };
                    add("variant", at.clone(), layers.clone().collect(), arm);
                    add("iso-variant", at, layers.collect(), alone);
                }
                continue;
            }
            let mut push = |name, arm| {
                add(
                    name,
                    k.clone(),
                    layers.iter().copied().collect::<Vec<_>>(),
                    arm,
                )
            };
            match kind {
                Kind::Loo => {
                    let name = if native { "group-loo" } else { "loo" };
                    push(name, Arm::Loo { keys: vec![key] });
                }
                _ if native => (),
                Kind::Skeleton | Kind::SkeletonZero if verify && has_skeleton(of) => {
                    for (_, name, touch) in skeletons.iter().filter(|s| s.0 == *kind) {
                        let (key, touch) = (Some(key.clone()), *touch);
                        push(name, Arm::Skeleton { key, touch });
                    }
                }
                Kind::Relaunch => {
                    for &form in relaunches(of) {
                        let key = key.clone();
                        push(form.arm, Arm::Relaunch { key, form });
                        let (alone, key, form) = (form.alone, k.clone(), Some(form));
                        push(alone, Arm::Iso { key, form });
                    }
                }
                Kind::InsEmpty => {
                    let kind = Insert::Empty;
                    push("ins-empty", Arm::Insert { kind, key });
                }
                Kind::InsEnc => {
                    let kind = Insert::Encoder;
                    push("ins-enc", Arm::Insert { kind, key });
                }
                Kind::InsCommit => {
                    let kind = Insert::Commit;
                    push("ins-commit", Arm::Insert { kind, key });
                }
                Kind::SumUnit if sum => push("sum-unit", Arm::SumUnit { key }),
                Kind::Iso if kernel => push("iso", Arm::Iso { key, form: None }),
                Kind::Hot if kernel => push("hot", Arm::Hot { key }),
                Kind::IsoLinks if kernel && layers.len() > 1 => {
                    push("iso-links", Arm::Links { key });
                }
                Kind::StubChain | Kind::StubTiny => {
                    let tiny = *kind == Kind::StubTiny;
                    let name = if tiny { "stub-tiny" } else { "stub-chain" };
                    let count = None;
                    push(name, Arm::StubChain { key, count, tiny });
                }
                _ => (),
            }
        }
    }
    if wanted(Kind::SumUnit) && a.by_operator {
        let sums = |d: &Dispatch| d.kernel == "sum_partial";
        let key = "sums".to_owned();
        add(
            "sum-unit",
            key.clone(),
            layers_of(&sums),
            Arm::SumUnit { key },
        );
        let keys = census.iter().filter(|d| sums(d)).map(|d| d.op.clone());
        let keys = keys.collect::<BTreeSet<_>>().into_iter().collect();
        add("loo", "sums".into(), layers_of(&sums), Arm::Loo { keys });
    }
    if wanted(Kind::Merge) {
        let mut edges = BTreeMap::<_, Vec<usize>>::new();
        for b in census {
            if let Some(first) = b.merge_from.map(|ord| &census[ord])
                && let Some(name) = named(b)
            {
                let first_name = if name == b.op { &first.op } else { &first.key };
                let keys = vec![first_name.clone(), name];
                edges.entry(keys).or_default().push(first.layer);
            }
        }
        for (keys, layers) in edges {
            let merge = |separate| Arm::Merge {
                keys: keys.clone(),
                separate,
            };
            let mut forms = vec![("separate", merge(true)), ("merge", merge(false))];
            if a.by_operator {
                forms.push(("merge-pad", Arm::MergePad { keys: keys.clone() }));
            }
            for (name, arm) in forms {
                add(name, keys.join("+"), layers.clone(), arm);
            }
        }
    }
    cases
}

/// The controls of the selected operators, on the bindings that `iso` takes.
pub(super) fn controls_for(a: &Selection, pass: usize, graph: &Arms<'_>) -> Result<Vec<Case>> {
    let mut cases = Vec::new();
    for (kind, name) in [
        (Kind::Roof, "roof"),
        (Kind::RoofOnce, "roof-once"),
        (Kind::RoofBest, "roof-best"),
        (Kind::Loads, "loads"),
        (Kind::Incache, "incache"),
        (Kind::Given, "given"),
        (Kind::SelectorGiven, "selector-given"),
        (Kind::Hollow, "hollow"),
    ] {
        if !a.arms.contains(&kind) {
            continue;
        }
        let mut chains = BTreeMap::<_, (Vec<_>, Vec<_>)>::new();
        for row in graph.census() {
            let named = |k: &String| k == "all" || *k == row.key || a.by_operator && *k == row.op;
            if matches!(row.kernel.as_str(), "native" | "sum_partial" | "all_gather")
                || !a.keys.iter().any(named)
            {
                continue;
            }
            let (inputs, outputs) = graph.captured(row.ord).context("not captured")?;
            if let Some(read) = controls::control(name, row, inputs, outputs)? {
                let own = !a.by_operator || a.keys.contains(&row.key);
                let key = if own { &row.key } else { &row.op };
                let (layers, chain) = chains.entry(key.clone()).or_default();
                layers.push(row.layer);
                chain.push(read);
            }
        }
        for (key, (layers, chain)) in chains {
            cases.push(Case::new(pass, name, key, layers, Work::Control(chain)));
        }
    }
    Ok(cases)
}

/// Four consecutive cycles of the live request: no writes or arms between them.
fn live_block(
    replay: &mut Replay<'_>,
    sink: &mut Sink,
    round: usize,
    block: usize,
    limits: Limits,
    lead: &LeadIn<'_>,
) -> Result<()> {
    let first = replay.spec.records().len();
    let trace = timeline_enabled();
    let mut windows = Vec::with_capacity(4);
    limits.with(|| {
        lead.run()?;
        for _ in 0..4 {
            let start = timeline_now_ns();
            replay.step()?;
            windows.push([start, timeline_now_ns()]);
        }
        Ok(())
    })?;
    for (i, r) in replay.spec.records()[first..].iter().enumerate() {
        let row = json!({"kind":"time","arm":"cycle","setting":limits.label(),"cycle":first+i,"block":block,
            "since_switch":i,"ms":r.ms,"depth":r.depth,"rows":r.rows,"accepted":r.accepted,
            "draft_rows":r.call_draft_rows,"trace":u8::from(trace),"round":[round],"window_ns":[windows[i]]});
        sink.case(
            &format!("cycle:{}:{limits:?}:{:?}", first + i, fields(r)),
            row,
        )?;
    }
    Ok(())
}

pub(super) fn recording(on: bool) -> Result<()> {
    if timeline_enabled() != on {
        leo_mlx::synchronize()?;
        leo_mlx::ops::timeline_set_recording(on);
        ensure!(
            timeline_enabled() == on,
            "timeline recording unavailable or event limit reached"
        );
    }
    Ok(())
}

pub(super) fn agree(comm: &dyn Collective, data: impl AsRef<[u8]>, label: &str) -> Result<()> {
    ensure!(
        same_on_ranks(comm, Sha256::digest(data).into())?,
        "ranks disagree on {label}"
    );
    Ok(())
}

impl Block {
    pub(super) fn pass(self) -> Pass {
        match self {
            Self::Verify => Pass::Verify,
            Self::Draft => Pass::Draft,
            Self::Step => Pass::Step,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Verify => "verify",
            Self::Draft => "draft",
            Self::Step => "step",
        }
    }
}

/// Whether both folds give the same hidden state, bit for bit.
fn fold_check(model: &Model, snapshot: &Snapshot, lead: &LeadIn<'_>) -> Result<Value> {
    let read = |path: Fold| -> Result<Vec<half::bf16>> {
        let (_, x) = path.run_after(model, snapshot, lead.comm, || lead.run())?;
        let words = x.to_vec::<half::bf16>()?;
        ensure!(
            words.len() == model.cfg.dim() && words.iter().all(|x| x.is_finite()),
            "the fold's hidden state"
        );
        Ok(words)
    };
    let (verify, plain) = (read(Fold::Verify)?, read(Fold::Plain)?);
    let different = verify
        .iter()
        .zip(&plain)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    Ok(
        json!({"kind":"fold_check","equal_bits":different==0,"different":different,"elements":verify.len()}),
    )
}

/// Two fixed workloads in every round show how this launch compares with others.
pub(super) fn fingerprints(graph: &Arms<'_>) -> Result<Vec<Case>> {
    let mut census = graph.census().iter();
    let first = census.find(|d| d.grid[0] > 0 && d.kernel != "sum_partial");
    let key = first.context("empty census")?.key.clone();
    let stubs = Arm::StubChain {
        key: key.clone(),
        count: Some(32),
        tiny: false,
    };
    let read = Work::Control(vec![Control::Read(controls::fingerprint()?)]);
    let works = [(key, Work::Graph(stubs)), ("read-64MiB".into(), read)];
    let case = |(key, work)| Case::new(0, "fingerprint", key, vec![], work);
    Ok(works.into_iter().map(case).collect())
}

/// The cases that both ranks can run, each run once untimed; an `unsupported` record for every other.
pub(super) fn warm(
    cases: Vec<Case>,
    blocks: &mut [Recorded<'_>],
    lead: &LeadIn<'_>,
    model: &Model,
    sink: &mut Sink,
) -> Result<Vec<Case>> {
    let schedule = cases.iter().map(Case::id).collect::<Vec<_>>();
    agree(lead.comm, format!("{schedule:?}"), "the arms")?;
    let mut supported = Vec::new();
    for c in cases {
        let block = &mut blocks[c.pass];
        if c.limits.is_some() {
            block.graph.recheck();
        }
        let refused = c
            .warm(&mut block.graph, lead, model)
            .with_context(|| format!("warming {}", c.id()))?;
        let Some(reason) = refused else {
            supported.push(c);
            continue;
        };
        let row = json!({"arm":c.name,"key":c.key,"members":c.members(),"layers":c.layers,"reason":reason});
        let row = block.row("unsupported", row)?;
        sink.case(&format!("unsupported:{}:{}", block.label(), c.id()), row)?;
    }
    Ok(supported)
}

impl Schedule {
    /// Run `cases` once per round, all in one balanced order, then write their times and the `end` record. `live` runs the
    /// n-th block of real cycles in a round.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &self,
        started: Instant,
        mut cases: Vec<Case>,
        blocks: &mut [Recorded<'_>],
        lead: &LeadIn<'_>,
        model: &Model,
        seed: u64,
        defaults: Limits,
        sink: &mut Sink,
        live: &mut dyn FnMut(&mut Sink, usize, usize) -> Result<()>,
    ) -> Result<()> {
        let rounds = self.rounds();
        let comm = lead.comm;
        let (mut completed, mut live_blocks) = (0, 0);
        for round in 0..rounds {
            // Rank 0's clock alone decides whether another round starts.
            let proceed = comm.rank() != 0 || started.elapsed().as_secs() < self.budget_s;
            if min_on_ranks(comm, u64::from(proceed))? == 0 {
                break;
            }
            if self.trace_toggle {
                recording(self.traced().contains(&round))?;
            }
            let trace = timeline_enabled();
            if live_blocks < self.cycle_blocks
                && round == (2 * live_blocks + 1) * rounds / (2 * self.cycle_blocks)
            {
                live(sink, round, live_blocks)?;
                live_blocks += 1;
            }
            for id in order(cases.len(), round, seed, self.reverse) {
                let c = &mut cases[id];
                let m = c
                    .measure(&mut blocks[c.pass].graph, lead, model)
                    .with_context(|| format!("round {round}: {}", c.id()))?;
                ensure!(m.digest_ok, "digest mismatch: {}", c.id());
                c.samples.push(Sample {
                    round,
                    trace,
                    window: [lead.ended.get(), timeline_now_ns()],
                    m,
                });
            }
            comm.check()?;
            completed += 1;
        }
        if self.trace_toggle {
            recording(true)?;
        }
        for c in &cases {
            c.write(sink, &blocks[c.pass], defaults)?;
        }
        let row =
            json!({"kind":"end","completed":completed,"planned":rounds,"cycle_blocks":live_blocks});
        sink.case(&format!("completed:{completed}"), row)?;
        ensure!(completed > 0, "budget expired before the first round");
        Ok(())
    }
}

pub fn run(rank: &Rank, a: &Args, sink: &mut Sink) -> Result<()> {
    let started = Instant::now();
    let defaults = Limits::served()?;
    a.select.check()?;
    let arms = &a.select.arms;
    ensure!(
        arms.contains(&Kind::Limits) != a.limits.is_empty(),
        "--arms limits and --limits OPS:MB,... go together"
    );
    let (passes, settings): (&[Block], &[Limits]) = if a.limits.is_empty() {
        (&a.passes, std::slice::from_ref(&defaults))
    } else {
        (&[Block::Verify, Block::Draft], &a.limits)
    };
    a.schedule.begin()?;
    let (ordinal, prompt, params) =
        request(&rank.env.model_dir, &rank.model.cfg, &a.workload, &a.case)?;
    let expected = a
        .expect_trace
        .as_ref()
        .map(|p| expected(p, rank.rank(), ordinal))
        .transpose()?;
    agree(
        &rank.tp,
        serde_json::to_vec(&(&prompt, &params, &expected))?,
        "replay inputs",
    )?;
    let mut replay = Replay::start(
        rank.decode_model(DEFAULT_SERVE_MODE, &[])?.with_capture(),
        &prompt,
        &params,
    )?;
    let snap = replay.select(&rank.model, a)?;
    let trace = replay.spec.records().iter().map(fields).collect::<Trace>();
    agree(
        &rank.tp,
        serde_json::to_vec(&(&trace, &snap.ids, snap.pos))?,
        "snapshot",
    )?;
    let on = On {
        model: &rank.model,
        draft: rank.draft.as_ref().context("missing draft")?,
        comm: &rank.tp,
    };
    let lead = LeadIn::new(&rank.tp, rank.model.cfg.dim())?;
    let units = arms.contains(&Kind::SumUnit);
    let mut blocks = Vec::new();
    for &block in passes {
        blocks.push(Recorded::new(on, &snap, block, Map::new(), units, sink)?);
    }
    if arms.contains(&Kind::Fold) && passes.contains(&Block::Verify) {
        let row = fold_check(&rank.model, &snap, &lead)?;
        agree(&rank.tp, serde_json::to_vec(&row)?, "fold hidden states")?;
        sink.case("fold_check", row)?;
    }
    let mut cases = Vec::new();
    for (pass, (&block, recorded)) in passes.iter().zip(&blocks).enumerate() {
        let census = recorded.graph.census();
        cases.extend(catalog(
            &a.select, &a.limits, &a.touches, pass, block, census,
        ));
        cases.extend(controls_for(&a.select, pass, &recorded.graph)?);
    }
    ensure!(!cases.is_empty(), "no selected arms");
    let fidelity = match expected.map(|served| served.starts_with(&trace)) {
        Some(true) => "matched cycle trace",
        Some(false) => "same prompt, seed and driver; not the served request's bits",
        None => "not compared with a served request",
    };
    let row = json!({"kind":"snapshot","case":a.case,"seed":params.seed,"prompt_tokens":prompt.len(),
        "cycle":trace.len()-1,"pos":snap.pos,"depth":snap.depth,"rows":snap.rows,"draft_rows":snap.draft_rows,
        "ids":snap.ids,"replay_trace":trace,"fidelity":fidelity,"rounds":a.schedule.rounds(),
        "reverse":a.schedule.reverse});
    sink.case("snapshot", row)?;
    cases.extend(fingerprints(&blocks[0].graph)?);
    let cases = warm(cases, &mut blocks, &lead, &rank.model, sink)?;
    let (seed, reverse) = (params.seed, a.schedule.reverse);
    a.schedule.run(
        started,
        cases,
        &mut blocks,
        &lead,
        &rank.model,
        seed,
        defaults,
        sink,
        &mut |sink, round, block| {
            for index in order(settings.len(), block, seed, reverse) {
                live_block(&mut replay, sink, round, block, settings[index], &lead)?;
            }
            Ok(())
        },
    )
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::rank::{Mode, decode_model, decode_params};
    use clap::Parser;
    use leo_model::fixtures::Weights;
    use leo_tp::Identity;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    fn args(extra: &[&str]) -> Args {
        Cli::parse_from(
            ["decode-ops", "--workload", "cases", "--case", "short-0"]
                .into_iter()
                .chain(extra.iter().copied()),
        )
        .args
    }

    #[test]
    fn cli_parse() {
        let a = args(&["--class", "5,2,1", "--passes", "verify,draft"]);
        assert_eq!(a.class, Class(5, 2, 1));
        assert_eq!(a.passes, [Block::Verify, Block::Draft]);
        let sweep = args(&["--arms", "limits,cadence", "--limits", "32:512,64:4096"]);
        assert_eq!(sweep.limits, [Limits(32, 512), Limits(64, 4096)]);
        let catalog = |block| catalog(&sweep.select, &sweep.limits, &[], 0, block, &[]).len();
        assert_eq!((catalog(Block::Verify), catalog(Block::Draft)), (5, 2));
        assert!("0:0".parse::<Limits>().is_err());
        for invalid in ["x", "=a", "x=a,", "x=a,a"] {
            assert!(invalid.parse::<Group>().is_err());
        }
        let refused = |n| {
            let a = args(&["--rounds", "8", "--trace-toggle", "--traced-rounds", n]);
            let error = a.schedule.begin().err().map(|e| e.to_string());
            error.is_some_and(|e| e.contains("--traced-rounds"))
        };
        assert_eq!(
            ["0", "2", "5", "8", "10"].map(refused),
            [true, false, true, false, true]
        );
        let touches = args(&[
            "--touch",
            "next:wq_b+wo_b@ahead",
            "--touch",
            "none:wo_a@in:up#0+1",
        ]);
        let [a, b] = &touches.touches[..] else {
            panic!("two touches");
        };
        assert_eq!(
            (a.arm, &a.weights[..]),
            ("touch-next", &[Dense::WqB, Dense::WoB][..])
        );
        assert_eq!((&a.place, a.lines), (&Place::Ahead, Lines::Next));
        let place = Place::Beside {
            key: "up#0".into(),
            ahead: 1,
        };
        assert_eq!((&b.place, b.lines), (&place, Lines::Nothing));
        assert_eq!((b.arm, b.label.as_str()), ("touch-none", "wo_a@in:up#0+1"));
        for invalid in [
            "wq_b@ahead",
            "next:wq_b",
            "next:wq@ahead",
            "all:wq_b@ahead",
            "next:wq_b@up#0",
        ] {
            assert!(invalid.parse::<Ahead>().is_err());
        }
    }

    #[test]
    fn catalog_of_a_small_census() {
        let row = |ord, name: &str, native: &[&str], merge_from| Dispatch {
            layer: ord,
            ord,
            key: format!("{name}#0"),
            kernel: name.into(),
            grid: [1; 3],
            threadgroup: [1; 3],
            inputs: vec![],
            outputs: vec![],
            native: native.iter().map(|n| n.to_string()).collect(),
            native_members: vec![],
            ignored_outputs: vec![],
            merge_from,
            ..Dispatch::default()
        };
        let rows = [
            row(0, "sum_partial", &[], None),
            row(1, "consumer", &["native:consumer#0#x"], Some(0)),
        ];
        let found = |extra: &[&str]| {
            catalog(&args(extra).select, &[], &[], 0, Block::Verify, &rows)
                .into_iter()
                .map(|c| (c.name, c.key, c.layers))
                .collect::<Vec<_>>()
        };
        let case = |name, key: &str, layers: &[usize]| (name, key.to_owned(), layers.to_vec());
        assert_eq!(
            found(&["--arms", "loo,iso,sum-unit"]),
            [
                case("loo", "consumer#0", &[1]),
                case("iso", "consumer#0", &[1]),
                case("group-loo", "native:consumer#0#x", &[1]),
                case("loo", "sum_partial#0", &[0]),
                case("sum-unit", "sum_partial#0", &[0]),
            ]
        );
        // An edge belongs to its producer's layer.
        assert_eq!(
            found(&["--arms", "merge", "--keys", "consumer#0"]),
            [
                case("separate", "sum_partial#0+consumer#0", &[0]),
                case("merge", "sum_partial#0+consumer#0", &[0]),
            ]
        );
        assert_eq!(
            found(&["--group", "one=1:consumer#0,1:sum_partial#0"])[1],
            case("loo-set", "one", &[1])
        );
    }

    #[test]
    fn rounds_are_balanced() {
        for n in [1, 2, 5, 64, 155] {
            let ids = (0..n).collect::<Vec<_>>();
            for r in (0..30).step_by(2) {
                let mut even = order(n, r, 42, false);
                let odd = order(n, r + 1, 42, false);
                assert_eq!(odd, order(n, r, 42, true));
                even.reverse();
                assert_eq!(even, odd);
                even.sort_unstable();
                assert_eq!(even, ids);
            }
        }
    }

    #[test]
    fn served_trace_after_warmups() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::create_dir(dir.path().join("rank1"))?;
        let mut log = String::from("startup\n");
        for draft in [1, 1, 5, 1] {
            log.push_str(&format!("{{\"event\":\"dspark_request\",\"rank\":1,\"trace\":[[5,2,1,0.01,2,1,0,{draft}]]}}\n"));
        }
        std::fs::write(dir.path().join("rank1/log"), log)?;
        assert_eq!(expected(dir.path(), 1, 0)?, [[5, 2, 1, 5]]);
        assert_eq!(expected(dir.path(), 1, 1)?, [[5, 2, 1, 1]]);
        assert!(expected(dir.path(), 1, 2).is_err());
        Ok(())
    }

    /// Two ranks that hold the same half: a gather joins this rank's rows with themselves. Notes the calls.
    pub(in crate::probe) struct Twins(pub Identity, std::sync::Mutex<Vec<&'static str>>);

    impl Twins {
        pub(in crate::probe) fn new(rank: usize) -> Self {
            Self(Identity::new(rank, 2), std::sync::Mutex::default())
        }
    }

    impl Collective for Twins {
        fn rank(&self) -> usize {
            self.0.rank()
        }
        fn size(&self) -> usize {
            2
        }
        fn sum_partial(&self, x: &Array) -> Result<Array> {
            self.1.lock().unwrap().push("sum");
            self.0.sum_partial(x)
        }
        fn all_sum(&self, x: &Array) -> Result<Array> {
            self.0.all_sum(x)
        }
        fn all_gather(&self, x: &Array) -> Result<Array> {
            self.1.lock().unwrap().push("gather");
            ops::concatenate(&[x, x], 0)
        }
        fn window(&self) -> leo_tp::WindowCtx {
            self.0.window()
        }
        fn check(&self) -> Result<()> {
            Ok(())
        }
    }

    pub(in crate::probe) fn fixture() -> Result<(Model, Draft, Identity)> {
        let m = Weights::reduced()?.model(1)?;
        let cfg = Config::from_dir(&leo_paths::test_draft())?;
        let d = Draft::load_parts(
            &Weights::draft()?,
            &cfg,
            m.embed.clone(),
            m.head_half.clone(),
            1,
            2,
        )?;
        Ok((m, d, Identity::new(1, 2)))
    }

    fn start<'a>(
        m: &'a Model,
        d: &'a Draft,
        prefix: usize,
        comm: &'a Identity,
        temperature: f32,
    ) -> Result<Replay<'a>> {
        let model = decode_model(m, comm, Some(d), Mode::DSpark(1), &[])?;
        let mut p = decode_params(temperature, 0.95, 25100);
        p.max_tokens = 12;
        let prompt = (0..=prefix as u32).collect::<Vec<_>>();
        Replay::start(model, &prompt, &p)
    }

    fn deterministic(temperature: f32) -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let (m, d, comm) = fixture()?;
        let run = || -> Result<_> {
            let mut replay = start(&m, &d, 4, &comm, temperature)?;
            let snap = replay.select(&m, &args(&[]))?;
            let graph = Arms::record(&m, &d, &snap, &comm, Pass::Verify)?;
            Ok((
                replay.spec.records().iter().map(fields).collect::<Trace>(),
                snap.ids.clone(),
                graph.digest().to_owned(),
            ))
        };
        assert_eq!(run()?, run()?);
        Ok(())
    }

    #[test]
    fn limits_replay_and_snapshot() -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let (m, d, comm) = fixture()?;
        // The prepared draft exists only once the rings contain a full window.
        let mut replay = start(&m, &d, m.cfg.window(), &comm, 1.0)?;
        let a = args(&[
            "--arms",
            "limits",
            "--limits",
            "32:512,64:4096",
            "--min-cycle",
            "0",
        ]);
        let snap = replay.select(&m, &a)?;
        let lead = LeadIn::new(&comm, m.cfg.dim())?;
        for block in [Block::Verify, Block::Draft] {
            let mut graph = Arms::record(&m, &d, &snap, &comm, block.pass())?;
            let cases = catalog(&a.select, &a.limits, &a.touches, 0, block, graph.census());
            assert_eq!(cases.len(), 2);
            for c in cases {
                graph.recheck();
                assert!(c.measure(&mut graph, &lead, &m)?.digest_ok);
            }
        }
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("cycles");
        let mut sink = Sink::create(&path, "decode-ops", 1)?;
        live_block(&mut replay, &mut sink, 0, 0, a.limits[1], &lead)?;
        let rows = std::fs::read_to_string(path)?
            .lines()
            .map(serde_json::from_str::<Value>)
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 4);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row["since_switch"], i);
            assert_eq!(row["setting"], "64:4096");
            assert_eq!(row["cycle"], i + 1);
        }
        Ok(())
    }

    #[test]
    fn fold_skeleton_and_controls() -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let (m, d, comm) = fixture()?;
        let mut replay = start(&m, &d, 4, &comm, 1.0)?;
        let up = "leo_moe_rows_up#0";
        let a = args(&[
            "--arms",
            "fold,skeleton,skeleton-zero,relaunch,roof,roof-best",
            "--keys",
            up,
        ]);
        let snap = replay.select(&m, &a)?;
        let lead = LeadIn::new(&comm, m.cfg.dim())?;
        let row = fold_check(&m, &snap, &lead)?;
        assert_eq!(row["equal_bits"], true, "{row}");
        let mut graph = Arms::record(&m, &d, &snap, &comm, Pass::Verify)?;
        let mut cases = catalog(&a.select, &[], &a.touches, 0, Block::Verify, graph.census());
        cases.extend(controls_for(&a.select, 0, &graph)?);
        let names = cases.iter().map(|c| c.name).collect::<Vec<_>>();
        assert_eq!(
            names,
            [
                "fold",
                "fold",
                "skeleton",
                "skeleton-zero",
                "relaunch-2",
                "iso-relaunch-2",
                "relaunch-1",
                "iso-relaunch-1",
                "roof",
                "roof-best"
            ]
        );
        for c in cases {
            let m = c.measure(&mut graph, &lead, &m)?;
            assert!(m.digest_ok && m.occurrences > 0, "{}", c.id());
        }
        Ok(())
    }

    /// Ranks that validated a control at different speeds must meet on the host before a GPU sum spins for the peer.
    #[test]
    fn controls_vote_before_the_first_sum() -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let (m, d, comm) = fixture()?;
        let mut replay = start(&m, &d, 4, &comm, 1.0)?;
        let snap = replay.select(&m, &args(&[]))?;
        let mut graph = Arms::record(&m, &d, &snap, &comm, Pass::Verify)?;
        let log = Twins::new(0);
        let lead = LeadIn::new(&log, m.cfg.dim())?;
        let read = Work::Control(vec![Control::Read(controls::fingerprint()?)]);
        let c = Case::new(0, "fingerprint", String::new(), vec![], read);
        assert_eq!(c.warm(&mut graph, &lead, &m)?, None);
        assert_eq!(log.1.lock().unwrap()[..2], ["gather", "sum"]);
        Ok(())
    }

    #[test]
    fn replay_is_deterministic_greedy() -> Result<()> {
        deterministic(0.0)
    }

    #[test]
    fn replay_is_deterministic_sampled() -> Result<()> {
        deterministic(1.0)
    }

    #[test]
    fn snapshot_class_selection() -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let (m, d, comm) = fixture()?;
        let mut replay = start(&m, &d, 4, &comm, 1.0)?;
        replay.select(&m, &args(&["--min-cycle", "2"]))?;
        assert_eq!(replay.spec.records().len(), 3);
        let absent = replay.select(&m, &args(&["--class", "1,2,5"]));
        assert!(absent.err().unwrap().to_string().starts_with("no Class"));
        Ok(())
    }
}
