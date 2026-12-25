//! `probe verify-batch`: the batched DSpark cycle minus the draft: one ragged batched verify (`Model::verify_batch`)
//! of B streams, each on its own deep-copied prefilled cache with its own block of R_i rows, the one host read of
//! every stream's packet, then each stream's rollback at a fixed m. The streams' blocks are `--streams B` × `--rows R`
//! (uniform) and every `--mix R_1,R_2,…` (ragged: B = the list's length); each is run with every `--head`, `--part`,
//! `--attn`, `--accepted` and `--collective`, at every `--ctx` (or, with `--mixed`, the contexts round-robin across
//! the streams).
//!
//! Each rep starts from the pristine copies (cheap clones), so every rep does the same work. Per case: wall, build
//! and eval p50 / p90 (build: the verify graph; eval: evaluating every stream's packet, log-probabilities and taps
//! and reading the packets; `rollback_p50_ms`: the rollbacks built and evaluated), `out_digest` (the sha256 of the
//! first rep's outputs; under TP the ranks must agree) and `finite`.
//!
//! - `--part trunk` / `head` time a part of the batched verify alone instead (blocking build and evaluation, no
//!   rollback): the 40 layers and logits, or the head on a trunk evaluated beforehand.
//! - `--attn loop` runs the same streams one after the other through the single-stream verify (the time-sliced
//!   verify the batch replaces; every R_i >= 2).
//! - `--check` (one case per batch, head and collective, key `… check`) compares each stream with its own
//!   single-stream verify on the same cache (every R_i >= 2; skipped otherwise): the largest |Δ| of an emitted
//!   log-probability, the share of equal targets and the streams equal bit for bit.
//! - `--ragged-attn rule,bq,mq` × `--ragged-index rule,native,ragged` run every case on each pair of kernels of the
//!   ragged calls of two or more streams (`rule`, the default, is the serving choice; keys of other pairs end in
//!   `attn-<a> index-<i>`), in one build. With `--check`, each pair but bq + native is also compared with the batch
//!   on bq and the native index (key `… check-kernels`): the largest relative L2 of a row's taps, the largest |Δ| of
//!   an emitted log-probability, the share of equal targets and the streams equal bit for bit (all of them: Leo's
//!   ragged kernels are bitwise).
//! - `--ragged-proj rule,tiles` runs every whole cycle (`--part all`, `--attn batched`) with the dense projections and the
//!   shared expert of the ragged calls on the serving rule and on the tiles, paired: every rep runs both on the same caches, in
//!   alternating order. The second one's record (key `… proj-tiles`) has the difference to the first of every rep
//!   (`paired`: wall and eval, second minus first, with the mean and its 95 % half width). `engram-rows` keeps only
//!   Engram's projection off the tensor unit, `query-rows` only the index queries; a third arm like the first gives the
//!   noise (`engram-rows,rule,engram-rows`).
//! - `--ragged-head rule,rows` pairs whole cycles the same way on the serving rule's head and on `leo_head_rows` (key
//!   `… head-rows`), the projections on one kernel in both. `head_on_tensor_unit` says for every block of a record
//!   whether its head ran there.

use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use leo_mlx::eval;
use leo_model::probe::verify_batch::{
    self, AttnKernel, Core, Head, IndexKernel, Inputs, ProjKernel,
};
use leo_model::probe::{Timer, deep_copy};
use leo_model::{Cache, Model};
use leo_tp::Collective;
use serde_json::json;

use super::verify::out_digest;
use super::{
    Collectives, Comm, Common, RaggedHeadArg, Sink, Timings, all_finite, measure, paired, pct, turn,
};
use crate::chat::DeepseekV41Chat;
use crate::prompts;
use crate::rank::{Rank, min_on_ranks, same_on_ranks};

const GIB: u64 = 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum HeadArg {
    Greedy,
    Sampled,
    Mixed,
}

impl HeadArg {
    fn head(self) -> Head {
        match self {
            HeadArg::Greedy => Head::Greedy,
            HeadArg::Sampled => Head::Sampled,
            HeadArg::Mixed => Head::Mixed,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum AttnArg {
    /// One ragged batched verify.
    Batched,
    /// The streams one after the other through the single-stream verify.
    Loop,
}

impl AttnArg {
    fn label(self) -> &'static str {
        match self {
            AttnArg::Batched => "batched",
            AttnArg::Loop => "loop",
        }
    }
}

/// The attention kernel of the ragged verify's calls of two or more streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum RaggedAttnArg {
    /// The serving rule: multi-query from its row minimum, bq below.
    Rule,
    /// The bq kernels on the joined blocks.
    Bq,
    /// Leo's multi-query kernels.
    Mq,
}

impl RaggedAttnArg {
    fn kernel(self) -> AttnKernel {
        match self {
            RaggedAttnArg::Rule => AttnKernel::Rule,
            RaggedAttnArg::Bq => AttnKernel::Bq,
            RaggedAttnArg::Mq => AttnKernel::Mq,
        }
    }

    fn label(self) -> &'static str {
        match self {
            RaggedAttnArg::Rule => "rule",
            RaggedAttnArg::Bq => "bq",
            RaggedAttnArg::Mq => "mq",
        }
    }
}

/// The index scores of the ragged verify's selections of two or more streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum RaggedIndexArg {
    /// The serving rule: ragged from its row minimum, per stream below.
    Rule,
    /// Each stream's own `IndexScores` and select.
    Native,
    /// Leo's ragged scores: one dispatch for every stream's rows, one select.
    Ragged,
}

impl RaggedIndexArg {
    fn kernel(self) -> IndexKernel {
        match self {
            RaggedIndexArg::Rule => IndexKernel::Rule,
            RaggedIndexArg::Native => IndexKernel::Native,
            RaggedIndexArg::Ragged => IndexKernel::Ragged,
        }
    }

    fn label(self) -> &'static str {
        match self {
            RaggedIndexArg::Rule => "rule",
            RaggedIndexArg::Native => "native",
            RaggedIndexArg::Ragged => "ragged",
        }
    }
}

/// The dense projections of the ragged verify's calls of two or more streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum RaggedProjArg {
    /// The serving rule: the tensor unit from 9 rows, the wide tiles below.
    Rule,
    /// The wide tiles and MLX's matmul, as without the tensor unit.
    Tiles,
    /// The rule, but Engram's projection on `each_row`.
    EngramRows,
    /// The rule, but the index queries on `each_row`.
    QueryRows,
}

impl RaggedProjArg {
    fn kernel(self) -> ProjKernel {
        match self {
            RaggedProjArg::Rule => ProjKernel::Rule,
            RaggedProjArg::Tiles => ProjKernel::Tiles,
            RaggedProjArg::EngramRows => ProjKernel::EngramRows,
            RaggedProjArg::QueryRows => ProjKernel::QueryRows,
        }
    }

    fn label(self) -> &'static str {
        match self {
            RaggedProjArg::Rule => "rule",
            RaggedProjArg::Tiles => "tiles",
            RaggedProjArg::EngramRows => "engram-rows",
            RaggedProjArg::QueryRows => "query-rows",
        }
    }
}

/// The rollback's m per stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum AcceptedArg {
    /// m = R_i − 1: every draft accepted (the rollback keeps the block).
    All,
    /// m = min(1, R_i − 1): one draft accepted.
    One,
}

impl AcceptedArg {
    fn m(self, r: usize) -> usize {
        match self {
            AcceptedArg::All => r - 1,
            AcceptedArg::One => (r - 1).min(1),
        }
    }

    fn label(self) -> &'static str {
        match self {
            AcceptedArg::All => "all",
            AcceptedArg::One => "one",
        }
    }
}

/// What a case times.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum PartArg {
    /// The cycle minus the draft: the verify, the host read and the rollbacks.
    All,
    /// The batched verify's 40 layers and logits, without the head.
    Trunk,
    /// The batched verify's head alone, on an evaluated trunk.
    Head,
    /// The ragged attention core over the 40 layers (window blocks, compressor / indexer, the ragged attention).
    Core,
    /// The core's window blocks alone.
    Window,
    /// The core's one ragged window attention per layer, on window blocks and compressed parts built beforehand.
    Attn,
    /// The core without the ragged attention: window blocks and compressor / indexer per stream.
    Index,
}

impl PartArg {
    fn label(self) -> &'static str {
        match self {
            PartArg::All => "all",
            PartArg::Trunk => "trunk",
            PartArg::Head => "head",
            PartArg::Core => "core",
            PartArg::Window => "window",
            PartArg::Attn => "attn",
            PartArg::Index => "index",
        }
    }

    /// The core part, for the core's pieces.
    fn core(self) -> Option<Core> {
        match self {
            PartArg::Core => Some(Core::All),
            PartArg::Window => Some(Core::Window),
            PartArg::Attn => Some(Core::Attn),
            PartArg::Index => Some(Core::Index),
            PartArg::All | PartArg::Trunk | PartArg::Head => None,
        }
    }
}

#[derive(clap::Args)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    #[command(flatten)]
    pub collectives: Collectives,
    /// Stream counts B of the uniform batches (crossed with `--rows`).
    #[arg(long, value_delimiter = ',')]
    pub streams: Vec<usize>,
    /// Rows R per stream of the uniform batches (a pair with B × R > 32 is skipped).
    #[arg(long, value_delimiter = ',')]
    pub rows: Vec<usize>,
    /// A ragged batch, one R_i per stream (e.g. `--mix 6,5,5,4,3,2`); repeat for several.
    #[arg(long)]
    pub mix: Vec<String>,
    /// The streams' heads.
    #[arg(long, value_delimiter = ',', default_value = "greedy")]
    pub head: Vec<HeadArg>,
    /// One batched verify, or the streams one after the other through the single-stream verify.
    #[arg(long, value_delimiter = ',', default_value = "batched")]
    pub attn: Vec<AttnArg>,
    /// The rollback's m: every draft accepted, or one.
    #[arg(long, value_delimiter = ',', default_value = "all")]
    pub accepted: Vec<AcceptedArg>,
    /// What each case times: the whole cycle minus the draft (with `--attn` and `--accepted`), or a part of the
    /// batched verify alone (blocking build and evaluation).
    #[arg(long, value_delimiter = ',', default_value = "all")]
    pub part: Vec<PartArg>,
    /// Context lengths (prompt tokens, prefilled once each).
    #[arg(long, value_delimiter = ',', default_values_t = [512usize, 16384])]
    pub ctx: Vec<usize>,
    /// The contexts round-robin across each batch's streams instead of one context per case.
    #[arg(long)]
    pub mixed: bool,
    /// The attention kernels of the ragged calls of two or more streams to run every case on (crossed with
    /// `--ragged-index`); the default is the serving rule.
    #[arg(long, value_delimiter = ',', default_value = "rule")]
    pub ragged_attn: Vec<RaggedAttnArg>,
    /// The index scores of the ragged selections of two or more streams to run every case on.
    #[arg(long, value_delimiter = ',', default_value = "rule")]
    pub ragged_index: Vec<RaggedIndexArg>,
    /// The dense projections of the ragged calls of two or more streams: one for every case, or several to run paired
    /// in every rep of a whole cycle (`--part all`, `--attn batched`).
    #[arg(long, value_delimiter = ',', default_value = "rule")]
    pub ragged_proj: Vec<RaggedProjArg>,
    /// The head product of the ragged calls of two or more streams: one for every case, or both to run paired in every rep
    /// of a whole cycle.
    #[arg(long, value_delimiter = ',', default_value = "rule")]
    pub ragged_head: Vec<RaggedHeadArg>,
    /// Also compare each stream with its own single-stream verify (every R_i >= 2), and the batch on each
    /// `--ragged-attn` × `--ragged-index` pair with the batch on bq and the native index (row by row).
    #[arg(long)]
    pub check: bool,
    /// Allow batches of up to two verify blocks (up to 2 × 8 streams and 2 × 32 rows). A batch over one block is
    /// run as a serving call runs it: consecutive blocks of at most 32 rows and 8 streams, one `verify_batch` each,
    /// one host read of all of them, then the rollbacks (`--part all`, `--attn batched`, `--accepted` only).
    #[arg(long)]
    pub chained: bool,
    /// Minimum available system memory headroom in GiB to keep across both ranks.
    #[arg(long, default_value_t = 24)]
    pub min_headroom_gib: u64,
}

/// The batches' rows: `--streams` × `--rows` (the pairs of at most `MAX_ROWS` rows), then every `--mix`.
fn batches(a: &Args) -> Result<Vec<Vec<usize>>> {
    let max_blocks = if a.chained { 2 } else { 1 };
    let mut out = Vec::new();
    for &b in &a.streams {
        for &r in &a.rows {
            // a uniform pair over the rows of `max_blocks` blocks is skipped; the others are validated below
            if b * r <= max_blocks * MAX_ROWS {
                out.push(vec![r; b]);
            }
        }
    }
    for v in &a.mix {
        let rows = v
            .split(',')
            .map(|p| p.trim().parse::<usize>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .with_context(|| format!("--mix {v:?}"))?;
        out.push(rows);
    }
    for rows in &out {
        ensure!(!rows.is_empty(), "a batch of no streams");
        ensure!(rows.iter().all(|&r| r >= 1), "rows {rows:?}: each >= 1");
        if let Some(why) = split_error(rows, max_blocks) {
            bail!("rows {rows:?}: {why}");
        }
    }
    Ok(out)
}

/// Why a call of streams with verify rows `rows` cannot run in at most `max_blocks` blocks (the split of a serving
/// call: consecutive blocks of at most `MAX_ROWS` rows and `leo_model::MAX_BATCH` streams), or `None`.
fn split_error(rows: &[usize], max_blocks: usize) -> Option<String> {
    if let Some(r) = rows.iter().find(|&&r| r > MAX_ROWS) {
        return Some(format!(
            "a stream of {r} rows (at most {MAX_ROWS} in a block)"
        ));
    }
    let blocks = block_ranges(rows).len();
    (blocks > max_blocks).then(|| {
        let hint = if max_blocks == 1 { " (--chained allows two)" } else { "" };
        format!("{blocks} blocks of at most {MAX_ROWS} rows and {} streams, at most {max_blocks} allowed{hint}", leo_model::MAX_BATCH)
    })
}

/// The kernels of one paired arm of a whole cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Arm {
    proj: RaggedProjArg,
    head: RaggedHeadArg,
}

impl Arm {
    fn pin(self, model: &Model) -> Result<()> {
        verify_batch::pin_head(model, self.head.kernel())?;
        verify_batch::pin_projections(model, self.proj.kernel())
    }
}

/// The paired arms: several `--ragged-proj` on one head, or several `--ragged-head` on one projection kernel.
fn arms(a: &Args) -> Result<Vec<Arm>> {
    ensure!(
        !a.ragged_proj.is_empty() && !a.ragged_head.is_empty(),
        "no --ragged-proj or no --ragged-head"
    );
    ensure!(
        a.ragged_proj.len() == 1 || a.ragged_head.len() == 1,
        "several --ragged-proj and several --ragged-head: vary one"
    );
    let arms: Vec<Arm> = (a.ragged_proj.iter())
        .flat_map(|&proj| a.ragged_head.iter().map(move |&head| Arm { proj, head }))
        .collect();
    let whole = a.part == [PartArg::All] && a.attn == [AttnArg::Batched];
    ensure!(
        whole || arms.len() == 1,
        "several --ragged-proj or --ragged-head pair whole batched cycles: --part all, --attn batched"
    );
    Ok(arms)
}

/// Every `--ragged-attn` × `--ragged-index` pair.
fn kernel_pairs(a: &Args) -> Vec<(RaggedAttnArg, RaggedIndexArg)> {
    a.ragged_attn
        .iter()
        .flat_map(|&k| a.ragged_index.iter().map(move |&i| (k, i)))
        .collect()
}

/// The widest batch: the verify trunk's rows.
const MAX_ROWS: usize = leo_model::probe::verify::MAX_ROWS;

/// The consecutive blocks of a call of streams with verify rows `rows`, as a serving call splits it: at most
/// `MAX_ROWS` rows and `leo_model::MAX_BATCH` streams each (stream index ranges).
fn block_ranges(rows: &[usize]) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let mut n = 0;
    for (i, &r) in rows.iter().enumerate() {
        match out.last_mut() {
            Some(b) if n + r <= MAX_ROWS && b.len() < leo_model::MAX_BATCH => {
                b.end = i + 1;
                n += r;
            }
            _ => {
                out.push(i..i + 1);
                n = r;
            }
        }
    }
    out
}

fn label(rows: &[usize]) -> String {
    rows.iter()
        .map(|r| r.to_string())
        .collect::<Vec<_>>()
        .join("-")
}

pub fn run(rank: &Rank, a: &Args, comms: &[Comm], sink: &mut Sink) -> Result<()> {
    let batches = batches(a)?;
    ensure!(
        !batches.is_empty(),
        "no batches: give --streams and --rows, or --mix"
    );
    ensure!(!a.ctx.is_empty(), "no --ctx");
    ensure!(
        !a.head.is_empty() && !a.attn.is_empty() && !a.accepted.is_empty(),
        "an empty list"
    );
    ensure!(a.common.reps >= 1, "--reps 0");
    let model = &rank.model;
    let arms = arms(a)?;
    let first = arms[0];
    ensure!(
        arms.len() == 1 || verify_batch::tensor_unit_qualified(model)?,
        "several --ragged-proj or --ragged-head, but this launch keeps off the tensor unit (the start-up log says why)"
    );
    first.pin(model)?;
    let chat = DeepseekV41Chat::from_file(
        &rank.env.model_dir.join("tokenizer.json"),
        model.cfg.eos_token_id,
    )?;
    // Real text for the blocks: the chat-encoded stage 0 prompts.
    let pool: Vec<u32> = prompts::STAGE0
        .iter()
        .map(|(_, t)| prompts::chat_ids(&chat, t))
        .collect::<Result<Vec<_>>>()?
        .concat();
    let groups: Vec<Vec<usize>> = if a.mixed {
        vec![a.ctx.clone()]
    } else {
        a.ctx.iter().map(|&c| vec![c]).collect()
    };
    for contexts in groups {
        let mut bases = Vec::new();
        for &ctx in &contexts {
            let prompt = prompts::timed_prompt(&chat, ctx, 0)?;
            let mut base = model.new_cache();
            model
                .prefill(&prompt, &mut base, &rank.tp)
                .with_context(|| format!("prefill of {ctx} tokens"))?;
            rank.tp.check()?;
            bases.push(base);
        }
        let ctx_label = if a.mixed {
            "mixed".to_string()
        } else {
            format!("ctx{}", contexts[0])
        };
        for rows in &batches {
            let b = rows.len();
            let sizes: Vec<u64> = (0..b).map(|i| bases[i % bases.len()].bytes()).collect();
            let avail = min_on_ranks(&rank.tp, leo_shm::holder::available_bytes())?;
            let need = 2 * sizes.iter().sum::<u64>();
            ensure!(
                avail >= a.min_headroom_gib * GIB + need,
                "verify-batch: available memory {:.2} GiB minus estimated {:.2} GiB would drop below {} GiB",
                avail as f64 / GIB as f64,
                need as f64 / GIB as f64,
                a.min_headroom_gib
            );
            let copies: Vec<Cache> = (0..b)
                .map(|i| deep_copy(&bases[i % bases.len()]))
                .collect::<Result<_>>()?;
            let ids: Vec<Vec<u32>> = rows
                .iter()
                .enumerate()
                .map(|(i, &r)| (0..r).map(|j| pool[(97 * i + j) % pool.len()]).collect())
                .collect();
            let n: usize = rows.iter().sum();
            let contexts_of: Vec<usize> = (0..b).map(|i| contexts[i % contexts.len()]).collect();
            for cm in comms {
                for &head in &a.head {
                    let inp = Inputs::new(model, &ids, head.head())?;
                    // A batch over one block runs as consecutive blocks (`--chained`), each on its own inputs.
                    let ranges = block_ranges(rows);
                    let chained = ranges.len() > 1;
                    let inps: Vec<Inputs> = if chained {
                        ranges
                            .iter()
                            .map(|r| Inputs::new(model, &ids[r.clone()], head.head()))
                            .collect::<Result<_>>()?
                    } else {
                        vec![]
                    };
                    let blocks: Vec<(std::ops::Range<usize>, &Inputs)> = if chained {
                        ranges.iter().cloned().zip(&inps).collect()
                    } else {
                        vec![(0..b, &inp)]
                    };
                    let case = format!("{ctx_label} {} B{b} R{} {head:?}", cm.name, label(rows))
                        .to_lowercase();
                    let base = json!({
                        "ctx": if a.mixed { None } else { Some(contexts[0]) },
                        "contexts": contexts_of, "collective": cm.name, "streams": b, "rows": rows,
                        "n": n, "blocks": ranges.len(), "head": format!("{head:?}").to_lowercase(), "sampled": inp.sampled(),
                        "reps": a.common.reps,
                    });
                    for (ka, ki) in kernel_pairs(a) {
                        verify_batch::pin(model, ka.kernel(), ki.kernel())?;
                        let kcase = if (ka, ki) == (RaggedAttnArg::Rule, RaggedIndexArg::Rule) {
                            case.clone()
                        } else {
                            format!("{case} attn-{} index-{}", ka.label(), ki.label())
                        };
                        let mut kbase = base.clone();
                        kbase["ragged_attn"] = json!(ka.label());
                        kbase["ragged_index"] = json!(ki.label());
                        kbase["ragged_proj"] = json!(first.proj.label());
                        kbase["ragged_head"] = json!(first.head.label());
                        for &part in &a.part {
                            if part != PartArg::All {
                                if chained {
                                    continue;
                                }
                                let key = format!("{kcase} batched {}", part.label());
                                let mut record = kbase.clone();
                                record["attn"] = json!("batched");
                                record["part"] = json!(part.label());
                                let (t, digest) =
                                    part_case(model, &copies, cm.comm, &inp, part, &a.common)?;
                                // the core runs on this rank's heads: its outputs differ on the ranks
                                ensure!(
                                    cm.name == "identity"
                                        || part.core().is_some()
                                        || same_on_ranks(&rank.tp, digest)?,
                                    "{key}: the outputs differ on the ranks"
                                );
                                record = t.record(record);
                                record["out_digest"] = json!(hex::encode(digest));
                                sink.case(&key, record)?;
                                continue;
                            }
                            for &attn in &a.attn {
                                if attn == AttnArg::Loop && (rows.contains(&1) || chained) {
                                    continue;
                                }
                                for &accepted in &a.accepted {
                                    let key = format!(
                                        "{kcase} {} all m-{}",
                                        attn.label(),
                                        accepted.label()
                                    );
                                    let m: Vec<usize> =
                                        rows.iter().map(|&r| accepted.m(r)).collect();
                                    let runs = cycle(
                                        model,
                                        &copies,
                                        cm.comm,
                                        &blocks,
                                        (attn, &arms),
                                        &m,
                                        &a.common,
                                    )?;
                                    for (i, (run, arm)) in runs.iter().zip(&arms).enumerate() {
                                        let key = match (i, a.ragged_head.len() > 1) {
                                            (0, _) => key.clone(),
                                            (_, true) => format!("{key} head-{}", arm.head.label()),
                                            _ => format!("{key} proj-{}", arm.proj.label()),
                                        };
                                        ensure!(
                                            cm.name == "identity"
                                                || same_on_ranks(&rank.tp, run.digest)?,
                                            "{key}: the outputs differ on the ranks"
                                        );
                                        let mut record = run.t.record(kbase.clone());
                                        record["ragged_proj"] = json!(arm.proj.label());
                                        record["ragged_head"] = json!(arm.head.label());
                                        record["attn"] = json!(attn.label());
                                        record["part"] = json!("all");
                                        record["accepted"] = json!(accepted.label());
                                        record["m"] = json!(m);
                                        record["rollback_p50_ms"] =
                                            json!(pct(&run.rollback_ms, 50.0));
                                        record["out_digest"] = json!(hex::encode(run.digest));
                                        if attn == AttnArg::Batched {
                                            arm.pin(model)?;
                                            let on = blocks.iter().map(|(r, _)| {
                                                verify_batch::head_on_tensor_unit(
                                                    model,
                                                    &rows[r.clone()],
                                                )
                                            });
                                            record["head_on_tensor_unit"] =
                                                json!(on.collect::<Result<Vec<_>>>()?);
                                        }
                                        if i > 0 {
                                            let minus = match a.ragged_head.len() > 1 {
                                                true => first.head.label(),
                                                false => first.proj.label(),
                                            };
                                            record["paired"] = json!({
                                                "minus": minus,
                                                "wall": paired(&run.t.wall, &runs[0].t.wall),
                                                "eval": paired(&run.t.eval, &runs[0].t.eval),
                                            });
                                        }
                                        sink.case(&key, record)?;
                                    }
                                    first.pin(model)?;
                                }
                            }
                        }
                        if a.check
                            && b >= 2
                            && !chained
                            && (ka, ki) != (RaggedAttnArg::Bq, RaggedIndexArg::Native)
                        {
                            let c = verify_batch::check_kernels(
                                model,
                                &copies,
                                cm.comm,
                                &inp,
                                ka.kernel(),
                                ki.kernel(),
                            )?;
                            let mut record = kbase.clone();
                            record["check_kernels"] = json!({
                                "against": "bq native",
                                "max_rel_l2_taps": c.max_rel_l2_taps,
                                "max_abs_dlp": c.max_abs_dlp,
                                "equal_targets": c.equal_targets as f64 / c.rows as f64,
                                "bitwise_streams": c.bitwise_streams,
                            });
                            sink.case(&format!("{kcase} check-kernels"), record)?;
                        }
                    }
                    verify_batch::pin(model, AttnKernel::Rule, IndexKernel::Rule)?;
                    if a.check && !rows.contains(&1) && !chained {
                        let c = verify_batch::check(model, &copies, cm.comm, &inp)?;
                        let mut record = base.clone();
                        record["check"] = json!({
                            "max_abs_dlp": c.max_abs_dlp,
                            "max_abs_dlp_equal_targets": c.max_abs_dlp_equal,
                            "mean_abs_dlp_equal_targets": c.mean_abs_dlp_equal,
                            "equal_targets": c.equal_targets as f64 / c.rows as f64,
                            "bitwise_streams": c.bitwise_streams,
                        });
                        sink.case(&format!("{case} check"), record)?;
                    }
                }
            }
        }
    }
    verify_batch::pin_head(model, RaggedHeadArg::Rule.kernel())?;
    verify_batch::pin_projections(model, ProjKernel::Rule)?;
    Ok(())
}

/// A part of the batched verify alone, blocking (`measure`), from clones of the pristine `copies`: the trunk, the head
/// on the trunk evaluated once beforehand, or a part of the attention core on inputs built once beforehand
/// (`verify_batch::core_inputs`, random tokens at the streams' positions). Returns the timings and the digest of the
/// first rep's outputs (the trunk's: its taps, which the ranks share).
fn part_case(
    model: &Model,
    copies: &[Cache],
    comm: &dyn Collective,
    inp: &Inputs,
    part: PartArg,
    c: &Common,
) -> Result<(Timings, [u8; 32])> {
    enum Prepared {
        Trunk,
        Head(verify_batch::Trunk),
        Core(verify_batch::CoreInputs, Core),
    }
    let prepared = match (part, part.core()) {
        (_, Some(core)) => {
            let ci = verify_batch::core_inputs(model, copies, &inp.rows(), 0x5eed)?;
            Prepared::Core(ci, core)
        }
        (PartArg::Head, _) => Prepared::Head(verify_batch::head_input(model, copies, comm, inp)?),
        _ => Prepared::Trunk,
    };
    let mut digest = None;
    let t = measure(comm, c, |_| {
        let outs = match &prepared {
            Prepared::Trunk => verify_batch::trunk(model, &mut copies.to_vec(), comm, inp)?,
            Prepared::Head(t) => verify_batch::head(model, t, comm, inp)?,
            Prepared::Core(ci, core) => verify_batch::core(model, ci, &mut copies.to_vec(), *core)?,
        };
        if digest.is_none() {
            eval(&outs.iter().collect::<Vec<_>>())?;
            let shared = match &prepared {
                Prepared::Trunk => &outs[..1],
                _ => &outs[..],
            };
            digest = Some(out_digest(shared)?);
        }
        Ok(outs)
    })?;
    Ok((t, digest.expect("at least one rep")))
}

/// One arm's reps of a [`cycle`].
struct Cycles {
    /// Wall: the verify, the read and the rollbacks.
    t: Timings,
    rollback_ms: Vec<f64>,
    /// Of the first rep's outputs.
    digest: [u8; 32],
}

/// The case's reps (`common.warmup` untimed, at least 1, then `common.reps` timed), each from clones of the pristine
/// `copies`: the verify (batched or the loop), the evaluation of every stream's outputs and the read of the packets,
/// then the rollbacks at `m`, built and evaluated. Every rep runs once on each of `arms`, in the order of its [`turn`];
/// returns their [`Cycles`], in `arms`' order, and leaves the first pinned.
fn cycle(
    model: &Model,
    copies: &[Cache],
    comm: &dyn Collective,
    blocks: &[(std::ops::Range<usize>, &Inputs)],
    (attn, arms): (AttnArg, &[Arm]),
    m: &[usize],
    c: &Common,
) -> Result<Vec<Cycles>> {
    let warmup = c.warmup.max(1);
    let none = |_: &Arm| Cycles {
        t: Timings {
            wall: Vec::with_capacity(c.reps),
            build: Vec::with_capacity(c.reps),
            build_cpu: Vec::with_capacity(c.reps),
            eval: Vec::with_capacity(c.reps),
            eval_cpu: Vec::with_capacity(c.reps),
            finite: true,
        },
        rollback_ms: Vec::with_capacity(c.reps),
        digest: [0; 32],
    };
    let mut runs: Vec<Cycles> = arms.iter().map(none).collect();
    let turns = (0..warmup + c.reps).flat_map(|i| turn(i, arms.len()).map(move |arm| (i, arm)));
    for (i, at) in turns {
        arms[at].pin(model)?;
        let Cycles {
            t,
            rollback_ms,
            digest,
        } = &mut runs[at];
        let mut caches = copies.to_vec();
        let b = Timer::start();
        let mut outs = Vec::new();
        let mut stashes = Vec::new();
        for (r, inp) in blocks {
            let out = match attn {
                AttnArg::Batched => verify_batch::block(model, &mut caches[r.clone()], comm, inp)?,
                AttnArg::Loop => {
                    verify_batch::loop_block(model, &mut caches[r.clone()], comm, inp)?
                }
            };
            outs.extend(out.outs);
            stashes.push(out.stashes);
        }
        let (bw, bc) = (b.wall_ms(), b.cpu_ms());
        let e = Timer::start();
        eval(&outs.iter().collect::<Vec<_>>())?;
        for p in outs.iter().step_by(3) {
            p.to_vec::<i32>()?;
        }
        let (ew, ec) = (e.wall_ms(), e.cpu_ms());
        comm.check()?;
        let r = Timer::start();
        let mut arrays = Vec::new();
        for ((r, _), stash) in blocks.iter().zip(stashes) {
            arrays.extend(verify_batch::rollback(
                model,
                &mut caches[r.clone()],
                stash,
                &m[r.clone()],
            )?);
        }
        eval(&arrays.iter().collect::<Vec<_>>())?;
        let rw = r.wall_ms();
        if i == 0 {
            *digest = out_digest(&outs)?;
        }
        if i >= warmup {
            t.wall.push(bw + ew + rw);
            t.build.push(bw);
            t.build_cpu.push(bc);
            t.eval.push(ew);
            t.eval_cpu.push(ec);
            rollback_ms.push(rw);
        }
        if i + 1 == warmup + c.reps {
            t.finite = all_finite(&outs)?;
        }
    }
    arms[0].pin(model)?;
    Ok(runs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn batches_from_streams_rows_and_mixes() {
        let cli = Cli::try_parse_from([
            "probe",
            "--streams",
            "2,6",
            "--rows",
            "2,5",
            "--mix",
            "6,5,5,4,3,2",
            "--mix",
            "4,4",
        ])
        .unwrap();
        assert_eq!(
            batches(&cli.args).unwrap(),
            [
                vec![2, 2],
                vec![5, 5],
                vec![2; 6],
                vec![5; 6],
                vec![6, 5, 5, 4, 3, 2],
                vec![4, 4]
            ]
        );
        assert_eq!(label(&[6, 5, 1]), "6-5-1");
        let wide = Cli::try_parse_from(["probe", "--streams", "4,8", "--rows", "5"]).unwrap();
        assert_eq!(batches(&wide.args).unwrap(), [vec![5; 4]]);
        let too_wide = Cli::try_parse_from(["probe", "--mix", "8,8,8,8,1"]).unwrap();
        assert!(batches(&too_wide.args).is_err());
        let too_many = Cli::try_parse_from(["probe", "--streams", "9", "--rows", "1"]).unwrap();
        assert!(batches(&too_many.args).is_err());
        // `--chained`: up to two blocks, split as a serving call splits them.
        let two = Cli::try_parse_from([
            "probe",
            "--chained",
            "--streams",
            "8",
            "--rows",
            "5",
            "--mix",
            "6,6,6,6,6,6,6,6,1",
        ])
        .unwrap();
        assert_eq!(
            batches(&two.args).unwrap(),
            [vec![5; 8], vec![6, 6, 6, 6, 6, 6, 6, 6, 1]]
        );
        assert_eq!(block_ranges(&[6, 6, 6, 6, 6, 6, 6, 6, 1]), [0..5, 5..9]);
        assert_eq!(block_ranges(&[2; 12]), [0..8, 8..12]);
        assert_eq!(block_ranges(&[4; 8]).len(), 1);
        // three blocks, or a stream over one block's rows, are refused, with the reason
        for mix in ["32,32,1", "20,20,20", "33", "6,6,6,6,6,6,6,6,6,6,6"] {
            let bad = Cli::try_parse_from(["probe", "--chained", "--mix", mix]).unwrap();
            assert!(batches(&bad.args).is_err(), "{mix}");
        }
        let e = |mix| {
            let c = Cli::try_parse_from(["probe", "--chained", "--mix", mix]).unwrap();
            format!("{:#}", batches(&c.args).unwrap_err())
        };
        assert!(e("20,20,20").contains("3 blocks"), "{}", e("20,20,20"));
        assert!(e("33").contains("a stream of 33 rows"), "{}", e("33"));
        // 8 streams of 8 rows are two blocks; 9 of 7 rows are three (4 + 4 + 1): refused; 9 of 8 rows are over 64
        let two =
            Cli::try_parse_from(["probe", "--chained", "--streams", "8,9", "--rows", "8"]).unwrap();
        assert_eq!(batches(&two.args).unwrap(), [vec![8; 8]]);
        let nine =
            Cli::try_parse_from(["probe", "--chained", "--streams", "9", "--rows", "7"]).unwrap();
        assert!(format!("{:#}", batches(&nine.args).unwrap_err()).contains("3 blocks"));
        // without --chained a second block is refused too
        let one = Cli::try_parse_from(["probe", "--mix", "20,20"]).unwrap();
        assert!(format!("{:#}", batches(&one.args).unwrap_err()).contains("--chained"));
        let bad = Cli::try_parse_from(["probe", "--mix", "6,x"]).unwrap();
        assert!(batches(&bad.args).is_err());
        let d = Cli::try_parse_from(["probe"]).unwrap();
        assert!(batches(&d.args).unwrap().is_empty());
        assert_eq!(d.args.head, [HeadArg::Greedy]);
        assert_eq!(d.args.attn, [AttnArg::Batched]);
        assert_eq!(d.args.accepted, [AcceptedArg::All]);
        assert_eq!(d.args.part, [PartArg::All]);
        let p = Cli::try_parse_from(["probe", "--part", "all,trunk,head,core,window,attn,index"])
            .unwrap();
        assert_eq!(p.args.part.len(), 7);
        assert_eq!(
            p.args
                .part
                .iter()
                .filter_map(|p| p.core())
                .collect::<Vec<_>>(),
            [Core::All, Core::Window, Core::Attn, Core::Index]
        );
        assert!(Cli::try_parse_from(["probe", "--part", "bad"]).is_err());
        assert_eq!(
            kernel_pairs(&d.args),
            [(RaggedAttnArg::Rule, RaggedIndexArg::Rule)]
        );
        let k = Cli::try_parse_from([
            "probe",
            "--ragged-attn",
            "bq,mq",
            "--ragged-index",
            "native,ragged",
        ])
        .unwrap();
        assert_eq!(
            kernel_pairs(&k.args),
            [
                (RaggedAttnArg::Bq, RaggedIndexArg::Native),
                (RaggedAttnArg::Bq, RaggedIndexArg::Ragged),
                (RaggedAttnArg::Mq, RaggedIndexArg::Native),
                (RaggedAttnArg::Mq, RaggedIndexArg::Ragged)
            ]
        );
        assert!(Cli::try_parse_from(["probe", "--ragged-attn", "nax"]).is_err());
        assert_eq!(d.args.ragged_proj, [RaggedProjArg::Rule]);
        let p = Cli::try_parse_from(["probe", "--ragged-proj", "rule,tiles"]).unwrap();
        assert_eq!(
            p.args.ragged_proj,
            [RaggedProjArg::Rule, RaggedProjArg::Tiles]
        );
        let orders = |n: usize| {
            (0..2 * n)
                .map(|i| turn(i, n).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        assert_eq!(orders(1), [[0], [0]]);
        assert_eq!(orders(2), [[0, 1], [1, 0], [1, 0], [0, 1]]);
        let mut three = orders(3);
        three.sort();
        three.dedup();
        assert_eq!(three.len(), 6, "every order of three arms");
        let two = paired(&[3.0, 5.0], &[1.0, 1.0]);
        assert_eq!(
            (&two["mean_ms"], &two["each_ms"]),
            (&json!(3.0), &json!([2.0, 4.0]))
        );
        assert!((two["half95_ms"].as_f64().unwrap() - 1.96).abs() < 1e-9);
        assert!(paired(&[2.0], &[1.0])["half95_ms"].is_null());
        assert_eq!(
            (
                AcceptedArg::All.m(5),
                AcceptedArg::One.m(5),
                AcceptedArg::One.m(1)
            ),
            (4, 1, 0)
        );
    }

    #[test]
    fn arms_vary_the_projections_or_the_head() {
        let of = |v: &[&str]| -> Result<Vec<(&str, &str)>> {
            let cli = Cli::try_parse_from(std::iter::once(&"probe").chain(v)).unwrap();
            let label = |a: &Arm| (a.proj.label(), a.head.label());
            Ok(arms(&cli.args)?.iter().map(label).collect())
        };
        assert_eq!(of(&[]).unwrap(), [("rule", "rule")]);
        assert_eq!(
            of(&["--ragged-head", "rule,rows"]).unwrap(),
            [("rule", "rule"), ("rule", "rows")]
        );
        assert_eq!(
            of(&["--ragged-proj", "rule,tiles"]).unwrap(),
            [("rule", "rule"), ("tiles", "rule")]
        );
        assert_eq!(of(&["--part", "head,core"]).unwrap().len(), 1);
        for bad in [
            &["--ragged-proj", "rule,tiles", "--ragged-head", "rule,rows"][..],
            &["--ragged-head", "rule,rows", "--part", "head"],
            &["--ragged-head", "rule,rows", "--attn", "batched,loop"],
            &["--ragged-proj", "rule,tiles", "--part", "all,head"],
        ] {
            assert!(of(bad).is_err(), "{bad:?}");
        }
    }
}
