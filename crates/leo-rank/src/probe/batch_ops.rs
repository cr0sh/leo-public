//! `probe batch-ops`: `probe decode-ops` for a batched DSpark call, or for a plain step of several streams (`--decode
//! plain`). Replays the streams of one workload set to a call, snapshots it, cuts blocks of several verify rows and draft rows
//! from that one snapshot (of a step: of several streams, or on other kernels), and interleaves the arms of all of them
//! (docs/ops.md, "Decode operator profile").
//!
//! The records are `decode-ops`'s, with the block they belong to: `cut` (its names on the command line), `n` (verify rows),
//! `widths` and `depths` (verify rows and next draft rows per stream), `draft_rows`. Besides: `snapshot` (the streams and the
//! replayed calls per stream as [depth, R, accepted, draft rows]), `routes` (the experts of one layer or draft stage),
//! `closure` and `moe_subset`.
//!
//! A plain step's have the pass `step`, a row per stream, no drafts, `kernels` (`rule`, `native`, `slots`, `grouped`) and
//! `completing`: how many streams' tokens complete a compressed row on the layers that pool two. Their `snapshot` has `same`:
//! the blocks asked for that are another one, which alone was run, by `cut`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use leo_engine::sampling::{rng, uniform};
use leo_engine::timeline::TickTrace;
use leo_engine::{RowPick, SamplingParams, SpecRow, StepModel};
use leo_model::Model;
use leo_model::dspark::Cycle;
use leo_model::probe::arms::{self, Arm, Dispatch, select};
use leo_model::probe::batch::{Force, Moe, Proj};
use leo_model::probe::cycle_batch::{
    BatchBlock, BatchSnapshot, MAX_BATCH_ROWS, Next, grows, next, routes,
};
use leo_model::probe::moe_subsets;
use leo_model::probe::step_batch::{StepBlock, StepSnapshot};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::Sink;
use super::decode_ops::{
    Block, Case, Group, Kind, LeadIn, Limits, On, Recorded, Schedule, Selection, Work, agree,
    catalog, controls_for, ends, fields, fingerprints, prefill, prepare, warm,
};
use crate::rank::{
    DEFAULT_SERVE_MODE, LazyPick, Mode, Rank, RankCache, RankModel, RankSpec, batch_picks,
};

/// How the streams decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Decode {
    Dspark,
    Plain,
}

impl Decode {
    fn mode(self) -> Mode {
        match self {
            Self::Dspark => DEFAULT_SERVE_MODE,
            Self::Plain => Mode::Plain,
        }
    }
}

/// The kernels of a plain step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, ValueEnum)]
enum Kernels {
    /// Production's for its rows.
    Rule,
    /// The ragged verify's projections on the tensor unit.
    Native,
    /// The routed experts slot by slot at any rows.
    Slots,
    /// The routed experts grouped by expert at any rows.
    Grouped,
}

impl Kernels {
    fn force(self) -> Force {
        let (proj, moe) = match self {
            Self::Rule => (None, None),
            Self::Native => (Some(Proj::Native), None),
            Self::Slots => (None, Some(Moe::Slots)),
            Self::Grouped => (None, Some(Moe::Grouped)),
        };
        Force {
            proj,
            moe,
            ..Force::default()
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Rule => "rule",
            Self::Native => "native",
            Self::Slots => "slots",
            Self::Grouped => "grouped",
        }
    }

    /// The name of its block of `n` streams.
    fn cut(self, n: usize) -> String {
        match self {
            Self::Rule => n.to_string(),
            _ => format!("{n}+{}", self.name()),
        }
    }
}

/// Verify rows per stream, widest first: they go to the streams in the order of their uncapped rows.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Widths(Vec<usize>);

impl std::str::FromStr for Widths {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        let mut widths = s
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()?;
        ensure!(widths.iter().all(|&w| w >= 1), "a stream without rows");
        widths.sort_unstable_by(|a, b| b.cmp(a));
        Ok(Self(widths))
    }
}

impl Widths {
    /// Per stream; None when some stream has fewer rows than its share.
    fn on(&self, uncapped: &[usize]) -> Option<Vec<usize>> {
        let mut order: Vec<_> = (0..uncapped.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(uncapped[i]));
        let mut out = vec![0; uncapped.len()];
        for (&i, &w) in order.iter().zip(&self.0) {
            out[i] = w;
        }
        let fits = self.0.len() == uncapped.len() && out.iter().zip(uncapped).all(|(w, u)| w <= u);
        fits.then_some(out)
    }

    fn label(&self) -> String {
        let widths: Vec<_> = self.0.iter().map(usize::to_string).collect();
        widths.join("-")
    }
}

#[derive(clap::Args, Clone)]
pub struct Args {
    /// Cases of `tools/batch-decode-profile.py workload`.
    #[arg(long)]
    workload: PathBuf,
    /// The set whose streams to replay together.
    #[arg(long)]
    set: String,
    /// A DSpark call, or a plain step.
    #[arg(long, value_enum, default_value = "dspark")]
    decode: Decode,
    /// Each request's max_tokens, as the client sends it.
    #[arg(long, default_value_t = 768)]
    cap: u32,
    /// Snapshot the first call from this one on (0: the call in which all join; plain: the first step of all) that has the
    /// wanted rows, a prepared draft for every stream, and no growing cache buffer.
    #[arg(long, default_value_t = 40)]
    min_cycle: usize,
    /// Give up after this call.
    #[arg(long, default_value_t = 240)]
    max_cycle: usize,
    /// Verify rows of the blocks to cut, by production's rule for its cap (default without `--widths`: the live call's).
    /// Plain: how many of the streams, the first of the set (default: all).
    #[arg(long, value_delimiter = ',')]
    rows: Vec<usize>,
    /// The kernels of a plain step: one block for each, at each of `--rows`.
    #[arg(long, value_enum, value_delimiter = ',', default_value = "rule")]
    kernels: Vec<Kernels>,
    /// Verify rows per stream of one more block, such as 6,6,5,4,4,3,2,2; the widest go to the widest streams. Repeatable.
    #[arg(long)]
    widths: Vec<Widths>,
    #[arg(long, value_delimiter = ',', default_value = "verify")]
    passes: Vec<Block>,
    /// Rows of the draft passes: as many streams at the full depth as that takes, those with the deepest next drafts first,
    /// the others at one (default: the streams' own next depths).
    #[arg(long, value_delimiter = ',')]
    draft_rows: Vec<usize>,
    /// Verify rows of the blocks that the draft passes follow (default: the live call's).
    #[arg(long, value_delimiter = ',')]
    draft_on: Vec<usize>,
    /// Besides the `--group`s, disjoint sets that hold a whole block, and `union`: all of these together. A `closure` record
    /// names what they miss.
    #[arg(long)]
    closure: bool,
    /// `union` twice more, with a second, empty dispatch for every copy: before it, or beside it.
    #[arg(long, requires = "closure")]
    twice: bool,
    #[command(flatten)]
    select: Selection,
    #[command(flatten)]
    schedule: Schedule,
}

impl Args {
    /// Refuse what means nothing for the decode.
    fn check(&self) -> Result<()> {
        self.select.check()?;
        let one = |k: &Kind| matches!(k, Kind::Limits | Kind::Fold | Kind::Lean | Kind::LeanBound);
        ensure!(
            self.schedule.cycle_blocks == 0 && !self.select.arms.iter().any(one),
            "limits, fold, lean and --cycle-blocks take one stream"
        );
        match self.decode {
            Decode::Dspark => ensure!(
                self.kernels == [Kernels::Rule],
                "--kernels takes --decode plain"
            ),
            Decode::Plain => ensure!(
                self.widths.is_empty()
                    && self.passes == [Block::Verify]
                    && self.draft_rows.is_empty()
                    && self.draft_on.is_empty()
                    && !self.select.arms.contains(&Kind::MoeSubsets),
                "--widths, --passes, --draft-rows, --draft-on and moe-subsets take --decode dspark"
            ),
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct Workload {
    id: String,
    set: String,
    /// The place in the cohort; none for the request that fills the prefix cache.
    arrival: Option<usize>,
    seed: u64,
    content: String,
}

struct Request {
    id: String,
    prompt: Vec<u32>,
    params: SamplingParams,
}

fn requests(rank: &Rank, a: &Args) -> Result<Vec<Request>> {
    let mut cases = Vec::new();
    for line in BufReader::new(File::open(&a.workload)?).lines() {
        let case: Workload = serde_json::from_str(&line?)?;
        if let (true, Some(arrival)) = (case.set == a.set, case.arrival) {
            cases.push((arrival, case));
        }
    }
    cases.sort_by_key(|(arrival, _)| *arrival);
    ensure!(!cases.is_empty(), "no set {:?} in the workload", a.set);
    let requests = cases.into_iter().map(|(_, case)| {
        let (prompt, params) = prepare(
            &rank.env.model_dir,
            &rank.model.cfg,
            &case.content,
            case.seed,
            a.cap,
        )?;
        Ok(Request {
            id: case.id,
            prompt,
            params,
        })
    });
    requests.collect()
}

/// Every request prefilled, then its stream by `join` from its last prompt token. What all prompts begin with is prefilled
/// once, in whole chunks: the chunks after it are then the ones each prompt has alone.
fn joined<S>(
    model: &mut RankModel<'_>,
    requests: &[Request],
    join: impl Fn(&mut RankModel<'_>, &Request, u32, RankCache) -> Result<S>,
) -> Result<Vec<S>> {
    let first = &requests[0].prompt;
    let shortest = requests.iter().map(|r| r.prompt.len() - 1).min();
    let same = (0..shortest.unwrap_or(0))
        .take_while(|&i| requests.iter().all(|r| r.prompt[i] == first[i]))
        .count();
    let shared = same - same % model.chunk_tokens();
    let mut base = model.new_cache()?;
    prefill(model, &first[..shared], &mut base)?;
    let mut streams = Vec::with_capacity(requests.len());
    for (i, r) in requests.iter().enumerate() {
        let mut cache = base.clone();
        let (&input, prefix) = r.prompt.split_last().context("empty prompt")?;
        prefill(model, &prefix[shared..], &mut cache)?;
        model.set_request(i as u64 + 1);
        streams.push(join(model, r, input, cache)?);
    }
    Ok(streams)
}

struct Stream {
    spec: RankSpec,
    cache: RankCache,
    left: usize,
    ends: Vec<u32>,
}

/// The live streams of one batched group.
struct Replay<'a> {
    model: RankModel<'a>,
    streams: Vec<Stream>,
}

impl<'a> Replay<'a> {
    fn start(mut model: RankModel<'a>, requests: &[Request]) -> Result<Self> {
        let streams = joined(&mut model, requests, |model, r, input, mut cache| {
            let spec = model.spec_join(input, &mut cache, &r.params)?;
            Ok(Stream {
                spec: spec.context("DSpark required")?,
                cache,
                left: r.params.max_tokens as usize,
                ends: ends(model, &r.params),
            })
        })?;
        Ok(Self { model, streams })
    }

    /// One batched call; false, and no call, once a stream has ended.
    fn step(&mut self) -> Result<bool> {
        if self.streams.iter().any(|s| s.left == 0) {
            return Ok(false);
        }
        let ends: Vec<_> = self.streams.iter().map(|s| s.ends.clone()).collect();
        let stops: Vec<_> = ends
            .iter()
            .map(|ends| move |t: u32| ends.contains(&t))
            .collect();
        let mut rows: Vec<_> = self
            .streams
            .iter_mut()
            .zip(&stops)
            .map(|(s, stop)| SpecRow {
                spec: &mut s.spec,
                cache: &mut s.cache,
                max_emit: s.left,
                stop,
            })
            .collect();
        let out = self
            .model
            .spec_step_batch(&mut rows, TickTrace::new(None, 0))?;
        for (s, tokens) in self.streams.iter_mut().zip(out) {
            s.left -= tokens.len();
            if tokens.iter().any(|(t, _)| s.ends.contains(t)) {
                s.left = 0;
            }
        }
        Ok(true)
    }

    fn calls(&self) -> usize {
        self.streams[0].spec.records().len()
    }

    fn state(&self) -> (Vec<&Cycle>, Vec<&leo_model::Cache>) {
        let streams = self.streams.iter();
        streams.map(|s| (s.spec.cycle(), &s.cache.cache)).unzip()
    }

    /// The last call's [depth, R, accepted, draft rows] per stream.
    fn last(&self) -> Result<Vec<[usize; 4]>> {
        let last = |s: &Stream| Some(fields(s.spec.records().last()?));
        let streams = self.streams.iter().map(last);
        streams.collect::<Option<_>>().context("no call yet")
    }

    /// Snapshot the wanted call, then run it too: its rows must be what the snapshot says.
    fn select(&mut self, model: &Model, a: &Args) -> Result<(BatchSnapshot, Next)> {
        let need = a.rows.iter().chain(&a.draft_on).max().map_or(0, |n| *n);
        let mut passed = BTreeMap::<&str, usize>::new();
        let mut most = 0;
        while self.calls() <= a.max_cycle && self.streams.iter().all(|s| s.left > 0) {
            if self.calls() >= a.min_cycle {
                let (cycles, caches) = self.state();
                let found = next(&cycles, model, &caches)?;
                let rows = found.widths.iter().sum::<usize>();
                most = most.max(rows);
                let lacks = if rows < need {
                    "too few rows"
                } else if a.widths.iter().any(|w| w.on(&found.widths).is_none()) {
                    "streams narrower than --widths"
                } else if found.unprepared > 0 {
                    "a stream without a prepared draft"
                } else if found.grows > 0 {
                    "a growing cache buffer"
                } else {
                    let snap = BatchSnapshot::take(&cycles, model, &caches)?;
                    ensure!(self.step()?, "a stream ended before the snapshot's call");
                    let ran: Vec<_> = self.last()?.iter().map(|r| r[1]).collect();
                    ensure!(
                        ran == snap.widths_within(MAX_BATCH_ROWS),
                        "the live call ran {ran:?} rows, not the snapshot's"
                    );
                    return Ok((snap, found));
                };
                *passed.entry(lacks).or_default() += 1;
            }
            self.step()?;
        }
        bail!(
            "no call to snapshot from {} to {} ({need} rows wanted, at most {most} seen): {passed:?}",
            a.min_cycle,
            self.calls()
        )
    }
}

/// One stream that decodes plainly.
struct PlainStream {
    params: SamplingParams,
    /// Its random stream, a draw a token.
    uniforms: Box<dyn FnMut() -> f32>,
    cache: RankCache,
    /// Its last token, which its next step takes, and the token's logprob.
    pick: LazyPick,
    last: (u32, f32),
    left: usize,
    ends: Vec<u32>,
}

impl PlainStream {
    /// The next token's draw.
    fn draw(&mut self) -> RowPick {
        RowPick::Sampled {
            temperature: self.params.temperature,
            top_p: self.params.top_p,
            u: (self.uniforms)(),
        }
    }

    fn ended(&self) -> bool {
        self.left == 0 || self.ends.contains(&self.last.0)
    }
}

/// The live streams of one batch that decodes plainly.
struct Plain<'a> {
    model: RankModel<'a>,
    streams: Vec<PlainStream>,
    /// The next step's draws.
    draws: Vec<RowPick>,
    /// The steps so far.
    steps: usize,
}

impl<'a> Plain<'a> {
    fn start(mut model: RankModel<'a>, requests: &[Request]) -> Result<Self> {
        let mut streams = joined(&mut model, requests, |model, r, input, mut cache| {
            let logits = model.decode(input, &mut cache)?;
            let mut rng = rng(r.params.seed);
            let mut uniforms: Box<dyn FnMut() -> f32> = Box::new(move || uniform(&mut rng));
            let (t, top_p) = (r.params.temperature, r.params.top_p);
            let pick = model.sample_lazy(&logits, t, top_p, uniforms())?;
            Ok(PlainStream {
                params: r.params.clone(),
                uniforms,
                cache,
                last: pick.read()?,
                pick,
                left: r.params.max_tokens as usize - 1,
                ends: ends(model, &r.params),
            })
        })?;
        let draws = streams.iter_mut().map(PlainStream::draw).collect();
        Ok(Self {
            model,
            streams,
            draws,
            steps: 0,
        })
    }

    /// One step of all streams.
    fn step(&mut self) -> Result<()> {
        let (inputs, mut caches): (Vec<_>, Vec<_>) = self
            .streams
            .iter_mut()
            .map(|s| (&s.pick, &mut s.cache))
            .unzip();
        let off = TickTrace::new(None, 0);
        let picks = self
            .model
            .decode_batch(&inputs, &mut caches, &self.draws, None, off)?;
        for (s, pick) in self.streams.iter_mut().zip(picks) {
            (s.last, s.pick) = (pick.read()?, pick);
            s.left -= 1;
        }
        self.draws = self.streams.iter_mut().map(PlainStream::draw).collect();
        self.steps += 1;
        Ok(())
    }

    /// Snapshot the wanted step, then run it too: the snapshot's must pick what it picks.
    fn select(&mut self, on: On<'_>, a: &Args) -> Result<StepSnapshot> {
        let mut grown = 0;
        while self.steps <= a.max_cycle && !self.streams.iter().any(PlainStream::ended) {
            if self.steps >= a.min_cycle {
                let caches: Vec<_> = self.streams.iter().map(|s| &s.cache.cache).collect();
                if grows(&caches, &vec![1; caches.len()])? == 0 {
                    let tokens: Vec<_> = self.streams.iter().map(|s| &s.pick.token).collect();
                    let draws = self.draws.clone();
                    let snap = StepSnapshot::take(&tokens, &caches, move |logits| {
                        let (n, v) = (logits.shape()[0] as usize, logits.shape()[1]);
                        let picks = batch_picks(logits, v, &draws[..n], &vec![0; n])?;
                        let own = |p: &LazyPick| p.arrays().into_iter().cloned().collect();
                        Ok(picks.iter().map(own).collect())
                    })?;
                    self.step()?;
                    let live: Vec<_> = self.streams.iter().map(|s| s.last).collect();
                    let all = snap.block(on.model, live.len(), Force::default())?;
                    let again = all.picks(on.model, on.comm)?;
                    ensure!(
                        again == live,
                        "the live step picked {live:?}, the snapshot's {again:?}"
                    );
                    return Ok(snap);
                }
                grown += 1;
            }
            self.step()?;
        }
        bail!(
            "no step to snapshot from {} to {}: {grown} would grow a cache buffer, then a stream ended or --max-cycle came",
            a.min_cycle,
            self.steps
        )
    }
}

/// One block to record: its pass, its rows and its names.
struct Cut<'a> {
    pass: Block,
    block: BatchBlock<'a>,
    names: Vec<String>,
}

/// The blocks of the command line, each once.
fn cuts<'a>(snap: &'a BatchSnapshot, a: &Args, deepest: usize) -> Result<Vec<Cut<'a>>> {
    let (uncapped, own) = snap.uncapped();
    let streams = uncapped.len();
    // An option left out stands for the live call's.
    let or_live = |rows: &[usize]| match rows {
        [] => vec![None],
        rows => rows.iter().copied().map(Some).collect::<Vec<_>>(),
    };
    let name = |rows: Option<usize>| rows.map_or("live".into(), |n| n.to_string());
    let widths = |rows: Option<usize>| {
        let rows = rows.unwrap_or(MAX_BATCH_ROWS);
        ensure!(
            (streams..=MAX_BATCH_ROWS).contains(&rows),
            "{rows} rows for {streams} streams"
        );
        Ok(snap.widths_within(rows))
    };
    let mut wanted = Vec::new();
    if a.passes.contains(&Block::Verify) {
        if !a.rows.is_empty() || a.widths.is_empty() {
            for rows in or_live(&a.rows) {
                wanted.push((Block::Verify, widths(rows)?, None, name(rows)));
            }
        }
        for w in &a.widths {
            let on = w.on(&uncapped).context("streams narrower than --widths")?;
            wanted.push((Block::Verify, on, None, w.label()));
        }
    }
    if a.passes.contains(&Block::Draft) {
        let mut order: Vec<_> = (0..streams).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(own[i]));
        let step = deepest - 1;
        for on in or_live(&a.draft_on) {
            for rows in or_live(&a.draft_rows) {
                let mut depths = own.clone();
                if let Some(n) = rows {
                    ensure!(
                        (streams..=streams * deepest).contains(&n) && (n - streams) % step == 0,
                        "{n} draft rows: {streams} streams at depth 1 or {deepest} give {streams} + {step} each"
                    );
                    for (at, &i) in order.iter().enumerate() {
                        depths[i] = if at < (n - streams) / step {
                            deepest
                        } else {
                            1
                        };
                    }
                }
                let name = format!("{}/{}", name(on), name(rows));
                wanted.push((Block::Draft, widths(on)?, Some(depths), name));
            }
        }
    }
    let mut cuts = Vec::<Cut<'a>>::new();
    for (pass, widths, depths, name) in wanted {
        let same = |c: &&mut Cut| {
            let depths = depths.as_ref().unwrap_or(&own);
            c.pass == pass && c.block.widths == widths && c.block.depths == *depths
        };
        match cuts.iter_mut().find(same) {
            Some(cut) => cut.names.push(name),
            None => cuts.push(Cut {
                pass,
                block: snap.block(&widths, depths.as_deref())?,
                names: vec![name],
            }),
        }
    }
    Ok(cuts)
}

fn object(tags: Value) -> Map<String, Value> {
    match tags {
        Value::Object(tags) => tags,
        _ => unreachable!(),
    }
}

impl Cut<'_> {
    fn tags(&self) -> Map<String, Value> {
        let b = &self.block;
        object(
            json!({"cut":self.names.join(","),"n":b.rows(),"streams":b.widths.len(),"widths":b.widths,
            "draft_rows":b.draft_rows(),"depths":b.depths}),
        )
    }
}

/// The plain steps of the command line, each once and as production's where it is that; and the names of the others, with
/// that of the block that they are.
#[allow(clippy::type_complexity)]
fn steps<'a>(
    snap: &'a StepSnapshot,
    model: &Model,
    a: &Args,
) -> Result<(Vec<(Kernels, StepBlock<'a>)>, BTreeMap<String, String>)> {
    let all = [snap.ids.len()];
    let rows = if a.rows.is_empty() { &all } else { &a.rows[..] };
    let kernels: BTreeSet<_> = a.kernels.iter().copied().collect();
    let mut out = Vec::<(Kernels, StepBlock<'a>)>::new();
    let mut same = BTreeMap::new();
    for &n in rows {
        for &k in &kernels {
            let block = snap.block(model, n, k.force())?;
            let mut known = None;
            for (has, b) in &out {
                if block.same(b)? {
                    known = Some(has.cut(n));
                }
            }
            match known {
                Some(cut) if cut == k.cut(n) => (),
                Some(cut) => {
                    same.insert(k.cut(n), cut);
                }
                None => out.push((k, block)),
            }
        }
    }
    Ok((out, same))
}

fn step_tags(kernels: Kernels, b: &StepBlock<'_>) -> Map<String, Value> {
    let (n, cut, kernels) = (b.streams, kernels.cut(b.streams), kernels.name());
    object(
        json!({"cut":cut,"n":n,"streams":n,"widths":vec![1; n],"draft_rows":0,"depths":[],
        "kernels":kernels,"completing":b.completing}),
    )
}

/// `--closure`: disjoint sets that together hold everything a verify or a plain step dispatches, and a draft pass.
const VERIFY_SETS: &[&str] = &[
    "mixes=@attn-mix.all,@ffn-mix.all,@attn-mid.all,@hc_post.all",
    // With the join of the query projection's chunks of rows, where it runs on the tiles.
    "inputs=@wq_a+wkv.all,@wq_b.all,@window.all,root:window,native:attention scores#q_all,native:attention scores#w,\
     native:attention scores#window_all,native:attention pv#q_all,native:attention pv#w,native:attention pv#window_all",
    "attention=attention scores,attention pv,attention merge,native:attention scores#pooled_all,\
     native:attention scores#ci_all,native:attention pv#pooled_all,native:attention pv#ci_all",
    "outputs=@wo_a.all,@wo_b.all",
    "moe-up=gate.all,moe plan.all,moe native_pack.all,shared up.all,routed up.all,moe up.all",
    "moe-down=routed down.all,shared down.all,moe combine.all,moe down.all",
    "tp=attn sum.all,ffn sum.all,engram sum",
    "index=@engram.all,@engram-sum.native,@index.all,@compressor.all,@index-keys.all,@index-query.all,@index-scores.all,\
     @index-select.all,@index-candidates.all,@kv-rows.all,draft_taps.all,root:pending-kv,root:pending-gate,\
     root:index-keys,root:history",
    "head=final norm.all,head pack.all,head.all,all_gather.all,@sampling.all",
];
const DRAFT_SETS: &[&str] = &[
    "committed=@committed.all",
    "stage-0=@stage-0.all",
    "stage-1=@stage-1.all",
    "stage-2=@stage-2.all",
    "head=@head.all",
    "draws=@draw.all,@outputs.all",
];

fn closure_sets(pass: Block, census: &[Dispatch]) -> Result<Vec<Group>> {
    let whole = match pass {
        Block::Verify | Block::Step => VERIFY_SETS,
        Block::Draft => DRAFT_SETS,
    };
    let whole = whole
        .iter()
        .map(|s| s.parse())
        .collect::<Result<Vec<_>>>()?;
    Ok(sets(&whole, census))
}

/// Whether `name`, with - for its spaces or not, is `op`: a command line may not hold spaces.
fn is(name: &str, op: &str) -> bool {
    name == op || op.contains(' ') && name == op.replace(' ', "-")
}

/// `groups` in the keys of one block's census, without what the block lacks. A member is an operator, a census key or @NAME
/// (the census's `role`, spaces as -, or its `stage`, or STAGE-PART), all with an optional LAYER: before it. NAME.native
/// stands for the working groups of MLX primitives that feed the calls instead of the calls, NAME.all for both.
fn sets(groups: &[Group], census: &[Dispatch]) -> Vec<Group> {
    let expand = |member: &String| -> Vec<String> {
        let (layer, name) = select(member);
        let (name, part) = name.split_once('.').unwrap_or((name, ""));
        let mut keys = Vec::new();
        for d in census.iter().filter(|d| layer.is_none_or(|l| l == d.layer)) {
            let mine = match name.strip_prefix('@') {
                Some(name) => {
                    let part = format!("{}-{}", d.stage, d.part);
                    d.role.replace(' ', "-") == name || d.stage == name || part == name
                }
                None => d.key == name || is(name, &d.op),
            };
            // What a root returns is its group's work: it has no call.
            let (root, feeds) = (d.kernel == "native", matches!(part, "native" | "all"));
            if mine && part != "native" && !root {
                keys.push(format!("{}:{}", d.layer, d.key));
            }
            for g in &d.groups {
                if mine && (root || feeds) && !g.views || g.key == name || is(name, &g.op) {
                    keys.push(format!("{}:{}", d.layer, g.key));
                }
            }
        }
        keys
    };
    let sets = groups.iter().map(|g| {
        let keys: BTreeSet<_> = g.keys.iter().flat_map(expand).collect();
        Group {
            name: g.name.clone(),
            keys: keys.into_iter().collect(),
        }
    });
    sets.filter(|g| !g.keys.is_empty()).collect()
}

/// The set of all of `sets`' members, and what works in the block but is in none (operators, with their calls), or in two.
fn union(sets: &[Group], census: &[Dispatch]) -> (Group, Value) {
    let mut members = BTreeMap::<&String, usize>::new();
    for key in sets.iter().flat_map(|g| &g.keys) {
        *members.entry(key).or_default() += 1;
    }
    let mut outside = BTreeMap::<&String, usize>::new();
    for d in census {
        let call = (d.kernel != "native").then_some((&d.key, &d.op));
        let groups = d
            .groups
            .iter()
            .filter(|g| !g.views)
            .map(|g| (&g.key, &g.op));
        for (key, op) in call.into_iter().chain(groups) {
            if !members.contains_key(&format!("{}:{key}", d.layer)) {
                *outside.entry(op).or_default() += 1;
            }
        }
    }
    let twice: Vec<_> = members
        .iter()
        .filter(|(_, n)| **n > 1)
        .map(|(k, _)| k)
        .collect();
    let row = json!({"sets":sets.iter().map(|g| &g.name).collect::<Vec<_>>(),"outside":outside,
        "twice":twice});
    let keys = members.keys().map(|k| (*k).clone()).collect();
    let name = "union".into();
    (Group { name, keys }, row)
}

/// The grouped MoE's chains on subsets of `cut`'s rows, with a `moe_subset` record of each: what a fit needs.
fn subset_cases(
    snap: &BatchSnapshot,
    pass: usize,
    cut: &Cut<'_>,
    block: &Recorded<'_>,
    sink: &mut Sink,
) -> Result<Vec<Case>> {
    let widths = &cut.block.widths;
    // Which of the block's rows production's rule keeps at `n` rows.
    let kept = |n: usize| -> Vec<usize> {
        let (mut at, mut rows) = (0, Vec::new());
        for (own, w) in snap.widths_within(n).into_iter().zip(widths) {
            rows.extend(at..at + own.min(*w));
            at += w;
        }
        rows
    };
    let trims = (widths.len()..cut.block.rows()).map(|n| (n, kept(n)));
    let trims = trims.filter(|(n, rows)| rows.len() == *n).collect();
    let mut cases = Vec::new();
    for c in moe_subsets::cases(block.graph.census(), |i| block.graph.captured(i), &trims)? {
        let row = json!({"arm":c.name,"key":c.key,"rows":c.rows,"layers":c.layers,"distinct":c.distinct,
            "passes":c.passes,"subset":c.subset});
        let row = block.row("moe_subset", row)?;
        sink.case(&format!("subset:{}:{}", c.name, c.key), row)?;
        cases.push(Case::new(
            pass,
            c.name,
            c.key,
            c.layers,
            Work::Control(c.chain),
        ));
    }
    Ok(cases)
}

pub fn run(rank: &Rank, a: &Args, sink: &mut Sink) -> Result<()> {
    let started = Instant::now();
    a.check()?;
    a.schedule.begin()?;
    let requests = requests(rank, a)?;
    let inputs: Vec<_> = requests
        .iter()
        .map(|r| (&r.id, &r.prompt, &r.params))
        .collect();
    agree(&rank.tp, serde_json::to_vec(&inputs)?, "replay inputs")?;
    let model = rank.decode_model(a.decode.mode(), &[])?.with_capture();
    ensure!(
        (2..=model.max_batch()).contains(&requests.len()),
        "a batched call of {} streams",
        requests.len()
    );
    let on = On {
        model: &rank.model,
        draft: rank.draft.as_ref().context("missing draft")?,
        comm: &rank.tp,
    };
    let run = Run {
        on,
        a,
        started,
        requests: &requests,
        served: Limits::served()?,
    };
    run.measure(model, sink)
}

/// What a run has before its prefill.
struct Run<'a> {
    on: On<'a>,
    a: &'a Args,
    started: Instant,
    requests: &'a [Request],
    served: Limits,
}

impl Run<'_> {
    /// Replay the streams, snapshot them and run the rounds.
    fn measure(&self, model: RankModel<'_>, sink: &mut Sink) -> Result<()> {
        match self.a.decode {
            Decode::Dspark => self.call(Replay::start(model, self.requests)?, sink),
            Decode::Plain => self.step(Plain::start(model, self.requests)?, sink),
        }
    }

    /// The blocks of a DSpark call.
    fn call(&self, mut replay: Replay<'_>, sink: &mut Sink) -> Result<()> {
        let Self { on, a, .. } = self;
        let (snap, found) = replay.select(on.model, a)?;
        let records = |s: &Stream| s.spec.records().iter().map(fields).collect();
        let trace: Vec<Vec<_>> = replay.streams.iter().map(records).collect();
        let taken = serde_json::to_vec(&(&trace, &snap.ids, &snap.positions))?;
        agree(on.comm, taken, "snapshot")?;
        let cuts = cuts(&snap, a, on.draft.dc.dspark_block_size)?;
        let planned = cuts.iter().map(|c| (c.pass, (&c.block).into(), c.tags()));
        let (blocks, mut cases) = self.record(planned.collect(), sink)?;
        if a.select.arms.contains(&Kind::MoeSubsets) {
            let verify = cuts
                .iter()
                .enumerate()
                .filter(|(_, c)| c.pass == Block::Verify);
            let (pass, cut) = verify
                .max_by_key(|(i, c)| (c.block.rows(), std::cmp::Reverse(*i)))
                .context("--arms moe-subsets needs a verify block")?;
            cases.extend(subset_cases(&snap, pass, cut, &blocks[pass], sink)?);
        }
        let own = json!({"decode":"dspark","cycle":trace[0].len()-1,"pos":snap.positions,"ids":snap.ids,
            "uncapped":found.widths,"live":snap.widths_within(MAX_BATCH_ROWS),"depth":found.depths,
            "next_depth":found.next_depths,"replay_trace":trace});
        self.rounds(blocks, cases, own, sink)
    }

    /// The blocks of a plain step.
    fn step(&self, mut plain: Plain<'_>, sink: &mut Sink) -> Result<()> {
        let Self { on, a, .. } = self;
        let snap = plain.select(*on, a)?;
        let step = plain.steps - 1;
        let taken = serde_json::to_vec(&(step, &snap.ids, &snap.positions))?;
        agree(on.comm, taken, "snapshot")?;
        let (steps, same) = steps(&snap, on.model, a)?;
        let planned = steps
            .iter()
            .map(|(k, b)| (Block::Step, b.into(), step_tags(*k, b)));
        let (blocks, cases) = self.record(planned.collect(), sink)?;
        let own =
            json!({"decode":"plain","cycle":step,"pos":snap.positions,"ids":snap.ids,"same":same});
        self.rounds(blocks, cases, own, sink)
    }

    /// Record the blocks, and the cases of the chosen arms on them.
    fn record<'b>(
        &'b self,
        planned: Vec<(Block, arms::Block<'b>, Map<String, Value>)>,
        sink: &mut Sink,
    ) -> Result<(Vec<Recorded<'b>>, Vec<Case>)> {
        let Self { on, a, .. } = self;
        let units = a.select.arms.contains(&Kind::SumUnit);
        let (mut blocks, mut cases) = (Vec::new(), Vec::new());
        for (i, (pass, block, tags)) in planned.into_iter().enumerate() {
            let recorded = Recorded::new(*on, block, pass, tags, units, sink)?;
            for r in routes(on.model, on.draft, block, on.comm, pass.pass())? {
                let row = recorded.row("routes", serde_json::to_value(&r)?)?;
                sink.quiet(&format!("routes:{i}:{}:{:?}", r.layer, r.ids), row)?;
            }
            let census = recorded.graph.census();
            let mut groups = sets(&a.select.groups, census);
            if a.closure {
                let whole = closure_sets(pass, census)?;
                let (all, row) = union(&whole, census);
                for (key, beside) in [("before", false), ("beside", true)] {
                    if a.twice {
                        let keys = all.keys.clone();
                        let arm = Work::Graph(Arm::Twice { keys, beside });
                        cases.push(Case::new(i, "twice", key.into(), vec![], arm));
                    }
                }
                groups.extend(whole);
                groups.push(all);
                sink.case(&format!("closure:{i}"), recorded.row("closure", row)?)?;
            }
            let named = |k: &String| {
                let op = census.iter().map(|d| &d.op).find(|op| is(k, op));
                op.unwrap_or(k).clone()
            };
            let select = Selection {
                groups,
                keys: a.select.keys.iter().map(named).collect(),
                by_operator: true,
                ..a.select.clone()
            };
            cases.extend(catalog(&select, &[], &[], i, pass, census));
            cases.extend(controls_for(&select, i, &recorded.graph)?);
            blocks.push(recorded);
        }
        Ok((blocks, cases))
    }

    /// The `snapshot` record, with its `own` fields, and the rounds of `cases`.
    fn rounds(
        &self,
        mut blocks: Vec<Recorded<'_>>,
        mut cases: Vec<Case>,
        own: Value,
        sink: &mut Sink,
    ) -> Result<()> {
        let (model, requests, schedule) = (self.on.model, self.requests, &self.a.schedule);
        let lead = LeadIn::new(self.on.comm, model.cfg.dim())?;
        let first = blocks.first().context("no block to run")?;
        cases.extend(fingerprints(&first.graph)?);
        let of = |f: fn(&Request) -> Value| requests.iter().map(f).collect::<Vec<_>>();
        let mut row = object(
            json!({"kind":"snapshot","set":self.a.set,"cases":of(|r| json!(r.id)),
            "seeds":of(|r| json!(r.params.seed)),"prompt_tokens":of(|r| json!(r.prompt.len())),"cap":self.a.cap,
            "rounds":schedule.rounds(),"reverse":schedule.reverse,"mlx_active_bytes":leo_mlx::memory::active(),
            "prepared_s":self.started.elapsed().as_secs()}),
        );
        row.extend(object(own));
        sink.case("snapshot", row.into())?;
        let cases = warm(cases, &mut blocks, &lead, model, sink)?;
        schedule.run(
            self.started,
            cases,
            &mut blocks,
            &lead,
            model,
            requests[0].params.seed,
            self.served,
            sink,
            &mut |_, _, _| Ok(()),
        )
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::super::decode_ops::tests::{Twins, fixture};
    use super::*;
    use crate::rank::{decode_model, decode_params};

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    /// [`records_at`] of `streams` streams past the length from which every layer scores its keys.
    fn records(streams: u32, args: &str) -> Result<Vec<Value>> {
        records_at(&(1030..1030 + streams).collect::<Vec<_>>(), args)
    }

    /// Prefill, replay and snapshot of streams with prompts of `tokens` tokens, then the rounds of `args`: what the file holds.
    fn records_at(tokens: &[u32], args: &str) -> Result<Vec<Value>> {
        records_of(tokens, args, |run, model, sink| run.measure(model, sink))
    }

    /// What the file holds after `measure` on streams with prompts of `tokens` tokens.
    fn records_of(
        tokens: &[u32],
        args: &str,
        measure: impl FnOnce(&Run<'_>, RankModel<'_>, &mut Sink) -> Result<()>,
    ) -> Result<Vec<Value>> {
        let _guard = leo_mlx::test::gpu_lock();
        let (m, mut d, _) = fixture()?;
        let comm = Twins::new(1);
        let args = format!("batch-ops --workload cases --set short --min-cycle 2 {args}");
        let a = Cli::parse_from(args.split(' ')).args;
        a.check()?;
        // Nine rows run the projections and the head on the tensor unit, as in every launch that qualifies.
        let wide = a.widths.iter().any(|w| w.0.iter().sum::<usize>() >= 9);
        if tokens.len() >= 5 || wide || a.kernels.contains(&Kernels::Native) {
            ensure!(m.qualify_tensor_unit(Some(&mut d), &comm)?, "not on it");
        }
        let requests: Vec<_> = (0..)
            .zip(tokens)
            .map(|(i, &n)| {
                let mut params = decode_params(1.0, 0.95, 25100 + i);
                params.max_tokens = a.cap.min(64);
                Request {
                    id: format!("short-{i}"),
                    prompt: (0..n).collect(),
                    params,
                }
            })
            .collect();
        let model = decode_model(&m, &comm, Some(&d), a.decode.mode(), &[])?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("records");
        let mut sink = Sink::create(&path, "batch-ops", 1)?;
        let on = On {
            model: &m,
            draft: &d,
            comm: &comm,
        };
        let run = Run {
            on,
            a: &a,
            started: Instant::now(),
            requests: &requests,
            served: "32:512".parse()?,
        };
        measure(&run, model, &mut sink)?;
        sink.finish()?;
        let rows = std::fs::read_to_string(path)?
            .lines()
            .map(serde_json::from_str::<Value>)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    fn of<'a>(rows: &'a [Value], kind: &str) -> Vec<&'a Value> {
        rows.iter().filter(|r| r["kind"] == kind).collect()
    }

    /// Whether `arm` ran on `key`.
    fn has(rows: &[Value], arm: &str, key: &str) -> bool {
        let is = |r: &&&Value| r["arm"] == arm && r["key"] == key;
        of(rows, "time").iter().any(|r| is(&r))
    }

    fn refused(rows: &[Value]) -> Vec<(&Value, &Value)> {
        let rows = of(rows, "unsupported").into_iter();
        rows.map(|r| (&r["arm"], &r["key"])).collect()
    }

    /// The closure sets of every block hold each operator and working group once.
    fn closed(rows: &[Value]) {
        let closures = of(rows, "closure");
        assert!(!closures.is_empty());
        for c in closures {
            assert_eq!(
                (&c["outside"], &c["twice"]),
                (&json!({}), &json!([])),
                "{}",
                c["cut"]
            );
        }
    }

    #[test]
    fn records_of_a_small_run() -> Result<()> {
        let rows = records(
            2,
            "--rows 4 --widths 2,2 --keys routed-up --rounds 1 --arms full,loo,iso-links,moe-subsets",
        )?;
        // Four rows of two streams are the widths 2,2: one block with both names.
        let timed = of(&rows, "time");
        assert!(timed.iter().all(|r| r["cut"] == "4,2-2" && r["n"] == 4));
        assert_eq!(timed.iter().filter(|r| r["arm"] == "full").count(), 1);
        assert!(has(&rows, "loo", "routed up") && has(&rows, "iso-links", "routed up"));
        assert_eq!(of(&rows, "routes").len(), 40);
        let subsets = of(&rows, "moe_subset");
        assert!(!subsets.is_empty());
        for s in subsets {
            let (arm, key) = (s["arm"].as_str().unwrap(), s["key"].as_str().unwrap());
            assert!(has(&rows, arm, key), "{s}");
        }
        Ok(())
    }

    /// A plain step of three streams and of the first two.
    #[test]
    fn records_of_a_plain_step() -> Result<()> {
        let rows = records(
            3,
            "--decode plain --rows 3,2 --keys routed-up --rounds 1 --arms full,loo,merge",
        )?;
        assert_eq!(refused(&rows), []);
        let timed = of(&rows, "time");
        let full: Vec<_> = timed.iter().filter(|r| r["arm"] == "full").collect();
        assert_eq!(full.len(), 2);
        for (r, n) in full.iter().zip([3, 2]) {
            assert_eq!(r["pass"], "step");
            assert_eq!(
                (&r["cut"], &r["kernels"]),
                (&json!(n.to_string()), &json!("rule"))
            );
            assert_eq!((&r["n"], &r["widths"]), (&json!(n), &json!(vec![1; n])));
        }
        assert!(has(&rows, "loo", "routed up"));
        for arm in ["separate", "merge", "merge-pad"] {
            assert!(has(&rows, arm, "moe plan+routed up"), "{arm}");
        }
        assert_eq!(of(&rows, "routes").len(), 80);
        assert_eq!(of(&rows, "snapshot")[0]["decode"], "plain");
        Ok(())
    }

    /// A plain step on the forced kernels too: the records say which is which.
    #[test]
    fn records_of_forced_kernels() -> Result<()> {
        let rows = records(
            2,
            "--decode plain --kernels grouped,slots,native,rule --rounds 1 --arms full",
        )?;
        assert_eq!(refused(&rows), []);
        let kernels = |cut: &str| -> BTreeSet<&str> {
            let mine = of(&rows, "census").into_iter().filter(|r| r["cut"] == cut);
            mine.map(|r| r["kernel"].as_str().unwrap()).collect()
        };
        assert!(kernels("2+native").contains("leo_native_wqb_rope"));
        assert!(!kernels("2").contains("leo_native_wqb_rope"));
        assert!(kernels("2+grouped").contains("leo_moe_grouped_up"));
        assert!(!kernels("2").contains("leo_moe_grouped_up"));
        // Two rows take the routed experts slot by slot anyway.
        assert!(kernels("2+slots").is_empty());
        let same = &of(&rows, "snapshot")[0]["same"];
        assert_eq!(same, &json!({"2+slots":"2"}));
        let ids = |cut: &str| -> Vec<_> {
            let mine = of(&rows, "routes").into_iter().filter(|r| r["cut"] == cut);
            mine.map(|r| &r["ids"]).collect()
        };
        assert_eq!(ids("2").len(), 40);
        assert_eq!(ids("2"), ids("2+grouped"));
        Ok(())
    }

    /// The sets of a plain step hold each of its operators and working groups once, with a stream whose index keys nothing
    /// reads beside one that scores its own.
    #[test]
    fn the_sets_of_a_plain_step_close() -> Result<()> {
        let args = "--decode plain --closure --rounds 1 --arms full";
        let rows = records_at(&[300, 1031], args)?;
        assert_eq!(refused(&rows), []);
        closed(&rows);
        assert!(has(&rows, "loo-set", "union"));
        Ok(())
    }

    /// The sets of a verify, too, at nine rows, which run on the tensor unit, and whose streams share one index chain. Its calls
    /// are operators, which keep their bits alone and in the sets that replace them. Without the rounds and the other sets: a
    /// check of every arm is in its warm-up. All sets together also have the two arms with a second dispatch for every copy.
    #[test]
    fn the_sets_of_a_verify_close() -> Result<()> {
        let chain = [
            ("compressor batch_project", 4),
            ("compressor batch_row", 4),
            ("index keys batch_key", 4),
            ("index candidates batch_blocks", 1),
            ("index candidates select", 1),
            ("index candidates batch_expand", 1),
            ("kv rows batch_gather", 8),
            ("final norm", 1),
        ];
        let keys = chain.map(|(op, _)| op.replace(' ', "-")).join(",");
        let args = format!("--widths 3,3,3 --closure --twice --arms iso --keys {keys}");
        let rows = records_of(&[1030, 1031, 1032], &args, |run, model, sink| {
            let on = run.on;
            let mut replay = Replay::start(model, run.requests)?;
            let (snap, _) = replay.select(on.model, run.a)?;
            let cuts = cuts(&snap, run.a, on.draft.dc.dspark_block_size)?;
            let planned = cuts
                .iter()
                .map(|c| (c.pass, (&c.block).into(), c.tags()))
                .collect();
            let (mut blocks, mut cases) = run.record(planned, sink)?;
            let whole = ["index", "head", "union", "before", "beside"];
            cases.retain(|c| c.name == "iso" || whole.contains(&&*c.key));
            let mut ran: Vec<_> = cases.iter().map(|c| c.key.clone()).collect();
            ran.sort();
            let mut want: Vec<_> = chain.iter().map(|(op, _)| *op).collect();
            want.extend(whole);
            want.sort();
            assert_eq!(ran, want);
            // Their bytes are leo-model's tests', at 20 rows.
            cases.retain(|c| c.name != "twice");
            let lead = LeadIn::new(on.comm, on.model.cfg.dim())?;
            warm(cases, &mut blocks, &lead, on.model, sink)?;
            Ok(())
        })?;
        for (op, calls) in chain {
            let census = of(&rows, "census").into_iter();
            assert_eq!(census.filter(|r| r["op"] == op).count(), calls, "{op}");
        }
        let native = |r: &&Value| r["kernel"] == "leo_native_shared_up";
        assert_eq!(of(&rows, "census").into_iter().filter(native).count(), 40);
        assert_eq!(refused(&rows), []);
        closed(&rows);
        Ok(())
    }

    #[test]
    fn a_second_dispatch_takes_the_closure() {
        let parsed = |options: &str| {
            let args = format!("batch-ops --workload cases --set short {options}");
            Cli::try_parse_from(args.split(' ')).is_ok()
        };
        assert!(parsed("--closure --twice") && !parsed("--twice"));
    }

    #[test]
    fn options_of_the_other_decode_are_refused() {
        for args in [
            "--decode plain --widths 2,2",
            "--decode plain --passes draft",
            "--decode plain --draft-rows 8",
            "--decode plain --draft-on 8",
            "--decode plain --arms moe-subsets",
            "--decode plain --cycle-blocks 2",
            "--kernels native",
        ] {
            let args = format!("batch-ops --workload cases --set short {args}");
            let a = Cli::parse_from(args.split(' ')).args;
            assert!(a.check().is_err(), "{args}");
        }
    }

    /// Eight streams: every arm that a plain step's tables take, on every operator and edge, on all three kernels.
    #[test]
    #[ignore = "check-long: every operator and edge of a plain step of eight streams on three kernels"]
    fn records_of_a_full_plain_step() -> Result<()> {
        let rows = records(
            8,
            "--decode plain --kernels rule,native,slots,grouped --closure --rounds 1 \
             --arms full,repeat,null,allstub,natives,loo,iso,iso-links,stub-chain,stub-tiny,merge",
        )?;
        closed(&rows);
        assert_eq!(of(&rows, "snapshot")[0]["same"], json!({"8+grouped":"8"}));
        // Alone, these cannot be compared byte for byte: they leave the ends of their lists unwritten, or their order open.
        let open = ["moe plan", "sampling sample_compact", "sampling sample_cut"];
        for (arm, key) in refused(&rows) {
            assert!(arm == "iso" && open.iter().any(|k| key == k), "{arm} {key}");
        }
        let count = |arm: &str| {
            let timed = of(&rows, "time").into_iter();
            timed.filter(|r| r["arm"] == arm).count()
        };
        let merges = count("merge");
        assert!(merges > 90, "{merges}");
        assert_eq!((count("separate"), count("merge-pad")), (merges, merges));
        Ok(())
    }

    /// Without a call of the wanted rows before a request ends, the error says what the calls lacked.
    #[test]
    fn no_call_to_snapshot() {
        let error = records(2, "--widths 6,6 --rounds 1 --arms full --cap 12").unwrap_err();
        let error = format!("{error:#}");
        assert!(error.contains("streams narrower than --widths"), "{error}");
    }

    /// Other kernels in place and alone, and chains: of a variant that replaces the smallest input, and of a tile kernel with
    /// an output that it does not write. None is refused.
    #[test]
    fn records_of_replacements() -> Result<()> {
        let rows = records(
            2,
            "--keys routed-up,routed-down,wo_b --rounds 1 --arms full,iso,iso-links,variant",
        )?;
        assert_eq!(refused(&rows), []);
        for arm in ["variant", "iso-variant"] {
            assert!(has(&rows, arm, "routed up/up-2r1") && has(&rows, arm, "routed down/down-8"));
        }
        assert!(has(&rows, "iso", "wo_b") && has(&rows, "iso-links", "wo_b"));
        Ok(())
    }

    /// Every pair of dependent operators can be one stub, in both passes.
    #[test]
    #[ignore = "check-long: every edge of both passes"]
    fn records_of_merges() -> Result<()> {
        let rows = records(
            5,
            "--passes verify,draft --draft-rows 13 --rounds 1 --arms full,merge",
        )?;
        assert_eq!(refused(&rows), []);
        for pass in ["verify", "draft"] {
            let count = |arm: &str| {
                let timed = of(&rows, "time").into_iter();
                timed
                    .filter(|r| r["pass"] == pass && r["arm"] == arm)
                    .count()
            };
            assert!(count("merge") > 30, "{pass}: {}", count("merge"));
            assert_eq!(count("merge"), count("separate"));
        }
        Ok(())
    }

    /// Ten rows: the sets close, and the controls of the operators that read weights or cache are chains too.
    #[test]
    #[ignore = "check-long: every control of thirteen operators, and the closure sets, at ten rows"]
    fn records_of_controls() -> Result<()> {
        let rows = records(
            5,
            "--closure --rounds 1 --keys wq_a+wkv,wq_b,attention-scores,attention-pv,wo_a,wo_b,gate,shared-up,routed-up,routed-down,shared-down,index-scores,head \
             --arms full,iso,iso-links,roof,roof-once,loads,incache,hollow",
        )?;
        assert_eq!(refused(&rows), []);
        for arm in ["roof", "roof-once", "loads", "incache", "hollow"] {
            assert!(has(&rows, arm, "routed up"), "{arm}");
        }
        for op in ["wq_a+wkv", "wq_b", "wo_a", "wo_b"] {
            let on_tensor_unit = |r: &&Value| {
                r["op"] == op && r["kernel"].as_str().unwrap().starts_with("leo_native")
            };
            assert!(of(&rows, "census").iter().any(on_tensor_unit), "{op}");
            assert!(has(&rows, "roof", op), "{op}");
        }
        closed(&rows);
        Ok(())
    }

    #[test]
    #[ignore = "check-long: the main arms on both passes"]
    fn records_of_both_passes() -> Result<()> {
        let rows = records(
            2,
            "--passes verify,draft --draft-rows 6 --keys wq_b,mlx_sdpa#0 --group moe=@moe.all \
            --closure --rounds 2 --arms full,repeat,natives,loo,iso,iso-links,stub-tiny",
        )?;
        // A contiguous copy of the queries, which would order the chain, makes MLX take another product: other last bits.
        assert_eq!(refused(&rows), [(&json!("iso"), &json!("mlx_sdpa#0"))]);
        assert_eq!(
            of(&rows, "snapshot")[0]["uncapped"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(of(&rows, "end")[0]["completed"], 2);
        let timed = of(&rows, "time");
        let full: Vec<_> = timed.iter().filter(|r| r["arm"] == "full").collect();
        let cuts: Vec<_> = full.iter().map(|r| (&r["pass"], &r["cut"])).collect();
        assert_eq!(
            cuts,
            [
                (&json!("verify"), &json!("live")),
                (&json!("draft"), &json!("live/6"))
            ]
        );
        assert!(
            full.iter()
                .all(|r| r["round"] == json!([0, 1]) && r["copied_bytes"] == 0)
        );
        for (arm, key) in [
            ("loo", "wq_b"),
            ("iso-links", "wq_b"),
            ("loo-set", "union"),
            ("loo", "mlx_sdpa#0"),
        ] {
            assert!(has(&rows, arm, key), "{arm} {key}");
        }
        let drafted = |r: &&Value| r["pass"] == "draft" && r["rows"] == 6;
        assert!(of(&rows, "routes").iter().any(drafted));
        closed(&rows);
        Ok(())
    }

    #[test]
    fn widths_go_to_the_widest_streams() {
        let w: Widths = "2,6,5,4,4,3,2,6".parse().unwrap();
        assert_eq!(w.label(), "6-6-5-4-4-3-2-2");
        let on = w.on(&[2, 3, 6, 6, 4, 5, 6, 4]).unwrap();
        assert_eq!(on, [2, 2, 6, 6, 4, 4, 5, 3]);
        assert_eq!(w.on(&[2, 3, 6, 5, 4, 5, 5, 4]), None);
        assert_eq!(w.on(&[6; 7]), None);
        assert!("0,2".parse::<Widths>().is_err());
    }

    /// A call of `role` with groups of MLX primitives: (key, operator's name, only views).
    fn call(layer: usize, key: &str, role: &str, groups: &[(&str, &str, bool)]) -> Dispatch {
        let group = |&(key, op, views): &(&str, &str, bool)| arms::Group {
            key: key.into(),
            op: op.into(),
            views,
            ..Default::default()
        };
        Dispatch {
            layer,
            key: key.into(),
            op: key.into(),
            kernel: "a kernel".into(),
            role: role.into(),
            groups: groups.iter().map(group).collect(),
            ..Dispatch::default()
        }
    }

    #[test]
    fn sets_by_role() -> Result<()> {
        let (q, k0) = ("native:scores#0#q", "native:scores#0#k0");
        let census = [
            call(
                2,
                "scores#0",
                "index scores",
                &[(q, q, false), (k0, k0, true)],
            ),
            call(20, "scores#0", "index scores", &[]),
            call(20, "select#0", "index select", &[]),
        ];
        let set = |s: &str| {
            let sets = sets(&[format!("x={s}").parse().unwrap()], &census);
            sets.into_iter().flat_map(|g| g.keys).collect::<Vec<_>>()
        };
        assert_eq!(set("@index-scores"), ["20:scores#0", "2:scores#0"]);
        assert_eq!(set("20:@index-scores"), ["20:scores#0"]);
        assert_eq!(set("@index-scores.native"), ["2:native:scores#0#q"]);
        let both = ["20:select#0", "2:native:scores#0#q", "2:scores#0"];
        assert_eq!(set("2:@index-scores.all,select#0"), both);
        assert_eq!(set("2:select#0,tile#0"), [""; 0]);
        let (all, row) = union(&sets(&["x=@index-scores".parse()?], &census), &census);
        assert_eq!(all.keys, ["20:scores#0", "2:scores#0"]);
        assert_eq!(row["outside"], json!({"select#0":1,"native:scores#0#q":1}));

        // The join of a projection's chunks, which only calls of more than eight rows have, is in one closure set.
        let join = "native:attention scores#q_all";
        let census = [call(
            3,
            "attention scores",
            "attention",
            &[
                ("a", join, false),
                ("b", "native:attention scores#w", false),
            ],
        )];
        let (_, row) = union(&closure_sets(Block::Verify, &census)?, &census);
        assert_eq!((&row["outside"], &row["twice"]), (&json!({}), &json!([])));
        Ok(())
    }
}
