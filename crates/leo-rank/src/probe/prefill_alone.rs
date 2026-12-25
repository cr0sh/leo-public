//! `probe prefill-alone`: prefill operators and controls timed alone, each Mac by itself (`leo_model::probe::alone` has
//! the cases). Runs under a lease of this host, with or without `leoctl run`: no transport is opened.
//!
//! Per part one block after another, each a random order of all its cases and then that order reversed, until the part's
//! share of `--budget` would be exceeded. A sample is one evaluation: a lead-in and [`REPS`] repetitions. The next sample is
//! queued behind it before it ends.
//!
//! Records, by `case`: `samples` hold `block`, `round`, `k` (the repetitions) and `us`, the GPU time of each step after the
//! lead-in: the clock workload, then a repetition and the clock workload again, K times. A step is one encoder, except in
//! `ladder`, where it includes the gaps at its splits. `pipelines`: what one repetition dispatched, in how many
//! `command_buffers`. `kind: "part"` closes a part.

use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use leo_mlx::{async_eval, eval, memory, ops, synchronize};
use leo_mlx_sys::tp;
use leo_model::Config;
use leo_model::probe::alone::{self, Case, Chain, Layers, Routes};
use leo_shm::holder;
use serde_json::{Value, json};

use super::Sink;
use super::decode_ops::order;
use crate::env::RankEnv;
use crate::rank::on_mlx_thread;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Part {
    /// Dispatches, barriers and splits at the prefill's own launches.
    Ladder,
    /// An intermediate stored or not, then loaded or not.
    Transit,
    /// Plain reads, writes and copies by launch shape.
    Roofs,
    /// The dense MXFP8 projections beside the same weights in bf16, byte-compared.
    Multiply,
    /// Arithmetic ceilings: small products in bf16 on the tensor unit and in fp32 on SIMD groups.
    Rates,
    /// The routed experts on given routes.
    Experts,
    /// The operators between the large products.
    Glue,
    /// Key unpacking, attention and index selection by context.
    Index,
}

impl Part {
    fn name(self) -> String {
        self.to_possible_value()
            .expect("no hidden part")
            .get_name()
            .into()
    }

    fn rows(self) -> &'static [usize] {
        match self {
            Part::Ladder | Part::Transit | Part::Multiply => &[4096, 2000, 500, 128],
            Part::Experts => &[1024, 2048, 4096, 8192],
            Part::Glue => &[4096, 2048],
            Part::Roofs | Part::Index => &[4096],
            Part::Rates => &[],
        }
    }

    fn needs_weights(self) -> bool {
        matches!(self, Part::Multiply | Part::Experts | Part::Glue)
    }
}

#[derive(clap::Args, Clone)]
pub struct Args {
    #[arg(long, value_enum, value_delimiter = ',', required = true)]
    parts: Vec<Part>,
    /// Chunk rows, instead of every part's own.
    #[arg(long, value_delimiter = ',')]
    rows: Vec<usize>,
    /// Cached tokens before the chunk (`index`).
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "0,32768,65536,131072,204800"
    )]
    contexts: Vec<usize>,
    /// Layers whose weights the cases go through.
    #[arg(long, value_delimiter = ',', default_value = "3,12,21,30")]
    layers: Vec<usize>,
    /// Routes of `probe prefill --dump-routes`; without it they are random and the records say so.
    #[arg(long)]
    routes: Option<PathBuf>,
    /// Seconds for the whole run, setup included. Every part finishes at least one block.
    #[arg(long, default_value_t = 60.)]
    budget: f64,
    /// Most blocks of a part.
    #[arg(long, default_value_t = 16)]
    blocks: usize,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// JSON lines file; default `$LEO_RUN_DIR/probe-prefill-alone.jsonl`.
    #[arg(long)]
    out: Option<PathBuf>,
}

/// This Mac's host index (the lease check has verified it).
fn this_host() -> usize {
    let rank = std::env::var("MLX_RANK").ok();
    rank.and_then(|r| r.parse().ok()).unwrap_or(0)
}

/// Repetitions of a case in one evaluation.
const REPS: usize = 4;
/// What the cases of a part may take at once, beside 24 GB left free.
const PEAK: u64 = 20_000_000_000;
const CACHE: usize = 6_000_000_000;
/// Rows of the trace, about 100 bytes each; it is removed at the end.
const MAX_EVENTS: u64 = 30_000_000;

pub fn run(a: Args) -> Result<()> {
    on_mlx_thread(move || {
        let start = Instant::now();
        let env = RankEnv::from_env()?;
        let out = match (&a.out, &env.run_dir) {
            (Some(out), _) => out.clone(),
            (None, Some(dir)) => dir.join("probe-prefill-alone.jsonl"),
            (None, None) => anyhow::bail!("--out FILE, or run under leoctl run"),
        };
        ensure!(
            holder::leaves_min_free(holder::available_bytes(), PEAK, 24_000_000_000),
            "prefill-alone needs {} GB with 24 GB left",
            PEAK / 1_000_000_000
        );
        let cfg = Config::from_dir(&env.model_dir)?;
        let weights = env
            .attach
            .as_ref()
            .map(|lease| leo_weights::open_leased(&env.model_dir, &env.segment_lease(lease)?))
            .transpose()?;
        let layers = weights
            .as_ref()
            .map(|w| Layers::load(w.as_ref(), &cfg, &a.layers))
            .transpose()?;
        let mut sink = Sink::create(&out, "prefill-alone", this_host())?;
        let trace = out.with_extension("trace.jsonl");
        let mut clock = Clock::start(&trace)?;
        let r = run_parts(&a, start, &cfg, layers.as_ref(), &mut clock, &mut sink);
        ops::timeline_set_recording(false);
        std::fs::remove_file(&trace).context("removing the trace")?;
        r?;
        sink.finish()?;
        Ok(())
    })
}

fn run_parts(
    a: &Args,
    start: Instant,
    cfg: &Config,
    layers: Option<&Layers>,
    clock: &mut Clock,
    sink: &mut Sink,
) -> Result<()> {
    ensure!(a.blocks >= 1, "--blocks 0");
    if let Some(p) = a.parts.iter().find(|p| p.needs_weights()) {
        ensure!(
            layers.is_some(),
            "{} reads the resident weights: run under a lease with --shm attach",
            p.name()
        );
    }
    let routes = match &a.routes {
        Some(dir) => Routes::read(dir)?,
        None => Routes::random(cfg.text_config.num_experts_per_tok),
    };
    memory::set_cache_limit(CACHE);
    // One command buffer per evaluation, so that encoders end only where a repetition does.
    ops::set_buffer_limits(4000, 1 << 20);
    let chain = Chain::new()?;
    for (i, &part) in a.parts.iter().enumerate() {
        let t0 = Instant::now();
        let left = a.budget - start.elapsed().as_secs_f64();
        let share = (left / (a.parts.len() - i) as f64).max(0.);
        let rows: &[usize] = if a.rows.is_empty() {
            part.rows()
        } else {
            &a.rows
        };
        memory::reset_peak();
        let cases = match part {
            Part::Ladder => alone::ladder(cfg, chain.pool(), rows)?,
            Part::Transit => alone::transit(cfg, chain.pool(), rows)?,
            Part::Roofs => {
                let sizes: Vec<usize> = rows.iter().flat_map(|l| [l * 10240, l * 40960]).collect();
                alone::roofs(chain.pool(), layers, &sizes)?
            }
            Part::Multiply => alone::multiply(layers.context("weights")?, rows)?,
            Part::Rates => alone::rates()?,
            Part::Experts => alone::experts(layers.context("weights")?, &routes, rows)?,
            Part::Glue => alone::glue(layers.context("weights")?, &routes, rows)?,
            Part::Index => alone::index(cfg, rows, &a.contexts)?,
        };
        ensure!(!cases.is_empty(), "{}: nothing to run", part.name());
        let cases: Vec<Case> = std::iter::once(alone::null()?).chain(cases).collect();
        let end = t0 + Duration::from_secs_f64(share);
        let blocks = measure(a, part, &chain, &cases, end, clock, sink)?;
        sink.case(
            &part.name(),
            json!({"kind": "part", "part": part.name(), "cases": cases.len(), "blocks": blocks,
                   "seconds": t0.elapsed().as_secs_f64(), "share": share, "peak_bytes": memory::peak(),
                   "seed": a.seed, "routes": routes.kind()}),
        )?;
        drop(cases);
        memory::clear_cache();
    }
    ops::set_buffer_limits(0, 0);
    Ok(())
}

/// Blocks of `cases` until `end`, at least one; one record per case.
fn measure(
    a: &Args,
    part: Part,
    chain: &Chain,
    cases: &[Case],
    end: Instant,
    clock: &mut Clock,
    sink: &mut Sink,
) -> Result<usize> {
    let mut pipelines = Vec::new();
    for c in cases {
        // Every input set once: compiles the kernels and touches the memory.
        let k = c.copies().max(2);
        // Before the build: a case may submit its first encoders there.
        let since = ops::timeline_now_ns();
        eval(&[&chain.build(c, 0..k, &chain.idle())?])?;
        let mut e = clock.samples(since, &[(&c.key, Chain::encoders(c, k))])?;
        let first = e[0].0.swap_remove(2);
        pipelines.push((first.kernels, first.buffers));
    }
    let mut samples = vec![Vec::new(); cases.len()];
    let (mut blocks, mut longest) = (0, Duration::ZERO);
    while blocks < a.blocks && (blocks == 0 || Instant::now() + longest.mul_f64(1.1) < end) {
        let t = Instant::now();
        for round in 0..2 {
            let order = order(cases.len(), 2 * blocks + round, a.seed, false);
            // The GPU stays busy: a sample is submitted while the one before runs, fenced behind it, and the trace is
            // read after the round.
            let since = ops::timeline_now_ns();
            let first = 2 * blocks + round;
            let (mut last, warm) = chain.warm()?;
            async_eval(&[&last])?;
            for &i in &order {
                let root = chain.build(&cases[i], first..first + REPS, &last)?;
                async_eval(&[&root])?;
                eval(&[&last])?;
                last = root;
            }
            eval(&[&last])?;
            let warm = ("warm-up", vec![warm]);
            let windows: Vec<_> = std::iter::once(warm)
                .chain(
                    order
                        .iter()
                        .map(|&i| (cases[i].key.as_str(), Chain::encoders(&cases[i], REPS))),
                )
                .collect();
            let encoders = clock.samples(since, &windows)?;
            for (&i, e) in order.iter().zip(&encoders[1..]) {
                samples[i]
                    .push(json!({"block": blocks, "round": round, "k": REPS, "us": e.lengths()}));
            }
        }
        blocks += 1;
        longest = longest.max(t.elapsed());
    }
    for ((c, (p, buffers)), s) in cases.iter().zip(pipelines).zip(samples) {
        let mut row = c.meta.clone();
        for (k, v) in [
            ("kind", json!("case")),
            ("part", json!(part.name())),
            ("case", json!(c.key)),
            ("tag", json!(c.tag)),
            ("pipelines", json!(p)),
            ("command_buffers", json!(buffers)),
            ("samples", json!(s)),
        ] {
            row[k] = v;
        }
        sink.case(&format!("{}/{}", part.name(), c.key), row)?;
    }
    Ok(blocks)
}

/// One evaluation on the GPU: its encoders, in order, taken together by step.
struct Steps(Vec<Step>);

/// Start and end in ns, the command buffers, and the kernels.
struct Step {
    start: u64,
    end: u64,
    buffers: usize,
    kernels: Vec<String>,
}

impl Steps {
    /// The µs of every step between the first (the lead-in) and the last (the final tag): from the later of its start and
    /// its predecessor's end.
    fn lengths(&self) -> Vec<f64> {
        let us = |[a, b]: &[Step; 2]| b.end.saturating_sub(b.start.max(a.end)) as f64 / 1e3;
        let inner = &self.0[..self.0.len() - 1];
        inner.array_windows().map(us).collect()
    }
}

/// Reads the native timeline's compute-pass rows as they are written.
struct Clock {
    file: BufReader<std::fs::File>,
    line: String,
    names: HashMap<u64, String>,
}

impl Clock {
    fn start(trace: &Path) -> Result<Self> {
        ensure!(
            !ops::timeline_enabled(),
            "leave LEO_TIMELINE off: prefill-alone keeps a timeline of its own"
        );
        tp::timeline_start(trace.to_str().context("trace path")?, MAX_EVENTS)?;
        tp::timeline_passes_start(0)?;
        Self::open(trace)
    }

    fn open(trace: &Path) -> Result<Self> {
        ops::timeline_set_recording(true);
        Ok(Self {
            file: BufReader::new(std::fs::File::open(trace)?),
            line: String::new(),
            names: HashMap::new(),
        })
    }

    /// The evaluations after `since`, in submission order, each given by its case and the encoders of its steps. Reads the
    /// trace up to the last encoder: the rows come from completion handlers, a little after an evaluation returns.
    fn samples(&mut self, since: u64, evaluations: &[(&str, Vec<usize>)]) -> Result<Vec<Steps>> {
        synchronize()?;
        let want: usize = evaluations.iter().flat_map(|e| &e.1).sum();
        // (command buffer, encoder) with its time, and with each of its dispatches.
        let mut times = Vec::new();
        let mut dispatches = HashMap::<(u64, u64), Vec<u64>>::new();
        let deadline = Instant::now() + Duration::from_secs(2);
        while times.len() < want {
            ensure!(
                Instant::now() < deadline,
                "{} of {want} encoders after 2 s",
                times.len()
            );
            tp::timeline_flush();
            while self.file.read_line(&mut self.line)? > 0 {
                if !self.line.ends_with('\n') {
                    break; // the rest of the row follows
                }
                let row: Value = serde_json::from_str(&self.line)?;
                self.line.clear();
                let n = |k: &str| row[k].as_u64().unwrap_or_default();
                match row["name"].as_str().unwrap_or_default() {
                    "gpu_compute_pass" | "gpu_dispatch" if n("start_ns") < since => (),
                    "gpu_compute_pass" => {
                        times.push(((n("id"), n("bytes")), (n("start_ns"), n("end_ns"))));
                    }
                    "gpu_dispatch" => dispatches
                        .entry((n("id"), n("bytes")))
                        .or_default()
                        .push(n("kernel")),
                    "gpu_op_name" => {
                        let name = row["op"].as_str().unwrap_or_default();
                        self.names.insert(n("id"), name.into());
                    }
                    "timeline_limit"
                    | "timeline_overflow"
                    | "timeline_pass_drop"
                    | "timeline_pass_invalid" => {
                        anyhow::bail!("the timeline lost events: {row}")
                    }
                    _ => (),
                }
            }
        }
        times.sort_unstable();
        let mut before = 0;
        let mut rest = times.iter();
        let mut out = Vec::new();
        for (case, steps) in evaluations {
            let mut got = Vec::new();
            for &n in steps {
                let mine: Vec<_> = rest.by_ref().take(n).collect();
                let (Some((_, first)), Some((_, last))) = (mine.first(), mine.last()) else {
                    anyhow::bail!("{case}: an encoder is missing");
                };
                for (_, (start, end)) in &mine {
                    ensure!(
                        *start + 1000 >= before,
                        "{case}: encoders overlap by {} ns",
                        before - start
                    );
                    before = *end;
                }
                let mut kernels = Vec::new();
                for id in mine
                    .iter()
                    .filter_map(|(at, _)| dispatches.get(at))
                    .flatten()
                {
                    let name = self.names.get(id).context("a kernel without a name")?;
                    if !name.contains("leo_probe_touch") {
                        kernels.push(name.clone());
                    }
                }
                got.push(Step {
                    start: first.0,
                    end: last.1,
                    buffers: mine.chunk_by(|((a, _), _), ((b, _), _)| a == b).count(),
                    kernels,
                });
            }
            // Every evaluation begins a command buffer, so one encoder too many shows here.
            ensure!(
                rest.clone()
                    .next()
                    .is_none_or(|((_, encoder), _)| *encoder == 1),
                "{case}: more encoders than {steps:?}: something else ran, or a repetition was split"
            );
            out.push(Steps(got));
        }
        ensure!(rest.next().is_none(), "encoders of no evaluation");
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(clap::Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    /// The records of `run`, given `args`, the reduced model's config and its weights when a part needs them.
    fn records(
        args: &[&str],
        run: impl FnOnce(&Args, &Config, Option<&Layers>, &mut Clock, &mut Sink) -> Result<()>,
    ) -> Result<Vec<Value>> {
        let trace = super::super::test_timeline();
        // Fails when another test of this process turned them on.
        let _ = tp::timeline_passes_start(0);
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("out.jsonl");
        let a = Cli::try_parse_from(std::iter::once("x").chain(args.iter().copied()))?.args;
        let model = leo_paths::reduced_model();
        let cfg = Config::from_dir(&model)?;
        let layers = if a.parts.iter().any(|p| p.needs_weights()) {
            let w = leo_weights::open(&model)?;
            Some(Layers::load(w.as_ref(), &cfg, &a.layers)?)
        } else {
            None
        };
        let mut sink = Sink::create(&out, "prefill-alone", 0)?;
        let mut clock = Clock::open(&trace)?;
        let r = run(&a, &cfg, layers.as_ref(), &mut clock, &mut sink);
        ops::timeline_set_recording(false);
        r?;
        sink.finish()?;
        let text = std::fs::read_to_string(&out)?;
        Ok(text
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?)
    }

    /// Every case has both rounds of every block, one encoder per repetition and those in order.
    fn check(rows: &[Value], blocks: usize) {
        for r in rows.iter().filter(|r| r["kind"] == "case") {
            let s = r["samples"].as_array().unwrap();
            assert_eq!(s.len(), 2 * blocks, "{}", r["case"]);
            for s in s {
                let us = s["us"].as_array().unwrap();
                assert_eq!((&s["k"], us.len()), (&json!(REPS), 2 * REPS + 1));
                assert!(
                    us.iter().all(|t| t.as_f64().unwrap() > 0.),
                    "{}: {us:?}",
                    r["case"]
                );
            }
        }
    }

    fn find<'a>(rows: &'a [Value], case: &str) -> &'a Value {
        rows.iter()
            .find(|r| r["case"] == case)
            .unwrap_or_else(|| panic!("no {case}"))
    }

    /// A part without weights and one with them end to end, and the kernels they should have run.
    #[test]
    fn parts_are_timed_encoder_by_encoder() -> Result<()> {
        let _g = leo_mlx::test::gpu_lock_for(8_000_000_000);
        let args =
            "--parts index,experts --rows 128 --contexts 5000 --layers 3 --blocks 2 --budget 1000";
        let args: Vec<_> = args.split(' ').collect();
        let rows = records(&args, |a, cfg, layers, clock, sink| {
            run_parts(a, Instant::now(), cfg, layers, clock, sink)
        })?;
        check(&rows, 2);
        // The scan unpacks the keys with every call's scores. The radix branch does it once before them, and has the int8
        // scorer.
        let kernels = |case: &str| find(&rows, case)["pipelines"].to_string();
        let (unpack, scorer) = ("unpack_index_keys", "indexer_scores_nax");
        let scan = kernels("L2 scores/128/5000");
        assert!(scan.contains(unpack) && scan.contains(scorer));
        let once = kernels("L20 unpack/128/5000");
        assert!(once.contains(unpack) && once.contains("leo_index_int8_queries"));
        let radix = kernels("L20 scores/128/5000");
        assert!(!radix.contains(unpack) && radix.contains("leo_index_int8_scores"));
        let up = find(&rows, "gate_up/128");
        assert!(up["pipelines"].to_string().contains("gate_up") && up["routes"] == "random");
        let ends = rows.iter().filter(|r| r["kind"] == "part");
        assert_eq!(ends.map(|r| &r["blocks"]).collect::<Vec<_>>(), [2, 2]);
        Ok(())
    }

    /// The chains of one launch: every dispatch is there, in as many command buffers as the link says.
    #[test]
    fn links_split_where_they_say() -> Result<()> {
        let _g = leo_mlx::test::gpu_lock_for(4_000_000_000);
        let args = ["--parts", "ladder", "--blocks", "1"];
        let launch = "deepseek_v41_hc_post@128/";
        let rows = records(&args, |a, cfg, _, clock, sink| {
            ops::set_buffer_limits(4000, 1 << 20);
            let chain = Chain::new()?;
            let mut cases = alone::ladder(cfg, chain.pool(), &[128])?;
            cases.retain(|c| c.key.starts_with(launch));
            cases.push(alone::null()?);
            measure(a, Part::Ladder, &chain, &cases, Instant::now(), clock, sink)?;
            ops::set_buffer_limits(0, 0);
            Ok(())
        })?;
        check(&rows, 1);
        assert_eq!(rows.iter().filter(|r| r["kind"] == "case").count(), 10);
        for (link, buffers) in [
            ("independent", 1),
            ("barrier", 1),
            ("encoder", 1),
            ("buffer", 8),
        ] {
            let row = find(&rows, &format!("{launch}empty/{link}/8"));
            assert_eq!(row["pipelines"].as_array().unwrap().len(), 8, "{link}");
            assert_eq!(row["command_buffers"], buffers, "{link}");
        }
        assert_eq!(find(&rows, "null")["pipelines"], json!([]));
        Ok(())
    }

    #[test]
    fn weights_are_asked_for() {
        let a = Cli::try_parse_from(["x", "--parts", "transit,experts"])
            .unwrap()
            .args;
        assert!(a.parts[1].needs_weights() && !a.parts[0].needs_weights());
        assert!(Cli::try_parse_from(["x"]).is_err());
    }
}
