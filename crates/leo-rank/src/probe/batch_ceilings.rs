//! `probe batch-ceilings`: the products of a batched block at 8 to 40 rows, on one Mac with synthetic weights in the
//! checkpoint's formats (`leo_model::probe::products`): no `leoctl run`, no weight segment. docs/ops.md describes the parts.
//!
//! A timing is `ceilings`' slope over n, 2n and 4n calls. Records, by `case`: `plan`; `accuracy` (against f64 products,
//! with the `pipelines` that ran); `product` or `routed` (one timing); `summary` (median over the rounds less the
//! link's, `gflops`, and `one_pass_gb_s`: the weights once over the time). Times are blocking evals; bytes are logical.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use leo_mlx::{Array, eval, ops};
use leo_mlx_sys::tp;
use leo_model::{
    Config,
    probe::{
        arms::chained,
        controls::Control,
        moe::{MoeProbe, Routes},
        products::{Accuracy, Arm, Case, Op, Pool, Products, Tile},
        routed::{STAGES, Stage, stage},
    },
};
use leo_shm::holder;
use serde_json::{Value, json};

use super::{
    Sink,
    ceilings::{Bench, dispatched, series, traced},
    pct,
};
use crate::rank::on_mlx_thread;

const MIN_FREE: u64 = 24_000_000_000;
/// The largest error of an output, relative to its group's largest value: act_quant steps by 2^-4.
const MAX_ERROR: f64 = 0.07;
const ROWS: [usize; 7] = [8, 9, 12, 16, 17, 24, 32];
/// Rows of `--part routed`, and the copies of the weights that its layers walk through, at 3.6 GB each.
const ROUTED_ROWS: [usize; 2] = [16, 20];
const ROUTED_COPIES: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Part {
    Projections,
    Routed,
}

#[derive(clap::Args, Clone)]
pub struct Args {
    /// What to measure, in this order.
    #[arg(long, value_delimiter = ',', default_value = "projections")]
    pub part: Vec<Part>,
    /// Rows of a call (default: 8,9,12,16,17,24,32; routed 16,20).
    #[arg(long, value_delimiter = ',')]
    pub rows: Vec<usize>,
    /// The projections by name (default: all).
    #[arg(long, value_delimiter = ',')]
    pub ops: Vec<String>,
    /// The served routes of `--part routed`: the JSON lines of a `batch-ops` run, or their `routes` records of a verify or
    /// a plain step.
    #[arg(long)]
    pub routes: Option<PathBuf>,
    /// The JSON lines file; the dispatch trace goes beside it.
    #[arg(long)]
    pub out: PathBuf,
}

fn op_named(name: &String) -> Result<Op> {
    let op = Op::ALL.into_iter().find(|o| o.name() == name);
    op.with_context(|| format!("product {name}: want one of {:?}", Op::ALL.map(Op::name)))
}

/// The arms of one case, in an even number so that as many rounds balance them. Production is there twice: its spread
/// against itself. The projections that it runs on the tensor unit have no other arm than the plain read.
fn arms(case: &Case<'_>) -> Vec<Arm> {
    let mut v = vec![Arm::Link, Arm::Production, Arm::Read];
    if let Some(t) = Tile::of(case.op, case.rows) {
        v.extend([
            Arm::LinkProduct(t),
            Arm::Product(t),
            Arm::Mlx,
            Arm::Native(t),
        ]);
    }
    v.push(Arm::Production);
    if case.op == Op::Head {
        // MLX's layout with an f32 result, where its own product rounds to bf16.
        v.extend([Arm::Native(Tile::thin()), Arm::Read]);
    }
    v
}

pub fn run(a: Args) -> Result<()> {
    ensure!(
        !ops::timeline_enabled(),
        "leave LEO_TIMELINE off: batch-ceilings traces its pipelines itself"
    );
    on_mlx_thread(move || {
        let cfg = Config::from_dir(&leo_paths::Paths::from_env()?.model_meta())?;
        let mut chosen = a.ops.iter().map(op_named).collect::<Result<Vec<_>>>()?;
        if chosen.is_empty() {
            chosen = Op::ALL.to_vec();
        }
        let routed = a.part.contains(&Part::Routed);
        let _gpu = leo_mlx::test::gpu_lock_for(if routed {
            15_000_000_000
        } else {
            4_000_000_000
        });
        let trace = a.out.with_extension("pipelines.jsonl");
        tp::timeline_start(trace.to_str().context("timeline path")?, 100_000)?;
        ops::timeline_set_recording(false);
        let mut sink = Sink::create(&a.out, "batch-ceilings", 0)?;
        let products = Products::new(&cfg, 2, Pool::new(1 << 30, cfg.half_rows(2) * cfg.dim())?)?;
        let free = holder::available_bytes();
        ensure!(
            free >= MIN_FREE,
            "{free} bytes available, want at least {MIN_FREE}"
        );
        let parts: Vec<_> = a.part.iter().map(|p| format!("{p:?}")).collect();
        sink.case(
            "plan",
            json!({"case":"plan", "parts":parts, "available_bytes":free}),
        )?;
        let mut bench = Bench::new(&mut sink)?;
        let rows = |default: &[usize]| {
            if a.rows.is_empty() {
                default.to_vec()
            } else {
                a.rows.clone()
            }
        };
        for part in &a.part {
            if *part == Part::Routed {
                let file = a.routes.as_ref().context("--part routed needs --routes")?;
                let probe = MoeProbe::synthetic(&cfg, 2, ROUTED_COPIES, 0x726f75)?;
                for rows in rows(&ROUTED_ROWS) {
                    let routes = served(file, rows, probe.routing().0)?;
                    for name in STAGES {
                        routed_block(&mut bench, &trace, &stage(name, &probe, &routes)?, rows)?;
                    }
                }
                continue;
            }
            let rows = rows(&ROWS);
            for (op, r) in chosen
                .iter()
                .flat_map(|op| rows.iter().map(move |r| (*op, *r)))
            {
                for cached in [false, true] {
                    let case = products.case(op, r, cached)?;
                    if r == rows[0] {
                        case.check_read()?;
                    }
                    block(&mut bench, &trace, &case, &arms(&case), cached)?;
                }
            }
        }
        sink.finish()?;
        Ok(())
    })
}

/// The routes of `rows` rows of a verify, or of a plain step on its own kernels, in a `batch-ops` run's records, layer by
/// layer.
fn served(file: &Path, rows: usize, topk: usize) -> Result<Routes> {
    let text = std::fs::read_to_string(file).with_context(|| file.display().to_string())?;
    let mut layers = BTreeMap::new();
    for line in text.lines().filter(|l| l.contains("\"routes\"")) {
        let r: Value = serde_json::from_str(line)?;
        let production = match r["pass"].as_str() {
            Some("verify") => true,
            Some("step") => r["kernels"] == "rule",
            _ => false,
        };
        if r["kind"] == "routes" && production && r["n"] == rows {
            let ids: Vec<u16> = serde_json::from_value(r["ids"].clone())?;
            let old = layers.insert(r["layer"].as_u64().context("no layer")?, ids);
            ensure!(
                old.is_none(),
                "two blocks of {rows} rows in {}",
                file.display()
            );
        }
    }
    let bytes: Vec<u8> = layers
        .values()
        .flatten()
        .flat_map(|e| e.to_le_bytes())
        .collect();
    Routes::from_bytes(&bytes, rows, layers.len(), topk)
}

/// `row` as a record of `case`, with `more`.
fn record(row: &Value, case: &str, more: Value) -> Value {
    let mut r = row.clone();
    r["case"] = json!(case);
    for (k, v) in more.as_object().into_iter().flatten() {
        r[k] = v.clone();
    }
    r
}

type Calls<'a> = dyn Fn(usize, usize, &[Array]) -> Result<Vec<Array>> + 'a;

/// The arms of one block: the columns of each one's records, and their calls.
struct Block<'a> {
    /// The `case` of a timing.
    kind: &'a str,
    rows: Vec<Value>,
    /// Calls of the shortest chain (None: from their time).
    base: Option<usize>,
    /// Call `i` of an arm, waiting for the outputs of another.
    call: &'a Calls<'a>,
    accuracy: &'a dyn Fn(usize) -> Result<Option<Accuracy>>,
}

impl Block<'_> {
    /// Checks the arms, then times them in balanced rounds: each one's µs per call by round, and its dispatches.
    fn run(&self, bench: &mut Bench, trace: &Path, key: &str) -> Result<Vec<(Vec<f64>, usize)>> {
        let n = self.rows.len();
        let (mut bases, mut intervals) = (Vec::new(), Vec::new());
        for i in 0..n {
            let mut calls = vec![(self.call)(i, 0, &[])?];
            for j in 1..3 {
                calls.push((self.call)(i, j, &calls[j - 1])?);
            }
            chained(&calls).with_context(|| format!("{key} {i}: {}", self.rows[i]["arm"]))?;
            let first = (self.call)(i, 0, &[])?;
            intervals.push(traced(&first.iter().collect::<Vec<_>>())?);
            bases.push(match self.base {
                Some(n) => n,
                None => bench.calls_for(600., [1, 64], true, [4, 16], |j, dep| {
                    (self.call)(i, j, dep)
                })?,
            });
        }
        let pipelines = dispatched(trace, &intervals)?;
        for (i, row) in self.rows.iter().enumerate() {
            if let Some(a) = (self.accuracy)(i)? {
                let more = json!({"pipelines":pipelines[i], "outputs":a.outputs, "unequal":a.unequal,
                                  "max_error":a.max_error});
                bench.sink.case(
                    &format!("accuracy {key} {i}"),
                    record(row, "accuracy", more),
                )?;
                ensure!(a.max_error < MAX_ERROR, "{key} {i}: {a:?}");
            }
        }
        let mut us = vec![Vec::new(); n];
        bench.some_rounds(n, n, |bench, i, round| {
            // Another first matrix per round.
            let call = |j, dep: &[Array]| (self.call)(i, round + j, dep);
            let timing = series(bench, bases[i], round, true, call)?;
            us[i].push(timing["us_per_call"].as_f64().context("no slope")?);
            Ok(record(&self.rows[i], self.kind, json!({"timing":timing})))
        })?;
        Ok(us.into_iter().zip(pipelines.iter().map(Vec::len)).collect())
    }
}

/// Times the arms of one stage in chains of whole passes over the layers, production twice.
fn routed_block(bench: &mut Bench, trace: &Path, stage: &Stage, rows: usize) -> Result<()> {
    let mut arms: Vec<_> = stage.arms.iter().collect();
    arms.push(&stage.arms[0]);
    let layers = stage.passes.len();
    let mean = |v: &[usize]| v.iter().sum::<usize>() as f64 / layers as f64;
    let (distinct, passes) = (mean(&stage.distinct), mean(&stage.passes));
    let [unique, loaded] = [distinct, passes].map(|n| n * stage.pass_bytes as f64);
    let row = |arm: &&(String, Vec<Control>)| {
        json!({"part":"routed", "stage":stage.name, "rows":rows, "layers":layers, "arm":arm.0,
               "distinct":distinct, "passes":passes, "unique_bytes":unique, "loaded_bytes":loaded})
    };
    let block = Block {
        kind: "routed",
        rows: arms.iter().map(row).collect(),
        base: Some(layers),
        call: &|a, i, dep| Ok(vec![arms[a].1[i % layers].call(dep.first())?]),
        accuracy: &|_| Ok(None),
    };
    // Every layer is touched before a timing.
    for control in arms.iter().flat_map(|a| &a.1) {
        eval(&[&control.call(None)?])?;
    }
    let key = format!("routed {} {rows}", stage.name);
    let timed = block.run(bench, trace, &key)?;
    let link = arms
        .iter()
        .position(|a| a.0 == "link")
        .map_or(0., |i| pct(&timed[i].0, 50.));
    for (i, (us, _)) in timed.iter().enumerate() {
        let (mut r, us) = summary(
            &block.rows[i],
            us,
            if arms[i].0 == "kernel" { link } else { 0. },
        );
        r["unique_tb_s"] = json!(1e-6 * unique / us);
        r["loaded_tb_s"] = json!(1e-6 * loaded / us);
        bench.sink.case(&format!("summary {key} {i}"), r)?;
    }
    Ok(())
}

/// Median and quartiles of `us` less `link`.
fn summary(row: &Value, us: &[f64], link: f64) -> (Value, f64) {
    let net = |p| pct(us, p) - link;
    let more = json!({"us":net(50.), "us_quartiles":[net(25.), net(75.)]});
    (record(row, "summary", more), net(50.))
}

/// Checks and times `arms` of one case.
fn block(
    bench: &mut Bench,
    trace: &Path,
    case: &Case<'_>,
    arms: &[Arm],
    cached: bool,
) -> Result<()> {
    let place = if cached { "cached" } else { "streaming" };
    let shape = case.shape;
    let row = |arm: &Arm| {
        json!({"product":case.op.name(), "rows":case.rows, "place":place, "arm":arm.name(),
               "k":shape.k, "groups":shape.groups, "n":shape.n(), "bits":shape.bits,
               "weight_bytes":shape.bytes(), "matrices":case.copies()})
    };
    // Every matrix is touched before a timing.
    for (i, &arm) in (1..case.copies()).flat_map(|i| arms.iter().map(move |a| (i, a))) {
        eval(&case.call(arm, i, &[])?.iter().collect::<Vec<_>>())?;
    }
    let block = Block {
        kind: "product",
        rows: arms.iter().map(row).collect(),
        base: None,
        call: &|a, i, dep| case.call(arms[a], i, dep),
        accuracy: &|a| case.accuracy(arms[a]),
    };
    let key = format!("{} {} {place}", case.op.name(), case.rows);
    let timed = block.run(bench, trace, &key)?;
    for (i, (us, dispatches)) in timed.iter().enumerate() {
        let link = arms[i].link().map(|l| {
            let at = arms.iter().position(|a| *a == l);
            at.map_or(0., |l| pct(&timed[l].0, 50.))
        });
        let (mut r, us) = summary(&block.rows[i], us, link.unwrap_or(0.));
        ensure!(
            us > 0.,
            "{key} {i}: {us} µs less than its link, off the chain"
        );
        r["link_us"] = json!(link.unwrap_or(0.));
        r["dispatches"] = json!(dispatches);
        if link.is_some() {
            r["gflops"] = json!(2e-3 * shape.macs(case.rows) as f64 / us);
        }
        if link.is_some() || arms[i] == Arm::Read {
            r["one_pass_gb_s"] = json!(1e-3 * shape.bytes() as f64 / us);
        }
        bench.sink.case(&format!("summary {key} {i}"), r)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The records of `block`.
    fn records(block: impl FnOnce(&mut Bench, &Path) -> Result<()>) -> Result<Vec<Value>> {
        let trace = super::super::test_timeline();
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("out.jsonl");
        let mut sink = Sink::create(&out, "batch-ceilings", 0)?;
        block(&mut Bench::new(&mut sink)?, &trace)?;
        sink.finish()?;
        let rows = std::fs::read_to_string(&out)?;
        Ok(rows
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?)
    }

    /// Every arm waits for the call before it (one whose chain is evaluated while it is built is refused) and has a time,
    /// and the products their pipelines.
    #[test]
    fn a_product_block() -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let cfg = Config::from_dir(&leo_paths::reduced_model())?;
        let products = Products::new(&cfg, 2, Pool::new(24 << 20, 1)?)?;
        let case = products.case(Op::SharedDown, 9, true)?;
        let rows = records(|bench, trace| block(bench, trace, &case, &arms(&case), true))?;
        let of = |case| rows.iter().filter(move |r| r["case"] == case);
        assert_eq!((of("summary").count(), of("accuracy").count()), (8, 5));
        assert!(of("summary").all(|r| r["us"].is_number()));
        assert!(of("accuracy").all(|r| r["pipelines"][0].is_string()));
        Ok(())
    }

    /// The verify routes of one row count, layer by layer, whatever their order; none and two blocks are refused.
    #[test]
    fn served_routes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("routes.jsonl");
        let line = |layer: u64, n: usize, pass: &str, ids: &[u16]| {
            json!({"kind":"routes", "layer":layer, "n":n, "pass":pass, "ids":ids}).to_string()
        };
        let mut lines = vec![
            line(1, 2, "verify", &[3, 4, 5, 6]),
            line(0, 2, "verify", &[1, 2, 2, 7]),
            line(0, 2, "draft", &[8, 9, 8, 9]),
            line(0, 1, "verify", &[8, 9]),
            json!({"kind":"census"}).to_string(),
        ];
        std::fs::write(&file, lines.join("\n"))?;
        let r = served(&file, 2, 2)?;
        assert_eq!((r.rows, r.layers, r.samples()), (2, 2, 1));
        // Three experts in layer 0 and four in layer 1.
        assert_eq!(r.mean_distinct(), 3.5);
        assert!(served(&file, 3, 2).is_err());
        lines.push(line(0, 2, "verify", &[1, 2, 2, 7]));
        std::fs::write(&file, lines.join("\n"))?;
        assert!(served(&file, 2, 2).is_err());
        // A plain step's, on its own kernels only.
        let step = |kernels: &str, ids: &[u16]| {
            json!({"kind":"routes", "layer":0, "n":2, "pass":"step", "kernels":kernels, "ids":ids})
                .to_string()
        };
        let lines = [step("native", &[1, 1, 1, 1]), step("rule", &[1, 2, 2, 7])];
        std::fs::write(&file, lines.join("\n"))?;
        assert_eq!(served(&file, 2, 2)?.mean_distinct(), 3.);
        Ok(())
    }

    #[test]
    fn a_routed_block() -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let cfg = Config::from_dir(&leo_paths::reduced_model())?;
        let probe = MoeProbe::synthetic(&cfg, 2, 1, 7)?;
        let topk = probe.routing().0;
        let ids: Vec<u8> = (0..2 * topk)
            .flat_map(|e| (e as u16).to_le_bytes())
            .collect();
        let mut up = stage("up", &probe, &Routes::from_bytes(&ids, 2, 1, topk)?)?;
        up.arms.truncate(3);
        let rows = records(|bench, trace| routed_block(bench, trace, &up, 2))?;
        let all: Vec<_> = rows.iter().filter(|r| r["case"] == "summary").collect();
        let names: Vec<_> = all.iter().map(|r| r["arm"].as_str().unwrap()).collect();
        assert_eq!(names, ["kernel", "link", "loads", "kernel"]);
        for r in all {
            assert_eq!(
                (&r["distinct"], &r["passes"]),
                (&json!(2. * topk as f64), &json!(2. * topk as f64))
            );
            assert!(r["us"].is_number() && r["loaded_tb_s"].is_number());
        }
        Ok(())
    }
}
