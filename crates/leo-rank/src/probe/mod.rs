//! `leo-rank probe`: measurement commands under `leoctl run` (never part of serving). Each kind writes one JSON line
//! per case to `$LEO_RUN_DIR/probe-<kind>.jsonl` and prints it as a data line.
//!
//! `verify`, `verify-batch`, `stages` and `draft` run their cases for every `--collective` of their list: real TP, or
//! `Identity` on each rank's own shard (nothing exchanged, so the values after the first layer are wrong but shapes,
//! bytes and kernels are the real ones). The bandwidth kind uses no collective.
//!
//! The ranks must run the same cases in the same order (TP collectives pair up): the keys of the cases go into a
//! digest that the ranks compare at the end.

pub mod batch;
pub mod batch_ceilings;
pub mod batch_ops;
pub mod boundary;
pub mod capture;
pub mod ceilings;
pub mod decode_ops;
pub mod draft;
pub mod lagged;
pub mod moe;
pub mod prefill;
pub mod prefill_alone;
pub mod prefill_ops;
pub mod retention;
pub mod spec_policy;
pub mod stages;
pub mod stream;
pub mod verify;
pub mod verify_batch;
pub mod verify_kernels;

use std::fs::File;
use std::io::{BufWriter, Write};

use anyhow::{Context, Result, ensure};
use clap::{Subcommand, ValueEnum};
use leo_mlx::{Array, Dtype, eval, ops};
use leo_model::probe::Timer;
use leo_model::probe::verify::Kernels;
use leo_model::probe::verify_batch::HeadKernel;
use leo_tp::{Collective, Identity};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::env::RankEnv;
use crate::rank::{Drafts, Rank, on_mlx_thread, same_on_ranks};

#[derive(clap::Args)]
pub struct Args {
    #[command(subcommand)]
    pub kind: Kind,
}

#[derive(Subcommand)]
pub enum Kind {
    /// Batched decode with independent workload streams.
    Batch(batch::Args),
    /// Verify blocks of R = 1..32 rows: kernels, head and collective, time per block.
    Verify(verify::Args),
    /// The batched verify cycle minus the draft: B streams' ragged blocks in one verify, then the rollbacks.
    VerifyBatch(verify_batch::Args),
    /// The model stages timed alone at real shapes.
    Stages(stages::Args),
    /// Achievable memory bandwidth.
    Stream(stream::Args),
    /// The verify MoE's kernel paths on replayed routes.
    Moe(moe::Args),
    /// The draft passes of B streams on real routes, by entry, pick and mode.
    Draft(draft::Args),
    /// The ragged verify cycle's attention and index kernels, timed alone on one Mac (no `leoctl run`).
    VerifyKernels(verify_kernels::Args),
    /// Where a prefill pass's fixed cost goes: attention vs MoE halves, MoE paths, sums, Engram, prefix blocks.
    Prefill(prefill::Args),
    /// One served prefill slice with its stages marked: a stage an encoder, stages repeated in place.
    PrefillOps(prefill_ops::Args),
    /// One DSpark cycle of a replayed served request, operator by operator: work in place, boundaries, controls.
    DecodeOps(decode_ops::Args),
    /// The same for one batched call of eight streams, at several verify and draft row counts.
    BatchOps(batch_ops::Args),
    /// Live cycles under a forced schedule, then the draft at every position: the data of the depth and width policy.
    SpecPolicy(spec_policy::Args),
    /// The cost of a dispatch boundary at the decode path's shapes, on one Mac (no `leoctl run`).
    Boundary(boundary::Args),
    /// Prefill operators, intermediates, roofs and multiplies timed alone, on each Mac by itself.
    PrefillAlone(prefill_alone::Args),
    /// How long the memory system keeps lines that were read once, on one Mac (no `leoctl run`).
    Retention(retention::Args),
    /// Two lagged one-row chains against the two-row verify trunk, on one Mac's resident weights (no `leoctl run`).
    Lagged(lagged::Args),
    /// Read, multiply and latency ceilings at the decode path's access shapes, on the resident weights.
    Ceilings,
    /// The products and the routed experts of a batched block at 8 to 40 rows, on one Mac (no `leoctl run`).
    BatchCeilings(batch_ceilings::Args),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum CollectiveKind {
    Tp,
    Identity,
}

impl CollectiveKind {
    pub fn name(self) -> &'static str {
        match self {
            CollectiveKind::Tp => "tp",
            CollectiveKind::Identity => "identity",
        }
    }
}

/// The repetitions every kind takes (`#[command(flatten)] common: Common`).
#[derive(clap::Args, Clone)]
pub struct Common {
    /// Timed repetitions per case.
    #[arg(long, default_value_t = 20)]
    pub reps: usize,
    /// Untimed repetitions before them.
    #[arg(long, default_value_t = 3)]
    pub warmup: usize,
}

/// `--collective`, for the kinds that run per collective (`verify`, `stages`).
#[derive(clap::Args, Clone)]
pub struct Collectives {
    /// The collectives to run each case with, in turn.
    #[arg(long = "collective", value_delimiter = ',', default_value = "tp")]
    pub list: Vec<CollectiveKind>,
}

/// The verify kernel choices of `--kernels`.
#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum KernelArg {
    Rows,
    Tiles,
}

impl KernelArg {
    pub fn kernels(self) -> Kernels {
        match self {
            KernelArg::Rows => Kernels::Rows,
            KernelArg::Tiles => Kernels::Tiles,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            KernelArg::Rows => "rows",
            KernelArg::Tiles => "tiles",
        }
    }
}

/// The head product of the verify's or the draft's calls of two or more streams (`--ragged-head`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum RaggedHeadArg {
    /// The serving rule: the tensor unit from 9 rows, `leo_head_rows` below.
    Rule,
    /// `leo_head_rows`, as without the tensor unit.
    Rows,
}

impl RaggedHeadArg {
    fn kernel(self) -> HeadKernel {
        match self {
            RaggedHeadArg::Rule => HeadKernel::Rule,
            RaggedHeadArg::Rows => HeadKernel::Rows,
        }
    }

    fn label(self) -> &'static str {
        match self {
            RaggedHeadArg::Rule => "rule",
            RaggedHeadArg::Rows => "rows",
        }
    }
}

/// The order of `n` paired arms in rep `i`: every odd rep reverses the one before, and every second rep starts one arm
/// later, so 2 n reps have each arm in each place, and next to each other, equally often.
fn turn(i: usize, n: usize) -> impl Iterator<Item = usize> {
    (0..n).map(move |j| (i / 2 + if i.is_multiple_of(2) { j } else { n - 1 - j }) % n)
}

/// `a` minus `b`, rep by rep, with the mean and the half width of its 95 % interval (normal; None below two reps).
fn paired(a: &[f64], b: &[f64]) -> Value {
    let d: Vec<f64> = a.iter().zip(b).map(|(a, b)| a - b).collect();
    let n = d.len() as f64;
    let mean = d.iter().sum::<f64>() / n;
    let half = (d.len() > 1).then(|| {
        let var = d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        1.96 * (var / n).sqrt()
    });
    json!({"mean_ms": mean, "half95_ms": half, "each_ms": d})
}

/// A collective of the run, by name.
pub struct Comm<'a> {
    pub name: &'static str,
    pub comm: &'a dyn Collective,
}

/// The probe's output: one JSON line per case, in the file and on stdout.
pub struct Sink {
    kind: &'static str,
    rank: usize,
    file: BufWriter<File>,
    digest: Sha256,
}

impl Sink {
    /// `$LEO_RUN_DIR/probe-<kind>.jsonl`.
    fn open(env: &RankEnv, kind: &'static str, rank: usize) -> Result<Sink> {
        let dir = env
            .run_dir
            .as_ref()
            .context("LEO_RUN_DIR is not set (run under leoctl run)")?;
        Sink::create(&dir.join(format!("probe-{kind}.jsonl")), kind, rank)
    }

    /// The JSON lines file `path`.
    fn create(path: &std::path::Path, kind: &'static str, rank: usize) -> Result<Sink> {
        let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
        Ok(Sink {
            kind,
            rank,
            file: BufWriter::new(file),
            digest: Sha256::new(),
        })
    }

    /// Records one case: `key` names it (the ranks compare the keys, so it holds no timing), `record` is a JSON
    /// object with its results; `event` and `rank` are added.
    pub fn case(&mut self, key: &str, record: Value) -> Result<()> {
        let line = self.write(key, record)?;
        self.file.flush()?;
        leo_obs::data_line(&line);
        Ok(())
    }

    /// [`Sink::case`] to the file alone, for records by the thousand.
    pub fn quiet(&mut self, key: &str, record: Value) -> Result<()> {
        self.write(key, record)?;
        Ok(())
    }

    fn write(&mut self, key: &str, mut record: Value) -> Result<String> {
        self.digest.update((key.len() as u64).to_le_bytes());
        self.digest.update(key.as_bytes());
        let obj = record
            .as_object_mut()
            .context("a case record is an object")?;
        obj.insert("event".into(), json!(format!("probe_{}", self.kind)));
        obj.insert("rank".into(), json!(self.rank));
        let line = serde_json::to_string(&record)?;
        writeln!(self.file, "{line}")?;
        Ok(line)
    }

    fn finish(self) -> Result<[u8; 32]> {
        let mut file = self.file;
        file.flush()?;
        Ok(self.digest.finalize().into())
    }
}

/// Opens the rank (including the draft for `draft` and `prefill --parts replay`), lines up, and checks that ranks
/// ran the same cases. `moe --weights synthetic` runs alone instead (`moe::run_alone`).
pub fn run(a: Args) -> Result<()> {
    match a.kind {
        Kind::Moe(m) if moe::alone(&m) => moe::run_alone(m),
        Kind::VerifyKernels(v) => verify_kernels::run(v),
        Kind::Boundary(b) => boundary::run(b),
        Kind::PrefillAlone(p) => prefill_alone::run(p),
        Kind::Retention(r) => retention::run(r),
        Kind::Lagged(l) => lagged::run(l),
        Kind::BatchCeilings(b) => batch_ceilings::run(b),
        kind => run_ranks(Args { kind }),
    }
}

fn run_ranks(a: Args) -> Result<()> {
    let env = RankEnv::from_env()?;
    on_mlx_thread(move || {
        let dspark = matches!(
            &a.kind,
            Kind::Draft(_)
                | Kind::DecodeOps(_)
                | Kind::BatchOps(_)
                | Kind::SpecPolicy(_)
                | Kind::PrefillOps(_)
        ) || matches!(&a.kind, Kind::Prefill(p) if p.parts.contains(&prefill::Part::Replay));
        let rank = Rank::open(env, Drafts { dspark })?;
        let r = rank.line_up().and_then(|()| run_rank(&rank, &a.kind));
        r.inspect_err(|e| {
            if let Err(x) = rank.tp.abort(&format!("probe: {e:#}")) {
                tracing::warn!("tp abort: {x:#}");
            }
        })
    })
}

fn run_rank(rank: &Rank, kind: &Kind) -> Result<()> {
    let name = match kind {
        Kind::Batch(_) => "batch",
        Kind::Verify(_) => "verify",
        Kind::VerifyBatch(_) => "verify-batch",
        Kind::Stages(_) => "stages",
        Kind::Stream(_) => "stream",
        Kind::Moe(_) => "moe",
        Kind::Draft(_) => "draft",
        Kind::VerifyKernels(_) => unreachable!("verify-kernels runs without ranks"),
        Kind::Prefill(_) => "prefill",
        Kind::PrefillOps(_) => "prefill-ops",
        Kind::DecodeOps(_) => "decode-ops",
        Kind::BatchOps(_) => "batch-ops",
        Kind::SpecPolicy(_) => "spec-policy",
        Kind::Boundary(_)
        | Kind::BatchCeilings(_)
        | Kind::PrefillAlone(_)
        | Kind::Retention(_)
        | Kind::Lagged(_) => unreachable!("runs without ranks"),
        Kind::Ceilings => "ceilings",
    };
    let identity = Identity::new(rank.rank(), rank.size());
    let mut sink = Sink::open(&rank.env, name, rank.rank())?;
    match kind {
        Kind::Batch(a) => batch::run(rank, a, &mut sink)?,
        Kind::Verify(a) => {
            verify::run(rank, a, &comms(rank, &a.collectives, &identity)?, &mut sink)?
        }
        Kind::VerifyBatch(a) => {
            verify_batch::run(rank, a, &comms(rank, &a.collectives, &identity)?, &mut sink)?
        }
        Kind::Stages(a) => {
            stages::run(rank, a, &comms(rank, &a.collectives, &identity)?, &mut sink)?
        }
        Kind::Stream(a) => stream::run(rank, a, &mut sink)?,
        Kind::Moe(a) => moe::run(rank, a, &mut sink)?,
        Kind::Draft(a) => draft::run(rank, a, &comms(rank, &a.collectives, &identity)?, &mut sink)?,
        Kind::VerifyKernels(_) => unreachable!("verify-kernels runs without ranks"),
        Kind::Prefill(a) => {
            prefill::run(rank, a, &comms(rank, &a.collectives, &identity)?, &mut sink)?
        }
        Kind::PrefillOps(a) => prefill_ops::run(rank, a, &mut sink)?,
        Kind::DecodeOps(a) => decode_ops::run(rank, a, &mut sink)?,
        Kind::BatchOps(a) => batch_ops::run(rank, a, &mut sink)?,
        Kind::SpecPolicy(a) => spec_policy::run(rank, a, &mut sink)?,
        Kind::Boundary(_)
        | Kind::BatchCeilings(_)
        | Kind::PrefillAlone(_)
        | Kind::Retention(_)
        | Kind::Lagged(_) => unreachable!("runs without ranks"),
        Kind::Ceilings => ceilings::run(rank, &mut sink)?,
    }
    let digest = sink.finish()?;
    ensure!(
        same_on_ranks(&rank.tp, digest)?,
        "the ranks ran different probe cases"
    );
    Ok(())
}

/// The collectives of `--collective`, in order.
fn comms<'a>(rank: &'a Rank, sel: &Collectives, identity: &'a Identity) -> Result<Vec<Comm<'a>>> {
    ensure!(!sel.list.is_empty(), "no --collective");
    Ok(sel
        .list
        .iter()
        .map(|c| Comm {
            name: c.name(),
            comm: match c {
                CollectiveKind::Tp => &rank.tp,
                CollectiveKind::Identity => identity,
            },
        })
        .collect())
}

/// Nearest-rank percentile of `v` (not empty).
pub fn pct(v: &[f64], p: f64) -> f64 {
    let mut a = v.to_vec();
    a.sort_by(f64::total_cmp);
    a[((p / 100.0) * (a.len() - 1) as f64).round() as usize]
}

/// Whether every float array of `outs` has a finite sum (a NaN or infinity anywhere spreads into it); other dtypes
/// are skipped.
pub fn all_finite(outs: &[Array]) -> Result<bool> {
    for a in outs {
        if !matches!(a.dtype(), Dtype::F32 | Dtype::BF16) {
            continue;
        }
        let axes: Vec<i32> = (0..a.shape().len() as i32).collect();
        let s = ops::sum(&ops::astype(a, Dtype::F32)?, &axes, false)?;
        eval(&[&s])?;
        if !s.to_vec::<f32>()?[0].is_finite() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A case's blocking-mode timings, one entry per timed rep, in ms.
pub struct Timings {
    /// Build plus evaluation.
    pub wall: Vec<f64>,
    /// Graph construction on the host.
    pub build: Vec<f64>,
    /// The building thread's CPU time.
    pub build_cpu: Vec<f64>,
    /// The evaluation call until the result is ready.
    pub eval: Vec<f64>,
    /// The evaluating thread's CPU time (the host's encoding work).
    pub eval_cpu: Vec<f64>,
    /// Whether the last rep's float outputs are all finite.
    pub finite: bool,
}

impl Timings {
    /// `record` (a JSON object) with the percentiles and `finite` added.
    pub fn record(&self, mut record: Value) -> Value {
        let obj = record.as_object_mut().expect("a case record is an object");
        obj.insert("wall_p50_ms".into(), json!(pct(&self.wall, 50.0)));
        obj.insert("wall_p90_ms".into(), json!(pct(&self.wall, 90.0)));
        obj.insert("build_p50_ms".into(), json!(pct(&self.build, 50.0)));
        obj.insert("build_cpu_p50_ms".into(), json!(pct(&self.build_cpu, 50.0)));
        obj.insert("eval_p50_ms".into(), json!(pct(&self.eval, 50.0)));
        obj.insert("eval_cpu_p50_ms".into(), json!(pct(&self.eval_cpu, 50.0)));
        obj.insert("finite".into(), json!(self.finite));
        record
    }
}

/// Blocking mode: `warmup` (at least 1) untimed and `reps` timed times, build the case's graph with `build(i)`
/// (host time), evaluate its outputs and wait; `comm` is checked after each evaluation.
pub fn measure(
    comm: &dyn Collective,
    c: &Common,
    mut build: impl FnMut(usize) -> Result<Vec<Array>>,
) -> Result<Timings> {
    ensure!(c.reps >= 1, "--reps 0");
    let warmup = c.warmup.max(1);
    let mut s = Timings {
        wall: Vec::with_capacity(c.reps),
        build: Vec::with_capacity(c.reps),
        build_cpu: Vec::with_capacity(c.reps),
        eval: Vec::with_capacity(c.reps),
        eval_cpu: Vec::with_capacity(c.reps),
        finite: true,
    };
    for i in 0..warmup + c.reps {
        let t = Timer::start();
        let outs = build(i)?;
        let (bw, bc) = (t.wall_ms(), t.cpu_ms());
        let e = Timer::start();
        eval(&outs.iter().collect::<Vec<_>>())?;
        let (ew, ec) = (e.wall_ms(), e.cpu_ms());
        comm.check()?;
        if i >= warmup {
            s.wall.push(bw + ew);
            s.build.push(bw);
            s.build_cpu.push(bc);
            s.eval.push(ew);
            s.eval_cpu.push(ec);
        }
        if i + 1 == warmup + c.reps {
            s.finite = all_finite(&outs)?;
        }
    }
    Ok(s)
}

/// The test process's native timeline, paused. A process can start only one, so its tests share the file (left to the
/// system's temporary directory).
#[cfg(test)]
fn test_timeline() -> std::path::PathBuf {
    static FILE: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    FILE.get_or_init(|| {
        let file = tempfile::NamedTempFile::new().unwrap().into_temp_path();
        let path = file.keep().unwrap();
        leo_mlx_sys::tp::timeline_start(path.to_str().unwrap(), 0).unwrap();
        ops::timeline_set_recording(false);
        path
    })
    .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_are_nearest_rank() {
        let v = [5.0, 1.0, 3.0, 2.0, 4.0];
        assert_eq!(
            (pct(&v, 50.0), pct(&v, 90.0), pct(&v, 0.0)),
            (3.0, 5.0, 1.0)
        );
    }

    /// `measure` builds warm-up + reps times, times the reps, and flags a non-finite output.
    #[test]
    fn measure_times_the_reps_and_checks_finite() {
        let _g = leo_mlx::test::gpu_lock();
        let c = Common { reps: 4, warmup: 2 };
        let mut calls = 0;
        let ok = measure(&Identity::new(0, 1), &c, |_| {
            calls += 1;
            Ok(vec![Array::from_slice(&[1.0f32, 2.0], &[2])])
        })
        .unwrap();
        assert_eq!((calls, ok.wall.len(), ok.finite), (6, 4, true));
        let bad = measure(&Identity::new(0, 1), &c, |_| {
            Ok(vec![Array::from_slice(&[f32::NAN], &[1])])
        })
        .unwrap();
        assert!(!bad.finite);
        let r = ok.record(json!({"a": 1}));
        assert!(r["wall_p50_ms"].as_f64().unwrap() >= 0.0 && r["finite"] == json!(true));
    }
}
