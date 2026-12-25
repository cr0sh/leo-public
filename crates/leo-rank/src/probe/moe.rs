//! `probe moe`: the verify MoE's kernel paths (`--path`: rows, tiles, grouped, grouped-rows and the grouped path's
//! prefixes) timed alone over every layer on replayed route sets (`--routes DIR`, `--sets`), with the routes injected
//! as gate scores (`leo_model::probe::moe`). Every set first byte-compares the grouped path with the tiles (on blocks
//! of at most 16 rows) and the grouped-rows path with the rows kernels on every layer of sample 0 and fails on any
//! difference, whichever paths `--path` times.
//!
//! The paths are timed interleaved: each rep runs every path once on the same sample, in order on even reps and in
//! reverse on odd ones; a case records the ms per layer (p50, and min / p10 / p90 / max as the spread), the mean
//! distinct experts per layer and the GB/s on the distinct experts' bytes (`gb_s_routed`: distinct × one routed
//! expert, the numerator of every path; `gb_s`: plus the shared expert). No collective runs.
//!
//! `--weights model` (the default) runs under `leoctl run` on both ranks, each on its own layers' experts.
//! `--weights synthetic` runs alone on one Mac without `leoctl` (no TP, no weight segment): random weights at the
//! model's per-rank shapes (`--size`) in `--copies` copies that the layers cycle through; it holds the GPU test lock
//! and writes the case lines to `--out` (and stdout).

use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use leo_model::Config;
use leo_model::probe::moe::{MoeProbe, Path as MoePath, Routes};
use serde_json::json;

use super::{Common, Sink, pct};
use crate::rank::on_mlx_thread;

/// Layers of a route set.
const LAYERS: usize = 40;
/// Memory a synthetic run leaves available (AGENTS.md).
const MIN_FREE: u64 = 24_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum PathArg {
    Rows,
    Tiles,
    Grouped,
    GroupedRows,
    GroupedPlan,
    GroupedUp,
    GroupedDown,
}

impl PathArg {
    fn path(self) -> MoePath {
        match self {
            PathArg::Rows => MoePath::Rows,
            PathArg::Tiles => MoePath::Tiles,
            PathArg::Grouped => MoePath::Grouped,
            PathArg::GroupedRows => MoePath::GroupedRows,
            PathArg::GroupedPlan => MoePath::GroupedPlan,
            PathArg::GroupedUp => MoePath::GroupedUp,
            PathArg::GroupedDown => MoePath::GroupedDown,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum WeightsArg {
    /// The model's own layers (under `leoctl run`).
    Model,
    /// Random weights at the model's per-rank shapes, one Mac, without `leoctl`.
    Synthetic,
}

#[derive(clap::Args)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    /// The directory of the route sets (`<name>.bin`; docs/ops.md, "Measurement tools").
    #[arg(long)]
    pub routes: PathBuf,
    /// The route sets to run, by name (`b<R>`: R rows of independent streams; `v<S>x<K>`: S sequences of K adjacent
    /// verify rows); default every set in `--routes`, by rows.
    #[arg(long, value_delimiter = ',')]
    pub sets: Vec<String>,
    /// The paths, timed interleaved (the tiles only up to 16 rows).
    #[arg(long, value_delimiter = ',', default_value = "rows,tiles,grouped")]
    pub path: Vec<PathArg>,
    /// Whose weights the experts read.
    #[arg(long, value_enum, default_value_t = WeightsArg::Model)]
    pub weights: WeightsArg,
    /// Synthetic: copies of the weights the layers cycle through.
    #[arg(long, default_value_t = 3)]
    pub copies: usize,
    /// Synthetic: the TP size whose per-rank shapes the weights take.
    #[arg(long, default_value_t = 2)]
    pub size: usize,
    /// Synthetic: the model metadata dir (default `<data>/models/flash-1017`).
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    /// Synthetic: the JSON lines file to write.
    #[arg(long)]
    pub out: Option<PathBuf>,
}

/// The route sets of `a`, by rows then name.
fn sets(a: &Args) -> Result<Vec<(String, usize)>> {
    let mut v = Vec::new();
    if a.sets.is_empty() {
        for e in std::fs::read_dir(&a.routes)
            .with_context(|| format!("reading {}", a.routes.display()))?
        {
            let p = e?.path();
            if p.extension().is_some_and(|x| x == "bin")
                && let Some(name) = p.file_stem().and_then(|s| s.to_str())
                && let Some(r) = Routes::rows_of_name(name)
            {
                v.push((name.to_string(), r));
            }
        }
    } else {
        for name in &a.sets {
            let r = Routes::rows_of_name(name)
                .with_context(|| format!("route set {name}: want b<R> or v<S>x<K>"))?;
            v.push((name.clone(), r));
        }
    }
    ensure!(!v.is_empty(), "no route sets in {}", a.routes.display());
    v.sort_by(|x, y| (x.1, &x.0).cmp(&(y.1, &y.0)));
    Ok(v)
}

/// Every set of `a` on `probe`, one case line per (set, path).
pub fn run_probe(probe: &MoeProbe, a: &Args, sink: &mut Sink) -> Result<()> {
    ensure!(!a.path.is_empty(), "no --path");
    let (topk, _) = probe.routing();
    let (routed, shared) = probe.expert_bytes();
    for (name, rows) in sets(a)? {
        let routes = Routes::read(&a.routes.join(format!("{name}.bin")), LAYERS, topk)?;
        let distinct = routes.mean_distinct();
        let p = probe.prepare(&routes, 0x6d6f65)?;
        for (grouped, band) in [
            (MoePath::Grouped, MoePath::Tiles),
            (MoePath::GroupedRows, MoePath::Rows),
        ] {
            let (diff, idx_equal) = probe.compare(&p, 0, grouped)?;
            ensure!(
                diff == 0 && idx_equal,
                "{name}: {} differs from {} ({diff} outputs, idx equal {idx_equal})",
                grouped.name(),
                band.name()
            );
        }
        let paths: Vec<MoePath> = a
            .path
            .iter()
            .map(|x| x.path())
            .filter(|x| x.takes(rows))
            .collect();
        let t = probe.time(&p, &paths, a.common.warmup, a.common.reps)?;
        for (path, ms) in paths.iter().zip(&t) {
            let p50 = pct(ms, 50.0);
            let gb_s = |bytes: f64| bytes / (p50 * 1e-3) / 1e9;
            sink.case(
                &format!("{name} {}", path.name()),
                json!({
                    "set": name,
                    "rows": rows,
                    "path": path.name(),
                    "samples": routes.samples(),
                    "distinct": distinct,
                    "reps": a.common.reps,
                    "ms_per_layer_p50": p50,
                    "ms_per_layer_min": pct(ms, 0.0),
                    "ms_per_layer_p10": pct(ms, 10.0),
                    "ms_per_layer_p90": pct(ms, 90.0),
                    "ms_per_layer_max": pct(ms, 100.0),
                    "gb_s_routed": gb_s(distinct * routed as f64),
                    "gb_s": gb_s(distinct * routed as f64 + shared as f64),
                    "grouped_bitwise_tiles": true,
                    "grouped_rows_bitwise_rows": true,
                }),
            )?;
        }
    }
    Ok(())
}

/// `--weights synthetic`: alone on this Mac, under the GPU test lock.
pub fn run_alone(a: Args) -> Result<()> {
    on_mlx_thread(move || {
        let model_dir = match &a.model_dir {
            Some(d) => d.clone(),
            None => leo_paths::Paths::from_env()?.model_meta(),
        };
        let cfg = Config::from_dir(&model_dir)?;
        let out = a
            .out
            .clone()
            .context("--weights synthetic needs --out (the JSON lines file)")?;
        let _gpu = leo_mlx::test::gpu_lock();
        let probe = MoeProbe::synthetic(&cfg, a.size, a.copies, 0x5eed)?;
        let free = leo_shm::holder::available_bytes();
        ensure!(
            free >= MIN_FREE,
            "{free} bytes available after the synthetic weights, want at least {MIN_FREE}"
        );
        let mut sink = Sink::create(&out, "moe", 0)?;
        run_probe(&probe, &a, &mut sink)?;
        sink.finish()?;
        Ok(())
    })
}

/// `--weights model`: this rank's layers.
pub fn run(rank: &crate::rank::Rank, a: &Args, sink: &mut Sink) -> Result<()> {
    ensure!(
        a.weights == WeightsArg::Model,
        "--weights synthetic runs without leoctl"
    );
    run_probe(&MoeProbe::of_model(&rank.model)?, a, sink)
}

/// Whether the args run alone (no rank, no TP).
pub fn alone(a: &Args) -> bool {
    a.weights == WeightsArg::Synthetic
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

    #[test]
    fn args_parse() {
        let a = Cli::try_parse_from(["moe", "--routes", "r"]).unwrap().args;
        assert_eq!(a.path, [PathArg::Rows, PathArg::Tiles, PathArg::Grouped]);
        assert!(!alone(&a) && a.sets.is_empty());
        let a = Cli::try_parse_from([
            "moe",
            "--routes",
            "r",
            "--sets",
            "b9,v6x5",
            "--path",
            "tiles,grouped-rows,grouped-up",
            "--weights",
            "synthetic",
        ])
        .unwrap()
        .args;
        assert!(alone(&a));
        assert_eq!(a.path[1].path(), MoePath::GroupedRows);
        assert_eq!(a.path[2].path(), MoePath::GroupedUp);
        assert_eq!(sets(&a).unwrap(), [("b9".into(), 9), ("v6x5".into(), 30)]);
        assert!(
            Cli::try_parse_from(["moe"]).is_err(),
            "--routes is required"
        );
    }
}
