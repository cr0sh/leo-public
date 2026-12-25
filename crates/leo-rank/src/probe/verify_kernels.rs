//! `probe verify-kernels`: the kernels of a ragged verify cycle (N rows of several streams, each stream at its own
//! context) timed alone on one Mac at the model's per-rank shapes (`leo_model::probe::verify_kernels`): the bq
//! attention's scores, pv and o_merge (alone and as the whole chain over the 40 layers), the join of the streams'
//! compressed parts, and for each class of index layers the scores, the padded select and layer 20's tile top-k.
//!
//! Runs alone like `probe moe --weights synthetic`: no `leoctl run`, no TP, no weight segment. It holds the GPU test
//! lock (inside `leoctl acquire` the run's nested one), checks that 24 GB stay available after its arrays are built
//! and writes one JSON line per (context, layout, arm, part) to `--out` and stdout.
//!
//! A case is a layout of streams: `--rows N` is N rows as streams of 5 rows (the last one shorter), `--mix` is `SxR`
//! (S streams of R rows) or `a-b-c` (each stream's rows). Every stream is at `--ctx` tokens. The chain of a case
//! evaluates the layers one after another (each layer's input depends on the previous layer's output); a record
//! holds the chain's evaluation time over `--reps` reps (`ms_*`: the part's chain per verify cycle, net of the links
//! that make it a chain: `link_ms_p50`), the host's graph build included in `wall_ms_p50`, and the TFLOPS of the
//! launched work (`tflops`: the attention counts q.k and p.v over every 64-key block of every row, the index scores
//! every key of every row's width).

use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use leo_model::Config;
use leo_model::probe::verify_kernels::{
    AttnArm, IndexArm, PartTime, Probe, layout_name, layout_of_rows, parse_mix,
};
use serde_json::json;

use super::{Common, Sink, pct};
use crate::rank::on_mlx_thread;

/// Memory a run leaves available (AGENTS.md).
const MIN_FREE: u64 = 24_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum AttnArg {
    /// The ragged bq launch.
    Bq,
    /// The multi-query kernels (byte-compared with bq first).
    Mq,
}

impl AttnArg {
    fn arm(self) -> AttnArm {
        match self {
            AttnArg::Bq => AttnArm::Bq,
            AttnArg::Mq => AttnArm::Mq,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum IndexArg {
    /// `deepseek_v41_packed_index_mma` per stream, one padded select.
    Native,
    /// `leo_index_ragged_*`: one dispatch for all streams' rows, one select over its output.
    Ragged,
}

impl IndexArg {
    fn arm(self) -> IndexArm {
        match self {
            IndexArg::Native => IndexArm::Native,
            IndexArg::Ragged => IndexArm::Ragged,
        }
    }
}

#[derive(clap::Args)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    /// Context of every stream, in tokens.
    #[arg(long, value_delimiter = ',', default_values_t = [2048usize, 16384, 131072])]
    pub ctx: Vec<usize>,
    /// Layouts of N rows as streams of 5 rows.
    #[arg(long, value_delimiter = ',', default_values_t = [2usize, 6, 12, 18, 24, 30, 32])]
    pub rows: Vec<usize>,
    /// Ragged layouts: `SxR` (S streams of R rows) or `a-b-c` (each stream's rows); `--mix ''` for none.
    #[arg(long, value_delimiter = ',', default_values_t = ["6x5".to_string(), "5x6".to_string(), "8x4".to_string(), "6-5-5-4-3-2".to_string()])]
    pub mix: Vec<String>,
    /// The attention arms to time (none: skip the attention).
    #[arg(long, value_delimiter = ',', default_value = "bq")]
    pub attn: Vec<AttnArg>,
    /// The index arms to time (none: skip the index).
    #[arg(long, value_delimiter = ',', default_value = "native")]
    pub index: Vec<IndexArg>,
    /// The TP size whose per-rank shapes the kernels take.
    #[arg(long, default_value_t = 2)]
    pub size: usize,
    /// The model metadata dir (default `<data>/models/flash-1017`).
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    /// The JSON lines file to write.
    #[arg(long)]
    pub out: PathBuf,
}

/// The layouts of `a`: the row counts, then the mixes.
pub fn layouts(a: &Args) -> Result<Vec<Vec<usize>>> {
    let mut v: Vec<Vec<usize>> = Vec::new();
    for &n in &a.rows {
        ensure!(n >= 1, "--rows {n}");
        v.push(layout_of_rows(n));
    }
    for m in a.mix.iter().filter(|m| !m.is_empty()) {
        v.push(parse_mix(m)?);
    }
    ensure!(!v.is_empty(), "no --rows or --mix");
    Ok(v)
}

/// The JSON of one timed part of a case.
fn record(ctx: usize, layout: &[usize], group: &str, arm: &str, t: &PartTime) -> serde_json::Value {
    let p50 = pct(&t.eval_ms, 50.0);
    let link = if t.link_ms.is_empty() {
        0.0
    } else {
        pct(&t.link_ms, 50.0)
    };
    let net = (p50 - link).max(f64::MIN_POSITIVE);
    json!({
        "ctx": ctx,
        "layout": layout_name(layout),
        "rows": layout.iter().sum::<usize>(),
        "streams": layout,
        "group": group,
        "arm": arm,
        "part": t.part,
        "class": t.class,
        "layers": t.layers,
        "reps": t.eval_ms.len(),
        "ms_p50": net,
        "ms_p10": pct(&t.eval_ms, 10.0) - link,
        "ms_p90": pct(&t.eval_ms, 90.0) - link,
        "ms_min": pct(&t.eval_ms, 0.0) - link,
        "ms_max": pct(&t.eval_ms, 100.0) - link,
        "eval_ms_p50": p50,
        "link_ms_p50": link,
        "wall_ms_p50": pct(&t.wall_ms, 50.0),
        "ms_per_layer": net / t.layers.max(1) as f64,
        "gflop": t.flops / 1e9,
        "tflops": (t.flops > 0.0).then(|| t.flops / (net * 1e-3) / 1e12),
        "mb": t.bytes / 1e6,
        "gb_s": (t.bytes > 0.0).then(|| t.bytes / (net * 1e-3) / 1e9),
    })
}

pub fn run(a: Args) -> Result<()> {
    on_mlx_thread(move || {
        let model_dir = match &a.model_dir {
            Some(d) => d.clone(),
            None => leo_paths::Paths::from_env()?.model_meta(),
        };
        let cfg = Config::from_dir(&model_dir)?;
        // The capture request is checked against the raw arguments before any layout is built from them.
        let request = super::capture::gate(Some(&a))?;
        let layouts = layouts(&a)?;
        let streams = layouts.iter().map(Vec::len).max().unwrap_or(0);
        let _gpu = leo_mlx::test::gpu_lock();
        let probe = Probe::new(cfg, a.size)?;
        // Opt-in GPU capture of one extra warm iteration of the first timed chain (`capture.rs`).
        let capture_rank = request.as_ref().map(|r| r.rank);
        let capture = match request {
            Some(req) => Some(super::capture::arm(&req, &a, &layouts)?),
            None => None,
        };
        let mut sink = Sink::create(&a.out, "verify-kernels", 0)?;
        for &ctx in &a.ctx {
            let pool = probe.pool(ctx, streams, 0x76657266)?;
            let free = leo_shm::holder::available_bytes();
            ensure!(
                free >= MIN_FREE,
                "{free} bytes available with the {streams} streams of {ctx} tokens, want at least {MIN_FREE}"
            );
            for layout in &layouts {
                let (reps, warmup) = (a.common.reps, a.common.warmup);
                for arg in &a.attn {
                    let arm = arg.arm();
                    for t in probe.attn_cases(arm, &pool, layout, reps, warmup)? {
                        let key = format!(
                            "{ctx} {} attn {} {}",
                            layout_name(layout),
                            arm.name(),
                            t.part
                        );
                        sink.case(&key, record(ctx, layout, "attn", arm.name(), &t))?;
                    }
                }
                for arg in &a.index {
                    let arm = arg.arm();
                    for t in probe.index_cases(arm, &pool, layout, reps, warmup)? {
                        let key = format!(
                            "{ctx} {} index {} {} {}",
                            layout_name(layout),
                            arm.name(),
                            t.class,
                            t.part
                        );
                        sink.case(&key, record(ctx, layout, "index", arm.name(), &t))?;
                    }
                }
                let free = leo_shm::holder::available_bytes();
                ensure!(
                    free >= MIN_FREE,
                    "{free} bytes available after the layout {}, want at least {MIN_FREE}",
                    layout_name(layout)
                );
            }
        }
        if let (Some(path), Some(rank)) = (capture, capture_rank) {
            ensure!(
                leo_model::probe::verify_kernels::take_capture().is_some(),
                "the GPU capture never ran (no kernel chain was timed)"
            );
            sink.case(
                "gpu-capture",
                json!({"gpu_capture": path.display().to_string(), "capture_rank": rank, "part": "first timed chain"}),
            )?;
        }
        sink.finish().map(|_| ()).context("closing the output")
    })
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use leo_mlx::test::gpu_lock;

    use super::*;

    #[derive(clap::Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn args_and_layouts() {
        let a = Cli::try_parse_from(["vk", "--out", "o.jsonl"])
            .unwrap()
            .args;
        let l = layouts(&a).unwrap();
        assert_eq!(l[0], [2]);
        assert_eq!(l[5], [5, 5, 5, 5, 5, 5]);
        assert_eq!(l[6], [5, 5, 5, 5, 5, 5, 2]);
        assert_eq!(l[7], [5; 6]);
        assert_eq!(l[10], [6, 5, 5, 4, 3, 2]);
        assert_eq!(layout_name(&l[8]), "5x6");
        assert!(Cli::try_parse_from(["vk"]).is_err(), "--out is required");
        let a = Cli::try_parse_from(["vk", "--out", "o", "--mix", "2x40"])
            .unwrap()
            .args;
        assert!(layouts(&a).is_err(), "more rows than the verify trunk's");
    }

    /// Every arm of a tiny layout at a short context runs, the records are finite and the case keys are stable.
    #[test]
    fn arms_run_on_tiny_shapes() {
        let _g = gpu_lock();
        let cfg = Config::from_dir(&leo_paths::reduced_model()).unwrap();
        let run = || {
            let probe = Probe::new(cfg.clone(), 2).unwrap();
            let layout = [3usize, 2];
            let pool = probe.pool(1024, layout.len(), 7).unwrap();
            let mut keys = Vec::new();
            let mut parts = probe.attn_cases(AttnArm::Bq, &pool, &layout, 2, 1).unwrap();
            parts.extend(probe.attn_cases(AttnArm::Mq, &pool, &layout, 2, 1).unwrap());
            parts.extend(
                probe
                    .index_cases(IndexArm::Native, &pool, &layout, 2, 1)
                    .unwrap(),
            );
            parts.extend(
                probe
                    .index_cases(IndexArm::Ragged, &pool, &layout, 2, 1)
                    .unwrap(),
            );
            for t in &parts {
                let r = record(1024, &layout, "x", "y", t);
                assert!(r["ms_p50"].as_f64().unwrap() > 0.0, "{}", t.part);
                assert!(t.eval_ms.iter().all(|m| m.is_finite()));
                keys.push(format!("{} {}", t.class, t.part));
            }
            keys
        };
        let a = run();
        assert_eq!(a, run());
        for p in [
            "bq_all",
            "bq_scores",
            "bq_pv",
            "bq_o_merge",
            "mq_all",
            "mq_scores",
            "mq_pv_merge",
            "concat",
            "index_scores",
            "pad_concat",
            "select",
            "tile_topk",
        ] {
            assert!(a.iter().any(|k| k.ends_with(p)), "no {p} in {a:?}");
        }
        assert!(a.iter().any(|k| k.starts_with("cand ")));
    }

    /// The capture of the tiny-shape workload: one extra warm chain inside a capture writes a trace and the rep
    /// timings are unchanged in count. Run with `MTL_CAPTURE_ENABLED=1`; the trace lives under a temp dir.
    #[test]
    #[ignore = "needs MTL_CAPTURE_ENABLED=1 in the environment and the GPU"]
    fn capture_of_a_tiny_chain_writes_a_trace() {
        use leo_model::probe::verify_kernels::{arm_capture, take_capture};
        let _g = gpu_lock();
        let tmp = tempfile::tempdir().unwrap();
        let out = crate::probe::capture::output(tmp.path(), "t").unwrap();
        let cfg = Config::from_dir(&leo_paths::reduced_model()).unwrap();
        let probe = Probe::new(cfg, 2).unwrap();
        let layout = [3usize, 2];
        let pool = probe.pool(1024, layout.len(), 7).unwrap();
        arm_capture(out.clone());
        let parts = probe.attn_cases(AttnArm::Bq, &pool, &layout, 2, 1).unwrap();
        assert!(parts.iter().all(|p| p.eval_ms.len() == 2));
        assert_eq!(take_capture().as_deref(), Some(out.as_path()));
        assert!(take_capture().is_none(), "one capture per arming");
        assert!(out.exists());
        let size: u64 = walk(&out);
        assert!(size > 0, "empty trace");
    }

    fn walk(p: &std::path::Path) -> u64 {
        match std::fs::read_dir(p) {
            Ok(rd) => rd.map(|e| walk(&e.unwrap().path())).sum(),
            Err(_) => std::fs::metadata(p).map_or(0, |m| m.len()),
        }
    }
}
