//! `probe lagged`: does a second one-row chain, a little behind the first, read its weights from the system cache? Two
//! tokens as two chains through plain decode's trunk against the two-row verify trunk on both, on one Mac with its
//! resident weights and no peer (docs/ops.md, "Decode operator profile").
//!
//! Records, by `kind`: `setup` (the tokens' position); `arm` (its name and the distinct `experts` that a layer reads for
//! both tokens); `time`, as `probe decode-ops` writes it, per arm in the untraced and the traced rounds; `end`.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use leo_mlx_sys::tp::{timeline_enabled, timeline_now_ns};
use leo_model::probe::lagged::{Lagged, Order, Pass, Shared, Shifted};
use leo_model::{Config, Model};
use leo_shm::holder;
use leo_tp::Identity;
use serde_json::json;

use super::Sink;
use super::decode_ops::{LeadIn, order, recording, request};
use crate::env::RankEnv;
use crate::rank::{MLX_CACHE_LIMIT, on_mlx_thread};

#[derive(clap::Args, Clone)]
pub struct Args {
    /// Cases of `tools/decode-profile.py workload`.
    #[arg(long)]
    workload: PathBuf,
    #[arg(long, default_value = "long-0")]
    case: String,
    /// The case's first tokens to take. The last two go through the arms, behind a prefill of the others.
    #[arg(long, default_value_t = 277)]
    tokens: usize,
    #[arg(long, default_value_t = 120)]
    rounds: usize,
    /// Start no further pair of rounds after this much time in them.
    #[arg(long, default_value_t = 45)]
    budget_s: u64,
    /// Leave out `two-other`, and with it the second model.
    #[arg(long)]
    no_other: bool,
    /// Mirror the order within each round, for a replication.
    #[arg(long)]
    reverse: bool,
}

/// The ranks that the segment's weights are split over.
const SIZE: usize = 2;
/// Both models' derived tensors, the caches and the lead-in.
const PEAK_BYTES: u64 = 8_000_000_000;
/// Memory a run leaves available (AGENTS.md).
const MIN_FREE: u64 = 24_000_000_000;

const fn two(other: bool, order: Order) -> Pass {
    Pass::Two { other, order }
}

const ARMS: [(&str, Pass); 7] = [
    ("merged", Pass::Merged { sums: false }),
    ("repeat", Pass::Merged { sums: false }),
    ("merged-sums", Pass::Merged { sums: true }),
    ("two-same", two(false, Order::Free)),
    ("one", Pass::One),
    ("two-serial", two(false, Order::Serial)),
    ("two-other", two(true, Order::Free)),
];

pub fn run(a: Args) -> Result<()> {
    let env = RankEnv::from_env()?;
    on_mlx_thread(move || {
        let started = Instant::now();
        let rank = std::env::var("MLX_RANK").context("MLX_RANK")?.parse()?;
        let dir = env.run_dir.as_ref().context("LEO_RUN_DIR")?;
        ensure!(
            timeline_enabled() && a.rounds >= 4,
            "lagged needs LEO_TIMELINE=1 and at least four rounds"
        );
        recording(false)?;
        let _lock = leo_mlx::test::gpu_lock_for(PEAK_BYTES);
        ensure!(
            holder::leaves_min_free(holder::available_bytes(), PEAK_BYTES, MIN_FREE),
            "lagged needs {PEAK_BYTES} bytes with {MIN_FREE} left"
        );
        leo_mlx::memory::set_cache_limit(MLX_CACHE_LIMIT);
        let cfg = Config::from_dir(&env.model_dir)?;
        // The resident segment under a lease with --shm attach, else the files (the reduced model's).
        let weights = match &env.attach {
            Some(a) => leo_weights::open_leased(&env.model_dir, &env.segment_lease(a)?)?,
            None => leo_weights::open(&env.model_dir)?,
        };
        let weights = Shared::new(weights.as_ref());
        let model = Model::load_rank(&weights, &cfg, rank, SIZE)?;
        let shifted = Shifted {
            source: &weights,
            layers: cfg.n_layers(),
        };
        let other = (!a.no_other)
            .then(|| Model::load_rank(&shifted, &cfg, rank, SIZE))
            .transpose()?;
        let (_, prompt, _) = request(&env.model_dir, &cfg, &a.workload, &a.case)?;
        let prompt = prompt
            .get(..a.tokens)
            .context("the case has fewer tokens")?;
        let lagged = Lagged::new(&model, other.as_ref(), prompt)?;
        let mut sink = Sink::open(&env, "lagged", rank)?;
        let setup = json!({"kind": "setup", "case": a.case, "pos": a.tokens - 2, "ids": prompt[a.tokens - 2..],
            "planned": a.rounds, "reverse": a.reverse});
        sink.case("setup", setup)?;
        measure(&a, &lagged, cfg.dim(), &mut sink)?;
        sink.finish()?;
        tracing::info!(dir = %dir.display(), seconds = started.elapsed().as_secs(), "lagged done");
        Ok(())
    })
}

fn measure(a: &Args, lagged: &Lagged<'_>, dim: usize, sink: &mut Sink) -> Result<()> {
    let comm = Identity::new(0, 1);
    let lead = LeadIn::new(&comm, dim)?;
    let arms = &ARMS[..ARMS.len() - usize::from(a.no_other)];
    for &(name, pass) in arms {
        lagged.run(pass, true, &|| lead.run())?;
        let experts = lagged.distinct_experts(pass)?;
        sink.case(
            name,
            json!({"kind": "arm", "arm": name, "experts": experts}),
        )?;
    }
    let mut samples = vec![Vec::new(); arms.len()];
    let mut done = 0;
    let started = Instant::now();
    while done < a.rounds && (done % 2 == 1 || started.elapsed().as_secs() < a.budget_s) {
        // Every second pair of rounds, so that a run that the budget ends has at most one untraced pair more than traced.
        let trace = done / 2 % 2 == 1;
        recording(trace)?;
        for i in order(arms.len(), done, 0x1a66ed, a.reverse) {
            let m = lagged.run(arms[i].1, false, &|| lead.run())?;
            samples[i].push((done, trace, m, [lead.ended(), timeline_now_ns()]));
        }
        done += 1;
    }
    recording(true)?;
    for ((name, _), samples) in arms.iter().zip(&samples) {
        for trace in [false, true] {
            let mine = samples.iter().filter(|s| s.1 == trace).collect::<Vec<_>>();
            if mine.is_empty() {
                continue;
            }
            let row = json!({"kind": "time", "arm": name, "trace": u8::from(trace),
                "round": mine.iter().map(|s| s.0).collect::<Vec<_>>(),
                "wall_us": mine.iter().map(|s| s.2.wall_us).collect::<Vec<_>>(),
                "build_us": mine.iter().map(|s| s.2.build_us).collect::<Vec<_>>(),
                "window_ns": mine.iter().map(|s| s.3).collect::<Vec<_>>()});
            sink.case(&format!("{name}:{trace}"), row)?;
        }
    }
    sink.case("end", json!({"kind": "end", "completed": done}))
}
