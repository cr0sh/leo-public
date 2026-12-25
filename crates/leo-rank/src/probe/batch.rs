//! Batched decode over independent workload prompts, with one queued step of lookahead.

use std::collections::{BTreeMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use leo_mlx::{Array, Dtype, async_eval, eval, ops};
use leo_model::probe::Timer;
use leo_model::probe::batch::{Attn, Force, Moe, Proj, step};
use leo_tp::Collective;
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{Sink, pct};
use crate::bench::{WorkloadPrompt, workload};
use crate::chat::DeepseekV41Chat;
use crate::prompts;
use crate::rank::{Rank, min_on_ranks, same_on_ranks};

const GIB: u64 = 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Projection {
    Auto,
    Rows,
    Tiles,
}
#[derive(Clone, Copy, Debug, ValueEnum)]
enum Expert {
    Auto,
    Rows,
    Mma,
}
#[derive(Clone, Copy, Debug, ValueEnum)]
enum AttnCore {
    Auto,
    Loop,
    Batched,
}

#[derive(clap::Args)]
pub struct Args {
    /// Collectives to run each case with (Identity values after layer 0 are intentionally incorrect).
    #[arg(long = "collective", value_delimiter = ',', default_value = "tp")]
    collective: Vec<super::CollectiveKind>,
    /// Workloads JSONL containing distinct tokenized prompts.
    #[arg(long)]
    prompts_jsonl: PathBuf,
    /// Select these workload sets (empty selects all).
    #[arg(long, value_delimiter = ',')]
    prompts_sets: Vec<String>,
    /// Concurrent stream counts.
    #[arg(long, value_delimiter = ',', default_values_t = [1usize, 2, 4, 6, 8])]
    batch: Vec<usize>,
    /// Pad each prompt to this context length, or 0 to leave it unchanged.
    #[arg(long, default_value_t = 0)]
    ctx: usize,
    /// Number of decode steps per case.
    #[arg(long, default_value_t = 64)]
    steps: usize,
    /// Untimed steps before the measured steps.
    #[arg(long, default_value_t = 3)]
    warmup: usize,
    /// Projection kernel override (auto uses the serving choice).
    #[arg(long, value_enum, default_value_t = Projection::Auto)]
    proj: Projection,
    /// Shared expert kernel override.
    #[arg(long, value_enum, default_value_t = Expert::Auto)]
    moe: Expert,
    /// Attention core override: the per-sequence loop or the batched core (auto: the serving choice, batched).
    #[arg(long, value_enum, default_value_t = AttnCore::Auto)]
    attn: AttnCore,
    /// Per-row temperatures, one value or one per stream (zero is greedy).
    #[arg(long, value_delimiter = ',', default_value = "0")]
    temperature: Vec<f32>,
    /// Per-row top-p values, one value or one per stream.
    #[arg(long, value_delimiter = ',', default_value = "1")]
    top_p: Vec<f32>,
    /// Per-stream RNG seed base.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Minimum available system memory across ranks.
    #[arg(long, default_value_t = 24)]
    min_headroom_gib: u64,
}

fn params(a: &Args, b: usize) -> Result<Vec<(f32, f32)>> {
    ensure!(
        (a.temperature.len() == 1 || a.temperature.len() >= b)
            && (a.top_p.len() == 1 || a.top_p.len() >= b),
        "sampling parameters must have one value or at least B values"
    );
    let mut out = Vec::with_capacity(b);
    for i in 0..b {
        let t = a.temperature[if a.temperature.len() == 1 { 0 } else { i }];
        let p = a.top_p[if a.top_p.len() == 1 { 0 } else { i }];
        ensure!(
            t.is_finite() && t >= 0.0 && p.is_finite() && p > 0.0 && p <= 1.0,
            "invalid sampling parameters"
        );
        out.push((t, p));
    }
    Ok(out)
}

fn force(a: &Args) -> Force {
    Force {
        proj: match a.proj {
            Projection::Auto => None,
            Projection::Rows => Some(Proj::Rows),
            Projection::Tiles => Some(Proj::Tiles),
        },
        moe: match a.moe {
            Expert::Auto => None,
            Expert::Rows => Some(Moe::Rows),
            Expert::Mma => Some(Moe::Mma),
        },
        attn: match a.attn {
            AttnCore::Auto => None,
            AttnCore::Loop => Some(Attn::Loop),
            AttnCore::Batched => Some(Attn::Batched),
        },
    }
}

/// Interleave sets so a mixed workload does not depend on the file's set ordering.
fn mix(prompts: Vec<WorkloadPrompt>) -> Vec<WorkloadPrompt> {
    let mut sets: BTreeMap<String, VecDeque<WorkloadPrompt>> = BTreeMap::new();
    for p in prompts {
        sets.entry(p.set.clone()).or_default().push_back(p);
    }
    let mut out = Vec::new();
    loop {
        let old = out.len();
        for rows in sets.values_mut() {
            if let Some(p) = rows.pop_front() {
                out.push(p);
            }
        }
        if out.len() == old {
            break;
        }
    }
    out
}

fn cases(batch: &[usize], forced: bool) -> Vec<(usize, bool)> {
    let mut cases = vec![(1, true)];
    cases.extend(
        batch
            .iter()
            .copied()
            .filter(|&b| b != 1 || forced)
            .map(|b| (b, false)),
    );
    cases
}

fn case_key(collective: super::CollectiveKind, batch: usize, baseline: bool) -> String {
    if matches!(collective, super::CollectiveKind::Tp) {
        format!("batch/{batch}/{baseline}")
    } else {
        format!("batch/{}/{batch}/{baseline}", collective.name())
    }
}

struct Timeline {
    file: std::io::BufWriter<File>,
    batch_case: String,
    collective: &'static str,
    batch: usize,
}

impl Timeline {
    fn event(&mut self, name: &str, start_ns: u64, end_ns: u64, id: usize) -> Result<()> {
        serde_json::to_writer(
            &mut self.file,
            &json!({
                "name": name, "start_ns": start_ns, "end_ns": end_ns, "id": id,
                "bytes": 0, "aux": self.batch, "batch_case": self.batch_case, "collective": self.collective
            }),
        )?;
        self.file.write_all(b"\n")?;
        Ok(())
    }
}

fn timeline_enabled() -> bool {
    std::env::var("LEO_TIMELINE").is_ok_and(|v| v == "1")
}

pub fn run(rank: &Rank, a: &Args, sink: &mut Sink) -> Result<()> {
    ensure!(a.steps > 0, "--steps must be positive");
    ensure!(
        !a.batch.is_empty()
            && a.batch
                .iter()
                .all(|&b| (1..=leo_model::MAX_BATCH).contains(&b)),
        "invalid --batch"
    );
    ensure!(!a.collective.is_empty(), "no --collective");
    let text = std::fs::read_to_string(&a.prompts_jsonl)
        .with_context(|| format!("reading {}", a.prompts_jsonl.display()))?;
    let workloads = mix(workload(&text, &a.prompts_sets, 0)?);
    let max_b = *a.batch.iter().max().unwrap();
    ensure!(
        workloads.len() >= max_b,
        "need at least {max_b} distinct prompts"
    );
    let chat = if a.ctx > 0 {
        Some(DeepseekV41Chat::from_file(
            &rank.env.model_dir.join("tokenizer.json"),
            rank.model.cfg.eos_token_id,
        )?)
    } else {
        None
    };
    let mut base_caches = Vec::with_capacity(max_b);
    let mut base_tokens = Vec::with_capacity(max_b);
    let mut cache_bytes = 0u64;
    let identity = leo_tp::Identity::new(rank.rank(), rank.size());
    for p in &workloads[..max_b] {
        let mut ids = p.ids.clone();
        if let Some(chat) = &chat {
            ensure!(ids.len() <= a.ctx, "prompt {} exceeds --ctx", p.id);
            if ids.len() < a.ctx {
                let mut pad = prompts::timed_prompt(chat, a.ctx - ids.len(), 0)?;
                pad.append(&mut ids);
                ids = pad;
            }
        }
        let mut prompt_digest = Sha256::new();
        for id in &ids {
            prompt_digest.update(id.to_le_bytes());
        }
        ensure!(
            same_on_ranks(&rank.tp, prompt_digest.finalize().into())?,
            "batch prompts differ on ranks"
        );
        let (last, prefix) = ids.split_last().context("empty workload prompt")?;
        let avail = min_on_ranks(&rank.tp, leo_shm::holder::available_bytes())?;
        let estimate = cache_bytes.saturating_mul(2).max(2 * GIB);
        ensure!(
            avail
                >= a.min_headroom_gib
                    .saturating_mul(GIB)
                    .saturating_add(estimate),
            "batch prefill would leave less than requested headroom"
        );
        let mut cache = rank.model.new_cache();
        if !prefix.is_empty() {
            rank.model.prefill(prefix, &mut cache, &rank.tp)?;
        }
        rank.tp.check()?;
        cache_bytes = cache_bytes.max(cache.bytes());
        base_caches.push(cache);
        base_tokens.push(Array::from_slice(&[*last], &[1]));
    }
    // Include one unforced decode baseline; B=1 auto is that same case.
    let forced = !matches!(a.proj, Projection::Auto)
        || !matches!(a.moe, Expert::Auto)
        || !matches!(a.attn, AttnCore::Auto);
    let timeline_path = if timeline_enabled() {
        Some(
            rank.env
                .run_dir
                .as_ref()
                .context("LEO_RUN_DIR is not set")?
                .join("probe-timeline.jsonl"),
        )
    } else {
        None
    };
    for collective in &a.collective {
        let comm: &dyn Collective = match collective {
            super::CollectiveKind::Tp => &rank.tp,
            super::CollectiveKind::Identity => {
                // Built once below; identity deliberately does not exchange model values.
                &identity
            }
        };
        for (b, baseline) in cases(&a.batch, forced) {
            let sampling = params(a, b)?;
            let mut caches = base_caches[..b].to_vec();
            let tokens = base_tokens[..b].to_vec();
            let available = min_on_ranks(&rank.tp, leo_shm::holder::available_bytes())?;
            let scratch = cache_bytes.saturating_mul(b as u64).saturating_mul(6) / 5;
            ensure!(
                available
                    >= a.min_headroom_gib
                        .saturating_mul(GIB)
                        .saturating_add(scratch),
                "batch decode would leave less than requested headroom"
            );
            let (wall, cpu, outputs) = execute(
                &rank.model,
                comm,
                &mut caches,
                tokens,
                &sampling,
                a.seed,
                a.steps
                    .checked_add(a.warmup)
                    .context("step count overflow")?,
                if baseline { Force::default() } else { force(a) },
                timeline_path
                    .as_ref()
                    .map(|path| -> Result<_> {
                        Ok(Timeline {
                            file: std::io::BufWriter::new(
                                OpenOptions::new().create(true).append(true).open(path)?,
                            ),
                            batch_case: case_key(*collective, b, baseline),
                            collective: collective.name(),
                            batch: b,
                        })
                    })
                    .transpose()?,
            )?;
            let mut digests = Vec::new();
            for (i, (logits, picks)) in outputs.iter().enumerate() {
                let mut h = Sha256::new();
                for x in logits.to_vec::<f32>()? {
                    h.update(x.to_bits().to_le_bytes());
                }
                for x in picks.to_vec::<i32>()? {
                    h.update(x.to_le_bytes());
                }
                let digest: [u8; 32] = h.finalize().into();
                ensure!(
                    *collective == super::CollectiveKind::Identity
                        || same_on_ranks(&rank.tp, digest)?,
                    "batch logits or tokens differ on ranks at step {i}"
                );
                digests.push(hex::encode(digest));
            }
            let wall = &wall[a.warmup..];
            let cpu = &cpu[a.warmup..];
            let total_ms: f64 = wall.iter().sum();
            let per_stream = a.steps as f64 * 1000.0 / total_ms;
            let label = |forced: String| if baseline { "auto".to_owned() } else { forced };
            sink.case(&case_key(*collective, b, baseline), json!({"batch": b, "baseline_decode": baseline, "collective": collective.name(), "identity_values_incorrect": *collective == super::CollectiveKind::Identity, "ctx": a.ctx,
            "steps": a.steps, "warmup": a.warmup, "proj": label(format!("{:?}", a.proj).to_lowercase()),
            "moe": label(format!("{:?}", a.moe).to_lowercase()), "attn": label(format!("{:?}", a.attn).to_lowercase()),
            "prompt_ids": workloads[..b].iter().map(|p| &p.id).collect::<Vec<_>>(), "wall_p50_ms": pct(wall, 50.0),
            "wall_p90_ms": pct(wall, 90.0), "build_cpu_p50_ms": pct(cpu, 50.0),
            "per_stream_tok_s": per_stream, "aggregate_tok_s": per_stream * b as f64, "step_digests": digests }))?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn execute(
    model: &leo_model::Model,
    comm: &dyn Collective,
    caches: &mut [leo_model::Cache],
    mut tokens: Vec<Array>,
    sampling: &[(f32, f32)],
    seed: u64,
    steps: usize,
    kernel_force: Force,
    mut timeline: Option<Timeline>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<(Array, Array)>)> {
    let b = tokens.len();
    let mut rngs: Vec<_> = (0..b)
        .map(|i| leo_engine::sampling::rng(seed.wrapping_add(i as u64)))
        .collect();
    let mut previous: Option<(Array, Array)> = None;
    let mut outputs = Vec::new();
    let mut wall = Vec::new();
    let mut cpu = Vec::new();
    let started = Instant::now();
    let mut last_ready = started;
    let mut previous_id: Option<usize> = None;
    for step_id in 0..steps {
        let build_start = timeline
            .as_ref()
            .map(|_| leo_mlx_sys::tp::timeline_now_ns());
        let t = Timer::start();
        let refs: Vec<&Array> = tokens.iter().collect();
        let mut cache_refs: Vec<_> = caches.iter_mut().collect();
        let logits = step(model, &refs, &mut cache_refs, comm, kernel_force)?.0;
        let u: Vec<f32> = rngs.iter_mut().map(leo_engine::sampling::uniform).collect();
        let picks = leo_model::dspark::sample::pick_token_rows(
            &logits,
            sampling,
            &Array::from_slice(&u, &[b as i32]),
        )?;
        tokens = (0..b)
            .map(|i| {
                ops::astype(
                    &ops::slice(&picks, &[i as i32], &[i as i32 + 1], &[1])?,
                    Dtype::U32,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let build_end = timeline
            .as_ref()
            .map(|_| leo_mlx_sys::tp::timeline_now_ns());
        if let (Some(timeline), Some(start), Some(end)) =
            (timeline.as_mut(), build_start, build_end)
        {
            timeline.event("batch.graph_build", start, end, step_id)?;
        }
        let build_cpu = t.cpu_ms();
        let submit_start = timeline
            .as_ref()
            .map(|_| leo_mlx_sys::tp::timeline_now_ns());
        async_eval(&[&logits, &picks])?;
        let submit_end = timeline
            .as_ref()
            .map(|_| leo_mlx_sys::tp::timeline_now_ns());
        if let (Some(timeline), Some(start), Some(end)) =
            (timeline.as_mut(), submit_start, submit_end)
        {
            timeline.event("batch.async_submit", start, end, step_id)?;
        }
        if let Some((l, p)) = previous.replace((logits, picks)) {
            let resolve_start = timeline
                .as_ref()
                .map(|_| leo_mlx_sys::tp::timeline_now_ns());
            eval(&[&l, &p])?;
            let resolve_end = timeline
                .as_ref()
                .map(|_| leo_mlx_sys::tp::timeline_now_ns());
            if let (Some(timeline), Some(start), Some(end), Some(id)) =
                (timeline.as_mut(), resolve_start, resolve_end, previous_id)
            {
                timeline.event("batch.resolve", start, end, id)?;
            }
            outputs.push((l, p));
            let now = Instant::now();
            wall.push(now.duration_since(last_ready).as_secs_f64() * 1000.0);
            last_ready = now;
        }
        previous_id = Some(step_id);
        comm.check()?;
        cpu.push(build_cpu);
    }
    if let Some((l, p)) = previous {
        let resolve_start = timeline
            .as_ref()
            .map(|_| leo_mlx_sys::tp::timeline_now_ns());
        eval(&[&l, &p])?;
        let resolve_end = timeline
            .as_ref()
            .map(|_| leo_mlx_sys::tp::timeline_now_ns());
        if let (Some(timeline), Some(start), Some(end), Some(id)) =
            (timeline.as_mut(), resolve_start, resolve_end, previous_id)
        {
            timeline.event("batch.resolve", start, end, id)?;
        }
        outputs.push((l, p));
        let now = Instant::now();
        wall.push(now.duration_since(last_ready).as_secs_f64() * 1000.0);
    }
    if let Some(timeline) = timeline.as_mut() {
        timeline.file.flush()?;
    }
    Ok((wall, cpu, outputs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(clap::Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn parses_and_validates_sampling() {
        use clap::Parser;
        let a = Cli::try_parse_from([
            "batch",
            "--prompts-jsonl",
            "x",
            "--batch",
            "2,6",
            "--temperature",
            "0,0.7",
            "--top-p",
            "1,0.9",
            "--proj",
            "tiles",
            "--attn",
            "loop",
            "--collective",
            "tp,identity",
        ])
        .unwrap()
        .args;
        assert_eq!(a.batch, [2, 6]);
        assert_eq!(
            a.collective.iter().map(|c| c.name()).collect::<Vec<_>>(),
            ["tp", "identity"]
        );
        assert_eq!(params(&a, 2).unwrap(), [(0.0, 1.0), (0.7, 0.9)]);
        assert!(params(&a, 6).is_err());
        assert_eq!(force(&a).attn, Some(Attn::Loop));
        assert_eq!(force(&a).proj, Some(Proj::Tiles));
    }

    #[test]
    fn mixes_sets_without_repeating_items() {
        let make = |set: &str, id: u32| WorkloadPrompt {
            id: json!(id),
            set: set.into(),
            ids: vec![id],
            continuation: None,
        };
        let mixed = mix(vec![make("a", 1), make("a", 2), make("b", 3), make("b", 4)]);
        assert_eq!(
            mixed
                .iter()
                .map(|p| p.id.as_u64().unwrap())
                .collect::<Vec<_>>(),
            [1, 3, 2, 4]
        );
    }

    #[test]
    fn unforced_baseline_is_not_duplicated() {
        assert_eq!(
            cases(&[1, 2, 4], false),
            [(1, true), (2, false), (4, false)]
        );
        assert_eq!(cases(&[1, 2], true), [(1, true), (1, false), (2, false)]);
        assert_eq!(cases(&[2], false), [(1, true), (2, false)]);
        assert_eq!(
            case_key(crate::probe::CollectiveKind::Tp, 4, false),
            "batch/4/false"
        );
        assert_eq!(
            case_key(crate::probe::CollectiveKind::Identity, 4, false),
            "batch/identity/4/false"
        );
    }

    #[test]
    fn timeline_event_records_case_collective_and_step_id() -> Result<()> {
        let path =
            std::env::temp_dir().join(format!("leo-probe-timeline-{}.jsonl", std::process::id()));
        let file = File::create(&path)?;
        let mut timeline = Timeline {
            file: std::io::BufWriter::new(file),
            batch_case: "batch/identity/4/false".into(),
            collective: "identity",
            batch: 4,
        };
        timeline.event("batch.graph_build", 10, 20, 7)?;
        timeline.file.flush()?;
        let row: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
        assert_eq!(row["name"], "batch.graph_build");
        assert_eq!(row["start_ns"], 10);
        assert_eq!(row["end_ns"], 20);
        assert_eq!(row["id"], 7);
        assert_eq!(row["bytes"], 0);
        assert_eq!(row["aux"], 4);
        assert_eq!(row["batch_case"], "batch/identity/4/false");
        assert_eq!(row["collective"], "identity");
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn reduced_model_probe_and_nll_smoke() -> Result<()> {
        use leo_model::Cache;
        let _lock = leo_mlx::test::gpu_lock();
        let model = leo_model::fixtures::Weights::reduced()?.model(1)?;
        let comm = leo_tp::Identity::new(1, 2);
        let refs = leo_model::fixtures::bundle("refs");
        let values: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(refs.file("s1/tokens.json"))?)?;
        let ids: Vec<u32> = values["decode_input_ids"]
            .as_array()
            .context("decode ids")?
            .iter()
            .take(4)
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        ensure!(ids.len() == 4, "need four decode inputs");
        let prefill = refs.file("s1/prefill.safetensors");
        let fresh = || Cache::load(&prefill, &model);
        let base = vec![fresh()?, fresh()?];
        let base_digests: Vec<_> = base.iter().map(Cache::digest).collect();
        let mut caches = base.clone();
        let tokens = vec![
            Array::from_slice(&[ids[0]], &[1]),
            Array::from_slice(&[ids[1]], &[1]),
        ];
        let (wall, cpu, outputs) = execute(
            &model,
            &comm,
            &mut caches,
            tokens,
            &[(0.0, 1.0); 2],
            0,
            2,
            Force::default(),
            None,
        )?;
        assert_eq!((wall.len(), cpu.len(), outputs.len()), (2, 2, 2));
        assert_eq!(
            base.iter().map(Cache::digest).collect::<Vec<_>>(),
            base_digests
        );
        let mut caches = base.clone();
        let mut alone = caches.clone();
        let (plain, batch, l2, digests) = crate::nll::compare_batch(
            &model,
            &comm,
            &mut caches,
            &mut alone,
            &ids[..2],
            &[vec![ids[2], ids[3]], vec![ids[3]]],
        )?;
        assert_eq!(
            (plain[0].len(), batch[1].len(), l2[0].len(), digests.len()),
            (2, 1, 2, 2)
        );
        assert!(l2.iter().flatten().all(|&x| x == 0.0), "{l2:?}");
        assert_eq!(plain, batch);
        leo_obs::data_line(json!({"probe_steps": outputs.len(), "batch": 2,
            "nll_lengths": plain.iter().map(Vec::len).collect::<Vec<_>>(), "rel_l2": l2}));
        Ok(())
    }
}
