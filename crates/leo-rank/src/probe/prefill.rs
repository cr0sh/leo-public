//! `probe prefill`: where the fixed per-prompt cost of a prefill pass goes, at prompt lengths `--rows` (P) and
//! starting contexts `--ctx` (0: a fresh cache). Per case (`leo_model::probe::prefill` has the pieces):
//!
//! - `prefill`: the whole `Model::prefill` of P tokens (`own`), with the DSpark taps (`own_taps`), and with the MoE
//!   skipped (`skip`: zeros and no sum, i.e. everything but the MoE half), per collective: wall time and the calling
//!   thread's CPU time (the host's graph building and encoding; the pass overlaps it with the GPU). `own - skip` is
//!   the MoE half with its JACCL sum. `gate` / `sort` run only the MoE's router (and its sort of the routes by
//!   expert), then zeros and no sum: `gate - skip` is the router, `sort - gate` the sort. With `--dump-routes DIR`,
//!   one more untimed `own` pass per length and context records the router's expert ids of every (chunk, layer);
//!   the last rank writes them to DIR ([`RouteDump`]) for the one-Mac MoE stage bench (`prefill_moe_bench
//!   --routes DIR`). It reads the ids back after the pass, so it never shares a pass with a timing.
//! - `moe`: the prefill MoE alone over every layer on each path of `--paths` (the path of the row count is `own`),
//!   from random unit-variance rows through the real gate; with the distinct experts those routes touch, the bytes
//!   they read per layer and the GB/s. A path that fails or is skipped (`--max-grouped-rows`, `--max-unsorted-rows`)
//!   is recorded as such. `gate` and `sort` (in `--paths`) are the router and its sort alone, as above.
//! - `sums`: the `all_sum` of [1, P, dim] alone (two per layer), and `gathers`: the split selection's `all_gather`
//!   at the shape of its parts (an estimate; only where the collective exchanges).
//! - `engram`: the Engram's hash (host) and its layers (table reads, page cache warm).
//! - `new_cache`, and `verify_moe`: the verify MoE's kernels at `--verify-rows` (`moe_grouped` beyond a verify
//!   block's 32 rows too), per layer.
//! - `prefix`: one prefix block (4096 tokens, fresh cache): paired prefills with and without range capture,
//!   serialization, restore and key chaining. The disk read of a stored block is not part of it.
//! - `memory` (opt-in): active, peak and allocator-cache bytes for cold prefill/decode and prefix restore/replay.
//! - `replay` (opt-in): cold vs bounded-replay first-token time, logits and symmetric paired continuation NLL, per
//!   restored prefix, suffix and lookback of a cohort ([`Replay`]).
//! - `batch` (opt-in): per `--batch-mix` (part rows, e.g. `72,72,72`) one `Model::prefill_batch` with the DSpark taps
//!   against the same parts' solo prefills with taps one after another, fresh caches: p50 wall of both, the time
//!   saved and the saving per extra part.
//!
//! The ranks run the same cases in the same order; timings are per rep, p50 with p10 / p90. Run under
//! `leoctl acquire` and `leoctl run`; the model is the whole prefill, so the memory it needs is the serving's.

use std::collections::HashSet;
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use leo_mlx::{Array, eval, memory, ops, synchronize};
use leo_model::cache::take_chunk_timings;
use leo_model::dspark::draft::Draft;
use leo_model::dspark::{Cycle, Limits, Sampling};
use leo_model::probe::Timer;
use leo_model::probe::prefill::{
    ChunkRoutes, EngramInputs, MoeInputs, Took, Variant, VerifyKind, engram_hash, expert_bytes,
    own_path, prefill_route_counts, prefill_route_dump, route_stats, run_engram, run_gathers,
    run_moe, run_prefill, run_sums, run_verify_moe, time_new_cache,
};
use leo_model::{BlockState, Cache, Config, Model, PREFIX_BLOCK, PREFIX_UNIT, PrefillPart};
use leo_tp::Collective;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{Collectives, Comm, Common, Sink, measure, pct};
use crate::bench::{WorkloadPrompt, workload};
use crate::chat::DeepseekV41Chat;
use crate::prefix::{domain, keys};
use crate::prompts;
use crate::rank::{Rank, same_on_ranks};
use crate::scoring::{cross_rank_digest, spec_digest, teacher_force};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum PathArg {
    /// The path of the row count (what serving runs).
    Own,
    Grouped,
    Unsorted,
    Native,
    Nax,
    /// Only the router.
    Gate,
    /// Only the router and the sort of its routes.
    Sort,
}

impl PathArg {
    fn variant(self) -> Variant {
        match self {
            PathArg::Own => Variant::Own,
            PathArg::Grouped => Variant::Grouped,
            PathArg::Unsorted => Variant::Unsorted,
            PathArg::Native => Variant::Native,
            PathArg::Nax => Variant::Nax,
            PathArg::Gate => Variant::Gate,
            PathArg::Sort => Variant::Sort,
        }
    }
}

/// The whole-pass variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum WholeArg {
    /// The prefill as served.
    Own,
    /// With the DSpark taps.
    OwnTaps,
    /// Without the MoE half.
    Skip,
    /// Only the MoE's router, then zeros and no sum.
    Gate,
    /// Only the MoE's router and the sort of its routes, then zeros and no sum.
    Sort,
    /// The MoE forced onto one path whatever the rows (the bits are that path's; `grouped` and `unsorted` only up to
    /// `--max-grouped-rows` / `--max-unsorted-rows`).
    Grouped,
    Unsorted,
    Native,
    Nax,
}

impl WholeArg {
    fn parts(self) -> (&'static str, Variant, bool) {
        match self {
            WholeArg::Own => ("own", Variant::Own, false),
            WholeArg::OwnTaps => ("own_taps", Variant::Own, true),
            WholeArg::Skip => ("skip", Variant::Skip, false),
            WholeArg::Gate => ("gate", Variant::Gate, false),
            WholeArg::Sort => ("sort", Variant::Sort, false),
            WholeArg::Grouped => ("grouped", Variant::Grouped, false),
            WholeArg::Unsorted => ("unsorted", Variant::Unsorted, false),
            WholeArg::Native => ("native", Variant::Native, false),
            WholeArg::Nax => ("nax", Variant::Nax, false),
        }
    }
}

/// The groups of cases.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Part {
    Prefill,
    Moe,
    Sums,
    Engram,
    VerifyMoe,
    Prefix,
    Memory,
    Replay,
    Batch,
}

#[derive(clap::Args)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    #[command(flatten)]
    pub collectives: Collectives,
    /// Prompt lengths P of a prefill pass.
    #[arg(long, value_delimiter = ',', default_values_t = [32usize, 72, 128, 170, 171, 256, 532, 1024, 4096])]
    pub rows: Vec<usize>,
    /// Context (cache position) each pass starts at; 0 is a fresh cache.
    #[arg(long, value_delimiter = ',', default_values_t = [0usize, 2048])]
    pub ctx: Vec<usize>,
    /// The MoE paths timed alone.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "own,grouped,unsorted,native,nax"
    )]
    pub paths: Vec<PathArg>,
    /// Most rows the forced `grouped` path is run at (its kernel is the decode-sized one).
    #[arg(long, default_value_t = 64)]
    pub max_grouped_rows: usize,
    /// Most rows the forced `unsorted` path is run at (one gathered weight read per route).
    #[arg(long, default_value_t = 256)]
    pub max_unsorted_rows: usize,
    /// Row counts of the verify MoE cases (kernels `rows` to 32, `tiles` to 16, `grouped` at any count).
    #[arg(long, value_delimiter = ',', default_values_t = [8usize, 16, 32, 48, 64, 96, 128, 170, 256])]
    pub verify_rows: Vec<usize>,
    /// Use the prompts of this workload file (JSON lines, as `probe batch`'s) instead of the repeated-unit prompts: a
    /// pass of P rows takes the first prompts concatenated, cut at P. The timed prompts' routing is nearly one
    /// token's, so their MoE half touches few experts.
    #[arg(long)]
    pub prompts_jsonl: Option<PathBuf>,
    /// Select these workload sets (empty selects all).
    #[arg(long, value_delimiter = ',')]
    pub prompts_sets: Vec<String>,
    /// The whole-pass variants of the `prefill` cases.
    #[arg(long, value_delimiter = ',', default_value = "own,own-taps,skip")]
    pub variants: Vec<WholeArg>,
    /// The cases to run (the prefix block prefills 4096 tokens once; a traced run of one kind counts its command
    /// buffers).
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "prefill,moe,sums,engram,verify-moe,prefix"
    )]
    pub parts: Vec<Part>,
    /// Context lengths for the `memory` cases (one pass per length).
    #[arg(long, value_delimiter = ',', default_value = "16384,131072,262144")]
    pub memory_lengths: Vec<usize>,
    /// Replay cohort JSONL: each row gives id, set, token ids, suffix lengths, replay lookbacks (windows) and
    /// optionally the restored prefix lengths `prefixes` (multiples of the prefix unit; default one block) and
    /// `proof_suffixes`: the suffixes whose short-span lookbacks (from a block boundary at least three whole blocks
    /// before the restored prefix's own block) must also equal a replay of the whole prefix, bit for bit.
    #[arg(long)]
    pub replay_jsonl: Option<PathBuf>,
    /// Greedy continuation cap per path and suffix. An emitted EOS is scored and ends the continuation.
    #[arg(long, default_value_t = 128)]
    pub replay_max_tokens: usize,
    /// The part rows of a `batch` case, comma-separated (2..=8 parts, 4096 rows in all); repeat the flag for more.
    #[arg(long)]
    pub batch_mix: Vec<String>,
    /// Before the `prefill` cases of each length and context, one more untimed `own` pass that records the router's
    /// expert ids; the last rank writes them to this directory: one u32 little-endian file [rows, topk] per (chunk,
    /// layer) and `index.json` ([`RouteDump`]). Needs `--parts prefill`.
    #[arg(long)]
    pub dump_routes: Option<PathBuf>,
}

/// The part rows of each `--batch-mix`.
fn parse_mixes(mixes: &[String]) -> Result<Vec<Vec<usize>>> {
    ensure!(!mixes.is_empty(), "--parts batch needs --batch-mix");
    mixes
        .iter()
        .map(|m| {
            let rows = m
                .split(',')
                .map(|x| {
                    x.trim()
                        .parse::<usize>()
                        .with_context(|| format!("--batch-mix {m:?}"))
                })
                .collect::<Result<Vec<_>>>()?;
            ensure!(
                (2..=leo_model::MAX_BATCH).contains(&rows.len())
                    && rows.iter().all(|&r| r >= 1)
                    && rows.iter().sum::<usize>() <= leo_model::PREFILL_BATCH_ROWS,
                "--batch-mix {m:?}: want 2..={} parts of at least one row, {} rows at most",
                leo_model::MAX_BATCH,
                leo_model::PREFILL_BATCH_ROWS
            );
            Ok(rows)
        })
        .collect()
}

/// p50 / p10 / p90 of `v` (not empty) as JSON fields under `name`.
fn spread(name: &str, v: &[f64]) -> Value {
    json!({
        format!("{name}_p50_ms"): pct(v, 50.0),
        format!("{name}_p10_ms"): pct(v, 10.0),
        format!("{name}_p90_ms"): pct(v, 90.0),
    })
}

fn merge(a: Value, b: Value) -> Value {
    let (mut a, b) = (a, b);
    a.as_object_mut()
        .expect("an object")
        .extend(b.as_object().expect("an object").clone());
    a
}

/// `warmup` (at least 1) and `reps` runs of `f`, the timed ones kept; the collective is checked after each.
fn time_calls(
    comm: &dyn Collective,
    c: &Common,
    mut f: impl FnMut() -> Result<Took>,
) -> Result<Vec<Took>> {
    ensure!(c.reps >= 1, "--reps 0");
    let mut out = Vec::with_capacity(c.reps);
    for i in 0..c.warmup.max(1) + c.reps {
        let t = f()?;
        comm.check()?;
        if i >= c.warmup.max(1) {
            out.push(t);
        }
    }
    Ok(out)
}

fn walls(v: &[Took]) -> Vec<f64> {
    v.iter().map(|t| t.wall_ms).collect()
}

fn cpus(v: &[Took]) -> Vec<f64> {
    v.iter().map(|t| t.cpu_ms).collect()
}

fn gb_per_s(bytes: f64, ms: f64) -> f64 {
    if ms <= 0.0 {
        0.0
    } else {
        bytes / 1e9 / (ms / 1e3)
    }
}

/// The shortest prompt the timed-prompt builder makes (the chat template and the instruction).
const MIN_PROMPT: usize = 96;

/// `p` tokens of the workload `real` (not empty) from its prompt `i` (modulo its length) on: that prompt, then the
/// following ones, wrapping past the end, concatenated and cut at `p`.
fn workload_prompt(real: &[WorkloadPrompt], p: usize, i: usize) -> Vec<u32> {
    (0..)
        .flat_map(|k| real[(i + k) % real.len()].ids.iter().copied())
        .take(p)
        .collect()
}

/// `--dump-routes`: the route files written so far and their index (`index.json`, rewritten after every pass, so a
/// run cut short leaves a valid index). Entries: `file`, `collective`, `prompt_rows` (P), `ctx`, `real_prompts`,
/// `chunk` (0-based), `layer`, `rows` (the chunk's L) and `topk`; the file holds the router's ids u32 little-endian
/// [rows, topk], token-major.
struct RouteDump {
    dir: PathBuf,
    n_experts: usize,
    entries: Vec<Value>,
}

impl RouteDump {
    fn new(dir: &std::path::Path, n_experts: usize) -> Result<Self> {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            n_experts,
            entries: Vec::new(),
        })
    }

    fn add(
        &mut self,
        collective: &str,
        prompt_rows: usize,
        ctx: usize,
        real_prompts: bool,
        calls: &[ChunkRoutes],
    ) -> Result<()> {
        for c in calls {
            ensure!(
                c.rows > 0 && c.ids.len() % c.rows == 0,
                "chunk {} layer {}: {} ids for {} rows",
                c.chunk,
                c.layer,
                c.ids.len(),
                c.rows
            );
            let file = format!(
                "{collective}-P{prompt_rows}-ctx{ctx}-c{}-l{}.u32",
                c.chunk, c.layer
            );
            let bytes: Vec<u8> = c.ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            let path = self.dir.join(&file);
            std::fs::write(&path, bytes).with_context(|| format!("writing {}", path.display()))?;
            self.entries.push(json!({
                "file": file,
                "collective": collective,
                "prompt_rows": prompt_rows,
                "ctx": ctx,
                "real_prompts": real_prompts,
                "chunk": c.chunk,
                "layer": c.layer,
                "rows": c.rows,
                "topk": c.ids.len() / c.rows,
            }));
        }
        let index = json!({
            "format": "u32 little-endian [rows, topk], token-major",
            "n_experts": self.n_experts,
            "entries": self.entries,
        });
        let path = self.dir.join("index.json");
        std::fs::write(&path, serde_json::to_vec_pretty(&index)?)
            .with_context(|| format!("writing {}", path.display()))
    }
}

pub fn run(rank: &Rank, a: &Args, comms: &[Comm], sink: &mut Sink) -> Result<()> {
    ensure!(
        !a.rows.is_empty() && a.rows.iter().all(|&p| p >= 1),
        "--rows {:?}",
        a.rows
    );
    let m = &rank.model;
    let chat = DeepseekV41Chat::from_file(
        &rank.env.model_dir.join("tokenizer.json"),
        m.cfg.eos_token_id,
    )?;
    let n_layers = m.cfg.n_layers();
    let has = |p: Part| a.parts.contains(&p);
    // a prompt shorter than the template and instruction is the head of a longer one
    let real = match &a.prompts_jsonl {
        Some(f) => {
            let text =
                std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?;
            let w = workload(&text, &a.prompts_sets, 0)?;
            ensure!(!w.is_empty(), "no prompts in {}", f.display());
            w
        }
        None => Vec::new(),
    };
    let prompt = |p: usize, i: usize| -> Result<Vec<u32>> {
        let mut t = if real.is_empty() {
            prompts::timed_prompt(&chat, p.max(MIN_PROMPT), i)?
        } else {
            workload_prompt(&real, p, i)
        };
        t.truncate(p);
        Ok(t)
    };
    ensure!(
        a.dump_routes.is_none() || has(Part::Prefill),
        "--dump-routes needs --parts prefill"
    );
    // the last rank writes the routes (every rank runs the pass)
    let mut dump = match &a.dump_routes {
        Some(dir) if rank.rank() + 1 == rank.size() => {
            Some(RouteDump::new(dir, m.cfg.text_config.n_routed_experts)?)
        }
        _ => None,
    };

    if has(Part::Memory) {
        for cm in comms {
            for &len in &a.memory_lengths {
                ensure!(
                    (1..=i32::MAX as usize - PREFIX_BLOCK).contains(&len),
                    "invalid --memory-lengths value {len}"
                );
                let mut tokens = prompt(len + 1, 0)?;
                if len >= PREFIX_BLOCK {
                    tokens.extend(prompt(PREFIX_BLOCK - 1, 0)?);
                }
                memory_case(m, cm, &tokens, len, sink)?;
            }
        }
    }
    if has(Part::Replay) {
        let path = a
            .replay_jsonl
            .as_ref()
            .context("--parts replay needs --replay-jsonl")?;
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let cases = replay_prompts(&text, a.replay_max_tokens)?;
        let draft = rank
            .draft
            .as_ref()
            .context("--parts replay needs the DSpark draft")?;
        for cm in comms {
            ensure!(
                cm.comm.exchanges() || cm.comm.size() == 1,
                "--parts replay requires a real collective for multiple ranks"
            );
            let replay = Replay {
                m,
                draft,
                cm,
                max_tokens: a.replay_max_tokens,
            };
            for case in &cases {
                for &prefix in &case.prefixes {
                    replay.hit(case, prefix, sink)?;
                }
            }
        }
    }
    if has(Part::Batch) {
        for cm in comms {
            for mix in &parse_mixes(&a.batch_mix)? {
                batch_case(m, cm, mix, &a.common, &prompt, sink)?;
            }
        }
    }
    if a.parts
        .iter()
        .all(|p| matches!(p, Part::Memory | Part::Replay | Part::Batch))
    {
        return Ok(());
    }

    // the contexts' caches, prefilled once with TP
    let mut bases: Vec<(usize, Cache)> = Vec::new();
    for &ctx in a.ctx.iter().filter(|_| has(Part::Prefill)) {
        let mut cache = m.new_cache();
        if ctx > 0 {
            m.prefill(&prompt(ctx, 1000)?, &mut cache, &rank.tp)
                .with_context(|| format!("prefill of {ctx} tokens"))?;
            let slots: Vec<Array> = cache.layers.iter().flat_map(|l| l.slots()).collect();
            eval(&slots.iter().collect::<Vec<_>>())?;
        }
        rank.tp.check()?;
        bases.push((ctx, cache));
    }

    for cm in comms {
        for &p in &a.rows {
            let tokens = prompt(p, 0)?;
            ensure!(tokens.len() == p, "a prompt of {} for {p}", tokens.len());
            for (ctx, base) in &bases {
                if a.dump_routes.is_some() {
                    let calls = prefill_route_dump(m, &tokens, base, cm.comm)?;
                    cm.comm.check()?;
                    if let Some(d) = dump.as_mut() {
                        d.add(cm.name, p, *ctx, !real.is_empty(), &calls)?;
                    }
                }
                if a.variants.contains(&WholeArg::Own) {
                    let (mean, lo, hi) = prefill_route_counts(m, &tokens, base, cm.comm)?;
                    sink.case(
                        &format!("routes {} P{p} ctx{ctx}", cm.name),
                        json!({
                            "kind": "routes",
                            "collective": cm.name,
                            "rows": p,
                            "ctx": ctx,
                            "real_prompts": !real.is_empty(),
                            "distinct_experts_mean": mean,
                            "distinct_experts_min": lo,
                            "distinct_experts_max": hi,
                        }),
                    )?;
                }
                for (name, v, taps) in a.variants.iter().map(|w| w.parts()) {
                    let too_many = match v {
                        Variant::Grouped => p > a.max_grouped_rows,
                        Variant::Unsorted => p > a.max_unsorted_rows,
                        _ => false,
                    };
                    if too_many {
                        continue;
                    }
                    let t = time_calls(cm.comm, &a.common, || {
                        run_prefill(m, &tokens, base, cm.comm, v, taps)
                    })?;
                    sink.case(
                        &format!("prefill {} P{p} ctx{ctx} {name}", cm.name),
                        merge(
                            merge(spread("wall", &walls(&t)), spread("cpu", &cpus(&t))),
                            json!({
                                "kind": "prefill",
                                "collective": cm.name,
                                "rows": p,
                                "ctx": ctx,
                                "variant": name,
                                "real_prompts": !real.is_empty(),
                                "walls_ms": walls(&t),
                                "moe_path": own_path(p),
                                "reps": a.common.reps,
                            }),
                        ),
                    )?;
                }
            }

            // the MoE alone, per path
            let inp = MoeInputs::new(m, p)?;
            let (distinct, dmin, dmax) = if has(Part::Moe) {
                route_stats(m, &inp)?
            } else {
                (0.0, 0, 0)
            };
            let (bytes, one) = expert_bytes(m, distinct);
            let topk = m.cfg.text_config.num_experts_per_tok;
            for &pa in a.paths.iter().filter(|_| has(Part::Moe)) {
                let v = pa.variant();
                let skip = match pa {
                    PathArg::Grouped if p > a.max_grouped_rows => Some("over --max-grouped-rows"),
                    PathArg::Unsorted if p > a.max_unsorted_rows => {
                        Some("over --max-unsorted-rows")
                    }
                    _ => None,
                };
                let mut rec = json!({
                    "kind": "moe",
                    "collective": cm.name,
                    "rows": p,
                    "path": pa.variant().name(),
                    "own_path": own_path(p),
                    "routes": p * topk,
                    "distinct_experts_mean": distinct,
                    "distinct_experts_min": dmin,
                    "distinct_experts_max": dmax,
                    "bytes_per_layer": bytes,
                    "bytes_per_expert": one,
                    "reps": a.common.reps,
                });
                let key = format!("moe {} P{p} {}", cm.name, v.name());
                let timed = match skip {
                    Some(why) => Err(why.to_string()),
                    None => measure(cm.comm, &a.common, |_| run_moe(m, &inp, v))
                        .map_err(|e| format!("{e:#}")),
                };
                match timed {
                    Ok(s) => {
                        let wall = pct(&s.wall, 50.0);
                        rec = s.record(rec);
                        rec["ms_per_layer_p50"] = json!(wall / n_layers as f64);
                        rec["gb_s"] = json!(gb_per_s(bytes * n_layers as f64, wall));
                    }
                    Err(why) => rec["error"] = json!(why),
                }
                sink.case(&key, rec)?;
            }

            if has(Part::Sums) && cm.comm.exchanges() {
                let count = 2 * n_layers;
                let s = measure(cm.comm, &a.common, |_| run_sums(m, p, cm.comm, count))?;
                sink.case(
                    &format!("sums {} P{p}", cm.name),
                    s.record(json!({
                        "kind": "sums",
                        "collective": cm.name,
                        "rows": p,
                        "count": count,
                        "bytes_each": p * m.cfg.dim() * 2,
                        "reps": a.common.reps,
                    })),
                )?;
                // an estimate of one gather per layer with a split selection (it runs from 256 rows)
                let s = measure(cm.comm, &a.common, |_| run_gathers(m, p, cm.comm, n_layers))?;
                sink.case(
                    &format!("gathers {} P{p}", cm.name),
                    s.record(json!({
                        "kind": "gathers",
                        "collective": cm.name,
                        "rows": p,
                        "count": n_layers,
                        "estimate": true,
                        "reps": a.common.reps,
                    })),
                )?;
            }

            // the Engram: the hash, then its layers
            if has(Part::Engram) {
                let h = time_calls(cm.comm, &a.common, || engram_hash(m, &tokens))?;
                let ei = EngramInputs::new(m, &tokens)?;
                let s = measure(cm.comm, &a.common, |_| run_engram(m, &ei))?;
                sink.case(
                    &format!("engram {} P{p}", cm.name),
                    merge(
                        s.record(json!({
                            "kind": "engram",
                            "collective": cm.name,
                            "rows": p,
                            "layers": m.cfg.engram_layers().len(),
                            "reps": a.common.reps,
                        })),
                        spread("hash", &walls(&h)),
                    ),
                )?;
            }
        }

        let t = time_calls(cm.comm, &a.common, || Ok(time_new_cache(m)))?;
        sink.case(
            &format!("new_cache {}", cm.name),
            merge(
                spread("wall", &walls(&t)),
                json!({"kind": "new_cache", "collective": cm.name}),
            ),
        )?;

        for &r in a.verify_rows.iter().filter(|_| has(Part::VerifyMoe)) {
            let inp = MoeInputs::new(m, r)?;
            for k in VerifyKind::ALL {
                let key = format!("verify_moe {} R{r} {}", cm.name, k.name());
                let mut rec = json!({
                    "kind": "verify_moe",
                    "collective": cm.name,
                    "rows": r,
                    "kernels": k.name(),
                    "reps": a.common.reps,
                });
                // the tiles take 16 rows and the row kernels 8 of the shared expert's: a refusal is the limit found
                match measure(cm.comm, &a.common, |_| run_verify_moe(m, &inp, k)) {
                    Ok(s) => {
                        let wall = pct(&s.wall, 50.0);
                        rec = s.record(rec);
                        rec["ms_per_layer_p50"] = json!(wall / n_layers as f64);
                    }
                    Err(e) => rec["error"] = json!(format!("{e:#}")),
                }
                sink.case(&key, rec)?;
            }
        }
    }

    if has(Part::Prefix) {
        let cm = &comms[0];
        prefix_block(rank, &m.cfg, cm, &a.common, sink, &prompt(PREFIX_BLOCK, 0)?)?;
    }
    Ok(())
}

/// Materialize the cache and taps before stopping a timer or reading allocator statistics.
fn finish_prefill(cache: &Cache, taps: &[(i64, Array)]) -> Result<()> {
    let slots: Vec<Array> = cache.layers.iter().flat_map(|l| l.slots()).collect();
    let outs: Vec<&Array> = slots.iter().chain(taps.iter().map(|(_, a)| a)).collect();
    eval(&outs)?;
    synchronize()
}

fn serialize_blocks(cache: &Cache, prefix: usize) -> Result<Vec<Vec<u8>>> {
    (0..prefix)
        .step_by(PREFIX_BLOCK)
        .map(|start| cache.read_block_bytes(start, start + PREFIX_BLOCK))
        .collect()
}

fn restore_blocks(cfg: &Config, bytes: &[Vec<u8>]) -> Result<Cache> {
    let blocks = bytes
        .iter()
        .enumerate()
        .map(|(i, b)| BlockState::from_bytes(cfg, i * PREFIX_BLOCK, (i + 1) * PREFIX_BLOCK, b))
        .collect::<Result<Vec<_>>>()?;
    let cache = Cache::from_blocks(cfg, &blocks)?;
    finish_prefill(&cache, &[])?;
    Ok(cache)
}

/// The segments a request of `ctx_len` tokens would store: whole blocks, then the tail up to the last checkpoint
/// (`(start, end, bytes)`).
fn serialize_segments(cache: &Cache, ctx_len: usize) -> Result<Vec<(usize, usize, Vec<u8>)>> {
    let end = ctx_len / PREFIX_UNIT * PREFIX_UNIT;
    (0..end)
        .step_by(PREFIX_BLOCK)
        .map(|start| {
            let stop = (start + PREFIX_BLOCK).min(end);
            Ok((start, stop, cache.read_block_bytes(start, stop)?))
        })
        .collect()
}

/// A cache holding the first `prefix` rows of `segments` (the last one cut at the checkpoint, as a store hit does).
fn restore_prefix(
    cfg: &Config,
    segments: &[(usize, usize, Vec<u8>)],
    prefix: usize,
) -> Result<Cache> {
    let blocks = segments
        .iter()
        .filter(|(start, _, _)| *start < prefix)
        .map(|(start, end, b)| {
            BlockState::from_bytes_prefix(cfg, *start, *end, (*end).min(prefix), b)
        })
        .collect::<Result<Vec<_>>>()?;
    let cache = Cache::from_blocks(cfg, &blocks)?;
    finish_prefill(&cache, &[])?;
    Ok(cache)
}

fn reset_memory_peak() -> Result<()> {
    memory::clear_cache();
    synchronize()?;
    memory::reset_peak();
    Ok(())
}

/// One `batch` case: the parts of `mix` rows each, prefilled solo one after another (taps on) against one batched
/// pass (taps on), both on fresh caches evaluated before the clock stops.
fn batch_case(
    m: &Model,
    cm: &Comm,
    mix: &[usize],
    common: &Common,
    prompt: &dyn Fn(usize, usize) -> Result<Vec<u32>>,
    sink: &mut Sink,
) -> Result<()> {
    let texts = mix
        .iter()
        .enumerate()
        .map(|(i, &rows)| prompt(rows, i))
        .collect::<Result<Vec<_>>>()?;
    let eval_caches = |caches: &[Cache]| -> Result<()> {
        let slots: Vec<Array> = caches
            .iter()
            .flat_map(|c| c.layers.iter().flat_map(|l| l.slots()))
            .collect();
        eval(&slots.iter().collect::<Vec<_>>())
    };
    let solo = time_calls(cm.comm, common, || {
        let mut caches: Vec<Cache> = texts.iter().map(|_| m.new_cache()).collect();
        let t = Timer::start();
        for (tokens, cache) in texts.iter().zip(&mut caches) {
            m.prefill_taps(tokens, cache, cm.comm)?;
        }
        eval_caches(&caches)?;
        Ok(Took {
            wall_ms: t.wall_ms(),
            cpu_ms: t.cpu_ms(),
        })
    })?;
    let batched = time_calls(cm.comm, common, || {
        let mut caches: Vec<Cache> = texts.iter().map(|_| m.new_cache()).collect();
        let t = Timer::start();
        let mut parts: Vec<PrefillPart<'_>> = texts
            .iter()
            .zip(&mut caches)
            .map(|(tokens, cache)| PrefillPart {
                tokens,
                cache,
                taps: true,
            })
            .collect();
        let out = m.prefill_batch(&mut parts, cm.comm)?;
        drop(parts);
        let taps: Vec<&Array> = out
            .iter()
            .flat_map(|o| o.taps.iter().map(|t| &t.1))
            .collect();
        eval(&taps)?;
        eval_caches(&caches)?;
        Ok(Took {
            wall_ms: t.wall_ms(),
            cpu_ms: t.cpu_ms(),
        })
    })?;
    let total: usize = mix.iter().sum();
    let (solo_p50, batch_p50) = (pct(&walls(&solo), 50.0), pct(&walls(&batched), 50.0));
    let saved = solo_p50 - batch_p50;
    sink.case(
        &format!(
            "batch {} {}",
            cm.name,
            mix.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("+")
        ),
        merge(
            merge(
                spread("solo_sum", &walls(&solo)),
                spread("batched", &walls(&batched)),
            ),
            json!({
                "kind": "prefill_batch",
                "collective": cm.name,
                "mix": mix,
                "total_rows": total,
                "moe_path": own_path(total),
                "own_paths": mix.iter().map(|&r| own_path(r)).collect::<Vec<_>>(),
                "saved_ms": saved,
                "saved_per_extra_part_ms": saved / (mix.len() - 1) as f64,
                "reps": common.reps,
            }),
        ),
    )
}

fn memory_case(m: &Model, cm: &Comm, prompt: &[u32], len: usize, sink: &mut Sink) -> Result<()> {
    reset_memory_peak()?;
    let active_baseline = memory::active();
    let cache_baseline = memory::cache();
    let t = Timer::start();
    let mut cache = m.new_cache();
    let pre = m.prefill_capture(&prompt[..len], &mut cache, cm.comm, false)?;
    finish_prefill(&cache, &pre.taps)?;
    let cold_prefill_ms = t.wall_ms();
    let active_after_prefill = memory::active();
    let peak_during_prefill = memory::peak();
    let mlx_cache_after_prefill = memory::cache();

    // Repeating the final prompt token keeps greedy selection out of the allocator measurement.
    for _ in 0..4 {
        eval(&[&m.decode(prompt[len], &mut cache, cm.comm)?.0])?;
    }
    synchronize()?;
    let active_after_decode = memory::active();
    let peak_after_decode = memory::peak();
    let mlx_cache_after_decode = memory::cache();
    let resident_prefill_bytes = active_after_prefill.saturating_sub(active_baseline);
    let resident_decode_bytes = active_after_decode.saturating_sub(active_baseline);
    let mut rec = json!({
        "kind": "memory",
        "collective": cm.name,
        "length": len,
        "active_baseline": active_baseline,
        "cache_baseline": cache_baseline,
        "cold_prefill_ms": cold_prefill_ms,
        "active_after_prefill": active_after_prefill,
        "peak_during_prefill": peak_during_prefill,
        "mlx_cache_after_prefill": mlx_cache_after_prefill,
        "active_after_decode": active_after_decode,
        "peak_after_decode": peak_after_decode,
        "mlx_cache_after_decode": mlx_cache_after_decode,
        "resident_prefill_bytes": resident_prefill_bytes,
        "resident_decode_bytes": resident_decode_bytes,
        "resident_bytes_per_token": resident_decode_bytes as f64 / len as f64,
        "prefill_peak_delta_bytes": peak_during_prefill.saturating_sub(active_baseline),
        "prefill_transient_bytes": peak_during_prefill.saturating_sub(active_after_prefill),
    });

    let prefix = len / PREFIX_BLOCK * PREFIX_BLOCK;
    if prefix > 0 {
        let t = Timer::start();
        let bytes = serialize_blocks(&cache, prefix)?;
        let serialize_total_ms = t.wall_ms();
        drop(cache);
        reset_memory_peak()?;

        let t = Timer::start();
        let mut hit = restore_blocks(&m.cfg, &bytes)?;
        let restore_ms = t.wall_ms();
        let active_after_restore = memory::active();
        let peak_during_restore = memory::peak();
        reset_memory_peak()?;

        let t = Timer::start();
        let replay = m.prefill_replay(&prompt[..prefix], &mut hit, cm.comm, true, false)?;
        finish_prefill(&hit, &replay.taps)?;
        let replay_only_ms = t.wall_ms();
        let peak_during_replay_only = memory::peak();
        let active_after_replay_only = memory::active();
        drop(replay);
        drop(hit);
        reset_memory_peak()?;

        let mut hit = restore_blocks(&m.cfg, &bytes)?;
        reset_memory_peak()?;
        let t = Timer::start();
        let replay = m.prefill_replay(
            &prompt[..prefix + PREFIX_BLOCK],
            &mut hit,
            cm.comm,
            true,
            true,
        )?;
        finish_prefill(&hit, &replay.taps)?;
        let replay_plus_suffix_ms = t.wall_ms();
        let peak_during_replay_plus_suffix = memory::peak();
        let active_after_replay_plus_suffix = memory::active();
        rec = merge(
            rec,
            json!({
                "prefix_tokens": prefix,
                "serialize_total_ms": serialize_total_ms,
                "serialize_per_block_ms": serialize_total_ms / bytes.len() as f64,
                "total_block_bytes": bytes.iter().map(Vec::len).sum::<usize>(),
                "restore_ms": restore_ms,
                "active_after_restore": active_after_restore,
                "peak_during_restore": peak_during_restore,
                "replay_only_ms": replay_only_ms,
                "peak_during_replay_only": peak_during_replay_only,
                "active_after_replay_only": active_after_replay_only,
                "replay_plus_suffix_rows": PREFIX_BLOCK + prefix.min(m.cfg.window()),
                "replay_plus_suffix_ms": replay_plus_suffix_ms,
                "peak_during_replay_plus_suffix": peak_during_replay_plus_suffix,
                "active_after_replay_plus_suffix": active_after_replay_plus_suffix,
                "replay_plus_suffix_transient_bytes": peak_during_replay_plus_suffix.saturating_sub(active_after_replay_plus_suffix),
            }),
        );
    } else {
        drop(cache);
    }
    memory::clear_cache();
    synchronize()?;
    cm.comm.check()?;
    rec["active_after_drop"] = json!(memory::active());
    sink.case(&format!("memory {len} {}", cm.name), rec)
}

#[derive(Deserialize)]
struct ReplayPrompt {
    id: String,
    set: String,
    ids: Vec<u32>,
    suffixes: Vec<usize>,
    windows: Vec<usize>,
    /// The restored prefix lengths P (each a multiple of [`PREFIX_UNIT`]); absent: one whole block.
    #[serde(default = "default_prefixes")]
    prefixes: Vec<usize>,
    /// The suffixes whose short-span lookbacks ([`is_short_span`]) are also checked against the whole prefix.
    #[serde(default)]
    proof_suffixes: Vec<usize>,
}

fn default_prefixes() -> Vec<usize> {
    vec![PREFIX_BLOCK]
}

fn replay_prompts(text: &str, max_tokens: usize) -> Result<Vec<ReplayPrompt>> {
    ensure!(
        (1..=PREFIX_BLOCK).contains(&max_tokens),
        "invalid --replay-max-tokens"
    );
    let cases: Vec<ReplayPrompt> = text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| {
            serde_json::from_str(l).with_context(|| format!("replay prompt line {}", i + 1))
        })
        .collect::<Result<_>>()?;
    ensure!(!cases.is_empty(), "empty replay cohort");
    let mut ids = HashSet::new();
    for p in &cases {
        ensure!(
            !p.id.is_empty() && !p.set.is_empty() && ids.insert(&p.id),
            "empty or duplicate replay id/set: {:?}",
            p.id
        );
        ensure!(
            !p.prefixes.is_empty()
                && p.prefixes.iter().collect::<HashSet<_>>().len() == p.prefixes.len()
                && p.prefixes
                    .iter()
                    .all(|&q| q > 0 && q.is_multiple_of(PREFIX_UNIT)),
            "invalid or duplicate replay prefix for {} (multiples of {PREFIX_UNIT})",
            p.id
        );
        ensure!(
            !p.suffixes.is_empty()
                && p.suffixes.iter().collect::<HashSet<_>>().len() == p.suffixes.len()
                && p.prefixes.iter().all(|&q| p.suffixes.iter().all(|&s| q
                    .checked_add(s)
                    .is_some_and(|n| n < p.ids.len() && n <= i32::MAX as usize - max_tokens))),
            "invalid or duplicate replay suffix for {}",
            p.id
        );
        ensure!(
            !p.windows.is_empty()
                && !p.windows.contains(&0)
                && p.windows.iter().collect::<HashSet<_>>().len() == p.windows.len(),
            "invalid or duplicate replay window for {}",
            p.id
        );
        ensure!(
            p.proof_suffixes.iter().all(|s| p.suffixes.contains(s))
                && (p.proof_suffixes.is_empty()
                    || p.prefixes
                        .iter()
                        .all(|&q| p.windows.iter().any(|&w| is_short_span(q, w)))),
            "invalid replay proof suffix for {}: not a suffix, or no short-span window to prove",
            p.id
        );
    }
    Ok(cases)
}

/// Own-path scores use the very same logits that picked each token. Only the token comes to the
/// host at each step; logprobs are evaluated together with it and read at the end. The fixed decode
/// count also keeps collective calls aligned if the ranks disagree on EOS (a hard failure below).
fn generate_continuation(
    m: &Model,
    comm: &dyn Collective,
    mut cache: Cache,
    input: u32,
    max_tokens: usize,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let mut input = input;
    let mut cont = Vec::with_capacity(max_tokens);
    let mut lps = Vec::with_capacity(max_tokens);
    let eos = m.cfg.eos_token_id;
    for _ in 0..max_tokens {
        let logits = m.decode(input, &mut cache, comm)?.0;
        if cont.last() == Some(&eos) {
            // Do not score any of these alignment-only steps.
            eval(&[&logits])?;
            continue;
        }
        let token = ops::argmax(&logits, 0, false)?;
        let lp = ops::subtract(
            &ops::take(&logits, &token, 0)?,
            &ops::logsumexp(&logits, 0, false)?,
        )?;
        eval(&[&token, &lp])?;
        input = token.to_vec::<u32>()?[0];
        cont.push(input);
        lps.push(lp);
    }
    comm.check()?;
    let lps = lps
        .iter()
        .map(|lp| Ok(lp.to_vec::<f32>()?[0]))
        .collect::<Result<Vec<_>>>()?;
    check_scores(comm, &cache, &cont, &lps)?;
    Ok((cont, lps))
}

fn check_scores(comm: &dyn Collective, cache: &Cache, ids: &[u32], lps: &[f32]) -> Result<()> {
    ensure!(
        same_on_ranks(comm, cross_rank_digest(&cache.digest(), ids, lps))?,
        "replay cache, tokens or logprobs differ on ranks"
    );
    ensure!(
        lps.iter().all(|p| p.is_finite()),
        "non-finite continuation logprobs"
    );
    Ok(())
}

fn cross_score(
    m: &Model,
    comm: &dyn Collective,
    mut cache: Cache,
    last: u32,
    ids: &[u32],
) -> Result<Vec<f32>> {
    let inputs = [&[last], &ids[..ids.len() - 1]].concat();
    let lps = teacher_force(m, comm, &mut cache, &inputs, ids)?;
    check_scores(comm, &cache, ids, &lps)?;
    Ok(lps)
}

/// `Model::decode` gathers vocabulary shards before returning, so both input vectors are already full logits.
fn relative_l2(cold: &[f32], hit: &[f32]) -> Result<f64> {
    ensure!(
        cold.len() == hit.len(),
        "mismatched first-step vocabularies"
    );
    let (diff_sq, cold_sq) = cold
        .iter()
        .zip(hit)
        .fold((0.0, 0.0), |(diff, norm), (&a, &b)| {
            let (a, b) = (f64::from(a), f64::from(b));
            (diff + (a - b).powi(2), norm + a.powi(2))
        });
    ensure!(
        diff_sq.is_finite() && cold_sq.is_finite() && cold_sq > 0.0,
        "non-finite logits or zero cold norm"
    );
    Ok((diff_sq / cold_sq).sqrt())
}

fn replay_dspark(
    m: &Model,
    draft: &Draft,
    comm: &dyn Collective,
    mut hit: Cache,
    prompt: &[u32],
    taps: &[(i64, Array)],
) -> Result<([u8; 32], usize)> {
    ensure!(
        !taps.is_empty(),
        "bounded replay did not return DSpark prompt taps"
    );
    let mut cycle = Cycle::start(
        m,
        draft,
        &mut hit,
        prompt,
        taps,
        draft.dc.dspark_block_size.min(5),
        &[],
        Sampling::Greedy,
        comm,
    )?;
    let lim = Limits {
        max_emit: usize::MAX,
        stop: &|_| false,
    };
    let mut tokens = Vec::new();
    let mut lps = Vec::new();
    // Activation emits two tokens without a cycle record, then each step verifies one cycle.
    for _ in 0..=8 {
        let out = cycle.step(m, draft, &mut hit, &lim, comm)?;
        tokens.extend(out.tokens);
        lps.extend(out.logprobs);
    }
    let cycles: Vec<_> = cycle
        .records()
        .iter()
        .map(|r| (r.rows, r.accepted))
        .collect();
    ensure!(
        cycles.len() == 8,
        "expected eight DSpark verify cycles, got {}",
        cycles.len()
    );
    let digest = spec_digest(&hit.digest(), &tokens, &lps, &cycles);
    ensure!(
        same_on_ranks(comm, digest)?,
        "bounded replay DSpark differs on ranks"
    );
    Ok((digest, tokens.len()))
}

fn tap_digest(taps: &[(i64, Array)]) -> Result<[u8; 32]> {
    let mut h = Sha256::new();
    for (start, tap) in taps {
        h.update(start.to_le_bytes());
        h.update(format!("{:?} {:?}", tap.dtype(), tap.shape()).as_bytes());
        h.update(leo_mlx_sys::shim::array_to_bytes(tap.as_ffi())?);
    }
    Ok(h.finalize().into())
}

fn first_logits(
    m: &Model,
    comm: &dyn Collective,
    cache: &Cache,
    last: u32,
) -> Result<(Vec<f32>, f64)> {
    let mut cache = cache.clone();
    let t = Timer::start();
    let logits = m.decode(last, &mut cache, comm)?.0;
    let top = ops::argmax(&logits, 0, false)?;
    eval(&[&top])?;
    synchronize()?;
    let ms = t.wall_ms();
    let logits = logits.to_vec::<f32>()?;
    ensure!(
        same_on_ranks(comm, cross_rank_digest(&[0; 32], &[], &logits))?,
        "replay first-step logits differ on ranks"
    );
    Ok((logits, ms))
}

fn bits(lps: &[f32]) -> Vec<u32> {
    lps.iter().map(|lp| lp.to_bits()).collect()
}

/// Whole blocks a short-span replay runs before the block that holds the restored prefix.
const SHORT_SPAN_BLOCKS: usize = 3;

/// Whether a replay of `window` rows before `prefix` is a short span: less than the prefix, from a block boundary at
/// least [`SHORT_SPAN_BLOCKS`] whole blocks before the prefix's own block. Its chunks from the second on are the full
/// span's. A row reads at most `window - 1` earlier rows per layer (the global rows are restored), so what the first
/// chunk rounds differently (its sliding window starts empty) reaches at most layers x (window - 1) rows past that
/// chunk, short of the rows that the replay leaves behind. A cohort still proves it (`proof_suffixes`).
fn is_short_span(prefix: usize, window: usize) -> bool {
    window < prefix
        && window >= SHORT_SPAN_BLOCKS * PREFIX_BLOCK
        && (prefix - window).is_multiple_of(PREFIX_BLOCK)
}

/// The rows of a cold prefill that all `suffixes` of one restored `prefix` share: whole blocks, and none of the last
/// `window` rows of the shortest context, whose chunks return prompt taps.
fn shared_cold_rows(prefix: usize, suffixes: &[usize], window: usize) -> usize {
    let shortest = prefix + suffixes.iter().min().copied().unwrap_or(0);
    shortest.saturating_sub(window) / PREFIX_BLOCK * PREFIX_BLOCK
}

/// One way (cold or restored) to the end of a prompt's context, and what identifies it.
struct Arrival {
    cache: Cache,
    taps: Vec<(i64, Array)>,
    state: [u8; 32],
    tap_state: [u8; 32],
    logits: Vec<f32>,
    first_decode_ms: f64,
}

impl Arrival {
    /// Decodes `last` on a copy of `cache`, and requires the same logits, cache and taps on every rank.
    fn new(
        m: &Model,
        comm: &dyn Collective,
        cache: Cache,
        taps: Vec<(i64, Array)>,
        last: u32,
        what: &str,
    ) -> Result<Self> {
        let (logits, first_decode_ms) = first_logits(m, comm, &cache, last)?;
        let state = cache.digest();
        ensure!(same_on_ranks(comm, state)?, "{what} cache differs on ranks");
        let tap_state = tap_digest(&taps)?;
        ensure!(
            same_on_ranks(comm, tap_state)?,
            "{what} taps differ on ranks"
        );
        Ok(Self {
            cache,
            taps,
            state,
            tap_state,
            logits,
            first_decode_ms,
        })
    }

    /// The record's name of the state: the digests of cache and taps.
    fn sha256(&self) -> Value {
        json!({"cache": hex::encode(self.state), "taps": hex::encode(self.tap_state)})
    }

    /// Errs unless cache, taps and first logits equal `want`'s bit for bit.
    fn ensure_equals(&self, want: &Self, what: &str) -> Result<()> {
        ensure!(self.state == want.state, "{what}: the caches differ");
        ensure!(self.tap_state == want.tap_state, "{what}: the taps differ");
        ensure!(
            bits(&self.logits) == bits(&want.logits),
            "{what}: the first logits differ"
        );
        Ok(())
    }
}

/// A restored prefix, its replay and the suffix: where that ended, how it was cut and what it took.
struct Replayed {
    hit: Arrival,
    /// The rows replayed before the prefix's end.
    lookback: usize,
    /// The rows of every forward, replay first, as the prefill's chunk timings hold them.
    cuts: Vec<u32>,
    restore_ms: f64,
    replay_ms: f64,
}

/// The `replay` cases on one collective.
struct Replay<'a> {
    m: &'a Model,
    draft: &'a Draft,
    cm: &'a Comm<'a>,
    max_tokens: usize,
}

impl Replay<'_> {
    /// Every suffix and lookback of one restored `prefix`. The cold prefills of the suffixes continue one shared
    /// prefill ([`shared_cold_rows`]): prefills cut on the block grid equal the uncut one bit for bit.
    fn hit(&self, case: &ReplayPrompt, prefix: usize, sink: &mut Sink) -> Result<()> {
        let (m, comm) = (self.m, self.cm.comm);
        let rows = shared_cold_rows(prefix, &case.suffixes, m.cfg.window());
        synchronize()?;
        let mut shared = m.new_cache();
        let t = Timer::start();
        m.prefill_capture(&case.ids[..rows], &mut shared, comm, false)
            .and_then(|_| finish_prefill(&shared, &[]))
            .with_context(|| format!("shared cold prefill of {} at {prefix}", case.id))?;
        let shared_ms = t.wall_ms();
        for &suffix in &case.suffixes {
            let key = format!("replay {} {prefix} {suffix} {}", case.id, self.cm.name);
            self.suffix(case, prefix, suffix, (&shared, rows, shared_ms), sink)
                .with_context(|| key)?;
        }
        Ok(())
    }

    /// The cold path of one suffix, from the `shared` cache (its rows and the ms they took), and every lookback
    /// against it.
    fn suffix(
        &self,
        case: &ReplayPrompt,
        prefix: usize,
        suffix: usize,
        (shared, shared_rows, shared_ms): (&Cache, usize, f64),
        sink: &mut Sink,
    ) -> Result<()> {
        let Self { m, draft, cm, .. } = *self;
        let comm = cm.comm;
        // The final prompt token is the first decode input, as in serving.
        let ctx_len = prefix + suffix;
        let prompt = &case.ids[..=ctx_len];
        let last = prompt[ctx_len];
        synchronize()?;
        let mut cache = shared.clone();
        let t = Timer::start();
        let pref = m.prefill_capture(&prompt[shared_rows..ctx_len], &mut cache, comm, true)?;
        finish_prefill(&cache, &pref.taps)?;
        let cold_prefill_ms = shared_ms + t.wall_ms();
        let cold = Arrival::new(m, comm, cache, pref.taps, last, "cold")?;
        let t = Timer::start();
        let segments = serialize_segments(&cold.cache, ctx_len)?;
        let serialize_ms = t.wall_ms();
        let (cold_tokens, cold_lps) =
            generate_continuation(m, comm, cold.cache.clone(), last, self.max_tokens)?;
        // A full-span lookback is exact against cold when the suffix chunks are cold's: P on the block grid, or no
        // suffix.
        let exact_possible = prefix.is_multiple_of(PREFIX_BLOCK) || suffix == 0;
        let cold_dspark = if exact_possible && case.windows.iter().any(|&w| w >= prefix) {
            Some(replay_dspark(m, draft, comm, cold.cache.clone(), prompt, &cold.taps)?.0)
        } else {
            None
        };

        for &window in &case.windows {
            let Replayed {
                hit,
                lookback,
                cuts,
                restore_ms,
                replay_ms,
            } = self.replayed(&segments, prompt, prefix, window)?;
            // `Model::prefill_replay_window`'s choice
            let from_hit =
                window >= m.cfg.window() && leo_model::hit_origin(prefix, ctx_len, false).is_some();
            let plan = if from_hit { "hit" } else { "grid" };
            let crossing = (m.cfg.window() + PREFIX_BLOCK) as u32;
            ensure!(
                cuts.contains(&crossing) == from_hit,
                "the {plan} plan ran the forwards {cuts:?}"
            );
            let short_span = is_short_span(prefix, window);
            let short_span_proven = if short_span && case.proof_suffixes.contains(&suffix) {
                let full = self.replayed(&segments, prompt, prefix, prefix)?.hit;
                hit.ensure_equals(&full, "short-span against full-span replay")?;
                Some(true)
            } else {
                None
            };
            let first_step_rel_l2 = relative_l2(&cold.logits, &hit.logits)?;
            let (hit_tokens, hit_lps) =
                generate_continuation(m, comm, hit.cache.clone(), last, self.max_tokens)?;
            let (cold_on_hit, hit_on_cold) = if cold_tokens == hit_tokens {
                // Both paths already scored this same sample as they generated it.
                (cold_lps.clone(), hit_lps.clone())
            } else {
                let on_hit = cross_score(m, comm, cold.cache.clone(), last, &hit_tokens)?;
                let on_cold = cross_score(m, comm, hit.cache.clone(), last, &cold_tokens)?;
                (on_hit, on_cold)
            };
            let (dspark_digest, dspark_tokens) =
                replay_dspark(m, draft, comm, hit.cache.clone(), prompt, &hit.taps)?;
            let full_span_exact = if exact_possible && window >= prefix {
                hit.ensure_equals(&cold, "full-span replay against cold")?;
                ensure!(
                    hit_tokens == cold_tokens && bits(&hit_lps) == bits(&cold_lps),
                    "full-span replay generated tokens or logprobs differ from cold"
                );
                ensure!(
                    Some(dspark_digest) == cold_dspark,
                    "full-span replay DSpark differs from cold"
                );
                Some(true)
            } else {
                None
            };
            sink.case(
                &format!("replay {} {prefix} {suffix} {window} {}", case.id, cm.name),
                json!({
                    "kind": "replay", "collective": cm.name, "id": case.id, "set": case.set,
                    "P": prefix, "suffix_len": suffix, "replay_window": window,
                    // how the forwards were cut: the plan's name, the rows replayed, each forward's rows
                    "plan": plan, "lookback": lookback, "cuts": cuts,
                    "max_tokens": self.max_tokens, "eos": m.cfg.eos_token_id,
                    "cold_shared_rows": shared_rows,
                    "cold_prefill_ms": cold_prefill_ms, "cold_ttft_ms": cold_prefill_ms + cold.first_decode_ms,
                    "block_bytes": segments[0].2.len(), "segments": segments.len(), "serialize_ms": serialize_ms,
                    "restore_ms": restore_ms, "replay_ms": replay_ms, "first_decode_ms": hit.first_decode_ms,
                    "hit_ttft_ms": restore_ms + replay_ms + hit.first_decode_ms,
                    "first_step_rel_l2": first_step_rel_l2, "ranks_identical": true,
                    "dspark_ranks_identical": true, "dspark_cycles": 8, "dspark_tokens": dspark_tokens,
                    "full_span_exact": full_span_exact,
                    "short_span": short_span, "short_span_proven": short_span_proven,
                    "cold_sha256": cold.sha256(), "hit_sha256": hit.sha256(),
                    "from_cold": {"tokens": cold_tokens, "cold_lp_bits": bits(&cold_lps), "hit_lp_bits": bits(&hit_on_cold)},
                    "from_hit": {"tokens": hit_tokens, "cold_lp_bits": bits(&cold_on_hit), "hit_lp_bits": bits(&hit_lps)},
                }),
            )?;
        }
        Ok(())
    }

    /// The path of a hit: `prefix` restored from `segments`, `window` rows (at most the prefix) replayed, then the suffix.
    fn replayed(
        &self,
        segments: &[(usize, usize, Vec<u8>)],
        prompt: &[u32],
        prefix: usize,
        window: usize,
    ) -> Result<Replayed> {
        let (m, comm) = (self.m, self.cm.comm);
        let (&last, ctx) = prompt.split_last().context("an empty prompt")?;
        let t = Timer::start();
        let mut cache = restore_prefix(&m.cfg, segments, prefix)?;
        let restore_ms = t.wall_ms();
        let t = Timer::start();
        let replay = m.prefill_replay_window(ctx, &mut cache, comm, window)?;
        finish_prefill(&cache, &replay.taps)?;
        let replay_ms = t.wall_ms();
        let chunks = take_chunk_timings();
        let start = chunks.first().context("a replay without chunks")?.ctx_start as usize;
        Ok(Replayed {
            hit: Arrival::new(m, comm, cache, replay.taps, last, "replay")?,
            lookback: prefix - start,
            cuts: chunks.iter().map(|c| c.rows).collect(),
            restore_ms,
            replay_ms,
        })
    }
}

/// One block's cost: prefill with range metadata, end-of-request serialization, restore (evaluated), and
/// the key chain over the ctx.
fn prefix_block(
    rank: &Rank,
    cfg: &Config,
    cm: &Comm,
    c: &Common,
    sink: &mut Sink,
    ctx: &[u32],
) -> Result<()> {
    let m = &rank.model;
    let mut cache = m.new_cache();
    let pre = m.prefill_capture(ctx, &mut cache, cm.comm, false)?;
    finish_prefill(&cache, &pre.taps)?;
    ensure!(pre.blocks.len() == 1, "{} blocks of one", pre.blocks.len());
    let block = pre.blocks[0];
    let bytes = cache.read_block_bytes(block.start, block.end)?;
    let mut with_capture = Vec::new();
    let mut without_capture = Vec::new();
    let mut capture_delta = Vec::new();
    for i in 0..c.warmup.max(1) + c.reps {
        let sample = |capture| -> Result<f64> {
            let mut fresh = m.new_cache();
            let t = Timer::start();
            if capture {
                m.prefill_capture(ctx, &mut fresh, cm.comm, false)?;
            } else {
                m.prefill(ctx, &mut fresh, cm.comm)?;
            }
            finish_prefill(&fresh, &[])?;
            Ok(t.wall_ms())
        };
        let (a, b) = if i % 2 == 0 {
            (sample(true)?, sample(false)?)
        } else {
            let b = sample(false)?;
            (sample(true)?, b)
        };
        cm.comm.check()?;
        if i >= c.warmup.max(1) {
            with_capture.push(a);
            without_capture.push(b);
            capture_delta.push(a - b);
        }
    }
    let mut to = Vec::new();
    let mut from = Vec::new();
    for i in 0..c.warmup.max(1) + c.reps {
        let t = Timer::start();
        let b = cache.read_block_bytes(block.start, block.end)?;
        let w = t.wall_ms();
        let t = Timer::start();
        let st = BlockState::from_bytes(cfg, block.start, block.end, &b)?;
        let cache = Cache::from_blocks(cfg, &[st])?;
        let slots: Vec<Array> = cache.layers.iter().flat_map(|l| l.slots()).collect();
        eval(&slots.iter().collect::<Vec<_>>())?;
        if i >= c.warmup.max(1) {
            to.push(w);
            from.push(t.wall_ms());
        }
    }
    let d = domain(cfg, [0; 32], &"00".repeat(32), rank.rank(), rank.size())?;
    let mut chain = Vec::new();
    for i in 0..c.warmup.max(1) + c.reps {
        let t = Timer::start();
        let ks = keys::chain_keys(&d, ctx);
        let w = t.wall_ms();
        ensure!(ks.len() == 1, "{} keys", ks.len());
        if i >= c.warmup.max(1) {
            chain.push(w);
        }
    }
    let capture_times = merge(
        merge(
            spread("prefill_with_capture", &with_capture),
            spread("prefill_without_capture", &without_capture),
        ),
        spread("capture_delta", &capture_delta),
    );
    sink.case(
        &format!("prefix {}", cm.name),
        merge(
            merge(
                capture_times,
                merge(spread("serialize", &to), spread("restore", &from)),
            ),
            merge(
                spread("keys", &chain),
                json!({
                    "kind": "prefix",
                    "collective": cm.name,
                    "block_tokens": PREFIX_BLOCK,
                    "block_bytes": bytes.len(),
                    "capture_metadata_bytes": std::mem::size_of_val(&block),
                    "reps": c.reps,
                }),
            ),
        ),
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn batch_mixes_parse_and_refuse() {
        let v = |x: &[&str]| x.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            parse_mixes(&v(&["72,72", "8, 9,10"])).unwrap(),
            [vec![72, 72], vec![8, 9, 10]]
        );
        for bad in [
            &[][..],
            &["72"],
            &["72,0"],
            &["4096,1"],
            &["1,1,1,1,1,1,1,1,1"],
            &["a,b"],
        ] {
            assert!(parse_mixes(&v(bad)).is_err(), "{bad:?}");
        }
    }

    fn work(ids: &[&[u32]]) -> Vec<WorkloadPrompt> {
        ids.iter()
            .enumerate()
            .map(|(i, ids)| WorkloadPrompt {
                id: json!(i),
                set: "gsm8k".into(),
                ids: ids.to_vec(),
                continuation: None,
            })
            .collect()
    }

    /// `workload_prompt(P, k)` starts at workload prompt k, concatenates the following ones up to P rows and wraps past
    /// the workload's end, so prompts repeat after its length.
    #[test]
    fn workload_prompts_advance_and_wrap() {
        let real = work(&[&[10, 11], &[20, 21, 22], &[30]]);
        let calls: Vec<Vec<u32>> = (1..=6).map(|k| workload_prompt(&real, 2, k)).collect();
        assert_eq!(
            calls,
            [
                vec![20, 21],
                vec![30, 10],
                vec![10, 11],
                vec![20, 21],
                vec![30, 10],
                vec![10, 11]
            ]
        );
        assert_eq!(workload_prompt(&real, 7, 2), [30, 10, 11, 20, 21, 22, 30]);
        assert_eq!(workload_prompt(&real, 2, 0), workload_prompt(&real, 2, 3));
    }

    use clap::Parser;

    use super::*;

    #[derive(clap::Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn defaults_cover_the_short_prompt_range() {
        let a = Cli::try_parse_from(["prefill"]).unwrap().args;
        assert!(a.rows.contains(&72) && a.rows.contains(&532) && a.rows.contains(&4096));
        assert_eq!(a.ctx, [0, 2048]);
        assert_eq!(
            a.paths
                .iter()
                .map(|p| p.variant().name())
                .collect::<Vec<_>>(),
            ["own", "grouped", "unsorted", "native", "nax"]
        );
        assert_eq!(a.parts.len(), 6);
        assert_eq!(
            a.variants,
            [WholeArg::Own, WholeArg::OwnTaps, WholeArg::Skip]
        );
        let a = Cli::try_parse_from([
            "prefill",
            "--rows",
            "5,6",
            "--paths",
            "nax",
            "--parts",
            "prefill",
            "--variants",
            "own",
        ])
        .unwrap()
        .args;
        assert_eq!((a.rows, a.paths.len()), (vec![5, 6], 1));
        assert_eq!(
            (a.parts, a.variants),
            (vec![Part::Prefill], vec![WholeArg::Own])
        );
        assert!(Cli::try_parse_from(["prefill", "--paths", "fast"]).is_err());
    }

    /// `--dump-routes` is opt-in, and the dump writes each call's ids as u32 little-endian [rows, topk] with an index
    /// entry per file, rewriting the index after every pass.
    #[test]
    fn route_dump_files_and_index() {
        assert!(
            Cli::try_parse_from(["prefill"])
                .unwrap()
                .args
                .dump_routes
                .is_none()
        );
        let a = Cli::try_parse_from(["prefill", "--dump-routes", "routes"])
            .unwrap()
            .args;
        assert_eq!(a.dump_routes, Some(PathBuf::from("routes")));

        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("routes");
        let mut d = RouteDump::new(&dir, 384).unwrap();
        let call = |chunk, layer, ids: Vec<u32>| ChunkRoutes {
            chunk,
            layer,
            rows: 2,
            ids,
        };
        d.add("tp", 4100, 0, true, &[call(0, 0, vec![1, 2, 3, 4, 5, 383])])
            .unwrap();
        d.add("tp", 4100, 0, true, &[call(1, 0, vec![7; 6])])
            .unwrap();
        let bytes = std::fs::read(dir.join("tp-P4100-ctx0-c0-l0.u32")).unwrap();
        let ids: Vec<u32> = bytes
            .chunks(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(ids, [1, 2, 3, 4, 5, 383]);
        let index: Value =
            serde_json::from_slice(&std::fs::read(dir.join("index.json")).unwrap()).unwrap();
        assert_eq!(index["n_experts"], 384);
        let e = index["entries"].as_array().unwrap();
        assert_eq!(e.len(), 2);
        assert_eq!(e[1]["file"], "tp-P4100-ctx0-c1-l0.u32");
        assert_eq!(
            (&e[1]["chunk"], &e[1]["rows"], &e[1]["topk"]),
            (&json!(1), &json!(2), &json!(3))
        );
        assert!(d.add("tp", 1, 0, false, &[call(0, 1, vec![1; 5])]).is_err());
    }

    #[test]
    fn memory_and_replay_are_opt_in() {
        let a = Cli::try_parse_from(["prefill"]).unwrap().args;
        assert!(!a.parts.contains(&Part::Memory) && !a.parts.contains(&Part::Replay));
        assert_eq!(a.memory_lengths, [16384, 131072, 262144]);
        assert!(a.replay_jsonl.is_none());
        assert_eq!(a.replay_max_tokens, 128);
        let a = Cli::try_parse_from([
            "prefill",
            "--parts",
            "memory,replay",
            "--memory-lengths",
            "1,8192",
            "--replay-jsonl",
            "replay.jsonl",
            "--replay-max-tokens",
            "7",
        ])
        .unwrap()
        .args;
        assert_eq!(a.parts, [Part::Memory, Part::Replay]);
        assert_eq!(a.memory_lengths, [1, 8192]);
        assert_eq!(a.replay_jsonl, Some(PathBuf::from("replay.jsonl")));
        assert_eq!(a.replay_max_tokens, 7);
    }

    #[test]
    fn replay_cohort_requires_a_last_input_at_each_real_boundary() {
        let mut row = json!({
            "id": "book", "set": "long", "ids": vec![1u32; PREFIX_BLOCK + 2],
            "suffixes": [0, 1], "windows": [128, 4096],
        });
        let text = row.to_string();
        let cohort = replay_prompts(&text, 128).unwrap();
        assert_eq!(cohort[0].suffixes, [0, 1]);
        assert_eq!(cohort[0].windows, [128, 4096]);
        assert!(replay_prompts(&format!("{text}\n{text}"), 128).is_err());
        assert!(replay_prompts(&text, 0).is_err());
        row["suffixes"] = json!([2]);
        assert!(replay_prompts(&row.to_string(), 128).is_err());
        row["suffixes"] = json!([1]);
        row["windows"] = json!([128, 128]);
        assert!(replay_prompts(&row.to_string(), 128).is_err());
    }

    #[test]
    fn replay_cohort_prefixes_default_to_a_block_and_stay_on_the_unit() {
        let mut row = json!({
            "id": "book", "set": "long", "ids": vec![1u32; PREFIX_BLOCK + 640 + 3],
            "suffixes": [0, 2], "windows": [128],
        });
        assert_eq!(
            replay_prompts(&row.to_string(), 128).unwrap()[0].prefixes,
            [PREFIX_BLOCK]
        );
        row["prefixes"] = json!([PREFIX_UNIT, PREFIX_BLOCK + 640]);
        assert_eq!(
            replay_prompts(&row.to_string(), 128).unwrap()[0].prefixes,
            [PREFIX_UNIT, PREFIX_BLOCK + 640]
        );
        // off the unit, repeated, zero, or leaving no last input
        for bad in [
            json!([PREFIX_UNIT + 1]),
            json!([128, 128]),
            json!([0]),
            json!([PREFIX_BLOCK + 640 + 128]),
        ] {
            row["prefixes"] = bad;
            assert!(replay_prompts(&row.to_string(), 128).is_err());
        }
    }

    #[test]
    fn replay_proofs_name_a_suffix_and_a_short_span() {
        let p = 4 * PREFIX_BLOCK + 128;
        let mut row = json!({
            "id": "book", "set": "long", "ids": vec![1u32; p + 3], "prefixes": [p], "suffixes": [0, 2],
            "windows": [128, 3 * PREFIX_BLOCK + 128], "proof_suffixes": [2],
        });
        assert_eq!(
            replay_prompts(&row.to_string(), 128).unwrap()[0].proof_suffixes,
            [2]
        );
        row["proof_suffixes"] = json!([1]);
        assert!(replay_prompts(&row.to_string(), 128).is_err());
        row["proof_suffixes"] = json!([2]);
        row["windows"] = json!([128, 3 * PREFIX_BLOCK]);
        assert!(replay_prompts(&row.to_string(), 128).is_err());
    }

    /// A short span starts on a block boundary, at least three whole blocks before the prefix's own block, and that
    /// is more rows than the first chunk's rounding can reach through the layers' sliding windows.
    #[test]
    fn short_spans_reach_past_the_first_chunk() {
        for (off, spans) in [(0, [false, true, true]), (2048, [true, false, false])] {
            let p = 16 * PREFIX_BLOCK + off;
            let three = 3 * PREFIX_BLOCK;
            let got = [three + 2048, three, 4 * PREFIX_BLOCK].map(|w| is_short_span(p, w));
            assert_eq!(got, spans, "offset {off}");
        }
        assert!(!is_short_span(4 * PREFIX_BLOCK, 2 * PREFIX_BLOCK));
        // the whole prefix is the full span
        assert!(!is_short_span(3 * PREFIX_BLOCK, 3 * PREFIX_BLOCK));
        let cfg = Config::from_dir(&leo_paths::reduced_model()).unwrap();
        assert_eq!(cfg.n_layers(), 40);
        let reach = PREFIX_BLOCK + cfg.n_layers() * (cfg.window() - 1);
        assert!(reach <= SHORT_SPAN_BLOCKS * PREFIX_BLOCK);
    }

    #[test]
    fn shared_cold_rows_end_before_the_first_prompt_tap() {
        let p = 31 * PREFIX_BLOCK + 2048;
        assert_eq!(shared_cold_rows(p, &[5000, 16384], 128), 32 * PREFIX_BLOCK);
        assert_eq!(shared_cold_rows(p, &[2048 + 127], 128), 31 * PREFIX_BLOCK);
        assert_eq!(shared_cold_rows(p, &[2048 + 128], 128), 32 * PREFIX_BLOCK);
        assert_eq!(shared_cold_rows(PREFIX_BLOCK, &[0, 1, 64], 128), 0);
        assert_eq!(shared_cold_rows(128, &[0], 128), 0);
    }

    /// Two ranks that hold the same shard: this rank's partial as every sum, its rows for both in every gather.
    struct Twins(leo_tp::Identity);

    impl Collective for Twins {
        fn rank(&self) -> usize {
            self.0.rank()
        }
        fn size(&self) -> usize {
            self.0.size()
        }
        fn sum_partial(&self, x: &Array) -> Result<Array> {
            self.0.sum_partial(x)
        }
        fn all_sum(&self, x: &Array) -> Result<Array> {
            self.0.all_sum(x)
        }
        fn all_gather(&self, x: &Array) -> Result<Array> {
            ops::concatenate(&vec![x; self.size()], 0)
        }
        fn window(&self) -> leo_tp::WindowCtx {
            self.0.window()
        }
        fn check(&self) -> Result<()> {
            self.0.check()
        }
        fn exchanges(&self) -> bool {
            false
        }
    }

    /// The records of `hits` on the reduced model: cohort rows of one prefix, without their text.
    fn replay_records(hits: &[Value]) -> Vec<Value> {
        let _g = leo_mlx::test::gpu_lock();
        use leo_model::fixtures::{Weights, token_ids};
        let m = Weights::reduced().unwrap().model(1).unwrap();
        let draft = Draft::load_parts(
            &Weights::draft().unwrap(),
            &Config::from_dir(&leo_paths::test_draft()).unwrap(),
            m.embed.clone(),
            m.head_half.clone(),
            1,
            2,
        )
        .unwrap();
        let comm = Twins(leo_tp::Identity::new(1, 2));
        let cm = Comm {
            name: "twins",
            comm: &comm,
        };
        let replay = Replay {
            m: &m,
            draft: &draft,
            cm: &cm,
            max_tokens: 2,
        };
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("records.jsonl");
        let mut sink = Sink::create(&path, "prefill", 1).unwrap();
        for hit in hits {
            let ids = token_ids(5 * PREFIX_BLOCK, 23, m.cfg.vocab());
            let row = merge(
                hit.clone(),
                json!({"id": "text", "set": "random", "ids": ids}),
            );
            let case = &replay_prompts(&row.to_string(), 2).unwrap()[0];
            replay.hit(case, case.prefixes[0], &mut sink).unwrap();
        }
        sink.finish().unwrap();
        std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    /// A record holds the forwards' rows as built. One suffix, no exact span: this is the routine tier's whole probe path.
    #[test]
    fn replay_records_the_cuts() {
        let r = replay_records(&[json!({"prefixes": [128], "suffixes": [40], "windows": [128]})]);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0]["cuts"], json!([128, 40]));
        assert_eq!(
            (&r[0]["plan"], &r[0]["lookback"], &r[0]["short_span"]),
            (&json!("grid"), &json!(128), &json!(false))
        );
        assert_eq!(r[0]["full_span_exact"], Value::Null);
    }

    /// Everything a suffix scores is the same whether its cold prefill runs in one call or continues the shared one. The
    /// empty suffix is exact at the full span.
    #[test]
    #[ignore = "check-long: four prefills past a production block"]
    fn replay_shares_the_cold_prefill_exactly() {
        let s = PREFIX_BLOCK + 40;
        let r = replay_records(&[
            json!({"prefixes": [128], "suffixes": [0, s], "windows": [128]}),
            json!({"prefixes": [128], "suffixes": [s], "windows": [128]}),
        ]);
        assert_eq!(r.len(), 3);
        assert_eq!(r[0]["full_span_exact"], true);
        assert_eq!(r[0]["hit_sha256"], r[0]["cold_sha256"]);
        assert_eq!(r[0]["cuts"], json!([128]));
        assert_eq!(
            (&r[1]["cold_shared_rows"], &r[2]["cold_shared_rows"]),
            (&json!(0), &json!(PREFIX_BLOCK))
        );
        assert_same_scores(&r[1], &r[2]);
        assert_eq!(r[2]["cuts"], json!([128, PREFIX_BLOCK - 128, 168]));
    }

    /// Two records of one text and suffix that differ only in how they got there.
    fn assert_same_scores(a: &Value, b: &Value) {
        for k in [
            "cold_sha256",
            "hit_sha256",
            "from_cold",
            "from_hit",
            "first_step_rel_l2",
            "dspark_tokens",
        ] {
            assert_eq!(a[k], b[k], "{k}");
        }
    }

    /// The short span leaves the full span's cache, taps and first logits, and scores as it does.
    #[test]
    #[ignore = "check-long: a five-block prompt, cold and replayed at the full and the short span"]
    fn replay_short_span_equals_the_full_span() {
        let p = 4 * PREFIX_BLOCK + 128;
        let short = 3 * PREFIX_BLOCK + 128;
        let r = replay_records(&[json!({
            "prefixes": [p], "suffixes": [300], "windows": [128, short, p], "proof_suffixes": [300],
        })]);
        assert_eq!(r.len(), 3);
        assert_eq!(r[1]["short_span_proven"], true);
        assert_eq!(r[1]["cuts"], json!([4096, 4096, 4096, 128, 300]));
        assert_eq!(r[2]["cuts"], json!([4096, 4096, 4096, 4096, 128, 300]));
        assert_eq!(
            (&r[0]["short_span"], &r[2]["short_span"]),
            (&json!(false), &json!(false))
        );
        assert_same_scores(&r[1], &r[2]);
        // the comparison sees a replay that is too short
        assert_ne!(r[0]["hit_sha256"], r[2]["hit_sha256"]);
    }

    #[test]
    fn first_step_relative_l2_uses_full_norm() {
        let x = relative_l2(&[3.0, 4.0], &[0.0, 0.0]).unwrap();
        assert_eq!(x, 1.0);
        assert_eq!(relative_l2(&[3.0, 4.0], &[3.0, 5.0]).unwrap(), 0.2);
        assert!(relative_l2(&[3.0], &[3.0, 4.0]).is_err());
        assert!(relative_l2(&[1.0], &[f32::NAN]).is_err());
    }

    #[test]
    fn spread_names_its_fields() {
        let s = spread("wall", &[3.0, 1.0, 2.0]);
        assert_eq!(s["wall_p50_ms"], json!(2.0));
        assert_eq!(s["wall_p10_ms"], json!(1.0));
        let m = merge(json!({"a": 1}), json!({"b": 2}));
        assert_eq!(m, json!({"a": 1, "b": 2}));
        assert_eq!(gb_per_s(1e9, 1000.0), 1.0);
    }
}
