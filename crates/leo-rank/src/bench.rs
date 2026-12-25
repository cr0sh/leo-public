//! `leo-rank bench` (started on both hosts by `leoctl run -- bench ...`): decode speed, the identity run and the
//! workload prompts, with per-rank records for comparison.
//!
//! Every generation goes the way the HTTP engine runs a request (through [`RankModel`]): a fresh cache,
//! `prefill(prompt[..n-1])`, then decode from the prompt's last token (greedy; the workload may sample), plain
//! (config `plain`, named `leo`), DSpark with K drafts per cycle (config `d<K>`, named `leo@d<K>`; needs the
//! tp2-dspark model dir). The speculative modes run through [`spec_generate`], the engine's speculative path.
//!
//! - Timed runs (`--warmup` + `--reps`, warm-ups first; per repetition every `--configs` config once, in order):
//!   each a fresh `--prompt-tokens` prompt ([`prompts::timed_prompt`], nonce by run
//!   index) and `--tokens` tokens. EOS's logit is lowered by [`EOS_BIAS`] (EOS is never
//!   chosen and generation does not stop). A wall stamp per token once it is on the host (a DSpark cycle's tokens share
//!   one: bursts); the per-token times are the gaps between stamps, the first [`DROP`] dropped. One
//!   line per run is appended to `$LEO_RUN_DIR/runs.jsonl` ([`RunRecord`], the reference schema, with its DSpark record
//!   [`DsparkRecord`] for DSpark configs).
//! - `--identity`: the 5 identity prompts ([`prompts::identity_prompts`]), [`IDENTITY_TOKENS`] tokens each, in
//!   `--identity-config` (default `plain`), written as `$LEO_RUN_DIR/identity-<name>.json` ([`Identity`]; `leo`,
//!   `leo@d<K>`). Plain: EOS biased, never stops, both logprobs per token. DSpark (`d<K>`):
//!   as serving decodes a greedy request, no logit bias, ending at the first EOS (included); `logprob_hex` is then the
//!   unbiased logprob too (equal to `logprob_raw_hex`), and each prompt carries the DSpark record.
//! - `--regression-prompts`: the same (in `--identity-config`) for the three compiled-in regression prompts,
//!   written as `$LEO_RUN_DIR/regression-prompts-<name>.json` (prompts `regression-r1..3`).
//! - `--prompts-jsonl FILE`: the workload mode. The `{id, set, ids}` lines of FILE (header lines skipped), the
//!   first `--prompts-limit` of each set (0: all) of `--prompts-sets` (default: all), prompt-outer and config-inner
//!   over `--prompts-configs` (default: `--configs`): no logit bias, each decode ends at the first EOS (included) or
//!   after `--prompts-tokens` tokens. Greedy by default; with `--temperature T > 0` (and `--top-p`, `--seed`) every
//!   decode samples as the engine runs a sampled request with that seed: plain with the one-step lookahead (each
//!   token drawn on the GPU at one uniform of the seed's stream per step; [`generate_sampled`]), `d<K>` speculatively
//!   ([`spec_generate`] with the params). One [`PromptRecord`] per prompt and config in `$LEO_RUN_DIR/prompts.jsonl`
//!   (the reference schema: tokens, logprob bits, decode wall ms, DSpark record; sampled ones also carry their params).
//!
//! - `--nll-jsonl FILE`: teacher-forced NLL through verify blocks of [`nll::ITEM_ROWS`] rows against plain decode on
//!   the same texts (`crate::nll`), `$LEO_RUN_DIR/nll.jsonl` and a summary per set. With `--nll-prefill-batch K`,
//!   instead groups of K texts prefill as one batched pass against each text's solo prefill. With
//!   `--nll-prefill-path P`, instead each text's prefill is forced onto path P and run on its own path; both paths'
//!   greedy continuations are scored under both paths (`crate::nll::path_item`).
//!
//! Before every generation both ranks check they built the same prompt (which also lines them up); after the
//! runs they check their tokens, logprob bits (identity and workload) and every cycle's (R, accepted) are the same.
//! A rank mismatch fails the command after the files are written. stdout: one JSON line per run, per identity run,
//! per workload prompt and a summary per config.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use leo_engine::{SamplingParams, StepModel, sampling};
use leo_mlx::ops::{add, argmax, concatenate, logsumexp, slice, slice_update, subtract, take};
use leo_mlx::{Array, eval};
use leo_model::probe::prefill::Variant;
use leo_tp::Collective;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::chat::DeepseekV41Chat;
use crate::env::RankEnv;
use crate::identity::{IDENTITY_TOKENS, Identity, IdentityPrompt, PREFILL_STEP, logprob_hex};
use crate::nll;
/// How a config decodes greedy requests (`plain` or `d<K>`).
pub use crate::rank::Mode;
use crate::rank::{
    Drafts, EOS_BIAS, GpuLogits, PickRule, Rank, RankCache, RankModel, decode_params,
    greedy_lookahead, lookahead, on_mlx_thread, same_on_ranks, spec_generate,
};
use crate::{prompts, regression};

/// Generated tokens whose gaps are not counted (the first gaps include warm-up effects), as the reference.
pub const DROP: usize = 3;

#[derive(clap::Args, Clone, Debug)]
pub struct Args {
    /// Timed runs per config (after the warm-ups); 0 for none.
    #[arg(long, default_value_t = 5)]
    pub reps: usize,
    /// Warm-up repetitions before the timed ones (recorded with `"warmup": true`).
    #[arg(long, default_value_t = 1)]
    pub warmup: usize,
    /// Greedy tokens per timed run.
    #[arg(long, default_value_t = 256)]
    pub tokens: usize,
    /// Prompt length of the timed runs.
    #[arg(long, default_value_t = 128)]
    pub prompt_tokens: usize,
    /// Configs of the timed runs, each repetition in this order: `plain` (plain greedy, `leo`), `d<K>` (DSpark with
    /// K drafts per cycle, `leo@d<K>`; needs the tp2-dspark model dir).
    #[arg(long, value_delimiter = ',', default_value = "plain")]
    pub configs: Vec<Mode>,
    /// Also run the 5 identity prompts (256 tokens each, in `--identity-config`) and write identity-<name>.json.
    #[arg(long)]
    pub identity: bool,
    /// Also decode the three regression prompts (256 tokens each, as identity) into regression-prompts-<name>.json.
    #[arg(long)]
    pub regression_prompts: bool,
    /// The config of `--identity` and `--regression-prompts`: `plain` (EOS biased, `leo`), `d<K>` (DSpark as
    /// served: no logit bias, ends at EOS; `leo@d<K>`).
    #[arg(long, default_value = "plain")]
    pub identity_config: Mode,
    /// Workload prompts: one `{id, set, ids}` JSON per line (the same path on both Macs).
    #[arg(long)]
    pub prompts_jsonl: Option<PathBuf>,
    /// The workload sets to run (default: all).
    #[arg(long, value_delimiter = ',')]
    pub prompts_sets: Vec<String>,
    /// The first N prompts of each set, in file order (0: all).
    #[arg(long, default_value_t = 0)]
    pub prompts_limit: usize,
    /// Most tokens per workload prompt (each ends at its first EOS).
    #[arg(long, default_value_t = 384)]
    pub prompts_tokens: usize,
    /// Configs of the workload prompts (default: `--configs`).
    #[arg(long, value_delimiter = ',')]
    pub prompts_configs: Vec<Mode>,
    /// The workload's sampling temperature: 0 greedy, > 0 sampled (`--prompts-jsonl` only).
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f32,
    /// The workload's top_p nucleus, in (0, 1] (sampled only).
    #[arg(long, default_value_t = 1.0)]
    pub top_p: f32,
    /// The workload's sampling seed: every decode draws from this seed's stream, as a request with it.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Teacher-forced NLL texts (`crate::nll`): `{id, set, ids}` lines (the continuation is plain greedy's, and a
    /// d1 decode is checked against it) or `{id, set, ids, continuation}` lines (a fixed text).
    #[arg(long)]
    pub nll_jsonl: Option<PathBuf>,
    /// The NLL sets to run (default: all).
    #[arg(long, value_delimiter = ',')]
    pub nll_sets: Vec<String>,
    /// The first N NLL items of each set, in file order (0: all).
    #[arg(long, default_value_t = 0)]
    pub nll_limit: usize,
    /// Most tokens of a generated continuation (it ends at its first EOS).
    #[arg(long, default_value_t = 384)]
    pub nll_tokens: usize,
    /// Compare independent teacher-forced texts in batches of this size against plain decode.
    #[arg(long)]
    pub nll_batch: Option<usize>,
    /// With `--nll-batch`: the batch's texts share ragged batched verify blocks instead of decode steps, text i of a
    /// group in blocks of the i-th of these rows (cycled; each 2..=32), compared against each text alone in
    /// single-stream verify blocks of the same rows (`crate::nll::batch_verify_items`).
    #[arg(long, value_delimiter = ',')]
    pub nll_verify_rows: Vec<usize>,
    /// Instead of verify blocks: force the prefill MoE onto this path (`native`, `nax`, `unsorted`, `grouped` or
    /// `own`) and compare against its own path. Generate a greedy continuation on each, score both under both,
    /// and bootstrap the symmetric ΔNLL = own − forced (`crate::nll::path_item`).
    #[arg(long, value_parser = parse_prefill_path)]
    pub nll_prefill_path: Option<Variant>,
    /// With `--nll-prefill-path`: texts of more prefill rows (the prompt but its last token) are controls, prefilled
    /// on their own path on both sides.
    #[arg(long, default_value_t = 170)]
    pub nll_prefill_max_rows: usize,
    /// Instead of verify blocks: prefill groups of this many texts (2..=8) as one `Model::prefill_batch` and compare
    /// each against its solo prefill (`crate::nll::batch_path_items`): cache, first-step logits, DSpark prompt taps,
    /// and the paired ΔNLL of a greedy continuation from each cache. A text whose own MoE path is the pass's is a
    /// control and must be byte-equal.
    #[arg(long)]
    pub nll_prefill_batch: Option<usize>,
    /// With `--nll-prefill-batch`: the text in slot i of a group is cut to R + 1 tokens (R prefill rows), R the i-th
    /// of these (cycled; 0 keeps the text whole), from a window of the text that differs per text
    /// (`crate::nll::cut_text`); a repeated token sequence is skipped. Picks the part sizes of a pass.
    #[arg(long, value_delimiter = ',')]
    pub nll_prefill_batch_cut: Vec<usize>,
    /// Print the MLX memory trace of every prefill to stderr (the rank log), one line per half-layer.
    #[arg(long)]
    pub mem_trace: bool,
    /// Record each workload generation's routed experts to `$LEO_RUN_DIR/routes.jsonl` (`--prompts-jsonl` only).
    #[arg(long)]
    pub route_trace: bool,
}

/// A `--nll-prefill-path` path: any of the prefill MoE's but `skip` (which leaves no cache to compare).
fn parse_prefill_path(s: &str) -> Result<Variant, String> {
    match Variant::parse(s) {
        Some(Variant::Skip) | None => Err(format!(
            "{s}: want own, {}",
            Variant::PATHS.map(Variant::name).join(", ")
        )),
        Some(v) => Ok(v),
    }
}

/// NumPy's linear percentiles, max, mean and `tok_s = 1000 / mean`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Stats {
    pub n: usize,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
    pub max: f64,
    pub mean: f64,
    pub tok_s: f64,
}

/// [`Stats`] of `ms` (not empty).
pub fn stats(ms: &[f64]) -> Result<Stats> {
    ensure!(!ms.is_empty(), "no per-token times");
    let mut a = ms.to_vec();
    a.sort_by(f64::total_cmp);
    let mean = a.iter().sum::<f64>() / a.len() as f64;
    Ok(Stats {
        n: a.len(),
        p50: percentile(&a, 50.0),
        p90: percentile(&a, 90.0),
        p99: percentile(&a, 99.0),
        max: a[a.len() - 1],
        mean,
        tok_s: 1000.0 / mean,
    })
}

/// numpy's default (linear) percentile `p` (0..=100) of the sorted, non-empty `a`.
pub(crate) fn percentile(a: &[f64], p: f64) -> f64 {
    let h = (a.len() - 1) as f64 * p / 100.0;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(a.len() - 1);
    a[lo] + (h - lo as f64) * (a[hi] - a[lo])
}

/// The gaps in ms between consecutive stamps after dropping the first [`DROP`] stamps.
pub fn token_gaps_ms(stamps: &[Instant]) -> Vec<f64> {
    stamps
        .iter()
        .skip(DROP)
        .zip(stamps.iter().skip(DROP + 1))
        .map(|(a, b)| (*b - *a).as_secs_f64() * 1e3)
        .collect()
}

fn round4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}

/// The DSpark record of one decode's verify cycles.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DsparkRecord {
    /// Per cycle `[R, accepted, ms]`: R = drafts + 1 verified rows, the accepted count, ms since the previous
    /// cycle's end (None for the first).
    pub steps: Vec<(usize, usize, Option<f64>)>,
    /// Mean accepted + 1.
    pub tokens_per_step: f64,
    /// P(draft j accepted | the cycle reached draft j), j = 1 ..= the most drafts of a cycle.
    pub accept: Vec<Option<f64>>,
    /// Per cycle the depth of the block verified (adaptive DSpark drops a `d<K>` decode to 1 and probes K again);
    /// not in the reference schema: empty, and not written, for records built by [`dspark_record`] alone.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub depths: Vec<usize>,
}

/// [`DsparkRecord`] of `cycles` = (R, accepted, end stamp) in order; None when there are none (the reference formula).
pub fn dspark_record(cycles: &[(usize, usize, Instant)]) -> Option<DsparkRecord> {
    if cycles.is_empty() {
        return None;
    }
    let steps = cycles
        .iter()
        .enumerate()
        .map(|(i, &(r, m, t))| {
            let ms = (i > 0).then(|| round4((t - cycles[i - 1].2).as_secs_f64() * 1e3));
            (r, m, ms)
        })
        .collect();
    let depth = cycles.iter().map(|c| c.0 - 1).max().unwrap_or(0);
    let accept = (1..=depth)
        .map(|j| {
            let reached = cycles
                .iter()
                .filter(|&&(r, m, _)| r > j && m + 1 >= j)
                .count();
            let took = cycles.iter().filter(|&&(_, m, _)| m >= j).count();
            (reached > 0).then(|| round4(took as f64 / reached as f64))
        })
        .collect();
    let emitted: usize = cycles.iter().map(|c| c.1 + 1).sum();
    Some(DsparkRecord {
        steps,
        tokens_per_step: round4(emitted as f64 / cycles.len() as f64),
        accept,
        depths: Vec::new(),
    })
}

/// One line of `runs.jsonl` (the reference record schema).
#[derive(Clone, Debug, Serialize)]
pub struct RunRecord {
    pub index: usize,
    pub config: String,
    /// Warm-ups count up to 0 (`-warmup + 1 ..= 0`), timed runs from 1.
    pub rep: i64,
    pub warmup: bool,
    pub rank: usize,
    pub prompt_tokens: usize,
    /// From before the cache and prefill to the first token on the host.
    pub ttft_ms: f64,
    pub stats: Stats,
    /// The gaps, rounded to 4 decimals as the reference.
    pub token_ms: Vec<f64>,
    pub tokens: Vec<u32>,
    /// The DSpark record; none for plain decode.
    pub dspark: Option<DsparkRecord>,
}

impl RunRecord {
    pub fn new(
        index: usize,
        config: Mode,
        rep: i64,
        rank: usize,
        prompt_tokens: usize,
        g: &Generation,
    ) -> Result<Self> {
        let ms = token_gaps_ms(&g.stamps);
        let first = g.stamps.first().context("no tokens generated")?;
        Ok(RunRecord {
            index,
            config: config.name(),
            rep,
            warmup: rep <= 0,
            rank,
            prompt_tokens,
            ttft_ms: (*first - g.start).as_secs_f64() * 1e3,
            stats: stats(&ms)?,
            token_ms: ms.iter().map(|v| round4(*v)).collect(),
            tokens: g.tokens.clone(),
            dspark: g.dspark.clone(),
        })
    }
}

/// One line of `prompts.jsonl` (the reference workload record).
#[derive(Clone, Debug, Serialize)]
pub struct PromptRecord {
    pub id: Value,
    pub set: String,
    pub config: String,
    pub rank: usize,
    pub prompt_tokens: usize,
    pub tokens: Vec<u32>,
    /// Each token's (unbiased) logprob, numpy's `tobytes().hex()`.
    pub logprob_hex: Vec<String>,
    /// The decode ended with EOS.
    pub eos: bool,
    pub ttft_ms: f64,
    /// From the first token on the host to the last.
    pub decode_ms: f64,
    /// [`stats`] of the gaps (first [`DROP`] dropped); None with fewer than 2.
    pub stats: Option<Stats>,
    pub dspark: Option<DsparkRecord>,
    /// A sampled decode's parameters; absent for greedy ones (the reference schema).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling: Option<SamplingRecord>,
}

/// The sampling parameters of a sampled workload decode.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct SamplingRecord {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

impl SamplingRecord {
    /// The record of `p`; None when greedy.
    pub fn of(p: &SamplingParams) -> Option<Self> {
        (p.temperature > 0.0).then_some(SamplingRecord {
            temperature: p.temperature,
            top_p: p.top_p,
            seed: p.seed,
        })
    }
}

impl PromptRecord {
    pub fn new(
        p: &WorkloadPrompt,
        config: Mode,
        rank: usize,
        eos: u32,
        g: &Generation,
        params: &SamplingParams,
    ) -> Result<Self> {
        let first = *g.stamps.first().context("no tokens generated")?;
        let last = *g.stamps.last().context("no tokens generated")?;
        let ms = token_gaps_ms(&g.stamps);
        Ok(PromptRecord {
            id: p.id.clone(),
            set: p.set.clone(),
            config: config.name(),
            rank,
            prompt_tokens: p.ids.len(),
            tokens: g.tokens.clone(),
            logprob_hex: g.raw.iter().copied().map(logprob_hex).collect(),
            eos: g.tokens.last() == Some(&eos),
            ttft_ms: round3((first - g.start).as_secs_f64() * 1e3),
            decode_ms: round3((last - first).as_secs_f64() * 1e3),
            stats: if ms.len() > 1 {
                Some(stats(&ms)?)
            } else {
                None
            },
            dspark: g.dspark.clone(),
            sampling: SamplingRecord::of(params),
        })
    }
}

/// One workload prompt (a line of a `workloads.jsonl`).
#[derive(Clone, Debug, Deserialize)]
pub struct WorkloadPrompt {
    pub id: Value,
    pub set: String,
    pub ids: Vec<u32>,
    /// A fixed text to teacher-force after `ids` (`--nll-jsonl`); the workload mode ignores it.
    #[serde(default)]
    pub continuation: Option<Vec<u32>>,
}

/// The workload prompts of `text` (JSON lines; `header` lines skipped): those of `sets` (empty: all), the first
/// `limit` of each set in file order (0: all).
pub fn workload(text: &str, sets: &[String], limit: usize) -> Result<Vec<WorkloadPrompt>> {
    let mut n: BTreeMap<String, usize> = BTreeMap::new();
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line).with_context(|| format!("line {}", i + 1))?;
        if v.get("header").is_some() {
            continue;
        }
        let p: WorkloadPrompt =
            serde_json::from_value(v).with_context(|| format!("line {}", i + 1))?;
        if !sets.is_empty() && !sets.contains(&p.set) {
            continue;
        }
        let k = n.entry(p.set.clone()).or_default();
        *k += 1;
        if limit == 0 || *k <= limit {
            ensure!(!p.ids.is_empty(), "line {}: an empty prompt", i + 1);
            out.push(p);
        }
    }
    Ok(out)
}

/// The plan of timed runs: `(index, rep, config)` with warm-up reps `-warmup + 1 ..= 0` first, then `1 ..= reps`,
/// every config (an index into `--configs`) once per rep, in order; none when `reps` is 0.
pub fn plan(warmup: usize, reps: usize, configs: usize) -> Vec<(usize, i64, usize)> {
    if reps == 0 {
        return Vec::new();
    }
    (1 - warmup as i64..=reps as i64)
        .flat_map(|rep| (0..configs).map(move |c| (rep, c)))
        .enumerate()
        .map(|(index, (rep, c))| (index, rep, c))
        .collect()
}

/// The median of `v` (not empty): the mean of the middle two for an even count.
pub fn median(v: &[f64]) -> f64 {
    let mut a = v.to_vec();
    a.sort_by(f64::total_cmp);
    percentile(&a, 50.0)
}

/// One greedy generation.
pub struct Generation {
    /// Before the cache was made.
    pub start: Instant,
    pub tokens: Vec<u32>,
    /// When each token was on the host.
    pub stamps: Vec<Instant>,
    /// Identity runs: each token's logprob under the EOS-biased logits.
    pub biased: Vec<f32>,
    /// Identity and workload runs: each token's logprob under the unbiased logits.
    pub raw: Vec<f32>,
    /// DSpark: the reference record of the cycles.
    pub dspark: Option<DsparkRecord>,
    /// DSpark: each cycle's (R, accepted), which the ranks compare.
    pub cycles: Vec<(usize, usize)>,
}

impl Generation {
    fn new(start: Instant, count: usize) -> Self {
        Generation {
            start,
            tokens: Vec::with_capacity(count),
            stamps: Vec::with_capacity(count),
            biased: Vec::new(),
            raw: Vec::new(),
            dspark: None,
            cycles: Vec::new(),
        }
    }
}

/// A fresh cache with `prompt[..n-1]` prefilled, and the last prompt token.
pub(crate) fn prefilled(model: &mut RankModel<'_>, prompt: &[u32]) -> Result<(RankCache, u32)> {
    let (last, ctx) = prompt.split_last().context("empty prompt")?;
    let mut cache = model.new_cache()?;
    if !ctx.is_empty() {
        model.prefill(ctx, &mut cache)?;
    }
    Ok((cache, *last))
}

/// Greedy-generates `count` tokens after `prompt` plainly as the engine runs a request, EOS biased by
/// [`EOS_BIAS`]. With `logprobs` it also reads both logprobs of every token ([`pick_identity`], step by step);
/// without, the timed path with the one-step lookahead ([`greedy_lookahead`]): a token is on the host
/// once the next step is queued.
pub fn generate(
    model: &mut RankModel<'_>,
    prompt: &[u32],
    count: usize,
    logprobs: bool,
) -> Result<Generation> {
    let eos = *model.eos_token_ids().first().context("no EOS id")?;
    let mut g = Generation::new(Instant::now(), count);
    let (mut cache, last) = prefilled(model, prompt)?;
    if !logprobs {
        greedy_lookahead(
            model.model,
            model.comm,
            &mut cache.cache,
            last,
            count,
            Some(eos),
            |t, _| {
                g.stamps.push(Instant::now());
                g.tokens.push(t);
                true
            },
        )?;
        return Ok(g);
    }
    let mut input = last;
    for _ in 0..count {
        let logits = model.decode(input, &mut cache)?;
        let (t, b, r) = pick_identity(&logits, eos)?;
        g.biased.push(b);
        g.raw.push(r);
        g.stamps.push(Instant::now());
        g.tokens.push(t);
        input = t;
    }
    model.comm.check()?;
    Ok(g)
}

/// A workload decode, plain: greedy with no logit bias and the one-step lookahead, up to `count` tokens, ending
/// at the first EOS (included); the tokens' logprobs in `raw`.
pub fn generate_until_eos(
    model: &mut RankModel<'_>,
    prompt: &[u32],
    count: usize,
) -> Result<Generation> {
    let eos = *model.eos_token_ids().first().context("no EOS id")?;
    let mut g = Generation::new(Instant::now(), count);
    let (mut cache, last) = prefilled(model, prompt)?;
    greedy_lookahead(
        model.model,
        model.comm,
        &mut cache.cache,
        last,
        count,
        None,
        |t, l| {
            g.stamps.push(Instant::now());
            g.tokens.push(t);
            g.raw.push(l);
            t != eos
        },
    )?;
    Ok(g)
}

/// A sampled workload decode, plain, as the engine's plain decode runs a request with `p`: with the one-step
/// lookahead ([`lookahead`] with [`PickRule::Sampled`]), each token drawn on the GPU at one uniform of the seed's
/// stream per step, in order, up to `count` tokens, ending at the first EOS (included); the tokens' logprobs in `raw`.
pub fn generate_sampled(
    model: &mut RankModel<'_>,
    prompt: &[u32],
    count: usize,
    p: &SamplingParams,
) -> Result<Generation> {
    ensure!(p.temperature > 0.0, "a sampled decode at temperature 0");
    let eos = *model.eos_token_ids().first().context("no EOS id")?;
    let mut g = Generation::new(Instant::now(), count);
    let (mut cache, last) = prefilled(model, prompt)?;
    let rule = PickRule::Sampled {
        temperature: p.temperature,
        top_p: p.top_p,
        seed: p.seed,
    };
    lookahead(
        model.model,
        model.comm,
        &mut cache.cache,
        last,
        count,
        rule,
        |t, l| {
            g.stamps.push(Instant::now());
            g.tokens.push(t);
            g.raw.push(l);
            t != eos
        },
    )?;
    Ok(g)
}

/// A DSpark decode on `model` (with its [`crate::rank::DSpark`] settings) of `count` tokens after `prompt`
/// ([`spec_generate`] with `p`: greedy or sampled); with `stop_at_eos` it ends at the first EOS (included). The
/// logprobs (the model's biases applied) go to `raw`; the cycles to `dspark` and `cycles`.
pub fn generate_dspark(
    model: &mut RankModel<'_>,
    prompt: &[u32],
    count: usize,
    stop_at_eos: bool,
    p: &SamplingParams,
) -> Result<Generation> {
    let eos = *model.eos_token_ids().first().context("no EOS id")?;
    let mut g = Generation::new(Instant::now(), count);
    let (mut cache, last) = prefilled(model, prompt)?;
    let stop = |t: u32| stop_at_eos && t == eos;
    let run = spec_generate(model, &mut cache, last, count, &stop, p)?;
    let cycles: Vec<(usize, usize, Instant)> = run
        .cycles
        .iter()
        .map(|(r, t)| (r.rows, r.accepted, *t))
        .collect();
    g.dspark = dspark_record(&cycles).map(|d| DsparkRecord {
        depths: run.cycles.iter().map(|(r, _)| r.depth).collect(),
        ..d
    });
    g.cycles = cycles.iter().map(|c| (c.0, c.1)).collect();
    g.tokens = run.tokens;
    g.raw = run.logprobs;
    g.stamps = run.stamps;
    Ok(g)
}

/// The identity pick: the greedy token of the EOS-biased logits (as [`GpuLogits::greedy_eos_biased_lazy`]), its
/// logprob under the biased logits (mlx-lm's logit bias, `logits[eos] += EOS_BIAS`, comes before its logprobs:
/// the reference `logprob_hex`) and under the unbiased ones. One eval, three scalars read.
pub fn pick_identity(l: &GpuLogits, eos: u32) -> Result<(u32, f32, f32)> {
    let x = &l.0;
    let n = match x.shape()[..] {
        [n] => n,
        ref s => bail!("logits of shape {s:?}, want [vocab]"),
    };
    let e = i32::try_from(eos)?;
    ensure!(e < n, "eos {eos} outside the vocab of {n}");
    let at = slice(x, &[e], &[e + 1], &[1])?;
    let low = add(&at, &Array::from_slice(&[EOS_BIAS], &[1]))?;
    let biased = slice_update(x, &low, &[e], &[e + 1], &[1])?;
    let i = argmax(&biased, 0, false)?;
    let lp_biased = subtract(&take(&biased, &i, 0)?, &logsumexp(&biased, 0, false)?)?;
    let lp_raw = subtract(&take(x, &i, 0)?, &logsumexp(x, 0, false)?)?;
    eval(&[&i, &lp_biased, &lp_raw])?;
    Ok((
        i.to_vec::<u32>()?[0],
        lp_biased.to_vec::<f32>()?[0],
        lp_raw.to_vec::<f32>()?[0],
    ))
}

/// sha256 of u32s' little-endian bytes.
fn digest_u32(v: &[u32]) -> [u8; 32] {
    let mut h = Sha256::new();
    for x in v {
        h.update(x.to_le_bytes());
    }
    h.finalize().into()
}

/// What the ranks compare of a set of generations: per generation its tokens, logprob bits (both) and cycles.
pub fn generations_digest<'a>(gens: impl IntoIterator<Item = &'a Generation>) -> [u8; 32] {
    let mut h = Sha256::new();
    for g in gens {
        h.update((g.tokens.len() as u64).to_le_bytes());
        for t in &g.tokens {
            h.update(t.to_le_bytes());
        }
        for l in g.biased.iter().chain(&g.raw) {
            h.update(l.to_bits().to_le_bytes());
        }
        h.update((g.cycles.len() as u64).to_le_bytes());
        for &(r, m) in &g.cycles {
            h.update((r as u64).to_le_bytes());
            h.update((m as u64).to_le_bytes());
        }
    }
    h.finalize().into()
}

/// Both ranks have `ids` (the prompt about to run): the prompt check, and the line-up before a generation.
fn same_prompt(comm: &dyn Collective, what: &str, ids: &[u32]) -> Result<()> {
    ensure!(
        same_on_ranks(comm, digest_u32(ids))?,
        "{what}: the ranks built different prompts"
    );
    Ok(())
}

/// What a bench launch runs, built before the model loads.
struct Plan {
    tokens: usize,
    configs: Vec<Mode>,
    /// (index, rep, config index, prompt).
    timed: Vec<(usize, i64, usize, Vec<u32>)>,
    identity: Vec<(String, Vec<u32>)>,
    regression_prompts: bool,
    /// The config of the identity and regression prompts.
    identity_config: Mode,
    workload: Vec<WorkloadPrompt>,
    workload_configs: Vec<Mode>,
    workload_tokens: usize,
    /// The workload decodes' sampling (greedy unless `--temperature`).
    workload_params: SamplingParams,
    nll: Vec<WorkloadPrompt>,
    nll_tokens: usize,
    nll_batch: Option<usize>,
    nll_verify_rows: Vec<usize>,
    /// `--nll-prefill-path` and `--nll-prefill-max-rows`.
    nll_prefill_path: Option<(Variant, usize)>,
    /// `--nll-prefill-batch` and `--nll-prefill-batch-cut`.
    nll_prefill_batch: Option<(usize, Vec<usize>)>,
    route_trace: bool,
}

impl Plan {
    /// The configs that run: the timed runs', the identity and regression prompts' and the workload's.
    fn modes(&self) -> Vec<Mode> {
        let mut v = Vec::new();
        if !self.timed.is_empty() {
            v.extend(&self.configs);
        }
        if !self.identity.is_empty() || self.regression_prompts {
            v.push(self.identity_config);
        }
        if !self.workload.is_empty() {
            v.extend(&self.workload_configs);
        }
        v
    }
}

/// The workload's sampling parameters from `--temperature`, `--top-p` and `--seed`; Err for invalid ones or
/// sampling without `--prompts-jsonl` (only the workload samples).
fn workload_params(a: &Args) -> Result<SamplingParams> {
    let p = decode_params(a.temperature, a.top_p, a.seed);
    sampling::validate(&p).map_err(anyhow::Error::msg)?;
    ensure!(
        p.temperature == 0.0 || a.prompts_jsonl.is_some(),
        "--temperature {} samples the workload only: give --prompts-jsonl",
        p.temperature
    );
    Ok(p)
}

pub fn run(a: Args) -> Result<()> {
    ensure!(!a.configs.is_empty(), "no --configs");
    ensure!(
        a.nll_batch.is_none() || a.nll_jsonl.is_some(),
        "--nll-batch requires --nll-jsonl"
    );
    ensure!(
        a.nll_verify_rows.is_empty() || a.nll_batch.is_some(),
        "--nll-verify-rows requires --nll-batch"
    );
    ensure!(
        a.nll_prefill_path.is_none() || (a.nll_jsonl.is_some() && a.nll_batch.is_none()),
        "--nll-prefill-path requires --nll-jsonl, without --nll-batch"
    );
    ensure!(
        a.nll_prefill_batch.is_none()
            || (a.nll_jsonl.is_some() && a.nll_batch.is_none() && a.nll_prefill_path.is_none()),
        "--nll-prefill-batch requires --nll-jsonl, without --nll-batch or --nll-prefill-path"
    );
    ensure!(
        a.nll_prefill_batch_cut.is_empty() || a.nll_prefill_batch.is_some(),
        "--nll-prefill-batch-cut requires --nll-prefill-batch"
    );
    if let Some(k) = a.nll_prefill_batch {
        ensure!(
            (2..=leo_model::MAX_BATCH).contains(&k),
            "--nll-prefill-batch must be 2..={}",
            leo_model::MAX_BATCH
        );
    }
    if a.reps > 0 {
        ensure!(
            a.tokens > DROP + 1,
            "--tokens {} leaves no gaps after dropping {DROP}",
            a.tokens
        );
    }
    leo_model::set_mem_trace(a.mem_trace);
    let workload_params = workload_params(&a)?;
    ensure!(
        !a.route_trace || a.prompts_jsonl.is_some(),
        "--route-trace traces the workload only: give --prompts-jsonl"
    );
    let env = RankEnv::from_env()?;
    let dir = env
        .run_dir
        .clone()
        .context("LEO_RUN_DIR is not set (run under leoctl run)")?;
    let chat = DeepseekV41Chat::from_file(
        &env.model_dir.join("tokenizer.json"),
        leo_model::Config::from_dir(&env.model_dir)?.eos_token_id,
    )?;
    let timed = plan(a.warmup, a.reps, a.configs.len())
        .into_iter()
        .map(|(index, rep, c)| {
            Ok((
                index,
                rep,
                c,
                prompts::timed_prompt(&chat, a.prompt_tokens, index)?,
            ))
        })
        .collect::<Result<_>>()?;
    let identity = if a.identity {
        prompts::identity_prompts(&chat)?
    } else {
        Vec::new()
    };
    let workload = match &a.prompts_jsonl {
        Some(p) => {
            ensure!(a.prompts_tokens >= 1, "--prompts-tokens 0");
            let text =
                std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
            let w = workload(&text, &a.prompts_sets, a.prompts_limit)
                .with_context(|| format!("parsing {}", p.display()))?;
            ensure!(!w.is_empty(), "{}: no prompts selected", p.display());
            w
        }
        None => Vec::new(),
    };
    let nll = match &a.nll_jsonl {
        Some(p) => {
            ensure!(a.nll_tokens >= 1, "--nll-tokens 0");
            if let Some(b) = a.nll_batch {
                ensure!(
                    (1..=leo_model::MAX_BATCH).contains(&b),
                    "--nll-batch must be 1..={}",
                    leo_model::MAX_BATCH
                );
            }
            ensure!(
                a.nll_verify_rows.iter().all(|&r| (2..=32).contains(&r)),
                "--nll-verify-rows {:?}: each 2..=32",
                a.nll_verify_rows
            );
            let text =
                std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
            let w = self::workload(&text, &a.nll_sets, a.nll_limit)
                .with_context(|| format!("parsing {}", p.display()))?;
            ensure!(!w.is_empty(), "{}: no NLL items selected", p.display());
            ensure!(
                a.nll_prefill_path.is_none() || w.iter().all(|p| p.continuation.is_none()),
                "--nll-prefill-path generates both continuations; its JSONL items must omit continuation"
            );
            ensure!(
                a.nll_prefill_batch.is_none() || w.iter().all(|p| p.continuation.is_none()),
                "--nll-prefill-batch generates both continuations; its JSONL items must omit continuation"
            );
            w
        }
        None => Vec::new(),
    };
    let workload_configs = if a.prompts_configs.is_empty() {
        a.configs.clone()
    } else {
        a.prompts_configs.clone()
    };
    let plan = Plan {
        tokens: a.tokens,
        configs: a.configs,
        timed,
        identity,
        regression_prompts: a.regression_prompts,
        identity_config: a.identity_config,
        workload,
        workload_configs,
        workload_tokens: a.prompts_tokens,
        workload_params,
        nll,
        nll_tokens: a.nll_tokens,
        nll_batch: a.nll_batch,
        nll_verify_rows: a.nll_verify_rows,
        nll_prefill_path: a.nll_prefill_path.map(|p| (p, a.nll_prefill_max_rows)),
        nll_prefill_batch: a
            .nll_prefill_batch
            .map(|k| (k, a.nll_prefill_batch_cut.clone())),
        route_trace: a.route_trace,
    };
    // The draft (about 8 GB per rank) only when a DSpark config runs.
    // (A generated NLL continuation is checked against a d1 decode, but in the batch and prefill-path modes.)
    let dspark = plan.modes().iter().any(|m| m.is_dspark())
        || (plan.nll_batch.is_none()
            && plan.nll_prefill_path.is_none()
            && plan.nll_prefill_batch.is_none()
            && plan.nll.iter().any(|p| p.continuation.is_none()));
    on_mlx_thread(move || {
        let rank = Rank::open(env, Drafts { dspark })?;
        let r = bench(&rank, &dir, &plan);
        if let Err(e) = &r
            && let Err(abort) = rank.tp.abort(&format!("{e:#}"))
        {
            tracing::error!("tp abort: {abort:#}");
        }
        r
    })
}

/// The identity-format record of `prompts` decoded in `mode` (`--identity`, `--regression-prompts`; module doc), and what the
/// ranks compare of it: tokens, both logprobs' bits and the DSpark cycles.
fn identity_run(
    rank: &Rank,
    mode: Mode,
    prompts: &[(String, Vec<u32>)],
) -> Result<(Identity, [u8; 32])> {
    let comm: &dyn Collective = &rank.tp;
    let greedy = decode_params(0.0, 1.0, 0);
    let mut model = rank.decode_model(mode, &[])?;
    let mut entries = Vec::new();
    let mut gens = Vec::new();
    for (name, ids) in prompts {
        same_prompt(comm, name, ids)?;
        let g = match mode {
            Mode::Plain => generate(&mut model, ids, IDENTITY_TOKENS, true)?,
            Mode::DSpark(_) => generate_dspark(&mut model, ids, IDENTITY_TOKENS, true, &greedy)?,
        };
        // DSpark decodes as served, unbiased: the reference `logprob_hex` is then the raw logprob.
        let lp = if mode.is_dspark() { &g.raw } else { &g.biased };
        let p50 = stats(&token_gaps_ms(&g.stamps)).ok().map(|s| s.p50);
        let mut e = IdentityPrompt::new(name.clone(), ids.len(), g.tokens.clone(), lp, &g.raw, p50);
        e.dspark = g.dspark.clone();
        entries.push(e);
        gens.push(g);
    }
    let rec = Identity {
        config: mode.name(),
        rank: rank.rank(),
        prefill_step: PREFILL_STEP,
        prompts: entries,
    };
    let mut h = Sha256::new();
    h.update(rec.digest());
    h.update(generations_digest(&gens));
    Ok((rec, h.finalize().into()))
}

/// The timed runs, the identity and regression prompts, then the workload prompts, on the MLX thread; outputs in `dir`.
fn bench(rank: &Rank, dir: &Path, plan: &Plan) -> Result<()> {
    let r = rank.rank();
    let comm: &dyn Collective = &rank.tp;
    let greedy = decode_params(0.0, 1.0, 0);
    rank.line_up()?;
    let eos = rank.model.cfg.eos_token_id;
    // Every DSpark config needs the draft: fail before any run.
    for m in plan.modes() {
        rank.decode_model(m, &[])?;
    }
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let mut mismatch = Vec::new();

    let mut records: Vec<(RunRecord, Generation)> = Vec::new();
    if !plan.timed.is_empty() {
        let path = dir.join("runs.jsonl");
        let mut runs = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("opening {}", path.display()))?;
        for (index, rep, c, prompt) in &plan.timed {
            let mode = plan.configs[*c];
            same_prompt(comm, &format!("run {index}"), prompt)?;
            let mut model = rank.decode_model(mode, &[(eos, EOS_BIAS)])?;
            let g = match mode {
                Mode::Plain => generate(&mut model, prompt, plan.tokens, false)?,
                Mode::DSpark(_) => {
                    generate_dspark(&mut model, prompt, plan.tokens, false, &greedy)?
                }
            };
            let rec = RunRecord::new(*index, mode, *rep, r, prompt.len(), &g)?;
            writeln!(runs, "{}", serde_json::to_string(&rec)?)?;
            runs.flush()?;
            let s = &rec.stats;
            leo_obs::data_line(
                json!({"event": "run", "index": index, "config": rec.config, "rep": rep, "rank": r,
                   "ttft_ms": round3(rec.ttft_ms), "n": s.n, "p50": round3(s.p50), "p90": round3(s.p90),
                   "p99": round3(s.p99), "max": round3(s.max), "mean": round3(s.mean),
                   "tok_s": round3(s.tok_s),
                   "tokens_per_step": rec.dspark.as_ref().map(|d| d.tokens_per_step)}),
            );
            records.push((rec, g));
        }
        if !same_on_ranks(comm, generations_digest(records.iter().map(|x| &x.1)))? {
            mismatch.push("timed-run tokens or cycles");
        }
    }

    if !plan.identity.is_empty() {
        let (rec, digest) = identity_run(rank, plan.identity_config, &plan.identity)?;
        let path = rec.write(dir, "identity")?;
        let same = same_on_ranks(comm, digest)?;
        if !same {
            mismatch.push("identity tokens, logprobs or cycles");
        }
        let first: Vec<&[u32]> = rec
            .prompts
            .iter()
            .map(|p| &p.tokens[..p.tokens.len().min(3)])
            .collect();
        leo_obs::data_line(
            json!({"event": "identity", "config": rec.config, "rank": r, "path": path,
               "same_on_ranks": same, "first": first}),
        );
    }

    if plan.regression_prompts {
        let prompts = regression::prompts()?;
        let (rec, digest) = identity_run(rank, plan.identity_config, &prompts)?;
        let path = rec.write(dir, "regression-prompts")?;
        let same = same_on_ranks(comm, digest)?;
        if !same {
            mismatch.push("regression prompt tokens, logprobs or cycles");
        }
        leo_obs::data_line(
            json!({"event": "regression-prompts", "config": rec.config, "rank": r, "path": path,
               "same_on_ranks": same}),
        );
    }

    let mut prompt_records: Vec<(PromptRecord, Generation)> = Vec::new();
    if !plan.workload.is_empty() {
        let path = dir.join("prompts.jsonl");
        let mut pf = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("opening {}", path.display()))?;
        let mut rf = if plan.route_trace {
            let rpath = dir.join("routes.jsonl");
            Some(
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&rpath)
                    .with_context(|| format!("opening {}", rpath.display()))?,
            )
        } else {
            None
        };
        let mut route_hasher = Sha256::new();
        let n_layers = rank.model.cfg.n_layers();
        let topk = rank.model.cfg.text_config.num_experts_per_tok;
        let n_experts = rank.model.cfg.text_config.n_routed_experts;
        for p in &plan.workload {
            for &mode in &plan.workload_configs {
                same_prompt(comm, &format!("prompt {} {}", p.set, p.id), &p.ids)?;
                let mut model = rank.decode_model(mode, &[])?;
                let (n, params) = (plan.workload_tokens, &plan.workload_params);
                let guard = plan.route_trace.then(RouteTraceGuard::on);
                let g = match mode {
                    Mode::Plain if params.temperature > 0.0 => {
                        generate_sampled(&mut model, &p.ids, n, params)?
                    }
                    Mode::Plain => generate_until_eos(&mut model, &p.ids, n)?,
                    Mode::DSpark(_) => generate_dspark(&mut model, &p.ids, n, true, params)?,
                };
                if let Some(guard) = guard {
                    let recs = guard.finish();
                    let (steps, bytes) = pack_routes(
                        recs,
                        n_layers,
                        topk,
                        n_experts,
                        mode,
                        g.tokens.len(),
                        &g.cycles,
                    )?;
                    let rrec = RouteRecord {
                        id: p.id.clone(),
                        set: p.set.clone(),
                        config: mode.name(),
                        rank: r,
                        kind: if mode.is_dspark() {
                            "verify".into()
                        } else {
                            "decode".into()
                        },
                        n_layers,
                        topk,
                        steps,
                        ids_b64: b64_encode(&bytes),
                    };
                    hash_routes(&mut route_hasher, &rrec, &bytes);
                    if let Some(rf) = rf.as_mut() {
                        writeln!(rf, "{}", serde_json::to_string(&rrec)?)?;
                        rf.flush()?;
                    }
                }
                let rec = PromptRecord::new(p, mode, r, eos, &g, params)?;
                writeln!(pf, "{}", serde_json::to_string(&rec)?)?;
                pf.flush()?;
                leo_obs::data_line(
                    json!({"event": "prompt", "id": rec.id, "set": rec.set, "config": rec.config, "rank": r,
                       "tokens": rec.tokens.len(), "eos": rec.eos, "decode_ms": rec.decode_ms,
                       "tokens_per_step": rec.dspark.as_ref().map(|d| d.tokens_per_step)}),
                );
                prompt_records.push((rec, g));
            }
        }
        if !same_on_ranks(
            comm,
            generations_digest(prompt_records.iter().map(|x| &x.1)),
        )? {
            mismatch.push("workload tokens, logprobs or cycles");
        }
        if plan.route_trace && !same_on_ranks(comm, route_hasher.finalize().into())? {
            mismatch.push("workload routes");
        }
    }

    let mut nll_records = Vec::new();
    let mut path_records = Vec::new();
    let mut batch_records: Vec<nll::BatchPathRecord> = Vec::new();
    let mut batch_stats = Value::Null;
    if !plan.nll.is_empty() {
        let path = dir.join("nll.jsonl");
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("opening {}", path.display()))?;
        if let Some(batch) = plan.nll_batch {
            let mut inputs = Sha256::new();
            for p in &plan.nll {
                inputs.update(serde_json::to_vec(&json!([
                    p.id,
                    p.set,
                    p.ids,
                    p.continuation
                ]))?);
            }
            ensure!(
                same_on_ranks(comm, inputs.finalize().into())?,
                "NLL inputs differ on ranks"
            );
            for group in plan.nll.chunks(batch) {
                for p in group {
                    same_prompt(comm, &format!("nll {} {}", p.set, p.id), &p.ids)?;
                }
                if !plan.nll_verify_rows.is_empty() {
                    let recs = nll::batch_verify_items(
                        rank,
                        group,
                        plan.nll_tokens,
                        &plan.nll_verify_rows,
                    )?;
                    for rec in recs {
                        let mut record = serde_json::to_value(&rec)?;
                        record["batch"] = json!(group.len());
                        writeln!(f, "{}", serde_json::to_string(&record)?)?;
                        f.flush()?;
                        leo_obs::data_line(json!({"event": "nll-verify-batch", "id": rec.id,
                            "set": rec.set, "rank": r, "rows": rec.rows, "tokens": rec.tokens,
                            "nll_alone": rec.nll_plain, "nll_batched": rec.nll_rows}));
                        nll_records.push(rec);
                    }
                    continue;
                }
                for (rec, rel_l2) in nll::batch_items(rank, group, plan.nll_tokens)? {
                    let mut record = serde_json::to_value(&rec)?;
                    record["logits_rel_l2"] = json!(rel_l2);
                    writeln!(f, "{}", serde_json::to_string(&record)?)?;
                    f.flush()?;
                    leo_obs::data_line(json!({"event": "nll-batch", "id": rec.id, "set": rec.set,
                        "rank": r, "tokens": rec.tokens, "logits_rel_l2": rel_l2}));
                    nll_records.push(rec);
                }
            }
        } else if let Some((k, cuts)) = &plan.nll_prefill_batch {
            let g = nll::batch_groups(&plan.nll, *k, cuts);
            batch_stats = json!({"groups": g.groups.len(), "duplicates": g.duplicates,
                "unused": g.unused});
            for group in &g.groups {
                for p in group {
                    same_prompt(comm, &format!("nll {} {}", p.set, p.id), &p.ids)?;
                }
                for rec in nll::batch_path_items(rank, group, plan.nll_tokens)? {
                    writeln!(f, "{}", serde_json::to_string(&rec)?)?;
                    f.flush()?;
                    leo_obs::data_line(json!({"event": "nll-prefill-batch", "id": rec.rec.id,
                        "set": rec.rec.set, "rank": r, "members": rec.members,
                        "part_rows": rec.part_rows, "total_rows": rec.total_rows,
                        "path": rec.rec.path, "own_path": rec.rec.own_path,
                        "control": rec.rec.control, "cache_equal": rec.rec.cmp.cache_equal,
                        "logits_rel_l2": rec.rec.cmp.logits_rel_l2,
                        "top1_equal": rec.rec.cmp.top1_equal,
                        "taps_equal": rec.taps_equal, "taps_rel_l2": rec.taps_rel_l2}));
                    batch_records.push(rec);
                }
            }
            if !same_on_ranks(comm, nll::batch_path_digest(&batch_records)?)? {
                mismatch.push("NLL prefill-batch caches, taps, tokens or logprobs");
            }
        } else if let Some((forced, max_rows)) = plan.nll_prefill_path {
            for p in &plan.nll {
                same_prompt(comm, &format!("nll {} {}", p.set, p.id), &p.ids)?;
                let rec = nll::path_item(rank, p, plan.nll_tokens, forced, max_rows)?;
                writeln!(f, "{}", serde_json::to_string(&rec)?)?;
                f.flush()?;
                leo_obs::data_line(
                    json!({"event": "nll-prefill-path", "id": rec.id, "set": rec.set,
                    "rank": r, "path": rec.path, "own_path": rec.own_path, "control": rec.control,
                    "tokens_by_direction": rec.cmp.continuation_lengths(),
                    "cache_equal": rec.cmp.cache_equal, "logits_rel_l2": rec.cmp.logits_rel_l2,
                    "top1_equal": rec.cmp.top1_equal}),
                );
                path_records.push(rec);
            }
            if !same_on_ranks(comm, nll::path_digest(&path_records)?)? {
                mismatch.push("NLL prefill-path caches, tokens or logprobs");
            }
        } else {
            for p in &plan.nll {
                same_prompt(comm, &format!("nll {} {}", p.set, p.id), &p.ids)?;
                let rec = nll::item(rank, p, plan.nll_tokens)?;
                writeln!(f, "{}", serde_json::to_string(&rec)?)?;
                f.flush()?;
                leo_obs::data_line(
                    json!({"event": "nll", "id": rec.id, "set": rec.set, "rank": r,
                    "tokens": rec.tokens, "nll_plain": rec.nll_plain, "nll_rows": rec.nll_rows,
                    "d1_identical": rec.d1_identical}),
                );
                nll_records.push(rec);
            }
        }
        if !same_on_ranks(comm, nll::digest(&nll_records))? {
            mismatch.push("NLL tokens or logprobs");
        }
    }
    let same = mismatch.is_empty();
    for &mode in &plan.configs {
        let name = mode.name();
        let timed: Vec<&RunRecord> = records
            .iter()
            .map(|x| &x.0)
            .filter(|x| !x.warmup && x.config == name)
            .collect();
        if timed.is_empty() {
            continue;
        }
        let p50: Vec<f64> = timed.iter().map(|x| x.stats.p50).collect();
        let tok_s: Vec<f64> = timed.iter().map(|x| x.stats.tok_s).collect();
        let gens: Vec<&Generation> = records
            .iter()
            .filter(|x| !x.0.warmup && x.0.config == name)
            .map(|x| &x.1)
            .collect();
        leo_obs::data_line(json!({"event": "bench", "config": name, "rank": r,
               "timed": {"runs": timed.len(), "prompt_tokens": timed[0].prompt_tokens,
                         "p50_ms": round3(median(&p50)), "tok_s": round3(median(&tok_s)),
                         "dspark": cycle_summary(&gens)},
               "same_on_ranks": same}));
    }
    for &mode in &plan.workload_configs {
        let name = mode.name();
        let mut by_set: BTreeMap<&str, Vec<&(PromptRecord, Generation)>> = BTreeMap::new();
        for x in prompt_records.iter().filter(|x| x.0.config == name) {
            by_set.entry(x.0.set.as_str()).or_default().push(x);
        }
        let sets: BTreeMap<&str, Value> = by_set
            .iter()
            .map(|(s, v)| (*s, workload_summary(v)))
            .collect();
        leo_obs::data_line(
            json!({"event": "prompts", "config": name, "rank": r, "sets": sets,
                   "sampling": SamplingRecord::of(&plan.workload_params), "same_on_ranks": same}),
        );
    }
    if !nll_records.is_empty() {
        let mut summary = json!({"event": "nll-summary", "rank": r, "rows": nll::ITEM_ROWS,
            "batch": plan.nll_batch, "sets": nll::summary(&nll_records)?, "same_on_ranks": same});
        if !plan.nll_verify_rows.is_empty() {
            // The verify-batch mode: ΔNLL = batched verify − the text alone; `rows` does not apply.
            summary["verify_rows"] = json!(plan.nll_verify_rows);
            summary["rows"] = Value::Null;
        }
        leo_obs::data_line(summary);
    }
    if let Some((path, max_rows)) = plan.nll_prefill_path {
        leo_obs::data_line(json!({"event": "nll-prefill-path-summary", "rank": r,
            "path": path.name(), "max_rows": max_rows, "gate_nats": nll::PATH_GATE_NATS,
            "sets": nll::path_summary(&path_records)?, "same_on_ranks": same}));
    }
    if let Some((k, cuts)) = &plan.nll_prefill_batch {
        leo_obs::data_line(json!({"event": "nll-prefill-batch-summary", "rank": r,
            "batch": k, "cuts": cuts, "grouping": batch_stats, "gate_nats": nll::PATH_GATE_NATS,
            "sets": nll::batch_path_summary(&batch_records)?, "same_on_ranks": same}));
    }
    if !same {
        bail!("rank 0 and rank 1 differ: {}", mismatch.join(", "));
    }
    ensure!(
        path_records
            .iter()
            .all(|r| !r.control || r.cmp.byte_equal()),
        "NLL prefill-path controls must be byte-equal"
    );
    ensure!(
        nll::batch_controls_equal(&batch_records),
        "NLL prefill-batch controls must be byte-equal"
    );
    Ok(())
}

/// The cycles of some DSpark generations, pooled: count, mean R, tokens per cycle, per-draft acceptance and the
/// cycle ms percentiles (the reference summary fields); the share of cycles verified at depth 1 and the cycle ms by
/// depth and R ([`ms_by_depth_r`]); None for plain ones.
fn cycle_summary(gens: &[&Generation]) -> Option<Value> {
    let recs: Vec<&DsparkRecord> = gens.iter().filter_map(|g| g.dspark.as_ref()).collect();
    if recs.is_empty() {
        return None;
    }
    let steps: Vec<&(usize, usize, Option<f64>)> = recs.iter().flat_map(|d| &d.steps).collect();
    let n = steps.len() as f64;
    let depth = steps.iter().map(|s| s.0 - 1).max().unwrap_or(0);
    let accept: Vec<Option<f64>> = (1..=depth)
        .map(|j| {
            let reached = steps.iter().filter(|s| s.0 > j && s.1 + 1 >= j).count();
            let took = steps.iter().filter(|s| s.1 >= j).count();
            (reached > 0).then(|| round4(took as f64 / reached as f64))
        })
        .collect();
    let ms: Vec<f64> = steps.iter().filter_map(|s| s.2).collect();
    Some(json!({
        "steps": steps.len(),
        "R": round4(steps.iter().map(|s| s.0 as f64).sum::<f64>() / n),
        "tok_per_step": round4(steps.iter().map(|s| (s.1 + 1) as f64).sum::<f64>() / n),
        "accept": accept,
        "ms": stats(&ms).ok().map(|s| json!({"p50": round3(s.p50), "p90": round3(s.p90), "mean": round3(s.mean)})),
        "depth1": round4(recs.iter().flat_map(|d| &d.depths).filter(|&&k| k == 1).count() as f64 / n),
        "ms_by": ms_by_depth_r(&recs),
    }))
}

/// The cycle ms of `recs` by the depth verified and R, keyed `d<depth>R<R>` (`R<R>` for a record without depths):
/// count, p50 and mean of the cycles with a time (all but each decode's first).
fn ms_by_depth_r(recs: &[&DsparkRecord]) -> BTreeMap<String, Value> {
    let mut by: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for d in recs {
        for (i, &(r, _, ms)) in d.steps.iter().enumerate() {
            let key = match d.depths.get(i) {
                Some(k) => format!("d{k}R{r}"),
                None => format!("R{r}"),
            };
            by.entry(key).or_default().extend(ms);
        }
    }
    by.into_iter()
        .map(|(k, v)| {
            let s = stats(&v).ok();
            let p50 = s.as_ref().map(|s| round3(s.p50));
            let mean = s.as_ref().map(|s| round3(s.mean));
            (k, json!({"n": v.len(), "p50": p50, "mean": mean}))
        })
        .collect()
}

/// One set's workload records of one config: prompts, tokens, tok/s = tokens / decode time (pooled over the
/// prompts' decode_ms), and the pooled cycles.
fn workload_summary(v: &[&(PromptRecord, Generation)]) -> Value {
    let tokens: usize = v.iter().map(|x| x.0.tokens.len()).sum();
    let ms: f64 = v.iter().map(|x| x.0.decode_ms).sum();
    let gens: Vec<&Generation> = v.iter().map(|x| &x.1).collect();
    json!({
        "prompts": v.len(),
        "tokens": tokens,
        "tok_s": (ms > 0.0).then(|| round3(tokens as f64 / ms * 1e3)),
        "dspark": cycle_summary(&gens),
    })
}

fn round3(v: f64) -> f64 {
    (v * 1e3).round() / 1e3
}

/// One step in a [`RouteRecord`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RouteStep {
    pub rows: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accepted: Option<usize>,
}

/// One line of `$LEO_RUN_DIR/routes.jsonl`: a workload generation's routed expert indices across all steps and layers.
#[derive(Clone, Debug, Serialize)]
pub struct RouteRecord {
    pub id: Value,
    pub set: String,
    pub config: String,
    pub rank: usize,
    /// `"decode"` for plain decode, `"verify"` for DSpark.
    pub kind: String,
    pub n_layers: usize,
    pub topk: usize,
    pub steps: Vec<RouteStep>,
    /// Standard base64 of little-endian u16 `[sum(step.rows), n_layers, topk]`.
    pub ids_b64: String,
}

/// Enables route tracing for one generation and guarantees cleanup on early return.
struct RouteTraceGuard {
    active: bool,
}

impl RouteTraceGuard {
    fn on() -> Self {
        let _ = leo_model::take_routes();
        leo_model::set_route_trace(true);
        Self { active: true }
    }

    fn finish(mut self) -> Vec<leo_model::RouteRec> {
        leo_model::set_route_trace(false);
        self.active = false;
        leo_model::take_routes()
    }
}

impl Drop for RouteTraceGuard {
    fn drop(&mut self) {
        if self.active {
            leo_model::set_route_trace(false);
            let _ = leo_model::take_routes();
        }
    }
}

fn b64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Evaluates drained route records once and packs them into little-endian u16 `[total_rows, n_layers, topk]`.
fn pack_routes(
    mut recs: Vec<leo_model::RouteRec>,
    n_layers: usize,
    topk: usize,
    n_experts: usize,
    mode: Mode,
    emitted_tokens: usize,
    cycles: &[(usize, usize)],
) -> Result<(Vec<RouteStep>, Vec<u8>)> {
    ensure!(
        n_layers > 0 && topk > 0,
        "invalid route dims ({n_layers}, {topk})"
    );
    ensure!(
        recs.len().is_multiple_of(n_layers),
        "route trace: {} records not a multiple of {n_layers} layers",
        recs.len()
    );
    let mut n_steps = recs.len() / n_layers;
    // Plain lookahead queues one extra decode step before checking EOS; drop that un-emitted tail step.
    if !mode.is_dspark() && n_steps > emitted_tokens {
        n_steps = emitted_tokens;
        recs.truncate(n_steps * n_layers);
    }

    let mut step_rows = Vec::with_capacity(n_steps);
    let mut step_arrays = Vec::with_capacity(n_steps);
    for (s, chunk) in recs.chunks(n_layers).enumerate() {
        let rows = chunk[0].rows;
        ensure!(rows >= 1, "route trace step {s}: rows == 0");
        let mut refs = Vec::with_capacity(n_layers);
        for (l, rec) in chunk.iter().enumerate() {
            ensure!(
                rec.layer == l,
                "route trace step {s}: expected layer {l}, got {}",
                rec.layer
            );
            ensure!(
                rec.rows == rows,
                "route trace step {s} layer {l}: rows {} != {rows}",
                rec.rows
            );
            refs.push(&rec.idx);
        }
        step_rows.push(rows);
        step_arrays.push(concatenate(&refs, 0)?);
    }

    let eval_refs: Vec<&Array> = step_arrays.iter().collect();
    if !eval_refs.is_empty() {
        eval(&eval_refs)?;
    }

    let total_rows: usize = step_rows.iter().sum();
    let mut bytes = Vec::with_capacity(total_rows * n_layers * topk * 2);
    for (s, (arr, &rows)) in step_arrays.iter().zip(&step_rows).enumerate() {
        let vals = arr.to_vec::<i32>()?;
        let want = n_layers * rows * topk;
        ensure!(
            vals.len() == want,
            "route trace step {s}: got {} values, want {want}",
            vals.len()
        );
        for r in 0..rows {
            for l in 0..n_layers {
                let off = (l * rows + r) * topk;
                for &id in &vals[off..off + topk] {
                    ensure!(
                        id >= 0 && (id as usize) < n_experts,
                        "route trace step {s} layer {l} row {r}: expert {id} outside 0..{n_experts}"
                    );
                    let u = u16::try_from(id).context("expert id exceeds u16")?;
                    bytes.extend_from_slice(&u.to_le_bytes());
                }
            }
        }
    }

    let mut cyc = cycles.iter();
    let mut steps = Vec::with_capacity(n_steps);
    for &rows in &step_rows {
        let accepted = if mode.is_dspark() && rows >= 2 {
            let &(cr, ca) = cyc
                .next()
                .context("more verify route steps than DSpark cycles")?;
            ensure!(
                cr == rows,
                "verify route step rows {rows} != cycle rows {cr}"
            );
            Some(ca)
        } else {
            None
        };
        steps.push(RouteStep { rows, accepted });
    }
    ensure!(
        !mode.is_dspark() || cyc.next().is_none(),
        "fewer verify route steps than DSpark cycles"
    );

    Ok((steps, bytes))
}

fn hash_routes(h: &mut Sha256, rec: &RouteRecord, bytes: &[u8]) {
    let id = rec.id.to_string();
    for s in [id.as_str(), &rec.set, &rec.config, &rec.kind] {
        h.update((s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    }
    h.update((rec.n_layers as u64).to_le_bytes());
    h.update((rec.topk as u64).to_le_bytes());
    h.update((rec.steps.len() as u64).to_le_bytes());
    for st in &rec.steps {
        h.update((st.rows as u64).to_le_bytes());
        match st.accepted {
            Some(a) => {
                h.update([1u8]);
                h.update((a as u64).to_le_bytes());
            }
            None => h.update([0u8]),
        }
    }
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[derive(clap::Parser)]
    struct Cli {
        #[command(flatten)]
        a: Args,
    }

    #[test]
    fn nll_batch_flag_parses() {
        use clap::Parser;
        assert_eq!(
            Cli::try_parse_from(["bench", "--nll-jsonl", "texts.jsonl", "--nll-batch", "6"])
                .unwrap()
                .a
                .nll_batch,
            Some(6)
        );
        assert_eq!(Cli::try_parse_from(["bench"]).unwrap().a.nll_batch, None);
        assert!(
            Cli::try_parse_from(["bench"])
                .unwrap()
                .a
                .nll_verify_rows
                .is_empty()
        );
        let c = Cli::try_parse_from([
            "bench",
            "--nll-jsonl",
            "texts.jsonl",
            "--nll-batch",
            "6",
            "--nll-verify-rows",
            "6,5,5,4,3,2",
        ])
        .unwrap();
        assert_eq!(c.a.nll_verify_rows, [6, 5, 5, 4, 3, 2]);
    }

    #[test]
    fn nll_prefill_batch_parses() {
        use clap::Parser;
        let c = Cli::try_parse_from([
            "bench",
            "--nll-jsonl",
            "texts.jsonl",
            "--nll-prefill-batch",
            "3",
            "--nll-prefill-batch-cut",
            "8,20,0",
        ])
        .unwrap();
        assert_eq!(
            (c.a.nll_prefill_batch, c.a.nll_prefill_batch_cut),
            (Some(3), vec![8, 20, 0])
        );
        let c = Cli::try_parse_from(["bench"]).unwrap();
        assert_eq!(c.a.nll_prefill_batch, None);
        assert!(c.a.nll_prefill_batch_cut.is_empty());
        assert!(Cli::try_parse_from(["bench", "--nll-prefill-batch", "x"]).is_err());
    }

    #[test]
    fn nll_prefill_path_parses() {
        use clap::Parser;
        let c = Cli::try_parse_from(["bench"]).unwrap();
        assert_eq!(
            (c.a.nll_prefill_path, c.a.nll_prefill_max_rows),
            (None, 170)
        );
        let c = Cli::try_parse_from([
            "bench",
            "--nll-jsonl",
            "texts.jsonl",
            "--nll-prefill-path",
            "native",
            "--nll-prefill-max-rows",
            "100",
        ])
        .unwrap();
        assert_eq!(
            (c.a.nll_prefill_path, c.a.nll_prefill_max_rows),
            (Some(Variant::Native), 100)
        );
        for bad in ["skip", "fast"] {
            assert!(Cli::try_parse_from(["bench", "--nll-prefill-path", bad]).is_err());
        }
    }
    #[test]
    fn regression_prompts_flag_parses() {
        use clap::Parser;
        let c = Cli::try_parse_from(["bench", "--identity", "--regression-prompts"]).unwrap();
        assert!(c.a.identity && c.a.regression_prompts);
        assert!(!Cli::try_parse_from(["bench"]).unwrap().a.regression_prompts);
    }

    #[test]
    fn identity_config_parses() {
        use clap::Parser;
        let parse = |args: &[&str]| Cli::try_parse_from(args).map(|c| c.a.identity_config);
        assert_eq!(parse(&["bench"]).unwrap(), Mode::Plain);
        assert_eq!(
            parse(&["bench", "--identity", "--identity-config", "d5"]).unwrap(),
            Mode::DSpark(5)
        );
        assert_eq!(
            parse(&["bench", "--identity-config", "d1"]).unwrap(),
            Mode::DSpark(1)
        );
        assert_eq!(
            parse(&["bench", "--identity-config", "plain"]).unwrap(),
            Mode::Plain
        );
        for bad in ["d0", "x", "leo@d5"] {
            assert!(
                parse(&["bench", "--identity-config", bad]).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn stats_match_numpy() {
        // np.percentile([1, 2, 3, 4], (50, 90, 99)) = 2.5, 3.7, 3.97; mean 2.5.
        let s = stats(&[4.0, 1.0, 3.0, 2.0]).unwrap();
        assert_eq!(s.n, 4);
        assert!((s.p50 - 2.5).abs() < 1e-12);
        assert!((s.p90 - 3.7).abs() < 1e-12);
        assert!((s.p99 - 3.97).abs() < 1e-12);
        assert_eq!(s.max, 4.0);
        assert_eq!(s.mean, 2.5);
        assert_eq!(s.tok_s, 400.0);
        let one = stats(&[8.0]).unwrap();
        assert_eq!(
            (one.p50, one.p99, one.max, one.tok_s),
            (8.0, 8.0, 8.0, 125.0)
        );
        assert!(stats(&[]).is_err());
    }

    #[test]
    fn median_of_even_and_odd_counts() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
    }

    fn stamps(gaps_ms: &[u64]) -> Vec<Instant> {
        let t0 = Instant::now();
        let mut at = t0;
        let mut v = vec![t0];
        for g in gaps_ms {
            at += Duration::from_millis(*g);
            v.push(at);
        }
        v
    }

    #[test]
    fn gaps_drop_the_first_three_tokens() {
        // 6 stamps: gaps 100, 200, 300 (dropped: they start at tokens 0..3), then 10, 20.
        let ms = token_gaps_ms(&stamps(&[100, 200, 300, 10, 20]));
        assert_eq!(ms.len(), 2);
        assert!((ms[0] - 10.0).abs() < 1e-9 && (ms[1] - 20.0).abs() < 1e-9);
        assert!(token_gaps_ms(&stamps(&[1, 2, 3])).is_empty());
    }

    #[test]
    fn plan_puts_warmups_first_and_configs_inside_reps() {
        assert_eq!(
            plan(1, 3, 1),
            vec![(0, 0, 0), (1, 1, 0), (2, 2, 0), (3, 3, 0)]
        );
        assert_eq!(plan(2, 1, 1), vec![(0, -1, 0), (1, 0, 0), (2, 1, 0)]);
        assert_eq!(plan(0, 2, 1), vec![(0, 1, 0), (1, 2, 0)]);
        assert!(plan(1, 0, 3).is_empty());
        // [(c, r) for r in reps for c in configs]
        assert_eq!(
            plan(1, 1, 3),
            vec![
                (0, 0, 0),
                (1, 0, 1),
                (2, 0, 2),
                (3, 1, 0),
                (4, 1, 1),
                (5, 1, 2)
            ]
        );
    }

    #[test]
    fn modes_parse_and_name() {
        let m: Vec<Mode> = ["plain", "d1", " d5"]
            .iter()
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(m, vec![Mode::Plain, Mode::DSpark(1), Mode::DSpark(5)]);
        assert_eq!(
            m.iter().map(|x| x.name()).collect::<Vec<_>>(),
            ["leo", "leo@d1", "leo@d5"]
        );
        for bad in ["d0", "d", "x", "dd1", "leo"] {
            assert!(bad.parse::<Mode>().is_err(), "{bad}");
        }
    }

    fn generation(tokens: Vec<u32>, gaps: &[u64]) -> Generation {
        let s = stamps(gaps);
        Generation {
            start: s[0] - Duration::from_millis(30),
            tokens,
            stamps: s,
            biased: Vec::new(),
            raw: Vec::new(),
            dspark: None,
            cycles: Vec::new(),
        }
    }

    #[test]
    fn run_record_has_the_reference_schema() {
        let g = generation(vec![5, 6, 7, 8, 9, 10], &[50, 1, 1, 10, 20]);
        let rec = RunRecord::new(2, Mode::Plain, 0, 1, 128, &g).unwrap();
        let v = serde_json::to_value(&rec).unwrap();
        let keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        let mut want = vec![
            "index",
            "config",
            "rep",
            "warmup",
            "rank",
            "prompt_tokens",
            "ttft_ms",
            "stats",
            "token_ms",
            "tokens",
            "dspark",
        ];
        let mut got = keys.clone();
        got.sort();
        want.sort();
        assert_eq!(got, want);
        assert_eq!(v["config"], "leo");
        assert_eq!(v["warmup"], true);
        assert_eq!(v["dspark"], serde_json::Value::Null);
        assert_eq!(v["token_ms"], json!([10.0, 20.0]));
        assert_eq!(v["stats"]["n"], 2);
        assert_eq!(v["stats"]["tok_s"], json!(1000.0 / 15.0));
        assert!((rec.ttft_ms - 30.0).abs() < 1e-6);
        let stats_keys: Vec<&str> = v["stats"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(stats_keys.len(), 7);
        assert!(
            !RunRecord::new(3, Mode::Plain, 1, 1, 128, &g)
                .unwrap()
                .warmup
        );
        let d = RunRecord::new(3, Mode::DSpark(5), 1, 1, 128, &g).unwrap();
        assert_eq!(d.config, "leo@d5");
    }

    #[test]
    fn dspark_record_is_the_reference_formula() {
        // the reference dspark_record over cycles (k, m, t_ns) = (1, 1, 0), (4, 2, 10 ms), (4, 4, 25 ms), (2, 0, 26.5
        // ms): steps [[2, 1, None], [5, 2, 10.0], [5, 4, 15.0], [3, 0, 1.5]], tokens_per_step (2 + 3 + 5 + 1) / 4 =
        // 2.75, depth 4; reached j = 1: all 4 (k >= 1, m >= 0); j = 2: k >= 2 and m >= 1: cycles 2, 3 -> 2;
        // j = 3: k >= 3, m >= 2: 2; j = 4: k >= 4, m >= 3: cycle 3 -> 1. took j = 1: m >= 1: 3; j = 2: 2;
        // j = 3: 1; j = 4: 1. accept [0.75, 1.0, 0.5, 1.0].
        let t0 = Instant::now();
        let at = |us: u64| t0 + Duration::from_micros(us);
        let c = [
            (2, 1, at(0)),
            (5, 2, at(10_000)),
            (5, 4, at(25_000)),
            (3, 0, at(26_500)),
        ];
        let d = dspark_record(&c).unwrap();
        assert_eq!(
            d.steps,
            vec![
                (2, 1, None),
                (5, 2, Some(10.0)),
                (5, 4, Some(15.0)),
                (3, 0, Some(1.5))
            ]
        );
        assert_eq!(d.tokens_per_step, 2.75);
        assert_eq!(d.accept, vec![Some(0.75), Some(1.0), Some(0.5), Some(1.0)]);
        let v = serde_json::to_value(&d).unwrap();
        assert_eq!(v["steps"][0], json!([2, 1, null]));
        assert_eq!(v["steps"][1], json!([5, 2, 10.0]));
        assert!(dspark_record(&[]).is_none());
        // A draft never reached: None (the reference's `if r else None`).
        let d = dspark_record(&[(3, 0, at(0))]).unwrap();
        assert_eq!(d.accept, vec![Some(0.0), None]);
    }

    #[test]
    fn cycle_summary_splits_ms_by_depth_and_r() {
        // Two d5 cycles (R 6, then R 2), then dropped to depth 1 (R 2): ms none, 30, 20, 17, 18.
        let t0 = Instant::now();
        let at = |us: u64| t0 + Duration::from_micros(us);
        let c = [
            (6, 5, at(0)),
            (6, 1, at(30_000)),
            (2, 0, at(50_000)),
            (2, 1, at(67_000)),
            (2, 0, at(85_000)),
        ];
        // the reference record has no depths and does not write the key
        let reference = dspark_record(&c).unwrap();
        assert!(
            serde_json::to_value(&reference)
                .unwrap()
                .get("depths")
                .is_none()
        );
        let d = DsparkRecord {
            depths: vec![5, 5, 5, 1, 1],
            ..reference
        };
        assert_eq!(
            serde_json::to_value(&d).unwrap()["depths"],
            json!([5, 5, 5, 1, 1])
        );
        let mut g = Generation::new(t0, 0);
        g.dspark = Some(d);
        let s = cycle_summary(&[&g]).unwrap();
        assert_eq!(s["steps"], json!(5));
        assert_eq!(s["depth1"], json!(0.4));
        assert_eq!(
            s["ms_by"],
            json!({"d1R2": {"n": 2, "p50": 17.5, "mean": 17.5},
                   "d5R2": {"n": 1, "p50": 20.0, "mean": 20.0},
                   "d5R6": {"n": 1, "p50": 30.0, "mean": 30.0}})
        );
        // A record without depths is keyed by R alone.
        let mut g = Generation::new(t0, 0);
        g.dspark = dspark_record(&c[..2]);
        let s = cycle_summary(&[&g]).unwrap();
        assert_eq!(
            s["ms_by"],
            json!({"R6": {"n": 1, "p50": 30.0, "mean": 30.0}})
        );
    }

    #[test]
    fn workload_selects_sets_and_limits() {
        let text = r#"{"header": {"seed": 1}}
{"id": "h0", "set": "humaneval", "ids": [1, 2]}
{"id": 7, "set": "gsm8k", "ids": [3]}
{"id": "h1", "set": "humaneval", "ids": [4, 5, 6]}

{"id": "m0", "set": "mbpp", "ids": [7]}
{"id": "h2", "set": "humaneval", "ids": [8]}
"#;
        let ids = |w: Vec<WorkloadPrompt>| w.into_iter().map(|p| p.id).collect::<Vec<_>>();
        assert_eq!(
            ids(workload(text, &[], 0).unwrap()),
            vec![json!("h0"), json!(7), json!("h1"), json!("m0"), json!("h2")]
        );
        let sets = vec!["humaneval".to_string(), "mbpp".to_string()];
        assert_eq!(
            ids(workload(text, &sets, 2).unwrap()),
            vec![json!("h0"), json!("h1"), json!("m0")]
        );
        assert!(workload("{\"id\": 1}\n", &[], 0).is_err());
    }

    #[test]
    fn prompt_record_has_the_reference_schema() {
        let mut g = generation(vec![5, 6, 7, 1], &[50, 1, 1]);
        g.raw = vec![-0.5, -1.5, 0.0, -0.25];
        let p = WorkloadPrompt {
            id: json!("HumanEval/0"),
            set: "humaneval".into(),
            ids: vec![9; 12],
            continuation: None,
        };
        let greedy = decode_params(0.0, 1.0, 0);
        let rec = PromptRecord::new(&p, Mode::DSpark(5), 1, 1, &g, &greedy).unwrap();
        let v = serde_json::to_value(&rec).unwrap();
        let mut got: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        got.sort();
        let mut want = vec![
            "id",
            "set",
            "config",
            "rank",
            "prompt_tokens",
            "tokens",
            "logprob_hex",
            "eos",
            "ttft_ms",
            "decode_ms",
            "stats",
            "dspark",
        ];
        want.sort();
        assert_eq!(got, want);
        assert_eq!(v["id"], "HumanEval/0");
        assert_eq!(v["config"], "leo@d5");
        assert_eq!(v["prompt_tokens"], 12);
        assert_eq!(v["eos"], true);
        assert_eq!(v["logprob_hex"][0], "000000bf");
        assert_eq!(v["ttft_ms"], 30.0);
        assert_eq!(v["decode_ms"], 52.0);
        // 4 stamps: no gap after dropping 3
        assert_eq!(v["stats"], Value::Null);
        g.tokens[3] = 2;
        assert!(
            !PromptRecord::new(&p, Mode::Plain, 1, 1, &g, &greedy)
                .unwrap()
                .eos
        );
        // A sampled decode's record adds its parameters, and only then.
        let sampled = decode_params(0.6, 0.95, 1234);
        let v =
            serde_json::to_value(PromptRecord::new(&p, Mode::Plain, 1, 1, &g, &sampled).unwrap())
                .unwrap();
        assert_eq!(v.as_object().unwrap().len(), want.len() + 1);
        let s = &v["sampling"];
        assert_eq!(s["seed"], 1234);
        assert!(
            (s["temperature"].as_f64().unwrap() - 0.6).abs() < 1e-6,
            "{s}"
        );
        assert!((s["top_p"].as_f64().unwrap() - 0.95).abs() < 1e-6, "{s}");
    }

    #[test]
    fn sampling_flags_parse_and_need_the_workload() {
        use clap::Parser;
        let args = |v: &[&str]| Cli::try_parse_from(v).unwrap().a;
        let greedy = workload_params(&args(&["bench"])).unwrap();
        assert_eq!(
            (greedy.temperature, greedy.top_p, greedy.seed),
            (0.0, 1.0, 0)
        );
        let flags = [
            "bench",
            "--prompts-jsonl",
            "w.jsonl",
            "--temperature",
            "0.7",
        ];
        let p = workload_params(&args(
            &[&flags[..], &["--top-p", "0.95", "--seed", "9"]].concat(),
        ))
        .unwrap();
        assert_eq!((p.temperature, p.top_p, p.seed), (0.7, 0.95, 9));
        // Sampling is the workload's only.
        assert!(workload_params(&args(&["bench", "--temperature", "0.7"])).is_err());
        for bad in [
            &["--top-p", "0"][..],
            &["--top-p", "1.5"],
            &["--temperature=-1"],
        ] {
            let v = [&flags[..3], bad].concat();
            assert!(workload_params(&args(&v)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn generations_digest_sees_cycles_and_logprob_bits() {
        let mut a = generation(vec![5, 6], &[1]);
        a.raw = vec![-0.5, 0.0];
        a.cycles = vec![(2, 1)];
        let mut b = generation(vec![5, 6], &[2]);
        b.raw = vec![-0.5, 0.0];
        b.cycles = vec![(2, 1)];
        assert_eq!(generations_digest([&a]), generations_digest([&b]));
        b.cycles = vec![(3, 1)];
        assert_ne!(generations_digest([&a]), generations_digest([&b]));
        b.cycles = vec![(2, 1)];
        b.raw[1] = -0.0;
        assert_ne!(generations_digest([&a]), generations_digest([&b]));
    }

    fn host_lse(v: &[f32]) -> f32 {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln()
    }

    #[test]
    fn identity_pick_biases_eos_before_the_logprob() {
        let _g = leo_mlx::test::gpu_lock();
        // EOS (index 1) is the raw argmax; biased by -100 it loses to index 3.
        let v = [0.5f32, 5.0, 1.0, 2.0, -3.0];
        let l = GpuLogits(Array::from_slice(&v, &[5]));
        let (t, biased, raw) = pick_identity(&l, 1).unwrap();
        assert_eq!(t, 3);
        let greedy = l.greedy_eos_biased_lazy(1).unwrap().read().unwrap();
        assert_eq!(t, greedy.0);
        let mut b = v;
        b[1] += EOS_BIAS;
        assert!((biased - (2.0 - host_lse(&b))).abs() < 1e-5, "{biased}");
        assert!((raw - (2.0 - host_lse(&v))).abs() < 1e-5, "{raw}");
        assert_eq!(raw.to_bits(), greedy.1.to_bits());
        assert!(biased > raw);
        assert!(pick_identity(&l, 5).is_err());
        assert!(pick_identity(&GpuLogits(Array::from_slice(&v[..4], &[2, 2])), 0).is_err());
    }

    #[test]
    fn b64_encode_matches_rfc4648() {
        let cases = [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ];
        for (inp, want) in cases {
            assert_eq!(b64_encode(inp.as_bytes()), want);
        }
    }

    #[test]
    fn pack_routes_plain_and_verify_layout() {
        let _g = leo_mlx::test::gpu_lock();
        let rec = |layer: usize, rows: usize, vals: &[i32]| leo_model::RouteRec {
            layer,
            rows,
            idx: Array::from_slice(vals, &[vals.len() as i32]),
        };
        // Plain: 2 emitted tokens, 3 recorded steps (one trailing lookahead step dropped), 2 layers, topk 2.
        let plain_recs = vec![
            rec(0, 1, &[1, 2]),
            rec(1, 1, &[3, 4]),
            rec(0, 1, &[5, 6]),
            rec(1, 1, &[7, 8]),
            rec(0, 1, &[9, 10]),
            rec(1, 1, &[11, 12]),
        ];
        let (steps, bytes) = pack_routes(plain_recs, 2, 2, 16, Mode::Plain, 2, &[]).unwrap();
        assert_eq!(
            steps,
            vec![
                RouteStep {
                    rows: 1,
                    accepted: None
                },
                RouteStep {
                    rows: 1,
                    accepted: None
                },
            ]
        );
        let u16s: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        assert_eq!(u16s, vec![1, 2, 3, 4, 5, 6, 7, 8]);

        // Verify: 1 activation step (rows 1) + 1 verify cycle (rows 3, accepted 2), 2 layers, topk 2.
        let verify_recs = || {
            vec![
                rec(0, 1, &[1, 2]),
                rec(1, 1, &[3, 4]),
                // Layer 0 rows 0..3: [10,11], [12,13], [14,15]
                rec(0, 3, &[10, 11, 12, 13, 14, 15]),
                // Layer 1 rows 0..3: [20,21], [22,23], [24,25]
                rec(1, 3, &[20, 21, 22, 23, 24, 25]),
            ]
        };
        let (vsteps, vbytes) =
            pack_routes(verify_recs(), 2, 2, 64, Mode::DSpark(2), 4, &[(3, 2)]).unwrap();
        assert_eq!(
            vsteps,
            vec![
                RouteStep {
                    rows: 1,
                    accepted: None
                },
                RouteStep {
                    rows: 3,
                    accepted: Some(2)
                },
            ]
        );
        let vu16s: Vec<u16> = vbytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        // Layout is [row, layer, topk]:
        // row 0 (act): L0=[1,2], L1=[3,4]
        // row 1 (ver r=0): L0=[10,11], L1=[20,21]
        // row 2 (ver r=1): L0=[12,13], L1=[22,23]
        // row 3 (ver r=2): L0=[14,15], L1=[24,25]
        assert_eq!(
            vu16s,
            vec![1, 2, 3, 4, 10, 11, 20, 21, 12, 13, 22, 23, 14, 15, 24, 25]
        );

        // A second verify step must take the next cycle record, not reuse the first one's acceptance count.
        let mut two = verify_recs();
        two.extend(verify_recs().into_iter().skip(2));
        let (steps, bytes) =
            pack_routes(two, 2, 2, 64, Mode::DSpark(2), 5, &[(3, 2), (3, 0)]).unwrap();
        assert_eq!(steps.len(), 3);
        assert_eq!(&steps[..2], vsteps);
        assert_eq!(
            steps[2],
            RouteStep {
                rows: 3,
                accepted: Some(0)
            }
        );
        assert_eq!(bytes.len(), (1 + 3 + 3) * 2 * 2 * 2);

        for cycles in [&[][..], &[(3, 2), (3, 0)], &[(2, 2)]] {
            assert!(pack_routes(verify_recs(), 2, 2, 64, Mode::DSpark(2), 4, cycles).is_err());
        }
    }

    #[test]
    fn route_trace_flag_parses() {
        use clap::Parser;
        assert!(!Cli::try_parse_from(["bench"]).unwrap().a.route_trace);
        assert!(
            Cli::try_parse_from(["bench", "--route-trace"])
                .unwrap()
                .a
                .route_trace
        );
    }
}
