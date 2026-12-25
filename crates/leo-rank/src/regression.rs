//! `leo-rank regression`: the numerical regression gate on the served checkpoint (docs/design.md, section 5).
//!
//! Three pinned prompts with pinned continuations (`tests/regression/prompts.json`; the texts are beside it) run
//! against a baseline that a known-good Leo build recorded on the same checkpoint revision. Per prompt:
//! - **Prefill** all but the last prompt token into a fresh cache.
//! - **Plain**: teacher-force the whole continuation through plain decode.
//! - **Verify**: teacher-force its first [`VERIFY_TOKENS`] tokens through verify blocks of [`VERIFY_ROWS`] rows.
//! - **DSpark**: decode [`SPEC_TOKENS`] tokens greedily, plain and at DSpark depth 1.
//!
//! It passes when
//! - both ranks hold the same cache digests, tokens, logprob bits and DSpark cycles after every step,
//! - the plain logprobs, and separately the verify logprobs, are within [`MAX_MEAN_ABS_DLP`] and [`MAX_ABS_DNLL`] of the
//!   baseline's, pooled over the prompts,
//! - the DSpark tokens equal the plain greedy tokens.
//!
//! Whether the cache digests equal the baseline's is reported, not gated: an allowed reordering may change them.
//!
//! The baselines are compiled in ([`BASELINES`]) and pinned in `tests/refs.lock`. A checkpoint revision without one is
//! refused. `--record` compares with nothing (the verify logprobs with this run's plain ones) and, when everything
//! else passes, writes `$LEO_RUN_DIR/regression-baseline.json`, the same bytes on both ranks.
//!
//! Output: `$LEO_RUN_DIR/regression.json` and one JSON line on stdout; the run fails (exit 1) unless it passes.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use leo_model::{Cache, Model};
use leo_shm::hf::Provenance;
use leo_tp::Collective;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::env::RankEnv;
use crate::identity::logprob_hex;
use crate::rank::{
    Drafts, EOS_BIAS, Rank, RankCache, decode_params, on_mlx_thread, same_on_ranks, spec_generate,
};
use crate::scoring::{
    LogprobStats, REFS_LOCK, cross_rank_digest, first_divergence, greedy, logprob_stats,
    spec_digest, teacher_force, verify_force,
};

/// The largest mean |Δlogprob| against the baseline.
pub const MAX_MEAN_ABS_DLP: f64 = 0.01;
/// The largest |ΔNLL| (nats per token) against the baseline.
pub const MAX_ABS_DNLL: f64 = 0.005;
/// Rows of a teacher-forced verify block.
pub const VERIFY_ROWS: usize = 2;
/// Continuation tokens per prompt teacher-forced through the verify.
pub const VERIFY_TOKENS: usize = 512;
/// Tokens per prompt decoded greedily, plain and with DSpark.
pub const SPEC_TOKENS: usize = 256;

const PROMPTS: &str = include_str!("../../../tests/regression/prompts.json");

/// The recorded baselines, one per checkpoint revision: (repo path, contents). Each has a `tests/refs.lock` line
/// `regression-baseline <sha256> <repo path>`.
pub const BASELINES: &[(&str, &str)] = &[(
    "tests/regression/flash-1214-8108c1f4.json",
    include_str!("../../../tests/regression/flash-1214-8108c1f4.json"),
)];

/// The numerical regression gate against the pinned baseline of the served checkpoint (docs/design.md, section 5).
#[derive(clap::Args, Debug)]
pub struct Args {
    /// Record a new baseline (`regression-baseline.json` in the run dir) instead of comparing with the pinned one.
    #[arg(long)]
    pub record: bool,
}

/// A pinned prompt and the continuation that is scored after it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Item {
    pub name: String,
    pub prompt_ids: Vec<u32>,
    pub continuation_ids: Vec<u32>,
}

/// The pinned prompts with their continuations.
pub fn items() -> Result<Vec<Item>> {
    serde_json::from_str(PROMPTS).context("parsing tests/regression/prompts.json")
}

/// The pinned prompts (name, ids), for `bench --regression-prompts`.
pub fn prompts() -> Result<Vec<(String, Vec<u32>)>> {
    Ok(items()?
        .into_iter()
        .map(|i| (i.name, i.prompt_ids))
        .collect())
}

fn sha256(text: &str) -> String {
    hex::encode(Sha256::digest(text))
}

/// sha256 of `tests/regression/prompts.json`.
pub fn prompts_sha() -> String {
    sha256(PROMPTS)
}

/// What a known-good build computed for the pinned prompts on one checkpoint revision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Baseline {
    pub hf_repo: String,
    pub hf_revision: String,
    pub leo_conversion: u32,
    /// [`prompts_sha`] of the recording build.
    pub prompts_sha256: String,
    /// sha256 of the recording `leo` executable.
    pub build: String,
    pub mlx: String,
    /// The recording run's UTC date (YYYYMMDD).
    pub recorded: String,
    pub items: Vec<BaselineItem>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BaselineItem {
    pub name: String,
    /// The cache digest after the prefill and after the last continuation token but one.
    pub prefill_digest: String,
    pub decode_digest: String,
    /// Each continuation token's f32 logprob, little-endian hex, concatenated.
    pub logprobs_hex: String,
}

impl BaselineItem {
    pub fn logprobs(&self) -> Result<Vec<f32>> {
        let bytes = hex::decode(&self.logprobs_hex)
            .with_context(|| format!("{}: logprobs_hex", self.name))?;
        let (words, rest) = bytes.as_chunks::<4>();
        ensure!(rest.is_empty(), "{}: a cut logprob", self.name);
        let v: Vec<f32> = words.iter().map(|w| f32::from_le_bytes(*w)).collect();
        ensure!(
            v.iter().all(|x| x.is_finite()),
            "{}: a logprob is not finite",
            self.name
        );
        Ok(v)
    }
}

impl Baseline {
    pub fn parse(text: &str) -> Result<Self> {
        Ok(serde_json::from_str(text)?)
    }

    pub fn to_text(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)? + "\n")
    }

    /// Err unless the baseline was recorded for exactly `items` (this build's prompts).
    pub fn check(&self, items: &[Item]) -> Result<()> {
        ensure!(
            self.prompts_sha256 == prompts_sha(),
            "recorded for other prompts (prompts.json {}, this build has {})",
            self.prompts_sha256,
            prompts_sha()
        );
        ensure!(
            self.items
                .iter()
                .map(|b| &b.name)
                .eq(items.iter().map(|i| &i.name)),
            "its prompts are not this build's"
        );
        for (b, i) in self.items.iter().zip(items) {
            let n = b.logprobs()?.len();
            ensure!(
                n == i.continuation_ids.len(),
                "{}: {n} logprobs for {} tokens",
                i.name,
                i.continuation_ids.len()
            );
        }
        Ok(())
    }
}

/// The sha256 pinned for the baseline at `path` in the text of `tests/refs.lock`.
pub fn pinned_sha<'a>(lock: &'a str, path: &str) -> Option<&'a str> {
    lock.lines().find_map(|l| {
        let mut f = l.split_whitespace();
        (f.next() == Some("regression-baseline"))
            .then(|| (f.next(), f.next()))
            .and_then(|(sha, p)| sha.filter(|_| p == Some(path)))
    })
}

/// The baseline of `baselines` recorded on the checkpoint `source`, checked against its pin in `lock` and against
/// `items`, with its sha256. Err when there is none.
pub fn select(
    baselines: &[(&str, &str)],
    lock: &str,
    source: &Provenance,
    items: &[Item],
) -> Result<(Baseline, String)> {
    let mut known = Vec::new();
    for (path, text) in baselines {
        let b = Baseline::parse(text).with_context(|| format!("parsing {path}"))?;
        if (&b.hf_repo, &b.hf_revision, b.leo_conversion)
            != (&source.repo, &source.revision, source.conversion)
        {
            known.push(format!(
                "{}@{} (conversion {})",
                b.hf_repo, b.hf_revision, b.leo_conversion
            ));
            continue;
        }
        let sha = sha256(text);
        ensure!(
            pinned_sha(lock, path) == Some(sha.as_str()),
            "{path} has sha256 {sha}, tests/refs.lock pins {}",
            pinned_sha(lock, path).unwrap_or("none")
        );
        b.check(items).with_context(|| path.to_string())?;
        return Ok((b, sha));
    }
    Err(anyhow!(
        "no regression baseline for the checkpoint {}@{} (conversion {}); baselines: {}. Recording one is a \
         design decision: docs/ops.md, \"Recording a baseline\"",
        source.repo,
        source.revision,
        source.conversion,
        if known.is_empty() {
            "none".to_string()
        } else {
            known.join(", ")
        }
    ))
}

/// Whether logprobs are within the gate of the baseline's (false for NaN and for no tokens).
pub fn passes(s: Option<&LogprobStats>) -> bool {
    s.is_some_and(|s| s.mean_abs_dlp <= MAX_MEAN_ABS_DLP && s.delta_nll.abs() <= MAX_ABS_DNLL)
}

/// One prompt's teacher-forced passes.
pub struct Scored {
    /// The cache after the prefill, for further decodes.
    pub cache: Cache,
    pub prefill_digest: [u8; 32],
    /// The cache after the plain pass, which fed the last prompt token and the continuation but its last token.
    pub decode_digest: [u8; 32],
    pub plain: Vec<f32>,
    pub verify_digest: [u8; 32],
    /// The first [`VERIFY_TOKENS`] logprobs through the verify.
    pub verify: Vec<f32>,
}

/// Prefills `item`'s prompt and scores its continuation, by plain decode and through verify blocks.
pub fn score(model: &Model, comm: &dyn Collective, item: &Item) -> Result<Scored> {
    let (last, context) = item.prompt_ids.split_last().context("an empty prompt")?;
    let targets = &item.continuation_ids;
    ensure!(!targets.is_empty(), "an empty continuation");
    let mut inputs = vec![*last];
    inputs.extend_from_slice(&targets[..targets.len() - 1]);

    let mut cache = model.new_cache();
    model.prefill(context, &mut cache, comm)?;
    comm.check()?;
    let mut decoded = cache.clone();
    let plain = teacher_force(model, comm, &mut decoded, &inputs, targets)?;
    let n = targets.len().min(VERIFY_TOKENS);
    let mut verified = cache.clone();
    let verify = verify_force(
        model,
        comm,
        &mut verified,
        &inputs[..n],
        &targets[..n],
        VERIFY_ROWS,
    )?;
    Ok(Scored {
        prefill_digest: cache.digest(),
        decode_digest: decoded.digest(),
        verify_digest: verified.digest(),
        cache,
        plain,
        verify,
    })
}

/// The run's cross-rank checks and failures.
struct Gate<'a> {
    comm: &'a dyn Collective,
    checks: Vec<Value>,
    failures: Vec<String>,
}

impl Gate<'_> {
    /// Fails the run unless every rank holds `digest`.
    fn same(&mut self, what: String, digest: [u8; 32]) -> Result<()> {
        let equal = same_on_ranks(self.comm, digest)?;
        self.checks
            .push(json!({"what": what, "digest": hex::encode(digest), "equal": equal}));
        if !equal {
            self.failures.push(format!("{what}: ranks differ"));
        }
        Ok(())
    }

    fn all_equal(&self) -> bool {
        self.checks.iter().all(|c| c["equal"] == json!(true))
    }

    /// Fails the run unless `s` is within the thresholds.
    fn within(&mut self, what: &str, s: Option<&LogprobStats>) {
        if !passes(s) {
            self.failures.push(format!(
                "{what}: logprobs outside mean|Δlp| <= {MAX_MEAN_ABS_DLP}, |ΔNLL| <= {MAX_ABS_DNLL}"
            ));
        }
    }
}

/// DSpark depth 1 against plain greedy decode, both from `cache` (which holds the prompt but its last token).
fn speculate(rank: &Rank, gate: &mut Gate, item: &Item, cache: Cache) -> Result<Value> {
    let (&last, context) = item.prompt_ids.split_last().context("an empty prompt")?;
    let eos = rank.model.cfg.eos_token_id;
    let mut plain_cache = cache.clone();
    let plain = greedy(
        &rank.model,
        &rank.tp,
        &mut plain_cache,
        last,
        SPEC_TOKENS,
        eos,
    )?;
    gate.same(
        format!("{} greedy", item.name),
        cross_rank_digest(&plain_cache.digest(), &plain.tokens, &plain.logprobs),
    )?;
    let mut model = rank.dspark_model(1, &[(eos, EOS_BIAS)])?;
    let mut cache = RankCache::snapshot(cache, context)?;
    let run = spec_generate(
        &mut model,
        &mut cache,
        last,
        SPEC_TOKENS,
        &|_| false,
        &decode_params(0.0, 1.0, 0),
    )?;
    let cycles: Vec<(usize, usize)> = run
        .cycles
        .iter()
        .map(|(r, _)| (r.rows, r.accepted))
        .collect();
    gate.same(
        format!("{} d1", item.name),
        spec_digest(&cache.cache.digest(), &run.tokens, &run.logprobs, &cycles),
    )?;
    let divergence = first_divergence(&run.tokens, &plain.tokens);
    if let Some(i) = divergence {
        gate.failures.push(format!(
            "{} d1: tokens differ from plain greedy from token {i}",
            item.name
        ));
    }
    Ok(
        json!({"tokens": run.tokens.len(), "cycles": cycles.len(), "first_divergence_plain": divergence}),
    )
}

fn run_rank(
    rank: &Rank,
    items: &[Item],
    source: &Provenance,
    baseline: Option<&(Baseline, String)>,
) -> Result<bool> {
    let t0 = Instant::now();
    let out = rank
        .env
        .run_dir
        .as_deref()
        .context("LEO_RUN_DIR is not set")?;
    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    // runs/<UTC stamp>-<label>/rank<r>/
    let stamp = out
        .parent()
        .and_then(Path::file_name)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut gate = Gate {
        comm: &rank.tp,
        checks: vec![],
        failures: vec![],
    };
    let (mut plain, mut plain_ref) = (vec![], vec![]);
    let (mut verify, mut verify_ref) = (vec![], vec![]);
    let mut results = vec![];
    let mut recorded = vec![];
    for (k, item) in items.iter().enumerate() {
        let name = &item.name;
        let t = Instant::now();
        let s = score(&rank.model, &rank.tp, item)?;
        gate.same(format!("{name} prefill"), s.prefill_digest)?;
        for (what, digest, lps) in [
            ("plain", &s.decode_digest, &s.plain),
            ("verify", &s.verify_digest, &s.verify),
        ] {
            gate.same(
                format!("{name} {what}"),
                cross_rank_digest(digest, &item.continuation_ids[..lps.len()], lps),
            )?;
        }
        let this = BaselineItem {
            name: name.clone(),
            prefill_digest: hex::encode(s.prefill_digest),
            decode_digest: hex::encode(s.decode_digest),
            logprobs_hex: s.plain.iter().copied().map(logprob_hex).collect(),
        };
        let pinned = baseline.map(|(b, _)| &b.items[k]);
        let reference = match pinned {
            Some(b) => b.logprobs()?,
            None => s.plain.clone(),
        };
        let n = s.verify.len();
        let mut result = json!({
            "prompt": name,
            "prompt_tokens": item.prompt_ids.len(),
            "prefill_digest": this.prefill_digest,
            "decode_digest": this.decode_digest,
            "prefill_equals_baseline": pinned.map(|b| b.prefill_digest == this.prefill_digest),
            "decode_equals_baseline": pinned.map(|b| b.decode_digest == this.decode_digest),
            "plain": pinned.and_then(|_| logprob_stats(&s.plain, &reference)),
            "verify": logprob_stats(&s.verify, &reference[..n]),
            "verify_vs_plain": logprob_stats(&s.verify, &s.plain[..n]),
        });
        result["d1"] = speculate(rank, &mut gate, item, s.cache)?;
        result["wall_s"] = json!(t.elapsed().as_secs_f64());
        tracing::info!("{result}");
        results.push(result);
        verify_ref.extend_from_slice(&reference[..n]);
        verify.extend(s.verify);
        plain_ref.extend(reference);
        plain.extend(s.plain);
        recorded.push(this);
    }

    let plain_total = baseline.and_then(|_| logprob_stats(&plain, &plain_ref));
    if baseline.is_some() {
        gate.within("plain", plain_total.as_ref());
    }
    let verify_total = logprob_stats(&verify, &verify_ref);
    gate.within("verify", verify_total.as_ref());

    if baseline.is_none() {
        let b = Baseline {
            hf_repo: source.repo.clone(),
            hf_revision: source.revision.clone(),
            leo_conversion: source.conversion,
            prompts_sha256: prompts_sha(),
            build: rank.build.clone(),
            mlx: leo_mlx_sys::MLX_VERSION.to_string(),
            recorded: stamp.chars().take(8).collect(),
            items: recorded,
        };
        b.check(items)?;
        let text = b.to_text()?;
        gate.same("recorded baseline".into(), Sha256::digest(&text).into())?;
        if gate.failures.is_empty() {
            write(&out.join("regression-baseline.json"), &text)?;
        }
    }

    let pass = gate.failures.is_empty();
    let totals = json!({"plain": plain_total, "verify": verify_total});
    let report = json!({
        "rank": rank.rank(),
        "size": rank.size(),
        "build": rank.build,
        "mlx": leo_mlx_sys::MLX_VERSION,
        "stamp": stamp,
        "record": baseline.is_none(),
        "hf_repo": source.repo,
        "hf_revision": source.revision,
        "prompts_sha256": prompts_sha(),
        "baseline": baseline.map(|(b, sha)| {
            json!({"sha256": sha, "build": b.build, "mlx": b.mlx, "recorded": b.recorded})
        }),
        "thresholds": {"max_mean_abs_dlp": MAX_MEAN_ABS_DLP, "max_abs_delta_nll": MAX_ABS_DNLL},
        "results": results,
        "totals": totals,
        "cross_rank": {"all_equal": gate.all_equal(), "checks": gate.checks},
        "failures": gate.failures,
        "pass": pass,
        "wall_s": t0.elapsed().as_secs_f64(),
    });
    write(&out.join("regression.json"), &format!("{report:#}\n"))?;
    leo_obs::data_line(json!({
        "event": "regression",
        "rank": report["rank"],
        "size": report["size"],
        "stamp": report["stamp"],
        "record": report["record"],
        "pass": pass,
        "cross_rank": report["cross_rank"]["all_equal"],
        "totals": totals,
        "failures": report["failures"],
        "wall_s": report["wall_s"],
    }));
    Ok(pass)
}

fn write(path: &Path, text: &str) -> Result<()> {
    std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))
}

pub fn run(a: Args) -> Result<()> {
    let env = RankEnv::from_env()?;
    let items = items()?;
    // Refused here, before the transport and the weights.
    let source = Provenance::read_meta(&env.model_dir)?.with_context(|| {
        format!(
            "{} has no provenance.json, so its checkpoint revision is unknown and no regression baseline applies",
            env.model_dir.display()
        )
    })?;
    let baseline = if a.record {
        None
    } else {
        Some(select(BASELINES, REFS_LOCK, &source, &items)?)
    };
    let pass = on_mlx_thread(move || {
        let rank = Rank::open(env, Drafts { dspark: true })?;
        rank.line_up()
            .and_then(|()| run_rank(&rank, &items, &source, baseline.as_ref()))
            .inspect_err(|e| {
                if let Err(a) = rank.tp.abort(&format!("regression: {e:#}")) {
                    tracing::warn!("tp abort: {a:#}");
                }
            })
    })?;
    ensure!(
        pass,
        "the regression gate failed (failures in regression.json)"
    );
    Ok(())
}
