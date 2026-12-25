//! `leo-rank bench --nll-jsonl FILE`: teacher-forced NLL of texts through DSpark's verify blocks ([`ITEM_ROWS`]
//! rows, DSpark d5's) against plain decode, the same text on both.
//!
//! FILE holds `{id, set, ids}` lines (a workloads file) or `{id, set, ids, continuation}` lines (a fixed text,
//! e.g. corpus documents); header lines are skipped, `--nll-sets` / `--nll-limit` select as
//! `--prompts-sets` / `--prompts-limit` do. Per item: `prefill(ids[..n-1])`, then the continuation teacher-forced
//! from `ids[n-1]` twice from the same prefilled cache: plain decode steps ([`teacher_force`]) and verify blocks
//! with every row kept ([`verify_force`]). An item without a continuation gets plain greedy decode's
//! (no logit bias, up to `--nll-tokens` tokens, ending at the first EOS, as the workload mode), and a d1 DSpark
//! decode of the same request is compared with it token for token.
//!
//! Output: one [`NllRecord`] per item in `$LEO_RUN_DIR/nll.jsonl` (per-token logprobs of both passes as f32 hex), and
//! per set a summary line: tokens, mean NLL of both, ΔNLL = NLL(verify) − NLL(plain) with a 95 % paired bootstrap
//! interval over tokens ([`BOOT_RESAMPLES`] resamples) and the d1 identity
//! count. The ranks compare every record's tokens and logprob bits.
//! With `--nll-batch B`, independent texts instead share decode steps, compared against each text decoded alone.
//! Per-step relative logits L2 is recorded; this mode checks logits bits between ranks and needs no draft.
//! With `--nll-batch B --nll-verify-rows R_1,R_2,…` ([`batch_verify_items`]), the B texts instead share ragged
//! batched verify blocks (`Model::verify_batch`, text i of a group in blocks of R_(i mod len) rows), compared against
//! each text alone in single-stream verify blocks of the same rows ([`verify_force`]): the records' `nll_plain` /
//! `plain_hex` are the text alone, `nll_rows` / `rows_hex` the batch, so ΔNLL = batched − alone. No draft either.
//! With `--nll-prefill-path P` ([`path_item`]), each prompt's `prefill(ids[..n-1])` runs twice: forced onto path P
//! ("old") and on its own path ("new"). Plain greedy decode generates one continuation from each cache; both are
//! then teacher-forced under both paths. Per direction, ΔNLL = new − old, weighted by scored tokens. The symmetric
//! estimate is the mean of the two directions, and its percentile interval resamples prompt pairs together,
//! recomputing both token-weighted means on every draw. It gates at ±[`PATH_GATE_NATS`].
//! With `--nll-prefill-batch K` ([`batch_path_items`]), each group of K texts (cut by `--nll-prefill-batch-cut`)
//! prefills as one `Model::prefill_batch` ("new", DSpark taps on) against each text's solo `prefill_taps` ("old"); the
//! comparison and the gate are the path mode's. A text is a control when its own MoE path is the pass's (the MoE
//! path of the pass's total rows): its cache, first-step logits, continuations and taps must be byte-equal. The
//! others are the parts a batch moves to another path, and only they enter the ΔNLL estimate.
//! Prompts with more than `--nll-prefill-max-rows` rows (default 170) run the own path twice as byte-equal controls
//! and are excluded from the estimate. The per-text [`PathRecord`] holds both sets of tokens and scores, the cache
//! digests, per-layer cache errors and first-step logits errors. The ranks compare all records except rank number.

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, ops::astype};
use leo_model::probe::prefill::{Variant, own_path, with_variant};
use leo_model::{Cache, CacheReport};
use leo_tp::Collective;
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::bench::{WorkloadPrompt, generate_dspark, generate_until_eos, percentile, prefilled};
use crate::identity::logprob_hex;
use crate::rank::{Rank, decode_params, greedy_lookahead};
use crate::scoring::{first_divergence, teacher_force, verify_force};

/// Verify block rows of [`item`]: DSpark d5's blocks.
pub const ITEM_ROWS: usize = 6;
/// Bootstrap resamples of the ΔNLL interval.
pub const BOOT_RESAMPLES: usize = 10_000;
/// The bootstrap's fixed seed: the same interval on every run and rank.
const BOOT_SEED: u64 = 0x6c65_6f6e_6c6c;

/// One text of `nll.jsonl`.
#[derive(Clone, Debug, Serialize)]
pub struct NllRecord {
    pub id: Value,
    pub set: String,
    pub rank: usize,
    /// Verify block rows.
    pub rows: usize,
    pub context_tokens: usize,
    /// Forced tokens.
    pub tokens: usize,
    /// The continuation is plain greedy decode's (else the file's).
    pub generated: bool,
    /// Generated continuations: a d1 DSpark decode gave the same tokens.
    pub d1_identical: Option<bool>,
    pub d1_first_divergence: Option<usize>,
    /// Mean −logprob of the forced tokens: plain decode, verify blocks.
    pub nll_plain: f64,
    pub nll_rows: f64,
    /// Per forced token, f32 logprob hex (numpy's `tobytes().hex()`): plain decode, verify blocks.
    pub plain_hex: Vec<String>,
    pub rows_hex: Vec<String>,
}

/// The two teacher-forced passes of `cont` after a cache holding a prompt but its last token `last`: plain decode
/// steps and verify blocks of `rows` rows, each from its own clone of `cache` (left unchanged). Returns their logprobs.
pub fn forced(
    rank_model: &leo_model::Model,
    comm: &dyn leo_tp::Collective,
    cache: &Cache,
    last: u32,
    cont: &[u32],
    rows: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    ensure!(!cont.is_empty(), "an empty continuation");
    let mut inputs = Vec::with_capacity(cont.len());
    inputs.push(last);
    inputs.extend_from_slice(&cont[..cont.len() - 1]);
    let plain = teacher_force(rank_model, comm, &mut cache.clone(), &inputs, cont)?;
    let rows = verify_force(rank_model, comm, &mut cache.clone(), &inputs, cont, rows)?;
    Ok((plain, rows))
}

/// One item (module docs) on the MLX thread of `rank`.
pub fn item(rank: &Rank, p: &WorkloadPrompt, tokens: usize) -> Result<NllRecord> {
    let mut plain = rank.step_model();
    let (cont, d1) = match &p.continuation {
        Some(c) => (c.clone(), None),
        None => {
            let g = generate_until_eos(&mut plain, &p.ids, tokens)?;
            let mut m = rank.dspark_model(1, &[])?;
            let d = generate_dspark(&mut m, &p.ids, tokens, true, &decode_params(0.0, 1.0, 0))?;
            (g.tokens, Some(d.tokens))
        }
    };
    let (cache, last) = prefilled(&mut plain, &p.ids)?;
    let (lp_plain, lp_rows) = forced(&rank.model, &rank.tp, &cache.cache, last, &cont, ITEM_ROWS)?;
    let mean_nll = |v: &[f32]| -v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64;
    Ok(NllRecord {
        id: p.id.clone(),
        set: p.set.clone(),
        rank: rank.rank(),
        rows: ITEM_ROWS,
        context_tokens: p.ids.len(),
        tokens: cont.len(),
        generated: p.continuation.is_none(),
        d1_identical: d1.as_ref().map(|d| *d == cont),
        d1_first_divergence: d1.as_ref().and_then(|d| first_divergence(d, &cont)),
        nll_plain: mean_nll(&lp_plain),
        nll_rows: mean_nll(&lp_rows),
        plain_hex: lp_plain.iter().map(|&x| logprob_hex(x)).collect(),
        rows_hex: lp_rows.iter().map(|&x| logprob_hex(x)).collect(),
    })
}

/// What the ranks compare: every record's id, token count, d1 result and both logprob hex lists.
pub fn digest(recs: &[NllRecord]) -> [u8; 32] {
    let mut h = Sha256::new();
    for r in recs {
        h.update(r.id.to_string().as_bytes());
        h.update((r.tokens as u64).to_le_bytes());
        h.update([
            u8::from(r.d1_identical.unwrap_or(false)),
            u8::from(r.generated),
        ]);
        for x in r.plain_hex.iter().chain(&r.rows_hex) {
            h.update(x.as_bytes());
        }
    }
    h.finalize().into()
}

/// splitmix64: the bootstrap's index stream.
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// The 95 % percentile bootstrap interval of the mean of `x` (not empty): `n` resamples with replacement, numpy's
/// linear 2.5 / 97.5 percentiles of their means.
pub fn bootstrap_ci(x: &[f64], n: usize, seed: u64) -> [f64; 2] {
    let mut rng = SplitMix(seed);
    let len = x.len() as u64;
    let mut means: Vec<f64> = (0..n)
        .map(|_| {
            (0..len)
                .map(|_| x[(rng.next() % len) as usize])
                .sum::<f64>()
                / len as f64
        })
        .collect();
    means.sort_by(f64::total_cmp);
    [percentile(&means, 2.5), percentile(&means, 97.5)]
}

fn f32_of_hex(h: &str) -> Result<f64> {
    let b = hex::decode(h)?;
    let a: [u8; 4] = b
        .as_slice()
        .try_into()
        .context("a logprob hex of 4 bytes")?;
    Ok(f64::from(f32::from_le_bytes(a)))
}

/// Per set, and pooled over all records as `_all` when there are several sets: prompts, tokens, mean NLL of both
/// passes, ΔNLL with its bootstrap interval, d1 identity.
pub fn summary(recs: &[NllRecord]) -> Result<BTreeMap<String, Value>> {
    let mut sets: BTreeMap<String, Vec<&NllRecord>> = BTreeMap::new();
    for r in recs {
        sets.entry(r.set.clone()).or_default().push(r);
    }
    let mut out = BTreeMap::new();
    if sets.len() > 1 {
        out.insert(
            "_all".to_string(),
            set_summary(&recs.iter().collect::<Vec<_>>())?,
        );
    }
    for (set, v) in sets {
        out.insert(set, set_summary(&v)?);
    }
    Ok(out)
}

/// Sums of −logprob of both passes and the per-token ΔNLL (rows − plain) of some records.
fn nll_deltas(v: &[&NllRecord]) -> Result<(f64, f64, Vec<f64>)> {
    let mut d = Vec::new();
    let (mut plain, mut rows) = (0f64, 0f64);
    for r in v {
        for (a, b) in r.plain_hex.iter().zip(&r.rows_hex) {
            let (a, b) = (f32_of_hex(a)?, f32_of_hex(b)?);
            plain -= a;
            rows -= b;
            d.push(a - b); // −lp(rows) − (−lp(plain))
        }
    }
    ensure!(!d.is_empty(), "no forced tokens");
    Ok((plain, rows, d))
}

/// [`summary`] of some records (not empty).
fn set_summary(v: &[&NllRecord]) -> Result<Value> {
    let (plain, rows, d) = nll_deltas(v)?;
    let n = d.len() as f64;
    let generated: Vec<&&NllRecord> = v.iter().filter(|r| r.d1_identical.is_some()).collect();
    Ok(json!({
        "prompts": v.len(),
        "tokens": d.len(),
        "nll_plain": plain / n,
        "nll_rows": rows / n,
        "dnll": d.iter().sum::<f64>() / n,
        "dnll_ci95_tokens": bootstrap_ci(&d, BOOT_RESAMPLES, BOOT_SEED),
        "d1_identical": (!generated.is_empty()).then(|| {
            let same = generated.iter().filter(|r| r.d1_identical == Some(true)).count();
            json!([same, generated.len()])
        }),
    }))
}

/// The `--nll-prefill-path` gate: a set's symmetric ΔNLL interval lies within ± this many nats per token.
pub const PATH_GATE_NATS: f64 = 0.005;

/// A continuation (generated on one path) scored on both: forced/old is `plain_hex`, own/new is `rows_hex`.
#[derive(Clone, Debug, PartialEq, Serialize)]
struct PathScores {
    tokens: Vec<u32>,
    plain_hex: Vec<String>,
    rows_hex: Vec<String>,
}

impl PathScores {
    fn new(tokens: Vec<u32>, old: &[f32], new: &[f32]) -> Self {
        Self {
            tokens,
            plain_hex: old.iter().map(|&x| logprob_hex(x)).collect(),
            rows_hex: new.iter().map(|&x| logprob_hex(x)).collect(),
        }
    }

    fn delta(&self) -> Result<(f64, usize)> {
        let n = self.tokens.len();
        ensure!(
            n > 0 && self.plain_hex.len() == n && self.rows_hex.len() == n,
            "invalid continuation scores"
        );
        let mut sum = 0.0;
        for (a, b) in self.plain_hex.iter().zip(&self.rows_hex) {
            sum += f32_of_hex(a)? - f32_of_hex(b)?;
        }
        Ok((sum, n))
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct PathComparison {
    /// Post-prefill cache digests, baseline and own.
    pub cache_digest_old: String,
    pub cache_digest_new: String,
    pub cache_equal: bool,
    /// Per layer: the worst slot's relative L2 and the fewest equal bytes, respectively.
    pub layer_rel_l2: Vec<f64>,
    pub layer_bytes_equal: Vec<f64>,
    /// First decode step's logits, before feeding any continuation.
    pub logits_digest_old: String,
    pub logits_digest_new: String,
    pub logits_rel_l2: f64,
    pub top1_equal: bool,
    from_old: PathScores,
    from_new: PathScores,
}

impl PathComparison {
    pub(crate) fn byte_equal(&self) -> bool {
        self.cache_equal
            && self.logits_digest_old == self.logits_digest_new
            && self.from_old == self.from_new
            && self.from_old.plain_hex == self.from_old.rows_hex
    }

    pub fn continuation_lengths(&self) -> [usize; 2] {
        [self.from_old.tokens.len(), self.from_new.tokens.len()]
    }
}

fn cache_layer_metrics(report: &CacheReport) -> Result<(Vec<f64>, Vec<f64>)> {
    let (new_layers, old_layers) = report.layers;
    ensure!(
        new_layers == old_layers,
        "prefill cache layer count differs: new {new_layers}, old {old_layers}"
    );
    let mut layer_rel_l2 = vec![0f64; new_layers];
    let mut layer_bytes_equal = vec![1f64; new_layers];
    // Cache::compare emits all seven fixed slots for each common layer.
    for s in &report.slots {
        let (layer, slot) = (s.layer, s.slot);
        ensure!(
            s.shape_equal,
            "prefill cache layer {layer} slot {slot} dtype/shape differs: new {:?}, old {:?}",
            s.a,
            s.b
        );
        ensure!(
            s.int_equal != Some(false),
            "prefill cache layer {layer} slot {slot} integer metadata differs"
        );
        ensure!(
            s.rel_l2.is_finite(),
            "prefill cache layer {layer} slot {slot} has non-finite rel L2 ({})",
            s.rel_l2
        );
        layer_rel_l2[s.layer] = layer_rel_l2[s.layer].max(s.rel_l2);
        layer_bytes_equal[s.layer] = layer_bytes_equal[s.layer].min(s.bytes_equal_frac);
    }
    Ok((layer_rel_l2, layer_bytes_equal))
}
/// Prefill twice, generate from both caches, and score both continuations under both paths.
fn compare_prefill_path(
    model: &leo_model::Model,
    comm: &dyn Collective,
    ids: &[u32],
    count: usize,
    baseline: Variant,
) -> Result<PathComparison> {
    let (&last, ctx) = ids.split_last().context("an empty prompt")?;
    ensure!(!ctx.is_empty(), "a prompt of one token has no prefill");
    let prefill = |v: Variant| -> Result<Cache> {
        let mut c = model.new_cache();
        with_variant(v, || model.prefill(ctx, &mut c, comm))?;
        Ok(c)
    };
    let (old, new) = (prefill(baseline)?, prefill(Variant::Own)?);
    compare_caches(model, comm, last, count, &old, &new)
}

/// Two prefills' caches of one prompt (`last` is its final token): their per-layer and first-step logits errors,
/// then a greedy continuation from each scored under both.
fn compare_caches(
    model: &leo_model::Model,
    comm: &dyn Collective,
    last: u32,
    count: usize,
    old: &Cache,
    new: &Cache,
) -> Result<PathComparison> {
    ensure!(count > 0, "zero continuation tokens");
    for (layer, (old, new)) in old.layers.iter().zip(&new.layers).enumerate() {
        ensure!(
            old.ratio == new.ratio,
            "prefill cache layer {layer} compression ratio differs: new {}, old {}",
            new.ratio,
            old.ratio
        );
    }
    let (layer_rel_l2, layer_bytes_equal) = cache_layer_metrics(&new.compare(old))?;
    let (digest_old, digest_new) = (old.digest(), new.digest());
    let first = |c: &Cache| -> Result<Vec<f32>> {
        let v = model
            .decode(last, &mut c.clone(), comm)?
            .0
            .to_vec::<f32>()?;
        ensure!(v.iter().all(|x| x.is_finite()), "non-finite logits");
        Ok(v)
    };
    let (lo, ln) = (first(old)?, first(new)?);
    ensure!(
        !lo.is_empty() && lo.len() == ln.len(),
        "different logits shapes"
    );
    let digest_logits = |v: &[f32]| {
        let mut h = Sha256::new();
        for x in v {
            h.update(x.to_bits().to_le_bytes());
        }
        hex::encode(h.finalize())
    };
    let generate = |c: &Cache| -> Result<Vec<u32>> {
        let mut tokens = Vec::with_capacity(count);
        greedy_lookahead(model, comm, &mut c.clone(), last, count, None, |t, _| {
            tokens.push(t);
            t != model.cfg.eos_token_id
        })?;
        Ok(tokens)
    };
    let score = |tokens: Vec<u32>| -> Result<PathScores> {
        ensure!(!tokens.is_empty(), "empty continuation");
        let mut inputs = Vec::with_capacity(tokens.len());
        inputs.push(last);
        inputs.extend_from_slice(&tokens[..tokens.len() - 1]);
        let lp_old = teacher_force(model, comm, &mut old.clone(), &inputs, &tokens)?;
        let lp_new = teacher_force(model, comm, &mut new.clone(), &inputs, &tokens)?;
        ensure!(
            lp_old.iter().chain(&lp_new).all(|x| x.is_finite()),
            "non-finite score"
        );
        Ok(PathScores::new(tokens, &lp_old, &lp_new))
    };
    let old_tokens = generate(old)?;
    let new_tokens = generate(new)?;
    let from_old = score(old_tokens)?;
    let from_new = score(new_tokens)?;
    Ok(PathComparison {
        cache_digest_old: hex::encode(digest_old),
        cache_digest_new: hex::encode(digest_new),
        cache_equal: digest_old == digest_new,
        layer_rel_l2,
        layer_bytes_equal,
        logits_digest_old: digest_logits(&lo),
        logits_digest_new: digest_logits(&ln),
        logits_rel_l2: rel_l2(&ln, &lo),
        top1_equal: argmax(&lo) == argmax(&ln),
        from_old,
        from_new,
    })
}

/// One text of `--nll-prefill-path` in `nll.jsonl`, including both continuations and their two sets of scores.
#[derive(Clone, Debug, Serialize)]
pub struct PathRecord {
    pub id: Value,
    pub set: String,
    pub rank: usize,
    pub context_tokens: usize,
    pub path: String,
    pub own_path: String,
    pub control: bool,
    #[serde(flatten)]
    pub cmp: PathComparison,
}

pub fn path_item(
    rank: &Rank,
    p: &WorkloadPrompt,
    tokens: usize,
    path: Variant,
    max_rows: usize,
) -> Result<PathRecord> {
    let rows = p.ids.len().saturating_sub(1);
    let control = rows > max_rows;
    let baseline = if control { Variant::Own } else { path };
    let cmp = compare_prefill_path(&rank.model, &rank.tp, &p.ids, tokens, baseline)?;
    Ok(PathRecord {
        id: p.id.clone(),
        set: p.set.clone(),
        rank: rank.rank(),
        context_tokens: p.ids.len(),
        path: baseline.name().to_string(),
        own_path: own_path(rows).to_string(),
        control,
        cmp,
    })
}

/// Cross-rank identity includes both continuations' tokens and score bits, plus all comparison fields.
pub fn path_digest(recs: &[PathRecord]) -> Result<[u8; 32]> {
    records_digest(recs)
}

/// The hash of records' JSON without their `rank`.
fn records_digest<T: Serialize>(recs: &[T]) -> Result<[u8; 32]> {
    let mut h = Sha256::new();
    for r in recs {
        let mut v = serde_json::to_value(r)?;
        v.as_object_mut()
            .context("expected a record object")?
            .remove("rank");
        h.update(serde_json::to_vec(&v)?);
    }
    Ok(h.finalize().into())
}

/// One text of `--nll-prefill-batch`: its [`PathRecord`] ("old" = the text's solo prefill, "new" = its cache out of
/// the group's batched pass; `path` is the pass's MoE path, `own_path` the part's solo one, and a control is a part
/// whose two paths are the same) and the pass's shape and the DSpark prompt taps' comparison.
#[derive(Clone, Debug, Serialize)]
pub struct BatchPathRecord {
    #[serde(flatten)]
    pub rec: PathRecord,
    pub members: usize,
    /// This part's prefill rows and the pass's total.
    pub part_rows: usize,
    pub total_rows: usize,
    pub taps_equal: bool,
    pub taps_rel_l2: f64,
    /// SHA-256 of the part's token ids (the distinct-text count of a bucket).
    pub part_sha: String,
}

/// The groups of `--nll-prefill-batch` and what the grouping left out.
pub struct BatchGroups {
    pub groups: Vec<Vec<WorkloadPrompt>>,
    /// Texts dropped because their (cut) token sequence had already been used.
    pub duplicates: usize,
    /// Texts left over after the last full group.
    pub unused: usize,
}

/// The text `p` (the `index`-th of the run) as the part of slot `cut`: a cut of R > 0 gives R + 1 tokens (R prefill
/// rows) from a window of the text starting at a text-dependent position, `floor((len - R - 1) * frac(index *
/// 0.618…))` (the golden-ratio sequence spreads the starts over the text, so short parts differ between texts); a cut
/// of 0, or a text of at most R + 1 tokens, stays whole.
pub fn cut_text(p: &WorkloadPrompt, index: usize, cut: usize) -> WorkloadPrompt {
    let mut p = p.clone();
    if cut > 0 && p.ids.len() > cut + 1 {
        let free = p.ids.len() - (cut + 1);
        let frac = (index as f64 * 0.618_033_988_749_894_9).fract();
        let start = ((free as f64 * frac) as usize).min(free);
        p.ids = p.ids[start..start + cut + 1].to_vec();
    }
    p
}

/// Groups of `k` texts in file order: the text that fills slot s of a group is cut to `cuts[s % cuts.len()]` rows
/// ([`cut_text`]; no cuts: whole). A text whose resulting tokens equal one already used is skipped, so no token
/// sequence is scored twice; texts left after the last full group are unused.
pub fn batch_groups(texts: &[WorkloadPrompt], k: usize, cuts: &[usize]) -> BatchGroups {
    let mut seen = std::collections::HashSet::new();
    let mut out = BatchGroups {
        groups: Vec::new(),
        duplicates: 0,
        unused: 0,
    };
    let mut cur: Vec<WorkloadPrompt> = Vec::new();
    for (index, p) in texts.iter().enumerate() {
        let cut = cuts
            .get(cur.len() % cuts.len().max(1))
            .copied()
            .unwrap_or(0);
        let p = cut_text(p, index, cut);
        if !seen.insert(p.ids.clone()) {
            out.duplicates += 1;
            continue;
        }
        cur.push(p);
        if cur.len() == k {
            out.groups.push(std::mem::take(&mut cur));
        }
    }
    out.unused = cur.len();
    out
}

/// A group's texts through one `Model::prefill_batch` (taps on, as serving) against each text's solo
/// `prefill_taps`: the caches, the first-step logits, both greedy continuations scored under both caches, and the
/// taps. The ids are final (see [`batch_groups`]).
fn compare_prefill_batch(
    model: &leo_model::Model,
    comm: &dyn Collective,
    rank: usize,
    group: &[WorkloadPrompt],
    count: usize,
) -> Result<Vec<BatchPathRecord>> {
    use leo_model::PrefillPart;

    ensure!(
        (2..=leo_model::MAX_BATCH).contains(&group.len()),
        "a prefill batch of {} texts (want 2..={})",
        group.len(),
        leo_model::MAX_BATCH
    );
    let split = |p: &WorkloadPrompt| -> Result<(u32, Vec<u32>)> {
        let (&last, ctx) = p.ids.split_last().context("an empty prompt")?;
        ensure!(!ctx.is_empty(), "a prompt of one token has no prefill");
        Ok((last, ctx.to_vec()))
    };
    let texts = group.iter().map(split).collect::<Result<Vec<_>>>()?;
    let total_rows: usize = texts.iter().map(|(_, ctx)| ctx.len()).sum();
    let mut solo = Vec::new();
    let mut solo_taps = Vec::new();
    for (_, ctx) in &texts {
        let mut c = model.new_cache();
        solo_taps.push(model.prefill_taps(ctx, &mut c, comm)?);
        solo.push(c);
    }
    let mut batched: Vec<Cache> = texts.iter().map(|_| model.new_cache()).collect();
    let out = {
        let mut parts: Vec<PrefillPart<'_>> = texts
            .iter()
            .zip(batched.iter_mut())
            .map(|((_, ctx), cache)| PrefillPart {
                tokens: ctx,
                cache,
                taps: true,
            })
            .collect();
        model.prefill_batch(&mut parts, comm)?
    };
    ensure!(
        out.len() == texts.len() && out.iter().all(|o| o.blocks.is_empty()),
        "a batched prefill returned blocks or the wrong number of parts"
    );
    let mut records = Vec::with_capacity(texts.len());
    for (i, p) in group.iter().enumerate() {
        let (last, ctx) = &texts[i];
        let cmp = compare_caches(model, comm, *last, count, &solo[i], &batched[i])?;
        let (taps_equal, taps_rel_l2) = compare_taps(&solo_taps[i], &out[i].taps)?;
        let part_rows = ctx.len();
        let (own, pass) = (own_path(part_rows), own_path(total_rows));
        records.push(BatchPathRecord {
            rec: PathRecord {
                id: p.id.clone(),
                set: p.set.clone(),
                rank,
                context_tokens: p.ids.len(),
                path: pass.to_string(),
                own_path: own.to_string(),
                control: own == pass,
                cmp,
            },
            members: group.len(),
            part_rows,
            total_rows,
            taps_equal,
            taps_rel_l2,
            part_sha: hex::encode(Sha256::digest(
                p.ids
                    .iter()
                    .flat_map(|t| t.to_le_bytes())
                    .collect::<Vec<_>>(),
            )),
        });
    }
    Ok(records)
}

/// Whether two tap lists are bit-equal (same chunk positions, shapes and values), and the relative L2 of `new`
/// against `old` over all their values.
fn compare_taps(old: &[(i64, Array)], new: &[(i64, Array)]) -> Result<(bool, f64)> {
    ensure!(
        old.len() == new.len() && old.iter().zip(new).all(|(a, b)| a.0 == b.0),
        "prompt taps cover different chunks"
    );
    let flat = |taps: &[(i64, Array)]| -> Result<Vec<f32>> {
        let mut v = Vec::new();
        for (_, a) in taps {
            v.extend(astype(a, Dtype::F32)?.to_vec::<f32>()?);
        }
        Ok(v)
    };
    let (old, new) = (flat(old)?, flat(new)?);
    ensure!(
        old.len() == new.len()
            && old.iter().all(|x| x.is_finite())
            && new.iter().all(|x| x.is_finite()),
        "prompt taps differ in size or are not finite"
    );
    let equal = old
        .iter()
        .zip(&new)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    Ok((equal, rel_l2(&new, &old)))
}

/// The records of one group of `--nll-prefill-batch` (final texts, see [`batch_groups`]).
pub fn batch_path_items(
    rank: &Rank,
    group: &[WorkloadPrompt],
    tokens: usize,
) -> Result<Vec<BatchPathRecord>> {
    compare_prefill_batch(&rank.model, &rank.tp, rank.rank(), group, tokens)
}

/// Cross-rank identity of a run's records: [`path_digest`]'s fields plus the pass's shape and the taps' comparison.
pub fn batch_path_digest(recs: &[BatchPathRecord]) -> Result<[u8; 32]> {
    records_digest(recs)
}

/// [`path_summary`] of the records (per set and pooled as `_all`), each with the taps (how many are bit-equal, the
/// worst relative L2, the controls' equal count) and `buckets`: the same per (part's own path -> the pass's path),
/// keyed `own->path`, with the number of distinct texts, the logits' mean relative L2 and its own `gate`.
pub fn batch_path_summary(recs: &[BatchPathRecord]) -> Result<BTreeMap<String, Value>> {
    let plain: Vec<PathRecord> = recs.iter().map(|r| r.rec.clone()).collect();
    let mut out = path_summary(&plain)?;
    for (set, v) in &mut out {
        let mine: Vec<&BatchPathRecord> = recs
            .iter()
            .filter(|r| set == "_all" || r.rec.set == *set)
            .collect();
        let controls: Vec<_> = mine.iter().filter(|r| r.rec.control).collect();
        add_tap_fields(v, &mine);
        v["controls_taps_equal"] = json!([
            controls.iter().filter(|r| r.taps_equal).count(),
            controls.len()
        ]);
        let mut keys: Vec<(&str, &str)> = mine
            .iter()
            .map(|r| (r.rec.own_path.as_str(), r.rec.path.as_str()))
            .collect();
        keys.sort_unstable();
        keys.dedup();
        let mut buckets = serde_json::Map::new();
        for (own, path) in keys {
            let b: Vec<&BatchPathRecord> = mine
                .iter()
                .copied()
                .filter(|r| (r.rec.own_path.as_str(), r.rec.path.as_str()) == (own, path))
                .collect();
            let recs: Vec<&PathRecord> = b.iter().map(|r| &r.rec).collect();
            let mut bv = path_set_summary(&recs)?;
            add_tap_fields(&mut bv, &b);
            let distinct: std::collections::HashSet<&str> =
                b.iter().map(|r| r.part_sha.as_str()).collect();
            bv["distinct"] = json!(distinct.len());
            bv["logits_rel_l2_mean"] =
                json!(b.iter().map(|r| r.rec.cmp.logits_rel_l2).sum::<f64>() / b.len() as f64);
            buckets.insert(format!("{own}->{path}"), bv);
        }
        v["buckets"] = Value::Object(buckets);
    }
    Ok(out)
}

fn add_tap_fields(v: &mut Value, recs: &[&BatchPathRecord]) {
    v["taps_equal"] = json!([recs.iter().filter(|r| r.taps_equal).count(), recs.len()]);
    v["taps_rel_l2_max"] = json!(recs.iter().map(|r| r.taps_rel_l2).fold(0f64, f64::max));
}

/// A control (a part whose MoE path the pass keeps) must be its solo prefill byte for byte, taps included.
pub fn batch_controls_equal(recs: &[BatchPathRecord]) -> bool {
    recs.iter()
        .all(|r| !r.rec.control || (r.rec.cmp.byte_equal() && r.taps_equal))
}

/// Both directions for one or more texts: (sum of token deltas, token count), old-generated then new-generated.
#[derive(Clone, Copy, Default)]
struct PathTotals([(f64, usize); 2]);

impl PathTotals {
    fn add(&mut self, other: Self) {
        for ((sum, n), (ds, dn)) in self.0.iter_mut().zip(other.0) {
            *sum += ds;
            *n += dn;
        }
    }

    fn directional(self) -> [f64; 2] {
        self.0.map(|(sum, n)| sum / n as f64)
    }

    fn symmetric(self) -> f64 {
        self.directional().into_iter().sum::<f64>() / 2.0
    }
}

/// One index stream samples whole texts with replacement, keeping both directions of a text together.
fn path_bootstrap(texts: &[PathTotals], n: usize, seed: u64) -> [f64; 2] {
    let mut rng = SplitMix(seed);
    let mut means: Vec<_> = (0..n)
        .map(|_| {
            let mut totals = PathTotals::default();
            for _ in texts {
                totals.add(texts[(rng.next() % texts.len() as u64) as usize]);
            }
            totals.symmetric()
        })
        .collect();
    means.sort_by(f64::total_cmp);
    [percentile(&means, 2.5), percentile(&means, 97.5)]
}

/// Per set and pooled as `_all`: controls, cache/logit comparisons, the token-weighted directional ΔNLLs,
/// their arithmetic mean and its paired text-bootstrap interval (null for a control-only set).
pub fn path_summary(recs: &[PathRecord]) -> Result<BTreeMap<String, Value>> {
    let mut sets: BTreeMap<String, Vec<&PathRecord>> = BTreeMap::new();
    for r in recs {
        sets.entry(r.set.clone()).or_default().push(r);
    }
    let mut out = BTreeMap::new();
    if sets.len() > 1 {
        out.insert(
            "_all".to_string(),
            path_set_summary(&recs.iter().collect::<Vec<_>>())?,
        );
    }
    for (set, v) in sets {
        out.insert(set, path_set_summary(&v)?);
    }
    Ok(out)
}

fn path_set_summary(v: &[&PathRecord]) -> Result<Value> {
    let of_all =
        |f: &dyn Fn(&PathRecord) -> bool| json!([v.iter().filter(|r| f(r)).count(), v.len()]);
    let controls: Vec<_> = v.iter().filter(|r| r.control).collect();
    let max = |f: &dyn Fn(&PathRecord) -> f64| v.iter().map(|r| f(r)).fold(0f64, f64::max);
    let mut out = json!({
        "prompts": v.len(),
        "forced": v.len() - controls.len(),
        "controls_equal": [controls.iter().filter(|r| r.cmp.byte_equal()).count(), controls.len()],
        "cache_equal": of_all(&|r| r.cmp.cache_equal),
        "top1_equal": of_all(&|r| r.cmp.top1_equal),
        "logits_rel_l2_max": max(&|r| r.cmp.logits_rel_l2),
        "cache_rel_l2_max": max(&|r| r.cmp.layer_rel_l2.iter().copied().fold(0f64, f64::max)),
        "gate": null,
    });
    let pairs: Vec<PathTotals> = v
        .iter()
        .filter(|r| !r.control)
        .map(|r| {
            Ok(PathTotals([
                r.cmp.from_old.delta()?,
                r.cmp.from_new.delta()?,
            ]))
        })
        .collect::<Result<_>>()?;
    if !pairs.is_empty() {
        let mut totals = PathTotals::default();
        for &pair in &pairs {
            totals.add(pair);
        }
        let ci = path_bootstrap(&pairs, BOOT_RESAMPLES, BOOT_SEED);
        let [dnll_old, dnll_new] = totals.directional();
        out["tokens_old"] = json!(totals.0[0].1);
        out["tokens_new"] = json!(totals.0[1].1);
        out["dnll_from_old"] = json!(dnll_old);
        out["dnll_from_new"] = json!(dnll_new);
        out["dnll_symmetric"] = json!(totals.symmetric());
        out["dnll_ci95_texts"] = json!(ci);
        out["gate"] = json!(-PATH_GATE_NATS <= ci[0] && ci[1] <= PATH_GATE_NATS);
    }
    Ok(out)
}

/// Teacher-force a group of independent texts through batched decode and through plain decode.
/// Rows whose continuations end are removed from subsequent steps; no cache is advanced past its text.
/// Each returned vector holds the relative L2 error of the logits at every scored step.
pub fn batch_items(
    rank: &Rank,
    prompts: &[WorkloadPrompt],
    tokens: usize,
) -> Result<Vec<(NllRecord, Vec<f64>)>> {
    use crate::rank::same_on_ranks;

    ensure!(
        !prompts.is_empty() && prompts.len() <= leo_model::MAX_BATCH,
        "invalid NLL batch size"
    );
    let mut caches = Vec::new();
    let mut alone = Vec::new();
    let mut last = Vec::new();
    let mut continuations = Vec::new();
    for p in prompts {
        let mut model = rank.step_model();
        let cont = match &p.continuation {
            Some(c) => c.clone(),
            None => generate_until_eos(&mut model, &p.ids, tokens)?.tokens,
        };
        ensure!(!cont.is_empty(), "empty continuation for {}", p.id);
        let (cache, id) = prefilled(&mut model, &p.ids)?;
        alone.push(cache.cache.clone());
        caches.push(cache.cache);
        last.push(id);
        continuations.push(cont);
    }
    let (plain, batched, mut errors, digests) = compare_batch(
        &rank.model,
        &rank.tp,
        &mut caches,
        &mut alone,
        &last,
        &continuations,
    )?;
    for (step, digest) in digests.into_iter().enumerate() {
        ensure!(
            same_on_ranks(&rank.tp, digest)?,
            "NLL logits differ on ranks at step {step}"
        );
    }
    Ok(prompts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let mean = |x: &[f32]| -x.iter().map(|&v| f64::from(v)).sum::<f64>() / x.len() as f64;
            (
                NllRecord {
                    id: p.id.clone(),
                    set: p.set.clone(),
                    rank: rank.rank(),
                    rows: prompts.len(),
                    context_tokens: p.ids.len(),
                    tokens: continuations[i].len(),
                    generated: p.continuation.is_none(),
                    d1_identical: None,
                    d1_first_divergence: None,
                    nll_plain: mean(&plain[i]),
                    nll_rows: mean(&batched[i]),
                    plain_hex: plain[i].iter().map(|&x| logprob_hex(x)).collect(),
                    rows_hex: batched[i].iter().map(|&x| logprob_hex(x)).collect(),
                },
                std::mem::take(&mut errors[i]),
            )
        })
        .collect())
}

type BatchComparison = (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f64>>, Vec<[u8; 32]>);

pub(crate) fn compare_batch(
    model: &leo_model::Model,
    comm: &dyn Collective,
    caches: &mut [Cache],
    alone: &mut [Cache],
    last: &[u32],
    continuations: &[Vec<u32>],
) -> Result<BatchComparison> {
    use leo_mlx::Array;
    let count = continuations.len();
    let mut digests = Vec::new();
    let mut plain = vec![Vec::new(); count];
    let mut batched = vec![Vec::new(); count];
    let mut errors = vec![Vec::new(); count];
    let steps = continuations.iter().map(Vec::len).max().unwrap_or(0);
    for step in 0..steps {
        let active: Vec<usize> = (0..count)
            .filter(|&i| step < continuations[i].len())
            .collect();
        let input: Vec<Array> = active
            .iter()
            .map(|&i| {
                Array::from_slice(
                    &[if step == 0 {
                        last[i]
                    } else {
                        continuations[i][step - 1]
                    }],
                    &[1],
                )
            })
            .collect();
        let input_refs: Vec<&Array> = input.iter().collect();
        let mut cache_refs: Vec<&mut Cache> = caches
            .iter_mut()
            .enumerate()
            .filter_map(|(i, c)| (step < continuations[i].len()).then_some(c))
            .collect();
        let output = model.decode_batch(&input_refs, &mut cache_refs, comm)?.0;
        let vals = output.to_vec::<f32>()?;
        let vocab = output.shape()[1] as usize;
        let mut digest = Sha256::new();
        for (row, &i) in active.iter().enumerate() {
            let id = if step == 0 {
                last[i]
            } else {
                continuations[i][step - 1]
            };
            let a = model.decode(id, &mut alone[i], comm)?.0.to_vec::<f32>()?;
            let b = &vals[row * vocab..(row + 1) * vocab];
            ensure!(a.len() == vocab, "logit size mismatch");
            ensure!(
                a.iter().chain(b).all(|x| x.is_finite()),
                "non-finite logits at row {i} step {step}"
            );
            let target = continuations[i][step] as usize;
            ensure!(target < vocab, "target token outside vocabulary");
            plain[i].push(host_logprob(&a, target));
            batched[i].push(host_logprob(b, target));
            errors[i].push(rel_l2(b, &a));
            digest.update((i as u64).to_le_bytes());
            digest.update((target as u64).to_le_bytes());
            for x in a.iter().chain(b) {
                digest.update(x.to_bits().to_le_bytes());
            }
        }
        comm.check()?;
        digests.push(digest.finalize().into());
    }
    Ok((plain, batched, errors, digests))
}

/// `--nll-verify-rows`: a group of independent texts teacher-forced through ragged batched verify blocks, text i in
/// blocks of `rows[i % rows.len()]` (>= 2) rows, against each text alone through single-stream verify blocks of the
/// same rows (module docs). One record per text, `rows` its R.
pub fn batch_verify_items(
    rank: &Rank,
    prompts: &[WorkloadPrompt],
    tokens: usize,
    rows: &[usize],
) -> Result<Vec<NllRecord>> {
    ensure!(
        !prompts.is_empty() && prompts.len() <= leo_model::MAX_BATCH,
        "invalid NLL batch size"
    );
    ensure!(
        !rows.is_empty() && rows.iter().all(|&r| (2..=VERIFY_MAX_ROWS).contains(&r)),
        "--nll-verify-rows {rows:?}: each 2..={VERIFY_MAX_ROWS}"
    );
    let (mut caches, mut inputs, mut conts, mut alone, mut widths) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, p) in prompts.iter().enumerate() {
        let mut model = rank.step_model();
        let cont = match &p.continuation {
            Some(c) => c.clone(),
            None => generate_until_eos(&mut model, &p.ids, tokens)?.tokens,
        };
        ensure!(!cont.is_empty(), "empty continuation for {}", p.id);
        let (cache, last) = prefilled(&mut model, &p.ids)?;
        let r = rows[i % rows.len()];
        let mut inp = Vec::with_capacity(cont.len());
        inp.push(last);
        inp.extend_from_slice(&cont[..cont.len() - 1]);
        alone.push(verify_force(
            &rank.model,
            &rank.tp,
            &mut cache.cache.clone(),
            &inp,
            &cont,
            r,
        )?);
        caches.push(cache.cache);
        inputs.push(inp);
        conts.push(cont);
        widths.push(r);
    }
    let batched = verify_batch_force(&rank.model, &rank.tp, &mut caches, &inputs, &conts, &widths)?;
    let mean = |x: &[f32]| -x.iter().map(|&v| f64::from(v)).sum::<f64>() / x.len() as f64;
    Ok(prompts
        .iter()
        .enumerate()
        .map(|(i, p)| NllRecord {
            id: p.id.clone(),
            set: p.set.clone(),
            rank: rank.rank(),
            rows: widths[i],
            context_tokens: p.ids.len(),
            tokens: conts[i].len(),
            generated: p.continuation.is_none(),
            d1_identical: None,
            d1_first_divergence: None,
            nll_plain: mean(&alone[i]),
            nll_rows: mean(&batched[i]),
            plain_hex: alone[i].iter().map(|&x| logprob_hex(x)).collect(),
            rows_hex: batched[i].iter().map(|&x| logprob_hex(x)).collect(),
        })
        .collect())
}

/// The verify trunk's widest block: the most rows of one batched verify.
const VERIFY_MAX_ROWS: usize = leo_model::probe::verify::MAX_ROWS;

/// Consecutive groups of the `active` streams (in order) for one batched verify each: at most `MAX_BATCH` streams
/// and `VERIFY_MAX_ROWS` rows (`width[i]` per stream) per group.
fn verify_groups(active: &[usize], width: &[usize]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut n = 0;
    for &i in active {
        match groups.last_mut() {
            Some(g) if g.len() < leo_model::MAX_BATCH && n + width[i] <= VERIFY_MAX_ROWS => {
                g.push(i);
                n += width[i];
            }
            _ => {
                groups.push(vec![i]);
                n = width[i];
            }
        }
    }
    groups
}

/// Teacher-forces every text i (`inputs[i]`, scoring `targets[i]`, both the same length) through batched verify
/// blocks: per round each unfinished text takes its next block of `rows[i]` rows (fewer at its end), the round's
/// blocks go to `Model::verify_batch` in [`verify_groups`], and every row is kept (rollback m = K). Returns each
/// text's log-probabilities of its targets.
pub fn verify_batch_force(
    model: &leo_model::Model,
    comm: &dyn Collective,
    caches: &mut [Cache],
    inputs: &[Vec<u32>],
    targets: &[Vec<u32>],
    rows: &[usize],
) -> Result<Vec<Vec<f32>>> {
    use leo_mlx::{Array, eval, ops};
    use leo_model::dspark::verify::VerifyStream;

    let count = inputs.len();
    ensure!(
        caches.len() == count && targets.len() == count && rows.len() == count,
        "one cache, target list and width per text"
    );
    for (i, t) in targets.iter().enumerate() {
        ensure!(
            t.len() == inputs[i].len(),
            "text {i}: {} targets for {} inputs",
            t.len(),
            inputs[i].len()
        );
    }
    let mut pos = vec![0usize; count];
    let mut lps: Vec<Vec<Array>> = vec![Vec::new(); count];
    loop {
        let active: Vec<usize> = (0..count).filter(|&i| pos[i] < inputs[i].len()).collect();
        if active.is_empty() {
            break;
        }
        let width: Vec<usize> = (0..count)
            .map(|i| rows[i].min(inputs[i].len().saturating_sub(pos[i])))
            .collect();
        let mut round = Vec::new();
        for group in verify_groups(&active, &width) {
            let ids: Vec<(Array, Array)> = group
                .iter()
                .map(|&i| {
                    let b = &inputs[i][pos[i]..pos[i] + width[i]];
                    (
                        Array::from_slice(&b[..1], &[1]),
                        Array::from_slice(&b[1..], &[b.len() as i32 - 1]),
                    )
                })
                .collect();
            let mut streams: Vec<VerifyStream<'_>> = caches
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| group.contains(i))
                .zip(&ids)
                .map(|((_, cache), (next_main, drafts))| VerifyStream {
                    next_main,
                    drafts,
                    biases: &[],
                    sampled: None,
                    cache,
                })
                .collect();
            let outs = model.verify_batch(&mut streams, comm)?;
            drop(streams);
            for (&i, (out, stash)) in group.iter().zip(outs) {
                let w = width[i];
                let t: Vec<i32> = targets[i][pos[i]..pos[i] + w]
                    .iter()
                    .map(|&t| i32::try_from(t))
                    .collect::<std::result::Result<_, _>>()?;
                let idx = Array::from_slice(&t, &[w as i32, 1]);
                let lp = ops::reshape(&ops::take_along_axis(&out.logprobs, &idx, 1)?, &[w as i32])?;
                model.rollback(&mut caches[i], stash, w - 1)?;
                round.push(lp.clone());
                lps[i].push(lp);
            }
        }
        eval(&round.iter().collect::<Vec<_>>())?;
        comm.check()?;
        for &i in &active {
            pos[i] += width[i];
        }
    }
    lps.iter()
        .map(|v| {
            let mut out = Vec::new();
            for a in v {
                out.extend(a.to_vec::<f32>()?);
            }
            Ok(out)
        })
        .collect()
}

/// `|x - reference| / |reference|` (the absolute norm when the reference is 0).
fn rel_l2(x: &[f32], reference: &[f32]) -> f64 {
    let (num, den) = reference
        .iter()
        .zip(x)
        .fold((0.0, 0.0), |(n, d), (&r, &x)| {
            let (r, x) = (f64::from(r), f64::from(x));
            (n + (r - x) * (r - x), d + r * r)
        });
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

/// The index of the first largest logit.
fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        })
        .0
}

fn host_logprob(logits: &[f32], target: usize) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&x| (f64::from(x) - max).exp()).sum();
    (f64::from(logits[target]) - max - sum.ln()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_path_rejects_invalid_cache_comparisons() {
        use leo_mlx::Dtype;
        use leo_model::compare::SlotReport;

        let slot = SlotReport {
            layer: 0,
            slot: 1,
            a: (Dtype::U8, vec![1, 1, 528]),
            b: (Dtype::U8, vec![1, 1, 528]),
            shape_equal: true,
            bytes_equal_frac: 0.9,
            rel_l2: 0.25,
            int_equal: None,
        };
        let report = |s: SlotReport| CacheReport {
            layers: (1, 1),
            slots: vec![s],
        };
        assert_eq!(
            cache_layer_metrics(&report(slot.clone())).unwrap(),
            (vec![0.25], vec![0.9])
        );
        for invalid in [
            SlotReport {
                rel_l2: f64::NAN,
                ..slot.clone()
            },
            SlotReport {
                rel_l2: f64::INFINITY,
                ..slot.clone()
            },
            SlotReport {
                shape_equal: false,
                ..slot.clone()
            },
            SlotReport {
                int_equal: Some(false),
                ..slot.clone()
            },
        ] {
            assert!(
                cache_layer_metrics(&report(invalid.clone())).is_err(),
                "{invalid:?}"
            );
        }
        let mut mismatched = report(slot);
        mismatched.layers.1 += 1;
        assert!(cache_layer_metrics(&mismatched).is_err());
    }

    #[test]
    fn host_logprob_is_stable_and_shift_invariant() {
        let x = host_logprob(&[1000.0, 1001.0], 1);
        let y = host_logprob(&[0.0, 1.0], 1);
        assert_eq!(x, y);
        assert!((x - (1.0f32 / (1.0 + (-1.0f32).exp())).ln()).abs() < 1e-6);
    }

    #[test]
    fn bootstrap_brackets_the_mean_and_is_deterministic() {
        let x: Vec<f64> = (0..500)
            .map(|i| ((i * 37) % 11) as f64 * 0.01 - 0.05)
            .collect();
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let ci = bootstrap_ci(&x, 2000, 7);
        assert!(ci[0] < mean && mean < ci[1], "{ci:?} {mean}");
        assert_eq!(ci, bootstrap_ci(&x, 2000, 7));
        // the standard error of the mean, roughly: (hi - lo) / 3.92 ≈ sd / sqrt(n)
        let sd = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
        let se = sd / (x.len() as f64).sqrt();
        assert!(
            ((ci[1] - ci[0]) / 3.92 / se - 1.0).abs() < 0.15,
            "{ci:?} se {se}"
        );
        let c = bootstrap_ci(&[0.25; 10], 100, 1);
        assert_eq!(c, [0.25, 0.25]);
    }

    fn rec(set: &str, plain: &[f32], rows: &[f32], d1: Option<bool>) -> NllRecord {
        NllRecord {
            id: json!(set),
            set: set.into(),
            rank: 1,
            rows: 6,
            context_tokens: 10,
            tokens: plain.len(),
            generated: d1.is_some(),
            d1_identical: d1,
            d1_first_divergence: None,
            nll_plain: 0.0,
            nll_rows: 0.0,
            plain_hex: plain.iter().map(|&x| logprob_hex(x)).collect(),
            rows_hex: rows.iter().map(|&x| logprob_hex(x)).collect(),
        }
    }

    #[test]
    fn summary_pools_per_set() {
        let recs = vec![
            rec("a", &[-1.0, -2.0], &[-1.5, -2.0], Some(true)),
            rec("a", &[-0.5], &[-0.25], Some(false)),
            rec("b", &[-1.0], &[-1.0], None),
        ];
        let s = summary(&recs).unwrap();
        let a = &s["a"];
        assert_eq!(a["prompts"], 2);
        assert_eq!(a["tokens"], 3);
        // NLL plain (1 + 2 + 0.5) / 3, rows (1.5 + 2 + 0.25) / 3; ΔNLL (0.5 + 0 - 0.25) / 3
        assert!((a["nll_plain"].as_f64().unwrap() - 3.5 / 3.0).abs() < 1e-12);
        assert!((a["nll_rows"].as_f64().unwrap() - 3.75 / 3.0).abs() < 1e-12);
        assert!((a["dnll"].as_f64().unwrap() - 0.25 / 3.0).abs() < 1e-12);
        assert_eq!(a["d1_identical"], json!([1, 2]));
        assert_eq!(s["b"]["dnll"], 0.0);
        assert_eq!(s["b"]["d1_identical"], Value::Null);
        assert_ne!(digest(&recs), digest(&recs[..2]));
    }

    /// The round's blocks go to batched verifies of at most 8 streams and 32 rows, in stream order.
    #[test]
    fn verify_groups_cap_streams_and_rows() {
        let w = [6, 6, 6, 6, 6, 6, 2, 1, 1];
        assert_eq!(
            verify_groups(&[0, 1, 2, 3, 4, 5], &w),
            [vec![0, 1, 2, 3, 4], vec![5]]
        );
        assert_eq!(verify_groups(&[1, 3, 6], &w), [vec![1, 3, 6]]);
        let ones = [1usize; 9];
        assert_eq!(
            verify_groups(&(0..9).collect::<Vec<_>>(), &ones),
            [(0..8).collect::<Vec<_>>(), vec![8]]
        );
        assert!(verify_groups(&[], &w).is_empty());
    }

    #[test]
    fn record_schema() {
        let v = serde_json::to_value(rec("a", &[-1.0], &[-1.0], None)).unwrap();
        let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "context_tokens",
                "d1_first_divergence",
                "d1_identical",
                "generated",
                "id",
                "nll_plain",
                "nll_rows",
                "plain_hex",
                "rank",
                "rows",
                "rows_hex",
                "set",
                "tokens"
            ]
        );
    }

    fn path_rec(
        set: &str,
        control: bool,
        a: PathScores,
        b: PathScores,
        digest: &str,
    ) -> PathRecord {
        PathRecord {
            id: json!(set),
            set: set.into(),
            rank: 0,
            context_tokens: 101,
            path: if control { "own" } else { "native" }.into(),
            own_path: "nax".into(),
            control,
            cmp: PathComparison {
                cache_digest_old: "00".into(),
                cache_digest_new: digest.into(),
                cache_equal: digest == "00",
                layer_rel_l2: vec![0.0, if digest == "00" { 0.0 } else { 1e-3 }],
                layer_bytes_equal: vec![1.0, 1.0],
                logits_digest_old: "11".into(),
                logits_digest_new: "11".into(),
                logits_rel_l2: 0.0,
                top1_equal: true,
                from_old: a,
                from_new: b,
            },
        }
    }

    #[test]
    fn path_summary_gates_forced_texts() {
        let scores =
            |n, delta: f32| PathScores::new(vec![1; n], &vec![-1.0; n], &vec![-1.0 - delta; n]);
        let recs = vec![
            path_rec("code", false, scores(1, 0.01), scores(3, -0.004), "01"),
            path_rec("code", false, scores(3, 0.002), scores(1, 0.0), "00"),
            path_rec("gsm8k", true, scores(2, 0.0), scores(2, 0.0), "00"),
        ];
        let s = path_summary(&recs).unwrap();
        let code = &s["code"];
        assert_eq!(code["prompts"], 2);
        assert_eq!(code["forced"], 2);
        assert_eq!(code["tokens_old"], 4);
        assert_eq!(code["tokens_new"], 4);
        assert_eq!(code["cache_equal"], json!([1, 2]));
        assert_eq!(code["controls_equal"], json!([0, 0]));
        assert_eq!(code["cache_rel_l2_max"], 1e-3);
        for (key, want) in [
            ("dnll_from_old", 0.004),
            ("dnll_from_new", -0.003),
            ("dnll_symmetric", 0.0005),
        ] {
            assert!((code[key].as_f64().unwrap() - want).abs() < 1e-6, "{key}");
        }
        // The n=2 bootstrap draws only (0,0), mixed or (1,1): the two pure draws bound the interval.
        let ci = code["dnll_ci95_texts"].as_array().unwrap();
        assert!((ci[0].as_f64().unwrap() - 0.0005).abs() < 1e-6);
        assert!((ci[1].as_f64().unwrap() - 0.003).abs() < 1e-6);
        assert_eq!(code["gate"], true);
        assert_eq!(s["gsm8k"]["controls_equal"], json!([1, 1]));
        assert_eq!(s["gsm8k"]["gate"], Value::Null);
        assert_eq!(s["_all"]["forced"], 2);
        assert_eq!(s["_all"]["dnll_symmetric"], code["dnll_symmetric"]);
        let s = path_summary(&[path_rec(
            "code",
            false,
            scores(2, 0.02),
            scores(3, -0.002),
            "01",
        )])
        .unwrap();
        assert_eq!(s["code"]["gate"], false);
        assert!(!s.contains_key("_all"));

        let digest = path_digest(&recs).unwrap();
        assert_ne!(digest, path_digest(&recs[..2]).unwrap());
        let mut other = recs.clone();
        other[1].rank = 1;
        assert_eq!(digest, path_digest(&other).unwrap());
        other[1].cmp.from_new.tokens[0] = 2;
        assert_ne!(digest, path_digest(&other).unwrap());
        other[1].cmp.from_new.tokens[0] = 1;
        other[1].cmp.from_new.rows_hex[0] = logprob_hex(-1.1);
        assert_ne!(digest, path_digest(&other).unwrap());
        other[2].cmp.logits_digest_new = "12".into();
        assert_eq!(
            path_summary(&other).unwrap()["gsm8k"]["controls_equal"],
            json!([0, 1])
        );

        let v = serde_json::to_value(&recs[0]).unwrap();
        for k in [
            "from_old",
            "from_new",
            "path",
            "control",
            "cache_equal",
            "layer_rel_l2",
            "top1_equal",
        ] {
            assert!(v.get(k).is_some(), "{k}");
        }
        assert!(v.get("cmp").is_none());
    }

    #[test]
    fn path_bootstrap_pairs_texts_and_weights_each_direction() {
        // Paired (anti-correlated) directions cancel on every draw despite different lengths across texts.
        let p = [
            PathTotals([(0.125, 1), (-0.125, 1)]),
            PathTotals([(-0.25, 4), (0.25, 4)]),
        ];
        assert_eq!(path_bootstrap(&p, 1000, BOOT_SEED), [0.0, 0.0]);
        // Weight tokens within each direction, not by pooling the two directions or averaging texts.
        let mut totals = PathTotals([(0.125, 1), (-0.125, 4)]);
        totals.add(PathTotals([(0.125, 3), (0.0, 4)]));
        assert_eq!(totals.directional(), [0.0625, -0.015625]);
        assert_eq!(totals.symmetric(), 0.0234375);
    }

    /// The reduced model, rank 1 of 2, from its shards.
    fn reduced_model() -> leo_model::Model {
        leo_model::fixtures::Weights::reduced()
            .unwrap()
            .model(1)
            .unwrap()
    }

    fn prompt(id: u32, n: u32) -> WorkloadPrompt {
        WorkloadPrompt {
            id: json!(id),
            set: "code".into(),
            ids: (0..n).map(|i| 5 + (i * 7 + id * 3) % 90).collect(),
            continuation: None,
        }
    }

    #[test]
    fn groups_cut_distinct_windows_and_skip_duplicates() {
        let texts: Vec<_> = (0..6).map(|i| prompt(i, 50)).collect();
        let g = batch_groups(&texts, 2, &[8, 0]);
        assert_eq!(g.groups.len(), 3);
        let slot0: Vec<_> = g.groups.iter().map(|g| g[0].ids.clone()).collect();
        assert!(slot0.iter().all(|t| t.len() == 9));
        assert!(slot0[0] != slot0[1] && slot0[1] != slot0[2]);
        assert!(g.groups.iter().all(|g| g[1].ids.len() == 50));
        assert_eq!((g.duplicates, g.unused), (0, 0));
        // a repeated text (or cut sequence) is not used twice; a short text stays whole; no cuts: whole
        let mut dup = texts[..2].to_vec();
        dup.insert(1, texts[0].clone());
        dup.push(prompt(9, 4));
        let g = batch_groups(&dup, 2, &[]);
        assert_eq!((g.groups.len(), g.duplicates, g.unused), (1, 1, 1));
        assert_eq!(batch_groups(&texts, 3, &[]).groups[0][0].ids.len(), 50);
        // the window stays inside the text
        let one = cut_text(&texts[0], 7, 8);
        assert!(texts[0].ids.windows(9).any(|w| w == one.ids));
    }

    /// Parts of 32 rows or more keep their path in any pass: controls, byte-equal with their taps. Parts under 32
    /// rows moved to another path are not controls; their scores are finite and a rerun is bit-identical.
    #[test]
    fn prefill_batch_controls_are_exact() {
        check_prefill_batch_controls_are_exact(2);
    }

    /// Keep grouped-to-unsorted and unsorted control parts. The long tier uses longer continuations.
    #[test]
    fn prefill_batch_path_change_is_repeatable() {
        check_prefill_batch_path_change_is_repeatable(2);
    }

    #[test]
    #[ignore = "check-long: original multi-token NLL replay"]
    fn prefill_batch_on_the_reduced_model_long() {
        check_prefill_batch_controls_are_exact(4);
        check_prefill_batch_path_change_is_repeatable(4);
    }

    fn check_prefill_batch_controls_are_exact(steps: usize) {
        let _g = leo_mlx::test::gpu_lock();
        let m = reduced_model();
        let comm = leo_tp::Identity::new(1, 2);

        let big: Vec<_> = [prompt(0, 41), prompt(1, 61)].into();
        let recs = compare_prefill_batch(&m, &comm, 0, &big, steps).unwrap();
        assert_eq!(recs.len(), 2);
        for r in &recs {
            assert!(r.rec.control && r.taps_equal, "{r:?}");
            assert_eq!((r.members, r.total_rows), (2, 100));
        }
        assert!(batch_controls_equal(&recs));
        assert_eq!(recs[1].part_rows, 60);
        let s = batch_path_summary(&recs).unwrap();
        assert_eq!(s["code"]["controls_equal"], json!([2, 2]));
        assert_eq!(s["code"]["controls_taps_equal"], json!([2, 2]));
        assert_eq!(s["code"]["gate"], Value::Null);
    }

    fn check_prefill_batch_path_change_is_repeatable(steps: usize) {
        let _g = leo_mlx::test::gpu_lock();
        let m = reduced_model();
        let comm = leo_tp::Identity::new(1, 2);

        // 6 + 21 rows: the pass (27 rows) is unsorted; the 6-row part's own path is grouped
        let small = batch_groups(&[prompt(2, 40), prompt(3, 40)], 2, &[6, 21])
            .groups
            .remove(0);
        let a = compare_prefill_batch(&m, &comm, 0, &small, steps).unwrap();
        let b = compare_prefill_batch(&m, &comm, 1, &small, steps).unwrap();
        assert_eq!(
            (a[0].part_rows, a[1].part_rows, a[0].total_rows),
            (6, 21, 27)
        );
        assert!(!a[0].rec.control && a[0].rec.own_path != a[0].rec.path);
        for r in &a {
            assert!(r.taps_rel_l2.is_finite() && r.rec.cmp.logits_rel_l2.is_finite());
        }
        let s = batch_path_summary(&a).unwrap();
        assert!(s["code"]["dnll_ci95_texts"].is_array());
        let bk = &s["code"]["buckets"];
        assert_eq!(bk["grouped->unsorted"]["prompts"], 1);
        assert_eq!(bk["grouped->unsorted"]["distinct"], 1);
        assert!(bk["grouped->unsorted"]["logits_rel_l2_mean"].is_f64());
        assert_eq!(bk["unsorted->unsorted"]["controls_equal"], json!([1, 1]));
        assert_eq!(
            batch_path_digest(&a).unwrap(),
            batch_path_digest(&b).unwrap(),
            "bits and the digest (without the rank) repeat"
        );
        assert!(compare_prefill_batch(&m, &comm, 0, &small[..1], steps).is_err());
    }

    /// Generate and score both continuations on the reduced model. The controls stay byte-identical;
    /// the short comparison is finite and reproducible.
    #[test]
    fn prefill_own_path_is_exact() {
        check_prefill_own_path_is_exact(2);
    }

    /// Keep the non-control native prefill and its repeated digest. The long tier scores more tokens.
    #[test]
    fn prefill_native_path_is_repeatable() {
        check_prefill_native_path_is_repeatable(1);
    }

    #[test]
    #[ignore = "check-long: original multi-token NLL replay"]
    fn prefill_path_on_the_reduced_model_long() {
        check_prefill_own_path_is_exact(6);
        check_prefill_native_path_is_repeatable(6);
    }

    fn check_prefill_own_path_is_exact(steps: usize) {
        let _g = leo_mlx::test::gpu_lock();
        let m = reduced_model();
        let comm = leo_tp::Identity::new(1, 2);
        let ids = |n: u32| -> Vec<u32> { (0..n).map(|i| 5 + (i * 7) % 90).collect() };
        let c = compare_prefill_path(&m, &comm, &ids(181), steps, Variant::Own).unwrap();
        assert!(c.byte_equal(), "{c:?}");
        assert_eq!(c.layer_rel_l2.len(), m.cfg.n_layers());
        assert!(c.layer_rel_l2.iter().all(|&x| x == 0.0));
        assert!(c.layer_bytes_equal.iter().all(|&x| x == 1.0));
        assert_eq!(c.logits_rel_l2, 0.0);
        assert!(c.top1_equal);
        for direction in [&c.from_old, &c.from_new] {
            assert!((1..=steps).contains(&direction.tokens.len()));
            assert_eq!(direction.delta().unwrap().0, 0.0);
        }
    }

    fn check_prefill_native_path_is_repeatable(steps: usize) {
        let _g = leo_mlx::test::gpu_lock();
        let m = reduced_model();
        let comm = leo_tp::Identity::new(1, 2);
        let ids = |n: u32| -> Vec<u32> { (0..n).map(|i| 5 + (i * 7) % 90).collect() };

        let short = ids(101);
        let a = compare_prefill_path(&m, &comm, &short, steps, Variant::Native).unwrap();
        for direction in [&a.from_old, &a.from_new] {
            let (delta, n) = direction.delta().unwrap();
            assert!(delta.is_finite() && (1..=steps).contains(&n));
        }
        let nums = a.layer_rel_l2.iter().chain(&a.layer_bytes_equal);
        assert!(nums.chain([&a.logits_rel_l2]).all(|x| x.is_finite()));
        let b = compare_prefill_path(&m, &comm, &short, steps, Variant::Native).unwrap();
        assert_eq!(
            (&a.cache_digest_old, &a.cache_digest_new),
            (&b.cache_digest_old, &b.cache_digest_new)
        );
        assert_eq!((a.from_old, a.from_new), (b.from_old, b.from_new));
    }
}
