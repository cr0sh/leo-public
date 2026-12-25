//! DSpark through leo-rank on one Mac (GPU): the reduced target (rank 1 of 2 with its whole head, as the dspark
//! references' one-Mac setup), the real test-draft draft stages (rank 1's split), `Identity::new(0, 1)` for both;
//! from the refs bundle's s1 post-prefill cache.
//! - Teacher forcing through the verify at R = 2, 3, 4 gives plain decode's (`teacher_force`) logprob bits and cache;
//!   R = 5, 6 (the wide tiles) score every target and end at the same offset; `bench --nll-jsonl`'s two passes
//!   (`nll::forced`) are those, from clones of one cache that stays unchanged.
//! - `RankModel`'s speculative path (`spec_generate`: `spec_start` + `spec_step`, as the engine runs it) at d1
//!   gives plain greedy's tokens; `max_emit` and stop tokens cut a cycle; two d5 runs (the ranks' calls) are
//!   bit-identical in tokens, logprobs and cycles.
//! - Serving's `--decode` modes (`decode_model`): plain has no speculative path, d1 and d5 have one with no
//!   bias, a depth outside the draft's block and DSpark without the draft fail; a DSpark model's prefill (with tap
//!   capture) leaves the cache and the plain decode logits a plain model's prefill leaves (so `--decode plain`'s
//!   sampled requests are unchanged); `decode_model` builds the fixture's d5 model; serving's d5 decode (no bias, EOS
//!   a stop token; `bench --identity-config d5`'s) from a fresh prefill's taps ends at its first EOS and reruns
//!   bit-identically. A fresh prefill runs on `WholeHead` (rank 1 of 2), its decode on `Identity::new(0, 1)`.
//! - Serving's d5 on a sampled request (`spec_start` with sampled params): same seed bit-identical, another seed
//!   other tokens, every token in plain decode's top_p nucleus and its logprob the model's.
//! - Plain sampled decode on the engine path (`RankModel`'s `sample_lazy` with the lookahead, one uniform per
//!   step): the same seed bit-identical, another seed other tokens, bench's `lookahead` the same tokens and
//!   logprob bits; every token in the nucleus, drawn where the host rule (`sample_at`) puts its uniform, its
//!   logprob the model's.
//! - Interleaving through the engine: d5 requests, greedy and sampled, three at once and taking turns (no batching),
//!   report the tokens, logprob bits and final caches of the same requests run one at a time; plain ones two at once,
//!   in batched steps of 2 rows (the rows kernels: each row the single step's bits on this model), the same.
//! - `RankModel::decode_batch` at B = 2 (from each row's previous pick): each row's pick (token, logprob bits, finite
//!   check), greedy and sampled at the same uniforms, and its cache are the single path's.
//! - Batched DSpark (`dspark_batch_from` 2): a request alone for its whole life is `spec_generate` bit for bit
//!   (tokens, logprob bits, cycle records); requests sharing batched cycles (greedy, sampled, a stop id; joining,
//!   cancelled, the group shrinking to one) report what a direct `Cycle::step` / `Cycle::step_batch` driver of the
//!   same ticks gives them (tokens, logprob bits, cycle records, final cache digest and position), a rerun is
//!   bit-identical, and a cancelled request's cache ends at a cycle boundary.
//!
//! Missing data fails.

use std::collections::HashMap;
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use leo_engine::control::{self, Conn, Recv, Tick, Work};
use leo_engine::pacer::Energy;
use leo_engine::timeline::TickTrace;
use leo_engine::vision::{ImageSpan, ImageSpans};
use leo_engine::{
    Ahead, Control, EngineHandle, Event, FinishReason, Hello, Hit, Logits, PrefillPace,
    PrefixCache, Request, RowPick, SamplingParams, SpecRow, StepModel,
};
use leo_model::dspark::draft::Draft;
use leo_model::dspark::{Cycle, CycleRecord, CycleStream, Emitted, Limits, Sampling};
use leo_model::fixtures::{Bundle, WholeHead, bundle};
use leo_model::{Cache, Model};
use leo_rank::nll;
use leo_rank::rank::{
    DSpark, EOS_BIAS, GpuLogits, LazyPick, Mode, PickRule, RankCache, RankModel, RankSpec, SpecRun,
    decode_model, decode_params, greedy_lookahead, lookahead, spec_generate,
};
use leo_rank::scoring::{teacher_force, verify_force};
use leo_tp::{Collective, Identity};

fn whole_head() -> WholeHead {
    WholeHead(Identity::new(1, 2))
}

/// The reduced target (rank 1 of 2, whole head) and the test-draft draft; loaded once. Take `gpu_lock()` first.
fn setup() -> MutexGuard<'static, (Model, Draft)> {
    static S: OnceLock<Mutex<(Model, Draft)>> = OnceLock::new();
    S.get_or_init(|| {
        let ddir = leo_paths::test_draft();
        leo_mlx::test::require_weights(&ddir);
        let common::Fixture { m, d, .. } = common::target_and_draft(&ddir);
        Mutex::new((m, d))
    })
    .lock()
    .unwrap_or_else(|e| e.into_inner())
}

fn s1_tokens(refs: &Bundle) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(refs.file("s1/tokens.json")).unwrap()).unwrap()
}

fn u32s(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Retains the narrow/wide boundary (R = 2 through 6), a lone unscored tail, both NLL
/// passes, exact narrow rows/cache and wide score validity. The long tier runs all 12 scores.
#[test]
fn verify_teacher_forcing_matches_decode_below_the_wide_tiles() {
    check_verify_teacher_forcing_matches_decode_below_the_wide_tiles(6);
}

#[test]
#[ignore = "check-long: full R = 2 through 6 matrix and 12 scored targets"]
fn verify_teacher_forcing_matches_decode_below_the_wide_tiles_long() {
    check_verify_teacher_forcing_matches_decode_below_the_wide_tiles(12);
}

fn check_verify_teacher_forcing_matches_decode_below_the_wide_tiles(scored: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let m = &s.0;
    let comm = Identity::new(0, 1);
    let refs = bundle("refs");
    let prefill = refs.file("s1/prefill.safetensors");
    let tokens = s1_tokens(&refs);
    // One more input than targets: blocks of 2 and 6 end in a lone unscored decode step.
    let inputs = &u32s(&tokens["decode_input_ids"])[..=scored];
    let targets = &u32s(&tokens["output_ids"])[..scored];

    let start = Cache::load(&prefill, m).unwrap();
    let mut plain = start.clone();
    let want = teacher_force(m, &comm, &mut plain, inputs, targets).unwrap();

    // Below the wide tiles (R < 5) the verify rows are the decode rows: the same bits and cache.
    for r in 2..=4 {
        let mut cache = start.clone();
        let got = verify_force(m, &comm, &mut cache, inputs, targets, r).unwrap();
        assert_eq!(bits(&got), bits(&want), "R = {r} logprobs");
        assert_eq!(cache.digest(), plain.digest(), "R = {r} cache");
    }
    // From R = 5 the wide tiles reorder the sums (allowed; the reduced random model amplifies the
    // difference): every target scored, the cache at the same offset.
    for r in [5, 6] {
        let mut cache = start.clone();
        let got = verify_force(m, &comm, &mut cache, inputs, targets, r).unwrap();
        assert_eq!(got.len(), want.len());
        assert!(
            got.iter().all(|x| x.is_finite() && *x <= 0.0),
            "R = {r}: {got:?}"
        );
        assert_eq!(cache.layers[0].offset, plain.layers[0].offset, "R = {r}");
    }
    // bench --nll-jsonl's two passes from one prefilled cache (each on its own clone, the cache untouched): the
    // plain pass is teacher_force's, the verify pass verify_force's, R = 2 the same bits as plain.

    let digest = start.digest();
    for r in [2, 6] {
        let (p, v) = nll::forced(m, &comm, &start, inputs[0], targets, r).unwrap();
        assert_eq!(bits(&p), bits(&want), "NLL plain pass (R = {r})");
        let mut cache = start.clone();
        let direct = verify_force(m, &comm, &mut cache, &inputs[..scored], targets, r).unwrap();
        assert_eq!(bits(&v), bits(&direct), "NLL verify pass R = {r}");
        if r == 2 {
            assert_eq!(bits(&v), bits(&want));
        }
    }
    assert_eq!(
        start.digest(),
        digest,
        "the prefilled cache is left unchanged"
    );
    assert!(nll::forced(m, &comm, &start, inputs[0], &[], 6).is_err());

    let mut cache = start.clone();
    assert!(verify_force(m, &comm, &mut cache, inputs, targets, 1).is_err());
}

/// `bench --nll-verify-rows`'s batched pass (`nll::verify_batch_force`): one text alone in blocks of 4 rows (one
/// stream: the single-stream verify) gives `verify_force`'s logprob bits and cache; three texts in ragged blocks of
/// 2, 4 and 6 rows from clones of one cache score every target, finite, and leave each cache at its text's end.
#[test]
fn batched_verify_teacher_forcing_scores_every_text() {
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let m = &s.0;
    let comm = Identity::new(0, 1);
    let refs = bundle("refs");
    let prefill = refs.file("s1/prefill.safetensors");
    let tokens = s1_tokens(&refs);
    let inputs = u32s(&tokens["decode_input_ids"])[..12].to_vec();
    let targets = u32s(&tokens["output_ids"])[..12].to_vec();

    let mut alone = Cache::load(&prefill, m).unwrap();
    let want = verify_force(m, &comm, &mut alone, &inputs, &targets, 4).unwrap();
    let mut one = vec![Cache::load(&prefill, m).unwrap()];
    let got = nll::verify_batch_force(
        m,
        &comm,
        &mut one,
        std::slice::from_ref(&inputs),
        std::slice::from_ref(&targets),
        &[4],
    )
    .unwrap();
    assert_eq!(bits(&got[0]), bits(&want), "one text");
    assert_eq!(one[0].digest(), alone.digest(), "one text's cache");

    // Three texts: the same tokens, shifted per text so the blocks differ.
    let texts: Vec<Vec<u32>> = (0..3).map(|i| inputs[i..].to_vec()).collect();
    let scored: Vec<Vec<u32>> = (0..3).map(|i| targets[i..].to_vec()).collect();
    let start = Cache::load(&prefill, m).unwrap();
    let mut caches = vec![start.clone(), start.clone(), start.clone()];
    let got = nll::verify_batch_force(m, &comm, &mut caches, &texts, &scored, &[2, 4, 6]).unwrap();
    for (i, lp) in got.iter().enumerate() {
        assert_eq!(lp.len(), scored[i].len(), "text {i}");
        assert!(
            lp.iter().all(|x| x.is_finite() && *x <= 0.0),
            "text {i}: {lp:?}"
        );
        assert_eq!(
            caches[i].layers[0].offset,
            start.layers[0].offset + texts[i].len() as i32,
            "text {i}"
        );
    }
}

/// A greedy request's parameters ([`spec_generate`]'s, `spec_start`'s).
fn greedy() -> SamplingParams {
    decode_params(0.0, 1.0, 0)
}

/// A speculative decode of `count` tokens at `depth` from s1's snapshot, through `RankModel`.
fn spec(m: &Model, d: &Draft, depth: usize, count: usize, stop: &dyn Fn(u32) -> bool) -> SpecRun {
    let comm = Identity::new(0, 1);
    let refs = bundle("refs");
    let prefill = refs.file("s1/prefill.safetensors");
    let tokens = s1_tokens(&refs);
    let prompt = u32s(&tokens["prompt_ids"]);
    let (last, ctx) = prompt.split_last().unwrap();
    let mut model = RankModel::new(m, &comm)
        .with_dspark(DSpark {
            draft: d,
            depth,
            survival: true,
            biases: vec![(m.cfg.eos_token_id, EOS_BIAS)],
        })
        .unwrap();
    let mut cache = RankCache::snapshot(Cache::load(&prefill, m).unwrap(), ctx).unwrap();
    spec_generate(&mut model, &mut cache, *last, count, stop, &greedy()).unwrap()
}

fn cycles(r: &SpecRun) -> Vec<(usize, usize)> {
    r.cycles.iter().map(|(c, _)| (c.rows, c.accepted)).collect()
}

#[test]
#[ignore = "check-long: 40-token d1 and d5 reruns with stop and max-emit cases"]
fn speculative_decode_runs_the_engine_path_long() {
    const N: usize = 40;
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    let comm = Identity::new(0, 1);
    let refs = bundle("refs");
    let prefill = refs.file("s1/prefill.safetensors");
    let tokens = s1_tokens(&refs);
    let prompt = u32s(&tokens["prompt_ids"]);
    let mut cache = Cache::load(&prefill, m).unwrap();
    let mut plain = vec![];
    greedy_lookahead(
        m,
        &comm,
        &mut cache,
        *prompt.last().unwrap(),
        N,
        Some(m.cfg.eos_token_id),
        |t, _| {
            plain.push(t);
            true
        },
    )
    .unwrap();
    let never = |_: u32| false;

    let d1 = spec(m, d, 1, N, &never);
    assert_eq!(d1.tokens, plain, "d1 tokens");
    assert!(d1.cycles.iter().all(|(c, _)| c.rows == 2));
    let d5 = spec(m, d, 5, N, &never);
    // the activation's two tokens are plain decode steps
    assert_eq!(d5.tokens[..2], plain[..2], "d5 activation tokens");
    for r in [&d1, &d5] {
        assert_eq!(r.logprobs.len(), N);
        assert_eq!(r.stamps.len(), N);
        // the activation emits 2, every cycle accepted + 1
        let emitted: usize = r.cycles.iter().map(|(c, _)| c.accepted + 1).sum();
        assert_eq!(emitted + 2, N);
        assert!(r.cycles.iter().all(|(c, _)| (2..=6).contains(&c.rows)));
    }
    // a rerun (the other rank's calls) is bit-identical
    let d5_again = spec(m, d, 5, N, &never);
    assert_eq!(d5_again.tokens, d5.tokens);
    assert_eq!(
        bits(&d5_again.logprobs),
        bits(&d5.logprobs),
        "d5 rerun logprobs"
    );
    assert_eq!(cycles(&d5_again), cycles(&d5), "d5 rerun cycles");

    // max_emit: exactly the count (only the last cycle is cut, the ones before run alike); a stop token ends the
    // decode with it.
    for n in [1, 2, 3, 7] {
        assert_eq!(
            spec(m, d, 5, n, &never).tokens,
            d5.tokens[..n],
            "{n} tokens"
        );
    }
    let t = d5.tokens[9];
    let first = d5.tokens.iter().position(|&x| x == t).unwrap();
    let stopped = spec(m, d, 5, N, &|x| x == t);
    assert_eq!(stopped.tokens, d5.tokens[..=first]);
}

/// Serving's default, as `serve` builds it.
const DEFAULT: Mode = leo_rank::rank::DEFAULT_SERVE_MODE;

/// s1's prompt: the tokens before its last, and its last.
fn s1_prompt() -> (Vec<u32>, u32) {
    let tokens = s1_tokens(&bundle("refs"));
    let mut prompt = u32s(&tokens["prompt_ids"]);
    let last = prompt.pop().unwrap();
    (prompt, last)
}

#[test]
fn decode_model_builds_each_serving_mode() {
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    let comm = Identity::new(0, 1);
    let prefill = bundle("refs").file("s1/prefill.safetensors");
    let (ctx, last) = s1_prompt();
    let snapshot = || RankCache::snapshot(Cache::load(&prefill, m).unwrap(), &ctx).unwrap();
    let greedy = greedy();

    let mut plain = decode_model(m, &comm, Some(d), Mode::Plain, &[]).unwrap();
    assert!(plain.dspark.is_none());
    assert!(
        plain
            .spec_start(last, &mut snapshot(), &greedy)
            .unwrap()
            .is_none()
    );
    assert!(decode_model(m, &comm, None, Mode::Plain, &[]).is_ok());
    for k in [1, 5] {
        let mut x = decode_model(m, &comm, Some(d), Mode::DSpark(k), &[]).unwrap();
        let ds = x.dspark.as_ref().unwrap();
        assert_eq!(ds.depth, k);
        assert!(ds.biases.is_empty(), "serving: no logit bias");
        assert!(
            x.spec_start(last, &mut snapshot(), &greedy)
                .unwrap()
                .is_some(),
            "d{k}"
        );
    }
    let max = d.dc.dspark_block_size;
    assert!(max >= 5, "the draft's block holds d5");
    for k in [0, max + 1] {
        assert!(
            decode_model(m, &comm, Some(d), Mode::DSpark(k), &[]).is_err(),
            "d{k}"
        );
    }
    let e = decode_model(m, &comm, None, Mode::DSpark(5), &[])
        .err()
        .unwrap();
    assert!(format!("{e:#}").contains("draft"), "{e:#}");
}

#[test]
fn dspark_prefill_leaves_plain_decode_unchanged() {
    const STEPS: usize = 4;
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    // The prefill takes its head split from the collective's size, decode its logits from the whole head: one
    // collective each, as the references' caches were made (see `WholeHead`).
    let pcomm = whole_head();
    let comm = Identity::new(0, 1);
    let (ctx, last) = s1_prompt();
    let mut pc = RankCache::new(m.new_cache());
    decode_model(m, &pcomm, Some(d), Mode::Plain, &[])
        .unwrap()
        .prefill(&ctx, &mut pc)
        .unwrap();
    let mut dc = RankCache::new(m.new_cache());
    decode_model(m, &pcomm, Some(d), DEFAULT, &[])
        .unwrap()
        .prefill(&ctx, &mut dc)
        .unwrap();
    assert!(pc.prompt_taps.is_empty());
    assert!(
        !dc.prompt_taps.is_empty(),
        "the DSpark prefill records taps"
    );
    assert_eq!(pc.prefilled, dc.prefilled);
    assert_eq!(pc.cache.digest(), dc.cache.digest(), "prefilled cache");
    // The engine's sampled path: `decode` steps on the prefilled cache, each mode's model.
    let mut plain = decode_model(m, &comm, Some(d), Mode::Plain, &[]).unwrap();
    let mut ds = decode_model(m, &comm, Some(d), DEFAULT, &[]).unwrap();
    let mut input = last;
    for step in 0..STEPS {
        let a = plain.decode(input, &mut pc).unwrap();
        let b = ds.decode(input, &mut dc).unwrap();
        assert_eq!(
            bits(&a.0.to_vec::<f32>().unwrap()),
            bits(&b.0.to_vec::<f32>().unwrap()),
            "step {step} logits"
        );
        input = a.greedy().unwrap().0;
    }
    assert_eq!(pc.cache.digest(), dc.cache.digest(), "decoded cache");
}

#[test]
#[ignore = "check-long: 40-token greedy fixture and fresh-prefill serving replays"]
fn serving_and_identity_dspark_decode_the_engine_path_long() {
    const N: usize = 40;
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    let comm = Identity::new(0, 1);
    let eos = m.cfg.eos_token_id;
    let never = |_: u32| false;

    // decode_model at d5 with bench's bias is the fixture's model, bit for bit.
    let want = spec(m, d, 5, N, &never);
    let prefill = bundle("refs").file("s1/prefill.safetensors");
    let (ctx, last) = s1_prompt();
    let mut model = decode_model(m, &comm, Some(d), DEFAULT, &[(eos, EOS_BIAS)]).unwrap();
    let mut cache = RankCache::snapshot(Cache::load(&prefill, m).unwrap(), &ctx).unwrap();
    let got = spec_generate(&mut model, &mut cache, last, N, &never, &greedy()).unwrap();
    assert_eq!(got.tokens, want.tokens);
    assert_eq!(bits(&got.logprobs), bits(&want.logprobs));
    assert_eq!(cycles(&got), cycles(&want));

    // Serving's d5 (and `bench --identity-config d5`'s decode): no bias, EOS a stop token, from a fresh prefill
    // whose taps prime the draft (prefill and decode on their own collectives, as above).
    let pcomm = whole_head();
    let fresh = || {
        let mut c = RankCache::new(m.new_cache());
        decode_model(m, &pcomm, Some(d), DEFAULT, &[])
            .unwrap()
            .prefill(&ctx, &mut c)
            .unwrap();
        assert!(!c.prompt_taps.is_empty());
        c
    };
    let mut model = decode_model(m, &comm, Some(d), DEFAULT, &[]).unwrap();
    let stop = |t: u32| t == eos;
    let g = spec_generate(&mut model, &mut fresh(), last, N, &stop, &greedy()).unwrap();
    let first_eos = g.tokens.iter().position(|&t| t == eos);
    assert!(
        first_eos.is_none_or(|i| i + 1 == g.tokens.len()),
        "ends at its first EOS"
    );
    assert!(first_eos.is_some() || g.tokens.len() == N);
    // A twin run (the other rank's calls) is bit-identical.
    let again = spec_generate(&mut model, &mut fresh(), last, N, &stop, &greedy()).unwrap();
    assert_eq!(again.tokens, g.tokens);
    assert_eq!(bits(&again.logprobs), bits(&g.logprobs));
    assert_eq!(cycles(&again), cycles(&g));
}

/// Serving's d5 on a sampled request (`spec_start` with sampled params, as the engine): `N` tokens, the activation's
/// two then accepted + 1 per cycle; the same seed reruns bit-identically (the other rank's calls), another seed
/// draws other tokens; every token up to the first verify of 3 rows or more lies in plain sampling's top_p nucleus of
/// plain decode's logits at its position, and its logprob is the model's there (`logit − logsumexp`, not tempered).
/// From 3 rows on a sampled verify runs on the wide tiles, which on random weights leave plain decode's logits
/// (`dspark::tests::alone::logprobs_are_the_targets` in leo-model follows them).
/// Greedy and sampled are also compared through the single-stream engine test; this retains the
/// sampled d5 activation and verify path against the plain nucleus and logprob reference.
#[test]
fn serving_d5_samples_on_the_engine_path() {
    check_serving_d5_samples_on_the_engine_path(4);
}

#[test]
#[ignore = "check-long: 40-token sampled DSpark replay and teacher forcing"]
fn serving_d5_samples_on_the_engine_path_long() {
    check_serving_d5_samples_on_the_engine_path(40);
}

fn check_serving_d5_samples_on_the_engine_path(n: usize) {
    const TOP_P: f32 = 0.95;
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    let comm = Identity::new(0, 1);
    let prefill = bundle("refs").file("s1/prefill.safetensors");
    let (ctx, last) = s1_prompt();
    let snapshot = || RankCache::snapshot(Cache::load(&prefill, m).unwrap(), &ctx).unwrap();
    let never = |_: u32| false;
    let mut model = decode_model(m, &comm, Some(d), DEFAULT, &[]).unwrap();
    let mut run = |seed| {
        let p = decode_params(1.0, TOP_P, seed);
        spec_generate(&mut model, &mut snapshot(), last, n, &never, &p).unwrap()
    };
    let a = run(1234);
    assert_eq!((a.tokens.len(), a.logprobs.len()), (n, n));
    let emitted: usize = a.cycles.iter().map(|(c, _)| c.accepted + 1).sum();
    assert_eq!(emitted + 2, n);
    let again = run(1234);
    assert_eq!(again.tokens, a.tokens, "same seed: tokens");
    assert_eq!(
        bits(&again.logprobs),
        bits(&a.logprobs),
        "same seed: logprobs"
    );
    assert_eq!(cycles(&again), cycles(&a), "same seed: cycles");
    assert_ne!(run(1235).tokens, a.tokens, "another seed");

    let narrow = a.cycles.iter().take_while(|(c, _)| c.rows <= 2);
    let compared = 2 + narrow.map(|(c, _)| c.accepted + 1).sum::<usize>();
    assert!(
        compared > 2,
        "no verified token to compare: {:?}",
        cycles(&a)
    );
    // Plain decode teacher-forced along the sampled tokens: each one's nucleus and logprob.
    let mut plain = decode_model(m, &comm, Some(d), Mode::Plain, &[]).unwrap();
    let mut cache = snapshot();
    let mut input = last;
    for (i, (&t, &lp)) in (a.tokens.iter().zip(&a.logprobs).enumerate()).take(compared) {
        let l = plain
            .decode(input, &mut cache)
            .unwrap()
            .0
            .to_vec::<f32>()
            .unwrap();
        let lse = leo_engine::sampling::logsumexp(&l);
        let want = (l[t as usize] as f64 - lse) as f32;
        assert!(
            (lp - want).abs() < 1e-3,
            "token {i}: logprob {lp}, plain {want}"
        );
        // The mass of the tokens ranked above t (temperature 1) is below top_p: t is in the nucleus.
        let above: f64 = l
            .iter()
            .enumerate()
            .filter(|&(j, &x)| x > l[t as usize] || (x == l[t as usize] && j < t as usize))
            .map(|(_, &x)| (x as f64 - lse).exp())
            .sum();
        assert!(above < TOP_P as f64 + 1e-4, "token {i}: mass above {above}");
        input = t;
    }
}

/// s1's post-prefill cache as a prefix cache: every request's whole context is restored from the snapshot, so the
/// engine decodes on `Identity::new(0, 1)` as the tests above (a fresh prefill needs `WholeHead`).
struct Snapshot<'a>(&'a Model);

impl PrefixCache<RankCache> for Snapshot<'_> {
    fn plan(&mut self, ctx: &[u32], _images: &[ImageSpan]) -> anyhow::Result<u32> {
        Ok(ctx.len() as u32)
    }
    fn restore(
        &mut self,
        _id: u64,
        ctx: &[u32],
        _images: &[ImageSpan],
        planned: u32,
    ) -> anyhow::Result<Option<Hit<RankCache>>> {
        let prefill = bundle("refs").file("s1/prefill.safetensors");
        let cache = RankCache::snapshot(Cache::load(&prefill, self.0)?, ctx)?;
        Ok(Some(Hit {
            tokens: planned as usize,
            cache,
        }))
    }
    fn insert(
        &mut self,
        _id: u64,
        _ctx: &[u32],
        _images: &[ImageSpan],
        _c: &RankCache,
    ) -> anyhow::Result<()> {
        Ok(())
    }
}

/// What one engine run reported: per request (token, logprob bits) and how it ended, and every control message
/// rank 0 sent.
type EngineRun = (Vec<(Vec<(u32, Option<u32>)>, Event)>, Vec<Control>);

/// `reqs` through rank 0's engine (`run_leader`) on `model` and `prefix`, up to `cap` at once, DSpark sequences
/// sharing cycles from `spec_from` (`Inbox::with_dspark_batching`; `usize::MAX`: they take turns), under the
/// throttle source's target `watts` and a constant GPU power of 300 W, as serving runs it: the requests are queued
/// first, then the engine serves them and stops; a stand-in rank 1 answers the Hello and records the control
/// messages (with a one-Mac collective rank 0 never waits on it).
fn engine_run<M: StepModel<Cache = RankCache>>(
    model: M,
    prefix: &mut impl PrefixCache<RankCache>,
    reqs: &[Request],
    watts: Option<u16>,
    cap: usize,
    spec_from: usize,
) -> EngineRun {
    engine_run_with_inbox(model, prefix, reqs, cap, |inbox| {
        // A constant 300 W: the cumulative energy over the whole 1 s windows elapsed.
        let t0 = std::time::Instant::now();
        inbox
            .with_dspark_batching(spec_from)
            .with_throttle(Box::new(move || watts))
            .with_power(Box::new(move || {
                let secs = t0.elapsed().as_secs_f64().floor();
                Some(Energy {
                    joules: 300.0 * secs,
                    secs,
                })
            }))
    })
}

fn engine_run_with_inbox<M: StepModel<Cache = RankCache>>(
    model: M,
    prefix: &mut impl PrefixCache<RankCache>,
    reqs: &[Request],
    cap: usize,
    config: impl FnOnce(leo_engine::Inbox) -> leo_engine::Inbox,
) -> EngineRun {
    let (events, sent, _) = engine_run_full(model, prefix, reqs, cap, config);
    (events, sent)
}

/// Each request's per-token top logprob alternatives (`Event::Token`'s `top`), in token order.
type Tops = Vec<Vec<Vec<(u32, f32)>>>;

/// [`engine_run_with_inbox`] with the requests' top alternatives.
fn engine_run_full<M: StepModel<Cache = RankCache>>(
    mut model: M,
    prefix: &mut impl PrefixCache<RankCache>,
    reqs: &[Request],
    cap: usize,
    config: impl FnOnce(leo_engine::Inbox) -> leo_engine::Inbox,
) -> (Vec<Got>, Vec<Control>, Tops) {
    let hello = Hello::new([1; 32], [2; 32], "throttle-test");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let theirs = hello.clone();
    let follower = std::thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        let mut conn = Conn::new(s).unwrap();
        control::hello_follower(&mut conn, &theirs).unwrap();
        let mut got = vec![];
        while let Recv::Msg(c) = common::recv(&mut conn) {
            let end = c == Control::Shutdown;
            got.push(c);
            if end {
                break;
            }
        }
        got
    });
    let (handle, inbox) = common::open_channel(cap);
    let inbox = config(inbox);
    let mut rxs: Vec<_> = reqs.iter().map(|r| handle.submit(r.clone())).collect();
    drop(handle);
    let ctl = TcpStream::connect(addr).unwrap();
    leo_engine::run_leader(&mut model, prefix, ctl, &hello, inbox).unwrap();
    let sent = follower.join().unwrap();
    let mut tops: Tops = vec![];
    let events = rxs
        .iter_mut()
        .map(|rx| {
            let mut tokens = vec![];
            let mut lists = vec![];
            loop {
                match rx.try_recv().expect("the request ended") {
                    Event::Token {
                        token,
                        logprob,
                        top,
                        ..
                    } => {
                        tokens.push((token, logprob.map(f32::to_bits)));
                        lists.push(top);
                    }
                    end => {
                        tops.push(lists);
                        return (tokens, end);
                    }
                }
            }
        })
        .collect();
    (events, sent, tops)
}

/// One rank's real paced prefill still gives unpaced cache and tap bits. Decode across
/// throttle windows is checked separately in the long tier.
#[test]
fn paced_prefill_keeps_cache_and_tap_bits() {
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (ctx, _) = s1_prompt();
    check_paced_prefill(&s.0, &s.1, &ctx);
}

fn check_paced_prefill(m: &Model, d: &Draft, ctx: &[u32]) {
    // The prefill never runs the head: rank 1 of 2 on `Identity` (whose gathers hold its own row at its place, as
    // the pace agreement reads them).
    let pcomm = Identity::new(1, 2);
    let prefilled = |paced: bool| {
        let mut model = decode_model(m, &pcomm, Some(d), DEFAULT, &[]).unwrap();
        model.set_pace(paced.then(|| PrefillPace {
            watts: 100,
            gap: Arc::new(|busy| busy),
        }));
        let mut c = RankCache::new(m.new_cache());
        model.prefill(ctx, &mut c).unwrap();
        let taps: Vec<_> = c
            .prompt_taps
            .iter()
            .map(|(at, t)| (*at, t.to_vec::<half::bf16>().unwrap()))
            .collect();
        (c.cache.digest(), taps)
    };
    assert_eq!(prefilled(true), prefilled(false), "the paced prefill");
}

/// Requests throttled hard (300 W measured against a 100 W target) report the tokens and logprob bits of
/// unthrottled ones through the engine, with the real `RankModel` (its `sync`: `leo_mlx::synchronize`; real rests):
/// plain greedy and sampled, DSpark d5 greedy and sampled, from s1's snapshot, long enough for the controller to see
/// whole power windows. Rank 0 sends the target in the admissions and nonzero gaps in its ticks once it has measured;
/// unthrottled, gaps of 0. A fresh prefill of s1's prompt
/// paced (`set_pace`, so `with_prefill_pace` with its all_gather agreement and rests) leaves the unthrottled cache
/// and taps.
#[test]
#[ignore = "check-long: end-to-end decode through real throttle and rest windows"]
fn throttled_requests_decode_the_unthrottled_tokens_long() {
    const N: u32 = 120;
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    let comm = Identity::new(0, 1);
    let (ctx, last) = s1_prompt();
    check_paced_prefill(m, d, &ctx);
    let mut prompt = ctx.clone();
    prompt.push(last);
    let request = |id, temperature| Request {
        id,
        prompt: prompt.clone(),
        params: SamplingParams {
            max_tokens: N,
            logprobs: true,
            ignore_eos: true,
            ..decode_params(temperature, 0.95, 77)
        },
        priority: 0,
    };
    let reqs = [request(1, 0.0), request(2, 1.0)];
    for mode in [Mode::Plain, DEFAULT] {
        let run = |watts| {
            let model = decode_model(m, &comm, Some(d), mode, &[]).unwrap();
            let model = model.with_idle_memory(0, None, 0);
            engine_run(model, &mut Snapshot(m), &reqs, watts, 1, usize::MAX)
        };
        let (free, free_sent) = run(None);
        let (paced, paced_sent) = run(Some(100));
        for (i, (tokens, end)) in free.iter().enumerate() {
            assert_eq!(tokens.len(), N as usize, "{mode} request {i}");
            assert!(
                matches!(
                    end,
                    Event::Done {
                        reason: FinishReason::Length,
                        ..
                    }
                ),
                "{end:?}"
            );
        }
        assert_eq!(
            paced, free,
            "{mode}: the throttle changed the tokens or logprobs"
        );
        let gaps = |sent: &[Control]| -> Vec<u32> {
            sent.iter()
                .filter_map(|c| match c {
                    Control::Tick(t) => Some(t.gap_us),
                    _ => None,
                })
                .collect()
        };
        let targets = |sent: &[Control]| -> Vec<Option<u16>> {
            sent.iter()
                .flat_map(|c| match c {
                    Control::Tick(t) => t.admit.iter().map(|a| a.throttle.watts).collect(),
                    _ => vec![],
                })
                .collect()
        };
        assert_eq!(targets(&free_sent), [None, None]);
        assert_eq!(targets(&paced_sent), [Some(100), Some(100)]);
        assert!(gaps(&free_sent).iter().all(|&g| g == 0));
        let g = gaps(&paced_sent);
        let rests = g.iter().filter(|&&g| g > 0).count();
        println!("{mode}: {} Go, {rests} with a rest, gaps {g:?}", g.len());
        assert!(rests > 0, "{mode}: no rest: {g:?}");
    }
}

/// [`Snapshot`], also recording the digest and position of every request's final cache at its insert.
struct Digests<P>(P, Finals);

/// Per request: its final cache's digest and position.
type Finals = HashMap<u64, ([u8; 32], usize)>;

impl<P: PrefixCache<RankCache>> PrefixCache<RankCache> for Digests<P> {
    fn plan(&mut self, ctx: &[u32], images: &[ImageSpan]) -> anyhow::Result<u32> {
        self.0.plan(ctx, images)
    }
    fn restore(
        &mut self,
        id: u64,
        ctx: &[u32],
        images: &[ImageSpan],
        planned: u32,
    ) -> anyhow::Result<Option<Hit<RankCache>>> {
        self.0.restore(id, ctx, images, planned)
    }
    fn insert(
        &mut self,
        id: u64,
        _ctx: &[u32],
        _images: &[ImageSpan],
        c: &RankCache,
    ) -> anyhow::Result<()> {
        self.1.insert(id, (c.cache.digest(), c.position().unwrap()));
        Ok(())
    }
}

/// Requests run interleaved through the engine report the tokens and logprob bits they report run one at a time, and
/// leave the same final caches, from s1's snapshot, greedy and sampled (two seeds): d5 three at once taking turns
/// (one DSpark cycle per tick, no batching), plain two at once in batched steps of 2 rows.
#[test]
#[ignore = "check-long: full plain and speculative interleaving matrix"]
fn interleaved_requests_decode_as_alone_long() {
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    let comm = Identity::new(0, 1);
    let (ctx, last) = s1_prompt();
    let mut prompt = ctx.clone();
    prompt.push(last);
    let request = |id, temperature, seed, max_tokens| Request {
        id,
        prompt: prompt.clone(),
        params: SamplingParams {
            max_tokens,
            logprobs: true,
            ignore_eos: true,
            ..decode_params(temperature, 0.95, seed)
        },
        priority: 0,
    };
    let reqs = [
        request(1, 0.0, 0, 40),
        request(2, 1.0, 77, 30),
        request(3, 1.0, 78, 50),
    ];
    for (mode, cap) in [(Mode::Plain, 2), (DEFAULT, reqs.len())] {
        let run = |cap| {
            let model = decode_model(m, &comm, Some(d), mode, &[]).unwrap();
            let model = model.with_idle_memory(0, None, 0);
            let mut prefix = Digests(Snapshot(m), HashMap::new());
            let (events, sent) = engine_run(model, &mut prefix, &reqs, None, cap, usize::MAX);
            let groups: Vec<usize> = sent
                .iter()
                .filter_map(|c| match c {
                    Control::Tick(t) => match &t.work {
                        control::Work::Decode { ids } => Some(ids.len()),
                        _ => None,
                    },
                    _ => None,
                })
                .collect();
            (events, prefix.1, groups)
        };
        let (alone, alone_digests, _) = run(1);
        let (together, digests, groups) = run(cap);
        for (i, r) in reqs.iter().enumerate() {
            assert_eq!(
                alone[i].0.len(),
                r.params.max_tokens as usize,
                "{mode} request {}",
                r.id
            );
            assert_eq!(together[i], alone[i], "{mode} request {}", r.id);
            assert_eq!(
                digests[&r.id], alone_digests[&r.id],
                "{mode} request {}: cache",
                r.id
            );
        }
        let max = groups.iter().copied().max().unwrap_or(0);
        match mode {
            Mode::Plain => assert_eq!(max, 2, "plain: batched steps of 2 rows"),
            Mode::DSpark(_) => assert_eq!(max, 1, "d5: one sequence per tick"),
        }
        println!("{mode}: {} decode ticks together", groups.len());
    }
}

/// Plain sampled decode as the engine runs it on `model` from `last`: `n` steps with the one-step lookahead, the
/// pick of each step queued (`sample_lazy`) at the next uniform of `seed`'s stream before the step is read.
fn engine_sampled(
    model: &mut RankModel<'_>,
    cache: &mut RankCache,
    last: u32,
    n: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
) -> Vec<(u32, f32)> {
    let mut rng = leo_engine::sampling::rng(seed);
    let mut u = || leo_engine::sampling::uniform(&mut rng);
    let logits = model.decode(last, cache).unwrap();
    let mut pick = model.sample_lazy(&logits, temperature, top_p, u()).unwrap();
    let mut out = vec![];
    for i in 0..n {
        let next = (i + 1 < n).then(|| {
            let l = model.decode_pick(&pick, cache).unwrap();
            model.sample_lazy(&l, temperature, top_p, u()).unwrap()
        });
        out.push(model.read_pick(&pick).unwrap());
        let Some(next) = next else { break };
        pick = next;
    }
    out
}

/// Plain sampled decode on the engine path: the same seed reruns bit-identically, another seed draws other
/// tokens, and bench's `lookahead` gives the same tokens and logprob bits. Teacher-forced plain decode along the
/// tokens: each is in the top_p nucleus, sits where the host rule (`sample_at`, f64) puts its uniform (up to f32
/// rounding), and its logprob is the model's.
/// Saves both sampling classes (nucleus and full vocabulary), the queued next pick and the
/// final pick without lookahead. The long tier checks the full length on the same seeds.
#[test]
fn plain_sampled_decode_runs_on_the_gpu_with_the_lookahead() {
    check_plain_sampled_decode_runs_on_the_gpu_with_the_lookahead(3);
}

#[test]
#[ignore = "check-long: 24-token sampled lookahead replays"]
fn plain_sampled_decode_runs_on_the_gpu_with_the_lookahead_long() {
    check_plain_sampled_decode_runs_on_the_gpu_with_the_lookahead(24);
}

fn check_plain_sampled_decode_runs_on_the_gpu_with_the_lookahead(n: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    let comm = Identity::new(0, 1);
    let prefill = bundle("refs").file("s1/prefill.safetensors");
    let (ctx, last) = s1_prompt();
    let snapshot = || RankCache::snapshot(Cache::load(&prefill, m).unwrap(), &ctx).unwrap();
    let mut model = decode_model(m, &comm, Some(d), Mode::Plain, &[]).unwrap();
    for (temperature, top_p) in [(1.0f32, 0.95f32), (0.7, 1.0)] {
        let what = format!("T {temperature}, top_p {top_p}");
        let mut run = |seed| {
            engine_sampled(
                &mut model,
                &mut snapshot(),
                last,
                n,
                temperature,
                top_p,
                seed,
            )
        };
        let a = run(1234);
        assert_eq!(a.len(), n);
        let again = run(1234);
        let tb = |v: &[(u32, f32)]| v.iter().map(|&(t, l)| (t, l.to_bits())).collect::<Vec<_>>();
        assert_eq!(tb(&again), tb(&a), "{what}: same seed");
        assert_ne!(run(1235), a, "{what}: another seed");

        let mut bench = vec![];
        let rule = PickRule::Sampled {
            temperature,
            top_p,
            seed: 1234,
        };
        let mut cache = Cache::load(&prefill, m).unwrap();
        lookahead(m, &comm, &mut cache, last, n, rule, |t, l| {
            bench.push((t, l));
            true
        })
        .unwrap();
        assert_eq!(tb(&bench), tb(&a), "{what}: bench's lookahead");

        let mut rng = leo_engine::sampling::rng(1234);
        let mut cache = snapshot();
        let mut input = last;
        for (i, &(t, lp)) in a.iter().enumerate() {
            let l = model
                .decode(input, &mut cache)
                .unwrap()
                .0
                .to_vec::<f32>()
                .unwrap();
            let u = leo_engine::sampling::uniform(&mut rng);
            let lse = leo_engine::sampling::logsumexp(&l);
            let want = (l[t as usize] as f64 - lse) as f32;
            assert!(
                (lp - want).abs() < 1e-3,
                "{what}, token {i}: logprob {lp}, plain {want}"
            );
            // The host rule's kept weights (sample_at's nucleus) and t's place in their index-order cumsum.
            let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let e: Vec<f64> = l
                .iter()
                .map(|&x| ((x as f64 - mx) / temperature as f64).exp())
                .collect();
            let total: f64 = e.iter().sum();
            let above: f64 = (0..l.len())
                .filter(|&j| e[j] > e[t as usize] || (e[j] == e[t as usize] && j < t as usize))
                .map(|j| e[j])
                .sum();
            assert!(
                above < (top_p as f64 + 1e-4) * total,
                "{what}, token {i}: mass above {}",
                above / total
            );
            let host = leo_engine::sampling::sample_at(&l, temperature, top_p, u).unwrap();
            if host.0 != t {
                // Only a uniform within f32 rounding of a boundary between t and the host's token may differ.
                let mut order: Vec<usize> = (0..l.len()).collect();
                order.sort_by(|&x, &y| e[y].total_cmp(&e[x]).then(x.cmp(&y)));
                let mut kept = vec![0.0; l.len()];
                let mut before = 0.0;
                for &j in &order {
                    if top_p >= 1.0 || before < top_p as f64 * total {
                        kept[j] = e[j];
                        before += e[j];
                    }
                }
                let mass: f64 = kept.iter().sum();
                let lo: f64 = kept[..t as usize].iter().sum::<f64>() / mass;
                let hi = lo + kept[t as usize] / mass;
                let u = u as f64;
                assert!(
                    u > lo - 1e-4 && u < hi + 1e-4,
                    "{what}, token {i}: {t} at [{lo}, {hi}), u {u}, host {}",
                    host.0
                );
            }
            input = t;
        }
    }
}

/// The pick of `logits` as a batched row's `pick` asks, on the single path.
fn single_pick(model: &mut RankModel<'_>, logits: &GpuLogits, pick: RowPick) -> LazyPick {
    match pick {
        RowPick::Greedy => model.greedy_lazy(logits).unwrap(),
        RowPick::Sampled {
            temperature,
            top_p,
            u,
        } => model.sample_lazy(logits, temperature, top_p, u).unwrap(),
    }
}

/// A pick read: (token, logprob bits, the finite check of a sampled pick).
fn read_all(model: &mut RankModel<'_>, p: &LazyPick) -> (u32, u32, Option<i32>) {
    let (t, l) = model.read_pick(p).unwrap();
    let finite = p.finite.as_ref().map(|f| f.to_vec::<i32>().unwrap()[0]);
    (t, l.to_bits(), finite)
}

/// `RankModel::decode_batch` at B = 2 (the rows kernels) on two caches at different positions, each row started by a
/// pick of the single path: two steps, from those picks and then from the first step's, give each row's pick (token,
/// logprob bits, finite check) and cache of the single path (`decode_pick`, then `greedy_lazy` / `sample_lazy` at the
/// same uniform): greedy, sampled and mixed rows.
#[test]
fn batched_picks_equal_single_picks() {
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    let comm = Identity::new(0, 1);
    let prefill = bundle("refs").file("s1/prefill.safetensors");
    let (ctx, last) = s1_prompt();
    let snapshot = || RankCache::snapshot(Cache::load(&prefill, m).unwrap(), &ctx).unwrap();
    let mut model = decode_model(m, &comm, Some(d), Mode::Plain, &[]).unwrap();
    assert_eq!(model.max_batch(), leo_model::MAX_BATCH);
    // Row 1's cache three tokens further than row 0's.
    let (mut a, mut b) = (snapshot(), snapshot());
    let mut input = last;
    for _ in 0..3 {
        input = model.decode(input, &mut b).unwrap().greedy().unwrap().0;
    }
    let l = model.decode(last, &mut a).unwrap();
    let start_a = model.greedy_lazy(&l).unwrap();
    let l = model.decode(input, &mut b).unwrap();
    let start_b = model.greedy_lazy(&l).unwrap();
    let starts = [&start_a, &start_b];
    let sampled = |temperature, top_p, u| RowPick::Sampled {
        temperature,
        top_p,
        u,
    };
    let sets: [[[RowPick; 2]; 2]; 3] = [
        [[RowPick::Greedy; 2]; 2],
        [
            [sampled(1.0, 0.95, 0.31), sampled(0.7, 1.0, 0.82)],
            [sampled(1.0, 0.95, 0.07), sampled(0.7, 1.0, 0.55)],
        ],
        [
            [RowPick::Greedy, sampled(1.0, 0.9, 0.64)],
            [RowPick::Greedy, sampled(1.0, 0.9, 0.18)],
        ],
    ];
    for (n, [first, second]) in sets.iter().enumerate() {
        // The single path, row by row.
        let mut want = vec![];
        let mut single = [a.clone(), b.clone()];
        for (r, (cache, start)) in single.iter_mut().zip(starts).enumerate() {
            let l = model.decode_pick(start, cache).unwrap();
            let p = single_pick(&mut model, &l, first[r]);
            let l = model.decode_pick(&p, cache).unwrap();
            let q = single_pick(&mut model, &l, second[r]);
            want.push([read_all(&mut model, &p), read_all(&mut model, &q)]);
        }
        // The batched steps.
        let (mut ba, mut bb) = (a.clone(), b.clone());
        let p = model
            .decode_batch(
                &starts,
                &mut [&mut ba, &mut bb],
                first,
                None,
                TickTrace::default(),
            )
            .unwrap();
        let q = model
            .decode_batch(
                &[&p[0], &p[1]],
                &mut [&mut ba, &mut bb],
                second,
                None,
                TickTrace::default(),
            )
            .unwrap();
        for (r, cache) in [&ba, &bb].into_iter().enumerate() {
            let got = [read_all(&mut model, &p[r]), read_all(&mut model, &q[r])];
            assert_eq!(got, want[r], "set {n}, row {r}: picks");
            assert_eq!(
                cache.cache.digest(),
                single[r].cache.digest(),
                "set {n}, row {r}: cache"
            );
        }
    }
    // B = 1 is the single path itself; rows outside 1 ..= MAX_BATCH or mismatched lengths are refused.
    let mut c = a.clone();
    let one = model
        .decode_batch(
            &[&start_a],
            &mut [&mut c],
            &[RowPick::Greedy],
            None,
            TickTrace::default(),
        )
        .unwrap();
    let mut c2 = a.clone();
    let l = model.decode_pick(&start_a, &mut c2).unwrap();
    let alone = model.greedy_lazy(&l).unwrap();
    assert_eq!(read_all(&mut model, &one[0]), read_all(&mut model, &alone));
    assert!(
        model
            .decode_batch(&[], &mut [], &[], None, TickTrace::default())
            .is_err()
    );
    let mut c3 = a.clone();
    assert!(
        model
            .decode_batch(&[&start_a], &mut [&mut c3], &[], None, TickTrace::default())
            .is_err()
    );
}

/// What [`Recorder`] saw: the speculative starts, the rows of each batched plain step, and per speculative call
/// (`spec_step` or `spec_step_batch`, in order) each row's cycle records after it.
#[derive(Default)]
struct Seen {
    spec_starts: usize,
    /// Joins of a cache that holds prompt taps (`RankModel::spec_join` reaches `Cycle::join`).
    taps_joins: usize,
    plain_batches: Vec<usize>,
    spec_calls: Vec<Vec<Vec<CycleRecord>>>,
}

/// A [`RankModel`] that records what the engine asked of it ([`Seen`]), the batched prefills on the last model, if any.
struct Recorder<'a>(RankModel<'a>, Arc<Mutex<Seen>>, Option<RankModel<'a>>);

impl<'a> Recorder<'a> {
    fn new(model: RankModel<'a>, seen: Arc<Mutex<Seen>>) -> Self {
        Self(model.with_idle_memory(0, None, 0), seen, None)
    }
}

impl StepModel for Recorder<'_> {
    type Cache = RankCache;
    type Logits = GpuLogits;
    type Pick = LazyPick;
    type Spec = RankSpec;

    fn eos_token_ids(&self) -> &[u32] {
        self.0.eos_token_ids()
    }
    fn new_cache(&mut self) -> anyhow::Result<RankCache> {
        self.0.new_cache()
    }
    fn prefill(&mut self, tokens: &[u32], cache: &mut RankCache) -> anyhow::Result<()> {
        self.0.prefill(tokens, cache)
    }
    fn image_token_id(&self) -> Option<u32> {
        self.0.image_token_id()
    }
    fn prefill_image(
        &mut self,
        tokens: &[u32],
        layout: &[ImageSpan],
        rows: Option<&ImageSpans>,
        cache: &mut RankCache,
    ) -> anyhow::Result<()> {
        self.0.prefill_image(tokens, layout, rows, cache)
    }
    fn image_row_lookback(&self) -> usize {
        self.0.image_row_lookback()
    }
    fn replay_only(&mut self, cache: &mut RankCache) -> anyhow::Result<()> {
        self.0.replay_only(cache)
    }
    fn prefix_replay_tokens(&self) -> usize {
        self.0.prefix_replay_tokens()
    }
    fn max_prefill_batch(&self) -> usize {
        self.0.max_prefill_batch()
    }
    fn prefill_batch(
        &mut self,
        parts: &mut [leo_engine::PrefillRow<'_, RankCache>],
    ) -> anyhow::Result<()> {
        self.2.as_mut().unwrap_or(&mut self.0).prefill_batch(parts)
    }
    fn chunk_tokens(&self) -> usize {
        self.0.chunk_tokens()
    }
    fn cache_bytes(&self, cache: &RankCache) -> u64 {
        self.0.cache_bytes(cache)
    }
    fn decode(&mut self, token: u32, cache: &mut RankCache) -> anyhow::Result<GpuLogits> {
        self.0.decode(token, cache)
    }
    fn greedy_lazy(&mut self, logits: &GpuLogits) -> anyhow::Result<LazyPick> {
        self.0.greedy_lazy(logits)
    }
    fn sample_lazy(
        &mut self,
        logits: &GpuLogits,
        temperature: f32,
        top_p: f32,
        u: f32,
    ) -> anyhow::Result<LazyPick> {
        self.0.sample_lazy(logits, temperature, top_p, u)
    }
    fn decode_pick(&mut self, pick: &LazyPick, cache: &mut RankCache) -> anyhow::Result<GpuLogits> {
        self.0.decode_pick(pick, cache)
    }
    fn read_pick(&mut self, pick: &LazyPick) -> anyhow::Result<(u32, f32)> {
        self.0.read_pick(pick)
    }
    fn max_batch(&self) -> usize {
        self.0.max_batch()
    }
    fn decode_batch(
        &mut self,
        inputs: &[&LazyPick],
        caches: &mut [&mut RankCache],
        picks: &[RowPick],
        tops: Option<&[u16]>,
        trace: TickTrace<'_>,
    ) -> anyhow::Result<Vec<LazyPick>> {
        self.1.lock().unwrap().plain_batches.push(inputs.len());
        self.0.decode_batch(inputs, caches, picks, tops, trace)
    }
    fn top_lazy(
        &mut self,
        logits: &GpuLogits,
        pick: &mut LazyPick,
        k: usize,
    ) -> anyhow::Result<()> {
        self.0.top_lazy(logits, pick, k)
    }
    fn read_top(&mut self, pick: &LazyPick) -> anyhow::Result<Vec<(u32, f32)>> {
        self.0.read_top(pick)
    }
    fn take_spec_top(&mut self, spec: &mut RankSpec) -> Vec<Vec<(u32, f32)>> {
        self.0.take_spec_top(spec)
    }
    fn set_pace(&mut self, pace: Option<PrefillPace>) {
        self.0.set_pace(pace)
    }
    fn set_prefill_next(&mut self, next: Option<&[u32]>) {
        self.0.set_prefill_next(next)
    }
    fn drop_prefill_carry(&mut self) {
        self.0.drop_prefill_carry()
    }
    fn read_ahead(&mut self, line: &[Ahead]) {
        self.0.read_ahead(line)
    }
    fn sync(&mut self) -> anyhow::Result<()> {
        self.0.sync()
    }
    fn give_back_file_cache(&mut self) {
        self.0.give_back_file_cache()
    }
    fn idle_available(&mut self) -> anyhow::Result<Option<u64>> {
        self.0.idle_available()
    }
    fn idle_steady(&mut self) -> anyhow::Result<u64> {
        self.0.idle_steady()
    }
    fn idle_cache(&mut self) -> anyhow::Result<u64> {
        self.0.idle_cache()
    }
    fn idle_prefix_free(&mut self) -> anyhow::Result<u64> {
        self.0.idle_prefix_free()
    }
    fn set_cache_limit(&mut self, bytes: u64) {
        self.0.set_cache_limit(bytes)
    }
    fn spec_start(
        &mut self,
        input: u32,
        cache: &mut RankCache,
        params: &SamplingParams,
    ) -> anyhow::Result<Option<RankSpec>> {
        let spec = self.0.spec_start(input, cache, params)?;
        if spec.is_some() {
            self.1.lock().unwrap().spec_starts += 1;
        }
        Ok(spec)
    }
    fn spec_join(
        &mut self,
        input: u32,
        cache: &mut RankCache,
        params: &SamplingParams,
    ) -> anyhow::Result<Option<RankSpec>> {
        let taps = !cache.prompt_taps.is_empty();
        let spec = self.0.spec_join(input, cache, params)?;
        if spec.is_some() {
            let mut seen = self.1.lock().unwrap();
            seen.spec_starts += 1;
            seen.taps_joins += usize::from(taps);
        }
        Ok(spec)
    }
    fn set_request(&mut self, id: u64) {
        self.0.set_request(id)
    }
    fn spec_step(
        &mut self,
        spec: &mut RankSpec,
        cache: &mut RankCache,
        max_emit: usize,
        stop: &dyn Fn(u32) -> bool,
    ) -> anyhow::Result<Vec<(u32, f32)>> {
        let out = self.0.spec_step(spec, cache, max_emit, stop)?;
        let mut seen = self.1.lock().unwrap();
        seen.spec_calls.push(vec![spec.records().to_vec()]);
        Ok(out)
    }
    fn max_spec_batch(&self) -> usize {
        self.0.max_spec_batch()
    }
    fn spec_step_batch(
        &mut self,
        rows: &mut [SpecRow<'_, RankSpec, RankCache>],
        trace: TickTrace<'_>,
    ) -> anyhow::Result<Vec<Vec<(u32, f32)>>> {
        let out = self.0.spec_step_batch(rows, trace)?;
        let mut seen = self.1.lock().unwrap();
        seen.spec_calls
            .push(rows.iter().map(|r| r.spec.records().to_vec()).collect());
        Ok(out)
    }
}

/// What one request reported: its (token, logprob bits) and how it ended.
type Got = (Vec<(u32, Option<u32>)>, Event);
type Rx = tokio::sync::mpsc::UnboundedReceiver<Event>;

/// Reads `rx` until `tokens` holds `n` tokens (the request must not end before).
fn recv_tokens(rx: &mut Rx, tokens: &mut Vec<(u32, Option<u32>)>, n: usize) {
    while tokens.len() < n {
        match rx.blocking_recv().expect("the engine dropped the request") {
            Event::Token { token, logprob, .. } => tokens.push((token, logprob.map(f32::to_bits))),
            end => panic!("the request ended after {} tokens: {end:?}", tokens.len()),
        }
    }
}

/// Rank 0's engine (`run_leader`) on `model` and `prefix` with `(cap, dspark_batch_from)`, serving what
/// `script` submits (and cancels) on its own thread while the engine runs; `script` returns each request's receiver
/// with the tokens it already read, and the engine stops once `script` has returned and the requests ended. A
/// stand-in rank 1 answers the Hello and records the ticks. Returns each request's tokens and end, in `script`'s
/// order, and the ticks.
fn serve_live<M: StepModel<Cache = RankCache>>(
    model: &mut M,
    prefix: &mut impl PrefixCache<RankCache>,
    (cap, spec_from): (usize, usize),
    script: impl FnOnce(EngineHandle) -> Vec<(Vec<(u32, Option<u32>)>, Rx)> + Send + 'static,
) -> (Vec<Got>, Vec<Tick>) {
    let hello = Hello::new([1; 32], [2; 32], "live-test");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let theirs = hello.clone();
    let follower = std::thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        let mut conn = Conn::new(s).unwrap();
        control::hello_follower(&mut conn, &theirs).unwrap();
        let mut ticks = vec![];
        while let Recv::Msg(c) = common::recv(&mut conn) {
            match c {
                Control::Tick(t) => ticks.push(t),
                Control::Shutdown => break,
                other => panic!("{other:?}"),
            }
        }
        ticks
    });
    let (handle, inbox) = common::open_channel(cap);
    let inbox = inbox.with_dspark_batching(spec_from);
    let submitter = std::thread::spawn(move || script(handle));
    let ctl = TcpStream::connect(addr).unwrap();
    leo_engine::run_leader(model, prefix, ctl, &hello, inbox).unwrap();
    let ticks = follower.join().unwrap();
    let got = submitter
        .join()
        .unwrap()
        .into_iter()
        .map(|(mut tokens, mut rx)| {
            loop {
                match rx.try_recv().expect("the request ended") {
                    Event::Token { token, logprob, .. } => {
                        tokens.push((token, logprob.map(f32::to_bits)))
                    }
                    end => break (tokens, end),
                }
            }
        })
        .collect();
    (got, ticks)
}

/// The ticks of `sent` (what a stand-in rank 1 received).
fn ticks_of(sent: Vec<Control>) -> Vec<Tick> {
    sent.into_iter()
        .filter_map(|c| match c {
            Control::Tick(t) => Some(t),
            _ => None,
        })
        .collect()
}

/// The decode groups of `ticks`, in order: (batched DSpark cycle, ids).
fn groups(ticks: &[Tick]) -> Vec<(bool, &[u64])> {
    ticks
        .iter()
        .filter_map(|t| match &t.work {
            Work::Decode { ids } => Some((false, &ids[..])),
            Work::Spec { ids } => Some((true, &ids[..])),
            _ => None,
        })
        .collect()
}

/// A cycle record without its wall time (the rest is replicated).
fn norm(r: &CycleRecord) -> CycleRecord {
    CycleRecord {
        ms: 0.0,
        ..r.clone()
    }
}

fn norms(rs: &[CycleRecord]) -> Vec<CycleRecord> {
    rs.iter().map(norm).collect()
}

/// Each request's cycle records as the engine's model left them: [`Recorder`]'s speculative calls matched to the
/// decode ticks that ran them (every decode tick is speculative: one `spec_step` per single tick, one
/// `spec_step_batch` per batched one).
fn engine_records(ticks: &[Tick], seen: &Seen) -> HashMap<u64, Vec<CycleRecord>> {
    let groups = groups(ticks);
    assert_eq!(
        groups.len(),
        seen.spec_calls.len(),
        "one model call per tick"
    );
    let mut out = HashMap::new();
    for ((_, ids), call) in groups.iter().zip(&seen.spec_calls) {
        assert_eq!(ids.len(), call.len(), "rows of {ids:?}");
        for (id, recs) in ids.iter().zip(call) {
            out.insert(*id, norms(recs));
        }
    }
    out
}

/// One request's DSpark decode, driven directly on leo-model's [`Cycle`].
struct Driven {
    cycle: Cycle,
    cache: Cache,
    tokens: Vec<(u32, Option<u32>)>,
}

impl Driven {
    fn take(&mut self, out: Emitted) {
        assert_eq!(out.tokens.len(), out.logprobs.len());
        self.tokens.extend(
            out.tokens
                .iter()
                .zip(&out.logprobs)
                .map(|(&t, lp)| (t, Some(lp.to_bits()))),
        );
    }
}

/// The tokens that end a request of `p` inside a cycle (the engine's rule).
fn stop_tokens(m: &Model, p: &SamplingParams) -> Vec<u32> {
    let mut e = p.stop_token_ids.clone();
    if !p.ignore_eos {
        e.push(m.cfg.eos_token_id);
    }
    e
}

/// The decode ticks of `ticks` replayed by a direct driver on leo-model, no engine: each request's cycle starts on
/// its first decode tick from s1's snapshot (serving's d5: no bias, `Cycle::start`: a snapshot has no prompt taps, so
/// a request that joins a group starts as alone and the group's call runs its activation step), a single tick is one
/// `Cycle::step`, a batched one one `Cycle::step_batch` of its ids in order, each with the `max_tokens` left and the
/// request's stop tokens; a cancelled request takes no further step.
fn replay(m: &Model, d: &Draft, reqs: &[Request], ticks: &[Tick]) -> HashMap<u64, Driven> {
    let comm = Identity::new(0, 1);
    let prefill = bundle("refs").file("s1/prefill.safetensors");
    let depth = match DEFAULT {
        Mode::DSpark(k) => k,
        Mode::Plain => unreachable!("serving's default is DSpark"),
    };
    let start = |r: &Request| -> Driven {
        let mut cache = Cache::load(&prefill, m).unwrap();
        let p = &r.params;
        let sampling = if p.temperature > 0.0 {
            Sampling::Sampled {
                temperature: p.temperature,
                top_p: p.top_p,
                rng: leo_engine::sampling::rng(p.seed),
            }
        } else {
            Sampling::Greedy
        };
        let cycle = Cycle::start(
            m,
            d,
            &mut cache,
            &r.prompt,
            &[],
            depth,
            &[],
            sampling,
            &comm,
        )
        .unwrap();
        Driven {
            cycle,
            cache,
            tokens: vec![],
        }
    };
    replay_decode(m, d, reqs, ticks, &comm, |r, _| start(r))
}

fn replay_decode(
    m: &Model,
    d: &Draft,
    reqs: &[Request],
    ticks: &[Tick],
    comm: &dyn Collective,
    mut start: impl FnMut(&Request, bool) -> Driven,
) -> HashMap<u64, Driven> {
    let req = |id: u64| reqs.iter().find(|r| r.id == id).unwrap();
    let left = |id: u64, dr: &Driven| req(id).params.max_tokens as usize - dr.tokens.len();
    let mut run: HashMap<u64, Driven> = HashMap::new();
    for (batched, ids) in groups(ticks) {
        if !batched {
            let [id] = ids else {
                panic!("a batched plain step {ids:?}")
            };
            let r = req(*id);
            let dr = run.entry(*id).or_insert_with(|| start(r, false));
            let stop = stop_tokens(m, &r.params);
            let lim = Limits {
                max_emit: left(*id, dr),
                stop: &|t| stop.contains(&t),
            };
            let out = dr.cycle.step(m, d, &mut dr.cache, &lim, comm).unwrap();
            dr.take(out);
        } else {
            let mut taken: Vec<(u64, Driven)> = ids
                .iter()
                .map(|id| (*id, run.remove(id).unwrap_or_else(|| start(req(*id), true))))
                .collect();
            let stops: Vec<Vec<u32>> = ids
                .iter()
                .map(|&id| stop_tokens(m, &req(id).params))
                .collect();
            let tests: Vec<_> = stops.iter().map(|s| move |t: u32| s.contains(&t)).collect();
            let lims: Vec<Limits<'_>> = taken
                .iter()
                .zip(&tests)
                .map(|((id, dr), stop)| Limits {
                    max_emit: left(*id, dr),
                    stop,
                })
                .collect();
            let outs = {
                let mut streams: Vec<CycleStream<'_>> = taken
                    .iter_mut()
                    .zip(&lims)
                    .map(|((_, dr), lim)| CycleStream {
                        cycle: &mut dr.cycle,
                        cache: &mut dr.cache,
                        lim,
                    })
                    .collect();
                Cycle::step_batch(&mut streams, m, d, comm).unwrap()
            };
            for ((id, mut dr), out) in taken.into_iter().zip(outs) {
                dr.take(out.unwrap());
                run.insert(id, dr);
            }
        }
    }
    run
}

/// The engine's run of `reqs` (`got`, `ticks`, the model calls `seen`, the final caches `ends`) equals the direct
/// driver's replay of its ticks: per request the tokens, logprob bits, cycle records, and final cache digest and
/// position.
fn assert_replayed(
    m: &Model,
    d: &Draft,
    reqs: &[Request],
    got: &[Got],
    ticks: &[Tick],
    seen: &Seen,
    ends: &Finals,
) {
    let driven = replay(m, d, reqs, ticks);
    let records = engine_records(ticks, seen);
    for (r, (tokens, _)) in reqs.iter().zip(got) {
        let dr = &driven[&r.id];
        // the engine reports no stop token
        let mut want = dr.tokens.clone();
        if want
            .last()
            .is_some_and(|(t, _)| stop_tokens(m, &r.params).contains(t))
        {
            want.pop();
        }
        assert_eq!(*tokens, want, "request {}: tokens", r.id);
        assert_eq!(
            records[&r.id],
            norms(dr.cycle.records()),
            "request {}: cycle records",
            r.id
        );
        let pos = dr.cache.layers[0].offset as usize;
        assert_eq!(
            ends[&r.id],
            (dr.cache.digest(), pos),
            "request {}: final cache",
            r.id
        );
    }
}

/// A request of s1's prompt (`ignore_eos`, logprobs on).
fn s1_request(id: u64, temperature: f32, seed: u64, max_tokens: u32, stop: Vec<u32>) -> Request {
    let (mut prompt, last) = s1_prompt();
    prompt.push(last);
    Request {
        id,
        prompt,
        params: SamplingParams {
            max_tokens,
            stop_token_ids: stop,
            logprobs: true,
            ignore_eos: true,
            ..decode_params(temperature, 0.95, seed)
        },
        priority: 0,
    }
}

/// The engine's run of `reqs`, all queued first, on serving's d5 [`Recorder`] from s1's snapshot with
/// `dspark_batch_from` 2: the requests' tokens and ends, the ticks, what the model saw, and the
/// final caches.
fn spec_batched_run(
    m: &Model,
    d: &Draft,
    reqs: &[Request],
    cap: usize,
) -> (Vec<Got>, Vec<Tick>, Seen, Finals) {
    let comm = Identity::new(0, 1);
    let seen = Arc::new(Mutex::new(Seen::default()));
    let model = Recorder::new(
        decode_model(m, &comm, Some(d), DEFAULT, &[]).unwrap(),
        seen.clone(),
    );
    let mut prefix = Digests(Snapshot(m), HashMap::new());
    let (got, sent) = engine_run(model, &mut prefix, reqs, None, cap, 2);
    let seen = std::mem::take(&mut *seen.lock().unwrap());
    (got, ticks_of(sent), seen, prefix.1)
}

/// B = 1 unchanged: with `dspark_batch_from` 2, d5 requests alone for their whole life (one at a time; greedy and
/// sampled) report what `spec_generate` gives them, bit for bit (tokens, logprob bits, cycle records), and no
/// batched DSpark cycle runs.
/// One d5 activation and speculative verification path with batching enabled but B = 1,
/// for both greedy and sampled requests; the long tier checks the full continuations.
#[test]
fn alone_with_dspark_batching_is_spec_generate() {
    check_alone_with_dspark_batching_is_spec_generate(4);
}

#[test]
#[ignore = "check-long: 40-token greedy and sampled single-stream serving replays"]
fn alone_with_dspark_batching_is_spec_generate_long() {
    check_alone_with_dspark_batching_is_spec_generate(40);
}

fn check_alone_with_dspark_batching_is_spec_generate(n: u32) {
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    let comm = Identity::new(0, 1);
    let reqs = [
        s1_request(1, 0.0, 0, n, vec![]),
        s1_request(2, 1.0, 77, n, vec![]),
    ];
    let (got, ticks, seen, _) = spec_batched_run(m, d, &reqs, 1);
    assert!(groups(&ticks).iter().all(|(batched, _)| !batched));
    let records = engine_records(&ticks, &seen);
    let prefill = bundle("refs").file("s1/prefill.safetensors");
    let (ctx, last) = s1_prompt();
    let never = |_: u32| false;
    for (r, (tokens, end)) in reqs.iter().zip(&got) {
        let mut model = decode_model(m, &comm, Some(d), DEFAULT, &[]).unwrap();
        let mut cache = RankCache::snapshot(Cache::load(&prefill, m).unwrap(), &ctx).unwrap();
        let want =
            spec_generate(&mut model, &mut cache, last, n as usize, &never, &r.params).unwrap();
        let want_tokens: Vec<_> = want
            .tokens
            .iter()
            .zip(&want.logprobs)
            .map(|(&t, lp)| (t, Some(lp.to_bits())))
            .collect();
        assert_eq!(*tokens, want_tokens, "request {}", r.id);
        let want_records: Vec<_> = want.cycles.iter().map(|(c, _)| norm(c)).collect();
        assert_eq!(records[&r.id], want_records, "request {}: records", r.id);
        assert!(
            matches!(
                end,
                Event::Done {
                    reason: FinishReason::Length,
                    ..
                }
            ),
            "{end:?}"
        );
    }
}

/// The engine adds nothing to the model's batched cycle: three d5 requests at once (greedy, sampled, greedy with a
/// stop id) share batched DSpark cycles, and each one's tokens, logprob bits, cycle records and final cache equal a
/// direct `Cycle::step_batch` driver's given the same grouping and limits. The request with the stop id ends at it
/// (reporting the tokens before it, those of a run without it), the group shrinking under the others; a rerun (the other
/// rank's calls) is bit-identical, ticks included.
#[test]
#[ignore = "check-long: three-stream replay with stop, shrink and deterministic rerun"]
fn batched_dspark_is_the_models_batched_cycle_long() {
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    let reqs = |stop: Vec<u32>| {
        [
            s1_request(1, 0.0, 0, 40, vec![]),
            s1_request(2, 1.0, 77, 30, vec![]),
            s1_request(3, 0.0, 0, 50, stop),
        ]
    };
    let (probe, ..) = spec_batched_run(m, d, &reqs(vec![]), 3);
    let stop = probe[2].0[12].0;
    let first = probe[2].0.iter().position(|&(t, _)| t == stop).unwrap();
    let reqs = reqs(vec![stop]);
    let (got, ticks, seen, ends) = spec_batched_run(m, d, &reqs, 3);
    let gs = groups(&ticks);
    println!("groups {gs:?}");
    assert!(
        gs.iter().any(|(batched, ids)| *batched && ids.len() == 3),
        "a batched cycle of all three"
    );
    assert_eq!(got[2].0, probe[2].0[..first], "request 3 up to its stop id");
    for (i, want) in [
        FinishReason::Length,
        FinishReason::Length,
        FinishReason::Stop,
    ]
    .into_iter()
    .enumerate()
    {
        assert!(
            matches!(got[i].1, Event::Done { reason, .. } if reason == want),
            "request {}: {:?}",
            i + 1,
            got[i].1
        );
        assert_eq!(
            got[i].0.len(),
            match want {
                FinishReason::Stop => first,
                _ => reqs[i].params.max_tokens as usize,
            }
        );
    }
    assert_replayed(m, d, &reqs, &got, &ticks, &seen, &ends);
    let (again, again_ticks, again_seen, again_ends) = spec_batched_run(m, d, &reqs, 3);
    assert_eq!(again, got, "rerun: tokens");
    assert_eq!(again_ticks, ticks, "rerun: ticks");
    assert_eq!(again_ends, ends, "rerun: caches");
    assert_eq!(
        engine_records(&again_ticks, &again_seen),
        engine_records(&ticks, &seen),
        "rerun: records"
    );
}

/// Join, cancel, shrink: two d5 requests (greedy, sampled) share batched cycles; a third (greedy) joins once the first
/// has reported a few tokens; the sampled one is cancelled once the newcomer has; the newcomer ends long before the
/// first, which then continues alone. Every request's tokens, logprob bits, cycle records and final cache equal the
/// direct driver's replay of the ticks; the cancelled request's cache ends at a cycle boundary: the prompt and every
/// token it reported but the last.
#[test]
#[ignore = "check-long: live cancellation and changing speculative batch membership"]
fn batched_dspark_join_cancel_shrink_long() {
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    let comm = Identity::new(0, 1);
    let reqs = [
        s1_request(1, 0.0, 0, 120, vec![]),
        s1_request(2, 1.0, 77, 400, vec![]),
        s1_request(3, 0.0, 0, 30, vec![]),
    ];
    let seen = Arc::new(Mutex::new(Seen::default()));
    let mut model = Recorder::new(
        decode_model(m, &comm, Some(d), DEFAULT, &[]).unwrap(),
        seen.clone(),
    );
    let mut prefix = Digests(Snapshot(m), HashMap::new());
    let [a, b, c] = reqs.clone();
    let (got, ticks) = serve_live(&mut model, &mut prefix, (3, 2), move |h| {
        let (mut ra, rb) = (h.submit(a), h.submit(b.clone()));
        let mut ta = vec![];
        recv_tokens(&mut ra, &mut ta, 8);
        let mut rc = h.submit(c);
        let mut tc = vec![];
        recv_tokens(&mut rc, &mut tc, 4);
        h.cancel(b.id);
        vec![(ta, ra), (vec![], rb), (tc, rc)]
    });
    let seen = std::mem::take(&mut *seen.lock().unwrap());
    let gs = groups(&ticks);
    println!("groups {gs:?}");
    for (i, want) in [
        FinishReason::Length,
        FinishReason::Cancelled,
        FinishReason::Length,
    ]
    .into_iter()
    .enumerate()
    {
        assert!(
            matches!(got[i].1, Event::Done { reason, .. } if reason == want),
            "request {}: {:?}",
            i + 1,
            got[i].1
        );
    }
    assert_eq!(got[0].0.len(), 120);
    assert_eq!(got[2].0.len(), 30);
    let at = |pred: &dyn Fn(bool, &[u64]) -> bool| gs.iter().position(|&(b, ids)| pred(b, ids));
    let rat = |pred: &dyn Fn(bool, &[u64]) -> bool| gs.iter().rposition(|&(b, ids)| pred(b, ids));
    // 1 and 2 share cycles before 3 joins them.
    let pair = at(&|b, ids| b && ids.contains(&1) && ids.contains(&2) && !ids.contains(&3))
        .expect("1 and 2 batched");
    let joined = at(&|b, ids| b && ids.contains(&3)).expect("3 joins a group");
    assert!(pair < joined);
    // 2 is cancelled at a tick boundary and runs in no later group.
    let cancel = ticks
        .iter()
        .position(|t| t.cancel.contains(&2))
        .expect("the cancel tick");
    assert!(
        ticks[cancel..].iter().all(|t| match &t.work {
            Work::Decode { ids } | Work::Spec { ids } => !ids.contains(&2),
            _ => true,
        }),
        "2 runs after its cancel"
    );
    // 1 continues alone after its last batched cycle.
    let last_batched = rat(&|b, ids| b && ids.contains(&1)).unwrap();
    assert!(
        gs[last_batched..].contains(&(false, &[1][..])),
        "1 continues alone"
    );
    let (ctx, _) = s1_prompt();
    assert_eq!(
        prefix.1[&2].1,
        ctx.len() + got[1].0.len(),
        "the cancelled cache: the prompt and the reported tokens but the last"
    );
    assert_replayed(m, d, &reqs, &got, &ticks, &seen, &prefix.1);
}

/// s1's prompt prefilled for real, as a prefix cache: every request's whole context is "restored" from a fresh
/// DSpark prefill, so its cache holds the prompt taps and a request that joins a batched call takes
/// `RankModel::spec_join`'s `Cycle::join` branch (a snapshot has no taps and starts as alone).
struct Prefilled<'a>(&'a Model, &'a Draft);

impl PrefixCache<RankCache> for Prefilled<'_> {
    fn plan(&mut self, ctx: &[u32], _images: &[ImageSpan]) -> anyhow::Result<u32> {
        Ok(ctx.len() as u32)
    }
    fn restore(
        &mut self,
        _id: u64,
        ctx: &[u32],
        _images: &[ImageSpan],
        planned: u32,
    ) -> anyhow::Result<Option<Hit<RankCache>>> {
        let pcomm = whole_head();
        let mut cache = RankCache::new(self.0.new_cache());
        decode_model(self.0, &pcomm, Some(self.1), DEFAULT, &[])?.prefill(ctx, &mut cache)?;
        Ok(Some(Hit {
            tokens: planned as usize,
            cache,
        }))
    }
    fn insert(
        &mut self,
        _id: u64,
        _ctx: &[u32],
        _images: &[ImageSpan],
        _c: &RankCache,
    ) -> anyhow::Result<()> {
        Ok(())
    }
}

/// A request that joins a running batched DSpark group starts inside the group's call (`RankModel::spec_join`,
/// `Cycle::join`, on a cache with prompt taps). B = 1 is unchanged: a request alone starts on the single path
/// (`spec_start`, no join), whatever the batching threshold, with the same tokens and logprob bits. A joined request
/// completes, reports as its first token the one it reports alone (greedy and sampled), and a rerun of the whole
/// run is bit-identical (the sampled draws are reproducible).
#[test]
#[ignore = "check-long: live admission of a tapped prefill into a running speculative batch"]
fn a_joined_request_starts_inside_the_batched_call_long() {
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    let comm = Identity::new(0, 1);
    let reqs = [
        s1_request(1, 0.0, 0, 60, vec![]),
        s1_request(2, 0.0, 0, 20, vec![]),
        s1_request(3, 1.0, 77, 20, vec![]),
    ];
    let run = |reqs: &[Request], spec_from: usize| {
        let seen = Arc::new(Mutex::new(Seen::default()));
        let mut model = Recorder::new(
            decode_model(m, &comm, Some(d), DEFAULT, &[]).unwrap(),
            seen.clone(),
        );
        let late = reqs[1..].to_vec();
        let first = reqs[0].clone();
        let (got, ticks) = serve_live(&mut model, &mut Prefilled(m, d), (3, spec_from), move |h| {
            let mut r1 = h.submit(first);
            let mut t1 = vec![];
            recv_tokens(&mut r1, &mut t1, 6);
            let mut all = vec![(t1, r1)];
            all.extend(late.into_iter().map(|r| (vec![], h.submit(r))));
            all
        });
        let seen = std::mem::take(&mut *seen.lock().unwrap());
        (got, ticks, seen)
    };
    let (got, ticks, seen) = run(&reqs, 2);
    for (g, r) in got.iter().zip(&reqs) {
        assert_eq!(g.0.len(), r.params.max_tokens as usize, "request {}", r.id);
        assert!(
            matches!(
                g.1,
                Event::Done {
                    reason: FinishReason::Length,
                    ..
                }
            ),
            "request {}: {:?}",
            r.id,
            g.1
        );
    }
    assert!(
        ticks
            .iter()
            .any(|t| matches!(&t.work, Work::Spec { ids } if ids.len() >= 2)),
        "a batched DSpark call ran"
    );
    assert!(
        seen.taps_joins >= 1,
        "a request joined through Cycle::join: {} joins",
        seen.taps_joins
    );
    // Alone, each request starts on the single path: its first token and its first logprob are the joined one's.
    for (i, r) in reqs.iter().enumerate() {
        let (alone, aticks, aseen) = run(std::slice::from_ref(r), 2);
        assert_eq!(aseen.taps_joins, 0, "request {} alone: no join", r.id);
        assert!(
            !aticks.iter().any(|t| matches!(t.work, Work::Spec { .. })),
            "request {} alone: the single path",
            r.id
        );
        let (a, j) = (alone[0].0[0], got[i].0[0]);
        assert_eq!(a.0, j.0, "request {}: first token", r.id);
        let (la, lj) = (f32::from_bits(a.1.unwrap()), f32::from_bits(j.1.unwrap()));
        assert!(
            (la - lj).abs() < 1e-2,
            "request {}: first logprob {la} {lj}",
            r.id
        );
        // B = 1 is unchanged by the batching threshold.
        let (never, _, _) = run(std::slice::from_ref(r), usize::MAX);
        assert_eq!(never[0], alone[0], "request {} alone: threshold", r.id);
    }
    let (again, _, _) = run(&reqs, 2);
    assert_eq!(again, got, "rerun");
}

/// `reqs` asking for `n` top logprob alternatives per token.
fn with_top(reqs: &[Request], n: u16) -> Vec<Request> {
    reqs.iter()
        .map(|r| {
            let mut r = r.clone();
            r.params.top_logprobs = n;
            r
        })
        .collect()
}

/// One request's top lists, `n` alternatives asked, against its tokens and logprob bits: none below 2; else one list
/// per token of min(n, vocab) distinct ids, by logprob descending and id ascending on ties, finite, ≤ 0, their
/// probabilities summing to at most 1. A greedy token is the list's first value, a sampled one is in the list with its
/// logprob bits or below its last value; a listed token's entry is its logprob, bit for bit.
fn check_tops(
    what: &str,
    tokens: &[(u32, Option<u32>)],
    tops: &[Vec<(u32, f32)>],
    n: u16,
    vocab: usize,
    greedy: bool,
) {
    if n < 2 {
        assert!(tops.iter().all(Vec::is_empty), "{what}: no lists below 2");
        return;
    }
    assert_eq!(tops.len(), tokens.len(), "{what}: a list per token");
    for (i, (&(token, lp), list)) in tokens.iter().zip(tops).enumerate() {
        let lp = f32::from_bits(lp.expect("logprobs asked"));
        assert_eq!(
            list.len(),
            usize::from(n).min(vocab),
            "{what} token {i}: length"
        );
        let mut ids: Vec<u32> = list.iter().map(|e| e.0).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), list.len(), "{what} token {i}: distinct ids");
        assert!(
            list.iter().all(|e| e.1.is_finite() && e.1 <= 0.0),
            "{what} token {i}: finite logprobs ≤ 0"
        );
        assert!(
            list.windows(2)
                .all(|w| w[0].1 > w[1].1 || (w[0].1 == w[1].1 && w[0].0 < w[1].0)),
            "{what} token {i}: sorted {list:?}"
        );
        let mass: f64 = list.iter().map(|e| (e.1 as f64).exp()).sum();
        assert!(mass <= 1.0 + 1e-4, "{what} token {i}: mass {mass}");
        match list.iter().find(|e| e.0 == token) {
            Some(e) => assert_eq!(
                e.1.to_bits(),
                lp.to_bits(),
                "{what} token {i}: the token's entry is its logprob"
            ),
            None => {
                assert!(!greedy, "{what} token {i}: a greedy token is listed");
                assert!(
                    lp <= list[list.len() - 1].1,
                    "{what} token {i}: unlisted above the last"
                );
            }
        }
        if greedy {
            assert_eq!(
                list[0].1.to_bits(),
                lp.to_bits(),
                "{what} token {i}: greedy is the top"
            );
        }
    }
}

/// Runs `reqs` with no top logprobs (the field's default, as a request without it), top-1 and each of `ns` through
/// `run`: every run reports the same tokens, logprob bits and ends, and the lists [`check_tops`] wants. With
/// `same_first` (the requests' first tokens all come from one context alone: the same logits), every request's first
/// list is the same, bit for bit, whatever its temperature and top_p.
fn top_matrix(
    what: &str,
    reqs: &[Request],
    vocab: usize,
    ns: &[u16],
    same_first: bool,
    run: impl Fn(&[Request]) -> (Vec<Got>, Tops),
) {
    let (want, tops) = run(reqs);
    for (i, r) in reqs.iter().enumerate() {
        assert_eq!(r.params.top_logprobs, 0, "{what}: request {}", r.id);
        assert_eq!(
            want[i].0.len(),
            r.params.max_tokens as usize,
            "{what}: request {}",
            r.id
        );
        check_tops(
            what,
            &want[i].0,
            &tops[i],
            0,
            vocab,
            r.params.temperature == 0.0,
        );
    }
    for &n in [1].iter().chain(ns) {
        let (got, tops) = run(&with_top(reqs, n));
        for (i, r) in reqs.iter().enumerate() {
            let at = format!("{what}, top {n}, request {}", r.id);
            assert_eq!(got[i], want[i], "{at}: tokens, logprob bits and end");
            check_tops(
                &at,
                &got[i].0,
                &tops[i],
                n,
                vocab,
                r.params.temperature == 0.0,
            );
        }
        if same_first && n >= 2 {
            for (i, t) in tops.iter().enumerate() {
                assert_eq!(
                    t[0], tops[0][0],
                    "{what}, top {n}: request {i}'s first list"
                );
            }
        }
    }
}

/// The requests of the top-logprob runs from s1's prompt: greedy and sampled, several tokens and one token (the
/// classifier's request).
fn top_requests() -> Vec<Request> {
    vec![
        s1_request(1, 0.0, 0, 12, vec![]),
        s1_request(2, 1.0, 77, 10, vec![]),
        s1_request(3, 0.0, 0, 1, vec![]),
        s1_request(4, 0.7, 5, 1, vec![]),
    ]
}

/// Top logprobs change nothing a request reports but the lists: through the engine on serving's d5 (alone, and in
/// batched DSpark cycles from `dspark_batch_from` 2 on caches with prompt taps: joins and the batched verify) and
/// plain (alone, and in batched steps), greedy and sampled requests report the same tokens, logprob bits and ends with
/// no top logprobs, top-1, and 2, 20 or 256 alternatives, and every list is the token's row ([`check_tops`]).
#[test]
#[ignore = "check-long: serving top-logprob matrix across decode modes and batch sizes"]
fn top_logprobs_keep_every_token_long() {
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    let comm = Identity::new(0, 1);
    let reqs = top_requests();
    let vocab = m.cfg.vocab();
    let configs: [(Mode, usize, usize, &[u16]); 4] = [
        (DEFAULT, 1, usize::MAX, &[2, 20, 256]),
        (DEFAULT, reqs.len(), 2, &[20]),
        (Mode::Plain, 1, usize::MAX, &[2, 20]),
        (Mode::Plain, reqs.len(), usize::MAX, &[20]),
    ];
    for (mode, cap, spec_from, ns) in configs {
        let seen = Arc::new(Mutex::new(Seen::default()));
        let what = format!("{mode}, {cap} at once");
        // alone, every request's first token comes from the same decode of s1's last prompt token
        top_matrix(&what, &reqs, vocab, ns, cap == 1, |reqs| {
            let model = Recorder::new(
                decode_model(m, &comm, Some(d), mode, &[]).unwrap(),
                seen.clone(),
            );
            let config = |inbox: leo_engine::Inbox| inbox.with_dspark_batching(spec_from);
            // batched DSpark joins on caches with prompt taps (a fresh prefill's), not snapshots
            let (got, _, tops) = if spec_from == 2 {
                engine_run_full(model, &mut Prefilled(m, d), reqs, cap, config)
            } else {
                engine_run_full(model, &mut Snapshot(m), reqs, cap, config)
            };
            (got, tops)
        });
        let seen = seen.lock().unwrap();
        let batched = seen.spec_calls.iter().any(|c| c.len() >= 2);
        match (mode, spec_from) {
            (Mode::Plain, _) => {
                assert_eq!(seen.spec_starts, 0, "{what}: plain");
                assert_eq!(
                    (
                        seen.plain_batches.is_empty(),
                        seen.plain_batches.iter().any(|&rows| rows >= 2)
                    ),
                    (cap == 1, cap > 1),
                    "{what}: batched rows"
                );
            }
            (_, 2) => assert!(batched && seen.taps_joins > 0, "{what}: batched cycles"),
            _ => assert!(seen.spec_starts > 0 && !batched, "{what}: cycles alone"),
        }
    }
}

/// The plain path's top-k on real logits against the host reference (`sampling::top_logprobs`, f64 normalization):
/// the same ids, values within 1e-5; the row's own selection (`select_top`) bit for bit, the pick's entry its logprob
/// bit for bit, greedy and sampled. Equal logits rank by id, k past the vocabulary keeps it whole, k below 2 is
/// refused. At B = 2 (the rows kernels) a row asking for alternatives gets the single path's list and pick, bit for
/// bit, and the row beside it its pick alone.
#[test]
fn top_logprobs_match_the_host_reference() {
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    let comm = Identity::new(0, 1);
    let prefill = bundle("refs").file("s1/prefill.safetensors");
    let (ctx, last) = s1_prompt();
    let snapshot = || RankCache::snapshot(Cache::load(&prefill, m).unwrap(), &ctx).unwrap();
    let mut model = decode_model(m, &comm, Some(d), Mode::Plain, &[]).unwrap();
    let mut cache = snapshot();
    let logits = model.decode(last, &mut cache).unwrap();
    let host = logits.0.to_vec::<f32>().unwrap();
    let row = logits.logprob_row().unwrap().to_vec::<f32>().unwrap();
    for pick in [
        RowPick::Greedy,
        RowPick::Sampled {
            temperature: 1.0,
            top_p: 0.95,
            u: 0.42,
        },
    ] {
        for k in [2usize, 5, 20, 256] {
            let mut p = single_pick(&mut model, &logits, pick);
            model.top_lazy(&logits, &mut p, k).unwrap();
            let (token, lp) = model.read_pick(&p).unwrap();
            let got = model.read_top(&p).unwrap();
            let want = leo_engine::sampling::top_logprobs(&host, k).unwrap();
            assert_eq!(got.len(), k, "{pick:?} k {k}");
            assert_eq!(
                got.iter().map(|e| e.0).collect::<Vec<_>>(),
                want.iter().map(|e| e.0).collect::<Vec<_>>(),
                "{pick:?} k {k}: ids"
            );
            for (g, w) in got.iter().zip(&want) {
                assert!((g.1 - w.1).abs() <= 1e-5, "{pick:?} k {k}: {g:?} vs {w:?}");
            }
            assert_eq!(
                got,
                leo_engine::sampling::select_top(&row, k),
                "{pick:?} k {k}: row"
            );
            assert_eq!(
                row[token as usize].to_bits(),
                lp.to_bits(),
                "{pick:?}: the pick's entry"
            );
            if let Some(e) = got.iter().find(|e| e.0 == token) {
                assert_eq!(e.1.to_bits(), lp.to_bits(), "{pick:?} k {k}: listed pick");
            }
        }
    }
    let p = model.greedy_lazy(&logits).unwrap();
    assert!(
        model.read_top(&p).unwrap().is_empty(),
        "no list unless asked"
    );
    let mut q = model.greedy_lazy(&logits).unwrap();
    assert!(model.top_lazy(&logits, &mut q, 1).is_err(), "k 1 refused");
    // Ties rank by id; k past the vocabulary keeps it whole.
    let tied = GpuLogits(leo_mlx::Array::from_slice(
        &[1.0f32, 3.0, 3.0, 2.0, 3.0],
        &[5],
    ));
    let mut t = model.greedy_lazy(&tied).unwrap();
    model.top_lazy(&tied, &mut t, 4).unwrap();
    let ids: Vec<u32> = model.read_top(&t).unwrap().iter().map(|e| e.0).collect();
    assert_eq!(ids, [1, 2, 4, 3], "ties by id");
    let mut t = model.greedy_lazy(&tied).unwrap();
    model.top_lazy(&tied, &mut t, 10).unwrap();
    assert_eq!(
        model.read_top(&t).unwrap().len(),
        5,
        "k past the vocabulary"
    );
    // B = 2, each row from a pick of the single path (row 1 one token further): row 0 asks for 20, row 1 for none; each
    // is the single path's.
    let (mut a, mut b) = (snapshot(), snapshot());
    let l = model.decode(last, &mut a).unwrap();
    let start_a = model.greedy_lazy(&l).unwrap();
    model.decode(last, &mut b).unwrap();
    let l = model.decode(7, &mut b).unwrap();
    let start_b = model.greedy_lazy(&l).unwrap();
    let starts = [&start_a, &start_b];
    let sampled = RowPick::Sampled {
        temperature: 1.0,
        top_p: 0.95,
        u: 0.42,
    };
    for (picks, tops) in [
        ([RowPick::Greedy, sampled], [20u16, 0]),
        ([sampled, RowPick::Greedy], [0, 20]),
        ([RowPick::Greedy, sampled], [20, 256]),
    ] {
        let mut want = vec![];
        for (r, cache) in [a.clone(), b.clone()].iter_mut().enumerate() {
            let l = model.decode_pick(starts[r], cache).unwrap();
            let mut p = single_pick(&mut model, &l, picks[r]);
            if tops[r] >= 2 {
                model.top_lazy(&l, &mut p, usize::from(tops[r])).unwrap();
            }
            want.push((read_all(&mut model, &p), model.read_top(&p).unwrap()));
        }
        let (mut ba, mut bb) = (a.clone(), b.clone());
        let got = model
            .decode_batch(
                &starts,
                &mut [&mut ba, &mut bb],
                &picks,
                Some(&tops),
                TickTrace::default(),
            )
            .unwrap();
        for (r, p) in got.iter().enumerate() {
            let read = (read_all(&mut model, p), model.read_top(p).unwrap());
            assert_eq!(read, want[r], "{picks:?} {tops:?} row {r}");
        }
    }
    let mut c = a.clone();
    assert!(
        model
            .decode_batch(
                &[&start_a],
                &mut [&mut c],
                &[RowPick::Greedy],
                Some(&[]),
                TickTrace::default(),
            )
            .is_err(),
        "a tops list of another length"
    );
}
#[allow(dead_code)]
mod common;

/// Real cold prefills through the engine, including a short part that changes MoE path in the pass.
/// A short greedy/sampled pair with ragged cold prefill (including the small-part MoE path),
/// joins with taps and the shared d5 verify path. The long tier runs the full continuations.
#[test]
fn cold_batched_prefill_supplies_the_joint_dspark_cycle() {
    check_cold_batched_prefill_supplies_the_joint_dspark_cycle([3, 3], 1);
}

#[test]
#[ignore = "check-long: long continuations and rerun of the cold DSpark batch"]
fn cold_batched_prefill_supplies_the_joint_dspark_cycle_long() {
    check_cold_batched_prefill_supplies_the_joint_dspark_cycle([12, 9], 2);
}

fn check_cold_batched_prefill_supplies_the_joint_dspark_cycle(steps: [u32; 2], runs: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let s = setup();
    let (m, d) = (&s.0, &s.1);
    // Prefill uses the rank-1 shard; decode needs the whole head as a single rank.
    let pcomm = whole_head();
    let comm = Identity::new(0, 1);
    let mut reqs = [
        s1_request(1, 0.0, 0, steps[0], vec![]),
        s1_request(2, 0.8, 9, steps[1], vec![]),
    ];
    reqs[0].prompt.truncate(8);
    reqs[1].prompt.truncate(46);
    let run = || {
        let seen = Arc::new(Mutex::new(Seen::default()));
        let mut model = Recorder::new(
            decode_model(m, &comm, Some(d), DEFAULT, &[]).unwrap(),
            seen.clone(),
        );
        model.2 = Some(decode_model(m, &pcomm, Some(d), DEFAULT, &[]).unwrap());
        let mut prefix = Digests(leo_engine::NoCache, Finals::default());
        let (got, sent) = engine_run_with_inbox(model, &mut prefix, &reqs, 2, |inbox| {
            inbox
                .with_dspark_batching(2)
                .with_prefill_batching(2, leo_model::PREFIX_BLOCK)
        });
        let seen = std::mem::take(&mut *seen.lock().unwrap());
        (got, ticks_of(sent), prefix.1, seen)
    };
    let (got, ticks, finals, seen) = run();
    assert_eq!(ticks[0].work, Work::PrefillBatch { ids: vec![1, 2] });
    assert_eq!(ticks[1].work, Work::Spec { ids: vec![1, 2] });
    assert_eq!((seen.taps_joins, seen.spec_starts), (2, 2));

    let mut caches: Vec<_> = reqs.iter().map(|_| m.new_cache()).collect();
    let mut parts: Vec<_> = reqs
        .iter()
        .zip(&mut caches)
        .map(|(r, cache)| leo_model::PrefillPart {
            tokens: &r.prompt[..r.prompt.len() - 1],
            cache,
            taps: true,
        })
        .collect();
    let taps = m.prefill_batch(&mut parts, &pcomm).unwrap();
    let mut starts: HashMap<_, _> = reqs
        .iter()
        .zip(caches.into_iter().zip(taps))
        .map(|(r, (cache, out))| (r.id, (cache, out.taps)))
        .collect();
    let Mode::DSpark(depth) = DEFAULT else {
        panic!("serving default without DSpark")
    };
    let driven = replay_decode(m, d, &reqs, &ticks, &comm, |r, batched| {
        assert!(batched);
        let (cache, taps) = starts.remove(&r.id).unwrap();
        assert!(!taps.is_empty());
        let p = &r.params;
        let sampling = if p.temperature == 0.0 {
            Sampling::Greedy
        } else {
            Sampling::Sampled {
                temperature: p.temperature,
                top_p: p.top_p,
                rng: leo_engine::sampling::rng(p.seed),
            }
        };
        let cycle = Cycle::join(m, d, &cache, &r.prompt, &taps, depth, &[], sampling).unwrap();
        Driven {
            cycle,
            cache,
            tokens: vec![],
        }
    });
    let records = engine_records(&ticks, &seen);
    for (r, (tokens, end)) in reqs.iter().zip(&got) {
        let dr = &driven[&r.id];
        assert_eq!(
            *tokens, dr.tokens,
            "request {}: tokens and logprob bits",
            r.id
        );
        assert!(
            matches!(
                end,
                Event::Done {
                    cached_tokens: 0,
                    reason: FinishReason::Length,
                    ..
                }
            ),
            "{end:?}"
        );
        assert_eq!(records[&r.id], norms(dr.cycle.records()));
        assert_eq!(
            finals[&r.id],
            (dr.cache.digest(), dr.cache.layers[0].offset as usize)
        );
    }
    for _ in 1..runs {
        let (rerun, _, again, _) = run();
        assert_eq!(rerun, got);
        assert_eq!(again, finals);
    }
}
