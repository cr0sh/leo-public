//! The batched step on the reduced model (one Mac, `verify::tests::model()`: full head, whole-wkv Engram, sums the
//! identity). Each sequence is teacher-forced with its own inputs from its own start cache; "alone" is
//! `Model::decode_lazy` of that sequence from the same start cache.
//!
//! Sequences: the decode references' s1, s2, s3 post-prefill caches (window filling vs full, both ratio-2 parities,
//! top-k selection in s3), the verify bundle's 40-random, 300-random and 1101-random prefill caches, and a fresh cache
//! (position 0, no Engram history). A slot may start a sequence a few steps in (decoded alone first), so one batch
//! holds the same sequence at two positions.
//!
//! What holds (measured 2026-12-04):
//! - on the rows kernels every row is its sequence alone bit for bit, at every B (logits, caches);
//! - the batched attention core (the B sequences' attention in one pass) is the per-sequence loop bit for bit, also on
//!   synthetic caches at 2K, 16K and 128K positions (outputs at every layer, caches);
//! - a row's bits do not depend on its slot or its companions at a given B, on any kernels;
//! - the wide tiles (B >= 3) and the MoE tiles (B >= 5) change each layer's output by fp32 summation order only
//!   (per-layer h gaps up to 2.5e-3 rel L2, pre 7e-5); the reduced model's random weights amplify that over 40 layers
//!   (end-to-end logits rel L2 0.17 to 0.29 at the first step, about 1 within 4 steps, against alone), so the
//!   end-to-end comparison is reported, not gated. The real model's gate is the paired ΔNLL against the
//!   single-stream path.

use std::collections::HashMap;
use std::path::PathBuf;

use leo_mlx::{Array, Dtype, ops};
use leo_tp::Identity;

use super::attn::{CoreInputs, attention_core, attn_loop};
use super::{Choice, advance, attn, inputs, rows_step};
use crate::compare::{CacheReport, Thresholds};
use crate::dspark::verify::attn::{output, project};
use crate::dspark::verify::index::TokenStep;
use crate::dspark::verify::tests::{Case, assert_bits, assert_cache_eq, model, raw};
use crate::dspark::verify::{engram, ffn, kernels};
use crate::fixtures::{bundle, json};
use crate::kernels::attn::tests::{Rng, floats, rel_l2};
use crate::kernels::dspark_verify::attn::CompressedParts;
use crate::kernels::dspark_verify::native::Attended;
use crate::kernels::dspark_verify::native::tests as native;
use crate::{Cache, Model};

/// One sequence: its start cache's file (None: a fresh cache) and its teacher-forced inputs.
struct Seq {
    name: String,
    prefill: Option<PathBuf>,
    inputs: Vec<u32>,
}

/// The seven sequences, each with at least `n` inputs (the verify cases: the block's ids, then the prompt's ids again;
/// the fresh cache: s2's inputs).
fn seqs(n: usize) -> Vec<Seq> {
    let refs = bundle("refs");
    let ints = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    };
    let mut out = Vec::new();
    for s in ["s1", "s2", "s3"] {
        let t = json(&refs.file(&format!("{s}/tokens.json")));
        let inputs = ints(&t["decode_input_ids"]);
        assert!(inputs.len() >= n, "{s}: {} inputs for {n}", inputs.len());
        out.push(Seq {
            name: s.to_string(),
            prefill: Some(refs.file(&format!("{s}/prefill.safetensors"))),
            inputs,
        });
    }
    for name in ["40-random", "300-random", "1101-random"] {
        let case = Case::open(name);
        let mut inputs = ints(&case.tokens["block"]);
        let prompt = ints(&case.tokens["prefill_ids"]);
        inputs.extend(prompt.iter().cycle().take(n.saturating_sub(inputs.len())));
        out.push(Seq {
            name: name.to_string(),
            prefill: Some(case.file("prefill")),
            inputs,
        });
    }
    let inputs = out[1].inputs.clone();
    out.push(Seq {
        name: "fresh".to_string(),
        prefill: None,
        inputs,
    });
    out
}

/// A batch slot: sequence `seqs[.0]`, started `.1` steps in.
type Slot = (usize, usize);

pub(super) fn comm() -> Identity {
    Identity::new(1, 2)
}

pub(super) fn tok(t: u32) -> Array {
    Array::from_slice(&[t], &[1])
}

/// The start cache of `slot`: the sequence's prefill cache (or a fresh one), then its first `skip` inputs decoded
/// alone.
fn start(m: &Model, seqs: &[Seq], (s, skip): Slot) -> Cache {
    let seq = &seqs[s];
    let mut c = match &seq.prefill {
        Some(p) => Cache::load_with(p, &m.cfg).unwrap(),
        None => m.new_cache(),
    };
    for &t in &seq.inputs[..skip] {
        m.decode(t, &mut c, &comm()).unwrap();
    }
    c
}

/// One sequence run: per step the logits f32 [V], and the cache after the run.
struct Run {
    steps: Vec<Array>,
    cache: Cache,
}

/// `slot` alone for `n` steps.
fn alone(m: &Model, seqs: &[Seq], slot: Slot, n: usize) -> Run {
    let mut cache = start(m, seqs, slot);
    let inputs = &seqs[slot.0].inputs[slot.1..slot.1 + n];
    let mut steps = Vec::with_capacity(n);
    for &t in inputs {
        let l = m.decode_lazy(&tok(t), &mut cache, &comm()).unwrap();
        let v = l.0.shape().iter().product::<i32>();
        let row = ops::reshape(&l.0, &[v]).unwrap();
        leo_mlx::eval(&[&row]).unwrap();
        steps.push(row);
    }
    Run { steps, cache }
}

/// `slots` together for `n` steps: through `decode_batch` (`choice` None) or on the kernels `choice`. One run per
/// slot.
fn batched(m: &Model, seqs: &[Seq], slots: &[Slot], n: usize, choice: Option<Choice>) -> Vec<Run> {
    let mut caches: Vec<Cache> = slots.iter().map(|&s| start(m, seqs, s)).collect();
    let b = slots.len() as i32;
    let mut steps: Vec<Vec<Array>> = vec![Vec::new(); slots.len()];
    for k in 0..n {
        let tokens: Vec<Array> = slots
            .iter()
            .map(|&(s, skip)| tok(seqs[s].inputs[skip + k]))
            .collect();
        let refs: Vec<&Array> = tokens.iter().collect();
        let mut cs: Vec<&mut Cache> = caches.iter_mut().collect();
        let l = match choice {
            None => m.decode_batch(&refs, &mut cs, &comm()).unwrap(),
            Some(c) => rows_step(m, &refs, &mut cs, &comm(), c).unwrap(),
        };
        let v = l.0.shape()[1];
        assert_eq!(l.0.shape(), [b, v], "logits");
        for (j, out) in steps.iter_mut().enumerate() {
            let j = j as i32;
            let row = ops::slice(&l.0, &[j, 0], &[j + 1, v], &[1, 1]).unwrap();
            let row = ops::reshape(&row, &[v]).unwrap();
            leo_mlx::eval(&[&row]).unwrap();
            out.push(row);
        }
    }
    steps
        .into_iter()
        .zip(caches)
        .map(|(steps, cache)| Run { steps, cache })
        .collect()
}

/// The batch compositions: s2 with a fresh cache (position 0); three, four and six distinct sequences; eight with s2
/// and 1101-random twice, one step apart.
const BATCHES: [&[Slot]; 5] = [
    &[(1, 0), (6, 0)],
    &[(0, 0), (2, 0), (5, 0)],
    &[(1, 0), (4, 0), (0, 0), (3, 0)],
    &[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)],
    &[
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 0),
        (5, 0),
        (1, 1),
        (5, 1),
    ],
];

const ROWS: Choice = Choice {
    tiles: false,
    native: false,
    mma: false,
    attn_loop: false,
    routed: None,
};

/// Every batch of `batches` for `n` steps against each slot alone, on the kernels `choice` (None: the step's own
/// choice for that B). Where those are the rows kernels: every row's logits bit for bit and every cache equal.
/// Prints per B the worst logits rel L2, the bit-equal rows and the worst cache slot against `Thresholds::default()`.
fn against_alone(batches: &[&[Slot]], n: usize, choice: Option<Choice>) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let seqs = seqs(n + 1);
    let mut solo: HashMap<Slot, Run> = HashMap::new();
    for slots in batches {
        let b = slots.len();
        let rows = choice.unwrap_or(Choice::of(b)) == ROWS;
        let runs = batched(&m, &seqs, slots, n, choice);
        let (mut worst_l, mut exact_rows) = (0f64, 0usize);
        let mut worst_cache: Option<(String, f64, f64)> = None;
        let mut passing = 0;
        for (&slot, run) in slots.iter().zip(&runs) {
            let want = solo
                .entry(slot)
                .or_insert_with(|| alone(&m, &seqs, slot, n));
            let what = format!("B{b} {}+{}", seqs[slot.0].name, slot.1);
            for (k, (gl, wl)) in run.steps.iter().zip(&want.steps).enumerate() {
                if rows {
                    assert_bits(&format!("{what} step {k} logits"), gl, wl);
                    continue;
                }
                exact_rows += usize::from(raw(gl) == raw(wl));
                worst_l = worst_l.max(rel_l2(&floats(gl), &floats(wl)));
            }
            if rows {
                assert_cache_eq(&format!("{what} caches"), &run.cache, &want.cache);
                // Already compared all slots bitwise. Avoid dequantizing the same cache
                // again for a diagnostic that can only report zero error.
                continue;
            }
            let report: CacheReport = run.cache.compare(&want.cache);
            passing += usize::from(report.passes(Thresholds::default()));
            let w = report.worst().unwrap();
            if worst_cache.as_ref().is_none_or(|c| w.rel_l2 > c.1) {
                worst_cache = Some((
                    format!("{what} layer {} slot {}", w.layer, w.slot),
                    w.rel_l2,
                    w.bytes_equal_frac,
                ));
            }
        }
        if rows {
            println!("B{b} vs alone ({choice:?}), {n} steps: logits and caches bit-equal");
            continue;
        }
        let (at, rel, bytes) = worst_cache.unwrap();
        println!(
            "B{b} vs alone ({choice:?}), {n} steps: worst logits rel L2 {worst_l:.3e}; \
             {exact_rows} of {} logits rows bit-equal; caches within Thresholds::default() {passing} of {b}; \
             worst cache {at}: rel L2 {rel:.3e}, bytes {bytes:.6}",
            b * n
        );
    }
}

/// B = 1 is `Model::decode` itself: s2 for 3 steps, every step's logits bits and the cache digest after the run, and
/// a step's logits are `decode_lazy_taps`'. The probe's forced rows kernels at B = 1 give the same bits. And the
/// step's refusals: no tokens, more than `MAX_BATCH`, more tokens than caches, an i32 token, leaving the caches
/// untouched.
#[test]
fn decode_batch_b1_is_decode() {
    use crate::probe::batch::{Force, Moe, Proj, step};
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let seqs = seqs(5);
    let seq = &seqs[1];
    let (mut a, mut b) = (start(&m, &seqs, (1, 0)), start(&m, &seqs, (1, 0)));
    for (k, &t) in seq.inputs[..3].iter().enumerate() {
        let want = m.decode(t, &mut a, &comm()).unwrap().0;
        let v = want.shape()[0];
        let got = m
            .decode_batch(&[&tok(t)], &mut [&mut b], &comm())
            .unwrap()
            .0;
        assert_bits(
            &format!("s2 step {k} logits"),
            &got,
            &ops::reshape(&want, &[1, v]).unwrap(),
        );
    }
    assert_eq!(a.digest(), b.digest(), "cache digests");
    let t = tok(seq.inputs[3]);
    let (want, _) = m.decode_lazy_taps(&t, &mut a, &comm()).unwrap();
    let got = m.decode_batch(&[&t], &mut [&mut b], &comm()).unwrap();
    let v = want.0.shape()[0];
    assert_bits("logits", &got.0, &ops::reshape(&want.0, &[1, v]).unwrap());
    let t = tok(seq.inputs[4]);
    let want = m.decode_lazy(&t, &mut a, &comm()).unwrap().0;
    let rows = Force {
        proj: Some(Proj::Rows),
        moe: Some(Moe::Rows),
        attn: None,
    };
    let got = step(&m, &[&t], &mut [&mut b], &comm(), rows).unwrap().0;
    assert_bits(
        "forced rows logits",
        &got,
        &ops::reshape(&want, &[1, v]).unwrap(),
    );
    assert_eq!(
        a.digest(),
        b.digest(),
        "cache digests after the forced step"
    );

    let digest = b.digest();
    let many: Vec<Array> = (0..=crate::MAX_BATCH).map(|_| tok(5)).collect();
    let mut copies: Vec<Cache> = (0..=crate::MAX_BATCH).map(|_| b.clone()).collect();
    let refs: Vec<&Array> = many.iter().collect();
    let mut cs: Vec<&mut Cache> = copies.iter_mut().collect();
    assert!(m.decode_batch(&refs, &mut cs, &comm()).is_err(), "9 rows");
    assert!(m.decode_batch(&[], &mut [], &comm()).is_err(), "no rows");
    assert!(
        m.decode_batch(&refs[..2], &mut cs[..1], &comm()).is_err(),
        "2 tokens, 1 cache"
    );
    let bad = Array::from_slice(&[5i32], &[1]);
    let (mut c1, mut c2) = (b.clone(), b.clone());
    assert!(
        m.decode_batch(&[&tok(5), &bad], &mut [&mut c1, &mut c2], &comm())
            .is_err(),
        "i32 token"
    );
    assert_eq!(c1.digest(), digest, "a refused step changed a cache");
    assert_eq!(b.digest(), digest);
}

/// On the rows kernels each row is its sequence alone bit for bit: B = 2 through `decode_batch` (rows are its own
/// choice there; s2 beside a fresh cache), logits and caches over 2 steps.
#[test]
fn decode_batch_rows_are_alone() {
    assert_eq!(Choice::of(2), ROWS);
    against_alone(&[BATCHES[0]], 2, None);
}

/// [`decode_batch_rows_are_alone`] at B = 8 (forced; the same sequence twice, one step apart).
#[test]
fn decode_batch_rows_are_alone_b8() {
    against_alone(&[BATCHES[4]], 2, Some(ROWS));
}

/// [`decode_batch_rows_are_alone`] for every composition over 129 steps (the references' 130 inputs, one taken by the
/// slots started a step in; s1 crosses its window's filling-to-full transition).
#[test]
#[ignore = "check-long: 129 steps of every composition on the rows kernels against alone"]
fn decode_batch_rows_are_alone_long() {
    against_alone(&BATCHES, 129, Some(ROWS));
}

/// Gates of the per-layer gaps between the step's kernels and the rows kernels on the same layer input, about ten
/// times the worst measured (2026-12-04, reduced model, B = 3 to 8): h (the layer's output rows) and the next pre.
const MAX_GAP_H: f64 = 2e-2;
const MAX_GAP_PRE: f64 = 1e-3;

/// The step's own kernels against the rows kernels (each row alone, see [`decode_batch_rows_are_alone`]) layer by
/// layer ([`layer_gaps`]) at B = 3 (wide tiles) and B = 8 (wide tiles and MoE tiles).
#[test]
fn decode_batch_matches_alone() {
    layer_gaps(&[BATCHES[1], BATCHES[4]], false);
}

/// [`decode_batch_matches_alone`] at B = 8 with the projections on the tensor unit, where only `probe batch-ops --kernels
/// native` runs a step's: seven calls of its kernels per layer, one of them the pack of the bq kernels' output.
#[test]
fn tensor_unit_step_matches_alone() {
    native::CALLS.set(0);
    native::PACKS.set(0);
    layer_gaps(&[BATCHES[4]], true);
    let layers = model().cfg.n_layers();
    let counts = (native::CALLS.get(), native::PACKS.get());
    assert_eq!(counts, (7 * layers, layers));
}

/// [`layer_gaps`] at every B from 3, then 129 steps of every composition end to end against alone, reported (the
/// random weights amplify the per-layer gaps).
#[test]
#[ignore = "check-long: the layer gaps at every B and 129 batched steps of every composition against alone"]
fn decode_batch_matches_alone_long() {
    layer_gaps(&BATCHES[1..], false);
    against_alone(&BATCHES, 129, None);
}

/// For each batch of `batches`, the first step layer by layer: each layer runs on the step's own kernels and on the
/// rows kernels from the same input (the rows output of the layer before); its output rows h and next pre stay
/// within [`MAX_GAP_H`] / [`MAX_GAP_PRE`] rel L2 of the rows'. Prints the worst per B. `tensor_unit`: with the
/// projections there.
fn layer_gaps(batches: &[&[Slot]], tensor_unit: bool) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let _native = tensor_unit.then(|| native::On::new(&m));
    let seqs = seqs(2);
    let mut bad = Vec::new();
    for slots in batches {
        let b = slots.len();
        let choice = Choice {
            native: tensor_unit,
            ..Choice::of(b)
        };
        let mut c_rows: Vec<Cache> = slots.iter().map(|&s| start(&m, &seqs, s)).collect();
        let mut c_own: Vec<Cache> = slots.iter().map(|&s| start(&m, &seqs, s)).collect();
        let tokens: Vec<Array> = slots.iter().map(|&(s, k)| tok(seqs[s].inputs[k])).collect();
        let refs: Vec<&Array> = tokens.iter().collect();
        let inp = {
            let cs: Vec<&mut Cache> = c_rows.iter_mut().collect();
            inputs(&m, &refs, &cs).unwrap()
        };
        let guard = kernels(&m).unwrap();
        let k = &guard.2;
        let mut input = inp.rows;
        let (mut s_rows, mut s_own) =
            (vec![TokenStep::default(); b], vec![TokenStep::default(); b]);
        let (mut p_rows, mut p_own) = (None, None);
        let (mut worst_h, mut worst_pre) = ((0f64, 0usize), 0f64);
        for l in 0..m.cfg.n_layers() {
            if m.cfg.engram_layers().contains(&l) {
                input.h = engram::run(&m, &k.proj, l, &input.h, &inp.engram, &comm()).unwrap();
            }
            let table = &inp.rope[usize::from(m.cfg.compress_ratio(l) > 0)];
            let layer = |c: Choice,
                         caches: &mut Vec<Cache>,
                         steps: &mut Vec<TokenStep>,
                         parts: &mut Option<CompressedParts>| {
                let mut cs: Vec<&mut Cache> = caches.iter_mut().collect();
                let a =
                    attn::attn_block(&m, k, l, &input, table, &mut cs, steps, parts, &comm(), c)
                        .unwrap();
                let out = ffn::ffn_block(&m, k, l, &input, &a, &comm(), c.mma).unwrap();
                advance(&mut cs, l, &inp.positions).unwrap();
                out
            };
            let rows = layer(ROWS, &mut c_rows, &mut s_rows, &mut p_rows);
            let own = layer(choice, &mut c_own, &mut s_own, &mut p_own);
            let eh = rel_l2(&floats(&own.h), &floats(&rows.h));
            let ep = rel_l2(&floats(&own.pre), &floats(&rows.pre));
            if eh > worst_h.0 {
                worst_h = (eh, l);
            }
            worst_pre = worst_pre.max(ep);
            if eh > MAX_GAP_H || ep > MAX_GAP_PRE {
                bad.push(format!("B{b} layer {l}: h {eh:.3e} pre {ep:.3e}"));
            }
            input = rows;
        }
        println!(
            "B{b} {choice:?} vs rows per layer: worst h rel L2 {:.3e} (layer {}), pre {worst_pre:.3e}",
            worst_h.0, worst_h.1
        );
    }
    assert!(bad.is_empty(), "layer gaps:\n{}", bad.join("\n"));
}

/// Pairs of batches holding s2 in the first slot and in the last among other sequences: B = 2 (rows kernels), 3 (wide
/// tiles), 6 and 8 (wide and MoE tiles; companions started a step in).
const SLOT_PAIRS: [(&[Slot], &[Slot]); 4] = [
    (&[(1, 0), (0, 0)], &[(3, 0), (1, 0)]),
    (&[(1, 0), (0, 0), (2, 0)], &[(3, 0), (4, 0), (1, 0)]),
    (
        &[(1, 0), (0, 0), (2, 0), (3, 0), (4, 0), (5, 0)],
        &[(5, 0), (4, 0), (0, 1), (2, 0), (3, 1), (1, 0)],
    ),
    (
        &[
            (1, 0),
            (0, 0),
            (2, 0),
            (3, 0),
            (4, 0),
            (5, 0),
            (1, 1),
            (5, 1),
        ],
        &[
            (5, 1),
            (4, 0),
            (0, 1),
            (2, 0),
            (3, 1),
            (5, 0),
            (0, 0),
            (1, 0),
        ],
    ),
];

/// A row's bits do not depend on its slot or its companions, for a fixed B: s2 in the first slot of one batch of
/// `pairs` and in the last of the other gives the same logits bits at each of `n` steps and the same cache.
fn slot_invariance(pairs: &[(&[Slot], &[Slot])], n: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let seqs = seqs(n + 2);
    for (first, last) in pairs {
        let b = first.len();
        let x = batched(&m, &seqs, first, n, None);
        let y = batched(&m, &seqs, last, n, None);
        let (x, y) = (&x[0], &y[b - 1]);
        for (k, (xl, yl)) in x.steps.iter().zip(&y.steps).enumerate() {
            assert_bits(&format!("B{b} step {k} logits"), xl, yl);
        }
        assert_cache_eq(&format!("B{b} caches"), &x.cache, &y.cache);
    }
}

/// [`slot_invariance`] at B = 3 and 8 over 2 steps: served output at a given B does not depend on the batch's
/// composition (B = 2 runs the rows kernels, each row its sequence alone).
#[test]
fn decode_batch_slot_and_companion_invariance() {
    slot_invariance(&[SLOT_PAIRS[1], SLOT_PAIRS[3]], 2);
}

/// [`slot_invariance`] of every pair over 8 steps.
#[test]
#[ignore = "check-long: slot and companion invariance at every B over 8 steps"]
fn decode_batch_slot_and_companion_invariance_long() {
    slot_invariance(&SLOT_PAIRS, 8);
}

/// Two runs of the same batch of six give the same bits: every row's logits at each of 2 steps and every cache.
#[test]
fn decode_batch_deterministic() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let seqs = seqs(3);
    let slots = BATCHES[3];
    let x = batched(&m, &seqs, slots, 2, None);
    let y = batched(&m, &seqs, slots, 2, None);
    for (j, (x, y)) in x.iter().zip(&y).enumerate() {
        for (k, (xl, yl)) in x.steps.iter().zip(&y.steps).enumerate() {
            assert_bits(&format!("row {j} step {k} logits"), xl, yl);
        }
        assert_cache_eq(&format!("row {j} caches"), &x.cache, &y.cache);
    }
}

/// The start positions of [`index_keys_are_queued_each_step`]: one step appends keys that make 511, 512 and 513
/// visible on the ratio-1 layer (positions 510 to 512) and on the ratio-2 layers (1,021, 1,023 and 1,025), beside two
/// positions where the ratio-2 layers append none.
const WIDTHS_AT: [usize; 8] = [510, 511, 512, 1020, 1021, 1022, 1023, 1025];

/// A batched step queues the index keys it appends: up to 512 visible keys a row's selection is known without them, also
/// beside rows that score theirs, so nothing else would evaluate them. Without evaluating the logits or the views, every
/// view is available once the queued work has run. A step of one row runs the single path, which scores the keys: they
/// are available with its logits.
#[test]
fn index_keys_are_queued_each_step() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let starts = core_starts(&m, 1, &WIDTHS_AT);
    let start = &starts[starts.len() - WIDTHS_AT.len()..];
    let tokens: Vec<Array> = (0..8).map(|i| tok(1000 + 37 * i)).collect();
    let refs: Vec<&Array> = tokens.iter().collect();
    let mut widths = std::collections::BTreeSet::new();
    let mut check = |what: &str, caches: &[Cache]| {
        leo_mlx::synchronize().unwrap();
        for (c, pos) in caches.iter().zip(WIDTHS_AT) {
            for &l in m.cfg.kv_source_layers() {
                let ratio = m.cfg.ratio(l);
                let view = c.layers[l].index_k.view();
                let rows = view.shape()[1] as usize;
                assert_eq!(rows, (pos + 1) / ratio, "{what}: layer {l} at {pos}");
                assert!(view.is_available(), "{what}: layer {l} at {pos}");
                if (pos + 1).is_multiple_of(ratio) {
                    widths.insert((ratio, rows));
                }
            }
        }
    };
    let fresh = || -> Vec<Cache> { start.iter().map(|s| s.1.clone()).collect() };
    let mut caches = fresh();
    let mut cs: Vec<&mut Cache> = caches.iter_mut().collect();
    let _logits = m.decode_batch(&refs, &mut cs, &comm()).unwrap();
    check("eight rows", &caches);
    let mut caches = fresh();
    let logits: Vec<Array> = caches
        .iter_mut()
        .zip(&refs)
        .map(|(c, t)| m.decode_batch(&[*t], &mut [c], &comm()).unwrap().0)
        .collect();
    leo_mlx::async_eval(&logits.iter().collect::<Vec<_>>()).unwrap();
    check("one row", &caches);
    for (ratio, width) in [(1, 511), (1, 512), (1, 513), (2, 511), (2, 512), (2, 513)] {
        assert!(widths.contains(&(ratio, width)), "ratio {ratio}: {width}");
    }
}

// ---- the batched attention core against the per-sequence loop ----

/// The probes' forced per-sequence attention loop gives the step's bits (the batched core is the loop bit for bit): a
/// batch of six on the step's kernels with the loop forced (`Choice::attn_loop`, as `probe batch --attn loop` forces
/// it) against `decode_batch`, logits at each of 2 steps and every cache.
#[test]
fn forced_attn_loop_is_the_step() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let seqs = seqs(3);
    let slots = BATCHES[3];
    let forced = Choice {
        attn_loop: true,
        ..Choice::of(slots.len())
    };
    let x = batched(&m, &seqs, slots, 2, None);
    let y = batched(&m, &seqs, slots, 2, Some(forced));
    for (j, (x, y)) in x.iter().zip(&y).enumerate() {
        for (k, (xl, yl)) in x.steps.iter().zip(&y.steps).enumerate() {
            assert_bits(&format!("row {j} step {k} logits"), xl, yl);
        }
        assert_cache_eq(&format!("row {j} caches"), &x.cache, &y.cache);
    }
}

/// `n` random bytes.
fn random_bytes(rng: &mut Rng, n: usize) -> Vec<u8> {
    (0..n.div_ceil(8))
        .flat_map(|_| rng.step().to_le_bytes())
        .take(n)
        .collect()
}

/// `n` packed rows u8 [1, n, width]: `width - scales` random value bytes (`value`: one byte; None: any), then
/// `scales` scale bytes from `scale`.
fn packed(
    rng: &mut Rng,
    n: usize,
    width: usize,
    scales: usize,
    value: Option<fn(&mut Rng) -> u8>,
    scale: fn(&mut Rng) -> u8,
) -> Array {
    let mut b = Vec::with_capacity(n * width);
    for _ in 0..n {
        match value {
            Some(v) => b.extend((0..width - scales).map(|_| v(rng))),
            None => b.extend(random_bytes(rng, width - scales)),
        }
        b.extend((0..scales).map(|_| scale(rng)));
    }
    Array::from_slice(&b, &[1, n as i32, width as i32])
}

/// A synthetic start cache at position `pos` shaped as `template` (a prefilled cache: which layers hold compressed rows
/// and index keys, the Engram history): every layer's window min(pos, window) valid packed rows (fp8 values, E8M0
/// scales), each layer holding compressed rows (fp4 values, e4m3 scales) or index keys (fp4 values, E8M0 scales)
/// pos / ratio of them, and a ratio > 1 layer's pending slots pos % ratio rows. Much cheaper than a prefill.
fn synthetic(m: &Model, template: &Cache, pos: usize, seed: u64) -> Cache {
    let mut rng = Rng(seed);
    let window = m.cfg.window();
    let head = m.cfg.head_dim();
    let mut c = template.clone();
    for (l, lc) in c.layers.iter_mut().enumerate() {
        let held = lc.offset as usize / lc.ratio.max(1);
        lc.offset = pos as i32;
        let width = lc.window.shape()[2] as usize;
        assert_eq!(width, head + head / 32, "layer {l}: window row");
        lc.window = packed(
            &mut rng,
            pos.min(window),
            width,
            head / 32,
            Some(Rng::fp8_code),
            |r| 124 + r.below(4) as u8,
        );
        let (has_kv, has_keys) = (lc.kv.rows() > 0, lc.index_k.rows() > 0);
        assert!(
            lc.ratio > 0 || !(has_kv || has_keys),
            "layer {l}: compressed rows without a ratio"
        );
        for (has, rows) in [(has_kv, lc.kv.rows()), (has_keys, lc.index_k.rows())] {
            assert!(
                !has || rows as usize == held,
                "layer {l}: {rows} rows, not offset / ratio"
            );
        }
        if lc.ratio == 0 {
            continue;
        }
        let n = pos / lc.ratio;
        if has_kv {
            // 512 fp4 values, 32 e4m3 scales with exponent field 5..=8
            let width = lc.kv.view().shape()[2] as usize;
            let e4m3 = |r: &mut Rng| ((5 + r.below(4) as u8) << 3) | r.below(8) as u8;
            lc.kv.set(packed(&mut rng, n, width, width / 9, None, e4m3));
        }
        if has_keys {
            // 128 fp4 values, 4 E8M0 scales
            let width = lc.index_k.view().shape()[2] as usize;
            let e8m0 = |r: &mut Rng| 120 + r.below(10) as u8;
            lc.index_k
                .set(packed(&mut rng, n, width, width / 17, None, e8m0));
        }
        if lc.ratio > 1 {
            let shape = [1, (pos % lc.ratio) as i32, head as i32];
            let rows = (pos % lc.ratio) * head;
            assert_eq!(lc.pend_kv.dtype(), Dtype::F32);
            lc.pend_kv = Array::from_slice(&rng.uniforms(rows, 1.0), &shape);
            lc.pend_gate = Array::from_slice(&rng.uniforms(rows, 1.0), &shape);
        }
    }
    c
}

/// The start caches of the sequences `which` (indices as in [`seqs`]).
pub(crate) fn recorded_starts(m: &Model, which: &[usize]) -> Vec<Cache> {
    let seqs = seqs(1);
    which.iter().map(|&s| start(m, &seqs, (s, 0))).collect()
}

/// The start caches of the core tests: the seven sequences' (indices as in [`seqs`]), then synthetic caches at the
/// positions `synthetic_at` (shaped as 1101-random's, with s2's inputs); each with its name and inputs.
pub(crate) fn core_starts(
    m: &Model,
    n: usize,
    synthetic_at: &[usize],
) -> Vec<(String, Cache, Vec<u32>)> {
    let seqs = seqs(n);
    let mut out: Vec<(String, Cache, Vec<u32>)> = (0..seqs.len())
        .map(|s| {
            let c = start(m, &seqs, (s, 0));
            (seqs[s].name.clone(), c, seqs[s].inputs.clone())
        })
        .collect();
    let template = out[5].1.clone();
    for (i, &pos) in synthetic_at.iter().enumerate() {
        let c = synthetic(m, &template, pos, 0x5eed_c0de + i as u64);
        out.push((format!("synthetic {pos}"), c, seqs[1].inputs.clone()));
    }
    out
}

/// Each batch of `batches` (indices into [`core_starts`]) for `n` steps, teacher-forced: at every layer the batched
/// attention core and the per-sequence loop ([`attn_loop`]) run on copies of the same caches from the same
/// projected rows; their outputs are equal bit for bit at every layer, and the caches (slots 1-5 of every layer)
/// after every step. The step goes on from the batched core's output.
fn core_against_loop(synthetic_at: &[usize], batches: &[&[usize]], n: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let starts = core_starts(&m, n + 1, synthetic_at);
    let guard = kernels(&m).unwrap();
    let k = &guard.2;
    for slots in batches {
        let b = slots.len();
        let names: Vec<&str> = slots.iter().map(|&s| starts[s].0.as_str()).collect();
        let mut core: Vec<Cache> = slots.iter().map(|&s| starts[s].1.clone()).collect();
        let mut looped: Vec<Cache> = core.clone();
        for step in 0..n {
            let tokens: Vec<Array> = slots
                .iter()
                .map(|&s| tok(*starts[s].2.get(step).expect("an input per step")))
                .collect();
            let refs: Vec<&Array> = tokens.iter().collect();
            let inp = {
                let cs: Vec<&mut Cache> = core.iter_mut().collect();
                inputs(&m, &refs, &cs).unwrap()
            };
            let mut rows = inp.rows;
            let (mut s_core, mut s_loop) =
                (vec![TokenStep::default(); b], vec![TokenStep::default(); b]);
            let mut parts = None;
            for l in 0..m.cfg.n_layers() {
                if m.cfg.engram_layers().contains(&l) {
                    rows.h = engram::run(&m, &k.proj, l, &rows.h, &inp.engram, &comm()).unwrap();
                }
                let table = &inp.rope[usize::from(m.cfg.compress_ratio(l) > 0)];
                let p = project(&m, k, l, &rows, table.0.clone(), table.1.clone(), false).unwrap();
                let ci = CoreInputs {
                    x: p.x.as_ref(),
                    qr: &p.qr,
                    q: &p.q,
                    packed: &p.packed,
                    cos: &p.cos,
                    sin: &p.sin,
                };
                let mut cs: Vec<&mut Cache> = core.iter_mut().collect();
                let got = attention_core(&m, k, l, &ci, &mut cs, &mut s_core, &mut parts).unwrap();
                let mut ls: Vec<&mut Cache> = looped.iter_mut().collect();
                let want = attn_loop(&m, k, l, &ci, &mut ls, &mut s_loop).unwrap();
                assert_bits(&format!("{names:?} step {step} layer {l} oq"), &got, &want);
                let a = output(&m, k, l, &Attended::Rows(got), p, &comm(), false).unwrap();
                rows = ffn::ffn_block(&m, k, l, &rows, &a, &comm(), false).unwrap();
                advance(&mut cs, l, &inp.positions).unwrap();
                advance(&mut ls, l, &inp.positions).unwrap();
            }
            for ((c, d), h) in core.iter_mut().zip(&mut looped).zip(inp.histories) {
                c.layers[0].history = h.clone();
                d.layers[0].history = h;
            }
            leo_mlx::eval(&[&rows.h]).unwrap();
            for (j, (c, d)) in core.iter().zip(&looped).enumerate() {
                assert_cache_eq(&format!("{names:?} step {step} row {j} caches"), c, d);
            }
        }
        println!("batched core = loop: {names:?}, {n} steps");
    }
}

/// Compositions shared by both core comparisons. The last row count also crosses
/// the candidate block cap (16,384 keys), with fresh and filled neighbours.
pub(crate) const CORE_BATCHES: &[&[usize]] = &[
    &[0, 7],
    &[1, 2, 8],
    &[0, 1, 2, 3, 7, 8],
    &[8, 6, 5, 4, 3, 2, 1, 7],
];

/// Small and maximum batches, fresh and filling/full windows, both compression parities and
/// 2K/16K ragged selections. The full three-step comparison runs in check-long.
#[test]
fn batched_attn_matches_loop() {
    core_against_loop(&[2050, 16387], &[CORE_BATCHES[0], CORE_BATCHES[3]], 1);
}

/// [`core_against_loop`] at B = 2, 3, 6 and 8 over 3 steps: s1 (window filling), s2 and s3 (full window, both ratio-2
/// parities, top-k), the verify caches, a fresh cache and synthetic caches at 2K and 16K positions.
#[test]
#[ignore = "check-long: original three-step batched attention matrix at 2K and 16K"]
fn batched_attn_matches_loop_three() {
    core_against_loop(&[2050, 16387], CORE_BATCHES, 3);
}

/// [`batched_attn_matches_loop`] with a synthetic 128K cache too, over 32 steps.
#[test]
#[ignore = "check-long: the batched attention core against the per-sequence loop with a 128K cache, 32 steps"]
fn batched_attn_matches_loop_long() {
    core_against_loop(
        &[2050, 16387, 131_073],
        &[
            &[0, 9],
            &[1, 2, 8],
            &[9, 6, 5, 4, 3, 2, 1, 7],
            &[0, 1, 2, 3, 4, 5, 8, 9],
        ],
        32,
    );
}
