//! A sampled request that runs alone ([`survival`]) through the real cycle: every width and accepted count with its
//! rollback, and the width each block chooses. The hand-over to and from calls of several streams: `super::groups`.

use super::groups::{ONE_TOKEN, chosen};
use super::*;
use crate::dspark::shortlist::Rows;
use crate::dspark::survival::{DEPTH, Rule};
use crate::dspark::verify::tests::graph_of;
use leo_mlx::graph;

/// The tokens a request may emit per step: too few left after its cycle for a context copy.
const EMIT: usize = 8;

pub(super) fn limits(max_emit: usize) -> Limits<'static> {
    Limits {
        max_emit,
        stop: &|_| false,
    }
}

/// Every width K = 1 ..= 4 with every accepted count m = 0 ..= K, one cycle each: the drafts are the text's own next
/// tokens up to a wrong one (at a temperature that leaves the target one token). The cycle emits the text, records R
/// and m, and drafts 4 deep again. After all of them the cache is bit for bit the one of the same text generated a
/// token per cycle, and the rings those of the kept rows, so each rollback left nothing behind. Both runs verify on the
/// wide tiles, whose rows do not depend on R.
#[test]
fn every_width_rolls_back() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let s2 = activated(&m, &d);
    let seen = rolls_back(&m, &d, |sampling| s2.cycle(&d, 5, sampling));
    assert!(seen.iter().all(|p| p.is_none()));
}

/// The runs of [`every_width_rolls_back`] from requests that `start` makes. Returns the rows that the first block and each
/// one a cycle issued scored, of the second run.
pub(super) fn rolls_back(
    m: &Model,
    d: &Draft,
    start: impl Fn(Sampling) -> (Cycle, Cache),
) -> Vec<Option<Rows>> {
    let comm = Identity::new(0, 1);
    let cases: Vec<(usize, usize)> = (1..=DEPTH)
        .flat_map(|k| (0..=k).map(move |m| (k, m)))
        .collect();
    let total: usize = cases.iter().map(|&(_, m)| m + 1).sum();
    // the drafts of a cycle and the drafts it accepts; the limit leaves no room for a context copy behind it
    let run = |drafts: &mut dyn FnMut(usize) -> (Vec<u32>, usize), cycles: usize| {
        let (mut c, mut cache) = start(sampled(5, 0.001, 0.95));
        let rings = c.rings().clone();
        c.keep_rows().unwrap();
        c.test.tile_rows = Some(1);
        let (mut text, mut seen) = (vec![], vec![listed::path(&c)]);
        for i in 0..cycles {
            let (x, accepted) = drafts(i);
            c.test.drafts.push_back(x);
            let lim = limits(accepted + 2);
            let e = c.step(m, d, &mut cache, &lim, &comm).unwrap();
            assert!(!e.ended);
            text.extend(e.tokens);
            seen.push(listed::path(&c));
        }
        let history = d.ring_history(&rings, &c.take_rows()).unwrap();
        let want = history.rings(c.rings().offset()).unwrap();
        for (got, want) in c.rings().keys().iter().zip(want.keys()) {
            assert_bits("rings", got.as_ref().unwrap(), want.as_ref().unwrap());
        }
        assert!(c.records().iter().all(|r| r.survival && r.depth == DEPTH));
        assert_eq!(draws(&c), draws_expected(&c) - 2);
        assert_eq!((c.depth, c.next_rule), (DEPTH, Some(Rule::Alone)));
        (c, cache, text, seen)
    };
    const WRONG: u32 = 17;
    let (plain, plain_cache, text, _) = run(&mut |_| (vec![WRONG], 0), total);
    assert!(plain.records().iter().all(|r| r.accepted == 0));
    assert!(!text.contains(&WRONG));

    let mut at = 0;
    let (c, cache, got, seen) = run(
        &mut |i| {
            let (k, m) = cases[i];
            let mut x = vec![WRONG; k];
            x[..m].copy_from_slice(&text[at..at + m]);
            at += m + 1;
            (x, m)
        },
        cases.len(),
    );
    assert_eq!(got, text);
    let records: Vec<_> = c
        .records()
        .iter()
        .map(|r| (r.rows - 1, r.accepted))
        .collect();
    assert_eq!(records, cases);
    assert!(c.records().iter().any(|r| r.adopted));
    assert_cache_eq("after every rollback", &cache, &plain_cache);
    seen
}

/// The width a cycle verifies is the rule's on the block's own confidences and head, computed again in f64: where
/// nothing is accepted and, with one token everywhere, where all is. The first block is 4 deep, and the log has the
/// verified rows' values.
#[test]
fn a_block_chooses_its_width() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let s2 = activated(&m, &d);
    let mut widths = std::collections::BTreeSet::new();
    for (biases, cycles) in [(&BIASES, 6), (&ONE_TOKEN, 2)] {
        let (mut c, mut cache) = s2.cycle_with(&d, 5, biases, sampled(9, 1.0, 0.95));
        assert_eq!((c.rule(), draws(&c)), ("survival", DEPTH as u128));
        for i in 0..cycles {
            let want = chosen(&c, 1);
            c.step(&m, &d, &mut cache, &limits(EMIT), &comm).unwrap();
            let r = &c.records()[i];
            assert_eq!((r.depth, r.rows), (DEPTH, want + 1), "cycle {i}: {r:?}");
            assert_eq!((r.conf.len(), r.head.len()), (want, want), "cycle {i}");
            assert!(!r.copy && r.survival);
            widths.insert(want);
        }
        let all = c.records().iter().all(|r| r.accepted == r.rows - 1);
        assert_eq!(all, biases == &ONE_TOKEN);
    }
    assert!(widths.contains(&DEPTH), "{widths:?}");
    // the rule is for sampled requests of depth 4 or more
    for (depth, sampling, rule) in [
        (4, sampled(1, 1.0, 0.95), "survival"),
        (3, sampled(1, 1.0, 0.95), "adapt"),
        (5, Sampling::Greedy, "adapt"),
    ] {
        let (c, _) = s2.cycle(&d, depth, sampling);
        let block = c.probe_block().unwrap();
        assert_eq!(c.rule(), rule);
        assert_eq!(block.head.is_some(), rule == "survival");
        assert_eq!(block.drafts.shape(), [depth.min(5) as i32]);
    }
}

/// The log-probability of every emitted token is the target's at its place, computed again token by token on the
/// kernels its cycle ran on: plain decode's for R = 2, the wide tiles' from R = 3 on. On the reduced model's random
/// weights the two differ by far more than rounding (a last bit flips an expert's choice), so a cycle's own band has to
/// be followed.
#[test]
fn logprobs_are_the_targets() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let s2 = activated(&m, &d);
    let (mut c, mut cache) = s2.cycle(&d, 5, sampled(3, 1.0, 0.95));
    c.test.widths = [1, 3, 1, 2, 4, 1].into();
    let (mut at, mut input) = (s2.base.clone(), s2.next_main);
    let mut worst = [0f64; 2];
    for i in 0..6 {
        let e = c.step(&m, &d, &mut cache, &limits(EMIT), &comm).unwrap();
        let tiles = c.records()[i].rows >= crate::kernels::dspark_verify::SAMPLED_TILE_ROWS;
        for (&t, &lp) in e.tokens.iter().zip(&e.logprobs) {
            let rows = biased_logits(&m, &at, input);
            let (wide, after) = biased_logits_tiles(&m, &at, input);
            let off = [rows, wide].map(|l| {
                let lse = crate::dspark::sample::tests::logsumexp(&l);
                (f64::from(l[t as usize]) - lse - f64::from(lp)).abs()
            });
            let own = usize::from(tiles);
            assert!(off[own] < 1e-3, "cycle {i}, tiles {tiles}: off by {off:?}");
            worst = [worst[0].max(off[own]), worst[1].max(off[1 - own])];
            match tiles {
                true => at = after,
                false => {
                    let input = Array::from_slice(&[input], &[1]);
                    m.decode_lazy(&input, &mut at, &comm).unwrap();
                }
            }
            input = t;
        }
    }
    eprintln!(
        "largest difference on the cycle's own kernels {:.1e}, on the others {:.1e}",
        worst[0], worst[1]
    );
}

/// Steps a request from s2's state twice, with the committed rows' keys beside the gather and with them behind the packet
/// ([`Hooks::keys_behind`]), and compares all of it after every step: the tokens and log-probabilities or the error, the
/// record, the random stream, the next block or copy, the rings, the next token and the cache. `set` prepares the request,
/// `limits` are its steps'. Returns the records and which verifies made the keys.
pub(super) fn both_orders(
    (m, d, s2): (&Model, &Draft, &Activated),
    what: &str,
    policy: Policy,
    biases: &[(u32, f32)],
    set: &dyn Fn(&mut Cycle),
    limits: &[Limits],
) -> (Vec<CycleRecord>, Vec<bool>) {
    let comm = Identity::new(0, 1);
    let mut runs = [false, true].map(|behind| {
        let mut c = Cycle::from_parts(
            d,
            s2.rings.clone(),
            &s2.main_taps,
            &Array::from_slice(&[s2.next_main], &[1]),
            s2.history.clone(),
            policy,
            biases,
            sampled(11, 0.001, 0.95),
            &comm,
        )
        .unwrap();
        c.test.keys_behind = behind;
        set(&mut c);
        (c, s2.base.clone())
    });
    for (i, lim) in limits.iter().enumerate() {
        let what = format!("{what}, step {i}");
        let [got, want] = runs.each_mut().map(|(c, cache)| {
            let out = c.step(m, d, cache, lim, &comm);
            let out = out.map(|e| (e.tokens, e.logprobs.iter().map(|l| l.to_bits()).collect()));
            let out: std::result::Result<(Vec<u32>, Vec<u32>), String> =
                out.map_err(|e| format!("{e:#}"));
            let mut arrays: Vec<Array> = c.rings.keys().iter().flatten().cloned().collect();
            arrays.push(c.next_main.clone());
            let next = match &c.next {
                Proposal::Block(b) => {
                    arrays.extend(b.arrays().into_iter().cloned());
                    vec![]
                }
                Proposal::Copy(ids) => ids.clone(),
                Proposal::Join => vec![0],
            };
            let record = c.records.last().map(|r| CycleRecord {
                ms: 0.0,
                ..r.clone()
            });
            let state = (c.ended, c.depth, c.rings.offset(), draws(c), next, record);
            (out, state, c.history.clone(), arrays)
        });
        assert_eq!(
            (&got.0, &got.1, &got.2),
            (&want.0, &want.1, &want.2),
            "{what}"
        );
        assert_eq!(got.3.len(), want.3.len(), "{what}");
        for (j, (a, b)) in got.3.iter().zip(&want.3).enumerate() {
            assert_bits(&format!("{what}, array {j}"), a, b);
        }
        assert_cache_eq(&what, &runs[0].1, &runs[1].1);
    }
    let [(beside, _), (behind, _)] = runs;
    assert!(behind.test.keys_beside.iter().all(|b| !b), "{what}");
    (beside.records, beside.test.keys_beside)
}

/// The keys made beside the gather leave every bit of a cycle as it is with them behind the packet: verifies of R = 1 ..= 6
/// rows that accept nothing and everything, and the cycle behind each, which verifies the block those keys went into. A
/// joined request's first cycle (R = 1) makes none.
#[test]
fn keys_beside_the_gather_keep_the_bits() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let s2 = activated(&m, &d);
    let on = (&*m, &*d, &s2);
    for k in 0..=5 {
        // a request alone drafts 4 deep; the adaptive rule starts at 5
        let policy = Policy {
            depth: 5,
            survival: k <= DEPTH,
        };
        for all in [false, true].into_iter().take(1 + k.min(1)) {
            let set = |c: &mut Cycle| match (k, all) {
                (0, _) => c.next = Proposal::Join,
                (_, false) => c.test.drafts.push_back(vec![17; k]),
                (_, true) => c.test.widths.push_back(k),
            };
            let accepted = if all { k } else { 0 };
            // no room for a context copy
            let lim = [limits(accepted + 2), limits(2)];
            let biases = if all { &ONE_TOKEN } else { &BIASES };
            let what = format!("R {}, all accepted {all}", k + 1);
            let (records, beside) = both_orders(on, &what, policy, biases, &set, &lim);
            assert_eq!(
                (records[0].rows, records[0].accepted),
                (k + 1, accepted),
                "{what}"
            );
            assert!(records[0].adopted, "{what}: {:?}", records[0]);
            assert_eq!(beside, [k > 0, true], "{what}");
        }
    }
    takes_the_keys(&m, &d, s2.cycle(&d, 5, sampled(11, 1.0, 0.95)));
}

/// The block prepared in the request's next cycle takes the verify's keys instead of making them again.
pub(super) fn takes_the_keys(m: &Model, d: &Draft, (mut c, mut cache): (Cycle, Cache)) {
    let comm = Identity::new(0, 1);
    let p = c.begin(m, &cache, 1, None).unwrap();
    let (out, stash) = c.verify(m, Some(d), &p, &mut cache, &comm).unwrap();
    let q = c.queue(p, out, stash).unwrap();
    let block = d.prepare_batch(&[c.prepare_req(d, &q)], &comm).unwrap();
    let block = block[0].as_ref().unwrap();
    assert_eq!(block.listed, listed::path(&c));
    let keys = q.out.keys.as_ref().unwrap();
    let arrays = block.arrays();
    // The last arrays of a block are its rings, a stage each: select(accepted, new rows, old ring). Only the new rows
    // tell, since `accepted` always has the verify's keys behind it.
    for (ring, key) in arrays[arrays.len() - keys.len()..].iter().zip(keys) {
        let new_rows = graph_of(&graph::inputs(ring).unwrap()[1]);
        assert!(new_rows.iter().any(|a| graph::id(a) == graph::id(key)));
    }
}

/// What the read decides after the keys were made is as before: a request that ends in that cycle by its length, inside
/// the block or at a stop token; non-finite rows; and a copy, which drops the prepared block, is verified without keys, and
/// leaves the block after it to the draft behind the read.
#[test]
fn the_read_decides_after_early_keys() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let s2 = activated(&m, &d);
    let on = (&*m, &*d, &s2);
    let wide = |c: &mut Cycle| c.test.widths.push_back(3);
    let stop = Limits {
        max_emit: EMIT,
        stop: &|t| t == ONE_TOKEN[0].0,
    };
    // the second step is refused
    for (what, lim, accepted) in [
        ("one token left", limits(1), 0),
        ("two tokens left", limits(2), 1),
        ("a stop token", stop, 0),
    ] {
        let lim = [lim, limits(EMIT)];
        let (records, beside) = both_orders(on, what, 5.into(), &ONE_TOKEN, &wide, &lim);
        let r = &records[0];
        assert_eq!(
            (records.len(), r.accepted, r.accepted_in_graph),
            (1, accepted, 3),
            "{what}"
        );
        assert!(r.prepared && !r.adopted, "{what}: {r:?}");
        assert_eq!(beside, [true], "{what}");
    }
    let broken = |c: &mut Cycle| c.biases = vec![(7, f32::NAN)];
    let lim = [limits(EMIT), limits(EMIT)];
    let (records, beside) = both_orders(on, "a NaN", 5.into(), &BIASES, &broken, &lim);
    assert_eq!((records.len(), beside), (0, vec![true]));

    let copy = |c: &mut Cycle| c.test.copy = Some(vec![3, 1, 4, 5]);
    let lim = [EMIT, EMIT, 2, 2].map(limits);
    let (records, beside) = both_orders(on, "a copy", 5.into(), &BIASES, &copy, &lim);
    assert!(records[0].prepared && !records[0].adopted);
    assert!(records[1].copy && !records[1].prepared);
    assert_eq!(beside, [true, false, true, true]);
}
