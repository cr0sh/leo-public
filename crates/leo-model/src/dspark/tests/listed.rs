//! Blocks drafted from the shortlist ([`shortlist`]) through the real draft and cycle: the test draft's own Markov head and
//! the reduced target's head, with the order the server uses. Each test shows which rows its blocks scored
//! (`DraftBlock::listed`), so that none passes on the path without a list.

use std::ops::{Deref, DerefMut};

use super::alone::{both_orders, limits, rolls_back, takes_the_keys};
use super::groups::{ONE_TOKEN, chosen, transitions};
use super::*;
use crate::dspark::shortlist::Rows;
use crate::dspark::shortlist::tests::{case, outside};
use crate::dspark::survival::{DEPTH, Rule};
use crate::kernels::draft_list::tests::Met;

/// The test draft with its shortlist; when dropped, without it and without the tensor unit's head again.
pub(super) struct Listed(MutexGuard<'static, Draft>);

impl Deref for Listed {
    type Target = Draft;
    fn deref(&self) -> &Draft {
        &self.0
    }
}

impl DerefMut for Listed {
    fn deref_mut(&mut self) -> &mut Draft {
        &mut self.0
    }
}

impl Drop for Listed {
    fn drop(&mut self) {
        self.0.detach_shortlist();
        self.0.native_head = None;
    }
}

/// [`draft`] with its shortlist on the model's whole head, one rank.
pub(super) fn listed(m: &Model) -> Listed {
    let mut d = draft(m);
    crate::fixtures::attach_shortlist(&mut d, &m.head_half, (0, 1)).unwrap();
    Listed(d)
}

/// The rows the block that `c` verifies next scored; None for a block without a list, or no block.
pub(super) fn path(c: &Cycle) -> Option<Rows> {
    c.probe_block().and_then(|b| b.listed)
}

/// A sampled request without logit biases from s2's state, whose text so far ends in `last`.
pub(super) fn request(
    s2: &Activated,
    d: &Draft,
    sampling: Sampling,
    last: &[u32],
) -> (Cycle, Cache) {
    let c = Cycle::from_parts(
        d,
        s2.rings.clone(),
        &s2.main_taps,
        &Array::from_slice(&[s2.next_main], &[1]),
        [&s2.history[..], last].concat(),
        5,
        &[],
        sampling,
        &Identity::new(0, 1),
    )
    .unwrap();
    (c, s2.base.clone())
}

/// Text that keeps the head on the list, and text that takes it to the whole vocabulary: 64 tokens each, all different.
pub(super) fn texts() -> [(Rows, Vec<u32>); 2] {
    let out = outside();
    // both ascend by id
    let inside: Vec<u32> = (0..129_280)
        .filter(|t| out.binary_search(t).is_err())
        .collect();
    let far = [&inside[1000..1061], &out[500..503]].concat();
    [
        (Rows::List, inside[2000..2064].to_vec()),
        (Rows::Vocabulary, far),
    ]
}

/// Both ranks of two, which score every other token of the list each, get the same digest as one rank alone: it covers what
/// they must share. Their joined logits are the whole head's.
#[test]
fn both_ranks_hold_the_same_tables() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let mut d = listed(&m);
    let alone = d.shortlist_digest();
    let x = ops::slice(&m.embed, &[70, 0], &[74, 5120], &[1, 1]).unwrap();
    let whole = crate::kernels::draft_stage::tests::kernels()
        .head(&x, &m.head_half)
        .unwrap();
    let parts = [0, 1].map(|rank| {
        crate::fixtures::attach_shortlist(&mut d, &m.head_half, (rank, 2)).unwrap();
        assert_eq!(d.shortlist_digest(), alone, "rank {rank}");
        d.shortlist().unwrap().head(&x).unwrap()
    });
    let ids = d.shortlist().unwrap().positions();
    let want = ops::take(&whole, &ids, 1).unwrap();
    let two = ops::concatenate(&[&parts[0], &parts[1]], 1).unwrap();
    assert_bits("two ranks", &two, &want);
}

/// The digest follows the table: the one that a load computes is the one that the tests keep in their cache, and one with
/// two successors exchanged has another digest. Prints the seconds of the table.
#[test]
#[ignore = "check-long: computes the table of successors twice"]
fn a_load_computes_the_tables() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let mut d = listed(&m);
    let kept = d.shortlist_digest();
    let start = std::time::Instant::now();
    let mut table = d.successors().unwrap();
    println!("successors: {:.2} s", start.elapsed().as_secs_f64());
    assert_eq!(table, d.successors().unwrap());
    d.attach_shortlist(m.head_half.clone(), table.clone(), (0, 1))
        .unwrap();
    assert_eq!(d.shortlist_digest(), kept);
    table.swap(0, 1);
    d.attach_shortlist(m.head_half.clone(), table, (0, 1))
        .unwrap();
    assert_ne!(d.shortlist_digest(), kept);
    d.detach_shortlist();
    assert_eq!(d.shortlist_digest(), [0; 32]);
}

/// The first block of a request on either head: its stages are the plain draft's, its logits the plain draft's at the
/// scored ids, and its drafts, confidences and distributions follow the rule on those logits with the server's tables.
#[test]
fn a_block_is_drawn_from_its_entries() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = listed(&m);
    let s2 = activated(&m, &d);
    let mut met = Met::default();
    for (rows, last) in texts() {
        for (seed, t, p) in [(3, 1.0, 0.95), (4, 0.7, 0.8), (5, 1.0, 1.0)] {
            let what = format!("{rows:?}, T {t}, top_p {p}");
            let (c, _) = request(&s2, &d, sampled(seed, t, p), &last);
            let alone = Some(Rule::Alone);
            assert_eq!((path(&c), c.next_rule), (Some(rows), alone), "{what}");
            let block = c.probe_block().unwrap();
            // a temperature that the list does not take; the logits before the Markov bias do not depend on it
            let (plain, _) = request(&s2, &d, sampled(seed, 1.1, p), &last);
            assert_eq!(path(&plain), None, "{what}");
            let whole = plain.probe_block().unwrap();
            for (s, (a, b)) in block.stages.iter().zip(&whole.stages).enumerate() {
                assert_bits(&format!("{what}: h of stage {s}"), &a.0, &b.0);
                assert_bits(&format!("{what}: pre of stage {s}"), &a.1, &b.1);
            }
            let (case, ids) = case(d.shortlist().unwrap(), rows, d.markov_weights());
            let want = ops::take(&whole.logits, &ids, 1).unwrap();
            assert_bits(&format!("{what}: logits"), &block.logits, &want);
            let z = ops::contiguous(&block.logits).unwrap();
            eval(&[&z]).unwrap();
            let u = sampled(seed, t, p).uniforms(DEPTH);
            let z = z.to_vec::<f32>().unwrap();
            let (x, q) = case.check(&what, &z, s2.next_main, &u, (t, p), &mut met);
            assert_bits(&format!("{what}: drafts"), &block.drafts, &x);
            assert_bits(&format!("{what}: q"), block.probs.as_ref().unwrap(), &q);
            let width = block.keep.as_ref().unwrap().to_vec::<i32>().unwrap()[0];
            assert_eq!(width as usize, chosen(&c, 1), "{what}: width");
        }
    }
    assert!(met.rows == 24 && met.missing > 0, "{met:?}");
}

/// What the list does not take keeps the bits it has without one: another sampling, logit biases, greedy, a depth below 4,
/// the adaptive rule. The same requests with a list and without: tokens, log-probabilities, records and cache.
#[test]
fn other_requests_keep_their_bits() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let run = |with: bool| -> Vec<String> {
        let (list, plain);
        let d: &Draft = match with {
            true => {
                list = listed(&m);
                &list
            }
            false => {
                plain = draft(&m);
                &plain
            }
        };
        let s2 = activated(&m, d);
        #[allow(clippy::type_complexity)]
        let cases: [(&str, Policy, Sampling, &[(u32, f32)]); 5] = [
            ("T 1.1", 5.into(), sampled(1, 1.1, 0.95), &[]),
            ("T 1.1, top_p 1", 5.into(), sampled(1, 1.1, 1.0), &[]),
            ("biased", 5.into(), sampled(1, 1.0, 0.95), &BIASES),
            ("depth 3", 3.into(), sampled(1, 1.0, 0.95), &[]),
            ("adaptive", adaptive(5), sampled(1, 1.0, 0.95), &[]),
        ];
        let greedy = ("greedy", 5.into(), Sampling::Greedy, &[][..]);
        cases
            .into_iter()
            .chain([greedy])
            .map(|(what, policy, sampling, biases)| {
                let mut c = Cycle::from_parts(
                    d,
                    s2.rings.clone(),
                    &s2.main_taps,
                    &Array::from_slice(&[s2.next_main], &[1]),
                    s2.history.clone(),
                    policy,
                    biases,
                    sampling,
                    &Identity::new(0, 1),
                )
                .unwrap();
                let mut cache = s2.base.clone();
                let mut line = format!("{what}:");
                for _ in 0..2 {
                    assert_eq!(path(&c), None, "{what}");
                    let e = c
                        .step(&m, d, &mut cache, &limits(8), &Identity::new(0, 1))
                        .unwrap();
                    let bits: Vec<u32> = e.logprobs.iter().map(|l| l.to_bits()).collect();
                    let r = rec(c.records().last().unwrap());
                    line += &format!(" {:?} {bits:?} {r:?}", e.tokens);
                }
                format!("{line} {} {:?}", draws(&c), cache.digest())
            })
            .collect()
    };
    assert_eq!(run(true), run(false));
}

/// `alone::every_width_rolls_back` with listed blocks on both heads: every width with every accepted count leaves the cache
/// and rings of the same text generated a token per cycle, and every cycle, adopting its prepared block or not, drafts
/// the next one from the list. The random model's tokens soon turn the first head into the other.
#[test]
fn every_width_rolls_back_from_the_list() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = listed(&m);
    let s2 = activated(&m, &d);
    let [(rows, last), (other, _)] = texts();
    let seen = rolls_back(&m, &d, |sampling| request(&s2, &d, sampling, &last));
    assert!(seen.iter().all(|p| p.is_some()), "{seen:?}");
    assert!(
        seen[0] == Some(rows) && seen.contains(&Some(other)),
        "{seen:?}"
    );
}

/// The head follows the committed text: the block a cycle issues counts what earlier steps emitted, not its own tokens, on
/// a short window (drafted after the read, which knows them) and a full one (prepared and adopted). Every cycle starts at
/// the edge of the rule, where one more token outside the list decides, and some emit one.
#[test]
fn the_head_follows_the_committed_text() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = listed(&m);
    let s2 = activated(&m, &d);
    let out = outside();
    let comm = Identity::new(0, 1);
    // rings as a prompt of 20 tokens leaves them: too short for a prepared block
    let mut few = d.rings();
    let taps = ops::full(&[1, 20, 3 * 5120], 0.01, Dtype::BF16).unwrap();
    d.prime(&mut few, &taps, s2.rings.offset() - 20).unwrap();
    let short = Activated {
        rings: few,
        base: s2.base.clone(),
        main_taps: s2.main_taps.clone(),
        next_main: s2.next_main,
        history: s2.history.clone(),
    };
    let inside = &texts()[0].1;
    let edge = |n: usize| [&inside[n..], &out[..n]].concat();
    let rows = |text: &[u32]| d.shortlist().unwrap().rows(text);
    for (start, full) in [(&s2, true), (&short, false)] {
        let (mut c, mut cache) = request(start, &d, sampled(6, 0.001, 0.95), &edge(2));
        assert_eq!(path(&c), Some(Rows::List));
        let mut decided = 0;
        for n in [2, 2, 3, 2] {
            c.history = edge(n);
            let want = rows(&c.history);
            assert_eq!(want == Rows::Vocabulary, n == 3);
            let e = c.step(&m, &d, &mut cache, &limits(8), &comm).unwrap();
            let r = c.records().last().unwrap();
            assert_eq!(r.prepared, full, "{r:?}");
            assert_eq!(path(&c), Some(want), "full {full}, {n} outside");
            assert_eq!(c.history, [edge(n), e.tokens].concat());
            decided += usize::from(rows(&c.history) != want);
        }
        assert!(decided > 0, "no step emitted a token outside the list");
    }
}

/// `alone::keys_beside_the_gather_keep_the_bits` with listed blocks on both heads: prepared from the keys that the verify
/// made beside its gather, a block has the bits it has with its own.
#[test]
fn keys_beside_the_gather_keep_a_listed_block() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = listed(&m);
    let mut s2 = activated(&m, &d);
    for (rows, last) in texts() {
        s2.history = last;
        let from_list = |c: &mut Cycle| assert_eq!(path(c), Some(rows));
        let lim = [2, 2].map(limits);
        let what = format!("{rows:?}");
        let (records, beside) = both_orders((&m, &d, &s2), &what, 5.into(), &[], &from_list, &lim);
        assert!(records[0].adopted, "{what}: {:?}", records[0]);
        assert_eq!(beside, [true, true], "{what}");
        takes_the_keys(&m, &d, request(&s2, &d, sampled(11, 1.0, 0.95), &[]));
    }
}

/// A context copy drops the prepared listed block; the cycle behind the copy drafts from the list again. The random
/// stream moves as without a list, and the rings are those of the committed rows.
#[test]
fn a_copy_drops_a_listed_block() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = listed(&m);
    let s2 = activated(&m, &d);
    let comm = Identity::new(0, 1);
    let (mut c, mut cache) = request(&s2, &d, sampled(8, 1.0, 0.95), &texts()[0].1);
    let rings = c.rings().clone();
    c.keep_rows().unwrap();
    let mut step = |c: &mut Cycle| c.step(&m, &d, &mut cache, &limits(8), &comm).unwrap();
    c.test.copy = Some(vec![21, 22, 23, 24]);
    step(&mut c);
    assert!(matches!(c.next, Proposal::Copy(_)));
    assert!(c.records()[0].prepared && !c.records()[0].adopted);
    step(&mut c);
    assert!(c.records()[1].copy && c.records()[1].rows == DEPTH + 1);
    assert!(path(&c).is_some() && c.next_rule == Some(Rule::Alone));
    step(&mut c);
    assert!(!c.records()[2].copy && c.records()[2].survival);
    assert_eq!(draws(&c), draws_expected(&c) - 2);
    let history = d.ring_history(&rings, &c.take_rows()).unwrap();
    let want = history.rings(c.rings().offset()).unwrap();
    for (got, want) in c.rings().keys().iter().zip(want.keys()) {
        assert_bits("rings", got.as_ref().unwrap(), want.as_ref().unwrap());
    }
}

/// `groups::a_group_grows_and_shrinks` with listed blocks. Those that a call of one stream drafts come from the list and
/// are verified with their own q beside the other streams; a shared call drafts none; and the first call alone behind one
/// verifies a block 3 deep from the whole vocabulary and drafts from the list again, whose head counts what the request
/// emitted beside the others. A biased request, whose drafts are all accepted, has no list anywhere.
#[test]
fn a_second_stream_joins_a_listed_one() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = listed(&m);
    let s2 = activated(&m, &d);
    let run = || {
        let mut cs: Vec<(Cycle, Cache)> = [41, 42]
            .map(|seed| request(&s2, &d, sampled(seed, 1.0, 0.95), &[]))
            .into();
        cs.push(s2.cycle_with(&d, 5, &ONE_TOKEN, sampled(43, 1.0, 0.95)));
        assert!(path(&cs[0].0).is_some() && path(&cs[1].0).is_some());
        let on = (&*m, &*d, &Identity::new(0, 1) as &dyn Collective);
        transitions(on, cs, &[1, 1, 2, 3, 3, 2, 1, 1])
    };
    let (lines, told) = run();
    assert!(told > 0);
    // the next blocks of the four calls alone, and only those
    for line in &lines {
        assert_eq!(
            line.contains("next Some("),
            line.contains(" of 1, "),
            "{line}"
        );
    }
    assert_eq!((lines, told), run());
}

/// The first token that `seeds` requests emit from blocks on the head `head` is distributed as plain sampling's: the
/// statistic of [`sampled_distribution`] for t0, at three samplings and for each at its forced widths, 1 (the rows
/// kernels) or 4 (the tiles). The random target accepts next to nothing, so this is the residual draw over the whole
/// vocabulary behind a q of the entries; `shortlist::tests::distribution` covers acceptance.
fn first_token(seeds: u64, bins: usize, head: Rows, widths: [&[usize]; 3]) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = listed(&m);
    let s2 = activated(&m, &d);
    let unbiased = |mut l: Vec<f32>| {
        BIASES.iter().for_each(|&(i, v)| l[i as usize] -= v);
        l
    };
    let last = texts().into_iter().find(|t| t.0 == head).expect("a text").1;
    for ((t, p), widths) in [(1.0, 0.95), (0.6, 0.9), (1.0, 1.0)]
        .into_iter()
        .zip(widths)
    {
        for &width in widths {
            let tiles = width + 1 >= crate::kernels::dspark_verify::SAMPLED_TILE_ROWS;
            let l0 = unbiased(match tiles {
                true => biased_logits_tiles(&m, &s2.base, s2.next_main).0,
                false => biased_logits(&m, &s2.base, s2.next_main),
            });
            let want = crate::dspark::sample::tests::reference(&l0, t, p).p;
            let (bin, mass) = mass_bins(&want, bins);
            let mut seen = vec![0.0; bins];
            // other seeds for the other head: with next to nothing accepted, the same ones would emit the same tokens
            let from = if head == Rows::List { 5_000 } else { 15_000 };
            for seed in from..from + seeds {
                let (mut c, mut cache) = request(&s2, &d, sampled(seed, t, p), &last);
                assert_eq!(path(&c), Some(head));
                c.test.widths = [width].into_iter().collect();
                let e = c
                    .step(&m, &d, &mut cache, &limits(8), &Identity::new(0, 1))
                    .unwrap();
                assert_eq!(c.records()[0].rows, width + 1);
                let b = bin[e.tokens[0] as usize];
                seen[b.expect("a token of the nucleus")] += 1.0;
            }
            let expected: Vec<f64> = mass.iter().map(|x| x * seeds as f64).collect();
            let (chi, df) = chi2_bins(&seen, &expected);
            let pv = crate::dspark::sample::tests::chi2_sf(chi, df);
            println!("{head:?}, width {width}, T {t}, top_p {p}: χ²_{df} = {chi:.2} (p {pv:.3e})");
            assert!(
                pv > 1e-4,
                "{head:?}, width {width}, T {t}, top_p {p}: {seen:?}"
            );
        }
    }
}

#[test]
#[ignore = "check-long: 200-trial sampled distribution of listed blocks"]
fn sampled_distribution_listed_trimmed() {
    for head in [Rows::List, Rows::Vocabulary] {
        first_token(200, 10, head, [&[1, 4]; 3]);
    }
}

#[test]
#[ignore = "check-long: the sampled distribution of listed blocks at 3000 seeds, the short head"]
fn sampled_distribution_listed_long() {
    first_token(3000, 20, Rows::List, [&[1], &[4], &[1]]);
}

#[test]
#[ignore = "check-long: the sampled distribution of listed blocks at 3000 seeds, the whole head"]
fn sampled_distribution_listed_whole_long() {
    first_token(3000, 20, Rows::Vocabulary, [&[4], &[1], &[4]]);
}
