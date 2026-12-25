//! Requests in calls of one to eight streams through the real cycle: a sampled one's blocks follow the rule of the call
//! that drafted them ([`survival::Rule`]), whatever the calls that verify them, and every rollback leaves the cache and
//! the rings of the emitted text.

use super::*;
use crate::dspark::survival::tests::expected_width;

/// A bias that makes one token the whole nucleus of the target and of the draft: every draft is accepted.
pub(super) const ONE_TOKEN: [(u32, f32); 1] = [(7, 100.0)];

/// The width of the block that `c` verifies next, from its own confidences and head and the number of streams of the
/// call that drafted it.
pub(super) fn chosen(c: &Cycle, streams: usize) -> usize {
    let block = c.probe_block().expect("a draft block");
    let read = |a: &Option<Array>| a.as_ref().unwrap().to_vec::<f32>().unwrap();
    expected_width(&read(&block.conf), &read(&block.head), streams)
}

/// The depth of a block that a call of `streams` streams drafts for a sampled request.
fn depth_of(streams: usize) -> usize {
    match streams {
        1 => 4,
        _ => 3,
    }
}

/// Requests and what their next calls must do.
pub(super) struct Group<'a> {
    m: &'a Model,
    d: &'a Draft,
    comm: &'a dyn Collective,
    cs: Vec<(Cycle, Cache)>,
    /// The streams of the call that drafted each one's next block: 1 for the block of a request's own start.
    drafted: Vec<usize>,
    /// Each one's adaptive depth, told of the cycles that it rules only.
    policies: Vec<Adapt>,
    /// What two ranks must agree on: every outcome and state.
    pub lines: Vec<String>,
    /// The blocks verified at another width than the rule of the call that verified them gives.
    pub told: usize,
    /// The shared calls in which one stream only drafted, in a pass of its own: before the read, and after it.
    pub single: [usize; 2],
}

/// What a request verifies next.
#[derive(Debug, PartialEq)]
enum Next {
    /// Nothing: it emits its activation's picks.
    Activation,
    /// The last prompt token alone.
    Join,
    /// A context copy of so many tokens, whole.
    Copy(usize),
    /// A block of [`survival`], at this width.
    Ruled(usize),
    /// A block of the adaptive depth.
    Adaptive,
}

impl<'a> Group<'a> {
    pub fn new(
        (m, d, comm): (&'a Model, &'a Draft, &'a dyn Collective),
        cs: Vec<(Cycle, Cache)>,
    ) -> Self {
        Self {
            m,
            d,
            comm,
            drafted: vec![1; cs.len()],
            policies: cs.iter().map(|(c, _)| c.adapt.clone()).collect(),
            cs,
            lines: vec![],
            told: 0,
            single: [0; 2],
        }
    }

    fn next(&self, i: usize) -> Next {
        let c = &self.cs[i].0;
        match &c.next {
            _ if c.first.is_some() => Next::Activation,
            Proposal::Join => Next::Join,
            Proposal::Copy(ids) => Next::Copy(ids.len()),
            Proposal::Block(_) if c.survival => Next::Ruled(chosen(c, self.drafted[i])),
            Proposal::Block(_) => Next::Adaptive,
        }
    }

    /// One call of the requests `at`, checked.
    pub fn call(&mut self, at: &[usize]) {
        let (n, t) = (at.len(), self.lines.len());
        let position = |c: &Cache| i64::from(crate::decode::position(c).unwrap());
        let wants: Vec<Next> = at.iter().map(|&i| self.next(i)).collect();
        let before: Vec<_> = at
            .iter()
            .map(|&i| {
                let (c, cache) = &self.cs[i];
                (draws(c), position(cache), c.history.clone())
            })
            .collect();
        for (&i, want) in at.iter().zip(&wants) {
            if let Next::Ruled(k) = want {
                self.told += usize::from(chosen(&self.cs[i].0, n) != *k);
            }
        }
        let lim = Limits {
            max_emit: 100,
            stop: &|_| false,
        };
        let mut streams: Vec<CycleStream> = self
            .cs
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| at.contains(i))
            .map(|(_, (cycle, cache))| CycleStream {
                cycle,
                cache,
                lim: &lim,
            })
            .collect();
        let out = Cycle::step_batch(&mut streams, self.m, self.d, self.comm).unwrap();
        drop(streams);

        // the adaptive depth sees every verifying stream's rows, and of the cycles its own ones only
        let verified: Vec<usize> = (at.iter().zip(&wants))
            .filter(|(_, want)| **want != Next::Activation)
            .map(|(&i, _)| i)
            .collect();
        let rows: Vec<adapt::CallRow> = verified
            .iter()
            .map(|&i| {
                let c = &self.cs[i].0;
                let r = c.records().last().unwrap();
                adapt::CallRow {
                    rows: r.rows,
                    accepted: r.accepted,
                    depth: c.depth,
                }
            })
            .collect();
        let inputs = adapt::call_inputs(&rows);
        for ((&i, r), (cost, others)) in verified.iter().zip(&rows).zip(inputs) {
            let record = self.cs[i].0.records().last().unwrap();
            if !record.survival {
                match rows.len() {
                    1 => self.policies[i].observe(record.depth, r.rows, r.accepted),
                    _ => self.policies[i].observe_batch(record.depth, r.accepted, cost, others),
                }
            }
        }

        let last = |i: usize| self.cs[i].0.records().last().unwrap();
        let prepared = verified.iter().filter(|&&i| last(i).prepared).count();
        let after = |&&i: &&usize| self.cs[i].0.probe_block().is_some() && !last(i).adopted;
        let passes = [prepared, verified.iter().filter(after).count()];
        for (single, streams) in self.single.iter_mut().zip(passes) {
            *single += usize::from(n > 1 && streams == 1);
        }

        let all_rows: usize = rows.iter().map(|r| r.rows).sum();
        for (((&i, want), (drew, from, text)), e) in at.iter().zip(wants).zip(before).zip(out) {
            let what = format!("call {t} of {n}, request {i}, {want:?}");
            let (c, cache) = &self.cs[i];
            let e = e.unwrap();
            assert!(!e.ended, "{what}");
            assert_eq!(c.history, [&text[..], &e.tokens].concat(), "{what}");
            assert_eq!(c.adapt, self.policies[i], "{what}: the adaptive depth");
            let bits: Vec<u32> = e.logprobs.iter().map(|l| l.to_bits()).collect();
            let mut line = format!("{what}: {:?} {bits:?}", e.tokens);
            if want == Next::Activation {
                // its block stays as its start drafted it
                assert_eq!((e.tokens.len(), draws(c)), (2, drew), "{what}");
                assert!(c.records().is_empty(), "{what}");
                self.lines.push(line);
                continue;
            }
            let r = c.records().last().unwrap();
            let ruled = matches!(want, Next::Ruled(_));
            let was = depth_of(self.drafted[i]);
            match want {
                Next::Join => assert_eq!((r.rows, r.depth), (1, 0), "{what}"),
                Next::Copy(k) => assert_eq!((r.rows, r.depth), (k + 1, k), "{what}"),
                // the row cap takes nothing but a fourth draft
                Next::Ruled(4) if r.rows == 4 => assert_eq!((all_rows, r.depth), (32, 4), "{what}"),
                Next::Ruled(k) => assert_eq!((r.rows, r.depth), (k + 1, was), "{what}"),
                Next::Adaptive | Next::Activation => {}
            }
            if let (Next::Copy(k), true) = (&want, c.survival) {
                assert_eq!(*k, was, "{what}: as long as the rule's blocks");
            }
            assert_eq!(r.copy, matches!(want, Next::Copy(_)), "{what}");
            assert_eq!(r.survival, c.survival && want != Next::Join, "{what}");
            if ruled || r.copy {
                let logged = if ruled { r.rows - 1 } else { 0 };
                assert_eq!((r.conf.len(), r.head.len()), (logged, logged), "{what}");
            }
            assert_eq!(
                (r.call_rows, r.call_streams),
                (all_rows, rows.len()),
                "{what}"
            );
            assert_eq!(e.tokens.len(), r.accepted + 1, "{what}");
            assert_eq!(position(cache), from + r.accepted as i64 + 1, "{what}");
            assert_eq!(c.rings().offset(), position(cache), "{what}");
            if c.sampling.params().is_some() {
                assert_eq!(draws(c) - drew, (r.depth + 1 + c.depth) as u128, "{what}");
            }
            // the next block follows this call's rule
            let (rule, depth) = match c.survival {
                true => (Some(survival::Rule::of(n)), depth_of(n)),
                false => (None, c.depth),
            };
            assert_eq!((c.next_rule, c.depth), (rule, depth), "{what}");
            if let Some(b) = c.probe_block() {
                assert_eq!(b.drafts.shape(), [depth as i32], "{what}");
                assert_eq!(b.head.is_some(), c.survival, "{what}");
                // from the shortlist after a call of its own only, on the head that the text before this call asks for
                let takes =
                    c.survival && c.biases.is_empty() && c.sampling.params().unwrap().0 <= 1.0;
                let list = self.d.shortlist().filter(|_| takes && n == 1);
                assert_eq!(b.listed, list.map(|l| l.rows(&text)), "{what}");
            }
            let r = CycleRecord {
                ms: 0.0,
                ..r.clone()
            };
            line += &format!(
                ", {r:?}, {} draws, next {:?}, cache {:?}",
                draws(c),
                listed::path(c),
                cache.digest()
            );
            self.lines.push(line);
            self.drafted[i] = n;
        }
    }

    fn records(&self) -> impl Iterator<Item = &CycleRecord> {
        self.cs.iter().flat_map(|(c, _)| c.records())
    }
}

/// Calls of the first `calls[t]` of the requests `cs`, each checked ([`Group::call`]). Returns what two ranks must agree on,
/// and how many blocks had another width than the rule of the call that verified them gives: with none, a block that took
/// that rule would not show.
pub(super) fn transitions(
    on: (&Model, &Draft, &dyn Collective),
    cs: Vec<(Cycle, Cache)>,
    calls: &[usize],
) -> (Vec<String>, usize) {
    let mut g = Group::new(on, cs);
    for &n in calls {
        g.call(&(0..n).collect::<Vec<_>>());
    }
    let mut widths = [0; 5];
    g.records().filter(|r| r.survival).for_each(|r| {
        widths[r.rows - 1] += 1;
    });
    let accepted: Vec<usize> = g.records().map(|r| r.accepted).collect();
    eprintln!("widths {widths:?}, accepted {accepted:?}, {} told", g.told);
    assert!(accepted.contains(&0) && accepted.iter().any(|&m| m > 0));
    // the first request's calls alone made the next draft's keys beside the gather, also those that verified a block of a
    // group; the shared ones none
    let alone = calls.iter().filter(|&&n| n == 1).count();
    assert_eq!(g.cs[0].0.test.keys_beside, vec![true; alone]);
    (g.lines, g.told)
}

/// A request alone, beside a second one and alone again, twice with the same outcomes. On two ranks:
/// `two_rank::two_rank_step_batch_alone`.
#[test]
fn a_second_stream_joins_and_leaves() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let s2 = activated(&m, &d);
    let run = || {
        let cs = [(41, &BIASES), (42, &ONE_TOKEN)]
            .map(|(seed, biases)| s2.cycle_with(&d, 5, biases, sampled(seed, 1.0, 0.95)));
        let on = (&*m, &*d, &Identity::new(0, 1) as &dyn Collective);
        transitions(on, cs.into(), &[1, 1, 2, 2, 1, 1])
    };
    let (lines, told) = run();
    assert!(told > 0);
    assert_eq!((lines, told), run());
}

/// Calls of 1, 2, 7, 8 and 8, 7, 2, 1 streams. Beside sampled requests, also one whose drafts are all accepted, there
/// are a greedy one, one that does its activation in the first call it shares and one that joins without: all of them
/// count. On two ranks: `two_rank::two_rank_step_batch_groups`.
#[test]
fn a_group_grows_and_shrinks() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let s2 = activated(&m, &d);
    let comm = Identity::new(0, 1);
    let s = |seed| sampled(seed, 1.0, 0.95);
    let (prefilled, doc) = refs_sequence("s2", &m.cfg);
    let (prompt, taps) = (u32s(&doc["prompt_ids"]), prompt_taps("s2"));
    let mut cache = prefilled.clone();
    let started = Cycle::start(&m, &d, &mut cache, &prompt, &taps, 5, &BIASES, s(45), &comm);
    let started = (started.unwrap(), cache);
    let joined = Cycle::join(&m, &d, &prefilled, &prompt, &taps, 5, &BIASES, s(46));
    let cs = vec![
        s2.cycle(&d, 5, s(41)),
        s2.cycle_with(&d, 5, &ONE_TOKEN, s(42)),
        s2.cycle(&d, 5, Sampling::Greedy),
        started,
        (joined.unwrap(), prefilled),
        s2.cycle(&d, 4, s(47)),
        s2.cycle_with(&d, 5, &ONE_TOKEN, s(48)),
        s2.cycle(&d, 5, s(49)),
    ];
    let (_, told) = transitions((&*m, &*d, &comm), cs, &[1, 2, 7, 8, 8, 7, 2, 1]);
    assert!(told > 0);
}

/// Requests that draft from the shortlist when they run alone, in a shared call that prepares the block of one of them only,
/// as the other does its activation: that block is 3 deep and from the whole vocabulary ([`Group::call`]), though a pass of
/// one stream could take the list.
#[test]
fn one_stream_that_drafts_in_a_shared_call() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = listed::listed(&m);
    let s2 = activated(&m, &d);
    let comm = Identity::new(0, 1);
    let (mut cache, doc) = refs_sequence("s2", &m.cfg);
    let (prompt, taps) = (u32s(&doc["prompt_ids"]), prompt_taps("s2"));
    let s = |seed| sampled(seed, 1.0, 0.95);
    let started = Cycle::start(&m, &d, &mut cache, &prompt, &taps, 5, &[], s(54), &comm);
    let cs = vec![s2.cycle_with(&d, 5, &[], s(53)), (started.unwrap(), cache)];
    assert!(cs.iter().all(|(c, _)| listed::path(c).is_some()));
    let mut g = Group::new((&*m, &*d, &comm), cs);
    for at in [&[0][..], &[0, 1], &[0, 1], &[1], &[0]] {
        g.call(at);
    }
    assert_eq!(g.single, [1, 0]);
}

/// Every width K = 1 ..= 3 with every accepted count m = 0 ..= K in calls of two and three streams that join and leave
/// (and in the calls that leave one alone): the drafts are the text's own next tokens up to a wrong one, at a
/// temperature that leaves the target one token. Every request emits the same text, and at its end has bit for bit the
/// cache of that text generated a token per cycle: each rollback left nothing behind. Its rings are those of the kept
/// rows projected by a one-stream pass, up to the rounding of the shared ones; one wrong row of 128 would be off by 0.1.
/// All calls verify on the wide tiles, whose rows do not depend on the call's row count up to 16.
#[test]
fn every_width_rolls_back_in_a_group() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let s2 = activated(&m, &d);
    const WRONG: u32 = 17;
    let cycle = |seed| {
        let (mut c, cache) = s2.cycle(&d, 5, sampled(seed, 0.001, 0.95));
        c.keep_rows().unwrap();
        c.test.tile_rows = Some(1);
        (c, cache)
    };
    let cases: Vec<(usize, usize)> = (1..=3).flat_map(|k| (0..=k).map(move |m| (k, m))).collect();
    let total: usize = cases.iter().map(|&(_, m)| m + 1).sum();

    let (mut plain, mut plain_cache) = cycle(1);
    let mut text = vec![];
    for _ in 0..total {
        plain.test.drafts.push_back(vec![WRONG]);
        let lim = Limits {
            max_emit: 2,
            stop: &|_| false,
        };
        let e = plain.step(&m, &d, &mut plain_cache, &lim, &comm).unwrap();
        assert_eq!(e.tokens.len(), 1);
        text.extend(e.tokens);
    }
    assert!(!text.contains(&WRONG));

    // each request takes all cases, in another order
    let mut orders = [cases.clone(), cases.clone(), cases.clone()];
    orders[1].reverse();
    orders[2].rotate_left(5);
    let mut cs: Vec<(Cycle, Cache)> = (2..5).map(cycle).collect();
    let rings: Vec<Rings> = cs.iter().map(|(c, _)| c.rings().clone()).collect();
    let mut emitted = [0; 3];
    let mut sizes = std::collections::BTreeSet::new();
    let calls: [&[usize]; 6] = [&[0, 1], &[0, 1, 2], &[1, 2], &[0, 1, 2], &[2], &[0, 2]];
    for call in calls.iter().cycle() {
        let done: Vec<usize> = cs.iter().map(|(c, _)| c.records().len()).collect();
        if done.iter().all(|&n| n == cases.len()) {
            break;
        }
        let at: Vec<usize> = (call.iter().copied())
            .filter(|&i| done[i] < cases.len())
            .collect();
        if at.is_empty() {
            continue;
        }
        sizes.insert(at.len());
        let mut lims = vec![];
        for &i in &at {
            let (k, m) = orders[i][done[i]];
            let mut x = vec![WRONG; k];
            x[..m].copy_from_slice(&text[emitted[i]..emitted[i] + m]);
            cs[i].0.test.drafts.push_back(x);
            lims.push(Limits {
                max_emit: m + 2,
                stop: &|_| false,
            });
        }
        let mut streams: Vec<CycleStream> = cs
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| at.contains(i))
            .zip(&lims)
            .map(|((_, (cycle, cache)), lim)| CycleStream { cycle, cache, lim })
            .collect();
        let out = Cycle::step_batch(&mut streams, &m, &d, &comm).unwrap();
        drop(streams);
        for (&i, e) in at.iter().zip(out) {
            let e = e.unwrap();
            let c = &cs[i].0;
            let (r, rows) = (
                c.records().last().unwrap(),
                *c.test.block_rows.last().unwrap(),
            );
            assert_eq!((r.rows - 1, r.accepted), orders[i][done[i]], "request {i}");
            assert_eq!(
                e.tokens,
                text[emitted[i]..][..e.tokens.len()],
                "request {i}"
            );
            assert!(at.len() == 1 || (5..=16).contains(&rows), "{rows} rows");
            assert!(r.survival && r.adopted && !e.ended, "{r:?}");
            assert_eq!(c.depth, depth_of(at.len()));
            emitted[i] += e.tokens.len();
        }
    }
    assert_eq!((emitted, sizes), ([total; 3], [1, 2, 3].into()));
    for (i, ((c, cache), rings)) in cs.iter_mut().zip(&rings).enumerate() {
        assert_cache_eq(&format!("request {i}"), cache, &plain_cache);
        let history = d.ring_history(rings, &c.take_rows()).unwrap();
        let want = history.rings(c.rings().offset()).unwrap();
        for (got, want) in c.rings().keys().iter().zip(want.keys()) {
            let [got, want] = [got, want].map(|a| {
                let a = ops::astype(a.as_ref().unwrap(), Dtype::F32).unwrap();
                a.to_vec::<f32>().unwrap()
            });
            let off = crate::kernels::attn::tests::rel_l2(&got, &want);
            assert!(off < 0.05, "request {i}: rings off by {off:.1e}");
        }
    }
}

/// Beside blocks of the rule, a greedy request has the tokens, log-probability bits and cache that it has alone (on the
/// wide tiles, as every call here), and its adaptive depth decides by the calls' rows as beside any other blocks: it
/// drops to 1 here, where nothing is accepted. A context copy is as long as the rule's blocks, 3 tokens in a group and 4
/// alone, is verified whole wherever it runs, and the block after it follows the rule of its own call
/// ([`Group::call`]). So does one that a shared call drafts in a pass of its own: it is 3 deep and from the whole
/// vocabulary, though its request drafts from the shortlist when it runs alone.
#[test]
fn copies_and_greedy_requests_beside_groups() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = listed::listed(&m);
    let comm = Identity::new(0, 1);
    let s2 = activated(&m, &d);
    // its text repeats: the prompt followed by what it will emit, then the prompt
    let mut repeats = s2.cycle_with(&d, 5, &ONE_TOKEN, sampled(52, 1.0, 0.95));
    let mut history = s2.history.clone();
    history.extend([ONE_TOKEN[0].0; 9]);
    history.extend(&s2.history);
    repeats.0.history = history;
    let cs = vec![
        s2.cycle(&d, 5, Sampling::Greedy),
        s2.cycle_with(&d, 5, &[], sampled(51, 1.0, 0.95)),
        repeats,
    ];
    assert!(listed::path(&cs[1].0).is_some());
    let mut g = Group::new((&*m, &*d, &comm), cs);
    let calls = FIRST_D1 + 1;
    for t in 0..calls {
        // a copy drafted in a group and verified alone, and one drafted alone and verified in a group
        if t == 8 {
            g.cs[1].0.test.copy = Some(vec![21, 22, 23]);
        }
        if t == 9 {
            g.cs[1].0.test.copy = Some(vec![21, 22, 23, 24]);
            g.call(&[1]);
        }
        g.call(&[0, 1, 2]);
        let rows = g.cs[0].0.test.block_rows.last().unwrap();
        assert!((5..=16).contains(rows), "{rows} rows");
    }
    let copies = |i: usize| -> Vec<(usize, usize)> {
        let copies = g.cs[i].0.records().iter().filter(|r| r.copy);
        copies.map(|r| (r.rows - 1, r.call_streams)).collect()
    };
    assert_eq!(copies(1), [(3, 1), (4, 3)]);
    assert!(g.single[1] > 0, "no shared call drafted a single block");
    let natural = copies(2);
    assert!(
        !natural.is_empty() && natural.iter().all(|&c| c == (3, 3)),
        "{natural:?}"
    );
    assert!(copies(0).is_empty());

    let (c, cache) = &g.cs[0];
    let depths: Vec<usize> = c.records().iter().map(|r| r.depth).collect();
    assert!(depths[..FIRST_D1].iter().all(|&x| x == 5), "{depths:?}");
    assert_eq!(depths[FIRST_D1..], [1], "{depths:?}");
    let greedy = Spec::new(None, 5, &[]);
    let want = solo(&m, &d, &s2, &greedy, calls, Some(1));
    assert_cache_eq("greedy", cache, &want.cache);
    assert_eq!(c.history[s2.history.len()..], want.tokens);
    let lines: Vec<_> = g
        .lines
        .iter()
        .filter(|l| l.contains("request 0,"))
        .collect();
    for (line, bits) in lines.iter().zip(&want.lps) {
        assert!(line.contains(&format!("[{bits}]")), "{line}: {bits}");
    }
}
