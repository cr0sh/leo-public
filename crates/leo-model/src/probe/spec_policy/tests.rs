//! The recorder on the reduced target with the test draft: the forced cycle against the served one, the anchor blocks
//! against the live cycles' own blocks, the recorded columns, and the coupling by enumeration.

use std::collections::BTreeMap;

use leo_tp::Identity;
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;

use super::*;
use crate::dspark::draft::DraftBlock;
use crate::dspark::tests::{adaptive, draft, prompt_taps, refs_sequence, u32s};
use crate::dspark::verify::tests::{assert_bits, assert_cache_eq, model};
use crate::dspark::{CycleRecord, Emitted, Sampling};
use crate::fixtures::{bundle, json};

const T: (f32, f32) = (1.0, 0.95);

fn sampling() -> Sampling {
    Sampling::Sampled {
        temperature: T.0,
        top_p: T.1,
        rng: ChaCha20Rng::seed_from_u64(7),
    }
}

/// A request of the adaptive depth on `seq` after its activation step: the cycle, its cache, the two ids and their
/// log-probabilities.
fn activated(m: &Model, d: &Draft, seq: &str, depth: usize) -> (Cycle, Cache, Emitted) {
    activated_with(m, d, seq, depth, &[], sampling())
}

fn activated_with(
    m: &Model,
    d: &Draft,
    seq: &str,
    depth: usize,
    biases: &[(u32, f32)],
    sampling: Sampling,
) -> (Cycle, Cache, Emitted) {
    let (mut cache, doc) = refs_sequence(seq, &m.cfg);
    let prompt = u32s(&doc["prompt_ids"]);
    let comm = Identity::new(0, 1);
    let taps = prompt_taps(seq);
    let policy = adaptive(depth);
    let mut c = Cycle::start(
        m, d, &mut cache, &prompt, &taps, policy, biases, sampling, &comm,
    )
    .unwrap();
    let first = c.step(m, d, &mut cache, &limits(64), &comm).unwrap();
    (c, cache, first)
}

fn limits(max_emit: usize) -> Limits<'static> {
    Limits {
        max_emit,
        stop: &|_| false,
    }
}

/// What a run leaves: ids, log-probability bits, records without time and confidences, cache, rings.
struct Run {
    ids: Vec<u32>,
    lps: Vec<u32>,
    records: Vec<CycleRecord>,
    cache: Cache,
    rings: Rings,
}

fn run(
    m: &Model,
    d: &Draft,
    cycles: usize,
    keep: bool,
    first_depth: usize,
    head: bool,
    plan: impl Fn(usize) -> Option<Forced>,
) -> Run {
    let (mut c, mut cache, _) = activated(m, d, "s2", first_depth);
    let comm = Identity::new(0, 1);
    if keep {
        c.keep_rows().unwrap();
    }
    let (mut ids, mut lps) = (vec![], vec![]);
    for i in 0..cycles {
        let e = match plan(i) {
            None => c.step(m, d, &mut cache, &limits(64), &comm).unwrap(),
            Some(f) => {
                let depth = c.probe_block().unwrap().drafts.shape()[0] as usize;
                let e = c
                    .forced_step(m, d, &mut cache, &limits(64), f, head, &comm)
                    .unwrap();
                assert_eq!(e.conf.len(), if depth == 1 { 0 } else { depth });
                let read = &c.records()[i].conf;
                let want = if f.read && depth > 1 { f.width } else { 0 };
                assert_eq!(read, &e.conf[..want], "what the cycle read");
                // the first block is the activation's, drafted without
                let want = if i > 0 && depth > 1 && head { depth } else { 0 };
                assert_eq!(e.head.len(), want);
                let read = c.records()[i].head.len();
                assert_eq!(read, if f.read { f.width.min(want) } else { 0 });
                e.emitted
            }
        };
        ids.extend(e.tokens);
        lps.extend(e.logprobs.iter().map(|x| x.to_bits()));
    }
    let rows = c.take_rows();
    assert_eq!(rows.len(), if keep { cycles } else { 0 });
    assert!(
        rows.iter()
            .all(|r| r.probs.shape()[0] >= r.committed as i32)
    );
    let mut records = c.records().to_vec();
    for r in &mut records {
        r.ms = 0.0;
        r.conf.clear();
        r.head.clear();
    }
    Run {
        ids,
        lps,
        records,
        cache,
        rings: c.rings().clone(),
    }
}

fn assert_same(what: &str, got: &Run, want: &Run) {
    assert_eq!(got.ids, want.ids, "{what}: ids");
    assert_eq!(got.lps, want.lps, "{what}: log-probabilities");
    assert_eq!(got.records, want.records, "{what}: records");
    assert_cache_eq(what, &got.cache, &want.cache);
    assert_rings(what, &got.rings, &want.rings);
}

fn assert_rings(what: &str, got: &Rings, want: &Rings) {
    assert_eq!(got.offset(), want.offset(), "{what}: ring offset");
    for (g, w) in got.keys().iter().zip(want.keys()) {
        assert_bits(what, g.as_ref().unwrap(), w.as_ref().unwrap());
    }
}

/// A schedule equal to the policy's own choices gives the served request bit for bit: p kept or not, without the read
/// before the verify, and with the confidence head computed for every block.
#[test]
fn forced_cycles_are_the_served_ones() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let n = 4;
    let served = run(&m, &d, n, false, 5, false, |_| None);
    assert!(served.records.iter().all(|r| !r.copy));
    assert!(served.records.iter().any(|r| r.adopted));
    let plan = |read: bool| {
        let records = served.records.clone();
        move |i: usize| {
            Some(Forced {
                next_depth: records[i].call_draft_rows,
                width: records[i].rows - 1,
                read,
            })
        }
    };
    for (keep, read, head) in [
        (false, true, false),
        (true, true, false),
        (true, false, false),
        (true, true, true),
        (false, false, true),
    ] {
        let what = format!("kept {keep}, read {read}, head {head}");
        let got = run(&m, &d, n, keep, 5, head, plan(read));
        assert_same(&what, &got, &served);
    }
}

/// Next depth and width of a schedule through every depth.
const MIXED: [(usize, usize); 6] = [(3, 2), (1, 3), (4, 1), (2, 4), (5, 1), (3, 5)];

/// A mixed schedule runs the depths and widths it names, and emits the same with and without the reads.
#[test]
fn a_cycle_without_the_read_emits_the_same() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let plan = |read: bool| {
        move |i: usize| {
            let (next_depth, width) = MIXED[i];
            Some(Forced {
                next_depth,
                width,
                read,
            })
        }
    };
    let read = run(&m, &d, MIXED.len(), true, 5, false, plan(true));
    let got: Vec<_> = read.records.iter().map(|r| (r.depth, r.rows - 1)).collect();
    assert_eq!(got, [(5, 2), (3, 3), (1, 1), (4, 4), (2, 1), (5, 5)]);
    let blind = run(&m, &d, MIXED.len(), true, 5, false, plan(false));
    assert_same("no read", &blind, &read);
}

/// A live block with the rings it was drafted from, its anchor's position in the text and its confidence-head logits.
struct Live {
    s: usize,
    block: DraftBlock,
    rings: Rings,
    head: Vec<f32>,
}

/// A generation through [`MIXED`] on `seq` and the blocks its cycles verified, all but the first with their
/// confidence-head logits.
fn generation(m: &Model, d: &Draft, seq: &str) -> (Generation, Vec<Live>) {
    let (mut c, mut cache, first) = activated(m, d, seq, 5);
    let comm = Identity::new(0, 1);
    let mut g = Generation::start(&mut c, first.tokens, first.logprobs).unwrap();
    let mut live = vec![];
    for (i, (next_depth, width)) in MIXED.into_iter().enumerate() {
        live.push(Live {
            s: g.ids.len() - 1,
            block: c.probe_block().unwrap().clone(),
            rings: c.rings().clone(),
            head: vec![],
        });
        let forced = Forced {
            next_depth,
            width,
            read: i % 2 == 0,
        };
        let out = g
            .step(&mut c, m, d, &mut cache, &limits(64), forced, true, &comm)
            .unwrap();
        live[i].head = out.head;
    }
    (g, live)
}

fn floats(a: &Array) -> Vec<f32> {
    ops::contiguous(a).unwrap().to_vec::<f32>().unwrap()
}

fn anchors<'a>(d: &'a Draft, comm: &'a Identity) -> Anchors<'a> {
    Anchors {
        draft: d,
        temperature: T.0,
        top_p: T.1,
        key: "test",
        comm,
    }
}

/// Alone in its pass, the block at a live cycle's anchor has that cycle's rings, logits, distributions and
/// confidences bit for bit, with full rings (s2) and while they fill (s1: drafted after the read). With the
/// live block's drafts as the text, the recorded rows are the live ones: row j follows draft j - 1 and has draft j.
#[test]
fn anchor_blocks_are_the_live_ones() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    for seq in ["s2", "s1"] {
        let (g, live) = generation(&m, &d, seq);
        assert_eq!(live[1].rings.offset() >= 128, seq == "s2", "{seq}");
        let history = d.ring_history(&g.rings, &g.rows).unwrap();
        for l in &live {
            let what = format!("{seq} block at {}", l.s);
            let depth = l.block.drafts.shape()[0] as usize;
            let rings = history.rings(g.first + l.s as i64).unwrap();
            assert_rings(&what, &rings, &l.rings);
            let pass = d
                .anchor_blocks(&[rings], &g.ids[l.s..=l.s], depth, &comm)
                .unwrap();
            assert_bits(&what, &pass.logits, &l.block.logits);

            // the live drafts as the text, every id with a uniform p
            let drafts = l.block.drafts.to_vec::<u32>().unwrap();
            let vocab = l.block.logits.shape()[1];
            let mut text = Generation {
                ids: [&g.ids[..=l.s], &drafts].concat(),
                logprobs: vec![],
                first: g.first,
                rings: g.rings.clone(),
                rows: vec![],
            };
            let flat = 1.0 / vocab as f32;
            text.rows = vec![KeptRows {
                at: g.first + 1,
                committed: text.ids.len() - 2,
                probs: ops::full(
                    &[text.ids.len() as i32 - 2, vocab],
                    f64::from(flat),
                    Dtype::F32,
                )
                .unwrap(),
                taps: g.rows[0].taps.clone(),
            }];
            let text = Text {
                g: &text,
                kept: text.kept().unwrap(),
                history: &history,
            };
            let mut table = [Table::new(text.g.ids.len(), depth)];
            anchors(&d, &comm)
                .passes(&text, [l.s].chunks(1), &mut table, true)
                .unwrap();
            let [table] = table;
            let row = |c: &str| {
                let c = ON.iter().position(|x| *x == c).unwrap();
                table.on[c][l.s * depth..(l.s + 1) * depth].to_vec()
            };
            let q = floats(l.block.probs.as_ref().unwrap());
            let q: Vec<&[f32]> = q.chunks(vocab as usize).collect();
            if let Some(conf) = &l.block.conf {
                assert_eq!(row("lp"), floats(conf), "{what}: confidences");
            }
            let q_t: Vec<f32> = (0..depth).map(|j| q[j][drafts[j] as usize]).collect();
            assert_eq!(row("q_t"), q_t, "{what}: q of the text");
            assert_eq!(row("p_t"), vec![flat; depth], "{what}: p of the text");
            for (j, q) in q.iter().enumerate() {
                let near = |name: &str, want: f64| {
                    let got = f64::from(row(name)[j]);
                    assert!((got - want).abs() < 2e-3, "{what} {name} {j}: {got} {want}");
                };
                near("A", q.iter().map(|&x| f64::from(x.min(flat))).sum::<f64>());
                let ent = q.iter().filter(|x| **x > 0.0);
                near(
                    "ent",
                    -ent.map(|&x| f64::from(x) * f64::from(x).ln()).sum::<f64>(),
                );
            }
        }
    }
}

/// Cycles that commit several rows: the reference runtime's drafts, verified near T = 0, are accepted as it recorded
/// (0 to 5 of 5). The rings and logits rebuilt at every cycle's anchor are the live ones, and every id has the row it
/// was drawn from: its most likely id.
#[test]
fn several_committed_rows() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    for (seq, cycles) in [("s2", 6), ("s1", 9)] {
        let run = bundle("dspark-refs").file(&format!("cycles/{seq}-oracle-d5/cycles.json"));
        let doc = json(&run);
        let cold = Sampling::Sampled {
            temperature: 1e-3,
            top_p: T.1,
            rng: ChaCha20Rng::seed_from_u64(7),
        };
        let (mut c, mut cache, first) = activated_with(&m, &d, seq, 5, &[(1, -100.0)], cold);
        assert_eq!(first.tokens, u32s(&doc["tokens"])[..2], "{seq}");
        let mut g = Generation::start(&mut c, first.tokens, first.logprobs).unwrap();
        let mut live = vec![];
        let mut most = 0;
        for cycle in &doc["cycles"].as_array().unwrap()[..cycles] {
            let block = c.probe_block().unwrap().clone();
            live.push((g.ids.len() - 1, block, c.rings().clone()));
            c.probe_drafts(u32s(&cycle["drafts_verified"]));
            let forced = Forced {
                next_depth: 5,
                width: 5,
                read: true,
            };
            g.step(
                &mut c,
                &m,
                &d,
                &mut cache,
                &limits(64),
                forced,
                false,
                &comm,
            )
            .unwrap();
            let accepted = c.records().last().unwrap().accepted;
            assert_eq!(
                accepted as u64,
                cycle["accepted"].as_u64().unwrap(),
                "{seq}"
            );
            most = most.max(accepted);
        }
        assert!(most >= 3, "{seq}: at most {most} accepted");
        let history = d.ring_history(&g.rings, &g.rows).unwrap();
        for (s, block, want) in &live {
            let what = format!("{seq} block at {s}");
            let rings = history.rings(g.first + *s as i64).unwrap();
            assert_rings(&what, &rings, want);
            let pass = d
                .anchor_blocks(&[rings], &g.ids[*s..=*s], 5, &comm)
                .unwrap();
            assert_bits(&what, &pass.logits, &block.logits);
        }
        for (s, at) in g.kept().unwrap().into_iter().enumerate().skip(2) {
            let (cycle, r) = at.unwrap();
            let p = floats(&rows(&g.rows[cycle].probs, &[r as usize]).unwrap());
            let best = p.iter().copied().fold(0.0, f32::max);
            assert_eq!(p[g.ids[s] as usize], best, "{seq}: id {s}");
            assert!(best > 0.5, "{seq}: id {s} has p = {best}");
        }
    }
}

/// The columns of a generation recorded in batched passes: which cells have values; the ids' own p; the paths behind a
/// miss recomputed row by row from their recorded tokens; the head; the batched `A` near the block's alone.
#[test]
fn recorded_columns() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let d = draft(&m);
    let comm = Identity::new(0, 1);
    let (mut g, live) = generation(&m, &d, "s2");
    let rec = anchors(&d, &comm);
    let depths = [1, 3];
    // the live blocks drafted again alone have the live confidences and confidence-head logits bit for bit
    let again: Vec<(usize, usize)> = live
        .iter()
        .map(|l| (l.s, l.block.drafts.shape()[0] as usize))
        .collect();
    let (columns, alone) = rec.record(&g, &depths, &again).unwrap();
    // without depths, only the positions and the blocks again (as bits: past the end of the text the logits are NaN)
    let (few, same) = rec.record(&g, &[], &again).unwrap();
    assert_eq!(few.len(), 4);
    let bits = |rows: &[LiveRows]| -> Vec<Vec<u32>> {
        let columns = rows.iter().flatten();
        columns
            .map(|c| c.iter().map(|x| x.to_bits()).collect())
            .collect()
    };
    assert_eq!(bits(&same), bits(&alone));
    let mut heads = 0;
    for (l, [lp, logits]) in live.iter().zip(&alone) {
        // the rows whose earlier drafts are the text; with none accepted, the first
        if let Some(conf) = &l.block.conf {
            assert_eq!(lp[0], floats(conf)[0], "at {}", l.s);
        }
        if let Some(logit) = l.head.first() {
            assert_eq!(logits[0], *logit, "head at {}", l.s);
            heads += 1;
        }
    }
    assert_eq!(heads, 4); // the blocks of depth 2 or more after the first
    // every row of a live block's logits, from its own drafts
    for l in live.iter().filter(|l| !l.head.is_empty()) {
        let (h, pre) = l.block.stages.last().unwrap();
        let drafts = l.block.drafts.to_vec::<u32>().unwrap();
        let previous = [&g.ids[l.s..=l.s], &drafts[..drafts.len() - 1]].concat();
        let previous = Array::from_slice(&previous, &[drafts.len() as i32]);
        let z = &l.block.logits;
        let r = d.draft_rows(z, (h, pre), &previous, T, None);
        assert_eq!(floats(&r.unwrap().head), l.head, "at {}", l.s);
    }
    let columns: BTreeMap<String, Column> =
        columns.into_iter().map(|c| (c.name.clone(), c)).collect();
    let f = |name: &str| match &columns[name].values {
        Values::F32(v) => v.clone(),
        Values::I32(_) => panic!("{name} is i32"),
    };
    let n = g.ids.len();
    assert_eq!(columns["d3.off.lp"].shape, [n, 3, 3]);
    assert!(f("p_top")[..2].iter().all(|v| v.is_nan()));
    assert!(f("p_top")[2..].iter().all(|v| *v > 0.0 && *v <= 1.0));

    let history = d.ring_history(&g.rings, &g.rows).unwrap();
    for depth in depths {
        let on = |c: &str| f(&format!("d{depth}.{c}"));
        for s in 0..n {
            for j in 0..depth {
                let i = s * depth + j;
                assert_eq!(on("base_lp")[i].is_finite(), s > 0, "base_lp {s} {j}");
                for c in ["lp", "lp2", "ent", "head"] {
                    assert_eq!(on(c)[i].is_finite(), s > 0 && s + j < n, "{c} {s} {j}");
                }
                for c in ["q_t", "p_t", "A"] {
                    assert_eq!(on(c)[i].is_finite(), s > 0 && s + j + 1 < n, "{c} {s} {j}");
                }
            }
        }
        let Values::I32(x) = &columns[&format!("d{depth}.off.x")].values else {
            panic!("ids are i32")
        };
        let mut missed = 0;
        let ids: Vec<usize> = (1..n).collect();
        for at in ids.chunks(ANCHORS) {
            let rings: Vec<Rings> = at
                .iter()
                .map(|&s| history.rings(g.first + s as i64).unwrap())
                .collect();
            let first: Vec<u32> = at.iter().map(|&s| g.ids[s]).collect();
            let pass = d.anchor_blocks(&rings, &first, depth, &comm).unwrap();
            for (a, &s) in at.iter().enumerate() {
                for (i, j) in (0..depth).flat_map(|i| (0..depth).map(move |j| (i, j))) {
                    let cell = (s * depth + i) * depth + j;
                    let off = |c: &str| on(&format!("off.{c}"))[cell];
                    if j < i || i + 1 == depth || s + i + 1 >= n {
                        assert!(x[cell] == -1 && off("q_x").is_nan(), "{s} {i} {j}");
                        continue;
                    }
                    if x[(s * depth + i) * depth + i] == -1 {
                        continue; // no miss is possible
                    }
                    missed += 1;
                    let previous = match j == i {
                        true => g.ids[s + j],
                        false => x[cell - 1] as u32,
                    };
                    let one = [a * depth + j];
                    let r = d
                        .draft_rows(
                            &rows(&pass.logits, &one).unwrap(),
                            (
                                &rows(&pass.last.0, &one).unwrap(),
                                &rows(&pass.last.1, &one).unwrap(),
                            ),
                            &Array::from_slice(&[previous], &[1]),
                            T,
                            None,
                        )
                        .unwrap();
                    assert_eq!(off("q_x"), floats(&r.q)[x[cell] as usize], "{s} {i} {j}");
                    if j > i {
                        assert_eq!(off("lp"), floats(&r.top)[0], "{s} {i} {j}");
                        assert_eq!(off("lp2"), floats(&r.second)[0], "{s} {i} {j}");
                        let got = floats(&r.head)[0];
                        assert_eq!(off("head"), got, "{s} {i} {j}");
                    } else {
                        assert!(off("lp").is_nan());
                        let p_x = on("off.p_x")[s * depth + i];
                        let (c, r) = g.kept().unwrap()[s + i + 1].unwrap();
                        let p = floats(&rows(&g.rows[c].probs, &[r as usize]).unwrap());
                        assert_eq!(p_x, p[x[cell] as usize], "{s} {i}");
                    }
                }
            }
        }
        assert!(depth == 1 || missed > n, "{missed} rows behind misses");
    }
    // a batched pass rounds otherwise than the live block's own, no more
    for l in live.iter().filter(|l| l.block.drafts.shape()[0] == 3) {
        let conf = floats(l.block.conf.as_ref().unwrap())[0];
        let lp = f("d3.lp")[l.s * 3];
        assert!((conf - lp).abs() < 0.5, "at {}: {conf} {lp}", l.s);
    }
    // an id with another row's p is refused
    let last = g.ids.len() - 1;
    g.ids.swap(last, 2);
    assert!(rec.positions(&g).is_err());
}

/// The rejected draft's law: over a fine grid of uniforms, [`missed`] draws x as often as (q − p)⁺ weighs it.
#[test]
fn missed_drafts_follow_the_excess_of_q() {
    let _g = leo_mlx::test::gpu_lock();
    let (q, p) = ([0.5f32, 0.1, 0.25, 0.15], [0.2f32, 0.3, 0.2, 0.3]);
    let n = 7000;
    let tile = |v: &[f32; 4]| Array::from_slice(&v.repeat(n), &[n as i32, 4]);
    let u: Vec<f32> = (0..n).map(|i| (i as f32 + 0.5) / n as f32).collect();
    let (x, total) = missed(&tile(&q), &tile(&p), &Array::from_slice(&u, &[n as i32])).unwrap();
    assert!((floats(&total)[0] - 0.35).abs() < 1e-6);
    let mut seen = [0usize; 4];
    for x in x.to_vec::<i32>().unwrap() {
        seen[x as usize] += 1;
    }
    let want = [6000, 0, 1000, 0];
    assert!(
        seen.iter().zip(want).all(|(&s, w)| s.abs_diff(w) <= 2),
        "{seen:?}"
    );
}

/// A draft block of two rows over three tokens, and the target after every prefix.
struct Toy {
    q1: [f64; 3],
    q2: [[f64; 3]; 3],
    p1: [f64; 3],
    p2: [[f64; 3]; 3],
    p3: [[[f64; 3]; 3]; 3],
}

/// The text's three ids, the width K, the accepted m and the rejected draft (3: none).
type Outcome = (usize, usize, usize, usize, usize, usize);
type Law = BTreeMap<Outcome, f64>;

impl Toy {
    /// Distributions that differ by row and prefix, some with zeros (outside a nucleus).
    fn new() -> Self {
        let mut k = 0u32;
        let mut row = || {
            k += 1;
            let w = [1, 2, 3].map(|i| f64::from((k * 7 + i * i * 5 + k * i * 3) % 6));
            let sum: f64 = w.iter().sum();
            w.map(|x| x / sum)
        };
        Self {
            q1: row(),
            q2: [row(), row(), row()],
            p1: row(),
            p2: [row(), row(), row()],
            p3: [(); 3].map(|()| [row(), row(), row()]),
        }
    }

    /// The width: both rows iff the second row's confidence, which follows from the first draft, reaches 0.5.
    fn width(&self, x1: usize) -> usize {
        1 + usize::from(self.q2[x1].iter().copied().fold(0.0, f64::max) >= 0.5)
    }

    /// Adds the outcomes that start with the ids `text`, the rest drawn from the target.
    fn rest(&self, law: &mut Law, text: &[usize], w: f64, k: usize, m: usize, x: usize) {
        if let [a, b, c] = text[..] {
            *law.entry((a, b, c, k, m, x)).or_default() += w;
            return;
        }
        let p = match text[..] {
            [] => &self.p1,
            [a] => &self.p2[a],
            _ => &self.p3[text[0]][text[1]],
        };
        for (t, p) in p.iter().enumerate().filter(|(_, p)| **p > 0.0) {
            self.rest(law, &[text, &[t]].concat(), w * p, k, m, x);
        }
    }

    /// The live cycle: x1 ~ q1, x2 ~ q2(x1); accept with min(1, p / q), else emit from (p − q)⁺ normalized.
    fn live(&self) -> Law {
        let mut law = Law::new();
        for x1 in 0..3 {
            let k = self.width(x1);
            for x2 in 0..3 {
                let mut w = self.q1[x1] * self.q2[x1][x2];
                let mut text = vec![];
                for (m, (x, q, p)) in [(x1, &self.q1, &self.p1), (x2, &self.q2[x1], &self.p2[x1])]
                    .into_iter()
                    .take(k)
                    .enumerate()
                {
                    if w == 0.0 {
                        break;
                    }
                    let accept = (p[x] / q[x]).min(1.0);
                    let excess: Vec<f64> = (0..3).map(|t| (p[t] - q[t]).max(0.0)).collect();
                    let sum: f64 = excess.iter().sum();
                    for t in (0..3).filter(|&t| excess[t] > 0.0 && accept < 1.0) {
                        let v = w * (1.0 - accept) * excess[t] / sum;
                        self.rest(&mut law, &[&text[..], &[t]].concat(), v, k, m, x);
                    }
                    w *= accept;
                    text.push(x);
                }
                if w > 0.0 {
                    self.rest(&mut law, &text, w, k, k, 3);
                }
            }
        }
        law
    }

    /// The replay: the text from the target, then accepts with min(1, q(t) / p(t)) and the rejected draft from
    /// `miss(q, p)`, a distribution.
    fn replayed(&self, miss: fn(&[f64; 3], &[f64; 3]) -> [f64; 3]) -> Law {
        let mut law = Law::new();
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let w = self.p1[a] * self.p2[a][b] * self.p3[a][b][c];
                    if w == 0.0 {
                        continue;
                    }
                    let u1 = (self.q1[a] / self.p1[a]).min(1.0);
                    for (x, r) in miss(&self.q1, &self.p1).into_iter().enumerate() {
                        let v = w * (1.0 - u1) * r;
                        *law.entry((a, b, c, self.width(x), 0, x)).or_default() += v;
                    }
                    let k = self.width(a);
                    if k == 1 {
                        *law.entry((a, b, c, 1, 1, 3)).or_default() += w * u1;
                        continue;
                    }
                    let u2 = (self.q2[a][b] / self.p2[a][b]).min(1.0);
                    for (x, r) in miss(&self.q2[a], &self.p2[a]).into_iter().enumerate() {
                        let v = w * u1 * (1.0 - u2) * r;
                        *law.entry((a, b, c, 2, 1, x)).or_default() += v;
                    }
                    *law.entry((a, b, c, 2, 2, 3)).or_default() += w * u1 * u2;
                }
            }
        }
        law
    }
}

fn distance(a: &Law, b: &Law) -> f64 {
    let keys: std::collections::BTreeSet<&Outcome> = a.keys().chain(b.keys()).collect();
    let of = |l: &Law, k: &Outcome| l.get(k).copied().unwrap_or(0.0);
    keys.iter()
        .map(|k| (of(a, k) - of(b, k)).abs())
        .sum::<f64>()
        / 2.0
}

/// The joint law of (text, K, m, the rejected draft) of a live cycle equals that of its replay from the recorded text,
/// for a width that reads the second row's confidence; a rejected draft drawn from q instead of (q − p)⁺ does not.
#[test]
fn a_replayed_cycle_has_the_live_law() {
    let toy = Toy::new();
    let live = toy.live();
    assert!((live.values().sum::<f64>() - 1.0).abs() < 1e-12);
    for (k, m) in [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2)] {
        let mass: f64 = live
            .iter()
            .filter(|(o, _)| (o.3, o.4) == (k, m))
            .map(|(_, w)| w)
            .sum();
        assert!(mass > 0.01, "K = {k}, m = {m} has mass {mass}");
    }
    let excess = |q: &[f64; 3], p: &[f64; 3]| {
        let w = [0, 1, 2].map(|i| (q[i] - p[i]).max(0.0));
        let sum: f64 = w.iter().sum();
        w.map(|x| if sum > 0.0 { x / sum } else { 0.0 })
    };
    let same = distance(&live, &toy.replayed(excess));
    assert!(same < 1e-12, "total variation {same}");
    let naive = distance(&live, &toy.replayed(|q, _| *q));
    assert!(naive > 0.01, "the control passes: {naive}");
}
