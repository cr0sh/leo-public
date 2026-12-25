//! No decode call builds a Metal pipeline once the load step ([`crate::served`]) has run, whatever the call holds:
//! rows, streams, depths, positions, sampling. A pipeline built at its first use costs some 30 ms inside the call
//! that needs it. Each test prints a line per pipeline that is not built ahead: `NEW`, the call, MLX's name for the
//! pipeline, the primitive and its encode milliseconds.

use std::cell::OnceCell;

use leo_mlx::test::{PipelineUse, pipelines_new, pipelines_record};
use leo_mlx::{Dtype, synchronize};

use super::*;
use crate::batch::MAX_BATCH;
use crate::batch::tests::{core_starts, recorded_starts};
use crate::dspark::draft::PrepareReq;
use crate::dspark::shortlist::Rows;
use crate::fixtures::server_picks;
use crate::served;

/// The served block size: the drafts a stream's block holds at most.
const DEPTH: usize = 5;
/// The verify rows a stream holds at most.
const ROWS: usize = DEPTH + 1;

const TOP_P: (f32, f32) = (1.0, 0.95);
const TOP_1: (f32, f32) = (1.0, 1.0);
/// A temperature whose blocks alone do not come from the shortlist.
const HOT: (f32, f32) = (1.1, 1.0);

/// Prints what each call selects first.
pub(crate) struct Recorder {
    all: Vec<(String, PipelineUse)>,
}

impl Recorder {
    pub(crate) fn start() -> Self {
        synchronize().unwrap();
        pipelines_record().unwrap();
        pipelines_new();
        Self { all: vec![] }
    }

    /// Runs the load step: what it uses itself is known from then on, and nothing that was selected before the
    /// recorder.
    pub(crate) fn load<T>(&mut self, f: impl FnOnce() -> T) -> T {
        let out = f();
        synchronize().unwrap();
        pipelines_new();
        out
    }

    pub(crate) fn call<T>(&mut self, what: impl Into<String>, f: impl FnOnce() -> T) -> T {
        let out = f();
        synchronize().unwrap();
        let (what, new) = (what.into(), pipelines_new());
        for u in new {
            println!("NEW\t{what}\t{}\t{}\t{:.1}", u.name, u.primitive, u.ms);
            self.all.push((what.clone(), u));
        }
        out
    }

    /// Fails if a call selected a pipeline that the load step had not built, naming both.
    pub(crate) fn finish(self) {
        let built: Vec<String> = self
            .all
            .iter()
            .map(|(what, u)| format!("{what}: {}", u.name))
            .collect();
        assert!(
            built.is_empty(),
            "{} pipelines were first built in a call: a count that changes while serving is a template value that \
             `served` does not cover, or an MLX operation takes a new form:\n{}",
            built.len(),
            built.join("\n")
        );
    }
}

/// One stream of the sweep: its cache moves on with every call, so its positions take every offset in time.
struct Lane {
    cache: Cache,
    token: Array,
    seed: usize,
}

impl Lane {
    fn new(cache: &Cache, seed: usize) -> Self {
        Self {
            cache: cache.clone(),
            token: Array::from_slice(&[17 + seed as u32], &[1]),
            seed,
        }
    }

    /// A number below `n`, the next of this lane's.
    fn next(&mut self, n: usize) -> usize {
        self.seed = (self.seed * 1_103_515_245 + 12_345) & 0x7fff_ffff;
        (self.seed >> 8) % n
    }
}

type Biases = &'static [(u32, f32)];

/// How a call's streams sample.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Pick {
    Greedy,
    Biased,
    Sampled,
    TopOne,
    /// By stream: greedy, sampled, biased.
    Mixed,
}

impl Pick {
    /// The stream's (temperature, top_p) when sampled, and its logit biases.
    fn of(self, stream: usize) -> (Option<(f32, f32)>, Biases) {
        match (self, stream % 3) {
            (Pick::Greedy, _) | (Pick::Mixed, 0) => (None, &[]),
            (Pick::Biased, _) => (None, &BIASES),
            (Pick::Sampled, _) | (Pick::Mixed, 1) => (Some(TOP_P), &[]),
            (Pick::TopOne, _) => (Some(TOP_1), &[]),
            (Pick::Mixed, _) => (Some(TOP_P), &BIASES),
        }
    }
}

/// One verify call of `rows` (R per stream) on `lanes`, its emitted rows as the cycle reads them (with the top rows),
/// then each stream's rollback to a pseudorandom count.
fn verify(m: &Model, lanes: &mut [Lane], rows: &[usize], pick: Pick) {
    let comm = Identity::new(0, 1);
    let vocab = m.cfg.vocab();
    let ids: Vec<Vec<u32>> = rows
        .iter()
        .map(|&r| (1..r as u32).map(|j| 100 + j).collect())
        .collect();
    let drafts: Vec<Array> = ids
        .iter()
        .map(|i| Array::from_slice(i, &[i.len() as i32]))
        .collect();
    let q: Vec<Array> = ids.iter().map(|i| one_hot(i, vocab).unwrap()).collect();
    let uniforms = [0.5f32; ROWS];
    let mut streams: Vec<VerifyStream> = lanes
        .iter_mut()
        .enumerate()
        .map(|(i, lane)| {
            let (sampled, biases) = pick.of(i);
            VerifyStream {
                next_main: &lane.token,
                drafts: &drafts[i],
                biases,
                sampled: sampled.map(|(temperature, top_p)| SampledVerify {
                    q: &q[i],
                    temperature,
                    top_p,
                    accept: &uniforms[..ids[i].len()],
                    residual: 0.5,
                }),
                cache: &mut lane.cache,
            }
        })
        .collect();
    let outs = m.verify_batch(&mut streams, &comm).unwrap();
    drop(streams);
    for (((lane, (out, stash)), &r), i) in lanes.iter_mut().zip(outs).zip(rows).zip(0..) {
        let lps = match &out.lps {
            Some(lps) => lps.clone(),
            None => target_lps(
                &out.logprobs,
                &ops::slice(&out.packet, &[1], &[1 + r as i32], &[1]).unwrap(),
            )
            .unwrap(),
        };
        async_eval(&[&out.packet, &lps, &out.taps, &out.anchor, &out.accepted]).unwrap();
        async_eval(&index_key_views(m, &lane.cache)).unwrap();
        let kept = lane.next(r);
        if pick.of(i).1.is_empty() {
            let top: Vec<Array> = (0..=kept)
                .map(|j| top_row(&out.logprobs, j).unwrap())
                .collect();
            eval(&top.iter().collect::<Vec<_>>()).unwrap();
        }
        if r > 1 && pick.of(i).0.is_none() {
            eval(&[&m.verify_fallback(&out, &drafts[i]).unwrap()]).unwrap();
        }
        m.rollback(&mut lane.cache, stash, kept).unwrap();
    }
}

/// One plain step of `lanes`, one stream on the decode step and more on the batched one, with the picks of `pick`.
fn plain(m: &Model, lanes: &mut [Lane], pick: Pick) {
    let comm = Identity::new(0, 1);
    let tokens: Vec<Array> = lanes.iter().map(|l| l.token.clone()).collect();
    if let [lane] = lanes {
        let (logits, taps) = m
            .decode_lazy_taps(&tokens[0], &mut lane.cache, &comm)
            .unwrap();
        let (sampled, biases) = pick.of(0);
        let mut out = vec![taps];
        match sampled {
            None => {
                let (t, l, row) = pick_rows(&logits.0, biases).unwrap();
                out.extend([t, l, row]);
            }
            Some((t, p)) => {
                let (t, l, f, row) = pick_sampled_rows(&logits.0, biases, t, p, 0.5).unwrap();
                out.extend([t, l, f, row]);
            }
        }
        eval(&out.iter().collect::<Vec<_>>()).unwrap();
        return;
    }
    let refs: Vec<&Array> = tokens.iter().collect();
    let mut caches: Vec<&mut Cache> = lanes.iter_mut().map(|l| &mut l.cache).collect();
    let logits = m.decode_batch(&refs, &mut caches, &comm).unwrap();
    let params: Vec<(f32, f32)> = (0..refs.len())
        .map(|i| pick.of(i).0.unwrap_or((0.0, 1.0)))
        .collect();
    let u = Array::from_slice(&vec![0.5f32; refs.len()], &[refs.len() as i32]);
    let tokens = sample::pick_token_rows(&logits.0, &params, &u).unwrap();
    let mut out = vec![tokens];
    for j in 0..refs.len() {
        let row = top_row(&logits.0, j).unwrap();
        let lse = ops::logsumexp(&row, 0, true).unwrap();
        out.push(ops::subtract(&row, &lse).unwrap());
        out.push(sample::finite(&row).unwrap());
        out.push(ops::take(&row, &top_token(&out[0], j), 0).unwrap());
    }
    eval(&out.iter().collect::<Vec<_>>()).unwrap();
}

/// Entry `j` of tokens [B], [].
fn top_token(tokens: &Array, j: usize) -> Array {
    let j = j as i32;
    ops::reshape(&ops::slice(tokens, &[j], &[j + 1], &[1]).unwrap(), &[]).unwrap()
}

/// `n` rows over `streams` streams of 1 ..= `most` rows: as equal as they get, or the first ones as wide as they get.
fn split_rows(n: usize, streams: usize, most: usize, equal: bool) -> Vec<usize> {
    let mut left = n - streams;
    (0..streams)
        .map(|i| {
            let more = if equal {
                left.div_ceil(streams - i)
            } else {
                left.min(most - 1)
            };
            left -= more;
            1 + more
        })
        .collect()
}

/// Draft rings and the width of the taps they take.
struct Primed {
    rings: Rings,
    taps: i32,
}

/// Draft rings holding `rows` rows of taps.
fn primed(m: &Model, d: &Draft, rows: usize) -> Primed {
    let taps = 3 * m.cfg.dim() as i32;
    let mut rings = d.rings();
    let prompt = ops::full(&[1, rows as i32, taps], 0.01, Dtype::BF16).unwrap();
    d.prime(&mut rings, &prompt, 0).unwrap();
    eval(&rings.keys().iter().flatten().collect::<Vec<_>>()).unwrap();
    Primed { rings, taps }
}

/// One draft pass of streams of `depths` after verify blocks of `rows`: prepared from all their rows, or made after the
/// read from `rows` committed ones. Returns the rings it left.
fn draft_pass(
    d: &Draft,
    rings: &[Primed],
    depths: &[usize],
    rows: &[usize],
    pick: Pick,
    after: bool,
) -> Vec<Rings> {
    let comm = Identity::new(0, 1);
    let width = rings[0].taps;
    let uniforms = [0.5f32; DEPTH];
    let taps: Vec<Array> = rows
        .iter()
        .map(|&r| ops::full(&[1, r as i32, width], 0.02, Dtype::BF16).unwrap())
        .collect();
    let accepted = Array::from_slice(&[0i32], &[1]);
    let anchor = Array::from_slice(&[5u32], &[1]);
    let mut rings: Vec<Rings> = rings.iter().map(|r| r.rings.clone()).collect();
    let blocks: Vec<Option<DraftBlock>> = if after {
        let mut reqs: Vec<DraftReq> = rings
            .iter_mut()
            .enumerate()
            .map(|(i, rings)| DraftReq {
                rings,
                taps: &taps[i],
                anchor: &anchor,
                depth: depths[i],
                biases: pick.of(i).1,
                pick: draft_pick(pick.of(i).0, &uniforms),
            })
            .collect();
        let blocks = d.draft_batch(&mut reqs, &comm).unwrap();
        blocks.into_iter().map(Some).collect()
    } else {
        let reqs: Vec<PrepareReq> = rings
            .iter()
            .enumerate()
            .map(|(i, rings)| PrepareReq {
                rings,
                taps: &taps[i],
                accepted: &accepted,
                anchor: &anchor,
                depth: depths[i],
                biases: pick.of(i).1,
                pick: draft_pick(pick.of(i).0, &uniforms),
                keys: None,
            })
            .collect();
        d.prepare_batch(&reqs, &comm).unwrap()
    };
    for b in blocks.iter().flatten() {
        eval(&b.arrays()).unwrap();
    }
    eval(
        &rings
            .iter()
            .flat_map(|r| r.keys().iter().flatten())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    rings
}

/// A sampled request that runs alone ([`survival`]) from `cache` on: verifies of 5, 4, 3 and 2 rows, then one as wide
/// as its block says. Its text makes the head of a listed block score `rows` first.
fn alone(m: &Model, d: &Draft, cache: &Cache, (t, p): (f32, f32), biases: Biases, rows: Rows) {
    let comm = Identity::new(0, 1);
    let text = listed::texts().into_iter().find(|t| t.0 == rows);
    let text = text.expect("a text for both").1;
    let at = u32::try_from(crate::decode::position(cache).unwrap()).unwrap();
    let Primed { rings, taps } = primed(m, d, at as usize - 1);
    let mut c = Cycle::from_parts(
        d,
        rings,
        &ops::full(&[1, 1, taps], 0.01, Dtype::BF16).unwrap(),
        &Array::from_slice(&[at], &[1]),
        // no token twice: no context copy
        text,
        DEPTH,
        biases,
        sampled(9, t, p),
        &comm,
    )
    .unwrap();
    let from_list = (t <= 1.0 && biases.is_empty()).then_some(rows);
    assert_eq!(listed::path(&c), from_list, "T {t}, top_p {p}");
    c.test.widths = [4, 3, 2, 1].into_iter().collect();
    let mut cache = cache.clone();
    let lim = Limits {
        max_emit: 8,
        stop: &|_| false,
    };
    for _ in 0..5 {
        c.step(m, d, &mut cache, &lim, &comm).unwrap();
    }
    let rows: Vec<usize> = c.records().iter().map(|r| r.rows).collect();
    assert_eq!(rows[..4], [5, 4, 3, 2]);
    assert!(c.records().iter().all(|r| r.survival && r.depth == 4));
}

/// `streams` served cycles from s2's state, `steps` batched steps of forced widths. Sampled ones of `depth` 4 and 5 draft
/// by [`survival`]: their first blocks are 4 deep, listed where the pick has no biases, the later ones 3 deep in a group.
fn cycles(
    m: &Model,
    d: &Draft,
    s2: &Activated,
    streams: usize,
    depth: usize,
    pick: Pick,
    steps: usize,
) {
    let mut cs: Vec<(Cycle, Cache)> = (0..streams)
        .map(|i| {
            let (params, biases) = pick.of(i);
            let sampling = params.map_or(Sampling::Greedy, |(t, p)| sampled(7 + i as u64, t, p));
            let from_list = params.is_some() && biases.is_empty() && depth >= survival::DEPTH;
            let (mut c, cache) = s2.cycle_with(d, depth, biases, sampling);
            assert_eq!(listed::path(&c).is_some(), from_list, "stream {i}");
            // at most as wide as every block of the request is deep
            let depth = match c.rule() {
                "survival" => survival::GROUP_DEPTH,
                _ => depth,
            };
            c.test.widths = (0..steps).map(|s| 1 + (s + i) % depth).collect();
            (c, cache)
        })
        .collect();
    let lim = Limits {
        max_emit: 1000,
        stop: &|_| false,
    };
    for _ in 0..steps {
        let mut vs: Vec<CycleStream> = cs
            .iter_mut()
            .map(|(cycle, cache)| CycleStream {
                cycle,
                cache,
                lim: &lim,
            })
            .collect();
        for out in Cycle::step_batch(&mut vs, m, d, &Identity::new(0, 1)).unwrap() {
            out.unwrap();
        }
    }
}

/// What the sweep's calls run on.
struct Sweep<'a> {
    m: &'a Model,
    d: &'a Draft,
    /// What cycles start from, made at the first.
    s2: OnceCell<Activated>,
    /// The start caches: [`every_start`]'s, or a few.
    starts: Vec<Cache>,
    rec: Recorder,
}

/// The positions of the synthetic start caches: short of a full window, and past each change of the index's form.
const AT: [usize; 7] = [127, 1023, 2050, 16387, 131_073, 5000, 9001];

/// Start caches of eight streams, as indices into [`Sweep::starts`]: a full window without top-k selection, long
/// contexts, a filling window, and two of all kinds.
const MIXES: [[usize; MAX_BATCH]; 5] = [
    [1, 4, 1, 4, 1, 4, 1, 4],
    [5, 9, 10, 11, 5, 9, 12, 13],
    [0, 3, 6, 0, 3, 6, 0, 3],
    [7, 0, 1, 5, 10, 8, 2, 4],
    [11, 10, 9, 1, 8, 2, 6, 7],
];

/// 15, 159, 1099, 40, 300, 1101 and 0 tokens, then [`AT`]'s.
fn every_start(m: &Model) -> Vec<Cache> {
    core_starts(m, 1, &AT).into_iter().map(|s| s.1).collect()
}

const PICKS: [Pick; 5] = [
    Pick::Sampled,
    Pick::Greedy,
    Pick::Biased,
    Pick::TopOne,
    Pick::Mixed,
];

impl<'a> Sweep<'a> {
    fn new(m: &'a Model, d: &'a Draft, starts: Vec<Cache>) -> Self {
        Self {
            m,
            d,
            s2: OnceCell::new(),
            starts,
            rec: Recorder::start(),
        }
    }

    fn lanes(&self, starts: &[usize]) -> Vec<Lane> {
        starts
            .iter()
            .enumerate()
            .map(|(i, &s)| Lane::new(&self.starts[s], 3 + 7 * i))
            .collect()
    }

    fn cycles(&mut self, streams: usize, depth: usize, pick: Pick, steps: usize) {
        let (m, d) = (self.m, self.d);
        let s2 = self.s2.get_or_init(|| activated(m, d));
        self.rec
            .call(format!("cycle S{streams} depth{depth} {pick:?}"), || {
                cycles(m, d, s2, streams, depth, pick, steps)
            });
    }

    fn alone(&mut self, start: usize, params: (f32, f32), biases: Biases, rows: Rows) {
        let (m, d, cache) = (self.m, self.d, &self.starts[start]);
        let what = format!(
            "alone start{start} {params:?} {} biases {rows:?}",
            biases.len()
        );
        self.rec
            .call(what, || alone(m, d, cache, params, biases, rows));
    }

    fn plain(&mut self, what: &str, lanes: &mut [Lane], pick: Pick) {
        let m = self.m;
        let what = format!("plain B{} {what} {pick:?}", lanes.len());
        self.rec.call(what, || plain(m, lanes, pick));
    }

    fn verify(&mut self, what: &str, lanes: &mut [Lane], rows: &[usize], pick: Pick) {
        let m = self.m;
        let n: usize = rows.iter().sum();
        let what = format!("verify N{n} {rows:?} {what} {pick:?}");
        self.rec.call(what, || verify(m, lanes, rows, pick));
    }

    /// [`draft_pass`] on `rings`, made after the read and, when every ring can take one, prepared.
    fn draft(&mut self, rings: &[Primed], depths: &[usize], rows: &[usize], pick: Pick) {
        let d = self.d;
        let full = rings.iter().all(|r| r.rings.offset() >= 128);
        for after in [false, true] {
            // a filling ring takes no prepared block
            if after || full {
                let total: usize = depths.iter().sum();
                let what = format!(
                    "draft D{total} {depths:?} taps{rows:?} {pick:?} full={full} after={after}"
                );
                self.rec
                    .call(what, || draft_pass(d, rings, depths, rows, pick, after));
            }
        }
    }

    fn primed(&self, rows: &[usize]) -> Vec<Primed> {
        rows.iter().map(|&n| primed(self.m, self.d, n)).collect()
    }

    fn plain_calls(&mut self) {
        for s in 0..self.starts.len() {
            let mut lane = self.lanes(&[s]);
            for pick in PICKS {
                self.plain(&format!("start{s}"), &mut lane, pick);
            }
        }
        for (x, mix) in MIXES.iter().enumerate() {
            for b in 2..=MAX_BATCH {
                let mut lanes = self.lanes(&mix[..b]);
                for step in 0..3 {
                    self.plain(&format!("mix{x}"), &mut lanes, PICKS[(b + step) % 5]);
                }
            }
        }
    }

    fn single_verify_calls(&mut self) {
        for s in 0..self.starts.len() {
            let mut lane = self.lanes(&[s]);
            for pick in PICKS {
                for r in 1..=ROWS {
                    // twice: the second at another offset modulo the compression ratio
                    for _ in 0..2 {
                        self.verify(&format!("start{s}"), &mut lane, &[r], pick);
                    }
                }
            }
        }
    }

    /// Of the streams of `mixes`, some of [`MIXES`].
    fn batched_verify_calls(&mut self, mixes: std::ops::Range<usize>) {
        for x in mixes {
            let mix = MIXES[x];
            for b in 2..=MAX_BATCH {
                let mut lanes = self.lanes(&mix[..b]);
                for n in b..=(b * ROWS).min(MAX_BATCH_ROWS) {
                    for equal in [true, false] {
                        let rows = split_rows(n, b, ROWS, equal);
                        self.verify(&format!("mix{x}"), &mut lanes, &rows, PICKS[(n + b) % 5]);
                    }
                }
            }
        }
    }

    fn draft_calls(&mut self) {
        // one stream's window filling row by row, at each depth
        for depth in (1..=DEPTH).rev() {
            let mut ring = self.primed(&[1]);
            let d = self.d;
            for s in 2..=130 {
                self.rec.call(format!("ring {s} depth{depth}"), || {
                    let after = draft_pass(d, &ring, &[depth], &[1], Pick::Greedy, true);
                    ring[0].rings = after.into_iter().next().unwrap();
                });
            }
        }
        // the prompt's taps: the rows of its last chunk, any number up to a whole one
        for n in (1..=40).chain([100, 127, 128, 129, 500, 4096]) {
            let (m, d) = (self.m, self.d);
            self.rec.call(format!("prime {n}"), || primed(m, d, n));
        }
        let full = self.primed(&[130, 133, 1000, 128, 131, 257, 140, 200]);
        let filling = self.primed(&[1, 7, 40, 100, 126, 127, 122, 64]);
        for b in 1..=MAX_BATCH {
            for total in b..=b * DEPTH {
                for equal in [true, false] {
                    let depths = split_rows(total, b, DEPTH, equal);
                    let rows: Vec<usize> = (0..b).map(|i| 1 + (total + i) % ROWS).collect();
                    for rings in [&full, &filling] {
                        self.draft(&rings[..b], &depths, &rows, PICKS[(total + b) % 5]);
                    }
                }
            }
        }
    }
}

/// Fails if a call of `sweep` selected a pipeline that the load step had not built, naming both. The sweep's inputs are
/// not the load's: other contexts, row splits, sampling forms and histories.
///
/// `native`: whether wide verifies may take the tensor unit, as once every rank qualified.
fn builds_nothing(
    starts: impl FnOnce(&Model) -> Vec<Cache>,
    native: bool,
    sweep: impl FnOnce(&mut Sweep),
) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let mut d = listed::listed(&m);
    if native {
        let one = Identity::new(0, 1);
        assert!(m.qualify_tensor_unit(Some(&mut d), &one).unwrap());
    }
    let mut s = Sweep::new(&m, &d, starts(&m));
    // one rank: the test model holds the whole head
    let load = || served::build(&m, Some(&d), Identity::new(0, 1), &server_picks);
    println!("{:?}", s.rec.load(load).unwrap());
    sweep(&mut s);
    s.rec.finish();
}

/// No decode call builds a pipeline after the load: a row count of each kind (3 and 17 verify rows, 3 and 9 draft
/// rows), plain and speculative, greedy and sampled; a sampled request alone, on a filling and a full window, whose blocks
/// come from the shortlist or not; and whole cycles of a group, whose sampled requests go from blocks 4 deep, of which
/// those without biases are listed, to 3 deep beside a greedy one. The heads of 17 and 9 rows run on the tensor unit.
#[test]
fn calls_build_nothing_after_the_load() {
    // 159 tokens (a full window), 1,099 (top-k selection) and 15 (a filling window)
    builds_nothing(
        |m| recorded_starts(m, &[1, 2, 0]),
        true,
        |s| {
            HEAD_CALLS.set(0);
            let mut lanes = s.lanes(&[0, 1, 2]);
            s.plain("short", &mut lanes[..1], Pick::Greedy);
            s.plain("short", &mut lanes, Pick::Mixed);
            s.verify("short", &mut lanes, &[6, 6, 5], Pick::Mixed);
            let rings = s.primed(&[130, 133]);
            s.draft(&rings, &[5, 4], &[5, 3], Pick::Mixed);
            let filling = s.primed(&[37]);
            s.draft(&filling, &[3], &[2], Pick::Greedy);
            // from the shortlist with either head, and as every other request alone
            s.alone(2, TOP_P, &[], Rows::List);
            s.alone(0, TOP_P, &[], Rows::Vocabulary);
            s.alone(0, HOT, &[], Rows::List);
            // two dispatches each: the verify's, the prepared draft's and the one after the read
            assert_eq!(HEAD_CALLS.get(), 6);
            s.cycles(3, DEPTH, Pick::Mixed, 2);
        },
    );
}

/// The same for the index chain of a verify of several streams with top-k selection: few and many rows in the weights'
/// reads, streams that complete a compressed row and streams that do not, and next buffers that miss rows, as each
/// stream moves on by another count; and beside a stream without top-k selection, whose rows join theirs part by part.
#[test]
fn batched_source_layers_build_nothing() {
    // 1,099 and 1,101 tokens, and 159, too few for top-k selection
    builds_nothing(
        |m| recorded_starts(m, &[2, 5, 1]),
        true,
        |s| {
            let mut lanes = s.lanes(&[0, 1, 0]);
            for rows in [&[1, 1][..], &[2, 1], &[1, 1, 1], &[4, 3], &[6, 1, 5]] {
                s.verify("long", &mut lanes[..rows.len()], rows, Pick::Sampled);
            }
            let mut lanes = s.lanes(&[0, 2]);
            for rows in [[1, 1], [3, 2]] {
                s.verify("mixed", &mut lanes, &rows, Pick::Sampled);
            }
        },
    );
}

#[test]
#[ignore = "check-long: plain steps and one-stream verifies of every form after the load"]
fn plain_and_single_calls_build_nothing() {
    builds_nothing(every_start, true, |s| {
        s.plain_calls();
        s.single_verify_calls();
    });
}

#[test]
#[ignore = "check-long: batched verifies of every row count, long contexts, no tensor unit, after the load"]
fn batched_verifies_build_nothing() {
    builds_nothing(every_start, false, |s| s.batched_verify_calls(0..2));
}

#[test]
#[ignore = "check-long: batched verifies of every row count, short and mixed contexts, after the load"]
fn mixed_batched_verifies_build_nothing() {
    builds_nothing(every_start, true, |s| {
        s.batched_verify_calls(2..MIXES.len())
    });
}

#[test]
#[ignore = "check-long: draft passes of every ring, depth and row count, and whole cycles, after the load"]
fn drafts_and_cycles_build_nothing() {
    builds_nothing(every_start, true, |s| {
        s.draft_calls();
        for pick in PICKS {
            for b in 1..=MAX_BATCH {
                for depth in 1..=DEPTH {
                    s.cycles(b, depth, pick, 3);
                }
            }
        }
        // 15 and 40 tokens, 127, where the window fills up on the way, and 159
        for start in [0, 3, 7, 1] {
            for (params, biases) in [(TOP_P, &[][..]), (TOP_1, &[]), (HOT, &[]), (TOP_P, &BIASES)] {
                for rows in [Rows::List, Rows::Vocabulary] {
                    s.alone(start, params, biases, rows);
                }
            }
        }
    });
}
