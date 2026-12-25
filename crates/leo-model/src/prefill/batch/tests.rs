//! The batched prefill on the reduced model (`plain()`, rank 1 of 2, `Identity` sums), one Mac:
//!
//! - [`one_part_equals_prefill`]: one part is [`Model::prefill`] / [`Model::prefill_taps`] byte for byte.
//! - [`parts_match_solo`]: 2 to 4 parts, each against its solo prefill: byte-equal where the total row count keeps its
//!   routed-expert path (asserted), else within rounding (reported); never any captured block.
//! - [`part_moe_across_paths`]: a part's MoE rows when the joint rows take another routed-expert path: within rounding
//!   per layer (the same bits on the same path).
//! - [`part_bits_independent_of_companions`]: a part's bits do not depend on the other parts' contents; reruns are
//!   bit-identical.
//! - [`collective_order_from_shapes`]: the collectives' order is the same for any contents and either rank, one joint
//!   sum per layer.
//! - [`refusals`]: no part, an empty part, more than one chunk of rows.

use std::sync::Mutex;

use leo_mlx::Array;
use leo_tp::{Collective, Identity, WindowCtx};

use super::*;
use crate::compare::Thresholds;
use crate::dspark::verify::tests::raw;
use crate::kernels::attn::tests::{floats, rel_l2};
use crate::kernels::ffn::tests::{Rng, bf16};
use crate::prefill::MoePath;
use crate::test_models::plain;

const EXACT: Thresholds = Thresholds {
    min_bytes_equal: 1.0,
    max_rel_l2: 0.0,
};

fn comm() -> Identity {
    Identity::new(1, 2)
}

/// Deterministic pseudo-random token ids below `vocab`.
fn tokens(n: usize, seed: u64, vocab: usize) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 33) % vocab as u64) as u32
        })
        .collect()
}

/// A cache after a prefill of `n` random tokens (fresh for 0).
fn cache_at(m: &Model, n: usize, seed: u64) -> Cache {
    let mut c = m.new_cache();
    if n > 0 {
        m.prefill(&tokens(n, seed, m.cfg.vocab()), &mut c, &comm())
            .unwrap();
    }
    c
}

/// The routed-expert path of `rows` rows.
fn path(rows: usize) -> MoePath {
    MoePath::of(rows as i32)
}

/// A part: its tokens on a copy of `start`.
struct Part {
    tokens: Vec<u32>,
    cache: Cache,
    taps: bool,
}

impl Part {
    fn new(m: &Model, start: &Cache, n: usize, seed: u64, taps: bool) -> Self {
        Self {
            tokens: tokens(n, seed, m.cfg.vocab()),
            cache: start.clone(),
            taps,
        }
    }

    fn part(&mut self) -> PrefillPart<'_> {
        PrefillPart {
            tokens: &self.tokens,
            cache: &mut self.cache,
            taps: self.taps,
        }
    }

    /// Its solo prefill from `start`: the cache and the taps.
    fn solo(&self, m: &Model, start: &Cache) -> (Cache, Vec<(i64, Array)>) {
        let mut c = start.clone();
        let taps = if self.taps {
            m.prefill_taps(&self.tokens, &mut c, &comm()).unwrap()
        } else {
            m.prefill(&self.tokens, &mut c, &comm()).unwrap();
            Vec::new()
        };
        (c, taps)
    }
}

/// The batched prefill of `parts`: per part its taps; no part captures a block.
fn run_parts(m: &Model, parts: &mut [Part], c: &dyn Collective) -> Vec<Vec<(i64, Array)>> {
    let mut ps: Vec<PrefillPart> = parts.iter_mut().map(Part::part).collect();
    let out = m.prefill_batch(&mut ps, c).unwrap();
    assert_eq!(out.len(), parts.len());
    out.into_iter()
        .zip(parts.iter())
        .map(|(p, part)| {
            assert!(p.blocks.is_empty(), "a batched prefill captured a block");
            assert_eq!(p.taps.len(), usize::from(part.taps), "tapped chunks");
            p.taps
        })
        .collect()
}

/// How a part compares with its solo prefill.
#[derive(Debug, PartialEq)]
enum Match {
    Bits,
    Rounding,
}

/// Part `p` (run from `start`, its taps `got`) against its solo prefill: the same bits, or (else) the same shapes,
/// layer 0 byte for byte (written before any MoE) and finite elsewhere. With `exact`, the bits are asserted.
fn against_solo(
    m: &Model,
    what: &str,
    p: &Part,
    start: &Cache,
    got: &[(i64, Array)],
    exact: bool,
) -> Match {
    let (solo, taps) = p.solo(m, start);
    assert_eq!(got.len(), taps.len(), "{what}: tapped chunks");
    let same_taps = got
        .iter()
        .zip(&taps)
        .all(|((sa, a), (sb, b))| sa == sb && raw(a) == raw(b));
    if p.cache.digest() == solo.digest() && same_taps {
        return Match::Bits;
    }
    let report = p.cache.compare(&solo);
    assert!(
        !exact,
        "{what}: not the solo prefill's bits (taps equal: {same_taps})\n{report}"
    );
    for s in &report.slots {
        let at = format!("{what}: layer {} slot {}", s.layer, s.slot);
        assert!(s.shape_equal, "{at}: {s:?}");
        assert!(s.rel_l2.is_finite(), "{at}: {s:?}");
        if s.layer == 0 {
            assert!(s.passes(EXACT), "{at}: {s:?}");
        }
    }
    let worst = report.worst().map(|s| (s.layer, s.slot, s.rel_l2));
    println!("{what}: rounding (worst slot {worst:?})");
    Match::Rounding
}

/// Grouped, unsorted and both tensor-unit plans; taps on/off, fresh and mid-cache. The long test takes
/// the Cartesian product of starts and original widths.
#[test]
fn one_part_equals_prefill() {
    one_part(&[
        (0, 1, 10, true),
        (1, 5, 11, false),
        (0, 11, 12, false),
        (1, 40, 13, true),
        (0, 300, 15, true),
    ]);
}

/// One part: the cache and the taps of [`Model::prefill_taps`] (taps on) or [`Model::prefill`] (taps off) byte for
/// byte, fresh and mid-cache, on every routed-expert path.
#[test]
#[ignore = "check-long: one-part prefill at every width and start"]
fn one_part_equals_prefill_long() {
    let mut cases = Vec::new();
    for si in 0..2 {
        for (i, n) in [1usize, 5, 11, 40, 159, 300].into_iter().enumerate() {
            cases.push((si, n, 10 + i as u64, true));
            if i % 2 == 0 {
                cases.push((si, n, 10 + i as u64, false));
            }
        }
    }
    one_part(&cases);
}

fn one_part(cases: &[(usize, usize, u64, bool)]) {
    let _g = leo_mlx::test::gpu_lock();
    let m = plain();
    let starts = [cache_at(&m, 0, 1), cache_at(&m, 137, 2)];
    for &(si, n, seed, taps) in cases {
        let start = &starts[si];
        let what = format!("start {si} P {n} taps {taps}");
        let mut parts = [Part::new(&m, start, n, seed, taps)];
        let got = run_parts(&m, &mut parts, &comm());
        assert_eq!(
            against_solo(&m, &what, &parts[0], start, &got[0], true),
            Match::Bits
        );
    }
}

/// Keep grouped and tensor-unit batches, ragged taps, same-path bits and path-change
/// rounding on fresh and non-fresh starts. The long test takes every composition.
#[test]
fn parts_match_solo() {
    replay_parts(&[&[3, 5], &[1, 9, 31, 256]]);
}

/// 2 to 4 parts of different lengths on fresh and non-fresh caches (Engram histories), taps on some: each against
/// its solo prefill, the bits asserted where the total row count keeps its routed-expert path, and both kinds seen.
#[test]
#[ignore = "check-long: every ragged prefill composition against solo"]
fn parts_match_solo_long() {
    replay_parts(&[
        &[40, 33],
        &[3, 5],
        &[1, 2, 2],
        &[200, 71, 150],
        &[1, 9, 31, 64],
        &[300, 7],
        &[20, 30],
    ]);
}

fn replay_parts(cases: &[&[usize]]) {
    let _g = leo_mlx::test::gpu_lock();
    let m = plain();
    let starts = [
        cache_at(&m, 0, 1),
        cache_at(&m, 137, 2),
        cache_at(&m, 515, 3),
    ];
    let mut seen = (0, 0);
    for (ci, &sizes) in cases.iter().enumerate() {
        let total: usize = sizes.iter().sum();
        let start = |i: usize| &starts[(ci + i) % 3];
        let mut parts: Vec<Part> = sizes
            .iter()
            .enumerate()
            .map(|(i, &n)| Part::new(&m, start(i), n, 60 + (10 * ci + i) as u64, i % 2 == 0))
            .collect();
        let taps = run_parts(&m, &mut parts, &comm());
        for (i, (p, t)) in parts.iter().zip(&taps).enumerate() {
            let same = path(p.tokens.len()) == path(total);
            let what = format!("parts {sizes:?}: part {i}");
            let res = against_solo(&m, &what, p, start(i), t, same);
            println!("{what}: {res:?}");
            match res {
                Match::Bits => seen.0 += 1,
                Match::Rounding => seen.1 += 1,
            }
        }
    }
    assert!(
        seen.0 > 0 && seen.1 > 0,
        "bits and rounding cases: {seen:?}"
    );
}

/// Every same-path and changed-path pair on one layer; the long test takes all layers.
#[test]
fn part_moe_across_paths() {
    replay_moe(1);
}

/// A part's MoE rows when the joint rows change its routed-expert path (grouped -> unsorted, unsorted -> tensor
/// unit), at every layer's weights on random rows: within rounding of its own MoE;
/// on the same path, the same bits.
#[test]
#[ignore = "check-long: every layer's weights on every joint MoE path"]
fn part_moe_across_paths_long() {
    replay_moe(usize::MAX);
}

fn replay_moe(layers: usize) {
    let _g = leo_mlx::test::gpu_lock();
    let m = plain();
    let dim = m.cfg.dim() as i32;
    let mut rng = Rng::new(3);
    let mut worst: Vec<((usize, usize), f64)> = Vec::new();
    for (p, extra) in [(5usize, 10usize), (20, 30), (159, 32), (40, 17), (300, 32)] {
        let mut w_max: f64 = 0.0;
        for l in 0..m.cfg.n_layers().min(layers) {
            let w = &m.stages.ffn_w[l];
            let x = bf16(&rng.f32s(p * dim as usize, 1.0), &[1, p as i32, dim]);
            let other = bf16(
                &rng.f32s(extra * dim as usize, 1.0),
                &[1, extra as i32, dim],
            );
            let solo = m.prefill.ffn.moe(w, &x).unwrap();
            let joint = m.prefill.ffn.moe_joint(w, &[x, other]).unwrap();
            let got = slice_rows(&joint, 0, p).unwrap();
            if path(p) == path(p + extra) {
                assert_eq!(
                    raw(&got),
                    raw(&solo),
                    "P {p} + {extra} layer {l}: same path"
                );
                continue;
            }
            let e = rel_l2(&floats(&got), &floats(&solo));
            assert!(e <= 2.5e-3, "P {p} + {extra} layer {l}: rel L2 {e:.3e}");
            w_max = w_max.max(e);
        }
        worst.push(((p, extra), w_max));
    }
    println!("a part's MoE rows on another path: worst per-layer rel L2 {worst:?}");
}

/// A part's bits do not depend on the other parts' contents (tokens, caches), only on the pass's shapes; and a rerun
/// is bit-identical.
#[test]
fn part_bits_independent_of_companions() {
    let _g = leo_mlx::test::gpu_lock();
    let m = plain();
    let start = cache_at(&m, 137, 2);
    let other = [cache_at(&m, 0, 1), cache_at(&m, 515, 3)];
    let pass = |seed: u64, companion: usize| {
        let mut parts = [
            Part::new(&m, &start, 45, 1, true),
            Part::new(&m, &other[companion], 20, seed, false),
            Part::new(&m, &other[1 - companion], 9, seed + 1, true),
        ];
        let taps = run_parts(&m, &mut parts, &comm());
        (
            parts[0].cache.digest(),
            raw(&taps[0][0].1),
            parts[1].cache.digest(),
            raw(&taps[2][0].1),
        )
    };
    let a = pass(5, 0);
    assert_eq!(a, pass(5, 0), "rerun");
    let b = pass(6, 1);
    assert_eq!((a.0, &a.1), (b.0, &b.1), "part 0 with other companions");
    assert_ne!(a.2, b.2, "the companions differ");
}

/// A collective that records each call's kind and shape, on `Identity` sums (gathers reported as exchanging, so the
/// split selection's gathers are built too; their values do not matter here).
struct Recorder {
    inner: Identity,
    log: Mutex<Vec<(&'static str, Vec<i32>)>>,
}

impl Recorder {
    fn new(rank: usize) -> Self {
        Self {
            inner: Identity::new(rank, 2),
            log: Mutex::new(Vec::new()),
        }
    }

    fn take(&self) -> Vec<(&'static str, Vec<i32>)> {
        std::mem::take(&mut self.log.lock().unwrap())
    }

    fn note(&self, kind: &'static str, x: &Array) {
        self.log.lock().unwrap().push((kind, x.shape()));
    }
}

impl Collective for Recorder {
    fn rank(&self) -> usize {
        self.inner.rank()
    }
    fn size(&self) -> usize {
        self.inner.size()
    }
    fn sum_partial(&self, x: &Array) -> anyhow::Result<Array> {
        self.note("sum_partial", x);
        self.inner.sum_partial(x)
    }
    fn all_sum(&self, x: &Array) -> anyhow::Result<Array> {
        self.note("all_sum", x);
        self.inner.all_sum(x)
    }
    fn all_gather(&self, x: &Array) -> anyhow::Result<Array> {
        self.note("all_gather", x);
        self.inner.all_gather(x)
    }
    fn window(&self) -> WindowCtx {
        self.inner.window()
    }
    fn check(&self) -> anyhow::Result<()> {
        self.inner.check()
    }
}

/// The collectives of a batched prefill are a function of its shapes: the same sequence for other contents and on
/// either rank, with the split selection's gathers of a 300-row part among them; per layer the parts' attention sums
/// in part order, then exactly one joint `all_sum` of all the rows, nothing after the last.
#[test]
fn collective_order_from_shapes() {
    let _g = leo_mlx::test::gpu_lock();
    let m = plain();
    let start = cache_at(&m, 2100, 4);
    let sizes = [300usize, 17, 6];
    let total = sizes.iter().sum::<usize>() as i32;
    let dim = m.cfg.dim() as i32;
    let record = |rank: usize, seed: u64| {
        let rec = Recorder::new(rank);
        let mut parts: Vec<Part> = sizes
            .iter()
            .map(|&n| Part::new(&m, &start, n, seed + n as u64, true))
            .collect();
        run_parts(&m, &mut parts, &rec);
        rec.take()
    };
    let a = record(1, 1);
    assert_eq!(a, record(1, 2), "other contents");
    assert_eq!(a, record(0, 1), "rank 0");
    assert!(a.iter().any(|c| c.0 == "all_gather"), "split selection");
    assert!(a.iter().all(|c| c.0 != "sum_partial"), "no TpAllSum");
    let joint = ("all_sum", vec![1, total, dim]);
    let positions: Vec<usize> = a
        .iter()
        .enumerate()
        .filter(|(_, c)| **c == joint)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(positions.len(), m.cfg.n_layers(), "one joint sum per layer");
    assert_eq!(positions.last(), Some(&(a.len() - 1)), "nothing after");
    let mut from = 0;
    for &at in &positions {
        let layer = &a[from..at];
        let sums: Vec<i32> = layer
            .iter()
            .filter(|c| c.0 == "all_sum")
            .map(|c| c.1[1])
            .collect();
        assert_eq!(sums, [300, 17, 6], "{layer:?}");
        from = at + 1;
    }
}

/// Refused before any work: no part, an empty part, more than one chunk of rows.
#[test]
fn refusals() {
    let _g = leo_mlx::test::gpu_lock();
    let m = plain();
    let fresh = m.new_cache();
    let err = |parts: &mut [Part]| {
        let mut ps: Vec<PrefillPart> = parts.iter_mut().map(Part::part).collect();
        let e = m.prefill_batch(&mut ps, &comm()).err().expect("refused");
        format!("{e:#}")
    };
    assert!(err(&mut []).contains("without a part"));
    assert!(err(&mut [Part::new(&m, &fresh, 0, 1, false)]).contains("without tokens"));
    let mut big = [
        Part::new(&m, &fresh, 4000, 1, false),
        Part::new(&m, &fresh, 97, 2, false),
    ];
    assert!(err(&mut big).contains("4097 rows"));
    for p in &big {
        assert_eq!(crate::decode::position(&p.cache).unwrap(), 0);
    }
}
