//! The rule against the replay it was chosen with, and the exactness of the tokens it emits, enumerated.

use std::collections::BTreeMap;

use serde::Deserialize;

use super::*;
use crate::dspark::{Limits, clamp};
use crate::kernels::draft_stage::tests::kernels;

/// The width of a block with survivals `s`: the leading run.
fn leading(s: &[f64], tau: &[f64]) -> usize {
    1 + s[1..].iter().zip(tau).take_while(|(s, t)| s >= t).count()
}

/// The least survival of the later rows of a block that a call of 2, 3, .. 8 streams drafts: 0.1 + 0.08 B, at most 0.6.
const GROUPS: [f64; 7] = [0.26, 0.34, 0.42, 0.50, 0.58, 0.60, 0.60];

/// The thresholds of a block that a call of `streams` streams drafts.
fn thresholds(streams: usize) -> Vec<f64> {
    match streams {
        1 => ALONE.map(f64::from).to_vec(),
        n => vec![GROUPS[n - 2]; 2],
    }
}

/// The survivals of a block's rows, in f64.
fn survivals(lp: &[f32], head: &[f32]) -> Vec<f64> {
    let c = ESTIMATE.map(f64::from);
    let mut s = 1.0;
    let rows = lp.iter().zip(head).enumerate().map(|(j, (&lp, &h))| {
        let lp = f64::from(lp).min(-1e-6);
        let f = (lp - (-lp.exp_m1()).ln()).clamp(-4.0, 12.0);
        let row = [0.0, c[3], c[4], c[4]][j];
        let h = f64::from(h).clamp(-8.0, 12.0);
        let z = c[0] + c[1] * f + c[2] * f.max(0.0) + row + c[5] * h;
        s /= 1.0 + (-z).exp();
        s
    });
    rows.collect()
}

/// The width of a block with these rows that a call of `streams` streams drafted, in f64.
pub(crate) fn expected_width(lp: &[f32], head: &[f32], streams: usize) -> usize {
    leading(&survivals(lp, head), &thresholds(streams))
}

/// Control: every row that passes counts, also behind one that failed.
fn summed(s: &[f64], tau: &[f64]) -> usize {
    1 + s[1..].iter().zip(tau).filter(|(s, t)| s >= t).count()
}

/// Control: row j is decided by row j + 1's survival, which depends on draft j (the last row by its own).
fn peeking(s: &[f64], tau: &[f64]) -> usize {
    let next = s[2..].iter().chain(s.last());
    1 + next.zip(tau).take_while(|(s, t)| s >= t).count()
}

/// Control: as many rows as the block is expected to have accepted, which every draft but the last moves.
fn balanced(s: &[f64], _: &[f64]) -> usize {
    (s.iter().sum::<f64>().round() as usize).clamp(1, s.len())
}

/// One stream drafts 4 deep with a threshold per row; from two on every block is 3 deep with one threshold, which grows
/// with the streams up to 0.6.
#[test]
fn rules() {
    let f32s = |n| -> Vec<f32> { thresholds(n).iter().map(|&t| t as f32).collect() };
    assert_eq!(Rule::of(1), Rule::Alone);
    assert_eq!(
        (Rule::Alone.depth(), Rule::Alone.thresholds()),
        (4, f32s(1))
    );
    for n in 2..=8 {
        let rule = Rule::of(n);
        assert_eq!(rule, Rule::Group(n));
        assert_eq!((rule.depth(), rule.thresholds()), (3, f32s(n)), "{n}");
    }
}

/// Drafted blocks of recorded requests with the survival and width of the replay that chose the rule.
#[derive(Deserialize)]
struct Fixture {
    depth: usize,
    coefficients: Coefficients,
    thresholds: Vec<f64>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Coefficients {
    constant: f64,
    f: f64,
    f_positive: f64,
    row_2: f64,
    row_3_and_later: f64,
    head: f64,
}

#[derive(Deserialize)]
struct Case {
    lp: Vec<f32>,
    head: Vec<f32>,
    survival: Vec<f64>,
    width: usize,
}

fn fixture() -> Fixture {
    let p = leo_paths::source_root().join("crates/leo-model/tests/fixtures/speculation_width.json");
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

/// The kernel's survivals and widths of the first `thresholds.len() + 1` rows of every case.
fn kernel(cases: &[Case], thresholds: &[f32]) -> Vec<(Vec<f32>, i32)> {
    let k = kernels().stage;
    let n = thresholds.len() + 1;
    let rows = |v: &[f32]| Array::from_slice(&v[..n], &[n as i32]);
    let got: Vec<(Array, Array)> = cases
        .iter()
        .map(|c| width(&k, &rows(&c.lp), &rows(&c.head), thresholds).unwrap())
        .collect();
    leo_mlx::eval(&got.iter().flat_map(|(s, w)| [s, w]).collect::<Vec<_>>()).unwrap();
    got.iter()
        .map(|(s, w)| (s.to_vec().unwrap(), w.to_vec::<i32>().unwrap()[0]))
        .collect()
}

/// The kernel gives the replay's width in every case of `speculation_width.json` (blocks of depth 4 of a recording of
/// 2026-12-24, on the text and behind a miss: every width, survivals next to each threshold, clipped inputs; computed
/// in f64 by the replay), and its survival within 1e-5. The controls must differ there.
#[test]
fn widths_are_the_replays() {
    let _gpu = leo_mlx::test::gpu_lock();
    let x = fixture();
    let c = &x.coefficients;
    let c = [
        c.constant,
        c.f,
        c.f_positive,
        c.row_2,
        c.row_3_and_later,
        c.head,
    ];
    assert_eq!(c.map(|v| v as f32), ESTIMATE);
    let tau: Vec<f32> = x.thresholds.iter().map(|&t| t as f32).collect();
    assert_eq!((x.depth, &tau[..]), (DEPTH, &ALONE[..]));

    let got = kernel(&x.cases, &ALONE);
    let (mut seen, mut differ) = ([0; DEPTH], [0; 2]);
    for (i, (c, (s, w))) in x.cases.iter().zip(&got).enumerate() {
        for (s, want) in s.iter().zip(&c.survival) {
            assert!((f64::from(*s) - want).abs() < 1e-5, "case {i}: {s} {want}");
        }
        assert_eq!(*w, c.width as i32, "case {i}");
        assert_eq!(leading(&c.survival, &x.thresholds), c.width, "case {i}");
        assert_eq!(expected_width(&c.lp, &c.head, 1), c.width, "case {i}");
        seen[c.width - 1] += 1;
        for (n, control) in differ.iter_mut().zip([summed, peeking]) {
            *n += usize::from(control(&c.survival, &x.thresholds) != c.width);
        }
    }
    assert!(seen.iter().all(|&n| n > 0), "widths {seen:?}");
    assert_eq!(differ, [61, 156]);

    // a row that is not finite ends the run; row 1 is verified all the same
    let k = kernels().stage;
    let rows = |v: &[f32]| Array::from_slice(v, &[DEPTH as i32]);
    let sure = [-1e-7f32; DEPTH];
    for (at, want) in [(0, 1), (2, 2), (9, 4)] {
        let mut lp = sure;
        if let Some(v) = lp.get_mut(at) {
            *v = f32::NAN;
        }
        let (_, w) = width(&k, &rows(&lp), &rows(&[9.0; DEPTH]), &ALONE).unwrap();
        assert_eq!(w.to_vec::<i32>().unwrap(), [want], "NaN at {at}");
    }
}

/// The first three rows of the same cases under the rule of every group: the kernel gives the width that the replay's own
/// survivals give, with every width in many cases. Groups of another threshold differ somewhere.
#[test]
fn group_widths_are_the_rules() {
    let _gpu = leo_mlx::test::gpu_lock();
    let cases = fixture().cases;
    let mut different = std::collections::BTreeSet::new();
    for n in 2..=8 {
        let (mut widths, mut seen) = (vec![], [0; GROUP_DEPTH]);
        let got = kernel(&cases, &Rule::of(n).thresholds());
        for (i, (c, (s, w))) in cases.iter().zip(&got).enumerate() {
            assert_eq!(s.len(), GROUP_DEPTH);
            for (s, want) in s.iter().zip(&c.survival) {
                assert!((f64::from(*s) - want).abs() < 1e-5, "case {i}: {s} {want}");
            }
            let want = leading(&c.survival[..GROUP_DEPTH], &thresholds(n));
            assert_eq!(*w, want as i32, "{n} streams, case {i}");
            let (lp, head) = (&c.lp[..GROUP_DEPTH], &c.head[..GROUP_DEPTH]);
            assert_eq!(expected_width(lp, head, n), want, "{n} streams, case {i}");
            seen[want - 1] += 1;
            widths.push(want);
        }
        assert!(seen.iter().all(|&n| n >= 20), "{n} streams: {seen:?}");
        different.insert(widths);
    }
    // 7 and 8 streams have the same threshold
    assert_eq!(different.len(), 6);
}

/// The tokens of the enumeration.
const V: usize = 3;
/// The token that ends a request.
const STOP: u32 = 2;

/// A distribution that depends on every token before it.
fn law(salt: u64, before: &[u32]) -> [f64; V] {
    let mut h = salt;
    let mut next = |x: u64| {
        h = (h ^ x)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        h ^= h >> 29;
        h
    };
    before.iter().for_each(|&t| {
        next(u64::from(t) + 1);
    });
    let w: [f64; V] = std::array::from_fn(|i| 0.05 + (next(i as u64) >> 40) as f64 / 2f64.powi(24));
    let sum: f64 = w.iter().sum();
    w.map(|x| x / sum)
}

/// A law of texts: each with its probability.
type Law = BTreeMap<Vec<u32>, f64>;

fn ended(text: &[u32], max: usize) -> bool {
    text.len() == max || text.last() == Some(&STOP)
}

/// The law of the texts of at most `max` tokens that sampling token by token gives.
fn plain(max: usize) -> Law {
    let (mut out, mut open) = (Law::new(), vec![(vec![], 1.0)]);
    while let Some((text, mass)) = open.pop() {
        if ended(&text, max) {
            out.insert(text, mass);
            continue;
        }
        for (t, p) in law(1, &text).into_iter().enumerate() {
            open.push(([&text[..], &[t as u32]].concat(), mass * p));
        }
    }
    out
}

/// The law of the same texts from verify cycles. The block behind a text is as deep as a call of `streams(text)` streams
/// drafts it and verified at `width` (of the block's survivals and its thresholds): accept x_j with min(1, p_j / q_j),
/// then the residual or the bonus draw, and the cycle's own [`clamp`]. Also the mass of the cycles by width.
fn speculated(
    max: usize,
    streams: impl Fn(&[u32]) -> usize,
    width: impl Fn(&[f64], &[f64]) -> usize,
) -> (Law, [f64; DEPTH]) {
    let (mut out, mut widths) = (Law::new(), [0.0; DEPTH]);
    // the texts by length: a cycle emits at least one token
    let mut open = vec![Law::new(); max + 1];
    open[0].insert(vec![], 1.0);
    for len in 0..=max {
        for (text, mass) in std::mem::take(&mut open[len]) {
            if ended(&text, max) {
                *out.entry(text).or_default() += mass;
                continue;
            }
            let lim = Limits {
                max_emit: max - len,
                stop: &|t| t == STOP,
            };
            let mut emit = |targets: &[u32], mass: f64| {
                let (m, _) = clamp(targets, targets.len() - 1, &lim);
                let next = [&text[..], &targets[..=m]].concat();
                *open[next.len()].entry(next).or_default() += mass;
            };
            let tau = thresholds(streams(&text));
            let depth = tau.len() + 1;
            for block in 0..V.pow(depth as u32) {
                let x = (0..depth).map(|j| (block / V.pow(j as u32) % V) as u32);
                let x: Vec<u32> = x.collect();
                let at = |salt, j: usize| law(salt, &[&text[..], &x[..j]].concat());
                // the block's chance, and the survivals, each a function of the drafts before its row
                let (mut drawn, mut s) = (mass, vec![1.0; depth]);
                for j in 0..depth {
                    drawn *= at(2, j)[x[j] as usize];
                    let pi = ([0.3, 0.2, 0.2, 0.4][j] + 1.5 * at(3, j)[0]).min(0.99);
                    s[j] = if j == 0 { pi } else { s[j - 1] * pi };
                }
                let k = width(&s, &tau);
                widths[k - 1] += drawn;
                let mut open = drawn; // every draft before row j accepted
                for j in 0..k {
                    let (p, q, t) = (at(1, j), at(2, j), x[j] as usize);
                    let accept = (p[t] / q[t]).min(1.0);
                    let excess: [f64; V] = std::array::from_fn(|i| (p[i] - q[i]).max(0.0));
                    let sum: f64 = excess.iter().sum();
                    if accept < 1.0 {
                        for (i, e) in excess.iter().enumerate() {
                            let mass = open * (1.0 - accept) * e / sum;
                            emit(&[&x[..j], &[i as u32]].concat(), mass);
                        }
                    }
                    open *= accept;
                }
                for (i, p) in at(1, k).into_iter().enumerate() {
                    emit(&[&x[..k], &[i as u32]].concat(), open * p);
                }
            }
        }
    }
    (out, widths)
}

/// Every text of up to 6 tokens has plain sampling's probability when the width is the leading run of a block's
/// thresholds: all widths, residual and bonus draws, stops and the token limit inside a block. So it is for blocks that
/// calls of 1, 2, 5 or 8 streams draft, and for a request whose calls have 1, 2, 5 and 8 in turn. The controls, whose
/// widths depend on drafts that they must not see, must be off.
///
/// [`summed`] is a control for one stream only: a survival is never above the one before it, so with the one threshold of
/// a group no row passes behind one that failed, and the passing rows are the leading run.
#[test]
fn distribution() {
    type Width = fn(&[f64], &[f64]) -> usize;
    let max = 6;
    let want = plain(max);
    assert!((want.values().sum::<f64>() - 1.0).abs() < 1e-12);
    let group: &[(&str, Width)] = &[("peeking", peeking), ("balanced", balanced)];
    let alone: &[(&str, Width)] = &[
        ("summed", summed),
        ("peeking", peeking),
        ("balanced", balanced),
    ];
    for (calls, controls) in [
        (&[1][..], alone),
        (&[2], group),
        (&[5], group),
        (&[8], group),
        (&[1, 2, 5, 8], group),
    ] {
        let distance = |width: Width| {
            let streams = |text: &[u32]| calls[text.len() % calls.len()];
            let (got, widths) = speculated(max, streams, width);
            assert_eq!(got.len(), want.len());
            let off = got.iter().map(|(t, p)| (p - want[t]).abs()).sum::<f64>() / 2.0;
            (off, widths)
        };
        let (off, widths) = distance(leading);
        eprintln!("calls of {calls:?}: widths {widths:.3?}, total variation {off:.1e}");
        let depth = Rule::of(calls[0]).depth();
        assert!(widths[..depth].iter().all(|&w| w > 0.01), "{widths:?}");
        assert!(off < 1e-12, "calls of {calls:?}: total variation {off:e}");
        for (what, control) in controls {
            let (off, _) = distance(*control);
            eprintln!("calls of {calls:?}, {what}: total variation {off:.1e}");
            assert!(off > 1e-3, "calls of {calls:?}, {what}: {off:e}");
        }
    }
}
