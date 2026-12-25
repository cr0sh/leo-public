//! The list kernels against the rule they state, computed again in f64 on the kernels' own inputs, on a small vocabulary;
//! rows by id and the successors against the kernels and sorts they stand for.

use std::collections::HashMap;

use super::*;
use crate::kernels::attn::tests::{Rng, bf16_array};
use crate::kernels::draft_stage::tests::kernels;
use crate::kernels::dspark_draft::tests::{compare, rand_bf16, rand_f32};
use crate::kernels::sampler;

/// The test vocabulary, its list, and the Markov rank.
const V: usize = 4096;
const N: usize = 3072;
const W: i32 = 256;
const R: usize = 4;

pub(crate) fn floats(a: &Array) -> Vec<f32> {
    eval(&[a]).unwrap();
    a.to_vec().unwrap()
}

pub(crate) fn ids(a: &Array) -> Vec<u32> {
    eval(&[a]).unwrap();
    a.to_vec().unwrap()
}

fn u32s(v: &[u32]) -> Array {
    Array::from_slice(v, &[v.len() as i32])
}

/// Uniform in [0, scale).
fn positive(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    rng.uniforms(n, 0.5)
        .iter()
        .map(|x| (x + 0.5) * scale)
        .collect()
}

/// A list as the kernels see it, with its host copies.
pub(crate) struct Case {
    /// The id at each position.
    pub ids: Vec<u32>,
    /// The mean bias by position.
    pub bias: Vec<f32>,
    /// By token, 64 each.
    pub successors: Vec<u32>,
    /// The Markov embedding and head bf16 [V, W].
    pub markov: (Array, Array),
}

/// What the comparisons met.
#[derive(Debug, Default)]
pub(crate) struct Met {
    pub rows: usize,
    /// Successors outside the list, and among the picks.
    pub missing: usize,
    pub picked: usize,
    /// Neighbours in the nucleus' order with equal logits.
    pub ties: usize,
    /// Rows whose nucleus lacks an entry.
    pub cut: usize,
    /// Rows drawn at a uniform of 1.
    pub last: usize,
}

/// The picks by the rule: 16 of each chunk of positions, 256 of those, by (score descending, position).
fn picks(z: &[f32], bias: &[f32]) -> Vec<usize> {
    let s: Vec<f32> = z.iter().zip(bias).map(|(a, b)| a + b).collect();
    let first = |v: &mut Vec<usize>, n: usize| {
        v.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
        v.truncate(n);
    };
    let mut chunks = vec![vec![]; CHUNKS as usize];
    (0..z.len()).for_each(|p| chunks[p / 32 % CHUNKS as usize].push(p));
    chunks.iter_mut().for_each(|c| first(c, 16));
    let mut all = chunks.concat();
    first(&mut all, PICKS as usize);
    all
}

impl Case {
    /// Runs the block of the logits z f32 [4, N] behind `anchor` and compares every output with the rule. Returns the
    /// drafts and q.
    pub(crate) fn check(
        &self,
        what: &str,
        z: &[f32],
        anchor: u32,
        u: &[f32],
        (temperature, top_p): (f32, f32),
        met: &mut Met,
    ) -> (Array, Array) {
        let (k, stage) = (ListKernels::new().unwrap(), kernels().stage);
        let (n, v) = (self.ids.len(), self.markov.1.shape()[0] as usize);
        let listed = n < v;
        let at: HashMap<u32, usize> = self.ids.iter().enumerate().map(|(p, &t)| (t, p)).collect();
        let mut place = vec![u32::MAX; v];
        at.iter().for_each(|(&t, &p)| place[t as usize] = p as u32);
        let gathered = Array::from_slice(z, &[R as i32, n as i32]);
        let (list, bias) = (u32s(&self.ids), Array::from_slice(&self.bias, &[n as i32]));
        let picked = k
            .pick(
                &gathered,
                Positions {
                    ids: listed.then_some(&list),
                    bias: &bias,
                },
            )
            .unwrap();
        let (e, m) = (&self.markov.0, &self.markov.1);
        let d = k
            .draw(
                &gathered,
                &picked,
                listed,
                Tables {
                    successors: &Array::from_slice(
                        &self.successors,
                        &[v as i32, SUCCESSORS as i32],
                    ),
                    place: &u32s(&place),
                    markov: (e, m),
                },
                &u32s(&[anchor]),
                u,
                (temperature, top_p),
            )
            .unwrap();
        eval(&[&d.tokens, &d.top, &d.q]).unwrap();
        let (x, lp, q) = (ids(&d.tokens), floats(&d.top), floats(&d.q));
        let (places, pid, pz) = (ids(&picked.place), ids(&picked.id), floats(&picked.z));
        let mut t = anchor;
        for j in 0..R {
            let what = format!("{what}, row {j}");
            let (z, q) = (&z[j * n..(j + 1) * n], &q[j * v..(j + 1) * v]);
            if z.iter().any(|v| !v.is_finite()) {
                assert!(x[j] == 0 && lp[j].is_nan(), "{what}: a bad row");
                assert!(q.iter().all(|v| v.is_nan()), "{what}: q of a bad row");
                t = 0;
                continue;
            }
            let mut entries = picks(z, &self.bias);
            for (i, &p) in entries.iter().enumerate() {
                let c = j * PICKS as usize + i;
                assert_eq!(
                    (places[c], pid[c], pz[c].to_bits()),
                    (p as u32, self.ids[p], z[p].to_bits()),
                    "{what}: pick {i}"
                );
            }
            for s in &self.successors[t as usize * SUCCESSORS..][..SUCCESSORS] {
                match at.get(s) {
                    None => met.missing += 1,
                    Some(p) if entries.contains(p) => met.picked += 1,
                    Some(&p) => entries.push(p),
                }
            }
            // the bias of the sampling loop's own kernel, on the whole vocabulary
            let none = ops::zeros(&[1, v as i32], Dtype::F32).unwrap();
            let bias = floats(&stage.markov(&none, &u32s(&[t]), e, m).unwrap());
            let logit: Vec<f32> = entries
                .iter()
                .map(|&p| z[p] + bias[self.ids[p] as usize])
                .collect();
            let top = logit.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weight = |t: f64| -> Vec<f64> {
                let of = |&l: &f32| (f64::from(l - top) / t).exp();
                logit.iter().map(of).collect()
            };
            let want = -weight(1.0).iter().sum::<f64>().ln();
            assert!(
                (f64::from(lp[j]) - want).abs() < 2e-5,
                "{what}: top {} {want}",
                lp[j]
            );
            let e = weight(f64::from(temperature));
            let limit = f64::from(top_p) * e.iter().sum::<f64>();
            let mut order: Vec<usize> = (0..e.len()).collect();
            order.sort_by(|&a, &b| {
                let by = logit[b].total_cmp(&logit[a]);
                by.then(entries[a].cmp(&entries[b]))
            });
            let tied = |w: &&[usize]| logit[w[0]] == logit[w[1]];
            met.ties += order.windows(2).filter(tied).count();
            let own: Vec<f64> = entries
                .iter()
                .map(|&p| f64::from(q[self.ids[p] as usize]))
                .collect();
            let mut mass = 0.0;
            for &i in &order {
                // the kernel's f32 sums may decide an entry whose mass before it is within rounding of the limit
                let sure = top_p >= 1.0 || (mass - limit).abs() >= 1e-5 * limit;
                assert!(
                    !sure || (own[i] > 0.0) == (top_p >= 1.0 || mass < limit),
                    "{what}: entry {i} behind {mass} of {limit}"
                );
                mass += e[i];
            }
            let kept = own.iter().filter(|q| **q > 0.0).count();
            met.cut += usize::from(kept < own.len());
            let total: f64 = e.iter().zip(&own).filter(|k| *k.1 > 0.0).map(|k| k.0).sum();
            for (i, &g) in own.iter().enumerate().filter(|q| *q.1 > 0.0) {
                let want = e[i] / total;
                assert!(
                    (g - want).abs() <= 3e-5 * want,
                    "{what}: q of entry {i}: {g} {want}"
                );
            }
            assert_eq!(
                q.iter().filter(|v| **v != 0.0).count(),
                own.iter().filter(|v| **v > 0.0).count(),
                "{what}: q off the entries"
            );
            // the draw, on the q that was written
            let r = f64::from(u[j]) * own.iter().sum::<f64>();
            let mut run = 0.0;
            let hit = own
                .iter()
                .position(|q| {
                    run += q;
                    run > r
                })
                .unwrap_or_else(|| own.iter().rposition(|q| *q > 0.0).unwrap());
            if u[j] >= 1.0 {
                // no entry's sum passes it: exactly the last one with a chance
                let last = own.iter().rposition(|q| *q > 0.0).unwrap();
                assert_eq!(x[j], self.ids[entries[last]], "{what}: the last entry");
                met.last += 1;
            }
            let edge = (run - r).min(r - (run - own[hit]));
            assert!(
                q[x[j] as usize] > 0.0 && (x[j] == self.ids[entries[hit]] || edge < 1e-6),
                "{what}: drew {}, {edge:.1e} from an edge",
                x[j]
            );
            t = x[j];
            met.rows += 1;
        }
        (d.tokens, d.q)
    }
}

/// A list of N of the V tokens in a mixed order, or all in theirs, with a random Markov head.
fn case(rng: &mut Rng, n: usize) -> Case {
    let markov = [(); 2].map(|()| rand_bf16(rng, &[V as i32, W], 1.0));
    eval(&[&markov[0], &markov[1]]).unwrap();
    let [e, m] = markov;
    let mut ids: Vec<u32> = (0..V as u32).collect();
    if n < V {
        (1..V)
            .rev()
            .for_each(|i| ids.swap(i, rng.below(i as u64 + 1) as usize));
        ids.truncate(n);
    }
    Case {
        bias: rng.uniforms(n, 2.0),
        ids,
        successors: successors(&kernels(), &e, &m).unwrap(),
        markov: (e, m),
    }
}

/// Every output of the block follows the rule, on the list and on the whole vocabulary, on random logits of several
/// spreads at four samplings.
#[test]
fn a_block_follows_the_rule() {
    let _g = leo_mlx::test::gpu_lock();
    let mut rng = Rng(0x1157_0001);
    let mut met = Met::default();
    for n in [N, V] {
        let c = case(&mut rng, n);
        for (i, spread) in [2.0, 12.0, 40.0].into_iter().enumerate() {
            let z = positive(&mut rng, R * n, spread);
            for sampling in [(1.0, 0.95), (0.7, 0.8), (1.0, 0.9999), (1.0, 1.0)] {
                let u = positive(&mut rng, R, 1.0);
                let what = format!("{n} tokens, spread {spread}, {sampling:?}");
                c.check(&what, &z, 11 + i as u32, &u, sampling, &mut met);
            }
        }
    }
    assert!(met.missing > 0 && met.picked > 0 && met.cut > 24, "{met:?}");
}

/// A uniform of 1, above every one that a request draws (at most 1 - 2^-24), passes no running sum: the draw is then the
/// last entry with a chance, whether a nucleus cuts entries behind it or not. And where scores and logits are equal in the
/// picks and in the nucleus, the rule holds.
#[test]
fn a_block_follows_the_rule_at_its_edges() {
    let _g = leo_mlx::test::gpu_lock();
    let mut rng = Rng(0x1157_0003);
    let mut met = Met::default();
    for n in [N, V] {
        let c = case(&mut rng, n);
        for sampling in [(1.0, 0.95), (0.7, 0.8), (1.0, 1.0)] {
            let z = positive(&mut rng, R * n, 12.0);
            let what = format!("{n} tokens, u 1, {sampling:?}");
            c.check(&what, &z, 11, &[1.0; R], sampling, &mut met);
        }
    }
    assert!(met.last == 24 && met.cut > 8, "{met:?}");

    let mut met = Met::default();
    for n in [N, V] {
        let mut c = case(&mut rng, n);
        c.bias = vec![0.0; n];
        c.markov.0 = ops::zeros(&[V as i32, W], Dtype::BF16).unwrap();
        for steps in [6.0, 24.0] {
            let z: Vec<f32> = positive(&mut rng, R * n, steps)
                .iter()
                .map(|x| x.floor() / 2.0)
                .collect();
            let u = positive(&mut rng, R, 1.0);
            let what = format!("{n} tokens, {steps} levels");
            c.check(&what, &z, 5, &u, (1.0, 0.95), &mut met);
        }
    }
    assert!(met.ties > 1000, "{met:?}");
}

/// A row with a value that is not finite, at every place: the accept rule refuses its draft and takes the target's token,
/// and the rows before it stay valid.
#[test]
fn a_bad_row_is_refused() {
    let _g = leo_mlx::test::gpu_lock();
    let mut rng = Rng(0x1157_0002);
    let c = case(&mut rng, N);
    for i in 0..2 * R {
        let j = i % R;
        let mut z = positive(&mut rng, R * N, 20.0);
        z[j * N + rng.below(N as u64) as usize] =
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][i % 3];
        let u = positive(&mut rng, R, 1.0);
        let (x, q) = c.check("bad", &z, 7, &u, (1.0, 0.95), &mut Met::default());
        // the target wants exactly what was drafted, so only the bad row can refuse
        let own = floats(&q);
        let mut target = vec![0f32; (R + 1) * V];
        for k in 0..R {
            match k == j {
                true => target[k * V + 11] = 1.0,
                false => target[k * V..(k + 1) * V].copy_from_slice(&own[k * V..(k + 1) * V]),
            }
        }
        target[R * V + 11] = 1.0;
        let drafts = sampler::Drafts {
            q,
            tokens: x,
            accept: Array::from_slice(&[0.5f32; R], &[R as i32]),
        };
        let a = sampler::accept_rows(
            &Array::from_slice(&target, &[R as i32 + 1, V as i32]),
            &Array::from_slice(&[1i32; R + 1], &[R as i32 + 1]),
            Some(&drafts),
            &Array::from_slice(&[0.5f32], &[1]),
            &[R as i32],
        )
        .unwrap();
        eval(&[&a.accepted, &a.anchors]).unwrap();
        assert_eq!(a.accepted.to_vec::<i32>().unwrap(), [j as i32], "row {j}");
        assert_eq!(ids(&a.anchors), [11], "row {j}");
    }
}

/// Rows by id have the bits of the head kernel on those rows, for one row of input and for four.
#[test]
fn head_rows_by_id() {
    let _g = leo_mlx::test::gpu_lock();
    let mut rng = Rng(0x1157_0003);
    let (k, stage) = (ListKernels::new().unwrap(), kernels());
    let w = rand_bf16(&mut rng, &[2048, 5120], 1.0);
    let at: Vec<u32> = (0..1000).map(|i| (i * 1237 + 5) % 2048).collect();
    let part = ops::contiguous(&ops::take(&w, &u32s(&at), 0).unwrap()).unwrap();
    for rows in [1, 4] {
        let x = rand_f32(&mut rng, &[1, rows, 5120], 1.0);
        let got = k.head(&x, &w, &u32s(&at)).unwrap();
        let want = stage.head(&x, &part).unwrap();
        eval(&[&got, &want]).unwrap();
        assert_eq!(compare(&got, &want).differing, 0, "{rows} rows");
    }
}

/// The successors are the sorted scores of the sampling loop's Markov kernel: of random tokens, of a token whose scores are
/// all equal, and where a few tokens or many share the 64th score.
#[test]
fn successors_are_the_largest_scores() {
    let _g = leo_mlx::test::gpu_lock();
    let mut rng = Rng(0x1157_0004);
    let k = kernels();
    let (v, w) = (V, W as usize);
    let mut e = rng.uniforms(v * w, 1.0);
    let mut m = rng.uniforms(v * w, 1.0);
    e[3 * w..4 * w].fill(0.0);
    // 40 copies each of 20 rows, 300 of one that token 9 ranks first
    for i in 0..800 {
        let from = i % 20;
        m.copy_within(from * w..(from + 1) * w, (1000 + i) * w);
    }
    let first: Vec<f32> = e[9 * w..10 * w].iter().map(|x| x * 4.0).collect();
    (2000..2300).for_each(|i| m[i * w..(i + 1) * w].copy_from_slice(&first));
    let [e, m] = [e, m].map(|x| bf16_array(&x, &[v as i32, W]));
    let table = successors(&k, &e, &m).unwrap();
    assert_eq!(table.len(), v * SUCCESSORS);
    let none = ops::zeros(&[1, v as i32], Dtype::F32).unwrap();
    for t in (0..12).chain((12..v as u32).step_by(197)) {
        let scores = floats(&k.stage.markov(&none, &u32s(&[t]), &e, &m).unwrap());
        let got = &table[t as usize * SUCCESSORS..][..SUCCESSORS];
        assert_eq!(got, largest_of(&scores), "successors of {t}");
    }
    assert_eq!(table[3 * 64..4 * 64], (0..64).collect::<Vec<u32>>());
    assert_eq!(table[9 * 64..10 * 64], (2000..2064).collect::<Vec<u32>>());
}
