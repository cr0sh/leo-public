//! The order, the choice of the head's rows, and the exactness of the tokens emitted from listed blocks, enumerated. The
//! kernels' own tests are in `kernels::draft_list`, the real cycle's in `dspark::tests::listed`.

use std::collections::{BTreeMap, HashSet};

use super::*;
use crate::kernels::attn::tests::Rng;
use crate::kernels::draft_list::tests::Case;

impl Shortlist {
    /// u32 [SIZE]: the id at each position of the joined logits.
    pub(crate) fn positions(&self) -> Array {
        self.ids.clone()
    }
}

/// The tokens the list lacks, by id.
pub(crate) fn outside() -> Vec<u32> {
    let inside = listed(order().take(SIZE).map(|e| e.0));
    (0..VOCAB as u32).filter(|&t| !inside[t as usize]).collect()
}

/// What the kernels of a block on `rows` see, as the kernels' tests state it, and the ids of its positions u32 [N].
pub(crate) fn case(l: &Shortlist, rows: Rows, (e, m): (&Array, &Array)) -> (Case, Array) {
    let all = Array::from_slice(&(0..VOCAB as u32).collect::<Vec<_>>(), &[VOCAB as i32]);
    let (ids, bias) = match rows {
        Rows::List => (l.ids.clone(), &l.bias_listed),
        Rows::Vocabulary => (all, &l.bias),
    };
    let case = Case {
        ids: ids.to_vec().unwrap(),
        bias: bias.to_vec().unwrap(),
        successors: l.successors.to_vec().unwrap(),
        markov: (e.clone(), m.clone()),
    };
    (case, ids)
}

/// The order holds what its README says: 49,152 listed tokens and 3,475 more, each once, the 60 control tokens first with
/// no weight, then by falling weight, ties by id except the two pairs that tie only as f32; the weights are shares of 1.
#[test]
fn the_order_is_the_documented_one() {
    let all: Vec<(u32, f32)> = order().collect();
    assert_eq!((ORDER.len() % 8, all.len()), (0, SIZE + 3475));
    let ids: HashSet<u32> = all.iter().map(|e| e.0).collect();
    assert!(ids.len() == all.len() && ids.iter().all(|&t| (t as usize) < VOCAB));
    let (control, text) = all.split_at(60);
    assert!(control.iter().all(|e| e.1 == 0.0) && control.is_sorted_by_key(|e| e.0));
    assert!(text.iter().all(|e| e.1 > 0.0));
    let list = &text[..SIZE - 60];
    assert!(list.is_sorted_by(|a, b| a.1 >= b.1));
    let by_id = |w: &&[(u32, f32)]| w[0].1 == w[1].1 && w[0].0 > w[1].0;
    let swapped: Vec<[u32; 2]> = list
        .windows(2)
        .filter(by_id)
        .map(|w| [w[0].0, w[1].0])
        .collect();
    assert_eq!(swapped, [[7342, 3816], [31444, 21668]]);
    let sum: f64 = text.iter().map(|e| f64::from(e.1)).sum();
    assert!((sum - 1.0).abs() < 1e-6, "{sum}");
    assert_eq!(
        hex::encode(Sha256::digest(ORDER)),
        "894ed0a90738f5b097119c28cf969a0d5178563ff3b86cf1b49943f68f93ae38"
    );
}

/// The temperatures the list takes: up to the one it was measured at.
#[test]
fn the_list_takes_temperatures_to_one() {
    assert!(Shortlist::takes(0.3) && Shortlist::takes(1.0));
    assert!(!Shortlist::takes(1.0f32.next_up()) && !Shortlist::takes(2.0));
}

/// A list without tables, for the host's part.
fn listed(tokens: impl Iterator<Item = u32>) -> Vec<bool> {
    let mut v = vec![false; VOCAB];
    tokens.for_each(|t| v[t as usize] = true);
    v
}

/// The rows follow a direct count over random histories as they grow: the last 64 tokens, or all there are, with fewer
/// than three outside the list. A miss is forgotten once 64 tokens came after it.
#[test]
fn rows_follow_the_last_tokens() {
    let l = listed(order().take(SIZE).map(|e| e.0));
    let (inside, outside): (Vec<u32>, Vec<u32>) = (0..VOCAB as u32).partition(|&t| l[t as usize]);
    let mut rng = Rng(0x5307_0001);
    let mut seen = [0; 2];
    for chance in [5, 20, 40, 300] {
        let (mut history, mut missed) = (vec![], vec![]);
        for _ in 0..400 {
            let miss = rng.below(chance) == 0;
            let from = if miss { &outside } else { &inside };
            history.push(from[rng.below(from.len() as u64) as usize]);
            missed.push(miss);
            let last = missed.len().saturating_sub(64);
            let want = match missed[last..].iter().filter(|m| **m).count() {
                0..3 => Rows::List,
                _ => Rows::Vocabulary,
            };
            assert_eq!(rows(&l, &history), want, "{} tokens", history.len());
            seen[usize::from(want == Rows::List)] += 1;
        }
    }
    assert!(seen.iter().all(|&n| n > 100), "{seen:?}");
    let (a, b) = (inside[0], outside[0]);
    assert_eq!(rows(&l, &[]), Rows::List);
    assert_eq!(rows(&l, &[b, b]), Rows::List);
    assert_eq!(rows(&l, &[b, b, b]), Rows::Vocabulary);
    let after = |n: usize| [vec![b; 3], vec![a; n]].concat();
    assert_eq!(rows(&l, &after(61)), Rows::Vocabulary);
    assert_eq!(rows(&l, &after(62)), Rows::List);
    // no token of the vocabulary: not on the list either
    assert_eq!(rows(&l, &[u32::MAX; 3]), Rows::Vocabulary);
}

/// The mean bias is the weighted mean of the biases behind every token.
#[test]
fn mean_bias_is_the_weighted_mean() {
    let mut rng = Rng(0x5307_0002);
    let (n, w) = (40, 8);
    let [e, m] = [(); 2].map(|()| rng.uniforms(n * w, 1.0));
    let weights: Vec<(u32, f32)> = (0..n as u32)
        .step_by(3)
        .map(|t| (t, 0.1 + t as f32))
        .collect();
    let all: f64 = weights.iter().map(|x| f64::from(x.1)).sum();
    for (v, got) in mean_bias(&e, &m, w, &weights).into_iter().enumerate() {
        let of = |t: usize| -> f64 {
            let pairs = e[t * w..(t + 1) * w].iter().zip(&m[v * w..(v + 1) * w]);
            pairs.map(|(&a, &b)| f64::from(a) * f64::from(b)).sum()
        };
        let sum: f64 = weights
            .iter()
            .map(|x| f64::from(x.1) * of(x.0 as usize))
            .sum();
        assert!((f64::from(got) - sum / all).abs() < 1e-6);
    }
}

// ------------------------------------------------------------------------------------------------------- exactness

/// The tokens of the enumeration, the rows of its blocks, and the token that ends a request.
const V: usize = 4;
const DEPTH: usize = 3;
const STOP: u32 = 3;

type Dist = [f64; V];
/// A law of texts: each with its probability.
type Law = BTreeMap<Vec<u32>, f64>;

/// Weights that depend on every token before them.
fn weights(salt: u64, before: &[u32]) -> Dist {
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
    std::array::from_fn(|i| 0.05 + (next(i as u64) >> 40) as f64 / 2f64.powi(24))
}

fn normal(w: Dist) -> Dist {
    let sum: f64 = w.iter().sum();
    w.map(|x| x / sum)
}

/// The target.
fn p(before: &[u32]) -> Dist {
    normal(weights(1, before))
}

/// A top_p cut of the weights: a token stays while the weight before it, by (weight descending, id), is below the share.
fn cut(w: Dist, top_p: f64) -> Dist {
    let limit = top_p * w.iter().sum::<f64>();
    normal(std::array::from_fn(|i| {
        let ahead: f64 = (0..V)
            .filter(|&k| w[k] > w[i] || (w[k] == w[i] && k < i))
            .map(|k| w[k])
            .sum();
        if w[i] > 0.0 && (top_p >= 1.0 || ahead < limit) {
            w[i]
        } else {
            0.0
        }
    }))
}

/// How a test block is drawn and settled; the variants but the first two must fail.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Variant {
    /// The head scores tokens 0 and 1 only; the entries are the better one and the token before's successor, if scored.
    List,
    /// The same entries from all tokens.
    Vocabulary,
    /// Control: row j's list changes with draft j, so the q that is settled is not the one it was drawn from.
    Peeking,
    /// Control: the residual is q - p instead of p - q.
    Residual,
}

/// q of row j of a block behind `text`, given the drafts before the row: weights on its entries, cut.
fn q(text: &[u32], before: &[u32], variant: Variant, top_p: f64) -> Dist {
    let now = [text, before].concat();
    let w = weights(2, &now);
    let scored = |t: usize| variant == Variant::Vocabulary || t < 2;
    let best = (0..V)
        .filter(|&t| scored(t))
        .max_by(|&a, &b| w[a].total_cmp(&w[b]))
        .unwrap();
    // the successor of the token before; it may be the pick, or a token the head did not score
    let successor = now.last().map_or(0, |&t| (t as usize * 3 + 1) % V);
    let entry = |t: usize| t == best || (t == successor && scored(t));
    cut(
        std::array::from_fn(|t| if entry(t) { w[t] } else { 0.0 }),
        top_p,
    )
}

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
        for (t, p) in p(&text).into_iter().enumerate() {
            open.push(([&text[..], &[t as u32]].concat(), mass * p));
        }
    }
    out
}

/// The law of the same texts from verify cycles of listed blocks: the drafts x from q, a width k chosen as the survival
/// rule does (row j from the drafts before it), accept x_j with min(1, p_j / q_j), then the residual (p_j - q_j)+ over all
/// tokens or the bonus draw. Also the mass of the residual draws of a token q lacks, and of the bonus draws by width.
fn speculated(max: usize, variant: Variant, top_p: f64) -> (Law, f64, [f64; DEPTH]) {
    let (mut out, mut outside, mut bonus) = (Law::new(), 0.0, [0.0; DEPTH]);
    let mut open = vec![Law::new(); max + 1];
    open[0].insert(vec![], 1.0);
    for len in 0..=max {
        for (text, mass) in std::mem::take(&mut open[len]) {
            if ended(&text, max) {
                *out.entry(text).or_default() += mass;
                continue;
            }
            // the emitted tokens up to a stop or the limit
            let mut emit = |tokens: &[u32], mass: f64| {
                let stop = tokens.iter().position(|&t| t == STOP);
                let n = stop.map_or(tokens.len(), |i| i + 1).min(max - len);
                let next = [&text[..], &tokens[..n]].concat();
                *open[next.len()].entry(next).or_default() += mass;
            };
            // blocks: the drafts, their distributions and the mass, row by row
            let mut blocks = vec![(vec![], vec![], mass)];
            for _ in 0..DEPTH {
                blocks = blocks
                    .into_iter()
                    .flat_map(|(x, qs, mass): (Vec<u32>, Vec<Dist>, f64)| {
                        let q = q(&text, &x, variant, top_p);
                        (0..V)
                            .filter(|&t| q[t] > 0.0)
                            .map(|t| {
                                let row = match variant == Variant::Peeking && t == 0 && q[t] < 1.0
                                {
                                    // the list forgets the token after it was drawn
                                    true => normal(std::array::from_fn(|i| {
                                        if i == t { q[i] * 0.5 } else { q[i] }
                                    })),
                                    false => q,
                                };
                                let x = [&x[..], &[t as u32]].concat();
                                (x, [&qs[..], &[row]].concat(), mass * q[t])
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect();
            }
            for (x, qs, mut left) in blocks {
                let sure = |j: usize| weights(3, &[&text[..], &x[..j]].concat())[0] > 0.45;
                let k = 1 + (1..DEPTH).take_while(|&j| sure(j)).count();
                for j in 0..k {
                    let (p, q, t) = (p(&[&text[..], &x[..j]].concat()), qs[j], x[j] as usize);
                    let accept = (p[t] / q[t]).min(1.0);
                    let rest: Dist = std::array::from_fn(|i| match variant {
                        Variant::Residual => (q[i] - p[i]).max(0.0),
                        _ => (p[i] - q[i]).max(0.0),
                    });
                    let sum: f64 = rest.iter().sum();
                    if accept < 1.0 && sum > 0.0 {
                        for (i, r) in rest.iter().enumerate() {
                            let mass = left * (1.0 - accept) * r / sum;
                            outside += if q[i] == 0.0 { mass } else { 0.0 };
                            emit(&[&x[..j], &[i as u32]].concat(), mass);
                        }
                    }
                    left *= accept;
                }
                bonus[k - 1] += left;
                for (i, p) in p(&[&text[..], &x[..k]].concat()).into_iter().enumerate() {
                    emit(&[&x[..k], &[i as u32]].concat(), left * p);
                }
            }
        }
    }
    (out, outside, bonus)
}

/// Every whole text of up to 5 tokens has plain sampling's probability from listed blocks: with either head, a nucleus cut
/// inside the entries, just below 1 and none, at every width, with residual draws of tokens the list lacks. A list that
/// changes with the draft and a residual of the wrong sign must fail.
#[test]
fn distribution() {
    let max = 5;
    let want = plain(max);
    assert!((want.values().sum::<f64>() - 1.0).abs() < 1e-12);
    let distance = |got: &Law| -> f64 {
        let texts: HashSet<_> = got.keys().chain(want.keys()).collect();
        let of = |l: &Law, t: &Vec<u32>| l.get(t).copied().unwrap_or(0.0);
        texts
            .iter()
            .map(|t| (of(got, t) - of(&want, t)).abs())
            .sum::<f64>()
            / 2.0
    };
    for variant in [Variant::List, Variant::Vocabulary] {
        for top_p in [0.6, 1.0 - 1e-9, 1.0] {
            let (got, outside, bonus) = speculated(max, variant, top_p);
            let off = distance(&got);
            assert!(off < 1e-12, "{variant:?}, top_p {top_p}: {off:e}");
            assert!(outside > 0.05, "{variant:?}: {outside} outside the list");
            assert!(bonus.iter().all(|&b| b > 0.001), "{variant:?}: {bonus:?}");
        }
    }
    for control in [Variant::Peeking, Variant::Residual] {
        let off = distance(&speculated(max, control, 1.0).0);
        assert!(off > 1e-3, "{control:?}: {off:e}");
    }
}
