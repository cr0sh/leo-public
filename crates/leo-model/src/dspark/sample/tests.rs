//! Tests of the sampling math (GPU, `gpu_lock`): `probs` against plain sampling's rule in f64, `draw`'s edges,
//! `spec_accept` on hand-built distributions, the joined sampled heads against each stream's own chain, and a
//! large-sample test that the emitted tokens are distributed as plain sampling's.

use std::time::Instant;

use leo_mlx::eval;
use leo_mlx::test::gpu_lock;
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;

use super::*;
use crate::dspark::verify::{SampledHead, SampledVerify, sampled_heads};

fn rng(seed: u64) -> ChaCha20Rng {
    ChaCha20Rng::seed_from_u64(seed)
}

/// A standard normal (Box-Muller).
fn normal(r: &mut ChaCha20Rng) -> f64 {
    let u = |r: &mut ChaCha20Rng| ((r.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let (a, b) = (u(r), u(r));
    (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
}

fn normals(r: &mut ChaCha20Rng, n: usize, sigma: f64) -> Vec<f32> {
    (0..n).map(|_| (sigma * normal(r)) as f32).collect()
}

/// `a[.., lo..hi, ..]` along `axis` (negative counts from the end).
fn range(a: &Array, axis: i32, lo: i32, hi: i32) -> Result<Array> {
    let s = a.shape();
    let ax = if axis < 0 {
        s.len() as i32 + axis
    } else {
        axis
    } as usize;
    let mut start = vec![0; s.len()];
    let mut stop = s.clone();
    start[ax] = lo;
    stop[ax] = hi;
    ops::slice(a, &start, &stop, &vec![1; s.len()])
}

fn f32s(a: &Array) -> Vec<f32> {
    a.to_vec::<f32>().unwrap()
}

fn i32s(a: &Array) -> Vec<i32> {
    a.to_vec::<i32>().unwrap()
}

/// The earlier MLX `probs` (sort-based), the reference of the sampler kernel: e = exp((x − max) / T); with `top_p < 1`
/// the rows are sorted and a sorted entry is kept iff the mass before it is below `top_p · Σe`, ties at the boundary
/// broken by index; then normalized.
pub(crate) fn mlx_probs(logits: &Array, temperature: f32, top_p: f32) -> Result<Array> {
    let max = ops::max(logits, &[-1], true)?;
    let e = ops::exp(&ops::divide(
        &ops::subtract(logits, &max)?,
        &scalar(temperature),
    )?)?;
    let kept = if top_p < 1.0 {
        mlx_nucleus(&e, top_p)?
    } else {
        e
    };
    ops::divide(&kept, &ops::sum(&kept, &[-1], true)?)
}

fn mlx_nucleus(e: &Array, top_p: f32) -> Result<Array> {
    let target = ops::multiply(&ops::sum(e, &[-1], true)?, &scalar(top_p))?;
    let sorted = ops::sort(e, -1)?; // ascending: the larger entries come after
    let before = ops::cumsum(&sorted, -1, true, false)?;
    let keep = ops::less(&before, &target)?;
    let floor = ops::min(
        &ops::where_(&keep, &sorted, &scalar(f32::INFINITY))?,
        &[-1],
        true,
    )?;
    let i32s = |b: &Array| ops::astype(b, Dtype::I32);
    let tied_kept = ops::sum(
        &i32s(&ops::logical_and(&keep, &ops::equal(&sorted, &floor)?)?)?,
        &[-1],
        true,
    )?;
    let tied = ops::equal(e, &floor)?;
    let rank = ops::cumsum(&i32s(&tied)?, -1, false, false)?;
    let keep = ops::logical_or(
        &ops::greater(e, &floor)?,
        &ops::logical_and(&tied, &ops::less(&rank, &tied_kept)?)?,
    )?;
    ops::where_(&keep, e, &scalar(0.0))
}

/// The earlier MLX `draw` (cumsum-based), the reference of the kernel's draw.
pub(crate) fn mlx_draw(w: &Array, u: &Array) -> Result<Array> {
    let s = w.shape();
    let v = s[s.len() - 1];
    let cum = ops::cumsum(w, -1, false, true)?;
    let total = range(&cum, -1, v - 1, v)?;
    let r = ops::multiply(&ops::expand_dims(u, &[-1])?, &total)?;
    let iota = ops::arange(0.0, f64::from(v), 1.0, Dtype::I32)?;
    let positive = ops::greater(w, &scalar(0.0))?;
    let hit = ops::logical_and(&ops::greater(&cum, &r)?, &positive)?;
    let first = ops::min(
        &ops::where_(&hit, &iota, &Array::from_slice(&[v], &[]))?,
        &[-1],
        false,
    )?;
    let last = ops::max(
        &ops::where_(&positive, &iota, &Array::from_slice(&[-1i32], &[]))?,
        &[-1],
        false,
    )?;
    ops::maximum(
        &ops::minimum(&first, &last)?,
        &Array::from_slice(&[0i32], &[]),
    )
}

/// Plain sampling's distribution (`leo_engine::sampling::sample_at`), in f64: e = exp((x − max) / T); with
/// `top_p < 1`, sorted by e descending then index ascending, the smallest prefix whose cumulative mass reaches
/// `top_p · total`; normalized over the kept mass.
pub(crate) struct Reference {
    /// e of each token.
    e: Vec<f64>,
    /// Normalized, zero outside the nucleus.
    pub(crate) p: Vec<f64>,
    /// The mass sorted before each token.
    before: Vec<f64>,
    target: f64,
    total: f64,
}

/// `log Σ exp(logits)` in f64 (plain sampling's logprob normalizer).
pub(crate) fn logsumexp(logits: &[f32]) -> f64 {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    m + logits
        .iter()
        .map(|&x| (x as f64 - m).exp())
        .sum::<f64>()
        .ln()
}

pub(crate) fn reference(logits: &[f32], temperature: f32, top_p: f32) -> Reference {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let t = temperature as f64;
    let e: Vec<f64> = logits.iter().map(|&x| ((x as f64 - m) / t).exp()).collect();
    let total: f64 = e.iter().sum();
    let target = top_p as f64 * total;
    let mut order: Vec<usize> = (0..e.len()).collect();
    order.sort_by(|&a, &b| e[b].total_cmp(&e[a]).then(a.cmp(&b)));
    let (mut before, mut keep) = (vec![0.0; e.len()], vec![true; e.len()]);
    let (mut cum, mut reached) = (0.0, false);
    for &i in &order {
        before[i] = cum;
        keep[i] = top_p >= 1.0 || !reached;
        cum += e[i];
        reached |= cum >= target;
    }
    let mass: f64 = (0..e.len()).filter(|&i| keep[i]).map(|i| e[i]).sum();
    let p = (0..e.len())
        .map(|i| if keep[i] { e[i] / mass } else { 0.0 })
        .collect();
    Reference {
        e,
        p,
        before,
        target,
        total,
    }
}

/// Checks one row of `probs` against the reference; returns the number of tokens whose nucleus membership differs.
/// A token may differ only where its sorted mass before it is within f32 summation rounding (V · 2^-24 · total)
/// of the target; the kept probabilities must match the reference renormalized over the same kept set.
fn check_row(logits: &[f32], got: &[f32], t: f32, top_p: f32, what: &str) -> usize {
    check_reference(&reference(logits, t, top_p), got, top_p, what)
}

fn check_reference(r: &Reference, got: &[f32], top_p: f32, what: &str) -> usize {
    let v = r.e.len();
    let band = v as f64 * f64::from(f32::EPSILON) / 2.0 * r.total;
    let mut flips = 0;
    let kept: Vec<bool> = if top_p < 1.0 {
        (0..v)
            .map(|i| {
                let (g, w) = (got[i] > 0.0, r.p[i] > 0.0);
                if g != w {
                    flips += 1;
                    assert!(
                        (r.before[i] - r.target).abs() <= band,
                        "{what}: token {i} kept {g}, reference {w}, mass before {} vs target {} (band {band})",
                        r.before[i],
                        r.target
                    );
                }
                g
            })
            .collect()
    } else {
        vec![true; v]
    };
    let mass: f64 = (0..v).filter(|&i| kept[i]).map(|i| r.e[i]).sum();
    for i in 0..v {
        let want = if kept[i] { r.e[i] / mass } else { 0.0 };
        let g = got[i] as f64;
        assert!(
            (g - want).abs() <= 1e-6 + 1e-4 * want,
            "{what}: token {i}: {g} vs {want}"
        );
    }
    flips
}

/// `probs` is plain's rule: V = 1000 (batched rows) and one full-vocabulary row, temperatures 0.25, 1, 3 and
/// top_p 1, 0.95 (thinking mode at T 1), 0.5, 1e-6.
#[test]
fn probs_matches_plain_rule() {
    let _g = gpu_lock();
    let mut r = rng(11);
    let small: Vec<Vec<f32>> = (0..4).map(|_| normals(&mut r, 1000, 2.5)).collect();
    let full = normals(&mut r, 129_280, 2.5);
    let small_arr = Array::from_slice(&small.concat(), &[4, 1000]);
    let full_arr = Array::from_slice(&full, &[1, 129_280]);
    for t in [0.25f32, 1.0, 3.0] {
        for top_p in [1.0f32, 0.95, 0.5, 1e-6] {
            let got = f32s(&probs(&small_arr, t, top_p).unwrap());
            let mut flips = 0;
            for (i, row) in small.iter().enumerate() {
                let what = format!("T {t} top_p {top_p} row {i}");
                flips += check_row(row, &got[i * 1000..(i + 1) * 1000], t, top_p, &what);
            }
            let got = f32s(&probs(&full_arr, t, top_p).unwrap());
            let what = format!("T {t} top_p {top_p} full row");
            let full_flips = check_row(&full, &got, t, top_p, &what);
            let kept = got.iter().filter(|&&x| x > 0.0).count();
            println!(
                "T {t} top_p {top_p}: boundary flips {flips} (V 1000 × 4), {full_flips} (V 129280, {kept} kept)"
            );
        }
    }
}

/// Ties at the nucleus boundary keep the lowest indices (plain's sort), whatever the GPU sort's tie order.
#[test]
fn probs_breaks_ties_by_index() {
    let _g = gpu_lock();
    let p = |l: &[f32], top_p| {
        f32s(&probs(&Array::from_slice(l, &[l.len() as i32]), 1.0, top_p).unwrap())
    };
    assert_eq!(
        p(&[0.0, 3.0, 1.0, 3.0, -2.0], 1e-6),
        [0.0, 1.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        p(&[0.0, 3.0, 1.0, 3.0, -2.0], 0.5),
        [0.0, 0.5, 0.0, 0.5, 0.0]
    );
    assert_eq!(
        p(&[2.0; 8], 0.5),
        [0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0]
    );
    // A tie straddling the boundary below a larger token: e = [1, e^-1 ×6, ...]; with top_p 0.5 the mass is
    // 1 + 6/e ≈ 3.21, target ≈ 1.60: the larger token and the first two tied ones (by index) are kept.
    let mut l = vec![-30.0f32; 12];
    l[7] = 1.0;
    for i in [0, 2, 4, 8, 10, 11] {
        l[i] = 0.0;
    }
    let got = p(&l, 0.5);
    let kept: Vec<usize> = (0..12).filter(|&i| got[i] > 0.0).collect();
    assert_eq!(kept, [0, 2, 7]);
    // A whole vocabulary of ties: exactly the first half.
    let v = 129_280;
    let got = p(&vec![0.0; v], 0.5);
    let want = 1.0 / (v / 2) as f32;
    assert!(got[..v / 2].iter().all(|&x| x == want));
    assert!(got[v / 2..].iter().all(|&x| x == 0.0));
    // Bad parameters are errors.
    let l = Array::from_slice(&[0.0f32, 1.0], &[2]);
    assert!(probs(&l, 0.0, 1.0).is_err());
    assert!(probs(&l, f32::NAN, 1.0).is_err());
    assert!(probs(&l, 1.0, 0.0).is_err());
    assert!(probs(&l, 1.0, 1.5).is_err());
    assert!(probs(&Array::from_slice(&[0i32, 1], &[2]), 1.0, 1.0).is_err());
}

/// The kernel's rows against the earlier MLX `probs` on the same row: tokens kept by one and not the other only where
/// the mass sorted before them is within f32 summation rounding of the target (as [`check_row`]); on the tokens both
/// keep, p_kernel / p_mlx is one constant (the ratio of the two normalizers) up to 4 ulp, i.e. the same e bit for
/// bit up to the final division's rounding. Returns the number of membership flips.
fn compare_with_mlx(r: &Reference, got: &[f32], want: &[f32], what: &str) -> usize {
    let band = r.e.len() as f64 * f64::from(f32::EPSILON) / 2.0 * r.total;
    let mut flips = 0;
    let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
    for i in 0..r.e.len() {
        let (g, w) = (got[i] > 0.0, want[i] > 0.0);
        if g != w {
            flips += 1;
            assert!(
                (r.before[i] - r.target).abs() <= band,
                "{what}: token {i} kept {g}, MLX {w}, mass before {} vs target {} (band {band})",
                r.before[i],
                r.target
            );
        } else if g {
            let ratio = f64::from(got[i]) / f64::from(want[i]);
            lo = lo.min(ratio);
            hi = hi.max(ratio);
        }
    }
    if hi > 0.0 {
        assert!(
            hi / lo - 1.0 <= 4.0 * f64::from(f32::EPSILON),
            "{what}: p ratios to MLX spread over [{lo}, {hi}]"
        );
        if flips == 0 {
            assert!((lo - 1.0).abs() <= 1e-5, "{what}: normalizer ratio {lo}");
        }
    }
    flips
}

/// Equal logits are kept as a prefix by index (ties broken by index).
fn assert_ties_by_index(logits: &[f32], got: &[f32], what: &str) {
    let mut seen_dropped = std::collections::HashMap::new();
    for (i, (&x, &p)) in logits.iter().zip(got).enumerate() {
        let dropped = seen_dropped.entry(x.to_bits()).or_insert(false);
        if p > 0.0 {
            assert!(
                !*dropped,
                "{what}: token {i} kept after a dropped tie of logit {x}"
            );
        } else {
            *dropped = true;
        }
    }
}

/// The sampler kernel against the earlier MLX rule: T 0.25, 0.6, 1, 3 × top_p 1, 0.95, 0.5, 1e-6 on full-vocabulary
/// rows with nuclei of about 1 … 60 000 tokens and N(0, 2.5) rows, and on V = 1, 8, 1000.
#[test]
fn kernel_matches_mlx_reference() {
    let _g = gpu_lock();
    let mut r = rng(31);
    let v = 129_280;
    let mut cases: Vec<(String, Vec<f32>, usize)> = vec![];
    for n in [1, 30, 300, 3000, 60_000] {
        cases.push((format!("nucleus {n}"), nucleus_rows(&mut r, 1, v, n), v));
    }
    cases.push(("N(0, 2.5)".into(), normals(&mut r, 2 * v, 2.5), v));
    for small in [1, 8, 1000] {
        cases.push((format!("V {small}"), normals(&mut r, 4 * small, 2.5), small));
    }
    for (name, logits, vv) in &cases {
        let rows = logits.len() / vv;
        let x = Array::from_slice(logits, &[rows as i32, *vv as i32]);
        for t in [0.25f32, 0.6, 1.0, 3.0] {
            for top_p in [1.0f32, 0.95, 0.5, 1e-6] {
                let got = f32s(&probs(&x, t, top_p).unwrap());
                let want = f32s(&mlx_probs(&x, t, top_p).unwrap());
                let mut flips = 0;
                for row in 0..rows {
                    let s = row * vv..(row + 1) * vv;
                    let what = format!("{name} row {row} T {t} top_p {top_p}");
                    // Sort and accumulate the f64 reference once for both comparisons.
                    let r = reference(&logits[s.clone()], t, top_p);
                    flips += compare_with_mlx(&r, &got[s.clone()], &want[s.clone()], &what);
                    check_reference(&r, &got[s], top_p, &what);
                }
                if flips > 0 {
                    println!("{name} T {t} top_p {top_p}: {flips} boundary flips against MLX");
                }
            }
        }
    }
}

/// Ties and degenerate rows through the selection: more than CAP (2048) ties at the cutoff, ties straddling a
/// level-0 threshold (e ≈ 2^-3), a flat row (one level-0 band, refined), an all-equal row, e underflowing to 0
/// (T 1e-3), and top_p 1e-6 with a tied maximum.
#[test]
fn selection_ties_and_degenerate_rows() {
    let _g = gpu_lock();
    let v = 129_280usize;
    let mut r = rng(41);
    let run = |l: &[f32], t: f32, top_p: f32| {
        f32s(&probs(&Array::from_slice(l, &[1, l.len() as i32]), t, top_p).unwrap())
    };
    // integer logits 0..=4: tens of thousands of ties at every value
    let quantized: Vec<f32> = (0..v).map(|_| (r.next_u64() % 5) as f32).collect();
    // three logits around ln(2^-3) below a single maximum: e straddles the 2^-3 threshold
    let l3 = -3.0 * std::f32::consts::LN_2;
    let mut straddle: Vec<f32> = (0..v)
        .map(|_| {
            [
                l3,
                f32::from_bits(l3.to_bits() + 1),
                f32::from_bits(l3.to_bits() - 1),
            ][(r.next_u64() % 3) as usize]
        })
        .collect();
    straddle[77] = 0.0;
    let flat = normals(&mut r, v, 1e-3);
    for (name, l) in [
        ("quantized", &quantized),
        ("straddle", &straddle),
        ("flat", &flat),
    ] {
        for top_p in [0.95f32, 0.5, 0.2, 1e-6] {
            let what = format!("{name} top_p {top_p}");
            let got = run(l, 1.0, top_p);
            let flips = check_row(l, &got, 1.0, top_p, &what);
            assert_ties_by_index(l, &got, &what);
            let kept = got.iter().filter(|&&p| p > 0.0).count();
            println!("{what}: {kept} kept, {flips} boundary flips");
        }
    }
    // all equal: the first n by index
    for top_p in [0.3f32, 0.5, 1e-6] {
        let got = run(&vec![1.5; v], 2.0, top_p);
        let n = got.iter().filter(|&&p| p > 0.0).count();
        assert!(got[..n].iter().all(|&p| p > 0.0) && got[n..].iter().all(|&p| p == 0.0));
        let want = ((top_p as f64 * v as f64).ceil() as usize).max(1);
        assert!(
            n.abs_diff(want) <= 1,
            "all equal top_p {top_p}: {n} kept, about {want} expected"
        );
    }
    // underflow: most e are 0, never drawn
    let l = normals(&mut r, v, 1.0);
    for top_p in [1.0f32, 0.95] {
        let x = Array::from_slice(&l, &[1, v as i32]);
        let got = f32s(&probs(&x, 1e-3, top_p).unwrap());
        check_row(&l, &got, 1e-3, top_p, &format!("T 1e-3 top_p {top_p}"));
        let us: Vec<f32> = (0..64).map(|i| i as f32 / 64.0).collect();
        let xb = ops::broadcast_to(&x, &[64, v as i32]).unwrap();
        let (t, _) = pick(&xb, 1e-3, top_p, &Array::from_slice(&us, &[64])).unwrap();
        for t in i32s(&t) {
            assert!(
                got[t as usize] > 0.0,
                "T 1e-3 top_p {top_p}: drew {t} with p 0"
            );
        }
    }
    // top_p 1e-6: the argmax, the first index of a tied maximum
    let mut l = normals(&mut r, v, 1.0);
    l[5] = 9.0;
    l[9] = 9.0;
    let got = run(&l, 1.0, 1e-6);
    assert_eq!(got[5], 1.0);
    assert_eq!(got.iter().filter(|&&p| p > 0.0).count(), 1);
}

/// `pick` draws its token from the q it returns (`draw(q, u)` bit for bit), `probs` is `pick`'s q, `pick_token` is
/// `pick`'s token; row r of a batch equals the row alone; 50 repeats are bit-identical (the rank bit-identity
/// proxy). Non-finite rows: q NaN, token 0.
#[test]
fn pick_consistency_batch_and_determinism() {
    let _g = gpu_lock();
    let v = 129_280;
    let vi = v as i32;
    let mut r = rng(43);
    let mut rows = nucleus_rows(&mut r, 2, v, 300);
    rows.extend(nucleus_rows(&mut r, 1, v, 30_000));
    rows.extend(normals(&mut r, v, 2.5));
    rows.extend(normals(&mut r, v, 1e-3));
    rows.extend((0..v).map(|_| (r.next_u64() % 5) as f32));
    let x = Array::from_slice(&rows, &[6, vi]);
    let bits = |a: &Array| f32s(a).iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    for (t, top_p) in [(1.0f32, 1.0f32), (1.0, 0.95), (0.6, 0.95), (0.7, 1.0)] {
        let us: Vec<f32> = (0..6).map(|_| uniform(&mut r)).collect();
        let u = Array::from_slice(&us, &[6]);
        let (tok, q) = pick(&x, t, top_p, &u).unwrap();
        let (tok_b, q_b) = (i32s(&tok), bits(&q));
        assert_eq!(
            i32s(&draw(&q, &u).unwrap()),
            tok_b,
            "T {t} top_p {top_p}: draw(q, u)"
        );
        assert_eq!(
            bits(&probs(&x, t, top_p).unwrap()),
            q_b,
            "T {t} top_p {top_p}: probs"
        );
        assert_eq!(
            i32s(&pick_token(&x, t, top_p, &u).unwrap()),
            tok_b,
            "T {t} top_p {top_p}: pick_token"
        );
        for row in 0..6 {
            let (t1, q1) = pick(
                &range(&x, 0, row, row + 1).unwrap(),
                t,
                top_p,
                &Array::from_slice(&us[row as usize..row as usize + 1], &[1]),
            )
            .unwrap();
            assert_eq!(i32s(&t1)[0], tok_b[row as usize], "row {row} alone: token");
            assert_eq!(
                bits(&q1),
                q_b[row as usize * v..(row as usize + 1) * v],
                "row {row} alone: q"
            );
        }
        for rep in 0..50 {
            let (t2, q2) = pick(&x, t, top_p, &u).unwrap();
            assert_eq!(i32s(&t2), tok_b, "repeat {rep}: tokens");
            assert_eq!(bits(&q2), q_b, "repeat {rep}: q");
        }
        // many uniforms on one row: always draw(q, u); the MLX cumsum draw differs only at rounding boundaries
        let n = 257;
        let us: Vec<f32> = (0..n)
            .map(|i| (i as f32 / n as f32).min(1.0 - 2f32.powi(-24)))
            .collect();
        let un = Array::from_slice(&us, &[n as i32]);
        let xb = ops::broadcast_to(&range(&x, 0, 0, 1).unwrap(), &[n as i32, vi]).unwrap();
        let (tn, qn) = pick(&xb, t, top_p, &un).unwrap();
        let tn = i32s(&tn);
        assert_eq!(i32s(&draw(&qn, &un).unwrap()), tn);
        let mlx = i32s(&mlx_draw(&qn, &un).unwrap());
        let q0 = f32s(&range(&qn, 0, 0, 1).unwrap());
        let total: f64 = q0.iter().map(|&p| f64::from(p)).sum();
        for i in 0..n {
            assert!(q0[tn[i] as usize] > 0.0);
            if tn[i] != mlx[i] {
                let cum: f64 = q0[..=tn[i].min(mlx[i]) as usize]
                    .iter()
                    .map(|&p| f64::from(p))
                    .sum();
                assert!(
                    (cum - f64::from(us[i]) * total).abs() < 1e-4,
                    "u {}: {} vs MLX {}",
                    us[i],
                    tn[i],
                    mlx[i]
                );
            }
        }
    }
    // non-finite rows
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let l = Array::from_slice(&[0.0f32, bad, 1.0, 2.0], &[1, 4]);
        let u = Array::from_slice(&[0.7f32], &[1]);
        let (t, q) = pick(&l, 1.0, 0.9, &u).unwrap();
        assert_eq!(i32s(&t), [0]);
        assert!(f32s(&q).iter().all(|p| p.is_nan()));
        assert_eq!(i32s(&pick_token(&l, 1.0, 0.9, &u).unwrap()), [0]);
    }
}

#[test]
fn pick_rows_all_greedy() {
    let _g = gpu_lock();
    let x = Array::from_slice(&[1.0f32, 4.0, 4.0, 3.0, -1.0, 2.0], &[2, 3]);
    let params = [(0.0, 1.0), (0.0, 0.5)];
    assert_eq!(
        i32s(&pick_token_rows(&x, &params, &Array::from_slice(&[0.2f32, 0.8], &[2])).unwrap()),
        [1, 0]
    );
    assert!(pick_token_rows(&x, &params, &Array::from_slice(&[0.2f32], &[1])).is_err());
}
#[test]
fn pick_rows_matches_single() {
    let _g = gpu_lock();
    let mut r = rng(67);
    let v = 1000usize;
    let rows = normals(&mut r, 4 * v, 2.0);
    let x = Array::from_slice(&rows, &[4, v as i32]);
    let params = [(0.6, 1.0), (1.0, 0.95), (2.0, 1.0), (0.0, 0.5)];
    let us = [0.13f32, 0.67, 0.99, 0.5];
    let u = Array::from_slice(&us, &[4]);
    let got = i32s(&pick_token_rows(&x, &params, &u).unwrap());
    let flat: Vec<f32> = params
        .iter()
        .flat_map(|&(t, p)| [if t == 0.0 { 1.0 } else { t }, p])
        .collect();
    let (p, _) = sampler::sample_rows_params(&x, &flat, Some(&u), true).unwrap();
    let bits: Vec<u32> = f32s(&p.unwrap()).iter().map(|x| x.to_bits()).collect();
    for (i, &(t, top_p)) in params.iter().enumerate() {
        let row = Array::from_slice(&rows[i * v..(i + 1) * v], &[1, v as i32]);
        if t == 0.0 {
            assert_eq!(
                got[i],
                i32s(&ops::astype(&ops::argmax(&row, -1, false).unwrap(), Dtype::I32).unwrap())[0]
            );
        } else {
            let (token, prob) = pick(&row, t, top_p, &Array::from_slice(&[us[i]], &[1])).unwrap();
            assert_eq!(got[i], i32s(&token)[0]);
            assert_eq!(
                bits[i * v..(i + 1) * v],
                f32s(&prob).iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
    }
    assert!(pick_token_rows(&x, &params[..3], &u).is_err());
    assert!(pick_token_rows(&x, &[(f32::NAN, 1.0); 4], &u).is_err());
}

#[test]
fn plain_sampled_distribution_rows() {
    let _g = gpu_lock();
    let (v, n, chunk) = (1000usize, 1usize << 16, 1024usize);
    let params = [(1.0f32, 0.95f32), (0.6, 1.0), (2.0, 0.5)];
    let mut r = rng(71);
    let rows: Vec<Vec<f32>> = (0..params.len())
        .map(|i| normals(&mut r, v, 1.5 + i as f64))
        .collect();
    let mut counts = vec![vec![0usize; v]; params.len()];
    for _ in 0..n / chunk {
        let data: Vec<f32> = rows
            .iter()
            .flat_map(|row| (0..chunk).flat_map(|_| row.iter().copied()))
            .collect();
        let ps: Vec<(f32, f32)> = params
            .iter()
            .flat_map(|&p| std::iter::repeat_n(p, chunk))
            .collect();
        let us: Vec<f32> = (0..ps.len()).map(|_| uniform(&mut r)).collect();
        let x = Array::from_slice(&data, &[ps.len() as i32, v as i32]);
        let tok =
            i32s(&pick_token_rows(&x, &ps, &Array::from_slice(&us, &[ps.len() as i32])).unwrap());
        for (i, &k) in tok.iter().enumerate() {
            counts[i / chunk][k as usize] += 1;
        }
    }
    for (row, &(t, top_p)) in params.iter().enumerate() {
        let rf = reference(&rows[row], t, top_p);
        let band = v as f64 * f64::from(f32::EPSILON) / 2.0 * rf.total;
        let (mut chi2, mut bins, mut pool_e, mut pool_c) = (0.0, 0usize, 0.0, 0usize);
        for i in 0..v {
            let e = n as f64 * rf.p[i];
            if rf.p[i] == 0.0 {
                assert!(counts[row][i] == 0 || (rf.before[i] - rf.target).abs() <= band);
            } else if e < 5.0 {
                pool_e += e;
                pool_c += counts[row][i];
            } else {
                chi2 += (counts[row][i] as f64 - e).powi(2) / e;
                bins += 1;
            }
        }
        if pool_e > 0.0 {
            chi2 += (pool_c as f64 - pool_e).powi(2) / pool_e;
            bins += 1;
        }
        let p = chi2_sf(chi2, bins - 1);
        assert!(p >= 1e-3 / 6.0, "row {row}: p {p}");
    }
}

/// `leo_engine::sampling::sample_at`'s distribution (the host rule, [`reference`] in f64): the GPU `pick_token` at
/// 2^16 uniforms per row on 3 fixed rows (V 1000) × {T 1 / top_p 0.95, T 0.6 / top_p 1}: a chi-square test per
/// row and setting (categories with an expected count below 5 pooled), each at α = 1e-3 / 6, and tokens outside the
/// host's nucleus only at a rounding flip of the boundary.
#[test]
fn plain_sampled_distribution() {
    let _g = gpu_lock();
    let (v, n, chunk) = (1000usize, 1usize << 16, 8192usize);
    let mut r = rng(47);
    let alpha = 1e-3 / 6.0;
    for row in 0..3 {
        let l = normals(&mut r, v, 1.5 + row as f64);
        let x = Array::from_slice(&l, &[1, v as i32]);
        for (t, top_p) in [(1.0f32, 0.95f32), (0.6, 1.0)] {
            let rf = reference(&l, t, top_p);
            let band = v as f64 * f64::from(f32::EPSILON) / 2.0 * rf.total;
            let mut counts = vec![0usize; v];
            for _ in 0..n / chunk {
                let us: Vec<f32> = (0..chunk).map(|_| uniform(&mut r)).collect();
                let xb = ops::broadcast_to(&x, &[chunk as i32, v as i32]).unwrap();
                let tok =
                    pick_token(&xb, t, top_p, &Array::from_slice(&us, &[chunk as i32])).unwrap();
                for k in i32s(&tok) {
                    counts[k as usize] += 1;
                }
            }
            let (mut chi2, mut bins, mut pool_e, mut pool_c) = (0.0, 0usize, 0.0, 0usize);
            for i in 0..v {
                let e = n as f64 * rf.p[i];
                if rf.p[i] == 0.0 {
                    assert!(
                        counts[i] == 0 || (rf.before[i] - rf.target).abs() <= band,
                        "row {row} T {t} top_p {top_p}: token {i} outside the nucleus drawn {} times",
                        counts[i]
                    );
                } else if e < 5.0 {
                    pool_e += e;
                    pool_c += counts[i];
                } else {
                    chi2 += (counts[i] as f64 - e).powi(2) / e;
                    bins += 1;
                }
            }
            if pool_e > 0.0 {
                chi2 += (pool_c as f64 - pool_e).powi(2) / pool_e;
                bins += 1;
            }
            let p = chi2_sf(chi2, bins - 1);
            println!(
                "row {row} T {t} top_p {top_p}: χ²_{} = {chi2:.1}, p = {p:.3e}",
                bins - 1
            );
            assert!(
                p >= alpha,
                "row {row} T {t} top_p {top_p}: rejected (p {p:.3e})"
            );
        }
    }
}
/// The host rule `draw` follows: the first positive-weight index whose f32 inclusive cumulative weight exceeds
/// `u · Σw`, else the last positive weight.
fn host_draw(w: &[f32], u: f32) -> i32 {
    let mut cum = vec![0.0f32; w.len()];
    let mut acc = 0.0f32;
    for (i, &x) in w.iter().enumerate() {
        acc += x;
        cum[i] = acc;
    }
    let r = u * acc;
    let last = w.iter().rposition(|&x| x > 0.0).map_or(0, |i| i as i32);
    (0..w.len())
        .find(|&i| w[i] > 0.0 && cum[i] > r)
        .map_or(last, |i| i as i32)
}

#[test]
fn draw_edges() {
    let _g = gpu_lock();
    let top = 1.0 - 2f32.powi(-24);
    let us = [
        0.0,
        2f32.powi(-24),
        0.25,
        0.5 - 2f32.powi(-24),
        0.5,
        0.75,
        top,
    ];
    let d = |w: &[f32], us: &[f32]| {
        let n = us.len() as i32;
        let wb: Vec<f32> = us.iter().flat_map(|_| w.iter().copied()).collect();
        i32s(
            &draw(
                &Array::from_slice(&wb, &[n, w.len() as i32]),
                &Array::from_slice(us, &[n]),
            )
            .unwrap(),
        )
    };
    // Zero weights first, inside and last are never drawn; u = 0 takes the first positive weight.
    assert_eq!(d(&[0.0, 0.5, 0.0, 0.5, 0.0], &us), [1, 1, 1, 1, 3, 3, 3]);
    // One-hot.
    assert_eq!(d(&[0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0], &us), [5; 7]);
    // u · Σw rounds up to Σw (3 · (1 − 2^-24) = 3 in f32): the last positive weight, not past it.
    assert_eq!(d(&[1.0, 2.0, 0.0, 0.0], &[top]), [1]);
    // An all-zero row draws 0.
    assert_eq!(d(&[0.0; 4], &[0.5]), [0]);
    // Random weights with ~30% zeros at 4096 uniforms, two batch axes: never a zero weight, and the host rule
    // except where u · Σw lies within rounding of a cumulative boundary.
    let mut r = rng(5);
    let v = 1000;
    let w: Vec<f32> = (0..v)
        .map(|_| {
            let x = uniform(&mut r);
            if x < 0.3 { 0.0 } else { x }
        })
        .collect();
    let u: Vec<f32> = (0..4096).map(|_| uniform(&mut r)).collect();
    let wb: Vec<f32> = u.iter().flat_map(|_| w.iter().copied()).collect();
    let got = i32s(
        &draw(
            &Array::from_slice(&wb, &[64, 64, v]),
            &Array::from_slice(&u, &[64, 64]),
        )
        .unwrap(),
    );
    let total: f64 = w.iter().map(|&x| x as f64).sum();
    let mut differ = 0;
    for (&t, &u) in got.iter().zip(&u) {
        assert!(w[t as usize] > 0.0, "drew zero-weight token {t} at u {u}");
        let want = host_draw(&w, u);
        if t != want {
            differ += 1;
            let r = u as f64 * total;
            let cum: f64 = w[..=t.min(want) as usize].iter().map(|&x| x as f64).sum();
            assert!(
                (cum - r).abs() < 1e-4 * total,
                "u {u}: drew {t}, host {want}"
            );
        }
    }
    println!(
        "draw: {differ} of 4096 differ from the sequential host cumsum (at rounding boundaries)"
    );
    // Shapes.
    let w = Array::from_slice(&[1.0f32; 8], &[2, 4]);
    assert!(draw(&w, &Array::from_slice(&[0.5f32], &[1])).is_err());
    assert!(draw(&w, &Array::from_slice(&[0.5f32, 0.5], &[2])).is_ok());
}

#[test]
fn finite_flag() {
    let _g = gpu_lock();
    let f = |x: &[f32]| i32s(&finite(&Array::from_slice(x, &[1, x.len() as i32])).unwrap());
    assert_eq!(f(&[0.0, -1e30, 3.0]), [1]);
    assert_eq!(f(&[0.0, f32::NAN]), [0]);
    assert_eq!(f(&[f32::INFINITY, 0.0]), [0]);
    assert_eq!(f(&[0.0, f32::NEG_INFINITY]), [0]);
    assert_eq!(f(&[f32::INFINITY, f32::NEG_INFINITY, 0.0]), [0]);
    let batch = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0, f32::NAN, 6.0], &[2, 3]);
    assert_eq!(i32s(&finite(&batch).unwrap()), [0]);
    let ok_batch = Array::from_slice(&[1.0f32, -2.0, 3.0, 4.0, 5.0, -6.0], &[2, 3]);
    assert_eq!(i32s(&finite(&ok_batch).unwrap()), [1]);
    // Overflow-safety regression: huge finite values whose f32 sum overflows to +/-inf must still report finite = 1.
    assert_eq!(f(&[3e38, 3e38]), [1]);
    assert_eq!(f(&[-3e38, -3e38]), [1]);
    assert_eq!(f(&[f32::MAX, f32::MAX]), [1]);
    assert_eq!(f(&[-f32::MAX, -f32::MAX]), [1]);
    assert_eq!(f(&[f32::MIN_POSITIVE, -f32::MIN_POSITIVE, -0.0]), [1]);
    let huge_batch = Array::from_slice(&[3e38f32, 3e38, -3e38, f32::MAX, f32::MAX, 1.0], &[2, 3]);
    assert_eq!(i32s(&finite(&huge_batch).unwrap()), [1]);
    let huge_nan = Array::from_slice(&[3e38f32, 3e38, 1.0, 2.0, f32::NAN, 3.0], &[2, 3]);
    assert_eq!(i32s(&finite(&huge_nan).unwrap()), [0]);
    let huge_inf = Array::from_slice(&[3e38f32, 3e38, f32::NEG_INFINITY, 1.0, 2.0, 3.0], &[2, 3]);
    assert_eq!(i32s(&finite(&huge_inf).unwrap()), [0]);
}

/// p rows (R = 4) and q rows (K = 3) over V = 8, dyadic so every f32 operation is exact.
fn hand_pq() -> (Vec<f32>, Vec<f32>) {
    let mut p = vec![0.0f32; 32];
    let mut q = vec![0.0f32; 24];
    // row 0: x = 0 has p/q = 1/2; the residual is token 2 only
    p[..3].copy_from_slice(&[0.25, 0.25, 0.5]);
    q[..3].copy_from_slice(&[0.5, 0.25, 0.25]);
    // row 1: p ≥ q at 3 and 4; token 5 is outside p's nucleus (p = 0); the residual is token 4 only
    p[8 + 3..8 + 5].copy_from_slice(&[0.5, 0.5]);
    q[8 + 3..8 + 6].copy_from_slice(&[0.5, 0.25, 0.25]);
    // row 2: p = q, the residual is all zero (falls back to p)
    p[16..24].copy_from_slice(&[0.125; 8]);
    q[16..24].copy_from_slice(&[0.125; 8]);
    // row 3 (bonus)
    p[24 + 6..].copy_from_slice(&[0.5, 0.5]);
    (p, q)
}

fn run_spec(p: &[f32], q: &[f32], x: &[u32], a: &[f32], v: f32) -> (Vec<i32>, i32, u32) {
    let (k, vocab) = (x.len() as i32, (p.len() / (x.len() + 1)) as i32);
    let (packet, m, anchor) = spec_accept(
        &Array::from_slice(p, &[k + 1, vocab]),
        &Array::from_slice(q, &[k, vocab]),
        &Array::from_slice(x, &[k]),
        &Array::from_slice(a, &[k]),
        &Array::from_slice(&[v], &[]),
        &Array::from_slice(&vec![1i32; x.len() + 1], &[k + 1]),
    )
    .unwrap();
    assert_eq!(anchor.dtype(), Dtype::U32);
    (
        i32s(&packet),
        i32s(&m)[0],
        anchor.to_vec::<u32>().unwrap()[0],
    )
}

#[test]
fn spec_accept_hand_built() {
    let _g = gpu_lock();
    let (p, q) = hand_pq();
    let eps = 2f32.powi(-24);
    // a_0 · q = p exactly: rejected (strict); the residual draws token 2; the later accepts do not count.
    let (packet, m, anchor) = run_spec(&p, &q, &[0, 4, 1], &[0.5, 0.0, 0.0], 0.0);
    assert_eq!(packet, [0, 2, 2, 2, 2, 0, 4, 1, 1]);
    assert_eq!((m, anchor), (0, 2));
    // a_0 just below p/q accepts; p ≥ q (row 1) and p = q (row 2) accept at any a < 1; the bonus from p_3.
    let (packet, m, anchor) = run_spec(&p, &q, &[0, 4, 1], &[0.5 - eps, 1.0 - eps, 1.0 - eps], 0.5);
    assert_eq!(packet, [3, 0, 4, 1, 7, 0, 4, 1, 1]);
    assert_eq!((m, anchor), (3, 7));
    // A draft outside p's nucleus is rejected even at a = 0; its residual excludes it and every p = 0 token.
    for v in [0.0, 0.5, 1.0 - eps] {
        let (packet, m, anchor) = run_spec(&p, &q, &[0, 5, 3], &[0.25, 0.0, 0.9], v);
        assert_eq!(packet, [1, 0, 4, 4, 4, 0, 5, 3, 1]);
        assert_eq!((m, anchor), (1, 4));
    }
    // An all-zero residual falls back to p (a = 1 forces the rejection the f32 rounding of real rows can cause):
    // draw(p_2, 0.5) = 4, where the zero residual would draw 0.
    let (packet, m, _) = run_spec(&p, &q, &[0, 4, 2], &[0.0, 0.0, 1.0], 0.5);
    assert_eq!(packet, [2, 0, 4, 4, 4, 0, 4, 2, 1]);
    assert_eq!(m, 2);
    // One-hot q (a context copy): accepted with probability p(x); the residual is p without x.
    let mut q1 = q.clone();
    q1[..8].copy_from_slice(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let (packet, ..) = run_spec(&p, &q1, &[1, 4, 1], &[0.25 - eps, 0.0, 0.0], 0.0);
    assert_eq!(packet[..2], [3, 1]);
    for (v, want) in [(0.0, 0), (0.5, 2), (1.0 - eps, 2)] {
        let (packet, ..) = run_spec(&p, &q1, &[1, 4, 1], &[0.25, 0.0, 0.0], v);
        assert_eq!(packet[..2], [0, want], "v {v}");
    }
    // The finite slot is 0 when any row's flag is.
    for row in 0..4 {
        let mut finite = [1i32; 4];
        finite[row] = 0;
        let (packet, ..) = spec_accept(
            &Array::from_slice(&p, &[4, 8]),
            &Array::from_slice(&q, &[3, 8]),
            &Array::from_slice(&[0u32, 4, 1], &[3]),
            &Array::from_slice(&[0.0f32; 3], &[3]),
            &Array::from_slice(&[0.0f32], &[]),
            &Array::from_slice(&finite, &[4]),
        )
        .unwrap();
        assert_eq!(i32s(&packet)[8], 0, "row {row}");
    }
    // Shapes.
    let pa = Array::from_slice(&p, &[4, 8]);
    let bad = spec_accept(
        &pa,
        &Array::from_slice(&q[..16], &[2, 8]),
        &Array::from_slice(&[0u32, 4], &[2]),
        &Array::from_slice(&[0.0f32; 2], &[2]),
        &Array::from_slice(&[0.0f32], &[]),
        &Array::from_slice(&[1i32; 4], &[4]),
    );
    assert!(bad.is_err());
}

/// A draft row whose logits were not finite (q all NaN, as `probs` makes it) is never accepted, and its token comes
/// from p alone: the emitted token stays distributed as p_j without a draft-side finite check.
#[test]
fn spec_accept_nan_draft_row() {
    let _g = gpu_lock();
    let (p, mut q) = hand_pq();
    q[..8].copy_from_slice(&[f32::NAN; 8]);
    for (v, want) in [(0.0, 0), (0.3, 1), (0.6, 2), (1.0 - 2f32.powi(-24), 2)] {
        let (packet, m, _) = run_spec(&p, &q, &[0, 4, 1], &[0.0, 0.0, 0.0], v);
        assert_eq!((m, packet[1]), (0, want), "v {v}");
    }
    let f =
        |x: &[f32]| f32s(&probs(&Array::from_slice(x, &[1, x.len() as i32]), 1.0, 0.9).unwrap());
    assert!(f(&[0.0, f32::NAN, 1.0]).iter().all(|x| x.is_nan()));
    assert!(f(&[0.0, f32::INFINITY, 1.0]).iter().all(|x| x.is_nan()));
}

/// The accept / residual rule on the host, in f32 (the reference of the next test).
fn host_spec(p: &[Vec<f32>], q: &[Vec<f32>], x: &[i32], a: &[f32], v: f32) -> Vec<i32> {
    let k = x.len();
    let mut m = k;
    for j in 0..k {
        let xj = x[j] as usize;
        let accept = a[j] * q[j][xj] < p[j][xj];
        if !accept {
            m = j;
            break;
        }
    }
    let c = if m < k {
        let mut r: Vec<f32> = (0..p[m].len())
            .map(|i| (p[m][i] - q[m][i]).max(0.0))
            .collect();
        if r.iter().sum::<f32>() <= 0.0 {
            r = p[m].clone();
        }
        host_draw(&r, v)
    } else {
        host_draw(&p[k], v)
    };
    let mut targets = x[..m].to_vec();
    targets.resize(k + 1, c);
    let mut out = vec![m as i32];
    out.extend(targets);
    out.extend(x);
    out.push(1);
    out
}

/// Elementwise `x - x == 0` then `all` reference for `finite`, kept as a test-only reference.
fn finite_old(x: &Array) -> Result<Array> {
    let zero = ops::equal(&ops::subtract(x, x)?, &scalar(0.0))?;
    let axes: Vec<i32> = (0..x.shape().len() as i32).collect();
    ops::reshape(
        &ops::astype(&ops::all(&zero, &axes, false)?, Dtype::I32)?,
        &[1],
    )
}

/// The accept rule's inputs to its outputs ([`spec_accept`]'s signature).
type SpecAccept =
    fn(&Array, &Array, &Array, &Array, &Array, &Array) -> Result<(Array, Array, Array)>;

/// The earlier MLX `spec_accept`, the reference of the accept kernels: it writes the weights drawn from, with the
/// residual `residual(p_m [.., 1, V], q_m [.., 1, V])`.
fn mlx_spec_accept_with(
    p: &Array,
    q: &Array,
    drafts: &Array,
    a: &Array,
    v: &Array,
    finite: &Array,
    residual: fn(&Array, &Array) -> Result<Array>,
) -> Result<(Array, Array, Array)> {
    let ps = p.shape();
    let k = ps[ps.len() - 2] - 1;
    let x = ops::astype(drafts, Dtype::I32)?;
    let xi = ops::expand_dims(&x, &[-1])?;
    let head = range(p, -2, 0, k)?;
    let at =
        |d: &Array| -> Result<Array> { ops::squeeze(&ops::take_along_axis(d, &xi, -1)?, &[-1]) };
    let accept = ops::less(&ops::multiply(a, &at(q)?)?, &at(&head)?)?;
    // the inclusive count of accepts equals the row count exactly on the leading run
    let leading = ops::equal(
        &ops::cumsum(&ops::astype(&accept, Dtype::I32)?, -1, false, true)?,
        &ops::arange(1.0, f64::from(k + 1), 1.0, Dtype::I32)?,
    )?;
    let m = ops::sum(&ops::astype(&leading, Dtype::I32)?, &[-1], true)?;
    let m_idx = ops::expand_dims(&m, &[-1])?;
    let p_m = ops::take_along_axis(p, &m_idx, -2)?;
    let m_clamped = ops::minimum(&m_idx, &Array::from_slice(&[k - 1], &[]))?;
    let is_bonus = ops::equal(&m_idx, &Array::from_slice(&[k], &[]))?;
    let q_m = ops::where_(
        &is_bonus,
        &scalar(0.0),
        &ops::take_along_axis(q, &m_clamped, -2)?,
    )?;
    let r = residual(&p_m, &q_m)?;
    let r = ops::where_(
        &ops::greater(&ops::sum(&r, &[-1], true)?, &scalar(0.0))?,
        &r,
        &p_m,
    )?;
    let w = ops::squeeze(&ops::where_(&is_bonus, &p_m, &r)?, &[-2])?;
    let c = draw(&w, v)?;
    let c_col = ops::expand_dims(&c, &[-1])?;
    let targets = ops::concatenate(&[&ops::where_(&leading, &x, &c_col)?, &c_col], -1)?;
    let finite = ops::min(finite, &[-1], true)?;
    let packet = ops::concatenate(&[&m, &targets, &x, &finite], -1)?;
    let anchor = ops::astype(&c_col, Dtype::U32)?;
    Ok((packet, m, anchor))
}

fn mlx_spec_accept(
    p: &Array,
    q: &Array,
    drafts: &Array,
    a: &Array,
    v: &Array,
    finite: &Array,
) -> Result<(Array, Array, Array)> {
    mlx_spec_accept_with(p, q, drafts, a, v, finite, |p, q| {
        ops::maximum(&ops::subtract(p, q)?, &scalar(0.0))
    })
}

/// The accept rule with the residual replaced by p (the classic bug), which the distribution tests must detect.
fn broken_spec_accept(
    p: &Array,
    q: &Array,
    drafts: &Array,
    a: &Array,
    v: &Array,
    finite: &Array,
) -> Result<(Array, Array, Array)> {
    mlx_spec_accept_with(p, q, drafts, a, v, finite, |p, _| Ok(p.clone()))
}
/// The accept kernels against the MLX rule: packet, m and anchor are identical on random (p, q, x, a, v) across every
/// m in 0..=K, all-zero residuals, NaN draft rows, one-hot q (context copy), and batched inputs.
#[test]
fn spec_accept_matches_mlx_bit_for_bit() {
    let _g = gpu_lock();
    let check =
        |what: &str, p: &Array, q: &Array, drafts: &Array, a: &Array, v: &Array, fin: &Array| {
            let bits = |f: SpecAccept| {
                let (packet, m, anchor) = f(p, q, drafts, a, v, fin).unwrap();
                let shapes = [packet.shape(), m.shape(), anchor.shape()];
                (
                    shapes,
                    i32s(&packet),
                    i32s(&m),
                    anchor.to_vec::<u32>().unwrap(),
                )
            };
            assert_eq!(bits(spec_accept), bits(mlx_spec_accept), "{what}");
        };

    let mut r = rng(0xb1_5eed);
    let vocab = 64usize;
    // Batched random (p, q, x, a, v) covering every m in 0..=K for K in 1..=5.
    for k in 1..=5usize {
        let n = 128usize;
        let target = normals(&mut r, (k + 1) * vocab, 2.0);
        let draft: Vec<f32> = target[..k * vocab]
            .iter()
            .map(|&x| x + (0.6 * normal(&mut r)) as f32)
            .collect();
        let p = probs(
            &Array::from_slice(&target, &[k as i32 + 1, vocab as i32]),
            1.0,
            0.95,
        )
        .unwrap();
        let q = probs(
            &Array::from_slice(&draft, &[k as i32, vocab as i32]),
            1.0,
            0.95,
        )
        .unwrap();
        let qh = f32s(&q);
        let qr: Vec<&[f32]> = qh.chunks(vocab).collect();
        let mut x = Vec::with_capacity(n * k);
        for _ in 0..n {
            for qj in &qr {
                x.push(host_draw(qj, uniform(&mut r)) as u32);
            }
        }
        let a: Vec<f32> = (0..n * k).map(|_| uniform(&mut r)).collect();
        let v: Vec<f32> = (0..n).map(|_| uniform(&mut r)).collect();
        let bcast = |arr: &Array, rows: usize| {
            ops::broadcast_to(arr, &[n as i32, rows as i32, vocab as i32]).unwrap()
        };
        let pb = bcast(&p, k + 1);
        let qb = bcast(&q, k);
        let xb = Array::from_slice(&x, &[n as i32, k as i32]);
        let ab = Array::from_slice(&a, &[n as i32, k as i32]);
        let vb = Array::from_slice(&v, &[n as i32]);
        let flags: Vec<i32> = (0..n * (k + 1)).map(|i| i32::from(i % 7 != 0)).collect();
        let fb = Array::from_slice(&flags, &[n as i32, k as i32 + 1]);
        check(
            &format!("random batched K={k}"),
            &pb,
            &qb,
            &xb,
            &ab,
            &vb,
            &fb,
        );
        // Unbatched check for the first trial.
        check(
            &format!("random unbatched K={k}"),
            &p,
            &q,
            &Array::from_slice(&x[..k], &[k as i32]),
            &Array::from_slice(&a[..k], &[k as i32]),
            &Array::from_slice(&[v[0]], &[]),
            &Array::from_slice(&vec![1i32; k + 1], &[k as i32 + 1]),
        );
    }

    // Edge cases on hand_pq (K = 3, V = 8): every m in 0..=3, all-zero residual, NaN draft row, one-hot q.
    let (p, q) = hand_pq();
    let pa = Array::from_slice(&p, &[4, 8]);
    let qa = Array::from_slice(&q, &[3, 8]);
    let fin1 = Array::from_slice(&[1i32; 4], &[4]);
    let fin0 = Array::from_slice(&[1i32, 1, 0, 1], &[4]);
    for (label, q_arr, x, a, v, fin) in [
        (
            "m=0",
            qa.clone(),
            [0u32, 4, 1],
            [0.5f32, 0.0, 0.0],
            0.25f32,
            &fin1,
        ),
        ("m=1", qa.clone(), [0, 5, 3], [0.25, 0.0, 0.9], 0.5, &fin1),
        (
            "m=2 zero-residual",
            qa.clone(),
            [0, 4, 2],
            [0.0, 0.0, 1.0],
            0.5,
            &fin1,
        ),
        (
            "m=3 bonus",
            qa.clone(),
            [0, 4, 1],
            [0.0, 0.0, 0.0],
            0.75,
            &fin0,
        ),
    ] {
        check(
            label,
            &pa,
            &q_arr,
            &Array::from_slice(&x, &[3]),
            &Array::from_slice(&a, &[3]),
            &Array::from_slice(&[v], &[]),
            fin,
        );
    }
    // NaN draft row at row 0 and at row 2.
    for nan_row in [0usize, 2] {
        let mut qnan = q.clone();
        qnan[nan_row * 8..(nan_row + 1) * 8].fill(f32::NAN);
        check(
            &format!("nan draft row {nan_row}"),
            &pa,
            &Array::from_slice(&qnan, &[3, 8]),
            &Array::from_slice(&[0u32, 4, 1], &[3]),
            &Array::from_slice(&[0.0f32; 3], &[3]),
            &Array::from_slice(&[0.4f32], &[]),
            &fin1,
        );
    }
    // One-hot q (context copy).
    let mut q1 = q.clone();
    q1[..8].copy_from_slice(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    for a0 in [0.0f32, 0.25] {
        check(
            &format!("one-hot q a0={a0}"),
            &pa,
            &Array::from_slice(&q1, &[3, 8]),
            &Array::from_slice(&[1u32, 4, 1], &[3]),
            &Array::from_slice(&[a0, 0.0, 0.0], &[3]),
            &Array::from_slice(&[0.5f32], &[]),
            &fin1,
        );
    }
}

/// The accept kernels against the MLX rule on whole rows, at the model's vocabulary and at one that fills neither a
/// group of 4 entries nor a chunk (K = 1 ..= 5), with every block a batch over the draw's uniforms (0, the ends of
/// `[0, 1)`, and between) and every rejected position: a nucleus and full rows, p = q (the residual is all zero when
/// a = 1 rejects), a one-hot q, NaN rows of p and of q, and residuals of denormal differences alone and beside normal
/// ones.
#[test]
fn spec_accept_matches_mlx_on_whole_rows() {
    let _g = gpu_lock();
    let mut r = rng(0xacce);
    let below_one = 1.0 - 2f32.powi(-24);
    let us = [0.0f32, 2f32.powi(-24), 0.3, 0.77, below_one];
    let sizes = [1usize, 2, 5].map(|k| (129_280usize, k));
    for (vocab, k) in sizes.into_iter().chain((1..=5).map(|k| (4099, k))) {
        let logits = normals(&mut r, (k + 1) * vocab, 2.5);
        let noise = normals(&mut r, k * vocab, 0.5);
        let (ki, vi) = (k as i32, vocab as i32);
        let target = Array::from_slice(&logits, &[ki + 1, vi]);
        let near: Vec<f32> = logits.iter().zip(&noise).map(|(x, n)| x + n).collect();
        let near = Array::from_slice(&near, &[ki, vi]);
        let top_p = if k % 2 == 1 { 0.95 } else { 1.0 };
        let p = f32s(&probs(&target, 1.0, top_p).unwrap());
        let q = f32s(&probs(&near, 1.0, top_p).unwrap());
        // each row's likeliest token of q as its draft
        let best = |row: &[f32]| {
            let max = row.iter().copied().fold(0.0, f32::max);
            row.iter().position(|&x| x == max).unwrap() as u32
        };
        let x: Vec<u32> = q.chunks(vocab).map(best).collect();
        let mut one_hot = vec![0f32; k * vocab];
        for (row, &t) in one_hot.chunks_mut(vocab).zip(&x) {
            row[t as usize] = 1.0;
        }
        let same = p[..k * vocab].to_vec();
        let nan = |full: &[f32], row: usize| {
            let mut v = full.to_vec();
            v[row * vocab..(row + 1) * vocab].fill(f32::NAN);
            v
        };
        // p − q is denormal in every third entry, and with `beside` normal in one
        let tiny = f32::MIN_POSITIVE;
        let denormal = |beside: bool| {
            let mut lower = p.clone();
            let mut upper = p.clone();
            for j in 0..k {
                for i in (0..vocab).step_by(3) {
                    lower[j * vocab + i] = tiny;
                    upper[j * vocab + i] = tiny * 1.25;
                }
                if beside {
                    lower[j * vocab + 2000] = 0.25;
                    upper[j * vocab + 2000] = 0.5;
                }
            }
            lower.truncate(k * vocab);
            (upper, lower)
        };
        let (alone, beside) = (denormal(false), denormal(true));
        let cases: [(&str, &[f32], &[f32]); 9] = [
            ("nucleus", &p, &q),
            ("p = q", &p, &same),
            ("one-hot", &p, &one_hot),
            ("NaN first p", &nan(&p, 0), &q),
            ("NaN bonus p", &nan(&p, k), &q),
            ("NaN last q", &p, &nan(&q, k - 1)),
            ("denormal", &alone.0, &alone.1),
            ("denormal and normal", &beside.0, &beside.1),
            ("zero p", &vec![0.0; p.len()], &q),
        ];
        for (what, p, q) in cases {
            let p = Array::from_slice(p, &[ki + 1, vi]);
            let q = Array::from_slice(q, &[ki, vi]);
            // reject at each position in turn (a = 1 or above rejects p = q too), or never
            for m in 0..=k {
                let a: Vec<f32> = (0..k).map(|j| if j == m { 1e9 } else { 0.0 }).collect();
                let n = us.len() as i32;
                let batch = |a: &Array, shape: &[i32]| ops::broadcast_to(a, shape).unwrap();
                let args = [
                    batch(&p, &[n, ki + 1, vi]),
                    batch(&q, &[n, ki, vi]),
                    batch(&Array::from_slice(&x, &[ki]), &[n, ki]),
                    batch(&Array::from_slice(&a, &[ki]), &[n, ki]),
                    Array::from_slice(&us, &[n]),
                    ops::ones(&[n, ki + 1], Dtype::I32).unwrap(),
                ];
                let bits = |f: SpecAccept| {
                    let [p, q, x, a, v, fin] = &args;
                    let (packet, accepted, anchor) = f(p, q, x, a, v, fin).unwrap();
                    eval(&[&packet, &accepted, &anchor]).unwrap();
                    let anchor = anchor.to_vec::<u32>().unwrap();
                    (i32s(&packet), i32s(&accepted), anchor)
                };
                let (got, want) = (bits(spec_accept), bits(mlx_spec_accept));
                assert_eq!(got, want, "V {vocab} K {k} {what}, rejecting at {m}");
            }
        }
    }
}

/// Top-p = 0.95 boundary cases at R = 3 (K = 2) and R = 4 (K = 3): tokens straddling the 0.95 nucleus cut
/// (strictly inside, tied at the 0.95 boundary broken by index, and strictly outside). Verifies bit-for-bit parity
/// with `mlx_spec_accept`, outside-nucleus drafts are always rejected even at a = 0, and emitted tokens stay inside
/// the 0.95 nucleus.
#[test]
fn spec_accept_top_p_boundary_r3_r4() {
    let _g = gpu_lock();
    let v = 64usize;
    let eps = 2f32.powi(-24);
    // Construct a row whose softmax weights have:
    // - token 0: mass ~ 0.90 (strictly inside 0.95 nucleus)
    // - tokens 1, 2, 3: tied at mass ~ 0.03 each -> cumulative mass 0.90, 0.93, 0.96, 0.99;
    //   at top_p = 0.95, tokens 0, 1, 2 are kept (ties broken by index), token 3 is dropped;
    // - tokens 4..64: tiny tail mass ~ 0.01 total (strictly outside 0.95 nucleus).
    let mut row = vec![-20.0f32; v];
    row[0] = (0.90f32).ln();
    for x in &mut row[1..=3] {
        *x = (0.03f32).ln();
    }
    let tail_each = (0.01f32 / (v - 4) as f32).ln();
    for x in &mut row[4..v] {
        *x = tail_each;
    }
    let ref_p = reference(&row, 1.0, 0.95).p;
    assert!(ref_p[0] > 0.0 && ref_p[1] > 0.0 && ref_p[2] > 0.0);
    assert_eq!(ref_p[3], 0.0, "tied token 3 must fall outside 0.95 nucleus");
    assert_eq!(ref_p[4], 0.0, "tail token 4 must fall outside 0.95 nucleus");

    for k in [2usize, 3] {
        let r = k + 1;
        let p_logits: Vec<f32> = (0..r).flat_map(|_| row.iter().copied()).collect();
        // Draft logits shift slightly so token 3 and token 4 have positive q mass (e.g. top_p = 1.0 on draft).
        let q_logits: Vec<f32> = (0..k).flat_map(|_| row.iter().copied()).collect();
        let (p, fin) = probs_rows(
            &Array::from_slice(&p_logits, &[r as i32, v as i32]),
            &vec![(1.0, 0.95); r],
        )
        .unwrap();
        let q = probs(
            &Array::from_slice(&q_logits, &[k as i32, v as i32]),
            1.0,
            1.0,
        )
        .unwrap();

        // Cases: (label, drafts, accept uniforms, expected max m)
        let drafts_inside: Vec<u32> = (0..k).map(|j| j as u32).collect(); // tokens 0, 1 [, 2] (all inside 0.95)
        let drafts_tie_out: Vec<u32> = (0..k).map(|j| if j == 1 { 3 } else { 0 }).collect(); // token 3 at pos 1 (outside tie)
        let drafts_tail_out: Vec<u32> = (0..k).map(|j| if j == 0 { 4 } else { 0 }).collect(); // token 4 at pos 0 (outside tail)

        for (label, drafts, a_vals, must_reject_at) in [
            ("all-inside", drafts_inside, vec![0.0f32; k], None),
            (
                "tie-outside-pos1",
                drafts_tie_out,
                vec![0.0f32; k],
                Some(1usize),
            ),
            (
                "tail-outside-pos0",
                drafts_tail_out,
                vec![0.0f32; k],
                Some(0usize),
            ),
        ] {
            for u_v in [0.0f32, 0.5, 0.92, 0.95, 1.0 - eps] {
                let da = Array::from_slice(&drafts, &[k as i32]);
                let aa = Array::from_slice(&a_vals, &[k as i32]);
                let va = Array::from_slice(&[u_v], &[]);
                let (np, nm, na) = spec_accept(&p, &q, &da, &aa, &va, &fin).unwrap();
                let (op, om, oa) = mlx_spec_accept(&p, &q, &da, &aa, &va, &fin).unwrap();
                let (np, op) = (i32s(&np), i32s(&op));
                let (m, om) = (i32s(&nm)[0] as usize, i32s(&om)[0] as usize);
                assert_eq!(m, om, "K={k} {label} v={u_v}: m");
                assert_eq!(
                    na.to_vec::<u32>().unwrap(),
                    oa.to_vec::<u32>().unwrap(),
                    "K={k} {label} v={u_v}: anchor"
                );
                assert_eq!(
                    np[1..=1 + m],
                    op[1..=1 + m],
                    "K={k} {label} v={u_v}: targets[..=m]"
                );
                if let Some(rej) = must_reject_at {
                    assert_eq!(
                        m, rej,
                        "K={k} {label} v={u_v}: outside-nucleus draft must reject at {rej}"
                    );
                }
                for &tok in &np[1..=1 + m] {
                    assert!(
                        ref_p[tok as usize] > 0.0,
                        "K={k} {label} v={u_v}: emitted token {tok} outside 0.95 nucleus"
                    );
                }
            }
        }
    }
}

/// One stream's sampled head as a chain of its own, the reference of [`sampled_heads`]: `probs` and [`finite`] of its
/// rows, the MLX accept rule (K = 0: a [`draw`] from p_0), the log-probabilities and theirs at the targets.
fn own_head(rows: &Array, drafts: &Array, s: &SampledVerify) -> Result<SampledHead> {
    let k = drafts.shape()[0];
    let p = probs(rows, s.temperature, s.top_p)?;
    let flag = finite(rows)?;
    let (packet, accepted, anchor) = if k == 0 {
        let c = draw(&p, &Array::from_slice(&[s.residual], &[1]))?;
        let m = Array::from_slice(&[0i32], &[1]);
        let packet = ops::concatenate(&[&m, &c, &flag], 0)?;
        (packet, m, ops::astype(&c, Dtype::U32)?)
    } else {
        let accept = Array::from_slice(s.accept, &[k]);
        let residual = Array::from_slice(&[s.residual], &[]);
        mlx_spec_accept(&p, s.q, drafts, &accept, &residual, &flag)?
    };
    let logprobs = ops::subtract(rows, &ops::logsumexp(rows, -1, true)?)?;
    let lps = crate::dspark::target_lps(&logprobs, &range(&packet, 0, 1, k + 2)?)?;
    Ok(SampledHead {
        packet,
        accepted,
        anchor,
        logprobs,
        lps,
        probs: p,
    })
}

/// The bits of a head's packet, accepted count, anchor, log-probabilities, lps and distributions.
fn head_bits(h: &SampledHead) -> [Vec<u32>; 6] {
    let ints = |a: &Array| i32s(a).iter().map(|&x| x as u32).collect();
    let floats = |a: &Array| f32s(a).iter().map(|x| x.to_bits()).collect();
    [
        ints(&h.packet),
        ints(&h.accepted),
        h.anchor.to_vec::<u32>().unwrap(),
        floats(&h.logprobs),
        floats(&h.lps),
        floats(&h.probs),
    ]
}

/// One sampled stream of [`check_joined_heads`].
struct HeadStream {
    what: &'static str,
    /// [(K + 1) · V].
    rows: Vec<f32>,
    q: Array,
    drafts: Array,
    accept: Vec<f32>,
    residual: f32,
    temperature: f32,
    top_p: f32,
    /// m, where the case fixes it, and the packet's last slot.
    want: (Option<i32>, i32),
}

impl HeadStream {
    fn verify(&self) -> SampledVerify<'_> {
        SampledVerify {
            q: &self.q,
            temperature: self.temperature,
            top_p: self.top_p,
            accept: &self.accept,
            residual: self.residual,
        }
    }
}

/// The streams the joined calls pick from, by index, over `vocab`: every K in 0 ..= 5, their own T and top_p.
fn head_streams(vocab: usize) -> Vec<HeadStream> {
    let mut r = rng(0x901_4ead);
    let denormal = f32::from_bits(1);
    [
        ("nucleus", 2, 1.0, 0.95, (None, 1)),
        ("every token", 1, 1.0, 1.0, (None, 1)),
        ("copy", 3, 0.6, 1.0, (None, 1)),
        ("no draft", 0, 1.0, 0.95, (Some(0), 1)),
        ("NaN row", 3, 1.0, 0.95, (None, 0)),
        ("no draft, infinite row", 0, 0.8, 0.9, (Some(0), 0)),
        ("NaN draft row", 2, 1.0, 0.95, (Some(0), 1)),
        ("all accepted", 5, 0.7, 0.9, (Some(5), 1)),
        ("none accepted", 4, 2.5, 0.7, (Some(0), 1)),
        ("empty residual", 2, 1.0, 0.95, (Some(0), 1)),
        ("denormal temperature", 1, denormal, 0.95, (None, 1)),
        ("no draft, every token", 0, 2.5, 1.0, (Some(0), 1)),
        ("minus infinite logit", 1, 1.0, 0.95, (None, 0)),
    ]
    .into_iter()
    .map(|(what, k, temperature, top_p, want)| {
        let (ki, vi) = (k as i32, vocab as i32);
        let mut rows = normals(&mut r, (k + 1) * vocab, 2.5);
        let noise = normals(&mut r, k * vocab, 0.5);
        let near: Vec<f32> = match what {
            "empty residual" => rows[..k * vocab].to_vec(),
            _ => rows.iter().zip(&noise).map(|(x, n)| x + n).collect(),
        };
        // each draft its q row's likeliest token, or the target's where every draft must be accepted
        let from = if what == "all accepted" { &rows } else { &near };
        let x: Vec<u32> = from
            .chunks(vocab)
            .take(k)
            .map(|row| {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                row.iter().position(|&x| x == max).unwrap() as u32
            })
            .collect();
        let q = match (what, k) {
            (_, 0) => ops::zeros(&[0, vi], Dtype::F32).unwrap(),
            ("copy", _) => crate::dspark::one_hot(&x, vocab).unwrap(),
            _ => {
                let q = probs(&Array::from_slice(&near, &[ki, vi]), temperature, top_p).unwrap();
                let mut q = f32s(&q);
                if what == "NaN draft row" {
                    q[..vocab].fill(f32::NAN);
                }
                Array::from_slice(&q, &[ki, vi])
            }
        };
        match what {
            "NaN row" => rows[vocab + vocab / 2] = f32::NAN,
            "no draft, infinite row" => rows[vocab - 1] = f32::INFINITY,
            "minus infinite logit" => rows[vocab + 1] = f32::NEG_INFINITY,
            _ => {}
        }
        let accept = (0..k)
            .map(|_| match what {
                "all accepted" => 0.0,
                "none accepted" | "empty residual" => 1e9,
                _ => uniform(&mut r),
            })
            .collect();
        HeadStream {
            what,
            rows,
            q,
            drafts: Array::from_slice(&x, &[ki]),
            accept,
            residual: uniform(&mut r),
            temperature,
            top_p,
            want,
        }
    })
    .collect()
}

/// [`sampled_heads`] of each of `calls` (indices into [`head_streams`]) gives every stream the bits of [`own_head`],
/// whatever the streams beside it.
fn check_joined_heads(vocab: usize, calls: &[&[usize]]) {
    let _g = gpu_lock();
    let vi = vocab as i32;
    let streams = head_streams(vocab);
    let mut own = std::collections::BTreeMap::new();
    for &i in calls.iter().copied().flatten() {
        own.entry(i).or_insert_with(|| {
            let s = &streams[i];
            let rows = Array::from_slice(&s.rows, &[s.accept.len() as i32 + 1, vi]);
            let bits = head_bits(&own_head(&rows, &s.drafts, &s.verify()).unwrap());
            let (m, flag) = s.want;
            assert!(m.is_none_or(|m| bits[1] == [m as u32]), "{}: m", s.what);
            assert_eq!(bits[0].last(), Some(&(flag as u32)), "{}: finite", s.what);
            bits
        });
    }
    for call in calls {
        let rows: Vec<f32> = call
            .iter()
            .flat_map(|&i| &streams[i].rows)
            .copied()
            .collect();
        let n = (rows.len() / vocab) as i32;
        let inputs: Vec<_> = call
            .iter()
            .map(|&i| (&streams[i].drafts, streams[i].verify()))
            .collect();
        let heads = sampled_heads(&Array::from_slice(&rows, &[n, vi]), &inputs).unwrap();
        assert_eq!(heads.len(), call.len());
        for (h, i) in heads.iter().zip(*call) {
            let names = ["packet", "accepted", "anchor", "logprobs", "lps"];
            for ((got, want), name) in head_bits(h).iter().zip(&own[i]).zip(names) {
                assert!(got == want, "{} in {call:?}: {name}", streams[*i].what);
            }
        }
    }
}

/// The joined sampled heads are bit for bit each stream's own chain ([`own_head`]): calls of 9 to 32 rows with mixed
/// K, T and top_p; copies, a non-finite target row and a NaN draft row beside healthy streams, all and no drafts
/// accepted, an empty residual; the same streams in another order and with some removed; streams without drafts only;
/// each stream alone.
#[test]
fn sampled_heads_match_each_stream() {
    let alone: Vec<[usize; 1]> = (0..13).map(|i| [i]).collect();
    let mut calls: Vec<&[usize]> = vec![
        &[0, 1, 2, 3, 4, 6, 7, 9],
        &[9, 7, 6, 4, 3, 2, 1, 0],
        &[0, 2, 6, 9],
        &[0, 1, 3, 5, 10],
        &[1, 12, 0, 10],
        &[7, 7, 8, 2, 4, 0, 1, 10],
        &[3, 5, 11, 3, 11, 5, 3, 11],
    ];
    calls.extend(alone.iter().map(|i| &i[..]));
    check_joined_heads(4099, &calls);
}

/// [`sampled_heads_match_each_stream`] at the model's vocabulary.
#[test]
fn sampled_heads_match_each_stream_on_whole_rows() {
    check_joined_heads(129_280, &[&[0, 1, 2, 3, 4, 5, 6, 9]]);
}

/// Gather-then-subtract logprobs (`take_along(rows, targets) - lse`) equals the old subtract-then-gather
/// (`take_along(rows - lse, targets)`) bit for bit.
#[test]
fn gather_lps_matches_subtract_then_gather_bit_for_bit() {
    let _g = gpu_lock();
    let mut r = rng(0xB1_1065);
    let vocab = 4096usize;
    for rows_n in [2usize, 3, 4, 6] {
        let data = normals(&mut r, rows_n * vocab, 3.0);
        let rows = Array::from_slice(&data, &[rows_n as i32, vocab as i32]);
        let targets: Vec<i32> = (0..rows_n)
            .map(|_| (r.next_u64() % vocab as u64) as i32)
            .collect();
        let targets_a = Array::from_slice(&targets, &[rows_n as i32]);
        let lse = ops::logsumexp(&rows, -1, true).unwrap();
        let old_logprobs = ops::subtract(&rows, &lse).unwrap();
        let old_lps = ops::reshape(
            &ops::take_along_axis(
                &old_logprobs,
                &ops::reshape(&targets_a, &[rows_n as i32, 1]).unwrap(),
                1,
            )
            .unwrap(),
            &[rows_n as i32],
        )
        .unwrap();
        let new_gathered =
            ops::take_along_axis(&rows, &ops::expand_dims(&targets_a, &[-1]).unwrap(), -1).unwrap();
        let new_lps = ops::squeeze(&ops::subtract(&new_gathered, &lse).unwrap(), &[-1]).unwrap();
        let old_bits: Vec<u32> = f32s(&old_lps).into_iter().map(f32::to_bits).collect();
        let new_bits: Vec<u32> = f32s(&new_lps).into_iter().map(f32::to_bits).collect();
        assert_eq!(new_bits, old_bits, "R={rows_n}: lps bits differ");
    }
}

/// Temperatures far from 1 through `probs`, batched: the packet equals the host rule on the same p and q.
#[test]
fn spec_accept_tempered() {
    let _g = gpu_lock();
    let (k, vocab, n) = (3usize, 64usize, 256usize);
    let mut r = rng(17);
    for (t, top_p) in [(0.25f32, 0.9f32), (3.0, 0.9), (3.0, 1.0)] {
        let target = normals(&mut r, (k + 1) * vocab, 2.0);
        let draft: Vec<f32> = target[..k * vocab]
            .iter()
            .map(|&x| x + (0.7 * normal(&mut r)) as f32)
            .collect();
        let p = probs(
            &Array::from_slice(&target, &[k as i32 + 1, vocab as i32]),
            t,
            top_p,
        )
        .unwrap();
        let q = probs(
            &Array::from_slice(&draft, &[k as i32, vocab as i32]),
            t,
            top_p,
        )
        .unwrap();
        let (ph, qh) = (f32s(&p), f32s(&q));
        let rows = |h: &[f32]| h.chunks(vocab).map(<[f32]>::to_vec).collect::<Vec<_>>();
        let (pr, qr) = (rows(&ph), rows(&qh));
        // Drafts: half from q (as production), half uniform over the vocabulary (outside the nucleus too).
        let mut x = vec![];
        for i in 0..n {
            for qj in &qr {
                x.push(if i % 2 == 0 {
                    host_draw(qj, uniform(&mut r))
                } else {
                    (r.next_u64() % vocab as u64) as i32
                });
            }
        }
        let a: Vec<f32> = (0..n * k).map(|_| uniform(&mut r)).collect();
        let v: Vec<f32> = (0..n).map(|_| uniform(&mut r)).collect();
        let bcast = |a: &Array, rows: usize| {
            ops::broadcast_to(a, &[n as i32, rows as i32, vocab as i32]).unwrap()
        };
        let (packet, ..) = spec_accept(
            &bcast(&p, k + 1),
            &bcast(&q, k),
            &Array::from_slice(&x, &[n as i32, k as i32]),
            &Array::from_slice(&a, &[n as i32, k as i32]),
            &Array::from_slice(&v, &[n as i32]),
            &ops::ones(&[n as i32, k as i32 + 1], Dtype::I32).unwrap(),
        )
        .unwrap();
        let got = i32s(&packet);
        let width = 2 + 2 * k + 1;
        let mut ms = [0usize; 4];
        for i in 0..n {
            let want = host_spec(
                &pr,
                &qr,
                &x[i * k..(i + 1) * k],
                &a[i * k..(i + 1) * k],
                v[i],
            );
            assert_eq!(
                got[i * width..(i + 1) * width],
                want,
                "T {t} top_p {top_p} trial {i}"
            );
            ms[want[0] as usize] += 1;
        }
        println!("T {t} top_p {top_p}: m histogram {ms:?}");
    }
}

/// The regularized upper incomplete gamma Q(a, x) (series / continued fraction, Numerical Recipes §6.2).
fn gamma_q(a: f64, x: f64) -> f64 {
    let ln_gamma = |z: f64| {
        const C: [f64; 9] = [
            0.999_999_999_999_809_9,
            676.520_368_121_885_1,
            -1_259.139_216_722_402_8,
            771.323_428_777_653_1,
            -176.615_029_162_140_6,
            12.507_343_278_686_905,
            -0.138_571_095_265_720_12,
            9.984_369_578_019_572e-6,
            1.505_632_735_149_311_6e-7,
        ];
        let z = z - 1.0;
        let s = C[0] + (1..9).map(|i| C[i] / (z + i as f64)).sum::<f64>();
        let t = z + 7.5;
        0.5 * std::f64::consts::TAU.ln() + (z + 0.5) * t.ln() - t + s.ln()
    };
    if x <= 0.0 {
        return 1.0;
    }
    let front = (-x + a * x.ln() - ln_gamma(a)).exp();
    if x < a + 1.0 {
        let (mut ap, mut del) = (a, 1.0 / a);
        let mut sum = del;
        for _ in 0..10_000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-15 {
                break;
            }
        }
        1.0 - sum * front
    } else {
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let (mut c, mut d) = (1.0 / tiny, 1.0 / b);
        let mut h = d;
        for i in 1..10_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        front * h
    }
}

/// P(χ²_df ≥ x).
pub(crate) fn chi2_sf(x: f64, df: usize) -> f64 {
    gamma_q(df as f64 / 2.0, x / 2.0)
}

#[test]
fn chi2_sf_known_values() {
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-4 * b;
    assert!(close(chi2_sf(18.420_680_743_952_367, 2), 1e-4)); // e^{-x/2}
    assert!(close(chi2_sf(3.841_458_820_694_124, 1), 0.05));
    assert!(close(chi2_sf(14.067_140_449_340_169, 7), 0.05));
    assert!(close(chi2_sf(1.0, 3), 0.801_251_6));
}

/// One setting of the large-sample test.
struct Setting {
    temperature: f32,
    top_p: f32,
    draft_beta: f32,
    seed: u64,
}

/// A statistical test's outcome.
struct Stat {
    what: String,
    chi2: f64,
    df: usize,
    p: f64,
}

/// The large-sample harness: fixed target rows p_j (R = 4) and draft rows q_j (K = 3) over V = 8, from seeded
/// logits (σ 0.8 · T, so every row keeps ≥ 3 tokens; the draft's are the target's plus noise of σ 0.6 · T) through
/// `probs` with the setting's T and top_p; per trial
/// the drafts x = draw(q, D) and the accept / residual draws from a seeded ChaCha, as production; `b` trials in
/// one batched call. Returns the per-position chi-square tests of the emitted token t_j given m ≥ j against plain's
/// p_j (f64 reference; categories with p_j > 0, tokens outside the nucleus must never appear), the tests of
/// P(m ≥ j) = Π_{i<j} Σ min(p_i, q_i) for j = 1 … 3 (binomial, as χ²₁), and the counts n_j of trials with m ≥ j.
fn harness(s: &Setting, b: usize, accept: SpecAccept) -> (Vec<Stat>, Vec<usize>) {
    let (k, vocab) = (3usize, 8usize);
    let (target, draft, mut r) = stream_logits(s, k, vocab);
    let p = probs(
        &Array::from_slice(&target, &[k as i32 + 1, vocab as i32]),
        s.temperature,
        s.top_p,
    )
    .unwrap();
    trials(s, k, vocab, (&target, &draft), &p, &mut r, b, accept)
}

/// One stream's fixed logits of the large-sample tests from the setting's seed: the target's [(K + 1) · V]
/// (σ 0.8 · T) and the draft's [K · V] (the target's first K rows plus noise of σ 0.6 · T), and the RNG the trials
/// go on with.
fn stream_logits(s: &Setting, k: usize, vocab: usize) -> (Vec<f32>, Vec<f32>, ChaCha20Rng) {
    let mut r = rng(s.seed);
    let target = normals(&mut r, (k + 1) * vocab, 0.8 * s.temperature as f64);
    let draft: Vec<f32> = target[..k * vocab]
        .iter()
        .map(|&x| x + (0.6 * s.temperature as f64 * normal(&mut r)) as f32)
        .collect();
    (target, draft, r)
}

/// [`harness`]'s trials and tests for one stream of K drafts over `vocab`: `logits` (target, draft) as
/// [`stream_logits`] gives them, `p` the target's distributions f32 [K + 1, V] as the head computes them (the caller's
/// rows), the inputs of [`trial_inputs`], the tests of [`trial_stats`].
#[allow(clippy::too_many_arguments)]
fn trials(
    s: &Setting,
    k: usize,
    vocab: usize,
    (target, draft): (&[f32], &[f32]),
    p: &Array,
    r: &mut ChaCha20Rng,
    b: usize,
    accept: SpecAccept,
) -> (Vec<Stat>, Vec<usize>) {
    let (bi, ki, vi) = (b as i32, k as i32, vocab as i32);
    let t = trial_inputs(s, k, vocab, draft, r, b);
    let (packet, ..) = accept(
        &ops::broadcast_to(p, &[bi, ki + 1, vi]).unwrap(),
        &ops::broadcast_to(&t.q, &[bi, ki, vi]).unwrap(),
        &t.x,
        &t.a,
        &t.v,
        &ops::ones(&[bi, ki + 1], Dtype::I32).unwrap(),
    )
    .unwrap();
    trial_stats(s, k, vocab, (target, draft), b, &i32s(&packet))
}

/// The accept rule's inputs for `b` trials of one stream: its drafts' distributions q f32 [K, V], and per trial the
/// drafts x i32 [b, K], the accept uniforms a f32 [b, K] and the draw's v f32 [b].
struct Trials {
    q: Array,
    x: Array,
    a: Array,
    v: Array,
}

/// [`Trials`] with q = `probs` of the draft logits [K · V] at T · draft_beta, x drawn from it, the uniforms from `r`.
fn trial_inputs(
    s: &Setting,
    k: usize,
    vocab: usize,
    draft: &[f32],
    r: &mut ChaCha20Rng,
    b: usize,
) -> Trials {
    let q = probs(
        &Array::from_slice(draft, &[k as i32, vocab as i32]),
        s.temperature * s.draft_beta,
        s.top_p,
    )
    .unwrap();
    // per trial: D[0..K), A[0..K), v
    let (mut d, mut a, mut v) = (vec![], vec![], vec![]);
    for _ in 0..b {
        d.extend((0..k).map(|_| uniform(r)));
        a.extend((0..k).map(|_| uniform(r)));
        v.push(uniform(r));
    }
    let (bi, ki) = (b as i32, k as i32);
    let qb = ops::broadcast_to(&q, &[bi, ki, vocab as i32]).unwrap();
    Trials {
        x: draw(&qb, &Array::from_slice(&d, &[bi, ki])).unwrap(),
        a: Array::from_slice(&a, &[bi, ki]),
        v: Array::from_slice(&v, &[bi]),
        q,
    }
}

/// The tests of one stream's `b` packets ([`harness`]) and the counts of trials with m ≥ j. Categories whose expected
/// counts fall below 5 are pooled (as `dspark::tests::chi2_bins`).
fn trial_stats(
    s: &Setting,
    k: usize,
    vocab: usize,
    (target, draft): (&[f32], &[f32]),
    b: usize,
    packet: &[i32],
) -> (Vec<Stat>, Vec<usize>) {
    let row = |l: &[f32], j: usize| l[j * vocab..(j + 1) * vocab].to_vec();
    let pref: Vec<Vec<f64>> = (0..=k)
        .map(|j| reference(&row(target, j), s.temperature, s.top_p).p)
        .collect();
    let draft_t = s.temperature * s.draft_beta;
    let qref: Vec<Vec<f64>> = (0..k)
        .map(|j| reference(&row(draft, j), draft_t, s.top_p).p)
        .collect();
    let beta: Vec<f64> = (0..k)
        .map(|j| (0..vocab).map(|i| pref[j][i].min(qref[j][i])).sum())
        .collect();
    let width = 2 + 2 * k + 1;
    let mut counts = vec![vec![0usize; vocab]; k + 1];
    let mut reach = vec![0usize; k + 1];
    for t in packet.chunks(width) {
        let m = t[0] as usize;
        for j in 0..=m {
            reach[j] += 1;
            counts[j][t[1 + j] as usize] += 1;
        }
    }
    let mut stats = vec![];
    for j in 0..=k {
        let n = reach[j] as f64;
        let (mut cats, mut pool, mut kept) = (vec![], (0.0, 0.0), 0);
        for i in 0..vocab {
            if pref[j][i] > 0.0 {
                let (o, e) = (counts[j][i] as f64, n * pref[j][i]);
                kept += 1;
                if e >= 5.0 {
                    cats.push((o, e));
                } else {
                    pool = (pool.0 + o, pool.1 + e);
                }
            } else {
                assert_eq!(
                    counts[j][i], 0,
                    "position {j} emitted token {i} outside the nucleus"
                );
            }
        }
        assert!(kept >= 3, "position {j} keeps {kept} tokens");
        if pool.1 >= 5.0 {
            cats.push(pool);
        } else if let Some(last) = cats.last_mut() {
            *last = (last.0 + pool.0, last.1 + pool.1);
        }
        let chi2: f64 = cats.iter().map(|(o, e)| (o - e).powi(2) / e).sum();
        let df = cats.len().saturating_sub(1);
        stats.push(Stat {
            what: format!("t_{j} ~ p_{j} (n {})", reach[j]),
            chi2,
            df,
            p: if df == 0 { 1.0 } else { chi2_sf(chi2, df) },
        });
    }
    for j in 1..=k {
        let pi: f64 = beta[..j].iter().product();
        let n = b as f64;
        let chi2 = (reach[j] as f64 - n * pi).powi(2) / (n * pi * (1.0 - pi));
        stats.push(Stat {
            what: format!("P(m ≥ {j}) = {pi:.4} (observed {:.4})", reach[j] as f64 / n),
            chi2,
            df: 1,
            p: chi2_sf(chi2, 1),
        });
    }
    (stats, reach)
}

const SETTINGS: [Setting; 3] = [
    Setting {
        temperature: 1.0,
        top_p: 1.0,
        draft_beta: 1.0,
        seed: 101,
    },
    Setting {
        temperature: 0.3,
        top_p: 0.9,
        draft_beta: 0.8,
        seed: 202,
    },
    Setting {
        temperature: 2.5,
        top_p: 0.7,
        draft_beta: 1.25,
        seed: 303,
    },
];

/// Speculative accept + residual emits plain sampling's distribution (the accept / residual math).
///
/// Per setting ({T 1, top_p 1}, {T 0.3, top_p 0.9}, {T 2.5, top_p 0.7}): B = 2^18 trials; 4 chi-square tests of
/// the token at position j given m ≥ j against p_j (bonus included) and 3 of P(m ≥ j), 21 tests in all, each at
/// α = 2e-3 / 21 ≈ 9.5e-5 (Bonferroni: family-wise error ≤ 2e-3). Seeds are fixed, so the outcome is
/// deterministic. Every position has n ≥ 50 000 trials (asserted).
///
/// Power: a TV shift of 0.01 moved between two categories at p ≈ 0.125 gives noncentrality
/// λ = n Σ δ²/p = 50 000 · 2 · 1e-4 / 0.125 = 80; against χ²₇'s critical value ≈ 30.2 at this α, the noncentral
/// χ²₇(80) (mean 87, sd ≈ 18) falls below it with probability ≈ 1e-3: power ≈ 0.999 per test. Empirically, the
/// same harness with the residual replaced by p (the classic bug) must fail in every setting.
#[test]
fn spec_sampling_is_lossless() {
    let _g = gpu_lock();
    let b = 1 << 18;
    let alpha = 2e-3 / 21.0;
    let start = Instant::now();
    for s in &SETTINGS {
        let (stats, reach) = harness(s, b, spec_accept);
        println!(
            "T {} top_p {} draft_beta {}: n_j {reach:?}",
            s.temperature, s.top_p, s.draft_beta
        );
        assert!(
            reach.iter().all(|&n| n >= 50_000),
            "too few trials {reach:?}"
        );
        for st in &stats {
            println!(
                "  {}: χ²_{} = {:.2}, p = {:.3e}",
                st.what, st.df, st.chi2, st.p
            );
            assert!(
                st.p >= alpha,
                "T {} top_p {}: {} rejected (p {:.3e})",
                s.temperature,
                s.top_p,
                st.what,
                st.p
            );
        }
        // The broken residual (p instead of max(0, p − q)) is detected.
        let (stats, _) = harness(s, b, broken_spec_accept);
        let worst = stats.iter().map(|st| st.p).fold(1.0, f64::min);
        let chi: Vec<String> = stats[..4]
            .iter()
            .map(|st| format!("{:.0}", st.chi2))
            .collect();
        println!("  residual = p (broken): position χ² {chi:?}, smallest p = {worst:.3e}");
        assert!(
            worst < alpha,
            "the broken residual passed in T {} top_p {}",
            s.temperature,
            s.top_p
        );
    }
    println!("lossless test: {:.1} s", start.elapsed().as_secs_f64());
}

/// The streams of [`spec_sampling_is_lossless_ragged`]: (K, their setting).
const RAGGED: [(usize, Setting); 4] = [
    (
        1,
        Setting {
            temperature: 1.0,
            top_p: 1.0,
            draft_beta: 1.0,
            seed: 404,
        },
    ),
    (
        2,
        Setting {
            temperature: 0.3,
            top_p: 0.9,
            draft_beta: 0.8,
            seed: 505,
        },
    ),
    (
        3,
        Setting {
            temperature: 2.5,
            top_p: 0.7,
            draft_beta: 1.25,
            seed: 606,
        },
    ),
    (
        5,
        Setting {
            temperature: 0.6,
            top_p: 0.95,
            draft_beta: 1.1,
            seed: 707,
        },
    ),
];

/// Speculative accept + residual stays lossless per stream in a ragged batch, as the batched verify's sampled heads run
/// it: four streams with K 1, 2, 3, 5 and their own (T, top_p, draft_beta) put their target rows in one block
/// [N = Σ (K_i + 1) = 15, V = 8]; p is one `probs_rows` of it, each row at its stream's settings, and one
/// `accept_rows` call takes every trial of every stream, trial after trial (2^20 streams of K 1, 2, 3, 5 in turn).
///
/// - Distribution: per stream 2^18 trials from its own seeded uniforms ([`trial_inputs`]): the chi-square tests of
///   t_j | m ≥ j against plain's p_j and of P(m ≥ j), 26 tests in all, each at α = 2e-3 / 26 (Bonferroni:
///   family-wise error ≤ 2e-3). Seeds are fixed, so the outcome is deterministic.
/// - The broken residual (p instead of max(0, p − q)) fails in every stream.
#[test]
fn spec_sampling_is_lossless_ragged() {
    let _g = gpu_lock();
    let (b, vocab) = (1 << 18, 8usize);
    let (bi, vi) = (b as i32, vocab as i32);
    let tests: usize = RAGGED.iter().map(|(k, _)| 2 * k + 1).sum();
    let alpha = 2e-3 / tests as f64;
    let start = Instant::now();
    let streams: Vec<_> = RAGGED
        .iter()
        .map(|(k, s)| (*k, s, stream_logits(s, *k, vocab)))
        .collect();
    let all: Vec<f32> = streams
        .iter()
        .flat_map(|(_, _, (t, ..))| t.iter().copied())
        .collect();
    let params: Vec<(f32, f32)> = RAGGED
        .iter()
        .flat_map(|(k, s)| vec![(s.temperature, s.top_p); k + 1])
        .collect();
    let n = params.len() as i32;
    let (p, finite) = probs_rows(&Array::from_slice(&all, &[n, vi]), &params).unwrap();
    let trials_of: Vec<Trials> = streams
        .iter()
        .map(|(k, s, (_, draft, r))| trial_inputs(s, *k, vocab, draft, &mut r.clone(), b))
        .collect();
    // every trial's four streams side by side
    let beside = |pick: &dyn Fn(&Trials) -> Array, axis: i32| {
        let parts: Vec<Array> = trials_of.iter().map(pick).collect();
        ops::concatenate(&parts.iter().collect::<Vec<_>>(), axis).unwrap()
    };
    let every_trial = |a: &Array, rows: i32| {
        let wide = ops::broadcast_to(a, &[&[bi], &a.shape()[..]].concat()).unwrap();
        ops::reshape(&wide, &[&[bi * rows], &a.shape()[1..]].concat()).unwrap()
    };
    let d = n - RAGGED.len() as i32;
    let flat = |a: &Array| ops::reshape(a, &[-1]).unwrap();
    let drafts = Drafts {
        q: every_trial(&beside(&|t| t.q.clone(), 0), d),
        tokens: flat(&beside(&|t| t.x.clone(), 1)),
        accept: flat(&beside(&|t| t.a.clone(), 1)),
    };
    let v = flat(&beside(&|t| ops::reshape(&t.v, &[bi, 1]).unwrap(), 1));
    let ks = RAGGED.map(|(k, _)| k as i32).repeat(b);
    let (rows, flags) = (every_trial(&p, n), every_trial(&finite, n));
    let out = sampler::accept_rows(&rows, &flags, Some(&drafts), &v, &ks).unwrap();
    let packets = ops::reshape(&out.packets, &[bi, 2 * d + 3 * RAGGED.len() as i32]).unwrap();
    let mut row = 0;
    for (i, (k, s, (target, draft, r))) in (0..).zip(streams) {
        let ki = k as i32;
        let what = format!(
            "K {k} T {} top_p {} draft_beta {}",
            s.temperature, s.top_p, s.draft_beta
        );
        let fixed = (target.as_slice(), draft.as_slice());
        let first = 2 * row + i;
        let own = i32s(&range(&packets, 1, first, first + 2 * ki + 3).unwrap());
        let (stats, reach) = trial_stats(s, k, vocab, fixed, b, &own);
        println!("{what}: n_j {reach:?}");
        for st in &stats {
            println!(
                "  {}: χ²_{} = {:.2}, p = {:.3e}",
                st.what, st.df, st.chi2, st.p
            );
            assert!(
                st.p >= alpha,
                "{what}: {} rejected (p {:.3e})",
                st.what,
                st.p
            );
        }
        let p = range(&p, 0, row, row + ki + 1).unwrap();
        row += ki + 1;
        let mut again = r.clone();
        let (stats, _) = trials(s, k, vocab, fixed, &p, &mut again, b, broken_spec_accept);
        let worst = stats.iter().map(|st| st.p).fold(1.0, f64::min);
        println!("  residual = p (broken): smallest p = {worst:.3e}");
        assert!(worst < alpha, "the broken residual passed in {what}");
    }
    println!(
        "ragged lossless test: {:.1} s",
        start.elapsed().as_secs_f64()
    );
}
/// Logit rows f32 [rows · V] whose top-0.95 nucleus at T 1 holds about `n` tokens: `n` head tokens (evenly spaced,
/// N(h, 0.1)) over a N(0, 2) background, h such that the head holds ~97% of the mass at T 1.
fn nucleus_rows(r: &mut ChaCha20Rng, rows: usize, v: usize, n: usize) -> Vec<f32> {
    let h = (0.97 / 0.03 * (v - n) as f64 * 2f64.exp() / n as f64).ln();
    let mut out = normals(r, rows * v, 2.0);
    for row in out.chunks_mut(v) {
        for i in 0..n {
            row[i * v / n] = (h + 0.1 * normal(r)) as f32;
        }
    }
    out
}

/// The earlier plain host sampler (the former `leo_engine::sampling::sample`, copied) with its phases timed, in ms: the
/// finite check, exp and total; the sort (top_p < 1); the cut and the walk; the logprob's `logsumexp` pass.
fn host_sample_phases(logits: &[f32], temperature: f32, top_p: f32, u: f64) -> [f64; 4] {
    let t0 = Instant::now();
    assert!(logits.iter().all(|x| x.is_finite()));
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let t = temperature as f64;
    let mut cand: Vec<(u32, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &x)| (i as u32, ((x as f64 - m) / t).exp()))
        .collect();
    let total: f64 = cand.iter().map(|c| c.1).sum();
    let t1 = Instant::now();
    if top_p < 1.0 {
        cand.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    }
    let t2 = Instant::now();
    let mut mass = total;
    if top_p < 1.0 {
        let target = top_p as f64 * total;
        let (mut cum, mut keep) = (0.0, cand.len());
        for (k, c) in cand.iter().enumerate() {
            cum += c.1;
            if cum >= target {
                keep = k + 1;
                break;
            }
        }
        cand.truncate(keep);
        mass = cum;
    }
    let r = u * mass;
    let (mut acc, mut pick) = (0.0, cand[cand.len() - 1].0);
    for c in &cand {
        acc += c.1;
        if r < acc {
            pick = c.0;
            break;
        }
    }
    let t3 = Instant::now();
    std::hint::black_box(logits[pick as usize] as f64 - logsumexp(logits));
    let t4 = Instant::now();
    let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
    [ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4)]
}

/// Timing (a print, not an assertion). GPU numbers are `latency/queued` in ms: latency = the mean of 20 evals of one
/// graph after 3 warm-ups (graph building and the eval round trip included); queued = 20 graphs in one eval, per
/// graph (the cost behind other queued work).
/// - per nucleus size at top_p 0.95 (about 1 … 60 000 tokens) and T 1, 0.6: on [1, V], [2, V] and [6, V] at top_p 1
///   and 0.95, the kernel's `probs` and `pick` (k), and the earlier MLX `probs` + `draw` (mlx); plain's host sampler by
///   phase;
/// - `draw` (kernel and MLX) on [1, V] and [6, V], `spec_accept` at K 5, `to_vec` of [V], and a draft-like chain of
///   5 sequential [1, V] rows (each row's logits depend on the previous row's draw), kernel `pick` against MLX,
///   and the serial GPU time per row of such a chain (40 rows in one eval: what the draft and plain decode see).
#[test]
#[ignore = "check-long: sampling timing breakdown"]
fn probs_timing() {
    let _g = gpu_lock();
    let v = 129_280;
    let vi = v as i32;
    let reps = 20;
    let time = |f: &dyn Fn() -> Array| {
        for _ in 0..3 {
            eval(&[&f()]).unwrap();
        }
        let t = Instant::now();
        for _ in 0..reps {
            eval(&[&f()]).unwrap();
        }
        let latency = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let t = Instant::now();
        let outs: Vec<Array> = (0..reps).map(|_| f()).collect();
        eval(&outs.iter().collect::<Vec<_>>()).unwrap();
        let queued = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        format!("{latency:.3}/{queued:.3}")
    };
    let one = Array::from_slice(&[1.0f32], &[1]);
    let sync = time(&|| ops::add(&one, &one).unwrap());
    println!("timing, latency/queued ms; a trivial graph: {sync}");
    let mut r = rng(23);
    let mut rows6 = None;
    for n in [1, 30, 300, 3000, 60_000] {
        let logits = nucleus_rows(&mut r, 6, v, n);
        let x6 = Array::from_slice(&logits, &[6, vi]);
        let shapes = [1, 2, 6].map(|k| (k, range(&x6, 0, 0, k).unwrap()));
        eval(&shapes.iter().map(|s| &s.1).collect::<Vec<_>>()).unwrap();
        for t in [1.0f32, 0.6] {
            let kept = f32s(&probs(&shapes[0].1, t, 0.95).unwrap())
                .iter()
                .filter(|&&p| p > 0.0)
                .count();
            let mut cells = vec![];
            for top_p in [1.0f32, 0.95] {
                for (k, x) in &shapes {
                    let u = ops::zeros(&[*k], Dtype::F32).unwrap();
                    let kp = time(&|| probs(x, t, top_p).unwrap());
                    let kpick = time(&|| pick(x, t, top_p, &u).unwrap().0);
                    let mlx = time(&|| mlx_draw(&mlx_probs(x, t, top_p).unwrap(), &u).unwrap());
                    cells.push(format!(
                        "{top_p}/[{k},V] k probs {kp} pick {kpick} mlx {mlx}"
                    ));
                }
            }
            let mut host = vec![];
            for top_p in [1.0f32, 0.95] {
                let mut sum = [0.0; 4];
                for i in 0..reps {
                    let ph =
                        host_sample_phases(&logits[..v], t, top_p, (i as f64 + 0.5) / reps as f64);
                    sum.iter_mut().zip(ph).for_each(|(s, p)| *s += p);
                }
                let [e, s, w, l] = sum.map(|s| s / reps as f64);
                host.push(format!(
                    "{top_p}: exp {e:.3} sort {s:.3} walk {w:.3} logprob {l:.3} = {:.3}",
                    e + s + w + l
                ));
            }
            println!(
                "nucleus {kept:>5} (n {n:>5}, T {t}): top_p/shape {}\n    host {}",
                cells.join("; "),
                host.join("; ")
            );
        }
        if n == 300 {
            rows6 = Some(x6);
        }
    }
    // draw, spec_accept and the copy on nucleus-300 rows (T 1, top_p 0.95)
    let x6 = rows6.unwrap();
    let (p6, fin) = probs_rows(&x6, &[(1.0, 0.95); 6]).unwrap();
    let noise = Array::from_slice(&normals(&mut r, 5 * v, 0.5), &[5, vi]);
    let q5 = probs(
        &ops::add(&range(&x6, 0, 0, 5).unwrap(), &noise).unwrap(),
        1.0,
        0.95,
    )
    .unwrap();
    let p1 = range(&p6, 0, 0, 1).unwrap();
    let x1 = range(&x6, 0, 0, 1).unwrap();
    let us: Vec<f32> = (0..12).map(|_| uniform(&mut r)).collect();
    let (u1, u6) = (
        Array::from_slice(&us[..1], &[1]),
        Array::from_slice(&us[..6], &[6]),
    );
    let (a5, v0) = (
        Array::from_slice(&us[6..11], &[5]),
        Array::from_slice(&us[11..], &[]),
    );
    let drafts = draw(&q5, &Array::from_slice(&us[..5], &[5])).unwrap();
    let logits1 = ops::reshape(&x1, &[vi]).unwrap();
    eval(&[&p6, &q5, &p1, &drafts, &fin, &u1, &u6, &a5, &v0, &logits1]).unwrap();
    let draw1 = time(&|| draw(&p1, &u1).unwrap());
    let draw6 = time(&|| draw(&p6, &u6).unwrap());
    let mlx1 = time(&|| mlx_draw(&p1, &u1).unwrap());
    let mlx6 = time(&|| mlx_draw(&p6, &u6).unwrap());
    let accept = time(&|| spec_accept(&p6, &q5, &drafts, &a5, &v0, &fin).unwrap().0);
    let fin_ms = time(&|| finite(&x6).unwrap());
    let t = Instant::now();
    for _ in 0..reps {
        std::hint::black_box(logits1.to_vec::<f32>().unwrap());
    }
    let copy = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
    println!(
        "draw [1,V] k {draw1} mlx {mlx1}, [6,V] k {draw6} mlx {mlx6}; spec_accept K 5 {accept}; finite [6,V] {fin_ms}; \
         to_vec [V] (evaluated) {copy:.3}"
    );
    let chain: Vec<Array> = (0..5)
        .map(|_| Array::from_slice(&normals(&mut r, v, 2.5), &[1, vi]))
        .collect();
    let u: Vec<Array> = (0..5)
        .map(|_| Array::from_slice(&[uniform(&mut r)], &[1]))
        .collect();
    eval(&chain.iter().chain(&u).collect::<Vec<_>>()).unwrap();
    for top_p in [1.0f32, 0.95] {
        // a chain of n dependent rows (each row's logits depend on the previous draw), as one graph
        let chain_of = |kernel: bool, n: usize| {
            let mut prev = ops::zeros(&[1], Dtype::I32).unwrap();
            for j in 0..n {
                let dep =
                    ops::multiply(&ops::astype(&prev, Dtype::F32).unwrap(), &scalar(0.0)).unwrap();
                let l = ops::add(&chain[j % 5], &dep).unwrap();
                prev = if kernel {
                    pick(&l, 1.0, top_p, &u[j % 5]).unwrap().0
                } else {
                    mlx_draw(&mlx_probs(&l, 1.0, top_p).unwrap(), &u[j % 5]).unwrap()
                };
            }
            prev
        };
        // serial GPU time per row: a 40-row chain in one eval
        let serial = |kernel: bool| {
            eval(&[&chain_of(kernel, 40)]).unwrap();
            let t = Instant::now();
            for _ in 0..5 {
                eval(&[&chain_of(kernel, 40)]).unwrap();
            }
            t.elapsed().as_secs_f64() * 1e3 / (5.0 * 40.0)
        };
        println!(
            "top_p {top_p}: 5 sequential [1,V] rows: kernel pick {}, MLX probs + draw {}; serial per row (40-row \
             chain): kernel {:.3}, MLX {:.3}",
            time(&|| chain_of(true, 5)),
            time(&|| chain_of(false, 5)),
            serial(true),
            serial(false)
        );
    }
    // Whole verify tail (the MLX accept rule's, then `sampled_heads`) at R = 2, 4, 6, V = 129280: old vs new.
    for r_rows in [2i32, 4, 6] {
        let k = r_rows - 1;
        let xr = range(&x6, 0, 0, r_rows).unwrap();
        let qr = range(&q5, 0, 0, k).unwrap();
        let dr = range(&drafts, 0, 0, k).unwrap();
        let ar = range(&a5, 0, 0, k).unwrap();
        eval(&[&xr, &qr, &dr, &ar]).unwrap();
        let fin_old = time(&|| finite_old(&xr).unwrap());
        let fin_new = time(&|| finite(&xr).unwrap());
        let tail_old = time(&|| {
            let lse = ops::logsumexp(&xr, -1, true).unwrap();
            let logprobs = ops::subtract(&xr, &lse).unwrap();
            let p = probs(&xr, 1.0, 0.95).unwrap();
            let fin = finite_old(&xr).unwrap();
            let (pkt, ..) = mlx_spec_accept(&p, &qr, &dr, &ar, &v0, &fin).unwrap();
            let tgt = ops::slice(&pkt, &[1], &[1 + r_rows], &[1]).unwrap();
            let lps = ops::reshape(
                &ops::take_along_axis(&logprobs, &ops::reshape(&tgt, &[r_rows, 1]).unwrap(), 1)
                    .unwrap(),
                &[r_rows],
            )
            .unwrap();
            ops::concatenate(&[&ops::astype(&pkt, Dtype::F32).unwrap(), &lps], 0).unwrap()
        });
        let tail_new = time(&|| {
            let s = SampledVerify {
                q: &qr,
                temperature: 1.0,
                top_p: 0.95,
                accept: &us[6..6 + k as usize],
                residual: us[11],
            };
            let h = &sampled_heads(&xr, &[(&dr, s)]).unwrap()[0];
            let packet = ops::astype(&h.packet, Dtype::F32).unwrap();
            ops::concatenate(&[&packet, &h.lps], 0).unwrap()
        });
        println!(
            "verify tail R={r_rows} V={v}: old {tail_old} vs new {tail_new}; finite old {fin_old} vs new {fin_new}"
        );
    }
}
