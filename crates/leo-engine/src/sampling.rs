//! Token selection rules, identical on every rank given identical logits and seed.
//!
//! - Greedy (`temperature == 0`): the first index of the maximum logit.
//! - Sampled: softmax of `logits / temperature`, restricted to the top-p nucleus, drawn at one uniform per token
//!   ([`uniform`]) of a ChaCha20 RNG seeded from `SamplingParams::seed` ([`rng`]; rank 0's server fills the seed
//!   in; it travels in `Control::Submit`). The nucleus is the smallest prefix, by probability descending then
//!   index ascending (so ties never depend on a sort), whose mass reaches `top_p · total`; with `top_p == 1` it
//!   is every token. The draw walks the kept tokens in index order ([`sample_at`]). The real model runs this rule
//!   on the GPU (`leo_model::dspark::sample::pick_token`, in f32); [`sample_at`] is its host reference, in f64,
//!   for fakes and tests.
//! - The reported logprob is the model's: `logit − logsumexp(logits)`, independent of temperature and top-p.
//!
//! Sums run in f64 in a fixed order; nothing here depends on threads or the platform's math beyond `exp`/`ln`.

use anyhow::{Result, bail};
use rand_chacha::ChaCha20Rng;
use rand_core::{Rng, SeedableRng};

use crate::{MAX_TOP_LOGPROBS, SamplingParams};

/// Why `p` cannot be run, if it cannot.
pub fn validate(p: &SamplingParams) -> std::result::Result<(), String> {
    if !(p.temperature.is_finite() && p.temperature >= 0.0) {
        return Err(format!(
            "temperature must be finite and >= 0, got {}",
            p.temperature
        ));
    }
    if !(p.top_p > 0.0 && p.top_p <= 1.0) {
        return Err(format!("top_p must be in (0, 1], got {}", p.top_p));
    }
    if p.max_tokens == 0 {
        return Err("max_tokens must be >= 1".to_string());
    }
    if p.top_logprobs > MAX_TOP_LOGPROBS {
        return Err(format!("top_logprobs must be at most {MAX_TOP_LOGPROBS}"));
    }
    if p.top_logprobs >= 2 && !p.logprobs {
        return Err("top_logprobs greater than 1 requires logprobs".to_string());
    }
    Ok(())
}

/// The RNG of one request.
pub fn rng(seed: u64) -> ChaCha20Rng {
    ChaCha20Rng::seed_from_u64(seed)
}

/// A uniform in `[0, 1)` with 24 random bits (exact in f32): the top 24 bits of one `next_u64`. The same as
/// `leo_model::dspark::sample::uniform` (leo-engine does not depend on leo-model; leo-rank tests they agree).
pub fn uniform<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    (rng.next_u64() >> 40) as f32 * (1.0 / (1u32 << 24) as f32)
}

fn check_finite(logits: &[f32]) -> Result<()> {
    if logits.is_empty() {
        bail!("empty logits");
    }
    if let Some(i) = logits.iter().position(|x| !x.is_finite()) {
        bail!("non-finite logit {} at index {i}", logits[i]);
    }
    Ok(())
}

fn max_of(logits: &[f32]) -> f32 {
    logits.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

/// `log(sum(exp(logits)))`, in f64.
pub fn logsumexp(logits: &[f32]) -> f64 {
    let m = max_of(logits) as f64;
    let s: f64 = logits.iter().map(|&x| (x as f64 - m).exp()).sum();
    m + s.ln()
}

/// Select up to `k` already-normalized logprobs, descending by value (ties by ascending token id,
/// NaNs last). Partition the vocabulary in linear time, then sort only the retained prefix.
pub fn select_top(logprobs: &[f32], k: usize) -> Vec<(u32, f32)> {
    let k = k.min(logprobs.len());
    if k == 0 {
        return Vec::new();
    }
    let mut ranked: Vec<_> = logprobs
        .iter()
        .enumerate()
        .map(|(i, &lp)| (i as u32, lp))
        .collect();
    let order = |a: &(u32, f32), b: &(u32, f32)| {
        b.1.partial_cmp(&a.1)
            .unwrap_or_else(|| a.1.is_nan().cmp(&b.1.is_nan()))
            .then(a.0.cmp(&b.0))
    };
    if k < ranked.len() {
        ranked.select_nth_unstable_by(k, order);
        ranked.truncate(k);
        // The alternatives may outlive this step in a streamed event; don't retain a vocab-sized buffer.
        ranked.shrink_to_fit();
    }
    ranked.sort_unstable_by(order);
    ranked
}

/// Host reference for raw logprobs, using the same f64 normalization as [`greedy`].
pub fn top_logprobs(logits: &[f32], k: usize) -> Result<Vec<(u32, f32)>> {
    check_finite(logits)?;
    let lse = logsumexp(logits);
    let logprobs: Vec<_> = logits.iter().map(|&x| (x as f64 - lse) as f32).collect();
    Ok(select_top(&logprobs, k))
}

/// The first index of the maximum and its logprob.
pub fn greedy(logits: &[f32]) -> Result<(u32, f32)> {
    check_finite(logits)?;
    let mut best = 0;
    for (i, &x) in logits.iter().enumerate() {
        if x > logits[best] {
            best = i;
        }
    }
    let lp = (logits[best] as f64 - logsumexp(logits)) as f32;
    Ok((best as u32, lp))
}

/// The token drawn at uniform `u` (in `[0, 1)`) from `softmax(logits / temperature)` restricted to the
/// top-`top_p` nucleus, with its logprob: the host reference of the GPU sampler, in f64. `temperature > 0`,
/// `0 < top_p <= 1`.
///
/// e = exp((x − max) / T). With `top_p < 1` a token is kept iff the mass before it, in (e descending, index
/// ascending) order, is below `top_p · Σe`. The kept weights w are walked in index order: the token is the first
/// whose inclusive cumulative weight exceeds `u · Σw` (only positive weights count), else the last positive one.
pub fn sample_at(logits: &[f32], temperature: f32, top_p: f32, u: f32) -> Result<(u32, f32)> {
    check_finite(logits)?;
    let m = max_of(logits) as f64;
    let t = temperature as f64;
    let mut w: Vec<f64> = logits.iter().map(|&x| ((x as f64 - m) / t).exp()).collect();
    if top_p < 1.0 {
        let total: f64 = w.iter().sum();
        let target = top_p as f64 * total;
        let mut order: Vec<usize> = (0..w.len()).collect();
        order.sort_by(|&a, &b| w[b].total_cmp(&w[a]).then(a.cmp(&b)));
        let mut before = 0.0;
        for &i in &order {
            if before < target {
                before += w[i];
            } else {
                w[i] = 0.0;
            }
        }
    }
    let mass: f64 = w.iter().sum();
    let r = u as f64 * mass;
    let mut acc = 0.0;
    let mut pick = None;
    let mut last = 0;
    for (i, &x) in w.iter().enumerate() {
        if x > 0.0 {
            acc += x;
            last = i;
            if acc > r {
                pick = Some(i);
                break;
            }
        }
    }
    let pick = pick.unwrap_or(last);
    let lp = (logits[pick] as f64 - logsumexp(logits)) as f32;
    Ok((pick as u32, lp))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> SamplingParams {
        SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            max_tokens: 1,
            stop_token_ids: vec![],
            logprobs: false,
            top_logprobs: 0,
            ignore_eos: false,
        }
    }

    /// [`sample_at`] at the next uniform of `rng`.
    fn sample(logits: &[f32], t: f32, top_p: f32, rng: &mut ChaCha20Rng) -> Result<(u32, f32)> {
        sample_at(logits, t, top_p, uniform(rng))
    }

    #[test]
    fn logprob_is_logit_minus_logsumexp() {
        let l = [1.0f32, 2.0, 3.0, 0.5];
        let lse = (l.iter().map(|&x| (x as f64).exp()).sum::<f64>()).ln();
        assert!((logsumexp(&l) - lse).abs() < 1e-12);
        let (t, lp) = greedy(&l).unwrap();
        assert_eq!(t, 2);
        assert_eq!(lp, (3.0 - lse) as f32);
        // Large logits do not overflow.
        let big = [1000.0f32, 1000.0];
        assert!((logsumexp(&big) - (1000.0 + 2f64.ln())).abs() < 1e-9);
        // Sampled logprob uses the raw logits, not the tempered ones.
        let mut r = rng(7);
        let (t, lp) = sample(&l, 0.3, 1.0, &mut r).unwrap();
        assert_eq!(lp, (l[t as usize] as f64 - lse) as f32);
    }

    #[test]
    fn greedy_ties_take_first_index() {
        assert_eq!(greedy(&[0.0, 5.0, 5.0, 1.0]).unwrap().0, 1);
        assert_eq!(greedy(&[7.0, 7.0]).unwrap().0, 0);
    }

    #[test]
    fn non_finite_logits_are_errors() {
        assert!(greedy(&[0.0, f32::NAN]).is_err());
        assert!(sample_at(&[f32::INFINITY, 0.0], 1.0, 1.0, 0.5).is_err());
        assert!(greedy(&[]).is_err());
    }

    #[test]
    fn top_logprobs_match_full_sort_reference() {
        let logits: Vec<_> = (0..1031).map(|i| ((i * 97) % 83) as f32 / 7.0).collect();
        let normalizer = logits.iter().map(|&x| f64::from(x).exp()).sum::<f64>().ln();
        let mut reference: Vec<_> = logits
            .iter()
            .enumerate()
            .map(|(i, &x)| (i as u32, (f64::from(x) - normalizer) as f32))
            .collect();
        reference.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        for k in [
            0,
            1,
            5,
            20,
            MAX_TOP_LOGPROBS.into(),
            logits.len(),
            logits.len() + 1,
        ] {
            let top = top_logprobs(&logits, k).unwrap();
            let want = &reference[..k.min(reference.len())];
            assert!(
                top.iter()
                    .map(|(t, lp)| (*t, lp.to_bits()))
                    .eq(want.iter().map(|(t, lp)| (*t, lp.to_bits())))
            );
            assert!(top.iter().map(|(_, lp)| f64::from(*lp).exp()).sum::<f64>() <= 1.0 + 1e-7);
            if let Some(&first) = top.first() {
                assert_eq!(first, greedy(&logits).unwrap());
            }
        }
    }

    #[test]
    fn select_top_breaks_ties_by_token_id_even_at_the_cutoff() {
        let ranked = select_top(&[f32::NAN, -0.0, 0.0, 0.0, -1.0, f32::NEG_INFINITY], 2);
        assert_eq!(
            ranked
                .iter()
                .map(|(t, lp)| (*t, lp.to_bits()))
                .collect::<Vec<_>>(),
            vec![(1, (-0.0f32).to_bits()), (2, 0)]
        );
        assert!(select_top(&[], 6).is_empty());
        assert!(top_logprobs(&[f32::NAN], 1).is_err());
    }

    #[test]
    fn uniform_takes_the_top_24_bits() {
        let mut a = rng(5);
        let mut b = rng(5);
        for _ in 0..1000 {
            let u = uniform(&mut a);
            let w = b.next_u64() >> 40;
            assert_eq!(u, w as f32 / (1u32 << 24) as f32);
            assert!((0.0..1.0).contains(&u));
        }
    }

    #[test]
    fn small_top_p_is_the_argmax_and_ties_break_by_index() {
        let l = [0.0f32, 3.0, 1.0, 3.0, -2.0];
        let mut r = rng(1);
        for _ in 0..200 {
            assert_eq!(sample(&l, 1.0, 1e-6, &mut r).unwrap().0, 1);
        }
        assert_eq!(sample_at(&l, 1.0, 1e-6, 1.0 - 1e-7).unwrap().0, 1);
    }

    #[test]
    fn the_draw_walks_the_kept_tokens_in_index_order() {
        // probs ~ [0.3, 0.1, 0.6]: top_p 0.8 keeps tokens 2 and 0, walked as 0, 2.
        let l = [0.3f32.ln(), 0.1f32.ln(), 0.6f32.ln()];
        assert_eq!(sample_at(&l, 1.0, 0.8, 0.0).unwrap().0, 0);
        assert_eq!(sample_at(&l, 1.0, 0.8, 0.3).unwrap().0, 0);
        assert_eq!(sample_at(&l, 1.0, 0.8, 0.34).unwrap().0, 2);
        assert_eq!(sample_at(&l, 1.0, 0.8, 1.0 - 1e-7).unwrap().0, 2);
        // top_p 1: every token, in index order.
        assert_eq!(sample_at(&l, 1.0, 1.0, 0.0).unwrap().0, 0);
        assert_eq!(sample_at(&l, 1.0, 1.0, 0.35).unwrap().0, 1);
        assert_eq!(sample_at(&l, 1.0, 1.0, 0.45).unwrap().0, 2);
        // A token whose weight underflows to 0 is never drawn, not even at u → 1.
        let cold = [0.0f32, 1.0, -1e30];
        assert_eq!(sample_at(&cold, 1e-3, 1.0, 1.0 - 1e-7).unwrap().0, 1);
        assert_eq!(sample_at(&cold, 1e-3, 1.0, 0.0).unwrap().0, 1);
    }

    #[test]
    fn top_p_restricts_to_the_nucleus() {
        // probs ~ [0.6, 0.3, 0.1]: top_p 0.8 keeps tokens 0 and 1 only.
        let l = [0.6f32.ln(), 0.3f32.ln(), 0.1f32.ln()];
        let mut r = rng(2);
        let mut seen = [0u32; 3];
        for _ in 0..4000 {
            seen[sample(&l, 1.0, 0.8, &mut r).unwrap().0 as usize] += 1;
        }
        assert_eq!(seen[2], 0);
        // Renormalized over the nucleus: token 0 has 2/3.
        let f0 = seen[0] as f64 / 4000.0;
        assert!((f0 - 2.0 / 3.0).abs() < 0.04, "{seen:?}");
    }

    #[test]
    fn full_distribution_matches_softmax() {
        let l = [0.0f32, 1.0, 2.0];
        let z: f64 = l.iter().map(|&x| (x as f64).exp()).sum();
        let mut r = rng(3);
        let n = 20000;
        let mut seen = [0u32; 3];
        for _ in 0..n {
            seen[sample(&l, 1.0, 1.0, &mut r).unwrap().0 as usize] += 1;
        }
        for i in 0..3 {
            let p = (l[i] as f64).exp() / z;
            assert!((seen[i] as f64 / n as f64 - p).abs() < 0.02, "{seen:?}");
        }
        // Low temperature concentrates on the max.
        let mut cold = 0;
        for _ in 0..1000 {
            cold += (sample(&l, 0.05, 1.0, &mut r).unwrap().0 == 2) as u32;
        }
        assert_eq!(cold, 1000);
    }

    #[test]
    fn same_seed_same_draws() {
        let l: Vec<f32> = (0..50).map(|i| ((i * 37) % 11) as f32 * 0.3).collect();
        let draw = |seed, top_p| {
            let mut r = rng(seed);
            (0..100)
                .map(|_| sample(&l, 0.8, top_p, &mut r).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(42, 0.9), draw(42, 0.9));
        assert_eq!(draw(42, 1.0), draw(42, 1.0));
        assert_ne!(draw(42, 0.9), draw(43, 0.9));
    }

    #[test]
    fn validate_params() {
        assert!(validate(&params()).is_ok());
        assert!(
            validate(&SamplingParams {
                top_logprobs: 1,
                ..params()
            })
            .is_ok()
        );
        assert!(
            validate(&SamplingParams {
                top_logprobs: MAX_TOP_LOGPROBS,
                logprobs: true,
                ..params()
            })
            .is_ok()
        );
        let bad = [
            SamplingParams {
                temperature: -1.0,
                ..params()
            },
            SamplingParams {
                temperature: f32::NAN,
                ..params()
            },
            SamplingParams {
                top_p: 0.0,
                ..params()
            },
            SamplingParams {
                top_p: 1.5,
                ..params()
            },
            SamplingParams {
                max_tokens: 0,
                ..params()
            },
            SamplingParams {
                top_logprobs: 2,
                ..params()
            },
            SamplingParams {
                top_logprobs: MAX_TOP_LOGPROBS + 1,
                logprobs: true,
                ..params()
            },
        ];
        for p in bad {
            assert!(validate(&p).is_err(), "{p:?}");
        }
    }
}
