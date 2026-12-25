//! Scoring helpers on synthetic data and the reduced model (one Mac, Identity).

use leo_model::Cache;
use leo_model::fixtures::bundle;
use leo_rank::bench::stats;
use leo_rank::scoring::{
    cross_rank_digest, first_divergence, greedy, logprob_stats, teacher_force,
};
use sha2::{Digest, Sha256};

#[test]
fn logprob_stats_by_hand() {
    let reference = [-1.0f32, -0.5, -2.0, -0.25];
    let leo = [-1.0f32, -0.75, -1.5, -0.25];
    let s = logprob_stats(&leo, &reference).unwrap();
    assert_eq!(s.n, 4);
    assert!((s.mean_abs_dlp - 0.75 / 4.0).abs() < 1e-12);
    assert!((s.max_abs_dlp - 0.5).abs() < 1e-12);
    assert!((s.nll_ref - 3.75 / 4.0).abs() < 1e-12);
    assert!((s.nll_leo - 3.5 / 4.0).abs() < 1e-12);
    assert!((s.delta_nll - -0.0625).abs() < 1e-12);
    assert_eq!(s.bits_equal_frac, 0.5);

    // Within the gate: a tiny shift in one token.
    let mut close = reference;
    close[1] += 0.004;
    let s = logprob_stats(&close, &reference).unwrap();
    assert!((s.mean_abs_dlp - 0.001).abs() < 1e-8);
    assert_eq!(s.bits_equal_frac, 0.75);

    // Equal: zero deltas, all bits equal.
    let s = logprob_stats(&reference, &reference).unwrap();
    assert_eq!(
        (s.mean_abs_dlp, s.max_abs_dlp, s.delta_nll),
        (0.0, 0.0, 0.0)
    );
    assert_eq!(s.bits_equal_frac, 1.0);

    // -0.0 and 0.0 differ in bits but not in value.
    let s = logprob_stats(&[-0.0], &[0.0]).unwrap();
    assert_eq!((s.mean_abs_dlp, s.bits_equal_frac), (0.0, 0.0));

    // A NaN fails the gate.
    let s = logprob_stats(&[f32::NAN, -1.0], &[-1.0, -1.0]).unwrap();
    assert!(s.mean_abs_dlp.is_nan() && s.max_abs_dlp.is_nan());
    assert!(s.delta_nll.is_nan());

    assert!(logprob_stats(&[], &[]).is_none());
}

#[test]
fn first_divergence_cases() {
    assert_eq!(first_divergence(&[1, 2, 3], &[1, 2, 3]), None);
    assert_eq!(first_divergence(&[1, 2, 3], &[1, 9, 3]), Some(1));
    assert_eq!(first_divergence(&[7], &[8]), Some(0));
    assert_eq!(first_divergence(&[1, 2], &[1, 2, 3]), Some(2));
    assert_eq!(first_divergence(&[], &[]), None);
}

#[test]
fn cross_rank_digest_bytes() {
    let cache: [u8; 32] = std::array::from_fn(|i| i as u8);
    let tokens = [1u32, 0x0102_0304];
    let lps = [-0.5f32, 1.0];
    let mut want = cache.to_vec();
    want.extend_from_slice(&[1, 0, 0, 0, 4, 3, 2, 1]);
    want.extend_from_slice(&(-0.5f32).to_bits().to_le_bytes());
    want.extend_from_slice(&[0, 0, 0x80, 0x3f]);
    let want: [u8; 32] = Sha256::digest(&want).into();
    assert_eq!(cross_rank_digest(&cache, &tokens, &lps), want);
    // Sign of zero, token order and the cache digest all matter.
    assert_ne!(
        cross_rank_digest(&cache, &tokens, &[-0.5, 1.0]),
        cross_rank_digest(&cache, &tokens, &[-0.5, 1.0 + f32::EPSILON])
    );
    assert_ne!(
        cross_rank_digest(&cache, &[], &[0.0]),
        cross_rank_digest(&cache, &[], &[-0.0])
    );
    assert_ne!(
        cross_rank_digest(&cache, &[1, 2], &[]),
        cross_rank_digest(&cache, &[2, 1], &[])
    );
    assert_ne!(
        cross_rank_digest(&[0; 32], &[], &[]),
        cross_rank_digest(&cache, &[], &[])
    );
}

#[test]
fn step_stats_like_numpy() {
    // numpy: percentile([1..10], 50) = 5.5, 90 -> 9.1,
    // 99 -> 9.91.
    let ms: Vec<f64> = (1..=10).rev().map(f64::from).collect();
    let s = stats(&ms).unwrap();
    assert_eq!(s.n, 10);
    assert!((s.p50 - 5.5).abs() < 1e-12);
    assert!((s.p90 - 9.1).abs() < 1e-12);
    assert!((s.p99 - 9.91).abs() < 1e-12);
    assert_eq!(s.max, 10.0);
    assert!((s.mean - 5.5).abs() < 1e-12);
    assert!((s.tok_s - 1000.0 / 5.5).abs() < 1e-9);
    let one = stats(&[11.0]).unwrap();
    assert_eq!((one.p50, one.p99, one.tok_s), (11.0, 11.0, 1000.0 / 11.0));
    assert!(stats(&[]).is_err());
}

/// One Mac, reduced model, rank 1 of 2 with Identity (the head's other half is zeros, so the values are not
/// the full model's): the lazy teacher-forcing loop scores the tokens the greedy loop picked with the same
/// logprob bits and ends at the same cache.
#[test]
fn teacher_force_matches_greedy() {
    let _g = leo_mlx::test::gpu_lock();
    let m = leo_model::fixtures::Weights::reduced()
        .unwrap()
        .model(1)
        .unwrap();
    let cfg = &m.cfg;
    let comm = leo_tp::Identity::new(1, 2);

    let refs = bundle("refs");
    let tokens: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(refs.file("s1/tokens.json")).unwrap())
            .unwrap();
    let first = tokens["decode_input_ids"][0].as_u64().unwrap() as u32;
    let prefill = refs.file("s1/prefill.safetensors");

    let steps = 6;
    let mut c = Cache::load(&prefill, &m).unwrap();
    let g = greedy(&m, &comm, &mut c, first, steps, cfg.eos_token_id).unwrap();
    assert_eq!(
        (g.tokens.len(), g.logprobs.len(), g.step_ms.len()),
        (steps, steps, steps)
    );
    assert!(g.step_ms.iter().all(|&t| t > 0.0));

    // Inputs = first ++ tokens (one more step than targets).
    let mut inputs = vec![first];
    inputs.extend_from_slice(&g.tokens);
    let mut b = Cache::load(&prefill, &m).unwrap();
    let lps = teacher_force(&m, &comm, &mut b, &inputs[..steps], &g.tokens).unwrap();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&lps), bits(&g.logprobs));
    assert_eq!(b.digest(), c.digest());

    // The extra step without a target still advances the cache.
    let mut b2 = Cache::load(&prefill, &m).unwrap();
    let lps2 = teacher_force(&m, &comm, &mut b2, &inputs, &g.tokens[..steps - 1]).unwrap();
    assert_eq!(bits(&lps2), bits(&g.logprobs[..steps - 1]));
    assert_eq!(b2.layers[0].offset, c.layers[0].offset + 1);
    assert!(teacher_force(&m, &comm, &mut b2, &inputs[..1], &g.tokens[..2]).is_err());
}
