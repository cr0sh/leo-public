//! Shared teacher forcing, greedy decoding, logprob statistics and rank checks.

use std::time::Instant;

use anyhow::{Result, ensure};
use leo_mlx::{Array, async_eval, eval, ops};
use leo_model::{Cache, Model};
use leo_tp::Collective;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::rank::{GpuLogits, greedy_lookahead};

pub const REFS_LOCK: &str = include_str!("../../../tests/refs.lock");

/// Leo's logprobs against the reference's, over the same tokens.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LogprobStats {
    pub n: usize,
    pub mean_abs_dlp: f64,
    pub max_abs_dlp: f64,
    /// `−mean(leo)`.
    pub nll_leo: f64,
    /// `−mean(reference)`.
    pub nll_ref: f64,
    /// `nll_leo − nll_ref`.
    pub delta_nll: f64,
    /// Fraction of logprobs with equal f32 bits.
    pub bits_equal_frac: f64,
}

/// [`LogprobStats`] of `leo` against `reference` (equal lengths); None when empty. A NaN in `leo` makes the means
/// NaN (and the gate fail).
pub fn logprob_stats(leo: &[f32], reference: &[f32]) -> Option<LogprobStats> {
    assert_eq!(leo.len(), reference.len(), "logprob_stats: lengths differ");
    let n = leo.len();
    if n == 0 {
        return None;
    }
    let (mut abs, mut max, mut sl, mut sk, mut eq) = (0f64, 0f64, 0f64, 0f64, 0usize);
    for (&a, &b) in leo.iter().zip(reference) {
        let d = (f64::from(a) - f64::from(b)).abs();
        abs += d;
        // NaN sticks (f64::max would drop it).
        max = if d.is_nan() || d > max { d } else { max };
        sl += f64::from(a);
        sk += f64::from(b);
        eq += usize::from(a.to_bits() == b.to_bits());
    }
    let nf = n as f64;
    let (nll_leo, nll_ref) = (-sl / nf, -sk / nf);
    Some(LogprobStats {
        n,
        mean_abs_dlp: abs / nf,
        max_abs_dlp: max,
        nll_leo,
        nll_ref,
        delta_nll: nll_leo - nll_ref,
        bits_equal_frac: eq as f64 / nf,
    })
}
/// The first index where `a` and `b` differ; the shorter length when one is a prefix of the other; None when
/// equal.
pub fn first_divergence(a: &[u32], b: &[u32]) -> Option<usize> {
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(i) => Some(i),
        None if a.len() == b.len() => None,
        None => Some(a.len().min(b.len())),
    }
}

/// What both ranks must agree on after a decode: `sha256(cache digest ‖ token ids (u32 LE) ‖ logprob f32 bits
/// (LE))`.
pub fn cross_rank_digest(cache: &[u8; 32], tokens: &[u32], logprobs: &[f32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(cache);
    for t in tokens {
        h.update(t.to_le_bytes());
    }
    for l in logprobs {
        h.update(l.to_bits().to_le_bytes());
    }
    h.finalize().into()
}

/// Speculative cross-rank digest: [`cross_rank_digest`] with every cycle's (R, accepted) after the logprobs (u64 LE).
pub fn spec_digest(
    cache: &[u8; 32],
    tokens: &[u32],
    logprobs: &[f32],
    cycles: &[(usize, usize)],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(cross_rank_digest(cache, tokens, logprobs));
    for &(r, m) in cycles {
        h.update((r as u64).to_le_bytes());
        h.update((m as u64).to_le_bytes());
    }
    h.finalize().into()
}

/// Decode `inputs` in order from `cache`. For step `k < targets.len()` it keeps the logprob of
/// `targets[k]` lazily and `async_eval`s it; the forced tokens are known, so the host does not wait for a step
/// before building the next (it waits for step `k − 1` after queueing step `k`, which keeps one step in flight
/// and the queue bounded). Returns the logprobs of the targets.
pub fn teacher_force(
    model: &Model,
    comm: &dyn Collective,
    cache: &mut Cache,
    inputs: &[u32],
    targets: &[u32],
) -> Result<Vec<f32>> {
    ensure!(
        targets.len() <= inputs.len(),
        "{} targets for {} inputs",
        targets.len(),
        inputs.len()
    );
    let mut lps: Vec<Array> = Vec::with_capacity(targets.len());
    let mut prev: Option<Array> = None;
    for (k, &tok) in inputs.iter().enumerate() {
        let logits = GpuLogits(model.decode(tok, cache, comm)?.0);
        let out = match targets.get(k) {
            Some(&t) => {
                let lp = logits.logprob_of(t)?;
                lps.push(lp.clone());
                lp
            }
            None => logits.0,
        };
        async_eval(&[&out])?;
        if let Some(p) = prev.replace(out) {
            eval(&[&p])?;
        }
    }
    if let Some(p) = prev {
        eval(&[&p])?;
    }
    comm.check()?;
    lps.iter()
        .map(|a| Ok(a.to_vec::<f32>()?[0]))
        .collect::<Result<_>>()
}

/// Teacher forcing through the verify: [`teacher_force`]'s inputs and targets in blocks of `rows` inputs
/// (`Model::verify` of the block's first input and the rest as drafts, logit biases none, every row kept:
/// `rollback(K)` is a no-op), the logprob of each target from the block's rows; a last block of one input is a
/// decode step. One block in flight, as `teacher_force`. Returns the logprobs of the targets.
pub fn verify_force(
    model: &Model,
    comm: &dyn Collective,
    cache: &mut Cache,
    inputs: &[u32],
    targets: &[u32],
    rows: usize,
) -> Result<Vec<f32>> {
    ensure!(rows >= 2, "verify blocks of {rows} rows (want >= 2)");
    ensure!(
        targets.len() <= inputs.len(),
        "{} targets for {} inputs",
        targets.len(),
        inputs.len()
    );
    let mut lps: Vec<Array> = Vec::new();
    let mut prev: Option<Array> = None;
    let mut s = 0;
    while s < inputs.len() {
        let w = rows.min(inputs.len() - s);
        let scored = targets.len().saturating_sub(s).min(w);
        let out = if w == 1 {
            let logits = GpuLogits(model.decode(inputs[s], cache, comm)?.0);
            match targets.get(s) {
                Some(&t) => ops::reshape(&logits.logprob_of(t)?, &[1])?,
                None => logits.0,
            }
        } else {
            let ids = &inputs[s..s + w];
            let (out, stash) = model.verify(
                &Array::from_slice(&ids[..1], &[1]),
                &Array::from_slice(&ids[1..], &[w as i32 - 1]),
                &[],
                cache,
                comm,
            )?;
            model.rollback(cache, stash, w - 1)?;
            if scored == 0 {
                out.packet
            } else {
                let v = out.logprobs.shape()[1];
                let rows_lp = ops::slice(&out.logprobs, &[0, 0], &[scored as i32, v], &[1, 1])?;
                let t: Vec<i32> = targets[s..s + scored]
                    .iter()
                    .map(|&t| i32::try_from(t))
                    .collect::<std::result::Result<_, _>>()?;
                let idx = Array::from_slice(&t, &[scored as i32, 1]);
                ops::reshape(&ops::take_along_axis(&rows_lp, &idx, 1)?, &[scored as i32])?
            }
        };
        if scored > 0 {
            lps.push(out.clone());
        }
        async_eval(&[&out])?;
        if let Some(p) = prev.replace(out) {
            eval(&[&p])?;
        }
        s += w;
    }
    if let Some(p) = prev {
        eval(&[&p])?;
    }
    comm.check()?;
    let mut v = Vec::with_capacity(targets.len());
    for a in &lps {
        v.extend(a.to_vec::<f32>()?);
    }
    ensure!(
        v.len() == targets.len(),
        "{} logprobs for {} targets",
        v.len(),
        targets.len()
    );
    Ok(v)
}

/// Greedy tokens, their (unbiased) logprobs and each step's wall time.
pub struct Greedy {
    pub tokens: Vec<u32>,
    pub logprobs: Vec<f32>,
    /// Step k's wall time in ms: from the read-back of token k − 1 (or the loop's start) to that of token k.
    pub step_ms: Vec<f64>,
}

/// As in timed bench runs: pick with an EOS bias and feed the token on, with the one-step
/// lookahead ([`greedy_lookahead`]); the step times are the gaps between tokens on the host.
pub fn greedy(
    model: &Model,
    comm: &dyn Collective,
    cache: &mut Cache,
    first: u32,
    steps: usize,
    eos: u32,
) -> Result<Greedy> {
    let mut g = Greedy {
        tokens: Vec::with_capacity(steps),
        logprobs: Vec::with_capacity(steps),
        step_ms: Vec::with_capacity(steps),
    };
    let mut last = Instant::now();
    greedy_lookahead(model, comm, cache, first, steps, Some(eos), |t, lp| {
        let now = Instant::now();
        g.step_ms.push((now - last).as_secs_f64() * 1e3);
        last = now;
        g.tokens.push(t);
        g.logprobs.push(lp);
        true
    })?;
    Ok(g)
}
