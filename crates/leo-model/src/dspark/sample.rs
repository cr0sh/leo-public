//! Speculative sampling math on the GPU (fused): the sampling distribution of logits, an inverse-CDF draw,
//! and the accept / residual rule of a verify block. Lazy, replicated on every rank: the inputs (the gathered rows,
//! the drafts, the host's uniforms) are bit-identical across ranks, and so are the outputs (the sampler kernel's
//! sums run in a fixed order, `kernels::sampler`).
//!
//! - [`probs_rows`]: plain sampling's distribution (`leo_engine::sampling::sample_at`): `softmax(logits / T)` restricted
//!   to the top-p nucleus, in f32. The nucleus is the smallest prefix, by probability descending and index
//!   ascending on ties, whose mass reaches `top_p · total`, found by selection (no sort of the row).
//!   Each row has its own temperature and top_p, and its finite flag. The docs write `probs(logits, T, top_p)` for the
//!   distribution of one row.
//! - The draw: the token at a uniform's place in the cumulative weights, in index order (plain's walk).
//! - [`pick_token`] / [`pick_token_rows`]: the draw from `probs` in one call (the activation rows, plain decode).
//! - [`spec_accept`]: draft j is accepted iff `a_j · q_j(x_j) < p_j(x_j)`; m = the leading accepts; the token at m
//!   is drawn from the residual `max(0, p_m − q_m)` (from `p_m` when that is all zero), or from `p_K` when every
//!   draft is accepted. The emitted tokens `x_0 … x_{m−1}, c_m` are then distributed as plain sampling's, up to f32
//!   rounding (Leviathan et al. 2023, Chen et al. 2023). A verify runs it for all its sampled streams at once, each
//!   with its own K (`verify::sampled_heads`).
//! - [`uniform`]: one host uniform per `next_u64` of the request's RNG.
//! - Tests only: `probs` (one temperature and top_p for every row), `draw` (from weights written out) and `pick` (the
//!   token with its distribution), the reference of what the kernels do in place.
//!
//! The functions without `_rows` take optional leading batch axes; the cycle uses none, the statistical tests use one.

use anyhow::{Result, anyhow, ensure};
use leo_mlx::{Array, Dtype, ops};
use rand_core::Rng;

use crate::kernels::sampler::{self, Drafts};

fn scalar(v: f32) -> Array {
    Array::from_slice(&[v], &[])
}

/// A uniform in `[0, 1)` with 24 random bits (exact in f32): the top 24 bits of one `next_u64`.
pub fn uniform<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    (rng.next_u64() >> 40) as f32 * (1.0 / (1u32 << 24) as f32)
}

/// [`probs_rows`]' distributions of logits f32 [.., V], every row at `temperature` and `top_p`: f32 [.., V]. A row with
/// a non-finite logit is all NaN.
#[cfg(test)]
pub(crate) fn probs(logits: &Array, temperature: f32, top_p: f32) -> Result<Array> {
    let (rows, _) = as_rows(logits, temperature, top_p)?;
    let (p, _) = sampler::sample_rows(&rows, temperature, top_p, None, true)?;
    ops::reshape(
        &p.ok_or_else(|| anyhow!("probs: no output"))?,
        &logits.shape(),
    )
}

/// The sampling distributions of logits f32 [N, V], each row at its own (temperature (> 0, finite), top_p (in (0, 1])):
/// p f32 [N, V], zero outside the nucleus, each row summing to 1 (up to rounding), and the rows' finite flags i32 [N] (1
/// iff all the row's logits are finite; its p is all NaN otherwise). Lazy. A row's outputs do not depend on the others.
///
/// e = exp((x − max) / T). With `top_p < 1` an entry is kept iff the mass before it, in the order e descending and
/// index ascending, is below `top_p · Σe`: plain's smallest prefix reaching `top_p · total`, ties at the boundary
/// broken by index (the cutoff by selection, `kernels::sampler`). Then the kept entries are normalized.
pub fn probs_rows(logits: &Array, params: &[(f32, f32)]) -> Result<(Array, Array)> {
    let mut values = Vec::with_capacity(params.len() * 2);
    for &(temperature, top_p) in params {
        check_params(temperature, top_p)?;
        values.extend([temperature, top_p]);
    }
    sampler::probs_rows(logits, &values)
}

fn check_params(temperature: f32, top_p: f32) -> Result<()> {
    ensure!(
        temperature.is_finite() && temperature > 0.0,
        "temperature {temperature}, expected finite and > 0"
    );
    ensure!(
        top_p > 0.0 && top_p <= 1.0,
        "top_p {top_p}, expected in (0, 1]"
    );
    Ok(())
}

/// Checks the sampling parameters and logits f32 [.., V]; returns the logits as rows [R, V] and the leading axes.
fn as_rows(logits: &Array, temperature: f32, top_p: f32) -> Result<(Array, Vec<i32>)> {
    let s = logits.shape();
    ensure!(
        logits.dtype() == Dtype::F32 && !s.is_empty() && s[s.len() - 1] >= 1,
        "probs of {:?} {s:?}, expected f32 [.., V]",
        logits.dtype()
    );
    check_params(temperature, top_p)?;
    let lead = s[..s.len() - 1].to_vec();
    let r = lead.iter().product::<i32>();
    Ok((ops::reshape(logits, &[r, s[s.len() - 1]])?, lead))
}

/// Uniforms f32 [..] for rows of leading axes `lead`, as [R].
fn u_rows(u: &Array, lead: &[i32], what: &str) -> Result<Array> {
    ensure!(
        u.dtype() == Dtype::F32 && u.shape() == lead,
        "{what} at uniforms {:?} {:?}, expected f32 {lead:?}",
        u.dtype(),
        u.shape()
    );
    ops::reshape(u, &[lead.iter().product::<i32>()])
}

/// Draws from weights f32 [.., V] (≥ 0, not normalized) at uniforms f32 [..] in `[0, 1)`: i32 [..], lazy.
///
/// The token is the first index whose inclusive cumulative weight exceeds `u · Σw` (Σw = the last cumulative
/// weight), in index order, as plain's walk. Only positive weights are candidates, and when rounding leaves none
/// (u → 1) the last positive weight is taken, so a zero-weight token is never drawn. An all-zero row draws 0. The
/// cumulative sums run in the sampler kernel's fixed order (`kernels::sampler`), so `draw(q, u)` of [`pick`]'s q
/// is its token exactly. The tests' reference of the draws the kernels make in place. The measurement of the policy
/// draws with it too (`probe::spec_policy`).
pub(crate) fn draw(w: &Array, u: &Array) -> Result<Array> {
    let s = w.shape();
    ensure!(
        w.dtype() == Dtype::F32 && !s.is_empty() && s[s.len() - 1] >= 1,
        "draw from {:?} {s:?}, expected f32 [.., V]",
        w.dtype()
    );
    let lead = &s[..s.len() - 1];
    let u = u_rows(u, lead, "draw")?;
    let r = lead.iter().product::<i32>();
    let w = ops::reshape(w, &[r, s[s.len() - 1]])?;
    ops::reshape(&sampler::draw_rows(&w, &u)?, lead)
}

/// A sampled pick of logits f32 [.., V] at uniforms f32 [..]: (token i32 [..] = `draw(q, u)`, q f32 [.., V] =
/// [`probs`]`(logits, temperature, top_p)`), lazy, in one call. The token is drawn from the returned q exactly.
#[cfg(test)]
pub(crate) fn pick(
    logits: &Array,
    temperature: f32,
    top_p: f32,
    u: &Array,
) -> Result<(Array, Array)> {
    let (rows, lead) = as_rows(logits, temperature, top_p)?;
    let u = u_rows(u, &lead, "pick")?;
    let (p, t) = sampler::sample_rows(&rows, temperature, top_p, Some(&u), true)?;
    let (p, t) = p.zip(t).ok_or_else(|| anyhow!("pick: no output"))?;
    Ok((ops::reshape(&t, &lead)?, ops::reshape(&p, &logits.shape())?))
}

/// A token per row of logits f32 [.., V] at uniforms f32 [..], drawn from `probs(logits, temperature, top_p)` in index
/// order (the activation rows, plain sampled decode): i32 [..], lazy; the distribution is not written. The token is the
/// first index whose inclusive cumulative weight exceeds `u · Σw`. A row with a non-finite logit draws 0 (check
/// [`finite`]).
pub fn pick_token(logits: &Array, temperature: f32, top_p: f32, u: &Array) -> Result<Array> {
    let (rows, lead) = as_rows(logits, temperature, top_p)?;
    let u = u_rows(u, &lead, "pick_token")?;
    let (_, t) = sampler::sample_rows(&rows, temperature, top_p, Some(&u), false)?;
    ops::reshape(&t.ok_or_else(|| anyhow!("pick_token: no output"))?, &lead)
}

/// Pick one token per row of f32 [B, V], using each row's (temperature, top_p) and uniform f32 [B]. Temperature
/// zero selects the row argmax. Lazy i32 [B].
pub fn pick_token_rows(logits: &Array, params: &[(f32, f32)], u: &Array) -> Result<Array> {
    let shape = logits.shape();
    ensure!(
        logits.dtype() == Dtype::F32 && shape.len() == 2 && shape[0] > 0 && shape[1] > 0,
        "pick_token_rows: expected f32 [B, V]"
    );
    ensure!(
        params.len() == shape[0] as usize,
        "pick_token_rows: parameter count"
    );
    ensure!(
        u.dtype() == Dtype::F32 && u.shape() == [shape[0]],
        "pick_token_rows: expected uniforms f32 [B]"
    );
    let mut values = Vec::with_capacity(params.len() * 2);
    let mut greedy = Vec::with_capacity(params.len());
    for &(t, p) in params {
        ensure!(
            t.is_finite() && t >= 0.0,
            "temperature {t}, expected finite and >= 0"
        );
        ensure!(p > 0.0 && p <= 1.0, "top_p {p}, expected in (0, 1]");
        greedy.push(t == 0.0);
        values.extend([if t == 0.0 { 1.0 } else { t }, p]);
    }
    if greedy.iter().all(|&g| g) {
        return ops::astype(&ops::argmax(logits, -1, false)?, Dtype::I32);
    }
    let (_, tok) = sampler::sample_rows_params(logits, &values, Some(u), false)?;
    let tok = tok.ok_or_else(|| anyhow!("pick_token_rows: no output"))?;
    if greedy.iter().any(|&g| g) {
        let mask: Vec<i32> = greedy.iter().map(|&g| i32::from(g)).collect();
        let mask = Array::from_slice(&mask, &[shape[0]]);
        let argmax = ops::astype(&ops::argmax(logits, -1, false)?, Dtype::I32)?;
        ops::where_(
            &ops::equal(&mask, &Array::from_slice(&[1i32], &[]))?,
            &argmax,
            &tok,
        )
    } else {
        Ok(tok)
    }
}

/// 1 iff every element of `x` is finite: i32 [1], lazy (`x * 0.0` is `±0.0` for finite `x` and `NaN` for `±inf` or
/// `NaN`; summing those never overflows f32 and equals `0.0` iff every element was finite).
pub fn finite(x: &Array) -> Result<Array> {
    let axes: Vec<i32> = (0..x.shape().len() as i32).collect();
    let s = ops::sum(&ops::multiply(x, &scalar(0.0))?, &axes, false)?;
    ops::reshape(
        &ops::astype(&ops::equal(&s, &scalar(0.0))?, Dtype::I32)?,
        &[1],
    )
}

/// The accept / residual rule of a verify block, in the greedy packet's layout (`verify::head::accept`).
///
/// Inputs: the target's distributions `p` f32 [.., R, V] (R = K + 1, [`probs_rows`] of the verify rows), the draft's
/// `q` f32 [.., K, V] (the distributions the drafts were drawn from; one-hot rows for a context copy), the drafts
/// [.., K] (i32 or u32), the accept uniforms `a` f32 [.., K], the residual / bonus uniform `v` f32 [..], and the rows'
/// `finite` flags i32 [.., R] (0 or 1, from [`probs_rows`]).
///
/// Returns (packet i32 [.., 2 + R + K] = [m, targets (R), drafts (K), 1 iff every row is finite], m i32 [.., 1], anchor
/// u32 [.., 1]), lazy. accept_j = `a_j · q_j(x_j) < p_j(x_j)`; m = the leading accepts; c =
/// `draw(max(0, p_m − q_m), v)` when m < K (`p_m` when that residual is all zero), or `draw(p_K, v)` when m = K;
/// targets_j = x_j for j < m and c for j ≥ m, so `targets[..=m]` = the drafts before m and c; anchor = c = targets_m.
pub fn spec_accept(
    p: &Array,
    q: &Array,
    drafts: &Array,
    a: &Array,
    v: &Array,
    finite: &Array,
) -> Result<(Array, Array, Array)> {
    let (ps, qs, ds) = (p.shape(), q.shape(), drafts.shape());
    let n = ps.len();
    ensure!(
        n >= 2 && qs.len() == n && ps[n - 2] >= 2,
        "spec_accept: p {ps:?}, q {qs:?}, expected [.., K + 1, V] and [.., K, V], K >= 1"
    );
    let lead = &ps[..n - 2];
    let (k, vocab) = (ps[n - 2] - 1, ps[n - 1]);
    let mut want_q = lead.to_vec();
    want_q.extend([k, vocab]);
    let mut want_d = lead.to_vec();
    want_d.push(k);
    ensure!(
        qs == want_q && ds == want_d && a.shape() == want_d && v.shape() == lead,
        "spec_accept: p {ps:?}, q {qs:?}, drafts {ds:?}, a {:?}, v {:?}, expected q {want_q:?}, \
         drafts and a {want_d:?}, v {lead:?}",
        a.shape(),
        v.shape()
    );
    ensure!(
        finite.shape() == ps[..n - 1],
        "spec_accept: finite {:?}, expected {:?}",
        finite.shape(),
        &ps[..n - 1]
    );
    let b = lead.iter().product::<i32>();
    let out = sampler::accept_rows(
        &ops::reshape(p, &[b * (k + 1), vocab])?,
        &ops::reshape(finite, &[b * (k + 1)])?,
        Some(&Drafts {
            q: ops::reshape(q, &[b * k, vocab])?,
            tokens: ops::reshape(drafts, &[b * k])?,
            accept: ops::reshape(a, &[b * k])?,
        }),
        &ops::reshape(v, &[b])?,
        &vec![k; b as usize],
    )?;
    let shape = |last: i32| [lead, &[last]].concat();
    Ok((
        ops::reshape(&out.packets, &shape(2 * k + 3))?,
        ops::reshape(&out.accepted, &shape(1))?,
        ops::reshape(&out.anchors, &shape(1))?,
    ))
}

#[cfg(test)]
pub(crate) mod tests;
