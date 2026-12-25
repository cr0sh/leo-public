//! The batched step's compressor and indexer: layer `l`'s `token_step` for the B sequences at once, each on its own
//! cache at its own position, with the same outputs, cache slots 2-5 and token states as B calls of `token_step`
//! (bit for bit, `tests`).
//!
//! What runs once over the rows and what stays per sequence:
//! - every GEMV (the compressor's wkv / wgate, the index key's wk, the head weights) runs as one batched GEMV,
//!   `W @ x` with x [rows, K, 1]: the same GEMV kernel and tiling as one row alone, so each row's sums are its own
//!   (`x @ W.T` with x [rows, K] would pick a matmul kernel and round them differently);
//! - the norms, RoPE, packing and fp4 act-quant are row by row, so they run over all rows at once;
//! - the compressor's pending rows (slots 4-5) and its group phase are per sequence; the sequences whose token
//!   completes a group pool together (a softmax and sum over each group's own rows);
//! - the index query: one `each_row` projection of the B rows (the one-row projection's bits);
//! - the scores: per sequence (each against its own keys, all of them or its candidates);
//! - the selection: one `index_select` over the B rows' scores padded with -inf to the widest row (candidate ids
//!   padded with -1), of `min(topk, widest)`; row b keeps its last `min(topk, n_b)` ids. The kernel writes the
//!   unselected count's -1s first, then the selected ids in position order, and padding only adds -inf scores past
//!   a row's own, so these are row b's ids alone. A row past one scores chunk (`CHUNK_KEYS` keys) selects alone; a
//!   row of at most `index_topk` keys selects all of them, so its ids are known without its scores
//!   (`all_selected`), and a step whose every row is so runs neither the index queries, the weights nor the scores;
//! - the candidate source layer's blocks (`tile_topk` with its latest-key rule): per sequence.

use anyhow::{Context, Result, bail, ensure};
use leo_mlx::{Array, Dtype, ops, tap};

use crate::Cache;
use crate::Model;
use crate::decode::index::{
    CHUNK_KEYS, RopeRow, Selection, expand_candidates, full_select, known_selection, kv_row, norm,
    prefix, scalar_f32, valid_sorted,
};
use crate::dspark::verify::index::{
    CompressorRows, TokenStep, finish_query, key_weights, layer_spec, reuses_parts, weights32,
    with_pending,
};
use crate::kernels::dspark_verify::VerifyKernels;
use crate::kernels::dspark_verify::attn::cos_sin_at;
use crate::kernels::index::{PackMode, TileSelect};

/// `token_step` of layer `l` (ratio > 0, a kv or index source) for the B rows x bf16 [B, dim] (the attention mix's
/// normed rows) and qr bf16 [B, q_lora] (attn_mid's), row b of `caches[b]` at its layer `l` offset with token state
/// `steps[b]`. Updates slots 2-5 of each cache's layer `l` and `steps`; returns each row's (compressed rows u8
/// [1, n_b, 288], selected ids i32 [1, 1, C_b]).
pub(crate) fn step(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    x: &Array,
    qr: &Array,
    caches: &mut [&mut Cache],
    steps: &mut [TokenStep],
) -> Result<Vec<(Array, Array)>> {
    Ok(step_projected(m, k, l, x, qr, caches, steps)?.0)
}

/// [`step`], with each row's compressor projections (kv, gate) f32 [1, 1, head_dim] on a ratio > 1 kv source (as
/// `token_step` returns them, for a verify's rollback state; None on any other layer).
#[allow(clippy::type_complexity)]
pub(crate) fn step_projected(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    x: &Array,
    qr: &Array,
    caches: &mut [&mut Cache],
    steps: &mut [TokenStep],
) -> Result<(Vec<(Array, Array)>, Vec<Option<CompressorRows>>)> {
    let spec = layer_spec(&m.cfg, l)?;
    let (st, ratio) = (&m.index, spec.ratio);
    ensure!(
        ratio > 0 && !reuses_parts(&spec),
        "layer {l}: no compressor or indexer"
    );
    let b = caches.len();
    let bi = i32::try_from(b)?;
    ensure!(
        steps.len() == b && x.shape()[0] == bi && qr.shape()[0] == bi,
        "layer {l}: {} x rows, {} qr rows, {b} caches, {} token states",
        x.shape()[0],
        qr.shape()[0],
        steps.len()
    );
    let positions = caches
        .iter()
        .map(|c| Ok(u32::try_from(c.layers[l].offset)?))
        .collect::<Result<Vec<u32>>>()?;
    let w = &m.layers[l].attn;
    let eps = st.cfg.norm_eps;
    tap::role("compressor");
    // the rows whose token completes a group, and their latents bf16 [E, 1, head_dim]
    let (emitted, projected) = if spec.kv_source {
        compress(m, l, ratio, x, &positions, caches, steps)?
    } else {
        (None, vec![None; b])
    };
    // the emitted rows' RoPE (cos, sin) f32 [E, rope_dim / 2] at pos / ratio * ratio
    let emitted = match emitted {
        Some((rows, latents)) => {
            let at: Vec<usize> = rows
                .iter()
                .map(|&j| (positions[j] / ratio * ratio) as usize)
                .collect();
            let rope = cos_sin_at(&st.rope, &at)?;
            Some((rows, latents, rope))
        }
        None => None,
    };
    if let Some(selection) = spec.selection {
        let iw = w
            .indexer
            .as_ref()
            .with_context(|| format!("layer {l}: index source without an indexer"))?;
        tap::role("index keys");
        if let Some(kw) = key_weights(iw)? {
            // the emitted rows' index keys u8 [1, E, 68]: pack(rope(k_norm(wk(latent))))
            let keys = match &emitted {
                Some((_, lat, (cos, sin))) => {
                    let key = norm(&gemv(kw.wk, lat)?, kw.k_norm, eps)?;
                    let key = st.kernels.rope.call(&flat(&key)?, cos, sin)?;
                    Some(st.kernels.pack.call(&key, PackMode::IndexKey)?)
                }
                None => None,
            };
            let mut e = 0;
            for (j, ((cache, step), &pos)) in caches
                .iter_mut()
                .zip(steps.iter_mut())
                .zip(&positions)
                .enumerate()
            {
                let c = &mut cache.layers[l];
                let first = i32::try_from(pos / ratio)?;
                step.index_k = Some(match (&emitted, &keys) {
                    (Some((rows, _, _)), Some(keys)) if rows.get(e) == Some(&j) => {
                        e += 1;
                        c.index_k
                            .append(&row(keys, i32::try_from(e - 1)?)?, first)?
                    }
                    _ => prefix(c.index_k.view(), first, "index keys")?,
                });
            }
        }
        let keys = steps
            .iter()
            .map(|s| {
                s.index_k
                    .clone()
                    .context("index-source layer without index keys from a kv-source layer")
            })
            .collect::<Result<Vec<_>>>()?;
        let known = all_selected(m, selection, &keys, &positions, ratio, steps)?;
        let ids = if known.iter().all(Option::is_some) {
            known.into_iter().flatten().collect()
        } else {
            tap::role("index query");
            let q = queries(m, k, &iw.wq_b, qr, &positions)?;
            let weights = head_weights(m, &iw.weights_proj, x)?;
            select(
                m, l, selection, &q, &weights, &keys, &positions, ratio, steps, known,
            )?
        };
        for (step, ids) in steps.iter_mut().zip(ids) {
            step.idx = Some(ids);
        }
    }
    if let Some((rows, lat, (cos, sin))) = &emitted {
        tap::role("kv rows");
        // the emitted rows' packed slot-2 rows u8 [1, E, 288]
        let packed = kv_row(&st.kernels, &flat(lat)?, &RopeRow { cos, sin })?;
        for (e, &j) in rows.iter().enumerate() {
            let first = i32::try_from(positions[j] / ratio)?;
            let kv = caches[j].layers[l]
                .kv
                .append(&row(&packed, i32::try_from(e)?)?, first)?;
            steps[j].kv = Some(kv);
        }
    }
    let parts = steps
        .iter()
        .map(|s| match (&s.kv, &s.idx) {
            (Some(kv), Some(idx)) => Ok((kv.clone(), idx.clone())),
            _ => bail!("layer {l} before the step's first kv-source and index-source layers"),
        })
        .collect::<Result<_>>()?;
    Ok((parts, projected))
}

/// `token_step`'s compressor for the B rows x bf16 [B, dim]: updates each sequence's slots 4-5 and sets
/// `steps[b].kv` to its slot 2 before this token. Returns the rows whose token completes a group (ascending) and
/// their normed latents bf16 [E, 1, head_dim], None when no row does; and on a ratio > 1 layer each row's
/// projections (kv, gate) f32 [1, 1, head_dim].
#[allow(clippy::type_complexity)]
fn compress(
    m: &Model,
    l: usize,
    ratio: u32,
    x: &Array,
    positions: &[u32],
    caches: &mut [&mut Cache],
    steps: &mut [TokenStep],
) -> Result<(Option<(Vec<usize>, Array)>, Vec<Option<CompressorRows>>)> {
    let eps = m.index.cfg.norm_eps;
    let c = m.layers[l]
        .attn
        .compressor
        .as_ref()
        .with_context(|| format!("layer {l}: kv source without a compressor"))?;
    for ((cache, step), &pos) in caches.iter_mut().zip(steps.iter_mut()).zip(positions) {
        let first = i32::try_from(pos / ratio)?;
        step.kv = Some(prefix(cache.layers[l].kv.view(), first, "slot 2")?);
    }
    if ratio == 1 {
        let latents = norm(&gemv(&c.wkv, &rows3(x)?)?, &c.norm, eps)?;
        let rows = (0..positions.len()).collect();
        return Ok((Some((rows, latents)), vec![None; positions.len()]));
    }
    let (wkv32, wgate32) = weights32(l, c)?;
    let x32 = ops::astype(&rows3(x)?, Dtype::F32)?;
    let (kv, gate) = (gemv(wkv32, &x32)?, gemv(wgate32, &x32)?);
    let (mut rows, mut groups_kv, mut groups_gate) = (Vec::new(), Vec::new(), Vec::new());
    let mut projected = Vec::with_capacity(positions.len());
    for (j, (cache, &pos)) in caches.iter_mut().zip(positions).enumerate() {
        let c = &mut cache.layers[l];
        let ji = i32::try_from(j)?;
        let rem = i32::try_from(pos % ratio)?;
        let one = |a: &Array| ops::slice(a, &[ji, 0, 0], &[ji + 1, 1, a.shape()[2]], &[1, 1, 1]);
        let (own_kv, own_gate) = (one(&kv)?, one(&gate)?);
        let (all_kv, all_gate) = with_pending(c, rem, &own_kv, &own_gate)?;
        projected.push(Some((own_kv, own_gate)));
        if u32::try_from(rem)? + 1 == ratio {
            // the group is complete: pooled below; no pending rows are left
            let head = all_kv.shape()[2];
            let none = |a: &Array| {
                ops::slice(
                    a,
                    &[0, a.shape()[1], 0],
                    &[1, a.shape()[1], head],
                    &[1, 1, 1],
                )
            };
            (c.pend_kv, c.pend_gate) = (none(&all_kv)?, none(&all_gate)?);
            rows.push(j);
            groups_kv.push(all_kv);
            groups_gate.push(all_gate);
        } else {
            (c.pend_kv, c.pend_gate) = (all_kv, all_gate);
        }
    }
    if rows.is_empty() {
        return Ok((None, projected));
    }
    // `Compressor.__call__`'s pooling of each complete group [1, ratio, head_dim] (as `pool`), the E groups at once
    let (e, r) = (i32::try_from(rows.len())?, i32::try_from(ratio)?);
    let groups = |g: &[Array]| -> Result<Array> {
        let all = ops::concatenate(&g.iter().collect::<Vec<_>>(), 0)?;
        ops::reshape(&all, &[e, 1, r, -1])
    };
    // mx.softmax over a non-last axis is MLX's composite softmax, as stock ran.
    let weights = ops::softmax(&groups(&groups_gate)?, &[2], false)?;
    let pooled = ops::sum(&ops::multiply(&groups(&groups_kv)?, &weights)?, &[2], false)?;
    let latents = norm(&ops::astype(&pooled, x.dtype())?, &c.norm, eps)?;
    Ok((Some((rows, latents)), projected))
}

/// x [rows, K] as [rows, 1, K].
pub(crate) fn rows3(x: &Array) -> Result<Array> {
    ops::reshape(x, &[x.shape()[0], 1, -1])
}

/// `x @ w.T` of each row of x [rows, 1, K] with w [N, K]: [rows, 1, N], as `W @ x` with x [rows, K, 1] (one
/// batched GEMV, each row's sums as that row alone).
pub(crate) fn gemv(w: &Array, x: &Array) -> Result<Array> {
    let s = x.shape();
    ensure!(
        s.len() == 3 && s[1] == 1,
        "batched GEMV of rows {s:?}, want [rows, 1, K]"
    );
    let x = ops::reshape(x, &[s[0], s[2], 1])?;
    let y = tap::primitive("mlx_gemv", &[&x, w], |a| ops::matmul(a[1], a[0]))?;
    ops::reshape(&y, &[s[0], 1, -1])
}

/// [rows, 1, n] as [1, rows, n].
pub(crate) fn flat(a: &Array) -> Result<Array> {
    ops::reshape(a, &[1, a.shape()[0], -1])
}

/// The B index queries [1, B, heads, head_dim] bf16: the wq_b rows of qr bf16 [B, q_lora] in one `each_row` pass
/// (the one-row projection's bits), RoPE'd at each row's position and fp4 act-quantized.
fn queries(
    m: &Model,
    k: &VerifyKernels,
    wq_b: &crate::load::Proj,
    qr: &Array,
    positions: &[u32],
) -> Result<Array> {
    let st = &m.index;
    let at: Vec<usize> = positions.iter().map(|&p| p as usize).collect();
    let (cos, sin) = cos_sin_at(&st.rope, &at)?;
    let q = k.proj.each_row(qr, wq_b)?;
    finish_query(st, &ops::expand_dims(&q, &[0])?, &cos, &sin)
}

/// The B rows' head weights [1, B, heads] f32 (`index_weights`): `(weights_proj(x) * f32(head_dim^-0.5 *
/// heads^-0.5)) -> bf16 -> f32`, the GEMV batched.
pub(crate) fn head_weights(m: &Model, weights_proj: &Array, x: &Array) -> Result<Array> {
    let cfg = &m.index.cfg;
    let scale = (f64::from(cfg.head_dim).powf(-0.5) * f64::from(cfg.heads).powf(-0.5)) as f32;
    let y = ops::multiply(&flat(&gemv(weights_proj, &rows3(x)?)?)?, &scalar_f32(scale))?;
    ops::astype(&ops::astype(&y, Dtype::BF16)?, Dtype::F32)
}

/// `a[:, j:j + 1]` of a [1, B, ...] array.
fn row(a: &Array, j: i32) -> Result<Array> {
    let s = a.shape();
    let mut lo = vec![0; s.len()];
    lo[1] = j;
    let mut hi = s.clone();
    hi[1] = j + 1;
    ops::slice(a, &lo, &hi, &vec![1; s.len()])
}

/// Each row's selection when it takes every visible key, known without its scores ([`known_selection`]; None: the
/// row needs its scores); sets the candidate source layer's candidates of the rows it knows.
fn all_selected(
    m: &Model,
    selection: Selection,
    keys: &[Array],
    positions: &[u32],
    ratio: u32,
    steps: &mut [TokenStep],
) -> Result<Vec<Option<Array>>> {
    keys.iter()
        .zip(positions)
        .zip(steps.iter_mut())
        .map(|((keys, &pos), step)| {
            let known = known_selection(
                &m.index.cfg,
                selection,
                keys.shape()[1],
                pos,
                ratio,
                step.candidates.as_ref(),
            )?;
            Ok(known.map(|(ids, cand)| {
                if selection == Selection::FullWithBlocks {
                    step.candidates = cand;
                }
                ids
            }))
        })
        .collect()
}

/// The B rows' selections ids i32 [1, 1, C_b] (see the module doc): the scores per sequence, then one selection
/// over the B rows. The candidate source layer sets each `steps[b].candidates`; a candidate layer reads them. A row
/// with its ids in `known` ([`all_selected`]) takes them: the others' selection does not depend on it.
#[allow(clippy::too_many_arguments)]
fn select(
    m: &Model,
    l: usize,
    selection: Selection,
    q: &Array,
    weights: &Array,
    keys: &[Array],
    positions: &[u32],
    ratio: u32,
    steps: &mut [TokenStep],
    known: Vec<Option<Array>>,
) -> Result<Vec<Array>> {
    let st = &m.index;
    let kern = &st.kernels;
    let ratio_i = i32::try_from(ratio)?;
    let b = keys.len();
    // per row: Ok(scores [1, 1, n_b], candidate ids [1, 1, n_b]) for the batched selection, Err(ids) when alone
    let mut rows: Vec<std::result::Result<(Array, Option<Array>), Array>> = Vec::with_capacity(b);
    for (j, (((keys, &pos), step), known)) in keys
        .iter()
        .zip(positions)
        .zip(steps.iter_mut())
        .zip(known)
        .enumerate()
    {
        if let Some(ids) = known {
            rows.push(Err(ids));
            continue;
        }
        tap::role("index scores");
        let (qj, wj) = (row(q, i32::try_from(j)?)?, row(weights, i32::try_from(j)?)?);
        let pos_i = i32::try_from(pos)?;
        match selection {
            Selection::Full | Selection::FullWithBlocks => {
                let blocks = selection == Selection::FullWithBlocks;
                let width = keys.shape()[1];
                if width > CHUNK_KEYS {
                    let (ids, cand) = full_select(st, &qj, keys, &wj, pos, ratio, blocks)?;
                    if blocks {
                        step.candidates = cand;
                    }
                    rows.push(Err(ids));
                    continue;
                }
                let visible = width.min((pos_i + 1) / ratio_i);
                ensure!(
                    visible == width,
                    "layer {l}: index keys {width} past the visible {visible} at pos {pos}"
                );
                let scores = kern.scores.call(&qj, keys, &wj, pos_i, ratio_i, None, 0)?;
                if blocks {
                    let sel = TileSelect {
                        count: st
                            .cfg
                            .candidate_blocks
                            .min((width + st.cfg.block - 1) / st.cfg.block),
                        block: st.cfg.block,
                        offset: 0,
                        latest: Some((pos_i, ratio_i)),
                    };
                    tap::role("index candidates");
                    let (values, ids) = kern.tile_topk.call(&scores, &sel)?;
                    step.candidates = Some(expand_candidates(
                        &valid_sorted(&values, &ids)?,
                        st.cfg.block,
                    )?);
                }
                rows.push(Ok((scores, None)));
            }
            Selection::Candidates => {
                let cand = step
                    .candidates
                    .as_ref()
                    .context("candidate layer before the candidate source layer")?;
                let scores = kern
                    .scores
                    .call(&qj, keys, &wj, pos_i, ratio_i, Some(cand), 0)?;
                rows.push(Ok((scores, Some(cand.clone()))));
            }
        }
    }
    let batched: Vec<&(Array, Option<Array>)> =
        rows.iter().filter_map(|r| r.as_ref().ok()).collect();
    let widest = batched.iter().map(|(s, _)| s.shape()[2]).max().unwrap_or(0);
    let count = st.cfg.topk.min(widest);
    let candidates = selection == Selection::Candidates;
    let padded = |a: &Array, fill: f64, dtype: Dtype| -> Result<Array> {
        let n = a.shape()[2];
        if n == widest {
            return Ok(a.clone());
        }
        let pad = ops::full(&[1, 1, widest - n], fill, dtype)?;
        ops::concatenate(&[a, &pad], 2)
    };
    let scores = batched
        .iter()
        .map(|(s, _)| padded(s, f64::NEG_INFINITY, Dtype::F32))
        .collect::<Result<Vec<_>>>()?;
    tap::role("index select");
    let ids = if batched.is_empty() {
        None
    } else {
        let scores = ops::concatenate(&scores.iter().collect::<Vec<_>>(), 1)?;
        let cand = if candidates {
            let c = batched
                .iter()
                .map(|(_, c)| padded(c.as_ref().context("candidate row")?, -1.0, Dtype::I32))
                .collect::<Result<Vec<_>>>()?;
            Some(ops::concatenate(&c.iter().collect::<Vec<_>>(), 1)?)
        } else {
            None
        };
        Some(kern.select.call(&scores, count, cand.as_ref())?)
    };
    let mut next = 0;
    rows.into_iter()
        .map(|r| match r {
            Err(ids) => Ok(ids),
            Ok((s, _)) => {
                let all = ids.as_ref().context("batched selection")?;
                let keep = st.cfg.topk.min(s.shape()[2]);
                let j = next;
                next += 1;
                ops::slice(all, &[0, j, count - keep], &[1, j + 1, count], &[1, 1, 1])
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::tests::{CORE_BATCHES, core_starts};
    use crate::dspark::verify::index::{row2, token_step};
    use crate::dspark::verify::kernels;
    use crate::dspark::verify::tests::{assert_bits, assert_cache_eq, model};
    use crate::kernels::attn::tests::Rng;

    /// Random bf16 rows [rows, n].
    fn random_rows(rng: &mut Rng, rows: usize, n: usize) -> Array {
        let v = Array::from_slice(&rng.uniforms(rows * n, 2.0), &[rows as i32, n as i32]);
        ops::astype(&v, Dtype::BF16).unwrap()
    }

    fn same(what: &str, got: &Option<Array>, want: &Option<Array>) {
        match (got, want) {
            (Some(g), Some(w)) => assert_bits(what, g, w),
            (None, None) => {}
            _ => panic!("{what}: {} vs {}", got.is_some(), want.is_some()),
        }
    }

    /// Each batch of `batches` (indices into [`core_starts`]) for `n` steps of random x / qr rows: at every layer
    /// that compresses or indexes, [`step`] against `token_step` per sequence on copies of the same caches: each
    /// row's (kv, idx) and token state bit for bit, and the caches after every step.
    fn against_token_step(synthetic_at: &[usize], batches: &[&[usize]], n: usize) {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let starts = core_starts(&m, 1, synthetic_at);
        let guard = kernels(&m).unwrap();
        let k = &guard.2;
        let (dim, q_lora) = (m.cfg.dim(), m.cfg.text_config.q_lora_rank);
        let layers: Vec<usize> = (0..m.cfg.n_layers())
            .filter(|&l| {
                let spec = layer_spec(&m.cfg, l).unwrap();
                spec.ratio > 0 && !reuses_parts(&spec)
            })
            .collect();
        let mut rng = Rng(0x5eed_1dc5);
        for slots in batches {
            let b = slots.len();
            let names: Vec<&str> = slots.iter().map(|&s| starts[s].0.as_str()).collect();
            let mut batched: Vec<Cache> = slots.iter().map(|&s| starts[s].1.clone()).collect();
            let mut alone = batched.clone();
            for step_no in 0..n {
                let (mut s_batched, mut s_alone) =
                    (vec![TokenStep::default(); b], vec![TokenStep::default(); b]);
                for &l in &layers {
                    let what = format!("{names:?} step {step_no} layer {l}");
                    let (x, qr) = (
                        random_rows(&mut rng, b, dim),
                        random_rows(&mut rng, b, q_lora),
                    );
                    let mut cs: Vec<&mut Cache> = batched.iter_mut().collect();
                    let got = step(&m, k, l, &x, &qr, &mut cs, &mut s_batched).unwrap();
                    for (j, (c, s)) in alone.iter_mut().zip(&mut s_alone).enumerate() {
                        let ji = j as i32;
                        let c = &mut c.layers[l];
                        let pos = c.offset as u32;
                        let ((kv, idx), _) = token_step(
                            &m,
                            l,
                            Some(&row2(&x, ji).unwrap()),
                            &row2(&qr, ji).unwrap(),
                            None,
                            pos,
                            c,
                            s,
                        )
                        .unwrap();
                        assert_bits(&format!("{what} row {j} kv"), &got[j].0, &kv);
                        assert_bits(&format!("{what} row {j} idx"), &got[j].1, &idx);
                        let (g, w) = (&s_batched[j], &*s);
                        same(&format!("{what} row {j} step kv"), &g.kv, &w.kv);
                        same(
                            &format!("{what} row {j} step index_k"),
                            &g.index_k,
                            &w.index_k,
                        );
                        same(&format!("{what} row {j} step idx"), &g.idx, &w.idx);
                        same(
                            &format!("{what} row {j} step candidates"),
                            &g.candidates,
                            &w.candidates,
                        );
                    }
                }
                for c in batched.iter_mut().chain(&mut alone) {
                    for lc in &mut c.layers {
                        lc.offset += 1;
                    }
                }
                for (j, (c, d)) in batched.iter().zip(&alone).enumerate() {
                    assert_cache_eq(&format!("{names:?} step {step_no} row {j} caches"), c, d);
                }
            }
            println!("batched indexer = token_step: {names:?}, {n} steps");
        }
    }

    /// Small and maximum batches, fresh and filling/full windows, both compression parities, known,
    /// full and candidate selections in ragged batches. The three-step matrix is in check-long.
    #[test]
    fn batched_index_matches_token_step() {
        against_token_step(&[2050, 16387], &[CORE_BATCHES[0], CORE_BATCHES[3]], 1);
    }

    /// [`against_token_step`] at B = 2, 3, 6 and 8 over 3 steps: s1 (fewer than top-k keys), s2 and s3 (both
    /// ratio-2 parities), the verify caches, a fresh cache and synthetic caches at 2K and 16K positions (full and
    /// candidate selections over rows of different widths).
    #[test]
    #[ignore = "check-long: original three-step batched index matrix at 2K and 16K"]
    fn batched_index_matches_token_step_three() {
        against_token_step(&[2050, 16387], CORE_BATCHES, 3);
    }

    /// [`batched_index_matches_token_step`] with a synthetic 128K cache too, over 8 steps.
    #[test]
    #[ignore = "check-long: the batched indexer against token_step with a 128K cache, 8 steps"]
    fn batched_index_matches_token_step_long() {
        against_token_step(
            &[2050, 16387, 131_073],
            &[
                &[0, 9],
                &[1, 2, 8, 9],
                &[9, 6, 5, 4, 3, 2, 1, 7],
                &[0, 1, 2, 3, 4, 5, 8, 9],
            ],
            8,
        );
    }
}
