//! The verify block's head, split-vocabulary targets and accept rule: `norm(hc_pre(h, pre))` for R rows, this rank's
//! vocabulary half (`v41_bf16_head_fp32_output`, `NQ = R`) with the logit biases, the gathered log-probabilities,
//! the maxima payload and targets (`kt/head.py:80-131`, `EPS = 2^-20`, `WORDS = 3`), the in-graph accept and the
//! `exact == 0` fallback. The head and maxima functions take this rank's half and its rank explicitly, so the
//! one-Mac tests can run the whole head and sum both halves' payloads themselves.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, graph, ops};
use leo_tp::Collective;

use super::Rows;
use crate::Model;
use crate::kernels::dspark_verify::VerifyKernels;

/// Split-vocabulary targets: the fp32 spacing below magnitude 16 (the reference head's `EPS`): a target is exact when
/// its logit exceeds every earlier logit of its row by more than this.
pub(crate) const EPS: f32 = 1.0 / (1 << 20) as f32;
/// Split-vocabulary targets: the 32-bit words per row and rank in the payload: (max, first index of it, largest value
/// before it).
pub(crate) const WORDS: usize = 3;
/// One rank's payload slots of one row: the words' little-endian bytes.
const SLOTS: usize = 4 * WORDS;

/// The head input of the R rows of a verify, of one stream or several, in one dispatch (`leo_draft_last`):
/// `head::final_norm` of each row as f32 [R, dim], in which [`half_logits`] projects it. Its last step rounds to bf16, so
/// every value is exactly a bf16 value.
pub(crate) fn head_input(m: &Model, k: &VerifyKernels, rows: &Rows) -> Result<Array> {
    let x = k.last.call(&rows.h, &rows.pre, &m.norm)?;
    ops::reshape(&x, &[rows.h.shape()[0], i32::try_from(m.cfg.dim())?])
}

/// This rank's half of the logits f32 [R, half] of x bf16 or f32 [R, dim], with the biases whose index falls in this half
/// (`first` .. `first + half`) added at their indices only (the reference runtime's `with_biases`: the processor's fp32
/// add on those elements; every other element keeps its bits). The indices must be distinct.
pub(crate) fn half_logits(
    x: &Array,
    head_half: &Array,
    biases: &[(u32, f32)],
    first: u32,
) -> Result<Array> {
    let y = crate::head::half_logits_rows(&ops::astype(x, Dtype::F32)?, head_half)?;
    biased(y, biases, first)
}

/// [`half_logits`]'s biases on this rank's logits y f32 [R, half].
pub(crate) fn biased(y: Array, biases: &[(u32, f32)], first: u32) -> Result<Array> {
    let (r, n) = (y.shape()[0], y.shape()[1] as usize);
    let mut idx = Vec::new();
    let mut val = Vec::new();
    for &(i, v) in biases {
        ensure!(
            biases.iter().filter(|b| b.0 == i).count() == 1,
            "logit bias index {i} given twice"
        );
        if (first..first + n as u32).contains(&i) {
            idx.push((i - first) as i32);
            val.push(v);
        }
    }
    if idx.is_empty() {
        return Ok(y);
    }
    let nb = idx.len() as i32;
    let rows = |a: Array| ops::broadcast_to(&ops::reshape(&a, &[1, nb])?, &[r, nb]);
    let idx = rows(Array::from_slice(&idx, &[nb]))?;
    let val = rows(Array::from_slice(&val, &[nb]))?;
    ops::scatter_add_axis(&y, &idx, &val, 1)
}

/// The gathered log-probabilities f32 [R, V]: the [`gather`]ed rows minus logsumexp (oMLX
/// `rows - logsumexp(rows, -1, keepdims=True)`).
pub(crate) fn logprobs(half: &Array, comm: &dyn Collective) -> Result<Array> {
    let rows = gather(half, comm)?;
    ops::subtract(&rows, &ops::logsumexp(&rows, -1, true)?)
}

/// The gathered rows f32 [R, V]: the ranks' halves (biases added) gathered in rank order and joined; the same
/// bytes on every rank.
pub(crate) fn gather(half: &Array, comm: &dyn Collective) -> Result<Array> {
    let s = half.shape();
    ensure!(s.len() == 2, "verify head half {s:?}, expected [R, half]");
    joined(&comm.all_gather(&sent(half)?)?, s[0])
}

/// What a rank sends of its half [R, half]: f32 [1, R * half].
fn sent(half: &Array) -> Result<Array> {
    ops::reshape(half, &[1, -1])
}

/// The rows f32 [R, V] of the ranks' halves `g` f32 [size, R * half].
fn joined(g: &Array, r: i32) -> Result<Array> {
    let size = g.shape()[0];
    let g = ops::transpose(&ops::reshape(g, &[size, r, -1])?, &[1, 0, 2])?;
    ops::reshape(&g, &[r, -1])
}

/// [`gather`] with `work` beside it: its arrays (at least one, on the GPU) run while the ranks exchange the halves, which
/// the GPU would otherwise wait out. `work` gets the half as sent, and what it makes must depend on it
/// ([`graph::after`]). One evaluation encodes in this order: the half and its hand-over to the CPU stream, the work, the
/// wait for the exchange, its result. The packet comes later by what the work takes longer than the exchange.
pub(crate) fn gather_beside(
    half: &Array,
    comm: &dyn Collective,
    work: impl FnOnce(&Array) -> Result<Vec<Array>>,
) -> Result<(Array, Vec<Array>)> {
    let sent = sent(half)?;
    let made = work(&sent)?;
    // the wait stands before the first operation that takes the exchange's result: this one, on the stream of the first
    // of its arrays
    let mut all = made.clone();
    all.push(comm.all_gather(&sent)?);
    let g = graph::after(&all, &sent)?
        .pop()
        .expect("the gathered halves");
    Ok((joined(&g, half.shape()[0])?, made))
}

fn shifts() -> Array {
    Array::from_slice(&[0u32, 8, 16, 24], &[4])
}

/// This rank's maxima payload of its half y f32 [R, half] (`maxima_payload(y, rank, dim)`): bf16 [dim], the bytes of
/// (max, first index, largest value before it) per row at this rank's place (slots [24 j + 12 rank, + 12) of row
/// j; a NaN anywhere in a row's half makes its max NaN), -0.0 elsewhere; the ranks' payloads are summed.
pub(crate) fn maxima_payload(y: &Array, rank: usize, dim: usize) -> Result<Array> {
    let s = y.shape();
    ensure!(
        s.len() == 2 && y.dtype() == Dtype::F32 && s[1] >= 1,
        "maxima payload of {:?} {s:?}, expected f32 [R, half]",
        y.dtype()
    );
    ensure!(
        rank < 2,
        "the maxima payload has places for 2 ranks, not rank {rank}"
    );
    let (n, half) = (s[0], s[1]);
    ensure!(
        (n as usize) * 2 * SLOTS <= dim,
        "maxima payload of {n} rows does not fit {dim} slots"
    );
    let m = ops::max(y, &[-1], false)?;
    let iota = ops::arange(0.0, half as f64, 1.0, Dtype::I32)?;
    let halfv = Array::from_slice(&[half], &[]);
    let at_max = ops::equal(y, &ops::expand_dims(&m, &[-1])?)?;
    let i = ops::minimum(
        &ops::min(&ops::where_(&at_max, &iota, &halfv)?, &[-1], false)?,
        &Array::from_slice(&[half - 1], &[]),
    )?;
    let before = ops::less(&iota, &ops::expand_dims(&i, &[-1])?)?;
    let ninf = Array::from_slice(&[f32::NEG_INFINITY], &[]);
    let sv = ops::max(&ops::where_(&before, y, &ninf)?, &[-1], false)?;
    let nan = ops::any(&ops::not_equal(y, y)?, &[-1], false)?;
    let m = ops::where_(&nan, &Array::from_slice(&[f32::NAN], &[]), &m)?;
    let words = ops::stack(
        &[
            &ops::view(&m, Dtype::U32)?,
            &ops::astype(&i, Dtype::U32)?,
            &ops::view(&sv, Dtype::U32)?,
        ],
        -1,
    )?;
    let bytes = ops::bitwise_and(
        &ops::right_shift(&ops::expand_dims(&words, &[-1])?, &shifts())?,
        &Array::from_slice(&[255u32], &[]),
    )?;
    let slots = SLOTS as i32;
    let b = ops::reshape(&ops::astype(&bytes, Dtype::BF16)?, &[n, 1, slots])?;
    let neg0 = ops::full(&[n, 1, slots], -0.0, Dtype::BF16)?;
    let parts = if rank == 0 { [&b, &neg0] } else { [&neg0, &b] };
    let rows = ops::reshape(&ops::concatenate(&parts, 1)?, &[n * 2 * slots])?;
    let pad = ops::full(&[dim as i32 - n * 2 * slots], -0.0, Dtype::BF16)?;
    ops::concatenate(&[&rows, &pad], 0)
}

/// (targets i32 [R], exact i32 [1]) from the summed payload bf16 [dim] of `rows` rows whose halves have `half`
/// entries each (`maxima_targets`): the larger max, rank 0's on equal maxima; exact when in every row both maxima
/// are not NaN, the top is finite and exceeds the largest logit before the target by more than [`EPS`].
pub(crate) fn targets(payload: &Array, rows: usize, half: usize) -> Result<(Array, Array)> {
    let s = payload.shape();
    ensure!(
        s.len() == 1 && payload.dtype() == Dtype::BF16 && rows * 2 * SLOTS <= s[0] as usize,
        "maxima targets of {rows} rows from {:?} {s:?}",
        payload.dtype()
    );
    let (n, w) = (rows as i32, WORDS as i32);
    let total = ops::slice(payload, &[0], &[n * 2 * SLOTS as i32], &[1])?;
    let u = ops::left_shift(
        &ops::reshape(&ops::astype(&total, Dtype::U32)?, &[n, 2, w, 4])?,
        &shifts(),
    )?;
    let byte = |j: i32| -> Result<Array> {
        ops::squeeze(
            &ops::slice(&u, &[0, 0, 0, j], &[n, 2, w, j + 1], &[1, 1, 1, 1])?,
            &[-1],
        )
    };
    let words = ops::bitwise_or(
        &ops::bitwise_or(&byte(0)?, &byte(1)?)?,
        &ops::bitwise_or(&byte(2)?, &byte(3)?)?,
    )?; // [n, 2, 3]
    let word = |rank: i32, j: i32| -> Result<Array> {
        ops::reshape(
            &ops::slice(&words, &[0, rank, j], &[n, rank + 1, j + 1], &[1, 1, 1])?,
            &[n],
        )
    };
    let f32_of = |a: Array| ops::view(&ops::contiguous(&a)?, Dtype::F32);
    let (m0, m1) = (f32_of(word(0, 0)?)?, f32_of(word(1, 0)?)?);
    let (i0, i1) = (
        ops::astype(&word(0, 1)?, Dtype::I32)?,
        ops::astype(&word(1, 1)?, Dtype::I32)?,
    );
    let (s0, s1) = (f32_of(word(0, 2)?)?, f32_of(word(1, 2)?)?);
    let first = ops::greater_equal(&m0, &m1)?;
    let halfv = Array::from_slice(&[i32::try_from(half)?], &[]);
    let tgt = ops::where_(&first, &i0, &ops::add(&halfv, &i1)?)?;
    let top = ops::where_(&first, &m0, &m1)?;
    let before = ops::where_(&first, &s0, &ops::maximum(&m0, &s1)?)?;
    let not_nan = |a: &Array| ops::equal(a, a);
    let finite = ops::less(&ops::abs(&top)?, &Array::from_slice(&[f32::INFINITY], &[]))?;
    let apart = ops::greater(
        &ops::subtract(&top, &before)?,
        &Array::from_slice(&[EPS], &[]),
    )?;
    let ok = ops::logical_and(
        &ops::logical_and(&not_nan(&m0)?, &not_nan(&m1)?)?,
        &ops::logical_and(&finite, &apart)?,
    )?;
    let exact = ops::reshape(
        &ops::astype(&ops::all(&ok, &[0], false)?, Dtype::I32)?,
        &[1],
    )?;
    Ok((tgt, exact))
}

/// The in-graph accept of targets i32 [R] against drafts [K] (K = R - 1 >= 1, u32 or i32): (packet i32
/// [1 + R + K + 1] = [m, targets, drafts, exact], m i32 [1] = the leading matches of targets[:K] and drafts
/// (`cumprod(matches).sum()`), anchor u32 [1] = targets[m]).
pub(crate) fn accept(
    targets: &Array,
    drafts: &Array,
    exact: &Array,
) -> Result<(Array, Array, Array)> {
    let (ts, ds) = (targets.shape(), drafts.shape());
    ensure!(
        ts.len() == 1 && ds.len() == 1 && ds[0] >= 1 && ts[0] == ds[0] + 1,
        "accept: targets {ts:?}, drafts {ds:?}, expected [K + 1] and [K], K >= 1"
    );
    ensure!(
        targets.dtype() == Dtype::I32 && exact.dtype() == Dtype::I32 && exact.shape() == [1],
        "accept: targets {:?}, exact {:?} {:?}, expected i32 and i32 [1]",
        targets.dtype(),
        exact.dtype(),
        exact.shape()
    );
    let k = ds[0];
    let drafts = ops::astype(drafts, Dtype::I32)?;
    let matches = ops::astype(
        &ops::equal(&ops::slice(targets, &[0], &[k], &[1])?, &drafts)?,
        Dtype::I32,
    )?;
    // cumprod of 0 / 1 values: 1 exactly where the inclusive count of matches equals the row count
    let leading = ops::equal(
        &ops::cumsum(&matches, 0, false, true)?,
        &ops::arange(1.0, f64::from(k + 1), 1.0, Dtype::I32)?,
    )?;
    let m = ops::reshape(
        &ops::sum(&ops::astype(&leading, Dtype::I32)?, &[0], false)?,
        &[1],
    )?;
    let packet = ops::concatenate(&[&m, targets, &drafts, exact], 0)?;
    let anchor = ops::astype(&ops::take(targets, &m, 0)?, Dtype::U32)?;
    Ok((packet, m, anchor))
}

/// The `exact == 0` packet (same layout, exact = 1): targets = argmax of the log-probabilities f32 [R, V] (first
/// index on ties, oMLX `_greedy_targets`), then the accept rule.
pub(crate) fn fallback(m: &Model, logprobs: &Array, drafts: &Array) -> Result<Array> {
    let s = logprobs.shape();
    ensure!(
        s.len() == 2 && s[1] as usize == m.cfg.vocab(),
        "fallback log-probabilities {s:?}, expected [R, {}]",
        m.cfg.vocab()
    );
    let targets = ops::astype(&ops::argmax(logprobs, -1, false)?, Dtype::I32)?;
    let one = Array::from_slice(&[1i32], &[1]);
    Ok(accept(&targets, drafts, &one)?.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dspark::verify::kernels;
    use crate::dspark::verify::tests::{
        CASES, Case, LAYER_ROWS, ROWS, assert_bits, get, graph_of, model, raw,
    };
    use crate::kernels::draft_stage::with_composed;
    use leo_mlx::test::gpu_lock;
    use leo_tp::Identity;

    /// The summed one-Mac payload of the full logits [R, V]: rank 0's of the first half plus rank 1's of the second,
    /// a bf16 add (TpAllSum), as the references were recorded.
    fn summed_payload(logits: &Array, dim: usize) -> Array {
        let s = logits.shape();
        let (r, v) = (s[0], s[1]);
        let a = ops::slice(logits, &[0, 0], &[r, v / 2], &[1, 1]).unwrap();
        let b = ops::slice(logits, &[0, v / 2], &[r, v], &[1, 1]).unwrap();
        let pa = maxima_payload(&a, 0, dim).unwrap();
        let pb = maxima_payload(&b, 1, dim).unwrap();
        ops::add(&pa, &pb).unwrap()
    }

    /// The rows of [`gather_beside`] are [`gather`]'s. Its work stands behind the half and not behind the exchange, and the
    /// rows behind both, so one evaluation encodes it between the hand-over and the wait.
    #[test]
    fn work_beside_the_gather_is_in_order() {
        let _g = gpu_lock();
        let comm = Identity::new(1, 2);
        let half = ops::arange(0.0, 24.0, 1.0, Dtype::F32).unwrap();
        let half = ops::reshape(&half, &[3, 8]).unwrap();
        let taps = ops::full(&[1, 3, 4], 2.0, Dtype::F32).unwrap();
        let work = |sent: &Array| {
            let taps = &graph::after(std::slice::from_ref(&taps), sent)?[0];
            Ok(vec![ops::add(taps, taps)?, ops::multiply(taps, taps)?])
        };
        let (rows, made) = gather_beside(&half, &comm, work).unwrap();
        let holds = |graph: &[Array], a: &Array| graph.iter().any(|x| graph::id(x) == graph::id(a));
        // the exchange: the one concatenation, of this rank's half with the stand-in's zeros
        let exchanged = |graph: &[Array]| graph.iter().any(|x| graph::name(x) == "Concatenate");
        let behind_rows = graph_of(&rows);
        assert!(exchanged(&behind_rows));
        for a in &made {
            let behind = graph_of(a);
            assert!(holds(&behind, &half) && !exchanged(&behind));
            assert!(holds(&behind_rows, a));
        }
        assert_bits("rows", &rows, &gather(&half, &comm).unwrap());
        assert_eq!(made[0].to_vec::<f32>().unwrap(), [4.0; 12]);
    }

    /// The head on every case and block: the head input from the last layer's h3 / pre bitwise (r in LAYER_ROWS),
    /// the logits of the head input bitwise, the summed maxima payload, targets and exact, the log-probabilities'
    /// argmax (the fallback's targets) and their values at the targets.
    #[test]
    fn head_matches_block_refs() {
        let _g = gpu_lock();
        let m = model();
        let (dim, vocab) = (m.cfg.dim(), m.cfg.vocab());
        let last = m.cfg.n_layers() - 1;
        let comm = Identity::new(0, 1);
        for name in CASES {
            let case = Case::open(name);
            for r in ROWS {
                let refs = case.block(r);
                let what = |s: &str| format!("{name} R{r} {s}");
                let head_x = get(&refs, "head_x");
                if LAYER_ROWS.contains(&r) {
                    let h3 = get(&refs, &format!("layer.{last}.h3"));
                    let rows = Rows {
                        h: ops::reshape(h3, &[r as i32, -1]).unwrap(),
                        pre: get(&refs, &format!("layer.{last}.pre")).clone(),
                    };
                    let x = head_input(&m, &kernels(&m).unwrap().2, &rows).unwrap();
                    let x = ops::astype(&x, Dtype::BF16).unwrap();
                    assert_bits(&what("head_x"), &x, head_x);
                }
                let y = half_logits(head_x, &m.head_half, &[], 0).unwrap();
                assert_bits(&what("logits"), &y, get(&refs, "logits"));
                let total = summed_payload(&y, dim);
                assert_bits(&what("payload"), &total, get(&refs, "maxima_payload"));
                let (tg, exact) = targets(&total, r, vocab / 2).unwrap();
                assert_bits(&what("maxima targets"), &tg, get(&refs, "maxima_targets"));
                assert_bits(&what("exact"), &exact, get(&refs, "exact"));
                let lp = logprobs(&y, &comm).unwrap();
                let drafts = ops::slice(get(&refs, "ids"), &[1], &[r as i32], &[1]).unwrap();
                let packet = fallback(&m, &lp, &drafts).unwrap();
                let want = get(&refs, "targets");
                let got = ops::slice(&packet, &[1], &[1 + r as i32], &[1]).unwrap();
                assert_bits(&what("argmax targets"), &got, want);
                let idx = ops::reshape(want, &[r as i32, 1]).unwrap();
                let tlp = ops::reshape(&ops::take_along_axis(&lp, &idx, 1).unwrap(), &[r as i32]);
                assert_bits(
                    &what("target logprobs"),
                    &tlp.unwrap(),
                    get(&refs, "target_logprobs"),
                );
                if exact.to_vec::<i32>().unwrap()[0] == 1 {
                    assert_bits(&what("maxima = argmax"), &tg, want);
                }
            }
        }
    }

    /// A block's head input and logits on `leo_draft_last` are those of MLX's chain, at every one-stream width: R = 1 has
    /// no reference.
    #[test]
    fn trunk_norm_matches_the_chain() {
        let _g = gpu_lock();
        let m = model();
        let case = Case::open("300-random");
        let start = case.prefill(&m.cfg);
        let comm = Identity::new(0, 1);
        for r in 1..=6 {
            let ids = Array::from_slice(&case.ids(r), &[r as i32]);
            let run = || {
                let (t, _) = m.trunk(&ids, &[], &mut start.clone(), &comm, 5).unwrap();
                leo_mlx::eval(&[&t.head_x, &t.half]).unwrap();
                t
            };
            let (got, want) = (run(), with_composed(run));
            assert_bits(&format!("R{r} head_x"), &got.head_x, &want.head_x);
            assert_bits(&format!("R{r} logits"), &got.half, &want.half);
        }
    }

    /// The verify's kernel takes the epsilon of the config it is built for.
    #[test]
    fn norm_epsilon_is_the_configs() {
        let _g = gpu_lock();
        let m = model();
        let refs = Case::open("300-random").block(4);
        let last = m.cfg.n_layers() - 1;
        let h = get(&refs, &format!("layer.{last}.h3"));
        let rows = Rows {
            h: ops::reshape(h, &[4, -1]).unwrap(),
            pre: get(&refs, &format!("layer.{last}.pre")).clone(),
        };
        let mut cfg = m.cfg.clone();
        cfg.text_config.rms_norm_eps = 0.5;
        let k = VerifyKernels::new(&cfg, m.size).unwrap();
        let got = head_input(&m, &k, &rows).unwrap();
        let want = crate::head::final_norm(h, &rows.pre, &m.norm, 0.5).unwrap();
        let want = ops::astype(&want, Dtype::F32).unwrap();
        assert_bits("epsilon 0.5", &got, &want);
        let own = head_input(&m, &kernels(&m).unwrap().2, &rows).unwrap();
        assert_ne!(raw(&got), raw(&own), "the epsilon does not show");
    }

    /// The vocabulary split into two halves (two "ranks"): each half equals its rows of the full logits, the halves'
    /// payloads give the full logits' targets, and the gathered halves are the full rows.
    #[test]
    fn halves_match_the_whole_head() {
        let _g = gpu_lock();
        let m = model();
        let (dim, vocab) = (m.cfg.dim() as i32, m.cfg.vocab() as i32);
        let case = Case::open("300-random");
        let r = 4;
        let refs = case.block(r);
        let x = get(&refs, "head_x");
        let half = vocab / 2;
        let full = get(&refs, "logits");
        let mut halves = Vec::new();
        for rank in 0..2 {
            let w = ops::slice(
                &m.head_half,
                &[rank * half, 0],
                &[(rank + 1) * half, dim],
                &[1, 1],
            )
            .unwrap();
            let y = half_logits(x, &w, &[], (rank * half) as u32).unwrap();
            let want = ops::slice(
                full,
                &[0, rank * half],
                &[r as i32, (rank + 1) * half],
                &[1, 1],
            );
            assert_bits(&format!("half {rank}"), &y, &want.unwrap());
            halves.push(y);
        }
        // two ranks' gathers, emulated: rank order, each [1, R * half]
        let flat: Vec<Array> = halves
            .iter()
            .map(|y| ops::reshape(y, &[1, r as i32 * half]).unwrap())
            .collect();
        let g = ops::concatenate(&[&flat[0], &flat[1]], 0).unwrap();
        let g = ops::transpose(&ops::reshape(&g, &[2, r as i32, half]).unwrap(), &[1, 0, 2]);
        assert_bits(
            "joined",
            &ops::reshape(&g.unwrap(), &[r as i32, vocab]).unwrap(),
            full,
        );
    }

    fn f32s(rows: &[Vec<f32>]) -> Array {
        let flat: Vec<f32> = rows.concat();
        Array::from_slice(&flat, &[rows.len() as i32, rows[0].len() as i32])
    }

    fn maxima(rows_a: &[Vec<f32>], rows_b: &[Vec<f32>]) -> (Vec<i32>, i32) {
        let dim = 64;
        let total = ops::add(
            &maxima_payload(&f32s(rows_a), 0, dim).unwrap(),
            &maxima_payload(&f32s(rows_b), 1, dim).unwrap(),
        )
        .unwrap();
        let (t, e) = targets(&total, rows_a.len(), rows_a[0].len()).unwrap();
        (t.to_vec::<i32>().unwrap(), e.to_vec::<i32>().unwrap()[0])
    }

    /// Synthetic rows: the targets (rank 0 on equal maxima, the first index within a half) and exact = 0 for a near
    /// tie before the target (in either half), a NaN in either half, an infinite max.
    #[test]
    fn maxima_flags_near_ties_and_nan() {
        let _g = gpu_lock();
        let base = |v: f32| vec![v, -1.0, 0.5, -2.0];
        // clear maxima: one row's in half 0, the other's in half 1
        let (t, e) = maxima(
            &[vec![0.0, 3.0, 1.0, 3.0], base(0.0)],
            &[base(0.0), vec![0.0, 0.0, 4.0, 0.0]],
        );
        assert_eq!((t, e), (vec![1, 6], 1));
        // equal maxima across the halves: rank 0's index; exact when the earlier values are far below
        let (t, e) = maxima(&[vec![0.0, 2.0, 0.0, 0.0]], &[vec![2.0, 0.0, 0.0, 0.0]]);
        assert_eq!((t, e), (vec![1], 1));
        // equal maxima within a half: the first index, and the later equal value is after it (exact)
        let (t, e) = maxima(&[vec![5.0, 0.0, 5.0, 0.0]], &[base(0.0)]);
        assert_eq!((t, e), (vec![0], 1));
        // near tie before the target in its own half: 2^-21 apart
        let close = 3.0 - EPS / 2.0;
        let (t, e) = maxima(&[vec![close, 3.0, 0.0, 0.0]], &[base(0.0)]);
        assert_eq!((t, e), (vec![1], 0));
        // exactly EPS apart is not "more than EPS"
        let (_, e) = maxima(&[vec![3.0 - EPS, 3.0, 0.0, 0.0]], &[base(0.0)]);
        assert_eq!(e, 0);
        // twice EPS apart: exact
        let (_, e) = maxima(&[vec![3.0 - 2.0 * EPS, 3.0, 0.0, 0.0]], &[base(0.0)]);
        assert_eq!(e, 1);
        // near tie across the halves: half 0's max just below half 1's target
        let (t, e) = maxima(&[vec![0.0, close, 0.0, 0.0]], &[vec![0.0, 3.0, 0.0, 0.0]]);
        assert_eq!((t, e), (vec![5], 0));
        // a near tie in one row of several: the block is not exact
        let (_, e) = maxima(
            &[base(1.0), vec![close, 3.0, 0.0, 0.0]],
            &[base(0.0), base(0.0)],
        );
        assert_eq!(e, 0);
        // NaN in either half (not at the max)
        let (_, e) = maxima(&[vec![0.0, f32::NAN, 9.0, 0.0]], &[base(0.0)]);
        assert_eq!(e, 0);
        let (_, e) = maxima(
            &[vec![0.0, 9.0, 0.0, 0.0]],
            &[vec![0.0, 0.0, 0.0, f32::NAN]],
        );
        assert_eq!(e, 0);
        // an infinite max
        let (_, e) = maxima(&[vec![0.0, f32::INFINITY, 0.0, 0.0]], &[base(0.0)]);
        assert_eq!(e, 0);
        // the max at index 0 of half 1, rank 0's max below by more than EPS
        let (t, e) = maxima(&[base(1.0)], &[vec![1.5, 0.0, 0.0, 0.0]]);
        assert_eq!((t, e), (vec![4], 1));
    }

    /// The real block's payload: a NaN or a near tie injected into one row of the full logits sets exact = 0.
    #[test]
    fn injected_near_tie_and_nan_in_real_logits() {
        let _g = gpu_lock();
        let m = model();
        let (dim, vocab) = (m.cfg.dim(), m.cfg.vocab());
        let case = Case::open("1101-random");
        let refs = case.block(3);
        let logits = get(&refs, "logits");
        let mut v = logits.to_vec::<f32>().unwrap();
        let t = get(&refs, "targets").to_vec::<i32>().unwrap();
        let exact = |v: &[f32]| {
            let y = Array::from_slice(v, &[3, vocab as i32]);
            let (_, e) = targets(&summed_payload(&y, dim), 3, vocab / 2).unwrap();
            e.to_vec::<i32>().unwrap()[0]
        };
        assert_eq!(exact(&v), 1);
        // row 1: a NaN far from the target
        let row = vocab;
        let j = if t[1] == 7 { 8 } else { 7 };
        let keep = v[row + j];
        v[row + j] = f32::NAN;
        assert_eq!(exact(&v), 0);
        v[row + j] = keep;
        // row 2: an earlier index just below the target's logit (a later one equal is fine)
        let (row, tg) = (2 * vocab, t[2] as usize);
        let top = v[row + tg];
        let earlier = if tg > 0 { tg - 1 } else { panic!("target 0") };
        v[row + earlier] = top - EPS / 2.0;
        assert_eq!(exact(&v), 0);
        v[row + earlier] = f32::MIN;
        if tg + 1 < vocab {
            v[row + tg + 1] = top;
            assert_eq!(exact(&v), 1);
        }
    }

    /// Biases land on this half's indices only, as fp32 adds; the other elements keep their bits (-0.0 included).
    #[test]
    fn biases_add_at_their_indices() {
        let _g = gpu_lock();
        let m = model();
        let case = Case::open("40-random");
        let refs = case.block(2);
        let x = get(&refs, "head_x");
        let dim = m.cfg.dim() as i32;
        let half = 64;
        let w = ops::slice(&m.head_half, &[half, 0], &[2 * half, dim], &[1, 1]).unwrap();
        let plain = half_logits(x, &w, &[], half as u32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let biases = [(70u32, -100.0f32), (3, 5.0), (127, 0.25), (128, 1.0)];
        let got = half_logits(x, &w, &biases, half as u32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        for row in 0..2 {
            for j in 0..half as usize {
                let (p, g) = (plain[row * 64 + j], got[row * 64 + j]);
                let want = match j + half as usize {
                    70 => p + -100.0,
                    127 => p + 0.25,
                    _ => p,
                };
                assert_eq!(g.to_bits(), want.to_bits(), "row {row} index {j}");
            }
        }
        assert!(half_logits(x, &w, &[(70, 1.0), (70, 2.0)], half as u32).is_err());
    }

    /// The accept rule: m = leading matches, the packet layout, the anchor targets[m], and the fallback's argmax
    /// (first index on ties).
    #[test]
    fn accept_and_fallback() {
        let _g = gpu_lock();
        let m = model();
        let t = Array::from_slice(&[5i32, 7, 9, 11], &[4]);
        let one = Array::from_slice(&[1i32], &[1]);
        for (drafts, want_m) in [
            ([5u32, 7, 9], 3),
            ([5, 7, 1], 2),
            ([5, 1, 9], 1),
            ([1, 7, 9], 0),
        ] {
            let d = Array::from_slice(&drafts, &[3]);
            let (packet, acc, anchor) = accept(&t, &d, &one).unwrap();
            let mut want = vec![want_m, 5, 7, 9, 11];
            want.extend(drafts.iter().map(|&x| x as i32));
            want.push(1);
            assert_eq!(packet.to_vec::<i32>().unwrap(), want);
            assert_eq!(acc.to_vec::<i32>().unwrap(), [want_m]);
            assert_eq!(anchor.dtype(), Dtype::U32);
            assert_eq!(
                anchor.to_vec::<u32>().unwrap(),
                [[5u32, 7, 9, 11][want_m as usize]]
            );
        }
        assert!(accept(&t, &Array::from_slice(&[1u32, 2], &[2]), &one).is_err());
        let v = m.cfg.vocab();
        let mut lp = vec![-5.0f32; 2 * v];
        lp[3] = -1.0;
        lp[9] = -1.0; // tie: the first index
        lp[v + 42] = -0.5;
        let lp = Array::from_slice(&lp, &[2, v as i32]);
        let packet = fallback(&m, &lp, &Array::from_slice(&[3u32], &[1])).unwrap();
        assert_eq!(packet.to_vec::<i32>().unwrap(), [1, 3, 42, 3, 1]);
    }
}
