//! Replicated logits head: each rank multiplies the final hidden state by its half of the vocab rows,
//! the halves are gathered in rank order and joined (port of `head.py` project/join).

use anyhow::{Result, anyhow, ensure};
use leo_mlx::ops;
use std::sync::{Mutex, OnceLock};

use leo_mlx::ops::{add, astype, expand_dims, mean, multiply, reshape, rsqrt, sum};
use leo_mlx::{Array, Dtype, MetalKernel};
use leo_tp::Collective;

use crate::kernels::def::{KernelDef, Spec, int_template, kernel_file};

pub(crate) const HEAD: KernelDef = KernelDef {
    name: "v41_bf16_head_fp32_output",
    inputs: &["x", "w"],
    outputs: &["y"],
    source: kernel_file!("omlx/v41_bf16_head_fp32_output.metal"),
    header: None,
};
/// Lanes per output row (one simdgroup slice), as in `head.py`.
const LANES: i32 = 16;
/// Query rows per call (oMLX `head.MAX_ROWS`).
const MAX_ROWS: usize = 16;
/// From this many rows the head runs on `leo_head_rows` (`kernels/leo/draft_head/`: the head kernel with [`ROWS_RW`]
/// weight rows per 16-lane group sharing each load; every output has the census kernel's bits, whatever NQ), in
/// balanced calls of at most [`ROWS_CALL`] rows: one weight pass up to 24 rows where the census kernel makes two
/// above 16. One Mac, 2026-12-12, this rank's [64640, 5120] half, ms per call: census 0.77 / 0.95 / 1.35 at 8 / 12 /
/// 16 rows, `leo_head_rows` 0.70 / 0.83 / 0.98; at 18 / 24 / 32 rows 1.07 / 1.40 / 1.94 against 2.0 / 2.1 / 2.7
/// (two census calls, their parts measured apart); below 8 rows they are within 2 %. Calls of more than 24 rows
/// spill (30 rows in one call: 4.1). `kernels/leo/draft_head/PROVENANCE.md` has the table. Batched verifies and drafts of
/// 9 or more rows take another product where the launch qualified (`kernels::dspark_verify::native_head`).
const ROWS_FROM: usize = 8;
const ROWS_CALL: usize = 24;
const ROWS_RW: i32 = 2;
pub(crate) const HEAD_ROWS: KernelDef = KernelDef {
    name: "leo_head_rows",
    source: kernel_file!("leo/draft_head/head_rows.metal"),
    ..HEAD
};

/// The head kernel's setup for `rows` query rows of K = `k` on `n` weight rows (oMLX `head.py:59`): x f32
/// [1, R, K], w bf16 [N, K] -> y f32 [1, R, N]; the grid is the one-row grid (all rows share each weight load).
pub(crate) fn head_spec(n: usize, k: usize, rows: usize) -> Spec {
    let (n, k, r) = (n as i32, k as i32, rows as i32);
    Spec {
        inputs: vec![(vec![1, r, k], Dtype::F32), (vec![n, k], Dtype::BF16)],
        template: int_template([("N", n), ("K", k), ("KL", LANES), ("NQ", r)]),
        grid: [((n * LANES) as u32).div_ceil(64) * 64, 1, 1],
        threadgroup: [64, 1, 1],
        outputs: vec![(vec![1, r, n], Dtype::F32)],
    }
}

/// `x [R, K]` f32 (R >= 1) times `weight_half [N, K]` bf16 (this rank's rows) -> `[R, N]` f32, with the head
/// kernel (`NQ = R`; f32 `float4` dot per lane, simd-shuffle sum) below [`ROWS_FROM`] rows, else its multi-row twin
/// `leo_head_rows` in balanced calls of at most [`ROWS_CALL`] rows, joined. Each output row's bits are the census
/// kernel's one-row bits and do not depend on R, so the kernel choice and the split are exact.
pub fn half_logits_rows(x: &Array, weight_half: &Array) -> Result<Array> {
    let (xs, ws) = (x.shape(), weight_half.shape());
    ensure!(ws.len() == 2, "head weight must be [N, K], got {ws:?}");
    let (n, k) = (ws[0], ws[1]);
    ensure!(
        weight_half.dtype() == Dtype::BF16,
        "head weight must be bf16"
    );
    ensure!(x.dtype() == Dtype::F32, "head input must be f32");
    ensure!(
        xs.len() == 2 && xs[1] == k && xs[0] >= 1,
        "head input {xs:?} is not [R, K = {k}] with R >= 1"
    );
    ensure!(
        n > 0 && k > 0 && k % 4 == 0,
        "head N and K must be positive and K a multiple of 4 (got N={n}, K={k})"
    );
    let r = xs[0];
    if r as usize >= ROWS_FROM && n % ROWS_RW == 0 {
        return head_rows(x, weight_half);
    }
    static KERNEL: OnceLock<Mutex<MetalKernel>> = OnceLock::new();
    if KERNEL.get().is_none() {
        let _ = KERNEL.set(Mutex::new(HEAD.build()?));
    }
    let kernel = KERNEL
        .get()
        .expect("kernel set above")
        .lock()
        .map_err(|_| anyhow!("head kernel lock poisoned"))?;
    let max = MAX_ROWS as i32;
    let cuts: Vec<i32> = (max..r).step_by(MAX_ROWS).collect();
    let parts = ops::split_at(x, &cuts, 0)?
        .iter()
        .map(|x| {
            let r = x.shape()[0];
            let spec = head_spec(n as usize, k as usize, r as usize);
            let y = spec
                .call(&kernel, &[&reshape(x, &[1, r, k])?, weight_half])?
                .pop()
                .ok_or_else(|| anyhow!("head kernel returned no output"))?;
            reshape(&y, &[r, n])
        })
        .collect::<Result<Vec<_>>>()?;
    match parts.len() {
        1 => Ok(parts.into_iter().next().expect("one part")),
        _ => ops::concatenate(&parts.iter().collect::<Vec<_>>(), 0),
    }
}

/// [`half_logits_rows`] (checked shapes, N % [`ROWS_RW`] == 0) on `leo_head_rows`.
fn head_rows(x: &Array, weight_half: &Array) -> Result<Array> {
    let (r, n, k) = (x.shape()[0], weight_half.shape()[0], weight_half.shape()[1]);
    static KERNEL: OnceLock<Mutex<MetalKernel>> = OnceLock::new();
    if KERNEL.get().is_none() {
        let k = HEAD_ROWS.build()?;
        let _ = KERNEL.set(Mutex::new(k));
    }
    let kernel = KERNEL
        .get()
        .expect("kernel set above")
        .lock()
        .map_err(|_| anyhow!("head rows kernel lock poisoned"))?;
    let calls = (r as usize).div_ceil(ROWS_CALL);
    let per = (r as usize).div_ceil(calls) as i32;
    let cuts: Vec<i32> = (per..r).step_by(per as usize).collect();
    let parts = ops::split_at(x, &cuts, 0)?
        .iter()
        .map(|x| {
            let nq = x.shape()[0];
            let y = kernel.call(&leo_mlx::KernelCall {
                inputs: &[x, weight_half],
                template: &[
                    ("N", leo_mlx::TArg::Int(n)),
                    ("K", leo_mlx::TArg::Int(k)),
                    ("KL", leo_mlx::TArg::Int(LANES)),
                    ("NQ", leo_mlx::TArg::Int(nq)),
                    ("RW", leo_mlx::TArg::Int(ROWS_RW)),
                ],
                grid: [((n / ROWS_RW * LANES) as u32).div_ceil(64) * 64, 1, 1],
                threadgroup: [64, 1, 1],
                out_shapes: &[&[nq, n]],
                out_dtypes: &[Dtype::F32],
                init_value: None,
            })?;
            y.into_iter()
                .next()
                .ok_or_else(|| anyhow!("head rows kernel returned no output"))
        })
        .collect::<Result<Vec<_>>>()?;
    match parts.len() {
        1 => Ok(parts.into_iter().next().expect("one part")),
        _ => ops::concatenate(&parts.iter().collect::<Vec<_>>(), 0),
    }
}

/// `x [K]` f32 times `weight_half [N, K]` bf16 (this rank's rows) -> `[N]` f32: [`half_logits_rows`] of one row.
pub fn half_logits(x: &Array, weight_half: &Array) -> Result<Array> {
    let ws = weight_half.shape();
    ensure!(ws.len() == 2, "head weight must be [N, K], got {ws:?}");
    let k = ws[1];
    ensure!(
        x.shape().iter().product::<i32>() == k,
        "head input {:?} does not match K = {k}",
        x.shape()
    );
    reshape(
        &half_logits_rows(&reshape(x, &[1, k])?, weight_half)?,
        &[ws[0]],
    )
}

/// The full logits `[vocab]` from the ranks' halves gathered in rank order (`[size, vocab / size]`).
pub fn join(gathered: &Array, vocab: i32) -> Result<Array> {
    let s = gathered.shape();
    ensure!(
        s.len() == 2 && s[0] > 0 && s[0] * s[1] == vocab,
        "gathered halves {s:?} do not make {vocab} logits"
    );
    reshape(gathered, &[vocab])
}

/// Logits `[vocab]` f32 of the normed hidden state `x` (`[dim]`, bf16 or f32), replicated on every rank.
/// `weight_half` is this rank's `[vocab / size, dim]` rows of `head.weight`.
pub fn project(x: &Array, weight_half: &Array, comm: &dyn Collective) -> Result<Array> {
    let half = weight_half.shape()[0];
    let vocab = half * i32::try_from(comm.size())?;
    let x = if x.dtype() == Dtype::F32 {
        x.clone()
    } else {
        astype(x, Dtype::F32)?
    };
    let y = half_logits(&x, weight_half)?;
    let g = comm.all_gather(&reshape(&y, &[1, half])?)?;
    join(&g, vocab)
}

/// `norm(hc_pre(h, pre))` as oMLX computes it (`language.py` `hc_pre` and `norm`): the streams' pre-mix
/// `sum_k(h.f32 * pre[k])` rounded to bf16, then in f32 `x * rsqrt(mean(x * x) + eps) * weight`, rounded to
/// bf16 once. `h` is bf16 `[hc, dim]`, `pre` f32 `[hc]`, `weight` bf16 `[dim]`; the result is bf16 `[dim]`.
pub fn final_norm(h: &Array, pre: &Array, weight: &Array, eps: f32) -> Result<Array> {
    let mixed = sum(
        &multiply(&astype(h, Dtype::F32)?, &expand_dims(pre, &[-1])?)?,
        &[-2],
        false,
    )?;
    let x = astype(&astype(&mixed, h.dtype())?, Dtype::F32)?;
    let ms = mean(&multiply(&x, &x)?, &[-1], true)?;
    let inv = rsqrt(&add(&ms, &Array::from_slice(&[eps], &[]))?)?;
    let w = astype(weight, Dtype::F32)?;
    astype(&multiply(&multiply(&x, &inv)?, &w)?, h.dtype())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::census::{self, ints, ints3, template};
    use serde_json::Value;

    fn elements(t: &Value) -> i64 {
        ints(&t["shape"]).into_iter().map(i64::from).product()
    }

    /// [`head_spec`] equals every recorded call of the head kernel in the DSpark census: decode (NQ = 1), the
    /// draft heads and the verify blocks (NQ = R = 2 ..= 6). x and y are row-contiguous, so their recorded shapes
    /// are compared by element count; the weight's shape, template, grid and threadgroup exactly.
    #[test]
    fn head_spec_matches_census() {
        census::check_def(census::dspark(), &HEAD);
        let (mut nq, mut verify) = (std::collections::BTreeSet::new(), 0);
        for call in census::dspark_calls(HEAD.name) {
            let w = ints(&call["inputs"][1]["shape"]);
            let (x, y) = (&call["inputs"][0], &call["outputs"][0]);
            let r = elements(x) / i64::from(w[1]);
            let spec = head_spec(w[0] as usize, w[1] as usize, r as usize);
            let what = format!("{:?}", call["at"].get(0));
            assert_eq!(elements(x), r * i64::from(w[1]), "{what}");
            assert_eq!(spec.inputs[1].0, [w[0], w[1]], "{what}");
            let size = |s: &[i32]| s.iter().map(|&d| i64::from(d)).product::<i64>();
            assert_eq!(size(&spec.inputs[0].0), elements(x), "{what}");
            assert_eq!(size(&spec.outputs[0].0), elements(y), "{what}");
            assert_eq!(
                (x["dtype"].as_str(), y["dtype"].as_str()),
                (Some("float32"), Some("float32"))
            );
            assert_eq!(spec.template, template(&call["template"]), "{what}");
            assert_eq!(spec.grid, ints3(&call["grid"]), "{what}");
            assert_eq!(spec.threadgroup, ints3(&call["threadgroup"]), "{what}");
            assert!(call["init_value"].is_null(), "{what}");
            nq.insert(r);
            verify += call["at"]
                .as_array()
                .unwrap()
                .iter()
                .any(|a| a.as_str().unwrap().contains(":verify_R")) as usize;
        }
        assert_eq!(nq, (1..=6).collect(), "NQ values");
        assert!(verify >= 5, "{verify} verify head calls");
    }

    /// Every row of a call of 2 to 40 rows (the census kernel below 8 rows, `leo_head_rows` in one or two calls from
    /// 8) is bit-equal to the same row's one-row census call; with an odd N (the census kernel at every R, in calls of
    /// at most 16 rows) too.
    #[test]
    fn rows_equal_their_one_row_calls() {
        let _gpu = leo_mlx::test::gpu_lock();
        let (n, k) = (300usize, 256usize);
        let mut s = 0x9e37_79b9_u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s % 2001) as f32 / 1000.0 - 1.0
        };
        let wv: Vec<f32> = (0..n * k).map(|_| next()).collect();
        let w = astype(&Array::from_slice(&wv, &[n as i32, k as i32]), Dtype::BF16).unwrap();
        let xv: Vec<f32> = (0..40 * k).map(|_| next()).collect();
        let x = Array::from_slice(&xv, &[40, k as i32]);
        let rows = |r: i32| {
            let x = ops::slice(&x, &[0, 0], &[r, k as i32], &[1, 1]).unwrap();
            let y = half_logits_rows(&ops::contiguous(&x).unwrap(), &w).unwrap();
            assert_eq!(y.shape(), [r, n as i32]);
            y.to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        // every row of x on its own (the census kernel's one-row call)
        let one = rows(1);
        assert_eq!(one.len(), n);
        let single: Vec<u32> = (0..40)
            .flat_map(|j| {
                let row = ops::slice(&x, &[j, 0], &[j + 1, k as i32], &[1, 1]).unwrap();
                let y = half_logits_rows(&ops::contiguous(&row).unwrap(), &w).unwrap();
                y.to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            })
            .collect();
        for r in [2, 7, 8, 12, 16, 17, 21, 24, 25, 32, 40] {
            assert_eq!(
                rows(r),
                &single[..r as usize * n],
                "a {r}-row call against one-row calls"
            );
        }
        // an odd N keeps the census kernel, in calls of at most 16 rows
        let w_odd = ops::slice(&w, &[0, 0], &[n as i32 - 1, k as i32], &[1, 1]).unwrap();
        let w_odd = ops::contiguous(&w_odd).unwrap();
        let y = half_logits_rows(&x, &w_odd).unwrap();
        let got: Vec<u32> = y
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        for j in [0usize, 16, 39] {
            let at = j * n;
            assert_eq!(
                &got[j * (n - 1)..(j + 1) * (n - 1)],
                &single[at..at + n - 1],
                "odd N row {j}"
            );
        }
    }
}
