//! The prefill router's selection and route sort (`kernels/leo/routes/`, Leo's own kernels outside the census;
//! docs/kernels.md, "Prefill routes"):
//! - `leo_route_select`: each row's top experts and route weights from the logits, bit for bit what the reference's
//!   score, bias, full `argsort`, slice, take and normalisation give (`LG.Gate.__call__`), without the sort;
//! - `leo_route_scatter`: the inverse permutation, token, expert and weight of the routes sorted by expert.
use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, TArg};

use super::def::{KernelDef, Launch, check_tensor, kernel_file};

/// Threads of a row's threadgroup in `leo_route_select`: four simdgroups.
const SELECT_THREADS: u32 = 128;
/// Threads per threadgroup of `leo_route_scatter`.
const SCATTER_THREADS: u32 = 256;

const SELECT: KernelDef = KernelDef {
    name: "leo_route_select",
    inputs: &["raw", "bias", "bias_vl", "mask", "scale"],
    outputs: &["idx", "weights"],
    source: kernel_file!("leo/routes/select.metal"),
    header: Some(kernel_file!("leo/routes/routes.h")),
};

const SCATTER: KernelDef = KernelDef {
    name: "leo_route_scatter",
    inputs: &["order", "ids", "route_weights"],
    outputs: &["inverse", "token", "expert", "weight"],
    source: kernel_file!("leo/routes/scatter.metal"),
    header: None,
};

/// The routes of one [`RouteKernels::scatter`], each [R] in the order of the sort: the inverse u32 is the exception,
/// it gives each route's place in that order, in token-major route order.
pub(crate) struct Scattered {
    pub inverse: Array,
    pub token: Array,
    pub expert: Array,
    pub weight: Array,
}

/// The two kernels, built once.
pub(crate) struct RouteKernels {
    select: MetalKernel,
    scatter: MetalKernel,
    /// The mask input of a call without image rows (not read).
    no_mask: Array,
}

impl RouteKernels {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            select: SELECT.build()?,
            scatter: SCATTER.build()?,
            no_mask: Array::from_slice(&[false], &[1]),
        })
    }

    /// The `topk` experts of each row of the logits `raw` f32 [1, L, E] (ids u32 [1, L, topk], best first) and their
    /// route weights f32 [1, L, topk]. A row's order is that of `argsort(-(score + bias))`, score =
    /// `sqrt(logaddexp(raw, 0))`: the lower id first among equal scores, NaN last. Its weights are the unbiased
    /// scores over their sum + 1e-20, times `scale` f32 [1]. `bias` is f32 [E]; `image` is (mask bool [1, L, 1],
    /// bias_vl f32 [E]): the rows it marks add `bias_vl` instead.
    pub(crate) fn select(
        &self,
        raw: &Array,
        bias: &Array,
        image: Option<(&Array, &Array)>,
        topk: i32,
        scale: &Array,
    ) -> Result<(Array, Array)> {
        let s = raw.shape();
        ensure!(
            s.len() == 3 && s[0] == 1 && s[1] > 0 && raw.dtype() == Dtype::F32,
            "route select: logits {s:?} {:?}, expected f32 [1, L, experts]",
            raw.dtype()
        );
        let (l, e) = (s[1], s[2]);
        ensure!(
            (1..=32).contains(&topk) && topk <= e,
            "route select: top-{topk} of {e} experts"
        );
        check_tensor("route select: bias", bias, &[e], Dtype::F32)?;
        check_tensor("route select: scale", scale, &[1], Dtype::F32)?;
        if let Some((mask, bias_vl)) = image {
            check_tensor("route select: image mask", mask, &[1, l, 1], Dtype::Bool)?;
            check_tensor("route select: bias_vl", bias_vl, &[e], Dtype::F32)?;
        }
        let (mask, bias_vl) = image.unwrap_or((&self.no_mask, bias));
        let out = vec![1, l, topk];
        let launch = Launch {
            template: vec![
                ("E", TArg::Int(e)),
                ("K", TArg::Int(topk)),
                ("IMAGE", TArg::Bool(image.is_some())),
            ],
            grid: [u32::try_from(l)? * SELECT_THREADS, 1, 1],
            threadgroup: [SELECT_THREADS, 1, 1],
            outputs: vec![(out.clone(), Dtype::U32), (out, Dtype::F32)],
        };
        let out = launch.call(&self.select, &[raw, bias, bias_vl, mask, scale])?;
        let [idx, weights] = <[Array; 2]>::try_from(out).expect("two outputs");
        Ok((idx, weights))
    }

    /// The routes `ids` u32 [R] and `weights` f32 [R] (token-major, `topk` per token) in the order `order` u32 [R], a
    /// permutation of the routes.
    pub(crate) fn scatter(
        &self,
        order: &Array,
        ids: &Array,
        weights: &Array,
        topk: i32,
    ) -> Result<Scattered> {
        let s = order.shape();
        ensure!(
            s.len() == 1 && s[0] > 0 && topk > 0,
            "route scatter: order {s:?}"
        );
        check_tensor("route scatter: order", order, &s, Dtype::U32)?;
        check_tensor("route scatter: ids", ids, &s, Dtype::U32)?;
        check_tensor("route scatter: weights", weights, &s, Dtype::F32)?;
        let launch = Launch {
            template: vec![("K", TArg::Int(topk))],
            grid: [u32::try_from(s[0])?, 1, 1],
            threadgroup: [SCATTER_THREADS, 1, 1],
            outputs: [Dtype::U32, Dtype::U32, Dtype::U32, Dtype::F32]
                .map(|t| (s.clone(), t))
                .to_vec(),
        };
        let out = launch.call(&self.scatter, &[order, ids, weights])?;
        let [inverse, token, expert, weight] = <[Array; 4]>::try_from(out).expect("four outputs");
        Ok(Scattered {
            inverse,
            token,
            expert,
            weight,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dspark::verify::tests::assert_bits;
    use leo_mlx::ops;

    /// Row counts around the groups of 16, 32, 64 and 128 rows, a prompt's last chunk, a full chunk and one past it.
    const ROWS: [i32; 17] = [
        1, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2000, 4096, 4224,
    ];

    fn scalar(v: f32) -> Array {
        Array::from_slice(&[v], &[])
    }

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed;
        move || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    /// The router after its matmul as the reference builds it from MLX's ops (`LG.Gate.__call__`): what
    /// `leo_route_select` replaces.
    fn select_ops(
        raw: &Array,
        bias: &Array,
        image: Option<(&Array, &Array)>,
        topk: i32,
        scale: f32,
    ) -> (Array, Array) {
        let l = raw.shape()[1];
        let scores = ops::sqrt(&ops::logaddexp(raw, &scalar(0.0)).unwrap()).unwrap();
        let bias = match image {
            None => bias.clone(),
            Some((mask, vl)) => ops::where_(mask, vl, bias).unwrap(),
        };
        let biased = ops::add(&scores, &bias).unwrap();
        let order = ops::argsort(&ops::negative(&biased).unwrap(), -1).unwrap();
        let idx = ops::slice(&order, &[0, 0, 0], &[1, l, topk], &[1, 1, 1]).unwrap();
        let weights = ops::take_along_axis(&scores, &idx, -1).unwrap();
        let sum = ops::sum(&weights, &[-1], true).unwrap();
        let total = ops::add(&sum, &scalar(1e-20)).unwrap();
        let weights = ops::multiply(&ops::divide(&weights, &total).unwrap(), &scalar(scale));
        (idx, weights.unwrap())
    }

    /// The routes sorted by expert as the reference builds them from MLX's ops (`LG.MoE.__call__`): what the first
    /// argsort and `leo_route_scatter` replace.
    fn sort_ops(ids: &Array, weights: &Array, topk: i32) -> [Array; 4] {
        let order = ops::argsort(ids, 0).unwrap();
        let k = Array::from_slice(&[topk as u32], &[]);
        [
            ops::argsort(&order, 0).unwrap(),
            ops::floor_divide(&order, &k).unwrap(),
            ops::take(ids, &order, 0).unwrap(),
            ops::take(weights, &order, 0).unwrap(),
        ]
    }

    /// Both kernels against the ops on one set of logits; `what` names the case.
    fn check(
        k: &RouteKernels,
        what: &str,
        raw: &Array,
        bias: &Array,
        image: Option<(&Array, &Array)>,
        topk: i32,
    ) {
        let (idx, weights) = k
            .select(raw, bias, image, topk, &Array::from_slice(&[1.5f32], &[1]))
            .unwrap();
        let (want_idx, want_weights) = select_ops(raw, bias, image, topk, 1.5);
        assert_bits(&format!("{what}: ids"), &idx, &want_idx);
        assert_bits(&format!("{what}: weights"), &weights, &want_weights);
        let flat = ops::reshape(&idx, &[-1]).unwrap();
        let w = ops::reshape(&weights, &[-1]).unwrap();
        let order = ops::argsort(&flat, 0).unwrap();
        let got = k.scatter(&order, &flat, &w, topk).unwrap();
        let want = sort_ops(&flat, &w, topk);
        for (name, got, want) in [
            ("inverse", &got.inverse, &want[0]),
            ("token", &got.token, &want[1]),
            ("expert", &got.expert, &want[2]),
            ("weight", &got.weight, &want[3]),
        ] {
            assert_bits(&format!("{what}: {name}"), got, want);
        }
    }

    /// Bytes equal to the ops at every row count of [`ROWS`], for the model's 384 experts and the reduced model's 16,
    /// text rows and alternating image rows, on logits of a router's range; and once for 195 experts, two a thread, so
    /// that the last simdgroup holds three, fewer than the six it picks.
    #[test]
    fn matches_the_ops_at_every_row_count() {
        let _g = leo_mlx::test::gpu_lock();
        let k = RouteKernels::new().unwrap();
        let mut next = rng(21);
        let (most, wide) = (4224usize, 384usize);
        let pool: Vec<f32> = (0..most * wide)
            .map(|_| (next() % 2_000_001) as f32 / 1e5 - 12.0)
            .collect();
        for (experts, rows) in [(384i32, &ROWS[..]), (16, &ROWS), (195, &[33])] {
            let e = experts as usize;
            let mut bias = || -> Array {
                let v: Vec<f32> = (0..e)
                    .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
                    .collect();
                Array::from_slice(&v, &[experts])
            };
            let (bias, vl) = (bias(), bias());
            for &l in rows {
                let n = l as usize;
                let raw = Array::from_slice(&pool[..n * e], &[1, l, experts]);
                check(&k, &format!("{l} x {experts}"), &raw, &bias, None, 6);
                let mask: Vec<bool> = (0..n).map(|p| p % 2 == 1).collect();
                let mask = Array::from_slice(&mask, &[1, l, 1]);
                let what = format!("{l} x {experts}, image rows");
                check(&k, &what, &raw, &bias, Some((&mask, &vl)), 6);
            }
        }
    }

    /// Bytes equal to the ops on ties (few distinct logits, all equal, both zeros after the bias), NaN (some, five
    /// good experts left, all), infinities, zeros, subnormals and the scores' whole f32 range, and NaN, infinite and
    /// subnormal biases.
    #[test]
    fn matches_the_ops_on_special_values() {
        let _g = leo_mlx::test::gpu_lock();
        let k = RouteKernels::new().unwrap();
        let mut next = rng(22);
        const L: usize = 64;
        let special = [
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            f32::MAX,
            f32::MIN,
            1.0,
            -87.5,
            -104.0,
        ];
        for experts in [384i32, 16] {
            let e = experts as usize;
            let n = L * e;
            type Logits<'a> = Box<dyn FnMut(&mut dyn FnMut() -> u64, usize) -> f32 + 'a>;
            let cases: Vec<(&str, Logits)> = vec![
                ("few values", Box::new(|r, _| (r() % 5) as f32 / 2.0 - 1.0)),
                ("one value", Box::new(|_, _| 0.25)),
                ("very negative", Box::new(|r, _| -((r() % 200) as f32))),
                (
                    "special values",
                    Box::new(|r, _| special[(r() % special.len() as u64) as usize]),
                ),
                (
                    "a few special values",
                    Box::new(|r, _| match r() % 64 {
                        0 => special[(r() % special.len() as u64) as usize],
                        v => v as f32 / 8.0 - 4.0,
                    }),
                ),
                (
                    "five numbers a row",
                    Box::new(|_, i| {
                        if i % e < 10 && i % 2 == 1 {
                            (i % 3) as f32
                        } else {
                            f32::NAN
                        }
                    }),
                ),
                ("all NaN", Box::new(|_, _| f32::NAN)),
                ("any bits", Box::new(|r, _| f32::from_bits(r() as u32))),
            ];
            let zero = vec![0.0f32; e];
            let random: Vec<f32> = (0..e).map(|_| (next() % 9) as f32 / 4.0 - 1.0).collect();
            // the score of the logit 0.25 cancels against this bias: sums of +0 and, negated, -0
            let cancel = -(0.25f64.exp().ln_1p().sqrt()) as f32;
            let cancel: Vec<f32> = (0..e)
                .map(|i| if i % 3 == 0 { cancel } else { -40.0 })
                .collect();
            let odd: Vec<f32> = (0..e).map(|i| special[i % special.len()]).collect();
            let biases = [
                ("no bias", zero),
                ("coarse bias", random),
                ("cancelling bias", cancel),
                ("special bias", odd),
            ];
            for (cname, mut logit) in cases {
                let v: Vec<f32> = (0..n).map(|i| logit(&mut next, i)).collect();
                let raw = Array::from_slice(&v, &[1, L as i32, experts]);
                for (i, (bname, bias)) in biases.iter().enumerate() {
                    let what = format!("{cname}, {bname}, {experts} experts");
                    let bias = Array::from_slice(bias, &[experts]);
                    check(&k, &what, &raw, &bias, None, 6);
                    let vl = Array::from_slice(&biases[(i + 1) % biases.len()].1, &[experts]);
                    let mask: Vec<bool> = (0..L).map(|p| p % 3 == 0).collect();
                    let mask = Array::from_slice(&mask, &[1, L as i32, 1]);
                    let what = format!("{what}, image rows");
                    check(&k, &what, &raw, &bias, Some((&mask, &vl)), 6);
                }
            }
        }
    }

    #[test]
    fn bad_inputs_are_refused() {
        let _g = leo_mlx::test::gpu_lock();
        let k = RouteKernels::new().unwrap();
        let scale = Array::from_slice(&[1.5f32], &[1]);
        let raw = ops::zeros(&[1, 4, 16], Dtype::F32).unwrap();
        let bias = ops::zeros(&[16], Dtype::F32).unwrap();
        let mask = Array::from_slice(&[true; 3], &[1, 3, 1]);
        let select = |raw: &Array, bias: &Array, image, topk| {
            k.select(raw, bias, image, topk, &scale).map(|_| ())
        };
        assert!(select(&raw, &bias, None, 6).is_ok());
        assert!(select(&raw, &bias, None, 17).is_err(), "more than all");
        assert!(select(&raw, &scale, None, 6).is_err(), "a short bias");
        assert!(
            select(&raw, &bias, Some((&mask, &bias)), 6).is_err(),
            "a short mask"
        );
        let half = ops::astype(&raw, Dtype::BF16).unwrap();
        assert!(select(&half, &bias, None, 6).is_err(), "bf16 logits");
    }
}
