//! Prefill FFN kernels: the MoE half-block and the Engram projection on L rows. Leo's own:
//! - `leo_swiglu_fp8` (`kernels/leo/swiglu/`; docs/kernels.md, "Prefill SwiGLU"): SwiGLU with the limit, the optional
//!   per-row route weight, then the fp8 act-quant of the down projection's input, eight values per thread; the bytes of
//!   the census's `v41_swiglu_fp8_activation`.
//!
//! oMLX's metal kernels, from the prefill census (`kernels/omlx/prefill/`, `kernels/manifest-prefill.json`;
//! docs/kernels-prefill.md):
//! - `v41_paired_swiglu_fp8_activation` (`activation.py:99`, `quantize_paired_swiglu_activation`): the same SwiGLU on
//!   gate and up concatenated per row, as the native pair kernel writes them;
//! - `v41_unpermute_reduce` (`routing.py:22`, `combine_sorted_experts`): the six sorted routed rows of each token
//!   summed in fp32 with the shared expert's row;
//! - `deepseek_v4_mxfp4_block_builder_e{NE}_bm{BM}` (`deepseek_v4/switch_layers.py` `_mxfp4_block_builder`): the block
//!   list of the sorted routes for the native mxfp4 block kernels (oMLX's path below 1024 routes; Leo's prefill runs
//!   the tensor unit there and keeps the native blocks for measurement, `prefill::ffn::MoePath::Native`);
//! - `v41_mxfp8_gemv_one_row` / `v41_mxfp8_gemv_rows` / `v41_mxfp8_gemv_each_row` (`gemv.py` `mxfp8_gemv` for 1
//!   or 4/5 rows, `mxfp8_gemv_each` for the Engram's 2..=8 rows): MXFP8 projections MLX's quantized_matmul would run with another kernel.
use anyhow::{Result, ensure};
use leo_mlx::ops::{self, Quantized};
use leo_mlx::{Array, Dtype, MetalKernel, TArg};

use super::def::{KernelDef, Launch, check_tensor, kernel_file};
use crate::kernels::ffn::Mx;

/// Element count of a shape, as a kernel grid (u32).
fn grid_of(shape: &[i32]) -> Result<u32> {
    let n = shape
        .iter()
        .try_fold(1u32, |n, &d| n.checked_mul(u32::try_from(d).ok()?));
    n.ok_or_else(|| anyhow::anyhow!("shape {shape:?} has too many elements for one grid"))
}

fn last(shape: &[i32]) -> i32 {
    *shape.last().unwrap_or(&0)
}

/// The block size of the native mxfp4 block kernels below 16,384 routes and its kernel variant
/// (`switch_layers._block_config`: `_DEEPSEEK_MXFP4_SMALL_BLOCK_BM`, `..._VARIANT`); oMLX uses the native kernels only
/// below 1024 routes on a NAX GPU, so the large blocks never run (Leo only when forced to the native path).
pub(crate) const BLOCK_BM: i32 = 16;
pub(crate) const BLOCK_VARIANT: i32 = 1;

const ELEMENTWISE: [u32; 3] = [256, 1, 1];
const GEMV: [u32; 3] = [32, 2, 1];
const BF16: TArg = TArg::Dtype(Dtype::BF16);

/// Values per thread of `leo_swiglu_fp8`.
const SWIGLU_WIDTH: u32 = 8;

const SWIGLU: KernelDef = KernelDef {
    name: "leo_swiglu_fp8",
    inputs: &["gate", "up", "weights", "limit"],
    outputs: &["y"],
    source: kernel_file!("leo/swiglu/swiglu.metal"),
    header: None,
};

/// `leo_swiglu_fp8` on gate [.., D], D a multiple of 32.
pub(crate) fn swiglu_launch(gate: &[i32], weighted: bool) -> Result<Launch> {
    Ok(Launch {
        template: vec![
            ("T", BF16),
            ("D", TArg::Int(last(gate))),
            ("WEIGHTED", TArg::Bool(weighted)),
        ],
        grid: [grid_of(gate)? / SWIGLU_WIDTH, 1, 1],
        threadgroup: ELEMENTWISE,
        outputs: vec![(gate.to_vec(), Dtype::BF16)],
    })
}

/// `quantize_paired_swiglu_activation(pair, weights, bf16, limit)`: pair [.., 2 D] (gate | up per row).
pub(crate) fn paired_swiglu_launch(pair: &[i32], weighted: bool) -> Result<Launch> {
    let d = last(pair) / 2;
    let mut out = pair.to_vec();
    if let Some(l) = out.last_mut() {
        *l = d;
    }
    Ok(Launch {
        template: vec![
            ("T", BF16),
            ("D", TArg::Int(d)),
            ("WEIGHTED", TArg::Bool(weighted)),
        ],
        grid: [grid_of(&out)?, 1, 1],
        threadgroup: ELEMENTWISE,
        outputs: vec![(out, Dtype::BF16)],
    })
}

/// `combine_sorted_experts(routed, inverse, shared)`: shared [1, L, D], K routes per row.
pub(crate) fn unpermute_launch(shared: &[i32], k: i32) -> Result<Launch> {
    Ok(Launch {
        template: vec![
            ("T", BF16),
            ("D", TArg::Int(last(shared))),
            ("K", TArg::Int(k)),
        ],
        grid: [grid_of(shared)?, 1, 1],
        threadgroup: ELEMENTWISE,
        outputs: vec![(shared.to_vec(), Dtype::BF16)],
    })
}

/// `_build_mxfp4_blocks(indices, num_experts, bm)`: `routes` sorted expert ids.
pub(crate) fn block_builder_launch(routes: i32, n_experts: i32, bm: i32) -> Result<Launch> {
    let max_blocks = (routes + bm - 1) / bm + n_experts;
    let ne = u32::try_from(n_experts)?;
    Ok(Launch {
        template: vec![
            ("NUM_EXPERTS", TArg::Int(n_experts)),
            ("BM", TArg::Int(bm)),
            ("M", TArg::Int(routes)),
            ("MAX_BLOCKS", TArg::Int(max_blocks)),
        ],
        grid: [ne, 1, 1],
        threadgroup: [ne, 1, 1],
        outputs: vec![(vec![max_blocks, 3], Dtype::I32), (vec![1], Dtype::I32)],
    })
}

/// `mxfp8_gemv`'s one-row kernel: x bf16 [.., 1, K] against a weight of `n` rows.
pub(crate) fn gemv_one_launch(x: &[i32], n: i32) -> Result<Launch> {
    let mut out = x.to_vec();
    if let Some(l) = out.last_mut() {
        *l = n;
    }
    Ok(Launch {
        template: vec![("T", BF16), ("K", TArg::Int(last(x)))],
        grid: [32, u32::try_from(n)?, 1],
        threadgroup: GEMV,
        outputs: vec![(out, Dtype::BF16)],
    })
}
/// `mxfp8_gemv`'s 4/5-row kernel: x bf16 [.., M, K] against a weight of `n` rows.
pub(crate) fn gemv_rows_launch(x: &[i32], n: i32) -> Result<Launch> {
    let (m, k) = (x[x.len() - 2], last(x));
    let mut out = x.to_vec();
    if let Some(l) = out.last_mut() {
        *l = n;
    }
    Ok(Launch {
        template: vec![
            ("T", BF16),
            ("K", TArg::Int(k)),
            ("N", TArg::Int(n)),
            ("M", TArg::Int(m)),
        ],
        grid: [32, u32::try_from((n + 7) / 8 * 2)?, 1],
        threadgroup: GEMV,
        outputs: vec![(out, Dtype::BF16)],
    })
}

/// `mxfp8_gemv_each`: x bf16 [M, K], M <= 8, against a weight of `n` rows.
pub(crate) fn gemv_each_launch(x: &[i32], n: i32) -> Result<Launch> {
    Ok(Launch {
        template: vec![
            ("T", BF16),
            ("K", TArg::Int(x[1])),
            ("N", TArg::Int(n)),
            ("M", TArg::Int(x[0])),
        ],
        grid: [32, u32::try_from(n)?, 1],
        threadgroup: GEMV,
        outputs: vec![(vec![x[0], n], Dtype::BF16)],
    })
}

fn run1(k: &MetalKernel, inputs: &[&Array], l: &Launch) -> Result<Array> {
    Ok(l.call(k, inputs)?.pop().expect("one output"))
}

fn kernel(
    name: &str,
    inputs: &[&str],
    outputs: &[&str],
    source: &str,
    header: &str,
) -> Result<MetalKernel> {
    MetalKernel::new(name, inputs, outputs, source, header, true, false)
}

/// An MXFP8 matrix (group 32) as `quantized_matmul` takes it.
pub(crate) fn mxfp8(m: &Mx) -> Quantized<'_> {
    Quantized {
        w: &m.weight,
        scales: &m.scales,
        biases: None,
        group_size: 32,
        bits: 8,
        mode: "mxfp8",
    }
}

/// The prefill FFN kernels, built once.
pub(crate) struct PrefillFfnKernels {
    swiglu: MetalKernel,
    paired_swiglu: MetalKernel,
    unpermute: MetalKernel,
    block_builder: MetalKernel,
    /// the shared expert's dense MXFP8 projections
    pub gemv: Mxfp8Gemv,
    n_experts: i32,
    /// `mx.ones((1,))`: the weights input of an unweighted SwiGLU.
    one: Array,
}

impl PrefillFfnKernels {
    /// The kernels; the block builder is instantiated for `n_experts` routed experts, as oMLX names it per model.
    pub(crate) fn new(n_experts: i32) -> Result<Self> {
        ensure!(
            (1..=1024).contains(&n_experts),
            "block builder: {n_experts} experts (one thread each in one threadgroup)"
        );
        Ok(Self {
            swiglu: SWIGLU.build()?,
            paired_swiglu: kernel(
                "v41_paired_swiglu_fp8_activation",
                &["pair", "weights", "limit"],
                &["y"],
                include_str!(
                    "../../../../kernels/omlx/prefill/v41_paired_swiglu_fp8_activation.metal"
                ),
                "",
            )?,
            unpermute: kernel(
                "v41_unpermute_reduce",
                &["x", "order", "shared"],
                &["y"],
                include_str!("../../../../kernels/omlx/prefill/v41_unpermute_reduce.metal"),
                "",
            )?,
            // the census recorded the reduced model's instance (16 experts); the text is the same for any count
            block_builder: kernel(
                &format!("deepseek_v4_mxfp4_block_builder_e{n_experts}_bm{BLOCK_BM}"),
                &["indices"],
                &["block_meta", "block_count"],
                include_str!(
                    "../../../../kernels/omlx/prefill/deepseek_v4_mxfp4_block_builder_e16_bm16.metal"
                ),
                "",
            )?,
            gemv: Mxfp8Gemv::new()?,
            n_experts,
            one: Array::from_slice(&[1.0f32], &[1]),
        })
    }

    /// The route weights input of a SwiGLU kernel: f32 with one value per row of `rows`, or the unweighted dummy.
    fn weights<'a>(&'a self, weights: Option<&'a Array>, rows: u32) -> Result<&'a Array> {
        Ok(match weights {
            Some(w) => {
                ensure!(
                    w.dtype() == Dtype::F32 && grid_of(&w.shape())? == rows,
                    "swiglu weights {:?} {:?} for {rows} rows",
                    w.dtype(),
                    w.shape()
                );
                w
            }
            None => &self.one,
        })
    }

    /// The down projection's input bf16 (gate's shape): `quantize(silu(min(gate, limit)) · clip(up, ±limit) · w)`
    /// from gate and up bf16 [.., D]; `weights` f32 with one value per row of D (the route weights), or None (the
    /// shared expert: the kernel reads a dummy [1] and does not weight). `limit` is f32 [1].
    pub(crate) fn swiglu(
        &self,
        gate: &Array,
        up: &Array,
        weights: Option<&Array>,
        limit: &Array,
    ) -> Result<Array> {
        let shape = gate.shape();
        check_tensor("swiglu up", up, &shape, Dtype::BF16)?;
        check_tensor("swiglu gate", gate, &shape, Dtype::BF16)?;
        check_tensor("swiglu limit", limit, &[1], Dtype::F32)?;
        let d = last(&shape);
        ensure!(d > 0 && d % 32 == 0, "swiglu width {d}");
        let w = self.weights(weights, grid_of(&shape)? / d as u32)?;
        let l = swiglu_launch(&shape, weights.is_some())?;
        run1(&self.swiglu, &[gate, up, w, limit], &l)
    }

    /// The SwiGLU of `pair` bf16 [.., 2 D] (gate then up in each row) -> bf16 [.., D], as [`Self::swiglu`].
    pub(crate) fn paired_swiglu(
        &self,
        pair: &Array,
        weights: Option<&Array>,
        limit: &Array,
    ) -> Result<Array> {
        let shape = pair.shape();
        ensure!(
            pair.dtype() == Dtype::BF16,
            "paired swiglu of {:?}",
            pair.dtype()
        );
        check_tensor("swiglu limit", limit, &[1], Dtype::F32)?;
        let d = last(&shape) / 2;
        ensure!(d > 0 && d % 32 == 0, "paired swiglu width {}", last(&shape));
        let w = self.weights(weights, grid_of(&shape)? / last(&shape) as u32)?;
        let l = paired_swiglu_launch(&shape, weights.is_some())?;
        run1(&self.paired_swiglu, &[pair, w, limit], &l)
    }

    /// `routed` bf16 [6 L, 1, D] in sorted route order, `inverse` u32 [6 L] (each route's place in that order, in
    /// token-major route order), `shared` bf16 [1, L, D] -> bf16 [1, L, D]: per token the fp32 sum of its six routed
    /// rows, plus the shared row, rounded once.
    pub(crate) fn unpermute_reduce(
        &self,
        routed: &Array,
        inverse: &Array,
        shared: &Array,
        k: i32,
    ) -> Result<Array> {
        let s = shared.shape();
        ensure!(s.len() == 3 && s[0] == 1, "unpermute_reduce shared {s:?}");
        let routes = s[1] * k;
        check_tensor("unpermute_reduce shared", shared, &s, Dtype::BF16)?;
        check_tensor(
            "unpermute_reduce routed",
            routed,
            &[routes, 1, s[2]],
            Dtype::BF16,
        )?;
        check_tensor("unpermute_reduce inverse", inverse, &[routes], Dtype::U32)?;
        let l = unpermute_launch(&s, k)?;
        run1(&self.unpermute, &[routed, inverse, shared], &l)
    }

    /// The block list of the sorted expert ids `sorted` (any integer dtype, [routes]): (block_meta i32
    /// [max_blocks, 3] of (first route, expert, rows), entries past block_count unwritten; block_count i32 [1]), blocks
    /// of at most [`BLOCK_BM`] routes.
    pub(crate) fn block_list(&self, sorted: &Array) -> Result<(Array, Array)> {
        let s = sorted.shape();
        ensure!(s.len() == 1 && s[0] > 0, "block list of ids {s:?}");
        let ids = ops::astype(sorted, Dtype::I32)?;
        let l = block_builder_launch(s[0], self.n_experts, BLOCK_BM)?;
        let mut v = l.call(&self.block_builder, &[&ids])?;
        let count = v.pop().expect("two outputs");
        Ok((v.pop().expect("two outputs"), count))
    }
}

/// The kernel [`Mxfp8Gemv::project`] runs for a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    /// `v41_mxfp8_gemv_one_row`.
    OneRow,
    /// `v41_mxfp8_gemv_rows` (4 or 5 rows).
    Rows,
    /// MLX's `quantized_matmul`.
    Matmul,
}

/// Whether the gemv kernels take x bf16 [.., M, K] (leading axes of size 1) and `m` at all.
fn gemv_fits(x: &Array, m: &Mx) -> Result<bool> {
    let xs = x.shape();
    let ws = m.weight.shape();
    let (k, n) = (last(&xs), ws[0]);
    let rows = if xs.len() > 1 { xs[xs.len() - 2] } else { 1 };
    Ok(x.dtype() == Dtype::BF16
        && i64::from(grid_of(&xs)?) == i64::from(rows) * i64::from(k)
        && ws.len() == 2
        && m.weight.dtype() == Dtype::U32
        && ws[1] * 4 == k
        && m.scales.shape() == [n, k / 32]
        && k % 256 == 0)
}

/// `mxfp8_gemv`'s choice for x [.., M, K] and `m` (see [`Mxfp8Gemv::project`]).
fn family(x: &Array, m: &Mx) -> Result<Family> {
    let xs = x.shape();
    let (k, n) = (last(&xs), m.weight.shape()[0]);
    let rows = if xs.len() > 1 { xs[xs.len() - 2] } else { 1 };
    let fits = gemv_fits(x, m)?;
    Ok(
        if fits && rows == 1 && n % 8 == 0 && n <= 8192 && k >= 4096 {
            Family::OneRow
        } else if fits && (rows == 4 || rows == 5) {
            Family::Rows
        } else {
            Family::Matmul
        },
    )
}

/// `mxfp8_gemv`'s one-row and 4/5-row kernels and `mxfp8_gemv_each` (`gemv.py`): the MXFP8 projections oMLX does not
/// leave to MLX's `quantized_matmul`.
pub(crate) struct Mxfp8Gemv {
    one: MetalKernel,
    rows: MetalKernel,
    each: MetalKernel,
}

impl Mxfp8Gemv {
    pub(crate) fn new() -> Result<Self> {
        const GEMV_IN: &[&str] = &["w", "scales", "x"];
        Ok(Self {
            one: kernel(
                "v41_mxfp8_gemv_one_row",
                GEMV_IN,
                &["y"],
                include_str!("../../../../kernels/omlx/prefill/v41_mxfp8_gemv_one_row.metal"),
                include_str!("../../../../kernels/omlx/headers/fp8_qdot.h"),
            )?,
            rows: kernel(
                "v41_mxfp8_gemv_rows",
                GEMV_IN,
                &["y"],
                include_str!("../../../../kernels/omlx/prefill/v41_mxfp8_gemv_rows.metal"),
                include_str!("../../../../kernels/omlx/headers/fp8_qdot.h"),
            )?,
            each: kernel(
                "v41_mxfp8_gemv_each_row",
                GEMV_IN,
                &["y"],
                include_str!("../../../../kernels/omlx/prefill/v41_mxfp8_gemv_each_row.metal"),
                include_str!("../../../../kernels/omlx/headers/fp8_qdot.h"),
            )?,
        })
    }

    /// oMLX's dense `project_quantized` of an MXFP8 projection on `x` bf16 [.., M, K] (already act-quantized), as
    /// `mxfp8_gemv` decides (K a multiple of 256): one row with K >= 4096 and at most 8192 outputs (a multiple of 8)
    /// on its one-row kernel, 4 or 5 rows on its 4/5-row kernel, anything else `quantized_matmul`.
    pub(crate) fn project(&self, x: &Array, m: &Mx) -> Result<Array> {
        let xs = x.shape();
        match family(x, m)? {
            Family::OneRow => {
                let l = gemv_one_launch(&xs, m.weight.shape()[0])?;
                run1(&self.one, &[&m.weight, &m.scales, x], &l)
            }
            Family::Rows => {
                let l = gemv_rows_launch(&xs, m.weight.shape()[0])?;
                run1(&self.rows, &[&m.weight, &m.scales, x], &l)
            }
            Family::Matmul => ops::quantized_matmul(x, &mxfp8(m), true),
        }
    }

    /// The 4/5-row kernel on f32 rows [1, M, K], its sums not rounded to bf16.
    #[cfg(test)]
    pub(crate) fn rows_f32(&self, x: &Array, m: &Mx) -> Result<Array> {
        let mut l = gemv_rows_launch(&x.shape(), m.weight.shape()[0])?;
        l.template[0].1 = TArg::Dtype(Dtype::F32);
        l.outputs[0].1 = Dtype::F32;
        run1(&self.rows, &[&m.weight, &m.scales, x], &l)
    }

    /// `mxfp8_gemv_each` on x bf16 [M, K], M in 1..=8: each row projected with MLX's one-row arithmetic.
    pub(crate) fn each(&self, x: &Array, m: &Mx) -> Result<Array> {
        let xs = x.shape();
        let ws = m.weight.shape();
        ensure!(
            xs.len() == 2
                && (1..=8).contains(&xs[0])
                && x.dtype() == Dtype::BF16
                && ws.len() == 2
                && m.weight.dtype() == Dtype::U32
                && ws[1] * 4 == xs[1]
                && m.scales.shape() == [ws[0], xs[1] / 32]
                && xs[1] % 256 == 0
                && ws[0] % 8 == 0,
            "mxfp8_gemv_each of x {xs:?} {:?} and weight {ws:?}: oMLX projects it another way",
            x.dtype()
        );
        let l = gemv_each_launch(&xs, ws[0])?;
        run1(&self.each, &[&m.weight, &m.scales, x], &l)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dspark::verify::tests::assert_bits;
    use crate::kernels::census::{self, ints, template};
    use half::bf16;

    const CENSUS_SWIGLU: KernelDef = KernelDef {
        name: "v41_swiglu_fp8_activation",
        inputs: &["gate", "up", "weights", "limit"],
        outputs: &["y"],
        source: kernel_file!("omlx/prefill/v41_swiglu_fp8_activation.metal"),
        header: None,
    };

    /// `quantize_swiglu_activation(gate, up, weights, bf16, limit)` as the census recorded it: one value per thread.
    fn census_swiglu_launch(gate: &[i32], weighted: bool) -> Result<Launch> {
        Ok(Launch {
            grid: [grid_of(gate)?, 1, 1],
            ..swiglu_launch(gate, weighted)?
        })
    }

    /// `leo_swiglu_fp8` and the census kernel it replaces, on the same inputs.
    struct Swiglus {
        kernels: PrefillFfnKernels,
        census: MetalKernel,
    }

    impl Swiglus {
        fn new() -> Self {
            Self {
                kernels: PrefillFfnKernels::new(16).unwrap(),
                census: CENSUS_SWIGLU.build().unwrap(),
            }
        }

        fn check(&self, what: &str, gate: &Array, up: &Array, weights: Option<&Array>, limit: f32) {
            let limit = Array::from_slice(&[limit], &[1]);
            let got = self.kernels.swiglu(gate, up, weights, &limit).unwrap();
            let launch = census_swiglu_launch(&gate.shape(), weights.is_some()).unwrap();
            let w = weights.unwrap_or(&self.kernels.one);
            let want = run1(&self.census, &[gate, up, w, &limit], &launch).unwrap();
            assert_bits(what, &got, &want);
        }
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

    /// `n` finite bf16 values of either sign with magnitudes from 2^-12 to 2^5, past the limit of 10.
    fn values(next: &mut impl FnMut() -> u64, n: usize) -> Vec<bf16> {
        (0..n)
            .map(|_| {
                let r = next() as u32;
                bf16::from_bits(((r & 0x8000) | ((115 + (r >> 16) % 17) << 7) | (r & 0x7f)) as u16)
            })
            .collect()
    }

    /// The wide SwiGLU gives the census kernel's bytes on the shapes of every path (routes [6 L, 1, D] and
    /// [1, L, 6, 1, D] with weights, the shared expert's [1, L, D] without) at row counts around the groups of 16, 32,
    /// 64 and 128, a prompt's last chunk, a full chunk and one past it; and at D = 32, where a row is one group.
    #[test]
    fn wide_swiglu_matches_the_census_kernel_at_every_row_count() {
        let _g = leo_mlx::test::gpu_lock();
        let s = Swiglus::new();
        let mut next = rng(31);
        const D: usize = 1152;
        let (gate, up) = (
            values(&mut next, 4224 * 6 * D),
            values(&mut next, 4224 * 6 * D),
        );
        let weights: Vec<f32> = (0..4224 * 6)
            .map(|_| (next() % 100_000) as f32 / 1e5)
            .collect();
        let of = |v: &[bf16], shape: &[i32]| {
            Array::from_slice(&v[..grid_of(shape).unwrap() as usize], shape)
        };
        for l in [
            1i32, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2000, 4096, 4224,
        ] {
            let r = 6 * l;
            let w = &weights[..r as usize];
            for d in [D as i32, 32] {
                let what = format!("{l} rows of {d}");
                let flat = [r, 1, d];
                let w1 = Array::from_slice(w, &[r]);
                s.check(&what, &of(&gate, &flat), &of(&up, &flat), Some(&w1), 10.0);
                let shared = [1, l, d];
                let what = format!("{what}, shared");
                s.check(&what, &of(&gate, &shared), &of(&up, &shared), None, 10.0);
                if l < 32 {
                    let unsorted = [1, l, 6, 1, d];
                    let w = Array::from_slice(w, &[1, l, 6]);
                    let what = format!("{what}, unsorted");
                    s.check(
                        &what,
                        &of(&gate, &unsorted),
                        &of(&up, &unsorted),
                        Some(&w),
                        10.0,
                    );
                }
            }
        }
    }

    /// The same bytes on every bf16 gate value (NaN, infinities, zeros and subnormals among them), on one special value
    /// at each place of a group, on groups of nothing but one, on special weights, without a limit, and on values half-way
    /// between two fp8 steps.
    #[test]
    fn wide_swiglu_matches_the_census_kernel_on_special_values() {
        let _g = leo_mlx::test::gpu_lock();
        let s = Swiglus::new();
        let mut next = rng(32);
        const N: usize = 1 << 16;
        let shape = [(N / 32) as i32, 1, 32];
        let array = |v: &[bf16]| Array::from_slice(v, &shape);
        let special = [
            bf16::NAN,
            bf16::from_bits(0xffc1),
            bf16::from_bits(0x7f81),
            bf16::INFINITY,
            bf16::NEG_INFINITY,
            bf16::ZERO,
            bf16::NEG_ZERO,
            bf16::from_bits(1),
            bf16::from_bits(0x807f),
            bf16::MIN_POSITIVE,
            bf16::MAX,
            bf16::MIN,
        ];
        let ordinary = values(&mut next, N);
        let special_weights = [
            0.0,
            -0.0,
            1.0,
            f32::NAN,
            f32::INFINITY,
            f32::from_bits(1),
            1e-30,
            1e30,
        ];
        let weights: Vec<f32> = (0..N / 32)
            .map(|i| special_weights[(i / 32 + i) % special_weights.len()])
            .collect();
        let weights = Array::from_slice(&weights, &[(N / 32) as i32]);
        // every bf16 as the gate and as the up value, in and out of order
        let all: Vec<bf16> = (0..N).map(|i| bf16::from_bits(i as u16)).collect();
        let mixed: Vec<bf16> = (0..N)
            .map(|i| bf16::from_bits((i as u16).wrapping_mul(40_503)))
            .collect();
        // group g holds special value g / 32 at place g % 32
        let lone: Vec<bf16> = (0..N)
            .map(|i| match i / 32 {
                g if g % 32 == i % 32 => special[g / 32 % special.len()],
                _ => ordinary[i],
            })
            .collect();
        let whole: Vec<bf16> = (0..N).map(|i| special[i / 32 % special.len()]).collect();
        let some: Vec<bf16> = (0..N)
            .map(|i| match next() % 4 {
                0 => special[(next() % special.len() as u64) as usize],
                _ => ordinary[i],
            })
            .collect();
        for limit in [10.0, 0.0] {
            for (gname, gate) in [
                ("every value", &all),
                ("every value, mixed", &mixed),
                ("one special value", &lone),
                ("special groups", &whole),
                ("some special values", &some),
                ("ordinary", &ordinary),
            ] {
                for (uname, up) in [
                    ("ordinary", &ordinary),
                    ("every value, mixed", &mixed),
                    ("one special value", &lone),
                    ("special groups", &whole),
                ] {
                    let what = format!("gate {gname}, up {uname}, limit {limit}");
                    let (gate, up) = (array(gate), array(up));
                    s.check(&what, &gate, &up, None, limit);
                    let what = format!("{what}, weighted");
                    s.check(&what, &gate, &up, Some(&weights), limit);
                }
            }
        }
        // without a limit sigmoid(32) is 1, so the value is 32 up: bf16 mantissas a half, or almost, past an fp8 step
        let gate = vec![bf16::from_f32(32.0); N];
        let up: Vec<bf16> = (0..N)
            .map(|_| {
                let r = next() as u32;
                let low = [0x8, 0x7, 0x9, 0x0][(r >> 8) as usize % 4];
                let e = 118 + (r >> 16) % 12;
                bf16::from_bits(((r & 0x8000) | (e << 7) | ((r & 7) << 4) | low) as u16)
            })
            .collect();
        s.check("half-way values", &array(&gate), &array(&up), None, 0.0);
    }

    /// The kernels are the census's (name, buffers, flags, source and header files), and every recorded call of
    /// them has the template, grid, threadgroup and outputs our launch functions compute from its inputs. The SwiGLU's
    /// is the kernel and launch the tests above compare `leo_swiglu_fp8` with.
    #[test]
    fn kernels_and_launches_match_the_census() {
        let m = census::prefill();
        let kernels = &m["kernels"];
        let gemv_in = &["w", "scales", "x"][..];
        let gemv_header = Some("omlx/headers/fp8_qdot.h");
        for (key, inputs, outputs, header) in [
            (
                "v41_swiglu_fp8_activation",
                &["gate", "up", "weights", "limit"][..],
                &["y"][..],
                None,
            ),
            (
                "v41_paired_swiglu_fp8_activation",
                &["pair", "weights", "limit"][..],
                &["y"][..],
                None,
            ),
            (
                "v41_unpermute_reduce",
                &["x", "order", "shared"][..],
                &["y"][..],
                None,
            ),
            (
                "deepseek_v4_mxfp4_block_builder_e16_bm16",
                &["indices"][..],
                &["block_meta", "block_count"][..],
                None,
            ),
            ("v41_mxfp8_gemv_rows", gemv_in, &["y"][..], gemv_header),
            ("v41_mxfp8_gemv_each_row", gemv_in, &["y"][..], gemv_header),
            ("v41_mxfp8_gemv_one_row", gemv_in, &["y"][..], gemv_header),
        ] {
            let e = &kernels[key];
            assert_eq!(e["name"], key);
            assert_eq!(e["input_names"], serde_json::json!(inputs), "{key}");
            assert_eq!(e["output_names"], serde_json::json!(outputs), "{key}");
            assert_eq!(e["ensure_row_contiguous"], true, "{key}");
            assert_eq!(e["atomic_outputs"], false, "{key}");
            assert_eq!(
                e["source"],
                format!("omlx/prefill/{key}.metal"),
                "{key}: the file include_str! reads"
            );
            assert_eq!(e["header"].as_str(), header, "{key}");
        }
        let calls = m["parts"]["prefill"]["calls"].as_array().expect("calls");
        let mut seen = std::collections::BTreeMap::new();
        for c in calls {
            let key = c["kernel"].as_str().expect("kernel");
            let input = |i: usize| ints(&c["inputs"][i]["shape"]);
            let weighted = || c["template"][2][1].as_bool().expect("WEIGHTED");
            let launch = match key {
                "v41_swiglu_fp8_activation" => census_swiglu_launch(&input(0), weighted()),
                "v41_paired_swiglu_fp8_activation" => paired_swiglu_launch(&input(0), weighted()),
                "v41_unpermute_reduce" => unpermute_launch(&input(2), 6),
                "deepseek_v4_mxfp4_block_builder_e16_bm16" => {
                    block_builder_launch(input(0)[0], 16, BLOCK_BM)
                }
                "v41_mxfp8_gemv_rows" => gemv_rows_launch(&input(2), input(0)[0]),
                "v41_mxfp8_gemv_each_row" => gemv_each_launch(&input(2), input(0)[0]),
                "v41_mxfp8_gemv_one_row" => gemv_one_launch(&input(2), input(0)[0]),
                _ => continue,
            }
            .unwrap();
            *seen.entry(key).or_insert(0) += 1;
            for (_, arg) in &launch.template {
                if let TArg::Dtype(_) = arg {
                    assert_eq!(*arg, BF16, "{key}");
                }
            }
            for (_, dt) in &launch.outputs {
                assert!(matches!(dt, Dtype::BF16 | Dtype::I32), "{key}: {dt:?}");
            }
            assert_eq!(
                template(&c["template"]),
                launch.template,
                "{key} {:?}",
                c["at"][0]
            );
            assert_eq!(ints(&c["grid"]), launch.grid.map(|g| g as i32), "{key}");
            assert_eq!(
                ints(&c["threadgroup"]),
                launch.threadgroup.map(|g| g as i32),
                "{key}"
            );
            assert!(c["init_value"].is_null(), "{key}");
            assert_eq!(
                census::tensors(&c["outputs"]),
                launch.outputs,
                "{key}: outputs"
            );
        }
        assert_eq!(seen.len(), 7, "kernels with recorded calls: {seen:?}");
    }
}
