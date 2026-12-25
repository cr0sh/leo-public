//! Synthetic copies of the verify's three dense projections, for `probe retention`: how much faster production's kernels
//! read weights whose cache lines were read before.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg, eval};

use super::Rng;
use super::arms::copy_stub;
use crate::Config;
use crate::config::{QuantMode, QuantSpec};
use crate::kernels::dspark_verify::VerifyKernels;
use crate::kernels::dspark_verify::proj::ProjKernels;
use crate::load::Proj;

/// The verify block's rows.
const ROWS: i32 = 2;

/// Sets of wq_b, wo_a and wo_b, each in memory of its own.
pub struct DenseSets {
    proj: ProjKernels,
    sets: Vec<[Proj; 3]>,
    qrq: Array,
    oq: Array,
    cos: Array,
    sin: Array,
}

/// MXFP8 [n, k]: E4M3 codes of values in 1/8 ..= 1.875 with either sign, e8m0 scales in 2^-3 ..= 2^1.
fn random_mx(fill: &MetalKernel, seed: usize, n: usize, k: usize) -> Result<Proj> {
    let make = |scales: bool, shape: [i32; 2], dt: Dtype| -> Result<Array> {
        let mut out = fill.call(&KernelCall {
            inputs: &[&Array::from_slice(&[u32::try_from(seed)?; 8], &[8])],
            template: &[("SCALES", TArg::Bool(scales)), ("T", TArg::Dtype(dt))],
            grid: [u32::try_from(shape[0] * shape[1])?, 1, 1],
            threadgroup: [256, 1, 1],
            out_shapes: &[&shape],
            out_dtypes: &[dt],
            init_value: None,
        })?;
        eval(&[&out[0]])?;
        Ok(out.remove(0))
    };
    let (n, k) = (i32::try_from(n)?, i32::try_from(k)?);
    Ok(Proj {
        weight: make(false, [n, k / 4], Dtype::U32)?,
        scales: make(true, [n, k / 32], Dtype::U8)?,
        spec: QuantSpec {
            bits: 8,
            mode: QuantMode::Mxfp8,
            group_size: 32,
        },
    })
}

impl DenseSets {
    /// `n` sets at the shapes of one rank of `size`.
    pub fn new(cfg: &Config, size: usize, n: usize) -> Result<Self> {
        ensure!(n > 0, "no sets");
        let t = &cfg.text_config;
        let q = cfg.heads_local(size) * cfg.head_dim();
        let (groups, k) = (cfg.o_groups_local(size), t.q_lora_rank);
        let o = groups * t.o_lora_rank;
        let fill = MetalKernel::new(
            "leo_probe_random_mx",
            &["seed"],
            &["out"],
            r"
            uint h = (thread_position_in_grid.x + seed[0] * 0x01000193u) * 0x9e3779b9u;
            h = (h ^ (h >> 15)) * 0x85ebca6bu;
            h ^= h >> 13;
            out[thread_position_in_grid.x] = T(SCALES ? 124u + h % 5u : (h & 0x9f9f9f9fu) | 0x20202020u);
            ",
            "",
            true,
            false,
        )?;
        let sets = (0..n)
            .map(|i| {
                Ok([
                    random_mx(&fill, 3 * i, q, k)?,
                    random_mx(&fill, 3 * i + 1, o, q / groups)?,
                    random_mx(&fill, 3 * i + 2, cfg.dim(), o)?,
                ])
            })
            .collect::<Result<_>>()?;
        // Eighths of small integers: products with the weights are exact, as with act_quant's outputs.
        let mut rng = Rng::new(0x7e7e);
        let mut row = |width: usize| -> Result<Array> {
            let values = (0..ROWS as usize * width)
                .map(|_| (rng.next_u64() % 15) as f32 / 8.0 - 0.875)
                .collect::<Vec<_>>();
            Ok(Array::from_slice(&values, &[ROWS, i32::try_from(width)?]))
        };
        let rope = cfg.rope_head_dim() / 2;
        let sets = Self {
            proj: VerifyKernels::new(cfg, size)?.proj,
            sets,
            qrq: row(k)?,
            oq: row(q)?,
            cos: row(rope)?,
            sin: row(rope)?,
        };
        eval(&[&sets.qrq, &sets.oq, &sets.cos, &sets.sin])?;
        Ok(sets)
    }

    /// Set `i`'s weights and scales: wq_b's, or all three's.
    pub fn weights(&self, i: usize, all: bool) -> Vec<Array> {
        self.sets[i][..if all { 3 } else { 1 }]
            .iter()
            .flat_map(|p| [p.weight.clone(), p.scales.clone()])
            .collect()
    }

    /// A copy of wq_b's input that waits for `dep`.
    pub fn link(&self, dep: &Array) -> Result<Array> {
        Ok(copy_stub(&[dep], std::slice::from_ref(&self.qrq))?.remove(0))
    }

    /// Production's wq_b on set `i` after `dep`, and with `all` wo_a and wo_b behind it, one after the other as in a layer.
    pub fn read(&self, i: usize, all: bool, dep: &Array) -> Result<Array> {
        let [wq_b, wo_a, wo_b] = &self.sets[i];
        let x = self.link(dep)?;
        let q = self.proj.wqb_rope(&x, wq_b, &self.cos, &self.sin, false)?;
        if !all {
            return Ok(q);
        }
        let oq = copy_stub(&[&q], std::slice::from_ref(&self.oq))?.remove(0);
        self.proj
            .wo_b(&self.proj.woa(&oq, wo_a, false)?, wo_b, false)
    }
}

#[cfg(test)]
mod tests {
    use leo_mlx::graph::read_bytes;

    use super::*;

    #[test]
    fn sets_differ_and_have_the_layers_shapes() -> Result<()> {
        let _gpu = leo_mlx::test::gpu_lock();
        let sets = DenseSets::new(&Config::from_dir(&leo_paths::model_meta())?, 2, 2)?;
        let bytes = |all| -> usize {
            let arrays = sets.weights(1, all);
            let size = |a: &Array| a.shape().iter().product::<i32>() as usize * a.dtype().size();
            arrays.iter().map(size).sum()
        };
        // wq_b [16384, 1280]; wo_a [4096, 4096], wo_b [5120, 4096]; a byte a value and a scale every 32.
        assert_eq!(bytes(false), 16384 * 1280 / 32 * 33);
        assert_eq!(bytes(true), (16384 * 1280 + (4096 + 5120) * 4096) / 32 * 33);
        let out = sets.read(1, true, &sets.qrq)?;
        assert_eq!(out.shape(), [2, 5120]);
        let other = sets.read(0, true, &sets.qrq)?;
        ensure!(
            read_bytes(&out)? != read_bytes(&other)?,
            "the sets are equal"
        );
        Ok(())
    }
}
