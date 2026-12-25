//! `leo_prefill_norm`: `prefill::index::norm` (the RMS norm of a chunk's rows, ten MLX ops) in one kernel, byte for
//! byte.

use super::{In, Spec, numel, u};
use crate::kernels::def::{KernelDef, kernel_file};
use anyhow::{Result, bail, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, TArg};

const NORM: KernelDef = KernelDef {
    name: "leo_prefill_norm",
    inputs: &["x", "w", "params"],
    outputs: &["y"],
    source: kernel_file!("leo/prefill_attn/norm.metal"),
    header: Some(kernel_file!("omlx/headers/no_contract.h")),
};

/// x bf16 [.., D] and w bf16 [D] → x's shape. Only the widths of the projected queries and keys/values: the threads per
/// row are those of MLX's row reduction (`threadgroup_size_from_row_size`, MLX 0.33.0 `reduce.cpp`) there.
pub(super) fn norm_spec(x: &[i32], eps: f32) -> Result<Spec> {
    let d = x.last().copied().unwrap_or(0);
    let threads = match d {
        1280 => 320,
        512 => 32,
        _ => bail!("prefill norm of {x:?}: written for rows of 1280 and 512 values"),
    };
    let rows = numel(x)? / d;
    ensure!(rows > 0, "prefill norm of no rows");
    let grid = numel(&[rows, threads])?;
    Ok(Spec {
        template: vec![("D", TArg::Int(d)), ("TH", TArg::Int(threads))],
        grid: [u(grid), 1, 1],
        // rows of one simdgroup share a threadgroup
        threadgroup: [if threads == 32 { 256 } else { u(threads) }, 1, 1],
        inputs: vec![
            In::Array(x.to_vec(), Dtype::BF16),
            In::Array(vec![d], Dtype::BF16),
            // MLX's mean multiplies by the rounded reciprocal
            In::F32(vec![(1.0 / f64::from(d)) as f32, eps]),
        ],
        outputs: vec![(x.to_vec(), Dtype::BF16)],
    })
}

pub(crate) struct NormKernel(MetalKernel);

impl NormKernel {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self(NORM.build()?))
    }

    /// `x * rsqrt(mean(x * x) + eps) * w` of the rows of x, in fp32 with one rounding to bf16.
    pub(crate) fn call(&self, x: &Array, w: &Array, eps: f32) -> Result<Array> {
        let [y] = norm_spec(&x.shape(), eps)?.call_n(&self.0, &[x, w])?;
        Ok(y)
    }
}
