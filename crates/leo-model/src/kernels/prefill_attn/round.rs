//! `leo_prefill_round`: the prefill's fp8 activation (DeepSeek's act_quant: the round trip per 32 values) with eight
//! values per thread, the bytes of `kernels::engram::Fp8Act` (one value per thread). Its pipelines do not depend on the
//! shape.

use super::{In, Spec, numel, u};
use crate::kernels::def::{KernelDef, kernel_file};
use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, TArg};

const ROUND: KernelDef = KernelDef {
    name: "leo_prefill_round",
    inputs: &["x"],
    outputs: &["y"],
    source: kernel_file!("leo/prefill_attn/round.metal"),
    header: Some(kernel_file!("leo/prefill_attn/helpers.h")),
};

/// x bf16 [.., D] → the same shape; `group_major`: x [1, G, L, D] → [1, L, G, D]. D is a multiple of 32.
pub(super) fn round_spec(x: &[i32], group_major: bool) -> Result<Spec> {
    let size = numel(x)?;
    let d = x.last().copied().unwrap_or(0);
    ensure!(size > 0 && d % 32 == 0, "fp8 rounding of {x:?}");
    let (grid, threadgroup, out) = if group_major {
        ensure!(
            x.len() == 4 && x[0] == 1 && d / 8 * x[1] <= 1024,
            "group-major fp8 rounding of {x:?}"
        );
        let (g, l) = (x[1], x[2]);
        (
            [u(d / 8), u(g), u(l)],
            [u(d / 8), u(g), 1],
            vec![1, l, g, d],
        )
    } else {
        ([u(size / 8), 1, 1], [256, 1, 1], x.to_vec())
    };
    Ok(Spec {
        template: vec![("GROUP_MAJOR", TArg::Bool(group_major))],
        grid,
        threadgroup,
        inputs: vec![In::Array(x.to_vec(), Dtype::BF16)],
        outputs: vec![(out, Dtype::BF16)],
    })
}

pub(crate) struct RoundKernel(MetalKernel);

impl RoundKernel {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self(ROUND.build()?))
    }

    pub(crate) fn call(&self, x: &Array) -> Result<Array> {
        let [y] = round_spec(&x.shape(), false)?.call_n(&self.0, &[x])?;
        Ok(y)
    }

    /// x [1, G, L, D] by group → [1, L, G, D] by row: no layout copy before it.
    pub(crate) fn group_major(&self, x: &Array) -> Result<Array> {
        let [y] = round_spec(&x.shape(), true)?.call_n(&self.0, &[x])?;
        Ok(y)
    }
}
