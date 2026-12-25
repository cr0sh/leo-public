//! The turn between two half-layers of the prefill on the four residual streams, in two dispatches
//! (`kernels/leo/prefill_turn/`): [`TurnKernels::project`], the last half's residual update (`hc_post`) with the next
//! half's mixing projection of the new streams, and [`TurnKernels::norm`], that half's input norm (`hc_pre_norm`) with
//! its fp8 activation. The bytes are those of [`super::hc`]'s kernels and `leo_prefill_round` one after another.

use super::hc::{HC, MIX};
use super::{In, Spec, numel, u};
use crate::kernels::def::{KernelDef, kernel_file};
use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, TArg};

const HEADER: Option<(&str, &str)> = Some(kernel_file!("leo/prefill_turn/turn.h"));

const PROJECT: KernelDef = KernelDef {
    name: "leo_prefill_turn_project",
    inputs: &["sum", "h", "post", "comb", "pre", "fn", "eps"],
    outputs: &["next", "mix", "mixes"],
    source: kernel_file!("leo/prefill_turn/project.metal"),
    header: HEADER,
};

const NORM: KernelDef = KernelDef {
    name: "leo_prefill_turn_norm",
    inputs: &["mix", "weight", "eps"],
    outputs: &["a", "x"],
    source: kernel_file!("leo/prefill_turn/norm.metal"),
    header: HEADER,
};

/// Threads per threadgroup of the projection, a SIMD group per quarter of the streams' width, and its rows.
const PROJECT_THREADS: i32 = 128;
const PROJECT_ROWS: i32 = 8;
/// Threads per row of the norm: its sum's order follows from it.
const NORM_THREADS: i32 = 256;

/// `hc_post`'s inputs: a half's output bf16 [1, L, D], the streams bf16 [1, L, 4, D] and the half's mixes f32 [1, L, 4]
/// and [1, L, 4, 4].
#[derive(Clone, Copy)]
pub(crate) struct Update<'a> {
    pub sum: &'a Array,
    pub h: &'a Array,
    pub post: &'a Array,
    pub comb: &'a Array,
}

/// What [`TurnKernels::project`] makes: the new streams bf16 [1, L, 4, D], the next half's input before its norm bf16
/// [1, L, D], and `hc_mixes`'s projection f32 [1, L, 24].
pub(crate) struct Projected {
    pub next: Array,
    pub mix: Array,
    pub mixes: Array,
}

/// A half's normed input bf16 [1, L, D]: its fp8 round trip `a`, which every half multiplies, and the input itself, for
/// the halves that asked for it.
pub(crate) struct HalfInput {
    pub a: Array,
    pub x: Option<Array>,
}

impl HalfInput {
    /// The input itself. Fails for a half that did not ask for it.
    pub(crate) fn x(&self) -> Result<&Array> {
        self.x.as_ref().context("a half's input was not kept")
    }
}

/// (L, D) of [1, L, D].
fn dims(shape: &[i32]) -> Result<(i32, i32)> {
    let &[1, l, d] = shape else {
        anyhow::bail!("prefill turn of {shape:?}: not [1, L, D]")
    };
    ensure!(
        l > 0 && d > 0 && d % NORM_THREADS == 0,
        "prefill turn of {shape:?}: D is not a multiple of {NORM_THREADS}"
    );
    numel(&[l, HC, d])?;
    Ok((l, d))
}

fn project_spec(sum: &[i32], eps: f32) -> Result<Spec> {
    let (l, d) = dims(sum)?;
    // hc_mixes projects a single row by another kernel, in another order.
    ensure!(l >= 2, "prefill turn of one row");
    let groups = (l + PROJECT_ROWS - 1) / PROJECT_ROWS;
    Ok(Spec {
        template: vec![("D", TArg::Int(d))],
        grid: [u(groups * PROJECT_THREADS), 1, 1],
        threadgroup: [u(PROJECT_THREADS), 1, 1],
        inputs: vec![
            In::Array(vec![1, l, d], Dtype::BF16),
            In::Array(vec![1, l, HC, d], Dtype::BF16),
            In::Array(vec![1, l, HC], Dtype::F32),
            In::Array(vec![1, l, HC, HC], Dtype::F32),
            In::Array(vec![1, l, HC], Dtype::F32),
            In::Array(vec![MIX, HC * d], Dtype::F32),
            In::F32(vec![eps]),
        ],
        outputs: vec![
            (vec![1, l, HC, d], Dtype::BF16),
            (vec![1, l, d], Dtype::BF16),
            (vec![1, l, MIX], Dtype::F32),
        ],
    })
}

/// Without `keep_x` the output x is one element that is not written.
fn norm_spec(mix: &[i32], eps: f32, keep_x: bool) -> Result<Spec> {
    let (l, d) = dims(mix)?;
    let x = if keep_x { mix.to_vec() } else { vec![1] };
    Ok(Spec {
        template: vec![("D", TArg::Int(d)), ("WRITE_X", TArg::Bool(keep_x))],
        grid: [u(l * NORM_THREADS), 1, 1],
        threadgroup: [u(NORM_THREADS), 1, 1],
        inputs: vec![
            In::Array(mix.to_vec(), Dtype::BF16),
            In::Array(vec![d], Dtype::BF16),
            In::F32(vec![eps]),
        ],
        outputs: vec![(mix.to_vec(), Dtype::BF16), (x, Dtype::BF16)],
    })
}

/// The turn's kernels.
pub(crate) struct TurnKernels {
    project: MetalKernel,
    norm: MetalKernel,
}

impl TurnKernels {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            project: PROJECT.build()?,
            norm: NORM.build()?,
        })
    }

    /// The new streams `hc_post(s)`, their mix by `pre` f32 [1, L, 4] and their projection by `fn_` f32 [24, 4 D], for
    /// two rows or more.
    pub(crate) fn project(
        &self,
        s: Update,
        pre: &Array,
        fn_: &Array,
        eps: f32,
    ) -> Result<Projected> {
        let [next, mix, mixes] = project_spec(&s.sum.shape(), eps)?
            .call_n(&self.project, &[s.sum, s.h, s.post, s.comb, pre, fn_])?;
        Ok(Projected { next, mix, mixes })
    }

    /// The norm of [`Projected::mix`] by `weight` bf16 [D], and its fp8 round trip.
    pub(crate) fn norm(
        &self,
        mix: &Array,
        weight: &Array,
        eps: f32,
        keep_x: bool,
    ) -> Result<HalfInput> {
        let [a, x] = norm_spec(&mix.shape(), eps, keep_x)?.call_n(&self.norm, &[mix, weight])?;
        Ok(HalfInput {
            a,
            x: keep_x.then_some(x),
        })
    }
}

#[cfg(test)]
mod tests;
