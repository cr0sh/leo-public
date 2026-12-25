//! The tests' reference for the tensor-unit path: oMLX's `omlx_dsv4_sparse_attention_nax` and the heads-major RoPE +
//! activation behind it, as the census recorded their calls. [`super::attn::NAX`] replaces RoPE of q, this attention and
//! that pass with one kernel of the same bits (the exception, subnormals in q, is in
//! `kernels/leo/prefill_attn/PROVENANCE.md`). The path is stock's choice as before, so the recorded q and attention
//! outputs of the oracle bundle are checked here.

use anyhow::Result;
use leo_mlx::{Array, Dtype, MetalKernel, TArg, ops};

use super::attn::{
    AttnKernels, AttnShape, HEAD_DIM, ROPE, nax_shape, nax_spec, on_tensor_unit, rope_spec,
};
use super::{In, Spec};
use crate::kernels::def::{KernelDef, kernel_file};

pub(crate) const STOCK_NAX: KernelDef = KernelDef {
    name: "omlx_dsv4_sparse_attention_nax",
    inputs: &["q", "kv", "pooled", "topk", "sinks", "params", "scalep"],
    outputs: &["out"],
    source: kernel_file!("omlx/prefill/omlx_dsv4_sparse_attention_nax.metal"),
    header: Some(kernel_file!("omlx/headers/mpp_tensor_ops.h")),
};

/// `sparse_topk_attention_nax(.., q_token_major=True, p_lo=False)`: [`nax_spec`] on q after its RoPE, without the angles
/// → bf16 [H, L, 512].
pub(crate) fn stock_nax_spec(
    s: &AttnShape,
    start: i32,
    window: i32,
    ratio: i32,
    scale: f32,
) -> Result<Spec> {
    let mut spec = nax_spec(s, start, window, ratio, scale)?;
    spec.template
        .extend([("QT", TArg::Bool(true)), ("PLO", TArg::Bool(false))]);
    spec.inputs.truncate(STOCK_NAX.inputs.len());
    spec.outputs = vec![(vec![s.heads, s.rows, HEAD_DIM], Dtype::BF16)];
    Ok(spec)
}

/// A RoPE call with N and L as stock passes them: the element and row counts of its own x.
pub(crate) fn own_bounds(mut spec: Spec) -> Spec {
    let (x, _) = &spec.outputs[0];
    let (n, l) = (x.iter().product(), x[1]);
    for (name, v) in &mut spec.template {
        match *name {
            "N" => *v = TArg::Int(n),
            "L" => *v = TArg::Int(l),
            _ => {}
        }
    }
    spec
}

/// `rope_activation(.., heads_major=True)`: x [B, H, L, D] → [B, L, H, D]. This form's reads follow L, so it takes
/// [`own_bounds`].
pub(crate) fn heads_major_rope_spec(
    x: [i32; 4],
    dt: Dtype,
    rd: i32,
    inverse: bool,
    quantize: bool,
) -> Result<Spec> {
    let [b, h, l, d] = x;
    let mut spec = own_bounds(rope_spec(&[b, l, h, d], dt, rd, inverse, quantize)?);
    spec.inputs[0] = In::Array(x.to_vec(), dt);
    for (name, v) in &mut spec.template {
        if *name == "HEADS_MAJOR" {
            *v = TArg::Bool(true);
        }
    }
    Ok(spec)
}

pub(crate) struct Stock {
    rope: MetalKernel,
    nax: MetalKernel,
}

impl Stock {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            rope: ROPE.build()?,
            nax: STOCK_NAX.build()?,
        })
    }

    /// The attention on q after its RoPE [1, L, H, D], by the same choice as [`AttnKernels::attention`]: (out,
    /// heads-major), bf16 [1, H, L, 512] from the tensor unit, else [1, L, H, D].
    #[allow(clippy::too_many_arguments, reason = "the stock function's arguments")]
    pub(crate) fn attention(
        &self,
        k: &AttnKernels,
        q: &Array,
        window: &Array,
        pooled: &Array,
        wi: &Array,
        ci: &Array,
        sink: &Array,
        scale: f32,
        start: i32,
        ratio: i32,
        window_size: i32,
    ) -> Result<(Array, bool)> {
        if !on_tensor_unit(q, window, pooled, ci, window_size)? {
            let out = k.packed_attention(q, window, pooled, wi, ci, sink, scale)?;
            return Ok((out, false));
        }
        let s = nax_shape(q, window, pooled, ci, window_size)?;
        let spec = stock_nax_spec(&s, start, window_size, ratio.max(1), scale)?;
        let x = k.nax_inputs(&s, q, window, pooled, &mut None, ci, sink)?;
        let [out] = spec.call_n(&self.nax, &x.each_ref())?;
        Ok((ops::reshape(&out, &[1, s.heads, s.rows, HEAD_DIM])?, true))
    }

    /// The inverse RoPE + act_quant of [`Self::attention`]'s output → bf16 [1, L, H, D].
    pub(crate) fn activation(
        &self,
        k: &AttnKernels,
        (out, heads_major): &(Array, bool),
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        if !heads_major {
            return k.rope(out, cos, sin, true, true);
        }
        let shape = out.shape().try_into().expect("a 4-d output");
        let rd = cos.shape()[1] * 2;
        let [y] = heads_major_rope_spec(shape, out.dtype(), rd, true, true)?
            .call_n(&self.rope, &[out, cos, sin])?;
        Ok(y)
    }
}
