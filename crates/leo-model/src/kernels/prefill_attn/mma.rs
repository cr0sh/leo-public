//! `fused_attention.fused_mma_attention` (`omlx:patches/deepseek_v41/fused_attention.py:193`): the packed sparse
//! attention on simdgroup matrices that `rounded_packed_attention` (`packed_attention.py:316`) runs for ≥ 512 slots
//! without the tensor-unit path (short chunks on a long context). Two variants, as stock picks them:
//!
//! - rows: `deepseek_v41_decode_rows_f32` decodes every window and pooled row to f32 once, then
//!   `deepseek_v41_fused_attention` reads the rows its query selects;
//! - gathered (when `L · (W + C) < NW + NC`, fewer selected slots than rows): `deepseek_v41_decode_gather_f32`
//!   decodes only each query's selected rows, then `deepseek_v41_fused_attention_gathered` reads them in order.

use super::attn::{AttnShape, or_one, placeholder};
use super::{In, Spec, numel, u};
use crate::kernels::def::{KernelDef, kernel_file};
use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, TArg};

pub(crate) const DECODE_ROWS: KernelDef = KernelDef {
    name: "deepseek_v41_decode_rows_f32",
    inputs: &["window", "pooled", "meta"],
    outputs: &["out"],
    source: kernel_file!("omlx/prefill/deepseek_v41_decode_rows_f32.metal"),
    header: Some(kernel_file!("omlx/headers/read_kv.h")),
};

pub(crate) const DECODE_GATHER: KernelDef = KernelDef {
    name: "deepseek_v41_decode_gather_f32",
    inputs: &["window", "pooled", "wi", "ci", "meta"],
    outputs: &["out"],
    source: kernel_file!("omlx/prefill/deepseek_v41_decode_gather_f32.metal"),
    header: Some(kernel_file!("omlx/headers/read_kv.h")),
};

const ATTN_INPUTS: &[&str] = &["q", "kv", "wi", "ci", "sink", "meta", "scalep"];

pub(crate) const MMA: KernelDef = KernelDef {
    name: "deepseek_v41_fused_attention",
    inputs: ATTN_INPUTS,
    outputs: &["out"],
    source: kernel_file!("omlx/prefill/deepseek_v41_fused_attention.metal"),
    header: Some(kernel_file!("omlx/headers/read_kv_simdgroup.h")),
};

pub(crate) const MMA_GATHERED: KernelDef = KernelDef {
    name: "deepseek_v41_fused_attention_gathered",
    inputs: ATTN_INPUTS,
    outputs: &["out"],
    source: kernel_file!("omlx/prefill/deepseek_v41_fused_attention_gathered.metal"),
    header: Some(kernel_file!("omlx/headers/read_kv_simdgroup.h")),
};

/// `rounded_packed_attention`'s matrix path needs at least this many slots (window + compressed) per query.
pub(crate) const MMA_MIN_SLOTS: i32 = 512;
/// Heads per threadgroup (`heads_per_tg`).
const HEADS_PER_TG: i32 = 8;

/// Whether `rounded_packed_attention` takes `fused_mma_attention`: `large` (≥ 8 heads, dim ≤ 512, ≥ 512 slots) and
/// `fused_attention.supported(q)` (bf16 q, dim a multiple of 32, at most 512, heads a multiple of 8).
pub(crate) fn takes_mma(s: &AttnShape, q_dtype: Dtype) -> bool {
    s.heads >= HEADS_PER_TG
        && s.heads % HEADS_PER_TG == 0
        && s.dim > 0
        && s.dim <= 512
        && s.dim % 32 == 0
        && q_dtype == Dtype::BF16
        && i64::from(s.window_slots) + i64::from(s.pooled_slots) >= i64::from(MMA_MIN_SLOTS)
}

/// The gathered variant: fewer selected slots over all queries than window and pooled rows.
pub(crate) fn gathered(s: &AttnShape) -> bool {
    i64::from(s.rows) * (i64::from(s.window_slots) + i64::from(s.pooled_slots))
        < i64::from(s.window_rows) + i64::from(s.pooled_rows)
}

fn check_shape(s: &AttnShape) -> Result<()> {
    ensure!(
        s.rows > 0
            && s.dim > 0
            && s.dim % 32 == 0
            && s.dim <= 512
            && s.window_rows >= 0
            && s.pooled_rows >= 0
            && s.window_slots >= 0
            && s.pooled_slots >= 0,
        "fused_mma_attention: {s:?}"
    );
    Ok(())
}

/// The f32 rows the attention kernel reads: every window and pooled row, or each query's selected ones.
fn kv_rows(s: &AttnShape, gathered: bool) -> Result<i32> {
    let n = if gathered {
        numel(&[s.rows, s.window_slots + s.pooled_slots])?
    } else {
        s.window_rows + s.pooled_rows
    };
    numel(&[n, s.dim])?;
    Ok(n.max(1))
}

/// The packed window [1, NW, D + D/32] and pooled [1, NC, D/2 + D/16] inputs (one-element placeholders when empty).
fn packed_inputs(s: &AttnShape) -> Result<[In; 2]> {
    let d = s.dim;
    Ok([
        or_one(vec![1, s.window_rows, d + d / 32], Dtype::U8)?,
        or_one(vec![1, s.pooled_rows, d / 2 + d / 16], Dtype::U8)?,
    ])
}

/// `deepseek_v41_decode_rows_f32`: every window row, then every pooled row, decoded to f32 [max(1, NW + NC), D].
pub(crate) fn decode_rows_spec(s: &AttnShape) -> Result<Spec> {
    check_shape(s)?;
    let n = kv_rows(s, false)?;
    let [window, pooled] = packed_inputs(s)?;
    Ok(Spec {
        template: vec![("D", TArg::Int(s.dim))],
        grid: [u(n * (s.dim / 8)), 1, 1],
        threadgroup: [256, 1, 1],
        inputs: vec![window, pooled, In::I32(vec![s.window_rows, s.pooled_rows])],
        outputs: vec![(vec![n, s.dim], Dtype::F32)],
    })
}

/// `deepseek_v41_decode_gather_f32`: each query's selected window rows (`wi`) then compressed rows (`ci`),
/// decoded to f32 [max(1, L · (W + C)), D] (zeros where an id is −1).
pub(crate) fn decode_gather_spec(s: &AttnShape) -> Result<Spec> {
    check_shape(s)?;
    let n = kv_rows(s, true)?;
    let [window, pooled] = packed_inputs(s)?;
    Ok(Spec {
        template: vec![("D", TArg::Int(s.dim))],
        grid: [u(n * (s.dim / 8)), 1, 1],
        threadgroup: [256, 1, 1],
        inputs: vec![
            window,
            pooled,
            or_one(vec![1, s.rows, s.window_slots], Dtype::I32)?,
            or_one(vec![1, s.rows, s.pooled_slots], Dtype::I32)?,
            In::I32(vec![
                s.window_slots,
                s.pooled_slots,
                s.window_rows,
                s.pooled_rows,
                s.rows,
            ]),
        ],
        outputs: vec![(vec![n, s.dim], Dtype::F32)],
    })
}

/// `deepseek_v41_fused_attention` (or `_gathered`): q bf16 [1, L, H, D], the decoded rows f32, wi [1, L, W] and
/// ci [1, L, C] i32, sink f32 [H] → [1, L, H, D] bf16 (rows-major). One threadgroup per (query, 8 heads) with
/// `SL` dimension slices: 32, halved until it divides D / 8.
pub(crate) fn mma_spec(s: &AttnShape, gathered: bool, scale: f32) -> Result<Spec> {
    check_shape(s)?;
    ensure!(
        s.heads >= HEADS_PER_TG && s.heads % HEADS_PER_TG == 0 && scale > 0.0,
        "fused_mma_attention: {s:?} scale {scale}"
    );
    let (l, h, d) = (s.rows, s.heads, s.dim);
    let mut slices = 32;
    while (d / 8) % slices != 0 {
        slices /= 2;
    }
    numel(&[l, h, d])?;
    Ok(Spec {
        template: vec![
            ("D", TArg::Int(d)),
            ("HT", TArg::Int(HEADS_PER_TG)),
            ("SL", TArg::Int(slices)),
            ("T", TArg::Dtype(Dtype::BF16)),
        ],
        grid: [u(h / HEADS_PER_TG * slices * 32), u(l), 1],
        threadgroup: [u(HEADS_PER_TG / 8 * slices * 32), 1, 1],
        inputs: vec![
            In::Array(vec![1, l, h, d], Dtype::BF16),
            In::Array(vec![kv_rows(s, gathered)?, d], Dtype::F32),
            or_one(vec![1, l, s.window_slots], Dtype::I32)?,
            or_one(vec![1, l, s.pooled_slots], Dtype::I32)?,
            In::Array(vec![h], Dtype::F32),
            In::I32(vec![
                h,
                s.window_slots,
                s.pooled_slots,
                s.window_rows,
                s.pooled_rows,
            ]),
            In::F32(vec![scale]),
        ],
        outputs: vec![(vec![1, l, h, d], Dtype::BF16)],
    })
}

/// The four kernels of `fused_mma_attention`, built once.
pub(crate) struct MmaKernels {
    decode_rows: MetalKernel,
    decode_gather: MetalKernel,
    attn: MetalKernel,
    attn_gathered: MetalKernel,
}

impl MmaKernels {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            decode_rows: DECODE_ROWS.build()?,
            decode_gather: DECODE_GATHER.build()?,
            attn: MMA.build()?,
            attn_gathered: MMA_GATHERED.build()?,
        })
    }

    /// `fused_mma_attention(q, window, pooled, wi, ci, sink, scale)` on the geometry `s` (its window and
    /// compressed slots `wi`'s and `ci`'s last axes): q bf16 [1, L, H, D], packed window rows [1, NW, D + D/32],
    /// packed pooled rows [1, NC, D/2 + D/16], wi / ci (any integer type), sink f32 [H] → bf16 [1, L, H, D].
    #[allow(clippy::too_many_arguments, reason = "the stock function's arguments")]
    pub(crate) fn attention(
        &self,
        s: &AttnShape,
        q: &Array,
        window: &Array,
        pooled: &Array,
        wi: &Array,
        ci: &Array,
        sink: &Array,
        scale: f32,
    ) -> Result<Array> {
        let g = gathered(s);
        let spec = mma_spec(s, g, scale)?;
        let (window, pooled) = (
            placeholder(window, Dtype::U8)?,
            placeholder(pooled, Dtype::U8)?,
        );
        let (wi, ci) = (placeholder(wi, Dtype::I32)?, placeholder(ci, Dtype::I32)?);
        let [kv] = if g {
            decode_gather_spec(s)?.call_n(&self.decode_gather, &[&window, &pooled, &wi, &ci])?
        } else {
            decode_rows_spec(s)?.call_n(&self.decode_rows, &[&window, &pooled])?
        };
        let k = if g { &self.attn_gathered } else { &self.attn };
        let [out] = spec.call_n(k, &[q, &kv, &wi, &ci, sink])?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::census::{self, check_call, check_def, in_ints, in_shape, prefill_calls};

    fn scale() -> f32 {
        (512f64).powf(-0.5) as f32
    }

    /// The geometry of a recorded attention call (from its `meta`, q, wi and ci).
    fn attn_shape(c: &serde_json::Value) -> AttnShape {
        let q = in_shape(c, "q");
        let meta = in_ints(c, "meta");
        AttnShape {
            rows: q[1],
            heads: q[2],
            dim: q[3],
            window_rows: meta[3],
            pooled_rows: meta[4],
            window_slots: meta[1],
            pooled_slots: meta[2],
        }
    }

    /// Every recorded call of the four kernels has the launch its spec makes, and the variant each recorded
    /// attention call ran is the one [`gathered`] picks for its shape.
    #[test]
    fn mma_kernels_match_manifest() {
        let m = census::prefill();
        for k in [&DECODE_ROWS, &DECODE_GATHER, &MMA, &MMA_GATHERED] {
            check_def(m, k);
        }
        for (def, g) in [(&MMA, false), (&MMA_GATHERED, true)] {
            for c in prefill_calls(def.name) {
                let s = attn_shape(c);
                assert!(takes_mma(&s, Dtype::BF16), "{s:?}");
                assert_eq!(gathered(&s), g, "{s:?}");
                check_call(def, &mma_spec(&s, g, scale()).unwrap(), c);
            }
        }
        for c in prefill_calls(DECODE_ROWS.name) {
            let meta = in_ints(c, "meta");
            let s = AttnShape {
                rows: 1,
                heads: 8,
                dim: 512,
                window_rows: meta[0],
                pooled_rows: meta[1],
                window_slots: 0,
                pooled_slots: 0,
            };
            check_call(&DECODE_ROWS, &decode_rows_spec(&s).unwrap(), c);
        }
        for c in prefill_calls(DECODE_GATHER.name) {
            let meta = in_ints(c, "meta");
            let s = AttnShape {
                rows: meta[4],
                heads: 8,
                dim: 512,
                window_rows: meta[2],
                pooled_rows: meta[3],
                window_slots: meta[0],
                pooled_slots: meta[1],
            };
            check_call(&DECODE_GATHER, &decode_gather_spec(&s).unwrap(), c);
        }
    }

    /// The dispatch boundaries: 511 / 512 slots, heads a multiple of 8, bf16 q, dim ≤ 512, and the gathered switch.
    #[test]
    fn mma_dispatch_boundaries() {
        let s = AttnShape {
            rows: 5,
            heads: 32,
            dim: 512,
            window_rows: 133,
            pooled_rows: 2050,
            window_slots: 128,
            pooled_slots: 384,
        };
        assert!(takes_mma(&s, Dtype::BF16));
        assert!(!takes_mma(&s, Dtype::F16));
        assert!(!takes_mma(
            &AttnShape {
                pooled_slots: 383,
                ..s
            },
            Dtype::BF16
        ));
        assert!(!takes_mma(&AttnShape { heads: 12, ..s }, Dtype::BF16));
        assert!(!takes_mma(&AttnShape { heads: 0, ..s }, Dtype::BF16));
        assert!(!takes_mma(&AttnShape { dim: 1024, ..s }, Dtype::BF16));
        // 5 · 512 = 2560 slots vs 2183 rows: decode every row; 4 rows (2048 < 2183): gather
        assert!(!gathered(&s));
        assert!(gathered(&AttnShape { rows: 4, ..s }));
        assert!(!gathered(&AttnShape {
            rows: 4,
            pooled_rows: 2048 - 133,
            ..s
        }));
        assert!(gathered(&AttnShape {
            rows: 4,
            pooled_rows: 2048 - 132,
            ..s
        }));
        assert!(mma_spec(&AttnShape { heads: 12, ..s }, false, scale()).is_err());
        assert!(mma_spec(&AttnShape { dim: 100, ..s }, false, scale()).is_err());
        // smaller heads take fewer slices: D = 128 → D / 8 = 16 → 16 slices
        let small = mma_spec(&AttnShape { dim: 128, ..s }, false, scale()).unwrap();
        assert_eq!(small.template[2], ("SL", TArg::Int(16)));
        assert_eq!(small.threadgroup, [512, 1, 1]);
    }
}
