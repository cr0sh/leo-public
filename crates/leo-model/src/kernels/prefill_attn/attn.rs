//! The prefill attention kernels: RoPE + activation (`activation.py:222` `rope_activation`), KV packing
//! (`packed_kv.py:86` `fused_pack_activation`), and the sparse attention: the tensor-unit path
//! (`packed_attention.py:243` `nax_packed_sparse_attention`: `deepseek_v41_unpack_kv_rows` + Leo's
//! `leo_prefill_attention`, oMLX's `omlx_dsv4_sparse_attention_nax` with the RoPE of q on its load and the inverse
//! RoPE + activation on its store, bit for bit but for subnormals in q against keys no norm lets through:
//! `kernels/leo/prefill_attn/PROVENANCE.md`), the simdgroup matrix path (`fused_attention.fused_mma_attention`,
//! [`super::mma`]) or the packed online-softmax path (`packed_attention.py:376` `_fused_attention`:
//! `deepseek_v41_online_fused` + `deepseek_v41_online_merge`), these two between separate RoPE passes. oMLX's tensor-unit
//! kernel is the tests' reference (`super::stock`).
//!
//! [`AttnKernels::attention`] makes stock's choice between them (`language.py:451-482`,
//! `packed_attention.py:316` `rounded_packed_attention`), with one deliberate departure: the window-only
//! layers (0 and 1: no compressed rows, no selected slots) take the tensor-unit path too when its row and head
//! conditions hold, with one-element placeholders for `pooled` and `topk` (no weight goes to them when K = 0), where
//! stock runs `_fused_attention`. That kernel rounds the softmax weights to bf16 before P·V, the tensor-unit one
//! keeps them in fp16, so these layers' outputs are close to stock's but not byte-equal (docs/kernels.md, "Prefill
//! window-only attention on the tensor unit").

use super::mma::{MmaKernels, takes_mma};
use super::{In, Spec, numel, u};
use crate::kernels::def::{KernelDef, kernel_file};
use crate::kernels::index::rope_template;
use anyhow::{Result, ensure};
use leo_mlx::tap::stage;
use leo_mlx::{Array, Dtype, MetalKernel, TArg, ops};

pub(crate) const ROPE: KernelDef = KernelDef {
    name: "v41_rope_activation",
    inputs: &["x", "cosv", "sinv"],
    outputs: &["y"],
    source: kernel_file!("omlx/prefill/v41_rope_activation.metal"),
    header: None,
};

pub(crate) const PACK: KernelDef = KernelDef {
    name: "v41_pack_kv_exact",
    inputs: &["x"],
    outputs: &["y"],
    source: kernel_file!("omlx/prefill/v41_pack_kv_exact.metal"),
    header: None,
};

pub(crate) const UNPACK: KernelDef = KernelDef {
    name: "deepseek_v41_unpack_kv_rows",
    inputs: &["window", "pooled", "meta"],
    outputs: &["local_out", "pooled_out"],
    source: kernel_file!("omlx/prefill/deepseek_v41_unpack_kv_rows.metal"),
    header: Some(kernel_file!("omlx/headers/read_kv.h")),
};

/// The tensor-unit attention with the RoPE of q and the inverse RoPE + act_quant of its output (Leo's own kernel).
pub(crate) const NAX: KernelDef = KernelDef {
    name: "leo_prefill_attention",
    inputs: &[
        "q", "kv", "pooled", "topk", "sinks", "params", "scalep", "cosv", "sinv",
    ],
    outputs: &["out"],
    source: kernel_file!("leo/prefill_attn/attention.metal"),
    header: Some((
        "leo/prefill_attn/helpers.h",
        concat!(
            include_str!("../../../../../kernels/omlx/headers/mpp_tensor_ops.h"),
            include_str!("../../../../../kernels/leo/prefill_attn/helpers.h")
        ),
    )),
};

pub(crate) const FUSED: KernelDef = KernelDef {
    name: "deepseek_v41_online_fused",
    inputs: &["q", "window", "pooled", "wi", "ci", "meta", "scalep"],
    outputs: &["partial"],
    source: kernel_file!("omlx/prefill/deepseek_v41_online_fused.metal"),
    header: Some(kernel_file!("omlx/headers/read_kv.h")),
};

pub(crate) const MERGE: KernelDef = KernelDef {
    name: "deepseek_v41_online_merge",
    inputs: &["partial", "sink", "meta"],
    outputs: &["out"],
    source: kernel_file!("omlx/prefill/deepseek_v41_online_merge.metal"),
    header: Some(kernel_file!("omlx/headers/read_kv.h")),
};

/// The head dimension the unpack and tensor-unit kernels are written for, and the packed row widths at it:
/// window rows fp8 + one e8m0 scale per 32 (528 bytes), compressed rows fp4 + one e4m3 scale per 16 (288 bytes).
pub(crate) const HEAD_DIM: i32 = 512;
pub(crate) const WINDOW_WIDTH: i32 = HEAD_DIM + HEAD_DIM / 32;
pub(crate) const POOLED_WIDTH: i32 = HEAD_DIM / 2 + HEAD_DIM / 16;
/// The tensor-unit attention: heads per threadgroup group, and the fewest query rows (`sparse_attention_nax`
/// `_HEADS_PER_GROUP`, `MIN_ROWS`).
pub(crate) const NAX_HEADS_PER_GROUP: i32 = 32;
/// The rotated dimensions [`NAX`] is written for.
const NAX_ROPE_DIM: i32 = 64;
pub(crate) const NAX_MIN_ROWS: i32 = 16;
/// The tensor-unit path decodes every pooled row; it needs a query row per this many (`_POOLED_ROWS_PER_QUERY`).
pub(crate) const NAX_POOLED_ROWS_PER_QUERY: i32 = 512;
/// `_fused_attention` holds at most this many slots (window + compressed) per query.
pub(crate) const FUSED_MAX_SLOTS: i32 = 2048;

/// The three packed formats of `pack_activation` (`quantization.py:158`) the prefill path writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pack {
    /// Window KV rows: fp8 values, one e8m0 scale per 32 (`bits=8`).
    Window,
    /// Compressed KV rows: fp4 values, one e4m3 scale per 16 (`bits=4, group_size=16, e4m3_scale=True`).
    Compressed,
    /// Index keys: fp4 values, one e8m0 scale per 32 (`bits=4`).
    Index,
}

impl Pack {
    /// (bits, group size, e4m3 scales).
    pub(crate) fn format(self) -> (i32, i32, bool) {
        match self {
            Pack::Window => (8, 32, false),
            Pack::Compressed => (4, 16, true),
            Pack::Index => (4, 32, false),
        }
    }

    /// `_minimum_bits`: the f32 bits of the amax floor (DeepSeek kernel.py: 1e-4 for fp8, 6 · 2^-9 for fp4 with
    /// e4m3 scales, 6 · 2^-126 with e8m0 scales).
    pub(crate) fn min_bits(self) -> i32 {
        let floor = match self {
            Pack::Window => 1e-4f32,
            Pack::Compressed => 6.0 * 2f32.powi(-9),
            Pack::Index => 6.0 * 2f32.powi(-126),
        };
        floor.to_bits() as i32
    }

    /// Bytes of a packed row of `dim` values.
    pub(crate) fn width(self, dim: i32) -> i32 {
        let (bits, g, _) = self.format();
        dim * bits / 8 + dim / g
    }
}

fn check_dt(what: &str, dt: Dtype) -> Result<()> {
    ensure!(
        matches!(dt, Dtype::BF16 | Dtype::F16 | Dtype::F32),
        "{what}: dtype {dt:?}"
    );
    Ok(())
}

/// `rope_activation(x, cos, sin, inverse, quantize)`: RoPE on the last `rd` values of each row of x [1, L, .., D];
/// cos/sin f32 [L, rd / 2]; `quantize`: act_quant (fp8 round trip per 32) of the result. The template is the same at
/// every L ([`rope_template`]).
pub(crate) fn rope_spec(
    x: &[i32],
    dt: Dtype,
    rd: i32,
    inverse: bool,
    quantize: bool,
) -> Result<Spec> {
    check_dt("rope", dt)?;
    let n = x.len();
    ensure!(n >= 3, "rope of {x:?}");
    let d = x[n - 1];
    ensure!(
        d > 0 && d % 32 == 0 && rd > 0 && rd % 8 == 0 && rd <= d,
        "rope of {x:?}: dim {d}, rope dim {rd}"
    );
    let size = numel(x)?;
    ensure!(size > 0, "rope of an empty array");
    let table = vec![x[1], rd / 2];
    Ok(Spec {
        template: rope_template(x, dt, rd, inverse, quantize)?,
        grid: [u(size / 8), 1, 1],
        threadgroup: [256, 1, 1],
        inputs: vec![
            In::Array(x.to_vec(), dt),
            In::Array(table.clone(), Dtype::F32),
            In::Array(table, Dtype::F32),
        ],
        outputs: vec![(x.to_vec(), dt)],
    })
}

/// `fused_pack_activation(x, bits, group_size, e4m3_scale)`: rows of x [.., D] → u8 [.., width] (values, then one
/// scale byte per group).
pub(crate) fn pack_spec(x: &[i32], dt: Dtype, mode: Pack) -> Result<Spec> {
    check_dt("pack", dt)?;
    let (bits, g, e4s) = mode.format();
    let n = x.len();
    ensure!(n >= 1, "pack of a scalar");
    let d = x[n - 1];
    ensure!(d > 0 && d % 32 == 0, "pack of {x:?}: dim {d}");
    let size = numel(x)?;
    ensure!(size > 0, "pack of an empty array");
    let mut out = x.to_vec();
    out[n - 1] = mode.width(d);
    Ok(Spec {
        template: vec![
            ("D", TArg::Int(d)),
            ("BITS", TArg::Int(bits)),
            ("G", TArg::Int(g)),
            ("E4S", TArg::Bool(e4s)),
            ("MIN_BITS", TArg::Int(mode.min_bits())),
        ],
        grid: [u(d), u(size / d), 1],
        threadgroup: [u(d.min(256)), 1, 1],
        inputs: vec![In::Array(x.to_vec(), dt)],
        outputs: vec![(out, Dtype::U8)],
    })
}

/// `deepseek_v41_unpack_kv_rows`: window rows u8 [1, S, 528] and pooled rows u8 [1, P, 288] → bf16
/// [1, 1, S, 512] and [1, P, 512].
pub(crate) fn unpack_spec(window_rows: i32, pooled_rows: i32) -> Result<Spec> {
    ensure!(
        window_rows >= 0 && pooled_rows >= 0,
        "unpack of {window_rows} + {pooled_rows} rows"
    );
    let total = numel(&[window_rows + pooled_rows, HEAD_DIM])?;
    Ok(Spec {
        template: vec![],
        grid: [u(total), 1, 1],
        threadgroup: [256, 1, 1],
        inputs: vec![
            In::Array(vec![1, window_rows, WINDOW_WIDTH], Dtype::U8),
            or_one(vec![1, pooled_rows, POOLED_WIDTH], Dtype::U8)?,
            In::I32(vec![window_rows, pooled_rows]),
        ],
        outputs: vec![
            (vec![1, 1, window_rows, HEAD_DIM], Dtype::BF16),
            (vec![1, pooled_rows.max(1), HEAD_DIM], Dtype::BF16),
        ],
    })
}

/// The geometry of one sparse attention call.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttnShape {
    /// Query rows (the chunk's length).
    pub rows: i32,
    pub heads: i32,
    pub dim: i32,
    /// Window KV rows in the buffer (old + new) and compressed KV rows.
    pub window_rows: i32,
    pub pooled_rows: i32,
    /// Window slots and selected compressed slots per query (`wi`, `ci`'s last axis).
    pub window_slots: i32,
    pub pooled_slots: i32,
}

/// RoPE of q, `sparse_topk_attention_nax(q, kv, pooled, topk, sinks, scale, offset, window, ratio, q_token_major=True,
/// p_lo=False)`, inverse RoPE + act_quant: q bf16 [L, H, 512], kv bf16 [S, 512], pooled bf16 [P, 512], topk u32 [L, K],
/// sinks f32 [H], cos/sin f32 [L, 32] → bf16 [L, H, 512]. Nothing in the template depends on the call.
pub(crate) fn nax_spec(
    s: &AttnShape,
    start: i32,
    window: i32,
    ratio: i32,
    scale: f32,
) -> Result<Spec> {
    let (l, h) = (s.rows, s.heads);
    ensure!(
        s.dim == HEAD_DIM
            && h > 0
            && h % NAX_HEADS_PER_GROUP == 0
            && l >= NAX_MIN_ROWS
            && s.window_rows > 0
            && ((s.pooled_rows == 0 && s.pooled_slots == 0)
                || (s.pooled_rows > 0 && s.pooled_slots > 0))
            && window >= 1
            && ratio >= 1
            && start >= 0
            && scale > 0.0,
        "tensor-unit attention: {s:?} start {start} window {window} ratio {ratio} scale {scale}"
    );
    numel(&[l, h, HEAD_DIM])?;
    numel(&[l, 256])?;
    let table = In::Array(vec![l, NAX_ROPE_DIM / 2], Dtype::F32);
    Ok(Spec {
        template: vec![("T", TArg::Dtype(Dtype::BF16))],
        grid: [u(l * 256), u(h / NAX_HEADS_PER_GROUP), 1],
        threadgroup: [256, 1, 1],
        inputs: vec![
            In::Array(vec![l, h, HEAD_DIM], Dtype::BF16),
            In::Array(vec![s.window_rows, HEAD_DIM], Dtype::BF16),
            In::Array(vec![s.pooled_rows.max(1), HEAD_DIM], Dtype::BF16),
            or_one(vec![l, s.pooled_slots], Dtype::U32)?,
            In::Array(vec![h], Dtype::F32),
            In::I32(vec![
                start,
                window,
                ratio,
                s.pooled_rows,
                s.window_rows,
                l,
                s.pooled_slots,
                h,
            ]),
            In::F32(vec![scale]),
            table.clone(),
            table,
        ],
        outputs: vec![(vec![l, h, HEAD_DIM], Dtype::BF16)],
    })
}

/// An array input of `shape`, or stock's one-element placeholder when it is empty.
pub(crate) fn or_one(shape: Vec<i32>, dt: Dtype) -> Result<In> {
    Ok(if numel(&shape)? == 0 {
        In::Array(vec![1], dt)
    } else {
        In::Array(shape, dt)
    })
}

/// `a.astype(dt) if a.size else mx.zeros((1,), dt)`: what stock passes for a possibly empty input.
pub(crate) fn placeholder(a: &Array, dt: Dtype) -> Result<Array> {
    if numel(&a.shape())? == 0 {
        ops::zeros(&[1], dt)
    } else {
        ops::astype(a, dt)
    }
}

/// `_fused_attention`'s slots per block and blocks: (chunk, blocks).
pub(crate) fn fused_blocks(s: &AttnShape) -> (i32, i32) {
    let count = s.window_slots + s.pooled_slots;
    let chunk = if count <= 1024 { 32 } else { 64 };
    (chunk, ((count + chunk - 1) / chunk).max(1))
}

/// `_fused_attention`'s first kernel: q [1, L, H, D] (bf16), packed window [1, S, D + D/32] and pooled
/// [1, P, D/2 + D/16] rows, window ids `wi` i32 [1, L, W] and compressed ids `ci` i32 [1, L, C] → partial f32
/// [1, L, H, NB, D + 2]. Empty arrays are replaced by one-element placeholders, as stock does.
pub(crate) fn fused_spec(s: &AttnShape, scale: f32) -> Result<Spec> {
    let (l, h, d) = (s.rows, s.heads, s.dim);
    let count = s.window_slots + s.pooled_slots;
    ensure!(
        l > 0 && h > 0 && d > 0 && d % 32 == 0 && s.window_slots >= 0 && s.pooled_slots >= 0,
        "packed attention: {s:?}"
    );
    ensure!(
        count <= FUSED_MAX_SLOTS,
        "packed attention over {count} slots: _fused_attention holds at most {FUSED_MAX_SLOTS}"
    );
    let (chunk, blocks) = fused_blocks(s);
    numel(&[l, h, blocks, d + 2])?;
    Ok(Spec {
        template: vec![
            ("D", TArg::Int(d)),
            ("NB", TArg::Int(blocks)),
            ("CHUNK", TArg::Int(chunk)),
        ],
        grid: [u(h * blocks * 32), u(l), 1],
        threadgroup: [u(blocks * 32), 1, 1],
        inputs: vec![
            In::Array(vec![1, l, h, d], Dtype::BF16),
            or_one(vec![1, s.window_rows, d + d / 32], Dtype::U8)?,
            or_one(vec![1, s.pooled_rows, d / 2 + d / 16], Dtype::U8)?,
            or_one(vec![1, l, s.window_slots], Dtype::I32)?,
            or_one(vec![1, l, s.pooled_slots], Dtype::I32)?,
            In::I32(vec![
                h,
                s.window_slots,
                s.pooled_slots,
                s.window_rows,
                s.pooled_rows,
            ]),
            In::F32(vec![scale]),
        ],
        outputs: vec![(vec![1, l, h, blocks, d + 2], Dtype::F32)],
    })
}

/// `_fused_attention`'s merge: partial f32 [1, L, H, NB, D + 2], sink f32 [H] → [1, L, H, D] in `dt`.
pub(crate) fn merge_spec(s: &AttnShape, dt: Dtype) -> Result<Spec> {
    check_dt("packed attention merge", dt)?;
    let (l, h, d) = (s.rows, s.heads, s.dim);
    let (chunk, blocks) = fused_blocks(s);
    Ok(Spec {
        template: vec![
            ("D", TArg::Int(d)),
            ("T", TArg::Dtype(dt)),
            ("CHUNK", TArg::Int(chunk)),
        ],
        grid: [u((h * (d / 32) + 3) / 4 * 128), u(l), 1],
        threadgroup: [128, 1, 1],
        inputs: vec![
            In::Array(vec![1, l, h, blocks, d + 2], Dtype::F32),
            In::Array(vec![h], Dtype::F32),
            In::I32(vec![h, blocks]),
        ],
        outputs: vec![(vec![1, l, h, d], dt)],
    })
}

/// Whether the tensor-unit path ([`NAX`]) applies: heads per rank a multiple of 32
/// (`sparse_topk_attention_nax` returns None otherwise, e.g. 16 heads at TP = 4), at least 16 query rows, window
/// rows, and either window-only (no compressed rows and no selected slots: Leo's departure from stock, which
/// requires both) or compressed with a query row per 512 pooled rows (stock's `nax_packed_sparse_attention`
/// conditions; the machine has tensor units, the census's probe).
pub(crate) fn takes_nax(s: &AttnShape) -> bool {
    let pooled_ok = (s.pooled_rows == 0 && s.pooled_slots == 0)
        || (s.pooled_rows > 0
            && s.pooled_slots > 0
            && i64::from(s.rows) * i64::from(NAX_POOLED_ROWS_PER_QUERY)
                >= i64::from(s.pooled_rows));
    s.rows >= NAX_MIN_ROWS
        && s.heads > 0
        && s.heads % NAX_HEADS_PER_GROUP == 0
        && s.dim == HEAD_DIM
        && s.window_rows > 0
        && pooled_ok
}

/// The attention side's kernels, built once.
pub(crate) struct AttnKernels {
    rope: MetalKernel,
    pack: MetalKernel,
    unpack: MetalKernel,
    nax: MetalKernel,
    mma: MmaKernels,
    fused: MetalKernel,
    merge: MetalKernel,
}

/// The rows of a 3-d array's middle axis, or 0 for a placeholder.
fn rows_of(a: &Array) -> i32 {
    let s = a.shape();
    if s.len() == 3 { s[1] } else { 0 }
}

/// The shape of a tensor-unit attention call: q [1, L, H, D], packed rows [1, S, _] and [1, P, _], ci [1, L, K].
pub(super) fn nax_shape(
    q: &Array,
    window: &Array,
    pooled: &Array,
    ci: &Array,
    window_size: i32,
) -> Result<AttnShape> {
    let qs = q.shape();
    ensure!(qs.len() == 4 && qs[0] == 1, "attention q of {qs:?}");
    Ok(AttnShape {
        rows: qs[1],
        heads: qs[2],
        dim: qs[3],
        window_rows: rows_of(window),
        pooled_rows: rows_of(pooled),
        window_slots: window_size,
        pooled_slots: *ci.shape().last().unwrap_or(&0),
    })
}

/// Whether a call takes the tensor-unit path: [`takes_nax`], and, as stock requires too, packed rows of 528 / 288 bytes.
pub(super) fn on_tensor_unit(
    q: &Array,
    window: &Array,
    pooled: &Array,
    ci: &Array,
    window_size: i32,
) -> Result<bool> {
    let s = nax_shape(q, window, pooled, ci, window_size)?;
    Ok(takes_nax(&s)
        && window.shape().last() == Some(&WINDOW_WIDTH)
        && (s.pooled_rows == 0 || pooled.shape().last() == Some(&POOLED_WIDTH)))
}
impl AttnKernels {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            rope: ROPE.build()?,
            pack: PACK.build()?,
            unpack: UNPACK.build()?,
            nax: NAX.build()?,
            mma: MmaKernels::new()?,
            fused: FUSED.build()?,
            merge: MERGE.build()?,
        })
    }

    /// `rope_activation`: see [`rope_spec`]; the RoPE dimension is cos's last axis × 2.
    pub(crate) fn rope(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        inverse: bool,
        quantize: bool,
    ) -> Result<Array> {
        let cs = cos.shape();
        ensure!(cs.len() == 2, "rope table of {cs:?}");
        let spec = rope_spec(&x.shape(), x.dtype(), cs[1] * 2, inverse, quantize)?;
        let [y] = spec.call_n(&self.rope, &[x, cos, sin])?;
        Ok(y)
    }

    /// `pack_activation` in one of the prefill formats.
    pub(crate) fn pack(&self, x: &Array, mode: Pack) -> Result<Array> {
        let [y] = pack_spec(&x.shape(), x.dtype(), mode)?.call_n(&self.pack, &[x])?;
        Ok(y)
    }

    /// `deepseek_v41_unpack_kv_rows`: (local bf16 [1, 1, S, 512], pooled bf16 [1, P, 512]).
    pub(crate) fn unpack_kv_rows(&self, window: &Array, pooled: &Array) -> Result<(Array, Array)> {
        let spec = unpack_spec(rows_of(window), rows_of(pooled))?;
        let pooled = placeholder(pooled, Dtype::U8)?;
        let [local, pooled] = spec.call_n(&self.unpack, &[window, &pooled])?;
        stage("unpack", &[&local, &pooled])?;
        Ok((local, pooled))
    }

    /// The tensor-unit path once its conditions hold ([`takes_nax`]): RoPE of q, `nax_packed_sparse_attention`, inverse
    /// RoPE + act_quant. q bf16 [1, L, H, 512], cos/sin f32 [L, 32], packed window [1, S, 528] and pooled [1, P, 288]
    /// rows, ci [1, L, K] (any integer type), sink f32 [H] → bf16 [1, L, H, 512]. Window-only (P = 0, K = 0): the kernel
    /// gets one-element `pooled` and `topk` placeholders and ratio 1. With K = 0 it never reads `topk` and masks every
    /// slot past the window, so `pooled` gets no weight (a tile's padding slots may load its row 0, kept in bounds by the
    /// placeholder). `kept`: see [`Self::nax_inputs`].
    #[allow(clippy::too_many_arguments, reason = "the stock function's arguments")]
    pub(crate) fn nax_attention(
        &self,
        q: &Array,
        cos: &Array,
        sin: &Array,
        window: &Array,
        pooled: &Array,
        kept: &mut Option<Array>,
        ci: &Array,
        sink: &Array,
        scale: f32,
        start: i32,
        ratio: i32,
        window_size: i32,
    ) -> Result<Array> {
        let s = nax_shape(q, window, pooled, ci, window_size)?;
        let spec = nax_spec(&s, start, window_size, ratio.max(1), scale)?;
        let [q, kv, pooled, topk, sinks] =
            self.nax_inputs(&s, q, window, pooled, kept, ci, sink)?;
        let [out] = spec.call_n(&self.nax, &[&q, &kv, &pooled, &topk, &sinks, cos, sin])?;
        ops::reshape(&out, &[1, s.rows, s.heads, HEAD_DIM])
    }

    /// The tensor-unit kernels' array inputs: q [L, H, 512], the unpacked window and compressed rows, the selected
    /// ids u32 [L, K] and the sinks. `kept` holds the compressed rows as the first call that needs them unpacked them,
    /// bf16 [1, P, 512]: this call fills it when it is empty, else unpacks its window alone and reads the rows there.
    #[allow(clippy::too_many_arguments, reason = "the stock function's arguments")]
    pub(super) fn nax_inputs(
        &self,
        s: &AttnShape,
        q: &Array,
        window: &Array,
        pooled: &Array,
        kept: &mut Option<Array>,
        ci: &Array,
        sink: &Array,
    ) -> Result<[Array; 5]> {
        let (local, pooled) = if let Some(rows) = kept {
            ensure!(
                rows.shape() == [1, s.pooled_rows, HEAD_DIM],
                "unpacked rows {:?} of {} compressed ones",
                rows.shape(),
                s.pooled_rows
            );
            let none = ops::zeros(&[1, 0, POOLED_WIDTH], Dtype::U8)?;
            (self.unpack_kv_rows(window, &none)?.0, rows.clone())
        } else {
            let (local, rows) = self.unpack_kv_rows(window, pooled)?;
            if s.pooled_rows > 0 {
                *kept = Some(rows.clone());
            }
            (local, rows)
        };
        let q = ops::reshape(q, &[s.rows, s.heads, s.dim])?;
        let kv = ops::reshape(&local, &[s.window_rows, HEAD_DIM])?;
        let pooled = if s.pooled_rows == 0 {
            ops::zeros(&[1, HEAD_DIM], Dtype::BF16)?
        } else {
            ops::reshape(&pooled, &[s.pooled_rows, HEAD_DIM])?
        };
        let topk = if s.pooled_slots == 0 {
            ops::zeros(&[1], Dtype::U32)?
        } else {
            ops::reshape(&ops::astype(ci, Dtype::U32)?, &[s.rows, s.pooled_slots])?
        };
        Ok([q, kv, pooled, topk, ops::astype(sink, Dtype::F32)?])
    }

    /// `_fused_attention(q, window, pooled, wi, ci, sink, scale)`: q [1, L, H, D] bf16, packed window rows
    /// [1, S, D + D/32], packed pooled rows [1, P, D/2 + D/16], wi [1, L, W], ci [1, L, C] (any integer type),
    /// sink f32 [H] → [1, L, H, D] in q's dtype.
    #[allow(clippy::too_many_arguments, reason = "the stock function's arguments")]
    pub(crate) fn fused_attention(
        &self,
        q: &Array,
        window: &Array,
        pooled: &Array,
        wi: &Array,
        ci: &Array,
        sink: &Array,
        scale: f32,
    ) -> Result<Array> {
        let qs = q.shape();
        ensure!(qs.len() == 4 && qs[0] == 1, "attention q of {qs:?}");
        let last = |a: &Array| *a.shape().last().unwrap_or(&0);
        let s = AttnShape {
            rows: qs[1],
            heads: qs[2],
            dim: qs[3],
            window_rows: rows_of(window),
            pooled_rows: rows_of(pooled),
            window_slots: last(wi),
            pooled_slots: last(ci),
        };
        let spec = fused_spec(&s, scale)?;
        let (window, pooled) = (
            placeholder(window, Dtype::U8)?,
            placeholder(pooled, Dtype::U8)?,
        );
        let (wi, ci) = (placeholder(wi, Dtype::I32)?, placeholder(ci, Dtype::I32)?);
        let [partial] = spec.call_n(&self.fused, &[q, &window, &pooled, &wi, &ci])?;
        let [out] = merge_spec(&s, q.dtype())?.call_n(&self.merge, &[&partial, sink])?;
        Ok(out)
    }

    /// `rounded_packed_attention` past the tensor-unit path: `fused_mma_attention` when [`takes_mma`] (≥ 512 slots), else
    /// `_fused_attention` (at most [`FUSED_MAX_SLOTS`] slots; stock's three-kernel path past that is not ported and
    /// fails). q after its RoPE [1, L, H, D] → [1, L, H, D]; the other arguments as [`Self::fused_attention`].
    #[allow(clippy::too_many_arguments, reason = "the stock function's arguments")]
    pub(super) fn packed_attention(
        &self,
        q: &Array,
        window: &Array,
        pooled: &Array,
        wi: &Array,
        ci: &Array,
        sink: &Array,
        scale: f32,
    ) -> Result<Array> {
        let slots = |a: &Array| *a.shape().last().unwrap_or(&0);
        let packed = nax_shape(q, window, pooled, ci, slots(wi))?;
        if takes_mma(&packed, q.dtype()) {
            self.mma
                .attention(&packed, q, window, pooled, wi, ci, sink, scale)
        } else {
            self.fused_attention(q, window, pooled, wi, ci, sink, scale)
        }
    }

    /// The attention of `Attention.__call__` (`language.py:451-493`) on a TP rank, from the projected q to wo_a's input:
    /// RoPE of q, the attention, and the inverse RoPE + act_quant of its output. q bf16 [1, L, H, D] and its angles
    /// cos/sin f32 [L, rd / 2] → bf16 [1, L, H, D]. The path is stock's choice except for the window-only layers (module
    /// docs): one tensor-unit kernel for all three ([`Self::nax_attention`]) when [`takes_nax`] (stock's conditions, or
    /// window-only with at least 16 rows), else [`Self::packed_attention`] between two passes of [`Self::rope`], which
    /// reads the packed rows and leaves `kept` ([`Self::nax_inputs`]) alone.
    #[allow(clippy::too_many_arguments, reason = "the stock function's arguments")]
    pub(crate) fn attention(
        &self,
        q: &Array,
        cos: &Array,
        sin: &Array,
        window: &Array,
        pooled: &Array,
        kept: &mut Option<Array>,
        wi: &Array,
        ci: &Array,
        sink: &Array,
        scale: f32,
        start: i32,
        ratio: i32,
        window_size: i32,
    ) -> Result<Array> {
        if on_tensor_unit(q, window, pooled, ci, window_size)? {
            let out = self.nax_attention(
                q,
                cos,
                sin,
                window,
                pooled,
                kept,
                ci,
                sink,
                scale,
                start,
                ratio,
                window_size,
            )?;
            stage("rope_attention", &[&out])?;
            return Ok(out);
        }
        let q = self.rope(q, cos, sin, false, false)?;
        stage("rope_q", &[&q])?;
        let out = self.packed_attention(&q, window, pooled, wi, ci, sink, scale)?;
        stage("attention", &[&out])?;
        let out = self.rope(&out, cos, sin, true, true)?;
        stage("rope_out", &[&out])?;
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::super::stock::{
        STOCK_NAX, Stock, heads_major_rope_spec, own_bounds, stock_nax_spec,
    };
    use super::*;
    use crate::dspark::verify::tests::raw;
    use crate::kernels::census::{
        self, check_call, check_def, in_ints, in_shape, out_shape, prefill_calls, tbool, tint,
    };
    use crate::kernels::ffn::tests::{Rng, bf16, bits};
    use leo_mlx::test::{gpu_lock, gpu_lock_for};

    fn dt_of(call: &serde_json::Value, input: &str) -> Dtype {
        let i = call["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .find(|i| i["name"] == input)
            .unwrap();
        match i["dtype"].as_str().unwrap() {
            "bfloat16" => Dtype::BF16,
            "float32" => Dtype::F32,
            other => panic!("dtype {other}"),
        }
    }

    /// The reduced model's attention scale, head_dim^-0.5 as f32.
    fn scale() -> f32 {
        (512f64).powf(-0.5) as f32
    }

    #[test]
    fn attn_kernels_match_manifest() {
        let m = census::prefill();
        for k in [&ROPE, &PACK, &UNPACK, &STOCK_NAX, &FUSED, &MERGE] {
            check_def(m, k);
        }
        for c in prefill_calls(ROPE.name) {
            let (x, dt, rd) = (in_shape(c, "x"), dt_of(c, "x"), in_shape(c, "cosv")[1] * 2);
            let (inverse, quantize) = (tbool(c, "INVERSE"), tbool(c, "QUANT"));
            let spec = if tbool(c, "HEADS_MAJOR") {
                heads_major_rope_spec(x.try_into().unwrap(), dt, rd, inverse, quantize)
            } else {
                // recorded with the call's own element and row counts
                rope_spec(&x, dt, rd, inverse, quantize).map(own_bounds)
            };
            check_call(&ROPE, &spec.unwrap(), c);
        }
        for c in prefill_calls(PACK.name) {
            let mode = match (tint(c, "BITS"), tint(c, "G"), tbool(c, "E4S")) {
                (8, 32, false) => Pack::Window,
                (4, 16, true) => Pack::Compressed,
                (4, 32, false) => Pack::Index,
                other => panic!("pack format {other:?}"),
            };
            check_call(
                &PACK,
                &pack_spec(&in_shape(c, "x"), dt_of(c, "x"), mode).unwrap(),
                c,
            );
        }
        for c in prefill_calls(UNPACK.name) {
            let meta = in_ints(c, "meta");
            check_call(&UNPACK, &unpack_spec(meta[0], meta[1]).unwrap(), c);
        }
        for c in prefill_calls(STOCK_NAX.name) {
            let q = in_shape(c, "q");
            let p = in_ints(c, "params");
            let s = AttnShape {
                rows: q[0],
                heads: q[1],
                dim: q[2],
                window_rows: in_shape(c, "kv")[0],
                pooled_rows: in_shape(c, "pooled")[0],
                window_slots: 128,
                pooled_slots: in_shape(c, "topk")[1],
            };
            assert!(takes_nax(&s), "{s:?}");
            let spec = stock_nax_spec(&s, p[0], 128, p[2], scale()).unwrap();
            check_call(&STOCK_NAX, &spec, c);
        }
        for c in prefill_calls(FUSED.name) {
            let q = in_shape(c, "q");
            let meta = in_ints(c, "meta");
            let s = AttnShape {
                rows: q[1],
                heads: q[2],
                dim: q[3],
                window_rows: meta[3],
                pooled_rows: meta[4],
                window_slots: meta[1],
                pooled_slots: meta[2],
            };
            check_call(&FUSED, &fused_spec(&s, scale()).unwrap(), c);
        }
        for c in prefill_calls(MERGE.name) {
            let p = in_shape(c, "partial");
            let (h, nb) = (p[2], p[3]);
            // the slot count is not in the merge call: take the one its blocks and chunk imply
            let chunk = tint(c, "CHUNK");
            let s = AttnShape {
                rows: p[1],
                heads: h,
                dim: p[4] - 2,
                window_rows: 0,
                pooled_rows: 0,
                window_slots: nb * chunk,
                pooled_slots: 0,
            };
            assert_eq!(fused_blocks(&s), (chunk, nb));
            check_call(&MERGE, &merge_spec(&s, Dtype::BF16).unwrap(), c);
            assert_eq!(out_shape(c, 0), [1, p[1], h, p[4] - 2]);
        }
    }

    /// The act-quant of the index query is `kernels::engram::Fp8Act`, whose bytes [`super::super::round`] gives on the
    /// other projections' inputs: its source is the prefill census's
    /// `v41_fp8_activation`, and every recorded call has the launch Fp8Act makes (T = x's dtype, one thread per
    /// element, threadgroups of 256, y like x).
    #[test]
    fn fp8_activation_is_the_census_kernel() {
        let def = KernelDef {
            name: "v41_fp8_activation",
            inputs: &["x"],
            outputs: &["y"],
            source: kernel_file!("omlx/prefill/v41_fp8_activation.metal"),
            header: None,
        };
        check_def(census::prefill(), &def);
        assert_eq!(
            def.source.1,
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../kernels/omlx/v41_fp8_activation.metal"
            )),
            "Fp8Act's source differs from the prefill census's"
        );
        for c in prefill_calls(def.name) {
            let x = in_shape(c, "x");
            let dt = dt_of(c, "x");
            let spec = Spec {
                template: vec![("T", TArg::Dtype(dt))],
                grid: [u(numel(&x).unwrap()), 1, 1],
                threadgroup: [256, 1, 1],
                inputs: vec![In::Array(x.clone(), dt)],
                outputs: vec![(x, dt)],
            };
            check_call(&def, &spec, c);
        }
    }
    #[test]
    fn attn_specs_reject_other_shapes() {
        assert!(rope_spec(&[1, 8, 100], Dtype::BF16, 64, false, false).is_err());
        assert!(pack_spec(&[1, 8, 48], Dtype::BF16, Pack::Window).is_err());
        let s = AttnShape {
            rows: 8,
            heads: 32,
            dim: 512,
            window_rows: 8,
            pooled_rows: 4,
            window_slots: 128,
            pooled_slots: 4,
        };
        assert!(!takes_nax(&s));
        assert!(nax_spec(&s, 0, 128, 2, scale()).is_err());
        let big = AttnShape {
            window_slots: 1500,
            pooled_slots: 600,
            ..s
        };
        assert!(fused_spec(&big, scale()).is_err());
        let long = AttnShape {
            rows: 16,
            pooled_rows: 16 * 512 + 1,
            ..s
        };
        assert!(!takes_nax(&long));
        assert!(takes_nax(&AttnShape {
            pooled_rows: 16 * 512,
            ..long
        }));
        // heads per rank not a multiple of 32 (16 at TP = 4): stock leaves the tensor-unit path
        assert!(!takes_nax(&AttnShape {
            heads: 16,
            pooled_rows: 16 * 512,
            ..long
        }));
        // window-only (K == 0) is accepted by NAX; mismatched pooled_rows / pooled_slots or empty window are rejected
        let win_only = AttnShape {
            rows: 16,
            window_rows: 16,
            pooled_rows: 0,
            pooled_slots: 0,
            ..s
        };
        assert!(takes_nax(&win_only));
        assert!(nax_spec(&win_only, 0, 128, 1, scale()).is_ok());
        assert!(!takes_nax(&AttnShape {
            pooled_slots: 4,
            ..win_only
        }));
        assert!(
            nax_spec(
                &AttnShape {
                    pooled_slots: 4,
                    ..win_only
                },
                0,
                128,
                1,
                scale()
            )
            .is_err()
        );
        assert!(!takes_nax(&AttnShape {
            pooled_rows: 4,
            ..win_only
        }));
        assert!(
            nax_spec(
                &AttnShape {
                    pooled_rows: 4,
                    ..win_only
                },
                0,
                128,
                1,
                scale()
            )
            .is_err()
        );
        assert!(!takes_nax(&AttnShape {
            window_rows: 0,
            ..win_only
        }));
        assert!(
            nax_spec(
                &AttnShape {
                    window_rows: 0,
                    ..win_only
                },
                0,
                128,
                1,
                scale()
            )
            .is_err()
        );
    }

    fn bf16_round(v: f32) -> f32 {
        let b = v.to_bits();
        f32::from_bits(((b + 0x7fff + ((b >> 16) & 1)) >> 16) << 16)
    }

    /// The fp8 activation round trip of 32 values (activation.py `_SCALE` + `_ROUND`), f32.
    fn act_quant(group: &[f32]) -> Vec<f32> {
        let amax = group.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-4);
        let sb = (amax * (1.0f32 / 448.0)).to_bits();
        let se = ((sb >> 23) & 0xff) as i32 - 127 + i32::from(sb & 0x7f_ffff != 0);
        let scale = f32::from_bits(((se + 127) as u32) << 23);
        group
            .iter()
            .map(|&v| {
                let scaled = (v / scale).clamp(-448.0, 448.0);
                let a = scaled.abs();
                let step_e = (((a.to_bits() >> 23) & 0xff) as i32 - 127 - 3).max(-9);
                let step = f32::from_bits(((step_e + 127) as u32) << 23);
                let sign = if scaled > 0.0 {
                    1.0
                } else if scaled < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                sign * ((a / step).round_ties_even() * step).min(448.0) * scale
            })
            .collect()
    }

    /// RoPE in every mode the prefill path uses (rows-major, heads-major inverse + act_quant, 3-d rows) equals its
    /// arithmetic bit for bit. cos/sin are in {0, ±1/2, ±1} so the products are exact and the result does not depend
    /// on whether the compiler fuses `a·c − b·s`.
    #[test]
    fn rope_matches_its_arithmetic() {
        let _g = gpu_lock();
        let k = AttnKernels::new().unwrap();
        let mut r = Rng::new(21);
        let (l, h, d, rd) = (6usize, 3usize, 512usize, 64usize);
        let pick = |r: &mut Rng| [0.0f32, 0.5, -0.5, 1.0, -1.0][(r.next_u64() % 5) as usize];
        let cs: Vec<f32> = (0..l * rd / 2).map(|_| pick(&mut r)).collect();
        let sn: Vec<f32> = (0..l * rd / 2).map(|_| pick(&mut r)).collect();
        let (li, hi, di) = (l as i32, h as i32, d as i32);
        let cos = Array::from_slice(&cs, &[li, rd as i32 / 2]);
        let sin = Array::from_slice(&sn, &[li, rd as i32 / 2]);
        // rows-major x [1, L, H, D] (token-major layout), values as bf16
        let xv: Vec<f32> = r.f32s(l * h * d, 3.0).into_iter().map(bf16_round).collect();
        // reference on token-major [L][H][D] values
        let reference = |x: &[f32], inverse: bool, quant: bool| -> Vec<f32> {
            let mut y = x.to_vec();
            for li in 0..l {
                for hi in 0..h {
                    let row = &mut y[(li * h + hi) * d..(li * h + hi + 1) * d];
                    for j in 0..rd / 2 {
                        let p = li * (rd / 2) + j;
                        let (c, s) = (cs[p], if inverse { -sn[p] } else { sn[p] });
                        let (a, b) = (row[d - rd + 2 * j], row[d - rd + 2 * j + 1]);
                        row[d - rd + 2 * j] = bf16_round(a * c - b * s);
                        row[d - rd + 2 * j + 1] = bf16_round(a * s + b * c);
                    }
                    if quant {
                        let q: Vec<f32> = row.chunks(32).flat_map(act_quant).collect();
                        row.copy_from_slice(&q);
                    }
                }
            }
            y.into_iter().map(bf16_round).collect()
        };
        let to_bits =
            |v: &[f32]| -> Vec<u16> { v.iter().map(|f| (f.to_bits() >> 16) as u16).collect() };
        let x = bf16(&xv, &[1, li, hi, di]);
        for (inverse, quant) in [(false, false), (true, true)] {
            let y = k.rope(&x, &cos, &sin, inverse, quant).unwrap();
            assert_eq!(y.shape(), [1, li, hi, di]);
            assert_eq!(
                bits(&y),
                to_bits(&reference(&xv, inverse, quant)),
                "rows-major inverse {inverse} quant {quant}"
            );
            assert_eq!(
                bits(&k.rope(&x, &cos, &sin, inverse, quant).unwrap()),
                bits(&y)
            );
        }
        // heads-major input [1, H, L, D] → [1, L, H, D]
        let xh = ops::contiguous(&ops::transpose(&x, &[0, 2, 1, 3]).unwrap()).unwrap();
        let stock = Stock::new().unwrap();
        let y = stock.activation(&k, &(xh, true), &cos, &sin).unwrap();
        assert_eq!(y.shape(), [1, li, hi, di]);
        assert_eq!(
            bits(&y),
            to_bits(&reference(&xv, true, true)),
            "heads-major"
        );
        // 3-d rows [1, L, D] (the kv / index key path): H = 1
        let x3 = bf16(&xv[..l * d], &[1, li, di]);
        let y = k.rope(&x3, &cos, &sin, false, false).unwrap();
        let mut want = vec![];
        for li in 0..l {
            let mut row = xv[li * d..(li + 1) * d].to_vec();
            for j in 0..rd / 2 {
                let p = li * (rd / 2) + j;
                let (a, b) = (row[d - rd + 2 * j], row[d - rd + 2 * j + 1]);
                row[d - rd + 2 * j] = bf16_round(a * cs[p] - b * sn[p]);
                row[d - rd + 2 * j + 1] = bf16_round(a * sn[p] + b * cs[p]);
            }
            want.extend(row);
        }
        assert_eq!(bits(&y), to_bits(&want), "3-d rows");
    }

    /// [`rope_spec`]'s template stands for every chunk length: the bytes are those of the kernel built with the call's own
    /// element and row counts, as stock builds it. Every shape a prefill rotates (q and the attention's output, both ways
    /// and with and without the act-quant; the window rows; the index query and keys), at lengths up to the longest chunk.
    #[test]
    fn rope_does_not_depend_on_its_bounds() {
        let _g = gpu_lock();
        let k = ROPE.build().unwrap();
        let mut r = Rng::new(29);
        let served = [(false, false)];
        let all = [(false, false), (true, true), (true, false), (false, true)];
        for (heads, d, modes, counts) in [
            (32, 512, &all[..], [1, 15, 611]),
            (1, 512, &served, [7, 1_837, 4_224]),
            (32, 128, &served, [5, 1_023, 4_095]),
            (1, 128, &served, [3, 2_049, 4_096]),
        ] {
            for l in counts {
                let shape = match heads {
                    1 => vec![1, l, d],
                    _ => vec![1, l, heads, d],
                };
                let x = bf16(&r.f32s((l * heads * d) as usize, 4.0), &shape);
                let angles = r.f32s((l * 32) as usize, 3.2);
                let table = |f: fn(f32) -> f32| {
                    let v: Vec<f32> = angles.iter().map(|&a| f(a)).collect();
                    Array::from_slice(&v, &[l, 32])
                };
                let (cos, sin) = (table(f32::cos), table(f32::sin));
                for &(inverse, quantize) in modes {
                    let spec = rope_spec(&shape, Dtype::BF16, 64, inverse, quantize).unwrap();
                    let run = |spec: &Spec| {
                        let [y] = spec.call_n(&k, &[&x, &cos, &sin]).unwrap();
                        raw(&y)
                    };
                    let own = own_bounds(spec.clone());
                    assert_ne!(own.template, spec.template);
                    assert!(
                        run(&spec) == run(&own),
                        "{l} rows of {heads} x {d}, inverse {inverse}, quantize {quantize}"
                    );
                }
            }
        }
    }

    /// E4M3 rounding of `kernel.py` (`round8` of the pack kernel).
    fn round8(a: f32) -> f32 {
        let b = a.abs().min(448.0);
        let e = (((b.to_bits() >> 23) & 255) as i32 - 127 - 3).max(-9);
        let step = f32::from_bits(((e + 127) as u32) << 23);
        let s = if a > 0.0 {
            1.0
        } else if a < 0.0 {
            -1.0
        } else {
            0.0
        };
        s * ((b / step).round_ties_even() * step).min(448.0)
    }

    /// The e4m3 byte of an E4M3-rounded value (`code8`).
    fn code8(q: f32) -> u8 {
        let b = q.to_bits();
        let s = ((b >> 31) << 7) as u8;
        let e = (b >> 23) & 255;
        if e <= 120 {
            s | ((q.abs() * 512.0).round_ties_even() as u8)
        } else {
            s | (((e - 120) << 3) | ((b >> 20) & 7)) as u8
        }
    }

    /// `_pack_activation`'s arithmetic for one row (quantization.py:118).
    fn pack_row(v: &[f32], mode: Pack) -> Vec<u8> {
        let (bits, g, e4s) = mode.format();
        let (g, d) = (g as usize, v.len());
        let limit = if bits == 8 { 448.0f32 } else { 6.0 };
        let floor = f32::from_bits(mode.min_bits() as u32);
        let mut values = vec![0u8; d * bits as usize / 8];
        let mut scales = vec![];
        for (gi, grp) in v.chunks(g).enumerate() {
            let amax = grp.iter().fold(0f32, |m, x| m.max(x.abs())).max(floor);
            let scale = if e4s {
                let s = round8(amax / limit);
                scales.push(code8(s));
                s
            } else {
                let pb = (amax * (1.0f32 / limit)).to_bits();
                let e = ((pb >> 23) & 255) as i32 - 127 + i32::from(pb & 0x7f_ffff != 0);
                scales.push((e + 127) as u8);
                f32::from_bits(((e + 127) as u32) << 23)
            };
            for (j, &x) in grp.iter().enumerate() {
                let i = gi * g + j;
                let scaled = (x / scale).clamp(-limit, limit);
                if bits == 8 {
                    values[i] = code8(round8(scaled));
                } else {
                    let a = scaled.abs();
                    let mut c = u8::from(a > 0.25)
                        + u8::from(a >= 0.75)
                        + u8::from(a > 1.25)
                        + u8::from(a >= 1.75)
                        + u8::from(a > 2.5)
                        + u8::from(a >= 3.5)
                        + u8::from(a > 5.0);
                    c |= u8::from(scaled < 0.0) << 3;
                    values[i / 2] |= if i % 2 == 0 { c } else { c << 4 };
                }
            }
        }
        values.extend(scales);
        values
    }

    /// `unpack_activation`'s arithmetic for one packed row (quantization.py:173), f32.
    fn unpack_row(p: &[u8], d: usize, mode: Pack) -> Vec<f32> {
        let (bits, g, e4s) = mode.format();
        let g = g as usize;
        let nbytes = d * bits as usize / 8;
        (0..d)
            .map(|i| {
                let v = if bits == 8 {
                    fp8(p[i])
                } else {
                    let c = (p[i / 2] >> ((i % 2) * 4)) & 15;
                    let lv = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
                    if c & 8 != 0 { -lv } else { lv }
                };
                let sb = p[nbytes + i / g];
                let s = if e4s {
                    fp8(sb)
                } else {
                    f32::from_bits(u32::from(sb) << 23)
                };
                v * s
            })
            .collect()
    }

    /// An e4m3 byte's value (`rounded_fp8`).
    fn fp8(code: u8) -> f32 {
        let a = u32::from(code & 127);
        let (e, m) = (a >> 3, a & 7);
        let v = if e == 0 {
            m as f32 * 2f32.powi(-9)
        } else {
            f32::from_bits(((e + 120) << 23) | (m << 20))
        };
        if code & 128 != 0 { -v } else { v }
    }

    /// Packing in the three prefill formats equals `_pack_activation`'s arithmetic byte for byte (values over
    /// many binades, an all-zero row, a row at the fp8 clamp), and unpacking the result equals the round trip
    /// `unpack_activation(pack_activation(x))`; two runs are byte-identical.
    #[test]
    fn pack_matches_its_arithmetic() {
        let _g = gpu_lock();
        let k = AttnKernels::new().unwrap();
        let mut r = Rng::new(31);
        for (mode, d) in [
            (Pack::Window, 512usize),
            (Pack::Compressed, 512),
            (Pack::Index, 128),
        ] {
            let rows = 9usize;
            let mut v = vec![];
            for row in 0..rows - 2 {
                let scale = 10f32.powf(-6.0 + 9.0 * row as f32 / (rows - 3) as f32);
                v.extend(r.f32s(d, scale));
            }
            v.extend(vec![0.0f32; d]);
            v.extend((0..d).map(|i| 500.0 - i as f32));
            let v: Vec<f32> = v.into_iter().map(bf16_round).collect();
            let x = bf16(&v, &[1, rows as i32, d as i32]);
            let y = k.pack(&x, mode).unwrap();
            let w = mode.width(d as i32) as usize;
            assert_eq!(y.shape(), [1, rows as i32, w as i32]);
            let got = y.to_vec::<u8>().unwrap();
            let want: Vec<u8> = v.chunks(d).flat_map(|row| pack_row(row, mode)).collect();
            for (i, (g, w)) in got.chunks(w).zip(want.chunks(w)).enumerate() {
                assert_eq!(g, w, "{mode:?} row {i}");
            }
            assert_eq!(k.pack(&x, mode).unwrap().to_vec::<u8>().unwrap(), got);
            // round trip: every decoded value is within the format's step of the input
            for (row, p) in v.chunks(d).zip(got.chunks(w)) {
                let back = unpack_row(p, d, mode);
                let amax = row.iter().fold(0f32, |m, x| m.max(x.abs()));
                for (&a, &b) in row.iter().zip(&back) {
                    assert!((a - b).abs() <= amax.max(1e-3) * 0.6, "{mode:?}: {a} → {b}");
                }
            }
        }
    }

    /// Decoded window rows ldexp(fp8, e − 127) and pooled rows fp4 · e4m3, as bf16 bits.
    fn unpack_ref(window: &[u8], pooled: &[u8]) -> (Vec<u16>, Vec<u16>) {
        let bf = |f: f32| (bf16_round(f).to_bits() >> 16) as u16;
        let local = window
            .chunks(528)
            .flat_map(|r| unpack_row(r, 512, Pack::Window).into_iter().map(bf))
            .collect();
        let pooled = pooled
            .chunks(288)
            .flat_map(|r| unpack_row(r, 512, Pack::Compressed).into_iter().map(bf))
            .collect();
        (local, pooled)
    }

    /// The bf16 rows [`AttnKernels::unpack_kv_rows`] gives the tensor-unit kernel hold the packed values exactly, as
    /// the f32 the other attention kernels decode: every fp4 code times every e4m3 scale, and every fp8 code at every
    /// window exponent the packer writes (from its amax floor up to the last with a finite 448 · 2^e). So which kernel
    /// attends to a row never changes the row.
    #[test]
    fn unpacked_kv_values_are_exact_in_bf16() {
        let _g = gpu_lock();
        let k = AttnKernels::new().unwrap();
        // a group of 16 values holds each fp4 code once, a row 32 of the 256 scales
        let codes: Vec<u8> = (0..8).map(|i| (2 * i + 1) << 4 | (2 * i)).collect();
        let mut pooled = vec![];
        for scales in (0..=255u8).collect::<Vec<_>>().chunks(32) {
            pooled.extend(codes.repeat(32));
            pooled.extend(scales);
        }
        // 8 groups of 32 values hold each fp8 code once, a row two exponents
        let floor = pack_row(&[0.0; 32], Pack::Window)[32];
        let exponents: Vec<u8> = (floor..=246).collect();
        assert_eq!((floor, exponents.len() % 2), (105, 0));
        let mut window = vec![];
        for pair in exponents.chunks(2) {
            window.extend((0..=255u8).chain(0..=255));
            window.extend([[pair[0]; 8], [pair[1]; 8]].concat());
        }
        let rows = |raw: &[u8], width: usize| {
            Array::from_slice(raw, &[1, (raw.len() / width) as i32, width as i32])
        };
        let (local, unpacked) = k
            .unpack_kv_rows(&rows(&window, 528), &rows(&pooled, 288))
            .unwrap();
        for (what, got, packed, width, mode) in [
            ("window", &local, &window, 528, Pack::Window),
            ("pooled", &unpacked, &pooled, 288, Pack::Compressed),
        ] {
            let want: Vec<u32> = packed
                .chunks(width)
                .flat_map(|r| unpack_row(r, 512, mode))
                .map(f32::to_bits)
                .collect();
            let got: Vec<u32> = bits(got).iter().map(|&b| u32::from(b) << 16).collect();
            assert_eq!(got, want, "{what}");
        }
    }

    /// `deepseek_v41_unpack_kv_rows` of packed rows equals the decode arithmetic.
    #[test]
    fn unpack_matches_its_arithmetic() {
        let _g = gpu_lock();
        let k = AttnKernels::new().unwrap();
        let mut r = Rng::new(41);
        let x = bf16(&r.f32s(37 * 512, 5.0), &[1, 37, 512]);
        let p = bf16(&r.f32s(11 * 512, 0.1), &[1, 11, 512]);
        let (w, pp) = (
            k.pack(&x, Pack::Window).unwrap(),
            k.pack(&p, Pack::Compressed).unwrap(),
        );
        let (local, pooled) = k.unpack_kv_rows(&w, &pp).unwrap();
        assert_eq!(local.shape(), [1, 1, 37, 512]);
        assert_eq!(pooled.shape(), [1, 11, 512]);
        let (wl, wp) = unpack_ref(&w.to_vec::<u8>().unwrap(), &pp.to_vec::<u8>().unwrap());
        assert_eq!(bits(&local), wl);
        assert_eq!(bits(&pooled), wp);
    }

    /// The tensor-unit kernel (MetalPerformancePrimitives header) compiles and runs through `MetalKernel`, gives
    /// finite output, and two runs are byte-identical.
    #[test]
    fn nax_attention_runs() {
        let _g = gpu_lock();
        let k = AttnKernels::new().unwrap();
        let mut r = Rng::new(51);
        let (l, h, s_rows, p_rows, kk) = (32i32, 32i32, 32i32, 16i32, 8i32);
        let q = bf16(&r.f32s((l * h * 512) as usize, 1.0), &[1, l, h, 512]);
        let window = k
            .pack(
                &bf16(&r.f32s((s_rows * 512) as usize, 1.0), &[1, s_rows, 512]),
                Pack::Window,
            )
            .unwrap();
        let pooled = k
            .pack(
                &bf16(&r.f32s((p_rows * 512) as usize, 1.0), &[1, p_rows, 512]),
                Pack::Compressed,
            )
            .unwrap();
        // query i at position i (start 0, ratio 2) sees pooled rows < (i + 1) / 2: select the first kk, sorted
        let ci: Vec<i32> = (0..l)
            .flat_map(|i| (0..kk).map(move |j| if j < (i + 1) / 2 { j } else { -1 }))
            .collect();
        let ci = Array::from_slice(&ci, &[1, l, kk]);
        let sink = Array::from_slice(&r.f32s(h as usize, 1.0), &[h]);
        let wi = ops::zeros(&[1, l, 0], Dtype::I32).unwrap();
        let table = |v: f32| Array::from_slice(&vec![v; 32 * l as usize], &[l, 32]);
        let (cos, sin) = (table(1.0), table(0.0));
        assert!(on_tensor_unit(&q, &window, &pooled, &ci, 128).unwrap());
        let run = || {
            k.attention(
                &q,
                &cos,
                &sin,
                &window,
                &pooled,
                &mut None,
                &wi,
                &ci,
                &sink,
                scale(),
                0,
                2,
                128,
            )
            .unwrap()
        };
        let out = run();
        assert_eq!(out.shape(), [1, l, h, 512]);
        let f = ops::astype(&out, Dtype::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!(f.iter().all(|v| v.is_finite()));
        assert!(f.iter().any(|v| *v != 0.0));
        assert_eq!(raw(&run()), raw(&out));
    }

    /// Window-only tensor-unit attention (no compressed rows or slots, ratio 0: Leo's departure from stock), at
    /// start 0 and past it with a wrapped window: takes the tensor-unit path, is finite and deterministic, and is
    /// within 8e-3 rel L2 and 1.2e-2 max |Δ| of `_fused_attention` (measured 2.5e-3 and 3.9e-3: fp16 against
    /// bf16 softmax weights).
    #[test]
    fn nax_attention_window_only() {
        use super::super::oracle::rel_l2;
        let _g = gpu_lock();
        let k = AttnKernels::new().unwrap();
        let stock = Stock::new().unwrap();
        let mut r = Rng::new(61);
        let h = 32i32;
        let window_size = 128i32;
        for (label, start, l, old_len) in [("start0", 0i32, 32i32, 0i32), ("wrapped", 200, 32, 128)]
        {
            let s_rows = old_len + l;
            let q = bf16(&r.f32s((l * h * 512) as usize, 1.0), &[1, l, h, 512]);
            let window = k
                .pack(
                    &bf16(&r.f32s((s_rows * 512) as usize, 1.0), &[1, s_rows, 512]),
                    Pack::Window,
                )
                .unwrap();
            let pooled = ops::zeros(&[1, 0, POOLED_WIDTH], Dtype::U8).unwrap();
            let wn = if start == 0 {
                l.min(window_size)
            } else {
                window_size
            };
            let lo = (start - old_len).max(0);
            let mut wi_vec = Vec::with_capacity((l * wn) as usize);
            for i in 0..l {
                let p = start + i;
                let first = if start == 0 {
                    (p - window_size + 1).max(0)
                } else {
                    p - window_size + 1
                };
                for j in 0..wn {
                    let local = first + j;
                    wi_vec.push(if local >= lo && local <= p {
                        local - (start - old_len)
                    } else {
                        -1
                    });
                }
            }
            let wi = Array::from_slice(&wi_vec, &[1, l, wn]);
            let ci = ops::zeros(&[1, l, 0], Dtype::I32).unwrap();
            let sink = Array::from_slice(&r.f32s(h as usize, 1.0), &[h]);

            let run = || {
                stock
                    .attention(
                        &k,
                        &q,
                        &window,
                        &pooled,
                        &wi,
                        &ci,
                        &sink,
                        scale(),
                        start,
                        0,
                        window_size,
                    )
                    .unwrap()
            };
            let (out, hm) = run();
            assert!(hm, "{label}: expected tensor-unit path");
            assert_eq!(out.shape(), [1, h, l, 512]);
            let f = ops::astype(&out, Dtype::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert!(f.iter().all(|v| v.is_finite()), "{label}: non-finite");
            assert!(f.iter().any(|v| *v != 0.0), "{label}: all zero");
            assert_eq!(raw(&run().0), raw(&out), "{label}: deterministic");

            let ref_out = k
                .fused_attention(&q, &window, &pooled, &wi, &ci, &sink, scale())
                .unwrap();
            let out_t = ops::contiguous(&ops::transpose(&out, &[0, 2, 1, 3]).unwrap()).unwrap();
            let (rel, max_abs) = rel_l2(label, &out_t, &ref_out);
            println!("nax_attention_window_only ({label}): rel_l2={rel:.3e} max_abs={max_abs:.3e}");
            assert!(
                rel < 8e-3 && max_abs < 1.2e-2,
                "{label}: rel_l2={rel:.3e} max_abs={max_abs:.3e}"
            );
        }
    }

    /// Against oMLX (the prefill attention oracle bundle), on every fully recorded layer and chunk: the attention on the
    /// recorded q, window rows, compressed rows and ids is byte-equal to the recorded output on every path stock
    /// took (tensor-unit, `fused_mma_attention` in both variants, `_fused_attention`), and unpacking the window rows
    /// equals the decode arithmetic. The window-only chunks of at least 16 rows (layer 0) take the tensor-unit path
    /// where stock took `_fused_attention`: there the output is within 8e-3 rel L2 and 5e-2 max |Δ| of the
    /// recorded one (measured 2.5e-3 and 1.6e-2), and `fused_attention` still gives it byte for byte.
    #[test]
    fn attention_matches_omlx_bundle() {
        use super::super::oracle::{diff, entries, label, load, rel_l2, weight};
        let _g = gpu_lock_for(5_000_000_000);
        let (k, stock) = (AttnKernels::new().unwrap(), Stock::new().unwrap());
        let (mut exact, mut nax, mut nax_win, mut mma, mut gathered) = (0, 0, 0, 0, 0);
        let (mut max_win_rel_l2, mut max_win_abs) = (0.0f64, 0.0f64);
        for e in entries().iter().filter(|e| e["kind"] == "full") {
            let at = label(e);
            let layer = e["layer"].as_u64().unwrap();
            let ratio = e["compress_ratio"].as_i64().unwrap() as i32;
            let start = e["start"].as_i64().unwrap() as i32;
            let t = load(e);
            let get = |n: &str| t.get(n).unwrap_or_else(|| panic!("{at}: no {n}"));
            let q = get("attn.local.q");
            let window = get("attn.local.kv");
            let wi = get("attn.local.window_idx");
            let ci = get("attn.local.ci");
            // the compressed rows the attention read: `shared["kv"]` after the layer (empty when ratio 0)
            let empty = ops::zeros(&[1, 0, POOLED_WIDTH], Dtype::U8).unwrap();
            let pooled = if ratio == 0 {
                &empty
            } else {
                get("attn.out.shared.kv")
            };
            let sink = weight(&format!("layers.{layer}.attn.attn_sink"));
            let (out, hm) = stock
                .attention(
                    &k,
                    q,
                    window,
                    pooled,
                    wi,
                    ci,
                    &sink,
                    scale(),
                    start,
                    ratio,
                    128,
                )
                .unwrap();
            let want = get("attn.local.out");
            let window_only_nax = ratio == 0 && q.shape()[1] >= NAX_MIN_ROWS;
            if window_only_nax {
                assert!(hm, "{at}: window-only layer should take NAX");
                assert_eq!(e["heads_major"].as_bool(), Some(false), "{at}: oMLX fused");
                let out_t = ops::contiguous(&ops::transpose(&out, &[0, 2, 1, 3]).unwrap()).unwrap();
                let (rel, max_abs) = rel_l2(&at, &out_t, want);
                max_win_rel_l2 = max_win_rel_l2.max(rel);
                max_win_abs = max_win_abs.max(max_abs);
                assert!(
                    rel < 8e-3 && max_abs < 5e-2,
                    "{at}: window-only NAX vs oMLX fused: rel_l2={rel:.3e} max_abs={max_abs:.3e}"
                );
                let fused = k
                    .fused_attention(q, window, pooled, wi, ci, &sink, scale())
                    .unwrap();
                let d = diff(&format!("{at}: fused_attention"), &fused, want);
                assert_eq!(d.differ, 0, "{at}: fused_attention {d:?}");
                nax_win += 1;
            } else {
                assert_eq!(
                    Some(hm),
                    e["heads_major"].as_bool(),
                    "{at}: tensor-unit path choice"
                );
                let d = diff(&format!("{at}: out"), &out, want);
                assert_eq!(d.differ, 0, "{at}: out {d:?}");
                exact += 1;
            }
            nax += usize::from(hm);
            let qs = q.shape();
            let s = AttnShape {
                rows: qs[1],
                heads: qs[2],
                dim: qs[3],
                window_rows: rows_of(window),
                pooled_rows: rows_of(pooled),
                window_slots: *wi.shape().last().unwrap(),
                pooled_slots: *ci.shape().last().unwrap(),
            };
            if !hm && takes_mma(&s, q.dtype()) {
                mma += 1;
                gathered += usize::from(super::super::mma::gathered(&s));
            }
            // unpacking the window rows the attention read
            if hm {
                let (local, _) = k.unpack_kv_rows(window, pooled).unwrap();
                let (wl, _) = unpack_ref(&window.to_vec::<u8>().unwrap(), &[]);
                assert_eq!(bits(&local), wl, "{at}: unpack");
            }
        }
        println!(
            "attention vs oMLX: {exact} byte-equal, {nax_win} window-only NAX (max rel_l2={max_win_rel_l2:.3e}, \
             max_abs={max_win_abs:.3e}; {nax} tensor-unit total, {mma} fused_mma_attention of which {gathered} \
             gathered)"
        );
        assert!(
            nax > nax_win
                && nax_win > 0
                && exact > (nax - nax_win) + mma
                && gathered > 0
                && mma > gathered
        );
    }
}
