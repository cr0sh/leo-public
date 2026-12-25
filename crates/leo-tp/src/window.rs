//! Fused producer/consumer kernels: WindowKernel (cpp/tp/window_kernel.h), a model kernel that also
//! produces or consumes a TpAllSum message itself.
//!
//! A window kernel's `MetalKernel` carries a complete source (`kernels/fused/*.metal`: MLX's generated
//! kernel text with the fusion edits and the window parameters at buffer(k) .. buffer(k + 3)); it is compiled the way
//! MLX compiles a metal_kernel, behind MLX's JIT prefix (`jit_prefix_sha`).

use std::sync::OnceLock;

use anyhow::{Result, anyhow, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel};
use leo_mlx_sys::{shim, tp as ffi};
use sha2::{Digest, Sha256};

/// Window layout and wire format constants (cpp/tp/tpc_shared.h).
pub mod tpc {
    /// Page size: the control pages, ring slot rounding.
    pub const PAGE: usize = 16384;
    /// A wire line {d0, seq, d1, seq}: 8 B of data.
    pub const LINE: usize = 16;
    /// TpAllSum's threads per threadgroup (16 B lines per 4 KiB frame).
    pub const TG: usize = 256;
    /// Messages one dispatch carries at most (a verify block's rows, `dspark::verify::MAX_ROWS`).
    pub const MAX_MSGS: u32 = 32;
    /// Byte offset of the rings: after the two control pages.
    pub const OFF_RINGS: usize = 2 * PAGE;
    // Control words (u32 index from the window base).
    pub const I_POSTED: usize = 0;
    pub const I_POISON: usize = 16;
    pub const I_POISON_WHY: usize = 17;
    pub const I_STATS: usize = 32;
    pub const I_FKCNT: usize = 48;
    pub const I_ABORT: usize = 4096;
    /// Arrival words (host, page 1 of link 1's window): the seq of the message last received in each receive slot.
    pub const I_ARR: usize = 4096 + 64;
    /// TpAllSum's doorbell word of frame `f` of message `seq` (`frames` frames per message).
    pub fn i_tgdb(seq: u32, frames: u32, f: u32) -> usize {
        (64 + 16 * ((seq - 1) % MAX_MSGS * frames + f)) as usize
    }
    pub const WHY_TIMEOUT: u32 = 1;
    pub const WHY_SKEW: u32 = 3;
    /// POISON_WHY = why | link << WHY_LINK_SHIFT.
    pub const WHY_LINK_SHIFT: u32 = 8;
    // Stats words (from I_STATS).
    pub const ST_TIMEOUTS: usize = 0;
    pub const ST_TIMEOUT_FIRST: usize = 1;
    pub const ST_POLLS_MAX: usize = 2;
    pub const ST_ABORTED: usize = 3;
    pub const ST_SKEW: usize = 4;
}

/// A window outside the transport (unit mode): an array of u32 words holding the control pages and two rings
/// (as the transport's layout: message seq uses slot (seq - 1) % slots of each), with the dispatch's first seq, the
/// poll bound and the ring geometry given.
pub struct UnitWindow {
    /// The window (u32), bound as written by the kernel.
    pub window: Array,
    /// The dispatch's first seq (message m is seq + m).
    pub seq: u32,
    /// Byte offset of the send ring.
    pub send_off: u64,
    /// Byte offset of the receive ring.
    pub recv_off: u64,
    /// Poll bound of every spin.
    pub maxpolls: u32,
    /// 16 B lines between ring slots.
    pub stride: u32,
    /// Slots of each ring.
    pub slots: u32,
}

/// Where a window kernel's message goes: the transport's window (seqs at encode time, as TpAllSum's) or a unit window.
pub enum WindowCtx {
    Transport,
    Unit(UnitWindow),
}

/// A window kernel's side of the message.
///
/// A consumer takes the seq of its producer: with the transport the producer's seq exists only once it is encoded,
/// so the consumer names the producer's first output (`producer`); with a unit window both use its seq.
pub enum WindowRole<'a> {
    /// Stores this rank's partial; the last of `count_per_tg` calls per threadgroup rings the doorbell. `messages`:
    /// standard messages (consecutive seqs) of the dispatch.
    Producer { count_per_tg: u32, messages: u32 },
    /// Spins on the receive slot of its producer's seq. The consumer depends on `producer` in the graph even when
    /// it is not one of its inputs, so evaluating the consumer always encodes the producer first.
    Consumer { producer: &'a Array, messages: u32 },
}

/// Builds the window kernel as an MLX graph node (lazy, like any op). Every input is made row-contiguous, as the
/// reference runtime did. The source must be complete: no template arguments, no header, no init value.
pub fn window_kernel(
    k: &MetalKernel,
    c: &KernelCall<'_>,
    w: &WindowCtx,
    role: WindowRole<'_>,
) -> Result<Vec<Array>> {
    ensure!(
        c.template.is_empty() && c.init_value.is_none() && k.header().is_empty(),
        "{}: a window kernel's source is complete (no template, header or init value)",
        k.name()
    );
    ensure!(
        c.inputs.len() == k.inputs().len()
            && c.out_shapes.len() == k.outputs().len()
            && c.out_dtypes.len() == k.outputs().len(),
        "{}: inputs or outputs do not match the kernel",
        k.name()
    );
    jit_prefix_sha()?;
    let mut a = shim::kernel_args_new();
    for x in c.inputs {
        shim::add_input(a.pin_mut(), x.as_ffi());
    }
    for (s, dt) in c.out_shapes.iter().zip(c.out_dtypes) {
        shim::add_output(a.pin_mut(), s, ffi_dtype(*dt));
    }
    let [gx, gy, gz] = c.grid.map(i32::try_from);
    let [tx, ty, tz] = c.threadgroup.map(i32::try_from);
    shim::set_launch(a.pin_mut(), gx?, gy?, gz?, tx?, ty?, tz?);
    let (role, producer, count_per_tg, messages) = match role {
        WindowRole::Producer {
            count_per_tg,
            messages,
        } => (ffi::ROLE_PRODUCE, None, count_per_tg, messages),
        WindowRole::Consumer { producer, messages } => {
            (ffi::ROLE_CONSUME, Some(producer), 1, messages)
        }
    };
    // the consumer depends on its producer in the graph (tp.cc: mx.depends), whether or not it is an input
    let mut p = shim::list_new();
    if let Some(x) = producer {
        shim::list_push(p.pin_mut(), x.as_ffi());
    }
    let out = match w {
        WindowCtx::Unit(u) => {
            ensure!(
                messages >= 1 && messages <= u.slots,
                "{}: {messages} messages on a unit window of {} slots",
                k.name(),
                u.slots
            );
            // bind the slot of the dispatch's first seq (tpc_send_off / tpc_recv_off in unit form)
            let slot = u64::from((u.seq.wrapping_sub(1)) % u.slots)
                * u64::from(u.stride)
                * tpc::LINE as u64;
            ffi::tp_window_kernel_unit(
                k.name(),
                k.source(),
                &a,
                role,
                &p,
                u.window.as_ffi(),
                u.seq,
                u.send_off + slot,
                u.recv_off + slot,
                u.maxpolls,
                count_per_tg,
                messages,
                u.stride,
                u.slots,
            )?
        }
        WindowCtx::Transport => ffi::tp_window_kernel_context(
            k.name(),
            k.source(),
            &a,
            role,
            &p,
            count_per_tg,
            messages,
        )?,
    };
    let out = (0..shim::list_len(&out))
        .map(|i| Ok(Array::from_ffi(shim::list_get(&out, i)?)))
        .collect::<Result<Vec<_>>>()?;
    leo_mlx::pipelines::note(k, c, &out)?;
    Ok(out)
}

fn ffi_dtype(d: Dtype) -> shim::Dt {
    match d {
        Dtype::Bool => shim::Dt::Bool,
        Dtype::U8 => shim::Dt::U8,
        Dtype::U16 => shim::Dt::U16,
        Dtype::U32 => shim::Dt::U32,
        Dtype::I32 => shim::Dt::I32,
        Dtype::I64 => shim::Dt::I64,
        Dtype::F16 => shim::Dt::F16,
        Dtype::BF16 => shim::Dt::BF16,
        Dtype::F32 => shim::Dt::F32,
    }
}

/// The source MLX's CustomKernel compiles in front of every metal_kernel (`mlx::core::metal::utils()`, from the
/// statically linked MLX): handed once to the window kernels, after checking its sha256 against the pin
/// (`leo_mlx_sys::JIT_PREFIX_SHA256`, the wheel's prefix the fused kernels were recorded with). Returns the sha256
/// (hex), which is logged.
pub(crate) fn jit_prefix_sha() -> Result<String> {
    static SHA: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    SHA.get_or_init(|| {
        let prefix = shim::jit_prefix();
        let sha = hex::encode(Sha256::digest(prefix.as_bytes()));
        if sha != leo_mlx_sys::JIT_PREFIX_SHA256 {
            return Err(format!(
                "sha256 {sha}, not the pinned {}",
                leo_mlx_sys::JIT_PREFIX_SHA256
            ));
        }
        ffi::tp_set_jit_prefix(&prefix);
        tracing::info!(jit_prefix_sha256 = %sha, "window kernels: JIT prefix");
        Ok(sha)
    })
    .clone()
    .map_err(|e| anyhow!("JIT prefix: {e}"))
}
