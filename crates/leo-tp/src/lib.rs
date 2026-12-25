//! Tensor-parallel collectives: `Tp` (two Macs: JACCL + the TpAllSum transport) and `Identity` (one Mac), the
//! fused window kernels, and the Engram CPU ops.

pub mod engram;
mod identity;
mod tp;
mod window;

pub use identity::Identity;
#[doc(hidden)]
pub use tp::sum_in_dispatches;
pub use tp::{Tp, TpConfig, dense_min, ibv_devices, split};
pub use window::{UnitWindow, WindowCtx, WindowRole, tpc, window_kernel};

use anyhow::Result;
use leo_mlx::Array;

pub trait Collective: Send {
    fn rank(&self) -> usize;
    fn size(&self) -> usize;
    fn sum_partial(&self, x: &Array) -> Result<Array>;
    fn all_sum(&self, x: &Array) -> Result<Array>;
    fn all_gather(&self, x: &Array) -> Result<Array>;
    fn window(&self) -> WindowCtx;
    fn check(&self) -> Result<()>;
    /// Whether `all_sum` and `all_gather` carry a real peer's data (true by default; false for `Identity`, whose
    /// sums are this rank's own partial and whose gathers hold zeros for the other ranks). Work split across the
    /// ranks (each computing a part, then gathering them) is only correct when this is true.
    fn exchanges(&self) -> bool {
        true
    }
}

/// TpAllSum's LL kernel outside the transport (`all_sum_unit`, the kernel's host-only test): x's `msgs` rows
/// summed with the peer messages found in the window's receive ring. `w.slots` slots of `w.stride` lines each ring.
pub fn all_sum_unit(x: &Array, w: &UnitWindow, msgs: u32) -> Result<Array> {
    unit(x, w, w, 1, msgs)
}

/// TpAllSum on two links outside the transport: x's `msgs` rows split as [`split`] splits them, link 0's rows as LL
/// messages in `w0` from `w0.seq`, link 1's as dense messages in `w1` from `w1.seq` (each summed with the peer row in
/// its receive slot once that slot's arrival word holds its seq). Below [`dense_min`] rows all go LL in `w0`, as with
/// one link. Both windows have `w0`'s ring geometry.
pub fn all_sum_unit_striped(
    x: &Array,
    w0: &UnitWindow,
    w1: &UnitWindow,
    msgs: u32,
) -> Result<Array> {
    anyhow::ensure!(
        (w1.send_off, w1.recv_off, w1.stride, w1.slots, w1.maxpolls)
            == (w0.send_off, w0.recv_off, w0.stride, w0.slots, w0.maxpolls),
        "all_sum_unit_striped: the windows' geometry differs"
    );
    unit(x, w0, w1, 2, msgs)
}

fn unit(x: &Array, w: &UnitWindow, w1: &UnitWindow, links: u32, msgs: u32) -> Result<Array> {
    tp::load_metallib()?;
    Ok(Array::from_ffi(leo_mlx_sys::tp::tp_all_sum_unit(
        x.as_ffi(),
        w.window.as_ffi(),
        w1.window.as_ffi(),
        w.seq,
        w1.seq,
        i64::try_from(w.send_off)?,
        i64::try_from(w.recv_off)?,
        w.maxpolls,
        msgs,
        w.slots,
        w.stride * tpc::LINE as u32,
        links,
    )?))
}
