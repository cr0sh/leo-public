//! Array ops. Every op returns Result: MLX throws on bad shapes.
//!
//! Ops run on the thread's default GPU stream. MLX gives each thread its own (tested in `streams_are_per_thread`): an
//! unevaluated array evaluates only on the thread that built it (elsewhere `eval` and `to_vec` return Err "There is
//! no Stream(gpu, n) in current thread"); evaluated arrays can be read and used from any thread. Leo runs all MLX work
//! on one thread per rank (docs/design.md, section 2), except the vision encoder's worker.

use anyhow::Result;
use leo_mlx_sys::shim;

use crate::{Array, Dtype};

pub use crate::ops_ext::*;
pub use leo_mlx_sys::ops_ext::{
    set_buffer_limits, timeline_phase, timeline_set_packets, timeline_set_recording,
};
pub use leo_mlx_sys::tp::{timeline_enabled, timeline_now_ns};

/// Makes the operation that computes `a` start on the GPU only when all the GPU work submitted before it has ended:
/// that of earlier evaluations, and in its own whatever MLX encodes ahead of it. What does not read `a` may still
/// overlap that work. An operation that encodes no dispatch (a reshape, slice or broadcast) is not ordered, nor is what
/// reads it. Changes the operation in place, for every clone of `a` and of its other outputs, and no value; the host
/// does not wait. An error unless the operation is still to run, on the GPU stream.
pub fn after_gpu_work(a: &Array) -> Result<()> {
    Ok(leo_mlx_sys::ops_ext::after_gpu_work(a.as_ffi())?)
}

/// Probe-only identity: ends the current GPU encoder without committing its command buffer.
pub fn encoder_split(a: &Array) -> Result<Array> {
    Ok(Array::from_ffi(leo_mlx_sys::ops_ext::encoder_split(
        a.as_ffi(),
    )?))
}

pub fn reshape(a: &Array, shape: &[i32]) -> Result<Array> {
    Ok(Array::from_ffi(shim::reshape(a.as_ffi(), shape)?))
}

pub fn slice(a: &Array, start: &[i32], stop: &[i32], strides: &[i32]) -> Result<Array> {
    Ok(Array::from_ffi(shim::slice(
        a.as_ffi(),
        start,
        stop,
        strides,
    )?))
}

pub fn slice_update(
    src: &Array,
    update: &Array,
    start: &[i32],
    stop: &[i32],
    strides: &[i32],
) -> Result<Array> {
    Ok(Array::from_ffi(shim::slice_update(
        src.as_ffi(),
        update.as_ffi(),
        start,
        stop,
        strides,
    )?))
}

pub fn concatenate(arrays: &[&Array], axis: i32) -> Result<Array> {
    Ok(Array::from_ffi(shim::concatenate(
        &crate::list(arrays),
        axis,
    )?))
}

pub fn astype(a: &Array, dt: Dtype) -> Result<Array> {
    Ok(Array::from_ffi(shim::astype(a.as_ffi(), dt.to_ffi())?))
}

pub fn take(a: &Array, indices: &Array, axis: i32) -> Result<Array> {
    Ok(Array::from_ffi(shim::take(
        a.as_ffi(),
        indices.as_ffi(),
        axis,
    )?))
}

pub fn add(a: &Array, b: &Array) -> Result<Array> {
    Ok(Array::from_ffi(shim::add(a.as_ffi(), b.as_ffi())?))
}

pub fn multiply(a: &Array, b: &Array) -> Result<Array> {
    Ok(Array::from_ffi(shim::multiply(a.as_ffi(), b.as_ffi())?))
}

pub fn argmax(a: &Array, axis: i32, keepdims: bool) -> Result<Array> {
    Ok(Array::from_ffi(shim::argmax(a.as_ffi(), axis, keepdims)?))
}

pub fn logsumexp(a: &Array, axis: i32, keepdims: bool) -> Result<Array> {
    Ok(Array::from_ffi(shim::logsumexp(
        a.as_ffi(),
        axis,
        keepdims,
    )?))
}

pub fn zeros(shape: &[i32], dt: Dtype) -> Result<Array> {
    Ok(Array::from_ffi(shim::zeros(shape, dt.to_ffi())?))
}
