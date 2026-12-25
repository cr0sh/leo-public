//! Read-only queries on an MLX array's not-yet-scheduled graph.

use anyhow::Result;
use leo_mlx_sys::shim;

use crate::Array;

/// An array descriptor's identity, valid only while a handle to it is alive.
pub fn id(array: &Array) -> usize {
    shim::graph_id(array.as_ffi())
}

/// The identity of the operation that computes the array, the same for all of its outputs; 0 for a leaf or already
/// scheduled array. Valid only while a handle to one of them is alive.
pub fn operation(array: &Array) -> usize {
    shim::graph_operation(array.as_ffi())
}

/// The primitive name, or an empty string for a leaf or already scheduled array.
pub fn name(array: &Array) -> String {
    shim::graph_name(array.as_ffi())
}

/// Direct dependencies; empty for a leaf or already scheduled array.
pub fn inputs(array: &Array) -> Result<Vec<Array>> {
    let list = shim::graph_inputs(array.as_ffi());
    (0..shim::list_len(&list))
        .map(|i| Ok(Array::from_ffi(shim::list_get(&list, i)?)))
        .collect()
}

/// Evaluate and copy logical elements in row-major order, without casting.
pub fn read_bytes(array: &Array) -> Result<Vec<u8>> {
    Ok(shim::array_to_bytes(array.as_ffi())?)
}

/// Add a graph dependency without copying any of the values or changing their buffer bindings.
pub fn after(values: &[Array], dep: &Array) -> Result<Vec<Array>> {
    let mut list = shim::list_new();
    for a in values {
        shim::list_push(list.pin_mut(), a.as_ffi());
    }
    let list = shim::graph_after(&list, dep.as_ffi())?;
    (0..shim::list_len(&list))
        .map(|i| Ok(Array::from_ffi(shim::list_get(&list, i)?)))
        .collect()
}
