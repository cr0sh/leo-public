//! array_from_bytes validates the shape before touching MLX (no GPU work, so no gpu_lock).

use leo_mlx_sys::shim::{Dt, array_from_bytes};

#[test]
fn overflowing_shape_is_an_error() {
    // 65536^4 = 2^64 wraps to 0 bytes, which an unchecked product would accept for an empty buffer.
    let Err(e) = array_from_bytes(&[], &[65536; 4], Dt::U8) else {
        panic!("accepted an overflowing shape");
    };
    assert!(e.what().contains("overflows"), "{e}");
}

#[test]
fn bad_shapes_are_errors() {
    assert!(array_from_bytes(&[0; 4], &[-1, -4], Dt::U8).is_err());
    assert!(array_from_bytes(&[0; 4], &[3], Dt::U8).is_err());
    assert!(array_from_bytes(&[0; 4], &[2], Dt::F32).is_err());
}
