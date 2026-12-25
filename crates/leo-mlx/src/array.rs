//! Array, Dtype and the element types.

use anyhow::{Result, ensure};
use cxx::UniquePtr;
use leo_mlx_sys::shim::{self, Dt, MlxArray};

/// The MLX dtypes Leo uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dtype {
    Bool,
    U8,
    U16,
    U32,
    I32,
    I64,
    F16,
    BF16,
    F32,
}

impl Dtype {
    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Dtype::Bool | Dtype::U8 => 1,
            Dtype::U16 | Dtype::F16 | Dtype::BF16 => 2,
            Dtype::U32 | Dtype::I32 | Dtype::F32 => 4,
            Dtype::I64 => 8,
        }
    }

    pub(crate) fn to_ffi(self) -> Dt {
        match self {
            Dtype::Bool => Dt::Bool,
            Dtype::U8 => Dt::U8,
            Dtype::U16 => Dt::U16,
            Dtype::U32 => Dt::U32,
            Dtype::I32 => Dt::I32,
            Dtype::I64 => Dt::I64,
            Dtype::F16 => Dt::F16,
            Dtype::BF16 => Dt::BF16,
            Dtype::F32 => Dt::F32,
        }
    }

    fn from_ffi(dt: Dt) -> Self {
        match dt {
            Dt::Bool => Dtype::Bool,
            Dt::U8 => Dtype::U8,
            Dt::U16 => Dtype::U16,
            Dt::U32 => Dtype::U32,
            Dt::I32 => Dtype::I32,
            Dt::I64 => Dtype::I64,
            Dt::F16 => Dtype::F16,
            Dt::BF16 => Dtype::BF16,
            Dt::F32 => Dtype::F32,
            _ => unreachable!("unknown Dt {}", dt.repr),
        }
    }
}

mod sealed {
    pub trait Sealed {}
}

/// A Rust element type with its MLX dtype (sealed: bool u8 u16 u32 i32 i64 f16 bf16 f32).
pub trait Element: Copy + 'static + sealed::Sealed {
    const DTYPE: Dtype;
    #[doc(hidden)]
    fn from_ne_bytes(b: &[u8]) -> Self;
}

macro_rules! element {
    ($($t:ty => $d:ident),*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            const DTYPE: Dtype = Dtype::$d;
            fn from_ne_bytes(b: &[u8]) -> Self {
                <$t>::from_ne_bytes(b.try_into().expect("element size"))
            }
        }
    )*};
}
element!(u8 => U8, u16 => U16, u32 => U32, i32 => I32, i64 => I64,
    half::f16 => F16, half::bf16 => BF16, f32 => F32);

impl sealed::Sealed for bool {}
impl Element for bool {
    const DTYPE: Dtype = Dtype::Bool;
    fn from_ne_bytes(b: &[u8]) -> Self {
        b[0] != 0
    }
}

/// An MLX array (a refcounted handle; MLX arrays are immutable).
pub struct Array {
    raw: UniquePtr<MlxArray>, // never null
}

// SAFETY: the MLX array is a refcounted handle (atomic shared_ptr).
unsafe impl Send for Array {}

impl Clone for Array {
    /// Shares the buffer.
    fn clone(&self) -> Self {
        Self::from_ffi(shim::array_clone(&self.raw))
    }
}

impl std::fmt::Debug for Array {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Array")
            .field("shape", &self.shape())
            .field("dtype", &self.dtype())
            .finish()
    }
}

impl Array {
    /// Copies `v` into a new array of `shape`. Panics if a dimension is negative, the shape's product overflows,
    /// or it is not `v.len()`.
    pub fn from_slice<T: Element>(v: &[T], shape: &[i32]) -> Self {
        let n = shape.iter().try_fold(1usize, |n, &d| {
            n.checked_mul(
                usize::try_from(d).unwrap_or_else(|_| panic!("negative dimension in {shape:?}")),
            )
        });
        let n = n.unwrap_or_else(|| panic!("shape {shape:?} overflows usize"));
        assert_eq!(
            n,
            v.len(),
            "shape {shape:?} does not hold {} elements",
            v.len()
        );
        // SAFETY: every Element is plain data without padding (bool is one byte, 0 or 1).
        let bytes = unsafe {
            std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v))
        };
        Self::from_ffi(
            shim::array_from_bytes(bytes, shape, T::DTYPE.to_ffi()).expect("array_from_bytes"),
        )
    }

    pub fn shape(&self) -> Vec<i32> {
        shim::array_shape(&self.raw)
    }

    /// Panics on a dtype outside `Dtype` (Leo creates none).
    pub fn dtype(&self) -> Dtype {
        Dtype::from_ffi(shim::array_dtype(&self.raw).expect("array dtype"))
    }

    /// Evaluates and copies the elements out. Err if `T` is not the array's dtype.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        let dt = self.dtype();
        ensure!(dt == T::DTYPE, "to_vec::<{:?}> on a {dt:?} array", T::DTYPE);
        ensure!(
            !crate::pipelines::collecting() || self.is_available(),
            "a host read of an array that is not computed, while collecting pipelines"
        );
        let bytes = shim::array_to_bytes(&self.raw)?;
        Ok(bytes
            .chunks_exact(dt.size())
            .map(T::from_ne_bytes)
            .collect())
    }

    /// Whether the value is computed: evaluated, and its stream done with it (MLX's `is_available`). An array
    /// scheduled with `async_eval` turns available when its stream finishes it, e.g. after [`crate::synchronize`].
    pub fn is_available(&self) -> bool {
        shim::array_is_available(&self.raw)
    }

    /// The MLX array, for other shims (leo-tp).
    pub fn as_ffi(&self) -> &MlxArray {
        &self.raw
    }

    /// Wraps an array a shim returned. Panics on null.
    pub fn from_ffi(raw: UniquePtr<MlxArray>) -> Self {
        assert!(!raw.is_null(), "null MLX array");
        Self { raw }
    }
}
