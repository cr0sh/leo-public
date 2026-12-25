//! No-copy arrays over external memory.
//!
//! MLX wraps the memory with `newBufferWithBytesNoCopy` and, when Metal refuses, silently copies it instead
//! (as leo-mlx-sys's cpp/tp/transport.h notes); `from_external` turns that copy into an Err.
//!
//! Measured with MLX 0.32.5 on the M5 Ultra (macOS 26): Metal wraps any readable pointer without a copy, at
//! any alignment (offsets 4, 64, 4096 from a 16 KiB page) and any length (100 bytes, 16 KiB + 4): heap,
//! stack, statics, read-only anonymous and file mappings, and ranges spanning regions of different
//! protections all came back with `data_ptr() == p`, and the GPU saw later writes to the memory. So there is
//! no alignment requirement to check. Only a region above Metal's maximum buffer length (193,273,528,320
//! bytes on a 256 GB Mac) is refused; MLX's copy fallback then throws on the allocation, which is an Err too.

use std::sync::Arc;

use anyhow::{Result, ensure};
use leo_mlx_sys::ops_ext::{self as ffi, ExternalOwner};

use crate::{Array, Dtype};

impl Array {
    /// Wraps external memory without copying; Err if MLX would copy.
    ///
    /// `owner` is dropped exactly once: when MLX releases the buffer (the last array using it is gone and the
    /// GPU work reading it has completed, possibly on a Metal completion thread), or before this returns Err.
    /// MLX never writes the memory: a wrapped buffer is not donatable to an op's output.
    ///
    /// # Safety
    /// `p` must point to `product(shape) * dt.size()` readable bytes that stay valid and unchanged while
    /// `owner` is alive.
    pub unsafe fn from_external(
        p: *const u8,
        shape: &[i32],
        dt: Dtype,
        owner: Arc<dyn Send + Sync>,
    ) -> Result<Self> {
        ensure!(!p.is_null(), "from_external: null pointer");
        let n = shape.iter().try_fold(dt.size(), |n, &d| {
            usize::try_from(d).ok().and_then(|d| n.checked_mul(d))
        });
        let Some(n) = n else {
            anyhow::bail!("from_external: shape {shape:?} has a negative dimension or overflows");
        };
        ensure!(n > 0, "from_external: shape {shape:?} is empty");
        let owner = Box::new(ExternalOwner(owner));
        // SAFETY: the caller guarantees the memory; the shim drops the owner exactly once, also on Err.
        let raw = unsafe { ffi::array_from_external(p, shape, dt.to_ffi(), owner)? };
        Ok(Array::from_ffi(raw))
    }

    /// The address of the first element, after evaluating the array (for checking no-copy wraps).
    pub fn data_ptr(&self) -> Result<*const u8> {
        crate::eval(&[self])?;
        Ok(ffi::array_data_ptr(self.as_ffi())? as *const u8)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use super::*;
    use crate::ops;
    use crate::test::gpu_lock;

    /// Counts its drops.
    struct Owner(Arc<AtomicUsize>);
    impl Drop for Owner {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// An owner held by the test too, and its drop counter.
    fn owner() -> (Arc<Owner>, Arc<AtomicUsize>) {
        let drops = Arc::new(AtomicUsize::new(0));
        (Arc::new(Owner(drops.clone())), drops)
    }

    /// MLX may release the buffer on a Metal completion thread shortly after the last array is gone: waits
    /// (bounded) until only the test's reference is left.
    fn wait_released(o: &Arc<Owner>) {
        let t = Instant::now();
        while Arc::strong_count(o) > 1 {
            assert!(
                t.elapsed() < Duration::from_secs(10),
                "owner never released"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// The owner was released exactly once: the test's reference is the last, and dropping it drops the owner.
    fn assert_released_once(o: Arc<Owner>, drops: &AtomicUsize) {
        wait_released(&o);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(o);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn wraps_without_copy() {
        let _g = gpu_lock();
        // A heap buffer, and views of it at byte offsets 4 (with an odd length) and 4096.
        let mut buf = vec![0u32; 3 * 4096];
        let base = buf.as_mut_ptr();
        for (off, n) in [(0usize, 4096usize), (1, 25), (1024, 4096)] {
            for i in 0..n {
                // SAFETY: inside buf.
                unsafe { base.add(off + i).write(i as u32 * 3) };
            }
            // SAFETY: inside buf.
            let p = unsafe { base.add(off) } as *const u8;
            let (o, drops) = owner();
            // SAFETY: buf outlives the array and the owner's release (waited for below).
            let a = unsafe { Array::from_external(p, &[n as i32], Dtype::U32, o.clone()) }.unwrap();
            assert_eq!(Arc::strong_count(&o), 2);
            assert_eq!(a.shape(), [n as i32]);
            assert_eq!(a.data_ptr().unwrap(), p);
            let one = Array::from_slice(&[1u32], &[1]);
            let want: Vec<u32> = (0..n as u32).map(|i| i * 3 + 1).collect();
            assert_eq!(ops::add(&a, &one).unwrap().to_vec::<u32>().unwrap(), want);
            // Still the same memory after evaluating ops on it: the GPU reads a later write.
            assert_eq!(a.data_ptr().unwrap(), p);
            // Breaks the "unchanged" contract on purpose, to show MLX reads this memory and not a copy.
            // SAFETY: inside buf; no GPU work on it is pending.
            unsafe { base.add(off).write(1000) };
            let b = ops::add(&a, &one).unwrap().to_vec::<u32>().unwrap();
            assert_eq!(b[0], 1001);
            // A view (reshape) shares the buffer and keeps the owner alive.
            let r = ops::reshape(&a, &[1, n as i32]).unwrap();
            drop(a);
            assert_eq!(r.data_ptr().unwrap(), p);
            assert_eq!(drops.load(Ordering::SeqCst), 0);
            drop(r);
            assert_released_once(o, &drops);
        }
        // bf16 through the GPU.
        let v: Vec<half::bf16> = [1.5f32, -2.0, 0.25, 8.0].map(half::bf16::from_f32).to_vec();
        let (o, drops) = owner();
        // SAFETY: v outlives the array and the owner's release.
        let a = unsafe {
            Array::from_external(v.as_ptr().cast(), &[2, 2], Dtype::BF16, o.clone()).unwrap()
        };
        assert_eq!(a.data_ptr().unwrap(), v.as_ptr().cast());
        let s = ops::add(&a, &a).unwrap().to_vec::<half::bf16>().unwrap();
        assert_eq!(s, [3.0f32, -4.0, 0.5, 16.0].map(half::bf16::from_f32));
        drop(a);
        assert_released_once(o, &drops);
    }

    #[test]
    fn errors_drop_the_owner_once() {
        let _g = gpu_lock();
        let x = [0u32; 4];
        let p = x.as_ptr().cast::<u8>();
        for (p, shape) in [
            (std::ptr::null(), &[4][..]),
            (p, &[-1, 4][..]),
            (p, &[65536, 65536, 65536, 65536][..]),
            (p, &[0][..]),
        ] {
            let (o, drops) = owner();
            // SAFETY: rejected before MLX sees the pointer.
            let e = unsafe { Array::from_external(p, shape, Dtype::U32, o.clone()) }.unwrap_err();
            assert!(e.to_string().contains("from_external"), "{e}");
            assert_released_once(o, &drops);
        }

        // Above Metal's maximum buffer length the no-copy wrap fails and MLX's copy fallback throws on the
        // allocation: Err, owner dropped once (by the shim, inside MLX's constructor or when it unwinds).
        let len = 1usize << 40;
        // SAFETY: a reservation of untouched address space; MLX never reads it (the allocation fails first).
        let m = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_ANON | libc::MAP_PRIVATE | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        assert_ne!(m, libc::MAP_FAILED);
        let (o, drops) = owner();
        let shape = [(len / 4 / 1024) as i32, 1024];
        // SAFETY: the mapping outlives the call.
        let e =
            unsafe { Array::from_external(m.cast(), &shape, Dtype::U32, o.clone()) }.unwrap_err();
        assert!(e.to_string().contains("maximum allowed buffer size"), "{e}");
        assert_released_once(o, &drops);
        // SAFETY: our mapping.
        assert_eq!(unsafe { libc::munmap(m, len) }, 0);
    }
}
