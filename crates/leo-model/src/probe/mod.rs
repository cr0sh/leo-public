//! Measurement helpers for `leo-rank probe`: timers, cache copies, and the probe blocks. Never called by serving.

pub mod alone;
pub mod arms;
pub mod batch;
pub mod controls;
pub mod controls_batch;
pub mod cycle;
pub mod cycle_batch;
pub mod draft;
pub mod lagged;
pub mod moe;
pub mod moe_subsets;
pub mod prefill;
pub mod prefill_moe;
pub mod prefill_ops;
pub mod products;
pub mod retention;
pub mod routed;
pub mod spec_policy;
pub mod stages;
pub mod step_batch;
pub mod touch;
pub mod verify;
pub mod verify_batch;
pub mod verify_kernels;

use std::time::Instant;

use anyhow::{Result, bail};
use leo_mlx::{Array, Dtype, eval, ops};

use crate::Cache;
use crate::cache::{Grown, LayerCache, from_host_bytes, host_bytes};

/// A deterministic xorshift64 generator, so both ranks build the same finite inputs.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// A value in `[-scale, scale]`.
    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
        (u * 2.0 - 1.0) * scale
    }

    pub(crate) fn f32_array(&mut self, shape: &[i32], scale: f32) -> Array {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let v: Vec<f32> = (0..n).map(|_| self.f32(scale)).collect();
        Array::from_slice(&v, shape)
    }

    pub(crate) fn bf16_array(&mut self, shape: &[i32], scale: f32) -> Result<Array> {
        ops::astype(&self.f32_array(shape, scale), Dtype::BF16)
    }
}

/// The calling thread's CPU time in ms.
pub fn thread_cpu_ms() -> f64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `t` is a valid timespec for the call to fill.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    assert_eq!(rc, 0, "clock_gettime(CLOCK_THREAD_CPUTIME_ID) failed");
    t.tv_sec as f64 * 1e3 + t.tv_nsec as f64 * 1e-6
}

/// Wall and thread-CPU time since [`Timer::start`], in ms.
pub struct Timer {
    wall: Instant,
    cpu: f64,
}

impl Timer {
    pub fn start() -> Self {
        Timer {
            wall: Instant::now(),
            cpu: thread_cpu_ms(),
        }
    }

    pub fn wall_ms(&self) -> f64 {
        self.wall.elapsed().as_secs_f64() * 1e3
    }

    pub fn cpu_ms(&self) -> f64 {
        thread_cpu_ms() - self.cpu
    }
}

/// A copy of `cache` in distinct memory: every slot is read back and uploaded again, so no array shares a buffer
/// with the original (a plain clone shares them). Evaluates the cache.
pub fn deep_copy(cache: &Cache) -> Result<Cache> {
    let copy = |a: &Array| -> Result<Array> {
        eval(&[a])?;
        let (shape, dt) = (a.shape(), a.dtype());
        if shape.contains(&0) {
            return Ok(a.clone());
        }
        from_host_bytes(&host_bytes(a)?, &shape, dt)
    };
    let mut layers = Vec::with_capacity(cache.layers.len());
    for l in &cache.layers {
        let (kv, index_k) = (copy(l.kv.view())?, copy(l.index_k.view())?);
        if kv.shape().len() != 3 || index_k.shape().len() != 3 {
            bail!("cache slot of rank other than 3");
        }
        layers.push(LayerCache {
            ratio: l.ratio,
            offset: l.offset,
            window: copy(&l.window)?,
            kv: Grown::new(kv),
            index_k: Grown::new(index_k),
            pend_kv: copy(&l.pend_kv)?,
            pend_gate: copy(&l.pend_gate)?,
            history: copy(&l.history)?,
        });
    }
    Ok(Cache { layers })
}

#[cfg(test)]
mod tests {
    use leo_tp::Identity;

    use super::*;
    use crate::dspark::verify::tests::{Case, assert_cache_eq, model};

    #[test]
    fn deep_copy_does_not_alias() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let case = Case::open("300-random");
        let base = case.prefill(&m.cfg);
        let cache_bytes = base.bytes() as usize;
        assert!(cache_bytes > 0);

        let before_active = leo_mlx::memory::active();
        let c1 = deep_copy(&base).unwrap();
        let after_c1 = leo_mlx::memory::active();
        let c2 = deep_copy(&base).unwrap();
        let after_c2 = leo_mlx::memory::active();

        // Each deep_copy allocates distinct buffers (at least 80% of logical cache bytes).
        assert!(
            after_c1.saturating_sub(before_active) >= cache_bytes * 4 / 5,
            "c1 did not allocate distinct buffers: before={before_active}, after={after_c1}, bytes={cache_bytes}"
        );
        assert!(
            after_c2.saturating_sub(after_c1) >= cache_bytes * 4 / 5,
            "c2 did not allocate distinct buffers: before={after_c1}, after={after_c2}, bytes={cache_bytes}"
        );

        assert_cache_eq("c1 vs base", &c1, &base);
        assert_cache_eq("c2 vs base", &c2, &base);

        // Mutate c1 via one decode step; c2 and base must remain untouched.
        let mut one = c1;
        m.decode(5, &mut one, &Identity::new(1, 2)).unwrap();

        assert_eq!(
            crate::decode::position(&one).unwrap(),
            crate::decode::position(&base).unwrap() + 1
        );
        assert_eq!(
            crate::decode::position(&c2).unwrap(),
            crate::decode::position(&base).unwrap()
        );
        assert_cache_eq("c2 unchanged after mutating c1", &c2, &base);
    }
}
