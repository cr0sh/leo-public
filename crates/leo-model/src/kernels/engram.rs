//! Decode Engram kernels: oMLX's fp8 activation round trip (`activation.py:112-128`,
//! `quantize_fp8_activation`), the input quantization of every MXFP8 projection whose `quantize_input` is set
//! (Engram's wkv here, the indexer's wq_b in `kernels::index`).
// Until the decode driver calls the Engram stage, only the tests use this kernel.
#![cfg_attr(not(test), allow(dead_code))]

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg};

/// `v41_fp8_activation`: each group of 32 consecutive values (one SIMD group) is scaled by its E8M0 power of two,
/// rounded to the E4M3 grid and scaled back, in the input's dtype.
pub(crate) struct Fp8Act(MetalKernel);

impl Fp8Act {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self(MetalKernel::new(
            "v41_fp8_activation",
            &["x"],
            &["y"],
            include_str!("../../../../kernels/omlx/v41_fp8_activation.metal"),
            "",
            true,
            false,
        )?))
    }

    /// y = x round-tripped through fp8, same shape and dtype (f32, f16 or bf16; the last axis a multiple of 32).
    pub(crate) fn call(&self, x: &Array) -> Result<Array> {
        let shape = x.shape();
        let dt = x.dtype();
        ensure!(
            matches!(dt, Dtype::F32 | Dtype::F16 | Dtype::BF16),
            "fp8 activation of {dt:?}"
        );
        ensure!(
            shape.last().is_some_and(|&k| k > 0 && k % 32 == 0),
            "fp8 activation of shape {shape:?}: the last axis is not a multiple of 32"
        );
        let n = shape.iter().try_fold(1u32, |n, &d| n.checked_mul(d as u32));
        let n = n.filter(|&n| i32::try_from(n).is_ok());
        let Some(n) = n else {
            anyhow::bail!("fp8 activation of shape {shape:?}: too many elements")
        };
        let mut y = self.0.call(&KernelCall {
            inputs: &[x],
            template: &[("T", TArg::Dtype(dt))],
            grid: [n, 1, 1],
            threadgroup: [256, 1, 1],
            out_shapes: &[&shape],
            out_dtypes: &[dt],
            init_value: None,
        })?;
        Ok(y.pop().expect("one output"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use leo_mlx::{ops, test::gpu_lock};

    /// The kernel's arithmetic in Rust f32 (activation.py `_SCALE` + `_ROUND`): E8M0 scale from the bits of
    /// amax / 448, E4M3 grid step from the binade, round half to even, clamp at 448.
    fn oracle(group: &[f32]) -> Vec<f32> {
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

    /// bf16 bits of an f32, round half to even (finite inputs).
    fn bf16_bits(f: f32) -> u16 {
        let b = f.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }

    #[test]
    fn fp8_activation_matches_its_arithmetic() {
        let _g = gpu_lock();
        let act = Fp8Act::new().unwrap();
        // 64 groups of 32 at scales 1e-6 .. 1e4, an all-zero group (the 1e-4 amax floor) and a group near the clamp.
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut v = Vec::new();
        for g in 0..64 {
            let scale = 10f32.powf(-6.0 + 10.0 * g as f32 / 63.0);
            for _ in 0..32 {
                let u = (next() >> 40) as f32 / (1u64 << 24) as f32;
                v.push((u * 2.0 - 1.0) * scale);
            }
        }
        v.extend([0.0f32; 32]);
        v.extend((0..32).map(|i| 452.0 - 8.0 * i as f32)); // amax just above 448: scale 2
        let n = v.len() as i32;
        // the kernel reads bf16: round the inputs first, as the caller's bf16 rows are
        let xb: Vec<u16> = v.iter().map(|&f| bf16_bits(f)).collect();
        let xf: Vec<f32> = xb
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();
        let x = ops::view(&Array::from_slice(&xb, &[1, n]), Dtype::BF16).unwrap();
        let y = act.call(&x).unwrap();
        assert_eq!(y.shape(), [1, n]);
        assert_eq!(y.dtype(), Dtype::BF16);
        let got = ops::view(&y, Dtype::U16).unwrap().to_vec::<u16>().unwrap();
        let want: Vec<u16> = xf.chunks(32).flat_map(oracle).map(bf16_bits).collect();
        assert_eq!(got, want);
        // f32 input: the same values, no bf16 rounding of the output
        let yf = act
            .call(&Array::from_slice(&xf, &[2, n / 2]))
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let wf: Vec<f32> = xf.chunks(32).flat_map(oracle).collect();
        assert_eq!(
            yf.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            wf.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
        );
        assert!(act.call(&Array::from_slice(&[0f32; 16], &[16])).is_err());
    }
}
