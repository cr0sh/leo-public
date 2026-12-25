//! An fp32 matrix product on SIMD groups, the arithmetic of the prefill's hyper-connection and short-chunk attention
//! kernels. MLX multiplies f32 arrays on the tensor unit here, in TF32, so its `matmul` is no reference for this one.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel};

pub(super) struct Simd(MetalKernel);

impl Simd {
    pub(super) fn new() -> Result<Self> {
        Ok(Self(MetalKernel::new(
            "leo_probe_simd_matmul",
            &["x", "w", "dims"],
            &["out"],
            include_str!("../../../../../kernels/leo/probe/simd/matmul.metal"),
            "#include <metal_simdgroup_matrix>\n",
            true,
            false,
        )?))
    }

    /// x f32 [1, rows, k] by the transpose of w f32 [n, k]: f32 [rows rounded up to 32, n], the padding rows undefined.
    pub(super) fn call(&self, x: &Array, w: &Array) -> Result<Array> {
        let (xs, ws) = (x.shape(), w.shape());
        ensure!(
            xs.len() == 3
                && xs[0] == 1
                && ws.len() == 2
                && xs[2] == ws[1]
                && ws[0] % 32 == 0
                && ws[1] % 8 == 0,
            "simd matmul of {xs:?} and {ws:?}"
        );
        let (rows, k, n) = (xs[1], xs[2], ws[0]);
        let padded = (rows as u32).next_multiple_of(32) as i32;
        Ok(self
            .0
            .call(&KernelCall {
                inputs: &[x, w, &Array::from_slice(&[rows, k, n], &[3])],
                template: &[],
                grid: [(padded / 16 * (n / 16) * 32) as u32, 1, 1],
                threadgroup: [1024, 1, 1],
                out_shapes: &[&[padded, n]],
                out_dtypes: &[Dtype::F32],
                init_value: None,
            })?
            .remove(0))
    }
}

#[cfg(test)]
mod tests {
    use super::super::Noise;
    use super::*;
    use leo_mlx::ops;

    /// Against the CPU's product in f64, on whole and partial tiles.
    #[test]
    fn simd_matmul_multiplies() -> Result<()> {
        let _g = leo_mlx::test::gpu_lock();
        let (noise, simd) = (Noise::new()?, Simd::new()?);
        let w = noise.floats(&[96, 256], Dtype::F32, 1.0, 1)?;
        for rows in [64, 45] {
            let x = noise.floats(&[1, rows, 256], Dtype::F32, 1.0, 2)?;
            let got = ops::slice(&simd.call(&x, &w)?, &[0, 0], &[rows, 96], &[1, 1])?;
            let (x, w) = (x.to_vec::<f32>()?, w.to_vec::<f32>()?);
            let want = x.chunks(256).flat_map(|x| {
                w.chunks(256).map(move |w| {
                    let terms = x.iter().zip(w).map(|(&a, &b)| f64::from(a) * f64::from(b));
                    terms.sum::<f64>()
                })
            });
            let got = got.to_vec::<f32>()?;
            assert_eq!(got.len(), rows as usize * 96);
            for (a, b) in got.into_iter().zip(want) {
                assert!((f64::from(a) - b).abs() < 2e-5, "{rows} rows: {a} {b}");
            }
        }
        Ok(())
    }
}
