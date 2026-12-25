//! The prefill router's logits `(x @ weight.T) / temp` (`LG.Gate.__call__`; docs/kernels.md, "Prefill router"). The
//! reference multiplies fp32 copies of the bf16 rows and weight. Where MLX runs that product on its dense tensor-unit
//! kernel ([`dense`]), `leo_router` (`kernels/leo/router/`, outside the census) gives the same bytes from the bf16
//! operands themselves; at every other shape the logits stay MLX's product of the copies.
use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, TArg, ops};

use super::def::{Launch, check_tensor, kernel_file};

/// K values between two barriers of the kernel's loop; K is a multiple of it.
const K_STEP: i32 = 512;
/// Rows and columns of a threadgroup's tile (2 x 4 simdgroups).
const TILE: (i32, i32) = (64, 128);

/// Whether MLX multiplies fp32 `rows` x `k` by the transpose of fp32 `n` x `k` on its dense tensor-unit kernel
/// (`steel_gemm_fused_nax`), which `leo_router` follows: neither on the vector kernel (one row or one output) nor on the
/// kernel that splits a long K and adds the parts in another order (`steel_matmul_axpby`, case 3). At K 5120 that is
/// from 1,707 rows (3 x 1,706 < 5,120 is still split), for the model's 384 experts and the reduced model's 16 alike. A
/// function of the shape only, so both ranks choose the same.
fn dense(rows: i32, n: i32, k: i32) -> bool {
    let (rows, n, k) = (i64::from(rows), i64::from(n), i64::from(k));
    let most = rows.max(n);
    let split = k >= 3 * most || (most <= 1024 && k > 2 * most);
    rows > 1 && n > 1 && k > 0 && k % i64::from(K_STEP) == 0 && !split
}

/// The router's product at every shape, with its kernel built once.
pub(crate) struct RouterProduct {
    kernel: MetalKernel,
    /// gate_temp, f32 [1].
    temp: Array,
}

impl RouterProduct {
    pub(crate) fn new(temp: f32) -> Result<Self> {
        let header = format!(
            "{}\n{}",
            leo_mlx::MLX_NAX_HEADER,
            kernel_file!("leo/router/router.h").1
        );
        Ok(Self {
            kernel: MetalKernel::new(
                "leo_router",
                &["x", "w", "temp", "params"],
                &["y"],
                kernel_file!("leo/router/router.metal").1,
                &header,
                true,
                false,
            )?,
            temp: Array::from_slice(&[temp], &[1]),
        })
    }

    /// The logits f32 [1, L, N] of `x` bf16 [1, L, K] on the weight `w` bf16 [N, K].
    pub(crate) fn logits(&self, x: &Array, w: &Array) -> Result<Array> {
        let (s, ws) = (x.shape(), w.shape());
        ensure!(
            s.len() == 3 && s[0] == 1 && ws.len() == 2,
            "router: rows {s:?}, weight {ws:?}"
        );
        if dense(s[1], ws[0], s[2]) {
            return self.run(x, w);
        }
        let wf = ops::transpose(&ops::astype(w, Dtype::F32)?, &[1, 0])?;
        ops::divide(&ops::matmul(&ops::astype(x, Dtype::F32)?, &wf)?, &self.temp)
    }

    /// Compiles the kernel for `n` experts of `k` values, on full and on ragged tiles of rows, if any row count uses it.
    pub(crate) fn warm(&self, n: i32, k: i32) -> Result<()> {
        if !dense(k, n, k) {
            return Ok(());
        }
        let w = ops::zeros(&[n, k], Dtype::BF16)?;
        for rows in [TILE.0, TILE.0 + 1] {
            let x = ops::zeros(&[1, rows, k], Dtype::BF16)?;
            leo_mlx::eval(&[&self.run(&x, &w)?])?;
        }
        Ok(())
    }

    /// `leo_router` on any number of rows.
    fn run(&self, x: &Array, w: &Array) -> Result<Array> {
        let (m, n, k) = (x.shape()[1], w.shape()[0], x.shape()[2]);
        ensure!(k % K_STEP == 0, "router: K {k}");
        check_tensor("router: rows", x, &[1, m, k], Dtype::BF16)?;
        check_tensor("router: weight", w, &[n, k], Dtype::BF16)?;
        let tiles = |v: i32, by: i32| u32::try_from((v + by - 1) / by);
        let launch = Launch {
            template: vec![
                ("ALIGN_M", TArg::Bool(m % TILE.0 == 0)),
                ("ALIGN_N", TArg::Bool(n % TILE.1 == 0)),
            ],
            grid: [32 * tiles(n, TILE.1)?, 4 * tiles(m, TILE.0)?, 2],
            threadgroup: [32, 4, 2],
            outputs: vec![(vec![1, m, n], Dtype::F32)],
        };
        let params = Array::from_slice(&[m, n, k], &[3]);
        let mut out = launch.call(&self.kernel, &[x, w, &self.temp, &params])?;
        Ok(out.pop().expect("one output"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dspark::verify::tests::assert_bits;
    use half::bf16;

    const K: i32 = 5120;
    const MOST: i32 = 4224;

    #[test]
    fn dense_shapes() {
        for (rows, n, want) in [
            (1, 384, false),
            (2, 384, false),
            (1024, 384, false),
            (1706, 384, false),
            (1707, 384, true),
            (2048, 384, true),
            (4224, 384, true),
            (1706, 16, false),
            (1707, 16, true),
            (4096, 1, false),
        ] {
            assert_eq!(dense(rows, n, K), want, "{rows} x {n}");
        }
        assert!(!dense(4096, 384, K + 32), "K off the step");
    }

    /// The router as the reference builds it from MLX's ops: what the kernel replaces.
    fn logits_ops(x: &Array, w: &Array, temp: f32) -> Array {
        let f = |a: &Array| ops::astype(a, Dtype::F32).unwrap();
        let w = ops::transpose(&f(w), &[1, 0]).unwrap();
        let y = ops::matmul(&f(x), &w).unwrap();
        ops::divide(&y, &Array::from_slice(&[temp], &[])).unwrap()
    }

    /// `n` finite bf16 values of either sign, magnitudes 2^-9 to 2^`top`.
    fn values(seed: u32, n: i32, top: u32) -> Vec<bf16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                let e = 118 + (s >> 16) % (top + 10);
                bf16::from_bits(((s & 0x8000) | (e << 7) | (s & 0x7f)) as u16)
            })
            .collect()
    }

    fn check(what: &str, x: &[bf16], w: &[bf16], temp: f32, rows: &[i32]) {
        let k = RouterProduct::new(temp).unwrap();
        let x = Array::from_slice(x, &[1, MOST, K]);
        for n in [384, 16] {
            let w = Array::from_slice(&w[..(n * K) as usize], &[n, K]);
            for &l in rows {
                let x = ops::slice(&x, &[0, 0, 0], &[1, l, K], &[1, 1, 1]).unwrap();
                let got = k.logits(&x, &w).unwrap();
                assert_bits(
                    &format!("{what}, {l} x {n}"),
                    &got,
                    &logits_ops(&x, &w, temp),
                );
            }
        }
    }

    /// Bytes of the fp32 product and division, around the row count from which the kernel runs, at ragged counts and at
    /// those of full chunks, for 384 experts and the reduced model's 16.
    #[test]
    fn matches_the_fp32_product() {
        let _g = leo_mlx::test::gpu_lock();
        let (x, w) = (values(41, MOST * K, 3), values(43, 384 * K, 0));
        let rows = [1706, 1707, 1708, 2000, 2048, 4095, 4096, MOST];
        check("finite", &x, &w, 1.0, &rows);
    }

    /// The same bytes, NaN's included, with special values in the rows and the weight: NaN, infinities, zeros,
    /// subnormals, the largest values, sums that overflow and sums that cancel to zero.
    #[test]
    fn matches_the_fp32_product_on_special_values() {
        let _g = leo_mlx::test::gpu_lock();
        let (mut x, mut w) = (values(5, MOST * K, 3), values(7, 384 * K, 0));
        let k = K as usize;
        let special = [
            bf16::NAN,
            bf16::from_bits(0xffc1),
            bf16::INFINITY,
            bf16::NEG_INFINITY,
            bf16::ZERO,
            bf16::NEG_ZERO,
            bf16::from_bits(1),
            bf16::from_bits(0x807f),
            bf16::MAX,
            bf16::MIN,
        ];
        // one of them in every other row
        for r in (0..MOST as usize).step_by(2) {
            x[r * k + r * 97 % k] = special[r / 2 % special.len()];
        }
        // whole rows of a subnormal, of the largest value and of a zero
        for (r, v) in [
            (7, bf16::from_bits(0x55)),
            (9, bf16::MAX),
            (11, bf16::NEG_ZERO),
        ] {
            x[r * k..(r + 1) * k].fill(v);
        }
        // neighbours that cancel in expert 5, whose weights come in equal pairs
        for i in (0..k).step_by(2) {
            w[5 * k + i + 1] = w[5 * k + i];
            x[13 * k + i + 1] = -x[13 * k + i];
        }
        // experts 9 to 14, one special value each; 15 of subnormals only
        for (e, v) in (9..15).zip(special) {
            w[e * k + e * 331] = v;
        }
        w[15 * k..16 * k].fill(bf16::from_bits(0x33));
        check("special", &x, &w, 0.7, &[1707, 2048, MOST]);
    }
}
