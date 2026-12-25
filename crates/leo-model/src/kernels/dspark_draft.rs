//! DSpark draft kernels: the kernel calls of oMLX's draft attention, head and Markov head
//! (`omlx:patches/deepseek_v41/dspark.py`) that the verify block does not share:
//! - `v41_rope_activation` (`activation.rope_activation`, rows major, not quantized; forward and inverse): the draft
//!   attention's queries, keys and output, and the ring append's keys;
//! - `v41_bf16_head_fp32_output` (`head.project_logits`) for NQ query rows: this rank's vocabulary rows of the draft
//!   rows, and the Markov head's full projection of the previous draft token.
//!
//! The folded stages' K-row decode kernels (the reference's folded draft stages: `decode_fused.mix_nb`, `hc_post_nb`,
//! `decode_moe.fused_decode_moe_nb(mma=False)`) are the verify block's (`kernels::dspark_verify::{attn, ffn}`); the
//! fp8 act-quant (`kernels::engram::Fp8Act`) and the MXFP8 GEMV dispatch (`kernels::prefill_ffn::Mxfp8Gemv`) are
//! reused as they are.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, TArg};

use super::def::Launch;
use super::index::rope_template;
use crate::kernels::draft_stage::StageKernels;
use crate::kernels::dspark_verify::attn::MixKernels;
use crate::kernels::dspark_verify::ffn::VerifyFfnKernels;
use crate::kernels::ffn::FfnDims;
use crate::kernels::hc::HcDims;

/// The most query rows one `leo_head_rows` call takes.
pub(crate) const HEAD_ROWS_MAX: i32 = 40;

/// The draft's dimensions the kernels read (this rank's share where split).
#[derive(Clone, Copy, Debug)]
pub(crate) struct DraftDims {
    pub dim: usize,
    pub hc: usize,
    pub sinkhorn_iters: usize,
    pub norm_eps: f32,
    pub hc_eps: f32,
    /// Routed experts of a draft stage (`dspark_n_routed_experts`).
    pub n_experts: usize,
    /// Experts per token (`dspark_num_experts_per_tok`).
    pub topk: usize,
    /// This rank's routed and shared expert neurons.
    pub inter: usize,
    pub route_scale: f32,
    pub swiglu_limit: f32,
}

/// The draft's kernels, built once: its own (RoPE, head) and the verify block's K-row mix and MoE kernels for the
/// draft's dimensions.
pub(crate) struct DraftKernels {
    pub d: DraftDims,
    pub mix: MixKernels,
    pub ffn: VerifyFfnKernels,
    /// The fused kernels of a stage.
    pub stage: StageKernels,
    rope: MetalKernel,
    head: MetalKernel,
    head_rows: MetalKernel,
}

impl DraftKernels {
    pub fn new(d: DraftDims) -> Result<Self> {
        let i = |n: usize| i32::try_from(n);
        let hc = HcDims {
            hc: d.hc,
            dim: d.dim,
            sinkhorn_iters: d.sinkhorn_iters,
            norm_eps: d.norm_eps,
            hc_eps: d.hc_eps,
        };
        let ffn = FfnDims {
            hc: i(d.hc)?,
            dim: i(d.dim)?,
            inter: i(d.inter)?,
            n_experts: i(d.n_experts)?,
            topk: i(d.topk)?,
            sinkhorn_iters: i(d.sinkhorn_iters)?,
            norm_eps: d.norm_eps,
            hc_eps: d.hc_eps,
            route_scale: d.route_scale,
            swiglu_limit: d.swiglu_limit,
            gate_temp: 1.0,
        };
        Ok(Self {
            d,
            mix: MixKernels::new(hc)?,
            stage: StageKernels::new(hc, ffn.clone())?,
            ffn: VerifyFfnKernels::new(ffn)?,
            rope: super::index::ROPE.build()?,
            head: crate::head::HEAD.build()?,
            head_rows: crate::head::HEAD_ROWS.build()?,
        })
    }

    /// `rope_activation(x, cos, sin, inverse)` of x [1, L, ..., D] (bf16) with cos / sin [L, RD / 2] f32: RoPE on the
    /// last RD dims of every D-wide row.
    pub fn rope(&self, x: &Array, cos: &Array, sin: &Array, inverse: bool) -> Result<Array> {
        let s = x.shape();
        let c = cos.shape();
        ensure!(
            s.len() >= 3 && c.len() == 2 && c[0] == s[1] && sin.shape() == c,
            "rope: x {s:?}, cos {c:?}"
        );
        let n: i32 = s.iter().product();
        let (d, rd) = (s[s.len() - 1], c[1] * 2);
        ensure!(
            d % 32 == 0 && rd <= d,
            "rope: rows of {d} with {rd} rotary dims"
        );
        let launch = Launch {
            template: rope_template(&s, x.dtype(), rd, inverse, false)?,
            grid: [u32::try_from(n / 8)?, 1, 1],
            threadgroup: [256, 1, 1],
            outputs: vec![(s, x.dtype())],
        };
        Ok(launch.call(&self.rope, &[x, cos, sin])?.remove(0))
    }

    /// `project_logits` of the NQ rows x [.., NQ, K] (any float dtype; projected in f32) on w [N, K] bf16:
    /// f32 [NQ, N]. Each row's logits are the same whatever NQ is.
    pub fn head(&self, x: &Array, w: &Array) -> Result<Array> {
        let ws = w.shape();
        ensure!(
            ws.len() == 2 && w.dtype() == Dtype::BF16 && ws[1] % 4 == 0,
            "head weight {ws:?} {:?}",
            w.dtype()
        );
        let (n, k) = (ws[0], ws[1]);
        let xs = x.shape();
        let total: i32 = xs.iter().product();
        ensure!(
            xs.last() == Some(&k) && (1..=16).contains(&(total / k)),
            "head input {xs:?} for K = {k}"
        );
        let nq = total / k;
        let xf = leo_mlx::ops::astype(x, Dtype::F32)?;
        const LANES: i32 = 16;
        let launch = Launch {
            template: vec![
                ("N", TArg::Int(n)),
                ("K", TArg::Int(k)),
                ("KL", TArg::Int(LANES)),
                ("NQ", TArg::Int(nq)),
            ],
            grid: [u32::try_from((n * LANES + 63) / 64 * 64)?, 1, 1],
            threadgroup: [64, 1, 1],
            outputs: vec![(vec![nq, n], Dtype::F32)],
        };
        Ok(launch.call(&self.head, &[&xf, w])?.remove(0))
    }

    /// [`Self::head`] on `leo_head_rows` (`kernels/leo/draft_head/`): `rw` weight rows per lane group share each
    /// load, for 1 ..= [`HEAD_ROWS_MAX`] query rows; each output has the census kernel's bits whatever NQ and `rw`.
    pub fn head_rows(&self, x: &Array, w: &Array, rw: i32) -> Result<Array> {
        let ws = w.shape();
        ensure!(
            ws.len() == 2 && w.dtype() == Dtype::BF16 && ws[1] % 4 == 0 && ws[0] % rw == 0,
            "head weight {ws:?} {:?} for {rw} rows per group",
            w.dtype()
        );
        let (n, k) = (ws[0], ws[1]);
        let xs = x.shape();
        let total: i32 = xs.iter().product();
        ensure!(
            xs.last() == Some(&k) && (1..=HEAD_ROWS_MAX).contains(&(total / k)),
            "head input {xs:?} for K = {k}"
        );
        let nq = total / k;
        let xf = leo_mlx::ops::astype(x, Dtype::F32)?;
        const LANES: i32 = 16;
        let launch = Launch {
            template: vec![
                ("N", TArg::Int(n)),
                ("K", TArg::Int(k)),
                ("KL", TArg::Int(LANES)),
                ("NQ", TArg::Int(nq)),
                ("RW", TArg::Int(rw)),
            ],
            grid: [u32::try_from((n / rw * LANES + 63) / 64 * 64)?, 1, 1],
            threadgroup: [64, 1, 1],
            outputs: vec![(vec![nq, n], Dtype::F32)],
        };
        Ok(launch.call(&self.head_rows, &[&xf, w])?.remove(0))
    }
}

/// Exactness premises of the batched draft pass: the ops that give a row the same bits when several streams' rows
/// share one call as when each stream has its own. Each comparison prints a `PREMISE` line (`--nocapture`). The ops
/// whose bits depend on the batch (MLX's fp32 SDPA with sinks, the `wo_a` einsum, a merged `quantized_matmul`) run
/// per stream (docs/kernels.md, "Batched draft pass").
#[cfg(test)]
pub(crate) mod tests {
    use std::time::Instant;

    use super::*;
    use crate::kernels::attn::tests::{Mx as RandomMx, Rng, bf16_array, floats};
    use crate::kernels::ffn::Mx;
    use crate::kernels::sampler::sample_rows_params;
    use leo_mlx::{eval, ops};

    /// The draft's dimensions at TP = 2 (the test draft's config).
    pub(crate) const DIM: i32 = 5120;
    const HEAD_DIM: i32 = 512;
    const VOCAB: i32 = 129_280;

    /// How two arrays of equal shape differ.
    pub(crate) struct Cmp {
        pub n: usize,
        pub differing: usize,
        pub max_abs: f64,
        pub max_rel: f64,
    }

    pub(crate) fn compare(got: &Array, want: &Array) -> Cmp {
        assert_eq!(got.shape(), want.shape(), "compared shapes");
        let (g, w) = match got.dtype() {
            Dtype::I32 | Dtype::U32 => {
                let conv = |a: &Array| -> Vec<f32> {
                    ops::astype(a, Dtype::F32).unwrap().to_vec::<f32>().unwrap()
                };
                (conv(got), conv(want))
            }
            _ => (floats(got), floats(want)),
        };
        let mut c = Cmp {
            n: g.len(),
            differing: 0,
            max_abs: 0.0,
            max_rel: 0.0,
        };
        for (&a, &b) in g.iter().zip(&w) {
            if a.to_bits() != b.to_bits() {
                c.differing += 1;
                let d = (f64::from(a) - f64::from(b)).abs();
                c.max_abs = c.max_abs.max(d);
                c.max_rel = c.max_rel.max(d / f64::from(b).abs().max(1e-30));
            }
        }
        c
    }

    /// Prints the comparison as a `PREMISE` line and says whether every element has the same bits.
    pub(crate) fn report(name: &str, got: &Array, want: &Array) -> bool {
        let c = compare(got, want);
        if c.differing == 0 {
            eprintln!("PREMISE {name}: bit-equal ({} values)", c.n);
        } else {
            eprintln!(
                "PREMISE {name}: DIFFERS in {}/{} values, max abs {:.3e}, max rel {:.3e}",
                c.differing, c.n, c.max_abs, c.max_rel
            );
        }
        c.differing == 0
    }

    pub(crate) fn rows(a: &Array, from: i32, to: i32) -> Array {
        let s = a.shape();
        let (mut lo, mut hi) = (vec![0; s.len()], s.clone());
        (lo[0], hi[0]) = (from, to);
        ops::slice(a, &lo, &hi, &vec![1; s.len()]).unwrap()
    }

    pub(crate) fn cat(parts: &[Array]) -> Array {
        let refs: Vec<&Array> = parts.iter().collect();
        ops::concatenate(&refs, 0).unwrap()
    }

    pub(crate) fn rand_bf16(rng: &mut Rng, shape: &[i32], scale: f32) -> Array {
        let n: i32 = shape.iter().product();
        bf16_array(&rng.uniforms(n as usize, scale), shape)
    }

    pub(crate) fn rand_f32(rng: &mut Rng, shape: &[i32], scale: f32) -> Array {
        let n: i32 = shape.iter().product();
        Array::from_slice(&rng.uniforms(n as usize, scale), shape)
    }

    /// A random MXFP8 projection [n, k].
    pub(crate) fn rand_mx(rng: &mut Rng, n: i32, k: i32) -> Mx {
        let m = RandomMx::random(rng, n as usize, k as usize);
        Mx {
            weight: m.w,
            scales: m.sc,
        }
    }

    /// Milliseconds per call of `f` (its outputs evaluated), the best of `reps` after two warm-up calls.
    pub(crate) fn time_ms(reps: usize, mut f: impl FnMut() -> Vec<Array>) -> f64 {
        let run = |f: &mut dyn FnMut() -> Vec<Array>| {
            let out = f();
            eval(&out.iter().collect::<Vec<_>>()).unwrap();
        };
        run(&mut f);
        run(&mut f);
        (0..reps)
            .map(|_| {
                let t = Instant::now();
                run(&mut f);
                t.elapsed().as_secs_f64() * 1e3
            })
            .fold(f64::MAX, f64::min)
    }

    fn draft_kernels() -> DraftKernels {
        DraftKernels::new(DraftDims {
            dim: DIM as usize,
            hc: 4,
            sinkhorn_iters: 20,
            norm_eps: 1e-6,
            hc_eps: 1e-6,
            n_experts: 128,
            topk: 3,
            inter: 1152,
            route_scale: 1.5,
            swiglu_limit: 10.0,
        })
        .unwrap()
    }

    /// `DraftKernels::head` of x [nq, K] with any NQ the kernel takes (the method's own limit is 16).
    fn head_nq(k: &DraftKernels, x: &Array, w: &Array) -> Array {
        let (n, kk) = (w.shape()[0], w.shape()[1]);
        let nq = x.shape()[0];
        let xf = ops::astype(x, Dtype::F32).unwrap();
        const LANES: i32 = 16;
        let launch = Launch {
            template: vec![
                ("N", TArg::Int(n)),
                ("K", TArg::Int(kk)),
                ("KL", TArg::Int(LANES)),
                ("NQ", TArg::Int(nq)),
            ],
            grid: [((n * LANES + 63) / 64 * 64) as u32, 1, 1],
            threadgroup: [64, 1, 1],
            outputs: vec![(vec![nq, n], Dtype::F32)],
        };
        launch.call(&k.head, &[&xf, w]).unwrap().remove(0)
    }

    /// The head kernel gives each row the logits of an NQ = 1 call, for NQ up to 32 (the method checks 16): one pass
    /// over the weight can serve every stream's rows.
    #[test]
    fn head_rows_are_independent_of_nq() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = draft_kernels();
        let mut rng = Rng(0x4ead_0001);
        let w = rand_bf16(&mut rng, &[4096, DIM], 0.05);
        let x = rand_bf16(&mut rng, &[32, DIM], 2.0);
        let single: Vec<Array> = (0..32)
            .map(|i| head_nq(&k, &rows(&x, i, i + 1), &w))
            .collect();
        for nq in [2, 5, 15, 16, 30, 32] {
            let got = head_nq(&k, &rows(&x, 0, nq), &w);
            assert!(
                report(
                    &format!("head NQ={nq} vs NQ=1"),
                    &got,
                    &cat(&single[..nq as usize])
                ),
                "head NQ = {nq}"
            );
        }
        // the method itself, at its limit
        let got = k.head(&rows(&x, 0, 16), &w).unwrap();
        assert!(report("head() NQ=16 vs NQ=1", &got, &cat(&single[..16])));
    }

    /// Both dot widths and all group sizes at one, ragged, census-limit and maximum
    /// query counts. The long test runs every intermediate count too.
    #[test]
    fn head_rows_kernel_matches_head() {
        replay_heads(&[1, 5, 16, HEAD_ROWS_MAX]);
    }

    /// `leo_head_rows` gives every output the census head's NQ = 1 bits, at every rows-per-group count and NQ up
    /// to [`HEAD_ROWS_MAX`], on the head's width (5120) and the Markov head's (256).
    #[test]
    #[ignore = "check-long: original draft and Markov head grids on every row count"]
    fn head_rows_kernel_matches_head_long() {
        replay_heads(&[1, 2, 5, 6, 15, 16, 20, 30, 40]);
    }

    fn replay_heads(queries: &[i32]) {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = draft_kernels();
        let mut rng = Rng(0x4ead_0003);
        let nmax = HEAD_ROWS_MAX;
        for (n, kk) in [(4096, DIM), (VOCAB, 256)] {
            let w = rand_bf16(&mut rng, &[n, kk], 0.05);
            let x = rand_bf16(&mut rng, &[nmax, kk], 2.0);
            let single: Vec<Array> = (0..nmax)
                .map(|i| head_nq(&k, &rows(&x, i, i + 1), &w))
                .collect();
            for rw in [1, 2, 4, 8] {
                for &nq in queries {
                    let got = k.head_rows(&rows(&x, 0, nq), &w, rw).unwrap();
                    assert!(
                        report(
                            &format!("head_rows [{n}, {kk}] RW={rw} NQ={nq} vs head NQ=1"),
                            &got,
                            &cat(&single[..nq as usize])
                        ),
                        "head_rows [{n}, {kk}] RW = {rw}, NQ = {nq}"
                    );
                }
            }
        }
    }

    /// One-Mac timing of the head on this rank's half of the vocabulary ([64640, 5120] bf16): the census kernel in
    /// calls of at most 16 rows against `leo_head_rows` at several rows per group and call sizes. `HEAD` lines.
    #[test]
    #[ignore = "check-long: one-Mac timing of the draft head kernels"]
    fn head_rows_timing() {
        let _gpu = leo_mlx::test::gpu_lock_for(4_000_000_000);
        let k = draft_kernels();
        let mut rng = Rng(0x4ead_0004);
        let w = rand_bf16(&mut rng, &[VOCAB / 2, DIM], 0.05);
        let x = rand_bf16(&mut rng, &[40, DIM], 2.0);
        eval(&[&w, &x]).unwrap();
        let calls = |n: i32, per: i32, f: &dyn Fn(&Array) -> Array| -> Vec<Array> {
            (0..n)
                .step_by(per as usize)
                .map(|a| f(&rows(&x, a, (a + per).min(n))))
                .collect()
        };
        let up = |a: i32, b: i32| (a + b - 1) / b;
        for n in [5i32, 10, 15, 30, 40] {
            let census = time_ms(7, || {
                let per = up(n, up(n, 16));
                calls(n, per, &|r| k.head(r, &w).unwrap())
            });
            let mut line = format!("HEAD rows={n}: census {census:.3} ms");
            for rw in [1, 2, 4] {
                for per in [n, up(n, 2), up(n, 3)] {
                    if per < 4 && per != n {
                        continue;
                    }
                    let ms = time_ms(7, || calls(n, per, &|r| k.head_rows(r, &w, rw).unwrap()));
                    line += &format!(", RW={rw} x{per} {ms:.3}");
                }
            }
            eprintln!("{line}");
        }
    }

    /// The Markov head ([V, 256]) is the same kernel: one call for every stream's previous draft token.
    #[test]
    fn markov_head_rows_are_independent_of_nq() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = draft_kernels();
        let mut rng = Rng(0x4ead_0002);
        let w = rand_bf16(&mut rng, &[VOCAB, 256], 0.05);
        let x = rand_bf16(&mut rng, &[32, 256], 2.0);
        let single: Vec<Array> = (0..32)
            .map(|i| head_nq(&k, &rows(&x, i, i + 1), &w))
            .collect();
        for nq in [2, 6, 16, 32] {
            let got = head_nq(&k, &rows(&x, 0, nq), &w);
            assert!(
                report(
                    &format!("markov head NQ={nq} vs NQ=1"),
                    &got,
                    &cat(&single[..nq as usize])
                ),
                "markov NQ = {nq}"
            );
        }
    }

    /// The draft's per-row reductions on [rows, ..] against the same rows alone: the composed `rms` (f32 mean of
    /// squares), `logsumexp`, `max` and `argmax` over the vocabulary.
    #[test]
    fn row_reductions_are_independent_of_rows() {
        let _gpu = leo_mlx::test::gpu_lock();
        let mut rng = Rng(0x4ead_0005);
        let rms = |x: &Array, w: &Array| {
            let f = ops::astype(x, Dtype::F32).unwrap();
            let ms = ops::mean(&ops::multiply(&f, &f).unwrap(), &[-1], true).unwrap();
            let inv =
                ops::rsqrt(&ops::add(&ms, &Array::from_slice(&[1e-6f32], &[])).unwrap()).unwrap();
            let y = ops::multiply(
                &ops::multiply(&f, &inv).unwrap(),
                &ops::astype(w, Dtype::F32).unwrap(),
            )
            .unwrap();
            ops::astype(&y, x.dtype()).unwrap()
        };
        for width in [1280, HEAD_DIM] {
            let w = rand_bf16(&mut rng, &[width], 1.0);
            let x = rand_bf16(&mut rng, &[30, width], 3.0);
            let single: Vec<Array> = (0..30).map(|i| rms(&rows(&x, i, i + 1), &w)).collect();
            for n in [5, 6, 30] {
                assert!(
                    report(
                        &format!("rms width {width} rows={n} vs 1-row calls"),
                        &rms(&rows(&x, 0, n), &w),
                        &cat(&single[..n as usize])
                    ),
                    "rms {width} x {n}"
                );
            }
        }
        let l = rand_f32(&mut rng, &[30, VOCAB], 8.0);
        let single = |f: &dyn Fn(&Array) -> Array| -> Vec<Array> {
            (0..30).map(|i| f(&rows(&l, i, i + 1))).collect()
        };
        type Reduce = Box<dyn Fn(&Array) -> Array>;
        let ops_: [(&str, Reduce); 3] = [
            (
                "logsumexp",
                Box::new(|a| ops::logsumexp(a, -1, false).unwrap()),
            ),
            ("max", Box::new(|a| ops::max(a, &[1], false).unwrap())),
            ("argmax", Box::new(|a| ops::argmax(a, -1, false).unwrap())),
        ];
        for (name, f) in &ops_ {
            let want = single(&**f);
            for n in [6, 30] {
                let got = f(&rows(&l, 0, n));
                let w = ops::reshape(
                    &cat(&want[..n as usize]
                        .iter()
                        .map(|a| ops::reshape(a, &[1]).unwrap())
                        .collect::<Vec<_>>()),
                    &[n],
                )
                .unwrap();
                assert!(
                    report(&format!("{name} [{n}, V] vs [1, V] calls"), &got, &w),
                    "{name} n={n}"
                );
            }
        }
        // the greedy path's log-softmax row
        let lp = |a: &Array| ops::subtract(a, &ops::logsumexp(a, -1, true).unwrap()).unwrap();
        let want = cat(&(0..6).map(|i| lp(&rows(&l, i, i + 1))).collect::<Vec<_>>());
        assert!(report(
            "log-softmax [6, V] vs [1, V] calls",
            &lp(&rows(&l, 0, 6)),
            &want
        ));
    }

    /// The rounding-only merges of the batched draft pass with two or more streams (docs/kernels.md, "Batched draft
    /// pass"), on random inputs at the draft's per-rank shapes, 6 streams of 5 rows, against the per-stream calls a
    /// single-stream draft makes: every MXFP8 projection as one MLX `quantized_matmul` of the 30 rows (per stream: the
    /// 4/5-row kernel), the fp32 SDPA with sinks as one call of the 6 streams, the `wo_a` einsum as one call. The same
    /// formula with only the rounding of the sums changing: relative L2 below 1e-2 (bf16 outputs: a last-bit step of a
    /// few values), most values equal. `MERGE` lines.
    #[test]
    fn merged_ops_round_only() {
        use crate::kernels::prefill_ffn::{Mxfp8Gemv, mxfp8};
        let _gpu = leo_mlx::test::gpu_lock();
        let mut rng = Rng(0x4ead_0007);
        let g = Mxfp8Gemv::new().unwrap();
        let (streams, depth) = (6, 5);
        let n = streams * depth;
        let check = |what: &str, got: &Array, want: &Array| {
            let c = compare(got, want);
            let r = crate::kernels::attn::tests::rel_l2(&floats(got), &floats(want));
            eprintln!(
                "MERGE {what}: relative L2 {r:.2e}, {} of {} values differ, max abs {:.2e}",
                c.differing, c.n, c.max_abs
            );
            assert!(r < 1e-2, "{what}: relative L2 {r:.3e}");
            assert!(2 * c.differing < c.n, "{what}: most values differ");
        };
        // (name, N, K): main_proj of the three taps, the attention's projections
        for (name, nn, kk) in [
            ("main_proj", DIM, 3 * DIM),
            ("wq_a", 1280, DIM),
            ("wkv", HEAD_DIM, DIM),
            ("wq_b", 16384, 1280),
            ("wo_b", DIM, 4096),
        ] {
            let m = rand_mx(&mut rng, nn, kk);
            let x = rand_bf16(&mut rng, &[1, n, kk], 2.0);
            let merged = ops::quantized_matmul(&x, &mxfp8(&m), true).unwrap();
            let per: Vec<Array> = (0..streams)
                .map(|i| {
                    let xi = ops::slice(
                        &x,
                        &[0, i * depth, 0],
                        &[1, (i + 1) * depth, kk],
                        &[1, 1, 1],
                    );
                    g.project(&xi.unwrap(), &m).unwrap()
                })
                .collect();
            let per = ops::concatenate(&per.iter().collect::<Vec<_>>(), 1).unwrap();
            check(
                &format!("{name} [{nn}, {kk}], one matmul of {n} rows"),
                &merged,
                &per,
            );
        }
        // SDPA with sinks: per stream q [1, H, 5, D] over kv [1, 1, 128 + 5, D]
        let heads = 32;
        let sink = rand_f32(&mut rng, &[heads], 1.0);
        let q: Vec<Array> = (0..streams)
            .map(|_| rand_f32(&mut rng, &[1, heads, depth, HEAD_DIM], 1.0))
            .collect();
        let kv: Vec<Array> = (0..streams)
            .map(|_| rand_f32(&mut rng, &[1, 1, 128 + depth, HEAD_DIM], 1.0))
            .collect();
        let scale = (HEAD_DIM as f32).powf(-0.5);
        let sdpa = |q: &Array, kv: &Array| {
            ops::scaled_dot_product_attention(q, kv, kv, scale, Some(&sink)).unwrap()
        };
        let per: Vec<Array> = q.iter().zip(&kv).map(|(q, kv)| sdpa(q, kv)).collect();
        check(
            "SDPA with sinks, one call of 6 streams",
            &sdpa(&cat(&q), &cat(&kv)),
            &cat(&per),
        );
        // wo_a: [1, s, g, d] x [g, r, d] per output group
        let (og, r, dg) = (4, 1024, heads * HEAD_DIM / 4);
        let wo_a = rand_bf16(&mut rng, &[og, r, dg], 0.05);
        let grouped = rand_bf16(&mut rng, &[1, n, og, dg], 2.0);
        let ein = |x: &Array| ops::einsum("bsgd,grd->bsgr", &[x, &wo_a]).unwrap();
        let per: Vec<Array> = (0..streams)
            .map(|i| {
                let xi = ops::slice(
                    &grouped,
                    &[0, i * depth, 0, 0],
                    &[1, (i + 1) * depth, og, dg],
                    &[1, 1, 1, 1],
                );
                ein(&xi.unwrap())
            })
            .collect();
        let per = ops::concatenate(&per.iter().collect::<Vec<_>>(), 1).unwrap();
        check("wo_a einsum, one call of 30 rows", &ein(&grouped), &per);
    }

    /// `sample_rows_params` with per-row (T, top_p) gives each row the token and probabilities of its own call.
    #[test]
    fn sampler_rows_match_single_row_calls() {
        let _gpu = leo_mlx::test::gpu_lock();
        let mut rng = Rng(0x4ead_0006);
        let n = 12;
        let l = rand_f32(&mut rng, &[n, VOCAB], 6.0);
        let u = Array::from_slice(
            &(0..n)
                .map(|_| (rng.uniform() + 1.0) / 2.0)
                .collect::<Vec<f32>>(),
            &[n],
        );
        let params: Vec<f32> = (0..n)
            .flat_map(|i| [0.5 + 0.1 * i as f32, 0.9 - 0.02 * i as f32])
            .collect();
        let (probs, token) = sample_rows_params(&l, &params, Some(&u), true).unwrap();
        let (probs, token) = (probs.unwrap(), token.unwrap());
        let (mut ps, mut ts) = (Vec::new(), Vec::new());
        for i in 0..n {
            let (p, t) = sample_rows_params(
                &rows(&l, i, i + 1),
                &params[2 * i as usize..2 * i as usize + 2],
                Some(&rows(&u, i, i + 1)),
                true,
            )
            .unwrap();
            ps.push(p.unwrap());
            ts.push(t.unwrap());
        }
        let a = report("sampler probs n=12 vs 1-row calls", &probs, &cat(&ps));
        let b = report("sampler tokens n=12 vs 1-row calls", &token, &cat(&ts));
        assert!(a && b);
    }
}
