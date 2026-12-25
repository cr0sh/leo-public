//! The verify MoE's per-slot rows path ([`MoePath::Rows`]): `kernels/leo/moe_rows`, two dispatches after the gate in
//! place of `moe_up_nb`, `moe_down_routed_nb` and `moe_down_shared_nb`'s three:
//! - `up`: `moe_up_nb` with the routed experts' MXFP4 decode written as two masked shifts per code (`fp4_decode8_x`);
//! - `down`: the routed experts' down and the shared expert's down in one dispatch. A threadgroup is 4 output rows of
//!   a group of up to [`down_group`] input rows: one simdgroup per (row, slot), and the shared expert split over two
//!   simdgroups of 2 rows each; the slots are summed in slot order and the shared result added as the census
//!   `moe_down_shared_nb` adds it, so the f32 partial never goes to memory.
//!
//! Every output keeps the census kernels' arithmetic: the same lane split, in-step order, step order and scaled
//! adds, the same bf16 roundings (per slot, the shared accumulator, the sum), the same slot order; the new decode
//! yields the same bits for every 32-bit word. So each row's output is bitwise the census rows kernels', at any row
//! count (`kernels/leo/moe_rows/PROVENANCE.md`).
//!
//! [`MoePath::Rows`]: crate::kernels::dspark_verify::ffn::MoePath::Rows

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel};

use crate::kernels::def::{KernelDef, Spec, int_template, kernel_file};
use crate::kernels::dspark_verify::ffn::{MoeWeights, UP_INPUTS, UpOut, up_spec};
use crate::kernels::ffn::FfnDims;

const HEADER: &str = concat!(
    include_str!("../../../../kernels/omlx/headers/decode_moe_fp4_fp8.h"),
    include_str!("../../../../kernels/leo/moe_rows/moe_rows.h")
);

const UP: KernelDef = KernelDef {
    name: "leo_moe_rows_up",
    inputs: &UP_INPUTS,
    outputs: &["hq", "hqs", "out_idx", "out_w"],
    source: kernel_file!("leo/moe_rows/up.metal"),
    header: Some(("leo/moe_rows/moe_rows.h", HEADER)),
};

const DOWN: KernelDef = KernelDef {
    name: "leo_moe_rows_down",
    inputs: &["hq", "idx", "w2", "s2p", "b2p", "hqs", "sw2", "ss2", "sb2"],
    outputs: &["out"],
    source: kernel_file!("leo/moe_rows/down.metal"),
    header: Some(("leo/moe_rows/moe_rows.h", HEADER)),
};

/// Simdgroups the shared expert's down takes in a `down` threadgroup.
const SHARED_SG: i32 = 2;
/// The most simdgroups of a threadgroup (1,024 threads).
const MAX_SG: i32 = 32;
/// The most input rows of one `down` group the shared expert's switch covers.
const MAX_GROUP: i32 = 5;

/// Input rows per `down` threadgroup group at `nb` rows and `topk` experts: all of them while the threadgroup holds
/// `rows * topk + 2` simdgroups, else groups of the most that fit (a group's threadgroups cover its rows; the grid's
/// second axis counts the groups).
pub(crate) fn down_group(nb: i32, topk: i32) -> i32 {
    nb.min((MAX_SG - SHARED_SG) / topk).min(MAX_GROUP)
}

/// The two kernels of the rows path.
pub(crate) struct MoeRows {
    up: MetalKernel,
    down: MetalKernel,
}

impl MoeRows {
    pub fn new() -> Result<Self> {
        Ok(Self {
            up: UP.build()?,
            down: DOWN.build()?,
        })
    }

    /// Router and up outputs of `nb` rows (`moe_up_nb`'s: hq, hqs, idx).
    #[allow(clippy::too_many_arguments)]
    pub fn up(
        &self,
        d: &FfnDims,
        nb: i32,
        scores: &Array,
        w: &MoeWeights,
        route_scale: &Array,
        limit: &Array,
        xq: &Array,
        zero8: &Array,
    ) -> Result<UpOut> {
        let z = zero8;
        let ins = [
            scores,
            w.gate_bias,
            route_scale,
            limit,
            xq,
            w.w1.weight,
            w.w1.scales,
            z,
            w.w3.weight,
            w.w3.scales,
            z,
            w.sw1.weight,
            w.sw1.scales,
            z,
            w.sw3.weight,
            w.sw3.scales,
            z,
        ];
        let out = up_spec(d, nb).call(&self.up, &ins)?;
        let [hq, hqs, idx, _w]: [Array; 4] = out.try_into().map_err(|v: Vec<Array>| {
            anyhow::anyhow!("{}: {} outputs, expected 4", UP.name, v.len())
        })?;
        Ok(UpOut {
            hq,
            hqs,
            idx,
            #[cfg(test)]
            w: _w,
        })
    }

    /// The routed and shared experts' down for `nb` rows: bf16 [nb · dim].
    pub fn down(
        &self,
        d: &FfnDims,
        nb: i32,
        up: &UpOut,
        w: &MoeWeights,
        zero8: &Array,
    ) -> Result<Array> {
        let g = down_group(nb, d.topk);
        ensure!(
            g >= 1,
            "rows MoE: top-{} does not fit a threadgroup",
            d.topk
        );
        let threads = (g * d.topk + SHARED_SG) * 32;
        let ins = [
            &up.hq,
            &up.idx,
            w.w2.weight,
            w.w2.scales,
            zero8,
            &up.hqs,
            w.sw2.weight,
            w.sw2.scales,
            zero8,
        ];
        let spec = Spec {
            inputs: vec![
                (vec![nb * d.topk * d.inter], Dtype::F32),
                (vec![nb * d.topk], Dtype::I32),
                (vec![d.n_experts, d.dim, d.inter / 8], Dtype::U32),
                (vec![d.n_experts, d.dim, d.inter / 32], Dtype::U8),
                (vec![8], Dtype::F32),
                (vec![nb * d.inter], Dtype::F32),
                (vec![d.dim, d.inter / 4], Dtype::U32),
                (vec![d.dim, d.inter / 32], Dtype::U8),
                (vec![8], Dtype::F32),
            ],
            template: int_template([
                ("TOPK", d.topk),
                ("DIM", d.dim),
                ("INTER", d.inter),
                ("NB", nb),
                ("G", g),
            ]),
            grid: [
                u32::try_from(d.dim / 4 * threads)?,
                u32::try_from((nb + g - 1) / g)?,
                1,
            ],
            threadgroup: [u32::try_from(threads)?, 1, 1],
            outputs: vec![(vec![nb * d.dim], Dtype::BF16)],
        };
        let [out]: [Array; 1] =
            spec.call(&self.down, &ins)?
                .try_into()
                .map_err(|v: Vec<Array>| {
                    anyhow::anyhow!("{}: {} outputs, expected 1", DOWN.name, v.len())
                })?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::dspark_verify::ffn::{MoePath, VerifyFfnKernels};
    use crate::kernels::ffn::Mx;
    use crate::kernels::ffn::tests::{
        Rng, bf16, bits, random_down_weights, random_up_weights, reduced_dims,
    };

    /// The census decode, as `fp4_decode8` computes it, per code j: the fp16 pair as a 32-bit word.
    fn census(p: u32, j: u32) -> u32 {
        let q = p >> (4 * j);
        ((q & 0x0008_0008) << 12) | ((q & 0x0007_0007) << 9)
    }

    /// `fp4_decode8_x`'s.
    fn shifted(p: u32, j: u32) -> u32 {
        let m = if j < 3 { p << (9 - 4 * j) } else { p >> 3 };
        let sg = p << (12 - 4 * j);
        (sg & 0x8000_8000) | (m & 0x0E00_0E00)
    }

    /// Every 32-bit word, every code: the new decode's fp16 pairs are the census decode's.
    #[test]
    fn decode_shifts_equal_the_census_decode_for_every_word() {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()) as u64;
        let step = (1u64 << 32).div_ceil(threads);
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads)
                .map(|t| {
                    s.spawn(move || {
                        let (lo, hi) = (t * step, ((t + 1) * step).min(1 << 32));
                        let mut bad = 0u64;
                        for p in lo..hi {
                            let p = p as u32;
                            for j in 0..4 {
                                bad += u64::from(census(p, j) != shifted(p, j));
                            }
                        }
                        bad
                    })
                })
                .collect();
            let bad: u64 = hs.into_iter().map(|h| h.join().unwrap()).sum();
            assert_eq!(bad, 0, "decode mismatches");
        });
    }

    struct W {
        gate_w: Array,
        bias: Array,
        w1: Mx,
        w3: Mx,
        w2: Mx,
        sw1: Mx,
        sw3: Mx,
        sw2: Mx,
    }

    impl W {
        fn random(d: &FfnDims, r: &mut Rng) -> Self {
            let up = random_up_weights(d, r);
            let (w2, sw2) = random_down_weights(d, r);
            Self {
                gate_w: up.gate_w,
                bias: up.bias,
                w1: up.w1,
                w3: up.w3,
                w2,
                sw1: up.sw1,
                sw3: up.sw3,
                sw2,
            }
        }

        fn moe(&self) -> MoeWeights<'_> {
            MoeWeights {
                gate_w: &self.gate_w,
                gate_bias: &self.bias,
                w1: (&self.w1).into(),
                w3: (&self.w3).into(),
                w2: (&self.w2).into(),
                sw1: (&self.sw1).into(),
                sw3: (&self.sw3).into(),
                sw2: (&self.sw2).into(),
            }
        }
    }

    fn f32bits(a: &Array) -> Vec<u32> {
        a.to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    /// The rows path against the census rows kernels on one set of gate outputs: up's hq, hqs and idx, and the
    /// output, bit for bit.
    fn compare(
        k: &VerifyFfnKernels,
        w: &MoeWeights,
        scores: &Array,
        xq: &Array,
        nb: i32,
        what: &str,
    ) {
        let up = k.up(scores, xq, w, nb, false).unwrap();
        let partial = k.down_routed(&up, w, nb).unwrap();
        let want = k.down_shared(&up.hqs, &partial, w, nb, false).unwrap();
        let (got, idx) = k.moe_on(scores, xq, w, MoePath::Rows).unwrap();
        let new_up = k.rows_up(scores, xq, w, nb).unwrap();
        assert!(f32bits(&new_up.hq) == f32bits(&up.hq), "{what} nb {nb}: hq");
        assert!(
            f32bits(&new_up.hqs) == f32bits(&up.hqs),
            "{what} nb {nb}: hqs"
        );
        assert_eq!(
            new_up.idx.to_vec::<i32>().unwrap(),
            up.idx.to_vec::<i32>().unwrap(),
            "{what} nb {nb}: idx"
        );
        assert_eq!(
            idx.to_vec::<i32>().unwrap(),
            up.idx.to_vec::<i32>().unwrap()
        );
        let (g, wb) = (bits(&got), bits(&want));
        assert_eq!(g.len(), wb.len());
        assert!(
            g == wb,
            "{what} nb {nb}: output differs from the census rows kernels"
        );
        assert!(
            g.iter().any(|&v| v & 0x7fff != 0),
            "{what} nb {nb}: all zero"
        );
    }

    /// Scores that choose the given experts per row in slot order (a chosen expert scores 1 - slot / 64).
    fn chosen(rows: &[Vec<usize>], ne: usize) -> Array {
        let mut sc = vec![0.0f32; rows.len() * ne];
        for (b, es) in rows.iter().enumerate() {
            for (s, &e) in es.iter().enumerate() {
                sc[b * ne + e] = 1.0 - s as f32 / 64.0;
            }
        }
        Array::from_slice(&sc, &[(rows.len() * ne) as i32])
    }

    fn check_dims_rows(d: &FfnDims, seed: u64, rows: &[i32]) {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = VerifyFfnKernels::new(d.clone()).unwrap();
        let mut r = Rng::new(seed);
        let wts = W::random(d, &mut r);
        let w = wts.moe();
        let (ne, topk) = (d.n_experts as usize, d.topk as usize);
        for &nb in rows {
            // through the gate
            let x = bf16(&r.f32s((nb * d.dim) as usize, 2.0), &[nb, d.dim]);
            let (scores, xq) = k.gate(&x, &w).unwrap();
            compare(&k, &w, &scores, &xq, nb, "gate");
            // chosen routes: every row on the same experts (duplicates), disjoint rows, hot experts
            let xq = Array::from_slice(&r.f32s((nb * d.dim) as usize, 3.0), &[nb * d.dim]);
            let same: Vec<Vec<usize>> = (0..nb).map(|_| (0..topk).collect()).collect();
            let disj: Vec<Vec<usize>> = (0..nb as usize)
                .map(|b| (0..topk).map(|s| (b * topk + s) % ne).collect())
                .collect();
            let hot: Vec<Vec<usize>> = (0..nb as usize)
                .map(|b| {
                    (0..topk)
                        .map(|s| if s < 2 { s } else { (b + s) % ne })
                        .collect::<Vec<_>>()
                })
                .map(|mut v| {
                    v.dedup();
                    let mut e = 2;
                    while v.len() < topk {
                        if !v.contains(&e) {
                            v.push(e);
                        }
                        e += 1;
                    }
                    v
                })
                .collect();
            for (name, routes) in [("same", same), ("disjoint", disj), ("hot", hot)] {
                compare(&k, &w, &chosen(&routes, ne), &xq, nb, name);
            }
        }
    }

    /// 1-5 rows, then more than one group (6, 7, 11) and 32 rows, at the reduced model's dims.
    #[test]
    fn rows_path_matches_the_census_rows_kernels() {
        check_dims_rows(&reduced_dims(), 41, &[1, 2, 3, 4, 5, 6, 7, 11, 32]);
    }

    /// The same at the draft's dims (128 experts, top 3).
    #[test]
    fn rows_path_matches_the_census_rows_kernels_draft_dims() {
        let d = FfnDims {
            n_experts: 128,
            topk: 3,
            ..reduced_dims()
        };
        check_dims_rows(&d, 42, &[1, 2, 5, 6, 13, 32]);
    }

    #[test]
    fn groups_cover_every_row_within_a_threadgroup() {
        for topk in 1..=8 {
            for nb in 1..=32 {
                let g = down_group(nb, topk);
                assert!(g >= 1 || topk > 15, "top-{topk} {nb} rows");
                assert!(
                    (g * topk + SHARED_SG) * 32 <= MAX_SG * 32,
                    "top-{topk} {nb} rows"
                );
                assert!(g * ((nb + g - 1) / g) >= nb);
            }
        }
        assert_eq!(down_group(2, 6), 2);
        assert_eq!(down_group(5, 6), 5);
        assert_eq!(down_group(6, 6), 5);
        assert_eq!(down_group(32, 8), 3);
    }
}
