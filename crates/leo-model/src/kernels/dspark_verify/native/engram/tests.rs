//! The byte tests that qualify Engram's projection on the tensor unit, as `native::tests` does the other four.
//! `--nocapture` prints a digest per test, the same on every host.

use half::bf16;
use leo_mlx::MetalKernel;
use leo_mlx::test::gpu_lock;
use leo_weights::WeightSource;

use super::super::qualify::{code, e4m3, mix, rows};
use super::super::tests::{PARTS, Product, dequantized, independent, index};
use super::super::{NATIVE_ROWS, SUMS, Shape};
use super::*;
use crate::decode::engram::EngramLayer;
use crate::decode::engram_cfg;
use crate::dspark::verify::engram::wkv;
use crate::dspark::verify::tests::assert_bits;
use crate::kernels::attn::tests::{REDUCED_TP2, Rng, bf, floats, rel_l2};
use crate::kernels::dspark_verify::proj::tests::rand_mx;
use crate::kernels::engram::Fp8Act;

/// One rank's keys and value on one of two ranks, and the n-gram embeddings.
const N: usize = 15_360;
const K: usize = 6144;

fn native() -> NativeProj {
    NativeProj::new(REDUCED_TP2).unwrap()
}

fn product() -> Product {
    Product {
        name: "Engram",
        shape: Shape {
            outputs: N,
            k: K,
            groups: 1,
        },
        tile: ENGRAM,
    }
}

fn bf16s(x: &Array) -> Array {
    ops::astype(x, Dtype::BF16).unwrap()
}

/// The rows `at` of the fixture's kinds, before act_quant (which leaves their finite values as they are).
fn kinds(at: &[usize]) -> Array {
    bf16s(&ops::take(&rows(K), &index(at), 0).unwrap())
}

fn parts(k: &NativeProj, kernel: &MetalKernel, x: &Array, w: &Proj) -> Array {
    product().parts(k, kernel, &k.engram_operand(x).unwrap(), w)
}

#[test]
fn rows_are_independent() {
    let _g = gpu_lock();
    let (k, w) = (native(), weights(N, K).unwrap());
    let d = independent("Engram", &rows(K), NATIVE_ROWS, &|x, _| {
        vec![k.engram(&bf16s(x), &w).unwrap()]
    });
    println!("digest Engram: {d}");
}

fn parts_independent(ns: impl Iterator<Item = usize>) {
    let _g = gpu_lock();
    let (k, w) = (native(), weights(N, K).unwrap());
    let kernel = PARTS.build().unwrap();
    let d = independent("Engram's parts", &rows(K), ns, &|x, _| {
        vec![parts(&k, &kernel, &bf16s(x), &w)]
    });
    println!("digest Engram parts: {d}");
}

#[test]
fn parts_are_independent() {
    parts_independent([9, 16, 17, 32].into_iter());
}

#[test]
#[ignore = "check-long: every part of Engram's product at every N"]
fn every_part_is_independent() {
    parts_independent(NATIVE_ROWS);
}

/// The parts against sums in f64, inside the bound of their fp32 additions, at both ends of the scale range and in its
/// middle; the stores against the same parts, added in order and rounded to bf16. The cancelling weights lose small
/// products, so the order of the additions shows.
#[test]
fn sums_and_roundings() {
    let _g = gpu_lock();
    let k = native();
    let kernel = PARTS.build().unwrap();
    let ks = ENGRAM.ks;
    for shift in [-81i32, 0, 117] {
        let mut w = weights(N, K).unwrap();
        let scales: Vec<u8> = (w.scales.to_vec::<u8>().unwrap().iter())
            .map(|&s| (i32::from(s) + shift) as u8)
            .collect();
        w.scales = Array::from_slice(&scales, &w.scales.shape());
        let x = if shift == 0 {
            kinds(&[0, 1, 2, 0, 1, 2, 0, 1, 2])
        } else {
            // the least scale of an activation, 2^-22
            let v: Vec<f32> = (0..9 * K)
                .map(|i| e4m3(code(i % (3 * K))) * 2f32.powi(-22))
                .collect();
            bf16s(&Array::from_slice(&v, &[9, K as i32]))
        };
        let flat = parts(&k, &kernel, &x, &w).to_vec::<f32>().unwrap();
        let quantized = floats(&Fp8Act::new().unwrap().call(&x).unwrap());
        let host = dequantized(&w, &scales, K);
        let mut lost = 0;
        for r in 0..3 {
            for o in (0..64).chain(N - 64..N) {
                let (xr, wr) = (&quantized[r * K..][..K], &host[o % 64 * K..][..K]);
                let (mut total, mut exact) = (0f32, 0f64);
                for q in 0..ks {
                    let part = q * (K / ks)..(q + 1) * (K / ks);
                    let (sum, abs) = part.fold((0f64, 0f64), |(sum, abs), c| {
                        let t = f64::from(xr[c]) * wr[c];
                        (sum + t, abs + t.abs())
                    });
                    let got = f64::from(flat[(r * ks + q) * N + o]);
                    assert!(
                        (got - sum).abs() <= abs * (K / ks) as f64 * 2f64.powi(-24),
                        "scales {shift:+} row {r} output {o} part {q}: {got:e}, exact {sum:e}"
                    );
                    total += got as f32;
                    exact += sum;
                }
                let cancels = shift == 0 && r == 1 && o % 64 >= 32;
                lost += usize::from(cancels && f64::from(total) != exact);
            }
        }
        assert!(shift != 0 || lost > 0, "no sum depends on the order");
        let got = floats(&k.engram(&x, &w).unwrap());
        for (i, got) in got.iter().enumerate() {
            let sum = (0..ks).fold(0f32, |s, q| s + flat[(i / N * ks + q) * N + i % N]);
            assert!(
                got.to_bits() == bf(sum).to_bits(),
                "scales {shift:+} row {} output {}: {got:e}, the parts' {sum:e}",
                i / N,
                i % N
            );
        }
    }
}

/// `leo_native_engram_rows` writes the bytes of `leo_native_pack` on `v41_fp8_activation`'s output: every bf16 bit
/// pattern, among its neighbours, scattered, and beside a larger value of every exponent, so that it meets every
/// scale, the floor, ties, values that round to a zero of either sign, NaNs and infinities.
#[test]
fn operand_is_act_quant_then_pack() {
    let _g = gpu_lock();
    let (k, act) = (native(), Fp8Act::new().unwrap());
    const ALL: usize = 1 << 16;
    for n in [9, 32] {
        let mut x = Vec::with_capacity(n * ALL);
        for r in 0..n {
            x.extend((0..ALL).map(|i| {
                let bits = match r {
                    0 => i,
                    // odd multipliers: every pattern once
                    _ => i.wrapping_mul(2 * (mix(r) as usize % 30_000) + 1) % ALL,
                };
                // the group's largest value, of each exponent in turn
                if r % 3 == 2 && i % 32 == r % 32 {
                    return bf16::from_bits((((i / 32 % 255) << 7) | (r % 128)) as u16);
                }
                // a finite group in two of three rows
                let finite = r % 3 == 0 || bits & 0x7F80 != 0x7F80;
                bf16::from_bits(if finite {
                    bits as u16
                } else {
                    bits as u16 & 0x80FF
                })
            }));
        }
        let x = Array::from_slice(&x, &[n as i32, ALL as i32]);
        let got = k.engram_operand(&x).unwrap();
        let quantized = act.call(&x).unwrap();
        let want = k
            .pack(&ops::astype(&quantized, Dtype::F32).unwrap())
            .unwrap();
        assert_bits(&format!("{n} rows, scales"), &got.scales, &want.scales);
        assert_bits(&format!("{n} rows, codes"), &got.codes, &want.codes);
        // the cases are there: values lost to the floor, scale byte 255 and many others, padding
        let (codes, scales) = (
            got.codes.to_vec::<u8>().unwrap(),
            got.scales.to_vec::<u8>().unwrap(),
        );
        let raw = x.to_vec::<bf16>().unwrap();
        let lost = |c: u8| {
            let mut at = raw.iter().zip(&codes);
            at.any(|(x, y)| x.is_finite() && x.to_bits() & 0x7FFF != 0 && *y == c)
        };
        assert!(lost(0) && lost(0x80), "no value rounds to a zero");
        let mut seen = scales[..n * ALL / 32].to_vec();
        seen.sort_unstable();
        seen.dedup();
        assert!(seen.len() > 100 && seen.contains(&255) && seen.contains(&105));
        assert!(codes[n * ALL..].iter().all(|&c| c == 0));
        assert!(scales[n * ALL / 32..].iter().all(|&s| s == 127));
    }
}

/// Wherever `each_row` gives a non-finite output, this does too, and only in that row.
#[test]
fn non_finite_rows() {
    let _g = gpu_lock();
    let (k, pk) = (native(), ProjKernels::new(REDUCED_TP2).unwrap());
    let w = weights(N, K).unwrap();
    let n = 12;
    let mut x = kinds(&vec![0; n]).to_vec::<bf16>().unwrap();
    // rows 0, 4, 8: an infinity; 1, 5, 9: 2^127 everywhere; 2, 6, 10: the largest value; the others finite
    for (r, row) in x.chunks_mut(K).enumerate() {
        match r % 4 {
            0 => row[mix(r) as usize % K] = bf16::INFINITY,
            1 => row.fill(bf16::from_f32(2f32.powi(127))),
            2 => row[mix(r) as usize % K] = bf16::MAX,
            _ => {}
        }
    }
    let x = Array::from_slice(&x, &[n as i32, K as i32]);
    let got = floats(&k.engram(&x, &w).unwrap());
    let today = floats(&pk.each_row(&x, &w).unwrap());
    for (r, (got, today)) in got.chunks(N).zip(today.chunks(N)).enumerate() {
        let mut both = got.iter().zip(today);
        assert!(
            both.all(|(g, t)| !g.is_finite() || t.is_finite()),
            "row {r}: finite where each_row is not"
        );
        assert_eq!(got.iter().all(|v| v.is_finite()), r % 4 == 3, "row {r}");
    }
}

/// Agrees with `each_row` to rounding, every row on its own, on weights without a repeated row: a wrong row, stride or
/// offset gives O(1) errors.
#[test]
fn matches_each_row() {
    let _g = gpu_lock();
    let (k, pk) = (native(), ProjKernels::new(REDUCED_TP2).unwrap());
    let mut rng = Rng(0x5eed_e46a);
    let w = rand_mx(&mut rng, N, K);
    for n in [9, 16, 17, 32] {
        let x: Vec<bf16> = (rng.uniforms(n * K, 3.0).into_iter())
            .map(bf16::from_f32)
            .collect();
        let x = Array::from_slice(&x, &[n as i32, K as i32]);
        let got = floats(&k.engram(&x, &w).unwrap());
        let want = floats(&pk.each_row(&x, &w).unwrap());
        // 32 outputs at a time, a tile's
        for (i, (got, want)) in got.chunks(32).zip(want.chunks(32)).enumerate() {
            let e = rel_l2(got, want);
            assert!(
                e < 4e-3,
                "N {n} row {} outputs from {}: rel L2 {e}",
                i / (N / 32),
                i % (N / 32) * 32
            );
        }
        println!("N {n}: rel L2 {:.3e}", rel_l2(&got, &want));
    }
}

/// The reduced model's Engram matrices pass the start-up check, on either rank. Each rank's value rows have the same bytes,
/// and its keys are its own streams'.
#[test]
fn ranks_share_the_value() {
    let _g = gpu_lock();
    let k = native();
    let pk = ProjKernels::new(REDUCED_TP2).unwrap();
    let model = crate::Config::from_dir(&leo_paths::reduced_model()).unwrap();
    let cfg = engram_cfg(&model).unwrap();
    let shards = crate::fixtures::Weights::reduced().unwrap();
    let x = kinds(&[0, 2, 1, 3, 0, 2, 1, 0, 2, 2, 0]);
    let mut digests = Vec::new();
    let ranks = [0, 1].map(|rank| {
        let layers = model.text_config.engram_layer_ids.iter().map(|&l| {
            let get = |name: &str| {
                let name = format!("language_model.layers.{l}.engram.{name}");
                shards.get(&name).unwrap()
            };
            let [w, s, q, kw] = ["wkv.weight", "wkv.scales", "q_weight", "k_weight"].map(get);
            let ly = EngramLayer::new(&cfg, rank, 2, &w, &s, &q, &kw).unwrap();
            (l, wkv(&ly))
        });
        let layers: Vec<(usize, Proj)> = layers.collect();
        digests.push(qualify(&k, &layers, [7; 32]).unwrap());
        layers
    });
    assert_eq!(digests[0], digests[1]);
    let value = |y: &Array| {
        let stop = y.shape();
        ops::slice(y, &[0, 10_240], &stop, &[1, 1]).unwrap()
    };
    for ((i, a), (_, b)) in ranks[0].iter().zip(&ranks[1]) {
        let [a, b] = [a, b].map(|w| {
            let y = k.engram(&x, w).unwrap();
            let e = rel_l2(&floats(&y), &floats(&pk.each_row(&x, w).unwrap()));
            assert!(e < 2e-4, "layer {i}: rel L2 {e}");
            y
        });
        assert_bits(&format!("layer {i} value"), &value(&a), &value(&b));
        assert_ne!(floats(&a), floats(&b), "layer {i}: the ranks' keys");
    }
}

/// The check fails on a matrix outside the limits or of a shape without whole tiles, repeats its digest, and extends the
/// one it is given.
#[test]
fn qualify_checks_the_matrices() {
    let _g = gpu_lock();
    let k = native();
    let good = [(1, weights(N, K).unwrap())];
    let before = leo_mlx::memory::active();
    leo_mlx::memory::reset_peak();
    let t = std::time::Instant::now();
    let first = qualify(&k, &good, [1; 32]).unwrap();
    println!(
        "digest Engram's start-up check: {} ({:.0?}, peak {} MB)",
        hex::encode(first),
        t.elapsed(),
        (leo_mlx::memory::peak() - before) >> 20
    );
    let t = std::time::Instant::now();
    let again = qualify(&k, &good, [1; 32]).unwrap();
    println!("again: {:.0?}", t.elapsed());
    assert_eq!(first, again);
    assert_ne!(first, qualify(&k, &good, [2; 32]).unwrap());
    assert_eq!(qualify(&k, &[], [1; 32]).unwrap(), [1; 32]);
    let [(_, good)] = good;
    let mut scales = good.scales.to_vec::<u8>().unwrap();
    scales[12_345] = 255;
    let bad = Proj {
        scales: Array::from_slice(&scales, &good.scales.shape()),
        ..weights(N, K).unwrap()
    };
    let e = qualify(&k, &[(1, good), (14, bad)], [1; 32]).unwrap_err();
    assert!(
        format!("{e:#}").contains("layer 14 Engram's wkv: 1 groups"),
        "{e:#}"
    );
    assert!(qualify(&k, &[(1, weights(48, K).unwrap())], [1; 32]).is_err());
    assert!(qualify(&k, &[(1, weights(64, 1056).unwrap())], [1; 32]).is_err());
}

/// The byte tests passed for these sources and this tile (`native::tests::sources_are_qualified` pins the others).
#[test]
fn sources_are_qualified() {
    let mut d = Sha256::new();
    for def in [&ROWS, &SUMS] {
        d.update(def.source.1);
        d.update(def.header.unwrap().1);
    }
    d.update(format!("{ENGRAM:?}"));
    assert_eq!(
        hex::encode(d.finalize()),
        "f2d4f215f90baa30c6602a19d79542e3065c842e93bd98d70daa5cb2210b6213",
        "Engram's kernels or their tile changed. Pass every test of kernels::dspark_verify::native on both hosts, the \
         ignored ones too, with equal digests (docs/kernels.md, \"Dense projections on the tensor unit\"), then set this \
         hash."
    );
}
