//! The byte tests that qualify the index queries on the tensor unit. Their sums' parts against f64 are those of `wq_b` in
//! `native::tests`: the same K, tile and product loop. `--nocapture` prints a digest per test, the same on every host.

use leo_mlx::test::gpu_lock;
use leo_mlx::{Dtype, ops};
use leo_weights::WeightSource;

use super::super::tests::{PARTS, Product, independent, index};
use super::super::{HEADER, NATIVE_ROWS, SUMS, Shape};
use super::*;
use crate::config::{QuantMode, QuantSpec};
use crate::kernels::attn::tests::{REDUCED_TP2, Rng, bf, floats, rel_l2};
use crate::kernels::dspark_verify::proj::ProjKernels;
use crate::kernels::dspark_verify::proj::tests::rand_mx;
use crate::kernels::engram::Fp8Act;

const N: usize = 4096;
const K: usize = 1280;

fn native() -> NativeProj {
    NativeProj::new(REDUCED_TP2).unwrap()
}

fn product() -> Product {
    Product {
        name: "the index queries",
        shape: Shape {
            outputs: N,
            k: K,
            groups: 1,
        },
        tile: QUERY,
    }
}

/// Every row of a call of 9 to 32 rows has the bytes it has in any other, whatever its place and its neighbours.
#[test]
fn rows_are_independent() {
    let _g = gpu_lock();
    let (k, w) = (native(), weights(N, K).unwrap());
    let d = independent("the index queries", &rows(K), NATIVE_ROWS, &|x, _| {
        vec![k.index_query(&k.pack(x).unwrap(), &w).unwrap()]
    });
    println!("digest index queries: {d}");
}

fn parts_independent(ns: impl Iterator<Item = usize>) {
    let _g = gpu_lock();
    let (k, w) = (native(), weights(N, K).unwrap());
    let kernel = PARTS.build().unwrap();
    let d = independent("the index queries' parts", &rows(K), ns, &|x, _| {
        vec![product().parts(&k, &kernel, &k.pack(x).unwrap(), &w)]
    });
    println!("digest index queries' parts: {d}");
}

#[test]
fn parts_are_independent() {
    parts_independent([9, 16, 17, 32].into_iter());
}

#[test]
#[ignore = "check-long: every part of the index queries' product at every N"]
fn every_part_is_independent() {
    parts_independent(NATIVE_ROWS);
}

/// The stores are the parts, added in order and rounded once to bf16.
#[test]
fn stores_are_the_rounded_parts() {
    let _g = gpu_lock();
    let (k, w) = (native(), weights(N, K).unwrap());
    let kernel = PARTS.build().unwrap();
    let kinds = [0, 1, 2, 3, 0, 1, 2, 0, 1];
    let x = k
        .pack(&ops::take(&rows(K), &index(&kinds), 0).unwrap())
        .unwrap();
    let parts = floats(&product().parts(&k, &kernel, &x, &w));
    let got = floats(&k.index_query(&x, &w).unwrap());
    let ks = QUERY.ks;
    let mut rounded = 0;
    for (i, got) in got.iter().enumerate() {
        let (r, o) = (i / N, i % N);
        let sum = (0..ks).fold(0f32, |s, q| s + parts[(r * ks + q) * N + o]);
        assert_eq!(got.to_bits(), bf(sum).to_bits(), "row {r} output {o}");
        rounded += usize::from(bf(sum) != sum);
    }
    assert!(rounded > got.len() / 4, "{rounded} sums are rounded");
}

/// Agrees with `each_row` to rounding, every row on its own, on weights without a repeated row: a wrong row, stride or
/// offset gives O(1) errors. Wherever `each_row` gives a non-finite output, this does too, and only in that row.
#[test]
fn matches_each_row() {
    let _g = gpu_lock();
    let (k, pk) = (native(), ProjKernels::new(REDUCED_TP2).unwrap());
    let act = Fp8Act::new().unwrap();
    let mut rng = Rng(0x5eed_1dbe);
    let w = rand_mx(&mut rng, N, K);
    for n in [9, 16, 17, 32] {
        let mut x = rng.uniforms(n * K, 3.0);
        x[2 * K + 7] = f32::INFINITY;
        // qr is bf16; its act_quant, in f32, is what the pack takes
        let x = Array::from_slice(&x, &[n as i32, K as i32]);
        let x = ops::astype(&x, Dtype::BF16).unwrap();
        let quantized = ops::astype(&act.call(&x).unwrap(), Dtype::F32).unwrap();
        let got = floats(&k.index_query(&k.pack(&quantized).unwrap(), &w).unwrap());
        let want = floats(&pk.each_row(&x, &w).unwrap());
        for (r, (got, want)) in got.chunks(N).zip(want.chunks(N)).enumerate() {
            if r == 2 {
                assert!(got.iter().chain(want).all(|v| !v.is_finite()));
                continue;
            }
            for (i, (got, want)) in got.chunks(32).zip(want.chunks(32)).enumerate() {
                let e = rel_l2(got, want);
                assert!(
                    e < 4e-3,
                    "N {n} row {r} outputs from {}: rel L2 {e}",
                    i * 32
                );
            }
        }
    }
}

/// The reduced model's matrices pass the start-up check: those of its eight index-source layers, whole on every rank.
#[test]
fn the_models_matrices_qualify() {
    let _g = gpu_lock();
    let k = native();
    let cfg = crate::Config::from_dir(&leo_paths::reduced_model()).unwrap();
    let shards = crate::fixtures::Weights::reduced().unwrap();
    let layers: Vec<(usize, Proj)> = (cfg.index_source_layers().iter())
        .map(|&l| {
            let get = |name: &str| {
                let name = format!("language_model.layers.{l}.attn.indexer.wq_b.{name}");
                shards.get(&name).unwrap()
            };
            let p = Proj {
                weight: get("weight"),
                scales: get("scales"),
                spec: QuantSpec {
                    bits: 8,
                    mode: QuantMode::Mxfp8,
                    group_size: 32,
                },
            };
            (l, p)
        })
        .collect();
    assert_eq!(layers.len(), 8);
    let layers: Vec<_> = layers.iter().map(|(l, w)| (*l, w)).collect();
    qualify(&k, &layers, [7; 32]).unwrap();
}

/// The check fails on a matrix outside the limits, naming its layer, on another shape and on one without whole tiles,
/// repeats its digest, and extends the one it is given.
#[test]
fn qualify_checks_the_matrices() {
    let _g = gpu_lock();
    let (k, good) = (native(), weights(N, K).unwrap());
    let first = qualify(&k, &[(2, &good)], [1; 32]).unwrap();
    println!(
        "digest index queries' start-up check: {}",
        hex::encode(first)
    );
    assert_eq!(first, qualify(&k, &[(2, &good)], [1; 32]).unwrap());
    assert_ne!(first, qualify(&k, &[(2, &good)], [2; 32]).unwrap());
    assert_eq!(qualify(&k, &[], [1; 32]).unwrap(), [1; 32]);
    let mut scales = good.scales.to_vec::<u8>().unwrap();
    scales[12_345] = 255;
    let scaled = Proj {
        scales: Array::from_slice(&scales, &good.scales.shape()),
        ..good.clone()
    };
    let mut words = good.weight.to_vec::<u32>().unwrap();
    words[77_777] |= 0x7F00;
    let nan = Proj {
        weight: Array::from_slice(&words, &good.weight.shape()),
        ..good.clone()
    };
    for bad in [&scaled, &nan] {
        let e = qualify(&k, &[(2, &good), (36, bad)], [1; 32]).unwrap_err();
        assert!(
            format!("{e:#}").contains("layer 36 indexer.wq_b: 1 groups"),
            "{e:#}"
        );
    }
    let small = weights(64, K).unwrap();
    let e = qualify(&k, &[(2, &good), (8, &small)], [1; 32]).unwrap_err();
    assert!(format!("{e:#}").contains("layer 8 indexer.wq_b"), "{e:#}");
    assert!(qualify(&k, &[(2, &weights(48, K).unwrap())], [1; 32]).is_err());
    assert!(qualify(&k, &[(2, &weights(64, 1056).unwrap())], [1; 32]).is_err());
}

/// The byte tests passed for these sources and this tile (`native::tests::sources_are_qualified` pins the others).
#[test]
fn sources_are_qualified() {
    let mut d = Sha256::new();
    d.update(SUMS.source.1);
    d.update(HEADER.1);
    d.update(format!("{QUERY:?}"));
    assert_eq!(
        hex::encode(d.finalize()),
        "ee5b9aaec2bd769ba39bb9777eba926ddd83be3f32d8a5a922af560fcf7b0544",
        "the index queries' kernel or its tile changed. Pass every test of kernels::dspark_verify::native on both hosts, \
         the ignored ones too, with equal digests (docs/kernels.md, \"Dense projections on the tensor unit\"), then set \
         this hash."
    );
}
