//! The byte tests that qualify the tensor unit's implementation (docs/kernels.md, "Dense projections on the tensor
//! unit"): row independence at every tile position and N, the values against exact products, the roundings, the edge
//! values and the weights' limits. They run on any GPU and macOS build, qualified or not. `--nocapture` prints a digest
//! per operator, the same on every host. Then the kernels that write operands, against the kernels they stand for and
//! the pack.

use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;

use leo_mlx::test::gpu_lock;
use leo_mlx::{eval, ops};
use sha2::{Digest, Sha256};

use super::qualify::{
    KINDS, Row, Weights, code, disagreement, e4m3, fixture, mix, pinned, rows, same_rows, weights,
    words,
};
use super::*;
use crate::config::{QuantMode, QuantSpec};
use crate::dspark::verify::tests::assert_bits;
use crate::kernels::attn::tests::{REDUCED_TP2, Rng, act_quant, bf, bf16_array, floats};
use crate::kernels::dspark_verify::attn::O_MERGE;
use crate::kernels::dspark_verify::attn::tests::{MixInputs, REDUCED, WINDOW, bf_array, f32_array};
use crate::kernels::dspark_verify::native_head::NativeHead;
use crate::kernels::dspark_verify::proj::ProjKernels;

const D: AttnDims = REDUCED_TP2;

thread_local! {
    /// This thread's calls of the kernels of [`NativeProj`].
    pub(crate) static CALLS: Cell<usize> = const { Cell::new(0) };
    /// Those of [`NativeProj::pack`] among them.
    pub(crate) static PACKS: Cell<usize> = const { Cell::new(0) };
    /// The kernels of those calls: name and template values, once each.
    pub(crate) static CALLED: RefCell<BTreeSet<(String, String)>> = const { RefCell::new(BTreeSet::new()) };
}

pub(super) fn count(spec: &Spec, kernel: &MetalKernel) {
    CALLS.set(CALLS.get() + 1);
    let called = (kernel.name().to_owned(), format!("{:?}", spec.template));
    CALLED.with_borrow_mut(|c| c.insert(called));
}

/// The unrounded parts, from the product loop of the other kernels.
pub(super) const PARTS: KernelDef = KernelDef {
    name: "leo_native_parts",
    inputs: &["x", "xs", "w", "s", "rows"],
    outputs: &["parts"],
    source: kernel_file!("leo/native_proj/parts.metal"),
    header: Some(HEADER),
};

/// One product: its matrix's shape and tile.
#[derive(Clone, Copy)]
pub(super) struct Product {
    pub name: &'static str,
    pub shape: Shape,
    pub tile: Tile,
}

fn products() -> [Product; 5] {
    let p = |name, tile, outputs, k, groups| Product {
        name,
        shape: Shape { outputs, k, groups },
        tile,
    };
    [
        p("wq_a", PAIR, D.q_lora, D.dim, 1),
        p("wkv", PAIR, D.head_dim, D.dim, 1),
        p("wq_b", WQB, D.heads * D.head_dim, D.q_lora, 1),
        p("wo_a", WOA, D.wo_b_k(), D.woa_k(), D.o_groups),
        p("wo_b", WOB, D.dim, D.wo_b_k(), 1),
    ]
}

impl Product {
    fn weights(&self) -> Proj {
        weights(self.shape.outputs, self.shape.k).unwrap()
    }

    /// Columns of the operand.
    fn columns(&self) -> usize {
        self.shape.k * self.shape.groups
    }

    /// The parts f32 [N, KS, outputs].
    pub fn parts(&self, k: &NativeProj, kernel: &MetalKernel, x: &Operand, w: &Proj) -> Array {
        let Shape {
            outputs,
            k: kk,
            groups,
        } = self.shape;
        let mut inputs = operand(kk * groups).to_vec();
        inputs.extend(mx_inputs(outputs, kk));
        inputs.push(v(&[1], Dtype::I32));
        let mut template = vec![
            ("K", int(kk)),
            ("G", int(groups)),
            ("NG", int(outputs / groups)),
        ];
        template.extend(self.tile.template());
        let (grid, threadgroup) = self.tile.launch(outputs, x.rows);
        let spec = Spec {
            inputs,
            template: int_template(template),
            grid,
            threadgroup,
            outputs: vec![v(&[x.rows, self.tile.ks, outputs], Dtype::F32)],
        };
        let args = [&x.codes, &x.scales, &w.weight, &w.scales, &k.rows[x.rows]];
        spec.call(kernel, &args).unwrap().remove(0)
    }
}

/// The stored outputs of one operator on rows x f32 [N, columns], as in production.
struct Operator {
    name: &'static str,
    columns: usize,
    weights: Vec<Proj>,
}

impl Operator {
    fn all() -> [Operator; 4] {
        let [wq_a, wkv, wq_b, wo_a, wo_b] = products();
        let of = |name, p: &[Product]| Operator {
            name,
            columns: p[0].columns(),
            weights: p.iter().map(Product::weights).collect(),
        };
        [
            of("wq_a + wkv", &[wq_a, wkv]),
            of("wq_b", &[wq_b]),
            of("wo_a", &[wo_a]),
            of("wo_b", &[wo_b]),
        ]
    }

    fn call(&self, k: &NativeProj, x: &Array, (cos, sin): (&Array, &Array)) -> Vec<Array> {
        let w = &self.weights;
        let x = &k.pack(x).unwrap();
        match self.name {
            "wq_a + wkv" => {
                let (qa, kv) = k.pair(x, &w[0], &w[1]).unwrap();
                vec![qa, kv]
            }
            "wq_b" => vec![k.wqb_rope(x, &w[0], cos, sin).unwrap()],
            "wo_a" => qualify::stored(k.woa(x, &w[0]).unwrap()).unwrap(),
            _ => vec![k.wo_b(x, &w[0]).unwrap()],
        }
    }
}

pub(crate) fn index(v: &[usize]) -> Array {
    let v: Vec<i32> = v.iter().map(|&i| i as i32).collect();
    Array::from_slice(&v, &[v.len() as i32])
}

/// cos and sin f32 [rows, rope_dim / 2].
fn angles(rows: usize) -> (Array, Array) {
    let a: Vec<f32> = (0..rows * D.rope_dim / 2)
        .map(|i| mix(i + 77) as f32 * 2f32.powi(-30))
        .collect();
    let table = |f: fn(f32) -> f32| {
        let v: Vec<f32> = a.iter().map(|&x| f(x)).collect();
        Array::from_slice(&v, &[rows as i32, (D.rope_dim / 2) as i32])
    };
    (table(f32::cos), table(f32::sin))
}

/// Lazy: whether the bytes of rows `at` of `a` [N, ..] all are those of row 0 of `want`.
fn rows_equal(a: &Array, at: &[usize], want: &Array) -> Array {
    let bytes = |a: &Array| ops::view(&ops::reshape(a, &[a.shape()[0], -1]).unwrap(), Dtype::U8);
    let got = ops::take(&bytes(a).unwrap(), &index(at), 0).unwrap();
    let want = ops::slice(
        &bytes(want).unwrap(),
        &[0, 0],
        &[1, got.shape()[1]],
        &[1, 1],
    )
    .unwrap();
    ops::all(&ops::equal(&got, &want).unwrap(), &[0, 1], false).unwrap()
}

/// `call` on the rows `kinds` of [`KINDS`] (with their indices i32 [N]) for every N of `ns`: at every tile position a
/// random and a cancelling row, beside reversed, zero, large and non-finite rows, must have the bytes they have as the
/// first of nine rows beside zeros. Returns the digest of those two.
pub(crate) fn independent(
    what: &str,
    kinds: &Array,
    ns: impl Iterator<Item = usize>,
    call: &dyn Fn(&Array, &Array) -> Vec<Array>,
) -> String {
    let at = |kind: Row| KINDS.iter().position(|&k| k == kind).unwrap();
    let run = |kinds_at: &[usize]| {
        let i = index(kinds_at);
        call(&ops::take(kinds, &i, 0).unwrap(), &i)
    };
    let subjects = [at(Row::Random), at(Row::Cancel)];
    let beside = [Row::NonFinite, Row::Reverse, Row::Large, Row::Zero].map(at);
    let first = subjects.map(|s| {
        let mut v = [at(Row::Zero); 9];
        v[0] = s;
        run(&v)
    });
    eval(&first.iter().flatten().collect::<Vec<_>>()).unwrap();
    let differ = rows_equal(&first[0][0], &[0], &first[1][0]);
    assert_eq!(
        differ.to_vec::<bool>().unwrap(),
        [false],
        "{what}: the comparison is blind"
    );
    for n in ns {
        let (mut names, mut same) = (Vec::new(), Vec::new());
        for turn in 0..3 {
            let of = |r: usize| match (r + turn) % 3 {
                2 => beside[(r / 3 + n + turn) % beside.len()],
                s => subjects[s],
            };
            let layout: Vec<usize> = (0..n).map(of).collect();
            let out = run(&layout);
            for (s, want) in subjects.iter().zip(&first) {
                let at: Vec<usize> = (0..n).filter(|&r| layout[r] == *s).collect();
                for (i, (o, w)) in out.iter().zip(want).enumerate() {
                    names.push(format!(
                        "{what} output {i}: a row of kind {s} at one of {at:?} of {n}"
                    ));
                    same.push(rows_equal(o, &at, w));
                }
            }
        }
        eval(&same.iter().collect::<Vec<_>>()).unwrap();
        for (name, s) in names.iter().zip(&same) {
            assert_eq!(s.to_vec::<bool>().unwrap(), [true], "{name}: other bytes");
        }
    }
    let mut d = Sha256::new();
    for a in first.iter().flatten() {
        let row = ops::reshape(a, &[a.shape()[0], -1]).unwrap();
        let row = ops::slice(&row, &[0, 0], &[1, row.shape()[1]], &[1, 1]).unwrap();
        d.update(ops::view(&row, Dtype::U8).unwrap().to_vec::<u8>().unwrap());
    }
    hex::encode(d.finalize())
}

/// The stored outputs of operator `i` ([`Operator::all`]) at every N.
fn stores_independent(i: usize) {
    let _g = gpu_lock();
    let k = NativeProj::new(D).unwrap();
    let op = &Operator::all()[i];
    let (cos, sin) = angles(KINDS.len());
    let d = independent(op.name, &rows(op.columns), NATIVE_ROWS, &|x, rows| {
        let table = |t: &Array| ops::take(t, rows, 0).unwrap();
        op.call(&k, x, (&table(&cos), &table(&sin)))
    });
    println!("digest {}: {d}", op.name);
}

#[test]
fn wq_a_and_wkv_rows_are_independent() {
    stores_independent(0);
}

#[test]
fn wq_b_rows_are_independent() {
    stores_independent(1);
}

#[test]
fn wo_a_rows_are_independent() {
    stores_independent(2);
}

#[test]
fn wo_b_rows_are_independent() {
    stores_independent(3);
}

/// The unrounded sum of every part of product `i` ([`products`]).
fn parts_independent(i: usize, ns: impl Iterator<Item = usize>) {
    let _g = gpu_lock();
    let k = NativeProj::new(D).unwrap();
    let kernel = PARTS.build().unwrap();
    let p = products()[i];
    let w = p.weights();
    let d = independent(p.name, &rows(p.columns()), ns, &|x, _| {
        vec![p.parts(&k, &kernel, &k.pack(x).unwrap(), &w)]
    });
    println!("digest {} parts: {d}", p.name);
}

/// The two tile shapes with a part each, at the band's ends, on both sides of 16 rows and inside; every N in
/// [`every_part_is_independent`].
#[test]
fn wq_a_parts_are_independent() {
    parts_independent(0, [9, 16, 17, 32].into_iter());
}

#[test]
fn wq_b_parts_are_independent() {
    parts_independent(2, [9, 16, 17, 32].into_iter());
}

#[test]
fn wo_a_parts_are_independent() {
    parts_independent(3, [9, 16, 17, 32].into_iter());
}

#[test]
fn wo_b_parts_are_independent() {
    parts_independent(4, [9, 16, 17, 32].into_iter());
}

#[test]
#[ignore = "check-long: every part of every product at every N"]
fn every_part_is_independent() {
    for i in 0..products().len() {
        parts_independent(i, NATIVE_ROWS);
    }
}

const MXFP8: QuantSpec = QuantSpec {
    bits: 8,
    mode: QuantMode::Mxfp8,
    group_size: 32,
};

pub(super) fn proj(codes: &[u8], scales: &[u8], n: usize, k: usize) -> Proj {
    let words: Vec<u32> = codes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    Proj {
        weight: Array::from_slice(&words, &[n as i32, (k / 4) as i32]),
        scales: Array::from_slice(scales, &[n as i32, (k / 32) as i32]),
        spec: MXFP8,
    }
}

fn e8m0(s: u8) -> f64 {
    2f64.powi(i32::from(s) - 127)
}

/// Every pair of E4M3 codes (signed zeros and subnormals too, not the NaNs) at both ends of the scale range and in its
/// middle: a sum with one nonzero product is that product exactly, in the part that holds its column, and every other
/// part is +0.
#[test]
fn every_code_pair_is_exact() {
    let _g = gpu_lock();
    let k = NativeProj::new(D).unwrap();
    let kernel = PARTS.build().unwrap();
    // wq_b's shape has the outputs for all pairs eight times over, each at another column
    let p = products()[2];
    let Shape { outputs, k: kk, .. } = p.shape;
    let finite = |c: usize| if c & 127 == 127 { 0 } else { c as u8 };
    // row r of column c holds code 8 r + c mod 8, so eight neighbouring columns hold them all
    let x_code = |r: usize, c: usize| finite((8 * r + c % 8) & 255);
    let codes: Vec<u8> = (0..OPERAND_ROWS * kk)
        .map(|i| x_code(i / kk, i % kk))
        .collect();
    // output o has weight code o / 8 mod 256 alone, at a column of class o mod 8
    let column = |o: usize| (mix(o / 8) as usize % (kk / 8)) * 8 + o % 8;
    let mut w = vec![0u8; outputs * kk];
    for o in 0..outputs {
        w[o * kk + column(o)] = finite(o / 8 % 256);
    }
    for (xs, ws) in [(105u8, 41u8), (127, 127), (105, 246), (247, 104)] {
        let x = Operand {
            codes: Array::from_slice(&codes, &[OPERAND_ROWS as i32, kk as i32]),
            scales: Array::from_slice(
                &vec![xs; OPERAND_ROWS * kk / 32],
                &[OPERAND_ROWS as i32, (kk / 32) as i32],
            ),
            rows: OPERAND_ROWS,
        };
        let w = proj(&w, &vec![ws; outputs * kk / 32], outputs, kk);
        let parts = p.parts(&k, &kernel, &x, &w).to_vec::<f32>().unwrap();
        for (i, got) in parts.iter().enumerate() {
            let (r, ks, o) = (
                i / outputs / p.tile.ks,
                i / outputs % p.tile.ks,
                i % outputs,
            );
            let c = column(o);
            let want = if c / (kk / p.tile.ks) == ks {
                let (a, b) = (x_code(r, c), finite(o / 8 % 256));
                f64::from(e4m3(a)) * f64::from(e4m3(b)) * e8m0(xs) * e8m0(ws)
            } else {
                0.0
            };
            // from +0, a product of -0 leaves +0
            let want = 0.0 + want as f32;
            assert!(
                got.to_bits() == want.to_bits(),
                "scales {xs} {ws} row {r} part {ks} output {o}: {got:e}, expected {want:e}"
            );
        }
    }
}

/// The parts of every product against sums in f64, inside the bound of K fp32 additions, at both ends of the scale range
/// and in its middle; and production's stores against the same parts, added in order and rounded as the tiles
/// round: bf16, wq_b's RoPE by `leo_rope_rows`, wo_a's act_quant.
#[test]
fn sums_and_roundings() {
    let _g = gpu_lock();
    let k = NativeProj::new(D).unwrap();
    let pk = ProjKernels::new(D).unwrap();
    let kernel = PARTS.build().unwrap();
    let layout: Vec<usize> = (0..OPERAND_ROWS).map(|r| r % 3).collect();
    let (cos, sin) = angles(OPERAND_ROWS);
    for p in products() {
        let kk = p.shape.k;
        let (ks, n) = (p.tile.ks, p.shape.outputs);
        // the scale bytes moved to the least, 41, and to the largest, 246, on activations at the floor's 105
        for shift in [-81i32, 0, 117] {
            let mut w = p.weights();
            let scales: Vec<u8> = (w.scales.to_vec::<u8>().unwrap().iter())
                .map(|&s| (i32::from(s) + shift) as u8)
                .collect();
            w.scales = Array::from_slice(&scales, &w.scales.shape());
            let x = if shift == 0 {
                rows(p.columns())
            } else {
                let v: Vec<f32> = (0..3 * p.columns())
                    .map(|i| e4m3(code(i)) * 2f32.powi(-22))
                    .collect();
                Array::from_slice(&v, &[3, p.columns() as i32])
            };
            let x = ops::take(&x, &index(&layout), 0).unwrap();
            let packed = k.pack(&x).unwrap();
            let flat = p.parts(&k, &kernel, &packed, &w).to_vec::<f32>().unwrap();
            let what = format!("{} scales {shift:+}", p.name);
            // the first and the last two tiles, on three rows
            let host_x = floats(&x);
            let host_w = dequantized(&w, &scales, kk);
            // sums of the cancelling row that lost some of its small products: the order decides which
            let mut lost = 0;
            for r in 0..3 {
                for o in (0..64).chain(n - 64..n) {
                    let col = o / (n / p.shape.groups) * kk;
                    let xr = &host_x[r * p.columns() + col..][..kk];
                    let wr = &host_w[o % 64 * kk..][..kk];
                    let (mut total, mut exact) = (0f32, 0f64);
                    for q in 0..ks {
                        let part = q * (kk / ks)..(q + 1) * (kk / ks);
                        let (sum, abs) = part.fold((0f64, 0f64), |(sum, abs), c| {
                            let t = f64::from(xr[c]) * wr[c];
                            (sum + t, abs + t.abs())
                        });
                        let got = f64::from(flat[(r * ks + q) * n + o]);
                        assert!(
                            (got - sum).abs() <= abs * (kk / ks) as f64 * 2f64.powi(-24),
                            "{what} row {r} output {o} part {q}: {got:e}, exact {sum:e}"
                        );
                        total += got as f32;
                        exact += sum;
                    }
                    let cancels = shift == 0 && r == 1 && o % 64 >= 32;
                    lost += usize::from(cancels && f64::from(total) != exact);
                }
            }
            println!("{what}: {lost} cancelling sums inexact");
            assert!(
                shift != 0 || lost > 0,
                "{what}: no sum depends on the order"
            );
            let rounded: Vec<f32> = (0..OPERAND_ROWS * n)
                .map(|i| (0..ks).fold(0f32, |s, q| s + flat[(i / n * ks + q) * n + i % n]))
                .map(bf)
                .collect();
            let (got, want) = match p.name {
                "wq_a" => {
                    let (qa, _) = k.pair(&packed, &w, &products()[1].weights()).unwrap();
                    (floats(&qa), rounded)
                }
                "wkv" => {
                    let (_, kv) = k.pair(&packed, &products()[0].weights(), &w).unwrap();
                    (floats(&kv), rounded)
                }
                "wq_b" => {
                    let y = bf16_array(&rounded, &[OPERAND_ROWS as i32, n as i32]);
                    let want = pk.rope_rows(&y, &cos, &sin).unwrap();
                    let got = k.wqb_rope(&packed, &w, &cos, &sin).unwrap();
                    (floats(&got), floats(&want))
                }
                "wo_a" => (
                    read_operand(&k.woa(&packed, &w).unwrap()),
                    rounded.chunks(n).flat_map(act_quant).collect(),
                ),
                _ => (floats(&k.wo_b(&packed, &w).unwrap()), rounded),
            };
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert!(bits(&got) == bits(&want), "{what}: other roundings");
        }
    }
}

/// The f64 values of the first 64 rows of a matrix [n, k] of `scales`; [`weights`] repeats them.
pub(super) fn dequantized(p: &Proj, scales: &[u8], k: usize) -> Vec<f64> {
    let w = ops::slice(&p.weight, &[0, 0], &[64, (k / 4) as i32], &[1, 1]).unwrap();
    let codes = ops::view(&w, Dtype::U8).unwrap().to_vec::<u8>().unwrap();
    codes
        .iter()
        .enumerate()
        .map(|(i, &c)| f64::from(e4m3(c)) * e8m0(scales[i / 32]))
        .collect()
}

/// The values of an operand's 32 rows, a group at scale byte 255 as NaN.
pub(super) fn read_operand(o: &Operand) -> Vec<f32> {
    let (codes, scales) = (
        o.codes.to_vec::<u8>().unwrap(),
        o.scales.to_vec::<u8>().unwrap(),
    );
    codes
        .iter()
        .enumerate()
        .map(|(i, &c)| match scales[i / 32] {
            255 => f32::NAN,
            s => (f64::from(e4m3(c)) * e8m0(s)) as f32,
        })
        .collect()
}

/// The largest value of a group over the power of two below it: act_quant rounds 1.78125 and 1.8125 down to 1.75, and
/// the last two up to 2.
pub(super) const TOPS: [f32; 9] = [
    1.0, 1.125, 1.5, 1.75, 1.78125, 1.8125, 1.875, 1.9375, 1.9921875,
];

/// 32 bf16 values of at most `top`: ties of the grid, values that round to -0, a -0, random ones.
pub(super) fn edge_group(top: f32, seed: usize) -> Vec<f32> {
    let value = |i: usize| match i {
        0 => top,
        1..9 => top * ((16.5 + i as f32) / 32.0),
        9..12 => -top * 2f32.powi(-19 - i as i32),
        12 => -0.0,
        _ => top * (mix(seed + i) as f32 / 2f32.powi(31) - 1.0),
    };
    (0..32).map(|i| bf(value(i))).collect()
}

/// The pack keeps the value of every act_quant output bit for bit, the sign of a zero included: groups of every
/// magnitude that a finite bf16 can have, below the 1e-4 floor, at the range's end, with ties and values that round to
/// -0. A group with a NaN or an infinity, also one that act_quant itself rounds up to 2^128, reads as NaN, and only it. The
/// rows past N are code 0 at scale byte 127.
#[test]
fn pack_keeps_every_value() {
    let _g = gpu_lock();
    let k = NativeProj::new(D).unwrap();
    const COLUMNS: usize = 256 * 32;
    for n in [9, 32] {
        let mut x = Vec::with_capacity(n * COLUMNS);
        for r in 0..n {
            for g in 0..COLUMNS / 32 {
                // group maxima 2^-128 .. 2^127, times 1 to 2
                let top = 2f32.powi(g as i32 - 128) * TOPS[r % TOPS.len()];
                x.extend(act_quant(&edge_group(top, r * COLUMNS + g * 32)));
            }
        }
        // a NaN alone, an infinity alone
        x[COLUMNS + 5] = f32::NAN;
        x[2 * COLUMNS + 32 * 7 + 31] = f32::NEG_INFINITY;
        let packed = k
            .pack(&Array::from_slice(&x, &[n as i32, COLUMNS as i32]))
            .unwrap();
        let got = read_operand(&packed);
        let mut overflows = 0;
        for (g, (got, x)) in got.chunks(32).zip(x.chunks(32)).enumerate() {
            if x.iter().all(|v| v.is_finite()) {
                assert!(
                    got.iter().zip(x).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "N {n} group {g}: {got:?}, expected {x:?}"
                );
            } else {
                overflows += 1;
                assert!(got.iter().all(|v| v.is_nan()), "N {n} group {g}: {got:?}");
            }
        }
        assert!(overflows > 2, "no act_quant output of 2^128");
        let codes = packed.codes.to_vec::<u8>().unwrap();
        let scales = packed.scales.to_vec::<u8>().unwrap();
        assert!(codes[n * COLUMNS..].iter().all(|&c| c == 0));
        assert!(scales[n * COLUMNS / 32..].iter().all(|&s| s == 127));
    }
}

/// wo_a's operand past N, with one tile of rows and with two.
#[test]
fn wo_a_pads_its_operand() {
    let _g = gpu_lock();
    let k = NativeProj::new(D).unwrap();
    let p = products()[3];
    let w = p.weights();
    for n in [9, 16, 17, 31] {
        let x = ops::take(&rows(p.columns()), &index(&vec![0; n]), 0).unwrap();
        let y = k.woa(&k.pack(&x).unwrap(), &w).unwrap();
        let (codes, scales) = (
            y.codes.to_vec::<u8>().unwrap(),
            y.scales.to_vec::<u8>().unwrap(),
        );
        let outputs = p.shape.outputs;
        assert!(codes[..n * outputs].iter().any(|&c| c != 0));
        assert!(codes[n * outputs..].iter().all(|&c| c == 0), "N {n}: codes");
        assert!(
            scales[n * outputs / 32..].iter().all(|&s| s == 127),
            "N {n}: scales"
        );
    }
}

/// Wherever the tiles give a non-finite output, these do too, and only in that row: a NaN, an infinity, sums past
/// the bf16 range, and wo_a outputs that are finite in bf16 but round up to 2^128 in act_quant.
#[test]
fn non_finite_rows() {
    let _g = gpu_lock();
    let k = NativeProj::new(D).unwrap();
    let pk = ProjKernels::new(D).unwrap();
    let n = 12;
    let (cos, sin) = angles(n);
    let [wq_a, wkv, wq_b, wo_a, wo_b] = products();
    // rows 0, 4, 8: NaN; 1, 5, 9: infinity; 2, 6, 10: 2^127 everywhere; the others finite
    let spoil = |columns: usize| {
        let x = ops::take(&rows(columns), &index(&vec![0; n]), 0).unwrap();
        let mut x = floats(&x);
        for r in 0..n {
            let row = &mut x[r * columns..(r + 1) * columns];
            match r % 4 {
                0 => row[mix(r) as usize % columns] = f32::NAN,
                1 => row[mix(r) as usize % columns] = f32::INFINITY,
                2 => row.fill(2f32.powi(127)),
                _ => {}
            }
        }
        Array::from_slice(&x, &[n as i32, columns as i32])
    };
    let check = |what: &str, got: &Array, tiles: &Array| {
        let (got, tiles) = (floats(got), floats(tiles));
        let outputs = got.len() / n;
        for r in 0..n {
            let (g, t) = (
                &got[r * outputs..][..outputs],
                &tiles[r * outputs..][..outputs],
            );
            for (o, (g, t)) in g.iter().zip(t).enumerate() {
                assert!(
                    !g.is_finite() || t.is_finite(),
                    "{what} row {r} output {o}: {g}, the tiles' {t}"
                );
                assert!(
                    r % 4 != 3 || g.is_finite(),
                    "{what} row {r} output {o}: {g}"
                );
            }
            assert!(
                r % 4 == 3 || g.iter().any(|v| !v.is_finite()),
                "{what} row {r}: finite"
            );
        }
    };
    let (a, b) = (wq_a.weights(), wkv.weights());
    let x = spoil(D.dim);
    let (got, tiles) = (
        k.pair(&k.pack(&x).unwrap(), &a, &b).unwrap(),
        pk.pair(&x, &a, &b, true).unwrap(),
    );
    check("wq_a", &got.0, &tiles.0);
    check("wkv", &got.1, &tiles.1);
    let (x, w) = (spoil(D.q_lora), wq_b.weights());
    check(
        "wq_b",
        &k.wqb_rope(&k.pack(&x).unwrap(), &w, &cos, &sin).unwrap(),
        &pk.wqb_rope(&x, &w, &cos, &sin, true).unwrap(),
    );
    let tiles_output =
        |x: &Array, a: &Proj, b: &Proj| pk.wo_b(&pk.woa(x, a, true).unwrap(), b, true).unwrap();
    let (x, a, b) = (spoil(wo_a.columns()), wo_a.weights(), wo_b.weights());
    check(
        "wo_a + wo_b",
        &k.output(&k.pack(&x).unwrap(), &a, &b).unwrap(),
        &tiles_output(&x, &a, &b),
    );

    // wo_a sums of 1.9375 x 2^127, finite in bf16: act_quant rounds them up to 2^128
    let kk = wo_a.shape.k;
    let mut codes = vec![0u8; wo_a.shape.outputs * kk];
    for row in codes.chunks_mut(kk) {
        (row[0], row[40]) = (0x38, 0x38); // 1.0
    }
    let ones = proj(
        &codes,
        &vec![127; wo_a.shape.outputs * kk / 32],
        wo_a.shape.outputs,
        kk,
    );
    let mut x = vec![0f32; n * wo_a.columns()];
    for r in (0..n).filter(|r| r % 4 != 3) {
        x[r * wo_a.columns()] = 1.875 * 2f32.powi(127);
        x[r * wo_a.columns() + 40] = 2f32.powi(123);
    }
    let x = Array::from_slice(&x, &[n as i32, wo_a.columns() as i32]);
    let y = floats(&pk.woa(&x, &ones, true).unwrap());
    assert!(y[0].is_infinite(), "the tiles' wo_a: {}", y[0]);
    check(
        "wo_a's largest values",
        &k.output(&k.pack(&x).unwrap(), &ones, &b).unwrap(),
        &tiles_output(&x, &ones, &b),
    );
}

/// The products agree with the tiles to rounding on weights without a repeated row (those of the other tests repeat
/// every 64 rows): a wrong matrix, row, stride or template value gives O(1) errors.
#[test]
fn matches_the_tiles() {
    use crate::kernels::attn::tests::rel_l2;
    use crate::kernels::dspark_verify::proj::tests::rand_mx;
    let _g = gpu_lock();
    let k = NativeProj::new(D).unwrap();
    let pk = ProjKernels::new(D).unwrap();
    let mut rng = Rng(0x5eed_d309);
    let [wq_a, wkv, wq_b, wo_a, wo_b] =
        products().map(|p| rand_mx(&mut rng, p.shape.outputs, p.shape.k));
    for n in [9, 16, 17, 32] {
        let x = |columns: usize| {
            let v: Vec<f32> = (0..n * columns)
                .map(|i| mix(i + n) as f32 / 2f32.powi(31) - 1.0)
                .collect();
            Array::from_slice(&act_quant(&v), &[n as i32, columns as i32])
        };
        let (cos, sin) = angles(n);
        let (xa, xb, xo) = (x(D.dim), x(D.q_lora), x(D.heads * D.head_dim));
        let got = k.pair(&k.pack(&xa).unwrap(), &wq_a, &wkv).unwrap();
        let want = pk.pair(&xa, &wq_a, &wkv, true).unwrap();
        let yq = pk.woa(&xo, &wo_a, true).unwrap();
        for (what, got, want) in [
            ("wq_a", got.0, want.0),
            ("wkv", got.1, want.1),
            (
                "wq_b",
                k.wqb_rope(&k.pack(&xb).unwrap(), &wq_b, &cos, &sin)
                    .unwrap(),
                pk.wqb_rope(&xb, &wq_b, &cos, &sin, true).unwrap(),
            ),
            (
                "wo_a + wo_b",
                k.output(&k.pack(&xo).unwrap(), &wo_a, &wo_b).unwrap(),
                pk.wo_b(&yq, &wo_b, true).unwrap(),
            ),
        ] {
            let (got, want) = (floats(&got), floats(&want));
            let nonzero = want.iter().filter(|v| **v != 0.0).count();
            assert!(nonzero > want.len() / 2, "{what}: degenerate");
            let e = rel_l2(&got, &want);
            println!("N {n} {what}: rel L2 {e:.3e}");
            assert!(e < 2e-4, "N {n} {what}: rel L2 {e}");
        }
    }
}

// ---- the kernels that write operands ----

fn attn_kernels() -> VerifyAttnKernels {
    VerifyAttnKernels::new(D, REDUCED, WINDOW).unwrap()
}

/// Every N of a native call, and some of a solo block's. From the most rows down, so that the padding goes to buffers
/// that held codes.
fn producer_rows() -> impl Iterator<Item = usize> {
    NATIVE_ROWS.rev().chain([8, 2, 1])
}

/// The first `n` values along the first axis.
fn first(a: &Array, n: usize) -> Array {
    let mut stop = a.shape();
    stop[0] = n as i32;
    let ones = vec![1; stop.len()];
    ops::slice(a, &vec![0; stop.len()], &stop, &ones).unwrap()
}

/// `got` has the bytes of `want`, a pack: codes and scale bytes of all 32 rows.
pub(crate) fn same_operand(what: &str, got: &Operand, want: &Operand) {
    assert_eq!(got.rows, want.rows, "{what}: N");
    assert_bits(&format!("{what}: codes"), &got.codes, &want.codes);
    assert_bits(&format!("{what}: scale bytes"), &got.scales, &want.scales);
}

/// The mix's end against `leo_verify_mix_final_parts` and the pack, on the first `n` rows of `x`. Returns the normed
/// rows and the operand.
fn check_mix(
    k: &NativeProj,
    attn: &VerifyAttnKernels,
    x: &MixInputs,
    n: usize,
) -> (Array, Operand) {
    let (res, pre) = (first(&x.res, n), first(&x.pre, n));
    let want = attn.mix.mix(&res, &pre, x.weights(), None).unwrap();
    let packed = k.pack(&want.xq).unwrap();
    let ([pre, post, comb], xn, got) = k.mix(&attn.mix, &res, &pre, x.weights()).unwrap();
    eval(&[&packed.codes, &packed.scales, &got.codes, &got.scales]).unwrap();
    assert_bits(&format!("N {n} pre"), &pre, &want.pre);
    assert_bits(&format!("N {n} post"), &post, &want.post);
    assert_bits(&format!("N {n} comb"), &comb, &want.comb);
    assert_bits(&format!("N {n} x"), &xn, &want.x);
    same_operand(&format!("N {n} xq"), &got, &packed);
    (want.x, got)
}

/// `attn_mid`'s inputs: qa, kv, q_norm, kv_norm, cos, sin.
type Mid = [Array; 6];

/// `attn_mid` against `attn_mid_b` and the pack, on the first `n` rows of `x`. Returns qr and the operand.
fn check_mid(k: &NativeProj, attn: &VerifyAttnKernels, x: &Mid, n: usize) -> (Array, Operand) {
    let [qa, kv, q_norm, kv_norm, cos, sin] = x;
    let [qa, kv, cos, sin] = [qa, kv, cos, sin].map(|a| first(a, n));
    let (qr, qrq, rows) = attn
        .attn_mid(&qa, &kv, q_norm, kv_norm, &cos, &sin)
        .unwrap();
    let packed = k.pack(&qrq).unwrap();
    let (got_qr, got, got_rows) = k.mid(attn, &qa, &kv, q_norm, kv_norm, &cos, &sin).unwrap();
    eval(&[&packed.codes, &packed.scales, &got.codes, &got.scales]).unwrap();
    assert_bits(&format!("N {n} qr"), &got_qr, &qr);
    assert_bits(&format!("N {n} window rows"), &got_rows, &rows);
    same_operand(&format!("N {n} qrq"), &got, &packed);
    (qr, got)
}

/// The merge's inputs for 32 queries or fewer: PV, DEN, BMAX, sink, meta, cos, sin.
type Partials = [Array; 7];

/// The merge against `o_merge_bq` (`kernel`) and the pack, on the first `n` queries of `x`. Returns the operand.
fn check_merge(
    k: &NativeProj,
    kernel: &MetalKernel,
    x: &Partials,
    n: usize,
    nbmax: usize,
) -> Operand {
    let blocks = n * D.heads * nbmax;
    let [pv, den, bmax, sink, meta, cos, sin] = x;
    let (pv, den, bmax) = (
        first(pv, blocks * D.head_dim),
        first(den, blocks),
        first(bmax, blocks),
    );
    let [meta, cos, sin] = [meta, cos, sin].map(|a| first(a, n));
    let inputs = [&pv, &den, &bmax, sink, &meta, &cos, &sin];
    let spec = o_merge_spec(&D, n, nbmax).unwrap();
    let oq = spec.call(kernel, &inputs).unwrap().remove(0);
    let packed = k
        .pack(&ops::reshape(&oq, &[n as i32, -1]).unwrap())
        .unwrap();
    let got = k.merge(inputs, n, nbmax).unwrap();
    eval(&[&packed.codes, &packed.scales, &got.codes, &got.scales]).unwrap();
    same_operand(&format!("N {n} of {nbmax} blocks oq"), &got, &packed);
    got
}

/// `count` values in [-scale, scale).
fn uniforms(count: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|i| (mix(i + seed) as f32 / 2f32.powi(31) - 1.0) * scale)
        .collect()
}

#[test]
fn mix_writes_the_packs_codes() {
    let _g = gpu_lock();
    let (k, attn) = (NativeProj::new(D).unwrap(), attn_kernels());
    let x = MixInputs::new(&mut Rng(0x5eed_d311), OPERAND_ROWS);
    for n in producer_rows() {
        check_mix(&k, &attn, &x, n);
    }
}

#[test]
fn mid_writes_the_packs_codes() {
    let _g = gpu_lock();
    let (k, attn) = (NativeProj::new(D).unwrap(), attn_kernels());
    let (qa, kv) = (D.q_lora, D.head_dim);
    let (cos, sin) = angles(OPERAND_ROWS);
    let x = [
        bf_array(&uniforms(OPERAND_ROWS * qa, 1, 3.0), &[OPERAND_ROWS, qa]),
        bf_array(&uniforms(OPERAND_ROWS * kv, 2, 3.0), &[OPERAND_ROWS, kv]),
        bf_array(&uniforms(qa, 3, 1.5), &[qa]),
        bf_array(&uniforms(kv, 4, 1.5), &[kv]),
        cos,
        sin,
    ];
    for n in producer_rows() {
        check_mid(&k, &attn, &x, n);
    }
}

/// With one key block and with up to ten, a query's own number of them below that.
#[test]
fn merge_writes_the_packs_codes() {
    let _g = gpu_lock();
    let (k, kernel) = (NativeProj::new(D).unwrap(), O_MERGE.build().unwrap());
    for nbmax in [1, 10] {
        let blocks = OPERAND_ROWS * D.heads * nbmax;
        let den: Vec<f32> = uniforms(blocks, 6, 0.5).iter().map(|v| v + 1.0).collect();
        let meta: Vec<i32> = (0..OPERAND_ROWS)
            .flat_map(|r| [0, 0, 0, 0, 1 + r % nbmax, 0, 0, nbmax].map(|v| v as i32))
            .collect();
        let (cos, sin) = angles(OPERAND_ROWS);
        let x = [
            f32_array(
                &uniforms(blocks * D.head_dim, 5, 2.0),
                &[blocks * D.head_dim],
            ),
            f32_array(&den, &[blocks]),
            f32_array(&uniforms(blocks, 7, 3.0), &[blocks]),
            f32_array(&uniforms(D.heads, 8, 2.0), &[D.heads]),
            Array::from_slice(&meta, &[OPERAND_ROWS as i32, 8]),
            cos,
            sin,
        ];
        for n in producer_rows() {
            check_merge(&k, &kernel, &x, n, nbmax);
        }
    }
}

/// What the edge values have to reach, or the byte tests could not tell another store from the pack's.
const CASES: [&str; 7] = [
    "a scale below act_quant's own, so other codes than its own",
    "code 0x80",
    "the 1e-4 floor",
    "a NaN that act_quant's clamp makes finite",
    "scale byte 255 for a NaN",
    "scale byte 255 for an infinity",
    "scale byte 255 for finite values",
];

/// Groups that show each of [`CASES`].
type Reached = [usize; CASES.len()];

/// Adds to `n` the groups of the operand `o` that `real` takes; `x`: the values before act_quant.
fn count_reached(n: &mut Reached, x: &[f32], o: &Operand, real: impl Fn(usize) -> bool) {
    let codes = o.codes.to_vec::<u8>().unwrap();
    let scales = o.scales.to_vec::<u8>().unwrap();
    for (g, x) in x.chunks(32).enumerate().filter(|(g, _)| real(*g)) {
        let (codes, scale) = (&codes[g * 32..][..32], u32::from(scales[g]));
        let max = x.iter().fold(1e-4f32, |m, v| m.max(v.abs()));
        let b = (max * (1.0 / 448.0)).to_bits();
        let own = (b >> 23) + u32::from(b & 0x7F_FFFF != 0);
        let nan = x.iter().any(|v| v.is_nan());
        let infinite = x.iter().any(|v| v.is_infinite());
        let shown = [
            scale + 1 == own,
            codes.contains(&0x80),
            max == 1e-4 && scale == own && codes.iter().any(|c| c & 127 != 0),
            scale != 255 && nan,
            scale == 255 && nan && !infinite,
            scale == 255 && infinite && !nan,
            scale == 255 && !infinite && !nan,
        ];
        for (n, shown) in n.iter_mut().zip(shown) {
            *n += usize::from(shown);
        }
    }
}

fn all_reached(what: &str, n: Reached) {
    println!("{what}: {n:?} groups of {CASES:?}");
    for (n, case) in n.iter().zip(CASES) {
        assert!(*n > 0, "{what}: no group has {case}");
    }
}

/// [`edge_group`]s of every magnitude times each of [`TOPS`], then a NaN alone, a NaN beside values near the range's end
/// (act_quant takes it past 2^128) and an infinity of either sign alone; zeros up to a multiple of `columns`.
fn edge_values(columns: usize) -> Vec<f32> {
    let tops = (-128..128).flat_map(|e| TOPS.map(|t| 2f32.powi(e) * t));
    let mut x: Vec<f32> = (tops.enumerate())
        .flat_map(|(g, top)| edge_group(top, 32 * g))
        .collect();
    for (top, at, v) in [
        (1.0, 5, f32::NAN),
        (1.875 * 2f32.powi(127), 6, f32::NAN),
        (1.0, 31, f32::INFINITY),
        (1.0, 0, f32::NEG_INFINITY),
    ] {
        let mut group = edge_group(top, at);
        group[at] = v;
        x.extend(group);
    }
    x.resize(x.len().next_multiple_of(columns), 0.0);
    x
}

/// `rows` rows of 1 and -1, the first all 1: their root mean square is 1, so a norm gives its weights with these signs.
fn signs(rows: usize, columns: usize) -> Vec<f32> {
    (0..rows * columns)
        .map(|i| {
            if i < columns || mix(i) & 1 == 0 {
                1.0
            } else {
                -1.0
            }
        })
        .collect()
}

const EDGE_ROWS: usize = 9;

/// The edge values as the norm weights of rows that have the root mean square 1.
#[test]
fn mix_keeps_edge_values() {
    let _g = gpu_lock();
    let (k, attn) = (NativeProj::new(D).unwrap(), attn_kernels());
    let hc = REDUCED.hc;
    let mut x = MixInputs::new(&mut Rng(0x5eed_d312), EDGE_ROWS);
    // the first stream alone
    let mut res = Vec::with_capacity(EDGE_ROWS * hc * D.dim);
    for row in signs(EDGE_ROWS, D.dim).chunks(D.dim) {
        res.extend_from_slice(row);
        res.resize(res.len() + (hc - 1) * D.dim, 0.0);
    }
    x.res = bf_array(&res, &[EDGE_ROWS, hc * D.dim]);
    let pre: Vec<f32> = (0..EDGE_ROWS * hc)
        .map(|i| f32::from(i % hc == 0))
        .collect();
    x.pre = f32_array(&pre, &[EDGE_ROWS, hc]);
    let mut n = Reached::default();
    for norm in edge_values(D.dim).chunks(D.dim) {
        x.norm = bf_array(norm, &[D.dim]);
        let (xn, o) = check_mix(&k, &attn, &x, EDGE_ROWS);
        count_reached(&mut n, &floats(&xn), &o, |_| true);
    }
    all_reached("mix", n);
}

#[test]
fn mid_keeps_edge_values() {
    let _g = gpu_lock();
    let (k, attn) = (NativeProj::new(D).unwrap(), attn_kernels());
    let kv = D.head_dim;
    let (cos, sin) = angles(EDGE_ROWS);
    let mut x = [
        bf_array(&signs(EDGE_ROWS, D.q_lora), &[EDGE_ROWS, D.q_lora]),
        bf_array(&uniforms(EDGE_ROWS * kv, 2, 3.0), &[EDGE_ROWS, kv]),
        bf_array(&vec![1.0; D.q_lora], &[D.q_lora]),
        bf_array(&uniforms(kv, 4, 1.5), &[kv]),
        cos,
        sin,
    ];
    let mut n = Reached::default();
    for norm in edge_values(D.q_lora).chunks(D.q_lora) {
        x[2] = bf_array(norm, &[D.q_lora]);
        let (qr, o) = check_mid(&k, &attn, &x, EDGE_ROWS);
        count_reached(&mut n, &floats(&qr), &o, |_| true);
    }
    all_reached("attn_mid", n);
}

/// One key block of weight 1 without a sink and RoPE by nothing: the output is PV. Every edge value is in the part of a
/// head that RoPE leaves alone, some in the rest too, where 0 times a pair's infinity adds NaNs.
#[test]
fn merge_keeps_edge_values() {
    let _g = gpu_lock();
    let (k, kernel) = (NativeProj::new(D).unwrap(), O_MERGE.build().unwrap());
    let (blocks, half) = (EDGE_ROWS * D.heads, D.rope_dim / 2);
    let (len, kept) = (blocks * D.head_dim, D.head_dim - D.rope_dim);
    let edge = edge_values(32);
    assert!(edge.len() <= blocks * kept, "{} edge values", edge.len());
    let mut values = edge.iter().cycle();
    let mut rotated = edge.iter().cycle();
    let mut pv: Vec<f32> = Vec::with_capacity(len);
    for _ in 0..blocks {
        pv.extend(values.by_ref().take(kept));
        pv.extend(rotated.by_ref().take(D.rope_dim));
    }
    let x = [
        f32_array(&pv, &[len]),
        f32_array(&vec![1.0; blocks], &[blocks]),
        f32_array(&vec![0.0; blocks], &[blocks]),
        f32_array(&[f32::NEG_INFINITY; D.heads], &[D.heads]),
        Array::from_slice(
            &[0, 0, 0, 0, 1, 0, 0, 1].repeat(EDGE_ROWS),
            &[EDGE_ROWS as i32, 8],
        ),
        f32_array(&vec![1.0; EDGE_ROWS * half], &[EDGE_ROWS, half]),
        f32_array(&vec![0.0; EDGE_ROWS * half], &[EDGE_ROWS, half]),
    ];
    let o = check_merge(&k, &kernel, &x, EDGE_ROWS, 1);
    let mut n = Reached::default();
    count_reached(&mut n, &pv, &o, |g| g * 32 % D.head_dim < kept);
    all_reached("merge", n);
}

/// A call of any N and any number of key blocks runs the same pipelines, so the load step (`served`) has them from one
/// call: the same template constants, and the same inputs in the constant address space (those of fewer than 8 values).
#[test]
fn producers_have_one_pipeline_each() {
    let of = |r: usize, nbmax: usize| {
        [
            mix_spec(&REDUCED, r),
            mid_spec(&D, r),
            merge_spec(&D, r, nbmax),
        ]
        .map(|spec| {
            let spec = spec.unwrap();
            let inputs: Vec<_> = (spec.inputs.iter())
                .map(|(shape, dt)| (*dt, shape.iter().product::<i32>() < 8))
                .collect();
            (spec.template, inputs)
        })
    };
    for r in 1..=OPERAND_ROWS {
        for nbmax in 1..=10 {
            assert_eq!(of(r, nbmax), of(1, 1), "N {r}, {nbmax} blocks");
        }
    }
}
// ---- the start-up check ----

/// The fixture passes and repeats its digest; its comparison fails on outputs that depend on a row's place.
#[test]
fn fixture_passes_and_repeats() {
    let _g = gpu_lock();
    let k = NativeProj::new(D).unwrap();
    let t = std::time::Instant::now();
    let first = fixture(&k).unwrap();
    let cold = t.elapsed();
    let t = std::time::Instant::now();
    assert_eq!(fixture(&k).unwrap(), first);
    println!(
        "digest fixture: {} ({cold:.0?}, then {:.0?})",
        hex::encode(first),
        t.elapsed()
    );
    let place = |_: &Array, kinds: &Array| {
        let n = kinds.shape()[0] as usize;
        Ok(vec![index(&(0..n).collect::<Vec<_>>())])
    };
    let calls = [(9, &[Row::Random, Row::Cancel][..])];
    assert!(same_rows("place", &rows(256), &calls, &mut Sha256::new(), place).is_err());
}

/// The scan counts exactly the groups outside the limits, wherever they are.
#[test]
fn weights_scan_counts_bad_groups() {
    let _g = gpu_lock();
    let scan = Weights::new().unwrap();
    // 35 groups: the last threadgroup is short
    let (n, k) = (7, 160);
    let count = |codes: &[u8], scales: &[u8]| -> u32 {
        let bad = scan.bad(&proj(codes, scales, n, k)).unwrap();
        bad.to_vec::<u32>().unwrap().iter().sum()
    };
    let codes: Vec<u8> = (0..n * k)
        .map(|i| code(i) | 1)
        .map(|c| if c & 127 == 127 { c - 2 } else { c })
        .collect();
    let scales: Vec<u8> = (0..n * k / 32).map(|g| [41, 127, 246][g % 3]).collect();
    assert_eq!(count(&codes, &scales), 0);
    for g in [0, 17, 31, 32, 34] {
        for c in [0x7F, 0xFF] {
            let mut w = codes.clone();
            w[g * 32 + g % 32] = c;
            assert_eq!(count(&w, &scales), 1, "group {g} code {c:#x}");
        }
        for s in [0, 1, 40, 247, 255] {
            let mut sc = scales.clone();
            sc[g] = s;
            assert_eq!(count(&codes, &sc), 1, "group {g} scale {s}");
            // of these only byte 0 is taken, for a group of zeros
            let mut w = codes.clone();
            w[g * 32..][..32].fill(0x80);
            assert_eq!(
                count(&w, &sc),
                u32::from(s != 0),
                "group {g} of zeros, scale {s}"
            );
        }
    }
    let mut all = codes.clone();
    all.fill(0x7F);
    assert_eq!(count(&all, &scales), 35);
}

#[test]
fn other_machines_are_not_pinned() {
    assert!(pinned("Apple M5 Ultra", "26C62").is_ok());
    for (gpu, build) in [
        ("Apple M5 Ultra", "26D1"),
        ("Apple M5 Max", "26C62"),
        ("", ""),
    ] {
        assert!(pinned(gpu, build).is_err(), "{gpu} {build}");
    }
}

/// The byte tests passed for these sources and tiles.
#[test]
fn sources_are_qualified() {
    let mut d = Sha256::new();
    for def in [&PACK, &SUMS, &WQB_ROPE, &WOA_QUANT] {
        d.update(def.source.1);
        d.update(def.header.unwrap().1);
    }
    d.update(format!("{:?}", [PAIR, WQB, WOA, WOB]));
    assert_eq!(
        hex::encode(d.finalize()),
        "d00e1f8afbddfb6fd8a9d528b8ac8966d4d29ff984e04c5fea754c2bed6ecd3d",
        "the kernels of kernels/leo/native_proj or their tiles changed. Pass every test of \
         kernels::dspark_verify::native on both hosts, the ignored ones too, with equal digests (docs/kernels.md, \
         \"Dense projections on the tensor unit\"), then set this hash."
    );
}

/// This rank beside a peer whose words are given.
struct Pair {
    rank: usize,
    peer: Vec<i32>,
}

impl leo_tp::Collective for Pair {
    fn rank(&self) -> usize {
        self.rank
    }
    fn size(&self) -> usize {
        2
    }
    fn all_gather(&self, x: &Array) -> Result<Array> {
        let peer = Array::from_slice(&self.peer, &x.shape());
        let both = if self.rank == 0 {
            [x, &peer]
        } else {
            [&peer, x]
        };
        ops::concatenate(&both, 0)
    }
    fn sum_partial(&self, _: &Array) -> Result<Array> {
        unreachable!()
    }
    fn all_sum(&self, _: &Array) -> Result<Array> {
        unreachable!()
    }
    fn window(&self) -> leo_tp::WindowCtx {
        unreachable!()
    }
    fn check(&self) -> Result<()> {
        Ok(())
    }
}

/// Both ranks take the same side whatever either found: a rank that failed, or that has another digest, turns the new
/// kernels off on both.
#[test]
fn ranks_agree() {
    let _g = gpu_lock();
    let (a, b) = ([7u8; 32], [8u8; 32]);
    for (mine, theirs, on) in [
        (Some(a), Some(a), true),
        (Some(a), Some(b), false),
        (Some(a), None, false),
        (None, Some(a), false),
        (None, None, false),
    ] {
        for rank in 0..2 {
            // what each of the two ranks sees
            for (me, peer) in [(mine, theirs), (theirs, mine)] {
                let comm = Pair {
                    rank,
                    peer: words(peer).to_vec(),
                };
                let why = disagreement(&comm, me).unwrap();
                assert_eq!(why.is_none(), on, "{me:?} beside {peer:?}: {why:?}");
            }
        }
    }
}

/// 200 fixtures while another thread keeps the GPU busy.
#[test]
#[ignore = "check-long: 200 repeats of the start-up fixture under other GPU load"]
fn fixture_repeats_under_load() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let _g = gpu_lock();
    let k = NativeProj::new(D).unwrap();
    let first = fixture(&k).unwrap();
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        let load = s.spawn(|| {
            let mut turns = 0u32;
            while !stop.load(Ordering::Relaxed) {
                let a = ops::zeros(&[2048, 2048], Dtype::F32).unwrap();
                let b = (0..8).fold(a.clone(), |x, _| ops::matmul(&x, &a).unwrap());
                eval(&[&b]).unwrap();
                turns += 1;
            }
            turns
        });
        let same = (0..200).all(|_| fixture(&k).is_ok_and(|d| d == first));
        stop.store(true, Ordering::Relaxed);
        let turns = load.join().unwrap();
        assert!(same, "a repeat differs");
        assert!(turns > 0, "no other load");
        println!(
            "digest fixture: {} ({turns} loads beside)",
            hex::encode(first)
        );
    });
}

/// Runs the projections and the head of `m`'s ragged verifies of [`NATIVE_ROWS`] rows on the tensor unit, on a qualified
/// machine or not, until it drops.
pub(crate) struct On<'a>(&'a crate::Model);

impl<'a> On<'a> {
    pub fn new(m: &'a crate::Model) -> Self {
        let mut g = crate::dspark::verify::kernels(m).unwrap();
        let native = NativeProj::new(g.2.attn.dims).unwrap();
        g.2.native = Some(native);
        g.2.native_head = Some(NativeHead::new().unwrap());
        Self(m)
    }

    /// Whether solo blocks run on it too, at every row count: what a batched stream's rows compare with.
    pub fn solo(&self, on: bool) {
        crate::dspark::verify::kernels(self.0)
            .unwrap()
            .2
            .solo_native = on;
    }
}

impl Drop for On<'_> {
    fn drop(&mut self) {
        if let Ok(mut g) = crate::dspark::verify::kernels(self.0) {
            (g.2.native, g.2.native_head, g.2.solo_native) = (None, None, false);
        }
    }
}
