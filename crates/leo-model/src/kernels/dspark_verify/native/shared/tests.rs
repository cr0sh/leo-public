//! The byte tests that qualify the shared expert on the tensor unit, as `native::tests` does the projections, and what
//! only this operator has: two tile sets that must agree, unrounded sums, and an `up` that ends in SwiGLU and act_quant.
//! `--nocapture` prints a digest per test, the same on every host.

use half::bf16;
use leo_mlx::MetalKernel;
use leo_mlx::test::gpu_lock;

use super::super::qualify::{code, e4m3, mix};
use super::super::tests::{
    PARTS, Product, TOPS, dequantized, edge_group, independent, index, proj, read_operand,
};
use super::super::{NATIVE_ROWS, OPERAND_ROWS, PACK, Shape};
use super::*;
use crate::dspark::verify::tests::assert_bits;
use crate::kernels::attn::tests::{REDUCED_TP2, Rng, act_quant, bf, floats, rel_l2};
use crate::kernels::dspark_verify::proj::tests::rand_mx;
use crate::kernels::ffn::tests::reduced_dims;
use crate::kernels::moe_grouped::{
    SHARED_DOWN, SHARED_UP, Shared, plan_spec, shared_down_spec, shared_up_spec,
};

const DIM: usize = 5120;
/// One rank's expert neurons on one of two ranks.
const INTER: usize = 1152;

/// The kernels and the small inputs of a call.
struct Kernels {
    native: NativeProj,
    parts: MetalKernel,
    limit: Array,
    counts: Array,
}

impl Kernels {
    fn new() -> Self {
        Self::with_limit(LIMIT)
    }

    fn with_limit(limit: f32) -> Self {
        Self {
            native: NativeProj::new(REDUCED_TP2).unwrap(),
            parts: PARTS.build().unwrap(),
            limit: Array::from_slice(&[limit], &[1]),
            counts: Array::from_slice(&[0i32; 2], &[2]),
        }
    }

    fn pack(&self, x: &Array) -> Operand {
        self.native.pack(x).unwrap()
    }

    fn up(&self, t: &Tile, x: &Operand, [w1, w3]: &[Proj; 2]) -> Operand {
        let w = [w1.into(), w3.into()];
        (self.native)
            .shared_up_on(t, x, w, &self.limit, &self.counts)
            .unwrap()
    }

    /// Unrounded, f32 [N, dim].
    fn down(&self, t: &Tile, x: &Operand, w2: &Proj) -> Array {
        let sd = self.native.shared_down_on(t, x, w2.into()).unwrap();
        ops::reshape(&sd, &[x.rows as i32, -1]).unwrap()
    }

    /// The parts f32 [N, KS, outputs] of the product with `w`.
    fn parts(&self, t: &Tile, x: &Operand, w: &Proj) -> Array {
        let (outputs, k) = TILES[1].covers("a matrix", w).unwrap();
        let product = Product {
            name: "the shared expert",
            shape: Shape {
                outputs,
                k,
                groups: 1,
            },
            tile: *t,
        };
        product.parts(&self.native, &self.parts, x, w)
    }
}

// ---- a row's bits depend on nothing but the row ----

/// What `up` writes, at every N: each on the tiles of its N, so that calls of 9 to 16 rows are compared with calls of 17 to
/// 32.
#[test]
fn up_rows_are_independent() {
    let _g = gpu_lock();
    let k = Kernels::new();
    let w = up_weights(DIM, INTER).unwrap();
    let d = independent("shared up", &rows(DIM), NATIVE_ROWS, &|x, _| {
        let x = k.pack(x);
        stored(k.up(tile_of(x.rows), &x, &w)).unwrap()
    });
    println!("digest shared up: {d}");
}

/// The unrounded sums of `down`, at every N.
#[test]
fn down_rows_are_independent() {
    let _g = gpu_lock();
    let k = Kernels::new();
    let w = weights(DIM, INTER).unwrap();
    let d = independent("shared down", &rows(INTER), NATIVE_ROWS, &|x, _| {
        let x = k.pack(x);
        vec![k.down(tile_of(x.rows), &x, &w)]
    });
    println!("digest shared down: {d}");
}

fn parts_independent(ns: impl Iterator<Item = usize> + Clone) {
    let _g = gpu_lock();
    let k = Kernels::new();
    let [w1, w3] = up_weights(DIM, INTER).unwrap();
    let w2 = weights(DIM, INTER).unwrap();
    for (what, columns, w) in [("w1", DIM, &w1), ("w3", DIM, &w3), ("w2", INTER, &w2)] {
        let d = independent(what, &rows(columns), ns.clone(), &|x, _| {
            let x = k.pack(x);
            vec![k.parts(tile_of(x.rows), &x, w)]
        });
        println!("digest shared {what} parts: {d}");
    }
}

#[test]
fn parts_are_independent() {
    parts_independent([9, 16, 17, 32].into_iter());
}

#[test]
#[ignore = "check-long: every part of the shared expert's products at every N"]
fn every_part_is_independent() {
    parts_independent(NATIVE_ROWS);
}

/// Both tile sets on the same rows, 32 different ones and their first N, on the fixture's weights and on weights without a
/// repeated row: every part, `up`'s operand with its padding, and `down`'s sums.
fn tile_sets_agree(ns: impl Iterator<Item = usize>) {
    let _g = gpu_lock();
    let k = Kernels::new();
    let mut rng = Rng(0x5eed_54a1);
    let all = |columns: usize, scale: f32| {
        let mut x = floats(&rows(columns));
        for r in x.len() / columns..OPERAND_ROWS {
            let v: Vec<f32> = (0..columns)
                .map(|j| (mix(r * columns + j) as f32 / 2f32.powi(31) - 1.0) * scale)
                .collect();
            x.extend(act_quant(&v));
        }
        Array::from_slice(&x, &[OPERAND_ROWS as i32, columns as i32])
    };
    let (xu, xd) = (all(DIM, SMALL), all(INTER, 8.0));
    let sets = [
        (
            up_weights(DIM, INTER).unwrap(),
            weights(DIM, INTER).unwrap(),
        ),
        (
            [0; 2].map(|_| rand_mx(&mut rng, INTER, DIM)),
            rand_mx(&mut rng, DIM, INTER),
        ),
    ];
    for n in ns {
        let of = |x: &Array| {
            let x = ops::slice(x, &[0, 0], &[n as i32, x.shape()[1]], &[1, 1]).unwrap();
            k.pack(&x)
        };
        let (xu, xd) = (of(&xu), of(&xd));
        for (i, (up, w2)) in sets.iter().enumerate() {
            let what = format!("N {n} weights {i}");
            let run = |t: &Tile| {
                let y = k.up(t, &xu, up);
                [
                    k.parts(t, &xu, &up[0]),
                    k.parts(t, &xu, &up[1]),
                    k.parts(t, &xd, w2),
                    y.codes,
                    y.scales,
                    k.down(t, &xd, w2),
                ]
            };
            let [few, many] = [&TILES[0], &TILES[1]].map(run);
            eval(&few.iter().chain(&many).collect::<Vec<_>>()).unwrap();
            let names = ["w1", "w3", "w2", "codes", "scale bytes", "sums"];
            for (name, (few, many)) in names.iter().zip(few.iter().zip(&many)) {
                assert_bits(&format!("{what} {name}"), few, many);
            }
        }
    }
}

/// Activations of this size give sums of the size of the SwiGLU's limit on [`rand_mx`]'s weights.
const SMALL: f32 = 0.15;

#[test]
fn both_tile_sets_give_the_same_bits() {
    tile_sets_agree([9, 12, 16, 17, 24, 32].into_iter());
}

#[test]
#[ignore = "check-long: both tile sets of the shared expert at every N"]
fn both_tile_sets_give_the_same_bits_at_every_n() {
    tile_sets_agree(NATIVE_ROWS);
}

// ---- values ----

/// The parts `flat` [N, KS, outputs] against sums in f64, inside the bound of their fp32 additions, for the first three
/// rows of `x` and the first and last outputs. Returns how many sums of row 1 with a [`weights`] row that cancels lost
/// some of their small products: the order decides which. `w` repeats every 64 rows, `cancels` tells which of them do.
fn check_parts(
    what: &str,
    flat: &[f32],
    x: &[f32],
    w: &Proj,
    ks: usize,
    cancels: impl Fn(usize) -> bool,
) -> usize {
    let (n, k) = TILES[1].covers("a matrix", w).unwrap();
    let host = dequantized(w, &w.scales.to_vec::<u8>().unwrap(), k);
    let mut lost = 0;
    for r in 0..3 {
        for o in (0..64).chain(n - 64..n) {
            let (xr, wr) = (&x[r * k..][..k], &host[o % 64 * k..][..k]);
            let (mut total, mut exact) = (0f32, 0f64);
            for q in 0..ks {
                let part = q * (k / ks)..(q + 1) * (k / ks);
                let (sum, abs) = part.fold((0f64, 0f64), |(sum, abs), c| {
                    let t = f64::from(xr[c]) * wr[c];
                    (sum + t, abs + t.abs())
                });
                let got = f64::from(flat[(r * ks + q) * n + o]);
                assert!(
                    (got - sum).abs() <= abs * (k / ks) as f64 * 2f64.powi(-24),
                    "{what} row {r} output {o} part {q}: {got:e}, exact {sum:e}"
                );
                total += got as f32;
                exact += sum;
            }
            lost += usize::from(r == 1 && cancels(o % 64) && f64::from(total) != exact);
        }
    }
    lost
}

/// The parts added in order: f32 [N, outputs].
fn totals(flat: &[f32], ks: usize, n: usize) -> Vec<f32> {
    let rows = flat.len() / ks / n;
    (0..rows * n)
        .map(|i| (0..ks).fold(0f32, |s, q| s + flat[(i / n * ks + q) * n + i % n]))
        .collect()
}

/// What `up` writes for the sums `gate` and `up`: the kernel's steps in f64, where only the exponential and three fp32
/// roundings can move a bf16 rounding. Each value within that error: (the nearest, the least, the largest).
fn swiglu(gate: f32, up: f32, limit: f32) -> [f32; 3] {
    let (mut g, mut u) = (bf(gate), bf(up));
    if limit > 0.0 {
        // Metal's min, max and clamp return the operand that is a number
        (g, u) = (g.min(limit), u.max(-limit).min(limit));
    }
    let (g, u) = (f64::from(g), f64::from(u));
    // fp32's exponential overflows, and the quotient is then a zero
    let e = f64::from((-g).exp() as f32);
    let v = g / (1.0 + e) * u;
    [0.0, -1.0, 1.0].map(|s| bf((v * (1.0 + s * 2f64.powi(-20))) as f32))
}

/// `up`'s operand `got` [32, inter] against act_quant of [`swiglu`] of the sums. A group with a value that is not finite,
/// before or after act_quant, is NaN throughout. Returns how many values had more than one right answer.
fn check_up(what: &str, got: &[f32], gate: &[f32], up: &[f32], limit: f32) -> usize {
    let mut unsure = 0;
    for (g, ((got, gate), up)) in (got.chunks(32))
        .zip(gate.chunks(32))
        .zip(up.chunks(32))
        .enumerate()
    {
        let v: Vec<[f32; 3]> = (gate.iter().zip(up))
            .map(|(&g, &u)| swiglu(g, u, limit))
            .collect();
        let want: [Vec<f32>; 3] = std::array::from_fn(|i| {
            let v: Vec<f32> = v.iter().map(|v| v[i]).collect();
            let q = act_quant(&v);
            match v.iter().chain(&q).all(|v| v.is_finite()) {
                true => q,
                false => vec![f32::NAN; 32],
            }
        });
        for (i, got) in got.iter().enumerate() {
            let same = |w: &Vec<f32>| {
                let w = w[i];
                // a subnormal value may be flushed, and then its zero loses the sign
                w.to_bits() == got.to_bits()
                    || w.is_nan() && got.is_nan()
                    || w == 0.0 && *got == 0.0 && v[i][0].abs() < f32::MIN_POSITIVE
            };
            assert!(
                want.iter().any(same),
                "{what} row {} output {}: {got:e} of gate {:e}, up {:e}; {:e}",
                g / (INTER / 32),
                g % (INTER / 32) * 32 + i,
                gate[i],
                up[i],
                want[0][i]
            );
            unsure += usize::from(!want.iter().all(same));
        }
    }
    unsure
}

/// The parts against sums in f64 at both ends of the scale range and in its middle; the stores against the same parts,
/// added in order and rounded once: `down`'s in fp32, `up`'s through the epilogue. Both tile sets.
#[test]
fn sums_and_roundings() {
    let _g = gpu_lock();
    let k = Kernels::new();
    let moved = |w: Proj, by: i32| {
        let s: Vec<u8> = (w.scales.to_vec::<u8>().unwrap().iter())
            .map(|&s| (i32::from(s) + by) as u8)
            .collect();
        Proj {
            scales: Array::from_slice(&s, &w.scales.shape()),
            ..w
        }
    };
    for shift in [-81i32, 0, 117] {
        // nine rows: a random one, one that cancels, the first in reverse, and again; at the ends of the scale range random
        // ones at the least scale of an activation, 2^-22
        let x = |columns: usize| {
            if shift == 0 {
                let at: Vec<usize> = (0..9).map(|r| r % 3).collect();
                return ops::take(&rows(columns), &index(&at), 0).unwrap();
            }
            let v: Vec<f32> = (0..9 * columns)
                .map(|i| e4m3(code(i % (3 * columns))) * 2f32.powi(-22))
                .collect();
            Array::from_slice(&v, &[9, columns as i32])
        };
        let up = match shift {
            0 => up_weights(DIM, INTER).unwrap(),
            _ => [0; 2].map(|_| moved(weights(INTER, DIM).unwrap(), shift)),
        };
        let w2 = moved(weights(DIM, INTER).unwrap(), shift);
        let (xu, xd) = (x(DIM), x(INTER));
        let (host_u, host_d) = (floats(&xu), floats(&xd));
        let (xu, xd) = (k.pack(&xu), k.pack(&xd));
        for t in &TILES {
            let what = format!("scales {shift:+} {t:?}");
            let parts = |x: &Operand, w: &Proj| k.parts(t, x, w).to_vec::<f32>().unwrap();
            let [p1, p3] = [&up[0], &up[1]].map(|w| parts(&xu, w));
            let p2 = parts(&xd, &w2);
            // w3 has w1's rows 32 on
            let late = |o: usize| o >= 32;
            let lost = [
                check_parts(&format!("{what} w1"), &p1, &host_u, &up[0], t.ks, late),
                check_parts(&format!("{what} w3"), &p3, &host_u, &up[1], t.ks, |o| {
                    !late(o)
                }),
                check_parts(&format!("{what} w2"), &p2, &host_d, &w2, t.ks, late),
            ];
            println!("{what}: {lost:?} cancelling sums inexact");
            assert!(
                shift != 0 || lost.iter().all(|&n| n > 0),
                "{what}: no sum depends on the order"
            );

            let sd = floats(&k.down(t, &xd, &w2));
            let want = totals(&p2, t.ks, DIM);
            assert!(
                sd.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{what}: down does not store the parts' sum"
            );
            let got = read_operand(&k.up(t, &xu, &up));
            let (gate, up) = (totals(&p1, t.ks, INTER), totals(&p3, t.ks, INTER));
            let unsure = check_up(&what, &got[..9 * INTER], &gate, &up, LIMIT);
            assert!(unsure < got.len() / 100, "{what}: {unsure} unsure values");
            // the fixture's cancelling sums show in the codes: what is left of the gate, or of `up`, times the other sum
            let left = |o: &usize| {
                got[INTER + o] != 0.0 && gate[INTER + o].abs().min(up[INTER + o].abs()) < 1.0
            };
            let left = (0..INTER).filter(left).count();
            assert!(shift != 0 || left > INTER / 4, "{what}: {left} codes");
        }
    }
}

/// The activations of [`crafted`]: row r has 2^0 (r < 16) or 2^[`FAR`] in the first two columns of group r, else zeros.
fn ones() -> Operand {
    let mut codes = vec![0u8; OPERAND_ROWS * DIM];
    let mut scales = vec![127u8; OPERAND_ROWS * DIM / 32];
    for r in 0..OPERAND_ROWS {
        codes[r * DIM + 32 * r..][..2].fill(0x38);
        scales[(r * DIM) / 32 + r] = 127 + far(r) as u8;
    }
    Operand {
        codes: Array::from_slice(&codes, &[OPERAND_ROWS as i32, DIM as i32]),
        scales: Array::from_slice(&scales, &[OPERAND_ROWS as i32, (DIM / 32) as i32]),
        rows: OPERAND_ROWS,
    }
}

const FAR: i32 = 64;

fn far(row: usize) -> i32 {
    if row < 16 { 0 } else { FAR }
}

/// The matrix [inter, dim] whose sums with [`ones`] are the bf16 values `v` [32, inter]: two products of four and of at most
/// four significant bits each. Infinities and NaNs (an infinity less another) only in the rows from 16 on, whose large
/// activation makes them of finite weights: a weight that is none would spoil the other rows with 0 times itself.
fn crafted(v: &[f32]) -> Proj {
    let mut codes = vec![0u8; INTER * DIM];
    let mut scales = vec![127u8; INTER * DIM / 32];
    let least = |m: u32| {
        let v = m as f32 * 2f32.powi(-7);
        (0..127).find(|&c| e4m3(c) == v).unwrap()
    };
    for (i, &v) in v.iter().enumerate() {
        let (r, o) = (i / INTER, i % INTER);
        let sign = if v < 0.0 { 0x80 } else { 0 };
        let (pair, scale) = if v.is_finite() {
            let bits = v.abs().to_bits();
            assert_eq!(bits & 0xFFFF, 0, "{v:e} is no bf16");
            let m = bits >> 16 & 127;
            match v == 0.0 {
                true => ([0, 0], 127),
                false => (
                    [0x38 | (m >> 4) as u8 | sign, least(m & 15) | sign],
                    (bits >> 23) as i32 - far(r),
                ),
            }
        } else {
            assert!(far(r) > 0);
            let second = if v.is_nan() { 0xB8 } else { 0 };
            ([0x38 | sign, second], 127 + 100)
        };
        assert!((1..255).contains(&scale), "{v:e} in row {r}");
        codes[o * DIM + 32 * r..][..2].copy_from_slice(&pair);
        scales[o * (DIM / 32) + r] = scale as u8;
    }
    proj(&codes, &scales, INTER, DIM)
}

/// `up` on chosen sums against [`check_up`], on both tile sets. `case`: the edge cases that (gate, up, the value stored, the
/// largest value of its group) shows; every one of `names` must occur.
fn chosen_sums<const N: usize>(
    limit: f32,
    gate: &[f32],
    up: &[f32],
    names: [&str; N],
    case: impl Fn(f32, f32, f32, f32) -> [bool; N],
) {
    let _g = gpu_lock();
    let k = Kernels::with_limit(limit);
    let (x, w) = (ones(), [crafted(gate), crafted(up)]);
    for t in &TILES {
        for (what, want, w) in [("gate", gate, &w[0]), ("up", up, &w[1])] {
            let sums = totals(&k.parts(t, &x, w).to_vec::<f32>().unwrap(), t.ks, INTER);
            for (i, (got, want)) in sums.iter().zip(want).enumerate() {
                assert!(
                    got == want || got.is_nan() && want.is_nan(),
                    "{what} {i}: {got:e} is not the chosen {want:e}"
                );
            }
        }
        let got = read_operand(&k.up(t, &x, &w));
        let unsure = check_up(&format!("{t:?}"), &got, gate, up, limit);
        assert!(unsure < got.len() / 50, "{unsure} unsure values");
        let mut seen = [0usize; N];
        for (g, got) in got.chunks(32).enumerate() {
            let top = got.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (i, &q) in got.iter().enumerate() {
                let shown = case(gate[g * 32 + i], up[g * 32 + i], q, top);
                for (n, shown) in seen.iter_mut().zip(shown) {
                    *n += usize::from(shown);
                }
            }
        }
        println!("{t:?}: {unsure} unsure, {seen:?} of {names:?}");
        for (n, name) in seen.iter().zip(names) {
            assert!(*n > 0, "{t:?}: no value has {name}");
        }
    }
}

/// Values around the limit of the released model, on both of its sides, and what it does to values that are not finite.
#[test]
fn up_clamps_as_the_tiles_do() {
    let above = bf16::from_bits(bf16::from_f32(LIMIT).to_bits() + 1).to_f32();
    let below = bf16::from_bits(bf16::from_f32(LIMIT).to_bits() - 1).to_f32();
    let around = [LIMIT, above, below, -LIMIT, -above, -below, 0.0, bf(1e30)];
    let (mut gate, mut up) = (Vec::new(), Vec::new());
    for i in 0..OPERAND_ROWS * INTER {
        let (r, g, j) = (i / INTER, i % INTER / 32, i % 32);
        let any = |seed: usize| bf((mix(i * 2 + seed) as f32 / 2f32.powi(31) - 1.0) * 12.0);
        let (random, other) = (any(0), any(1));
        let far = far(r) > 0;
        let (g, u) = match (g + r) % 6 {
            1 => (around[j % 8], around[(j / 4 + j) % 8]),
            // values below act_quant's floor
            2 => (random, bf(other * 2f32.powi(-18))),
            // where fp32's exponential nears its end and overflows
            3 if j > 2 => (bf(-70.0 - 2.0 * j as f32), other),
            3 if j == 2 => (bf(-1e30), other),
            4 if far && j == 3 => (f32::NAN, other),
            4 if far && j == 4 => (random, f32::NAN),
            4 if far && j == 5 => (f32::INFINITY, f32::NEG_INFINITY),
            4 if far && j == 6 => (random, f32::INFINITY),
            5 if far && j == 7 => (f32::NEG_INFINITY, other),
            _ => (random, other),
        };
        gate.push(g);
        up.push(u);
    }
    chosen_sums(
        LIMIT,
        &gate,
        &up,
        [
            "a gate above the limit",
            "a gate at the limit",
            "an up above the limit",
            "an up below the limit's negative",
            "an exponential that overflows",
            "a NaN that the limit makes finite",
            "an infinity that the limit makes finite",
            "a gate of minus infinity, NaN for its group",
            "a value stored on the 1e-4 floor",
        ],
        |g, u, q, top| {
            [
                g.is_finite() && g > LIMIT,
                g == LIMIT,
                u.is_finite() && u > LIMIT,
                u.is_finite() && u < -LIMIT,
                g.is_finite() && g < -89.0 && q == 0.0,
                (g.is_nan() || u.is_nan()) && q.is_finite(),
                (g == f32::INFINITY || u.is_infinite()) && q.is_finite(),
                g == f32::NEG_INFINITY && q.is_nan(),
                q != 0.0 && top < 0.9e-4,
            ]
        },
    );
}

/// Without a limit a gate of 128 passes `up` on exactly, times 128: ties of act_quant's grid, values that round to a zero and
/// the end of the bf16 range, where act_quant rounds up to 2^128; infinities and NaNs.
#[test]
fn up_quantizes_every_value() {
    let gate = vec![128f32; OPERAND_ROWS * INTER];
    let mut up = Vec::with_capacity(gate.len());
    for g in 0..OPERAND_ROWS * INTER / 32 {
        let top = 2f32.powi(127 - (g / TOPS.len()) as i32) * TOPS[g % TOPS.len()];
        let mut v: Vec<f32> = (edge_group(top, 32 * g).iter())
            .map(|v| v / 128.0)
            .collect();
        if far(g / (INTER / 32)) > 0 {
            match g % 7 {
                1 => v[g % 32] = f32::INFINITY,
                2 => v[g % 32] = f32::NEG_INFINITY,
                3 => v[g % 32] = f32::NAN,
                _ => {}
            }
        }
        up.extend(v);
    }
    // four significant bits, as E4M3 has
    let short = |v: f32| v.to_bits() & 0xF_FFFF == 0;
    chosen_sums(
        0.0,
        &gate,
        &up,
        [
            "a tie",
            "a value that rounds to a zero",
            "NaN for an infinity",
            "NaN for a NaN",
            "NaN for finite values",
        ],
        |_, u, q, _| {
            let v = 128.0 * u;
            let off = (v - q).abs();
            [
                q != 0.0 && off > 0.0 && short(v.abs() + off) && short(v.abs() - off),
                v != 0.0 && q == 0.0,
                u.is_infinite() && q.is_nan(),
                u.is_nan() && q.is_nan(),
                v.is_finite() && v.abs() > 1.9 * 2f32.powi(127) && q.is_nan(),
            ]
        },
    );
}

/// `w2`'s operand past N, on both tile sets, in buffers that held codes.
#[test]
fn up_pads_its_operand() {
    let _g = gpu_lock();
    let k = Kernels::new();
    let w = up_weights(DIM, INTER).unwrap();
    let x = |n: usize| k.pack(&ops::take(&rows(DIM), &index(&vec![0; n]), 0).unwrap());
    let codes = |o: &Operand| o.codes.to_vec::<u8>().unwrap();
    for t in &TILES {
        assert!(
            codes(&k.up(t, &x(32), &w))[31 * INTER..]
                .iter()
                .any(|&c| c != 0)
        );
        for n in [31, 17, 16, 12, 9, 1] {
            let y = k.up(t, &x(n), &w);
            let (codes, scales) = (codes(&y), y.scales.to_vec::<u8>().unwrap());
            assert!(codes[(n - 1) * INTER..n * INTER].iter().any(|&c| c != 0));
            assert!(codes[n * INTER..].iter().all(|&c| c == 0), "{t:?} N {n}");
            assert!(
                scales[n * INTER / 32..].iter().all(|&s| s == 127),
                "{t:?} N {n}: scale bytes"
            );
        }
    }
}

// ---- against today's tiles ----

/// The grouped MoE's tiles.
struct Tiles {
    up: MetalKernel,
    down: MetalKernel,
    zero8: Array,
}

impl Tiles {
    fn new() -> Self {
        Self {
            up: SHARED_UP.build().unwrap(),
            down: SHARED_DOWN.build().unwrap(),
            zero8: Array::from_slice(&[0f32; 8], &[8]),
        }
    }

    /// f32 [N, inter] of act_quant's rows `xq` f32 [N, dim].
    fn up(&self, k: &Kernels, xq: &Array, [w1, w3]: &[Proj; 2]) -> Array {
        let (n, z) = (xq.shape()[0], &self.zero8);
        let flat = ops::reshape(xq, &[-1]).unwrap();
        let inputs = [
            &flat, &w1.weight, &w1.scales, z, &w3.weight, &w3.scales, z, &k.limit, &k.counts,
        ];
        let spec = shared_up_spec(&reduced_dims(), n, Shared::Tiles);
        let y = spec.call(&self.up, &inputs).unwrap().remove(0);
        ops::reshape(&y, &[n, -1]).unwrap()
    }

    /// f32 [N, dim], unrounded.
    fn down(&self, hqs: &Array, w2: &Proj) -> Array {
        let n = hqs.shape()[0];
        let flat = ops::reshape(hqs, &[-1]).unwrap();
        let inputs = [&flat, &w2.weight, &w2.scales, &self.zero8];
        let spec = shared_down_spec(&reduced_dims(), n, Shared::Tiles);
        let y = spec.call(&self.down, &inputs).unwrap().remove(0);
        ops::reshape(&y, &[n, -1]).unwrap()
    }
}

/// Agrees with the tiles to rounding, every 32 outputs of every row on their own, on weights without a repeated row: a wrong
/// matrix, row, stride or offset gives O(1) errors.
#[test]
fn matches_the_tiles() {
    let _g = gpu_lock();
    let (k, today) = (Kernels::new(), Tiles::new());
    let mut rng = Rng(0x5eed_54a2);
    let up = [0; 2].map(|_| rand_mx(&mut rng, INTER, DIM));
    let w2 = rand_mx(&mut rng, DIM, INTER);
    for n in [9, 16, 17, 32] {
        let xq = act_quant(&rng.uniforms(n * DIM, SMALL));
        let xq = Array::from_slice(&xq, &[n as i32, DIM as i32]);
        let want = today.up(&k, &xq, &up);
        let got = k.up(tile_of(n), &k.pack(&xq), &up);
        let (got, want_up) = (&read_operand(&got)[..n * INTER], floats(&want));
        let hidden = k.pack(&want);
        let sums = floats(&k.down(tile_of(n), &hidden, &w2));
        let want_down = floats(&today.down(&want, &w2));
        // a rounding that falls the other way moves a value of `up` by a sixteenth
        for (what, got, want, most) in [
            ("up", got, &want_up, 0.07),
            ("down", &sums[..], &want_down, 2e-5),
        ] {
            let width = want.len() / n;
            for (i, (got, want)) in got.chunks(32).zip(want.chunks(32)).enumerate() {
                let e = rel_l2(got, want);
                assert!(
                    e < most,
                    "N {n} {what} row {} outputs from {}: rel L2 {e}",
                    i / (width / 32),
                    i % (width / 32) * 32
                );
            }
            let other = got.iter().zip(want).filter(|(a, b)| a != b).count();
            println!(
                "N {n} {what}: rel L2 {:.3e}, {other} of {} values differ",
                rel_l2(got, want),
                want.len()
            );
            assert!(
                what == "down" || other * 1000 < want.len(),
                "N {n}: {other}"
            );
        }
    }
}

/// A row with a NaN has the tiles' values: every sum is NaN, and the limit makes `up` of it what it makes there. A NaN among
/// the inter values makes that row's outputs NaN on both. The rows beside these, and beside infinities and sums past the
/// fp32 range, whose outcome depends on the order of the sums, have the bytes they have alone.
#[test]
fn non_finite_rows() {
    let _g = gpu_lock();
    let (k, today) = (Kernels::new(), Tiles::new());
    let mut rng = Rng(0x5eed_54a3);
    let up = [0; 2].map(|_| rand_mx(&mut rng, INTER, DIM));
    let w2 = rand_mx(&mut rng, DIM, INTER);
    for n in [12, 24] {
        // rows 0, 4, ..: a NaN; 1, 5, ..: an infinity; 2, 6, ..: 2^127 everywhere; the others finite
        let spoil = |x: &[f32]| {
            let columns = x.len() / n;
            let mut bad = x.to_vec();
            for (r, row) in bad.chunks_mut(columns).enumerate() {
                match r % 4 {
                    0 => row[mix(r) as usize % columns] = f32::NAN,
                    1 => row[mix(r) as usize % columns] = f32::INFINITY,
                    2 => row.fill(2f32.powi(127)),
                    _ => {}
                }
            }
            [x, &bad].map(|x| Array::from_slice(x, &[n as i32, columns as i32]))
        };
        let row = |v: &[f32], r: usize| -> Vec<u32> {
            let width = v.len() / n;
            v[r * width..][..width]
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        let t = tile_of(n);
        let [xq, bad] = spoil(&act_quant(&rng.uniforms(n * DIM, SMALL)));
        let [clean, got] =
            [&xq, &bad].map(|x| read_operand(&k.up(t, &k.pack(x), &up))[..n * INTER].to_vec());
        let want = floats(&today.up(&k, &bad, &up));
        for r in 0..n {
            match r % 4 {
                0 => assert_eq!(row(&got, r), row(&want, r), "N {n} up row {r}"),
                3 => assert_eq!(row(&got, r), row(&clean, r), "N {n} up row {r}"),
                _ => {}
            }
        }
        let [h, bad] = spoil(&act_quant(&rng.uniforms(n * INTER, 8.0)));
        let [clean, got] = [&h, &bad].map(|x| floats(&k.down(t, &k.pack(x), &w2)));
        let want = floats(&today.down(&bad, &w2));
        for r in 0..n {
            let finite = |v: &[f32]| (v[r * DIM..][..DIM].iter()).all(|v| v.is_finite());
            assert_eq!(finite(&got), r % 4 == 3, "N {n} down row {r}");
            assert!(!finite(&got) || finite(&want), "N {n} down row {r}");
            if r % 4 == 3 {
                assert_eq!(row(&got, r), row(&clean, r), "N {n} down row {r}");
            }
        }
    }
}

// ---- the pipelines and the start-up check ----

/// A call of any N runs one of two pipelines per kernel, so the load step (`served`) builds them all.
#[test]
fn two_pipelines_each() {
    let of = |r: usize| {
        let t = tile_of(r);
        [up_spec(t, DIM, INTER, r), down_spec(t, DIM, INTER, r)].map(|spec| {
            let inputs: Vec<_> = (spec.inputs.iter())
                .map(|(shape, dt)| (*dt, shape.iter().product::<i32>() < 8))
                .collect();
            (spec.template, inputs)
        })
    };
    for r in 1..=OPERAND_ROWS {
        assert_eq!(of(r), of(if r <= 16 { 1 } else { 32 }), "N {r}");
    }
    assert_ne!(of(1)[0].0, of(32)[0].0);
    // the edge that puts `up` behind plan's barrier: its last input is what plan writes last
    let plan = plan_spec(&reduced_dims(), 9);
    let up = up_spec(tile_of(9), DIM, INTER, 9);
    assert_eq!(up.inputs.last(), plan.outputs.last());
}

/// The check fails on a matrix outside the limits, and names it, or on one of another shape; it repeats its digest and
/// extends the one it is given.
#[test]
fn qualify_checks_the_matrices() {
    let _g = gpu_lock();
    let k = Kernels::new().native;
    let [w1, w3] = up_weights(DIM, INTER).unwrap();
    let w2 = weights(DIM, INTER).unwrap();
    let good = [&w1, &w2, &w3];
    let layers: Vec<_> = (0..40).map(|l| (l, good)).collect();
    for what in ["first", "again"] {
        let before = leo_mlx::memory::active();
        leo_mlx::memory::reset_peak();
        let t = std::time::Instant::now();
        let digest = qualify(&k, &layers, [1; 32]).unwrap();
        println!(
            "digest shared expert's start-up check: {} ({what}: {:.0?}, peak {} MB)",
            hex::encode(digest),
            t.elapsed(),
            (leo_mlx::memory::peak() - before) >> 20
        );
    }
    let first = qualify(&k, &layers[..1], [1; 32]).unwrap();
    assert_eq!(first, qualify(&k, &layers[..2], [1; 32]).unwrap());
    assert_ne!(first, qualify(&k, &layers[..1], [2; 32]).unwrap());
    assert_eq!(qualify(&k, &[], [1; 32]).unwrap(), [1; 32]);

    let fails = |layers: &[(usize, [&Proj; 3])], want: &str| {
        let e = format!("{:#}", qualify(&k, layers, [1; 32]).unwrap_err());
        assert!(e.contains(want), "{e}, expected {want}");
    };
    for (i, what) in NAMES.into_iter().enumerate() {
        // a scale byte, then a NaN code
        let mut scales = good[i].scales.to_vec::<u8>().unwrap();
        scales[12_345] = 247;
        let scale = Proj {
            weight: good[i].weight.clone(),
            scales: Array::from_slice(&scales, &good[i].scales.shape()),
            spec: good[i].spec,
        };
        let mut words = good[i].weight.to_vec::<u32>().unwrap();
        words[1_234_567] |= 0x7F00;
        let nan = Proj {
            weight: Array::from_slice(&words, &good[i].weight.shape()),
            scales: good[i].scales.clone(),
            spec: good[i].spec,
        };
        for bad in [&scale, &nan] {
            let mut layer = good;
            layer[i] = bad;
            let want = format!("layer 36 {what}: 1 groups");
            fails(&[(0, good), (1, good), (36, layer)], &want);
        }
        let mut layer = good;
        layer[i] = good[(i + 1) % 2];
        fails(&[(0, good), (7, layer)], &format!("layer 7 {what}"));
    }
    let odd = weights(48, DIM).unwrap();
    fails(&[(0, [&odd, &w2, &odd])], "does not fit the tile");
    // one shape in every layer, but not each other's
    fails(&[(0, [&w1, &w1, &w3])], "shared_experts.w2");
}

/// The byte tests passed for these sources and tiles (`native::tests::sources_are_qualified` pins the others).
#[test]
fn sources_are_qualified() {
    let mut d = Sha256::new();
    for def in [&PACK, &UP, &DOWN] {
        d.update(def.source.1);
        d.update(def.header.unwrap().1);
    }
    d.update(format!("{TILES:?}"));
    assert_eq!(
        hex::encode(d.finalize()),
        "18ba7fb318c9afd1efa0e18741657403471d2ce7adbdb79e9c18210a77a48c67",
        "the shared expert's kernels or their tiles changed. Pass every test of kernels::dspark_verify::native on both \
         hosts, the ignored ones too, with equal digests (docs/kernels.md, \"Dense projections on the tensor unit\"), then \
         set this hash."
    );
}
