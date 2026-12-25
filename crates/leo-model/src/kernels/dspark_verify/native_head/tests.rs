//! The byte tests that qualify the head's kernels on the tensor unit (docs/kernels.md, "The head on the tensor unit"): row
//! independence at every tile position and N, the values against exact products and sums, the edge values and the weights'
//! limit. They run on any GPU and macOS build, qualified or not. `--nocapture` prints the digests, the same on every host.

use std::sync::MutexGuard;

use leo_mlx::test::gpu_lock;
use leo_mlx::{eval, ops};
use sha2::{Digest, Sha256};

use super::qualify::{Weights, check, fixture, random, rows, weights};
use super::*;
use crate::dspark::draft::Draft;
use crate::head::half_logits_rows;
use crate::kernels::attn::tests::{bf16_array, floats};
use crate::kernels::dspark_verify::native::NATIVE_ROWS;
use crate::kernels::dspark_verify::native::qualify::{KINDS, Row, mix, same_rows};
use crate::kernels::dspark_verify::native::tests::{independent, index};

/// Columns of the model's head.
const K: usize = 5120;
/// Outputs of the small matrices.
const O: usize = 4 * TILE_OUTPUTS;

thread_local! {
    /// This thread's calls of the kernels of [`NativeHead`].
    pub(crate) static CALLS: Cell<usize> = const { Cell::new(0) };
}

/// The shared test draft, with the head of its batched passes on the tensor unit (`on`), on a qualified machine or not, until
/// it drops.
pub(crate) struct OnDraft(MutexGuard<'static, Draft>);

impl OnDraft {
    pub fn new(mut draft: MutexGuard<'static, Draft>, on: bool) -> Self {
        draft.native_head = on.then(|| NativeHead::new().unwrap());
        Self(draft)
    }
}

impl std::ops::Deref for OnDraft {
    type Target = Draft;
    fn deref(&self) -> &Draft {
        &self.0
    }
}

impl std::ops::DerefMut for OnDraft {
    fn deref_mut(&mut self) -> &mut Draft {
        &mut self.0
    }
}

impl Drop for OnDraft {
    fn drop(&mut self) {
        self.0.native_head = None;
    }
}

/// The unrounded parts, from the product loop of the other kernel.
const PARTS_OF: KernelDef = KernelDef {
    name: "leo_native_head_parts",
    inputs: &["x", "w", "dims"],
    outputs: &["parts"],
    source: kernel_file!("leo/native_head/parts.metal"),
    header: Some(HEADER),
};

/// The parts f32 [N, PARTS, O].
fn parts(kernel: &MetalKernel, x: &Operand, w: &Array) -> Array {
    let mut spec = sums_spec(x, w).unwrap();
    let outputs = w.shape()[0] as usize;
    spec.outputs = vec![v(&[x.rows, PARTS, outputs], Dtype::F32)];
    let args = [&x.x, w, &dims(x.rows, outputs)];
    spec.call(kernel, &args).unwrap().remove(0)
}

fn bits(a: &[f32]) -> Vec<u32> {
    a.iter().map(|x| x.to_bits()).collect()
}

fn array(x: &[f32], k: usize) -> Array {
    Array::from_slice(x, &[int(x.len() / k), int(k)])
}

// ---- row independence ----

/// The logits of a row at every place of its tile and at every N of both heads, beside every kind of neighbour.
#[test]
fn rows_are_independent() {
    let _g = gpu_lock();
    let head = NativeHead::new().unwrap();
    let w = weights(O, K).unwrap();
    assert!(DRAFT_ROWS.contains(NATIVE_ROWS.start()) && DRAFT_ROWS.contains(NATIVE_ROWS.end()));
    let d = independent("the head", &rows(K), DRAFT_ROWS, &|x, _| {
        vec![head.call(x, &w).unwrap()]
    });
    println!("digest head: {d}");
}

/// The unrounded sum of every part, at every N of both heads.
#[test]
fn parts_are_independent() {
    let _g = gpu_lock();
    let head = NativeHead::new().unwrap();
    let kernel = PARTS_OF.build().unwrap();
    let w = weights(O, K).unwrap();
    let d = independent("the head's parts", &rows(K), DRAFT_ROWS, &|x, _| {
        vec![parts(&kernel, &head.pack(x).unwrap(), &w)]
    });
    println!("digest head parts: {d}");
}

// ---- values ----

/// Every pair of bf16 significands, at the ends of the exponents that a normal product can have and in their middle, with
/// both signs: a sum with one nonzero product is that product exactly, in the part that holds its column, and every other
/// part is +0. A subnormal operand counts with its value too; a product below 2^-126 is kept or is zero, all alike.
#[test]
fn every_significand_pair_is_exact() {
    let _g = gpu_lock();
    let head = NativeHead::new().unwrap();
    let kernel = PARTS_OF.build().unwrap();
    // significand r + 32 (c mod 4) at row r and column c, so four neighbouring columns of 32 rows hold them all; output o
    // has significand o / 4 alone, at a column of class o mod 4
    let outputs = 512;
    let x_bits = |r: usize, c: usize| (r + 32 * (c % 4)) as u16;
    let column = |o: usize| (mix(o) as usize % (K / 4)) * 4 + o % 4;
    let value = |negative: bool, e: u16, m: u16| {
        half::bf16::from_bits(u16::from(negative) << 15 | e << 7 | m)
    };
    let run = |xe: u16, we: u16| {
        let x_at = move |r: usize, c: usize| value(c & 64 != 0, xe, x_bits(r, c));
        let w_at = move |o: usize| value(o & 32 != 0, we, (o / 4) as u16);
        let x: Vec<_> = (0..TILE_ROWS * K).map(|i| x_at(i / K, i % K)).collect();
        let mut w = vec![half::bf16::ZERO; outputs * K];
        for o in 0..outputs {
            w[o * K + column(o)] = w_at(o);
        }
        let x = Array::from_slice(&x, &[int(TILE_ROWS), int(K)]);
        let w = Array::from_slice(&w, &[int(outputs), int(K)]);
        let got = floats(&parts(&kernel, &head.pack(&x).unwrap(), &w));
        let want = move |i: usize| {
            let (r, q, o) = (i / outputs / PARTS, i / outputs % PARTS, i % outputs);
            let c = column(o);
            // from +0, a product of -0 leaves +0
            match c / STEP % PARTS == q {
                true => 0.0 + (f64::from(x_at(r, c).to_f32()) * f64::from(w_at(o).to_f32())) as f32,
                false => 0.0,
            }
        };
        (got, want)
    };
    for (xe, we) in [
        (127, 127),
        (1, 127),
        (127, 1),
        (254, 126),
        (127, 253),
        (64, 64),
    ] {
        let (got, want) = run(xe, we);
        for (i, got) in got.iter().enumerate() {
            let want = want(i);
            assert!(
                got.to_bits() == want.to_bits(),
                "exponents {xe} {we} at {i}: {got:e}, expected {want:e}"
            );
        }
    }
    for (xe, we) in [(0, 200), (200, 0), (1, 120)] {
        let (got, want) = run(xe, we);
        let mut seen = [0usize; 2];
        for (i, got) in got.iter().enumerate() {
            let want = want(i);
            assert!(
                *got == 0.0 || got.to_bits() == want.to_bits(),
                "{xe} {we} at {i}: {got:e} {want:e}"
            );
            if want != 0.0 {
                seen[usize::from(*got == 0.0)] += 1;
            }
        }
        let [kept, zero] = seen;
        println!("exponents {xe} {we}: {kept} products kept, {zero} read as zero");
        assert!(
            kept + zero > 0 && kept * zero == 0,
            "some of the values count"
        );
        assert!(
            xe * we > 0 || zero == 0,
            "a subnormal operand reads as zero"
        );
    }
}

/// Every part against its sum in f64, inside the bound of one fp32 rounding per column, on random and cancelling rows of two
/// tiles; and the kernel's logits against the same parts, added in order from +0.
#[test]
fn sums_match_f64() {
    let _g = gpu_lock();
    let head = NativeHead::new().unwrap();
    let kernel = PARTS_OF.build().unwrap();
    let (n, kinds) = (40, rows(K));
    let w = weights(O, K).unwrap();
    let x = ops::take(
        &kinds,
        &index(&(0..n).map(|r| r % 3).collect::<Vec<_>>()),
        0,
    )
    .unwrap();
    let packed = head.pack(&x).unwrap();
    let flat = floats(&parts(&kernel, &packed, &w));
    let (xv, wv) = (floats(&kinds), floats(&w));
    let mut lost = 0;
    for (r, o) in (0..3).flat_map(|r| (0..O).map(move |o| (r, o))) {
        let (x, w) = (&xv[r * K..][..K], &wv[o * K..][..K]);
        let (mut total, mut exact) = (0f32, 0f64);
        for q in 0..PARTS {
            let columns = (0..K).filter(|c| c / STEP % PARTS == q);
            let (sum, abs) = columns.fold((0f64, 0f64), |(sum, abs), c| {
                let t = f64::from(x[c]) * f64::from(w[c]);
                (sum + t, abs + t.abs())
            });
            // rows r, r + 3, ..: the first tile's and, for r = 32 % 3 and on, the second's
            for at in (r..n).step_by(3) {
                let got = f64::from(flat[(at * PARTS + q) * O + o]);
                assert!(
                    (got - sum).abs() <= abs * (K / PARTS) as f64 * 2f64.powi(-24),
                    "row {at} output {o} part {q}: {got:e}, exact {sum:e}"
                );
            }
            total += flat[(r * PARTS + q) * O + o];
            exact += sum;
        }
        // sums of the cancelling row that lost some of its small products: the order decides which
        lost += usize::from(r == 1 && o % 64 >= 32 && f64::from(total) != exact);
    }
    println!("{lost} cancelling sums inexact");
    assert!(lost > 0, "no sum depends on the order");
    let want: Vec<f32> = (0..n * O)
        .map(|i| (0..PARTS).fold(0f32, |s, q| s + flat[(i / O * PARTS + q) * O + i % O]))
        .collect();
    let got = floats(&head.sums(&packed, &w).unwrap());
    assert!(bits(&got) == bits(&want), "other sums than the parts'");
}

/// On weights and rows that all differ, at N of one tile and of two: every logit agrees with `leo_head_rows`' to rounding, and
/// the error against f64 is no larger than 1.2 times its. A wrong row, output, stride or count gives O(1) errors.
#[test]
fn agrees_with_head_rows() {
    let _g = gpu_lock();
    let head = NativeHead::new().unwrap();
    let mut rng = crate::probe::Rng::new(0x6865_6164);
    let outputs = 512;
    let w = rng.bf16_array(&[int(outputs), int(K)], 1.0).unwrap();
    let x = rng.bf16_array(&[40, int(K)], 2.0).unwrap();
    eval(&[&w, &x]).unwrap();
    let (wv, xv) = (floats(&w), floats(&x));
    // the first and the last tile of outputs
    let at: Vec<usize> = (0..32).chain(outputs - 32..outputs).collect();
    let exact: Vec<Vec<f64>> = xv
        .chunks(K)
        .map(|x| {
            let dot = |&o: &usize| -> f64 {
                let w = &wv[o * K..][..K];
                w.iter()
                    .zip(x)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum()
            };
            at.iter().map(dot).collect()
        })
        .collect();
    let l2 = |v: &[f32]| v.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>().sqrt();
    let scale = l2(&wv[..K]) * l2(&xv[..K]);
    for n in [9, 17, 32, 33, 40] {
        let x = ops::slice(&x, &[0, 0], &[int(n), int(K)], &[1, 1]).unwrap();
        let wide = ops::astype(&x, Dtype::F32).unwrap();
        let y = head.call(&x, &w).unwrap();
        assert_eq!(
            (y.shape(), y.dtype()),
            (vec![int(n), int(outputs)], Dtype::F32)
        );
        let got = floats(&y);
        // f32 rows with a leading dimension, as the draft has them
        let of_f32 = ops::reshape(&wide, &[1, int(n), int(K)]).unwrap();
        assert!(
            bits(&got) == bits(&floats(&head.call(&of_f32, &w).unwrap())),
            "N {n} as f32"
        );
        let rows = floats(&half_logits_rows(&wide, &w).unwrap());
        for (i, (a, b)) in got.iter().zip(&rows).enumerate() {
            let d = (f64::from(*a) - f64::from(*b)).abs() / scale;
            assert!(
                d < 1.2e-7,
                "N {n} row {} output {}: {a} for {b}",
                i / outputs,
                i % outputs
            );
        }
        let rms = |y: &[f32]| {
            let e = (0..n).flat_map(|r| at.iter().enumerate().map(move |(i, &o)| (r, i, o)));
            let e: Vec<f64> = e
                .map(|(r, i, o)| f64::from(y[r * outputs + o]) - exact[r][i])
                .collect();
            (e.iter().map(|e| e * e).sum::<f64>() / e.len() as f64).sqrt()
        };
        let (new, old) = (rms(&got), rms(&rows));
        println!("N {n}: RMS error {new:.3e}, leo_head_rows' {old:.3e}");
        assert!(new < 1.2 * old, "N {n}");
    }
}

// ---- edge values ----

/// The operand: bf16 rows bit for bit, whether they come as bf16 or as f32, but for a subnormal value given as f32, which
/// becomes a zero; and zeros from row N to the end of the tile.
#[test]
fn pack_keeps_every_value_and_pads() {
    let _g = gpu_lock();
    let head = NativeHead::new().unwrap();
    // every bf16 bit pattern
    let k = 8192;
    let x: Vec<half::bf16> = (0..9 * k)
        .map(|i| half::bf16::from_bits(i as u16))
        .collect();
    let x = Array::from_slice(&x, &[9, int(k)]);
    let raw = |a: &Array| ops::view(a, Dtype::U16).unwrap().to_vec::<u16>().unwrap();
    let want = raw(&x);
    let wide: Vec<f32> = want
        .iter()
        .map(|&b| half::bf16::from_bits(b).to_f32())
        .collect();
    for x in [x.clone(), array(&wide, k)] {
        let packed = head.pack(&x).unwrap();
        assert_eq!((packed.rows, packed.x.shape()), (9, vec![32, int(k)]));
        let got = raw(&packed.x);
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            let nan = |v: u16| v & 0x7FFF > 0x7F80;
            let flushed = x.dtype() == Dtype::F32 && b & 0x7F80 == 0 && a & 0x7FFF == 0;
            assert!(
                a == b || nan(*a) && nan(*b) || flushed,
                "{:?} at {i}: {a:#x} for {b:#x}",
                x.dtype()
            );
        }
        assert!(
            got[9 * k..].iter().all(|&v| v == 0),
            "{:?}: the padding",
            x.dtype()
        );
    }
    for (n, padded) in [(9, 32), (32, 32), (33, 64), (40, 64)] {
        let x = ops::full(&[n, 256], 1.0, Dtype::BF16).unwrap();
        let packed = head.pack(&x).unwrap();
        assert_eq!(packed.x.shape(), [padded, 256]);
        let ones = floats(&packed.x).iter().filter(|&&v| v == 1.0).count();
        assert_eq!(ones, n as usize * 256);
    }
}

/// A NaN, an infinity and sums past the fp32 range stay in their row, and give a non-finite logit wherever `leo_head_rows`
/// does.
#[test]
fn non_finite_rows() {
    let _g = gpu_lock();
    let head = NativeHead::new().unwrap();
    let n = 36;
    let w = weights(O, K).unwrap();
    // rows 0, 4, ..: NaN; 1, 5, ..: infinity; 2, 6, ..: 2^127 everywhere; the others finite
    let mut x: Vec<f32> = (0..n * K).map(random).collect();
    for r in 0..n {
        let row = &mut x[r * K..][..K];
        match r % 4 {
            0 => row[mix(r) as usize % K] = f32::NAN,
            1 => row[mix(r) as usize % K] = f32::INFINITY,
            2 => row.fill(2f32.powi(127)),
            _ => {}
        }
    }
    let x = array(&x, K);
    let got = floats(&head.call(&x, &w).unwrap());
    let old = floats(&half_logits_rows(&x, &w).unwrap());
    for r in 0..n {
        let (g, t) = (&got[r * O..][..O], &old[r * O..][..O]);
        for (o, (g, t)) in g.iter().zip(t).enumerate() {
            assert!(
                !g.is_finite() || t.is_finite(),
                "row {r} output {o}: {g} for {t}"
            );
        }
        assert_eq!(g.iter().all(|v| v.is_finite()), r % 4 == 3, "row {r}");
    }
}

/// What the kernels cannot take is an error, never another shape's result.
#[test]
fn refuses_what_it_cannot_take() {
    let _g = gpu_lock();
    let head = NativeHead::new().unwrap();
    let of = |s: &[i32], t| ops::zeros(s, t).unwrap();
    let w = of(&[64, 512], Dtype::BF16);
    assert!(head.call(&of(&[9, 512], Dtype::BF16), &w).is_ok());
    for (x, w) in [
        (of(&[9, 512], Dtype::F16), w.clone()),
        (of(&[9, 256], Dtype::BF16), w),
        (of(&[9, 512], Dtype::BF16), of(&[48, 512], Dtype::BF16)),
        (of(&[9, 512], Dtype::BF16), of(&[64, 512], Dtype::F32)),
        (of(&[9, 128], Dtype::BF16), of(&[64, 128], Dtype::BF16)),
    ] {
        assert!(
            head.call(&x, &w).is_err(),
            "{:?} {:?}",
            x.shape(),
            w.shape()
        );
    }
}

// ---- the start-up check ----

/// The fixture passes and repeats its digest; the comparison it makes fails on a head whose rows depend on their neighbours
/// in the last bit.
#[test]
fn fixture_passes_and_repeats() {
    let _g = gpu_lock();
    let head = NativeHead::new().unwrap();
    let run = || {
        let mut d = Sha256::new();
        fixture(&head, K, &mut d).unwrap();
        hex::encode(d.finalize())
    };
    let t = std::time::Instant::now();
    let first = run();
    let cold = t.elapsed();
    let t = std::time::Instant::now();
    assert_eq!(run(), first);
    println!(
        "digest head fixture: {first} ({cold:.0?}, then {:.0?})",
        t.elapsed()
    );
    let w = weights(O, K).unwrap();
    let last_bit = |x: &Array, kinds: &Array| {
        let y = ops::view(&head.call(x, &w)?, Dtype::I32)?;
        let zero = KINDS.iter().position(|k| *k == Row::Zero).unwrap() as i32;
        let beside_zero = ops::any(
            &ops::equal(kinds, &Array::from_slice(&[zero], &[1]))?,
            &[0],
            true,
        )?;
        Ok(vec![ops::add(&y, &ops::astype(&beside_zero, Dtype::I32)?)?])
    };
    let calls = [
        (9, &[Row::Random, Row::Cancel, Row::Zero][..]),
        (9, &[Row::Random, Row::Cancel, Row::Large][..]),
    ];
    let e = same_rows("the head", &rows(K), &calls, &mut Sha256::new(), last_bit);
    assert!(e.is_err());
    let same = |x: &Array, _: &Array| Ok(vec![head.call(x, &w)?]);
    same_rows("the head", &rows(K), &calls, &mut Sha256::new(), same).unwrap();
}

/// 200 fixtures while another thread keeps the GPU busy.
#[test]
#[ignore = "check-long: 200 repeats of the head's start-up fixture under other GPU load"]
fn fixture_repeats_under_load() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let _g = gpu_lock();
    let head = NativeHead::new().unwrap();
    let run = || {
        let mut d = Sha256::new();
        fixture(&head, K, &mut d).map(|()| hex::encode(d.finalize()))
    };
    let first = run().unwrap();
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
        let same = (0..200).all(|_| run().is_ok_and(|d| d == first));
        stop.store(true, Ordering::Relaxed);
        let turns = load.join().unwrap();
        assert!(same, "a repeat differs");
        assert!(turns > 0, "no other load");
        println!("digest head fixture: {first} ({turns} loads beside)");
    });
}

/// The scan counts exactly the values that are not finite or not below 2^56, wherever they are, and the check names the
/// weights that have one.
#[test]
fn weights_scan_counts_bad_values() {
    let _g = gpu_lock();
    let scan = Weights::new().unwrap();
    // three threadgroups, the last one short
    let (n, k) = (9, 256);
    let good: Vec<f32> = (0..n * k)
        .map(|i| [random(i), 1.9921875 * 2f32.powi(55), -0.0, 2f32.powi(-130)][i % 4])
        .collect();
    let count = |w: &[f32]| -> u32 {
        let bad = scan.bad(&bf16_array(w, &[int(n), int(k)])).unwrap();
        bad.to_vec::<u32>().unwrap().iter().sum()
    };
    assert_eq!(count(&good), 0);
    for bad in [
        2f32.powi(56),
        -2f32.powi(56),
        f32::MAX,
        f32::NAN,
        f32::NEG_INFINITY,
    ] {
        for at in [0, 31, 1023, 1024, 2047, 2048, n * k - 1] {
            let mut w = good.clone();
            w[at] = bad;
            assert_eq!(count(&w), 1, "{bad} at {at}");
        }
    }
    assert_eq!(count(&vec![f32::INFINITY; n * k]), (n * k) as u32);

    let of = |rows: usize, last: f32| {
        let mut w = vec![1f32; rows * k];
        w[rows * k - 1] = last;
        bf16_array(&w, &[int(rows), int(k)])
    };
    let (head, norm) = (of(32, 1.0), of(1, 1.0));
    assert!(check(&head, &[("the norm", &norm)]).is_ok());
    let why =
        |head: &Array, norm: &Array| check(head, &[("the norm", norm)]).unwrap_err().to_string();
    assert!(why(&of(32, f32::NAN), &norm).starts_with("the head: 1 "));
    assert!(why(&head, &of(1, 2f32.powi(56))).starts_with("the norm: 1 "));
    assert!(why(&of(33, 1.0), &norm).contains("does not fit the tile"));
}

/// The byte tests passed for these sources and this tile.
#[test]
fn sources_are_qualified() {
    let mut d = Sha256::new();
    for def in [&PACK, &SUMS] {
        d.update(def.source.1);
        d.update(def.header.map_or("", |h| h.1));
    }
    d.update(format!("{:?}", [TILE_ROWS, TILE_OUTPUTS, STEP, PARTS]));
    assert_eq!(
        hex::encode(d.finalize()),
        "5e9c5276ea4af8822b13228c9e288fd73dc4e5a8ab65c6d411b97bcc7de8dea1",
        "the kernels of kernels/leo/native_head or their tile changed. Pass every test of \
         kernels::dspark_verify::native_head on both hosts with equal digests (docs/kernels.md, \"The head on the tensor \
         unit\"), then set this hash."
    );
}
