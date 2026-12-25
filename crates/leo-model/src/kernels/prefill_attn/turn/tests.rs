//! Byte tests of the turn's kernels against the census kernels one after another: `hc_post`, `hc_pre_norm`,
//! `v41_fp8_activation` and the tiled projection. A row's result depends on that row alone, so every row is of a
//! [kind](KINDS): ordinary values, values whose sums cancel (which shows the order of the additions), and special ones
//! in each of the inputs.

use std::collections::HashMap;

use leo_mlx::test::{gpu_lock, gpu_lock_for};
use leo_mlx::{KernelCall, eval, ops};

use super::super::hc::HcKernels;
use super::super::oracle;
use super::*;
use crate::kernels::engram::Fp8Act;
use crate::kernels::ffn::tests::{Rng, bits};

const D: i32 = 5120;
/// The model's norm eps.
const EPS: f32 = 1e-20;
/// The peak of a comparison at 4,224 rows, rounded up.
const LARGE_PEAK: u64 = 6_000_000_000;

/// What a row's inputs are, by its kind.
const KINDS: [&str; 19] = [
    "ordinary",
    "2^±12",
    "the update's four products cancel",
    "post * sum cancels the four products",
    "the pre mix cancels",
    "around the smallest normal value",
    "around the largest value",
    "any bits in sum and h",
    "subnormal sum and h",
    "zeros of both signs in sum and h",
    "one NaN in sum or h",
    "one infinity in sum or h",
    "subnormal and tiny mixes",
    "one NaN or infinity in a mix",
    "any bits in the mixes",
    "squares overflow",
    "squares underflow",
    "rounded up to the next power of two, or past the largest value",
    "squares that vanish beside larger ones, by the order of their sum",
];

/// The kind of [`KINDS`] whose norm shows the order of the squares' sum. In even rows the first 32 values are large and
/// the squares behind each in its thread just under half a unit of its square: added before it they count, after it
/// they vanish. In odd rows the first SIMD group's values are 2^8 times the others': the total depends on the grouping.
const SQUARES: usize = 18;

/// sum and h of `rows` rows, row r of kind (first + r * step) % 19.
const DATA: &str = r"
    const uint d = thread_position_in_grid.x, row = thread_position_in_grid.y;
    const uint kind = (params[1] + row * params[2]) % 19;
    auto hash = [](uint v) {
        v = (v ^ (v >> 16)) * 0x85ebca6bu;
        v = (v ^ (v >> 13)) * 0xc2b2ae35u;
        return v ^ (v >> 16);
    };
    const uint one = hash(row * 0x9e3779b9u ^ params[0]);
    for (uint i = 0; i < 5; ++i) {    // four streams, then the sum
        // streams of equal values, so that their products cancel
        const uint same = kind == 2 || kind == 4 ? i % 2 : kind == 3 ? 0 : i;
        const uint b = hash(((row * 5 + same) * D + d + 1) * 0x2545f491u ^ params[0]), pick = b >> 8;
        const uint sign = (b & 1) << 15, m = (b >> 1) & 127;
        int e = 127 - int(ctz(pick | 256u)) + int(b >> 28) % 3;
        if (kind == 1) e = 115 + int(pick % 25);
        if (kind == 5) e = int(pick % 14);
        if (kind == 6) e = 243 + int(pick % 12);
        if (kind == 15) e = 187 + int(pick % 9);
        if (kind == 16) e = 54 + int(pick % 13);
        if (kind == 17) e = d % 7 == 0 ? 254 : 100 + int(pick % 40);
        uint v = sign | uint(e) << 7 | (kind == 17 ? 127u : m);
        if (kind == 7) v = (b >> 8) & 0xffff;
        if (kind == 8) v = sign | m;
        if (kind == 9) v = sign;
        const bool here = one % 5 == i && (one >> 8) % D == d;
        if (kind == 10 && here) v = sign | 0x7f80 | max(m, 1u);
        if (kind == 11 && here) v = sign | 0x7f80;
        if (kind == 18) {
            if (row & 1) v = (d % 256 < 32 ? 135u : 127u) << 7 | m;
            else if (d % 256 >= 32) v = 0x3e60 + pick % 3;     // 0.219 to 0.223
            else if (d >= 256) v = 0x3f78 + pick % 7;     // 0.969 to 0.992
            else v = 0x4580 + pick % 52;                  // 2^12 to 1.4 * 2^12
        }
        if (i < 4) h[(row * 4 + i) * D + d] = ushort(v);
        else sum[row * D + d] = ushort(v);
    }";

struct Data(MetalKernel);

/// The turn's inputs but the weights.
struct Rows {
    sum: Array,
    h: Array,
    post: Array,
    comb: Array,
    pre: Array,
}

impl Rows {
    fn update(&self) -> Update<'_> {
        Update {
            sum: &self.sum,
            h: &self.h,
            post: &self.post,
            comb: &self.comb,
        }
    }
}

impl Data {
    fn new() -> Self {
        let k = MetalKernel::new(
            "leo_test_turn_data",
            &["params"],
            &["sum", "h"],
            DATA,
            "",
            true,
            false,
        );
        Self(k.unwrap())
    }

    /// `l` rows, row r of kind (first + r * step) % 19.
    fn rows(&self, l: i32, seed: u32, first: usize, step: usize) -> Rows {
        let bf16 = |a: &Array| ops::view(a, Dtype::BF16).unwrap();
        let out = self
            .0
            .call(&KernelCall {
                inputs: &[&Array::from_slice(&[seed, first as u32, step as u32], &[3])],
                template: &[("D", TArg::Int(D))],
                grid: [D as u32, l as u32, 1],
                threadgroup: [256, 1, 1],
                out_shapes: &[&[1, l, D], &[1, l, HC, D]],
                out_dtypes: &[Dtype::U16, Dtype::U16],
                init_value: None,
            })
            .unwrap();
        let mut r = Rng::new(seed.into());
        let (mut post, mut comb, mut pre) = (vec![], Vec::<f32>::new(), vec![]);
        for row in 0..l as usize {
            let (p, c, q) = mixes((first + row * step) % KINDS.len(), &mut r);
            post.extend(p);
            comb.extend(c.as_flattened());
            pre.extend(q);
        }
        Rows {
            sum: bf16(&out[0]),
            h: bf16(&out[1]),
            post: Array::from_slice(&post, &[1, l, 4]),
            comb: Array::from_slice(&comb, &[1, l, 4, 4]),
            pre: Array::from_slice(&pre, &[1, l, 4]),
        }
    }
}

/// post, comb and pre of a row of `kind`.
fn mixes(kind: usize, r: &mut Rng) -> ([f32; 4], [[f32; 4]; 4], [f32; 4]) {
    // the model's ranges: pre and comb in (0, 1), post in (0, 2)
    let mut unit = |_| r.f32().abs().max(1e-3);
    let mut post = [0; 4].map(&mut unit).map(|v| 2.0 * v);
    let mut comb = [[0; 4]; 4].map(|c| c.map(&mut unit));
    let mut pre = [0; 4].map(&mut unit);
    let identity: [[f32; 4]; 4] =
        std::array::from_fn(|i| std::array::from_fn(|j| f32::from(i == j)));
    let near = |v: f32, r: &mut Rng| -v * (1.0 + r.f32() / 1024.0);
    match kind {
        1 => {
            let mut wide = |v: &mut f32| *v = r.f32() * 2f32.powi((r.next_u64() >> 60) as i32 - 8);
            post.iter_mut().for_each(&mut wide);
            comb.as_flattened_mut().iter_mut().for_each(&mut wide);
            pre.iter_mut().for_each(&mut wide);
        }
        // streams 0 and 2 are equal, and 1 and 3
        2 => {
            post = [0.0; 4];
            for j in 0..4 {
                comb[2][j] = near(comb[0][j], r);
                comb[3][j] = near(comb[1][j], r);
            }
        }
        // sum and the four streams are equal
        3 => post = std::array::from_fn(|j| near(comb.iter().map(|c| c[j]).sum(), r)),
        4 => {
            (post, comb) = ([0.0; 4], identity);
            pre[2] = near(pre[0], r);
            pre[3] = near(pre[1], r);
        }
        8 => {
            let big = 2f32.powi(100);
            post = post.map(|v| v * big);
            comb = comb.map(|c| c.map(|v| v * big));
            pre = pre.map(|v| v * big);
        }
        12 => {
            let mut tiny = |v: &mut f32| {
                let b = r.next_u64();
                *v = f32::from_bits((b >> 40) as u32 | (b as u32 & 1) << 31);
            };
            post.iter_mut().for_each(&mut tiny);
            comb.as_flattened_mut().iter_mut().for_each(&mut tiny);
            pre.iter_mut().for_each(&mut tiny);
        }
        13 => {
            let b = r.next_u64();
            let v = [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(0xffa1_2345),
            ][(b >> 40) as usize % 4];
            match (b >> 50) as usize % 24 {
                i @ 0..4 => post[i] = v,
                i @ 4..8 => pre[i - 4] = v,
                i => comb.as_flattened_mut()[i - 8] = v,
            }
        }
        14 => {
            let mut any = |v: &mut f32| *v = f32::from_bits((r.next_u64() >> 32) as u32);
            post.iter_mut().for_each(&mut any);
            comb.as_flattened_mut().iter_mut().for_each(&mut any);
            pre.iter_mut().for_each(&mut any);
        }
        17 => {
            let up = 1.0025f32;
            (post, pre) = ([0.0; 4], [up, 0.0, 0.0, 0.0]);
            comb = identity.map(|c| c.map(|v| v * up));
        }
        // the norm's input is stream 0
        SQUARES => (post, comb, pre) = ([0.0; 4], identity, [1.0, 0.0, 0.0, 0.0]),
        _ => {}
    }
    (post, comb, pre)
}

/// Norm weights bf16 [D] near 1, and the same with a special value in every group of 32 below 1,280.
fn norm_weights(r: &mut Rng) -> [Array; 2] {
    let plain: Vec<u16> = (0..D)
        .map(|_| ((0.5 + r.f32().abs()).to_bits() >> 16) as u16)
        .collect();
    let mut special = plain.clone();
    let values = [
        0x7fc0, 0xff81, 0x7f80, 0xff80, 0, 0x8000, 1, 0x807f, 0x0080, 0x0101, 0x7f7f, 0xff00,
    ];
    for g in 0..40 {
        special[g * 32 + (r.next_u64() >> 59) as usize] = values[g % values.len()];
    }
    [plain, special].map(|v| ops::view(&Array::from_slice(&v, &[D]), Dtype::BF16).unwrap())
}

fn projection_weights(r: &mut Rng) -> Array {
    Array::from_slice(&r.f32s((MIX * HC * D) as usize, 0.05), &[MIX, HC * D])
}

/// The census kernels that a turn replaces.
struct Chain {
    hc: HcKernels,
    act: Fp8Act,
}

/// The outputs of a turn, by name.
struct Outputs {
    next: Array,
    x: Array,
    a: Array,
    mixes: Array,
}

impl Chain {
    fn new() -> Self {
        Self {
            hc: HcKernels::new().unwrap(),
            act: Fp8Act::new().unwrap(),
        }
    }

    fn turn(&self, s: Update, pre: &Array, weight: &Array, fn_: &Array) -> Outputs {
        let next = self.hc.hc_post(s.sum, s.h, s.post, s.comb).unwrap();
        let x = self.hc.hc_pre_norm(&next, pre, weight, EPS).unwrap();
        let a = self.act.call(&x).unwrap();
        let mixes = self.hc.projection(&next, fn_, EPS).unwrap();
        Outputs { next, x, a, mixes }
    }
}

/// How many elements of `got` differ in their bits from `want`'s, i32 [1].
fn differing(got: &Array, want: &Array) -> Array {
    assert_eq!((got.shape(), got.dtype()), (want.shape(), want.dtype()));
    let bits = |a: &Array| {
        let dt = if a.dtype().size() == 2 {
            Dtype::U16
        } else {
            Dtype::U32
        };
        ops::view(&ops::reshape(a, &[-1]).unwrap(), dt).unwrap()
    };
    let ne = ops::astype(
        &ops::not_equal(&bits(got), &bits(want)).unwrap(),
        Dtype::I32,
    )
    .unwrap();
    ops::sum(&ne, &[0], true).unwrap()
}

/// Collects comparisons and evaluates them together.
#[derive(Default)]
struct Compared {
    what: Vec<String>,
    differ: Vec<Array>,
}

impl Compared {
    fn add(&mut self, what: String, got: &Array, want: &Array) {
        self.what.push(what);
        self.differ.push(differing(got, want));
    }

    /// The turn's kernels against `want`, the norm with and without x.
    fn turns(
        &mut self,
        k: &TurnKernels,
        at: &str,
        s: Update,
        pre: &Array,
        weights: [&Array; 2],
        want: &Outputs,
    ) {
        let [weight, fn_] = weights;
        let p = k.project(s, pre, fn_, EPS).unwrap();
        self.add(format!("{at}: next"), &p.next, &want.next);
        self.add(format!("{at}: mixes"), &p.mixes, &want.mixes);
        for keep_x in [false, true] {
            let n = k.norm(&p.mix, weight, EPS, keep_x).unwrap();
            self.add(format!("{at}, keep x {keep_x}: a"), &n.a, &want.a);
            assert_eq!(n.x().is_ok(), keep_x);
            if let Some(x) = &n.x {
                self.add(format!("{at}: x"), x, &want.x);
            }
        }
    }

    /// (what, differing elements) of everything added.
    fn counts(self) -> Vec<(String, i32)> {
        let all = ops::concatenate(&self.differ.iter().collect::<Vec<_>>(), 0).unwrap();
        self.what
            .into_iter()
            .zip(all.to_vec::<i32>().unwrap())
            .collect()
    }

    fn assert_none(self) {
        let mut wrong = self.counts();
        wrong.retain(|(_, n)| *n > 0);
        assert!(
            wrong.is_empty(),
            "{} outputs differ: {wrong:#?}",
            wrong.len()
        );
    }
}

/// Every kind of row at each of `rows`.
fn compare(rows: &[i32]) {
    let (k, chain, data) = (TurnKernels::new().unwrap(), Chain::new(), Data::new());
    let mut r = Rng::new(3);
    let (weights, fn_) = (norm_weights(&mut r), projection_weights(&mut r));
    for &l in rows {
        let mut c = Compared::default();
        for (i, first) in (0..KINDS.len()).step_by(l as usize).enumerate() {
            let s = data.rows(l, (l * 100) as u32 + i as u32, first, 1);
            for (w, weight) in weights.iter().enumerate() {
                let want = chain.turn(s.update(), &s.pre, weight, &fn_);
                let at = format!("{l} rows, kinds from {first}, norm weight {w}");
                c.turns(&k, &at, s.update(), &s.pre, [weight, &fn_], &want);
            }
        }
        c.assert_none();
        leo_mlx::memory::clear_cache();
    }
}

/// Bytes equal to the census kernels' on every kind of row, at row counts around the kernels' groups.
#[test]
fn turns_match_the_chain() {
    let _g = gpu_lock();
    compare(&[2, 5, 15, 16, 17, 31, 32, 33]);
}

#[test]
fn turns_match_the_chain_past_64_rows() {
    let _g = gpu_lock();
    compare(&[63, 64, 65, 127, 128, 129]);
}

/// The same at whole chunks.
#[test]
fn turns_match_the_chain_at_whole_chunks() {
    let _g = gpu_lock_for(LARGE_PEAK);
    compare(&[2000, 4096, 4224]);
}

/// The same where the norm shows the order of its sum most ([`SQUARES`]).
#[test]
fn turns_match_the_chain_on_ordered_squares() {
    let _g = gpu_lock();
    let (k, chain, data) = (TurnKernels::new().unwrap(), Chain::new(), Data::new());
    let mut r = Rng::new(4);
    let ([weight, _], fn_) = (norm_weights(&mut r), projection_weights(&mut r));
    let s = data.rows(2048, 6, SQUARES, 0);
    let want = chain.turn(s.update(), &s.pre, &weight, &fn_);
    let mut c = Compared::default();
    c.turns(
        &k,
        "ordered squares",
        s.update(),
        &s.pre,
        [&weight, &fn_],
        &want,
    );
    c.assert_none();
}

/// The kinds of rows do what they are named for: how many values of the census kernels' outputs are NaN, infinite, zero
/// and subnormal.
#[test]
fn rows_reach_the_special_values() {
    let _g = gpu_lock();
    let (chain, data) = (Chain::new(), Data::new());
    let mut r = Rng::new(3);
    let (weights, fn_) = (norm_weights(&mut r), projection_weights(&mut r));
    let l = KINDS.len() as i32;
    let s = data.rows(l, 77, 0, 1);
    let want = chain.turn(s.update(), &s.pre, &weights[1], &fn_);
    let mut seen: HashMap<(usize, &str), [usize; 4]> = HashMap::new();
    for (name, a, width) in [
        ("h", &s.h, 4 * D),
        ("next", &want.next, 4 * D),
        ("x", &want.x, D),
        ("a", &want.a, D),
    ] {
        for (kind, row) in bits(a).chunks(width as usize).enumerate() {
            let n = seen.entry((kind, name)).or_default();
            for v in row.iter().map(|&b| half::bf16::from_bits(b)) {
                let v = v.to_f32();
                n[0] += usize::from(v.is_nan());
                n[1] += usize::from(v.is_infinite());
                n[2] += usize::from(v == 0.0);
                n[3] += usize::from(v.is_subnormal());
            }
        }
    }
    for (i, kind) in KINDS.iter().enumerate() {
        println!("{kind}: NaN, inf, 0, subnormal");
        for name in ["h", "next", "x", "a"] {
            println!("    {name}: {:?}", seen[&(i, name)]);
        }
    }
    // The GPU flushes subnormal results.
    assert!((0..KINDS.len()).all(|i| ["next", "x", "a"].iter().all(|n| seen[&(i, *n)][3] == 0)));
}

/// A changed kernel must not pass: the comparison sees the order of each sum, both roundings between the census kernels
/// and a fused product.
#[test]
fn changed_kernels_differ() {
    let _g = gpu_lock();
    let (chain, data) = (Chain::new(), Data::new());
    let mut r = Rng::new(3);
    let (weights, fn_) = (norm_weights(&mut r), projection_weights(&mut r));
    // every kind of row, and rows that show the order of the squares
    let inputs = [data.rows(133, 5, 0, 1), data.rows(2048, 6, SQUARES, 0)];
    let wants = inputs
        .each_ref()
        .map(|s| chain.turn(s.update(), &s.pre, &weights[0], &fn_));

    const FROM_LAST_PRODUCT: (&str, &str) = (
        "for (int i = 0; i < 4; ++i) acc = fma(",
        "for (int i = 3; i >= 0; --i) acc = fma(",
    );
    const FROM_LAST: &[(&str, &str)] = &[
        ("total = total + value * value;", ""),
        (
            "const float scale =\n        rms_scale(",
            "for (int t = D / 256 - 1; t >= 0; --t) total = total + values[t] * values[t];\nconst float scale =\n        rms_scale(",
        ),
    ];
    // (what, kernel, edits, the outputs that must differ)
    type Changed<'a> = (
        &'a str,
        &'a KernelDef,
        &'a [(&'a str, &'a str)],
        &'a [&'a str],
    );
    let changed: &[Changed] = &[
        (
            "the update's products in reverse",
            &PROJECT,
            &[FROM_LAST_PRODUCT],
            &["next", "x", "a", "mixes"],
        ),
        (
            "post * sum fused",
            &PROJECT,
            &[("to[j] * value + acc", "fma(float4(to[j]), value, acc)")],
            &["next", "x", "a", "mixes"],
        ),
        (
            "the mix from unrounded streams",
            &PROJECT,
            &[(
                "mixed = float4(out) * from[j]",
                "mixed = (to[j] * value + acc) * from[j]",
            )],
            &["x", "a"],
        ),
        (
            "the mix fused",
            &PROJECT,
            &[(
                "mixed = float4(out) * from[j] + mixed",
                "mixed = fma(float4(out), float4(from[j]), mixed)",
            )],
            &["x", "a"],
        ),
        (
            "contraction allowed",
            &PROJECT,
            &[("contract(off)", "contract(fast)")],
            &["next", "x", "a", "mixes"],
        ),
        ("the squares summed from the last", &NORM, FROM_LAST, &["x"]),
        (
            "the squares summed over other SIMD groups",
            &NORM,
            &[
                (
                    "rms_scale(total, sums, thread_index_in_simdgroup, simdgroup_index_in_threadgroup,",
                    "rms_scale(regroup(total, tid, shared), sums, thread_index_in_simdgroup, simdgroup_index_in_threadgroup,",
                ),
                (
                    "threadgroup float sums[8];",
                    "threadgroup float sums[8]; threadgroup float shared[256];",
                ),
                (
                    "// The scale of a row's RMS norm",
                    "inline float regroup(float v, uint tid, threadgroup float* shared) {\n    shared[(tid % 32) * 8 + tid / 32] = v;\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    return shared[tid];\n}\n// The scale of a row's RMS norm",
                ),
            ],
            &["x"],
        ),
        (
            "the activation of an unrounded x",
            &NORM,
            &[(
                "fp8_round_trip(float(out))",
                "fp8_round_trip((values[t] * scale) * float(weight[d]))",
            )],
            &["a"],
        ),
        (
            "the stripes summed from the last",
            &PROJECT,
            &[(
                "for (int s = 0; s < 16; ++s)",
                "for (int s = 15; s >= 0; --s)",
            )],
            &["mixes"],
        ),
        (
            "the stripes in the order of the SIMD groups",
            &PROJECT,
            &[(
                "const int stripe = 4 * j + q;",
                "const int stripe = 4 * q + j;",
            )],
            &["mixes"],
        ),
        (
            "the streams accumulated together",
            &PROJECT,
            &[
                (
                    "simdgroup_multiply_accumulate(c[j][g], a, b[g], c[j][g])",
                    "simdgroup_multiply_accumulate(c[0][g], a, b[g], c[0][g])",
                ),
                (
                    "square[j] = fma(value.x, value.x, square[j]);",
                    "square[0] = fma(value.x, value.x, square[0]);",
                ),
                (
                    "square[j] = fma(value.y, value.y, square[j]);",
                    "square[0] = fma(value.y, value.y, square[0]);",
                ),
            ],
            &["mixes"],
        ),
    ];
    let mut passed = vec![];
    for (what, def, edits, must) in changed {
        let (mut source, mut header) = (def.source.1.to_owned(), def.header.unwrap().1.to_owned());
        for (from, to) in *edits {
            let n = source.matches(from).count() + header.matches(from).count();
            assert!(n == 1, "{what}: {from:?} is {n} times in {}", def.name);
            (source, header) = (source.replace(from, to), header.replace(from, to));
        }
        let kernel = MetalKernel::new(
            &format!("{}_changed", def.name),
            def.inputs,
            def.outputs,
            &source,
            &header,
            true,
            false,
        )
        .unwrap();
        let on = usize::from(what.contains("the squares"));
        let (s, want) = (&inputs[on], &wants[on]);
        let mut k = TurnKernels::new().unwrap();
        let mut c = Compared::default();
        if def.name == NORM.name {
            k.norm = kernel;
        } else {
            k.project = kernel;
        }
        let p = k.project(s.update(), &s.pre, &fn_, EPS).unwrap();
        let n = k.norm(&p.mix, &weights[0], EPS, true).unwrap();
        c.add("next".into(), &p.next, &want.next);
        c.add("x".into(), n.x().unwrap(), &want.x);
        c.add("a".into(), &n.a, &want.a);
        c.add("mixes".into(), &p.mixes, &want.mixes);
        let counts = c.counts();
        println!("{what}: {counts:?} differ");
        for (name, n) in counts {
            if must.contains(&name.as_str()) && n == 0 {
                passed.push(format!("{what}: {name}"));
            }
        }
    }
    assert!(passed.is_empty(), "not seen: {passed:#?}");
}

/// On the recorded prefill of the reduced model: every turn of two rows or more out of a recorded attention half (into
/// the same layer's MoE), and those from layer 20's MoE into layer 21's attention, against the recorded streams,
/// against the recorded input of the next half where the bundles have it (three prompts at layers 0, 20 and 21), and
/// for the rest against the census kernels.
#[test]
fn turns_match_omlx_bundles() {
    let _g = gpu_lock();
    let (k, chain) = (TurnKernels::new().unwrap(), Chain::new());
    let ffn = crate::fixtures::bundle("prefill_ffn");
    let ffn_of = |scenario: &str, layer: u64| {
        ["s1", "s2", "s3"].contains(&scenario).then(|| {
            leo_mlx::safetensors::load(&ffn.file(&format!("{scenario}/L{layer:02}.safetensors")))
        })
    };
    let mut weights: HashMap<String, Array> = HashMap::new();
    let mut weight = |name: String| {
        weights
            .entry(name.clone())
            .or_insert_with(|| oracle::weight(&name))
            .clone()
    };
    let (mut c, mut recorded, mut rows) = (Compared::default(), 0, vec![]);
    let long = |e: &&serde_json::Value| e["kind"] == "full" && e["rows"].as_i64() > Some(1);
    for e in oracle::entries().iter().filter(long) {
        let (at, layer) = (oracle::label(e), e["layer"].as_u64().unwrap());
        let scenario = e["scenario"].as_str().unwrap();
        let t = oracle::load(e);
        // the MoE before this attention half
        if layer == 21 {
            let f = ffn_of(scenario, 20).unwrap().unwrap();
            let s = Update {
                sum: &f["hc_post.in.x"],
                h: &f["hc_post.in.residual"],
                post: &f["hc_post.in.post"],
                comb: &f["hc_post.in.comb"],
            };
            let (norm, fn_) = (
                weight("layers.21.attn_norm.weight".into()),
                weight("layers.21.hc_attn_fn".into()),
            );
            let pre = &t["block.in.pre"];
            let mut want = chain.turn(s, pre, &norm, &fn_);
            (want.next, want.x) = (t["block.in.h"].clone(), t["attn.in.x"].clone());
            c.turns(
                &k,
                &format!("{at}, from the MoE"),
                s,
                pre,
                [&norm, &fn_],
                &want,
            );
            recorded += 1;
        }
        let s = Update {
            sum: &t["attn.out.partial"],
            h: &t["block.in.h"],
            post: &t["hc_mixes.out.post"],
            comb: &t["hc_mixes.out.comb"],
        };
        let (norm, fn_) = (
            weight(format!("layers.{layer}.ffn_norm.weight")),
            weight(format!("layers.{layer}.hc_ffn_fn")),
        );
        let pre = &t["hc_mixes.out.pre"];
        let mut want = chain.turn(s, pre, &norm, &fn_);
        want.next = t["hc_post.out.h"].clone();
        if [0, 20].contains(&layer)
            && let Some(f) = ffn_of(scenario, layer)
        {
            want.x = f.unwrap()["moe.in.x"].clone();
            recorded += 1;
        }
        c.turns(
            &k,
            &format!("{at}, from the attention"),
            s,
            pre,
            [&norm, &fn_],
            &want,
        );
        rows.push(s.sum.shape()[1]);
        eval(&c.differ.iter().collect::<Vec<_>>()).unwrap();
    }
    rows.sort_unstable();
    println!("turns by rows: {rows:?}, {recorded} with a recorded input of the next half");
    c.assert_none();
    assert_eq!(recorded, 9);
    rows.dedup();
    assert_eq!(rows, [4, 5, 15, 159, 301, 1099, 4095]);
}

#[test]
fn specs_refuse_other_shapes() {
    assert!(norm_spec(&[1, 3, 5100], EPS, true).is_err());
    assert!(norm_spec(&[2, 3, D], EPS, true).is_err());
    assert!(norm_spec(&[1, 0, D], EPS, true).is_err());
    assert!(project_spec(&[1, 1, D], EPS).is_err(), "one row");
    assert!(project_spec(&[1, 2, D], EPS).is_ok());
}
