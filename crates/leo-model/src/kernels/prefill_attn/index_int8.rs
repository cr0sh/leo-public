//! Leo's index scorer (`kernels/leo/index_int8/`): the scores of `omlx_glm_dsa_indexer_scores_nax`, bit for bit, with
//! the dot products in int8 wherever that is exact.
//!
//! An index query or key is 128 4-bit values with power-of-two scales, so nearly every one is `m · 2^e` with whole
//! numbers `|m| <= 127`. For two of those the int32 sum of the products is the fp32 sum. The kernel decides per head for
//! 32 rows × 32 keys: if one of the vectors does not fit, it multiplies the bf16 ones as stock does. The guard and why it
//! is exact: `kernels/leo/index_int8/PROVENANCE.md`.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel};

use super::index::key_row;
use super::{In, Spec, numel, u};
use crate::kernels::def::{KernelDef, check_tensor, kernel_file};

const KEYS: KernelDef = KernelDef {
    name: "leo_index_int8_keys",
    inputs: &["keys", "rows"],
    outputs: &["out", "scales"],
    source: kernel_file!("leo/index_int8/keys.metal"),
    header: None,
};

const QUERIES: KernelDef = KernelDef {
    name: "leo_index_int8_queries",
    inputs: &["q", "vectors"],
    outputs: &["out", "scales"],
    source: kernel_file!("leo/index_int8/queries.metal"),
    header: None,
};

const SCORES: KernelDef = KernelDef {
    name: "leo_index_int8_scores",
    inputs: &["q", "q8", "qs", "k", "k8", "ks", "w", "params"],
    outputs: &["out"],
    source: kernel_file!("leo/index_int8/scores.metal"),
    header: Some(kernel_file!("leo/index_int8/scores.h")),
};

/// Values of an index vector.
const DIM: i32 = 128;

/// One simdgroup for each of `n` vectors, eight in a threadgroup.
fn vector_spec(n: i32, input: In, out: Vec<i32>, scales: Vec<i32>) -> Result<Spec> {
    numel(&[n, DIM])?;
    Ok(Spec {
        template: vec![],
        grid: [u(n * 32), 1, 1],
        threadgroup: [256, 1, 1],
        inputs: vec![input, In::U32(vec![u(n)])],
        outputs: vec![(out, Dtype::U8), (scales, Dtype::F32)],
    })
}

/// `leo_index_int8_keys` of `n` packed keys.
pub(crate) fn keys_spec(n: i32) -> Result<Spec> {
    ensure!(n > 0, "int8 index keys: {n}");
    let packed = In::Array(vec![1, n, key_row(DIM)], Dtype::U8);
    vector_spec(n, packed, vec![n, DIM], vec![n])
}

/// `leo_index_int8_queries` of `rows` query rows of `heads` vectors.
pub(crate) fn queries_spec(rows: i32, heads: i32) -> Result<Spec> {
    ensure!(
        rows > 0 && heads > 0,
        "int8 index queries: {rows} rows, {heads} heads"
    );
    let shape = vec![1, rows, heads, DIM];
    let q = In::Array(shape.clone(), Dtype::BF16);
    vector_spec(numel(&[rows, heads])?, q, shape, vec![1, rows, heads])
}

/// `leo_index_int8_scores` of `rows` query rows from position `start` against `keys` keys: key `j` is visible to the row
/// at position `p` iff `(j + 1) · ratio - 1 <= p`.
pub(crate) fn scores_spec(
    rows: i32,
    heads: i32,
    keys: i32,
    start: i32,
    ratio: i32,
) -> Result<Spec> {
    ensure!(
        rows > 0 && heads > 0 && keys > 0 && start >= 0 && ratio > 0,
        "int8 index scores: {rows} rows of {heads} heads from {start}, {keys} keys, ratio {ratio}"
    );
    numel(&[rows, keys])?;
    numel(&[rows, heads, DIM])?;
    numel(&[keys, DIM])?;
    let q = vec![1, rows, heads, DIM];
    let blocks = |n: i32| u(n).div_ceil(64);
    Ok(Spec {
        template: vec![],
        grid: [blocks(keys) * 128, blocks(rows), 1],
        threadgroup: [128, 1, 1],
        inputs: vec![
            In::Array(q.clone(), Dtype::BF16),
            In::Array(q, Dtype::U8),
            In::Array(vec![1, rows, heads], Dtype::F32),
            In::Array(vec![keys, DIM], Dtype::BF16),
            In::Array(vec![keys, DIM], Dtype::U8),
            In::Array(vec![keys], Dtype::F32),
            In::Array(vec![1, rows, heads], Dtype::F32),
            In::I32(vec![rows, keys, start, ratio, heads]),
        ],
        outputs: vec![(vec![1, rows, keys], Dtype::BF16)],
    })
}

/// Index vectors as bf16 and, where they fit, as int8 times a power of two.
pub(crate) struct Operand {
    /// The bf16 values: queries `[1, L, H, 128]`, keys `[N, 128]`.
    pub values: Array,
    /// The int8 values in the same shape, as u8 bytes; 0 for a vector that does not fit.
    pub int8: Array,
    /// fp32 scale of each vector; 0 for one that does not fit.
    pub scales: Array,
}

/// The kernels, built once and shared by every layer.
pub(crate) struct Int8Kernels {
    keys: MetalKernel,
    queries: MetalKernel,
    scores: MetalKernel,
}

impl Int8Kernels {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            keys: KEYS.build()?,
            queries: QUERIES.build()?,
            scores: SCORES.build()?,
        })
    }

    /// The packed keys `[1, N, 68]` with `values`, what `IndexKernels::unpack_keys` makes of them.
    pub(crate) fn keys(&self, packed: &Array, values: Array) -> Result<Operand> {
        let n = values.shape()[0];
        check_tensor("int8 index keys: bf16", &values, &[n, DIM], Dtype::BF16)?;
        let [int8, scales] = keys_spec(n)?.call_n(&self.keys, &[packed])?;
        Ok(Operand {
            values,
            int8,
            scales,
        })
    }

    /// The query rows `[1, L, H, 128]` bf16.
    pub(crate) fn queries(&self, q: &Array) -> Result<Operand> {
        let s = q.shape();
        ensure!(s.len() == 4, "int8 index queries: {s:?}");
        let [int8, scales] = queries_spec(s[1], s[2])?.call_n(&self.queries, &[q])?;
        Ok(Operand {
            values: q.clone(),
            int8,
            scales,
        })
    }

    /// The bf16 scores `[1, L, N]` of the query rows `q`, row `i` at position `start + i`, with the head weights
    /// `[1, L, H]` fp32, against the keys `k`; -inf for a key that is not visible. `IndexKernels::nax_scores`' bytes.
    pub(crate) fn scores(
        &self,
        q: &Operand,
        k: &Operand,
        weights: &Array,
        start: i32,
        ratio: i32,
    ) -> Result<Array> {
        let s = q.values.shape();
        ensure!(s.len() == 4, "int8 index scores: q {s:?}");
        let spec = scores_spec(s[1], s[2], k.values.shape()[0], start, ratio)?;
        let [out] = spec.call_n(
            &self.scores,
            &[
                &q.values, &q.int8, &q.scales, &k.values, &k.int8, &k.scales, weights,
            ],
        )?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use half::bf16;
    use leo_mlx::ops;

    use super::super::index::IndexKernels;
    use super::*;
    use crate::cache::host_bytes;
    use crate::dspark::verify::tests::assert_bits;
    use crate::probe::Rng;

    const HEADS: usize = 32;
    const D: usize = DIM as usize;
    /// The fp4 magnitudes by code.
    const FP4: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

    // ---- the guard, on the CPU ----

    /// The guard as it is defined: `v` as whole numbers and their scale, or None when it does not fit.
    fn split(v: &[f64]) -> Option<(Vec<i8>, f32)> {
        let mut e = 50;
        for x in v.iter().filter(|x| **x != 0.0) {
            if !x.is_finite() {
                return None;
            }
            // Every fp4 or bf16 value but 0 is a normal f64.
            let digits = x.to_bits() & ((1 << 52) - 1) | 1 << 52;
            let power = (x.to_bits() >> 52 & 0x7ff) as i32 - 1075;
            e = e.min(power + digits.trailing_zeros() as i32);
        }
        let scale = 2f64.powi(e);
        let m = |x: &f64| {
            let m = x / scale;
            assert_eq!(m.fract(), 0.0);
            (m.abs() <= 127.0).then_some(m as i8)
        };
        let m = v.iter().map(m).collect::<Option<Vec<i8>>>()?;
        (e >= -60).then_some((m, scale as f32))
    }

    fn key_values(packed: &[u8]) -> Vec<f64> {
        (0..D)
            .map(|d| {
                let code = packed[d / 2] >> (d % 2 * 4) & 15;
                let v =
                    FP4[usize::from(code & 7)] * 2f64.powi(i32::from(packed[D / 2 + d / 32]) - 127);
                if code & 8 == 0 { v } else { -v }
            })
            .collect()
    }

    /// Fails unless `got` is what [`split`] makes of each vector. How many fit.
    fn check_split(what: &str, got: [&Array; 2], want: &[Vec<f64>]) -> usize {
        let (int8, scales) = (host_bytes(got[0]).unwrap(), got[1].to_vec::<f32>().unwrap());
        assert_eq!((int8.len(), scales.len()), (want.len() * D, want.len()));
        let mut fit = 0;
        for (i, v) in want.iter().enumerate() {
            let split = split(v);
            fit += usize::from(split.is_some());
            let (m, scale) = split.unwrap_or((vec![0; D], 0.0));
            assert_eq!(scales[i], scale, "{what} {i}: scale of {v:?}");
            let got: Vec<i8> = int8[i * D..][..D].iter().map(|&b| b as i8).collect();
            assert_eq!(got, m, "{what} {i}: {v:?}");
        }
        fit
    }

    #[test]
    fn specs() {
        let s = scores_spec(65, 32, 129, 7, 2).unwrap();
        assert_eq!((s.grid, s.threadgroup), ([384, 2, 1], [128, 1, 1]));
        assert_eq!(s.outputs, [(vec![1, 65, 129], Dtype::BF16)]);
        assert_eq!(s.inputs[7], In::I32(vec![65, 129, 7, 2, 32]));
        let k = keys_spec(5).unwrap();
        assert_eq!((k.grid, k.threadgroup), ([160, 1, 1], [256, 1, 1]));
        assert_eq!(queries_spec(3, 32).unwrap().grid, [3 * 32 * 32, 1, 1]);
        assert!(keys_spec(0).is_err() && queries_spec(0, 32).is_err());
        assert!(scores_spec(1, 32, 1, 0, 0).is_err() && scores_spec(0, 32, 1, 0, 1).is_err());
        // The offsets of the kernels are 32-bit.
        assert!(keys_spec(1 << 24).is_err() && scores_spec(1 << 19, 32, 1, 0, 1).is_err());
    }

    // ---- prepared keys and queries ----

    /// `n` random codes, four bits each, two in a byte.
    fn codes(r: &mut Rng, n: usize) -> Vec<u8> {
        let words = (0..n.div_ceil(16)).flat_map(|_| r.next_u64().to_le_bytes());
        words.take(n / 2).collect()
    }

    fn below(r: &mut Rng, n: u64) -> u64 {
        (r.next_u64() >> 20) % n
    }

    /// Every scale byte alone, beside ordinary groups, beside and on groups of zeros of both signs, and with even
    /// codes; every pair of magnitudes up to seven powers of two apart.
    #[test]
    fn keys_match_the_guard() {
        let _gpu = leo_mlx::test::gpu_lock();
        let mut r = Rng::new(1);
        let mut packed: Vec<u8> = vec![];
        for s in 0..=255u8 {
            let zeros = |c: Vec<u8>| -> Vec<u8> { c.iter().map(|b| b & 0x88).collect() };
            let even = |c: Vec<u8>| -> Vec<u8> { c.iter().map(|b| b & 0xee).collect() };
            for (rest, scales) in [
                (codes(&mut r, 96), [s; 4]),
                (codes(&mut r, 96), [s, 126, 127, 128]),
                (zeros(codes(&mut r, 96)), [s, 0, 255, 90]),
                (even(codes(&mut r, 96)), [s; 4]),
            ] {
                let first = codes(&mut r, 32);
                packed.extend(if rest.iter().all(|b| b & 0x11 == 0) {
                    even(first)
                } else {
                    first
                });
                packed.extend(rest);
                packed.extend(scales);
            }
            // The scale of zeros changes nothing.
            packed.extend(zeros(codes(&mut r, 32)));
            packed.extend(codes(&mut r, 32));
            packed.extend(zeros(codes(&mut r, 64)));
            packed.extend([s, 130, s, 255 - s]);
            packed.extend(zeros(codes(&mut r, 128)));
            packed.extend([s; 4]);
        }
        for apart in 0..8u8 {
            for pair in 0..64u8 {
                let mut key = [0; 68];
                (key[usize::from(pair % 16)], key[40]) = (pair & 7, (pair >> 3 | 8) << 4);
                key[64..].copy_from_slice(&[120 + apart, 3, 120, 200]);
                packed.extend(key);
            }
        }
        let n = packed.len() / 68;
        let array = Array::from_slice(&packed, &[1, n as i32, 68]);
        let today = IndexKernels::new().unwrap().unpack_keys(&array).unwrap();
        let k = Int8Kernels::new().unwrap().keys(&array, today).unwrap();
        let want: Vec<Vec<f64>> = packed.chunks(68).map(key_values).collect();
        let fit = check_split("key", [&k.int8, &k.scales], &want);
        assert!(fit > 600 && n - fit > 600, "{fit} of {n} fit");
        // Where a key fits, stock's bf16 key has the same values, zeros under any scale included.
        let today = k.values.to_vec::<bf16>().unwrap();
        for (i, v) in want.iter().enumerate().filter(|(_, v)| split(v).is_some()) {
            let row = &today[i * D..][..D];
            let same = row.iter().zip(v).all(|(a, b)| a.to_f64() == *b);
            assert!(same, "key {i}: {row:?} is not {v:?}");
        }
    }

    /// Vectors at the guard's edges, the values that never fit, every power of two, and random 4-bit ones.
    #[test]
    fn queries_match_the_guard() {
        let _gpu = leo_mlx::test::gpu_lock();
        let mut r = Rng::new(2);
        let p = |e: i32| 2f64.powi(e);
        let mut vectors: Vec<Vec<bf16>> = vec![];
        let mut put = |r: &mut Rng, values: &[f64]| {
            let mut v = vec![bf16::ZERO; D];
            for x in values {
                let at = below(r, D as u64) as usize;
                v[at] = bf16::from_f64(*x);
                assert!(v[at].to_f64() == *x || x.is_nan(), "{x} is no bf16");
            }
            vectors.push(v);
        };
        for (fits, values) in [
            (true, &[127.0, -1.0][..]),
            (false, &[128.0, 1.0]),
            (true, &[-128.0, 2.0]),
            (true, &[p(-60)]),
            (true, &[127.0 * p(-60)]),
            (false, &[p(-61)]),
            (false, &[127.0 * p(-61)]),
            (false, &[1.0, p(-61)]),
            (true, &[p(50)]),
            (true, &[p(56), p(50)]),
            (true, &[-127.0 * p(50)]),
            (false, &[p(57)]),
            (false, &[p(57), p(51)]),
            (false, &[255.0]),
            (false, &[p(127)]),
            (true, &[-0.0]),
            (true, &[0.0, -0.0, 3.0]),
            (false, &[f64::NAN]),
            (false, &[f64::NAN, 1.0]),
            (false, &[f64::INFINITY]),
            (false, &[1.0, f64::NEG_INFINITY]),
            (false, &[p(-133)]),
            (false, &[1.0, -127.0 * p(-133)]),
            (false, &[p(-126)]),
        ] {
            assert_eq!(split(values).is_some(), fits, "{values:?}");
            // Alone in its places, several times: a later value may take an earlier one's.
            (0..4).for_each(|_| put(&mut r, values));
        }
        for x in 1..=0xffu16 {
            for _ in 0..8 {
                let mut v = vec![bf16::ZERO; D];
                let odd = below(&mut r, 128) as u16;
                v[below(&mut r, 64) as usize] = bf16::from_bits(x << 7 | odd & 0x70);
                let y = x.saturating_sub(below(&mut r, 9) as u16);
                v[64 + below(&mut r, 64) as usize] =
                    bf16::from_bits(0x8000 | y << 7 | odd << 5 & 0x60);
                vectors.push(v);
            }
        }
        for _ in 0..500 {
            let codes = codes(&mut r, D);
            let scales = [0; 4].map(|_| 127 - below(&mut r, 5) as u8);
            let v = key_values(&[codes, scales.to_vec()].concat());
            vectors.push(v.into_iter().map(bf16::from_f64).collect());
        }
        while !vectors.len().is_multiple_of(HEADS) {
            vectors.push(vec![bf16::from_bits(0x8000); D]);
        }
        let shape = [1, (vectors.len() / HEADS) as i32, HEADS as i32, DIM];
        let q = Array::from_slice(&vectors.concat(), &shape);
        let q = Int8Kernels::new().unwrap().queries(&q).unwrap();
        assert_eq!(
            (q.int8.shape(), q.scales.shape()),
            (shape.to_vec(), shape[..3].to_vec())
        );
        let want: Vec<Vec<f64>> = vectors
            .iter()
            .map(|v| v.iter().map(|x| x.to_f64()).collect())
            .collect();
        let fit = check_split("query", [&q.int8, &q.scales], &want);
        assert!(
            fit > 500 && want.len() - fit > 500,
            "{fit} of {} fit",
            want.len()
        );
    }

    // ---- scores ----

    /// Query rows, packed keys and head weights on the host.
    struct Case {
        q: Vec<bf16>,
        packed: Vec<u8>,
        w: Vec<f32>,
    }

    /// A random 4-bit vector, packed: groups up to `apart` powers of two from each other. At most 3 always fits.
    fn vector(r: &mut Rng, apart: u64) -> Vec<u8> {
        let mut v = codes(r, D);
        let base = 118 + below(r, 12);
        v.extend([0; 4].map(|_| (base + below(r, apart + 1)) as u8));
        v
    }

    impl Case {
        fn new(seed: u64, rows: usize, keys: usize, q_apart: u64, k_apart: u64) -> Self {
            let mut r = Rng::new(seed);
            let table: Vec<bf16> = (0..256 * 16)
                .map(|i| {
                    let v = FP4[i & 7] * 2f64.powi((i >> 4) as i32 - 127);
                    bf16::from_f64(if i & 8 == 0 { v } else { -v })
                })
                .collect();
            let mut q = Vec::with_capacity(rows * HEADS * D);
            for _ in 0..rows * HEADS {
                let v = vector(&mut r, q_apart);
                for d in 0..D {
                    let code = v[d / 2] >> (d % 2 * 4) & 15;
                    q.push(table[usize::from(v[D / 2 + d / 32]) << 4 | usize::from(code)]);
                }
            }
            let packed = (0..keys).flat_map(|_| vector(&mut r, k_apart)).collect();
            // Over 2^-20 .. 2^10: the head sums round, so their order shows.
            let w = (0..rows * HEADS)
                .map(|_| {
                    let v = (below(&mut r, 1 << 24) as f32 / (1 << 23) as f32) - 1.0;
                    v * 2f32.powi(below(&mut r, 31) as i32 - 20)
                })
                .collect();
            Self { q, packed, w }
        }

        fn rows(&self) -> i32 {
            (self.w.len() / HEADS) as i32
        }

        fn q(&self) -> Array {
            Array::from_slice(&self.q, &[1, self.rows(), HEADS as i32, DIM])
        }

        fn weights(&self) -> Array {
            Array::from_slice(&self.w, &[1, self.rows(), HEADS as i32])
        }

        /// Its first `rows` rows and `keys` keys.
        fn head(&self, rows: usize, keys: usize) -> Self {
            Self {
                q: self.q[..rows * HEADS * D].to_vec(),
                packed: self.packed[..keys * 68].to_vec(),
                w: self.w[..rows * HEADS].to_vec(),
            }
        }
    }

    struct Bench {
        k: Int8Kernels,
        index: IndexKernels,
    }

    impl Bench {
        fn new() -> Self {
            Self {
                k: Int8Kernels::new().unwrap(),
                index: IndexKernels::new().unwrap(),
            }
        }

        /// Stock's NAX scorer. It rounds its scores to bf16, so the cast changes nothing.
        fn today(&self, q: &Operand, k: &Operand, w: &Array, start: i32, ratio: i32) -> Array {
            let scores = self
                .index
                .nax_scores(&q.values, &k.values, w, start, ratio, 0);
            ops::astype(&scores.unwrap(), Dtype::BF16).unwrap()
        }
        fn operands(&self, c: &Case) -> (Operand, Operand) {
            let packed = Array::from_slice(&c.packed, &[1, (c.packed.len() / 68) as i32, 68]);
            let values = self.index.unpack_keys(&packed).unwrap();
            let q = self.k.queries(&c.q()).unwrap();
            (q, self.k.keys(&packed, values).unwrap())
        }

        /// The int8 scorer's bytes are today's. The share of its tiles × heads whose vectors all fit.
        fn check(&self, what: &str, c: &Case, start: i32, ratio: i32) -> f64 {
            let (q, k) = self.operands(c);
            let w = c.weights();
            let want = self.today(&q, &k, &w, start, ratio);
            let got = self.k.scores(&q, &k, &w, start, ratio).unwrap();
            assert_bits(what, &got, &want);
            let fit = Fit::new(&q, &k);
            let all = fit.blocks.len() * fit.tiles.len();
            let on = |v: &[bool]| v.iter().filter(|x| **x).count();
            (on(&fit.blocks) * on(&fit.tiles)) as f64 / all as f64
        }
    }

    /// Which vectors fit, as the scorer groups them: 32 rows of a head (block × head), 32 keys.
    struct Fit {
        blocks: Vec<bool>,
        tiles: Vec<bool>,
    }

    impl Fit {
        fn new(q: &Operand, k: &Operand) -> Self {
            let (qs, ks) = (
                q.scales.to_vec::<f32>().unwrap(),
                k.scales.to_vec::<f32>().unwrap(),
            );
            let blocks = qs
                .chunks(32 * HEADS)
                .flat_map(|b| {
                    (0..HEADS).map(|h| b.iter().skip(h).step_by(HEADS).all(|s| *s != 0.0))
                })
                .collect();
            let tiles = ks.chunks(32).map(|t| t.iter().all(|s| *s != 0.0)).collect();
            Self { blocks, tiles }
        }
    }

    /// Today's bytes at every row count around the kernel's blocks and key counts off its tiles, both ratios, with a
    /// part of the keys not visible yet, on vectors of which some do not fit.
    #[test]
    fn scores_match_today() {
        let _gpu = leo_mlx::test::gpu_lock();
        let b = Bench::new();
        let mut all = Case::new(3, 500, 300, 3, 3);
        let spoil = Case::new(4, 500, 300, 6, 6);
        // One vector in 200, and one key in 60.
        for at in (7..500 * HEADS).step_by(201) {
            all.q[at * D..][..D].copy_from_slice(&spoil.q[at * D..][..D]);
        }
        for at in (5..300).step_by(61) {
            all.packed[at * 68..][..68].copy_from_slice(&spoil.packed[at * 68..][..68]);
        }
        let mut shares = vec![];
        for (i, rows) in [1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 500]
            .into_iter()
            .enumerate()
        {
            for ratio in [1, 2] {
                let keys = [97, 300, 160][(i + ratio) % 3];
                let start = (ratio * (keys - 50)) as i32;
                let what = format!("{rows} rows, {keys} keys, ratio {ratio}");
                shares.push(b.check(&what, &all.head(rows, keys), start, ratio as i32));
            }
        }
        assert!(shares.iter().any(|s| (0.2..0.8).contains(s)), "{shares:?}");
    }

    /// Today's bytes when every vector fits, one key or one query vector does not, none does, with every scale byte in
    /// the keys, with NaN, infinities, subnormals and zeros in the queries, and with such weights.
    #[test]
    fn scores_match_today_beyond_the_guard() {
        let _gpu = leo_mlx::test::gpu_lock();
        let b = Bench::new();
        let fits = || Case::new(5, 70, 130, 3, 3);
        let (tiles, blocks) = (5.0, 3.0 * HEADS as f64);
        assert_eq!(b.check("every vector fits", &fits(), 200, 2), 1.0);
        let mut c = fits();
        c.packed[40 * 68] = 0x21;
        c.packed[40 * 68 + 64..][..4].copy_from_slice(&[150, 120, 120, 120]);
        assert_eq!(b.check("one key does not", &c, 200, 2), 1.0 - 1.0 / tiles);
        let mut c = fits();
        c.q[(33 * HEADS + 9) * D + 77] = bf16::from_f32(2f32.powi(-70));
        assert_eq!(
            b.check("one query vector does not", &c, 200, 2),
            1.0 - 1.0 / blocks
        );
        let mut c = fits();
        for key in c.packed.chunks_mut(68) {
            (key[0], key[16]) = (1, 2);
            key[64..66].copy_from_slice(&[110, 130]);
        }
        assert_eq!(b.check("no key fits", &c, 200, 2), 0.0);

        let mut c = Case::new(6, 70, 512, 3, 3);
        for (s, key) in c.packed.chunks_mut(68).enumerate() {
            key[64 + s % 4] = (s % 256) as u8;
            if s % 3 == 0 {
                key[..64].iter_mut().for_each(|b| *b &= 0x88);
            }
            if s >= 256 {
                key[64..].fill((s % 256) as u8);
            }
        }
        let special = [0x7fc0, 0xffff, 0x7f80, 0xff80, 1, 0x807f, 0x8000, 0x7f7f];
        let mut r = Rng::new(7);
        for _ in 0..200 {
            let at = below(&mut r, c.q.len() as u64) as usize;
            c.q[at] = bf16::from_bits(special[at % 8]);
        }
        for h in [0, 5 * HEADS + 3, 40 * HEADS] {
            c.q[h * D..][..D].fill(bf16::from_bits(0x8000));
        }
        let share = b.check("special queries, every key scale", &c, 1000, 2);
        assert!((0.01..0.6).contains(&share), "{share}");
        for (i, v) in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            1e-42,
            f32::MAX,
        ]
        .into_iter()
        .enumerate()
        {
            c.w[i * 9 * HEADS + i] = v;
        }
        b.check("special weights too", &c, 1000, 2);
        let mut c = fits();
        for (i, v) in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            1e-42,
            f32::MAX,
        ]
        .into_iter()
        .enumerate()
        {
            c.w[i * 9 * HEADS + i] = v;
        }
        assert_eq!(b.check("special weights", &c, 200, 2), 1.0);
    }

    /// Today's bytes at both ends of the guard, in int8 throughout: units of 2^-120, 2^-10 and 2^100, the sums far from 0.
    #[test]
    fn scores_match_today_at_the_ends_of_the_guard() {
        let _gpu = leo_mlx::test::gpu_lock();
        let b = Bench::new();
        let (rows, keys) = (40, 70);
        let mut r = Rng::new(10);
        for q_end in [-60, 50] {
            for k_end in [-60, 50] {
                let what = format!("queries at 2^{q_end}, keys at 2^{k_end}");
                // Whole numbers to 127, an odd one among them.
                let mut q: Vec<bf16> = (0..rows * HEADS * D)
                    .map(|_| (below(&mut r, 255) as f64 - 127.0) * 2f64.powi(q_end))
                    .map(bf16::from_f64)
                    .collect();
                q.iter_mut()
                    .step_by(D)
                    .for_each(|x| *x = bf16::from_f64(127.0 * 2f64.powi(q_end)));
                // Halves of 2^-59 are 2^-60. From 2^50 on the exponent stays 50: numbers to 12 · 2^3.
                let packed = (0..keys).flat_map(|_| {
                    let mut key = codes(&mut r, D);
                    key[0] = 0x71;
                    key.extend([0; 4].map(|_| match k_end {
                        50 => 178 + below(&mut r, 4) as u8,
                        _ => 68,
                    }));
                    key
                });
                let packed = packed.collect();
                let w = (0..rows * HEADS)
                    .map(|_| 1.0 + below(&mut r, 256) as f32 / 256.0)
                    .collect();
                let c = Case { q, packed, w };
                assert_eq!(b.check(&what, &c, 200, 1), 1.0, "{what}");
                let (q, k) = b.operands(&c);
                for (scales, end) in [(&q.scales, q_end), (&k.scales, k_end)] {
                    let scales = scales.to_vec::<f32>().unwrap();
                    assert!(scales.iter().all(|s| *s == 2f32.powi(end)), "{what}");
                }
                let s = b.k.scores(&q, &k, &c.weights(), 200, 1).unwrap();
                let s = s.to_vec::<bf16>().unwrap();
                assert!(
                    s.iter().all(|s| s.is_finite() && s.to_f32() > 0.0),
                    "{what}"
                );
            }
        }
    }
    /// The int8 path runs exactly where every vector fits: with int8 keys of zeros a head's dot products are 0 there and
    /// today's elsewhere. A wrong scale, and a scale for a vector that does not fit, change the scores.
    #[test]
    fn int8_is_used_where_it_fits() {
        let _gpu = leo_mlx::test::gpu_lock();
        let b = Bench::new();
        let mut c = Case::new(8, 70, 130, 3, 3);
        let spoil = Case::new(9, 70, 130, 7, 7);
        for at in (5..70 * HEADS).step_by(97) {
            c.q[at * D..][..D].copy_from_slice(&spoil.q[at * D..][..D]);
        }
        c.packed[40 * 68..41 * 68].copy_from_slice(&spoil.packed[40 * 68..41 * 68]);
        let (q, mut k) = b.operands(&c);
        let fit = Fit::new(&q, &k);
        assert!(
            !fit.tiles[1] && fit.tiles[0] && fit.tiles[4],
            "{:?}",
            fit.tiles
        );
        let bits = |a: &Array| -> Vec<u16> {
            a.to_vec::<bf16>()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect()
        };
        let one = |h: usize| {
            let w: Vec<f32> = (0..70 * HEADS).map(|i| f32::from(i % HEADS == h)).collect();
            Array::from_slice(&w, &[1, 70, HEADS as i32])
        };
        let int8 = std::mem::replace(&mut k.int8, ops::zeros(&[130, DIM], Dtype::U8).unwrap());
        let (mut zeroed, mut kept) = (0, 0);
        for h in 0..HEADS {
            let want = bits(&b.today(&q, &k, &one(h), 300, 2));
            let got = bits(&b.k.scores(&q, &k, &one(h), 300, 2).unwrap());
            for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                let (row, key) = (i / 130, i % 130);
                let fits = fit.blocks[row / 32 * HEADS + h] && fit.tiles[key / 32];
                assert_eq!(
                    *got,
                    if fits { 0 } else { *want },
                    "head {h} row {row} key {key}"
                );
                if *want != 0 {
                    *(if fits { &mut zeroed } else { &mut kept }) += 1;
                }
            }
        }
        assert!(
            zeroed > 10_000 && kept > 10_000,
            "{zeroed} zeroed, {kept} kept"
        );

        k.int8 = int8;
        let w = c.weights();
        let want = bits(&b.today(&q, &k, &w, 300, 2));
        let scales = k.scales.to_vec::<f32>().unwrap();
        assert_eq!(bits(&b.k.scores(&q, &k, &w, 300, 2).unwrap()), want);
        for (key, scale) in [(7, 2.0 * scales[7]), (40, 1.0)] {
            let mut s = scales.clone();
            s[key] = scale;
            k.scales = Array::from_slice(&s, &[130]);
            let got = bits(&b.k.scores(&q, &k, &w, 300, 2).unwrap());
            let wrong = |c: usize| {
                (0..70)
                    .filter(|r| got[r * 130 + c] != want[r * 130 + c])
                    .count()
            };
            assert!(wrong(key) > 20, "key {key}: {} rows changed", wrong(key));
            assert_eq!((0..130).filter(|c| *c != key).map(wrong).sum::<usize>(), 0);
        }
    }
}
