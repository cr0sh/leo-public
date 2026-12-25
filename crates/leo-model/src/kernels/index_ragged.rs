//! Ragged index scores (`kernels/leo/index_ragged/`, Leo's own kernels outside the census): one index layer's scores
//! for the query rows of B <= 8 streams in one dispatch, each stream against its own packed keys (all of them, or
//! each row's own candidates), as `[1, N, widest]` f32 for one `deepseek_v41_index_select` over all N rows.
//!
//! - `leo_index_ragged_full` (no candidates), grid (key chunk, stream): a chunk's keys are decoded once into
//!   threadgroup memory and serve every row of the stream (the native kernel decodes a key tile once per row);
//! - `leo_index_ragged_cand` (candidates), grid (candidate tiles, row): `leo_packed_index_nax_cand` with each row's
//!   stream, keys and position from meta.
//!
//! Both run the dot products on the NAX matmul in `leo_packed_index_nax_cand`'s layout and keep the native kernel's
//! (`deepseek_v41_packed_index_mma`, [`IndexScores`](crate::kernels::index::IndexScores)) rounding points, 8-head
//! trees and cross-tree order, so a row's scores are its stream's native scores bit for bit (with nax_cand's caveat:
//! a 128-term fp4 dot is exact in f32 in any order while its scale groups' partial sums fit 24 bits). Each stream's
//! keys are bound as they are (inputs k0..k7); only the query rows, head weights and candidate rows are joined.

use anyhow::{Result, anyhow, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg, ops};

use super::def::{KernelDef, kernel_file};
use crate::kernels::index::IndexSelect;

/// The most streams one call takes (one key input each).
pub(crate) const MAX_STREAMS: usize = 8;
/// The index head dim the kernels take, and its packed key row (fp4 codes, then one e8m0 scale per 32).
const DIM: i32 = 128;
const KEY_ROW: i32 = DIM / 2 + DIM / 32;
/// The most keys of a stream in full-scan mode: one scores chunk of the decode path (`decode::index::CHUNK_KEYS`);
/// a row past it keeps the chunked path.
pub(crate) const MAX_KEYS: i32 = 524_288;
/// The placeholder inputs' length (inputs under 8 elements are bound in the constant address space).
const DUMMY_LEN: usize = 8;
/// meta: a header of 4, 4 per stream slot, 2 per row (see `index_ragged.h`).
const META_HEAD: usize = 4 + 4 * MAX_STREAMS;

/// Full-scan kernel: 32-key tiles per decoded key group and at most this many key groups per threadgroup, with one
/// simdgroup per row ([`full_sg`]): as fast as any of 4/8 simdgroups x 1..3 tiles x 2..16 groups at 6x5, 5x6 and 8x4
/// rows, 16K and 128K keys (one Mac, 2026-12-05; within the run's noise). Narrower layers take fewer groups
/// ([`full_iters`]).
const FULL_TT: i32 = 2;
const FULL_ITERS: i32 = 4;
/// Key chunks per stream the full-scan kernel keeps at least, as far as [`FULL_ITERS`] allows.
const FULL_MIN_CHUNKS: i32 = 16;
/// Candidate kernel: simdgroups per threadgroup and 32-key tiles per simdgroup (nax_cand's).
const CAND_SG: i32 = 4;
const CAND_TILES: i32 = 8;

const HEADER: &str = concat!(
    include_str!("../../../../kernels/leo/leo_packed_index_nax_cand.h"),
    include_str!("../../../../kernels/leo/index_ragged/index_ragged.h")
);

const FULL_INPUTS: &[&str] = &[
    "q", "weights", "k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "meta",
];
const CAND_INPUTS: &[&str] = &[
    "q",
    "weights",
    "k0",
    "k1",
    "k2",
    "k3",
    "k4",
    "k5",
    "k6",
    "k7",
    "candidates",
    "meta",
];

/// One stream's rows of an index layer's queries, as [`IndexScores::call`](crate::kernels::index::IndexScores::call)
/// takes them: row i at position `start + i`, keys `key_start..key_start + n` of the layer's cache.
#[derive(Clone, Copy)]
pub(crate) struct RaggedIndexRows<'a> {
    /// R.
    pub rows: i32,
    /// u8 [1, n, 68].
    pub keys: &'a Array,
    pub start: i32,
    pub key_start: i32,
    /// i32 [1, R, m] key ids, -1 for none; all streams of a call have them or none does.
    pub candidates: Option<&'a Array>,
}

/// The scores of a ragged call: `scores` f32 [1, N, widest], the streams' rows in order, row j of stream s holding
/// its `widths[s]` native scores then -inf; with candidates, `candidates` i32 [1, N, widest] (padded with -1).
pub(crate) struct RaggedScores {
    pub scores: Array,
    pub candidates: Option<Array>,
    pub rows: Vec<i32>,
    pub widths: Vec<i32>,
}

impl RaggedScores {
    fn widest(&self) -> i32 {
        self.scores.shape()[2]
    }

    /// Each stream's rows of `ids` i32 [1, N, C], a selection over all rows of these scores: the last `own` of its
    /// width columns, which are its own selection. A row's -inf padding is never selected ahead of its own scores, and
    /// `index_select` writes the unselected count's -1s first, then the selected ids in position order.
    pub(crate) fn split(&self, ids: &Array, own: impl Fn(i32) -> i32) -> Result<Vec<Array>> {
        let count = ids.shape()[2];
        let mut first = 0;
        let mut out = Vec::with_capacity(self.rows.len());
        for (&r, &w) in self.rows.iter().zip(&self.widths) {
            out.push(ops::slice(
                ids,
                &[0, first, count - own(w)],
                &[1, first + r, count],
                &[1, 1, 1],
            )?);
            first += r;
        }
        Ok(out)
    }

    /// Stream `s`'s scores f32 [1, R_s, widths[s]]: what `IndexScores::call` gives for it alone.
    pub(crate) fn stream(&self, s: usize) -> Result<Array> {
        ensure!(
            s < self.rows.len(),
            "ragged scores: stream {s} of {}",
            self.rows.len()
        );
        let first: i32 = self.rows[..s].iter().sum();
        ops::slice(
            &self.scores,
            &[0, first, 0],
            &[1, first + self.rows[s], self.widths[s]],
            &[1, 1, 1],
        )
    }
}

/// The two kernels, built once per model.
pub(crate) struct IndexRagged {
    full: MetalKernel,
    cand: MetalKernel,
    dummy: Array,
}

fn checked(what: &str, a: &Array, shape: &[i32], dtype: Dtype) -> Result<()> {
    ensure!(
        a.dtype() == dtype && a.shape() == shape,
        "ragged index scores: {what} {:?} {:?}, expected {dtype:?} {shape:?}",
        a.dtype(),
        a.shape()
    );
    Ok(())
}

/// Simdgroups of the full-scan kernel for streams of at most `rows` rows: one per row (2 ..= 8).
fn full_sg(rows: i32) -> i32 {
    rows.clamp(2, 8)
}

/// Key groups per threadgroup of the full-scan kernel at `widest` keys: [`FULL_ITERS`], or fewer (1 or 2) so that a
/// narrow layer still has [`FULL_MIN_CHUNKS`] chunks per stream. The chunking does not change any score.
fn full_iters(widest: i32) -> i32 {
    let fit = widest / (32 * FULL_TT * FULL_MIN_CHUNKS);
    if fit >= FULL_ITERS {
        FULL_ITERS
    } else if fit >= 2 {
        2
    } else {
        1
    }
}

fn u(n: i32) -> Result<u32> {
    Ok(u32::try_from(n)?)
}

impl IndexRagged {
    pub(crate) fn new() -> Result<Self> {
        let dummy = ops::zeros(&[i32::try_from(DUMMY_LEN)?], Dtype::U8)?;
        leo_mlx::eval(&[&dummy])?;
        Ok(Self {
            full: KernelDef {
                name: "leo_index_ragged_full",
                inputs: FULL_INPUTS,
                outputs: &["scores"],
                source: kernel_file!("leo/index_ragged/full.metal"),
                header: Some(("leo/index_ragged/index_ragged.h", HEADER)),
            }
            .build()?,
            cand: KernelDef {
                name: "leo_index_ragged_cand",
                inputs: CAND_INPUTS,
                outputs: &["scores"],
                source: kernel_file!("leo/index_ragged/cand.metal"),
                header: Some(("leo/index_ragged/index_ragged.h", HEADER)),
            }
            .build()?,
            dummy,
        })
    }

    /// The index scores of every stream's rows at a layer of key ratio `ratio`, in one dispatch, for the streams'
    /// queries q bf16 [1, N, H, 128] (fp4-rounded) and head weights f32 [1, N, H], their rows in order: row j of stream
    /// s is [`IndexScores::call`](crate::kernels::index::IndexScores::call)`(q_s, keys_s, weights_s, start_s, ratio,
    /// candidates_s, key_start_s)`'s row j bit for bit, followed by -inf up to the widest stream's width.
    pub(crate) fn scores(
        &self,
        q: &Array,
        weights: &Array,
        streams: &[RaggedIndexRows],
        ratio: i32,
    ) -> Result<RaggedScores> {
        let b = streams.len();
        ensure!(
            (1..=MAX_STREAMS).contains(&b) && ratio > 0,
            "ragged index scores: {b} streams (1 ..= {MAX_STREAMS}), ratio {ratio}"
        );
        let cand = streams[0].candidates.is_some();
        let heads = q.shape().get(2).copied().unwrap_or(0);
        ensure!(
            (8..=32).contains(&heads),
            "ragged index scores: {heads} heads (8 ..= 32)"
        );
        let mut rows = Vec::with_capacity(b);
        let mut widths = Vec::with_capacity(b);
        for (s, st) in streams.iter().enumerate() {
            let r = st.rows;
            ensure!(r > 0, "ragged index scores: stream {s} without rows");
            let n = st.keys.shape().get(1).copied().unwrap_or(0);
            checked("keys", st.keys, &[1, n, KEY_ROW], Dtype::U8)?;
            ensure!(
                st.start >= 0 && st.key_start >= 0 && st.candidates.is_some() == cand,
                "ragged index scores: stream {s}: start {} key_start {}, candidates {}",
                st.start,
                st.key_start,
                st.candidates.is_some()
            );
            let width = match st.candidates {
                Some(c) => {
                    let m = c.shape().get(2).copied().unwrap_or(0);
                    checked("candidates", c, &[1, r, m], Dtype::I32)?;
                    m
                }
                None => {
                    ensure!(
                        n <= MAX_KEYS,
                        "ragged index scores: stream {s}: {n} keys past one scores chunk"
                    );
                    n
                }
            };
            rows.push(r);
            widths.push(width);
        }
        let total: i32 = rows.iter().sum();
        checked("q", q, &[1, total, heads, DIM], Dtype::BF16)?;
        checked("weights", weights, &[1, total, heads], Dtype::F32)?;
        let widest = widths.iter().copied().max().unwrap_or(0);
        if widest == 0 {
            return Ok(RaggedScores {
                scores: ops::zeros(&[1, total, 0], Dtype::F32)?,
                candidates: cand
                    .then(|| ops::zeros(&[1, total, 0], Dtype::I32))
                    .transpose()?,
                rows,
                widths,
            });
        }
        let join = |xs: Vec<&Array>| -> Result<Array> {
            if xs.len() == 1 {
                Ok(xs[0].clone())
            } else {
                ops::concatenate(&xs, 1)
            }
        };
        let mut meta = vec![0i32; META_HEAD + 2 * usize::try_from(total)?];
        let iters = if cand { 0 } else { full_iters(widest) };
        meta[..4].copy_from_slice(&[i32::try_from(b)?, total, widest, iters]);
        let mut first = 0;
        for (s, st) in streams.iter().enumerate() {
            let e = 4 + 4 * s;
            meta[e..e + 4].copy_from_slice(&[first, rows[s], st.keys.shape()[1], st.key_start]);
            for i in 0..rows[s] {
                let r = META_HEAD + 2 * usize::try_from(first + i)?;
                meta[r..r + 2].copy_from_slice(&[i32::try_from(s)?, st.start + i]);
            }
            first += rows[s];
        }
        let meta = Array::from_slice(&meta, &[i32::try_from(meta.len())?]);
        let mut inputs: Vec<&Array> = vec![q, weights];
        inputs.extend((0..MAX_STREAMS).map(|s| match streams.get(s) {
            // an empty key buffer has nothing to bind
            Some(st) if st.keys.shape()[1] > 0 => st.keys,
            _ => &self.dummy,
        }));
        let out_shape = [1, total, widest];
        let heads_t = ("HEADS", TArg::Int(heads));
        let ratio_t = ("RATIO", TArg::Int(ratio));
        let (kernel, template, grid, tg, candidates) = if cand {
            let padded = streams
                .iter()
                .zip(&rows)
                .map(|(st, &r)| {
                    let c = st.candidates.ok_or_else(|| anyhow!("candidates"))?;
                    let m = c.shape()[2];
                    if m == widest {
                        return Ok(c.clone());
                    }
                    let pad = ops::full(&[1, r, widest - m], -1.0, Dtype::I32)?;
                    ops::concatenate(&[c, &pad], 2)
                })
                .collect::<Result<Vec<_>>>()?;
            let c = join(padded.iter().collect())?;
            let per_tg = 32 * CAND_TILES * CAND_SG;
            (
                &self.cand,
                vec![
                    heads_t,
                    ratio_t,
                    ("NSG", TArg::Int(CAND_SG)),
                    ("TILES", TArg::Int(CAND_TILES)),
                ],
                [
                    u((widest + per_tg - 1) / per_tg * CAND_SG * 32)?,
                    u(total)?,
                    1,
                ],
                [u(CAND_SG * 32)?, 1, 1],
                Some(c),
            )
        } else {
            let sg = full_sg(rows.iter().copied().max().unwrap_or(1));
            let chunk = 32 * FULL_TT * iters;
            (
                &self.full,
                vec![heads_t, ratio_t, ("TT", TArg::Int(FULL_TT))],
                [
                    u((widest + chunk - 1) / chunk * sg * 32)?,
                    u(i32::try_from(b)?)?,
                    1,
                ],
                [u(sg * 32)?, 1, 1],
                None,
            )
        };
        if let Some(c) = &candidates {
            inputs.push(c);
        }
        inputs.push(&meta);
        let mut out = kernel.call(&KernelCall {
            inputs: &inputs,
            template: &template,
            grid,
            threadgroup: tg,
            out_shapes: &[&out_shape],
            out_dtypes: &[Dtype::F32],
            init_value: None,
        })?;
        let scores = out
            .pop()
            .ok_or_else(|| anyhow!("ragged index scores: no output"))?;
        Ok(RaggedScores {
            scores,
            candidates,
            rows,
            widths,
        })
    }

    /// The selection i32 [1, N, min(topk, widest)] of every row of `s` from one `index_select`; each stream's own is
    /// [`RaggedScores::split`] to min(topk, width).
    pub(crate) fn select(
        &self,
        select: &IndexSelect,
        s: &RaggedScores,
        topk: i32,
    ) -> Result<Array> {
        select.call(&s.scores, topk.min(s.widest()), s.candidates.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::attn::tests::Rng;
    use crate::kernels::index::IndexScores;
    use leo_mlx::test::gpu_lock;

    const HEADS: i32 = 32;
    const FP4: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

    fn fp4(code: u8) -> f32 {
        (if code & 8 != 0 { -1.0 } else { 1.0 }) * FP4[usize::from(code & 7)]
    }

    /// One stream of a case: rows, the first row's position, keys and their offset, candidates per row (0: none).
    #[derive(Clone, Copy, Debug)]
    struct S {
        r: i32,
        start: i32,
        n: i32,
        key_start: i32,
        m: i32,
    }

    struct Data {
        q: Array,
        w: Array,
        keys: Array,
        cand: Option<Array>,
    }

    /// Random packed keys u8 [1, n, 68] with e8m0 scales from `scale`.
    fn keys(rng: &mut Rng, n: i32, scale: &mut dyn FnMut(&mut Rng, usize) -> u8) -> Array {
        let row = KEY_ROW as usize;
        let mut packed = vec![0u8; n as usize * row];
        for (j, k) in packed.chunks_mut(row).enumerate() {
            for b in &mut k[..64] {
                *b = rng.below(256) as u8;
            }
            for g in 0..4 {
                k[64 + g] = scale(rng, j * 4 + g);
            }
        }
        Array::from_slice(&packed, &[1, n, KEY_ROW])
    }

    /// fp4-valued queries bf16 [1, r, H, 128] (what the fp4 act-quant gives: power-of-two scales 2^-2 .. 2^1 per 32).
    fn queries(rng: &mut Rng, r: i32) -> Array {
        let mut v = vec![0f32; (r * HEADS * DIM) as usize];
        for g in v.chunks_mut(32) {
            let s = 2f32.powi(rng.below(4) as i32 - 2);
            for x in g {
                *x = fp4(rng.below(16) as u8) * s;
            }
        }
        ops::astype(&Array::from_slice(&v, &[1, r, HEADS, DIM]), Dtype::BF16).unwrap()
    }

    /// Head weights f32 [1, r, H] over 2^-20 .. 2^10: the f32 head sums round, so their order shows.
    fn weights(rng: &mut Rng, r: i32) -> Array {
        let v: Vec<f32> = (0..r * HEADS)
            .map(|_| rng.uniform() * 2f32.powi(rng.below(31) as i32 - 20))
            .collect();
        Array::from_slice(&v, &[1, r, HEADS])
    }

    /// Candidates i32 [1, r, m]: mostly keys of the stream, some -1 and some past its keys.
    fn candidates(rng: &mut Rng, s: &S) -> Array {
        let v: Vec<i32> = (0..s.r * s.m)
            .map(|_| match rng.below(10) {
                0 => -1,
                1 => s.n + rng.below(20) as i32,
                _ => rng.below(s.n.max(1) as u64) as i32,
            })
            .collect();
        Array::from_slice(&v, &[1, s.r, s.m])
    }

    fn data(rng: &mut Rng, s: &S, cand: bool) -> Data {
        Data {
            q: queries(rng, s.r),
            w: weights(rng, s.r),
            keys: keys(rng, s.n, &mut |rng, _| 125 + rng.below(5) as u8),
            cand: cand.then(|| candidates(rng, s)),
        }
    }

    fn rows<'a>(streams: &[S], d: &'a [Data]) -> Vec<RaggedIndexRows<'a>> {
        streams
            .iter()
            .zip(d)
            .map(|(s, d)| RaggedIndexRows {
                rows: s.r,
                keys: &d.keys,
                start: s.start,
                key_start: s.key_start,
                candidates: d.cand.as_ref(),
            })
            .collect()
    }

    /// The streams' scores ([`IndexRagged::scores`]).
    fn scores(k: &IndexRagged, streams: &[S], d: &[Data], ratio: i32) -> RaggedScores {
        let join = |a: fn(&Data) -> &Array| {
            ops::concatenate(&d.iter().map(a).collect::<Vec<_>>(), 1).unwrap()
        };
        let (q, w) = (join(|d| &d.q), join(|d| &d.w));
        k.scores(&q, &w, &rows(streams, d), ratio).unwrap()
    }

    fn bits(a: &Array) -> Vec<u32> {
        a.to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect()
    }

    /// The ragged scores equal each stream's native scores bit for bit, -inf past its width.
    fn check(
        what: &str,
        k: &IndexRagged,
        native: &IndexScores,
        streams: &[S],
        d: &[Data],
        ratio: i32,
    ) {
        let got = scores(k, streams, d, ratio);
        let widest = got.widest();
        let all = bits(&got.scores);
        let mut first = 0usize;
        let mut finite = 0usize;
        for (j, (s, d)) in streams.iter().zip(d).enumerate() {
            let want = native
                .call(
                    &d.q,
                    &d.keys,
                    &d.w,
                    s.start,
                    ratio,
                    d.cand.as_ref(),
                    s.key_start,
                )
                .unwrap();
            let width = want.shape()[2];
            assert_eq!(got.widths[j], width, "{what}: stream {j} width");
            let want = bits(&want);
            for i in 0..s.r as usize {
                let row = &all[(first + i) * widest as usize..][..widest as usize];
                let own = &want[i * width as usize..][..width as usize];
                let bad = row[..width as usize]
                    .iter()
                    .zip(own)
                    .position(|(a, b)| a != b);
                if let Some(c) = bad {
                    panic!(
                        "{what}: stream {j} {s:?} row {i} col {c}: {} vs native {}",
                        f32::from_bits(row[c]),
                        f32::from_bits(own[c])
                    );
                }
                assert!(
                    row[width as usize..]
                        .iter()
                        .all(|&x| x == f32::NEG_INFINITY.to_bits()),
                    "{what}: stream {j} row {i}: not -inf past its width {width}"
                );
                finite += own
                    .iter()
                    .filter(|&&x| f32::from_bits(x).is_finite())
                    .count();
            }
            first += s.r as usize;
        }
        assert!(finite > 0, "{what}: no finite score");
    }

    /// Batch shapes: B 1 ..= 8 streams of 1 ..= 6 rows (and one of 10, more rows than simdgroups), 6 x 5, 5 x 6,
    /// 8 x 4 and a mixed 6-5-5-4-3-2.
    fn layouts() -> Vec<Vec<i32>> {
        vec![
            vec![1],
            vec![3],
            vec![2, 1],
            vec![5; 6],
            vec![6; 5],
            vec![4; 8],
            vec![6, 5, 5, 4, 3, 2],
            vec![1; 8],
            vec![10, 3],
        ]
    }

    /// Streams of a layout: positions crossing a ratio boundary inside the stream, key counts off the 32-key tile
    /// (visible to the last row, more than visible, none), a key offset, candidate widths off the tile.
    fn streams(rng: &mut Rng, layout: &[i32], ratio: i32, cand: bool) -> Vec<S> {
        layout
            .iter()
            .enumerate()
            .map(|(j, &r)| {
                let start = 1 + rng.below(1200) as i32;
                let visible = (start + r) / ratio;
                // the first stream sees all of its keys, so every case has finite scores
                let kind = (j + rng.below(4) as usize) % 5;
                let (n, key_start) = match if j == 0 { 4 } else { kind } {
                    0 => (visible + 1 + rng.below(70) as i32, 0),
                    1 if !cand && layout.len() > 1 => (0, 0),
                    2 => {
                        let ks = rng.below(visible.max(1) as u64) as i32;
                        (visible - ks, ks)
                    }
                    _ => (visible, 0),
                };
                let m = if cand { 1 + rng.below(600) as i32 } else { 0 };
                S {
                    r,
                    start,
                    n,
                    key_start,
                    m,
                }
            })
            .collect()
    }

    /// `ragged_scores_match_native`: both kernels against `deepseek_v41_packed_index_mma` per stream, bit for bit, at
    /// ratios 1 and 2 over [`layouts`] (narrow: 1 key group per threadgroup), plus a stream of 3000 or 5000 keys next
    /// to short ones (2 and 4 groups; chunks past a stream's keys).
    #[test]
    fn ragged_scores_match_native() {
        let _g = gpu_lock();
        let k = IndexRagged::new().unwrap();
        let native = IndexScores::new().unwrap();
        let mut rng = Rng(0x5eed_1dc5);
        for cand in [false, true] {
            for ratio in [1, 2] {
                for layout in layouts() {
                    let ss = streams(&mut rng, &layout, ratio, cand);
                    let d: Vec<Data> = ss.iter().map(|s| data(&mut rng, s, cand)).collect();
                    let what = format!("cand {cand} ratio {ratio} layout {layout:?}");
                    check(&what, &k, &native, &ss, &d, ratio);
                }
                let mut ss = streams(&mut rng, &[4, 2, 5], ratio, cand);
                ss[1].start = 12_000;
                ss[1].n = if ratio == 1 { 5000 } else { 3000 };
                ss[1].m = if cand { 2050 } else { 0 };
                let d: Vec<Data> = ss.iter().map(|s| data(&mut rng, s, cand)).collect();
                check(
                    &format!("cand {cand} ratio {ratio} long"),
                    &k,
                    &native,
                    &ss,
                    &d,
                    ratio,
                );
            }
        }
    }

    /// `leo_index_ragged_full` reads its simdgroups and key groups at run time: every pair of them, at both ratios.
    #[test]
    fn full_scan_at_every_width() {
        let _g = gpu_lock();
        let k = IndexRagged::new().unwrap();
        let native = IndexScores::new().unwrap();
        let mut rng = Rng(0x5eed_1dc7);
        for ratio in [1, 2] {
            for (keys, iters) in [(700, 1), (2100, 2), (4200, 4)] {
                assert_eq!(full_iters(keys), iters);
                for widest in 1..=8 {
                    let ss = [(widest, keys), (1, 90)].map(|(r, n)| S {
                        r,
                        start: n * ratio,
                        n,
                        key_start: 0,
                        m: 0,
                    });
                    let d: Vec<Data> = ss.iter().map(|s| data(&mut rng, s, false)).collect();
                    let what = format!("ratio {ratio}, {iters} key groups, {widest} rows");
                    check(&what, &k, &native, &ss, &d, ratio);
                }
            }
        }
    }

    /// Every e8m0 scale 0 ..= 255 (the bit-built keys and their ldexp edges) with one-hot query heads reading single
    /// key values, and the head-sum order case (head terms 2^24, 0, 1, 1, -2^24: the native tree gives 2, an
    /// in-order sum 0): equal to the native kernel bit for bit, both kernels.
    #[test]
    fn ragged_scale_edges() {
        let _g = gpu_lock();
        let k = IndexRagged::new().unwrap();
        let native = IndexScores::new().unwrap();
        let mut rng = Rng(77);
        let (r, n) = (4, 256);
        let one_hot = || {
            let mut v = vec![0f32; (r * HEADS * DIM) as usize];
            for i in 0..r {
                for h in 0..HEADS {
                    v[((i * HEADS + h) * DIM + h * 4 + i) as usize] =
                        if h % 3 == 0 { -1.0 } else { 1.0 };
                }
            }
            ops::astype(&Array::from_slice(&v, &[1, r, HEADS, DIM]), Dtype::BF16).unwrap()
        };
        let ones = Array::from_slice(&vec![1f32; (r * HEADS) as usize], &[1, r, HEADS]);
        for cand in [false, true] {
            let ss = [S {
                r,
                start: 1000,
                n,
                key_start: 0,
                m: if cand { n } else { 0 },
            }; 2];
            let d: Vec<Data> = (0..2)
                .map(|_| Data {
                    q: one_hot(),
                    w: ones.clone(),
                    // key j's four scales all j
                    keys: keys(&mut rng, n, &mut |_, x| (x / 4) as u8),
                    cand: cand.then(|| {
                        let mut v = vec![];
                        for _ in 0..r {
                            let mut p: Vec<i32> = (0..n).collect();
                            for i in (1..n as usize).rev() {
                                p.swap(i, rng.below(i as u64 + 1) as usize);
                            }
                            v.extend(p);
                        }
                        Array::from_slice(&v, &[1, r, n])
                    }),
                })
                .collect();
            check(&format!("scale edges cand {cand}"), &k, &native, &ss, &d, 1);
        }
        // head-sum order: key 0 = e_0 (code 1.0 at d 0, scale 2^0), every query head e_0
        let mut packed = vec![0u8; KEY_ROW as usize];
        packed[0] = 2;
        packed[64..68].fill(127);
        let key = Array::from_slice(&packed, &[1, 1, KEY_ROW]);
        let mut qv = vec![0f32; (r * HEADS * DIM) as usize];
        for i in 0..(r * HEADS) as usize {
            qv[i * DIM as usize] = 1.0;
        }
        let q = ops::astype(&Array::from_slice(&qv, &[1, r, HEADS, DIM]), Dtype::BF16).unwrap();
        let p24 = 2f32.powi(24);
        let mut wv = vec![0f32; (r * HEADS) as usize];
        for w in wv.chunks_mut(HEADS as usize) {
            w[..5].copy_from_slice(&[p24, 0.0, 1.0, 1.0, -p24]);
        }
        let w = Array::from_slice(&wv, &[1, r, HEADS]);
        let c0 = ops::zeros(&[1, r, 33], Dtype::I32).unwrap();
        let twice = |a: &Array| ops::concatenate(&[a, a], 1).unwrap();
        for cand in [None, Some(&c0)] {
            let st = RaggedIndexRows {
                rows: r,
                keys: &key,
                start: 10,
                key_start: 0,
                candidates: cand,
            };
            let got = k
                .scores(&twice(&q), &twice(&w), &[st, st], 1)
                .unwrap()
                .scores
                .to_vec::<f32>()
                .unwrap();
            assert!(
                got.iter().all(|&x| x == 2.0),
                "head sum order, candidates {}",
                cand.is_some()
            );
        }
    }

    /// One `index_select` over the ragged scores gives each stream's own selection: the per-stream native scores and
    /// `IndexSelect` at top-k 512 (fewer keys than top-k in some streams, more in others) and top-k 8, both modes.
    #[test]
    fn ragged_select_matches_native() {
        let _g = gpu_lock();
        let k = IndexRagged::new().unwrap();
        let native = IndexScores::new().unwrap();
        let select = IndexSelect::new().unwrap();
        let mut rng = Rng(0xab5e);
        for cand in [false, true] {
            for ratio in [1, 2] {
                let mut ss = streams(&mut rng, &[6, 5, 5, 4, 3, 2], ratio, cand);
                ss[2].start = 2400;
                ss[2].n = (ss[2].start + ss[2].r) / ratio;
                ss[2].key_start = 0;
                ss[2].m = if cand { 1100 } else { 0 };
                let d: Vec<Data> = ss.iter().map(|s| data(&mut rng, s, cand)).collect();
                let got = scores(&k, &ss, &d, ratio);
                for topk in [512, 8] {
                    let ids = k.select(&select, &got, topk).unwrap();
                    let ids = got.split(&ids, |w| topk.min(w)).unwrap();
                    for (j, (s, d)) in ss.iter().zip(&d).enumerate() {
                        let sc = native
                            .call(
                                &d.q,
                                &d.keys,
                                &d.w,
                                s.start,
                                ratio,
                                d.cand.as_ref(),
                                s.key_start,
                            )
                            .unwrap();
                        let want = select
                            .call(&sc, topk.min(sc.shape()[2]), d.cand.as_ref())
                            .unwrap();
                        assert_eq!(
                            ids[j].shape(),
                            want.shape(),
                            "cand {cand} ratio {ratio} topk {topk} stream {j}"
                        );
                        assert_eq!(
                            ids[j].to_vec::<i32>().unwrap(),
                            want.to_vec::<i32>().unwrap(),
                            "cand {cand} ratio {ratio} topk {topk} stream {j} {s:?}"
                        );
                    }
                }
            }
        }
    }
}
