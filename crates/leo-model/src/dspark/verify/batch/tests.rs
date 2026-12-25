//! The ragged verify against independent references, on the reduced model in the one-Mac configuration of
//! `verify::tests` (whole head, whole-wkv Engram, `Identity`), the bundle's verify cases as the streams' caches:
//! 40-random and 125-random (mode A; 125 crosses the window's edge inside a block), 300-random (mode B), 1101-random
//! (mode C).
//!
//! - [`ragged_core_matches_each_stream`]: the ragged attention core against each stream's own `attn::attention`.
//! - [`wide_core_matches_chained_blocks`]: a single-sequence block of 9 ..= 32 rows against the same rows as chained
//!   8-row and 1-row blocks (the reference for rows past 8).
//! - [`verify_batch_matches_each_stream`]: the whole ragged verify against each stream's solo verify on the same
//!   kernel band.
//! - [`one_row_streams_match_decode_batch`]: streams of one row against a batched decode step (the same kernels at
//!   N = 2 ..= 4, where no single-sequence block runs the same band).
//! - [`native_layers_match_the_packs`]: the kernels that write the tensor unit's operands against the kernels they
//!   stand for and a pack.

use std::collections::HashMap;

use leo_mlx::{Array, ops};
use leo_tp::Identity;

use super::*;
use crate::dspark::draft::Draft;
use crate::dspark::verify::attn::{attention, output, project};
use crate::dspark::verify::index::{block_index_ok, reads_x};
use crate::dspark::verify::tests::{Case, assert_bits, assert_cache_eq, model};
use crate::kernels::attn::tests::{floats, rel_l2};
use crate::kernels::batch_window::RAGGED_CALLS;
use crate::kernels::draft_stage::with_composed;
use crate::kernels::dspark_verify::Pin;
use crate::kernels::dspark_verify::TILE_ROWS;
use crate::kernels::dspark_verify::attn::MixWeights;
use crate::kernels::dspark_verify::native::qualify::qualified_machine;
use crate::kernels::dspark_verify::native::tests::{CALLS, On, PACKS, same_operand};
use crate::kernels::dspark_verify::native::{NATIVE_ROWS, Projections};
use crate::kernels::dspark_verify::proj::MATMUL_ROWS;

fn comm() -> Identity {
    Identity::new(0, 1)
}

/// The ids of a block of `r` rows on `case`: its recorded block ids, repeated past their end.
fn block_ids(case: &Case, r: usize) -> Vec<u32> {
    let all = case.ids(6);
    (0..r).map(|j| all[j % all.len()]).collect()
}

fn u32s(v: &[u32]) -> Array {
    Array::from_slice(v, &[v.len() as i32])
}

/// Every layer of one ragged block of `specs` (case, R) through [`ragged_core`]: [`core_on`] on the cases' prefill
/// caches and block ids.
fn core_case(m: &Model, specs: &[(&'static str, usize)]) {
    let caches: Vec<Cache> = specs
        .iter()
        .map(|&(name, _)| Case::open(name).prefill(&m.cfg))
        .collect();
    let ids: Vec<Vec<u32>> = specs
        .iter()
        .map(|&(name, r)| block_ids(&Case::open(name), r))
        .collect();
    core_on(m, &format!("{specs:?}"), caches, &ids);
}

/// The same rollback state of a layer, bit for bit.
fn same_stash(what: &str, got: &LayerStash, want: &LayerStash) {
    assert_bits(&format!("{what} stash window"), &got.window, &want.window);
    match (&got.compressor, &want.compressor) {
        (Some(g), Some(w)) => {
            assert_bits(&format!("{what} stash kv"), &g.0, &w.0);
            assert_bits(&format!("{what} stash gate"), &g.1, &w.1);
        }
        (None, None) => {}
        _ => panic!("{what}: compressor stash present on one side only"),
    }
}

/// Every layer of one ragged block of `ids` (one block per stream) on `caches` through [`ragged_core`],
/// teacher-forced on the ragged rows: at every layer each stream's own `attention` on its rows of the same
/// projections (from copies of the same caches, each with its own block state) gives the same output, window block
/// and compressor rows bit for bit; after the 40 layers every stream's cache equals its own.
fn core_on(m: &Model, what: &str, caches: Vec<Cache>, ids: &[Vec<u32>]) {
    let cfg = &m.cfg;
    let guard = kernels(m).unwrap();
    let k = &guard.2;
    let mut ragged = caches;
    let mut solo = ragged.clone();
    let ids: Vec<Array> = ids.iter().map(|i| u32s(i)).collect();
    let n: usize = ids.iter().map(|i| i.shape()[0] as usize).sum();
    let choice = Choice::of(n);
    let inp = {
        let cs: Vec<&mut Cache> = ragged.iter_mut().collect();
        block_inputs(m, &ids, &cs).unwrap()
    };
    let BlockInputs {
        mut streams,
        engram: engram_rows,
        mut rows,
        rope,
        ..
    } = inp;
    let mut shared: Vec<BlockShared> = ids.iter().map(|_| BlockShared::default()).collect();
    let mut memo = CoreMemo::default();
    for l in 0..cfg.n_layers() {
        if cfg.engram_layers().contains(&l) {
            rows.h = engram::run(m, &k.proj, l, &rows.h, &engram_rows, &comm()).unwrap();
        }
        let (cos, sin) = rope[usize::from(cfg.compress_ratio(l) > 0)].clone();
        let p = project(m, k, l, &rows, cos, sin, choice.tiles).unwrap();
        let mut cs: Vec<&mut Cache> = ragged.iter_mut().collect();
        let (got, got_stash) =
            ragged_core(m, k, l, &p, &mut streams, &mut cs, &mut memo, None).unwrap();
        let got = got.rows().unwrap();
        for (i, s) in streams.iter().enumerate() {
            let w = format!("{what} stream {i} layer {l}");
            let (want, want_stash) = attention(
                m,
                k,
                l,
                &p.rows(s.offset, s.rows).unwrap(),
                s.start,
                &mut solo[i].layers[l],
                &mut shared[i],
            )
            .unwrap();
            assert_bits(
                &format!("{w} oq"),
                &row_slice(&got, s.offset, s.rows).unwrap(),
                &want,
            );
            same_stash(&w, &got_stash[i], &want_stash);
        }
        let got = Attended::Rows(got);
        let a = output(m, k, l, &got, p, &comm(), choice.tiles).unwrap();
        rows = ffn::ffn_block(m, k, l, &rows, &a, &comm(), choice.mma).unwrap();
        for (i, s) in streams.iter().enumerate() {
            let off = (s.start + s.rows) as i32;
            ragged[i].layers[l].offset = off;
            solo[i].layers[l].offset = off;
        }
    }
    for (i, (g, w)) in ragged.iter().zip(&solo).enumerate() {
        assert_cache_eq(&format!("{what} stream {i} caches"), g, w);
    }
}

/// The ragged core (one ragged attention call for every mode B / C query: the multi-query kernels from
/// `MQ_MIN_ROWS` rows, bq below; mode A streams per token, spliced in order) equals each stream's own attention bit
/// for bit, at every layer, for mixed modes A / B / C, R_i in {1, 2, 3, 5, 6, 16}, B in {2, 3, 6, 8} and N from 4 to
/// 32 (the same case twice in a batch, the row minimum and just below it included).
#[test]
fn ragged_core_matches_each_stream() {
    ragged_core_cases(0..3);
}

#[test]
fn ragged_core_matches_each_stream_aligned_and_threshold() {
    ragged_core_cases(3..8);
}

fn ragged_core_cases(cases: std::ops::Range<usize>) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    assert!(
        kernels(&m).unwrap().2.attn.mq.is_some(),
        "the reduced model's heads"
    );
    let batches: [&[(&'static str, usize)]; 8] = [
        &[("1101-random", 5), ("300-random", 3), ("40-random", 2)],
        &[
            ("300-random", 1),
            ("1101-random", 6),
            ("125-random", 6),
            ("300-random", 5),
            ("1101-random", 2),
            ("40-random", 3),
        ],
        &[
            ("1101-random", 4),
            ("300-random", 4),
            ("125-random", 4),
            ("40-random", 4),
            ("1101-random", 4),
            ("300-repeat", 4),
            ("1101-random", 4),
            ("300-random", 4),
        ],
        &[("1101-random", 16), ("300-random", 16)],
        &[("300-random", 2), ("300-random", 2)],
        // the multi-query kernels' row minimum and just below it (bq)
        &[("1101-random", 3), ("300-random", 3)],
        &[("1101-random", 3), ("300-random", 2)],
        &[
            ("1101-random", 1),
            ("300-random", 1),
            ("125-random", 1),
            ("1101-random", 1),
            ("40-random", 1),
            ("300-random", 1),
        ],
    ];
    for &specs in &batches[cases] {
        core_case(&m, specs);
    }
}

/// [`core_on`] for each batch of `batches` ((index into `batch::tests::core_starts`, R) per stream) on those start
/// caches: the seven sequences' (s1 15, s2 159, s3 1099, 40-random, 300-random, 1101-random, fresh), then synthetic
/// caches at `synthetic_at` (index 7 on).
fn index_against_streams(synthetic_at: &[usize], batches: &[&[(usize, usize)]]) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let starts = crate::batch::tests::core_starts(&m, 1, synthetic_at);
    let filler = block_ids(&Case::open("1101-random"), 32);
    for batch in batches {
        let caches: Vec<Cache> = batch.iter().map(|&(s, _)| starts[s].1.clone()).collect();
        let ids: Vec<Vec<u32>> = batch.iter().map(|&(_, r)| filler[..r].to_vec()).collect();
        let names: Vec<String> = batch
            .iter()
            .map(|&(s, r)| format!("{} R{r}", starts[s].0))
            .collect();
        core_on(&m, &format!("{names:?}"), caches, &ids);
    }
}

/// The ragged core's batched mode C compressor / indexer (`index::block_steps`, mode C streams at once) and its
/// mode B and A streams equal each stream's own attention bit for bit on long caches: synthetic 2K and 16K caches
/// (mode C with top-k over many keys, both ratio-2 parities), with s3 (1099, mode C), s2 (159, mode B), s1 (15, mode
/// A) and a fresh cache; the mode C streams' selections on the ragged index scores (`select_ragged`) from
/// `INDEX_MIN_ROWS` rows, per stream below.
#[test]
fn ragged_index_matches_per_stream() {
    index_against_streams(
        &[2050, 16387],
        &[
            &[(7, 5), (8, 6), (2, 3), (5, 4)],
            &[(8, 8), (8, 1), (7, 2), (1, 5), (0, 3), (6, 2)],
        ],
    );
}

#[test]
fn ragged_index_matches_per_stream_aligned_and_threshold() {
    index_against_streams(
        &[2050, 16387],
        &[
            &[(7, 16), (8, 16)],
            // the ragged index scores' row minimum and just below it (per stream)
            &[(7, 3), (8, 3)],
            &[(8, 3), (7, 2)],
        ],
    );
}

/// [`ragged_index_matches_per_stream`] with a synthetic 128K cache too.
#[test]
#[ignore = "check-long: the ragged core's batched indexer against each stream with a 128K cache"]
fn ragged_index_matches_per_stream_long() {
    index_against_streams(
        &[2050, 16387, 131_073],
        &[
            &[(9, 5), (8, 6), (7, 3), (2, 4), (5, 6), (9, 2)],
            &[(9, 16), (9, 16)],
            &[
                (9, 4),
                (8, 4),
                (7, 4),
                (2, 4),
                (1, 4),
                (0, 4),
                (5, 4),
                (9, 4),
            ],
        ],
    );
}

/// One single-sequence block of `r` rows on `name`, teacher-forced on the wide block's rows: at every layer the
/// wide `attention` and, for each of `chunks`, the same rows as chained blocks of `chunk` rows (each block its own
/// block state, the cache carried from block to block) give the same outputs bit for bit, the same compressor rows
/// (the stash's projections past its pending rows), and after the 40 layers the same caches. The wide pass runs
/// once for all of `chunks`: each chained side has its own copy of the prefill cache and reads only the wide pass's
/// projections.
fn chained_case(m: &Model, name: &'static str, r: usize, chunks: &[usize]) {
    let cfg = &m.cfg;
    let guard = kernels(m).unwrap();
    let k = &guard.2;
    let case = Case::open(name);
    let mut wide = case.prefill(cfg);
    struct Chained {
        what: String,
        cache: Cache,
        blocks: Vec<(usize, usize)>,
        shared: Vec<BlockShared>,
    }
    let mut sides: Vec<Chained> = chunks
        .iter()
        .map(|&chunk| {
            let blocks: Vec<(usize, usize)> = (0..r)
                .step_by(chunk)
                .map(|a| (a, chunk.min(r - a)))
                .collect();
            Chained {
                what: format!("{name} R{r} in blocks of {chunk}"),
                cache: wide.clone(),
                shared: blocks.iter().map(|_| BlockShared::default()).collect(),
                blocks,
            }
        })
        .collect();
    let ids = [u32s(&block_ids(&case, r))];
    let choice = Choice::of(r);
    let inp = {
        let cs = [&mut wide];
        block_inputs(m, &ids, &cs).unwrap()
    };
    let start = inp.streams[0].start;
    let BlockInputs {
        engram: engram_rows,
        mut rows,
        rope,
        ..
    } = inp;
    let mut shared_wide = BlockShared::default();
    for l in 0..cfg.n_layers() {
        if cfg.engram_layers().contains(&l) {
            rows.h = engram::run(m, &k.proj, l, &rows.h, &engram_rows, &comm()).unwrap();
        }
        let (cos, sin) = rope[usize::from(cfg.compress_ratio(l) > 0)].clone();
        let p = project(m, k, l, &rows, cos, sin, choice.tiles).unwrap();
        let (oq, stash) =
            attention(m, k, l, &p, start, &mut wide.layers[l], &mut shared_wide).unwrap();
        for side in &mut sides {
            let mut oqs = Vec::new();
            let mut kv = Vec::new();
            for (&(a, n), sh) in side.blocks.iter().zip(&mut side.shared) {
                let pb = p.rows(a, n).unwrap();
                let (o, st) =
                    attention(m, k, l, &pb, start + a, &mut side.cache.layers[l], sh).unwrap();
                oqs.push(o);
                if let Some((ckv, cgate)) = st.compressor {
                    let pending = ((start + a) % cfg.compress_ratio(l)) as i32;
                    let cut = |x: &Array| {
                        let s = x.shape();
                        ops::slice(x, &[0, pending, 0], &s, &[1, 1, 1]).unwrap()
                    };
                    kv.push((cut(&ckv), cut(&cgate)));
                }
            }
            let w = format!("{} layer {l}", side.what);
            let joined = ops::concatenate(&oqs.iter().collect::<Vec<_>>(), 0).unwrap();
            assert_bits(&format!("{w} oq"), &oq, &joined);
            match &stash.compressor {
                Some((wkv, wgate)) => {
                    assert_eq!(
                        kv.len(),
                        side.blocks.len(),
                        "{w}: compressor rows of every block"
                    );
                    let pending = (start % cfg.compress_ratio(l)) as i32;
                    let s = wkv.shape();
                    for (x, i, want) in [(wkv, 0, "kv"), (wgate, 1, "gate")] {
                        let tail = ops::slice(x, &[0, pending, 0], &s, &[1, 1, 1]).unwrap();
                        let parts: Vec<&Array> = kv
                            .iter()
                            .map(|p| if i == 0 { &p.0 } else { &p.1 })
                            .collect();
                        let got = ops::concatenate(&parts, 1).unwrap();
                        assert_bits(&format!("{w} compressor {want}"), &got, &tail);
                    }
                }
                None => assert!(
                    kv.is_empty(),
                    "{w}: compressor rows on the chained side only"
                ),
            }
        }
        let a = output(m, k, l, &Attended::Rows(oq), p, &comm(), choice.tiles).unwrap();
        rows = ffn::ffn_block(m, k, l, &rows, &a, &comm(), choice.mma).unwrap();
        let off = (start + r) as i32;
        wide.layers[l].offset = off;
        for side in &mut sides {
            side.cache.layers[l].offset = off;
        }
    }
    for side in &sides {
        assert_cache_eq(&format!("{} caches", side.what), &side.cache, &wide);
    }
}

/// A single-sequence block of 9 ..= 32 rows equals the same rows as chained 8-row blocks and as chained 1-row
/// blocks, bit for bit, in modes A (125: the window fills inside the block), B (300) and C (1101): the independent
/// reference for the rows past the 8 the reference runtime records. Each mode runs separately.
#[test]
fn wide_core_matches_chained_blocks() {
    wide_core("125-random", &[9, 12, 16]);
}

#[test]
fn wide_core_matches_chained_blocks_token_compression() {
    wide_core("300-random", &[9, 12, 16]);
}

#[test]
fn wide_core_matches_chained_blocks_top_k() {
    wide_core("1101-random", &[9, 12, 16]);
}

#[test]
fn wide_core_matmul_matches_chained_blocks() {
    wide_core("125-random", &[17, 24, 32]);
}

#[test]
fn wide_core_matmul_matches_chained_blocks_token_compression() {
    wide_core("300-random", &[17, 24, 32]);
}

#[test]
fn wide_core_matmul_matches_chained_blocks_top_k() {
    wide_core("1101-random", &[17, 24, 32]);
}

fn wide_core(name: &'static str, widths: &[usize]) {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    for &r in widths {
        chained_case(&m, name, r, &[8, 1]);
    }
}

/// [`wide_core_matches_chained_blocks`] for every case at every R up to 32.
#[test]
#[ignore = "check-long: every case and every R of the wide-against-chained blocks"]
fn wide_core_matches_chained_blocks_all() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    for name in crate::dspark::verify::tests::CASES {
        for r in 2..=MAX_BATCH_ROWS {
            let chunks: Vec<usize> = [8, 1].into_iter().filter(|&c| c < r).collect();
            chained_case(&m, name, r, &chunks);
        }
    }
}

/// One stream of a [`verify_case`]: (case, R, sampled (temperature, top_p) or greedy, logit biases).
type Spec = (
    &'static str,
    usize,
    Option<(f32, f32)>,
    &'static [(u32, f32)],
);

/// A sampled stream's head inputs: q one-hot rows of the drafts (a context copy), fixed uniforms.
struct Sampling {
    q: Array,
    accept: Vec<f32>,
    temperature: f32,
    top_p: f32,
}

impl Sampling {
    fn new(drafts: &[u32], vocab: usize, (temperature, top_p): (f32, f32)) -> Self {
        let mut q = vec![0f32; drafts.len() * vocab];
        for (j, &d) in drafts.iter().enumerate() {
            q[j * vocab + d as usize] = 1.0;
        }
        Sampling {
            q: Array::from_slice(&q, &[drafts.len() as i32, vocab as i32]),
            accept: (0..drafts.len()).map(|j| 0.15 + 0.2 * j as f32).collect(),
            temperature,
            top_p,
        }
    }

    fn verify(&self) -> SampledVerify<'_> {
        SampledVerify {
            q: &self.q,
            temperature: self.temperature,
            top_p: self.top_p,
            accept: &self.accept,
            residual: 0.37,
        }
    }
}

/// One ragged verify of `specs` against each stream's solo verify on caches copied from the same start:
/// [`Model::verify_tiles`] on the kernels of `tile_rows` (None: [`Model::verify`] / [`Model::verify_sampled`]).
/// Every stream with R >= max(2, `exact_from`): packet, accepted, anchor, taps, logprobs and lps bit for bit, the
/// caches after the verify and after the rollback to every m. A stream below `exact_from` (on another kernel band
/// than its solo block): finite, taps within rounding. A one-row stream: its packet's layout, its rollback to m = 0
/// = the verify's cache.
fn verify_case(m: &Model, specs: &[Spec], tile_rows: Option<usize>, exact_from: usize) {
    let cfg = &m.cfg;
    let what = format!("{specs:?}");
    let starts: Vec<Cache> = specs.iter().map(|s| Case::open(s.0).prefill(cfg)).collect();
    let ids: Vec<Vec<u32>> = specs
        .iter()
        .map(|s| block_ids(&Case::open(s.0), s.1))
        .collect();
    let next: Vec<Array> = ids.iter().map(|i| u32s(&i[..1])).collect();
    let drafts: Vec<Array> = ids.iter().map(|i| u32s(&i[1..])).collect();
    let sampling: Vec<Option<Sampling>> = specs
        .iter()
        .zip(&ids)
        .map(|(s, i)| s.2.map(|t| Sampling::new(&i[1..], cfg.vocab(), t)))
        .collect();
    let mut batched = starts.clone();
    let outs = {
        let mut streams: Vec<VerifyStream> = batched
            .iter_mut()
            .enumerate()
            .map(|(i, c)| VerifyStream {
                next_main: &next[i],
                drafts: &drafts[i],
                biases: specs[i].3,
                sampled: sampling[i].as_ref().map(Sampling::verify),
                cache: c,
            })
            .collect();
        m.verify_batch(&mut streams, &comm()).unwrap()
    };
    for (i, (out, stash)) in outs.into_iter().enumerate() {
        let (_, r, _, biases) = specs[i];
        let w = format!("{what} stream {i}");
        if r == 1 {
            assert_eq!(out.packet.shape(), [3], "{w} packet");
            leo_mlx::eval(&[&out.packet]).unwrap();
            let mut c = batched[i].clone();
            m.rollback(&mut c, stash, 0).unwrap();
            assert_cache_eq(&format!("{w} rollback m0"), &c, &batched[i]);
            continue;
        }
        let mut solo = starts[i].clone();
        let sv = sampling[i].as_ref().map(Sampling::verify);
        let (want, want_stash) = match tile_rows {
            Some(t) => m
                .verify_tiles(
                    &next[i],
                    &drafts[i],
                    biases,
                    sv.as_ref(),
                    &mut solo,
                    &comm(),
                    t,
                )
                .unwrap(),
            None => match &sv {
                Some(s) => m
                    .verify_sampled(&next[i], &drafts[i], biases, s, &mut solo, &comm(), None)
                    .unwrap(),
                None => m
                    .verify(&next[i], &drafts[i], biases, &mut solo, &comm())
                    .unwrap(),
            },
        };
        if r < exact_from {
            // another kernel band than the solo block's: rounding only, amplified by the random reduced model's
            // 40 chained layers (the per-layer gap of the bands is `verify::tests::wide_blocks_keep_the_prefix_bits`'),
            // so printed, with the outputs finite
            let (g, x) = (floats(&out.logprobs), floats(&want.logprobs));
            assert!(g.iter().all(|v| v.is_finite()), "{w}: logprobs not finite");
            let (tg, tx) = (floats(&out.taps), floats(&want.taps));
            assert!(tg.iter().all(|v| v.is_finite()), "{w}: taps not finite");
            let (el, et) = (rel_l2(&g, &x), rel_l2(&tg, &tx));
            eprintln!("{w} (rounding only): logprobs rel_l2 {el:.3e}, taps rel_l2 {et:.3e}");
            continue;
        }
        assert_bits(&format!("{w} packet"), &out.packet, &want.packet);
        assert_bits(&format!("{w} accepted"), &out.accepted, &want.accepted);
        assert_bits(&format!("{w} anchor"), &out.anchor, &want.anchor);
        assert_bits(&format!("{w} taps"), &out.taps, &want.taps);
        assert_bits(&format!("{w} logprobs"), &out.logprobs, &want.logprobs);
        match (&out.lps, &want.lps) {
            (Some(g), Some(x)) => assert_bits(&format!("{w} lps"), g, x),
            (None, None) => {}
            _ => panic!("{w}: lps on one side only"),
        }
        assert_cache_eq(&format!("{w} caches"), &batched[i], &solo);
        for a in 0..r {
            let (mut g, mut x) = (batched[i].clone(), solo.clone());
            m.rollback(&mut g, stash.clone(), a).unwrap();
            m.rollback(&mut x, want_stash.clone(), a).unwrap();
            assert_cache_eq(&format!("{w} rollback m{a}"), &g, &x);
        }
    }
}

/// The ragged verify equals each stream's solo verify on the same kernels bit for bit: N in 5 ..= 16 (the wide
/// tiles and the `_mma` MoE; the solo verify at `tile_rows` 1) with mixed modes A / B / C, greedy and sampled
/// streams, per-stream biases, R = 1 and 2 streams; N >= 17 (the projections' matmul band) against a solo block of
/// R >= 17 (the same band), the other streams there to rounding; B = 1 equals [`Model::verify`] /
/// [`Model::verify_sampled`].
#[test]
fn verify_batch_matches_each_stream() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let eos: &[(u32, f32)] = &[(1, -100.0)];
    let two: &[(u32, f32)] = &[(5, 2.5), (1, -100.0)];
    verify_case(
        &m,
        &[
            ("1101-random", 5, None, eos),
            ("300-random", 3, Some((1.0, 0.95)), &[]),
            ("125-random", 4, None, &[]),
            ("40-random", 1, None, eos),
        ],
        Some(1),
        0,
    );
    verify_case(
        &m,
        &[
            ("300-random", 6, Some((0.6, 1.0)), two),
            ("1101-random", 2, None, &[]),
            ("40-random", 3, Some((1.0, 1.0)), &[]),
            ("1101-random", 5, None, eos),
        ],
        Some(1),
        0,
    );
    verify_case(
        &m,
        &[
            ("300-random", 6, None, &[]),
            ("1101-random", 17, Some((1.0, 0.95)), eos),
            ("125-random", 5, None, &[]),
        ],
        Some(1),
        MATMUL_ROWS,
    );
    verify_case(&m, &[("300-random", 4, None, eos)], None, 0);
    verify_case(&m, &[("1101-random", 6, Some((1.0, 0.95)), &[])], None, 0);
}

/// [`verify_batch_matches_each_stream`] with every stream sampled (their one head reads the gathered rows as they are):
/// each stream its own temperature, top_p and biases, one of them without drafts, N = 14.
#[test]
fn verify_batch_matches_each_sampled_stream() {
    let _g = leo_mlx::test::gpu_lock();
    verify_case(
        &model(),
        &[
            ("1101-random", 5, Some((1.0, 0.95)), &[(1, -100.0)]),
            ("300-random", 1, Some((1.0, 0.95)), &[]),
            ("40-random", 2, Some((0.6, 1.0)), &[(5, 2.5), (1, -100.0)]),
            ("125-random", 6, Some((1.0, 0.95)), &[]),
        ],
        Some(1),
        0,
    );
}

/// The solo reference bites: a ragged block of N = 6 (wide tiles) against solo blocks of 3 rows on the rows
/// kernels differs.
#[test]
fn verify_batch_reference_bites() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        verify_case(
            &m,
            &[("1101-random", 3, None, &[]), ("300-random", 3, None, &[])],
            Some(TILE_ROWS),
            0,
        )
    }));
    assert!(r.is_err(), "the rows kernels gave the wide tiles' bits");
}

/// The one dispatch of the final norm gives a ragged trunk's logits their bits, from 2 to 32 rows.
#[test]
fn trunk_norm_matches_the_chain() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let names = ["1101-random", "300-random", "125-random"];
    let starts: Vec<Cache> = names.map(|n| Case::open(n).prefill(&m.cfg)).into();
    for rows in [&[1, 1][..], &[2, 1, 2], &[6, 5, 5], &[16, 16]] {
        let ids: Vec<Array> = (names.iter().zip(rows))
            .map(|(n, &r)| u32s(&block_ids(&Case::open(n), r)))
            .collect();
        let run = || {
            let mut caches: Vec<Cache> = starts[..rows.len()].to_vec();
            let mut cs: Vec<&mut Cache> = caches.iter_mut().collect();
            let choice = Choice::of(rows.iter().sum());
            let (t, _) = m.trunk_batch(&ids, &mut cs, &comm(), choice).unwrap();
            leo_mlx::eval(&[&t.half]).unwrap();
            t.half
        };
        let (got, want) = (run(), with_composed(run));
        assert_bits(&format!("{rows:?} rows: logits"), &got, &want);
    }
}

/// The probe's core parts run on every layer; with every stream in modes B / C the ragged attention on the inputs
/// built beforehand ([`CorePart::Attn`]) equals the whole core's output ([`CorePart::All`]) at every layer. With a
/// mode A stream in the block every part runs too.
#[test]
fn core_batch_parts() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let cfg = &m.cfg;
    let run = |names: [&'static str; 3], rows: [usize; 3], parts: &[CorePart]| {
        let starts: Vec<Cache> = names.iter().map(|n| Case::open(n).prefill(cfg)).collect();
        let refs: Vec<&Cache> = starts.iter().collect();
        let inp = CoreBatchInputs::new(&m, &refs, &rows, 7).unwrap();
        parts
            .iter()
            .map(|&part| {
                let mut copies = starts.clone();
                let mut cs: Vec<&mut Cache> = copies.iter_mut().collect();
                let out = m.core_batch_part(&inp, &mut cs, part);
                out.inspect(|o| leo_mlx::eval(&o.iter().collect::<Vec<_>>()).unwrap())
            })
            .collect::<Vec<_>>()
    };
    let all_parts = [
        CorePart::All,
        CorePart::Attn,
        CorePart::Window,
        CorePart::Index,
    ];
    let mut got = run(
        ["1101-random", "300-random", "1101-random"],
        [5, 3, 6],
        &all_parts,
    )
    .into_iter();
    let all = got.next().unwrap().unwrap();
    let attn = got.next().unwrap().unwrap();
    assert_eq!(all.len(), cfg.n_layers());
    assert_eq!(attn.len(), cfg.n_layers());
    for (l, (a, b)) in all.iter().zip(&attn).enumerate() {
        assert_bits(&format!("layer {l} attn part"), b, a);
    }
    assert_eq!(got.next().unwrap().unwrap().len(), 3 * cfg.n_layers());
    assert!(!got.next().unwrap().unwrap().is_empty());
    let with_a = run(
        ["125-random", "300-random", "1101-random"],
        [3, 5, 2],
        &all_parts,
    );
    for (part, out) in all_parts.iter().zip(&with_a) {
        assert!(out.is_ok(), "{part:?} with a mode A stream");
    }
}

/// B >= 2 streams of one row each (K = 0, N = B = 2 ..= 4) through the ragged trunk against a batched decode step of
/// the same tokens on the same caches (`Model::decode_batch`, the same `Choice::of(B)`): the logits, compared bit for
/// bit, with modes A, B and C among the streams.
#[test]
fn one_row_streams_match_decode_batch() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let names = ["300-random", "1101-random", "125-random", "300-random"];
    let bases: Vec<Cache> = names
        .iter()
        .map(|n| Case::open(n).prefill(&m.cfg))
        .collect();
    for b in 2..=4 {
        let tokens: Vec<u32> = (0..b as u32).map(|i| 1000 + 37 * i).collect();
        let ids: Vec<Array> = tokens.iter().map(|&t| u32s(&[t])).collect();
        let mut ragged = bases[..b].to_vec();
        let mut refs: Vec<&mut Cache> = ragged.iter_mut().collect();
        let (t, _) = m
            .trunk_batch(&ids, &mut refs, &comm(), Choice::of(b))
            .unwrap();
        let mut decoded = bases[..b].to_vec();
        let mut refs: Vec<&mut Cache> = decoded.iter_mut().collect();
        let toks: Vec<&Array> = ids.iter().collect();
        let want = m.decode_batch(&toks, &mut refs, &comm()).unwrap();
        let (got, want) = (floats(&t.half), floats(&want.0));
        eprintln!("B {b}: rel L2 {:e}", rel_l2(&got, &want));
        assert_eq!(
            got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "B {b}: logits"
        );
    }
}

/// Replaces `c`'s windows by copies of their own; returns the bytes that frees.
fn freed_by_own_windows(c: &mut Cache) -> usize {
    use leo_mlx::memory::active;
    let own: Vec<Array> = (c.layers.iter())
        .map(|l| Array::from_slice(&l.window.to_vec::<u8>().unwrap(), &l.window.shape()))
        .collect();
    leo_mlx::synchronize().unwrap();
    let before = active();
    for (l, own) in c.layers.iter_mut().zip(own) {
        l.window = own;
    }
    before - active()
}

/// A stream's window is a slice of what its batched call built for all of its streams, in a verify on the tensor unit and in
/// plain decode. The slice alone keeps all of it, a saved cache has the stream's own rows, and the stream's next block lets
/// the rest go.
#[test]
fn a_window_of_a_joined_block_is_saved_alone_and_let_go() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let _native = On::new(&m);
    let bases = ["300-random", "1101-random", "300-repeat"].map(|n| Case::open(n).prefill(&m.cfg));
    let ids = |rows: &[usize]| -> Vec<Array> {
        let ids = |&r: &usize| u32s(&(0..r as u32).map(|j| 1000 + 37 * j).collect::<Vec<_>>());
        rows.iter().map(ids).collect()
    };
    let verify = |rows: &[usize], caches: &mut [&mut Cache]| {
        let choice = Choice::of(rows.iter().sum());
        let (t, _) = m.trunk_batch(&ids(rows), caches, &comm(), choice).unwrap();
        leo_mlx::eval(&[&t.taps, &t.half]).unwrap();
    };
    let decode = |caches: &mut [&mut Cache]| {
        let ids = ids(&vec![1; caches.len()]);
        let toks: Vec<&Array> = ids.iter().collect();
        leo_mlx::eval(&[&m.decode_batch(&toks, caches, &comm()).unwrap().0]).unwrap();
    };
    let row = bases[0].layers[0].window.shape()[2] as usize;
    let (window, layers) = (m.cfg.window(), m.cfg.n_layers());
    // MLX rounds a buffer up to whole pages and takes a free one of up to twice the size
    let about = |what: &str, got: usize, rows: usize| {
        let want = rows * row * layers;
        println!("{what}: {got} bytes kept, {rows} rows a layer are {want}");
        assert!((want..want * 2).contains(&got), "{what}");
    };
    // the first stream's cache after a call of all three, whose other caches are gone, and after `next` a call of its own
    let left = |plain: bool, next: bool| {
        let mut caches = bases.to_vec();
        let mut all: Vec<&mut Cache> = caches.iter_mut().collect();
        if plain {
            decode(&mut all);
        } else {
            verify(&[5, 4, 3], &mut all);
        }
        let mut c = caches.swap_remove(0);
        drop(caches);
        if next && plain {
            decode(&mut [&mut c]);
        } else if next {
            verify(&[5], &mut [&mut c]);
        }
        c
    };
    for (what, plain, new, own) in [("verify", false, 12, 5), ("decode", true, 3, 1)] {
        leo_mlx::memory::clear_cache();
        let mut c = left(plain, false);
        let file = tempfile::NamedTempFile::new().unwrap();
        c.save(file.path()).unwrap();
        let mut saved = Cache::load(file.path(), &m).unwrap();
        assert_cache_eq(what, &saved, &c);
        about(
            &format!("{what}, saved"),
            freed_by_own_windows(&mut saved),
            window,
        );
        let joined = freed_by_own_windows(&mut c);
        about(&format!("{what}, a stream left"), joined, 3 * window + new);
        let mut c = left(plain, true);
        let next = freed_by_own_windows(&mut c);
        about(&format!("{what}, its next block"), next, window + own);
    }
}

// ---- the projections on the tensor unit (9 to 32 rows of two or more streams) ----

/// [`verify_batch_matches_each_stream`] with the projections on the tensor unit, at 13, 16 and 28 rows: every stream has
/// the bits of its solo verify on the same kernels, whatever N and the streams beside it.
#[test]
fn native_verify_batch_matches_each_stream() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let native = On::new(&m);
    native.solo(true);
    let eos: &[(u32, f32)] = &[(1, -100.0)];
    let batches: [&[Spec]; 3] = [
        &[
            ("1101-random", 5, None, eos),
            ("300-random", 3, Some((1.0, 0.95)), &[]),
            ("125-random", 4, None, &[]),
            ("40-random", 1, None, eos),
        ],
        &[
            ("300-random", 6, Some((0.6, 1.0)), &[(5, 2.5), (1, -100.0)]),
            ("1101-random", 2, None, &[]),
            ("40-random", 3, Some((1.0, 1.0)), &[]),
            ("1101-random", 5, None, eos),
        ],
        &[
            ("300-random", 6, None, &[]),
            ("1101-random", 17, Some((1.0, 0.95)), eos),
            ("125-random", 5, None, &[]),
        ],
    ];
    for specs in batches {
        verify_case(&m, specs, Some(1), 0);
    }
}

/// What a trunk leaves: the taps, the logits, the caches and the stashes.
type Ran = (Array, Array, Vec<Cache>, Vec<VerifyStash>);

/// One ragged trunk of `specs` (case, R), on the kernels of its N.
fn trunk_of(m: &Model, specs: &[(&'static str, usize)]) -> Ran {
    let mut caches: Vec<Cache> = specs
        .iter()
        .map(|s| Case::open(s.0).prefill(&m.cfg))
        .collect();
    let ids: Vec<Array> = specs
        .iter()
        .map(|s| u32s(&block_ids(&Case::open(s.0), s.1)))
        .collect();
    let n = specs.iter().map(|s| s.1).sum();
    let mut refs: Vec<&mut Cache> = caches.iter_mut().collect();
    let (t, stashes) = m
        .trunk_batch(&ids, &mut refs, &comm(), Choice::of(n))
        .unwrap();
    leo_mlx::eval(&[&t.taps, &t.half]).unwrap();
    (t.taps, t.half, caches, stashes)
}

/// [`project`] on the tensor unit `n` with a pack of `mix_final`'s and `attn_mid_b`'s fp32 values.
fn packed_project(
    m: &Model,
    k: &VerifyKernels,
    n: &NativeProj,
    l: usize,
    rows: &Rows,
    (cos, sin): (Array, Array),
) -> Projected {
    let w = &m.layers[l].attn;
    let mw = MixWeights {
        hc_fn: &w.hc_attn_fn,
        hc_scale: &w.hc_attn_scale,
        hc_base: &w.hc_attn_base,
        norm: &w.attn_norm,
    };
    let mx = k.attn.mix.mix(&rows.h, &rows.pre, mw, None).unwrap();
    let xq = n.pack(&mx.xq).unwrap();
    let (qa, kv) = n.pair(&xq, &w.wq_a, &w.wkv).unwrap();
    let (qr, qrq, packed) = (k.attn)
        .attn_mid(&qa, &kv, &w.q_norm, &w.kv_norm, &cos, &sin)
        .unwrap();
    let qrq = n.pack(&qrq).unwrap();
    let q = n.wqb_rope(&qrq, &w.wq_b, &cos, &sin).unwrap();
    let want_x = reads_x(&layer_spec(&m.cfg, l).unwrap());
    Projected {
        x: want_x.then_some(mx.x),
        qr,
        qr_quant: Some(qrq),
        q,
        packed,
        cos,
        sin,
        pre: mx.pre,
        post: mx.post,
        comb: mx.comb,
    }
}

/// The caches of the streams of `call`, (index, rows) by rising index.
fn caches_of<'a>(caches: &'a mut [Cache], call: &[(usize, usize)]) -> Vec<&'a mut Cache> {
    (caches.iter_mut().enumerate())
        .filter(|(i, _)| call.iter().any(|c| c.0 == *i))
        .map(|(_, c)| c)
        .collect()
}

/// Ragged calls `calls` in a row, each of some of the streams `names` ((index, rows) by rising index), layer by layer
/// on the same rows: the kernels that write operands against those that write fp32 values and a pack of these. Equal
/// bit for bit: everything [`project`] gives, the attention output as wo_a reads it, the sublayer's output, the
/// stashes and, after each call, the caches. An attention has seven calls of the tensor unit's kernels, one of them a pack
/// where a stream is still filling its window, else none, and in an index source one more when a stream selects on its
/// block; the shared expert behind it a pack and two products.
fn layers_match_the_packs(names: &[&'static str], calls: &[&[(usize, usize)]]) {
    let _g = leo_mlx::test::gpu_lock();
    let m = &*model();
    let _native = On::new(m);
    let guard = kernels(m).unwrap();
    let k = &guard.2;
    let n = k.native.as_ref().unwrap();
    let path = Projections::Native(n);
    let mut new: Vec<Cache> = (names.iter())
        .map(|name| Case::open(name).prefill(&m.cfg))
        .collect();
    let mut old = new.clone();
    for call in calls {
        let ids: Vec<Array> = (call.iter())
            .map(|&(i, r)| u32s(&block_ids(&Case::open(names[i]), r)))
            .collect();
        let inp = block_inputs(m, &ids, &caches_of(&mut new, call)).unwrap();
        let BlockInputs {
            counts,
            mut streams,
            histories,
            engram: engram_rows,
            mut rows,
            rope,
            ..
        } = inp;
        let choice = Choice::of(counts.iter().sum());
        assert!(choice.native, "{call:?}");
        let filling = streams.iter().any(|s| s.start < m.cfg.window());
        let mut old_streams: Vec<Stream> = (streams.iter())
            .map(|s| Stream::new(s.start, s.rows, s.offset))
            .collect();
        let (mut memo, mut old_memo) = (CoreMemo::default(), CoreMemo::default());
        for l in 0..m.cfg.n_layers() {
            let what = format!("{call:?} layer {l}");
            if m.cfg.engram_layers().contains(&l) {
                rows.h = engram::run(m, k.engram(path), l, &rows.h, &engram_rows, &comm()).unwrap();
            }
            let (cos, sin) = rope[usize::from(m.cfg.compress_ratio(l) > 0)].clone();
            let want = packed_project(m, k, n, l, &rows, (cos.clone(), sin.clone()));
            let mut cs = caches_of(&mut old, call);
            let (oq, old_stash) = ragged_core(
                m,
                k,
                l,
                &want,
                &mut old_streams,
                &mut cs,
                &mut old_memo,
                None,
            )
            .unwrap();
            let want_oq = oq.rows().unwrap();
            let want_packed = n.pack(&want_oq).unwrap();

            CALLS.set(0);
            PACKS.set(0);
            let p = project(m, k, l, &rows, cos, sin, path).unwrap();
            assert_eq!(p.x.is_some(), want.x.is_some(), "{what} x");
            for (field, got, want) in [
                ("x", p.x.as_ref(), want.x.as_ref()),
                ("qr", Some(&p.qr), Some(&want.qr)),
                ("q", Some(&p.q), Some(&want.q)),
                ("packed", Some(&p.packed), Some(&want.packed)),
                ("cos", Some(&p.cos), Some(&want.cos)),
                ("sin", Some(&p.sin), Some(&want.sin)),
                ("pre", Some(&p.pre), Some(&want.pre)),
                ("post", Some(&p.post), Some(&want.post)),
                ("comb", Some(&p.comb), Some(&want.comb)),
            ] {
                if let (Some(got), Some(want)) = (got, want) {
                    assert_bits(&format!("{what} {field}"), got, want);
                }
            }
            let mut cs = caches_of(&mut new, call);
            let (oq, stash) =
                ragged_core(m, k, l, &p, &mut streams, &mut cs, &mut memo, Some(n)).unwrap();
            match &oq {
                Attended::Packed(oq) if !filling => same_operand(&what, oq, &want_packed),
                Attended::Rows(oq) if filling => assert_bits(&what, oq, &want_oq),
                _ => panic!("{what}: a stream still filling its window: {filling}"),
            }
            for (i, (got, want)) in stash.iter().zip(&old_stash).enumerate() {
                same_stash(&format!("{what} stream {i}"), got, want);
            }
            let a = output(m, k, l, &oq, p, &comm(), path).unwrap();
            let select = (streams.iter()).any(|s| block_index_ok(&m.cfg, s.start));
            let query = select && m.layers[l].attn.indexer.is_some();
            assert_eq!(
                (CALLS.get(), PACKS.get()),
                (7 + usize::from(query), usize::from(filling)),
                "{what}: calls and packs"
            );
            let want_oq = Attended::Packed(want_packed);
            let want_a = output(m, k, l, &want_oq, want, &comm(), path).unwrap();
            assert_bits(&format!("{what} a"), &a.a, &want_a.a);
            CALLS.set(0);
            PACKS.set(0);
            rows = ffn::ffn_block(m, k, l, &rows, &a, &comm(), path).unwrap();
            assert_eq!((CALLS.get(), PACKS.get()), (3, 1), "{what}: shared expert");
            for caches in [&mut new, &mut old] {
                for (c, s) in caches_of(caches, call).into_iter().zip(&streams) {
                    c.layers[l].offset = (s.start + s.rows) as i32;
                }
            }
        }
        for caches in [&mut new, &mut old] {
            for (c, h) in caches_of(caches, call).into_iter().zip(&histories) {
                c.layers[0].history = h.clone();
            }
        }
        for (name, (new, old)) in names.iter().zip(new.iter().zip(&old)) {
            assert_cache_eq(&format!("{call:?} {name}"), new, old);
        }
    }
}

/// All windows full, then a stream that fills its own joins, then it leaves: 9, 13 and 24 rows.
#[test]
fn native_layers_match_the_packs() {
    layers_match_the_packs(
        &["1101-random", "300-random", "40-random"],
        &[
            &[(0, 5), (1, 4)],
            &[(0, 5), (1, 4), (2, 4)],
            &[(0, 14), (1, 10)],
        ],
    );
}

/// 32 rows, then a stream that fills its window in the call, then the same stream with a full one.
#[test]
fn native_layers_match_the_packs_as_a_window_fills() {
    layers_match_the_packs(
        &["1101-random", "300-random", "300-repeat", "125-random"],
        &[
            &[(0, 16), (1, 10), (2, 6)],
            &[(0, 4), (3, 6)],
            &[(0, 3), (3, 6)],
        ],
    );
}

/// The merge that writes an operand and the bq kernels with a pack per layer leave the same taps, logits and caches.
#[test]
fn native_merge_equals_the_bq_pin() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let _native = On::new(&m);
    let pin = |pin| kernels(&m).unwrap().2.attn.pin_mq = pin;
    let run = |with| {
        pin(with);
        PACKS.set(0);
        let ran = trunk_of(&m, &[("1101-random", 6), ("300-random", 6)]);
        pin(Pin::Rule);
        (ran, PACKS.get())
    };
    let (merge, packs) = run(Pin::Rule);
    // the shared expert's
    assert_eq!(packs, m.cfg.n_layers());
    let (bq, packs) = run(Pin::Off);
    assert_eq!(packs, 2 * m.cfg.n_layers());
    assert_bits("taps", &merge.0, &bq.0);
    assert_bits("logits", &merge.1, &bq.1);
    for (i, (a, b)) in merge.2.iter().zip(&bq.2).enumerate() {
        assert_cache_eq(&format!("stream {i}"), a, b);
    }
}

/// A call of 26 rows rolled back to some rows per stream leaves the bytes of a call of those rows alone (11 of them),
/// in the three attention modes.
#[test]
fn native_rollback_leaves_the_shorter_calls_caches() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let _native = On::new(&m);
    let long = [
        ("1101-random", 9),
        ("300-random", 6),
        ("125-random", 6),
        ("40-random", 5),
    ];
    let kept = [4, 1, 5, 1];
    let short: Vec<_> = long.iter().zip(kept).map(|(s, k)| (s.0, k)).collect();
    let (_, _, mut caches, stashes) = trunk_of(&m, &long);
    let (_, _, want, _) = trunk_of(&m, &short);
    for (i, (c, s)) in caches.iter_mut().zip(stashes).enumerate() {
        m.rollback(c, s, kept[i] - 1).unwrap();
        assert_cache_eq(&format!("{:?} kept {}", long[i], kept[i]), c, &want[i]);
    }
}

/// The tensor unit takes ragged verifies of two or more streams and 9 to 32 rows, and nothing else: a call of 8 rows,
/// one of a single stream and a solo block keep their bytes and copy their own windows, and a call of 9 rows does neither.
#[test]
fn native_takes_only_its_calls() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let solo = || -> Ran {
        let case = Case::open("300-random");
        let mut c = case.prefill(&m.cfg);
        let ids = u32s(&block_ids(&case, 12));
        let (t, _) = m.trunk(&ids, &[], &mut c, &comm(), TILE_ROWS).unwrap();
        leo_mlx::eval(&[&t.taps, &t.half]).unwrap();
        (t.taps, t.half, vec![c], vec![])
    };
    let run = || {
        [
            solo(),
            trunk_of(&m, &[("300-random", 12)]),
            trunk_of(&m, &[("1101-random", 5), ("300-random", 3)]),
            trunk_of(&m, &[("1101-random", 5), ("300-random", 4)]),
        ]
    };
    RAGGED_CALLS.set(0);
    let tiles = run();
    assert_eq!(RAGGED_CALLS.get(), 0);
    let native = On::new(&m);
    RAGGED_CALLS.set(0);
    let new = run();
    // the last call's: one per layer
    assert_eq!(RAGGED_CALLS.get(), m.cfg.n_layers());
    for (i, (a, b)) in new.iter().zip(&tiles).enumerate().take(3) {
        assert_bits(&format!("call {i} taps"), &a.0, &b.0);
        assert_bits(&format!("call {i} logits"), &a.1, &b.1);
        for (a, b) in a.2.iter().zip(&b.2) {
            assert_cache_eq(&format!("call {i}"), a, b);
        }
    }
    assert_ne!(
        floats(&new[3].1),
        floats(&tiles[3].1),
        "nine rows of two streams stayed on the tiles"
    );
    drop(native);
    for n in 1..=MAX_BATCH_ROWS {
        assert_eq!(Choice::of(n).native, (9..=32).contains(&n), "{n} rows");
    }
    const { assert!(MAX_BATCH < 9, "a decode step has at most eight rows") };
}

/// Engram's projection runs on the tensor unit where the other projections do, once per Engram layer, and nowhere else; so
/// do the MoE's shared expert, in every layer, and the index queries, once per index source, when a stream of the call
/// selects on its block, with all rows of the call. The calls are counted because a verify's outputs need not show it: on
/// this model they are byte-equal although some of Engram's bf16 outputs differ between the two kernels.
#[test]
fn native_products_take_the_projections_calls() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let native = On::new(&m);
    // the attention's seven, the shared expert's three
    let layers = (7 + 3) * m.cfg.n_layers();
    let engram = 2 * m.engram.layer_ids.len();
    let queries = m.cfg.index_source_layers().len();
    assert_eq!(queries, 8);
    let ragged = |specs: &[(&'static str, usize)]| {
        CALLS.set(0);
        trunk_of(&m, specs);
        CALLS.get()
    };
    let solo = |name, rows: usize| {
        let case = Case::open(name);
        let mut c = case.prefill(&m.cfg);
        CALLS.set(0);
        let ids = u32s(&block_ids(&case, rows));
        let (t, _) = m.trunk(&ids, &[], &mut c, &comm(), TILE_ROWS).unwrap();
        leo_mlx::eval(&[&t.taps, &t.half]).unwrap();
        CALLS.get()
    };
    for (specs, want) in [
        (&[("1101-random", 5), ("300-random", 3)][..], 0),
        (&[("300-random", 12)], 0),
        // 300 tokens are too few to select on the block
        (&[("300-random", 5), ("300-random", 4)], layers + engram),
        (
            &[("1101-random", 5), ("300-random", 4)],
            layers + engram + queries,
        ),
        (
            &[("1101-random", 17), ("1101-random", 15)],
            layers + engram + queries,
        ),
    ] {
        assert_eq!(ragged(specs), want, "{specs:?}");
    }
    let specs = [("1101-random", 5), ("300-random", 4)];
    kernels(&m).unwrap().2.engram_off = true;
    let alone = ragged(&specs);
    kernels(&m).unwrap().2.engram_off = false;
    assert_eq!(alone, layers + queries, "Engram kept off");
    kernels(&m).unwrap().2.query_off = true;
    let alone = ragged(&specs);
    kernels(&m).unwrap().2.query_off = false;
    assert_eq!(alone, layers + engram, "the queries kept off");
    for (name, rows, queries) in [
        ("300-random", 1, 0),
        ("300-random", 5, 0),
        ("1101-random", 12, queries),
    ] {
        assert_eq!(solo(name, rows), 0, "a solo block of {rows} rows");
        // the tests' switch: what a batched stream compares with, the projection submitted ahead too
        native.solo(true);
        let want = layers + engram + queries;
        assert_eq!(solo(name, rows), want, "{rows} rows, switched");
        native.solo(false);
    }
}

/// The start-up check on this model's weights and its draft's: on when its only rank passes, that is, on a qualified
/// machine. Beside a peer that does not pass (`Identity` gathers zeros for it) either rank turns all of it off, and its
/// calls have the bytes of a launch without it.
#[test]
fn native_needs_every_rank() {
    let heads = |m: &Model, d: &Draft| {
        let k = kernels(m).unwrap();
        let on = (k.2.native.is_some(), k.2.native_head.is_some());
        [on.0, on.1, d.native_head.is_some()]
    };
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let specs = [("1101-random", 6), ("300-random", 6)];
    let tiles = trunk_of(&m, &specs);
    let mut d = crate::dspark::tests::draft(&m);
    let mut timed = || {
        let t = std::time::Instant::now();
        let on = m
            .qualify_tensor_unit(Some(&mut d), &Identity::new(0, 1))
            .unwrap();
        println!("start-up check: {:.0?}", t.elapsed());
        assert_eq!(heads(&m, &d), [on; 3]);
        on
    };
    let on = timed();
    assert_eq!(on, timed());
    assert_eq!(on, qualified_machine().is_ok());
    for rank in 0..2 {
        let peer = Identity::new(rank, 2);
        assert!(!m.qualify_tensor_unit(Some(&mut d), &peer).unwrap());
        assert_eq!(heads(&m, &d), [false; 3]);
        let got = trunk_of(&m, &specs);
        assert_bits("taps", &got.0, &tiles.0);
        assert_bits("logits", &got.1, &tiles.1);
    }
}

/// `MLX_MAX_OPS_PER_BUFFER`, which leoctl sets for every launch (`RANK_ENV`): MLX ends a command buffer behind the first
/// dispatch over it, whatever runs there. A layer starts one, behind the sum of the layer before.
const LIMIT: usize = 32;

/// The kernels of every layer, in order, of a verify of each call (the rows of streams that all continue the case `name`)
/// with the projections on the tensor unit. This rank sums nothing: on two ranks each sum, and the copy MLX may make of its
/// input, come on top.
fn layer_kernels(m: &Model, name: &'static str, calls: &[Vec<usize>]) -> Vec<Vec<Vec<String>>> {
    use leo_mlx_sys::tp;
    let _native = On::new(m);
    let case = Case::open(name);
    let base = case.prefill(&m.cfg);
    let trace = tempfile::NamedTempFile::new().unwrap();
    tp::timeline_start(trace.path().to_str().unwrap(), 0).unwrap();
    let windows: Vec<_> = calls
        .iter()
        .map(|rows| {
            let mut caches = vec![base.clone(); rows.len()];
            let mut refs: Vec<&mut Cache> = caches.iter_mut().collect();
            let ids: Vec<Array> = rows.iter().map(|&r| u32s(&block_ids(&case, r))).collect();
            let choice = Choice::of(rows.iter().sum());
            let from = tp::timeline_now_ns();
            let (t, _) = m.trunk_batch(&ids, &mut refs, &comm(), choice).unwrap();
            leo_mlx::eval(&[&t.taps, &t.half]).unwrap();
            leo_mlx::synchronize().unwrap();
            from..tp::timeline_now_ns()
        })
        .collect();
    tp::timeline_flush();
    let text = std::fs::read_to_string(trace.path()).unwrap();
    let events: Vec<serde_json::Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let of = |e: &serde_json::Value, k: &str| e[k].as_u64().unwrap_or_default();
    let named = |name| events.iter().filter(move |e| e["name"] == name);
    let kernels: HashMap<u64, &str> = named("gpu_op_name")
        .map(|e| (of(e, "id"), e["op"].as_str().unwrap()))
        .collect();
    let layers = |window: &std::ops::Range<u64>| {
        let mut order: Vec<(u64, &str)> = named("gpu_dispatch")
            .map(|e| (of(e, "start_ns"), kernels[&of(e, "kernel")]))
            .filter(|e| window.contains(&e.0))
            .collect();
        order.sort_by_key(|e| e.0);
        let layers: Vec<Vec<String>> = order
            .split_inclusive(|e| e.1.contains("hc_post"))
            .take(m.cfg.n_layers())
            .map(|l| l.iter().map(|e| e.1.to_owned()).collect())
            .collect();
        assert_eq!(layers.len(), m.cfg.n_layers());
        layers
    };
    windows.iter().map(layers).collect()
}

/// The place of the first kernel `name` among `kernels`, from 1.
fn place(kernels: &[String], name: &str) -> Option<usize> {
    kernels.iter().position(|k| k.contains(name)).map(|i| i + 1)
}

/// The MoE's shared and routed `up` run side by side, unless a command buffer ends between them ([`LIMIT`]). A layer without
/// other work of a verify on the tensor unit whose windows are all full never gets that far before the routed `up`, at 2 to 8
/// streams and 9 to 32 rows. The next test has the index sources; a call with a stream that still fills its window is not
/// covered.
#[test]
fn the_limit_never_parts_shared_and_routed_up() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let calls = [
        vec![5, 4],
        vec![16, 16],
        vec![3; 3],
        vec![3; 4],
        vec![2; 5],
        vec![2; 6],
        vec![3; 7],
        vec![2; 8],
        vec![4; 8],
    ];
    for (rows, mut layers) in calls.iter().zip(layer_kernels(&m, "300-random", &calls)) {
        layers.sort_by_key(Vec::len);
        let kernels = &layers[layers.len() / 2];
        let alike = layers.iter().filter(|l| l.len() == kernels.len()).count();
        assert!(alike >= 25, "{alike} layers alike");
        let n: usize = rows.iter().sum();
        assert!(NATIVE_ROWS.contains(&n), "{rows:?}");
        let place = |name| place(kernels, name);
        let shared = place("native_shared_up").unwrap();
        println!(
            "{rows:?}: shared `up` is dispatch {shared} of {}",
            kernels.len()
        );
        let order = ["moe_grouped_plan", "moe_grouped_up", "native_shared_down"].map(place);
        // the pack of its operand is before it, beside plan or in front of it
        assert_eq!(order[1], Some(shared + 1), "{rows:?}");
        assert!(order[0] < Some(shared) && order[2] > order[1], "{rows:?}");
        assert!(place("moe_grouped_shared").is_none(), "{rows:?}");
        // on two ranks behind the attention's sum, whose input MLX may copy first
        let last = shared + 2;
        assert!(
            last <= LIMIT,
            "{} streams, {n} rows: an ordinary layer has grown to {last} dispatches up to the MoE's shared `up` (the \
             attention's sum and the copy of its input counted), and MLX ends a command buffer behind dispatch {}. An end \
             between shared and routed `up` makes the routed one wait, 1.5 ms per verify when it was measured: \
             docs/design.md, \"Batched verify: where command buffers end\"",
            rows.len(),
            LIMIT + 1
        );
    }
}

/// The layers in which a command buffer ends between the two `up` when every stream selects on its block, by counting: only
/// index sources, in calls of three or four streams. Their work grows with the streams, so any dispatch more or less moves
/// this to other calls, and so does another context length in layers 2 to 20 (docs/design.md, "Batched verify: where command
/// buffers end").
#[test]
fn the_limit_parts_the_two_up_in_few_index_sources() {
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let calls: Vec<Vec<usize>> = (2..=MAX_BATCH)
        .map(|streams| vec![9usize.div_ceil(streams); streams])
        .collect();
    for (rows, layers) in calls.iter().zip(layer_kernels(&m, "1101-random", &calls)) {
        let up: Vec<usize> = (layers.iter())
            .map(|k| place(k, "native_shared_up").unwrap())
            .collect();
        println!("{rows:?}: shared `up` is dispatch {up:?}");
        // behind the attention's sum, and with a copy of its input
        let parted = [1, 2].map(|sum| -> Vec<usize> {
            let ends = |l: &usize| (up[*l] + sum).is_multiple_of(LIMIT + 1);
            (0..up.len()).filter(ends).collect()
        });
        let want: [&[usize]; 2] = match rows.len() {
            3 => [&[], &[28, 32, 36]],
            4 => [&[28, 32, 36], &[2, 8, 20]],
            _ => [&[], &[]],
        };
        assert_eq!(parted, want, "{rows:?}");
    }
}
