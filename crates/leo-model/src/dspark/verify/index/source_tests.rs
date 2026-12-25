//! A one-stream block's compressor and indexer ([`token_parts`] and [`block_step`], both on [`compress_block`]) against
//! the separate MLX and census dispatches they stand for, bit for bit, on the reduced model's weights:
//! - mode B against [`token_step`] on one row after another;
//! - mode C against [`separate_block_step`], since its candidate rows are padded to the block's width, as no single
//!   token's are.
//!
//! Every layer that compresses or indexes runs its whole attention: the outputs, the block state, the rollback state
//! and cache slots 1-5 are compared, then the rollback to every row and further blocks on top of it.

use leo_mlx::test::gpu_lock;

use super::*;
use crate::Cache;
use crate::batch::tests::core_starts;
use crate::dspark::verify::attn::{
    Core, Projected, attention, prepare, project, stack, window_parts,
};
use crate::dspark::verify::rollback::{LayerStash, VerifyStash, rollback};
use crate::dspark::verify::tests::{assert_bits, assert_cache_eq, model};
use crate::dspark::verify::{Rows, kernels};
use crate::kernels::attn::tests::{Rng, bf16_array};
use crate::kernels::dspark_verify::fold::window_folded;
use crate::kernels::index::PackMode;

/// `DF._rows(p, v)`: `x @ w.T` of each row of x [1, R, K] on its own, joined: [1, R, N].
fn joined(x: &Array, w: &Array) -> Result<Array> {
    let rows = (0..x.shape()[1])
        .map(|j| linear(&row3(x, j)?, w))
        .collect::<Result<Vec<_>>>()?;
    ops::concatenate(&rows.iter().collect::<Vec<_>>(), 1)
}

/// [`block_step`] with the compressor and the index keys as separate dispatches: MLX's ops, the census RoPE and pack.
#[allow(clippy::too_many_arguments)]
fn separate_block_step(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    x: &Array,
    qr: &Array,
    start: u32,
    cache: &mut LayerCache,
    shared: &mut BlockShared,
) -> Result<Option<CompressorRows>> {
    let spec = layer_spec(&m.cfg, l)?;
    let (st, ratio) = (&m.index, spec.ratio);
    ensure!(
        ratio > 0 && !reuses_parts(&spec),
        "layer {l}: no compressor or indexer"
    );
    let eps = st.cfg.norm_eps;
    let w = &m.layers[l].attn;
    let r = u32::try_from(x.shape()[0])?;
    let x3 = ops::reshape(x, &[1, i32::try_from(r)?, -1])?;
    let end = start + r;
    let first = i32::try_from(start / ratio)?;
    // the emitted rows' positions: range(start // ratio * ratio, end // ratio * ratio, ratio)
    let emitted: Vec<usize> = (start / ratio * ratio..end / ratio * ratio)
        .step_by(ratio as usize)
        .map(|p| p as usize)
        .collect();
    let mut latent = None;
    let mut stash = None;
    if spec.kv_source {
        let c = w
            .compressor
            .as_ref()
            .with_context(|| format!("layer {l}: kv source without a compressor"))?;
        if ratio == 1 {
            latent = Some(norm(&joined(&x3, &c.wkv)?, &c.norm, eps)?);
        } else {
            let (wkv32, wgate32) = weights32(l, c)?;
            let x32 = ops::astype(&x3, Dtype::F32)?;
            let (kv, gate) = (joined(&x32, wkv32)?, joined(&x32, wgate32)?);
            let rem = i32::try_from(start % ratio)?;
            let (all_kv, all_gate) = with_pending(cache, rem, &kv, &gate)?;
            let (lat, pend_kv, pend_gate) =
                pool(&all_kv, &all_gate, ratio, &c.norm, eps, x3.dtype())?;
            (cache.pend_kv, cache.pend_gate) = (pend_kv, pend_gate);
            latent = lat;
            stash = Some((all_kv, all_gate));
        }
        shared.kv = Some(prefix(cache.kv.view(), first, "slot 2")?);
    }
    let emitted_rope = match &latent {
        Some(lat) => {
            ensure!(
                lat.shape()[1] == i32::try_from(emitted.len())?,
                "layer {l}: {} latent rows for {} positions",
                lat.shape()[1],
                emitted.len()
            );
            Some(rope_rows_at(st, &emitted)?)
        }
        None => None,
    };
    if let Some(selection) = spec.selection {
        let iw = w
            .indexer
            .as_ref()
            .with_context(|| format!("layer {l}: index source without an indexer"))?;
        if let Some(kw) = key_weights(iw)? {
            let keys = match (&latent, &emitted_rope) {
                (Some(lat), Some((cos, sin))) => {
                    let key = norm(&joined(lat, kw.wk)?, kw.k_norm, eps)?;
                    let key = st
                        .kernels
                        .pack
                        .call(&st.kernels.rope.call(&key, cos, sin)?, PackMode::IndexKey)?;
                    cache.index_k.append(&key, first)?
                }
                _ => prefix(cache.index_k.view(), first, "index keys")?,
            };
            shared.index_k = Some(keys);
        }
        let keys = shared
            .index_k
            .clone()
            .context("index-source layer without index keys from a kv-source layer")?;
        let positions: Vec<usize> = (start..end).map(|p| p as usize).collect();
        let (qcos, qsin) = rope_rows_at(st, &positions)?;
        let q = k.proj.each_row(qr, &iw.wq_b)?;
        let q = finish_query(st, &ops::expand_dims(&q, &[0])?, &qcos, &qsin)?;
        let weights = (0..i32::try_from(r)?)
            .map(|j| index_weights(&st.cfg, &iw.weights_proj, &row3(&x3, j)?))
            .collect::<Result<Vec<_>>>()?;
        let weights = ops::concatenate(&weights.iter().collect::<Vec<_>>(), 1)?;
        let queries = Queries {
            q: &q,
            weights: &weights,
        };
        let req = SelectReq {
            keys: &keys,
            start,
            rows: r,
            candidates: shared.candidates.as_ref(),
        };
        let (ids, candidates) = select_rows(m, k, l, selection, ratio, queries, &[req])?
            .streams
            .pop()
            .context("one selection")?;
        if candidates.is_some() {
            shared.candidates = candidates;
        }
        shared.idx = Some(ids);
    }
    if let (Some(lat), Some((cos, sin))) = (&latent, &emitted_rope) {
        let rows = kv_row(&st.kernels, lat, &RopeRow { cos, sin })?;
        shared.kv = Some(cache.kv.append(&rows, first)?);
    }
    let (Some(kv), Some(idx)) = (&shared.kv, &shared.idx) else {
        bail!("layer {l} before the block's first kv-source and index-source layers");
    };
    shared.parts = Some(CompressedParts::block(kv, idx, r as usize)?);
    Ok(stash)
}

/// [`attention`] of layer `l` with the separate dispatches: mode A as it is, mode B on [`token_step`], mode C on
/// [`separate_block_step`].
fn separate_attention(
    m: &Model,
    k: &VerifyKernels,
    l: usize,
    p: &Projected,
    start: usize,
    cache: &mut LayerCache,
    shared: &mut BlockShared,
) -> Result<(Array, LayerStash)> {
    let (core, mut stash) = prepare(m, k, l, p, start, cache, shared, None, true)?;
    let (r, at) = (p.q.shape()[0], u32::try_from(start)?);
    match core {
        Core::Done(oq) => return Ok((oq, stash)),
        Core::Window => {}
        Core::Block => {
            let x = p.source_x(l)?;
            stash.compressor = separate_block_step(m, k, l, x, &p.qr, at, cache, shared)?;
        }
        Core::Tokens { pending, pooling } => {
            let (mut parts, mut projected) = (Vec::new(), Vec::new());
            for j in 0..r {
                let (x, qr) = (row2(p.source_x(l)?, j)?, row2(&p.qr, j)?);
                let step = shared.token(j as usize, r as usize);
                let (part, own) =
                    token_step(m, l, Some(&x), &qr, None, at + j as u32, cache, step)?;
                parts.push(part);
                projected.extend(own);
            }
            let refs: Vec<(&Array, &Array)> = parts.iter().map(|(p, i)| (p, i)).collect();
            shared.parts = Some(CompressedParts::per_token(&refs)?);
            stash.compressor = pooling.then(|| stack(pending, projected)).transpose()?;
        }
    }
    let (parts, block) = (window_parts(m, l, shared)?, &stash.window);
    let sink = &m.layers[l].attn.attn_sink;
    let oq = if window_folded(r as usize) {
        k.fold
            .window_attention(&k.attn, &p.q, block, parts, sink, &p.cos, &p.sin)?
    } else {
        k.attn
            .window_attention(&p.q, block, parts, sink, &p.cos, &p.sin)?
    };
    Ok((oq, stash))
}

/// The most rows of a block here.
const MOST: usize = 6;

/// The layers that compress or index, with random inputs for three blocks of up to [`MOST`] rows, and a cache of those
/// layers only.
struct Bench<'a> {
    m: &'a Model,
    k: &'a VerifyKernels,
    layers: Vec<usize>,
    /// Per block and layer.
    inputs: Vec<Vec<Projected>>,
}

/// One block's outcome besides the cache: every named array, and what the rollback needs.
struct Outcome {
    arrays: Vec<(String, Array)>,
    stash: VerifyStash,
}

impl<'a> Bench<'a> {
    fn new(m: &'a Model, k: &'a VerifyKernels) -> Self {
        let layers: Vec<usize> = (0..m.cfg.n_layers())
            .filter(|&l| {
                let spec = layer_spec(&m.cfg, l).unwrap();
                spec.ratio > 0 && !reuses_parts(&spec)
            })
            .collect();
        assert_eq!(layers, [2, 8, 14, 20, 24, 28, 32, 36]);
        let mut rng = Rng(0xb10c_5eed);
        let (r, hc, dim) = (MOST as i32, m.cfg.hc_mult() as i32, m.cfg.dim() as i32);
        let inputs = (0..3)
            .map(|block| {
                let (cos, sin) = cos_sin_rows(&m.index.rope, 4700 + 100 * block, MOST).unwrap();
                layers
                    .iter()
                    .map(|&l| {
                        let h =
                            bf16_array(&rng.uniforms((r * hc * dim) as usize, 1.0), &[r, hc * dim]);
                        let pre =
                            Array::from_slice(&rng.uniforms((r * hc) as usize, 1.0), &[r, hc]);
                        let rows = Rows { h, pre };
                        project(m, k, l, &rows, cos.clone(), sin.clone(), false).unwrap()
                    })
                    .collect()
            })
            .collect();
        Self {
            m,
            k,
            layers,
            inputs,
        }
    }

    /// The bench's layers of a whole cache.
    fn cache(&self, whole: &Cache) -> Cache {
        let layers = self.layers.iter().map(|&l| whole.layers[l].clone());
        Cache {
            layers: layers.collect(),
        }
    }

    /// The first `r` rows of input block `block` on `cache`, on the shipped paths or the separate dispatches.
    fn run(&self, separate: bool, cache: &mut Cache, block: usize, r: usize) -> Outcome {
        let (m, k) = (self.m, self.k);
        let before = cache.layers[0].offset;
        let ids: Vec<u32> = (0..r as u32).map(|j| 100 + 7 * j).collect();
        let ids = Array::from_slice(&ids, &[1, r as i32]);
        let mut stash = VerifyStash::new(ids, before, cache.layers[0].history.clone());
        let mut shared = BlockShared::default();
        let mut arrays: Vec<(String, Array)> = Vec::new();
        for (i, &l) in self.layers.iter().enumerate() {
            let p = self.inputs[block][i].rows(0, r).unwrap();
            let c = &mut cache.layers[i];
            let step = if separate {
                separate_attention
            } else {
                attention
            };
            let (oq, own) = step(m, k, l, &p, before as usize, c, &mut shared)
                .unwrap_or_else(|e| panic!("layer {l} at {before}, {r} rows: {e:#}"));
            c.offset = before + r as i32;
            let mut named = |what: &str, a: Option<&Array>| {
                arrays.extend(a.map(|a| (format!("layer {l} {what}"), a.clone())));
            };
            named("output", Some(&oq));
            named("window block", Some(&own.window));
            named("compressor kv", own.compressor.as_ref().map(|c| &c.0));
            named("compressor gate", own.compressor.as_ref().map(|c| &c.1));
            let parts = shared.parts.as_ref();
            named("pooled rows", parts.and_then(|p| p.pooled()));
            named("pooled ids", parts.map(|p| p.indices()));
            named("block kv", shared.kv.as_ref());
            named("block keys", shared.index_k.as_ref());
            named("block ids", shared.idx.as_ref());
            named("block candidates", shared.candidates.as_ref());
            for (j, t) in shared.tokens.iter().enumerate() {
                named(&format!("row {j} kv"), t.kv.as_ref());
                named(&format!("row {j} keys"), t.index_k.as_ref());
                named(&format!("row {j} ids"), t.idx.as_ref());
                named(&format!("row {j} candidates"), t.candidates.as_ref());
            }
            stash.layers.push(own);
        }
        Outcome { arrays, stash }
    }

    /// [`rollback`] of the slots the attention writes: the Engram's history, which no block here hashes, stays.
    fn rollback(&self, cache: &mut Cache, stash: VerifyStash, m: usize) {
        let e = &self.m.engram;
        let history = cache.layers[0].history.clone();
        rollback(cache, stash, m, self.m.cfg.window(), &e.hasher, e.depth).unwrap();
        cache.layers[0].history = history;
    }

    /// Blocks of `r` rows at the start of `whole`, rolled back to every row, each followed by two more blocks (the last
    /// one appends into a buffer the slots already hold), against the kept rows alone on the separate dispatches.
    fn check(&self, whole: &Cache, r: usize) {
        let base = self.cache(whole);
        let start = base.layers[0].offset;
        let what = format!("start {start}, {r} rows");
        let mut full = base.clone();
        let want_first = self.run(true, &mut full, 0, r);
        for m in 0..r {
            let mut got = base.clone();
            let first = self.run(false, &mut got, 0, r);
            if m == 0 {
                same(&what, &first, &want_first);
                assert_cache_eq(&what, &got, &full);
            }
            self.rollback(&mut got, first.stash, m);
            let mut want = base.clone();
            self.run(true, &mut want, 0, m + 1);
            let mut what = format!("{what}, kept {}", m + 1);
            assert_cache_eq(&what, &got, &want);
            for (block, r) in [(1, 2 + (r + m) % 3), (2, 1 + (r + 2 * m) % 4)] {
                what = format!("{what}, then {r} rows");
                let next = self.run(false, &mut got, block, r);
                let mut full = want.clone();
                same(&what, &next, &self.run(true, &mut full, block, r));
                assert_cache_eq(&what, &got, &full);
                // keep some of its rows, from one to all
                let keep = 1 + (m + r) % r;
                self.rollback(&mut got, next.stash, keep - 1);
                self.run(true, &mut want, block, keep);
                what = format!("{what}, kept {keep}");
                assert_cache_eq(&what, &got, &want);
            }
        }
    }
}

/// Two outcomes hold the same arrays, bit for bit.
fn same(what: &str, got: &Outcome, want: &Outcome) {
    let all = got.arrays.iter().chain(&want.arrays).map(|a| &a.1);
    leo_mlx::eval(&all.collect::<Vec<_>>()).unwrap();
    let names = |o: &Outcome| o.arrays.iter().map(|a| a.0.clone()).collect::<Vec<_>>();
    assert_eq!(names(got), names(want), "{what}");
    for ((name, g), (_, w)) in got.arrays.iter().zip(&want.arrays) {
        assert_bits(&format!("{what}: {name}"), g, w);
    }
}

/// [`Bench::check`] of every row count of `rows` from every position of `starts`.
fn blocks(starts: &[usize], rows: &[usize]) {
    let _g = gpu_lock();
    let m = model();
    let caches = core_starts(&m, 1, starts);
    let guard = kernels(&m).unwrap();
    let bench = Bench::new(&m, &guard.2);
    for (i, &start) in starts.iter().enumerate() {
        let whole = &caches[caches.len() - starts.len() + i].1;
        assert_eq!(whole.layers[0].offset as usize, start);
        for &r in rows {
            bench.check(whole, r);
        }
    }
}

/// Mode B at both parities, with every selection known, with layer 20 on scores and at the step between the two.
#[test]
fn token_blocks_equal_one_token_steps() {
    blocks(&[128, 275, 511, 700], &[2]);
}

/// Mode C at both parities, and blocks that start in mode B and cross into it.
#[test]
fn whole_blocks_equal_separate_dispatches() {
    blocks(&[1022, 1023, 2050], &[2]);
}

/// Blocks of three rows from a filling window and in mode B, which complete one or two groups.
#[test]
fn longer_blocks_equal_separate_dispatches() {
    blocks(&[127, 301], &[3]);
}

/// Blocks of six rows in mode C, which complete three groups at ratio 2.
#[test]
fn six_row_blocks_equal_separate_dispatches() {
    blocks(&[1101], &[6]);
}

/// Every row count at both parities around every change of mode, with every rollback.
#[test]
#[ignore = "check-long: blocks of 1 to 6 rows from 27 positions with every rollback"]
fn blocks_equal_separate_dispatches_all() {
    let starts = [
        0, 1, 125, 126, 127, 128, 129, 274, 275, 276, 300, 301, 510, 511, 512, 513, 700, 701, 1020,
        1021, 1022, 1023, 1024, 1025, 1101, 2050, 2051,
    ];
    blocks(&starts, &[1, 2, 3, 4, 5, 6]);
}

/// Blocks of 1 to 6 rows in modes B and C at both parities reach exactly the pipelines that the draft's load compiles.
#[test]
fn blocks_reach_the_pipelines_compiled_at_load() {
    let starts = [274, 275, 1022, 1023];
    let _g = gpu_lock();
    let m = model();
    let caches = core_starts(&m, 1, &starts);
    let k = VerifyKernels::new(&m.cfg, m.size).unwrap();
    k.source.warm().unwrap();
    let compiled = k.source.ran.take();
    let bench = Bench::new(&m, &k);
    for (_, whole, _) in &caches[caches.len() - starts.len()..] {
        for r in 1..=MOST {
            bench.run(false, &mut bench.cache(whole), 0, r);
        }
    }
    assert_eq!(k.source.ran.take(), compiled);
}

/// The one pass over the checkpoint's bf16 weights gives the compressors' projections: MLX's GEMV of each row alone, at
/// ratio 2 on the f32 copies.
#[test]
fn projections_equal_one_row_products() {
    let _g = gpu_lock();
    let m = model();
    let guard = kernels(&m).unwrap();
    let bench = Bench::new(&m, &guard.2);
    for (i, &l) in bench.layers.iter().enumerate() {
        let Some(c) = &m.layers[l].attn.compressor else {
            continue;
        };
        for r in 1..=MOST {
            let p = bench.inputs[0][i].rows(0, r).unwrap();
            let x = p.source_x(l).unwrap();
            let (kv, gate) = guard.2.source.project(x, &c.wkv, c.wgate.as_ref()).unwrap();
            let x3 = ops::expand_dims(x, &[0]).unwrap();
            let what = format!("layer {l}, {r} rows");
            let Some(gate) = gate else {
                assert_bits(&what, &kv, &joined(&x3, &c.wkv).unwrap());
                continue;
            };
            let (wkv32, wgate32) = weights32(l, c).unwrap();
            let x32 = ops::astype(&x3, Dtype::F32).unwrap();
            assert_bits(&format!("{what} kv"), &kv, &joined(&x32, wkv32).unwrap());
            assert_bits(
                &format!("{what} gate"),
                &gate,
                &joined(&x32, wgate32).unwrap(),
            );
        }
    }
}
