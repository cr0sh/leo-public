//! Several streams' compressors and indexers ([`block_steps`], in the ragged core) over consecutive blocks against each
//! stream's own attention, bit for bit, on the reduced model's weights and random rows. Between the blocks every stream
//! rolls back to one of its rows, and streams leave and join. So the slots' buffers go through all their states: none
//! yet, a first one, and two of which the idle one misses the rows of the block before, less what the rollback dropped.
//! The outputs, the block states, the rollback states and cache slots 1-5 are compared after every block, and the slots
//! after every rollback.

use leo_mlx::test::gpu_lock;

use super::*;
use crate::Cache;
use crate::batch::tests::core_starts;
use crate::dspark::verify::attn::{Projected, attention, project};
use crate::dspark::verify::batch::{CoreMemo, Stream, ragged_core};
use crate::dspark::verify::rollback::{LayerStash, VerifyStash, rollback};
use crate::dspark::verify::tests::{assert_bits, assert_cache_eq, model};
use crate::dspark::verify::{MAX_ROWS, Rows, kernels};
use crate::kernels::attn::tests::{Rng, bf16_array};
use crate::kernels::batch_window::RAGGED_CALLS;
use crate::kernels::dspark_verify::attn::cos_sin_at;
use crate::kernels::dspark_verify::native::tests::On;
use crate::kernels::dspark_verify::native::{Attended, NATIVE_ROWS, NativeProj};

/// The layers that compress or index, and random rows for them: per block and layer [`MAX_ROWS`] of them.
struct Bench<'a> {
    m: &'a Model,
    k: &'a VerifyKernels,
    /// Takes the calls of its rows as in a verify on the tensor unit's projections: one dispatch builds the windows, and the
    /// output is an operand when every window is full.
    native: Option<&'a NativeProj>,
    layers: Vec<usize>,
    inputs: Vec<Vec<Projected>>,
}

/// One stream's cache as the ragged calls leave it, and as its own calls do.
struct Live {
    name: String,
    ragged: Cache,
    alone: Cache,
}

/// Named arrays, in one order for either path.
type Named = Vec<(String, Array)>;

/// The block state's arrays.
fn state(shared: &BlockShared, out: &mut Named) {
    let mut named =
        |what: &str, a: Option<&Array>| out.extend(a.map(|a| (what.to_string(), a.clone())));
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
}

/// A layer's rollback state.
fn stashed(stash: &LayerStash, out: &mut Named) {
    out.push(("window block".into(), stash.window.clone()));
    if let Some((kv, gate)) = &stash.compressor {
        out.push(("compressor kv".into(), kv.clone()));
        out.push(("compressor gate".into(), gate.clone()));
    }
}

impl<'a> Bench<'a> {
    fn new(m: &'a Model, k: &'a VerifyKernels, blocks: usize) -> Self {
        let layers: Vec<usize> = (0..m.cfg.n_layers())
            .filter(|&l| {
                let spec = layer_spec(&m.cfg, l).unwrap();
                spec.ratio > 0 && !reuses_parts(&spec)
            })
            .collect();
        assert_eq!(layers, [2, 8, 14, 20, 24, 28, 32, 36]);
        let mut rng = Rng(0xba7c_5eed);
        let (r, hc, dim) = (MAX_ROWS as i32, m.cfg.hc_mult() as i32, m.cfg.dim() as i32);
        let inputs = (0..blocks)
            .map(|block| {
                let at: Vec<usize> = (0..MAX_ROWS).map(|j| 1000 * block + 77 * j).collect();
                let (cos, sin) = cos_sin_at(&m.index.rope, &at).unwrap();
                layers
                    .iter()
                    .map(|&l| {
                        let h =
                            bf16_array(&rng.uniforms((r * hc * dim) as usize, 1.0), &[r, hc * dim]);
                        let pre =
                            Array::from_slice(&rng.uniforms((r * hc) as usize, 1.0), &[r, hc]);
                        let rows = Rows { h, pre };
                        project(m, k, l, &rows, cos.clone(), sin.clone(), true).unwrap()
                    })
                    .collect()
            })
            .collect();
        Self {
            m,
            k,
            native: None,
            layers,
            inputs,
        }
    }

    /// The bench's layers of a whole cache, moved out while `f` has them.
    fn with_layers<T>(&self, whole: &mut Cache, f: impl FnOnce(&mut Cache) -> T) -> T {
        let layers = self.layers.iter();
        let mut own = Cache {
            layers: layers
                .map(|&l| {
                    let left = whole.layers[l].clone();
                    std::mem::replace(&mut whole.layers[l], left)
                })
                .collect(),
        };
        let out = f(&mut own);
        for (&l, layer) in self.layers.iter().zip(own.layers) {
            whole.layers[l] = layer;
        }
        out
    }

    fn assert_caches(&self, what: &str, s: &mut Live) {
        self.with_layers(&mut s.ragged, |ragged| {
            self.with_layers(&mut s.alone, |alone| assert_cache_eq(what, ragged, alone));
        });
    }

    /// One ragged block of `calls` (stream of `live`, its rows) on the rows of input `block` against each stream's own
    /// block, then the rollback of each to its row `keep(stream, rows)`.
    fn block(
        &self,
        what: &str,
        live: &mut [Live],
        block: usize,
        calls: &[(usize, usize)],
        keep: impl Fn(usize, usize) -> usize,
    ) {
        let (m, k) = (self.m, self.k);
        let mut offset = 0;
        let mut streams: Vec<Stream> = calls
            .iter()
            .map(|&(s, r)| {
                let start = live[s].ragged.layers[self.layers[0]].offset as usize;
                offset += r;
                Stream::new(start, r, offset - r)
            })
            .collect();
        let mut shared: Vec<BlockShared> = calls.iter().map(|_| BlockShared::default()).collect();
        let mut stashes: Vec<[VerifyStash; 2]> = calls
            .iter()
            .zip(&streams)
            .map(|(&(s, r), stream)| {
                let ids: Vec<u32> = (0..r as u32).map(|j| 100 + 7 * j).collect();
                let ids = Array::from_slice(&ids, &[1, r as i32]);
                let history = live[s].alone.layers[self.layers[0]].history.clone();
                let stash = VerifyStash::new(ids, stream.start as i32, history);
                [stash.clone(), stash]
            })
            .collect();
        let mut memo = CoreMemo::default();
        let (mut got, mut want): (Named, Named) = (vec![], vec![]);
        for (i, &l) in self.layers.iter().enumerate() {
            let p = self.inputs[block][i].rows(0, offset).unwrap();
            let mut caches: Vec<Option<&mut Cache>> =
                live.iter_mut().map(|s| Some(&mut s.ragged)).collect();
            let mut caches: Vec<&mut Cache> = calls
                .iter()
                .map(|&(s, _)| caches[s].take().expect("a stream once per call"))
                .collect();
            let native =
                (self.native).filter(|_| calls.len() >= 2 && NATIVE_ROWS.contains(&offset));
            let (oq, own) = ragged_core(m, k, l, &p, &mut streams, &mut caches, &mut memo, native)
                .unwrap_or_else(|e| panic!("{what} layer {l}: {e:#}"));
            let mut outputs = vec![];
            for (c, s) in caches.iter_mut().zip(&streams) {
                c.layers[l].offset = (s.start + s.rows) as i32;
            }
            for (j, (&(s, _), own)) in calls.iter().zip(own).enumerate() {
                let stream = &streams[j];
                let rows = |a: &Array| {
                    let (lo, hi) = (stream.offset as i32, (stream.offset + stream.rows) as i32);
                    ops::slice(a, &[lo, 0], &[hi, a.shape()[1]], &[1, 1]).unwrap()
                };
                let cache = &mut live[s].alone.layers[l];
                let p = p.rows(stream.offset, stream.rows).unwrap();
                let (alone, stash) =
                    attention(m, k, l, &p, stream.start, cache, &mut shared[j]).unwrap();
                cache.offset = (stream.start + stream.rows) as i32;
                let first = got.len();
                if let Attended::Rows(oq) = &oq {
                    got.push(("output".into(), rows(oq)));
                    want.push(("output".into(), alone));
                } else {
                    outputs.push(alone);
                }
                state(&stream.shared, &mut got);
                stashed(&own, &mut got);
                state(&shared[j], &mut want);
                stashed(&stash, &mut want);
                for (name, _) in got[first..].iter_mut().chain(&mut want[first..]) {
                    *name = format!("{what}: {} layer {l} {name}", live[s].name);
                }
                stashes[j][0].layers.push(own);
                stashes[j][1].layers.push(stash);
            }
            if let Attended::Packed(oq) = oq {
                let outputs = ops::concatenate(&outputs.iter().collect::<Vec<_>>(), 0).unwrap();
                let alone = native.expect("an operand").pack(&outputs).unwrap();
                for (named, o) in [(&mut got, oq), (&mut want, alone)] {
                    named.push((format!("{what}: layer {l} output codes"), o.codes));
                    named.push((format!("{what}: layer {l} output scales"), o.scales));
                }
            }
        }
        let all = got.iter().chain(&want).map(|a| &a.1);
        leo_mlx::eval(&all.collect::<Vec<_>>()).unwrap();
        assert_eq!(got.len(), want.len(), "{what}");
        for ((name, g), (other, w)) in got.iter().zip(&want) {
            assert_eq!(name, other);
            assert_bits(name, g, w);
        }
        // what a caller holds between blocks: the caches and the rollback states
        drop((got, want, memo, streams, shared));
        for (&(s, r), [ragged, alone]) in calls.iter().zip(stashes) {
            let s_name = format!("{what}: {} of {r} rows", live[s].name);
            self.assert_caches(&s_name, &mut live[s]);
            let kept = keep(s, r);
            assert!(kept < r);
            let live = &mut live[s];
            self.with_layers(&mut live.ragged, |c| self.rollback(c, ragged, kept));
            self.with_layers(&mut live.alone, |c| self.rollback(c, alone, kept));
            self.assert_caches(&format!("{s_name}, kept {}", kept + 1), live);
        }
    }

    /// [`rollback`] of the slots the attention writes: the Engram's history, which no block here hashes, stays.
    fn rollback(&self, cache: &mut Cache, stash: VerifyStash, m: usize) {
        let e = &self.m.engram;
        let history = cache.layers[0].history.clone();
        rollback(cache, stash, m, self.m.cfg.window(), &e.hasher, e.depth).unwrap();
        cache.layers[0].history = history;
    }
}

/// The streams on the start caches `starts` of [`core_starts`] with synthetic ones at `synthetic` (from index 7 on).
fn streams(m: &Model, synthetic: &[usize], starts: &[usize]) -> Vec<Live> {
    let caches = core_starts(m, 1, synthetic);
    let live = |&s: &usize| Live {
        name: caches[s].0.clone(),
        ragged: caches[s].1.clone(),
        alone: caches[s].1.clone(),
    };
    starts.iter().map(live).collect()
}

/// Eight streams in mode C at 1K to 16K keys and both parities over six blocks of different widths, two of them without
/// some of the streams.
#[test]
fn consecutive_blocks_equal_each_streams() {
    let _g = gpu_lock();
    let m = model();
    let guard = kernels(&m).unwrap();
    let bench = Bench::new(&m, &guard.2, 2);
    let synthetic = [2050, 2051, 16_387, 16_388, 1023, 4097];
    let mut live = streams(&m, &synthetic, &[7, 8, 9, 10, 11, 12, 2, 5]);
    let rows: [[usize; 8]; 6] = [
        [2, 2, 2, 2, 2, 2, 2, 2],
        [4, 1, 3, 2, 1, 5, 2, 3],
        [1, 6, 2, 0, 3, 1, 0, 4],
        [3, 2, 5, 4, 2, 3, 6, 1],
        [0, 3, 0, 1, 0, 2, 0, 1],
        [4, 4, 4, 4, 4, 4, 4, 4],
    ];
    for (c, rows) in rows.iter().enumerate() {
        let calls: Vec<(usize, usize)> = (0..8).map(|s| (s, rows[s])).collect();
        let calls: Vec<(usize, usize)> = calls.into_iter().filter(|c| c.1 > 0).collect();
        let what = format!("block {c}");
        bench.block(&what, &mut live, c % 2, &calls, |s, r| (s + c) % r);
    }
}

/// Streams of all three modes in one call, the mode C ones apart from each other, over four blocks.
#[test]
fn consecutive_mixed_blocks_equal_each_streams() {
    let _g = gpu_lock();
    let m = model();
    let guard = kernels(&m).unwrap();
    let bench = Bench::new(&m, &guard.2, 1);
    let mut live = streams(&m, &[2051, 16_387], &[7, 4, 8, 3, 2]);
    for (c, rows) in [
        [2, 2, 3, 1, 2],
        [1, 3, 4, 2, 3],
        [5, 1, 2, 1, 1],
        [2, 2, 2, 2, 2],
    ]
    .iter()
    .enumerate()
    {
        let calls: Vec<(usize, usize)> = rows.iter().copied().enumerate().collect();
        let what = format!("block {c}");
        bench.block(&what, &mut live, 0, &calls, |s, r| (s + 2 * c + 1) % r);
    }
}

/// Calls on the tensor unit's projections, whose full windows one dispatch builds: every cached window and rollback state is
/// then a view of a call's joined blocks, which the rollback and the next call read. Streams leave and join between the
/// blocks, one of them with a window that fills in its first.
#[test]
fn consecutive_native_blocks_equal_each_streams() {
    let _g = gpu_lock();
    let m = model();
    let _native = On::new(&m);
    let guard = kernels(&m).unwrap();
    let mut bench = Bench::new(&m, &guard.2, 2);
    bench.native = guard.2.native.as_ref();
    let mut live = streams(&m, &[2051, 4097, 125, 1023, 300], &[7, 8, 9, 10, 11]);
    let rows = [
        [3, 3, 0, 3, 0],
        [4, 0, 5, 2, 2],
        [2, 6, 4, 0, 3],
        [5, 5, 6, 6, 10],
        [3, 0, 3, 3, 3],
    ];
    RAGGED_CALLS.set(0);
    for (c, rows) in rows.iter().enumerate() {
        let calls = rows.iter().copied().enumerate().filter(|c| c.1 > 0);
        let calls: Vec<(usize, usize)> = calls.collect();
        let what = format!("native block {c}");
        bench.block(&what, &mut live, c % 2, &calls, |s, r| (s + c) % r);
    }
    assert_eq!(RAGGED_CALLS.get(), rows.len() * bench.layers.len());
}
/// Every accepted count of blocks of one to sixteen rows, in random calls of two to eight of twelve streams in all
/// modes, over 48 blocks in a row: streams cross from mode A to B and from B to C on the way.
#[test]
#[ignore = "check-long: 48 consecutive ragged blocks of 12 streams with random widths, rollbacks and members"]
fn consecutive_blocks_equal_each_streams_long() {
    let _g = gpu_lock();
    let m = model();
    let guard = kernels(&m).unwrap();
    let bench = Bench::new(&m, &guard.2, 3);
    let synthetic = [2050, 2051, 16_387, 16_388, 1010, 110, 33_001];
    for seed in 0..2 {
        let mut rng = Rng(0x10_0b10c + seed);
        let mut live = streams(&m, &synthetic, &[7, 8, 9, 10, 11, 12, 13, 2, 5, 4, 1, 3]);
        let mut below = |n: usize| rng.below(n as u64) as usize;
        for c in 0..48 {
            let mut order: Vec<usize> = (0..live.len()).collect();
            for i in (1..order.len()).rev() {
                order.swap(i, below(i + 1));
            }
            let mut left = MAX_ROWS;
            let mut calls = Vec::new();
            for &s in &order[..2 + below(7)] {
                let most = if below(6) == 0 { 16 } else { 5 };
                let r = (1 + below(most)).min(left);
                if r > 0 {
                    calls.push((s, r));
                    left -= r;
                }
            }
            let kept: Vec<usize> = calls.iter().map(|&(_, r)| below(r)).collect();
            let of = |s: usize, _| kept[calls.iter().position(|c| c.0 == s).unwrap()];
            let what = format!("seed {seed} block {c} {calls:?}");
            bench.block(&what, &mut live, c % 3, &calls, of);
        }
    }
}
