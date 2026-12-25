//! `probe draft`'s streams and passes: B independent streams, each with its own primed draft rings and the taps of a
//! real verify block, and the draft passes over them. A stream prefills its prompt (the rings take the prompt taps),
//! then one verify block of [`BLOCK_ROWS`] real-text rows on its cache gives the taps the draft consumes; the
//! accepted count and the anchor are fixed per stream. The routing the draft sees is therefore real text's. Nothing
//! here is called by serving.

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail, ensure};
use leo_mlx::{Array, Dtype, eval, ops};
use leo_tp::Collective;

use super::verify::{Head, Kernels, SAMPLED_TEMPERATURE, SAMPLED_TOP_P, block};
pub use super::verify_batch::HeadKernel;
use crate::dspark::draft::{Draft, DraftBlock, DraftPick, DraftReq, PrepareReq, Rings};
use crate::{Cache, Model, RouteRec};

/// Rows of the verify block that gives a stream its taps.
pub const BLOCK_ROWS: usize = 6;

/// The accepted counts (0..BLOCK_ROWS - 1) streams cycle through.
const ACCEPTED: [usize; BLOCK_ROWS] = [2, 5, 0, 3, 1, 4];

/// Which entry the draft is run through: the block prepared from the verify's taps before the host read
/// ([`Draft::prepare_with`]), or drafted after the read ([`Draft::draft_with`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    Prepared,
    AfterRead,
}

/// How the sampling loop picks each draft.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    Greedy,
    Sampled,
}

/// How the streams' draft passes are issued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// One draft pass per stream, in turn, as a serving cycle queues them.
    Serial,
    /// One batched pass for all streams ([`Draft::prepare_batch`] / [`Draft::draft_batch`]): serial's bits with one
    /// stream, serial up to rounding with several ([`gap`]).
    Batched,
}

/// One stream's draft inputs.
pub struct Stream {
    rings: Rings,
    /// bf16 [1, BLOCK_ROWS, 3 · dim]: the verify block's taps.
    taps: Array,
    /// The verify's accepted count: i32 [1] (prepared path) and the committed rows m + 1 (after-read path).
    accepted: Array,
    committed: usize,
    /// u32 [1].
    anchor: Array,
    /// Draft depth K.
    pub depth: usize,
    uniforms: Vec<f32>,
}

/// What distinguishes a stream: its index (the accepted count follows it), the verify block's `BLOCK_ROWS` tokens,
/// the anchor token and the draft depth.
pub struct Spec<'a> {
    pub index: usize,
    pub block_ids: &'a [u32],
    pub anchor: u32,
    pub depth: usize,
}

impl Stream {
    /// `spec`'s stream on `prompt` prefilled with taps on a fresh cache (the rings take them); see `Stream::on`.
    pub fn open(
        model: &Model,
        draft: &Draft,
        comm: &dyn Collective,
        prompt: &[u32],
        spec: &Spec,
    ) -> Result<Stream> {
        let mut cache = model.new_cache();
        let prompt_taps = model.prefill_taps(prompt, &mut cache, comm)?;
        let mut rings = draft.rings();
        for (start, taps) in &prompt_taps {
            draft.prime(&mut rings, taps, *start)?;
        }
        Stream::on(model, draft, comm, &mut cache, rings, spec)
    }

    /// `spec`'s stream on a prefilled `cache` and its primed `rings`: the verify block of the spec's tokens runs on
    /// the cache (which advances) for the taps. Evaluated.
    fn on(
        model: &Model,
        draft: &Draft,
        comm: &dyn Collective,
        cache: &mut Cache,
        rings: Rings,
        spec: &Spec,
    ) -> Result<Stream> {
        let Spec {
            index,
            block_ids,
            anchor,
            depth,
        } = *spec;
        ensure!(
            block_ids.len() == BLOCK_ROWS,
            "{} block ids, want {BLOCK_ROWS}",
            block_ids.len()
        );
        let out = block(model, cache, comm, block_ids, Kernels::Rows, Head::Greedy)?;
        let taps = out.last().context("the verify block has no taps")?;
        let taps = match taps.shape().len() {
            2 => ops::expand_dims(taps, &[0])?,
            _ => taps.clone(),
        };
        ensure!(
            taps.shape()[..2] == [1, BLOCK_ROWS as i32],
            "verify taps {:?}",
            taps.shape()
        );
        let m = ACCEPTED[index % ACCEPTED.len()];
        let accepted = Array::from_slice(&[m as i32], &[1]);
        let anchor = Array::from_slice(&[anchor], &[1]);
        let mut refs: Vec<&Array> = vec![&taps, &accepted, &anchor];
        refs.extend(rings.keys().iter().flatten());
        eval(&refs)?;
        // Host uniforms of the sampled picks: fixed, distinct per stream.
        let uniforms = (0..draft.dc.dspark_block_size)
            .map(|j| ((j as f32 + 1.0) * 0.2371 + index as f32 * 0.0713 + 0.13).fract())
            .collect();
        Ok(Stream {
            rings,
            taps,
            accepted,
            committed: m + 1,
            anchor,
            depth,
            uniforms,
        })
    }

    fn pick(&self, pick: Pick) -> DraftPick<'_> {
        match pick {
            Pick::Greedy => DraftPick::Greedy,
            Pick::Sampled => DraftPick::Sampled {
                temperature: SAMPLED_TEMPERATURE,
                top_p: SAMPLED_TOP_P,
                uniforms: &self.uniforms,
            },
        }
    }

    /// This stream's draft pass; lazy. The prepared path errs when the rings cannot take a block (not full: the
    /// prompt is too short).
    fn serial(
        &self,
        draft: &Draft,
        path: Path,
        pick: Pick,
        comm: &dyn Collective,
    ) -> Result<DraftBlock> {
        match path {
            Path::Prepared => draft
                .prepare_with(
                    &self.rings,
                    &self.taps,
                    &self.accepted,
                    &self.anchor,
                    self.depth,
                    &[],
                    self.pick(pick),
                    comm,
                )?
                .context(
                    "the draft rings cannot take a block (prompt shorter than the ring window?)",
                ),
            Path::AfterRead => {
                let taps = self.committed_taps()?;
                let mut rings = self.rings.clone();
                draft.draft_with(
                    &mut rings,
                    &taps,
                    &self.anchor,
                    self.depth,
                    &[],
                    self.pick(pick),
                    comm,
                )
            }
        }
    }

    /// The after-read path's taps: the verify block's first m + 1 rows.
    fn committed_taps(&self) -> Result<Array> {
        let s = self.taps.shape();
        ops::slice(
            &self.taps,
            &[0, 0, 0],
            &[1, self.committed as i32, s[2]],
            &[1, 1, 1],
        )
    }
}

/// The draft pass of `streams` in `mode`: entry i is stream i's block; lazy.
pub fn draft(
    mode: Mode,
    draft: &Draft,
    streams: &[Stream],
    path: Path,
    pick: Pick,
    comm: &dyn Collective,
) -> Result<Vec<DraftBlock>> {
    match mode {
        Mode::Serial => streams
            .iter()
            .map(|s| s.serial(draft, path, pick, comm))
            .collect(),
        Mode::Batched => match path {
            Path::Prepared => {
                let reqs: Vec<PrepareReq<'_>> = streams
                    .iter()
                    .map(|s| PrepareReq {
                        rings: &s.rings,
                        taps: &s.taps,
                        accepted: &s.accepted,
                        anchor: &s.anchor,
                        depth: s.depth,
                        biases: &[],
                        pick: s.pick(pick),
                        keys: None,
                    })
                    .collect();
                draft
                    .prepare_batch(&reqs, comm)?
                    .into_iter()
                    .map(|b| {
                        b.context(
                            "the draft rings cannot take a block (prompt shorter than the ring window?)",
                        )
                    })
                    .collect()
            }
            Path::AfterRead => {
                let taps = streams
                    .iter()
                    .map(Stream::committed_taps)
                    .collect::<Result<Vec<_>>>()?;
                let mut rings: Vec<Rings> = streams.iter().map(|s| s.rings.clone()).collect();
                let mut reqs: Vec<DraftReq<'_>> = streams
                    .iter()
                    .zip(&mut rings)
                    .zip(&taps)
                    .map(|((s, rings), taps)| DraftReq {
                        rings,
                        taps,
                        anchor: &s.anchor,
                        depth: s.depth,
                        biases: &[],
                        pick: s.pick(pick),
                    })
                    .collect();
                draft.draft_batch(&mut reqs, comm)
            }
        },
    }
}

/// Every array the blocks' consumers read (`DraftBlock::arrays`) plus the draft logits, to evaluate and digest.
pub fn outputs(blocks: &[DraftBlock]) -> Vec<Array> {
    blocks
        .iter()
        .flat_map(|b| {
            b.arrays()
                .into_iter()
                .chain([&b.logits])
                .cloned()
                .collect::<Vec<_>>()
        })
        .collect()
}

/// How one mode's blocks differ from another's (evaluated): the largest and the mean relative L2 of a stream's draft
/// logits, and how many drafts are equal. Batched passes of two or more streams round some sums differently from
/// serial ones (`dspark::draft::batch`); a single stream's are bit-equal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gap {
    pub logits_rel_l2_max: f64,
    pub logits_rel_l2_mean: f64,
    pub drafts_equal: usize,
    pub drafts: usize,
}

/// The gap of `got` against `want` (the same streams), stream by stream.
pub fn gap(got: &[DraftBlock], want: &[DraftBlock]) -> Result<Gap> {
    ensure!(
        got.len() == want.len(),
        "{} blocks against {}",
        got.len(),
        want.len()
    );
    let floats = |a: &Array| -> Result<Vec<f32>> { ops::astype(a, Dtype::F32)?.to_vec::<f32>() };
    let mut g = Gap {
        logits_rel_l2_max: 0.0,
        logits_rel_l2_mean: 0.0,
        drafts_equal: 0,
        drafts: 0,
    };
    for (a, b) in got.iter().zip(want) {
        let (x, y) = (floats(&a.logits)?, floats(&b.logits)?);
        ensure!(
            x.len() == y.len(),
            "logits of {} and {} values",
            x.len(),
            y.len()
        );
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (&p, &q) in x.iter().zip(&y) {
            num += (f64::from(p) - f64::from(q)).powi(2);
            den += f64::from(q).powi(2);
        }
        let r = (num / den.max(f64::MIN_POSITIVE)).sqrt();
        g.logits_rel_l2_max = g.logits_rel_l2_max.max(r);
        g.logits_rel_l2_mean += r / got.len().max(1) as f64;
        let (s, t) = (a.drafts.to_vec::<u32>()?, b.drafts.to_vec::<u32>()?);
        g.drafts_equal += s.iter().zip(&t).filter(|(p, q)| p == q).count();
        g.drafts += t.len();
    }
    Ok(g)
}

/// Routed experts of one layer or stage over a set of passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Experts {
    pub layer: usize,
    /// Routes (rows × top-k) summed over the records.
    pub routes: usize,
    /// Distinct experts among them.
    pub distinct: usize,
}

/// The records' routes grouped by layer (the draft's stage), in layer order: how many routes and how many distinct
/// experts each had in all. Empty when nothing was recorded.
pub fn distinct_experts(recs: &[RouteRec]) -> Result<Vec<Experts>> {
    let mut by: BTreeMap<usize, (usize, Vec<i32>)> = BTreeMap::new();
    for r in recs {
        eval(&[&r.idx])?;
        ensure!(
            r.idx.dtype() == Dtype::I32,
            "route indices {:?}",
            r.idx.dtype()
        );
        let ids = r.idx.to_vec::<i32>()?;
        let e = by.entry(r.layer).or_default();
        e.0 += ids.len();
        e.1.extend(ids);
    }
    Ok(by
        .into_iter()
        .map(|(layer, (routes, mut ids))| {
            ids.sort_unstable();
            ids.dedup();
            Experts {
                layer,
                routes,
                distinct: ids.len(),
            }
        })
        .collect())
}

/// Pins the batched pass's head for what `draft` runs next.
pub fn pin_head(draft: &Draft, head: HeadKernel) {
    if let Some(h) = &draft.native_head {
        h.off.set(head == HeadKernel::Rows);
    }
}

/// Whether the head of a batched pass of streams of `depths` rows runs on the tensor unit, as it is pinned.
pub fn head_on_tensor_unit(draft: &Draft, depths: &[usize]) -> bool {
    let rows = depths.iter().sum();
    (draft.head_on_tensor_unit(rows, depths.len() >= 2)).is_some()
}

/// Checks the depths against the draft's block size.
pub fn check_depths(draft: &Draft, depths: &[usize]) -> Result<()> {
    let max = draft.dc.dspark_block_size;
    if let Some(d) = depths.iter().find(|d| !(1..=max).contains(d)) {
        bail!("draft depth {d}: want 1..={max}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dspark::verify::tests::{Case, model};
    use crate::probe::Rng;
    use leo_tp::Identity;

    fn rec(layer: usize, ids: &[i32]) -> RouteRec {
        RouteRec {
            layer,
            rows: ids.len() / 2,
            idx: Array::from_slice(ids, &[ids.len() as i32]),
        }
    }

    #[test]
    fn distinct_experts_groups_by_layer() {
        let _g = leo_mlx::test::gpu_lock();
        let got =
            distinct_experts(&[rec(1, &[3, 4, 3, 9]), rec(0, &[7, 7]), rec(1, &[4, 5])]).unwrap();
        let e = |layer, routes, distinct| Experts {
            layer,
            routes,
            distinct,
        };
        assert_eq!(got, [e(0, 2, 1), e(1, 6, 4)]);
        assert!(distinct_experts(&[]).unwrap().is_empty());
    }

    /// Streams of `depths` on the bundle's prefilled cache, their rings primed with random taps (the prompt's real taps
    /// need a prefill on this shard's own shapes, which the one-Mac configuration does not have).
    fn streams(m: &Model, d: &Draft, depths: &[usize]) -> Vec<Stream> {
        let tok = |i: usize| (100 + 37 * i as u32) % m.cfg.vocab() as u32;
        let cache = Case::open("125-random").prefill(&m.cfg);
        let stream = |(i, &depth): (usize, &usize)| {
            let mut rings = d.rings();
            let taps = Rng::new(7 + i as u64)
                .bf16_array(&[1, 130, 3 * m.cfg.dim() as i32], 1.0)
                .unwrap();
            d.prime(&mut rings, &taps, 0).unwrap();
            let ids: Vec<u32> = (0..BLOCK_ROWS).map(|j| tok(1000 + 7 * i + j)).collect();
            let spec = Spec {
                index: i,
                block_ids: &ids,
                anchor: tok(5000 + i),
                depth,
            };
            Stream::on(m, d, &Identity::new(0, 1), &mut cache.clone(), rings, &spec).unwrap()
        };
        depths.iter().enumerate().map(stream).collect()
    }

    /// `--ragged-head` on eight streams, in a launch that qualified: `rows` gives the blocks of a launch that did not, the
    /// rule logits with other bits that agree with them to rounding, from 9 rows on.
    #[test]
    fn head_pin_compares_the_two_heads() {
        use crate::kernels::dspark_verify::native_head::tests::{CALLS, OnDraft};
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let comm = Identity::new(0, 1);
        let d = OnDraft::new(crate::dspark::tests::draft(&m), true);
        let mut streams = streams(&m, &d, &[1; 8]);
        for (depths, native) in [
            ([5, 1, 4, 2, 3, 1, 3, 1], true),
            ([5; 8], true),
            ([1; 8], false),
        ] {
            for (s, depth) in streams.iter_mut().zip(depths) {
                s.depth = depth;
            }
            let run = |head| {
                pin_head(&d, head);
                CALLS.set(0);
                let (path, pick) = (Path::Prepared, Pick::Sampled);
                let blocks = draft(Mode::Batched, &d, &streams, path, pick, &comm).unwrap();
                eval(&outputs(&blocks).iter().collect::<Vec<_>>()).unwrap();
                let on = head_on_tensor_unit(&d, &depths);
                assert_eq!(CALLS.get(), if on { 2 } else { 0 }, "{depths:?}");
                (blocks, on)
            };
            let (pinned, on) = run(HeadKernel::Rows);
            assert!(!on);
            let (rule, on) = run(HeadKernel::Rule);
            assert_eq!(on, native, "{depths:?}");
            let g = gap(&rule, &pinned).unwrap();
            assert_eq!(g.logits_rel_l2_max > 0.0, native, "{depths:?}: {g:?}");
            assert!(g.logits_rel_l2_max < 1e-6, "{depths:?}: {g:?}");
        }
    }

    /// Streams of different depths on the reduced model and the test draft run both paths and both picks: one block
    /// per stream with its depth's drafts (tokens of the vocabulary) and finite logits, the same streams give the
    /// same outputs twice, and the batched mode gives the serial mode's outputs up to rounding ([`gap`]: finite, every
    /// draft count, and zero against itself).
    #[test]
    fn serial_pass_runs_every_path_and_pick() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let comm = Identity::new(0, 1);
        let d = crate::dspark::tests::draft(&m);
        let depths = [3, d.dc.dspark_block_size.min(5), 1];
        check_depths(&d, &depths).unwrap();
        let vocab = m.cfg.vocab() as u32;
        let streams = streams(&m, &d, &depths);
        for path in [Path::Prepared, Path::AfterRead] {
            for pick in [Pick::Greedy, Pick::Sampled] {
                let run = |mode: Mode| {
                    let blocks = draft(mode, &d, &streams, path, pick, &comm).unwrap();
                    let outs = outputs(&blocks);
                    eval(&outs.iter().collect::<Vec<_>>()).unwrap();
                    (blocks, outs)
                };
                let (blocks, outs) = run(Mode::Serial);
                let none = gap(&blocks, &blocks).unwrap();
                assert_eq!(
                    (none.logits_rel_l2_max, none.drafts_equal, none.drafts),
                    (0.0, depths.iter().sum(), depths.iter().sum())
                );
                assert_eq!(blocks.len(), depths.len());
                for (b, &depth) in blocks.iter().zip(&depths) {
                    let toks = b.drafts.to_vec::<u32>().unwrap();
                    assert_eq!(toks.len(), depth, "{path:?} {pick:?}");
                    assert!(toks.iter().all(|&t| t < vocab), "{path:?} {pick:?}");
                    assert!(
                        ops::astype(&b.logits, Dtype::F32)
                            .unwrap()
                            .to_vec::<f32>()
                            .unwrap()
                            .iter()
                            .all(|x| x.is_finite()),
                        "{path:?} {pick:?}"
                    );
                }
                let (batched, _) = run(Mode::Batched);
                let g = gap(&batched, &blocks).unwrap();
                assert!(
                    g.logits_rel_l2_max.is_finite() && g.logits_rel_l2_max <= 1.0,
                    "{path:?} {pick:?}: batched against serial {g:?}"
                );
                assert_eq!(g.drafts, depths.iter().sum::<usize>(), "{path:?} {pick:?}");
                {
                    let mode = Mode::Serial;
                    let (_, again) = run(mode);
                    assert_eq!(again.len(), outs.len(), "{path:?} {pick:?} {mode:?}");
                    for (a, b) in outs.iter().zip(&again) {
                        assert_eq!(
                            ops::astype(a, Dtype::F32)
                                .unwrap()
                                .to_vec::<f32>()
                                .unwrap()
                                .iter()
                                .map(|x| x.to_bits())
                                .collect::<Vec<_>>(),
                            ops::astype(b, Dtype::F32)
                                .unwrap()
                                .to_vec::<f32>()
                                .unwrap()
                                .iter()
                                .map(|x| x.to_bits())
                                .collect::<Vec<_>>(),
                            "{path:?} {pick:?}: {mode:?} differs from the first serial pass"
                        );
                    }
                }
            }
        }
        assert!(check_depths(&d, &[0]).is_err());
    }
}
