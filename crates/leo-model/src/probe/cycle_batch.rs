//! The inputs of a batched DSpark call's next block, for `probe batch-ops`: one snapshot of its streams, from which blocks
//! with fewer verify rows or other draft depths are cut.

use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use leo_mlx::{Array, eval};
use leo_tp::Collective;
use serde::Serialize;

use super::{
    arms::{Block, Pass},
    cycle::fork_cache,
};
use crate::{
    Cache, Model,
    dspark::{Cycle, ProbeBatch, ProbeVerify, draft::Draft},
    route_trace,
    verify_traffic::{DOWN_ROUTES, UP_ROUTES, grouped_items},
};

/// The most rows of a live call.
pub const MAX_BATCH_ROWS: usize = crate::dspark::verify::batch::MAX_BATCH_ROWS;

/// What the call would run next, before the row cap.
#[derive(Clone, Debug)]
pub struct Next {
    /// Verify rows of each stream.
    pub widths: Vec<usize>,
    /// The depth of each block verified, and the next one's.
    pub depths: Vec<usize>,
    pub next_depths: Vec<usize>,
    /// Streams that verify a context copy or have no full rings: these get no prepared draft.
    pub unprepared: usize,
    /// Growing cache slots whose next append would allocate a buffer and copy the whole slot.
    pub grows: usize,
}

fn inputs(cycles: &[&Cycle], model: &Model, caches: &[&Cache]) -> Result<ProbeBatch> {
    ensure!(cycles.len() == caches.len(), "one cache per stream");
    let streams = cycles.iter().zip(caches);
    let streams = streams.map(|(c, cache)| c.probe_inputs(model, cache, cycles.len()));
    Ok(ProbeBatch(streams.collect::<Result<_>>()?))
}

/// Verify rows of each stream, and its next depth.
fn widths(batch: &ProbeBatch) -> (Vec<usize>, Vec<usize>) {
    batch.0.iter().map(|s| (s.rows(), s.draft_rows())).unzip()
}

/// The next call of live streams, without copying the caches.
pub fn next(cycles: &[&Cycle], model: &Model, caches: &[&Cache]) -> Result<Next> {
    let batch = inputs(cycles, model, caches)?;
    let (widths, next_depths) = widths(&batch);
    Ok(Next {
        grows: grows(caches, &widths)?,
        widths,
        depths: batch.0.iter().map(|s| s.depth()).collect(),
        next_depths,
        unprepared: batch.unprepared(model.cfg.window()),
    })
}

/// The growing slots of `caches` whose next append, of `widths` rows, would allocate a buffer.
pub fn grows(caches: &[&Cache], widths: &[usize]) -> Result<usize> {
    let mut grows = 0;
    for (cache, &rows) in caches.iter().zip(widths) {
        for l in cache.layers.iter().filter(|l| l.ratio > 0) {
            let end = (l.offset + i32::try_from(rows)?) / i32::try_from(l.ratio)?;
            let slots = [&l.kv, &l.index_k].into_iter();
            grows += slots.filter(|g| !g.probe_fits(end)).count();
        }
    }
    Ok(grows)
}

/// Copies of live caches that outlive the streams' next steps, evaluated, and their positions. A step leaves lazy arrays:
/// every repetition starts from their values.
pub(super) fn own(caches: &[&Cache]) -> Result<(Vec<Cache>, Vec<u32>)> {
    let own = caches.iter().map(|c| fork_cache(c, true));
    let own = own.collect::<Result<Vec<_>>>()?;
    let slots: Vec<_> = own.iter().flat_map(|c| &c.layers).collect();
    let slots: Vec<_> = slots.into_iter().flat_map(|l| l.slots()).collect();
    eval(&slots.iter().collect::<Vec<_>>())?;
    let positions = own
        .iter()
        .map(|c| Ok(u32::try_from(crate::decode::position(c)?)?))
        .collect::<Result<_>>()?;
    Ok((own, positions))
}

/// The slots of `caches` after a block on copies of `before`, the growing ones from the first row that it may have written:
/// the rows before are as long as the context and shared by every repetition.
pub(super) fn written(caches: &[Cache], before: &[Cache]) -> Result<Vec<Array>> {
    let mut out = Vec::new();
    for (cache, before) in caches.iter().zip(before) {
        for (l, old) in cache.layers.iter().zip(&before.layers) {
            let mut slots = l.slots();
            for (slot, old) in [(2, &old.kv), (3, &old.index_k)] {
                let from = old.probe_kept();
                let s = slots[slot].shape();
                slots[slot] = leo_mlx::ops::slice(&slots[slot], &[0, from, 0], &s, &[1; 3])?;
            }
            out.extend(slots);
        }
    }
    eval(&out.iter().collect::<Vec<_>>())?;
    Ok(out)
}

/// The streams of a call right before it, as the previous call's rollback left them.
pub struct BatchSnapshot {
    batch: ProbeBatch,
    caches: Vec<Cache>,
    /// Every stream's position and the ids it would verify, uncapped.
    pub positions: Vec<u32>,
    pub ids: Vec<Vec<u32>>,
}

/// One block cut from a snapshot.
pub struct BatchBlock<'a> {
    pub(crate) batch: ProbeBatch,
    snapshot: &'a BatchSnapshot,
    pub widths: Vec<usize>,
    pub depths: Vec<usize>,
}

impl BatchSnapshot {
    /// The next call's inputs, without advancing the requests.
    pub fn take(cycles: &[&Cycle], model: &Model, caches: &[&Cache]) -> Result<Self> {
        let batch = inputs(cycles, model, caches)?;
        let (caches, positions) = own(caches)?;
        Ok(Self {
            ids: batch.0.iter().map(|s| s.ids()).collect::<Result<_>>()?,
            batch,
            caches,
            positions,
        })
    }

    /// The rows each stream keeps when production's rule trims the call to `rows` rows.
    pub fn widths_within(&self, rows: usize) -> Vec<usize> {
        self.batch.widths_within(rows)
    }

    /// Each stream's rows without a cap, and its next depth.
    pub fn uncapped(&self) -> (Vec<usize>, Vec<usize>) {
        widths(&self.batch)
    }

    /// The call with `widths` verify rows per stream; `depths` replaces the streams' own next depths.
    pub fn block(&self, widths: &[usize], depths: Option<&[usize]>) -> Result<BatchBlock<'_>> {
        let mut batch = self.batch.trimmed(widths)?;
        if let Some(depths) = depths {
            batch = batch.drafting(depths)?;
        }
        let (widths, depths) = self::widths(&batch);
        Ok(BatchBlock {
            depths,
            widths,
            batch,
            snapshot: self,
        })
    }
}

impl BatchBlock<'_> {
    pub fn rows(&self) -> usize {
        self.widths.iter().sum()
    }

    pub fn draft_rows(&self) -> usize {
        self.depths.iter().sum()
    }

    pub(crate) fn fork(&self) -> Result<Vec<Cache>> {
        let caches = self.snapshot.caches.iter();
        caches.map(|c| fork_cache(c, false)).collect()
    }

    /// The slots of `caches` after the block ([`written`]).
    pub(crate) fn written(&self, caches: &[Cache]) -> Result<Vec<Array>> {
        written(caches, &self.snapshot.caches)
    }
}

/// The routed experts of one layer, or of one draft stage.
#[derive(Clone, Debug, Serialize)]
pub struct Routes {
    pub layer: usize,
    pub rows: usize,
    pub distinct: usize,
    /// Experts by the number of rows routed to them.
    pub experts_by_rows: BTreeMap<u32, usize>,
    /// Weight passes of the grouped MoE's up and down: an expert's rows go two and four to a work item.
    pub up_items: u64,
    pub down_items: u64,
    /// Row by row.
    pub ids: Vec<i32>,
}

/// The routes of a pass of the block, from a run of its own.
pub fn routes<'a>(
    model: &Model,
    draft: &Draft,
    block: impl Into<Block<'a>>,
    comm: &dyn Collective,
    pass: Pass,
) -> Result<Vec<Routes>> {
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            route_trace::set_route_trace(false);
        }
    }
    route_trace::take_routes();
    route_trace::set_route_trace(true);
    let _off = Off;
    let block = block.into();
    let mut caches = block.fork()?;
    let out: Vec<Array> = if let Block::Step(b) = block {
        b.step(model, &mut caches, comm)?
    } else {
        let verify = block.verify(model, &mut caches, comm)?;
        let outputs = verify.iter().flat_map(ProbeVerify::outputs);
        if pass == Pass::Draft {
            eval(&outputs.collect::<Vec<_>>())?;
            route_trace::take_routes();
            block.draft(draft, &verify, comm)?
        } else {
            outputs.cloned().collect()
        }
    };
    let records = route_trace::take_routes();
    eval(
        &out.iter()
            .chain(records.iter().map(|r| &r.idx))
            .collect::<Vec<_>>(),
    )?;
    comm.check()?;
    let routes = records.iter().map(|r| {
        let ids = r.idx.to_vec::<i32>()?;
        let mut rows = BTreeMap::<i32, u32>::new();
        for &id in &ids {
            *rows.entry(id).or_default() += 1;
        }
        let counts: Vec<_> = rows.into_values().collect();
        let mut experts_by_rows = BTreeMap::new();
        for &n in &counts {
            *experts_by_rows.entry(n).or_default() += 1;
        }
        Ok(Routes {
            layer: r.layer,
            rows: r.rows,
            distinct: counts.len(),
            experts_by_rows,
            up_items: grouped_items(&counts, UP_ROUTES),
            down_items: grouped_items(&counts, DOWN_ROUTES),
            ids,
        })
    });
    routes.collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use leo_mlx::{Dtype, ops};
    use leo_tp::Identity;
    use rand_core::SeedableRng;

    use super::*;
    use crate::dspark::{
        CycleStream, Limits, Sampling,
        draft::Draft,
        tests::{draft, prompt_taps, refs_sequence, u32s},
        verify::tests::model,
    };
    use crate::kernels::dspark_verify::native::tests::On;
    use crate::probe::arms::{Arm, Arms, Pass};
    use crate::probe::moe_subsets;

    const LIMITS: Limits<'static> = Limits {
        max_emit: 64,
        stop: &|_| false,
    };

    /// Eight sampled requests on one prompt, two calls after they joined, and the next call's widths K forced to five:
    /// 48 rows without a cap. The calls before it verify one draft per stream, so that they compile few kernels.
    fn live(test: impl FnOnce(&Model, &Draft, &Identity, Vec<Cycle>, Vec<Cache>)) {
        let _gpu = leo_mlx::test::gpu_lock();
        let m = model();
        let d = draft(&m);
        let comm = Identity::new(0, 1);
        let (cache, doc) = refs_sequence("s3", &m.cfg);
        let (prompt, taps) = (u32s(&doc["prompt_ids"]), prompt_taps("s3"));
        let mut caches = vec![cache; 8];
        let mut cycles: Vec<_> = (0..8)
            .map(|i| {
                let sampling = Sampling::Sampled {
                    temperature: 1.0,
                    top_p: 0.95,
                    rng: rand_chacha::ChaCha20Rng::seed_from_u64(i),
                };
                let mut c =
                    Cycle::join(&m, &d, &caches[0], &prompt, &taps, 5, &[], sampling).unwrap();
                c.force(None);
                c
            })
            .collect();
        for _ in 0..3 {
            for c in &mut cycles {
                c.force(Some(1));
            }
            step(&m, &d, &comm, &mut cycles, &mut caches);
        }
        for c in &mut cycles {
            c.force(Some(5));
        }
        test(&m, &d, &comm, cycles, caches);
    }

    fn step(
        m: &Model,
        d: &Draft,
        comm: &Identity,
        cycles: &mut [Cycle],
        caches: &mut [Cache],
    ) -> Vec<crate::dspark::Emitted> {
        let mut streams: Vec<_> = cycles
            .iter_mut()
            .zip(caches)
            .map(|(cycle, cache)| CycleStream {
                cycle,
                cache,
                lim: &LIMITS,
            })
            .collect();
        let out = Cycle::step_batch(&mut streams, m, d, comm).unwrap();
        out.into_iter().map(Result::unwrap).collect()
    }

    fn snapshot(m: &Model, cycles: &[Cycle], caches: &[Cache]) -> BatchSnapshot {
        let (cycles, caches): (Vec<_>, Vec<_>) = cycles.iter().zip(caches).unzip();
        BatchSnapshot::take(&cycles, m, &caches).unwrap()
    }

    fn check(arms: &mut Arms<'_>, arm: Arm) {
        let got = arms.run(&arm).unwrap();
        assert!(
            got.digest_ok && arms.unsupported_reason(&arm).is_none(),
            "{arm:?}: {:?}",
            arms.unsupported_reason(&arm)
        );
    }

    /// The recorded block at `rows` rows. Each test compiles few kernels: the check's limit also holds with a cold shader
    /// cache.
    fn verify_at(rows: usize, test: impl FnOnce(&mut Arms<'_>)) {
        live(|m, d, comm, cycles, caches| {
            let snap = snapshot(m, &cycles, &caches);
            assert_eq!(snap.uncapped().0, [6; 8]);
            let block = snap.block(&snap.widths_within(rows), None).unwrap();
            assert_eq!(block.rows(), rows);
            test(&mut Arms::record(m, d, &block, comm, Pass::Verify).unwrap());
        });
    }

    /// The first call of `kernel`, which this width must run, replaced and alone.
    fn check_calls(arms: &mut Arms<'_>, kernel: &str) {
        let call = arms.census().iter().find(|r| r.kernel == kernel);
        let key = call.unwrap().key.clone();
        let keys = vec![key.clone()];
        check(arms, Arm::Loo { keys });
        check(arms, Arm::Iso { key, form: None });
    }

    #[test]
    fn verify_arms_at_8_rows() {
        verify_at(8, |arms| {
            let census = arms.census();
            let edge = census.iter().find(|r| r.merge_from.is_some()).unwrap();
            let first = &census[edge.merge_from.unwrap()];
            let merge = Arm::Merge {
                keys: vec![first.key.clone(), edge.key.clone()],
                separate: false,
            };
            for arm in [Arm::Full, Arm::AllStub, Arm::Natives, merge] {
                check(arms, arm);
            }
            check_calls(arms, "leo_tile_pair");
        });
    }

    #[test]
    fn verify_calls_at_17_rows() {
        verify_at(17, |arms| check_calls(arms, "mlx_quantized_matmul"));
    }

    /// The projections and the head on the tensor unit, as every launch that qualifies runs them from 9 rows on.
    #[test]
    fn verify_tensor_unit_at_17_rows() {
        live(|m, d, comm, cycles, caches| {
            let _native = On::new(m);
            let snap = snapshot(m, &cycles, &caches);
            let block = snap.block(&snap.widths_within(17), None).unwrap();
            let arms = &mut Arms::record(m, d, &block, comm, Pass::Verify).unwrap();
            let ops = |kernel| {
                let calls = arms.census().iter().filter(|r| r.kernel == kernel);
                calls.map(|r| r.op.as_str()).collect::<BTreeSet<_>>()
            };
            assert_eq!(
                ops("leo_native_sums"),
                ["engram", "index query", "wo_b", "wq_a+wkv"].into()
            );
            assert_eq!(ops("leo_native_wqb_rope"), ["wq_b"].into());
            assert_eq!(ops("leo_native_woa"), ["wo_a"].into());
            assert_eq!(
                ops("leo_native_mix"),
                ["attn mix verify_mix_final_parts"].into()
            );
            assert_eq!(ops("leo_native_mid"), ["attn mid attn_mid_b"].into());
            assert_eq!(ops("leo_native_merge"), ["attention merge"].into());
            // the shared expert's alone: every window is full
            assert_eq!(ops("leo_native_pack"), ["moe native_pack"].into());
            assert_eq!(ops("leo_native_shared_up"), ["shared up"].into());
            assert_eq!(ops("leo_native_shared_down"), ["shared down"].into());
            assert_eq!(ops("leo_native_engram_rows").len(), 1);
            assert_eq!(ops("leo_native_head_pack"), ["head pack"].into());
            assert_eq!(ops("leo_native_head"), ["head"].into());
            assert!(ops("leo_head_rows").is_empty());
            assert!(ops("leo_tile_pair").is_empty());
            let sums = |op| {
                let mut calls = arms.census().iter();
                let call = calls.find(|r| r.kernel == "leo_native_sums" && r.op == op);
                call.unwrap().key.clone()
            };
            let (engram, query) = (sums("engram"), sums("index query"));
            for key in [
                "leo_native_mix#0",
                "leo_native_sums#0",
                "leo_native_mid#0",
                "leo_native_merge#0",
                "leo_native_woa#0",
                "leo_native_sums#1",
                "leo_native_engram_rows#0",
                "leo_native_pack#0",
                "leo_native_shared_up#0",
                "leo_native_shared_down#0",
                "leo_native_head_pack#0",
                "leo_native_head#0",
                &engram,
                &query,
            ] {
                let keys = vec![key.into()];
                check(arms, Arm::Loo { keys });
                let key = key.into();
                check(arms, Arm::Iso { key, form: None });
            }
        });
    }

    #[test]
    fn verify_natives_at_17_rows() {
        verify_at(17, |arms| check(arms, Arm::Natives));
    }

    #[test]
    fn verify_stubs_at_32_rows() {
        verify_at(32, |arms| check(arms, Arm::AllStub));
    }

    /// Every copy of a whole stubbed block with an empty dispatch before it, or beside it: as many of them as copies, nothing
    /// else more or less, and the same bytes. Those before the copies make most of them wait, those beside them hardly any.
    #[test]
    fn a_second_dispatch_for_every_copy_at_20_rows() {
        use leo_mlx_sys::tp;
        live(|m, d, comm, cycles, caches| {
            let _native = On::new(m);
            let snap = snapshot(m, &cycles, &caches);
            let block = snap.block(&snap.widths_within(20), None).unwrap();
            let arms = &mut Arms::record(m, d, &block, comm, Pass::Verify).unwrap();
            let mut keys = BTreeSet::new();
            for x in arms.census() {
                keys.extend((x.kernel != "native").then(|| x.op.clone()));
                keys.extend(x.groups.iter().filter(|g| !g.views).map(|g| g.op.clone()));
            }
            let keys: Vec<_> = keys.into_iter().collect();
            let twice = |beside| Arm::Twice {
                keys: keys.clone(),
                beside,
            };
            let forms = [Arm::Loo { keys: keys.clone() }, twice(false), twice(true)];
            for arm in &forms {
                check(arms, arm.clone());
            }
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("timeline.jsonl");
            tp::timeline_start(path.to_str().unwrap(), 200_000).unwrap();
            let starts = forms.each_ref().map(|arm| {
                let start = tp::timeline_now_ns();
                arms.run(arm).unwrap();
                start
            });
            let end = tp::timeline_now_ns();
            tp::timeline_flush();
            ops::timeline_set_recording(false);
            let rows = std::fs::read_to_string(path).unwrap();
            let rows = rows.lines().map(|l| serde_json::from_str(l).unwrap());
            let rows: Vec<serde_json::Value> = rows.collect();
            let named = rows.iter().filter(|r| r["name"] == "gpu_op_name");
            let names: BTreeMap<_, _> = named
                .map(|r| (r["id"].as_u64(), r["op"].as_str().unwrap()))
                .collect();
            // Per form its copies, empty dispatches, other dispatches and barriers.
            let mut seen = [[0; 4]; 3];
            for row in &rows {
                let ns = row["start_ns"].as_u64().unwrap();
                if row["name"] != "gpu_dispatch" || !(starts[0]..end).contains(&ns) {
                    continue;
                }
                let name = names[&row["kernel"].as_u64()];
                let kinds = ["probe_copy", "probe_empty"];
                let kind = kinds.iter().position(|k| name.contains(k)).unwrap_or(2);
                let counts = &mut seen[starts.partition_point(|&s| s <= ns) - 1];
                counts[kind] += 1;
                counts[3] += row["aux"].as_u64().unwrap(); // after a barrier
            }
            let [[copies, 0, others, barriers], before, beside] = seen else {
                panic!("{seen:?}");
            };
            assert!(copies > 900, "{seen:?}");
            assert_eq!(before[..3], [copies, copies, others], "{seen:?}");
            assert_eq!(beside[..3], [copies, copies, others], "{seen:?}");
            assert!(before[3] > barriers + copies / 2, "{seen:?}");
            assert!(beside[3] < barriers + copies / 10, "{seen:?}");
        });
    }

    /// Production's grouped `up`, and the grouped MoE alone on subsets of the block's rows, in two layers.
    #[test]
    fn verify_experts_at_32_rows() {
        verify_at(32, |arms| {
            check_calls(arms, "leo_moe_grouped_up");
            let trims = BTreeMap::from([(16, (0..16).collect())]);
            let two = arms.census().iter().filter(|d| d.layer < 2);
            let census: Vec<_> = two.cloned().collect();
            for c in moe_subsets::cases(&census, |i| arms.captured(i), &trims).unwrap() {
                let mut last = None;
                for s in &c.chain {
                    s.validate().unwrap();
                    last = Some(s.call(last.as_ref()).unwrap());
                }
                eval(&[&last.unwrap()]).unwrap();
            }
        });
    }

    /// A trimmed block reads what production's call reads with the same widths.
    #[test]
    fn trimmed_block_is_step_batch() {
        live(|m, d, comm, cycles, caches| {
            let snap = snapshot(m, &cycles, &caches);
            // Production verifies a draft of every stream that has one: two rows each at least.
            for rows in [16, 20] {
                let widths = snap.widths_within(rows);
                let block = snap.block(&widths, None).unwrap();
                let own = &mut block.fork().unwrap();
                let got = block.batch.verify(m, own, comm).unwrap();
                let mut live = cycles.clone();
                for (c, w) in live.iter_mut().zip(&widths) {
                    c.force(Some(w - 1));
                }
                let want = step(m, d, comm, &mut live, &mut caches.clone());
                for (i, (got, want)) in got.iter().zip(want).enumerate() {
                    let [packet, lps] = got.packet();
                    let (packet, lps) = (
                        packet.to_vec::<i32>().unwrap(),
                        lps.to_vec::<f32>().unwrap(),
                    );
                    let n = packet[0] as usize + 1;
                    let tokens: Vec<_> = packet[1..=n].iter().map(|&t| t as u32).collect();
                    assert_eq!(tokens, want.tokens, "{rows} rows, stream {i}");
                    assert_eq!(lps[..n], want.logprobs, "{rows} rows, stream {i}");
                    assert_eq!(live[i].records().last().unwrap().rows, widths[i]);
                }
            }
        });
    }

    /// A draft pass of sixteen rows after a verify of as many.
    fn draft_block(test: impl FnOnce(&Model, &Draft, &Identity, &BatchBlock<'_>)) {
        live(|m, d, comm, cycles, caches| {
            let snap = snapshot(m, &cycles, &caches);
            let widths = snap.widths_within(16);
            let depths = [5, 5, 1, 1, 1, 1, 1, 1];
            let block = snap.block(&widths, Some(&depths)).unwrap();
            assert_eq!(block.draft_rows(), 16);
            test(m, d, comm, &block);
        });
    }

    fn check_draft(arm: Arm) {
        draft_block(|m, d, comm, block| {
            check(
                &mut Arms::record(m, d, block, comm, Pass::Draft).unwrap(),
                arm,
            );
        });
    }

    #[test]
    fn draft_stubs_keep_bits() {
        check_draft(Arm::AllStub);
    }

    #[test]
    fn draft_natives_keep_bits() {
        check_draft(Arm::Natives);
    }

    #[test]
    fn a_draft_call_keeps_bits() {
        let keys = vec!["mlx_sdpa#0".into()];
        check_draft(Arm::Loo { keys });
    }

    /// Every part of the draft has its stage, and the draft stages share their keys.
    #[test]
    fn draft_calls_have_stages() {
        draft_block(|m, d, comm, block| {
            let arms = Arms::record(m, d, block, comm, Pass::Draft).unwrap();
            let census = arms.census().iter();
            let up = census.clone().filter(|r| r.key == "leo_moe_grouped_up#0");
            let up: Vec<_> = up.map(|r| (r.stage.as_str(), r.part)).collect();
            assert_eq!(up, [("stage", 0), ("stage", 1), ("stage", 2)]);
            let stages: std::collections::BTreeSet<_> = census.map(|r| r.stage.as_str()).collect();
            let want = ["committed", "draw", "head", "outputs", "stage"];
            assert!(stages.iter().eq(&want), "{stages:?}");
        });
    }

    #[test]
    fn draft_routes_are_counted() {
        draft_block(|m, d, comm, block| {
            for r in routes(m, d, block, comm, Pass::Draft).unwrap() {
                let topk = r.ids.len() / r.rows;
                assert_eq!(r.rows, 16);
                let routed: usize = r.experts_by_rows.iter().map(|(&n, e)| n as usize * e).sum();
                assert_eq!(routed, 16 * topk);
                assert!(r.down_items <= r.up_items && r.up_items as usize <= routed);
            }
        });
    }

    #[test]
    fn a_full_buffer_grows() {
        let _gpu = leo_mlx::test::gpu_lock();
        let row = |n: i32| ops::zeros(&[1, n, 8], Dtype::U8).unwrap();
        let mut slot = crate::cache::Grown::new(row(100));
        assert!(slot.probe_fits(100) && !slot.probe_fits(101));
        slot.append(&row(1), 100).unwrap();
        assert!(!slot.probe_fits(102), "no other buffer yet");
        slot.append(&row(1), 101).unwrap();
        assert!(slot.probe_fits(103) && slot.probe_kept() == 101);
    }
}
