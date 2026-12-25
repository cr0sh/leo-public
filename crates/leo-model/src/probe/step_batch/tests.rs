use std::{
    collections::{BTreeSet, HashMap},
    sync::MutexGuard,
};

use leo_mlx::{Dtype, graph, ops};
use leo_tp::Identity;

use super::*;
use crate::batch::tests::{CORE_BATCHES, core_starts};
use crate::dspark::{sample, tests::draft, verify::tests::model};
use crate::kernels::dspark_verify::native::tests::On;
use crate::probe::arms::{Arm, Arms, Pass, VIEWS, native_graph};
use crate::probe::batch::{Moe, Proj};

/// The served pick (T 1.0, top_p 0.95) at uniforms `us`, as `leo-rank` builds it.
fn pick(logits: &Array, us: &[f32]) -> Result<Vec<Vec<Array>>> {
    let s = logits.shape();
    let us = Array::from_slice(&us[..s[0] as usize], &s[..1]);
    let params = vec![(1.0, 0.95); s[0] as usize];
    let token = ops::astype(&sample::pick_token_rows(logits, &params, &us)?, Dtype::U32)?;
    let one = |r: i32| {
        let row = ops::slice(logits, &[r, 0], &[r + 1, s[1]], &[1, 1])?;
        let row = ops::reshape(&row, &s[1..])?;
        let token = ops::reshape(&ops::slice(&token, &[r], &[r + 1], &[1])?, &[])?;
        let logprob = ops::subtract(
            &ops::take(&row, &token, 0)?,
            &ops::logsumexp(&row, 0, false)?,
        )?;
        Ok(vec![token, logprob, sample::finite(&row)?])
    };
    (0..s[0]).map(one).collect()
}

const US: [f32; MAX_BATCH] = [0.1, 0.9, 0.4, 0.7, 0.2, 0.6, 0.3, 0.8];

/// Eight streams after `steps` steps of production.
struct Live {
    model: MutexGuard<'static, Model>,
    tokens: Vec<Array>,
    caches: Vec<Cache>,
}

fn comm() -> Identity {
    Identity::new(0, 1)
}

impl Live {
    /// Streams at 0 to 16,387 tokens, of both parities, with and without scored selections; or eight copies of a short one.
    fn new(steps: usize, same: bool) -> Self {
        let model = model();
        let starts = core_starts(&model, 1, &[2050, 16387]);
        let slots = if same { &[4; 8][..] } else { CORE_BATCHES[3] };
        let mut live = Self {
            tokens: vec![Array::from_slice(&[7u32], &[1]); slots.len()],
            caches: slots.iter().map(|&s| starts[s].1.clone()).collect(),
            model,
        };
        for _ in 0..steps {
            live.tokens = live.step(8).into_iter().map(|mut p| p.remove(0)).collect();
        }
        live
    }

    /// Production's next step of the first `streams` streams.
    fn step(&mut self, streams: usize) -> Vec<Vec<Array>> {
        let tokens: Vec<_> = self.tokens[..streams].iter().collect();
        let mut caches: Vec<_> = self.caches[..streams].iter_mut().collect();
        let logits = self.model.decode_batch(&tokens, &mut caches, &comm());
        let picks = pick(&logits.unwrap().0, &US).unwrap();
        async_eval(&picks.iter().flatten().collect::<Vec<_>>()).unwrap();
        picks
    }

    fn snapshot(&self) -> StepSnapshot {
        let (tokens, caches): (Vec<_>, Vec<_>) = (
            self.tokens.iter().collect(),
            self.caches.iter().collect::<Vec<_>>(),
        );
        StepSnapshot::take(&tokens, &caches, |logits| pick(logits, &US)).unwrap()
    }
}

/// The arms on the block of `streams` streams on the kernels of `force`.
fn with_arms(streams: usize, force: Force, test: impl FnOnce(&mut Arms<'_>)) {
    let live = Live::new(1, false);
    let snapshot = live.snapshot();
    let block = snapshot.block(&live.model, streams, force).unwrap();
    let (draft, comm) = (draft(&live.model), comm());
    let mut arms = Arms::record(&live.model, &draft, &block, &comm, Pass::Step).unwrap();
    test(&mut arms);
}

fn check(arms: &mut Arms<'_>, arm: Arm) {
    let got = arms.run(&arm).unwrap();
    let why = arms.unsupported_reason(&arm);
    assert!(got.digest_ok && why.is_none(), "{arm:?}: {why:?}");
}

/// What the slots of layer `l` still have to compute, by slot.
fn unevaluated(cache: &Cache, l: usize) -> [BTreeSet<String>; 7] {
    cache.layers[l].slots().map(|slot| {
        let (_, nodes) = native_graph(&slot, |_| false).unwrap();
        let names = nodes.iter().map(graph::name);
        names.filter(|n| !VIEWS.contains(&n.as_str())).collect()
    })
}

#[test]
fn blocks_are_production_steps() {
    let _gpu = leo_mlx::test::gpu_lock();
    let mut live = Live::new(2, false);
    let snapshot = live.snapshot();
    let before = live.caches.clone();
    for streams in [3, 8] {
        let block = snapshot.block(&live.model, streams, Force::default());
        let block = block.unwrap();
        let mut caches = block.fork().unwrap();
        let got = block.step(&live.model, &mut caches, &comm()).unwrap();
        live.caches = before.clone();
        let want = live.step(streams).concat();
        assert_eq!(got.len(), 3 * streams);
        let slots = |caches: &[Cache]| -> Vec<Array> {
            let layers = caches[..streams].iter().flat_map(|c| &c.layers);
            layers.flat_map(|l| l.slots()).collect()
        };
        let got = got.into_iter().chain(slots(&caches));
        for (i, (got, want)) in got
            .zip(want.into_iter().chain(slots(&live.caches)))
            .enumerate()
        {
            assert_eq!(
                graph::read_bytes(&got).unwrap(),
                graph::read_bytes(&want).unwrap(),
                "{streams} streams, array {i}"
            );
        }
    }
}

/// The module's text on what a step leaves lazy: of production's step, and of a block.
fn left_lazy(steps: usize, same: bool) {
    let _gpu = leo_mlx::test::gpu_lock();
    let mut live = Live::new(steps, same);
    let snapshot = live.snapshot();
    let block = snapshot.block(&live.model, 8, Force::default()).unwrap();
    // All of a kind stand at an even position.
    assert_eq!(block.completing == 0, same, "{}", block.completing);
    let mut caches = block.fork().unwrap();
    block.step(&live.model, &mut caches, &comm()).unwrap();
    live.step(8);
    for (caches, own_end) in [(&live.caches, false), (&caches, true)] {
        for (i, c) in caches.iter().enumerate() {
            for (l, layer) in c.layers.iter().enumerate() {
                let what = format!("stream {i} at {}, layer {l}", layer.offset);
                let [offset, window, kv, keys, pend_kv, pend_gate, history] = unevaluated(c, l);
                for done in [offset, window, kv, keys, history] {
                    assert!(done.is_empty(), "{what}: {done:?}");
                }
                let products = same && layer.ratio > 1 && !own_end;
                assert_eq!(!pend_kv.is_empty(), products, "{what}: {pend_kv:?}");
                assert_eq!(!pend_gate.is_empty(), products, "{what}: {pend_gate:?}");
            }
        }
    }
}

#[test]
fn a_mixed_step_leaves_views() {
    left_lazy(1, false);
}

#[test]
fn a_step_without_a_completed_row_leaves_products() {
    left_lazy(2, true);
}

/// Two calls as two copies, as one, and as one beside an empty dispatch: the last has the dispatches of the first and the
/// barriers of the second, and in a layer without index work its command buffers end where the first's do. (In the others
/// MLX orders the many small operations by the width of the graph, which any arm changes.)
#[test]
fn a_padded_merge_keeps_the_buffers() {
    use leo_mlx_sys::tp;
    let _gpu = leo_mlx::test::gpu_lock();
    with_arms(3, Force::default(), |arms| {
        let has = |l: usize, role: &str| {
            let mut calls = arms.census().iter();
            calls.any(|d| d.layer == l && d.role.starts_with(role))
        };
        let ordinary: Vec<_> = (0..40)
            .filter(|&l| !has(l, "index") && !has(l, "engram"))
            .collect();
        let keys = vec!["attn mid attn_mid_b".to_owned(), "wq_b".into()];
        let merge = |separate| Arm::Merge {
            keys: keys.clone(),
            separate,
        };
        let forms = [
            merge(true),
            merge(false),
            Arm::MergePad { keys: keys.clone() },
        ];
        for arm in &forms {
            check(arms, arm.clone());
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("timeline.jsonl");
        // Few enough for a layer to have ends by the count.
        ops::set_buffer_limits(8, 100_000);
        tp::timeline_start(path.to_str().unwrap(), 200_000).unwrap();
        let starts = forms.each_ref().map(|arm| {
            let start = tp::timeline_now_ns();
            assert_eq!(arms.run(arm).unwrap().occurrences, 40);
            start
        });
        let end = tp::timeline_now_ns();
        tp::timeline_flush();
        ops::timeline_set_recording(false);
        ops::set_buffer_limits(0, 0);
        let rows: Vec<serde_json::Value> = std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let named = rows.iter().filter(|r| r["name"] == "gpu_op_name");
        let names: HashMap<_, _> = named
            .map(|r| (r["id"].as_u64(), r["op"].as_str().unwrap()))
            .collect();
        // Per form its barriers and, layer by layer, its dispatches: the pipeline and the command buffer.
        let mut seen = [(); 3].map(|()| (0, vec![Vec::new()]));
        for row in &rows {
            let ns = row["start_ns"].as_u64().unwrap();
            if !(starts[0]..end).contains(&ns) {
                continue;
            }
            let (barriers, layers) = &mut seen[starts.partition_point(|&s| s <= ns) - 1];
            if row["name"] == "gpu_barrier" {
                *barriers += 1;
            } else if row["name"] == "gpu_dispatch" {
                let name = names[&row["kernel"].as_u64()];
                layers.last_mut().unwrap().push((name, row["id"].as_u64()));
                if name.contains("hc_post") {
                    layers.push(Vec::new());
                }
            }
        }
        let count = |i: usize| seen[i].1.iter().map(Vec::len).sum::<usize>();
        assert_eq!(
            (count(0), count(1)),
            (count(2), count(2) - 40),
            "dispatches"
        );
        assert_eq!(seen[2].0, seen[1].0, "barriers");
        // The place and the pipeline of every last dispatch of a buffer.
        let ends = |i: usize, l: usize| -> Vec<_> {
            let layer = &seen[i].1[l];
            let ends = (1..layer.len()).filter(|&j| layer[j - 1].1 != layer[j].1);
            ends.map(|j| (j, layer[j - 1].0)).collect()
        };
        assert!(ordinary.len() > 20, "{ordinary:?}");
        for l in ordinary {
            assert!(!ends(0, l).is_empty(), "layer {l}");
            assert_eq!(ends(2, l), ends(0, l), "layer {l}");
            assert_ne!(ends(1, l), ends(0, l), "layer {l}");
        }
    });
}

#[test]
fn step_calls_replaced_and_alone() {
    let _gpu = leo_mlx::test::gpu_lock();
    with_arms(8, Force::default(), |arms| {
        for key in ["routed up", "window"] {
            let key = key.to_owned();
            let keys = vec![key.clone()];
            check(arms, Arm::Loo { keys });
            check(arms, Arm::Iso { key, form: None });
        }
    });
}

/// The projections on the tensor unit where the launch runs them there, and an error elsewhere. The head stays where a
/// plain step has it.
#[test]
fn forced_projections_run_on_the_tensor_unit() {
    let _gpu = leo_mlx::test::gpu_lock();
    let force = Force {
        proj: Some(Proj::Native),
        ..Force::default()
    };
    let live = Live::new(1, false);
    let snapshot = live.snapshot();
    let refused = snapshot.block(&live.model, 8, force).err().unwrap();
    assert!(refused.to_string().contains("tensor unit"), "{refused}");
    let _native = On::new(&live.model);
    let block = snapshot.block(&live.model, 8, force).unwrap();
    let (draft, comm) = (draft(&live.model), comm());
    let mut arms = Arms::record(&live.model, &draft, &block, &comm, Pass::Step).unwrap();
    let ops = |kernel: &str| -> BTreeSet<_> {
        let calls = arms
            .census()
            .iter()
            .filter(|d| d.kernel.starts_with(kernel));
        calls.map(|d| d.op.clone()).collect()
    };
    assert_eq!(
        ops("leo_native_sums"),
        ["wo_b".to_owned(), "wq_a+wkv".into()].into()
    );
    assert_eq!(ops("leo_native_wqb_rope"), ["wq_b".to_owned()].into());
    assert_eq!(ops("leo_native_woa"), ["wo_a".to_owned()].into());
    assert!(ops("leo_tile_").is_empty());
    assert_eq!(ops("leo_head_rows"), ["head".to_owned()].into());
    assert!(ops("leo_native_head").is_empty());
    let keys = vec!["wq_b".into()];
    check(&mut arms, Arm::Loo { keys });
}

/// The routed experts slot by slot and grouped, at any row count: the same bits, on other kernels; production's own way is
/// one of the two.
#[test]
fn slots_are_the_grouped_step() {
    let _gpu = leo_mlx::test::gpu_lock();
    let live = Live::new(1, false);
    let snapshot = live.snapshot();
    let block = |streams, moe| {
        let force = Force {
            moe,
            ..Force::default()
        };
        snapshot.block(&live.model, streams, force).unwrap()
    };
    let (draft, comm) = (draft(&live.model), comm());
    for (streams, own, other) in [
        (2, Moe::Slots, Moe::Grouped),
        (3, Moe::Grouped, Moe::Slots),
        (8, Moe::Grouped, Moe::Slots),
    ] {
        let rule = block(streams, None);
        assert!(block(streams, Some(own)).same(&rule).unwrap());
        assert!(!block(streams, Some(other)).same(&rule).unwrap());
        let [own, other] = [own, other].map(|moe| {
            let block = block(streams, Some(moe));
            let arms = Arms::record(&live.model, &draft, &block, &comm, Pass::Step).unwrap();
            let grouped = arms
                .census()
                .iter()
                .filter(|d| d.kernel == "leo_moe_grouped_up");
            let want = usize::from(moe == Moe::Grouped) * live.model.cfg.n_layers();
            assert_eq!(grouped.count(), want, "{moe:?} at {streams}");
            arms.digest().to_owned()
        });
        assert_eq!(own, other, "{streams} streams");
    }
}

#[test]
fn step_stubs_and_natives() {
    let _gpu = leo_mlx::test::gpu_lock();
    with_arms(8, Force::default(), |arms| {
        check(arms, Arm::AllStub);
        check(arms, Arm::Natives);
    });
}

/// The index keys of streams whose selection is known without them are the step's work too, on their own layers.
#[test]
fn unread_index_keys_are_replaced() {
    let _gpu = leo_mlx::test::gpu_lock();
    let live = Live::new(1, true);
    let snapshot = live.snapshot();
    let block = snapshot.block(&live.model, 2, Force::default()).unwrap();
    let (draft, comm) = (draft(&live.model), comm());
    let mut arms = Arms::record(&live.model, &draft, &block, &comm, Pass::Step).unwrap();
    assert!(arms.census().iter().all(|d| d.role != "index scores"));
    let sources = live.model.cfg.kv_source_layers();
    for (op, calls) in [("index keys pack_kv_exact", 1), ("root:index-keys", 2)] {
        let of_op = arms.census().iter().filter(|d| d.op == op);
        let mut layers: Vec<_> = of_op.map(|d| d.layer).collect();
        layers.sort_unstable();
        let want = sources.iter().flat_map(|&l| std::iter::repeat_n(l, calls));
        assert!(want.eq(layers.iter().copied()), "{op}: {layers:?}");
    }
    let roots = arms.census().iter().filter(|d| d.op == "root:index-keys");
    let mut groups = roots.flat_map(|d| &d.groups);
    assert!(groups.all(|g| !g.views));
    for key in ["index keys pack_kv_exact", "native:root:index-keys#value"] {
        let keys = vec![key.into()];
        check(&mut arms, Arm::Loo { keys });
    }
    check(&mut arms, Arm::AllStub);
}
