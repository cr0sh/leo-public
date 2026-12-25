//! One stream's draft on the fused kernels (`kernels::draft_stage`) and the experts of its row count against the
//! separate calls they stand for, the experts on the rows kernels (`with_composed`), bit for bit on the test draft's
//! weights: the folds, the stages, whole prepared and after-read drafts, and the taps from the verify's own residuals.

use std::collections::HashSet;

use super::*;
use crate::kernels::attn::tests::{Rng, bf16_array};
use crate::kernels::draft_stage::with_composed;

/// Rank 1's rows of the head; the gather puts zeros for the other half.
const HALF: i32 = 64_640;

/// The test draft, rank 1 of 2, without a target: its embedding and its `head` rows are 64 random rows over and over.
/// Every other weight is its own, a released checkpoint's.
fn draft_alone(head: i32) -> Draft {
    let cfg = crate::Config::from_dir(&leo_paths::test_draft()).unwrap();
    let (vocab, dim) = (cfg.vocab() as i32, cfg.dim() as i32);
    let mut rng = Rng(0xd5a6_1002);
    let mut tiled = |n: i32| {
        let rows = bf16_array(&rng.uniforms((64 * dim) as usize, 1.0), &[64, dim]);
        let rows = ops::broadcast_to(&rows, &[n / 64, 64, dim]).unwrap();
        ops::reshape(&ops::contiguous(&rows).unwrap(), &[n, dim]).unwrap()
    };
    let (embed, head) = (tiled(vocab), tiled(head));
    let w = crate::fixtures::Weights::draft().unwrap();
    Draft::load_parts(&w, &cfg, embed, head, 1, 2).unwrap()
}

/// The arrays `f` builds, evaluated: on the fused kernels, and on the separate calls.
fn both(f: impl Fn() -> Vec<Array>) -> [Vec<Array>; 2] {
    let run = |v: Vec<Array>| {
        eval(&v.iter().collect::<Vec<_>>()).unwrap();
        v
    };
    [run(f()), run(with_composed(&f))]
}

fn same_all(what: &str, f: impl Fn() -> Vec<Array>) {
    let [got, want] = both(f);
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        same(&format!("{what}: output {i}"), g, w);
    }
}

/// The primitives of the arrays' unevaluated graph.
fn primitives(arrays: &[&Array]) -> usize {
    use leo_mlx::graph;
    // the handles keep the ids valid
    let mut seen: Vec<Array> = arrays.iter().map(|a| (*a).clone()).collect();
    let mut ids: HashSet<usize> = seen.iter().map(graph::id).collect();
    let (mut at, mut n) = (0, 0);
    while at < seen.len() {
        let a = seen[at].clone();
        at += 1;
        n += usize::from(!graph::name(&a).is_empty());
        for x in graph::inputs(&a).unwrap() {
            if ids.insert(graph::id(&x)) {
                seen.push(x);
            }
        }
    }
    n
}

/// The residual and its hyper-connection weights at an edge of the arithmetic: a random scale, heavy tails (saturated
/// act-quant groups beside small values), zeros of either sign, large values, one stream far above the others.
fn edge_input(rng: &mut Rng, kind: usize, hc: i32, dim: i32) -> (Array, Array) {
    let n = (hc * dim) as usize;
    let u = rng.uniforms(n, 1.0);
    let h: Vec<f32> = match kind {
        0 | 1 => {
            let scale = 10f32.powf(rng.uniforms(1, 2.0)[0]);
            u.iter().map(|x| x * scale).collect()
        }
        2 | 3 => u.iter().map(|x| x.powi(21) * 3000.0).collect(),
        4 => vec![0.0; n],
        5 => vec![-0.0; n],
        6 => u.iter().map(|x| x * 1e14).collect(),
        _ => {
            let level = |i: usize| if i < n / 4 { 500.0 } else { 1e-3 };
            u.iter().enumerate().map(|(i, x)| x * level(i)).collect()
        }
    };
    let pre: Vec<f32> = rng.uniforms(hc as usize, 1.0);
    let pre: Vec<f32> = pre.iter().map(|x| x.abs()).collect();
    (
        bf16_array(&h, &[1, hc * dim]),
        Array::from_slice(&pre, &[1, hc]),
    )
}

/// `rows` rows of [`edge_input`], the first of kind `kind`: [rows, hc · dim] and [rows, hc].
fn edge_rows(rng: &mut Rng, kind: usize, rows: usize, hc: i32, dim: i32) -> (Array, Array) {
    let rows = (0..rows).map(|j| edge_input(rng, (kind + j) % 8, hc, dim));
    let (h, pre): (Vec<Array>, Vec<Array>) = rows.unzip();
    (join(&h, 0).unwrap(), join(&pre, 0).unwrap())
}

/// Decode's folds in every stage at one row: the mix, act-quant, wq_a and wkv, and after a sublayer's output the mix,
/// the router's scores and the experts' input.
#[test]
fn folds_match_the_separate_calls() {
    let _g = leo_mlx::test::gpu_lock();
    let d = draft_alone(64);
    let (hc, dim) = (d.k.d.hc as i32, d.k.d.dim as i32);
    let mut rng = Rng(0xd5a6_1003);
    for kind in 0..8 {
        for (s, st) in d.stages.iter().enumerate() {
            let what = format!("residual {kind}, stage {s}");
            let (h, pre) = edge_input(&mut rng, kind, hc, dim);
            let w = mix_weights(&st.attn_norm, &st.hc_attn);
            let p = d.k.stage.projection(&h, &pre, w.hc_fn, None).unwrap();
            let got = d.k.stage.pair(&p, w, &st.wq_a, &st.wkv).unwrap();
            let m = d.k.mix.mix_nb(&h, &pre, w, None).unwrap();
            let xq = ops::reshape(&m.x, &[1, 1, dim]).unwrap();
            let xq = d.fp8.call(&xq).unwrap();
            let project = |w| d.gemv.project(&xq, w).unwrap();
            same(&format!("{what}, attn_in coef"), &got.coef, &m.coef);
            same(&format!("{what}, wq_a"), &got.qa, &project(&st.wq_a));
            same(&format!("{what}, wkv"), &got.kv, &project(&st.wkv));

            let (sub, _) = edge_input(&mut rng, kind, 1, dim);
            let part = |a: i32, b: i32| cols(&m.coef, a, b).unwrap();
            let (post, comb) = (part(hc, 2 * hc), part(2 * hc, (2 + hc) * hc));
            let posted = || {
                Some(Posted {
                    sub: &sub,
                    post: &post,
                    comb: &comb,
                })
            };
            let (w, pre) = (mix_weights(&st.ffn_norm, &st.hc_ffn), part(0, hc));
            let p = d.k.stage.projection(&h, &pre, w.hc_fn, posted()).unwrap();
            let got = d.k.stage.gate(&p, w, &st.gate).unwrap();
            let m = d.k.mix.mix_nb(&h, &pre, w, posted()).unwrap();
            let (scores, xq) = d.k.ffn.gate(&m.x, &moe_weights(st)).unwrap();
            same(&format!("{what}, ffn_gate coef"), &got.coef, &m.coef);
            same(&format!("{what}, residual"), &p.h, &m.h);
            let flat = |a: &Array| ops::reshape(a, &[-1]).unwrap();
            same(
                &format!("{what}, scores"),
                &flat(&got.scores),
                &flat(&scores),
            );
            same(
                &format!("{what}, experts' input"),
                &flat(&got.xq),
                &flat(&xq),
            );
        }
    }
}

/// A stage's `wq_a` and `wkv` of 2 to 5 rows from the mix's own f32 act-quant are the separate projections of the
/// act-quant kernel's bf16 rows, on edge residuals.
#[test]
fn pair_rows_match_on_the_mixs_rows() {
    let _g = leo_mlx::test::gpu_lock();
    let d = draft_alone(64);
    let (hc, dim) = (d.k.d.hc as i32, d.k.d.dim as i32);
    let mut rng = Rng(0xd5a6_1005);
    for rows in 2..=5 {
        for kind in 0..8 {
            for (s, st) in d.stages.iter().enumerate() {
                let (h, pre) = edge_rows(&mut rng, kind, rows, hc, dim);
                let w = mix_weights(&st.attn_norm, &st.hc_attn);
                let m = d.k.mix.mix_nb(&h, &pre, w, None).unwrap();
                let of = |a: &Array| ops::reshape(a, &[1, rows as i32, dim]).unwrap();
                let (qa, kv) = (d.k.stage)
                    .pair_rows(&of(&m.xq), &st.wq_a, &st.wkv)
                    .unwrap();
                let xq = d.fp8.call(&of(&m.x)).unwrap();
                let what = format!("{rows} rows, residual {kind}, stage {s}");
                let project = |w| d.gemv.project(&xq, w).unwrap();
                same(&format!("{what}, wq_a"), &qa, &project(&st.wq_a));
                same(&format!("{what}, wkv"), &kv, &project(&st.wkv));
            }
        }
    }
}

/// Each stage on edge residuals: one row on decode's folds, 2 to 5 on the separate mixes and the kernels for a few rows.
#[test]
fn stages_match_on_edge_residuals() {
    let _g = leo_mlx::test::gpu_lock();
    let d = draft_alone(64);
    let one = Identity::new(0, 1);
    let (hc, dim) = (d.k.d.hc as i32, d.k.d.dim as i32);
    let mut rng = Rng(0xd5a6_1001);
    for depth in 1..=5 {
        let ss = streams(&d, 500, &[spec(depth, 2, 1)]);
        let items = after_read(&d, &ss);
        let it = &items[0];
        for kind in 0..8 {
            for (s, st) in d.stages.iter().enumerate() {
                let (h, pre) = edge_rows(&mut rng, kind, depth, hc, dim);
                same_all(&format!("d{depth}, residual {kind}, stage {s}"), || {
                    let (ring, rope) = ([&it.rings[s]], (&it.cos, &it.sin));
                    let out = d.stage(s, st, &h, &pre, &ring, rope, &[depth], &one);
                    let (h, pre) = out.unwrap();
                    vec![h, pre]
                });
            }
        }
    }
}

/// The items of the after-read path for `ss`, whose rings may still be filling.
fn after_read<'a>(d: &Draft, ss: &'a [Stream]) -> Vec<Item<'a>> {
    ss.iter()
        .map(|s| {
            let mut rings = s.rings.clone();
            let at = rings.offset;
            let keys = d.committed_keys(&s.committed(), at).unwrap();
            rings.append(keys, at).unwrap();
            let (cos, sin) = d.table(rings.offset, s.depth).unwrap();
            Item {
                anchor: &s.anchor,
                rings: rings.keys.iter().map(|k| k.clone().unwrap()).collect(),
                cos,
                sin,
                depth: s.depth,
                biases: &[],
                pick: DraftPick::Greedy,
            }
        })
        .collect()
}

/// Prepared blocks, every output of them and their logits and stages: R = 1 to 6 with none and all of them accepted,
/// sampled with logit biases and greedy (whose committed rows go by row class), depths 1 to 5.
#[test]
fn prepared_drafts_match_the_separate_calls() {
    let _g = leo_mlx::test::gpu_lock();
    let d = draft_alone(HALF);
    let half = Identity::new(1, 2);
    for r in 1..=6 {
        for (i, m) in [0, r - 1].into_iter().enumerate() {
            // every depth at every pick, and depths 1, 3 and 4 sampled at every R
            let depth = [2, 1, 5, 3, 4][(r + i) % 5];
            let cases: [Spec; 5] = [
                spec(depth, r, m).sampled().biased(),
                spec(depth, r, m),
                spec(1, r, m).sampled(),
                spec(3, r, m).sampled(),
                spec(4, r, m).sampled(),
            ];
            for (k, case) in cases.into_iter().enumerate() {
                let ss = streams(&d, (700 + 10 * r + 5 * i + k) as u64, &[case]);
                let reqs = prepare_reqs(&ss);
                let run = || {
                    let b = d.prepare_batch(&reqs, &half).unwrap().remove(0).unwrap();
                    let size = primitives(&arrays(&b));
                    eval(&arrays(&b)).unwrap();
                    (b, size)
                };
                let what = format!("d{} R {r}, accepted {m}, case {k}", case.depth);
                let ((got, fused), (want, separate)) = (run(), with_composed(run));
                assert!(fused < separate, "{what}: {fused} of {separate} primitives");
                same_block(&what, &got, &want);
            }
        }
    }
}

/// The pass after the read, on full rings and on rings that are still filling; the keys of a prompt's capture call; and
/// several streams of 3, 4 and 6 rows in all, where only the experts' kernels differ.
#[test]
fn after_read_drafts_match_the_separate_calls() {
    let _g = leo_mlx::test::gpu_lock();
    let d = draft_alone(HALF);
    let half = Identity::new(1, 2);
    let pass = |what: &str, seed: u64, cases: &[Spec]| {
        let ss = streams(&d, seed, cases);
        let items = after_read(&d, &ss);
        let run = || {
            let blocks = d.pass(&items, &half).unwrap();
            eval(&blocks.iter().flat_map(arrays).collect::<Vec<_>>()).unwrap();
            blocks
        };
        for (i, (got, want)) in run().iter().zip(&with_composed(run)).enumerate() {
            same_block(&format!("{what}, stream {i}"), got, want);
        }
    };
    pass("d1", 800, &[spec(1, 2, 1)]);
    pass("d1, a filling ring", 801, &[spec(1, 2, 1).primed(40)]);
    pass("d2, a filling ring", 802, &[spec(2, 6, 3).primed(7)]);
    pass("d3", 808, &[spec(3, 4, 1)]);
    pass("d4", 805, &[spec(4, 5, 2)]);
    pass("d5, a filling ring", 803, &[spec(5, 6, 3).primed(100)]);
    pass("merged, 6 rows", 804, &[spec(5, 6, 3), spec(1, 2, 0)]);
    pass("merged, 4 rows", 806, &[spec(1, 2, 0); 4]);
    pass("merged, 3 rows", 807, &[spec(1, 2, 1), spec(2, 3, 0)]);

    let width = d.main_proj.weight.shape()[1] * 4;
    let mut rng = Rng(0xd5a6_1004);
    for rows in [1, 5, 131] {
        let taps = rng.uniforms((rows * width) as usize, 1.0);
        let taps = bf16_array(&taps, &[1, rows, width]);
        same_all(&format!("keys of {rows} rows"), || {
            d.committed_keys(&taps, 77).unwrap()
        });
    }
}

/// The verify's taps from its own residuals: a block of R = 1 to 6 rows, and a batched trunk.
#[test]
fn verify_taps_are_the_means() {
    use crate::batch::Choice;
    use crate::dspark::verify::tests::{Case, model};
    let _g = leo_mlx::test::gpu_lock();
    let m = model();
    let half = Identity::new(1, 2);
    let ids = |first: u32, r: u32| {
        let ids: Vec<u32> = (0..r).map(|i| first + 37 * i).collect();
        Array::from_slice(&ids, &[r as i32])
    };
    let caches = ["300-random", "1101-random", "125-random"].map(|n| Case::open(n).prefill(&m.cfg));
    for r in 1..=6 {
        same_all(&format!("taps, R = {r}"), || {
            let mut c = caches[0].clone();
            let (t, _) = m.trunk(&ids(1000, r), &[], &mut c, &half, 5).unwrap();
            vec![t.taps]
        });
    }
    same_all("taps, a batched trunk", || {
        let ids = [ids(1000, 2), ids(2000, 6), ids(3000, 3)];
        let mut caches = caches.to_vec();
        let mut refs: Vec<&mut crate::Cache> = caches.iter_mut().collect();
        let (t, _) = m
            .trunk_batch(&ids, &mut refs, &half, Choice::of(11))
            .unwrap();
        vec![t.taps]
    });
}

/// Weights that a fused kernel cannot take with the separate calls' bits are refused at load by their name: a `wo_a` that
/// MXFP8 does not hold bit for bit (one value of one group a bit off), and a scale of `wq_a` or `wkv` out of range.
#[test]
fn corrupted_weights_are_refused() {
    use leo_weights::WeightSource;
    /// One value of the named tensor is another one: a scale this byte, a bf16 value its next.
    struct Corrupted<'a>(&'a crate::fixtures::Weights, &'a str, u8);
    impl WeightSource for Corrupted<'_> {
        fn get(&self, name: &str) -> anyhow::Result<Array> {
            let a = self.0.get(name)?;
            if !name.ends_with(self.1) {
                return Ok(a);
            }
            if name.ends_with(".scales") {
                let v = Array::from_slice(&[self.2], &[1, 1]);
                return ops::slice_update(&a, &v, &[500, 123], &[501, 124], &[1, 1]);
            }
            // rank 1's half, inside a group; its lowest bf16 bit is below fp8's
            let (lo, hi, one) = ([5000, 1234], [5001, 1235], [1, 1]);
            let v = ops::view(
                &ops::contiguous(&ops::slice(&a, &lo, &hi, &one)?)?,
                Dtype::U16,
            )?;
            let v = ops::add(&v, &Array::from_slice(&[1u16], &[1, 1]))?;
            ops::slice_update(&a, &ops::view(&v, Dtype::BF16)?, &lo, &hi, &one)
        }

        fn layout_sha(&self) -> [u8; 32] {
            self.0.layout_sha()
        }
    }
    let _g = leo_mlx::test::gpu_lock();
    let cfg = crate::Config::from_dir(&leo_paths::test_draft()).unwrap();
    let weights = crate::fixtures::Weights::draft().unwrap();
    let load = |name: &str, scale: u8, rank: usize| {
        let w = Corrupted(&weights, name, scale);
        let zero = ops::zeros(&[1, 1], Dtype::BF16).unwrap();
        let rows = |n: usize| ops::broadcast_to(&zero, &[n as i32, cfg.dim() as i32]).unwrap();
        Draft::load_parts(&w, &cfg, rows(cfg.vocab()), rows(1), rank, 2)
    };
    let refusal = |name: &str, scale: u8| {
        let e = load(name, scale, 1).err().expect("a refusal");
        format!("{e:#}")
    };
    let e = refusal("mtp.1.attn.wo_a.weight", 0);
    assert!(e.contains("1.attn.wo_a.weight"), "{e}");
    assert!(e.contains("does not round-trip"), "{e}");
    // the other rank's half is whole
    load("mtp.1.attn.wo_a.weight", 0, 0).unwrap();
    for (name, scale) in [("mtp.0.attn.wq_a", 0), ("mtp.1.attn.wkv", 247)] {
        let e = refusal(&format!("{name}.scales"), scale);
        let want = format!("{name}: scale byte {scale}:");
        assert!(e.contains(&want), "{e}");
    }
}
