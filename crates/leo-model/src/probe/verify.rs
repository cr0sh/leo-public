//! `probe verify`'s block: one verify block of R >= 1 rows with the kernel choice and the head forced, the cache
//! advanced by R with every row kept. It builds what a serving cycle evaluates for a block (the trunk and the head's
//! packet and emitted log-probabilities, `Model::verify` / `Model::verify_sampled`, then `Cycle::step`'s step 3) plus
//! the taps the draft consumes; nothing a cycle leaves unevaluated, no draft and no rollback.

use anyhow::{Result, ensure};
use leo_mlx::Array;
use leo_tp::Collective;

use crate::{Cache, Model};

/// The verify kernels of a block: the per-row kernels (any R up to [`ROWS_MAX_ROWS`]) or the wide tiles (any R up to
/// [`MAX_ROWS`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernels {
    Rows,
    Tiles,
}

/// The block's head, as the cycle's greedy and sampled verifies run it ([`Model::verify`], [`Model::verify_sampled`]):
/// greedy: split-vocabulary maxima payload, targets, accept and the log-probabilities of the targets from the
/// gathered rows; sampled (R >= 2): gathered rows, nucleus at [`SAMPLED_TEMPERATURE`] / [`SAMPLED_TOP_P`], the
/// sampled accept rule and the target log-probabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    Greedy,
    Sampled,
}

/// The widest block: the verify trunk's.
pub const MAX_ROWS: usize = crate::dspark::verify::MAX_ROWS;

/// The widest block the per-row kernels ([`Kernels::Rows`]) are probed at (the serving range and a little beyond).
pub const ROWS_MAX_ROWS: usize = 8;

/// The sampled head's temperature and nucleus (a typical chat sampling setting).
pub const SAMPLED_TEMPERATURE: f32 = 1.0;
pub const SAMPLED_TOP_P: f32 = 0.95;

impl Kernels {
    /// The `tile_rows` of the trunk: tiles from this many rows.
    pub(super) fn tile_rows(self) -> usize {
        match self {
            Kernels::Rows => ROWS_MAX_ROWS + 1,
            Kernels::Tiles => 1,
        }
    }

    /// The widest block these kernels are probed at.
    pub fn max_rows(self) -> usize {
        match self {
            Kernels::Rows => ROWS_MAX_ROWS,
            Kernels::Tiles => MAX_ROWS,
        }
    }
}

impl Head {
    /// The sampling parameters `Model::probe_head` takes.
    pub fn sampling(self) -> Option<(f32, f32)> {
        match self {
            Head::Greedy => None,
            Head::Sampled => Some((SAMPLED_TEMPERATURE, SAMPLED_TOP_P)),
        }
    }
}

/// The block of `ids` (R = `ids.len()` in 1..=`kernels.max_rows()`) at the cache's position; lazy. Returns [packet
/// (R = 1: the targets), lps f32 [R] (the emitted log-probabilities), taps].
pub fn block(
    model: &Model,
    cache: &mut Cache,
    comm: &dyn Collective,
    ids: &[u32],
    kernels: Kernels,
    head: Head,
) -> Result<Vec<Array>> {
    let max = kernels.max_rows();
    ensure!(
        (1..=max).contains(&ids.len()),
        "a verify block of {} rows on {kernels:?} (want 1..={max})",
        ids.len()
    );
    let ids = Array::from_slice(ids, &[ids.len() as i32]);
    model.probe_block(&ids, cache, comm, kernels.tile_rows(), head.sampling())
}

/// One token up to the head's input: through the verify trunk (separate dispatches and sums), or through plain
/// decode's, which fuses them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fold {
    Verify,
    Plain,
}

impl Fold {
    /// Run it once on the snapshot's cache, right after `lead`: the times and the head's input in bf16 (verify [1, dim],
    /// plain [dim]). The verify makes it in f32; the cast here is not timed.
    pub fn run_after(
        self,
        model: &Model,
        snapshot: &super::cycle::Snapshot,
        comm: &dyn Collective,
        lead: impl FnOnce() -> Result<()>,
    ) -> Result<(super::arms::Measurement, Array)> {
        let mut cache = super::cycle::fork_cache(&snapshot.cache, false)?;
        let token = Array::from_slice(&snapshot.ids[..1], &[1]);
        lead()?;
        let start = std::time::Instant::now();
        let hidden = match self {
            Self::Verify => {
                let tile_rows = Kernels::Rows.tile_rows();
                model.hidden(&token, &mut cache, comm, tile_rows)?.0
            }
            Self::Plain => crate::decode::hidden(model, &token, &mut cache, comm, false)?.0,
        };
        let build_us = start.elapsed().as_secs_f64() * 1e6;
        leo_mlx::eval(&[&hidden])?;
        let wall_us = start.elapsed().as_secs_f64() * 1e6;
        leo_mlx::synchronize()?;
        comm.check()?;
        Ok((
            super::arms::Measurement {
                wall_us,
                build_us,
                digest_ok: true,
                occurrences: 1,
            },
            leo_mlx::ops::astype(&hidden, leo_mlx::Dtype::BF16)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dspark::verify::tests::{Case, model};
    use crate::kernels::attn::tests::{floats, rel_l2};
    use leo_mlx::eval;
    use leo_tp::Identity;

    const CASES: [&str; 3] = ["125-random", "300-random", "1101-random"];

    /// The case's block ids for `r` rows (up to `MAX_ROWS`): the bundle's block, then fixed filler tokens past its end.
    fn ids(case: &Case, r: usize) -> Vec<u32> {
        let mut v = case.ids(6);
        v.extend([1234, 4321]);
        v.extend((0..MAX_ROWS as u32).map(|j| 2000 + 37 * j));
        v.truncate(r);
        v
    }

    /// The trunk's logits half f32 [R, V] and taps, evaluated.
    fn trunk(m: &Model, c: &mut Cache, ids: &[u32], k: Kernels) -> (Vec<f32>, Vec<f32>) {
        let comm = Identity::new(0, 1);
        let a = Array::from_slice(ids, &[ids.len() as i32]);
        let (t, _) = m.trunk(&a, &[], c, &comm, k.tile_rows()).unwrap();
        eval(&[&t.half, &t.taps]).unwrap();
        (floats(&t.half), floats(&t.taps))
    }

    /// Rows kernels at R = 1..8 (5..8 are beyond the serving path) and tiles at R = 1..8 (1..2 likewise) run on all
    /// three attention modes. The two kernels' blocks diverge through the 40 chained layers of the random reduced
    /// model (bf16 rounding differences amplify), so they are compared layer by layer on the same input: each layer's
    /// outputs agree in rel L2 (the tiles sum the same products in another fp32 order), and a block's logits and taps
    /// are finite.
    fn rows_and_tiles_agree_at_every_r(name: &'static str) {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let comm = Identity::new(0, 1);
        let case = Case::open(name);
        let base = case.prefill(&m.cfg);
        for r in 1..=ROWS_MAX_ROWS {
            let ids = ids(&case, r);
            for k in [Kernels::Rows, Kernels::Tiles] {
                let (l, t) = trunk(&m, &mut base.clone(), &ids, k);
                assert!(
                    l.iter().chain(&t).all(|x| x.is_finite()),
                    "{name} R{r} {k:?}: not finite"
                );
            }
            let a = Array::from_slice(&ids, &[r as i32]);
            let gaps = m.layer_gaps(&a, &base, &comm).unwrap();
            // Submit all layers together instead of synchronizing each output on readback.
            let outputs: Vec<_> = gaps
                .iter()
                .flat_map(|(hr, pr, ht, pt)| [hr, pr, ht, pt])
                .collect();
            eval(&outputs).unwrap();
            let (mut worst_h, mut worst_pre) = (0.0f64, 0.0f64);
            for (l, (hr, pr, ht, pt)) in gaps.iter().enumerate() {
                let (eh, ep) = (
                    rel_l2(&floats(ht), &floats(hr)),
                    rel_l2(&floats(pt), &floats(pr)),
                );
                assert!(
                    eh < 1e-2 && ep < 1e-2,
                    "{name} R{r} layer {l}: h {eh:e} pre {ep:e}"
                );
                worst_h = worst_h.max(eh);
                worst_pre = worst_pre.max(ep);
            }
            eprintln!("{name} R{r}: worst layer gap h {worst_h:.3e} pre {worst_pre:.3e}");
        }
    }

    #[test]
    fn rows_and_tiles_at_125() {
        rows_and_tiles_agree_at_every_r(CASES[0]);
    }

    #[test]
    fn rows_and_tiles_at_300() {
        rows_and_tiles_agree_at_every_r(CASES[1]);
    }

    #[test]
    fn rows_and_tiles_at_1101() {
        rows_and_tiles_agree_at_every_r(CASES[2]);
    }

    /// R = 1 on the rows kernels picks the same token as the fused plain decode, and the greedy block returns it as
    /// its target. The tiles at R = 1 differ in fp32 sum order, which the random reduced model's 40 chained layers
    /// amplify (its logits are not comparable end to end; `rows_and_tiles_agree_at_every_r` checks them per layer):
    /// their block is finite and its target is a token of the vocabulary.
    #[test]
    fn one_row_block_matches_decode() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let comm = Identity::new(0, 1);
        for name in CASES {
            let case = Case::open(name);
            let base = case.prefill(&m.cfg);
            let token = case.ids(1)[0];
            let logits = floats(&m.decode(token, &mut base.clone(), &comm).unwrap().0);
            let want = argmax(&logits) as i32;
            for k in [Kernels::Rows, Kernels::Tiles] {
                let (l, t) = trunk(&m, &mut base.clone(), &[token], k);
                assert!(l.iter().chain(&t).all(|x| x.is_finite()), "{name} {k:?}");
                let out = block(&m, &mut base.clone(), &comm, &[token], k, Head::Greedy).unwrap();
                eval(&[&out[0], &out[1]]).unwrap();
                let got = out[0].to_vec::<i32>().unwrap();
                if k == Kernels::Rows {
                    let lse = logits.iter().map(|x| f64::from(*x).exp()).sum::<f64>().ln();
                    let want_lp = f64::from(logits[want as usize]) - lse;
                    let lp = f64::from(floats(&out[1])[0]);
                    assert!((lp - want_lp).abs() < 1e-2, "{name}: lps {lp} vs {want_lp}");
                    assert_eq!(argmax(&l) as i32, want, "{name}: trunk argmax");
                    assert_eq!(got, [want], "{name}: block target");
                } else {
                    assert!(
                        (0..m.cfg.vocab() as i32).contains(&got[0]),
                        "{name}: {got:?}"
                    );
                }
            }
        }
    }

    fn argmax(v: &[f32]) -> usize {
        (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap()
    }

    #[test]
    fn greedy_head_advances_the_cache() {
        head_advances_the_cache(Head::Greedy);
    }

    #[test]
    fn sampled_head_advances_the_cache() {
        head_advances_the_cache(Head::Sampled);
    }

    /// Run the head at every R it allows, with both kernels, advancing the cache by R.
    fn head_advances_the_cache(head: Head) {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let comm = Identity::new(0, 1);
        let case = Case::open("300-random");
        let base = case.prefill(&m.cfg);
        let before = crate::decode::position(&base).unwrap();
        for k in [Kernels::Rows, Kernels::Tiles] {
            let wide = [9, 16, 17, MAX_ROWS]
                .into_iter()
                .filter(|&r| r <= k.max_rows());
            for r in ((1 + usize::from(head == Head::Sampled))..=ROWS_MAX_ROWS).chain(wide) {
                let mut c = base.clone();
                let out = block(&m, &mut c, &comm, &ids(&case, r), k, head).unwrap();
                eval(&out.iter().collect::<Vec<_>>()).unwrap();
                assert_eq!(out.len(), 3, "{head:?} {k:?} R{r}: packet, lps, taps");
                assert_eq!(out[1].shape(), [r as i32], "{head:?} {k:?} R{r}: lps");
                let lps = floats(&out[1]);
                assert!(
                    lps.iter().all(|x| x.is_finite() && *x <= 1e-3),
                    "{head:?} {k:?} R{r}: lps {lps:?}"
                );
                assert_eq!(
                    crate::decode::position(&c).unwrap(),
                    before + r as i32,
                    "{head:?} {k:?} R{r}"
                );
            }
        }
        assert!(
            block(
                &m,
                &mut base.clone(),
                &comm,
                &ids(&case, 1),
                Kernels::Rows,
                Head::Sampled
            )
            .is_err()
        );
        assert!(
            block(
                &m,
                &mut base.clone(),
                &comm,
                &[1; 9],
                Kernels::Rows,
                Head::Greedy
            )
            .is_err()
        );
        assert!(
            block(
                &m,
                &mut base.clone(),
                &comm,
                &[1; MAX_ROWS + 1],
                Kernels::Tiles,
                Head::Greedy
            )
            .is_err()
        );
    }

    /// Which kernels a block runs, which its bits cannot show: one stream's block of 2 to 5 rows folds P·V + merge once the
    /// window is full, and of 3 to 5 rows the gate in either band; a batched decode step and a ragged verify fold what
    /// they fold at two rows, and nothing at more. No other test sees a fold go missing or reach a batched call.
    #[test]
    fn folds_by_block() {
        use std::cell::RefCell;
        use std::collections::BTreeMap;
        use std::rc::Rc;

        use crate::batch::Choice;
        use leo_mlx::{KernelCall, MetalKernel, tap};

        #[derive(Clone, Default)]
        struct Count(Rc<RefCell<BTreeMap<String, usize>>>);
        impl tap::Tap for Count {
            fn kernel(
                &mut self,
                k: &MetalKernel,
                c: &KernelCall<'_>,
                build: &mut tap::Build<'_>,
            ) -> anyhow::Result<Vec<Array>> {
                *self.0.borrow_mut().entry(k.name().into()).or_default() += 1;
                build(c)
            }
            // the graph is only built
            fn eval_layer(&mut self, _: usize, _: usize) -> bool {
                false
            }
        }
        const KERNELS: [&str; 7] = [
            "leo_verify_fold_pair",
            "leo_verify_fold_pv_merge",
            "leo_verify_fold_gate",
            "leo_verify_fold_gate_inline",
            "v41_decode_attn_pv_bq",
            "v41_decode_o_merge_bq",
            "v41_decode_moe_gate",
        ];
        let counts = |f: &mut dyn FnMut()| -> [usize; 7] {
            let count = Count::default();
            let tap = tap::arm(count.clone()).unwrap();
            f();
            drop(tap);
            let n = count.0.borrow();
            KERNELS.map(|k| n.get(k).copied().unwrap_or(0))
        };
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let comm = Identity::new(0, 1);
        let n = m.cfg.n_layers();
        let on = |yes: bool| if yes { n } else { 0 };
        let ids = |r: usize| Array::from_slice(&vec![1000u32; r], &[r as i32]);
        for (name, full) in [
            ("40-random", false),
            ("300-random", true),
            ("1101-random", true),
        ] {
            let cache = Case::open(name).prefill(&m.cfg);
            for r in 1..=6 {
                // one row alone has no tile kernel
                for tiles in [false, true].into_iter().take(r.min(2)) {
                    let got = counts(&mut || {
                        let from = if tiles { 1 } else { 1000 };
                        m.trunk(&ids(r), &[], &mut cache.clone(), &comm, from)
                            .unwrap();
                    });
                    let (two, few) = (r == 2 && !tiles, (3..=5).contains(&r));
                    let window = (2..=5).contains(&r);
                    let want = [
                        on(two),
                        on(full && window),
                        on(two || r == 3),
                        on(r == 4 || r == 5),
                        on(full && !window),
                        on(full && !window),
                        on(!two && !few),
                    ];
                    assert_eq!(got, want, "{name}, {r} rows, tiles {tiles}: {KERNELS:?}");
                }
            }
            let batched = |what: &str, rows: usize, got: [usize; 7]| {
                let two = on(rows == 2);
                let [pair, pv, gate, inline, .., moe] = got;
                let want = (two, 0, two, 0, n - two);
                assert_eq!((pair, pv, gate, inline, moe), want, "{name}, {what}");
            };
            for b in 2..=5 {
                let got = counts(&mut || {
                    let mut caches = vec![cache.clone(); b];
                    let mut caches: Vec<&mut Cache> = caches.iter_mut().collect();
                    let token = ids(1);
                    m.decode_batch(&vec![&token; b], &mut caches, &comm)
                        .unwrap();
                });
                batched(&format!("a decode step of {b}"), b, got);
                // two streams, one of them with one row
                let got = counts(&mut || {
                    let (mut x, mut y) = (cache.clone(), cache.clone());
                    let rows = [ids(1), ids(b - 1)];
                    m.trunk_batch(&rows, &mut [&mut x, &mut y], &comm, Choice::of(b))
                        .unwrap();
                });
                batched(&format!("a ragged verify of {b} rows"), b, got);
            }
        }
    }
}
