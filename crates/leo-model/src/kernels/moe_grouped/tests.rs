use leo_mlx::ops;

use super::*;
use crate::kernels::dspark_verify::ffn::{
    GROUPED_ROWS_TILES, MMA_MAX_ROWS, MoeOn, MoePath, MoeWeights, VerifyFfnKernels,
};
use crate::kernels::dspark_verify::native::shared;
use crate::kernels::ffn::Mx;
use crate::kernels::ffn::tests::{
    Rng, bf16, bits, random_down_weights, random_up_weights, reduced_dims,
};

/// The row counts the tests take: every count the tiles take on their own (1..=8 and the second column tile), and
/// past [`MMA_MAX_ROWS`], where the grouped path's shared expert runs in chunks.
const ROWS: [i32; 17] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 17, 20, 24, 30, 32];

struct Weights {
    gate_w: Array,
    bias: Array,
    w1: Mx,
    w3: Mx,
    w2: Mx,
    sw1: Mx,
    sw3: Mx,
    sw2: Mx,
}

impl Weights {
    fn random(d: &FfnDims, r: &mut Rng) -> Self {
        let up = random_up_weights(d, r);
        let (w2, sw2) = random_down_weights(d, r);
        Self {
            gate_w: up.gate_w,
            bias: up.bias,
            w1: up.w1,
            w3: up.w3,
            w2,
            sw1: up.sw1,
            sw3: up.sw3,
            sw2,
        }
    }

    fn moe(&self) -> MoeWeights<'_> {
        MoeWeights {
            gate_w: &self.gate_w,
            gate_bias: &self.bias,
            w1: (&self.w1).into(),
            w3: (&self.w3).into(),
            w2: (&self.w2).into(),
            sw1: (&self.sw1).into(),
            sw3: (&self.sw3).into(),
            sw2: (&self.sw2).into(),
        }
    }
}

/// Gate scores routing row b to `routes[b]` in slot order (bias 0): slot j scores 1 - j / 64, others 0.
fn scores_for(routes: &[Vec<i32>], ne: i32) -> Array {
    let mut s = vec![0.0f32; routes.len() * ne as usize];
    for (b, r) in routes.iter().enumerate() {
        for (j, &e) in r.iter().enumerate() {
            s[b * ne as usize + e as usize] = 1.0 - j as f32 / 64.0;
        }
    }
    Array::from_slice(&s, &[routes.len() as i32 * ne])
}

/// Rows r0..r1 of a flat array of rows `width` wide.
fn rows(a: &Array, width: i32, r0: i32, r1: i32) -> Array {
    ops::slice(a, &[r0 * width], &[r1 * width], &[1]).unwrap()
}

/// The reference for the grouped path at B rows: the tiles ([`MoePath::Tiles`]) on each block of at most
/// [`MMA_MAX_ROWS`] rows, concatenated: (bf16 bits [B · dim], idx).
fn tiles_reference(
    k: &VerifyFfnKernels,
    d: &FfnDims,
    scores: &Array,
    xq: &Array,
    w: &MoeWeights,
    nb: i32,
) -> (Vec<u16>, Vec<i32>) {
    let (mut out, mut idx) = (Vec::new(), Vec::new());
    for r0 in (0..nb).step_by(MMA_MAX_ROWS as usize) {
        let r1 = (r0 + MMA_MAX_ROWS).min(nb);
        let (o, i) = k
            .moe_on(
                &rows(scores, d.n_experts, r0, r1),
                &rows(xq, d.dim, r0, r1),
                w,
                MoePath::Tiles,
            )
            .unwrap();
        out.extend(bits(&o));
        idx.extend(i.to_vec::<i32>().unwrap());
    }
    (out, idx)
}

/// The grouped path from the gate's outputs against [`tiles_reference`]: bitwise output and exact idx; returns the
/// output bits.
fn check_grouped(
    k: &VerifyFfnKernels,
    d: &FfnDims,
    scores: &Array,
    xq: &Array,
    w: &MoeWeights,
    what: &str,
) -> Vec<u16> {
    let nb = xq.shape()[0] / d.dim;
    let (got, got_idx) = k.moe_on(scores, xq, w, MoePath::Grouped).unwrap();
    assert_eq!(got.shape(), [nb, d.dim], "{what}");
    let (want, want_idx) = tiles_reference(k, d, scores, xq, w, nb);
    assert_eq!(got_idx.to_vec::<i32>().unwrap(), want_idx, "{what}: idx");
    let gb = bits(&got);
    assert!(want.iter().any(|&v| v & 0x7fff != 0), "{what}: all zero");
    let diff = gb.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert_eq!(diff, 0, "{what}: {diff} of {} outputs differ", want.len());
    let (again, _) = k.moe_on(scores, xq, w, MoePath::Grouped).unwrap();
    assert!(bits(&again) == gb, "{what}: a rerun differs");
    gb
}

/// On the reduced model's dims (16 experts: heavy sharing), from x through the gate: the grouped path is bitwise the
/// tiles (on blocks of at most 16 rows) with the same idx, for random rows and for B identical rows (one group per
/// expert holding every row, up to 32 routes in one group); `moe(x, mma = true)` takes it from [`GROUPED_ROWS_TILES`] rows.
#[test]
fn grouped_matches_tiles() {
    let _gpu = leo_mlx::test::gpu_lock();
    let d = reduced_dims();
    let k = VerifyFfnKernels::new(d.clone()).unwrap();
    let mut r = Rng::new(41);
    let wts = Weights::random(&d, &mut r);
    let w = wts.moe();
    for b in ROWS {
        let x = bf16(&r.f32s((b * d.dim) as usize, 2.0), &[b, d.dim]);
        let one = bf16(&r.f32s(d.dim as usize, 2.0), &[1, d.dim]);
        let same = ops::concatenate(&vec![&one; b as usize], 0).unwrap();
        for (what, x) in [("random", &x), ("same rows", &same)] {
            let what = format!("B {b} {what}");
            let (scores, xq) = k.gate(x, &w).unwrap();
            let gb = check_grouped(&k, &d, &scores, &xq, &w, &what);
            if what.ends_with("same rows") {
                let n = d.dim as usize;
                assert!(
                    gb.chunks(n).all(|c| c == &gb[..n]),
                    "{what}: identical rows differ"
                );
            }
            // the choice: grouped from GROUPED_ROWS_TILES rows on mma, the tiles below
            let (moe, idx) = k.moe_with_idx(x, &w, true).unwrap();
            let want = MoePath::of(b, true);
            assert_eq!(want == MoePath::Grouped, b >= GROUPED_ROWS_TILES, "{what}");
            let (path_out, path_idx) = k.moe_on(&scores, &xq, &w, want).unwrap();
            assert_eq!(bits(&moe), bits(&path_out), "{what}: moe(mma) vs its path");
            assert_eq!(
                idx.to_vec::<i32>().unwrap(),
                path_idx.to_vec::<i32>().unwrap(),
                "{what}: idx"
            );
        }
    }
}

/// Chosen routes over `ne` experts (gate scores injected, bias 0): all routes distinct (where B · 6 <= ne), every
/// row on the same 6 experts (B routes in each of 6 groups, up to 32), 5 hot experts shared by every row plus one
/// random expert each, and random routes; at every row count of `bs`.
fn chosen_routes(ne: i32, seed: u64, bs: &[i32], peak: u64) {
    let _gpu = leo_mlx::test::gpu_lock_for(peak);
    let d = FfnDims {
        n_experts: ne,
        ..reduced_dims()
    };
    let k = VerifyFfnKernels::new(d.clone()).unwrap();
    let mut r = Rng::new(seed);
    let wts = Weights::random(&d, &mut r);
    let zero_bias = Array::from_slice(&vec![0.0f32; ne as usize], &[ne]);
    let w = MoeWeights {
        gate_bias: &zero_bias,
        ..wts.moe()
    };
    // each row: `first`, then random experts not yet in the row, to 6
    let rows_from = |r: &mut Rng, b: i32, first: &[i32]| -> Vec<Vec<i32>> {
        (0..b)
            .map(|_| {
                let mut v = first.to_vec();
                while v.len() < 6 {
                    let e = (r.next_u64() % ne as u64) as i32;
                    if !v.contains(&e) {
                        v.push(e);
                    }
                }
                v
            })
            .collect()
    };
    for &b in bs {
        let distinct: Vec<Vec<i32>> = (0..b)
            .map(|i| (0..6).map(|j| (i * 6 + j) % ne).collect())
            .collect();
        let same: Vec<Vec<i32>> = (0..b)
            .map(|_| vec![9, 3, 60 % ne, 0, 17, 42 % ne])
            .collect();
        let hot = rows_from(&mut r, b, &[5, 1, 7, 2, 11]);
        let random = rows_from(&mut r, b, &[]);
        let xq = Array::from_slice(&r.f32s((b * d.dim) as usize, 1.0), &[b * d.dim]);
        for (what, routes) in [
            ("distinct", &distinct),
            ("same", &same),
            ("hot", &hot),
            ("random", &random),
        ] {
            if what == "distinct" && b * 6 > ne {
                continue;
            }
            let what = format!("{ne} experts B {b} {what}");
            let scores = scores_for(routes, ne);
            let (_, idx) = k.moe_on(&scores, &xq, &w, MoePath::Grouped).unwrap();
            assert_eq!(idx.to_vec::<i32>().unwrap(), routes.concat(), "{what}: idx");
            check_grouped(&k, &d, &scores, &xq, &w, &what);
        }
    }
}

#[test]
fn grouped_matches_tiles_chosen_routes() {
    chosen_routes(64, 42, &ROWS, 0);
}

/// Ties in the gate scores at the target's top 6 on 2 to 8 rows, on 64 experts with bias 0: eight experts at one score
/// straddling the sixth place (the lowest indices win, in slot order), six experts all at one score (all chosen, in
/// index order), the same tie sets in every row, and tie sets that differ by row. Both grouped paths choose the
/// same experts in the same slot order as their per-slot band (`Tiles`, `Rows`) and are bitwise equal to it.
#[test]
fn grouped_paths_break_score_ties_like_the_per_slot_kernels() {
    let _gpu = leo_mlx::test::gpu_lock();
    let (ne, topk) = (64i32, 6usize);
    let d = FfnDims {
        n_experts: ne,
        ..reduced_dims()
    };
    let k = VerifyFfnKernels::new(d.clone()).unwrap();
    let mut r = Rng::new(77);
    let wts = Weights::random(&d, &mut r);
    let zero_bias = Array::from_slice(&vec![0.0f32; ne as usize], &[ne]);
    let w = MoeWeights {
        gate_bias: &zero_bias,
        ..wts.moe()
    };
    // one row's scores: (expert, score) pairs, the rest 0
    let straddle = |shift: i32| -> Vec<(i32, f32)> {
        let mut v: Vec<(i32, f32)> = [(3, 0.9), (50, 0.8), (11, 0.7), (40, 0.6)]
            .iter()
            .map(|&(e, s)| ((e + shift) % ne, s))
            .collect();
        // eight tied, listed out of index order
        v.extend([27, 20, 25, 22, 21, 26, 23, 24].map(|e| ((e + shift) % ne, 0.5)));
        v
    };
    let inside = |shift: i32| -> Vec<(i32, f32)> {
        [41, 5, 33, 12, 60, 18]
            .iter()
            .map(|&e| ((e + shift) % ne, 0.5))
            .collect()
    };
    for nb in 2..=8i32 {
        type Scores = Vec<Vec<(i32, f32)>>;
        let kinds: [(&str, Scores); 4] = [
            ("straddle, same", (0..nb).map(|_| straddle(0)).collect()),
            ("inside, same", (0..nb).map(|_| inside(0)).collect()),
            (
                "straddle, by row",
                (0..nb).map(|i| straddle(i % 3 * 7)).collect(),
            ),
            (
                "mixed",
                (0..nb)
                    .map(|i| {
                        if i % 2 == 0 {
                            straddle(i)
                        } else {
                            inside(i * 3)
                        }
                    })
                    .collect(),
            ),
        ];
        let xq = Array::from_slice(&r.f32s((nb * d.dim) as usize, 1.0), &[nb * d.dim]);
        for (what, rows_scores) in kinds {
            let what = format!("ties B {nb} {what}");
            let mut sc = vec![0.0f32; (nb * ne) as usize];
            let mut want = Vec::new();
            for (b, row) in rows_scores.iter().enumerate() {
                for &(e, v) in row {
                    sc[b * ne as usize + e as usize] = v;
                }
                // the top 6 by score, the lower index first among equals
                let mut order: Vec<(i32, f32)> = (0..ne)
                    .map(|e| (e, sc[b * ne as usize + e as usize]))
                    .collect();
                order.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
                want.extend(order[..topk].iter().map(|&(e, _)| e));
            }
            let scores = Array::from_slice(&sc, &[nb * ne]);
            for path in [MoePath::Grouped, MoePath::GroupedRows] {
                let (_, idx) = k.moe_on(&scores, &xq, &w, path).unwrap();
                assert_eq!(idx.to_vec::<i32>().unwrap(), want, "{what}: {path:?} idx");
            }
            check_grouped(&k, &d, &scores, &xq, &w, &what);
            check_grouped_rows(&k, &scores, &xq, &w, &what);
        }
    }
}

/// The host's work-item accounting (`verify_traffic`: Σ ⌈c / 2⌉ up and Σ ⌈c / 4⌉ down items per expert's routes c)
/// is the item count `plan` hands `up` and `down`, on chosen routes over the reduced model's 16 experts (each row's
/// first slots `hot`, then random experts): no sharing beyond the hot ones, all rows on the same 6 experts, and
/// random, at every row count of [`ROWS`]; the routes it reports are the chosen ones.
#[test]
fn plan_counts_match_host_accounting() {
    use crate::verify_traffic::{self, DOWN_ROUTES as DOWN, Path, UP_ROUTES as UP};
    let _gpu = leo_mlx::test::gpu_lock();
    let d = reduced_dims();
    let ne = d.n_experts;
    let k = VerifyFfnKernels::new(d.clone()).unwrap();
    let mut r = Rng::new(45);
    let wts = Weights::random(&d, &mut r);
    let zero_bias = Array::from_slice(&vec![0.0f32; ne as usize], &[ne]);
    let w = MoeWeights {
        gate_bias: &zero_bias,
        ..wts.moe()
    };
    let rows_from = |r: &mut Rng, b: i32, hot: &[i32]| -> Vec<Vec<i32>> {
        (0..b)
            .map(|_| {
                let mut v = hot.to_vec();
                while v.len() < d.topk as usize {
                    let e = (r.next_u64() % ne as u64) as i32;
                    if !v.contains(&e) {
                        v.push(e);
                    }
                }
                v
            })
            .collect()
    };
    let mut checked = 0;
    for b in ROWS {
        let xq = Array::from_slice(&r.f32s((b * d.dim) as usize, 1.0), &[b * d.dim]);
        let same = vec![rows_from(&mut r, 1, &[]).remove(0); b as usize];
        for (what, routes) in [
            ("hot", rows_from(&mut r, b, &[5, 1])),
            ("same", same),
            ("random", rows_from(&mut r, b, &[])),
        ] {
            let what = format!("B {b} {what}");
            let scores = scores_for(&routes, ne);
            let s = k.grouped().stages(&scores, &xq, &w, Shared::Tiles).unwrap();
            let idx = s.idx.to_vec::<i32>().unwrap();
            assert_eq!(idx, routes.concat(), "{what}: idx");
            let st = verify_traffic::layer_stats(
                &idx,
                b as usize,
                d.topk as usize,
                ne as usize,
                Path::Grouped,
            )
            .unwrap();
            let c: Vec<u32> = st.counts.iter().map(|&(_, n)| n).collect();
            let items = [
                verify_traffic::grouped_items(&c, UP),
                verify_traffic::grouped_items(&c, DOWN),
            ];
            assert_eq!(items, [st.up, st.down], "{what}: items vs passes");
            let gpu: Vec<u64> = s
                .counts
                .to_vec::<i32>()
                .unwrap()
                .into_iter()
                .map(|v| v as u64)
                .collect();
            assert_eq!(gpu, items, "{what}: plan's counts vs the host's");
            checked += 1;
        }
    }
    assert_eq!(checked, 3 * ROWS.len());
}

/// [`grouped_matches_tiles_chosen_routes`] at the real expert count (384 experts, 3.6 GB of random weights).
#[test]
#[ignore = "check-long: 384 experts at the real per-rank shape (3.6 GB of random weights)"]
fn grouped_matches_tiles_chosen_routes_384() {
    chosen_routes(384, 43, &ROWS, 6_000_000_000);
}

/// The grouped dispatches' own outputs at B = 5 on the reduced dims: `plan` orders the routes by expert, ascending
/// within an expert; `up` writes the rows path's routed hq and `shared_up` the tiles' shared hqs bit for bit; `down`
/// rounds each route to bf16 (`shared_down`'s slot sum and shared down are checked through the output against the
/// tiles by the tests above).
#[test]
fn grouped_stages() {
    let _gpu = leo_mlx::test::gpu_lock();
    let d = reduced_dims();
    let k = VerifyFfnKernels::new(d.clone()).unwrap();
    let mut r = Rng::new(44);
    let wts = Weights::random(&d, &mut r);
    let w = wts.moe();
    let b = 5;
    let x = bf16(&r.f32s((b * d.dim) as usize, 2.0), &[b, d.dim]);
    let (scores, xq) = k.gate(&x, &w).unwrap();
    let s = k.grouped().stages(&scores, &xq, &w, Shared::Tiles).unwrap();
    let idx = s.idx.to_vec::<i32>().unwrap();
    let order = s.order.to_vec::<i32>().unwrap();
    let mut want: Vec<i32> = (0..b * d.topk).collect();
    want.sort_by_key(|&r| (idx[r as usize], r));
    assert_eq!(order, want, "plan order");
    let y = s.y.to_vec::<f32>().unwrap();
    assert!(
        y.iter().all(|&v| v == f32::from(half::bf16::from_f32(v))),
        "y not bf16-rounded"
    );
    let bitsf = |a: &Array| {
        a.to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    let rows = k.up(&scores, &xq, &w, b, false).unwrap();
    let tiles = k.up(&scores, &xq, &w, b, true).unwrap();
    assert!(bitsf(&s.hq) == bitsf(&rows.hq), "routed hq vs moe_up_nb");
    assert!(
        bitsf(&s.hqs) == bitsf(&tiles.hqs),
        "shared hqs vs moe_up_nb_mma"
    );
    assert_eq!(idx, rows.idx.to_vec::<i32>().unwrap(), "idx");
}

/// The row counts of the rows-arithmetic tests: a single stream's draft block (1..=5 rows) up to 8 streams of 5.
const DRAFT_ROWS: [i32; 20] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17, 20, 24, 25, 30, 32, 40,
];

/// The draft's MoE dims (`mtp.*.ffn`: 128 experts, top 3) at the per-rank shape.
fn draft_dims() -> FfnDims {
    FfnDims {
        n_experts: 128,
        topk: 3,
        ..reduced_dims()
    }
}

/// [`MoePath::GroupedRows`] against the rows kernels ([`MoePath::Rows`] on the same rows): bitwise output, the same
/// idx, a rerun the same bits.
fn check_grouped_rows(
    k: &VerifyFfnKernels,
    scores: &Array,
    xq: &Array,
    w: &MoeWeights,
    what: &str,
) -> Vec<u16> {
    let (got, got_idx) = k.moe_on(scores, xq, w, MoePath::GroupedRows).unwrap();
    let (want, want_idx) = k.moe_on(scores, xq, w, MoePath::Rows).unwrap();
    assert_eq!(
        got_idx.to_vec::<i32>().unwrap(),
        want_idx.to_vec::<i32>().unwrap(),
        "{what}: idx"
    );
    let (gb, wb) = (bits(&got), bits(&want));
    assert!(wb.iter().any(|&v| v & 0x7fff != 0), "{what}: all zero");
    let diff = gb.iter().zip(&wb).filter(|(a, b)| a != b).count();
    assert_eq!(diff, 0, "{what}: {diff} of {} outputs differ", wb.len());
    let (again, _) = k.moe_on(scores, xq, w, MoePath::GroupedRows).unwrap();
    assert!(bits(&again) == gb, "{what}: a rerun differs");
    gb
}

/// Keep 1–5 rows (each shared-expert group size), aligned and ragged multi-group
/// calls, both sides of the 16-row up-kernel switch and the maximum draft batch.
/// The long test takes every intermediate width too.
const ROWS_SAMPLE: &[i32] = &[1, 2, 3, 4, 5, 6, 16, 17, 40];

#[test]
fn grouped_rows_matches_rows() {
    grouped_rows(reduced_dims(), 52, ROWS_SAMPLE);
}

#[test]
fn grouped_rows_matches_rows_draft() {
    grouped_rows(draft_dims(), 51, ROWS_SAMPLE);
}

/// The grouped path with the shared expert on the rows kernels' arithmetic is bitwise the rows kernels with the same
/// idx, on the draft's dims (128 experts, top 3) and the reduced dims (16 experts, top 6: heavy sharing), from x
/// through the gate, for random rows and B identical rows; a row's bits are those of its own 1-row call (the rows
/// kernels' premise).
#[test]
#[ignore = "check-long: all grouped rows widths on both draft and reduced-model dimensions"]
fn grouped_rows_matches_rows_long() {
    grouped_rows(draft_dims(), 51, &DRAFT_ROWS);
    grouped_rows(reduced_dims(), 52, &DRAFT_ROWS);
}

fn grouped_rows(d: FfnDims, seed: u64, widths: &[i32]) {
    let _gpu = leo_mlx::test::gpu_lock();

    let k = VerifyFfnKernels::new(d.clone()).unwrap();
    let mut r = Rng::new(seed);
    let wts = Weights::random(&d, &mut r);
    let w = wts.moe();
    for &b in widths {
        let x = bf16(&r.f32s((b * d.dim) as usize, 2.0), &[b, d.dim]);
        let one = bf16(&r.f32s(d.dim as usize, 2.0), &[1, d.dim]);
        let same = ops::concatenate(&vec![&one; b as usize], 0).unwrap();
        for (what, x) in [("random", &x), ("same rows", &same)] {
            let what = format!("{} experts B {b} {what}", d.n_experts);
            let (scores, xq) = k.gate(x, &w).unwrap();
            let gb = check_grouped_rows(&k, &scores, &xq, &w, &what);
            let n = d.dim as usize;
            if what.ends_with("same rows") {
                assert!(
                    gb.chunks(n).all(|c| c == &gb[..n]),
                    "{what}: identical rows differ"
                );
            } else {
                // the last row alone
                let (s1, x1) = (
                    rows(&scores, d.n_experts, b - 1, b),
                    rows(&xq, d.dim, b - 1, b),
                );
                let (o1, _) = k.moe_on(&s1, &x1, &w, MoePath::Rows).unwrap();
                assert!(
                    bits(&o1)[..] == gb[(b as usize - 1) * n..],
                    "{what}: last row"
                );
            }
        }
    }
}

/// `plan`, `combine` and the shared expert's rows kernels read the row count from their inputs: at every count up to 40,
/// on the reduced and the draft's dims, the output and idx of n rows are those of n one-row calls of the rows kernels.
#[test]
fn grouped_rows_at_every_row_count() {
    const MAX: i32 = 40;
    let _gpu = leo_mlx::test::gpu_lock();
    let mut r = Rng::new(56);
    for d in [reduced_dims(), draft_dims()] {
        let k = VerifyFfnKernels::new(d.clone()).unwrap();
        let wts = Weights::random(&d, &mut r);
        let w = wts.moe();
        let x = bf16(&r.f32s((MAX * d.dim) as usize, 2.0), &[MAX, d.dim]);
        let (scores, xq) = k.gate(&x, &w).unwrap();
        let block = |r0: i32, r1: i32, path: MoePath| {
            let (o, i) = k
                .moe_on(
                    &rows(&scores, d.n_experts, r0, r1),
                    &rows(&xq, d.dim, r0, r1),
                    &w,
                    path,
                )
                .unwrap();
            (bits(&o), i.to_vec::<i32>().unwrap())
        };
        let (want, want_idx): (Vec<_>, Vec<_>) =
            (0..MAX).map(|b| block(b, b + 1, MoePath::Rows)).unzip();
        let (want, want_idx) = (want.concat(), want_idx.concat());
        for nb in 1..=MAX {
            let what = format!("{} experts, {nb} rows", d.n_experts);
            let (got, idx) = block(0, nb, MoePath::GroupedRows);
            assert_eq!(idx, want_idx[..(nb * d.topk) as usize], "{what}: idx");
            assert!(got == want[..(nb * d.dim) as usize], "{what}: outputs");
        }
    }
}

/// Chosen routes on the draft's 128 experts (gate scores injected, bias 0): every row on the same 3 experts, 2 hot
/// experts plus one random, and random routes; the rows-arithmetic grouped path is bitwise the rows kernels.
#[test]
fn grouped_rows_matches_rows_chosen_routes() {
    let _gpu = leo_mlx::test::gpu_lock();
    let d = draft_dims();
    let ne = d.n_experts;
    let k = VerifyFfnKernels::new(d.clone()).unwrap();
    let mut r = Rng::new(53);
    let wts = Weights::random(&d, &mut r);
    let zero_bias = Array::from_slice(&vec![0.0f32; ne as usize], &[ne]);
    let w = MoeWeights {
        gate_bias: &zero_bias,
        ..wts.moe()
    };
    let fill = |r: &mut Rng, first: &[i32]| -> Vec<i32> {
        let mut v = first.to_vec();
        while v.len() < 3 {
            let e = (r.next_u64() % ne as u64) as i32;
            if !v.contains(&e) {
                v.push(e);
            }
        }
        v
    };
    for b in DRAFT_ROWS {
        let same: Vec<Vec<i32>> = (0..b).map(|_| vec![90, 3, 17]).collect();
        let hot: Vec<Vec<i32>> = (0..b).map(|_| fill(&mut r, &[5, 1])).collect();
        let random: Vec<Vec<i32>> = (0..b).map(|_| fill(&mut r, &[])).collect();
        let xq = Array::from_slice(&r.f32s((b * d.dim) as usize, 1.0), &[b * d.dim]);
        for (what, routes) in [("same", &same), ("hot", &hot), ("random", &random)] {
            let what = format!("draft B {b} {what}");
            let scores = scores_for(routes, ne);
            let (_, idx) = k.moe_on(&scores, &xq, &w, MoePath::GroupedRows).unwrap();
            assert_eq!(idx.to_vec::<i32>().unwrap(), routes.concat(), "{what}: idx");
            check_grouped_rows(&k, &scores, &xq, &w, &what);
        }
    }
}

/// One-Mac timing of the draft's MoE on the rows kernels against the rows-arithmetic grouped path, at the draft's
/// per-rank dims with random weights, on routes injected from a pool of `pool` experts (a pass's routes meet about
/// a third of their count in distinct experts on real text), best of 7 over ten copies per evaluation; printed as
/// `MOE` lines.
#[test]
#[ignore = "check-long: one-Mac timing of the draft MoE paths"]
fn grouped_rows_timing() {
    use crate::kernels::dspark_draft::tests::time_ms;
    let _gpu = leo_mlx::test::gpu_lock();
    let d = draft_dims();
    let ne = d.n_experts;
    let k = VerifyFfnKernels::new(d.clone()).unwrap();
    let mut r = Rng::new(54);
    let wts = Weights::random(&d, &mut r);
    let zero_bias = Array::from_slice(&vec![0.0f32; ne as usize], &[ne]);
    let w = MoeWeights {
        gate_bias: &zero_bias,
        ..wts.moe()
    };
    for b in [5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 40] {
        let pool = b.clamp(3, ne);
        let routes: Vec<Vec<i32>> = (0..b)
            .map(|_| {
                let mut v = vec![];
                while v.len() < 3 {
                    let e = (r.next_u64() % pool as u64) as i32 * (ne / pool);
                    if !v.contains(&e) {
                        v.push(e);
                    }
                }
                v
            })
            .collect();
        let scores = scores_for(&routes, ne);
        let xq = Array::from_slice(&r.f32s((b * d.dim) as usize, 1.0), &[b * d.dim]);
        leo_mlx::eval(&[&scores, &xq]).unwrap();
        let t = |p: MoePath| {
            time_ms(7, || {
                (0..10)
                    .map(|_| k.moe_on(&scores, &xq, &w, p).unwrap().0)
                    .collect()
            }) / 10.0
        };
        let (rows_ms, grouped_ms) = (t(MoePath::Rows), t(MoePath::GroupedRows));
        eprintln!("MOE B={b}: rows {rows_ms:.3} ms, grouped rows {grouped_ms:.3} ms");
    }
}

/// `fp4_decode8_grouped` gives `fp4_decode8`'s bits for every packed word half: each 16-bit pattern once in the low
/// half and once in the high half.
#[test]
fn grouped_decode_matches_fp4_decode8() {
    let _gpu = leo_mlx::test::gpu_lock();
    const SRC: &str = "
    const uint i = thread_position_in_grid.x;
    float a[8], b[8];
    fp4_decode8(p[i], a);
    fp4_decode8_grouped(p[i], b);
    for (int j = 0; j < 8; ++j) { want[i * 8 + j] = a[j]; got[i * 8 + j] = b[j]; }
";
    let k = MetalKernel::new(
        "leo_moe_grouped_decode_test",
        &["p"],
        &["want", "got"],
        SRC,
        HEADER,
        true,
        false,
    )
    .unwrap();
    let n = 1i32 << 16;
    let p: Vec<u32> = (0..n as u32)
        .map(|i| i | ((i.wrapping_mul(40503) & 0xFFFF) << 16))
        .collect();
    let spec = Spec {
        inputs: vec![(vec![n], Dtype::U32)],
        template: vec![],
        grid: [u(n), 1, 1],
        threadgroup: [256, 1, 1],
        outputs: vec![(vec![n * 8], Dtype::F32), (vec![n * 8], Dtype::F32)],
    };
    let [want, got] = one(
        "decode",
        spec.call(&k, &[&Array::from_slice(&p, &[n])]).unwrap(),
    )
    .unwrap();
    let bitsf = |a: &Array| {
        a.to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    assert!(bitsf(&want) == bitsf(&got), "decode bits differ");
}

/// With the shared expert on the tensor unit the routed half keeps the tiles' bits at every row count it takes, and
/// `combine` adds the unrounded sums as it adds the tiles'. The outputs stay near the tiles', every row on its own.
#[test]
fn native_shared_expert_changes_only_its_half() {
    use crate::kernels::attn::tests::{REDUCED_TP2, bf, floats, rel_l2};
    let _gpu = leo_mlx::test::gpu_lock();
    let d = reduced_dims();
    let k = VerifyFfnKernels::new(d.clone()).unwrap();
    let native = NativeProj::new(REDUCED_TP2).unwrap();
    let mut r = Rng::new(58);
    let wts = Weights::random(&d, &mut r);
    let w = wts.moe();
    let (dim, topk) = (d.dim as usize, d.topk as usize);
    for nb in [1, 5, 9, 16, 17, 32] {
        let x = bf16(&r.f32s(nb as usize * dim, 0.05), &[nb, d.dim]);
        let (scores, xq) = k.gate(&x, &w).unwrap();
        let run = |on: SharedOn<'_>| k.grouped().stages(&scores, &xq, &w, on).unwrap();
        let (tiles, new) = (run(Shared::Tiles.into()), run(SharedOn::Native(&native)));
        for (what, a, b) in [
            ("hq", &new.hq, &tiles.hq),
            ("y", &new.y, &tiles.y),
            ("idx", &new.idx, &tiles.idx),
            ("order", &new.order, &tiles.order),
            ("counts", &new.counts, &tiles.counts),
        ] {
            let bytes = |a: &Array| ops::view(a, Dtype::U8).unwrap().to_vec::<u8>().unwrap();
            assert!(bytes(a) == bytes(b), "{nb} rows: {what}");
        }
        let (y, sd, out) = (floats(&new.y), floats(&new.sd), floats(&new.out));
        for (i, out) in out.iter().enumerate() {
            let (b, o) = (i / dim, i % dim);
            let routed = (0..topk).fold(0f32, |s, t| s + y[(b * topk + t) * dim + o]);
            let want = bf(routed + bf(sd[i]));
            assert_eq!(out.to_bits(), want.to_bits(), "{nb} rows: output {i}");
        }
        let today = floats(&tiles.out);
        for (b, (new, today)) in out.chunks(dim).zip(today.chunks(dim)).enumerate() {
            let e = rel_l2(new, today);
            assert!(e < 0.01, "{nb} rows, row {b}: rel L2 {e}");
        }
        let (moe, idx) = (k.moe_on(&scores, &xq, &w, MoeOn::Native(&native))).unwrap();
        assert_eq!(bits(&moe), bits(&new.out), "{nb} rows: moe_on");
        assert_eq!(
            idx.to_vec::<i32>().unwrap(),
            new.idx.to_vec::<i32>().unwrap()
        );
    }
}

/// The shared expert's `up` kernels, the tensor unit's too, take plan's `counts` as their last input (never read), which puts
/// a barrier between plan and them so that `up` runs beside them ([`shared_up_spec`]). This pins the edge in the kernel
/// definitions and in the spec: their last input is named `counts` and has the shape and dtype of plan's `counts` output.
#[test]
fn shared_up_waits_for_plan() {
    for def in [&SHARED_UP, &SHARED_UP_ROWS, &shared::UP] {
        assert_eq!(def.inputs.last(), Some(&"counts"), "{}", def.name);
    }
    assert_eq!(PLAN.outputs.last(), Some(&"counts"));
    let d = reduced_dims();
    let plan = plan_spec(&d, 8);
    for shared in [Shared::Tiles, Shared::Rows] {
        let s = shared_up_spec(&d, 8, shared);
        assert_eq!(s.inputs.last(), plan.outputs.last(), "{shared:?}");
    }
}
