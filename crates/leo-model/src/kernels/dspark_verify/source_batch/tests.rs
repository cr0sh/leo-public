//! The kernels of `kernels/leo/verify_batch/` against what each of them replaces, stream by stream and byte for byte:
//! the MLX ops and census kernels of the source layers (the helpers of the one-stream kernels' tests),
//! `CompressedParts::concat`, and the tile top-k of the candidate blocks with its merges. Whole blocks are compared in
//! `dspark::verify::index::batch_tests`.

use leo_mlx::test::gpu_lock;

use super::super::attn::CompressedParts;
use super::super::source::PER_READ;
use super::super::source::tests::{
    D, DIM, DIMS, EPS, N, bf16_rows, cast, cat, cut, each_linear, edge_rows, f32s, mlx_key,
    mlx_row, rope,
};
use super::*;
use crate::decode::index::{expand_candidates, valid_sorted};
use crate::dspark::verify::tests::{assert_bits, raw};
use crate::kernels::attn::tests::{Rng, bf16_array};
use crate::kernels::index::{IndexKernels, TileSelect};

/// A packed compressed row and a packed index key.
const KV_ROW: i32 = D / 2 + D / 16;
const KEY_ROW: i32 = N / 2 + N / 32;
/// Keys per candidate block.
const BLOCK: i32 = 8;

fn kernels() -> SourceBatch {
    SourceBatch::new(DIMS, EPS).unwrap()
}

fn below(rng: &mut Rng, n: i32) -> i32 {
    rng.below(n as u64) as i32
}

/// `rows` rows of `width` random bytes [1, rows, width].
fn bytes(rng: &mut Rng, rows: i32, width: i32) -> Array {
    let v: Vec<u8> = (0..rows * width).map(|_| rng.below(256) as u8).collect();
    Array::from_slice(&v, &[1, rows, width])
}

// ---- the projections ----

/// `n` rows over `b` streams, each with one at least.
fn split(rng: &mut Rng, n: usize, b: usize) -> Vec<usize> {
    let mut rows = vec![1; b];
    for _ in b..n {
        rows[rng.below(b as u64) as usize] += 1;
    }
    rows
}

/// Rows of projections and their pending rows, with MLX's product of each row alone.
struct Projections {
    k: SourceBatch,
    x: Array,
    weights: [Array; 2],
    /// Per weight the rows' products in f32, and in bf16.
    want: [Vec<u8>; 2],
    want16: [Vec<u8>; 2],
    /// Each stream's pending row (kv, gate).
    pending: Vec<(Array, Array)>,
}

impl Projections {
    fn new(rng: &mut Rng, rows: i32, special: bool) -> Self {
        let mut weight = |special| match special {
            true => bf16_rows(rng, 0, &[D, DIM], true),
            false => bf16_array(&rng.uniforms((D * DIM) as usize, 0.05), &[D, DIM]),
        };
        let weights = [weight(false), weight(special)];
        let x = bf16_rows(rng, 0, &[rows, DIM], special);
        let x32 = cast(&x, Dtype::F32);
        let want = [0, 1].map(|i| raw(&each_linear(&x32, &cast(&weights[i], Dtype::F32))));
        let want16 = [0, 1].map(|i| raw(&each_linear(&x, &weights[i])));
        let mut row = |i| f32s(&edge_rows(rng, i, 1, D, special), &[1, 1, D]);
        let pending = (0..STREAMS).map(|i| (row(i), row(i + 5))).collect();
        Self {
            k: kernels(),
            x,
            weights,
            want,
            want16,
            pending,
        }
    }

    /// The first rows as streams of `rows` rows, stream i with its pending row where bit i of `mask` is set, `per` rows
    /// per read (None: the shipped choice): the streams' rollback states.
    fn check(&self, rows: &[usize], mask: usize, per: Option<i32>) {
        let n: usize = rows.iter().sum();
        let what = format!("streams of {rows:?} rows, pending {mask:#b}, {per:?} per read");
        let x = ops::slice(&self.x, &[0, 0], &[n as i32, DIM], &[1, 1]).unwrap();
        let per = per.unwrap_or(per_read(n as i32));
        let has = |i: usize| mask >> i & 1 == 1;
        let streams: Vec<StreamRows> = rows
            .iter()
            .enumerate()
            .map(|(i, &rows)| StreamRows {
                pending: has(i).then(|| (&self.pending[i].0, &self.pending[i].1)),
                rows,
            })
            .collect();
        let [wkv, wgate] = &self.weights;
        let (kv, gate) = self
            .k
            .project_by(per, &x, wkv, Some(wgate), &streams)
            .unwrap();
        let (mut want_kv, mut want_gate) = (Vec::new(), Vec::new());
        let (mut first, row) = (0, 4 * D as usize);
        for (i, &r) in rows.iter().enumerate() {
            if has(i) {
                want_kv.extend(raw(&self.pending[i].0));
                want_gate.extend(raw(&self.pending[i].1));
            }
            let own = first * row..(first + r) * row;
            want_kv.extend(&self.want[0][own.clone()]);
            want_gate.extend(&self.want[1][own]);
            first += r;
        }
        assert_eq!(kv.shape()[1] as usize * row, want_kv.len(), "{what}");
        assert!(raw(&kv) == want_kv, "{what}: kv");
        assert!(raw(&gate.unwrap()) == want_gate, "{what}: gate");
    }

    /// The first `n` rows at ratio 1, on either weight.
    fn check_plain(&self, rows: &[usize], per: i32) {
        let n: usize = rows.iter().sum();
        let x = ops::slice(&self.x, &[0, 0], &[n as i32, DIM], &[1, 1]).unwrap();
        let streams: Vec<StreamRows> = rows
            .iter()
            .map(|&rows| StreamRows {
                pending: None,
                rows,
            })
            .collect();
        for (w, want) in self.weights.iter().zip(&self.want16) {
            let (kv, gate) = self.k.project_by(per, &x, w, None, &streams).unwrap();
            assert!(gate.is_none());
            let want = &want[..n * 2 * D as usize];
            assert!(raw(&kv) == want, "bf16, {rows:?} rows, {per} per read");
        }
    }

    /// Every count of rows to 32 over one to eight streams, some with a pending row.
    fn every_count(&self, rng: &mut Rng) {
        for n in 1..=32 {
            for b in [1, 2, 3, 5, 8] {
                if b <= n {
                    let rows = split(rng, n, b);
                    self.check(&rows, rng.below(1 << b) as usize, None);
                }
            }
            let rows = split(rng, n, n.min(1 + n % STREAMS));
            for per in PER_READ {
                self.check(&rows, 0b1010_0101 >> (n % 3), Some(per));
                self.check_plain(&rows, per);
            }
        }
    }
}

#[test]
fn projections_are_mlxs() {
    let _g = gpu_lock();
    let mut rng = Rng(0x5a17_0101);
    Projections::new(&mut rng, 32, false).every_count(&mut rng);
}

#[test]
fn projections_with_infinities_and_nans_are_mlxs() {
    let _g = gpu_lock();
    let mut rng = Rng(0x5a17_0102);
    Projections::new(&mut rng, 32, true).every_count(&mut rng);
}

/// Every mix of streams with and without a pending row.
#[test]
fn projections_with_every_mix_of_pending_rows() {
    let _g = gpu_lock();
    let p = Projections::new(&mut Rng(0x5a17_0103), 11, false);
    for mask in 0..1 << STREAMS {
        p.check(&[1, 2, 1, 1, 3, 1, 1, 1], mask, None);
    }
}

// ---- the compressed rows and the index keys ----

/// One stream of an append: its groups, its rows of the projections before them (another stream's or its own), its
/// slots' rows and those that the next buffers miss.
struct Append {
    groups: i32,
    skip: i32,
    slots: [(Array, Range<i32>); 2],
}

impl Append {
    fn slot(&self, i: usize) -> Slot<'_> {
        Slot {
            view: &self.slots[i].0,
            missing: self.slots[i].1.clone(),
            groups: self.groups as usize,
        }
    }
}

/// `row` and `key` for streams that complete `groups` groups, against the separate steps of each stream alone.
fn appends_match(
    k: &SourceBatch,
    census: &IndexKernels,
    rng: &mut Rng,
    round: usize,
    groups: &[i32],
    special: bool,
) {
    let streams: Vec<Append> = groups
        .iter()
        .map(|&groups| {
            // a stream without a group appends nothing
            let mut slot = |width| {
                let held = 1 + below(rng, 9);
                let end = below(rng, held + 1);
                let start = if groups > 0 { below(rng, end + 1) } else { end };
                (bytes(rng, held, width), start..end)
            };
            let slots = [slot(KV_ROW), slot(KEY_ROW)];
            Append {
                groups,
                skip: below(rng, 3),
                slots,
            }
        })
        .collect();
    let weight = |rng: &mut Rng, shape: &[i32], scale| {
        let n = shape.iter().product::<i32>() as usize;
        bf16_array(&rng.uniforms(n, scale), shape)
    };
    let (w, k_norm) = (weight(rng, &[D], 2.0), weight(rng, &[N], 2.0));
    let wk = match round % 3 {
        2 => bf16_rows(rng, round / 3, &[N, D], special),
        _ => weight(rng, &[N, D], 0.1),
    };
    let e: i32 = groups.iter().sum();
    let (cos, sin) = rope(round, e);
    for ratio in [1, 2] {
        let what = format!("round {round}, ratio {ratio}, {groups:?} groups");
        // each group's first row, with rows between the streams that no group takes
        let (mut first, mut n) = (Vec::new(), 0);
        for s in &streams {
            n += s.skip;
            first.extend((0..s.groups).map(|g| n + g * ratio));
            n += s.groups * ratio;
        }
        let (kv, gate) = if ratio == 1 {
            (bf16_rows(rng, round, &[1, n, D], special), None)
        } else {
            let kv = f32s(&edge_rows(rng, round, n, D, special), &[1, n, D]);
            let gate = match round % 3 {
                2 => edge_rows(rng, round / 3 + 1, n, D, special),
                _ => rng.uniforms((n * D) as usize, 4.0),
            };
            (kv, Some(f32s(&gate, &[1, n, D])))
        };
        let slots: Vec<Slot> = streams.iter().map(|s| s.slot(0)).collect();
        let (latent, rows) = k
            .row(&kv, gate.as_ref(), &first, &w, (&cos, &sin), &slots)
            .unwrap();
        let slots: Vec<Slot> = streams.iter().map(|s| s.slot(1)).collect();
        let keys = k.key(&latent, &wk, &k_norm, (&cos, &sin), &slots).unwrap();
        let mut at = 0;
        for (i, s) in streams.iter().enumerate() {
            let what = format!("{what}, stream {i}");
            if s.groups == 0 {
                assert!(rows[i].is_none() && keys[i].is_none(), "{what}");
                continue;
            }
            let own = first[at as usize];
            let own = |a: &Array| cut(a, own, own + s.groups * ratio);
            let turn = |a: &Array| {
                let end = [at + s.groups, a.shape()[1]];
                ops::slice(a, &[at, 0], &end, &[1, 1]).unwrap()
            };
            let r = (&turn(&cos), &turn(&sin));
            let gate = gate.as_ref().map(own);
            let (want, packed) = mlx_row(census, None, &own(&kv), gate.as_ref(), &w, r);
            let mine = cut(&latent, at, at + s.groups);
            assert_bits(&format!("{what}: latents"), &mine, &want);
            let packed_keys = mlx_key(census, &want, &wk, &k_norm, r);
            let updates = [(&rows[i], packed), (&keys[i], packed_keys)];
            for ((got, new), (view, missing)) in updates.into_iter().zip(&s.slots) {
                let old = cut(view, missing.start, missing.end);
                let want = if missing.is_empty() {
                    new
                } else {
                    cat(&[&old, &new], 1)
                };
                let what = format!("{what}: rows of {} bytes", view.shape()[2]);
                assert_bits(&what, got.as_ref().unwrap(), &want);
            }
            at += s.groups;
        }
    }
}

fn appends(rounds: usize, special: bool) {
    let _g = gpu_lock();
    let (k, census) = (kernels(), IndexKernels::new().unwrap());
    let mut rng = Rng(0x5a17_0104);
    let layouts: [&[i32]; 7] = [
        &[1],
        &[0, 1],
        &[2, 0, 1],
        &[1; 8],
        &[1, 0, 2, 1, 0, 3, 1, 1],
        &[16, 16],
        &[0, 0, 0, 0, 0, 0, 0, 2],
    ];
    for round in 0..rounds {
        for groups in layouts {
            appends_match(&k, &census, &mut rng, round, groups, special);
        }
    }
}

#[test]
fn appends_are_each_streams() {
    appends(9, false);
}

#[test]
fn appends_with_infinities_and_nans_are_each_streams() {
    appends(9, true);
}

/// More missing rows than a threadgroup of the key kernel copies, up to the most an append leaves.
#[test]
fn long_updates_are_copied_whole() {
    let _g = gpu_lock();
    let k = kernels();
    let mut rng = Rng(0x5a17_0105);
    let mut views = |width| [64, 31, 33, 1].map(|n| bytes(&mut rng, n, width));
    let (kv_views, key_views) = (views(KV_ROW), views(KEY_ROW));
    fn slots(views: &[Array]) -> Vec<Slot<'_>> {
        let slot = |view: &'_ Array| 0..view.shape()[1];
        views
            .iter()
            .map(|view| Slot {
                view,
                missing: slot(view),
                groups: 1,
            })
            .collect()
    }
    let copied = |views: &[Array], updates: &[Option<Array>]| {
        for (view, update) in views.iter().zip(updates) {
            let (n, update) = (view.shape()[1], update.as_ref().unwrap());
            assert_eq!(update.shape()[1], n + 1);
            assert_bits(&format!("{n} missing rows"), &cut(update, 0, n), view);
        }
    };
    let kv = bf16_rows(&mut rng, 0, &[1, 4, D], false);
    let ones = |shape: &[i32]| ops::ones(shape, Dtype::BF16).unwrap();
    let (cos, sin) = rope(0, 4);
    let r = (&cos, &sin);
    let first = [0, 1, 2, 3];
    let (latent, rows) = k
        .row(&kv, None, &first, &ones(&[D]), r, &slots(&kv_views))
        .unwrap();
    copied(&kv_views, &rows);
    let (wk, w) = (ones(&[N, D]), ones(&[N]));
    let keys = k.key(&latent, &wk, &w, r, &slots(&key_views)).unwrap();
    copied(&key_views, &keys);
}

// ---- the gather ----

/// The selected rows of two to eight streams are `CompressedParts::concat`'s, with ids past either end of a slot and
/// slots of one row to many.
#[test]
fn gather_is_the_parts_joined() {
    let _g = gpu_lock();
    let k = kernels();
    let mut rng = Rng(0x5a17_0106);
    for (c, layout) in [
        (512, vec![(700, 3), (513, 1), (3000, 4), (512, 2)]),
        (512, vec![(600, 16), (900, 16)]),
        (
            7,
            vec![
                (1, 1),
                (2, 2),
                (40, 1),
                (3, 1),
                (9, 5),
                (1, 1),
                (8, 1),
                (5, 2),
            ],
        ),
        (1, vec![(4, 1), (4, 1)]),
    ] {
        let what = format!("{c} ids, (slot rows, rows) {layout:?}");
        let slots: Vec<Array> = layout
            .iter()
            .map(|&(n, _)| bytes(&mut rng, n, KV_ROW))
            .collect();
        let ids: Vec<Array> = layout
            .iter()
            .map(|&(n, rows)| {
                let v: Vec<i32> = (0..rows * c)
                    .map(|_| match rng.below(12) {
                        0 => -1,
                        1 => n + below(&mut rng, 3),
                        2 => i32::MAX,
                        3 => i32::MIN,
                        4 => n - 1,
                        _ => below(&mut rng, n),
                    })
                    .collect();
                Array::from_slice(&v, &[1, rows, c])
            })
            .collect();
        let parts: Vec<CompressedParts> = layout
            .iter()
            .zip(slots.iter().zip(&ids))
            .map(|(&(_, rows), (slot, ids))| {
                CompressedParts::block(slot, ids, rows as usize).unwrap()
            })
            .collect();
        let want = CompressedParts::concat(&parts.iter().collect::<Vec<_>>()).unwrap();
        let streams: Vec<(&Array, usize)> = slots
            .iter()
            .zip(&layout)
            .map(|(slot, &(_, rows))| (slot, rows as usize))
            .collect();
        let joined = cat(&ids.iter().collect::<Vec<_>>(), 1);
        let (pooled, ci) = k.gather(&joined, &streams).unwrap();
        let got = CompressedParts::joined(pooled, ci).unwrap();
        assert_eq!(got.layout(), want.layout(), "{what}");
        assert_bits(&format!("{what}: indices"), got.indices(), want.indices());
        let rows = [&got, &want].map(|p| p.pooled().expect("rows"));
        assert_bits(&format!("{what}: rows"), rows[0], rows[1]);
    }
}

// ---- the candidate blocks ----

/// How a row's scores are made.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Random,
    /// Four values: ties everywhere, also across the tiles and runs of the merges.
    Ties,
    Equal,
    /// The newest block is the worst, and only its rule keeps it.
    Falling,
    /// The newest block is the best.
    Rising,
    /// Few blocks have a finite score.
    Sparse,
    /// Zeros of either sign, subnormal and huge values, infinities, NaNs.
    Special,
}

const KINDS: [Kind; 7] = [
    Kind::Random,
    Kind::Ties,
    Kind::Equal,
    Kind::Falling,
    Kind::Rising,
    Kind::Sparse,
    Kind::Special,
];

/// One stream's rows of scores [1, rows, width]: the last row sees every key, each earlier one those of its position.
struct Scored {
    width: i32,
    rows: i32,
    start: i32,
    scores: Vec<f32>,
}

impl Scored {
    fn new(rng: &mut Rng, width: i32, rows: i32, ratio: i32, kind: Kind) -> Self {
        let start = (width * ratio + ratio - 1 - rows).max(0);
        let mut scores = Vec::with_capacity((rows * width) as usize);
        for r in 0..rows {
            let visible = (start + r + 1) / ratio;
            scores.extend((0..width).map(|i| {
                let u = rng.below(1 << 20) as f32 / 1024.0 - 512.0;
                match kind {
                    _ if i >= visible => f32::NEG_INFINITY,
                    Kind::Random => u,
                    Kind::Ties => (rng.below(4) as f32) - 2.0,
                    Kind::Equal => -3.5,
                    Kind::Falling => -(i as f32),
                    Kind::Rising => i as f32,
                    Kind::Sparse if rng.below(97) > 0 => f32::NEG_INFINITY,
                    Kind::Sparse => u,
                    Kind::Special => match rng.below(64) {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => 3e38,
                        3..8 => 0.0,
                        8..13 => -0.0,
                        13..18 => 1e-40,
                        18..23 => -1e-40,
                        _ => f32::NEG_INFINITY,
                    },
                }
            }));
        }
        Self {
            width,
            rows,
            start,
            scores,
        }
    }

    fn array(&self) -> Array {
        Array::from_slice(&self.scores, &[1, self.rows, self.width])
    }
}

/// The candidate rows of the streams together against each stream's tile top-k (with its merges), sort and expansion.
fn candidates_match(what: &str, streams: &[Scored], ratio: i32, count: i32) {
    let (k, census) = (kernels(), IndexKernels::new().unwrap());
    let widest = streams.iter().map(|s| s.width).max().unwrap();
    let (mut scores, mut positions) = (Vec::new(), Vec::new());
    for s in streams {
        for row in s.scores.chunks(s.width as usize) {
            scores.extend(row);
            scores.extend(vec![f32::NEG_INFINITY; (widest - s.width) as usize]);
        }
        positions.extend(s.start..s.start + s.rows);
    }
    let n = positions.len() as i32;
    let scores = Array::from_slice(&scores, &[1, n, widest]);
    let got = k
        .candidates(&census.select, &scores, &positions, ratio, BLOCK, count)
        .unwrap();
    let blocks = |width: i32| count.min((width + BLOCK - 1) / BLOCK);
    let columns = blocks(widest) * BLOCK;
    assert_eq!(got.shape(), [1, n, columns], "{what}");
    let mut first = 0;
    for (i, s) in streams.iter().enumerate() {
        let what = format!("{what}, stream {i} of {} rows of {} keys", s.rows, s.width);
        let own = blocks(s.width);
        let latest = Some((s.start, ratio));
        let sel = TileSelect {
            count: own,
            block: BLOCK,
            offset: 0,
            latest,
        };
        let (values, ids) = census.tile_topk.call(&s.array(), &sel).unwrap();
        let want = expand_candidates(&valid_sorted(&values, &ids).unwrap(), BLOCK).unwrap();
        let part = |from: i32, to: i32| {
            ops::slice(&got, &[0, first, from], &[1, first + s.rows, to], &[1; 3]).unwrap()
        };
        assert_bits(&what, &part(columns - own * BLOCK, columns), &want);
        let before = part(0, columns - own * BLOCK).to_vec::<i32>().unwrap();
        assert!(before.iter().all(|&id| id == -1), "{what}: before its own");
        first += s.rows;
    }
}

/// Every kind of scores for streams of these (width, rows) in one call. The caller holds the GPU turn.
fn every_kind(layout: &[(i32, i32)], ratio: i32, count: i32) {
    let mut rng = Rng(0x5a17_0107);
    for kind in KINDS {
        let streams: Vec<Scored> = layout
            .iter()
            .map(|&(width, rows)| Scored::new(&mut rng, width, rows, ratio, kind))
            .collect();
        candidates_match(&format!("{kind:?}"), &streams, ratio, count);
    }
}

/// The blocks a candidate row keeps.
const KEEP: i32 = 2048;

/// Fewer blocks than a row keeps, with whole and partial last blocks and rows that see no key yet.
#[test]
fn candidates_of_fewer_blocks_than_kept() {
    let _g = gpu_lock();
    let layout = [(1, 3), (8, 1), (9, 2), (1023, 4), (2050, 2), (16_379, 3)];
    every_kind(&layout, 1, KEEP);
    every_kind(&layout, 2, KEEP);
}

/// As many blocks as a row keeps, one more, and streams beside them that have fewer.
#[test]
fn candidates_at_the_blocks_kept() {
    let _g = gpu_lock();
    every_kind(&[(KEEP * 8, 2), (KEEP * 8 - 5, 1)], 1, KEEP);
    every_kind(&[(KEEP * 8 + 1, 3), (KEEP * 8, 1), (1500, 2)], 1, KEEP);
}

/// One tile, two and three of them, whose winners the tile top-k merges, beside short streams.
#[test]
fn candidates_past_one_tile() {
    let _g = gpu_lock();
    let tile = 4096 * 8;
    every_kind(&[(tile, 2), (tile + 3, 1), (1030, 1)], 1, KEEP);
    every_kind(
        &[(2 * tile + 1001, 2), (KEEP * 8 + 8, 1), (40_000, 3)],
        1,
        KEEP,
    );
}

/// Tiles of 1,024 blocks, merged four runs at a time.
#[test]
fn candidates_over_many_small_tiles() {
    let _g = gpu_lock();
    every_kind(&[(80_005, 2), (8192, 2), (8193, 2), (300, 1)], 1, 64);
}
