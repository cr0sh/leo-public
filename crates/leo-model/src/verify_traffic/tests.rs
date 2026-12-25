//! The accounting on chosen routes (CPU only) and the capture's state machine on host arrays (no GPU work).

use super::*;

/// The path of a call of `rows` rows off the tensor unit.
fn path_of(rows: usize, mma: bool) -> Path {
    MoeOn::from(MoePath::of(rows as i32, mma)).into()
}

/// 5 rows of topk 3 over experts 0..5 with multiplicities e0 1, e1 2, e2 3, e3 4, e4 5.
const CAP_EDGES: [i32; 15] = [4, 3, 2, 4, 3, 2, 4, 3, 1, 4, 3, 1, 4, 2, 0];

#[test]
fn cap_edges() {
    let g = layer_stats(&CAP_EDGES, 5, 3, 8, Path::Grouped).unwrap();
    assert_eq!(g.counts, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]);
    assert_eq!((g.slots, g.unique, g.up, g.down), (15, 5, 9, 6));
    assert_eq!(g.shared, 1);
    // prefix after each row: [4,3,2] x2 opens 3 items each way, [4,3,1] opens e4/e3's second up item and e1, the
    // second [4,3,1] nothing, [4,2,0] e4's third up and second down item, e2's second up item and e0
    assert_eq!(g.prefix_unique, [3, 3, 4, 4, 5]);
    assert_eq!(g.prefix_up, [3, 3, 6, 6, 9]);
    assert_eq!(g.prefix_down, [3, 3, 4, 4, 6]);
    let counts: Vec<u32> = g.counts.iter().map(|&(_, c)| c).collect();
    assert_eq!(grouped_items(&counts, UP_ROUTES), 9);
    assert_eq!(grouped_items(&counts, DOWN_ROUTES), 6);
    for path in [Path::Rows, Path::Tiles] {
        let r = layer_stats(&CAP_EDGES, 5, 3, 8, path).unwrap();
        assert_eq!(
            (r.slots, r.unique, r.up, r.down, r.shared),
            (15, 5, 15, 15, 1)
        );
        assert_eq!(r.prefix_up, [3, 6, 9, 12, 15]);
        assert_eq!(r.prefix_unique, g.prefix_unique);
    }
}

#[test]
fn disjoint_shared_and_partial_routes() {
    let (topk, ne) = (6, 384);
    // disjoint: every route its own expert; one pass per route on every path
    let disjoint: Vec<i32> = (0..10 * topk as i32).collect();
    let s = layer_stats(&disjoint, 10, topk, ne, Path::Grouped).unwrap();
    assert_eq!((s.slots, s.unique, s.up, s.down), (60, 60, 60, 60));
    // all shared: N rows on the same 6 experts
    for n in [1usize, 2, 3, 4, 5, 8, 9, 16, 17, 32] {
        let same: Vec<i32> = (0..n).flat_map(|_| [9, 3, 60, 0, 17, 42]).collect();
        let s = layer_stats(&same, n, topk, ne, Path::Grouped).unwrap();
        let (up, down) = (6 * n.div_ceil(2) as u64, 6 * n.div_ceil(4) as u64);
        assert_eq!(
            (s.slots, s.unique, s.up, s.down),
            (6 * n as u64, 6, up, down),
            "N {n}"
        );
        assert_eq!(s.shared, n.div_ceil(SHARED_ROWS) as u64, "N {n}");
        let t = layer_stats(&same, n, topk, ne, Path::Tiles).unwrap();
        assert_eq!(
            (t.up, t.down, t.unique, t.shared),
            (6 * n as u64, 6 * n as u64, 6, 1)
        );
    }
    // partial: 5 hot experts shared by 4 rows, plus one own expert each
    let partial: Vec<i32> = (0..4).flat_map(|r| [5, 1, 7, 2, 11, 100 + r]).collect();
    let s = layer_stats(&partial, 4, topk, ne, Path::Grouped).unwrap();
    assert_eq!((s.slots, s.unique, s.up, s.down), (24, 9, 5 * 2 + 4, 5 + 4));
    assert_eq!(s.prefix_unique, [6, 7, 8, 9]);
    assert_eq!(s.prefix_up, [6, 7, 13, 14]);
    assert_eq!(s.prefix_down, [6, 7, 8, 9]);
}

#[test]
fn rejects_bad_routes() {
    assert!(
        layer_stats(&[0, 1, 2], 1, 2, 8, Path::Rows).is_err(),
        "length"
    );
    assert!(layer_stats(&[], 0, 2, 8, Path::Rows).is_err(), "no rows");
    assert!(
        layer_stats(&[0, 8], 1, 2, 8, Path::Rows).is_err(),
        "id past the experts"
    );
    assert!(
        layer_stats(&[-1, 2], 1, 2, 8, Path::Grouped).is_err(),
        "negative id"
    );
    layer_stats(&[0, 7], 1, 2, 8, Path::Grouped).unwrap();
}

/// A ragged call's routes split at its stream boundaries: a block's prefix at the end of its first streams is the
/// stats of a block of those streams alone (same path), and the block totals are not the sum of its streams'.
#[test]
fn stream_prefix_deltas() {
    let (topk, ne) = (3, 32);
    // streams of R 2, 3, 4 (N 9: the grouped path)
    let widths = [2usize, 3, 4];
    let ids: Vec<i32> = (0..9)
        .flat_map(|r: i32| [r % 4, 4 + (r % 3), 8 + r])
        .collect();
    let all = layer_stats(&ids, 9, topk, ne, path_of(9, true)).unwrap();
    assert_eq!(path_of(9, true), Path::Grouped);
    let mut end = 0;
    for w in widths {
        end += w;
        let part = layer_stats(&ids[..end * topk], end, topk, ne, Path::Grouped).unwrap();
        assert_eq!(all.prefix_unique[end - 1], part.unique, "rows {end}");
        assert_eq!(all.prefix_up[end - 1], part.up, "rows {end}");
        assert_eq!(all.prefix_down[end - 1], part.down, "rows {end}");
    }
    let alone: u64 = widths
        .iter()
        .scan(0, |at, &w| {
            let s = layer_stats(
                &ids[*at * topk..(*at + w) * topk],
                w,
                topk,
                ne,
                Path::Grouped,
            );
            *at += w;
            Some(s.unwrap().up)
        })
        .sum();
    assert!(
        all.up < alone,
        "shared experts across streams: {} vs {alone}",
        all.up
    );
}

/// The dispatch's thresholds: per-slot rows / tiles below their band's [`GROUPED_ROWS_ROWS`] / [`GROUPED_ROWS_TILES`],
/// the band's grouped path from it; the shared expert one pass per block on rows and tiles, per 16 rows on the grouped
/// path and per 2 on the grouped path with the rows arithmetic; the cap of a call's blocks.
#[test]
fn path_thresholds() {
    assert_eq!(
        (
            GROUPED_ROWS_ROWS,
            GROUPED_ROWS_TILES,
            SHARED_ROWS,
            SHARED_ROWS_ROWS,
            UP_ROUTES,
            DOWN_ROUTES
        ),
        (3, 3, 16, 2, 2, 4)
    );
    for n in 1..=32 {
        let rows = if n >= 3 {
            Path::GroupedRows
        } else {
            Path::Rows
        };
        let tiles = if n >= 3 { Path::Grouped } else { Path::Tiles };
        assert_eq!(path_of(n, false), rows, "{n}");
        assert_eq!(path_of(n, true), tiles, "{n}");
    }
    let ids = |n: usize| vec![0i32; n];
    for (n, shared) in [(9, 1), (16, 1), (17, 2), (32, 2)] {
        let s = layer_stats(&ids(n), n, 1, 4, Path::Grouped).unwrap();
        assert_eq!(s.shared, shared, "N {n}");
        let native = layer_stats(&ids(n), n, 1, 4, Path::GroupedNative).unwrap();
        assert_eq!(native, LayerStats { shared: 1, ..s }, "N {n}");
    }
    for (n, shared) in [(3, 2), (4, 2), (5, 3), (8, 4), (9, 5)] {
        let s = layer_stats(&ids(n), n, 1, 4, Path::GroupedRows).unwrap();
        assert_eq!(s.shared, shared, "N {n}");
        let g = layer_stats(&ids(n), n, 1, 4, Path::Grouped).unwrap();
        assert_eq!((s.up, s.down, s.unique), (g.up, g.down, g.unique), "N {n}");
    }
    // a call's blocks (the cycle's packing): 9 streams of R 2 -> 8 + 1; R 5 x 6 + R 3 x 3 capped to 32 + 3
    assert_eq!(crate::dspark::verify_blocks(&[2; 9]), [8, 1]);
    assert_eq!(
        crate::dspark::verify_blocks(&[5, 5, 4, 4, 4, 4, 3, 3, 3]),
        [8, 1]
    );
    assert_eq!(crate::dspark::verify_blocks(&[17, 16, 5]), [1, 2]);
}

/// The byte anchors of the shipped TP2 layout (dim 5120, 1152 expert neurons per rank, 384 experts).
#[test]
fn byte_anchors() {
    let d = MoeDims {
        layers: 43,
        n_experts: 384,
        topk: 6,
        dim: 5120,
        inter: 1152,
    };
    let b = PassBytes::of_dims(&d);
    assert_eq!(b.down_item, 3_133_440);
    assert_eq!(b.up_item, 6_266_880);
    assert_eq!(b.expert(), 9_400_320);
    assert_eq!(b.shared_down, 6_082_560);
    assert_eq!(b.shared_up, 2 * 6_082_560);
    assert_eq!(b.router, 3_932_160);
    // `probe moe`'s expert_bytes formula: (routed w1 + w3 + w2, shared)
    let (dim, inter) = (5120u64, 1152u64);
    assert_eq!(b.expert(), 3 * dim * inter / 2 + 3 * dim * inter / 32);
    assert_eq!(
        b.shared_up + b.shared_down,
        3 * dim * inter + 3 * dim * inter / 32
    );
}

/// The capture's state machine on host arrays: off records nothing; a closed block is read only when the cycle read
/// one of its streams; a failed build and a block never read are counted; a take drains.
#[test]
fn capture_lifecycle() {
    let slot = |slot, width| StreamSlot {
        slot,
        width,
        uncapped: width + 1,
        context: Some(100),
        sampled: true,
    };
    let idx = |v: &[i32]| Array::from_slice(v, &[v.len() as i32]);
    std::thread::spawn(move || {
        // off: nothing arms
        assert!(!enabled() && !armed());
        close(true);
        read(|_| true);
        assert_eq!(take_verify_traffic(), CallRoutes::default());

        set_verify_traffic(true);
        open(0, vec![slot(0, 2), slot(2, 1)]);
        assert!(armed());
        record(0, Path::Grouped, &idx(&[1, 2, 3, 4, 5, 6]));
        record(1, Path::Grouped, &idx(&[6, 5, 4, 3, 2, 1]));
        close(true);
        assert!(!armed());
        open(1, vec![slot(3, 4)]);
        record(0, Path::GroupedRows, &idx(&[0; 8]));
        close(false);
        open(2, vec![slot(4, 9)]);
        record(0, Path::Grouped, &idx(&[0; 18]));
        close(true);
        read(|b| b == 0);
        let call = take_verify_traffic();
        assert_eq!(call.failed, 1);
        assert_eq!(call.unread, 1);
        assert_eq!(call.blocks.len(), 1);
        let b = &call.blocks[0];
        assert_eq!((b.block, b.rows), (0, 3));
        assert_eq!(b.streams, [slot(0, 2), slot(2, 1)]);
        assert_eq!(b.layers.len(), 2);
        assert_eq!(
            b.layers[1],
            LayerRoutes {
                layer: 1,
                path: Path::Grouped,
                ids: vec![6, 5, 4, 3, 2, 1]
            }
        );
        // an open block a failed call left is counted at the take; the next take is empty
        open(0, vec![slot(0, 2)]);
        let call = take_verify_traffic();
        assert_eq!((call.failed, call.unread, call.blocks.len()), (1, 0, 0));
        assert!(!armed());
        assert_eq!(take_verify_traffic(), CallRoutes::default());
        // off drops what is held
        open(0, vec![slot(0, 2)]);
        close(true);
        set_verify_traffic(false);
        assert!(!enabled() && !armed());
        assert_eq!(take_verify_traffic(), CallRoutes::default());
    })
    .join()
    .unwrap();
}
