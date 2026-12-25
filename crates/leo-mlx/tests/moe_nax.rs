//! leo_mlx::moe_nax against MLX's sorted gather_qmm: byte-identical outputs at the routed experts' real dims
//! (gate/up N 1152 K 5120, down N 5120 K 1152) on synthetic MXFP4 weights, for every plan and the tile-boundary
//! route counts of every tile height, and sparse counts (fewer than 4 routes per expert, where MLX itself leaves its
//! segmented kernel: [`segmented`]).

use half::bf16;
use leo_mlx::moe_nax::{MoeNax, Plan, Sched};
use leo_mlx::ops::{self, Quantized};
use leo_mlx::test::{gpu_lock, moe_nax_plans as plans};
use leo_mlx::{Array, Dtype, eval};

/// splitmix64: deterministic synthetic data.
struct Rng(u64);

impl Rng {
    const STEP: u64 = 0x9e37_79b9_7f4a_7c15;
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(Self::STEP);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1].
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 + 1.0) / (1u64 << 24) as f32
    }

    /// Standard normal (Box-Muller).
    fn normal(&mut self) -> f32 {
        let (a, b) = (self.unit(), self.unit());
        (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
    }

    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<bf16> {
        // Each Box-Muller draw consumes exactly two SplitMix steps. Jump directly to
        // each chunk's start so even the largest real weights keep the serial bit stream.
        let mut out = vec![bf16::ZERO; n];
        let chunk = n.div_ceil(24).max(256 * 1024);
        std::thread::scope(|scope| {
            for dst in out.chunks_mut(chunk) {
                let mut rng = Rng(self.0);
                self.0 = self
                    .0
                    .wrapping_add(Self::STEP.wrapping_mul(2 * dst.len() as u64));
                scope.spawn(move || {
                    for x in dst {
                        *x = bf16::from_f32(rng.normal() * scale);
                    }
                });
            }
        });
        out
    }
}

#[test]
fn chunked_draws_match_serial() {
    let mut rng = Rng(42);
    let mut serial = Rng(42);
    for x in rng.bf16s(512 * 1024 + 7, 0.05) {
        assert_eq!(
            x.to_bits(),
            bf16::from_f32(serial.normal() * 0.05).to_bits()
        );
    }
    assert_eq!(rng.next(), serial.next());
}

struct Weight {
    w: Array,
    s: Array,
}

impl Weight {
    /// MXFP4 experts `[e, n, k]` of normal * 0.05 weights.
    fn new(rng: &mut Rng, e: i32, n: i32, k: i32) -> Weight {
        let v = rng.bf16s((e * n * k) as usize, 0.05);
        let dense = Array::from_slice(&v, &[e, n, k]);
        let (w, s, _) = ops::quantize(&dense, 32, 4, "mxfp4").unwrap();
        eval(&[&w, &s]).unwrap();
        Weight { w, s }
    }

    fn q(&self) -> Quantized<'_> {
        Quantized {
            w: &self.w,
            scales: &self.s,
            biases: None,
            group_size: 32,
            bits: 4,
            mode: "mxfp4",
        }
    }
}

/// Asserts byte equality, naming the first differing element.
fn same(what: &str, got: &Array, want: &Array) {
    assert_eq!(got.shape(), want.shape(), "{what}: shape");
    let bytes = |a: &Array| {
        assert_eq!(a.dtype(), Dtype::BF16, "{what}: dtype");
        leo_mlx_sys::shim::array_to_bytes(a.as_ffi()).unwrap()
    };
    // Compare in bulk; only unpack individual bf16s for diagnostics.
    let (g, w) = (bytes(got), bytes(want));
    if g == w {
        return;
    }
    assert_eq!(g.len(), w.len(), "{what}: byte count");
    let (g, w) = (g.as_chunks::<2>().0, w.as_chunks::<2>().0);
    let bad = g.iter().zip(w).filter(|(a, b)| a != b).count();
    let i = g.iter().zip(w).position(|(a, b)| a != b).unwrap();
    panic!(
        "{what}: {bad} of {} elements differ; first at {i}: {:#06x} vs MLX {:#06x}",
        g.len(),
        u16::from_ne_bytes(g[i]),
        u16::from_ne_bytes(w[i])
    );
}

/// Sorted expert ids for per-expert route counts, and a route -> token map over `tokens` token rows.
fn routes(counts: &[i32], tokens: i32, rng: &mut Rng) -> (Array, Array) {
    let ids: Vec<u32> = counts
        .iter()
        .enumerate()
        .flat_map(|(e, &c)| std::iter::repeat_n(e as u32, c as usize))
        .collect();
    let map: Vec<u32> = (0..ids.len())
        .map(|_| (rng.next() % tokens as u64) as u32)
        .collect();
    let r = ids.len() as i32;
    (Array::from_slice(&ids, &[r]), Array::from_slice(&map, &[r]))
}

/// MLX's `gather_qmm(sorted_indices = true)` of the routed rows `a` [R, 1, K] on its segmented sorted kernel
/// (`gather_qmm_rhs`, the NAX kernel on an M5), which MLX takes only from 4 routes per expert (`B / E >= 4` in
/// `GatherQMM::eval_gpu`); below that it runs the per-route `gather_qmv`, which sums in another order. Every expert
/// gets 4 more routes (copies of route 0), so MLX takes the segmented kernel at any counts; their rows are dropped.
/// A row's output does not depend on the other rows of its expert.
fn segmented(a: &Array, w: &Weight, counts: &[i32]) -> Array {
    const EXTRA: i32 = 4;
    let (mut src, mut ids, mut keep) = (Vec::new(), Vec::new(), Vec::new());
    let mut route = 0u32;
    for (e, &c) in counts.iter().enumerate() {
        for _ in 0..c {
            keep.push(src.len() as u32);
            src.push(route);
            ids.push(e as u32);
            route += 1;
        }
        for _ in 0..EXTRA {
            src.push(0);
            ids.push(e as u32);
        }
    }
    let n = src.len() as i32;
    let padded = ops::take(a, &Array::from_slice(&src, &[n]), 0).unwrap();
    let ids = Array::from_slice(&ids, &[n]);
    let out = ops::gather_qmm(&padded, &w.q(), None, Some(&ids), true, true).unwrap();
    ops::take(&out, &Array::from_slice(&keep, &[keep.len() as i32]), 0).unwrap()
}

/// The routed experts' real dims: (K, N) of gate and up (down is [K, N] transposed).
const REAL: (i32, i32) = (5120, 1152);

/// Gate/up (token rows through the map) and down (the routed rows) against MLX's sorted gather_qmm ([`segmented`])
/// for each plan, at gate/up dims (K, N): gate and up [e, N, K], down [e, K, N].
fn check(counts: &[i32], tokens: i32, plans: &[Plan], seed: u64, (k, n): (i32, i32)) {
    let e = counts.len() as i32;
    let mut rng = Rng(seed);
    let (w1, w3, w2) = (
        Weight::new(&mut rng, e, n, k),
        Weight::new(&mut rng, e, n, k),
        Weight::new(&mut rng, e, k, n),
    );
    let (ids, map) = routes(counts, tokens, &mut rng);
    let r = ids.shape()[0];
    let x = Array::from_slice(&rng.bf16s((tokens * k) as usize, 1.0), &[tokens, 1, k]);
    let y = Array::from_slice(&rng.bf16s((r * n) as usize, 1.0), &[r, 1, n]);
    let rows = ops::take(&x, &map, 0).unwrap();
    let mlx = |a: &Array, w: &Weight| segmented(a, w, counts);
    let (g_ref, u_ref, d_ref) = (mlx(&rows, &w1), mlx(&rows, &w3), mlx(&y, &w2));
    eval(&[&g_ref, &u_ref, &d_ref]).unwrap();

    let nax = MoeNax::new().unwrap();
    for &p in plans {
        let t0 = std::time::Instant::now();
        let rt = nax.routing(&ids, e, p).unwrap();
        let (g, u) = nax.gate_up(&rt, &x, &map, &w1.q(), &w3.q()).unwrap();
        let d = nax.down(&rt, &y, &w2.q()).unwrap();
        eval(&[&g, &u, &d]).unwrap();
        let first = t0.elapsed();
        let what = format!("{} K {k} N {n} counts {counts:?}", p.describe());
        same(&format!("gate {what}"), &g, &g_ref);
        same(&format!("up {what}"), &u, &u_ref);
        same(&format!("down {what}"), &d, &d_ref);
        // Deterministic: a second run gives the same bytes.
        let (g2, u2) = nax.gate_up(&rt, &x, &map, &w1.q(), &w3.q()).unwrap();
        let d2 = nax.down(&rt, &y, &w2.q()).unwrap();
        same(&format!("gate rerun {what}"), &g2, &g);
        same(&format!("up rerun {what}"), &u2, &u);
        same(&format!("down rerun {what}"), &d2, &d);
        eprintln!("{}: first call (with compiles) {first:?}", p.describe());
    }
}

/// The weight decode, value by value: one-hot rows read back every fp4 code at every e8m0 scale byte the decode
/// takes (1 to 240, one per weight row), at each of a group's 32 columns, for every plan's loader split.
#[test]
fn decodes_every_code_and_scale() {
    let _g = gpu_lock();
    const K: i32 = 128;
    const N: i32 = 256;
    // code (column + column / 16) % 16: every code in both halves of a word
    let words: Vec<u32> = (0..N * K / 8)
        .map(|i| {
            let word = (i % (K / 8)) as u32;
            (0..8).fold(0, |w, j| w | ((word * 8 + j + word / 2) % 16) << (4 * j))
        })
        .collect();
    let scales: Vec<u8> = (0..N * K / 32)
        .map(|i| (i / (K / 32)).clamp(1, 240) as u8)
        .collect();
    let w = Weight {
        w: Array::from_slice(&words, &[1, N, K / 8]),
        s: Array::from_slice(&scales, &[1, N, K / 32]),
    };
    let hot: Vec<bf16> = (0..K * K)
        .map(|i| bf16::from_f32(f32::from(u8::from(i / K == i % K))))
        .collect();
    let y = Array::from_slice(&hot, &[K, 1, K]);
    let ids = Array::from_slice(&vec![0u32; K as usize], &[K]);
    let want = segmented(&y, &w, &[K]);
    let nax = MoeNax::new().unwrap();
    for p in plans() {
        let rt = nax.routing(&ids, 1, p).unwrap();
        let got = nax.down(&rt, &y, &w.q()).unwrap();
        same(&format!("decode {}", p.describe()), &got, &want);
    }
}

/// Tile boundaries of every height (counts 1 .. 129 around 16, 32, 64, 96, 128), an empty expert, a hot expert,
/// R not a multiple of 8, fewer tokens than routes.
#[test]
fn matches_mlx_tile_boundaries() {
    let _g = gpu_lock();
    let counts = [1, 15, 0, 17, 33, 63, 65, 95, 97, 127, 129, 0, 300, 2, 31, 7];
    check(&counts, 211, &plans(), 0x4c48, REAL);
}

/// Sparse counts (a short prompt's routes over many experts: mostly 0 to 3 routes per expert, every tile partial),
/// with fewer tokens than routes, for every plan.
#[test]
fn matches_mlx_sparse() {
    let _g = gpu_lock();
    let counts = [
        1, 0, 2, 1, 0, 0, 3, 1, 0, 1, 2, 0, 1, 0, 1, 1, 0, 0, 2, 1, 0, 1, 0, 1,
    ];
    check(&counts, 4, &plans(), 0x5350, REAL);
}

#[test]
fn matches_mlx_uniform() {
    check_distribution(&[64; 24], 7);
}

#[test]
fn matches_mlx_hot() {
    let mut hot = [3; 24];
    hot[5] = 700;
    hot[0] = 0;
    check_distribution(&hot, 8);
}

/// One plan per schedule family: the boundary test covers every plan.
fn check_distribution(counts: &[i32; 24], seed: u64) {
    let _g = gpu_lock();
    let r: i32 = counts.iter().sum();
    check(
        counts,
        r / 6,
        &[
            Plan::pick(r, 24, 5120, 2304),
            Plan {
                sched: Sched::Db,
                bm: 96,
                bk: 64,
                gx: 32,
                pad: 0,
            },
            Plan {
                sched: Sched::Staged,
                bm: 96,
                bk: 64,
                gx: 32,
                pad: 0,
            },
            Plan {
                sched: Sched::Seg,
                bm: 128,
                bk: 128,
                gx: 32,
                pad: 8192,
            },
        ],
        seed,
        REAL,
    );
}

/// Odd and single K steps of the double-buffered schedules (the staged K loop runs two steps per turn, so an odd
/// count leaves one: gate/up K 192 = 3 x 64, 320 = 5, 64 = 1, 5056 = 79; down K 64, 192, 320 and 1088 = 17), and
/// runs of 16, 32 and 48 routes (a 64- or 96-row tile with whole 16-row simdgroups left without rows), for every
/// plan.
#[test]
fn matches_mlx_odd_k_steps() {
    let _g = gpu_lock();
    let counts = [16, 32, 48, 0, 5, 70];
    for (kn, seed) in [
        ((192, 64), 0x6b31),
        ((320, 192), 0x6b32),
        ((64, 320), 0x6b33),
        ((5056, 1088), 0x6b34),
    ] {
        check(&counts, 40, &plans(), seed, kn);
    }
}

/// The pick below 96 routes per expert (every prefill chunk of the real model: 64-row staged tiles) gives the bytes
/// of the db plans it replaced (64- and 96-row tiles), on counts shaped like a real chunk's: one hot expert, one
/// mid-size run, many short runs, an empty expert and a single route.
#[test]
fn pick_matches_former_db_picks() {
    let _g = gpu_lock();
    const K: i32 = 5120;
    const N: i32 = 1152;
    let mut counts = [5i32; 48];
    counts[3] = 900;
    counts[10] = 0;
    counts[20] = 130;
    counts[30] = 1;
    let e = counts.len() as i32;
    let r: i32 = counts.iter().sum();
    let pick = Plan::pick(r, e, K, 2 * N);
    assert_eq!((pick.sched, pick.bm, pick.gx), (Sched::Staged, 64, 32));
    let mut rng = Rng(0x7069);
    let (w1, w3, w2) = (
        Weight::new(&mut rng, e, N, K),
        Weight::new(&mut rng, e, N, K),
        Weight::new(&mut rng, e, K, N),
    );
    let tokens = r / 6;
    let (ids, map) = routes(&counts, tokens, &mut rng);
    let x = Array::from_slice(&rng.bf16s((tokens * K) as usize, 1.0), &[tokens, 1, K]);
    let y = Array::from_slice(&rng.bf16s((r * N) as usize, 1.0), &[r, 1, N]);
    let nax = MoeNax::new().unwrap();
    let run = |p: Plan| {
        let rt = nax.routing(&ids, e, p).unwrap();
        let (g, u) = nax.gate_up(&rt, &x, &map, &w1.q(), &w3.q()).unwrap();
        let d = nax.down(&rt, &y, &w2.q()).unwrap();
        eval(&[&g, &u, &d]).unwrap();
        (g, u, d)
    };
    let (g, u, d) = run(pick);
    for bm in [64, 96] {
        let db = Plan {
            sched: Sched::Db,
            bm,
            bk: 64,
            gx: 32,
            pad: 0,
        };
        let (g0, u0, d0) = run(db);
        let what = db.describe();
        same(&format!("gate, pick vs {what}"), &g, &g0);
        same(&format!("up, pick vs {what}"), &u, &u0);
        same(&format!("down, pick vs {what}"), &d, &d0);
    }
}

#[test]
fn rejects_bad_inputs() {
    let _g = gpu_lock();
    let nax = MoeNax::new().unwrap();
    let ids = Array::from_slice(&[0u32, 0, 1], &[3]);
    let p = Plan::pick(3, 2, 5120, 2304);
    assert!(nax.routing(&ids, 2, p).is_err(), "fewer than 8 routes");
    let ids = Array::from_slice(&[0i32; 8], &[8]);
    assert!(nax.routing(&ids, 2, p).is_err(), "i32 ids");
    let ids = Array::from_slice(&[0u32; 8], &[8]);
    let bad = Plan {
        sched: Sched::Db,
        bm: 64,
        bk: 128,
        gx: 0,
        pad: 0,
    };
    let rt = nax.routing(&ids, 1, bad).unwrap();
    let y = ops::zeros(&[8, 1, 64], Dtype::BF16).unwrap();
    let w = ops::zeros(&[1, 64, 64], Dtype::BF16).unwrap();
    let (wq, s, _) = ops::quantize(&w, 32, 4, "mxfp4").unwrap();
    let q = Quantized {
        w: &wq,
        scales: &s,
        biases: None,
        group_size: 32,
        bits: 4,
        mode: "mxfp4",
    };
    assert!(nax.down(&rt, &y, &q).is_err(), "db with 128-deep K steps");
}
