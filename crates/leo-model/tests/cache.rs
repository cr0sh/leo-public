//! `Cache::new` from real configs and `Grown` appends against a host oracle.

use leo_mlx::{Array, Dtype};
use leo_model::cache::Grown;
use leo_model::fixtures::bundle;
use leo_model::{Cache, Config};

fn layout(a: &Array) -> (Dtype, Vec<i32>) {
    let mut s = a.shape();
    if s.len() == 3 {
        s[1] = 0; // row counts depend on the offset
    }
    (a.dtype(), s)
}

#[test]
fn new_matches_the_snapshot_layout() {
    let _g = leo_mlx::test::gpu_lock();
    let real = Config::from_dir(&leo_paths::model_meta()).unwrap();
    let reduced = Config::from_dir(&leo_paths::reduced_model()).unwrap();
    let reference =
        Cache::load_with(&bundle("refs").file("s3/prefill.safetensors"), &reduced).unwrap();
    for cfg in [&real, &reduced] {
        let c = Cache::new(cfg);
        assert_eq!(c.layers.len(), 40);
        for (l, (a, b)) in c.layers.iter().zip(&reference.layers).enumerate() {
            let ratio = match l {
                2 | 8 | 14 => 2,
                20 => 1,
                _ => 0,
            };
            assert_eq!(a.ratio, ratio);
            assert_eq!(a.offset, 0);
            for (s, (x, y)) in a.slots().iter().zip(b.slots().iter()).enumerate() {
                let want = if s == 6 {
                    (Dtype::I64, vec![1, 0])
                } else {
                    layout(y)
                };
                assert_eq!(layout(x), want, "layer {l} slot {s}");
                if s > 0 {
                    assert!(x.shape().contains(&0), "layer {l} slot {s} not empty");
                }
            }
        }
    }
}

/// A tiny deterministic generator (splitmix64).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> i32 {
        (self.next() % n) as i32
    }
}

const W: i32 = 6;

fn bytes(a: &Array) -> Vec<u8> {
    a.to_vec::<u8>().unwrap()
}

/// Random appends (1-64 rows, sometimes more), rewinds and truncations, checked after every step
/// against a host oracle; with `hold`, every 5th returned view is kept alive (blocking in-place
/// updates) and must still hold its values at the end.
fn growth(seed: u64, hold: bool) {
    let mut rng = Rng(seed);
    let mut g = Grown::new(Array::from_slice::<u8>(&[], &[1, 0, W]));
    let mut oracle: Vec<u8> = vec![];
    let mut held: Vec<(Array, Vec<u8>)> = vec![];
    for step in 0..300 {
        let rows = g.rows();
        assert_eq!(rows as usize * W as usize, oracle.len());
        match rng.below(10) {
            0 => {
                let len = rows - rng.below(rows as u64 + 1).min(5);
                g.truncate(len).unwrap();
                oracle.truncate((len * W) as usize);
            }
            k => {
                let n = match k {
                    1 => 65 + rng.below(200),
                    2 => 0,
                    _ => 1 + rng.below(64),
                };
                let start = if rng.below(4) == 0 {
                    rows - rng.below(rows as u64 + 1).min(3)
                } else {
                    rows
                };
                let vals: Vec<u8> = (0..n * W).map(|_| rng.next() as u8).collect();
                let v = g
                    .append(&Array::from_slice(&vals, &[1, n, W]), start)
                    .unwrap();
                oracle.truncate((start * W) as usize);
                oracle.extend(&vals);
                assert_eq!(bytes(&v), oracle, "step {step}: returned view");
                if hold && step % 5 == 0 {
                    held.push((v, oracle.clone()));
                }
            }
        }
        assert_eq!(bytes(g.view()), oracle, "step {step}");
    }
    for (i, (a, want)) in held.iter().enumerate() {
        assert_eq!(&bytes(a), want, "held view {i} changed");
    }
}

/// [`growth`] for each (seed, hold) of `runs`.
fn growth_runs(runs: &[(u64, bool)]) {
    let _g = leo_mlx::test::gpu_lock();
    for &(seed, hold) in runs {
        growth(seed, hold);
    }
}

/// Short, long and empty appends, rewinds and truncations against the oracle (300 random steps each hit every
/// kind), without held views (seed 0) and with them (seed 100: in-place updates blocked).
#[test]
fn growth_matches_oracle() {
    growth_runs(&[(0, false), (100, true)]);
}

/// Every seed.
#[test]
#[ignore = "check-long: more random seeds of the same append / rewind / truncate paths"]
fn growth_matches_oracle_all() {
    let runs: Vec<(u64, bool)> = (0..4).flat_map(|s| [(s, false), (s + 100, true)]).collect();
    growth_runs(&runs);
}

#[test]
fn growth_capacity_reuse() {
    let _g = leo_mlx::test::gpu_lock();
    // Appends of one row each: after the second one, both buffers exist and each append rewrites
    // only the rows the idle buffer misses. Clones and set() start new chains with equal values.
    let mut g = Grown::new(Array::from_slice::<u8>(&[], &[1, 0, W]));
    let mut oracle = vec![];
    for i in 0..40u8 {
        let row = [i; W as usize];
        g.append(&Array::from_slice(&row, &[1, 1, W]), i32::from(i))
            .unwrap();
        oracle.extend(row);
        if i == 20 {
            let c = g.clone();
            assert_eq!(bytes(c.view()), oracle);
        }
    }
    assert_eq!(bytes(g.view()), oracle);
    // growth._capacity(end, 1): end + max(4096, end / 16), rounded up to 256 rows.
    assert_eq!(g.capacity_rows(), Some(4352));
    g.set(g.view().clone());
    assert_eq!(g.capacity_rows(), None);
    // A long append (a prefill chunk) allocates an exact multiple of 256 rows.
    let long = vec![7u8; (300 * W) as usize];
    g.append(&Array::from_slice(&long, &[1, 300, W]), 40)
        .unwrap();
    assert_eq!(g.capacity_rows(), Some(512));
    oracle.extend(&long);
    assert_eq!(bytes(g.view()), oracle);
}
