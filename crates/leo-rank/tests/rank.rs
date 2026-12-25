//! The rank helpers on the GPU, one Mac: `GpuLogits` against a host computation, and `same_on_ranks` with the
//! Identity collective.

use leo_engine::{Hello, Logits};
use leo_mlx::{Array, eval};
use leo_rank::rank::{EOS_BIAS, GpuLogits, exit_code, line_up, line_up_digest, same_on_ranks};
use leo_tp::Identity;

/// Deterministic logits with a tie at the maximum (indices 5 and 9) and EOS (index 3) a clear winner but for
/// the bias.
fn logits() -> Vec<f32> {
    let mut v: Vec<f32> = (0..64)
        .map(|i| ((i * 37) % 23) as f32 * 0.25 - 2.0)
        .collect();
    v[5] = 7.5;
    v[9] = 7.5;
    v[3] = 50.0;
    v
}

fn host_lse(v: &[f32]) -> f64 {
    let m = v.iter().copied().fold(f32::MIN, f32::max) as f64;
    m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
}

#[test]
fn greedy_and_logprobs() {
    let _g = leo_mlx::test::gpu_lock();
    let v = logits();
    let l = GpuLogits(Array::from_slice(&v, &[v.len() as i32]));
    let lse = host_lse(&v);

    let (t, lp) = l.greedy().unwrap();
    assert_eq!(t, 3);
    assert!((lp as f64 - (50.0 - lse)).abs() < 1e-5, "{lp}");

    // EOS biased: 50 - 100 loses; the first index of the tied maximum wins; the logprob is unbiased.
    let (t, lp) = l.greedy_eos_biased_lazy(3).unwrap().read().unwrap();
    assert_eq!(t, 5);
    assert!((lp as f64 - (7.5 - lse)).abs() < 1e-5, "{lp}");
    assert_eq!(EOS_BIAS, -100.0);

    // logprob_of is lazy and equals greedy's logprob bit for bit.
    let a = l.logprob_of(5).unwrap();
    eval(&[&a]).unwrap();
    assert_eq!(a.to_vec::<f32>().unwrap()[0].to_bits(), lp.to_bits());

    // A bias that leaves EOS on top still picks it.
    let mut w = v.clone();
    w[3] = 200.0;
    let l2 = GpuLogits(Array::from_slice(&w, &[w.len() as i32]));
    let (t, _) = l2.greedy_eos_biased_lazy(3).unwrap().read().unwrap();
    assert_eq!(t, 3);

    assert!(l.greedy_eos_biased_lazy(64).is_err());
    assert!(GpuLogits(Array::from_slice(&v, &[8, 8])).greedy().is_err());
}

/// `GpuLogits::sample_lazy`: a tiny top_p is the argmax (first index on ties), its logprob the greedy one; any
/// uniform draws a token in the vocabulary, also from non-finite logits, whose read then fails.
#[test]
fn gpu_sampled_pick() {
    let _gpu = leo_mlx::test::gpu_lock();
    let v = logits();
    let mut tied = v.clone();
    tied[3] = 0.0;
    for (w, want) in [(&v, 3), (&tied, 5)] {
        let l = GpuLogits(Array::from_slice(w, &[w.len() as i32]));
        let greedy = l.greedy().unwrap();
        assert_eq!(greedy.0, want);
        for u in [0.0, 0.5, 1.0 - 1.0 / (1u32 << 24) as f32] {
            let s = l.sample_lazy(1.0, 1e-6, u).unwrap().read().unwrap();
            assert_eq!(s.0, want, "u {u}");
            assert_eq!(s.1.to_bits(), greedy.1.to_bits(), "u {u}");
            let (t, _) = l.sample_lazy(0.8, 1.0, u).unwrap().read().unwrap();
            assert!((t as usize) < w.len());
        }
    }
    let mut bad = v.clone();
    bad[4] = f32::NAN;
    let b = GpuLogits(Array::from_slice(&bad, &[bad.len() as i32]));
    let pick = b.sample_lazy(1.0, 0.9, 0.5).unwrap();
    eval(&[&pick.token]).unwrap();
    assert!((pick.token.to_vec::<u32>().unwrap()[0] as usize) < bad.len());
    let e = pick.read().unwrap_err();
    assert!(format!("{e:#}").contains("non-finite"), "{e:#}");
}

#[test]
fn same_on_ranks_with_identity() {
    let _g = leo_mlx::test::gpu_lock();
    let d: [u8; 32] = std::array::from_fn(|i| i as u8 * 7 + 1);
    // One rank: always the same.
    assert!(same_on_ranks(&Identity::new(0, 1), d).unwrap());
    // Two ranks under Identity: the peer's row is zeros, so only an all-zero digest agrees.
    assert!(!same_on_ranks(&Identity::new(0, 2), d).unwrap());
    assert!(!same_on_ranks(&Identity::new(1, 2), d).unwrap());
    assert!(same_on_ranks(&Identity::new(1, 2), [0; 32]).unwrap());
}

#[test]
fn refused_maps_to_exit_7() {
    let e = anyhow::Error::new(leo_weights::Refused("x".into())).context("open");
    assert_eq!(exit_code(&e), 7);
    assert_eq!(exit_code(&anyhow::anyhow!("other")), 1);
}

/// Two ranks of a fake collective: `all_gather` returns this rank's row and the peer's, in rank order.
struct Pair {
    rank: usize,
    peer: Vec<i32>,
}

impl leo_tp::Collective for Pair {
    fn rank(&self) -> usize {
        self.rank
    }
    fn size(&self) -> usize {
        2
    }
    fn sum_partial(&self, _: &Array) -> anyhow::Result<Array> {
        unreachable!()
    }
    fn all_sum(&self, _: &Array) -> anyhow::Result<Array> {
        unreachable!()
    }
    fn all_gather(&self, x: &Array) -> anyhow::Result<Array> {
        let mine = x.to_vec::<i32>()?;
        let rows = if self.rank == 0 {
            [mine, self.peer.clone()].concat()
        } else {
            [self.peer.clone(), mine].concat()
        };
        Ok(Array::from_slice(&rows, &[2, 8]))
    }
    fn window(&self) -> leo_tp::WindowCtx {
        unreachable!()
    }
    fn check(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

fn row(h: &Hello) -> Vec<i32> {
    line_up_digest(h)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| i32::from_le_bytes(*w))
        .collect()
}

#[test]
fn line_up_refuses_another_hello() {
    let _g = leo_mlx::test::gpu_lock();
    let target = [7; 32];
    let mine = Hello::new([3; 32], target, "build");
    let up = |rank, peer: &Hello| {
        line_up(
            &Pair {
                rank,
                peer: row(peer),
            },
            &mine,
        )
        .unwrap()
    };
    for rank in 0..2 {
        assert!(up(rank, &mine));
        for (field, peer) in [
            ("config", Hello::new([4; 32], target, "build")),
            ("layout", Hello::new([3; 32], [8; 32], "build")),
            ("build", Hello::new([3; 32], target, "another build")),
        ] {
            assert!(!up(rank, &peer), "rank {rank}: mismatched {field}");
        }
    }
}
