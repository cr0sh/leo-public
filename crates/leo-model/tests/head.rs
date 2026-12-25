//! Head kernel: bit-identical halves, host f64 reference (GPU).

use leo_mlx::ops::{astype, concatenate, slice};
use leo_mlx::test::gpu_lock;
use leo_mlx::{Array, Dtype, eval};
use leo_model::head::{final_norm, half_logits, join, project};
use leo_tp::Identity;

const N: i32 = 8192;
const K: i32 = 5120;

struct Lcg(u64);
impl Lcg {
    /// Uniform in [-1, 1).
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn random(rng: &mut Lcg, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.next()).collect()
}

fn setup() -> (Array, Array, Vec<f32>, Vec<f32>) {
    let mut rng = Lcg(7);
    let w = random(&mut rng, (N * K) as usize);
    let x = random(&mut rng, K as usize);
    let w_bf = astype(&Array::from_slice(&w, &[N, K]), Dtype::BF16).unwrap();
    // The bf16-rounded values, as the kernel sees them.
    let w_back = astype(&w_bf, Dtype::F32).unwrap().to_vec::<f32>().unwrap();
    (Array::from_slice(&x, &[K]), w_bf, w_back, x)
}

#[test]
fn halves_joined_are_bit_identical_to_full() {
    let _g = gpu_lock();
    let (x, w, _, _) = setup();
    let full = half_logits(&x, &w).unwrap();
    let h = N / 2;
    let w0 = slice(&w, &[0, 0], &[h, K], &[1, 1]).unwrap();
    let w1 = slice(&w, &[h, 0], &[N, K], &[1, 1]).unwrap();
    let y0 = half_logits(&x, &w0).unwrap();
    let y1 = half_logits(&x, &w1).unwrap();
    let g = concatenate(
        &[
            &leo_mlx::ops::reshape(&y0, &[1, h]).unwrap(),
            &leo_mlx::ops::reshape(&y1, &[1, h]).unwrap(),
        ],
        0,
    )
    .unwrap();
    let joined = join(&g, N).unwrap();
    eval(&[&full, &joined]).unwrap();
    assert_eq!(joined.shape(), vec![N]);
    let a = full.to_vec::<f32>().unwrap();
    let b = joined.to_vec::<f32>().unwrap();
    let ab: Vec<u32> = a.iter().map(|v| v.to_bits()).collect();
    let bb: Vec<u32> = b.iter().map(|v| v.to_bits()).collect();
    assert_eq!(ab, bb);
}

#[test]
fn matches_host_f64_reference() {
    let _g = gpu_lock();
    let (x, w, w_back, xs) = setup();
    let y = half_logits(&x, &w).unwrap().to_vec::<f32>().unwrap();
    let mut worst = 0f64;
    for r in 0..N as usize {
        let row = &w_back[r * K as usize..(r + 1) * K as usize];
        let want: f64 = row
            .iter()
            .zip(&xs)
            .map(|(a, b)| *a as f64 * *b as f64)
            .sum();
        let abs_sum: f64 = row
            .iter()
            .zip(&xs)
            .map(|(a, b)| (*a as f64 * *b as f64).abs())
            .sum();
        // f32 accumulation: error scales with the sum of magnitudes, not the (cancelling) result.
        worst = worst.max((y[r] as f64 - want).abs() / abs_sum);
    }
    assert!(worst < 1e-5, "worst relative error {worst}");
}

#[test]
fn rejects_bad_shapes() {
    let _g = gpu_lock();
    let x = Array::from_slice(&[0f32; 6], &[6]);
    let w = astype(&Array::from_slice(&[0f32; 12], &[2, 6]), Dtype::BF16).unwrap();
    assert!(half_logits(&x, &w).is_err());
    assert!(join(&Array::from_slice(&[0f32; 6], &[2, 3]), 7).is_err());
}

/// bf16 round to nearest even of an f32, as f32 (host side, independent of MLX).
fn bf16_round(v: f32) -> f32 {
    let b = v.to_bits();
    let r = b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(r)
}

fn bf16(v: &[f32], shape: &[i32]) -> Array {
    astype(&Array::from_slice(v, shape), Dtype::BF16).unwrap()
}

fn f32s(a: &Array) -> Vec<f32> {
    astype(a, Dtype::F32).unwrap().to_vec::<f32>().unwrap()
}

/// oMLX's `norm(hc_pre(h, pre))` in host f32: the pre-mix rounded to bf16, then `x * rsqrt(mean(x * x) + eps) * w`
/// rounded to bf16 once. Returns the bf16 values as f32.
fn host_final_norm(h: &[f32], pre: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let dim = w.len();
    let x: Vec<f32> = (0..dim)
        .map(|j| bf16_round((0..pre.len()).map(|k| h[k * dim + j] * pre[k]).sum()))
        .collect();
    let ms = (x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / dim as f64) as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter()
        .zip(w)
        .map(|(v, w)| bf16_round(v * inv * w))
        .collect()
}

/// Elements whose bf16 bits differ. Exact equality is not required: the host sums and `1 / sqrt` can differ from
/// MLX's reduction order and `rsqrt` in the last f32 bit, which flips a bf16 rounding rarely.
fn bf16_diffs(got: &[f32], want: &[f32]) -> usize {
    got.iter()
        .zip(want)
        .filter(|(g, w)| {
            assert!(
                (**g - **w).abs() <= w.abs() * 2f32.powi(-7),
                "{g} vs {w}: more than one ulp"
            );
            g.to_bits() != w.to_bits()
        })
        .count()
}

#[test]
fn final_norm_matches_host_reference() {
    let _g = gpu_lock();
    let (hc, dim) = (4usize, 256usize);
    let mut rng = Lcg(11);
    let h: Vec<f32> = random(&mut rng, hc * dim)
        .into_iter()
        .map(bf16_round)
        .collect();
    let pre = vec![0.7f32, -0.3, 1.1, 0.05];
    let w: Vec<f32> = random(&mut rng, dim)
        .into_iter()
        .map(|v| bf16_round(v + 1.5))
        .collect();
    let got = final_norm(
        &bf16(&h, &[hc as i32, dim as i32]),
        &Array::from_slice(&pre, &[hc as i32]),
        &bf16(&w, &[dim as i32]),
        1e-6,
    )
    .unwrap();
    assert_eq!(got.dtype(), Dtype::BF16);
    assert_eq!(got.shape(), vec![dim as i32]);
    let diffs = bf16_diffs(&f32s(&got), &host_final_norm(&h, &pre, &w, 1e-6));
    assert!(
        diffs <= 1,
        "{diffs} of {dim} elements differ from the f32 reference"
    );
}

#[test]
fn project_with_identity_places_this_ranks_half() {
    let _g = gpu_lock();
    let (n, k) = (4096, 512);
    let mut rng = Lcg(5);
    let w = bf16(&random(&mut rng, (n * k) as usize), &[n, k]);
    let x = bf16(&random(&mut rng, k as usize), &[k]);
    let y = half_logits(&astype(&x, Dtype::F32).unwrap(), &w).unwrap();
    for rank in 0..2usize {
        let comm = Identity::new(rank, 2);
        let got = project(&x, &w, &comm).unwrap();
        assert_eq!(got.shape(), vec![2 * n]);
        let (got, y) = (got.to_vec::<f32>().unwrap(), y.to_vec::<f32>().unwrap());
        let n = n as usize;
        // Rank r's half sits at [r * n, (r + 1) * n); the other half is Identity's zeros.
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let (own, rest) = if rank == 0 {
            (&got[..n], &got[n..])
        } else {
            (&got[n..], &got[..n])
        };
        assert_eq!(bits(own), bits(&y));
        assert!(rest.iter().all(|v| *v == 0.0));
    }
}

/// Final norm and head of a real-shape head: the reduced model's `norm.weight` and `head.weight` rows.
#[test]
fn reduced_model_head_matches_host_reference() {
    let _g = gpu_lock();
    use leo_weights::WeightSource;
    let t = leo_model::fixtures::Weights::reduced().unwrap();
    let norm = &t.get("language_model.norm.weight").unwrap();
    let head = &t.get("language_model.head.weight").unwrap();
    let (vocab, dim) = (head.shape()[0], head.shape()[1]);
    assert_eq!(norm.shape(), vec![dim]);
    let half = vocab / 2;
    let mut rng = Lcg(3);
    let (hc, d) = (4usize, dim as usize);
    let h: Vec<f32> = random(&mut rng, hc * d)
        .into_iter()
        .map(bf16_round)
        .collect();
    let pre = vec![0.5f32, 0.25, -0.5, 1.0];
    let eps = 1e-6f32;
    let x = final_norm(
        &bf16(&h, &[hc as i32, dim]),
        &Array::from_slice(&pre, &[hc as i32]),
        norm,
        eps,
    )
    .unwrap();
    let rank = 1usize;
    let rows = slice(
        head,
        &[rank as i32 * half, 0],
        &[(rank as i32 + 1) * half, dim],
        &[1, 1],
    )
    .unwrap();
    let got = project(&x, &rows, &Identity::new(rank, 2))
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(got.len(), vocab as usize);
    let xs = f32s(&x);
    let diffs = bf16_diffs(&xs, &host_final_norm(&h, &pre, &f32s(norm), eps));
    assert!(
        diffs <= 1,
        "{diffs} of {d} elements differ from the f32 reference"
    );
    let sample = slice(
        head,
        &[rank as i32 * half, 0],
        &[rank as i32 * half + 256, dim],
        &[1, 1],
    )
    .unwrap();
    let ws = f32s(&sample);
    for r in 0..256usize {
        let want: f64 = (0..d).map(|j| ws[r * d + j] as f64 * xs[j] as f64).sum();
        let mag: f64 = (0..d)
            .map(|j| (ws[r * d + j] as f64 * xs[j] as f64).abs())
            .sum();
        let g = got[rank * half as usize + r] as f64;
        assert!(
            (g - want).abs() <= 1e-5 * mag + 1e-30,
            "row {r}: {g} vs {want}"
        );
    }
    assert!(got[..half as usize].iter().all(|v| *v == 0.0));
}
