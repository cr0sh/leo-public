//! Decode hyper-connection stage: the attention sublayer's mixing (the reference runtime's fused
//! `decode_block`, fold = True) and the carry from the attention stage to the ffn stage.

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, ops};
use leo_tp::WindowCtx;

pub(crate) use crate::kernels::hc::{AttnIn, AttnInWeights, HcKernels};

/// mixfold `mix_partial` + `attn_in` for one token: h [hc, dim] bf16 and pre [hc] f32 (the layer's input
/// state), hc_attn_fn [mix, hc·dim] f32. want_xn: compress_ratio of the layer > 0.
pub(crate) fn attn_mix(
    k: &HcKernels,
    h: &Array,
    pre: &Array,
    hc_attn_fn: &Array,
    w: &AttnInWeights,
    want_xn: bool,
) -> Result<AttnIn> {
    let (partial, xpre) = k.mix_partial_attn(h, hc_attn_fn, pre)?;
    k.attn_in(&partial, &xpre, w, want_xn)
}

/// A sublayer's mixing coefficients, split as fused.py does (`coef[:hc], coef[hc:2hc], coef[2hc:]`).
pub(crate) struct Coef {
    /// [hc] f32: the next mixing's pre_in.
    pub pre: Array,
    /// [hc] f32
    pub post: Array,
    /// [hc·hc] f32
    pub comb: Array,
}

/// Splits coef [(2 + hc)·hc] f32 into (pre, post, comb).
pub(crate) fn split_coef(coef: &Array, hc: usize) -> Result<Coef> {
    let hc = i32::try_from(hc)?;
    let n = (2 + hc) * hc;
    ensure!(
        coef.shape() == [n],
        "split_coef: coef is {:?}, not [{n}]",
        coef.shape()
    );
    let part = |a: i32, b: i32| ops::slice(coef, &[a], &[b], &[1]);
    Ok(Coef {
        pre: part(0, hc)?,
        post: part(hc, 2 * hc)?,
        comb: part(2 * hc, n)?,
    })
}

/// What the attention stage hands the ffn stage: the attention coefficients, the rank's attention partial (the
/// wo_b producer's output, which the ffn `mix_partial_b` consumer sums with the peer's message) and the window
/// both kernels use (`Collective::window()`, taken once per layer: with Identity each call is a fresh loopback
/// window, so producer and consumer must share it).
pub(crate) struct AttnCarry {
    pub coef: Coef,
    /// [dim] bf16
    pub a_own: Array,
    pub window: WindowCtx,
}

/// The ffn side's `mix_partial_b` outputs, read by the ffn gate.
pub(crate) struct FfnMix {
    /// [npart·(mix+2)] f32
    pub partial: Array,
    /// h2 = hc_post(h, a_own + peer, post, comb) [hc, dim] bf16: the residual the ffn's hc_post consumer reads.
    pub h: Array,
    /// hc_pre(h2, coef pre) [dim] bf16
    pub xpre: Array,
}

/// fused.py `consume_attn_partial` as `decode_block` calls it: h [hc, dim] bf16 (the layer's input state),
/// hc_ffn_fn [mix, hc·dim] f32, and the attention stage's carry (pre_in = its coef's pre).
pub(crate) fn ffn_mix(
    k: &HcKernels,
    h: &Array,
    hc_ffn_fn: &Array,
    c: &AttnCarry,
) -> Result<FfnMix> {
    let d = k.dims();
    let (partial, h2, xpre) = k.consume_attn_partial(
        &c.window,
        h,
        hc_ffn_fn,
        &c.a_own,
        &c.coef.pre,
        &c.coef.post,
        &c.coef.comb,
    )?;
    let h = ops::reshape(&h2, &[i32::try_from(d.hc)?, i32::try_from(d.dim)?])?;
    Ok(FfnMix { partial, h, xpre })
}

/// The attn -> ffn carry on the decode state (`State::hc`). attn::run puts it; ffn::run takes it, so each
/// carry is consumed exactly once.
#[derive(Default)]
pub(crate) struct Carry {
    slot: Option<AttnCarry>,
}

impl Carry {
    pub fn put(&mut self, c: AttnCarry) -> Result<()> {
        ensure!(
            self.slot.is_none(),
            "hc carry: the previous attention carry was not consumed"
        );
        self.slot = Some(c);
        Ok(())
    }

    pub fn take(&mut self) -> Result<AttnCarry> {
        self.slot
            .take()
            .context("hc carry: the attention stage did not run before the ffn stage")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use leo_mlx::test::gpu_lock;
    use leo_tp::{Collective, Identity};

    #[test]
    fn split_coef_slices() {
        let _g = gpu_lock();
        let v: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let c = split_coef(&Array::from_slice(&v, &[24]), 4).unwrap();
        assert_eq!(c.pre.to_vec::<f32>().unwrap(), v[..4]);
        assert_eq!(c.post.to_vec::<f32>().unwrap(), v[4..8]);
        assert_eq!(c.comb.to_vec::<f32>().unwrap(), v[8..]);
        assert!(split_coef(&Array::from_slice(&v[..20], &[20]), 4).is_err());
    }

    #[test]
    fn carry_put_take_once() {
        let _g = gpu_lock();
        let a = |n: usize| Array::from_slice(&vec![0f32; n], &[i32::try_from(n).unwrap()]);
        let carry = || AttnCarry {
            coef: Coef {
                pre: a(4),
                post: a(4),
                comb: a(16),
            },
            a_own: a(8),
            window: Identity::new(0, 1).window(),
        };
        let mut c = Carry::default();
        assert!(c.take().is_err());
        c.put(carry()).unwrap();
        assert!(c.put(carry()).is_err());
        assert_eq!(c.take().unwrap().coef.comb.shape(), [16]);
        assert!(c.take().is_err());
    }

    /// ffn_mix feeds the carry to the consumer as fused.py does (pre_in = coef pre) and returns h2 as [hc, dim].
    #[test]
    fn ffn_mix_with_identity() {
        use crate::kernels::hc::HcDims;
        let _g = gpu_lock();
        let d = HcDims {
            hc: 4,
            dim: 5120,
            sinkhorn_iters: 20,
            norm_eps: 1e-20,
            hc_eps: 1e-6,
        };
        let k = HcKernels::new(d).unwrap();
        let f = |n: usize, v: f32| Array::from_slice(&vec![v; n], &[i32::try_from(n).unwrap()]);
        let bf = |n: usize, v: f32| ops::astype(&f(n, v), leo_mlx::Dtype::BF16).unwrap();
        let h = ops::reshape(&bf(4 * 5120, 1.0), &[4, 5120]).unwrap();
        let hc_ffn_fn = ops::reshape(&f(24 * 4 * 5120, 0.0), &[24, 4 * 5120]).unwrap();
        // pre = 0.25 each, post = 1, comb = 0: h2 = a_own (2.0) in every stream, xpre = 2.0
        let coef: Vec<f32> = [[0.25f32; 4], [1.0; 4]]
            .concat()
            .into_iter()
            .chain([0.0; 16])
            .collect();
        let c = AttnCarry {
            coef: split_coef(&Array::from_slice(&coef, &[24]), 4).unwrap(),
            a_own: bf(5120, 2.0),
            window: Identity::new(1, 2).window(),
        };
        let m = ffn_mix(&k, &h, &hc_ffn_fn, &c).unwrap();
        assert_eq!(m.h.shape(), [4, 5120]);
        assert_eq!(m.partial.shape(), [80 * 26]);
        let two = |a: &Array| {
            ops::astype(a, leo_mlx::Dtype::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        };
        assert!(two(&m.h).iter().all(|&v| v == 2.0));
        assert!(two(&m.xpre).iter().all(|&v| v == 2.0));
    }
}
