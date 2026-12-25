//! The fused kernels of a one-stream draft (`dspark::draft::batch`), each bit for bit the dispatches it replaces:
//!
//! - [`StageKernels::projection`]: the census `mix_partial_b`, with the previous sublayer's `hc_post` in the same call;
//! - [`StageKernels::pair`] / [`StageKernels::gate`]: decode's folds `leo_fold_attn_in` (final mix, act-quant, wq_a and
//!   wkv) and `leo_fold_ffn_gate` (final mix, router scores, the experts' act-quant), for one row;
//! - the kernels of `kernels/leo/draft_stage/`, for any number of rows of one stream: [`StageKernels::norm`],
//!   [`StageKernels::kv`], [`StageKernels::rope_q`], [`StageKernels::probs`] and [`StageKernels::rope_o`] around MLX's
//!   projection and matmuls of a stage; after the stages [`LastKernel`] and [`StageKernels::markov`]; and [`TapKernel`],
//!   the draft's input from the verify. They keep MLX's reduction trees (PROVENANCE.md there);
//! - [`StageKernels::wo_a`] and [`StageKernels::wo_a_rows`], also there: `wo_a` on its MXFP8 copy with its act-quant, for
//!   one row and for [`FEW_ROWS`] rows; [`StageKernels::pair_rows`]: `wq_a` and `wkv` of [`FEW_ROWS`] rows.
//!
//! The verify builds its own [`TapKernel`] and [`LastKernel`], the latter with the epsilon of its own config; both take
//! the rows of several streams as well.
//! [`StageKernels::confidence`] and [`StageKernels::width`] replace nothing: the checkpoint's confidence head, and the
//! width of the blocks of sampled requests at depth 4 or more (`dspark::survival`).

use anyhow::{Result, anyhow, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, ops};

use super::def::{KernelDef, Spec, int_template, kernel_file};
use super::dspark_verify::attn::{MixWeights, Posted, mix_partial_spec};
use super::ffn::{FfnDims, Mx, gate_kernel, gate_spec};
use super::hc::{HcDims, MIX_PARTIAL, attn_in_kernel, attn_in_spec};

const HEADER: Option<(&str, &str)> = Some(kernel_file!("leo/draft_stage/draft_stage.h"));

const NORM: KernelDef = KernelDef {
    name: "leo_draft_norm",
    inputs: &["x", "w", "eps"],
    outputs: &["y"],
    source: kernel_file!("leo/draft_stage/norm.metal"),
    header: HEADER,
};
const KV: KernelDef = KernelDef {
    name: "leo_draft_kv",
    inputs: &["x", "w", "cosv", "sinv", "ring", "eps"],
    outputs: &["y"],
    source: kernel_file!("leo/draft_stage/kv.metal"),
    header: HEADER,
};
const ROPE_Q: KernelDef = KernelDef {
    name: "leo_draft_rope_q",
    inputs: &["x", "cosv", "sinv", "scale"],
    outputs: &["y"],
    source: kernel_file!("leo/draft_stage/rope_q.metal"),
    header: HEADER,
};
const ROPE_O: KernelDef = KernelDef {
    name: "leo_draft_rope_o",
    inputs: &["x", "cosv", "sinv"],
    outputs: &["y"],
    source: kernel_file!("leo/draft_stage/rope_o.metal"),
    header: HEADER,
};
const PROBS: KernelDef = KernelDef {
    name: "leo_draft_probs",
    inputs: &["x", "sink"],
    outputs: &["p"],
    source: kernel_file!("leo/draft_stage/probs.metal"),
    header: None,
};
const LAST: KernelDef = KernelDef {
    name: "leo_draft_last",
    inputs: &["h", "pre", "w", "eps"],
    outputs: &["y"],
    source: kernel_file!("leo/draft_stage/last.metal"),
    header: HEADER,
};
const MARKOV: KernelDef = KernelDef {
    name: "leo_draft_markov",
    inputs: &["x", "previous", "e", "w"],
    outputs: &["y"],
    source: kernel_file!("leo/draft_stage/markov.metal"),
    header: None,
};
const WO_A: KernelDef = KernelDef {
    name: "leo_draft_woa",
    inputs: &["x", "w", "sc"],
    outputs: &["y"],
    source: kernel_file!("leo/draft_stage/woa.metal"),
    header: Some(kernel_file!("omlx/headers/decode_helpers.h")),
};
const WO_A_ROWS: KernelDef = KernelDef {
    name: "leo_draft_woa_rows",
    inputs: &["x", "w", "sc"],
    outputs: &["y"],
    source: kernel_file!("leo/draft_stage/woa_rows.metal"),
    header: Some(kernel_file!("omlx/headers/decode_helpers.h")),
};
const PAIR_ROWS: KernelDef = KernelDef {
    name: "leo_draft_pair",
    inputs: &["x", "wa", "sa", "wb", "sb"],
    outputs: &["qa", "kv"],
    source: kernel_file!("leo/draft_stage/pair.metal"),
    header: Some(kernel_file!("omlx/headers/decode_helpers.h")),
};
const CONFIDENCE: KernelDef = KernelDef {
    name: "leo_draft_confidence",
    inputs: &["h", "pre", "anchor", "previous", "e", "w"],
    outputs: &["y"],
    source: kernel_file!("leo/draft_stage/confidence.metal"),
    header: None,
};
const WIDTH: KernelDef = KernelDef {
    name: "leo_draft_width",
    inputs: &["lp", "head", "c", "tau"],
    outputs: &["survival", "width"],
    source: kernel_file!("leo/draft_stage/width.metal"),
    header: None,
};
const TAPS: KernelDef = KernelDef {
    name: "leo_draft_taps",
    inputs: &["a", "b", "c"],
    outputs: &["y"],
    source: kernel_file!("leo/draft_stage/taps.metal"),
    header: None,
};

/// The rows that [`StageKernels::pair_rows`] and [`StageKernels::wo_a_rows`] take: at these counts the separate calls add
/// in the orders that the two kernels keep.
pub(crate) const FEW_ROWS: std::ops::RangeInclusive<i32> = 2..=5;

/// The draft's taps of a verify block, from the residuals entering the three tap layers.
pub(crate) struct TapKernel(MetalKernel);

impl TapKernel {
    pub fn new() -> Result<Self> {
        Ok(Self(TAPS.build()?))
    }

    /// The means over the `hc` streams of the three residuals h bf16 [R, hc · W], side by side: bf16 [1, R, 3 W].
    pub fn call(&self, h: &[Array], hc: i32) -> Result<Array> {
        let [a, b, c] = h else {
            return Err(anyhow!("taps of {} layers", h.len()));
        };
        let (r, width) = rows_width(a)?;
        let w = width / hc;
        // MLX sums more than 8 streams in another order
        ensure!(
            hc <= 8 && w * hc == width,
            "taps of {width} values in {hc} streams"
        );
        let spec = Spec {
            inputs: vec![(vec![r, width], Dtype::BF16); 3],
            template: int_template([("W", w), ("HC", hc)]),
            grid: [threads(r * 3 * w)?, 1, 1],
            threadgroup: [256, 1, 1],
            outputs: vec![(vec![1, r, 3 * w], Dtype::BF16)],
        };
        #[cfg(test)]
        if composed() {
            let mean = |h: &Array| ops::mean(&ops::reshape(h, &[1, r, hc, w])?, &[2], false);
            return ops::concatenate(&[&mean(a)?, &mean(b)?, &mean(c)?], -1);
        }
        only(&self.0, spec.call(&self.0, &[a, b, c])?)
    }
}

/// The head's input from the hyper-connection streams of the last layer or stage, with the norm's epsilon of the model
/// it is built for: of the rows of a verify of one sequence or several, and of a one-stream draft.
pub(crate) struct LastKernel {
    kernel: MetalKernel,
    eps: Array,
}

impl LastKernel {
    pub fn new(norm_eps: f32) -> Result<Self> {
        let eps = Array::from_slice(&[norm_eps], &[1]);
        leo_mlx::eval(&[&eps])?;
        Ok(Self {
            kernel: LAST.build()?,
            eps,
        })
    }

    /// norm(bf16(sum_k h_k * pre_k), w) of the streams h bf16 [R, hc · W] and pre f32 [R, hc] (`head::final_norm`),
    /// each row on its own: f32 [1, R, W], since the head projects in f32. The last step rounds to bf16, so every
    /// returned value is exactly a bf16 value: a cast to bf16 loses nothing. A head that reads its input in bf16 relies
    /// on it.
    pub fn call(&self, h: &Array, pre: &Array, w: &Array) -> Result<Array> {
        let (r, hc) = rows_width(pre)?;
        let (_, width) = rows_width(w)?;
        ensure!(
            hc <= 8 && width > 64 && width % 32 == 0,
            "last norm of {width} values in {hc} streams"
        );
        #[cfg(test)]
        if composed() {
            let h = ops::reshape(h, &[r, hc, width])?;
            let x = crate::head::final_norm(&h, pre, w, self.eps.to_vec::<f32>()?[0])?;
            return ops::reshape(&ops::astype(&x, Dtype::F32)?, &[1, r, width]);
        }
        let tg = reduce_threads(width);
        let spec = Spec {
            inputs: vec![
                (vec![r, hc * width], Dtype::BF16),
                (vec![r, hc], Dtype::F32),
                (vec![width], Dtype::BF16),
                (vec![1], Dtype::F32),
            ],
            template: int_template([("W", width), ("TG", tg), ("HC", hc)]),
            grid: [threads(tg)?, threads(r)?, 1],
            threadgroup: [threads(tg)?, 1, 1],
            outputs: vec![(vec![1, r, width], Dtype::F32)],
        };
        only(
            &self.kernel,
            spec.call(&self.kernel, &[h, pre, w, &self.eps])?,
        )
    }
}

fn threads(n: i32) -> Result<u32> {
    Ok(u32::try_from(n)?)
}

fn only(k: &MetalKernel, v: Vec<Array>) -> Result<Array> {
    v.into_iter()
        .next()
        .ok_or_else(|| anyhow!("{}: no output", k.name()))
}

/// Refuses `wq_a` or `wkv` weights on which [`StageKernels::pair_rows`] may differ from the separate calls: its products
/// with a scale are exact for scale bytes 1 to 246 only (PROVENANCE.md).
pub(crate) fn check_pair_scales(m: &Mx) -> Result<()> {
    let scales = m.scales.to_vec::<u8>()?;
    match scales.iter().find(|s| !(1..=246).contains(*s)) {
        Some(s) => Err(anyhow!("scale byte {s}: the draft's kernels take 1 to 246")),
        None => Ok(()),
    }
}

fn pair_rows_spec(x: &Array, wq_a: &Mx, wkv: &Mx) -> Result<Spec> {
    let (m, k) = rows_width(x)?;
    ensure!(
        FEW_ROWS.contains(&m) && x.shape() == [1, m, k] && k % 1024 == 0,
        "draft pair of {:?}",
        x.shape()
    );
    let [na, nb] = [wq_a, wkv].map(|w| w.weight.shape()[0]);
    let weight = |n: i32| (vec![n, k / 4], Dtype::U32);
    let scales = |n: i32| (vec![n, k / 32], Dtype::U8);
    Ok(Spec {
        inputs: vec![
            (vec![1, m, k], Dtype::F32),
            weight(na),
            scales(na),
            weight(nb),
            scales(nb),
        ],
        template: int_template([("K", k), ("M", m), ("NA", na), ("NB", nb)]),
        grid: [threads(32 * (na + nb))?, 1, 1],
        threadgroup: [256, 1, 1],
        outputs: vec![(vec![1, m, na], Dtype::BF16), (vec![1, m, nb], Dtype::BF16)],
    })
}

fn wo_a_rows_spec(x: &Array, w: &Mx, groups: i32) -> Result<Spec> {
    let (n, k) = (w.scales.shape()[0], w.scales.shape()[1] * 32);
    // MLX's lanes add in blocks of 1,024 values
    ensure!(
        n % groups == 0 && (n / groups) % 32 == 0 && k % 1024 == 0,
        "draft wo_a [{n}, {k}] in {groups} groups"
    );
    let s = x.shape();
    ensure!(
        s.len() == 4 && s[0] == 1 && FEW_ROWS.contains(&s[1]) && s[2] * s[3] == groups * k,
        "draft wo_a input {s:?} for [{n}, {k}] in {groups} groups"
    );
    let rows = s[1];
    Ok(Spec {
        inputs: vec![
            (s, Dtype::BF16),
            (vec![n, k / 4], Dtype::U32),
            (vec![n, k / 32], Dtype::U8),
        ],
        template: int_template([("R", n / groups), ("K", k), ("G", groups), ("NR", rows)]),
        grid: [threads(n / 32 * 256)?, 1, 1],
        threadgroup: [256, 1, 1],
        outputs: vec![(vec![1, rows, n], Dtype::BF16)],
    })
}

/// The last axis and the rows before it.
fn rows_width(x: &Array) -> Result<(i32, i32)> {
    let s = x.shape();
    let w = s.last().copied().unwrap_or(0);
    let n: i32 = s.iter().product();
    ensure!(w > 0 && n > 0, "draft stage input {s:?}");
    Ok((n / w, w))
}

/// The threads MLX reduces a row of `width` values with (`threadgroup_size_from_row_size`, reduce.cpp), for the widths
/// the kernels take: multiples of 32 above 64. MLX sums smaller rows in another order.
fn reduce_threads(width: i32) -> i32 {
    match width {
        ..=512 => 32,
        513..=1024 => 128,
        _ => ((width + 127) / 128 * 32).min(1024),
    }
}

/// `mix_partial_b`'s outputs for the B rows.
pub(crate) struct Projection {
    partial: Array,
    /// The residual bf16 [B, hc · dim]: the input itself, or `hc_post` of it.
    pub h: Array,
    xpre: Array,
}

/// The attention side's fold: coef f32 [1, mix], wq_a and wkv of the act-quantized normed input.
pub(crate) struct Pair {
    pub coef: Array,
    /// bf16 [1, 1, q_lora].
    pub qa: Array,
    /// bf16 [1, 1, head_dim].
    pub kv: Array,
}

/// The FFN side's fold: coef f32 [1, mix], the router scores f32 [n_experts], the experts' input f32 [dim].
pub(crate) struct Gate {
    pub coef: Array,
    pub scores: Array,
    pub xq: Array,
}

pub(crate) struct StageKernels {
    hc: HcDims,
    ffn: FfnDims,
    partial: MetalKernel,
    pair: MetalKernel,
    gate: MetalKernel,
    norm: MetalKernel,
    kv: MetalKernel,
    rope_q: MetalKernel,
    rope_o: MetalKernel,
    probs: MetalKernel,
    last: LastKernel,
    markov: MetalKernel,
    wo_a: MetalKernel,
    wo_a_rows: MetalKernel,
    pair_rows: MetalKernel,
    confidence: MetalKernel,
    width: MetalKernel,
    eps: Array,
    hc_eps: Array,
    temp: Array,
    /// Eight zeros: the unused inputs.
    dummy: Array,
}

impl StageKernels {
    pub fn new(hc: HcDims, ffn: FfnDims) -> Result<Self> {
        let one = |v: f32| Array::from_slice(&[v], &[1]);
        let k = Self {
            partial: MIX_PARTIAL.build()?,
            pair: attn_in_kernel()?,
            gate: gate_kernel()?,
            norm: NORM.build()?,
            kv: KV.build()?,
            rope_q: ROPE_Q.build()?,
            rope_o: ROPE_O.build()?,
            probs: PROBS.build()?,
            last: LastKernel::new(hc.norm_eps)?,
            markov: MARKOV.build()?,
            wo_a: WO_A.build()?,
            wo_a_rows: WO_A_ROWS.build()?,
            pair_rows: PAIR_ROWS.build()?,
            confidence: CONFIDENCE.build()?,
            width: WIDTH.build()?,
            eps: one(hc.norm_eps),
            hc_eps: one(hc.hc_eps),
            temp: one(ffn.gate_temp),
            dummy: Array::from_slice(&[0.0f32; 8], &[8]),
            hc,
            ffn,
        };
        leo_mlx::eval(&[&k.eps, &k.hc_eps, &k.temp, &k.dummy])?;
        Ok(k)
    }

    /// The hyper-connection projection of the residual bf16 [B, hc · dim], after `hc_post` of the previous sublayer when
    /// `posted`.
    pub fn projection(
        &self,
        res: &Array,
        pre: &Array,
        hc_fn: &Array,
        posted: Option<Posted<'_>>,
    ) -> Result<Projection> {
        let (rows, width) = rows_width(res)?;
        let spec = mix_partial_spec(&self.hc, usize::try_from(rows)?, posted.is_some())?;
        let z = &self.dummy;
        let (sub, post, comb) = match posted {
            Some(p) => (p.sub, p.post, p.comb),
            None => (z, z, z),
        };
        let out = spec.call(&self.partial, &[res, hc_fn, sub, post, comb, pre])?;
        let [partial, hout, xpre]: [Array; 3] = out
            .try_into()
            .map_err(|_| anyhow!("mix_partial_b: outputs"))?;
        let h = match posted {
            Some(_) => ops::reshape(&hout, &[rows, width])?,
            None => res.clone(),
        };
        Ok(Projection { partial, h, xpre })
    }

    /// `leo_fold_attn_in` of one row's projection.
    pub fn pair(&self, p: &Projection, w: MixWeights<'_>, wq_a: &Mx, wkv: &Mx) -> Result<Pair> {
        let (na, nb) = (wq_a.weight.shape()[0], wkv.weight.shape()[0]);
        let spec = attn_in_spec(&self.hc, usize::try_from(na)?, usize::try_from(nb)?, false)?;
        let out = spec.call(
            &self.pair,
            &[
                &p.partial,
                &p.xpre,
                w.norm,
                w.hc_scale,
                w.hc_base,
                &self.eps,
                &self.hc_eps,
                &wq_a.weight,
                &wq_a.scales,
                &self.dummy,
                &wkv.weight,
                &wkv.scales,
                &self.dummy,
            ],
        )?;
        let [coef, qa, kv, _]: [Array; 4] =
            out.try_into().map_err(|_| anyhow!("attn_in: outputs"))?;
        Ok(Pair {
            coef: ops::expand_dims(&coef, &[0])?,
            qa: ops::expand_dims(&qa, &[0, 1])?,
            kv: ops::expand_dims(&kv, &[0, 1])?,
        })
    }

    /// `leo_fold_ffn_gate` of one row's projection.
    pub fn gate(&self, p: &Projection, w: MixWeights<'_>, gate_w: &Array) -> Result<Gate> {
        let out = gate_spec(&self.ffn).call(
            &self.gate,
            &[
                &p.partial,
                &p.xpre,
                w.norm,
                w.hc_scale,
                w.hc_base,
                &self.eps,
                &self.hc_eps,
                gate_w,
                &self.temp,
            ],
        )?;
        let [coef, scores, xq]: [Array; 3] =
            out.try_into().map_err(|_| anyhow!("ffn_gate: outputs"))?;
        Ok(Gate {
            coef: ops::expand_dims(&coef, &[0])?,
            scores,
            xq,
        })
    }

    /// act_quant(norm(x, w)) of the rows x bf16 [.., W]: x's shape.
    pub fn norm(&self, x: &Array, w: &Array) -> Result<Array> {
        let (rows, width) = rows_width(x)?;
        ensure!(
            width > 64 && width % 32 == 0,
            "draft norm of {width} values"
        );
        let tg = reduce_threads(width);
        let spec = Spec {
            inputs: vec![
                (x.shape(), Dtype::BF16),
                (vec![width], Dtype::BF16),
                (vec![1], Dtype::F32),
            ],
            template: int_template([("W", width), ("TG", tg)]),
            grid: [threads(tg)?, threads(rows)?, 1],
            threadgroup: [threads(tg)?, 1, 1],
            outputs: vec![(x.shape(), Dtype::BF16)],
        };
        only(&self.norm, spec.call(&self.norm, &[x, w, &self.eps])?)
    }

    /// The attention's keys f32 [1, 1, S + K, D]: the ring's S rows, then act_quant(rope(norm(x, w))) of the block's rows
    /// x bf16 [1, K, D] at cos / sin [K, RD / 2]. `ring` bf16 [1, 1, S, D].
    pub fn kv(
        &self,
        x: &Array,
        w: &Array,
        (cos, sin): (&Array, &Array),
        ring: &Array,
    ) -> Result<Array> {
        let (k, d) = rows_width(x)?;
        let (s, _) = rows_width(ring)?;
        let rd = cos.shape()[1] * 2;
        ensure!(
            d <= 512 && d % 128 == 0 && rd <= d && (d - rd) % 4 == 0,
            "draft keys of {d} values, {rd} rotary"
        );
        let angles = (vec![k, rd / 2], Dtype::F32);
        let spec = Spec {
            inputs: vec![
                (vec![1, k, d], Dtype::BF16),
                (vec![d], Dtype::BF16),
                angles.clone(),
                angles,
                (vec![1, 1, s, d], Dtype::BF16),
                (vec![1], Dtype::F32),
            ],
            template: int_template([("D", d), ("RD", rd)]),
            grid: [32, threads(s + k)?, 1],
            threadgroup: [32, 1, 1],
            outputs: vec![(vec![1, 1, s + k, d], Dtype::F32)],
        };
        let inputs = [x, w, cos, sin, ring, &self.eps];
        only(&self.kv, spec.call(&self.kv, &inputs)?)
    }

    /// The head's input of the last stage's streams ([`LastKernel::call`], with this set's epsilon).
    pub fn last(&self, h: &Array, pre: &Array, w: &Array) -> Result<Array> {
        self.last.call(h, pre, w)
    }

    /// A draft row's logits f32 [1, N] plus the Markov head w bf16 [N, W] on row `previous` (u32 [1]) of its embedding e
    /// bf16 [V, W].
    pub fn markov(&self, logits: &Array, previous: &Array, e: &Array, w: &Array) -> Result<Array> {
        let (n, width) = rows_width(w)?;
        ensure!(width % 64 == 0 && n % 4 == 0, "Markov head [{n}, {width}]");
        let spec = Spec {
            inputs: vec![
                (vec![1, n], Dtype::F32),
                (vec![1], Dtype::U32),
                (vec![e.shape()[0], width], Dtype::BF16),
                (vec![n, width], Dtype::BF16),
            ],
            template: int_template([("N", n), ("W", width)]),
            grid: [threads(n * 16)?, 1, 1],
            threadgroup: [64, 1, 1],
            outputs: vec![(vec![1, n], Dtype::F32)],
        };
        let inputs = [logits, previous, e, w];
        only(&self.markov, spec.call(&self.markov, &inputs)?)
    }

    /// (wq_a · x, wkv · x) of a stage's [`FEW_ROWS`] act-quantized rows x f32 [1, M, K]: bf16 [1, M, q_lora] and [1, M, D],
    /// what `Mxfp8Gemv::project` gives of the rows in bf16. The weights are those that [`check_pair_scales`] passes.
    pub fn pair_rows(&self, x: &Array, wq_a: &Mx, wkv: &Mx) -> Result<(Array, Array)> {
        let spec = pair_rows_spec(x, wq_a, wkv)?;
        let inputs = [x, &wq_a.weight, &wq_a.scales, &wkv.weight, &wkv.scales];
        let [qa, kv]: [Array; 2] = spec
            .call(&self.pair_rows, &inputs)?
            .try_into()
            .map_err(|_| anyhow!("draft pair: outputs"))?;
        Ok((qa, kv))
    }

    /// act_quant(bf16(wo_a_g · x_g)) of one row's act-quantized heads x bf16 [1, 1, H, D] in `groups` output groups,
    /// wo_a MXFP8 [groups · R, K]: bf16 [1, 1, groups · R], the sums in the order of MLX's bf16 gemv.
    pub fn wo_a(&self, x: &Array, w: &Mx, groups: i32) -> Result<Array> {
        let (n, k) = (w.scales.shape()[0], w.scales.shape()[1] * 32);
        // MLX splits rows of 16 values per output and more over 8 simdgroups and sums them in another order
        ensure!(
            n % groups == 0 && (n / groups) % 32 == 0 && k % 128 == 0 && k < 16 * (n / groups),
            "draft wo_a [{n}, {k}] in {groups} groups"
        );
        let s = x.shape();
        ensure!(
            s.len() == 4 && s[..2] == [1, 1] && s[2] * s[3] == groups * k,
            "draft wo_a input {s:?} for [{n}, {k}] in {groups} groups"
        );
        let spec = Spec {
            inputs: vec![
                (s, Dtype::BF16),
                (vec![n, k / 4], Dtype::U32),
                (vec![n, k / 32], Dtype::U8),
            ],
            template: int_template([("R", n / groups), ("K", k)]),
            grid: [threads(n / 32 * 256)?, 1, 1],
            threadgroup: [256, 1, 1],
            outputs: vec![(vec![1, 1, n], Dtype::BF16)],
        };
        only(
            &self.wo_a,
            spec.call(&self.wo_a, &[x, &w.weight, &w.scales])?,
        )
    }

    /// [`Self::wo_a`] of [`FEW_ROWS`] rows' heads x bf16 [1, NR, H, D]: bf16 [1, NR, groups · R], the sums in the order of
    /// MLX's bf16 gemv of that many rows.
    pub fn wo_a_rows(&self, x: &Array, w: &Mx, groups: i32) -> Result<Array> {
        let spec = wo_a_rows_spec(x, w, groups)?;
        let y = spec.call(&self.wo_a_rows, &[x, &w.weight, &w.scales])?;
        only(&self.wo_a_rows, y)
    }

    /// The confidence head w bf16 [1, W + R] (a logit) of the rows of the last stage's streams h bf16 [K, hc, W] and
    /// pre f32 [K, hc], with row t of the Markov embedding e bf16 [V, R]: f32 [K]. Row k's t is `previous[k]` (u32
    /// [K]), or after an `anchor` (u32 [1]) the token before it in [anchor, previous..].
    pub fn confidence(
        &self,
        (h, pre): (&Array, &Array),
        anchor: Option<&Array>,
        previous: &Array,
        e: &Array,
        w: &Array,
    ) -> Result<Array> {
        let (k, hc) = rows_width(pre)?;
        let (_, r) = rows_width(e)?;
        let width = w.shape()[1] - r;
        ensure!(hc <= 8 && width > 0, "confidence head {:?}", w.shape());
        let spec = Spec {
            inputs: vec![
                (vec![k, hc, width], Dtype::BF16),
                (vec![k, hc], Dtype::F32),
                (vec![1], Dtype::U32),
                (vec![k], Dtype::U32),
                (e.shape(), Dtype::BF16),
                (vec![1, width + r], Dtype::BF16),
            ],
            template: int_template([
                ("W", width),
                ("HC", hc),
                ("R", r),
                ("SHIFT", i32::from(anchor.is_some())),
            ]),
            grid: [256, threads(k)?, 1],
            threadgroup: [256, 1, 1],
            outputs: vec![(vec![k], Dtype::F32)],
        };
        let none = Array::from_slice(&[0u32], &[1]);
        let inputs = [h, pre, anchor.unwrap_or(&none), previous, e, w];
        only(&self.confidence, spec.call(&self.confidence, &inputs)?)
    }

    /// The survival f32 [K] and the width i32 [1] of K = `tau.len() + 1` rows (`dspark::survival`) from their top
    /// log-probabilities and confidence-head logits, f32 [K] each.
    pub fn width(
        &self,
        lp: &Array,
        head: &Array,
        estimate: &[f32; 6],
        tau: &[f32],
    ) -> Result<(Array, Array)> {
        let k = i32::try_from(tau.len())? + 1;
        ensure!(k >= 2, "a width without thresholds");
        let spec = Spec {
            inputs: vec![
                (vec![k], Dtype::F32),
                (vec![k], Dtype::F32),
                (vec![6], Dtype::F32),
                (vec![k - 1], Dtype::F32),
            ],
            template: vec![],
            grid: [1, 1, 1],
            threadgroup: [1, 1, 1],
            outputs: vec![(vec![k], Dtype::F32), (vec![1], Dtype::I32)],
        };
        let c = Array::from_slice(estimate, &[6]);
        let tau = Array::from_slice(tau, &[k - 1]);
        let out = spec.call(&self.width, &[lp, head, &c, &tau])?;
        let [survival, width]: [Array; 2] = out
            .try_into()
            .map_err(|_| anyhow!("draft width: outputs"))?;
        Ok((survival, width))
    }

    /// The call of a RoPE kernel on L rows of H heads of D values.
    fn rope_spec(
        x: &Array,
        cos: &Array,
        [l, h, d]: [i32; 3],
        input: Dtype,
        output: Dtype,
    ) -> Result<Spec> {
        let rd = cos.shape()[1] * 2;
        ensure!(
            d % 32 == 0 && rd <= d && (d - rd) % 8 == 0,
            "draft RoPE of {d} values, {rd} rotary"
        );
        Ok(Spec {
            inputs: vec![
                (x.shape(), input),
                (vec![l, rd / 2], Dtype::F32),
                (vec![l, rd / 2], Dtype::F32),
            ],
            template: int_template([("L", l), ("H", h), ("D", d), ("RD", rd)]),
            grid: [threads(l * h * d / 8)?, 1, 1],
            threadgroup: [256, 1, 1],
            outputs: vec![(vec![1, l, h, d], output)],
        })
    }

    /// `scale` (f32 [1]) times the queries rope(x), f32: x bf16 [1, L, H, D] at cos / sin [L, RD / 2] -> [1, L, H, D].
    pub fn rope_q(&self, x: &Array, (cos, sin): (&Array, &Array), scale: &Array) -> Result<Array> {
        let s = x.shape();
        ensure!(s.len() == 4 && s[0] == 1, "draft queries {s:?}");
        let mut spec = Self::rope_spec(x, cos, [s[1], s[2], s[3]], Dtype::BF16, Dtype::F32)?;
        spec.inputs.push((vec![1], Dtype::F32));
        only(
            &self.rope_q,
            spec.call(&self.rope_q, &[x, cos, sin, scale])?,
        )
    }

    /// act_quant(inverse rope(bf16(x))) of the attention output x f32 [1, H, L, D]: bf16 [1, L, H, D].
    pub fn rope_o(&self, x: &Array, (cos, sin): (&Array, &Array)) -> Result<Array> {
        let s = x.shape();
        ensure!(s.len() == 4 && s[0] == 1, "draft attention output {s:?}");
        let spec = Self::rope_spec(x, cos, [s[2], s[1], s[3]], Dtype::F32, Dtype::BF16)?;
        only(&self.rope_o, spec.call(&self.rope_o, &[x, cos, sin])?)
    }

    /// The scores' part of softmax([sink | scores]), NaN as 0, of the scores f32 [1, 1, H, L, N] and the sink f32 [H]:
    /// [1, 1, H, L, N], for MLX's P V. Its rows keep the SDPA's own strides where they decide MLX's product: one row
    /// per head is packed (MLX packs it itself), more leave the sink's place before each row.
    pub fn probs(&self, scores: &Array, sink: &Array) -> Result<Array> {
        let s = scores.shape();
        ensure!(s.len() == 5 && s[0] == 1 && s[1] == 1, "draft scores {s:?}");
        let (h, l, n) = (s[2], s[3], s[4]);
        // `Softmax::eval_gpu`: a thread per 4 values, whole simdgroups; one row per threadgroup up to 4,096 values
        let tg = ((n + 1 + 3) / 4 + 31) / 32 * 32;
        ensure!(tg <= 1024, "draft softmax of {} values", n + 1);
        let skip = i32::from(l > 1);
        let spec = Spec {
            inputs: vec![(s.clone(), Dtype::F32), (vec![h], Dtype::F32)],
            template: int_template([("SKIP", skip)]),
            grid: [threads(tg)?, threads(h * l)?, 1],
            threadgroup: [threads(tg)?, 1, 1],
            outputs: vec![(vec![1, 1, h, l, skip + n], Dtype::F32)],
        };
        let p = only(&self.probs, spec.call(&self.probs, &[scores, sink])?)?;
        match skip {
            0 => Ok(p),
            _ => ops::slice(&p, &[0, 0, 0, 0, 1], &[1, 1, h, l, n + 1], &[1; 5]),
        }
    }
}

#[cfg(test)]
thread_local! {
    static COMPOSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread builds the separate calls these kernels stand for ([`with_composed`]).
#[cfg(test)]
pub(crate) fn composed() -> bool {
    COMPOSED.get()
}

/// What `f` builds on this thread, on the separate calls: the bits the fused passes are compared with.
#[cfg(test)]
pub(crate) fn with_composed<T>(f: impl FnOnce() -> T) -> T {
    COMPOSED.set(true);
    let out = f();
    COMPOSED.set(false);
    out
}

#[cfg(test)]
pub(crate) mod tests;
