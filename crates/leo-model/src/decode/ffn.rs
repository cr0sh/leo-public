//! Decode feed-forward stage: the reference runtime's fused FFN sublayer for one
//! token (its fused `decode_block(fold=True, regrouped_up=True)`).
//!
//! In: the hyper-connection stage's ffn-side mix_partial_b consumer outputs (partial, xpre, hout). Out: the next
//! layer's residual streams h3 and its `pre` coefficients. The stage is `ffn_gate → moe_up → [_DOWN producer → hc_post
//! consumer]`; the bracketed window pair sums the ranks' MoE partials inside the kernels and lives in
//! [`moe_down_post`].

#![allow(
    dead_code,
    reason = "the decode driver wires the stage in; until then only tests call it"
)]

use anyhow::Result;
use leo_mlx::{Array, Dtype, ops};
use leo_tp::Collective;
use leo_weights::WeightSource;

use crate::kernels::def::check_tensor;
use crate::kernels::ffn::{FfnConsts, FfnDims, FfnKernels, GateIn, Mx, UpIn, UpOut};

/// The FFN's per-model state, shared by every layer: dims, kernels, scalar constants.
pub(crate) struct Ffn {
    pub dims: FfnDims,
    pub kernels: FfnKernels,
    pub consts: FfnConsts,
}

impl Ffn {
    pub(crate) fn new(dims: FfnDims) -> Result<Self> {
        dims.check()?;
        Ok(Self {
            kernels: FfnKernels::new()?,
            consts: FfnConsts::new(&dims)?,
            dims,
        })
    }
}

/// One layer's FFN weights, named after the checkpoint tensors `<layer prefix><name>` (this rank's shard; MX
/// matrices are `.weight` + `.scales`).
pub(crate) struct FfnWeights {
    /// `ffn_norm.weight` bf16 [dim].
    pub ffn_norm: Array,
    /// `hc_ffn_scale` f32 [3].
    pub hc_ffn_scale: Array,
    /// `hc_ffn_base` f32 [mix].
    pub hc_ffn_base: Array,
    /// `ffn.gate.weight` bf16 [n_experts, dim].
    pub gate_weight: Array,
    /// `ffn.gate.bias` f32 [n_experts].
    pub gate_bias: Array,
    /// `ffn.experts.w{1,3}` MXFP4: u32 [n_experts, inter, dim/8], u8 [n_experts, inter, dim/32].
    pub experts_w1: Mx,
    pub experts_w3: Mx,
    /// `ffn.experts.w2` MXFP4: u32 [n_experts, dim, inter/8], u8 [n_experts, dim, inter/32].
    pub experts_w2: Mx,
    /// `ffn.shared_experts.w{1,3}` MXFP8: u32 [inter, dim/4], u8 [inter, dim/32].
    pub shared_experts_w1: Mx,
    pub shared_experts_w3: Mx,
    /// `ffn.shared_experts.w2` MXFP8: u32 [dim, inter/4], u8 [dim, inter/32].
    pub shared_experts_w2: Mx,
}

impl FfnWeights {
    /// Reads the layer's tensors `prefix + name` (e.g. prefix `language_model.layers.3.`) and checks their shapes.
    pub(crate) fn load(src: &dyn WeightSource, prefix: &str, d: &FfnDims) -> Result<Self> {
        let get = |n: &str| src.get(&format!("{prefix}{n}"));
        let mx = |n: &str| -> Result<Mx> {
            Ok(Mx {
                weight: get(&format!("{n}.weight"))?,
                scales: get(&format!("{n}.scales"))?,
            })
        };
        let w = Self {
            ffn_norm: get("ffn_norm.weight")?,
            hc_ffn_scale: get("hc_ffn_scale")?,
            hc_ffn_base: get("hc_ffn_base")?,
            gate_weight: get("ffn.gate.weight")?,
            gate_bias: get("ffn.gate.bias")?,
            experts_w1: mx("ffn.experts.w1")?,
            experts_w3: mx("ffn.experts.w3")?,
            experts_w2: mx("ffn.experts.w2")?,
            shared_experts_w1: mx("ffn.shared_experts.w1")?,
            shared_experts_w3: mx("ffn.shared_experts.w3")?,
            shared_experts_w2: mx("ffn.shared_experts.w2")?,
        };
        w.check(d)?;
        Ok(w)
    }

    /// Fails unless every tensor has the dtype and shape the kernels read.
    pub(crate) fn check(&self, d: &FfnDims) -> Result<()> {
        let (dim, inter, ne) = (d.dim, d.inter, d.n_experts);
        let (f32_, bf16) = (Dtype::F32, Dtype::BF16);
        check_tensor("ffn_norm.weight", &self.ffn_norm, &[dim], bf16)?;
        check_tensor("hc_ffn_scale", &self.hc_ffn_scale, &[3], f32_)?;
        check_tensor("hc_ffn_base", &self.hc_ffn_base, &[d.mix()], f32_)?;
        check_tensor("ffn.gate.weight", &self.gate_weight, &[ne, dim], bf16)?;
        check_tensor("ffn.gate.bias", &self.gate_bias, &[ne], f32_)?;
        // (name, matrix, leading dims, input dim, values per u32: 8 for MXFP4, 4 for MXFP8)
        let mats: [(&str, &Mx, &[i32], i32, i32); 6] = [
            ("ffn.experts.w1", &self.experts_w1, &[ne, inter], dim, 8),
            ("ffn.experts.w3", &self.experts_w3, &[ne, inter], dim, 8),
            ("ffn.experts.w2", &self.experts_w2, &[ne, dim], inter, 8),
            (
                "ffn.shared_experts.w1",
                &self.shared_experts_w1,
                &[inter],
                dim,
                4,
            ),
            (
                "ffn.shared_experts.w3",
                &self.shared_experts_w3,
                &[inter],
                dim,
                4,
            ),
            (
                "ffn.shared_experts.w2",
                &self.shared_experts_w2,
                &[dim],
                inter,
                4,
            ),
        ];
        for (name, m, rows, k, per_word) in mats {
            let shape = |last: i32| [rows, &[last][..]].concat();
            check_tensor(
                &format!("{name}.weight"),
                &m.weight,
                &shape(k / per_word),
                Dtype::U32,
            )?;
            check_tensor(
                &format!("{name}.scales"),
                &m.scales,
                &shape(k / 32),
                Dtype::U8,
            )?;
        }
        Ok(())
    }
}

/// The stage's result for the next layer.
pub(crate) struct FfnOut {
    /// The residual streams, bf16 [hc, dim].
    pub h: Array,
    /// The next layer's `pre` coefficients, f32 [hc].
    pub pre: Array,
}

/// The part of the stage before the cross-rank sum: router, MoE up, and the coefficient split.
pub(crate) struct FfnFront {
    pub up: UpOut,
    /// coef[0, hc): the next layer's pre, f32 [hc].
    pub pre: Array,
    /// coef[hc, 2hc): hc_post's post, f32 [hc].
    pub post: Array,
    /// coef[2hc, mix): hc_post's comb, f32 [hc · hc].
    pub comb: Array,
}

/// `ffn_gate` and `moe_up` for one token, from mix_partial_b's `partial` f32 [nparts · (mix + 2)] and `xpre` bf16
/// [dim].
pub(crate) fn ffn_front(
    f: &Ffn,
    w: &FfnWeights,
    partial: &Array,
    xpre: &Array,
) -> Result<FfnFront> {
    let (d, k, c) = (&f.dims, &f.kernels, &f.consts);
    let g = k.ffn_gate(
        d,
        c,
        &GateIn {
            partial,
            xpre,
            norm_w: &w.ffn_norm,
            scale: &w.hc_ffn_scale,
            base: &w.hc_ffn_base,
            gate_w: &w.gate_weight,
        },
    )?;
    let up = k.moe_up(
        d,
        c,
        &UpIn {
            scores: &g.scores,
            xq: &g.xq,
            bias: &w.gate_bias,
            w1: &w.experts_w1,
            w3: &w.experts_w3,
            sw1: &w.shared_experts_w1,
            sw3: &w.shared_experts_w3,
        },
    )?;
    let part = |a: i32, b: i32| ops::slice(&g.coef, &[a], &[b], &[1]);
    let hc = d.hc;
    Ok(FfnFront {
        up,
        pre: part(0, hc)?,
        post: part(hc, 2 * hc)?,
        comb: part(2 * hc, d.mix())?,
    })
}

/// The FFN sublayer for one token: `partial` f32 [nparts · (mix + 2)], `xpre` bf16 [dim] and `hout` bf16 [hc, dim]
/// (or flat) are the hyper-connection stage's ffn-side mix_partial_b outputs.
pub(crate) fn ffn_stage(
    f: &Ffn,
    w: &FfnWeights,
    partial: &Array,
    xpre: &Array,
    hout: &Array,
    comm: &dyn Collective,
) -> Result<FfnOut> {
    ffn_stage_in(None, f, w, partial, xpre, hout, comm)
}

/// [`ffn_stage`] tagged with its layer index for optional route tracing.
pub(crate) fn ffn_stage_layer(
    layer: usize,
    f: &Ffn,
    w: &FfnWeights,
    partial: &Array,
    xpre: &Array,
    hout: &Array,
    comm: &dyn Collective,
) -> Result<FfnOut> {
    ffn_stage_in(Some(layer), f, w, partial, xpre, hout, comm)
}

fn ffn_stage_in(
    layer: Option<usize>,
    f: &Ffn,
    w: &FfnWeights,
    partial: &Array,
    xpre: &Array,
    hout: &Array,
    comm: &dyn Collective,
) -> Result<FfnOut> {
    let (hc, dim) = (f.dims.hc, f.dims.dim);
    let res = ops::reshape(hout, &[hc * dim])?;
    check_tensor("ffn_stage hout", &res, &[hc * dim], Dtype::BF16)?;
    let front = ffn_front(f, w, partial, xpre)?;
    if let Some(layer) = layer
        && crate::route_trace::enabled()
    {
        crate::route_trace::record(crate::route_trace::RouteRec {
            layer,
            rows: 1,
            idx: front.up.idx.clone(),
        });
    }
    let h3 = moe_down_post(f, w, comm, &front.up, &res, &front.post, &front.comb)?;
    Ok(FfnOut {
        h: ops::reshape(&h3, &[hc, dim])?,
        pre: front.pre,
    })
}

/// The fused cross-rank MoE sum (the reference runtime's fused `produce_moe` / `consume_moe`): the `_DOWN` window
/// producer stages this rank's partial f_own bf16 [dim] as the window's message, and the `hc_post` window consumer
/// waits for the peer's and returns `hc_post(bf16(f_own + peer), res, post, comb)` bf16 [hc · dim]. Both use one
/// `comm.window()`; the consumer names f_own as its producer (it is also its `sub` input).
fn moe_down_post(
    f: &Ffn,
    w: &FfnWeights,
    comm: &dyn Collective,
    up: &UpOut,
    res: &Array,
    post: &Array,
    comb: &Array,
) -> Result<Array> {
    let (d, k) = (&f.dims, &f.kernels);
    let win = comm.window();
    let f_own = k.produce_moe(d, &f.consts, &win, up, &w.experts_w2, &w.shared_experts_w2)?;
    k.consume_moe(d, &win, &f_own, res, post, comb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dspark::verify::tests::{assert_bits, raw};
    use crate::fixtures::json;
    use crate::kernels::ffn::tests::{
        Rng, Stock, bf16, bits, random_down_weights, random_partial, random_up_weights,
        reduced_dims,
    };
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;

    /// Random weights at `d`'s shapes, through `FfnWeights::check`.
    fn random_weights(d: &FfnDims, r: &mut Rng) -> FfnWeights {
        let u = random_up_weights(d, r);
        let (experts_w2, shared_experts_w2) = random_down_weights(d, r);
        let w = FfnWeights {
            ffn_norm: u.norm_w,
            hc_ffn_scale: u.scale,
            hc_ffn_base: u.base,
            gate_weight: u.gate_w,
            gate_bias: u.bias,
            experts_w1: u.w1,
            experts_w3: u.w3,
            experts_w2,
            shared_experts_w1: u.sw1,
            shared_experts_w3: u.sw3,
            shared_experts_w2,
        };
        w.check(d).unwrap();
        w
    }

    /// `ffn_stage` under `Identity` against the stock chain `ffn_front → stock _DOWN → stock hc_post` on random
    /// mix_partial_b outputs: h byte-equal, pre = coef[0, hc); outputs finite, router ids distinct, reruns equal.
    fn check_stage_vs_stock(d: &FfnDims, w: &FfnWeights, r: &mut Rng, cases: usize) {
        let f = Ffn::new(d.clone()).unwrap();
        let stock = Stock::new();
        let comm = leo_tp::Identity::new(1, 2);
        let (hc, dim) = (d.hc, d.dim);
        for case in 0..cases {
            let scale = [0.05f32, 1.0, 20.0][case % 3];
            let (partial, xpre) = random_partial(d, r, scale);
            let hout = bf16(&r.f32s((hc * dim) as usize, 1.0), &[hc, dim]);
            let out = ffn_stage(&f, w, &partial, &xpre, &hout, &comm).unwrap();
            let again = ffn_stage(&f, w, &partial, &xpre, &hout, &comm).unwrap();

            let front = ffn_front(&f, w, &partial, &xpre).unwrap();
            let res = ops::reshape(&hout, &[hc * dim]).unwrap();
            let (_, sh3) = stock.run(
                d,
                &f.consts,
                &front.up,
                &w.experts_w2,
                &w.shared_experts_w2,
                &res,
                &front.post,
                &front.comb,
            );
            assert_eq!(out.h.shape(), [hc, dim]);
            let h = bits(&out.h);
            assert_eq!(
                h,
                bits(&ops::reshape(&sh3, &[hc, dim]).unwrap()),
                "case {case}: h"
            );
            assert_eq!(h, bits(&again.h), "case {case}: rerun");
            assert!(
                h.iter().all(|&b| b & 0x7f80 != 0x7f80),
                "case {case}: h has inf/nan"
            );
            let pre = out.pre.to_vec::<f32>().unwrap();
            assert_eq!(pre, front.pre.to_vec::<f32>().unwrap(), "case {case}: pre");
            assert!(
                pre.iter().all(|v| v.is_finite()),
                "case {case}: pre {pre:?}"
            );
            let mut idx = front.up.idx.to_vec::<i32>().unwrap();
            idx.sort_unstable();
            idx.dedup();
            assert_eq!(idx.len(), d.topk as usize, "case {case}: router ids");
            assert!(idx.iter().all(|&e| (0..d.n_experts).contains(&e)));
        }
    }

    #[test]
    fn stage_matches_stock_chain() {
        let _gpu = leo_mlx::test::gpu_lock();
        let d = reduced_dims();
        let mut r = Rng::new(5);
        let w = random_weights(&d, &mut r);
        check_stage_vs_stock(&d, &w, &mut r, 3);
    }

    /// One real layer of the reduced model (rank 1 shard, [`leo_paths::reduced_model`]): loaded through
    /// `FfnWeights::load` (shape checks included) and run through the stage against the stock chain. Missing data
    /// fails.
    #[test]
    fn reduced_model_layer_runs() {
        let _gpu = leo_mlx::test::gpu_lock();
        let d = reduced_dims();
        let w =
            FfnWeights::load(crate::test_models::shards(), "language_model.layers.0.", &d).unwrap();
        let mut r = Rng::new(6);
        check_stage_vs_stock(&d, &w, &mut r, 3);
    }

    /// Bit-exactness against the reference runtime: the oracle bundle (`tests/refs.lock` line `ffn <sha>`, recorded
    /// from the reference runtime's fused decode block `fused.decode_block(fold=True, regrouped_up=True)`, reduced
    /// model rank 1, unit-mode windows). Per recorded layer and step, every kernel on its recorded inputs and the whole
    /// stage on the recorded (partial, y, res) are byte-equal to the reference outputs. A missing bundle fails.
    #[test]
    fn matches_reference_bundle() {
        let _gpu = leo_mlx::test::gpu_lock();
        let refs = crate::fixtures::bundle("ffn");
        let index = json(&refs.file("index.json"));
        let entries = index["entries"].as_array().expect("entries");
        assert!(!entries.is_empty(), "empty bundle");

        let d = reduced_dims();
        let f = Ffn::new(d.clone()).unwrap();
        let (k, c) = (&f.kernels, &f.consts);
        let comm = leo_tp::Identity::new(1, 2);
        let ckpt = crate::fixtures::Weights::reduced().unwrap();
        let mut layers: HashMap<u64, FfnWeights> = HashMap::new();
        let mut hashed: HashMap<String, String> = HashMap::new();
        for e in entries {
            let file = e["file"].as_str().expect("file");
            let layer = e["layer"].as_u64().expect("layer");
            let at = format!("{file} (layer {layer})");
            // the checkpoint tensors the stage reads are the ones the reference ran with (raw bytes)
            for call in e["calls"].as_array().expect("calls") {
                for i in call["inputs"].as_array().expect("inputs") {
                    let Some(name) = i["weight"].as_str() else {
                        continue;
                    };
                    let name = format!("language_model.{name}");
                    let a = ckpt.get(&name).unwrap();
                    let shape: Vec<i32> = i["shape"]
                        .as_array()
                        .expect("shape")
                        .iter()
                        .map(|n| i32::try_from(n.as_i64().expect("int")).expect("i32"))
                        .collect();
                    assert_eq!(a.shape(), shape, "{at}: {name} shape");
                    let got = hashed
                        .entry(name.clone())
                        .or_insert_with(|| hex::encode(Sha256::digest(raw(&a))));
                    assert_eq!(
                        got.as_str(),
                        i["sha256"].as_str().expect("sha256"),
                        "{at}: {name} sha256"
                    );
                }
            }
            let w = layers.entry(layer).or_insert_with(|| {
                FfnWeights::load(&ckpt, &format!("language_model.layers.{layer}."), &d).unwrap()
            });
            let t = leo_mlx::safetensors::load(&refs.file(file)).unwrap();
            let get = |n: &str| t.get(n).unwrap_or_else(|| panic!("{at}: no tensor {n}"));
            let scalar = |n: &str| get(n).to_vec::<f32>().unwrap();
            assert_eq!(scalar("ffn_gate.in.eps"), [d.norm_eps], "{at}");
            assert_eq!(scalar("ffn_gate.in.hc_eps"), [d.hc_eps], "{at}");
            assert_eq!(scalar("ffn_gate.in.temp"), [d.gate_temp], "{at}");
            assert_eq!(scalar("moe_up.in.route_scale"), [d.route_scale], "{at}");
            assert_eq!(scalar("moe_up.in.limit"), [d.swiglu_limit], "{at}");

            // each kernel on its recorded inputs
            let g = k
                .ffn_gate(
                    &d,
                    c,
                    &GateIn {
                        partial: get("ffn_gate.in.partial"),
                        xpre: get("ffn_gate.in.y"),
                        norm_w: &w.ffn_norm,
                        scale: &w.hc_ffn_scale,
                        base: &w.hc_ffn_base,
                        gate_w: &w.gate_weight,
                    },
                )
                .unwrap();
            assert_bits(
                &format!("{at} mix_out"),
                &g.coef,
                get("ffn_gate.out.mix_out"),
            );
            assert_bits(
                &format!("{at} scores"),
                &g.scores,
                get("ffn_gate.out.scores"),
            );
            assert_bits(&format!("{at} xq"), &g.xq, get("ffn_gate.out.xq"));
            let up = k
                .moe_up(
                    &d,
                    c,
                    &UpIn {
                        scores: get("moe_up.in.scores"),
                        xq: get("moe_up.in.xq"),
                        bias: &w.gate_bias,
                        w1: &w.experts_w1,
                        w3: &w.experts_w3,
                        sw1: &w.shared_experts_w1,
                        sw3: &w.shared_experts_w3,
                    },
                )
                .unwrap();
            assert_bits(&format!("{at} hq"), &up.hq, get("moe_up.out.hq"));
            assert_bits(&format!("{at} out_idx"), &up.idx, get("moe_up.out.out_idx"));
            assert_bits(&format!("{at} out_w"), &up.w, get("moe_up.out.out_w"));
            let rec_up = UpOut {
                hq: get("moe_down.in.hq").clone(),
                idx: get("moe_down.in.idx").clone(),
                w: up.w.clone(),
            };
            let win = comm.window();
            let f_own = k
                .produce_moe(&d, c, &win, &rec_up, &w.experts_w2, &w.shared_experts_w2)
                .unwrap();
            assert_bits(&format!("{at} f_own"), &f_own, get("moe_down.out.out"));
            let win = comm.window();
            let sub = get("hc_post.in.sub");
            let h3 = k
                .consume_moe(
                    &d,
                    &win,
                    sub,
                    get("hc_post.in.res"),
                    get("hc_post.in.post"),
                    get("hc_post.in.comb"),
                )
                .unwrap();
            assert_bits(&format!("{at} h3"), &h3, get("hc_post.out.out"));

            // the whole stage from the stage inputs
            let res = get("hc_post.in.res");
            let hout = ops::reshape(res, &[d.hc, d.dim]).unwrap();
            let out = ffn_stage(
                &f,
                w,
                get("ffn_gate.in.partial"),
                get("ffn_gate.in.y"),
                &hout,
                &comm,
            )
            .unwrap();
            let h = ops::reshape(&out.h, &[d.hc * d.dim]).unwrap();
            assert_bits(&format!("{at} stage h"), &h, get("hc_post.out.out"));
            let fp = ops::slice(get("ffn_gate.out.mix_out"), &[0], &[d.hc], &[1]).unwrap();
            assert_bits(&format!("{at} stage pre"), &out.pre, &fp);
        }
    }

    /// The front of the stage on random inputs: the coefficient split is coef's [pre | post | comb], and the
    /// router outputs have their shapes.
    #[test]
    fn front_splits_coef() {
        let _gpu = leo_mlx::test::gpu_lock();
        let d = reduced_dims();
        let f = Ffn::new(d.clone()).unwrap();
        let mut r = Rng::new(3);
        let w = random_weights(&d, &mut r);
        let (partial, xpre) = random_partial(&d, &mut r, 1.0);
        let front = ffn_front(&f, &w, &partial, &xpre).unwrap();
        let g = f
            .kernels
            .ffn_gate(
                &d,
                &f.consts,
                &GateIn {
                    partial: &partial,
                    xpre: &xpre,
                    norm_w: &w.ffn_norm,
                    scale: &w.hc_ffn_scale,
                    base: &w.hc_ffn_base,
                    gate_w: &w.gate_weight,
                },
            )
            .unwrap();
        let coef = g.coef.to_vec::<f32>().unwrap();
        let hc = d.hc as usize;
        let split = [&front.pre, &front.post, &front.comb]
            .map(|a| a.to_vec::<f32>().unwrap())
            .concat();
        assert_eq!(split, coef);
        assert_eq!(front.pre.shape(), [d.hc]);
        assert_eq!(front.comb.shape(), [d.hc * d.hc]);
        assert_eq!(coef.len(), d.mix() as usize);
        assert!(coef[..hc].iter().all(|v| v.is_finite()));
        assert_eq!(front.up.hq.shape(), [(d.topk + 1) * d.inter]);
        assert_eq!(front.up.idx.shape(), [d.topk]);
    }

    #[test]
    fn weights_check_rejects_wrong_shapes() {
        let _gpu = leo_mlx::test::gpu_lock();
        let d = reduced_dims();
        let mut r = Rng::new(4);
        let mut w = random_weights(&d, &mut r);
        w.gate_bias =
            Array::from_slice(&vec![0.0f32; d.n_experts as usize + 1], &[d.n_experts + 1]);
        let e = w.check(&d).unwrap_err().to_string();
        assert!(e.contains("ffn.gate.bias"), "{e}");
    }
}
