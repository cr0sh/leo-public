//! The pieces of `examples/prefill_moe_bench.rs`: the prefill MoE of one chunk (`prefill::ffn`, one row group on the
//! sorted path, the tensor-unit experts) split into its steps ([`Stage`]), each run over the layers as one chain, on
//! random weights at a rank's real shapes and on given routes. Measurement only; serving never calls it.
//!
//! **Method** (`probe verify-kernels`' chains): layer l's step reads its own inputs, one of them made to depend on
//! layer l - 1's output by [`link`] (a `where` on one element of it), so the layers' steps run one after another as
//! in the model, never side by side in MLX's concurrent encoders. A chain of the links alone (`links_only`, the same
//! arrays linked) prices the links. Each stage links the input every one of its first kernels reads
//! ([`Stage::linked`]), so no kernel of layer l starts before layer l - 1 ended. The one exception is in chunks whose
//! router is MLX's matmul (below 1,707 rows): its cast of the gate weight reads only the weight, 7.9 MB.
//!
//! **Inputs.** The weights are [`MoeBench::synthetic`]'s random MXFP4 experts, MXFP8 shared expert and bf16 gate in a
//! few copies the layers cycle through (layer l reads copy l % copies), so consecutive layers read different memory as
//! in the model. The routes are given per layer (expert ids, e.g. from `probe prefill --dump-routes`); their weights
//! are random. The router steps run on random rows (their work does not depend on the values); every step after the
//! router reads the given routes. The activations each step reads (rows, logits, gate and up, SwiGLU output, down
//! output, shared output) are computed once per activation copy ([`Prepared`]) and evaluated; their values do not
//! change a step's work, only the routes do. `Whole` is `moe_joint` of one group: the router on the rows, then the
//! given routes in place of its choice (each linked to the router's output, so the sort waits for the router as in the
//! model), the act-quant, shared expert, sort, experts and combine.

use anyhow::{Context, Result, ensure};
use leo_mlx::moe_nax::{Plan, Routing};
use leo_mlx::{Array, Dtype, eval, ops};

use super::Rng;
use super::verify_kernels::link;
use crate::Config;
use crate::decode::ffn::FfnWeights;
use crate::kernels::ffn::{FfnDims, Mx};
use crate::prefill::{PrefillFfn, Routes, SortedRoutes, mxfp4};

/// One step of the prefill MoE (in `moe_joint`'s order), or the whole MoE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The router's product, / gate_temp (`gate_logits`).
    RouterMm,
    /// The router after it: the top-k experts and their weights in one kernel (`gate_routes`).
    RouterTail,
    /// The activation's fp8 round trip (`RoundKernel`).
    ActQuant,
    /// The shared expert: three MXFP8 projections and its SwiGLU.
    Shared,
    /// The routes sorted by expert: an argsort and a scatter (`sort_routes`).
    Sort,
    /// `moe_nax`'s tile scan of the sorted ids.
    Scan,
    /// `moe_nax`'s gate and up projections (one kernel).
    GateUp,
    /// The routed SwiGLU, weighted by the routes' weights.
    Swiglu,
    /// `moe_nax`'s down projection.
    Down,
    /// `unpermute_reduce`: each token's six routed rows and its shared row summed.
    Combine,
    /// The whole MoE of the chunk (`moe_joint`, no sum).
    Whole,
}

impl Stage {
    /// The steps, in `moe_joint`'s order, then the whole.
    pub const ALL: [Stage; 11] = [
        Stage::RouterMm,
        Stage::RouterTail,
        Stage::ActQuant,
        Stage::Shared,
        Stage::Sort,
        Stage::Scan,
        Stage::GateUp,
        Stage::Swiglu,
        Stage::Down,
        Stage::Combine,
        Stage::Whole,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Stage::RouterMm => "router-mm",
            Stage::RouterTail => "router-tail",
            Stage::ActQuant => "act-quant",
            Stage::Shared => "shared",
            Stage::Sort => "sort",
            Stage::Scan => "scan",
            Stage::GateUp => "gate-up",
            Stage::Swiglu => "swiglu",
            Stage::Down => "down",
            Stage::Combine => "combine",
            Stage::Whole => "whole",
        }
    }

    pub fn parse(s: &str) -> Option<Stage> {
        Self::ALL.into_iter().find(|v| v.name() == s)
    }

    /// The input the stage links to the previous layer's output: one every first kernel of the stage reads.
    fn linked<'a>(self, a: &'a Acts, r: &'a LayerRoutes) -> &'a Array {
        match self {
            Stage::RouterMm | Stage::ActQuant | Stage::Whole => &a.x,
            Stage::RouterTail => &a.raw,
            Stage::Shared => &a.q,
            Stage::Sort => &r.routes.idx,
            Stage::Scan => &r.sorted.ids,
            Stage::GateUp => &r.sorted.token,
            Stage::Swiglu => &r.sorted.weights,
            Stage::Down => &a.y,
            Stage::Combine => &r.sorted.inverse,
        }
    }
}

/// A rank's per-layer MoE shapes.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub dim: usize,
    /// The routed and the shared expert's intermediate size on this rank.
    pub inter: usize,
    pub n_experts: usize,
    pub topk: usize,
    pub layers: usize,
}

/// The prefill MoE's kernels and random weights at a rank's shapes.
pub struct MoeBench {
    f: PrefillFfn,
    weights: Vec<FfnWeights>,
    layers: usize,
}

/// Random u32 words.
fn words(r: &mut Rng, n: usize) -> Vec<u32> {
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        let x = r.next_u64();
        v.push(x as u32);
        if v.len() < n {
            v.push((x >> 32) as u32);
        }
    }
    v
}

/// Random MXFP4 [lead.., n, k]: every nibble pattern, e8m0 scales 2^-9 .. 2^-4 (the checkpoint's range).
fn fp4(r: &mut Rng, lead: &[i32], n: i32, k: i32) -> Result<Mx> {
    let rows: usize = lead.iter().map(|&x| x as usize).product::<usize>() * n as usize;
    let w = words(r, rows * k as usize / 8);
    let s: Vec<u8> = (0..rows * k as usize / 32)
        .map(|_| 118 + (r.next_u64() % 6) as u8)
        .collect();
    let shape = |last: i32| [lead, &[n, last]].concat();
    let m = Mx {
        weight: Array::from_slice(&w, &shape(k / 8)),
        scales: Array::from_slice(&s, &shape(k / 32)),
    };
    eval(&[&m.weight, &m.scales])?;
    Ok(m)
}

/// Random MXFP8 (e4m3 without the NaN codes) [n, k], scales as [`fp4`]'s.
fn fp8(r: &mut Rng, n: i32, k: i32) -> Result<Mx> {
    let w: Vec<u32> = words(r, (n * k / 4) as usize)
        .into_iter()
        .map(|x| {
            u32::from_le_bytes(
                x.to_le_bytes()
                    .map(|b| if b & 0x7f == 0x7f { b - 1 } else { b }),
            )
        })
        .collect();
    let s: Vec<u8> = (0..(n * k / 32) as usize)
        .map(|_| 118 + (r.next_u64() % 6) as u8)
        .collect();
    let m = Mx {
        weight: Array::from_slice(&w, &[n, k / 4]),
        scales: Array::from_slice(&s, &[n, k / 32]),
    };
    eval(&[&m.weight, &m.scales])?;
    Ok(m)
}

/// One layer's routes: as the router gives them, sorted, and the tile list of the picked plan.
struct LayerRoutes {
    routes: Routes,
    sorted: SortedRoutes,
    rt: Routing,
}

/// The activations the steps read, one set per activation copy.
struct Acts {
    /// bf16 [1, L, dim]: the MoE's input rows.
    x: Array,
    /// f32 [1, L, n_experts]: the router's logits.
    raw: Array,
    /// bf16 [1, L, dim]: the act-quantized rows.
    q: Array,
    /// bf16 [R, 1, inter]: gate, up and the SwiGLU's output.
    gate: Array,
    up: Array,
    y: Array,
    /// bf16 [R, 1, dim]: the routed rows.
    down: Array,
    /// bf16 [1, L, dim]: the shared expert's rows.
    shared: Array,
}

/// The inputs of the chains: per layer its routes, and the activation copies.
pub struct Prepared {
    rows: usize,
    plan: Plan,
    layers: Vec<LayerRoutes>,
    acts: Vec<Acts>,
}

impl Prepared {
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The plan `moe_joint` picks for these routes ([`Plan::pick`]).
    pub fn plan(&self) -> Plan {
        self.plan
    }
}

impl MoeBench {
    /// The kernels of a rank of `size` of the model `cfg` with `copies` sets of random weights (seeded by `seed`).
    pub fn synthetic(cfg: &Config, size: usize, copies: usize, seed: u64) -> Result<Self> {
        ensure!(copies >= 1, "synthetic weights: 0 copies");
        let d = crate::decode::ffn_dims(cfg, size)?;
        let f = PrefillFfn::new(d.clone())?;
        let mut r = Rng::new(seed);
        let weights = (0..copies)
            .map(|_| synthetic_layer(&mut r, &d))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            f,
            weights,
            layers: cfg.n_layers(),
        })
    }

    pub fn shape(&self) -> Shape {
        let d = &self.f.dims;
        Shape {
            dim: d.dim as usize,
            inter: d.inter as usize,
            n_experts: d.n_experts as usize,
            topk: d.topk as usize,
            layers: self.layers,
        }
    }

    /// The plan `moe_joint` picks for `rows` rows.
    pub fn picked(&self, rows: usize) -> Plan {
        let d = &self.f.dims;
        Plan::pick(rows as i32 * d.topk, d.n_experts, d.dim, 2 * d.inter)
    }

    /// The chains' inputs for chunks of `rows` rows: layer l takes `ids[l % ids.len()]` (expert ids, rows x topk,
    /// token-major), and `act_copies` sets of random activations (seeded by `seed`), evaluated. The scan, gate-up and
    /// down stages run on `plan` (default: the picked one); `Whole` always runs `moe_joint`'s own pick.
    pub fn prepare(
        &self,
        rows: usize,
        ids: &[Vec<u32>],
        act_copies: usize,
        seed: u64,
        plan: Option<Plan>,
    ) -> Result<Prepared> {
        let d = &self.f.dims;
        let (l, k) = (i32::try_from(rows)?, d.topk);
        ensure!(
            l >= 32,
            "{rows} rows: below the sorted path's 32 (the bench times the sorted path)"
        );
        ensure!(
            !ids.is_empty() && act_copies >= 1,
            "no routes or no activation copies"
        );
        let plan = plan.unwrap_or(self.picked(rows));
        let mut r = Rng::new(seed);
        let mut layers = Vec::with_capacity(ids.len());
        for (i, v) in ids.iter().enumerate() {
            ensure!(
                v.len() == rows * k as usize && v.iter().all(|&e| (e as i32) < d.n_experts),
                "routes of layer {i}: {} ids for {rows} rows x {k}, or an expert past {}",
                v.len(),
                d.n_experts
            );
            let w: Vec<f32> = (0..v.len())
                .map(|_| 0.05 + (r.next_u64() % 1000) as f32 / 2500.0)
                .collect();
            let routes = Routes {
                idx: Array::from_slice(v, &[1, l, k]),
                weights: Array::from_slice(&w, &[1, l, k]),
            };
            let sorted = self.f.sort_routes(&routes)?;
            let rt = self.f.nax.routing(&sorted.ids, d.n_experts, plan)?;
            let [tiles, count] = rt.outputs();
            eval(&[
                &routes.idx,
                &routes.weights,
                &sorted.inverse,
                &sorted.token,
                &sorted.ids,
                &sorted.weights,
                &tiles,
                &count,
            ])?;
            layers.push(LayerRoutes { routes, sorted, rt });
        }
        let mut acts = Vec::with_capacity(act_copies);
        for c in 0..act_copies {
            let (w, lr) = (
                &self.weights[c % self.weights.len()],
                &layers[c % layers.len()],
            );
            let x = r.bf16_array(&[1, l, d.dim], 1.0)?;
            let raw = self.f.gate_logits(w, &x)?;
            let q = self.f.act.call(&x)?;
            let xq = ops::reshape(&q, &[-1, 1, d.dim])?;
            let (gate, up) = self.f.nax.gate_up(
                &lr.rt,
                &xq,
                &lr.sorted.token,
                &mxfp4(&w.experts_w1),
                &mxfp4(&w.experts_w3),
            )?;
            let y = self
                .f
                .kernels
                .swiglu(&gate, &up, Some(&lr.sorted.weights), &self.f.limit)?;
            let down = self.f.nax.down(&lr.rt, &y, &mxfp4(&w.experts_w2))?;
            let shared = self.f.shared(w, &q)?;
            eval(&[&x, &raw, &q, &gate, &up, &y, &down, &shared])?;
            acts.push(Acts {
                x,
                raw,
                q,
                gate,
                up,
                y,
                down,
                shared,
            });
        }
        Ok(Prepared {
            rows,
            plan,
            layers,
            acts,
        })
    }

    /// `stage` of every layer as one chain (links only with `links_only`), built and not evaluated: the outputs to
    /// evaluate.
    pub fn chain(&self, p: &Prepared, stage: Stage, links_only: bool) -> Result<Vec<Array>> {
        let mut prev: Option<Array> = None;
        let mut side = Vec::new();
        for l in 0..self.layers {
            let w = &self.weights[l % self.weights.len()];
            let (a, r) = (&p.acts[l % p.acts.len()], &p.layers[l % p.layers.len()]);
            let input = stage.linked(a, r);
            let t = match &prev {
                Some(pr) => link(input, pr)?,
                None => input.clone(),
            };
            let out = if links_only {
                t
            } else {
                let (main, more) = self.step(stage, w, a, r, p.plan, &t)?;
                side.extend(more);
                main
            };
            prev = Some(out);
        }
        side.push(prev.context("no layers")?);
        Ok(side)
    }

    /// One layer's `stage` with its linked input `t`: (the output the next layer links to, other outputs that no
    /// later step reads).
    fn step(
        &self,
        stage: Stage,
        w: &FfnWeights,
        a: &Acts,
        r: &LayerRoutes,
        plan: Plan,
        t: &Array,
    ) -> Result<(Array, Vec<Array>)> {
        let f = &self.f;
        let d = &f.dims;
        let one = |x: Array| Ok((x, Vec::new()));
        match stage {
            Stage::RouterMm => one(f.gate_logits(w, t)?),
            // the weights depend on the ids
            Stage::RouterTail => one(f.gate_routes(w, t)?.weights),
            Stage::ActQuant => one(f.act.call(t)?),
            Stage::Shared => one(f.shared(w, t)?),
            Stage::Sort => {
                let s = f.sort_routes(&Routes {
                    idx: t.clone(),
                    weights: r.routes.weights.clone(),
                })?;
                Ok((s.inverse, vec![s.token, s.ids, s.weights]))
            }
            Stage::Scan => {
                let [tiles, _count] = f.nax.routing(t, d.n_experts, plan)?.outputs();
                one(tiles)
            }
            Stage::GateUp => {
                let xq = ops::reshape(&a.q, &[-1, 1, d.dim])?;
                let mx = (mxfp4(&w.experts_w1), mxfp4(&w.experts_w3));
                one(f.nax.gate_up(&r.rt, &xq, t, &mx.0, &mx.1)?.0)
            }
            Stage::Swiglu => one(f.kernels.swiglu(&a.gate, &a.up, Some(t), &f.limit)?),
            Stage::Down => one(f.nax.down(&r.rt, t, &mxfp4(&w.experts_w2))?),
            Stage::Combine => one(f.kernels.unpermute_reduce(&a.down, t, &a.shared, d.topk)?),
            Stage::Whole => {
                // moe_joint of one group, the given routes in place of the router's
                let chosen = f.gate(w, t)?;
                let routes = Routes {
                    idx: link(&r.routes.idx, &chosen.idx)?,
                    weights: link(&r.routes.weights, &chosen.weights)?,
                };
                let q = f.act.call(t)?;
                let shared = f.shared(w, &q)?;
                one(f.sorted(w, &q, &routes, &shared, true)?)
            }
        }
    }

    /// The routed experts (tile scan, gate and up, SwiGLU, down) of every layer on `plan` as one chain, each layer's
    /// sorted ids linked to the previous layer's output (the plan sweep).
    pub fn experts_chain(&self, p: &Prepared, plan: Plan) -> Result<Vec<Array>> {
        let mut prev: Option<Array> = None;
        for l in 0..self.layers {
            let r = &p.layers[l % p.layers.len()];
            let ids = match &prev {
                Some(pr) => link(&r.sorted.ids, pr)?,
                None => r.sorted.ids.clone(),
            };
            prev = Some(self.experts(p, l, plan, &ids)?);
        }
        Ok(vec![prev.context("no layers")?])
    }

    /// Layer `l`'s routed experts on `plan` alone: bf16 [R, 1, dim] (byte-equal on every plan).
    pub fn experts_of(&self, p: &Prepared, l: usize, plan: Plan) -> Result<Array> {
        self.experts(p, l, plan, &p.layers[l % p.layers.len()].sorted.ids)
    }

    fn experts(&self, p: &Prepared, l: usize, plan: Plan, ids: &Array) -> Result<Array> {
        let w = &self.weights[l % self.weights.len()];
        let (a, r) = (&p.acts[l % p.acts.len()], &p.layers[l % p.layers.len()]);
        let ws = (&w.experts_w1, &w.experts_w3, &w.experts_w2);
        self.f
            .nax_experts_on(plan, ws, &a.q, &r.sorted.token, ids, &r.sorted.weights)
    }
}

/// One layer's random weights at the shapes `d` (the norm and mix weights, which the MoE does not read, zero).
fn synthetic_layer(r: &mut Rng, d: &FfnDims) -> Result<FfnWeights> {
    let (dim, inter, ne) = (d.dim, d.inter, d.n_experts);
    let gate_weight = r.bf16_array(&[ne, dim], 0.05)?;
    let gate_bias = r.f32_array(&[ne], 0.01);
    eval(&[&gate_weight, &gate_bias])?;
    Ok(FfnWeights {
        ffn_norm: ops::zeros(&[dim], Dtype::BF16)?,
        hc_ffn_scale: ops::zeros(&[3], Dtype::F32)?,
        hc_ffn_base: ops::zeros(&[d.mix()], Dtype::F32)?,
        gate_weight,
        gate_bias,
        experts_w1: fp4(r, &[ne], inter, dim)?,
        experts_w3: fp4(r, &[ne], inter, dim)?,
        experts_w2: fp4(r, &[ne], dim, inter)?,
        shared_experts_w1: fp8(r, inter, dim)?,
        shared_experts_w3: fp8(r, inter, dim)?,
        shared_experts_w2: fp8(r, dim, inter)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use leo_mlx::moe_nax::Sched;

    fn same(what: &str, got: &Array, want: &Array) {
        let b = |a: &Array| ops::view(a, Dtype::U8).unwrap().to_vec::<u8>().unwrap();
        assert_eq!(got.shape(), want.shape(), "{what}");
        assert!(b(got) == b(want), "{what}: bytes differ");
    }

    /// On the reduced model's shapes (16 experts): every stage's chain and its links run with finite outputs, the
    /// whole chain is the model's MoE on the given routes (byte-equal to `moe_joint`'s steps after the router), and
    /// every plan of the sweep gives the picked plan's bytes.
    #[test]
    fn stages_run_and_plans_agree() {
        let _g = leo_mlx::test::gpu_lock();
        let cfg = Config::from_dir(&leo_paths::reduced_model()).unwrap();
        let b = MoeBench::synthetic(&cfg, 2, 2, 5).unwrap();
        let s = b.shape();
        let rows = 64;
        // token t of layer l: experts 3 t + j (l + 1) mod 16, j < 6
        let k = s.topk as u32;
        let ids: Vec<Vec<u32>> = (0..3u32)
            .map(|l| {
                (0..rows * k)
                    .map(|i| (i / k * 3 + i % k * (l + 1)) % s.n_experts as u32)
                    .collect()
            })
            .collect();
        let p = b.prepare(rows as usize, &ids, 2, 9, None).unwrap();
        for stage in Stage::ALL {
            for links in [false, true] {
                let out = b.chain(&p, stage, links).unwrap();
                eval(&out.iter().collect::<Vec<_>>()).unwrap();
                for a in &out {
                    let v = ops::astype(a, Dtype::F32).unwrap().to_vec::<f32>().unwrap();
                    assert!(v.iter().all(|x| x.is_finite()), "{}", stage.name());
                }
            }
        }
        // the whole chain's last layer is moe_joint's steps on its routes and rows (a link of finite values is the
        // identity)
        let whole = b.chain(&p, Stage::Whole, false).unwrap().pop().unwrap();
        let l = s.layers - 1;
        let (w, a, r) = (&b.weights[l % 2], &p.acts[l % 2], &p.layers[l % ids.len()]);
        let q = b.f.act.call(&a.x).unwrap();
        let shared = b.f.shared(w, &q).unwrap();
        let want = b.f.sorted(w, &q, &r.routes, &shared, true).unwrap();
        same("whole", &whole, &want);
        let picked = b.experts_of(&p, 1, p.plan()).unwrap();
        for plan in [
            Plan {
                sched: Sched::Db,
                bm: 96,
                bk: 64,
                gx: 32,
                pad: 0,
            },
            Plan {
                sched: Sched::Seg,
                bm: 128,
                bk: 128,
                gx: 0,
                pad: 8192,
            },
        ] {
            let got = b.experts_of(&p, 1, plan).unwrap();
            same(&plan.describe(), &got, &picked);
            let chain = b.experts_chain(&p, plan).unwrap();
            eval(&chain.iter().collect::<Vec<_>>()).unwrap();
        }
    }
}
