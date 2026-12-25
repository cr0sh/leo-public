//! Everything between the large matrix products, one operator at a time ([`glue`]), and the stages that grow with the
//! context: key unpacking, the attention, index scoring and selection ([`index`]). Kernels and launches are
//! production's; activations, keys and selected ids are random.

use std::rc::Rc;

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, ops};
use serde_json::{Value, json};

use super::experts::{Routes, Sorted};
use super::{Case, Layers, Noise, Packed};
use crate::Config;
use crate::decode::ffn::FfnWeights;
use crate::kernels::ffn::Mx;
use crate::kernels::prefill_attn::attn::{
    AttnKernels, AttnShape, HEAD_DIM, NAX, Pack, nax_spec, takes_nax,
};
use crate::kernels::prefill_attn::index::{IndexKernels, NAX_BLOCK_ROWS, TileArgs};
use crate::kernels::prefill_attn::index_int8::{Int8Kernels, Operand};
use crate::kernels::prefill_attn::turn::Update;
use crate::load::{LayerWeights, Proj};
use crate::prefill::{
    PrefillAttn, PrefillFfn, Routes as Chosen, native_rows, nax_group, radix_group, window_idx,
};

/// Input sets per case: activations of this many seeds, weights of as many layers.
const COPIES: usize = 2;

fn mx(p: &Proj) -> Mx {
    Mx {
        weight: p.weight.clone(),
        scales: p.scales.clone(),
    }
}

/// The MoE's weights with the router's matrix and bias replaced, so that they can depend on the repetition before.
fn router(l: &LayerWeights, gate: &Array, bias: &Array) -> FfnWeights {
    let f = &l.ffn;
    FfnWeights {
        ffn_norm: f.ffn_norm.clone(),
        hc_ffn_scale: f.hc_ffn_scale.clone(),
        hc_ffn_base: f.hc_ffn_base.clone(),
        gate_weight: gate.clone(),
        gate_bias: bias.clone(),
        experts_w1: mx(&f.experts_w1),
        experts_w3: mx(&f.experts_w3),
        experts_w2: mx(&f.experts_w2),
        shared_experts_w1: mx(&f.shared_experts_w1),
        shared_experts_w3: mx(&f.shared_experts_w3),
        shared_experts_w2: mx(&f.shared_experts_w2),
    }
}

/// Adds operators at one row count.
struct List {
    rows: usize,
    routes: &'static str,
    cases: Vec<Case>,
}

impl List {
    fn add(
        &mut self,
        op: &str,
        copies: Vec<Vec<Array>>,
        build: impl Fn(&[Array]) -> Result<Vec<Array>> + 'static,
    ) -> Result<()> {
        self.cases.push(Case::operator(
            format!("{op}/{}", self.rows),
            json!({"op": op, "rows": self.rows, "activations": "random", "routes": self.routes}),
            copies,
            build,
        )?);
        Ok(())
    }
}

/// The operators of an ordinary layer besides its projections, experts and attention, at each of `rows` (32 or more).
pub fn glue(w: &Layers, routes: &Routes, rows: &[usize]) -> Result<Vec<Case>> {
    let cfg = &w.cfg;
    let noise = Noise::new()?;
    let a = Rc::new(PrefillAttn::new(cfg)?);
    let f = Rc::new(PrefillFfn::new(crate::decode::ffn_dims(cfg, w.size)?)?);
    let (dim, inter, k) = (f.dims.dim, f.dims.inter, f.dims.topk);
    let groups = cfg.o_groups_local(w.size) as i32;
    let t = &cfg.text_config;
    let (q_rank, o_rank) = (t.q_lora_rank as i32, t.o_lora_rank as i32);
    let layer = |i: usize| &w.layers[i % w.layers.len()];
    let sets =
        |g: &dyn Fn(usize) -> Result<Vec<Array>>| (0..COPIES).map(g).collect::<Result<Vec<_>>>();
    let mut cases = Vec::new();
    for &rows in rows {
        ensure!(rows >= 32, "glue: the sorted MoE path starts at 32 rows");
        let l = rows as i32;
        let mut v = List {
            rows,
            routes: routes.kind(),
            cases: Vec::new(),
        };
        let acts = |shape: &[i32], i: usize| noise.acts(shape, i as u32 + 1);
        let floats = |shape: &[i32], i: usize| noise.floats(shape, Dtype::F32, 1.0, i as u32 + 31);
        let xs = sets(&|i| Ok(vec![acts(&[1, l, dim], i)?]))?;
        let hs = sets(&|i| Ok(vec![acts(&[1, l, 4, dim], i)?]))?;

        // Hyper-connections.
        let hc = a.clone();
        v.add(
            "hc projection",
            sets(&|i| Ok(vec![hs[i][0].clone(), layer(i).1.attn.hc_attn_fn.clone()]))?,
            move |x| Ok(vec![hc.hc.projection(&x[0], &x[1], hc.hcd.norm_eps)?]),
        )?;
        let hc = a.clone();
        v.add(
            "hc mix ops",
            sets(&|i| {
                let w = &layer(i).1.attn;
                let (scale, base) = (w.hc_attn_scale.clone(), w.hc_attn_base.clone());
                Ok(vec![floats(&[1, l, 24], i)?, scale, base])
            })?,
            move |x| {
                let m = hc.hc.mix_weights(&x[0], &x[1], &x[2], &hc.hcd)?;
                Ok(vec![m.pre, m.post, m.comb])
            },
        )?;
        let hc = a.clone();
        v.add(
            "sinkhorn",
            sets(&|i| Ok(vec![ops::abs(&floats(&[1, l, 4, 4], i)?)?]))?,
            move |x| {
                let d = &hc.hcd;
                Ok(vec![hc.hc.sinkhorn(&x[0], d.hc_eps, d.sinkhorn_iters)?])
            },
        )?;
        let hc = a.clone();
        v.add(
            "hc_pre_norm",
            sets(&|i| {
                let norm = layer(i).1.attn.attn_norm.clone();
                Ok(vec![hs[i][0].clone(), floats(&[1, l, 4], i)?, norm])
            })?,
            move |x| {
                Ok(vec![hc.hc.hc_pre_norm(
                    &x[0],
                    &x[1],
                    &x[2],
                    hc.hcd.norm_eps,
                )?])
            },
        )?;
        let hc = a.clone();
        v.add(
            "hc_post",
            sets(&|i| {
                let (post, comb) = (floats(&[1, l, 4], i)?, floats(&[1, l, 4, 4], i)?);
                Ok(vec![xs[i][0].clone(), hs[i][0].clone(), post, comb])
            })?,
            move |x| Ok(vec![hc.hc.hc_post(&x[0], &x[1], &x[2], &x[3])?]),
        )?;

        // The turn between two halves: the update and the next projection, then the next norm and activation. The three
        // kernels above it replaces remain around the Engram layers' gate.
        let turn = a.clone();
        v.add(
            "hc turn",
            sets(&|i| {
                Ok(vec![
                    xs[i][0].clone(),
                    hs[i][0].clone(),
                    floats(&[1, l, 4], i)?,
                    floats(&[1, l, 4, 4], i)?,
                    floats(&[1, l, 4], i + 1)?,
                    layer(i).1.attn.hc_attn_fn.clone(),
                ])
            })?,
            move |x| {
                let [sum, h, post, comb, pre, fn_] = x else {
                    anyhow::bail!("a turn's inputs");
                };
                let update = Update { sum, h, post, comb };
                let t = turn.turn.project(update, pre, fn_, turn.hcd.norm_eps)?;
                Ok(vec![t.next, t.mix, t.mixes])
            },
        )?;
        for (op, keep_x) in [("hc turn norm", false), ("hc turn norm, x kept", true)] {
            let turn = a.clone();
            v.add(
                op,
                sets(&|i| Ok(vec![xs[i][0].clone(), layer(i).1.attn.attn_norm.clone()]))?,
                move |x| {
                    let n = turn.turn.norm(&x[0], &x[1], turn.hcd.norm_eps, keep_x)?;
                    Ok(std::iter::once(n.a).chain(n.x).collect())
                },
            )?;
        }
        // The attention half.
        for (op, width) in [("act fp8 x", dim), ("act fp8 q", q_rank)] {
            let act = a.clone();
            v.add(
                op,
                sets(&|i| Ok(vec![acts(&[1, l, width], i)?]))?,
                move |x| Ok(vec![act.round.call(&x[0])?]),
            )?;
        }
        // It lays wo_a's product out by row as well.
        let act = a.clone();
        v.add(
            "act fp8 wo_a",
            sets(&|i| Ok(vec![acts(&[1, groups, l, o_rank], i)?]))?,
            move |x| Ok(vec![act.round.group_major(&x[0])?]),
        )?;
        for (op, width) in [("q norm", q_rank), ("kv norm", HEAD_DIM)] {
            let (eps, norm) = (cfg.norm_eps(), a.clone());
            v.add(
                op,
                sets(&|i| {
                    let w = &layer(i).1.attn;
                    let n = if op == "q norm" {
                        &w.q_norm
                    } else {
                        &w.kv_norm
                    };
                    Ok(vec![acts(&[1, l, width], i)?, n.clone()])
                })?,
                move |x| Ok(vec![norm.norm.call(&x[0], &x[1], eps)?]),
            )?;
        }
        let table = [l, t.qk_rope_head_dim as i32 / 2];
        let ak = a.clone();
        v.add(
            "rope kv",
            sets(&|i| {
                Ok(vec![
                    acts(&[1, l, HEAD_DIM], i)?,
                    floats(&table, i)?,
                    floats(&table, i + 9)?,
                ])
            })?,
            move |x| Ok(vec![ak.ak.rope(&x[0], &x[1], &x[2], false, false)?]),
        )?;
        let ak = a.clone();
        v.add(
            "pack window",
            sets(&|i| Ok(vec![acts(&[1, l, HEAD_DIM], i)?]))?,
            move |x| Ok(vec![ak.ak.pack(&x[0], Pack::Window)?]),
        )?;
        v.add(
            "window concat",
            sets(&|i| {
                let old = noise.packed(cfg.window() as i32, Packed::Window, i as u32)?;
                Ok(vec![old, noise.packed(l, Packed::Window, i as u32 + 5)?])
            })?,
            |x| Ok(vec![ops::concatenate(&[&x[0], &x[1]], 1)?]),
        )?;
        // wo_a as the prefill's einsum lowers it.
        v.add(
            "wo_a",
            sets(&|i| {
                let w = ops::reshape(&layer(i).1.attn.wo_a, &[groups, o_rank, -1])?;
                Ok(vec![acts(&[1, l, groups, w.shape()[2]], i)?, w])
            })?,
            move |x| {
                let by_group = ops::transpose(&x[0], &[2, 0, 1, 3])?;
                let rows = ops::reshape(&by_group, &[groups, l, -1])?;
                Ok(vec![ops::matmul(
                    &rows,
                    &ops::transpose(&x[1], &[0, 2, 1])?,
                )?])
            },
        )?;

        // The MoE half.
        let gate = |i: usize| &layer(i).1.ffn;
        let (g, first) = (f.clone(), layer(0).1.clone());
        v.add(
            "router product",
            sets(&|i| Ok(vec![xs[i][0].clone(), gate(i).gate_weight.clone()]))?,
            move |x| {
                let w = router(&first, &x[1], &first.ffn.gate_bias);
                Ok(vec![g.gate_logits(&w, &x[0])?])
            },
        )?;
        let logits = sets(&|i| {
            let w = router(&layer(i).1, &gate(i).gate_weight, &gate(i).gate_bias);
            Ok(vec![f.gate_logits(&w, &xs[i][0])?])
        })?;
        let (g, first) = (f.clone(), layer(0).1.clone());
        v.add(
            "router rest",
            sets(&|i| Ok(vec![logits[i][0].clone(), gate(i).gate_bias.clone()]))?,
            move |x| {
                let w = router(&first, &first.ffn.gate_weight, &x[1]);
                let r = g.gate_routes(&w, &x[0])?;
                Ok(vec![r.idx, r.weights])
            },
        )?;
        let mut sorted = Vec::new();
        for i in 0..COPIES {
            let ids = routes.ids(layer(i).0, rows, f.dims.n_experts as u32)?;
            let Some(ids) = ids else { break };
            let s = Sorted::new(&ids, k as usize);
            sorted.push((Array::from_slice(&ids, &[1, l, k]), s));
        }
        let n = l * k;
        if sorted.len() == COPIES {
            let g = f.clone();
            v.add(
                "route sort",
                sets(&|i| Ok(vec![sorted[i].0.clone(), floats(&[1, l, k], i)?]))?,
                move |x| {
                    let s = g.sort_routes(&Chosen {
                        idx: x[0].clone(),
                        weights: x[1].clone(),
                    })?;
                    Ok(vec![s.inverse, s.token, s.ids, s.weights])
                },
            )?;
            let g = f.clone();
            v.add(
                "unpermute",
                sets(&|i| {
                    let down = acts(&[n, 1, dim], i + 3)?;
                    Ok(vec![down, sorted[i].1.inverse.clone(), xs[i][0].clone()])
                })?,
                move |x| Ok(vec![g.kernels.unpermute_reduce(&x[0], &x[1], &x[2], k)?]),
            )?;
        }
        let g = f.clone();
        v.add(
            "swiglu",
            sets(&|i| {
                let shape = [n, 1, inter];
                Ok(vec![
                    acts(&shape, i)?,
                    acts(&shape, i + 7)?,
                    floats(&[n], i)?,
                ])
            })?,
            move |x| {
                Ok(vec![g.kernels.swiglu(
                    &x[0],
                    &x[1],
                    Some(&x[2]),
                    &g.limit,
                )?])
            },
        )?;
        let g = f.clone();
        v.add(
            "swiglu shared",
            sets(&|i| Ok(vec![acts(&[1, l, inter], i)?, acts(&[1, l, inter], i + 7)?]))?,
            move |x| Ok(vec![g.kernels.swiglu(&x[0], &x[1], None, &g.limit)?]),
        )?;
        cases.append(&mut v.cases);
    }
    Ok(cases)
}

/// `count` ascending distinct ids below `n` for each of `rows` rows, i32 [1, rows, count].
fn ascending(rows: usize, count: usize, n: usize, seed: u64) -> Array {
    let mut rng = super::super::Rng::new(seed);
    let mut ids = Vec::with_capacity(rows * count);
    for _ in 0..rows {
        for i in 0..count {
            // One of each of `count` equal strips.
            let (lo, hi) = (i * n / count, (i + 1) * n / count);
            ids.push((lo as u64 + rng.next_u64() % (hi - lo).max(1) as u64) as i32);
        }
    }
    Array::from_slice(&ids, &[1, rows as i32, count as i32])
}

/// `sort(where(values > -inf, ids, -1))`, as the selections end.
fn finish(values: &Array, ids: &Array) -> Result<Array> {
    let valid = ops::greater(values, &Array::from_slice(&[f32::NEG_INFINITY], &[1]))?;
    let none = Array::from_slice(&[-1i32], &[1]);
    ops::sort(&ops::where_(&valid, ids, &none)?, -1)
}

/// The kernels that depend on the context, for a chunk of each of `rows` after each of `contexts` cached tokens: the
/// attention with its unpacking as served, both apart where the tensor unit runs it, the unpacking of the index keys and
/// one query group of the selection of layers 2 and 20, and a rank's rows of layer 24's. The attention goes from the
/// projected q to wo_a's input: the rotations and the fp8 activation are part of it. A record's `calls` is how many such
/// calls the chunk makes on this rank.
pub fn index(cfg: &Config, rows: &[usize], contexts: &[usize]) -> Result<Vec<Case>> {
    let noise = Noise::new()?;
    let mut cases = Vec::new();
    let ix = Rc::new(IndexKernels::new()?);
    let ak = Rc::new(AttnKernels::new()?);
    let mut add = |key: String, mut meta: Value, copies: Vec<Vec<Array>>, build: super::Build| {
        meta["read_bytes"] = json!(copies[0].iter().map(super::bytes).sum::<usize>());
        cases.push(Case::new(key, "probe", meta, copies, build)?);
        anyhow::Ok(())
    };
    for &rows in rows {
        for &context in contexts {
            attention(cfg, &noise, &ak, rows, context, &mut add)?;
            for layer in [2, 20, 24] {
                selection(cfg, &noise, &ix, layer, rows, context, &mut add)?;
            }
        }
    }
    Ok(cases)
}

type Add<'a> = dyn FnMut(String, Value, Vec<Vec<Array>>, super::Build) -> Result<()> + 'a;

fn attention(
    cfg: &Config,
    noise: &Noise,
    ak: &Rc<AttnKernels>,
    rows: usize,
    context: usize,
    add: &mut Add<'_>,
) -> Result<()> {
    let size = cfg.omlx_deepseek_v41.tensor_shard.size;
    let (l, start) = (rows as i32, context as i32);
    let window = cfg.window() as i32;
    let heads = cfg.heads_local(size) as i32;
    let old = start.min(window);
    let rope = cfg.rope_head_dim() as i32 / 2;
    let scale = f64::from(HEAD_DIM).powf(-0.5) as f32;
    let (wi, slots) = window_idx(start, l, window, old);
    let wi = Array::from_slice(&wi, &[1, l, slots]);
    for ratio in [1, 2] {
        let pooled_rows = (context + rows) / ratio;
        let count = cfg.text_config.index_topk.min(pooled_rows);
        let s = AttnShape {
            rows: l,
            heads,
            dim: HEAD_DIM,
            window_rows: old + l,
            pooled_rows: pooled_rows as i32,
            window_slots: window,
            pooled_slots: count as i32,
        };
        let nax = takes_nax(&s);
        let meta = |op: &str| {
            json!({"op": op, "rows": rows, "context": context, "ratio": ratio, "keys": pooled_rows,
                   "tensor_unit": nax, "selection": "random"})
        };
        let name = |op: &str| format!("{op}/{rows}/{context}/r{ratio}");
        let q = |i| noise.acts(&[1, l, heads, HEAD_DIM], i);
        let table = |i| noise.floats(&[l, rope], Dtype::F32, 1.0, i);
        let sink = noise.floats(&[heads], Dtype::F32, 1.0, 3)?;
        let kv = noise.packed(s.window_rows, Packed::Window, 1)?;
        let pooled = noise.packed(s.pooled_rows, Packed::Pooled, 2)?;
        // An id past a row's causal limit is masked by the kernels, as a real -1.
        let ci = ascending(rows, count, pooled_rows, 5);
        let k = ak.clone();
        let ratio = ratio as i32;
        let (cos, sin) = (table(21)?, table(22)?);
        let packed = [&kv, &pooled, &wi, &ci, &sink, &cos, &sin].map(Array::clone);
        add(
            name("attention+unpack"),
            meta("attention+unpack"),
            (0..2)
                .map(|i| Ok([vec![q(i)?], packed.to_vec()].concat()))
                .collect::<Result<_>>()?,
            Box::new(move |_, x, _| {
                let [q, kv, pooled, wi, ci, sink, cos, sin] = x else {
                    anyhow::bail!("the attention's inputs");
                };
                Ok(vec![k.attention(
                    q, cos, sin, kv, pooled, &mut None, wi, ci, sink, scale, start, ratio, window,
                )?])
            }),
        )?;
        if !nax {
            continue;
        }
        let k = ak.clone();
        add(
            name("unpack KV"),
            meta("unpack KV"),
            vec![vec![kv.clone(), pooled.clone()]],
            Box::new(move |_, x, _| {
                let (a, b) = k.unpack_kv_rows(&x[0], &x[1])?;
                Ok(vec![a, b])
            }),
        )?;
        let spec = nax_spec(&s, start, window, ratio, scale)?;
        let kernel = NAX.build()?;
        let topk = ops::reshape(&ops::astype(&ci, Dtype::U32)?, &[l, s.pooled_slots])?;
        let unpacked = [
            noise.acts(&[s.window_rows, HEAD_DIM], 11)?,
            noise.acts(&[s.pooled_rows, HEAD_DIM], 12)?,
            topk,
            sink,
            cos,
            sin,
        ];
        let copies = (0..2)
            .map(|i| {
                let q = ops::reshape(&q(i)?, &[l, heads, HEAD_DIM])?;
                Ok([vec![q], unpacked.to_vec()].concat())
            })
            .collect::<Result<_>>()?;
        add(
            name("attention"),
            meta("attention"),
            copies,
            Box::new(move |_, x, _| spec.call(&kernel, &x.iter().collect::<Vec<_>>())),
        )?;
    }
    Ok(())
}

fn selection(
    cfg: &Config,
    noise: &Noise,
    ix: &Rc<IndexKernels>,
    layer: usize,
    rows: usize,
    context: usize,
    add: &mut Add<'_>,
) -> Result<()> {
    let t = &cfg.text_config;
    let size = cfg.omlx_deepseek_v41.tensor_shard.size;
    let ratio = cfg.compress_ratio(layer);
    let keys = (context + rows) / ratio;
    let count = t.index_topk.min(keys) as i32;
    let (block, start) = (t.candidate_block_size, context as i32);
    let source = cfg.candidate_source_layer();
    let blocks = t.candidate_topk_blocks.min(keys.div_ceil(block));
    let candidates = source.is_some_and(|s| layer > s);
    let radix = !candidates && keys >= 4096;
    // Split between the ranks from 256 rows, a full scan only past one of stock's groups.
    let split = rows >= 256 && (candidates || rows > radix_group(keys as i32) as usize);
    // The radix branch's rows on the tensor unit; without one the native scorer takes them all.
    let on_nax = rows - native_rows(rows as i32, keys as i32) as usize;
    let nax = radix && on_nax > 0;
    let (group, calls) = if candidates {
        (if split { rows / size } else { rows }, 1)
    } else if radix {
        let (whole, g) = if nax {
            (on_nax, nax_group(keys as i32))
        } else {
            (rows, radix_group(keys as i32))
        };
        // Whole blocks of the scorer; the chunk's last rows on the native scorer are the other rank's.
        let block = NAX_BLOCK_ROWS as usize;
        let part = rows.div_ceil(block).div_ceil(size) * block;
        let mine = if split { part } else { whole };
        let g = g as usize;
        (g.min(mine), mine.div_ceil(g))
    } else {
        let g = 512.min((1 << 20) / keys.max(1)).max(16);
        (g.min(rows), rows.div_ceil(g))
    };
    let g = group as i32;
    let (heads, dim) = (t.index_n_heads as i32, cfg.index_head_dim() as i32);
    let ratio = ratio as i32;
    let meta = |op: &str| {
        json!({"op": op, "layer": layer, "rows": rows, "context": context, "keys": keys, "group": group,
               "calls": calls, "radix": radix, "values": "random"})
    };
    let name = |op: &str| format!("L{layer} {op}/{rows}/{context}");
    let q = |i| noise.acts(&[1, g, heads, dim], i);
    let packed = noise.packed(keys as i32, Packed::Index, 9)?;
    let head = ops::abs(&noise.floats(&[1, g, heads], Dtype::F32, 1.0, 8)?)?;
    if candidates {
        // Ascending keys, eight to a block, as layer 20's blocks give them.
        let ids = ascending(group, blocks, keys.div_ceil(block), 4);
        let first = ops::multiply(&ids, &Array::from_slice(&[block as i32], &[1]))?;
        let step = ops::arange(0., block as f64, 1., Dtype::I32)?;
        let cand = ops::add(&ops::expand_dims(&first, &[-1])?, &step)?;
        let cand = ops::contiguous(&ops::reshape(&cand, &[1, g, -1])?)?;
        let count = count.min(cand.shape()[2]);
        let score = move |k: &IndexKernels, x: &[Array]| {
            k.scores(&x[0], &x[1], &x[2], start, ratio, Some(&x[3]), 0)
        };
        let inputs = [packed, head, cand.clone()];
        let copies = (0..2)
            .map(|i| Ok([vec![q(i)?], inputs.to_vec()].concat()))
            .collect::<Result<Vec<_>>>()?;
        let scores = score(ix, &copies[0])?;
        let k = ix.clone();
        add(
            name("candidate scores"),
            meta("candidate scores"),
            copies,
            Box::new(move |_, x, _| Ok(vec![score(&k, x)?])),
        )?;
        let k = ix.clone();
        return add(
            name("index_select"),
            meta("index_select"),
            vec![vec![scores, cand]],
            Box::new(move |_, x, _| Ok(vec![k.index_select(&x[0], count, Some(&x[1]))?])),
        );
    }
    // Prepared once for the tensor unit's groups on the radix branch, with every call's scores in the scan.
    let int8 = Rc::new(Int8Kernels::new()?);
    let copies = if nax {
        let (k, kernels) = (int8.clone(), ix.clone());
        let prepare = move |x: &[Array]| -> Result<Vec<Array>> {
            let keys = k.keys(&x[0], kernels.unpack_keys(&x[0])?)?;
            let q = k.queries(&x[1])?;
            // The chain orders its repetitions by the first output, so a kernel has to have made it.
            Ok(vec![
                q.int8,
                q.scales,
                q.values,
                keys.int8,
                keys.scales,
                keys.values,
            ])
        };
        // Queries are 4-bit values with scales, as the keys are.
        let q = |rows: i32, seed| {
            let q = ix.unpack_keys(&noise.packed(rows * heads, Packed::Index, seed)?)?;
            ops::reshape(&q, &[1, rows, heads, dim])
        };
        let copies = (0..2)
            .map(|i| Ok([prepare(&[packed.clone(), q(g, i)?])?, vec![head.clone()]].concat()))
            .collect::<Result<Vec<_>>>()?;
        let mut once = meta("unpack");
        once["calls"] = json!(1);
        add(
            name("unpack"),
            once,
            vec![vec![packed, q(g * calls as i32, 2)?]],
            Box::new(move |_, x, _| prepare(x)),
        )?;
        copies
    } else {
        (0..2)
            .map(|i| Ok(vec![q(i)?, packed.clone(), head.clone()]))
            .collect::<Result<Vec<_>>>()?
    };
    let score = move |k: &IndexKernels, x: &[Array]| {
        if nax {
            let operand = |x: &[Array]| Operand {
                int8: x[0].clone(),
                scales: x[1].clone(),
                values: x[2].clone(),
            };
            int8.scores(&operand(&x[..3]), &operand(&x[3..6]), &x[6], start, ratio)
        } else if radix {
            let s = k.native_scores(&x[0], &x[1], &x[2], start, ratio, None, 0)?;
            ops::astype(&s, Dtype::BF16)
        } else {
            k.scores(&x[0], &x[1], &x[2], start, ratio, None, 0)
        }
    };
    let scores = score(ix, &copies[0])?;
    let k = ix.clone();
    add(
        name("scores"),
        meta("scores"),
        copies,
        Box::new(move |_, x, _| Ok(vec![score(&k, x)?])),
    )?;
    let k = ix.clone();
    add(
        name("select"),
        meta("select"),
        vec![vec![scores.clone()]],
        Box::new(move |_, x, _| {
            Ok(vec![if radix {
                k.index_select(&x[0], count, None)?
            } else {
                let (v, i) = k.tile_topk(&x[0], count, &TileArgs::keys(0))?;
                finish(&v, &i)?
            }])
        }),
    )?;
    if source == Some(layer) {
        let k = ix.clone();
        let (block, blocks) = (block as i32, blocks as i32);
        add(
            name("blocks"),
            meta("blocks"),
            vec![vec![scores]],
            Box::new(move |_, x, _| {
                Ok(vec![if radix {
                    let max = k.block_max(&x[0], block, start, ratio)?;
                    k.index_select(&max, blocks, None)?
                } else {
                    let args = TileArgs {
                        offset: 0,
                        block_size: block,
                        force_latest: true,
                        start,
                        ratio,
                    };
                    let (v, i) = k.tile_topk(&x[0], blocks, &args)?;
                    finish(&v, &i)?
                }])
            }),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::tests::{check, layers};
    use super::*;

    #[test]
    fn glue_runs() -> Result<()> {
        let _g = leo_mlx::test::gpu_lock();
        let c = glue(&layers(&[3, 21])?, &Routes::random(6), &[64])?;
        assert_eq!(c.len(), 23);
        check(&c)
    }

    #[test]
    fn index_runs() -> Result<()> {
        let _g = leo_mlx::test::gpu_lock();
        let cfg = Config::from_dir(&leo_paths::reduced_model())?;
        let c = index(&cfg, &[64], &[0, 9000, 40_000])?;
        for key in [
            "attention/64/9000/r1",
            "L2 unpack/64/9000",
            "L2 scores/64/9000",
            "L20 blocks/64/0",
            "L24 index_select/64/9000",
        ] {
            assert!(c.iter().any(|c| c.key == key), "no {key}");
        }
        // 64 rows see at most 32,768 pooled rows on the tensor unit.
        assert!(!c.iter().any(|c| c.key == "attention/64/40000/r1"));
        check(&c)?;
        // Fewer than 64 rows: the radix branch without the tensor unit.
        let c = index(&cfg, &[32], &[9000])?;
        let has = |key: &str| c.iter().any(|c| c.key == key);
        assert!(has("L2 scores/32/9000") && has("L20 blocks/32/9000"));
        assert!(!has("L2 unpack/32/9000"));
        check(&c)
    }
}
