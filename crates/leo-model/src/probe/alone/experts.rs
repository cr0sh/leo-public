//! The routed experts' tile scan, gate and up, and down, each alone on given routes and real weights.

use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context, Result, ensure};
use leo_mlx::moe_nax::{Plan, Routing};
use leo_mlx::{Array, eval};
use serde_json::{Value, json};

use super::{Case, Layers, Noise, mxfp, pair};
use crate::prefill::PrefillFfn;

/// Expert ids per row for each layer: from `probe prefill --dump-routes`, or random.
pub struct Routes {
    topk: usize,
    /// Layer -> ids [rows, topk], token-major. Empty: random routes.
    layers: BTreeMap<usize, Vec<u32>>,
}

impl Routes {
    /// Uniformly random routes (tests, and runs without a dump).
    pub fn random(topk: usize) -> Self {
        Self {
            topk,
            layers: BTreeMap::new(),
        }
    }

    /// The longest pass in the dump `dir`, its chunks joined in order. The router sees one row at a time, so the head of
    /// a pass is what a shorter chunk would route.
    pub fn read(dir: &Path) -> Result<Self> {
        let index = dir.join("index.json");
        let index: Value = serde_json::from_slice(
            &std::fs::read(&index).with_context(|| format!("reading {}", index.display()))?,
        )?;
        let entries = index["entries"]
            .as_array()
            .context("a dump without entries")?;
        let num = |e: &Value, k: &str| e[k].as_u64().with_context(|| format!("dump entry's {k}"));
        let mut longest = (0, 0);
        for e in entries {
            longest = longest.max((num(e, "prompt_rows")?, num(e, "ctx")?));
        }
        let mut files = BTreeMap::new();
        let mut topk = 0;
        for e in entries {
            if (num(e, "prompt_rows")?, num(e, "ctx")?) == longest {
                topk = num(e, "topk")? as usize;
                files.insert(
                    (num(e, "layer")? as usize, num(e, "chunk")?),
                    e["file"].as_str().context("dump entry's file")?.to_owned(),
                );
            }
        }
        ensure!(topk > 0, "an empty route dump");
        let mut layers = BTreeMap::<usize, Vec<u32>>::new();
        for ((layer, _), file) in files {
            let raw = std::fs::read(dir.join(&file)).with_context(|| format!("reading {file}"))?;
            let (words, rest) = raw.as_chunks::<4>();
            ensure!(rest.is_empty(), "{file}: not u32");
            layers
                .entry(layer)
                .or_default()
                .extend(words.iter().map(|w| u32::from_le_bytes(*w)));
        }
        Ok(Self { topk, layers })
    }

    pub fn kind(&self) -> &'static str {
        if self.layers.is_empty() {
            "random"
        } else {
            "real"
        }
    }

    /// The first `rows` rows of `layer`, of `experts` experts; None when the dump has fewer.
    pub(super) fn ids(&self, layer: usize, rows: usize, experts: u32) -> Result<Option<Vec<u32>>> {
        if self.layers.is_empty() {
            let mut rng = super::super::Rng::new(1 + layer as u64);
            let mut ids = Vec::with_capacity(rows * self.topk);
            for _ in 0..rows {
                let row = ids.len();
                while ids.len() < row + self.topk {
                    let e = (rng.next_u64() >> 32) as u32 % experts;
                    if !ids[row..].contains(&e) {
                        ids.push(e);
                    }
                }
            }
            return Ok(Some(ids));
        }
        let all = self
            .layers
            .get(&layer)
            .with_context(|| format!("the dump has no layer {layer}"))?;
        ensure!(all.iter().all(|&e| e < experts), "an expert past {experts}");
        Ok(all.get(..rows * self.topk).map(<[u32]>::to_vec))
    }
}

/// Tiles of at most `height` rows that the experts' routes make, and the experts with any.
fn tiles(ids: &[u32], experts: usize, height: usize) -> (usize, usize) {
    let mut n = vec![0usize; experts];
    for &e in ids {
        n[e as usize] += 1;
    }
    (
        n.iter().map(|n| n.div_ceil(height)).sum(),
        n.iter().filter(|&&n| n > 0).count(),
    )
}

/// One layer's calls: routes sorted, tiles found, activations random.
struct Call {
    ids: Array,
    token: Array,
    routing: Routing,
    x: Array,
    y: Array,
    up: Vec<Array>,
    down: Vec<Array>,
}

/// The three kernels at each of `rows` over the layers of `w`. Sizes the dump cannot fill are left out.
pub fn experts(w: &Layers, routes: &Routes, rows: &[usize]) -> Result<Vec<Case>> {
    let f = Rc::new(PrefillFfn::new(crate::decode::ffn_dims(&w.cfg, w.size)?)?);
    let noise = Noise::new()?;
    let d = &f.dims;
    let weights: Vec<(Vec<Array>, Vec<Array>)> = w
        .layers
        .iter()
        .map(|(_, l)| {
            let up = [pair(&l.ffn.experts_w1), pair(&l.ffn.experts_w3)].concat();
            (up, pair(&l.ffn.experts_w2).to_vec())
        })
        .collect();
    let mut out = Vec::new();
    for &l in rows {
        let mut calls = Vec::new();
        let (mut t64, mut t16, mut active) = (vec![], vec![], vec![]);
        let n = l * d.topk as usize;
        let plan = Plan::pick(n as i32, d.n_experts, d.dim, 2 * d.inter);
        for (i, (layer, _)) in w.layers.iter().enumerate() {
            let Some(ids) = routes.ids(*layer, l, d.n_experts as u32)? else {
                break;
            };
            for (height, v) in [(64, &mut t64), (16, &mut t16)] {
                let (t, a) = tiles(&ids, d.n_experts as usize, height);
                v.push(t);
                if height == 64 {
                    active.push(a);
                }
            }
            let s = Sorted::new(&ids, d.topk as usize);
            let routing = f.nax.routing(&s.ids, d.n_experts, plan)?;
            let [a, b] = routing.outputs();
            eval(&[&a, &b])?;
            calls.push(Call {
                ids: s.ids,
                token: s.token,
                routing,
                x: noise.acts(&[l as i32, 1, d.dim], i as u32)?,
                y: noise.acts(&[n as i32, 1, d.inter], 20 + i as u32)?,
                up: weights[i].0.clone(),
                down: weights[i].1.clone(),
            });
        }
        if calls.len() < w.layers.len() {
            continue;
        }
        let expert = |v: &[Array]| v.iter().map(super::bytes).sum::<usize>() / d.n_experts as usize;
        let (up, down) = (expert(&weights[0].0), expert(&weights[0].1));
        let meta = |op: &str, weight: usize| {
            json!({"op": op, "rows": l, "layers": w.ids(), "routes": routes.kind(),
                   "activations": "random", "plan": plan.describe(), "active": active, "tiles64": t64,
                   "tiles16": t16, "expert_bytes": weight})
        };
        let calls = Rc::new(calls);
        let c = calls.clone();
        let copies = |g: fn(&Call) -> Vec<Array>| calls.iter().map(g).collect::<Vec<_>>();
        let experts = d.n_experts;
        let mut push = |op: &str, bytes, inputs, build: super::Build| {
            let key = format!("{op}/{l}");
            out.push(Case::new(key, "probe", meta(op, bytes), inputs, build)?);
            anyhow::Ok(())
        };
        let g = f.clone();
        push(
            "scan",
            0,
            copies(|c| vec![c.ids.clone()]),
            Box::new(move |_, x, _| Ok(g.nax.routing(&x[0], experts, plan)?.outputs().to_vec())),
        )?;
        let (g, at) = (f.clone(), c.clone());
        push(
            "gate_up",
            up,
            copies(|c| [vec![c.x.clone(), c.token.clone()], c.up.clone()].concat()),
            Box::new(move |rep, x, _| {
                let rt = &at[rep % at.len()].routing;
                let (gate, up) =
                    g.nax
                        .gate_up(rt, &x[0], &x[1], &mxfp(&x[2..4], 4), &mxfp(&x[4..], 4))?;
                Ok(vec![gate, up])
            }),
        )?;
        let g = f.clone();
        push(
            "down",
            down,
            copies(|c| [vec![c.y.clone()], c.down.clone()].concat()),
            Box::new(move |rep, x, _| {
                let rt = &c[rep % c.len()].routing;
                Ok(vec![g.nax.down(rt, &x[0], &mxfp(&x[1..], 4))?])
            }),
        )?;
    }
    Ok(out)
}

/// Routes sorted by expert, as the prefill's `sort_routes` gives them.
pub(super) struct Sorted {
    /// u32 [routes]: the experts, ascending.
    pub ids: Array,
    /// u32 [routes]: each sorted route's row.
    pub token: Array,
    /// u32 [routes]: each route's place in the sorted order.
    pub inverse: Array,
}

impl Sorted {
    pub(super) fn new(ids: &[u32], topk: usize) -> Self {
        let mut order: Vec<u32> = (0..ids.len() as u32).collect();
        order.sort_by_key(|&r| ids[r as usize]);
        let mut inverse = vec![0u32; ids.len()];
        for (i, &r) in order.iter().enumerate() {
            inverse[r as usize] = i as u32;
        }
        let array = |v: Vec<u32>| Array::from_slice(&v, &[ids.len() as i32]);
        Self {
            token: array(order.iter().map(|&r| r / topk as u32).collect()),
            ids: array(order.iter().map(|&r| ids[r as usize]).collect()),
            inverse: array(inverse),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{check, layers};
    use super::*;

    #[test]
    fn tiles_count_partial_ones() {
        // Expert 0: 65 routes, expert 2: 16.
        let ids: Vec<u32> = [vec![0; 65], vec![2; 16]].concat();
        assert_eq!(tiles(&ids, 4, 64), (3, 2));
        assert_eq!(tiles(&ids, 4, 16), (6, 2));
    }

    #[test]
    fn a_dump_is_read_in_chunk_order() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut entries = vec![];
        for (rows, chunk, layer, first) in [(4, 0, 3, 0u32), (4, 1, 3, 8), (2, 0, 3, 90)] {
            let file = format!("{rows}-{chunk}-{layer}");
            let raw: Vec<u8> = (first..first + 8).flat_map(u32::to_le_bytes).collect();
            std::fs::write(dir.path().join(&file), raw)?;
            entries.push(
                json!({"file": file, "prompt_rows": rows, "ctx": 0, "chunk": chunk, "layer": layer,
                                "rows": 2, "topk": 4}),
            );
        }
        std::fs::write(
            dir.path().join("index.json"),
            json!({"entries": entries}).to_string(),
        )?;
        let r = Routes::read(dir.path())?;
        assert_eq!(r.ids(3, 4, 99)?.unwrap(), (0..16).collect::<Vec<_>>());
        assert!(r.ids(3, 5, 99)?.is_none() && r.ids(4, 1, 99).is_err() && r.ids(3, 4, 9).is_err());
        assert_eq!(r.kind(), "real");
        Ok(())
    }

    #[test]
    fn experts_run() -> Result<()> {
        let _g = leo_mlx::test::gpu_lock();
        let w = layers(&[3, 21])?;
        let c = experts(&w, &Routes::random(6), &[64, 100])?;
        assert_eq!(c.len(), 6);
        check(&c)
    }
}
