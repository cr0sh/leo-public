//! What each stage of a marked pass reads and writes, taken from the graph as it is built: logical bytes by where they
//! come from, multiply-adds, and the experts its routes touch.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use anyhow::Result;
use leo_mlx::stage::Marks;
use leo_mlx::{Array, Dtype, graph};
use serde::Serialize;

use crate::Model;

/// The model's weights as the prefill reads them, by array identity.
#[derive(Clone)]
pub struct Weights {
    ids: Rc<HashSet<usize>>,
    window: u64,
}

impl Weights {
    pub fn of(m: &Model) -> Self {
        let mut v: Vec<&Array> = vec![&m.embed];
        for l in &m.layers {
            let (a, f) = (&l.attn, &l.ffn);
            v.extend([&a.attn_norm, &a.hc_attn_fn, &a.hc_attn_base]);
            v.extend([&a.hc_attn_scale, &a.wo_a, &a.attn_sink, &a.q_norm]);
            v.extend([&a.kv_norm, &f.ffn_norm, &f.hc_ffn_fn, &f.hc_ffn_base]);
            v.push(&f.hc_ffn_scale);
            for p in [&a.wq_a, &a.wq_b, &a.wkv, &a.wo_b] {
                v.extend([&p.weight, &p.scales]);
            }
            if let Some(c) = &a.compressor {
                v.extend([&c.wkv, &c.norm]);
                v.extend([&c.wkv32, &c.wgate32].into_iter().flatten());
            }
            if let Some(i) = &a.indexer {
                v.extend([&i.wq_b.weight, &i.wq_b.scales, &i.weights_proj]);
                v.extend([&i.wk, &i.k_norm].into_iter().flatten());
            }
        }
        for f in &m.stages.ffn_w {
            v.extend([&f.gate_weight, &f.gate_bias]);
            for p in [&f.experts_w1, &f.experts_w3, &f.experts_w2] {
                v.extend([&p.weight, &p.scales]);
            }
            let shared = [
                &f.shared_experts_w1,
                &f.shared_experts_w3,
                &f.shared_experts_w2,
            ];
            for p in shared {
                v.extend([&p.weight, &p.scales]);
            }
        }
        v.extend(m.prefill.engram.weights());
        Self {
            ids: Rc::new(v.into_iter().map(graph::id).collect()),
            window: m.cfg.window() as u64,
        }
    }
}

/// An array a stage reads or writes.
#[derive(Clone, Debug, Serialize)]
pub struct Operand {
    /// The stage it comes from ("chunk/half/stage"), when a marked one; empty for outputs.
    pub from: String,
    /// `weights`, `residual`, `mixes`, `kv`, `index`, `rank sum`, `intermediate` (made by another stage of the half for
    /// this half alone), `other`.
    pub class: &'static str,
    pub shape: Vec<i32>,
    pub dtype: String,
    /// Of the whole array, once: neither the traffic nor what a view or a sparse read takes of it.
    pub bytes: u64,
}

/// One stage of one half.
#[derive(Clone, Debug, Serialize)]
pub struct Described {
    pub chunk: usize,
    pub half: usize,
    pub stage: &'static str,
    pub reads: Vec<Operand>,
    pub writes: Vec<Operand>,
    /// Multiply-adds of its matrix products; 0 for elementwise work.
    pub macs: u64,
    /// Routed experts with at least one row, of how many (`gate_up` and `down` read only those).
    pub experts: Option<(usize, usize)>,
}

fn elements(a: &Array) -> u64 {
    a.shape().iter().map(|&d| d.max(0) as u64).product()
}

fn operand(a: &Array, from: String, class: &'static str) -> Operand {
    Operand {
        from,
        class,
        shape: a.shape(),
        dtype: format!("{:?}", a.dtype()),
        bytes: elements(a) * a.dtype().size() as u64,
    }
}

/// The class of an array of `shape` that stage `name` makes, for a reader in the same half or a later one.
fn class(name: &str, shape: &[i32], same_half: bool) -> &'static str {
    match name {
        "embed" | "hc_post" | "engram_gate" => "residual",
        // The new streams, the half's input before its norm, and what its mixes are made of.
        "hc_turn" if shape.len() == 4 => "residual",
        "hc_mixes" => "mixes",
        "window_kv" | "cache_append" => "kv",
        "index_select" | "index_join" => "index",
        _ if same_half => "intermediate",
        _ => "other",
    }
}

struct Held {
    id: usize,
    label: String,
    /// Alive, so that no other array gets its identity.
    _array: Array,
    /// The half it was made in, counted over the pass; None: kept to the end.
    made: Option<usize>,
}

pub(super) struct Describe {
    weights: Weights,
    held: Vec<Held>,
    at: (usize, usize),
    halves: usize,
    routes: HashMap<(usize, usize), Array>,
    out: Vec<Described>,
}

/// Halves after which nothing reads a half's residual or mixes: one of the other chunk's lies between two of a chunk's.
const READ_WITHIN: usize = 6;

impl Describe {
    pub(super) fn new(weights: &Weights) -> Self {
        Self {
            weights: weights.clone(),
            held: Vec::new(),
            at: (0, 0),
            halves: 0,
            routes: HashMap::new(),
            out: Vec::new(),
        }
    }

    /// The stage `name` with these `outputs`, before its mark.
    pub(super) fn stage(
        &mut self,
        marks: &Marks,
        at: (usize, usize),
        name: &'static str,
        outputs: &[&Array],
    ) -> Result<()> {
        if self.at != at {
            self.at = at;
            self.halves += 1;
            let now = self.halves;
            self.held
                .retain(|h| h.made.is_none_or(|m| m + READ_WITHIN >= now));
        }
        let (chunk, half) = at;
        let here = format!("{chunk}/{half}/");
        let inputs = marks.inputs(outputs)?;
        let reads: Vec<Operand> = inputs
            .iter()
            .filter(|(a, _)| elements(a) > 0)
            .map(|(a, label)| {
                let id = graph::id(a);
                let held = || self.held.iter().rev().find(|h| h.id == id);
                let from = if label.is_empty() {
                    held().map(|h| h.label.clone()).unwrap_or_default()
                } else {
                    label.clone()
                };
                let class = match from.rsplit('/').next() {
                    Some(stage) if !stage.is_empty() => {
                        class(stage, &a.shape(), from.starts_with(&here))
                    }
                    _ if self.weights.ids.contains(&id) => "weights",
                    // Only a sum's consumer reads a bf16 array that no stage made.
                    _ if matches!(name, "hc_post" | "hc_turn") && a.dtype() == Dtype::BF16 => {
                        "rank sum"
                    }
                    _ => "other",
                };
                operand(a, from, class)
            })
            .collect();
        if name == "routes" {
            self.routes.insert(at, outputs[0].clone());
        }
        let made = match name {
            "embed" | "hc_post" | "hc_turn" | "engram_gate" | "hc_mixes" | "index_unpack" => {
                Some(Some(self.halves))
            }
            "window_kv" | "cache_append" | "index_select" | "index_join" => Some(None),
            _ => None,
        };
        if let Some(made) = made {
            self.held.extend(outputs.iter().map(|a| Held {
                id: graph::id(a),
                label: format!("{here}{name}"),
                _array: Array::clone(a),
                made,
            }));
        }
        self.out.push(Described {
            chunk,
            half,
            stage: name,
            macs: macs(name, &reads, outputs, self.weights.window),
            reads,
            writes: outputs
                .iter()
                .filter(|a| elements(a) > 0)
                .map(|a| operand(a, String::new(), class(name, &a.shape(), true)))
                .collect(),
            experts: None,
        });
        Ok(())
    }

    /// The stages, with the experts their routes touched (read back).
    pub(super) fn finish(&mut self) -> Result<Vec<Described>> {
        let mut touched = HashMap::new();
        for (at, idx) in &self.routes {
            let distinct: HashSet<u32> = idx.to_vec::<u32>()?.into_iter().collect();
            touched.insert(*at, distinct.len());
        }
        for d in &mut self.out {
            if matches!(d.stage, "gate_up" | "down") {
                let experts = d.reads.iter().find(|r| r.class == "weights");
                let all = experts.map_or(0, |r| r.shape[0] as usize);
                d.experts = touched.get(&(d.chunk, d.half)).map(|&n| (n, all));
            }
        }
        Ok(std::mem::take(&mut self.out))
    }
}

/// The multiply-adds of a stage's matrix products.
fn macs(name: &str, reads: &[Operand], outputs: &[&Array], window: u64) -> u64 {
    let out: u64 = outputs.iter().map(|a| elements(a)).sum();
    let last = |r: &Operand| r.shape.last().map_or(0, |&d| d as u64);
    let activation = |dtype: &str| {
        reads
            .iter()
            .find(|r| r.class != "weights" && r.dtype == dtype)
    };
    match name {
        // Every output element is one row times one weight row of the input's width.
        "gate_up" | "down" => out * activation("BF16").map_or(0, last),
        // Each query and head against its slots, once for the scores and once for the values.
        "attention" | "rope_attention" => {
            let selected = reads
                .iter()
                .find(|r| r.dtype == "I32" && r.shape.len() == 3);
            2 * out * (window + selected.map_or(0, last))
        }
        "index_scores" => {
            let query = reads
                .iter()
                .find(|r| r.dtype == "BF16" && r.shape.len() == 4);
            out * query.map_or(0, |q| q.shape[2..].iter().map(|&d| d as u64).product())
        }
        // Row lookups and elementwise products.
        "embed" | "engram_gate" => 0,
        _ => {
            let weights = reads.iter().filter(|r| {
                r.class == "weights" && r.shape.len() == 2 && r.dtype != "U8" // a scale per group
            });
            let rows = match activation("BF16").map(|r| r.shape.as_slice()) {
                Some([rows, _] | [_, rows, ..]) => *rows,
                _ => 0,
            };
            let packed = |r: &Operand| if r.dtype == "U32" { 4 } else { 1 };
            let per_row: u64 = weights
                .map(|r| r.shape.iter().map(|&d| d as u64).product::<u64>() * packed(r))
                .sum();
            per_row * rows as u64
        }
    }
}
