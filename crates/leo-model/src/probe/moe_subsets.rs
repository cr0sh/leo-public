//! The grouped MoE's `up` and `down` alone, on subsets of the rows of a recorded verify block: with the row count held,
//! subsets with few and with many weight passes separate the cost of an expert from that of a repeated pass and of a
//! route. The scores, activations and routes are the block's own.
//!
//! For each layer and row count a seeded greedy search swaps rows to minimise or maximise the stage's weight passes
//! P = sum of ceil(routes / h) over its experts, or the repeated ones P - U (U: distinct experts), h = 2 for `up` and 4
//! for `down`. `plan`, and for `down` the `up`, run before the timing. The chain of a case goes through the smallest input
//! of its kernel: [`LINK`] is that copy alone.

use std::{collections::BTreeMap, rc::Rc};

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, eval, ops};

use super::{
    Rng,
    arms::{Dispatch, copy_stub},
    controls::{Control, compare},
    products::int,
};
use crate::kernels::{
    def::Spec,
    ffn::FfnDims,
    moe_grouped::{DOWN, PLAN, UP, grouped_down_spec, grouped_up_spec, plan_spec},
};

pub const LINK: &str = "moe-link";
/// Row counts beside the whole block's.
const ROWS: [usize; 4] = [16, 17, 20, 24];
/// Searches from other rows; the best counts.
const STARTS: usize = 4;

/// One chain over the layers.
#[derive(Default)]
pub struct StageCase {
    /// `moe-up`, `moe-down` or [`LINK`].
    pub name: &'static str,
    /// Row count and subset, e.g. `n17:min-p`.
    pub key: String,
    pub rows: usize,
    pub layers: Vec<usize>,
    /// Per layer: distinct experts U, weight passes P and the rows taken.
    pub distinct: Vec<usize>,
    pub passes: Vec<usize>,
    pub subset: Vec<Vec<usize>>,
    pub chain: Vec<Control>,
}

/// A production kernel on prepared inputs, ordered through a copy of one of them.
pub struct Stage {
    /// None: the copy alone.
    kernel: Option<(Rc<MetalKernel>, Spec)>,
    inputs: Vec<Array>,
    link: usize,
    expected: Option<Array>,
    pub(super) bytes: usize,
}

impl Stage {
    pub(super) fn call(&self, dep: Option<&Array>) -> Result<Array> {
        let mut inputs: Vec<_> = self.inputs.iter().collect();
        let linked;
        if let Some(dep) = dep {
            linked = copy_stub(&[dep], &self.inputs[self.link..=self.link])?;
            inputs[self.link] = &linked[0];
        }
        match &self.kernel {
            Some((kernel, spec)) => {
                let out = spec.untapped(kernel, &inputs)?;
                Ok(out.into_iter().next().expect("one output"))
            }
            None => Ok(inputs[self.link].clone()),
        }
    }

    pub(super) fn validate(&self) -> Result<()> {
        let out = self.call(None)?;
        match &self.expected {
            Some(want) => compare(&[out], std::slice::from_ref(want)),
            None => Ok(()),
        }
    }
}

/// What a layer of the block recorded.
struct Layer<'a> {
    layer: usize,
    dims: FfnDims,
    /// The routed experts, by row and slot.
    ids: Vec<i32>,
    plan: &'a [Array],
    up: (&'a [Array], &'a [Array]),
    down: (&'a [Array], &'a [Array]),
}

/// The routes per expert of a set of rows, with U and P.
struct Tally<'a> {
    ids: &'a [i32],
    topk: usize,
    /// The most routes per weight pass.
    most: usize,
    routes: Vec<usize>,
    distinct: usize,
    passes: usize,
    /// The sum of the squared routes: how far the rows share experts.
    shared: usize,
}

impl<'a> Tally<'a> {
    fn new(l: &'a Layer<'_>, most: usize, rows: &[usize]) -> Self {
        let mut t = Self {
            ids: &l.ids,
            topk: l.dims.topk as usize,
            most,
            routes: vec![0; l.dims.n_experts as usize],
            distinct: 0,
            passes: 0,
            shared: 0,
        };
        rows.iter().for_each(|&r| t.add(r));
        t
    }

    fn add(&mut self, row: usize) {
        for &e in &self.ids[row * self.topk..(row + 1) * self.topk] {
            let c = &mut self.routes[e as usize];
            self.distinct += usize::from(*c == 0);
            self.passes += usize::from(c.is_multiple_of(self.most));
            self.shared += 2 * *c + 1;
            *c += 1;
        }
    }

    fn remove(&mut self, row: usize) {
        for &e in &self.ids[row * self.topk..(row + 1) * self.topk] {
            let c = &mut self.routes[e as usize];
            *c -= 1;
            self.shared -= 2 * *c + 1;
            self.distinct -= usize::from(*c == 0);
            self.passes -= usize::from(c.is_multiple_of(self.most));
        }
    }
}

/// `n` of the block's rows, ascending, whose `score` no exchange of one row lowers: the lowest of a few searches. A score's
/// second part breaks ties: an exchange often changes no pass and yet leads to one that does.
fn search(
    l: &Layer<'_>,
    n: usize,
    most: usize,
    rng: &mut Rng,
    score: impl Fn(&Tally<'_>) -> (i64, i64),
) -> Vec<usize> {
    let block = l.ids.len() / l.dims.topk as usize;
    let mut best: Option<((i64, i64), Vec<usize>)> = None;
    for _ in 0..STARTS {
        let mut all: Vec<usize> = (0..block).collect();
        for i in (1..block).rev() {
            all.swap(i, rng.next_u64() as usize % (i + 1));
        }
        let mut tally = Tally::new(l, most, &all[..n]);
        let mut now = score(&tally);
        loop {
            let mut swap = None;
            for i in 0..n {
                tally.remove(all[i]);
                for (j, &other) in all.iter().enumerate().skip(n) {
                    tally.add(other);
                    let new = score(&tally);
                    tally.remove(other);
                    if new < now {
                        (now, swap) = (new, Some((i, j)));
                    }
                }
                tally.add(all[i]);
            }
            let Some((i, j)) = swap else { break };
            tally.remove(all[i]);
            tally.add(all[j]);
            all.swap(i, j);
        }
        if best.as_ref().is_none_or(|(b, _)| now < *b) {
            all.truncate(n);
            all.sort_unstable();
            best = Some((now, all));
        }
    }
    best.expect("a search").1
}

/// Rows `rows` of `a`, whose rows have `width` values.
fn gather(a: &Array, width: i32, rows: &[usize]) -> Result<Array> {
    let index: Vec<i32> = rows.iter().map(|&r| int(r)).collect::<Result<_>>()?;
    let index = Array::from_slice(&index, &[int(rows.len())?]);
    let rows = ops::take(&ops::reshape(a, &[-1, width])?, &index, 0)?;
    ops::contiguous(&ops::reshape(&rows, &[-1])?)
}

/// The cases of the grouped MoE of a recorded block with one plan per layer. `trims`: per row count, the rows that
/// production's cap would keep (skipped where absent). The keys and rows are functions of the routes, the same on both ranks.
pub fn cases<'a>(
    census: &[Dispatch],
    captured: impl Fn(usize) -> Option<(&'a [Array], &'a [Array])>,
    trims: &BTreeMap<usize, Vec<usize>>,
) -> Result<Vec<StageCase>> {
    let layers = recorded(census, captured)?;
    let kernels = [&PLAN, &UP, &DOWN].map(|k| k.build().map(Rc::new));
    let [plan, up, down] = kernels;
    let (plan, up, down) = (plan?, up?, down?);
    let all = layers.first().context("no grouped MoE in the block")?;
    let block = all.ids.len() / all.dims.topk as usize;

    let mut out = Vec::new();
    for (name, most, kernel) in [("moe-up", 2usize, &up), ("moe-down", 4, &down)] {
        let mut keys = vec![(block, "all")];
        for n in ROWS.into_iter().filter(|&n| n < block) {
            for kind in ["min-p", "max-p", "min-repeat", "max-repeat"] {
                keys.push((n, kind));
            }
            if trims.contains_key(&n) {
                keys.push((n, "trim"));
            }
        }
        for (n, kind) in keys {
            let mut case = StageCase {
                name,
                key: format!("n{n}:{kind}"),
                rows: n,
                ..StageCase::default()
            };
            for l in &layers {
                let score = |t: &Tally<'_>| {
                    let (p, repeat) = (t.passes as i64, (t.passes - t.distinct) as i64);
                    let shared = t.shared as i64;
                    match kind {
                        "min-p" => (p, -shared),
                        "max-p" => (-p, shared),
                        "min-repeat" => (repeat, shared),
                        _ => (-repeat, -shared),
                    }
                };
                let rows = match kind {
                    "all" => (0..block).collect(),
                    "trim" => trims[&n].clone(),
                    _ => search(l, n, most, &mut Rng::new((l.layer + 1) as u64), score),
                };
                ensure!(rows.len() == n, "{} rows for {n}", rows.len());
                let tally = Tally::new(l, most, &rows);
                let (u, p) = (tally.distinct, tally.passes);
                let mut stage = l.stage(&rows, name == "moe-up", &plan, &up, kernel)?;
                // MXFP4 matrices with their scales, once per pass.
                let values = l.dims.dim as usize * l.dims.inter as usize;
                let matrices = if name == "moe-up" { 2 } else { 1 };
                stage.bytes = p * matrices * (values / 2 + values / 32);
                case.layers.push(l.layer);
                case.distinct.push(u);
                case.passes.push(p);
                case.subset.push(rows);
                case.chain.push(Control::Stage(Box::new(stage)));
            }
            out.push(case);
        }
    }
    // The copies that order the chains: of `up`'s clamp and of `down`'s counts.
    for (key, case) in [("up", 0), ("down", out.len() - 1)] {
        let copies = out[case].chain.iter().map(|c| match c {
            Control::Stage(s) => Control::Stage(Box::new(Stage {
                kernel: None,
                inputs: vec![s.inputs[s.link].clone()],
                link: 0,
                expected: None,
                bytes: 0,
            })),
            _ => unreachable!("a stage"),
        });
        out.push(StageCase {
            name: LINK,
            key: key.into(),
            rows: block,
            layers: out[case].layers.clone(),
            chain: copies.collect(),
            ..StageCase::default()
        });
    }
    Ok(out)
}

fn recorded<'a>(
    census: &[Dispatch],
    captured: impl Fn(usize) -> Option<(&'a [Array], &'a [Array])>,
) -> Result<Vec<Layer<'a>>> {
    let mut out = Vec::new();
    // Not the draft's stages, whose shared expert runs by rows.
    let trunk = || census.iter().filter(|d| d.stage.is_empty());
    for layer in trunk().filter(|d| d.kernel == PLAN.name).map(|d| d.layer) {
        let one = |kernel: &str| -> Result<_> {
            let mut calls = trunk().filter(|d| d.layer == layer && d.kernel == kernel);
            let (Some(d), None) = (calls.next(), calls.next()) else {
                anyhow::bail!("layer {layer} has not one {kernel}");
            };
            captured(d.ord).with_context(|| format!("{kernel} of layer {layer} not captured"))
        };
        let (plan, up, down) = (one(PLAN.name)?, one(UP.name)?, one(DOWN.name)?);
        let (w, w2) = (up.0[1].shape(), down.0[1].shape());
        let dims = FfnDims {
            dim: w[2] * 8,
            inter: w[1],
            n_experts: w[0],
            topk: plan.1[0].shape()[0] / (up.0[0].shape()[0] / (w[2] * 8)),
            // Not read by the grouped kernels' launches.
            hc: 0,
            sinkhorn_iters: 0,
            norm_eps: 0.,
            hc_eps: 0.,
            route_scale: 0.,
            swiglu_limit: 0.,
            gate_temp: 0.,
        };
        ensure!(w2[1] == dims.dim, "down weights {w2:?}");
        out.push(Layer {
            layer,
            ids: plan.1[0].to_vec::<i32>()?,
            dims,
            plan: plan.0,
            up,
            down,
        });
    }
    Ok(out)
}

impl Layer<'_> {
    fn stage(
        &self,
        rows: &[usize],
        is_up: bool,
        plan: &MetalKernel,
        up: &Rc<MetalKernel>,
        kernel: &Rc<MetalKernel>,
    ) -> Result<Stage> {
        let d = &self.dims;
        let n = int(rows.len())?;
        let scores = gather(&self.plan[0], d.n_experts, rows)?;
        let xq = gather(&self.up.0[0], d.dim, rows)?;
        let planned = plan_spec(d, n).untapped(plan, &[&scores, &self.plan[1], &self.plan[2]])?;
        let [idx, rw, order, items_u, items_d, counts]: [Array; 6] = planned
            .try_into()
            .map_err(|_| anyhow::anyhow!("plan outputs"))?;
        let topk = d.topk as usize;
        let want: Vec<i32> = rows
            .iter()
            .flat_map(|r| &self.ids[r * topk..(r + 1) * topk])
            .copied()
            .collect();
        ensure!(
            idx.to_vec::<i32>()? == want,
            "layer {}: the subset routes elsewhere",
            self.layer
        );
        // A route's outputs do not depend on the rows beside it.
        let routes: Vec<usize> = rows
            .iter()
            .flat_map(|r| (0..topk).map(move |s| r * topk + s))
            .collect();
        let hq = gather(&self.up.1[0], d.inter, &routes)?;
        let w = self.up.0;
        let inputs: Vec<Array> = [
            &xq, &w[1], &w[2], &w[3], &w[4], &rw, &w[6], &order, &items_u, &counts,
        ]
        .into_iter()
        .cloned()
        .collect();
        let spec = grouped_up_spec(d, n);
        if is_up {
            eval(&inputs.iter().chain([&hq]).collect::<Vec<_>>())?;
            return Ok(Stage {
                kernel: Some((kernel.clone(), spec)),
                bytes: 0,
                inputs,
                link: 6,
                expected: Some(hq),
            });
        }
        // `down` reads what `up` gives for these rows.
        let ran = spec.untapped(up, &inputs.iter().collect::<Vec<_>>())?;
        compare(&ran, std::slice::from_ref(&hq))?;
        let y = gather(&self.down.1[0], d.dim, &routes)?;
        let w = self.down.0;
        let inputs = vec![hq, w[1].clone(), w[2].clone(), order, items_d, counts];
        eval(&inputs.iter().chain([&y]).collect::<Vec<_>>())?;
        ensure!(y.dtype() == Dtype::F32, "down writes {:?}", y.dtype());
        Ok(Stage {
            kernel: Some((kernel.clone(), grouped_down_spec(d, n))),
            inputs,
            link: 5,
            expected: Some(y),
            bytes: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(ids: Vec<i32>, topk: i32, n_experts: i32) -> Layer<'static> {
        Layer {
            layer: 0,
            dims: FfnDims {
                topk,
                n_experts,
                ..crate::kernels::ffn::tests::reduced_dims()
            },
            ids,
            plan: &[],
            up: (&[], &[]),
            down: (&[], &[]),
        }
    }

    /// The tally of any rows is the count from scratch, and the searches reach the extremes of a block where they are
    /// known: rows 0 to 3 share their experts, rows 4 to 7 share none.
    #[test]
    fn searches_find_the_extremes() {
        let mut ids: Vec<i32> = [0, 1].repeat(4);
        ids.extend(2..10);
        let l = layer(ids, 2, 10);
        let mut t = Tally::new(&l, 2, &[0, 1, 2, 5]);
        assert_eq!((t.distinct, t.passes), (4, 6));
        t.remove(1);
        t.add(7);
        assert_eq!((t.distinct, t.passes), (6, 6));
        let find = |score: fn(&Tally<'_>) -> (i64, i64)| {
            let rows = search(&l, 4, 2, &mut Rng::new(1), score);
            assert!(rows.is_sorted() && rows.len() == 4);
            let t = Tally::new(&l, 2, &rows);
            (t.distinct, t.passes)
        };
        assert_eq!(find(|t| (t.passes as i64, -(t.shared as i64))), (2, 4));
        assert_eq!(find(|t| (-(t.distinct as i64), 0)).0, 8);
        let (u, p) = find(|t| (t.distinct as i64 - t.passes as i64, -(t.shared as i64)));
        assert_eq!(p - u, 2);
    }
}
