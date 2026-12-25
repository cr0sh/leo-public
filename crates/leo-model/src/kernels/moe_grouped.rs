//! Expert-grouped routed MoE for B rows (`kernels/leo/moe_grouped`): each distinct expert's weights are read once
//! for all the rows routed to it, instead of once per (row, slot) as `moe_up_nb` / `moe_down_routed_nb` do. The verify
//! MoE takes it from [`GROUPED_ROWS_TILES`] rows on the tiles' band ([`MoePath::Grouped`]) and from
//! [`GROUPED_ROWS_ROWS`] rows on the rows kernels' band ([`MoePath::GroupedRows`]); the draft pass, from 3 rows,
//! takes it with the shared expert on the rows kernels' arithmetic ([`Shared::Rows`], `MoePath::GroupedRows`:
//! `shared_up_rows` and `shared_down_rows`, the census rows kernels' `fp8_rows_nb` in chunks of rows, each row bitwise
//! `MoePath::Rows`).
//!
//! Dispatches after the gate (`v41_decode_moe_gate`, as the other paths):
//! - `plan` (one threadgroup): moe_up_nb's top-k and routing weights per row, then the routes grouped by expert and
//!   cut into work items of at most [`UP_ROUTES`] (up) / [`DOWN_ROUTES`] (down) routes of one expert, counted on the
//!   GPU; the grids are sized for the most items B rows can give and the threadgroups past the count exit;
//! - `shared_up` (the shared expert's up on `moe_up_nb_mma`'s tiles, 16 rows per threadgroup column; it reads only
//!   the gate's output, and also binds `plan`'s counts, unread, so that it runs behind `plan`'s barrier beside `up`:
//!   [`shared_up_spec`]);
//! - `up` (per (item, 32 inter rows): w1 and w3 of the expert against each of the item's routes in one pass, SwiGLU,
//!   routing weight, act_quant);
//! - `down` (per (dim rows, item): w2 against each route, bf16-rounded per route);
//! - `shared_down` (per 8 dim rows and block of 16 rows: the shared expert's down on `moe_down_shared_nb_mma`'s tiles;
//!   it reads only `shared_up`'s output, so it needs no ordering against `up` or `down`);
//! - `combine` (each row's routed slots summed in slot order, plus the shared down as the tiles add it).
//!
//! With the shared expert on the tensor unit ([`SharedOn::Native`], a ragged verify of two or more streams with 9 to 32 rows)
//! `shared_up` and `shared_down` are `kernels::dspark_verify::native::shared`'s, with a pack of the gate's rows before them;
//! the order and the other dispatches are the same. Its rows agree with the tiles' to rounding only.
//!
//! Every (row, slot) dot product keeps the rows kernels' lane split and accumulation order (`fp4_rows_mnv` shares the
//! weight decode and activation loads between vectors), and the shared expert runs the tiles' helpers, which give a row
//! the same value in any column tile; so every row of the output is bitwise [`MoePath::Tiles`] on any block of at most
//! 16 rows that holds it (`kernels/leo/moe_grouped/PROVENANCE.md`).
//!
//! [`GROUPED_ROWS_TILES`]: crate::kernels::dspark_verify::ffn::GROUPED_ROWS_TILES
//! [`GROUPED_ROWS_ROWS`]: crate::kernels::dspark_verify::ffn::GROUPED_ROWS_ROWS
//! [`MoePath::Grouped`]: crate::kernels::dspark_verify::ffn::MoePath::Grouped
//! [`MoePath::Tiles`]: crate::kernels::dspark_verify::ffn::MoePath::Tiles

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel};

use crate::kernels::def::{KernelDef, Spec, int_template, kernel_file};
use crate::kernels::dspark_verify::ffn::{MMA_MAX_ROWS, MoeWeights};
use crate::kernels::dspark_verify::native::{NativeProj, Operand};
use crate::kernels::ffn::FfnDims;

const HEADER: &str = concat!(
    include_str!("../../../../kernels/omlx/headers/decode_moe_fp4_fp8.h"),
    include_str!("../../../../kernels/leo/moe_grouped/moe_grouped.h")
);

macro_rules! grouped_def {
    ($name:literal, $file:literal, [$($i:literal),* $(,)?], [$($o:literal),* $(,)?]) => {
        KernelDef {
            name: $name,
            inputs: &[$($i),*],
            outputs: &[$($o),*],
            source: kernel_file!(concat!("leo/moe_grouped/", $file, ".metal")),
            header: Some(("leo/moe_grouped/moe_grouped.h", HEADER)),
        }
    };
}

pub(crate) const PLAN: KernelDef = grouped_def!(
    "leo_moe_grouped_plan",
    "plan",
    ["scores", "bias", "route_scale"],
    ["out_idx", "out_w", "order", "items_u", "items_d", "counts"]
);
// The shared expert's up takes plan's `counts` as an input it never reads (see [`shared_up_spec`]).
pub(crate) const SHARED_UP: KernelDef = grouped_def!(
    "leo_moe_grouped_shared_up",
    "shared_up",
    [
        "xq", "sw1", "ss1", "sb1", "sw3", "ss3", "sb3", "limit", "counts"
    ],
    ["hqs"]
);
pub(crate) const UP: KernelDef = grouped_def!(
    "leo_moe_grouped_up",
    "up",
    [
        "xq", "w1", "s1p", "w3", "s3p", "rw", "limit", "order", "items", "counts"
    ],
    ["hq"]
);
pub(crate) const DOWN: KernelDef = grouped_def!(
    "leo_moe_grouped_down",
    "down",
    ["hq", "w2", "s2p", "order", "items", "counts"],
    ["y"]
);
pub(crate) const SHARED_DOWN: KernelDef = grouped_def!(
    "leo_moe_grouped_shared_down",
    "shared_down",
    ["hqs", "sw2", "ss2", "sb2"],
    ["sd"]
);
const SHARED_UP_ROWS: KernelDef = grouped_def!(
    "leo_moe_grouped_shared_up_rows",
    "shared_up_rows",
    [
        "xq", "sw1", "ss1", "sb1", "sw3", "ss3", "sb3", "limit", "counts"
    ],
    ["hqs"]
);
const SHARED_DOWN_ROWS: KernelDef = grouped_def!(
    "leo_moe_grouped_shared_down_rows",
    "shared_down_rows",
    ["hqs", "sw2", "ss2", "sb2"],
    ["sd"]
);
const COMBINE: KernelDef = grouped_def!("leo_moe_grouped_combine", "combine", ["y", "sd"], ["out"]);

/// The most routes of one expert an `up` work item takes, all of them in one weight pass (one instantiation per
/// count; more made the kernel slower at every row count on decode routes, `kernels/leo/moe_grouped/PROVENANCE.md`).
pub(crate) const UP_ROUTES: i32 = 2;
/// The most routes of one expert a `down` work item takes.
pub(crate) const DOWN_ROUTES: i32 = 4;
/// Inter rows per `up` simdgroup from more than [`UP_FEW_ROWS`] rows (16 simdgroups: the 32 rows of an act_quant
/// block).
const UP_SG_ROWS: i32 = 2;
/// Up to this many rows, `up` takes one inter row per simdgroup (32 simdgroups on the same 32 rows). One is also faster
/// for a verify at 17 to 24 rows, but slower at 28 and 32 and no better for a draft (docs/design.md, "Grouped MoE: one
/// output row per SIMD group"). Which thread computes a row does not change its bits.
const UP_FEW_ROWS: i32 = 16;

/// Inter rows per `up` simdgroup at `nb` rows.
fn up_rows_per_sg(nb: i32) -> i32 {
    if nb <= UP_FEW_ROWS { 1 } else { UP_SG_ROWS }
}
/// Simdgroups per `down` threadgroup.
const DOWN_SG: i32 = 8;
/// Dim rows per `down` simdgroup.
const DOWN_SG_ROWS: i32 = 8;
/// Rows per threadgroup column of the shared expert's up on the rows kernels' arithmetic (`shared_up_rows`). Small
/// columns spread the shared expert over many threadgroups beside the routed work: at the draft's dims, 30 rows on
/// decode-like routes, the whole MoE took 0.58 ms with columns of 2 rows (up and down), 0.60-0.64 with 4 to 16, and
/// 0.80 with one column of all rows, the census kernels' shape (one Mac, 2026-12-05, best of 7).
const SHARED_UP_ROWS_CHUNK: i32 = 2;
/// Rows per threadgroup column of the shared expert's down on the rows kernels' arithmetic (`shared_down_rows`); as
/// [`SHARED_UP_ROWS_CHUNK`].
const SHARED_DOWN_ROWS_CHUNK: i32 = 2;
/// Rows per pass over the shared expert's weights on the rows kernels' arithmetic (the up's and down's columns).
pub(crate) const SHARED_ROWS_CHUNK: i32 = SHARED_UP_ROWS_CHUNK;
const _: () = assert!(SHARED_UP_ROWS_CHUNK == SHARED_DOWN_ROWS_CHUNK);
/// The most experts `plan` counts (one per thread of its 1024).
const MAX_EXPERTS: i32 = 1024;
/// The routes `plan`'s threadgroup memory holds: 40 rows (the most of a draft pass; a verify has 32) of 6. A probe's
/// larger block builds a pipeline of its own.
const PLAN_ROUTES: i32 = 240;
const PLAN_TPG: i32 = 1024;

fn u(v: i32) -> u32 {
    u32::try_from(v).expect("checked dimension")
}

/// The most work items B rows give with at most `ch` routes per item: an expert with c routes gives ⌈c / ch⌉ items,
/// at most 1 + (c - 1) / ch, and at most min(B · topk, n_experts) experts hold routes.
fn max_items(d: &FfnDims, nb: i32, ch: i32) -> i32 {
    let nr = nb * d.topk;
    let g = nr.min(d.n_experts);
    g + (nr - g) / ch
}

pub(crate) fn plan_spec(d: &FfnDims, nb: i32) -> Spec {
    let (ne, topk, f32_, i32_) = (d.n_experts, d.topk, Dtype::F32, Dtype::I32);
    let nr = nb * topk;
    Spec {
        inputs: vec![(vec![nb * ne], f32_), (vec![ne], f32_), (vec![1], f32_)],
        template: int_template([
            ("NE", ne),
            ("TOPK", topk),
            ("ROUTES", nr.max(PLAN_ROUTES)),
            ("CHU", UP_ROUTES),
            ("CHD", DOWN_ROUTES),
        ]),
        grid: [u(PLAN_TPG), 1, 1],
        threadgroup: [u(PLAN_TPG), 1, 1],
        outputs: vec![
            (vec![nr], i32_),
            (vec![nr], f32_),
            (vec![nr], i32_),
            (vec![max_items(d, nb, UP_ROUTES) * 3], i32_),
            (vec![max_items(d, nb, DOWN_ROUTES) * 3], i32_),
            (vec![2], i32_),
        ],
    }
}

/// The shared expert's up: one threadgroup column per block of at most [`MMA_MAX_ROWS`] rows (tiles) or
/// [`SHARED_UP_ROWS_CHUNK`] rows (rows).
///
/// Its last input, plan's `counts` i32 [2], is never read: it keeps shared_up out of plan's barrier interval. MLX's
/// concurrent encoder puts a barrier before a dispatch that binds a buffer written since the last barrier. Without
/// the input, shared_up depends only on xq; where xq is written before plan's barrier (the served graph, where xq
/// and the scores come from the same step), shared_up runs beside plan and `up`, which reads plan's outputs, waits
/// behind a barrier for the shared expert's longest dispatch. The encode order stays plan, shared_up, up; the input
/// only adds a barrier before shared_up (it binds a buffer plan wrote), and `up`, whose inputs were all written
/// before that barrier, no longer waits for it: `plan | shared_up, up`. Same kernel code and values: the same bits
/// (2026-12-18, two Macs: the grouped MoE 4-13 % faster at 8-16 rows on the served graph, the verify call 2-9 %
/// faster, outputs unchanged).
pub(crate) fn shared_up_spec(d: &FfnDims, nb: i32, shared: Shared) -> Spec {
    let (dim, inter, f32_) = (d.dim, d.inter, Dtype::F32);
    let mut inputs = vec![(vec![nb * dim], f32_)];
    for _ in 0..2 {
        inputs.push((vec![inter, dim / 4], Dtype::U32));
        inputs.push((vec![inter, dim / 32], Dtype::U8));
        inputs.push((vec![8], f32_));
    }
    inputs.push((vec![1], f32_));
    inputs.push((vec![2], Dtype::I32));
    let (rows, chunk) = shared.columns(nb, SHARED_UP_ROWS_CHUNK);
    Spec {
        inputs,
        template: int_template([("DIM", dim), ("INTER", inter), rows]),
        grid: [u((nb + chunk - 1) / chunk * 256), u(inter / 32), 1],
        threadgroup: [256, 1, 1],
        outputs: vec![(vec![nb * inter], f32_)],
    }
}

pub(crate) fn grouped_up_spec(d: &FfnDims, nb: i32) -> Spec {
    let (dim, inter, ne, topk) = (d.dim, d.inter, d.n_experts, d.topk);
    let (f32_, u32_, u8_, i32_) = (Dtype::F32, Dtype::U32, Dtype::U8, Dtype::I32);
    let (nr, ni) = (nb * topk, max_items(d, nb, UP_ROUTES));
    let threads = 32 * 32 / up_rows_per_sg(nb);
    let mut inputs = vec![(vec![nb * dim], f32_)];
    for _ in 0..2 {
        inputs.push((vec![ne, inter, dim / 8], u32_));
        inputs.push((vec![ne, inter, dim / 32], u8_));
    }
    inputs.extend([
        (vec![nr], f32_),
        (vec![1], f32_),
        (vec![nr], i32_),
        (vec![ni * 3], i32_),
        (vec![2], i32_),
    ]);
    Spec {
        inputs,
        template: int_template([
            ("DIM", dim),
            ("INTER", inter),
            ("TOPK", topk),
            ("CH", UP_ROUTES),
            ("UR", up_rows_per_sg(nb)),
        ]),
        grid: [u(ni * threads), u(inter / 32), 1],
        threadgroup: [u(threads), 1, 1],
        outputs: vec![(vec![nr * inter], f32_)],
    }
}

pub(crate) fn grouped_down_spec(d: &FfnDims, nb: i32) -> Spec {
    let (dim, inter, ne, topk) = (d.dim, d.inter, d.n_experts, d.topk);
    let (nr, ni) = (nb * topk, max_items(d, nb, DOWN_ROUTES));
    let rows = DOWN_SG * DOWN_SG_ROWS;
    Spec {
        inputs: vec![
            (vec![nr * inter], Dtype::F32),
            (vec![ne, dim, inter / 8], Dtype::U32),
            (vec![ne, dim, inter / 32], Dtype::U8),
            (vec![nr], Dtype::I32),
            (vec![ni * 3], Dtype::I32),
            (vec![2], Dtype::I32),
        ],
        template: int_template([
            ("DIM", dim),
            ("INTER", inter),
            ("CH", DOWN_ROUTES),
            ("SG", DOWN_SG),
            ("ROWS", DOWN_SG_ROWS),
        ]),
        grid: [u(dim / rows * 32 * DOWN_SG), u(ni), 1],
        threadgroup: [u(32 * DOWN_SG), 1, 1],
        outputs: vec![(vec![nr * dim], Dtype::F32)],
    }
}

pub(crate) fn shared_down_spec(d: &FfnDims, nb: i32, shared: Shared) -> Spec {
    let (dim, inter, f32_) = (d.dim, d.inter, Dtype::F32);
    let (rows, chunk) = shared.columns(nb, SHARED_DOWN_ROWS_CHUNK);
    Spec {
        inputs: vec![
            (vec![nb * inter], f32_),
            (vec![dim, inter / 4], Dtype::U32),
            (vec![dim, inter / 32], Dtype::U8),
            (vec![8], f32_),
        ],
        template: int_template([("DIM", dim), ("INTER", inter), rows]),
        grid: [u(dim / 8 * 64), u((nb + chunk - 1) / chunk), 1],
        threadgroup: [64, 1, 1],
        outputs: vec![(vec![nb * dim], f32_)],
    }
}

fn combine_spec(d: &FfnDims, nb: i32) -> Spec {
    let (dim, topk, f32_) = (d.dim, d.topk, Dtype::F32);
    Spec {
        inputs: vec![(vec![nb * topk * dim], f32_), (vec![nb * dim], f32_)],
        template: int_template([("DIM", dim), ("TOPK", topk)]),
        grid: [u((nb * dim + 255) / 256 * 256), 1, 1],
        threadgroup: [256, 1, 1],
        outputs: vec![(vec![nb * dim], Dtype::BF16)],
    }
}

fn one<const N: usize>(what: &str, v: Vec<Array>) -> Result<[Array; N]> {
    let n = v.len();
    v.try_into()
        .map_err(|_| anyhow::anyhow!("{what}: {n} outputs, expected {N}"))
}

/// The SIMD groups' arithmetic of the grouped MoE's shared expert, and so of its output rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shared {
    /// `moe_up_nb_mma`'s and `moe_down_shared_nb_mma`'s tiles: each row bitwise `MoePath::Tiles`.
    Tiles,
    /// `moe_up_nb`'s and `moe_down_shared_nb`'s rows (`fp8_rows_nb`): each row bitwise `MoePath::Rows`.
    Rows,
}

impl Shared {
    /// What the shared expert's kernels take of a call of `nb` rows as a template, and the rows of a threadgroup column:
    /// the tiles the row count (a pipeline each), the rows arithmetic its column's `chunk` (it reads the row count from
    /// its input's shape).
    fn columns(self, nb: i32, chunk: i32) -> ((&'static str, i32), i32) {
        match self {
            Shared::Tiles => (("NB", nb), MMA_MAX_ROWS),
            Shared::Rows => (("CS", chunk), chunk),
        }
    }
}

/// Where the grouped MoE's shared expert runs.
#[derive(Clone, Copy)]
pub(crate) enum SharedOn<'a> {
    Simd(Shared),
    /// The tensor unit, for up to 32 rows.
    Native(&'a NativeProj),
}

impl From<Shared> for SharedOn<'_> {
    fn from(shared: Shared) -> Self {
        Self::Simd(shared)
    }
}

/// The output of the shared expert's `up`, for the `down` on the same kernels.
enum SharedUp<'a> {
    Simd(Shared, Array),
    Native(&'a NativeProj, Operand),
}

/// The grouped routed MoE's kernels for one set of dims.
pub(crate) struct GroupedMoeKernels {
    dims: FfnDims,
    plan: MetalKernel,
    shared_up: MetalKernel,
    shared_up_rows: MetalKernel,
    up: MetalKernel,
    down: MetalKernel,
    shared_down: MetalKernel,
    shared_down_rows: MetalKernel,
    combine: MetalKernel,
    route_scale: Array,
    limit: Array,
    zero8: Array,
}

/// Every dispatch's output of the grouped path (lazy: evaluating one runs only the dispatches it needs).
pub(crate) struct Stages {
    /// i32 [B · topk]: the routed experts (`plan`).
    pub idx: Array,
    /// i32 [B · topk]: the routes sorted by expert (`plan`).
    pub order: Array,
    /// f32 [B · topk · inter]: the routed experts' act-quantized SwiGLU outputs (`up`).
    pub hq: Array,
    /// f32 [B · inter]: the shared expert's (`shared_up` / `shared_up_rows`); on the tensor unit the codes u8 [32, inter]
    /// of its operand.
    pub hqs: Array,
    /// f32 [B · topk · dim]: each route's down output, rounded to bf16 (`down`).
    pub y: Array,
    /// f32 [B · dim]: the shared expert's down, unrounded (`shared_down` / `shared_down_rows` / the tensor unit's).
    pub sd: Array,
    /// bf16 [B · dim]: the MoE output, routed and shared (`combine`).
    pub out: Array,
    /// i32 [2]: the up and down work items `plan` counted (the grids' live threadgroups).
    #[cfg(test)]
    pub counts: Array,
}

impl GroupedMoeKernels {
    /// Reads `dims.{dim, inter, n_experts, topk, route_scale, swiglu_limit}`; checked by the caller
    /// (`ffn::check_dims`).
    pub fn new(dims: FfnDims) -> Result<Self> {
        ensure!(
            dims.n_experts <= MAX_EXPERTS,
            "grouped MoE: {} experts, the plan kernel counts at most {MAX_EXPERTS}",
            dims.n_experts
        );
        let one = |v: f32| Array::from_slice(&[v], &[1]);
        let k = Self {
            plan: PLAN.build()?,
            shared_up: SHARED_UP.build()?,
            shared_up_rows: SHARED_UP_ROWS.build()?,
            up: UP.build()?,
            down: DOWN.build()?,
            shared_down: SHARED_DOWN.build()?,
            shared_down_rows: SHARED_DOWN_ROWS.build()?,
            combine: COMBINE.build()?,
            route_scale: one(dims.route_scale),
            limit: one(dims.swiglu_limit),
            zero8: Array::from_slice(&[0.0f32; 8], &[8]),
            dims,
        };
        leo_mlx::eval(&[&k.route_scale, &k.limit, &k.zero8])?;
        Ok(k)
    }

    /// From the gate's scores f32 [B · ne] and act_quant(x) f32 [B · dim]: every dispatch's output, the shared
    /// expert on `shared`.
    pub fn stages<'a>(
        &self,
        scores: &Array,
        xq: &Array,
        w: &MoeWeights,
        shared: impl Into<SharedOn<'a>>,
    ) -> Result<Stages> {
        let d = &self.dims;
        let nb = xq.shape()[0] / d.dim;
        let [idx, rw, order, items_u, items_d, counts] = one(
            PLAN.name,
            plan_spec(d, nb).call(&self.plan, &[scores, w.gate_bias, &self.route_scale])?,
        )?;
        let z = &self.zero8;
        let shared_up = match shared.into() {
            SharedOn::Native(n) => {
                let hqs = n.shared_up(xq, [w.sw1, w.sw3], &self.limit, &counts)?;
                SharedUp::Native(n, hqs)
            }
            SharedOn::Simd(s) => {
                let k = match s {
                    Shared::Tiles => &self.shared_up,
                    Shared::Rows => &self.shared_up_rows,
                };
                let [hqs] = one(
                    k.name(),
                    shared_up_spec(d, nb, s).call(
                        k,
                        &[
                            xq,
                            w.sw1.weight,
                            w.sw1.scales,
                            z,
                            w.sw3.weight,
                            w.sw3.scales,
                            z,
                            &self.limit,
                            &counts,
                        ],
                    )?,
                )?;
                SharedUp::Simd(s, hqs)
            }
        };
        let [hq] = one(
            UP.name,
            grouped_up_spec(d, nb).call(
                &self.up,
                &[
                    xq,
                    w.w1.weight,
                    w.w1.scales,
                    w.w3.weight,
                    w.w3.scales,
                    &rw,
                    &self.limit,
                    &order,
                    &items_u,
                    &counts,
                ],
            )?,
        )?;
        let [y] = one(
            DOWN.name,
            grouped_down_spec(d, nb).call(
                &self.down,
                &[&hq, w.w2.weight, w.w2.scales, &order, &items_d, &counts],
            )?,
        )?;
        let (hqs, sd) = match shared_up {
            SharedUp::Native(n, hqs) => {
                let sd = n.shared_down(&hqs, w.sw2)?;
                (hqs.codes, sd)
            }
            SharedUp::Simd(s, hqs) => {
                let k = match s {
                    Shared::Tiles => &self.shared_down,
                    Shared::Rows => &self.shared_down_rows,
                };
                let [sd] = one(
                    k.name(),
                    shared_down_spec(d, nb, s).call(k, &[&hqs, w.sw2.weight, w.sw2.scales, z])?,
                )?;
                (hqs, sd)
            }
        };
        let [out] = one(
            COMBINE.name,
            combine_spec(d, nb).call(&self.combine, &[&y, &sd])?,
        )?;
        Ok(Stages {
            idx,
            order,
            hq,
            hqs,
            y,
            sd,
            out,
            #[cfg(test)]
            counts,
        })
    }
}

#[cfg(test)]
mod tests;
