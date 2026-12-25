//! Verify MoE and hc_post kernels: oMLX's `fused_decode_moe_nb` (`decode_moe.py:1059-1136`):
//! `v41_decode_moe_gate`, `moe_up_nb` / `moe_up_nb_mma`, `moe_down_routed_nb`, `moe_down_shared_nb` /
//! `moe_down_shared_nb_mma`, and `v41_decode_hc_post_b` (`decode_fused.py` `hc_post_nb`). The verify block takes the
//! `_mma` tiles from `TILE_ROWS` rows (`ref:fold/verify.py:416`, `mma=tiles`); from [`GROUPED_ROWS_TILES`] rows (rows
//! band: [`GROUPED_ROWS_ROWS`]) Leo's expert-grouped routed MoE (`kernels::moe_grouped`) runs in either band, with the
//! shared expert on the band's own arithmetic, or on the tensor unit where the block's projections run there ([`MoeOn`]).
//! The folded draft stages run the rows band at every B (`mma=False`).
//! One host for both: the dims are parameters ([`FfnDims`]), not the target's.
//!
//! The sources are the census's verbatim exports with the MoE format macros (MXFP4 routed w1/w3/w2, MXFP8 shared
//! w1/w3/w2, group 32) baked into their headers; each call's template, grid and shapes come from a pure `*_spec`
//! function that the tests compare with every recorded call in `kernels/manifest-dspark.json`.

use anyhow::{Result, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, ops};

use crate::kernels::def::{KernelDef, Spec, int_template, kernel_file};
use crate::kernels::dspark_verify::native::{NativeProj, Projections};
use crate::kernels::ffn::{FfnDims, Mx};
use crate::kernels::moe_grouped::{GroupedMoeKernels, Shared, SharedOn};
use crate::kernels::moe_rows::MoeRows;
use crate::load::{FfnWeights, Proj};

/// A census kernel: its body `$file` is under `kernels/omlx/dspark/`, its header `$header` under `kernels/`.
macro_rules! dspark_def {
    ($name:literal, $file:literal, $header:literal, [$($i:literal),* $(,)?], [$($o:literal),* $(,)?]) => {
        KernelDef {
            name: $name,
            inputs: &[$($i),*],
            outputs: &[$($o),*],
            source: kernel_file!(concat!("omlx/dspark/", $file, ".metal")),
            header: Some(kernel_file!($header)),
        }
    };
}

pub(crate) const UP_INPUTS: [&str; 17] = [
    "scores",
    "bias",
    "route_scale",
    "limit",
    "xq",
    "w1",
    "s1p",
    "b1p",
    "w3",
    "s3p",
    "b3p",
    "sw1",
    "ss1",
    "sb1",
    "sw3",
    "ss3",
    "sb3",
];

pub(crate) const GATE: KernelDef = dspark_def!(
    "v41_decode_moe_gate",
    "v41_decode_moe_gate",
    "omlx/dspark/v41_decode_moe_gate.h",
    ["x", "w", "temp"],
    ["scores", "xq"]
);

pub(crate) const UP_NB: KernelDef = KernelDef {
    inputs: &UP_INPUTS,
    ..dspark_def!(
        "v41_decode_moe_up_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32",
        "v41_decode_moe_up_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32",
        "omlx/headers/decode_moe_fp4_fp8.h",
        [],
        ["hq", "hqs", "out_idx", "out_w"]
    )
};

pub(crate) const UP_NB_MMA: KernelDef = KernelDef {
    inputs: &UP_INPUTS,
    ..dspark_def!(
        "v41_decode_moe_up_nb_mma_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32",
        "v41_decode_moe_up_nb_mma_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32",
        "omlx/headers/decode_moe_fp4_fp8.h",
        [],
        ["hq", "hqs", "out_idx", "out_w"]
    )
};

pub(crate) const DOWN_ROUTED_NB: KernelDef = dspark_def!(
    "v41_decode_moe_down_routed_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32",
    "v41_decode_moe_down_routed_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32",
    "omlx/headers/decode_moe_fp4_fp8.h",
    ["hq", "idx", "w2", "s2p", "b2p"],
    ["partial"]
);

pub(crate) const DOWN_SHARED_NB: KernelDef = dspark_def!(
    "v41_decode_moe_down_shared_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32",
    "v41_decode_moe_down_shared_nb_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32",
    "omlx/headers/decode_moe_fp4_fp8.h",
    ["hqs", "partial", "sw2", "ss2", "sb2"],
    ["out"]
);

pub(crate) const DOWN_SHARED_NB_MMA: KernelDef = dspark_def!(
    "v41_decode_moe_down_shared_nb_mma_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32",
    "v41_decode_moe_down_shared_nb_mma_m4g32_m4g32_m4g32_m8g32_m8g32_m8g32",
    "omlx/headers/decode_moe_fp4_fp8.h",
    ["hqs", "partial", "sw2", "ss2", "sb2"],
    ["out"]
);

pub(crate) const HC_POST_B: KernelDef = dspark_def!(
    "v41_decode_hc_post_b",
    "v41_decode_hc_post_b",
    "omlx/headers/decode_helpers.h",
    ["sub_all", "res_all", "post_all", "comb_all"],
    ["out_all"]
);

/// Threads per threadgroup of the gate kernel (`decode_moe._gate` `tpg`).
const GATE_TPG: i32 = 256;
/// The most rows the `_mma` tiles take: two 8-token column tiles (`CT = (NB + 7) / 8` with `tile[0]`, `tile[CT-1]`).
pub(crate) const MMA_MAX_ROWS: i32 = 16;
/// From this many rows a verify MoE on the rows kernels' band (no `mma`) runs the expert-grouped routed MoE with the
/// rows arithmetic ([`MoePath::GroupedRows`]). Two Macs, 2026-12-13, `probe moe` on route sets cut from recorded
/// verify blocks (real weights, 30 reps interleaved): 17-34 % faster than the rows kernels at 3 to 8 rows, 1.5-2.7 %
/// slower at 2. Whole verify blocks (`probe verify`, 15 reps, A/B/A, 512 and 16384 tokens of context, greedy and
/// sampled heads) take 12-18 % less time at 3 to 8 rows and the same at 2, with identical `out_digest`s
/// (docs/kernels.md, "Small blocks").
pub(crate) const GROUPED_ROWS_ROWS: i32 = 3;
/// From this many rows a verify MoE on the tiles runs [`MoePath::Grouped`]: at every row count that serving runs on
/// the tiles. Two Macs, 2026-12-23, served routes, paths interleaved in one process: 38-41 µs per layer faster than
/// the tiles at 3 rows and 54-55 at 4; the whole sampled verify takes 1.2-1.3 ms (6 %) and 2.4-2.5 ms (11 %) less.
pub(crate) const GROUPED_ROWS_TILES: i32 = 3;

/// The kernels of one MoE call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MoePath {
    /// `kernels::moe_rows` (`moe_up_nb` with a shifted fp4 decode; the routed and shared down in one dispatch): bitwise
    /// `moe_up_nb`, `moe_down_routed_nb`, `moe_down_shared_nb`, each row as alone (`mma = false`).
    Rows,
    /// `moe_up_nb_mma`, `moe_down_routed_nb`, `moe_down_shared_nb_mma`: the shared expert on the tiles (at most
    /// [`MMA_MAX_ROWS`] rows).
    Tiles,
    /// `kernels::moe_grouped` and `moe_down_shared_nb_mma`: bitwise [`MoePath::Tiles`] per row, at any row count.
    Grouped,
    /// `kernels::moe_grouped` with the shared expert on `moe_up_nb`'s and `moe_down_shared_nb`'s arithmetic:
    /// bitwise [`MoePath::Rows`] per row, at any row count (also the draft's, from 3 rows).
    GroupedRows,
}

impl MoePath {
    /// The path of a call of `nb` rows: `mma` selects the band (the tiles' or the rows kernels' shared expert); from
    /// the band's threshold ([`GROUPED_ROWS_TILES`], [`GROUPED_ROWS_ROWS`]) its grouped path, below it its per-slot
    /// kernels.
    pub fn of(nb: i32, mma: bool) -> Self {
        match (
            mma,
            nb >= if mma {
                GROUPED_ROWS_TILES
            } else {
                GROUPED_ROWS_ROWS
            },
        ) {
            (false, false) => MoePath::Rows,
            (true, false) => MoePath::Tiles,
            (false, true) => MoePath::GroupedRows,
            (true, true) => MoePath::Grouped,
        }
    }
}

/// The kernels of a block's MoE.
#[derive(Clone, Copy)]
pub(crate) enum MoeOn<'a> {
    Path(MoePath),
    /// The grouped path with its shared expert on the tensor unit, at any row count up to 32: the routed half of a row
    /// bitwise [`MoePath::Grouped`]'s, the shared half to rounding.
    Native(&'a NativeProj),
}

impl From<MoePath> for MoeOn<'_> {
    fn from(path: MoePath) -> Self {
        Self::Path(path)
    }
}

impl<'a> MoeOn<'a> {
    /// The kernels of a call of `nb` rows whose projections take `path`.
    pub fn of(nb: i32, path: Projections<'a>) -> Self {
        match path.native() {
            Some(n) => Self::Native(n),
            None => MoePath::of(nb, path.tiles()).into(),
        }
    }

    /// Whether the call is of the tiles' band, not of the rows kernels'.
    pub fn tiles(self) -> bool {
        !matches!(self, Self::Path(MoePath::Rows | MoePath::GroupedRows))
    }
}
/// The most experts per token the up kernel holds (`threadgroup int chosen[8]`).
const MAX_TOPK: i32 = 8;

fn u(v: i32) -> u32 {
    u32::try_from(v).expect("checked dimension")
}

/// The gate GEMV's K split (`_gate` `ks`): the largest of 4, 2, 1 with `dim % (256 · ks) == 0`.
pub(super) fn gate_ks(dim: usize) -> usize {
    [4, 2, 1]
        .into_iter()
        .find(|k| dim.is_multiple_of(256 * k))
        .unwrap_or(1)
}

/// Rejects dimensions the kernels were not written for. Reads only `hc`, `dim`, `inter` (this rank's), `n_experts`
/// and `topk`.
pub(crate) fn check_dims(d: &FfnDims) -> Result<()> {
    ensure!(
        d.dim > 0 && d.dim % 256 == 0,
        "verify MoE: dim {} is not a positive multiple of 256",
        d.dim
    );
    ensure!(
        d.inter > 0 && d.inter % 32 == 0,
        "verify MoE: inter {} is not a positive multiple of 32",
        d.inter
    );
    ensure!(
        d.topk >= 1 && d.topk <= MAX_TOPK && d.topk <= d.n_experts,
        "verify MoE: topk {} of {} experts (the up kernel holds at most {MAX_TOPK})",
        d.topk,
        d.n_experts
    );
    ensure!(d.hc >= 1, "verify hc_post: hc {}", d.hc);
    Ok(())
}

/// `v41_decode_moe_gate` for `nb` rows (`decode_moe._gate`).
pub(crate) fn gate_spec(d: &FfnDims, nb: i32) -> Spec {
    let (dim, ne, f32_, bf16) = (d.dim, d.n_experts, Dtype::F32, Dtype::BF16);
    let ks = gate_ks(dim as usize) as i32;
    let n_tg = (ne + GATE_TPG / 32 / ks - 1) / (GATE_TPG / 32 / ks);
    Spec {
        inputs: vec![
            (vec![nb, dim], bf16), // x
            (vec![ne, dim], bf16), // w
            (vec![1], f32_),       // temp
        ],
        template: int_template([
            ("NE", ne),
            ("DIM", dim),
            ("TPG", GATE_TPG),
            ("KS", ks),
            ("NGROUPS_STRIDE", n_tg * (GATE_TPG / 32)),
            ("NB", nb),
        ]),
        grid: [u(n_tg * GATE_TPG), 1, 1],
        threadgroup: [u(GATE_TPG), 1, 1],
        outputs: vec![
            (vec![nb * ne], f32_),  // scores
            (vec![nb * dim], f32_), // xq
        ],
    }
}

/// `moe_up_nb` and `moe_up_nb_mma` (the same call; `fused_decode_moe_nb`'s `up_k`).
pub(crate) fn up_spec(d: &FfnDims, nb: i32) -> Spec {
    let (dim, inter, ne, topk) = (d.dim, d.inter, d.n_experts, d.topk);
    let (f32_, u32_, u8_) = (Dtype::F32, Dtype::U32, Dtype::U8);
    let mut inputs = vec![
        (vec![nb * ne], f32_),  // scores
        (vec![ne], f32_),       // bias
        (vec![1], f32_),        // route_scale
        (vec![1], f32_),        // limit
        (vec![nb * dim], f32_), // xq
    ];
    for _ in 0..2 {
        inputs.push((vec![ne, inter, dim / 8], u32_)); // w1 | w3 (MXFP4)
        inputs.push((vec![ne, inter, dim / 32], u8_)); // s1p | s3p
        inputs.push((vec![8], f32_)); // b1p | b3p
    }
    for _ in 0..2 {
        inputs.push((vec![inter, dim / 4], u32_)); // sw1 | sw3 (MXFP8)
        inputs.push((vec![inter, dim / 32], u8_)); // ss1 | ss3
        inputs.push((vec![8], f32_)); // sb1 | sb3
    }
    Spec {
        inputs,
        template: int_template([
            ("NE", ne),
            ("TOPK", topk),
            ("DIM", dim),
            ("INTER", inter),
            ("NB", nb),
        ]),
        grid: [u((nb * topk + 1) * 256), u(inter / 32), 1],
        threadgroup: [256, 1, 1],
        outputs: vec![
            (vec![nb * topk * inter], f32_), // hq
            (vec![nb * inter], f32_),        // hqs
            (vec![nb * topk], Dtype::I32),   // out_idx
            (vec![nb * topk], f32_),         // out_w
        ],
    }
}

/// `moe_down_routed_nb` (`down_r`).
pub(crate) fn down_routed_spec(d: &FfnDims, nb: i32) -> Spec {
    let (dim, inter, ne, topk) = (d.dim, d.inter, d.n_experts, d.topk);
    let f32_ = Dtype::F32;
    Spec {
        inputs: vec![
            (vec![nb * topk * inter], f32_),        // hq
            (vec![nb * topk], Dtype::I32),          // idx
            (vec![ne, dim, inter / 8], Dtype::U32), // w2 (MXFP4)
            (vec![ne, dim, inter / 32], Dtype::U8), // s2p
            (vec![8], f32_),                        // b2p
        ],
        template: int_template([("TOPK", topk), ("DIM", dim), ("INTER", inter)]),
        grid: [u(nb * topk * 32), u(dim / 4), 1],
        threadgroup: [u(topk * 32), 1, 1],
        outputs: vec![(vec![nb * dim], f32_)], // partial
    }
}

/// `moe_down_shared_nb` and `moe_down_shared_nb_mma` (the same call; `down_s`).
pub(crate) fn down_shared_spec(d: &FfnDims, nb: i32) -> Spec {
    let (dim, inter, f32_) = (d.dim, d.inter, Dtype::F32);
    Spec {
        inputs: vec![
            (vec![nb * inter], f32_),           // hqs
            (vec![nb * dim], f32_),             // partial
            (vec![dim, inter / 4], Dtype::U32), // sw2 (MXFP8)
            (vec![dim, inter / 32], Dtype::U8), // ss2
            (vec![8], f32_),                    // sb2
        ],
        template: int_template([("DIM", dim), ("INTER", inter), ("NB", nb)]),
        grid: [u(dim / 8 * 64), 1, 1],
        threadgroup: [64, 1, 1],
        outputs: vec![(vec![nb * dim], Dtype::BF16)], // out
    }
}

/// `v41_decode_hc_post_b` for `nb` rows (`decode_fused.hc_post_nb`: one row per grid.y).
pub(crate) fn hc_post_spec(d: &FfnDims, nb: i32) -> Spec {
    let (hc, dim, f32_, bf16) = (d.hc, d.dim, Dtype::F32, Dtype::BF16);
    Spec {
        inputs: vec![
            (vec![nb, dim], bf16),      // sub_all
            (vec![nb, hc * dim], bf16), // res_all
            (vec![nb, hc], f32_),       // post_all
            (vec![nb, hc * hc], f32_),  // comb_all
        ],
        template: int_template([("HC", hc), ("DIM", dim)]),
        grid: [u(hc * dim), u(nb), 1],
        threadgroup: [256, 1, 1],
        outputs: vec![(vec![nb * hc * dim], bf16)], // out_all
    }
}

/// A microscaled matrix by reference (MXFP4 or MXFP8, group 32): packed u32 values and e8m0 u8 scales.
#[derive(Clone, Copy)]
pub(crate) struct MxRef<'a> {
    pub weight: &'a Array,
    pub scales: &'a Array,
}

impl<'a> From<&'a Proj> for MxRef<'a> {
    fn from(p: &'a Proj) -> Self {
        Self {
            weight: &p.weight,
            scales: &p.scales,
        }
    }
}

impl<'a> From<&'a Mx> for MxRef<'a> {
    fn from(m: &'a Mx) -> Self {
        Self {
            weight: &m.weight,
            scales: &m.scales,
        }
    }
}

/// One MoE's weights (a target layer's or the draft's): gate_w bf16 [ne, dim], gate_bias f32 [ne], routed w1 / w3
/// MXFP4 [ne, inter, dim], w2 MXFP4 [ne, dim, inter], shared sw1 / sw3 MXFP8 [inter, dim], sw2 MXFP8 [dim, inter].
#[derive(Clone, Copy)]
pub(crate) struct MoeWeights<'a> {
    pub gate_w: &'a Array,
    pub gate_bias: &'a Array,
    pub w1: MxRef<'a>,
    pub w3: MxRef<'a>,
    pub w2: MxRef<'a>,
    pub sw1: MxRef<'a>,
    pub sw3: MxRef<'a>,
    pub sw2: MxRef<'a>,
}

impl<'a> MoeWeights<'a> {
    /// A target layer's MoE weights.
    pub fn of(w: &'a FfnWeights) -> Self {
        Self {
            gate_w: &w.gate_weight,
            gate_bias: &w.gate_bias,
            w1: (&w.experts_w1).into(),
            w3: (&w.experts_w3).into(),
            w2: (&w.experts_w2).into(),
            sw1: (&w.shared_experts_w1).into(),
            sw3: (&w.shared_experts_w3).into(),
            sw2: (&w.shared_experts_w2).into(),
        }
    }
}

fn outs<const N: usize>(what: &str, v: Vec<Array>) -> Result<[Array; N]> {
    let n = v.len();
    v.try_into()
        .map_err(|_| anyhow::anyhow!("{what}: {n} outputs, expected {N}"))
}

/// The leading dimension of a 2-D input (the row count B).
fn rows_of(what: &str, a: &Array) -> Result<i32> {
    let s = a.shape();
    ensure!(
        s.len() == 2 && s[0] >= 1,
        "{what}: shape {s:?}, expected [B, ..] with B >= 1"
    );
    Ok(s[0])
}

/// `a` reshaped to `shape` when it holds that many elements (any layout of the same row-major data).
fn reshaped(what: &str, a: &Array, shape: &[i32]) -> Result<Array> {
    let have: i64 = a.shape().iter().map(|&x| i64::from(x)).product();
    let want: i64 = shape.iter().map(|&x| i64::from(x)).product();
    ensure!(
        have == want,
        "{what}: shape {:?} has {have} elements, expected {shape:?}",
        a.shape()
    );
    ops::reshape(a, shape)
}

/// Router and up outputs of the R rows (`up_k`'s outputs).
pub(crate) struct UpOut {
    /// The routed experts' SwiGLU outputs times their routing weights, act-quantized, f32 [B · topk · inter].
    pub hq: Array,
    /// The shared expert's SwiGLU outputs, act-quantized, f32 [B · inter].
    pub hqs: Array,
    /// The routed experts, i32 [B · topk].
    pub idx: Array,
    /// Their routing weights, f32 [B · topk].
    #[cfg(test)]
    pub w: Array,
}

/// The verify MoE and hc_post kernels for one set of dims, with their materialized scalar inputs.
pub(crate) struct VerifyFfnKernels {
    dims: FfnDims,
    gate: MetalKernel,
    up_nb: MetalKernel,
    up_mma: MetalKernel,
    down_routed: MetalKernel,
    down_shared_nb: MetalKernel,
    down_shared_mma: MetalKernel,
    hc_post: MetalKernel,
    grouped: GroupedMoeKernels,
    /// The rows path's kernels (`kernels::moe_rows`).
    rows: MoeRows,
    pub(super) temp: Array,
    route_scale: Array,
    limit: Array,
    /// The kernels' unused MX bias inputs: 8 zeros (oMLX `_biases`: `_const((0,) * 8)`).
    zero8: Array,
}

impl VerifyFfnKernels {
    /// Reads `dims.{hc, dim, inter, n_experts, topk, route_scale, swiglu_limit, gate_temp}`; `inter` is this rank's.
    pub fn new(dims: FfnDims) -> Result<Self> {
        check_dims(&dims)?;
        let one = |v: f32| Array::from_slice(&[v], &[1]);
        let k = Self {
            gate: GATE.build()?,
            up_nb: UP_NB.build()?,
            up_mma: UP_NB_MMA.build()?,
            down_routed: DOWN_ROUTED_NB.build()?,
            down_shared_nb: DOWN_SHARED_NB.build()?,
            down_shared_mma: DOWN_SHARED_NB_MMA.build()?,
            hc_post: HC_POST_B.build()?,
            grouped: GroupedMoeKernels::new(dims.clone())?,
            rows: MoeRows::new()?,
            temp: one(dims.gate_temp),
            route_scale: one(dims.route_scale),
            limit: one(dims.swiglu_limit),
            zero8: Array::from_slice(&[0.0f32; 8], &[8]),
            dims,
        };
        leo_mlx::eval(&[&k.temp, &k.route_scale, &k.limit, &k.zero8])?;
        Ok(k)
    }

    pub fn dims(&self) -> &FfnDims {
        &self.dims
    }

    /// `fused_decode_moe_nb(mma)`: x bf16 [B, dim] (the FFN mix's normed input) -> this rank's partial bf16 [B, dim]
    /// (routed + shared experts, before the cross-rank sum), on [`MoePath::of`]`(B, mma)`. `mma = false`: the rows
    /// kernels, each row bit-equal to the same call with B = 1; `mma = true` (verify from `TILE_ROWS` rows): the
    /// shared expert's up and down on the matrix tiles. From the band's threshold rows ([`GROUPED_ROWS_TILES`],
    /// [`GROUPED_ROWS_ROWS`]) the routed experts are grouped by expert, with the same bits per row.
    pub fn moe(&self, x: &Array, w: &MoeWeights, mma: bool) -> Result<Array> {
        Ok(self.moe_with_idx(x, w, mma)?.0)
    }

    /// [`Self::moe`] also returning the routed-expert indices (`i32 [B · topk]`, already computed).
    pub fn moe_with_idx(&self, x: &Array, w: &MoeWeights, mma: bool) -> Result<(Array, Array)> {
        let nb = rows_of("verify MoE x", x)?;
        let (scores, xq) = self.gate(x, w)?;
        self.moe_on(&scores, &xq, w, MoePath::of(nb, mma))
    }

    /// The MoE after the gate on the kernels `on`: scores f32 [B · ne] and xq f32 [B · dim] (the gate's
    /// outputs) -> (bf16 [B, dim], idx i32 [B · topk]).
    pub(crate) fn moe_on<'a>(
        &self,
        scores: &Array,
        xq: &Array,
        w: &MoeWeights,
        on: impl Into<MoeOn<'a>>,
    ) -> Result<(Array, Array)> {
        let dim = self.dims.dim;
        let n = xq.shape().first().copied().unwrap_or(0);
        ensure!(
            xq.shape().len() == 1 && n >= dim && n % dim == 0,
            "verify MoE xq: shape {:?}, expected [B · {dim}]",
            xq.shape()
        );
        let nb = n / dim;
        let grouped = |shared: SharedOn<'_>| -> Result<(Array, Array)> {
            let s = self.grouped.stages(scores, xq, w, shared)?;
            Ok((s.out, s.idx))
        };
        let (out, idx) = match on.into() {
            MoeOn::Path(MoePath::Rows) => {
                let up = self.rows_up(scores, xq, w, nb)?;
                (self.rows.down(&self.dims, nb, &up, w, &self.zero8)?, up.idx)
            }
            MoeOn::Path(MoePath::Tiles) => {
                let up = self.up(scores, xq, w, nb, true)?;
                let partial = self.down_routed(&up, w, nb)?;
                (self.down_shared(&up.hqs, &partial, w, nb, true)?, up.idx)
            }
            MoeOn::Path(MoePath::Grouped) => grouped(Shared::Tiles.into())?,
            MoeOn::Path(MoePath::GroupedRows) => grouped(Shared::Rows.into())?,
            MoeOn::Native(n) => grouped(SharedOn::Native(n))?,
        };
        Ok((ops::reshape(&out, &[nb, dim])?, idx))
    }

    /// The grouped path's kernels (for their stage-by-stage timing).
    pub(crate) fn grouped(&self) -> &GroupedMoeKernels {
        &self.grouped
    }

    /// Gate scores f32 [B · ne] and act_quant(x) f32 [B · dim].
    pub(crate) fn gate(&self, x: &Array, w: &MoeWeights) -> Result<(Array, Array)> {
        let nb = rows_of("verify MoE x", x)?;
        let [scores, xq] = outs(
            GATE.name,
            gate_spec(&self.dims, nb).call(&self.gate, &[x, w.gate_w, &self.temp])?,
        )?;
        Ok((scores, xq))
    }

    /// The rows path's router and up (`kernels::moe_rows`).
    pub(crate) fn rows_up(
        &self,
        scores: &Array,
        xq: &Array,
        w: &MoeWeights,
        nb: i32,
    ) -> Result<UpOut> {
        self.rows.up(
            &self.dims,
            nb,
            scores,
            w,
            &self.route_scale,
            &self.limit,
            xq,
            &self.zero8,
        )
    }

    pub(crate) fn up(
        &self,
        scores: &Array,
        xq: &Array,
        w: &MoeWeights,
        nb: i32,
        mma: bool,
    ) -> Result<UpOut> {
        if mma {
            ensure!(
                nb <= MMA_MAX_ROWS,
                "verify MoE: {nb} rows, the _mma tiles take at most {MMA_MAX_ROWS}"
            );
        }
        let z = &self.zero8;
        let ins = [
            scores,
            w.gate_bias,
            &self.route_scale,
            &self.limit,
            xq,
            w.w1.weight,
            w.w1.scales,
            z,
            w.w3.weight,
            w.w3.scales,
            z,
            w.sw1.weight,
            w.sw1.scales,
            z,
            w.sw3.weight,
            w.sw3.scales,
            z,
        ];
        let k = if mma { &self.up_mma } else { &self.up_nb };
        // the routing weights are folded into hq; only the tests read them
        let [hq, hqs, idx, _w] = outs(k.name(), up_spec(&self.dims, nb).call(k, &ins)?)?;
        Ok(UpOut {
            hq,
            hqs,
            idx,
            #[cfg(test)]
            w: _w,
        })
    }

    /// The routed experts' down GEMVs, summed per row: f32 [B · dim].
    pub(crate) fn down_routed(&self, up: &UpOut, w: &MoeWeights, nb: i32) -> Result<Array> {
        let ins = [&up.hq, &up.idx, w.w2.weight, w.w2.scales, &self.zero8];
        let [partial] = outs(
            DOWN_ROUTED_NB.name,
            down_routed_spec(&self.dims, nb).call(&self.down_routed, &ins)?,
        )?;
        Ok(partial)
    }

    /// The shared expert's down GEMV added to the routed partial: bf16 [B · dim].
    pub(crate) fn down_shared(
        &self,
        hqs: &Array,
        partial: &Array,
        w: &MoeWeights,
        nb: i32,
        mma: bool,
    ) -> Result<Array> {
        let ins = [hqs, partial, w.sw2.weight, w.sw2.scales, &self.zero8];
        let k = if mma {
            &self.down_shared_mma
        } else {
            &self.down_shared_nb
        };
        let [out] = outs(k.name(), down_shared_spec(&self.dims, nb).call(k, &ins)?)?;
        Ok(out)
    }

    /// `hc_post_b`: f the summed MoE output bf16 [B, dim], h bf16 [B, hc · dim] (the FFN mix's residual), post f32
    /// [B, hc], comb f32 [B, hc · hc] (h, post and comb in any shape of that many elements, e.g. h [B, hc, dim])
    /// -> h3 bf16 [B · hc · dim].
    pub fn hc_post(&self, f: &Array, h: &Array, post: &Array, comb: &Array) -> Result<Array> {
        let (hc, dim) = (self.dims.hc, self.dims.dim);
        let nb = rows_of("verify hc_post f", f)?;
        let res = reshaped("verify hc_post h", h, &[nb, hc * dim])?;
        let post = reshaped("verify hc_post post", post, &[nb, hc])?;
        let comb = reshaped("verify hc_post comb", comb, &[nb, hc * hc])?;
        let [out] = outs(
            HC_POST_B.name,
            hc_post_spec(&self.dims, nb).call(&self.hc_post, &[f, &res, &post, &comb])?,
        )?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::attn::tests::{act_quant, rel_l2};
    use crate::kernels::census::{self, input, int, tensors};
    use crate::kernels::ffn::tests::{
        Rng, STOCK_DOWN, STOCK_POST, bf16, bits, random_down_weights, random_up_weights,
        reduced_dims, stock_down_spec, stock_post_spec,
    };
    use crate::kernels::ffn::{FfnConsts, FfnKernels, UpIn};

    /// The draft's MoE dims (`mtp.0.ffn` of the reduced model, as the census records them).
    fn draft_dims() -> FfnDims {
        FfnDims {
            n_experts: 128,
            topk: 3,
            ..reduced_dims()
        }
    }

    const DEFS: [&KernelDef; 7] = [
        &GATE,
        &UP_NB,
        &UP_NB_MMA,
        &DOWN_ROUTED_NB,
        &DOWN_SHARED_NB,
        &DOWN_SHARED_NB_MMA,
        &HC_POST_B,
    ];

    #[test]
    fn kernels_match_manifest() {
        let m = census::dspark();
        for k in DEFS {
            census::check_def(m, k);
            assert_eq!(m["kernels"][k.name]["origin"], "omlx", "{}", k.name);
        }
    }

    /// Which dims a recorded call's tag belongs to: `L<n>` is a target layer, `D<n>` a draft step.
    fn dims_of(tag: &str) -> FfnDims {
        let site = tag.rsplit(':').next().unwrap();
        match site.as_bytes()[0] {
            b'L' => reduced_dims(),
            b'D' => draft_dims(),
            _ => panic!("tag {tag}"),
        }
    }

    /// Every recorded call of these kernels, in every part (wide-tile-d1, wide-tile-d5), against the spec built from the
    /// dims its tags name (target layer or draft) and its row count; scalar input values included.
    #[test]
    fn specs_match_recorded_calls() {
        let m = census::dspark();
        let mut checked = std::collections::BTreeMap::<&str, usize>::new();
        for (part, p) in m["parts"].as_object().unwrap() {
            for c in p["calls"].as_array().unwrap() {
                let Some(k) = DEFS.iter().find(|k| c["kernel"] == k.name) else {
                    continue;
                };
                let mma = k.name.contains("_mma_");
                for tag in c["at"].as_array().unwrap() {
                    let tag = tag.as_str().unwrap();
                    let d = dims_of(tag);
                    let what = format!("{part} {} {tag}", k.name);
                    let nb = match k.name {
                        n if n == HC_POST_B.name => int(&c["grid"][1]),
                        n if n == DOWN_ROUTED_NB.name => tensors(&c["inputs"])[1].0[0] / d.topk,
                        _ => int(&c["template"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .find(|t| t[0] == "NB")
                            .expect("NB")[1]),
                    };
                    let spec = match k.name {
                        n if n == GATE.name => gate_spec(&d, nb),
                        n if n == UP_NB.name || n == UP_NB_MMA.name => up_spec(&d, nb),
                        n if n == DOWN_ROUTED_NB.name => down_routed_spec(&d, nb),
                        n if n == DOWN_SHARED_NB.name || n == DOWN_SHARED_NB_MMA.name => {
                            down_shared_spec(&d, nb)
                        }
                        _ => hc_post_spec(&d, nb),
                    };
                    // the verify block takes the tiles from TILE_ROWS rows; the draft stages never
                    if k.name.contains("moe_up") || k.name.contains("down_shared") {
                        let verify = tag.contains(":verify_");
                        assert_eq!(
                            mma,
                            verify && super::super::tiles(nb as usize),
                            "{what}: mma"
                        );
                    }
                    assert_eq!(spec, census::recorded(c), "{what}");
                    assert_eq!(census::names(&c["inputs"]), k.inputs, "{what}: input names");
                    assert_eq!(
                        census::names(&c["outputs"]),
                        k.outputs,
                        "{what}: output names"
                    );
                    for i in c["inputs"].as_array().unwrap() {
                        let name = i["name"].as_str().unwrap();
                        let Some(v) = i.get("value") else { continue };
                        let v: Vec<f32> = v
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_f64().unwrap() as f32)
                            .collect();
                        let want = match name {
                            "temp" => vec![d.gate_temp],
                            "route_scale" => vec![d.route_scale],
                            "limit" => vec![d.swiglu_limit],
                            n if n.starts_with('b') || n.starts_with("sb") => vec![0.0; 8],
                            n => panic!("{what}: input {n} has an unexpected value"),
                        };
                        assert_eq!(v, want, "{what}: input {name}");
                    }
                }
                *checked.entry(k.name).or_default() += 1;
            }
        }
        for k in DEFS {
            assert!(
                checked.contains_key(k.name),
                "no recorded call of {}",
                k.name
            );
        }
        // the rows kernels at every recorded B (1..=5) and the tiles at 5 and 6
        let nbs = |name: &str| -> std::collections::BTreeSet<i32> {
            m["parts"]
                .as_object()
                .unwrap()
                .values()
                .flat_map(|p| p["calls"].as_array().unwrap())
                .filter(|c| c["kernel"] == name)
                .map(|c| int(&input(c, "scores")["shape"][0]) / int(&c["template"][0][1]))
                .collect()
        };
        assert_eq!(
            nbs(UP_NB.name).into_iter().collect::<Vec<_>>(),
            [1, 2, 3, 4, 5]
        );
        assert_eq!(nbs(UP_NB_MMA.name).into_iter().collect::<Vec<_>>(), [5, 6]);
    }

    #[test]
    fn check_dims_rejects_unsupported_shapes() {
        check_dims(&reduced_dims()).unwrap();
        check_dims(&draft_dims()).unwrap();
        let bad = [
            FfnDims {
                topk: 9,
                n_experts: 16,
                ..reduced_dims()
            },
            FfnDims {
                topk: 6,
                n_experts: 4,
                ..reduced_dims()
            },
            FfnDims {
                inter: 1160,
                ..reduced_dims()
            },
            FfnDims {
                dim: 5000,
                ..reduced_dims()
            },
        ];
        for d in bad {
            assert!(check_dims(&d).is_err(), "{d:?}");
        }
    }

    // ---- GPU ----

    struct Weights {
        gate_w: Array,
        bias: Array,
        w1: Mx,
        w3: Mx,
        w2: Mx,
        sw1: Mx,
        sw3: Mx,
        sw2: Mx,
    }

    impl Weights {
        fn random(d: &FfnDims, r: &mut Rng) -> Self {
            let up = random_up_weights(d, r);
            let (w2, sw2) = random_down_weights(d, r);
            Self {
                gate_w: up.gate_w,
                bias: up.bias,
                w1: up.w1,
                w3: up.w3,
                w2,
                sw1: up.sw1,
                sw3: up.sw3,
                sw2,
            }
        }

        fn moe(&self) -> MoeWeights<'_> {
            MoeWeights {
                gate_w: &self.gate_w,
                gate_bias: &self.bias,
                w1: (&self.w1).into(),
                w3: (&self.w3).into(),
                w2: (&self.w2).into(),
                sw1: (&self.sw1).into(),
                sw3: (&self.sw3).into(),
                sw2: (&self.sw2).into(),
            }
        }
    }

    fn f32s(a: &Array) -> Vec<f32> {
        a.to_vec::<f32>().unwrap()
    }

    fn row(a: &Array, j: i32) -> Array {
        let s = a.shape();
        ops::slice(a, &[j, 0], &[j + 1, s[1]], &[1, 1]).unwrap()
    }

    /// The rows path (mma = false) at B rows gives every row the bits of the same call with B = 1, for the gate,
    /// up (hq, hqs, idx, w), routed and shared down, and the whole MoE (oMLX's claim for the rows kernels).
    fn rows_match_single_rows(d: &FfnDims, seed: u64, bs: &[i32]) {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = VerifyFfnKernels::new(d.clone()).unwrap();
        let mut r = Rng::new(seed);
        let wts = Weights::random(d, &mut r);
        let w = wts.moe();
        for &b in bs {
            let x = bf16(&r.f32s((b * d.dim) as usize, 2.0), &[b, d.dim]);
            let stages = |x: &Array, nb: i32| {
                let (scores, xq) = k.gate(x, &w).unwrap();
                let up = k.up(&scores, &xq, &w, nb, false).unwrap();
                let partial = k.down_routed(&up, &w, nb).unwrap();
                let out = k.down_shared(&up.hqs, &partial, &w, nb, false).unwrap();
                [
                    f32s(&scores),
                    f32s(&xq),
                    f32s(&up.hq),
                    f32s(&up.hqs),
                    up.idx
                        .to_vec::<i32>()
                        .unwrap()
                        .iter()
                        .map(|&e| e as f32)
                        .collect(),
                    f32s(&up.w),
                    f32s(&partial),
                    bits(&out).iter().map(|&v| f32::from(v)).collect(),
                ]
            };
            let all = stages(&x, b);
            let out = k.moe(&x, &w, false).unwrap();
            assert_eq!(out.shape(), [b, d.dim]);
            let out_bits = bits(&out);
            assert_eq!(
                out_bits.iter().map(|&v| f32::from(v)).collect::<Vec<_>>(),
                all[7],
                "B {b}: moe vs its stages"
            );
            assert!(out_bits.iter().any(|&v| v & 0x7fff != 0), "B {b}: all zero");
            let names = ["scores", "xq", "hq", "hqs", "idx", "w", "partial", "out"];
            for j in 0..b {
                let one = stages(&row(&x, j), 1);
                for (s, name) in names.iter().enumerate() {
                    let n = one[s].len();
                    let got: Vec<u32> = all[s][j as usize * n..(j as usize + 1) * n]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    let want: Vec<u32> = one[s].iter().map(|v| v.to_bits()).collect();
                    assert!(got == want, "B {b} row {j}: {name} differs from B = 1");
                }
            }
        }
    }

    #[test]
    fn moe_rows_match_single_rows() {
        rows_match_single_rows(&reduced_dims(), 31, &[2, 3, 4, 5, 6]);
    }

    #[test]
    fn moe_rows_match_single_rows_draft_dims() {
        rows_match_single_rows(&draft_dims(), 32, &[3, 5]);
    }

    /// One row of the rows kernels against the decode kernels and CPU references: the gate's act_quant is
    /// bitwise act_quant(x), its scores sqrt(softplus(x · w / temp)) to f32 rounding; up's hq / hqs, idx and w are
    /// bitwise the folded `fold_moe_up` (hq = routed | shared); routed + shared down is bitwise oMLX's single-token
    /// `v41_decode_moe_down` (the decode `_DOWN`'s stock original).
    #[test]
    fn moe_rows_match_decode_kernels() {
        let _gpu = leo_mlx::test::gpu_lock();
        let d = reduced_dims();
        let k = VerifyFfnKernels::new(d.clone()).unwrap();
        let (dk, dc) = (FfnKernels::new().unwrap(), FfnConsts::new(&d).unwrap());
        let stock_down = STOCK_DOWN.build().unwrap();
        let mut r = Rng::new(33);
        let wts = Weights::random(&d, &mut r);
        let w = wts.moe();
        let gate_w: Vec<f32> = crate::kernels::attn::tests::floats(&wts.gate_w);
        for (case, scale) in [0.05f32, 1.0, 20.0].into_iter().enumerate() {
            let xv: Vec<f32> = r.f32s(d.dim as usize, scale);
            let x = bf16(&xv, &[1, d.dim]);
            let xb = crate::kernels::attn::tests::floats(&x);
            let (scores, xq) = k.gate(&x, &w).unwrap();
            let xq_v = f32s(&xq);
            let want_xq = act_quant(&xb);
            assert!(
                xq_v.iter()
                    .zip(&want_xq)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "case {case}: xq vs act_quant"
            );
            let sc = f32s(&scores);
            for (e, &s) in sc.iter().enumerate() {
                let terms = (0..d.dim as usize)
                    .map(|i| f64::from(xb[i]) * f64::from(gate_w[e * d.dim as usize + i]));
                let dot = terms.clone().sum::<f64>() / f64::from(d.gate_temp);
                let want = (if dot > 20.0 { dot } else { dot.exp().ln_1p() }).sqrt();
                // f32 sums of 5120 products: allow ~8 ulps of Σ|terms| on the dot, carried through
                // sqrt(softplus) (slope sigmoid(dot) / (2 · score)).
                let dd = 5e-7 * terms.map(f64::abs).sum::<f64>();
                let sigmoid = 1.0 / (1.0 + (-dot).exp());
                let tol = sigmoid * dd / (2.0 * want) + 1e-6 * want;
                assert!(
                    (f64::from(s) - want).abs() <= tol,
                    "case {case}: score {e}: {s} vs {want} (tolerance {tol})"
                );
            }

            let up = k.up(&scores, &xq, &w, 1, false).unwrap();
            let fold = dk
                .moe_up(
                    &d,
                    &dc,
                    &UpIn {
                        scores: &scores,
                        xq: &xq,
                        bias: &wts.bias,
                        w1: &wts.w1,
                        w3: &wts.w3,
                        sw1: &wts.sw1,
                        sw3: &wts.sw3,
                    },
                )
                .unwrap();
            let hq_all = ops::concatenate(&[&up.hq, &up.hqs], 0).unwrap();
            let bitsf = |a: &Array| f32s(a).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert!(
                bitsf(&hq_all) == bitsf(&fold.hq),
                "case {case}: hq vs fold_moe_up"
            );
            assert_eq!(
                up.idx.to_vec::<i32>().unwrap(),
                fold.idx.to_vec::<i32>().unwrap(),
                "case {case}: idx"
            );
            assert!(bitsf(&up.w) == bitsf(&fold.w), "case {case}: w");

            let partial = k.down_routed(&up, &w, 1).unwrap();
            let out = k.down_shared(&up.hqs, &partial, &w, 1, false).unwrap();
            let z = Array::from_slice(&[0.0f32; 8], &[8]);
            let want = stock_down_spec(&d)
                .call(
                    &stock_down,
                    &[
                        &fold.hq,
                        &fold.idx,
                        &wts.w2.weight,
                        &wts.w2.scales,
                        &z,
                        &wts.sw2.weight,
                        &wts.sw2.scales,
                        &z,
                    ],
                )
                .unwrap()
                .remove(0);
            assert_eq!(
                bits(&out),
                bits(&want),
                "case {case}: down vs v41_decode_moe_down"
            );
        }
    }

    /// The tiles (mma = true): the routed half (hq, idx, w, routed partial) is bitwise the rows path's; the shared
    /// half is deterministic, gives a row the same bits at B = 3, 4, 5 and 6 (oMLX: "the same result for any NB"),
    /// and stays close to the rows path.
    #[test]
    fn moe_tiles() {
        let _gpu = leo_mlx::test::gpu_lock();
        let d = reduced_dims();
        let k = VerifyFfnKernels::new(d.clone()).unwrap();
        let mut r = Rng::new(34);
        let wts = Weights::random(&d, &mut r);
        let w = wts.moe();
        let x6 = bf16(&r.f32s((6 * d.dim) as usize, 2.0), &[6, d.dim]);
        let x3 = ops::slice(&x6, &[0, 0], &[3, d.dim], &[1, 1]).unwrap();
        let x4 = ops::slice(&x6, &[0, 0], &[4, d.dim], &[1, 1]).unwrap();
        let x5 = ops::slice(&x6, &[0, 0], &[5, d.dim], &[1, 1]).unwrap();
        for (b, x) in [(3, &x3), (4, &x4), (5, &x5), (6, &x6)] {
            let (scores, xq) = k.gate(x, &w).unwrap();
            let rows = k.up(&scores, &xq, &w, b, false).unwrap();
            let tiles = k.up(&scores, &xq, &w, b, true).unwrap();
            let bitsf = |a: &Array| f32s(a).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert!(bitsf(&rows.hq) == bitsf(&tiles.hq), "B {b}: routed hq");
            assert_eq!(
                rows.idx.to_vec::<i32>().unwrap(),
                tiles.idx.to_vec::<i32>().unwrap(),
                "B {b}: idx"
            );
            assert!(bitsf(&rows.w) == bitsf(&tiles.w), "B {b}: w");
            let e = rel_l2(&f32s(&tiles.hqs), &f32s(&rows.hqs));
            assert!(e < 0.05, "B {b}: shared hqs rel l2 {e}");
        }
        let fl = crate::kernels::attn::tests::floats;
        let t6 = k.moe(&x6, &w, true).unwrap();
        let t6b = k.moe(&x6, &w, true).unwrap();
        assert_eq!(bits(&t6), bits(&t6b), "tiles rerun");
        let b6 = bits(&t6);
        for (b, x) in [(3, &x3), (4, &x4), (5, &x5), (6, &x6)] {
            let tb = k.moe(x, &w, true).unwrap();
            let rb = k.moe(x, &w, false).unwrap();
            let nb = (b * d.dim) as usize;
            assert_eq!(
                bits(&tb),
                b6[..nb],
                "a row's tile result at B = {b} vs B = 6"
            );
            let e = rel_l2(&fl(&tb), &fl(&rb));
            assert!(e < 0.02, "B {b}: tiles vs rows rel l2 {e}");
            if b == 6 {
                assert_ne!(bits(&tb), bits(&rb), "tiles and rows are different kernels");
            }
        }
    }

    /// hc_post_b row j is bitwise oMLX's single-token `v41_decode_hc_post` on row j, for B = 1..=6.
    #[test]
    fn hc_post_rows_match_single_token() {
        let _gpu = leo_mlx::test::gpu_lock();
        let d = reduced_dims();
        let (hc, dim) = (d.hc, d.dim);
        let k = VerifyFfnKernels::new(d.clone()).unwrap();
        let stock = STOCK_POST.build().unwrap();
        let mut r = Rng::new(35);
        for b in 1..=6 {
            let f = bf16(&r.f32s((b * dim) as usize, 1.0), &[b, dim]);
            let h = bf16(&r.f32s((b * hc * dim) as usize, 1.0), &[b, hc, dim]);
            let post = Array::from_slice(&r.f32s((b * hc) as usize, 2.0), &[b, hc]);
            let comb = Array::from_slice(&r.f32s((b * hc * hc) as usize, 1.0), &[b, hc, hc]);
            let out = k.hc_post(&f, &h, &post, &comb).unwrap();
            assert_eq!(out.shape(), [b * hc * dim]);
            let got = bits(&out);
            let flat = |a: &Array, n: i32| ops::reshape(a, &[b, n]).unwrap();
            let (h2, c2) = (flat(&h, hc * dim), flat(&comb, hc * hc));
            for j in 0..b {
                let one = |a: &Array| {
                    let n = a.shape()[1];
                    ops::reshape(&row(a, j), &[n]).unwrap()
                };
                let want = stock_post_spec(&d)
                    .call(&stock, &[&one(&f), &one(&h2), &one(&post), &one(&c2)])
                    .unwrap()
                    .remove(0);
                let n = (hc * dim) as usize;
                assert_eq!(
                    got[j as usize * n..(j as usize + 1) * n],
                    bits(&want)[..],
                    "B {b} row {j}"
                );
            }
        }
    }

    /// The dispatch's thresholds: below its band's threshold the per-slot kernels, from it the band's grouped path.
    #[test]
    fn dispatch_per_band() {
        for nb in 1..=16 {
            assert_eq!(
                MoePath::of(nb, true),
                if nb >= 3 {
                    MoePath::Grouped
                } else {
                    MoePath::Tiles
                },
                "{nb} rows, tiles band"
            );
            assert_eq!(
                MoePath::of(nb, false),
                if nb >= 3 {
                    MoePath::GroupedRows
                } else {
                    MoePath::Rows
                },
                "{nb} rows, rows band"
            );
        }
        assert_eq!((GROUPED_ROWS_TILES, GROUPED_ROWS_ROWS), (3, 3));
    }

    /// Both bands at 1–5 (including both dispatch switches), a ragged group,
    /// the second column tile and the maximum. The long test covers all 16 widths.
    #[test]
    fn dispatch_equals_per_slot_band() {
        dispatch_at([1, 2, 3, 4]);
    }

    #[test]
    fn dispatch_equals_per_slot_band_wide() {
        dispatch_at([5, 6, 9, 16]);
    }

    /// `moe_with_idx` (the dispatch) at every row count 1..=16 and both bands is bit for bit the band's per-slot
    /// kernels, on random rows and on rows that are all alike (every route on one set of experts, past the work item caps).
    #[test]
    #[ignore = "check-long: dispatch against per-slot kernels for every width"]
    fn dispatch_equals_per_slot_band_long() {
        dispatch_at(1..=16);
    }

    fn dispatch_at(widths: impl IntoIterator<Item = i32>) {
        let _gpu = leo_mlx::test::gpu_lock();
        let d = reduced_dims();
        let k = VerifyFfnKernels::new(d.clone()).unwrap();
        let mut r = Rng::new(61);
        let wts = Weights::random(&d, &mut r);
        let w = wts.moe();
        for nb in widths {
            let x = bf16(&r.f32s((nb * d.dim) as usize, 2.0), &[nb, d.dim]);
            let one = bf16(&r.f32s(d.dim as usize, 2.0), &[1, d.dim]);
            let same = ops::concatenate(&vec![&one; nb as usize], 0).unwrap();
            for (what, x) in [("random", &x), ("same rows", &same)] {
                let (scores, xq) = k.gate(x, &w).unwrap();
                for (mma, per_slot) in [(true, MoePath::Tiles), (false, MoePath::Rows)] {
                    let (got, got_idx) = k.moe_with_idx(x, &w, mma).unwrap();
                    // the tiles take at most MMA_MAX_ROWS rows in one call
                    let (mut want, mut want_idx) = (Vec::new(), Vec::new());
                    let chunk = if mma { MMA_MAX_ROWS } else { nb };
                    for r0 in (0..nb).step_by(chunk as usize) {
                        let r1 = (r0 + chunk).min(nb);
                        let (o, i) = k
                            .moe_on(
                                &ops::slice(
                                    &scores,
                                    &[r0 * d.n_experts],
                                    &[r1 * d.n_experts],
                                    &[1],
                                )
                                .unwrap(),
                                &ops::slice(&xq, &[r0 * d.dim], &[r1 * d.dim], &[1]).unwrap(),
                                &w,
                                per_slot,
                            )
                            .unwrap();
                        want.extend(bits(&o));
                        want_idx.extend(i.to_vec::<i32>().unwrap());
                    }
                    assert_eq!(bits(&got), want, "{what}, {nb} rows, mma {mma}: out");
                    assert_eq!(
                        got_idx.to_vec::<i32>().unwrap(),
                        want_idx,
                        "{what}, {nb} rows, mma {mma}: idx"
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_bad_inputs() {
        let _gpu = leo_mlx::test::gpu_lock();
        let d = reduced_dims();
        let (hc, dim) = (d.hc, d.dim);
        let k = VerifyFfnKernels::new(d.clone()).unwrap();
        let mut r = Rng::new(36);
        let wts = Weights::random(&d, &mut r);
        let w = wts.moe();
        // x as f32, x flat, and 17 rows forced on the tiles (on mma they take the grouped path)
        let xf = Array::from_slice(&r.f32s((2 * dim) as usize, 1.0), &[2, dim]);
        assert!(k.moe(&xf, &w, false).is_err());
        let x1 = bf16(&r.f32s(dim as usize, 1.0), &[dim]);
        assert!(k.moe(&x1, &w, false).is_err());
        let x17 = bf16(&r.f32s((17 * dim) as usize, 1.0), &[17, dim]);
        let (s17, xq17) = k.gate(&x17, &w).unwrap();
        assert!(k.moe_on(&s17, &xq17, &w, MoePath::Tiles).is_err());
        assert_eq!(MoePath::of(17, true), MoePath::Grouped);
        assert_eq!(MoePath::of(17, false), MoePath::GroupedRows);
        k.moe(&x17, &w, true).unwrap();
        // weights swapped (routed w2 where shared sw2 goes)
        let swapped = MoeWeights { sw2: w.w2, ..w };
        let x2 = bf16(&r.f32s((2 * dim) as usize, 1.0), &[2, dim]);
        assert!(k.moe(&x2, &swapped, false).is_err());
        // hc_post with a residual of the wrong size, and post as bf16
        let f = bf16(&r.f32s((2 * dim) as usize, 1.0), &[2, dim]);
        let h = bf16(&r.f32s((2 * hc * dim) as usize, 1.0), &[2, hc * dim]);
        let post = Array::from_slice(&r.f32s((2 * hc) as usize, 1.0), &[2, hc]);
        let comb = Array::from_slice(&r.f32s((2 * hc * hc) as usize, 1.0), &[2, hc * hc]);
        let h1 = bf16(&r.f32s((hc * dim) as usize, 1.0), &[1, hc * dim]);
        assert!(k.hc_post(&f, &h1, &post, &comb).is_err());
        let post_bf = bf16(&r.f32s((2 * hc) as usize, 1.0), &[2, hc]);
        assert!(k.hc_post(&f, &h, &post_bf, &comb).is_err());
        k.hc_post(&f, &h, &post, &comb).unwrap();
    }
}
