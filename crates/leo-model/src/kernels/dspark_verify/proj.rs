//! Verify projections: the R-row MXFP8 projections of the reference's verify block (`ref:fold/verify.py:396-414`).
//! - R < [`TILE_ROWS`]: oMLX's rows kernels (`decode_fused.py`, `mma=False`): `gemv_fp8_nb` for the wq_a / wkv pair
//!   and for wo_b alone (`:525`), `wqb_rope_nb` (`:576`), `woa_nb` (`:596`); each row bit for bit the single-token
//!   kernel's.
//! - R >= [`TILE_ROWS`]: the wide tiles (`fold/tilegemv.py`): `leo_tile_pair` (pair and wo_b alone),
//!   `leo_tile_wqb_rope`, `leo_tile_woa`, with `CONFIG`'s tile shapes. The reference's `pick()` falls back to stock's
//!   matrix tiles where `fits()` fails; Leo's projections are MXFP8 and every call has at most 8 rows, so a misfit is
//!   an error.
//! - `each_row` (one-pass row GEMVs, `fold/rowgemv.py`): the fp8 activation of the R rows, then `mxfp8_gemv_each` (one weight read,
//!   each row bit for bit its own single-row projection); the kernels are [`Fp8Act`] and [`Mxfp8Gemv`]
//!   (`v41_mxfp8_gemv_each_row`, the same verbatim source as `kernels/omlx/dspark/`).
//! - R >= [`MATMUL_ROWS`] (17, with tiles): wq_b and wo_b run on MLX's `quantized_matmul` (its matrix kernel on the
//!   tensor units) with the x rows cast to bf16 (exact: they are act_quant outputs), wq_b followed by `leo_rope_rows`
//!   (Leo's own kernel, the tile's RoPE epilogue). The same exact products summed in fp32 in another order: close to
//!   the tiles (rounding only), and each row's bits are independent of R within 17 ..= 32.
//!
//! Ragged verifies of two or more streams and 9 to 32 rows run [`super::native`] instead, where every rank qualified; solo
//! blocks, smaller calls and the fallback run these kernels.
//!
//! A block takes up to [`MAX_TILE_ROWS`] rows. Every tile or rows-kernel call takes at most [`CALL_ROWS`] (the census
//! kernels' limit): a larger block runs as ⌈R / 8⌉ calls on balanced row chunks, each of at least 4 rows, with the
//! outputs concatenated. Each row is computed from its own input row only (the rows kernels and `each_row` per row;
//! the wide tiles per vector, with vectors >= NB read as 0), so a row's bits are those of any call containing it,
//! whatever R and its chunk. Each chunk reads the weights once more: a 32-row block costs four weight passes of the
//! pair and wo_a. (Measured and not taken, docs/dspark.md §5: fp32 simdgroup-MMA tiles for 32 vectors, slower than
//! the chunks since at 8 rows these tiles already run at the MMA rate; the matmul path below 17 rows, padded to MLX's
//! matrix kernel, and for the pair, no faster than the chunks.)
//!
//! wo_b below [`TILE_ROWS`] is the stock rows kernel: the reference fuses it into a window producer there (the baked
//! `leo_fkp_..._gemv_fp8_nb_..._{2,3,4}` sources the census recorded), whose `ya` is the stock kernel's bit for bit;
//! the fused sums are not ported (the unfused sums give the same bits).

use anyhow::{Result, ensure};
use leo_mlx::ops::{self, Quantized};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg, tap};

use super::TILE_ROWS;
use crate::config::QuantMode;
use crate::kernels::attn::AttnDims;
use crate::kernels::def::{KernelDef, Spec, int_template, kernel_file};
use crate::kernels::engram::Fp8Act;
use crate::kernels::ffn::Mx;
use crate::kernels::prefill_ffn::Mxfp8Gemv;
use crate::load::Proj;

/// The most rows of a verify block the projections take.
pub(crate) const MAX_TILE_ROWS: usize = 32;
/// The most rows one kernel call takes (`tilegemv.MAX_ROWS`, `rowgemv.MAX_ROWS`; the rows kernels' NB).
pub(crate) const CALL_ROWS: usize = 8;
/// From this many rows (with tiles) wq_b + RoPE and wo_b run on MLX's quantized matmul instead of tile chunks. MLX
/// 0.33.0's `quantized_matmul` runs its matrix kernel above 16 rows (a vector kernel up to 16, whose sums differ in
/// order), so the band's rows are R-independent.
pub(crate) const MATMUL_ROWS: usize = 17;

/// The wide tiles' MMAs per step (`tilegemv.J`): a lane's 2 J weight bytes are one scale group.
const TILE_J: usize = 16;
/// The 8-element dummies of unused inputs (`DF._dummy`).
const DUMMY_LEN: usize = 8;

pub(crate) const GEMV_NB: KernelDef = KernelDef {
    name: "v41_decode_gemv_fp8_nb_m8g32_m8g32",
    inputs: &["x", "wa", "sa", "ba", "wb", "sb", "bb"],
    outputs: &["ya", "yb"],
    source: kernel_file!("omlx/dspark/v41_decode_gemv_fp8_nb_m8g32_m8g32.metal"),
    header: Some(kernel_file!("omlx/headers/decode_ab_fp8.h")),
};

pub(crate) const WQB_ROPE_NB: KernelDef = KernelDef {
    name: "v41_decode_wqb_rope_nb_m8g32",
    inputs: &["x", "w", "sc", "bi", "cosv", "sinv"],
    outputs: &["y"],
    source: kernel_file!("omlx/dspark/v41_decode_wqb_rope_nb_m8g32.metal"),
    header: Some(kernel_file!("omlx/headers/decode_w_fp8.h")),
};

pub(crate) const WOA_NB: KernelDef = KernelDef {
    name: "v41_decode_woa_nb",
    inputs: &["x", "w", "sc"],
    outputs: &["yq"],
    source: kernel_file!("omlx/dspark/v41_decode_woa_nb.metal"),
    header: Some(kernel_file!("omlx/headers/decode_helpers.h")),
};

pub(crate) const TILE_PAIR: KernelDef = KernelDef {
    name: "leo_tile_pair",
    inputs: &["x", "wa", "sa", "wb", "sb"],
    outputs: &["ya", "yb"],
    source: kernel_file!("fused/dspark/tile_pair.metal"),
    header: Some(kernel_file!("fused/headers/decode_wide_mma.h")),
};

pub(crate) const TILE_WQB_ROPE: KernelDef = KernelDef {
    name: "leo_tile_wqb_rope",
    inputs: &["x", "w", "sc", "cosv", "sinv"],
    outputs: &["y"],
    source: kernel_file!("fused/dspark/tile_wqb_rope.metal"),
    header: Some(kernel_file!("fused/headers/decode_wide_mma.h")),
};

pub(crate) const TILE_WOA: KernelDef = KernelDef {
    name: "leo_tile_woa",
    inputs: &["x", "w", "sc"],
    outputs: &["yq"],
    source: kernel_file!("fused/dspark/tile_woa.metal"),
    header: Some(kernel_file!("fused/headers/decode_wide_mma.h")),
};

/// All six are built with ensure_row_contiguous = true, atomic_outputs = false (as the census records).
#[cfg(test)]
pub(crate) const DEFS: [&KernelDef; 6] = [
    &GEMV_NB,
    &WQB_ROPE_NB,
    &WOA_NB,
    &TILE_PAIR,
    &TILE_WQB_ROPE,
    &TILE_WOA,
];

/// A wide tile's shape (`tilegemv.CONFIG`): `rt` row tiles of 8 rows per simdgroup, `ks` simdgroups splitting K,
/// `rh` row blocks per threadgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tile {
    pub rt: usize,
    pub ks: usize,
    pub rh: usize,
}

/// `CONFIG["pair"]`: wq_a / wkv.
pub(crate) const TILE_CFG_PAIR: Tile = Tile {
    rt: 1,
    ks: 8,
    rh: 1,
};
/// `CONFIG["wo_b"]`: wo_b alone on the pair kernel.
pub(crate) const TILE_CFG_WO_B: Tile = Tile {
    rt: 2,
    ks: 4,
    rh: 1,
};
/// `CONFIG["wqb_rope"]`.
pub(crate) const TILE_CFG_WQB_ROPE: Tile = Tile {
    rt: 4,
    ks: 2,
    rh: 2,
};
/// `CONFIG["woa"]`.
pub(crate) const TILE_CFG_WOA: Tile = Tile {
    rt: 4,
    ks: 8,
    rh: 2,
};

impl Tile {
    /// Rows per threadgroup: rh · 8 · rt.
    pub fn block(&self) -> usize {
        self.rh * 8 * self.rt
    }

    /// Threads per threadgroup: rh · ks simdgroups.
    pub fn threads(&self) -> usize {
        self.rh * self.ks * 32
    }

    /// `tilegemv._template(cfg, k, nb)`.
    fn template(&self, k: usize, r: usize) -> [(&'static str, i32); 6] {
        [
            ("K", int(k)),
            ("NB", int(r)),
            ("KS", int(self.ks)),
            ("RT", int(self.rt)),
            ("RH", int(self.rh)),
            ("J", int(TILE_J)),
        ]
    }

    /// The grid of `rows` output rows.
    fn grid(&self, rows: usize) -> [u32; 3] {
        [threads(rows / self.block() * self.threads()), 1, 1]
    }

    /// `tilegemv._ok(cfg, rows, k, nb)` without the row count (checked per call).
    fn fits(&self, rows: usize, k: usize) -> bool {
        k.is_multiple_of(8 * TILE_J)
            && (k / (8 * TILE_J)).is_multiple_of(self.ks)
            && rows.is_multiple_of(self.block())
    }
}

pub(super) fn int(x: usize) -> i32 {
    i32::try_from(x).expect("dimension fits i32")
}

pub(super) fn threads(x: usize) -> u32 {
    u32::try_from(x).expect("thread count fits u32")
}

pub(super) fn v(shape: &[usize], dt: Dtype) -> (Vec<i32>, Dtype) {
    (shape.iter().map(|&x| int(x)).collect(), dt)
}

/// An MXFP8 matrix [n, k] as the kernels take it: u32 [n, k/4], e8m0 scales u8 [n, k/32].
pub(super) fn mx_inputs(n: usize, k: usize) -> [(Vec<i32>, Dtype); 2] {
    [v(&[n, k / 4], Dtype::U32), v(&[n, k / 32], Dtype::U8)]
}

/// A GEMV pair (`a` [na, k] then `b` [nb_rows, k] on one input; `nb_rows = 0`: `a` alone).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PairDims {
    pub na: usize,
    pub nb_rows: usize,
    pub k: usize,
}

impl PairDims {
    /// wq_a [q_lora, dim] and wkv [head_dim, dim].
    pub fn pair(d: &AttnDims) -> Self {
        Self {
            na: d.q_lora,
            nb_rows: d.head_dim,
            k: d.dim,
        }
    }

    /// wo_b [dim, o_groups · o_lora] alone.
    pub fn wo_b(d: &AttnDims) -> Self {
        Self {
            na: d.dim,
            nb_rows: 0,
            k: d.wo_b_k(),
        }
    }
}

/// `decode_fused.gemv_fp8_nb(x, a, b, mma=False)` of `r` rows: the rows kernel (two simdgroups of 4 rows per
/// threadgroup); without `b`, wb / sb / bb are dummies and yb is an unwritten [r] output.
pub(crate) fn gemv_nb_spec(p: &PairDims, r: usize) -> Spec {
    let mut inputs = vec![v(&[r, p.k], Dtype::F32)];
    inputs.extend(mx_inputs(p.na, p.k));
    inputs.push(v(&[DUMMY_LEN], Dtype::F32));
    if p.nb_rows > 0 {
        inputs.extend(mx_inputs(p.nb_rows, p.k));
    } else {
        inputs.extend([v(&[DUMMY_LEN], Dtype::U32), v(&[DUMMY_LEN], Dtype::U8)]);
    }
    inputs.push(v(&[DUMMY_LEN], Dtype::F32));
    Spec {
        inputs,
        template: int_template([
            ("NA", int(p.na)),
            ("NB_ROWS", int(p.nb_rows)),
            ("K", int(p.k)),
            ("NB", int(r)),
        ]),
        grid: [threads((p.na + p.nb_rows).div_ceil(8) * 64), 1, 1],
        threadgroup: [64, 1, 1],
        outputs: vec![
            v(&[r * p.na], Dtype::BF16),
            v(&[r * p.nb_rows.max(1)], Dtype::BF16),
        ],
    }
}

/// `tilegemv.gemv_pair(x, a, b, cfg)` of `r` rows: without `b`, a's buffers stand in for b's (never read).
pub(crate) fn tile_pair_spec(p: &PairDims, t: &Tile, r: usize) -> Spec {
    let mut inputs = vec![v(&[r, p.k], Dtype::F32)];
    inputs.extend(mx_inputs(p.na, p.k));
    inputs.extend(mx_inputs(if p.nb_rows > 0 { p.nb_rows } else { p.na }, p.k));
    let mut template = vec![("NA", int(p.na)), ("NB_ROWS", int(p.nb_rows))];
    template.extend(t.template(p.k, r));
    Spec {
        inputs,
        template: int_template(template),
        grid: t.grid(p.na + p.nb_rows),
        threadgroup: [threads(t.threads()), 1, 1],
        outputs: vec![
            v(&[r * p.na], Dtype::BF16),
            v(&[r * p.nb_rows.max(1)], Dtype::BF16),
        ],
    }
}

/// `decode_fused.wqb_rope_nb(..., mma=False)` of `r` rows: q = RoPE(bf16(wq_b · qrq)) per row.
pub(crate) fn wqb_rope_nb_spec(d: &AttnDims, r: usize) -> Spec {
    let (n, k) = (d.heads * d.head_dim, d.q_lora);
    let mut inputs = vec![v(&[r, k], Dtype::F32)];
    inputs.extend(mx_inputs(n, k));
    inputs.extend([
        v(&[DUMMY_LEN], Dtype::F32),
        v(&[r, d.rope_dim / 2], Dtype::F32),
        v(&[r, d.rope_dim / 2], Dtype::F32),
    ]);
    Spec {
        inputs,
        template: int_template([
            ("N", int(n)),
            ("K", int(k)),
            ("HD", int(d.head_dim)),
            ("RD", int(d.rope_dim)),
            ("NB", int(r)),
        ]),
        grid: [threads(n / 8 * 64), 1, 1],
        threadgroup: [64, 1, 1],
        outputs: vec![v(&[r * n], Dtype::BF16)],
    }
}

/// `tilegemv.wqb_rope(att, qrq, cos, sin, c)` of `r` rows.
pub(crate) fn tile_wqb_rope_spec(d: &AttnDims, r: usize) -> Spec {
    let (n, k, t) = (d.heads * d.head_dim, d.q_lora, TILE_CFG_WQB_ROPE);
    let mut inputs = vec![v(&[r, k], Dtype::F32)];
    inputs.extend(mx_inputs(n, k));
    inputs.extend([
        v(&[r, d.rope_dim / 2], Dtype::F32),
        v(&[r, d.rope_dim / 2], Dtype::F32),
    ]);
    let mut template = vec![
        ("N", int(n)),
        ("HD", int(d.head_dim)),
        ("RD", int(d.rope_dim)),
    ];
    template.extend(t.template(k, r));
    Spec {
        inputs,
        template: int_template(template),
        grid: t.grid(n),
        threadgroup: [threads(t.threads()), 1, 1],
        outputs: vec![v(&[r * n], Dtype::BF16)],
    }
}

/// `decode_fused.woa_nb(..., mma=False)` of `r` rows: yq = act_quant(bf16(wo_a_g · oq_g)) per group and row.
pub(crate) fn woa_nb_spec(d: &AttnDims, r: usize) -> Spec {
    let (rows, k) = (d.o_groups * d.o_lora, d.woa_k());
    let mut inputs = vec![v(&[r, d.heads * d.head_dim], Dtype::F32)];
    inputs.extend(mx_inputs(rows, k));
    Spec {
        inputs,
        template: int_template([
            ("R", int(d.o_lora)),
            ("K", int(k)),
            ("G", int(d.o_groups)),
            ("NB", int(r)),
        ]),
        grid: [threads(rows / 32 * 256), 1, 1],
        threadgroup: [256, 1, 1],
        outputs: vec![v(&[r * rows], Dtype::F32)],
    }
}

/// `tilegemv.woa(att, oq, c)` of `r` rows.
pub(crate) fn tile_woa_spec(d: &AttnDims, r: usize) -> Spec {
    let (rows, k, t) = (d.o_groups * d.o_lora, d.woa_k(), TILE_CFG_WOA);
    let mut inputs = vec![v(&[r, d.heads * d.head_dim], Dtype::F32)];
    inputs.extend(mx_inputs(rows, k));
    let mut template = vec![("R", int(d.o_lora)), ("G", int(d.o_groups))];
    template.extend(t.template(k, r));
    Spec {
        inputs,
        template: int_template(template),
        grid: t.grid(rows),
        threadgroup: [threads(t.threads()), 1, 1],
        outputs: vec![v(&[r * rows], Dtype::F32)],
    }
}

/// The kernel and setup of the wq_a / wkv pair of `r` rows: the rows kernel when `!tiles`, the wide tile when `tiles`.
pub(crate) fn pair_call(d: &AttnDims, r: usize, tiles: bool) -> (&'static KernelDef, Spec) {
    let p = PairDims::pair(d);
    if tiles {
        (&TILE_PAIR, tile_pair_spec(&p, &TILE_CFG_PAIR, r))
    } else {
        (&GEMV_NB, gemv_nb_spec(&p, r))
    }
}

/// The kernel and setup of wo_b alone of `r` rows.
pub(crate) fn wo_b_call(d: &AttnDims, r: usize, tiles: bool) -> (&'static KernelDef, Spec) {
    let p = PairDims::wo_b(d);
    if tiles {
        (&TILE_PAIR, tile_pair_spec(&p, &TILE_CFG_WO_B, r))
    } else {
        (&GEMV_NB, gemv_nb_spec(&p, r))
    }
}

/// The kernel and setup of wq_b + RoPE of `r` rows.
pub(crate) fn wqb_rope_call(d: &AttnDims, r: usize, tiles: bool) -> (&'static KernelDef, Spec) {
    if tiles {
        (&TILE_WQB_ROPE, tile_wqb_rope_spec(d, r))
    } else {
        (&WQB_ROPE_NB, wqb_rope_nb_spec(d, r))
    }
}

/// The kernel and setup of wo_a + act_quant of `r` rows.
pub(crate) fn woa_call(d: &AttnDims, r: usize, tiles: bool) -> (&'static KernelDef, Spec) {
    if tiles {
        (&TILE_WOA, tile_woa_spec(d, r))
    } else {
        (&WOA_NB, woa_nb_spec(d, r))
    }
}

/// Fails unless `p` is MXFP8 with 32-element groups (the only format these kernels read).
pub(super) fn check_mxfp8(what: &str, p: &Proj) -> Result<()> {
    let s = p.spec;
    ensure!(
        s.mode == QuantMode::Mxfp8 && s.bits == 8 && s.group_size == 32,
        "{what}: {s:?}, the verify projections take MXFP8 group 32 only"
    );
    Ok(())
}

/// The row count of a block input `x` [R, ..]: 1 ..= [`MAX_TILE_ROWS`].
fn block_rows(what: &str, x: &Array) -> Result<usize> {
    let s = x.shape();
    ensure!(
        s.len() == 2 && (1..=int(MAX_TILE_ROWS)).contains(&s[0]),
        "{what}: {s:?}, expected [R, ..] with 1 <= R <= {MAX_TILE_ROWS}"
    );
    Ok(s[0] as usize)
}

fn reshape(a: &Array, r: usize, n: usize) -> Result<Array> {
    ops::reshape(a, &[int(r), int(n)])
}

/// The row chunks `(first row, rows)` of an R-row block: one chunk up to [`CALL_ROWS`] rows, else ⌈R / 8⌉
/// chunks of balanced sizes (each at least 4 rows when R > 8).
fn row_chunks(r: usize) -> Vec<(usize, usize)> {
    let n = r.div_ceil(CALL_ROWS).max(1);
    let (q, rem) = (r / n, r % n);
    let mut start = 0;
    (0..n)
        .map(|i| {
            let len = q + usize::from(i < rem);
            let c = (start, len);
            start += len;
            c
        })
        .collect()
}

/// `f(chunks, rows)` on the row chunks ([`row_chunks`]) of the R-row inputs `xs` ([R, ..] each, sliced alike), each
/// output [rows, ..] concatenated along rows: `f`'s outputs for the whole block.
fn by_chunks(
    r: usize,
    xs: &[&Array],
    f: impl Fn(&[&Array], usize) -> Result<Vec<Array>>,
) -> Result<Vec<Array>> {
    let chunks = row_chunks(r);
    if chunks.len() == 1 {
        return f(xs, r);
    }
    let mut parts: Vec<Vec<Array>> = Vec::with_capacity(chunks.len());
    for (r0, n) in chunks {
        let sliced = xs
            .iter()
            .map(|x| {
                let s = x.shape();
                ensure!(s.len() == 2, "row chunks of a {s:?} input");
                ops::slice(x, &[int(r0), 0], &[int(r0 + n), s[1]], &[1, 1])
            })
            .collect::<Result<Vec<Array>>>()?;
        let refs: Vec<&Array> = sliced.iter().collect();
        parts.push(f(&refs, n)?);
    }
    (0..parts[0].len())
        .map(|i| {
            let outs: Vec<&Array> = parts.iter().map(|p| &p[i]).collect();
            ops::concatenate(&outs, 0)
        })
        .collect()
}

/// MLX's `quantized_matmul` of rows x [.., M, K] on an MXFP8 weight [N, K].
pub(crate) fn mxfp8_matmul(x: &Array, w: &Array, scales: &Array) -> Result<Array> {
    tap::primitive("mlx_quantized_matmul", &[x, w, scales], |a| {
        let q = Quantized {
            w: a[1],
            scales: a[2],
            biases: None,
            group_size: 32,
            bits: 8,
            mode: "mxfp8",
        };
        ops::quantized_matmul(a[0], &q, true)
    })
}

/// The verify projection kernels (rows kernels, wide tiles, the matmul path's RoPE) and the each_row projection.
pub(crate) struct ProjKernels {
    dims: AttnDims,
    gemv_nb: MetalKernel,
    wqb_rope_nb: MetalKernel,
    woa_nb: MetalKernel,
    tile_pair: MetalKernel,
    tile_wqb_rope: MetalKernel,
    tile_woa: MetalKernel,
    rope_rows: MetalKernel,
    act: Fp8Act,
    gemv: Mxfp8Gemv,
    dummy_f32: Array,
    dummy_u32: Array,
    dummy_u8: Array,
}

impl ProjKernels {
    /// Builds the kernels for this rank's `dims`; fails where a wide tile does not take the shapes (the reference's
    /// `fits()`, which would fall back to stock's tiles) or the rows kernels' layout does not.
    pub fn new(dims: AttnDims) -> Result<Self> {
        let d = &dims;
        let (pair, wo_b) = (PairDims::pair(d), PairDims::wo_b(d));
        for (what, p, t) in [
            ("wq_a / wkv", pair, TILE_CFG_PAIR),
            ("wo_b", wo_b, TILE_CFG_WO_B),
        ] {
            ensure!(
                p.na.is_multiple_of(8 * t.rt)
                    && p.nb_rows.is_multiple_of(8 * t.rt)
                    && t.fits(p.na + p.nb_rows, p.k),
                "{what} {p:?} does not fit the wide tile {t:?}"
            );
            ensure!(
                p.k.is_multiple_of(32) && p.na.is_multiple_of(4) && p.nb_rows.is_multiple_of(4),
                "{what} {p:?} does not fit the rows kernel's 4-row simdgroups"
            );
        }
        let nq = d.heads * d.head_dim;
        let t = TILE_CFG_WQB_ROPE;
        ensure!(
            t.fits(nq, d.q_lora) && d.head_dim.is_multiple_of(t.block()),
            "wq_b {nq} x {} (head_dim {}) does not fit the wide tile {t:?}",
            d.q_lora,
            d.head_dim
        );
        ensure!(
            nq.is_multiple_of(8)
                && d.q_lora.is_multiple_of(32)
                && d.rope_dim.is_multiple_of(2)
                && d.rope_dim <= d.head_dim,
            "wq_b {nq} x {} with rope_dim {} does not fit the rows kernel",
            d.q_lora,
            d.rope_dim
        );
        let t = TILE_CFG_WOA;
        let rows = d.o_groups * d.o_lora;
        ensure!(
            d.o_groups > 0 && (d.heads * d.head_dim).is_multiple_of(d.o_groups),
            "{} heads of {} do not split into {} wo_a groups",
            d.heads,
            d.head_dim,
            d.o_groups
        );
        ensure!(
            t.fits(rows, d.woa_k())
                && d.o_lora.is_multiple_of(t.block())
                && t.block().is_multiple_of(32),
            "wo_a {rows} x {} (o_lora {}) does not fit the wide tile {t:?}",
            d.woa_k(),
            d.o_lora
        );
        ensure!(
            d.o_lora.is_multiple_of(32) && d.woa_k().is_multiple_of(32),
            "wo_a o_lora {} / K {} do not fit the rows kernel's 32-row act_quant groups",
            d.o_lora,
            d.woa_k()
        );
        let dummy_f32 = Array::from_slice(&[0.0f32; DUMMY_LEN], &[DUMMY_LEN as i32]);
        let dummy_u32 = Array::from_slice(&[0u32; DUMMY_LEN], &[DUMMY_LEN as i32]);
        let dummy_u8 = Array::from_slice(&[0u8; DUMMY_LEN], &[DUMMY_LEN as i32]);
        leo_mlx::eval(&[&dummy_f32, &dummy_u32, &dummy_u8])?;
        Ok(Self {
            dims,
            gemv_nb: GEMV_NB.build()?,
            wqb_rope_nb: WQB_ROPE_NB.build()?,
            woa_nb: WOA_NB.build()?,
            tile_pair: TILE_PAIR.build()?,
            tile_wqb_rope: TILE_WQB_ROPE.build()?,
            tile_woa: TILE_WOA.build()?,
            rope_rows: KernelDef {
                name: "leo_rope_rows",
                inputs: &["y", "cosv", "sinv"],
                outputs: &["out"],
                source: kernel_file!("leo/wide_proj/rope_rows.metal"),
                header: None,
            }
            .build()?,
            act: Fp8Act::new()?,
            gemv: Mxfp8Gemv::new()?,
            dummy_f32,
            dummy_u32,
            dummy_u8,
        })
    }

    /// The kernel of `def` (one of [`DEFS`]).
    fn kernel(&self, def: &KernelDef) -> &MetalKernel {
        match def.name {
            n if n == GEMV_NB.name => &self.gemv_nb,
            n if n == WQB_ROPE_NB.name => &self.wqb_rope_nb,
            n if n == WOA_NB.name => &self.woa_nb,
            n if n == TILE_PAIR.name => &self.tile_pair,
            n if n == TILE_WQB_ROPE.name => &self.tile_wqb_rope,
            n if n == TILE_WOA.name => &self.tile_woa,
            n => unreachable!("{n} is not a projection kernel"),
        }
    }

    /// Runs a pair call (`(def, spec)` of [`pair_call`] / [`wo_b_call`]): (ya [R, na], yb [R, nb_rows] when `b`).
    fn run_pair(
        &self,
        (def, spec): (&KernelDef, Spec),
        p: &PairDims,
        x: &Array,
        a: &Proj,
        b: Option<&Proj>,
    ) -> Result<(Array, Option<Array>)> {
        let r = x.shape()[0] as usize;
        let k = self.kernel(def);
        let mut out = if def.name == TILE_PAIR.name {
            let (wb, sb) = b.map_or((&a.weight, &a.scales), |b| (&b.weight, &b.scales));
            spec.call(k, &[x, &a.weight, &a.scales, wb, sb])?
        } else {
            let (wb, sb) = b.map_or((&self.dummy_u32, &self.dummy_u8), |b| {
                (&b.weight, &b.scales)
            });
            let f = &self.dummy_f32;
            spec.call(k, &[x, &a.weight, &a.scales, f, wb, sb, f])?
        }
        .into_iter();
        let (Some(ya), Some(yb)) = (out.next(), out.next()) else {
            unreachable!("launch checks the output count")
        };
        let ya = reshape(&ya, r, p.na)?;
        let yb = match b {
            Some(_) => Some(reshape(&yb, r, p.nb_rows)?),
            None => None,
        };
        Ok((ya, yb))
    }

    /// wq_a and wkv of the R rows: xq f32 [R, dim] (mix's act_quant output) -> (qa bf16 [R, q_lora], kv bf16
    /// [R, head_dim]), one dispatch per row chunk. Rows kernel when `!tiles`, wide tile `leo_tile_pair` when `tiles`.
    pub fn pair(&self, xq: &Array, wq_a: &Proj, wkv: &Proj, tiles: bool) -> Result<(Array, Array)> {
        let r = block_rows("pair input", xq)?;
        let out = by_chunks(r, &[xq], |x, r| {
            let (qa, kv) = self.pair_with(pair_call(&self.dims, r, tiles), x[0], wq_a, wkv)?;
            Ok(vec![qa, kv])
        })?;
        let [qa, kv]: [Array; 2] = out.try_into().expect("two outputs");
        Ok((qa, kv))
    }

    fn pair_with(
        &self,
        call: (&KernelDef, Spec),
        xq: &Array,
        wq_a: &Proj,
        wkv: &Proj,
    ) -> Result<(Array, Array)> {
        check_mxfp8("wq_a", wq_a)?;
        check_mxfp8("wkv", wkv)?;
        let p = PairDims::pair(&self.dims);
        let (qa, kv) = self.run_pair(call, &p, xq, wq_a, Some(wkv))?;
        Ok((qa, kv.expect("the pair has b")))
    }

    /// wq_b + RoPE: qrq f32 [R, q_lora], cos / sin f32 [R, rope_dim / 2] -> q bf16 [R, heads · head_dim]: one
    /// dispatch per row chunk, or from [`MATMUL_ROWS`] rows (with `tiles`) MLX's quantized matmul and
    /// `leo_rope_rows`.
    pub fn wqb_rope(
        &self,
        qrq: &Array,
        wq_b: &Proj,
        cos: &Array,
        sin: &Array,
        tiles: bool,
    ) -> Result<Array> {
        let r = block_rows("wq_b input", qrq)?;
        if tiles && r >= MATMUL_ROWS {
            check_mxfp8("wq_b", wq_b)?;
            let y = self.matmul(qrq, wq_b)?;
            return self.rope_rows(&y, cos, sin);
        }
        let out = by_chunks(r, &[qrq, cos, sin], |x, r| {
            let call = wqb_rope_call(&self.dims, r, tiles);
            Ok(vec![self.wqb_rope_with(call, x[0], wq_b, x[1], x[2])?])
        })?;
        first(out)
    }

    fn wqb_rope_with(
        &self,
        (def, spec): (&KernelDef, Spec),
        qrq: &Array,
        wq_b: &Proj,
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        check_mxfp8("wq_b", wq_b)?;
        let r = qrq.shape()[0] as usize;
        let k = self.kernel(def);
        let y = if def.name == TILE_WQB_ROPE.name {
            spec.call(k, &[qrq, &wq_b.weight, &wq_b.scales, cos, sin])?
        } else {
            let inputs = [qrq, &wq_b.weight, &wq_b.scales, &self.dummy_f32, cos, sin];
            spec.call(k, &inputs)?
        };
        reshape(&first(y)?, r, self.dims.heads * self.dims.head_dim)
    }

    /// The matmul path ([`MATMUL_ROWS`] ..= [`MAX_TILE_ROWS`] rows): x f32 [R, K] (an act_quant output) times an MXFP8
    /// weight [N, K] on MLX 0.33.0's `quantized_matmul` -> bf16 [R, N]. Exactness: x is on the act_quant grid (an
    /// E4M3 value times a power of two), exact in bf16; the weight dequantizes exactly to bf16 (E4M3 times an e8m0
    /// scale); the products are exact and summed in fp32, rounded once to bf16, as the tiles do, in another order
    /// (rounding only). Each row's bits do not depend on the other rows or on R within the band.
    fn matmul(&self, x: &Array, w: &Proj) -> Result<Array> {
        let s = x.shape();
        ensure!(
            s.len() == 2
                && (MATMUL_ROWS..=MAX_TILE_ROWS).contains(&(s[0] as usize))
                && x.dtype() == Dtype::F32,
            "matmul input x {s:?} {:?}, expected f32 [R, K] with {MATMUL_ROWS} <= R <= {MAX_TILE_ROWS}",
            x.dtype()
        );
        mxfp8_matmul(&ops::astype(x, Dtype::BF16)?, &w.weight, &w.scales)
    }

    /// `leo_rope_rows`: RoPE of the matmul path's q rows y bf16 [R, heads · head_dim] with cos / sin f32
    /// [R, rope_dim / 2] -> q bf16 [R, heads · head_dim].
    pub(super) fn rope_rows(&self, y: &Array, cos: &Array, sin: &Array) -> Result<Array> {
        let d = &self.dims;
        let (r, n) = (y.shape()[0], int(d.heads * d.head_dim));
        let half = int(d.rope_dim / 2);
        ensure!(
            y.shape() == [r, n] && y.dtype() == Dtype::BF16,
            "rope_rows y {:?} {:?}",
            y.shape(),
            y.dtype()
        );
        for (what, a) in [("cos", cos), ("sin", sin)] {
            ensure!(
                a.shape() == [r, half] && a.dtype() == Dtype::F32,
                "rope_rows {what} {:?} {:?}, expected f32 [{r}, {half}]",
                a.shape(),
                a.dtype()
            );
        }
        let out = self.rope_rows.call(&KernelCall {
            inputs: &[y, cos, sin],
            template: &[
                ("N", TArg::Int(n)),
                ("HD", TArg::Int(int(d.head_dim))),
                ("RD", TArg::Int(int(d.rope_dim))),
            ],
            grid: [threads(r as usize * d.heads * d.head_dim / 2), 1, 1],
            threadgroup: [256, 1, 1],
            out_shapes: &[&[r, n]],
            out_dtypes: &[Dtype::BF16],
            init_value: None,
        })?;
        first(out)
    }

    /// wo_a + act_quant: oq f32 [R, heads · head_dim] -> yq f32 [R, o_groups · o_lora] (the wo_b input), one
    /// dispatch per row chunk.
    pub fn woa(&self, oq: &Array, wo_a_mx: &Proj, tiles: bool) -> Result<Array> {
        let r = block_rows("wo_a input", oq)?;
        let out = by_chunks(r, &[oq], |x, r| {
            Ok(vec![self.woa_with(
                woa_call(&self.dims, r, tiles),
                x[0],
                wo_a_mx,
            )?])
        })?;
        first(out)
    }

    fn woa_with(
        &self,
        (def, spec): (&KernelDef, Spec),
        oq: &Array,
        wo_a_mx: &Proj,
    ) -> Result<Array> {
        check_mxfp8("wo_a", wo_a_mx)?;
        let r = oq.shape()[0] as usize;
        let y = spec.call(self.kernel(def), &[oq, &wo_a_mx.weight, &wo_a_mx.scales])?;
        reshape(&first(y)?, r, self.dims.o_groups * self.dims.o_lora)
    }

    /// wo_b alone (sums unfused): yq f32 [R, o_groups · o_lora] -> this rank's partial bf16 [R, dim]: one dispatch
    /// per row chunk, or from [`MATMUL_ROWS`] rows (with `tiles`) MLX's quantized matmul.
    pub fn wo_b(&self, yq: &Array, wo_b: &Proj, tiles: bool) -> Result<Array> {
        let r = block_rows("wo_b input", yq)?;
        if tiles && r >= MATMUL_ROWS {
            check_mxfp8("wo_b", wo_b)?;
            let y = self.matmul(yq, wo_b)?;
            let want = [int(r), int(self.dims.dim)];
            ensure!(
                y.shape() == want,
                "wo_b output {:?}, expected {want:?}",
                y.shape()
            );
            return Ok(y);
        }
        let out = by_chunks(r, &[yq], |x, r| {
            Ok(vec![self.wo_b_with(
                wo_b_call(&self.dims, r, tiles),
                x[0],
                wo_b,
            )?])
        })?;
        first(out)
    }

    fn wo_b_with(&self, call: (&KernelDef, Spec), yq: &Array, wo_b: &Proj) -> Result<Array> {
        check_mxfp8("wo_b", wo_b)?;
        let p = PairDims::wo_b(&self.dims);
        Ok(self.run_pair(call, &p, yq, wo_b, None)?.0)
    }

    /// `each_row`: the R rows `x` bf16 [R, K] (not yet act-quantized) times one MXFP8 weight [N, K] -> bf16 [R, N],
    /// one weight pass per row chunk, each row bit for bit the single-row projection (fp8 activation, then MXFP8
    /// `quantized_matmul`; the indexer's wq_b, the Engram's split wkv rows). 1 <= R <= [`MAX_TILE_ROWS`],
    /// K % 256 == 0, N % 8 == 0.
    pub fn each_row(&self, x: &Array, w: &Proj) -> Result<Array> {
        check_mxfp8("each_row weight", w)?;
        let r = block_rows("each_row input", x)?;
        ensure!(
            x.dtype() == Dtype::BF16,
            "each_row input is {:?}, expected bf16",
            x.dtype()
        );
        let m = Mx {
            weight: w.weight.clone(),
            scales: w.scales.clone(),
        };
        let out = by_chunks(r, &[x], |x, _| {
            let xq = self.act.call(x[0])?;
            Ok(vec![self.gemv.each(&xq, &m)?])
        })?;
        first(out)
    }
}

fn first(v: Vec<Array>) -> Result<Array> {
    v.into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("kernel returned no output"))
}

// The tiles take the blocks from TILE_ROWS rows up to MAX_TILE_ROWS, in calls of at most CALL_ROWS rows.
const _: () = assert!(TILE_ROWS <= CALL_ROWS && CALL_ROWS <= MAX_TILE_ROWS);

#[cfg(test)]
pub(super) mod tests {
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    use leo_mlx::test::gpu_lock;
    use leo_mlx::{KernelCall, TArg};
    use leo_tp::{Collective, Identity, WindowRole, window_kernel};
    use serde_json::Value;

    use super::*;
    use crate::config::QuantSpec;
    use crate::kernels::attn::AttnKernels;
    use crate::kernels::attn::tests::{
        REDUCED_NORM_EPS, REDUCED_TP2, Rng, act_quant, bf16_array, floats, rel_l2,
    };
    use crate::kernels::census::{self, input, ints3, template, tensors};
    use crate::kernels::dspark_verify::{SAMPLED_TILE_ROWS, TILE_ROWS, tiles};
    use crate::kernels::prefill_ffn::{gemv_each_launch, mxfp8};

    /// The census parts.
    const PARTS: [&str; 2] = ["wide-tile-d1", "wide-tile-d5"];
    /// The prefix of the fused wo_b producers (R < TILE_ROWS), edits of [`GEMV_NB`].
    const FUSED_WO_B: &str = "leo_fkp_custom_kernel_v41_decode_gemv_fp8_nb_m8g32_m8g32_";

    fn kernels_dir() -> PathBuf {
        leo_paths::source_root().join("kernels")
    }

    fn shape(t: &Value) -> Vec<i32> {
        census::ints(&t["shape"])
    }
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum Role {
        Pair,
        WoB,
        WqbRope,
        Woa,
        EachRow,
    }

    fn role_of(call: &Value) -> Option<Role> {
        let k = call["kernel"].as_str().unwrap();
        if k == GEMV_NB.name || k == TILE_PAIR.name {
            return Some(match input(call, "wa")["src"].as_str().unwrap() {
                "layers.{L}.attn.wq_a.weight" => Role::Pair,
                "layers.{L}.attn.wo_b.weight" => Role::WoB,
                src => panic!("{k} on {src}"),
            });
        }
        if k.starts_with(FUSED_WO_B) {
            return Some(Role::WoB);
        }
        if k == WQB_ROPE_NB.name || k == TILE_WQB_ROPE.name {
            return Some(Role::WqbRope);
        }
        if k == WOA_NB.name || k == TILE_WOA.name {
            return Some(Role::Woa);
        }
        (k == "v41_mxfp8_gemv_each_row").then_some(Role::EachRow)
    }

    /// The verify block's row count of a call, from its `at` tags (`d<depth>:verify_R<r>:<site>`), all equal.
    fn verify_rows(call: &Value) -> usize {
        let rows: BTreeSet<usize> = call["at"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| {
                let a = a.as_str().unwrap();
                let phase = a.split(':').nth(1).unwrap();
                let r = phase
                    .strip_prefix("verify_R")
                    .unwrap_or_else(|| panic!("{} at {a}", call["kernel"]));
                r.parse().unwrap()
            })
            .collect();
        assert_eq!(rows.len(), 1, "{}: {rows:?}", call["kernel"]);
        rows.into_iter().next().unwrap()
    }

    fn all_calls(m: &'static Value) -> impl Iterator<Item = &'static Value> {
        PARTS
            .into_iter()
            .flat_map(|p| m["parts"][p]["calls"].as_array().unwrap().iter())
    }

    #[test]
    fn definitions_match_census() {
        let m = census::dspark();
        let dir = kernels_dir();
        for def in DEFS {
            census::check_def(m, def);
        }
        // each_row runs the prefill wrapper of the same verbatim kernel (its prefill copy)
        let k = &m["kernels"]["v41_mxfp8_gemv_each_row"];
        assert_eq!(k["source"], "omlx/dspark/v41_mxfp8_gemv_each_row.metal");
        assert_eq!(k["header"], "omlx/headers/fp8_qdot.h");
        assert_eq!(k["input_names"], serde_json::json!(["w", "scales", "x"]));
        assert_eq!(k["output_names"], serde_json::json!(["y"]));
        assert_eq!(k["ensure_row_contiguous"], true);
        let prefill = &census::prefill()["kernels"]["v41_mxfp8_gemv_each_row"];
        for file in ["source", "header"] {
            let read = |k: &Value| std::fs::read(dir.join(k[file].as_str().unwrap())).unwrap();
            assert!(read(k) == read(prefill), "each_row {file} texts differ");
        }
        // its input quantization is Fp8Act (kernels/omlx/v41_fp8_activation.metal)
        let k = &m["kernels"]["v41_fp8_activation"];
        assert_eq!(k["source"], "omlx/v41_fp8_activation.metal");
        // the fused wo_b producers edit the rows kernel and bake its template (checked per call below)
        let fused: Vec<&String> = m["kernels"]
            .as_object()
            .unwrap()
            .keys()
            .filter(|n| n.starts_with(FUSED_WO_B))
            .collect();
        assert_eq!(fused.len(), 3, "{fused:?}");
        for n in fused {
            assert_eq!(m["kernels"][n]["edit_of"], GEMV_NB.name, "{n}");
        }
    }

    /// Every recorded call of these kernels (wide-tile-d1, wide-tile-d5: R = 2 ... 6, every layer and depth) is the call the
    /// wrappers make: kernel choice (rows / tiles at TILE_ROWS), inputs, template, grid, threadgroup, outputs and
    /// dummies. Below TILE_ROWS the census recorded wo_b as the fused producer; the rows kernel Leo runs
    /// there has its baked template and the same inputs, grid and threadgroup.
    #[test]
    fn projections_match_census() {
        let m = census::dspark();
        let d = REDUCED_TP2;
        let mut seen = BTreeSet::new();
        let mut each_src = BTreeSet::new();
        for call in all_calls(m) {
            let Some(role) = role_of(call) else {
                continue;
            };
            let kname = call["kernel"].as_str().unwrap();
            let r = verify_rows(call);
            let x = if role == Role::EachRow {
                input(call, "x")
            } else {
                &call["inputs"][0]
            };
            assert_eq!(shape(x)[0] as usize, r, "{kname}: rows of x");
            seen.insert((role, r));
            if role == Role::EachRow {
                let w = input(call, "w");
                let (xs, n) = (shape(x), shape(w)[0]);
                let l = gemv_each_launch(&xs, n).unwrap();
                assert_eq!(l.template, template(&call["template"]));
                assert_eq!(l.grid, ints3(&call["grid"]));
                assert_eq!(l.threadgroup, ints3(&call["threadgroup"]));
                assert_eq!(l.outputs, tensors(&call["outputs"]));
                let k = xs[1];
                assert_eq!(
                    tensors(&call["inputs"]),
                    [
                        (vec![n, k / 4], Dtype::U32),
                        (vec![n, k / 32], Dtype::U8),
                        (xs.clone(), Dtype::BF16)
                    ]
                );
                assert_eq!(x["src"], "v41_fp8_activation.y");
                each_src.insert(w["src"].as_str().unwrap().to_string());
                continue;
            }
            let use_tiles = tiles(r);
            let (def, spec) = match role {
                Role::Pair => pair_call(&d, r, use_tiles),
                Role::WoB => wo_b_call(&d, r, use_tiles),
                Role::WqbRope => wqb_rope_call(&d, r, use_tiles),
                Role::Woa => woa_call(&d, r, use_tiles),
                Role::EachRow => unreachable!(),
            };
            assert_eq!(call["init_value"], Value::Null, "{kname}");
            if kname == def.name {
                assert_eq!(spec, census::recorded(call), "{kname} R{r}");
            } else {
                assert!(
                    role == Role::WoB && !tiles(r) && kname.starts_with(FUSED_WO_B),
                    "R{r} {role:?}: recorded {kname}, Leo runs {}",
                    def.name
                );
                let baked = &m["kernels"][kname]["generated_with"]["template"];
                assert_eq!(spec.template, template(baked), "{kname}");
                assert_eq!(spec.inputs, tensors(&call["inputs"]), "{kname}");
                assert_eq!(spec.grid, ints3(&call["grid"]), "{kname}");
                assert_eq!(spec.threadgroup, ints3(&call["threadgroup"]), "{kname}");
                // its ya is [R, dim], the rows kernel's [R · dim] (reshaped by the wrapper); yb is unwritten
                let outs = tensors(&call["outputs"]);
                let n = |s: &[i32]| s.iter().product::<i32>();
                assert_eq!(n(&outs[0].0), n(&spec.outputs[0].0));
                assert_eq!(outs[0].1, spec.outputs[0].1);
                assert_eq!(outs[1], spec.outputs[1]);
                assert_eq!(call["messages"], r);
            }
            for t in call["inputs"].as_array().unwrap() {
                if let Some(val) = t.get("value") {
                    let zero = val
                        .as_array()
                        .unwrap()
                        .iter()
                        .all(|x| x.as_f64() == Some(0.0));
                    assert!(zero, "{kname}: dummy {} is not zero", t["name"]);
                }
            }
            // the tile without b binds a's buffers for b's (never read)
            if def.name == TILE_PAIR.name && role == Role::WoB {
                assert_eq!(input(call, "wb")["src"], input(call, "wa")["src"]);
                assert_eq!(input(call, "sb")["src"], input(call, "sa")["src"]);
            }
        }
        for role in [
            Role::Pair,
            Role::WoB,
            Role::WqbRope,
            Role::Woa,
            Role::EachRow,
        ] {
            for r in 2..=6 {
                assert!(seen.contains(&(role, r)), "no recorded {role:?} at R{r}");
            }
        }
        assert_eq!(
            each_src,
            BTreeSet::from([
                "layers.{L}.attn.indexer.wq_b.weight".to_string(),
                "layers.{L}.engram.wkv.weight[rank rows]".to_string()
            ])
        );
        // each_row's fp8 activation of the R rows [R, K]: Fp8Act's launch (one thread per element, 256 per group)
        let mut acts = 0;
        for call in all_calls(m) {
            let x = &call["inputs"][0];
            if call["kernel"] != "v41_fp8_activation" || shape(x).len() != 2 || shape(x)[0] < 2 {
                continue;
            }
            let xs = shape(x);
            assert_eq!(verify_rows(call), xs[0] as usize);
            assert_eq!(ints3(&call["grid"]), [(xs[0] * xs[1]) as u32, 1, 1]);
            assert_eq!(ints3(&call["threadgroup"]), [256, 1, 1]);
            assert_eq!(
                template(&call["template"]),
                [("T", TArg::Dtype(Dtype::BF16))]
            );
            assert_eq!(tensors(&call["outputs"]), [(xs, Dtype::BF16)]);
            acts += 1;
        }
        assert!(acts > 0);
    }

    #[test]
    fn tile_configs() {
        // tilegemv.CONFIG and its grids at the reduced TP=2 shapes (the census values above, by hand)
        assert_eq!(TILE_CFG_PAIR.block(), 8);
        assert_eq!(TILE_CFG_PAIR.threads(), 256);
        assert_eq!(TILE_CFG_WO_B.block(), 16);
        assert_eq!(TILE_CFG_WO_B.threads(), 128);
        assert_eq!(TILE_CFG_WQB_ROPE.block(), 64);
        assert_eq!(TILE_CFG_WQB_ROPE.threads(), 128);
        assert_eq!(TILE_CFG_WOA.block(), 64);
        assert_eq!(TILE_CFG_WOA.threads(), 512);
        assert!(!tiles(TILE_ROWS - 1) && tiles(TILE_ROWS));
    }

    // ---- GPU ----

    const MXFP8: QuantSpec = QuantSpec {
        bits: 8,
        mode: QuantMode::Mxfp8,
        group_size: 32,
    };

    /// A random MXFP8 matrix [n, k]: E4M3 codes with |value| in [1/8, 1.875] and random signs, e8m0 scales in
    /// 2^-3 .. 2^1.
    pub fn rand_mx(rng: &mut Rng, n: usize, k: usize) -> Proj {
        let code = |b: u32| (b & 0x80) | ((4 + ((b >> 3) & 3)) << 3) | (b & 7);
        let words: Vec<u32> = (0..n * k / 4)
            .map(|_| {
                let s = rng.step() as u32;
                (0..4).fold(0, |w, i| w | (code((s >> (8 * i)) & 0xff) << (8 * i)))
            })
            .collect();
        let scales: Vec<u8> = (0..n * k / 32).map(|_| 124 + rng.below(5) as u8).collect();
        Proj {
            weight: Array::from_slice(&words, &[n as i32, (k / 4) as i32]),
            scales: Array::from_slice(&scales, &[n as i32, (k / 32) as i32]),
            spec: MXFP8,
        }
    }

    /// `rows` act-quantized rows of `k` (the f32 inputs of the projections).
    fn act_rows(rng: &mut Rng, rows: usize, k: usize) -> Vec<Vec<f32>> {
        (0..rows)
            .map(|_| act_quant(&rng.uniforms(k, 2.0)))
            .collect()
    }

    /// The first `r` rows as f32 [r, len].
    fn block(rows: &[Vec<f32>], r: usize) -> Array {
        Array::from_slice(&rows[..r].concat(), &[r as i32, rows[0].len() as i32])
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn equal_share(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let eq = a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() == y.to_bits())
            .count();
        eq as f64 / a.len() as f64
    }

    fn nondegenerate(v: &[f32]) {
        assert!(
            v.iter().filter(|x| **x != 0.0).count() > v.len() / 2,
            "degenerate output"
        );
        assert!(v.iter().all(|x| x.is_finite()), "non-finite output");
    }

    /// The single-token GEMV the rows kernel generalizes (`DF.gemv_fp8`; decode's wo_b producer edits it).
    const STOCK_GEMV: KernelDef = KernelDef {
        name: "v41_decode_gemv_fp8_m8g32_m8g32",
        inputs: &["x", "wa", "sa", "ba", "wb", "sb", "bb"],
        outputs: &["ya", "yb"],
        source: kernel_file!("omlx/v41_decode_gemv_fp8_m8g32_m8g32.metal"),
        header: Some(kernel_file!("omlx/headers/decode_ab_fp8.h")),
    };

    /// `DF.gemv_fp8(x, a, b)` of one row x f32 [K]: (ya [na], yb [nb] or empty).
    fn stock_gemv(k: &MetalKernel, x: &[f32], a: &Proj, b: Option<&Proj>) -> (Vec<f32>, Vec<f32>) {
        let na = a.weight.shape()[0];
        let nb = b.map_or(0, |b| b.weight.shape()[0]);
        let f8 = Array::from_slice(&[0.0f32; DUMMY_LEN], &[DUMMY_LEN as i32]);
        let u32d = Array::from_slice(&[0u32; DUMMY_LEN], &[DUMMY_LEN as i32]);
        let u8d = Array::from_slice(&[0u8; DUMMY_LEN], &[DUMMY_LEN as i32]);
        let (wb, sb) = b.map_or((&u32d, &u8d), |b| (&b.weight, &b.scales));
        let xa = Array::from_slice(x, &[x.len() as i32]);
        let out = k
            .call(&KernelCall {
                inputs: &[&xa, &a.weight, &a.scales, &f8, wb, sb, &f8],
                template: &[
                    ("NA", TArg::Int(na)),
                    ("NB", TArg::Int(nb)),
                    ("K", TArg::Int(x.len() as i32)),
                ],
                grid: [((na + nb + 7) / 8 * 64) as u32, 1, 1],
                threadgroup: [64, 1, 1],
                out_shapes: &[&[na], &[nb.max(1)]],
                out_dtypes: &[Dtype::BF16, Dtype::BF16],
                init_value: None,
            })
            .unwrap();
        let yb = if nb > 0 { floats(&out[1]) } else { vec![] };
        (floats(&out[0]), yb)
    }

    /// Random weights and R-row inputs of every projection at the reduced TP=2 shapes.
    struct Block {
        wq_a: Proj,
        wkv: Proj,
        wq_b: Proj,
        wo_a: Proj,
        wo_b: Proj,
        xq: Vec<Vec<f32>>,
        qrq: Vec<Vec<f32>>,
        cos: Vec<Vec<f32>>,
        sin: Vec<Vec<f32>>,
        oq: Vec<Vec<f32>>,
        yq: Vec<Vec<f32>>,
    }

    impl Block {
        fn random(seed: u64, rows: usize) -> Self {
            let d = REDUCED_TP2;
            let mut rng = Rng(seed);
            let nq = d.heads * d.head_dim;
            let angles = |rng: &mut Rng| -> Vec<Vec<f32>> {
                (0..rows)
                    .map(|_| rng.uniforms(d.rope_dim / 2, 3.0))
                    .collect()
            };
            let t = angles(&mut rng);
            Self {
                wq_a: rand_mx(&mut rng, d.q_lora, d.dim),
                wkv: rand_mx(&mut rng, d.head_dim, d.dim),
                wq_b: rand_mx(&mut rng, nq, d.q_lora),
                wo_a: rand_mx(&mut rng, d.o_groups * d.o_lora, d.woa_k()),
                wo_b: rand_mx(&mut rng, d.dim, d.wo_b_k()),
                xq: act_rows(&mut rng, rows, d.dim),
                qrq: act_rows(&mut rng, rows, d.q_lora),
                cos: t
                    .iter()
                    .map(|r| r.iter().map(|x| x.cos()).collect())
                    .collect(),
                sin: t
                    .iter()
                    .map(|r| r.iter().map(|x| x.sin()).collect())
                    .collect(),
                oq: act_rows(&mut rng, rows, nq),
                yq: act_rows(&mut rng, rows, d.wo_b_k()),
            }
        }
    }

    /// Below TILE_ROWS each row of the rows kernels equals the single-token kernel's bit for bit (oMLX's claim for
    /// mma=False): the pair and wo_b against the stock `gemv_fp8`, wq_b + RoPE and wo_a against decode's kernels.
    #[test]
    fn rows_kernels_match_single_token_kernels() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let rmax = TILE_ROWS - 1;
        let b = Block::random(0x5eed_d301, rmax);
        let pk = ProjKernels::new(d).unwrap();
        let ak = AttnKernels::new(d, REDUCED_NORM_EPS).unwrap();
        let stock = STOCK_GEMV.build().unwrap();
        let one = |v: &[f32]| Array::from_slice(v, &[v.len() as i32]);
        // the single-token results of each row
        let mut single = Vec::new();
        for j in 0..rmax {
            let (qa, kv) = stock_gemv(&stock, &b.xq[j], &b.wq_a, Some(&b.wkv));
            let q = ak
                .wqb_rope(
                    &one(&b.qrq[j]),
                    &b.wq_b.weight,
                    &b.wq_b.scales,
                    &one(&b.cos[j]),
                    &one(&b.sin[j]),
                )
                .unwrap();
            let yq = ak
                .woa(&one(&b.oq[j]), &b.wo_a.weight, &b.wo_a.scales)
                .unwrap();
            let (ob, _) = stock_gemv(&stock, &b.yq[j], &b.wo_b, None);
            single.push([qa, kv, floats(&q), floats(&yq), ob]);
        }
        for s in single[0].iter() {
            nondegenerate(s);
        }
        for r in 1..=rmax {
            let (qa, kv) = pk.pair(&block(&b.xq, r), &b.wq_a, &b.wkv, false).unwrap();
            let q = pk
                .wqb_rope(
                    &block(&b.qrq, r),
                    &b.wq_b,
                    &block(&b.cos, r),
                    &block(&b.sin, r),
                    false,
                )
                .unwrap();
            let yq = pk.woa(&block(&b.oq, r), &b.wo_a, false).unwrap();
            let ob = pk.wo_b(&block(&b.yq, r), &b.wo_b, false).unwrap();
            let ri = r as i32;
            assert_eq!(qa.shape(), [ri, d.q_lora as i32]);
            assert_eq!(kv.shape(), [ri, d.head_dim as i32]);
            assert_eq!(q.shape(), [ri, (d.heads * d.head_dim) as i32]);
            assert_eq!(yq.shape(), [ri, (d.o_groups * d.o_lora) as i32]);
            assert_eq!(ob.shape(), [ri, d.dim as i32]);
            for (i, (what, y)) in [("qa", qa), ("kv", kv), ("q", q), ("yq", yq), ("wo_b", ob)]
                .into_iter()
                .enumerate()
            {
                let got = floats(&y);
                let n = got.len() / r;
                for (j, row) in got.chunks(n).enumerate() {
                    assert!(
                        bits(row) == bits(&single[j][i]),
                        "R{r} {what} row {j} differs from the single-token kernel"
                    );
                }
            }
        }
    }

    /// From TILE_ROWS the wide tiles sum the same exact products in another fp32 order: close to the rows
    /// kernels (which are the single-token arithmetic), mostly the same bits, and deterministic. Wrong template
    /// values or wiring give O(1) errors.
    #[test]
    fn tiles_match_rows_kernels() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let b = Block::random(0x5eed_d302, CALL_ROWS);
        let pk = ProjKernels::new(d).unwrap();
        let (pair, wo_b) = (PairDims::pair(&d), PairDims::wo_b(&d));
        for r in [SAMPLED_TILE_ROWS, 4, TILE_ROWS, 6, CALL_ROWS] {
            let tile = || -> Vec<Vec<f32>> {
                let (qa, kv) = pk.pair(&block(&b.xq, r), &b.wq_a, &b.wkv, true).unwrap();
                let q = pk
                    .wqb_rope(
                        &block(&b.qrq, r),
                        &b.wq_b,
                        &block(&b.cos, r),
                        &block(&b.sin, r),
                        true,
                    )
                    .unwrap();
                let yq = pk.woa(&block(&b.oq, r), &b.wo_a, true).unwrap();
                let ob = pk.wo_b(&block(&b.yq, r), &b.wo_b, true).unwrap();
                [qa, kv, q, yq, ob].iter().map(floats).collect()
            };
            let got = tile();
            assert!(got == tile(), "R{r}: the tiles are not deterministic");
            let (qa, kv) = pk
                .pair_with(
                    (&GEMV_NB, gemv_nb_spec(&pair, r)),
                    &block(&b.xq, r),
                    &b.wq_a,
                    &b.wkv,
                )
                .unwrap();
            let q = pk
                .wqb_rope_with(
                    (&WQB_ROPE_NB, wqb_rope_nb_spec(&d, r)),
                    &block(&b.qrq, r),
                    &b.wq_b,
                    &block(&b.cos, r),
                    &block(&b.sin, r),
                )
                .unwrap();
            let yq = pk
                .woa_with((&WOA_NB, woa_nb_spec(&d, r)), &block(&b.oq, r), &b.wo_a)
                .unwrap();
            let ob = pk
                .wo_b_with(
                    (&GEMV_NB, gemv_nb_spec(&wo_b, r)),
                    &block(&b.yq, r),
                    &b.wo_b,
                )
                .unwrap();
            let want: Vec<Vec<f32>> = [qa, kv, q, yq, ob].iter().map(floats).collect();
            // An fp32 order change flips a bf16 rounding now and then (2^-8 relative; wo_a's act_quant output then
            // an fp8 step): on these inputs < 0.05% of the outputs, rel L2 <= 3.1e-5 (measured across R = 3, 4, 5, 6, 8;
            // worst measured 3.1e-5, wo_b at R = 3).
            for (what, g, w) in [
                ("qa", &got[0], &want[0]),
                ("kv", &got[1], &want[1]),
                ("q", &got[2], &want[2]),
                ("yq", &got[3], &want[3]),
                ("wo_b", &got[4], &want[4]),
            ] {
                nondegenerate(w);
                let (e, eq) = (rel_l2(g, w), equal_share(g, w));
                eprintln!("R{r} {what}: rel L2 {e:.3e}, equal {eq:.5}");
                assert!(
                    e < 2e-4 && eq > 0.995,
                    "R{r} {what}: rel L2 {e}, equal share {eq}"
                );
            }
        }
    }

    /// NB-independence of the wide tiles: each row's bits at R = 3 and 4 equal the same row at R = 5, 6 and 8
    /// (`decode_wide_mma.h`: vectors >= NB read as 0 and a vector's result does not depend on NB).
    #[test]
    fn tiles_rows_independent_of_nb() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let b = Block::random(0x5eed_d306, CALL_ROWS);
        let pk = ProjKernels::new(d).unwrap();
        let run = |r: usize| -> Vec<Vec<f32>> {
            let (qa, kv) = pk.pair(&block(&b.xq, r), &b.wq_a, &b.wkv, true).unwrap();
            let q = pk
                .wqb_rope(
                    &block(&b.qrq, r),
                    &b.wq_b,
                    &block(&b.cos, r),
                    &block(&b.sin, r),
                    true,
                )
                .unwrap();
            let yq = pk.woa(&block(&b.oq, r), &b.wo_a, true).unwrap();
            let ob = pk.wo_b(&block(&b.yq, r), &b.wo_b, true).unwrap();
            [qa, kv, q, yq, ob].iter().map(floats).collect()
        };
        let names = ["qa", "kv", "q", "yq", "wo_b"];
        let refs: Vec<(usize, Vec<Vec<f32>>)> = [TILE_ROWS, 6, CALL_ROWS]
            .into_iter()
            .map(|r| (r, run(r)))
            .collect();
        for r in [SAMPLED_TILE_ROWS, 4] {
            let got = run(r);
            for (ref_r, want) in &refs {
                for (i, name) in names.iter().enumerate() {
                    let row_len = got[i].len() / r;
                    assert_eq!(want[i].len(), ref_r * row_len);
                    assert!(
                        bits(&got[i]) == bits(&want[i][..r * row_len]),
                        "R{r} {name} differs from the first {r} rows of R{ref_r}"
                    );
                }
            }
        }
    }

    /// Blocks of more than CALL_ROWS rows, at R = 9, 12, 16, 17, 24, 31 and 32:
    /// - the chunked projections (the pair and wo_a on the tiles, all five on the rows kernels): every row has the bits
    ///   of the same input row in the 8-row calls (rows 8 b .. 8 b + 7) and in the 3-row calls (rows 3 b .. 3 b + 2);
    /// - the matmul path (wq_b + RoPE and wo_b on the tiles' side from MATMUL_ROWS = 17): every row has the bits of the
    ///   same input row in the 32-row block, also from the other end of the block (row independence within the band),
    ///   and the block is close to the tile chunks (the tiles' tolerance against the rows kernels).
    ///
    /// Every case is deterministic.
    #[test]
    fn rows_independent_of_r_to_max_rows() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let b = Block::random(0x5eed_d307, MAX_TILE_ROWS);
        let pk = ProjKernels::new(d).unwrap();
        let names = ["qa", "kv", "q", "yq", "wo_b"];
        // the outputs of rows r0 .. r0 + r as one block
        let run = |r0: usize, r: usize, tiles: bool| -> Vec<Vec<f32>> {
            let rows = |v: &[Vec<f32>]| block(&v[r0..], r);
            let (qa, kv) = pk.pair(&rows(&b.xq), &b.wq_a, &b.wkv, tiles).unwrap();
            let q = pk
                .wqb_rope(&rows(&b.qrq), &b.wq_b, &rows(&b.cos), &rows(&b.sin), tiles)
                .unwrap();
            let yq = pk.woa(&rows(&b.oq), &b.wo_a, tiles).unwrap();
            let ob = pk.wo_b(&rows(&b.yq), &b.wo_b, tiles).unwrap();
            let ri = r as i32;
            assert_eq!(qa.shape(), [ri, d.q_lora as i32]);
            assert_eq!(kv.shape(), [ri, d.head_dim as i32]);
            assert_eq!(q.shape(), [ri, (d.heads * d.head_dim) as i32]);
            assert_eq!(yq.shape(), [ri, (d.o_groups * d.o_lora) as i32]);
            assert_eq!(ob.shape(), [ri, d.dim as i32]);
            [qa, kv, q, yq, ob].iter().map(floats).collect()
        };
        for tiles in [true, false] {
            // per output, every row from calls of `w` rows (the rows of complete calls only)
            let by_calls = |w: usize| -> Vec<Vec<Vec<f32>>> {
                let mut rows = vec![Vec::new(); names.len()];
                for r0 in (0..MAX_TILE_ROWS / w * w).step_by(w) {
                    for (i, y) in run(r0, w, tiles).into_iter().enumerate() {
                        let n = y.len() / w;
                        rows[i].extend(y.chunks(n).map(<[f32]>::to_vec));
                    }
                }
                rows
            };
            let refs = [(CALL_ROWS, by_calls(CALL_ROWS)), (3, by_calls(3))];
            for s in &refs[0].1 {
                nondegenerate(&s.concat());
            }
            let full = run(0, MAX_TILE_ROWS, tiles);
            assert!(
                full == run(0, MAX_TILE_ROWS, tiles),
                "tiles {tiles}: not deterministic"
            );
            // q and wo_b take the matmul path from MATMUL_ROWS on the tiles' side
            let matmul = |i: usize, r: usize| tiles && r >= MATMUL_ROWS && (i == 2 || i == 4);
            for r in [9, 12, 16, 17, 24, 31, MAX_TILE_ROWS] {
                let head = run(0, r, tiles);
                let tail = run(MAX_TILE_ROWS - r, r, tiles);
                for (i, name) in names.iter().enumerate() {
                    let n = head[i].len() / r;
                    for (j, row) in head[i].chunks(n).enumerate() {
                        if matmul(i, r) {
                            assert!(
                                bits(row) == bits(&full[i][j * n..(j + 1) * n]),
                                "R{r} {name} row {j} differs from the 32-row block"
                            );
                            continue;
                        }
                        for (w, want) in &refs {
                            if let Some(want) = want[i].get(j) {
                                assert!(
                                    bits(row) == bits(want),
                                    "tiles {tiles} R{r} {name} row {j} differs from its {w}-row call"
                                );
                            }
                        }
                    }
                    if matmul(i, r) {
                        let off = (MAX_TILE_ROWS - r) * n;
                        assert!(
                            bits(&tail[i]) == bits(&full[i][off..]),
                            "R{r} {name}: the last {r} rows differ from the 32-row block's"
                        );
                    }
                }
            }
            for i in (0..names.len()).filter(|&i| matmul(i, MAX_TILE_ROWS)) {
                // as in tiles_match_rows_kernels: an fp32 order change flips a bf16 rounding now and then
                let want = refs[0].1[i].concat();
                let (e, eq) = (rel_l2(&full[i], &want), equal_share(&full[i], &want));
                eprintln!(
                    "R32 {} matmul vs tile chunks: rel L2 {e:.3e}, equal {eq:.5}",
                    names[i]
                );
                assert!(
                    e < 2e-4 && eq > 0.995,
                    "{}: rel L2 {e}, equal share {eq}",
                    names[i]
                );
            }
        }
    }

    /// `leo_rope_rows` is `v41_rope_activation` (the same expression on the same bf16 values) at every row count.
    #[test]
    fn rope_rows_match_the_census_rope() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let pk = ProjKernels::new(d).unwrap();
        let rope = crate::kernels::index::Rope::new().unwrap();
        let (n, half) = (d.heads * d.head_dim, d.rope_dim / 2);
        let mut rng = Rng(0x5eed_d30a);
        let y = bf16_array(
            &rng.uniforms(MAX_TILE_ROWS * n, 3.0),
            &[int(MAX_TILE_ROWS), int(n)],
        );
        let t = rng.uniforms(MAX_TILE_ROWS * half, 3.2);
        let table = |f: fn(f32) -> f32| {
            let v: Vec<f32> = t.iter().map(|&a| f(a)).collect();
            Array::from_slice(&v, &[int(MAX_TILE_ROWS), int(half)])
        };
        let (cos, sin) = (table(f32::cos), table(f32::sin));
        let heads = [1, int(MAX_TILE_ROWS), int(d.heads), int(d.head_dim)];
        let want = rope
            .call(&ops::reshape(&y, &heads).unwrap(), &cos, &sin)
            .unwrap();
        let want = floats(&want);
        for r in 1..=MAX_TILE_ROWS {
            let rows = |a: &Array| {
                let w = a.shape()[1];
                ops::slice(a, &[0, 0], &[int(r), w], &[1, 1]).unwrap()
            };
            let got = pk.rope_rows(&rows(&y), &rows(&cos), &rows(&sin)).unwrap();
            assert!(bits(&floats(&got)) == bits(&want[..r * n]), "{r} rows");
        }
    }

    #[test]
    fn row_chunks_balanced() {
        for r in 1..=MAX_TILE_ROWS {
            let c = row_chunks(r);
            assert_eq!(c.len(), r.div_ceil(CALL_ROWS), "R{r}");
            assert_eq!(c.iter().map(|&(_, n)| n).sum::<usize>(), r, "R{r}");
            let mut next = 0;
            for &(r0, n) in &c {
                assert_eq!(r0, next, "R{r}: {c:?}");
                assert!(n <= CALL_ROWS && (r <= CALL_ROWS || n >= 4), "R{r}: {c:?}");
                next += n;
            }
        }
        assert_eq!(row_chunks(9), [(0, 5), (5, 4)]);
        assert_eq!(row_chunks(17), [(0, 6), (6, 6), (12, 5)]);
        assert_eq!(row_chunks(32), [(0, 8), (8, 8), (16, 8), (24, 8)]);
    }

    /// Each row of `each_row` equals its own single-row projection (fp8 activation, MXFP8 quantized_matmul) bit
    /// for bit, R = 1 ... 32 (in calls of at most 8 rows from 9 rows), at the indexer's wq_b shape and an
    /// Engram-like K.
    #[test]
    fn each_row_matches_single_rows() {
        let _g = gpu_lock();
        let pk = ProjKernels::new(REDUCED_TP2).unwrap();
        let act = Fp8Act::new().unwrap();
        let mut rng = Rng(0x5eed_d303);
        for (n, k) in [(4096, 1280), (1024, 6144)] {
            let w = rand_mx(&mut rng, n, k);
            let x: Vec<f32> = rng.uniforms(MAX_TILE_ROWS * k, 3.0);
            let m = Mx {
                weight: w.weight.clone(),
                scales: w.scales.clone(),
            };
            let single: Vec<Vec<f32>> = x
                .chunks(k)
                .map(|row| {
                    let xq = act.call(&bf16_array(row, &[1, k as i32])).unwrap();
                    floats(&ops::quantized_matmul(&xq, &mxfp8(&m), true).unwrap())
                })
                .collect();
            nondegenerate(&single[0]);
            for r in 1..=MAX_TILE_ROWS {
                let y = pk
                    .each_row(&bf16_array(&x[..r * k], &[r as i32, k as i32]), &w)
                    .unwrap();
                assert_eq!(y.shape(), [r as i32, n as i32]);
                assert_eq!(y.dtype(), Dtype::BF16);
                for (j, row) in floats(&y).chunks(n).enumerate() {
                    assert!(bits(row) == bits(&single[j]), "[{n}, {k}] R{r} row {j}");
                }
            }
            let rmax = MAX_TILE_ROWS + 1;
            let x_over = bf16_array(&vec![0.0; rmax * k], &[rmax as i32, k as i32]);
            assert!(pk.each_row(&x_over, &w).is_err());
            let xf = Array::from_slice(&x[..2 * k], &[2, k as i32]);
            assert!(pk.each_row(&xf, &w).is_err());
        }
    }

    /// Leo runs wo_b below TILE_ROWS on the stock rows kernel with the sums unfused (the fused verify sums are not ported); its output
    /// equals the ya of the fused producer the census recorded (the baked `_{2,3,4}` sources), bit for bit.
    #[test]
    fn wo_b_rows_kernel_matches_fused_producer() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let m = census::dspark();
        let b = Block::random(0x5eed_d304, TILE_ROWS - 1);
        let pk = ProjKernels::new(d).unwrap();
        let comm = Identity::new(0, 2);
        for r in 2..TILE_ROWS {
            let (name, k) = m["kernels"]
                .as_object()
                .unwrap()
                .iter()
                .find(|(n, k)| {
                    n.starts_with(FUSED_WO_B)
                        && k["generated_with"]["template"][3] == serde_json::json!(["NB", r])
                })
                .unwrap_or_else(|| panic!("no fused wo_b producer for R{r}"));
            let source =
                std::fs::read_to_string(kernels_dir().join(k["source"].as_str().unwrap())).unwrap();
            let fused = MetalKernel::new(
                name,
                GEMV_NB.inputs,
                GEMV_NB.outputs,
                &source,
                "",
                true,
                false,
            )
            .unwrap();
            let call = all_calls(m).find(|c| c["kernel"] == name.as_str()).unwrap();
            let yq = block(&b.yq, r);
            let spec = gemv_nb_spec(&PairDims::wo_b(&d), r);
            let f8 = Array::from_slice(&[0.0f32; DUMMY_LEN], &[DUMMY_LEN as i32]);
            let u32d = Array::from_slice(&[0u32; DUMMY_LEN], &[DUMMY_LEN as i32]);
            let u8d = Array::from_slice(&[0u8; DUMMY_LEN], &[DUMMY_LEN as i32]);
            let outs = tensors(&call["outputs"]);
            let out_shapes: Vec<&[i32]> = outs.iter().map(|(s, _)| s.as_slice()).collect();
            let out_dtypes: Vec<Dtype> = outs.iter().map(|&(_, dt)| dt).collect();
            let w = comm.window();
            let ya = window_kernel(
                &fused,
                &KernelCall {
                    inputs: &[&yq, &b.wo_b.weight, &b.wo_b.scales, &f8, &u32d, &u8d, &f8],
                    template: &[],
                    grid: spec.grid,
                    threadgroup: spec.threadgroup,
                    out_shapes: &out_shapes,
                    out_dtypes: &out_dtypes,
                    init_value: None,
                },
                &w,
                WindowRole::Producer {
                    count_per_tg: call["count_per_tg"].as_u64().unwrap() as u32,
                    messages: call["messages"].as_u64().unwrap() as u32,
                },
            )
            .unwrap()
            .remove(0);
            let want = floats(&ya);
            nondegenerate(&want);
            let got = floats(&pk.wo_b(&yq, &b.wo_b, false).unwrap());
            assert!(
                bits(&got) == bits(&want),
                "R{r}: wo_b differs from the fused producer's ya"
            );
        }
    }

    #[test]
    fn rejects_bad_inputs() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        // shapes the wide tiles do not take (the reference's fits() would fall back to stock's tiles)
        assert!(ProjKernels::new(AttnDims { o_lora: 992, ..d }).is_err());
        assert!(ProjKernels::new(AttnDims { head_dim: 480, ..d }).is_err());
        assert!(ProjKernels::new(AttnDims { dim: 5056, ..d }).is_err());
        let pk = ProjKernels::new(d).unwrap();
        let mut rng = Rng(0x5eed_d305);
        let wo_a = rand_mx(&mut rng, d.o_groups * d.o_lora, d.woa_k());
        let nq = d.heads * d.head_dim;
        let oq = |r: usize| Array::from_slice(&vec![0.0f32; r * nq], &[r as i32, nq as i32]);
        // no rows, more rows than the tiles take, a flat input, bf16 instead of f32
        for x in [
            oq(0),
            oq(MAX_TILE_ROWS + 1),
            Array::from_slice(&vec![0.0f32; nq], &[nq as i32]),
        ] {
            assert!(pk.woa(&x, &wo_a, false).is_err(), "{:?}", x.shape());
            assert!(pk.woa(&x, &wo_a, true).is_err(), "{:?}", x.shape());
        }
        for (r, use_tiles) in [(2, false), (SAMPLED_TILE_ROWS, true), (TILE_ROWS, true)] {
            let e = pk
                .woa(
                    &bf16_array(&vec![0.0; r * nq], &[r as i32, nq as i32]),
                    &wo_a,
                    use_tiles,
                )
                .unwrap_err();
            assert!(e.to_string().contains("input x"), "{e}");
        }
        // a weight that is not MXFP8 group 32
        let mxfp4 = Proj {
            spec: QuantSpec {
                bits: 4,
                mode: QuantMode::Mxfp4,
                group_size: 32,
            },
            ..wo_a.clone()
        };
        let e = pk.woa(&oq(2), &mxfp4, false).unwrap_err();
        assert!(e.to_string().contains("MXFP8"), "{e}");
        // a weight of the wrong shape
        let wo_b = rand_mx(&mut rng, d.dim, d.wo_b_k());
        assert!(pk.woa(&oq(TILE_ROWS), &wo_b, true).is_err());
        assert!(pk.woa(&oq(SAMPLED_TILE_ROWS), &wo_b, true).is_err());
        assert!(pk.woa(&oq(2), &wo_b, false).is_err());
        // the matmul path (MATMUL_ROWS rows): bf16 inputs, a weight of the wrong shape, cos / sin of the wrong rows
        let r = MATMUL_ROWS;
        let f32_rows = |k: usize| Array::from_slice(&vec![0.0f32; r * k], &[r as i32, k as i32]);
        let bf16_rows = |k: usize| bf16_array(&vec![0.0; r * k], &[r as i32, k as i32]);
        let wq_b = rand_mx(&mut rng, nq, d.q_lora);
        let half = d.rope_dim / 2;
        let angles = |rows: usize| {
            Array::from_slice(&vec![0.0f32; rows * half], &[rows as i32, half as i32])
        };
        assert!(pk.wo_b(&f32_rows(d.wo_b_k()), &wo_b, true).is_ok());
        assert!(pk.wo_b(&bf16_rows(d.wo_b_k()), &wo_b, true).is_err());
        assert!(pk.wo_b(&f32_rows(d.wo_b_k()), &wo_a, true).is_err());
        let q = |x: &Array, w: &Proj, rows: usize| {
            pk.wqb_rope(x, w, &angles(rows), &angles(rows), true)
        };
        assert!(q(&f32_rows(d.q_lora), &wq_b, r).is_ok());
        assert!(q(&bf16_rows(d.q_lora), &wq_b, r).is_err());
        assert!(q(&f32_rows(d.q_lora), &wo_b, r).is_err());
        assert!(q(&f32_rows(d.q_lora), &wq_b, r + 1).is_err());
    }
}
