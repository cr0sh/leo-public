//! The four dense projections of a ragged verify on the tensor unit (`kernels/leo/native_proj/`, Leo's own, outside the
//! census), for calls of two or more streams with [`NATIVE_ROWS`] rows: one product dispatch per operator, which reads
//! the MXFP8 weights and activations where they lie in memory.
//!
//! - The kernels before the products write their activations as the products read them ([`Operand`]): the end of the
//!   attention mix for `wq_a` + `wkv`, `attn_mid` for `wq_b` + RoPE, the P·V merge for `wo_a`, and `wo_a` for `wo_b`. A
//!   layer has seven dispatches of these kernels.
//! - Engram's projection ([`engram`]) takes the same calls: two more dispatches in each Engram layer, its operand from
//!   the decoded rows and the product.
//! - So do the index queries ([`query`]): one more dispatch in each index-source layer, on the operand of `wq_b`.
//! - So does the MoE's shared expert ([`shared`]): three more in every layer, a pack and two products.
//! - [`NativeProj::pack`] gives the same bytes from act_quant's fp32 values: for the shared expert those of the MoE's gate. It
//!   also takes the attention output that no merge wrote whole: that of a call with a stream still filling its window,
//!   which attends token by token, and, only in probes, that of the bq kernels: pinned in a verify, or in a plain decode
//!   step put on the tensor unit.
//! - An operand always has [`OPERAND_ROWS`] rows, those past the call's N zero, and the kernels read N at run time: one
//!   pipeline and one tile set ([`PAIR`], [`WQB`], [`WOA`], [`WOB`]) per operator for every N, the shared expert's two.
//! - The formula, the precision and the roundings are the wide tiles' ([`super::proj`]); only the order of the fp32 sums
//!   differs. Within one step of K the tensor unit's own order is not documented. That a row's bits depend on neither
//!   its place in the tile, nor its neighbours, nor N is therefore a tested property of one implementation, not a proof:
//!   [`qualify`] pins the implementation and tests it again at every start, and until every rank passes
//!   ([`crate::Model::qualify_tensor_unit`]) the calls take [`super::proj`]'s kernels.

pub(crate) mod engram;
pub(crate) mod qualify;
mod query;
pub(crate) mod shared;
#[cfg(test)]
pub(crate) mod tests;

use std::ops::RangeInclusive;

use anyhow::{Context, Result, bail, ensure};
use leo_mlx::{Array, Dtype, MetalKernel, tap};

use super::attn::{
    MixKernels, MixWeights, VerifyAttnKernels, attn_mid_spec, mix_final_spec, o_merge_spec, outs,
};
use super::proj::{check_mxfp8, int, mx_inputs, threads, v};
use crate::kernels::attn::AttnDims;
use crate::kernels::def::{KernelDef, Spec, int_template, kernel_file};
use crate::kernels::hc::HcDims;
use crate::load::Proj;

/// The rows of the ragged verifies that take these kernels.
pub(crate) const NATIVE_ROWS: RangeInclusive<usize> = 9..=32;
/// Rows of an activation operand (`leo_native::ROWS`).
const OPERAND_ROWS: usize = 32;
/// Outputs of a tile (`leo_native::NT`).
const TILE_OUTPUTS: usize = 32;

/// One threadgroup's tile: `m` rows by [`TILE_OUTPUTS`] outputs, `ks` simdgroups that split K, `kt` columns per step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tile {
    m: usize,
    kt: usize,
    ks: usize,
}

const fn tile(m: usize, kt: usize, ks: usize) -> Tile {
    Tile { m, kt, ks }
}

/// `wq_a` + `wkv`.
const PAIR: Tile = tile(16, 64, 8);
/// `wq_b` + RoPE.
const WQB: Tile = tile(32, 32, 4);
/// `wo_a` + act_quant.
const WOA: Tile = tile(16, 32, 4);
/// `wo_b`.
const WOB: Tile = tile(32, 32, 4);

/// The act_quant helpers, then the product loop.
const HEADER: (&str, &str) = (
    "leo/native_proj/native_proj.h",
    concat!(
        include_str!("../../../../../kernels/fused/headers/decode_wide_mma.h"),
        include_str!("../../../../../kernels/leo/native_proj/native_proj.h")
    ),
);

/// [`HEADER`], then the store of the kernels that write an operand.
const OPERAND_HEADER: (&str, &str) = (
    "leo/native_proj/operand.h",
    concat!(
        include_str!("../../../../../kernels/fused/headers/decode_wide_mma.h"),
        include_str!("../../../../../kernels/leo/native_proj/native_proj.h"),
        include_str!("../../../../../kernels/leo/native_proj/operand.h")
    ),
);

const MIX: KernelDef = KernelDef {
    name: "leo_native_mix",
    inputs: &[
        "partial_all",
        "y_all",
        "norm_w",
        "scale",
        "base",
        "eps",
        "hc_eps",
        "rows",
    ],
    outputs: &["mix_out", "xn_all", "xq", "xqs"],
    source: kernel_file!("leo/native_proj/mix.metal"),
    header: Some(OPERAND_HEADER),
};

const MID: KernelDef = KernelDef {
    name: "leo_native_mid",
    inputs: &[
        "qa_all", "kv_all", "qnw", "kvnw", "cosv_all", "sinv_all", "eps", "rows",
    ],
    outputs: &["qr_all", "packed_all", "y", "ys"],
    source: kernel_file!("leo/native_proj/mid.metal"),
    header: Some(OPERAND_HEADER),
};

const MERGE: KernelDef = KernelDef {
    name: "leo_native_merge",
    inputs: &[
        "PV_all", "DEN_all", "BMAX_all", "sink", "meta_all", "cosv_all", "sinv_all", "rows",
    ],
    outputs: &["y", "ys"],
    source: kernel_file!("leo/native_proj/merge.metal"),
    header: Some(OPERAND_HEADER),
};

const PACK: KernelDef = KernelDef {
    name: "leo_native_pack",
    inputs: &["x", "rows"],
    outputs: &["y", "ys"],
    source: kernel_file!("leo/native_proj/pack.metal"),
    header: Some(HEADER),
};

const SUMS: KernelDef = KernelDef {
    name: "leo_native_sums",
    inputs: &["x", "xs", "wa", "sa", "wb", "sb", "rows"],
    outputs: &["ya", "yb"],
    source: kernel_file!("leo/native_proj/sums.metal"),
    header: Some(HEADER),
};

const WQB_ROPE: KernelDef = KernelDef {
    name: "leo_native_wqb_rope",
    inputs: &["x", "xs", "w", "s", "cosv", "sinv", "rows"],
    outputs: &["y"],
    source: kernel_file!("leo/native_proj/wqb_rope.metal"),
    header: Some(HEADER),
};

const WOA_QUANT: KernelDef = KernelDef {
    name: "leo_native_woa",
    inputs: &["x", "xs", "w", "s", "rows"],
    outputs: &["y", "ys"],
    source: kernel_file!("leo/native_proj/woa.metal"),
    header: Some(HEADER),
};

/// The matrices of one product: `outputs` rows of `k` values, output group g of `groups` on activation columns g k ..
#[derive(Clone, Copy, Debug)]
struct Shape {
    outputs: usize,
    k: usize,
    groups: usize,
}

impl Tile {
    fn fits(&self, s: &Shape) -> bool {
        OPERAND_ROWS.is_multiple_of(self.m)
            && s.k.is_multiple_of(self.kt * self.ks)
            && s.outputs.is_multiple_of(TILE_OUTPUTS * s.groups)
    }

    fn template(&self) -> [(&'static str, i32); 3] {
        [
            ("M", int(self.m)),
            ("KT", int(self.kt)),
            ("KS", int(self.ks)),
        ]
    }

    /// N and K of the matrix `w` ([N, K]); Err where whole tiles do not cover it.
    fn covers(&self, what: &str, w: &Proj) -> Result<(usize, usize)> {
        check_mxfp8(what, w)?;
        self.covers_codes(what, &w.weight)
    }

    /// [`Tile::covers`] of a matrix by its codes u32 [N, K / 4].
    fn covers_codes(&self, what: &str, codes: &Array) -> Result<(usize, usize)> {
        let s = codes.shape();
        ensure!(s.len() == 2, "{what} {s:?}");
        let (outputs, k) = (s[0] as usize, s[1] as usize * 4);
        let whole = Shape {
            outputs,
            k,
            groups: 1,
        };
        ensure!(
            self.fits(&whole),
            "{what} {outputs} x {k} does not fit the tile {self:?}"
        );
        Ok((outputs, k))
    }

    /// The grid and threadgroup of `outputs` outputs for `rows` rows.
    fn launch(&self, outputs: usize, rows: usize) -> ([u32; 3], [u32; 3]) {
        let group = self.ks * 32;
        let grid = [
            threads(outputs / TILE_OUTPUTS * group),
            threads(rows.div_ceil(self.m)),
            1,
        ];
        (grid, [threads(group), 1, 1])
    }
}

/// The inputs x and xs of an operand of `k` columns.
fn operand(k: usize) -> [(Vec<i32>, Dtype); 2] {
    [
        v(&[OPERAND_ROWS, k], Dtype::U8),
        v(&[OPERAND_ROWS, k / 32], Dtype::U8),
    ]
}

/// [`PACK`] of rows of `k` values in an array of the shape `x`.
fn pack_spec(x: Vec<i32>, k: usize) -> Spec {
    Spec {
        inputs: vec![(x, Dtype::F32), v(&[1], Dtype::I32)],
        template: int_template([("X", int(k))]),
        grid: [threads(OPERAND_ROWS * k), 1, 1],
        threadgroup: [256, 1, 1],
        outputs: operand(k).to_vec(),
    }
}

/// [`MIX`] for `r` rows: `leo_verify_mix_final_parts`'s call.
fn mix_spec(d: &HcDims, r: usize) -> Result<Spec> {
    let mut s = mix_final_spec(d, r)?;
    s.inputs.push(v(&[1], Dtype::I32));
    s.outputs.truncate(1);
    s.outputs.push(v(&[r, d.dim], Dtype::BF16));
    s.outputs.extend(operand(d.dim));
    Ok(s)
}

/// [`MID`] for `r` rows: `attn_mid_b`'s call.
fn mid_spec(d: &AttnDims, r: usize) -> Result<Spec> {
    let mut s = attn_mid_spec(d, r)?;
    s.inputs.push(v(&[1], Dtype::I32));
    s.outputs = vec![
        v(&[r, d.q_lora], Dtype::BF16),
        v(&[r, d.window_row()], Dtype::U8),
    ];
    s.outputs.extend(operand(d.q_lora));
    Ok(s)
}

/// [`MERGE`] for `r` queries of at most `nbmax` key blocks: `o_merge_bq`'s call.
fn merge_spec(d: &AttnDims, r: usize, nbmax: usize) -> Result<Spec> {
    let mut s = o_merge_spec(d, r, nbmax)?;
    s.inputs.push(v(&[1], Dtype::I32));
    s.outputs = operand(d.heads * d.head_dim).to_vec();
    Ok(s)
}

/// [`SUMS`] for `r` rows: a [na, k], then b [nb, k] (0: none; a's buffers stand in for b's, never read).
fn sums_spec(t: &Tile, k: usize, na: usize, nb: usize, r: usize) -> Spec {
    let mut inputs = operand(k).to_vec();
    inputs.extend(mx_inputs(na, k));
    inputs.extend(mx_inputs(if nb > 0 { nb } else { na }, k));
    inputs.push(v(&[1], Dtype::I32));
    let mut template = vec![("K", int(k)), ("NA", int(na)), ("NB", int(nb))];
    template.extend(t.template());
    let (grid, threadgroup) = t.launch(na + nb, r);
    Spec {
        inputs,
        template: int_template(template),
        grid,
        threadgroup,
        outputs: vec![
            v(&[r, na], Dtype::BF16),
            if nb > 0 {
                v(&[r, nb], Dtype::BF16)
            } else {
                v(&[1], Dtype::BF16)
            },
        ],
    }
}

fn wqb_rope_spec(d: &AttnDims, r: usize) -> Spec {
    let (n, k) = (d.heads * d.head_dim, d.q_lora);
    let mut inputs = operand(k).to_vec();
    inputs.extend(mx_inputs(n, k));
    inputs.extend([
        v(&[r, d.rope_dim / 2], Dtype::F32),
        v(&[r, d.rope_dim / 2], Dtype::F32),
        v(&[1], Dtype::I32),
    ]);
    let mut template = vec![
        ("K", int(k)),
        ("NO", int(n)),
        ("HD", int(d.head_dim)),
        ("RD", int(d.rope_dim)),
    ];
    template.extend(WQB.template());
    let (grid, threadgroup) = WQB.launch(n, r);
    Spec {
        inputs,
        template: int_template(template),
        grid,
        threadgroup,
        outputs: vec![v(&[r, n], Dtype::BF16)],
    }
}

fn woa_spec(d: &AttnDims, r: usize) -> Spec {
    let (n, k) = (d.o_groups * d.o_lora, d.woa_k());
    let mut inputs = operand(d.o_groups * k).to_vec();
    inputs.extend(mx_inputs(n, k));
    inputs.push(v(&[1], Dtype::I32));
    let mut template = vec![("K", int(k)), ("G", int(d.o_groups)), ("NG", int(d.o_lora))];
    template.extend(WOA.template());
    let (grid, threadgroup) = WOA.launch(n, r);
    Spec {
        inputs,
        template: int_template(template),
        grid,
        threadgroup,
        outputs: operand(n).to_vec(),
    }
}

/// The activations of `rows` rows as the products read them: E4M3 codes u8 [32, K] and e8m0 scale bytes u8 [32, K / 32],
/// the rows from `rows` on zero.
pub(crate) struct Operand {
    pub codes: Array,
    pub scales: Array,
    pub rows: usize,
}

/// act_quant(o) of a block's rows as its attention left it.
pub(crate) enum Attended {
    /// f32 [R, heads · head_dim].
    Rows(Array),
    /// The operand of wo_a.
    Packed(Operand),
}

impl Attended {
    /// The f32 rows. Err for an operand, which only a caller that asks for one gets.
    pub fn rows(self) -> Result<Array> {
        match self {
            Self::Rows(oq) => Ok(oq),
            Self::Packed(_) => bail!("the attention output is an operand of the tensor unit"),
        }
    }
}

/// The kernels on one rank's shapes.
pub(crate) struct NativeProj {
    dims: AttnDims,
    pack: MetalKernel,
    mix: MetalKernel,
    mid: MetalKernel,
    merge: MetalKernel,
    sums: MetalKernel,
    wqb_rope: MetalKernel,
    woa: MetalKernel,
    engram_rows: MetalKernel,
    shared_up: MetalKernel,
    shared_down: MetalKernel,
    /// N as the kernels read it: i32 [1] of 0 ..= 32.
    rows: Vec<Array>,
}

impl NativeProj {
    /// Err where whole tiles do not cover `dims`' matrices.
    pub fn new(dims: AttnDims) -> Result<Self> {
        let d = &dims;
        let shape = |outputs, k, groups| Shape { outputs, k, groups };
        for (what, t, s) in [
            ("wq_a", PAIR, shape(d.q_lora, d.dim, 1)),
            ("wkv", PAIR, shape(d.head_dim, d.dim, 1)),
            ("wq_b", WQB, shape(d.heads * d.head_dim, d.q_lora, 1)),
            (
                "wo_a",
                WOA,
                shape(d.o_groups * d.o_lora, d.woa_k(), d.o_groups),
            ),
            ("wo_b", WOB, shape(d.dim, d.wo_b_k(), 1)),
        ] {
            ensure!(t.fits(&s), "{what} {s:?} does not fit the tile {t:?}");
        }
        ensure!(
            d.head_dim.is_multiple_of(TILE_OUTPUTS)
                && d.rope_dim.is_multiple_of(2)
                && d.rope_dim <= d.head_dim,
            "RoPE of the last {} of {} outputs",
            d.rope_dim,
            d.head_dim
        );
        let rows: Vec<Array> = (0..=int(OPERAND_ROWS))
            .map(|n| Array::from_slice(&[n], &[1]))
            .collect();
        leo_mlx::eval(&rows.iter().collect::<Vec<_>>())?;
        Ok(Self {
            dims,
            pack: PACK.build()?,
            mix: MIX.build()?,
            mid: MID.build()?,
            merge: MERGE.build()?,
            sums: SUMS.build()?,
            wqb_rope: WQB_ROPE.build()?,
            woa: WOA_QUANT.build()?,
            engram_rows: engram::ROWS.build()?,
            shared_up: shared::UP.build()?,
            shared_down: shared::DOWN.build()?,
            rows,
        })
    }

    /// N for a kernel that writes an operand.
    fn count(&self, rows: usize) -> Result<&Array> {
        (self.rows.get(rows).filter(|_| rows > 0))
            .with_context(|| format!("an operand of {rows} rows"))
    }

    /// The act_quant rows x f32 [R, K] as an operand, value for value; a group with a non-finite value reads as NaN.
    pub fn pack(&self, x: &Array) -> Result<Operand> {
        let s = x.shape();
        ensure!(s.len() == 2, "an operand of rows {s:?}");
        self.pack_rows(x, s[1] as usize)
    }

    /// [`NativeProj::pack`] of rows of `k` values in an array of any shape.
    fn pack_rows(&self, x: &Array, k: usize) -> Result<Operand> {
        #[cfg(test)]
        tests::PACKS.set(tests::PACKS.get() + 1);
        let s = x.shape();
        let n: usize = s.iter().map(|&n| n as usize).product();
        ensure!(
            k > 0
                && k.is_multiple_of(32)
                && n.is_multiple_of(k)
                && (1..=OPERAND_ROWS).contains(&(n / k)),
            "an operand of rows {s:?}, {k} values each"
        );
        let r = n / k;
        let inputs = [x, &self.rows[r]];
        let [codes, scales] = dispatch(&pack_spec(s, k), &self.pack, &inputs)?;
        Ok(Operand {
            codes,
            scales,
            rows: r,
        })
    }

    /// [`MixKernels::mix`] of the rows `res` bf16 [R, hc · dim] without POST: the coefficients pre f32 [R, hc], post f32
    /// [R, hc] and comb f32 [R, hc · hc], the normed rows bf16 [R, dim], and [`NativeProj::pack`] of their act_quant.
    pub fn mix(
        &self,
        mix: &MixKernels,
        res: &Array,
        pre: &Array,
        w: MixWeights<'_>,
    ) -> Result<([Array; 3], Array, Operand)> {
        let d = &mix.dims;
        let (rows, partial, _, xpre) = mix.partial(res, pre, &w, None)?;
        let mut inputs = mix.final_inputs(&partial, &xpre, &w).to_vec();
        inputs.push(self.count(rows)?);
        let [coef, x, codes, scales] = dispatch(&mix_spec(d, rows)?, &self.mix, &inputs)?;
        let x_quant = Operand {
            codes,
            scales,
            rows,
        };
        Ok((mix.parts(&coef, rows)?, x, x_quant))
    }

    /// [`VerifyAttnKernels::attn_mid`] (`attn`'s epsilon): qr bf16 [R, q_lora], [`NativeProj::pack`] of its act_quant, the
    /// packed window rows u8 [R, window_row].
    #[allow(clippy::too_many_arguments)]
    pub fn mid(
        &self,
        attn: &VerifyAttnKernels,
        qa: &Array,
        kv: &Array,
        q_norm: &Array,
        kv_norm: &Array,
        cos: &Array,
        sin: &Array,
    ) -> Result<(Array, Operand, Array)> {
        let rows = usize::try_from(qa.shape()[0])?;
        let n = self.count(rows)?;
        let inputs = [qa, kv, q_norm, kv_norm, cos, sin, &attn.eps, n];
        let spec = mid_spec(&self.dims, rows)?;
        let [qr, packed, codes, scales] = dispatch(&spec, &self.mid, &inputs)?;
        let qr_quant = Operand {
            codes,
            scales,
            rows,
        };
        Ok((qr, qr_quant, packed))
    }

    /// [`NativeProj::pack`] of `o_merge_bq`'s output on its seven inputs, for `rows` queries of at most `nbmax` key
    /// blocks.
    pub fn merge(&self, inputs: [&Array; 7], rows: usize, nbmax: usize) -> Result<Operand> {
        let mut inputs = inputs.to_vec();
        inputs.push(self.count(rows)?);
        let spec = merge_spec(&self.dims, rows, nbmax)?;
        let [codes, scales] = dispatch(&spec, &self.merge, &inputs)?;
        Ok(Operand {
            codes,
            scales,
            rows,
        })
    }

    /// [`ProjKernels::pair`](super::proj::ProjKernels::pair): x of dim columns -> qa bf16 [R, q_lora], kv bf16
    /// [R, head_dim].
    pub fn pair(&self, x: &Operand, wq_a: &Proj, wkv: &Proj) -> Result<(Array, Array)> {
        check_mxfp8("wq_a", wq_a)?;
        check_mxfp8("wkv", wkv)?;
        let d = &self.dims;
        let spec = sums_spec(&PAIR, d.dim, d.q_lora, d.head_dim, x.rows);
        let inputs = [
            &x.codes,
            &x.scales,
            &wq_a.weight,
            &wq_a.scales,
            &wkv.weight,
            &wkv.scales,
            &self.rows[x.rows],
        ];
        let [qa, kv] = dispatch(&spec, &self.sums, &inputs)?;
        Ok((qa, kv))
    }

    /// [`ProjKernels::wqb_rope`](super::proj::ProjKernels::wqb_rope): x of q_lora columns, cos and sin f32
    /// [R, rope_dim / 2] -> q bf16 [R, heads · head_dim].
    pub fn wqb_rope(&self, x: &Operand, wq_b: &Proj, cos: &Array, sin: &Array) -> Result<Array> {
        check_mxfp8("wq_b", wq_b)?;
        let inputs = [
            &x.codes,
            &x.scales,
            &wq_b.weight,
            &wq_b.scales,
            cos,
            sin,
            &self.rows[x.rows],
        ];
        let [q] = dispatch(&wqb_rope_spec(&self.dims, x.rows), &self.wqb_rope, &inputs)?;
        Ok(q)
    }

    /// [`ProjKernels::woa`](super::proj::ProjKernels::woa) and
    /// [`ProjKernels::wo_b`](super::proj::ProjKernels::wo_b): x of heads · head_dim columns -> this rank's partial bf16
    /// [R, dim].
    pub fn output(&self, x: &Operand, wo_a_mx: &Proj, wo_b: &Proj) -> Result<Array> {
        let yq = self.woa(x, wo_a_mx)?;
        tap::role("wo_b");
        self.wo_b(&yq, wo_b)
    }

    pub fn woa(&self, x: &Operand, wo_a_mx: &Proj) -> Result<Operand> {
        check_mxfp8("wo_a", wo_a_mx)?;
        let inputs = [
            &x.codes,
            &x.scales,
            &wo_a_mx.weight,
            &wo_a_mx.scales,
            &self.rows[x.rows],
        ];
        let spec = woa_spec(&self.dims, x.rows);
        let [codes, scales] = dispatch(&spec, &self.woa, &inputs)?;
        Ok(Operand {
            codes,
            scales,
            rows: x.rows,
        })
    }

    pub fn wo_b(&self, yq: &Operand, wo_b: &Proj) -> Result<Array> {
        check_mxfp8("wo_b", wo_b)?;
        let d = &self.dims;
        let spec = sums_spec(&WOB, d.wo_b_k(), d.dim, 0, yq.rows);
        let (w, s) = (&wo_b.weight, &wo_b.scales);
        let inputs = [&yq.codes, &yq.scales, w, s, w, s, &self.rows[yq.rows]];
        let [y, _] = dispatch(&spec, &self.sums, &inputs)?;
        Ok(y)
    }
}

/// One dispatch and its N outputs. Every call of the kernels goes through here: the tests count them.
fn dispatch<const N: usize>(
    spec: &Spec,
    kernel: &MetalKernel,
    inputs: &[&Array],
) -> Result<[Array; N]> {
    #[cfg(test)]
    tests::count(spec, kernel);
    outs(kernel, spec.call(kernel, inputs)?)
}

/// Which kernels the dense projections of a block take, and its MoE's shared expert.
#[derive(Clone, Copy)]
pub(crate) enum Projections<'a> {
    /// The rows kernels (two rows: folded with the mix).
    Rows,
    /// The wide tiles, and from [`MATMUL_ROWS`](super::proj::MATMUL_ROWS) rows MLX's matmul for wq_b and wo_b.
    Tiles,
    Native(&'a NativeProj),
}

impl From<bool> for Projections<'_> {
    /// The kernels of `Choice::tiles` and of a solo block.
    fn from(tiles: bool) -> Self {
        if tiles { Self::Tiles } else { Self::Rows }
    }
}

impl<'a> Projections<'a> {
    /// Whether [`super::proj`]'s kernels run as tiles.
    pub fn tiles(self) -> bool {
        !matches!(self, Self::Rows)
    }

    pub fn native(self) -> Option<&'a NativeProj> {
        match self {
            Self::Native(n) => Some(n),
            Self::Rows | Self::Tiles => None,
        }
    }
}
