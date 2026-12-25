//! The fixed products of a batched block (8 to 32 rows) at one rank's shapes, for `leo-rank probe batch-ceilings`:
//! production's kernels beside a plain read of the weights and, for all but the attention's projections, beside MLX's
//! products and a tensor-unit kernel that reads the weights in place (`kernels/leo/probe/product/`), each with the casts
//! and the epilogue that give it production's inputs and outputs. The weights are synthetic, in the checkpoint's formats:
//! no model is loaded.
//!
//! The head's production arm is `leo_head_rows`, which production runs for one stream, for fewer than 9 rows and without
//! the tensor unit; its other head calls run on `kernels::dspark_verify::native_head`.

use std::{cell::RefCell, collections::HashMap};

use anyhow::{Result, bail, ensure};
use half::bf16;
use leo_mlx::{Array, Dtype, MetalKernel, TArg, eval, ops};

use super::{
    Rng,
    controls::{ReadSpans, Spans, best_launch, read_spans},
};
use crate::{
    Config,
    config::{QuantMode, QuantSpec},
    head,
    kernels::{
        attn::AttnDims,
        def::{int_template, kernel_file, with_call},
        dspark_verify::{
            VerifyKernels,
            native::{NATIVE_ROWS, NativeProj, Operand},
            proj,
        },
        engram::Fp8Act,
        ffn::FfnDims,
        moe_grouped::{SHARED_DOWN, SHARED_UP, Shared, shared_down_spec, shared_up_spec},
    },
    load::Proj,
};
use Op::{Engram, Head, Pair, SharedDown, SharedUp, WoA, WoB, WqB};

/// Most rows of a case.
const MAX_ROWS: usize = 40;
/// Weight rows of a cached case of the head and of Engram, whose whole matrices leave the cache.
const CACHED_N: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// wq_a and wkv on one input.
    Pair,
    /// wq_b and RoPE.
    WqB,
    /// wo_a by group and act_quant.
    WoA,
    WoB,
    /// The shared expert's w1 and w3, SwiGLU and act_quant.
    SharedUp,
    SharedDown,
    /// Engram's wkv with the act_quant of its input.
    Engram,
    Head,
}

impl Op {
    pub const ALL: [Self; 8] = [Pair, WqB, WoA, WoB, SharedUp, SharedDown, Engram, Head];

    pub fn name(self) -> &'static str {
        [
            "wq_a+wkv",
            "wq_b",
            "wo_a",
            "wo_b",
            "shared-up",
            "shared-down",
            "engram-wkv",
            "head",
        ][self as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// The kernels that the batched verify runs at these rows.
    Production,
    /// MLX's product on bf16 rows, with the kernel MLX picks.
    Mlx,
    /// The tensor unit on the weights in place.
    Native(Tile),
    /// Its product alone, on activations packed before the timing, without the epilogue. Its chain goes through the
    /// activations' scales ([`Arm::LinkProduct`]).
    Product(Tile),
    /// One plain read of the weights.
    Read,
    /// The link of the chain alone: a copy of the activations.
    Link,
    LinkProduct(Tile),
}

impl Arm {
    /// The arm to subtract from this one: what its chain adds.
    pub fn link(self) -> Option<Self> {
        match self {
            Self::Production | Self::Mlx | Self::Native(_) => Some(Self::Link),
            Self::Product(t) => Some(Self::LinkProduct(t)),
            Self::Read | Self::Link | Self::LinkProduct(_) => None,
        }
    }

    pub fn name(self) -> String {
        match self {
            Self::Production => "production".into(),
            Self::Mlx => "mlx".into(),
            Self::Native(t) => format!("native-{}", t.name()),
            Self::Product(t) => format!("product-{}", t.name()),
            Self::Read => "read-once".into(),
            Self::Link => "link".into(),
            Self::LinkProduct(t) => format!("link-product-{}", t.name()),
        }
    }
}

/// A SIMD group's share of the native product: `m` activation rows by `n` weight rows, `k` columns per run, and `ks`
/// SIMD groups that split K.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub ks: usize,
    /// MLX's order for few rows (`steel_gemm_thin_nax`): the tiles of the same weights run together, the SIMD groups take
    /// K in turns, and the activations stay in registers. bf16 weights only.
    pub near: bool,
}

impl Tile {
    /// The tile of a whole operator, the best or near it in a first sweep. None for the attention's four
    /// projections: production has them on the tensor unit.
    pub fn of(op: Op, rows: usize) -> Option<Self> {
        let m = if rows <= 16 { 16 } else { 32 };
        match op {
            Pair | WqB | WoA | WoB => None,
            SharedUp => Some(Self::new(16, 32, 64, 8)),
            SharedDown => Some(Self::new(16, 32, 32, 4)),
            Engram | Head => Some(Self::new(m, 32, 64, 2)),
        }
    }

    pub const fn new(m: usize, n: usize, k: usize, ks: usize) -> Self {
        let near = false;
        Self { m, n, k, ks, near }
    }

    /// The head's tile in MLX's order and size; the output need not be bf16.
    pub const fn thin() -> Self {
        let (m, n, k, ks, near) = (32, 32, 64, 4, true);
        Self { m, n, k, ks, near }
    }

    pub fn name(self) -> String {
        let near = if self.near { "-thin" } else { "" };
        format!("{}x{}x{}s{}{near}", self.m, self.n, self.k, self.ks)
    }
}

/// `na` + `nb` weight rows of `k` values on one input, in `groups` groups that each read their own `k` columns.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub k: usize,
    pub groups: usize,
    pub na: usize,
    pub nb: usize,
    pub bits: usize,
}

impl Shape {
    /// Whether whole tiles of `t` cover the matrices.
    pub fn fits(&self, t: Tile) -> bool {
        self.k.is_multiple_of(t.k * t.ks)
            && self.na.is_multiple_of(t.n)
            && self.nb.is_multiple_of(t.n)
    }
    pub fn n(&self) -> usize {
        self.na + self.nb
    }
    /// Multiply-adds of `rows` rows.
    pub fn macs(&self, rows: usize) -> usize {
        rows * self.k * self.n()
    }
    /// Weights and scales.
    pub fn bytes(&self) -> usize {
        let values = self.n() * self.k;
        let scales = if self.bits == 16 { 0 } else { values / 32 };
        values * self.bits / 8 + scales
    }
}

pub(super) fn int(x: usize) -> Result<i32> {
    Ok(i32::try_from(x)?)
}

fn threads(x: usize) -> Result<u32> {
    Ok(u32::try_from(x)?)
}

fn one(v: Vec<Array>) -> Result<Array> {
    let [a] = <[Array; 1]>::try_from(v).map_err(|v| anyhow::anyhow!("{} outputs", v.len()))?;
    Ok(a)
}

/// Rows `at` .. `at + n` of a matrix.
fn rows_of(a: &Array, at: usize, n: usize) -> Result<Array> {
    ops::slice(a, &[int(at)?, 0], &[int(at + n)?, a.shape()[1]], &[1, 1])
}

macro_rules! probe_source {
    ($file:literal) => {
        kernel_file!(concat!("leo/probe/product/", $file)).1
    };
}

/// A kernel of the probe; its bindings named in one string each.
fn probe(
    name: &str,
    source: &str,
    inputs: &str,
    outputs: &str,
    header: &str,
) -> Result<MetalKernel> {
    let [inputs, outputs] = [inputs, outputs].map(|v| v.split(' ').collect::<Vec<_>>());
    let name = format!("leo_probe_{name}");
    MetalKernel::new(&name, &inputs, &outputs, source, header, true, false)
}

fn call(
    kernel: &MetalKernel,
    inputs: &[&Array],
    template: &[(&str, TArg)],
    grid: [u32; 3],
    group: u32,
    outputs: &[(Vec<i32>, Dtype)],
) -> Result<Vec<Array>> {
    with_call(inputs, template, grid, [group, 1, 1], outputs, |c| {
        kernel.build_untapped(c)
    })
}

/// Integer template arguments, named in one string.
pub(super) fn template<'a>(names: &'a str, values: &[usize]) -> Result<Vec<(&'a str, TArg)>> {
    let all = names.split(' ').zip(values);
    all.map(|(n, &v)| Ok((n, TArg::Int(int(v)?)))).collect()
}

/// [`call`] on `n` threads in groups of 256.
fn call_line(
    kernel: &MetalKernel,
    inputs: &[&Array],
    template: &[(&str, TArg)],
    n: i32,
    outputs: &[(Vec<i32>, Dtype)],
) -> Result<Vec<Array>> {
    call(
        kernel,
        inputs,
        template,
        [n.unsigned_abs(), 1, 1],
        256,
        outputs,
    )
}

/// The values of `a`.
fn host(a: &Array) -> Result<Vec<f64>> {
    let v = ops::contiguous(&ops::astype(a, Dtype::F32)?)?.to_vec::<f32>()?;
    Ok(v.into_iter().map(f64::from).collect())
}

/// Synthetic weights that every shape slices, so that a chain can walk through distinct memory.
pub struct Pool {
    words: Array,
    scales: Array,
    dense: Array,
}

impl Pool {
    /// `bytes` of MXFP words with their scale bytes, and `dense` bf16 values.
    pub fn new(bytes: usize, dense: usize) -> Result<Self> {
        let kernel = probe("fill", probe_source!("fill.metal"), "seed", "y", "")?;
        let seed = Array::from_slice(&[0u32; 8], &[8]);
        let fill = |kind, words: usize, dtype| {
            let (n, template) = (int(words)?, [("KIND", TArg::Int(kind))]);
            let y = call_line(&kernel, &[&seed], &template, n, &[(vec![n], Dtype::U32)])?;
            ops::view(&one(y)?, dtype)
        };
        let s = Self {
            words: fill(0, bytes / 4, Dtype::U32)?,
            scales: fill(1, bytes / 128 + 8, Dtype::U8)?,
            dense: fill(2, dense.div_ceil(2).max(1), Dtype::BF16)?,
        };
        eval(&[&s.words, &s.scales, &s.dense])?;
        Ok(s)
    }

    /// Matrix [n, k] at value `at`.
    fn matrix(&self, at: usize, n: usize, k: usize, bits: usize) -> Result<Matrix> {
        let cut = |a: &Array, per: usize| -> Result<Array> {
            let (start, stop) = (at / per, (at + n * k) / per);
            ensure!(stop <= a.shape()[0] as usize, "past the pool");
            let flat = ops::slice(a, &[int(start)?], &[int(stop)?], &[1])?;
            ops::reshape(&flat, &[int(n)?, int(k / per)?])
        };
        let (w, s) = if bits == 16 {
            (
                cut(&self.dense, 1)?,
                ops::slice(&self.scales, &[0], &[32], &[1])?,
            )
        } else {
            (cut(&self.words, 4)?, cut(&self.scales, 32)?)
        };
        eval(&[&w, &s])?;
        Ok(Matrix { w, s })
    }

    fn values(&self, bits: usize) -> usize {
        if bits == 16 {
            self.dense.shape()[0] as usize
        } else {
            self.words.shape()[0] as usize * 4
        }
    }

    /// Up to `max` distinct copies of `shape`'s matrices.
    fn copies(&self, shape: &Shape, max: usize) -> Result<Vec<Vec<Matrix>>> {
        let one = shape.n() * shape.k;
        // Page-aligned starts, as the weights of a segment have.
        let step = one.next_multiple_of(1 << 19);
        let count = ((self.values(shape.bits) + step - one) / step).min(max);
        ensure!(count > 0, "the pool is smaller than one matrix");
        let copy = |i: usize| {
            let parts = [(0, shape.na), (shape.na, shape.nb)];
            let parts = parts.into_iter().filter(|(_, n)| *n > 0);
            parts
                .map(|(at, n)| self.matrix(i * step + at * shape.k, n, shape.k, shape.bits))
                .collect()
        };
        (0..count).map(copy).collect()
    }
}

/// Weights [n, k] and their scales (without a meaning for bf16).
#[derive(Clone)]
struct Matrix {
    w: Array,
    s: Array,
}

impl Matrix {
    /// For the kernels that take MXFP8.
    fn proj(&self) -> Proj {
        let spec = QuantSpec {
            bits: 8,
            mode: QuantMode::Mxfp8,
            group_size: 32,
        };
        Proj {
            weight: self.w.clone(),
            scales: self.s.clone(),
            spec,
        }
    }

    /// 32 weight rows from `first` in f64.
    fn host(&self, first: usize, bits: usize) -> Result<Vec<f64>> {
        let w = rows_of(&self.w, first, 32)?;
        if bits == 16 {
            return host(&w);
        }
        let bytes = ops::view(&w, Dtype::U8)?.to_vec::<u8>()?;
        let mut values: Vec<_> = bytes.into_iter().map(e4m3).collect();
        let scales = rows_of(&self.s, first, 32)?.to_vec::<u8>()?;
        for (group, s) in values.chunks_mut(32).zip(scales) {
            let scale = 2f64.powi(i32::from(s) - 127);
            group.iter_mut().for_each(|v| *v *= scale);
        }
        Ok(values)
    }
}

/// One plain read of `w`.
fn read_once(w: &[Matrix], bits: usize, grid: [u32; 3], group: [u32; 3]) -> Result<ReadSpans> {
    let arrays = w
        .iter()
        .flat_map(|m| std::iter::once(&m.w).chain((bits != 16).then_some(&m.s)));
    read_spans(arrays.map(Spans::whole).collect(), grid, group)
}

/// An E4M3 code.
fn e4m3(c: u8) -> f64 {
    let (e, m) = (i32::from(c >> 3 & 15), f64::from(c & 7));
    let v = if e == 0 {
        m * 2f64.powi(-9)
    } else {
        (1. + m / 8.) * 2f64.powi(e - 7)
    };
    if c & 128 != 0 { -v } else { v }
}

/// How far a case's outputs are from the product in f64 with production's epilogue.
#[derive(Clone, Copy, Debug, Default)]
pub struct Accuracy {
    /// Outputs compared.
    pub outputs: usize,
    /// Those that differ from the reference rounded to the output's dtype.
    pub unequal: usize,
    /// The largest |output - reference| over the largest |reference| of its 32 outputs.
    pub max_error: f64,
}

impl Accuracy {
    /// Outputs `got` against `want`.
    fn add(&mut self, got: &[f64], want: &[f64]) -> Result<()> {
        let top = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        ensure!(top > 1e-3, "nothing to compare");
        for (g, w) in got.iter().zip(want) {
            ensure!(g.is_finite(), "an output is {g}");
            self.outputs += 1;
            self.unequal += usize::from(*g != f64::from(*w as f32));
            self.max_error = self.max_error.max((g - w).abs() / top);
        }
        Ok(())
    }
}

/// The kernels and synthetic operands of every [`Op`].
pub struct Products {
    attn: AttnDims,
    ffn: FfnDims,
    engram: (usize, usize),
    vocab: usize,
    proj: proj::ProjKernels,
    projections: NativeProj,
    shared_up: MetalKernel,
    shared_down: MetalKernel,
    act: Fp8Act,
    native: MetalKernel,
    pack: MetalKernel,
    epilogue: MetalKernel,
    link: MetalKernel,
    pool: Pool,
    zero: Array,
    zero8: Array,
    counts: Array,
    limit: Array,
}

impl Products {
    pub fn new(cfg: &Config, size: usize, pool: Pool) -> Result<Self> {
        let kernels = VerifyKernels::new(cfg, size)?;
        let ffn = kernels.ffn.dims().clone();
        let engram = crate::decode::engram_cfg(cfg)?;
        let act = kernel_file!("fused/headers/decode_wide_mma.h").1;
        let native = [probe_source!("native.metal"), probe_source!("native.h")];
        let epilogue = probe_source!("epilogue.metal");
        let link = probe_source!("link.metal");
        let s = Self {
            attn: *kernels.split.dims(),
            projections: NativeProj::new(*kernels.split.dims())?,
            proj: kernels.proj,
            // The streams' keys and the value; the input is every n-gram's embedding.
            engram: (
                (engram.max_ngram - 1) * engram.n_heads * engram.head_dim,
                (cfg.hc_mult() / size + 1) * cfg.dim(),
            ),
            vocab: cfg.half_rows(size),
            shared_up: SHARED_UP.build()?,
            shared_down: SHARED_DOWN.build()?,
            act: Fp8Act::new()?,
            native: probe("native", native[0], "x xs wa sa wb sb", "ya yb", native[1])?,
            pack: probe("pack", probe_source!("pack.metal"), "x", "y scales", act)?,
            epilogue: probe("epilogue", epilogue, "gate up limit", "out", act)?,
            link: probe("link", link, "x prev also zero", "y", "")?,
            zero: Array::from_slice(&[0u32; 8], &[8]),
            zero8: Array::from_slice(&[0f32; 8], &[8]),
            counts: Array::from_slice(&[0i32; 2], &[2]),
            limit: Array::from_slice(&[ffn.swiglu_limit], &[1]),
            ffn,
            pool,
        };
        eval(&[&s.zero, &s.zero8, &s.counts, &s.limit])?;
        Ok(s)
    }

    fn shape(&self, op: Op) -> Shape {
        let (a, f) = (&self.attn, &self.ffn);
        let (dim, inter) = (f.dim as usize, f.inter as usize);
        let (k, groups, na, nb, bits) = match op {
            Pair => (dim, 1, a.q_lora, a.head_dim, 8),
            WqB => (a.q_lora, 1, a.heads * a.head_dim, 0, 8),
            WoA => (a.woa_k(), a.o_groups, a.o_groups * a.o_lora, 0, 8),
            WoB => (a.wo_b_k(), 1, dim, 0, 8),
            SharedUp => (dim, 1, inter, inter, 8),
            SharedDown => (inter, 1, dim, 0, 8),
            Engram => (self.engram.0, 1, self.engram.1, 0, 8),
            Head => (dim, 1, self.vocab, 0, 16),
        };
        Shape {
            k,
            groups,
            na,
            nb,
            bits,
        }
    }

    /// `op` on `rows` rows. `cached`: every call reads the same matrix (the head and Engram: its first 4,096 rows);
    /// else the calls walk through as many distinct matrices as the pool holds.
    pub fn case(&self, op: Op, rows: usize, cached: bool) -> Result<Case<'_>> {
        ensure!((1..=MAX_ROWS).contains(&rows), "{rows} rows");
        let mut shape = self.shape(op);
        if cached && matches!(op, Head | Engram) {
            shape.na = shape.na.min(CACHED_N);
        }
        let weights = self
            .pool
            .copies(&shape, if cached { 1 } else { usize::MAX })?;
        let mut rng = Rng::new(0x70726f64 ^ rows as u64);
        let raw = rng.f32_array(&[int(rows)?, int(shape.groups * shape.k)?], 2.);
        let x = match op {
            Engram => ops::astype(&raw, Dtype::BF16)?,
            // The head's input is a normed row, not act-quantized.
            Head => ops::astype(&ops::astype(&raw, Dtype::BF16)?, Dtype::F32)?,
            _ => self.act.call(&raw)?,
        };
        let theta = rng.f32_array(&[int(rows)?, int(self.attn.rope_dim / 2)?], 3.);
        let host = theta.to_vec::<f32>()?;
        let angles = [f32::cos, f32::sin].map(|f: fn(f32) -> f32| {
            let v: Vec<_> = host.iter().map(|&a| f(a)).collect();
            Array::from_slice(&v, &theta.shape())
        });
        eval(&[&x, &angles[0], &angles[1]])?;
        let (grid, group) = best_launch(shape.bytes());
        let read = weights
            .iter()
            .map(|w| read_once(w, shape.bits, [grid, 1, 1], [group, 1, 1]));
        let projection = matches!(op, Pair | WqB | WoA | WoB);
        let operand = (projection && NATIVE_ROWS.contains(&rows))
            .then(|| self.projections.pack(&x))
            .transpose()?;
        if let Some(o) = &operand {
            eval(&[&o.codes, &o.scales])?;
        }
        Ok(Case {
            read: read.collect::<Result<_>>()?,
            p: self,
            op,
            rows,
            shape,
            angles,
            weights,
            x,
            operand,
            packed: RefCell::default(),
        })
    }

    /// The shared expert's SwiGLU and act_quant.
    fn epilogue(&self, gate: &Array, up: &Array) -> Result<Array> {
        let n = gate.shape();
        let (threads, out) = (n.iter().product(), [(n, Dtype::F32)]);
        let inputs = [gate, up, &self.limit];
        one(call_line(&self.epilogue, &inputs, &[], threads, &out)?)
    }

    /// `x`, readable only after `dep` (none: `x` itself).
    fn link(&self, x: &Array, dep: &[Array]) -> Result<Array> {
        let (Some(first), Some(last)) = (dep.first(), dep.last()) else {
            return Ok(x.clone());
        };
        ensure!(dep.len() <= 2, "a link takes two outputs");
        let words = ops::view(&ops::reshape(x, &[-1])?, Dtype::U32)?;
        let n = words.shape();
        let inputs = [&words, first, last, &self.zero];
        let threads = (n[0] + 3) / 4;
        let y = one(call_line(
            &self.link,
            &inputs,
            &[],
            threads,
            &[(n, Dtype::U32)],
        )?)?;
        ops::reshape(&ops::view(&y, x.dtype())?, &x.shape())
    }

    /// The activation operand of the native product and its scales: whole tiles of `m` rows.
    fn pack(&self, x: &Array, m: usize, bits: usize) -> Result<[Array; 2]> {
        let [r, cols] = x.shape()[..] else {
            bail!("activation rows {:?}", x.shape())
        };
        let rp = int((r as usize).next_multiple_of(m))?;
        let (dtype, scales) = match bits {
            8 => (Dtype::U8, rp * cols / 32),
            _ => (Dtype::BF16, 32),
        };
        let template = int_template([("R", r), ("X", cols), ("BITS", int(bits)?)]);
        let outputs = [(vec![rp, cols], dtype), (vec![scales], Dtype::U8)];
        let out = call_line(&self.pack, &[x], &template, rp * cols, &outputs)?;
        Ok(<[Array; 2]>::try_from(out).expect("two outputs"))
    }

    /// The products alone, f32 when `wide` else bf16: [rows, na] and [rows, nb].
    fn native(
        &self,
        x: [&Array; 2],
        rows: usize,
        w: &[Matrix],
        shape: &Shape,
        t: Tile,
        wide: bool,
    ) -> Result<Vec<Array>> {
        ensure!(
            shape.fits(t) && (shape.bits == 16 || !t.near),
            "tile {} on {shape:?}",
            t.name()
        );
        let (a, b, s) = (&w[0], &w[w.len() - 1], shape);
        let values = [
            s.bits,
            rows,
            s.k,
            s.na,
            s.nb,
            t.m,
            t.n,
            t.k,
            t.ks,
            t.near.into(),
        ];
        let mut template = template("BITS R K NA NB M NT KT KS NEAR", &values)?;
        let dtype = if wide { Dtype::F32 } else { Dtype::BF16 };
        template.push(("T", TArg::Dtype(dtype)));
        let group = threads(32 * t.ks)?;
        let mut grid = [
            threads(shape.n() / t.n)? * group,
            threads(rows.div_ceil(t.m))?,
            1,
        ];
        if t.near {
            grid = [grid[0] * grid[1], 1, 1];
        }
        let r = int(rows)?;
        let outputs = [shape.na, shape.nb.max(1)].map(|n| (vec![r, n as i32], dtype));
        let inputs = [x[0], x[1], &a.w, &a.s, &b.w, &b.s];
        let mut out = call(&self.native, &inputs, &template, grid, group, &outputs)?;
        out.truncate(w.len());
        Ok(out)
    }
}

/// One operator at one row count, whose arms `batch-ceilings` times as chains of calls. Every arm takes production's
/// inputs to its outputs.
pub struct Case<'a> {
    p: &'a Products,
    pub op: Op,
    /// Activation rows per weight row.
    pub rows: usize,
    pub shape: Shape,
    /// Distinct weights that successive calls walk through.
    weights: Vec<Vec<Matrix>>,
    /// Activations [rows, groups * k].
    x: Array,
    /// `x` as codes and scales, where production's kernels before a projection write it so.
    operand: Option<Operand>,
    /// RoPE's angles, for wq_b.
    angles: [Array; 2],
    read: Vec<ReadSpans>,
    /// The operands of [`Arm::Product`], by the tile's activation rows.
    packed: RefCell<HashMap<usize, [Array; 2]>>,
}

impl Case<'_> {
    fn production(&self, x: &Array, w: &[Matrix]) -> Result<Vec<Array>> {
        let (p, a, rows) = (self.p, w[0].proj(), int(self.rows)?);
        let [cos, sin] = &self.angles;
        let flat = ops::reshape(x, &[-1])?;
        // As `dspark::verify` chooses for a qualified machine; `x` is then the operand's scales.
        let n = &p.projections;
        let operand = self.operand.as_ref().map(|o| Operand {
            codes: o.codes.clone(),
            scales: x.clone(),
            rows: o.rows,
        });
        Ok(match (self.op, &operand) {
            (Pair, _) => {
                let kv = w[1].proj();
                let (qa, kv) = match &operand {
                    Some(o) => n.pair(o, &a, &kv)?,
                    None => p.proj.pair(x, &a, &kv, true)?,
                };
                vec![qa, kv]
            }
            (WqB, Some(o)) => vec![n.wqb_rope(o, &a, cos, sin)?],
            (WqB, None) => vec![p.proj.wqb_rope(x, &a, cos, sin, true)?],
            (WoA, Some(o)) => {
                let y = n.woa(o, &a)?;
                vec![y.codes, y.scales]
            }
            (WoA, None) => vec![p.proj.woa(x, &a, true)?],
            (WoB, Some(o)) => vec![n.wo_b(o, &a)?],
            (WoB, None) => vec![p.proj.wo_b(x, &a, true)?],
            (Engram, _) if NATIVE_ROWS.contains(&self.rows) => vec![n.engram(x, &a)?],
            (Engram, _) => vec![p.proj.each_row(x, &a)?],
            (Head, _) => vec![head::half_logits_rows(x, &a.weight)?],
            (SharedUp, _) if NATIVE_ROWS.contains(&self.rows) => {
                let b = w[1].proj();
                let y = n.shared_up(x, [(&a).into(), (&b).into()], &p.limit, &p.counts)?;
                vec![y.codes, y.scales]
            }
            // with a pack that the verify does not have there: its `up` writes the operand
            (SharedDown, _) if NATIVE_ROWS.contains(&self.rows) => {
                vec![n.shared_down(&n.pack(x)?, (&a).into())?]
            }
            (SharedUp, _) => {
                let ([a, b], none) = ([&w[0], &w[1]], &p.zero8);
                let inputs = [
                    &flat, &a.w, &a.s, none, &b.w, &b.s, none, &p.limit, &p.counts,
                ];
                shared_up_spec(&p.ffn, rows, Shared::Tiles).call(&p.shared_up, &inputs)?
            }
            (SharedDown, _) => {
                let inputs = [&flat, &a.weight, &a.scales, &p.zero8];
                shared_down_spec(&p.ffn, rows, Shared::Tiles).call(&p.shared_down, &inputs)?
            }
        })
    }

    fn mlx(&self, x: &Array, w: &[Matrix]) -> Result<Vec<Array>> {
        let x = match self.op {
            Engram => self.p.act.call(x)?,
            _ => ops::astype(x, Dtype::BF16)?,
        };
        let product = |m: &Matrix| match self.shape.bits {
            16 => ops::matmul(&x, &ops::transpose(&m.w, &[1, 0])?),
            _ => proj::mxfp8_matmul(&x, &m.w, &m.s),
        };
        self.finish(w.iter().map(product).collect::<Result<_>>()?)
    }

    fn native(&self, x: &Array, w: &[Matrix], t: Tile) -> Result<Vec<Array>> {
        let [x, s] = self.p.pack(x, t.m, self.shape.bits)?;
        self.finish(
            self.p
                .native([&x, &s], self.rows, w, &self.shape, t, self.op == Head)?,
        )
    }

    /// The products' epilogue to production's outputs: SwiGLU and act_quant, the head's f32.
    fn finish(&self, y: Vec<Array>) -> Result<Vec<Array>> {
        Ok(match self.op {
            SharedUp => vec![self.p.epilogue(&y[0], &y[1])?],
            Head => vec![ops::astype(&y[0], Dtype::F32)?],
            _ => y,
        })
    }

    pub fn copies(&self) -> usize {
        self.weights.len()
    }

    /// Checks the plain read of the first weights against a sum on the host.
    pub fn check_read(&self) -> Result<()> {
        self.read[0].validate()
    }

    fn operand(&self, t: Tile) -> Result<[Array; 2]> {
        if let Some(x) = self.packed.borrow().get(&t.m) {
            return Ok(x.clone());
        }
        let x = self.p.pack(&self.x, t.m, self.shape.bits)?;
        eval(&[&x[0], &x[1]])?;
        self.packed.borrow_mut().insert(t.m, x.clone());
        Ok(x)
    }

    /// Call `i` of `arm`, after the outputs `dep` of another (through a link; the plain read takes them itself).
    pub fn call(&self, arm: Arm, i: usize, dep: &[Array]) -> Result<Vec<Array>> {
        self.outputs(arm, i % self.weights.len(), dep, self.op == Head)
    }

    /// `wide`: the bare product in f32.
    fn outputs(&self, arm: Arm, i: usize, dep: &[Array], wide: bool) -> Result<Vec<Array>> {
        let w = &self.weights[i];
        let after = |x: &Array| self.p.link(x, dep);
        let linked = || after(self.operand.as_ref().map_or(&self.x, |o| &o.scales));
        let has_tile = Tile::of(self.op, self.rows).is_some();
        match arm {
            Arm::Read => Ok(vec![self.read[i].call(dep.first())?]),
            Arm::Link => Ok(vec![linked()?]),
            Arm::Production => self.production(&linked()?, w),
            _ if !has_tile => bail!("{} has no {}", self.op.name(), arm.name()),
            Arm::LinkProduct(t) => Ok(vec![after(&self.operand(t)?[1])?]),
            Arm::Product(t) => {
                let [x, s] = self.operand(t)?;
                self.p
                    .native([&x, &after(&s)?], self.rows, w, &self.shape, t, wide)
            }
            Arm::Mlx => self.mlx(&after(&self.x)?, w),
            Arm::Native(t) => self.native(&after(&self.x)?, w, t),
        }
    }

    /// `arm`'s outputs against f64 products of the first and last row with 32 outputs at the start, the middle and the
    /// end of each matrix. None for an arm without a product.
    pub fn accuracy(&self, arm: Arm) -> Result<Option<Accuracy>> {
        if matches!(arm, Arm::Read | Arm::Link | Arm::LinkProduct(_)) {
            return Ok(None);
        }
        let (p, op, rows, shape) = (self.p, self.op, self.rows, &self.shape);
        let raw = matches!(arm, Arm::Product(_));
        let last = self.weights.len() - 1;
        let w = &self.weights[last];
        // Unrounded where the arm allows, to compare more than the last bit of bf16.
        let out = self.outputs(arm, last, &[], true)?;
        let x = if op == Engram {
            p.act.call(&self.x)?
        } else {
            self.x.clone()
        };
        let x = host(&x)?;
        let mut acc = Accuracy::default();
        // An `up` has one output of two matrices, production's an operand.
        let one = op == SharedUp && !raw;
        for (y, m) in out.iter().zip(w).take(if one { 1 } else { w.len() }) {
            let n = m.w.shape()[0] as usize;
            let wide = raw || op == Head || op == SharedDown && y.dtype() == Dtype::F32;
            let y = match &out[..] {
                // The operand of wo_b or of the shared down, of 32 rows.
                [codes, scales] if op == WoA || one => {
                    let (w, s) = (codes.clone(), scales.clone());
                    Matrix { w, s }.host(0, 8)?
                }
                _ => host(y)?,
            };
            for first in [0, n / 64 * 32, n - 32] {
                let group = first / (n / shape.groups);
                for row in [0, rows - 1] {
                    let x = &x[(row * shape.groups + group) * shape.k..][..shape.k];
                    let exact = |m: &Matrix| -> Result<Vec<f64>> {
                        let v = products(&m.host(first, shape.bits)?, x);
                        Ok(if wide {
                            v
                        } else {
                            v.into_iter().map(round_bf16).collect()
                        })
                    };
                    let mut want = exact(m)?;
                    match op {
                        _ if raw => (),
                        WqB => self.host_rope(&mut want, row, first)?,
                        WoA => act_quant(&mut want),
                        SharedUp => swiglu(&mut want, &exact(&w[1])?, p.ffn.swiglu_limit.into()),
                        _ => (),
                    }
                    acc.add(&y[row * n + first..][..32], &want)?;
                }
            }
        }
        Ok(Some(acc))
    }

    fn host_rope(&self, y: &mut [f64], row: usize, first: usize) -> Result<()> {
        let d = &self.p.attn;
        let (cos, sin) = (host(&self.angles[0])?, host(&self.angles[1])?);
        for (i, pair) in y.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let at = (first + 2 * i) % d.head_dim;
            if let Some(p) = at.checked_sub(d.head_dim - d.rope_dim) {
                let p = row * d.rope_dim / 2 + p / 2;
                let ([a, b], c, s) = (*pair, cos[p], sin[p]);
                *pair = [a * c - b * s, a * s + b * c].map(round_bf16);
            }
        }
        Ok(())
    }
}

/// Weight rows times `x`.
fn products(w: &[f64], x: &[f64]) -> Vec<f64> {
    let dot = |w: &[f64]| w.iter().zip(x).map(|(w, x)| w * x).sum();
    w.chunks(x.len()).map(dot).collect()
}

fn round_bf16(v: f64) -> f64 {
    // Two roundings differ from one only when the f32 lands exactly between two bf16 values.
    f64::from(bf16::from_f32(v as f32))
}

/// The shared expert's activation of `gate` and `up`, rounded to bf16 and act-quantized.
fn swiglu(gate: &mut [f64], up: &[f64], limit: f64) {
    for (g, u) in gate.iter_mut().zip(up) {
        let c = g.min(limit);
        *g = round_bf16(c / (1. + (-c).exp()) * u.clamp(-limit, limit));
    }
    gate.chunks_mut(32).for_each(act_quant);
}

/// act_quant of 32 values: E4M3 at the power of two that fits the largest.
fn act_quant(v: &mut [f64]) {
    let top = v.iter().fold(1e-4f64, |m, v| m.max(v.abs()));
    // The power of two from the bits, as the kernels take it.
    let bits = (top as f32 * (1.0f32 / 448.)).to_bits();
    let e = (bits >> 23) as i32 - 127 + i32::from(bits & 0x7f_ffff != 0);
    let scale = 2f64.powi(e);
    for v in v {
        let q = (*v / scale).clamp(-448., 448.);
        let step = (q.abs().log2().floor() - 3.).max(-9.).exp2();
        *v = (q / step).round_ties_even() * step * scale;
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Context;

    use super::*;
    use crate::probe::controls::compare;

    const TILES: [Tile; 3] = [
        Tile::new(8, 32, 64, 1),
        Tile::new(16, 64, 64, 1),
        Tile::new(32, 32, 32, 2),
    ];

    /// `arm` gives the f64 products with production's roundings, and the same bytes after itself and after an output of a
    /// single value, which MLX binds as constant.
    fn check(case: &Case<'_>, arm: Arm) -> Result<()> {
        let op = case.op;
        let what = format!("{} {} {}", op.name(), case.rows, arm.name());
        if let Some(a) = case.accuracy(arm)? {
            // f32 outputs differ from f64 in the last bits; MLX's head is bf16 first. A bf16 flips now and then, and
            // act_quant then takes a neighbouring step of 2^-4.
            let wide = matches!(arm, Arm::Product(_))
                || op == Head
                || op == SharedDown && arm == Arm::Production;
            let limit = if !wide {
                0.07
            } else if arm == Arm::Mlx {
                4e-3
            } else {
                4e-6
            };
            assert!(a.outputs >= 192 && a.max_error < limit, "{what}: {a:?}");
            assert!(wide || a.unequal * 20 < a.outputs, "{what}: {a:?}");
        }
        let free = case.call(arm, 0, &[])?;
        for dep in [&free[..], &[Array::from_slice(&[1f32], &[1])]] {
            compare(&case.call(arm, 0, dep)?, &free).with_context(|| what.clone())?;
        }
        Ok(())
    }

    /// Every arm of `op`, on both sides of MLX's switch to its matrix kernel; the projections on both sides of production's to
    /// the tensor unit.
    fn arms_match(op: Op) -> Result<()> {
        let _guard = leo_mlx::test::gpu_lock();
        let cfg = Config::from_dir(&leo_paths::reduced_model())?;
        let p = Products::new(&cfg, 2, Pool::new(64 << 20, CACHED_N * 5120)?)?;
        let own = Tile::of(op, 9).is_none();
        for rows in if own { [8, 17] } else { [9, 17] } {
            let case = p.case(op, rows, true)?;
            case.check_read()?;
            check(&case, Arm::Production)?;
            check(&case, Arm::Link)?;
            if own {
                assert!(case.call(Arm::Mlx, 0, &[]).is_err());
                continue;
            }
            let tile = TILES[(op as usize + rows / 17) % 3];
            let (product, link) = (Arm::Product(tile), Arm::LinkProduct(tile));
            for arm in [Arm::Mlx, product, link, Arm::Native(TILES[1])] {
                check(&case, arm)?;
            }
            if op == Head {
                check(&case, Arm::Native(Tile::thin()))?;
            }
        }
        Ok(())
    }

    // A test each: with a cold shader cache, one operator's pipelines take a second or more to compile.
    macro_rules! arms_match_exact_products {
        ($($name:ident: $op:ident),*) => {
            $(#[test]
            fn $name() -> Result<()> {
                arms_match($op)
            })*
        };
    }
    arms_match_exact_products!(
        pair_arms: Pair, wq_b_arms: WqB, wo_a_arms: WoA, wo_b_arms: WoB,
        shared_up_arms: SharedUp, shared_down_arms: SharedDown, engram_arms: Engram, head_arms: Head
    );
}
