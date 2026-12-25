//! Multi-query verify attention (`kernels/leo/verify_mq/`, Leo's own kernels derived from oMLX's bq attention,
//! outside the census): the window attention of a ragged verify batch, the R_i query rows of B <= 8 streams, in three
//! dispatches for the whole batch.
//!
//! - `leo_vmq_scores`, grid (nbmax, N): one threadgroup per (key block, query) for all heads, so a block's keys are
//!   decoded once per query (`attn_scores_bq` decodes them once per 8-head group);
//! - `leo_vmq_pv`, grid (heads / 16 · nbmax, N): `attn_pv_bq` with two 8-head groups per threadgroup, so a block's
//!   values are decoded twice per query instead of four times;
//! - the census `o_merge_bq` on its P·V partials, or for the projections on the tensor unit `leo_native_merge`, which
//!   writes wo_a's operand ([`MqAttn::packed_attention`]).
//!
//! Each stream's window block is bound as it is (inputs w0..w7, nothing concatenated); the compressed rows are the
//! batch's joined part. Every rounding point and summation order of the bq kernels is kept: a query's output is bit
//! for bit [`VerifyAttnKernels::window_attention`](crate::kernels::dspark_verify::attn::VerifyAttnKernels::window_attention)
//! of its stream alone, whatever the other streams of the batch.
//!
//! Measured on one Mac (2026-12-05), not adopted: a fused P·V + merge (one threadgroup per (dims, query) through the
//! blocks, the partials kept on chip) was bitwise too but 2.5-6x slower than `attn_pv_bq` + `o_merge_bq`, as was
//! packing all four head groups into one P·V threadgroup (two per threadgroup was the fastest of 1, 2 and 4); the
//! products on the tensor units (bf16 operands, exact; rounding-only) were 11-24% faster than these kernels at N = 30,
//! under the 25% that would have justified giving up bitwise equality.

use anyhow::{Result, anyhow, ensure};
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg, ops};

use crate::kernels::attn::{AttnDims, scalep_value};
use crate::kernels::dspark_verify::attn::{CompressedParts, O_MERGE, key_blocks, o_merge_spec};
use crate::kernels::dspark_verify::native::{NativeProj, Operand};

/// The most streams one call takes (one window input each).
pub(crate) const MAX_STREAMS: usize = 8;
/// i32 per query row of meta: W, C, NW, NC, NB, offs, cmax, nbmax, stream, wbase.
const META: usize = 10;
/// The placeholder inputs' length (inputs under 8 elements are bound in the constant address space).
const DUMMY_LEN: usize = 8;
const SCORES_TPG: u32 = 256;
const PV_TPG: u32 = 1024;
/// 8-head groups per `leo_vmq_pv` threadgroup (`HPT`).
const PV_HEAD_GROUPS: usize = 2;

/// The census bq header (the KV decode), unmodified.
const HEADER: &str = include_str!("../../../../kernels/omlx/headers/decode_kv.h");
const SCORES_SOURCE: &str = include_str!("../../../../kernels/leo/verify_mq/scores.metal");
const PV_SOURCE: &str = include_str!("../../../../kernels/leo/verify_mq/pv.metal");

const SCORES_INPUTS: &[&str] = &[
    "q_all",
    "w0",
    "w1",
    "w2",
    "w3",
    "w4",
    "w5",
    "w6",
    "w7",
    "pooled_all",
    "ci_all",
    "meta_all",
    "scalep",
];
const PV_INPUTS: &[&str] = &[
    "w0",
    "w1",
    "w2",
    "w3",
    "w4",
    "w5",
    "w6",
    "w7",
    "pooled_all",
    "ci_all",
    "meta_all",
    "S_all",
    "BMAX_all",
];

/// One call's inputs the kernels share ([`MqAttn::batch`]): the same for every layer that reads the same parts.
pub(crate) struct MqBatch {
    rows: usize,
    nbmax: usize,
    wins: Vec<Array>,
    pooled: Array,
    ci: Array,
    meta: Array,
    /// o_merge_bq's meta: the first 8 columns.
    merge_meta: Array,
}

/// The kernels and their constants, built once per model.
pub(crate) struct MqAttn {
    dims: AttnDims,
    window: usize,
    scores: MetalKernel,
    pv: MetalKernel,
    o_merge: MetalKernel,
    scalep: Array,
    dummy_u8: Array,
    dummy_i32: Array,
}

fn int(n: usize) -> Result<i32> {
    Ok(i32::try_from(n)?)
}

impl MqAttn {
    /// Whether the kernels take attention of `dims`: 16 or 32 heads (a rank's share of the model's 64 at TP 2 or 4),
    /// head_dim 512 and a RoPE part of whole 32-lane groups.
    pub fn fits(dims: &AttnDims) -> bool {
        dims.heads.is_multiple_of(8 * PV_HEAD_GROUPS)
            && dims.heads <= 32
            && dims.head_dim == 512
            && dims.rope_dim.is_multiple_of(32)
            && dims.rope_dim <= dims.head_dim
    }

    /// `window`: the sliding window (config window_size).
    pub fn new(dims: AttnDims, window: usize) -> Result<Self> {
        let d = &dims;
        ensure!(
            Self::fits(d),
            "the mq attention needs 16 or 32 heads, head_dim 512 and rope_dim a multiple of 32, got {d:?}"
        );
        ensure!(window > 0, "empty window");
        let scalep = Array::from_slice(&[scalep_value(d.head_dim)], &[1]);
        let dummy_u8 = Array::from_slice(&[0u8; DUMMY_LEN], &[int(DUMMY_LEN)?]);
        let dummy_i32 = Array::from_slice(&[0i32; DUMMY_LEN], &[int(DUMMY_LEN)?]);
        leo_mlx::eval(&[&scalep, &dummy_u8, &dummy_i32])?;
        let k = |name, inputs, outputs: &[&str], source| {
            MetalKernel::new(name, inputs, outputs, source, HEADER, true, false)
        };
        Ok(Self {
            dims,
            window,
            scores: k(
                "leo_vmq_scores",
                SCORES_INPUTS,
                &["S_all", "BMAX_all"],
                SCORES_SOURCE,
            )?,
            pv: k("leo_vmq_pv", PV_INPUTS, &["PV_all", "DEN_all"], PV_SOURCE)?,
            o_merge: O_MERGE.build()?,
            scalep,
            dummy_u8,
            dummy_i32,
        })
    }

    /// The window attention of N = q.shape[0] query rows of several streams (modes B and C), as
    /// `VerifyAttnKernels::ragged_attention` takes them: q bf16 [N, heads·head_dim], stream i's R_i rows after the
    /// earlier streams'; `blocks` stream i's window block u8 [1, window + R_i, window_row] (its query j attends rows
    /// j + 1 .. j + window); the compressed part of every query (the streams' parts joined, query r's pooled rows from
    /// its offset) or None; sink f32 [heads]; cos / sin f32 [N, rope_dim / 2] -> act_quant(o) f32 [N, heads·head_dim].
    pub fn attention(
        &self,
        q: &Array,
        blocks: &[&Array],
        parts: Option<&CompressedParts>,
        sink: &Array,
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        let batch = self.batch(blocks, parts)?;
        let (s, bmax) = self.scores(q, &batch)?;
        self.pv_merge(&batch, &s, &bmax, sink, cos, sin)
    }

    /// [`Self::attention`], its act_quant(o) written as wo_a's operand: the bytes of [`NativeProj::pack`] of it.
    #[allow(clippy::too_many_arguments)]
    pub fn packed_attention(
        &self,
        q: &Array,
        blocks: &[&Array],
        parts: Option<&CompressedParts>,
        sink: &Array,
        cos: &Array,
        sin: &Array,
        native: &NativeProj,
    ) -> Result<Operand> {
        let batch = self.batch(blocks, parts)?;
        let (s, bmax) = self.scores(q, &batch)?;
        let (pv, den) = self.pv(&batch, &s, &bmax)?;
        let inputs = [&pv, &den, &bmax, sink, &batch.merge_meta, cos, sin];
        native.merge(inputs, batch.rows, batch.nbmax)
    }

    /// P·V and the merge: `leo_vmq_pv` and the census `o_merge_bq` on the scores' S and BMAX -> act_quant(o) f32
    /// [N, heads·head_dim].
    pub fn pv_merge(
        &self,
        batch: &MqBatch,
        s: &Array,
        bmax: &Array,
        sink: &Array,
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        let d = &self.dims;
        let (n, nbmax) = (batch.rows, batch.nbmax);
        let spec = o_merge_spec(d, n, nbmax)?;
        for (a, (shape, dt), what) in [
            (sink, &spec.inputs[3], "sink"),
            (cos, &spec.inputs[5], "cos"),
            (sin, &spec.inputs[6], "sin"),
        ] {
            ensure!(
                a.shape() == *shape && a.dtype() == *dt,
                "mq attention: {what} is {:?} {:?}, expected {shape:?} {dt:?}",
                a.shape(),
                a.dtype()
            );
        }
        let (pv, den) = self.pv(batch, s, bmax)?;
        let shapes: Vec<&[i32]> = spec.outputs.iter().map(|(s, _)| s.as_slice()).collect();
        let mut out = self.o_merge.call(&KernelCall {
            inputs: &[&pv, &den, bmax, sink, &batch.merge_meta, cos, sin],
            template: &spec.template,
            grid: spec.grid,
            threadgroup: spec.threadgroup,
            out_shapes: &shapes,
            out_dtypes: &[Dtype::F32],
            init_value: None,
        })?;
        let oq = out.pop().ok_or_else(|| anyhow!("o_merge: no output"))?;
        ops::reshape(&oq, &[int(n)?, int(d.heads * d.head_dim)?])
    }

    /// `leo_vmq_pv` on the scores' S and BMAX: the partials P·V f32 [N · heads · nbmax · head_dim] and DEN f32
    /// [N · heads · nbmax].
    fn pv(&self, batch: &MqBatch, s: &Array, bmax: &Array) -> Result<(Array, Array)> {
        let d = &self.dims;
        let (n, nbmax) = (batch.rows, batch.nbmax);
        let blocks = int(n * d.heads * nbmax)?;
        let mut inputs: Vec<&Array> = batch.wins.iter().collect();
        inputs.extend([&batch.pooled, &batch.ci, &batch.meta, s, bmax]);
        let mut pd = self.pv.call(&KernelCall {
            inputs: &inputs,
            template: &[
                ("D", TArg::Int(int(d.head_dim)?)),
                ("H", TArg::Int(int(d.heads)?)),
                ("HPT", TArg::Int(int(PV_HEAD_GROUPS)?)),
            ],
            grid: [
                u32::try_from(nbmax * d.heads / 8 / PV_HEAD_GROUPS)? * PV_TPG,
                u32::try_from(n)?,
                1,
            ],
            threadgroup: [PV_TPG, 1, 1],
            out_shapes: &[&[blocks * int(d.head_dim)?], &[blocks]],
            out_dtypes: &[Dtype::F32, Dtype::F32],
            init_value: None,
        })?;
        let den = pd.pop().ok_or_else(|| anyhow!("mq pv: no DEN"))?;
        let pv = pd.pop().ok_or_else(|| anyhow!("mq pv: no PV"))?;
        Ok((pv, den))
    }

    /// `leo_vmq_scores` of q bf16 [N, heads·head_dim]: S f32 [N · heads · nbmax · 64] and BMAX f32
    /// [N · heads · nbmax], query r's at r · heads · nbmax (· 64) in `attn_scores_bq`'s per-query layout (head-major,
    /// NB_r blocks per head).
    pub fn scores(&self, q: &Array, batch: &MqBatch) -> Result<(Array, Array)> {
        let d = &self.dims;
        let (n, nbmax) = (batch.rows, batch.nbmax);
        let qs = q.shape();
        ensure!(
            q.dtype() == Dtype::BF16 && qs == [int(n)?, int(d.heads * d.head_dim)?],
            "mq attention: q is {:?} {qs:?}, expected bf16 [{n}, {}]",
            q.dtype(),
            d.heads * d.head_dim
        );
        let mut inputs: Vec<&Array> = vec![q];
        inputs.extend(batch.wins.iter());
        inputs.extend([&batch.pooled, &batch.ci, &batch.meta, &self.scalep]);
        let blocks = int(n * d.heads * nbmax)?;
        let mut out = self.scores.call(&KernelCall {
            inputs: &inputs,
            template: &[
                ("D", TArg::Int(int(d.head_dim)?)),
                ("H", TArg::Int(int(d.heads)?)),
            ],
            grid: [u32::try_from(nbmax)? * SCORES_TPG, u32::try_from(n)?, 1],
            threadgroup: [SCORES_TPG, 1, 1],
            out_shapes: &[&[blocks * 64], &[blocks]],
            out_dtypes: &[Dtype::F32, Dtype::F32],
            init_value: None,
        })?;
        let bmax = out.pop().ok_or_else(|| anyhow!("mq scores: no BMAX"))?;
        let s = out.pop().ok_or_else(|| anyhow!("mq scores: no S"))?;
        Ok((s, bmax))
    }

    /// Checks the streams' blocks and the joined part (as [`Self::attention`] takes them) and builds the meta rows.
    pub fn batch(&self, blocks: &[&Array], parts: Option<&CompressedParts>) -> Result<MqBatch> {
        let (d, w) = (&self.dims, self.window);
        ensure!(
            (1..=MAX_STREAMS).contains(&blocks.len()),
            "mq attention: {} streams (1 ..= {MAX_STREAMS})",
            blocks.len()
        );
        let mut rows = Vec::with_capacity(blocks.len());
        for (i, b) in blocks.iter().enumerate() {
            let bs = b.shape();
            ensure!(
                b.dtype() == Dtype::U8
                    && bs.len() == 3
                    && bs[0] == 1
                    && bs[1] > int(w)?
                    && bs[2] == int(d.window_row())?,
                "mq attention: stream {i}'s block is {:?} {bs:?}, expected u8 [1, {w} + R, {}]",
                b.dtype(),
                d.window_row()
            );
            rows.push(bs[1] as usize - w);
        }
        let n: usize = rows.iter().sum();
        let none = vec![0usize; n];
        let (ncs, cs, offs, cmax) = match parts {
            Some(p) => {
                ensure!(
                    p.rows() == n,
                    "mq attention: compressed parts of {} queries for {n}",
                    p.rows()
                );
                let (ncs, cs, offs) = p.layout();
                (ncs, cs, offs, p.indices().shape()[1] as usize)
            }
            None => (&none[..], &none[..], &none[..], 1),
        };
        let nbs: Vec<usize> = cs.iter().map(|&c| key_blocks(w, c)).collect();
        let nbmax = nbs.iter().copied().max().unwrap_or(1);
        let (mut meta, mut merge_meta) = (Vec::with_capacity(n * META), Vec::with_capacity(n * 8));
        let mut r = 0;
        for (i, &ri) in rows.iter().enumerate() {
            for j in 0..ri {
                meta.extend([w, cs[r], w, ncs[r], nbs[r], offs[r], cmax, nbmax, i, j + 1]);
                merge_meta.extend([w, cs[r], w, ncs[r], nbs[r], offs[r], cmax, nbmax]);
                r += 1;
            }
        }
        let meta = meta.into_iter().map(int).collect::<Result<Vec<i32>>>()?;
        let merge_meta = merge_meta
            .into_iter()
            .map(int)
            .collect::<Result<Vec<i32>>>()?;
        let wins = (0..MAX_STREAMS)
            .map(|i| (*blocks.get(i).unwrap_or(&&self.dummy_u8)).clone())
            .collect();
        Ok(MqBatch {
            rows: n,
            nbmax,
            wins,
            pooled: parts
                .and_then(|p| p.pooled())
                .unwrap_or(&self.dummy_u8)
                .clone(),
            ci: parts.map_or(&self.dummy_i32, |p| p.indices()).clone(),
            meta: Array::from_slice(&meta, &[int(n)?, int(META)?]),
            merge_meta: Array::from_slice(&merge_meta, &[int(n)?, 8]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::attn::tests::{REDUCED_TP2, Rng, bf, bf16_array, pooled_rows, window_rows};
    use crate::kernels::dspark_verify::attn::{
        ATTN_SCORES, BqShape, VerifyAttnKernels, Windows, attn_scores_spec,
    };
    use crate::kernels::dspark_verify::native::tests::same_operand;
    use crate::kernels::hc::HcDims;
    use leo_mlx::test::gpu_lock;

    const WINDOW: usize = 128;
    const HC: HcDims = HcDims {
        hc: 4,
        dim: 5120,
        sinkhorn_iters: 20,
        norm_eps: 1e-20,
        hc_eps: 1e-6,
    };

    /// A stream's compressed part: none (a window-only layer), per-token rows (mode B), or one pooled array of n
    /// rows with cs indices per query (mode C).
    #[derive(Clone, Copy, Debug)]
    enum Kind {
        Window,
        PerToken,
        Block(usize, usize),
    }

    /// One stream: its block, its own part (the oracle's input) and each query's pooled rows and indices (the
    /// joined part's input).
    struct Stream {
        rows: usize,
        block: Array,
        parts: Option<CompressedParts>,
        queries: Vec<(Array, Array)>,
    }

    /// Random indices into n rows, with unset (-1) and out-of-range ones.
    fn indices(rng: &mut Rng, count: usize, n: usize) -> Vec<i32> {
        (0..count)
            .map(|_| rng.below(n as u64 + 3) as i32 - 1)
            .collect()
    }

    fn stream(rng: &mut Rng, rows: usize, kind: Kind) -> Stream {
        let d = REDUCED_TP2;
        let prow = d.pooled_row() as i32;
        let (wb, _) = window_rows(rng, &d, WINDOW + rows);
        let block = Array::from_slice(&wb, &[1, (WINDOW + rows) as i32, d.window_row() as i32]);
        let (parts, queries) = match kind {
            Kind::Window => (None, Vec::new()),
            Kind::Block(n, cs) => {
                let (pb, _) = pooled_rows(rng, &d, n);
                let pooled = Array::from_slice(&pb, &[1, n as i32, prow]);
                let ci = indices(rng, rows * cs, n);
                let queries = (0..rows)
                    .map(|j| {
                        let i = Array::from_slice(&ci[j * cs..(j + 1) * cs], &[1, 1, cs as i32]);
                        (pooled.clone(), i)
                    })
                    .collect();
                let ci = Array::from_slice(&ci, &[1, rows as i32, cs as i32]);
                let parts = CompressedParts::block(&pooled, &ci, rows).unwrap();
                (Some(parts), queries)
            }
            Kind::PerToken => {
                let queries: Vec<(Array, Array)> = (0..rows)
                    .map(|j| {
                        let (n, cs) = [(5, 4), (0, 3), (9, 0), (300, 512), (1000, 512), (37, 37)]
                            [(j + rows) % 6];
                        let (pb, _) = pooled_rows(rng, &d, n);
                        let p = Array::from_slice(&pb, &[1, n as i32, prow]);
                        let i = Array::from_slice(&indices(rng, cs, n), &[1, 1, cs as i32]);
                        (p, i)
                    })
                    .collect();
                let per: Vec<(&Array, &Array)> = queries.iter().map(|(p, i)| (p, i)).collect();
                (Some(CompressedParts::per_token(&per).unwrap()), queries)
            }
        };
        Stream {
            rows,
            block,
            parts,
            queries,
        }
    }

    /// The joined compressed part of `streams` (in order): every query's selected rows gathered.
    fn joined(streams: &[&Stream]) -> Option<CompressedParts> {
        let per: Vec<(&Array, &Array)> = streams
            .iter()
            .flat_map(|s| s.queries.iter().map(|(p, i)| (p, i)))
            .collect();
        (!per.is_empty()).then(|| CompressedParts::per_token(&per).unwrap())
    }

    fn bits(a: &Array) -> Vec<u32> {
        a.to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect()
    }

    fn rows_of(a: &Array, start: usize, rows: usize) -> Array {
        let w = a.shape()[1];
        ops::slice(a, &[start as i32, 0], &[(start + rows) as i32, w], &[1, 1]).unwrap()
    }

    /// The batch's q, sink, cos and sin.
    fn inputs(rng: &mut Rng, n: usize) -> (Array, Array, Array, Array) {
        let d = REDUCED_TP2;
        let (hd, half) = (d.heads * d.head_dim, d.rope_dim / 2);
        let q: Vec<f32> = rng.uniforms(n * hd, 0.3).into_iter().map(bf).collect();
        let q = bf16_array(&q, &[n as i32, hd as i32]);
        let sink = Array::from_slice(&rng.uniforms(d.heads, 2.0), &[d.heads as i32]);
        let t = rng.uniforms(n * half, 3.0);
        let cos: Vec<f32> = t.iter().map(|x| x.cos()).collect();
        let sin: Vec<f32> = t.iter().map(|x| x.sin()).collect();
        let cs = [n as i32, half as i32];
        (
            q,
            sink,
            Array::from_slice(&cos, &cs),
            Array::from_slice(&sin, &cs),
        )
    }

    /// attn_scores_bq on one stream's R queries, as `VerifyAttnKernels::window_attention` calls it: per query its
    /// NB, S [heads · NB · 64] and BMAX [heads · NB].
    fn bq_scores(k: &MetalKernel, q: &Array, s: &Stream) -> Vec<(usize, Vec<u32>, Vec<u32>)> {
        let d = REDUCED_TP2;
        let r = s.rows;
        let (ncs, cs, offs, cmax) = match &s.parts {
            Some(p) => {
                let (n, c, o) = p.layout();
                (
                    n.to_vec(),
                    c.to_vec(),
                    o.to_vec(),
                    p.indices().shape()[1] as usize,
                )
            }
            None => (vec![0; r], vec![0; r], vec![0; r], 1),
        };
        let nbs: Vec<usize> = cs.iter().map(|&c| key_blocks(WINDOW, c)).collect();
        let nbmax = *nbs.iter().max().unwrap();
        let meta: Vec<i32> = (0..r)
            .flat_map(|j| [WINDOW, cs[j], WINDOW, ncs[j], nbs[j], offs[j], cmax, nbmax])
            .map(|x| x as i32)
            .collect();
        let meta = Array::from_slice(&meta, &[r as i32, 8]);
        let win = ops::slice(
            &s.block,
            &[0, 1, 0],
            &[1, (WINDOW + r) as i32, d.window_row() as i32],
            &[1, 1, 1],
        )
        .unwrap();
        let dummy_u8 = Array::from_slice(&[0u8; DUMMY_LEN], &[DUMMY_LEN as i32]);
        let dummy_i32 = Array::from_slice(&[0i32; DUMMY_LEN], &[DUMMY_LEN as i32]);
        let pooled = s.parts.as_ref().and_then(|p| p.pooled());
        let ci = s.parts.as_ref().map_or(&dummy_i32, |p| p.indices());
        let wi = ops::arange(0.0, WINDOW as f64, 1.0, Dtype::I32).unwrap();
        let scalep = Array::from_slice(&[scalep_value(d.head_dim)], &[1]);
        let shape = BqShape {
            rows: r,
            window: WINDOW,
            pooled: pooled.map_or(0, |p| p.shape()[0] as usize),
            cmax: if s.parts.is_some() { cmax } else { 0 },
            nbmax,
            windows: Windows::Block,
        };
        let spec = attn_scores_spec(&d, &shape).unwrap();
        let inputs = [
            q,
            &win,
            pooled.unwrap_or(&dummy_u8),
            &wi,
            ci,
            &meta,
            &scalep,
        ];
        let shapes: Vec<&[i32]> = spec.outputs.iter().map(|(s, _)| s.as_slice()).collect();
        let out = k
            .call(&KernelCall {
                inputs: &inputs,
                template: &spec.template,
                grid: spec.grid,
                threadgroup: spec.threadgroup,
                out_shapes: &shapes,
                out_dtypes: &[Dtype::F32, Dtype::F32],
                init_value: None,
            })
            .unwrap();
        let (sv, bv) = (bits(&out[0]), bits(&out[1]));
        let h = d.heads;
        (0..r)
            .map(|j| {
                let nb = nbs[j];
                let s0 = j * h * nbmax * 64;
                let b0 = j * h * nbmax;
                (
                    nb,
                    sv[s0..s0 + h * nb * 64].to_vec(),
                    bv[b0..b0 + h * nb].to_vec(),
                )
            })
            .collect()
    }

    /// The batches: (rows per stream, kind per stream). Pooled arrays of 0, 1, 511, 512 and 1000+ rows; index counts
    /// under and at 512; unset and out-of-range indices throughout.
    fn batches() -> Vec<(Vec<usize>, Vec<Kind>)> {
        use Kind::*;
        vec![
            (vec![1, 6], vec![Block(1000, 512), Block(0, 37)]),
            (
                vec![5, 5, 6],
                vec![PerToken, Block(511, 300), Block(1, 512)],
            ),
            (vec![6, 5, 5, 4, 3, 2], vec![Window; 6]),
            (
                vec![6, 5, 5, 4, 3, 2],
                vec![
                    Block(512, 512),
                    PerToken,
                    Block(1200, 512),
                    Block(700, 511),
                    PerToken,
                    Block(3, 5),
                ],
            ),
            (
                vec![4, 1, 6, 2, 5, 3, 6, 5],
                vec![
                    Block(1000, 512),
                    PerToken,
                    Block(0, 512),
                    Block(1, 1),
                    Block(511, 512),
                    PerToken,
                    Block(2000, 512),
                    Block(40, 0),
                ],
            ),
        ]
    }

    /// Every query's S / BMAX and act_quant(o) equal the bq kernels' on its stream alone (`attn_scores_bq`,
    /// `VerifyAttnKernels::window_attention` with the stream's own part), bit for bit: B = 2, 3, 6, 8 streams of
    /// 1 ..= 6 rows, up to 32 rows, window-only, per-token and block compressed parts.
    #[test]
    fn mq_attention_matches_bq() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let mq = MqAttn::new(d, WINDOW).unwrap();
        let vk = VerifyAttnKernels::new(d, HC, WINDOW).unwrap();
        let bq = ATTN_SCORES.build().unwrap();
        let h = d.heads;
        for (bi, (rows, kinds)) in batches().into_iter().enumerate() {
            let mut rng = Rng(0x5eed_0e00 + bi as u64);
            let streams: Vec<Stream> = rows
                .iter()
                .zip(&kinds)
                .map(|(&r, &k)| stream(&mut rng, r, k))
                .collect();
            let n: usize = rows.iter().sum();
            let (q, sink, cos, sin) = inputs(&mut rng, n);
            let blocks: Vec<&Array> = streams.iter().map(|s| &s.block).collect();
            let parts = joined(&streams.iter().collect::<Vec<_>>());
            let batch = mq.batch(&blocks, parts.as_ref()).unwrap();
            let (s, bmax) = mq.scores(&q, &batch).unwrap();
            let (sv, bv) = (bits(&s), bits(&bmax));
            let oq = mq
                .attention(&q, &blocks, parts.as_ref(), &sink, &cos, &sin)
                .unwrap();
            assert_eq!(oq.shape(), [n as i32, (h * d.head_dim) as i32]);
            let mut start = 0;
            for (i, st) in streams.iter().enumerate() {
                let what = format!("batch {bi} ({kinds:?}) stream {i}");
                let qi = rows_of(&q, start, st.rows);
                for (j, (nb, ws, wb)) in bq_scores(&bq, &qi, st).into_iter().enumerate() {
                    let r = start + j;
                    let s0 = r * h * batch.nbmax * 64;
                    let b0 = r * h * batch.nbmax;
                    assert!(sv[s0..s0 + h * nb * 64] == ws[..], "{what} query {j}: S");
                    assert!(bv[b0..b0 + h * nb] == wb[..], "{what} query {j}: BMAX");
                }
                let want = vk
                    .window_attention(
                        &qi,
                        &st.block,
                        st.parts.as_ref(),
                        &sink,
                        &rows_of(&cos, start, st.rows),
                        &rows_of(&sin, start, st.rows),
                    )
                    .unwrap();
                assert!(
                    bits(&rows_of(&oq, start, st.rows)) == bits(&want),
                    "{what}: oq"
                );
                start += st.rows;
            }
        }
    }

    /// The operand that the packed attention writes has the bytes of a pack of the attention's output, for every kind of
    /// compressed part and up to ten key blocks.
    #[test]
    fn mq_attention_packs_its_output() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let mq = MqAttn::new(d, WINDOW).unwrap();
        let native = NativeProj::new(d).unwrap();
        for (bi, (rows, kinds)) in batches().into_iter().enumerate() {
            let mut rng = Rng(0x5eed_0e30 + bi as u64);
            let streams: Vec<Stream> = (rows.iter().zip(&kinds))
                .map(|(&r, &k)| stream(&mut rng, r, k))
                .collect();
            let (q, sink, cos, sin) = inputs(&mut rng, rows.iter().sum());
            let blocks: Vec<&Array> = streams.iter().map(|s| &s.block).collect();
            let parts = joined(&streams.iter().collect::<Vec<_>>());
            let parts = parts.as_ref();
            let oq = mq.attention(&q, &blocks, parts, &sink, &cos, &sin).unwrap();
            let got = mq
                .packed_attention(&q, &blocks, parts, &sink, &cos, &sin, &native)
                .unwrap();
            let what = format!("batch {bi} ({kinds:?})");
            same_operand(&what, &got, &native.pack(&oq).unwrap());
        }
    }

    /// A row's bits do not depend on the batch: the same streams in another order, each stream with another
    /// neighbour in front of it, and each stream alone give every row the same output.
    #[test]
    fn mq_attention_is_batch_independent() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let mq = MqAttn::new(d, WINDOW).unwrap();
        let (rows, kinds) = batches().pop().unwrap();
        let mut rng = Rng(0x5eed_0e10);
        let streams: Vec<Stream> = rows
            .iter()
            .zip(&kinds)
            .map(|(&r, &k)| stream(&mut rng, r, k))
            .collect();
        let n: usize = rows.iter().sum();
        let (q, sink, cos, sin) = inputs(&mut rng, n);
        let starts: Vec<usize> = rows
            .iter()
            .scan(0, |a, &r| {
                let s = *a;
                *a += r;
                Some(s)
            })
            .collect();
        // the rows of `order`'s streams, in that order -> each stream's output bits
        let run = |order: &[usize]| -> Vec<Vec<u32>> {
            let pick = |a: &Array| {
                let parts: Vec<Array> = order
                    .iter()
                    .map(|&i| rows_of(a, starts[i], rows[i]))
                    .collect();
                ops::concatenate(&parts.iter().collect::<Vec<_>>(), 0).unwrap()
            };
            let blocks: Vec<&Array> = order.iter().map(|&i| &streams[i].block).collect();
            let parts = joined(&order.iter().map(|&i| &streams[i]).collect::<Vec<_>>());
            let oq = mq
                .attention(
                    &pick(&q),
                    &blocks,
                    parts.as_ref(),
                    &sink,
                    &pick(&cos),
                    &pick(&sin),
                )
                .unwrap();
            let mut at = 0;
            order
                .iter()
                .map(|&i| {
                    let b = bits(&rows_of(&oq, at, rows[i]));
                    at += rows[i];
                    b
                })
                .collect()
        };
        let all: Vec<usize> = (0..streams.len()).collect();
        let base = run(&all);
        let rev: Vec<usize> = all.iter().rev().copied().collect();
        for (k, b) in rev.iter().zip(run(&rev)) {
            assert!(b == base[*k], "stream {k}: reversed batch");
        }
        for i in 0..streams.len() {
            let other = (i + 3) % streams.len();
            let got = run(&[other, i]);
            assert!(got[1] == base[i], "stream {i} after stream {other}");
            assert!(got[0] == base[other], "stream {other} before stream {i}");
            assert!(run(&[i])[0] == base[i], "stream {i} alone");
        }
    }

    #[test]
    fn mq_attention_rejects_bad_inputs() {
        let _g = gpu_lock();
        let d = REDUCED_TP2;
        let mq = MqAttn::new(d, WINDOW).unwrap();
        let mut rng = Rng(0x5eed_0e20);
        let s = stream(&mut rng, 3, Kind::Block(10, 4));
        let (q, sink, cos, sin) = inputs(&mut rng, 3);
        let p = s.parts.as_ref();
        assert!(mq.attention(&q, &[&s.block], p, &sink, &cos, &sin).is_ok());
        let (q4, _, cos4, sin4) = inputs(&mut rng, 4);
        assert!(
            mq.attention(&q4, &[&s.block], p, &sink, &cos4, &sin4)
                .is_err(),
            "rows other than the blocks'"
        );
        assert!(
            mq.attention(&q, &[&s.block], p, &sink, &cos4, &sin4)
                .is_err(),
            "cos / sin of other rows"
        );
        assert!(
            mq.attention(&q, &[], p, &sink, &cos, &sin).is_err(),
            "no streams"
        );
        let nine = vec![&s.block; 9];
        assert!(
            mq.attention(&q, &nine, p, &sink, &cos, &sin).is_err(),
            "nine streams"
        );
        let t = stream(&mut rng, 2, Kind::Block(10, 4));
        assert!(
            mq.attention(&q, &[&s.block], t.parts.as_ref(), &sink, &cos, &sin)
                .is_err(),
            "parts of other rows"
        );
    }
}
