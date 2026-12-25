//! Prefill indexer stage: the compressor, the index keys, the index query and the stock selection of
//! `omlx:patches/deepseek_v41/language.py` (`LG`) — `Compressor.__call__` (`LG:228`), the slot-2 part of
//! `Attention.__call__` (`LG:420`–`447`), `Indexer.update_keys` / `__call__` / `select` (`LG:264`–`348`) and
//! `kernels.packed_index_topk` (`K:1219`), on the kernels of `kernels::prefill_attn::index`.
//!
//! Projections follow `quantization.project_quantized` ([`project`]): MXFP8 weights through `gemv.mxfp8_gemv`
//! ([`Mxfp8Gemv`], its kernels on 1, 4 or 5 rows), other modes through `quantized_matmul`.

use anyhow::{Context, Result, ensure};
use leo_mlx::ops::Quantized;
use leo_mlx::tap::stage;
use leo_mlx::{Array, Dtype, KernelCall, MetalKernel, TArg, ops};

use crate::Config;
use crate::cache::LayerCache;
use crate::config::QuantMode;
use crate::decode::rope::{Rope, RopeParams};
use crate::kernels::engram::Fp8Act;
use crate::kernels::ffn::Mx;
use crate::kernels::prefill_attn::attn::{AttnKernels, Pack};
use crate::kernels::prefill_attn::index::{IndexKernels, NAX_BLOCK_ROWS, NAX_MIN_ROWS, TileArgs};
use crate::kernels::prefill_attn::index_int8::{Int8Kernels, Operand};
use crate::kernels::prefill_ffn::Mxfp8Gemv;
use crate::load::{Compressor, Indexer, Proj};

/// `language.py`'s per-chunk `shared` dict: what a source layer leaves for the layers after it in the chunk.
#[derive(Clone, Debug, Default)]
pub(crate) struct Shared {
    /// The compressed KV rows (slot 2 of the last KV source layer).
    pub kv: Option<Array>,
    /// [`Self::kv`] unpacked, bf16 [1, P, 512], from the first tensor-unit attention that reads those rows to the last
    /// layer that does (`PrefillAttn::core_sel`).
    pub unpacked: Option<Array>,
    /// The selected compressed rows of every query row, i32 [1, L, K].
    pub idx: Option<Array>,
    /// The index keys (slot 3 of the last KV source layer).
    pub index_k: Option<Array>,
    /// The candidate source layer's candidate blocks, i32 [1, L, n].
    pub candidates: Option<Array>,
}

impl Shared {
    /// A source layer's rows replace the last one's, unpacked ones included.
    pub(crate) fn set_kv(&mut self, kv: Array) {
        self.kv = Some(kv);
        self.unpacked = None;
    }
}

/// `language.py` `norm`: RMS norm in f32 with one rounding to x's dtype (not MLX's `fast::rms_norm`).
pub(crate) fn norm(x: &Array, w: &Array, eps: f32) -> Result<Array> {
    let f = ops::astype(x, Dtype::F32)?;
    let ms = ops::mean(&ops::multiply(&f, &f)?, &[-1], true)?;
    let r = ops::rsqrt(&ops::add(&ms, &Array::from_slice(&[eps], &[1]))?)?;
    ops::astype(&ops::multiply(&ops::multiply(&f, &r)?, w)?, x.dtype())
}

/// cos and sin, f32 [positions, rd / 2], of `rope` at `positions` (`_rope_table`).
pub(crate) fn rope_table(rope: &Rope, positions: &[usize]) -> (Array, Array) {
    let (cos, sin) = rope.table(positions);
    let shape = [positions.len() as i32, rope.freqs().len() as i32];
    (
        Array::from_slice(&cos, &shape),
        Array::from_slice(&sin, &shape),
    )
}

/// `nn.Linear` without bias: `x @ w.T`.
fn linear(x: &Array, w: &Array) -> Result<Array> {
    ops::matmul(x, &ops::transpose(w, &[1, 0])?)
}

/// `quantization.project_quantized` of an already act-quantized input: MXFP8 through `gemv.mxfp8_gemv`
/// ([`Mxfp8Gemv::project`]: its one-row or 4/5-row kernel where it applies, else `quantized_matmul`), MXFP4
/// through `quantized_matmul`.
pub(crate) fn project(gemv: &Mxfp8Gemv, x: &Array, p: &Proj) -> Result<Array> {
    match p.spec.mode {
        QuantMode::Mxfp8 => {
            ensure!(
                p.spec.group_size == 32,
                "mxfp8 projection with group {}",
                p.spec.group_size
            );
            let m = Mx {
                weight: p.weight.clone(),
                scales: p.scales.clone(),
            };
            gemv.project(x, &m)
        }
        QuantMode::Mxfp4 => {
            let q = Quantized {
                w: &p.weight,
                scales: &p.scales,
                biases: None,
                group_size: p.spec.group_size as i32,
                bits: p.spec.bits as i32,
                mode: "mxfp4",
            };
            ops::quantized_matmul(x, &q, true)
        }
    }
}

/// `a[:, lo:hi]`.
pub(crate) fn rows(a: &Array, lo: i32, hi: i32) -> Result<Array> {
    axis_slice(a, 1, lo, hi)
}

fn axis_slice(a: &Array, axis: usize, lo: i32, hi: i32) -> Result<Array> {
    let s = a.shape();
    let mut start = vec![0; s.len()];
    let mut stop = s.clone();
    start[axis] = lo;
    stop[axis] = hi;
    ops::slice(a, &start, &stop, &vec![1; s.len()])
}

fn scalar(v: f32) -> Array {
    Array::from_slice(&[v], &[1])
}

fn minus_one() -> Array {
    Array::from_slice(&[-1i32], &[1])
}

/// `sort(where(values > -inf, ids, -1))`: how every selection returns its winners.
fn finish(values: &Array, ids: &Array) -> Result<Array> {
    let valid = ops::greater(values, &scalar(f32::NEG_INFINITY))?;
    ops::sort(&ops::where_(&valid, ids, &minus_one())?, -1)
}

/// The positions `range(first // r * r, end // r * r, r)` of the compressed rows that complete in
/// `[first, end)`.
fn pooled_positions(first: i32, end: i32, r: i32) -> Vec<usize> {
    (first / r * r..end / r * r)
        .step_by(r as usize)
        .map(|p| p as usize)
        .collect()
}
/// Prefill `leo_fp4_act` launcher: uses the verbatim decode kernel with up to 512 threads per threadgroup
/// (16 simdgroups; `simd_max` is per 32-lane simdgroup and `d % 32 == 0`, so any multiple of 32 is bit-identical
/// while avoiding `[32, 1, 1]` under-occupancy on large prefill queries).
struct Fp4Act(MetalKernel);

impl Fp4Act {
    fn new() -> Result<Self> {
        Ok(Self(crate::kernels::index::FP4_ACT.build()?))
    }

    fn call(&self, x: &Array) -> Result<Array> {
        let shape = x.shape();
        let d = *shape.last().unwrap_or(&0);
        ensure!(d > 0 && d % 32 == 0, "fp4 act: {shape:?} (whole 32-groups)");
        let n = u32::try_from(shape.iter().product::<i32>())?;
        let tg = if n.is_multiple_of(512) {
            512
        } else if n.is_multiple_of(256) {
            256
        } else {
            32
        };
        let dtype = x.dtype();
        let mut out = self.0.call(&KernelCall {
            inputs: &[x],
            template: &[("T", TArg::Dtype(dtype))],
            grid: [n, 1, 1],
            threadgroup: [tg, 1, 1],
            out_shapes: &[shape.as_slice()],
            out_dtypes: &[dtype],
            init_value: None,
        })?;
        Ok(out.swap_remove(0))
    }
}
/// The stock selection's bounds (`K._RADIX_MIN_KEYS`, the tile kernel's 2048-block limit).
pub(crate) const RADIX_MIN_KEYS: i32 = 4096;
pub(crate) const MAX_BLOCKS: i32 = 2048;
/// Radix groups submitted and not yet drained (the reference prefill schedule's `NAX_GROUP_WINDOW`).
const RADIX_WINDOW: usize = 2;

/// Stock's radix query group at `visible` keys: `min(1024, max(1, 2^26 / (4 · visible)))` rows (fp32 scores of
/// one group <= 64 MiB).
pub(crate) fn radix_group(visible: i32) -> i32 {
    1024.min(1.max((64 << 20) / (4 * visible.max(1))))
}

/// How many of a chunk's last rows the native scorer takes on the radix branch: stock's last [`radix_group`] when it
/// has fewer than [`NAX_MIN_ROWS`] rows. The NAX scorer rounds the head sum differently, so this may not depend on how
/// the rows are grouped or split.
///
/// Stock scores every row natively where the groups themselves have fewer rows, from 262,145 visible keys on: its 64 MiB
/// of fp32 scores bound the group there, not the scorer. Leo has its own groups ([`nax_group`]) and leaves no row to
/// the native scorer past that.
pub(crate) fn native_rows(rows: i32, visible: i32) -> i32 {
    let group = radix_group(visible);
    let last = rows % group;
    if group >= NAX_MIN_ROWS && last < NAX_MIN_ROWS {
        last
    } else {
        0
    }
}

/// The rows the NAX scorer takes at once on the radix branch: those of 64 MiB of bf16 scores, rounded up to whole
/// blocks, and at most 1024. That is at most a quarter more up to 262,144 keys, and less than twice as much up to
/// 2^20 (64 rows at 1,016,800 keys: 130 MB). A row's NAX scores do not depend on the rows beside it.
pub(crate) fn nax_group(visible: i32) -> i32 {
    let rows = 1.max((64 << 20) / (2 * visible.max(1)));
    let blocks = (rows + NAX_BLOCK_ROWS - 1) / NAX_BLOCK_ROWS;
    1024.min(blocks * NAX_BLOCK_ROWS)
}

/// The indexer stage: its kernels, the compressed RoPE and the index configuration.
pub(crate) struct IndexStage {
    k: IndexKernels,
    /// The NAX scorer of the radix branch.
    int8: Int8Kernels,
    fp4_act: Fp4Act,
    /// `mxfp8_gemv`'s kernels, for every MXFP8 [`project`] of the attention half (the indexer's and the attention's).
    pub(crate) gemv: Mxfp8Gemv,
    /// RoPE of the compressed rows, index keys and index queries (`compress_rope_theta`, YaRN).
    rope: Rope,
    eps: f32,
    heads: i32,
    head_dim: i32,
    topk: i32,
    candidate_source: Option<usize>,
    candidate_blocks: i32,
    block_size: i32,
    /// `index_head_dim^-0.5 * index_n_heads^-0.5`.
    weight_scale: f32,
}

impl IndexStage {
    pub(crate) fn new(cfg: &Config) -> Result<Self> {
        let t = &cfg.text_config;
        let rope = Rope::new(RopeParams {
            dim: t.qk_rope_head_dim,
            base: t.compress_rope_theta,
            original_seq_len: t.rope_scaling.original_max_position_embeddings,
            factor: t.rope_scaling.factor as f32,
            beta_fast: t.rope_scaling.beta_fast,
            beta_slow: t.rope_scaling.beta_slow,
        });
        let (heads, head_dim) = (t.index_n_heads, t.index_head_dim);
        Ok(Self {
            k: IndexKernels::new()?,
            int8: Int8Kernels::new()?,
            fp4_act: Fp4Act::new()?,
            gemv: Mxfp8Gemv::new()?,
            rope,
            eps: cfg.norm_eps(),
            heads: heads as i32,
            head_dim: head_dim as i32,
            topk: t.index_topk as i32,
            candidate_source: cfg.candidate_source_layer(),
            candidate_blocks: t.candidate_topk_blocks as i32,
            block_size: t.candidate_block_size as i32,
            weight_scale: ((head_dim as f64).powf(-0.5) * (heads as f64).powf(-0.5)) as f32,
        })
    }

    /// `Compressor.__call__` (`LG:228`) on x bf16 [1, L, dim] at `start`, then the slot-2 part of
    /// `Attention.__call__` (`LG:427`–`447`): writes the pending rows (slots 4, 5; ratio > 1), appends the
    /// emitted rows (compressed RoPE, fp4 packed) to slot 2 and sets `sh.kv`. Returns the latent bf16
    /// [1, n, head_dim], or None when no row completes.
    pub(crate) fn compress(
        &self,
        ak: &AttnKernels,
        w: &Compressor,
        x: &Array,
        lc: &mut LayerCache,
        sh: &mut Shared,
        start: i32,
    ) -> Result<Option<Array>> {
        let r = w.ratio as i32;
        ensure!(r >= 1 && start >= 0, "compress: ratio {r} start {start}");
        let length = x.shape()[1];
        let latent = if r == 1 {
            Some(norm(&linear(x, &w.wkv)?, &w.norm, self.eps)?)
        } else {
            let (wkv, wgate) = (
                w.wkv32.as_ref().context("compressor without wkv32")?,
                w.wgate32.as_ref().context("compressor without wgate32")?,
            );
            let xf = ops::astype(x, Dtype::F32)?;
            let mut kv = linear(&xf, wkv)?;
            let mut gate = linear(&xf, wgate)?;
            let rem = start % r;
            if rem > 0 {
                ensure!(
                    lc.pend_kv.shape()[1] >= rem && lc.pend_gate.shape()[1] >= rem,
                    "compress at {start}: {:?} pending rows, ratio {r}",
                    lc.pend_kv.shape()
                );
                kv = ops::concatenate(&[&rows(&lc.pend_kv, 0, rem)?, &kv], 1)?;
                gate = ops::concatenate(&[&rows(&lc.pend_gate, 0, rem)?, &gate], 1)?;
            }
            let n = kv.shape()[1];
            let cutoff = n / r * r;
            lc.pend_kv = rows(&kv, cutoff, n)?;
            lc.pend_gate = rows(&gate, cutoff, n)?;
            if cutoff == 0 {
                None
            } else {
                let d = kv.shape()[2];
                let kv = ops::reshape(&rows(&kv, 0, cutoff)?, &[1, -1, r, d])?;
                let gate = ops::reshape(&rows(&gate, 0, cutoff)?, &[1, -1, r, d])?;
                let weights = ops::softmax(&gate, &[2], false)?;
                let pooled = ops::sum(&ops::multiply(&kv, &weights)?, &[2], false)?;
                Some(norm(&ops::astype(&pooled, x.dtype())?, &w.norm, self.eps)?)
            }
        };
        let first = start / r;
        match &latent {
            None => sh.set_kv(rows(lc.kv.view(), 0, first)?),
            Some(lat) => {
                let pos = pooled_positions(start, start + length, r);
                ensure!(
                    pos.len() as i32 == lat.shape()[1],
                    "compress: {} positions for {:?}",
                    pos.len(),
                    lat.shape()
                );
                let (cos, sin) = rope_table(&self.rope, &pos);
                let rotated = ak.rope(lat, &cos, &sin, false, false)?;
                let packed = ak.pack(&rotated, Pack::Compressed)?;
                stage("compress", &[&packed])?;
                sh.set_kv(lc.kv.append(&packed, first)?);
            }
        }
        Ok(latent)
    }

    /// `Indexer.update_keys` (`LG:264`) of a KV source layer (a no-op elsewhere): the index keys of the latent
    /// rows (k_norm(wk(latent)), compressed RoPE, fp4 packed) appended to slot 3; `sh.index_k` = slot 3.
    #[allow(clippy::too_many_arguments, reason = "Indexer.update_keys' arguments")]
    pub(crate) fn update_keys(
        &self,
        ak: &AttnKernels,
        w: &Indexer,
        latent: Option<&Array>,
        lc: &mut LayerCache,
        sh: &mut Shared,
        start: i32,
        end: i32,
        ratio: i32,
    ) -> Result<()> {
        let (Some(wk), Some(k_norm)) = (&w.wk, &w.k_norm) else {
            return Ok(());
        };
        ensure!(ratio >= 1, "update_keys: ratio {ratio}");
        let first = start / ratio;
        match latent {
            None if lc.index_k.rows() != first => lc.index_k.truncate(first)?,
            None => {}
            Some(lat) => {
                let pos = pooled_positions(start, end, ratio);
                ensure!(
                    pos.len() as i32 == lat.shape()[1],
                    "update_keys: {} positions for {:?}",
                    pos.len(),
                    lat.shape()
                );
                let key = norm(&linear(lat, wk)?, k_norm, self.eps)?;
                let (cos, sin) = rope_table(&self.rope, &pos);
                let rotated = ak.rope(&key, &cos, &sin, false, false)?;
                let packed = ak.pack(&rotated, Pack::Index)?;
                stage("index_keys", &[&packed])?;
                lc.index_k.append(&packed, first)?;
            }
        }
        sh.index_k = Some(lc.index_k.view().clone());
        Ok(())
    }

    /// `Indexer.__call__`'s query (`LG:340`–`347`) of x bf16 [1, L, dim] and qr bf16 [1, L, q_lora] at
    /// `start`: q bf16 [1, L, heads, head_dim] (wq_b, compressed RoPE, fp4 round trip) and the head weights
    /// f32 [1, L, heads] (`bf16(weights_proj(x) * scale)`).
    pub(crate) fn query(
        &self,
        ak: &AttnKernels,
        act: &Fp8Act,
        w: &Indexer,
        x: &Array,
        qr: &Array,
        start: i32,
    ) -> Result<(Array, Array)> {
        let length = x.shape()[1];
        let q = project(&self.gemv, &act.call(qr)?, &w.wq_b)?;
        let q = ops::reshape(&q, &[1, length, self.heads, self.head_dim])?;
        let pos: Vec<usize> = (start..start + length).map(|p| p as usize).collect();
        let (cos, sin) = rope_table(&self.rope, &pos);
        let q = self.fp4_act.call(&ak.rope(&q, &cos, &sin, false, false)?)?;
        let weights = ops::multiply(&linear(x, &w.weights_proj)?, &scalar(self.weight_scale))?;
        let weights = ops::astype(&ops::astype(&weights, x.dtype())?, Dtype::F32)?;
        stage("index_query", &[&q, &weights])?;
        Ok((q, weights))
    }

    /// `Indexer.select` (`LG:302`, stock: no split): the selected compressed rows i32 [1, L, K] of the query
    /// rows q / weights (row i at position `q_start + i`). Layers up to the candidate source layer scan every
    /// visible key (`packed_index_topk`; the candidate source layer also stores `sh.candidates`); later layers
    /// score the candidate rows only.
    pub(crate) fn select(
        &self,
        layer: usize,
        q: &Array,
        weights: &Array,
        sh: &mut Shared,
        q_start: i32,
        ratio: i32,
    ) -> Result<Array> {
        let keys = sh
            .index_k
            .clone()
            .context("select before any index keys of the chunk")?;
        if self.candidate_source.is_none_or(|cs| layer <= cs) {
            let source = self.candidate_source == Some(layer);
            let block_count = if source { self.candidate_blocks } else { 0 };
            let (ids, blocks) =
                self.topk(q, &keys, weights, q_start, ratio, self.topk, block_count)?;
            if source {
                sh.candidates = Some(blocks);
            }
            return Ok(ids);
        }
        let blocks = sh
            .candidates
            .as_ref()
            .context("candidate layer before the candidate source layer")?;
        self.candidate_select(q, &keys, weights, q_start, ratio, blocks)
    }

    /// `Indexer.candidate_rows`: key ids [1, L, n · block] of candidate blocks [1, L, n] (-1 stays -1).
    fn candidate_rows(&self, blocks: &Array) -> Result<Array> {
        let s = blocks.shape();
        let bs = self.block_size;
        let ex = ops::expand_dims(blocks, &[-1])?;
        let ids = ops::add(
            &ops::multiply(&ex, &Array::from_slice(&[bs], &[1]))?,
            &ops::arange(0.0, f64::from(bs), 1.0, Dtype::I32)?,
        )?;
        let ok = ops::greater_equal(&ex, &Array::from_slice(&[0i32], &[1]))?;
        ops::reshape(
            &ops::where_(&ok, &ids, &minus_one())?,
            &[1, s[1], s[2] * bs],
        )
    }

    /// `Indexer.select`'s candidate branch (`LG:324`–`335`).
    fn candidate_select(
        &self,
        q: &Array,
        keys: &Array,
        weights: &Array,
        start: i32,
        ratio: i32,
        blocks: &Array,
    ) -> Result<Array> {
        let cand = self.candidate_rows(blocks)?;
        let scores = self
            .k
            .scores(q, keys, weights, start, ratio, Some(&cand), 0)?;
        stage("index_scores", &[&scores])?;
        let count = self.topk.min(cand.shape()[2]);
        // `blocks` comes from layer 20's `finish()` sorted ascending with `-1`s first, so `cand`'s valid entries
        // are strictly ascending and `cand < 0` entries have score `-inf`. Emitting winners in ascending column
        // order via `index_select` is therefore bit-identical to `argsort` + gather + `sort`.
        let ids = self.k.index_select(&scores, count, Some(&cand))?;
        stage("index_select", &[&ids])?;
        Ok(ids)
    }

    /// `K.packed_index_topk`: `(ids [1, L, count'], blocks [1, L, block_count'])` of the query rows from `start`
    /// over every visible key; the radix path when stock takes it, else the tiled scan.
    #[allow(clippy::too_many_arguments, reason = "K.packed_index_topk's arguments")]
    pub(crate) fn topk(
        &self,
        q: &Array,
        keys: &Array,
        weights: &Array,
        start: i32,
        ratio: i32,
        count: i32,
        block_count: i32,
    ) -> Result<(Array, Array)> {
        let bs = self.block_size;
        let rows_n = q.shape()[1];
        let width = keys.shape()[1];
        let count = count.min(width);
        let visible = width.min((start + rows_n) / ratio);
        let bc = if block_count > 0 {
            block_count.min((width + bs - 1) / bs)
        } else {
            0
        };
        if rows_n > 8
            && count > 0
            && bc <= MAX_BLOCKS
            && visible >= RADIX_MIN_KEYS.max(count).max(bc * bs)
        {
            return self.radix(
                q,
                &rows(keys, 0, visible)?,
                weights,
                start,
                ratio,
                count,
                bc,
                rows_n - native_rows(rows_n, visible),
            );
        }
        self.scan(q, keys, weights, start, ratio, count, bc)
    }

    /// `K._radix_index_topk` over `keys`, the visible keys: the first `nax` rows on the int8 NAX scorer, which reads keys and
    /// queries prepared once, in groups of [`nax_group`] rows, the others on the native scorer in stock's ([`native_rows`]
    /// says which). Scores are stored as bf16, which they are already rounded to; `index_select` picks the keys from them,
    /// and the blocks from their maxima. The reference prefill schedule: [`RADIX_WINDOW`] groups submitted before the oldest is
    /// drained, and none drained at the end (stock drains each group before submitting the next and the last before
    /// returning, which blocks the host inside the half's build; the prefill's own evals drain the rest). Stock's bits where
    /// it scores the first `nax` rows on its NAX scorer.
    #[allow(clippy::too_many_arguments, reason = "K._radix_index_topk's arguments")]
    pub(crate) fn radix(
        &self,
        q: &Array,
        keys: &Array,
        weights: &Array,
        start: i32,
        ratio: i32,
        count: i32,
        block_count: i32,
        nax: i32,
    ) -> Result<(Array, Array)> {
        let (rows_n, visible) = (q.shape()[1], keys.shape()[1]);
        ensure!((0..=rows_n).contains(&nax), "{nax} of {rows_n} NAX rows");
        // The scores of fp32 queries are not rounded to bf16.
        ensure!(
            q.dtype() == Dtype::BF16,
            "radix selection of {:?} queries, expected bf16",
            q.dtype()
        );
        // What the NAX scorer reads, made once for all groups.
        let prepared = if nax > 0 {
            let k = self.int8.keys(keys, self.k.unpack_keys(keys)?)?;
            let q = self.int8.queries(&rows(q, 0, nax)?)?;
            stage(
                "index_unpack",
                &[&k.values, &k.int8, &k.scales, &q.int8, &q.scales],
            )?;
            Some((q, k))
        } else {
            None
        };
        let (mut ids, mut blocks) = (vec![], vec![]);
        let mut pending: std::collections::VecDeque<(Array, Array)> = Default::default();
        let groups = |lo: i32, hi: i32, group: i32| {
            (lo..hi)
                .step_by(group as usize)
                .map(move |b| (b, (b + group).min(hi)))
        };
        for (b, e) in
            groups(0, nax, nax_group(visible)).chain(groups(nax, rows_n, radix_group(visible)))
        {
            let (qg, wg) = (rows(q, b, e)?, rows(weights, b, e)?);
            let scores = match &prepared {
                Some((q, k)) if b < nax => {
                    let q = Operand {
                        values: qg,
                        int8: rows(&q.int8, b, e)?,
                        scales: rows(&q.scales, b, e)?,
                    };
                    self.int8.scores(&q, k, &wg, start + b, ratio)?
                }
                _ => {
                    let s = self
                        .k
                        .native_scores(&qg, keys, &wg, start + b, ratio, None, 0)?;
                    ops::astype(&s, Dtype::BF16)?
                }
            };
            stage("index_scores", &[&scores])?;
            let sel = self.k.index_select(&scores, count, None)?;
            let bl = if block_count > 0 {
                let max = self
                    .k
                    .block_max(&scores, self.block_size, start + b, ratio)?;
                self.k.index_select(&max, block_count, None)?
            } else {
                ops::zeros(&[1, e - b, 0], Dtype::I32)?
            };
            if pending.len() >= RADIX_WINDOW
                && let Some((a, c)) = pending.pop_front()
            {
                leo_mlx::eval(&[&a, &c])?;
            }
            stage("index_select", &[&sel, &bl])?;
            leo_mlx::async_eval(&[&sel, &bl])?;
            pending.push_back((sel.clone(), bl.clone()));
            ids.push(sel);
            blocks.push(bl);
        }
        Ok((cat(&ids)?, cat(&blocks)?))
    }

    fn blocks(&self, first: i32, start: i32, ratio: i32) -> TileArgs {
        TileArgs {
            offset: first / self.block_size,
            block_size: self.block_size,
            force_latest: true,
            start,
            ratio,
        }
    }

    /// The tiled scan of `K.packed_index_topk` (`K:1276`–`1345`): query chunks of
    /// `min(512, max(16, 2^20 / width))` rows, key chunks of `min(262144 (524288 for one row), 2^20 / rows)`
    /// (rounded to the block size), per key chunk the scores, the tile top-k merged into the running winners,
    /// the block maxima likewise; a chunk of at most 8 rows in one tile takes `index_select`. Batches are
    /// submitted as stock does (one in flight).
    #[allow(clippy::too_many_arguments)]
    fn scan(
        &self,
        q: &Array,
        keys: &Array,
        weights: &Array,
        start: i32,
        ratio: i32,
        count: i32,
        bc: i32,
    ) -> Result<(Array, Array)> {
        let bs = self.block_size;
        let rows_n = q.shape()[1];
        let width = keys.shape()[1];
        let qcs = 512.min(16.max((1 << 20) / width.max(1)));
        let mut chunk =
            (if rows_n == 1 { 524_288 } else { 262_144 }).min((1 << 20) / rows_n.min(qcs).max(1));
        if bc > 0 {
            chunk = bs.max(chunk / bs * bs);
        }
        let single_tile = rows_n <= qcs && width.min((start + rows_n) / ratio) <= chunk;
        let batch_chunks = if rows_n == 1 { 1 } else { 2 };
        let (mut ids, mut blocks) = (vec![], vec![]);
        let mut pending: Vec<Array> = vec![];
        for b in (0..rows_n).step_by(qcs as usize) {
            let e = (b + qcs).min(rows_n);
            let n = e - b;
            let init = |c: i32| -> Result<(Array, Array)> {
                Ok((
                    ops::full(&[1, n, c], f64::NEG_INFINITY, Dtype::F32)?,
                    ops::full(&[1, n, c], f64::from(i32::MAX), Dtype::I32)?,
                ))
            };
            let mut running = Some(init(count)?);
            let mut bl = init(bc)?;
            let mut selected = None;
            let (qg, wg) = (rows(q, b, e)?, rows(weights, b, e)?);
            let vis = width.min((start + e) / ratio);
            for first in (0..vis).step_by(chunk as usize) {
                let stop = (first + chunk).min(vis);
                let scores = self.k.scores(
                    &qg,
                    &rows(keys, first, stop)?,
                    &wg,
                    start + b,
                    ratio,
                    None,
                    first,
                )?;
                stage("index_scores", &[&scores])?;
                if single_tile && rows_n <= 8 {
                    running = None;
                    selected = Some(self.k.index_select(&scores, count, None)?);
                } else {
                    let (v, i) = self.k.tile_topk(&scores, count, &TileArgs::keys(first))?;
                    let r = running.take().context("running winners")?;
                    running = Some(if first == 0 && v.shape()[2] == count {
                        (v, i)
                    } else {
                        self.k.merge_topk((&r.0, &r.1), (&v, &i), count)?
                    });
                }
                if bc > 0 {
                    let (v, i) =
                        self.k
                            .tile_topk(&scores, bc, &self.blocks(first, start + b, ratio))?;
                    bl = if first == 0 && v.shape()[2] == bc {
                        (v, i)
                    } else {
                        self.k.merge_topk((&bl.0, &bl.1), (&v, &i), bc)?
                    };
                }
                if !single_tile && (stop == vis || (first / chunk + 1) % batch_chunks == 0) {
                    let refs: Vec<&Array> = pending.iter().collect();
                    leo_mlx::eval(&refs)?;
                    pending = running
                        .iter()
                        .flat_map(|r| [r.0.clone(), r.1.clone()])
                        .collect();
                    pending.extend([bl.0.clone(), bl.1.clone()]);
                    let refs: Vec<&Array> = pending.iter().collect();
                    stage("index_select", &refs)?;
                    leo_mlx::async_eval(&refs)?;
                }
            }
            ids.push(match (selected, running) {
                (Some(s), _) => s,
                (None, Some(r)) => finish(&r.0, &r.1)?,
                (None, None) => unreachable!("running is replaced only by a selection"),
            });
            blocks.push(finish(&bl.0, &bl.1)?);
        }
        let refs: Vec<&Array> = pending.iter().collect();
        leo_mlx::eval(&refs)?;
        Ok((cat(&ids)?, cat(&blocks)?))
    }
}

/// The selection's row groups joined.
fn cat(parts: &[Array]) -> Result<Array> {
    let refs: Vec<&Array> = parts.iter().collect();
    let all = ops::concatenate(&refs, 1)?;
    stage("index_select", &[&all])?;
    Ok(all)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::cache::{Cache, Grown};
    use crate::kernels::prefill_attn::index::tests::Radix;
    use crate::kernels::prefill_attn::oracle;
    use crate::load::LayerWeights;
    use serde_json::Value;
    use std::collections::HashMap;

    fn reduced() -> (Config, crate::fixtures::Weights) {
        let dir = leo_paths::reduced_model();
        let cfg =
            Config::from_dir(&dir).unwrap_or_else(|e| panic!("config {}: {e}", dir.display()));
        let w = crate::fixtures::Weights::reduced().unwrap();
        (cfg, w)
    }

    /// One sub-step's comparison: (label, differing elements, elements, max |Δ|).
    type Row = (String, usize, usize, f64);

    fn check(rows: &mut Vec<Row>, what: String, got: &Array, want: &Array) {
        let d = oracle::diff(&what, got, want);
        rows.push((what, d.differ, d.elems, d.max_abs));
    }

    /// Every compressor / indexer sub-step the prefill attention oracle recorded (unfused reference decode, reduced model, rank 1), rerun from
    /// its recorded inputs: s1–s3 layers 2, 8, 14, 20 (KV sources) and 24 (candidates), the long run's chunks of
    /// 4095, 301, 5, 4 and 1 rows (start 0 … 4405, compressor remainder, slots grown from the recorded ones):
    /// the compressor's latent, the pending rows (slots 4, 5), the compressed rows (slot 2, `shared.kv`), the
    /// index keys (slot 3, `shared.index_k`), the index query and weights, the selected ids and candidate
    /// blocks. Every comparison is byte-equal, including the index query of the 5-, 4- and 1-row chunks (`wq_b` on
    /// `mxfp8_gemv`, as stock).
    #[test]
    fn oracle_sub_steps() {
        let _gpu = leo_mlx::test::gpu_lock();
        let (cfg, fw) = reduced();
        let ix = IndexStage::new(&cfg).unwrap();
        let ak = AttnKernels::new().unwrap();
        let act = Fp8Act::new().unwrap();
        let size = oracle::index()["tp_size"].as_u64().unwrap() as usize;
        let mut weights: HashMap<usize, LayerWeights> = HashMap::new();
        let mut rows: Vec<Row> = vec![];
        for e in oracle::entries() {
            if !(e["kv_source"] == true || e["index_source"] == true) {
                continue;
            }
            let t = oracle::load(e);
            let label = oracle::label(e);
            let int = |v: &Value| v.as_i64().unwrap() as i32;
            let (layer, start, n) = (int(&e["layer"]) as usize, int(&e["start"]), int(&e["rows"]));
            let ratio = int(&e["compress_ratio"]);
            let lw = weights
                .entry(layer)
                .or_insert_with(|| LayerWeights::load(&fw, &cfg, layer, size).unwrap());
            let aw = &lw.attn;
            let get = |k: &str| t.get(k).unwrap_or_else(|| panic!("{label}: no {k}"));
            let opt = |k: &str| t.get(k).cloned();
            // the layer's cache before the chunk: fresh, or the recorded slots
            let mut lc = Cache::new(&cfg).layers[layer].clone();
            if let Some(s) = opt("attn.in.slot2") {
                lc.kv = Grown::new(s);
            }
            if let Some(s) = opt("attn.in.slot3") {
                lc.index_k = Grown::new(s);
            }
            if let Some(s) = opt("attn.in.slot4") {
                lc.pend_kv = s;
            }
            if let Some(s) = opt("attn.in.slot5") {
                lc.pend_gate = s;
            }
            let mut sh = Shared {
                kv: opt("attn.in.shared.kv"),
                idx: opt("attn.in.shared.idx"),
                index_k: opt("attn.in.shared.index_k"),
                candidates: opt("attn.in.shared.candidates"),
                ..Shared::default()
            };
            let x = get("attn.in.x");
            let mut latent = None;
            if let Some(cw) = &aw.compressor {
                latent = ix.compress(&ak, cw, x, &mut lc, &mut sh, start).unwrap();
                match (&latent, opt("compressor.out.latent")) {
                    (Some(l), Some(w)) => check(&mut rows, format!("{label} latent"), l, &w),
                    (None, None) => {}
                    (Some(_), None) if e["kind"] != "full" => {} // light entries record no latent
                    (l, w) => panic!(
                        "{label}: latent {:?} vs recorded {:?}",
                        l.as_ref().map(Array::shape),
                        w.map(|w| w.shape())
                    ),
                }
                for (slot, got) in [
                    (2, lc.kv.view().clone()),
                    (4, lc.pend_kv.clone()),
                    (5, lc.pend_gate.clone()),
                ] {
                    if let Some(w) = opt(&format!("attn.out.slot{slot}")) {
                        check(&mut rows, format!("{label} slot{slot}"), &got, &w);
                    }
                }
            }
            if let Some(iw) = &aw.indexer {
                ix.update_keys(
                    &ak,
                    iw,
                    latent.as_ref(),
                    &mut lc,
                    &mut sh,
                    start,
                    start + n,
                    ratio,
                )
                .unwrap();
                if aw.compressor.is_some() {
                    check(
                        &mut rows,
                        format!("{label} slot3"),
                        lc.index_k.view(),
                        get("attn.out.slot3"),
                    );
                }
                for (k, got) in [("kv", &sh.kv), ("index_k", &sh.index_k)] {
                    if let Some(w) = opt(&format!("attn.out.shared.{k}")) {
                        check(
                            &mut rows,
                            format!("{label} shared.{k}"),
                            got.as_ref().expect("shared"),
                            &w,
                        );
                    }
                }
                let Some(qr) = opt("attn.local.qr") else {
                    continue; // a light entry: no indexer intermediates recorded
                };
                let (q, w) = ix.query(&ak, &act, iw, x, &qr, start).unwrap();
                check(
                    &mut rows,
                    format!("{label} index q"),
                    &q,
                    get("indexer.local.q"),
                );
                check(
                    &mut rows,
                    format!("{label} index weights"),
                    &w,
                    get("indexer.local.weights"),
                );
                // the selection on the recorded query (the sub-step on its own)
                let rq = get("indexer.local.q");
                let rw = get("indexer.local.weights");
                let ids = ix.select(layer, rq, rw, &mut sh, start, ratio).unwrap();
                check(
                    &mut rows,
                    format!("{label} idx"),
                    &ids,
                    get("indexer.out.idx"),
                );
                if let Some(w) = opt("attn.out.shared.candidates") {
                    let got = sh.candidates.as_ref().expect("candidates");
                    check(&mut rows, format!("{label} candidates"), got, &w);
                }
            }
        }
        let bad: Vec<&Row> = rows.iter().filter(|r| r.1 != 0).collect();
        for (what, differ, elems, max_abs) in &bad {
            eprintln!("MISMATCH {what}: {differ} of {elems} differ, max |d| {max_abs}");
        }
        eprintln!(
            "{} sub-step comparisons, {} byte-equal",
            rows.len(),
            rows.len() - bad.len()
        );
        assert!(
            bad.is_empty(),
            "{} of {} sub-steps differ",
            bad.len(),
            rows.len()
        );
        assert!(rows.len() > 150, "only {} comparisons", rows.len());
    }

    fn entry(file: &str) -> (HashMap<String, Array>, i32) {
        let e = oracle::entries()
            .iter()
            .find(|e| e["file"] == file)
            .unwrap_or_else(|| panic!("no {file} in the bundle"));
        (oracle::load(e), e["start"].as_i64().unwrap() as i32)
    }

    fn sl(a: &Array, lo: i32, hi: i32) -> Array {
        rows(a, lo, hi).unwrap()
    }

    /// `K._radix_index_topk` as stock groups it: [`radix_group`] rows from the chunk's first, stock's choice of the
    /// scorer for each group, the radix top-k and the tile top-k of the block maxima.
    #[allow(clippy::too_many_arguments, reason = "K._radix_index_topk's arguments")]
    pub(crate) fn stock_radix(
        ix: &IndexStage,
        q: &Array,
        keys: &Array,
        w: &Array,
        start: i32,
        ratio: i32,
        count: i32,
        block_count: i32,
    ) -> (Array, Array) {
        let group = radix_group(keys.shape()[1]);
        let k = &ix.k;
        by_groups(
            ix,
            q,
            w,
            start,
            ratio,
            count,
            block_count,
            group,
            |q, w, start| k.scores(q, keys, w, start, ratio, None, 0),
        )
    }

    /// [`stock_radix`] with every row on stock's own NAX scorer, whatever the groups.
    #[allow(clippy::too_many_arguments, reason = "K._radix_index_topk's arguments")]
    pub(crate) fn nax_radix(
        ix: &IndexStage,
        q: &Array,
        keys: &Array,
        w: &Array,
        start: i32,
        ratio: i32,
        count: i32,
        block_count: i32,
    ) -> (Array, Array) {
        let k = &ix.k;
        let unpacked = k.unpack_keys(keys).unwrap();
        by_groups(
            ix,
            q,
            w,
            start,
            ratio,
            count,
            block_count,
            64,
            |q, w, start| k.nax_scores(q, &unpacked, w, start, ratio, 0),
        )
    }

    /// Stock's selection from the fp32 scores that `scores` makes of `group` rows (queries, weights, first position).
    #[allow(clippy::too_many_arguments, reason = "K._radix_index_topk's arguments")]
    fn by_groups(
        ix: &IndexStage,
        q: &Array,
        w: &Array,
        start: i32,
        ratio: i32,
        count: i32,
        block_count: i32,
        group: i32,
        scores: impl Fn(&Array, &Array, i32) -> Result<Array>,
    ) -> (Array, Array) {
        let radix = Radix::new();
        let n = q.shape()[1];
        let (mut ids, mut blocks) = (vec![], vec![]);
        for b in (0..n).step_by(group as usize) {
            let e = (b + group).min(n);
            let scores = scores(&sl(q, b, e), &sl(w, b, e), start + b).unwrap();
            ids.push(radix.select(&scores, count));
            let t = ix.blocks(0, start + b, ratio);
            let (v, i) = ix.k.tile_topk(&scores, block_count, &t).unwrap();
            blocks.push(finish(&v, &i).unwrap());
            leo_mlx::eval(&[&ids[ids.len() - 1], &blocks[blocks.len() - 1]]).unwrap();
        }
        (cat(&ids).unwrap(), cat(&blocks).unwrap())
    }

    #[test]
    fn row_groups() {
        // (visible keys, stock's group, the NAX scorer's)
        for (visible, stock, nax) in [
            (4096, 1024, 1024),
            (16_384, 1024, 1024),
            (16_385, 1023, 1024),
            (68_608, 244, 512),
            (131_072, 128, 256),
            (135_168, 124, 256),
            (208_896, 80, 160),
            (262_143, 64, 128),
            (262_144, 64, 128),
            // Past it stock's groups are too short for its NAX scorer; Leo's stay whole blocks.
            (262_145, 63, 128),
            (300_000, 55, 128),
            (524_288, 32, 64),
            (1_016_800, 16, 64),
            (1_048_576, 16, 32),
            (1 << 27, 1, 32),
        ] {
            assert_eq!((radix_group(visible), nax_group(visible)), (stock, nax));
        }
    }

    /// The row-range property the split selection (the reference prefill schedule, variant c) relies on: selecting the rows [a, L) with the
    /// query start `start + a` (a a multiple of stock's query chunk) gives the full selection's rows [a, L), on
    /// a scan layer with candidate blocks (long chunk 0 and 1, layer 20) and a ratio-2 layer (long chunk 0,
    /// layer 2).
    #[test]
    fn select_row_ranges() {
        let _gpu = leo_mlx::test::gpu_lock();
        let (cfg, _) = reduced();
        let ix = IndexStage::new(&cfg).unwrap();
        for (file, layer, ratio, a) in [
            ("long/c0/L20.safetensors", 20, 1, 2048),
            ("long/c1/L20.safetensors", 20, 1, 238),
            ("long/c0/L02.safetensors", 2, 2, 1024),
        ] {
            let (t, start) = entry(file);
            let (q, w) = (&t["indexer.local.q"], &t["indexer.local.weights"]);
            let n = q.shape()[1];
            let shared = || Shared {
                index_k: Some(t["attn.out.shared.index_k"].clone()),
                ..Shared::default()
            };
            let mut full = shared();
            let ids = ix.select(layer, q, w, &mut full, start, ratio).unwrap();
            let mut part = shared();
            let tail = ix
                .select(
                    layer,
                    &sl(q, a, n),
                    &sl(w, a, n),
                    &mut part,
                    start + a,
                    ratio,
                )
                .unwrap();
            oracle::assert_same(&format!("{file} ids [{a}, {n})"), &tail, &sl(&ids, a, n));
            if let (Some(f), Some(p)) = (&full.candidates, &part.candidates) {
                oracle::assert_same(&format!("{file} blocks [{a}, {n})"), p, &sl(f, a, n));
            }
        }
    }

    /// The radix selection with its NAX rows as an argument, on long chunk 1, layer 20 (4396 visible keys; stock scans
    /// it, scoring the first 238 rows on the NAX scorer and the last 63 natively): 238 NAX rows score the rows the
    /// same way and reproduce the recorded ids and candidate blocks of every row.
    #[test]
    fn radix_rows() {
        let _gpu = leo_mlx::test::gpu_lock();
        let (cfg, _) = reduced();
        let ix = IndexStage::new(&cfg).unwrap();
        let (t, start) = entry("long/c1/L20.safetensors");
        let (q, w, keys) = (
            &t["indexer.local.q"],
            &t["indexer.local.weights"],
            &t["attn.out.shared.index_k"],
        );
        let (want, want_blocks) = (&t["indexer.out.idx"], &t["attn.out.shared.candidates"]);
        let blocks = want_blocks.shape()[2];
        let (ids, bl) = ix.radix(q, keys, w, start, 1, 512, blocks, 238).unwrap();
        oracle::assert_same("radix, 238 NAX rows: ids", &ids, want);
        oracle::assert_same("radix, 238 NAX rows: blocks", &bl, want_blocks);
        let wide = ops::astype(q, Dtype::F32).unwrap();
        assert!(ix.radix(&wide, keys, w, start, 1, 512, blocks, 0).is_err());
    }

    /// `topk` taking the radix branch itself: long chunk 1, layer 20's first 238 query rows without candidate
    /// blocks see min(4396, 4095 + 238) = 4333 >= 4096 keys, so stock's radix condition holds; one group
    /// (min(1024, 2^26 / (4 · 4333)) = 1024 rows) on the NAX scorer, as the recorded scan scored these rows:
    /// the ids equal the recorded rows [0, 238).
    #[test]
    fn topk_takes_radix() {
        let _gpu = leo_mlx::test::gpu_lock();
        let (cfg, _) = reduced();
        let ix = IndexStage::new(&cfg).unwrap();
        let (t, start) = entry("long/c1/L20.safetensors");
        let (q, w, keys) = (
            &t["indexer.local.q"],
            &t["indexer.local.weights"],
            &t["attn.out.shared.index_k"],
        );
        let n = 238;
        let visible = keys.shape()[1].min(start + n);
        assert!(
            visible >= RADIX_MIN_KEYS,
            "{visible} visible keys: not the radix branch"
        );
        let (ids, blocks) = ix
            .topk(&sl(q, 0, n), keys, &sl(w, 0, n), start, 1, 512, 0)
            .unwrap();
        assert_eq!(blocks.shape(), vec![1, n, 0]);
        oracle::assert_same(
            "topk (radix) rows [0, 238)",
            &ids,
            &sl(&t["indexer.out.idx"], 0, n),
        );
    }

    /// Reference unfused `quantization._quantize_activation(x, bits=4)`: fp4 (E2M1) values with one E8M0 scale
    /// per 32, round trip in x's dtype.
    fn quantize_fp4_unfused(x: &Array) -> Result<Array> {
        let shape = x.shape();
        let d = *shape.last().context("fp4 act-quant of a scalar")?;
        ensure!(d % 32 == 0, "fp4 act-quant of {shape:?}");
        let mut gshape = shape[..shape.len() - 1].to_vec();
        gshape.extend([d / 32, 32]);
        let grouped = ops::reshape(&ops::astype(x, Dtype::F32)?, &gshape)?;
        let limit = 6.0f32;
        let amax = ops::maximum(
            &ops::max(&ops::abs(&grouped)?, &[-1], true)?,
            &scalar(limit * 2f32.powi(-126)),
        )?;
        let bits32 = ops::view(
            &ops::multiply(&amax, &scalar((1.0f64 / 6.0) as f32))?,
            Dtype::U32,
        )?;
        let u = |v: u32| Array::from_slice(&[v], &[1]);
        let exp_bits = ops::astype(
            &ops::bitwise_and(&ops::right_shift(&bits32, &u(23))?, &u(0xFF))?,
            Dtype::I32,
        )?;
        let round_up = ops::astype(
            &ops::not_equal(&ops::bitwise_and(&bits32, &u(0x7F_FFFF))?, &u(0))?,
            Dtype::I32,
        )?;
        let exponent = ops::add(
            &ops::subtract(&exp_bits, &Array::from_slice(&[127i32], &[1]))?,
            &round_up,
        )?;
        let scale = ops::view(
            &ops::left_shift(
                &ops::astype(
                    &ops::add(&exponent, &Array::from_slice(&[127i32], &[1]))?,
                    Dtype::U32,
                )?,
                &u(23),
            )?,
            Dtype::F32,
        )?;
        let scaled = ops::clip(
            &ops::divide(&grouped, &scale)?,
            Some(&scalar(-limit)),
            Some(&scalar(limit)),
        )?;
        let a = ops::abs(&scaled)?;
        let mut q = ops::zeros(&a.shape(), Dtype::F32)?;
        for (threshold, value, inclusive) in [
            (0.25f32, 0.5f32, false),
            (0.75, 1.0, true),
            (1.25, 1.5, false),
            (1.75, 2.0, true),
            (2.5, 3.0, false),
            (3.5, 4.0, true),
            (5.0, 6.0, false),
        ] {
            let t = scalar(threshold);
            let hit = if inclusive {
                ops::greater_equal(&a, &t)?
            } else {
                ops::greater(&a, &t)?
            };
            q = ops::where_(&hit, &scalar(value), &q)?;
        }
        let quantized = ops::multiply(&ops::sign(&scaled)?, &q)?;
        ops::astype(
            &ops::reshape(&ops::multiply(&quantized, &scale)?, &shape)?,
            x.dtype(),
        )
    }

    fn candidate_select_argsort(scores: &Array, cand: &Array, count: i32) -> Result<Array> {
        let order = ops::argsort(&ops::negative(scores)?, -1)?;
        let order = ops::astype(&axis_slice(&order, 2, 0, count)?, Dtype::I32)?;
        let valid = ops::greater(
            &ops::take_along_axis(scores, &order, -1)?,
            &scalar(f32::NEG_INFINITY),
        )?;
        let idx = ops::take_along_axis(cand, &order, -1)?;
        ops::sort(&ops::where_(&valid, &idx, &minus_one())?, -1)
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn f32(&mut self) -> f32 {
            ((self.next() >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[test]
    fn quantize_fp4_fused_bit_exact() {
        let _gpu = leo_mlx::test::gpu_lock();
        let fp4 = Fp4Act::new().unwrap();
        let (l, h, d) = (64usize, 32usize, 128usize);
        let n = l * h * d;
        let mut r = Rng(42);
        let mut vals = vec![0f32; n];
        for (g, group) in vals.chunks_mut(32).enumerate() {
            match g {
                // Exact E2M1 thresholds (with max = 6.0 so scale = 1.0)
                0 => {
                    let special = [
                        6.0, -6.0, 5.0, -5.0, 3.5, -3.5, 2.5, -2.5, 1.75, -1.75, 1.25, -1.25, 0.75,
                        -0.75, 0.25, -0.25, 0.1, -0.1, 0.0, -0.0, 0.2501, -0.2501, 0.7499, -0.7499,
                        1.2501, -1.2501, 1.7499, -1.7499, 2.5001, -2.5001, 3.4999, 5.0001,
                    ];
                    group.copy_from_slice(&special);
                }
                // All zeros (mix of +0.0 and -0.0)
                1 => {
                    for (i, v) in group.iter_mut().enumerate() {
                        *v = if i % 2 == 0 { 0.0 } else { -0.0 };
                    }
                }
                // Tiny subnormals (hits amax floor 6.0 * 2^-126)
                2 => {
                    for (i, v) in group.iter_mut().enumerate() {
                        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                        *v = s * f32::from_bits((i as u32) + 1);
                    }
                }
                // Near-floor normal values
                3 => {
                    for (i, v) in group.iter_mut().enumerate() {
                        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                        *v = s * 2f32.powi(-126) * (i as f32);
                    }
                }
                // Negative tiny values that quantize to -0.0
                4 => {
                    group[0] = 6.0;
                    for v in &mut group[1..] {
                        *v = -0.1;
                    }
                }
                // Random values across wide dynamic ranges
                _ => {
                    let scale = 2f32.powi((r.below(25) as i32) - 12);
                    for v in group.iter_mut() {
                        *v = r.f32() * scale;
                    }
                }
            }
        }
        let x = ops::astype(
            &Array::from_slice(&vals, &[1, l as i32, h as i32, d as i32]),
            Dtype::BF16,
        )
        .unwrap();
        let want = quantize_fp4_unfused(&x).unwrap();
        let got = fp4.call(&x).unwrap();
        oracle::assert_same("quantize_fp4 fused vs unfused [1,64,32,128]", &got, &want);

        // Also cover the tg=32 fallback (numel not a multiple of 256/512) on the threshold group.
        let small =
            ops::astype(&Array::from_slice(&vals[..32], &[1, 1, 1, 32]), Dtype::BF16).unwrap();
        let want_small = quantize_fp4_unfused(&small).unwrap();
        let got_small = fp4.call(&small).unwrap();
        oracle::assert_same(
            "quantize_fp4 fused vs unfused [1,1,1,32]",
            &got_small,
            &want_small,
        );
    }

    #[test]
    fn candidate_select_matches_argsort() {
        let _gpu = leo_mlx::test::gpu_lock();
        let k = IndexKernels::new().unwrap();
        let mut r = Rng(123);

        // Build test cases covering:
        // - M <= 512 (count == n)
        // - M = 4096 with ties (-0.0/+0.0, >2048 equal entries hitting radix 4-pass fallback), -inf rows, cand == -1
        // - M = 16384 with random scores and heavy ties
        let cases: &[(usize, usize, i32, &str)] = &[
            (16, 256, 256, "m256_count_eq_n"),
            (16, 512, 512, "m512_count_eq_n"),
            (16, 4096, 512, "m4096_edge_ties"),
            (12, 16384, 512, "m16384_mixed"),
        ];

        for &(rows_n, m, count, name) in cases {
            let mut scores_v = vec![0f32; rows_n * m];
            let mut cand_v = vec![0i32; rows_n * m];
            for row in 0..rows_n {
                // Sorted ascending candidates with leading -1s (matching candidate_rows(blocks))
                let invalid_prefix = if row % 4 == 0 {
                    m / 3
                } else if row % 4 == 1 {
                    m
                } else {
                    0
                };
                for col in 0..m {
                    cand_v[row * m + col] = if col < invalid_prefix {
                        -1
                    } else {
                        (col - invalid_prefix) as i32 * 2 + (row as i32 % 3)
                    };
                }
                let srow = &mut scores_v[row * m..(row + 1) * m];
                match row % 6 {
                    // All -inf
                    0 => srow.fill(f32::NEG_INFINITY),
                    // > 2048 equal entries (hits radix_topk 4-pass fallback!) + mix of -0.0/+0.0
                    1 => {
                        for (col, v) in srow.iter_mut().enumerate() {
                            *v = if col < invalid_prefix {
                                f32::NEG_INFINITY
                            } else if col % 2 == 0 {
                                0.0
                            } else {
                                -0.0
                            };
                        }
                    }
                    // Heavy ties (few discrete levels + -0.0/+0.0 + -inf)
                    2 => {
                        for (col, v) in srow.iter_mut().enumerate() {
                            *v = if col < invalid_prefix || r.below(10) == 0 {
                                f32::NEG_INFINITY
                            } else {
                                match r.below(5) {
                                    0 => -0.0,
                                    1 => 0.0,
                                    2 => 1.5,
                                    3 => -2.25,
                                    _ => 3.0,
                                }
                            };
                        }
                    }
                    // Few valid entries (< count), rest -inf
                    3 => {
                        srow.fill(f32::NEG_INFINITY);
                        for v in &mut srow[invalid_prefix..(invalid_prefix + 17).min(m)] {
                            *v = r.f32() * 10.0;
                        }
                    }
                    // All tied at a negative finite value (>2048 ties)
                    4 => {
                        for (col, v) in srow.iter_mut().enumerate() {
                            *v = if col < invalid_prefix {
                                f32::NEG_INFINITY
                            } else {
                                -0.125
                            };
                        }
                    }
                    // Random continuous scores
                    _ => {
                        for (col, v) in srow.iter_mut().enumerate() {
                            *v = if col < invalid_prefix {
                                f32::NEG_INFINITY
                            } else {
                                r.f32() * 100.0
                            };
                        }
                    }
                }
            }
            let scores = Array::from_slice(&scores_v, &[1, rows_n as i32, m as i32]);
            let cand = Array::from_slice(&cand_v, &[1, rows_n as i32, m as i32]);
            let want = candidate_select_argsort(&scores, &cand, count).unwrap();
            let got = k.index_select(&scores, count, Some(&cand)).unwrap();
            oracle::assert_same(&format!("{name} index_select"), &got, &want);
        }
    }
}
