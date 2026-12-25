//! Prefill attention half: `Attention.__call__` of oMLX (`language.py:385-496`) for one chunk of a layer, on this
//! rank's heads. The half starts on the residual streams in [`PrefillAttn::start`] (`super::turn`).
//!
//! - [`PrefillAttn::core`]: the attention on the half's normed input: input projections, q/kv norms and RoPE, the
//!   window KV (slot 1), the compressor and indexer (`super::index`, slots 2–5 and the chunk's `Shared`), the sparse
//!   attention, the inverse RoPE + act-quant, the grouped `wo_a` einsum and `wo_b`; returns this rank's partial;
//! - [`PrefillAttn::half_sum`]: core → `comm.all_sum`.
//!
//! Projections are stock's `project_quantized` ([`super::index::project`]): MXFP8 weights on `gemv.mxfp8_gemv`'s
//! kernels for 1, 4 or 5 rows. The attention is stock's choice ([`AttnKernels::attention`]): the tensor-unit
//! kernel, `fused_mma_attention` (short chunks over ≥ 512 slots) or `_fused_attention`. The projections' fp8
//! activation and the norms of the projected q and kv run on Leo's own kernels ([`RoundKernel`], [`NormKernel`]), with
//! stock's bits.
//!
//! Every dimension comes from `Config` and the rank count `size` (heads and output groups per rank); nothing else
//! depends on the rank.

use anyhow::{Result, ensure};
use leo_mlx::tap::stage;
use leo_mlx::{Array, Dtype, ops};
use leo_tp::Collective;

use super::index::{IndexStage, Shared, project, rope_table, rows};
use crate::cache::LayerCache;
use crate::config::Config;
use crate::decode::rope::{Rope, RopeParams};
use crate::kernels::engram::Fp8Act;
use crate::kernels::prefill_attn::attn::{
    AttnKernels, HEAD_DIM, NAX_HEADS_PER_GROUP, NAX_MIN_ROWS, POOLED_WIDTH, Pack, WINDOW_WIDTH,
};
use crate::kernels::prefill_attn::hc::{HC, HcDims, HcKernels, MIX};
use crate::kernels::prefill_attn::norm::NormKernel;
use crate::kernels::prefill_attn::round::RoundKernel;
use crate::kernels::prefill_attn::turn::{HalfInput, TurnKernels, Update};
use crate::load::AttnWeights;

/// The indexer's selection as `core` makes it, with [`IndexStage::select`]'s arguments and result: (layer, index
/// query, index weights, the chunk's shared state, query start, compress ratio) -> the selected ids i32 [1, L, K].
pub(crate) type Select<'a> =
    dyn FnMut(usize, &Array, &Array, &mut Shared, i32, i32) -> Result<Array> + 'a;

/// What a chunk does to the global rows (compressed KV and index keys). `P` is the restored prefix's end: a hit's
/// restored rows `[0, P)` are read, never written. The window KV and the queries always take the whole chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Globals {
    /// Appends all the chunk's rows after the cache's.
    Ordinary,
    /// A replay chunk, inside `[0, P)`: appends nothing.
    ReadOnly(i32),
    /// The chunk from `P - window` past `P`: appends its rows from `P` on.
    Crossing(i32),
}

/// The attention half's kernels and RoPE tables, built once per model.
pub(crate) struct PrefillAttn {
    pub(crate) hc: HcKernels,
    pub(crate) turn: TurnKernels,
    pub(crate) ak: AttnKernels,
    /// The index query's activation ([`IndexStage::query`]).
    act: Fp8Act,
    /// The activation of a half's input outside the turn's kernels, of q and of wo_a's output.
    pub(crate) round: RoundKernel,
    pub(crate) norm: NormKernel,
    pub(crate) ix: IndexStage,
    /// RoPE of ratio-0 layers (`rope_theta`, no YaRN) and of compressed layers (`compress_rope_theta`, YaRN).
    rope: Rope,
    crope: Rope,
    pub(crate) hcd: HcDims,
}

/// The RoPE variant of plain (`compressed` false) or compressed layers (`language.py` `rope`'s params).
pub(crate) fn rope_params(cfg: &Config, compressed: bool) -> RopeParams {
    let t = &cfg.text_config;
    let s = &t.rope_scaling;
    RopeParams {
        dim: cfg.rope_head_dim(),
        base: if compressed {
            t.compress_rope_theta
        } else {
            t.rope_theta
        },
        original_seq_len: if compressed {
            s.original_max_position_embeddings
        } else {
            0
        },
        factor: s.factor as f32,
        beta_fast: s.beta_fast,
        beta_slow: s.beta_slow,
    }
}

/// `Attention.__call__`'s local window indices (`language.py:408-414`): for each query row i (position
/// start + i) the rows of `kv` (old_len old rows, then the chunk's) it attends to, −1 where none. `[L, W]` row-major
/// with W = min(L, window) when start is 0, else window.
pub(crate) fn window_idx(start: i32, rows: i32, window: i32, old_len: i32) -> (Vec<i32>, i32) {
    let w = if start == 0 { rows.min(window) } else { window };
    let lo = (start - old_len).max(0);
    let mut v = Vec::with_capacity((rows * w) as usize);
    for i in 0..rows {
        let p = start + i;
        let first = if start == 0 {
            (p - window + 1).max(0)
        } else {
            p - window + 1
        };
        for j in 0..w {
            let local = first + j;
            v.push(if local >= lo && local <= p {
                local - (start - old_len)
            } else {
                -1
            });
        }
    }
    (v, w)
}

impl PrefillAttn {
    /// The state, with the turn, rounding, norm and tensor-unit attention kernels compiled ([`Self::warm`]).
    pub(crate) fn new(cfg: &Config) -> Result<Self> {
        let a = Self {
            hc: HcKernels::new()?,
            turn: TurnKernels::new()?,
            ak: AttnKernels::new()?,
            act: Fp8Act::new()?,
            round: RoundKernel::new()?,
            norm: NormKernel::new()?,
            ix: IndexStage::new(cfg)?,
            rope: Rope::new(rope_params(cfg, false)),
            crope: Rope::new(rope_params(cfg, true)),
            hcd: HcDims {
                hc: cfg.hc_mult() as i32,
                norm_eps: cfg.norm_eps(),
                hc_eps: cfg.text_config.hc_eps as f32,
                sinkhorn_iters: cfg.text_config.hc_sinkhorn_iters as i32,
            },
        };
        let t0 = std::time::Instant::now();
        a.warm(cfg)?;
        tracing::info!(
            ms = t0.elapsed().as_millis() as u64,
            "prefill attention: turn, rounding, norm and attention kernels compiled"
        );
        Ok(a)
    }

    /// Runs each pipeline of these kernels that the two halves use once on a few zeros, so MLX compiles them at load
    /// and not in the first prompt: the turn between two halves with its norm for the halves that read x and the
    /// others, the rounding in both layouts, the norm at both widths, and the attention with and without compressed
    /// rows. The last two are different pipelines: MLX binds an input of fewer than 8 values as `constant`, and the
    /// window-only call's slot list is a placeholder of one.
    fn warm(&self, cfg: &Config) -> Result<()> {
        let bf16 = |shape: &[i32]| ops::zeros(shape, Dtype::BF16);
        let group = bf16(&[1, 1, 1, 32])?;
        let mut out = vec![self.round.call(&group)?, self.round.group_major(&group)?];
        for d in [cfg.text_config.q_lora_rank as i32, HEAD_DIM] {
            let y = self
                .norm
                .call(&bf16(&[1, d])?, &bf16(&[d])?, self.hcd.norm_eps)?;
            out.push(y);
        }
        let (rows, dim, eps) = (2, cfg.dim() as i32, self.hcd.norm_eps);
        let f32 = |shape: &[i32]| ops::zeros(shape, Dtype::F32);
        let t = self.turn.project(
            Update {
                sum: &bf16(&[1, rows, dim])?,
                h: &bf16(&[1, rows, HC, dim])?,
                post: &f32(&[1, rows, HC])?,
                comb: &f32(&[1, rows, HC, HC])?,
            },
            &f32(&[1, rows, HC])?,
            &f32(&[MIX, HC * dim])?,
            eps,
        )?;
        for keep_x in [false, true] {
            out.push(self.turn.norm(&t.mix, &bf16(&[dim])?, eps, keep_x)?.a);
        }
        out.push(t.next);
        let (l, h) = (NAX_MIN_ROWS, NAX_HEADS_PER_GROUP);
        let table = ops::zeros(&[l, cfg.rope_head_dim() as i32 / 2], Dtype::F32)?;
        for slots in [0, 1] {
            out.push(self.ak.nax_attention(
                &bf16(&[1, l, h, HEAD_DIM])?,
                &table,
                &table,
                &ops::zeros(&[1, l, WINDOW_WIDTH], Dtype::U8)?,
                &ops::zeros(&[1, slots, POOLED_WIDTH], Dtype::U8)?,
                &mut None,
                &ops::zeros(&[1, l, slots], Dtype::I32)?,
                &ops::zeros(&[h], Dtype::F32)?,
                1.0,
                0,
                1,
                cfg.window() as i32,
            )?);
        }
        leo_mlx::eval(&out.iter().collect::<Vec<_>>())
    }

    /// `Attention.__call__` with the stock selection (the tests' reference; the pipeline calls [`Self::half_sum`]) on
    /// the normed input x bf16 [1, L, dim] at position `start` for a rank of `size`: updates slots 1–5 of
    /// `lc` and the chunk's `sh`, returns this rank's partial bf16 [1, L, dim] (before the rank sum).
    #[allow(
        clippy::too_many_arguments,
        reason = "the stage's inputs (language.py's arguments)"
    )]
    #[cfg(test)]
    pub(crate) fn core(
        &self,
        cfg: &Config,
        w: &AttnWeights,
        layer: usize,
        x: &Array,
        lc: &mut LayerCache,
        sh: &mut Shared,
        start: i32,
        size: usize,
    ) -> Result<Array> {
        self.core_with(cfg, w, layer, x, lc, sh, start, size, &mut |_, _| {})
    }

    /// [`Self::core`], handing each intermediate to `tap` under its `attn.local.*` name of the oracle bundle, and the
    /// projected q before its RoPE, which is not in the bundle, as `wq_b`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the stage's inputs (language.py's arguments)"
    )]
    #[cfg(test)]
    pub(crate) fn core_with(
        &self,
        cfg: &Config,
        w: &AttnWeights,
        layer: usize,
        x: &Array,
        lc: &mut LayerCache,
        sh: &mut Shared,
        start: i32,
        size: usize,
        tap: &mut dyn FnMut(&'static str, &Array),
    ) -> Result<Array> {
        let ix = &self.ix;
        let input = super::turn::round_input(&self.round, x.clone(), true)?;
        self.core_sel(
            cfg,
            w,
            layer,
            &input,
            lc,
            sh,
            start,
            Globals::Ordinary,
            size,
            &mut |l, q, iw, sh, s, r| ix.select(l, q, iw, sh, s, r),
            tap,
        )
    }

    /// [`Self::core_with`] with the indexer's selection made by `select` instead of [`IndexStage::select`]
    /// (the split selection); `select` must return what `IndexStage::select` would, bit for bit.
    /// `globals` says which of the chunk's rows are appended to the global state; SWA always advances from `start`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the stage's inputs (language.py's arguments)"
    )]
    pub(crate) fn core_sel(
        &self,
        cfg: &Config,
        w: &AttnWeights,
        layer: usize,
        input: &HalfInput,
        lc: &mut LayerCache,
        sh: &mut Shared,
        start: i32,
        globals: Globals,
        size: usize,
        select: &mut Select<'_>,
        tap: &mut dyn FnMut(&'static str, &Array),
    ) -> Result<Array> {
        let xq = &input.a;
        let xs = xq.shape();
        ensure!(
            xs.len() == 3 && xs[0] == 1 && xs[2] == cfg.dim() as i32 && xq.dtype() == Dtype::BF16,
            "attention input {xs:?} {:?}",
            xq.dtype()
        );
        let end = start + xs[1];
        let l = xs[1];
        let ratio = cfg.compress_ratio(layer);
        let (heads, hd) = (cfg.heads_local(size) as i32, cfg.head_dim() as i32);
        let window = cfg.window() as i32;
        let eps = cfg.norm_eps();
        let positions: Vec<usize> = (start..start + l).map(|p| p as usize).collect();
        // (whether the chunk may do this, the restored prefix it reads)
        let (valid, restored) = match globals {
            Globals::Ordinary => (true, None),
            Globals::ReadOnly(p) => (start < p && end <= p, Some(p)),
            Globals::Crossing(p) => (start == p - window && end > p, Some(p)),
        };
        ensure!(
            start >= 0 && valid,
            "invalid chunk [{start}, {end}): {globals:?}"
        );
        if let Some(prefix) = restored
            && ratio > 0
            && w.compressor.is_some()
        {
            let r = ratio as i32;
            ensure!(
                lc.offset == prefix
                    && prefix % r == 0
                    && lc.kv.rows() == prefix / r
                    && lc.index_k.rows() == prefix / r
                    && lc.pend_kv.shape()[1] == 0
                    && lc.pend_gate.shape()[1] == 0,
                "layer {layer}: invalid restored global cache at {prefix} (ratio {r})"
            );
        }

        // input projections: wq_a and wkv read the same rounded input
        let query = project(&self.ix.gemv, xq, &w.wq_a)?;
        let kv_input = project(&self.ix.gemv, xq, &w.wkv)?;
        stage("wq_a_wkv", &[&query, &kv_input])?;
        tap("query", &query);
        tap("kv_input", &kv_input);
        let qr = self.norm.call(&query, &w.q_norm, eps)?;
        stage("norm_q", &[&qr])?;
        tap("qr", &qr);
        let (cos, sin) = rope_table(if ratio > 0 { &self.crope } else { &self.rope }, &positions);
        let q = project(&self.ix.gemv, &self.round.call(&qr)?, &w.wq_b)?;
        let q = ops::reshape(&q, &[1, l, heads, hd])?;
        stage("wq_b", &[&q])?;
        tap("wq_b", &q);
        let kvn = self.norm.call(&kv_input, &w.kv_norm, eps)?;
        stage("norm_kv", &[&kvn])?;
        let rotated = self.ak.rope(&kvn, &cos, &sin, false, false)?;
        let new = self.ak.pack(&rotated, Pack::Window)?;
        tap("new", &new);

        // window KV: up to `window` old rows, then the chunk's; slot 1 keeps the last `window`
        let old_rows = lc.window.shape()[1];
        let old_len = start.min(window).min(old_rows);
        let kv = if old_len > 0 {
            ops::concatenate(&[&rows(&lc.window, 0, old_len)?, &new], 1)?
        } else {
            new
        };
        stage("window_kv", &[&kv])?;
        tap("kv", &kv);
        let kv_rows = kv.shape()[1];
        lc.window = rows(&kv, (kv_rows - window).max(0), kv_rows)?;
        let (wi, wn) = window_idx(start, l, window, old_len);
        let wi = Array::from_slice(&wi, &[1, l, wn]);
        tap("window_idx", &wi);

        // compressed KV and the indexer's selection (shared by the layers after a source layer)
        let empty = ops::zeros(&[1, 0, POOLED_WIDTH], Dtype::U8)?;
        let no_ids = ops::zeros(&[1, l, 0], Dtype::I32)?;
        let (pooled, ci) = if ratio > 0 {
            let r = ratio as i32;
            if let Some(c) = &w.compressor {
                if let Globals::ReadOnly(_) = globals {
                    // Match the extent a cold source publishes at this chunk end. Causal masks still
                    // limit each query, but the extent also controls selection and attention dispatch.
                    // These views leave the restored buffers and empty pending slots untouched.
                    sh.set_kv(rows(lc.kv.view(), 0, end / r)?);
                    sh.index_k = Some(rows(lc.index_k.view(), 0, end / r)?);
                } else {
                    // The rows to append, and the position of the first.
                    let x = input.x()?;
                    let (new, at) = match globals {
                        Globals::Crossing(prefix) => (rows(x, prefix - start, l)?, prefix),
                        _ => (x.clone(), start),
                    };
                    let latent = self.ix.compress(&self.ak, c, &new, lc, sh, at)?;
                    if let Some(ix) = &w.indexer {
                        self.ix
                            .update_keys(&self.ak, ix, latent.as_ref(), lc, sh, at, end, r)?;
                    }
                }
            }
            if let Some(ix) = &w.indexer {
                // Replay and suffix queries both use absolute positions; selection masks future global keys.
                let x = input.x()?;
                let (iq, iw) = self.ix.query(&self.ak, &self.act, ix, x, &qr, start)?;
                sh.idx = Some(select(layer, &iq, &iw, sh, start, r)?);
            }
            let (Some(pooled), Some(ci)) = (sh.kv.clone(), sh.idx.clone()) else {
                anyhow::bail!(
                    "layer {layer}: no compressed KV or selection in the chunk's shared state"
                );
            };
            (pooled, ci)
        } else {
            (empty, no_ids)
        };
        tap("ci", &ci);

        // RoPE of q, sparse attention, inverse RoPE + act-quant, grouped wo_a, wo_b. The first of these attentions
        // unpacks the source layer's compressed rows for the chunk, and the last layer that reads them lets them go.
        let mut unpacked = sh.unpacked.take();
        let scale = (f64::from(hd)).powf(-0.5) as f32;
        let out = self.ak.attention(
            &q,
            &cos,
            &sin,
            &kv,
            &pooled,
            &mut unpacked,
            &wi,
            &ci,
            &w.attn_sink,
            scale,
            start,
            ratio as i32,
            window,
        )?;
        if !cfg.last_kv_reader(layer) {
            sh.unpacked = unpacked;
        }
        let og = cfg.o_groups_local(size) as i32;
        let grouped = ops::reshape(&out, &[1, l, og, -1])?;
        tap("grouped", &grouped);
        // the act-quant of wo_b's input also lays wo_a's product out by row
        let y = self.wo_a(&grouped, &w.wo_a, og, cfg.text_config.o_lora_rank as i32)?;
        stage("wo_a", &[&y])?;
        let y = ops::flatten(&self.round.group_major(&y)?, -2, -1)?;
        let partial = project(&self.ix.gemv, &y, &w.wo_b)?;
        stage("wo_b", &[&partial])?;
        Ok(partial)
    }

    /// `mx.einsum("bsgd,grd->bsgr", grouped, wo_a.reshape(g, r, -1))` as MLX 0.33.0 lowers it (`einsum.cpp`
    /// `batch_tensordot`): a = grouped transposed to (g, b, s, d) and reshaped [g, b·s, d]; b = the weight
    /// transposed to (g, d, r) and reshaped [g, d, r]; then their matmul. The same ops give the same kernels and bits.
    /// MLX transposes the product to (b, s, g, r); here it stays by group, [1, g, s, r] (b = 1).
    fn wo_a(&self, grouped: &Array, wo_a: &Array, groups: i32, rank: i32) -> Result<Array> {
        let s = grouped.shape();
        let (sl, d) = (s[1], s[3]);
        let weight = ops::reshape(wo_a, &[groups, rank, -1])?;
        let a = ops::reshape(&ops::transpose(grouped, &[2, 0, 1, 3])?, &[groups, sl, d])?;
        let bm = ops::reshape(&ops::transpose(&weight, &[0, 2, 1])?, &[groups, d, rank])?;
        ops::reshape(&ops::matmul(&a, &bm)?, &[1, groups, sl, rank])
    }

    /// The attention half of a block from its start ([`Self::start`]) to its rank sum: core (its selection by `select`,
    /// see [`Self::core_sel`]) → `comm.all_sum`, bf16 [1, L, dim]. The chunk's next half puts it into the streams (the
    /// reference runtime's `_layers` order: after the other chunk's half, so the sum is usually done when its consumer
    /// is encoded).
    #[allow(
        clippy::too_many_arguments,
        reason = "the stage's inputs (language.py's arguments)"
    )]
    pub(crate) fn half_sum(
        &self,
        cfg: &Config,
        w: &AttnWeights,
        layer: usize,
        input: &HalfInput,
        lc: &mut LayerCache,
        sh: &mut Shared,
        start: i32,
        globals: Globals,
        comm: &dyn Collective,
        select: &mut Select<'_>,
    ) -> Result<Array> {
        let partial = self.core_sel(
            cfg,
            w,
            layer,
            input,
            lc,
            sh,
            start,
            globals,
            comm.size(),
            select,
            &mut |_, _| {},
        )?;
        comm.all_sum(&partial)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::prefill_attn::stock::Stock;

    /// The local indices of `language.py:408-414` at start 0 and past it (old rows in front).
    #[test]
    fn window_idx_matches_stock() {
        // start 0, 3 rows, window 2: row i sees max(i-1, 0) .. i
        let (v, w) = window_idx(0, 3, 2, 0);
        assert_eq!(w, 2);
        assert_eq!(v, [0, -1, 0, 1, 1, 2]);
        // start 5, 2 rows, window 3, 3 old rows (positions 2..5 at kv rows 0..3): row 0 (pos 5) sees pos 3..5
        let (v, w) = window_idx(5, 2, 3, 3);
        assert_eq!(w, 3);
        assert_eq!(v, [1, 2, 3, 2, 3, 4]);
        // start 1 with 1 old row, window 4: the rows before the old one are invalid
        let (v, _) = window_idx(1, 1, 4, 1);
        assert_eq!(v, [-1, -1, 0, 1]);
    }

    #[test]
    fn replay_window_starts_at_replay_start() {
        let w = 128;
        let s = 4096 - w;
        for suffix in [0, 1, w - 1, w, w + 1] {
            let (ids, width) = window_idx(s, w + suffix, w, 0);
            assert_eq!(width, w);
            for (i, row) in (s..s + w + suffix).zip(ids.chunks_exact(w as usize)) {
                let positions: Vec<_> = row.iter().filter(|&&r| r >= 0).map(|r| s + r).collect();
                assert_eq!(
                    positions,
                    (s.max(i - w + 1)..=i).collect::<Vec<_>>(),
                    "position {i}"
                );
            }
        }
    }

    use crate::cache::{Cache, Grown};
    use crate::kernels::ffn::tests::{Rng, bf16};
    use crate::kernels::prefill_attn::oracle::{assert_same, entries, label, load, rel_l2};
    use crate::load::LayerWeights;
    use crate::prefill::turn::{Pending, Reader, round_input};
    use serde_json::Value;
    use std::collections::HashMap;
    use std::path::PathBuf;

    /// The ranks the reduced model was sliced for (the bundle's rank 1 of 2).
    const SIZE: usize = 2;

    fn model_dir() -> PathBuf {
        leo_paths::reduced_model()
    }

    fn cfg() -> Config {
        Config::from_dir(&model_dir()).unwrap()
    }

    /// Layer weights loaded once per layer (per test thread).
    struct Weights {
        src: crate::fixtures::Weights,
        layers: HashMap<usize, AttnWeights>,
    }

    impl Weights {
        fn new() -> Self {
            Self {
                src: crate::fixtures::Weights::reduced().unwrap(),
                layers: HashMap::new(),
            }
        }

        fn attn(&mut self, cfg: &Config, layer: usize) -> &AttnWeights {
            let src = &self.src;
            self.layers.entry(layer).or_insert_with(|| {
                LayerWeights::load(src, cfg, layer, SIZE)
                    .unwrap_or_else(|e| panic!("layer {layer} weights: {e:#}"))
                    .attn
            })
        }
    }

    type Tensors = HashMap<String, Array>;

    /// The layer's cache before the chunk: the recorded slots 1–5 at entry (empty when not recorded: start 0).
    fn layer_cache(cfg: &Config, layer: usize, t: &Tensors, start: i32) -> LayerCache {
        let mut lc = Cache::new(cfg).layers[layer].clone();
        lc.offset = start;
        if let Some(a) = t.get("attn.in.slot1") {
            lc.window = a.clone();
        }
        if let Some(a) = t.get("attn.in.slot2") {
            lc.kv = Grown::new(a.clone());
        }
        if let Some(a) = t.get("attn.in.slot3") {
            lc.index_k = Grown::new(a.clone());
        }
        if let Some(a) = t.get("attn.in.slot4") {
            lc.pend_kv = a.clone();
        }
        if let Some(a) = t.get("attn.in.slot5") {
            lc.pend_gate = a.clone();
        }
        lc
    }

    /// The chunk's `shared` at the layer's entry.
    fn shared_in(t: &Tensors) -> Shared {
        let get = |k: &str| t.get(&format!("attn.in.shared.{k}")).cloned();
        Shared {
            kv: get("kv"),
            idx: get("idx"),
            index_k: get("index_k"),
            candidates: get("candidates"),
            ..Shared::default()
        }
    }

    fn slot(lc: &LayerCache, s: usize) -> Array {
        lc.slots()[s].clone()
    }

    /// `got` is byte-equal to `want`.
    fn check(what: &str, got: &Array, want: &Array) {
        assert_same(what, got, want);
    }

    /// The whole half from the recorded block input: the streams after it, and the MoE's pre-norm mix.
    #[allow(clippy::too_many_arguments, reason = "half_sum's arguments")]
    fn half(
        pa: &PrefillAttn,
        cfg: &Config,
        w: &AttnWeights,
        layer: usize,
        t: &Tensors,
        lc: &mut LayerCache,
        sh: &mut Shared,
        start: i32,
        comm: &dyn Collective,
    ) -> (Array, Array) {
        let mut h = t["block.in.h"].clone();
        let (input, m) = pa
            .start(&mut h, None, &t["block.in.pre"], &Reader::attn(w), false)
            .unwrap();
        let select =
            &mut |l, q: &Array, iw: &Array, sh: &mut Shared, s, r| pa.ix.select(l, q, iw, sh, s, r);
        let sum = pa
            .half_sum(
                cfg,
                w,
                layer,
                &input,
                lc,
                sh,
                start,
                Globals::Ordinary,
                comm,
                select,
            )
            .unwrap();
        let (post, comb) = (m.post, m.comb);
        (pa.update(&h, &Pending { sum, post, comb }).unwrap(), m.pre)
    }

    #[test]
    fn replay_source_limits_both_global_views_to_chunk_end() {
        let _gpu = leo_mlx::test::gpu_lock();
        let cfg = cfg();
        let pa = PrefillAttn::new(&cfg).unwrap();
        let mut ws = Weights::new();
        let layer = 2;
        let w = ws.attn(&cfg, layer);
        let ratio = cfg.ratio(layer) as i32;
        assert!(ratio > 1 && w.compressor.is_some() && w.indexer.is_some());
        let end = 16 * ratio + 1; // deliberately leaves a pending compressor row on the cold path
        let prefix = 32 * ratio;
        let x = ops::full(&[1, end, cfg.dim() as i32], 0.25, Dtype::BF16).unwrap();
        let input = round_input(&pa.round, x.clone(), true).unwrap();
        let mut cold = Cache::new(&cfg).layers[layer].clone();
        let mut cold_sh = Shared::default();
        let want = pa
            .core(&cfg, w, layer, &x, &mut cold, &mut cold_sh, 0, SIZE)
            .unwrap();
        assert_eq!(cold.kv.rows(), end / ratio);
        assert_eq!(cold.index_k.rows(), end / ratio);
        assert_eq!(cold.pend_kv.shape()[1], 1);
        assert_eq!(cold.pend_gate.shape()[1], 1);

        // Preserve the cold bytes up to `end / ratio`. Rows from later chunks must not even
        // contribute to the selector or attention's input shape, regardless of their contents.
        let extend = |a: &Array| {
            let [_, rows, width] = a.shape().try_into().unwrap();
            let tail = ops::full(&[1, prefix / ratio - rows, width], 90.0, Dtype::U8).unwrap();
            ops::concatenate(&[a, &tail], 1).unwrap()
        };
        let mut restored = Cache::new(&cfg).layers[layer].clone();
        let kv = extend(cold.kv.view());
        let keys = extend(cold.index_k.view());
        restored.offset = prefix;
        restored.kv = Grown::new(kv.clone());
        restored.index_k = Grown::new(keys.clone());
        let got = pa
            .core_sel(
                &cfg,
                w,
                layer,
                &input,
                &mut restored,
                &mut Shared::default(),
                0,
                Globals::ReadOnly(prefix),
                SIZE,
                &mut |layer, q, weights, sh, start, ratio| {
                    check("replay visible KV", sh.kv.as_ref().unwrap(), cold.kv.view());
                    check(
                        "replay visible index keys",
                        sh.index_k.as_ref().unwrap(),
                        cold.index_k.view(),
                    );
                    pa.ix.select(layer, q, weights, sh, start, ratio)
                },
                &mut |_, _| {},
            )
            .unwrap();
        check("replay attention partial", &got, &want);
        check("replay window", &restored.window, &cold.window);
        check("immutable restored KV", restored.kv.view(), &kv);
        check(
            "immutable restored index keys",
            restored.index_k.view(),
            &keys,
        );
        assert_eq!(restored.offset, prefix);
        assert_eq!(restored.pend_kv.shape()[1], 0);
        assert_eq!(restored.pend_gate.shape()[1], 0);
    }

    /// `n` rows of noise, bf16 [1, n, dim].
    fn noise(cfg: &Config, n: i32, seed: u64) -> Array {
        let dim = cfg.dim() as i32;
        let v = Rng::new(seed).f32s((n * dim) as usize, 1.0);
        bf16(&v, &[1, n, dim])
    }

    /// Layer `layer`'s cache at `at` with global rows of the byte 7 and nothing else.
    fn global_only(cfg: &Config, layer: usize, at: i32) -> LayerCache {
        let mut lc = Cache::new(cfg).layers[layer].clone();
        let r = cfg.ratio(layer) as i32;
        assert_eq!(at % r, 0);
        for slot in [&mut lc.kv, &mut lc.index_k] {
            let width = slot.view().shape()[2];
            slot.set(ops::full(&[1, at / r, width], 7.0, Dtype::U8).unwrap());
        }
        lc.offset = at;
        lc
    }

    /// The KV source layers the crossing tests use, one per ratio: 2, and the candidate source layer's 1.
    const SOURCES: [(usize, i32); 2] = [(2, 2), (20, 1)];

    /// The compressor run on a chunk's rows from `prefix` on gives the latent, packed and pending rows it gives for
    /// them in a chunk that starts a window earlier, bit for bit. So a crossing chunk appends the very rows of an
    /// ordinary forward over the same positions, which `blocks::tests` compares it with. At small chunks, with a
    /// pending row, and at the production row counts.
    #[test]
    fn compress_of_the_suffix_rows_matches_the_whole() {
        let _gpu = leo_mlx::test::gpu_lock();
        let cfg = cfg();
        let pa = PrefillAttn::new(&cfg).unwrap();
        let mut ws = Weights::new();
        let window = cfg.window() as i32;
        for (prefix, n) in [(640, 256), (640, 301), (6144, 4096)] {
            let (start, end) = (prefix - window, prefix + n);
            let x = noise(&cfg, window + n, 71);
            for (layer, r) in SOURCES {
                let at = format!("layer {layer}, [{prefix}, {end})");
                let w = ws.attn(&cfg, layer);
                let (c, ix) = (w.compressor.as_ref().unwrap(), w.indexer.as_ref().unwrap());
                let run = |x: &Array, lc: &mut LayerCache, from: i32| {
                    let mut sh = Shared::default();
                    let latent = pa.ix.compress(&pa.ak, c, x, lc, &mut sh, from).unwrap();
                    pa.ix
                        .update_keys(&pa.ak, ix, latent.as_ref(), lc, &mut sh, from, end, r)
                        .unwrap();
                    latent.unwrap()
                };
                let mut whole = global_only(&cfg, layer, start);
                let latent = run(&x, &mut whole, start);
                let mut suffix = global_only(&cfg, layer, prefix);
                for (s, w) in [
                    (&mut suffix.kv, &whole.kv),
                    (&mut suffix.index_k, &whole.index_k),
                ] {
                    s.set(rows(w.view(), 0, prefix / r).unwrap());
                }
                let tail = run(&rows(&x, window, window + n).unwrap(), &mut suffix, prefix);
                let of_whole = rows(&latent, window / r, end / r - start / r).unwrap();
                check(&format!("{at}: latent"), &tail, &of_whole);
                assert_eq!(whole.kv.rows(), end / r, "{at}");
                assert_eq!(whole.pend_kv.shape()[1], end % r, "{at}");
                for s in 2..=5 {
                    check(
                        &format!("{at}: slot {s}"),
                        &slot(&suffix, s),
                        &slot(&whole, s),
                    );
                }
            }
        }
    }

    /// One chunk of `layer` with the stock selection: its partial, its window KV rows and its shared state.
    #[allow(clippy::too_many_arguments)]
    fn run_globals(
        cfg: &Config,
        pa: &PrefillAttn,
        w: &AttnWeights,
        layer: usize,
        x: &Array,
        lc: &mut LayerCache,
        start: i32,
        globals: Globals,
    ) -> Result<(Array, Array, Shared)> {
        let (mut sh, mut kv) = (Shared::default(), None);
        let partial = pa.core_sel(
            cfg,
            w,
            layer,
            &round_input(&pa.round, x.clone(), true)?,
            lc,
            &mut sh,
            start,
            globals,
            SIZE,
            &mut |l, q, iw, sh, s, r| pa.ix.select(l, q, iw, sh, s, r),
            &mut |name, a| {
                if name == "kv" {
                    kv = Some(a.clone());
                }
            },
        )?;
        Ok((partial, kv.unwrap(), sh))
    }

    /// A crossing chunk refuses a cache that is not the intact restore at P, a start other than P - window and an
    /// end not past P, and a replay chunk refuses to end past P: before any slot changes. The same chunk on the
    /// intact restore appends the suffix rows alone.
    #[test]
    fn crossing_refuses_a_bad_frontier_untouched() {
        let _gpu = leo_mlx::test::gpu_lock();
        let cfg = cfg();
        let pa = PrefillAttn::new(&cfg).unwrap();
        let mut ws = Weights::new();
        let (layer, r) = SOURCES[0];
        let w = ws.attn(&cfg, layer);
        let window = cfg.window() as i32;
        let (prefix, n) = (384, 16);
        let start = prefix - window;
        let restored = global_only(&cfg, layer, prefix);
        let run = |lc: &mut LayerCache, rows: i32, start: i32, globals: Globals| {
            let x = ops::full(&[1, rows, cfg.dim() as i32], 0.25, Dtype::BF16).unwrap();
            run_globals(&cfg, &pa, w, layer, &x, lc, start, globals).map(drop)
        };
        let crossing = Globals::Crossing(prefix);
        let refused = |what: &str, lc: &LayerCache, rows, start, globals| {
            let mut got = lc.clone();
            assert!(run(&mut got, rows, start, globals).is_err(), "{what}");
            for (s, (got, want)) in got.slots().iter().zip(&lc.slots()).enumerate() {
                assert_eq!(got.shape(), want.shape(), "{what}: slot {s}");
                let bytes = |a| crate::cache::host_bytes(a).unwrap();
                assert!(bytes(got) == bytes(want), "{what}: slot {s}");
            }
        };
        type Damage = fn(&mut LayerCache);
        let damages: [(&str, Damage); 6] = [
            ("offset behind P", |c| c.offset -= 2),
            ("offset past P", |c| c.offset += 2),
            ("a KV row short", |c| {
                c.kv.truncate(c.kv.rows() - 1).unwrap()
            }),
            ("a key short", |c| {
                c.index_k.truncate(c.index_k.rows() - 1).unwrap()
            }),
            ("a pending KV row", |c| {
                let d = c.pend_kv.shape()[2];
                c.pend_kv = ops::zeros(&[1, 1, d], Dtype::F32).unwrap();
            }),
            ("a pending gate row", |c| {
                let d = c.pend_gate.shape()[2];
                c.pend_gate = ops::zeros(&[1, 1, d], Dtype::F32).unwrap();
            }),
        ];
        for (what, damage) in damages {
            let mut lc = restored.clone();
            damage(&mut lc);
            refused(what, &lc, window + n, start, crossing);
        }
        let replay = Globals::ReadOnly(prefix);
        for (what, rows, start, globals) in [
            ("a late start", window + n, start + 2, crossing),
            ("an early start", window + n, start - 2, crossing),
            ("no suffix row", window, start, crossing),
            ("a start at P", n, prefix, crossing),
            ("a replay past P", window + n, start, replay),
        ] {
            refused(what, &restored, rows, start, globals);
        }
        let mut lc = restored.clone();
        run(&mut lc, window + n, start, crossing).unwrap();
        assert_eq!(
            (lc.kv.rows(), lc.index_k.rows()),
            ((prefix + n) / r, (prefix + n) / r)
        );
        assert_eq!(lc.window.shape()[1], window);
        for (got, want) in [(&lc.kv, &restored.kv), (&lc.index_k, &restored.index_k)] {
            check(
                "restored rows",
                &rows(got.view(), 0, prefix / r).unwrap(),
                want.view(),
            );
        }
    }

    /// In a crossing chunk no query sees a later position, at fixed shapes: replacing the input rows from q0 on (in
    /// the replay, at P, inside the suffix) changes no output, selection, window or appended row before them, and
    /// poisoning the restored KV or keys a replay query may not see yet changes nothing before it. Later rows do
    /// change, and the restored rows, poisoned or not, stay as they were.
    #[test]
    fn crossing_future_rows_reach_no_earlier_query() {
        let _gpu = leo_mlx::test::gpu_lock();
        let cfg = cfg();
        let pa = PrefillAttn::new(&cfg).unwrap();
        let mut ws = Weights::new();
        let window = cfg.window() as i32;
        // more visible rows than the selection keeps, at both ratios
        let (prefix, n) = (1152, 256);
        let (start, l) = (prefix - window, window + n);
        let before = noise(&cfg, prefix, 81);
        let x = noise(&cfg, l, 82);
        let other = noise(&cfg, l, 83);
        let differ = |a: &Array, b: &Array| {
            crate::cache::host_bytes(a).unwrap() != crate::cache::host_bytes(b).unwrap()
        };
        for (layer, r) in SOURCES {
            assert!((start + 40) / r > cfg.text_config.index_topk as i32);
            let w = ws.attn(&cfg, layer);
            let mut cold = Cache::new(&cfg).layers[layer].clone();
            pa.core(
                &cfg,
                w,
                layer,
                &before,
                &mut cold,
                &mut Shared::default(),
                0,
                SIZE,
            )
            .unwrap();
            let mut restored = Cache::new(&cfg).layers[layer].clone();
            restored.offset = prefix;
            restored.kv = cold.kv.clone();
            restored.index_k = cold.index_k.clone();
            let run = |x: &Array, mut lc: LayerCache| {
                let crossing = Globals::Crossing(prefix);
                let (partial, window_kv, sh) =
                    run_globals(&cfg, &pa, w, layer, x, &mut lc, start, crossing).unwrap();
                (partial, window_kv, sh.idx.unwrap(), lc)
            };
            let clean = run(&x, restored.clone());
            assert_eq!(clean.1.shape()[1], l, "the window starts empty");
            // Every selected row completes at or before its query, and some query selects the last such row.
            let k = clean.2.shape()[2] as usize;
            let ids = clean.2.to_vec::<i32>().unwrap();
            let last_visible = |(row, i): (&[i32], i32)| {
                let (newest, bound) = (*row.iter().max().unwrap(), (i + 1) / r);
                assert!(newest < bound, "layer {layer}: query {i} selects {newest}");
                newest == bound - 1
            };
            assert!(
                ids.chunks(k)
                    .zip(start..)
                    .filter(|&x| last_visible(x))
                    .count()
                    > 0
            );
            let same_before = |what: &str, got: &(Array, Array, Array, LayerCache), q0: i32| {
                for (name, got, want) in [
                    ("partial", &got.0, &clean.0),
                    ("window KV", &got.1, &clean.1),
                    ("selected ids", &got.2, &clean.2),
                ] {
                    check(
                        &format!("{what}: {name} before row {q0}"),
                        &rows(got, 0, q0).unwrap(),
                        &rows(want, 0, q0).unwrap(),
                    );
                }
                assert!(
                    differ(
                        &rows(&got.0, q0, l).unwrap(),
                        &rows(&clean.0, q0, l).unwrap()
                    ),
                    "{what}: no row from {q0} on changed"
                );
            };
            for q0 in [40, window, window + 90] {
                let what = format!("layer {layer}, other rows from {q0} on");
                let mixed = ops::concatenate(
                    &[&rows(&x, 0, q0).unwrap(), &rows(&other, q0, l).unwrap()],
                    1,
                )
                .unwrap();
                let got = run(&mixed, restored.clone());
                same_before(&what, &got, q0);
                let kept = (start + q0.max(window)) / r;
                for (got, want) in [(&got.3.kv, &clean.3.kv), (&got.3.index_k, &clean.3.index_k)] {
                    check(
                        &format!("{what}: global rows before {kept}"),
                        &rows(got.view(), 0, kept).unwrap(),
                        &rows(want.view(), 0, kept).unwrap(),
                    );
                }
            }
            for q0 in [40, 100] {
                for keys in [false, true] {
                    let what = format!("layer {layer}, poison from {q0} on, keys {keys}");
                    let mut lc = restored.clone();
                    let slot = if keys { &mut lc.index_k } else { &mut lc.kv };
                    let shape = slot.view().shape();
                    let mut raw = slot.view().to_vec::<u8>().unwrap();
                    // rows a query before q0 may not see: the largest codes and scale of the format
                    raw[((start + q0) / r * shape[2]) as usize..].fill(0x7f);
                    slot.set(Array::from_slice(&raw, &shape));
                    let poisoned = [lc.kv.view().clone(), lc.index_k.view().clone()];
                    let got = run(&x, lc);
                    same_before(&what, &got, q0);
                    for (got, want) in [&got.3.kv, &got.3.index_k].into_iter().zip(&poisoned) {
                        check(
                            &format!("{what}: restored rows"),
                            &rows(got.view(), 0, prefix / r).unwrap(),
                            want,
                        );
                    }
                }
            }
        }
    }

    fn int(e: &Value, k: &str) -> i32 {
        e[k].as_i64().unwrap_or_else(|| panic!("{k}")) as i32
    }

    /// Whether stock ran `fused_mma_attention` on this chunk (no tensor-unit path, ≥ 512 slots).
    fn ran_mma(t: &Tensors, heads_major: bool) -> bool {
        let last = |n: &str| *t[n].shape().last().unwrap();
        let slots = last("attn.local.window_idx") + last("attn.local.ci");
        !heads_major && slots >= 512
    }

    const PRE_ATTN_TAPS: [&str; 7] = ["query", "kv_input", "qr", "new", "kv", "window_idx", "ci"];

    /// The window-only layer's outputs on the tensor unit against stock's `_fused_attention`: name, largest
    /// rel L2 and largest |Δ| over the recorded chunks, about 3× the measured maxima (out 2.5e-3 / 1.6e-2, grouped
    /// 9.8e-3 / 0.125, partial 2.4e-2 / 5.6e-3, h 1.2e-3 / 3.1e-2).
    const WINDOW_ONLY_TOL: [(&str, (f64, f64)); 4] = [
        ("out", (8e-3, 5e-2)),
        ("grouped", (3e-2, 0.4)),
        ("partial", (7e-2, 2e-2)),
        ("h", (4e-3, 0.1)),
    ];

    /// Representative chunks of the attention half.
    /// s1 exercises filling, source and reuse layers on the fused path; s2 both tensor-unit paths.
    /// A nonzero chunk start with pending rows and the 5/4/1-row tail cover continued compression,
    /// full and candidate selection, GEMV and both MMA variants. The long test takes every entry.
    fn representative(e: &Value) -> bool {
        match e["scenario"].as_str().unwrap() {
            "s1" => true,
            "s2" => matches!(e["layer"].as_u64(), Some(0 | 2 | 20)),
            "long" => match e["chunk"].as_u64().unwrap() {
                1 => matches!(e["layer"].as_u64(), Some(2 | 24)),
                2..=4 => true,
                _ => false,
            },
            _ => false,
        }
    }

    /// Filling/full windows, both tensor-unit paths, continued compression, 5/4/1-row tails
    /// and both MMA variants; see `core_and_half_match_omlx_bundle_long` for every chunk.
    #[test]
    fn core_and_half_match_omlx_bundle() {
        replay_attention(representative, 23, 1);
    }
    /// Against oMLX (the prefill oracle bundle), on every fully recorded layer and chunk (s1–s3 layers 0, 2, 3, 20,
    /// 21, 24, 39; long chunks of 4095, 301, 5, 4 and 1 rows on layers 0, 2, 20, 24): `core` from the recorded
    /// attention input, slots and shared state gives the recorded intermediates (projections, q, window rows,
    /// indices, selection, attention output, grouped), partial, slots 1–5 and shared state, and `half` from the
    /// block input (Identity collective) gives the recorded h and ap. All byte-equal, the 1-, 4- and 5-row chunks
    /// (projections on `mxfp8_gemv`, attention on `fused_mma_attention` past 512 slots, as stock) included, except
    /// the window-only layer's chunks of at least 16 rows (layer 0 of s2, s3 and long chunks 0–1): there Leo runs
    /// the tensor-unit attention where stock runs `_fused_attention`, so out, grouped, partial and h are
    /// within [`WINDOW_ONLY_TOL`] (rel L2, max |Δ|) of stock's while everything before the attention, the slots,
    /// the shared state and ap stay byte-equal.
    #[test]
    #[ignore = "check-long: all layers and chunks of the prefill attention half"]
    fn core_and_half_match_omlx_bundle_long() {
        replay_attention(|_| true, 37, 4);
    }

    fn replay_attention(keep: fn(&Value) -> bool, exact: usize, window: usize) {
        let _g = leo_mlx::test::gpu_lock_for(8_000_000_000);
        let cfg = cfg();
        let pa = PrefillAttn::new(&cfg).unwrap();
        let stock = Stock::new().unwrap();
        let scale = (cfg.head_dim() as f64).powf(-0.5) as f32;
        let mut ws = Weights::new();
        let comm = leo_tp::Identity::new(1, SIZE);
        let (mut exact_n, mut nax_win_n, mut mma_n, mut gemv_n) = (0, 0, 0, 0);
        let mut worst: HashMap<&str, (f64, f64)> = HashMap::new();
        let mut close = |at: &str, name: &'static str, got: &Array, want: &Array| {
            let (rel, abs) = rel_l2(&format!("{at}: {name}"), got, want);
            let w = worst.entry(name).or_default();
            *w = (w.0.max(rel), w.1.max(abs));
        };
        for e in entries().iter().filter(|e| e["kind"] == "full" && keep(e)) {
            let at = label(e);
            let layer = int(e, "layer") as usize;
            let ratio = int(e, "compress_ratio");
            let (start, rows) = (int(e, "start"), int(e, "rows"));
            let window_only_nax = ratio == 0 && rows >= NAX_MIN_ROWS;
            let t = load(e);
            let get = |n: &str| t.get(n).unwrap_or_else(|| panic!("{at}: no {n}"));
            mma_n += usize::from(ran_mma(&t, e["heads_major"].as_bool().unwrap()));
            gemv_n += usize::from(matches!(rows, 1 | 4 | 5));
            let w = ws.attn(&cfg, layer);

            let mut lc = layer_cache(&cfg, layer, &t, start);
            let mut sh = shared_in(&t);
            let mut taps: HashMap<&'static str, Array> = HashMap::new();
            let partial = pa
                .core_with(
                    &cfg,
                    w,
                    layer,
                    get("attn.in.x"),
                    &mut lc,
                    &mut sh,
                    start,
                    SIZE,
                    &mut |n, a| {
                        taps.insert(n, a.clone());
                    },
                )
                .unwrap();
            for n in PRE_ATTN_TAPS {
                let want = get(&format!("attn.local.{n}"));
                check(&format!("{at}: {n}"), &taps[n], want);
            }
            // the recorded q and out lie inside `AttnKernels::attention`: from core's inputs of it, RoPE and oMLX's
            // kernels give them, and those kernels' activated output is core's byte for byte
            let positions: Vec<usize> = (start..start + rows).map(|p| p as usize).collect();
            let (cos, sin) = rope_table(if ratio > 0 { &pa.crope } else { &pa.rope }, &positions);
            let q = pa.ak.rope(&taps["wq_b"], &cos, &sin, false, false).unwrap();
            check(&format!("{at}: q"), &q, get("attn.local.q"));
            let none = ops::zeros(&[1, 0, POOLED_WIDTH], Dtype::U8).unwrap();
            let pooled = if ratio > 0 {
                sh.kv.as_ref().unwrap()
            } else {
                &none
            };
            let (kv, wi, ci) = (&taps["kv"], &taps["window_idx"], &taps["ci"]);
            let (sink, size) = (&w.attn_sink, cfg.window() as i32);
            let out = stock
                .attention(
                    &pa.ak, &q, kv, pooled, wi, ci, sink, scale, start, ratio, size,
                )
                .unwrap();
            let grouped = stock.activation(&pa.ak, &out, &cos, &sin).unwrap();
            let grouped = ops::reshape(&grouped, &taps["grouped"].shape()).unwrap();
            check(
                &format!("{at}: grouped by oMLX's kernels"),
                &taps["grouped"],
                &grouped,
            );
            let recorded_layout = e["heads_major"].as_bool().unwrap();
            assert_eq!(out.1, recorded_layout || window_only_nax, "{at}: path");
            if window_only_nax {
                let out_t =
                    ops::contiguous(&ops::transpose(&out.0, &[0, 2, 1, 3]).unwrap()).unwrap();
                close(&at, "out", &out_t, get("attn.local.out"));
                close(&at, "grouped", &taps["grouped"], get("attn.local.grouped"));
                close(&at, "partial", &partial, get("attn.out.partial"));
            } else {
                check(&format!("{at}: out"), &out.0, get("attn.local.out"));
                check(
                    &format!("{at}: grouped"),
                    &taps["grouped"],
                    get("attn.local.grouped"),
                );
                check(&format!("{at}: partial"), &partial, get("attn.out.partial"));
            }
            for s in 1..=5 {
                if let Some(want) = t.get(&format!("attn.out.slot{s}")) {
                    check(&format!("{at}: slot {s}"), &slot(&lc, s), want);
                }
            }
            for (k, got) in [
                ("kv", &sh.kv),
                ("idx", &sh.idx),
                ("index_k", &sh.index_k),
                ("candidates", &sh.candidates),
            ] {
                match (t.get(&format!("attn.out.shared.{k}")), got) {
                    (Some(want), Some(got)) => {
                        check(&format!("{at}: shared {k}"), got, want);
                    }
                    (None, None) => {}
                    (want, got) => panic!(
                        "{at}: shared {k}: recorded {} ours {}",
                        want.is_some(),
                        got.is_some()
                    ),
                }
            }

            // the whole half from the block input
            let mut lc = layer_cache(&cfg, layer, &t, start);
            let mut sh = shared_in(&t);
            let (h, ap) = half(&pa, &cfg, w, layer, &t, &mut lc, &mut sh, start, &comm);
            if window_only_nax {
                close(&at, "h", &h, get("hc_post.out.h"));
                nax_win_n += 1;
            } else {
                check(&format!("{at}: h"), &h, get("hc_post.out.h"));
                exact_n += 1;
            }
            check(&format!("{at}: ap"), &ap, get("hc_mixes.out.pre"));
        }
        println!(
            "core/half vs oMLX: {exact_n} chunks byte-equal, {nax_win_n} window-only on the tensor unit ({gemv_n} of \
             1, 4 or 5 rows: mxfp8_gemv; {mma_n} on fused_mma_attention)"
        );
        for (name, (rel, abs)) in WINDOW_ONLY_TOL {
            let (got_rel, got_abs) = worst[name];
            println!(
                "  window-only {name}: max rel L2 {got_rel:.3e} (tol {rel:.0e}), max |Δ| {got_abs:.3e} (tol {abs:.0e})"
            );
            assert!(
                got_rel <= rel && got_abs <= abs,
                "window-only {name}: rel L2 {got_rel:.3e}, max |Δ| {got_abs:.3e}"
            );
        }
        assert_eq!(worst.len(), WINDOW_ONLY_TOL.len());
        assert!(exact_n >= exact && nax_win_n == window && mma_n >= 9 && gemv_n >= 9);
    }

    /// For s1, s2 and s3 and every layer 0–39, `core` from the recorded attention input and
    /// shared state on a fresh cache leaves slots 1–5 equal to the reference prefill snapshot
    /// (`refs/…/sN/prefill.safetensors`), compared through `Cache::compare` (byte for byte). Slot 0 is the
    /// driver's (set to the chunk's end here) and layer 0's slot 6 the Engram stage's (taken from the reference).
    #[test]
    fn slots_match_refs_all_layers() {
        let _g = leo_mlx::test::gpu_lock();
        let cfg = cfg();
        let pa = PrefillAttn::new(&cfg).unwrap();
        let mut ws = Weights::new();
        let refs = crate::fixtures::bundle("refs");
        let by_key: HashMap<(String, usize), &Value> = entries()
            .iter()
            .filter(|e| e["scenario"] != "long")
            .map(|e| {
                (
                    (
                        e["scenario"].as_str().unwrap().to_string(),
                        int(e, "layer") as usize,
                    ),
                    e,
                )
            })
            .collect();
        let scenarios = ["s1", "s2", "s3"];
        let mut caches: Vec<Cache> = scenarios.iter().map(|_| Cache::new(&cfg)).collect();
        for layer in 0..cfg.n_layers() {
            let w = ws.attn(&cfg, layer).clone();
            for (s, cache) in scenarios.iter().zip(caches.iter_mut()) {
                let e = by_key[&(s.to_string(), layer)];
                let t = load(e);
                let (start, rows) = (int(e, "start"), int(e, "rows"));
                assert_eq!(start, 0);
                let lc = &mut cache.layers[layer];
                let mut sh = shared_in(&t);
                pa.core(&cfg, &w, layer, &t["attn.in.x"], lc, &mut sh, start, SIZE)
                    .unwrap();
                lc.offset = start + rows;
                leo_mlx::eval(&lc.slots().iter().collect::<Vec<_>>()).unwrap();
            }
        }
        for (s, cache) in scenarios.iter().zip(caches.iter_mut()) {
            let reference =
                Cache::load_with(&refs.file(&format!("{s}/prefill.safetensors")), &cfg).unwrap();
            cache.layers[0].history = reference.layers[0].history.clone();
            let report = cache.compare(&reference);
            println!("{s}: {report}");
            for r in &report.slots {
                assert!(
                    r.shape_equal && r.bytes_equal_frac == 1.0 && r.int_equal != Some(false),
                    "{s}: layer {} slot {}: {r:?}",
                    r.layer,
                    r.slot
                );
            }
        }
    }

    /// The long run's chunks (4095, 301, 5, 4, 1 rows) in order on layers 0, 2, 20 and 24 with the cache carried
    /// from chunk to chunk (only the attention input and shared state are taken from the bundle): after every
    /// chunk slots 1–5 are byte-equal to the recorded ones (window concat and wrap, compressor remainder, start > 0).
    #[test]
    fn long_run_carries_the_cache() {
        let _g = leo_mlx::test::gpu_lock();
        let cfg = cfg();
        let pa = PrefillAttn::new(&cfg).unwrap();
        let mut ws = Weights::new();
        let long: Vec<&Value> = entries()
            .iter()
            .filter(|e| e["scenario"] == "long")
            .collect();
        let mut layers: Vec<usize> = long.iter().map(|e| int(e, "layer") as usize).collect();
        layers.sort_unstable();
        layers.dedup();
        for layer in layers {
            let w = ws.attn(&cfg, layer).clone();
            let mut lc = Cache::new(&cfg).layers[layer].clone();
            let mut chunks: Vec<&&Value> = long
                .iter()
                .filter(|e| int(e, "layer") as usize == layer)
                .collect();
            chunks.sort_by_key(|e| int(e, "chunk"));
            assert_eq!(chunks.len(), 5, "layer {layer}");

            for e in chunks {
                let at = label(e);
                let (start, rows) = (int(e, "start"), int(e, "rows"));
                assert_eq!(lc.offset, start, "{at}");
                let t = load(e);

                let mut sh = shared_in(&t);
                pa.core(
                    &cfg,
                    &w,
                    layer,
                    &t["attn.in.x"],
                    &mut lc,
                    &mut sh,
                    start,
                    SIZE,
                )
                .unwrap();
                lc.offset = start + rows;
                for s in 1..=5 {
                    let Some(want) = t.get(&format!("attn.out.slot{s}")) else {
                        continue;
                    };
                    check(&format!("{at}: carried slot {s}"), &slot(&lc, s), want);
                }
            }
        }
    }

    /// Nothing but the head slicing depends on the rank: `half` under Identity rank 0 and rank 1 (same weights,
    /// same inputs) gives the same bytes, and a second run repeats them.
    #[test]
    fn half_is_rank_independent_and_deterministic() {
        let _g = leo_mlx::test::gpu_lock();
        let cfg = cfg();
        let pa = PrefillAttn::new(&cfg).unwrap();
        let mut ws = Weights::new();
        let e = entries()
            .iter()
            .find(|e| e["file"] == "s2/c0/L02.safetensors")
            .expect("s2 layer 2");
        let t = load(e);
        let w = ws.attn(&cfg, 2);
        let run = |rank: usize| {
            let mut lc = layer_cache(&cfg, 2, &t, 0);
            let mut sh = shared_in(&t);
            let comm = leo_tp::Identity::new(rank, SIZE);
            let (h, ap) = half(&pa, &cfg, w, 2, &t, &mut lc, &mut sh, 0, &comm);
            let mut v = vec![h, ap];
            v.extend(lc.slots()[1..6].iter().cloned());
            v
        };
        let (r1, r0, again) = (run(1), run(0), run(1));
        for (i, ((a, b), c)) in r1.iter().zip(&r0).zip(&again).enumerate() {
            assert_same(&format!("output {i}: rank 0 vs rank 1"), a, b);
            assert_same(&format!("output {i}: rerun"), a, c);
        }
    }
}
