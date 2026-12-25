//! DSpark verify kernels: the R-row kernels of the reference runtime's verify block with wide-tile projections (`ref:fold/verify.py`,
//! `ref:fold/tilegemv.py`, `ref:fold/rowgemv.py`, oMLX's `decode_fused` / `decode_moe` `_nb` / `_bq` kernels), with
//! the census of `kernels/manifest-dspark.json` as the arbiter of every call's setup (docs/dspark.md §7).
//!
//! - [`proj`]: wq_a / wkv pair, wq_b + RoPE, wo_a + act_quant, wo_b: rows kernels for R < [`TILE_ROWS`],
//!   wide tiles from [`TILE_ROWS`]; `v41_mxfp8_gemv_each_row` (one-pass row GEMVs).
//! - [`native`]: the same four projections, Engram's in two dispatches, the index queries, and the MoE's shared expert in
//!   three, on the tensor unit, for ragged verifies of 9 to 32 rows; outside the census.
//! - [`native_head`]: the vocabulary head on the tensor unit, for the same verifies and for batched drafts of 9 to 40 rows;
//!   outside the census.
//! - [`attn`]: `mix_partial_b` + `leo_verify_mix_final_parts`, `attn_mid_b`, the R-query window attention
//!   (`attn_scores_bq`, `attn_pv_bq`, `o_merge_bq`).
//! - [`ffn`]: MoE gate, up (rows / `_mma`), routed down, shared down (rows / `_mma`), `hc_post_b`.
//! - [`engram`]: Leo's gate and residual of the Engram around the rank sum, outside the census.
//! - [`fold`]: Leo's folds of a small block's mix + pair, P·V + merge and mix + gate, outside the census.
//! - [`source`]: Leo's compressor and index-key kernels of a one-stream block, outside the census; [`source_batch`]:
//!   those of a ragged verify's streams, with layer 20's candidate blocks and the join of the selected compressed rows.
//! - Of the draft's kernels, the taps ([`TapKernel`]) and the final norm ([`LastKernel`]).
//!
//! Each wrapper uses a verbatim [`KernelDef`](crate::kernels::def::KernelDef) and a pure `*_spec` function
//! compared with every recorded call. The spec checks the inputs at run time.

pub(crate) mod attn;
pub(crate) mod engram;
pub(crate) mod ffn;
pub(crate) mod fold;
pub(crate) mod native;
pub(crate) mod native_head;
pub(crate) mod proj;
pub(crate) mod source;
pub(crate) mod source_batch;

use anyhow::Result;

use crate::Config;
use crate::kernels::attn::{AttnDims, AttnKernels};
use crate::kernels::draft_stage::{LastKernel, TapKernel};
use crate::kernels::ffn::FfnDims;
use crate::kernels::hc::HcDims;
use crate::kernels::index_ragged::IndexRagged;

/// From this many rows the verify block runs the wide tiles and the `_mma` MoE tiles (`ref:__init__.py:201`), below
/// it the rows kernels.
pub(crate) const TILE_ROWS: usize = 5;
/// From this many rows the sampled verify block runs the wide tiles and the `_mma` MoE tiles (R = 2 stays on rows).
/// Greedy keeps [`TILE_ROWS`].
pub(crate) const SAMPLED_TILE_ROWS: usize = 3;

/// Whether a block of `rows` rows takes the tiles (R >= [`TILE_ROWS`]).
#[cfg(test)]
pub(crate) fn tiles(rows: usize) -> bool {
    rows >= TILE_ROWS
}

/// Which kernels a ragged verify's calls of two or more streams take ([`attn::VerifyAttnKernels::ragged_attention`],
/// `dspark::verify::index::select_rows`): the rule (Leo's ragged kernels from their row minimum), or pinned off or on
/// for every such call, to compare the two paths in one build (`probe verify-batch --ragged-attn / --ragged-index`).
/// Both paths give the same bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Pin {
    #[default]
    Rule,
    Off,
    On,
}

/// Every verify kernel of one model, built once (`dspark::verify` keeps them for the process).
pub(crate) struct VerifyKernels {
    pub proj: proj::ProjKernels,
    /// The ragged verify's projections on the tensor unit, once every rank qualified ([`native::qualify`]).
    pub native: Option<native::NativeProj>,
    /// Keeps the ragged verify off [`VerifyKernels::native`], to compare the two in one build (`probe verify-batch
    /// --ragged-proj tiles`).
    pub native_off: bool,
    /// Keeps Engram's projection alone off [`VerifyKernels::native`] (`--ragged-proj engram-rows`).
    pub engram_off: bool,
    /// Keeps the index queries alone off [`VerifyKernels::native`] (`--ragged-proj query-rows`).
    pub query_off: bool,
    /// The ragged verify's head on the tensor unit, on together with [`VerifyKernels::native`].
    pub native_head: Option<native_head::NativeHead>,
    /// Puts solo blocks on [`VerifyKernels::native`] and its head at every row count: what a batched stream's rows
    /// compare with.
    #[cfg(test)]
    pub solo_native: bool,
    pub attn: attn::VerifyAttnKernels,
    pub ffn: ffn::VerifyFfnKernels,
    pub fold: fold::FoldKernels,
    /// The kv-source layers' compressor and index keys of one stream's block.
    pub source: source::SourceKernels,
    /// The source layers of a ragged verify's streams.
    pub source_batch: source_batch::SourceBatch,
    /// Decode's single-query split attention: mode A (a window still filling) attends token by token
    /// (`attention_core`).
    pub split: AttnKernels,
    /// A ragged verify's index scores of several streams in one dispatch.
    pub index_ragged: IndexRagged,
    /// Which index scores a ragged verify's selection of two or more streams takes.
    pub pin_index: Pin,
    /// The draft's taps of the block's rows.
    pub taps: TapKernel,
    /// The head's input of a one-stream block, with the epsilon of the kernels' config.
    pub last: LastKernel,
}

impl VerifyKernels {
    /// The kernels of one rank of `size` for `cfg` (that rank's heads, output groups and expert neurons).
    pub fn new(cfg: &Config, size: usize) -> Result<Self> {
        let t = &cfg.text_config;
        let attn = AttnDims {
            q_lora: t.q_lora_rank,
            head_dim: cfg.head_dim(),
            rope_dim: cfg.rope_head_dim(),
            heads: cfg.heads_local(size),
            o_lora: t.o_lora_rank,
            o_groups: cfg.o_groups_local(size),
            dim: cfg.dim(),
        };
        let hc = HcDims {
            hc: cfg.hc_mult(),
            dim: cfg.dim(),
            sinkhorn_iters: t.hc_sinkhorn_iters,
            norm_eps: cfg.norm_eps(),
            hc_eps: t.hc_eps as f32,
        };
        let i = |v: usize| i32::try_from(v);
        let ffn = FfnDims {
            hc: i(cfg.hc_mult())?,
            dim: i(cfg.dim())?,
            inter: i(cfg.moe_inter_local(size))?,
            n_experts: i(t.n_routed_experts)?,
            topk: i(t.num_experts_per_tok)?,
            sinkhorn_iters: i(t.hc_sinkhorn_iters)?,
            norm_eps: cfg.norm_eps(),
            hc_eps: t.hc_eps as f32,
            route_scale: t.routed_scaling_factor as f32,
            swiglu_limit: t.swiglu_limit as f32,
            // oMLX's `config.gate_temp` default; the checkpoint's config does not set it
            gate_temp: 1.0,
        };
        let source = source::SourceDims {
            dim: i(cfg.dim())?,
            head: i(cfg.head_dim())?,
            index: i(cfg.index_head_dim())?,
            rope: i(cfg.rope_head_dim())?,
        };
        Ok(Self {
            proj: proj::ProjKernels::new(attn)?,
            native: None,
            native_off: false,
            engram_off: false,
            query_off: false,
            native_head: None,
            #[cfg(test)]
            solo_native: false,
            attn: attn::VerifyAttnKernels::new(attn, hc, cfg.window())?,
            ffn: ffn::VerifyFfnKernels::new(ffn)?,
            fold: fold::FoldKernels::new()?,
            source: source::SourceKernels::new(source, cfg.norm_eps())?,
            source_batch: source_batch::SourceBatch::new(source, cfg.norm_eps())?,
            split: AttnKernels::new(attn, t.rms_norm_eps)?,
            index_ragged: IndexRagged::new()?,
            pin_index: Pin::Rule,
            taps: TapKernel::new()?,
            last: LastKernel::new(cfg.norm_eps())?,
        })
    }

    /// The projections of a ragged block: on the tensor unit when the call's shape takes them there (`native`) and this
    /// launch runs them, else on the wide tiles (`tiles`) or the rows kernels.
    pub fn projections(&self, tiles: bool, native: bool) -> native::Projections<'_> {
        match &self.native {
            Some(n) if native && !self.native_off => native::Projections::Native(n),
            _ => tiles.into(),
        }
    }

    /// A solo block's projections: `path`, or [`VerifyKernels::native`] with [`VerifyKernels::solo_native`].
    #[cfg(test)]
    pub fn solo<'a>(&'a self, path: native::Projections<'a>) -> native::Projections<'a> {
        match &self.native {
            Some(n) if self.solo_native => native::Projections::Native(n),
            _ => path,
        }
    }

    /// A solo block's head with [`VerifyKernels::solo_native`]: the tensor unit's.
    #[cfg(test)]
    pub fn solo_head(&self) -> Option<&native_head::NativeHead> {
        native_head::NativeHead::of(&self.native_head, self.solo_native)
    }
}
