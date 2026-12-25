//! `probe stages`: the model stages timed alone at real shapes, plus the grouped-MoE proxy
//! (prefill sorted native-block kernels with injected routes of a controlled distinct-expert count), plus the
//! batched-decode diagnostics ([`Stage::BATCH_DIAG`]): isolated proxies at the B-row shape of a plain batched step
//! (the attention-side mix, the MoE router, the plain head with its B-row pick). The R rows of a stage are the B rows
//! of a plain batched step wherever the stage does not read the cache (projections, mixes, MoE, head); the batched
//! attention core and compressor / indexer over B caches are not timed here. Measurement only; never called by serving.

use std::sync::{Mutex, MutexGuard, OnceLock};

use anyhow::{Context, Result, ensure};
use leo_mlx::omlx_qmm as qmm;
use leo_mlx::{Array, Dtype, async_eval, eval, ops};
use leo_tp::Collective;

use super::Rng;
use super::verify::{Kernels, MAX_ROWS, SAMPLED_TEMPERATURE, SAMPLED_TOP_P};
use crate::decode::attn::window_append;
use crate::decode::index::{Selection, prefix};
use crate::dspark::sample;
use crate::dspark::verify::{Rows, engram, head, index, kernels as verify_kernels};
use crate::kernels::dspark_verify::attn::{CompressedParts, MixWeights, Posted};
use crate::kernels::dspark_verify::ffn::MoeWeights;
use crate::kernels::engram::Fp8Act;
use crate::kernels::prefill_ffn::{BLOCK_VARIANT, PrefillFfnKernels};
use crate::load::Proj;
use crate::{Cache, Model};

/// One isolated stage of a verify step (or, for [`Stage::BATCH_DIAG`], of a plain batched decode step), run across all
/// layers with each layer's real weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Attention-side mix, wq_a/wkv pair, attn_mid, wqb_rope, woa, wo_b + sum_partial.
    AttnProj,
    /// Attention core, mode C: `window_attention` over all layers at R rows.
    AttnCoreC,
    /// Attention core, mode A: per-row `window_append` + `split_attention` for R rows over all layers.
    AttnCoreA,
    /// Compressor and indexer (`block_step`, mode C) over all kv/index source layers.
    CompressorIndexer,
    /// FFN-side mix (with Posted) and `hc_post` over all layers.
    FfnMix,
    /// FFN MoE: router gate, fused routed+shared `moe_up`, `down_routed`, `down_shared`, + `sum_partial`.
    FfnMoe,
    /// Head, greedy: `head_input`, `half_logits`, then what a serving cycle evaluates (`Model::probe_head`): the
    /// split-vocabulary maxima `payload` + `sum_partial`, `targets`, `accept` (R >= 2), and the emitted
    /// log-probabilities (`all_gather` of the halves, full-vocabulary logsumexp, taken at the targets).
    HeadGreedy,
    /// Head, sampled (R >= 2): `head_input`, `half_logits`, then what a sampled serving cycle evaluates
    /// (`Model::probe_head`): `all_gather` of the halves, logsumexp, the nucleus `probs` at the probe's temperature and
    /// top_p, `spec_accept`, and the target log-probabilities.
    HeadSampled,
    /// Engram: `prepare` + `run` across `engram_layers` (+ `sum_partial`). `prepare` hashes the R rows as adjacent
    /// tokens of one history; a plain batched step hashes each of its B rows on its own sequence's history.
    Engram,
    /// Diagnostic, nested in [`Stage::AttnProj`]: the attention-side mix alone (`mix` without POST: the hc
    /// coefficients, RMSNorm and act_quant of the B rows) over all layers.
    AttnMix,
    /// Diagnostic, nested in [`Stage::FfnMoe`]: the MoE router alone (the gate kernel: scores of the B rows over every
    /// routed expert, and act_quant of x) over all layers. Expert selection runs inside the up kernel, so it stays in
    /// `ffn_moe`.
    FfnRouter,
    /// Diagnostic: the plain batched step's head with every row greedy: `head_input`, `half_logits`, the `all_gather`
    /// of the halves into [B, vocab] (`head::gather`), then the serving pick of B rows (`sample::pick_token_rows`: the
    /// row argmax) and per row the token's logprob (`take` minus `logsumexp` of the row: the two ops of leo-rank's
    /// `GpuLogits::logprob_at`), as the rank's `decode_batch` builds them from B = 2 (B = 1 serves on the decode path).
    HeadPlainGreedy,
    /// Diagnostic: [`Stage::HeadPlainGreedy`] with every row sampled (the probe's temperature and top_p, fixed
    /// uniforms), plus each row's `sample::finite` check.
    HeadPlainSampled,
}

impl Stage {
    pub const ALL: [Stage; 9] = [
        Stage::AttnProj,
        Stage::AttnCoreC,
        Stage::AttnCoreA,
        Stage::CompressorIndexer,
        Stage::FfnMix,
        Stage::FfnMoe,
        Stage::HeadGreedy,
        Stage::HeadSampled,
        Stage::Engram,
    ];

    /// The batched-decode diagnostics: isolated proxies at the B-row shape (R = B), off unless asked for. Not in the
    /// verify closure ([`Stage::in_greedy_closure`]).
    pub const BATCH_DIAG: [Stage; 4] = [
        Stage::AttnMix,
        Stage::FfnRouter,
        Stage::HeadPlainGreedy,
        Stage::HeadPlainSampled,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Stage::AttnProj => "attn_proj",
            Stage::AttnCoreC => "attn_core_c",
            Stage::AttnCoreA => "attn_core_a",
            Stage::CompressorIndexer => "compressor_indexer",
            Stage::FfnMix => "ffn_mix",
            Stage::FfnMoe => "ffn_moe",
            Stage::HeadGreedy => "head_greedy",
            Stage::HeadSampled => "head_sampled",
            Stage::Engram => "engram",
            Stage::AttnMix => "attn_mix",
            Stage::FfnRouter => "ffn_router",
            Stage::HeadPlainGreedy => "head_plain_greedy",
            Stage::HeadPlainSampled => "head_plain_sampled",
        }
    }

    /// Whether this stage's kernels change between `Kernels::Rows` and `Kernels::Tiles`.
    pub fn uses_kernels(self) -> bool {
        matches!(self, Stage::AttnProj | Stage::FfnMoe)
    }

    /// Whether this stage belongs to the disjoint closure sum of a greedy verify block (everything a block evaluates
    /// except the taps' tail, the stash and the stages' inter-stage gaps).
    pub fn in_greedy_closure(self) -> bool {
        matches!(
            self,
            Stage::AttnProj
                | Stage::AttnCoreC
                | Stage::CompressorIndexer
                | Stage::FfnMix
                | Stage::FfnMoe
                | Stage::HeadGreedy
                | Stage::Engram
        )
    }

    /// Whether this is one of the [`Stage::BATCH_DIAG`] isolated proxies.
    pub fn diagnostic(self) -> bool {
        Stage::BATCH_DIAG.contains(&self)
    }

    /// The stage whose time already contains this one's (never add the two).
    pub fn nested_in(self) -> Option<Stage> {
        match self {
            Stage::AttnMix => Some(Stage::AttnProj),
            Stage::FfnRouter => Some(Stage::FfnMoe),
            _ => None,
        }
    }

    /// Whether this stage belongs to the disjoint sum of a plain greedy batched step of B = R rows, apart from the
    /// batched attention core with each sequence's compressor / indexer (no stage) and the step's embedding / RoPE
    /// inputs. Engram's `prepare` here hashes the R rows on one history, the step's on one history per sequence.
    pub fn in_plain_greedy_closure(self) -> bool {
        matches!(
            self,
            Stage::AttnProj
                | Stage::FfnMix
                | Stage::FfnMoe
                | Stage::HeadPlainGreedy
                | Stage::Engram
        )
    }

    /// The kernels a plain batched step of `b` rows runs for this stage (`batch::Choice::of`), for the stages that
    /// switch on them; None otherwise and at B = 1 (the decode step's own kernels).
    pub fn batch_kernels(self, b: usize) -> Option<Kernels> {
        if b < 2 || !self.uses_kernels() {
            return None;
        }
        let choice = crate::batch::Choice::of(b);
        let tiles = match self {
            Stage::AttnProj => choice.tiles,
            _ => choice.mma,
        };
        Some(if tiles { Kernels::Tiles } else { Kernels::Rows })
    }
}

/// Process-wide prefill FFN kernels + FP8 act-quant for the grouped-MoE proxy.
struct GroupedKernels {
    n_experts: i32,
    kernels: PrefillFfnKernels,
    act: Fp8Act,
    limit: Array,
}

fn grouped_kernels(m: &Model) -> Result<MutexGuard<'static, GroupedKernels>> {
    static GK: OnceLock<Mutex<GroupedKernels>> = OnceLock::new();
    let n_experts = i32::try_from(m.cfg.text_config.n_routed_experts)?;
    if let Some(cell) = GK.get() {
        let g = cell.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(
            g.n_experts == n_experts,
            "grouped-MoE kernels built for {} experts, got {n_experts}",
            g.n_experts
        );
        return Ok(g);
    }
    let limit = Array::from_slice(&[m.cfg.text_config.swiglu_limit as f32], &[1]);
    eval(&[&limit])?;
    let gk = GroupedKernels {
        n_experts,
        kernels: PrefillFfnKernels::new(n_experts)?,
        act: Fp8Act::new()?,
        limit,
    };
    let cell = GK.get_or_init(|| Mutex::new(gk));
    let g = cell.lock().unwrap_or_else(|e| e.into_inner());
    ensure!(
        g.n_experts == n_experts,
        "grouped-MoE kernels built for {} experts, got {n_experts}",
        g.n_experts
    );
    Ok(g)
}

fn array_bytes(a: &Array) -> u64 {
    let elems: u64 = a.shape().iter().map(|&d| d.max(0) as u64).product();
    elems * a.dtype().size() as u64
}

fn proj_bytes(p: &Proj) -> u64 {
    array_bytes(&p.weight) + array_bytes(&p.scales)
}

fn one_expert_bytes(m: &Model, l: usize) -> u64 {
    let w = &m.layers[l].ffn;
    let ne = m.cfg.text_config.n_routed_experts.max(1) as u64;
    (proj_bytes(&w.experts_w1) + proj_bytes(&w.experts_w3) + proj_bytes(&w.experts_w2)) / ne
}

fn shared_expert_bytes(m: &Model, l: usize) -> u64 {
    let w = &m.layers[l].ffn;
    proj_bytes(&w.shared_experts_w1)
        + proj_bytes(&w.shared_experts_w3)
        + proj_bytes(&w.shared_experts_w2)
}

/// Prepared, evaluated finite inputs for timing isolated stages at `rows` rows on `base_cache`.
pub struct StageInputs {
    pub rows: usize,
    pub start: usize,
    h: Array,
    pre: Array,
    post: Array,
    comb: Array,
    a_sub: Array,
    x_ffn: Array,
    oq: Array,
    q: Array,
    qr: Array,
    cos_plain: Array,
    sin_plain: Array,
    cos_comp: Array,
    sin_comp: Array,
    ids: Array,
    packed_per_layer: Vec<Array>,
    /// For mode C `window_attention`: one `CompressedParts` per layer (`None` for ratio == 0).
    compressed_parts: Vec<Option<CompressedParts>>,
    /// For mode A `split_attention`: `(pooled [1, n, 288], ci [1, 1, c_len])` per layer.
    compressed_raw: Vec<Option<(Array, Array)>>,
}

impl StageInputs {
    /// Builds and evaluates fixed finite inputs for `rows` (1..=`MAX_ROWS`) against `base_cache`
    /// (whose offset must be at least `cfg.window()` so mode C window attention is valid).
    pub fn new(m: &Model, base: &Cache, rows: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&rows),
            "stage probe rows {rows} (want 1..={MAX_ROWS})"
        );
        let start = usize::try_from(crate::decode::position(base)?)?;
        let window = m.cfg.window();
        ensure!(
            start >= window,
            "stage probe needs a cache with offset >= window ({window}), got {start}"
        );
        let r = rows as i32;
        let hc = m.cfg.hc_mult() as i32;
        let dim = m.cfg.dim() as i32;
        let q_lora = m.cfg.text_config.q_lora_rank as i32;
        let heads = m.cfg.heads_local(m.size) as i32;
        let head_dim = m.cfg.head_dim() as i32;
        let mut rng = Rng::new(0x57A6_E000 + rows as u64);

        let h = rng.bf16_array(&[r, hc * dim], 0.1)?;
        let pre = Array::from_slice(&vec![1.0f32 / hc as f32; (r * hc) as usize], &[r, hc]);
        let post = Array::from_slice(&vec![1.0f32 / hc as f32; (r * hc) as usize], &[r, hc]);
        let comb = Array::from_slice(
            &vec![1.0f32 / hc as f32; (r * hc * hc) as usize],
            &[r, hc * hc],
        );
        let a_sub = rng.bf16_array(&[r, dim], 0.1)?;
        // Post-RMSNorm scale (~1.0 RMS) with distinct rows so the router selects distinct experts per row.
        let x_ffn = rng.bf16_array(&[r, dim], 1.0)?;
        let oq = rng.f32_array(&[r, heads * head_dim], 0.1);
        let q = rng.bf16_array(&[r, heads * head_dim], 0.1)?;
        let qr = rng.bf16_array(&[r, q_lora], 0.1)?;

        let mut shared = index::BlockShared::default();
        let (cos_plain, sin_plain) = shared.rope_rows(m, false, start, rows)?;
        let (cos_comp, sin_comp) = shared.rope_rows(m, true, start, rows)?;

        let vocab = m.cfg.vocab().max(1) as u32;
        let id_vec: Vec<u32> = (0..rows).map(|i| (100 + i as u32) % vocab).collect();
        let ids = Array::from_slice(&id_vec, &[r]);

        let mut packed_per_layer = Vec::with_capacity(m.cfg.n_layers());
        let mut compressed_parts = Vec::with_capacity(m.cfg.n_layers());
        let mut compressed_raw = Vec::with_capacity(m.cfg.n_layers());
        let mut last_kv: Option<Array> = None;
        let topk_c = m.cfg.text_config.index_topk;

        for (l, lc) in base.layers.iter().enumerate() {
            let ws = lc.window.shape();
            ensure!(
                ws.len() == 3 && ws[1] as usize >= window,
                "layer {l}: window shape {ws:?} shorter than {window}"
            );
            // Take the last `rows` real packed window rows so scales/values are guaranteed valid and finite.
            let packed = ops::reshape(
                &ops::slice(
                    &lc.window,
                    &[0, ws[1] - r, 0],
                    &[1, ws[1], ws[2]],
                    &[1, 1, 1],
                )?,
                &[r, ws[2]],
            )?;
            packed_per_layer.push(packed);

            let spec = index::layer_spec(&m.cfg, l)?;
            if spec.ratio == 0 {
                compressed_parts.push(None);
                compressed_raw.push(None);
            } else {
                if spec.kv_source {
                    let first = i32::try_from(start / spec.ratio as usize)?;
                    last_kv = Some(prefix(lc.kv.view(), first, "stage probe kv")?);
                }
                let kv = last_kv
                    .as_ref()
                    .with_context(|| format!("layer {l}: ratio > 0 before kv source"))?;
                let n_kv = kv.shape()[1] as usize;
                let c_len = n_kv.min(topk_c);
                let ci_row: Vec<i32> = if c_len == 0 {
                    vec![]
                } else {
                    (0..c_len).map(|i| ((i * n_kv) / c_len) as i32).collect()
                };
                let mut ci_all = Vec::with_capacity(rows * c_len);
                for _ in 0..rows {
                    ci_all.extend_from_slice(&ci_row);
                }
                let ci_block = if c_len == 0 {
                    ops::full(&[1, r, 1], -1.0, Dtype::I32)?
                } else {
                    Array::from_slice(&ci_all, &[1, r, c_len as i32])
                };
                let ci_one = if c_len == 0 {
                    ops::full(&[1, 1, 1], -1.0, Dtype::I32)?
                } else {
                    Array::from_slice(&ci_row, &[1, 1, c_len as i32])
                };
                let parts = CompressedParts::block(kv, &ci_block, rows)?;
                compressed_parts.push(Some(parts));
                compressed_raw.push(Some((kv.clone(), ci_one)));
            }
        }

        let mut to_eval: Vec<&Array> = vec![
            &h, &pre, &post, &comb, &a_sub, &x_ffn, &oq, &q, &qr, &cos_plain, &sin_plain,
            &cos_comp, &sin_comp, &ids,
        ];
        for p in &packed_per_layer {
            to_eval.push(p);
        }
        for cp in compressed_parts.iter().flatten() {
            to_eval.push(cp.indices());
            if let Some(p) = cp.pooled() {
                to_eval.push(p);
            }
        }
        for cr in compressed_raw.iter().flatten() {
            to_eval.push(&cr.0);
            to_eval.push(&cr.1);
        }
        eval(&to_eval)?;

        Ok(Self {
            rows,
            start,
            h,
            pre,
            post,
            comb,
            a_sub,
            x_ffn,
            oq,
            q,
            qr,
            cos_plain,
            sin_plain,
            cos_comp,
            sin_comp,
            ids,
            packed_per_layer,
            compressed_parts,
            compressed_raw,
        })
    }
}

/// Builds one isolated stage across all layers and returns the terminal outputs to evaluate.
/// Uses `async_eval` per layer inside the 40-layer loops to match `Model::trunk`'s pacing and bound memory.
pub fn run_stage(
    m: &Model,
    base: &Cache,
    inp: &StageInputs,
    comm: &dyn Collective,
    stage: Stage,
    kernels: Kernels,
) -> Result<Vec<Array>> {
    let guard = verify_kernels(m)?;
    let k = &guard.2;
    let tiles = kernels == Kernels::Tiles;
    ensure!(
        !stage.uses_kernels() || inp.rows <= kernels.max_rows(),
        "{}: {} rows on {kernels:?} (want 1..={})",
        stage.name(),
        inp.rows,
        kernels.max_rows()
    );
    let n_layers = m.cfg.n_layers();
    let r = inp.rows as i32;
    let window = m.cfg.window();

    match stage {
        Stage::AttnProj => {
            let mut outs = Vec::with_capacity(2 * n_layers);
            for l in 0..n_layers {
                let w = &m.layers[l].attn;
                let (cos, sin) = if m.cfg.compress_ratio(l) > 0 {
                    (&inp.cos_comp, &inp.sin_comp)
                } else {
                    (&inp.cos_plain, &inp.sin_plain)
                };
                let mix = k.attn.mix.mix(
                    &inp.h,
                    &inp.pre,
                    MixWeights {
                        hc_fn: &w.hc_attn_fn,
                        hc_scale: &w.hc_attn_scale,
                        hc_base: &w.hc_attn_base,
                        norm: &w.attn_norm,
                    },
                    None,
                )?;
                let (qa, kv_in) = k.proj.pair(&mix.xq, &w.wq_a, &w.wkv, tiles)?;
                let (_qr, qrq, _packed) = k
                    .attn
                    .attn_mid(&qa, &kv_in, &w.q_norm, &w.kv_norm, cos, sin)?;
                let q = k.proj.wqb_rope(&qrq, &w.wq_b, cos, sin, tiles)?;
                let yq = k.proj.woa(&inp.oq, &w.wo_a_mx, tiles)?;
                let a = comm.sum_partial(&k.proj.wo_b(&yq, &w.wo_b, tiles)?)?;
                async_eval(&[&q, &a])?;
                outs.push(q);
                outs.push(a);
            }
            Ok(outs)
        }
        Stage::AttnCoreC => {
            let mut outs = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                let w = &m.layers[l].attn;
                let (cos, sin) = if m.cfg.compress_ratio(l) > 0 {
                    (&inp.cos_comp, &inp.sin_comp)
                } else {
                    (&inp.cos_plain, &inp.sin_plain)
                };
                let row = inp.packed_per_layer[l].shape()[1];
                let packed3 = ops::reshape(&inp.packed_per_layer[l], &[1, r, row])?;
                let block = ops::concatenate(&[&base.layers[l].window, &packed3], 1)?;
                let oq = k.attn.window_attention(
                    &inp.q,
                    &block,
                    inp.compressed_parts[l].as_ref(),
                    &w.attn_sink,
                    cos,
                    sin,
                )?;
                async_eval(&[&oq])?;
                outs.push(oq);
            }
            Ok(outs)
        }
        Stage::AttnCoreA => {
            let mut outs = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                let w = &m.layers[l].attn;
                let (cos, sin) = if m.cfg.compress_ratio(l) > 0 {
                    (&inp.cos_comp, &inp.sin_comp)
                } else {
                    (&inp.cos_plain, &inp.sin_plain)
                };
                let mut win = base.layers[l].window.clone();
                let cr = inp.compressed_raw[l].as_ref();
                let mut oqs = Vec::with_capacity(inp.rows);
                for j in 0..r {
                    let pos = inp.start + j as usize;
                    let wa = window_append(
                        Some(&win),
                        &index::row2(&inp.packed_per_layer[l], j)?,
                        pos,
                        window,
                    )?;
                    win = wa.slot.clone();
                    let oq = k.split.split_attention(
                        &index::row2(&inp.q, j)?,
                        &wa.kv,
                        cr.map(|c| &c.0),
                        &wa.wi,
                        cr.map(|c| &c.1),
                        &w.attn_sink,
                        &index::row2(cos, j)?,
                        &index::row2(sin, j)?,
                    )?;
                    oqs.push(ops::reshape(&oq, &[1, -1])?);
                }
                let oq = ops::concatenate(&oqs.iter().collect::<Vec<_>>(), 0)?;
                async_eval(&[&oq])?;
                outs.push(oq);
            }
            Ok(outs)
        }
        Stage::CompressorIndexer => {
            let mut cache = base.clone();
            let mut shared = index::BlockShared::default();
            let start32 = u32::try_from(inp.start)?;
            let mut outs = Vec::new();
            for (l, lc) in cache.layers.iter_mut().enumerate().take(n_layers) {
                let spec = index::layer_spec(&m.cfg, l)?;
                if spec.ratio == 0 || index::reuses_parts(&spec) {
                    continue;
                }
                index::block_step(m, k, l, &inp.x_ffn, &inp.qr, None, start32, lc, &mut shared)?;
                if let Some(parts) = shared.parts.as_ref() {
                    let ci = parts.indices().clone();
                    if let Some(pooled) = parts.pooled() {
                        let p = pooled.clone();
                        async_eval(&[&ci, &p])?;
                        outs.push(p);
                    } else {
                        async_eval(&[&ci])?;
                    }
                    outs.push(ci);
                }
            }
            Ok(outs)
        }
        Stage::FfnMix => {
            let mut outs = Vec::with_capacity(2 * n_layers);
            let d = k.ffn.dims();
            for layer in m.layers.iter().take(n_layers) {
                let w = &layer.ffn;
                let mx = k.attn.mix.mix(
                    &inp.h,
                    &inp.pre,
                    MixWeights {
                        hc_fn: &w.hc_ffn_fn,
                        hc_scale: &w.hc_ffn_scale,
                        hc_base: &w.hc_ffn_base,
                        norm: &w.ffn_norm,
                    },
                    Some(Posted {
                        sub: &inp.a_sub,
                        post: &inp.post,
                        comb: &inp.comb,
                    }),
                )?;
                let h3 = k.ffn.hc_post(&inp.a_sub, &mx.h, &mx.post, &mx.comb)?;
                let h3 = ops::reshape(&h3, &[r, d.hc * d.dim])?;
                async_eval(&[&h3, &mx.x])?;
                outs.push(h3);
                outs.push(mx.x);
            }
            Ok(outs)
        }
        Stage::FfnMoe => {
            let mut outs = Vec::with_capacity(n_layers);
            for layer in m.layers.iter().take(n_layers) {
                let w = &layer.ffn;
                let f = k.ffn.moe(&inp.x_ffn, &MoeWeights::of(w), tiles)?;
                let f = comm.sum_partial(&f)?;
                async_eval(&[&f])?;
                outs.push(f);
            }
            Ok(outs)
        }
        Stage::HeadGreedy | Stage::HeadSampled => {
            let rows = Rows {
                h: inp.h.clone(),
                pre: inp.pre.clone(),
            };
            let head_x = head::head_input(m, k, &rows)?;
            let half_rows = u32::try_from(m.head_half.shape()[0])?;
            let first = u32::try_from(comm.rank())? * half_rows;
            let half = head::half_logits(&head_x, &m.head_half, &[], first)?;
            let sampling =
                (stage == Stage::HeadSampled).then_some((SAMPLED_TEMPERATURE, SAMPLED_TOP_P));
            m.probe_head(&half, &inp.ids, comm, sampling)
        }
        Stage::Engram => {
            let history = base.layers[0].history.clone();
            let fresh = history.shape().last() == Some(&0);
            let (new_history, block) = engram::prepare(m, &inp.ids, (!fresh).then_some(&history))?;
            let mut h = inp.h.clone();
            for &l in m.cfg.engram_layers() {
                h = engram::run(m, &k.proj, l, &h, &block, comm)?;
            }
            Ok(vec![h, new_history])
        }
        Stage::AttnMix => {
            let mut outs = Vec::with_capacity(2 * n_layers);
            for layer in m.layers.iter().take(n_layers) {
                let w = &layer.attn;
                let mix = k.attn.mix.mix(
                    &inp.h,
                    &inp.pre,
                    MixWeights {
                        hc_fn: &w.hc_attn_fn,
                        hc_scale: &w.hc_attn_scale,
                        hc_base: &w.hc_attn_base,
                        norm: &w.attn_norm,
                    },
                    None,
                )?;
                async_eval(&[&mix.xq, &mix.comb])?;
                outs.push(mix.xq);
                outs.push(mix.comb);
            }
            Ok(outs)
        }
        Stage::FfnRouter => {
            let mut outs = Vec::with_capacity(2 * n_layers);
            for layer in m.layers.iter().take(n_layers) {
                let (scores, xq) = k.ffn.gate(&inp.x_ffn, &MoeWeights::of(&layer.ffn))?;
                async_eval(&[&scores, &xq])?;
                outs.push(scores);
                outs.push(xq);
            }
            Ok(outs)
        }
        Stage::HeadPlainGreedy | Stage::HeadPlainSampled => {
            let rows = Rows {
                h: inp.h.clone(),
                pre: inp.pre.clone(),
            };
            let x = crate::batch::head_input(m, &rows)?;
            let half = head::half_logits(&x, &m.head_half, &[], 0)?;
            let logits = head::gather(&half, comm)?;
            let sampled = stage == Stage::HeadPlainSampled;
            let params = vec![
                if sampled {
                    (SAMPLED_TEMPERATURE, SAMPLED_TOP_P)
                } else {
                    (0.0, 1.0)
                };
                inp.rows
            ];
            let us: Vec<f32> = (0..inp.rows)
                .map(|j| (j as f32 + 0.5) / inp.rows as f32)
                .collect();
            let token = ops::astype(
                &sample::pick_token_rows(&logits, &params, &Array::from_slice(&us, &[r]))?,
                Dtype::U32,
            )?;
            let v = logits.shape()[1];
            let mut outs = vec![token.clone()];
            for j in 0..r {
                let row = ops::reshape(&ops::slice(&logits, &[j, 0], &[j + 1, v], &[1, 1])?, &[v])?;
                let t = ops::reshape(&ops::slice(&token, &[j], &[j + 1], &[1])?, &[])?;
                outs.push(ops::subtract(
                    &ops::take(&row, &t, 0)?,
                    &ops::logsumexp(&row, 0, false)?,
                )?);
                if sampled {
                    outs.push(sample::finite(&row)?);
                }
            }
            Ok(outs)
        }
    }
}

/// Estimated bytes read from weights and cache by `stage` across all layers for `rows` rows.
pub fn stage_bytes(m: &Model, base: &Cache, rows: usize, stage: Stage) -> u64 {
    let n_layers = m.cfg.n_layers();
    let r = rows as u64;
    let topk = m.cfg.text_config.num_experts_per_tok as u64;
    let topk_c = m.cfg.text_config.index_topk as u64;

    match stage {
        Stage::AttnProj => (0..n_layers)
            .map(|l| {
                let w = &m.layers[l].attn;
                array_bytes(&w.attn_norm)
                    + array_bytes(&w.hc_attn_fn)
                    + array_bytes(&w.hc_attn_base)
                    + array_bytes(&w.hc_attn_scale)
                    + array_bytes(&w.q_norm)
                    + array_bytes(&w.kv_norm)
                    + proj_bytes(&w.wq_a)
                    + proj_bytes(&w.wkv)
                    + proj_bytes(&w.wq_b)
                    + proj_bytes(&w.wo_a_mx)
                    + proj_bytes(&w.wo_b)
            })
            .sum(),
        Stage::AttnCoreC | Stage::AttnCoreA => {
            let mut total = 0u64;
            let mut last_kv_rows = 0u64;
            let mut last_kv_row_bytes = 0u64;
            for (l, lc) in base.layers.iter().enumerate() {
                let w = &m.layers[l].attn;
                total += array_bytes(&w.attn_sink);
                let win_bytes = array_bytes(&lc.window);
                let ratio = m.cfg.compress_ratio(l);
                if ratio > 0 && m.cfg.kv_source_layers().contains(&l) {
                    let s = lc.kv.view().shape();
                    last_kv_rows = s.get(1).copied().unwrap_or(0).max(0) as u64;
                    last_kv_row_bytes = s.get(2).copied().unwrap_or(0).max(0) as u64;
                }
                let comp_bytes = if ratio > 0 {
                    last_kv_rows.min(topk_c) * last_kv_row_bytes
                } else {
                    0
                };
                total += r * (win_bytes + comp_bytes);
            }
            total
        }
        Stage::CompressorIndexer => {
            let mut total = 0u64;
            let mut last_idx_bytes = 0u64;
            let mut last_idx_row_bytes = 0u64;
            let cand_rows = (m.index.cfg.candidate_blocks * m.index.cfg.block).max(0) as u64;
            for (l, lc) in base.layers.iter().enumerate() {
                let Ok(spec) = index::layer_spec(&m.cfg, l) else {
                    continue;
                };
                if spec.ratio == 0 || index::reuses_parts(&spec) {
                    continue;
                }
                let w = &m.layers[l].attn;
                if spec.kv_source {
                    if let Some(c) = &w.compressor {
                        total += array_bytes(&c.norm);
                        if spec.ratio == 1 {
                            total += array_bytes(&c.wkv);
                        } else {
                            total += c.wkv32.as_ref().map_or(0, array_bytes);
                            total += c.wgate32.as_ref().map_or(0, array_bytes);
                        }
                    }
                    let s = lc.index_k.view().shape();
                    last_idx_row_bytes = s.get(2).copied().unwrap_or(0).max(0) as u64;
                    last_idx_bytes = array_bytes(lc.index_k.view());
                }
                if let Some(sel) = spec.selection {
                    if let Some(iw) = &w.indexer {
                        total += proj_bytes(&iw.wq_b) + array_bytes(&iw.weights_proj);
                        if let Some(wk) = &iw.wk {
                            total += array_bytes(wk);
                        }
                        if let Some(kn) = &iw.k_norm {
                            total += array_bytes(kn);
                        }
                    }
                    total += match sel {
                        Selection::Full | Selection::FullWithBlocks => last_idx_bytes,
                        Selection::Candidates => {
                            last_idx_bytes.min(r * cand_rows * last_idx_row_bytes)
                        }
                    };
                }
            }
            total
        }
        Stage::FfnMix => (0..n_layers)
            .map(|l| {
                let w = &m.layers[l].ffn;
                array_bytes(&w.ffn_norm)
                    + array_bytes(&w.hc_ffn_fn)
                    + array_bytes(&w.hc_ffn_base)
                    + array_bytes(&w.hc_ffn_scale)
            })
            .sum(),
        Stage::FfnMoe => (0..n_layers)
            .map(|l| {
                let w = &m.layers[l].ffn;
                array_bytes(&w.gate_weight)
                    + array_bytes(&w.gate_bias)
                    + shared_expert_bytes(m, l)
                    + r * topk * one_expert_bytes(m, l)
            })
            .sum(),
        Stage::HeadGreedy | Stage::HeadSampled => array_bytes(&m.norm) + array_bytes(&m.head_half),
        Stage::Engram => m
            .engram
            .layers
            .iter()
            .map(|ly| array_bytes(&ly.w) + array_bytes(&ly.s) + array_bytes(&ly.weight))
            .sum(),
        Stage::AttnMix => (0..n_layers)
            .map(|l| {
                let w = &m.layers[l].attn;
                array_bytes(&w.attn_norm)
                    + array_bytes(&w.hc_attn_fn)
                    + array_bytes(&w.hc_attn_base)
                    + array_bytes(&w.hc_attn_scale)
            })
            .sum(),
        Stage::FfnRouter => (0..n_layers)
            .map(|l| array_bytes(&m.layers[l].ffn.gate_weight))
            .sum(),
        Stage::HeadPlainGreedy | Stage::HeadPlainSampled => {
            array_bytes(&m.norm) + array_bytes(&m.head_half)
        }
    }
}

/// Prepared inputs for the grouped-MoE proxy: `rows` rows with exactly `distinct` distinct routed experts per layer.
pub struct GroupedMoeInputs {
    pub rows: usize,
    pub distinct: usize,
    /// bf16 [1, rows, dim]
    x: Array,
    /// Per-layer injected routes: `(idx u32 [1, rows, topk], weights f32 [1, rows, topk])`.
    routes: Vec<(Array, Array)>,
}

/// Generates `rows * topk` expert IDs in `0..n_experts` such that every row has `topk` pairwise-distinct
/// experts and the union across all `rows` rows has exactly `distinct` distinct experts.
pub(crate) fn injected_route_ids(
    rows: usize,
    topk: usize,
    distinct: usize,
    n_experts: usize,
    layer: usize,
) -> Result<Vec<u32>> {
    ensure!(rows >= 1 && topk >= 1, "rows={rows} topk={topk}");
    ensure!(
        distinct >= topk && distinct <= rows * topk && distinct <= n_experts,
        "distinct={distinct} out of range [{topk}..={}] (n_experts={n_experts})",
        (rows * topk).min(n_experts)
    );
    let shift = (layer * 7) % n_experts;
    let mut out = Vec::with_capacity(rows * topk);
    for b in 0..rows {
        for t in 0..topk {
            let slot = (b * topk + t) % distinct;
            out.push(((slot + shift) % n_experts) as u32);
        }
    }
    Ok(out)
}

impl GroupedMoeInputs {
    pub fn new(m: &Model, rows: usize, distinct: usize) -> Result<Self> {
        let topk = m.cfg.text_config.num_experts_per_tok;
        let n_experts = m.cfg.text_config.n_routed_experts;
        let dim = m.cfg.dim() as i32;
        let route_scale = m.cfg.text_config.routed_scaling_factor as f32;
        ensure!(
            rows >= 1 && rows * topk < 1024,
            "grouped-MoE proxy uses the native block kernels (< 1024 routes), got {rows}*{topk}"
        );
        let mut rng = Rng::new(0x600D_E000 + (rows as u64) * 100 + distinct as u64);
        let x = rng.bf16_array(&[1, rows as i32, dim], 1.0)?;
        let w_val = route_scale / topk as f32;
        let w_vec = vec![w_val; rows * topk];
        let mut routes = Vec::with_capacity(m.cfg.n_layers());
        let mut to_eval: Vec<Array> = Vec::with_capacity(1 + 2 * m.cfg.n_layers());
        to_eval.push(x.clone());
        for l in 0..m.cfg.n_layers() {
            let ids_vec = injected_route_ids(rows, topk, distinct, n_experts, l)?;
            let idx = Array::from_slice(&ids_vec, &[1, rows as i32, topk as i32]);
            let weights = Array::from_slice(&w_vec, &[1, rows as i32, topk as i32]);
            to_eval.push(idx.clone());
            to_eval.push(weights.clone());
            routes.push((idx, weights));
        }
        eval(&to_eval.iter().collect::<Vec<_>>())?;
        Ok(Self {
            rows,
            distinct,
            x,
            routes,
        })
    }
}

/// Runs the prefill sorted native-block MoE path (`mxfp4_gather_qmm_pair_concat_blocks` + `paired_swiglu` +
/// `mxfp4_gather_qmm_blocks` + shared expert + `unpermute_reduce` + `sum_partial`) across all layers with
/// `inp`'s injected routes. Each distinct expert is read once per layer.
pub fn run_grouped_moe(
    m: &Model,
    inp: &GroupedMoeInputs,
    comm: &dyn Collective,
) -> Result<Vec<Array>> {
    let gk = grouped_kernels(m)?;
    let dim = m.cfg.dim() as i32;
    let k = i32::try_from(m.cfg.text_config.num_experts_per_tok)?;
    let k_u32 = Array::from_slice(&[k as u32], &[]);
    let rows = i32::try_from(inp.rows)?;
    let n_layers = m.cfg.n_layers();
    let mut outs = Vec::with_capacity(n_layers);

    for l in 0..n_layers {
        let w = &m.stages.ffn_w[l];
        let (idx_in, weights_in) = &inp.routes[l];
        let q = gk.act.call(&inp.x)?;
        // Shared expert (prefill dense MXFP8 path).
        let s_gate = gk.kernels.gemv.project(&q, &w.shared_experts_w1)?;
        let s_up = gk.kernels.gemv.project(&q, &w.shared_experts_w3)?;
        let s_y = gk.kernels.swiglu(&s_gate, &s_up, None, &gk.limit)?;
        let shared = gk.kernels.gemv.project(&s_y, &w.shared_experts_w2)?;

        // Sorted native block-kernel path (each distinct expert read once).
        let flat = ops::reshape(idx_in, &[-1])?;
        let order = ops::argsort(&flat, 0)?;
        let inverse = ops::argsort(&order, 0)?;
        let token = ops::floor_divide(&order, &k_u32)?;
        let ids = ops::take(&flat, &order, 0)?;
        let weights = ops::take(&ops::reshape(weights_in, &[-1])?, &order, 0)?;
        let gathered_x = ops::take(&ops::reshape(&q, &[-1, dim])?, &token, 0)?;
        let selected = ops::expand_dims(&gathered_x, &[1])?;

        let (meta, count) = gk.kernels.block_list(&ids)?;
        let (w1, w3, w2) = (&w.experts_w1, &w.experts_w3, &w.experts_w2);
        let pair = qmm::mxfp4_gather_qmm_pair_concat_blocks(
            &selected,
            &w1.weight,
            &w1.scales,
            &w3.weight,
            &w3.scales,
            &meta,
            &count,
            BLOCK_VARIANT,
        )?;
        let y = gk.kernels.paired_swiglu(&pair, Some(&weights), &gk.limit)?;
        let routed =
            qmm::mxfp4_gather_qmm_blocks(&y, &w2.weight, &w2.scales, &meta, &count, BLOCK_VARIANT)?;
        let combined = gk.kernels.unpermute_reduce(&routed, &inverse, &shared, k)?;
        let partial = ops::reshape(&combined, &[rows, dim])?;
        let summed = comm.sum_partial(&partial)?;
        async_eval(&[&summed])?;
        outs.push(summed);
    }
    Ok(outs)
}

/// Bytes read by the grouped-MoE proxy across all layers for `distinct` distinct routed experts + shared expert.
pub fn grouped_moe_bytes(m: &Model, distinct: usize) -> u64 {
    let d = distinct as u64;
    (0..m.cfg.n_layers())
        .map(|l| shared_expert_bytes(m, l) + d * one_expert_bytes(m, l))
        .sum()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use leo_mlx::eval;
    use leo_tp::Identity;

    use super::*;
    use crate::dspark::verify::tests::{Case, model};
    use crate::kernels::attn::tests::floats;

    fn all_finite(arrays: &[Array]) -> bool {
        arrays.iter().all(|a| match a.dtype() {
            Dtype::F32 | Dtype::BF16 => floats(a).iter().all(|x| x.is_finite()),
            _ => true,
        })
    }

    #[test]
    fn stages_run_at_r1_r8_and_r32() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let case = Case::open("300-random");
        let base = case.prefill(&m.cfg);
        let comm = Identity::new(0, 1);

        for r in [1usize, 8, MAX_ROWS] {
            let inp = StageInputs::new(&m, &base, r).unwrap();
            for &stage in &Stage::ALL {
                if stage == Stage::HeadSampled && r < 2 {
                    assert!(run_stage(&m, &base, &inp, &comm, stage, Kernels::Rows).is_err());
                    continue;
                }
                let bytes = stage_bytes(&m, &base, r, stage);
                assert!(bytes > 0, "stage {} R{r} bytes == 0", stage.name());
                let ks: Vec<Kernels> = if stage.uses_kernels() {
                    [Kernels::Rows, Kernels::Tiles]
                        .into_iter()
                        .filter(|k| {
                            let fits = r <= k.max_rows();
                            if !fits {
                                assert!(run_stage(&m, &base, &inp, &comm, stage, *k).is_err());
                            }
                            fits
                        })
                        .collect()
                } else {
                    vec![Kernels::Rows]
                };
                for k in ks {
                    let outs = run_stage(&m, &base, &inp, &comm, stage, k).unwrap();
                    assert!(
                        !outs.is_empty(),
                        "stage {} R{r} {k:?}: no outputs",
                        stage.name()
                    );
                    eval(&outs.iter().collect::<Vec<_>>()).unwrap();
                    assert!(
                        all_finite(&outs),
                        "stage {} R{r} {k:?}: non-finite output",
                        stage.name()
                    );
                }
            }
        }
    }

    #[test]
    fn batch_diag_stages_are_off_by_default_and_never_summed() {
        for s in Stage::BATCH_DIAG {
            assert!(
                !Stage::ALL.contains(&s) && !s.in_greedy_closure(),
                "{}",
                s.name()
            );
            if let Some(p) = s.nested_in() {
                assert!(!s.in_plain_greedy_closure() && p.in_plain_greedy_closure());
            }
        }
        assert_eq!(Stage::AttnMix.nested_in(), Some(Stage::AttnProj));
        assert_eq!(Stage::FfnRouter.nested_in(), Some(Stage::FfnMoe));
        assert!(!Stage::HeadPlainSampled.in_plain_greedy_closure());
    }

    #[test]
    fn batch_diag_stages_run_at_b4() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let base = Case::open("300-random").prefill(&m.cfg);
        let comm = Identity::new(0, 1);
        let inp = StageInputs::new(&m, &base, 4).unwrap();
        for s in Stage::BATCH_DIAG {
            assert!(stage_bytes(&m, &base, 4, s) > 0, "{}", s.name());
            let outs = run_stage(&m, &base, &inp, &comm, s, Kernels::Rows).unwrap();
            eval(&outs.iter().collect::<Vec<_>>()).unwrap();
            assert!(all_finite(&outs), "{}: non-finite", s.name());
        }
    }

    #[test]
    fn grouped_moe_proxy_runs_and_controls_distinct_count() {
        let _g = leo_mlx::test::gpu_lock();
        let m = model();
        let comm = Identity::new(0, 1);
        let topk = m.cfg.text_config.num_experts_per_tok;
        let ne = m.cfg.text_config.n_routed_experts;

        // Verify injected route distinctness invariant for several (B, D).
        for &(b, d) in &[
            (1, topk),
            (2, topk),
            (2, 2 * topk),
            (4, 18),
            (6, 24),
            (6, 36),
        ] {
            let d = d.min(b * topk).min(ne);
            if d < topk {
                continue;
            }
            for layer in [0, 1, 7] {
                let ids = injected_route_ids(b, topk, d, ne, layer).unwrap();
                assert_eq!(ids.len(), b * topk);
                let union: HashSet<u32> = ids.iter().copied().collect();
                assert_eq!(union.len(), d, "B={b} D={d} layer={layer}");
                for row in ids.chunks_exact(topk) {
                    let row_set: HashSet<u32> = row.iter().copied().collect();
                    assert_eq!(row_set.len(), topk, "duplicate expert within row");
                }
            }
        }

        // Run the actual kernels on the reduced model for two distinct counts at B=2 and B=6.
        for &(b, d) in &[
            (2, topk),
            (2, (2 * topk).min(ne)),
            (6, topk),
            (6, (6 * topk).min(ne)),
        ] {
            let inp = GroupedMoeInputs::new(&m, b, d).unwrap();
            let outs = run_grouped_moe(&m, &inp, &comm).unwrap();
            assert_eq!(outs.len(), m.cfg.n_layers());
            eval(&outs.iter().collect::<Vec<_>>()).unwrap();
            assert!(all_finite(&outs), "grouped_moe B={b} D={d}: non-finite");
            assert!(grouped_moe_bytes(&m, d) > 0);
        }
        assert!(grouped_moe_bytes(&m, (2 * topk).min(ne)) > grouped_moe_bytes(&m, topk));
    }
}
