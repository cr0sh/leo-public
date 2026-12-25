//! The DSpark draft (docs/dspark.md sections 2.4, 3, 5, 8): the reference runtime's draft, both ranks drafting
//! alike.
//!
//! - **Weights** (split draft stages, the reference runtime's `split_stage`): the three stages
//!   `language_model.mtp.{0,1,2}` of a model dir with the stages (test-draft), cut as oMLX's `loading.tensor_slice`
//!   cuts a target layer: query heads (`wq_b` rows, the sink), output groups (`wo_a` rows), `wo_b` input columns, the
//!   routed and shared experts' neurons (`w1` / `w3` rows, `w2` input columns). Replicated: `wq_a`, `wkv` and the norms
//!   (so the rings are the whole stages'), the hyper-connection mixes, the MoE gate, stage 0's `main_proj` /
//!   `main_norm`, the last stage's norm and Markov head. The target's embedding and this rank's head rows are the
//!   model's.
//! - **A stage** (folded draft stages, the reference runtime's `_folded`): the mixes, norms, `hc_post` and the MoE on
//!   the decode kernels of K rows; the attention (`omlx:patches/deepseek_v41/dspark.py` `DSparkAttention`) as MLX ops,
//!   for one stream with the steps around MLX's products fused (`kernels::draft_stage`); the attention's and the MoE's
//!   partials summed over the collective (K messages each: six sums per draft pass).
//! - **Head**: `norm(hc_pre(h, pre))`, this rank's vocabulary rows, one `all_gather` joined in rank order
//!   (split draft head, the reference runtime's head `project`).
//! - **Sampling** (`batch_generator._dspark_next_drafts`, the reference runtime's `sample_drafts`): per
//!   draft row the Markov head's bias of the previous token, the logit biases, log-probabilities, argmax; then
//!   the keep rule (the reference runtime's `draft_keep`) from two drafts on. Sampled requests ([`DraftPick::Sampled`])
//!   draw each draft from the sampling distribution of its row with a host uniform instead of the argmax, and keep
//!   those rows (q).
//! - **Rings** (`deepseek_v4_dspark.DSparkContextCache`): per stage the act-quantized, rotated `kv_norm(wkv(x))` of
//!   the committed positions' `main_norm(main_proj(taps))`, the last 128 in physical slot `position % 128` once
//!   full. Only committed positions enter, so the rings are never rolled back.
//! - **Prepared block** (prepared next block, the reference runtime's `prepare_block`): from the verify's R tap rows
//!   and the in-graph accepted count m, queued before the host read: the committed rows once per row class
//!   (`committed_rows`), merged into the full rings where the row index is <= m (`merge_rows`), the block's RoPE
//!   rows gathered by m (`draft_rope`), the draft and the sampling loop; `adopt` commits its rings.
//! - **Several streams** ([`Draft::prepare_batch`], [`Draft::draft_batch`]; the pass itself in `batch`): one
//!   pass for all streams; `prepare_with` / `draft_with` are that pass with one stream, and with several each stream's
//!   block is its single-stream one up to the rounding of the merged sums (`batch` module docs).
//!
//! Every MXFP8 projection is `QuantizedProjection`'s: fp8 act-quant of the input, then `gemv.mxfp8_gemv`'s kernels
//! where oMLX takes them (one row: N % 8 = 0, N <= 8192, K >= 4096; 4 or 5 rows), else MLX's `quantized_matmul`
//! (`kernels::prefill_ffn::Mxfp8Gemv::project`). The rounding of a projection thus depends on its row count: a
//! prompt call is projected whole (`prime`) and the committed rows by row class (1; 2 ... 5; 6 or more).

pub(crate) mod batch;

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use leo_mlx::{Array, Dtype, eval, ops};
use leo_tp::Collective;
use leo_weights::WeightSource;

use crate::Model;
use crate::config::{Config, QuantMode};
use crate::decode::rope::{Rope, RopeParams};
use crate::dspark::shortlist::{Rows, Shortlist};
use crate::dspark::survival;
use crate::kernels::draft_stage::check_pair_scales;
use crate::kernels::dspark_draft::{DraftDims, DraftKernels};
use crate::kernels::dspark_verify::attn::MixWeights;
use crate::kernels::dspark_verify::native_head::NativeHead;
use crate::kernels::engram::Fp8Act;
use crate::kernels::ffn::Mx;
use crate::kernels::prefill_ffn::Mxfp8Gemv;
use crate::load::{Proj, woa_mxfp8};

/// The keep rule's fit: P(draft j accepted | the earlier ones were) = sigmoid(b0 + b1 lp_j + b2 log(1 - e^lp_j))
/// of draft j's top log-probability (the reference runtime's `KEEP_FIT`).
pub const KEEP_FIT: [f32; 3] = [-0.2948, 0.9149, -0.6451];
/// The keep rule: drafts are kept while the product of their acceptance probabilities is >= KEEP_TAU (the reference
/// runtime's `KEEP_TAU`).
pub const KEEP_TAU: f32 = 0.45;

const PREFIX: &str = "language_model.mtp.";

/// The draft fields of `config.json`'s `text_config` (`dspark_*`, `num_nextn_predict_layers`).
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub struct DraftConfig {
    /// The largest draft depth K (`dspark_block_size`).
    pub dspark_block_size: usize,
    /// The token of the block's rows after the anchor (`dspark_noise_token_id`).
    pub dspark_noise_token_id: u32,
    /// The target layers whose inputs are the taps (`dspark_target_layer_ids`: 37, 38, 39).
    pub dspark_target_layer_ids: Vec<usize>,
    /// The Markov head's rank (`dspark_markov_rank`).
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_num_experts_per_tok: usize,
    /// The draft stages (`num_nextn_predict_layers`).
    pub num_nextn_predict_layers: usize,
}

impl DraftConfig {
    /// From `<dir>/config.json`; Err when the model dir has no DSpark stages (`preserve_mtp` false).
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let text = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let v: serde_json::Value = serde_json::from_str(&text)?;
        ensure!(
            v["omlx_deepseek_v41"]["preserve_mtp"].as_bool() == Some(true),
            "{} has no DSpark stages (preserve_mtp)",
            dir.display()
        );
        let c: Self = serde_json::from_value(v["text_config"].clone())
            .with_context(|| format!("the dspark fields of {}", p.display()))?;
        ensure!(
            c.num_nextn_predict_layers >= 1 && c.dspark_block_size >= 1,
            "dspark config {c:?}"
        );
        Ok(c)
    }
}

/// One stage's weights (this rank's share where split).
struct Stage {
    attn_norm: Array,
    ffn_norm: Array,
    hc_attn: [Array; 3],
    hc_ffn: [Array; 3],
    wq_a: Mx,
    q_norm: Array,
    wq_b: Mx,
    wkv: Mx,
    kv_norm: Array,
    attn_sink: Array,
    wo_a: Array,
    /// `wo_a` as MXFP8, for one stream's 1 to 5 rows: derived at load, which refuses one that does not hold every bit.
    wo_a_mx: Mx,
    wo_b: Mx,
    gate: Array,
    gate_bias: Array,
    w1: Mx,
    w3: Mx,
    w2: Mx,
    sw1: Mx,
    sw3: Mx,
    sw2: Mx,
}

/// The draft: its three split stages, `main_proj` / `main_norm`, the last stage's norm and Markov head, and the
/// target's embedding and this rank's head rows (shared with the model).
pub struct Draft {
    pub dc: DraftConfig,
    stages: Vec<Stage>,
    main_proj: Mx,
    main_norm: Array,
    norm: Array,
    markov_embed: Array,
    markov_head: Array,
    /// The confidence head bf16 [1, dim + Markov rank].
    confidence: Array,
    embed: Array,
    head: Array,
    /// What a request that runs alone drafts from ([`DraftPick::Listed`]); None for a vocabulary it was not made for.
    shortlist: Option<Shortlist>,
    k: DraftKernels,
    /// The head of batched passes on the tensor unit, once every rank qualified (`Model::qualify_tensor_unit`).
    pub(crate) native_head: Option<NativeHead>,
    fp8: Fp8Act,
    gemv: Mxfp8Gemv,
    rope: Rope,
    window: usize,
    heads: usize,
    head_dim: usize,
    o_groups: usize,
}

/// The three stages' draft rings (`DSparkContextCache`): keys [1, 1, n <= window, head_dim] bf16 each, in
/// chronological order until full, then in physical slot `position % window`; the next position (offset).
#[derive(Clone)]
pub struct Rings {
    window: usize,
    offset: i64,
    keys: Vec<Option<Array>>,
}

impl Rings {
    /// The next position: the cache offset when the rings follow the target.
    pub fn offset(&self) -> i64 {
        self.offset
    }

    /// Each stage's keys (None while empty).
    pub fn keys(&self) -> &[Option<Array>] {
        &self.keys
    }

    fn full(&self) -> bool {
        self.offset >= self.window as i64
            && self.keys.iter().all(|k| {
                k.as_ref()
                    .is_some_and(|k| k.shape()[2] == self.window as i32)
            })
    }

    /// Whether a block can be prepared from a verify of `rows` rows.
    fn takes(&self, rows: usize) -> bool {
        self.full() && rows < self.window
    }

    /// `DSparkContextCache.append` of each stage's new keys [1, 1, n, D] at position `start`.
    fn append(&mut self, new: Vec<Array>, start: i64) -> Result<()> {
        ensure!(
            new.len() == self.keys.len(),
            "ring append of {} stages",
            new.len()
        );
        let size = self.window as i32;
        let empty = self.keys[0].is_none();
        ensure!(
            empty || self.offset == start,
            "DSpark context is not contiguous: rings at {}, append at {start}",
            self.offset
        );
        let n = new[0].shape()[2];
        let offset = if empty { start } else { self.offset };
        let next_offset = offset + i64::from(n);
        for (slot, rows) in self.keys.iter_mut().zip(new) {
            let mut next = match slot {
                None => rows,
                Some(k) => ops::concatenate(&[&chronological(k, offset, size)?, &rows], 2)?,
            };
            let len = next.shape()[2];
            if len > size {
                next = axis2(&next, len - size, len)?;
            }
            *slot = Some(physical(&next, next_offset, size)?);
        }
        self.offset = next_offset;
        Ok(())
    }
}

/// Slots [a, b) of axis 2 of [1, 1, n, D].
fn axis2(x: &Array, a: i32, b: i32) -> Result<Array> {
    let s = x.shape();
    ops::slice(x, &[0, 0, a, 0], &[s[0], s[1], b, s[3]], &[1, 1, 1, 1])
}

/// `DSparkContextCache._chronological`: a full physical ring from oldest to newest.
fn chronological(v: &Array, offset: i64, size: i32) -> Result<Array> {
    if v.shape()[2] < size || offset <= i64::from(size) {
        return Ok(v.clone());
    }
    let cutoff = (offset % i64::from(size)) as i32;
    if cutoff == 0 {
        return Ok(v.clone());
    }
    ops::concatenate(&[&axis2(v, cutoff, size)?, &axis2(v, 0, cutoff)?], 2)
}

/// `DSparkContextCache._physical`: chronological entries into slots `position % size`.
fn physical(v: &Array, offset: i64, size: i32) -> Result<Array> {
    if v.shape()[2] < size {
        return Ok(v.clone());
    }
    let cutoff = (offset % i64::from(size)) as i32;
    if cutoff == 0 {
        return Ok(v.clone());
    }
    let split = size - cutoff;
    ops::concatenate(&[&axis2(v, split, size)?, &axis2(v, 0, split)?], 2)
}

/// A draft block: the drafts, their log-probability rows and keep count, and (prepared) the merged ring keys.
#[derive(Clone)]
pub struct DraftBlock {
    /// u32 [depth].
    pub drafts: Array,
    /// f32 [V] per draft: the sampling loop's log-probabilities (greedy only; empty when sampled).
    pub lps: Vec<Array>,
    /// The verify width 1 ... depth, one i32: the keep rule's, or [`Draft::by_survival`]'s; depth >= 2 only.
    pub keep: Option<Array>,
    /// f32 [depth]: each draft's `max(lp)` (the keep rule's unclamped input), depth >= 2 only.
    pub conf: Option<Array>,
    /// f32 [depth, V]: the draft logits before the Markov bias; of a block whose head scores the shortlist only
    /// ([`Rows::List`]), its tokens' logits as the ranks join them.
    pub logits: Array,
    /// Each stage's output: h bf16 [depth, hc, dim], pre f32 [depth, hc].
    pub stages: Vec<(Array, Array)>,
    /// f32 [depth, V]: the distributions the drafts were drawn from (not greedy): row j is the sampling distribution
    /// (`dspark::sample`) of draft j's biased logits, of a listed block's entries, the q of the verify's accept rule.
    pub probs: Option<Array>,
    /// f32 [depth]: the confidence head's logits, only of a block that got them ([`Draft::with_confidence`]).
    pub head: Option<Array>,
    /// The rows the head scored for a block drawn from the shortlist ([`DraftPick::Listed`]); None of any other.
    pub listed: Option<Rows>,
    /// A prepared block's ring keys with its committed rows merged in, and the rings' offset it was prepared at
    /// (`adopt` commits them to rings still at that offset).
    rings: Option<(Vec<Array>, i64)>,
}

/// How the sampling loop picks each draft: the request's sampling.
#[derive(Clone, Copy, Debug)]
pub enum DraftPick<'a> {
    /// The reference runtime's argmax of each row.
    Greedy,
    /// Draft j is drawn at `uniforms[j]` from q_j, the sampling distribution (`dspark::sample`) of row j's biased
    /// logits at `temperature` and `top_p`; `uniforms` holds at least `depth` host uniforms.
    Sampled {
        temperature: f32,
        top_p: f32,
        uniforms: &'a [f32],
    },
    /// As `Sampled`, from the entries of the draft's [`Shortlist`] instead of the whole vocabulary; the head scores
    /// `rows`. For a block of one stream without logit biases.
    Listed {
        temperature: f32,
        top_p: f32,
        uniforms: &'a [f32],
        rows: Rows,
    },
}

/// One stream's prepared next block in [`Draft::prepare_batch`]: the arguments of [`Draft::prepare_with`].
#[derive(Clone, Copy)]
pub struct PrepareReq<'a> {
    pub rings: &'a Rings,
    /// bf16 [1, R, taps * dim]: the verify's tap rows.
    pub taps: &'a Array,
    /// i32 [1]: the in-graph accepted count.
    pub accepted: &'a Array,
    /// The in-graph anchor (targets[m]), [1] or [].
    pub anchor: &'a Array,
    pub depth: usize,
    pub biases: &'a [(u32, f32)],
    pub pick: DraftPick<'a>,
    /// The ring keys of all R tap rows where the verify made them ([`Draft::keys_beside`]); else the pass makes them.
    pub keys: Option<&'a [Array]>,
}

/// One stream's draft after the read in [`Draft::draft_batch`]: the arguments of [`Draft::draft_with`].
pub struct DraftReq<'a> {
    pub rings: &'a mut Rings,
    /// bf16 [1, m + 1, taps * dim]: the committed rows' taps.
    pub taps: &'a Array,
    pub anchor: &'a Array,
    pub depth: usize,
    pub biases: &'a [(u32, f32)],
    pub pick: DraftPick<'a>,
}

impl DraftBlock {
    /// The arrays the cycle reads or commits (drafts, log-probability rows, keep, conf, the sampled distributions,
    /// a prepared block's ring keys), to queue at once; logits and stage outputs are their inputs.
    pub fn arrays(&self) -> Vec<&Array> {
        let mut v = vec![&self.drafts];
        v.extend(self.lps.iter());
        v.extend(self.keep.iter());
        v.extend(self.conf.iter());
        v.extend(self.probs.iter());
        v.extend(self.head.iter());
        v.extend(self.rings.iter().flat_map(|(keys, _)| keys));
        v
    }
}

/// A tensor of the expected dtype and shape.
fn get(w: &dyn WeightSource, name: &str, dt: Dtype, shape: &[usize]) -> Result<Array> {
    let a = w
        .get(name)
        .with_context(|| format!("missing tensor {name}"))?;
    let want: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    ensure!(
        a.dtype() == dt && a.shape() == want,
        "{name}: {:?} {:?}, expected {dt:?} {want:?}",
        a.dtype(),
        a.shape()
    );
    Ok(a)
}

/// `tensor_slice`'s even split: part `rank` of `size` along `axis`, copied.
fn part(a: &Array, axis: usize, rank: usize, size: usize) -> Result<Array> {
    let s = a.shape();
    let n = s[axis] as usize;
    ensure!(n.is_multiple_of(size), "{n} rows do not split in {size}");
    let (mut lo, mut hi) = (vec![0; s.len()], s.clone());
    lo[axis] = (rank * n / size) as i32;
    hi[axis] = ((rank + 1) * n / size) as i32;
    ops::contiguous(&ops::slice(a, &lo, &hi, &vec![1; s.len()])?)
}

struct Loader<'a> {
    w: &'a dyn WeightSource,
    cfg: &'a Config,
    rank: usize,
    size: usize,
}

/// How a projection is split across the ranks.
#[derive(Clone, Copy)]
enum Cut {
    Whole,
    Rows,
    Columns,
}

impl Loader<'_> {
    fn dense(&self, name: &str, dt: Dtype, shape: &[usize]) -> Result<Array> {
        get(self.w, &format!("{PREFIX}{name}"), dt, shape)
    }

    /// The projection `name` of logical shape [.., out, in], its `bits` checked against `quantized_modules`.
    fn proj(&self, name: &str, shape: &[usize], mode: QuantMode, cut: Cut) -> Result<Mx> {
        let module = format!("{PREFIX}{name}");
        let q = self
            .cfg
            .quant(&module)
            .ok_or_else(|| anyhow!("{module} is not in quantized_modules"))?;
        ensure!(
            q.mode == mode && q.group_size == 32,
            "{module}: {q:?}, expected {mode:?} group 32"
        );
        let (lead, k) = shape.split_at(shape.len() - 1);
        let mut ws = lead.to_vec();
        ws.push(k[0] * q.bits as usize / 32);
        let mut ss = lead.to_vec();
        ss.push(k[0] / 32);
        let weight = get(self.w, &format!("{module}.weight"), Dtype::U32, &ws)?;
        let scales = get(self.w, &format!("{module}.scales"), Dtype::U8, &ss)?;
        let last = shape.len() - 1;
        Ok(match cut {
            Cut::Whole => Mx { weight, scales },
            Cut::Rows => Mx {
                weight: part(&weight, last - 1, self.rank, self.size)?,
                scales: part(&scales, last - 1, self.rank, self.size)?,
            },
            Cut::Columns => Mx {
                weight: part(&weight, last, self.rank, self.size)?,
                scales: part(&scales, last, self.rank, self.size)?,
            },
        })
    }

    /// [`Self::proj`] of a stage's whole `wq_a` or `wkv`, with scales that the kernel of both takes.
    fn pair_proj(&self, name: &str, shape: &[usize]) -> Result<Mx> {
        let m = self.proj(name, shape, QuantMode::Mxfp8, Cut::Whole)?;
        check_pair_scales(&m).with_context(|| format!("{PREFIX}{name}"))?;
        Ok(m)
    }

    fn stage(&self, s: usize, dc: &DraftConfig) -> Result<Stage> {
        let c = self.cfg;
        let t = &c.text_config;
        let (dim, hc) = (c.dim(), c.hc_mult());
        let mix = (2 + hc) * hc;
        let (hd, ql, heads) = (c.head_dim(), t.q_lora_rank, t.num_attention_heads);
        let (ne, inter) = (dc.dspark_n_routed_experts, t.moe_intermediate_size);
        let n = |x: &str| format!("{s}.{x}");
        let hcm = |kind: &str| -> Result<[Array; 3]> {
            Ok([
                self.dense(&n(&format!("hc_{kind}_fn")), Dtype::F32, &[mix, hc * dim])?,
                self.dense(&n(&format!("hc_{kind}_base")), Dtype::F32, &[mix])?,
                self.dense(&n(&format!("hc_{kind}_scale")), Dtype::F32, &[3])?,
            ])
        };
        let (m8, m4) = (QuantMode::Mxfp8, QuantMode::Mxfp4);
        let wo_a = self.dense(
            &n("attn.wo_a.weight"),
            Dtype::BF16,
            &[t.o_groups * t.o_lora_rank, heads / t.o_groups * hd],
        )?;
        let wo_a = part(&wo_a, 0, self.rank, self.size)?;
        let Proj { weight, scales, .. } =
            woa_mxfp8(&wo_a).with_context(|| n("attn.wo_a.weight"))?;
        let sink = self.dense(&n("attn.attn_sink"), Dtype::F32, &[heads])?;
        Ok(Stage {
            attn_norm: self.dense(&n("attn_norm.weight"), Dtype::BF16, &[dim])?,
            ffn_norm: self.dense(&n("ffn_norm.weight"), Dtype::BF16, &[dim])?,
            hc_attn: hcm("attn")?,
            hc_ffn: hcm("ffn")?,
            wq_a: self.pair_proj(&n("attn.wq_a"), &[ql, dim])?,
            q_norm: self.dense(&n("attn.q_norm.weight"), Dtype::BF16, &[ql])?,
            wq_b: self.proj(&n("attn.wq_b"), &[heads * hd, ql], m8, Cut::Rows)?,
            wkv: self.pair_proj(&n("attn.wkv"), &[hd, dim])?,
            kv_norm: self.dense(&n("attn.kv_norm.weight"), Dtype::BF16, &[hd])?,
            attn_sink: part(&sink, 0, self.rank, self.size)?,
            wo_a,
            wo_a_mx: Mx { weight, scales },
            wo_b: self.proj(
                &n("attn.wo_b"),
                &[dim, t.o_groups * t.o_lora_rank],
                m8,
                Cut::Columns,
            )?,
            gate: self.dense(&n("ffn.gate.weight"), Dtype::BF16, &[ne, dim])?,
            gate_bias: self.dense(&n("ffn.gate.bias"), Dtype::F32, &[ne])?,
            w1: self.proj(&n("ffn.experts.w1"), &[ne, inter, dim], m4, Cut::Rows)?,
            w3: self.proj(&n("ffn.experts.w3"), &[ne, inter, dim], m4, Cut::Rows)?,
            w2: self.proj(&n("ffn.experts.w2"), &[ne, dim, inter], m4, Cut::Columns)?,
            sw1: self.proj(&n("ffn.shared_experts.w1"), &[inter, dim], m8, Cut::Rows)?,
            sw3: self.proj(&n("ffn.shared_experts.w3"), &[inter, dim], m8, Cut::Rows)?,
            sw2: self.proj(&n("ffn.shared_experts.w2"), &[dim, inter], m8, Cut::Columns)?,
        })
    }
}

impl Stage {
    /// Every weight of the stage.
    fn arrays(&self) -> Vec<&Array> {
        let mut v = vec![
            &self.attn_norm,
            &self.ffn_norm,
            &self.q_norm,
            &self.kv_norm,
            &self.attn_sink,
            &self.wo_a,
            &self.gate,
            &self.gate_bias,
        ];
        v.extend(self.hc_attn.iter().chain(&self.hc_ffn));
        for m in [
            &self.wq_a,
            &self.wq_b,
            &self.wkv,
            &self.wo_b,
            &self.w1,
            &self.w3,
            &self.w2,
            &self.sw1,
            &self.sw3,
            &self.sw2,
            &self.wo_a_mx,
        ] {
            v.push(&m.weight);
            v.push(&m.scales);
        }
        v
    }
}

/// The checkpoint names of the draft's tensors, read or knowingly unread (`ffn.gate.bias_vl`), for a model load that
/// checks the weights' names (`load::check_names`).
pub fn checkpoint_names(dc: &DraftConfig) -> Vec<String> {
    let mut v = vec![];
    let last = dc.num_nextn_predict_layers - 1;
    for s in 0..dc.num_nextn_predict_layers {
        let mut names: Vec<String> = [
            "attn.attn_sink",
            "attn.kv_norm.weight",
            "attn.q_norm.weight",
            "attn.wo_a.weight",
            "attn_norm.weight",
            "ffn.gate.bias",
            "ffn.gate.bias_vl",
            "ffn.gate.weight",
            "ffn_norm.weight",
            "hc_attn_base",
            "hc_attn_fn",
            "hc_attn_scale",
            "hc_ffn_base",
            "hc_ffn_fn",
            "hc_ffn_scale",
        ]
        .iter()
        .map(|n| n.to_string())
        .collect();
        let mut projs = vec![
            "attn.wq_a",
            "attn.wq_b",
            "attn.wkv",
            "attn.wo_b",
            "ffn.experts.w1",
            "ffn.experts.w2",
            "ffn.experts.w3",
            "ffn.shared_experts.w1",
            "ffn.shared_experts.w2",
            "ffn.shared_experts.w3",
        ];
        if s == 0 {
            names.push("main_norm.weight".into());
            projs.push("main_proj");
        }
        if s == last {
            for n in [
                "norm.weight",
                "markov_head.embed.weight",
                "markov_head.head.weight",
                "confidence_head.proj.weight",
            ] {
                names.push(n.into());
            }
        }
        for p in projs {
            names.push(format!("{p}.weight"));
            names.push(format!("{p}.scales"));
        }
        v.extend(names.into_iter().map(|n| format!("{PREFIX}{s}.{n}")));
    }
    v
}

/// The draft's checkpoint names of a model config: [`checkpoint_names`] when the model dir has the DSpark stages
/// (`preserve_mtp`), else none.
pub fn draft_names(cfg: &Config) -> Result<Vec<String>> {
    if !cfg.omlx_deepseek_v41.preserve_mtp {
        return Ok(vec![]);
    }
    let dir = cfg
        .dir
        .as_deref()
        .context("a config with DSpark stages needs its model directory")?;
    Ok(checkpoint_names(&DraftConfig::from_dir(dir)?))
}

/// A mix's weights from the sublayer's norm and its `[hc_<kind>_fn, hc_<kind>_base, hc_<kind>_scale]`.
fn mix_weights<'a>(norm: &'a Array, hc: &'a [Array; 3]) -> MixWeights<'a> {
    MixWeights {
        hc_fn: &hc[0],
        hc_scale: &hc[2],
        hc_base: &hc[1],
        norm,
    }
}

/// `norm(x, weight, eps)` (`language.py`): in f32 `x * rsqrt(mean(x * x) + eps) * weight`, back to x's dtype.
pub(crate) fn rms(x: &Array, weight: &Array, eps: f32) -> Result<Array> {
    let f = ops::astype(x, Dtype::F32)?;
    let ms = ops::mean(&ops::multiply(&f, &f)?, &[-1], true)?;
    let inv = ops::rsqrt(&ops::add(&ms, &Array::from_slice(&[eps], &[]))?)?;
    let y = ops::multiply(&ops::multiply(&f, &inv)?, &ops::astype(weight, Dtype::F32)?)?;
    ops::astype(&y, x.dtype())
}

/// Columns [a, b) of the last axis of a 2-D array.
fn cols(x: &Array, a: i32, b: i32) -> Result<Array> {
    let s = x.shape();
    ops::slice(x, &[0, a], &[s[0], b], &[1, 1])
}

/// Rows [a, b) of a 2-D array.
fn rows(x: &Array, a: i32, b: i32) -> Result<Array> {
    let s = x.shape();
    ops::slice(x, &[a, 0], &[b, s[1]], &[1, 1])
}

fn scalar_f32(v: f32) -> Array {
    Array::from_slice(&[v], &[])
}

/// The rows of a row class (`dspark._row_class`): the row count whose projection's first `count` rows equal a
/// projection of `count` rows alone, among 1 ... `rows`. oMLX's MXFP8 GEMV rounds one row, 2 ... 5 rows and 6 or
/// more rows differently.
pub fn row_class(count: usize, rows: usize) -> usize {
    if count == 1 {
        1
    } else if count <= 5 {
        rows.min(5)
    } else {
        rows
    }
}

/// The keep rule (the reference runtime's `draft_keep`): how many leading drafts to verify, from each draft's
/// log-probability row: a lazy `(keep, conf)` where `keep` is i32 [] in 1 ... lps.len() and `conf` is f32
/// [lps.len()] (each draft's `max(lp)`); None for one draft.
pub fn draft_keep(lps: &[Array]) -> Result<Option<(Array, Array)>> {
    if lps.len() < 2 {
        return Ok(None);
    }
    let maxes = lps
        .iter()
        .map(|v| ops::max(v, &[0], false))
        .collect::<Result<Vec<_>>>()?;
    draft_keep_from_maxes(&maxes)
}

/// `draft_keep` from each draft's scalar top log-probability `max(lp)` (f32 []): returns `(keep, conf)`.
fn draft_keep_from_maxes(maxes: &[Array]) -> Result<Option<(Array, Array)>> {
    if maxes.len() < 2 {
        return Ok(None);
    }
    let [b0, b1, b2] = KEEP_FIT;
    let conf = ops::stack(&maxes.iter().collect::<Vec<_>>(), 0)?;
    let lp = ops::minimum(&conf, &scalar_f32(-1e-6))?;
    let tail = ops::multiply(
        &scalar_f32(b2),
        &ops::log1p(&ops::negative(&ops::exp(&lp)?)?)?,
    )?;
    let logit = ops::add(
        &ops::add(&scalar_f32(b0), &ops::multiply(&scalar_f32(b1), &lp)?)?,
        &tail,
    )?;
    let accept = ops::sigmoid(&logit)?;
    let kept = ops::greater_equal(
        &ops::cumprod(&accept, 0, false, true)?,
        &scalar_f32(KEEP_TAU),
    )?;
    let n = ops::sum(&kept, &[0], false)?;
    Ok(Some((
        ops::maximum(&n, &Array::from_slice(&[1i32], &[]))?,
        conf,
    )))
}

impl Draft {
    /// The weights of the norm before the head.
    pub(crate) fn norm(&self) -> &Array {
        &self.norm
    }

    /// The draft of a model loaded from a dir with the DSpark stages: its weights from `w`, sliced for this rank
    /// of `comm`; the model's embedding and head rows are shared. With the [`Shortlist`], if the vocabulary is its own.
    pub fn load(w: &dyn WeightSource, model: &Model, comm: &dyn Collective) -> Result<Self> {
        ensure!(
            comm.rank() == model.rank && comm.size() == model.size,
            "draft for rank {} of {}, model rank {} of {}",
            comm.rank(),
            comm.size(),
            model.rank,
            model.size
        );
        // compiled here, not in the first request's verify
        crate::dspark::verify::kernels(model)?.2.source.warm()?;
        let mut draft = Self::load_parts(
            w,
            &model.cfg,
            model.embed.clone(),
            model.head_half.clone(),
            model.rank,
            model.size,
        )?;
        let vocab = model.cfg.vocab();
        if Shortlist::fits(vocab) {
            let shape = [vocab, model.cfg.dim()];
            let head = get(w, "language_model.head.weight", Dtype::BF16, &shape)?;
            let table = draft.successors()?;
            draft.attach_shortlist(head, table, (model.rank, model.size))?;
        }
        Ok(draft)
    }

    /// The Markov embedding and head bf16 [V, W].
    pub(crate) fn markov_weights(&self) -> (&Array, &Array) {
        (&self.markov_embed, &self.markov_head)
    }

    /// The table of successors of this draft's Markov head (`kernels::draft_list::successors`).
    pub(crate) fn successors(&self) -> Result<Vec<u32>> {
        let (e, m) = self.markov_weights();
        crate::kernels::draft_list::successors(&self.k, e, m)
    }

    /// The [`Shortlist`] for rank `rank` of `size` on the whole `head` bf16 [V, dim], with this draft's `successors`.
    pub(crate) fn attach_shortlist(
        &mut self,
        head: Array,
        successors: Vec<u32>,
        (rank, size): (usize, usize),
    ) -> Result<()> {
        let list = Shortlist::new(successors, head, self.markov_weights(), rank, size)?;
        self.shortlist = Some(list);
        Ok(())
    }

    /// The shortlist, when the draft was loaded with one.
    pub(crate) fn shortlist(&self) -> Option<&Shortlist> {
        self.shortlist.as_ref()
    }

    /// What every rank must agree on before a draft: its shortlist ([`Shortlist::digest`]), zeros without one.
    pub fn shortlist_digest(&self) -> [u8; 32] {
        self.shortlist.as_ref().map_or([0; 32], Shortlist::digest)
    }

    /// `load` from parts, without the [`Shortlist`]: the config (of a dir with the stages), the target's embedding
    /// [V, dim] and the head rows this rank projects ([V / size, dim] on two Macs), for rank `rank` of `size`.
    pub fn load_parts(
        w: &dyn WeightSource,
        cfg: &Config,
        embed: Array,
        head: Array,
        rank: usize,
        size: usize,
    ) -> Result<Self> {
        let dir = cfg
            .dir
            .as_deref()
            .context("the draft config needs the model directory")?;
        let dc = DraftConfig::from_dir(dir)?;
        let t = &cfg.text_config;
        let (dim, hc, vocab) = (cfg.dim(), cfg.hc_mult(), cfg.vocab());
        ensure!(
            dc.dspark_target_layer_ids.len() == 3 && dc.num_nextn_predict_layers >= 1,
            "dspark config {dc:?}"
        );
        for s in 0..dc.num_nextn_predict_layers {
            ensure!(
                t.compress_ratios.get(cfg.n_layers() + s) == Some(&0),
                "draft stage {s}: DSpark stages need uncompressed local attention"
            );
        }
        let l = Loader { w, cfg, rank, size };
        let mut stages = vec![];
        for s in 0..dc.num_nextn_predict_layers {
            let st = l
                .stage(s, &dc)
                .with_context(|| format!("draft stage {s}"))?;
            eval(&st.arrays())?;
            stages.push(st);
        }
        let taps = dc.dspark_target_layer_ids.len() * dim;
        let last = dc.num_nextn_predict_layers - 1;
        let rank_m = dc.dspark_markov_rank;
        let draft = Self {
            main_proj: l.proj("0.main_proj", &[dim, taps], QuantMode::Mxfp8, Cut::Whole)?,
            main_norm: l.dense("0.main_norm.weight", Dtype::BF16, &[dim])?,
            norm: l.dense(&format!("{last}.norm.weight"), Dtype::BF16, &[dim])?,
            markov_embed: l.dense(
                &format!("{last}.markov_head.embed.weight"),
                Dtype::BF16,
                &[vocab, rank_m],
            )?,
            markov_head: l.dense(
                &format!("{last}.markov_head.head.weight"),
                Dtype::BF16,
                &[vocab, rank_m],
            )?,
            confidence: l.dense(
                &format!("{last}.confidence_head.proj.weight"),
                Dtype::BF16,
                &[1, dim + rank_m],
            )?,
            k: DraftKernels::new(DraftDims {
                dim,
                hc,
                sinkhorn_iters: t.hc_sinkhorn_iters,
                norm_eps: cfg.norm_eps(),
                hc_eps: t.hc_eps as f32,
                n_experts: dc.dspark_n_routed_experts,
                topk: dc.dspark_num_experts_per_tok,
                inter: cfg.moe_inter_local(size),
                route_scale: t.routed_scaling_factor as f32,
                swiglu_limit: t.swiglu_limit as f32,
            })?,
            native_head: None,
            fp8: Fp8Act::new()?,
            gemv: Mxfp8Gemv::new()?,
            rope: Rope::new(RopeParams {
                dim: cfg.rope_head_dim(),
                base: t.rope_theta,
                original_seq_len: 0,
                factor: t.rope_scaling.factor as f32,
                beta_fast: t.rope_scaling.beta_fast,
                beta_slow: t.rope_scaling.beta_slow,
            }),
            window: cfg.window(),
            heads: cfg.heads_local(size),
            head_dim: cfg.head_dim(),
            o_groups: cfg.o_groups_local(size),
            dc,
            stages,
            embed,
            head,
            shortlist: None,
        };
        ensure!(
            draft.embed.shape() == [vocab as i32, dim as i32]
                && draft.head.shape().get(1) == Some(&(dim as i32)),
            "embed {:?} / head {:?}",
            draft.embed.shape(),
            draft.head.shape()
        );
        // Every weight materialized now, on the loading thread: a lazy file load left in the graph would run on
        // that thread's CPU stream, which other threads do not have (MLX streams are per thread).
        eval(&[
            &draft.main_proj.weight,
            &draft.main_proj.scales,
            &draft.main_norm,
            &draft.norm,
            &draft.markov_embed,
            &draft.markov_head,
            &draft.confidence,
            &draft.embed,
            &draft.head,
        ])?;
        Ok(draft)
    }

    /// Empty rings for this draft.
    pub fn rings(&self) -> Rings {
        Rings {
            window: self.window,
            offset: 0,
            keys: vec![None; self.stages.len()],
        }
    }

    /// Rings of `rows` zero rows and taps bf16 [1, `taps`, taps * dim] of zeros for them, lazy: the inputs of the graphs
    /// a server builds at load (`served`).
    pub(crate) fn zeros(&self, rows: usize, taps: usize) -> Result<(Rings, Array)> {
        let (n, w) = (rows as i32, self.head_dim as i32);
        // a view into a larger array, as an appended ring is
        let keys = ops::zeros(&[1, 1, n + 64, w], Dtype::BF16)?;
        let keys = ops::slice(&keys, &[0, 0, 0, 0], &[1, 1, n, w], &[1, 1, 1, 1])?;
        let rings = Rings {
            offset: rows as i64,
            keys: vec![Some(keys); self.stages.len()],
            ..self.rings()
        };
        let width = self.main_proj.weight.shape()[1] * 4;
        Ok((rings, ops::zeros(&[1, taps as i32, width], Dtype::BF16)?))
    }

    /// `QuantizedProjection.__call__`: fp8 act-quant, then the MXFP8 projection oMLX picks for the row count.
    fn project(&self, x: &Array, m: &Mx) -> Result<Array> {
        self.gemv.project(&self.fp8.call(x)?, m)
    }

    /// cos, sin f32 [n, rope_dim / 2] of positions start .. start + n (`language._rope_table`).
    fn table(&self, start: i64, n: usize) -> Result<(Array, Array)> {
        let first = usize::try_from(start)?;
        let pos: Vec<usize> = (first..first + n).collect();
        let (c, s) = self.rope.table(&pos);
        let shape = [n as i32, (self.rope.freqs().len()) as i32];
        Ok((Array::from_slice(&c, &shape), Array::from_slice(&s, &shape)))
    }

    /// `act_quant(main_norm(p))` of one stream's projected tap rows.
    fn main_normed(&self, p: &Array) -> Result<Array> {
        #[cfg(test)]
        if crate::kernels::draft_stage::composed() {
            return self.fp8.call(&rms(p, &self.main_norm, self.k.d.norm_eps)?);
        }
        self.k.stage.norm(p, &self.main_norm)
    }
    /// `dspark_append_context`'s keys of taps [1, n, taps * dim] at positions start ..: per stage
    /// `act_quant(rope(kv_norm(wkv(main_norm(main_proj(taps))))))` [1, 1, n, head_dim].
    fn committed_keys(&self, taps: &Array, start: i64) -> Result<Vec<Array>> {
        let s = taps.shape();
        ensure!(
            s.len() == 3 && s[0] == 1 && s[1] >= 1,
            "taps {s:?}, expected [1, n, taps * dim]"
        );
        let n = s[1] as usize;
        let eps = self.k.d.norm_eps;
        let xq = self.main_normed(&self.project(taps, &self.main_proj)?)?;
        let (cos, sin) = self.table(start, n)?;
        self.stages
            .iter()
            .map(|st| {
                let kv = rms(&self.gemv.project(&xq, &st.wkv)?, &st.kv_norm, eps)?;
                let kv = self.fp8.call(&self.k.rope(&kv, &cos, &sin, false)?)?;
                ops::expand_dims(&kv, &[1])
            })
            .collect()
    }

    /// What makes the ring keys of a verify's `rows` tap rows from its taps: for the verify itself, which has time for them
    /// beside its gather ([`Model::verify_sampled`]). None where the rings cannot take a prepared block.
    pub(crate) fn keys_beside(
        &self,
        rings: &Rings,
        rows: usize,
    ) -> Option<impl Fn(&Array) -> Result<Vec<Array>>> {
        let at = rings.offset;
        rings
            .takes(rows)
            .then_some(move |taps: &Array| self.committed_keys(taps, at))
    }

    /// Prompt taps of one capture call (positions start ..), appended into the rings. Each call is projected
    /// whole, as recorded: the projection's rounding depends on the call's row count, so cutting a call to its last
    /// window rows changes the ring keys. taps: [n, taps * dim] or [1, n, taps * dim].
    pub fn prime(&self, rings: &mut Rings, taps: &Array, start: i64) -> Result<()> {
        let taps = if taps.shape().len() == 2 {
            ops::expand_dims(taps, &[0])?
        } else {
            taps.clone()
        };
        let keys = self.committed_keys(&taps, start)?;
        rings.append(keys, start)
    }

    /// [`Draft::draft_with`], greedy.
    pub fn draft(
        &self,
        rings: &mut Rings,
        taps: &Array,
        anchor: &Array,
        depth: usize,
        biases: &[(u32, f32)],
        comm: &dyn Collective,
    ) -> Result<DraftBlock> {
        self.draft_with(rings, taps, anchor, depth, biases, DraftPick::Greedy, comm)
    }

    /// After the read: append taps [1, n, taps * dim] (n = m + 1 committed rows) at the rings' offset, draft
    /// `depth` tokens from the anchor ([1] or [], integer), picked by `pick`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_with(
        &self,
        rings: &mut Rings,
        taps: &Array,
        anchor: &Array,
        depth: usize,
        biases: &[(u32, f32)],
        pick: DraftPick,
        comm: &dyn Collective,
    ) -> Result<DraftBlock> {
        let mut reqs = [DraftReq {
            rings,
            taps,
            anchor,
            depth,
            biases,
            pick,
        }];
        Ok(self.draft_batch(&mut reqs, comm)?.remove(0))
    }

    /// Adds the confidence head of every row of `block`, drafted from `anchor` (u32 [1]), lazy: one dispatch behind the
    /// last draw, on the last stage's output. Nothing else of the block changes.
    pub(crate) fn with_confidence(&self, block: &mut DraftBlock, anchor: &Array) -> Result<()> {
        let (h, pre) = block.stages.last().context("a draft without stages")?;
        let (e, w) = (&self.markov_embed, &self.confidence);
        let head = (self.k.stage).confidence((h, pre), Some(anchor), &block.drafts, e, w)?;
        block.head = Some(head);
        Ok(())
    }

    /// Gives `block`, as deep as `rule` says and drafted from `anchor`, that rule's width ([`survival`]) in the keep
    /// rule's place: the confidence head, then the width, a dispatch each.
    pub(crate) fn by_survival(
        &self,
        block: &mut DraftBlock,
        anchor: &Array,
        rule: survival::Rule,
    ) -> Result<()> {
        self.with_confidence(block, anchor)?;
        let (conf, head) = (block.conf.as_ref().zip(block.head.as_ref()))
            .context("a block of depth 1 has no width")?;
        let (_, width) = survival::width(&self.k.stage, conf, head, &rule.thresholds())?;
        block.keep = Some(width);
        Ok(())
    }

    fn check_depth(&self, depth: usize) -> Result<()> {
        ensure!(
            (1..=self.dc.dspark_block_size).contains(&depth),
            "draft depth {depth}: 1 ... {}",
            self.dc.dspark_block_size
        );
        Ok(())
    }

    /// [`Draft::prepare_with`], greedy.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &self,
        rings: &Rings,
        taps: &Array,
        accepted: &Array,
        anchor: &Array,
        depth: usize,
        biases: &[(u32, f32)],
        comm: &dyn Collective,
    ) -> Result<Option<DraftBlock>> {
        self.prepare_with(
            rings,
            taps,
            accepted,
            anchor,
            depth,
            biases,
            DraftPick::Greedy,
            comm,
        )
    }

    /// Prepared next block: the next block from the verify's R tap rows [1, R, taps * dim] and the in-graph accepted
    /// count (i32 [1]) and anchor (targets[m]), queued before the host read, picked by `pick`; None when the rings
    /// cannot take it (not full, or R >= window).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_with(
        &self,
        rings: &Rings,
        taps: &Array,
        accepted: &Array,
        anchor: &Array,
        depth: usize,
        biases: &[(u32, f32)],
        pick: DraftPick,
        comm: &dyn Collective,
    ) -> Result<Option<DraftBlock>> {
        let reqs = [PrepareReq {
            rings,
            taps,
            accepted,
            anchor,
            depth,
            biases,
            pick,
            keys: None,
        }];
        Ok(self.prepare_batch(&reqs, comm)?.remove(0))
    }

    /// Commits a prepared block whose in-graph count is the cycle's final one (`committed` = m + 1 rows): the rings
    /// take its keys and offset + committed. Err unless the rings are still at the offset it was prepared at.
    pub fn adopt(&self, rings: &mut Rings, block: &mut DraftBlock, committed: usize) -> Result<()> {
        let Some((keys, at)) = &block.rings else {
            bail!("adopt: not a prepared block (or adopted already)");
        };
        ensure!(
            *at == rings.offset && keys.len() == rings.keys.len(),
            "adopt: the block was prepared for rings at {at} ({} stages), the rings are at {} ({} stages)",
            keys.len(),
            rings.offset,
            rings.keys.len()
        );
        let (keys, _) = block.rings.take().expect("checked above");
        rings.keys = keys.into_iter().map(Some).collect();
        rings.offset += i64::try_from(committed)?;
        Ok(())
    }

    /// `dspark.committed_rows`: each stage's keys of the c = accepted + 1 committed rows of taps [1, R, ..],
    /// padded to R rows: one projection per row class of 1 ... R, the class of c chosen on the GPU.
    fn committed_rows(&self, taps: &Array, accepted: &Array, offset: i64) -> Result<Vec<Array>> {
        let r = taps.shape()[1] as usize;
        let classes = row_classes(r);
        let got = classes
            .iter()
            .map(|&n| self.committed_keys(&first_rows(taps, n)?, offset))
            .collect::<Result<Vec<_>>>()?;
        choose_class(&classes, got, accepted, r)
    }

    /// `dspark.draft_rope`: cos, sin [depth, rope_dim / 2] of positions offset + 1 + accepted + j, gathered from the
    /// table rows offset + 1 ... offset + k + depth by the GPU-side count (accepted <= k).
    fn draft_rope(
        &self,
        offset: i64,
        accepted: &Array,
        k: usize,
        depth: usize,
    ) -> Result<(Array, Array)> {
        let (cos, sin) = self.table(offset + 1, k + depth)?;
        let at = ops::add(accepted, &ops::arange(0.0, depth as f64, 1.0, Dtype::I32)?)?;
        Ok((ops::take(&cos, &at, 0)?, ops::take(&sin, &at, 0)?))
    }
}

/// The row classes of R committed-row candidates (`committed_rows`), ascending.
fn row_classes(r: usize) -> Vec<usize> {
    let mut classes: Vec<usize> = (1..=r).map(|c| row_class(c, r)).collect();
    classes.dedup();
    classes
}

/// The first n rows of taps [1, R, ..].
fn first_rows(taps: &Array, n: usize) -> Result<Array> {
    let s = taps.shape();
    ops::slice(taps, &[0, 0, 0], &[1, n as i32, s[2]], &[1, 1, 1])
}

/// `committed_rows`' choice: each class's keys (`got[i]` per stage [1, 1, classes[i], D]), padded to R rows with
/// their last row, the class of c = accepted + 1 taken where c reaches it.
fn choose_class(
    classes: &[usize],
    got: Vec<Vec<Array>>,
    accepted: &Array,
    r: usize,
) -> Result<Vec<Array>> {
    let mut out: Option<Vec<Array>> = None;
    for (&n, mut got) in classes.iter().zip(got) {
        if n < r {
            got = got
                .iter()
                .map(|g| {
                    let gs = g.shape();
                    let lastrow = axis2(g, gs[2] - 1, gs[2])?;
                    let pad = ops::broadcast_to(&lastrow, &[gs[0], gs[1], (r - n) as i32, gs[3]])?;
                    ops::concatenate(&[g, &pad], 2)
                })
                .collect::<Result<_>>()?;
        }
        out = Some(match out {
            None => got,
            Some(prev) => {
                let first = (1..=r)
                    .find(|&c| row_class(c, r) == n)
                    .expect("class of some count");
                let c = ops::add(
                    &ops::reshape(accepted, &[])?,
                    &Array::from_slice(&[1i32], &[]),
                )?;
                let take = ops::greater_equal(&c, &Array::from_slice(&[first as i32], &[]))?;
                got.iter()
                    .zip(&prev)
                    .map(|(g, o)| ops::where_(&take, g, o))
                    .collect::<Result<_>>()?
            }
        });
    }
    out.ok_or_else(|| anyhow!("committed rows of no rows"))
}

/// `dspark.merge_rows`: a full ring's keys [1, 1, size, D] (position p in slot p % size) after the append of
/// rows[:, :, : accepted + 1] at positions offset ... (rows [1, 1, k + 1, D]; accepted i32 [1] on the GPU).
fn merge_rows(keys: &Array, rows: &Array, offset: i64, accepted: &Array) -> Result<Array> {
    let size = keys.shape()[2];
    let k = rows.shape()[2] - 1;
    let row: Vec<i32> = (0..i64::from(size))
        .map(|slot| (slot - offset).rem_euclid(i64::from(size)) as i32)
        .collect();
    let clipped: Vec<i32> = row.iter().map(|&r| r.min(k)).collect();
    let new = ops::less_equal(
        &Array::from_slice(&row, &[1, 1, size, 1]),
        &ops::reshape(accepted, &[1, 1, 1, 1])?,
    )?;
    let taken = ops::take(rows, &Array::from_slice(&clipped, &[size]), 2)?;
    ops::where_(&new, &taken, keys)
}

#[cfg(test)]
impl Draft {
    pub(crate) fn detach_shortlist(&mut self) {
        self.shortlist = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    fn dspark_dir() -> PathBuf {
        leo_paths::test_draft()
    }

    /// The committed-row classes of docs/dspark.md section 2.3: {1, 2} at R = 2, {1, R} for R = 3 ... 5, {1, 5, 6}
    /// at R = 6.
    #[test]
    fn row_classes() {
        let classes = |r: usize| (1..=r).map(|c| row_class(c, r)).collect::<BTreeSet<_>>();
        assert_eq!(classes(1), BTreeSet::from([1]));
        for r in 2..=5 {
            assert_eq!(classes(r), BTreeSet::from([1, r]), "R = {r}");
        }
        assert_eq!(classes(6), BTreeSet::from([1, 5, 6]));
    }

    /// `draft_keep` on hand-built log-probability rows (top lp -0.02: acceptance 0.9018; -0.26: 0.6031; -3: 0.0471),
    /// the counts from the reference runtime's `draft_keep` in MLX 0.32.5 on the same rows: all five kept (product
    /// 0.596 above tau 0.45); a cut at three explained only by the running product (0.90, 0.54, 0.49, 0.44, while every
    /// single acceptance is at least 0.6); the floor 1 under a first draft of 0.047; a top lp of 0 clamped to
    /// -1e-6; one draft: None.
    #[test]
    fn draft_keep_counts() {
        let _g = leo_mlx::test::gpu_lock();
        let row = |top: f32| Array::from_slice(&[top - 5.0, top, top - 7.0, top - 9.0], &[4]);
        let keep = |tops: &[f32]| -> Option<i32> {
            let lps: Vec<Array> = tops.iter().map(|&t| row(t)).collect();
            draft_keep(&lps).unwrap().map(|(k, c)| {
                eval(&[&k, &c]).unwrap();
                assert_eq!((k.dtype(), k.shape()), (Dtype::I32, vec![]));
                assert_eq!(
                    (c.dtype(), c.shape()),
                    (Dtype::F32, vec![tops.len() as i32])
                );
                assert_eq!(c.to_vec::<f32>().unwrap(), tops);
                k.to_vec::<i32>().unwrap()[0]
            })
        };
        let (h, m, l) = (-0.02f32, -0.26f32, -3.0f32);
        assert_eq!(keep(&[h, h, h, h, h]), Some(5));
        assert_eq!(keep(&[h, m, h, h, h]), Some(3));
        assert_eq!(keep(&[l, h, h]), Some(1));
        assert_eq!(keep(&[0.0, h]), Some(2));
        assert_eq!(keep(&[h]), None);
    }

    /// Sampled `Draft::sample` computes `max(l) - logsumexp(l)` per row without materializing `[1, V]` `lp`.
    /// Verify `draft_keep_from_maxes` matches `draft_keep` on the full log-probability rows bit for bit.
    #[test]
    fn draft_keep_scalar_matches_full_lp() {
        let _g = leo_mlx::test::gpu_lock();
        let rows_data: &[&[f32]] = &[
            &[12.0, 10.5, 4.0, -3.0, 0.0],
            &[-5.0, -5.1, -6.0, -7.0, -8.0],
            &[100.0, 99.8, 95.0, 90.0, 80.0],
            &[0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let mut lps = Vec::new();
        let mut scalar_maxes = Vec::new();
        for &data in rows_data {
            let l = Array::from_slice(data, &[1, data.len() as i32]);
            let lp = ops::subtract(&l, &ops::logsumexp(&l, -1, true).unwrap()).unwrap();
            lps.push(ops::reshape(&lp, &[data.len() as i32]).unwrap());

            let m = ops::max(&l, &[1], false).unwrap();
            let lse = ops::logsumexp(&l, -1, false).unwrap();
            scalar_maxes.push(ops::reshape(&ops::subtract(&m, &lse).unwrap(), &[]).unwrap());
        }
        let (k_full, c_full) = draft_keep(&lps).unwrap().unwrap();
        let (k_scalar, c_scalar) = draft_keep_from_maxes(&scalar_maxes).unwrap().unwrap();
        eval(&[&k_full, &c_full, &k_scalar, &c_scalar]).unwrap();
        assert_eq!(
            k_full.to_vec::<i32>().unwrap(),
            k_scalar.to_vec::<i32>().unwrap()
        );
        let cf: Vec<u32> = c_full
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let cs: Vec<u32> = c_scalar
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(cf, cs);
    }

    /// The draft names are exactly test-draft's `language_model.mtp.*` index names, and its projections exactly
    /// the draft's `quantized_modules`.
    #[test]
    fn checkpoint_names_match_tp2_dspark() {
        let dir = dspark_dir();
        let cfg = Config::from_dir(&dir).unwrap();
        let names: BTreeSet<String> = draft_names(&cfg).unwrap().into_iter().collect();
        let index: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("model.safetensors.index.json")).unwrap(),
        )
        .unwrap();
        let have: BTreeSet<String> = index["weight_map"]
            .as_object()
            .unwrap()
            .keys()
            .filter(|k| k.starts_with(PREFIX))
            .cloned()
            .collect();
        assert_eq!(names, have);
        let projs: BTreeSet<String> = names
            .iter()
            .filter_map(|n| n.strip_suffix(".scales"))
            .map(str::to_owned)
            .collect();
        let listed: BTreeSet<String> = cfg
            .omlx_deepseek_v41
            .quantized_modules
            .keys()
            .filter(|k| k.starts_with(PREFIX))
            .cloned()
            .collect();
        assert_eq!(projs, listed);
        let dc = DraftConfig::from_dir(&dir).unwrap();
        assert_eq!(
            (
                dc.dspark_block_size,
                dc.dspark_noise_token_id,
                dc.num_nextn_predict_layers
            ),
            (5, 128799, 3)
        );
        assert_eq!(dc.dspark_target_layer_ids, [37, 38, 39]);
    }
    fn positions(a: &Array) -> Vec<i32> {
        eval(&[a]).unwrap();
        a.to_vec::<i32>().unwrap()
    }

    fn rows_at(start: i32, n: i32) -> Array {
        let v: Vec<i32> = (start..start + n).collect();
        Array::from_slice(&v, &[1, 1, n, 1])
    }

    /// `DSparkContextCache`'s order: chronological until full, then position p in slot p % size; and
    /// `merge_rows` equals the append of the accepted rows.
    #[test]
    fn ring_order_and_merge() {
        let _g = leo_mlx::test::gpu_lock();
        let mut r = Rings {
            window: 4,
            offset: 0,
            keys: vec![None],
        };
        r.append(vec![rows_at(0, 3)], 0).unwrap();
        assert_eq!(positions(r.keys[0].as_ref().unwrap()), [0, 1, 2]);
        assert!(r.append(vec![rows_at(5, 1)], 5).is_err());
        r.append(vec![rows_at(3, 3)], 3).unwrap();
        assert_eq!(r.offset, 6);
        assert_eq!(positions(r.keys[0].as_ref().unwrap()), [4, 5, 2, 3]);
        assert!(r.full());
        let keys = r.keys[0].clone().unwrap();
        for m in 0..3 {
            let merged =
                merge_rows(&keys, &rows_at(6, 3), 6, &Array::from_slice(&[m], &[1])).unwrap();
            let mut appended = Rings {
                window: 4,
                offset: 6,
                keys: vec![Some(keys.clone())],
            };
            appended.append(vec![rows_at(6, m + 1)], 6).unwrap();
            assert_eq!(
                positions(&merged),
                positions(appended.keys[0].as_ref().unwrap()),
                "m = {m}"
            );
        }
        r.append(vec![rows_at(6, 7)], 6).unwrap();
        assert_eq!(positions(r.keys[0].as_ref().unwrap()), [12, 9, 10, 11]);
    }
}
