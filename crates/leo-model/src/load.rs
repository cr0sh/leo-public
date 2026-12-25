//! Checkpoint tensor loading and derived model weights.
//!
//! Names are the checkpoint's (`omlx:patches/deepseek_v41/loading.py`): `language_model.<module>.<tensor>`.
//! The tp shards are pre-sliced per rank (`tensor_shard.size` ranks; `loading.py` `tensor_slice`), so every
//! tensor here is already this rank's part, except the head, whose half rows are derived. Shapes and dtypes
//! of every tensor read are checked against [`checkpoint_specs`], which computes them from the `Config`.
//!
//! Strictness (`loading.py:500-521`): every tensor of [`checkpoint_specs`] must be present; every
//! `quantized_modules` entry must be a projection read here or by the Engram stage; and the names the weights
//! serve (a resident segment's own, else the model dir's index) must be exactly the ones read here, the Engram stage's
//! ([`engram_names`]), the DSpark draft's and the optional vision router biases ([`bias_vl_names`]).
//!
//! The vision router bias (`ffn.gate.bias_vl`, the router's expert-selection bias on image rows) is optional: the
//! weights hold it for every layer or for none (the reduced model has none). When present it is read, checked
//! (dtype, shape, finite) and kept in [`FfnWeights::gate_bias_vl`]; only the prefill of image rows reads it.
//!
//! Derived tensors:
//! - `head_half`: this rank's rows of the head (the reference runtime's head `install`);
//! - `Compressor::{wkv32, wgate32}`: f32 copies of the ratio > 1 compressor weights
//!   (the reference runtime's compressor fold, `_weights32`; the cast is exact);
//! - `AttnWeights::wo_a_mx`: `wo_a` as MXFP8 (group 32), as `omlx:patches/deepseek_v41/decode_fused.py`
//!   `_woa_mxfp8`; the checkpoint's bf16 `wo_a` was dequantized from FP8 with power-of-two block scales,
//!   so this is lossless, and the load checks it bit for bit (a layer that does not round-trip is an error:
//!   Leo has no unfused path).
//!
//! The Engram tensors (`layers.{1,14}.engram.*`) are read by the Engram stage, not here.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use leo_mlx::ops::Quantized;
use leo_mlx::{Array, Dtype, eval, ops};
use leo_tp::Identity;
use leo_weights::WeightSource;

use crate::Model;
use crate::config::{Config, QuantMode, QuantSpec};
use crate::decode::Stages;
use crate::decode::engram::Engram;
use crate::decode::engram_cfg;
use crate::decode::index::IndexStage;

/// The name of a checkpoint tensor and the dtype and shape this rank's shard holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<i32>,
}

/// A quantized projection (`<module>.weight` u32, `<module>.scales` u8). `weight` packs the logical
/// `[.., out, in]` matrix along `in`: `[.., out, in * bits / 32]`; `scales` is `[.., out, in / group_size]`.
/// The checkpoint's modes (mxfp8, mxfp4) have no biases.
#[derive(Clone, Debug)]
pub struct Proj {
    pub weight: Array,
    pub scales: Array,
    pub spec: QuantSpec,
}

/// One rank's weights of a decoder layer, grouped by sublayer.
#[derive(Clone, Debug)]
pub struct LayerWeights {
    pub attn: AttnWeights,
    pub ffn: FfnWeights,
}

/// The attention sublayer and its hyper-connection mix (`layers.N.attn.*`, `attn_norm`, `hc_attn_*`).
#[derive(Clone, Debug)]
pub struct AttnWeights {
    /// `attn_norm.weight` bf16 [dim].
    pub attn_norm: Array,
    /// `hc_attn_fn` f32 [(2 + hc) * hc, hc * dim].
    pub hc_attn_fn: Array,
    /// `hc_attn_base` f32 [(2 + hc) * hc].
    pub hc_attn_base: Array,
    /// `hc_attn_scale` f32 [3].
    pub hc_attn_scale: Array,
    /// mxfp8 [q_lora, dim].
    pub wq_a: Proj,
    /// mxfp8 [heads_local * head_dim, q_lora].
    pub wq_b: Proj,
    /// mxfp8 [head_dim, dim].
    pub wkv: Proj,
    /// bf16 [o_groups_local * o_lora, n_heads / o_groups * head_dim] (not quantized in the checkpoint).
    pub wo_a: Array,
    /// `wo_a` as mxfp8 group 32 (derived; dequantizes to `wo_a` bit for bit).
    pub wo_a_mx: Proj,
    /// mxfp8 [dim, o_groups_local * o_lora].
    pub wo_b: Proj,
    /// `attn.attn_sink` f32 [heads_local].
    pub attn_sink: Array,
    /// `attn.q_norm.weight` bf16 [q_lora].
    pub q_norm: Array,
    /// `attn.kv_norm.weight` bf16 [head_dim].
    pub kv_norm: Array,
    /// KV source layers only.
    pub compressor: Option<Compressor>,
    /// Index source layers only.
    pub indexer: Option<Indexer>,
}

/// `attn.compressor.*` of a KV source layer.
#[derive(Clone, Debug)]
pub struct Compressor {
    /// The layer's compress ratio (1 or 2 in the checkpoint).
    pub ratio: u32,
    /// bf16 [head_dim, dim].
    pub wkv: Array,
    /// bf16 [head_dim, dim]; ratio > 1 only.
    pub wgate: Option<Array>,
    /// bf16 [head_dim].
    pub norm: Array,
    /// `wkv` as f32 [head_dim, dim]; ratio > 1 only (ratio 1 decodes `norm(wkv(x))` in bf16).
    pub wkv32: Option<Array>,
    /// `wgate` as f32 [head_dim, dim]; ratio > 1 only.
    pub wgate32: Option<Array>,
}

/// `attn.indexer.*` of an index source layer.
#[derive(Clone, Debug)]
pub struct Indexer {
    /// mxfp8 [index_n_heads * index_head_dim, q_lora] (replicated).
    pub wq_b: Proj,
    /// bf16 [index_n_heads, dim].
    pub weights_proj: Array,
    /// bf16 [index_head_dim, head_dim]; KV source layers only (they produce the index keys).
    pub wk: Option<Array>,
    /// bf16 [index_head_dim]; KV source layers only.
    pub k_norm: Option<Array>,
}

/// The MoE sublayer and its hyper-connection mix (`layers.N.ffn.*`, `ffn_norm`, `hc_ffn_*`).
#[derive(Clone, Debug)]
pub struct FfnWeights {
    /// `ffn_norm.weight` bf16 [dim].
    pub ffn_norm: Array,
    /// `hc_ffn_fn` f32 [(2 + hc) * hc, hc * dim].
    pub hc_ffn_fn: Array,
    /// `hc_ffn_base` f32 [(2 + hc) * hc].
    pub hc_ffn_base: Array,
    /// `hc_ffn_scale` f32 [3].
    pub hc_ffn_scale: Array,
    /// `ffn.gate.weight` bf16 [n_routed, dim].
    pub gate_weight: Array,
    /// `ffn.gate.bias` f32 [n_routed].
    pub gate_bias: Array,
    /// `ffn.gate.bias_vl` f32 [n_routed] (replicated): the router's expert-selection bias on image rows, in place
    /// of `gate_bias` (the route weights still come from the unbiased scores). None when the weights hold none (the
    /// reduced model); [`LayerWeights::load`] leaves it None and the model load sets it.
    pub gate_bias_vl: Option<Array>,
    /// mxfp4 [n_routed, inter_local, dim].
    pub experts_w1: Proj,
    /// mxfp4 [n_routed, inter_local, dim].
    pub experts_w3: Proj,
    /// mxfp4 [n_routed, dim, inter_local].
    pub experts_w2: Proj,
    /// mxfp8 [inter_local, dim].
    pub shared_experts_w1: Proj,
    /// mxfp8 [inter_local, dim].
    pub shared_experts_w3: Proj,
    /// mxfp8 [dim, inter_local].
    pub shared_experts_w2: Proj,
}

fn layer_prefix(layer: usize) -> String {
    format!("language_model.layers.{layer}.")
}

/// Collects the specs of the tensors read.
struct Specs<'a> {
    cfg: &'a Config,
    out: Vec<TensorSpec>,
}

impl Specs<'_> {
    fn dense(&mut self, name: String, dtype: Dtype, shape: &[usize]) {
        let shape = shape.iter().map(|&d| d as i32).collect();
        self.out.push(TensorSpec { name, dtype, shape });
    }

    /// `module`'s `.weight` and `.scales` for the logical matrix `[.., out, in]`.
    fn proj(&mut self, module: String, shape: &[usize]) -> Result<()> {
        let q = self
            .cfg
            .quant(&module)
            .ok_or_else(|| anyhow!("{module} is not in quantized_modules"))?;
        let (lead, k) = shape.split_at(shape.len() - 1);
        let k = k[0];
        let (bits, gs) = (q.bits as usize, q.group_size as usize);
        ensure!(
            k.is_multiple_of(gs) && (k * bits).is_multiple_of(32),
            "{module}: {k} inputs do not pack in groups of {gs}"
        );
        let mut w = lead.to_vec();
        w.push(k * bits / 32);
        let mut s = lead.to_vec();
        s.push(k / gs);
        self.dense(format!("{module}.weight"), Dtype::U32, &w);
        self.dense(format!("{module}.scales"), Dtype::U8, &s);
        Ok(())
    }

    fn layer(&mut self, l: usize, size: usize) -> Result<()> {
        let c = self.cfg;
        let t = &c.text_config;
        let p = layer_prefix(l);
        let (dim, hc) = (c.dim(), c.hc_mult());
        let mix = (2 + hc) * hc;
        let (hd, ql) = (c.head_dim(), t.q_lora_rank);
        let og = c.o_groups_local(size);
        let inter = c.moe_inter_local(size);
        let ne = t.n_routed_experts;

        self.dense(format!("{p}attn_norm.weight"), Dtype::BF16, &[dim]);
        self.dense(format!("{p}ffn_norm.weight"), Dtype::BF16, &[dim]);
        for s in ["attn", "ffn"] {
            self.dense(format!("{p}hc_{s}_fn"), Dtype::F32, &[mix, hc * dim]);
            self.dense(format!("{p}hc_{s}_base"), Dtype::F32, &[mix]);
            self.dense(format!("{p}hc_{s}_scale"), Dtype::F32, &[3]);
        }

        self.proj(format!("{p}attn.wq_a"), &[ql, dim])?;
        self.proj(format!("{p}attn.wq_b"), &[c.heads_local(size) * hd, ql])?;
        self.proj(format!("{p}attn.wkv"), &[hd, dim])?;
        self.proj(format!("{p}attn.wo_b"), &[dim, og * t.o_lora_rank])?;
        let group_in = t.num_attention_heads / t.o_groups * hd;
        self.dense(
            format!("{p}attn.wo_a.weight"),
            Dtype::BF16,
            &[og * t.o_lora_rank, group_in],
        );
        self.dense(
            format!("{p}attn.attn_sink"),
            Dtype::F32,
            &[c.heads_local(size)],
        );
        self.dense(format!("{p}attn.q_norm.weight"), Dtype::BF16, &[ql]);
        self.dense(format!("{p}attn.kv_norm.weight"), Dtype::BF16, &[hd]);

        let kv_source = c.kv_source_layers().contains(&l);
        if kv_source {
            self.dense(
                format!("{p}attn.compressor.wkv.weight"),
                Dtype::BF16,
                &[hd, dim],
            );
            if c.compress_ratio(l) > 1 {
                self.dense(
                    format!("{p}attn.compressor.wgate.weight"),
                    Dtype::BF16,
                    &[hd, dim],
                );
            }
            self.dense(
                format!("{p}attn.compressor.norm.weight"),
                Dtype::BF16,
                &[hd],
            );
        }
        if c.index_source_layers().contains(&l) {
            let (ih, id) = (t.index_n_heads, c.index_head_dim());
            self.proj(format!("{p}attn.indexer.wq_b"), &[ih * id, ql])?;
            self.dense(
                format!("{p}attn.indexer.weights_proj.weight"),
                Dtype::BF16,
                &[ih, dim],
            );
            if kv_source {
                self.dense(format!("{p}attn.indexer.wk.weight"), Dtype::BF16, &[id, hd]);
                self.dense(format!("{p}attn.indexer.k_norm.weight"), Dtype::BF16, &[id]);
            }
        }

        self.dense(format!("{p}ffn.gate.weight"), Dtype::BF16, &[ne, dim]);
        self.dense(format!("{p}ffn.gate.bias"), Dtype::F32, &[ne]);
        self.proj(format!("{p}ffn.experts.w1"), &[ne, inter, dim])?;
        self.proj(format!("{p}ffn.experts.w3"), &[ne, inter, dim])?;
        self.proj(format!("{p}ffn.experts.w2"), &[ne, dim, inter])?;
        self.proj(format!("{p}ffn.shared_experts.w1"), &[inter, dim])?;
        self.proj(format!("{p}ffn.shared_experts.w3"), &[inter, dim])?;
        self.proj(format!("{p}ffn.shared_experts.w2"), &[dim, inter])?;
        Ok(())
    }

    fn top(&mut self) {
        let (v, dim) = (self.cfg.vocab(), self.cfg.dim());
        self.dense("language_model.embed.weight".into(), Dtype::BF16, &[v, dim]);
        self.dense("language_model.norm.weight".into(), Dtype::BF16, &[dim]);
        self.dense("language_model.head.weight".into(), Dtype::BF16, &[v, dim]);
    }
}

/// The specs of layer `layer`'s tensors in a checkpoint sliced for `size` ranks.
pub fn layer_specs(cfg: &Config, layer: usize, size: usize) -> Result<Vec<TensorSpec>> {
    let mut s = Specs { cfg, out: vec![] };
    s.layer(layer, size)?;
    Ok(s.out)
}

/// Every tensor the backbone reads (embed, norm, head, then each layer's), with this rank's shapes in a
/// checkpoint sliced for `size` ranks. The Engram stage's tensors are not in it.
pub fn checkpoint_specs(cfg: &Config, size: usize) -> Result<Vec<TensorSpec>> {
    let mut s = Specs { cfg, out: vec![] };
    s.top();
    for l in 0..cfg.n_layers() {
        s.layer(l, size)?;
    }
    Ok(s.out)
}

/// The checkpoint tensors the Engram stage reads: each Engram layer's `wkv` (quantized), `q_weight`
/// and `k_weight`. Its embedding tables are not in the index (`omlx_deepseek_v41.engram_tables`).
pub fn engram_names(cfg: &Config) -> Vec<String> {
    let mut v = vec![];
    for &l in cfg.engram_layers() {
        let p = layer_prefix(l);
        for n in ["wkv.weight", "wkv.scales", "q_weight", "k_weight"] {
            v.push(format!("{p}engram.{n}"));
        }
    }
    v
}

/// Each layer's vision router bias, `ffn.gate.bias_vl`, in layer order: optional (all or none of them), read when
/// present ([`FfnWeights::gate_bias_vl`]; the reduced model has none).
pub fn bias_vl_names(cfg: &Config) -> Vec<String> {
    (0..cfg.n_layers())
        .map(|l| format!("{}ffn.gate.bias_vl", layer_prefix(l)))
        .collect()
}

/// Every layer's `ffn.gate.bias_vl` f32 [n_routed], fetched, checked (dtype, shape, every value finite) and
/// evaluated, when the weights serve them (`served`: the names [`check_names`] checked); None when they serve none.
/// A partial set is an error naming the first layer without one.
fn read_bias_vl(
    cfg: &Config,
    w: &dyn WeightSource,
    served: &[String],
) -> Result<Option<Vec<Array>>> {
    let names = bias_vl_names(cfg);
    let have: BTreeSet<&str> = served.iter().map(String::as_str).collect();
    let present: Vec<bool> = names.iter().map(|n| have.contains(n.as_str())).collect();
    if !present.contains(&true) {
        return Ok(None);
    }
    if let Some(l) = present.iter().position(|&p| !p) {
        bail!(
            "the weights hold ffn.gate.bias_vl for some layers but not layer {l} ({}): all or none",
            names[l]
        );
    }
    let ne = cfg.text_config.n_routed_experts;
    let mut out = Vec::with_capacity(names.len());
    for name in &names {
        let a = w
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        ensure!(
            a.dtype() == Dtype::F32 && a.shape() == [ne as i32],
            "{name}: {:?} {:?}, expected F32 [{ne}]",
            a.dtype(),
            a.shape()
        );
        eval(&[&a])?;
        ensure!(
            a.to_vec::<f32>()?.iter().all(|v| v.is_finite()),
            "{name}: non-finite values"
        );
        out.push(a);
    }
    Ok(Some(out))
}

/// `quantized_modules` must be exactly the projections of `specs`, the Engram `wkv`s and the DSpark draft's (a dir
/// with the stages: `dspark::draft::draft_names`).
fn check_quantized(cfg: &Config, specs: &[TensorSpec]) -> Result<()> {
    let draft = crate::dspark::draft::draft_names(cfg)?;
    let read: BTreeSet<String> = specs
        .iter()
        .map(|s| s.name.as_str())
        .chain(engram_names(cfg).iter().map(String::as_str))
        .chain(draft.iter().map(String::as_str))
        .filter_map(|n| n.strip_suffix(".scales"))
        .map(str::to_owned)
        .collect();
    let listed: BTreeSet<String> = cfg
        .omlx_deepseek_v41
        .quantized_modules
        .keys()
        .cloned()
        .collect();
    let unread: Vec<_> = listed.difference(&read).take(8).collect();
    ensure!(
        unread.is_empty(),
        "quantized_modules lists modules nothing reads: {unread:?}"
    );
    let unlisted: Vec<_> = read.difference(&listed).take(8).collect();
    ensure!(
        unlisted.is_empty(),
        "projections missing from quantized_modules: {unlisted:?}"
    );
    Ok(())
}

/// The names the weights serve (a segment's own, else those in `<dir>/model.safetensors.index.json`) must be exactly
/// `specs`, [`engram_names`] and the DSpark draft's (`dspark::draft::draft_names`), plus any of [`bias_vl_names`].
/// Returns the served names.
fn check_names(
    cfg: &Config,
    w: &dyn WeightSource,
    dir: &Path,
    specs: &[TensorSpec],
) -> Result<Vec<String>> {
    let (names, what) = match w.names() {
        Some(n) => (n, "the resident segment".to_string()),
        None => (index_names(dir)?, dir.display().to_string()),
    };
    let have: BTreeSet<&str> = names.iter().map(String::as_str).collect();
    let engram = engram_names(cfg);
    let draft = crate::dspark::draft::draft_names(cfg)?;
    let optional = bias_vl_names(cfg);
    let optional: BTreeSet<&str> = optional.iter().map(String::as_str).collect();
    let want: BTreeSet<&str> = specs
        .iter()
        .map(|s| s.name.as_str())
        .chain(engram.iter().map(String::as_str))
        .chain(draft.iter().map(String::as_str))
        .collect();
    let missing: Vec<_> = want.difference(&have).take(8).collect();
    let extra: Vec<_> = have
        .iter()
        .filter(|n| !want.contains(*n) && !optional.contains(*n))
        .take(8)
        .collect();
    ensure!(
        missing.is_empty() && extra.is_empty(),
        "incomplete checkpoint {what}: missing={missing:?}, extra={extra:?}"
    );
    Ok(names)
}

/// The tensor names of `<dir>/model.safetensors.index.json`.
fn index_names(dir: &Path) -> Result<Vec<String>> {
    let p = dir.join("model.safetensors.index.json");
    let text = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
    let v: serde_json::Value =
        serde_json::from_str(&text).with_context(|| format!("parse {}", p.display()))?;
    let map = v["weight_map"]
        .as_object()
        .ok_or_else(|| anyhow!("{}: no weight_map", p.display()))?;
    Ok(map.keys().cloned().collect())
}

/// The tensors of a set of specs, fetched and checked.
struct Tensors {
    map: HashMap<String, Array>,
    cfg_quant: HashMap<String, QuantSpec>,
}

impl Tensors {
    fn fetch(w: &dyn WeightSource, cfg: &Config, specs: &[TensorSpec]) -> Result<Self> {
        let mut map = HashMap::with_capacity(specs.len());
        let mut cfg_quant = HashMap::new();
        for s in specs {
            let a = w
                .get(&s.name)
                .with_context(|| format!("missing tensor {}", s.name))?;
            ensure!(
                a.dtype() == s.dtype && a.shape() == s.shape,
                "{}: {:?} {:?}, expected {:?} {:?}",
                s.name,
                a.dtype(),
                a.shape(),
                s.dtype,
                s.shape
            );
            if let Some(m) = s.name.strip_suffix(".scales") {
                cfg_quant.insert(m.to_owned(), cfg.quant(m).expect("checked by Specs"));
            }
            map.insert(s.name.clone(), a);
        }
        Ok(Self { map, cfg_quant })
    }

    fn take(&mut self, name: &str) -> Array {
        self.map
            .remove(name)
            .unwrap_or_else(|| panic!("{name} is not in the specs"))
    }

    fn opt(&mut self, name: &str) -> Option<Array> {
        self.map.remove(name)
    }

    fn proj(&mut self, module: &str) -> Proj {
        Proj {
            weight: self.take(&format!("{module}.weight")),
            scales: self.take(&format!("{module}.scales")),
            spec: self.cfg_quant[module],
        }
    }
}

impl LayerWeights {
    /// Layer `layer`'s weights for a rank of `size`, with its derived tensors evaluated.
    pub fn load(w: &dyn WeightSource, cfg: &Config, layer: usize, size: usize) -> Result<Self> {
        let specs = layer_specs(cfg, layer, size)?;
        let mut t = Tensors::fetch(w, cfg, &specs)?;
        let p = layer_prefix(layer);
        let n = |s: &str| format!("{p}{s}");

        let compressor = match t.opt(&n("attn.compressor.wkv.weight")) {
            None => None,
            Some(wkv) => {
                let wgate = t.opt(&n("attn.compressor.wgate.weight"));
                let (wkv32, wgate32) = match &wgate {
                    Some(g) => (
                        Some(ops::astype(&wkv, Dtype::F32)?),
                        Some(ops::astype(g, Dtype::F32)?),
                    ),
                    None => (None, None),
                };
                Some(Compressor {
                    ratio: cfg.compress_ratio(layer) as u32,
                    wkv,
                    wgate,
                    norm: t.take(&n("attn.compressor.norm.weight")),
                    wkv32,
                    wgate32,
                })
            }
        };
        let indexer = t
            .opt(&n("attn.indexer.weights_proj.weight"))
            .map(|weights_proj| Indexer {
                wq_b: t.proj(&n("attn.indexer.wq_b")),
                weights_proj,
                wk: t.opt(&n("attn.indexer.wk.weight")),
                k_norm: t.opt(&n("attn.indexer.k_norm.weight")),
            });
        let wo_a = t.take(&n("attn.wo_a.weight"));
        let attn = AttnWeights {
            attn_norm: t.take(&n("attn_norm.weight")),
            hc_attn_fn: t.take(&n("hc_attn_fn")),
            hc_attn_base: t.take(&n("hc_attn_base")),
            hc_attn_scale: t.take(&n("hc_attn_scale")),
            wq_a: t.proj(&n("attn.wq_a")),
            wq_b: t.proj(&n("attn.wq_b")),
            wkv: t.proj(&n("attn.wkv")),
            wo_a_mx: woa_mxfp8(&wo_a).with_context(|| format!("layer {layer}"))?,
            wo_a,
            wo_b: t.proj(&n("attn.wo_b")),
            attn_sink: t.take(&n("attn.attn_sink")),
            q_norm: t.take(&n("attn.q_norm.weight")),
            kv_norm: t.take(&n("attn.kv_norm.weight")),
            compressor,
            indexer,
        };
        let ffn = FfnWeights {
            ffn_norm: t.take(&n("ffn_norm.weight")),
            hc_ffn_fn: t.take(&n("hc_ffn_fn")),
            hc_ffn_base: t.take(&n("hc_ffn_base")),
            hc_ffn_scale: t.take(&n("hc_ffn_scale")),
            gate_weight: t.take(&n("ffn.gate.weight")),
            gate_bias: t.take(&n("ffn.gate.bias")),
            gate_bias_vl: None,
            experts_w1: t.proj(&n("ffn.experts.w1")),
            experts_w3: t.proj(&n("ffn.experts.w3")),
            experts_w2: t.proj(&n("ffn.experts.w2")),
            shared_experts_w1: t.proj(&n("ffn.shared_experts.w1")),
            shared_experts_w3: t.proj(&n("ffn.shared_experts.w3")),
            shared_experts_w2: t.proj(&n("ffn.shared_experts.w2")),
        };
        if let Some(name) = t.map.keys().next() {
            bail!("{name} is in the specs but not in the layer weights");
        }
        if let Some(c) = &attn.compressor
            && let (Some(a), Some(b)) = (&c.wkv32, &c.wgate32)
        {
            eval(&[a, b])?;
        }
        Ok(Self { attn, ffn })
    }
}

/// `wo_a` [rows, k] bf16 (2-D) as mxfp8 group 32 (`decode_fused._woa_mxfp8`), evaluated. Err unless it
/// dequantizes to `wo_a` bit for bit.
pub fn woa_mxfp8(wo_a: &Array) -> Result<Proj> {
    let spec = QuantSpec {
        bits: 8,
        mode: QuantMode::Mxfp8,
        group_size: 32,
    };
    let (gs, bits, mode) = (spec.group_size as i32, spec.bits as i32, "mxfp8");
    let (weight, scales, _) = ops::quantize(wo_a, gs, bits, mode)?;
    let back = ops::dequantize(&Quantized {
        w: &weight,
        scales: &scales,
        biases: None,
        group_size: gs,
        bits,
        mode,
    })?;
    // Compared as f32 bits: exact for a bf16 or f32 `back`, and -0.0 / NaN payloads count.
    ensure!(wo_a.shape().len() == 2, "wo_a shape {:?}", wo_a.shape());
    let bits32 =
        |a: &Array| -> Result<Array> { ops::view(&ops::astype(a, Dtype::F32)?, Dtype::U32) };
    let eq = ops::equal(&bits32(&back)?, &bits32(wo_a)?)?;
    let same = ops::all(&eq, &[0, 1], false)?;
    eval(&[&weight, &scales, &same])?;
    ensure!(
        back.shape() == wo_a.shape() && same.to_vec::<bool>()? == [true],
        "wo_a {:?} does not round-trip through mxfp8",
        wo_a.shape()
    );
    Ok(Proj {
        weight,
        scales,
        spec,
    })
}

/// Rank `rank`'s rows `[rank * half, (rank + 1) * half)` of the head `[vocab, dim]`, `half = vocab / size`.
pub fn head_half(head: &Array, rank: usize, size: usize) -> Result<Array> {
    let s = head.shape();
    ensure!(s.len() == 2, "head shape {s:?}");
    let rows = usize::try_from(s[0])?;
    ensure!(
        rank < size && rows.is_multiple_of(size),
        "{rows} head rows do not split in {size}"
    );
    let half = (rows / size) as i32;
    let r = rank as i32;
    // A copy, so the half owns its rows and the whole head can be dropped.
    let h = ops::contiguous(&ops::slice(
        head,
        &[r * half, 0],
        &[(r + 1) * half, s[1]],
        &[1, 1],
    )?)?;
    eval(&[&h])?;
    Ok(h)
}

/// `Model::load` for rank `rank` of `size`.
pub(crate) fn load(
    w: &dyn WeightSource,
    cfg: &Config,
    rank: usize,
    size: usize,
    token_map: crate::decode::engram::TokenMap,
) -> Result<Model> {
    ensure!(rank < size, "rank {rank} of {size}");
    cfg.check_size(size)?;
    let dir = cfg.dir.as_deref().context(
        "the name check, Engram tables and token map need the model directory (Config::from_dir)",
    )?;
    let specs = checkpoint_specs(cfg, size)?;
    check_quantized(cfg, &specs)?;
    let served = check_names(cfg, w, dir, &specs)?;
    let bias_vl = read_bias_vl(cfg, w, &served)?;
    let mut top = Tensors::fetch(w, cfg, &specs[..3])?;
    let embed = top.take("language_model.embed.weight");
    let norm = top.take("language_model.norm.weight");
    let head_half = head_half(&top.take("language_model.head.weight"), rank, size)?;
    let mut layers: Vec<LayerWeights> = (0..cfg.n_layers())
        .map(|l| LayerWeights::load(w, cfg, l, size).with_context(|| format!("layer {l}")))
        .collect::<Result<_>>()?;
    if let Some(vl) = bias_vl {
        for (lw, b) in layers.iter_mut().zip(vl) {
            lw.ffn.gate_bias_vl = Some(b);
        }
    }
    // Engram::load reads only the rank and size of the collective.
    let engram = Engram::load(
        &engram_cfg(cfg)?,
        dir,
        w,
        &Identity::new(rank, size),
        token_map,
    )?;
    let stages = Stages::new(cfg, size, &layers)?;
    let prefill = crate::prefill::Stages::new(cfg, dir, w, size, token_map, engram.tables.clone())?;
    Ok(Model {
        cfg: cfg.clone(),
        rank,
        size,
        embed,
        norm,
        head_half,
        layers,
        engram,
        index: IndexStage::new(cfg)?,
        stages,
        prefill,
    })
}
