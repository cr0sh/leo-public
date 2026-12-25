//! DeepSeek-V4.1 model configuration.
//!
//! Parsed from the model directory's `config.json`: the `text_config` (model shape) and the
//! `omlx_deepseek_v41` section (quantized modules, Engram tables, tensor-parallel shard), as
//! `omlx:patches/deepseek_v41/config.py` (`ModelConfig.from_dict`, `validate`) reads them. Only the
//! fields Leo uses are kept; [`Config::sha`] hashes this parsed form.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// A model's configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Config {
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub text_config: TextConfig,
    pub omlx_deepseek_v41: Format,
    /// The model directory `from_dir` read it from (tokenizer.json, the index, `engram/` tables);
    /// None from `from_json`. Not part of [`Config::sha`].
    #[serde(skip)]
    pub dir: Option<PathBuf>,
}

/// The model shape (`config.json` `text_config`; field names are the JSON keys).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub swiglu_limit: f64,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub rope_scaling: RopeScaling,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub scoring_func: String,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f64,
    pub sliding_window: usize,
    /// One entry per layer, MTP/draft layers included (43 for 40 backbone layers); read through
    /// [`Config::compress_ratio`], which only takes backbone layers.
    pub compress_ratios: Vec<usize>,
    pub compress_rope_theta: f64,
    pub kv_source_layer_ids: Vec<usize>,
    pub index_source_layer_ids: Vec<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer_id: i64,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f64,
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<u64>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: u64,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: u32,
    pub engram_compressed_vocab_size: usize,
}

/// YaRN rope scaling (`text_config.rope_scaling`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RopeScaling {
    pub rope_type: String,
    pub factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub original_max_position_embeddings: usize,
}

/// The oMLX checkpoint format section (`config.json` `omlx_deepseek_v41`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Format {
    pub version: u32,
    /// Module name (e.g. `language_model.layers.0.attn.wq_a`) → its packing. Its `.weight` and
    /// `.scales` are in the checkpoint.
    pub quantized_modules: BTreeMap<String, QuantSpec>,
    /// Engram table module name → where its rows live (files under `engram/`, not in the index).
    pub engram_tables: BTreeMap<String, EngramTable>,
    pub tensor_shard: TensorShard,
    pub preserve_mtp: bool,
}

/// How a quantized module is packed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantSpec {
    pub bits: u32,
    pub mode: QuantMode,
    #[serde(default = "default_group_size")]
    pub group_size: u32,
}

fn default_group_size() -> u32 {
    32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantMode {
    Mxfp8,
    Mxfp4,
}

impl QuantMode {
    /// The bits per element the mode packs.
    pub fn bits(self) -> u32 {
        match self {
            QuantMode::Mxfp8 => 8,
            QuantMode::Mxfp4 => 4,
        }
    }
}

/// An Engram embedding table's location (`omlx_deepseek_v41.engram_tables` entry). File paths are
/// relative to the model directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EngramTable {
    pub weight_key: String,
    pub weight_file: String,
    pub scale_key: String,
    pub scale_file: String,
    pub bias_key: Option<String>,
    pub bits: Option<u32>,
    pub group_size: Option<u32>,
}

/// The tensor-parallel slicing the checkpoint was written with: `size` ranks, each with its own
/// pre-sliced shards. Leo only reads even splits (`split` null).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TensorShard {
    pub size: usize,
    pub split: Option<serde_json::Value>,
}

impl Config {
    /// Reads `<model_dir>/config.json`.
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let p = model_dir.join("config.json");
        let s = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let mut c = Self::from_json(&s).with_context(|| format!("parse {}", p.display()))?;
        c.dir = Some(model_dir.to_path_buf());
        Ok(c)
    }

    /// Parses and validates a `config.json` text.
    pub fn from_json(s: &str) -> Result<Self> {
        let c: Config = serde_json::from_str(s)?;
        c.validate()?;
        Ok(c)
    }

    fn validate(&self) -> Result<()> {
        let t = &self.text_config;
        let f = &self.omlx_deepseek_v41;
        ensure!(
            f.version == 1,
            "omlx_deepseek_v41 version {} is not 1",
            f.version
        );
        ensure!(
            f.tensor_shard.split.is_none(),
            "uneven tensor split {:?} is not supported",
            f.tensor_shard.split
        );
        ensure!(f.tensor_shard.size >= 1, "tensor_shard.size is 0");
        for (name, q) in &f.quantized_modules {
            ensure!(
                q.bits == q.mode.bits(),
                "{name}: {} bits with mode {:?}",
                q.bits,
                q.mode
            );
        }
        ensure!(
            t.compress_ratios.len() >= t.num_hidden_layers,
            "compress_ratios must cover every backbone layer"
        );
        ensure!(
            t.num_attention_heads.is_multiple_of(t.o_groups),
            "{} heads do not divide into {} output groups",
            t.num_attention_heads,
            t.o_groups
        );
        ensure!(
            t.head_dim.is_multiple_of(32) && t.index_head_dim.is_multiple_of(32),
            "head_dim and index_head_dim must divide by 32"
        );
        ensure!(t.n_shared_experts == 1, "expected one shared expert");
        ensure!(
            (1..=t.n_routed_experts).contains(&t.num_experts_per_tok),
            "invalid routed expert count"
        );
        ensure!(
            t.engram_layer_ids.len() == t.engram_num_embeddings.len(),
            "Engram layer/table counts differ"
        );
        for &l in t
            .kv_source_layer_ids
            .iter()
            .chain(&t.index_source_layer_ids)
            .chain(&t.engram_layer_ids)
        {
            ensure!(l < t.num_hidden_layers, "layer id {l} is past the backbone");
        }
        // As config.py `validate`: every compressed layer reads an earlier KV source of the same
        // ratio and an index source at or after that KV source.
        for l in 0..t.num_hidden_layers {
            let r = t.compress_ratios[l];
            if r == 0 {
                continue;
            }
            let (Some(kv), Some(ix)) = (self.kv_source(l), self.index_source(l)) else {
                bail!("layer {l} has no compatible KV/index source");
            };
            ensure!(
                t.compress_ratios[kv] == r && ix >= kv,
                "layer {l} has no compatible KV/index source"
            );
        }
        Ok(())
    }

    /// sha256 of the canonical re-serialisation of the parsed config (`Control::Hello::config_sha`).
    pub fn sha(&self) -> [u8; 32] {
        let bytes = serde_json::to_vec(self).expect("serialize Config");
        Sha256::digest(&bytes).into()
    }

    /// Checks that the checkpoint was sliced for `size` ranks and that the per-rank shapes divide.
    pub fn check_size(&self, size: usize) -> Result<()> {
        let t = &self.text_config;
        ensure!(
            self.omlx_deepseek_v41.tensor_shard.size == size,
            "checkpoint is sliced for {} ranks, the collective has {size}",
            self.omlx_deepseek_v41.tensor_shard.size
        );
        for (what, n) in [
            ("output groups", t.o_groups),
            ("expert neurons", t.moe_intermediate_size),
            ("vocab rows", t.vocab_size),
            ("hc streams", t.hc_mult),
        ] {
            ensure!(
                n.is_multiple_of(size),
                "{n} {what} do not divide by {size} ranks"
            );
        }
        Ok(())
    }

    pub fn dim(&self) -> usize {
        self.text_config.hidden_size
    }

    /// Backbone layers (draft/MTP layers are not loaded).
    pub fn n_layers(&self) -> usize {
        self.text_config.num_hidden_layers
    }

    pub fn vocab(&self) -> usize {
        self.text_config.vocab_size
    }

    /// Sliding window rows (slot 1 holds at most this many).
    pub fn window(&self) -> usize {
        self.text_config.sliding_window
    }

    pub fn hc_mult(&self) -> usize {
        self.text_config.hc_mult
    }

    pub fn norm_eps(&self) -> f32 {
        self.text_config.rms_norm_eps as f32
    }

    pub fn head_dim(&self) -> usize {
        self.text_config.head_dim
    }

    pub fn index_head_dim(&self) -> usize {
        self.text_config.index_head_dim
    }

    pub fn rope_head_dim(&self) -> usize {
        self.text_config.qk_rope_head_dim
    }

    /// The layer whose candidate blocks later index layers pre-filter by, if any.
    pub fn candidate_source_layer(&self) -> Option<usize> {
        usize::try_from(self.text_config.candidate_source_layer_id).ok()
    }

    /// `compress_ratios[layer]`: 0 = sliding window only, r = attends to KV compressed r-to-1.
    /// Panics past the backbone (the trailing entries are draft layers).
    pub fn compress_ratio(&self, layer: usize) -> usize {
        assert!(
            layer < self.n_layers(),
            "layer {layer} is past the backbone"
        );
        self.text_config.compress_ratios[layer]
    }

    /// The cache ratio of `layer` (`language.py` `make_cache`): its compress ratio if it is a KV
    /// source layer, else 0. Snapshot metadata carries it.
    pub fn ratio(&self, layer: usize) -> usize {
        if self.text_config.kv_source_layer_ids.contains(&layer) {
            self.compress_ratio(layer)
        } else {
            0
        }
    }

    /// The KV source layer whose compressed KV `layer` reads, if it reads one (`config.py`
    /// `pipeline_stage_starts`: the last KV source at or before it).
    pub fn kv_source(&self, layer: usize) -> Option<usize> {
        if self.compress_ratio(layer) == 0 {
            return None;
        }
        let t = &self.text_config;
        t.kv_source_layer_ids
            .iter()
            .copied()
            .filter(|&s| s <= layer)
            .max()
    }

    /// Whether `layer` reads compressed KV that no layer after it reads.
    pub fn last_kv_reader(&self, layer: usize) -> bool {
        let source = self.kv_source(layer);
        source.is_some() && (layer + 1 == self.n_layers() || self.kv_source(layer + 1) != source)
    }

    /// The index source layer whose index keys `layer` reads, if it reads compressed KV.
    pub fn index_source(&self, layer: usize) -> Option<usize> {
        if self.compress_ratio(layer) == 0 {
            return None;
        }
        let t = &self.text_config;
        t.index_source_layer_ids
            .iter()
            .copied()
            .filter(|&s| s <= layer)
            .max()
    }

    pub fn kv_source_layers(&self) -> &[usize] {
        &self.text_config.kv_source_layer_ids
    }

    pub fn index_source_layers(&self) -> &[usize] {
        &self.text_config.index_source_layer_ids
    }

    /// Layers with an Engram block before them.
    pub fn engram_layers(&self) -> &[usize] {
        &self.text_config.engram_layer_ids
    }

    /// The packing of module `name` (e.g. `language_model.layers.0.attn.wq_a`), if it is quantized.
    pub fn quant(&self, name: &str) -> Option<QuantSpec> {
        self.omlx_deepseek_v41.quantized_modules.get(name).copied()
    }

    /// Attention heads per rank.
    pub fn heads_local(&self, size: usize) -> usize {
        self.o_groups_local(size)
            * (self.text_config.num_attention_heads / self.text_config.o_groups)
    }

    /// Output groups per rank (whole groups; each holds `n_heads / o_groups` heads).
    pub fn o_groups_local(&self, size: usize) -> usize {
        div(self.text_config.o_groups, size, "output groups")
    }

    /// Routed and shared expert neurons per rank.
    pub fn moe_inter_local(&self, size: usize) -> usize {
        div(
            self.text_config.moe_intermediate_size,
            size,
            "expert neurons",
        )
    }

    /// Head (vocab) rows per rank.
    pub fn half_rows(&self, size: usize) -> usize {
        div(self.text_config.vocab_size, size, "vocab rows")
    }
}

fn div(n: usize, size: usize, what: &str) -> usize {
    assert!(
        size > 0 && n.is_multiple_of(size),
        "{n} {what} do not divide by {size} ranks"
    );
    n / size
}
