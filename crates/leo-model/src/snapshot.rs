//! Cache snapshots in the reference runtime's format (its `snapshot_save` / `snapshot_load`).
//!
//! One safetensors file; tensor keys `"<layer>.<slot>"`; file metadata `{"<layer>": "{\"slots\": 7,
//! \"meta\": [\"deepseek_v41\", \"3\", \"<ratio>\"]}"}`. Leo writes all seven slots of every layer
//! (valid rows only) and reads only complete files; the slot dtypes and shapes are the matrix in
//! `cache.rs`. Version "4" (CED replay slots 7-10) is rejected.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use leo_mlx::{Array, Dtype};
use safetensors::tensor::{Dtype as StDtype, SafeTensors, TensorView};

use crate::cache::{
    INDEX_PACKING, KV_PACKING, WINDOW_PACKING, from_host_bytes, host_bytes, packed_width,
    pend_dtype,
};
use crate::{Cache, Config, Model, cache::Grown, cache::LayerCache};

const SLOTS: usize = 7;

fn to_st(dt: Dtype) -> Result<StDtype> {
    Ok(match dt {
        Dtype::U8 => StDtype::U8,
        Dtype::I32 => StDtype::I32,
        Dtype::I64 => StDtype::I64,
        Dtype::F32 => StDtype::F32,
        Dtype::BF16 => StDtype::BF16,
        dt => bail!("no cache slot has dtype {dt:?}"),
    })
}

fn from_st(dt: StDtype) -> Result<Dtype> {
    Ok(match dt {
        StDtype::U8 => Dtype::U8,
        StDtype::I32 => Dtype::I32,
        StDtype::I64 => Dtype::I64,
        StDtype::F32 => Dtype::F32,
        StDtype::BF16 => Dtype::BF16,
        dt => bail!("no cache slot has dtype {dt:?}"),
    })
}

/// The `snapshot_save` metadata value of a layer (`json.dumps` spacing).
fn layer_meta(ratio: usize) -> String {
    format!("{{\"slots\": {SLOTS}, \"meta\": [\"deepseek_v41\", \"3\", \"{ratio}\"]}}")
}

/// The ratio a layer's metadata value carries; rejects anything but 7 slots of version 3.
fn parse_meta(layer: usize, v: &str) -> Result<usize> {
    let j: serde_json::Value =
        serde_json::from_str(v).with_context(|| format!("layer {layer} metadata {v:?}"))?;
    let slots = j["slots"].as_u64();
    let meta: Vec<&str> = j["meta"]
        .as_array()
        .map(|m| m.iter().filter_map(|x| x.as_str()).collect())
        .unwrap_or_default();
    match meta.as_slice() {
        ["deepseek_v41", "4", _] => {
            bail!("layer {layer}: version 4 snapshot (CED replay slots) is not supported")
        }
        ["deepseek_v41", "3", r] if slots == Some(SLOTS as u64) => r
            .parse()
            .with_context(|| format!("layer {layer}: ratio {r:?}")),
        _ => bail!("layer {layer}: unknown cache metadata {v}"),
    }
}

impl Cache {
    /// Writes the cache in the snapshot format (valid rows only, never growth capacity).
    pub fn save(&self, p: &Path) -> Result<()> {
        let mut tensors = vec![];
        let mut meta = HashMap::new();
        for (l, layer) in self.layers.iter().enumerate() {
            meta.insert(l.to_string(), layer_meta(layer.ratio));
            for (s, a) in layer.slots().iter().enumerate() {
                let shape: Vec<usize> = a.shape().iter().map(|&d| d as usize).collect();
                tensors.push((format!("{l}.{s}"), to_st(a.dtype())?, shape, host_bytes(a)?));
            }
        }
        let views = tensors
            .iter()
            .map(|(k, dt, shape, b)| Ok((k.as_str(), TensorView::new(*dt, shape.clone(), b)?)))
            .collect::<Result<Vec<_>>>()?;
        safetensors::serialize_to_file(views, Some(meta), p)
            .with_context(|| format!("write {}", p.display()))
    }

    /// Reads a snapshot for `m`'s configuration (see [`Cache::load_with`]).
    pub fn load(p: &Path, m: &Model) -> Result<Self> {
        Self::load_with(p, &m.cfg)
    }

    /// Reads a snapshot written by `snapshot_save` or [`Cache::save`] and checks it against `cfg`:
    /// layer count, metadata (7 slots, version 3, the config's ratio), and every slot's dtype and
    /// shape against the offset. The loaded slots have no growth buffers (the first append
    /// allocates, as after the reference runtime's `fresh_copy`).
    pub fn load_with(p: &Path, cfg: &Config) -> Result<Self> {
        let buf = std::fs::read(p).with_context(|| format!("read {}", p.display()))?;
        let st = SafeTensors::deserialize(&buf)
            .with_context(|| format!("parse safetensors {}", p.display()))?;
        let (_, header) = SafeTensors::read_metadata(&buf)?;
        let meta = header
            .metadata()
            .as_ref()
            .with_context(|| format!("{}: no cache metadata", p.display()))?;
        let n = cfg.n_layers();
        ensure!(
            meta.len() == n,
            "{}: {} layers in the metadata, the config has {n}",
            p.display(),
            meta.len()
        );
        ensure!(
            st.len() == n * SLOTS,
            "{}: {} tensors, expected {} (7 slots of {n} layers)",
            p.display(),
            st.len(),
            n * SLOTS
        );
        let layers = (0..n)
            .map(|l| {
                load_layer(&st, meta, cfg, l).with_context(|| format!("{} layer {l}", p.display()))
            })
            .collect::<Result<_>>()?;
        Ok(Cache { layers })
    }
}

fn load_layer(
    st: &SafeTensors<'_>,
    meta: &HashMap<String, String>,
    cfg: &Config,
    l: usize,
) -> Result<LayerCache> {
    let v = meta
        .get(&l.to_string())
        .context("no metadata for the layer")?;
    let ratio = parse_meta(l, v)?;
    ensure!(
        ratio == cfg.ratio(l),
        "ratio {ratio}, the config has {}",
        cfg.ratio(l)
    );
    let slot = |s: usize, dt: Dtype, shape: &[i32]| -> Result<Array> {
        let t = st
            .tensor(&format!("{l}.{s}"))
            .with_context(|| format!("no slot {s}"))?;
        let got_dt = from_st(t.dtype()).with_context(|| format!("slot {s}"))?;
        let got: Vec<i32> = t.shape().iter().map(|&d| d as i32).collect();
        ensure!(
            got_dt == dt && got == shape,
            "slot {s} is {got_dt:?} {got:?}, expected {dt:?} {shape:?}"
        );
        from_host_bytes(t.data(), shape, dt)
    };
    let offset = slot(0, Dtype::I32, &[1])?.to_vec::<i32>()?[0];
    ensure!(offset >= 0, "offset {offset}");
    let (head, index) = (cfg.head_dim(), cfg.index_head_dim());
    let window_rows = offset.min(cfg.window() as i32);
    let compressed = if ratio > 0 { offset / ratio as i32 } else { 0 };
    let pending = if ratio > 1 { offset % ratio as i32 } else { 0 };
    let history_rows = {
        let t = st.tensor(&format!("{l}.6")).context("no slot 6")?;
        let shape = t.shape();
        ensure!(shape.len() == 2, "slot 6 is {shape:?}, expected [1, n]");
        shape[1] as i32
    };
    ensure!(
        history_rows == 0
            || (l == 0 && history_rows as usize == cfg.text_config.engram_max_ngram_size - 1),
        "Engram history of {history_rows} in layer {l}: only layer 0 holds one, empty or {} ids",
        cfg.text_config.engram_max_ngram_size - 1
    );
    Ok(LayerCache {
        ratio,
        offset,
        window: slot(
            1,
            Dtype::U8,
            &[1, window_rows, packed_width(WINDOW_PACKING, head)],
        )?,
        kv: Grown::new(slot(
            2,
            Dtype::U8,
            &[1, compressed, packed_width(KV_PACKING, head)],
        )?),
        index_k: Grown::new(slot(
            3,
            Dtype::U8,
            &[1, compressed, packed_width(INDEX_PACKING, index)],
        )?),
        pend_kv: slot(4, pend_dtype(ratio), &[1, pending, head as i32])?,
        pend_gate: slot(5, pend_dtype(ratio), &[1, pending, head as i32])?,
        history: slot(6, Dtype::I64, &[1, history_rows])?,
    })
}
