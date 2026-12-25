//! The metadata dir of a converted model (`leo-shmd hf-meta`): config.json as tensor_export.py + export_dspark.py
//! write it, the tokenizer files and the snapshot's provenance.

use std::path::Path;

use anyhow::{Context, Result, anyhow};
use serde_json::{Map, Value, json};

use super::{Checkpoint, DROPPED, Group, convert, write_atomic};

/// The files copied from the snapshot as they are.
pub const SIDECARS: [&str; 3] = ["tokenizer.json", "tokenizer_config.json", "LICENSE"];

/// The converted config.json of a `size`-rank segment with the draft: the snapshot's config without
/// `quantization_config`, plus `omlx_deepseek_v41` (format version 1, the quantized modules of the target and the
/// draft, the Engram tables under `engram/`, `preserve_mtp`, the excluded tensor counts and `tensor_shard`). The
/// draft fields stay as in the snapshot (export_dspark.py restores them after tensor_export.py zeroed them).
pub fn meta_config(ck: &Checkpoint, size: usize) -> Result<Value> {
    let target = convert(ck, Group::Target)?;
    let draft = convert(ck, Group::Draft)?;
    let mut quantized = Map::new();
    for (m, bits) in target.quantized.iter().chain(&draft.quantized) {
        quantized.insert(
            m.clone(),
            json!({"bits": bits, "mode": format!("mxfp{bits}")}),
        );
    }
    let mut tables = Map::new();
    for (prefix, (wk, sk)) in target.engram.iter().chain(&draft.engram) {
        let file = |k: &str| format!("engram/{}", ck.weight_map[k]);
        tables.insert(
            format!("language_model.{prefix}"),
            json!({
                "weight_key": wk,
                "weight_file": file(wk),
                "scale_key": sk,
                "scale_file": sk.as_deref().map(file),
                "bias_key": null,
                "bits": null,
                "group_size": null,
            }),
        );
    }
    let excluded_vision = ck
        .weight_map
        .keys()
        .filter(|k| DROPPED.iter().any(|p| k.starts_with(p)))
        .count();
    let mut config = ck.config.clone();
    let obj = config
        .as_object_mut()
        .ok_or_else(|| anyhow!("config.json is not an object"))?;
    obj.remove("quantization_config");
    obj.insert(
        "omlx_deepseek_v41".into(),
        json!({
            "version": 1,
            "quantized_modules": quantized,
            "engram_tables": tables,
            "preserve_mtp": true,
            "excluded_draft_tensors": 0,
            "excluded_vision_tensors": excluded_vision,
            "tensor_shard": {"size": size, "split": null},
        }),
    );
    Ok(config)
}

/// Writes the metadata dir `out`: config.json ([`meta_config`]), the [`SIDECARS`] and provenance.json (every weight
/// file of the snapshot). With `expect`, first checks the config equals that config.json (as JSON values).
pub fn write_meta(ck: &Checkpoint, size: usize, out: &Path, expect: Option<&Path>) -> Result<()> {
    let config = meta_config(ck, size)?;
    if let Some(e) = expect {
        let want: Value = serde_json::from_slice(
            &std::fs::read(e).with_context(|| format!("read {}", e.display()))?,
        )
        .with_context(|| format!("parse {}", e.display()))?;
        if want != config {
            let (a, b) = (flatten(&config), flatten(&want));
            let diff: Vec<String> = a
                .iter()
                .filter(|(k, v)| b.get(*k) != Some(*v))
                .map(|(k, v)| {
                    format!(
                        "{k}: converted {v}, expected {}",
                        b.get(k).map_or("(none)".into(), |w| w.to_string())
                    )
                })
                .chain(
                    b.iter()
                        .filter(|(k, _)| !a.contains_key(*k))
                        .map(|(k, v)| format!("{k}: converted (none), expected {v}")),
                )
                .take(20)
                .collect();
            anyhow::bail!("config differs from {}:\n{}", e.display(), diff.join("\n"));
        }
    }
    std::fs::create_dir_all(out).with_context(|| format!("create {}", out.display()))?;
    for name in SIDECARS {
        let src = ck.dir.join(name);
        if src.is_file() {
            let bytes = std::fs::read(&src).with_context(|| format!("read {}", src.display()))?;
            write_atomic(&out.join(name), &bytes)?;
        }
    }
    write_atomic(
        &out.join("config.json"),
        (serde_json::to_string_pretty(&config)? + "\n").as_bytes(),
    )?;
    ck.snapshot_provenance()?.write_meta(out)
}

/// JSON leaves by path, for a readable difference.
fn flatten(v: &Value) -> std::collections::BTreeMap<String, Value> {
    fn go(p: String, v: &Value, out: &mut std::collections::BTreeMap<String, Value>) {
        match v {
            Value::Object(m) if !m.is_empty() => {
                for (k, x) in m {
                    go(format!("{p}/{k}"), x, out);
                }
            }
            _ => {
                out.insert(p, v.clone());
            }
        }
    }
    let mut out = std::collections::BTreeMap::new();
    go(String::new(), v, &mut out);
    out
}
