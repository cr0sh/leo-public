//! Tiny HF snapshots for tests (here and in other crates): the HF cache layout [`Checkpoint::open`] reads.
//!
//! `ROOT/models--ORG--NAME/snapshots/<REVISION>/` holds `config.json`, `model.safetensors.index.json`, the
//! tokenizer files and LICENSE, and the safetensors files, each a symlink to `../../blobs/<sha256 of its bytes>`
//! (the LFS id, as the HF cache names blobs).
//!
//! [`Checkpoint::open`]: super::Checkpoint::open

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

/// The fixture snapshots' commit.
pub const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

/// One tensor of a fixture file.
#[derive(Clone, Debug)]
pub struct FxTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data: Vec<u8>,
}

impl FxTensor {
    pub fn new(name: &str, dtype: &str, shape: &[u64], data: Vec<u8>) -> FxTensor {
        FxTensor {
            name: name.into(),
            dtype: dtype.into(),
            shape: shape.to_vec(),
            data,
        }
    }
}

/// A safetensors file's bytes: the tensors' data in reverse order of the list (so data order differs from name
/// order), the header padded to 8 bytes.
pub fn safetensors(tensors: &[FxTensor]) -> Vec<u8> {
    let mut header = Map::new();
    let mut data = Vec::new();
    for t in tensors.iter().rev() {
        let s = data.len();
        data.extend_from_slice(&t.data);
        header.insert(
            t.name.clone(),
            serde_json::json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [s, data.len()]}),
        );
    }
    let mut h = serde_json::to_vec(&Value::Object(header)).expect("json");
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&data);
    out
}

/// Writes a snapshot of `repo` ("ORG/NAME") under `root` with this config and these (file name, tensors) files;
/// returns the snapshot dir.
pub fn write_snapshot(
    root: &Path,
    repo: &str,
    config: &Value,
    files: &[(&str, Vec<FxTensor>)],
) -> Result<PathBuf> {
    let repo_dir = root.join(format!("models--{}", repo.replace('/', "--")));
    let snap = repo_dir.join("snapshots").join(REVISION);
    let blobs = repo_dir.join("blobs");
    std::fs::create_dir_all(&snap).with_context(|| format!("create {}", snap.display()))?;
    std::fs::create_dir_all(&blobs)?;
    std::fs::create_dir_all(repo_dir.join("refs"))?;
    std::fs::write(repo_dir.join("refs/main"), REVISION)?;
    let put = |name: &str, bytes: &[u8]| -> Result<()> {
        let sha = hex::encode(Sha256::digest(bytes));
        std::fs::write(blobs.join(&sha), bytes)?;
        std::os::unix::fs::symlink(Path::new("../../blobs").join(&sha), snap.join(name))
            .with_context(|| format!("symlink {name}"))
    };
    let mut wm = Map::new();
    for (f, ts) in files {
        for t in ts {
            wm.insert(t.name.clone(), Value::String(f.to_string()));
        }
        put(f, &safetensors(ts))?;
    }
    put(
        "model.safetensors.index.json",
        &serde_json::to_vec(&serde_json::json!({"metadata": {}, "weight_map": wm}))?,
    )?;
    put("config.json", &serde_json::to_vec_pretty(config)?)?;
    put("tokenizer.json", b"{\"fixture\": true}\n")?;
    put("tokenizer_config.json", b"{}\n")?;
    put("LICENSE", b"fixture\n")?;
    Ok(snap)
}
