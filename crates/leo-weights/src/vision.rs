//! Weights for rank 0's vision encoder, separate from the decoder segment and [`crate::open`]. Serving takes them
//! by default when the model dir is the pinned checkpoint ([`CHECKPOINT_REPO`] at [`CHECKPOINT_REVISION`], whose
//! layout [`inspect`] checks), from leo.toml's `hf_snapshot` on rank 0's host, or from `--vision-weights DIR`.
//! Pass the HF snapshot directory (or an extracted bundle), not the converted model directory. Nothing here reads a
//! payload until [`VisionWeights::load`]: [`check_snapshot`] pairs a snapshot with the model dir's provenance (repo,
//! revision and every weight file's LFS sha256), and [`inspect`] checks all shard headers against the 1214 vision
//! layout. [`VisionWeights::load`] then reads just those tensors, in checkpoint precision. [`inspect`] checks the
//! layout, not a content hash.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, ops};
use leo_shm::hf::{self, Checkpoint, LayoutRow, Provenance};
use serde_json::Value;

/// The HF repo whose vision encoder [`inspect`]'s layout table describes.
pub const CHECKPOINT_REPO: &str = "deepseek-ai/DeepSeek-V4.1-Flash-1214";
/// The revision of [`CHECKPOINT_REPO`] the layout table was read from.
pub const CHECKPOINT_REVISION: &str = "8108c1f477ea07125394e8be834696f6f9b13cfe";

/// Whether `p` names the pinned checkpoint, [`CHECKPOINT_REPO`] at [`CHECKPOINT_REVISION`].
pub fn is_pinned(p: &Provenance) -> bool {
    p.repo == CHECKPOINT_REPO && p.revision == CHECKPOINT_REVISION
}

/// Checks that `snapshot` (an HF cache snapshot, [`Checkpoint::open`]: its index and its weight files' LFS ids, no
/// payload) is the checkpoint `want` (a model dir's `provenance.json`) records: the same repo, revision and weight
/// files with the same LFS sha256 each. The conversion version is not compared. The error names the first
/// difference.
pub fn check_snapshot(snapshot: &Path, want: &Provenance) -> Result<()> {
    let got = Checkpoint::open(snapshot)
        .and_then(|ck| ck.snapshot_provenance())
        .with_context(|| format!("reading the HF snapshot {}", snapshot.display()))?;
    ensure!(
        (got.repo.as_str(), got.revision.as_str()) == (want.repo.as_str(), want.revision.as_str()),
        "the HF snapshot {} is {}@{}, the model dir's provenance is {}@{}",
        snapshot.display(),
        got.repo,
        got.revision,
        want.repo,
        want.revision
    );
    for (file, sha) in &want.files {
        match got.files.get(file) {
            None => anyhow::bail!(
                "the HF snapshot {} has no {file}, which the model dir's provenance records",
                snapshot.display()
            ),
            Some(s) if s != sha => anyhow::bail!(
                "{file} of the HF snapshot {} is blob {s}, the model dir's provenance records {sha}",
                snapshot.display()
            ),
            Some(_) => {}
        }
    }
    if let Some(file) = got.files.keys().find(|f| !want.files.contains_key(*f)) {
        anyhow::bail!(
            "the HF snapshot {} has {file}, which the model dir's provenance does not record",
            snapshot.display()
        );
    }
    Ok(())
}

/// Validated vision, aligner and image rows, sorted by checkpoint name. No MLX allocation.
pub fn inspect(snapshot: &Path) -> Result<Vec<LayoutRow>> {
    Ok(sources(snapshot)?.into_iter().map(|s| s.row).collect())
}

/// Full (not tensor-parallel) BF16 arrays, keyed by the original HF names.
pub struct VisionWeights(HashMap<String, Array>);

impl VisionWeights {
    /// For rank 0 only. All headers must pass before any array is allocated.
    pub fn load(snapshot: &Path) -> Result<Self> {
        Self::read(sources(snapshot)?)
    }

    fn read(sources: Vec<Source>) -> Result<Self> {
        let mut arrays = HashMap::new();
        for source in sources {
            let array = source
                .array()
                .with_context(|| format!("load {}", source.row.name))?;
            arrays.insert(source.row.name, array);
        }
        Ok(Self(arrays))
    }

    pub fn get(&self, name: &str) -> Result<&Array> {
        self.0
            .get(name)
            .with_context(|| format!("no vision tensor named {name}"))
    }
}

struct Source {
    // Keep the checked file open rather than resolving the snapshot symlink again.
    file: Arc<File>,
    start: u64,
    row: LayoutRow,
}

impl Source {
    fn array(&self) -> Result<Array> {
        let mut bytes = vec![0; self.row.nbytes as usize];
        self.file.read_exact_at(&mut bytes, self.start)?;
        // The checked layout has only vectors and matrices. View scales the last axis by
        // the item-size ratio and preserves every bit, including non-finite BF16 values.
        let mut shape: Vec<_> = self.row.shape.iter().map(|&d| d as i32).collect();
        *shape.last_mut().context("missing last axis")? *= 2;
        ops::view(&Array::from_slice(&bytes, &shape), Dtype::BF16)
    }
}

// 1214 safetensors headers (2026-12-21): 259 vision + 4 aligner + 3 image tensors, all BF16.
fn expected() -> BTreeMap<String, Vec<u64>> {
    let mut shapes = BTreeMap::from([
        ("vision.patch_embed.proj.weight".into(), vec![1024, 588]),
        ("vision.patch_embed.proj.bias".into(), vec![1024]),
        ("vision.norm.weight".into(), vec![1024]),
        ("aligner.w1.weight".into(), vec![5120, 9216]),
        ("aligner.w1.bias".into(), vec![5120]),
        ("aligner.w2.weight".into(), vec![5120, 5120]),
        ("aligner.w2.bias".into(), vec![5120]),
        ("image_start".into(), vec![5120]),
        ("image_newline".into(), vec![5120]),
        ("image_end".into(), vec![5120]),
    ]);
    for i in 0..32 {
        for (suffix, shape) in [
            ("attn.wo.bias", vec![1024]),
            ("attn.wo.weight", vec![1024, 1024]),
            ("attn.wqkv.bias", vec![3072]),
            ("attn.wqkv.weight", vec![3072, 1024]),
            ("mlp.w1.weight", vec![5632, 1024]),
            ("mlp.w2.weight", vec![1024, 2816]),
            ("norm1.weight", vec![1024]),
            ("norm2.weight", vec![1024]),
        ] {
            shapes.insert(format!("vision.blocks.{i}.{suffix}"), shape);
        }
    }
    shapes
}

fn sources(snapshot: &Path) -> Result<Vec<Source>> {
    let mut seen = HashSet::new();
    let mut selected = Vec::new();
    for entry in fs::read_dir(snapshot).with_context(|| format!("read {}", snapshot.display()))? {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            shard(&path, &mut seen, &mut selected)
                .with_context(|| format!("check {}", path.display()))?;
        }
    }
    let mut want = expected();
    for source in &selected {
        let row = &source.row;
        let name = &row.name;
        let shape = want
            .remove(name)
            .with_context(|| format!("unexpected vision tensor {name}"))?;
        ensure!(
            row.dtype == "BF16" && row.shape == shape,
            "{name}: expected BF16 {shape:?}, found {} {:?}",
            row.dtype,
            row.shape
        );
    }
    if let Some(name) = want.keys().next() {
        anyhow::bail!(
            "{}: missing {} vision tensors including {name}",
            snapshot.display(),
            want.len()
        );
    }
    ensure!(
        selected.iter().map(|s| s.row.nbytes).sum::<u64>() == 970_536_960,
        "wrong vision byte count"
    );
    selected.sort_unstable_by(|a, b| a.row.name.cmp(&b.row.name));
    Ok(selected)
}

// The converter's Checkpoint::header requires its cache index and symlink layout. Here we
// scan the files directly (including unindexed duplicates), checking every range, even for
// decoder tensors: an unselected tensor must not alias a selected one's payload.
fn shard(path: &Path, seen: &mut HashSet<String>, selected: &mut Vec<Source>) -> Result<()> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix)
        .context("short header length")?;
    let n = u64::from_le_bytes(prefix);
    ensure!(n <= 100 << 20, "oversized header: {n} bytes");
    let base = 8 + n;
    ensure!(base <= len, "header runs past file end");
    let mut header = vec![0; n as usize];
    file.read_exact(&mut header)?;
    let entries: serde_json::Map<String, Value> =
        serde_json::from_slice(&header).context("invalid header JSON")?;
    let file = Arc::new(file);
    let mut ranges = Vec::new();
    for (name, t) in entries {
        if name == "__metadata__" {
            continue;
        }
        ensure!(seen.insert(name.clone()), "duplicate tensor {name}");
        let bad = || format!("{name}: malformed tensor entry");
        let dtype = t["dtype"].as_str().with_context(bad)?;
        let size = match dtype {
            "F8_E4M3" | "F8_E8M0" => 1,
            _ => hf::dtype_size(dtype).with_context(|| format!("{name}: unknown dtype {dtype}"))?,
        };
        let shape = t["shape"]
            .as_array()
            .with_context(bad)?
            .iter()
            .map(|d| d.as_u64().with_context(bad))
            .collect::<Result<Vec<_>>>()?;
        let offsets = t["data_offsets"].as_array().with_context(bad)?;
        ensure!(offsets.len() == 2, "{name}: invalid data_offsets");
        let start = offsets[0].as_u64().with_context(bad)?;
        let end = offsets[1].as_u64().with_context(bad)?;
        ensure!(
            start <= end && end <= len - base,
            "{name}: offsets [{start}, {end}] out of bounds"
        );
        let nbytes = end - start;
        ensure!(
            shape.iter().try_fold(size, |n, &d| n.checked_mul(d)) == Some(nbytes),
            "{name}: size mismatch: {dtype} {shape:?} vs {nbytes} bytes"
        );
        ranges.push((start, end));
        if name.starts_with("vision.") || name.starts_with("aligner.") || name.starts_with("image_")
        {
            selected.push(Source {
                file: file.clone(),
                start: base + start,
                row: LayoutRow {
                    name,
                    dtype: dtype.into(),
                    shape,
                    nbytes,
                },
            });
        }
    }
    ranges.sort_unstable();
    let mut next = 0;
    for (start, end) in ranges {
        ensure!(start >= next, "overlapping tensors at offset {start}");
        ensure!(start == next, "gap before offset {start}");
        next = end;
    }
    ensure!(next == len - base, "unclaimed bytes at end of shard");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;
    use tempfile::tempdir;

    /// A two-file fixture snapshot of `repo` and the provenance a metadata dir of it records.
    fn snapshot(root: &Path, repo: &str) -> (std::path::PathBuf, Provenance) {
        use leo_shm::hf::fixture::{FxTensor, write_snapshot};
        let t = |name: &str, byte: u8| FxTensor::new(name, "BF16", &[2], vec![byte; 4]);
        let snap = write_snapshot(
            root,
            repo,
            &json!({"model_type": "fixture"}),
            &[
                ("model-00001.safetensors", vec![t("a.weight", 1)]),
                ("model-00002.safetensors", vec![t("b.weight", 2)]),
            ],
        )
        .unwrap();
        let want = Checkpoint::open(&snap)
            .unwrap()
            .snapshot_provenance()
            .unwrap();
        (snap, want)
    }

    fn refused(snapshot: &Path, want: &Provenance, reason: &str) {
        let err = format!("{:#}", check_snapshot(snapshot, want).unwrap_err());
        assert!(err.contains(reason), "expected {reason}: {err}");
    }

    #[test]
    fn vision_pin_is_the_1214_checkpoint() {
        let (_, mut p) = snapshot(tempdir().unwrap().path(), CHECKPOINT_REPO);
        assert!(!is_pinned(&p), "the fixture's revision is not the pin");
        p.revision = CHECKPOINT_REVISION.into();
        assert!(is_pinned(&p));
        p.repo = "deepseek-ai/DeepSeek-V4.1-Flash-1017".into();
        assert!(!is_pinned(&p));
    }

    #[test]
    fn vision_snapshot_pairs_with_its_provenance() {
        let dir = tempdir().unwrap();
        let (snap, mut want) = snapshot(dir.path(), CHECKPOINT_REPO);
        check_snapshot(&snap, &want).unwrap();
        // The conversion version is the model dir's, not the snapshot's.
        want.conversion += 1;
        check_snapshot(&snap, &want).unwrap();
    }

    #[test]
    fn vision_snapshot_of_another_repo_or_revision_is_refused() {
        let dir = tempdir().unwrap();
        let (snap, want) = snapshot(dir.path(), CHECKPOINT_REPO);
        let other = Provenance {
            repo: "deepseek-ai/DeepSeek-V4.1-Flash-1017".into(),
            ..want.clone()
        };
        refused(
            &snap,
            &other,
            "the model dir's provenance is deepseek-ai/DeepSeek-V4.1-Flash-1017@",
        );
        let other = Provenance {
            revision: CHECKPOINT_REVISION.into(),
            ..want
        };
        refused(&snap, &other, &format!("@{CHECKPOINT_REVISION}"));
    }

    #[test]
    fn vision_snapshot_with_a_changed_file_is_refused() {
        let dir = tempdir().unwrap();
        let (snap, want) = snapshot(dir.path(), CHECKPOINT_REPO);
        let mut changed = want.clone();
        changed
            .files
            .insert("model-00002.safetensors".into(), "0".repeat(64));
        refused(
            &snap,
            &changed,
            "model-00002.safetensors of the HF snapshot",
        );
        let mut more = want.clone();
        more.files
            .insert("model-00003.safetensors".into(), "0".repeat(64));
        refused(&snap, &more, "has no model-00003.safetensors");
        let mut fewer = want;
        fewer.files.remove("model-00001.safetensors");
        refused(&snap, &fewer, "has model-00001.safetensors, which");
    }

    #[test]
    fn vision_snapshot_missing_or_not_hf_is_refused() {
        let dir = tempdir().unwrap();
        let (_, want) = snapshot(dir.path(), CHECKPOINT_REPO);
        refused(
            &dir.path().join("no-such-snapshot"),
            &want,
            "reading the HF snapshot",
        );
        let plain = dir.path().join("plain");
        fs::create_dir(&plain).unwrap();
        refused(&plain, &want, "not an HF cache snapshot");
    }
    fn write_shard(path: &Path, header: Value, len: u64) {
        let bytes = serde_json::to_vec(&header).unwrap();
        let n = bytes.len() as u64;
        let mut file = File::create(path).unwrap();
        file.write_all(&n.to_le_bytes()).unwrap();
        file.write_all(&bytes).unwrap();
        // Sparse payload for the full-size header tests.
        file.set_len(8 + n + len).unwrap();
    }

    fn rejected(dir: &Path, reason: &str) {
        let err = inspect(dir).unwrap_err();
        assert!(
            format!("{err:#}").contains(reason),
            "expected {reason}: {err:#}"
        );
    }

    fn fixture(dir: &Path, shapes: BTreeMap<String, Vec<u64>>) {
        let mut header = json!({
            "__metadata__": {"format": "pt"},
            "decoder.weight": {"dtype":"I8", "shape":[4], "data_offsets":[0,4]}
        });
        let mut offset = 4;
        for (name, shape) in shapes {
            let end = offset + 2 * shape.iter().product::<u64>();
            header[name] = json!({"dtype":"BF16", "shape":shape, "data_offsets":[offset,end]});
            offset = end;
        }
        write_shard(&dir.join("model.safetensors"), header, offset);
    }

    #[test]
    fn full_layout_across_shards() {
        let dir = tempdir().unwrap();
        let mut shapes = expected();
        shapes.remove("image_end");
        fixture(dir.path(), shapes);
        rejected(dir.path(), "missing 1 vision tensors including image_end");
        let image = json!({"image_end":{"dtype":"BF16", "shape":[5120], "data_offsets":[0,10240]}});
        write_shard(&dir.path().join("second.safetensors"), image.clone(), 10240);
        let rows = inspect(dir.path()).unwrap();
        assert_eq!(rows.len(), 266);
        for (prefix, count) in [("vision.", 259), ("aligner.", 4), ("image_", 3)] {
            assert_eq!(
                rows.iter().filter(|r| r.name.starts_with(prefix)).count(),
                count
            );
        }
        assert_eq!(rows.iter().map(|r| r.nbytes).sum::<u64>(), 970_536_960);
        assert!(rows.iter().all(|row| row.dtype == "BF16"));
        write_shard(&dir.path().join("third.safetensors"), image, 10240);
        rejected(dir.path(), "duplicate tensor image_end");
    }

    #[test]
    fn rejects_unexpected_names_and_same_size_substitutions() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        for (name, dtype, shape, reason) in [
            (
                "image_extra",
                "BF16",
                vec![5120],
                "unexpected vision tensor image_extra",
            ),
            ("image_start", "F16", vec![5120], "expected BF16 [5120]"),
            ("image_start", "BF16", vec![1, 5120], "expected BF16 [5120]"),
        ] {
            write_shard(
                &path,
                json!({name:{"dtype":dtype, "shape":shape, "data_offsets":[0,10240]}}),
                10240,
            );
            rejected(dir.path(), reason);
        }
    }

    #[test]
    fn rejects_bad_headers_before_reading_payloads() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        fs::write(&path, [0; 7]).unwrap();
        rejected(dir.path(), "short header length");
        fs::write(&path, u64::MAX.to_le_bytes()).unwrap();
        rejected(dir.path(), "oversized header");
        fs::write(&path, 16u64.to_le_bytes()).unwrap();
        rejected(dir.path(), "header runs past file end");
        fs::write(&path, [1, 0, 0, 0, 0, 0, 0, 0, b'{']).unwrap();
        rejected(dir.path(), "invalid header JSON");
    }

    #[test]
    fn rejects_bad_ranges_and_dtypes() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        for (dtype, shape, offsets, reason) in [
            ("BF16", 1, [1, 3], "out of bounds"),
            ("BF16", 1, [2, 0], "out of bounds"),
            ("BF16", 2, [0, 2], "size mismatch"),
            ("BF16", u64::MAX, [0, 2], "size mismatch"),
            ("F8_UNKNOWN", 2, [0, 2], "unknown dtype"),
            ("U8", 1, [1, 2], "gap before"),
            ("U8", 1, [0, 1], "unclaimed bytes"),
        ] {
            write_shard(
                &path,
                json!({"image_end":{"dtype":dtype,"shape":[shape],"data_offsets":offsets}}),
                2,
            );
            rejected(dir.path(), reason);
        }
        write_shard(
            &path,
            json!({
                "vision.norm.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},
                "decoder.scale":{"dtype":"F8_E8M0","shape":[1],"data_offsets":[1,2]}
            }),
            2,
        );
        rejected(dir.path(), "overlapping tensors");
    }

    #[test]
    fn reads_only_selected_bytes_as_bf16() {
        let _gpu = leo_mlx::test::gpu_lock();
        let dir = tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        write_shard(
            &path,
            json!({
                "decoder.weight":{"dtype":"F8_E4M3","shape":[2],"data_offsets":[0,2]},
                "aligner.w1.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[2,10]}
            }),
            10,
        );
        let file = File::options().write(true).open(&path).unwrap();
        let bytes = [0x80, 0x3f, 0, 0x80, 0xff, 0x7f, 0x11, 0x22];
        file.write_all_at(&bytes, file.metadata().unwrap().len() - 8)
            .unwrap();
        let mut selected = Vec::new();
        shard(&path, &mut HashSet::new(), &mut selected).unwrap();
        let weights = VisionWeights::read(selected).unwrap();
        let array = weights.get("aligner.w1.weight").unwrap();
        assert_eq!(array.shape(), [2, 2]);
        assert_eq!(array.dtype(), Dtype::BF16);
        assert_eq!(
            ops::view(array, Dtype::U8).unwrap().to_vec::<u8>().unwrap(),
            bytes
        );
        assert!(
            weights
                .get("decoder.weight")
                .unwrap_err()
                .to_string()
                .contains("decoder.weight")
        );
    }
}
