//! Leo's own conversion of the official Hugging Face checkpoint (DeepSeek-V4.1-Flash) into a rank's segment: a port
//! of oMLX's `patches/deepseek_v41/{convert,loading}.py` + `tensor_export.py` (the target) and of the reference
//! runtime's draft export (the DSpark draft, the snapshot's `mtp.*` tensors), byte for byte.
//!
//! - [`Checkpoint::open`] reads a snapshot of the HF cache (`.../models--ORG--NAME/snapshots/<commit>`): its index,
//!   `config.json`, and each file's safetensors header on first use (headers only).
//! - [`plan`] maps every row of a [`layout`] to a [`Recipe`]: its HF source tensors and how their bytes become the
//!   row's (renames, rank slicing, FP8 scale row repeat, expert stacking, the one dequant). Every source tensor must be
//!   used and every row produced, with the row's dtype, shape and size.
//! - [`Recipe::write`] streams one tensor's bytes into a [`Sink`] (the segment, a hash, a socket).
//! - [`manifest_text`] writes the segment's v1 manifest, its header carrying the [`Provenance`].
//!
//! The conversion rules (convert.py `iter_source_weights`, loading.py `tensor_slice`):
//! - Names: HF `X` becomes `language_model.X`; a quantized weight's `.scale` becomes `.scales`. Dropped: `vision.*`,
//!   `aligner.*`, `image_*` (the target keeps none) and the Engram embedding tables (`*.engram.embed.{weight,scale}`,
//!   read from SSD by row, not held).
//! - FP8 E4M3 weights (with an E8M0 `.scale` per 32x32 block): the bytes as U32 `[rows, cols/4]`; the scale's rows
//!   repeated 32 times and cut to `rows` (`np.repeat(scale, 32, 0)[:rows]`) as U8 `[rows, cols/32]`.
//! - FP4 (E2M1, HF dtype I8/U8, two per byte) weights: the bytes as U32 `[rows, bytes/4]`; the E8M0 scale (one per 32
//!   values) unchanged as U8. A scale byte 255 (NaN) is refused.
//! - `layers.N.ffn.experts.{0..E-1}.wK` stack on a new axis 0 as `layers.N.ffn.experts.wK`; E is `n_routed_experts`
//!   (target) or `dspark_n_routed_experts` (`mtp.*`).
//! - Dense: `wo_a`, `embed`, `head`, `markov_head.{embed,head}` and any module with a `.bias`. A quantized source
//!   there is dequantized to BF16 ([`dequant_e4m3`]); the checkpoint's only case is FP8 `attn.wo_a`. BF16, F16 and F32
//!   travel unchanged (oMLX's `u16 << 16 -> f32 -> bf16` round trip is the identity on BF16 bits).
//! - Rank slicing (the target only; the draft stays whole): `attn.attn_sink` on axis 0; modules ending in
//!   `attn.wq_b`, `attn.wo_a`, `experts.w1`, `experts.w3` on axis -2 (rows); `attn.wo_b`, `experts.w2` on axis -1
//!   (columns of the stored dtype, so of the U32 view); `shared_experts.*` match too, `attn.indexer.wq_b` does not.
//!   Rank `r` of `size` takes the `r`-th of `size` equal parts. Everything else is replicated.

mod cli;
pub mod fixture;
mod meta;
mod recipe;

pub use cli::*;
pub use meta::*;
pub use recipe::*;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::format::{MANIFEST_PREFIX, Manifest, PAGE, layout_line, rup};

/// Leo's conversion version: recorded in every converted segment's manifest and checked by its clients. Bump it
/// whenever a change here could change any converted byte, name, dtype, shape or the layout order.
pub const CONVERSION_VERSION: u32 = 1;

/// The committed layout of DeepSeek-V4.1-Flash at TP=2 with the DSpark draft (1566 rows); see the file's header.
pub const LAYOUT_DSV41_TP2: &str = include_str!("layout-dsv41-tp2-dspark.tsv");

/// One tensor of a segment layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayoutRow {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub nbytes: u64,
}

impl LayoutRow {
    /// The shape as a manifest writes it ("5120,288"; "" for a scalar).
    pub fn shape_str(&self) -> String {
        shape_str(&self.shape)
    }
}

fn shape_str(s: &[u64]) -> String {
    s.iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

/// Bytes per element of a safetensors dtype Leo's segments hold.
pub fn dtype_size(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "U8" | "I8" | "BOOL" => 1,
        "BF16" | "F16" | "U16" | "I16" => 2,
        "F32" | "U32" | "I32" => 4,
        "F64" | "U64" | "I64" => 8,
        _ => return None,
    })
}

/// The committed V4.1 TP=2 layout ([`LAYOUT_DSV41_TP2`]).
pub fn layout() -> &'static [LayoutRow] {
    static L: OnceLock<Vec<LayoutRow>> = OnceLock::new();
    L.get_or_init(|| layout_from(LAYOUT_DSV41_TP2).expect("the committed layout parses"))
}

/// Parses a layout file: `#` comment lines, then one `name \t dtype \t shape \t nbytes` line per tensor in segment
/// order (shape comma separated, empty for a scalar). nbytes must equal the shape's size.
pub fn layout_from(text: &str) -> Result<Vec<LayoutRow>> {
    let mut rows = Vec::new();
    let mut names = BTreeSet::new();
    for (i, line) in text.lines().enumerate() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        ensure!(
            f.len() == 4,
            "layout line {}: {} fields, not 4",
            i + 1,
            f.len()
        );
        let shape = parse_shape(f[2]).with_context(|| format!("layout line {}", i + 1))?;
        let nbytes: u64 = f[3]
            .parse()
            .with_context(|| format!("layout line {}: nbytes {:?}", i + 1, f[3]))?;
        let row = LayoutRow {
            name: f[0].to_string(),
            dtype: f[1].to_string(),
            shape,
            nbytes,
        };
        check_row(&row).with_context(|| format!("layout line {}", i + 1))?;
        ensure!(names.insert(row.name.clone()), "layout: {} twice", row.name);
        rows.push(row);
    }
    ensure!(!rows.is_empty(), "layout: no tensors");
    Ok(rows)
}

/// A manifest's layout (its rows' name, dtype, shape, nbytes); the offsets follow from the sizes, as
/// [`layout_sha`] and [`manifest_text`] lay them out, which this checks.
pub fn layout_from_manifest(m: &Manifest) -> Result<Vec<LayoutRow>> {
    let mut rows = Vec::with_capacity(m.tensors.len());
    let mut off = 0;
    for t in &m.tensors {
        ensure!(
            t.offset == off,
            "manifest: {} not at the packed offset {off}",
            t.name
        );
        let row = LayoutRow {
            name: t.name.clone(),
            dtype: t.dtype.clone(),
            shape: parse_shape(&t.shape).with_context(|| t.name.clone())?,
            nbytes: t.nbytes,
        };
        check_row(&row)?;
        off += rup(t.nbytes, PAGE);
        rows.push(row);
    }
    Ok(rows)
}

fn parse_shape(s: &str) -> Result<Vec<u64>> {
    if s.is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|d| d.parse::<u64>().with_context(|| format!("bad shape {s:?}")))
        .collect()
}

fn check_row(r: &LayoutRow) -> Result<()> {
    let es =
        dtype_size(&r.dtype).ok_or_else(|| anyhow!("{}: unknown dtype {}", r.name, r.dtype))?;
    let n = r.shape.iter().try_fold(es, |a, &d| a.checked_mul(d));
    ensure!(
        n == Some(r.nbytes),
        "{}: {} {:?} is not {} bytes",
        r.name,
        r.dtype,
        r.shape,
        r.nbytes
    );
    Ok(())
}

/// The packed data region size of a layout (each tensor padded to 16 KiB).
pub fn data_bytes(layout: &[LayoutRow]) -> u64 {
    layout.iter().map(|r| rup(r.nbytes, PAGE)).sum()
}

/// The layout hash a segment of this layout has (`layout_line`s with packed 16 KiB offsets).
pub fn layout_sha(layout: &[LayoutRow]) -> [u8; 32] {
    let mut h = Sha256::new();
    let mut off = 0;
    for r in layout {
        h.update(layout_line(
            &r.name,
            &r.dtype,
            &r.shape_str(),
            off,
            r.nbytes,
        ));
        off += rup(r.nbytes, PAGE);
    }
    h.finalize().into()
}

// ================================================================================================================
// The checkpoint
// ================================================================================================================

/// One tensor of a source safetensors file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SrcTensor {
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Absolute offset of its first byte in the file.
    pub start: u64,
    pub nbytes: u64,
}

struct SrcFile {
    path: PathBuf,
    lfs_sha: String,
    header: OnceLock<std::result::Result<BTreeMap<String, SrcTensor>, String>>,
    fd: OnceLock<std::result::Result<File, String>>,
}

/// An HF snapshot: `.../models--ORG--NAME/snapshots/<40-hex commit>`, as the HF cache lays it out (each LFS file a
/// symlink whose target's name is the file's LFS sha256). Shared by threads: headers and file handles open once.
pub struct Checkpoint {
    pub dir: PathBuf,
    /// "ORG/NAME".
    pub repo: String,
    /// The snapshot's commit.
    pub revision: String,
    pub config: Value,
    /// The index's weight_map: HF tensor name -> file name.
    pub weight_map: BTreeMap<String, String>,
    files: BTreeMap<String, SrcFile>,
}

impl Checkpoint {
    /// Opens a snapshot: the index, the config and every weight file's LFS id (no tensor data, no headers yet).
    pub fn open(snapshot: &Path) -> Result<Checkpoint> {
        let dir = std::path::absolute(snapshot)
            .with_context(|| format!("absolute path of {}", snapshot.display()))?;
        let revision = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string();
        let snaps = dir.parent();
        let repo_dir = snaps.and_then(|p| p.parent());
        ensure!(
            is_hex(&revision, 40)
                && snaps
                    .and_then(|p| p.file_name())
                    .is_some_and(|n| n == "snapshots"),
            "{}: not an HF cache snapshot (.../models--ORG--NAME/snapshots/<commit>)",
            dir.display()
        );
        let repo = repo_dir
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_prefix("models--"))
            .and_then(|n| n.split_once("--"))
            .map(|(org, name)| format!("{org}/{name}"))
            .ok_or_else(|| anyhow!("{}: no models--ORG--NAME above it", dir.display()))?;
        let config: Value = read_json(&dir.join("config.json"))?;
        let idx: Value = read_json(&dir.join("model.safetensors.index.json"))?;
        let wm = idx["weight_map"]
            .as_object()
            .ok_or_else(|| anyhow!("{}: index has no weight_map", dir.display()))?;
        let mut weight_map = BTreeMap::new();
        for (k, v) in wm {
            let f = v
                .as_str()
                .ok_or_else(|| anyhow!("index: weight_map[{k}] is not a string"))?;
            weight_map.insert(k.clone(), f.to_string());
        }
        // the trees json (written by huggingface_hub) cross-checks the symlinks' LFS ids when present
        let trees: Option<Value> = repo_dir
            .map(|r| r.join("trees").join(format!("{revision}.json")))
            .filter(|p| p.is_file())
            .map(|p| read_json(&p))
            .transpose()?;
        let mut files = BTreeMap::new();
        for f in weight_map.values() {
            if files.contains_key(f) {
                continue;
            }
            let path = dir.join(f);
            let target = std::fs::read_link(&path)
                .with_context(|| format!("{}: not an HF cache symlink", path.display()))?;
            let lfs_sha = target
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_string();
            ensure!(
                is_hex(&lfs_sha, 64),
                "{}: the symlink target {} is not an LFS blob",
                path.display(),
                target.display()
            );
            if let Some(t) = &trees
                && let Some(want) = t["files"][f.as_str()]["lfs_sha256"].as_str()
            {
                ensure!(
                    want == lfs_sha,
                    "{f}: blob {lfs_sha} but the trees json says {want}"
                );
            }
            files.insert(
                f.clone(),
                SrcFile {
                    path,
                    lfs_sha,
                    header: OnceLock::new(),
                    fd: OnceLock::new(),
                },
            );
        }
        Ok(Checkpoint {
            dir,
            repo,
            revision,
            config,
            weight_map,
            files,
        })
    }

    /// The text config (`text_config`, else the top level).
    pub fn text_config(&self) -> &Value {
        match self.config.get("text_config") {
            Some(v) if v.is_object() => v,
            _ => &self.config,
        }
    }

    /// The source tensor `key` (its file's header is read on first use).
    pub fn tensor(&self, key: &str) -> Result<&SrcTensor> {
        let f = self
            .weight_map
            .get(key)
            .ok_or_else(|| anyhow!("{key}: not in the index"))?;
        self.header(f)?
            .get(key)
            .ok_or_else(|| anyhow!("{key}: not in {f}'s header"))
    }

    /// A file's tensors.
    pub fn header(&self, file: &str) -> Result<&BTreeMap<String, SrcTensor>> {
        let sf = self.file(file)?;
        sf.header
            .get_or_init(|| read_header(&sf.path).map_err(|e| format!("{e:#}")))
            .as_ref()
            .map_err(|e| anyhow!("{e}"))
    }

    /// The LFS sha256 of a weight file (from its blob's name).
    pub fn lfs_sha(&self, file: &str) -> Result<&str> {
        Ok(&self.file(file)?.lfs_sha)
    }

    /// The weight files' names.
    pub fn files(&self) -> impl Iterator<Item = &str> {
        self.files.keys().map(|s| s.as_str())
    }

    /// The path of a weight file.
    pub fn path(&self, file: &str) -> Result<&Path> {
        Ok(&self.file(file)?.path)
    }

    fn file(&self, file: &str) -> Result<&SrcFile> {
        self.files
            .get(file)
            .ok_or_else(|| anyhow!("{file}: not a weight file of {}", self.dir.display()))
    }

    /// The file opened for uncached reads (F_NOCACHE, no read-ahead), once.
    pub(crate) fn fd(&self, file: &str) -> Result<&File> {
        let sf = self.file(file)?;
        sf.fd
            .get_or_init(|| {
                open_nocache(&sf.path).map_err(|e| format!("open {}: {e}", sf.path.display()))
            })
            .as_ref()
            .map_err(|e| anyhow!("{e}"))
    }

    /// The provenance of a segment converted from these files.
    pub fn provenance<'a>(&self, files: impl IntoIterator<Item = &'a str>) -> Result<Provenance> {
        let mut m = BTreeMap::new();
        for f in files {
            m.insert(f.to_string(), self.lfs_sha(f)?.to_string());
        }
        Ok(Provenance {
            repo: self.repo.clone(),
            revision: self.revision.clone(),
            conversion: CONVERSION_VERSION,
            files: m,
        })
    }

    /// The provenance of the whole snapshot (every weight file): what a metadata dir records.
    pub fn snapshot_provenance(&self) -> Result<Provenance> {
        self.provenance(self.files())
    }
}

fn is_hex(s: &str, n: usize) -> bool {
    s.len() == n
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn read_json(p: &Path) -> Result<Value> {
    serde_json::from_slice(&std::fs::read(p).with_context(|| format!("read {}", p.display()))?)
        .with_context(|| format!("parse {}", p.display()))
}

fn read_header(p: &Path) -> Result<BTreeMap<String, SrcTensor>> {
    let mut f = File::open(p).with_context(|| format!("open {}", p.display()))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)
        .with_context(|| format!("{}: header length", p.display()))?;
    let n = u64::from_le_bytes(len);
    ensure!(n <= 100 << 20, "{}: header of {n} bytes", p.display());
    let mut h = vec![0u8; n as usize];
    f.read_exact(&mut h)
        .with_context(|| format!("{}: header", p.display()))?;
    let v: serde_json::Map<String, Value> =
        serde_json::from_slice(&h).with_context(|| format!("{}: header JSON", p.display()))?;
    let base = 8 + n;
    let mut out = BTreeMap::new();
    for (name, t) in v {
        if name == "__metadata__" {
            continue;
        }
        let ctx = || format!("{}: tensor {name}", p.display());
        let dtype = t["dtype"].as_str().with_context(ctx)?.to_string();
        let shape = t["shape"]
            .as_array()
            .with_context(ctx)?
            .iter()
            .map(|d| d.as_u64().with_context(ctx))
            .collect::<Result<Vec<_>>>()?;
        let o = t["data_offsets"].as_array().with_context(ctx)?;
        ensure!(o.len() == 2, "{}: data_offsets", ctx());
        let (s, e) = (
            o[0].as_u64().with_context(ctx)?,
            o[1].as_u64().with_context(ctx)?,
        );
        ensure!(e >= s, "{}: data_offsets end before start", ctx());
        // F8 dtypes are one byte; dtype_size does not know them
        let es = if dtype.starts_with("F8_") {
            1
        } else {
            dtype_size(&dtype).unwrap_or(0)
        };
        if es > 0 {
            ensure!(
                shape.iter().product::<u64>() * es == e - s,
                "{}: {dtype} {shape:?} is not {} bytes",
                ctx(),
                e - s
            );
        }
        out.insert(
            name,
            SrcTensor {
                dtype,
                shape,
                start: base + s,
                nbytes: e - s,
            },
        );
    }
    Ok(out)
}

/// A source fd whose reads stay out of the unified buffer cache (aligned reads) and read nothing ahead.
fn open_nocache(p: &Path) -> std::io::Result<File> {
    let f = File::open(p)?;
    // SAFETY: fcntl on an owned fd.
    unsafe {
        libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1);
        libc::fcntl(f.as_raw_fd(), libc::F_RDAHEAD, 0);
    }
    Ok(f)
}

// ================================================================================================================
// Provenance
// ================================================================================================================

/// Where a converted segment's bytes come from: the HF repo and commit, the LFS sha256 of every source file used,
/// and Leo's [`CONVERSION_VERSION`]. A converted manifest's header line ends with it as
/// `hf_repo=ORG/NAME hf_revision=<commit> leo_conversion=<n> hf_files=<file>:<sha256>,...` (files sorted; after
/// every v1 field, since a v1 parser may find fields with strstr); a metadata dir records the snapshot's in
/// `provenance.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provenance {
    pub repo: String,
    pub revision: String,
    pub conversion: u32,
    /// File name -> LFS sha256.
    pub files: BTreeMap<String, String>,
}

/// The metadata dir's provenance file.
pub const PROVENANCE_FILE: &str = "provenance.json";

impl Provenance {
    /// The manifest header tokens (space separated, no leading space).
    pub fn header_tokens(&self) -> String {
        let files: Vec<String> = self.files.iter().map(|(f, s)| format!("{f}:{s}")).collect();
        format!(
            "hf_repo={} hf_revision={} leo_conversion={} hf_files={}",
            self.repo,
            self.revision,
            self.conversion,
            files.join(",")
        )
    }

    fn check(&self) -> Result<()> {
        let tok = |s: &str| !s.is_empty() && !s.contains(|c: char| c.is_whitespace() || c == ',');
        ensure!(tok(&self.repo), "provenance: bad repo {:?}", self.repo);
        ensure!(
            is_hex(&self.revision, 40),
            "provenance: bad revision {:?}",
            self.revision
        );
        ensure!(!self.files.is_empty(), "provenance: no files");
        for (f, s) in &self.files {
            ensure!(
                tok(f) && !f.contains(':'),
                "provenance: bad file name {f:?}"
            );
            ensure!(is_hex(s, 64), "provenance: bad sha256 {s:?} for {f}");
        }
        Ok(())
    }

    /// The provenance a manifest's header line records; None for a manifest without any (a file-mode segment).
    /// Err when some provenance tokens are present but not all, or malformed.
    pub fn from_manifest(raw: &[u8]) -> Result<Option<Provenance>> {
        let head = raw.split(|&b| b == b'\n').next().unwrap_or_default();
        let head = std::str::from_utf8(head).context("manifest header is not UTF-8")?;
        ensure!(head.starts_with(MANIFEST_PREFIX), "not a v1 manifest");
        let field = |k: &str| {
            head.split_whitespace()
                .find_map(|t| t.strip_prefix(k).and_then(|v| v.strip_prefix('=')))
        };
        let keys = ["hf_repo", "hf_revision", "leo_conversion", "hf_files"];
        let got: Vec<Option<&str>> = keys.iter().map(|k| field(k)).collect();
        if got.iter().all(|g| g.is_none()) {
            return Ok(None);
        }
        for (k, g) in keys.iter().zip(&got) {
            ensure!(g.is_some(), "manifest provenance: no {k}=");
        }
        let mut files = BTreeMap::new();
        for e in got[3].unwrap_or_default().split(',') {
            let (f, s) = e
                .split_once(':')
                .ok_or_else(|| anyhow!("manifest provenance: bad hf_files entry {e:?}"))?;
            ensure!(
                files.insert(f.to_string(), s.to_string()).is_none(),
                "manifest provenance: {f} twice"
            );
        }
        let p = Provenance {
            repo: got[0].unwrap_or_default().to_string(),
            revision: got[1].unwrap_or_default().to_string(),
            conversion: got[2]
                .unwrap_or_default()
                .parse()
                .context("manifest provenance: bad leo_conversion")?,
            files,
        };
        p.check().context("manifest provenance")?;
        Ok(Some(p))
    }

    /// As JSON: `{"hf_repo", "hf_revision", "leo_conversion", "files": {file: sha256}}`.
    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "hf_repo": self.repo,
            "hf_revision": self.revision,
            "leo_conversion": self.conversion,
            "files": self.files,
        })
    }

    /// From [`Provenance::to_json`]'s form.
    pub fn from_json(v: &Value) -> Result<Provenance> {
        let s = |k: &str| {
            v[k].as_str()
                .map(str::to_string)
                .ok_or_else(|| anyhow!("provenance: no {k}"))
        };
        let mut files = BTreeMap::new();
        for (f, sha) in v["files"]
            .as_object()
            .ok_or_else(|| anyhow!("provenance: no files"))?
        {
            let sha = sha
                .as_str()
                .ok_or_else(|| anyhow!("provenance: files[{f}] is not a string"))?;
            files.insert(f.clone(), sha.to_string());
        }
        let p = Provenance {
            repo: s("hf_repo")?,
            revision: s("hf_revision")?,
            conversion: v["leo_conversion"]
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| anyhow!("provenance: no leo_conversion"))?,
            files,
        };
        p.check()?;
        Ok(p)
    }

    /// `DIR/provenance.json`; None when the dir has none.
    pub fn read_meta(dir: &Path) -> Result<Option<Provenance>> {
        let p = dir.join(PROVENANCE_FILE);
        if !p.exists() {
            return Ok(None);
        }
        Provenance::from_json(&read_json(&p)?)
            .with_context(|| p.display().to_string())
            .map(Some)
    }

    /// Writes `DIR/provenance.json` (atomically).
    pub fn write_meta(&self, dir: &Path) -> Result<()> {
        self.check()?;
        let text = serde_json::to_string_pretty(&self.to_json())? + "\n";
        write_atomic(&dir.join(PROVENANCE_FILE), text.as_bytes())
    }
}

/// [`leo_paths::host::write_atomic`], naming `p` in an error.
pub(crate) fn write_atomic(p: &Path, bytes: &[u8]) -> Result<()> {
    leo_paths::host::write_atomic(p, bytes).with_context(|| format!("write {}", p.display()))
}

// ================================================================================================================
// The plan
// ================================================================================================================

/// How one HF tensor group converts (convert.py's rules), before rank slicing.
#[derive(Clone, Debug)]
pub(crate) struct Output {
    pub name: String,
    pub dtype: String,
    /// Shape before slicing.
    pub shape: Vec<u64>,
    /// The sources, one per stacked expert (one entry when not stacked).
    pub parts: Vec<OutPart>,
    /// Experts stacked on a new first axis (`shape[0]` is their count).
    pub stacked: bool,
    /// The slicing rule of its name (None for the draft).
    pub slice: Option<Axis>,
}

#[derive(Clone, Debug)]
pub(crate) enum OutPart {
    /// The source's bytes, viewed as `rows` rows; output row i is source row i / row_div (32 for FP8 scales).
    Bytes {
        src: SrcRef,
        row_div: u64,
        scale: bool,
    },
    /// FP8 E4M3 weight `w` [rows, cols] and its E8M0 block scale `s` [ceil(rows/32), cols/32] to BF16.
    Dequant { w: SrcRef, s: SrcRef },
}

/// A source tensor viewed as `rows` rows of `row_bytes` bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SrcRef {
    pub key: String,
    pub file: String,
    pub start: u64,
    pub rows: u64,
    pub row_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Axis {
    /// The first axis (`attn_sink`).
    First,
    /// Axis -2.
    Rows,
    /// Axis -1.
    Cols,
}

/// loading.py `tensor_slice`'s rule for an output tensor name.
pub(crate) fn slice_axis(name: &str) -> Option<Axis> {
    const ROWS: [&str; 4] = ["attn.wq_b", "attn.wo_a", "experts.w1", "experts.w3"];
    const COLS: [&str; 2] = ["attn.wo_b", "experts.w2"];
    let module = name.rsplit_once('.').map_or("", |(m, _)| m);
    if name.ends_with("attn.attn_sink") {
        Some(Axis::First)
    } else if ROWS.iter().any(|s| module.ends_with(s)) {
        Some(Axis::Rows)
    } else if COLS.iter().any(|s| module.ends_with(s)) {
        Some(Axis::Cols)
    } else {
        None
    }
}

/// What converting one HF group (the target or the draft) gives: the outputs by name, the quantized modules
/// (output module prefix -> bits) and the Engram tables (HF prefix -> (weight key, scale key)).
#[derive(Debug, Default)]
pub(crate) struct Converted {
    pub outputs: BTreeMap<String, Output>,
    pub quantized: BTreeMap<String, u32>,
    pub engram: BTreeMap<String, (String, Option<String>)>,
}

/// `layers.N.ffn.experts.E.wK.weight` / `mtp.N....`: (base `layers.N.ffn.experts`, E, `wK`).
fn expert_key(key: &str) -> Option<(&str, u64, &str)> {
    let rest = key.strip_suffix(".weight")?;
    let (head, proj) = rest.rsplit_once('.')?;
    if !matches!(proj, "w1" | "w2" | "w3") {
        return None;
    }
    let (base, e) = head.rsplit_once('.')?;
    let e: u64 = e
        .parse()
        .ok()
        .filter(|_| e.bytes().all(|b| b.is_ascii_digit()))?;
    let (lead, tail) = base.split_once('.')?;
    let (n, ffn) = tail.split_once('.')?;
    let ok = matches!(lead, "layers" | "mtp")
        && !n.is_empty()
        && n.bytes().all(|b| b.is_ascii_digit())
        && ffn == "ffn.experts";
    ok.then_some((base, e, proj))
}

const DROPPED: [&str; 3] = ["vision.", "aligner.", "image_"];

/// The tensors of a snapshot that convert together: the target's or the DSpark draft's (`mtp.*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Group {
    Target,
    Draft,
}

impl Group {
    /// Whether the HF tensor `key` belongs to the group.
    fn has(self, key: &str) -> bool {
        match self {
            Group::Target => {
                !key.starts_with("mtp.") && !DROPPED.iter().any(|p| key.starts_with(p))
            }
            Group::Draft => key.starts_with("mtp."),
        }
    }

    /// Whether a rank holds a slice of the group's tensors (the DSpark draft stays whole).
    fn sliced(self) -> bool {
        self != Group::Draft
    }
}

/// Converts the target (every key but `mtp.*` and the dropped prefixes) or the DSpark draft (`mtp.*`).
pub(crate) fn convert(ck: &Checkpoint, group: Group) -> Result<Converted> {
    let keys: Vec<&String> = ck.weight_map.keys().filter(|k| group.has(k)).collect();
    let in_group = |k: &str| ck.weight_map.contains_key(k) && group.has(k);
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut stacks: BTreeSet<(String, String)> = BTreeSet::new();
    let mut out = Converted::default();

    // Engram tables: read from SSD at run time, not converted
    for k in &keys {
        if k.contains(".engram.embed.") && k.ends_with(".weight") {
            let prefix = k.strip_suffix(".weight").unwrap_or(k);
            ensure!(
                !in_group(&format!("{prefix}.biases")),
                "{prefix}: affine Engram tables are not supported"
            );
            let sk = format!("{prefix}.scale");
            let sk = in_group(&sk).then_some(sk);
            used.insert(k.to_string());
            if let Some(s) = &sk {
                used.insert(s.clone());
            }
            out.engram.insert(prefix.to_string(), (k.to_string(), sk));
        }
    }

    let tc = ck.text_config();
    let n_experts = |base: &str| -> Result<u64> {
        let v = if base.starts_with("mtp.") {
            tc.get("dspark_n_routed_experts")
                .filter(|v| !v.is_null() && v.as_u64() != Some(0))
                .or_else(|| tc.get("n_routed_experts"))
        } else {
            tc.get("n_routed_experts")
        };
        v.and_then(Value::as_u64)
            .ok_or_else(|| anyhow!("config: no n_routed_experts"))
    };

    for key in &keys {
        let key = key.as_str();
        if used.contains(key) || key.ends_with(".scale") {
            continue; // scales are taken with their weights; orphans are caught below
        }
        let mapped = format!("language_model.{key}");
        if let Some((base, _, proj)) = expert_key(key) {
            if !stacks.insert((base.to_string(), proj.to_string())) {
                continue; // an expert past the count: left over
            }
            let count = n_experts(base)?;
            let prefix = format!("language_model.{base}.{proj}");
            let mut ws = Vec::new();
            let mut ss = Vec::new();
            let mut first: Option<Matrix> = None;
            for e in 0..count {
                let k = format!("{base}.{e}.{proj}.weight");
                ensure!(
                    in_group(&k),
                    "{k}: missing (experts 0..{count} of {base}.*.{proj})"
                );
                let m = matrix(ck, &k, false, &in_group)?;
                used.insert(k);
                used.extend(m.used.iter().cloned());
                if let Some(f) = &first {
                    ensure!(
                        f.same_format(&m),
                        "{base}.{e}.{proj}: mixed expert formats within one projection"
                    );
                }
                ws.push(m.weight.clone());
                if let Some(s) = &m.scales {
                    ss.push(s.clone());
                }
                if first.is_none() {
                    first = Some(m);
                }
            }
            let f = first.ok_or_else(|| anyhow!("{base}: no experts"))?;
            if let Some(bits) = f.bits {
                out.quantized.insert(prefix.clone(), bits);
            }
            let mut add =
                |name: String, (dtype, shape): (String, Vec<u64>), parts: Vec<OutPart>| {
                    let mut s = vec![count];
                    s.extend(shape);
                    let slice = group.sliced().then(|| slice_axis(&name)).flatten();
                    out.outputs.insert(
                        name.clone(),
                        Output {
                            name,
                            dtype,
                            shape: s,
                            parts,
                            slice,
                            stacked: true,
                        },
                    );
                };
            add(format!("{prefix}.weight"), f.weight_ty.clone(), ws);
            if let Some(st) = f.scales_ty.clone() {
                add(format!("{prefix}.scales"), st, ss);
            }
        } else if let Some(prefix) = key.strip_suffix(".weight") {
            let force_dense = key.ends_with("wo_a.weight")
                || key.ends_with(".markov_head.embed.weight")
                || key.ends_with(".markov_head.head.weight")
                || key == "head.weight"
                || key == "embed.weight"
                || in_group(&format!("{prefix}.bias"));
            let m = matrix(ck, key, force_dense, &in_group)?;
            used.insert(key.to_string());
            used.extend(m.used.iter().cloned());
            let oprefix = format!("language_model.{prefix}");
            if let Some(bits) = m.bits {
                out.quantized.insert(oprefix.clone(), bits);
            }
            let name = format!("{oprefix}.weight");
            let slice = group.sliced().then(|| slice_axis(&name)).flatten();
            out.outputs.insert(
                name.clone(),
                Output {
                    name,
                    dtype: m.weight_ty.0.clone(),
                    shape: m.weight_ty.1.clone(),
                    parts: vec![m.weight.clone()],
                    slice,
                    stacked: false,
                },
            );
            if let (Some(st), Some(s)) = (m.scales_ty, m.scales) {
                let name = format!("{oprefix}.scales");
                let slice = group.sliced().then(|| slice_axis(&name)).flatten();
                out.outputs.insert(
                    name.clone(),
                    Output {
                        name,
                        dtype: st.0,
                        shape: st.1,
                        parts: vec![s],
                        slice,
                        stacked: false,
                    },
                );
            }
        } else {
            // storage.py decode_array: BF16 round-trips unchanged; F16/F32 stay as they are
            let t = ck.tensor(key)?;
            ensure!(
                matches!(t.dtype.as_str(), "BF16" | "F16" | "F32"),
                "{key}: unsupported dtype {} for a plain tensor",
                t.dtype
            );
            used.insert(key.to_string());
            let slice = group.sliced().then(|| slice_axis(&mapped)).flatten();
            out.outputs.insert(
                mapped.clone(),
                Output {
                    name: mapped,
                    dtype: t.dtype.clone(),
                    shape: t.shape.clone(),
                    parts: vec![OutPart::Bytes {
                        src: src_ref(ck, key, t)?,
                        row_div: 1,
                        scale: false,
                    }],
                    slice,
                    stacked: false,
                },
            );
        }
    }
    let leftover: Vec<&&String> = keys.iter().filter(|k| !used.contains(k.as_str())).collect();
    ensure!(
        leftover.is_empty(),
        "unconverted {} tensors: {:?}",
        format!("{group:?}").to_lowercase(),
        leftover.iter().take(10).collect::<Vec<_>>()
    );
    Ok(out)
}

/// A source tensor viewed as rows of its last axis (one row for a scalar).
fn src_ref(ck: &Checkpoint, key: &str, t: &SrcTensor) -> Result<SrcRef> {
    let rows = if t.shape.len() >= 2 {
        t.shape[..t.shape.len() - 1].iter().product()
    } else if t.shape.len() == 1 {
        t.shape[0]
    } else {
        1
    };
    let row_bytes = t.nbytes.checked_div(rows).unwrap_or(0);
    Ok(SrcRef {
        key: key.to_string(),
        file: ck.weight_map[key].clone(),
        start: t.start,
        rows,
        row_bytes,
    })
}

/// One converted matrix (convert.py `matrix` + `repack_weight`).
struct Matrix {
    weight: OutPart,
    weight_ty: (String, Vec<u64>),
    scales: Option<OutPart>,
    scales_ty: Option<(String, Vec<u64>)>,
    /// Some(bits) when it stays quantized.
    bits: Option<u32>,
    used: Vec<String>,
}

impl Matrix {
    fn same_format(&self, o: &Matrix) -> bool {
        self.weight_ty == o.weight_ty && self.scales_ty == o.scales_ty && self.bits == o.bits
    }
}

fn matrix(
    ck: &Checkpoint,
    key: &str,
    force_dense: bool,
    in_group: &dyn Fn(&str) -> bool,
) -> Result<Matrix> {
    let prefix = key.strip_suffix(".weight").unwrap_or(key);
    let t = ck.tensor(key)?;
    for f in ["scales", "biases"] {
        ensure!(
            !in_group(&format!("{prefix}.{f}")),
            "{prefix}: affine (mlx_lm) sources are not supported"
        );
    }
    let sk = format!("{prefix}.scale");
    let scale = if in_group(&sk) {
        Some((sk.clone(), ck.tensor(&sk)?))
    } else {
        None
    };
    let d = t.dtype.as_str();
    if d.starts_with("F8_E4M3") || d == "I8" || d == "U8" {
        let (sk, s) = scale.ok_or_else(|| anyhow!("{key}: quantized weight without a .scale"))?;
        ensure!(
            s.dtype.starts_with("F8_E8M0"),
            "{sk}: {} scale, not E8M0",
            s.dtype
        );
        let bits: u32 = if d.starts_with("F8_E4M3") { 8 } else { 4 };
        ensure!(
            t.shape.len() == 2 && t.shape[1] % 4 == 0,
            "{key}: packed matrix must be rank two with 4-byte-aligned rows, not {:?}",
            t.shape
        );
        ensure!(s.shape.len() == 2, "{sk}: rank {} scale", s.shape.len());
        let (rows, cols) = (t.shape[0], t.shape[1]);
        let width = cols * u64::from(8 / bits);
        let (row_div, srows) = if bits == 8 {
            (32, s.shape[0].saturating_mul(32).min(rows))
        } else {
            (1, s.shape[0])
        };
        ensure!(
            (srows, s.shape[1]) == (rows, width / 32) && width % 32 == 0,
            "{sk}: unexpected block scale shape {:?} for {key} {:?}",
            s.shape,
            t.shape
        );
        let w = src_ref(ck, key, t)?;
        let sr = src_ref(ck, &sk, s)?;
        if force_dense {
            ensure!(bits == 8, "{key}: dequantizing FP4 is not supported");
            return Ok(Matrix {
                weight: OutPart::Dequant { w, s: sr },
                weight_ty: ("BF16".into(), vec![rows, cols]),
                scales: None,
                scales_ty: None,
                bits: None,
                used: vec![sk],
            });
        }
        return Ok(Matrix {
            weight: OutPart::Bytes {
                src: w,
                row_div: 1,
                scale: false,
            },
            weight_ty: ("U32".into(), vec![rows, cols / 4]),
            scales: Some(OutPart::Bytes {
                src: sr,
                row_div,
                scale: true,
            }),
            scales_ty: Some(("U8".into(), vec![rows, width / 32])),
            bits: Some(bits),
            used: vec![sk],
        });
    }
    ensure!(
        scale.is_none(),
        "{key}: unexpected scale attached to a {d} weight"
    );
    ensure!(
        matches!(d, "BF16" | "F16" | "F32"),
        "{key}: unsupported weight dtype {d}"
    );
    Ok(Matrix {
        weight: OutPart::Bytes {
            src: src_ref(ck, key, t)?,
            row_div: 1,
            scale: false,
        },
        weight_ty: (d.to_string(), t.shape.clone()),
        scales: None,
        scales_ty: None,
        bits: None,
        used: vec![],
    })
}

/// Plans rank `rank` of `size`: one [`Recipe`] per layout row, in layout order. Checks each source's dtype and
/// shape and each output's dtype, shape and size against its row, and that every converted tensor (target and
/// draft) has a row and every row a tensor. Reads safetensors headers only.
pub fn plan(
    ck: &Checkpoint,
    layout: &[LayoutRow],
    rank: usize,
    size: usize,
) -> Result<Vec<Recipe>> {
    ensure!(size >= 1 && rank < size, "rank {rank} of {size}");
    let mut outputs = BTreeMap::new();
    for g in [Group::Target, Group::Draft] {
        for (k, v) in convert(ck, g)?.outputs {
            ensure!(outputs.insert(k.clone(), v).is_none(), "{k}: twice");
        }
    }
    let mut recipes = Vec::with_capacity(layout.len());
    for row in layout {
        let o = outputs.remove(&row.name).ok_or_else(|| {
            anyhow!(
                "{}: in the layout but not converted from the snapshot",
                row.name
            )
        })?;
        let r = Recipe::new(&o, rank as u64, size as u64)?;
        ensure!(
            r.dtype == row.dtype && r.shape == row.shape && r.nbytes == row.nbytes,
            "{}: converts to {} {:?} ({} bytes), the layout has {} {:?} ({} bytes)",
            row.name,
            r.dtype,
            r.shape,
            r.nbytes,
            row.dtype,
            row.shape,
            row.nbytes
        );
        recipes.push(r);
    }
    ensure!(
        outputs.is_empty(),
        "{} converted tensors not in the layout: {:?}",
        outputs.len(),
        outputs.keys().take(10).collect::<Vec<_>>()
    );
    Ok(recipes)
}

/// The source files a plan reads, sorted.
pub fn sources(recipes: &[Recipe]) -> BTreeSet<&str> {
    recipes
        .iter()
        .flat_map(|r| r.sources.iter().map(|s| s.as_str()))
        .collect()
}

/// The v1 manifest of a converted segment: repack's header (`rank=`, `tp=`, `model_dir=`), then the provenance
/// tokens; rows as `name dtype shape offset nbytes hf:<first source file> 0` (the last two informational: a
/// converted segment has no source file per tensor).
pub fn manifest_text(
    layout: &[LayoutRow],
    recipes: &[Recipe],
    rank: usize,
    size: usize,
    model_dir_name: &str,
    prov: &Provenance,
) -> Result<String> {
    ensure!(
        layout.len() == recipes.len(),
        "layout and plan differ in length"
    );
    ensure!(
        !model_dir_name.is_empty() && !model_dir_name.contains(char::is_whitespace),
        "bad model dir name {model_dir_name:?}"
    );
    prov.check()?;
    let mut body = String::new();
    let mut off = 0;
    for (row, r) in layout.iter().zip(recipes) {
        ensure!(row.name == r.name, "layout and plan differ at {}", row.name);
        body.push_str(&format!(
            "{}\t{}\t{}\t{off}\t{}\thf:{}\t0\n",
            row.name,
            row.dtype,
            row.shape_str(),
            row.nbytes,
            r.sources.first().map_or("", |s| s.as_str())
        ));
        off += rup(row.nbytes, PAGE);
    }
    Ok(format!(
        "{MANIFEST_PREFIX}page={PAGE} data_bytes={off} n={} layout_sha256={} rank={rank} tp={size} \
         model_dir={model_dir_name} {}\n{body}",
        layout.len(),
        hex::encode(layout_sha(layout)),
        prov.header_tokens()
    ))
}

/// Checks that every source file is as long as its header says (catches partial downloads); headers only.
pub fn check_files(ck: &Checkpoint, files: &BTreeSet<&str>) -> Result<()> {
    for f in files {
        let end = ck
            .header(f)?
            .values()
            .map(|t| t.start + t.nbytes)
            .max()
            .unwrap_or(0);
        let p = ck.path(f)?;
        let len = std::fs::metadata(p)
            .with_context(|| format!("stat {}", p.display()))?
            .len();
        if len != end {
            bail!("{f}: {len} bytes, its header ends at {end}");
        }
    }
    Ok(())
}
