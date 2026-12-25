//! Model weight sources: the safetensors files (`FileWeights`) or the resident shared-memory segment
//! (`ShmWeights`, no-copy arrays over the mapping): `open` loads the files, `open_leased` maps the segment of an
//! attach lease (design.md, "Weights").
//!
//! `FileWeights` serves the files of `leo_shm::repack::files_of` (the index's files without `engram/*`; the Engram
//! tables are read from SSD by `leo_tp::engram`); `ShmWeights` serves the segment's tensors by name. A model dir
//! with files reports the layout a segment of that dir carries (`repack::plan`).
//!
//! Provenance: a segment converted from a Hugging Face checkpoint carries in its manifest header the repo, commit,
//! each source file's LFS sha256 and Leo's conversion version (`leo_shm::hf::Provenance`). An attach
//! checks it against the model dir's `provenance.json` (the checkpoint leo.toml's `model_dir` names) and this build's
//! `CONVERSION_VERSION`; any difference is refused, so a segment from another revision is never served silently. A
//! legacy file-mode segment (no provenance) is served only to a model dir without `provenance.json`, and only where
//! the dir's own files are its sources (`check_files`: realpath, dtype, shape, size and offset from the dir's
//! safetensors headers, read at attach); one side with provenance and the other without is refused. An unreadable
//! provenance, in the segment or in `provenance.json`, is refused too.
//!
//! `Refused` (exit `EXIT_REFUSED`, re-exported from `leo_shm::client`) is every "these weights will not do" answer:
//! a resident segment that does not serve the model dir or fails a client or provenance check (both name the fix
//! `leoctl hold --replace`), a lease whose segment is not the one advertised, a model dir without files and no lease on
//! a segment, or loading the files would leave less than 24 GB available.

use std::collections::{HashMap, HashSet};
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow, ensure};
use leo_lock::SegmentRoots;
use leo_mlx::{Array, Dtype, ops};
use leo_shm::client::Client;
pub use leo_shm::client::{EXIT_REFUSED, Refused};
use leo_shm::format::{Manifest, Tensor};
use leo_shm::hf::{CONVERSION_VERSION, PROVENANCE_FILE, Provenance};
use leo_shm::{holder, repack, scoped};

pub mod vision;

pub trait WeightSource: Send + Sync {
    fn get(&self, name: &str) -> Result<Array>;
    fn layout_sha(&self) -> [u8; 32];
    /// Every tensor name `get` serves, when the source knows them itself (a segment: its manifest's names); None
    /// when they are the model dir's safetensors index (files, and test sources over them).
    fn names(&self) -> Option<Vec<String>> {
        None
    }
    /// The size of the resident segment `get` maps; None when the weights are not a segment's.
    fn segment_bytes(&self) -> Option<u64> {
        None
    }
}

/// Loading next to the weights must leave this much available (AGENTS.md: >= 24 GB on the lock host).
const MIN_FREE: u64 = 24_000_000_000;

/// Loads the weights of `model_dir` from its files, when that leaves 24 GB available, else a refusal; a model dir
/// without files (its weights come only from a segment, [`open_leased`]) is refused too.
pub fn open(model_dir: &Path) -> Result<Box<dyn WeightSource>> {
    open_files(model_dir, holder::available_bytes)
}

/// [`open`], asking `available` for the available bytes once the files are sized, right before the check.
fn open_files(model_dir: &Path, available: impl FnOnce() -> u64) -> Result<Box<dyn WeightSource>> {
    let md = model_dir.display();
    if !model_dir.join(INDEX).exists() {
        return Err(Refused(format!(
            "{md} has no {INDEX} (a metadata dir: its weights come only from a segment); run under an attach \
             lease (`leoctl acquire --shm attach`) with a resident segment (`leoctl hold`)"
        ))
        .into());
    }
    let need = files_bytes(model_dir)?;
    let avail = available();
    if !holder::leaves_min_free(avail, need, MIN_FREE) {
        return Err(Refused(format!(
            "loading {md} ({:.1} GB) would leave {:.1} GB < {:.0} GB available",
            need as f64 / 1e9,
            avail.saturating_sub(need) as f64 / 1e9,
            MIN_FREE as f64 / 1e9
        ))
        .into());
    }
    Ok(Box::new(FileWeights::open(model_dir)?))
}

/// The resident segment a rank under an attach lease may map: the generation its lease is bound to, the host's
/// segment directory, the descriptor of the shared users lock the lease gave it, and the segment's manifest file.
#[derive(Clone, Debug)]
pub struct SegmentLease {
    pub generation: String,
    pub roots: SegmentRoots,
    /// The users lock's descriptor (the lease's slot for this host); the mapping keeps a duplicate for its life.
    pub users_fd: RawFd,
    /// The manifest the segment was filled from (`<data>/shm/manifest-<model dir>.tsv`, written by `leoctl hold`).
    pub manifest: PathBuf,
}

/// The keys a segment of `model_dir` may carry (`leo_shm::scoped::segment_key`): from its `provenance.json` when it
/// has one, from its planned layout when it has files.
fn expected_keys(model_dir: &Path) -> Result<Vec<String>> {
    let mut keys = Vec::new();
    let prov = model_dir.join(PROVENANCE_FILE);
    if prov.exists() {
        keys.push(scoped::segment_key(scoped::KeySource::Hf {
            provenance: &prov,
        })?);
    }
    if model_dir.join(INDEX).exists() {
        let layout = hex::encode(repack::plan(model_dir)?.layout_sha);
        keys.push(scoped::segment_key(scoped::KeySource::Files {
            layout_sha: &layout,
        })?);
    }
    Ok(keys)
}

/// Maps the resident segment `seg` for a rank under an attach lease: the generation must be the one advertised, with
/// the key `model_dir` expects, and the mapping comes through the proof of the users lock
/// ([`ShmWeights::attach_leased`]); anything else is a refusal. From then on this process exits 3 when the holder sends
/// BYE or goes away.
pub fn open_leased(model_dir: &Path, seg: &SegmentLease) -> Result<Box<dyn WeightSource>> {
    let md = model_dir.display();
    let ad = leo_lock::read_advert(&seg.roots)
        .map_err(|e| {
            Refused(format!(
                "the segment's advertisement: {e}; fix: leoctl hold"
            ))
        })?
        .ok_or_else(|| Refused("no segment is advertised on this host; fix: leoctl hold".into()))?;
    if ad.generation != seg.generation {
        return Err(Refused(format!(
            "the lease is bound to segment generation {}, this host advertises {}; fix: leoctl hold --replace",
            seg.generation, ad.generation
        ))
        .into());
    }
    let keys = expected_keys(model_dir).map_err(|e| {
        Refused(format!(
            "cannot tell which segment serves {md}: {e:#}; fix: leoctl hold --replace"
        ))
    })?;
    if !keys.contains(&ad.key) {
        return Err(Refused(format!(
            "segment generation {} (key {}) was not filled for {md} (expected {}); fix: leoctl hold --replace",
            ad.generation,
            ad.key,
            keys.join(" or ")
        ))
        .into());
    }
    let w = ShmWeights::attach_leased(
        &seg.roots,
        &seg.generation,
        seg.users_fd,
        &seg.manifest,
        model_dir,
    )?;
    w.client.exit_on_bye();
    Ok(Box::new(w))
}

/// The bytes of the files `FileWeights` would load.
fn files_bytes(model_dir: &Path) -> Result<u64> {
    let mut n = 0;
    for f in repack::files_of(model_dir)? {
        n += std::fs::metadata(&f)
            .with_context(|| format!("stat {}", f.display()))?
            .len();
    }
    Ok(n)
}

/// The safetensors index of a model dir with files.
const INDEX: &str = "model.safetensors.index.json";

/// Tensor name → its file, for the files of `repack::files_of` (the index's `weight_map` without `engram/*`).
fn weight_files(model_dir: &Path) -> Result<HashMap<String, PathBuf>> {
    let files = repack::files_of(model_dir)?;
    let idx = model_dir.join(INDEX);
    let v: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&idx).with_context(|| format!("read {}", idx.display()))?,
    )
    .with_context(|| format!("parse {}", idx.display()))?;
    let wm = v["weight_map"]
        .as_object()
        .with_context(|| format!("{}: no weight_map", idx.display()))?;
    let mut out = HashMap::new();
    for (name, f) in wm {
        let f = model_dir.join(f.as_str().context("weight_map value is not a string")?);
        if files.contains(&f) {
            out.insert(name.clone(), f);
        }
    }
    Ok(out)
}

/// The file of `name`, or an Err naming the model dir.
fn file_of<'a>(
    files: &'a HashMap<String, PathBuf>,
    name: &str,
    model_dir: &Path,
) -> Result<&'a Path> {
    files.get(name).map(PathBuf::as_path).ok_or_else(|| {
        anyhow!(
            "{name} is not a weight of {} (not in its index, or an engram table)",
            model_dir.display()
        )
    })
}

/// The weights loaded from the safetensors files, lazily, one whole file at a time.
pub struct FileWeights {
    model_dir: PathBuf,
    files: HashMap<String, PathBuf>,
    loaded: Mutex<HashMap<PathBuf, HashMap<String, Array>>>,
    layout_sha: [u8; 32],
}

impl FileWeights {
    pub fn open(model_dir: &Path) -> Result<FileWeights> {
        Ok(FileWeights {
            model_dir: model_dir.to_path_buf(),
            files: weight_files(model_dir)?,
            loaded: Mutex::new(HashMap::new()),
            layout_sha: repack::plan(model_dir)?.layout_sha,
        })
    }
}

impl WeightSource for FileWeights {
    fn get(&self, name: &str) -> Result<Array> {
        let file = file_of(&self.files, name, &self.model_dir)?;
        let mut loaded = self.loaded.lock().expect("weights cache lock");
        if !loaded.contains_key(file) {
            loaded.insert(file.to_path_buf(), leo_mlx::safetensors::load(file)?);
        }
        loaded[file]
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow!("{name} is not in {}", file.display()))
    }

    fn layout_sha(&self) -> [u8; 32] {
        self.layout_sha
    }
}

/// The weights served from a resident segment: arrays over the read-only mapping, without copying.
pub struct ShmWeights {
    client: Arc<Client>,
    model_dir: PathBuf,
    /// The tensors served, in segment (HF) or model dir (legacy) order.
    names: Vec<String>,
    served: HashSet<String>,
}

impl ShmWeights {
    /// Attaches under an attach lease to serve `model_dir`'s weights: the holder on `roots`' descriptor socket of
    /// `generation` hands out the segment (built from `manifest`) only against `users_fd`, this process's shared hold
    /// of the users lock. An HF segment's provenance must match `model_dir`'s (`check_provenance`), a legacy segment's
    /// sources must be `model_dir`'s files (`check_files`). Starts no watcher (`open_leased` does).
    pub fn attach_leased(
        roots: &SegmentRoots,
        generation: &str,
        users_fd: RawFd,
        manifest: &Path,
        model_dir: &Path,
    ) -> Result<ShmWeights> {
        let sock = roots.fd_sock_path(generation);
        ShmWeights::served(Client::attach_leased(&sock, manifest, users_fd)?, model_dir)
    }

    /// The weights `client` serves for `model_dir`, after the provenance (HF) or file (legacy) checks.
    fn served(client: Client, model_dir: &Path) -> Result<ShmWeights> {
        // The client checked this manifest at attach; parsed again for its rows.
        let seg = Manifest::parse(client.segment_manifest())
            .map_err(|e| client.refuse(format!("segment manifest unreadable: {e:#}")))?;
        let names = if check_provenance(&client, model_dir)? {
            seg.tensors.into_iter().map(|t| t.name).collect()
        } else {
            check_files(&client, &seg, model_dir)?
        };
        Ok(ShmWeights {
            client: Arc::new(client),
            model_dir: model_dir.to_path_buf(),
            served: names.iter().cloned().collect(),
            names,
        })
    }

    /// The segment client (its tensors' pointers; `exit_on_bye`).
    pub fn client(&self) -> &Client {
        &self.client
    }
}

/// Refuses `client`'s segment unless its provenance is the one `model_dir` expects (`provenance_mismatch`). True for
/// an HF segment (served by name), false for a legacy one (no provenance on either side).
fn check_provenance(client: &Client, model_dir: &Path) -> Result<bool> {
    let seg = Provenance::from_manifest(client.segment_manifest())
        .map_err(|e| client.refuse(format!("segment provenance unreadable: {e:#}")))?;
    let want = Provenance::read_meta(model_dir).map_err(|e| {
        let md = model_dir.display();
        Refused(format!(
            "provenance of {md} unreadable: {e:#}; fix: rewrite {md}/{PROVENANCE_FILE} (leo-shmd hf-meta --out {md})"
        ))
    })?;
    match provenance_mismatch(seg.as_ref(), want.as_ref(), model_dir) {
        Some(cause) => Err(client.refuse(cause)),
        None => Ok(seg.is_some()),
    }
}

/// A legacy file-mode segment serves `model_dir` only where the dir's own files are its sources: every tensor of the
/// dir's planned manifest (`repack::plan`: its safetensors headers, read now) must be in the segment, from the same
/// file by realpath, with the same dtype, shape, size and file offset. Returns the dir's tensor names: the ones
/// served (a tp2-dspark segment serves tp2, whose files the tp2-dspark dir links to).
fn check_files(client: &Client, seg: &Manifest, model_dir: &Path) -> Result<Vec<String>> {
    let md = model_dir.display();
    let plan = repack::plan(model_dir)
        .and_then(|p| Manifest::parse(p.text.as_bytes()))
        .map_err(|e| client.refuse(format!("the files of {md} unreadable: {e:#}")))?;
    let rows: HashMap<&str, &Tensor> = seg.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let mut real: HashMap<PathBuf, PathBuf> = HashMap::new();
    let mut realpath = |p: &Path| -> Result<PathBuf> {
        if let Some(r) = real.get(p) {
            return Ok(r.clone());
        }
        let r = std::fs::canonicalize(p)
            .map_err(|e| client.refuse(format!("realpath {}: {e}", p.display())))?;
        real.insert(p.to_path_buf(), r.clone());
        Ok(r)
    };
    let mut names = Vec::with_capacity(plan.tensors.len());
    for f in &plan.tensors {
        let name = &f.name;
        let s = rows.get(name.as_str()).ok_or_else(|| {
            client.refuse(format!(
                "{name} of {} is not in the segment",
                f.src.display()
            ))
        })?;
        let (rf, rs) = (realpath(&f.src)?, realpath(&s.src)?);
        if rf != rs {
            return Err(client.refuse(format!(
                "{name}: {md} has it in {}, the segment's source is {}",
                rf.display(),
                rs.display()
            )));
        }
        if (&f.dtype, &f.shape, f.nbytes, f.src_offset)
            != (&s.dtype, &s.shape, s.nbytes, s.src_offset)
        {
            return Err(client.refuse(format!(
                "{name}: the file {} has {} [{}] ({} B) at offset {}, the segment {} [{}] ({} B) at offset {}",
                f.src.display(),
                f.dtype,
                f.shape,
                f.nbytes,
                f.src_offset,
                s.dtype,
                s.shape,
                s.nbytes,
                s.src_offset
            )));
        }
        names.push(name.clone());
    }
    Ok(names)
}

/// Why a segment of provenance `seg` does not serve a model dir whose `provenance.json` is `want` (None: no
/// provenance, a legacy file-mode segment or a model dir with files), with both values; None when it does. Both
/// legacy: served (the manifest file's sha256 already matched). Both HF: the same repo and revision, this build's
/// conversion version, and every source file the segment used named in `want` with the same LFS sha256.
fn provenance_mismatch(
    seg: Option<&Provenance>,
    want: Option<&Provenance>,
    model_dir: &Path,
) -> Option<String> {
    let meta = model_dir.join(PROVENANCE_FILE).display().to_string();
    let (s, w) = match (seg, want) {
        (None, None) => return None,
        (None, Some(w)) => {
            return Some(format!(
                "segment has no provenance (a file-mode segment), {meta} names hf {}@{}",
                w.repo, w.revision
            ));
        }
        (Some(s), None) => {
            return Some(format!(
                "segment converted from hf {}@{}, {} has no {PROVENANCE_FILE}",
                s.repo,
                s.revision,
                model_dir.display()
            ));
        }
        (Some(s), Some(w)) => (s, w),
    };
    let mut differ = Vec::new();
    if s.repo != w.repo {
        differ.push(format!("segment hf_repo {}, {meta} {}", s.repo, w.repo));
    }
    if s.revision != w.revision {
        differ.push(format!(
            "segment hf_revision {}, {meta} {}",
            s.revision, w.revision
        ));
    }
    if s.conversion != CONVERSION_VERSION {
        differ.push(format!(
            "segment leo_conversion {}, this build's {CONVERSION_VERSION}",
            s.conversion
        ));
    }
    if s.files.is_empty() {
        differ.push("segment provenance names no source file".to_string());
    }
    for (f, sha) in &s.files {
        match w.files.get(f) {
            None => differ.push(format!("segment source {f} (lfs {sha}) is not in {meta}")),
            Some(x) if x != sha => {
                differ.push(format!("segment source {f} lfs sha256 {sha}, {meta} {x}"))
            }
            Some(_) => {}
        }
    }
    (!differ.is_empty()).then(|| differ.join("; "))
}

impl WeightSource for ShmWeights {
    fn get(&self, name: &str) -> Result<Array> {
        if !self.served.contains(name) {
            return Err(self.client.refuse(format!(
                "{name} is not in the segment for {}",
                self.model_dir.display()
            )));
        }
        let t = self.client.tensor(name)?;
        let dt = dtype(&t.dtype)
            .with_context(|| format!("{name}: dtype {} is not supported by Leo", t.dtype))?;
        let count = t
            .shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?));
        ensure!(
            count.and_then(|c| c.checked_mul(dt.size())) == Some(t.nbytes),
            "{name}: {} B for {} {:?}",
            t.nbytes,
            t.dtype,
            t.shape
        );
        if t.nbytes == 0 {
            return ops::zeros(&t.shape, dt); // MLX cannot wrap an empty buffer
        }
        // SAFETY: t.nbytes == product(shape) * dt.size() bytes at t.ptr, inside the read-only mapping the client
        // keeps (and never changes) while it lives; the array owns a reference to the client.
        unsafe { Array::from_external(t.ptr, &t.shape, dt, self.client.clone()) }
    }

    fn layout_sha(&self) -> [u8; 32] {
        self.client.layout_sha()
    }

    fn names(&self) -> Option<Vec<String>> {
        Some(self.names.clone())
    }

    fn segment_bytes(&self) -> Option<u64> {
        Some(self.client.total_bytes())
    }
}

/// The safetensors dtype names Leo serves; fp8 (E4M3 values, E8M0 scales) as raw bytes. The same map as
/// leo-mlx's `safetensors::dtype` (keep them in step; the bitwise test compares the two sources' dtypes).
fn dtype(name: &str) -> Option<Dtype> {
    Some(match name {
        "BOOL" => Dtype::Bool,
        "U8" => Dtype::U8,
        "U16" => Dtype::U16,
        "U32" => Dtype::U32,
        "I32" => Dtype::I32,
        "I64" => Dtype::I64,
        "F16" => Dtype::F16,
        "BF16" => Dtype::BF16,
        "F32" => Dtype::F32,
        "F8_E4M3" | "F8_E8M0" => Dtype::U8,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_refuses_files_that_would_leave_less_than_24_gb() {
        let d = tempfile::tempdir().unwrap();
        let header = r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;
        let mut f = (header.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(header.as_bytes());
        f.extend_from_slice(&[1, 2, 3, 4]);
        std::fs::write(d.path().join("model-1.safetensors"), &f).unwrap();
        std::fs::write(
            d.path().join(INDEX),
            r#"{"weight_map":{"a":"model-1.safetensors"}}"#,
        )
        .unwrap();
        let enough = f.len() as u64 + 24_000_000_000;
        assert_eq!(
            open_files(d.path(), || enough).unwrap().segment_bytes(),
            None
        );
        for avail in [enough - 1, 1, 0] {
            let e = open_files(d.path(), || avail).err().expect("opened");
            let r = e.downcast_ref::<Refused>().expect("not Refused");
            assert!(
                r.0.starts_with(&format!("loading {} (", d.path().display()))
                    && r.0.ends_with(" GB < 24 GB available"),
                "{}",
                r.0
            );
        }
    }

    #[test]
    fn weight_set_excludes_engram() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-1.safetensors","b":"dspark-1.safetensors","e":"engram/engram-1.safetensors"}}"#,
        )
        .unwrap();
        let w = weight_files(d.path()).unwrap();
        assert_eq!(w.len(), 2);
        assert_eq!(w["a"], d.path().join("model-1.safetensors"));
        assert_eq!(w["b"], d.path().join("dspark-1.safetensors"));
        let e = file_of(&w, "e", d.path()).unwrap_err().to_string();
        assert!(e.contains("engram"), "{e}");
    }

    #[test]
    fn refused_downcasts() {
        let e: anyhow::Error = Refused("x".into()).into();
        let e = e.context("open weights");
        assert_eq!(e.downcast_ref::<Refused>().unwrap().0, "x");
    }

    const REV: &str = "08c8657f02291e11b6f6b63e0e16014f8e748518";

    /// The provenance of `files` (name, LFS sha256) at `revision` of the DeepSeek repo, this build's conversion.
    fn prov(revision: &str, files: &[(&str, &str)]) -> Provenance {
        Provenance {
            repo: "deepseek-ai/DeepSeek-V4.1-Flash-1017".into(),
            revision: revision.into(),
            conversion: CONVERSION_VERSION,
            files: files
                .iter()
                .map(|(f, s)| (f.to_string(), s.to_string()))
                .collect(),
        }
    }

    #[test]
    fn provenance_check() {
        let md = Path::new("/m/flash-1017");
        let meta = "/m/flash-1017/provenance.json";
        let (a, b) = (
            "model-00001-of-00048.safetensors",
            "model-00048-of-00048.safetensors",
        );
        let (sa, sb) = ("a".repeat(64), "b".repeat(64));
        let want = prov(REV, &[(a, &sa), (b, &sb), ("config.json", "c")]);
        let check = |s: &Provenance| provenance_mismatch(Some(s), Some(&want), md);

        // match: the segment used a subset of the snapshot's files, each with its sha
        assert_eq!(check(&prov(REV, &[(a, &sa), (b, &sb)])), None);
        assert_eq!(check(&prov(REV, &[(a, &sa)])), None);
        // legacy: a file-mode segment for a model dir with files
        assert_eq!(provenance_mismatch(None, None, md), None);

        let refused = |got: Option<String>, want_cause: &str| {
            let got = got.expect("accepted");
            assert!(got.contains(want_cause), "{want_cause:?} missing in {got}");
            assert!(!got.contains('\n'), "{got}");
        };
        // another commit
        let other = "1111111111111111111111111111111111111111";
        refused(
            check(&prov(other, &[(a, &sa)])),
            &format!("segment hf_revision {other}, {meta} {REV}"),
        );
        // another repo
        let mut r = prov(REV, &[(a, &sa)]);
        r.repo = "deepseek-ai/Other".into();
        refused(
            check(&r),
            &format!(
                "segment hf_repo deepseek-ai/Other, {meta} deepseek-ai/DeepSeek-V4.1-Flash-1017"
            ),
        );
        // a file with another LFS sha256, and a file the snapshot does not have
        let sx = "f".repeat(64);
        refused(
            check(&prov(REV, &[(a, &sa), (b, &sx)])),
            &format!("segment source {b} lfs sha256 {sx}, {meta} {sb}"),
        );
        refused(
            check(&prov(REV, &[("model-00099.safetensors", &sa)])),
            &format!("segment source model-00099.safetensors (lfs {sa}) is not in {meta}"),
        );
        refused(
            check(&prov(REV, &[])),
            "segment provenance names no source file",
        );
        // another conversion version; several differences on one line
        let mut c = prov(other, &[(a, &sx)]);
        c.conversion = CONVERSION_VERSION + 1;
        let got = check(&c).unwrap();
        for want_cause in [
            "segment hf_revision",
            &format!(
                "segment leo_conversion {}, this build's {CONVERSION_VERSION}",
                CONVERSION_VERSION + 1
            ),
            "segment source model-00001",
        ] {
            assert!(got.contains(want_cause), "{want_cause:?} missing in {got}");
        }
        // one side legacy, the other HF: never silent
        refused(
            provenance_mismatch(None, Some(&want), md),
            &format!(
                "segment has no provenance (a file-mode segment), {meta} names hf \
                      deepseek-ai/DeepSeek-V4.1-Flash-1017@{REV}"
            ),
        );
        refused(
            provenance_mismatch(Some(&want), None, md),
            &format!(
                "segment converted from hf deepseek-ai/DeepSeek-V4.1-Flash-1017@{REV}, /m/flash-1017 has no provenance.json"
            ),
        );
    }

    #[test]
    fn open_refuses_a_metadata_dir() {
        let d = tempfile::tempdir().unwrap();
        let md = d.path().join("flash-1017");
        std::fs::create_dir(&md).unwrap();
        std::fs::write(md.join("config.json"), "{}").unwrap();
        let e = open(&md).err().expect("opened");
        let r = e.downcast_ref::<Refused>().expect("not Refused");
        for want in [
            "a metadata dir",
            "leoctl acquire --shm attach",
            "leoctl hold",
        ] {
            assert!(r.0.contains(want), "{want:?} missing in {}", r.0);
        }
    }
}
