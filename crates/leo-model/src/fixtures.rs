//! Shared test support: immutable derived fixtures, the pinned reference bundles and small doubles.
//! Only callers explicitly using this module read the cache.
//! The source shards need not even start on a two-byte boundary. Use the same aligned layout as
//! the resident segment, but a regular file, with neither a holder nor a second resident segment.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use leo_mlx::{Array, Dtype, ops};
use leo_shm::format::{Manifest, Tensor};
use leo_tp::{Collective, Identity, WindowCtx};
use leo_weights::WeightSource;
use memmap2::Mmap;
use sha2::{Digest, Sha256};

use crate::dspark::draft::Draft;
use crate::{Config, Model};

/// Generate once, on the CPU (the successors of [`attach_shortlist`] on the GPU), even when several processes discover a
/// missing fixture together.
/// Never edit a published inode: even after cache cleanup its readers can be using a live Metal buffer.
pub(crate) fn cached(
    name: &str,
    digest: Sha256,
    build: impl FnOnce(&mut File) -> Result<()>,
) -> Result<File> {
    cached_in(
        &leo_paths::cache_dir().join("test-fixtures").join(name),
        digest,
        build,
    )
}

fn cached_in(
    dir: &Path,
    digest: Sha256,
    build: impl FnOnce(&mut File) -> Result<()>,
) -> Result<File> {
    fs::create_dir_all(dir)?;
    let path = dir.join(hex::encode(digest.finalize()));
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join(".lock"))?;
    lock.lock()?;
    if !path.try_exists()? {
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        build(tmp.as_file_mut()).with_context(|| format!("build {}", path.display()))?;
        tmp.as_file().sync_all()?;
        tmp.persist(&path)?;
    }
    let file = File::open(&path)?;
    file.lock_shared()?;
    // The per-kind lock covers publication, opening a reader and pruning. Readers
    // retain a shared flock on the data itself, so an older mapping is skipped
    // until a later lookup, even after its originating WeightSource has gone.
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let old = entry.path();
        let name = entry.file_name();
        let bytes = name.as_encoded_bytes();
        if old == path
            || bytes.len() != 64
            || !bytes.iter().all(u8::is_ascii_hexdigit)
            || !entry.file_type()?.is_file()
        {
            continue;
        }
        let obsolete = File::open(&old)?;
        match obsolete.try_lock() {
            Ok(()) => fs::remove_file(old)?,
            Err(std::fs::TryLockError::WouldBlock) => continue,
            Err(std::fs::TryLockError::Error(e)) => return Err(e.into()),
        }
    }
    Ok(file)
}

/// A shared, immutable mapping; MLX retains the owner until all uses on the GPU finish.
pub(crate) struct Mapped(Arc<Mapping>);

struct Mapping {
    data: Mmap,
    // Keep the shared flock until the mapping and all its external MLX arrays are gone.
    _reader: File,
}
impl Mapped {
    pub(crate) fn new(file: &File, len: u64) -> Result<Self> {
        ensure!(
            file.metadata()?.len() == len,
            "wrong cached fixture length, expected {len}"
        );
        // SAFETY: these are cache files published by rename and never modified in place.
        Ok(Self(Arc::new(Mapping {
            data: unsafe { Mmap::map(file)? },
            _reader: file.try_clone()?,
        })))
    }
    pub(crate) fn array(&self, offset: u64, bytes: u64, shape: &[i32], dt: Dtype) -> Result<Array> {
        let len = shape.iter().try_fold(dt.size() as u64, |n, &d| {
            n.checked_mul(u64::try_from(d).ok()?)
        });
        ensure!(
            len == Some(bytes) && offset.is_multiple_of(256),
            "invalid mapped tensor {dt:?} {shape:?} at {offset} ({bytes} bytes)"
        );
        let end = offset
            .checked_add(bytes)
            .context("fixture range overflow")?;
        let data = self
            .0
            .data
            .get(usize::try_from(offset)?..usize::try_from(end)?)
            .context("short cached tensor")?;
        // SAFETY: the checked range holds all elements, and the Arc keeps these bytes immutable and live.
        unsafe { Array::from_external(data.as_ptr(), shape, dt, self.0.clone()) }
    }
}

/// Adds the file's identity: any write or replacement changes it. Follow symlinks, including on a hit.
fn identity(h: &mut Sha256, path: &Path) -> Result<()> {
    let m = fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    for n in [
        m.dev(),
        m.ino(),
        m.len(),
        m.mtime() as u64,
        m.mtime_nsec() as u64,
        m.ctime() as u64,
        m.ctime_nsec() as u64,
    ] {
        h.update(n.to_le_bytes());
    }
    Ok(())
}

fn key(manifest: &Manifest) -> Result<Sha256> {
    let mut h = Sha256::new().chain_update(manifest.sha);
    // Manifest SHA includes the full paths and each source offset.
    for path in manifest.sources() {
        identity(&mut h, path)?;
    }
    Ok(h)
}

/// Test-only WeightSource. The mapped bytes are shared, but memory admission still budgets the
/// entire checkpoint per process: a forward pass may touch every page and build private layouts.
/// The repeated sources ([`Weights::reduced_repeated`], [`Weights::draft_repeated`]) budget only what they map.
pub struct Weights {
    mapping: Mapped,
    tensors: HashMap<String, Tensor>,
    layout: [u8; 32],
}

impl WeightSource for Weights {
    fn get(&self, name: &str) -> Result<Array> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("{name} not in the shards"))?;
        let shape = t
            .shape
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<i32>, _>>()?;
        let dt = leo_mlx::safetensors::dtype(&t.dtype)
            .with_context(|| format!("unsupported dtype {}", t.dtype))?;
        self.mapping
            .array(t.offset, t.nbytes, &shape, dt)
            .with_context(|| name.to_owned())
    }
    fn layout_sha(&self) -> [u8; 32] {
        self.layout
    }
}

impl Weights {
    fn open(name: &str, dir: &Path) -> Result<Self> {
        let plan = leo_shm::repack::plan(dir)?;
        let manifest = Manifest::parse(plan.text.as_bytes())?;
        let hash = key(&manifest)?;
        let file = cached(name, hash.clone(), |out| {
            let mut files = HashMap::new();
            for p in manifest.sources() {
                files.insert(p, File::open(p)?);
            }
            for t in &manifest.tensors {
                let src = files.get_mut(t.src.as_path()).context("missing shard")?;
                src.seek(SeekFrom::Start(t.src_offset))?;
                out.seek(SeekFrom::Start(t.offset))?;
                let copied = std::io::copy(&mut src.take(t.nbytes), out)?;
                ensure!(
                    copied == t.nbytes,
                    "short shard {} for {}",
                    t.src.display(),
                    t.name
                );
            }
            out.set_len(manifest.data_bytes)?;
            ensure!(
                key(&manifest)?.finalize() == hash.finalize(),
                "fixture changed during repack"
            );
            Ok(())
        })?;
        Ok(Self {
            mapping: Mapped::new(&file, manifest.data_bytes)?,
            layout: manifest.layout_sha,
            tensors: manifest
                .tensors
                .into_iter()
                .map(|t| (t.name.clone(), t))
                .collect(),
        })
    }

    /// The reduced checkpoint, loaded under a GPU test lock.
    pub fn reduced() -> Result<Self> {
        let dir = leo_paths::reduced_model();
        leo_mlx::test::require_weights(&dir);
        Self::open("reduced", &dir)
    }

    /// The speculative draft checkpoint, loaded under a GPU test lock.
    pub fn draft() -> Result<Self> {
        let dir = leo_paths::test_draft();
        leo_mlx::test::require_weights(&dir);
        Self::open("draft", &dir)
    }

    /// [`Weights::reduced`] with the random weights of layers 0 and 1 repeated in turn by the other layers: every name
    /// is served in its shape, from 3.6 GB of the file instead of 13.4. Those two layers have no compressor or indexer,
    /// and layer 14's Engram is not taken from layer 1, so these stay each layer's own.
    pub fn reduced_repeated() -> Result<Self> {
        Self::open("reduced", &leo_paths::reduced_model())?.repeat("language_model.layers.", 2)
    }

    /// [`Weights::draft`] with stage 0's random weights in all three stages (2.8 GB of the file instead of 8.0).
    pub fn draft_repeated() -> Result<Self> {
        Self::open("draft", &leo_paths::test_draft())?.repeat("language_model.mtp.", 1)
    }

    /// Serves the tensors of `<prefix><l>.` from those of `<prefix><l % n>.`, where that layer has them, and requires
    /// the memory of what is left to map, with the tenth `require_weights` adds. That covers only the mapped bytes: a
    /// caller that also makes private copies declares those itself (the two-rank test's parent does).
    fn repeat(mut self, prefix: &str, n: usize) -> Result<Self> {
        let own = self.tensors.clone();
        for (name, t) in &mut self.tensors {
            if let Some((l, rest)) = name.strip_prefix(prefix).and_then(|r| r.split_once('.'))
                && let Some(first) = own.get(&format!("{prefix}{}.{rest}", l.parse::<usize>()? % n))
            {
                *t = first.clone();
            }
        }
        let bytes = self.mapped_bytes();
        leo_mlx::test::require_memory(bytes + bytes / 10);
        Ok(self)
    }

    /// The bytes behind all tensors, shared ones counted once.
    fn mapped_bytes(&self) -> u64 {
        let ranges: BTreeMap<u64, u64> = self
            .tensors
            .values()
            .map(|t| (t.offset, t.nbytes))
            .collect();
        ranges.values().sum()
    }

    /// The reduced target as one of two ranks; use the cached token map for both Engram stages.
    pub fn model(&self, rank: usize) -> Result<Model> {
        let cfg = Config::from_dir(&leo_paths::reduced_model())?;
        crate::load::load(self, &cfg, rank, 2, token_map)
    }
}

pub(crate) fn token_map(path: &Path) -> Result<(Vec<i64>, usize)> {
    let hash = Sha256::new()
        .chain_update(include_bytes!("decode/engram.rs"))
        .chain_update(include_bytes!("../../../Cargo.lock"))
        .chain_update(fs::read(path)?);
    let f = cached("token-map", hash, |out| {
        let map = crate::decode::engram::compressed_token_map(path)?;
        serde_json::to_writer(out, &map)?;
        Ok(())
    })?;
    let mut buf = Vec::new();
    (&f).read_to_end(&mut buf)?;
    Ok(serde_json::from_slice(&buf)?)
}

/// Files from this size on are hashed once per identity ([`cached_in`]), smaller ones each time one is taken.
const CACHED_HASH_BYTES: u64 = 4 << 20;

/// A reference bundle pinned in `tests/refs.lock` ([`bundle`]). Its manifest matches the pin; a file's path is handed
/// out only after its content matched the manifest.
pub struct Bundle {
    dir: PathBuf,
    /// Relative path to sha256, from MANIFEST.sha256.
    files: BTreeMap<String, String>,
    hashed: PathBuf,
}

impl Bundle {
    /// The verified path of a file the manifest lists, relative to the bundle. Panics when it is not listed,
    /// missing or changed.
    pub fn file(&self, rel: &str) -> PathBuf {
        self.verified(rel)
            .unwrap_or_else(|e| panic!("reference bundle {}: {e:#}", self.dir.display()))
    }

    /// Whether the manifest lists the file.
    pub fn lists(&self, rel: &str) -> bool {
        self.files.contains_key(rel)
    }

    /// The bundle's directory for a loader that takes a whole one: every listed file is verified first, as
    /// [`Bundle::file`] does. Take single files with that.
    pub fn verified_dir(&self) -> &Path {
        for rel in self.files.keys() {
            self.file(rel);
        }
        &self.dir
    }

    /// `lock` is the text of `tests/refs.lock`; `paths` says where the bundles and the derived fixtures are.
    fn open(lock: &str, paths: &leo_paths::Paths, kind: &str) -> Result<Self> {
        let (_, sha) = pins(lock)
            .find(|(k, _)| *k == kind)
            .with_context(|| format!("no '{kind} <sha256>' line in tests/refs.lock"))?;
        let dir = paths.bundle(kind, sha);
        let path = dir.join("MANIFEST.sha256");
        let manifest = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        ensure!(
            hex::encode(Sha256::digest(&manifest)) == sha,
            "{} does not match tests/refs.lock",
            path.display()
        );
        let files = std::str::from_utf8(&manifest)?
            .lines()
            .map(|l| {
                let (sha, rel) = l.split_once("  ").context("MANIFEST.sha256 line")?;
                Ok((rel.to_owned(), sha.to_owned()))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            dir,
            files,
            hashed: paths
                .cache_dir()
                .join("test-fixtures/bundle")
                .join(kind)
                .join(sha),
        })
    }

    fn verified(&self, rel: &str) -> Result<PathBuf> {
        let want = self
            .files
            .get(rel)
            .with_context(|| format!("{rel} is not in MANIFEST.sha256"))?;
        let path = self.dir.join(rel);
        let check = || {
            ensure!(
                file_sha256(&path)? == *want,
                "{rel} does not match MANIFEST.sha256"
            );
            Ok(())
        };
        if !self.is_large(rel)? {
            check()?;
            return Ok(path);
        }
        // The entry is empty: its name says that the file with this identity had this content.
        let key = || -> Result<Sha256> {
            let mut h = Sha256::new().chain_update(want);
            identity(&mut h, &path)?;
            Ok(h)
        };
        let before = key()?;
        cached_in(&self.hashed.join(rel), before.clone(), |_| {
            check()?;
            ensure!(
                key()?.finalize() == before.finalize(),
                "{rel} changed while it was hashed"
            );
            Ok(())
        })?;
        Ok(path)
    }

    fn is_large(&self, rel: &str) -> Result<bool> {
        let path = self.dir.join(rel);
        let m = fs::metadata(&path).with_context(|| format!("stat {}", path.display()))?;
        Ok(m.len() >= CACHED_HASH_BYTES)
    }
}

/// The `<kind> <sha256>` lines of `tests/refs.lock`.
fn pins(lock: &str) -> impl Iterator<Item = (&str, &str)> {
    lock.lines()
        .filter_map(|l| l.split_once(' '))
        .filter(|(_, sha)| sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn file_sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("read {}", path.display()))?;
        if n == 0 {
            return Ok(hex::encode(h.finalize()));
        }
        h.update(&buf[..n]);
    }
}

fn refs_lock() -> Result<String> {
    let path = leo_paths::source_root().join("tests/refs.lock");
    fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))
}

/// The reference bundle of this kind pinned in `tests/refs.lock`. Panics when it is missing or its manifest does not
/// match the pin.
pub fn bundle(kind: &str) -> Bundle {
    refs_lock()
        .and_then(|lock| Bundle::open(&lock, &leo_paths::paths(), kind))
        .unwrap_or_else(|e| panic!("reference bundle {kind}: {e:#}"))
}

/// The references' one-Mac collective: identity sums, and the whole head's logits gathered as one rank's (the draft
/// is given the whole head). Like [`Identity`] it exchanges nothing, so no work is split across the ranks.
pub struct WholeHead(pub Identity);

impl Collective for WholeHead {
    fn rank(&self) -> usize {
        self.0.rank()
    }
    fn size(&self) -> usize {
        self.0.size()
    }
    fn sum_partial(&self, x: &Array) -> Result<Array> {
        self.0.sum_partial(x)
    }
    fn all_sum(&self, x: &Array) -> Result<Array> {
        self.0.all_sum(x)
    }
    fn all_gather(&self, x: &Array) -> Result<Array> {
        Ok(x.clone())
    }
    fn window(&self) -> WindowCtx {
        self.0.window()
    }
    fn check(&self) -> Result<()> {
        self.0.check()
    }
    fn exchanges(&self) -> bool {
        self.0.exchanges()
    }
}

/// Deterministic pseudo-random token ids below `vocab`.
pub fn token_ids(n: usize, seed: u64, vocab: usize) -> Vec<u32> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 33) % vocab as u64) as u32
        })
        .collect()
}

/// The JSON file at `path`. Panics when it does not read.
pub fn json(path: &Path) -> serde_json::Value {
    let b = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_slice(&b).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// CPU only. The same constructors run lazily on hosts with no prewarmed cache.
pub fn prepare() -> Result<()> {
    let dir = leo_paths::reduced_model();
    Weights::open("reduced", &dir)?;
    Weights::open("draft", &leo_paths::test_draft())?;
    token_map(&dir.join("tokenizer.json"))?;
    let lock = refs_lock()?;
    for (kind, _) in pins(&lock) {
        let b = Bundle::open(&lock, &leo_paths::paths(), kind)?;
        for rel in b.files.keys() {
            if b.is_large(rel)? {
                b.verified(rel)
                    .with_context(|| format!("reference bundle {}", b.dir.display()))?;
            }
        }
    }
    Ok(())
}

/// Picks of a plain step's logits, f32 [V] or [B, V], as the server makes them (leo-rank's `RankModel`): sampled and
/// greedy tokens, their log-probabilities, the finite check and a row for the alternatives ([`crate::served::Picks`]).
pub fn server_picks(logits: &Array) -> Result<()> {
    use crate::dspark::{sample, top_row};
    let half = |shape: &[i32]| {
        let n: i32 = shape.iter().product();
        Array::from_slice(&vec![0.5f32; n as usize], shape)
    };
    let pick = |row: &Array, token: &Array| {
        let lse = ops::logsumexp(row, 0, false)?;
        let lp = ops::subtract(&ops::take(row, token, 0)?, &lse)?;
        let top = ops::subtract(row, &lse)?;
        leo_mlx::async_eval(&[token, &lp, &top, &sample::finite(row)?])
    };
    if let [_] = logits.shape()[..] {
        pick(logits, &ops::argmax(logits, 0, false)?)?;
        let token = sample::pick_token(logits, 1.0, 0.95, &half(&[]))?;
        return pick(logits, &ops::astype(&token, Dtype::U32)?);
    }
    let b = logits.shape()[0];
    // all sampled, and with a greedy row between two
    for greedy in [0, 2] {
        let of = |i: i32| match greedy > 0 && i % greedy == 0 {
            true => (0.0, 1.0),
            false => (1.0, 0.95),
        };
        let params: Vec<(f32, f32)> = (0..b).map(of).collect();
        let tokens = sample::pick_token_rows(logits, &params, &half(&[b]))?;
        let tokens = ops::astype(&tokens, Dtype::U32)?;
        for i in 0..b {
            let token = ops::reshape(&ops::slice(&tokens, &[i], &[i + 1], &[1])?, &[])?;
            pick(&top_row(logits, i as usize)?, &token)?;
        }
    }
    Ok(())
}

/// Attaches the shortlist that `Draft::load` would, for rank `rank` of `size` on the whole `head`, its table of successors
/// from the cache: computing it takes longer than most tests.
pub fn attach_shortlist(draft: &mut Draft, head: &Array, part: (usize, usize)) -> Result<()> {
    let mut digest = Sha256::new();
    let (e, m) = draft.markov_weights();
    for a in [e, m] {
        digest.update(leo_mlx::graph::read_bytes(a)?);
    }
    let mut file = cached("successors", digest, |f| {
        let table = draft.successors()?;
        let bytes: Vec<u8> = table.iter().flat_map(|t| t.to_le_bytes()).collect();
        Ok(f.write_all(&bytes)?)
    })?;
    let mut bytes = vec![];
    file.read_to_end(&mut bytes)?;
    let table = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w));
    draft.attach_shortlist(head.clone(), table.collect(), part)
}

/// Compile the row-count specializations used by the grouped and per-slot MoE comparisons.
/// One layer is sufficient: the Metal source depends on the dimensions, not the weights.
pub fn warm_moe(model: &Model, draft: &crate::dspark::draft::Draft) -> Result<()> {
    use crate::kernels::dspark_verify::{
        VerifyKernels,
        ffn::{MMA_MAX_ROWS, MoePath, MoeWeights},
    };
    let target = VerifyKernels::new(&model.cfg, model.size)?.ffn;
    let (draft_k, draft_w) = draft.test_moe();
    for (k, w, tiles) in [
        (&target, MoeWeights::of(&model.layers[0].ffn), true),
        (draft_k, draft_w, false),
    ] {
        for rows in [1, 2, 3, 4, 5, 6, 8, 9, 11, 16, 17, 40] {
            let x = leo_mlx::ops::ones(&[rows, k.dims().dim], Dtype::BF16)?;
            let (scores, xq) = k.gate(&x, &w)?;
            for path in [
                MoePath::Rows,
                MoePath::GroupedRows,
                MoePath::Tiles,
                MoePath::Grouped,
            ] {
                if matches!(path, MoePath::Tiles | MoePath::Grouped)
                    && (!tiles || rows > MMA_MAX_ROWS)
                {
                    continue;
                }
                let (y, _) = k.moe_on(&scores, &xq, &w, path)?;
                leo_mlx::eval(&[&y])?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dspark::verify::tests::assert_bits;

    #[test]
    fn prune_superseded_but_not_mapped_fixtures() -> Result<()> {
        let root = tempfile::tempdir()?;
        let dir = root.path().join("draft");
        let key = |n: u8| Sha256::new().chain_update([n]);
        let path = |n| dir.join(hex::encode(key(n).finalize()));
        let create = |n| cached_in(&dir, key(n), |f| Ok(f.set_len(8)?));
        let live = Mapped::new(&create(1)?, 8)?;
        drop(create(2)?);
        assert!(path(1).exists() && path(2).exists());
        fs::write(dir.join("unrelated"), [])?;
        drop(create(3)?);
        assert!(path(1).exists());
        assert!(!path(2).exists());
        assert!(path(3).exists());
        drop(live);
        // A hit also reclaims skipped entries, without regenerating the current one.
        drop(cached_in(&dir, key(3), |_| panic!("unexpected rebuild"))?);
        assert!(!path(1).exists());
        assert!(path(3).exists() && dir.join("unrelated").exists());
        Ok(())
    }

    #[test]
    fn mapped_samples_match_the_shards() -> Result<()> {
        let _gpu = leo_mlx::test::gpu_lock();
        let mapped = Weights::reduced()?;
        let dir = leo_paths::reduced_model();
        for path in leo_shm::repack::files_of(&dir)? {
            let copied = leo_mlx::safetensors::load(&path)?;
            // Check small representatives of every dtype in the shard, including odd source offsets.
            let mut smallest = HashMap::new();
            for t in mapped.tensors.values().filter(|t| t.src == path) {
                let chosen = smallest.entry(&t.dtype).or_insert(t);
                if (t.nbytes, &t.name) < (chosen.nbytes, &chosen.name) {
                    *chosen = t;
                }
            }
            assert!(!smallest.is_empty());
            for t in smallest.values() {
                let a = mapped.get(&t.name)?;
                assert_bits(&t.name, &a, &copied[&t.name]);
                assert!((a.data_ptr()? as usize).is_multiple_of(256));
            }
        }
        Ok(())
    }

    #[test]
    fn repeated_layers_serve_the_first_ones_tensors_under_every_name() -> Result<()> {
        let _gpu = leo_mlx::test::gpu_lock();
        let (model, draft) = (Weights::reduced_repeated()?, Weights::draft_repeated()?);
        let (model_dir, draft_dir) = (leo_paths::reduced_model(), leo_paths::test_draft());
        // The unrepeated ones are only looked up, never mapped into arrays.
        for (repeated, own, most) in [
            (&model, Weights::open("reduced", &model_dir)?, 4_000_000_000),
            (&draft, Weights::open("draft", &draft_dir)?, 3_000_000_000),
        ] {
            assert_eq!(repeated.tensors.len(), own.tensors.len());
            for (name, t) in &own.tensors {
                let r = &repeated.tensors[name];
                assert_eq!((&r.dtype, &r.shape), (&t.dtype, &t.shape), "{name}");
            }
            assert!(repeated.mapped_bytes() < most);
        }
        for (w, name, from) in [
            (&model, "layers.39.ffn.experts.w1.weight", "layers.1."),
            (&model, "layers.14.attn.wo_a.weight", "layers.0."),
            (&model, "layers.14.engram.wkv.weight", "layers.14."),
            (&model, "layers.20.attn.indexer.wk.weight", "layers.20."),
            (&draft, "mtp.2.ffn.experts.w1.weight", "mtp.0."),
            (&draft, "mtp.2.markov_head.head.weight", "mtp.2."),
        ] {
            let got = &w.tensors[&format!("language_model.{name}")].name;
            assert!(
                got.starts_with(&format!("language_model.{from}")),
                "{name}: {got}"
            );
        }
        Ok(())
    }

    /// Under the routine check a GPU test that declares nothing is given one slot, fixtures included.
    #[test]
    fn a_slot_holds_the_largest_tests() -> Result<()> {
        let slot = leo_lock::test_gpu::SLOT;
        let model = Weights::open("reduced", &leo_paths::reduced_model())?;
        let draft = Weights::open("draft", &leo_paths::test_draft())?;
        let [model, draft] = [&model, &draft].map(|w| w.mapping.0.data.len() as u64);
        // Largest private memory of an undeclared routine test, measured 2026-12-23, and its executable (0.3 GB):
        // a DSpark test here maps both files; leo-rank's copy the draft and map only the model.
        for (name, mapped, private) in [
            ("leo-model", model + draft, 7_910_000_000),
            ("leo-rank", model, 13_930_000_000),
        ] {
            let take = mapped + private + 300_000_000;
            assert!(take <= slot, "{name}: {take} of {slot} bytes");
        }
        Ok(())
    }

    #[test]
    fn cached_token_map_matches_the_tokenizer() -> Result<()> {
        let path = leo_paths::reduced_model().join("tokenizer.json");
        assert_eq!(
            token_map(&path)?,
            crate::decode::engram::compressed_token_map(&path)?
        );
        Ok(())
    }

    #[test]
    fn replacing_or_removing_a_shard_invalidates_its_key() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("model-1.safetensors");
        fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"x":"model-1.safetensors"}}"#,
        )?;
        let header = br#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let bytes = [&(header.len() as u64).to_le_bytes()[..], header, &[1u8]].concat();
        fs::write(&src, &bytes)?;
        let manifest = Manifest::parse(leo_shm::repack::plan(dir.path())?.text.as_bytes())?;
        let old = key(&manifest)?.finalize();
        let other = dir.path().join("other");
        fs::write(&other, &bytes)?;
        fs::rename(other, &src)?;
        assert_ne!(old, key(&manifest)?.finalize());
        fs::remove_file(src)?;
        assert!(key(&manifest).is_err());
        Ok(())
    }

    const LARGE: usize = CACHED_HASH_BYTES as usize;

    /// A `t` bundle under `<root>/data` with a small file and one whose hash is cached; the lock text that pins it.
    fn test_bundle(root: &Path) -> Result<(PathBuf, String)> {
        let files = [("small.json", vec![1; 9]), ("s1/large.bin", vec![1; LARGE])];
        let manifest: String = files
            .iter()
            .map(|(rel, data)| format!("{}  {rel}\n", hex::encode(Sha256::digest(data))))
            .collect();
        let sha = hex::encode(Sha256::digest(&manifest));
        let dir = paths(root)?.bundle("t", &sha);
        fs::create_dir_all(dir.join("s1"))?;
        fs::write(dir.join("MANIFEST.sha256"), manifest)?;
        for (rel, data) in files {
            fs::write(dir.join(rel), data)?;
        }
        Ok((dir, format!("# t bundle\nt {sha}\n")))
    }

    /// Data and cache dirs under `root`.
    fn paths(root: &Path) -> Result<leo_paths::Paths> {
        Ok(leo_paths::Paths::from_lookup(|k| match k {
            "HOME" => Some(root.into()),
            "XDG_DATA_HOME" => Some(root.join("data").into()),
            "XDG_CACHE_HOME" => Some(root.join("cache").into()),
            _ => None,
        })?)
    }

    fn open(root: &Path, lock: &str) -> Result<Bundle> {
        Bundle::open(lock, &paths(root)?, "t")
    }

    fn refused<T>(r: Result<T>, why: &str) {
        let e = r.err().expect("accepted");
        assert!(format!("{e:#}").contains(why), "{e:#}");
    }

    #[test]
    fn a_bundle_needs_its_pinned_manifest_and_hands_out_listed_files() -> Result<()> {
        let root = tempfile::tempdir()?;
        let (dir, lock) = test_bundle(root.path())?;
        fs::write(dir.join("unlisted"), [])?;
        let b = open(root.path(), &lock)?;
        for rel in ["small.json", "s1/large.bin"] {
            assert!(b.lists(rel));
            assert_eq!(b.verified(rel)?, dir.join(rel));
        }
        assert_eq!(b.verified_dir(), dir);
        assert!(!b.lists("unlisted"));
        refused(b.verified("unlisted"), "not in MANIFEST.sha256");

        refused(open(root.path(), "# t\n"), "no 't <sha256>' line");
        let other = "0".repeat(64);
        let wrong = format!("t {other}\n");
        refused(open(root.path(), &wrong), "read ");
        fs::rename(&dir, dir.with_file_name(&other))?;
        refused(open(root.path(), &wrong), "does not match tests/refs.lock");
        Ok(())
    }

    #[test]
    fn a_changed_or_missing_bundle_file_is_refused_also_after_its_hash_was_cached() -> Result<()> {
        let root = tempfile::tempdir()?;
        let (dir, lock) = test_bundle(root.path())?;
        let b = open(root.path(), &lock)?;
        for (rel, len) in [("small.json", 9), ("s1/large.bin", LARGE)] {
            let path = dir.join(rel);
            let (good, bad) = (vec![1u8; len], vec![2u8; len]);
            // Same length: only the content differs. Before a first success, then after one.
            fs::write(&path, &bad)?;
            refused(b.verified(rel), "does not match MANIFEST.sha256");
            fs::write(&path, &good)?;
            b.verified(rel)?;
            let mtime = fs::metadata(&path)?.modified()?;
            fs::write(&path, &bad)?;
            File::options()
                .write(true)
                .open(&path)?
                .set_modified(mtime)?;
            refused(b.verified(rel), "does not match MANIFEST.sha256");
            assert!(std::panic::catch_unwind(|| b.file(rel)).is_err());
            assert!(std::panic::catch_unwind(|| b.verified_dir()).is_err());
            fs::remove_file(&path)?;
            refused(b.verified(rel), "stat ");
            fs::write(&path, &good)?;
            b.verified(rel)?;
        }
        // One entry for the large file, none for the small one.
        let cached = paths(root.path())?
            .cache_dir()
            .join("test-fixtures/bundle/t")
            .join(dir.file_name().unwrap());
        assert!(!cached.join("small.json").exists());
        let entries = fs::read_dir(cached.join("s1/large.bin"))?.count();
        assert_eq!(entries, 2, "the entry and .lock");
        Ok(())
    }
}
