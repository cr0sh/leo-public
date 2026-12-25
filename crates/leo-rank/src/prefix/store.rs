//! The segment store: opaque global cache bytes by terminal checkpoint key, in a memory tier and an SSD tier,
//! each with a byte budget and LRU eviction, kept across restarts.
//!
//! - **Memory:** `Arc<[u8]>` per block.
//! - **SSD:** one file per segment, `<dir>/<key[0] hex>/<key hex>.blk`: a bounded variable-length
//!   [`Header`] carrying the segment's shorter checkpoints, the payload, then
//!   `sha256(header ‖ payload)`. Written by a writer thread to `<key hex>.tmp`, then renamed. No fsync: a torn file
//!   fails its checksum and is never loaded.
//! - **Writeback:** every put leaves its block dirty (in `unwritten`) and wakes the writer, which drains the dirty
//!   blocks on its own, one at a time: those already evicted from memory (spilled) first, then the most recent.
//!   Memory eviction stays independent of it. Resident dirty blocks share their bytes with the memory tier, so
//!   the memory budget bounds them; spilled ones are bounded by [`StoreConfig::spill`] (the oldest beyond it are
//!   dropped and counted). A write skipped under the free-disk reserve or failed leaves its block dirty and retries
//!   after a backoff. A put never waits for the writer, and a generation already on SSD is never written again.
//! - **Open** indexes the SSD tier from names, sizes and mtimes only. A janitor thread then checks the
//!   headers to register checkpoints and deletes foreign, truncated and stale temp files (counted by reason).
//!   [`Store::wait_indexed`] waits for it, so serving can start with the restart's checkpoints visible.
//! - **Loading** checks the whole file; a bad one is deleted and counts as a miss.
//! - **Recency:** one clock for both tiers. [`Store::touch_chain`] stamps a chain from its tail to its head, so
//!   eviction trims chains from their tails. SSD recency is the file's mtime (set on a touch), so it survives a
//!   restart.
//! - **Stats:** [`Store::write_stats`] writes [`Stats`] atomically to `<dir>/stats.json`; the writer thread also
//!   writes it whenever it goes idle after a change, so it stays current after the last request.
//!
//! The tier state sits behind one mutex, held only for bookkeeping (and unlinks); file reads and writes happen
//! outside it. [`Flusher`] lets another thread (a signal or exit hook) flush.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::ffi::CString;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use leo_model::PREFIX_UNIT;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::keys::{Domain, FORMAT_VERSION, Key, StateId, state_id};

const MAGIC: [u8; 8] = *b"LEOPFXB\0";
/// Fixed header fields (v2), followed in v3 by segment rows, state ID and the number of alias keys.
const HEADER_V2_LEN: usize = 8 + 4 + 3 * 32 + 3 * 4 + 4 + 2 * 32 + 8;
/// Minimum header length, before the variable-length alias list.
pub const HEADER_LEN: usize = HEADER_V2_LEN + 4 + 32 + 4;
const UNIT: u32 = PREFIX_UNIT as u32;
// Bounds the additional index even with tiny payloads, many branches, or a very large SSD budget.
const MAX_ALIASES: usize = 1 << 20;
const SUM_LEN: usize = 32;
const BLK: &str = "blk";
const TMP: &str = "tmp";
const STATS: &str = "stats.json";
/// The first retry delay of a skipped or failed write; it doubles per failure of the same block up to
/// [`RETRY_MAX`].
const RETRY_MIN: Duration = Duration::from_secs(1);
const RETRY_MAX: Duration = Duration::from_secs(60);

/// Where a block was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Memory,
    Ssd,
}

/// Budgets and limits. A budget of 0 disables its tier.
#[derive(Clone, Debug)]
pub struct StoreConfig {
    /// Memory tier bytes (payloads).
    pub mem_budget: u64,
    /// SSD tier bytes (whole files).
    pub ssd_budget: u64,
    /// Payload bytes of blocks evicted from memory before the writer reached them (all blocks with the memory
    /// tier off) that may wait for it, beyond the memory budget; past it the oldest are dropped.
    pub spill: u64,
    /// Free disk bytes below which the writer skips writes (and retries later).
    pub ssd_reserve: u64,
}

impl StoreConfig {
    pub const SPILL: u64 = 1 << 30;
    pub const RESERVE: u64 = 32 << 30;

    pub fn new(mem_budget: u64, ssd_budget: u64) -> Self {
        StoreConfig {
            mem_budget,
            ssd_budget,
            spill: Self::SPILL,
            ssd_reserve: Self::RESERVE,
        }
    }
}

/// `stats.json`, beside the blocks (read by `leoctl status`). Counters are since the store opened.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stats {
    pub pid: u32,
    /// Unix seconds.
    pub updated: u64,
    pub rank: u32,
    pub memory: TierStats,
    pub ssd: TierStats,
    /// `get`s that found nothing usable (a corrupt or mismatched file included).
    pub misses: u64,
    /// Dirty blocks: put but not yet on SSD, and their payload bytes.
    pub pending: u64,
    #[serde(default)]
    pub pending_bytes: u64,
    /// Of the dirty blocks, those no longer in the memory tier (held only for the writer), and their bytes.
    #[serde(default)]
    pub spilled: u64,
    #[serde(default)]
    pub spilled_bytes: u64,
    /// Of the dirty blocks, those waiting to retry a skipped or failed write.
    #[serde(default)]
    pub retrying: u64,
    /// Spilled blocks dropped before they were written (over [`StoreConfig::spill`]), and their bytes.
    #[serde(default)]
    pub spill_drops: u64,
    #[serde(default)]
    pub spill_dropped_bytes: u64,
    /// Blocks written to SSD, and the total milliseconds spent writing them (`write_ms / writes` per block).
    pub writes: u64,
    pub write_ms: f64,
    /// Write attempts skipped under the free-disk reserve or failed (each retried later).
    pub write_skips: u64,
    /// Estimated heap bytes in the checkpoint index (hash buckets, candidate and checkpoint arrays).
    #[serde(default)]
    pub alias_bytes: u64,
    /// SSD files this process found at open (written by an earlier one) and still holds, and the loads of them.
    #[serde(default)]
    pub reopened_blocks: u64,
    #[serde(default)]
    pub reopened_hits: u64,
    /// The open's index of the SSD tier.
    #[serde(default)]
    pub startup: Startup,
    /// Files deleted as incompatible or damaged, by the janitor or a load, by reason.
    #[serde(default)]
    pub invalid: Invalid,
    #[serde(skip)]
    pub inserts: u64,
    #[serde(skip)]
    pub mem_evictions: u64,
    #[serde(skip)]
    pub mem_evicted_bytes: u64,
    #[serde(skip)]
    pub ssd_evictions: u64,
    #[serde(skip)]
    pub ssd_evicted_bytes: u64,
    #[serde(skip)]
    pub write_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TierStats {
    pub bytes: u64,
    pub blocks: u64,
    pub budget: u64,
    pub hits: u64,
}

/// The SSD tier as the store found it at open.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Startup {
    /// Block files indexed by name (within the budget) and their bytes.
    pub files: u64,
    pub bytes: u64,
    /// Of those, the files whose header the janitor checked and registered (their checkpoints usable).
    pub compatible: u64,
    /// Milliseconds from the open until the janitor had checked every header; None while it runs.
    pub index_ms: Option<f64>,
}

/// Block files deleted, by reason. `build`, `config`, `layout`, `format` and `position` (TP rank, size or block
/// size) are files of another domain; `damaged` covers truncated, torn, corrupt or mislabelled files.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Invalid {
    pub build: u64,
    pub config: u64,
    pub layout: u64,
    pub format: u64,
    pub position: u64,
    pub damaged: u64,
}

impl Invalid {
    pub fn total(&self) -> u64 {
        self.build + self.config + self.layout + self.format + self.position + self.damaged
    }

    /// Files of another build, layout, config, format or TP position (not damaged).
    pub fn foreign(&self) -> u64 {
        self.total() - self.damaged
    }

    fn count(&mut self, e: &anyhow::Error) {
        let n = match e.downcast_ref::<Foreign>() {
            Some(Foreign::Build) => &mut self.build,
            Some(Foreign::Config) => &mut self.config,
            Some(Foreign::Layout) => &mut self.layout,
            Some(Foreign::Format(_)) => &mut self.format,
            Some(Foreign::Position) => &mut self.position,
            None => &mut self.damaged,
        };
        *n += 1;
    }
}

/// Why a well-formed header belongs to another domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Foreign {
    Format(u32),
    Layout,
    Config,
    Build,
    Position,
}

impl std::fmt::Display for Foreign {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Foreign::Format(v) => write!(f, "format {v}"),
            Foreign::Layout => f.write_str("another layout"),
            Foreign::Config => f.write_str("another config"),
            Foreign::Build => f.write_str("another build"),
            Foreign::Position => f.write_str("another TP position or block size"),
        }
    }
}

impl std::error::Error for Foreign {}

/// What a [`Store::flush`] achieved.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FlushOutcome {
    /// No dirty block is left.
    pub drained: bool,
    /// The deadline (or the store's stop) ended the wait with work left.
    pub deadline: bool,
    /// During the flush: blocks written and their file bytes, write attempts skipped or failed, spilled blocks
    /// dropped.
    pub written: u64,
    pub written_bytes: u64,
    pub skipped: u64,
    pub dropped: u64,
    /// Dirty blocks left (unwritten on SSD; lost if the process exits now) and their payload bytes.
    pub left: u64,
    pub left_bytes: u64,
}

/// A segment file's header: lookup domain, terminal key, generation and shorter checkpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Header {
    format: u32,
    layout_sha: [u8; 32],
    config_sha: [u8; 32],
    build_id: [u8; 32],
    rank: u32,
    size: u32,
    block: u32,
    key: Key,
    segment: SegmentMeta,
    len: u64,
}

impl Header {
    fn new(d: &Domain, key: Key, block: &StoredBlock) -> Self {
        Header {
            format: FORMAT_VERSION,
            layout_sha: d.layout_sha,
            config_sha: d.config_sha,
            build_id: d.build_id,
            rank: d.rank,
            size: d.size,
            block: d.block,
            key,
            segment: block.meta(),
            len: block.bytes.len() as u64,
        }
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.header_len());
        let mut put = |b: &[u8]| out.extend_from_slice(b);
        put(&MAGIC);
        put(&self.format.to_le_bytes());
        put(&self.layout_sha);
        put(&self.config_sha);
        put(&self.build_id);
        put(&self.rank.to_le_bytes());
        put(&self.size.to_le_bytes());
        put(&self.block.to_le_bytes());
        put(&self.segment.index.to_le_bytes());
        put(&self.key);
        put(&self.segment.parent_state_id);
        put(&self.len.to_le_bytes());
        put(&self.segment.rows.to_le_bytes());
        put(&self.segment.state_id);
        put(&(self.segment.aliases.len() as u32).to_le_bytes());
        for key in self.segment.aliases.iter() {
            put(key);
        }
        out
    }

    /// Checks the fixed fields before using the alias count to read the rest.
    fn read(mut r: impl Read, d: &Domain, key: &Key) -> Result<Self> {
        let mut b = [0; HEADER_LEN];
        r.read_exact(&mut b[..12]).context("truncated header")?;
        ensure!(b[..8] == MAGIC, "bad magic");
        let format = u32::from_le_bytes(b[8..12].try_into().unwrap());
        ensure!(format == FORMAT_VERSION, Foreign::Format(format));
        r.read_exact(&mut b[12..]).context("truncated header")?;
        let mut at = 0;
        let mut take = |n: usize| {
            let s = &b[at..at + n];
            at += n;
            s
        };
        take(12); // Already checked.
        let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
        let sha = |s: &[u8]| -> [u8; 32] { s.try_into().unwrap() };
        let mut h = Header {
            format,
            layout_sha: sha(take(32)),
            config_sha: sha(take(32)),
            build_id: sha(take(32)),
            rank: u32_(take(4)),
            size: u32_(take(4)),
            block: u32_(take(4)),
            segment: SegmentMeta {
                index: u32_(take(4)),
                ..SegmentMeta::default()
            },
            key: sha(take(32)),
            len: 0,
        };
        h.segment.parent_state_id = sha(take(32));
        h.len = u64::from_le_bytes(take(8).try_into().unwrap());
        h.segment.rows = u32_(take(4));
        h.segment.state_id = sha(take(32));
        let n = u32_(take(4)) as usize;
        ensure!(h.layout_sha == d.layout_sha, Foreign::Layout);
        ensure!(h.config_sha == d.config_sha, Foreign::Config);
        ensure!(h.build_id == d.build_id, Foreign::Build);
        ensure!(
            (h.rank, h.size, h.block) == (d.rank, d.size, d.block),
            Foreign::Position
        );
        ensure!(h.key == *key, "another key");
        ensure!(
            valid_segment(d.block, h.segment.rows, n),
            "invalid segment length or alias count"
        );
        let mut aliases = vec![[0; 32]; n];
        r.read_exact(aliases.as_flattened_mut())
            .context("truncated aliases")?;
        ensure!(distinct_aliases(key, &aliases), "duplicate checkpoint");
        h.segment.aliases = aliases.into();
        Ok(h)
    }

    /// The file length the header implies; `None` when it overflows (a damaged length).
    fn file_len(&self) -> Option<u64> {
        self.len.checked_add((self.header_len() + SUM_LEN) as u64)
    }

    fn header_len(&self) -> usize {
        HEADER_LEN + 32 * self.segment.aliases.len()
    }
}

/// Writes a complete checksummed block to its temp file, without publishing it yet.
fn write_temp(path: &Path, header: &Header, payload: &[u8]) -> Result<u64> {
    let dir = path.parent().context("block path without a parent")?;
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let head = header.encode();
    let mut h = Sha256::new();
    h.update(&head);
    h.update(payload);
    let sum: [u8; 32] = h.finalize().into();
    let mut f = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    f.write_all(&head)?;
    f.write_all(payload)?;
    f.write_all(&sum)?;
    header.file_len().context("payload length overflows")
}

/// Reads and checks a whole block file of `key` in domain `d`.
fn read_file(path: &Path, d: &Domain, key: &Key) -> Result<StoredBlock> {
    let data = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let header = Header::read(data.as_slice(), d, key)?;
    let want = header.file_len().context("payload length overflows")?;
    ensure!(
        data.len() as u64 == want,
        "{} bytes, the header says {want}",
        data.len()
    );
    let body = data.len() - SUM_LEN;
    ensure!(
        Sha256::digest(&data[..body])[..] == data[body..],
        "bad checksum"
    );
    let bytes = Arc::from(&data[header.header_len()..body]);
    let block = StoredBlock::from_meta(header.segment, bytes);
    ensure!(
        state_id(block.parent_state_id, &block.bytes) == block.state_id,
        "bad state ID"
    );
    Ok(block)
}

/// Reads only the header of a block file of `key` and checks it, and the file's length, against `d`.
fn check_header(path: &Path, d: &Domain, key: &Key) -> Result<Header> {
    let f = File::open(path)?;
    let len = f.metadata()?.len();
    let header = Header::read(f, d, key)?;
    let want = header.file_len().context("payload length overflows")?;
    ensure!(len == want, "{len} bytes, the header says {want}");
    Ok(header)
}

fn block_path(dir: &Path, key: &Key) -> PathBuf {
    dir.join(hex::encode(&key[..1]))
        .join(format!("{}.{BLK}", hex::encode(key)))
}

/// Sets a block file's mtime to its recency stamp (so the LRU order survives a restart); errors are ignored.
fn set_mtime(path: &Path, stamp: u64) {
    if let Ok(f) = File::options().write(true).open(path) {
        let _ = f.set_modified(UNIX_EPOCH + Duration::from_nanos(stamp));
    }
}

/// The key of a block file at `path` (`<key[0] hex>/<key hex>.blk`), or `None` for any other file.
fn key_of(path: &Path) -> Option<Key> {
    if path.extension()? != BLK {
        return None;
    }
    let key: Key = hex::decode(path.file_stem()?.to_str()?)
        .ok()?
        .try_into()
        .ok()?;
    let shard = path.parent()?.file_name()?.to_str()?;
    (shard == hex::encode(&key[..1])).then_some(key)
}

/// Every file in the shard directories of `dir`.
fn shard_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(shards) = fs::read_dir(dir) else {
        return Vec::new();
    };
    shards
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter_map(|e| fs::read_dir(e.path()).ok())
        .flat_map(|files| files.flatten().map(|f| f.path()))
        .collect()
}

fn nanos(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

/// Free bytes for unprivileged users on `dir`'s file system, if `statvfs` answers.
fn free_bytes(dir: &Path) -> Option<u64> {
    let c = CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: statvfs only writes into the zeroed struct we pass.
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
        return None;
    }
    Some(s.f_bavail as u64 * s.f_frsize as u64)
}

/// Blocks in LRU order under a byte budget. Stamps come from the store's clock; ties break by key.
struct Lru<V> {
    map: HashMap<Key, (u64, u64, V)>,
    order: BTreeSet<(u64, Key)>,
    bytes: u64,
    budget: u64,
}

impl<V> Lru<V> {
    fn new(budget: u64) -> Self {
        Lru {
            map: HashMap::new(),
            order: BTreeSet::new(),
            bytes: 0,
            budget,
        }
    }

    fn contains(&self, key: &Key) -> bool {
        self.map.contains_key(key)
    }

    fn get(&self, key: &Key) -> Option<&V> {
        self.map.get(key).map(|(_, _, v)| v)
    }

    fn stamp(&self, key: &Key) -> Option<u64> {
        self.map.get(key).map(|(s, _, _)| *s)
    }

    fn insert(&mut self, key: Key, size: u64, stamp: u64, v: V) {
        self.remove(&key);
        self.map.insert(key, (stamp, size, v));
        self.order.insert((stamp, key));
        self.bytes += size;
    }

    fn touch(&mut self, key: &Key, stamp: u64) -> bool {
        let Some(e) = self.map.get_mut(key) else {
            return false;
        };
        self.order.remove(&(e.0, *key));
        e.0 = stamp;
        self.order.insert((stamp, *key));
        true
    }

    fn remove(&mut self, key: &Key) -> Option<V> {
        let (stamp, size, v) = self.map.remove(key)?;
        self.order.remove(&(stamp, *key));
        self.bytes -= size;
        Some(v)
    }

    /// Evicts the least recent blocks until the bytes fit the budget.
    fn evict(&mut self) -> Vec<(Key, V)> {
        let mut out = Vec::new();
        while self.bytes > self.budget {
            let (_, key) = *self.order.first().unwrap();
            let v = self.remove(&key).unwrap();
            out.push((key, v));
        }
        out
    }
}

/// A segment generation. Its state ID hashes only its parent and payload, never rank-specific fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredBlock {
    pub index: u32,
    pub rows: u32,
    pub bytes: Arc<[u8]>,
    pub parent_state_id: StateId,
    pub state_id: StateId,
    aliases: Arc<[Key]>,
}

impl StoredBlock {
    fn new(
        index: u32,
        parent_state_id: StateId,
        rows: u32,
        aliases: &[Key],
        bytes: Arc<[u8]>,
    ) -> Self {
        let state_id = state_id(parent_state_id, &bytes);
        Self {
            index,
            rows,
            bytes,
            parent_state_id,
            state_id,
            aliases: aliases.into(),
        }
    }

    fn meta(&self) -> SegmentMeta {
        SegmentMeta {
            index: self.index,
            rows: self.rows,
            parent_state_id: self.parent_state_id,
            state_id: self.state_id,
            aliases: self.aliases.clone(),
        }
    }

    fn from_meta(meta: SegmentMeta, bytes: Arc<[u8]>) -> Self {
        let SegmentMeta {
            index,
            rows,
            parent_state_id,
            state_id,
            aliases,
        } = meta;
        Self {
            index,
            rows,
            bytes,
            parent_state_id,
            state_id,
            aliases,
        }
    }

    /// Confirms the loaded, checksummed generation covers the requested checkpoint at exactly `keep` tokens.
    pub fn matches_checkpoint(&self, entry_key: &Key, checkpoint: &Key, keep: u32) -> bool {
        keep > 0
            && (if keep == self.rows {
                entry_key == checkpoint
            } else {
                keep < self.rows
                    && keep.is_multiple_of(UNIT)
                    && self.aliases.get((keep / UNIT - 1) as usize) == Some(checkpoint)
            })
    }
}

fn valid_segment(block: u32, rows: u32, aliases: usize) -> bool {
    rows > 0
        && rows <= block
        && (
            // A full-block put may omit the alias list (callers without checkpoint keys).
            (rows == block && aliases == 0)
                || (rows.is_multiple_of(UNIT)
                    && aliases == (rows / UNIT - 1) as usize
                    && aliases < leo_model::PREFIX_BLOCK / PREFIX_UNIT)
        )
}

fn distinct_aliases(key: &Key, aliases: &[Key]) -> bool {
    aliases
        .iter()
        .enumerate()
        .all(|(i, k)| k != key && !aliases[..i].contains(k))
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct SegmentMeta {
    index: u32,
    rows: u32,
    parent_state_id: StateId,
    state_id: StateId,
    aliases: Arc<[Key]>,
}

#[derive(Default)]
struct Checkpoints {
    segments: HashMap<Key, SegmentMeta>,
    aliases: HashMap<Key, Vec<(Key, u32)>>,
    indexed: usize,
    checkpoint_keys: usize,
}

impl Checkpoints {
    fn register(&mut self, key: Key, meta: SegmentMeta) {
        if self.segments.get(&key) == Some(&meta) {
            return;
        }
        self.remove(&key);
        // Eager cleanup on eviction means only live aliases count against the cap.
        if self.indexed + meta.aliases.len() <= MAX_ALIASES {
            for (i, alias) in meta.aliases.iter().enumerate() {
                self.aliases
                    .entry(*alias)
                    .or_insert_with(|| Vec::with_capacity(1))
                    .push((key, UNIT * (i as u32 + 1)));
            }
            self.indexed += meta.aliases.len();
        }
        self.checkpoint_keys += meta.aliases.len();
        self.segments.insert(key, meta);
    }

    fn remove(&mut self, key: &Key) {
        let Some(meta) = self.segments.remove(key) else {
            return;
        };
        self.checkpoint_keys -= meta.aliases.len();
        for alias in meta.aliases.iter() {
            if let Some(list) = self.aliases.get_mut(alias) {
                let old_len = list.len();
                list.retain(|(k, _)| k != key);
                self.indexed -= old_len - list.len();
                if list.is_empty() {
                    self.aliases.remove(alias);
                }
            }
        }
    }

    fn estimated_bytes(&self) -> u64 {
        (self.segments.capacity() * std::mem::size_of::<(Key, SegmentMeta)>()
            + self.aliases.capacity() * std::mem::size_of::<(Key, Vec<(Key, u32)>)>()
            + self.indexed * std::mem::size_of::<(Key, u32)>()
            + self.checkpoint_keys * std::mem::size_of::<Key>()) as u64
    }
}

/// A dirty block: put but not on SSD yet, with the latest recency stamp for the file's mtime. A skipped or failed
/// write leaves it dirty until `retry_at`, a backoff that doubles per failure.
#[derive(Clone)]
struct Pending {
    block: StoredBlock,
    generation: u64,
    stamp: u64,
    failures: u32,
    retry_at: Option<Instant>,
}

fn backoff(failures: u32) -> Duration {
    RETRY_MIN
        .saturating_mul(1 << failures.saturating_sub(1).min(16))
        .min(RETRY_MAX)
}

/// An SSD tier entry. `verified`: its generation, known once this process has verified or written the file.
/// `reopened`: the file was there at open (an earlier process wrote it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OnDisk {
    verified: Option<StateId>,
    reopened: bool,
}

struct State {
    clock: u64,
    checkpoints: Checkpoints,
    mem: Lru<StoredBlock>,
    ssd: Lru<OnDisk>,
    /// Dirty blocks (only with the SSD tier on).
    unwritten: HashMap<Key, Pending>,
    /// [`StoreConfig::spill`].
    spill_budget: u64,
    writing: Option<Key>,
    /// Something changed since the writer last wrote `stats.json`.
    stats_dirty: bool,
    stop: bool,
    janitor_done: bool,
    /// The writer takes no new work (tests only).
    #[cfg(test)]
    paused: bool,
    mem_hits: u64,
    ssd_hits: u64,
    misses: u64,
    writes: u64,
    write_ns: u64,
    write_skips: u64,
    inserts: u64,
    mem_evictions: u64,
    mem_evicted_bytes: u64,
    ssd_evictions: u64,
    ssd_evicted_bytes: u64,
    write_bytes: u64,
    spill_drops: u64,
    spill_dropped_bytes: u64,
    reopened_hits: u64,
    startup: Startup,
    invalid: Invalid,
    evicted: VecDeque<Key>,
}

impl State {
    fn contains(&self, key: &Key) -> Option<Tier> {
        if self.mem.contains(key) || self.unwritten.contains_key(key) {
            Some(Tier::Memory)
        } else if self.ssd.contains(key) {
            Some(Tier::Ssd)
        } else {
            None
        }
    }

    fn drop_unheld_checkpoints(&mut self, key: &Key) {
        if self.contains(key).is_none() {
            self.checkpoints.remove(key);
        }
    }
    /// A stamp later than every earlier one, and not before the wall clock (so file mtimes keep the order).
    fn next_stamp(&mut self) -> u64 {
        self.clock = (self.clock + 1).max(nanos(SystemTime::now()));
        self.clock
    }

    /// The dirty blocks no longer in the memory tier: (stamp, key, payload bytes).
    fn spilled(&self) -> impl Iterator<Item = (u64, Key, u64)> + '_ {
        self.unwritten
            .iter()
            .filter(|(k, _)| !self.mem.contains(k))
            .map(|(k, p)| (p.stamp, *k, p.block.bytes.len() as u64))
    }

    /// Drops the oldest spilled blocks (never the one in flight) until the rest fit the spill budget.
    fn trim_spill(&mut self) {
        let mut bytes: u64 = self.spilled().map(|(_, _, len)| len).sum();
        if bytes <= self.spill_budget {
            return;
        }
        let mut victims: Vec<_> = self
            .spilled()
            .filter(|(_, k, _)| self.writing != Some(*k))
            .collect();
        victims.sort_unstable();
        for (_, k, len) in victims {
            if bytes <= self.spill_budget {
                break;
            }
            self.unwritten.remove(&k);
            bytes -= len;
            self.spill_drops += 1;
            self.spill_dropped_bytes += len;
            self.drop_unheld_checkpoints(&k);
        }
    }

    /// The dirty block to write next: spilled ones first (they hold memory beyond the budget and are dropped
    /// oldest first), each class most recent first, skipping blocks waiting to retry. Else the earliest retry.
    fn next_write(&self, now: Instant) -> Result<Key, Option<Instant>> {
        let mut retry: Option<Instant> = None;
        self.unwritten
            .iter()
            .filter(|(_, p)| match p.retry_at {
                Some(t) if t > now => {
                    retry = Some(retry.map_or(t, |r| r.min(t)));
                    false
                }
                _ => true,
            })
            .max_by_key(|(k, p)| (!self.mem.contains(k), p.stamp, **k))
            .map(|(k, _)| *k)
            .ok_or(retry)
    }

    /// Inserts into the memory tier with `stamp` and evicts over its budget; an evicted dirty block stays in
    /// `unwritten` for the writer, within the spill budget.
    fn mem_insert(&mut self, key: Key, block: StoredBlock, stamp: u64) {
        self.mem.insert(key, block.bytes.len() as u64, stamp, block);
        let before = self.mem.bytes;
        let evicted = self.mem.evict();
        self.mem_evictions += evicted.len() as u64;
        self.mem_evicted_bytes += before - self.mem.bytes;
        let mut spilled = false;
        for (k, _) in evicted {
            self.remember_evicted(k);
            self.drop_unheld_checkpoints(&k);
            spilled |= self.unwritten.contains_key(&k);
        }
        if spilled {
            self.trim_spill();
        }
    }

    fn remember_evicted(&mut self, key: Key) {
        const MAX_RECENT: usize = 4096;
        if self.evicted.len() == MAX_RECENT {
            self.evicted.pop_front();
        }
        self.evicted.push_back(key);
    }

    /// Evicts the SSD tier over its budget, deleting the files.
    fn ssd_evict(&mut self, dir: &Path) {
        let before = self.ssd.bytes;
        let evicted = self.ssd.evict();
        self.ssd_evictions += evicted.len() as u64;
        self.ssd_evicted_bytes += before - self.ssd.bytes;
        for (k, _) in evicted {
            self.remember_evicted(k);
            let _ = fs::remove_file(block_path(dir, &k));
            self.drop_unheld_checkpoints(&k);
        }
    }

    /// (dirty blocks, their payload bytes).
    fn dirty(&self) -> (u64, u64) {
        let bytes = self
            .unwritten
            .values()
            .map(|p| p.block.bytes.len() as u64)
            .sum();
        (self.unwritten.len() as u64, bytes)
    }
}

struct Shared {
    dir: PathBuf,
    domain: Domain,
    cfg: StoreConfig,
    state: Mutex<State>,
    cv: Condvar,
    /// Serializes `stats.json` writes (the writer, a stop hook and the model thread share its temp file).
    stats_io: Mutex<()>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn ssd_on(&self) -> bool {
        self.cfg.ssd_budget > 0
    }

    /// Retries every dirty block now (backoff or not) and waits until the writer has tried each one or `deadline`.
    fn flush(&self, deadline: Instant) -> FlushOutcome {
        let mut st = self.lock();
        let before = (st.writes, st.write_bytes, st.write_skips, st.spill_drops);
        for p in st.unwritten.values_mut() {
            p.retry_at = None;
        }
        self.cv.notify_all();
        let deadline_hit = loop {
            let now = Instant::now();
            if st.writing.is_none() && st.next_write(now).is_err() {
                break false;
            }
            if now >= deadline || st.stop {
                break true;
            }
            st = self
                .cv
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        };
        let (left, left_bytes) = st.dirty();
        FlushOutcome {
            drained: left == 0,
            deadline: deadline_hit && left > 0,
            written: st.writes - before.0,
            written_bytes: st.write_bytes - before.1,
            skipped: st.write_skips - before.2,
            dropped: st.spill_drops - before.3,
            left,
            left_bytes,
        }
    }

    fn stats(&self) -> Stats {
        let st = self.lock();
        let (pending, pending_bytes) = st.dirty();
        let (spilled, spilled_bytes) = st
            .spilled()
            .fold((0, 0), |(n, b), (_, _, len)| (n + 1, b + len));
        let now = Instant::now();
        Stats {
            pid: std::process::id(),
            updated: nanos(SystemTime::now()) / 1_000_000_000,
            rank: self.domain.rank,
            memory: TierStats {
                bytes: st.mem.bytes,
                blocks: st.mem.map.len() as u64,
                budget: st.mem.budget,
                hits: st.mem_hits,
            },
            ssd: TierStats {
                bytes: st.ssd.bytes,
                blocks: st.ssd.map.len() as u64,
                budget: st.ssd.budget,
                hits: st.ssd_hits,
            },
            misses: st.misses,
            pending,
            pending_bytes,
            spilled,
            spilled_bytes,
            retrying: st
                .unwritten
                .values()
                .filter(|p| p.retry_at.is_some_and(|t| t > now))
                .count() as u64,
            spill_drops: st.spill_drops,
            spill_dropped_bytes: st.spill_dropped_bytes,
            alias_bytes: st.checkpoints.estimated_bytes(),
            writes: st.writes,
            write_ms: st.write_ns as f64 / 1e6,
            write_skips: st.write_skips,
            reopened_blocks: st.ssd.map.values().filter(|(_, _, e)| e.reopened).count() as u64,
            reopened_hits: st.reopened_hits,
            startup: st.startup.clone(),
            invalid: st.invalid.clone(),
            inserts: st.inserts,
            mem_evictions: st.mem_evictions,
            mem_evicted_bytes: st.mem_evicted_bytes,
            ssd_evictions: st.ssd_evictions,
            ssd_evicted_bytes: st.ssd_evicted_bytes,
            write_bytes: st.write_bytes,
        }
    }

    fn write_stats(&self) -> Result<()> {
        let _io = self.stats_io.lock().unwrap_or_else(|p| p.into_inner());
        let path = self.dir.join(STATS);
        let tmp = self.dir.join(format!("{STATS}.{TMP}"));
        fs::write(&tmp, serde_json::to_vec_pretty(&self.stats())?)
            .with_context(|| format!("writing {}", tmp.display()))?;
        fs::rename(&tmp, &path).with_context(|| format!("renaming {}", tmp.display()))?;
        Ok(())
    }
}

/// How often a busy writer still refreshes `stats.json` (an idle one does after every change).
const STATS_EVERY: Duration = Duration::from_secs(5);

/// The writer thread: writes the dirty blocks ([`State::next_write`]) until stopped, and `stats.json` when it
/// goes idle after a change (or every [`STATS_EVERY`] while busy).
fn writer(sh: Arc<Shared>) {
    let mut stats_at = Instant::now();
    let mut st = sh.lock();
    loop {
        if st.stop {
            return;
        }
        let now = Instant::now();
        #[cfg(test)]
        let next = if st.paused {
            Err(None)
        } else {
            st.next_write(now)
        };
        #[cfg(not(test))]
        let next = st.next_write(now);
        if st.stats_dirty && (next.is_err() || now >= stats_at + STATS_EVERY) {
            st.stats_dirty = false;
            drop(st);
            if let Err(e) = sh.write_stats() {
                tracing::warn!("prefix stats: {e:#}");
            }
            stats_at = Instant::now();
            st = sh.lock();
            continue;
        }
        let key = match next {
            Ok(key) => key,
            Err(retry) => {
                st = match retry {
                    Some(t) => {
                        sh.cv
                            .wait_timeout(st, t.saturating_duration_since(now))
                            .unwrap_or_else(|p| p.into_inner())
                            .0
                    }
                    None => sh.cv.wait(st).unwrap_or_else(|p| p.into_inner()),
                };
                continue;
            }
        };
        let pending = st.unwritten[&key].clone();
        st.writing = Some(key);
        drop(st);
        let block = &pending.block;
        let t = Instant::now();
        let path = block_path(&sh.dir, &key);
        let tmp = path.with_extension(TMP);
        let room = free_bytes(&sh.dir).is_none_or(|f| f >= sh.cfg.ssd_reserve);
        let staged = room.then(|| {
            let header = Header::new(&sh.domain, key, block);
            write_temp(&tmp, &header, &block.bytes)
        });
        let ns = t.elapsed().as_nanos() as u64;
        st = sh.lock();
        finish_write(&sh, &mut st, key, &pending, &path, staged, ns);
        sh.cv.notify_all();
    }
}

/// Publishes a staged write of `written` unless a newer generation replaced it (or it was superseded or dropped)
/// in flight; a skipped (`None`) or failed write leaves the block dirty with a backoff.
fn finish_write(
    sh: &Shared,
    st: &mut State,
    key: Key,
    written: &Pending,
    path: &Path,
    staged: Option<Result<u64>>,
    ns: u64,
) {
    let tmp = path.with_extension(TMP);
    st.writing = None;
    st.stats_dirty = true;
    if st.unwritten.get(&key).map(|p| p.generation) != Some(written.generation) {
        // Superseded, dropped, or replaced by a newer generation (still dirty): never publish these bytes.
        let _ = fs::remove_file(&tmp);
        return;
    }
    let published = staged.map(|res| {
        res.and_then(|len| {
            fs::rename(&tmp, path).with_context(|| format!("renaming {}", tmp.display()))?;
            Ok(len)
        })
    });
    match published {
        Some(Ok(len)) => {
            // The stamp includes touches that occurred during the write.
            let stamp = st.unwritten.remove(&key).map_or(written.stamp, |p| p.stamp);
            set_mtime(path, stamp);
            let on_disk = OnDisk {
                verified: Some(written.block.state_id),
                reopened: false,
            };
            st.ssd.insert(key, len, stamp, on_disk);
            st.writes += 1;
            st.write_bytes += len;
            st.write_ns += ns;
            st.ssd_evict(&sh.dir);
            st.drop_unheld_checkpoints(&key);
        }
        failed => {
            st.write_skips += 1;
            let failures = st.unwritten.get_mut(&key).map(|p| {
                p.failures += 1;
                p.retry_at = Some(Instant::now() + backoff(p.failures));
                p.failures
            });
            // Logged at a block's 1st, 2nd, 4th, 8th, ... failure: a write that keeps failing does not flood the log.
            let loud = failures.is_none_or(u32::is_power_of_two);
            let block = hex::encode(key);
            if let Some(Err(e)) = &failed {
                let _ = fs::remove_file(&tmp);
                if loud {
                    tracing::warn!(
                        ?failures,
                        "prefix store: writing block {block}: {e:#}; retrying"
                    );
                }
            } else if loud {
                tracing::warn!(
                    ?failures,
                    "prefix store: block {block} not written: under the free-disk reserve; retrying"
                );
            }
        }
    }
}

/// The janitor thread: registers the checkpoints of the files the index took, deletes those that belong to
/// another domain or are damaged (counted by reason), and temp files older than the store.
fn janitor(sh: Arc<Shared>, started: SystemTime, opened: Instant) {
    for path in shard_files(&sh.dir) {
        if sh.lock().stop {
            return;
        }
        if path.extension().is_some_and(|e| e == TMP) {
            let stale = fs::metadata(&path)
                .and_then(|m| m.modified())
                .is_ok_and(|t| t < started);
            if stale {
                let st = sh.lock();
                if key_of(&path.with_extension(BLK)) != st.writing {
                    let _ = fs::remove_file(&path);
                }
            }
            continue;
        }
        let Some(key) = key_of(&path) else { continue };
        match check_header(&path, &sh.domain, &key) {
            Ok(header) => {
                let mut st = sh.lock();
                // Do not index an obsolete header if the writer or a get has replaced it.
                if st
                    .ssd
                    .get(&key)
                    .is_some_and(|e| e.reopened && e.verified.is_none())
                {
                    st.checkpoints.register(key, header.segment);
                    st.startup.compatible += 1;
                }
            }
            Err(e) => {
                tracing::info!("prefix store: deleting {}: {e:#}", path.display());
                let mut st = sh.lock();
                // A writer may have published a replacement since the check above, or a get rejected it first.
                if st.ssd.contains(&key) && check_header(&path, &sh.domain, &key).is_err() {
                    st.invalid.count(&e);
                    st.ssd.remove(&key);
                    st.drop_unheld_checkpoints(&key);
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }
    let mut st = sh.lock();
    st.janitor_done = true;
    st.startup.index_ms = Some(opened.elapsed().as_secs_f64() * 1e3);
    st.stats_dirty = true;
    drop(st);
    sh.cv.notify_all();
}

/// The block store of one rank. See the module doc.
pub struct Store {
    sh: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

/// A handle that flushes the store from another thread (a signal or exit hook).
#[derive(Clone)]
pub struct Flusher(Arc<Shared>);

impl Flusher {
    /// Snapshot of tier occupancy and writer counters.
    pub fn stats(&self) -> Stats {
        self.0.stats()
    }

    /// Free bytes on the store volume.
    pub fn free_bytes(&self) -> Option<u64> {
        free_bytes(&self.0.dir)
    }

    /// [`Store::flush`].
    pub fn flush(&self, deadline: Instant) -> FlushOutcome {
        self.0.flush(deadline)
    }

    /// [`Store::write_stats`].
    pub fn write_stats(&self) -> Result<()> {
        self.0.write_stats()
    }
}

/// A block a [`Store::load`] returned: the generation, its tier, and whether it came from an SSD file an earlier
/// process wrote (found at open).
#[derive(Clone, Debug)]
pub struct Loaded {
    pub block: StoredBlock,
    pub tier: Tier,
    pub reopened: bool,
}

impl Store {
    /// Opens the store in `dir` (a [`Domain::dir`]): indexes the SSD tier from file names, sizes and mtimes,
    /// evicts it to its budget, and starts the writer and the janitor (with the SSD tier on).
    pub fn open(dir: &Path, domain: Domain, cfg: StoreConfig) -> Result<Store> {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let started = SystemTime::now();
        let opened = Instant::now();
        let mut st = State {
            clock: 0,
            checkpoints: Checkpoints::default(),
            mem: Lru::new(cfg.mem_budget),
            ssd: Lru::new(cfg.ssd_budget),
            unwritten: HashMap::new(),
            spill_budget: cfg.spill,
            writing: None,
            stats_dirty: true,
            stop: false,
            janitor_done: false,
            #[cfg(test)]
            paused: false,
            mem_hits: 0,
            ssd_hits: 0,
            misses: 0,
            writes: 0,
            write_ns: 0,
            write_skips: 0,
            inserts: 0,
            mem_evictions: 0,
            mem_evicted_bytes: 0,
            ssd_evictions: 0,
            ssd_evicted_bytes: 0,
            write_bytes: 0,
            spill_drops: 0,
            spill_dropped_bytes: 0,
            reopened_hits: 0,
            startup: Startup::default(),
            invalid: Invalid::default(),
            evicted: VecDeque::new(),
        };
        if cfg.ssd_budget > 0 {
            let reopened = OnDisk {
                verified: None,
                reopened: true,
            };
            for path in shard_files(dir) {
                let Some(key) = key_of(&path) else { continue };
                let Ok(meta) = fs::metadata(&path) else {
                    continue;
                };
                let stamp = nanos(meta.modified().unwrap_or(UNIX_EPOCH));
                st.clock = st.clock.max(stamp);
                st.ssd.insert(key, meta.len(), stamp, reopened);
            }
            st.ssd_evict(dir);
            st.startup.files = st.ssd.map.len() as u64;
            st.startup.bytes = st.ssd.bytes;
        }
        let sh = Arc::new(Shared {
            dir: dir.to_path_buf(),
            domain,
            cfg,
            state: Mutex::new(st),
            cv: Condvar::new(),
            stats_io: Mutex::new(()),
        });
        let mut threads = Vec::new();
        if sh.ssd_on() {
            let w = sh.clone();
            threads.push(
                std::thread::Builder::new()
                    .name("prefix-writer".into())
                    .spawn(move || writer(w))
                    .context("spawning the prefix writer")?,
            );
            let j = sh.clone();
            threads.push(
                std::thread::Builder::new()
                    .name("prefix-janitor".into())
                    .spawn(move || janitor(j, started, opened))
                    .context("spawning the prefix janitor")?,
            );
        } else {
            let mut st = sh.lock();
            st.janitor_done = true;
            st.startup.index_ms = Some(0.0);
        }
        Ok(Store { sh, threads })
    }

    pub fn dir(&self) -> &Path {
        &self.sh.dir
    }

    pub fn domain(&self) -> &Domain {
        &self.sh.domain
    }

    /// Waits until the janitor has checked every header found at open (so every reopened checkpoint can hit) or
    /// `deadline`; true when it has.
    pub fn wait_indexed(&self, deadline: Instant) -> bool {
        let mut st = self.sh.lock();
        loop {
            if st.janitor_done {
                return true;
            }
            let now = Instant::now();
            if now >= deadline || st.stop {
                return false;
            }
            st = self
                .sh
                .cv
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }

    /// Where `key` is: memory (a pending block counts as memory), SSD (indexed, not yet verified), or `None`.
    pub fn contains(&self, key: &Key) -> Option<Tier> {
        self.sh.lock().contains(key)
    }

    /// Resolves the longest checkpoint (keys in increasing token order) to an entry's terminal key and the
    /// number of tokens to keep. Includes exact endpoints and aliases. No file I/O; loading still verifies the
    /// generation and checksum. An SSD entry's checkpoints become visible as soon as its header is indexed.
    pub fn lookup_checkpoint(&self, keys: &[Key]) -> Option<(Key, u32)> {
        self.lookup_checkpoint_inner(keys, None)
    }

    /// As in `lookup_checkpoint`, restricted to a child of the already-validated chain.
    pub fn lookup_checkpoint_child(
        &self,
        keys: &[Key],
        index: u32,
        parent: StateId,
    ) -> Option<(Key, u32)> {
        self.lookup_checkpoint_inner(keys, Some((index, parent)))
    }

    fn lookup_checkpoint_inner(
        &self,
        keys: &[Key],
        child: Option<(u32, StateId)>,
    ) -> Option<(Key, u32)> {
        let st = self.sh.lock();
        let cp = &st.checkpoints;
        keys.iter().rev().find_map(|key| {
            let exact = cp.segments.get(key).map(|meta| (*key, meta.rows));
            let aliases = cp.aliases.get(key).into_iter().flatten().copied();
            exact
                .into_iter()
                .chain(aliases)
                .filter_map(|(entry, keep)| {
                    let meta = cp.segments.get(&entry)?;
                    if st.contains(&entry).is_none()
                        || child.is_some_and(|want| (meta.index, meta.parent_state_id) != want)
                    {
                        return None;
                    }
                    // The first two sort keys are rank-independent. If both tie, either entry
                    // has the same payload, lineage and retained length.
                    Some((meta.state_id, meta.rows, entry, keep))
                })
                .min()
                .map(|(_, _, entry, keep)| (entry, keep))
        })
    }

    /// Whether a missing key was recently evicted from either tier.
    pub fn recently_evicted(&self, key: &Key) -> bool {
        self.sh.lock().evicted.contains(key)
    }

    /// The block generation and the tier it came from ([`Store::load`]).
    pub fn get(&self, key: &Key) -> Option<(StoredBlock, Tier)> {
        self.load(key).map(|l| (l.block, l.tier))
    }

    /// The block generation, its tier and origin. An SSD block is checked in full, then promoted to memory; a bad
    /// file is deleted (counted by reason) and is a miss. Recency is left to [`Store::touch_chain`].
    pub fn load(&self, key: &Key) -> Option<Loaded> {
        let reopened = {
            let mut st = self.sh.lock();
            st.stats_dirty = true;
            if let Some(b) = st.mem.get(key).cloned() {
                st.mem_hits += 1;
                return Some(Loaded {
                    block: b,
                    tier: Tier::Memory,
                    reopened: false,
                });
            }
            if let Some(p) = st.unwritten.get(key).cloned() {
                let b = p.block;
                st.mem_insert(*key, b.clone(), p.stamp);
                st.mem_hits += 1;
                return Some(Loaded {
                    block: b,
                    tier: Tier::Memory,
                    reopened: false,
                });
            }
            let Some(entry) = st.ssd.get(key) else {
                st.misses += 1;
                return None;
            };
            entry.reopened
        };
        let path = block_path(&self.sh.dir, key);
        let res = read_file(&path, &self.sh.domain, key);
        let mut st = self.sh.lock();
        match res {
            Ok(b) => {
                st.ssd_hits += 1;
                if reopened {
                    st.reopened_hits += 1;
                }
                if let Some(s) = st.ssd.stamp(key) {
                    st.checkpoints.register(*key, b.meta());
                    st.ssd.map.get_mut(key).unwrap().2.verified = Some(b.state_id);
                    st.mem_insert(*key, b.clone(), s);
                }
                Some(Loaded {
                    block: b,
                    tier: Tier::Ssd,
                    reopened,
                })
            }
            Err(e) => {
                tracing::warn!("prefix store: rejecting {}: {e:#}", path.display());
                if self.sh.domain.rank == 0 {
                    let mut request_id = String::new();
                    leo_obs::request::with_current(|r| request_id.clone_from(&r.request_id));
                    leo_obs::rows::push(leo_obs::rows::CacheEventRow {
                        kind: "reject".into(),
                        reason: "invalid_file".into(),
                        request_id,
                        blocks: 1,
                        ..Default::default()
                    });
                }
                st.invalid.count(&e);
                st.ssd.remove(key);
                st.drop_unheld_checkpoints(key);
                let _ = fs::remove_file(&path);
                st.misses += 1;
                None
            }
        }
    }

    /// Stores a block generation and returns its state ID and whether it was new. The same token key can
    /// hold a different generation after replay from a different prefix boundary.
    pub fn put(
        &self,
        key: Key,
        index: u32,
        parent_state_id: StateId,
        bytes: Arc<[u8]>,
    ) -> (StateId, bool) {
        self.put_segment(
            key,
            index,
            parent_state_id,
            self.sh.domain.block,
            &[],
            bytes,
        )
    }

    /// Stores a segment at its terminal key. `rows` counts tokens, and `aliases` are all the strictly earlier
    /// unit checkpoints within this segment, in increasing token order. The same generation already held (in
    /// memory, dirty, or on SSD with its header or file checked) is not stored or written again.
    pub fn put_segment(
        &self,
        key: Key,
        index: u32,
        parent_state_id: StateId,
        rows: u32,
        aliases: &[Key],
        bytes: Arc<[u8]>,
    ) -> (StateId, bool) {
        assert!(
            valid_segment(self.sh.domain.block, rows, aliases.len()),
            "invalid segment length or alias count"
        );
        assert!(distinct_aliases(&key, aliases), "duplicate checkpoint");
        let block = StoredBlock::new(index, parent_state_id, rows, aliases, bytes);
        let id = block.state_id;
        let meta = block.meta();
        let mut st = self.sh.lock();
        // The registered meta (state ID included) is that of the held generation.
        if st.contains(&key).is_some() && st.checkpoints.segments.get(&key) == Some(&meta) {
            return (id, false);
        }
        st.inserts += 1;
        st.stats_dirty = true;
        let stamp = st.next_stamp();
        // Never fall back to an older generation once the new one occupies the key.
        if st.ssd.remove(&key).is_some() {
            let _ = fs::remove_file(block_path(&self.sh.dir, &key));
        }
        if self.sh.ssd_on() {
            st.unwritten.insert(
                key,
                Pending {
                    block: block.clone(),
                    generation: stamp,
                    stamp,
                    failures: 0,
                    retry_at: None,
                },
            );
        }
        st.checkpoints.register(key, meta);
        st.mem_insert(key, block, stamp);
        self.sh.cv.notify_all();
        (id, true)
    }

    /// Removes shorter endpoint entries covered by a held segment of the same lineage. Divergent segments
    /// (including segments that merely share an alias) are not removed.
    pub fn supersede(&self, cover: &Key, keys: &[Key]) {
        let mut st = self.sh.lock();
        let Some(meta) = st.checkpoints.segments.get(cover).cloned() else {
            return;
        };
        if st.contains(cover).is_none() {
            return;
        }
        for key in keys {
            let covered = st.checkpoints.aliases.get(key).and_then(|list| {
                list.iter()
                    .find_map(|(entry, keep)| (entry == cover).then_some(*keep))
            });
            if !st.checkpoints.segments.get(key).is_some_and(|old| {
                covered == Some(old.rows)
                    && old.index == meta.index
                    && old.parent_state_id == meta.parent_state_id
            }) {
                continue;
            }
            st.mem.remove(key);
            st.unwritten.remove(key);
            if st.ssd.remove(key).is_some() {
                let _ = fs::remove_file(block_path(&self.sh.dir, key));
            }
            st.checkpoints.remove(key);
            st.stats_dirty = true;
        }
        self.sh.cv.notify_all();
    }

    /// Marks a chain (head first) as just used, stamping it from its tail to its head so the head is the most
    /// recent and eviction trims the tail first. SSD blocks get the stamp as their mtime now, pending blocks when
    /// written.
    pub fn touch_chain(&self, keys: &[Key]) {
        let mut files = Vec::new();
        {
            let mut st = self.sh.lock();
            for k in keys.iter().rev() {
                let s = st.next_stamp();
                st.mem.touch(k, s);
                if let Some(p) = st.unwritten.get_mut(k) {
                    p.stamp = s;
                }
                if st.ssd.touch(k, s) {
                    files.push((block_path(&self.sh.dir, k), s));
                }
            }
        }
        for (path, s) in files {
            set_mtime(&path, s);
        }
    }

    /// Writes every dirty block to SSD (each tried once more, backoff or not), waiting until `deadline`.
    pub fn flush(&self, deadline: Instant) -> FlushOutcome {
        self.sh.flush(deadline)
    }

    /// A handle for flushing from another thread.
    pub fn flusher(&self) -> Flusher {
        Flusher(self.sh.clone())
    }

    pub fn stats(&self) -> Stats {
        self.sh.stats()
    }

    /// Writes [`Stats`] to `<dir>/stats.json` (through a temp file and a rename).
    pub fn write_stats(&self) -> Result<()> {
        self.sh.write_stats()
    }

    /// Has `stats.json` refreshed off this thread: by the writer when it is next idle (with the SSD tier on), else
    /// here.
    pub fn publish_stats(&self) -> Result<()> {
        if self.threads.is_empty() {
            return self.write_stats();
        }
        self.sh.lock().stats_dirty = true;
        self.sh.cv.notify_all();
        Ok(())
    }

    /// Stops (true) or resumes the writer taking new blocks, for tests that need a backlog.
    #[cfg(test)]
    pub(crate) fn pause_writer(&self, paused: bool) {
        self.sh.lock().paused = paused;
        self.sh.cv.notify_all();
    }

    #[cfg(test)]
    fn wait_janitor(&self) {
        assert!(self.wait_indexed(Instant::now() + Duration::from_secs(10)));
    }
}

impl Drop for Store {
    /// Stops the threads without flushing (pending blocks are dropped; call [`Store::flush`] first).
    fn drop(&mut self) {
        self.sh.lock().stop = true;
        self.sh.cv.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::keys::{ROOT_STATE_ID, chain_keys};
    use super::*;

    /// A temp directory removed on drop.
    struct TestDir(PathBuf);

    impl TestDir {
        fn new(name: &str) -> Self {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let p =
                std::env::temp_dir().join(format!("leo-prefix-{}-{n}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            TestDir(p)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn full_header(d: &Domain, key: Key, index: u32, parent: StateId) -> Header {
        Header::new(
            d,
            key,
            &StoredBlock::new(index, parent, d.block, &[], payload(0)),
        )
    }
    const PAYLOAD: usize = 100;
    const FILE: u64 = (HEADER_LEN + PAYLOAD + SUM_LEN) as u64;

    fn put(s: &Store, key: Key, index: u32, bytes: Arc<[u8]>) {
        assert!(s.put(key, index, ROOT_STATE_ID, bytes).1);
    }

    /// A put of a generation the store already holds: nothing new.
    fn put_same(s: &Store, key: Key, index: u32, bytes: Arc<[u8]>) {
        assert!(!s.put(key, index, ROOT_STATE_ID, bytes).1);
    }

    /// Waits (on the store's condvar, without forcing anything) until the writer has drained every dirty block.
    fn wait_drained(s: &Store) -> bool {
        let deadline = far();
        let mut st = s.sh.lock();
        while !(st.unwritten.is_empty() && st.writing.is_none()) {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            st = s.sh.cv.wait_timeout(st, deadline - now).unwrap().0;
        }
        true
    }

    fn get(s: &Store, key: &Key) -> Option<(Arc<[u8]>, Tier)> {
        s.get(key).map(|(b, tier)| (b.bytes, tier))
    }

    fn write_file(path: &Path, header: &Header, bytes: &[u8]) -> Result<()> {
        let tmp = path.with_extension(TMP);
        write_temp(&tmp, header, bytes)?;
        fs::rename(tmp, path)?;
        Ok(())
    }

    fn domain() -> Domain {
        Domain {
            layout_sha: [1; 32],
            config_sha: [2; 32],
            build_id: [3; 32],
            block: 4,
            rank: 1,
            size: 2,
        }
    }

    fn keys(n: usize, seed: u32) -> Vec<Key> {
        let ctx: Vec<u32> = (0..n as u32 * 4).map(|t| t + seed * 1000).collect();
        chain_keys(&domain(), &ctx)
    }

    fn payload(seed: u8) -> Arc<[u8]> {
        (0..PAYLOAD)
            .map(|i| (i as u8).wrapping_mul(7) ^ seed)
            .collect()
    }

    fn cfg(mem: u64, ssd: u64) -> StoreConfig {
        StoreConfig {
            ssd_reserve: 0,
            ..StoreConfig::new(mem, ssd)
        }
    }

    fn open(dir: &TestDir, cfg: StoreConfig) -> Store {
        let s = Store::open(&dir.0, domain(), cfg).unwrap();
        s.wait_janitor();
        s
    }

    fn far() -> Instant {
        Instant::now() + Duration::from_secs(10)
    }

    fn segment_domain() -> Domain {
        Domain {
            block: 4 * UNIT,
            ..domain()
        }
    }

    fn open_segments(dir: &TestDir, cfg: StoreConfig) -> Store {
        let s = Store::open(&dir.0, segment_domain(), cfg).unwrap();
        s.wait_janitor();
        s
    }

    #[test]
    fn checkpoints_survive_promotion_and_restart_but_not_corruption() {
        let dir = TestDir::new("checkpoints");
        let k = [[1; 32], [2; 32], [3; 32], [4; 32]];
        let (aliases, end) = k[..3].split_at(2);
        let end = end[0];
        let config = cfg(0, 1 << 20);
        let s = open_segments(&dir, config.clone());
        let (id, inserted) = s.put_segment(end, 0, ROOT_STATE_ID, 3 * UNIT, aliases, payload(0));
        assert!(inserted);
        assert_eq!(s.lookup_checkpoint(&k), Some((end, 3 * UNIT)));
        assert_eq!(s.lookup_checkpoint(&k[..2]), Some((end, 2 * UNIT)));
        assert!(s.flush(far()).drained);
        assert_eq!(s.stats().ssd.bytes, FILE + 64);
        drop(s);
        let s = open_segments(&dir, config);
        assert_eq!(s.lookup_checkpoint(&k[..2]), Some((end, 2 * UNIT)));
        assert_eq!(s.lookup_checkpoint(&[end]), Some((end, 3 * UNIT)));
        let (b, tier) = s.get(&end).unwrap();
        assert_eq!((b.rows, b.state_id, tier), (3 * UNIT, id, Tier::Ssd));
        assert!(b.matches_checkpoint(&end, &k[1], 2 * UNIT));
        assert!(b.matches_checkpoint(&end, &end, 3 * UNIT));
        assert!(!b.matches_checkpoint(&end, &k[0], 2 * UNIT));

        // The restore must never use a corrupted entry even if the header was indexed first.
        let path = block_path(&dir.0, &end);
        let mut data = fs::read(&path).unwrap();
        data[HEADER_LEN] ^= 0x80;
        fs::write(&path, data).unwrap();
        assert!(s.get(&end).is_none());
        assert!(s.lookup_checkpoint(&k).is_none());
        assert!(!path.exists());
    }

    #[test]
    fn competing_aliases_choose_by_generation_and_survive_one_entry_eviction() {
        let dir = TestDir::new("branches");
        let s = open_segments(&dir, cfg(2 * PAYLOAD as u64, 0));
        let (common, a, b, c) = ([1; 32], [2; 32], [3; 32], [4; 32]);
        let parent_b = [7; 32];
        let (id_a, _) = s.put_segment(a, 1, ROOT_STATE_ID, 2 * UNIT, &[common], payload(1));
        let (id_b, _) = s.put_segment(b, 1, parent_b, 2 * UNIT, &[common], payload(2));
        let (first, second) = if id_a < id_b { (a, b) } else { (b, a) };
        assert_eq!(s.lookup_checkpoint(&[common]), Some((first, UNIT)));
        assert_eq!(
            s.lookup_checkpoint_child(&[common], 1, parent_b),
            Some((b, UNIT))
        );
        assert_eq!(s.lookup_checkpoint_child(&[common], 0, parent_b), None);
        s.touch_chain(&[second]); // first is now the eviction victim, independent of its insertion order.
        put(&s, c, 0, payload(3));
        assert_eq!(s.contains(&first), None);
        assert_eq!(s.lookup_checkpoint(&[common]), Some((second, UNIT)));
        assert_eq!(s.lookup_checkpoint(&[first]), None);
        put(&s, [5; 32], 0, payload(4));
        assert_eq!(s.lookup_checkpoint(&[common]), None);
        assert!(s.sh.lock().checkpoints.aliases.is_empty());
    }

    #[test]
    fn supersede_keeps_a_cover_and_does_not_publish_an_old_in_flight_tail() {
        let dir = TestDir::new("supersede");
        let config = cfg(1 << 20, 1 << 20);
        let s = open_segments(&dir, config.clone());
        let (a, b, c, other) = ([1; 32], [2; 32], [3; 32], [4; 32]);
        s.put_segment(a, 1, ROOT_STATE_ID, UNIT, &[], payload(1));
        s.put_segment(b, 1, [5; 32], 2 * UNIT, &[a], payload(2));
        s.put_segment(other, 1, ROOT_STATE_ID, 2 * UNIT, &[a], payload(3));
        assert!(s.flush(far()).drained);
        // The writer stays paused: this test plays its part after it has taken the new generation of `a`.
        s.pause_writer(true);
        s.put_segment(a, 1, ROOT_STATE_ID, UNIT, &[], payload(4));
        let pending = {
            let mut st = s.sh.lock();
            st.writing = Some(a);
            st.unwritten[&a].clone()
        };
        let path = block_path(&dir.0, &a);
        let staged = write_temp(
            &path.with_extension(TMP),
            &Header::new(&segment_domain(), a, &pending.block),
            &pending.block.bytes,
        );
        s.put_segment(c, 1, ROOT_STATE_ID, 3 * UNIT, &[a, b], payload(5));
        s.supersede(&c, &[a, b, other]);
        assert_eq!(s.contains(&a), None);
        assert!(s.contains(&b).is_some(), "another lineage");
        assert!(s.contains(&other).is_some(), "another branch");
        {
            let mut st = s.sh.lock();
            finish_write(&s.sh, &mut st, a, &pending, &path, Some(staged), 0);
            assert!(!path.exists());
            assert!(!path.with_extension(TMP).exists());
        }
        s.pause_writer(false);
        assert!(s.flush(far()).drained);
        drop(s);
        let s = open_segments(&dir, config);
        assert_eq!(s.contains(&a), None);
        assert_eq!(
            s.lookup_checkpoint_child(&[b], 1, ROOT_STATE_ID),
            Some((c, 2 * UNIT))
        );
        assert_eq!(s.stats().ssd.blocks, 3);
    }
    #[test]
    fn header_round_trips() {
        let d = segment_domain();
        let key = [9; 32];
        let block = StoredBlock::new(3, [8; 32], UNIT * 3, &[[1; 32], [2; 32]], payload(0));
        let h = Header::new(&d, key, &block);
        let encoded = h.encode();
        assert_eq!(Header::read(encoded.as_slice(), &d, &key).unwrap(), h);
        assert!(Header::read(&encoded[..encoded.len() - 1], &d, &key).is_err());
        let mut bad = encoded;
        bad[..8].fill(0);
        assert!(Header::read(bad.as_slice(), &d, &key).is_err());
        let mut bad = h.encode();
        bad[HEADER_LEN - 4..HEADER_LEN].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(
            Header::read(bad.as_slice(), &d, &key)
                .unwrap_err()
                .to_string()
                .contains("alias count")
        );
    }

    #[test]
    fn v2_file_is_rejected_and_cleaned_up() {
        let dir = TestDir::new("v2");
        let key = keys(1, 0)[0];
        let path = block_path(&dir.0, &key);
        let mut header = full_header(&domain(), key, 0, ROOT_STATE_ID);
        header.format = 2;
        let mut file = header.encode();
        file.truncate(HEADER_V2_LEN);
        file.extend_from_slice(&payload(0));
        file.extend_from_slice(&Sha256::digest(&file));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, &file).unwrap();

        let err = read_file(&path, &domain(), &key).unwrap_err();
        assert!(err.to_string().contains("format 2"), "{err:#}");
        let s = open(&dir, cfg(1 << 20, 1 << 20));
        assert_eq!(s.contains(&key), None);
        assert!(!path.exists());
        assert_eq!(
            s.stats().invalid,
            Invalid {
                format: 1,
                ..Invalid::default()
            }
        );
    }

    #[test]
    fn replacing_a_block_in_flight_keeps_the_new_generation_pending() {
        let dir = TestDir::new("replacement");
        let s = open(&dir, cfg(1 << 20, 1 << 20));
        s.pause_writer(true);
        let key = keys(1, 0)[0];
        let path = block_path(&dir.0, &key);
        let parent = [1; 32];
        let old = payload(0);
        let (old_id, _) = s.put(key, 1, ROOT_STATE_ID, old.clone());
        // Pause the single writer after it has taken the old generation, with a complete but unpublished file.
        let pending = {
            let mut st = s.sh.lock();
            st.writing = Some(key);
            st.unwritten[&key].clone()
        };
        let header = Header::new(&domain(), key, &pending.block);
        let staged = write_temp(&path.with_extension(TMP), &header, &old);
        let new = payload(1);
        let (new_id, inserted) = s.put(key, 1, parent, new.clone());
        assert!(inserted);
        assert_ne!(old_id, new_id);
        {
            let mut st = s.sh.lock();
            finish_write(&s.sh, &mut st, key, &pending, &path, Some(staged), 0);
            assert!(!path.exists(), "superseded bytes must not be published");
            assert_eq!(st.unwritten[&key].block.state_id, new_id);
            assert_eq!(
                st.next_write(Instant::now()),
                Ok(key),
                "the new generation is next"
            );
        }
        s.pause_writer(false);
        assert!(s.flush(far()).drained);
        let block = read_file(&path, &domain(), &key).unwrap();
        assert_eq!(block.bytes, new);
        assert_eq!(block.parent_state_id, parent);
        assert_eq!(block.state_id, new_id);
        assert_eq!(s.put(key, 1, parent, new), (new_id, false));
    }

    #[test]
    fn put_get_restart_get_from_ssd() {
        let dir = TestDir::new("restart");
        let ks = keys(3, 0);
        {
            let s = open(&dir, cfg(1 << 20, 1 << 20));
            for (i, k) in ks.iter().enumerate() {
                put(&s, *k, i as u32, payload(i as u8));
            }
            s.touch_chain(&ks);
            for (i, k) in ks.iter().enumerate() {
                assert_eq!(get(&s, k), Some((payload(i as u8), Tier::Memory)));
            }
            assert!(s.flush(far()).drained);
            let st = s.stats();
            assert_eq!((st.ssd.blocks, st.ssd.bytes, st.writes), (3, 3 * FILE, 3));
            assert_eq!(st.write_bytes, 3 * FILE);
            assert_eq!(st.inserts, 3);
            assert_eq!((st.memory.blocks, st.memory.hits, st.pending), (3, 3, 0));
            assert!(st.write_ms > 0.0);
        }
        for k in &ks {
            assert!(block_path(&dir.0, k).is_file());
        }
        let s = open(&dir, cfg(1 << 20, 1 << 20));
        assert_eq!(s.stats().ssd.blocks, 3, "the restart indexed the files");
        assert_eq!(s.contains(&ks[1]), Some(Tier::Ssd));
        let l = s.load(&ks[1]).unwrap();
        assert_eq!(
            (l.block.bytes, l.tier, l.reopened),
            (payload(1), Tier::Ssd, true)
        );
        assert_eq!(s.contains(&ks[1]), Some(Tier::Memory), "promoted");
        assert_eq!(get(&s, &ks[1]), Some((payload(1), Tier::Memory)));
        assert_eq!(get(&s, &keys(1, 9)[0]), None);
        let st = s.stats();
        assert_eq!((st.ssd.hits, st.memory.hits, st.misses), (1, 1, 1));
        assert_eq!((st.reopened_blocks, st.reopened_hits), (3, 1));
        assert_eq!((st.startup.files, st.startup.bytes), (3, 3 * FILE));
        assert_eq!(st.startup.compatible, 3);
        assert!(st.startup.index_ms.is_some());
        assert_eq!(st.invalid.total(), 0);
        // Putting a reopened generation again writes nothing; a new generation is no longer a reopened file.
        put_same(&s, ks[0], 0, payload(0));
        assert!(s.put(ks[2], 2, ROOT_STATE_ID, payload(7)).1);
        assert!(s.flush(far()).drained);
        let st = s.stats();
        assert_eq!((st.writes, st.reopened_blocks), (1, 2));
        let l = s.load(&ks[0]).unwrap();
        assert_eq!((l.tier, l.reopened), (Tier::Ssd, true));
    }

    #[test]
    fn memory_budget_evicts_lru_and_spills_to_ssd() {
        let dir = TestDir::new("mem");
        let s = open(&dir, cfg(2 * PAYLOAD as u64, 1 << 20));
        s.pause_writer(true);
        let ks = keys(3, 0);
        put(&s, ks[0], 0, payload(0));
        put(&s, ks[1], 1, payload(1));
        s.touch_chain(&ks[..1]); // ks[0] is now newer than ks[1]
        put(&s, ks[2], 2, payload(2));
        let st = s.stats();
        assert_eq!((st.memory.blocks, st.memory.bytes), (2, 2 * PAYLOAD as u64));
        assert_eq!(
            (st.pending, st.spilled, st.spilled_bytes),
            (3, 1, PAYLOAD as u64)
        );
        // ks[1] left memory before it was written: the writer takes it first.
        assert_eq!(s.sh.lock().next_write(Instant::now()), Ok(ks[1]));
        assert_eq!(get(&s, &ks[1]), Some((payload(1), Tier::Memory)), "dirty");
        s.pause_writer(false);
        assert!(wait_drained(&s));
        for k in &ks {
            assert!(block_path(&dir.0, k).is_file(), "written without a flush");
        }
        assert_eq!(s.stats().writes, 3);

        // Without the SSD tier, an evicted block is gone.
        let dir2 = TestDir::new("mem-only");
        let s = open(&dir2, cfg(2 * PAYLOAD as u64, 0));
        for (i, k) in ks.iter().enumerate() {
            put(&s, *k, i as u32, payload(i as u8));
        }
        assert_eq!(s.contains(&ks[0]), None);
        assert!(s.recently_evicted(&ks[0]));
        assert!(!s.recently_evicted(&keys(1, 99)[0]));
        let stats = s.stats();
        assert_eq!(
            (stats.inserts, stats.mem_evictions, stats.mem_evicted_bytes),
            (3, 1, PAYLOAD as u64)
        );
        assert_eq!(get(&s, &ks[2]), Some((payload(2), Tier::Memory)));
        assert!(s.flush(far()).drained);
        assert!(shard_files(&dir2.0).is_empty());
    }

    #[test]
    fn ssd_budget_evicts_oldest_chain_tails_first() {
        let dir = TestDir::new("ssd");
        let a = keys(2, 0);
        let b = keys(2, 1);
        {
            let s = open(&dir, cfg(0, 3 * FILE));
            for (i, k) in a.iter().enumerate() {
                put(&s, *k, i as u32, payload(i as u8));
            }
            assert!(s.flush(far()).drained);
            s.touch_chain(&a);
            for (i, k) in b.iter().enumerate() {
                put(&s, *k, i as u32, payload(10 + i as u8));
            }
            assert!(s.flush(far()).drained);
            s.touch_chain(&b);
            assert_eq!(s.contains(&a[1]), None, "the older chain's tail went first");
            assert!(!block_path(&dir.0, &a[1]).exists());
            assert_eq!(s.contains(&a[0]), Some(Tier::Ssd));
            let st = s.stats();
            assert_eq!((st.ssd.blocks, st.ssd.bytes), (3, 3 * FILE));
            assert_eq!((st.ssd_evictions, st.ssd_evicted_bytes), (1, FILE));
        }
        // The order survives a restart (mtimes): the next write evicts a[0], the oldest.
        let s = open(&dir, cfg(0, 3 * FILE));
        let c = keys(1, 2);
        put(&s, c[0], 0, payload(20));
        assert!(s.flush(far()).drained);
        assert_eq!(s.contains(&a[0]), None);
        assert!(!block_path(&dir.0, &a[0]).exists());
        for k in [b[0], b[1], c[0]] {
            assert_eq!(s.contains(&k), Some(Tier::Ssd));
        }
        // A smaller budget at open evicts down to it, oldest first.
        drop(s);
        let s = open(&dir, cfg(0, FILE));
        assert_eq!(s.stats().ssd.blocks, 1);
        assert_eq!(s.contains(&c[0]), Some(Tier::Ssd));
    }

    /// The order `BlockCache::insert` uses: put a chain, touch it, and let the writer write it later. The chain's
    /// head must stay the most recent on SSD, in process and after a restart, with the memory tier on or off.
    #[test]
    fn put_touch_then_write_keeps_the_chain_head_recent() {
        for mem in [1 << 20, 0] {
            let dir = TestDir::new(&format!("order-{mem}"));
            let ks = keys(3, 0);
            let c = keys(1, 1)[0];
            {
                let s = open(&dir, cfg(mem, 3 * FILE));
                for (i, k) in ks.iter().enumerate() {
                    put(&s, *k, i as u32, payload(i as u8));
                }
                s.touch_chain(&ks);
                assert!(s.flush(far()).drained);
                put(&s, c, 0, payload(9));
                assert!(s.flush(far()).drained);
                // (With the memory tier on, ks[2] stays in memory; only its file goes.)
                assert!(
                    !block_path(&dir.0, &ks[2]).exists(),
                    "mem {mem}: the tail goes first"
                );
                assert_eq!(s.stats().ssd.blocks, 3, "mem {mem}");
                for k in [ks[0], ks[1], c] {
                    assert!(block_path(&dir.0, &k).is_file(), "mem {mem}");
                }
            }
            // Reopen with room for 2: of ks[0], ks[1] and c, the chain's tail ks[1] is the oldest.
            let s = open(&dir, cfg(mem, 2 * FILE));
            assert_eq!(
                s.contains(&ks[1]),
                None,
                "mem {mem}: the chain's tail goes first"
            );
            assert_eq!(s.contains(&ks[0]), Some(Tier::Ssd), "mem {mem}");
            assert_eq!(s.contains(&c), Some(Tier::Ssd), "mem {mem}");
        }
    }

    /// A restart with a tight budget, nothing else written: tail evicted, head kept.
    #[test]
    fn put_touch_flush_reopen_keeps_the_head() {
        for mem in [1 << 20, 0] {
            let dir = TestDir::new(&format!("reopen-{mem}"));
            let ks = keys(3, 0);
            {
                let s = open(&dir, cfg(mem, 1 << 20));
                for (i, k) in ks.iter().enumerate() {
                    put(&s, *k, i as u32, payload(i as u8));
                }
                s.touch_chain(&ks);
                assert!(s.flush(far()).drained);
            }
            let s = open(&dir, cfg(mem, 2 * FILE));
            assert_eq!(s.contains(&ks[2]), None, "mem {mem}");
            assert!(!block_path(&dir.0, &ks[2]).exists(), "mem {mem}");
            assert_eq!(s.contains(&ks[0]), Some(Tier::Ssd), "mem {mem}");
            assert_eq!(s.contains(&ks[1]), Some(Tier::Ssd), "mem {mem}");
        }
    }

    #[test]
    fn an_overflowing_payload_length_is_rejected() {
        let dir = TestDir::new("overflow");
        let k = keys(1, 0)[0];
        let path = block_path(&dir.0, &k);
        let mut h = full_header(&domain(), k, 0, ROOT_STATE_ID);
        write_file(&path, &h, &payload(0)).unwrap();
        h.len = u64::MAX - 10;
        let mut data = fs::read(&path).unwrap();
        data[..HEADER_LEN].copy_from_slice(&h.encode());
        fs::write(&path, &data).unwrap();
        assert!(check_header(&path, &domain(), &k).is_err());
        assert!(read_file(&path, &domain(), &k).is_err());
    }

    #[test]
    fn corrupted_payload_is_rejected_and_deleted() {
        let dir = TestDir::new("corrupt");
        let ks = keys(2, 0);
        {
            let s = open(&dir, cfg(1 << 20, 1 << 20));
            put(&s, ks[0], 0, payload(0));
            put(&s, ks[1], 1, payload(1));
            assert!(s.flush(far()).drained);
        }
        let path = block_path(&dir.0, &ks[0]);
        let mut data = fs::read(&path).unwrap();
        data[HEADER_LEN + 5] ^= 0x10;
        fs::write(&path, &data).unwrap();
        let s = open(&dir, cfg(1 << 20, 1 << 20));
        assert_eq!(
            s.contains(&ks[0]),
            Some(Tier::Ssd),
            "the janitor reads headers only"
        );
        assert_eq!(get(&s, &ks[0]), None);
        assert!(!path.exists());
        assert_eq!(s.contains(&ks[0]), None);
        assert_eq!(get(&s, &ks[1]), Some((payload(1), Tier::Ssd)));
        assert_eq!(s.stats().misses, 1);
        assert_eq!(
            s.stats().invalid,
            Invalid {
                damaged: 1,
                ..Invalid::default()
            }
        );
    }

    #[test]
    fn foreign_headers_are_rejected_and_the_janitor_deletes_them() {
        let dir = TestDir::new("foreign");
        let d = domain();
        type Variant = (&'static str, fn(&mut Header));
        let variants: Vec<Variant> = vec![
            ("format", |h| h.format += 1),
            ("layout", |h| h.layout_sha[0] ^= 1),
            ("config", |h| h.config_sha[0] ^= 1),
            ("build", |h| h.build_id[0] ^= 1),
            ("rank", |h| h.rank = 0),
            ("size", |h| h.size = 4),
            ("block", |h| h.block = 8),
            ("key", |h| h.key[31] ^= 1),
        ];
        let ks = keys(variants.len() + 1, 0);
        let mut files = Vec::new();
        for ((name, f), k) in variants.iter().zip(&ks) {
            let mut h = full_header(&d, *k, 0, ROOT_STATE_ID);
            f(&mut h);
            let p = block_path(&dir.0, k);
            write_file(&p, &h, &payload(0)).unwrap();
            files.push((*name, *k, p));
        }
        let good = *ks.last().unwrap();
        write_file(
            &block_path(&dir.0, &good),
            &full_header(&d, good, 0, ROOT_STATE_ID),
            &payload(0),
        )
        .unwrap();

        // Before the janitor runs, a get rejects a foreign file and deletes it.
        let s = Store::open(&dir.0, d.clone(), cfg(1 << 20, 1 << 20)).unwrap();
        let (_, k0, p0) = &files[0];
        if s.contains(k0).is_some() {
            assert_eq!(get(&s, k0), None);
        }
        s.wait_janitor();
        assert!(!p0.exists());
        for (name, k, p) in &files {
            assert!(!p.exists(), "{name}: not deleted");
            assert_eq!(s.contains(k), None, "{name}: still indexed");
        }
        assert_eq!(get(&s, &good), Some((payload(0), Tier::Ssd)));
        assert_eq!(s.stats().ssd.blocks, 1);
        // Counted once each, whether the get or the janitor deleted the first.
        assert_eq!(
            s.stats().invalid,
            Invalid {
                build: 1,
                config: 1,
                layout: 1,
                format: 1,
                position: 3,
                damaged: 1,
            }
        );
        assert_eq!(s.stats().startup.compatible, 1);
    }

    #[test]
    fn truncated_and_temp_files_are_ignored() {
        let dir = TestDir::new("trunc");
        let ks = keys(3, 0);
        {
            let s = open(&dir, cfg(1 << 20, 1 << 20));
            for (i, k) in ks.iter().enumerate() {
                put(&s, *k, i as u32, payload(i as u8));
            }
            assert!(s.flush(far()).drained);
        }
        // ks[0] cut in its payload, ks[1] in its header.
        for (k, len) in [(ks[0], FILE / 2), (ks[1], 10)] {
            let f = File::options()
                .write(true)
                .open(block_path(&dir.0, &k))
                .unwrap();
            f.set_len(len).unwrap();
        }
        // A stale temp file, a stray name, and a block in the wrong shard.
        let tmp = block_path(&dir.0, &ks[2]).with_extension(TMP);
        fs::write(&tmp, b"partial").unwrap();
        File::options()
            .write(true)
            .open(&tmp)
            .unwrap()
            .set_modified(UNIX_EPOCH + Duration::from_secs(1))
            .unwrap();
        let stray = dir.0.join("00").join("notes.blk");
        fs::create_dir_all(stray.parent().unwrap()).unwrap();
        fs::write(&stray, b"x").unwrap();
        let s = open(&dir, cfg(1 << 20, 1 << 20));
        assert_eq!(s.contains(&ks[0]), None);
        assert_eq!(s.contains(&ks[1]), None);
        assert!(!block_path(&dir.0, &ks[0]).exists());
        assert!(!tmp.exists(), "a stale temp file is deleted");
        assert!(stray.exists(), "other files are left alone");
        assert_eq!(s.stats().ssd.blocks, 1);
        assert_eq!(s.stats().invalid.damaged, 2);
        assert_eq!(get(&s, &ks[2]), Some((payload(2), Tier::Ssd)));
    }

    #[test]
    fn the_writer_drains_sustained_backlogs_on_its_own_without_duplicates() {
        let dir = TestDir::new("backlog");
        let s = open(&dir, cfg(1 << 20, 1 << 20));
        // More blocks per round than the writer queue of earlier builds held (64).
        const N: usize = 80;
        let first = keys(N, 0);
        let second = keys(N, 1);
        // Twice: a backlog builds while the writer is held, then drains with no further put, eviction or flush.
        for (round, batch) in [&first, &second].into_iter().enumerate() {
            s.pause_writer(true);
            for (i, k) in batch.iter().enumerate() {
                put(&s, *k, i as u32, payload(i as u8 + 10 * round as u8));
            }
            // The first batch again: already on SSD, so neither dirty nor written twice.
            for (i, k) in first.iter().enumerate().filter(|_| round == 1) {
                put_same(&s, *k, i as u32, payload(i as u8));
            }
            let st = s.stats();
            assert_eq!(
                (st.pending, st.pending_bytes),
                (N as u64, (N * PAYLOAD) as u64)
            );
            assert_eq!(st.writes, (N * round) as u64);
            s.pause_writer(false);
            assert!(wait_drained(&s), "round {round}");
        }
        let st = s.stats();
        let n = 2 * N as u64;
        assert_eq!((st.pending, st.writes, st.ssd.blocks), (0, n, n));
        assert_eq!(
            (st.write_skips, st.spill_drops, st.mem_evictions),
            (0, 0, 0)
        );
        for k in first.iter().chain(&second) {
            assert!(block_path(&dir.0, k).is_file());
        }
        // An idle writer refreshes stats.json without being asked.
        let deadline = far();
        let on_disk = || -> Option<Stats> {
            serde_json::from_str(&fs::read_to_string(dir.0.join(STATS)).ok()?).ok()
        };
        while on_disk().is_none_or(|j| j.writes != n) {
            assert!(Instant::now() < deadline, "stats.json was not refreshed");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn spilled_blocks_are_bounded_and_the_oldest_dropped_first() {
        let dir = TestDir::new("spill");
        // The SSD tier alone: every put is spilled at once, so only the spill bound holds the backlog.
        let s = open(
            &dir,
            StoreConfig {
                spill: 2 * PAYLOAD as u64,
                ..cfg(0, 1 << 20)
            },
        );
        s.pause_writer(true);
        let ks = keys(5, 0);
        for (i, k) in ks.iter().enumerate() {
            put(&s, *k, i as u32, payload(i as u8));
        }
        let st = s.stats();
        assert_eq!(
            (st.pending, st.spilled, st.spilled_bytes),
            (2, 2, 2 * PAYLOAD as u64)
        );
        assert_eq!(
            (st.spill_drops, st.spill_dropped_bytes),
            (3, 3 * PAYLOAD as u64)
        );
        for k in &ks[..3] {
            assert_eq!(s.contains(k), None, "the oldest are dropped");
        }
        assert_eq!(
            s.sh.lock().next_write(Instant::now()),
            Ok(ks[4]),
            "newest first"
        );
        s.pause_writer(false);
        let o = s.flush(far());
        assert!(o.drained, "{o:?}");
        assert_eq!((o.written, o.dropped), (2, 0));
        for k in &ks[3..] {
            assert_eq!(s.contains(k), Some(Tier::Ssd));
        }

        // With a memory tier, resident dirty blocks are bounded by it and never dropped.
        let dir = TestDir::new("spill-mem");
        let s = open(
            &dir,
            StoreConfig {
                spill: 0,
                ..cfg(3 * PAYLOAD as u64, 1 << 20)
            },
        );
        s.pause_writer(true);
        for (i, k) in ks.iter().enumerate() {
            put(&s, *k, i as u32, payload(i as u8));
        }
        let st = s.stats();
        assert_eq!((st.pending, st.spilled, st.spill_drops), (3, 0, 2));
        s.pause_writer(false);
        assert!(s.flush(far()).drained);
        assert_eq!(s.stats().writes, 3);
    }

    #[test]
    fn flush_meets_its_deadline() {
        let dir = TestDir::new("deadline");
        let s = open(&dir, cfg(1 << 30, 1 << 30));
        s.pause_writer(true);
        let big: Arc<[u8]> = vec![7u8; 8 << 20].into();
        let ks = keys(16, 0);
        for (i, k) in ks.iter().enumerate() {
            put(&s, *k, i as u32, big.clone());
        }
        let t = Instant::now();
        let o = s.flush(t);
        assert!(
            o.deadline && !o.drained,
            "a passed deadline returns at once: {o:?}"
        );
        assert_eq!((o.left, o.left_bytes), (16, 16 * (8 << 20)));
        s.pause_writer(false);
        let o = s.flush(Instant::now() + Duration::from_millis(1));
        // At most the block in flight finishes after the deadline is noticed.
        assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
        assert_eq!(o.drained, !o.deadline, "{o:?}");
        let o = s.flush(far());
        assert!(o.drained && !o.deadline);
        assert_eq!(s.stats().pending, 0);
        assert_eq!(s.stats().ssd.blocks, 16);
    }

    #[test]
    fn writes_under_the_free_space_reserve_stay_dirty_and_back_off() {
        let dir = TestDir::new("reserve");
        let s = open(
            &dir,
            StoreConfig {
                ssd_reserve: u64::MAX,
                ..StoreConfig::new(1 << 20, 1 << 20)
            },
        );
        let k = keys(1, 0)[0];
        put(&s, k, 0, payload(0));
        let o = s.flush(far());
        assert!(!o.drained && !o.deadline, "{o:?}");
        assert_eq!((o.written, o.skipped, o.left), (0, 1, 1));
        // Backed off: the writer does not retry in a tight loop.
        std::thread::sleep(Duration::from_millis(100));
        let st = s.stats();
        assert_eq!(
            (
                st.writes,
                st.write_skips,
                st.pending,
                st.retrying,
                st.ssd.blocks
            ),
            (0, 1, 1, 1, 0)
        );
        assert_eq!(get(&s, &k), Some((payload(0), Tier::Memory)));
        // A flush tries it once more.
        assert_eq!(s.flush(far()).skipped, 1);
        assert_eq!(s.stats().write_skips, 2);
    }

    #[test]
    fn a_failed_write_is_retried_after_its_backoff() {
        let dir = TestDir::new("retry");
        let s = open(&dir, cfg(1 << 20, 1 << 20));
        s.pause_writer(true);
        let k = keys(1, 0)[0];
        put(&s, k, 0, payload(0));
        // A file where the shard directory goes: creating the temp file fails.
        let shard = block_path(&dir.0, &k).parent().unwrap().to_path_buf();
        fs::write(&shard, b"in the way").unwrap();
        s.pause_writer(false);
        let o = s.flush(far());
        assert_eq!((o.written, o.skipped, o.left), (0, 1, 1), "{o:?}");
        assert!(s.stats().retrying == 1);
        fs::remove_file(&shard).unwrap();
        // No flush, put or eviction: the writer retries on its own once the backoff passes.
        let t = Instant::now();
        assert!(wait_drained(&s));
        assert!(t.elapsed() < RETRY_MIN + Duration::from_secs(2));
        let st = s.stats();
        assert_eq!((st.writes, st.write_skips, st.ssd.blocks), (1, 1, 1));
        assert!(block_path(&dir.0, &k).is_file());
    }

    #[test]
    fn backoff_doubles_to_its_cap() {
        assert_eq!(backoff(1), RETRY_MIN);
        assert_eq!(backoff(2), 2 * RETRY_MIN);
        assert_eq!(backoff(40), RETRY_MAX);
    }

    #[test]
    fn stats_json_is_written_atomically_with_its_shape() {
        let dir = TestDir::new("stats");
        let s = open(&dir, cfg(1 << 20, 1 << 21));
        put(&s, keys(1, 0)[0], 0, payload(0));
        assert!(s.flush(far()).drained);
        s.write_stats().unwrap();
        let text = fs::read_to_string(dir.0.join(STATS)).unwrap();
        let st: Stats = serde_json::from_str(&text).unwrap();
        assert_eq!(st.pid, std::process::id());
        assert_eq!(
            (st.rank, st.memory.budget, st.ssd.budget),
            (1, 1 << 20, 1 << 21)
        );
        assert_eq!((st.memory.blocks, st.ssd.blocks, st.writes), (1, 1, 1));
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        let mut top: Vec<&str> = v.as_object().unwrap().keys().map(|k| k.as_str()).collect();
        top.sort();
        assert_eq!(
            top,
            [
                "alias_bytes",
                "invalid",
                "memory",
                "misses",
                "pending",
                "pending_bytes",
                "pid",
                "rank",
                "reopened_blocks",
                "reopened_hits",
                "retrying",
                "spill_dropped_bytes",
                "spill_drops",
                "spilled",
                "spilled_bytes",
                "ssd",
                "startup",
                "updated",
                "write_ms",
                "write_skips",
                "writes"
            ]
        );
        let mut tier: Vec<&str> = v["ssd"]
            .as_object()
            .unwrap()
            .keys()
            .map(|k| k.as_str())
            .collect();
        tier.sort();
        assert_eq!(tier, ["blocks", "budget", "bytes", "hits"]);
        // The writer's own idle stats write may be in flight: stop it (joined) before looking for a temp file.
        drop(s);
        assert!(!dir.0.join(format!("{STATS}.{TMP}")).exists());
    }
}
