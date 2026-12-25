//! The checkpointed prefix cache: [`BlockCache`], the engine's `PrefixCache` over the real model.
//!
//! - Each segment holds packed global rows for a full [`PREFIX_BLOCK`] chunk or its unit-aligned tail. The token
//!   chain ([`keys`]) identifies full blocks, with checkpoints inside each segment for shorter shared prefixes.
//!   On any hit, replay one sliding window to restore local state and DSpark taps.
//! - Rank 0 plans from its index. Every rank checks its local lineage, then the ranks agree on the longest common
//!   leading chain of state IDs. A missing, corrupt or different generation cannot desync the ranks.
//! - Prefill captures ranges, not copies. At request end we store those completed ranges and at most one tail
//!   from the live cache, linked to the last full block's actual state (or the root).
//! - **Observability:** one tracing line and one JSON line ([`Record`]) in `<run dir>/prefix.jsonl` per request,
//!   and the store's `stats.json`, refreshed off the model thread after every insert. A restore counts its
//!   agreed tokens by source (memory, SSD, and SSD files from before the restart), from the rows the vote kept.

pub mod keys;
pub mod store;

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use leo_engine::vision::ImageSpan;
use leo_engine::{Hit, PrefixCache};
use leo_mlx::{Array, eval};
use leo_model::{BlockState, Cache, Config, PREFIX_BLOCK, PREFIX_UNIT, check_unit};
use leo_tp::Collective;
use serde::Serialize;

use crate::rank::RankCache;
pub use keys::{Domain, FORMAT_VERSION, ImageIdentity, Key, StateId, chain_keys};
use keys::{ROOT_STATE_ID, chain_keys_with_images, checkpoint_keys_with_images, state_id};
pub use store::{FlushOutcome, Flusher, Loaded, Stats, Store, StoreConfig, Tier};

/// The fixed planned-length vector of this rank's validated state IDs in, the common leading count out.
pub type Agree<'a> = Box<dyn FnMut(&[Option<StateId>]) -> Result<usize> + 'a>;

const VOTE_WORDS: usize = 9; // Presence and eight i32 words per digest.

fn vote_words(states: &[Option<StateId>]) -> Vec<i32> {
    let mut words = vec![0; states.len() * VOTE_WORDS];
    for (slot, state) in words.as_chunks_mut::<VOTE_WORDS>().0.iter_mut().zip(states) {
        if let Some(id) = state {
            slot[0] = 1;
            for (out, word) in slot[1..].iter_mut().zip(id.as_chunks::<4>().0) {
                *out = i32::from_le_bytes(*word);
            }
        }
    }
    words
}

fn common_prefix(words: &[i32], stride: usize) -> usize {
    let mut ranks = words.chunks_exact(stride);
    let Some(first) = ranks.next() else { return 0 };
    first
        .as_chunks::<VOTE_WORDS>()
        .0
        .iter()
        .enumerate()
        .take_while(|&(i, slot)| {
            let start = i * VOTE_WORDS;
            slot[0] == 1 && ranks.clone().all(|r| r[start..start + VOTE_WORDS] == *slot)
        })
        .count()
}

/// One all-gather of equally sized rows, even when a rank loaded nothing. Global KV and index keys are
/// replicated; only the token lookup keys and SSD headers are rank-specific.
pub fn agree_on_ranks(comm: &dyn Collective, states: &[Option<StateId>]) -> Result<usize> {
    if states.is_empty() {
        return Ok(0);
    }
    let words = vote_words(states);
    let stride = i32::try_from(words.len())?;
    let gathered = comm.all_gather(&Array::from_slice(&words, &[1, stride]))?;
    eval(&[&gathered])?;
    let expected = [i32::try_from(comm.size())?, stride];
    ensure!(
        gathered.shape() == expected,
        "prefix vote: got {:?}, expected {expected:?}",
        gathered.shape()
    );
    Ok(common_prefix(&gathered.to_vec::<i32>()?, words.len()))
}

const MIN_HIT: usize = PREFIX_UNIT;

/// The most tokens a hit can restore, including the whole context if it ends on the checkpoint grid.
pub fn hit_cap(ctx_len: usize) -> usize {
    ctx_len / PREFIX_UNIT * PREFIX_UNIT
}

/// A partial vote binds both the underlying generation and the amount of it being restored.
fn partial_state_id(generation: StateId, keep: u32) -> StateId {
    state_id(generation, &keep.to_le_bytes())
}

/// The [`Domain`] of this rank's blocks: the weights layout sha, the config's sha, the build id (hex, as
/// `rank::build_id` gives it), [`PREFIX_BLOCK`], and the TP rank and size.
pub fn domain(
    cfg: &Config,
    layout_sha: [u8; 32],
    build: &str,
    rank: usize,
    size: usize,
) -> Result<Domain> {
    let build_id: [u8; 32] = hex::decode(build)
        .ok()
        .and_then(|b| b.try_into().ok())
        .with_context(|| format!("build id {build:?} is not a hex sha256"))?;
    Ok(Domain {
        layout_sha,
        config_sha: cfg.sha(),
        build_id,
        block: u32::try_from(PREFIX_BLOCK)?,
        rank: u32::try_from(rank)?,
        size: u32::try_from(size)?,
    })
}

/// One request's line in `prefix.jsonl` (and its tracing line).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Record {
    pub cap_blocks: usize,
    pub mem_ms: f64,
    pub ssd_ms: f64,
    pub build_ms: f64,
    pub vote_ms: f64,
    pub ssd_bytes: u64,
    pub miss_cause: String,
    pub id: u64,
    pub rank: u32,
    /// Unix seconds when the request's restore ran.
    pub at: f64,
    /// The prefilled part of the prompt (`prompt[..n-1]`), tokens.
    pub ctx: usize,
    /// Rank 0's plan, tokens.
    pub planned: usize,
    /// Leading planned segments this rank loaded and checked before the vote.
    pub loaded: usize,
    /// Tokens restored after the vote, including any partial segment.
    pub agreed: usize,
    pub partial_tokens: usize,
    /// Of the loaded segments, how many came from memory and from SSD.
    pub from_memory: usize,
    pub from_ssd: usize,
    /// Of the `agreed` tokens, those restored from memory and from SSD, and of the SSD ones, those from files an
    /// earlier process wrote (found when this one opened its store: reuse across a restart).
    pub mem_tokens: usize,
    pub ssd_tokens: usize,
    pub reopened_tokens: usize,
    /// Host time of the restore (loads, checks, the vote, the cache built lazily), ms.
    pub restore_ms: f64,
    /// Blocks the request's prefill captured that were new to the store, and their bytes.
    pub inserted: usize,
    pub bytes: u64,
    /// New final segment (excludes full blocks), and time spent capturing/storing it.
    pub tail_tokens: usize,
    pub tail_bytes: u64,
    pub tail_ms: f64,
    /// Estimated heap bytes in this store's checkpoint index.
    pub alias_bytes: u64,
    /// Time reading the captured ranges from the live cache into host bytes, ms (part of `insert_ms`).
    pub serialize_ms: f64,
    /// Host time of the insert (copies to the host, puts, touch, stats), ms.
    pub insert_ms: f64,
    /// The store's SSD writes so far and their total ms (`ssd_write_ms / ssd_writes` per block; the writer is
    /// asynchronous, so these lag the inserts), the dirty blocks not yet on SSD and their bytes, and the spilled
    /// blocks dropped unwritten so far.
    pub ssd_writes: u64,
    pub ssd_write_ms: f64,
    pub pending: u64,
    pub pending_bytes: u64,
    pub spill_drops: u64,
}

/// The checkpointed prefix cache of one rank: a [`Store`] of packed global rows, the model config they belong
/// to, the vote and the request log. Use with `RankModel::with_capture` for the full-block ranges.
pub struct BlockCache<'a> {
    cfg: &'a Config,
    store: Store,
    agree: Agree<'a>,
    log: Option<File>,
    /// The records of the running requests between their restore and their insert, by request id (several run at
    /// once, interleaved).
    rec: HashMap<u64, Record>,
}

impl<'a> BlockCache<'a> {
    /// Opens the store of `domain` under `root` (the data dir's `prefix-cache`: [`Domain::dir`]) with budgets
    /// `store`; `agree` is the vote; with `run_dir`, request lines are appended to `<run_dir>/prefix.jsonl`. Errs
    /// unless `cfg` can be cut at every checkpoint and `domain` uses the model's block size.
    pub fn open(
        cfg: &'a Config,
        domain: Domain,
        root: &Path,
        store: StoreConfig,
        agree: Agree<'a>,
        run_dir: Option<&Path>,
    ) -> Result<Self> {
        check_unit(cfg)?;
        ensure!(
            domain.block as usize == PREFIX_BLOCK,
            "a prefix domain of {}-token blocks, the model's are {PREFIX_BLOCK}",
            domain.block
        );
        ensure!(
            domain.config_sha == cfg.sha(),
            "a prefix domain of another config"
        );
        let dir = domain.dir(root);
        let store = Store::open(&dir, domain, store)?;
        let log = match run_dir {
            Some(d) => {
                std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
                let p: PathBuf = d.join("prefix.jsonl");
                Some(
                    File::options()
                        .create(true)
                        .append(true)
                        .open(&p)
                        .with_context(|| format!("opening {}", p.display()))?,
                )
            }
            None => None,
        };
        tracing::info!(dir = %dir.display(), "prefix cache open");
        Ok(BlockCache {
            cfg,
            store,
            agree,
            log,
            rec: HashMap::new(),
        })
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    /// Writes the pending blocks to SSD until `deadline` ([`Store::flush`]).
    pub fn flush(&self, deadline: Instant) -> FlushOutcome {
        self.store.flush(deadline)
    }

    /// A handle that flushes from another thread (a signal or exit hook).
    pub fn flusher(&self) -> Flusher {
        self.store.flusher()
    }

    pub fn stats(&self) -> Stats {
        self.store.stats()
    }

    /// The keys of `ctx`'s full blocks, with `images` (sorted by position: [`image_identities`]).
    fn keys(&self, ctx: &[u32], images: &[ImageIdentity]) -> Vec<Key> {
        chain_keys_with_images(self.store.domain(), ctx, images)
    }

    /// The checkpoints of the segment at the absolute block start `start` whose tokens begin with `tokens`; `prev`
    /// is the previous full block's key (None at 0).
    fn checkpoints(
        &self,
        prev: Option<Key>,
        start: usize,
        tokens: &[u32],
        images: &[ImageIdentity],
    ) -> Vec<Key> {
        checkpoint_keys_with_images(self.store.domain(), prev, start, tokens, images)
    }

    /// The request's line: tracing, then `prefix.jsonl` (a failed write warns: the log never fails a request).
    fn log(&mut self, r: &Record) {
        tracing::info!(
            id = r.id,
            ctx = r.ctx,
            planned = r.planned,
            loaded = r.loaded,
            agreed = r.agreed,
            partial_tokens = r.partial_tokens,
            from_memory = r.from_memory,
            from_ssd = r.from_ssd,
            mem_tokens = r.mem_tokens,
            ssd_tokens = r.ssd_tokens,
            reopened_tokens = r.reopened_tokens,
            restore_ms = r.restore_ms,
            inserted = r.inserted,
            bytes = r.bytes,
            tail_tokens = r.tail_tokens,
            tail_bytes = r.tail_bytes,
            tail_ms = r.tail_ms,
            alias_bytes = r.alias_bytes,
            insert_ms = r.insert_ms,
            serialize_ms = r.serialize_ms,
            ssd_writes = r.ssd_writes,
            ssd_write_ms = r.ssd_write_ms,
            pending = r.pending,
            pending_bytes = r.pending_bytes,
            spill_drops = r.spill_drops,
            "prefix"
        );
        if let Some(f) = &mut self.log {
            let line = serde_json::to_string(r).expect("a record serializes");
            if let Err(e) = writeln!(f, "{line}") {
                tracing::warn!("prefix.jsonl: {e}");
            }
        }
    }
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// The prefix-key identities of an image request's spans: each span's start and its caller's identity, in
/// position order (a layout's spans are sorted and disjoint). Empty for text, whose keys are then unchanged.
pub fn image_identities(images: &[ImageSpan]) -> Vec<ImageIdentity> {
    let mut ids: Vec<ImageIdentity> = images
        .iter()
        .map(|s| ImageIdentity {
            position: s.start as usize,
            digest: s.identity,
        })
        .collect();
    ids.sort_by_key(|i| i.position);
    ids
}

impl PrefixCache<RankCache> for BlockCache<'_> {
    /// Walk the leading full blocks, then find the longest held checkpoint in the next segment. Every key covers
    /// the images that start before its end ([`chain_keys_with_images`]), so a hit past an image's start needs a
    /// segment stored with the same image; text keys (no images) are unchanged.
    fn plan(&mut self, ctx: &[u32], images: &[ImageSpan]) -> Result<u32> {
        let span = tracing::info_span!("prefix.plan", tokens = ctx.len(), images = images.len());
        let _entered = span.enter();
        let images = image_identities(images);
        let cap = hit_cap(ctx.len());
        if cap < MIN_HIT {
            return Ok(0);
        }
        let keys = self.keys(&ctx[..cap], &images);
        let n = keys
            .iter()
            .take_while(|k| self.store.contains(k).is_some())
            .count();
        let start = n * PREFIX_BLOCK;
        let end = (start + PREFIX_BLOCK).min(cap);
        let keep = if start < end {
            let prev = keys[..n].last().copied();
            let checkpoints = self.checkpoints(prev, start, &ctx[start..end], &images);
            self.store
                .lookup_checkpoint(&checkpoints)
                .map_or(0, |(_, rows)| rows as usize)
        } else {
            0
        };
        Ok(u32::try_from(start + keep)?)
    }

    /// Loads through the first missing or invalid segment, then restores the longest common voted prefix.
    fn restore(
        &mut self,
        id: u64,
        ctx: &[u32],
        images: &[ImageSpan],
        planned: u32,
    ) -> Result<Option<Hit<RankCache>>> {
        let span = tracing::info_span!("prefix.restore", id, planned, images = images.len());
        let _entered = span.enter();
        let images = image_identities(images);
        let t0 = Instant::now();
        let planned = planned as usize;
        let mut rec = Record {
            id,
            rank: self.store.domain().rank,
            at: unix_now(),
            ctx: ctx.len(),
            planned,
            ..Record::default()
        };
        let cap = hit_cap(ctx.len());
        rec.cap_blocks = cap / PREFIX_BLOCK;
        rec.miss_cause = if cap < MIN_HIT {
            "too_short"
        } else if planned < cap {
            "no_entry"
        } else {
            ""
        }
        .into();
        ensure!(
            planned.is_multiple_of(PREFIX_UNIT)
                && planned <= cap
                && (planned == 0 || planned >= MIN_HIT),
            "request {id}: a prefix plan of {planned} tokens for a ctx of {} (checkpoints of {PREFIX_UNIT})",
            ctx.len()
        );
        if rec.miss_cause == "no_entry" {
            let keys = self.keys(&ctx[..rec.cap_blocks * PREFIX_BLOCK], &images);
            if keys
                .get(planned / PREFIX_BLOCK)
                .is_some_and(|k| self.store.contains(k).is_none() && self.store.recently_evicted(k))
            {
                rec.miss_cause = "evicted".into();
            }
        }
        if planned == 0 {
            leo_obs::request::with_current(|r| {
                r.cap_blocks = rec.cap_blocks as u32;
                r.missed_blocks = rec.cap_blocks as u32;
                r.miss_cause.clone_from(&rec.miss_cause);
                r.reopened_tokens = Some(0);
            });
            self.rec.insert(id, rec);
            return Ok(None);
        }
        let keys = self.keys(&ctx[..planned], &images);
        let full = keys.len();
        let partial = planned % PREFIX_BLOCK;
        let mut states = vec![None; full + usize::from(partial > 0)];
        let mut parent = ROOT_STATE_ID;
        let mut loaded = Vec::with_capacity(states.len());
        let block_len = BlockState::byte_len(self.cfg, 0, PREFIX_BLOCK)?;
        for (k, state) in states.iter_mut().enumerate() {
            let started = Instant::now();
            let start = k * PREFIX_BLOCK;
            let entry = if let Some(&key) = keys.get(k) {
                Some((key, key, PREFIX_BLOCK as u32))
            } else {
                let checkpoints =
                    self.checkpoints(keys.last().copied(), start, &ctx[start..planned], &images);
                let checkpoint = *checkpoints.last().expect("positive unit-aligned partial");
                self.store
                    .lookup_checkpoint_child(&[checkpoint], u32::try_from(k)?, parent)
                    .filter(|&(_, keep)| keep as usize == partial)
                    .map(|(key, keep)| (key, checkpoint, keep))
            };
            let Some((key, checkpoint, keep, block, tier, reopened)) =
                entry.and_then(|(key, cp, keep)| {
                    self.store
                        .load(&key)
                        .map(|l| (key, cp, keep, l.block, l.tier, l.reopened))
                })
            else {
                rec.miss_cause = "rejected".into();
                break;
            };
            let len = if block.rows as usize == PREFIX_BLOCK {
                block_len
            } else {
                BlockState::byte_len(self.cfg, start, start + block.rows as usize)?
            };
            if block.index as usize != k
                || block.parent_state_id != parent
                || block.bytes.len() != len
                || !block.matches_checkpoint(&key, &checkpoint, keep)
            {
                tracing::warn!(
                    id,
                    block = k,
                    "prefix segment rejected: wrong checkpoint, index, parent or payload length"
                );
                rec.miss_cause = "rejected".into();
                break;
            }
            *state = Some(if k < full {
                block.state_id
            } else {
                partial_state_id(block.state_id, keep)
            });
            parent = block.state_id;
            match tier {
                Tier::Memory => rec.from_memory += 1,
                Tier::Ssd => rec.from_ssd += 1,
            }
            loaded.push((
                block,
                tier,
                reopened,
                started.elapsed().as_secs_f64() * 1000.0,
            ));
        }
        rec.loaded = loaded.len();
        let vote_start = Instant::now();
        let agreed = (self.agree)(&states)?;
        rec.vote_ms = vote_start.elapsed().as_secs_f64() * 1000.0;
        if agreed < rec.loaded {
            rec.miss_cause = "vote_reduced".into();
        }
        ensure!(
            agreed <= rec.loaded,
            "request {id}: the ranks agreed on {agreed} prefix blocks, this rank loaded {}",
            rec.loaded
        );
        let agreed_full = agreed.min(full);
        rec.partial_tokens = if agreed > full { partial } else { 0 };
        let b = agreed_full * PREFIX_BLOCK + rec.partial_tokens;
        rec.agreed = b;
        let build_start = Instant::now();
        let hit = if agreed == 0 {
            None
        } else {
            let blocks = loaded[..agreed]
                .iter()
                .enumerate()
                .map(|(k, (block, ..))| {
                    let start = k * PREFIX_BLOCK;
                    BlockState::from_bytes_prefix(
                        self.cfg,
                        start,
                        start + block.rows as usize,
                        (start + PREFIX_BLOCK).min(b),
                        &block.bytes,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let cache = Cache::from_blocks(self.cfg, &blocks)?;
            let full_parent = if agreed_full > 0 {
                loaded[agreed_full - 1].0.state_id
            } else {
                ROOT_STATE_ID
            };
            let c = RankCache::prefix_hit(cache, &ctx[..b], full_parent)?;
            Some(Hit {
                tokens: b,
                cache: c,
            })
        };
        rec.build_ms = build_start.elapsed().as_secs_f64() * 1000.0;
        let mut request_id = String::new();
        leo_obs::request::with_current(|r| request_id.clone_from(&r.request_id));
        let (mut hit_mem, mut hit_ssd) = (0u32, 0u32);
        for (i, (block, tier, reopened, ms)) in loaded.into_iter().enumerate() {
            // The restored rows of this segment: what the vote kept, cut at the hit.
            let kept = if i < agreed {
                (b - i * PREFIX_BLOCK).min(PREFIX_BLOCK)
            } else {
                0
            };
            let bytes = block.bytes.len() as u64;
            let source = match tier {
                Tier::Memory => {
                    if i < agreed_full {
                        hit_mem += 1;
                    }
                    rec.mem_tokens += kept;
                    rec.mem_ms += ms;
                    "memory"
                }
                Tier::Ssd => {
                    if i < agreed_full {
                        hit_ssd += 1;
                    }
                    rec.ssd_tokens += kept;
                    if reopened {
                        rec.reopened_tokens += kept;
                    }
                    rec.ssd_ms += ms;
                    rec.ssd_bytes += bytes;
                    "ssd"
                }
            };
            if i < agreed && rec.rank == 0 && !request_id.is_empty() {
                let rows = kept;
                leo_obs::rows::push(leo_obs::rows::PrefillChunkRow {
                    request_id: request_id.clone(),
                    chunk: i as u32,
                    source: source.into(),
                    ctx_start: (i * PREFIX_BLOCK) as u32,
                    rows: rows as u32,
                    wall_ms: ms,
                    tok_s: if ms > 0.0 {
                        rows as f64 * 1000.0 / ms
                    } else {
                        0.0
                    },
                    bytes: Some(bytes),
                    throttle: leo_obs::throttle_label(None),
                    ..Default::default()
                });
            }
        }
        leo_obs::request::with_current(|r| {
            r.cap_blocks = rec.cap_blocks as u32;
            r.planned_blocks = (planned / PREFIX_BLOCK) as u32;
            r.hit_mem_blocks = hit_mem;
            r.hit_ssd_blocks = hit_ssd;
            r.missed_blocks = rec.cap_blocks.saturating_sub(agreed_full) as u32;
            r.miss_cause.clone_from(&rec.miss_cause);
            r.restore_mem_ms = rec.mem_ms;
            r.restore_ssd_ms = rec.ssd_ms;
            r.restore_build_ms = rec.build_ms;
            r.vote_ms = rec.vote_ms;
            r.ssd_read_bytes = rec.ssd_bytes;
            r.reopened_tokens = Some(rec.reopened_tokens as u32);
        });
        rec.restore_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.rec.insert(id, rec);
        Ok(hit)
    }

    /// Reads completed ranges from the live cache, stores the resulting lineage, and logs the request.
    fn insert(&mut self, id: u64, ctx: &[u32], images: &[ImageSpan], c: &RankCache) -> Result<()> {
        let images = image_identities(images);
        let t0 = Instant::now();
        let before = self.store.stats();
        let mut rec = match self.rec.remove(&id) {
            Some(r) => r,
            _ => Record {
                id,
                rank: self.store.domain().rank,
                at: unix_now(),
                ctx: ctx.len(),
                ..Record::default()
            },
        };
        let keys = self.keys(ctx, &images);
        let (mut next, mut parent) = c.restored_prefix.unwrap_or((0, ROOT_STATE_ID));
        for b in c.blocks.iter() {
            let k = b.start / PREFIX_BLOCK;
            ensure!(
                b.start == next
                    && b.start.is_multiple_of(PREFIX_BLOCK)
                    && b.end == b.start + PREFIX_BLOCK
                    && b.end <= ctx.len(),
                "request {id}: captured block [{}, {}) after {next} in a {}-token context",
                b.start,
                b.end,
                ctx.len()
            );
            let started = Instant::now();
            let bytes: Arc<[u8]> = c.cache.read_block_bytes(b.start, b.end)?.into();
            rec.serialize_ms += started.elapsed().as_secs_f64() * 1000.0;
            let len = bytes.len() as u64;
            let prev = keys[..k].last().copied();
            let checkpoints = self.checkpoints(prev, b.start, &ctx[b.start..b.end], &images);
            let (&key, aliases) = checkpoints
                .split_last()
                .expect("full block has checkpoints");
            debug_assert_eq!(key, keys[k]);
            let (state, inserted) = self.store.put_segment(
                key,
                u32::try_from(k)?,
                parent,
                PREFIX_BLOCK as u32,
                aliases,
                bytes,
            );
            self.store.supersede(&key, aliases);
            if inserted {
                rec.inserted += 1;
                rec.bytes += len;
            }
            parent = state;
            next = b.end;
        }
        let end = hit_cap(ctx.len());
        let mut tail = None;
        if next == keys.len() * PREFIX_BLOCK && end > next {
            let started = Instant::now();
            let checkpoints =
                self.checkpoints(keys.last().copied(), next, &ctx[next..end], &images);
            let (&key, aliases) = checkpoints.split_last().expect("tail has checkpoints");
            let index = u32::try_from(keys.len())?;
            if end <= rec.agreed {
                // A replay-only hit, or fewer than one new unit. Touch the retained segment without copying.
                tail = self
                    .store
                    .lookup_checkpoint_child(&[key], index, parent)
                    .map(|(key, _)| key);
            } else {
                let bytes: Arc<[u8]> = c.cache.read_block_bytes(next, end)?.into();
                rec.serialize_ms += started.elapsed().as_secs_f64() * 1000.0;
                let len = bytes.len() as u64;
                let rows = end - next;
                let (_, inserted) =
                    self.store
                        .put_segment(key, index, parent, rows as u32, aliases, bytes);
                self.store.supersede(&key, aliases);
                if inserted {
                    rec.tail_tokens = rows;
                    rec.tail_bytes = len;
                }
                rec.tail_ms = started.elapsed().as_secs_f64() * 1000.0;
                tail = Some(key);
            }
        }
        let held = keys
            .iter()
            .take(next / PREFIX_BLOCK)
            .take_while(|k| self.store.contains(k).is_some())
            .count();
        if held == keys.len()
            && let Some(tail) = tail
        {
            let mut chain = keys;
            chain.push(tail);
            self.store.touch_chain(&chain);
        } else {
            self.store.touch_chain(&keys[..held]);
        }
        if let Err(e) = self.store.publish_stats() {
            tracing::warn!("prefix stats: {e:#}");
        }
        let s = self.store.stats();
        rec.alias_bytes = s.alias_bytes;
        rec.ssd_writes = s.writes;
        rec.ssd_write_ms = s.write_ms;
        rec.pending = s.pending;
        rec.pending_bytes = s.pending_bytes;
        rec.spill_drops = s.spill_drops;
        rec.insert_ms = t0.elapsed().as_secs_f64() * 1e3;
        let segments = rec.inserted + usize::from(rec.tail_tokens > 0);
        if rec.rank == 0 && segments > 0 {
            let mut request_id = String::new();
            leo_obs::request::with_current(|r| request_id.clone_from(&r.request_id));
            leo_obs::rows::push(leo_obs::rows::CacheEventRow {
                kind: "insert".into(),
                request_id,
                blocks: segments as u32,
                bytes: rec.bytes + rec.tail_bytes,
                ms: rec.insert_ms,
                mem_evicted: s
                    .mem_evictions
                    .saturating_sub(before.mem_evictions)
                    .min(u64::from(u32::MAX)) as u32,
                ssd_evicted: s
                    .ssd_evictions
                    .saturating_sub(before.ssd_evictions)
                    .min(u64::from(u32::MAX)) as u32,
                ..Default::default()
            });
        }
        self.log(&rec);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keys::checkpoint_keys;

    #[test]
    fn hit_cap_includes_full_context() {
        let b = PREFIX_BLOCK;
        assert_eq!(hit_cap(0), 0);
        assert_eq!(hit_cap(PREFIX_UNIT - 1), 0);
        assert_eq!(hit_cap(b - 1), b - PREFIX_UNIT);
        assert_eq!(hit_cap(b), b);
        assert_eq!(hit_cap(b + PREFIX_UNIT), b + PREFIX_UNIT);
        assert_eq!(hit_cap(2 * b - 1), 2 * b - PREFIX_UNIT);
        assert_eq!(hit_cap(2 * b), 2 * b);
    }

    #[test]
    fn equal_counts_with_different_generations_stop_at_the_common_prefix() {
        use keys::state_id;
        let first = state_id(ROOT_STATE_ID, b"shared");
        let a = state_id(first, b"generation a");
        let b = state_id(first, b"generation b");
        let tail = b"same payload, different lineage";
        let a_tail = state_id(a, tail);
        let b_tail = state_id(b, tail);
        assert_ne!(a_tail, b_tail);
        let local = vote_words(&[Some(first), Some(a), Some(a_tail)]);
        let peer = vote_words(&[Some(first), Some(b), Some(b_tail)]);
        let stride = local.len();
        assert_eq!(common_prefix(&[local.clone(), peer].concat(), stride), 1);
        assert_eq!(common_prefix(&[local.clone(), local].concat(), stride), 3);
        // A zero digest is distinct from an absent block.
        let present = vote_words(&[Some(ROOT_STATE_ID)]);
        let absent = vote_words(&[None]);
        assert_eq!(
            common_prefix(&[present.clone(), absent].concat(), present.len()),
            0
        );
    }

    #[test]
    fn a_partial_vote_binds_the_generation_and_keep_length() {
        let full = Some([1; 32]);
        let generation = [2; 32];
        let keep = PREFIX_UNIT as u32;
        let part = Some(partial_state_id(generation, keep));
        let local = vote_words(&[full, part]);
        let stride = local.len();
        for peer in [
            None,
            Some(partial_state_id(generation, 2 * keep)),
            Some(partial_state_id([3; 32], keep)),
        ] {
            let peer = vote_words(&[full, peer]);
            assert_eq!(common_prefix(&[local.clone(), peer].concat(), stride), 1);
        }
        assert_eq!(common_prefix(&[local.clone(), local].concat(), stride), 2);
    }

    #[test]
    fn a_stale_child_is_not_offered_to_the_vote() {
        let cfg = Config::from_dir(&leo_paths::reduced_model()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let d = domain(&cfg, [1; 32], &"ab".repeat(32), 0, 2).unwrap();
        let ctx = vec![7; 3 * PREFIX_BLOCK];
        let keys = chain_keys(&d, &ctx);
        let len = BlockState::byte_len(&cfg, 0, PREFIX_BLOCK).unwrap();
        let payload: Arc<[u8]> = vec![0; len].into();
        let first = keys::state_id(ROOT_STATE_ID, &payload);
        let mut cache = BlockCache::open(
            &cfg,
            d,
            dir.path(),
            StoreConfig::new(1 << 30, 0),
            Box::new(|states| {
                assert_eq!(states, [Some(first), None, None]);
                // Simulate a peer miss so the unit test doesn't build a model cache.
                Ok(0)
            }),
            None,
        )
        .unwrap();
        cache.store.put(keys[0], 0, ROOT_STATE_ID, payload.clone());
        let stale_parent = keys::state_id(ROOT_STATE_ID, b"evicted first generation");
        let (child, _) = cache.store.put(keys[1], 1, stale_parent, payload.clone());
        cache.store.put(keys[2], 2, child, payload);
        let plan = cache.plan(&ctx, &[]).unwrap();
        assert_eq!(plan as usize, ctx.len(), "all token keys are indexed");
        assert!(cache.restore(1, &ctx, &[], plan).unwrap().is_none());
    }

    #[test]
    fn a_stale_partial_alias_is_not_offered_to_the_vote() {
        let cfg = Config::from_dir(&leo_paths::reduced_model()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let d = domain(&cfg, [1; 32], &"ab".repeat(32), 0, 2).unwrap();
        let ctx = vec![7; PREFIX_BLOCK + PREFIX_UNIT];
        let key = chain_keys(&d, &ctx)[0];
        let mut longer = vec![7; 2 * PREFIX_UNIT];
        longer[PREFIX_UNIT] = 8;
        let cps = checkpoint_keys(&d, Some(key), &longer);
        let payload: Arc<[u8]> =
            vec![0; BlockState::byte_len(&cfg, 0, PREFIX_BLOCK).unwrap()].into();
        let first = state_id(ROOT_STATE_ID, &payload);
        let mut cache = BlockCache::open(
            &cfg,
            d,
            dir.path(),
            StoreConfig::new(1 << 30, 0),
            Box::new(|states| {
                assert_eq!(states, [Some(first), None]);
                Ok(0)
            }),
            None,
        )
        .unwrap();
        cache.store.put(key, 0, ROOT_STATE_ID, payload);
        let len = BlockState::byte_len(&cfg, 0, 2 * PREFIX_UNIT).unwrap();
        cache.store.put_segment(
            cps[1],
            1,
            [9; 32],
            (2 * PREFIX_UNIT) as u32,
            &cps[..1],
            vec![0; len].into(),
        );
        let plan = cache.plan(&ctx, &[]).unwrap();
        assert_eq!(
            plan as usize,
            ctx.len(),
            "planning uses token keys before checking lineage"
        );
        assert!(cache.restore(1, &ctx, &[], plan).unwrap().is_none());
    }
    #[test]
    fn domain_takes_the_hex_build_id() {
        let dir = leo_paths::reduced_model();
        let cfg = Config::from_dir(&dir).unwrap();
        let d = domain(&cfg, [1; 32], &"ab".repeat(32), 1, 2).unwrap();
        assert_eq!(d.build_id, [0xab; 32]);
        assert_eq!((d.rank, d.size, d.block as usize), (1, 2, PREFIX_BLOCK));
        assert_eq!(d.config_sha, cfg.sha());
        assert!(domain(&cfg, [1; 32], "not hex", 1, 2).is_err());
        assert!(domain(&cfg, [1; 32], "abab", 1, 2).is_err());
    }

    fn image(start: usize, rows: u32, id: u8) -> ImageSpan {
        ImageSpan {
            start: u32::try_from(start).unwrap(),
            rows,
            identity: [id; 32],
        }
    }

    #[test]
    fn image_spans_key_by_start_and_identity() {
        let spans = [image(9, 3, 2), image(1, 4, 1)];
        assert_eq!(
            image_identities(&spans),
            [
                ImageIdentity {
                    position: 1,
                    digest: [1; 32]
                },
                ImageIdentity {
                    position: 9,
                    digest: [2; 32]
                },
            ]
        );
        assert!(image_identities(&[]).is_empty());
    }

    /// Blocks and a tail stored with an image hit only for the same image; the text before the image's start hits
    /// for anyone, and the checkpoints after it carry the image's identity into restore and its vote.
    #[test]
    fn image_keys_hit_only_the_same_image_past_its_start() {
        let cfg = Config::from_dir(&leo_paths::reduced_model()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let d = domain(&cfg, [1; 32], &"ab".repeat(32), 0, 2).unwrap();
        let (b, u) = (PREFIX_BLOCK, PREFIX_UNIT);
        let ctx: Vec<u32> = (0..2 * b + 2 * u + 1).map(|i| (i % 50) as u32).collect();
        // One image inside block 1, one inside the tail's second unit.
        let spans = [image(b + 5, 40, 1), image(2 * b + u + 3, 20, 2)];
        let ids = image_identities(&spans);
        let text = chain_keys(&d, &ctx);
        let keys = chain_keys_with_images(&d, &ctx, &ids);
        assert_eq!(
            keys[0], text[0],
            "a block ending before the image is a text block"
        );
        assert_ne!(keys[1], text[1]);
        let tail =
            checkpoint_keys_with_images(&d, Some(keys[1]), 2 * b, &ctx[2 * b..2 * b + 2 * u], &ids);
        let payload: Arc<[u8]> =
            vec![0; BlockState::byte_len(&cfg, 0, PREFIX_BLOCK).unwrap()].into();
        let first = state_id(ROOT_STATE_ID, &payload);
        let second = state_id(first, &payload);
        let tail_bytes: Arc<[u8]> =
            vec![0; BlockState::byte_len(&cfg, 2 * b, 2 * b + 2 * u).unwrap()].into();
        let tail_state = state_id(second, &tail_bytes);
        let offered = std::cell::RefCell::new(Vec::new());
        let mut cache = BlockCache::open(
            &cfg,
            d,
            dir.path(),
            StoreConfig::new(1 << 30, 0),
            Box::new(|states| {
                offered.borrow_mut().push(states.to_vec());
                // A peer miss: the unit test builds no model cache.
                Ok(0)
            }),
            None,
        )
        .unwrap();
        cache.store.put(keys[0], 0, ROOT_STATE_ID, payload.clone());
        cache.store.put(keys[1], 1, first, payload);
        cache
            .store
            .put_segment(tail[1], 2, second, (2 * u) as u32, &tail[..1], tail_bytes);
        let full = 2 * b + 2 * u;
        assert_eq!(cache.plan(&ctx, &spans).unwrap() as usize, full);
        assert_eq!(
            cache.plan(&ctx, &[]).unwrap() as usize,
            b,
            "text stops at the image"
        );
        let other = [image(b + 5, 40, 9), spans[1]];
        assert_eq!(cache.plan(&ctx, &other).unwrap() as usize, b);
        let moved = [image(b + 6, 40, 1), spans[1]];
        assert_eq!(cache.plan(&ctx, &moved).unwrap() as usize, b);
        let second_image = [spans[0], image(2 * b + u + 3, 20, 7)];
        assert_eq!(
            cache.plan(&ctx, &second_image).unwrap() as usize,
            2 * b + u,
            "the tail's checkpoint before the other image still hits"
        );
        assert!(
            cache
                .restore(1, &ctx, &spans, full as u32)
                .unwrap()
                .is_none()
        );
        let partial = partial_state_id(tail_state, (2 * u) as u32);
        assert_eq!(
            offered.borrow().as_slice(),
            [vec![Some(first), Some(second), Some(partial)]]
        );
    }

    /// A request cancelled inside an image offers the prefix it prefilled with the spans starting before its end,
    /// the last one ending past it. Its block and tail keys (as `insert` computes them) are the full
    /// request's keys of the same positions: the full request hits them, another image or a text request does not.
    #[test]
    fn an_image_cut_by_the_context_end_keys_as_the_full_request() {
        let cfg = Config::from_dir(&leo_paths::reduced_model()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let d = domain(&cfg, [1; 32], &"ab".repeat(32), 0, 2).unwrap();
        let (b, u) = (PREFIX_BLOCK, PREFIX_UNIT);
        let full: Vec<u32> = (0..2 * b + 300).map(|i| (i % 50) as u32).collect();
        let spans = [image(b - 64, 300, 1)];
        let cut = &full[..b + u];
        assert!(spans[0].end().unwrap() as usize > cut.len());
        let ids = image_identities(&spans);
        let text_key = chain_keys(&d, cut)[0];
        let mut cache = BlockCache::open(
            &cfg,
            d,
            dir.path(),
            StoreConfig::new(1 << 30, 0),
            Box::new(|_| Ok(0)),
            None,
        )
        .unwrap();
        // The cancelled request's keys, as insert computes them: one block and a one-unit tail.
        let keys = cache.keys(cut, &ids);
        assert_eq!(keys.len(), 1);
        let tail = cache.checkpoints(keys.last().copied(), b, &cut[b..hit_cap(cut.len())], &ids);
        assert_eq!(tail.len(), 1);
        let full_keys = cache.keys(&full, &ids);
        assert_eq!(full_keys[0], keys[0]);
        assert_eq!(
            cache.checkpoints(Some(full_keys[0]), b, &full[b..2 * b], &ids)[0],
            tail[0]
        );
        assert_ne!(keys[0], text_key, "the block holds part of the image");

        let payload: Arc<[u8]> =
            vec![0; BlockState::byte_len(&cfg, 0, PREFIX_BLOCK).unwrap()].into();
        let tail_bytes: Arc<[u8]> = vec![0; BlockState::byte_len(&cfg, b, b + u).unwrap()].into();
        let block = cache.checkpoints(None, 0, &cut[..b], &ids);
        let (&key, aliases) = block.split_last().unwrap();
        assert_eq!(key, keys[0]);
        let (state, _) = cache
            .store
            .put_segment(key, 0, ROOT_STATE_ID, b as u32, aliases, payload);
        cache
            .store
            .put_segment(tail[0], 1, state, u as u32, &[], tail_bytes);
        assert_eq!(cache.plan(&full, &spans).unwrap() as usize, b + u);
        assert_eq!(cache.plan(cut, &spans).unwrap() as usize, b + u);
        let below = b - u;
        assert_eq!(
            cache.plan(&full, &[image(b - 64, 300, 2)]).unwrap() as usize,
            below
        );
        assert_eq!(cache.plan(&full, &[]).unwrap() as usize, below);
        assert!(
            cache
                .restore(1, cut, &spans, (b + u) as u32)
                .unwrap()
                .is_none()
        );
    }
}
