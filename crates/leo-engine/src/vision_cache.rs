//! A byte-bounded, least-recently-used in-memory cache of projected image rows ([`ProjectedRows`]), so an image
//! that appears again (in a later request, or twice in one) is encoded once.
//!
//! The key is the span's caller-provided [`ImageSpan::identity`] (a digest of the image content and the encoding
//! recipe) and nothing else: the absolute start of a span plays no part, so rows encoded at one position are reused
//! at any other. This cache is separate from the KV prefix cache ([`crate::PrefixCache`]); it holds encoder output,
//! not attention state.
//!
//! The row count is a function of the identity (the recipe fixes the grid), so a lookup whose span asks for a
//! different row count than the cached entry holds is a caller inconsistency. The cache never serves such rows: it
//! drops the entry and treats the lookup as a miss (the fresh rows, checked against the span, then replace the
//! entry).
//!
//! # What the budget bounds
//!
//! The budget bounds the heap bytes ([`ProjectedRows::heap_bytes`], the buffer's capacity) of the buffers the cache
//! itself references, counted per entry. It does not bound:
//! - clones handed out to callers: a buffer evicted while a request still holds it stays alive until that request
//!   drops it (eviction drops only the cache's reference);
//! - the map, recency index and entry bookkeeping (a few dozen bytes per entry);
//! - sharing: a buffer the caller also keeps, or one allocation inserted under two identities, counts in full for
//!   each entry.
//!
//! A buffer larger than the whole budget (every buffer, under a zero budget) is returned to the caller but not
//! cached, and evicts nothing (a bypass).
//!
//! Recency is a `BTreeMap` from a monotonic use tick to the identity, so touching, inserting and evicting the least
//! recently used entry are O(log n), with no list walk.
//!
//! The cache is a plain single-owner value (`&mut self`); a caller that shares it across threads puts it behind a
//! lock. The encoder runs under that `&mut` borrow.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result, ensure};

use crate::vision::{ImageLayout, ImageSpan, ImageSpans, ProjectedRows};

/// Counters since the cache was made, and its current residency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Lookups served from the cache.
    pub hits: u64,
    /// Lookups the cache could not serve (a cached entry of another row count included).
    pub misses: u64,
    /// Entries dropped to make room.
    pub evictions: u64,
    /// Entries now in the cache.
    pub entries: u64,
    /// Heap bytes the entries now reference (at most the budget).
    pub resident_bytes: u64,
}

/// Where [`VisionCache::get_or_encode`] got its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Cached,
    Encoded,
}

/// What [`VisionCache::insert`] did with a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Insert {
    /// Now cached (replacing any entry of the same identity).
    Cached,
    /// Larger than the budget: not cached, nothing evicted (an entry already cached under the identity stays).
    Bypassed,
}

/// A layout bound to its rows by [`VisionCache::resolve_layout`], with how many distinct images came from where.
#[derive(Clone, Debug)]
pub struct Resolved {
    pub spans: ImageSpans,
    /// Distinct (identity, rows) images served from the cache.
    pub cached: u32,
    /// Distinct images encoded for this layout.
    pub encoded: u32,
}

struct Entry {
    rows: ProjectedRows,
    /// `rows.heap_bytes()` at insertion (immutable afterwards).
    bytes: usize,
    /// This entry's key in `recency`.
    tick: u64,
}

/// See the module documentation.
pub struct VisionCache {
    budget: usize,
    resident: usize,
    entries: HashMap<[u8; 32], Entry>,
    /// Use tick → identity; the first key is the least recently used entry.
    recency: BTreeMap<u64, [u8; 32]>,
    next_tick: u64,
    stats: CacheStats,
}

impl VisionCache {
    /// An empty cache that references at most `budget_bytes` heap bytes of rows (0: cache nothing).
    pub fn new(budget_bytes: usize) -> Self {
        VisionCache {
            budget: budget_bytes,
            resident: 0,
            entries: HashMap::new(),
            recency: BTreeMap::new(),
            next_tick: 0,
            stats: CacheStats::default(),
        }
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats {
            entries: self.entries.len() as u64,
            resident_bytes: self.resident as u64,
            ..self.stats
        }
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether `identity` is cached, without touching its recency or the counters.
    pub fn contains(&self, identity: &[u8; 32]) -> bool {
        self.entries.contains_key(identity)
    }

    /// The cached rows for `span` (a hit makes the entry the most recent). A cached entry of another row count is
    /// dropped and counted as a miss.
    pub fn get(&mut self, span: &ImageSpan) -> Option<ProjectedRows> {
        let cached_rows = self.entries.get(&span.identity).map(|e| e.rows.rows());
        match cached_rows {
            Some(rows) if rows == span.rows => {
                self.stats.hits += 1;
                let tick = self.tick();
                let e = self.entries.get_mut(&span.identity).expect("present");
                self.recency.remove(&e.tick);
                e.tick = tick;
                self.recency.insert(tick, span.identity);
                Some(e.rows.clone())
            }
            Some(_) => {
                self.stats.misses += 1;
                self.remove(&span.identity);
                None
            }
            None => {
                self.stats.misses += 1;
                None
            }
        }
    }

    /// Caches `rows` under `span.identity` as the most recent entry (replacing any entry of that identity), evicting
    /// least recently used entries until it fits. A buffer larger than the budget is bypassed: nothing changes, and
    /// an entry already cached under the identity stays. `rows` must hold `span.rows` rows.
    pub fn insert(&mut self, span: &ImageSpan, rows: ProjectedRows) -> Result<Insert> {
        ensure!(
            rows.rows() == span.rows,
            "vision cache: span of {} rows, buffer of {}",
            span.rows,
            rows.rows()
        );
        let bytes = rows.heap_bytes();
        if bytes > self.budget {
            return Ok(Insert::Bypassed);
        }
        // Replace, never stack: the old entry's bytes are released before the room is made.
        self.remove(&span.identity);
        // `bytes <= budget`, so this cannot underflow, and `resident <= room` leaves `resident + bytes <= budget`.
        self.evict_to(self.budget - bytes);
        self.resident = self
            .resident
            .checked_add(bytes)
            .context("vision cache: resident bytes overflow")?;
        let tick = self.tick();
        self.recency.insert(tick, span.identity);
        self.entries
            .insert(span.identity, Entry { rows, bytes, tick });
        Ok(Insert::Cached)
    }

    /// The rows for `span`: cached, or from `encode` (called at most once, only on a miss), checked to hold
    /// `span.rows` rows and then cached (or bypassed). An encoder error or a wrong row count is returned and
    /// nothing is cached. The encoder must not depend on `span.start`: its rows are reused at any position.
    pub fn get_or_encode<F>(
        &mut self,
        span: &ImageSpan,
        encode: F,
    ) -> Result<(ProjectedRows, Source)>
    where
        F: FnOnce(&ImageSpan) -> Result<ProjectedRows>,
    {
        if let Some(rows) = self.get(span) {
            return Ok((rows, Source::Cached));
        }
        let rows = match encode(span) {
            Ok(rows) if rows.rows() == span.rows => rows,
            Ok(rows) => anyhow::bail!(
                "vision cache: encoder returned {} rows for a span of {}",
                rows.rows(),
                span.rows
            ),
            Err(e) => return Err(e.context("vision cache: encoding an image span")),
        };
        self.insert(span, rows.clone())?;
        Ok((rows, Source::Encoded))
    }

    /// Binds every span of `layout` to its rows through [`Self::get_or_encode`]. Spans repeating an earlier span's
    /// (identity, rows) in this layout share its buffer and are looked up once, so a bypassed image is still encoded
    /// only once per layout, and a repeat neither counts as a hit nor refreshes the entry's recency beyond that first
    /// lookup. Stops at the first failing span (entries cached before it stay).
    pub fn resolve_layout<F>(&mut self, layout: ImageLayout, mut encode: F) -> Result<Resolved>
    where
        F: FnMut(&ImageSpan) -> Result<ProjectedRows>,
    {
        let mut seen: HashMap<([u8; 32], u32), ProjectedRows> = HashMap::new();
        let mut bound = Vec::with_capacity(layout.spans().len());
        let (mut cached, mut encoded) = (0u32, 0u32);
        for (i, span) in layout.spans().iter().enumerate() {
            let key = (span.identity, span.rows);
            if let Some(rows) = seen.get(&key) {
                bound.push(rows.clone());
                continue;
            }
            let (rows, source) = self
                .get_or_encode(span, &mut encode)
                .with_context(|| format!("image span {i} at {}", span.start))?;
            match source {
                Source::Cached => cached += 1,
                Source::Encoded => encoded += 1,
            }
            seen.insert(key, rows.clone());
            bound.push(rows);
        }
        Ok(Resolved {
            spans: ImageSpans::new(layout, bound)?,
            cached,
            encoded,
        })
    }

    /// Drops `identity`'s entry, if any (not counted as an eviction). Returns whether there was one.
    pub fn remove(&mut self, identity: &[u8; 32]) -> bool {
        let Some(e) = self.entries.remove(identity) else {
            return false;
        };
        self.recency.remove(&e.tick);
        self.release(e.bytes);
        true
    }

    /// Drops every entry (not counted as evictions); the counters stay.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.recency.clear();
        self.resident = 0;
    }

    /// Evicts least recently used entries until at most `room` bytes are resident.
    fn evict_to(&mut self, room: usize) {
        while self.resident > room {
            let (_, identity) = self
                .recency
                .pop_first()
                .expect("vision cache: resident bytes without entries");
            let e = self
                .entries
                .remove(&identity)
                .expect("vision cache: recency names a missing entry");
            self.release(e.bytes);
            self.stats.evictions += 1;
        }
    }

    fn release(&mut self, bytes: usize) {
        self.resident = self
            .resident
            .checked_sub(bytes)
            .expect("vision cache: released more bytes than resident");
    }

    fn tick(&mut self) -> u64 {
        let t = self.next_tick;
        self.next_tick = t.checked_add(1).expect("vision cache: tick overflow");
        t
    }
}

impl std::fmt::Debug for VisionCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionCache")
            .field("stats", &self.stats())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::ROW_BYTES;
    use anyhow::anyhow;
    use std::cell::Cell;

    fn span(start: u32, rows: u32, id: u8) -> ImageSpan {
        ImageSpan {
            start,
            rows,
            identity: [id; 32],
        }
    }

    /// `n` rows filled with `seed` (exact capacity: `n * ROW_BYTES` heap bytes).
    fn rows(n: u32, seed: u8) -> ProjectedRows {
        ProjectedRows::new(n, vec![seed; n as usize * ROW_BYTES]).unwrap()
    }

    const R: usize = ROW_BYTES;

    /// An encoder that counts its calls and fills rows with the identity's first byte.
    fn counting(calls: &Cell<u32>) -> impl FnMut(&ImageSpan) -> Result<ProjectedRows> + '_ {
        move |s| {
            calls.set(calls.get() + 1);
            Ok(rows(s.rows, s.identity[0]))
        }
    }

    fn check_invariants(c: &VisionCache) {
        let sum: usize = c.entries.values().map(|e| e.bytes).sum();
        assert_eq!(sum, c.resident);
        assert!(c.resident <= c.budget);
        assert_eq!(c.entries.len(), c.recency.len());
        for (t, id) in &c.recency {
            assert_eq!(c.entries[id].tick, *t);
        }
    }

    #[test]
    fn reuse_at_another_offset_shares_the_buffer() {
        let mut c = VisionCache::new(10 * R);
        let calls = Cell::new(0);
        let (a, src) = c.get_or_encode(&span(4, 3, 1), counting(&calls)).unwrap();
        assert_eq!(src, Source::Encoded);
        let (b, src) = c.get_or_encode(&span(900, 3, 1), counting(&calls)).unwrap();
        assert_eq!(src, Source::Cached);
        assert!(a.ptr_eq(&b));
        assert_eq!(calls.get(), 1);
        let s = c.stats();
        assert_eq!((s.hits, s.misses), (1, 1));
        assert_eq!((s.entries, s.resident_bytes), (1, 3 * R as u64));
        check_invariants(&c);
    }

    #[test]
    fn layouts_with_several_and_repeated_images() {
        let mut c = VisionCache::new(10 * R);
        let calls = Cell::new(0);
        let l = ImageLayout::new(100, vec![span(0, 2, 1), span(5, 3, 2), span(20, 2, 1)]).unwrap();
        let r = c.resolve_layout(l, counting(&calls)).unwrap();
        assert_eq!((r.cached, r.encoded, calls.get()), (0, 2, 2));
        assert!(r.spans.rows()[0].ptr_eq(&r.spans.rows()[2]));
        assert_eq!(r.spans.rows()[1].bytes()[0], 2);
        // The same images at other offsets, in another order: all hits, no encode.
        let l = ImageLayout::new(100, vec![span(10, 3, 2), span(40, 2, 1)]).unwrap();
        let r2 = c.resolve_layout(l, counting(&calls)).unwrap();
        assert_eq!((r2.cached, r2.encoded, calls.get()), (2, 0, 2));
        assert!(r2.spans.rows()[0].ptr_eq(&r.spans.rows()[1]));
        assert_eq!(r2.spans.spans()[1].start, 40);
        let s = c.stats();
        assert_eq!((s.hits, s.misses), (2, 2));
        check_invariants(&c);
    }

    #[test]
    fn repeated_image_in_one_layout_encodes_once_even_when_bypassed() {
        let mut c = VisionCache::new(0);
        let calls = Cell::new(0);
        let l = ImageLayout::new(100, vec![span(0, 2, 7), span(2, 2, 7), span(9, 2, 7)]).unwrap();
        let r = c.resolve_layout(l, counting(&calls)).unwrap();
        assert_eq!((r.cached, r.encoded, calls.get()), (0, 1, 1));
        let s = c.stats();
        assert_eq!((s.misses, s.entries), (1, 0));
        // Nothing kept across layouts under a zero budget.
        let l = ImageLayout::new(100, vec![span(3, 2, 7)]).unwrap();
        c.resolve_layout(l, counting(&calls)).unwrap();
        assert_eq!(calls.get(), 2);
        let s = c.stats();
        assert_eq!((s.misses, s.entries), (2, 0));
        check_invariants(&c);
    }

    #[test]
    fn evicts_least_recently_used_within_budget() {
        let mut c = VisionCache::new(5 * R);
        let calls = Cell::new(0);
        c.get_or_encode(&span(0, 2, 1), counting(&calls)).unwrap();
        c.get_or_encode(&span(0, 2, 2), counting(&calls)).unwrap();
        // Touch 1, so 2 is the oldest.
        c.get_or_encode(&span(50, 2, 1), counting(&calls)).unwrap();
        c.get_or_encode(&span(0, 3, 3), counting(&calls)).unwrap();
        assert!(c.contains(&[1; 32]) && c.contains(&[3; 32]) && !c.contains(&[2; 32]));
        assert_eq!(c.resident_bytes(), 5 * R);
        assert_eq!(c.stats().evictions, 1);
        // Exactly the budget fits alone: evicts everything else.
        c.get_or_encode(&span(0, 5, 4), counting(&calls)).unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!(c.stats().evictions, 3);
        check_invariants(&c);
    }

    #[test]
    fn oversized_buffers_bypass_without_evicting() {
        let mut c = VisionCache::new(3 * R);
        let calls = Cell::new(0);
        c.get_or_encode(&span(0, 2, 1), counting(&calls)).unwrap();
        let (big, src) = c.get_or_encode(&span(0, 4, 2), counting(&calls)).unwrap();
        assert_eq!((src, big.rows()), (Source::Encoded, 4));
        assert!(c.contains(&[1; 32]) && !c.contains(&[2; 32]));
        let s = c.stats();
        assert_eq!((s.evictions, s.resident_bytes), (0, 2 * R as u64));
        // Capacity counts, not length: 1 row with room for 4 is too big too.
        let mut v = Vec::with_capacity(4 * R);
        v.resize(R, 0);
        let roomy = ProjectedRows::new(1, v).unwrap();
        assert_eq!(c.insert(&span(0, 1, 5), roomy).unwrap(), Insert::Bypassed);
        check_invariants(&c);
    }

    /// An oversized insert for an identity already cached leaves the cached entry as it was.
    #[test]
    fn oversized_insert_keeps_the_cached_entry_of_its_identity() {
        let mut c = VisionCache::new(3 * R);
        let calls = Cell::new(0);
        let (old, _) = c.get_or_encode(&span(0, 2, 1), counting(&calls)).unwrap();
        let before = c.stats();
        let mut v = Vec::with_capacity(4 * R);
        v.resize(2 * R, 5);
        let roomy = ProjectedRows::new(2, v).unwrap();
        assert_eq!(c.insert(&span(9, 2, 1), roomy).unwrap(), Insert::Bypassed);
        let s = c.stats();
        assert_eq!(s, before);
        assert_eq!((s.entries, s.resident_bytes), (1, 2 * R as u64));
        assert!(c.get(&span(30, 2, 1)).unwrap().ptr_eq(&old));
        assert_eq!(calls.get(), 1);
        check_invariants(&c);
    }

    #[test]
    fn encoder_errors_and_wrong_row_counts_are_refused() {
        let mut c = VisionCache::new(10 * R);
        let e = c
            .get_or_encode(&span(0, 2, 1), |_| Err(anyhow!("tower failed")))
            .unwrap_err();
        assert!(format!("{e:#}").contains("tower failed"));
        let e = c
            .get_or_encode(&span(0, 2, 1), |_| Ok(rows(3, 0)))
            .unwrap_err();
        assert!(format!("{e:#}").contains("returned 3 rows for a span of 2"));
        assert!(c.is_empty());
        let s = c.stats();
        assert_eq!((s.misses, s.entries), (2, 0));
        // insert checks too.
        assert!(c.insert(&span(0, 2, 1), rows(1, 0)).is_err());
        // A failing span stops a layout; the images before it stay cached.
        let l = ImageLayout::new(100, vec![span(0, 2, 1), span(4, 2, 2)]).unwrap();
        let e = c
            .resolve_layout(l, |s| {
                if s.identity[0] == 2 {
                    Err(anyhow!("bad image"))
                } else {
                    Ok(rows(s.rows, 1))
                }
            })
            .unwrap_err();
        assert!(format!("{e:#}").contains("image span 1 at 4"));
        assert!(c.contains(&[1; 32]) && !c.contains(&[2; 32]));
        check_invariants(&c);
    }

    #[test]
    fn inconsistent_row_count_for_an_identity_is_never_served() {
        let mut c = VisionCache::new(10 * R);
        let calls = Cell::new(0);
        let (a, _) = c.get_or_encode(&span(0, 2, 1), counting(&calls)).unwrap();
        let (b, src) = c.get_or_encode(&span(0, 3, 1), counting(&calls)).unwrap();
        assert_eq!((src, b.rows(), calls.get()), (Source::Encoded, 3, 2));
        assert!(!a.ptr_eq(&b));
        let s = c.stats();
        assert_eq!((s.misses, s.hits, s.entries), (2, 0, 1));
        assert_eq!(s.resident_bytes, 3 * R as u64);
        // The replacement is what is cached now.
        assert!(c.get(&span(7, 3, 1)).unwrap().ptr_eq(&b));
        // Within one layout: both spans get rows of their own count.
        let l = ImageLayout::new(100, vec![span(0, 3, 1), span(5, 2, 1)]).unwrap();
        let r = c.resolve_layout(l, counting(&calls)).unwrap();
        assert_eq!(r.spans.rows()[0].rows(), 3);
        assert_eq!(r.spans.rows()[1].rows(), 2);
        assert_eq!((r.cached, r.encoded), (1, 1));
        let s = c.stats();
        assert_eq!((s.misses, s.hits), (3, 2));
        check_invariants(&c);
    }

    #[test]
    fn residency_lifecycle_and_held_clones() {
        let mut c = VisionCache::new(4 * R);
        let calls = Cell::new(0);
        let (held, _) = c.get_or_encode(&span(0, 3, 1), counting(&calls)).unwrap();
        // The second image evicts the first; the caller's clone outlives eviction.
        c.get_or_encode(&span(0, 3, 2), counting(&calls)).unwrap();
        assert!(!c.contains(&[1; 32]) && c.contains(&[2; 32]));
        assert_eq!(held.bytes()[0], 1);
        assert_eq!(held.len(), 3 * R);
        // Explicit insert replaces an entry of the same identity without double counting.
        assert_eq!(
            c.insert(&span(0, 2, 2), rows(2, 9)).unwrap(),
            Insert::Cached
        );
        assert_eq!(c.resident_bytes(), 2 * R);
        assert!(c.remove(&[2; 32]));
        assert!(!c.remove(&[2; 32]));
        assert_eq!(c.resident_bytes(), 0);
        c.get_or_encode(&span(0, 1, 3), counting(&calls)).unwrap();
        c.clear();
        assert!(c.is_empty());
        let s = c.stats();
        assert_eq!((s.entries, s.resident_bytes), (0, 0));
        assert_eq!((s.evictions, calls.get()), (1, 3));
        check_invariants(&c);
    }

    /// Accounting stays exact over a long mixed sequence, and a budget near usize::MAX cannot overflow.
    #[test]
    fn accounting_holds_under_churn() {
        let mut c = VisionCache::new(7 * R);
        let calls = Cell::new(0);
        for i in 0..200u32 {
            let id = (i * 7 % 13) as u8;
            let n = 1 + u32::from(id) % 4;
            let (r, _) = c.get_or_encode(&span(i, n, id), counting(&calls)).unwrap();
            assert_eq!((r.rows(), r.bytes()[0]), (n, id));
            check_invariants(&c);
        }
        let s = c.stats();
        assert_eq!(s.hits + s.misses, 200);
        assert_eq!(u64::from(calls.get()), s.misses);
        // Every encoded buffer fits the budget, so each miss added one entry.
        assert_eq!(s.misses, s.evictions + s.entries);
        let mut c = VisionCache::new(usize::MAX);
        for id in 0..2 {
            c.get_or_encode(&span(0, 1, id), counting(&calls)).unwrap();
            check_invariants(&c);
        }
        assert_eq!(c.len(), 2);
    }
}
