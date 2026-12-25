//! The verify stash and the rollback by m: oMLX's `mtp_partial_rollback` (`MTP:191`-`239`) over Leo's
//! [`Cache`]. After a verify block of R = K + 1 rows at offset `before`, keeping the first m + 1 rows (m accepted
//! drafts) leaves, per layer (docs/dspark.md §3):
//!
//! | slot | after the rollback |
//! |---|---|
//! | 0 offset | `before + m + 1` |
//! | 1 window | rows `[max(0, e - window), e)` of the verify's window block, `e = min(before, window) + m + 1` |
//! | 2, 3 compressed KV, index keys (ratio > 0) | truncated to `(before + m + 1) / ratio` rows |
//! | 4, 5 pending kv, gate (ratio > 1) | `kv[:, cutoff:p]` of the verify's compressor rows, `p = before % ratio + m + 1`, `cutoff = p / ratio * ratio` |
//! | 6 history (layer 0) | the hash of `ids[:, :m + 1]` after the pre-verify history |
//!
//! m = K keeps the verify's caches as they are. Everything stays lazy: slices of the stash and a lazy hash, no
//! host wait (the reference runtime's `lazy_rollback`).

use anyhow::{Result, ensure};
use leo_mlx::{Array, ops};
use leo_tp::engram::EngramHasher;

use crate::Cache;

/// What the rollback needs from one verify block (the reference runtime's `_mtp_draft_stash`): the block's ids, the
/// offset before it, layer 0's pre-verify Engram history, and per layer the verify's window block and compressor rows.
/// It keeps those arrays alive until [`rollback`] consumes it, so keep it only until the cycle's rollback.
#[derive(Clone)]
pub struct VerifyStash {
    /// The block's ids [1, R] (`next_main`, then the K drafts), any integer dtype the hasher takes.
    pub(crate) ids: Array,
    /// The cache offset before the block.
    pub(crate) before: i32,
    /// Layer 0's slot 6 before the block: i64 [1, D], or [1, 0] for a fresh cache (no history yet).
    pub(crate) history: Array,
    /// One entry per layer, in layer order (pushed by the layers' attention).
    pub(crate) layers: Vec<LayerStash>,
}

/// One layer's verify state (the reference runtime's `_mtp_verify_state`).
#[derive(Clone)]
pub(crate) struct LayerStash {
    /// The window block u8 [1, min(before, window) + R, window_row]: the kept window rows, then the R new rows.
    pub window: Array,
    /// The compressor rows (kv, gate) f32 [1, before % ratio + R, head_dim] of a ratio > 1 KV source layer: the
    /// pending rows before the block, then each row's projection; None for every other layer.
    pub compressor: Option<(Array, Array)>,
}

impl VerifyStash {
    /// An empty stash for a block of `ids` [1, R] at `before`, with layer 0's pre-verify history.
    pub(crate) fn new(ids: Array, before: i32, history: Array) -> Self {
        VerifyStash {
            ids,
            before,
            history,
            layers: vec![],
        }
    }

    /// R, the block's rows.
    pub(crate) fn rows(&self) -> i32 {
        self.ids.shape()[1]
    }
}

/// `a[:, lo:hi]` of a [1, n, w] array.
fn rows(a: &Array, lo: i32, hi: i32) -> Result<Array> {
    let s = a.shape();
    ensure!(
        s.len() == 3 && 0 <= lo && lo <= hi && hi <= s[1],
        "rows {lo}..{hi} of {s:?}"
    );
    ops::slice(a, &[0, lo, 0], &[s[0], hi, s[2]], &[1, 1, 1])
}

/// Rolls `cache` back from the verify block of `stash` to its first `m + 1` rows (m accepted drafts, 0 <= m <= K).
/// `window` is the attention window (`Config::window`); `hasher` and `depth` (the history length) re-hash layer 0's
/// Engram history. m = K changes nothing. The cache must be the one the block left (every offset `before + R`).
pub(crate) fn rollback(
    cache: &mut Cache,
    stash: VerifyStash,
    m: usize,
    window: usize,
    hasher: &EngramHasher,
    depth: usize,
) -> Result<()> {
    let r = stash.rows();
    let ids_shape = stash.ids.shape();
    ensure!(
        ids_shape.len() == 2 && ids_shape[0] == 1 && r >= 1,
        "verify ids {ids_shape:?}, expected [1, R]"
    );
    let k = (r - 1) as usize;
    ensure!(m <= k, "rollback to m = {m} of a block of {k} drafts");
    let before = stash.before;
    ensure!(before >= 0, "verify offset {before}");
    ensure!(
        cache.layers.iter().all(|l| l.offset == before + r),
        "rollback of a block of {r} rows at {before}: the cache offsets are {:?}",
        cache.layers.iter().map(|l| l.offset).collect::<Vec<_>>()
    );
    ensure!(
        stash.layers.len() == cache.layers.len(),
        "verify stash of {} layers for a cache of {}",
        stash.layers.len(),
        cache.layers.len()
    );
    let w = i32::try_from(window)?;
    // Every check before the first change: a refused rollback leaves the cache as the block left it.
    for (l, (c, s)) in cache.layers.iter().zip(&stash.layers).enumerate() {
        let block = s.window.shape();
        ensure!(
            block.len() == 3 && block[1] == before.min(w) + r,
            "layer {l}: window block {block:?}, expected {} rows",
            before.min(w) + r
        );
        ensure!(
            c.ratio <= 1 || s.compressor.is_some(),
            "layer {l} (ratio {}): no compressor rows in the verify stash",
            c.ratio
        );
        if c.ratio > 0 {
            let keep = (before + m as i32 + 1) / c.ratio as i32;
            ensure!(
                keep <= c.kv.rows() && keep <= c.index_k.rows(),
                "layer {l}: {} / {} compressed rows, the rollback keeps {keep}",
                c.kv.rows(),
                c.index_k.rows()
            );
        }
    }
    if m == k {
        return Ok(());
    }
    let count = m as i32 + 1;
    let end = before + count;
    let window_end = before.min(w) + count;
    for (c, s) in cache.layers.iter_mut().zip(&stash.layers) {
        c.window = rows(&s.window, (window_end - w).max(0), window_end)?;
        let ratio = i32::try_from(c.ratio)?;
        if ratio > 0 {
            c.kv.truncate(end / ratio)?;
            c.index_k.truncate(end / ratio)?;
        }
        if let (true, Some((kv, gate))) = (ratio > 1, &s.compressor) {
            let projected = before % ratio + count;
            let cutoff = projected / ratio * ratio;
            c.pend_kv = rows(kv, cutoff, projected)?;
            c.pend_gate = rows(gate, cutoff, projected)?;
        }
        c.offset = end;
    }
    let fresh;
    let history = if stash.history.shape().last() == Some(&0) {
        fresh = Array::from_slice(&vec![-1i64; depth], &[1, i32::try_from(depth)?]);
        &fresh
    } else {
        &stash.history
    };
    let accepted = ops::slice(&stash.ids, &[0, 0], &[1, count], &[1, 1])?;
    let (history, _) = hasher.call(&accepted, history)?;
    cache.layers[0].history = history;
    Ok(())
}

#[cfg(test)]
mod tests {
    //! Synthetic stashes on synthetic caches of the reduced config: every layer class (ratio 0 with and without
    //! the Engram history, ratio 2 with pending compressor rows, ratio 1; index-only layers are ratio 0 in the cache),
    //! every R = 2 ..= 6 and every m (and R = 9, 17, 32 at five m each), at offsets before the window is full, at it,
    //! and past it. Each row carries its position (window rows, compressor rows) or its compressed index (slots 2, 3),
    //! so the expected cache is "the rows a plain decode of the m + 1 kept tokens leaves", built independently of the
    //! rollback's slicing.

    use super::*;
    use crate::cache::{Grown, INDEX_PACKING, KV_PACKING, WINDOW_PACKING, packed_width};
    use crate::decode::engram::{HashConsts, compressed_token_map};
    use crate::decode::engram_cfg;
    use crate::dspark::verify::tests::{assert_cache_eq, reduced_dir};
    use crate::{Cache, Config};

    fn same(what: &str, got: &Cache, want: &Cache) {
        assert_cache_eq(what, got, want);
    }
    fn cfg() -> Config {
        Config::from_dir(&reduced_dir()).unwrap()
    }

    /// The reduced model's Engram hash (no table prefetch) and its history length.
    fn hasher(cfg: &Config) -> (EngramHasher, usize) {
        let (map, _) = compressed_token_map(&reduced_dir().join("tokenizer.json")).unwrap();
        let c = HashConsts::new(&engram_cfg(cfg).unwrap(), map).unwrap();
        (c.hasher(&[]).unwrap(), c.depth)
    }

    /// `n` u8 rows of `width` bytes for the stream positions `lo .. lo + n` of `tag` (layer and slot).
    fn u8_rows(tag: usize, lo: i32, n: i32, width: i32) -> Array {
        // Each row: its position's bytes and the tag, then a fill byte of both (cheap in debug builds).
        let mut v = Vec::with_capacity((n * width) as usize);
        for p in lo..lo + n {
            let mut row = vec![((p as usize * 31 + tag * 7) % 251) as u8; width as usize];
            row[..4].copy_from_slice(&p.to_le_bytes());
            row[4..8].copy_from_slice(&(tag as u32).to_le_bytes());
            v.extend_from_slice(&row);
        }
        Array::from_slice(&v, &[1, n, width])
    }

    /// `n` f32 rows of the compressor stream positions `lo .. lo + n` (kv: gate = false).
    fn f32_rows(tag: usize, gate: bool, lo: i32, n: i32, width: i32) -> Array {
        let mut v = Vec::with_capacity((n * width) as usize);
        for p in lo..lo + n {
            let x = p as f32 + tag as f32 * 1e4 + if gate { 0.5 } else { 0.0 };
            v.extend(std::iter::repeat_n(x, width as usize));
        }
        Array::from_slice(&v, &[1, n, width])
    }

    struct Block {
        ids: Vec<u32>,
        history: Array,
    }

    /// The cache and stash a verify of `r` rows at `before` leaves, and the cache a plain decode of `keep` of those
    /// rows would leave (the expected rollback). Slot 2 / 3 grow through `Grown::append` as the compressor does.
    /// `narrow`: 8-byte packed rows and 4-wide pending rows (the rollback slices rows only; full widths make the
    /// debug-build comparisons slow), else the model's widths.
    #[allow(clippy::too_many_arguments)]
    fn synthetic(
        cfg: &Config,
        narrow: bool,
        before: i32,
        r: i32,
        keep: i32,
        b: &Block,
        hasher: &EngramHasher,
        depth: usize,
    ) -> (Cache, VerifyStash, Cache) {
        let w = cfg.window() as i32;
        let (head, index) = (cfg.head_dim(), cfg.index_head_dim());
        let (wrow, kvrow, ixrow, hd) = if narrow {
            (8, 8, 8, 4)
        } else {
            (
                packed_width(WINDOW_PACKING, head),
                packed_width(KV_PACKING, head),
                packed_width(INDEX_PACKING, index),
                head as i32,
            )
        };
        let ids = Array::from_slice(&b.ids, &[1, r]);
        let mut stash = VerifyStash::new(ids, before, b.history.clone());
        let mut after = Cache::new(cfg);
        let mut want = Cache::new(cfg);
        let end = before + keep;
        for (l, (c, e)) in after
            .layers
            .iter_mut()
            .zip(want.layers.iter_mut())
            .enumerate()
        {
            let ratio = c.ratio as i32;
            let kept = before.min(w);
            let window = u8_rows(10 * l + 1, before - kept, kept + r, wrow);
            c.window = rows(&window, (kept + r - w).max(0), kept + r).unwrap();
            e.window = u8_rows(10 * l + 1, end - end.min(w), end.min(w), wrow);
            let mut compressor = None;
            if ratio > 0 {
                let (old, new) = (before / ratio, (before + r) / ratio);
                for (g, e, slot, row) in [
                    (&mut c.kv, &mut e.kv, 2, kvrow),
                    (&mut c.index_k, &mut e.index_k, 3, ixrow),
                ] {
                    let tag = 10 * l + slot;
                    *g = Grown::new(u8_rows(tag, 0, old, row));
                    g.append(&u8_rows(tag, old, new - old, row), old).unwrap();
                    *e = Grown::new(u8_rows(tag, 0, end / ratio, row));
                }
            }
            if ratio > 1 {
                let first = before - before % ratio;
                let n = before % ratio + r;
                let (kv, gate) = (
                    f32_rows(l, false, first, n, hd),
                    f32_rows(l, true, first, n, hd),
                );
                let last = (before + r) / ratio * ratio;
                c.pend_kv = f32_rows(l, false, last, before + r - last, hd);
                c.pend_gate = f32_rows(l, true, last, before + r - last, hd);
                let done = end / ratio * ratio;
                e.pend_kv = f32_rows(l, false, done, end - done, hd);
                e.pend_gate = f32_rows(l, true, done, end - done, hd);
                compressor = Some((kv, gate));
            }
            c.offset = before + r;
            e.offset = end;
            stash.layers.push(LayerStash { window, compressor });
        }
        // Layer 0's history: the verify hashes the whole block, the decode of `keep` tokens hashes those.
        let fresh = Array::from_slice(&vec![-1i64; depth], &[1, depth as i32]);
        let start = if b.history.shape()[1] == 0 {
            &fresh
        } else {
            &b.history
        };
        let hash = |n: i32| {
            hasher
                .call(&Array::from_slice(&b.ids[..n as usize], &[1, n]), start)
                .unwrap()
                .0
        };
        after.layers[0].history = hash(r);
        want.layers[0].history = hash(keep);
        (after, stash, want)
    }

    /// A block's ids and a pre-verify history (the hash of a few ids, or fresh at offset 0).
    fn block(before: i32, r: i32, hasher: &EngramHasher, depth: usize) -> Block {
        let ids: Vec<u32> = (0..r as u32)
            .map(|j| 1000 + 7919 * (before as u32 + j) % 120000)
            .collect();
        let history = if before == 0 {
            Array::from_slice::<i64>(&[], &[1, 0])
        } else {
            let fresh = Array::from_slice(&vec![-1i64; depth], &[1, depth as i32]);
            let prompt: Vec<u32> = (0..before.min(5) as u32).map(|j| 300 + 13 * j).collect();
            hasher
                .call(
                    &Array::from_slice(&prompt, &[1, prompt.len() as i32]),
                    &fresh,
                )
                .unwrap()
                .0
        };
        Block { ids, history }
    }

    /// Offsets: fresh, window filling, filling up to and past the window edge in the block, full, a pending
    /// compressor row before the block (odd), and a long context.
    const BEFORE: [i32; 8] = [0, 3, 40, 125, 127, 128, 301, 1101];

    #[test]
    fn rollback_every_layer_class_and_m() {
        let _g = leo_mlx::test::gpu_lock();
        let cfg = cfg();
        // the layer classes this covers
        assert_eq!(cfg.ratio(0), 0);
        assert_eq!(cfg.ratio(2), 2);
        assert_eq!(cfg.ratio(20), 1);
        assert!(cfg.index_source_layers().contains(&24) && cfg.ratio(24) == 0);
        let (hasher, depth) = hasher(&cfg);
        for before in BEFORE {
            // every m of the serving blocks; the wide blocks (to the verify's 32 rows) at the ends and the middle
            let blocks = (2..=6).map(|r| (r, (0..r as usize).collect::<Vec<_>>()));
            let wide = [9, 17, 32].map(|r| {
                (
                    r,
                    vec![0, 1, r as usize / 2, r as usize - 2, r as usize - 1],
                )
            });
            for (r, ms) in blocks.chain(wide) {
                let b = block(before, r, &hasher, depth);
                for m in ms {
                    let what = format!("before {before} R {r} m {m}");
                    let (mut cache, stash, want) =
                        synthetic(&cfg, true, before, r, m as i32 + 1, &b, &hasher, depth);
                    let kept = cache.clone();
                    rollback(&mut cache, stash, m, cfg.window(), &hasher, depth).unwrap();
                    if m + 1 == r as usize {
                        // m = K: the verify's cache, untouched
                        same(&what, &cache, &kept);
                    }
                    same(&what, &cache, &want);
                }
            }
        }
    }

    /// At the model's widths the rolled-back cache obeys the snapshot shape rules (window min(offset, w) rows, slots
    /// 2 / 3 offset / ratio, 4 / 5 offset % ratio): it saves and loads back unchanged.
    #[test]
    fn rollback_full_width_round_trips() {
        let _g = leo_mlx::test::gpu_lock();
        let cfg = cfg();
        let (hasher, depth) = hasher(&cfg);
        let dir = tempfile::tempdir().unwrap();
        for (before, r, m) in [(301, 6, 2), (40, 3, 0), (1101, 5, 3)] {
            let what = format!("before {before} R {r} m {m}");
            let b = block(before, r, &hasher, depth);
            let (mut cache, stash, want) =
                synthetic(&cfg, false, before, r, m as i32 + 1, &b, &hasher, depth);
            rollback(&mut cache, stash, m, cfg.window(), &hasher, depth).unwrap();
            same(&what, &cache, &want);
            let p = dir.path().join("rollback.safetensors");
            cache.save(&p).unwrap();
            same(&what, &Cache::load_with(&p, &cfg).unwrap(), &want);
        }
    }

    /// The rollback's slot 2 / 3 truncation keeps the growth chain: the next append continues in place.
    #[test]
    fn rollback_keeps_the_growth_chain() {
        let _g = leo_mlx::test::gpu_lock();
        let cfg = cfg();
        let (hasher, depth) = hasher(&cfg);
        let b = block(301, 6, &hasher, depth);
        let (mut cache, stash, _) = synthetic(&cfg, true, 301, 6, 1, &b, &hasher, depth);
        let cap = cache.layers[2].kv.capacity_rows();
        assert!(cap.is_some());
        rollback(&mut cache, stash, 0, cfg.window(), &hasher, depth).unwrap();
        assert_eq!(cache.layers[2].kv.capacity_rows(), cap);
        assert_eq!(cache.layers[2].kv.rows(), 302 / 2);
    }

    #[test]
    fn rollback_rejects_bad_input() {
        let _g = leo_mlx::test::gpu_lock();
        let cfg = cfg();
        let (hasher, depth) = hasher(&cfg);
        let b = block(300, 4, &hasher, depth);
        let fresh = || synthetic(&cfg, true, 300, 4, 1, &b, &hasher, depth);
        let err = |c: &mut Cache, s: VerifyStash, m: usize| {
            format!(
                "{:#}",
                rollback(c, s, m, cfg.window(), &hasher, depth).unwrap_err()
            )
        };
        // m > K
        let (mut c, s, _) = fresh();
        assert!(err(&mut c, s, 4).contains("m = 4"));
        // a cache the block did not leave
        let (mut c, s, _) = fresh();
        c.layers[5].offset -= 1;
        assert!(err(&mut c, s, 1).contains("offsets"));
        // a stash without every layer
        let (mut c, mut s, _) = fresh();
        s.layers.pop();
        assert!(err(&mut c, s, 1).contains("layers"));
        // a ratio-2 layer without its compressor rows
        let (mut c, mut s, _) = fresh();
        s.layers[2].compressor = None;
        assert!(err(&mut c, s, 1).contains("compressor"));
        // a window block of the wrong length
        let (mut c, mut s, _) = fresh();
        s.layers[7].window = rows(&s.layers[7].window, 1, 128 + 4).unwrap();
        let before = c.clone();
        assert!(err(&mut c, s, 1).contains("window block"));
        // a refused rollback changes nothing (layers 0 - 6 come before the bad one)
        same("refused", &c, &before);
        // a compressed slot shorter than the kept rows
        let (mut c, s, _) = fresh();
        c.layers[20].index_k.truncate(100).unwrap();
        assert!(err(&mut c, s, 1).contains("compressed rows"));
    }
}
