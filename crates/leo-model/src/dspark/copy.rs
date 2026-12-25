//! Context-copy drafts (prompt lookup), a port of oMLX's `ContextCopy` (`omlx:patches/mlx_lm_mtp/context_copy.py`)
//! as the reference runtime's DSpark cycle uses it on DeepSeek-V4.1 (`wide_window` false: no 16-row verify windows, so
//! copies are at most 7 tokens and `observe`'s wide flag never matters).
//!
//! When the text being written repeats something already in the context, the tokens that followed the earlier
//! occurrence are proposed as drafts. Matching: a 3-gram index over the committed tokens (prompt + emitted), the
//! longest backward match of the tail up to 64 tokens among the 32 most recent occurrences of its last 3-gram
//! (the most recent wins ties), at least 12 tokens to copy, and a pause of 8 proposals after 4 copy cycles in a row
//! whose first token missed. The verify checks every draft, so copies change acceptance only, never tokens.
//!
//! The driver's rule (`batch_generator._context_copy_drafts` with a DSpark host, `BG:4531`-`4578`): with
//! `room = tokens left after this cycle − 1`, propose `min(room, depth)` tokens; only a copy of exactly `depth`
//! tokens replaces the draft block ([`ContextCopy::drafts`]).

use std::collections::HashMap;

const MAX_MATCH: usize = 64;
const ENTER_MATCH: usize = 12;
const MIN_COPY: usize = 2;
const CANDIDATES: usize = 32;
const MISSES_BEFORE_QUIET: u32 = 4;
const QUIET_CYCLES: u32 = 8;
/// A copy proposes at most this many tokens (oMLX's `_NARROW_COPY`).
const NARROW_COPY: usize = 7;
/// Token ids pack into 20 bits each of a 3-gram key (oMLX's `_KEY_BITS`).
const KEY_BITS: u32 = 20;

fn key(a: u32, b: u32, c: u32) -> u64 {
    (u64::from(a) << (2 * KEY_BITS)) | (u64::from(b) << KEY_BITS) | u64::from(c)
}

/// Suffix lookup over one request's committed tokens (oMLX's `ContextCopy(wide_window=False)`).
#[derive(Clone, Debug, Default)]
pub struct ContextCopy {
    ids: Vec<u32>,
    /// The 3-gram end positions of the history the index was built from, ascending per key (oMLX's stably
    /// sorted `_sorted_keys` / `_sorted_ends`).
    built: HashMap<u64, Vec<usize>>,
    /// The end positions of the 3-grams appended since, in order.
    recent: HashMap<u64, Vec<usize>>,
    misses: u32,
    quiet: u32,
}

impl ContextCopy {
    pub fn new() -> Self {
        Self::default()
    }

    fn rebuild(&mut self, history: &[u32]) {
        self.ids = history.to_vec();
        self.recent.clear();
        self.built.clear();
        for end in 2..history.len() {
            let k = key(history[end - 2], history[end - 1], history[end]);
            self.built.entry(k).or_default().push(end);
        }
    }

    /// Indexes `history + committed`; true when the index was rebuilt. `history` is the request's tokens before
    /// this cycle's emits: normally the index holds exactly it (the previous call appended the same tokens); any
    /// other history (the first call) rebuilds from it.
    pub fn extend(&mut self, history: &[u32], committed: &[u32]) -> bool {
        let rebuilt = self.ids.len() != history.len()
            || (!self.ids.is_empty() && self.ids.last() != history.last());
        if rebuilt {
            self.rebuild(history);
        }
        for &token in committed {
            self.ids.push(token);
            let end = self.ids.len() - 1;
            if end >= 2 {
                let k = key(self.ids[end - 2], self.ids[end - 1], token);
                self.recent.entry(k).or_default().push(end);
            }
        }
        rebuilt
    }

    /// The tokens that followed the longest earlier match (≥ 12) of the tail, at most `min(limit, 7)`; empty when
    /// there is none, the copy would be shorter than 2, or the proposer pauses. `limit` may be negative (no room).
    pub fn propose(&mut self, limit: i64) -> Vec<u32> {
        if self.quiet > 0 {
            self.quiet -= 1;
            return vec![];
        }
        let ids = &self.ids;
        let n = ids.len();
        if limit < MIN_COPY as i64 || n <= ENTER_MATCH {
            return vec![];
        }
        let k = key(ids[n - 3], ids[n - 2], ids[n - 1]);
        // Newest first; the tail's own entry is skipped below.
        let mut candidates: Vec<usize> = self
            .recent
            .get(&k)
            .map(|v| v.iter().rev().copied().collect())
            .unwrap_or_default();
        if candidates.len() < CANDIDATES
            && let Some(ends) = self.built.get(&k)
        {
            let take = (CANDIDATES - candidates.len()).min(ends.len());
            candidates.extend(ends[ends.len() - take..].iter().rev());
        }
        let (mut best_end, mut best_len) = (0, 0);
        let tail = n - 1;
        for &end in candidates.iter().take(CANDIDATES) {
            if end >= tail {
                continue;
            }
            let mut length = 3;
            let cap = MAX_MATCH.min(end + 1);
            while length < cap && ids[end - length] == ids[tail - length] {
                length += 1;
            }
            if length > best_len {
                (best_end, best_len) = (end, length);
                if length == MAX_MATCH {
                    break;
                }
            }
        }
        if best_len < ENTER_MATCH {
            return vec![];
        }
        let take = usize::try_from(limit).unwrap_or(0).min(NARROW_COPY);
        let copied = &ids[best_end + 1..(best_end + 1 + take).min(n)];
        if copied.len() >= MIN_COPY {
            copied.to_vec()
        } else {
            vec![]
        }
    }

    /// A copy cycle's outcome: `accepted` of `drafted` copied tokens. Four copy cycles in a row with none accepted
    /// pause the proposer for 8 proposals.
    pub fn observe(&mut self, accepted: usize, _drafted: usize) {
        if accepted > 0 {
            self.misses = 0;
            return;
        }
        self.misses += 1;
        if self.misses >= MISSES_BEFORE_QUIET {
            self.misses = 0;
            self.quiet = QUIET_CYCLES;
        }
    }

    /// The DSpark cycle's copy (`_context_copy_drafts`, block = depth): indexes `history + committed`, proposes
    /// `min(room, depth)` tokens with `room` = `left` (tokens the request may still emit after `committed`) − 1,
    /// and returns the copy only when it has exactly `depth` tokens.
    pub fn drafts(
        &mut self,
        history: &[u32],
        committed: &[u32],
        left: usize,
        depth: usize,
    ) -> Option<Vec<u32>> {
        self.extend(history, committed);
        let room = i64::try_from(left).unwrap_or(i64::MAX) - 1;
        let copied = self.propose(room.min(i64::try_from(depth).unwrap_or(i64::MAX)));
        (copied.len() == depth).then_some(copied)
    }
}
