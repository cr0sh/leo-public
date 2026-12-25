//! Keeps the Engram tables' cached pages where the memory guard counts them. Decoding reads the tables through a shared
//! mapping, so the longer a rank serves, the more of them are resident, on the kernel's active list. The guard counts
//! file cache on the inactive list only ([`leo_lock::mem::VmCounts`]), although it could be reclaimed all the same.
//!
//! At an idle boundary where the budget is short, [`TableCache::give_back`] moves the pages to the inactive list, through
//! the mapping this process reads them by (`leo_model::Model::deactivate_engram_tables`). They stay resident with their
//! contents: nothing is evicted, read again or changed, and the counting rule and the floor are what they were. Pages
//! that only an earlier process read can go back to the active list when free memory runs out, until this process has
//! read them (docs/ops.md section 8, "Warm Engram tables"). A move stops after [`LIMIT`], and the next one goes on from
//! there.

use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use leo_lock::mem::{VmCounts, page_size};
use leo_tp::engram::Deactivated;

use crate::steady::live_counts;

/// The least uncounted file cache worth a move.
const WORTH_MOVING: u64 = 4_000_000_000;

/// How long a move goes on starting pieces of 1 GiB, each of which takes some 10 ms. The engine waits for it, and so does
/// a request that arrives meanwhile; a whole move took up to 1.3 s. A part is enough: when a server refused streams it
/// was 1.1 to 1.4 GB short, with 26 to 29 GB uncounted (docs/ops.md section 8).
const LIMIT: Duration = Duration::from_millis(450);

/// Whether to move the tables' pages, when `uncounted` bytes of file cache are not counted as available. `left` is what
/// was still uncounted when the tables were last moved whole ([`TableCache::settle`]): other files' pages, which a repeat
/// would not move either. Cache that went away since then is no longer in it.
fn due(uncounted: u64, left: &mut u64) -> bool {
    *left = uncounted.min(*left);
    uncounted - *left >= WORTH_MOVING
}

/// What other files leave uncounted, where the next move starts, and whether one failed.
#[derive(Default)]
pub(crate) struct TableCache {
    left: u64,
    /// Each table's piece to start with; none before the first move.
    next: Vec<usize>,
    /// Since the last round of all tables ended: the pieces visited of each, and by how much the moves alone lowered the
    /// uncounted cache.
    round: Vec<usize>,
    gained: i64,
    /// An error was logged: later ones are not.
    failed: bool,
}

impl TableCache {
    /// Moves the tables' pages to the inactive list with `deactivate` (each table's first piece, and when to stop) when
    /// enough file cache is uncounted ([`due`]). The counts after it, a live reading: the usual sample's inactive count
    /// is up to 1 s old and would miss the move. None without a move, or after an error.
    pub(crate) fn give_back(
        &mut self,
        deactivate: impl FnOnce(&[usize], &(dyn Fn() -> bool + Sync)) -> Result<Vec<Deactivated>>,
    ) -> Option<VmCounts> {
        let page = page_size();
        let before = VmCounts::now();
        let uncounted = before.uncounted_file_bytes(page);
        if !due(uncounted, &mut self.left) {
            return None;
        }
        let t = Instant::now();
        let moved = deactivate(&self.next, &|| t.elapsed() >= LIMIT);
        let read = moved.and_then(|moved| {
            // Before the reading: also when that fails, the next move goes on from here.
            self.next = moved.iter().map(|m| m.next).collect();
            let after = live_counts().context("vm_stat gave no counts after a move")?;
            Ok((moved, after))
        });
        match read {
            Ok((moved, after)) => {
                let uncounted_after = after.uncounted_file_bytes(page);
                self.settle(&moved, uncounted, uncounted_after);
                tracing::info!(
                    uncounted_before = uncounted,
                    uncounted_after,
                    available_before = before.available_bytes(page),
                    available_after = after.available_bytes(page),
                    ms = t.elapsed().as_secs_f64() * 1e3,
                    visited = moved.iter().map(|m| m.visited).sum::<usize>(),
                    pieces = moved.iter().map(|m| m.pieces).sum::<usize>(),
                    "Engram table cache given back"
                );
                Some(after)
            }
            Err(e) => {
                self.warn(&e);
                None
            }
        }
    }

    /// After a move that took the uncounted cache from `before` to `after`: what is left is other files' once every table
    /// went all the way round, in one move or in several that together gained less than [`WORTH_MOVING`]. Several that
    /// gained more say nothing about it: table pages may have become active behind them.
    fn settle(&mut self, moved: &[Deactivated], before: u64, after: u64) {
        self.round.resize(moved.len(), 0);
        for (sum, m) in self.round.iter_mut().zip(moved) {
            *sum += m.visited;
        }
        self.gained += before as i64 - after as i64;
        if self.round.iter().zip(moved).any(|(&sum, m)| sum < m.pieces) {
            return;
        }
        let whole = moved.iter().all(|m| m.visited == m.pieces);
        if whole || self.gained < WORTH_MOVING as i64 {
            self.left = after;
        }
        self.round.clear();
        self.gained = 0;
    }

    fn warn(&mut self, e: &anyhow::Error) {
        if !std::mem::replace(&mut self.failed, true) {
            tracing::warn!(
                "the Engram tables' file cache is not given back, so less memory counts as available: {e:#}"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1_000_000_000;

    /// The decisions for `readings` of the uncounted cache, each with what a move at it would leave.
    fn moves(readings: &[(u64, u64)]) -> Vec<bool> {
        let mut left = 0;
        let decide = |&(uncounted, after): &(u64, u64)| {
            let due = due(uncounted, &mut left);
            if due {
                left = after;
            }
            due
        };
        readings.iter().map(decide).collect()
    }

    /// A move that visited so many pieces of each table's 95 and took the uncounted cache from `before` to `after` GB.
    fn moved(cache: &mut TableCache, visited: [usize; 2], before: u64, after: u64) {
        let of = |visited| Deactivated {
            next: 0,
            visited,
            pieces: 95,
        };
        cache.settle(&visited.map(of), before * GB, after * GB);
    }

    #[test]
    fn what_a_whole_move_leaves_is_other_files_and_what_a_short_one_leaves_stays_due() {
        let mut cache = TableCache::default();
        moved(&mut cache, [95, 95], 25, 2);
        assert_eq!(cache.left, 2 * GB);
        moved(&mut cache, [40, 95], 25, 12);
        assert_eq!(cache.left, 2 * GB);
        assert!(due(12 * GB, &mut cache.left));
        // A lower reading still lowers it.
        assert!(!due(GB, &mut cache.left));
        assert_eq!(cache.left, GB);
        // A whole move settles it, whatever the moves before it gained.
        moved(&mut cache, [95, 95], 30, 9);
        assert_eq!(cache.left, 9 * GB);
        assert!(cache.round.is_empty() && cache.gained == 0);
    }

    #[test]
    fn short_moves_settle_what_is_left_only_after_a_round_without_a_gain() {
        // Other files' 10 GB: two moves go round both tables and gain 1 GB. The 3 GB that came between them are no loss.
        let mut cache = TableCache::default();
        moved(&mut cache, [50, 45], 10, 9);
        assert!(due(9 * GB, &mut cache.left));
        moved(&mut cache, [45, 49], 12, 12);
        assert!(due(12 * GB, &mut cache.left), "one table is a piece short");
        moved(&mut cache, [50, 50], 12, 12);
        assert_eq!(cache.left, 12 * GB);
        assert!(!due(12 * GB, &mut cache.left));
        // A round that gained 4 GB does not, although what is left is the same, and the count starts again.
        let mut cache = TableCache::default();
        moved(&mut cache, [50, 50], 14, 12);
        moved(&mut cache, [50, 50], 14, 12);
        assert_eq!(cache.left, 0);
        assert!(due(12 * GB, &mut cache.left));
        moved(&mut cache, [50, 50], 12, 12);
        assert_eq!(cache.left, 0);
        moved(&mut cache, [50, 50], 12, 12);
        assert_eq!(cache.left, 12 * GB);
    }

    #[test]
    fn the_tables_are_moved_when_four_gigabytes_more_than_the_rest_are_uncounted() {
        assert_eq!(moves(&[(0, 0), (4 * GB - 1, 0)]), [false, false]);
        // Warm tables alone: once, then again only when as much is warm again.
        assert_eq!(
            moves(&[(37 * GB, 0), (0, 0), (3 * GB, 0), (4 * GB, 0)]),
            [true, false, false, true]
        );
        // Another file's 10 GB stay active: one move, then none, until the tables grow by 4 GB on top.
        let rest = 10 * GB;
        assert_eq!(
            moves(&[
                (rest, rest),
                (rest, rest),
                (rest + 4 * GB - 1, rest),
                (rest + 4 * GB, rest),
                (rest, rest),
            ]),
            [true, false, false, true, false]
        );
        // The rest shrinks to 2 GB and the uncounted cache grows again from there, not from 10.
        assert_eq!(
            moves(&[(rest, rest), (2 * GB, 0), (6 * GB - 1, 0), (6 * GB, 2 * GB)]),
            [true, false, false, true]
        );
    }
}
