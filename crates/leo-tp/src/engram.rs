//! The Engram CPU-stream ops (cpp/tp/engram.cpp): the n-gram hash and the table row read, MLX graph nodes on
//! the CPU stream that run when their lazy inputs are ready, and the prefill's stager of rows read ahead of their
//! ops (cpp/tp/engram_stage.h).
//!
//! Everything checkable when a node is built is checked here (shapes, dtypes, constants, table ranges); the ops
//! abort the process on what only evaluation sees (a token outside the token map, a row id outside the table).

use std::path::Path;
use std::time::Duration;

use anyhow::{Result, anyhow, ensure};
use cxx::UniquePtr;
use leo_mlx::{Array, Dtype};
use leo_mlx_sys::{shim, tp as ffi};

pub use leo_mlx_sys::tp::EngramStageCounters;

fn arrays(l: UniquePtr<shim::ArrayList>) -> Result<Vec<Array>> {
    (0..shim::list_len(&l))
        .map(|i| Ok(Array::from_ffi(shim::list_get(&l, i)?)))
        .collect()
}

fn elements(a: &Array) -> Result<i64> {
    a.shape().iter().try_fold(1i64, |n, &d| {
        n.checked_mul(i64::from(d))
            .ok_or_else(|| anyhow!("shape overflows"))
    })
}

/// The row op's ids: i64, N >= 1 elements, N fitting an i32.
fn check_ids(ids: &Array) -> Result<()> {
    ensure!(
        ids.dtype() == Dtype::I64,
        "Engram row ids are {:?}, not i64",
        ids.dtype()
    );
    let n = elements(ids)?;
    ensure!(
        n >= 1 && i32::try_from(n).is_ok(),
        "Engram row ids: {n} elements"
    );
    Ok(())
}

/// The row op's outputs: (weights, scales).
fn pair(mut v: Vec<Array>) -> Result<(Array, Array)> {
    let s = v.pop().expect("two outputs");
    let w = v.pop().expect("two outputs");
    Ok((w, s))
}

/// What one [`EngramRows::deactivate`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Deactivated {
    /// The piece to start the next one with.
    pub next: usize,
    /// The pieces it visited, of `pieces`: all of them unless it was stopped.
    pub visited: usize,
    pub pieces: usize,
}

/// Visits each of `pieces` once, from `start` on and around the end, until `stop`, asked before each.
fn go_round(
    pieces: usize,
    start: usize,
    stop: &dyn Fn() -> bool,
    mut visit: impl FnMut(usize) -> Result<()>,
) -> Result<Deactivated> {
    let at = |i: usize| (start + i) % pieces.max(1);
    let mut visited = 0;
    while visited < pieces && !stop() {
        visit(at(visited))?;
        visited += 1;
    }
    Ok(Deactivated {
        next: at(visited),
        visited,
        pieces,
    })
}

/// Per rank, across all tables. Covers both payload and the direct-mapped index.
pub const RETAINED_BYTES: usize = 480_000_000;
/// One Engram table: the float8 weight rows and E8M0 scale rows of a safetensors file, read from an mmap.
pub struct EngramRows {
    raw: UniquePtr<ffi::EngramRows>,
    rows: i64,
}

// SAFETY: the mmap is immutable. Retained rows are copied in and out under the table's mutex.
unsafe impl Send for EngramRows {}
unsafe impl Sync for EngramRows {}

impl EngramRows {
    /// `w_*`: byte offset, rows and bytes per row of the weight tensor in the file; `s_*`: the same for the scales.
    /// Both tensors have the same rows, positive row sizes, and lie inside the file.
    pub fn open(path: &Path, w: (i64, i64, i64), s: (i64, i64, i64)) -> Result<Self> {
        Self::open_retained(path, w, s, 0)
    }

    /// As [`Self::open`], with a bounded ring of exchanged rows (including its index).
    pub fn open_retained(
        path: &Path,
        (w_off, w_rows, w_rowbytes): (i64, i64, i64),
        (s_off, s_rows, s_rowbytes): (i64, i64, i64),
        cap: usize,
    ) -> Result<Self> {
        let len = i64::try_from(std::fs::metadata(path)?.len())?;
        ensure!(
            w_rows == s_rows && w_rows > 0,
            "{}: {w_rows} weight rows vs {s_rows} scale rows",
            path.display()
        );
        for (what, off, rowbytes) in [("weight", w_off, w_rowbytes), ("scale", s_off, s_rowbytes)] {
            let end = w_rows
                .checked_mul(rowbytes)
                .and_then(|n| n.checked_add(off));
            ensure!(
                off >= 0
                    && rowbytes > 0
                    && i32::try_from(rowbytes).is_ok()
                    && end.is_some_and(|e| e <= len),
                "{}: {what} tensor (offset {off}, {w_rows} rows of {rowbytes} B) is not inside the {len} B file",
                path.display()
            );
        }
        let p = path
            .to_str()
            .ok_or_else(|| anyhow!("{}: not UTF-8", path.display()))?;
        Ok(Self {
            raw: ffi::engram_rows_new(p, w_off, w_rows, w_rowbytes, s_off, s_rowbytes, cap)?,
            rows: w_rows,
        })
    }

    /// Enqueue the peer's actual rows from this table's rank-major gathered
    /// buffers. `ids` names exactly those rows starting at `start`, excluding padding.
    pub fn retain(&self, ids: &[i64], start: usize, w: &Array, s: &Array) -> Result<()> {
        ensure!(
            ids.iter().all(|id| (0..self.rows).contains(id)),
            "invalid retained Engram ids"
        );
        if !ids.is_empty() {
            let done = Array::from_ffi(ffi::engram_retain(
                &self.raw,
                ids,
                start,
                w.as_ffi(),
                s.as_ffi(),
            )?);
            leo_mlx::async_eval(&[&done])?;
        }
        Ok(())
    }

    /// Allocated cache storage, including its index, and rows copied from it.
    pub fn retained_bytes(&self) -> usize {
        ffi::engram_retained_bytes(&self.raw)
    }
    pub fn retained_hits(&self) -> usize {
        ffi::engram_retained_hits(&self.raw)
    }
    /// Moves the file's cached pages to the kernel's inactive list, where they count as available memory
    /// (`leo_lock::mem`). They stay cached: nothing is evicted, read or changed, and rows may be read meanwhile. It
    /// goes through this table's own mapping: the advice clears the marks of use only of pages that are mapped there, so
    /// of this table's reads. Pages that only an earlier process read move too, but keep their marks, and under memory
    /// pressure the kernel puts pages still marked back on the active list, which is not counted.
    ///
    /// Once round the file in pieces of 1 GiB, from piece `start` on, until `stop`, asked before each piece.
    pub fn deactivate(&self, start: usize, stop: &dyn Fn() -> bool) -> Result<Deactivated> {
        go_round(ffi::engram_rows_pieces(&self.raw), start, stop, |piece| {
            Ok(ffi::engram_rows_deactivate(&self.raw, piece)?)
        })
    }
    /// Rows of the table.
    pub fn rows(&self) -> i64 {
        self.rows
    }

    /// ids (i64, N >= 1 elements, e.g. [1, 1, N] or the hash's [1, T, D*H]) -> (weights u8 [N, w_rowbytes],
    /// scales f32 [N, s_rowbytes], E8M0 decoded bit-exactly). Every id must be below `rows()`.
    pub fn call(&self, ids: &Array) -> Result<(Array, Array)> {
        check_ids(ids)?;
        pair(arrays(ffi::engram_rows_call(&self.raw, ids.as_ffi())?)?)
    }

    /// [`Self::call`] on the ids of several arrays, at least one, as one row op: its rows are the arrays' in order.
    /// Each array is [1, R_i, E] with one E, as the hash returns them. They are joined on the CPU stream, so nothing
    /// waits for the GPU between the hash and the row op.
    pub fn call_joined(&self, ids: &[&Array]) -> Result<(Array, Array)> {
        ensure!(!ids.is_empty(), "Engram row ids: no arrays");
        let entries = ids[0].shape().last().copied().unwrap_or(0);
        let mut l = shim::list_new();
        for a in ids {
            check_ids(a)?;
            let s = a.shape();
            ensure!(
                s.len() == 3 && s[0] == 1 && s[2] == entries,
                "Engram row ids to join: {s:?}, expected [1, R, {entries}]"
            );
            shim::list_push(l.pin_mut(), a.as_ffi());
        }
        pair(arrays(ffi::engram_rows_call_joined(&self.raw, &l)?)?)
    }

    /// [`Self::call`] with the job `stager` holds for this table and `key`, if any, taken from it: rows read into
    /// that job's staging are copied from there, the others from the mmap (the same bytes), and the op skips the
    /// page advice once the job is done; the job's remaining reads stop once the op has copied. Only a job staged
    /// for this very table (the `EngramRows` the stager was made with) is used; without one this is [`Self::call`].
    pub fn call_staged(
        &self,
        ids: &Array,
        stager: &EngramStager,
        key: i64,
    ) -> Result<(Array, Array)> {
        self.call_prefill(ids, stager, key, false)
    }

    /// [`Self::call_staged`]; with `owned` (a split read) the op bypasses retained rows, even without a job, and copies
    /// its job's rows beside the stager's thread instead of advising its rows' pages: it waits until the job is laid
    /// out, at most 350 ms from its start on the CPU stream, then reads what the thread has not begun. What is missing
    /// after that (the rows the thread has in hand, or all without a layout) it advises and copies from the mmap.
    pub fn call_prefill(
        &self,
        ids: &Array,
        stager: &EngramStager,
        key: i64,
        owned: bool,
    ) -> Result<(Array, Array)> {
        check_ids(ids)?;
        pair(arrays(ffi::engram_rows_call_staged(
            &self.raw,
            ids.as_ffi(),
            &stager.raw,
            key,
            owned,
        )?)?)
    }
}

/// The prefill's Engram rows read ahead of their ops (cpp/tp/engram_stage.h): one thread reads each staged job's
/// distinct rows, job after job, into memory the job keeps until its op ([`EngramRows::call_staged`]) has copied
/// them: in ascending order and chunks of 128 rows, it advises the pages of the next chunks and copies the rows from
/// the table's own mapping. A split read's op ([`EngramRows::call_prefill`]) copies chunks beside it. The stager holds
/// at most `cap` jobs no op has taken (the oldest is dropped past that) and at most 2 * `cap` jobs alive in all
/// (taken, untaken or being read; a further stage is declined). A job holds 264 B per distinct row, a byte per chunk
/// and 8 B per input id. Dropping the stager drops the queued work, stops the reading before its next row and joins the
/// thread.
pub struct EngramStager {
    raw: UniquePtr<ffi::EngramStager>,
}

// SAFETY: the stager's state is behind its own mutex and atomics.
unsafe impl Send for EngramStager {}
unsafe impl Sync for EngramStager {}

impl EngramStager {
    /// A stager of `tables` (indexed as given), keeping at most `cap` untaken jobs. Fails when its thread cannot be
    /// started, and for a `cap` outside [1, 1024].
    pub fn new(tables: &[&EngramRows], cap: usize) -> Result<Self> {
        let mut t = ffi::engram_tables_new();
        for r in tables {
            ffi::engram_tables_push(t.pin_mut(), &r.raw);
        }
        Ok(Self {
            raw: ffi::engram_stager_new(&t, cap)?,
        })
    }

    /// Starts reading table `table`'s rows of `ids` (ids outside the table are skipped) for the op keyed `key`
    /// (the prefill passes the chunk's position); returns at once. A job already staged for (`table`, `key`) is
    /// replaced.
    pub fn stage(&self, table: usize, key: i64, ids: &[i64]) {
        if let Ok(t) = i32::try_from(table) {
            ffi::engram_stager_stage(&self.raw, t, key, ids, false);
        }
    }

    /// [`Self::stage`] of a job for the next run (a prefill's next slice, staged in this run's tail): it survives
    /// this run's [`Self::clear_keeping_carried`] and is an ordinary untaken job of the next run, which takes it,
    /// [`Self::discard`]s it or drops it at its own end. True when the job was queued (false: declined at the live
    /// bound, a table the stager does not have, or no ids).
    pub fn carry(&self, table: usize, key: i64, ids: &[i64]) -> bool {
        i32::try_from(table).is_ok_and(|t| ffi::engram_stager_stage(&self.raw, t, key, ids, true))
    }

    /// Ends a run's staging: drops every job no op has taken and stops the remaining reads of every job, taken ones
    /// included (an op that still runs copies what was read and takes the rest from the mmap).
    pub fn clear(&self) {
        ffi::engram_stager_clear(&self.raw, false);
    }

    /// [`Self::clear`], except the untaken jobs [`Self::carry`] staged since the last clear: they read on, for the
    /// next run (whose own end drops them if it takes none).
    pub fn clear_keeping_carried(&self) {
        ffi::engram_stager_clear(&self.raw, true);
    }

    /// Drops the untaken job staged for (`table`, `key`), if any, and stops its reads; true when there was one.
    pub fn discard(&self, table: usize, key: i64) -> bool {
        i32::try_from(table).is_ok_and(|t| ffi::engram_stager_discard(&self.raw, t, key))
    }

    /// The requests in line to prefill, by id: the pages still to be read ahead for any other one ([`Self::ahead`])
    /// are dropped.
    pub fn set_line(&self, ids: &[u64]) {
        ffi::engram_stager_set_line(&self.raw, ids);
    }

    /// Brings the pages of table `table`'s `rows` (ascending, inside the table) into the file cache while no job is
    /// queued, for request `id`; returns at once. Stages nothing. Ignored unless `id` is in line.
    pub fn ahead(&self, id: u64, table: usize, rows: &[i64]) {
        if let Ok(t) = i32::try_from(table) {
            ffi::engram_stager_ahead(&self.raw, id, t, rows);
        }
    }

    /// Jobs staged and not yet taken by an op.
    pub fn untaken(&self) -> usize {
        ffi::engram_stager_untaken(&self.raw)
    }

    /// Waits until no job is queued or being read and nothing is left to read ahead, at most `timeout`; true when idle.
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let ms = i32::try_from(timeout.as_millis()).unwrap_or(i32::MAX);
        ffi::engram_stager_wait_idle(&self.raw, ms)
    }

    /// The counters since the stager was made.
    pub fn counters(&self) -> EngramStageCounters {
        ffi::engram_stager_counters(&self.raw)
    }
}

/// Test hook: makes every stager's reader in this process fail as `mode` says (0 none, 1 it fails at the middle one of
/// a job's rows, 2 it sleeps 20 ms between the weights and the scales of each row, 3 it holds a job before its layout
/// until the mode changes, at most 10 s, and pages read ahead between their advice and their reads, 4 it fails before a
/// job is laid out, 5 page advice fails, 6 it holds the middle one of a job's rows half copied until the mode changes,
/// at most 10 s). All but 5 act on the reader only, not on the rows an op copies itself. For tests only.
#[doc(hidden)]
pub fn stage_test_fault(mode: i32) {
    ffi::engram_stage_test_fault(mode);
}

/// Test hook: the longest a split read's op waits for its job's layout, in this process (350 ms unless set). For tests
/// only.
#[doc(hidden)]
pub fn stage_test_wait(ms: i32) {
    ffi::engram_stage_test_wait(ms);
}

/// The Engram n-gram hash (oMLX's NgramHash for B = 1).
pub struct EngramHasher {
    raw: UniquePtr<ffi::EngramHasher>,
    depth: i32,
}

// SAFETY: the hash constants are immutable after construction.
unsafe impl Send for EngramHasher {}
unsafe impl Sync for EngramHasher {}

impl EngramHasher {
    /// multipliers [L, D+1], primes [L, D, H] (all positive), offsets [L, D*H] (row-major); `prefetch`: one table per
    /// layer whose rows the hash madvises at once, or none.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        token_map: &[i64],
        multipliers: &[i64],
        primes: &[i64],
        offsets: &[i64],
        pad_id: i64,
        layers: i32,
        depth: i32,
        heads: i32,
        prefetch: &[&EngramRows],
    ) -> Result<Self> {
        ensure!(
            layers > 0 && depth > 0 && heads > 0,
            "Engram hash: layers {layers}, depth {depth}, heads {heads}"
        );
        ensure!(!token_map.is_empty(), "Engram hash: empty token map");
        let (l, d, h) = (layers as usize, depth as usize, heads as usize);
        let want = |what: &str, got: usize, n: Option<usize>| {
            ensure!(
                n == Some(got),
                "Engram hash: {got} {what} for {layers} layers, depth {depth}, {heads} heads"
            );
            Ok(())
        };
        want("multipliers", multipliers.len(), l.checked_mul(d + 1))?;
        let ldh = l.checked_mul(d).and_then(|n| n.checked_mul(h));
        want("primes", primes.len(), ldh)?;
        want("offsets", offsets.len(), ldh)?;
        ensure!(
            primes.iter().all(|&p| p > 0),
            "Engram hash: primes must be positive"
        );
        ensure!(
            prefetch.is_empty() || prefetch.len() == l,
            "Engram hash: {} prefetch tables for {layers} layers",
            prefetch.len()
        );
        let mut t = ffi::engram_tables_new();
        for r in prefetch {
            ffi::engram_tables_push(t.pin_mut(), &r.raw);
        }
        Ok(Self {
            raw: ffi::engram_hasher_new(
                token_map,
                multipliers,
                primes,
                offsets,
                pad_id,
                layers,
                depth,
                heads,
                &t,
            )?,
            depth,
        })
    }

    /// (tokens [1, T], T >= 1, of u8 / u16 / u32 / i32 / i64; history [1, D] i64) -> (new history [1, D], ids
    /// [1, T, D*H] i64 per layer). Every token must be inside the token map.
    pub fn call(&self, tokens: &Array, history: &Array) -> Result<(Array, Vec<Array>)> {
        ensure!(
            matches!(
                tokens.dtype(),
                Dtype::U8 | Dtype::U16 | Dtype::U32 | Dtype::I32 | Dtype::I64
            ),
            "Engram tokens are {:?}",
            tokens.dtype()
        );
        let ts = tokens.shape();
        ensure!(
            ts.len() == 2 && ts[0] == 1 && ts[1] >= 1,
            "Engram tokens have shape {ts:?}, not [1, T]"
        );
        ensure!(
            history.dtype() == Dtype::I64 && history.shape() == [1, self.depth],
            "Engram history is {:?} {:?}, not i64 [1, {}]",
            history.dtype(),
            history.shape(),
            self.depth
        );
        let mut v = arrays(ffi::engram_hasher_call(
            &self.raw,
            tokens.as_ffi(),
            history.as_ffi(),
        )?)?;
        let ids = v.split_off(1);
        Ok((v.pop().expect("history output"), ids))
    }
}

/// Now in ns of the native timeline's clock (`leo_mlx_sys::tp::timeline_now_ns`).
pub fn now_ns() -> u64 {
    ffi::timeline_now_ns()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pieces visited of 5 from `start` when `stop` says so before the one after `most`, and what it returns.
    fn from(start: usize, most: usize) -> (Vec<usize>, (usize, usize)) {
        let seen = std::cell::RefCell::new(vec![]);
        let stop = || seen.borrow().len() >= most;
        let visit = |i| {
            seen.borrow_mut().push(i);
            Ok(())
        };
        let d = go_round(5, start, &stop, visit).unwrap();
        assert_eq!(d.pieces, 5);
        (seen.into_inner(), (d.next, d.visited))
    }

    #[test]
    fn a_round_goes_on_from_its_start_around_the_end_and_visits_no_piece_twice() {
        assert_eq!(from(0, 9), (vec![0, 1, 2, 3, 4], (0, 5)));
        assert_eq!(from(3, 9), (vec![3, 4, 0, 1, 2], (3, 5)));
        assert_eq!(from(0, 2), (vec![0, 1], (2, 2)));
        assert_eq!(from(2, 2), (vec![2, 3], (4, 2)));
        assert_eq!(from(4, 2), (vec![4, 0], (1, 2)));
        assert_eq!(from(3, 2), (vec![3, 4], (0, 2)));
        assert_eq!(from(2, 0), (vec![], (2, 0)));
        // An empty table, and an error, which ends the round.
        let none = go_round(0, 3, &|| false, |_| unreachable!()).unwrap();
        assert_eq!((none.next, none.visited, none.pieces), (0, 0, 0));
        let mut seen = 0;
        let failed = go_round(5, 0, &|| false, |i| {
            seen += 1;
            ensure!(i < 2, "piece {i}");
            Ok(())
        });
        assert!(failed.is_err() && seen == 3);
    }
}
