//! Which pages the Engram ops advise, counted at the system call (common/madvise.rs), and that the advice is only a
//! hint: refused, it changes no byte. Likewise what the stager advises for a job, by `madvise` or, with many of its
//! pages missing, by F_RDADVISE, and what it reads ahead for a request in line. The tables are synthetic; every op runs
//! on the CPU stream.

#[path = "common/madvise.rs"]
mod madvise;

use std::collections::BTreeSet;
use std::io::Write;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use leo_mlx::{Array, eval};
use leo_tp::engram::{EngramHasher, EngramRows, EngramStager, stage_test_fault};

/// The hooks are process-wide: every test here holds it.
static LOCK: Mutex<()> = Mutex::new(());

const ROWS: i64 = 50;
/// Bytes per row: with the offsets below, rows start anywhere in a page and some span two.
const W: i64 = 5000;
const S: i64 = 157;
const W_OFF: i64 = 104;
const S_OFF: i64 = W_OFF + ROWS * W + 1;

/// The (offset in the file, length) of the whole pages that hold row `row`'s weights, then scales, for every row of
/// `rows`, in the order the row op advises them: every row's weights, then every row's scales.
fn extents(rows: &[i64]) -> Vec<(usize, usize)> {
    // SAFETY: a query without arguments to check.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    [(W_OFF, W), (S_OFF, S)]
        .iter()
        .flat_map(|&(off, bytes)| {
            rows.iter().map(move |&r| {
                let (lo, hi) = (off + r * bytes, off + (r + 1) * bytes);
                let start = lo / page * page;
                let end = (hi + page - 1) / page * page;
                (start as usize, (end - start) as usize)
            })
        })
        .collect()
}

/// `calls` are exactly `want`, relative to the table's mapping. Its address is not known here: the first call gives
/// it, and it must be a page's.
fn assert_advised(calls: &[(usize, usize)], want: &[(usize, usize)], what: &str) {
    assert_eq!(calls.len(), want.len(), "{what}: calls");
    let base = calls[0].0 - want[0].0;
    assert!(base.is_multiple_of(4096), "{what}: mapping at {base:#x}");
    let got: Vec<_> = calls.iter().map(|&(a, n)| (a - base, n)).collect();
    assert_eq!(got, want, "{what}");
}

fn bytes(w: &Array, s: &Array) -> (Vec<u8>, Vec<u32>) {
    let s = s.to_vec::<f32>().unwrap();
    (
        w.to_vec::<u8>().unwrap(),
        s.iter().map(|v| v.to_bits()).collect(),
    )
}

#[test]
fn a_joined_read_advises_each_row_once_and_only_hints() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut f = tempfile::NamedTempFile::new().unwrap();
    let file: Vec<u8> = (0..S_OFF + ROWS * S)
        .map(|i| (i * 31 % 257) as u8)
        .collect();
    f.write_all(&file).unwrap();
    let (w, s) = ((W_OFF, ROWS, W), (S_OFF, ROWS, S));
    // 6 retained rows of the 50
    let table = EngramRows::open_retained(f.path(), w, s, 1 << 20).unwrap();
    let kept: Vec<i64> = (10..16).collect();
    let (kw, ks) = table.call(&Array::from_slice(&kept, &[6])).unwrap();
    eval(&[&kw, &ks]).unwrap();
    assert_advised(&madvise::take(), &extents(&kept), "rows not retained yet");
    table.retain(&kept, 0, &kw, &ks).unwrap();

    // One layer, one order, two heads: the ids of a stream's rows are [1, R, 2].
    let map: Vec<i64> = (0..40).collect();
    let hasher = |prefetch: &[&EngramRows]| {
        EngramHasher::new(&map, &[1, 3], &[23, 27], &[0, 23], 0, 1, 1, 2, prefetch).unwrap()
    };
    let (advising, silent) = (hasher(&[&table]), hasher(&[]));
    let history = Array::from_slice(&[-1i64], &[1, 1]);
    let streams: [&[u32]; 3] = [&[7, 8, 9, 7, 8, 9], &[20], &[1, 2, 39]];
    let hash = |h: &EngramHasher| -> Vec<Array> {
        streams
            .iter()
            .map(|t| {
                let tokens = Array::from_slice(t, &[1, t.len() as i32]);
                let (_, mut ids) = h.call(&tokens, &history).unwrap();
                eval(&[&ids[0]]).unwrap();
                ids.remove(0)
            })
            .collect()
    };

    // The hash with the table advises the rows it found, without it none; the ids are the same.
    let ids = hash(&silent);
    assert_eq!(madvise::take(), [], "the hash without tables");
    let rows: Vec<Vec<i64>> = ids.iter().map(|a| a.to_vec().unwrap()).collect();
    let misses =
        |rows: &[i64]| -> Vec<i64> { rows.iter().copied().filter(|r| !kept.contains(r)).collect() };
    let again: Vec<Vec<i64>> = hash(&advising)
        .iter()
        .map(|a| a.to_vec().unwrap())
        .collect();
    assert_eq!(again, rows);
    let per_stream: Vec<_> = rows.iter().flat_map(|r| extents(&misses(r))).collect();
    assert_advised(&madvise::take(), &per_stream, "the hash with the table");

    // One read of every stream's rows advises each row it takes from the file once.
    let all = rows.concat();
    let from_file = misses(&all);
    assert!(from_file.len() < all.len() && !from_file.is_empty());
    let read = || {
        let hits = table.retained_hits();
        let (w, s) = table.call_joined(&ids.iter().collect::<Vec<_>>()).unwrap();
        let out = bytes(&w, &s);
        assert_eq!(table.retained_hits() - hits, all.len() - from_file.len());
        out
    };
    let want = read();
    assert_advised(&madvise::take(), &extents(&from_file), "the joined read");
    for (i, &r) in all.iter().enumerate() {
        let at = (W_OFF + r * W) as usize;
        let i = i * W as usize;
        assert!(
            want.0[i..i + W as usize] == file[at..at + W as usize],
            "row {r}"
        );
    }

    // The same calls, all refused: the same bytes.
    madvise::refuse(true);
    let got = read();
    madvise::refuse(false);
    assert_advised(&madvise::take(), &extents(&from_file), "the refused advice");
    assert!(got == want, "refused advice changed the rows");
}

/// The pages of `calls`, by address.
fn pages(calls: &[(usize, usize)]) -> BTreeSet<usize> {
    // SAFETY: a query without arguments to check.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    calls
        .iter()
        .flat_map(|&(a, n)| (a..a + n).step_by(page))
        .collect()
}

/// Rows read ahead for a request in line: exactly the pages a job of the same rows has advised, at most 256 at a time;
/// a job staged meanwhile is read before the rest; nothing more is advised once the request leaves the line or the
/// stager goes, and nothing at all for a request outside the line or for rows outside the table.
#[test]
fn rows_read_ahead_come_after_every_job_and_stop() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const N: i64 = 3000;
    let s_off = W_OFF + N * W + 1;
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(&vec![7; (s_off + N * S) as usize]).unwrap();
    let table = EngramRows::open(f.path(), (W_OFF, N, W), (s_off, N, S)).unwrap();
    let st = EngramStager::new(&[&table], 3).unwrap();
    let idle = || assert!(st.wait_idle(Duration::from_secs(30)));
    let rows: Vec<i64> = (0..N).step_by(7).collect();
    let small = [1i64, 1500];
    let job = |rows: &[i64]| {
        st.stage(0, 1, rows);
        idle();
        madvise::take()
    };
    madvise::take();
    let (all, few) = (pages(&job(&rows)), job(&small));
    assert!(all.len() > 2 * 256);

    st.ahead(5, 0, &rows);
    st.set_line(&[4, 5]);
    for refused in [&[N][..], &[-1, 3], &[3, 2]] {
        st.ahead(5, 0, refused);
    }
    idle();
    assert_eq!(madvise::take(), [], "not in line yet, or no such rows");
    st.ahead(5, 0, &rows);
    idle();
    assert_eq!(pages(&madvise::take()), all);
    assert!(st.counters().ahead_pages >= all.len() as u64);

    // The reader waits between the advice of a batch and its reads.
    let first_batch = |st: &EngramStager| {
        stage_test_fault(3);
        st.ahead(5, 0, &rows);
        let (t0, mut calls) = (Instant::now(), Vec::new());
        while pages(&calls).len() < 256 {
            assert!(t0.elapsed() < Duration::from_secs(10), "no batch");
            calls.extend(madvise::take());
        }
        assert_eq!(pages(&calls).len(), 256);
        calls
    };
    let mut calls = first_batch(&st);
    st.stage(0, 2, &small);
    stage_test_fault(0);
    idle();
    let rest = madvise::take();
    assert!(rest.starts_with(&few), "the job comes next");
    calls.extend(&rest[few.len()..]);
    assert_eq!(pages(&calls), all);

    first_batch(&st);
    st.set_line(&[4]);
    idle();
    assert_eq!(madvise::take(), [], "out of line");
    st.set_line(&[5]);
    first_batch(&st);
    drop(st);
    assert_eq!(madvise::take(), [], "the stager is gone");
    stage_test_fault(0);
}

/// Drops `file`'s pages from memory; how many of them are resident after that.
fn evict(file: &std::fs::File) -> usize {
    use std::os::fd::AsRawFd;
    file.sync_all().unwrap();
    let len = file.metadata().unwrap().len() as usize;
    // SAFETY: a mapping of this function's own, read by no one, and a status byte per page of it.
    unsafe {
        let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
        let (read, shared) = (libc::PROT_READ, libc::MAP_SHARED);
        let at = libc::mmap(std::ptr::null_mut(), len, read, shared, file.as_raw_fd(), 0);
        assert_ne!(at, libc::MAP_FAILED);
        assert_eq!(libc::msync(at, len, libc::MS_INVALIDATE), 0);
        let mut status = vec![0 as libc::c_char; len.div_ceil(page)];
        assert_eq!(libc::mincore(at, len, status.as_mut_ptr()), 0);
        assert_eq!(libc::munmap(at, len), 0);
        status.iter().filter(|&&s| s & 1 != 0).count()
    }
}

/// A job whose pages are in memory is advised by `madvise`. One whose pages are not is advised by F_RDADVISE, which
/// `madvise` sees nothing of, and gives the same bytes, also when that advice fails.
#[test]
fn a_job_with_missing_pages_is_advised_through_the_file() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const N: i64 = 1000;
    let s_off = W_OFF + N * W + 1;
    let mut f = tempfile::NamedTempFile::new().unwrap();
    let file: Vec<u8> = (0..s_off + N * S).map(|i| (i * 31 % 257) as u8).collect();
    f.write_all(&file).unwrap();
    let table = EngramRows::open(f.path(), (W_OFF, N, W), (s_off, N, S)).unwrap();
    let st = EngramStager::new(&[&table], 3).unwrap();
    let rows: Vec<i64> = (0..N).step_by(3).collect();
    let ids = Array::from_slice(&rows, &[1, 1, rows.len() as i32]);
    let want = {
        let (w, s) = table.call(&ids).unwrap();
        eval(&[&w, &s]).unwrap();
        bytes(&w, &s)
    };
    for (cold, fault) in [(false, 0), (true, 0), (true, 5), (false, 5)] {
        if cold {
            assert_eq!(evict(f.as_file()), 0, "pages left");
        }
        madvise::take();
        stage_test_fault(fault);
        let extents = st.counters().extents;
        st.stage(0, 1, &rows);
        assert!(st.wait_idle(Duration::from_secs(30)));
        stage_test_fault(0);
        let calls = madvise::take().len() as u64;
        let extents = st.counters().extents - extents;
        assert!(extents > 0);
        let by_madvise = !cold && fault == 0;
        assert_eq!(calls, if by_madvise { extents } else { 0 }, "cold {cold}");
        let (w, s) = table.call_prefill(&ids, &st, 1, true).unwrap();
        eval(&[&w, &s]).unwrap();
        assert!(bytes(&w, &s) == want, "cold {cold}, fault {fault}");
        assert_eq!(st.counters().fallback_rows, 0);
        assert_eq!(madvise::take(), [], "the op has nothing to advise");
    }
}
