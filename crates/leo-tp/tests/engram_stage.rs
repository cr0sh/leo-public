//! The prefill's Engram stager (cpp/tp/engram_stage.h) through the bridge, on synthetic table files with the real
//! row sizes (256 B weights, 8 E8M0 scale bytes): the staged op's rows equal the mmap's for random, repeated, edge
//! and page-straddling ids; failed page advice, failed and unfinished jobs give the same bytes; a job only feeds the
//! op of the table it was staged for; the stager reads the file the table mapped even after its pathname is replaced;
//! an op's copy, `clear` and dropping the stager stop the remaining reads; the untaken and live job bounds. A split
//! read's op waits for its job's layout and copies chunks of it beside the reader: only a chunk that the reader has in
//! hand comes from the mmap. Whatever else happens (the deadline, a failed job, a job dropped at any point, another
//! job's ids), it returns the same bytes without waiting on.
//!
//! The hooks are process-wide, so every test here holds `LOCK`.

use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use leo_mlx::{Array, eval};
use leo_tp::engram::{EngramRows, EngramStager, stage_test_fault, stage_test_wait};

static LOCK: Mutex<()> = Mutex::new(());

const ROWS: usize = 3000;
const WB: usize = 256;
const SB: usize = 8;
/// Rows that are claimed, copied and published together (engram_stage.h `kChunkRows`).
const CHUNK: usize = 128;
/// Odd weight offset: rows straddle 4 KiB and 16 KiB boundaries.
const W_OFF: usize = 1000;
const S_OFF: usize = W_OFF + ROWS * WB + 13;

struct Table {
    file: tempfile::NamedTempFile,
    bytes: Vec<u8>,
    rows: EngramRows,
}

/// The file bytes of a table whose scale tensor ends at the end of the file, from `seed`.
fn table_bytes(seed: u64) -> Vec<u8> {
    let mut bytes = vec![0u8; S_OFF + ROWS * SB];
    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ seed;
    for b in &mut bytes {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = x as u8;
    }
    // E8M0 specials: 0 (the f32 denormal 2^-127) and 255 (NaN).
    for r in (0..ROWS).step_by(97) {
        bytes[S_OFF + r * SB] = 0;
        bytes[S_OFF + r * SB + 1] = 255;
    }
    bytes
}

fn table() -> Table {
    let bytes = table_bytes(0);
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&bytes).unwrap();
    let rows = EngramRows::open(
        file.path(),
        (W_OFF as i64, ROWS as i64, WB as i64),
        (S_OFF as i64, ROWS as i64, SB as i64),
    )
    .unwrap();
    Table { file, bytes, rows }
}

/// The op's expected output for `bytes` laid out as [`table`]'s: weight bytes and scale bits.
fn want_in(bytes: &[u8], ids: &[i64]) -> (Vec<u8>, Vec<u32>) {
    let mut w = Vec::new();
    let mut s = Vec::new();
    for &r in ids {
        let r = r as usize;
        w.extend_from_slice(&bytes[W_OFF + r * WB..W_OFF + (r + 1) * WB]);
        for &e in &bytes[S_OFF + r * SB..S_OFF + (r + 1) * SB] {
            s.push(match e {
                255 => 0x7fc0_0000,
                0 => 0x0040_0000,
                e => u32::from(e) << 23,
            });
        }
    }
    (w, s)
}

fn want(t: &Table, ids: &[i64]) -> (Vec<u8>, Vec<u32>) {
    want_in(&t.bytes, ids)
}

fn read(w: &Array, s: &Array) -> (Vec<u8>, Vec<u32>) {
    eval(&[w, s]).unwrap();
    let s = s
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    (w.to_vec::<u8>().unwrap(), s)
}

/// `rows`' staged op for `key`, evaluated.
fn staged_on(rows: &EngramRows, st: &EngramStager, key: i64, ids: &[i64]) -> (Vec<u8>, Vec<u32>) {
    let a = Array::from_slice(ids, &[1, 1, ids.len() as i32]);
    let (w, s) = rows.call_staged(&a, st, key).unwrap();
    read(&w, &s)
}

fn staged(t: &Table, st: &EngramStager, key: i64, ids: &[i64]) -> (Vec<u8>, Vec<u32>) {
    staged_on(&t.rows, st, key, ids)
}

fn idle(st: &EngramStager) {
    assert!(
        st.wait_idle(Duration::from_secs(30)),
        "the stager did not finish"
    );
}

fn id_sets() -> Vec<(&'static str, Vec<i64>)> {
    let mut x = 12345u64;
    let mut random = Vec::new();
    for _ in 0..2000 {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        random.push(((x >> 33) % ROWS as u64) as i64);
    }
    let repeated: Vec<i64> = (0..600).map(|i| [7, 7, 2999, 0][i % 4]).collect();
    let straddle: Vec<i64> = (0..ROWS as i64)
        .filter(|&r| {
            let a = W_OFF as i64 + r * WB as i64;
            a / 4096 != (a + WB as i64 - 1) / 4096
        })
        .collect();
    let adjacent: Vec<i64> = (100..400).collect();
    vec![
        ("random", random),
        ("repeated", repeated),
        ("edges", vec![0, ROWS as i64 - 1, 1, ROWS as i64 - 2, 0]),
        ("last row only", vec![ROWS as i64 - 1]),
        ("straddling", straddle),
        ("adjacent", adjacent),
    ]
}

#[test]
fn staged_rows_equal_the_mmap_rows() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let st = EngramStager::new(&[&t.rows], 3).unwrap();
    for (key, (name, ids)) in id_sets().into_iter().enumerate() {
        st.stage(0, key as i64, &ids);
        idle(&st);
        assert_eq!(staged(&t, &st, key as i64, &ids), want(&t, &ids), "{name}");
        assert_eq!(st.untaken(), 0, "{name}: the op took its job");
    }
    let c = st.counters();
    assert_eq!((c.jobs, c.dropped, c.failed, c.fallback_rows), (6, 0, 0, 0));
    assert!(c.staged_rows > 0);
    // No job for the key: the op reads the mmap, as without a stager.
    let ids = [5i64, 9, 5];
    assert_eq!(staged(&t, &st, 99, &ids), want(&t, &ids));
}

/// A job only feeds the op of the table it was staged for: another table's op with the same key reads its own
/// mmap and leaves the job for its owner.
#[test]
fn jobs_feed_only_their_own_table() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t1 = table();
    // A second table with other strides (128 B weights, 4 scale bytes) and other bytes.
    let other: Vec<u8> = (0..200 * 132 + 64).map(|i| (i * 7 + 3) as u8).collect();
    let mut f2 = tempfile::NamedTempFile::new().unwrap();
    f2.write_all(&other).unwrap();
    let t2 = EngramRows::open(f2.path(), (64, 200, 128), (64 + 200 * 128, 200, 4)).unwrap();
    let ids = [3i64, 150, 7, 199];
    let plain = |r: &EngramRows| {
        let (w, s) = r.call(&Array::from_slice(&ids, &[1, 1, 4])).unwrap();
        read(&w, &s)
    };
    for tables in [vec![&t1.rows], vec![&t1.rows, &t2]] {
        let st = EngramStager::new(&tables, 3).unwrap();
        st.stage(0, 7, &ids);
        idle(&st);
        assert_eq!(
            staged_on(&t2, &st, 7, &ids),
            plain(&t2),
            "{} tables",
            tables.len()
        );
        assert_eq!(st.untaken(), 1, "t1's job is still there");
        assert_eq!(staged(&t1, &st, 7, &ids), want(&t1, &ids));
        assert_eq!((st.untaken(), st.counters().fallback_rows), (0, 0));
    }
}

/// The stager reads the file the table mapped, not whatever its pathname names now.
#[test]
fn a_replaced_pathname_does_not_change_the_bytes() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let mut replacement = tempfile::NamedTempFile::new_in(t.file.path().parent().unwrap()).unwrap();
    replacement.write_all(&table_bytes(1)).unwrap();
    replacement.persist(t.file.path()).unwrap();
    let st = EngramStager::new(&[&t.rows], 3).unwrap();
    let ids = &id_sets()[0].1;
    st.stage(0, 1, ids);
    idle(&st);
    assert_eq!(staged(&t, &st, 1, ids), want(&t, ids));
    assert_eq!(
        st.counters().fallback_rows,
        0,
        "every row came from the staging"
    );
    assert_ne!(want_in(&table_bytes(1), ids), want(&t, ids));
}

#[test]
fn read_faults_fall_back_to_the_same_bytes() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let ids = &id_sets()[0].1;
    for mode in [1, 4, 5] {
        let st = EngramStager::new(&[&t.rows], 3).unwrap();
        stage_test_fault(mode);
        st.stage(0, 7, ids);
        idle(&st);
        let got = staged(&t, &st, 7, ids);
        stage_test_fault(0);
        assert_eq!(got, want(&t, ids), "fault {mode}");
        let c = st.counters();
        match mode {
            1 => assert!(c.staged_rows > 0 && c.fallback_rows > 0, "{c:?}"),
            4 => assert_eq!((c.staged_rows, c.fallback_rows), (0, 2000), "{c:?}"),
            _ => assert_eq!(c.fallback_rows, 0, "{c:?}"),
        }
        assert_eq!(c.failed, u64::from(mode != 5), "{c:?}");
    }
}

/// Slow reads (20 ms a row: the whole job takes far longer than the bounds below).
#[test]
fn obsolete_reads_stop() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let ids = &id_sets()[0].1;
    stage_test_fault(2);
    let st = EngramStager::new(&[&t.rows], 3).unwrap();
    // The op takes the job while its reads run: it advises, copies the rest from the mmap, and the remaining reads
    // stop.
    st.stage(0, 1, ids);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(staged(&t, &st, 1, ids), want(&t, ids));
    assert!(st.counters().fallback_rows > 0);
    let t0 = Instant::now();
    idle(&st);
    assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
    // Staged and never taken: cleared, the reads stop.
    st.stage(0, 2, ids);
    st.stage(0, 3, ids);
    std::thread::sleep(Duration::from_millis(100));
    st.clear();
    assert_eq!(st.untaken(), 0);
    let t0 = Instant::now();
    idle(&st);
    assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
    assert_eq!(st.counters().live, 0);
    // An op built while its job is read, then the stager dropped with another job queued: dropping returns after at
    // most one more row, and the op still gives the table's bytes.
    st.stage(0, 4, ids);
    st.stage(0, 5, ids);
    std::thread::sleep(Duration::from_millis(100));
    let a = Array::from_slice(ids, &[1, 1, ids.len() as i32]);
    let (w, s) = t.rows.call_staged(&a, &st, 4).unwrap();
    let t0 = Instant::now();
    drop(st);
    assert!(t0.elapsed() < Duration::from_secs(1), "{:?}", t0.elapsed());
    stage_test_fault(0);
    assert_eq!(read(&w, &s), want(&t, ids));
}

#[test]
fn untaken_and_live_jobs_are_bounded() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let ids = [1i64, 2, 3];
    // At most `cap` untaken: the oldest is dropped; the same key again replaces its job.
    let st = EngramStager::new(&[&t.rows], 3).unwrap();
    for key in 0..5 {
        st.stage(0, key, &ids);
    }
    assert_eq!(st.untaken(), 3);
    assert_eq!(st.counters().dropped, 2);
    st.stage(0, 4, &ids);
    assert_eq!((st.untaken(), st.counters().dropped), (3, 3));
    idle(&st);
    // The dropped keys read the mmap, the others their staging.
    for key in 0..5 {
        assert_eq!(staged(&t, &st, key, &ids), want(&t, &ids), "key {key}");
    }
    assert_eq!(st.untaken(), 0);
    // A table index the stager does not have stages nothing.
    st.stage(3, 9, &ids);
    assert_eq!(st.untaken(), 0);
    drop(st);

    // At most 2 * cap alive, an op's job included: with cap 1, one job held by a built op and one untaken, a third
    // stage is declined; once the op has run and the run's jobs are cleared, staging works again.
    let st = EngramStager::new(&[&t.rows], 1).unwrap();
    st.stage(0, 0, &ids);
    let a = Array::from_slice(&ids, &[1, 1, 3]);
    let (w, s) = t.rows.call_staged(&a, &st, 0).unwrap();
    st.stage(0, 1, &ids);
    assert_eq!(st.counters().live, 2);
    st.stage(0, 2, &ids);
    assert_eq!((st.counters().declined, st.untaken()), (1, 1));
    assert_eq!(read(&w, &s), want(&t, &ids));
    drop((w, s, a));
    st.clear();
    idle(&st);
    assert_eq!(st.counters().live, 0);
    st.stage(0, 3, &ids);
    assert_eq!((st.untaken(), st.counters().declined), (1, 1));
    idle(&st);
    assert_eq!(staged(&t, &st, 3, &ids), want(&t, &ids));
}

/// Concurrent stages cannot exceed the live-job limit: with the reader held back (so every staged job stays alive),
/// 32 threads staging at once leave exactly 2 * cap jobs alive and decline the rest.
#[test]
fn concurrent_stages_respect_the_live_limit() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let ids = [1i64, 2, 3];
    stage_test_fault(3);
    let st = EngramStager::new(&[&t.rows], 4).unwrap();
    let go = std::sync::Barrier::new(32);
    std::thread::scope(|s| {
        for key in 0..32 {
            let (st, go) = (&st, &go);
            s.spawn(move || {
                go.wait();
                st.stage(0, key, &ids);
            });
        }
    });
    let c = st.counters();
    assert!(c.live <= 8, "{c:?}");
    assert_eq!(c.jobs + c.declined, 32, "{c:?}");
    assert_eq!(c.jobs, 8, "{c:?}");
    stage_test_fault(0);
    drop(st);
}

/// A job taken by an op that is never evaluated (a prefill that ended on an error) stops reading at the run's end
/// (`clear`), in the middle of a chunk; evaluating the op later still gives the table's bytes, and the stager stages
/// again afterwards.
#[test]
fn clear_stops_taken_jobs() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let ids = &id_sets()[0].1;
    stage_test_fault(2);
    let st = EngramStager::new(&[&t.rows], 3).unwrap();
    st.stage(0, 1, ids);
    let t0 = Instant::now();
    while st.counters().extents == 0 {
        assert!(t0.elapsed() < Duration::from_secs(10), "nothing advised");
        std::thread::sleep(Duration::from_millis(1));
    }
    let a = Array::from_slice(ids, &[1, 1, ids.len() as i32]);
    let (w, s) = t.rows.call_staged(&a, &st, 1).unwrap();
    assert_eq!(st.untaken(), 0, "the op took the job");
    st.clear();
    let t0 = Instant::now();
    idle(&st);
    // a chunk takes 2.5 s
    assert!(t0.elapsed() < Duration::from_secs(1), "{:?}", t0.elapsed());
    let c = st.counters();
    assert_eq!((c.staged_rows, c.live), (0, 1), "only the op's job: {c:?}");
    stage_test_fault(0);
    assert_eq!(read(&w, &s), want(&t, ids));
    drop((w, s, a));
    // The stager is reusable after the run's end.
    st.stage(0, 2, ids);
    idle(&st);
    assert_eq!(staged(&t, &st, 2, ids), want(&t, ids));
    assert_eq!(st.counters().live, 0);
}

/// Carried jobs (a run's tail staging the next run's first reads): `clear_keeping_carried` keeps them, reading, while
/// it drops the run's other untaken jobs; the next run takes one (its staged bytes, no row from the mmap) and
/// discards another; a carried job survives one clear only, `clear` drops it, and it counts toward the live bound
/// (a carry past it is declined and says so).
#[test]
fn carried_jobs_survive_one_clear() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let ids = &id_sets()[0].1;
    let other = [5i64, 6, 7];
    let st = EngramStager::new(&[&t.rows], 3).unwrap();
    st.stage(0, 0, ids);
    assert!(st.carry(0, 10, ids));
    assert!(st.carry(0, 11, &other));
    st.clear_keeping_carried();
    assert_eq!((st.untaken(), st.counters().dropped), (2, 1));
    idle(&st);
    let fallback = st.counters().fallback_rows;
    assert_eq!(staged(&t, &st, 10, ids), want(&t, ids));
    assert_eq!(
        st.counters().fallback_rows,
        fallback,
        "rows not from the staging"
    );
    assert!(st.discard(0, 11));
    assert!(!st.discard(0, 11), "discarded twice");
    assert_eq!((st.untaken(), st.counters().dropped), (0, 2));
    // once only: the next run's end drops it
    assert!(st.carry(0, 20, ids));
    st.clear_keeping_carried();
    assert_eq!(st.untaken(), 1);
    st.clear_keeping_carried();
    assert_eq!(st.untaken(), 0);
    assert!(st.carry(0, 30, ids));
    st.clear();
    assert_eq!(st.untaken(), 0);
    // a table the stager does not have carries nothing
    assert!(!st.carry(3, 40, ids));
    idle(&st);
    assert_eq!(st.counters().live, 0);
    drop(st);

    // cap 1: an op's job and one carried job are the 2 alive; a second carry is declined
    let st = EngramStager::new(&[&t.rows], 1).unwrap();
    st.stage(0, 0, &other);
    let a = Array::from_slice(&other, &[1, 1, 3]);
    let (w, s) = t.rows.call_staged(&a, &st, 0).unwrap();
    assert!(st.carry(0, 1, &other));
    assert!(!st.carry(0, 2, &other));
    assert_eq!((st.counters().declined, st.untaken()), (1, 1));
    assert_eq!(read(&w, &s), want(&t, &other));
    drop((w, s, a));
    st.clear_keeping_carried();
    idle(&st);
    assert_eq!(staged(&t, &st, 1, &other), want(&t, &other));
    idle(&st);
    assert_eq!(st.counters().live, 0);
}

/// Jobs of one row to more rows than the table has, also of just one, one less and one more than a chunk: the staged op
/// copies the mmap's bytes, every row from the staging, for jobs staged in a run, carried over a clear into the next and
/// taken there, and several staged at once, each taken in turn. A job without a row of the table has no layout.
#[test]
fn jobs_of_every_size_copy_the_same_bytes() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let st = EngramStager::new(&[&t.rows], 3).unwrap();
    let mut x = 777u64;
    let mut random = |n: usize| -> Vec<i64> {
        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((x >> 33) % ROWS as u64) as i64
            })
            .collect()
    };
    let sets: Vec<Vec<i64>> = [1, 3, 63, 64, 65, 200, 5000, 20000]
        .iter()
        .map(|&n| random(n))
        .collect();
    let from_map = |st: &EngramStager| st.counters().fallback_rows;
    let chunk = CHUNK as i64;
    let around = [chunk - 1, chunk, chunk + 1, 2 * chunk].map(|n| (0..n).map(|i| i * 7).collect());
    for (key, ids) in around.iter().chain(&sets).enumerate() {
        let staged_rows = st.counters().staged_rows;
        st.stage(0, key as i64, ids);
        idle(&st);
        let before = from_map(&st);
        assert_eq!(
            staged(&t, &st, key as i64, ids),
            want(&t, ids),
            "{} ids",
            ids.len()
        );
        assert_eq!(
            from_map(&st),
            before,
            "{} ids: rows from the mmap",
            ids.len()
        );
        let distinct: std::collections::BTreeSet<_> = ids.iter().collect();
        assert_eq!(
            st.counters().staged_rows - staged_rows,
            distinct.len() as u64
        );
    }
    st.stage(0, 50, &[-1, ROWS as i64]);
    let before = st.counters();
    assert_eq!(split(&t, &st, 50, &[3]), want(&t, &[3]), "an empty job");
    let c = st.counters();
    assert_eq!((c.failed, c.staged_rows), (0, before.staged_rows));
    assert_eq!(c.fallback_rows, before.fallback_rows + 1);
    let before = c.fallback_rows;
    // carried over a run's end, then taken by the next run
    for (key, ids) in sets.iter().enumerate().skip(4) {
        let key = 100 + key as i64;
        assert!(st.carry(0, key, ids));
        st.clear_keeping_carried();
        idle(&st);
        let before = from_map(&st);
        assert_eq!(
            staged(&t, &st, key, ids),
            want(&t, ids),
            "carried {} ids",
            ids.len()
        );
        assert_eq!(
            from_map(&st),
            before,
            "carried {} ids: rows from the mmap",
            ids.len()
        );
        st.clear();
    }
    // three jobs queued at once, as a run starts
    let first = &sets[5..8];
    for (key, ids) in first.iter().enumerate() {
        st.stage(0, 200 + key as i64, ids);
    }
    idle(&st);
    for (key, ids) in first.iter().enumerate() {
        assert_eq!(staged(&t, &st, 200 + key as i64, ids), want(&t, ids));
    }
    let c = st.counters();
    assert_eq!((c.dropped, c.fallback_rows, c.failed), (0, before, 0));
    idle(&st);
    assert_eq!(st.counters().live, 0);
}

/// The reader advises every page under a job's rows once, chunk by chunk, touching pages together: per tensor one call
/// for each run of consecutive pages that no chunk before had.
#[test]
fn the_reader_advises_page_runs() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let st = EngramStager::new(&[&t.rows], 3).unwrap();
    let page = 16 * 1024; // Apple silicon's
    for (key, (name, ids)) in id_sets().into_iter().enumerate() {
        let mut rows = ids.clone();
        rows.sort_unstable();
        rows.dedup();
        let runs = |off: usize, rowbytes: usize| {
            let mut before = std::collections::BTreeSet::new();
            let mut runs = 0;
            for chunk in rows.chunks(CHUNK) {
                let pages: std::collections::BTreeSet<usize> = chunk
                    .iter()
                    .map(|&id| off + id as usize * rowbytes)
                    .flat_map(|at| at / page..=(at + rowbytes - 1) / page)
                    .filter(|p| !before.contains(p))
                    .collect();
                runs += pages
                    .iter()
                    .filter(|&&p| p == 0 || !pages.contains(&(p - 1)))
                    .count() as u64;
                before.extend(pages);
            }
            runs
        };
        let before = st.counters().extents;
        st.stage(0, key as i64, &ids);
        idle(&st);
        let want = runs(W_OFF, WB) + runs(S_OFF, SB);
        assert_eq!(st.counters().extents - before, want, "{name}");
    }
}

/// A cap outside [1, 1024] is refused when the stager is made (it bounds the live jobs as 2 * cap).
#[test]
fn invalid_caps_are_refused() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    for cap in [0, 1025, usize::MAX / 2 + 1, usize::MAX] {
        assert!(EngramStager::new(&[&t.rows], cap).is_err(), "cap {cap}");
    }
    let st = EngramStager::new(&[&t.rows], 1024).unwrap();
    let ids = [5i64, 6];
    st.stage(0, 0, &ids);
    assert_eq!((st.counters().jobs, st.counters().declined), (1, 0));
    idle(&st);
    assert_eq!(staged(&t, &st, 0, &ids), want(&t, &ids));
}

/// The hooks for one test: `mode`'s faults and `ms` as the split reads' longest wait, undone when dropped.
struct Hooks;

impl Hooks {
    fn set(mode: i32, ms: i32) -> Self {
        stage_test_fault(mode);
        stage_test_wait(ms);
        Self
    }
}

impl Drop for Hooks {
    fn drop(&mut self) {
        stage_test_fault(0);
        stage_test_wait(350);
    }
}

/// A wait no test below reaches: an op that returns earlier was released.
const LONG: i32 = 20_000;

/// A split read's op for `key`, built (so it has taken its job) but not evaluated.
fn split_op(t: &Table, st: &EngramStager, key: i64, ids: &[i64]) -> (Array, Array) {
    let a = Array::from_slice(ids, &[1, 1, ids.len() as i32]);
    t.rows.call_prefill(&a, st, key, true).unwrap()
}

fn split(t: &Table, st: &EngramStager, key: i64, ids: &[i64]) -> (Vec<u8>, Vec<u32>) {
    let (w, s) = split_op(t, st, key, ids);
    read(&w, &s)
}

/// Every job of `st` has ended and is freed.
fn drained(st: &EngramStager) {
    idle(st);
    assert_eq!((st.untaken(), st.counters().live), (0, 0));
}

/// The ids among `ids` whose rows are in the chunk of the job of `ids` that holds the middle one of its rows, where
/// faults 1 and 6 act, and the rows of the chunks before it.
fn middle(ids: &[i64]) -> (u64, u64) {
    let mut rows = ids.to_vec();
    rows.sort_unstable();
    rows.dedup();
    let first = rows.len() / 2 / CHUNK * CHUNK;
    let chunk = &rows[first..rows.len().min(first + CHUNK)];
    let here = ids.iter().filter(|id| chunk.contains(id)).count();
    (here as u64, first as u64)
}

/// The op of a split read that finds its job not laid out waits for that, and then copies its rows beside the reader:
/// also for a reader that has not begun, and for repeated, padded and page-straddling rows. What the reader has in hand
/// when the op is through may come from the mmap.
#[test]
fn a_split_read_waits_for_its_job() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let st = EngramStager::new(&[&t.rows], 3).unwrap();
    for (key, (name, mut ids)) in id_sets().into_iter().enumerate() {
        let _h = Hooks::set(if key == 0 { 3 } else { 0 }, LONG);
        let before = st.counters();
        st.stage(0, key as i64, &ids);
        ids.resize(ids.len() + 9, *ids.last().unwrap());
        std::thread::scope(|scope| {
            // the reader lets go of the first job only now
            let held = scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(40));
                let at = Instant::now();
                stage_test_fault(0);
                at
            });
            assert_eq!(split(&t, &st, key as i64, &ids), want(&t, &ids), "{name}");
            let read = Instant::now();
            assert!(
                key > 0 || read > held.join().unwrap(),
                "read before its job"
            );
        });
        let c = st.counters();
        let from_map = c.fallback_rows - before.fallback_rows;
        assert_eq!(
            c.copied_rows - before.copied_rows + from_map,
            ids.len() as u64
        );
        assert_eq!((c.advised_rows, c.timeouts), (c.fallback_rows, 0), "{name}");
        if key == 0 {
            assert!(from_map <= 2 * CHUNK as u64, "more than a chunk: {c:?}");
        }
    }
    drained(&st);
}

/// A reader stopped in the middle of a chunk costs a split read that chunk only: its op copies every other one, reads
/// that one itself, also the row whose weights alone were copied, and does not wait for it. An op that is no split
/// read's takes no chunk.
#[test]
fn a_split_read_takes_all_but_the_readers_chunk() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let ids = &id_sets()[0].1;
    let n = ids.len() as u64;
    let (in_hand, before) = middle(ids);
    for owned in [true, false] {
        let _h = Hooks::set(6, LONG);
        let st = EngramStager::new(&[&t.rows], 3).unwrap();
        st.stage(0, 1, ids);
        let t0 = Instant::now();
        while st.counters().staged_rows < before {
            assert!(t0.elapsed() < Duration::from_secs(10), "not at the middle");
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(50));
        let t0 = Instant::now();
        let a = Array::from_slice(ids, &[1, 1, n as i32]);
        let (w, s) = t.rows.call_prefill(&a, &st, 1, owned).unwrap();
        assert_eq!(read(&w, &s), want(&t, ids));
        assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
        let c = st.counters();
        if owned {
            assert_eq!((c.copied_rows, c.fallback_rows), (n - in_hand, in_hand));
            assert_eq!((c.advised_rows, c.incomplete), (in_hand, 1));
        } else {
            assert_eq!(c.staged_rows, before, "{c:?}");
            assert!(c.fallback_rows > in_hand, "{c:?}");
        }
        assert_eq!((c.timeouts, c.failed), (0, 0));
        stage_test_fault(0);
        drop((w, s, a));
        drained(&st);
    }
}

/// Copying slowly, the reader costs the op of a split read no more than its chunk. At the deadline, with no layout, the
/// op reads every row itself.
#[test]
fn a_split_read_stops_waiting_at_its_deadline() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let ids = &id_sets()[0].1;
    let n = ids.len() as u64;
    // 2: slow reads, 2.5 s a chunk; 3: the reader has not begun
    for (mode, ms) in [(2, LONG), (3, 60)] {
        let _h = Hooks::set(mode, ms);
        let st = EngramStager::new(&[&t.rows], 3).unwrap();
        st.stage(0, 1, ids);
        let t0 = Instant::now();
        assert_eq!(split(&t, &st, 1, ids), want(&t, ids), "fault {mode}");
        assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
        let c = st.counters();
        assert_eq!(c.timeouts, u64::from(mode == 3), "{c:?}");
        assert_eq!(c.copied_rows + c.fallback_rows, n, "{c:?}");
        assert_eq!(c.copied_rows > 0, mode == 2, "{c:?}");
        assert_eq!(c.advised_rows, c.fallback_rows, "only the missing rows");
        assert!(mode == 2 || c.wait_ns >= 60_000_000, "{c:?}");
        stage_test_fault(0);
        drained(&st);
    }
}

/// A job that fails before its layout ends the wait, and the op reads every row itself. After one that failed in a
/// chunk the op copies the chunks the reader left, and reads that one itself.
#[test]
fn failed_jobs_release_their_split_read() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let ids = &id_sets()[0].1;
    let n = ids.len() as u64;
    for mode in [1, 4, 5] {
        let _h = Hooks::set(mode, LONG);
        let st = EngramStager::new(&[&t.rows], 3).unwrap();
        st.stage(0, 1, ids);
        if mode == 1 {
            idle(&st); // else the op may take the chunk in which the reader would fail
        }
        assert_eq!(split(&t, &st, 1, ids), want(&t, ids), "fault {mode}");
        let c = st.counters();
        assert_eq!((c.timeouts, c.copied_rows + c.fallback_rows), (0, n));
        assert_eq!(c.advised_rows, c.fallback_rows, "only the missing rows");
        match mode {
            1 => assert_eq!(c.fallback_rows, middle(ids).0, "{c:?}"),
            4 => assert_eq!(c.copied_rows, 0, "{c:?}"),
            _ => assert!(c.copied_rows > 0, "{c:?}"),
        }
        assert_eq!(c.failed, u64::from(mode != 5));
        // the reader outlives a failed job
        stage_test_fault(0);
        st.stage(0, 2, ids);
        idle(&st);
        assert_eq!(split(&t, &st, 2, ids), want(&t, ids));
        assert_eq!(st.counters().fallback_rows, c.fallback_rows);
        drained(&st);
    }
}

/// Dropping a job (the run's end, the stager's end) releases the op that waits for it at once, wherever the job is:
/// queued behind another, held by the reader, or being read.
#[test]
fn a_dropped_job_releases_its_split_read() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let ids = &id_sets()[0].1;
    // (fault, the op's job among the two staged): 3 the reader holds job 0 while job 1 queues, 2 slow reads
    for (mode, key) in [(3, 0), (3, 1), (2, 0)] {
        for end in [false, true] {
            let _h = Hooks::set(mode, LONG);
            let st = EngramStager::new(&[&t.rows], 3).unwrap();
            st.stage(0, 0, ids);
            st.stage(0, 1, ids);
            let (w, s) = split_op(&t, &st, key, ids);
            let what = format!("fault {mode}, job {key}, stager dropped: {end}");
            let ended = std::sync::atomic::AtomicBool::new(false);
            let t0 = Instant::now();
            std::thread::scope(|scope| {
                // Drops the jobs while the op waits, and ends when the stager's thread is done with them.
                scope.spawn(|| {
                    std::thread::sleep(Duration::from_millis(40));
                    if end {
                        drop(st);
                    } else {
                        st.clear();
                        idle(&st);
                        assert_eq!(st.counters().timeouts, 0);
                    }
                    ended.store(true, Ordering::SeqCst);
                });
                assert_eq!(read(&w, &s), want(&t, ids), "{what}");
                if mode == 3 {
                    // the reader still holds job 0, for 10 s: the drop alone released the op
                    assert!(!ended.load(Ordering::SeqCst), "{what}");
                    assert!(t0.elapsed() < Duration::from_secs(5), "{what}");
                    stage_test_fault(0);
                }
            });
        }
    }
}

/// The run's end, and the stager's, at any moment of an op that copies its job's rows beside the reader: the op gives
/// the table's bytes and leaves no job alive.
#[test]
fn a_job_may_be_dropped_while_its_op_copies() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let ids: Vec<i64> = (0..ROWS as i64).collect();
    let want = want(&t, &ids);
    for round in 0..300u32 {
        let st = EngramStager::new(&[&t.rows], 3).unwrap();
        st.stage(0, 0, &ids);
        let (w, s) = split_op(&t, &st, 0, &ids);
        let go = std::sync::Barrier::new(2);
        let c = std::thread::scope(|scope| {
            let dropped = scope.spawn(|| {
                go.wait();
                let at = Instant::now();
                while at.elapsed() < Duration::from_micros(u64::from(round) * 2) {
                    std::hint::spin_loop();
                }
                if round % 2 == 0 {
                    st.clear();
                    idle(&st);
                    return Some(st);
                }
                drop(st);
                None
            });
            go.wait();
            assert!(read(&w, &s) == want, "round {round}");
            dropped.join().unwrap()
        });
        if let Some(st) = c {
            let c = st.counters();
            assert_eq!(c.copied_rows + c.fallback_rows, ROWS as u64, "{c:?}");
            assert_eq!((c.timeouts, c.failed), (0, 0), "{c:?}");
            drop((w, s));
            drained(&st);
        }
    }
}

/// A split read's op whose job was dropped after it took it, before it ran, does not wait; nor does one that finds
/// no job because its own was dropped for room, replaced or discarded. A job of other ids under the same key gives
/// only the rows it has.
#[test]
fn split_reads_without_their_job_read_the_table() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = table();
    let ids = &id_sets()[0].1;
    let _h = Hooks::set(2, LONG);
    let st = EngramStager::new(&[&t.rows], 2).unwrap();
    st.stage(0, 1, ids);
    let (w, s) = split_op(&t, &st, 1, ids);
    st.clear();
    assert_eq!(read(&w, &s), want(&t, ids), "cleared after the take");
    assert_eq!((st.counters().timeouts, st.counters().incomplete), (0, 1));
    drop((w, s));
    stage_test_fault(0);
    drained(&st);

    // dropped for room (key 2 of 2, 3, 4), discarded (4)
    for key in 2..5 {
        st.stage(0, key, ids);
    }
    assert!(st.discard(0, 4));
    let before = st.counters();
    for key in [2, 4] {
        assert_eq!(split(&t, &st, key, ids), want(&t, ids), "no job {key}");
    }
    let c = st.counters();
    assert_eq!(
        (c.wait_ns, c.copied_rows, c.advised_rows, c.fallback_rows),
        (
            before.wait_ns,
            before.copied_rows,
            before.advised_rows,
            before.fallback_rows
        ),
        "an op without a job counts nothing"
    );

    // key 3 replaced by other ids: the op of the first ids copies the rows both have
    let other: Vec<i64> = (0..1500).collect();
    st.stage(0, 3, &other);
    idle(&st);
    assert_eq!(split(&t, &st, 3, ids), want(&t, ids), "another job's ids");
    let shared = ids.iter().filter(|&&id| id < 1500).count() as u64;
    let after = st.counters();
    assert_eq!(after.copied_rows - c.copied_rows, shared);
    assert_eq!(
        after.fallback_rows - c.fallback_rows,
        ids.len() as u64 - shared
    );
    drained(&st);
}
