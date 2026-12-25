//! The Engram CPU-stream ops through the bridge: the hash against a direct transcription of its formula
//! (NgramHash for B = 1), and the row read against a synthetic table file (rows copied, E8M0 scales decoded).

use std::io::Write;
use std::os::fd::AsRawFd;

use leo_mlx::{Array, eval, ops};
use leo_tp::engram::{EngramHasher, EngramRows};

#[test]
fn hash_matches_the_formula() {
    let (layers, depth, heads) = (2usize, 3usize, 2usize);
    let token_map: Vec<i64> = vec![5, -1, 7, 11, 13, 17, 19, 23];
    let mult: Vec<i64> = (0..layers * (depth + 1))
        .map(|i| 1_000_003 * (i as i64 + 1) + 7)
        .collect();
    let primes: Vec<i64> = (0..layers * depth * heads)
        .map(|i| [101, 103, 107, 109, 113, 127][i % 6])
        .collect();
    let offsets: Vec<i64> = (0..layers * depth * heads)
        .map(|i| 1000 * i as i64)
        .collect();
    let pad_id = 3;
    let h = EngramHasher::new(
        &token_map,
        &mult,
        &primes,
        &offsets,
        pad_id,
        layers as i32,
        depth as i32,
        heads as i32,
        &[],
    )
    .unwrap();
    let history = [9i64, 4, 2];
    let tokens = [2u32, 1, 6, 0];
    let (new_hist, ids) = h
        .call(
            &Array::from_slice(&tokens, &[1, tokens.len() as i32]),
            &Array::from_slice(&history, &[1, depth as i32]),
        )
        .unwrap();
    let mut all: Vec<&Array> = vec![&new_hist];
    all.extend(ids.iter());
    eval(&all).unwrap();

    let mut joined: Vec<i64> = history.to_vec();
    joined.extend(tokens.iter().map(|&t| token_map[t as usize]));
    let t = tokens.len();
    assert_eq!(
        new_hist.to_vec::<i64>().unwrap(),
        joined[t..t + depth].to_vec()
    );
    for (l, got) in ids.iter().enumerate() {
        assert_eq!(got.shape(), vec![1, t as i32, (depth * heads) as i32]);
        let got = got.to_vec::<i64>().unwrap();
        for ti in 0..t {
            let mut blocked = false;
            let look: Vec<i64> = (0..=depth)
                .map(|s| {
                    let src = joined[depth + ti - s];
                    blocked |= src == -1;
                    if blocked { pad_id } else { src }
                })
                .collect();
            let m = &mult[l * (depth + 1)..];
            let mut rolling = look[0].wrapping_mul(m[0]);
            for s in 1..=depth {
                rolling ^= look[s].wrapping_mul(m[s]);
                for k in 0..heads {
                    let idx = (s - 1) * heads + k;
                    // floor_mod with a positive prime
                    let want = rolling.rem_euclid(primes[(l * depth + s - 1) * heads + k])
                        + offsets[l * depth * heads + idx];
                    assert_eq!(
                        got[ti * depth * heads + idx],
                        want,
                        "layer {l} token {ti} idx {idx}"
                    );
                }
            }
        }
    }
}

#[test]
fn rows_copy_weights_and_decode_e8m0() {
    let (rows, wb, sb) = (6usize, 8usize, 2usize);
    let w_off = 16usize;
    let s_off = w_off + rows * wb + 3;
    let mut file = vec![0xAAu8; s_off + rows * sb];
    for r in 0..rows {
        for b in 0..wb {
            file[w_off + r * wb + b] = (r * 16 + b) as u8;
        }
    }
    let scales = [127u8, 0, 255, 1, 130, 254, 120, 128, 3, 200, 60, 90];
    file[s_off..].copy_from_slice(&scales);
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(&file).unwrap();
    let t = EngramRows::open(
        f.path(),
        (w_off as i64, rows as i64, wb as i64),
        (s_off as i64, rows as i64, sb as i64),
    )
    .unwrap();
    let ids = [4i64, 0, 2, 2];
    let (w, s) = t.call(&Array::from_slice(&ids, &[1, 1, 4])).unwrap();
    eval(&[&w, &s]).unwrap();
    assert_eq!(w.shape(), vec![4, wb as i32]);
    let w = w.to_vec::<u8>().unwrap();
    let s = s.to_vec::<f32>().unwrap();
    for (i, &r) in ids.iter().enumerate() {
        let r = r as usize;
        assert_eq!(
            &w[i * wb..(i + 1) * wb],
            &file[w_off + r * wb..w_off + (r + 1) * wb]
        );
        for k in 0..sb {
            let want = e8m0_bits(scales[r * sb + k]);
            assert_eq!(s[i * sb + k].to_bits(), want, "row {r} scale {k}");
        }
    }
    let past = EngramRows::open(
        f.path(),
        (w_off as i64, 1000, wb as i64),
        (s_off as i64, rows as i64, sb as i64),
    );
    assert!(past.is_err());
}

#[test]
fn hasher_rejects_bad_constants_and_inputs() {
    let (l, d, h) = (2usize, 3usize, 2usize);
    let map = vec![1i64, 2, 3];
    let mult = vec![7i64; l * (d + 1)];
    let primes = vec![101i64; l * d * h];
    let offs = vec![0i64; l * d * h];
    let new = |map: &[i64], mult: &[i64], primes: &[i64], offs: &[i64], dims: (i32, i32, i32)| {
        EngramHasher::new(map, mult, primes, offs, 0, dims.0, dims.1, dims.2, &[])
    };
    let dims = (l as i32, d as i32, h as i32);
    assert!(
        new(&map, &mult, &primes, &offs, (0, 3, 2)).is_err(),
        "zero layers"
    );
    assert!(
        new(&[], &mult, &primes, &offs, dims).is_err(),
        "empty token map"
    );
    assert!(
        new(&map, &mult[1..], &primes, &offs, dims).is_err(),
        "multipliers"
    );
    assert!(
        new(&map, &mult, &primes[1..], &offs, dims).is_err(),
        "primes"
    );
    assert!(
        new(&map, &mult, &primes, &offs[1..], dims).is_err(),
        "offsets"
    );
    let mut zero = primes.clone();
    zero[3] = 0;
    assert!(
        new(&map, &mult, &zero, &offs, dims).is_err(),
        "a zero prime"
    );

    let hasher = new(&map, &mult, &primes, &offs, dims).unwrap();
    let hist = Array::from_slice(&[0i64; 3], &[1, 3]);
    let tok = Array::from_slice(&[1u32, 2], &[1, 2]);
    assert!(hasher.call(&tok, &hist).is_ok());
    let bad_hist = [
        Array::from_slice(&[0i64; 2], &[1, 2]),
        Array::from_slice(&[0i32; 3], &[1, 3]),
        Array::from_slice(&[0i64; 3], &[3]),
    ];
    for b in &bad_hist {
        assert!(hasher.call(&tok, b).is_err(), "history {b:?}");
    }
    let bad_tok = [
        Array::from_slice(&[1.0f32, 2.0], &[1, 2]),
        Array::from_slice(&[1u32, 2], &[2]),
        Array::from_slice(&[1u32, 2], &[2, 1]),
        Array::from_slice::<u32>(&[], &[1, 0]),
    ];
    for b in &bad_tok {
        assert!(hasher.call(b, &hist).is_err(), "tokens {b:?}");
    }
}

/// E8M0 byte e as f32 bits: 2^(e - 127), 0 the subnormal 2^-127 and 255 NaN.
fn e8m0_bits(e: u8) -> u32 {
    match e {
        255 => 0x7fc0_0000,
        0 => 0x0040_0000,
        e => u32::from(e) << 23,
    }
}

#[test]
fn rows_reject_bad_tables_and_ids() {
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(&[0u8; 100]).unwrap();
    let p = f.path();
    assert!(EngramRows::open(p, (0, 4, 8), (40, 4, 2)).is_ok());
    assert!(
        EngramRows::open(p, (0, 4, 8), (40, 5, 2)).is_err(),
        "row counts differ"
    );
    assert!(
        EngramRows::open(p, (0, 0, 8), (40, 0, 2)).is_err(),
        "no rows"
    );
    assert!(
        EngramRows::open(p, (-1, 4, 8), (40, 4, 2)).is_err(),
        "negative offset"
    );
    assert!(
        EngramRows::open(p, (0, 4, 0), (40, 4, 2)).is_err(),
        "empty rows"
    );
    assert!(
        EngramRows::open(p, (0, 4, 8), (95, 4, 2)).is_err(),
        "scales past the end"
    );
    assert!(
        EngramRows::open(p, (0, 4, i64::MAX), (40, 4, 2)).is_err(),
        "overflow"
    );
    assert!(EngramRows::open(&p.with_extension("missing"), (0, 4, 8), (40, 4, 2)).is_err());

    let t = EngramRows::open(p, (0, 4, 8), (40, 4, 2)).unwrap();
    assert_eq!(t.rows(), 4);
    assert!(
        t.call(&Array::from_slice(&[1i32, 2], &[1, 1, 2])).is_err(),
        "i32 ids"
    );
    assert!(
        t.call(&Array::from_slice::<i64>(&[], &[1, 1, 0])).is_err(),
        "no ids"
    );
    assert!(t.call_joined(&[]).is_err(), "no arrays");
    let good = Array::from_slice(&[1i64, 2], &[1, 1, 2]);
    for bad in [
        Array::from_slice(&[1i32, 2], &[1, 1, 2]),
        Array::from_slice::<i64>(&[], &[1, 1, 0]),
        Array::from_slice(&[1i64, 2], &[2]),
        Array::from_slice(&[1i64, 2], &[2, 1, 1]),
        Array::from_slice(&[1i64, 2, 3], &[1, 1, 3]),
    ] {
        assert!(t.call_joined(&[&good, &bad]).is_err(), "{bad:?}");
    }
    let (w, s) = t.call(&Array::from_slice(&[3i64, 0], &[1, 1, 2])).unwrap();
    eval(&[&w, &s]).unwrap();
    assert_eq!((w.shape(), s.shape()), (vec![2, 8], vec![2, 2]));
}

fn f32_bits(a: &Array) -> Vec<u32> {
    a.to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// How many of the file's cached pages carry the kernel's mark of use, and how many are cached.
fn marked(file: &std::fs::File) -> (usize, usize) {
    let mut pages = on_a_fresh_mapping(file, |map, len| {
        // SAFETY: a query without arguments to check.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let mut pages = vec![0; len.div_ceil(page)];
        // SAFETY: the whole mapping, and one byte for each of its pages.
        assert_eq!(unsafe { libc::mincore(map, len, pages.as_mut_ptr()) }, 0);
        pages
    });
    pages.retain(|p| p & libc::MINCORE_INCORE as libc::c_char != 0);
    let used = (libc::MINCORE_REFERENCED | libc::MINCORE_REFERENCED_OTHER) as libc::c_char;
    (
        pages.iter().filter(|&&p| p & used != 0).count(),
        pages.len(),
    )
}

/// `f` of a new mapping of the whole file, which nothing reads.
fn on_a_fresh_mapping<R>(
    file: &std::fs::File,
    f: impl FnOnce(*mut std::ffi::c_void, usize) -> R,
) -> R {
    let len = file.metadata().unwrap().len() as usize;
    // SAFETY: a new read-only mapping of the file, unmapped after its last use.
    unsafe {
        let map = libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            0,
        );
        assert_ne!(map, libc::MAP_FAILED);
        let r = f(map, len);
        libc::munmap(map, len);
        r
    }
}

/// Pages leave the active list for good only without the marks of the reads that used them, and those belong to the
/// table's own mapping: the same advice through another one leaves them.
#[test]
fn only_the_tables_own_mapping_clears_the_marks_of_its_reads() {
    let (n, wb, sb) = (1024i64, 16_384i64, 8i64);
    let mut f = tempfile::NamedTempFile::new().unwrap();
    let file: Vec<u8> = (0..n * (wb + sb)).map(|i| (i * 7 % 251) as u8).collect();
    f.write_all(&file).unwrap();
    f.as_file().sync_all().unwrap();
    let t = EngramRows::open(f.path(), (0, n, wb), (n * wb, n, sb)).unwrap();
    let ids: Vec<i64> = (0..n).collect();
    let read = || {
        let (w, s) = t.call(&Array::from_slice(&ids, &[n as i32])).unwrap();
        eval(&[&w, &s]).unwrap();
        w.to_vec::<u8>().unwrap()
    };
    let rows = read();
    let (used, cached) = marked(f.as_file());
    assert_eq!(used, cached, "every page was read");
    on_a_fresh_mapping(f.as_file(), |map, len| {
        // SAFETY: advice on the whole mapping.
        assert_eq!(unsafe { libc::madvise(map, len, libc::MADV_DONTNEED) }, 0);
    });
    assert_eq!(
        marked(f.as_file()),
        (used, cached),
        "through another mapping"
    );
    let all = t.deactivate(0, &|| false).unwrap();
    assert_eq!((all.next, all.visited, all.pieces), (0, 1, 1));
    assert_eq!(marked(f.as_file()), (0, cached), "through the table's own");
    assert!(read() == rows, "the same bytes");
}

/// Two moves that are stopped after some pieces, the second from where the first ended, clear every page between them, and
/// the first only its own. A sparse file of three pieces of 1 GiB, the last one shorter.
#[test]
fn stopped_moves_clear_every_page_between_them() {
    const PIECE: i64 = 1 << 30;
    let (n, wb, sb) = (2 * PIECE / 16_384 + 2_001, 16_384i64, 8i64);
    let f = tempfile::NamedTempFile::new().unwrap();
    f.as_file().set_len((n * (wb + sb)) as u64).unwrap();
    let t = EngramRows::open(f.path(), (0, n, wb), (n * wb, n, sb)).unwrap();
    // Rows of every piece; their scales are in the last one.
    let per_piece = PIECE / wb;
    let ids: Vec<i64> = (0..n).step_by(997).collect();
    let (w, s) = t
        .call(&Array::from_slice(&ids, &[ids.len() as i32]))
        .unwrap();
    eval(&[&w, &s]).unwrap();
    let first = ids.iter().filter(|&&i| i < per_piece).count();
    let used = marked(f.as_file()).0;
    assert!(first > 60 && used >= ids.len(), "{first} {used}");

    let asked = std::cell::Cell::new(0);
    let after = |pieces: usize| {
        asked.set(0);
        let asked = &asked;
        move || asked.replace(asked.get() + 1) >= pieces
    };
    let one = t.deactivate(1, &after(2)).unwrap();
    assert_eq!((one.next, one.visited, one.pieces), (0, 2, 3));
    let kept = marked(f.as_file()).0;
    assert!(kept >= first && kept < used, "{kept} of {used}");
    let two = t.deactivate(one.next, &after(1)).unwrap();
    assert_eq!((two.next, two.visited, two.pieces), (1, 1, 3));
    assert_eq!(marked(f.as_file()).0, 0);
    let none = t.deactivate(two.next, &|| true).unwrap();
    assert_eq!((none.next, none.visited), (1, 0));
}
/// The rows read for several streams' ids at once are each stream's own rows, weights and scales byte for byte, in
/// the streams' order: 1 to 8 streams of 1 to 6 rows (32 at most), ids repeated within a stream and across streams,
/// every E8M0 scale byte (0 and 255 among them), and rows taken from the retained ones.
#[test]
fn joined_rows_equal_each_streams_rows() {
    const ENTRIES: usize = 24; // ids per row
    let (n, wb, sb) = (64usize, 32usize, 8usize);
    let mut file: Vec<u8> = (0..n * wb).map(|i| (i * 7 % 251) as u8).collect();
    file.extend((0..n * sb).map(|i| i as u8));
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(&file).unwrap();
    let (w, s) = (
        (0, n as i64, wb as i64),
        ((n * wb) as i64, n as i64, sb as i64),
    );
    let plain = EngramRows::open(f.path(), w, s).unwrap();
    // Rows 5, 31 and 63 are retained with other bytes than the file's, which shows where a row was taken from.
    let retained = EngramRows::open_retained(f.path(), w, s, 1 << 16).unwrap();
    let kept = [5i64, 31, 63];
    let kept_w: Vec<u8> = (0..kept.len() * wb).map(|i| 255 - i as u8).collect();
    let kept_s: Vec<f32> = (0..kept.len() * sb).map(|i| 0.5 + i as f32).collect();
    retained
        .retain(
            &kept,
            0,
            &Array::from_slice(&kept_w, &[3, wb as i32]),
            &Array::from_slice(&kept_s, &[3, sb as i32]),
        )
        .unwrap();

    let mut next = 1usize;
    for widths in [
        &[1usize][..],
        &[6],
        &[1, 6],
        &[3, 1, 2, 5],
        &[6, 6, 5, 5, 4, 3, 2, 1],
    ] {
        let mut streams: Vec<Vec<i64>> = widths
            .iter()
            .map(|&r| {
                (0..r * ENTRIES)
                    .map(|_| {
                        next = (next * 37 + 11) % 1009;
                        (next % n) as i64
                    })
                    .collect()
            })
            .collect();
        // the first and last rows of the table and a retained row, twice in every stream
        for ids in &mut streams {
            ids[..6].copy_from_slice(&[0, 31, 63, 0, 31, 63]);
        }
        let ids: Vec<Array> = streams
            .iter()
            .zip(widths)
            .map(|(ids, &r)| Array::from_slice(ids, &[1, r as i32, ENTRIES as i32]))
            .collect();
        for (what, t) in [("file", &plain), ("retained", &retained)] {
            let hits = t.retained_hits();
            let (mut want_w, mut want_s) = (Vec::new(), Vec::new());
            for i in &ids {
                let (w, s) = t.call(i).unwrap();
                want_w.extend(w.to_vec::<u8>().unwrap());
                want_s.extend(f32_bits(&s));
            }
            let alone = t.retained_hits() - hits;
            let (w, s) = t.call_joined(&ids.iter().collect::<Vec<_>>()).unwrap();
            let total = streams.iter().map(Vec::len).sum::<usize>() as i32;
            assert_eq!(
                (w.shape(), s.shape()),
                (vec![total, wb as i32], vec![total, sb as i32])
            );
            assert_eq!(
                w.to_vec::<u8>().unwrap(),
                want_w,
                "{what} {widths:?} weights"
            );
            assert_eq!(f32_bits(&s), want_s, "{what} {widths:?} scales");
            assert_eq!(t.retained_hits() - hits, 2 * alone, "{what} {widths:?}");
            assert_eq!(alone > 0, what == "retained");
            // against the source bytes themselves
            for (i, &id) in streams.concat().iter().enumerate() {
                let id = id as usize;
                let got = (&want_w[i * wb..][..wb], &want_s[i * sb..][..sb]);
                let at = kept.iter().position(|&k| k as usize == id);
                if let Some(k) = at.filter(|_| what == "retained") {
                    assert_eq!(got.0, &kept_w[k * wb..][..wb], "row {id}");
                    let s: Vec<u32> = kept_s[k * sb..][..sb].iter().map(|v| v.to_bits()).collect();
                    assert_eq!(got.1, s, "row {id}");
                } else {
                    assert_eq!(got.0, &file[id * wb..][..wb], "row {id}");
                    let e = &file[n * wb + id * sb..][..sb];
                    let s: Vec<u32> = e.iter().map(|&e| e8m0_bits(e)).collect();
                    assert_eq!(got.1, s, "row {id}");
                }
            }
        }
    }
}

/// An id outside the table, or a token outside the token map, ends the process when the op runs, also in a joined
/// call. A child process per case (the environment variable names it) runs this test.
#[test]
fn ids_outside_the_tables_abort() {
    const CASE: &str = "LEO_ENGRAM_ABORT_CASE";
    const ABORTED: i32 = 86;
    extern "C" fn aborted(_: i32) {
        // SAFETY: ends the process at once, which a signal handler may do.
        unsafe { libc::_exit(ABORTED) }
    }
    if let Ok(case) = std::env::var(CASE) {
        // an exit code of its own instead of a crash report
        // SAFETY: the handler only calls _exit.
        unsafe { libc::signal(libc::SIGABRT, aborted as extern "C" fn(i32) as usize) };
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(&[0u8; 100]).unwrap();
        let t = EngramRows::open(f.path(), (0, 4, 8), (40, 4, 2)).unwrap();
        let good = Array::from_slice(&[0i64, 3], &[1, 1, 2]);
        let id = |v: i64| Array::from_slice(&[1i64, v], &[1, 1, 2]);
        let out = match case.as_str() {
            "past" => t.call_joined(&[&good, &id(4)]).unwrap().0,
            "negative" => t.call_joined(&[&id(-1), &good]).unwrap().0,
            _ => {
                let h = EngramHasher::new(&[1, 2], &[7, 7], &[101], &[0], 0, 1, 1, 1, &[]).unwrap();
                h.call(
                    &Array::from_slice(&[2u32], &[1, 1]),
                    &Array::from_slice(&[0i64], &[1, 1]),
                )
                .unwrap()
                .0
            }
        };
        eval(&[&out]).unwrap();
        return;
    }
    for (case, why) in [
        ("past", "Engram row 4 outside the table"),
        ("negative", "Engram row -1 outside the table"),
        ("token", "token id 2 outside the Engram vocabulary"),
    ] {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "ids_outside_the_tables_abort", "--nocapture"])
            .env(CASE, case)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(ABORTED), "{case}: {err}");
        assert!(err.contains(why), "{case}: {err}");
    }
}

/// Strided views (every other element) give the same results as the dense arrays they show.
#[test]
fn non_contiguous_inputs_equal_dense_ones() {
    // the slices are evaluated on the default (GPU) stream
    let _gpu = leo_mlx::test::gpu_lock();
    let every_other = |a: &Array, n: i32| ops::slice(a, &[0, 0], &[1, 2 * n], &[1, 2]).unwrap();

    let (l, d, h) = (2usize, 3usize, 2usize);
    let map: Vec<i64> = (0..8).map(|i| 3 * i + 1).collect();
    let mult: Vec<i64> = (0..l * (d + 1))
        .map(|i| 1_000_003 * (i as i64 + 1))
        .collect();
    let primes = vec![101i64; l * d * h];
    let offs: Vec<i64> = (0..l * d * h).map(|i| 1000 * i as i64).collect();
    let hasher = EngramHasher::new(
        &map,
        &mult,
        &primes,
        &offs,
        0,
        l as i32,
        d as i32,
        h as i32,
        &[],
    )
    .unwrap();
    let (tok, hist) = ([2u32, 1, 6, 0], [9i64, 4, 2]);
    let dense = hasher
        .call(
            &Array::from_slice(&tok, &[1, 4]),
            &Array::from_slice(&hist, &[1, 3]),
        )
        .unwrap();
    let tok2: Vec<u32> = tok.iter().flat_map(|&t| [t, 7]).collect();
    let hist2: Vec<i64> = hist.iter().flat_map(|&v| [v, -5]).collect();
    let strided = hasher
        .call(
            &every_other(&Array::from_slice(&tok2, &[1, 8]), 4),
            &every_other(&Array::from_slice(&hist2, &[1, 6]), 3),
        )
        .unwrap();
    assert_eq!(
        dense.0.to_vec::<i64>().unwrap(),
        strided.0.to_vec::<i64>().unwrap()
    );
    for (a, b) in dense.1.iter().zip(&strided.1) {
        assert_eq!(a.to_vec::<i64>().unwrap(), b.to_vec::<i64>().unwrap());
    }

    let mut f = tempfile::NamedTempFile::new().unwrap();
    let file: Vec<u8> = (0..100u8).collect();
    f.write_all(&file).unwrap();
    let t = EngramRows::open(f.path(), (0, 4, 8), (40, 4, 2)).unwrap();
    let ids = [3i64, 0, 2];
    let (w, s) = t.call(&Array::from_slice(&ids, &[1, 1, 3])).unwrap();
    let ids2: Vec<i64> = ids.iter().flat_map(|&i| [i, 1]).collect();
    let strided_ids = ops::slice(
        &Array::from_slice(&ids2, &[1, 1, 6]),
        &[0, 0, 0],
        &[1, 1, 6],
        &[1, 1, 2],
    )
    .unwrap();
    let (w2, s2) = t.call(&strided_ids).unwrap();
    assert_eq!(w.to_vec::<u8>().unwrap(), w2.to_vec::<u8>().unwrap());
    assert_eq!(f32_bits(&s), f32_bits(&s2));
    assert_eq!(&w.to_vec::<u8>().unwrap()[..8], &file[24..32]);
    let (w3, s3) = t.call_joined(&[&strided_ids, &strided_ids]).unwrap();
    assert_eq!(
        w3.to_vec::<u8>().unwrap(),
        w.to_vec::<u8>().unwrap().repeat(2)
    );
    assert_eq!(f32_bits(&s3), f32_bits(&s).repeat(2));
}
