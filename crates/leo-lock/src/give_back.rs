//! Gives the cached GPU test fixtures back to the kernel's inactive list, where [`crate::mem`] counts file cache as
//! available. A test's use of them on the GPU leaves their 21.5 GB on the active list, which is not counted.
//!
//! The pages stay cached with their contents, also under other processes' mappings; pages wired for a running test are
//! skipped (measured 2026-12-23; docs/check-performance.md, "Admission").
//!
//! A start of the routine check that is short of memory does it ([`give_back`]), and so does the end of a GPU test run
//! ([`at_run_end`], [`at_leased_run_end`]), on the host that ran it and while the GPU lock is still held.

use std::fs::File;
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::time::{Duration, Instant};

use leo_paths::Paths;
use leo_paths::host::signal_pending;

use crate::dirfd::Dir;

/// The most time the end of a run spends on it, checked between files and [`CHUNK`]s: it bounds the work, not a
/// system call that hangs.
const BUDGET: Duration = Duration::from_millis(500);
/// How much of a file one `madvise` covers: a whole number of pages.
const CHUNK: usize = 1 << 30;

/// Gives back the derived model fixtures under Leo's cache dir. Best effort: only the reading after it counts.
pub(crate) fn give_back(cache: &Path) {
    pass(cache, &|| false);
}

/// What one pass did: the files given back whole and their bytes, and the first thing that kept it from doing more.
#[derive(Debug, Default)]
struct Given {
    files: usize,
    bytes: u64,
    missed: Option<io::Error>,
}

/// One pass over the fixtures, until `stop`. An error leaves out what it is about, not the rest.
fn pass(cache: &Path, stop: &dyn Fn() -> bool) -> Given {
    let mut given = Given::default();
    for file in fixtures(cache, stop, &mut given.missed) {
        if stop() {
            given.missed.get_or_insert(stopped());
            break;
        }
        match deactivate(&file, stop) {
            Ok(bytes) => {
                given.files += 1;
                given.bytes += bytes;
            }
            Err(e) => {
                given.missed.get_or_insert(e);
            }
        }
    }
    given
}

/// The end of a GPU test run: its last test process is gone and this process still holds the GPU lock, so whoever
/// takes the lock next finds the memory counted. One pass within [`BUDGET`], which a signal cuts short. It says on
/// stderr what it did; nothing in it, not even a closed stderr, reaches the run's result.
pub(crate) fn at_run_end() {
    match Paths::from_env() {
        Ok(paths) => run_end(&paths),
        Err(e) => say(&format!("not given back: {e}")),
    }
}

/// [`at_run_end`] for the runner of a grant's tests, on the host of the grant. It does nothing unless this process
/// proves that its lease holds this host's GPU lock ([`crate::lease_gpu`]).
pub fn at_leased_run_end() {
    let held = Paths::from_env()
        .map_err(|e| e.to_string())
        .and_then(|paths| crate::lease_gpu(&paths.gpu_lock()).map(|()| paths));
    match held {
        Ok(paths) => run_end(&paths),
        Err(e) => say(&format!("not given back: {e}")),
    }
}

fn run_end(paths: &Paths) {
    let start = Instant::now();
    let given = pass(paths.cache_dir(), &|| {
        start.elapsed() >= BUDGET || signal_pending() != 0
    });
    say(&format!(
        "gave back {} files ({:.1} GB) in {:.3} s{}",
        given.files,
        given.bytes as f64 / 1e9,
        start.elapsed().as_secs_f64(),
        given
            .missed
            .map(|e| format!("; incomplete: {e}"))
            .unwrap_or_default()
    ));
}

/// Not `eprintln!`, which panics when stderr is gone.
fn say(what: &str) {
    let _ = writeln!(io::stderr(), "GPU test fixtures: {what}");
}

fn stopped() -> io::Error {
    io::Error::new(io::ErrorKind::TimedOut, "stopped before its end")
}

/// `<cache>/test-fixtures/{draft,reduced}/<sha256>`, the files `leo_model::fixtures` maps, and nothing else: no
/// link is followed, and a file with a second name is left out, since it may be something else's. The first error goes
/// to `missed`.
fn fixtures(cache: &Path, stop: &dyn Fn() -> bool, missed: &mut Option<io::Error>) -> Vec<File> {
    let mut found = Vec::new();
    let mut note = |e: io::Error| {
        missed.get_or_insert(e);
    };
    let root = match Dir::open(cache).and_then(|d| d.map_or(Ok(None), |d| d.sub("test-fixtures"))) {
        Ok(Some(root)) => root,
        Ok(None) => return found,
        Err(e) => {
            note(e);
            return found;
        }
    };
    for kind in ["draft", "reduced"] {
        if stop() {
            note(stopped());
            return found;
        }
        let dir = match root.sub(kind) {
            Ok(Some(dir)) => dir,
            Ok(None) => continue,
            Err(e) => {
                note(e);
                continue;
            }
        };
        let names = dir.names_until(stop).unwrap_or_else(|e| {
            note(e);
            Vec::new()
        });
        for name in names {
            if stop() {
                note(stopped());
                return found;
            }
            let sha256 = name.len() == 64 && name.as_bytes().iter().all(u8::is_ascii_hexdigit);
            if !sha256 {
                continue;
            }
            match dir.existing(&name) {
                Ok(Some(file)) if file.metadata().is_ok_and(|m| m.nlink() == 1) => found.push(file),
                Ok(_) => {}
                Err(e) => note(e),
            }
        }
    }
    found
}

/// Moves the file's cached pages to the inactive list, through a mapping of its own that touches none of them. Its
/// length; an error when `stop` came before the end.
fn deactivate(file: &File, stop: &dyn Fn() -> bool) -> io::Result<u64> {
    let bytes = file.metadata()?.len();
    let len = usize::try_from(bytes).map_err(io::Error::other)?;
    if len == 0 {
        return Ok(0);
    }
    // SAFETY: a new read-only mapping, which nothing reads; each madvise gets a range of it that starts on a page (a
    // multiple of CHUNK), and munmap exactly it.
    unsafe {
        let map = libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            0,
        );
        if map == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let done = (0..len).step_by(CHUNK).try_for_each(|at| {
            if stop() {
                return Err(stopped());
            }
            match libc::madvise(map.byte_add(at), CHUNK.min(len - at), libc::MADV_DONTNEED) {
                0 => Ok(()),
                _ => Err(io::Error::last_os_error()),
            }
        });
        libc::munmap(map, len);
        done.map(|()| bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;

    /// How many pages of the file are in memory.
    fn resident(file: &File) -> usize {
        let len = file.metadata().unwrap().len() as usize;
        let mut pages = vec![0; len.div_ceil(crate::mem::page_size() as usize)];
        // SAFETY: a mapping of the whole file, and one byte for each of its pages.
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
            assert_eq!(libc::mincore(map, len, pages.as_mut_ptr()), 0);
            libc::munmap(map, len);
        }
        pages.iter().filter(|&&p| p & 1 != 0).count()
    }

    #[test]
    fn only_the_fixtures_are_given_back_and_stay_cached() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().join("test-fixtures");
        let name = |c: char| c.to_string().repeat(64);
        let bytes: Vec<u8> = (0..1u32 << 18).flat_map(u32::to_le_bytes).collect();
        for kind in ["draft", "reduced", "token-map"] {
            let dir = root.join(kind);
            fs::create_dir_all(&dir).unwrap();
            for file in [&*name('a'), "short", ".lock"] {
                fs::write(dir.join(file), &bytes).unwrap();
            }
            symlink(dir.join("short"), dir.join(name('b'))).unwrap();
            let fifo = std::ffi::CString::new(dir.join(name('c')).as_os_str().as_bytes()).unwrap();
            // SAFETY: a NUL-terminated path.
            assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
            fs::create_dir(dir.join(name('d'))).unwrap();
            fs::write(dir.join(name('e')), &bytes).unwrap();
            fs::hard_link(dir.join(name('e')), dir.join(name('f'))).unwrap();
        }
        let mut missed = None;
        let inodes: Vec<u64> = fixtures(d.path(), &|| false, &mut missed)
            .iter()
            .map(|f| f.metadata().unwrap().ino())
            .collect();
        assert!(missed.is_some(), "the hash-named link, FIFO and directory");
        let files = ["draft", "reduced"].map(|kind| root.join(kind).join(name('a')));
        assert_eq!(
            inodes,
            files.clone().map(|p| fs::metadata(p).unwrap().ino())
        );

        let before = files.clone().map(|p| resident(&File::open(p).unwrap()));
        assert!(before.iter().all(|&pages| pages > 0));
        give_back(d.path());
        for (path, before) in files.iter().zip(before) {
            let file = File::open(path).unwrap();
            deactivate(&file, &|| false).unwrap();
            assert_eq!(resident(&file), before);
            assert_eq!(fs::read(path).unwrap(), bytes);
        }
        deactivate(&tempfile::tempfile().unwrap(), &|| false).unwrap(); // an empty file

        // a linked directory on the way, and no cache at all
        let linked = d.path().join("linked");
        fs::create_dir(&linked).unwrap();
        symlink(&root, linked.join("test-fixtures")).unwrap();
        let mut missed = None;
        assert!(fixtures(&linked, &|| false, &mut missed).is_empty());
        assert!(missed.take().is_some());
        assert!(fixtures(&d.path().join("missing"), &|| false, &mut missed).is_empty());
        assert!(missed.is_none());
    }

    /// A cache dir whose two fixture directories hold one file of a page each.
    fn two_fixtures() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        for kind in ["draft", "reduced"] {
            let dir = d.path().join("test-fixtures").join(kind);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("a".repeat(64)), [1; 16384]).unwrap();
        }
        d
    }

    #[test]
    fn the_end_of_a_run_says_what_it_did_and_survives_a_closed_stderr() {
        const CHILD: &str = "LEO_TEST_RUN_END_CHILD";
        if let Ok(what) = std::env::var(CHILD) {
            if what == "signal" {
                leo_paths::host::install_signals();
                // SAFETY: a signal to this process, which records it.
                unsafe { libc::raise(libc::SIGTERM) };
            }
            return match &*what {
                "lease" => at_leased_run_end(),
                _ => at_run_end(),
            };
        }
        let d = tempfile::tempdir().unwrap();
        fs::rename(two_fixtures().keep(), d.path().join("leo")).unwrap();
        let child = |what: &str| {
            let mut c = std::process::Command::new(std::env::current_exe().unwrap());
            c.args(["--exact", "--nocapture"])
                .arg("give_back::tests::the_end_of_a_run_says_what_it_did_and_survives_a_closed_stderr")
                .env(CHILD, what)
                .env("HOME", d.path())
                .env("XDG_CACHE_HOME", d.path())
                .env("XDG_STATE_HOME", d.path());
            c
        };
        let says = |c: &mut std::process::Command| {
            let o = c.output().unwrap();
            assert!(o.status.success());
            String::from_utf8(o.stderr).unwrap()
        };
        let whole = says(&mut child("end"));
        assert!(
            whole.contains("GPU test fixtures: gave back 2 files (0.0 GB) in ")
                && !whole.contains("incomplete"),
            "{whole}"
        );
        let cut = says(&mut child("signal"));
        assert!(
            cut.contains("gave back 0 files") && cut.contains("; incomplete: "),
            "{cut}"
        );
        // this process's descriptors hold no lease of that state dir
        let e = says(&mut child("lease"));
        assert!(e.contains("GPU test fixtures: not given back: "), "{e}");
        let e = says(
            child("end")
                .env_remove("HOME")
                .env_remove("XDG_CACHE_HOME")
                .env_remove("XDG_STATE_HOME"),
        );
        assert!(e.contains("not given back: HOME is not set"), "{e}");
        for what in ["end", "lease"] {
            let (reader, writer) = io::pipe().unwrap();
            drop(reader);
            let status = child(what)
                .stdout(std::process::Stdio::null())
                .stderr(writer)
                .status()
                .unwrap();
            assert!(status.success(), "{what}: {status}");
        }
    }

    #[test]
    fn a_pass_ends_when_told_to_and_says_what_it_missed() {
        let d = two_fixtures();
        let whole = pass(d.path(), &|| false);
        assert_eq!((whole.files, whole.bytes), (2, 32768));
        assert!(whole.missed.is_none());
        // however late it is told: no more work on any of many files, and never a silently shorter pass
        for n in 0..20 {
            let file = d.path().join(format!("test-fixtures/draft/{n:064x}"));
            fs::write(file, [1; 16384]).unwrap();
        }
        let checks = std::cell::Cell::new(0);
        let count = |limit: usize| {
            checks.set(0);
            pass(d.path(), &|| {
                checks.set(checks.get() + 1);
                checks.get() > limit
            })
        };
        count(usize::MAX);
        let all = checks.get();
        for limit in 0..all {
            let cut = count(limit);
            assert!(cut.files < 22, "{limit}");
            assert_eq!(cut.missed.unwrap().kind(), io::ErrorKind::TimedOut);
            // then at most one look each before the next directory and the first file
            assert!(checks.get() <= limit + 3, "{limit}: {}", checks.get());
        }
        assert_eq!(count(all).files, 22);
        // a directory that is something else: its error, and the other one's file
        let draft = d.path().join("test-fixtures/draft");
        fs::remove_dir_all(&draft).unwrap();
        fs::write(&draft, "").unwrap();
        let rest = pass(d.path(), &|| false);
        assert_eq!(rest.files, 1);
        assert!(rest.missed.unwrap().to_string().contains("not a directory"));
    }
}
