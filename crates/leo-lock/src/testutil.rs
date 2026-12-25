use crate::{LeaseFd, Mode};
use std::ffi::CString;
use std::fs;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::macos::fs::MetadataExt;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::sync::{Once, mpsc};
use std::time::{Duration, Instant, SystemTime};

const PREFIX: &str = "leo-lock-scratch-";
const LIMIT: Duration = Duration::from_secs(10);
static SWEEP: Once = Once::new();

pub(crate) fn take_lease(path: &Path, mode: Mode) -> LeaseFd {
    let deadline = Instant::now() + LIMIT;
    loop {
        if let Some(lease) = LeaseFd::try_lock(path, mode).unwrap() {
            return lease;
        }
        assert!(Instant::now() < deadline, "the lock stayed busy");
        std::thread::sleep(Duration::from_millis(10));
    }
}

pub(crate) fn is_cloexec(lease: &LeaseFd) -> bool {
    // SAFETY: lease owns an open descriptor; F_GETFD only reads its flags.
    let flags = unsafe { libc::fcntl(lease.as_raw_fd(), libc::F_GETFD) };
    assert!(flags >= 0, "F_GETFD failed");
    flags & libc::FD_CLOEXEC != 0
}

pub(crate) struct Scratch(tempfile::TempDir);

impl Scratch {
    pub(crate) fn new() -> Self {
        let root = std::env::var_os("LEO_LOCK_TEST_SCRATCH") // optional: another filesystem for scratch dirs
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        SWEEP.call_once(|| sweep(&root));
        Self(
            tempfile::Builder::new()
                .prefix(PREFIX)
                .tempdir_in(root)
                .unwrap(),
        )
    }

    /// A scratch directory with a short path (in `/tmp`), so a Unix socket path inside it fits.
    pub(crate) fn short() -> Self {
        Self(
            tempfile::Builder::new()
                .prefix("ll")
                .tempdir_in("/tmp")
                .unwrap(),
        )
    }

    pub(crate) fn path(&self) -> &Path {
        self.0.path()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let path = self.0.path();
        let found = flagged(path);
        let result = clear_and_remove(path);
        if !std::thread::panicking() {
            let found = found.unwrap_or_else(|e| panic!("inspect {}: {e}", path.display()));
            result.unwrap_or_else(|e| panic!("remove {}: {e}", path.display()));
            assert!(!path.exists(), "scratch root remains: {}", path.display());
            assert!(found.is_empty(), "immutable entries remained: {found:?}");
        }
    }
}

fn sweep(root: &Path) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        if !entry.file_name().to_string_lossy().starts_with(PREFIX) {
            continue;
        }
        let path = entry.path();
        let Ok(md) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !md.file_type().is_dir() {
            continue;
        }
        if md
            .modified()
            .ok()
            .and_then(|t| SystemTime::now().duration_since(t).ok())
            .is_some_and(|age| age > Duration::from_secs(3600))
        {
            let _ = clear_and_remove(&path); // best effort: debris of a killed run
        }
    }
}

pub(crate) fn flags(path: &Path) -> io::Result<u32> {
    Ok(fs::symlink_metadata(path)?.st_flags())
}

fn flagged(path: &Path) -> io::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    collect_flagged(path, &mut out)?;
    Ok(out)
}

fn collect_flagged(path: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    let md = fs::symlink_metadata(path)?;
    if md.st_flags() & libc::UF_IMMUTABLE != 0 {
        out.push(path.to_owned());
    }
    if md.file_type().is_dir() {
        for entry in fs::read_dir(path)? {
            collect_flagged(&entry?.path(), out)?;
        }
    }
    Ok(())
}

pub(crate) fn assert_no_flags(root: &Path) {
    let found = flagged(root).unwrap();
    assert!(found.is_empty(), "immutable entries remained: {found:?}");
}

fn clear_and_remove(path: &Path) -> io::Result<()> {
    let md = match fs::symlink_metadata(path) {
        Ok(md) => md,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    if md.st_flags() & libc::UF_IMMUTABLE != 0 {
        let name =
            CString::new(path.as_os_str().as_bytes()).map_err(|_| io::ErrorKind::InvalidInput)?;
        let link = if md.file_type().is_symlink() {
            libc::O_SYMLINK
        } else {
            libc::O_NOFOLLOW
        };
        // SAFETY: name is NUL-terminated; the returned descriptor is checked and owned below.
        let fd = unsafe { libc::open(name.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC | link) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fd was just opened and ownership is transferred to File.
        let file = unsafe { fs::File::from_raw_fd(fd) };
        // SAFETY: file owns a valid descriptor; only the user immutable bit is cleared.
        if unsafe { libc::fchflags(file.as_raw_fd(), md.st_flags() & !libc::UF_IMMUTABLE) } != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    if md.file_type().is_dir() {
        for entry in fs::read_dir(path)? {
            clear_and_remove(&entry?.path())?;
        }
        fs::remove_dir(path)
    } else {
        fs::remove_file(path)
    }
}

pub(crate) struct Gate {
    name: &'static str,
    tx: mpsc::Sender<()>,
    rx: mpsc::Receiver<()>,
}
impl Gate {
    pub(crate) fn new(name: &'static str) -> Self {
        let (tx, rx) = mpsc::channel();
        Self { name, tx, rx }
    }
    pub(crate) fn sender(&self) -> mpsc::Sender<()> {
        self.tx.clone()
    }
    pub(crate) fn wait(&self) {
        self.rx
            .recv_timeout(LIMIT)
            .unwrap_or_else(|e| panic!("gate {}: {e}", self.name));
    }
}

pub(crate) fn eventually(timeout: Duration, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout.min(LIMIT);
    while !condition() {
        assert!(Instant::now() < deadline, "condition timed out");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// A lease epoch's roots in `root`: `journal/`, `private/`, and the names `state/lock` and `state/dfly2-lock`.
pub(crate) fn epoch_roots(root: &Path) -> crate::Roots {
    for d in ["journal", "private", "state"] {
        fs::create_dir(root.join(d)).unwrap();
    }
    crate::Roots::new(
        &root.join("journal"),
        &root.join("private"),
        &root.join("state/lock"),
        &root.join("state/dfly2-lock"),
    )
    .unwrap()
}

/// One entry of [`tree`]: its kind, flags, inode, and its bytes (a file) or target (a link).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    kind: &'static str,
    flags: u32,
    ino: u64,
    data: Vec<u8>,
}

/// Everything under `root`, links not followed.
pub(crate) fn tree(root: &Path) -> std::collections::BTreeMap<PathBuf, Entry> {
    let mut out = std::collections::BTreeMap::new();
    let mut todo = vec![root.to_owned()];
    while let Some(p) = todo.pop() {
        let md = fs::symlink_metadata(&p).unwrap();
        let ft = md.file_type();
        let (kind, data) = if ft.is_symlink() {
            (
                "link",
                fs::read_link(&p).unwrap().into_os_string().into_vec(),
            )
        } else if ft.is_dir() {
            todo.extend(fs::read_dir(&p).unwrap().map(|e| e.unwrap().path()));
            ("dir", Vec::new())
        } else if ft.is_file() {
            ("file", fs::read(&p).unwrap())
        } else {
            ("other", Vec::new())
        };
        let entry = Entry {
            kind,
            flags: md.st_flags(),
            ino: md.st_ino(),
            data,
        };
        out.insert(p, entry);
    }
    out
}

/// Takes the epoch's journal lock, waiting a bounded time for a copy that a concurrent `fork` in another test
/// briefly holds before its `exec`.
pub(crate) fn lock_soon(epoch: &crate::Epoch) -> crate::Locked<'_> {
    let deadline = Instant::now() + LIMIT;
    loop {
        match epoch.lock() {
            Ok(l) => return l,
            Err(crate::EpochError::Busy) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => panic!("the journal lock: {e}"),
        }
    }
}

/// A well-formed anchor identity of host `host` that no anchor measures (for fake anchors and record tests).
pub(crate) fn fake_anchor(host: u32) -> crate::AnchorId {
    let id = |n: u64| crate::journal::IdRec { dev: 9, ino: n };
    crate::AnchorId {
        host,
        boot: "11111111-2222-3333-4444-555555555555".into(),
        machine: "1".repeat(64),
        volume: "2".repeat(64),
        lease_dir: format!("/remote{host}/lease"),
        lease_dir_id: id(100 + u64::from(host)),
        gpu_lock: format!("/remote{host}/gpu.lock"),
        lease_lock_id: id(200 + u64::from(host)),
    }
}

/// Begins a managed epoch over `adm`'s roots with id `n`, with `anchors` for its remote hosts.
pub(crate) fn begin_managed(adm: &crate::Admission, n: u32, anchors: Vec<crate::AnchorId>) {
    let topology = adm.roots().topology(anchors).unwrap();
    lock_soon(adm.epoch())
        .begin_managed(
            crate::BeginParams {
                id: format!("{n:032x}"),
                since: "2026-12-13T00:00:00Z".into(),
            },
            &topology,
        )
        .unwrap();
}

/// Ends the epoch as `end_epoch` does after its fences, without them: a fixture's cleanup when nothing of the
/// epoch is left.
pub(crate) fn end_unfenced(epoch: &crate::Epoch) {
    lock_soon(epoch)
        .end_fenced(&mut |_| std::ops::ControlFlow::Continue(()))
        .unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn panic_cleans_immutable_files_directories_and_links() {
        let scratch = Scratch::new();
        let root = scratch.path().to_owned();
        let dir = root.join("dir");
        fs::create_dir(&dir).unwrap();
        let file = dir.join("file");
        fs::write(&file, "data").unwrap();
        let link = root.join("link");
        symlink(&dir, &link).unwrap();
        for path in [&file, &dir, &link] {
            let name = CString::new(path.as_os_str().as_bytes()).unwrap();
            let opts = if path == &link {
                libc::O_SYMLINK
            } else {
                libc::O_NOFOLLOW
            };
            // SAFETY: the name is NUL-terminated and the result is checked and closed.
            let fd = unsafe { libc::open(name.as_ptr(), libc::O_RDONLY | opts) };
            assert!(fd >= 0);
            // SAFETY: fd is a valid open descriptor; ownership moves into File.
            let opened = unsafe { fs::File::from_raw_fd(fd) };
            // SAFETY: opened owns the descriptor.
            assert_eq!(
                unsafe { libc::fchflags(opened.as_raw_fd(), libc::UF_IMMUTABLE) },
                0
            );
        }
        let result = std::panic::catch_unwind(|| {
            let _scratch = scratch;
            panic!("exercise cleanup");
        });
        assert!(result.is_err());
        assert!(fs::symlink_metadata(root).is_err());
    }
}
