//! The machine-wide GPU test lock `gpu.lock`: each holder owns an exclusive `flock` and records its name.
//! Tests under a lease prove ownership and use the nested lock; other tests hold the machine lock.

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use leo_paths::host::pid_alive;

/// Set to [`GPU_LOCK_HELD`] in the environment of `leoctl acquire`'s command.
pub const GPU_LOCK_ENV: &str = "LEO_GPU_LOCK";
pub const GPU_LOCK_HELD: &str = "held";

/// `gpu.lock` in Leo's state dir (`leo_paths::gpu_lock`). Panics when HOME is needed and not set.
pub fn gpu_lock_path() -> PathBuf {
    leo_paths::gpu_lock()
}

static HOLDER_NAME: OnceLock<&'static str> = OnceLock::new();

/// Names this process in the lock file (`pid N name`) instead of its executable's file name: the `leo`
/// executable runs as `leoctl`, `leo-rank` or `leo-shmd`, and its file name says none of them. Set once, first
/// thing in `main`; later calls are ignored.
pub fn set_holder_name(name: &'static str) {
    let _ = HOLDER_NAME.set(name);
}

/// The name set by [`set_holder_name`], else this executable's file name (test processes).
pub(crate) fn holder_name() -> String {
    if let Some(n) = HOLDER_NAME.get() {
        return (*n).to_string();
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default()
}

/// The held GPU lock; dropping it closes the file, which releases the flock.
#[derive(Debug)]
pub(crate) struct GpuGuard {
    file: File,
}

impl GpuGuard {
    pub(crate) fn fd(&self) -> std::os::fd::RawFd {
        self.file.as_raw_fd()
    }
    /// Wraps the file `f` that holds the flock, and records this process in it (best effort).
    pub(crate) fn new(f: File) -> Self {
        Self::named(f, &holder_name())
    }
    /// [`GpuGuard::new`] with the holder's name.
    pub(crate) fn named(mut f: File, name: &str) -> Self {
        if f.set_len(0).is_ok() {
            let _ = writeln!(f, "pid {} {name}", std::process::id());
        }
        GpuGuard { file: f }
    }
}

/// Who holds the lock at `path`, as its text says (`pid N exe`), or why that is not known.
pub(crate) fn gpu_lock_holder(path: &Path) -> String {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let line = text.lines().next().unwrap_or("").trim();
    match line
        .strip_prefix("pid ")
        .and_then(|r| r.split_whitespace().next())
    {
        Some(pid) if pid.parse::<i32>().is_ok_and(pid_alive) => line.to_string(),
        _ => "an unrecorded process".to_string(),
    }
}

/// Whether the legacy marker is present (it is not proof of a lease).
pub(crate) fn held_by_acquire() -> bool {
    std::env::var_os(GPU_LOCK_ENV) == Some(OsString::from(GPU_LOCK_HELD))
}

/// Whether someone else holds the lock at `path` now.
#[cfg(test)]
pub(crate) fn is_held(path: &Path) -> io::Result<bool> {
    let f = open(path)?;
    Ok(!try_flock(&f, path)?) // a lock taken here is released when `f` closes
}

/// Opens (creates) the lock file at `path`, and its directory when missing (the state dir on first use).
pub(crate) fn open(path: &Path) -> io::Result<File> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)
            .map_err(|e| io::Error::new(e.kind(), format!("mkdir {}: {e}", dir.display())))?;
    }
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| io::Error::new(e.kind(), format!("open {}: {e}", path.display())))
}

/// `LOCK_EX | LOCK_NB`: true when taken, false when another holds it.
pub(crate) fn try_flock(f: &File, path: &Path) -> io::Result<bool> {
    try_flock_op(f, path, libc::LOCK_EX)
}

/// `op | LOCK_NB` (`op` is `LOCK_EX` or `LOCK_SH`): true when taken, false when another holds it in a
/// conflicting mode.
pub(crate) fn try_flock_op(f: &File, path: &Path, op: libc::c_int) -> io::Result<bool> {
    loop {
        // SAFETY: flock on a file descriptor we own.
        if unsafe { libc::flock(f.as_raw_fd(), op | libc::LOCK_NB) } == 0 {
            return Ok(true);
        }
        let e = io::Error::last_os_error();
        match e.raw_os_error() {
            Some(libc::EWOULDBLOCK) => return Ok(false),
            Some(libc::EINTR) => continue,
            _ => return Err(flock_err(path, e)),
        }
    }
}

fn flock_err(path: &Path, e: io::Error) -> io::Error {
    io::Error::new(e.kind(), format!("flock {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holder_name_child() {
        let Some(path) = std::env::var_os("LEO_HOLDER_NAME_TEST") else {
            return;
        };
        set_holder_name("leoctl");
        let path = PathBuf::from(path);
        let file = open(&path).unwrap();
        assert!(try_flock(&file, &path).unwrap());
        let _guard = GpuGuard::new(file);
        let expected = format!("pid {} leoctl", std::process::id());
        assert_eq!(std::fs::read_to_string(&path).unwrap().trim(), expected);
        assert_eq!(gpu_lock_holder(&path), expected);
    }

    #[test]
    fn gpu_lock_file_names_the_set_holder() {
        let d = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "gpu::tests::holder_name_child", "--nocapture"])
            .env("LEO_HOLDER_NAME_TEST", d.path().join("gpu.lock"))
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
