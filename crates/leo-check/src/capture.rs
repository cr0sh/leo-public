//! Private, per-attempt snapshots of the files sent to the peer. Nothing from the live workspace is read by
//! the tar writer. A local race can restart preparation, but not a transfer or an admission.

use crate::stage::{self, TreeFile};
use crate::util::{HashCache, ProcId, sha256_file};
use leo_paths::host::signal_pending;
use std::fmt;
use std::fs;
use std::io;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Phase {
    Inventory,
    Capture,
    Verify,
}

#[derive(Debug)]
pub(crate) struct Race {
    pub phase: Phase,
    pub path: PathBuf,
    pub why: String,
}

impl fmt::Display for Race {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let phase = match self.phase {
            Phase::Inventory => "inventory",
            Phase::Capture => "capture",
            Phase::Verify => "verify",
        };
        write!(f, "{phase} {}: {}", self.path.display(), self.why)
    }
}

#[derive(Debug)]
pub(crate) enum StageError {
    Race(Race),
    Raced { attempts: usize, last: Race },
    Mismatch(String),
    Other(String),
}

impl fmt::Display for StageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Race(r) => r.fmt(f),
            Self::Raced { attempts, last } => write!(
                f,
                "not staged after {attempts} attempts: the workspace kept changing (last: {last})"
            ),
            Self::Mismatch(e) | Self::Other(e) => f.write_str(e),
        }
    }
}

impl From<String> for StageError {
    fn from(e: String) -> Self {
        Self::Other(e)
    }
}

pub(crate) fn disappeared(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
    )
}

pub(crate) fn changed(phase: Phase, p: &Path, why: impl ToString) -> StageError {
    StageError::Race(Race {
        phase,
        path: p.to_path_buf(),
        why: why.to_string(),
    })
}

pub(crate) const BACKOFF: &[Duration] = &[Duration::from_millis(500), Duration::from_secs(2)];

pub(crate) fn retry<T>(
    label: &str,
    backoff: &[Duration],
    hashes: &mut HashCache,
    note: &mut dyn FnMut(String),
    mut attempt: impl FnMut(usize, &mut HashCache) -> Result<T, StageError>,
) -> Result<T, StageError> {
    for i in 0.. {
        if signal_pending() != 0 {
            return Err(StageError::Other(format!(
                "{label}: interrupted before staging"
            )));
        }
        match attempt(i, hashes) {
            Err(StageError::Race(last)) => {
                hashes.forget(&last.path);
                let attempts = backoff.len() + 1;
                let Some(delay) = backoff.get(i) else {
                    return Err(StageError::Raced { attempts, last });
                };
                note(format!(
                    "{label}, attempt {}/{attempts}: {last}; retrying with a fresh inventory in {} ms",
                    i + 1,
                    delay.as_millis()
                ));
                std::thread::sleep(*delay);
            }
            result => return result,
        }
    }
    unreachable!()
}

pub(crate) fn before_build(
    ws: &Path,
    hashes: &mut HashCache,
    label: &str,
    focused: bool,
) -> Result<Vec<TreeFile>, StageError> {
    retry(label, BACKOFF, hashes, &mut |s| eprintln!("{s}"), |_, h| {
        stage::tree(ws, h, focused)
    })
}

#[derive(Debug)]
pub(crate) enum Point {
    AfterInventory,
    BeforeCapture,
    AfterCapture,
}

static NEXT: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug)]
pub(crate) struct Capture {
    pub dir: PathBuf,
}

impl Capture {
    pub fn new(ws: &Path) -> Result<Self, String> {
        let root = ws.join("target/leo-check-stage");
        let owner = ProcId::me().ok_or("cannot determine this process's identity for staging")?;
        fs::create_dir_all(&root).map_err(|e| format!("capture {}: {e}", root.display()))?;
        sweep(&root);
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = root.join(format!("{}.{}.{seq}", owner.pid, owner.start));
        // No sharing or reusing a directory, even with a stager in this process.
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&dir)
            .map_err(|e| format!("capture {}: {e}", dir.display()))?;
        Ok(Self { dir })
    }

    pub fn file(
        &self,
        src: &Path,
        rel: &Path,
        sha: &str,
        exec: bool,
    ) -> Result<PathBuf, StageError> {
        let dst = self.dir.join(rel);
        fs::create_dir_all(dst.parent().unwrap())
            .map_err(|e| format!("capture {}: {e}", dst.display()))?;
        let source_error = |e: io::Error| {
            if disappeared(&e)
                || matches!(
                    e.kind(),
                    io::ErrorKind::InvalidInput | io::ErrorKind::IsADirectory
                )
            {
                changed(Phase::Capture, src, e)
            } else {
                StageError::Other(format!("capture {}: {e}", src.display()))
            }
        };
        if !fs::symlink_metadata(src).map_err(source_error)?.is_file() {
            return Err(changed(Phase::Capture, src, "no longer a regular file"));
        }
        // On APFS, std can clone on the same volume. It is still a separate inode (never a hard link).
        fs::copy(src, &dst).map_err(source_error)?;
        let verify_error = |e| format!("verify capture of {}: {e}", src.display());
        let md = fs::symlink_metadata(&dst).map_err(verify_error)?;
        if !md.is_file() {
            return Err(changed(
                Phase::Verify,
                src,
                "capture was not a regular file",
            ));
        }
        let mode = md.permissions().mode();
        let received = sha256_file(&dst).map_err(verify_error)?;
        if received != sha {
            return Err(changed(
                Phase::Verify,
                src,
                format!(
                    "changed since the inventory (expected SHA-256 {sha}, received {received})"
                ),
            ));
        }
        if (mode & 0o111 != 0) != exec {
            return Err(changed(
                Phase::Verify,
                src,
                "executable mode changed since the inventory",
            ));
        }
        Ok(dst)
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn owner_gone(owner: ProcId) -> bool {
    match ProcId::of(owner.pid) {
        Some(current) => current != owner,
        None => {
            // Do not mistake a process lookup failure for proof that a live owner is gone.
            // SAFETY: a positive pid and signal 0 only check process existence.
            (unsafe { libc::kill(owner.pid, 0) == -1 })
                && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
        }
    }
}
fn sweep(root: &Path) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for e in entries.flatten() {
        let name = e.file_name();
        let Some(name) = name.to_str() else { continue };
        let mut parts = name.split('.');
        if let (Some(pid), Some(start), Some(_), None) = (
            parts.next().and_then(|p| p.parse::<i32>().ok()),
            parts.next().and_then(|p| p.parse::<u64>().ok()),
            parts.next().and_then(|p| p.parse::<usize>().ok()),
            parts.next(),
        ) && pid > 0
            && start > 0
            && owner_gone(ProcId { pid, start })
            && e.file_type().is_ok_and(|t| t.is_dir())
        {
            let _ = fs::remove_dir_all(e.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::sha256_hex;

    #[test]
    fn replacing_a_path_between_inventory_and_copy_does_not_publish_it() {
        let d = tempfile::tempdir().unwrap();
        let src = d.path().join("tracked.txt");
        fs::write(&src, "old").unwrap();
        let sha = sha256_file(&src).unwrap();
        let replacement = d.path().join("replacement");
        fs::write(&replacement, "replacement").unwrap();
        fs::rename(replacement, &src).unwrap();
        let cap = Capture::new(d.path()).unwrap();
        let err = cap
            .file(&src, Path::new("tree/tracked.txt"), &sha, false)
            .unwrap_err();
        assert!(
            matches!(err, StageError::Race(Race { phase: Phase::Verify, path, .. }) if path == src)
        );
        let dir = cap.dir.clone();
        drop(cap);
        assert!(!dir.exists());
    }

    #[test]
    fn a_verify_race_invalidates_even_a_matching_cache_stamp() {
        let d = tempfile::tempdir().unwrap();
        let src = d.path().join("tracked.txt");
        fs::write(&src, "new").unwrap();
        let mut cache = HashCache::open(None);
        // Model a stale inventory cache entry whose stat stamp appears to match.
        cache.record(&src, &sha256_hex(b"old")).unwrap();
        let mut notes = Vec::new();
        let bytes = retry(
            "stage",
            &[Duration::ZERO],
            &mut cache,
            &mut |s| notes.push(s),
            |_, cache| {
                let expected = cache.sha256(&src).unwrap();
                let cap = Capture::new(d.path())?;
                let copy = cap.file(&src, Path::new("tree/tracked.txt"), &expected, false)?;
                Ok(fs::read_to_string(copy).unwrap())
            },
        )
        .unwrap();
        assert_eq!(bytes, "new");
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains("verify ") && notes[0].contains("retrying"));
    }
}
