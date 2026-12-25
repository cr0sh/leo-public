//! Small helpers shared by the modules: hashing (with a stat-keyed cache), the batch ssh argv and
//! process identity (pid plus start time). Signals, quoting and atomic writes are [`leo_paths::host`]'s.

use leo_paths::host::{Ssh, write_atomic_synced};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// The sha256 of `bytes`, lower-case hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// The sha256 of the file at `p`, lower-case hex.
pub fn sha256_file(p: &Path) -> io::Result<String> {
    let mut f = fs::File::open(p)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

/// Whether `s` is 64 lower-case hex digits.
pub fn is_sha(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// A file's identity for the hash cache: inode, size, and modification and status-change times (ns). Any write,
/// truncation, rename over or `utimes` changes the status-change time, which a process cannot set back; so a cached
/// hash is reused only while the file is provably untouched (short of a clock change or raw device writes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Stamp {
    size: u64,
    mtime_ns: i128,
    ctime_ns: i128,
    ino: u64,
    sha256: String,
}

fn stamp_of(m: &fs::Metadata, sha256: String) -> Stamp {
    Stamp {
        size: m.len(),
        mtime_ns: m.mtime() as i128 * 1_000_000_000 + m.mtime_nsec() as i128,
        ctime_ns: m.ctime() as i128 * 1_000_000_000 + m.ctime_nsec() as i128,
        ino: m.ino(),
        sha256,
    }
}

/// sha256 of files, cached by path and [`Stamp`] in a JSON file; a file whose stamp changed is hashed again.
pub struct HashCache {
    path: Option<PathBuf>,
    map: BTreeMap<String, Stamp>,
    dirty: bool,
}

impl HashCache {
    /// The cache stored at `path` (missing or unreadable: empty). `None`: in memory only.
    pub fn open(path: Option<PathBuf>) -> HashCache {
        let map = path
            .as_ref()
            .and_then(|p| fs::read(p).ok())
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        HashCache {
            path,
            map,
            dirty: false,
        }
    }

    /// The sha256 of the file at `p` (links followed).
    pub fn sha256(&mut self, p: &Path) -> io::Result<String> {
        let m = fs::metadata(p)?;
        let key = p.to_string_lossy().into_owned();
        if let Some(s) = self.map.get(&key)
            && *s == stamp_of(&m, s.sha256.clone())
        {
            return Ok(s.sha256.clone());
        }
        let sha = sha256_file(p)?;
        // a file that changed while it was hashed is not cached
        let after = fs::metadata(p)?;
        if stamp_of(&after, String::new()) == stamp_of(&m, String::new()) {
            self.map.insert(key, stamp_of(&m, sha.clone()));
            self.dirty = true;
        }
        Ok(sha)
    }

    pub(crate) fn forget(&mut self, p: &Path) {
        self.dirty |= self.map.remove(p.to_string_lossy().as_ref()).is_some();
    }

    pub(crate) fn retain(&mut self, keep: impl Fn(&Path) -> bool) {
        let before = self.map.len();
        self.map.retain(|p, _| keep(Path::new(p)));
        self.dirty |= self.map.len() != before;
    }
    /// Records `sha256` for the file at `p` as it is now (its bytes were just hashed while written, by this process).
    pub fn record(&mut self, p: &Path, sha256: &str) -> io::Result<()> {
        let m = fs::metadata(p)?;
        self.map.insert(
            p.to_string_lossy().into_owned(),
            stamp_of(&m, sha256.to_string()),
        );
        self.dirty = true;
        Ok(())
    }

    /// Writes the cache back (best effort: a cache that cannot be written only costs time).
    pub fn save(&mut self) {
        if let (true, Some(p)) = (self.dirty, &self.path) {
            if let Ok(b) = serde_json::to_vec(&self.map) {
                let _ = write_atomic_synced(p, &b);
            }
            self.dirty = false;
        }
    }
}

/// The ssh of every remote command of this crate: never a terminal (a pty would echo what goes on standard input,
/// such as a lease capability, back into the captured output), with keep-alives.
pub fn ssh_argv(alias: &str, remote: &str) -> Vec<String> {
    let ssh = Ssh {
        tty: Some(false),
        ..Ssh::SESSION
    };
    ssh.argv(&[], alias, Some(remote))
}

/// Seconds since the Unix epoch.
pub fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// A process's start time in microseconds since the epoch, or None when there is no such process.
pub fn proc_start(pid: i32) -> Option<u64> {
    if pid <= 0 {
        return None;
    }
    // SAFETY: proc_bsdinfo is plain data, and proc_pidinfo writes at most `size` bytes into it.
    unsafe {
        let mut info: libc::proc_bsdinfo = std::mem::zeroed();
        let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
        let n = libc::proc_pidinfo(
            pid,
            libc::PROC_PIDTBSDINFO,
            0,
            (&mut info as *mut libc::proc_bsdinfo).cast(),
            size,
        );
        if n != size {
            return None;
        }
        Some(info.pbi_start_tvsec * 1_000_000 + info.pbi_start_tvusec)
    }
}

/// A recorded process: its pid and start time, so a reused pid is never taken for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcId {
    pub pid: i32,
    pub start: u64,
}

impl ProcId {
    /// This process.
    pub fn me() -> Option<ProcId> {
        Self::of(std::process::id() as i32)
    }

    pub fn of(pid: i32) -> Option<ProcId> {
        proc_start(pid).map(|start| ProcId { pid, start })
    }

    /// Whether the recorded process still exists (same pid and the same start time). A zombie still counts.
    pub fn alive(&self) -> bool {
        proc_start(self.pid) == Some(self.start)
    }

    /// Sends `sig` when the process is still the recorded one; whether it was sent.
    pub fn signal(&self, sig: i32) -> bool {
        // SAFETY: a signal to a pid checked against its start time just now.
        self.alive() && unsafe { libc::kill(self.pid, sig) } == 0
    }
}

/// The live processes of process group `pgid` (zombies included), or Err when they cannot be listed.
pub fn group_members(pgid: i32) -> Result<Vec<i32>, String> {
    let mut buf = vec![0i32; 4096];
    // SAFETY: the buffer holds `buf.len()` pids; the call writes at most its byte size.
    let n = unsafe {
        libc::proc_listpgrppids(
            pgid,
            buf.as_mut_ptr().cast(),
            (buf.len() * std::mem::size_of::<i32>()) as libc::c_int,
        )
    };
    if n < 0 {
        return Err(format!(
            "listing process group {pgid}: {}",
            io::Error::last_os_error()
        ));
    }
    buf.truncate((n as usize).min(4096));
    Ok(buf
        .into_iter()
        .filter(|&p| p > 0 && proc_start(p).is_some())
        .collect())
}

/// The cache dir of this crate on this host, `<cache>/check` (leo_paths, XDG).
pub fn check_cache() -> Result<PathBuf, String> {
    leo_paths::Paths::from_env()
        .map(|p| p.cache_dir().join("check"))
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssh_argv_is_batch_without_a_terminal() {
        let v = ssh_argv("-x", "echo");
        assert_eq!(v[..2], ["ssh", "-T"]);
        assert!(v.contains(&"BatchMode=yes".to_string()));
        assert_eq!(&v[v.len() - 3..], ["--", "-x", "echo"]);
    }

    #[test]
    fn hash_cache_rehashes_a_changed_file() {
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("f");
        fs::write(&f, b"one").unwrap();
        let cache = d.path().join("c.json");
        let mut c = HashCache::open(Some(cache.clone()));
        assert_eq!(c.sha256(&f).unwrap(), sha256_hex(b"one"));
        c.save();
        let mut c = HashCache::open(Some(cache));
        assert_eq!(c.sha256(&f).unwrap(), sha256_hex(b"one"));
        fs::write(&f, b"three").unwrap();
        assert_eq!(c.sha256(&f).unwrap(), sha256_hex(b"three"));
        assert!(is_sha(&sha256_hex(b"")));
        assert!(!is_sha("ABC"));
    }

    #[test]
    fn process_identity_includes_the_start_time() {
        let me = ProcId::me().unwrap();
        assert!(me.alive());
        let other = ProcId {
            pid: me.pid,
            start: me.start + 1,
        };
        assert!(!other.alive());
        assert!(!other.signal(0));
        let mut c = std::process::Command::new("/bin/sleep")
            .arg("5")
            .spawn()
            .unwrap();
        let p = ProcId::of(c.id() as i32).unwrap();
        assert!(p.signal(libc::SIGKILL));
        c.wait().unwrap();
        assert!(!p.alive());
    }
}
