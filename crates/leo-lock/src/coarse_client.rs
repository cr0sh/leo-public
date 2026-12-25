//! Test client implementing the older directory-lock operations at a guard name.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::sleep;
use std::time::{Duration, Instant, SystemTime};

use leo_paths::host::{hostname, pid_alive};

const STALE_AFTER: Duration = Duration::from_secs(60);
const RESIDENT_LINE: &str = "mode: shm-resident";

pub(crate) fn take(dir: &Path) -> io::Result<bool> {
    if !try_mkdir(dir)? {
        return Ok(false);
    }
    let holder = std::process::id();
    let text = format!(
        "project: leo\ntask: leo\npurpose: test\nhost: {}\nholder: {holder}\npids: leo ranks on every host\nsince: {}\n",
        hostname(),
        local_time("%a %b %e %H:%M:%S %Z %Y"),
    );
    let tmp = dir.join(format!("owner.tmp.{holder}"));
    fs::write(&tmp, text)?;
    fs::rename(&tmp, dir.join("owner"))?;
    Ok(true)
}

pub(crate) fn acquire(dir: &Path, timeout: Duration) -> io::Result<bool> {
    let deadline = Instant::now() + timeout;
    if let Some(parent) = dir.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    loop {
        if take(dir)? {
            return Ok(true);
        }
        if reap(dir, || {}) {
            continue;
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(false);
        }
        sleep(Duration::from_millis(20).min(left));
    }
}

pub(crate) fn reap(dir: &Path, after_read: impl FnOnce()) -> bool {
    let tk = suffixed(dir, ".takeover");
    if fs::metadata(&tk).is_ok_and(|m| age(&m) > STALE_AFTER) {
        let _ = fs::remove_dir(&tk);
    }
    if fs::create_dir(&tk).is_err() {
        return false;
    }
    let mut reaped = false;
    let owner_path = dir.join("owner");
    if let (Ok(text), Ok(meta)) = (fs::read_to_string(&owner_path), fs::metadata(&owner_path)) {
        after_read();
        let holder = field_word(&text, "holder").and_then(|h| h.parse::<i32>().ok());
        let host = field_word(&text, "host");
        if let Some(pid) = holder.filter(|p| *p > 0)
            && host.as_deref() == Some(hostname().as_str())
            && age(&meta) > STALE_AFTER
            && !pid_alive(pid)
        {
            let stale = suffixed(
                dir,
                &format!(
                    ".stale.{}.{}",
                    local_time("%Y%m%dT%H%M%S"),
                    std::process::id()
                ),
            );
            if fs::rename(dir, &stale).is_ok() {
                tracing::warn!(
                    "[lock] took over a stale lock (holder {pid} gone); old owner kept in {}/owner: {}",
                    stale.display(),
                    text.replace('\n', " ")
                );
                reaped = true;
            }
        }
    }
    let _ = fs::remove_dir(&tk);
    reaped
}

pub(crate) fn resident(dir: &Path) -> bool {
    has_line(&read_owner(dir), RESIDENT_LINE)
}

pub(crate) fn release(dir: &Path) -> io::Result<()> {
    let holder = std::process::id().to_string();
    let owner = read_owner(dir);
    if has_line(&owner, &format!("holder: {holder}")) {
        static N: AtomicU64 = AtomicU64::new(0);
        let aside = suffixed(
            dir,
            &format!(
                ".released.{}.{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ),
        );
        fs::rename(dir, &aside)?;
        let mut removed = fs::remove_dir_all(&aside);
        for _ in 0..10 {
            if removed.is_ok() {
                break;
            }
            sleep(Duration::from_millis(10));
            removed = fs::remove_dir_all(&aside);
        }
        if let Err(e) = removed {
            tracing::warn!("[lock] released, but {} is left: {e}", aside.display());
        }
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("not holder {holder}: {}", owner.replace('\n', " ")),
        ))
    }
}

fn try_mkdir(dir: &Path) -> io::Result<bool> {
    match fs::create_dir(dir) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(false),
        Err(e) => Err(e),
    }
}

fn suffixed(p: &Path, suffix: &str) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

fn age(m: &fs::Metadata) -> Duration {
    m.modified()
        .ok()
        .and_then(|t| SystemTime::now().duration_since(t).ok())
        .unwrap_or_default()
}

pub(crate) fn read_owner(dir: &Path) -> String {
    fs::read_to_string(dir.join("owner")).unwrap_or_default()
}

fn has_line(text: &str, want: &str) -> bool {
    text.lines().any(|l| l == want)
}

fn field_word(text: &str, key: &str) -> Option<String> {
    let line = text
        .lines()
        .find(|l| l.split_whitespace().next() == Some(&format!("{key}:")))?;
    let (_, value) = line.split_once(':')?;
    value
        .trim_start_matches(' ')
        .split_whitespace()
        .next()
        .map(String::from)
}

fn local_time(fmt: &str) -> String {
    let t = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as libc::time_t);
    let fmt = std::ffi::CString::new(fmt).expect("format without NUL");
    let mut buf = [0u8; 128];
    // SAFETY: tm is plain data filled by localtime_r; strftime writes at most buf.len() bytes.
    unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&t, &mut tm);
        let n = libc::strftime(buf.as_mut_ptr().cast(), buf.len(), fmt.as_ptr(), &tm);
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }
}
