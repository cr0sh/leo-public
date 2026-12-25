//! The cooperative supervisor starts a detached weight hold. A new session, default signal dispositions and no
//! inherited descriptors let the hold outlive the supervisor without keeping its front or locks open.

use leo_lock::{GPU_LOCK_ENV, TIMED_LOCK_ENV};
use std::fs::{self, File};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};

/// The last lines of the hold's stderr.
fn tail(p: &Path) -> String {
    let t = fs::read_to_string(p).unwrap_or_default();
    let lines: Vec<&str> = t.lines().filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(4)..].join(" | ")
}

/// Start `leoctl --json hold --ttl <ttl> --timeout <timeout>` with its output in `<dir>/hold.{out,err}`.
pub(crate) fn spawn(leoctl: &Path, dir: &Path, ttl: u64, timeout: u64) -> std::io::Result<Child> {
    fs::create_dir_all(dir)?;
    let args = [
        "--json",
        "hold",
        "--ttl",
        &ttl.to_string(),
        "--timeout",
        &timeout.to_string(),
    ]
    .map(String::from);
    spawn_args(leoctl, dir, &args)
}

/// The last lines of a hold's stderr in `dir`, for a failure message.
pub(crate) fn hold_tail(dir: &Path) -> String {
    tail(&dir.join("hold.err"))
}

/// `leoctl <args>` detached (module doc), its output in `<dir>/hold.{out,err}`.
fn spawn_args(leoctl: &Path, dir: &Path, args: &[String]) -> std::io::Result<Child> {
    let out = File::create(dir.join("hold.out"))?;
    let err = File::create(dir.join("hold.err"))?;
    let mut c = Command::new(leoctl);
    c.args(args);
    c.env_remove(TIMED_LOCK_ENV)
        .env_remove(GPU_LOCK_ENV)
        .stdin(Stdio::null())
        .stdout(out)
        .stderr(err);
    // SAFETY: getdtablesize only reads the limit (before the fork).
    let max_fd = unsafe { libc::getdtablesize() };
    // SAFETY: only async-signal-safe calls (setsid, signal, sigprocmask, fcntl) between fork and exec.
    unsafe {
        c.pre_exec(move || {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
                libc::signal(sig, libc::SIG_DFL);
            }
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            libc::sigprocmask(libc::SIG_SETMASK, &set, std::ptr::null_mut());
            // close-on-exec, not close: std's exec-error pipe is among them
            for fd in 3..max_fd {
                let fl = libc::fcntl(fd, libc::F_GETFD);
                if fl >= 0 && fl & libc::FD_CLOEXEC == 0 {
                    libc::fcntl(fd, libc::F_SETFD, fl | libc::FD_CLOEXEC);
                }
            }
            Ok(())
        });
    }
    c.spawn()
}
