//! Machine-wide timed-run lock: checks hold it shared, timed grants exclusively.
//! The gate stops new checks while an exclusive grant waits; see `tools/timed-lock.pl`.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};
/// Set to [`TIMED_LOCK_HELD`] in the environment of `leoctl acquire`'s command.
pub const TIMED_LOCK_ENV: &str = "LEO_TIMED_LOCK";
pub const TIMED_LOCK_HELD: &str = "held";
/// The lock's file name in Leo's state dir; `tools/check.sh` names it too (a test keeps the two equal).
pub const TIMED_LOCK_FILE: &str = "timed.lock";

/// `timed.lock` in Leo's state dir (`leo_paths::timed_lock`). Panics when HOME is needed and not set.
pub fn timed_lock_path() -> PathBuf {
    leo_paths::timed_lock()
}

/// Maximum queue wait in seconds under a check's shared hold, for a GPU-only grant.
/// `leo-check gpu-group` uses this bound for each long-check chunk.
pub const CHECK_QUEUE_TIMEOUT: u64 = 60;

/// The routine check's one peer try requires the actual descriptions inherited from
/// check-lock.pl and timed-lock.pl. Match each file without following a final symlink.
/// On Darwin F_GETFL includes FHASLOCK after a successful flock on that description.
/// This rules out a fresh open beside somebody else's shared hold. The flag can outlast
/// LOCK_UN, so also verify the locks; Leo releases them only by last close. Never ask
/// for a different mode on an inherited description: that could convert its lock.
pub(crate) fn consume_check_try(timed: &Path, check_fd: i32, timed_fd: i32) -> io::Result<()> {
    use crate::authority::{fd_identity, holds_exclusive, holds_shared};
    use crate::gpu::try_flock_op;
    use crate::lease_fd::open_existing;

    const FHASLOCK: i32 = 0x4000;
    let check = timed.with_file_name("check.lock");
    for (fd, path) in [(check_fd, check.as_path()), (timed_fd, timed)] {
        // SAFETY: reads the status flags of the supplied descriptor number.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if fd < 3
            || flags < 0
            || flags & FHASLOCK == 0
            || fd_identity(fd) != Some(crate::Identity::at(path)?)
        {
            return Err(io::Error::other(format!(
                "no inherited lock on {}",
                path.display()
            )));
        }
    }
    if try_flock_op(&open_existing(&check)?, &check, libc::LOCK_SH)?
        || !holds_exclusive(check_fd, &check)?
    {
        return Err(io::Error::other("check.lock is not held exclusively"));
    }
    // Drop this probe before holds_shared: it must not count as the existing hold.
    let shared = try_flock_op(&open_existing(timed)?, timed, libc::LOCK_SH)?;
    if !shared || !holds_shared(timed_fd, timed)? {
        return Err(io::Error::other("timed.lock is not held shared"));
    }
    // check-lock.pl left the open description's offset at its final newline.
    // A single read advances it to EOF for every copy, even on a refused try.
    let mut buf = [0u8; 2];
    // SAFETY: the read can write at most buf.len() initialized bytes.
    if unsafe { libc::read(check_fd, buf.as_mut_ptr().cast(), buf.len()) } != 1 || buf[0] != b'\n' {
        return Err(io::Error::other(
            "check-share try unavailable or already used",
        ));
    }
    Ok(())
}

/// Before an unleased command queues, look for an inherited timed descriptor (even
/// without the marker), or a parent that kept it but passed on only the marker.
/// Never flock an inherited descriptor: it might hold the lock exclusively.
pub fn under_timed_lock(path: &Path) -> io::Result<bool> {
    let id = match std::fs::metadata(path) {
        Ok(m) => crate::Identity::from_metadata(&m),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    for entry in std::fs::read_dir("/dev/fd")? {
        if let Ok(fd) = entry?.file_name().to_string_lossy().parse()
            && crate::authority::fd_identity(fd) == Some(id)
        {
            return Ok(true);
        }
    }
    if !std::env::var(TIMED_LOCK_ENV).is_ok_and(|v| v == TIMED_LOCK_HELD) {
        return Ok(false);
    }
    let probe = crate::lease_fd::open_lock_file(path, false)?;
    Ok(!crate::gpu::try_flock_op(&probe, path, libc::LOCK_EX)?
        && crate::gpu::try_flock_op(&probe, path, libc::LOCK_SH)?)
}

/// A possible holder tree, not proof of ownership. See `tools/timed-holders.pl`.
#[derive(serde::Serialize)]
pub struct TimedHolder {
    pub pid: u32,
    pub what: String,
}

/// `any` is for status only: waiters must not run lsof beside a timed run.
pub fn timed_holders(path: &Path, any: bool) -> Result<Vec<TimedHolder>, String> {
    let mut cmd = std::process::Command::new("/usr/bin/perl");
    cmd.args(["-e", include_str!("../../../tools/timed-holders.pl"), "--"])
        .arg(path);
    if any {
        cmd.arg("--any");
    }
    let out = cmd.output().map_err(|e| format!("timed-holders: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|line| {
            let (pid, what) = line.split_once('\t').ok_or("invalid timed holder")?;
            Ok(TimedHolder {
                pid: pid.parse().map_err(|_| "invalid timed holder pid")?,
                what: what.to_owned(),
            })
        })
        .collect()
}

/// One timed-lock wait. Look up holders off the polling thread; a grant, signal
/// or change of blocker drops the receiver without waiting for the answer.
#[derive(Default)]
pub struct TimedWaitNote {
    next: Option<Instant>,
    pending: Option<mpsc::Receiver<Result<Vec<TimedHolder>, String>>>,
}

impl TimedWaitNote {
    /// Call after a failed try, only while still waiting for the timed lock.
    pub fn poll(&mut self, path: &Path, mut say: impl FnMut(&str)) {
        if let Some(rx) = &self.pending
            && let Ok(result) = rx.try_recv()
        {
            self.pending = None;
            match result {
                Ok(rows) => {
                    for row in rows {
                        say(&format!("the timed lock may be held by {}", row.what));
                    }
                }
                Err(e) => say(&format!("timed lock holders unknown: {e}")),
            }
        }
        let now = Instant::now();
        if now < *self.next.get_or_insert(now + Duration::from_secs(1)) {
            return;
        }
        self.next = Some(now + Duration::from_secs(60));
        let path = path.to_owned();
        let (tx, rx) = mpsc::channel();
        if std::thread::Builder::new()
            .spawn(move || {
                let _ = tx.send(timed_holders(&path, false));
            })
            .is_ok()
        {
            self.pending = Some(rx);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{open, try_flock_op};
    use std::fs::File;
    use std::io;
    use std::path::Path;
    use std::thread::sleep;
    use std::time::{Duration, Instant};

    #[test]
    fn check_share_inherits_one_try_from_the_real_wrappers() {
        const CHILD: &str = "LEO_TEST_CHECK_TRY";
        if let Some(timed) = std::env::var_os(CHILD) {
            let fd = |name| std::env::var(name).unwrap().parse().unwrap();
            let check_fd = fd("LEO_CHECK_LOCK_FD");
            let timed_fd = fd("LEO_TIMED_LOCK_FD");
            let attempt = || consume_check_try(Path::new(&timed), check_fd, timed_fd);
            attempt().unwrap();
            assert!(attempt().is_err());
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let timed = dir.path().join("timed.lock");
        let child = Command::new("perl")
            .arg(repo_file("tools/check-lock.pl"))
            .arg(dir.path().join("check.lock"))
            .arg("perl")
            .arg(repo_file("tools/timed-lock.pl"))
            .arg(&timed)
            .arg(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "timed::tests::check_share_inherits_one_try_from_the_real_wrappers",
            ])
            .env_remove("LEO_CHECK_LOCK")
            .env_remove(TIMED_LOCK_ENV)
            .env_remove("LEO_LEASE")
            .env(CHILD, &timed)
            .output()
            .unwrap();
        assert!(
            child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
            "{child:?}"
        );
    }

    #[test]
    fn check_share_needs_the_right_descriptions_and_modes_without_converting() {
        use std::os::fd::AsRawFd;
        let dir = tempfile::tempdir().unwrap();
        let timed = dir.path().join("timed.lock");
        let check = dir.path().join("check.lock");
        std::fs::write(&check, "\n").unwrap();
        let c = File::open(&check).unwrap();
        let t = open(&timed).unwrap();
        let (a, b) = (c.as_raw_fd(), t.as_raw_fd());
        let attempt = |a, b| consume_check_try(&timed, a, b);
        assert!(try_flock_op(&c, &check, libc::LOCK_SH).unwrap());
        assert!(try_flock_op(&t, &timed, libc::LOCK_SH).unwrap());
        assert!(attempt(a, b).is_err());
        assert!(try_flock_op(&File::open(&check).unwrap(), &check, libc::LOCK_SH).unwrap());
        assert!(try_flock_op(&c, &check, libc::LOCK_EX).unwrap());
        assert!(try_flock_op(&t, &timed, libc::LOCK_EX).unwrap());
        assert!(attempt(a, b).is_err());
        assert!(!try_flock_op(&open(&timed).unwrap(), &timed, libc::LOCK_SH).unwrap());
        assert!(try_flock_op(&t, &timed, libc::LOCK_SH).unwrap());
        for (x, y) in [(-1, b), (a, -1), (b, a), (a, a)] {
            assert!(attempt(x, y).is_err());
        }
        assert!(attempt(File::open(&check).unwrap().as_raw_fd(), b).is_err());
        assert!(attempt(a, open(&timed).unwrap().as_raw_fd()).is_err());
        std::fs::write(&check, "").unwrap();
        assert!(attempt(a, b).is_err());
        std::fs::write(&check, "x").unwrap();
        assert!(attempt(a, b).is_err());
    }

    /// The poll interval of [`timed_exclusive_until`].
    const POLL: Duration = Duration::from_millis(50);

    /// The held timed-run lock; dropping it releases the lock, then the gate.
    #[derive(Debug)]
    pub struct TimedGuard {
        _main: File,
        _gate: File,
    }

    /// What [`timed_exclusive_until`] got.
    #[derive(Debug)]
    pub enum TimedWait {
        Held(TimedGuard),
        /// The deadline passed first.
        Timeout,
        /// `stop` said to give up.
        Stopped,
    }

    fn gate_path(path: &Path) -> PathBuf {
        let mut s = path.as_os_str().to_owned();
        s.push(".gate");
        PathBuf::from(s)
    }

    /// Takes the lock at `path` exclusively (`leoctl acquire`) without waiting past `deadline`, polling every 50 ms:
    /// first the gate (new checks wait from now on), then the lock (the running checks end). Logs (`tracing`, info)
    /// `waiting for running checks (<path>)` once when it has to wait. `stop` is asked before
    /// each poll: true gives up (`Stopped`). On `Timeout` and `Stopped` nothing stays held.
    pub fn timed_exclusive_until(
        path: &Path,
        deadline: Instant,
        mut stop: impl FnMut() -> bool,
    ) -> io::Result<TimedWait> {
        let gate_path = gate_path(path);
        let gate = open(&gate_path)?;
        let main = open(path)?;
        let mut gated = false;
        let mut said = false;
        loop {
            if !gated {
                gated = try_flock_op(&gate, &gate_path, libc::LOCK_EX)?;
            }
            if gated && try_flock_op(&main, path, libc::LOCK_EX)? {
                return Ok(TimedWait::Held(TimedGuard {
                    _main: main,
                    _gate: gate,
                }));
            }
            if !said {
                tracing::info!("waiting for running checks ({})", path.display());
                said = true;
            }
            if stop() {
                return Ok(TimedWait::Stopped);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(TimedWait::Timeout);
            }
            sleep(POLL.min(left));
        }
    }
    use std::process::{Child, Command, Stdio};

    fn repo_file(rel: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel)
    }

    /// The real check-side wrapper on `path`, running `sh -c script` (stderr piped).
    fn check(path: &Path, env: Option<&str>, script: &str) -> Child {
        let mut c = Command::new("perl");
        c.arg(repo_file("tools/timed-lock.pl"))
            .arg(path)
            .args(["sh", "-c", script])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        match env {
            Some(v) => c.env(TIMED_LOCK_ENV, v),
            None => c.env_remove(TIMED_LOCK_ENV),
        };
        c.spawn().unwrap()
    }

    /// A check that touches `started`, says what `LEO_TIMED_LOCK` it sees, and runs until `go` exists (at most
    /// about 30 s).
    fn gated_check(d: &Path, name: &str, env: Option<&str>) -> Child {
        let script = format!(
            "printf %s \"$LEO_TIMED_LOCK\"; touch {0}/{name}.started; i=0; \
             while [ ! -e {0}/{name}.go ] && [ $i -lt 1500 ]; do sleep 0.02; i=$((i+1)); done",
            d.display()
        );
        check(&d.join(TIMED_LOCK_FILE), env, &script)
    }

    fn wait_for(p: &Path) {
        let t = Instant::now();
        while !p.exists() {
            assert!(t.elapsed() < Duration::from_secs(10), "{}", p.display());
            sleep(Duration::from_millis(10));
        }
    }

    fn finish(c: Child) -> (String, String) {
        let o = c.wait_with_output().unwrap();
        let (out, err) = (
            String::from_utf8_lossy(&o.stdout).into_owned(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        );
        assert!(o.status.success(), "{out}{err}");
        (out, err)
    }

    fn exclusive(p: &Path, within: Duration) -> TimedWait {
        timed_exclusive_until(p, Instant::now() + within, || false).unwrap()
    }

    fn is_free(p: &Path) -> bool {
        match exclusive(p, Duration::ZERO) {
            TimedWait::Held(guard) => {
                drop(guard);
                true
            }
            _ => false,
        }
    }

    /// Whether the gate is held (in any mode).
    fn gate_held(p: &Path) -> bool {
        let g = gate_path(p);
        !try_flock_op(&open(&g).unwrap(), &g, libc::LOCK_EX).unwrap()
    }

    /// What `tools/timed-lock.pl` prints when it waits for the lock at `p`.
    fn check_wait_line(p: &Path) -> String {
        format!("waiting for a timed run ({})\n", p.display())
    }

    #[test]
    fn the_check_scripts_name_the_same_lock() {
        assert_eq!(
            timed_lock_path().file_name().unwrap().to_str(),
            Some(TIMED_LOCK_FILE)
        );
        let want = format!(
            "lock={}",
            leo_paths::sh::join(leo_paths::sh::STATE_DIR, TIMED_LOCK_FILE)
        );
        // check.sh takes its single-flight lock (tools/check-lock.pl, check.lock in the same dir) first
        for (script, exec) in [
            (
                "tools/check.sh",
                "exec perl tools/check-lock.pl \"${lock%/*}/check.lock\" perl tools/timed-lock.pl \"$lock\" ",
            ),
            (
                "tools/check-long.sh",
                "exec perl tools/timed-lock.pl \"$lock\" ",
            ),
        ] {
            let sh = std::fs::read_to_string(repo_file(script)).unwrap();
            assert_eq!(
                sh.lines()
                    .filter(|l| l.starts_with("lock="))
                    .collect::<Vec<_>>(),
                [want.as_str()],
                "{script}"
            );
            assert!(
                sh.contains(&format!("\nmkdir -p \"${{lock%/*}}\"\n{exec}")),
                "{script}"
            );
        }
        let pl = std::fs::read_to_string(repo_file("tools/timed-lock.pl")).unwrap();
        let marker = format!("$ENV{{{TIMED_LOCK_ENV}}}");
        assert_eq!(pl.matches(&marker).count(), 3, "{pl}");
        assert_eq!(
            pl.matches(&format!("'{TIMED_LOCK_HELD}'")).count(),
            3,
            "{pl}"
        );
    }
    #[test]
    fn the_gpu_group_uses_a_private_copy_before_cargo_can_replace_it() {
        let sh = std::fs::read_to_string(repo_file("tools/check-long.sh")).unwrap();
        let build = sh
            .find("cargo build --locked -p leo --bin leo-check")
            .unwrap();
        let copy = sh
            .find(r#"cp -p "${CARGO_TARGET_DIR:-target}/debug/leo-check" "$work/leo-check""#)
            .unwrap();
        let list = sh.find("cargo nextest list ").unwrap();
        let cpu_launch = sh.find("cargo nextest run ").unwrap();
        let background = sh.find("cpu_pid=$!").unwrap();
        let gpu_launch = sh.find(r#""$work/leo-check" gpu-group "#).unwrap();
        assert!(
            build < copy
                && copy < list
                && list < cpu_launch
                && cpu_launch < background
                && background < gpu_launch,
            "copy leo-check before nextest can rebuild it, then run both groups"
        );
        assert_eq!(sh.matches(" gpu-group ").count(), 1);
    }

    #[test]
    fn two_checks_coexist_and_the_command_sees_the_marker() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join(TIMED_LOCK_FILE);
        let a = gated_check(d.path(), "a", None);
        let b = gated_check(d.path(), "b", None);
        wait_for(&d.path().join("a.started"));
        wait_for(&d.path().join("b.started"));
        assert!(!is_free(&p));
        std::fs::write(d.path().join("a.go"), "").unwrap();
        std::fs::write(d.path().join("b.go"), "").unwrap();
        for c in [a, b] {
            let (out, err) = finish(c);
            assert_eq!(out, TIMED_LOCK_HELD);
            assert!(err.is_empty(), "{err}");
        }
        assert!(is_free(&p));
    }

    #[test]
    fn a_check_delays_an_exclusive_take_until_all_its_processes_end() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join(TIMED_LOCK_FILE);
        // the check leaves a background child that outlives its shell by 0.5 s
        let script = format!(
            "(sleep 0.5; touch {0}/child.done) & touch {0}/started",
            d.path().display()
        );
        let c = check(&p, None, &script);
        wait_for(&d.path().join("started"));
        let t = Instant::now();
        let w = exclusive(&p, Duration::from_secs(20));
        assert!(matches!(w, TimedWait::Held(_)), "{w:?}");
        assert!(
            d.path().join("child.done").exists(),
            "taken before the check's child ended"
        );
        assert!(
            t.elapsed() >= Duration::from_millis(200),
            "{:?}",
            t.elapsed()
        );
        finish(c);
    }

    #[test]
    fn an_exclusive_holder_delays_a_new_check() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join(TIMED_LOCK_FILE);
        let x = exclusive(&p, Duration::from_secs(1));
        assert!(matches!(x, TimedWait::Held(_)), "{x:?}");
        let c = gated_check(d.path(), "c", None);
        sleep(Duration::from_millis(500));
        assert!(
            !d.path().join("c.started").exists(),
            "a check ran beside a run"
        );
        drop(x);
        wait_for(&d.path().join("c.started"));
        std::fs::write(d.path().join("c.go"), "").unwrap();
        let (_, err) = finish(c);
        assert_eq!(err, check_wait_line(&p));
    }

    #[test]
    fn a_waiting_exclusive_take_goes_before_new_checks() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join(TIMED_LOCK_FILE);
        let a = gated_check(d.path(), "a", None);
        wait_for(&d.path().join("a.started"));
        let p2 = p.clone();
        let w = std::thread::spawn(move || exclusive(&p2, Duration::from_secs(20)));
        let t = Instant::now();
        while !gate_held(&p) {
            assert!(t.elapsed() < Duration::from_secs(10));
            sleep(Duration::from_millis(10));
        }
        // a new check waits behind the waiting run, not only behind a running one
        let b = gated_check(d.path(), "b", None);
        sleep(Duration::from_millis(500));
        assert!(
            !d.path().join("b.started").exists(),
            "a new check overtook a waiting run"
        );
        std::fs::write(d.path().join("a.go"), "").unwrap();
        let x = w.join().unwrap();
        assert!(matches!(x, TimedWait::Held(_)), "{x:?}");
        sleep(Duration::from_millis(300));
        assert!(
            !d.path().join("b.started").exists(),
            "a check ran beside a run"
        );
        drop(x);
        std::fs::write(d.path().join("b.go"), "").unwrap();
        finish(a);
        finish(b);
    }

    #[test]
    fn the_timeout_applies_while_waiting_and_frees_the_gate() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join(TIMED_LOCK_FILE);
        let a = gated_check(d.path(), "a", None);
        wait_for(&d.path().join("a.started"));
        let t = Instant::now();
        let w = exclusive(&p, Duration::from_millis(300));
        assert!(matches!(w, TimedWait::Timeout), "{w:?}");
        assert!(t.elapsed() >= Duration::from_millis(300));
        assert!(!gate_held(&p));
        let w =
            timed_exclusive_until(&p, Instant::now() + Duration::from_secs(20), || true).unwrap();
        assert!(matches!(w, TimedWait::Stopped), "{w:?}");
        assert!(!gate_held(&p));
        // a new check does not wait
        let b = gated_check(d.path(), "b", None);
        wait_for(&d.path().join("b.started"));
        for n in ["a", "b"] {
            std::fs::write(d.path().join(format!("{n}.go")), "").unwrap();
        }
        assert_eq!(finish(b).1, "");
        finish(a);
        assert!(is_free(&p));
    }

    /// Under a lease (`LEO_LEASE` set) a check needs the lease's timed lock: without the marker it is refused before
    /// anything is taken. The marker alone proves nothing: the wrapper asks `leoctl lease verify --check` (the tree
    /// that granted the lease) and refuses when it does not verify or there is no leoctl, as here: a forged lease.
    #[test]
    fn a_check_under_a_lease_needs_the_leases_timed_lock() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join(TIMED_LOCK_FILE);
        let run = |marker: Option<&str>| {
            let mut c = Command::new("perl");
            c.arg(repo_file("tools/timed-lock.pl"))
                .arg(&p)
                .args(["sh", "-c", "printf ran"])
                .env("PATH", "/usr/bin:/bin")
                .env("LEO_LEASE", "0123456789abcdef0123456789abcdef");
            match marker {
                Some(v) => c.env(TIMED_LOCK_ENV, v),
                None => c.env_remove(TIMED_LOCK_ENV),
            };
            c.output().unwrap()
        };
        for marker in [None, Some("other")] {
            let o = run(marker);
            assert_eq!(o.status.code(), Some(1), "{marker:?}");
            assert!(o.stdout.is_empty());
            assert_eq!(
                String::from_utf8_lossy(&o.stderr),
                "timed-lock: a check under a lease needs the lease's timed lock\n"
            );
        }
        // refused before anything was taken or even created
        assert!(!p.exists());
        assert!(!gate_path(&p).exists());
        // with the marker (the timed lock held, here by this test) the lease must still verify: a forged one with no
        // leoctl to verify it is refused, and the command never runs
        let x = exclusive(&p, Duration::from_secs(1));
        assert!(matches!(x, TimedWait::Held(_)), "{x:?}");
        let o = run(Some(TIMED_LOCK_HELD));
        assert_eq!(o.status.code(), Some(1));
        assert!(o.stdout.is_empty());
        assert!(
            String::from_utf8_lossy(&o.stderr).ends_with(
                "timed-lock: the lease does not verify for a check (leoctl lease verify --check)\n"
            ),
            "{}",
            String::from_utf8_lossy(&o.stderr)
        );
    }

    #[test]
    fn nesting() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join(TIMED_LOCK_FILE);
        let run = |env| {
            let c = check(&p, env, "printf %s \"$LEO_TIMED_LOCK\"");
            finish(c)
        };
        // under acquire (held exclusively, the marker set): no wait
        let x = exclusive(&p, Duration::from_secs(1));
        assert!(matches!(x, TimedWait::Held(_)), "{x:?}");
        assert_eq!(
            run(Some(TIMED_LOCK_HELD)),
            (TIMED_LOCK_HELD.into(), String::new())
        );
        drop(x);
        // inside a check (held shared, the marker set), even behind a waiting run: no wait
        let a = gated_check(d.path(), "a", None);
        wait_for(&d.path().join("a.started"));
        let p2 = p.clone();
        let w = std::thread::spawn(move || exclusive(&p2, Duration::from_secs(20)));
        while !gate_held(&p) {
            sleep(Duration::from_millis(10));
        }
        assert_eq!(
            run(Some(TIMED_LOCK_HELD)),
            (TIMED_LOCK_HELD.into(), String::new())
        );
        std::fs::write(d.path().join("a.go"), "").unwrap();
        finish(a);
        drop(w.join().unwrap());
        // a stale marker with the lock free takes the lock
        let c = gated_check(d.path(), "s", Some(TIMED_LOCK_HELD));
        wait_for(&d.path().join("s.started"));
        assert!(!is_free(&p), "a stale marker skipped the lock");
        std::fs::write(d.path().join("s.go"), "").unwrap();
        finish(c);
    }

    #[test]
    fn abnormal_ends_release_the_lock() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join(TIMED_LOCK_FILE);
        // the command is SIGKILLed
        let mut c = gated_check(d.path(), "k", None);
        wait_for(&d.path().join("k.started"));
        assert!(!is_free(&p));
        c.kill().unwrap();
        c.wait().unwrap();
        // (its last `sleep 0.02` child may hold the fd a moment longer)
        let t = Instant::now();
        while !is_free(&p) {
            assert!(
                t.elapsed() < Duration::from_secs(2),
                "still held after SIGKILL"
            );
            sleep(Duration::from_millis(10));
        }
        // the command fails, or cannot run
        let o = check(&p, None, "exit 7").wait_with_output().unwrap();
        assert_eq!(o.status.code(), Some(7));
        let o = Command::new("perl")
            .arg(repo_file("tools/timed-lock.pl"))
            .args([p.as_os_str(), "/nonexistent/cmd".as_ref()])
            .output()
            .unwrap();
        assert!(!o.status.success());
        assert!(String::from_utf8_lossy(&o.stderr).contains("cannot run"));
        // A `fork` in another test of this process can hold a copy of a probe's descriptor until its `exec`: wait
        // for that copy to go, bounded.
        let t = Instant::now();
        while !(is_free(&p) && !gate_held(&p)) {
            assert!(t.elapsed() < Duration::from_secs(10), "still held");
            sleep(Duration::from_millis(10));
        }
    }
}
