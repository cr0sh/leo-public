//! What Leo's tools need of a host: signals, ssh command lines, atomic writes, process and host facts, UTC dates.

use std::ffi::CStr;
use std::io::{self, Write};
use std::net::Ipv4Addr;
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::ExitStatus;
use std::sync::atomic::{AtomicI32, Ordering};

// ---------------------------------------------------------------- signals

/// The last signal [`record_signal`] got (0: none).
static SIGNAL: AtomicI32 = AtomicI32::new(0);
/// The write end of [`signals_to_thread`]'s pipe (-1: none).
static SIGNAL_PIPE: AtomicI32 = AtomicI32::new(-1);

extern "C" fn record_signal(sig: libc::c_int) {
    SIGNAL.store(sig, Ordering::SeqCst);
}

extern "C" fn pipe_signal(sig: libc::c_int) {
    let fd = SIGNAL_PIPE.load(Ordering::SeqCst);
    if fd >= 0 {
        let b = sig as u8;
        // SAFETY: write(2) is async-signal-safe; one byte from a local.
        unsafe { libc::write(fd, (&b as *const u8).cast(), 1) };
    }
}

fn set_handler(signals: &[libc::c_int], handler: extern "C" fn(libc::c_int), flags: libc::c_int) {
    for &sig in signals {
        // SAFETY: both handlers are async-signal-safe (an atomic store, a write(2)).
        unsafe {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = handler as usize;
            sa.sa_flags = flags;
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigaction(sig, &sa, std::ptr::null_mut());
        }
    }
}

/// Records SIGINT, SIGTERM and SIGHUP for [`signal_pending`] instead of ending the process. Blocked calls are not
/// restarted, so waits wake up; the signal mask stays untouched and children get the default again at exec.
pub fn install_signals() {
    set_handler(
        &[libc::SIGINT, libc::SIGTERM, libc::SIGHUP],
        record_signal,
        0,
    );
}

/// The last signal received since [`install_signals`], 0 if none. Never reset.
pub fn signal_pending() -> i32 {
    SIGNAL.load(Ordering::SeqCst)
}

/// From now on runs `on(signal)` on a new thread named `name` for each of `signals`, through a pipe that no child
/// inherits. Blocked calls are restarted (SA_RESTART) and the signal mask stays untouched (children would inherit a
/// blocked one). The thread ends when `on` returns false. Once per process.
pub fn signals_to_thread(
    name: &str,
    signals: &[libc::c_int],
    mut on: impl FnMut(i32) -> bool + Send + 'static,
) -> io::Result<()> {
    let mut fds = [0; 2];
    // SAFETY: pipe fills two fds; FD_CLOEXEC keeps them out of any child.
    unsafe {
        if libc::pipe(fds.as_mut_ptr()) != 0 {
            return Err(io::Error::last_os_error());
        }
        for fd in fds {
            libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
        }
    }
    let [rd, wr] = fds;
    SIGNAL_PIPE.store(wr, Ordering::SeqCst);
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            loop {
                let mut b = 0u8;
                // SAFETY: reads one byte into a local.
                let n = unsafe { libc::read(rd, (&mut b as *mut u8).cast(), 1) };
                if n == 1 {
                    if !on(i32::from(b)) {
                        return;
                    }
                } else if !(n < 0
                    && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted)
                {
                    return;
                }
            }
        })?;
    set_handler(signals, pipe_signal, libc::SA_RESTART);
    Ok(())
}

/// An exit status as a shell reports it: the code, or 128 + the signal.
pub fn status_code(s: ExitStatus) -> i32 {
    s.code().unwrap_or_else(|| 128 + s.signal().unwrap_or(0))
}

// ---------------------------------------------------------------- shell, ssh

/// `s` as one single-quoted shell word.
pub fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', r"'\''"))
}

/// What differs between Leo's ssh calls. Every one runs in batch mode with the host key checked (an unknown or
/// changed key is refused, whatever the user's ssh config says) and a bounded connect.
#[derive(Clone, Copy, Debug)]
pub struct Ssh {
    /// `Some(false)`: never a terminal (`-T`); `Some(true)`: always one (`-tt`); `None`: ssh's default.
    pub tty: Option<bool>,
    /// Seconds to connect.
    pub connect_s: u32,
    /// Without ssh's own messages (`LogLevel=QUIET`).
    pub quiet: bool,
    /// Ends the session when the other host stops answering (after 45 s).
    pub keep_alive: bool,
}

impl Ssh {
    /// One remote command.
    pub const COMMAND: Ssh = Ssh {
        tty: None,
        connect_s: 10,
        quiet: false,
        keep_alive: false,
    };
    /// A session that lives as long as what it started.
    pub const SESSION: Ssh = Ssh {
        keep_alive: true,
        ..Ssh::COMMAND
    };

    fn options(&self) -> Vec<String> {
        let mut v = vec!["ssh".to_string()];
        if let Some(tty) = self.tty {
            v.push(if tty { "-tt" } else { "-T" }.into());
        }
        let mut o = |s: &str| v.extend(["-o".to_string(), s.to_string()]);
        o("BatchMode=yes");
        o("StrictHostKeyChecking=yes");
        o(&format!("ConnectTimeout={}", self.connect_s));
        if self.quiet {
            o("LogLevel=QUIET");
        }
        if self.keep_alive {
            o("ServerAliveInterval=15");
            o("ServerAliveCountMax=3");
        }
        v
    }

    /// `ssh <options> <extra...> -- <alias> [<remote>]`; `ssh` is taken from PATH. After `--` an alias that begins
    /// with `-` is not an option.
    pub fn argv(&self, extra: &[String], alias: &str, remote: Option<&str>) -> Vec<String> {
        let mut v = self.options();
        v.extend_from_slice(extra);
        v.extend(["--".to_string(), alias.to_string()]);
        v.extend(remote.map(String::from));
        v
    }

    /// The same options as rsync's `-e` value (rsync adds the host and the command).
    pub fn rsh(&self) -> String {
        self.options().join(" ")
    }
}

// ---------------------------------------------------------------- files, processes, this host

/// Writes `bytes` to `path` through a temporary file beside it and a rename, so readers never see a partial file.
/// Creates missing parents. Not synced: a power loss can lose the write.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_renamed(path, bytes, false)
}

/// [`write_atomic`] with the file synced before the rename.
pub fn write_atomic_synced(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_renamed(path, bytes, true)
}

fn write_renamed(path: &Path, bytes: &[u8], sync: bool) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let tmp = path.with_file_name(format!(".{name}.tmp.{}", std::process::id()));
    let write = || {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        if sync {
            f.sync_all()?;
        }
        std::fs::rename(&tmp, path)
    };
    write().inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// Whether process `pid` exists, whoever owns it (false for `pid <= 0`).
pub fn pid_alive(pid: i32) -> bool {
    // SAFETY: signal 0 only checks that the process exists.
    pid > 0
        && unsafe {
            libc::kill(pid, 0) == 0
                || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
        }
}

/// `gethostname`, the same string as `hostname(1)`; "" on failure.
pub fn hostname() -> String {
    let mut buf = [0u8; 256];
    // SAFETY: buf is valid for buf.len() bytes.
    if unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) } != 0 {
        return String::new();
    }
    CStr::from_bytes_until_nul(&buf).map_or_else(
        |_| String::from_utf8_lossy(&buf).into_owned(),
        |s| s.to_string_lossy().into_owned(),
    )
}

/// Whether an interface of this Mac owns the IPv4 `addr`.
pub fn owns_addr(addr: &str) -> bool {
    let Ok(want) = addr.parse::<Ipv4Addr>() else {
        return false;
    };
    let want = u32::from_ne_bytes(want.octets());
    let mut list: *mut libc::ifaddrs = std::ptr::null_mut();
    // SAFETY: getifaddrs fills a list that freeifaddrs frees; entries are read while it lives.
    unsafe {
        if libc::getifaddrs(&mut list) != 0 {
            return false;
        }
        let mut found = false;
        let mut p = list;
        while !p.is_null() {
            let a = (*p).ifa_addr;
            if !a.is_null() && (*a).sa_family as i32 == libc::AF_INET {
                found |= (*a.cast::<libc::sockaddr_in>()).sin_addr.s_addr == want;
            }
            p = (*p).ifa_next;
        }
        libc::freeifaddrs(list);
        found
    }
}

// ---------------------------------------------------------------- UTC dates

/// (year, month, day) of days since 1970-01-01 (Howard Hinnant's civil_from_days).
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// Year, month, day, hour, minute and second of `secs` since the Unix epoch.
pub fn utc_fields(secs: i64) -> [i64; 6] {
    let (y, mo, d) = civil_from_days(secs.div_euclid(86_400));
    let s = secs.rem_euclid(86_400);
    [y, mo, d, s / 3600, s / 60 % 60, s % 60]
}

/// `YYYYmmddTHHMMSSZ`.
pub fn utc_stamp(secs: i64) -> String {
    let [y, mo, d, h, mi, s] = utc_fields(secs);
    format!("{y:04}{mo:02}{d:02}T{h:02}{mi:02}{s:02}Z")
}

/// `YYYY-mm-ddTHH:MM:SSZ`.
pub fn utc_iso(secs: i64) -> String {
    let [y, mo, d, h, mi, s] = utc_fields(secs);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    /// Names the child test to run; unset, the child tests do nothing.
    const CHILD: &str = "LEO_HOST_TEST_CHILD";

    /// The exit code of this binary's test `name` run as a child that gets `sig` once it printed `ready`.
    fn child_exit(name: &str, sig: libc::c_int) -> Option<i32> {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env(CHILD, name)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut out = BufReader::new(child.stdout.take().unwrap()).lines();
        assert!(out.any(|l| l.unwrap().contains("ready")), "no ready line");
        // SAFETY: kill(2) of our own child.
        unsafe { libc::kill(child.id() as i32, sig) };
        child.wait().unwrap().code()
    }

    /// Whether this process is the child running test `name`.
    fn is_child(name: &str) -> bool {
        std::env::var(CHILD).is_ok_and(|v| v == name)
    }

    const FLAG_CHILD: &str = "host::tests::flag_child";
    const THREAD_CHILD: &str = "host::tests::thread_child";

    #[test]
    fn flag_child() {
        if !is_child(FLAG_CHILD) {
            return;
        }
        install_signals();
        assert_eq!(signal_pending(), 0);
        println!("ready");
        let end = Instant::now() + Duration::from_secs(4);
        while signal_pending() == 0 && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(10));
        }
        std::process::exit(signal_pending());
    }

    #[test]
    fn recorded_signals_do_not_end_the_process() {
        for sig in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
            assert_eq!(child_exit(FLAG_CHILD, sig), Some(sig));
        }
    }

    #[test]
    fn thread_child() {
        if !is_child(THREAD_CHILD) {
            return;
        }
        signals_to_thread("signals", &[libc::SIGUSR1], |sig| {
            assert_eq!(std::thread::current().name(), Some("signals"));
            // SAFETY: ends the process at once.
            unsafe { libc::_exit(40 + sig) }
        })
        .unwrap();
        println!("ready");
        std::thread::sleep(Duration::from_secs(4));
    }

    #[test]
    fn signals_reach_the_thread() {
        assert_eq!(
            child_exit(THREAD_CHILD, libc::SIGUSR1),
            Some(40 + libc::SIGUSR1)
        );
    }

    #[test]
    fn exit_statuses_and_live_pids() {
        let sh = |script: &str| {
            let mut c = Command::new("/bin/sh")
                .args(["-c", script])
                .spawn()
                .unwrap();
            (c.id() as i32, status_code(c.wait().unwrap()))
        };
        assert_eq!(sh("exit 3").1, 3);
        let (reaped, code) = sh("kill -KILL $$");
        assert_eq!(code, 137);
        assert!(!pid_alive(reaped));
        assert!(pid_alive(std::process::id() as i32));
        assert!(pid_alive(1), "another user's process");
        assert!(!pid_alive(0));
        assert!(!pid_alive(-1));
    }

    #[test]
    fn sh_quote_round_trips() {
        assert_eq!(sh_quote("a'b c"), r"'a'\''b c'");
        for s in [
            "it's",
            "a b",
            "$HOME",
            "say \"hi\"",
            "two\nlines",
            "",
            "`x` \\ ;|&",
        ] {
            let o = Command::new("/bin/bash")
                .arg("-c")
                .arg(format!("printf %s {}", sh_quote(s)))
                .output()
                .unwrap();
            assert_eq!(String::from_utf8(o.stdout).unwrap(), s);
        }
    }

    #[test]
    fn ssh_command_lines_are_exact() {
        const BASE: &str = "-o BatchMode=yes -o StrictHostKeyChecking=yes";
        const ALIVE: &str = "-o ServerAliveInterval=15 -o ServerAliveCountMax=3";
        let extra = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let words = |s: String| s.split(' ').map(String::from).collect::<Vec<_>>();
        let quiet = Ssh {
            quiet: true,
            ..Ssh::SESSION
        };
        let tty = |t| Ssh {
            tty: Some(t),
            ..Ssh::SESSION
        };
        let probe = Ssh {
            connect_s: 2,
            ..Ssh::COMMAND
        };
        for (got, want) in [
            (
                Ssh::COMMAND.argv(&[], "host-a", Some("true")),
                format!("ssh {BASE} -o ConnectTimeout=10 -- host-a true"),
            ),
            (
                Ssh::SESSION.argv(&[], "-x", Some("true")),
                format!("ssh {BASE} -o ConnectTimeout=10 {ALIVE} -- -x true"),
            ),
            (
                quiet.argv(&extra(&["-R", "1:h:1", "-R", "2:h:2"]), "host-a", Some("x")),
                format!(
                    "ssh {BASE} -o ConnectTimeout=10 -o LogLevel=QUIET {ALIVE} -R 1:h:1 -R 2:h:2 -- host-a x"
                ),
            ),
            (
                tty(false).argv(&[], "host-a", Some("x")),
                format!("ssh -T {BASE} -o ConnectTimeout=10 {ALIVE} -- host-a x"),
            ),
            (
                tty(true).argv(&[], "host-a", Some("x")),
                format!("ssh -tt {BASE} -o ConnectTimeout=10 {ALIVE} -- host-a x"),
            ),
            (
                probe.argv(&[], "host-a", Some("x")),
                format!("ssh {BASE} -o ConnectTimeout=2 -- host-a x"),
            ),
            (
                Ssh::SESSION.argv(&extra(&["-N", "-L", "1:h:1"]), "host-a", None),
                format!("ssh {BASE} -o ConnectTimeout=10 {ALIVE} -N -L 1:h:1 -- host-a"),
            ),
        ] {
            assert_eq!(got, words(want));
        }
        // the remote command stays one word
        assert_eq!(
            Ssh::COMMAND
                .argv(&[], "host-a", Some("a b"))
                .last()
                .unwrap(),
            "a b"
        );
        assert_eq!(
            Ssh::COMMAND.rsh(),
            format!("ssh {BASE} -o ConnectTimeout=10")
        );
    }

    #[test]
    fn atomic_writes_replace_and_leave_nothing_behind() {
        let names = |d: &Path| -> Vec<String> {
            let mut v: Vec<_> = std::fs::read_dir(d)
                .unwrap()
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            v.sort();
            v
        };
        for write in [write_atomic, write_atomic_synced] {
            let d = tempfile::tempdir().unwrap();
            let dir = d.path().join("a/b");
            let p = dir.join("f.json");
            for text in ["one", "two"] {
                write(&p, text.as_bytes()).unwrap();
                assert_eq!(std::fs::read_to_string(&p).unwrap(), text);
            }
            assert_eq!(names(&dir), ["f.json"]);
            // a failed rename (onto a directory) removes the temporary file
            std::fs::create_dir_all(dir.join("taken/x")).unwrap();
            write(&dir.join("taken"), b"x").unwrap_err();
            assert_eq!(names(&dir), ["f.json", "taken"]);
        }
    }

    #[test]
    fn this_host() {
        assert!(!hostname().is_empty());
        assert!(owns_addr("127.0.0.1"));
        assert!(!owns_addr("192.0.2.77"));
        assert!(!owns_addr("not an address"));
    }

    #[test]
    fn dates() {
        assert_eq!(utc_stamp(1_796_040_000), "20261130T120000Z");
        assert_eq!(utc_iso(1_796_040_000), "2026-11-30T12:00:00Z");
        assert_eq!(utc_iso(951_868_799), "2000-02-29T23:59:59Z");
        assert_eq!(utc_iso(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc_fields(-1), [1969, 12, 31, 23, 59, 59]);
    }
}
