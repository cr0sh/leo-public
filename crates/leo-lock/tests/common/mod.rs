//! What the process test binaries share: taking turns, children that are this test binary again and talk over a
//! socket, bounded waits, lock probes and scratch cleanup. Each binary keeps its own scratch layout, roles and child
//! test, and uses a part of this module (hence `allow(dead_code)` where it is declared).

use std::ffi::CString;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::macos::fs::MetadataExt;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Mutex, MutexGuard, Once};
use std::time::{Duration, Instant};

use leo_lock::{Admission, BeginParams, LeaseFd, Mode, Roots, Timed};

pub const LIMIT: Duration = Duration::from_secs(10);
pub const BOOT: &str = "11111111-2222-3333-4444-555555555555";
/// The boot a reboot is simulated to: an `Epoch` of the same roots with another boot session.
pub const OTHER_BOOT: &str = "11111111-2222-3333-4444-666666666666";
/// Two segment keys.
pub const KEY: &str = "5e6d000000000000000000000000000000000000000000000000000000000001";
pub const KEY2: &str = "5e6d000000000000000000000000000000000000000000000000000000000002";

static SERIAL: Mutex<()> = Mutex::new(());

pub fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn id(n: u32) -> String {
    format!("{n:032x}")
}

pub fn params(n: u32) -> BeginParams {
    BeginParams {
        id: id(n),
        since: "2026-12-13T00:00:00Z".into(),
    }
}

pub fn timed_name(t: Timed) -> &'static str {
    match t {
        Timed::None => "none",
        Timed::Shared => "shared",
        Timed::Exclusive => "exclusive",
    }
}

pub fn parse_timed(s: &str) -> Timed {
    [Timed::None, Timed::Shared, Timed::Exclusive]
        .into_iter()
        .find(|t| timed_name(*t) == s)
        .unwrap()
}

/// The epoch's roots under `root`.
pub fn epoch_roots(root: &Path) -> Roots {
    Roots::new(
        &root.join("journal"),
        &root.join("private"),
        &root.join("state/lock"),
        &root.join("state/dfly2-lock"),
    )
    .unwrap()
}

pub fn live_tickets(adm: &Admission) -> usize {
    adm.queue_snapshot().unwrap().iter().filter(|e| e.2).count()
}

/// Clears `UF_IMMUTABLE` on everything under `path` (links not followed), recording what had it.
pub fn clear(path: &Path, found: &mut Vec<PathBuf>) -> io::Result<()> {
    let md = fs::symlink_metadata(path)?;
    if md.st_flags() & libc::UF_IMMUTABLE != 0 {
        found.push(path.to_owned());
        let how = if md.file_type().is_symlink() {
            libc::O_SYMLINK
        } else {
            libc::O_NOFOLLOW
        };
        let name = CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: name is NUL-terminated; the descriptor is checked and owned below.
        let fd = unsafe { libc::open(name.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC | how) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fd was just opened; File owns and closes it.
        let file = unsafe { fs::File::from_raw_fd(fd) };
        // SAFETY: file owns an open descriptor; only the user immutable bit is cleared.
        if unsafe { libc::fchflags(file.as_raw_fd(), md.st_flags() & !libc::UF_IMMUTABLE) } != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    if md.file_type().is_dir() {
        for e in fs::read_dir(path)? {
            clear(&e?.path(), found)?;
        }
    }
    Ok(())
}

pub struct ChildGuard(pub Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// A process killed on drop, for a descendant that is not our child.
pub struct KillPid(pub i32);
impl Drop for KillPid {
    fn drop(&mut self) {
        // SAFETY: a plain signal to a pid this test started.
        unsafe { libc::kill(self.0, libc::SIGKILL) };
    }
}

pub fn alive(pid: i32) -> bool {
    // SAFETY: signal 0 only checks that the process exists.
    unsafe { libc::kill(pid, 0) == 0 }
}

pub fn wait_status(child: &mut Child) -> ExitStatus {
    let deadline = Instant::now() + LIMIT;
    loop {
        if let Some(s) = child.try_wait().unwrap() {
            return s;
        }
        assert!(Instant::now() < deadline, "child did not exit");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Polls `condition` until it holds, at most `LIMIT`.
pub fn eventually(what: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + LIMIT;
    while !condition() {
        assert!(Instant::now() < deadline, "timed out: {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Whether the lock at `path` can be taken in `mode` now.
pub fn probe(path: &Path, mode: Mode) -> bool {
    LeaseFd::try_lock(path, mode).unwrap().is_some()
}

/// A lock that is free: a copy may linger for an instant in a process that is still exiting.
pub fn assert_free_soon(what: &str, path: &Path) {
    eventually(what, || probe(path, Mode::Exclusive));
}

/// The device and inode of the file at `p`.
pub fn ident(p: &Path) -> (u64, u64) {
    let md = fs::metadata(p).unwrap();
    (md.st_dev(), md.st_ino())
}

/// A child and the parent's end of its socket.
pub struct Proc {
    pub child: ChildGuard,
    pub sock: BufReader<UnixStream>,
    /// The step notes (`step:<name>`, only an anchor sends them) read so far.
    pub steps: Vec<String>,
}

impl Proc {
    /// The next line that is not a step note, within `LIMIT`.
    pub fn line(&mut self) -> String {
        loop {
            let mut line = String::new();
            let n = self
                .sock
                .read_line(&mut line)
                .unwrap_or_else(|e| panic!("reading the child: {e}"));
            assert!(n > 0, "the child's socket closed");
            let line = line.trim().to_owned();
            match line.strip_prefix("step:") {
                Some(s) => self.steps.push(s.to_owned()),
                None => return line,
            }
        }
    }

    pub fn send(&mut self, text: &str) {
        say(self.sock.get_ref(), text);
    }

    /// Reads lines until every one of `want` came (in any order); returns every line read.
    pub fn until(&mut self, want: &[&str]) -> Vec<String> {
        let mut got = Vec::new();
        while !want.iter().all(|w| got.iter().any(|g: &String| g == w)) {
            got.push(self.line());
        }
        got
    }

    /// Whether the child has said nothing since the last line read.
    pub fn quiet(&mut self) -> bool {
        if !self.sock.buffer().is_empty() {
            return false;
        }
        self.sock.get_ref().set_nonblocking(true).unwrap();
        let r = self.sock.fill_buf().map(|b| b.is_empty());
        self.sock.get_ref().set_nonblocking(false).unwrap();
        matches!(r, Err(ref e) if e.kind() == io::ErrorKind::WouldBlock)
    }

    /// Kills the child (SIGKILL, by its own pid) and reaps it.
    pub fn kill(mut self) {
        self.child.0.kill().unwrap();
        let st = self.child.0.wait().unwrap();
        assert_eq!(st.signal(), Some(libc::SIGKILL));
    }

    pub fn exits_ok(&mut self) {
        let st = wait_status(&mut self.child.0);
        assert!(st.success(), "{st:?}");
    }
}

/// Keeps the descriptors this test process inherited (the locks of the check that runs it: check.lock, timed.lock)
/// out of its children: they are the run's, not a grant's, and a child's descriptor list must hold only the grant's.
/// The process keeps them, so the locks stay held. Once per process.
pub fn keep_inherited_descriptors_from_children() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        for fd in 3..=1024 {
            // SAFETY: fcntl on a number is harmless; only a descriptor that is open gets the flag, and its
            // owner (the process that started this one) is not affected.
            unsafe {
                let flags = libc::fcntl(fd, libc::F_GETFD);
                if flags >= 0 {
                    libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
                }
            }
        }
    });
}

/// A child sees nothing of the parent's environment but `PATH`; its home, state and temporary dirs are `root`.
pub fn child_env(c: &mut Command, root: &Path) {
    c.env_clear();
    if let Some(path) = std::env::var_os("PATH") {
        c.env("PATH", path);
    }
    for name in [
        "HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "TMPDIR",
    ] {
        c.env(name, root);
    }
}

/// How a test binary runs itself again as a child: its child test (which does nothing in a normal run), and the
/// variables that give that test its role and scratch root.
pub struct ChildTest {
    /// The exact name of the child test.
    pub name: &'static str,
    pub role: &'static str,
    pub root: &'static str,
}

impl ChildTest {
    /// This binary running only the child test, as `role` on `root`, with the variables `extra`.
    pub fn command(&self, root: &Path, role: &str, extra: &[(&str, &str)]) -> Command {
        let mut c = Command::new(std::env::current_exe().unwrap());
        child_env(&mut c, root);
        c.args(["--exact", self.name, "--nocapture", "--test-threads=1"])
            .env(self.role, role)
            .env(self.root, root)
            .envs(extra.iter().copied());
        c
    }

    /// A child running `role` on `root`, with a socket at descriptor 3, `stdin` written to its standard input, its
    /// standard error in `err` until it speaks, and its first line read (returned).
    ///
    /// macOS can kill a child that `fork` made in a multithreaded process before it reaches `exec` (SIGKILL from the
    /// system's fork handler); a child that died that way before saying anything is started again, at most 10 times.
    /// Any other failure fails the test.
    pub fn spawn(
        &self,
        root: &Path,
        role: &str,
        extra: &[(&str, &str)],
        stdin: Option<&str>,
        err: &Path,
    ) -> (Proc, String) {
        for _ in 0..10 {
            let (a, b) = UnixStream::pair().unwrap();
            a.set_read_timeout(Some(LIMIT)).unwrap();
            let mut c = self.command(root, role, extra);
            c.stdin(if stdin.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::null())
            .stderr(fs::File::create(err).unwrap());
            leo_lock::inherit_fd_as(&mut c, b.as_raw_fd(), 3);
            let mut child = ChildGuard(c.spawn().unwrap());
            drop(b);
            if let (Some(text), Some(mut input)) = (stdin, child.0.stdin.take()) {
                let _ = input.write_all(text.as_bytes()); // a child killed before exec takes nothing
            }
            let mut sock = BufReader::new(a);
            let mut line = String::new();
            let _ = sock.read_line(&mut line);
            if line.is_empty() {
                let st = wait_status(&mut child.0);
                let text = fs::read_to_string(err).unwrap_or_default();
                assert!(
                    st.signal() == Some(libc::SIGKILL),
                    "{role}: the child failed: {st:?} {text}"
                );
                continue;
            }
            let _ = fs::remove_file(err);
            let steps = Vec::new();
            return (Proc { child, sock, steps }, line.trim().to_owned());
        }
        panic!("children keep being killed before exec");
    }

    /// In the child test: the role and scratch root this process was started with; `None` in a normal run.
    pub fn started_as(&self) -> Option<(String, PathBuf)> {
        let role = std::env::var_os(self.role)?.into_string().unwrap();
        Some((role, PathBuf::from(std::env::var_os(self.root).unwrap())))
    }
}

/// A child's socket to its parent (descriptor 3), its reads timing out after `timeout`. Called once in a child.
pub fn parent_socket(timeout: Duration) -> UnixStream {
    // SAFETY: the parent passed a socket as descriptor 3 and nothing else in this process owns it.
    let sock = unsafe { UnixStream::from_raw_fd(3) };
    sock.set_read_timeout(Some(timeout)).unwrap();
    sock
}

/// One line from the parent, read a byte at a time so nothing after it is taken; empty at the end.
pub fn hear(sock: &UnixStream) -> String {
    let mut out = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        match (&*sock).read(&mut byte) {
            Ok(1) if byte[0] != b'\n' => out.push(byte[0]),
            Ok(_) => break,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => panic!("hearing the parent: {e}"),
        }
    }
    String::from_utf8(out).unwrap()
}

pub fn say(sock: &UnixStream, text: &str) {
    (&*sock).write_all(format!("{text}\n").as_bytes()).unwrap();
}

/// Parks a child until it is killed (at most a minute, then it fails).
pub fn park() -> ! {
    std::thread::sleep(Duration::from_secs(60));
    std::process::exit(9);
}

/// The name of an enum value's variant.
pub fn variant(e: &impl std::fmt::Debug) -> String {
    let text = format!("{e:?}");
    text.split(['(', ' ', '{']).next().unwrap().to_owned()
}

/// The regular files this process has open, as `fds:<fd>=<dev>.<ino>,...`; [`parse_fds`] reads it.
pub fn regular_fds() -> String {
    let mut out = Vec::new();
    for fd in 3..=1024 {
        // SAFETY: stat is plain data and fstat on a number is harmless; the result is checked.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut st) } == 0 && st.st_mode & libc::S_IFMT == libc::S_IFREG {
            out.push(format!("{fd}={}.{}", st.st_dev as u64, st.st_ino));
        }
    }
    format!("fds:{}", out.join(","))
}

/// Each descriptor of a [`regular_fds`] answer, in ascending order, with its file's device and inode.
pub fn parse_fds(reply: &str) -> Vec<(i32, (u64, u64))> {
    reply
        .strip_prefix("fds:")
        .unwrap()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|item| {
            let (n, rest) = item.split_once('=').unwrap();
            let (dev, ino) = rest.split_once('.').unwrap();
            (
                n.parse().unwrap(),
                (dev.parse().unwrap(), ino.parse().unwrap()),
            )
        })
        .collect()
}
