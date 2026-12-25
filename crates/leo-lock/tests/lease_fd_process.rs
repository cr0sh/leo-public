//! Process-level tests of `LeaseFd`: children are spawned (some through `pre_exec`), so they live in their own test
//! binary, apart from the unit tests whose descriptors a concurrent `fork` would otherwise share. The tests take
//! turns (`serial`), which narrows the windows in which a `fork` can meet another thread's library initialisation.

#[allow(dead_code)]
mod common;

use common::{
    ChildGuard, KillPid, LIMIT, alive, assert_free_soon, child_env, parent_socket, probe, serial,
    wait_status,
};
use leo_lock::{LeaseFd, Mode, recv_leases, send_leases};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// The descriptor number children get; high, so it never meets the standard library's own descriptors.
const HIGH: RawFd = 100;
const ROLE: &str = "LEO_LEASE_TEST_ROLE";

/// A private directory for lock files and child state, never the state dir.
struct Scratch(tempfile::TempDir);

impl Scratch {
    fn new() -> Self {
        Self(
            tempfile::Builder::new()
                .prefix("leo-lock-scratch-")
                .tempdir()
                .unwrap(),
        )
    }

    fn path(&self) -> &Path {
        self.0.path()
    }

    /// The shared child environment, with the cache dir in the scratch dir too.
    fn child_env(&self, cmd: &mut Command) {
        child_env(cmd, self.path());
        cmd.env("XDG_CACHE_HOME", self.path());
    }
}

fn lock_path(s: &Scratch) -> PathBuf {
    s.path().join("host0.gpu")
}

/// Takes a lock that must be free (bounded wait).
fn take(path: &Path, mode: Mode) -> LeaseFd {
    let deadline = Instant::now() + LIMIT;
    loop {
        if let Some(lease) = LeaseFd::try_lock(path, mode).unwrap() {
            return lease;
        }
        assert!(Instant::now() < deadline, "the lock stayed busy");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn is_cloexec(lease: &LeaseFd) -> bool {
    // SAFETY: lease owns an open descriptor; F_GETFD only reads its flags.
    let flags = unsafe { libc::fcntl(lease.as_raw_fd(), libc::F_GETFD) };
    assert!(flags >= 0, "F_GETFD failed");
    flags & libc::FD_CLOEXEC != 0
}

fn assert_held(path: &Path) {
    assert!(!probe(path, Mode::Exclusive), "the lock was released");
}

fn command(s: &Scratch, program: &str) -> Command {
    let mut c = Command::new(program);
    s.child_env(&mut c);
    c.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    c
}

/// Runs `attempt` until it answers. macOS can kill a child that `fork` made in this multithreaded test process
/// before it reaches `exec` (SIGKILL from the system's fork handler, when another thread is inside a library's
/// one-time initialisation); an attempt answers `None` when its child died that way, and is tried again.
///
/// Observed (macOS, a crash report of the child): the child aborted in `libSystem_atfork_child` with SIGKILL, about
/// 3 runs in 60 while these tests shared a process with the unit tests (which call `localtime_r`); in this binary
/// the tests take turns and the retry is rarely, if ever, used. Only a SIGKILL death before the child announced
/// itself is retried, at most 10 times; any other failure fails the test.
fn spawn_retrying<T>(mut attempt: impl FnMut() -> Option<T>) -> T {
    for _ in 0..10 {
        if let Some(v) = attempt() {
            return v;
        }
    }
    panic!("children keep being killed before exec");
}

fn killed_in_fork(st: &ExitStatus) -> bool {
    st.signal() == Some(libc::SIGKILL)
}

#[test]
fn a_plain_spawn_does_not_pass_the_descriptor_and_inherit_into_does() {
    let _turn = serial();
    let s = Scratch::new();
    let lease = take(&lock_path(&s), Mode::Exclusive);
    let probe = |lease: Option<&LeaseFd>| {
        let mut c = command(&s, "perl");
        c.args(["-e", r#"open(my $f, "<&=", $ARGV[0]) or exit 1"#, "100"]);
        if let Some(l) = lease {
            l.inherit_into(&mut c, HIGH);
        }
        spawn_retrying(|| {
            let mut child = ChildGuard(c.spawn().unwrap());
            let st = wait_status(&mut child.0);
            (!killed_in_fork(&st)).then(|| st.code())
        })
    };
    assert_eq!(probe(None), Some(1), "a plain spawn must not pass it");
    assert_eq!(probe(Some(&lease)), Some(0), "inherit_into passes it");
    assert!(is_cloexec(&lease), "the parent's own stays");
    assert_eq!(probe(None), Some(1));
}

/// The receiving process of `a_descriptor_sent_to_another_process_dies_with_it` (a no-op in a normal run): gets the
/// descriptor on the socket it inherited at 3, says so with one byte, then waits to be killed.
#[test]
fn child_receiver() {
    if std::env::var_os(ROLE).is_none() {
        return;
    }
    let sock = parent_socket(Duration::from_secs(30));
    let lease = recv_leases(&sock, &[Mode::Exclusive])
        .unwrap()
        .pop()
        .unwrap();
    assert!(is_cloexec(&lease));
    (&sock).write_all(b"k").unwrap();
    let _ = (&sock).read(&mut [0u8; 1]); // until killed or hung up
    drop(lease);
}

#[test]
fn a_descriptor_sent_to_another_process_dies_with_it() {
    let _turn = serial();
    let s = Scratch::new();
    let p = lock_path(&s);
    let (a, mut child) = spawn_retrying(|| {
        let (a, b) = UnixStream::pair().unwrap();
        a.set_read_timeout(Some(LIMIT)).unwrap();
        let mut c = Command::new(std::env::current_exe().unwrap());
        s.child_env(&mut c);
        c.args([
            "--exact",
            "child_receiver",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(ROLE, "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(std::fs::File::create(s.path().join("receiver.err")).unwrap());
        leo_lock::inherit_fd_as(&mut c, b.as_raw_fd(), 3);
        let mut child = ChildGuard(c.spawn().unwrap());
        drop(b);
        let lease = take(&p, Mode::Exclusive);
        let sent = send_leases(&a, &[&lease]);
        drop(lease);
        let mut ack = [0u8; 1];
        if sent.is_err() || (&a).read_exact(&mut ack).is_err() {
            let st = wait_status(&mut child.0);
            let err = std::fs::read_to_string(s.path().join("receiver.err")).unwrap_or_default();
            assert!(
                killed_in_fork(&st),
                "the receiver failed: {st:?} {sent:?} {err}"
            );
            return None;
        }
        assert_eq!(&ack, b"k");
        Some((a, child))
    });
    assert_held(&p);
    child.0.kill().unwrap();
    child.0.wait().unwrap();
    assert_free_soon("the lock", &p);
    drop(a);
}

const PLAIN: &str = "sleep 120 & echo $!; wait";
const NEW_SESSION: &str =
    r#"perl -MPOSIX -e 'POSIX::setsid(); $|=1; print "$$\n"; exec "sleep", "120"' & wait"#;

/// Starts `sh -c script` (with `lease` at [`HIGH`] when given) and reads the pid its descendant prints.
fn leader(s: &Scratch, script: &str, lease: Option<&LeaseFd>) -> (ChildGuard, KillPid) {
    spawn_retrying(|| {
        let mut c = command(s, "sh");
        c.args(["-c", script]).stdout(Stdio::piped());
        if let Some(l) = lease {
            l.inherit_into(&mut c, HIGH);
        }
        let mut child = ChildGuard(c.spawn().unwrap());
        let out = child.0.stdout.take().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut line = String::new();
            let _ = std::io::BufRead::read_line(&mut std::io::BufReader::new(out), &mut line);
            let _ = tx.send(line);
        });
        let line = rx.recv_timeout(LIMIT).expect("the descendant's pid");
        if line.trim().is_empty() {
            let st = wait_status(&mut child.0);
            assert!(killed_in_fork(&st), "the leader failed: {st:?}");
            return None;
        }
        Some((child, KillPid(line.trim().parse().expect("a pid"))))
    })
}

fn leader_dies_but_a_descendant_keeps_the_lock(script: &str, new_session: bool) {
    let s = Scratch::new();
    let p = lock_path(&s);
    let lease = take(&p, Mode::Exclusive);
    let (mut leader, descendant) = leader(&s, script, Some(&lease));
    if new_session {
        // SAFETY: getsid only reads.
        assert_eq!(unsafe { libc::getsid(descendant.0) }, descendant.0);
    }
    drop(lease);
    assert_held(&p);
    leader.0.kill().unwrap();
    leader.0.wait().unwrap();
    assert!(alive(descendant.0));
    assert_held(&p);
    drop(descendant); // SIGKILL
    assert_free_soon("the lock", &p);
}

#[test]
fn a_surviving_descendant_keeps_the_lock_after_its_leader_is_killed() {
    let _turn = serial();
    leader_dies_but_a_descendant_keeps_the_lock(PLAIN, false);
}

#[test]
fn a_descendant_in_a_new_session_keeps_the_lock_after_its_leader_is_killed() {
    let _turn = serial();
    leader_dies_but_a_descendant_keeps_the_lock(NEW_SESSION, true);
}

#[test]
fn without_inheritance_the_parent_alone_holds_the_lock() {
    let _turn = serial();
    for script in [PLAIN, NEW_SESSION] {
        let s = Scratch::new();
        let p = lock_path(&s);
        let lease = take(&p, Mode::Exclusive);
        let (_leader, descendant) = leader(&s, script, None);
        assert_held(&p);
        drop(lease);
        assert_free_soon("the lock", &p);
        assert!(alive(descendant.0));
    }
}

#[test]
fn a_descendant_sees_the_descriptor_of_the_file_and_only_that_file() {
    let _turn = serial();
    let s = Scratch::new();
    let p = lock_path(&s);
    let lease = take(&p, Mode::Exclusive);
    let other = s.path().join("elsewhere").join("host0.gpu");
    let _other = take(&other, Mode::Exclusive);
    assert!(lease.refers_to(&p).unwrap());
    assert!(!lease.refers_to(&other).unwrap());

    let mut c = command(&s, "perl");
    c.args([
        "-e",
        r#"open(F, "<&=100") or exit 3; my @s = stat(F); print "$s[0]:$s[1]\n""#,
    ])
    .stdout(Stdio::piped());
    lease.inherit_into(&mut c, HIGH);
    let text = spawn_retrying(|| {
        let mut child = ChildGuard(c.spawn().unwrap());
        let mut out = child.0.stdout.take().unwrap();
        let st = wait_status(&mut child.0);
        if killed_in_fork(&st) {
            return None;
        }
        assert!(st.success(), "{st:?}");
        let mut text = String::new();
        out.read_to_string(&mut text).unwrap();
        Some(text)
    });
    let (dev, ino) = text.trim().split_once(':').expect("dev:ino");
    let id = lease.identity().unwrap();
    assert_eq!(ino.parse::<u64>().unwrap(), id.ino);
    assert_eq!(dev.parse::<i64>().unwrap() as u32, id.dev as u32);
}
