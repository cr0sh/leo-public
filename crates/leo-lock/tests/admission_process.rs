//! Admission against real processes: children admit, wait, die and inherit grants; the parent watches observable
//! state (sockets, exit, the queue, lock probes) and never sleeps to synchronize. In their own test binary, taking
//! turns (`serial`), like the other process tests, so no other test forks meanwhile.
//!
//! Segments: part holders, attachers and their detached descendants are processes too; a holder is killed at each of
//! its steps by its own hook (a SIGKILL to itself), an admitting process at each admission step by the parent.

#[allow(dead_code)]
mod common;

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::ops::ControlFlow;
use std::os::fd::AsRawFd;
use std::os::macos::fs::MetadataExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use common::{
    BOOT, ChildTest, KEY, KEY2, KillPid, LIMIT, Proc, alive, assert_free_soon, clear, epoch_roots,
    eventually, hear, id, ident, keep_inherited_descriptors_from_children, live_tickets, params,
    parent_socket, park, parse_fds, parse_timed, probe, regular_fds, say, serial, timed_name,
    variant, wait_status,
};

use leo_lock::{
    Admission, AdmissionError, AdmissionRoots, BootId, Epoch, EpochError, Grant, HostSet, LeaseFd,
    Mode, Nested, ReleaseOutcome, ResidentPart, Roots, Scope, SegmentRequest, SegmentRoots,
    ServeEnd, Shm, Status, Timed, admit_step_names, end_epoch, nested, read_advert,
    request_release, segment_admit_step_names, verify,
};

const CHILD: ChildTest = ChildTest {
    name: "child_admission",
    role: "LEO_ADMISSION_TEST_ROLE",
    root: "LEO_ADMISSION_TEST_ROOT",
};

fn repo_file(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn hosts(bits: u32) -> HostSet {
    HostSet::new(bits).unwrap()
}

fn scope(bits: u32, timed: Timed) -> Scope {
    Scope {
        hosts: hosts(bits),
        timed,
        shm: Shm::None,
    }
}

/// The roots of a scratch directory: the epoch's, and admission over two hosts with the lock host 1.
fn roots(root: &Path) -> (Roots, AdmissionRoots) {
    let epoch = epoch_roots(root);
    let state = root.join("state");
    let admission = AdmissionRoots::new(
        &epoch,
        &root.join("admission"),
        &state.join("timed.lock"),
        &[state.join("gpu0.lock"), state.join("gpu1.lock")],
        1,
    )
    .unwrap();
    (epoch, admission)
}

fn admission(root: &Path) -> Admission {
    let (epoch, aroots) = roots(root);
    Admission::new(Epoch::new(epoch, BootId::parse(BOOT).unwrap()), aroots)
}

/// A scratch directory with a committed epoch and the layout `roots` expects; the epoch is ended on drop, and
/// immutable entries left in it are cleared either way.
struct Fx {
    dir: tempfile::TempDir,
    adm: Admission,
}

impl Fx {
    fn new() -> Fx {
        // in /tmp, so a segment's handshake socket path fits
        let dir = tempfile::Builder::new()
            .prefix("leo-lock-scratch-")
            .tempdir_in("/tmp")
            .unwrap();
        for d in ["journal", "private", "state", "admission"] {
            fs::create_dir(dir.path().join(d)).unwrap();
        }
        let adm = admission(dir.path());
        let fx = Fx { dir, adm };
        fx.begin(1);
        fx
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    /// Begins a managed epoch bound to these roots (all hosts local).
    fn begin(&self, n: u32) {
        let topology = self.adm.roots().topology(vec![]).unwrap();
        self.adm
            .epoch()
            .lock()
            .unwrap()
            .begin_managed(params(n), &topology)
            .unwrap();
    }

    fn state(&self, name: &str) -> PathBuf {
        self.path().join("state").join(name)
    }

    fn gpu(&self, h: u32) -> PathBuf {
        self.state(&format!("gpu{h}.lock"))
    }

    fn live_tickets(&self) -> usize {
        live_tickets(&self.adm)
    }

    fn grants(&self) -> PathBuf {
        self.path().join("admission/grants")
    }

    /// Ends the epoch when one stands (the fenced end, the only one of a managed epoch); waits (bounded) for
    /// descendants that still hold it.
    fn end(&self) {
        if self.adm.epoch().status() != Status::NoEpoch {
            end_epoch(&self.adm, Instant::now() + LIMIT, || false, vec![]).unwrap();
        }
    }
}

impl Drop for Fx {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            self.end();
        }
        let _ = clear(self.dir.path(), &mut Vec::new());
    }
}

/// A child running `role` with the variables `extra`, and its first line.
fn spawn_with(fx: &Fx, role: &str, extra: &[(&str, &str)]) -> (Proc, String) {
    keep_inherited_descriptors_from_children();
    let err = fx.path().join("child.err");
    CHILD.spawn(fx.path(), role, extra, None, &err)
}

fn spawn(fx: &Fx, role: &str) -> Proc {
    let (p, first) = spawn_with(fx, role, &[]);
    assert_eq!(first, "ready", "{role}");
    p
}

/// An admitting child: `bits` hosts, `timed`, stopping at hook step `at` (`-` for none), giving up after
/// `deadline_ms`.
fn admitting(bits: u32, timed: Timed, at: &str, deadline_ms: u64) -> String {
    format!("admit:{bits}:{}:{at}:{deadline_ms}", timed_name(timed))
}

fn admit_role(bits: u32, timed: Timed) -> String {
    admitting(bits, timed, "-", 20_000)
}

/// A grant that survives its launcher: `launcher` admits and starts a keeper that inherits the grant; the keeper
/// answers commands on the same socket. The launcher is returned alive.
struct Keeper {
    launcher: Proc,
    _k: KillPid,
    pid: i32,
    id: String,
}

fn keeper(fx: &Fx, bits: u32, timed: Timed) -> Keeper {
    for _ in 0..5 {
        let mut launcher = spawn(fx, &format!("launcher:{bits}:{}", timed_name(timed)));
        let mut line = String::new();
        if launcher.sock.read_line(&mut line).unwrap_or(0) == 0 {
            continue; // the keeper was killed by the system before exec
        }
        let rest = line.trim().strip_prefix("keeper:").expect("keeper line");
        let (pid, id) = rest.split_once(':').unwrap();
        return Keeper {
            launcher,
            pid: pid.parse().unwrap(),
            _k: KillPid(pid.parse().unwrap()),
            id: id.to_owned(),
        };
    }
    panic!("keepers keep being killed before exec");
}

impl Keeper {
    /// Asks the keeper and reads its answer.
    fn ask(&mut self, cmd: &str) -> String {
        self.launcher.send(cmd);
        self.launcher.line()
    }

    /// Kills the launcher only; the keeper holds the grant.
    fn kill_launcher(&mut self) {
        self.launcher.child.0.kill().unwrap();
        let st = self.launcher.child.0.wait().unwrap();
        assert_eq!(st.signal(), Some(libc::SIGKILL));
    }

    /// Kills the keeper (and the launcher, if it still lives).
    fn kill_keeper(self) {
        drop(self);
    }
}

/// Requests on disjoint hosts run together.
#[test]
fn disjoint_hosts_are_granted_together() {
    let _turn = serial();
    let fx = Fx::new();
    let mut a = spawn(&fx, &admit_role(0b01, Timed::None));
    assert_eq!(a.line(), "granted");
    let mut b = spawn(&fx, &admit_role(0b10, Timed::None));
    assert_eq!(b.line(), "granted");
    assert!(!probe(&fx.gpu(0), Mode::Exclusive));
    assert!(!probe(&fx.gpu(1), Mode::Exclusive));
    for p in [&mut a, &mut b] {
        p.send("go");
        assert_eq!(p.line(), "released");
        p.exits_ok();
    }
    assert_free_soon("gpu 0", &fx.gpu(0));
    assert_free_soon("gpu 1", &fx.gpu(1));
}

/// A conflicting request waits for the holder.
#[test]
fn a_conflict_waits_for_the_holder() {
    let _turn = serial();
    let fx = Fx::new();
    let mut a = spawn(&fx, &admit_role(0b01, Timed::None));
    assert_eq!(a.line(), "granted");
    let mut b = spawn(&fx, &admit_role(0b01, Timed::None));
    eventually("b's ticket", || fx.live_tickets() == 1);
    assert!(b.quiet(), "granted while the host is held");
    a.send("go");
    assert_eq!(a.line(), "released");
    assert_eq!(b.line(), "granted");
    b.send("go");
    assert_eq!(b.line(), "released");
    a.exits_ok();
    b.exits_ok();
}

/// A queued both-host request goes before later singles, though host 1 is free.
#[test]
fn a_queued_both_host_request_goes_before_later_singles() {
    let _turn = serial();
    let fx = Fx::new();
    let mut j = spawn(&fx, &admit_role(0b01, Timed::None));
    assert_eq!(j.line(), "granted");
    let mut both = spawn(&fx, &admit_role(0b11, Timed::None));
    eventually("both-host ticket", || fx.live_tickets() == 1);
    let mut s1 = spawn(&fx, &admit_role(0b10, Timed::None));
    eventually("first single's ticket", || fx.live_tickets() == 2);
    let mut s2 = spawn(&fx, &admit_role(0b10, Timed::None));
    eventually("second single's ticket", || fx.live_tickets() == 3);
    // host 1 is free, yet no single is granted: an earlier ticket conflicts with it
    assert!(probe(&fx.gpu(1), Mode::Exclusive));
    assert!(s1.quiet() && s2.quiet());
    j.send("go");
    assert_eq!(both.line(), "granted");
    assert!(
        s1.quiet() && s2.quiet(),
        "a single ran beside the both-host request"
    );
    both.send("go");
    assert_eq!(s1.line(), "granted");
    assert!(s2.quiet(), "the second single overtook the first");
    s1.send("go");
    assert_eq!(s2.line(), "granted");
    s2.send("go");
    for p in [&mut j, &mut both, &mut s1, &mut s2] {
        p.exits_ok();
    }
}

fn check_command(fx: &Fx, name: &str) -> Child {
    let script = format!(
        "touch {0}/{name}.started; i=0; \
         while [ ! -e {0}/{name}.go ] && [ $i -lt 1500 ]; do sleep 0.02; i=$((i+1)); done",
        fx.path().display()
    );
    let mut c = Command::new("perl");
    c.arg(repo_file("tools/timed-lock.pl"))
        .arg(fx.state("timed.lock"))
        .args(["sh", "-c", &script])
        .env_remove("LEO_TIMED_LOCK")
        .env_remove("LEO_LEASE")
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    c.spawn().unwrap()
}

/// A timed-exclusive request at the head holds the gate, so a new check queues behind it.
#[test]
fn a_timed_exclusive_request_goes_before_new_checks() {
    let _turn = serial();
    let fx = Fx::new();
    let mut c1 = check_command(&fx, "c1");
    eventually("the first check runs", || {
        fx.path().join("c1.started").exists()
    });
    let mut w = spawn(&fx, &admit_role(0b10, Timed::Exclusive));
    let gate = fx.state("timed.lock.gate");
    eventually("the waiter holds the timed gate", || {
        !probe(&gate, Mode::Shared)
    });
    assert!(w.quiet());
    let mut c2 = check_command(&fx, "c2");
    let mut err = BufReader::new(c2.stderr.take().unwrap());
    let mut line = String::new();
    err.read_line(&mut line).unwrap();
    assert_eq!(
        line,
        format!(
            "waiting for a timed run ({})\n",
            fx.state("timed.lock").display()
        )
    );
    fs::write(fx.path().join("c1.go"), "").unwrap();
    assert_eq!(w.line(), "granted");
    assert!(
        !fx.path().join("c2.started").exists(),
        "a check ran beside a timed run"
    );
    w.send("go");
    assert_eq!(w.line(), "released");
    eventually("the second check runs", || {
        fx.path().join("c2.started").exists()
    });
    fs::write(fx.path().join("c2.go"), "").unwrap();
    for c in [&mut c1, &mut c2] {
        assert!(c.wait().unwrap().success());
    }
    w.exits_ok();
}

/// A check that waits for a timed run holds the gate shared, so it goes before a timed-exclusive request that queues
/// after it; that request gets its turn when the check ends.
#[test]
fn a_waiting_check_goes_between_two_timed_exclusive_requests() {
    let _turn = serial();
    let fx = Fx::new();
    let mut w1 = spawn(&fx, &admit_role(0b10, Timed::Exclusive));
    assert_eq!(w1.line(), "granted");
    let mut c = check_command(&fx, "c");
    let mut err = BufReader::new(c.stderr.take().unwrap());
    let mut line = String::new();
    err.read_line(&mut line).unwrap();
    let lock = fx.state("timed.lock");
    assert_eq!(
        line,
        format!("waiting for a timed run ({})\n", lock.display())
    );
    let gate = fx.state("timed.lock.gate");
    eventually("the waiting check holds the timed gate", || {
        !probe(&gate, Mode::Exclusive)
    });
    let mut w2 = spawn(&fx, &admit_role(0b10, Timed::Exclusive));
    eventually("the second request's ticket", || fx.live_tickets() == 1);
    assert!(!fx.path().join("c.started").exists());
    w1.send("go");
    assert_eq!(w1.line(), "released");
    eventually("the check runs", || fx.path().join("c.started").exists());
    assert!(w2.quiet(), "a timed run beside a check");
    assert!(!probe(&lock, Mode::Exclusive));
    fs::write(fx.path().join("c.go"), "").unwrap();
    assert_eq!(w2.line(), "granted");
    assert!(c.wait().unwrap().success());
    w2.send("go");
    assert_eq!(w2.line(), "released");
    w1.exits_ok();
    w2.exits_ok();
}

/// A deadline behind a holder is a timeout that leaves nothing behind.
#[test]
fn a_timeout_leaves_nothing_behind() {
    let _turn = serial();
    let fx = Fx::new();
    let mut h = spawn(&fx, &admit_role(0b01, Timed::None));
    assert_eq!(h.line(), "granted");
    let mut w = spawn(&fx, &admitting(0b01, Timed::None, "-", 300));
    assert_eq!(w.line(), "refused:Timeout");
    w.exits_ok();
    eventually("the waiter's ticket is gone", || fx.live_tickets() == 0);
    assert_free_soon("queue mutex", &fx.path().join("admission/queue.lock"));
    assert!(probe(
        &fx.path().join("journal/journal.gate"),
        Mode::Exclusive
    ));
    assert!(
        !probe(&fx.gpu(0), Mode::Exclusive),
        "the holder was disturbed"
    );
    assert!(h.quiet());
    h.send("go");
    assert_eq!(h.line(), "released");
    h.exits_ok();
}

/// A waiter that dies leaves the queue at once; the next admission sweeps its file.
#[test]
fn a_dead_waiter_leaves_the_queue() {
    let _turn = serial();
    let fx = Fx::new();
    let mut h = spawn(&fx, &admit_role(0b01, Timed::None));
    assert_eq!(h.line(), "granted");
    let w1 = spawn(&fx, &admit_role(0b01, Timed::None));
    eventually("w1's ticket", || fx.live_tickets() == 1);
    let mut w2 = spawn(&fx, &admit_role(0b01, Timed::None));
    eventually("w2's ticket", || fx.live_tickets() == 2);
    w1.kill();
    eventually("w1's ticket is dead", || fx.live_tickets() == 1);
    h.send("go");
    assert_eq!(h.line(), "released");
    assert_eq!(w2.line(), "granted");
    w2.send("go");
    assert_eq!(w2.line(), "released");
    h.exits_ok();
    w2.exits_ok();
    // w1's file is still there, dead, until some admission sweeps
    assert!(!fx.adm.queue_snapshot().unwrap().is_empty());
    let g = fx
        .adm
        .admit(scope(0b10, Timed::None), Instant::now() + LIMIT, || false)
        .unwrap();
    assert!(fx.adm.queue_snapshot().unwrap().is_empty());
    drop(g);
}

/// A death at any step of admit leaves nothing held and nothing live.
fn death_during_admit(shard: usize) {
    let _turn = serial();
    let steps = admit_step_names();
    assert_eq!(steps.len(), 5);
    for step in steps.into_iter().skip(shard).step_by(3) {
        let fx = Fx::new();
        let role = admitting(0b11, Timed::Exclusive, &step, 20_000);
        let mut p = spawn(&fx, &role);
        assert_eq!(p.line(), "at", "{step}");
        assert!(matches!(fx.adm.epoch().lock(), Err(EpochError::Busy)));
        p.kill();
        assert_free_soon("gpu 0", &fx.gpu(0));
        assert_free_soon("gpu 1", &fx.gpu(1));
        assert_free_soon("timed", &fx.state("timed.lock"));
        assert_free_soon("timed gate", &fx.state("timed.lock.gate"));
        assert_free_soon("queue mutex", &fx.path().join("admission/queue.lock"));
        assert_free_soon("drain gate", &fx.path().join("journal/journal.gate"));
        eventually("no live ticket", || fx.live_tickets() == 0);
        if let Ok(entries) = fs::read_dir(fx.grants()) {
            for e in entries {
                let p = e.unwrap().path();
                if p.file_name().unwrap().to_str().unwrap().len() == 32 {
                    assert_free_soon("record", &p);
                }
            }
        }
        // the epoch can be changed again, and a new request is granted
        eventually("the journal lock is free", || fx.adm.epoch().lock().is_ok());
        let g = fx
            .adm
            .admit(
                scope(0b11, Timed::Exclusive),
                Instant::now() + LIMIT,
                || false,
            )
            .unwrap_or_else(|e| panic!("{step}: {e}"));
        drop(g);
    }
}

/// A one-of request (host 1, else host 0) killed at each step of its admission leaves nothing behind on either
/// candidate; a death while it waits drops its ticket at once. Granted beside a holder of host 1, it takes host 0.
#[test]
#[ignore = "check-long: kills a separate lease process at multiple steps and verifies recovery"]
fn a_one_of_death_at_any_step_leaves_nothing_behind_long() {
    let _turn = serial();
    for step in admit_step_names() {
        let fx = Fx::new();
        let mut p = spawn(&fx, &format!("one-of:1.0:{step}:20000"));
        assert_eq!(p.line(), "at", "{step}");
        assert!(matches!(fx.adm.epoch().lock(), Err(EpochError::Busy)));
        if step == "Enqueued" || step == "AtHead" {
            assert_eq!(fx.live_tickets(), 1, "{step}");
        }
        p.kill();
        assert_free_soon("gpu 0", &fx.gpu(0));
        assert_free_soon("gpu 1", &fx.gpu(1));
        assert_free_soon("queue mutex", &fx.path().join("admission/queue.lock"));
        eventually("no live ticket", || fx.live_tickets() == 0);
        if let Ok(entries) = fs::read_dir(fx.grants()) {
            for e in entries {
                let p = e.unwrap().path();
                if p.file_name().unwrap().to_str().unwrap().len() == 32 {
                    assert_free_soon("record", &p);
                }
            }
        }
        eventually("the journal lock is free", || fx.adm.epoch().lock().is_ok());
    }
}

#[test]
fn a_one_of_grant_takes_the_free_host() {
    let _turn = serial();
    // granted on host 0 while host 1 is held, and ended with its process
    let fx = Fx::new();
    let mut h = spawn(&fx, &admit_role(0b10, Timed::None));
    assert_eq!(h.line(), "granted");
    let mut p = spawn(&fx, "one-of:1.0:-:20000");
    assert_eq!(p.line(), "granted:0");
    assert!(!probe(&fx.gpu(0), Mode::Exclusive));
    p.send("go");
    assert_eq!(p.line(), "released");
    p.exits_ok();
    assert_free_soon("gpu 0", &fx.gpu(0));
    h.send("go");
    assert_eq!(h.line(), "released");
    h.exits_ok();
}

/// The grant outlives its launcher.
#[test]
fn a_dead_launcher_does_not_end_the_grant() {
    let _turn = serial();
    let fx = Fx::new();
    let mut k = keeper(&fx, 0b10, Timed::Shared);
    k.kill_launcher();
    assert!(!probe(&fx.gpu(1), Mode::Exclusive));
    assert!(matches!(fx.adm.epoch().lock(), Err(EpochError::Busy)));
    let mut w = spawn(&fx, &admitting(0b10, Timed::None, "-", 300));
    assert_eq!(w.line(), "refused:Timeout");
    w.exits_ok();
    assert!(k.ask("verify").starts_with("ok:"), "verify in the keeper");
    let pid = k.pid;
    k.kill_keeper();
    // the grant ends with its last holder
    eventually("the keeper is gone", || !alive(pid));
    assert_free_soon("gpu 1", &fx.gpu(1));
    eventually("end succeeds", || fx.adm.epoch().lock().is_ok());
}

/// The descriptors a grant's child holds are the grant's, and no gate, ticket or mutex.
#[test]
fn a_grants_child_holds_only_its_descriptors() {
    let _turn = serial();
    let fx = Fx::new();
    let mut k = keeper(&fx, 0b11, Timed::Exclusive);
    k.kill_launcher();
    let reply = k.ask("fds");
    let got = parse_fds(&reply);
    let want = vec![
        (100, ident(&fx.grants().join(&k.id))),
        (101, ident(&fx.path().join("journal/journal.lock"))),
        (102, ident(&fx.state("timed.lock"))),
        (110, ident(&fx.gpu(0))),
        (111, ident(&fx.gpu(1))),
    ];
    assert_eq!(got, want);
    let queue_lock = fx.path().join("admission/queue.lock");
    // (the drain gate may not exist at all: no drain ever ran)
    let none_of: Vec<_> = [
        queue_lock.clone(),
        fx.path().join("journal/journal.gate"),
        fx.state("timed.lock.gate"),
    ]
    .iter()
    .filter_map(|p| fs::metadata(p).ok())
    .map(|md| (md.st_dev(), md.st_ino()))
    .collect();
    assert!(!none_of.is_empty());
    assert!(got.iter().all(|(_, i)| !none_of.contains(i)));
    // the gates and the mutex are free while the grant lives
    assert!(probe(&queue_lock, Mode::Exclusive));
    assert!(probe(
        &fx.path().join("journal/journal.gate"),
        Mode::Exclusive
    ));
    assert!(probe(&fx.state("timed.lock.gate"), Mode::Exclusive));
    k.kill_keeper();
}

/// Authority that is forged, stale or not covering the work.
#[test]
fn forged_and_stale_authority_is_refused() {
    let _turn = serial();
    let fx = Fx::new();
    // (a) the variable alone
    let (mut bare, first) = spawn_with(&fx, "verify-bare", &[("LEO_LEASE", &id(77))]);
    assert_eq!(first, "ready");
    assert_eq!(bare.line(), "err:Missing(\"record\")");
    bare.exits_ok();
    // (b) a fresh open in place of the record, while the grant is held by its launcher
    let mut k = keeper(&fx, 0b10, Timed::None);
    assert!(k.ask("verify").starts_with("ok:"));
    assert_eq!(k.ask("forge-record"), "err:NotOwned(\"record\")");
    k.kill_launcher();
    k.kill_keeper();
    assert_free_soon("gpu 1", &fx.gpu(1));
    // (b) a fresh open in place of the GPU lock, genuinely held by the launcher
    let mut k3 = keeper(&fx, 0b10, Timed::None);
    assert_eq!(k3.ask("forge-gpu"), "err:NotOwned(\"gpu 1\")");
    k3.kill_keeper();
    // (e) a host 0 grant does not cover a test on host 1
    let mut k2 = keeper(&fx, 0b01, Timed::None);
    assert!(k2.ask("verify").starts_with("ok:"));
    assert!(k2.ask("nested-gpu:1").starts_with("nested:Refused"));
    assert_eq!(k2.ask("nested-gpu:0"), "nested:Nested");
    let old_id = k2.id.clone();
    k2.kill_keeper();
    assert_free_soon("gpu 0", &fx.gpu(0));
    assert_free_soon("gpu 1", &fx.gpu(1));
    // (c) after the grant ended and a new admission swept its record, fresh opens do not match
    assert_free_soon("the old record", &fx.grants().join(&old_id));
    drop(
        fx.adm
            .admit(scope(0b01, Timed::None), Instant::now() + LIMIT, || false)
            .unwrap(),
    );
    assert!(!fx.grants().join(&old_id).exists());
    let (mut forger, first) = spawn_with(&fx, "forge-fresh", &[("LEO_LEASE", &old_id)]);
    assert_eq!(first, "ready");
    assert_eq!(forger.line(), "err:NotOwned(\"record\")");
    forger.exits_ok();
    // (d) a record of another epoch, locked by the forger, with gpu 1 genuinely held by it
    let (mut stale, first) = spawn_with(&fx, "forge-stale", &[]);
    assert_eq!(first, "ready");
    let line = stale.line();
    assert!(line.starts_with("err:StaleEpoch("), "{line}");
    stale.exits_ok();
}

/// Nested checks follow the grant's timed lock, and cannot form a cycle with a waiting timed-exclusive request.
#[test]
fn nested_checks_follow_the_timed_lock() {
    let _turn = serial();
    let fx = Fx::new();
    let mut with_timed = keeper(&fx, 0b01, Timed::Shared);
    let mut without = keeper(&fx, 0b10, Timed::None);
    with_timed.kill_launcher();
    without.kill_launcher();
    // a timed-exclusive request on both hosts waits for the timed lock (held shared) and holds the gate
    let mut w = spawn(&fx, &admit_role(0b11, Timed::Exclusive));
    eventually("the waiter holds the timed gate", || {
        !probe(&fx.state("timed.lock.gate"), Mode::Shared)
    });
    // (a) timed none: refused at once, and the real wrapper refuses before taking anything
    assert!(without.ask("nested-check").starts_with("nested:Refused"));
    let reply = without.ask("check");
    assert!(reply.starts_with("check:1:"), "{reply}");
    assert!(
        reply.contains("a check under a lease needs the lease's timed lock"),
        "{reply}"
    );
    // (b) timed shared: nested for the library; the real wrapper also needs the lease verified by the granting
    // tree's leoctl, and with none on PATH it refuses before taking anything (the nested check that runs is
    // crates/leo/tests/lease.rs's, with the real leoctl)
    assert_eq!(with_timed.ask("nested-check"), "nested:Nested");
    let reply = with_timed.ask("check");
    assert!(reply.starts_with("check:1::"), "{reply}");
    assert!(
        reply.contains("the lease does not verify for a check"),
        "{reply}"
    );
    assert!(w.quiet());
    assert!(!probe(&fx.state("timed.lock"), Mode::Exclusive));
    with_timed.kill_keeper();
    without.kill_keeper();
    assert_eq!(w.line(), "granted");
    w.send("go");
    assert_eq!(w.line(), "released");
    w.exits_ok();
}

/// A process under a lease cannot admit.
#[test]
fn a_nested_admission_is_refused() {
    let _turn = serial();
    let fx = Fx::new();
    let mut k = keeper(&fx, 0b10, Timed::None);
    k.kill_launcher();
    assert_eq!(k.ask("admit"), "refused:NestedAdmission");
    k.kill_keeper();
}

fn drain_pending(fx: &Fx) -> bool {
    !probe(&fx.path().join("journal/journal.gate"), Mode::Shared)
}

/// An end that drains turns away new and queued requests, and completes when the grant ends.
#[test]
fn a_draining_end_waits_for_the_grant_and_turns_requests_away() {
    let _turn = serial();
    let fx = Fx::new();
    let mut k = keeper(&fx, 0b10, Timed::None);
    k.kill_launcher();
    let e = fx
        .adm
        .epoch()
        .lock_draining(Instant::now() + Duration::from_millis(300), || false);
    assert!(matches!(e, Err(EpochError::Timeout)));
    assert!(!drain_pending(&fx), "a failed drain kept the gate");
    // a waiter queued behind the grant
    let mut queued = spawn(&fx, &admit_role(0b10, Timed::None));
    eventually("the waiter's ticket", || fx.live_tickets() == 1);
    std::thread::scope(|sc| {
        let drain = sc.spawn(|| {
            // the fenced end drains (holding the gate) before it ends
            end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![]).unwrap();
        });
        eventually("the drain holds the gate", || drain_pending(&fx));
        assert_eq!(queued.line(), "refused:TransitionPending");
        let e = fx
            .adm
            .admit(scope(0b01, Timed::None), Instant::now() + LIMIT, || false)
            .unwrap_err();
        assert!(matches!(e, AdmissionError::TransitionPending), "{e}");
        assert!(!drain.is_finished());
        k.kill_keeper();
        drain.join().unwrap();
    });
    queued.exits_ok();
    let e = fx
        .adm
        .admit(scope(0b01, Timed::None), Instant::now() + LIMIT, || false)
        .unwrap_err();
    assert!(
        matches!(e, AdmissionError::NotCommitted(Status::NoEpoch)),
        "{e}"
    );
}

/// A grant's descriptors in flight on a socket keep the epoch busy.
#[test]
fn descriptors_in_flight_keep_the_epoch_busy() {
    let _turn = serial();
    let fx = Fx::new();
    let g = fx
        .adm
        .admit(scope(0b10, Timed::Shared), Instant::now() + LIMIT, || false)
        .unwrap();
    let (a, b) = UnixStream::pair().unwrap();
    b.set_read_timeout(Some(LIMIT)).unwrap();
    let leases = g.leases();
    for l in &leases {
        leo_lock::send_leases(&a, &[l]).unwrap();
    }
    let count = leases.len();
    drop(g);
    // nobody has read the socket: the copies in flight keep every lock
    assert!(matches!(fx.adm.epoch().lock(), Err(EpochError::Busy)));
    assert!(!probe(&fx.gpu(1), Mode::Exclusive));
    let received: Vec<LeaseFd> = (0..count)
        .map(|_| {
            leo_lock::recv_leases(&b, &[Mode::Exclusive])
                .unwrap()
                .pop()
                .unwrap()
        })
        .collect();
    // received: still held
    assert!(matches!(fx.adm.epoch().lock(), Err(EpochError::Busy)));
    drop(received);
    eventually("the epoch is free", || fx.adm.epoch().lock().is_ok());
    assert_free_soon("gpu 1", &fx.gpu(1));
    // a message nobody reads is released when the socket closes
    let (a, b) = UnixStream::pair().unwrap();
    let g = fx
        .adm
        .admit(scope(0b10, Timed::None), Instant::now() + LIMIT, || false)
        .unwrap();
    for l in g.leases() {
        leo_lock::send_leases(&a, &[l]).unwrap();
    }
    drop(g);
    assert!(matches!(fx.adm.epoch().lock(), Err(EpochError::Busy)));
    drop(b);
    drop(a);
    eventually("closing the socket frees the epoch", || {
        fx.adm.epoch().lock().is_ok()
    });
}

/// Admitting against a concurrent end, 20 rounds: a grant is only ever seen with a committed epoch, and an end
/// finishes only after the grant is gone.
fn admit_against_end(rounds: std::ops::Range<u32>) {
    let _turn = serial();
    let fx = Fx::new();
    let mut granted = 0;
    let mut refused = 0;
    let first = rounds.start;
    let count = rounds.len();
    for round in rounds {
        if round != first {
            fx.begin(round + 1);
        }
        let mut c = spawn(&fx, "race");
        c.send("g");
        end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![]).unwrap();
        let line = c.line();
        c.exits_ok();
        match line.as_str() {
            "granted:committed" => granted += 1,
            "refused:TransitionPending"
            | "refused:TransitionInProgress"
            | "refused:NotCommitted" => refused += 1,
            other => panic!("round {round}: {other}"),
        }
        assert_eq!(fx.adm.epoch().status(), Status::NoEpoch);
    }
    assert_eq!(granted + refused, count);
}

// ---- segments ----

impl Fx {
    fn seg(&self, h: u32) -> SegmentRoots {
        self.adm.roots().segment(h).unwrap()
    }

    /// `admit_segment` in this process, tried again while a fork's copy of the journal lock shows a transition.
    fn admit_seg(
        &self,
        sc: Scope,
        req: &SegmentRequest,
        within: Duration,
    ) -> Result<Grant, AdmissionError> {
        let limit = Instant::now() + LIMIT;
        loop {
            match self
                .adm
                .admit_segment(sc, req, Instant::now() + within, || false)
            {
                Err(AdmissionError::TransitionInProgress) if Instant::now() < limit => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                other => return other,
            }
        }
    }

    /// Both hosts' segment directories as they are now: every entry's kind, inode and bytes.
    fn seg_tree(&self) -> Vec<(PathBuf, u32, u64, Vec<u8>)> {
        let mut out = Vec::new();
        let mut todo = vec![self.path().join("admission/segment")];
        while let Some(p) = todo.pop() {
            let Ok(md) = fs::symlink_metadata(&p) else {
                continue;
            };
            if md.is_dir() {
                todo.extend(fs::read_dir(&p).unwrap().map(|e| e.unwrap().path()));
            }
            let data = if md.is_file() {
                fs::read(&p).unwrap()
            } else {
                Vec::new()
            };
            out.push((p, md.st_mode() & libc::S_IFMT as u32, md.st_ino(), data));
        }
        out.sort();
        out
    }

    fn advertised(&self, h: u32) -> Option<String> {
        read_advert(&self.seg(h)).unwrap().map(|a| a.generation)
    }
}

impl Proc {
    /// Reads lines until one starting with each of `prefixes` came; returns every line read.
    fn until_prefixes(&mut self, prefixes: &[&str]) -> Vec<String> {
        let mut got = Vec::new();
        while !prefixes
            .iter()
            .all(|p| got.iter().any(|g: &String| g.starts_with(p)))
        {
            got.push(self.line());
        }
        got
    }
    /// Waits for the child to be killed (by its own hook).
    fn killed(&mut self) {
        let st = wait_status(&mut self.child.0);
        assert_eq!(st.signal(), Some(libc::SIGKILL), "{st:?}");
    }
}

/// A part holder of both hosts (`req`: `fill`, `fill2` or `replace=<G>`), dying at hook step `at` (`-`: never), its
/// drain deadline `drain_ms`: the process and its generation.
fn holder(fx: &Fx, req: &str, at: &str, drain_ms: u64) -> (Proc, String) {
    let (mut p, first) = spawn_with(fx, &format!("holder:{req}:{at}:{drain_ms}"), &[]);
    assert_eq!(first, "ready");
    let line = p.line();
    let generation = line
        .strip_prefix("resident:")
        .unwrap_or_else(|| panic!("{line}"))
        .to_owned();
    (p, generation)
}

/// An attacher of `generation` on `bits`, with a detached (`setsid`) descendant that inherited the grant (`desc`:
/// `keep`, or `only-<fd>.<fd>...` to keep only those of the grant's descriptors; `none`: no descendant): the process, and the
/// descendant (killed on drop) and its pid.
fn attacher(fx: &Fx, generation: &str, bits: u32, desc: &str) -> (Proc, Option<(KillPid, i32)>) {
    let (mut p, first) = spawn_with(fx, &format!("attacher:{generation}:{bits}:{desc}"), &[]);
    assert_eq!(first, "ready");
    let mut line = p.line();
    let mut d = None;
    if let Some(pid) = line.strip_prefix("desc:") {
        let pid: i32 = pid.parse().unwrap();
        d = Some((KillPid(pid), pid));
        line = p.line();
    }
    assert_eq!(line, "attached");
    (p, d)
}

fn release_both(fx: &Fx, generation: &str) {
    for h in [0, 1] {
        assert_eq!(
            request_release(&fx.seg(h), generation).unwrap(),
            ReleaseOutcome::Requested
        );
    }
}

/// A detached descendant of an attach whose leader was killed keeps the drain from completing past its
/// deadline; the deadline names the handshake's peer; once the descendant exits the holder drains and reclaims.
#[test]
fn a_surviving_descendant_blocks_the_drain() {
    let _turn = serial();
    let fx = Fx::new();
    let (mut h, generation) = holder(&fx, "fill", "-", 100);
    let (a, d) = attacher(&fx, &generation, 0b11, "keep");
    let leader = a.child.0.id();
    a.kill();
    let (desc, desc_pid) = d.unwrap();
    release_both(&fx, &generation);
    // new attachments stop at once: no advertisement, no socket
    for host in [0, 1] {
        assert_eq!(fx.advertised(host), None);
        assert!(!fx.seg(host).sock_path(&generation).exists());
    }
    let lines = h.until(&[
        &format!("deadline:0:{leader}"),
        &format!("deadline:1:{leader}"),
    ]);
    assert!(!lines.iter().any(|l| l.starts_with("drained")), "{lines:?}");
    std::thread::sleep(Duration::from_millis(300));
    assert!(h.quiet(), "drained while the descendant lives");
    assert!(!probe(&fx.seg(0).state_lock(), Mode::Exclusive));
    drop(desc);
    eventually("the descendant is gone", || !alive(desc_pid));
    h.until(&["reclaimed:0", "reclaimed:1", "done"]);
    h.exits_ok();
    assert_free_soon("state 0", &fx.seg(0).state_lock());
    assert_free_soon("users 1", &fx.seg(1).users_lock());
}

/// A holder killed at each of its steps with an attached descendant alive: a replacement waits for the users
/// and leaves the dead generation's files alone; once the descendant exits it reclaims them and is granted. Killed
/// at `Published` (before anyone could attach), a fill reclaims at once.
fn holder_death_during_drain(at: &str) {
    let _turn = serial();
    let fx = Fx::new();
    let (mut h, generation) = holder(&fx, "fill", at, 60_000);
    let (a, d) = attacher(&fx, &generation, 0b11, "keep");
    if at != "Answered" {
        let _ = request_release(&fx.seg(1), &generation);
    }
    h.killed();
    drop(a);
    let before = fx.seg_tree();
    let replace = segment_request(&format!("replace={generation}"));
    let e = fx
        .admit_seg(fill_scope(), &replace, Duration::from_millis(300))
        .unwrap_err();
    assert!(
        matches!(&e, AdmissionError::Timeout { waiting_for } if waiting_for.contains("segment users")),
        "{at}: {e}"
    );
    assert_eq!(fx.seg_tree(), before, "{at}");
    drop(d);
    let g = fx.admit_seg(fill_scope(), &replace, LIMIT).unwrap();
    assert_eq!((fx.advertised(0), fx.advertised(1)), (None, None), "{at}");
    assert!(!fx.seg(1).sock_path(&generation).exists());
    drop(g);
}

#[test]
fn holder_death_at_publication_does_not_block_replacement() {
    let _turn = serial();
    let fx = Fx::new();
    let (mut p, first) = spawn_with(&fx, "holder:fill:Published:100", &[]);
    assert_eq!(first, "ready");
    p.killed();
    assert!(fx.advertised(0).is_some(), "the stale advertisement");
    drop(
        fx.admit_seg(fill_scope(), &segment_request("fill2"), LIMIT)
            .unwrap(),
    );
    assert_eq!(fx.advertised(0), None);
}

/// After the holder's SIGKILL while serving, the stale advertisement is gone for an attach (which changes
/// nothing) and reclaimed by a fill.
#[test]
fn a_stale_advertisement_is_left_by_attach_and_reclaimed_by_fill() {
    let _turn = serial();
    let fx = Fx::new();
    let (h, generation) = holder(&fx, "fill", "-", 100);
    h.kill();
    let before = fx.seg_tree();
    let e = fx
        .admit_seg(
            attach_scope(0b11),
            &SegmentRequest::Attach {
                generation: generation.clone(),
            },
            LIMIT,
        )
        .unwrap_err();
    assert!(matches!(e, AdmissionError::SegmentGone { .. }), "{e}");
    assert_eq!(fx.seg_tree(), before);
    let g = fx
        .admit_seg(fill_scope(), &segment_request("fill2"), LIMIT)
        .unwrap();
    assert_eq!((fx.advertised(0), fx.advertised(1)), (None, None));
    assert!(!fx.seg(0).sock_path(&generation).exists());
    drop(g);
}

/// A holder that gives up its drain without the exclusive proof abandons (no reclaim) and exits; a fill still
/// waits for the users until the descendant exits.
#[test]
fn an_abandoned_drain_leaves_a_fill_waiting_for_the_users() {
    let _turn = serial();
    let fx = Fx::new();
    let (mut h, generation) = holder(&fx, "fill", "-", 50);
    let (a, d) = attacher(&fx, &generation, 0b11, "keep");
    a.kill();
    release_both(&fx, &generation);
    let lines = h.until_prefixes(&["deadline:0:", "deadline:1:"]);
    assert!(!lines.iter().any(|l| l.starts_with("drained")), "{lines:?}");
    h.send("stop");
    let lines = h.until(&["done"]);
    assert_eq!(
        lines.iter().filter(|l| l.starts_with("abandoned:")).count(),
        2,
        "{lines:?}"
    );
    h.exits_ok();
    let e = fx
        .admit_seg(
            fill_scope(),
            &segment_request("fill2"),
            Duration::from_millis(300),
        )
        .unwrap_err();
    assert!(
        matches!(&e, AdmissionError::Timeout { waiting_for } if waiting_for.contains("segment users")),
        "{e}"
    );
    drop(d);
    drop(
        fx.admit_seg(fill_scope(), &segment_request("fill2"), LIMIT)
            .unwrap(),
    );
}

/// An admitting process killed at every step of an attach and of a fill leaves nothing held and nothing live,
/// and the advertisement unchanged.
fn death_during_segment_admit((mode, shard): (&str, usize)) {
    let _turn = serial();
    let mut steps = admit_step_names();
    steps.extend(segment_admit_step_names());
    for step in steps.iter().skip(shard).step_by(4) {
        if (mode, step.as_str()) == ("attach", "SegmentTaken")
            || (mode, step.as_str()) == ("fill", "Attached")
        {
            continue;
        }
        let fx = Fx::new();
        let resident = (mode == "attach").then(|| holder(&fx, "fill", "-", 100));
        let generation = resident.as_ref().map_or("-".to_owned(), |(_, g)| g.clone());
        let ad = fs::read(fx.seg(0).ad_path()).ok();
        let (mut p, first) = spawn_with(&fx, &format!("segadmit:{mode}:{generation}:{step}"), &[]);
        assert_eq!(first, "ready");
        assert_eq!(p.line(), "at", "{mode} {step}");
        p.kill();
        for h in [0, 1] {
            assert_free_soon("gpu", &fx.gpu(h));
            assert_free_soon("users", &fx.seg(h).users_lock());
            if mode == "fill" {
                assert_free_soon("state", &fx.seg(h).state_lock());
            }
        }
        assert_free_soon("timed", &fx.state("timed.lock"));
        assert_free_soon("timed gate", &fx.state("timed.lock.gate"));
        assert_free_soon("queue mutex", &fx.path().join("admission/queue.lock"));
        eventually("no live ticket", || fx.live_tickets() == 0);
        if let Ok(entries) = fs::read_dir(fx.grants()) {
            for e in entries {
                let p = e.unwrap().path();
                if p.file_name().unwrap().len() == 32 {
                    assert_free_soon("record", &p);
                }
            }
        }
        assert_eq!(fs::read(fx.seg(0).ad_path()).ok(), ad, "{mode} {step}");
        // and the same request goes through now
        let req = match mode {
            "attach" => SegmentRequest::Attach {
                generation: generation.clone(),
            },
            _ => segment_request("fill"),
        };
        let sc = if mode == "attach" {
            attach_scope(0b11)
        } else {
            fill_scope()
        };
        drop(
            fx.admit_seg(sc, &req, LIMIT)
                .unwrap_or_else(|e| panic!("{mode} {step}: {e}")),
        );
        drop(resident);
    }
}

macro_rules! shards {
    ($case:ident; $($name:ident = $part:expr),+ $(,)?) => {
        $(#[test]
        fn $name() {
            $case($part);
        })+
    };
}

shards!(admit_against_end;
    admitting_against_a_concurrent_end_1 = 0..2,
    admitting_against_a_concurrent_end_2 = 2..5,
    admitting_against_a_concurrent_end_3 = 5..7,
    admitting_against_a_concurrent_end_4 = 7..10,
    admitting_against_a_concurrent_end_5 = 10..12,
    admitting_against_a_concurrent_end_6 = 12..15,
    admitting_against_a_concurrent_end_7 = 15..17,
    admitting_against_a_concurrent_end_8 = 17..20,
);

shards!(death_during_admit;
    death_during_admit_1 = 0,
    death_during_admit_2 = 1,
    death_during_admit_3 = 2,
);

shards!(holder_death_during_drain;
    holder_death_leaves_replacement_waiting_1 = "Answered",
    holder_death_leaves_replacement_waiting_2 = "AdRemoved",
    holder_death_leaves_replacement_waiting_3 = "ListenerClosed",
    holder_death_leaves_replacement_waiting_4 = "UsersBusy",
);

shards!(death_during_segment_admit;
    death_during_segment_attach_1 = ("attach", 0),
    death_during_segment_attach_2 = ("attach", 1),
    death_during_segment_attach_3 = ("attach", 2),
    death_during_segment_attach_4 = ("attach", 3),
);

shards!(death_during_segment_admit;
    death_during_segment_fill_1 = ("fill", 0),
    death_during_segment_fill_2 = ("fill", 1),
    death_during_segment_fill_3 = ("fill", 2),
    death_during_segment_fill_4 = ("fill", 3),
);

/// A detached descendant that kept only one descriptor of its grant (host 0's GPU lock, the timed lock, or the grant
/// record) while its launcher died: the drain finds no grant, but the end fails closed on the lock host
/// (`LocalBusy`, naming it), changing nothing, until the descendant exits; then the end succeeds.
#[test]
#[ignore = "check-long: fences a live descriptor or races replacement across independent processes"]
fn a_detached_holder_of_one_grant_descriptor_blocks_the_end_long() {
    let _turn = serial();
    for (timed, keep, what) in [
        ("none", "110", "host 0's GPU lock"),
        ("shared", "102", "the timed lock"),
        ("none", "100", "the grant record"),
    ] {
        let fx = Fx::new();
        let (mut p, first) = spawn_with(&fx, &format!("detacher:1:{timed}:only-{keep}"), &[]);
        assert_eq!(first, "ready");
        let line = p.line();
        let pid: i32 = line
            .strip_prefix("desc:")
            .unwrap_or_else(|| panic!("{line}"))
            .parse()
            .unwrap();
        let d = KillPid(pid);
        p.kill();
        eventually("only the descendant holds anything", || {
            fx.adm.epoch().lock().is_ok()
        });
        let journal = fs::read(fx.path().join("journal/journal")).unwrap();
        let e = end_epoch(
            &fx.adm,
            Instant::now() + Duration::from_millis(300),
            || false,
            vec![],
        )
        .unwrap_err();
        assert!(
            matches!(&e, leo_lock::EndError::LocalBusy(w) if w.contains(what)),
            "{what}: {e}"
        );
        assert_eq!(fx.adm.epoch().status(), Status::Committed, "{what}");
        assert_eq!(
            fs::read(fx.path().join("journal/journal")).unwrap(),
            journal
        );
        drop(d);
        // the descendant is gone once its descriptor is free
        let end = end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![]);
        assert!(end.is_ok(), "{what}: {end:?}");
        assert_eq!(fx.adm.epoch().status(), Status::NoEpoch, "{what}");
    }
}

/// A live part holder keeps the epoch from ending; a descendant that kept only the users locks of its grant makes the
/// end fail closed (`SegmentBusy`); the local-only `Epoch::lock().end()`
/// refuses the managed epoch (`NeedsFences`) and `recover()` only reports it committed, both changing nothing; with all
/// gone the fenced end succeeds.
#[test]
fn the_end_waits_for_segment_holders_and_users() {
    let _turn = serial();
    let fx = Fx::new();
    let (h, generation) = holder(&fx, "fill", "-", 100);
    let e = end_epoch(
        &fx.adm,
        Instant::now() + Duration::from_millis(300),
        || false,
        vec![],
    );
    assert!(e.is_err(), "ended under a part holder");
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    let (a, d) = attacher(&fx, &generation, 0b11, "only-142.143");
    a.kill();
    h.kill();
    // the descendant holds the users locks without the epoch lock
    eventually("only the descendant holds anything", || {
        fx.adm.epoch().lock().is_ok()
    });
    let e = end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![]).unwrap_err();
    assert!(matches!(e, leo_lock::EndError::SegmentBusy { .. }), "{e}");
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    // no bypass: the local-only end refuses a managed epoch, recovery only reports it, and neither changes anything
    let journal = fx.path().join("journal/journal");
    let before = fs::read(&journal).unwrap();
    let e = fx.adm.epoch().lock().unwrap().end().unwrap_err();
    assert!(matches!(e, EpochError::NeedsFences), "{e}");
    assert_eq!(
        fx.adm.epoch().lock().unwrap().recover().unwrap(),
        leo_lock::Recovered::Committed
    );
    assert_eq!(fs::read(&journal).unwrap(), before);
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    assert!(
        !probe(&fx.seg(0).users_lock(), Mode::Exclusive),
        "the descendant still holds"
    );
    drop(d);
    eventually("the users lock is free", || {
        probe(&fx.seg(0).users_lock(), Mode::Exclusive)
    });
    end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![]).unwrap();
    assert_eq!(fx.adm.epoch().status(), Status::NoEpoch);
    assert_eq!((fx.advertised(0), fx.advertised(1)), (None, None));
}

/// Jobs without a segment run beside a resident segment and beside one that drains; a fill waits for their
/// GPUs.
#[test]
fn jobs_without_a_segment_run_beside_one() {
    let _turn = serial();
    let fx = Fx::new();
    let (mut h, generation) = holder(&fx, "fill", "-", 60_000);
    let mut j0 = spawn(&fx, &admit_role(0b01, Timed::None));
    assert_eq!(j0.line(), "granted");
    let mut j1 = spawn(&fx, &admit_role(0b10, Timed::None));
    assert_eq!(j1.line(), "granted");
    for j in [&mut j0, &mut j1] {
        j.send("go");
        assert_eq!(j.line(), "released");
        j.exits_ok();
    }
    // an attach of host 0 (its grant holds host 0's GPU too)
    let (a, d) = attacher(&fx, &generation, 0b01, "keep");
    a.kill();
    release_both(&fx, &generation);
    // host 0 drains (the descendant holds its users lock): a host 1 job runs
    let mut j = spawn(&fx, &admit_role(0b10, Timed::None));
    assert_eq!(j.line(), "granted");
    j.send("go");
    assert_eq!(j.line(), "released");
    j.exits_ok();
    drop(d);
    h.until(&["reclaimed:0", "reclaimed:1", "done"]);
    h.exits_ok();
    // a fill waits for a job's GPU
    let mut j = spawn(&fx, &admit_role(0b01, Timed::None));
    assert_eq!(j.line(), "granted");
    let e = fx
        .admit_seg(
            fill_scope(),
            &segment_request("fill2"),
            Duration::from_millis(300),
        )
        .unwrap_err();
    assert!(matches!(e, AdmissionError::Timeout { .. }), "{e}");
    j.send("go");
    assert_eq!(j.line(), "released");
    j.exits_ok();
    drop(
        fx.admit_seg(fill_scope(), &segment_request("fill2"), LIMIT)
            .unwrap(),
    );
}

/// Two replacers of one generation: one fills, the other finds the new generation (`Replaced`); a late
/// release of the old generation reaches nothing.
#[test]
fn two_replacers_one_wins() {
    let _turn = serial();
    let fx = Fx::new();
    let (mut h, generation) = holder(&fx, "fill", "-", 60_000);
    let req = format!("holder:replace={generation}:-:60000");
    let (mut r1, first) = spawn_with(&fx, &req, &[]);
    assert_eq!(first, "ready");
    let (mut r2, first) = spawn_with(&fx, &req, &[]);
    assert_eq!(first, "ready");
    h.until(&["reclaimed:0", "reclaimed:1", "done"]);
    h.exits_ok();
    let (l1, l2) = (r1.line(), r2.line());
    let (mut winner, new) = match (l1.strip_prefix("resident:"), l2.strip_prefix("resident:")) {
        (Some(g), None) => {
            assert_eq!(l2, "refused:Replaced");
            r2.exits_ok();
            (r1, g.to_owned())
        }
        (None, Some(g)) => {
            assert_eq!(l1, "refused:Replaced");
            r1.exits_ok();
            (r2, g.to_owned())
        }
        other => panic!("{other:?}"),
    };
    assert_eq!(
        request_release(&fx.seg(0), &generation).unwrap(),
        ReleaseOutcome::NotResident
    );
    assert_eq!(fx.advertised(0), Some(new.clone()));
    assert!(winner.quiet());
    winner.send("stop");
    winner.until(&["dropped:0", "dropped:1", "done"]);
    winner.exits_ok();
}

/// An attach racing a replace of its generation ends whole: attached before the drain (the replacement waits
/// for it), or refused; never attached beside the new generation. Several rounds, each new generation replaced next.
#[test]
#[ignore = "check-long: fences a live descriptor or races replacement across independent processes"]
fn an_attach_racing_a_replace_ends_whole_long() {
    let _turn = serial();
    let fx = Fx::new();
    let (mut h, mut generation) = holder(&fx, "fill", "-", 60_000);
    let (mut attached, mut refused) = (0, 0);
    for _ in 0..6 {
        let (mut a, first) = spawn_with(&fx, &format!("attacher:{generation}:3:none"), &[]);
        assert_eq!(first, "ready");
        let (mut r, first) = spawn_with(&fx, &format!("holder:replace={generation}:-:60000"), &[]);
        assert_eq!(first, "ready");
        let line = a.line();
        if line == "attached" {
            attached += 1;
            // the old generation cannot finish draining while the attach holds it, so no replacement
            std::thread::sleep(Duration::from_millis(100));
            assert!(r.quiet(), "replaced under an attach");
            a.send("exit");
        } else {
            assert!(
                line == "refused:SegmentGone" || line == "refused:NoSegment",
                "{line}"
            );
            refused += 1;
        }
        a.exits_ok();
        let line = r.line();
        let new = line
            .strip_prefix("resident:")
            .unwrap_or_else(|| panic!("{line}"))
            .to_owned();
        h.until(&["reclaimed:0", "reclaimed:1", "done"]);
        h.exits_ok();
        (h, generation) = (r, new);
    }
    assert_eq!(attached + refused, 6);
    h.send("stop");
    h.until(&["dropped:0", "dropped:1", "done"]);
    h.exits_ok();
}

fn fill_scope() -> Scope {
    Scope {
        hosts: hosts(0b11),
        timed: Timed::Exclusive,
        shm: Shm::Fill,
    }
}

fn attach_scope(bits: u32) -> Scope {
    Scope {
        hosts: hosts(bits),
        timed: Timed::None,
        shm: Shm::Attach,
    }
}

/// `fill` (key [`KEY`]), `fill2` (key [`KEY2`]) or `replace=<generation>` (key [`KEY2`]).
fn segment_request(text: &str) -> SegmentRequest {
    match text {
        "fill" => SegmentRequest::Fill { key: KEY.into() },
        "fill2" => SegmentRequest::Fill { key: KEY2.into() },
        other => SegmentRequest::Replace {
            generation: other.strip_prefix("replace=").unwrap().to_owned(),
            key: KEY2.into(),
        },
    }
}

/// Waits, however long, until the parent says something or closes its end.
fn await_parent(sock: &UnixStream) {
    // refused once the parent's end is closed, when nothing is left to wait for
    let _ = sock.set_read_timeout(None);
    hear(sock);
}

/// A part holder's life after publishing: each part serves in its own thread until its release is requested, then
/// drains (`deadline:<host>:<pids>` once after `drain_ms`), and reclaims (`drained:<host>`, `reclaimed:<host>`); the
/// parent's `stop` abandons (`abandoned:<host>`) or, before a release, drops the part (`dropped:<host>`). Says `done`
/// when every part ended.
fn hold_parts(sock: &UnixStream, parts: Vec<(u32, ResidentPart)>, drain_ms: u64) {
    let stop = Arc::new(AtomicBool::new(false));
    let (s, st) = (sock.try_clone().unwrap(), stop.clone());
    std::thread::spawn(move || {
        s.set_read_timeout(None).unwrap();
        loop {
            let line = hear(&s);
            if line == "stop" || line.is_empty() {
                st.store(true, Ordering::SeqCst);
            }
            if line.is_empty() {
                return;
            }
        }
    });
    let threads: Vec<_> = parts
        .into_iter()
        .map(|(h, mut part)| {
            let (s, stop) = (sock.try_clone().unwrap(), stop.clone());
            std::thread::spawn(move || {
                let far = Instant::now() + Duration::from_secs(60);
                let end = part.serve(far, || stop.load(Ordering::SeqCst)).unwrap();
                if end != ServeEnd::Released {
                    drop(part);
                    return say(&s, &format!("dropped:{h}"));
                }
                let deadline = Instant::now() + Duration::from_millis(drain_ms);
                let ds = s.try_clone().unwrap();
                let r = part.drain(
                    deadline,
                    |pids| {
                        let pids: Vec<String> = pids.iter().map(u32::to_string).collect();
                        say(&ds, &format!("deadline:{h}:{}", pids.join(",")));
                    },
                    || stop.load(Ordering::SeqCst),
                );
                match r {
                    Ok(drained) => {
                        say(&s, &format!("drained:{h}"));
                        drained.reclaim().unwrap();
                        say(&s, &format!("reclaimed:{h}"));
                    }
                    Err(e) => say(&s, &format!("abandoned:{h}:{}", variant(&e))),
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    say(sock, "done");
}

/// Opens `path` read-only and makes it descriptor `target`, closing what was there.
fn dup_over(path: &Path, target: i32) {
    let f = fs::File::open(path).unwrap();
    // SAFETY: dup2 of a descriptor this process owns onto a number it chooses to replace.
    assert!(unsafe { libc::dup2(f.as_raw_fd(), target) } >= 0);
}

/// The child process of these tests (a no-op in a normal run); its descriptor 3 is a socket to the parent.
#[test]
fn child_admission() {
    let Some((role, root)) = CHILD.started_as() else {
        return;
    };
    if role == "desc" {
        // a detached descendant holding what it inherited, until it is killed (at most a minute)
        // SAFETY: closing descriptor numbers this process owns (the parent's socket, and the epoch lock when asked).
        unsafe { libc::close(3) };
        let desc = std::env::var("LEO_DESC").unwrap_or_default();

        // `only-<fd>.<fd>...`: keep only these of the grant's descriptors (100 up to the last segment number)
        if let Some(keep) = desc.strip_prefix("only-") {
            let keep: Vec<i32> = keep.split('.').map(|f| f.parse().unwrap()).collect();
            for fd in (100..=173).filter(|fd| !keep.contains(fd)) {
                // SAFETY: as above; a number not open is harmless.
                unsafe { libc::close(fd) };
            }
        }
        park();
    }
    let sock = parent_socket(Duration::from_secs(30));
    let adm = admission(&root);
    let parts: Vec<&str> = role.split(':').collect();
    match parts[0] {
        "admit" => {
            say(&sock, "ready");
            let sc = scope(parts[1].parse().unwrap(), parse_timed(parts[2]));
            let at = parts[3].to_owned();
            let deadline = Instant::now() + Duration::from_millis(parts[4].parse().unwrap());
            let mut hook_sock = sock.try_clone().unwrap();
            let r = adm.admit_hooked(
                sc,
                deadline,
                || false,
                false,
                |s| {
                    if s == at {
                        hook_sock.write_all(b"at\n").unwrap();
                        park();
                    }
                    ControlFlow::Continue(())
                },
            );
            match r {
                Ok(g) => {
                    say(&sock, "granted");
                    assert_eq!(hear(&sock), "go");
                    drop(g);
                    say(&sock, "released");
                }
                Err(e) => say(&sock, &format!("refused:{}", variant(&e))),
            }
        }
        "one-of" => {
            say(&sock, "ready");
            let cands: Vec<u32> = parts[1].split('.').map(|h| h.parse().unwrap()).collect();
            let at = parts[2].to_owned();
            let deadline = Instant::now() + Duration::from_millis(parts[3].parse().unwrap());
            let mut hook_sock = sock.try_clone().unwrap();
            let r = adm.admit_one_of_hooked(
                &cands,
                deadline,
                || false,
                false,
                vec![],
                |s| {
                    if s == at {
                        hook_sock.write_all(b"at\n").unwrap();
                        park();
                    }
                    ControlFlow::Continue(())
                },
            );
            match r {
                Ok(o) => {
                    let h = o.grant.scope().hosts.bits().trailing_zeros();
                    say(&sock, &format!("granted:{h}"));
                    assert_eq!(hear(&sock), "go");
                    drop(o);
                    say(&sock, "released");
                }
                Err(e) => say(&sock, &format!("refused:{}", variant(&e))),
            }
        }
        "launcher" => {
            say(&sock, "ready");
            let sc = scope(parts[1].parse().unwrap(), parse_timed(parts[2]));
            let g = adm.admit(sc, Instant::now() + LIMIT, || false).unwrap();
            let mut cmd = CHILD.command(&root, "keep", &[]);
            g.inherit_into(&mut cmd).unwrap();
            // outlives this process on purpose (the parent kills it by pid)
            #[allow(clippy::zombie_processes)]
            let _keeper = cmd
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .spawn()
                .unwrap();
            park();
        }
        "keep" => {
            let lease = std::env::var("LEO_LEASE").unwrap();
            say(&sock, &format!("keeper:{}:{lease}", std::process::id()));
            loop {
                let cmd = hear(&sock);
                let reply = match cmd.as_str() {
                    "verify" => match verify(&adm) {
                        Ok(a) => format!("ok:{}:{}", a.hosts.bits(), timed_name(a.timed)),
                        Err(e) => format!("err:{e:?}"),
                    },
                    "fds" => regular_fds(),
                    "admit" => match adm.admit(
                        scope(0b01, Timed::None),
                        Instant::now() + Duration::from_millis(100),
                        || false,
                    ) {
                        Ok(_) => "granted".to_owned(),
                        Err(e) => format!("refused:{}", variant(&e)),
                    },
                    "nested-check" => format!("nested:{:?}", nested(&adm, Nested::Check)),
                    c if c.starts_with("nested-gpu:") => {
                        let h = c.strip_prefix("nested-gpu:").unwrap().parse().unwrap();
                        format!("nested:{:?}", nested(&adm, Nested::GpuTest(h)))
                    }
                    "check" => {
                        let o = Command::new("perl")
                            .arg(repo_file("tools/timed-lock.pl"))
                            .arg(root.join("state/timed.lock"))
                            .env("PATH", "/usr/bin:/bin")
                            .args(["sh", "-c", "printf %s \"$LEO_TIMED_LOCK\""])
                            .output()
                            .unwrap();
                        format!(
                            "check:{}:{}:{}",
                            o.status.code().unwrap_or(-1),
                            String::from_utf8_lossy(&o.stdout),
                            String::from_utf8_lossy(&o.stderr).trim()
                        )
                    }
                    "forge-record" => {
                        dup_over(&root.join("admission/grants").join(&lease), 100);
                        match verify(&adm) {
                            Ok(_) => "ok".to_owned(),
                            Err(e) => format!("err:{e:?}"),
                        }
                    }
                    "forge-gpu" => {
                        dup_over(&root.join("state/gpu1.lock"), 111);
                        match verify(&adm) {
                            Ok(_) => "ok".to_owned(),
                            Err(e) => format!("err:{e:?}"),
                        }
                    }
                    other => panic!("unknown command {other}"),
                };
                say(&sock, &reply);
            }
        }
        "verify-bare" => {
            say(&sock, "ready");
            let r = match verify(&adm) {
                Ok(_) => "ok".to_owned(),
                Err(e) => format!("err:{e:?}"),
            };
            say(&sock, &r);
        }
        "forge-fresh" => {
            say(&sock, "ready");
            // fresh opens of what exists, numbered as a grant's descriptors would be
            dup_over(&root.join("journal/journal.lock"), 100);
            dup_over(&root.join("journal/journal.lock"), 101);
            dup_over(&root.join("state/gpu1.lock"), 111);
            let r = match verify(&adm) {
                Ok(_) => "ok".to_owned(),
                Err(e) => format!("err:{e:?}"),
            };
            say(&sock, &r);
        }
        "forge-stale" => {
            say(&sock, "ready");
            let r = forge_stale(&root, &adm);
            say(&sock, &r);
        }
        "race" => {
            say(&sock, "ready");
            assert_eq!(hear(&sock), "g");
            match adm.admit(scope(0b10, Timed::None), Instant::now() + LIMIT, || false) {
                Ok(g) => {
                    // holding the grant: the journal must read as committed
                    let status = adm.epoch().status();
                    let text = if status == Status::Committed {
                        "committed".to_owned()
                    } else {
                        format!("{status:?}")
                    };
                    drop(g);
                    say(&sock, &format!("granted:{text}"));
                }
                Err(e) => say(&sock, &format!("refused:{}", variant(&e))),
            }
        }
        "holder" => {
            // holder:<fill|replace=G>:<step to die at>:<drain ms>
            say(&sock, "ready");
            let g = match adm.admit_segment(
                fill_scope(),
                &segment_request(parts[1]),
                Instant::now() + LIMIT,
                || false,
            ) {
                Ok(g) => g,
                Err(e) => return say(&sock, &format!("refused:{}", variant(&e))),
            };
            let generation = g.generation().unwrap().to_owned();
            let at = parts[2].to_owned();
            let mut held: Vec<(u32, ResidentPart)> = g
                .into_residents()
                .unwrap()
                .into_iter()
                .map(|p| {
                    let h = p.host();
                    let at = at.clone();
                    // dies at its step on host 1 (on host 0 for `Published`, the first one)
                    let p = p.with_hook(move |s| {
                        if s == at && (h == 1 || s == "Published") {
                            // SAFETY: a signal to this process itself.
                            unsafe { libc::kill(libc::getpid(), libc::SIGKILL) };
                        }
                    });
                    (h, p)
                })
                .collect();
            for (_, p) in &mut held {
                p.publish().unwrap();
            }
            say(&sock, &format!("resident:{generation}"));
            hold_parts(&sock, held, parts[3].parse().unwrap());
        }
        "detacher" => {
            // detacher:<host bits>:<timed>:<desc>: a grant without a segment and a detached descendant that
            // inherited it (see the desc role), until the parent says
            say(&sock, "ready");
            let g = adm
                .admit(
                    scope(parts[1].parse().unwrap(), parse_timed(parts[2])),
                    Instant::now() + LIMIT,
                    || false,
                )
                .unwrap();
            let mut cmd = CHILD.command(&root, "desc", &[("LEO_DESC", parts[3])]);
            cmd.stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            g.inherit_into(&mut cmd).unwrap();
            // SAFETY: setsid is async-signal-safe; the closure allocates nothing.
            unsafe {
                cmd.pre_exec(|| {
                    libc::setsid();
                    Ok(())
                });
            }
            // outlives this process on purpose (the parent kills it by pid)
            #[allow(clippy::zombie_processes)]
            let child = cmd.spawn().unwrap();
            say(&sock, &format!("desc:{}", child.id()));
            await_parent(&sock);
            drop(g);
        }
        "attacher" => {
            // attacher:<G>:<host bits>:<none|keep|only-<fds>>
            say(&sock, "ready");
            let sc = Scope {
                hosts: hosts(parts[2].parse().unwrap()),
                timed: Timed::None,
                shm: Shm::Attach,
            };
            let req = SegmentRequest::Attach {
                generation: parts[1].to_owned(),
            };
            let g = match adm.admit_segment(sc, &req, Instant::now() + LIMIT, || false) {
                Ok(g) => g,
                Err(e) => return say(&sock, &format!("refused:{}", variant(&e))),
            };
            if parts[3] != "none" {
                let mut cmd = CHILD.command(&root, "desc", &[("LEO_DESC", parts[3])]);
                cmd.stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
                g.inherit_into(&mut cmd).unwrap();
                // SAFETY: setsid is async-signal-safe; the closure allocates nothing.
                unsafe {
                    cmd.pre_exec(|| {
                        libc::setsid();
                        Ok(())
                    });
                }
                // outlives this process on purpose (the parent kills it by pid)
                #[allow(clippy::zombie_processes)]
                let child = cmd.spawn().unwrap();
                say(&sock, &format!("desc:{}", child.id()));
            }
            say(&sock, "attached");
            await_parent(&sock);
            drop(g);
        }
        "segadmit" => {
            // segadmit:<attach|fill>:<G>:<step to park at>
            say(&sock, "ready");
            let (sc, req) = match parts[1] {
                "attach" => (
                    Scope {
                        hosts: hosts(0b11),
                        timed: Timed::None,
                        shm: Shm::Attach,
                    },
                    SegmentRequest::Attach {
                        generation: parts[2].to_owned(),
                    },
                ),
                _ => (fill_scope(), segment_request("fill")),
            };
            let at = parts[3].to_owned();
            let mut hook_sock = sock.try_clone().unwrap();
            let r = adm.admit_segment_hooked(
                sc,
                &req,
                Instant::now() + LIMIT,
                || false,
                false,
                |s| {
                    if s == at {
                        hook_sock.write_all(b"at\n").unwrap();
                        park();
                    }
                    ControlFlow::Continue(())
                },
            );
            match r {
                Ok(_) => say(&sock, "granted"),
                Err(e) => say(&sock, &format!("refused:{}", variant(&e))),
            }
        }
        other => panic!("unknown role {other}"),
    }
}

/// A forger: its own record naming another epoch, locked by it, with the real journal lock and GPU lock.
fn forge_stale(root: &Path, adm: &Admission) -> String {
    let journal_lock = root.join("journal/journal.lock");
    let gpu1 = root.join("state/gpu1.lock");
    let epoch_lease = LeaseFd::try_lock(&journal_lock, Mode::Shared)
        .unwrap()
        .expect("the journal lock is held exclusively");
    let gpu_lease = LeaseFd::try_lock(&gpu1, Mode::Exclusive)
        .unwrap()
        .expect("gpu 1 is held");
    let fake = id(88);
    fs::create_dir_all(root.join("admission/grants")).unwrap();
    let path = root.join("admission/grants").join(&fake);
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    // SAFETY: flock on the descriptor of a file this process just created.
    assert_eq!(
        unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
        0
    );
    let (rd, ri) = ident(&path);
    let (jd, ji) = ident(&journal_lock);
    let (gd, gi) = ident(&gpu1);
    let text = format!(
        "{{\"version\":1,\"grant_id\":\"{fake}\",\"epoch_id\":\"{}\",\"boot\":\"{BOOT}\",\"hosts\":2,\
         \"timed\":\"none\",\"lock_host\":1,\"record_dev\":{rd},\"record_ino\":{ri},\"locks\":[\
         {{\"role\":\"epoch\",\"path\":\"{}\",\"dev\":{jd},\"ino\":{ji},\"mode\":\"shared\"}},\
         {{\"role\":\"gpu\",\"host\":1,\"path\":\"{}\",\"dev\":{gd},\"ino\":{gi},\"mode\":\"exclusive\"}}]}}",
        id(2),
        journal_lock.display(),
        gpu1.display()
    );
    (&file).write_all(text.as_bytes()).unwrap();
    for (src, target) in [
        (file.as_raw_fd(), 100),
        (epoch_lease.as_raw_fd(), 101),
        (gpu_lease.as_raw_fd(), 111),
    ] {
        // SAFETY: dup2 of descriptors this process owns onto numbers it chooses.
        assert!(unsafe { libc::dup2(src, target) } >= 0);
    }
    // SAFETY: single-threaded child; the variable is read by `verify` below.
    unsafe { std::env::set_var("LEO_LEASE", &fake) };
    match verify(adm) {
        Ok(_) => "ok".to_owned(),
        Err(e) => format!("err:{e:?}"),
    }
}
