//! Remote leases against real processes, with a separate scratch root per simulated host: host-a (`a/`: its lease
//! directory and GPU lock) holds the anchors, `lease-exec` and the holders; host-b (`b/`: journal, admission,
//! timed and GPU locks) holds the brokers. Brokers reach anchors only over TCP on the loopback, through a cable
//! the parent relays and can cut (an ssh disconnect without any process dying); descriptors move only over
//! host-a's own Unix sockets. The parent synchronizes by messages, exit status, queue snapshots and lock probes,
//! never by sleeping; the only deadlines are those whose expiry is certain because the blocker is held. In their
//! own test binary, taking turns (`serial`).

#[allow(dead_code)]
mod common;

use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::ops::ControlFlow;
use std::os::macos::fs::MetadataExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{
    BOOT, ChildTest, KEY, KEY2, KillPid, LIMIT, OTHER_BOOT, Proc, alive, assert_free_soon, clear,
    epoch_roots, eventually, hear, id, ident, keep_inherited_descriptors_from_children,
    live_tickets, params, parent_socket, park, parse_fds, parse_timed, probe, regular_fds, say,
    serial, timed_name, variant, wait_status,
};

use leo_lock::{
    Admission, AdmissionRoots, AnchorId, AnchorLink, AnchorRoots, BootId, Capability, Epoch,
    EpochError, HostLock, HostSet, LeaseFd, Mode, Phase, ReleaseOutcome, ResidentPart, Scope,
    SegmentRequest, SegmentRoots, ServeEnd, Shm, Status, Timed, admit_step_names, claim_hooked,
    end_epoch, end_epoch_hooked, end_epoch_rebooted, read_advert, remote_step_names,
    request_release, serve_hooked, step_names, verify_remote,
};

const CHILD: ChildTest = ChildTest {
    name: "child_remote",
    role: "LEO_REMOTE_TEST_ROLE",
    root: "LEO_REMOTE_TEST_ROOT",
};
const MARK: &str = "LEO_REMOTE_TEST_MARK";
const HOST: &str = "LEO_REMOTE_TEST_HOST";

/// Host-b's admission: host 0 (host-a) remote, host 1 (host-b) the lock host.
fn admission(b: &Path) -> Admission {
    let epoch = epoch_roots(b);
    let state = b.join("state");
    let roots = AdmissionRoots::with_hosts(
        &epoch,
        &b.join("admission"),
        &state.join("timed.lock"),
        &[HostLock::Remote, HostLock::Local(state.join("gpu1.lock"))],
        1,
    )
    .unwrap();
    Admission::new(Epoch::new(epoch, BootId::parse(BOOT).unwrap()), roots)
}

/// Host-a's anchor roots, as host 0 (or the host `LEO_REMOTE_TEST_HOST` names, for a misconfigured anchor).
fn anchor_roots(a: &Path) -> AnchorRoots {
    let host = std::env::var(HOST).map_or(0, |h| h.parse().unwrap());
    AnchorRoots::new(host, &a.join("lease"), &a.join("gpu.lock")).unwrap()
}

#[derive(Clone, Copy)]
enum Host {
    A,
    B,
}

/// A short scratch root (in `/tmp`, so the claim sockets' paths fit) with `a/` and `b/`, and a committed epoch; the
/// epoch is ended on drop, and immutable entries are cleared.
struct Fx {
    dir: tempfile::TempDir,
    adm: Admission,
}

impl Fx {
    fn new() -> Fx {
        let dir = tempfile::Builder::new()
            .prefix("ll")
            .tempdir_in("/tmp")
            .unwrap();
        for d in [
            "a",
            "a/lease",
            "b",
            "b/journal",
            "b/private",
            "b/state",
            "b/admission",
        ] {
            fs::create_dir(dir.path().join(d)).unwrap();
        }
        let adm = admission(&dir.path().join("b"));
        let fx = Fx { dir, adm };
        fx.begin(1);
        fx
    }

    fn a(&self) -> PathBuf {
        self.dir.path().join("a")
    }

    fn b(&self) -> PathBuf {
        self.dir.path().join("b")
    }

    fn root(&self, host: Host) -> PathBuf {
        match host {
            Host::A => self.a(),
            Host::B => self.b(),
        }
    }

    /// Begins a managed epoch bound to these roots and to host-a's anchor as it identifies itself over a link (as a
    /// front end would collect it over ssh before begin).
    fn begin(&self, n: u32) {
        let (mut anchor, port) = anchor(self, "-");
        let stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let measured = AnchorLink::new(0, Box::new(stream)).identify().unwrap();
        anchor.served();
        let topology = self.adm.roots().topology(vec![measured]).unwrap();
        let mut locked = loop {
            match self.adm.epoch().lock() {
                Ok(l) => break l,
                Err(EpochError::Busy) => std::thread::sleep(Duration::from_millis(5)),
                Err(e) => panic!("{e}"),
            }
        };
        locked.begin_managed(params(n), &topology).unwrap();
    }

    fn gpu_a(&self) -> PathBuf {
        self.a().join("gpu.lock")
    }

    fn gpu_b(&self) -> PathBuf {
        self.b().join("state/gpu1.lock")
    }

    fn lease_lock(&self) -> PathBuf {
        self.a().join("lease/lease.lock")
    }

    fn state(&self, name: &str) -> PathBuf {
        self.b().join("state").join(name)
    }

    fn status(&self) -> Status {
        self.adm.epoch().status()
    }

    fn live_tickets(&self) -> usize {
        live_tickets(&self.adm)
    }

    /// Records and sockets left in host-a's lease directory.
    fn remote_debris(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for d in ["grants", "sock"] {
            if let Ok(entries) = fs::read_dir(self.a().join("lease").join(d)) {
                out.extend(entries.map(|e| e.unwrap().path()));
            }
        }
        out
    }

    /// Ends the epoch through a fence on host-a, waiting at most `within`.
    fn try_end(&self, within: Duration) -> Result<(), String> {
        let (mut fence, port) = anchor(self, "-");
        let stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let link = AnchorLink::new(0, Box::new(stream));
        let r = end_epoch(&self.adm, Instant::now() + within, || false, vec![link]);
        assert!(fence.line().starts_with("served:"));
        fence.exits_ok();
        r.map(|_| ()).map_err(|e| e.to_string())
    }

    fn end(&self) {
        self.try_end(LIMIT).unwrap();
        assert_eq!(self.status(), Status::NoEpoch);
    }
}

impl Drop for Fx {
    fn drop(&mut self) {
        // the fenced end, the only one of a managed epoch: a test that leaves a holder behind fails here
        if !std::thread::panicking() && self.status() != Status::NoEpoch {
            self.end();
        }
        let _ = clear(self.dir.path(), &mut Vec::new());
    }
}

/// The identities of every regular file under `root`.
fn files_under(root: &Path) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut todo = vec![root.to_owned()];
    while let Some(p) = todo.pop() {
        let Ok(md) = fs::symlink_metadata(&p) else {
            continue;
        };
        if md.is_dir() {
            todo.extend(fs::read_dir(&p).unwrap().map(|e| e.unwrap().path()));
        } else if md.is_file() {
            out.push((md.st_dev(), md.st_ino()));
        }
    }
    out
}

impl Proc {
    /// Reads until the step note `name`.
    fn step(&mut self, name: &str) {
        while !self.steps.iter().any(|s| s == name) {
            let mut line = String::new();
            assert!(self.sock.read_line(&mut line).unwrap() > 0, "closed");
            let line = line.trim();
            let s = line
                .strip_prefix("step:")
                .unwrap_or_else(|| panic!("{line}"));
            self.steps.push(s.to_owned());
        }
    }

    fn ask(&mut self, text: &str) -> String {
        self.send(text);
        self.line()
    }

    fn exit_code(&mut self) -> Option<i32> {
        wait_status(&mut self.child.0).code()
    }

    /// An anchor's end: its `served` line, and its exit.
    fn served(&mut self) -> String {
        let line = self.line();
        assert!(line.starts_with("served:"), "{line}");
        self.exits_ok();
        line
    }
}

/// A child running `role` on `host`'s root with the variables `extra` and `stdin` on its standard input, and its
/// first line.
fn spawn_role(
    fx: &Fx,
    host: Host,
    role: &str,
    extra: &[(&str, &str)],
    stdin: Option<&str>,
) -> (Proc, String) {
    keep_inherited_descriptors_from_children();
    let err = fx.dir.path().join("child.err");
    CHILD.spawn(&fx.root(host), role, extra, stdin, &err)
}

/// An anchor process on host-a, parking at step `park` (`-`: none), and the port it listens on.
fn anchor(fx: &Fx, park: &str) -> (Proc, u16) {
    anchor_with(fx, park, &[])
}

fn anchor_with(fx: &Fx, park: &str, extra: &[(&str, &str)]) -> (Proc, u16) {
    let (p, first) = spawn_role(fx, Host::A, &format!("anchor:{park}"), extra, None);
    let port = first
        .strip_prefix("port:")
        .unwrap_or_else(|| panic!("{first}"))
        .parse()
        .unwrap();
    (p, port)
}

/// A TCP relay between a broker and an anchor, in this process: it can be cut (both ends see the link end, no
/// process dies), or hold the anchor's end open when the broker's ends (a half-open connection).
struct Cable {
    port: u16,
    socks: Arc<Mutex<Vec<TcpStream>>>,
    hold: Arc<AtomicBool>,
}

impl Cable {
    fn to(target: u16) -> Cable {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let socks = Arc::new(Mutex::new(Vec::new()));
        let hold = Arc::new(AtomicBool::new(false));
        let (s, h) = (socks.clone(), hold.clone());
        std::thread::spawn(move || {
            let Ok((near, _)) = listener.accept() else {
                return;
            };
            let far = TcpStream::connect(("127.0.0.1", target)).unwrap();
            s.lock()
                .unwrap()
                .extend([near.try_clone().unwrap(), far.try_clone().unwrap()]);
            relay(near.try_clone().unwrap(), far.try_clone().unwrap(), Some(h));
            relay(far, near, None);
        });
        Cable { port, socks, hold }
    }

    fn cut(&self) {
        let socks = self.socks.lock().unwrap();
        assert_eq!(socks.len(), 2, "the cable was never connected");
        for s in socks.iter() {
            let _ = s.shutdown(Shutdown::Both);
        }
    }

    fn hold_open(&self) {
        self.hold.store(true, Ordering::SeqCst);
    }
}

fn relay(mut from: TcpStream, mut to: TcpStream, hold: Option<Arc<AtomicBool>>) {
    std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        loop {
            match from.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if to.write_all(&buf[..n]).is_err() {
                        break;
                    }
                }
            }
        }
        if !hold.is_some_and(|h| h.load(Ordering::SeqCst)) {
            let _ = to.shutdown(Shutdown::Write);
        }
    });
}

/// A broker on host-b: `bits` hosts, `timed`, stopping at hook step `at` (`-` for none), giving up after
/// `deadline_ms`, its link to host-a through `cable`.
fn broker(
    fx: &Fx,
    bits: u32,
    timed: Timed,
    at: &str,
    deadline_ms: u64,
    cable: Option<&Cable>,
) -> Proc {
    let port = cable.map_or("-".to_owned(), |c| c.port.to_string());
    let role = format!(
        "broker:{bits}:{}:{at}:{deadline_ms}:{port}",
        timed_name(timed)
    );
    let (p, first) = spawn_role(fx, Host::B, &role, &[], None);
    assert_eq!(first, "ready");
    p
}

/// A remote lease: its anchor (parking at `park`), its cable and its broker.
struct Lease {
    anchor: Proc,
    cable: Cable,
    broker: Proc,
    id: String,
}

fn lease_with(fx: &Fx, bits: u32, timed: Timed, park: &str) -> Lease {
    let (anchor, port) = anchor(fx, park);
    let cable = Cable::to(port);
    let mut broker = broker(fx, bits, timed, "-", 20_000, Some(&cable));
    let line = broker.line();
    let id = line
        .strip_prefix("granted:")
        .unwrap_or_else(|| panic!("{line}"))
        .to_owned();
    Lease {
        anchor,
        cable,
        broker,
        id,
    }
}

fn lease(fx: &Fx, bits: u32) -> Lease {
    lease_with(fx, bits, Timed::None, "-")
}

impl Lease {
    /// A new offer on host-a: its token id and the capability line.
    fn offer(&mut self, ms: u64) -> (u64, String) {
        let line = self.broker.ask(&format!("offer:{ms}"));
        let mut parts = line.splitn(3, ':');
        assert_eq!(parts.next(), Some("offer"), "{line}");
        let token: u64 = parts.next().unwrap().parse().unwrap();
        (token, parts.next().unwrap().to_owned())
    }

    fn wait(&mut self, token: u64) -> String {
        self.broker
            .ask(&format!("wait:{token}:{}", LIMIT.as_millis()))
    }

    /// The broker drops the grant and exits.
    fn drop_grant(&mut self) {
        assert_eq!(self.broker.ask("drop"), "released");
        self.broker.exits_ok();
    }

    /// The grant ends, and the anchor with it.
    fn release(mut self) {
        self.drop_grant();
        self.anchor.served();
    }
}

/// A `lease-exec` on host-a given `cap`, parking at `park`; its first line read.
fn lease_exec(fx: &Fx, cap: &str, park: &str, mark: &str) -> Proc {
    let (p, first) = spawn_role(
        fx,
        Host::A,
        &format!("lease-exec:{park}"),
        &[(MARK, mark)],
        Some(&format!("{cap}\n")),
    );
    assert_eq!(first, "ready");
    p
}

/// A `lease-exec` that claims and runs the holder; the holder answers on the same socket.
fn holder(fx: &Fx, cap: &str, mark: &str) -> Proc {
    let mut p = lease_exec(fx, cap, "-", mark);
    assert_eq!(p.line(), "claimed");
    let line = p.line();
    assert!(line.starts_with("holder:"), "{line}");
    p
}

/// A `lease-exec` that must be refused: its reason, exit code 75 and no command run.
fn refused_claim(fx: &Fx, cap: &str, mark: &str) -> String {
    let mut p = lease_exec(fx, cap, "-", mark);
    let line = p.line();
    assert_eq!(p.exit_code(), Some(75), "{line}");
    assert!(!ran(fx, mark), "{mark}: the command ran");
    line
}

fn ran(fx: &Fx, mark: &str) -> bool {
    fx.a().join(format!("ran.{mark}")).exists()
}

fn with_host(cap: &str, f: impl FnOnce(&mut Capability)) -> String {
    let mut c = Capability::parse(cap).unwrap();
    f(&mut c);
    c.to_line().trim_end().to_owned()
}

/// A host-a lease is offered, claimed and acknowledged: the holder has host-a's record, lease lock and GPU lock at
/// 100, 101 and 110, proves them, and holds no file of host-b. The same token again is refused and runs nothing.
#[test]
fn a_remote_lease_is_claimed_once() {
    let _turn = serial();
    let fx = Fx::new();
    let mut l = lease(&fx, 0b01);
    let (token, cap) = l.offer(LIMIT.as_millis() as u64);
    let mut h = holder(&fx, &cap, "one");
    assert!(ran(&fx, "one"));
    assert_eq!(l.wait(token), "handoff:Acked");
    let reply = h.ask("fds");
    let fds = parse_fds(&reply);
    let at = |n: i32| fds.iter().find(|(f, _)| *f == n).map(|(_, i)| *i);
    assert_eq!(
        at(100),
        Some(ident(&fx.a().join("lease/grants").join(&l.id)))
    );
    assert_eq!(at(101), Some(ident(&fx.lease_lock())));
    assert_eq!(at(110), Some(ident(&fx.gpu_a())));
    let b_files = files_under(&fx.b());
    assert!(fds.iter().all(|(_, i)| !b_files.contains(i)), "{fds:?}");
    assert_eq!(h.ask("verify"), format!("ok:{}:{}:0", l.id, id(1)));
    // replay
    assert_eq!(refused_claim(&fx, &cap, "two"), "refused:NoOffer");
    assert!(!probe(&fx.gpu_a(), Mode::Exclusive));
    assert!(h.ask("verify").starts_with("ok:"));
    h.send("exit");
    h.exits_ok();
    l.release();
    assert_free_soon("gpu a", &fx.gpu_a());
}

/// An anchor of another host refuses the broker; a capability naming another host or lease is refused and leaves
/// the real offer claimable.
#[test]
fn wrong_hosts_are_refused() {
    let _turn = serial();
    let fx = Fx::new();
    let (mut a, port) = anchor_with(&fx, "-", &[(HOST, "1")]);
    let cable = Cable::to(port);
    let mut b = broker(&fx, 0b01, Timed::None, "-", 20_000, Some(&cable));
    let line = b.line();
    assert!(
        line.starts_with("refused:Remote") && line.contains("WrongHost"),
        "{line}"
    );
    b.exits_ok();
    assert!(a.served().contains("WrongHost"));
    assert_eq!(fx.live_tickets(), 0);
    let mut l = lease(&fx, 0b01);
    let (token, cap) = l.offer(LIMIT.as_millis() as u64);
    let other_host = with_host(&cap, |c| c.host = 1);
    assert_eq!(refused_claim(&fx, &other_host, "h"), "refused:Refused");
    let other_lease = with_host(&cap, |c| c.lease = id(99));
    assert_eq!(refused_claim(&fx, &other_lease, "l"), "refused:NoOffer");
    let mut h = holder(&fx, &cap, "real");
    assert_eq!(l.wait(token), "handoff:Acked");
    h.send("exit");
    h.exits_ok();
    l.release();
}

/// `lease-exec` started late runs nothing: after the offer expired, after the grant ended, after the epoch ended.
#[test]
fn late_starts_are_refused() {
    let _turn = serial();
    let fx = Fx::new();
    let mut l = lease(&fx, 0b01);
    let (token, expired) = l.offer(0);
    assert_eq!(l.wait(token), "handoff:Expired");
    assert_eq!(refused_claim(&fx, &expired, "expired"), "refused:NoOffer");
    let (_, after_grant) = l.offer(LIMIT.as_millis() as u64);
    l.release();
    assert_eq!(refused_claim(&fx, &after_grant, "grant"), "refused:NoOffer");
    assert_free_soon("gpu a", &fx.gpu_a());
    let mut l = lease(&fx, 0b01);
    let (_, after_end) = l.offer(LIMIT.as_millis() as u64);
    l.release();
    fx.end();
    assert_eq!(refused_claim(&fx, &after_end, "end"), "refused:NoOffer");
    assert_free_soon("gpu a", &fx.gpu_a());
    assert!(fx.remote_debris().is_empty());
}

/// A both-host request never holds part of its locks between tries: with host-a busy, host-b's GPU and the timed lock
/// stay free; with host-b busy, host-a's GPU is never taken.
#[test]
fn partial_grants_hold_nothing() {
    let _turn = serial();
    let fx = Fx::new();
    let busy_a = LeaseFd::try_lock(&fx.gpu_a(), Mode::Exclusive)
        .unwrap()
        .unwrap();
    let mut l1 = {
        let (anchor, port) = anchor(&fx, "-");
        let cable = Cable::to(port);
        let broker = broker(&fx, 0b11, Timed::Exclusive, "-", 20_000, Some(&cable));
        (anchor, cable, broker)
    };
    eventually("the waiter holds the timed gate", || {
        !probe(&fx.state("timed.lock.gate"), Mode::Shared)
    });
    assert_free_soon("gpu b between tries", &fx.gpu_b());
    assert_free_soon("timed between tries", &fx.state("timed.lock"));
    assert!(l1.2.quiet());
    drop(busy_a);
    assert!(l1.2.line().starts_with("granted:"));
    assert_eq!(l1.2.ask("drop"), "released");
    l1.2.exits_ok();
    l1.0.served();
    // host-b busy: the remote try is skipped
    let busy_b = LeaseFd::try_lock(&fx.gpu_b(), Mode::Exclusive)
        .unwrap()
        .unwrap();
    let (mut a, port) = anchor(&fx, "-");
    let cable = Cable::to(port);
    let mut b = broker(&fx, 0b11, Timed::Exclusive, "-", 20_000, Some(&cable));
    eventually("the waiter holds the timed gate", || {
        !probe(&fx.state("timed.lock.gate"), Mode::Shared)
    });
    assert!(probe(&fx.gpu_a(), Mode::Exclusive));
    drop(busy_b);
    assert!(b.line().starts_with("granted:"));
    a.step("Granted");
    assert_eq!(
        a.steps.iter().filter(|s| *s == "Taken").count(),
        1,
        "{:?}",
        a.steps
    );
    assert_eq!(b.ask("drop"), "released");
    b.exits_ok();
    a.served();
}

/// A broker killed at any step of a both-host admission leaves nothing held on either host, and nothing queued.
#[test]
fn a_broker_death_at_any_step_leaves_nothing_behind() {
    let _turn = serial();
    let fx = Fx::new();
    let mut steps = admit_step_names();
    steps.extend(remote_step_names());
    assert_eq!(steps.len(), 7);
    for step in steps {
        let (mut a, port) = anchor(&fx, "-");
        let cable = Cable::to(port);
        let mut b = broker(&fx, 0b11, Timed::Exclusive, &step, 20_000, Some(&cable));
        assert_eq!(b.line(), format!("at:{step}"));
        b.kill();
        a.served();
        assert_free_soon("gpu a", &fx.gpu_a());
        assert_free_soon("lease lock", &fx.lease_lock());
        assert_free_soon("gpu b", &fx.gpu_b());
        assert_free_soon("timed", &fx.state("timed.lock"));
        assert_free_soon("timed gate", &fx.state("timed.lock.gate"));
        assert_free_soon("queue mutex", &fx.b().join("admission/queue.lock"));
        assert_free_soon("drain gate", &fx.b().join("journal/journal.gate"));
        eventually("no live ticket", || fx.live_tickets() == 0);
        assert!(
            fx.remote_debris().is_empty(),
            "{step}: {:?}",
            fx.remote_debris()
        );
        if let Ok(entries) = fs::read_dir(fx.b().join("admission/grants")) {
            for e in entries {
                assert_free_soon("record", &e.unwrap().path());
            }
        }
    }
    lease_with(&fx, 0b11, Timed::Exclusive, "-").release();
}

/// A cancelled offer cannot be claimed; a request that times out while waiting for host-b ends its anchor on host-a,
/// lease lock included (it never took host-a's GPU: remote tries come after the local locks).
#[test]
fn cancellation_releases() {
    let _turn = serial();
    let fx = Fx::new();
    let mut l = lease(&fx, 0b01);
    let (token, cap) = l.offer(LIMIT.as_millis() as u64);
    assert_eq!(
        l.broker.ask(&format!("cancel:{token}")),
        "handoff:Cancelled"
    );
    assert_eq!(refused_claim(&fx, &cap, "cancelled"), "refused:NoOffer");
    l.release();
    let busy_b = LeaseFd::try_lock(&fx.gpu_b(), Mode::Exclusive)
        .unwrap()
        .unwrap();
    let (mut a, port) = anchor(&fx, "-");
    let cable = Cable::to(port);
    let mut b = broker(&fx, 0b11, Timed::None, "-", 300, Some(&cable));
    assert!(b.line().starts_with("refused:Timeout"));
    b.exits_ok();
    a.served();
    assert_free_soon("gpu a", &fx.gpu_a());
    assert_free_soon("lease lock", &fx.lease_lock());
    assert_eq!(fx.live_tickets(), 0);
    drop(busy_b);
}

/// The broker's death after the acknowledgement does not release host-a: a new host-a request waits on the anchor's
/// busy GPU until the holder exits.
#[test]
fn a_dead_broker_does_not_release_a_claimed_lease() {
    let _turn = serial();
    let fx = Fx::new();
    let mut l = lease(&fx, 0b01);
    let (token, cap) = l.offer(LIMIT.as_millis() as u64);
    let mut h = holder(&fx, &cap, "h");
    assert_eq!(l.wait(token), "handoff:Acked");
    l.broker.kill();
    l.anchor.served();
    assert!(!probe(&fx.gpu_a(), Mode::Exclusive));
    assert!(h.ask("verify").starts_with("ok:"));
    let (mut a2, port) = anchor(&fx, "-");
    let cable = Cable::to(port);
    let mut b2 = broker(&fx, 0b01, Timed::None, "-", 20_000, Some(&cable));
    eventually("the second request is queued", || fx.live_tickets() == 1);
    assert!(b2.quiet(), "granted while the holder lives");
    h.send("exit");
    h.exits_ok();
    assert!(b2.line().starts_with("granted:"));
    assert_eq!(b2.ask("drop"), "released");
    b2.exits_ok();
    a2.served();
}

/// An anchor that dies: before its try's reply the request fails holding nothing; with an offer pending no claim
/// succeeds (the socket and record it leaves are swept by the next end's fence); after a claim the holder keeps the
/// lease and the broker knows nothing more.
#[test]
fn anchor_death() {
    let _turn = serial();
    let fx = Fx::new();
    let (mut a, port) = anchor(&fx, "Hello");
    let cable = Cable::to(port);
    let mut b = broker(&fx, 0b11, Timed::Exclusive, "-", 20_000, Some(&cable));
    assert_eq!(a.line(), "at:Hello");
    a.kill();
    assert!(b.line().starts_with("refused:Remote"));
    b.exits_ok();
    assert_free_soon("gpu b", &fx.gpu_b());
    assert_free_soon("timed", &fx.state("timed.lock"));
    assert_eq!(fx.live_tickets(), 0);
    // with an offer pending
    let mut l = lease_with(&fx, 0b01, Timed::None, "Offered");
    let (token, cap) = l.offer(LIMIT.as_millis() as u64);
    assert_eq!(l.anchor.line(), "at:Offered");
    let Lease {
        anchor, mut broker, ..
    } = l;
    anchor.kill();
    assert_eq!(refused_claim(&fx, &cap, "pending"), "refused:NoOffer");
    assert_free_soon("gpu a", &fx.gpu_a());
    assert!(
        broker
            .ask(&format!("wait:{token}:1000"))
            .starts_with("handoff:Unknown")
    );
    assert_eq!(broker.ask("drop"), "released");
    broker.exits_ok();
    assert_eq!(
        fx.remote_debris().len(),
        2,
        "the dead anchor's socket and record"
    );
    // a new lease works beside the debris, and the end's fence sweeps it
    lease(&fx, 0b01).release();
    fx.end();
    assert!(fx.remote_debris().is_empty());
    fx.begin(2);
    // after a claim
    let mut l = lease(&fx, 0b01);
    let (token, cap) = l.offer(LIMIT.as_millis() as u64);
    let mut h = holder(&fx, &cap, "after");
    assert_eq!(l.wait(token), "handoff:Acked");
    let Lease {
        anchor, mut broker, ..
    } = l;
    anchor.kill();
    assert!(!probe(&fx.gpu_a(), Mode::Exclusive));
    assert!(h.ask("verify").starts_with("ok:"));
    assert!(broker.ask("offer:1000").starts_with("offer-err:"));
    assert!(broker.ask("wait:2:1000").starts_with("handoff:Unknown"));
    h.send("exit");
    h.exits_ok();
    assert_eq!(broker.ask("drop"), "released");
    broker.exits_ok();
}

/// Disconnects before the acknowledgement: a cut link ends the anchor and its offers; a claimant killed after it
/// got the descriptors, or one whose anchor dies after sending them, never runs the command, and the broker's
/// outcome is unknown.
#[test]
fn disconnects_before_the_acknowledgement() {
    let _turn = serial();
    let fx = Fx::new();
    let mut l = lease(&fx, 0b01);
    let (token, cap) = l.offer(LIMIT.as_millis() as u64);
    l.cable.cut();
    l.anchor.served();
    assert!(l.wait(token).starts_with("handoff:Unknown"));
    assert_eq!(refused_claim(&fx, &cap, "cut"), "refused:NoOffer");
    l.drop_grant();
    // the claimant dies holding the descriptors, before its acknowledgement
    let mut l = lease(&fx, 0b01);
    let (token, cap) = l.offer(LIMIT.as_millis() as u64);
    let mut p = lease_exec(&fx, &cap, "FdsReceived", "fds");
    assert_eq!(p.line(), "at:FdsReceived");
    p.kill();
    assert!(l.wait(token).starts_with("handoff:Unknown"));
    assert!(!ran(&fx, "fds"));
    l.release();
    // the anchor dies after sending them
    let mut l = lease_with(&fx, 0b01, Timed::None, "FdsSent");
    let (token, cap) = l.offer(LIMIT.as_millis() as u64);
    let mut p = lease_exec(&fx, &cap, "-", "sent");
    assert_eq!(l.anchor.line(), "at:FdsSent");
    let Lease {
        anchor, mut broker, ..
    } = l;
    anchor.kill();
    assert_eq!(p.line(), "refused:NoGo");
    assert_eq!(p.exit_code(), Some(75));
    assert!(!ran(&fx, "sent"));
    assert!(
        broker
            .ask(&format!("wait:{token}:1000"))
            .starts_with("handoff:Unknown")
    );
    assert_eq!(broker.ask("drop"), "released");
    broker.exits_ok();
    assert_free_soon("gpu a", &fx.gpu_a());
}

/// A link cut after the claimant acknowledged: the holder runs and keeps the lease, the anchor ends, and the broker's
/// outcome is unknown, not released.
#[test]
fn a_disconnect_after_the_acknowledgement_is_not_a_release() {
    let _turn = serial();
    let fx = Fx::new();
    let mut l = lease_with(&fx, 0b01, Timed::None, "Acked");
    let (token, cap) = l.offer(LIMIT.as_millis() as u64);
    let mut p = lease_exec(&fx, &cap, "-", "acked");
    assert_eq!(l.anchor.line(), "at:Acked");
    l.cable.cut();
    l.anchor.send("go");
    assert_eq!(p.line(), "claimed");
    assert!(p.line().starts_with("holder:"));
    l.anchor.served();
    assert!(l.wait(token).starts_with("handoff:Unknown"));
    assert!(!probe(&fx.gpu_a(), Mode::Exclusive));
    assert!(p.ask("verify").starts_with("ok:"));
    l.drop_grant();
    assert!(
        !probe(&fx.gpu_a(), Mode::Exclusive),
        "the grant's end released the holder"
    );
    p.send("exit");
    p.exits_ok();
    assert_free_soon("gpu a", &fx.gpu_a());
}

/// The end fails closed while a holder lives after its broker, and while only its detached descendant does; once
/// they are gone it ends.
#[test]
fn the_end_waits_for_remote_holders_and_descendants() {
    let _turn = serial();
    let fx = Fx::new();
    let mut l = lease(&fx, 0b01);
    let (_, cap) = l.offer(LIMIT.as_millis() as u64);
    let mut h = holder(&fx, &cap, "h");
    l.release();
    let busy = Duration::from_millis(300);
    assert!(fx.try_end(busy).unwrap_err().contains("lease lock"));
    assert_eq!(fx.status(), Status::Committed);
    let line = h.ask("fork");
    let pid: i32 = line.strip_prefix("child:").unwrap().parse().unwrap();
    let grandchild = KillPid(pid);
    h.send("exit");
    h.exits_ok();
    assert!(fx.try_end(busy).is_err());
    assert_eq!(fx.status(), Status::Committed);
    assert!(
        !probe(&fx.gpu_a(), Mode::Exclusive),
        "the descendant holds the GPU"
    );
    drop(grandchild);
    eventually("the descendant is gone", || !alive(pid));
    fx.end();
}

/// The end fails closed while an anchor lives with an offer pending (its broker gone, the connection half open), and
/// while descriptors are in flight to a claimant that has not received them; once they are gone it ends.
#[test]
fn the_end_waits_for_pending_handoffs() {
    let _turn = serial();
    let fx = Fx::new();
    let busy = Duration::from_millis(300);
    let mut l = lease(&fx, 0b01);
    let _ = l.offer(LIMIT.as_millis() as u64);
    l.cable.hold_open();
    l.broker.kill();
    assert!(fx.try_end(busy).is_err());
    assert_eq!(fx.status(), Status::Committed);
    l.anchor.step("Offered");
    assert!(l.anchor.quiet(), "the anchor ended without its link's end");
    l.cable.cut();
    l.anchor.served();
    fx.end();
}

#[test]
#[ignore = "check-long: holds an in-flight descriptor across independent remote processes"]
fn the_end_waits_for_descriptors_in_flight_long() {
    let _turn = serial();
    let fx = Fx::new();
    let busy = Duration::from_millis(300);
    // descriptors in flight
    let mut l = lease(&fx, 0b01);
    let (_, cap) = l.offer(LIMIT.as_millis() as u64);
    let mut p = lease_exec(&fx, &cap, "ClaimSent", "flight");
    assert_eq!(p.line(), "at:ClaimSent");
    l.anchor.step("FdsSent");
    l.release();
    assert!(fx.try_end(busy).is_err());
    assert_eq!(fx.status(), Status::Committed);
    p.kill();
    fx.end();
    assert!(!ran(&fx, "flight"));
}

/// Without a fence, or with its link cut before it answers, the end fails closed; meanwhile new requests are turned
/// away.
#[test]
fn the_end_fails_closed_on_an_unreachable_fence() {
    let _turn = serial();
    let fx = Fx::new();
    let e = end_epoch(&fx.adm, Instant::now() + LIMIT, || false, Vec::new()).unwrap_err();
    assert!(e.to_string().contains("no fence"), "{e}");
    assert_eq!(fx.status(), Status::Committed);
    let mut l = lease(&fx, 0b01);
    let (_, cap) = l.offer(LIMIT.as_millis() as u64);
    let mut h = holder(&fx, &cap, "h");
    l.release();
    let (mut fence, port) = anchor(&fx, "-");
    let cable = Cable::to(port);
    let cable_port = cable.port;
    let adm = fx.adm.clone();
    let ender = std::thread::spawn(move || {
        let stream = TcpStream::connect(("127.0.0.1", cable_port)).unwrap();
        let link = AnchorLink::new(0, Box::new(stream));
        end_epoch(&adm, Instant::now() + LIMIT, || false, vec![link]).map(|_| ())
    });
    let journal_lock = fx.b().join("journal/journal.lock");
    eventually("the end holds the journal lock", || {
        !probe(&journal_lock, Mode::Shared)
    });
    let mut b = broker(&fx, 0b10, Timed::None, "-", 20_000, None);
    let line = b.line();
    assert!(line.starts_with("refused:Transition"), "{line}");
    b.exits_ok();
    // the fence cannot answer while the holder lives: cut its link
    eventually("the cable is connected", || {
        cable.socks.lock().unwrap().len() == 2
    });
    cable.cut();
    assert!(ender.join().unwrap().is_err());
    assert_eq!(fx.status(), Status::Committed);
    h.send("exit");
    h.exits_ok();
    fence.served();
    fx.end();
}

/// An end killed after `Ending` is written: no broker can admit while the epoch is ending, the local recovery and end
/// refuse it (`NeedsFences`, nothing changed), an end without a fence fails closed, and only a fenced end with a fresh
/// fence of host-a finishes it.
#[test]
fn a_killed_end_is_recovered() {
    let _turn = serial();
    let fx = Fx::new();
    assert!(step_names().1.iter().any(|s| s == "AfterEnding"));
    let (mut fence, port) = anchor(&fx, "-");
    let (mut ender, first) = spawn_role(
        &fx,
        Host::B,
        &format!("ender:AfterEnding:{port}"),
        &[],
        None,
    );
    assert_eq!(first, "ready");
    assert_eq!(ender.line(), "at:AfterEnding");
    ender.kill();
    fence.served();
    assert_eq!(fx.status(), Status::Pending(Phase::Ending));
    let mut b = broker(&fx, 0b10, Timed::None, "-", 20_000, None);
    assert!(b.line().starts_with("refused:NotCommitted"));
    b.exits_ok();
    let journal = fx.b().join("journal/journal");
    let before = fs::read(&journal).unwrap();
    let mut locked = loop {
        match fx.adm.epoch().lock() {
            Ok(l) => break l,
            Err(EpochError::Busy) => std::thread::sleep(Duration::from_millis(5)),
            Err(e) => panic!("{e}"),
        }
    };
    assert!(matches!(locked.recover(), Err(EpochError::NeedsFences)));
    assert!(matches!(locked.end(), Err(EpochError::NeedsFences)));
    drop(locked);
    assert_eq!(fs::read(&journal).unwrap(), before);
    let e = end_epoch(&fx.adm, Instant::now() + LIMIT, || false, Vec::new()).unwrap_err();
    assert!(e.to_string().contains("no fence"), "{e}");
    assert_eq!(fx.status(), Status::Pending(Phase::Ending));
    fx.end();
}

impl Fx {
    /// Host-b's admission after a simulated reboot of host-b: its roots, another boot.
    fn after_reboot(&self) -> Admission {
        let roots = self.adm.roots().clone();
        Admission::new(
            Epoch::new(roots.epoch().clone(), BootId::parse(OTHER_BOOT).unwrap()),
            roots,
        )
    }

    /// What host-a's anchor measures now, over a fresh link (making nothing).
    fn measure_a(&self) -> AnchorId {
        let (mut anchor, port) = anchor(self, "-");
        let stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let measured = AnchorLink::new(0, Box::new(stream))
            .measure_by(Instant::now() + LIMIT)
            .unwrap();
        anchor.served();
        measured
    }

    /// Ends the epoch of `adm` through a fresh fence on host-a, with `rebooted` claims, waiting at most `within`.
    fn try_end_with(
        &self,
        adm: &Admission,
        within: Duration,
        rebooted: Vec<AnchorId>,
    ) -> Result<(), String> {
        let (mut fence, port) = anchor(self, "-");
        let stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let link = AnchorLink::new(0, Box::new(stream));
        let r = end_epoch_rebooted(adm, Instant::now() + within, || false, vec![link], rebooted);
        assert!(fence.line().starts_with("served:"));
        fence.exits_ok();
        r.map(|_| ()).map_err(|e| e.to_string())
    }

    /// Begins epoch `n` with host-a recorded as it measured itself in an earlier boot (its boot session replaced
    /// through the identity's serialized form): host-a has rebooted since this begin.
    fn begin_rebooted(&self, n: u32) {
        let mut v = serde_json::to_value(self.measure_a()).unwrap();
        v["boot"] = OTHER_BOOT.into();
        let recorded: AnchorId = serde_json::from_value(v).unwrap();
        let topology = self.adm.roots().topology(vec![recorded]).unwrap();
        let mut locked = loop {
            match self.adm.epoch().lock() {
                Ok(l) => break l,
                Err(EpochError::Busy) => std::thread::sleep(Duration::from_millis(5)),
                Err(e) => panic!("{e}"),
            }
        };
        locked.begin_managed(params(n), &topology).unwrap();
    }
}

/// The lock host reboots while a host-a lease lives on: its broker dies with that boot, host-a's anchor stays half
/// open with an offer pending (the capability handed out before). In the new boot nothing admits (the journal is of
/// another boot), the rebind makes the epoch ending (still nothing admits), and the recovery end waits for host-a
/// and fails closed while the survivor lives; once it is stopped the end goes through. The capability is refused
/// after the recovery, and again under a newly begun epoch.
#[test]
fn a_lock_host_reboot_with_a_host_a_survivor_and_a_stale_capability() {
    let _turn = serial();
    let fx = Fx::new();
    let busy = Duration::from_millis(300);
    let mut l = lease(&fx, 0b01);
    let (_, cap) = l.offer(LIMIT.as_millis() as u64);
    l.cable.hold_open();
    l.broker.kill();
    let after = fx.after_reboot();
    let scope = Scope {
        hosts: HostSet::new(0b10).unwrap(),
        timed: Timed::None,
        shm: Shm::None,
    };
    let e = after
        .admit(scope, Instant::now() + busy, || false)
        .unwrap_err();
    assert!(e.to_string().contains("BootChanged"), "{e}");
    let e = fx.try_end_with(&after, busy, vec![]).unwrap_err();
    assert!(e.contains("boot"), "{e}");
    let rebound = loop {
        match after.epoch().lock() {
            Ok(mut l) => break l.rebind().unwrap(),
            Err(EpochError::Busy) => std::thread::sleep(Duration::from_millis(5)),
            Err(e) => panic!("{e}"),
        }
    };
    assert_eq!((rebound.id, rebound.phase), (id(1), Phase::Ending));
    let e = after
        .admit(scope, Instant::now() + busy, || false)
        .unwrap_err();
    assert!(e.to_string().contains("Ending"), "{e}");
    // host-a did not reboot: a claim that it did is refused, and the survivor keeps the end from finishing
    let measured = fx.measure_a();
    let e = fx.try_end_with(&after, busy, vec![measured]).unwrap_err();
    assert!(e.contains("did not reboot"), "{e}");
    assert!(fx.try_end_with(&after, busy, vec![]).is_err());
    assert_eq!(after.epoch().status(), Status::Pending(Phase::Ending));
    l.anchor.step("Offered");
    l.cable.cut();
    l.anchor.served();
    fx.try_end_with(&after, LIMIT, vec![]).unwrap();
    assert_eq!(after.epoch().status(), Status::NoEpoch);
    let why = refused_claim(&fx, &cap, "stale1");
    assert!(!why.is_empty());
    fx.begin(2);
    let why = refused_claim(&fx, &cap, "stale2");
    assert!(!why.is_empty());
    assert!(!ran(&fx, "stale1") && !ran(&fx, "stale2"));
}

/// Host-a rebooted since begin: the plain end is refused (`WrongAnchor`); a recovery end with
/// host-a's measurement races a late broker of the lock host and another recovery end, 10 rounds each: a grant and an
/// ended epoch never stand together, and of two recovery ends exactly one ends the epoch, the other failing without
/// changing anything.
fn recovery_ends_race(rounds: std::ops::Range<u32>) {
    let _turn = serial();
    let fx = Fx::new();
    fx.end();
    for round in rounds {
        fx.begin_rebooted(10 + round);
        let measured = fx.measure_a();
        assert!(
            fx.try_end(Duration::from_millis(300))
                .unwrap_err()
                .contains("WrongAnchor")
        );
        let adm = fx.adm.clone();
        let claim = measured.clone();
        let (mut fence, port) = anchor(&fx, "-");
        let ender = std::thread::spawn(move || {
            let stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
            let link = AnchorLink::new(0, Box::new(stream));
            end_epoch_rebooted(
                &adm,
                Instant::now() + LIMIT,
                || false,
                vec![link],
                vec![claim],
            )
            .map(|_| ())
        });
        let mut b = broker(&fx, 0b10, Timed::None, "-", 2_000, None);
        let line = b.line();
        if line.starts_with("granted:") {
            assert_ne!(
                fx.status(),
                Status::NoEpoch,
                "round {round}: a grant of an ended epoch"
            );
            assert_eq!(b.ask("drop"), "released");
        } else {
            assert!(line.starts_with("refused:"), "round {round}: {line}");
        }
        b.exits_ok();
        ender.join().unwrap().unwrap();
        fence.served();
        assert_eq!(fx.status(), Status::NoEpoch);

        fx.begin_rebooted(100 + round);
        let ends: Vec<_> = (0..2)
            .map(|_| {
                let (fence, port) = anchor(&fx, "-");
                let adm = fx.adm.clone();
                let claim = measured.clone();
                let t = std::thread::spawn(move || {
                    let stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
                    let link = AnchorLink::new(0, Box::new(stream));
                    end_epoch_rebooted(
                        &adm,
                        Instant::now() + LIMIT,
                        || false,
                        vec![link],
                        vec![claim],
                    )
                    .map(|_| ())
                    .map_err(|e| e.to_string())
                });
                (fence, t)
            })
            .collect();
        let mut ok = 0;
        for (mut fence, t) in ends {
            match t.join().unwrap() {
                Ok(()) => ok += 1,
                Err(e) => assert!(
                    e.contains("no epoch") || e.contains("journal lock") || e.contains("changed"),
                    "round {round}: {e}"
                ),
            }
            let line = fence.line();
            assert!(line.starts_with("served:"), "{line}");
            let _ = fence.exit_code();
        }
        assert_eq!(ok, 1, "round {round}");
        assert_eq!(fx.status(), Status::NoEpoch);
    }
}

#[test]
fn recovery_ends_race_late_brokers_and_each_other_1() {
    recovery_ends_race(0..2);
}

#[test]
#[ignore = "check-long: coordinates concurrent CLI or lease processes through the epoch lifecycle"]
fn recovery_ends_race_late_brokers_and_each_other_2_long() {
    recovery_ends_race(2..5);
}

#[test]
fn recovery_ends_race_late_brokers_and_each_other_3() {
    recovery_ends_race(5..7);
}

#[test]
#[ignore = "check-long: coordinates concurrent CLI or lease processes through the epoch lifecycle"]
fn recovery_ends_race_late_brokers_and_each_other_4_long() {
    recovery_ends_race(7..10);
}
/// A host-a lease and a host-b lease run together; a both-host request queued before a later host-a request goes
/// first, though host-a is free.
#[test]
fn remote_hosts_share_the_fair_queue() {
    let _turn = serial();
    let fx = Fx::new();
    let ra = lease(&fx, 0b01);
    let mut j = broker(&fx, 0b10, Timed::None, "-", 20_000, None);
    assert!(j.line().starts_with("granted:"));
    ra.release();
    let (mut both_anchor, port) = anchor(&fx, "-");
    let both_cable = Cable::to(port);
    let mut both = broker(&fx, 0b11, Timed::None, "-", 20_000, Some(&both_cable));
    eventually("the both-host ticket", || fx.live_tickets() == 1);
    let (mut s_anchor, port) = anchor(&fx, "-");
    let s_cable = Cable::to(port);
    let mut s = broker(&fx, 0b01, Timed::None, "-", 20_000, Some(&s_cable));
    eventually("the single's ticket", || fx.live_tickets() == 2);
    assert!(probe(&fx.gpu_a(), Mode::Exclusive), "host-a is free");
    assert!(both.quiet() && s.quiet());
    assert_eq!(j.ask("drop"), "released");
    j.exits_ok();
    assert!(both.line().starts_with("granted:"));
    assert!(
        s.quiet(),
        "the later single ran beside the both-host request"
    );
    assert_eq!(both.ask("drop"), "released");
    both.exits_ok();
    both_anchor.served();
    assert!(s.line().starts_with("granted:"));
    assert_eq!(s.ask("drop"), "released");
    s.exits_ok();
    s_anchor.served();
}

// ---- segments ----

impl Fx {
    fn seg_a(&self) -> SegmentRoots {
        anchor_roots(&self.a()).segment().unwrap()
    }

    fn seg_b(&self) -> SegmentRoots {
        self.adm.roots().segment(1).unwrap()
    }
}

/// A segment broker on host-b (`req` as `segment_scope` takes it) through `cable` (none: the lock host only).
fn segbroker(fx: &Fx, req: &str, bits: u32, cable: Option<&Cable>) -> Proc {
    let port = cable.map_or("-".to_owned(), |c| c.port.to_string());
    let (p, first) = spawn_role(
        fx,
        Host::B,
        &format!("segbroker:{req}:{bits}:{port}"),
        &[],
        None,
    );
    assert_eq!(first, "ready");
    p
}

/// The lease id and generation of a segment broker's `granted:<id>:<generation>` line.
fn granted(p: &mut Proc) -> (String, String) {
    let line = p.line();
    let rest = line
        .strip_prefix("granted:")
        .unwrap_or_else(|| panic!("{line}"));
    let (id, g) = rest.split_once(':').unwrap();
    (id.to_owned(), g.to_owned())
}

/// A new offer of host-a's part: its token id and the capability line.
fn offer(p: &mut Proc, ms: u64) -> (u64, String) {
    let line = p.ask(&format!("offer:{ms}"));
    let mut parts = line.splitn(3, ':');
    assert_eq!(parts.next(), Some("offer"), "{line}");
    let token: u64 = parts.next().unwrap().parse().unwrap();
    (token, parts.next().unwrap().to_owned())
}

fn wait(p: &mut Proc, token: u64) -> String {
    p.ask(&format!("wait:{token}:{}", LIMIT.as_millis()))
}

/// A generation resident on both hosts: host-a's part in a `lease-exec` that claimed the fill, host-b's in the
/// broker; their processes and the generation.
struct Resident {
    broker: Proc,
    part: Proc,
    generation: String,
}

fn resident(fx: &Fx) -> Resident {
    let (mut anchor, port) = anchor(fx, "-");
    let cable = Cable::to(port);
    let mut broker = segbroker(fx, "fill", 0b11, Some(&cable));
    let (_, generation) = granted(&mut broker);
    let (token, cap) = offer(&mut broker, LIMIT.as_millis() as u64);
    let (mut part, first) = spawn_role(fx, Host::A, "part-exec:-", &[], Some(&format!("{cap}\n")));
    assert_eq!(first, "ready");
    assert_eq!(part.line(), "resident");
    assert_eq!(wait(&mut broker, token), "handoff:Acked");
    assert_eq!(broker.ask("resident"), "resident");
    anchor.served();
    for seg in [fx.seg_a(), fx.seg_b()] {
        assert_eq!(read_advert(&seg).unwrap().unwrap().generation, generation);
    }
    Resident {
        broker,
        part,
        generation,
    }
}

/// A paired attach across the lock host and host-a: the claimant on host-a holds exactly the record, the lease
/// lock, the GPU lock and the segment users lock (at 142), proves the live generation, and host-a's drain waits for
/// it and for its detached descendant.
#[test]
fn a_paired_attach_holds_each_hosts_users_lock() {
    let _turn = serial();
    let fx = Fx::new();
    let mut r = resident(&fx);
    let (mut aa, port) = anchor(&fx, "-");
    let cable = Cable::to(port);
    let mut ab = segbroker(&fx, &format!("attach={}", r.generation), 0b11, Some(&cable));
    let (lease, _) = granted(&mut ab);
    let (token, cap) = offer(&mut ab, LIMIT.as_millis() as u64);
    let mut h = holder(&fx, &cap, "paired");
    assert_eq!(wait(&mut ab, token), "handoff:Acked");
    let reply = h.ask("fds");
    let mut fds = parse_fds(&reply);
    fds.retain(|(n, _)| *n >= 100);
    let users = fx.seg_a().users_lock();
    assert_eq!(
        fds,
        vec![
            (100, ident(&fx.a().join("lease/grants").join(&lease))),
            (101, ident(&fx.lease_lock())),
            (110, ident(&fx.gpu_a())),
            (142, ident(&users)),
        ]
    );
    assert_eq!(h.ask("verify-shm"), format!("ok:Attach:{}", r.generation));
    let pid: i32 = h
        .ask("fork")
        .strip_prefix("child:")
        .unwrap()
        .parse()
        .unwrap();
    let descendant = KillPid(pid);
    h.send("exit");
    h.exits_ok();
    assert_eq!(ab.ask("drop"), "released");
    ab.exits_ok();
    aa.served();
    // host-a's part drains only once the descendant is gone
    assert_eq!(
        request_release(&fx.seg_a(), &r.generation).unwrap(),
        ReleaseOutcome::Requested
    );
    std::thread::sleep(Duration::from_millis(200));
    assert!(r.part.quiet(), "drained under the descendant");
    drop(descendant);
    r.part.until(&["reclaimed:0", "done"]);
    r.part.exits_ok();
    assert_eq!(
        request_release(&fx.seg_b(), &r.generation).unwrap(),
        ReleaseOutcome::Requested
    );
    r.broker.until(&["reclaimed:1", "done"]);
    r.broker.exits_ok();
}

/// A claim of an attach whose generation began to drain after the offer is refused (nothing runs), the offer
/// expires, and the drain completes once the broker's grant ends; a claim after that finds no offer.
#[test]
fn a_delayed_remote_claim_is_refused_after_the_drain_began() {
    let _turn = serial();
    let fx = Fx::new();
    let mut r = resident(&fx);
    let (mut aa, port) = anchor(&fx, "-");
    let cable = Cable::to(port);
    let mut ab = segbroker(&fx, &format!("attach={}", r.generation), 0b01, Some(&cable));
    granted(&mut ab);
    let (token, cap) = offer(&mut ab, 500);
    assert_eq!(
        request_release(&fx.seg_a(), &r.generation).unwrap(),
        ReleaseOutcome::Requested
    );
    assert_eq!(refused_claim(&fx, &cap, "late"), "refused:Refused");
    assert_eq!(wait(&mut ab, token), "handoff:Expired");
    // the anchor's users lock keeps the drain waiting
    assert!(r.part.quiet(), "drained under the broker's grant");
    assert_eq!(ab.ask("drop"), "released");
    ab.exits_ok();
    aa.served();
    r.part.until(&["reclaimed:0", "done"]);
    r.part.exits_ok();
    assert_eq!(refused_claim(&fx, &cap, "later"), "refused:NoOffer");
    r.broker.send("stop");
    r.broker.until(&["dropped:1", "done"]);
    r.broker.exits_ok();
}

/// Host-a's part of a fill lives on after its broker is killed (handed over once: a second offer is refused);
/// the lock host never advertised, so a paired attach is refused; a replace releases host-a's part through its own
/// anchor and fills.
#[test]
fn a_remote_fill_outlives_its_broker_and_a_replace_releases_it() {
    let _turn = serial();
    let fx = Fx::new();
    let (mut anchor1, port) = anchor(&fx, "-");
    let cable = Cable::to(port);
    let mut b = segbroker(&fx, "fill", 0b11, Some(&cable));
    let (_, generation) = granted(&mut b);
    let (token, cap) = offer(&mut b, LIMIT.as_millis() as u64);
    let (mut part, first) = spawn_role(&fx, Host::A, "part-exec:-", &[], Some(&format!("{cap}\n")));
    assert_eq!(first, "ready");
    assert_eq!(part.line(), "resident");
    assert_eq!(wait(&mut b, token), "handoff:Acked");
    let second = b.ask("offer:1000");
    assert!(
        second.starts_with("offer-err:") && second.contains("Handed"),
        "{second}"
    );
    b.kill();
    anchor1.served();
    assert_eq!(
        read_advert(&fx.seg_a()).unwrap().unwrap().generation,
        generation
    );
    assert_eq!(read_advert(&fx.seg_b()).unwrap(), None);
    // a paired attach: host-a's anchor accepts, the lock host has no advertisement
    let (mut anchor2, port) = anchor(&fx, "-");
    let cable = Cable::to(port);
    let mut ab = segbroker(&fx, &format!("attach={generation}"), 0b11, Some(&cable));
    let line = ab.line();
    assert!(line.starts_with("refused:NoSegment"), "{line}");
    ab.exits_ok();
    anchor2.served();
    // the replace
    let (mut anchor3, port) = anchor(&fx, "-");
    let cable = Cable::to(port);
    let mut rb = segbroker(&fx, &format!("replace={generation}"), 0b11, Some(&cable));
    part.until(&["reclaimed:0", "done"]);
    part.exits_ok();
    let (_, new) = granted(&mut rb);
    assert_ne!(new, generation);
    assert_eq!(rb.ask("drop"), "released");
    rb.exits_ok();
    anchor3.served();
    assert_eq!(read_advert(&fx.seg_a()).unwrap(), None);
}

/// A fill's part is handed over at most once: a claim whose acknowledgement is lost stays consumed (its token
/// does not claim again), no second offer is made, and host-a never advertises the generation.
#[test]
fn a_lost_acknowledgement_consumes_a_fills_only_handoff() {
    let _turn = serial();
    let fx = Fx::new();
    let (mut anchor1, port) = anchor(&fx, "-");
    let cable = Cable::to(port);
    let mut b = segbroker(&fx, "fill", 0b11, Some(&cable));
    granted(&mut b);
    let (token, cap) = offer(&mut b, LIMIT.as_millis() as u64);
    let mut p = lease_exec(&fx, &cap, "FdsReceived", "lost");
    assert_eq!(p.line(), "at:FdsReceived");
    p.kill();
    assert_eq!(wait(&mut b, token), "handoff:Unknown");
    assert_eq!(refused_claim(&fx, &cap, "replay"), "refused:NoOffer");
    let second = b.ask("offer:1000");
    assert!(second.contains("Handed"), "{second}");
    assert_eq!(b.ask("drop"), "released");
    b.exits_ok();
    anchor1.served();
    assert_eq!(read_advert(&fx.seg_a()).unwrap(), None);
    assert!(!ran(&fx, "lost"));
}

/// An anchor killed right after `Granted` for a host-a-only attach takes the remote users lock with it: the
/// generation drains there at once.
#[test]
fn an_attachs_anchor_killed_after_granted_holds_nothing() {
    let _turn = serial();
    let fx = Fx::new();
    let mut r = resident(&fx);
    let (mut aa, port) = anchor(&fx, "Granted");
    let cable = Cable::to(port);
    let mut ab = segbroker(&fx, &format!("attach={}", r.generation), 0b01, Some(&cable));
    granted(&mut ab);
    assert_eq!(aa.line(), "at:Granted");
    aa.kill();
    assert_free_soon("host-a's users lock", &fx.seg_a().users_lock());
    assert_eq!(
        request_release(&fx.seg_a(), &r.generation).unwrap(),
        ReleaseOutcome::Requested
    );
    r.part.until(&["reclaimed:0", "done"]);
    r.part.exits_ok();
    assert_eq!(ab.ask("drop"), "released");
    ab.exits_ok();
    r.broker.send("stop");
    r.broker.until(&["dropped:1", "done"]);
    r.broker.exits_ok();
}

/// Host-a's part holder keeps the fence out (lease lock); a detached descendant of an attach that kept
/// only the segment users lock fails the fence too; with everything gone the end sweeps both hosts' segments.
#[test]
fn the_end_waits_for_remote_segment_holders_and_users() {
    let _turn = serial();
    let fx = Fx::new();
    let mut r = resident(&fx);
    r.broker.send("stop");
    r.broker.until(&["dropped:1", "done"]);
    r.broker.exits_ok();
    let busy = Duration::from_millis(300);
    let e = fx.try_end(busy).unwrap_err();
    assert!(e.contains("lease lock"), "{e}");
    assert_eq!(fx.status(), Status::Committed);
    let (mut aa, port) = anchor(&fx, "-");
    let cable = Cable::to(port);
    let mut ab = segbroker(&fx, &format!("attach={}", r.generation), 0b01, Some(&cable));
    granted(&mut ab);
    let (_, cap) = offer(&mut ab, LIMIT.as_millis() as u64);
    let mut h = holder(&fx, &cap, "users-only");
    let pid: i32 = h
        .ask("fork101")
        .strip_prefix("child:")
        .unwrap()
        .parse()
        .unwrap();
    let descendant = KillPid(pid);
    h.send("exit");
    h.exits_ok();
    assert_eq!(ab.ask("drop"), "released");
    ab.exits_ok();
    aa.served();
    r.part.send("stop");
    r.part.until(&["dropped:0", "done"]);
    r.part.exits_ok();
    let e = fx.try_end(busy).unwrap_err();
    assert!(e.contains("segment users"), "{e}");
    assert_eq!(fx.status(), Status::Committed);
    drop(descendant);
    eventually("the descendant is gone", || !alive(pid));
    fx.end();
    assert_eq!(read_advert(&fx.seg_a()).unwrap(), None);
    assert_eq!(read_advert(&fx.seg_b()).unwrap(), None);
    assert_eq!(
        fs::read_dir(fx.seg_a().sock_dir()).unwrap().count(),
        0,
        "host-a's sockets"
    );
}

/// The scope and request of `fill`, `fill2`, `replace=<G>` (every host) or `attach=<G>` (on `bits`).
fn segment_scope(text: &str, bits: u32) -> (Scope, SegmentRequest) {
    let fill = Scope {
        hosts: HostSet::new(0b11).unwrap(),
        timed: Timed::Exclusive,
        shm: Shm::Fill,
    };
    match text {
        "fill" => (fill, SegmentRequest::Fill { key: KEY.into() }),
        "fill2" => (fill, SegmentRequest::Fill { key: KEY2.into() }),
        other => match other.split_once('=').unwrap() {
            ("replace", g) => (
                fill,
                SegmentRequest::Replace {
                    generation: g.into(),
                    key: KEY2.into(),
                },
            ),
            (_, g) => (
                Scope {
                    hosts: HostSet::new(bits).unwrap(),
                    timed: Timed::None,
                    shm: Shm::Attach,
                },
                SegmentRequest::Attach {
                    generation: g.into(),
                },
            ),
        },
    }
}

/// A part holder's life after publishing: each part serves in its own thread until its release is requested, then
/// drains without a deadline and reclaims (`drained:<host>`, `reclaimed:<host>`); the parent's `stop` (or the end of
/// its socket) drops a part not yet released (`dropped:<host>`) or abandons a drain (`abandoned:<host>`). Says
/// `done` when every part ended.
fn hold_parts(sock: &UnixStream, parts: Vec<(u32, ResidentPart)>) {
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
                match part.drain(far, |_| {}, || stop.load(Ordering::SeqCst)) {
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

/// Says `at:<step>` and waits for the parent's `go` (or to be killed) when `step` is `park`.
fn park_at(sock: &UnixStream, park: &str, step: &str) -> ControlFlow<()> {
    if step == park {
        say(sock, &format!("at:{step}"));
        assert_eq!(hear(sock), "go");
    }
    ControlFlow::Continue(())
}

/// The child processes of these tests (a no-op in a normal run); descriptor 3 is a socket to the parent.
#[test]
fn child_remote() {
    let Some((role, root)) = CHILD.started_as() else {
        return;
    };
    let parts: Vec<&str> = role.split(':').collect();
    if parts[0] == "keep" {
        // a detached descendant holding what it inherited, until it is killed (at most a minute); asked, it keeps
        // the segment users lock only (it closes the record's, the lease lock's and the GPU lock's descriptors)
        if std::env::var("LEO_KEEP_CLOSE").as_deref() == Ok("users-only") {
            for fd in [100, 101, 110] {
                // SAFETY: closing descriptor numbers this process owns.
                unsafe { libc::close(fd) };
            }
        }
        park();
    }
    let sock = parent_socket(Duration::from_secs(60));
    match parts[0] {
        "anchor" => {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            say(
                &sock,
                &format!("port:{}", listener.local_addr().unwrap().port()),
            );
            let (mut link, _) = listener.accept().unwrap();
            drop(listener);
            let r = serve_hooked(&anchor_roots(&root), &mut link, |s| {
                say(&sock, &format!("step:{s}"));
                park_at(&sock, parts[1], s)
            });
            match r {
                Ok(()) => say(&sock, "served:ok"),
                Err(e) => say(&sock, &format!("served:err:{e}")),
            }
        }
        "broker" => {
            say(&sock, "ready");
            let adm = admission(&root);
            let sc = Scope {
                hosts: HostSet::new(parts[1].parse().unwrap()).unwrap(),
                timed: parse_timed(parts[2]),
                shm: Shm::None,
            };
            let deadline = Instant::now() + Duration::from_millis(parts[4].parse().unwrap());
            let links = match parts[5] {
                "-" => Vec::new(),
                port => {
                    let s =
                        TcpStream::connect(("127.0.0.1", port.parse::<u16>().unwrap())).unwrap();
                    vec![AnchorLink::new(0, Box::new(s))]
                }
            };
            let r = adm.admit_remote_hooked(
                sc,
                deadline,
                || false,
                links,
                |s| park_at(&sock, parts[3], s),
            );
            let mut g = match r {
                Ok(g) => g,
                Err(e) => return say(&sock, &format!("refused:{}:{e}", variant(&e))),
            };
            say(&sock, &format!("granted:{}", g.id()));
            loop {
                let cmd = hear(&sock);
                let args: Vec<&str> = cmd.split(':').collect();
                let reply = match args[0] {
                    "offer" => match g.offer(0, Duration::from_millis(args[1].parse().unwrap())) {
                        Ok(o) => {
                            format!("offer:{}:{}", o.token_id, o.capability.to_line().trim_end())
                        }
                        Err(e) => format!("offer-err:{e}"),
                    },
                    "wait" => {
                        let deadline =
                            Instant::now() + Duration::from_millis(args[2].parse().unwrap());
                        let h = g.wait_handoff(0, args[1].parse().unwrap(), deadline);
                        format!("handoff:{}", variant(&h))
                    }
                    "cancel" => format!(
                        "handoff:{}",
                        variant(&g.cancel(0, args[1].parse().unwrap()))
                    ),
                    "drop" | "" => {
                        drop(g);
                        return say(&sock, "released");
                    }
                    other => panic!("unknown command {other}"),
                };
                say(&sock, &reply);
            }
        }
        "lease-exec" => {
            say(&sock, "ready");
            let mut line = String::new();
            io::stdin().read_line(&mut line).unwrap();
            let cap = Capability::parse(&line).unwrap();
            let r = claim_hooked(
                &anchor_roots(&root),
                &cap,
                Instant::now() + LIMIT,
                false,
                |s| park_at(&sock, parts[1], s),
            );
            match r {
                Ok(mut claimed) => {
                    say(&sock, "claimed");
                    let mark = std::env::var(MARK).unwrap();
                    let mut cmd = CHILD.command(&root, "holder", &[(MARK, &mark)]);
                    claimed.command(&mut cmd);
                    let e = cmd.exec();
                    panic!("exec: {e}");
                }
                Err(e) => {
                    say(&sock, &format!("refused:{}", variant(&e)));
                    std::process::exit(75);
                }
            }
        }
        "holder" => {
            fs::write(
                root.join(format!("ran.{}", std::env::var(MARK).unwrap())),
                "",
            )
            .unwrap();
            // the parent's socket stays with this process: a descendant does not keep it open
            // SAFETY: F_SETFD on descriptor 3, which this process owns as `sock`.
            assert!(unsafe { libc::fcntl(3, libc::F_SETFD, libc::FD_CLOEXEC) } == 0);
            say(&sock, &format!("holder:{}", std::process::id()));
            loop {
                let reply = match hear(&sock).as_str() {
                    "fds" => regular_fds(),
                    "verify" => match verify_remote(&anchor_roots(&root)) {
                        Ok(a) => format!("ok:{}:{}:{}", a.lease, a.epoch, a.host),
                        Err(e) => format!("err:{e:?}"),
                    },
                    "verify-shm" => match verify_remote(&anchor_roots(&root)) {
                        Ok(a) => format!("ok:{:?}:{}", a.shm, a.generation.unwrap_or_default()),
                        Err(e) => format!("err:{e:?}"),
                    },
                    fork @ ("fork" | "fork101") => {
                        let close = if fork == "fork101" { "users-only" } else { "-" };
                        let mut c = CHILD.command(&root, "keep", &[("LEO_KEEP_CLOSE", close)]);
                        c.stdin(Stdio::null())
                            .stdout(Stdio::null())
                            .stderr(Stdio::null());
                        // SAFETY: setsid is async-signal-safe; the closure allocates nothing.
                        unsafe {
                            c.pre_exec(|| {
                                libc::setsid();
                                Ok(())
                            });
                        }
                        // outlives this process on purpose (the parent kills it by pid)
                        #[allow(clippy::zombie_processes)]
                        let child = c.spawn().unwrap();
                        format!("child:{}", child.id())
                    }
                    "exit" | "" => std::process::exit(0),
                    other => panic!("unknown command {other}"),
                };
                say(&sock, &reply);
            }
        }
        "ender" => {
            say(&sock, "ready");
            let adm = admission(&root);
            let s = TcpStream::connect(("127.0.0.1", parts[2].parse::<u16>().unwrap())).unwrap();
            let r = end_epoch_hooked(
                &adm,
                Instant::now() + LIMIT,
                || false,
                vec![AnchorLink::new(0, Box::new(s))],
                vec![],
                |s| park_at(&sock, parts[1], s),
            );
            say(&sock, &format!("ended:{}", r.is_ok()));
        }
        "segbroker" => {
            // segbroker:<fill|fill2|replace=G|attach=G>:<host bits>:<anchor port|->
            say(&sock, "ready");
            let adm = admission(&root);
            let (sc, req) = segment_scope(parts[1], parts[2].parse().unwrap());
            let links = match parts[3] {
                "-" => Vec::new(),
                port => {
                    let s =
                        TcpStream::connect(("127.0.0.1", port.parse::<u16>().unwrap())).unwrap();
                    vec![AnchorLink::new(0, Box::new(s))]
                }
            };
            let r = adm.admit_segment_remote(sc, &req, Instant::now() + LIMIT, || false, links);
            let mut g = match r {
                Ok(g) => g,
                Err(e) => return say(&sock, &format!("refused:{}:{e}", variant(&e))),
            };
            say(
                &sock,
                &format!("granted:{}:{}", g.id(), g.generation().unwrap()),
            );
            loop {
                let cmd = hear(&sock);
                let args: Vec<&str> = cmd.split(':').collect();
                let reply = match args[0] {
                    "offer" => match g.offer(0, Duration::from_millis(args[1].parse().unwrap())) {
                        Ok(o) => {
                            format!("offer:{}:{}", o.token_id, o.capability.to_line().trim_end())
                        }
                        Err(e) => format!("offer-err:{e}"),
                    },
                    "wait" => {
                        let deadline =
                            Instant::now() + Duration::from_millis(args[2].parse().unwrap());
                        let h = g.wait_handoff(0, args[1].parse().unwrap(), deadline);
                        format!("handoff:{}", variant(&h))
                    }
                    "resident" => {
                        let mut held: Vec<(u32, ResidentPart)> = g
                            .into_residents()
                            .unwrap()
                            .into_iter()
                            .map(|p| (p.host(), p))
                            .collect();
                        for (_, p) in &mut held {
                            p.publish().unwrap();
                        }
                        say(&sock, "resident");
                        return hold_parts(&sock, held);
                    }
                    "drop" | "" => {
                        drop(g);
                        return say(&sock, "released");
                    }
                    other => panic!("unknown command {other}"),
                };
                say(&sock, &reply);
            }
        }
        "part-exec" => {
            // a fill's claim on host-a that becomes its part of the generation
            say(&sock, "ready");
            let mut line = String::new();
            io::stdin().read_line(&mut line).unwrap();
            let cap = Capability::parse(&line).unwrap();
            let r = claim_hooked(
                &anchor_roots(&root),
                &cap,
                Instant::now() + LIMIT,
                false,
                |s| park_at(&sock, parts[1], s),
            );
            match r {
                Ok(claimed) => {
                    let mut part = claimed.into_resident().unwrap();
                    part.publish().unwrap();
                    say(&sock, "resident");
                    hold_parts(&sock, vec![(0, part)]);
                }
                Err(e) => {
                    say(&sock, &format!("refused:{}", variant(&e)));
                    std::process::exit(75);
                }
            }
        }
        other => panic!("unknown role {other}"),
    }
}
