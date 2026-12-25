//! The anchor in a thread, reached over TCP on the loopback: binding to host and lease, all-or-nothing tries, the
//! record, single-use claims, cancellation against claims, and the fence. Short scratch paths (in `/tmp`) keep the
//! claim sockets' paths within a Unix socket address.

use std::fs;
use std::net::{TcpListener, TcpStream};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::admission_tests::{LIMIT, is_free, take};
use crate::anchor::{AnchorError, AnchorRoots, serve};
use crate::authority::Slot;
use crate::broker::{AnchorLink, Handoff, Tried};
use crate::lease_exec::{ClaimError, Claimed, claim, verify_remote_from};
use crate::lease_fd::{LeaseFd, Mode};
use crate::scope::Shm;
use crate::testutil::{Scratch, eventually, fake_anchor, tree};
use crate::wire::{
    AnchorId, Capability, Refusal, RemoteRecord, Reply, Request, read_frame, write_frame,
};

pub(crate) fn id(n: u32) -> String {
    format!("{n:032x}")
}

/// Two connected TCP streams on the loopback.
pub(crate) fn tcp_pair() -> (TcpStream, TcpStream) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let a = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (b, _) = listener.accept().unwrap();
    (a, b)
}

/// A remote host's scratch roots: `lease/` and `gpu.lock`, and the identity its anchor measured (which made
/// `lease/lease.lock`), as a managed epoch's begin records it.
pub(crate) struct Remote {
    _s: Scratch,
    pub roots: AnchorRoots,
    pub anchor: AnchorId,
}

impl Remote {
    pub fn new(host: u32) -> Remote {
        let s = Scratch::short();
        fs::create_dir(s.path().join("lease")).unwrap();
        let roots =
            AnchorRoots::new(host, &s.path().join("lease"), &s.path().join("gpu.lock")).unwrap();
        let anchor = roots.identify().unwrap();
        Remote {
            _s: s,
            roots,
            anchor,
        }
    }

    pub fn gpu(&self) -> &std::path::Path {
        self.roots.gpu_lock()
    }

    pub fn lease_lock(&self) -> std::path::PathBuf {
        self.roots.lease_lock()
    }

    /// An anchor of these roots in a thread, and the raw broker end of its link.
    pub fn start_raw(&self) -> (TcpStream, JoinHandle<Result<(), AnchorError>>) {
        let (broker, mut anchor) = tcp_pair();
        broker.set_read_timeout(Some(LIMIT)).unwrap();
        let roots = self.roots.clone();
        (
            broker,
            std::thread::spawn(move || serve(&roots, &mut anchor)),
        )
    }

    /// An anchor of these roots in a thread, as host `host` of a link.
    pub fn start_as(&self, host: u32) -> (AnchorLink, JoinHandle<Result<(), AnchorError>>) {
        let (broker, t) = self.start_raw();
        (AnchorLink::new(host, Box::new(broker)), t)
    }

    pub fn start(&self) -> (AnchorLink, JoinHandle<Result<(), AnchorError>>) {
        self.start_as(self.roots.host())
    }

    /// An anchor granted lease `lease` (hosts 0 and 1, epoch 2), its GPU taken.
    pub fn granted(&self, lease: &str) -> (AnchorLink, JoinHandle<Result<(), AnchorError>>) {
        let (mut link, t) = self.start();
        link.hello(lease, &id(2), 0b11, "none", None, &self.anchor)
            .unwrap()
            .unwrap();
        let limit = Instant::now() + LIMIT;
        while link.try_part().unwrap() != Tried::Taken {
            // a concurrent fork in another test may hold a copy of the lock for a moment
            assert!(Instant::now() < limit, "the gpu stayed busy");
            std::thread::sleep(Duration::from_millis(5));
        }
        link.grant().unwrap();
        (link, t)
    }
}

fn raw_call(s: &mut TcpStream, req: &Request) -> Reply {
    write_frame(s, req).unwrap();
    read_frame(s).unwrap()
}

fn hello(lease: &str, host: u32, hosts: u32, anchor: &AnchorId) -> Request {
    Request::Hello {
        lease: lease.into(),
        epoch: id(2),
        host,
        hosts,
        timed: "none".into(),
        shm: Shm::None,
        generation: None,
        key: None,
        anchor: anchor.clone(),
    }
}

fn fence_req(host: u32, anchor: &AnchorId, wait_ms: u64) -> Request {
    Request::Fence {
        host,
        anchor: anchor.clone(),
        wait_ms,
    }
}

/// A claim's socket path must fit a Unix socket address.
#[test]
fn claim_sockets_must_fit_their_address() {
    let s = Scratch::short();
    let gpu = s.path().join("gpu.lock");
    let long = s.path().join("x".repeat(60));
    fs::create_dir(&long).unwrap();
    let e = AnchorRoots::new(0, &long, &gpu).unwrap_err();
    assert!(e.0.contains("at most 103"), "{e}");
    let lease = s.path().join("lease");
    fs::create_dir(&lease).unwrap();
    assert!(AnchorRoots::new(0, &lease, &gpu).is_ok());
    assert!(AnchorRoots::new(32, &lease, &gpu).is_err());
    assert!(AnchorRoots::new(0, &lease, &lease.join("gpu.lock")).is_err());
    assert!(AnchorRoots::new(0, &s.path().join("missing"), &gpu).is_err());
}

/// `Hello` binds to the anchor's host and a lease that has no record or socket here, and is refused while a fence
/// holds the lease lock.
#[test]
fn hello_is_bound_to_the_host_and_a_unique_lease() {
    let r = Remote::new(0);
    let refused = |req: Request, want: Refusal| {
        let (mut s, t) = r.start_raw();
        assert_eq!(raw_call(&mut s, &req), Reply::Refused { reason: want });
        assert!(matches!(t.join().unwrap(), Err(AnchorError::Refused(w)) if w == want));
    };
    let a = &r.anchor;
    refused(hello(&id(1), 1, 0b11, a), Refusal::WrongHost);
    refused(hello(&id(1), 0, 0b10, a), Refusal::Bad);
    refused(hello("x", 0, 0b01, a), Refusal::Bad);
    // the identity of another host's anchor
    refused(hello(&id(1), 0, 0b01, &fake_anchor(1)), Refusal::Bad);
    refused(Request::Try, Refusal::OutOfOrder);
    // a fence is bound to its host too: a misrouted one proves nothing
    refused(fence_req(1, &fake_anchor(1), 0), Refusal::WrongHost);
    refused(Request::Identify { host: 1 }, Refusal::WrongHost);
    fs::create_dir_all(r.roots.grants_dir()).unwrap();
    fs::write(r.roots.record_path(&id(9)), "").unwrap();
    refused(hello(&id(9), 0, 0b01, a), Refusal::Exists);
    let fence = take(&r.lease_lock(), Mode::Exclusive);
    refused(hello(&id(1), 0, 0b01, a), Refusal::Fenced);
    drop(fence);
    // a link that ends before any request: an orderly end
    let (s, t) = r.start_raw();
    drop(s);
    t.join().unwrap().unwrap();
}

/// Try takes the GPU or reports it busy, Drop gives it back, Grant writes the record of the lease; the end of the
/// link ends everything the anchor holds, record and socket included.
#[test]
fn tries_grant_and_end() {
    let r = Remote::new(0);
    let (mut link, t) = r.start();
    link.hello(&id(1), &id(2), 0b11, "exclusive", None, &r.anchor)
        .unwrap()
        .unwrap();
    assert!(!is_free(&r.lease_lock()) && take_shared_ok(&r.lease_lock()));
    let busy = take(r.gpu(), Mode::Exclusive);
    assert_eq!(link.try_part().unwrap(), Tried::Busy("gpu 0".into()));
    drop(busy);
    eventually(LIMIT, || link.try_part().unwrap() == Tried::Taken);
    assert!(!is_free(r.gpu()));
    link.drop_gpu().unwrap();
    eventually(LIMIT, || is_free(r.gpu()));
    eventually(LIMIT, || link.try_part().unwrap() == Tried::Taken);
    link.grant().unwrap();
    let rec = RemoteRecord::decode(&fs::read(r.roots.record_path(&id(1))).unwrap()).unwrap();
    assert_eq!(
        rec.version, 1,
        "the record format is unchanged by the frames' version 2"
    );
    assert_eq!(
        (
            rec.lease.as_str(),
            rec.epoch.as_str(),
            rec.host,
            rec.hosts,
            rec.timed.as_str()
        ),
        (id(1).as_str(), id(2).as_str(), 0, 0b11, "exclusive")
    );
    assert!(r.roots.sock_path(&id(1)).exists());
    // granted: no more tries
    assert!(link.try_part().is_err());
    drop(link);
    t.join().unwrap().unwrap();
    assert!(!r.roots.sock_path(&id(1)).exists());
    assert!(!r.roots.record_path(&id(1)).exists());
    eventually(LIMIT, || is_free(r.gpu()) && is_free(&r.lease_lock()));
}

fn take_shared_ok(path: &std::path::Path) -> bool {
    LeaseFd::try_lock(path, Mode::Shared).unwrap().is_some()
}

fn offer(link: &mut AnchorLink, lease: &str, token_id: u64, within: Duration) -> Capability {
    link.offer(lease, &id(2), token_id, within)
        .unwrap()
        .capability
}

fn claim_soon(r: &Remote, cap: &Capability) -> Result<Claimed, ClaimError> {
    claim(&r.roots, cap, Instant::now() + LIMIT)
}

/// A claim needs the lease's epoch, host and a pending token; a refused claim leaves the offer claimable; a token is
/// good once; no claim before the grant, after expiry or after a cancel.
#[test]
fn claims_are_bound_and_single_use() {
    let r = Remote::new(0);
    let (mut link, t) = r.start();
    link.hello(&id(1), &id(2), 0b01, "none", None, &r.anchor)
        .unwrap()
        .unwrap();
    eventually(LIMIT, || link.try_part().unwrap() == Tried::Taken);
    // before the grant there is no socket
    let early = Capability {
        lease: id(1),
        epoch: id(2),
        host: 0,
        token: "0".repeat(64),
    };
    assert!(matches!(claim_soon(&r, &early), Err(ClaimError::NoOffer)));
    link.grant().unwrap();
    let cap = offer(&mut link, &id(1), 1, LIMIT);
    let wrong = |f: &dyn Fn(&mut Capability)| {
        let mut c = cap.clone();
        f(&mut c);
        claim_soon(&r, &c).map(|_| ()).unwrap_err()
    };
    assert!(matches!(
        wrong(&|c| c.token = "1".repeat(64)),
        ClaimError::NoOffer
    ));
    assert!(matches!(
        wrong(&|c| c.epoch = id(3)),
        ClaimError::Refused(Refusal::Mismatch)
    ));
    assert!(matches!(
        wrong(&|c| c.host = 1),
        ClaimError::Refused(Refusal::Mismatch)
    ));
    assert!(matches!(wrong(&|c| c.lease = id(4)), ClaimError::NoOffer));
    // the real one still works, once
    let held = claim_soon(&r, &cap).unwrap();
    assert_eq!(link.outcome(1, Instant::now() + LIMIT), Handoff::Acked);
    let a = held.authority();
    assert_eq!(
        (a.lease.as_str(), a.epoch.as_str(), a.host),
        (id(1).as_str(), id(2).as_str(), 0)
    );
    assert!(matches!(claim_soon(&r, &cap), Err(ClaimError::NoOffer)));
    assert_eq!(
        link.cancel(1),
        Handoff::Unknown("its outcome was taken earlier".into())
    );
    // expiry
    let late = offer(&mut link, &id(1), 2, Duration::ZERO);
    assert_eq!(link.outcome(2, Instant::now() + LIMIT), Handoff::Expired);
    assert!(matches!(claim_soon(&r, &late), Err(ClaimError::NoOffer)));
    // cancel
    let gone = offer(&mut link, &id(1), 3, LIMIT);
    assert_eq!(link.cancel(3), Handoff::Cancelled);
    assert!(matches!(claim_soon(&r, &gone), Err(ClaimError::NoOffer)));
    // a claimed token id is not offered again
    assert!(link.offer(&id(1), &id(2), 1, LIMIT).is_err());
    drop(link);
    t.join().unwrap().unwrap();
    // the holder keeps its part, and the record, after the anchor ended
    assert!(!is_free(r.gpu()) && r.roots.record_path(&id(1)).exists());
    drop(held);
    eventually(LIMIT, || is_free(r.gpu()) && is_free(&r.lease_lock()));
}

/// A cancel racing a claim, 50 rounds: exactly one of them wins, and the claim's outcome is what the cancel reports.
#[test]
fn cancel_against_claim() {
    let r = Remote::new(0);
    let (mut link, t) = r.granted(&id(1));
    let (mut cancelled, mut claimed) = (0, 0);
    for round in 1..=50 {
        let cap = offer(&mut link, &id(1), round, LIMIT);
        let roots = r.roots.clone();
        let claimant = std::thread::spawn(move || claim(&roots, &cap, Instant::now() + LIMIT));
        let cancel = link.cancel(round);
        let got = claimant.join().unwrap();
        match (cancel, got) {
            (Handoff::Cancelled, Err(ClaimError::NoOffer)) => cancelled += 1,
            (Handoff::Acked, Ok(_)) => claimed += 1,
            (c, g) => panic!("round {round}: {c:?} and {:?}", g.map(|_| ())),
        }
    }
    assert_eq!(cancelled + claimed, 50);
    drop(link);
    t.join().unwrap().unwrap();
}

/// The claimed descriptors prove the lease; fresh opens of the record or the GPU lock, or another host's roots, do
/// not.
#[test]
fn verify_remote_is_ownership_not_inodes() {
    let r = Remote::new(0);
    let (mut link, t) = r.granted(&id(1));
    let cap = offer(&mut link, &id(1), 1, LIMIT);
    let held = claim_soon(&r, &cap).unwrap();
    let fds = |slot| held.fd_for(slot);
    let a = verify_remote_from(&r.roots, Some(&id(1)), &fds).unwrap();
    assert_eq!(a.hosts.bits(), 0b11);
    assert!(verify_remote_from(&r.roots, Some(&id(5)), &fds).is_err());
    assert!(verify_remote_from(&r.roots, None, &fds).is_err());
    let fresh_record = fs::File::open(r.roots.record_path(&id(1))).unwrap();
    let e = verify_remote_from(&r.roots, Some(&id(1)), &|slot| match slot {
        Slot::Record => Some(std::os::fd::AsRawFd::as_raw_fd(&fresh_record)),
        other => held.fd_for(other),
    })
    .unwrap_err();
    assert_eq!(e, crate::AuthorityError::NotOwned("record".into()));
    let fresh_gpu = fs::File::open(r.gpu()).unwrap();
    let e = verify_remote_from(&r.roots, Some(&id(1)), &|slot| match slot {
        Slot::Gpu(_) => Some(std::os::fd::AsRawFd::as_raw_fd(&fresh_gpu)),
        other => held.fd_for(other),
    })
    .unwrap_err();
    assert_eq!(e, crate::AuthorityError::NotOwned("gpu 0".into()));
    let other_host = AnchorRoots::new(1, r.roots.lease_dir(), r.roots.gpu_lock()).unwrap();
    let e = verify_remote_from(&other_host, Some(&id(1)), &fds).unwrap_err();
    assert!(matches!(e, crate::AuthorityError::BadRecord(_)), "{e:?}");
    drop(link);
    t.join().unwrap().unwrap();
}

/// A fence waits for every holder of the lease lock (an anchor, a claimant), fails closed on a GPU held without it
/// and on a record still held, sweeps stale records and sockets, and turns new anchors away while it holds.
#[test]
fn the_fence_waits_for_holders_and_sweeps() {
    let r = Remote::new(0);
    let (mut link, t) = r.granted(&id(1));
    let cap = offer(&mut link, &id(1), 1, LIMIT);
    let held = claim_soon(&r, &cap).unwrap();
    drop(link);
    t.join().unwrap().unwrap();
    let fence_reply = |wait_ms| {
        let (mut s, t) = r.start_raw();
        let reply = raw_call(&mut s, &fence_req(0, &r.anchor, wait_ms));
        (s, t, reply)
    };
    // the claimant holds the lease lock
    let (_s, t, reply) = fence_reply(50);
    assert_eq!(
        reply,
        Reply::FenceBusy {
            what: "the lease lock".into()
        }
    );
    assert!(matches!(t.join().unwrap(), Err(AnchorError::FenceBusy(_))));
    drop(held);
    // a GPU held without the lease lock
    let gpu = take(r.gpu(), Mode::Exclusive);
    eventually(LIMIT, || is_free(&r.lease_lock()));
    let (_s, t, reply) = fence_reply(LIMIT.as_millis() as u64);
    assert_eq!(
        reply,
        Reply::FenceBusy {
            what: "the gpu lock".into()
        }
    );
    assert!(t.join().unwrap().is_err());
    drop(gpu);
    // a record still held by someone
    let stale = r.roots.record_path(&id(7));
    fs::write(&stale, "").unwrap();
    let record = take(&stale, Mode::Exclusive);
    eventually(LIMIT, || is_free(r.gpu()));
    let (_s, t, reply) = fence_reply(LIMIT.as_millis() as u64);
    assert!(
        matches!(reply, Reply::FenceBusy { ref what } if what.contains("record")),
        "{reply:?}"
    );
    assert!(t.join().unwrap().is_err());
    drop(record);
    // stale debris: a record (the claimant's, now unheld) and a socket file
    fs::write(r.roots.sock_path(&id(8)), "").unwrap();
    // a concurrent fork in another test may hold a copy of a lock for a moment
    eventually(LIMIT, || {
        is_free(&stale) && is_free(r.gpu()) && is_free(&r.lease_lock())
    });
    let (s, t, reply) = fence_reply(LIMIT.as_millis() as u64);
    assert_eq!(reply, Reply::Fenced);
    assert_eq!(fs::read_dir(r.roots.grants_dir()).unwrap().count(), 0);
    assert_eq!(fs::read_dir(r.roots.sock_dir()).unwrap().count(), 0);
    assert!(!is_free(r.gpu()) && !is_free(&r.lease_lock()));
    // a new anchor meanwhile is fenced
    let (mut other, ot) = r.start_raw();
    assert_eq!(
        raw_call(&mut other, &hello(&id(3), 0, 0b01, &r.anchor)),
        Reply::Refused {
            reason: Refusal::Fenced
        }
    );
    assert!(ot.join().unwrap().is_err());
    // released by its link's end
    drop(s);
    t.join().unwrap().unwrap();
    eventually(LIMIT, || is_free(r.gpu()) && is_free(&r.lease_lock()));
}

/// Expiry is told to the broker as an event, while it waits for something else.
#[test]
fn events_are_queued_while_a_reply_is_awaited() {
    let r = Remote::new(0);
    let (mut link, t) = r.granted(&id(1));
    // expired at once: the anchor reports it before it reads the next request
    let _ = offer(&mut link, &id(1), 1, Duration::ZERO);
    let _ = offer(&mut link, &id(1), 2, LIMIT);
    assert_eq!(link.outcome(1, Instant::now()), Handoff::Expired);
    assert_eq!(link.cancel(2), Handoff::Cancelled);
    drop(link);
    t.join().unwrap().unwrap();
}

/// `Identify` answers what the anchor measures (its lease lock made once, then the same file); `Hello` and `Fence`
/// need exactly that identity, measured on the lease lock descriptor they take: another boot, other paths, a lease
/// directory or lease lock made anew, or none at all is `WrongAnchor`, and nothing is created or locked.
#[test]
fn hello_and_fence_need_the_measured_anchor() {
    let r = Remote::new(0);
    // over a link, the same identity as measured locally, again and again
    for _ in 0..2 {
        let (mut link, t) = r.start();
        assert_eq!(link.identify().unwrap(), r.anchor);
        drop(link);
        t.join().unwrap().unwrap();
    }
    assert!(is_free(&r.lease_lock()));
    // a link that reaches host 0's anchor as host 1's identification is refused
    let (mut link, t) = r.start_as(1);
    assert!(link.identify().unwrap_err().why.contains("WrongHost"));
    assert!(t.join().unwrap().is_err());

    let refused = |req: Request| {
        let before = tree(r.roots.lease_dir());
        let (mut s, t) = r.start_raw();
        assert_eq!(
            raw_call(&mut s, &req),
            Reply::Refused {
                reason: Refusal::WrongAnchor
            },
            "{req:?}"
        );
        assert!(matches!(
            t.join().unwrap(),
            Err(AnchorError::Refused(Refusal::WrongAnchor))
        ));
        assert_eq!(tree(r.roots.lease_dir()), before, "{req:?}");
        // (a probe makes a missing lock file: only probe one that exists)
        assert!(!r.lease_lock().exists() || is_free(&r.lease_lock()));
        assert!(is_free(r.gpu()));
    };
    let changed = |f: &dyn Fn(&mut AnchorId)| {
        let mut a = r.anchor.clone();
        f(&mut a);
        a
    };
    let others = [
        changed(&|a| a.boot = "11111111-2222-3333-4444-555555555555".into()),
        changed(&|a| a.lease_dir_id.ino += 1),
        changed(&|a| a.lease_lock_id.ino += 1),
        changed(&|a| a.lease_lock_id.dev += 1),
        changed(&|a| a.gpu_lock = "/elsewhere/gpu.lock".into()),
        changed(&|a| a.lease_dir = "/elsewhere/lease".into()),
        changed(&|a| a.machine = "3".repeat(64)),
        changed(&|a| a.volume = "3".repeat(64)),
    ];
    for other in &others {
        refused(hello(&id(1), 0, 0b01, other));
        refused(fence_req(0, other, 0));
    }
    // the lease lock made anew since the identity was measured
    let lease_lock = r.lease_lock();
    fs::remove_file(&lease_lock).unwrap();
    refused(hello(&id(1), 0, 0b01, &r.anchor));
    refused(fence_req(0, &r.anchor, 0));
    assert!(
        !lease_lock.exists(),
        "a missing lease lock is never made by Hello or Fence"
    );
    fs::write(&lease_lock, "").unwrap();
    refused(hello(&id(1), 0, 0b01, &r.anchor));
    refused(fence_req(0, &r.anchor, 0));
    // its new identity, measured again, binds
    let renewed = r.roots.identify().unwrap();
    assert_ne!(renewed, r.anchor);
    let (mut link, t) = r.start();
    link.hello(&id(1), &id(2), 0b01, "none", None, &renewed)
        .unwrap()
        .unwrap();
    drop(link);
    t.join().unwrap().unwrap();
}

/// The recorded identity of an anchor measured in a boot before this one: what a managed epoch's journal holds for
/// a host that rebooted since begin (its boot session and device numbers differ from a measurement now).
pub(crate) fn before_reboot(a: &AnchorId) -> AnchorId {
    let mut old = a.clone();
    old.boot = "11111111-2222-3333-4444-555555555555".into();
    old.lease_dir_id.dev += 1;
    old.lease_lock_id.dev += 1;
    old
}

/// `reboot_of` holds only for the recorded identity in another boot: host, machine, volume, both paths and both
/// inode numbers equal; the devices may differ. Same boot, or any other difference, is refused and named.
#[test]
fn a_reboot_is_the_recorded_anchor_in_another_boot() {
    let mut now = fake_anchor(1);
    now.boot = "11111111-2222-3333-4444-666666666666".into();
    let recorded = before_reboot(&now);
    assert_eq!(now.reboot_of(&recorded), Ok(()));
    let mut same_devs = recorded.clone();
    same_devs.lease_dir_id.dev = now.lease_dir_id.dev;
    same_devs.lease_lock_id.dev = now.lease_lock_id.dev;
    assert_eq!(now.reboot_of(&same_devs), Ok(()));
    let e = now.reboot_of(&now).unwrap_err();
    assert!(e.contains("did not reboot"), "{e}");
    type Change = fn(&mut AnchorId);
    let cases: [(&str, Change); 7] = [
        ("host index", |a| a.host = 2),
        ("machine", |a| a.machine = "3".repeat(64)),
        ("state volume", |a| a.volume = "3".repeat(64)),
        ("lease directory path", |a| {
            a.lease_dir = "/elsewhere/lease".into()
        }),
        ("GPU lock path", |a| {
            a.gpu_lock = "/elsewhere/gpu.lock".into()
        }),
        ("lease directory (another inode)", |a| {
            a.lease_dir_id.ino += 1
        }),
        ("lease lock file (another inode)", |a| {
            a.lease_lock_id.ino += 1
        }),
    ];
    for (what, f) in cases {
        for base in [&recorded, &now] {
            let mut m = now.clone();
            f(&mut m);
            let e = m.reboot_of(base).unwrap_err();
            assert!(
                e.contains(what) && e.contains("not the recorded anchor"),
                "{what}: {e}"
            );
        }
    }
    // a malformed identity never even reaches the comparison
    let mut bad = now.clone();
    bad.machine = "short".into();
    assert!(bad.check().is_err());
}

/// `Measure` answers what `Identify` does but makes nothing: a missing lease lock is refused (`WrongAnchor`) and
/// left missing. A fence given the identity a rebooted host's anchor measures now fences it; given the recorded one
/// (of the older boot) it is refused, as a plain end is.
#[test]
fn measure_makes_nothing_and_a_rebooted_host_is_fenced_as_measured() {
    let r = Remote::new(0);
    let (mut link, t) = r.start();
    assert_eq!(link.measure_by(Instant::now() + LIMIT).unwrap(), r.anchor);
    t.join().unwrap().unwrap();

    let recorded = before_reboot(&r.anchor);
    let (mut link, t) = r.start();
    let e = link.fence(Instant::now() + LIMIT, &recorded).unwrap_err();
    assert!(e.why.contains("WrongAnchor"), "{e}");
    assert!(matches!(
        t.join().unwrap(),
        Err(AnchorError::Refused(Refusal::WrongAnchor))
    ));
    let (mut link, t) = r.start();
    let measured = link.measure_by(Instant::now() + LIMIT).unwrap();
    t.join().unwrap().unwrap();
    measured.reboot_of(&recorded).unwrap();
    let (mut fence, t) = r.start();
    fence.fence(Instant::now() + LIMIT, &measured).unwrap();
    assert!(!is_free(r.gpu()), "the fence holds the GPU lock");
    drop(fence);
    t.join().unwrap().unwrap();

    fs::remove_file(r.lease_lock()).unwrap();
    let before = tree(r.roots.lease_dir());
    let (mut link, t) = r.start();
    let e = link.measure_by(Instant::now() + LIMIT).unwrap_err();
    assert!(e.why.contains("WrongAnchor"), "{e}");
    assert!(t.join().unwrap().is_err());
    assert_eq!(tree(r.roots.lease_dir()), before);
    assert!(!r.lease_lock().exists());
}

/// Mixed wire versions fail closed both ways: an anchor refuses a frame of version 1 (a broker of an older build)
/// and makes nothing; a broker refuses an anchor's reply of version 1.
#[test]
fn a_peer_of_another_wire_version_is_refused_both_ways() {
    use std::io::{Read, Write};
    let r = Remote::new(0);
    fs::remove_file(r.lease_lock()).unwrap();
    let before = tree(r.roots.lease_dir());
    let (mut s, t) = r.start_raw();
    let body = br#"{"v":1,"m":{"identify":{"host":0}}}"#;
    s.write_all(&(body.len() as u32).to_be_bytes()).unwrap();
    s.write_all(body).unwrap();
    assert!(matches!(t.join().unwrap(), Err(AnchorError::Link(_))));
    let mut rest = Vec::new();
    let _ = s.read_to_end(&mut rest);
    assert!(rest.is_empty(), "the anchor answered an older peer");
    assert_eq!(tree(r.roots.lease_dir()), before);

    let (broker, mut anchor) = tcp_pair();
    broker.set_read_timeout(Some(LIMIT)).unwrap();
    let old = std::thread::spawn(move || {
        let _: Request = read_frame(&mut anchor).unwrap();
        let reply = serde_json::json!({"v": 1, "m": {"identity": {"anchor": fake_anchor(0)}}});
        let body = serde_json::to_vec(&reply).unwrap();
        anchor
            .write_all(&(body.len() as u32).to_be_bytes())
            .unwrap();
        anchor.write_all(&body).unwrap();
    });
    let mut link = AnchorLink::new(0, Box::new(broker));
    let e = link.identify_by(Instant::now() + LIMIT).unwrap_err();
    assert!(e.why.contains("version 1"), "{e}");
    old.join().unwrap();
}

/// A fence paused between measuring its pinned lease directory and locking it, while that directory is retired
/// (renamed away, as an end's witness removal does) and a successor's begin makes a new one at its name, with records
/// and sockets of its own: resumed, the fence finds the name no longer its pinned directory and refuses
/// (`WrongAnchor`), sweeping nothing in the successor nor in the retired directory.
#[test]
fn a_delayed_fence_never_acts_on_a_successor_lease_directory() {
    use std::ops::ControlFlow;
    use std::sync::mpsc;
    let r = Remote::new(0);
    let (at_tx, at_rx) = mpsc::channel::<()>();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let (broker, mut end) = tcp_pair();
    broker.set_read_timeout(Some(LIMIT)).unwrap();
    let roots = r.roots.clone();
    let anchor = std::thread::spawn(move || {
        crate::serve_hooked(&roots, &mut end, |s| {
            if s == "FenceMeasured" {
                at_tx.send(()).unwrap();
                go_rx.recv_timeout(LIMIT).unwrap();
            }
            ControlFlow::Continue(())
        })
    });
    let want = r.anchor.clone();
    let fencer = std::thread::spawn(move || {
        let mut link = AnchorLink::new(0, Box::new(broker));
        let got = link.fence(Instant::now() + LIMIT, &want);
        (got, link)
    });
    at_rx.recv_timeout(LIMIT).unwrap();
    let lease = r.roots.lease_dir().to_owned();
    let retired = lease.with_file_name("lease.retired.1.2");
    fs::rename(&lease, &retired).unwrap();
    fs::create_dir(&lease).unwrap();
    fs::write(lease.join("lease.lock"), "").unwrap();
    for d in ["grants", "sock"] {
        fs::create_dir(lease.join(d)).unwrap();
        fs::write(lease.join(d).join(id(7)), "").unwrap();
    }
    fs::create_dir(retired.join("grants")).unwrap();
    fs::write(retired.join("grants").join(id(8)), "").unwrap();
    let (successor, old) = (tree(&lease), tree(&retired));
    go_tx.send(()).unwrap();
    let (got, link) = fencer.join().unwrap();
    let e = got.unwrap_err();
    assert!(e.why.contains("WrongAnchor"), "{e}");
    drop(link);
    assert!(matches!(
        anchor.join().unwrap(),
        Err(AnchorError::Refused(Refusal::WrongAnchor))
    ));
    assert_eq!(tree(&lease), successor, "the successor was touched");
    assert_eq!(tree(&retired), old, "the retired directory was swept");
    assert!(is_free(r.gpu()));
}
