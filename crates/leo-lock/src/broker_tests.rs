//! The broker's side against scripted fake anchors (threads speaking the protocol over TCP) and real anchors in
//! threads: roots with remote hosts, refusals, all-or-nothing with a busy or vanished remote host (also across two
//! remote hosts), records and authority of a grant with a remote host, outcomes after a link's end, and the epoch end
//! failing closed (a missing, busy, misrouted or vanished fence; one busy fence among two).
//!
//! Other tests in this binary fork: a child between `fork` and `exec` holds a copy of this process's descriptors for
//! a moment. The journal lock after `begin` and every lock a probe is about to see free are waited for (bounded), and
//! an admission that meets such a copy of the journal lock is tried again with fresh fakes.

use std::fs;
use std::path::PathBuf;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::admission::{AdmissionRoots, HostLock};
use crate::admission_tests::{LIMIT, hosts, is_free, scope, take};
use crate::anchor_tests::{Remote, tcp_pair};
use crate::authority::{GrantRecord, verify_from};
use crate::broker::{AnchorLink, EndError, Handoff, end_epoch};
use crate::lease_fd::Mode;
use crate::scope::{Scope, Timed};
use crate::testutil::{
    Scratch, begin_managed, end_unfenced, epoch_roots, eventually, fake_anchor, lock_soon,
};
use crate::wire::{Reply, Request, read_frame, write_frame};
use crate::{Admission, AdmissionError, BeginParams, BootId, Epoch, EpochError, Grant, Status};

const BOOT: &str = "11111111-2222-3333-4444-555555555555";

/// Scratch roots with remote hosts and a local lock host, a simulated host (`Remote`) per remote host, and a
/// committed managed epoch bound to their measured anchors, ended on drop.
struct Rfx {
    s: Scratch,
    adm: Admission,
    remotes: Vec<Remote>,
}

impl Rfx {
    /// Host 0 remote, host 1 the lock host.
    fn new() -> Rfx {
        Rfx::with(1)
    }

    /// Hosts 0 to `lock_host - 1` remote, host `lock_host` the lock host.
    fn with(lock_host: u32) -> Rfx {
        let fx = Rfx::unbegun(lock_host);
        let anchors = fx.remotes.iter().map(|r| r.anchor.clone()).collect();
        begin_managed(&fx.adm, 1, anchors);
        fx.settle();
        fx
    }

    /// [`Rfx::with`] without an epoch.
    fn unbegun(lock_host: u32) -> Rfx {
        let s = Scratch::new();
        let roots = epoch_roots(s.path());
        fs::create_dir(s.path().join("admission")).unwrap();
        let state = s.path().join("state");
        let mut host_locks = vec![HostLock::Remote; lock_host as usize];
        host_locks.push(HostLock::Local(state.join("gpu.lock")));
        let aroots = AdmissionRoots::with_hosts(
            &roots,
            &s.path().join("admission"),
            &state.join("timed.lock"),
            &host_locks,
            lock_host,
        )
        .unwrap();
        let adm = Admission::new(Epoch::new(roots, BootId::parse(BOOT).unwrap()), aroots);
        let remotes = (0..lock_host).map(Remote::new).collect();
        Rfx { s, adm, remotes }
    }

    /// A fork that copied the exclusive journal lock during `begin` holds it until its exec.
    fn settle(&self) {
        let journal = self.adm.epoch().roots().journal_dir().to_owned();
        eventually(LIMIT, || {
            crate::journal::lock_shared(&journal).unwrap().is_some()
        });
    }

    fn local_gpu(&self) -> PathBuf {
        self.s.path().join("state/gpu.lock")
    }

    fn live_tickets(&self) -> usize {
        self.adm
            .queue_snapshot()
            .unwrap()
            .iter()
            .filter(|e| e.2)
            .count()
    }

    fn locals_free(&self) -> bool {
        is_free(&self.local_gpu()) && is_free(self.adm.roots().timed_lock())
    }

    /// Nothing held on the lock host and nothing queued (a fork's copy of a ticket lock may linger a moment).
    fn assert_clean(&self) {
        eventually(LIMIT, || self.locals_free() && self.live_tickets() == 0);
    }

    /// Admits `sc` within `within` with one fresh fake anchor per script (`(host, script)`) and per attempt; an
    /// attempt that meets a fork's copy of the journal lock (a transition in progress) is tried again, bounded.
    fn admit(
        &self,
        sc: Scope,
        within: Duration,
        scripts: &[(u32, Vec<Option<Reply>>)],
    ) -> (Result<Grant, AdmissionError>, Vec<JoinHandle<Vec<Request>>>) {
        let limit = Instant::now() + LIMIT;
        loop {
            let (links, threads): (Vec<_>, Vec<_>) =
                scripts.iter().map(|(h, s)| fake_as(*h, s.clone())).unzip();
            let r = self
                .adm
                .admit_remote(sc, Instant::now() + within, || false, links);
            if matches!(r, Err(AdmissionError::TransitionInProgress)) && Instant::now() < limit {
                for t in threads {
                    t.join().unwrap();
                }
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
            return (r, threads);
        }
    }
}

impl Drop for Rfx {
    fn drop(&mut self) {
        if !std::thread::panicking() && self.adm.epoch().status() != Status::NoEpoch {
            end_unfenced(self.adm.epoch());
        }
    }
}

/// A fake anchor of host `host`: each request gets the next scripted reply; `None` ends the link there, without
/// waiting for another request. Past the script it reads until the link ends. Returns the requests it got.
fn fake_as(host: u32, script: Vec<Option<Reply>>) -> (AnchorLink, JoinHandle<Vec<Request>>) {
    let (broker, mut anchor) = tcp_pair();
    let t = std::thread::spawn(move || {
        anchor.set_read_timeout(Some(LIMIT)).unwrap();
        let mut got = Vec::new();
        for step in script {
            let Some(reply) = step else {
                return got;
            };
            let Ok(req) = read_frame::<Request>(&mut anchor) else {
                return got;
            };
            got.push(req);
            write_frame(&mut anchor, &reply).unwrap();
        }
        while let Ok(req) = read_frame::<Request>(&mut anchor) {
            got.push(req);
        }
        got
    });
    (AnchorLink::new(host, Box::new(broker)), t)
}

fn fake(script: Vec<Option<Reply>>) -> (AnchorLink, JoinHandle<Vec<Request>>) {
    fake_as(0, script)
}

fn granting() -> Vec<Option<Reply>> {
    vec![Some(Reply::Ready), Some(Reply::Taken), Some(Reply::Granted)]
}

fn joined(threads: Vec<JoinHandle<Vec<Request>>>) -> Vec<Vec<Request>> {
    threads.into_iter().map(|t| t.join().unwrap()).collect()
}

mod check_share {
    use super::*;
    use crate::lease_fd::LeaseFd;
    use std::os::fd::AsRawFd;

    /// Like check-lock.pl with the offset at its final newline, and timed-lock.pl.
    fn hold(fx: &Rfx) -> (fs::File, LeaseFd) {
        let timed = fx.adm.roots().timed_lock();
        let path = timed.with_file_name("check.lock");
        fs::write(&path, "\n").unwrap();
        let file = fs::File::open(&path).unwrap();
        assert!(crate::gpu::try_flock_op(&file, &path, libc::LOCK_EX).unwrap());
        (file, take(timed, Mode::Shared))
    }

    #[test]
    fn check_share_rechecks_the_queue_after_the_peer_try_before_commit() {
        use crate::queue;
        let fx = Rfx::new();
        let (check, timed) = hold(&fx);
        let share = scope(hosts(&[0]), Timed::None);
        let dir = fx.adm.roots().queue_dir();
        fs::create_dir_all(&dir).unwrap();
        let mutex = take(&fx.adm.roots().mutex_path(), Mode::Exclusive);
        let first = queue::create(&dir, &scope(hosts(&[0, 1]), Timed::Exclusive)).unwrap();
        let next = queue::create(&dir, &share).unwrap();
        drop(mutex);
        let (broker, mut anchor) = tcp_pair();
        let worker = std::thread::spawn(move || {
            anchor.set_read_timeout(Some(LIMIT)).unwrap();
            assert!(matches!(
                read_frame::<Request>(&mut anchor).unwrap(),
                Request::Hello { .. }
            ));
            write_frame(&mut anchor, &Reply::Ready).unwrap();
            assert!(matches!(
                read_frame::<Request>(&mut anchor).unwrap(),
                Request::Try
            ));
            // The first waiter dies while the peer takes the GPU, leaving a dead file.
            first.leave(false);
            eventually(LIMIT, || !queue::list(&dir).unwrap()[0].live);
            write_frame(&mut anchor, &Reply::Taken).unwrap();
            if let Ok(Request::Grant) = read_frame::<Request>(&mut anchor) {
                write_frame(&mut anchor, &Reply::Granted).unwrap();
                return true;
            }
            false
        });
        let link = AnchorLink::new(0, Box::new(broker));
        let result =
            fx.adm
                .try_check_share(share, check.as_raw_fd(), timed.as_raw_fd(), vec![link]);
        assert!(
            !worker.join().unwrap(),
            "granted over a newly eligible peer request"
        );
        assert!(
            matches!(result, Err(AdmissionError::Timeout { waiting_for }) if waiting_for == format!("ticket {}", next.seq))
        );
        drop((next, check, timed));
        fx.assert_clean();
    }

    #[test]
    fn check_share_timed_waiter_leaves_during_grant_next_peer_runs_before_check_ends() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let fx = Rfx::new();
        let peer = &fx.remotes[0];
        let (check, timed) = hold(&fx);
        let stop = AtomicBool::new(false);
        let share = scope(hosts(&[0]), Timed::None);
        std::thread::scope(|s| {
            let (link, first_anchor) = peer.start();
            let first = s.spawn(|| {
                fx.adm.admit_remote(
                    scope(hosts(&[0, 1]), Timed::Exclusive),
                    Instant::now() + LIMIT,
                    || stop.load(Ordering::SeqCst),
                    vec![link],
                )
            });
            eventually(LIMIT, || fx.live_tickets() == 1);
            let (link, next_anchor) = peer.start();
            let next = s.spawn(|| {
                fx.adm
                    .admit_remote(share, Instant::now() + LIMIT, || false, vec![link])
            });
            eventually(LIMIT, || fx.live_tickets() == 2);
            let (link, anchor) = peer.start();
            let attempt = |links| {
                fx.adm
                    .try_check_share(share, check.as_raw_fd(), timed.as_raw_fd(), links)
            };
            let grant = attempt(vec![link]).unwrap();
            stop.store(true, Ordering::SeqCst);
            assert!(matches!(
                first.join().unwrap(),
                Err(AdmissionError::Stopped)
            ));
            first_anchor.join().unwrap().unwrap();
            assert!(!next.is_finished() && !is_free(peer.gpu()));
            drop(grant);
            anchor.join().unwrap().unwrap();
            assert!(matches!(attempt(vec![]), Err(AdmissionError::Io(_))));
            let turn = next.join().unwrap().unwrap();
            assert_eq!(turn.scope(), share);
            assert!(!is_free(peer.gpu()) && !is_free(fx.adm.roots().timed_lock()));
            drop(turn);
            next_anchor.join().unwrap().unwrap();
        });
        drop((check, timed));
        fx.assert_clean();
    }
    #[test]
    fn check_share_passes_a_waiting_timed_run_and_it_gets_the_next_turn_even_on_loss() {
        for lost in [false, true] {
            let fx = Rfx::new();
            let peer = &fx.remotes[0];
            let (check, timed) = hold(&fx);
            let gate = fx.adm.roots().timed_lock().with_extension("lock.gate");
            let gated = || LeaseFd::try_lock(&gate, Mode::Shared).unwrap().is_none();
            let exclusive = scope(hosts(&[0, 1]), Timed::Exclusive);
            let share = scope(hosts(&[0]), Timed::None);
            let (link, waiter_anchor) = peer.start();
            let adm = fx.adm.clone();
            let waiter = std::thread::spawn(move || {
                adm.admit_remote(exclusive, Instant::now() + LIMIT, || false, vec![link])
            });
            eventually(LIMIT, || fx.live_tickets() == 1 && gated());
            // The regular immediate request still queues behind this ticket.
            let (link, ordinary) = peer.start();
            let result = fx
                .adm
                .admit_remote(share, Instant::now(), || false, vec![link]);
            assert!(
                matches!(result, Err(AdmissionError::Timeout { waiting_for }) if waiting_for.starts_with("ticket "))
            );
            ordinary.join().unwrap().unwrap();
            let (stream, share_anchor) = peer.start_raw();
            let cut = stream.try_clone().unwrap();
            let link = AnchorLink::new(0, Box::new(stream));
            let grant = fx
                .adm
                .try_check_share(share, check.as_raw_fd(), timed.as_raw_fd(), vec![link])
                .unwrap();
            assert_eq!(grant.scope(), share);
            assert!(!is_free(peer.gpu()) && gated() && !waiter.is_finished());
            if lost {
                cut.shutdown(std::net::Shutdown::Both).unwrap();
            }
            drop(cut);
            drop(grant);
            share_anchor.join().unwrap().unwrap();
            eventually(LIMIT, || is_free(peer.gpu()));
            assert!(gated() && !waiter.is_finished());
            drop((timed, check));
            let next = waiter.join().unwrap().unwrap();
            assert_eq!(next.scope(), exclusive);
            assert!(!fx.locals_free() && !is_free(peer.gpu()));
            drop(next);
            waiter_anchor.join().unwrap().unwrap();
            fx.assert_clean();
        }
    }

    #[test]
    fn check_share_never_waits_on_a_mutex_gpu_or_drain_and_cannot_retry() {
        for busy in ["mutex", "gpu", "drain"] {
            let fx = Rfx::new();
            let (check, timed) = hold(&fx);
            let roots = fx.adm.roots();
            let path = match busy {
                "mutex" => roots.mutex_path(),
                "gpu" => fx.remotes[0].gpu().to_owned(),
                _ => roots
                    .epoch()
                    .journal_dir()
                    .join(crate::journal::JOURNAL_GATE),
            };
            let held = take(&path, Mode::Exclusive);
            let share = scope(hosts(&[0]), Timed::None);
            let attempt = |links| {
                fx.adm
                    .try_check_share(share, check.as_raw_fd(), timed.as_raw_fd(), links)
            };
            let (link, anchor) = fake(vec![
                Some(Reply::Ready),
                Some(Reply::Busy {
                    what: "gpu 0".into(),
                }),
            ]);
            let result = attempt(vec![link]);
            let requests = anchor.join().unwrap();
            match busy {
                "drain" => assert!(matches!(result, Err(AdmissionError::TransitionPending))),
                _ => assert!(matches!(result, Err(AdmissionError::Timeout { .. }))),
            }
            assert_eq!(
                requests
                    .iter()
                    .filter(|r| matches!(r, Request::Try))
                    .count(),
                usize::from(busy == "gpu")
            );
            drop(held);
            assert!(matches!(attempt(vec![]), Err(AdmissionError::Io(_))));
            drop((timed, check));
            fx.assert_clean();
        }
    }
}
/// Roots with remote hosts: the lock host must be local, local paths are checked as before.
#[test]
fn roots_with_remote_hosts() {
    let s = Scratch::new();
    let roots = epoch_roots(s.path());
    fs::create_dir(s.path().join("admission")).unwrap();
    let timed = s.path().join("state/timed.lock");
    let gpu = HostLock::Local(s.path().join("state/gpu1.lock"));
    let make = |hosts: &[HostLock], lock_host| {
        AdmissionRoots::with_hosts(
            &roots,
            &s.path().join("admission"),
            &timed,
            hosts,
            lock_host,
        )
    };
    let r = make(&[HostLock::Remote, gpu.clone()], 1).unwrap();
    assert_eq!(
        (r.remote_hosts(), r.gpu_lock(0), r.host_count()),
        (1, None, 2)
    );
    assert!(r.gpu_lock(1).is_some());
    assert!(make(&[HostLock::Remote, gpu.clone()], 0).is_err());
    assert!(make(&[HostLock::Remote, HostLock::Local(timed.clone())], 1).is_err());
    assert!(make(&[HostLock::Remote, HostLock::Remote, gpu], 2).is_ok());
}

/// A remote scope needs one link per remote host; without, it is refused before anything is made.
#[test]
fn a_remote_scope_needs_its_anchors() {
    let fx = Rfx::new();
    let e = fx
        .adm
        .admit(
            scope(hosts(&[0]), Timed::None),
            Instant::now() + LIMIT,
            || false,
        )
        .unwrap_err();
    assert!(matches!(e, AdmissionError::Unsupported(_)), "{e}");
    assert_eq!(
        fs::read_dir(fx.adm.roots().admission_dir())
            .unwrap()
            .count(),
        0
    );
    // a link for a host that is not a remote host of the scope
    let (link, t) = fake(vec![]);
    let e = fx
        .adm
        .admit_remote(
            scope(hosts(&[1]), Timed::None),
            Instant::now() + LIMIT,
            || false,
            vec![link],
        )
        .unwrap_err();
    assert!(matches!(e, AdmissionError::InvalidScope(_)), "{e}");
    assert!(t.join().unwrap().is_empty(), "the anchor was spoken to");
}

/// A busy remote GPU drops what the attempt took on the lock host; the request times out holding nothing.
#[test]
fn a_busy_remote_gpu_drops_the_local_locks() {
    let fx = Rfx::new();
    let mut script = vec![Some(Reply::Ready)];
    // tries every 20 ms for 300 ms: plenty of busy replies, then Drop is never asked (nothing was taken)
    script.extend((0..1000).map(|_| {
        Some(Reply::Busy {
            what: "gpu 0".into(),
        })
    }));
    let (r, threads) = fx.admit(
        scope(hosts(&[0, 1]), Timed::Shared),
        Duration::from_millis(300),
        &[(0, script)],
    );
    let e = r.unwrap_err();
    assert!(
        matches!(e, AdmissionError::Timeout { ref waiting_for } if waiting_for == "gpu 0"),
        "{e}"
    );
    let got = joined(threads).remove(0);
    assert!(
        matches!(
            got[0],
            Request::Hello {
                host: 0,
                hosts: 0b11,
                ..
            }
        ),
        "{got:?}"
    );
    assert!(got[1..].iter().all(|r| *r == Request::Try), "{got:?}");
    fx.assert_clean();
}

/// With two remote hosts, a busy second one makes the first drop what it took; once the second frees, the request is
/// granted.
#[test]
fn two_remote_hosts_are_all_or_nothing() {
    let fx = Rfx::with(2);
    let h0 = vec![
        Some(Reply::Ready),
        Some(Reply::Taken),
        Some(Reply::Dropped),
        Some(Reply::Taken),
        Some(Reply::Granted),
    ];
    let h1 = vec![
        Some(Reply::Ready),
        Some(Reply::Busy {
            what: "gpu 1".into(),
        }),
        Some(Reply::Taken),
        Some(Reply::Granted),
    ];
    let (r, threads) = fx.admit(
        scope(hosts(&[0, 1, 2]), Timed::None),
        LIMIT,
        &[(0, h0), (1, h1)],
    );
    let g = r.unwrap();
    let rec = GrantRecord::decode(&fs::read(fx.adm.roots().grant_path(g.id())).unwrap()).unwrap();
    assert_eq!((rec.hosts, rec.remote_hosts), (0b111, 0b011));
    assert!(!is_free(&fx.local_gpu()));
    drop(g);
    let got = joined(threads);
    assert!(matches!(got[0][0], Request::Hello { host: 0, .. }));
    assert!(matches!(got[1][0], Request::Hello { host: 1, .. }));
    use Request as R;
    assert_eq!(got[0][1..], [R::Try, R::Drop, R::Try, R::Grant, R::Done]);
    assert_eq!(got[1][1..], [R::Try, R::Try, R::Grant, R::Done]);
    fx.assert_clean();
}

/// A link that ends during a try is a remote error, with the local locks and the ticket gone.
#[test]
fn a_link_ending_during_a_try_is_an_error() {
    let fx = Rfx::new();
    let (r, threads) = fx.admit(
        scope(hosts(&[0, 1]), Timed::Exclusive),
        LIMIT,
        &[(0, vec![Some(Reply::Ready), None])],
    );
    let e = r.unwrap_err();
    assert!(
        matches!(e, AdmissionError::Remote(ref r) if r.host == 0),
        "{e}"
    );
    joined(threads);
    fx.assert_clean();
    // a refusal at Hello is one too
    let refused = vec![Some(Reply::Refused {
        reason: crate::Refusal::Fenced,
    })];
    let (r, threads) = fx.admit(scope(hosts(&[0]), Timed::None), LIMIT, &[(0, refused)]);
    let e = r.unwrap_err();
    assert!(e.to_string().contains("Fenced"), "{e}");
    joined(threads);
    fx.assert_clean();
}

/// The grant's record names its remote host and holds no lock for it; authority on the lock host checks the local
/// slots only.
#[test]
fn a_grant_with_a_remote_host() {
    let fx = Rfx::new();
    let (r, threads) = fx.admit(
        scope(hosts(&[0, 1]), Timed::None),
        LIMIT,
        &[(0, granting())],
    );
    let g = r.unwrap();
    let rec = GrantRecord::decode(&fs::read(fx.adm.roots().grant_path(g.id())).unwrap()).unwrap();
    assert_eq!((rec.hosts, rec.remote_hosts), (0b11, 0b01));
    let a = verify_from(&fx.adm, Some(g.id()), &|s| g.fd_for(s)).unwrap();
    assert_eq!(a.hosts.bits(), 0b11);
    assert!(!is_free(&fx.local_gpu()));
    let id = g.id().to_owned();
    drop(g);
    let got = joined(threads).remove(0);
    assert!(
        matches!(&got[0], Request::Hello { lease, .. } if *lease == id),
        "{got:?}"
    );
    assert_eq!(&got[1..], &[Request::Try, Request::Grant, Request::Done]);
    fx.assert_clean();
}

impl Rfx {
    /// [`Admission::admit_one_of`] of `cands` within `within`, with fresh fake anchors per attempt as [`Rfx::admit`].
    fn one_of(
        &self,
        cands: &[u32],
        within: Duration,
        scripts: &[(u32, Vec<Option<Reply>>)],
    ) -> (
        Result<crate::OneOf, AdmissionError>,
        Vec<JoinHandle<Vec<Request>>>,
    ) {
        let limit = Instant::now() + LIMIT;
        loop {
            let (links, threads): (Vec<_>, Vec<_>) =
                scripts.iter().map(|(h, s)| fake_as(*h, s.clone())).unzip();
            let r = self
                .adm
                .admit_one_of(cands, Instant::now() + within, || false, links);
            if matches!(r, Err(AdmissionError::TransitionInProgress)) && Instant::now() < limit {
                joined(threads);
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
            return (r, threads);
        }
    }
}

/// The hosts a grant's record names, and which of them are remote.
fn record_hosts(fx: &Rfx, g: &Grant) -> (u32, u32) {
    let rec = GrantRecord::decode(&fs::read(fx.adm.roots().grant_path(g.id())).unwrap()).unwrap();
    (rec.hosts, rec.remote_hosts)
}

/// The local candidate busy: the remote one is taken through its anchor, bound to that host alone, and the grant and
/// both records name only it.
#[test]
fn one_of_takes_the_remote_candidate_when_the_local_one_is_busy() {
    let fx = Rfx::new();
    let busy = take(&fx.local_gpu(), Mode::Exclusive);
    let (r, threads) = fx.one_of(&[1, 0], LIMIT, &[(0, granting())]);
    let o = r.unwrap();
    assert!(o.dropped.is_empty());
    assert_eq!(o.grant.scope(), scope(hosts(&[0]), Timed::None));
    assert_eq!(record_hosts(&fx, &o.grant), (0b01, 0b01));
    let a = verify_from(&fx.adm, Some(o.grant.id()), &|s| o.grant.fd_for(s)).unwrap();
    assert_eq!(a.hosts.bits(), 0b01);
    let id = o.grant.id().to_owned();
    drop(o);
    drop(busy);
    let got = joined(threads).remove(0);
    assert!(
        matches!(&got[0], Request::Hello { lease, host: 0, hosts: 0b01, timed, .. }
            if *lease == id && timed == "none"),
        "{got:?}"
    );
    assert_eq!(&got[1..], &[Request::Try, Request::Grant, Request::Done]);
    fx.assert_clean();
}

/// The local candidate taken: the remote candidate's anchor is told it is over and was never asked for a grant, so it
/// holds nothing (asked to try only when it is preferred, and then busy).
#[test]
fn a_losing_remote_candidate_ends_holding_nothing() {
    let fx = Rfx::new();
    let (r, threads) = fx.one_of(&[1, 0], LIMIT, &[(0, vec![Some(Reply::Ready)])]);
    let o = r.unwrap();
    assert_eq!(record_hosts(&fx, &o.grant), (0b10, 0));
    // the loser's anchor ended before the grant is handed out
    let got = joined(threads).remove(0);
    assert!(matches!(got[0], Request::Hello { hosts: 0b01, .. }));
    assert_eq!(&got[1..], &[Request::Done]);
    drop(o);
    fx.assert_clean();
    let busy = vec![
        Some(Reply::Ready),
        Some(Reply::Busy {
            what: "gpu 0".into(),
        }),
    ];
    let (r, threads) = fx.one_of(&[0, 1], LIMIT, &[(0, busy)]);
    let o = r.unwrap();
    assert_eq!(o.grant.scope().hosts, hosts(&[1]));
    let got = joined(threads).remove(0);
    assert_eq!(&got[1..], &[Request::Try, Request::Done]);
    drop(o);
    fx.assert_clean();
}

/// A remote candidate refused at `Hello`, or whose link ends while it waits, is dropped with its reason; the request
/// goes on with the local one. With no candidate left it is a remote error that leaves nothing behind.
#[test]
fn a_failing_remote_candidate_is_dropped() {
    let fx = Rfx::new();
    let refused = vec![Some(Reply::Refused {
        reason: crate::Refusal::Fenced,
    })];
    let (r, threads) = fx.one_of(&[0, 1], LIMIT, &[(0, refused.clone())]);
    let o = r.unwrap();
    assert_eq!(o.grant.scope().hosts, hosts(&[1]));
    assert_eq!(o.dropped.len(), 1);
    assert_eq!(o.dropped[0].host, 0);
    assert!(o.dropped[0].why.contains("Fenced"), "{:?}", o.dropped);
    joined(threads);
    drop(o);
    fx.assert_clean();
    // the link ends while the local candidate is busy: dropped, and the local one is granted once free
    let mut busy = Some(take(&fx.local_gpu(), Mode::Exclusive));
    let limit = Instant::now() + LIMIT;
    let o = loop {
        let (broker, mut anchor) = tcp_pair();
        let link = AnchorLink::new(0, Box::new(broker));
        let t = std::thread::spawn(move || {
            anchor.set_read_timeout(Some(LIMIT)).unwrap();
            for reply in [
                Reply::Ready,
                Reply::Busy {
                    what: "gpu 0".into(),
                },
            ] {
                let Ok(_) = read_frame::<Request>(&mut anchor) else {
                    return false;
                };
                write_frame(&mut anchor, &reply).unwrap();
            }
            // The second Try proves the broker has consumed Busy and already tried the still-busy local GPU.
            // Closing immediately after writing Busy would let it grant the local candidate on the first pass,
            // before it tried the remote link again and recorded the drop.
            read_frame::<Request>(&mut anchor).is_ok_and(|req| req == Request::Try)
        });
        let r = std::thread::scope(|sc| {
            let w = sc.spawn(|| {
                fx.adm
                    .admit_one_of(&[0, 1], Instant::now() + LIMIT, || false, vec![link])
            });
            eventually(LIMIT, || fx.live_tickets() == 1 || w.is_finished());
            if fx.live_tickets() == 1 {
                // the ticket covers both candidates while they both wait
                let q = fx.adm.queue_snapshot().unwrap();
                assert_eq!(q[0].1, Some(scope(hosts(&[0, 1]), Timed::None)));
                // the anchor's link has ended: the local GPU frees only now
                assert!(
                    t.join().unwrap(),
                    "the broker never retried the busy candidate"
                );
                busy = None;
            }
            w.join().unwrap()
        });
        match r {
            Err(AdmissionError::TransitionInProgress) if Instant::now() < limit => {
                std::thread::sleep(Duration::from_millis(5));
            }
            r => break r.unwrap(),
        }
    };
    assert!(busy.is_none());
    assert_eq!(o.grant.scope().hosts, hosts(&[1]));
    assert_eq!(o.dropped.len(), 1, "{:?}", o.dropped);
    assert_eq!(o.dropped[0].host, 0);
    drop(o);
    fx.assert_clean();
    // only a remote candidate, refused: a remote error
    let (r, threads) = fx.one_of(&[0], LIMIT, &[(0, refused)]);
    let e = r.unwrap_err();
    assert!(
        matches!(e, AdmissionError::Remote(ref r) if r.host == 0),
        "{e}"
    );
    joined(threads);
    fx.assert_clean();
}

/// The remote candidate's link ends in its first try while an earlier request still waits for the local host: the
/// request does not take the free local GPU past that ticket.
#[test]
fn a_dropped_candidate_does_not_let_the_other_pass_an_earlier_ticket() {
    let fx = Rfx::new();
    let queue_dir = fx.adm.roots().queue_dir();
    fs::create_dir(&queue_dir).unwrap();
    let first = crate::queue::create(&queue_dir, &scope(hosts(&[1]), Timed::None)).unwrap();
    let (r, threads) = fx.one_of(
        &[0, 1],
        Duration::from_millis(300),
        &[(0, vec![Some(Reply::Ready), None])],
    );
    let e = r.unwrap_err();
    assert!(
        matches!(&e, AdmissionError::Timeout { waiting_for } if waiting_for == "host 1: ticket 1"),
        "{e}"
    );
    joined(threads);
    first.leave(true);
    fx.assert_clean();
}

/// After the link ends, what became of an offer is unknown: never released.
#[test]
fn an_offer_whose_link_ends_is_unknown() {
    let fx = Rfx::new();
    let mut script = granting();
    script.extend([Some(Reply::Offered { token_id: 1 }), None]);
    let (r, threads) = fx.admit(scope(hosts(&[0]), Timed::None), LIMIT, &[(0, script)]);
    let mut g = r.unwrap();
    let offer = g.offer(0, LIMIT).unwrap();
    assert_eq!((offer.token_id, offer.capability.host), (1, 0));
    assert_eq!(offer.capability.lease, g.id());
    assert!(matches!(
        g.wait_handoff(0, 1, Instant::now() + LIMIT),
        Handoff::Unknown(_)
    ));
    assert!(matches!(g.cancel(0, 1), Handoff::Unknown(_)));
    assert!(matches!(
        g.wait_handoff(1, 1, Instant::now() + LIMIT),
        Handoff::Unknown(_)
    ));
    assert!(g.offer(0, LIMIT).is_err());
    let got = joined(threads).remove(0);
    assert!(
        matches!(got[3], Request::Offer { token_id: 1, .. }),
        "{got:?}"
    );
}

/// The end fails closed, the epoch still committed, on a missing fence, a busy fence, a fence of another host or a
/// fence whose link ends; a fenced host lets it end.
#[test]
fn the_end_fails_closed_without_every_fence() {
    let fx = Rfx::new();
    let soon = || Instant::now() + LIMIT;
    let e = end_epoch(&fx.adm, soon(), || false, Vec::new()).unwrap_err();
    assert!(matches!(e, EndError::Remote(ref r) if r.host == 0), "{e}");
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    let (link, t) = fake(vec![Some(Reply::FenceBusy {
        what: "the lease lock".into(),
    })]);
    assert!(end_epoch(&fx.adm, soon(), || false, vec![link]).is_err());
    assert!(matches!(
        t.join().unwrap()[0],
        Request::Fence { host: 0, .. }
    ));
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    let (link, t) = fake(vec![None]);
    assert!(end_epoch(&fx.adm, soon(), || false, vec![link]).is_err());
    t.join().unwrap();
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    // a link that reaches host 1's anchor as host 0's fence: refused, proves nothing
    let other = Remote::new(1);
    let (link, t) = other.start_as(0);
    let e = end_epoch(&fx.adm, soon(), || false, vec![link]).unwrap_err();
    assert!(e.to_string().contains("WrongHost"), "{e}");
    assert!(t.join().unwrap().is_err());
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    // two fences for one host is not one per remote host
    let (a, ta) = fake(vec![]);
    let (b, tb) = fake(vec![]);
    assert!(end_epoch(&fx.adm, soon(), || false, vec![a, b]).is_err());
    assert!(ta.join().unwrap().is_empty() && tb.join().unwrap().is_empty());
    let (link, t) = fake(vec![Some(Reply::Fenced)]);
    end_epoch(&fx.adm, soon(), || false, vec![link]).unwrap();
    assert_eq!(t.join().unwrap().last(), Some(&Request::Release));
    assert_eq!(fx.adm.epoch().status(), Status::NoEpoch);
}

/// With two remote hosts, a busy second fence fails the end: the first fence is released and the epoch stays
/// committed; once the second host frees, the end goes through.
#[test]
fn one_busy_fence_of_two_releases_the_other() {
    let fx = Rfx::with(2);
    let (r0, r1) = (&fx.remotes[0], &fx.remotes[1]);
    let busy = take(r1.gpu(), Mode::Exclusive);
    let (f0, t0) = r0.start();
    let (f1, t1) = r1.start();
    let e = end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![f1, f0]).unwrap_err();
    assert!(matches!(e, EndError::Remote(ref r) if r.host == 1), "{e}");
    t0.join().unwrap().unwrap();
    assert!(t1.join().unwrap().is_err());
    eventually(LIMIT, || is_free(r0.gpu()) && is_free(&r0.lease_lock()));
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    drop(busy);
    eventually(LIMIT, || is_free(r1.gpu()));
    let (f0, t0) = r0.start();
    let (f1, t1) = r1.start();
    end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![f0, f1]).unwrap();
    t0.join().unwrap().unwrap();
    t1.join().unwrap().unwrap();
    assert_eq!(fx.adm.epoch().status(), Status::NoEpoch);
}

/// The local segment fence: live part holders keep the epoch (the drain times out); a segment lock kept without the
/// journal lock is `SegmentBusy` and the epoch stays committed; with both free the end removes a stale advertisement
/// and sockets.
#[test]
fn the_end_fences_each_local_segment() {
    use crate::admission_tests::{Fixture, segments::resident};
    use crate::segment_tests::KEY;
    let mut fx = Fixture::short();
    let (generation, servers) = resident(&fx, KEY);
    let short = || Instant::now() + Duration::from_millis(300);
    let e = end_epoch(&fx.adm, short(), || false, vec![]).unwrap_err();
    assert!(
        matches!(e, EndError::Epoch(crate::EpochError::Timeout)),
        "{e}"
    );
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    // the holders die and leave their files
    let (s0, s1) = (fx.seg(0), fx.seg(1));
    let ad = fs::read(s0.ad_path()).unwrap();
    drop(servers);
    fs::write(s0.ad_path(), &ad).unwrap();
    drop(std::os::unix::net::UnixListener::bind(s0.sock_path(&generation)).unwrap());
    // a descendant that kept only host 0's users lock
    let users = take(&s0.users_lock(), Mode::Shared);
    let e = end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![]).unwrap_err();
    assert!(matches!(e, EndError::SegmentBusy { host: 0, .. }), "{e}");
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    assert!(s0.ad_path().exists());
    drop(users);
    // a state lock held on host 1
    eventually(LIMIT, || {
        is_free(&s0.users_lock()) && is_free(&s0.state_lock())
    });
    let state = take(&s1.state_lock(), Mode::Exclusive);
    let e = end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![]).unwrap_err();
    assert!(matches!(e, EndError::SegmentBusy { host: 1, .. }), "{e}");
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    drop(state);
    eventually(LIMIT, || is_free(&s1.state_lock()));
    end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![]).unwrap();
    fx.ended();
    assert_eq!(fx.adm.epoch().status(), Status::NoEpoch);
    assert!(!s0.ad_path().exists());
    assert_eq!(fs::read_dir(s0.sock_dir()).unwrap().count(), 0);
}

/// The local segment fence fails closed on an advertisement that names replaced lock files: a descendant may hold the
/// original users lock whose name was replaced.
#[test]
fn the_end_refuses_an_advertisement_of_replaced_segment_lock_files() {
    use crate::admission_tests::{Fixture, segments::resident};
    use crate::segment_tests::KEY;
    let fx = Fixture::short();
    let (_generation, servers) = resident(&fx, KEY);
    let s0 = fx.seg(0);
    let ad = fs::read(s0.ad_path()).unwrap();
    // a descendant holds the original users lock; its name now points at a new file
    let old = fx.s.path().join("users.old");
    fs::rename(s0.users_lock(), &old).unwrap();
    let descendant = take(&old, Mode::Shared);
    // the holders end without a drain: finding the replacement, they leave the advertisement in place
    drop(servers);
    assert_eq!(fs::read(s0.ad_path()).unwrap(), ad);
    let e = end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![]).unwrap_err();
    assert!(matches!(e, EndError::SegmentBusy { host: 0, .. }), "{e}");
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    assert_eq!(fs::read(s0.ad_path()).unwrap(), ad, "nothing swept");
    drop(descendant);
}

/// The end binds to the journal's topology before it drains or fences anything: a guard-only epoch or an admission
/// over other roots (fewer remote hosts, a remote host made local) is `Unbound`, with the epoch untouched; a fence
/// whose link reaches another lease namespace of the same host index is refused (`WrongAnchor`); an end interrupted
/// after `Ending` is resumed only by another fenced end, never by the local recovery.
#[test]
fn the_end_is_bound_to_the_recorded_topology() {
    let soon = || Instant::now() + LIMIT;
    // guard-only
    let fx = Rfx::unbegun(1);
    lock_soon(fx.adm.epoch())
        .begin(BeginParams {
            id: format!("{:032x}", 1),
            since: "2026-12-13T00:00:00Z".into(),
        })
        .unwrap();
    let (link, t) = fx.remotes[0].start();
    let e = end_epoch(&fx.adm, soon(), || false, vec![link]).unwrap_err();
    assert!(matches!(e, EndError::Unbound(_)), "{e}");
    assert!(
        t.join().unwrap().is_ok(),
        "the anchor got a request: the end did not stop before the fence"
    );
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    lock_soon(fx.adm.epoch()).end().unwrap();
    drop(fx);

    let fx = Rfx::new();
    let roots = fx.adm.roots();
    let gpu = fx.local_gpu();
    // a narrower admission: host 0 made local, so no remote fence would be asked for
    let local0 = AdmissionRoots::with_hosts(
        roots.epoch(),
        roots.admission_dir(),
        roots.timed_lock(),
        &[
            HostLock::Local(fx.s.path().join("state/gpu0.lock")),
            HostLock::Local(gpu.clone()),
        ],
        1,
    )
    .unwrap();
    // one host only: the remote host dropped
    let single = AdmissionRoots::with_hosts(
        roots.epoch(),
        roots.admission_dir(),
        roots.timed_lock(),
        &[HostLock::Local(gpu)],
        0,
    )
    .unwrap();
    for narrower in [local0, single] {
        let adm = Admission::new(fx.adm.epoch().clone(), narrower);
        let e = end_epoch(&adm, soon(), || false, vec![]).unwrap_err();
        assert!(matches!(e, EndError::Unbound(_)), "{e}");
        assert_eq!(fx.adm.epoch().status(), Status::Committed);
        assert!(!crate::journal::drain_pending(roots.epoch().journal_dir()).unwrap());
    }
    // the same host index, another lease namespace (another machine or a recreated directory)
    let impostor = Remote::new(0);
    let (link, t) = impostor.start();
    let e = end_epoch(&fx.adm, soon(), || false, vec![link]).unwrap_err();
    assert!(e.to_string().contains("WrongAnchor"), "{e}");
    assert!(t.join().unwrap().is_err());
    assert!(is_free(impostor.gpu()) && is_free(&impostor.lease_lock()));
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    // and an admission through it is refused at Hello
    let (link, t) = impostor.start();
    let e = fx
        .adm
        .admit_remote(
            scope(hosts(&[0, 1]), Timed::None),
            soon(),
            || false,
            vec![link],
        )
        .unwrap_err();
    assert!(e.to_string().contains("WrongAnchor"), "{e}");
    assert!(t.join().unwrap().is_err());
    fx.assert_clean();

    // an end killed after `Ending`: the local recovery and end refuse; a fenced end with the real anchor resumes
    let r0 = &fx.remotes[0];
    let (link, t) = r0.start();
    let e = crate::end_epoch_hooked(
        &fx.adm,
        soon(),
        || false,
        vec![link],
        vec![],
        |s| {
            if s == "AfterEnding" {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        },
    )
    .unwrap_err();
    assert!(matches!(e, EndError::Epoch(EpochError::Interrupted)), "{e}");
    t.join().unwrap().unwrap();
    assert_eq!(
        fx.adm.epoch().status(),
        Status::Pending(crate::Phase::Ending)
    );
    assert!(matches!(
        lock_soon(fx.adm.epoch()).recover(),
        Err(EpochError::NeedsFences)
    ));
    assert!(matches!(
        lock_soon(fx.adm.epoch()).end(),
        Err(EpochError::NeedsFences)
    ));
    let e = end_epoch(&fx.adm, soon(), || false, vec![]).unwrap_err();
    assert!(matches!(e, EndError::Remote(ref r) if r.host == 0), "{e}");
    let (link, t) = impostor.start();
    assert!(end_epoch(&fx.adm, soon(), || false, vec![link]).is_err());
    assert!(t.join().unwrap().is_err());
    // a fence that stays busy (a remote holder) keeps it ending
    let holder = take(&r0.lease_lock(), Mode::Shared);
    let (link, t) = r0.start();
    let short = Instant::now() + Duration::from_millis(200);
    assert!(end_epoch(&fx.adm, short, || false, vec![link]).is_err());
    assert!(t.join().unwrap().is_err());
    assert_eq!(
        fx.adm.epoch().status(),
        Status::Pending(crate::Phase::Ending)
    );
    drop(holder);
    eventually(LIMIT, || is_free(&r0.lease_lock()));
    let (link, t) = r0.start();
    end_epoch(&fx.adm, soon(), || false, vec![link]).unwrap();
    t.join().unwrap().unwrap();
    assert_eq!(fx.adm.epoch().status(), Status::NoEpoch);
}

/// Fake anchors check nothing; the identity the broker sends is the journal's for that host.
#[test]
fn hello_and_fence_carry_the_recorded_anchor() {
    let fx = Rfx::new();
    let (r, threads) = fx.admit(scope(hosts(&[0]), Timed::None), LIMIT, &[(0, granting())]);
    drop(r.unwrap());
    let got = joined(threads).remove(0);
    assert!(
        matches!(&got[0], Request::Hello { anchor, .. } if *anchor == fx.remotes[0].anchor),
        "{got:?}"
    );
    let (link, t) = fake(vec![Some(Reply::Fenced)]);
    end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![link]).unwrap();
    let got = t.join().unwrap();
    assert!(
        matches!(&got[0], Request::Fence { host: 0, anchor, .. } if *anchor == fx.remotes[0].anchor),
        "{got:?}"
    );
    assert_ne!(fx.remotes[0].anchor, fake_anchor(0));
}

/// An epoch that changes while the end waits for the drain (ended, and another begun over another namespace of the
/// same host index) is not ended: the end checks the journal again under the drain and refuses (`Changed`) before any
/// fence is taken, and the new epoch stands.
#[test]
fn an_epoch_changed_during_the_drain_is_not_ended() {
    let fx = Rfx::new();
    let journal_dir = fx.adm.epoch().roots().journal_dir().to_owned();
    let other = Remote::new(0);
    let held = lock_soon(fx.adm.epoch());
    std::thread::scope(|sc| {
        let (link, anchor) = fx.remotes[0].start();
        let ender = sc.spawn(|| end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![link]));
        eventually(LIMIT, || {
            crate::journal::drain_pending(&journal_dir).unwrap()
        });
        // under the lock the end waits for: epoch 1 ends, epoch 2 begins, bound to another anchor of host 0
        let mut locked = held;
        locked
            .end_fenced(&mut |_| std::ops::ControlFlow::Continue(()))
            .unwrap();
        let topology = fx.adm.roots().topology(vec![other.anchor.clone()]).unwrap();
        locked
            .begin_managed(
                BeginParams {
                    id: format!("{:032x}", 2),
                    since: "2026-12-13T00:00:00Z".into(),
                },
                &topology,
            )
            .unwrap();
        drop(locked);
        let e = ender.join().unwrap().unwrap_err();
        assert!(matches!(e, EndError::Epoch(EpochError::Changed(_))), "{e}");
        // the fence was never asked: its anchor saw only the link's end
        anchor.join().unwrap().unwrap();
    });
    let r0 = &fx.remotes[0];
    eventually(LIMIT, || is_free(r0.gpu()) && is_free(&r0.lease_lock()));
    assert!(is_free(other.gpu()) && is_free(&other.lease_lock()));
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    let rec = crate::journal::read(&journal_dir).unwrap().unwrap();
    assert_eq!(rec.id, format!("{:032x}", 2));
    assert!(!crate::journal::drain_pending(&journal_dir).unwrap());
}

/// `identify` takes only a well-formed identity of its own host: another host's, a malformed one, a refusal or
/// another reply is an error.
#[test]
fn identify_checks_the_reply() {
    let mut bad = fake_anchor(0);
    bad.lease_dir = "lease".into();
    for (what, reply) in [
        (
            "another host's",
            Reply::Identity {
                anchor: fake_anchor(1),
            },
        ),
        ("malformed", Reply::Identity { anchor: bad }),
        (
            "refused",
            Reply::Refused {
                reason: crate::Refusal::WrongHost,
            },
        ),
        ("another reply", Reply::Ready),
    ] {
        let (mut link, t) = fake(vec![Some(reply)]);
        assert!(link.identify().is_err(), "{what}");
        drop(link);
        assert_eq!(t.join().unwrap(), [Request::Identify { host: 0 }], "{what}");
    }
    let (mut link, t) = fake(vec![Some(Reply::Identity {
        anchor: fake_anchor(0),
    })]);
    assert_eq!(link.identify().unwrap(), fake_anchor(0));
    drop(link);
    t.join().unwrap();
}

const OTHER_BOOT: &str = "11111111-2222-3333-4444-666666666666";

/// Plants a stale generation's files in the segment directory of `seg` (both locks free): an advertisement published
/// in `boot` that names the lock files by their inodes on another device (as after a renumbering), and a socket.
fn stale_segment(dir: &std::path::Path, host: u32, boot: &str) {
    fs::create_dir_all(dir.join("sock")).unwrap();
    for f in ["state.lock", "users.lock"] {
        fs::write(dir.join(f), "").unwrap();
    }
    let id = |f: &str| crate::Identity::at(&dir.join(f)).unwrap();
    let (state, users) = (id("state.lock"), id("users.lock"));
    let generation = format!("{:032x}", 7);
    let ad = crate::segment::Advert {
        version: 2,
        generation: generation.clone(),
        epoch: format!("{:032x}", 1),
        host,
        hosts: 0b11,
        key: crate::segment_tests::KEY.into(),
        state_dev: state.dev + 1,
        state_ino: state.ino,
        users_dev: users.dev + 1,
        users_ino: users.ino,
        boot: boot.into(),
        since: 1,
    };
    fs::write(dir.join("ad"), ad.encode()).unwrap();
    fs::write(dir.join("sock").join(&generation), "").unwrap();
}

/// A remote host that rebooted since begin (the journal records it in an older boot): admissions and the plain end
/// are refused there (`WrongAnchor`); reboot claims that do not hold are refused before anything is drained or
/// fenced (the same boot, a host that is not a remote host of the epoch, two for one host, another machine or volume,
/// another inode); a claim the fence's own measurement does not confirm (a third boot) and a busy rebooted host keep
/// it committed; the claim of what its anchor measures now ends it, sweeping its stale records, sockets and segment
/// advertisement.
#[test]
fn a_rebooted_remote_host_is_ended_only_with_its_verified_measurement() {
    use crate::anchor_tests::before_reboot;
    let fx = Rfx::unbegun(1);
    let r0 = &fx.remotes[0];
    let recorded = before_reboot(&r0.anchor);
    begin_managed(&fx.adm, 1, vec![recorded.clone()]);
    fx.settle();
    let soon = || Instant::now() + LIMIT;
    let end =
        |links, rebooted| crate::end_epoch_rebooted(&fx.adm, soon(), || false, links, rebooted);

    let (link, t) = r0.start();
    let e = fx
        .adm
        .admit_remote(
            scope(hosts(&[0, 1]), Timed::None),
            soon(),
            || false,
            vec![link],
        )
        .unwrap_err();
    assert!(e.to_string().contains("WrongAnchor"), "{e}");
    assert!(t.join().unwrap().is_err());
    let (link, t) = r0.start();
    let e = end_epoch(&fx.adm, soon(), || false, vec![link]).unwrap_err();
    assert!(e.to_string().contains("WrongAnchor"), "{e}");
    assert!(t.join().unwrap().is_err());
    assert_eq!(fx.adm.epoch().status(), Status::Committed);

    let (mut link, t) = r0.start();
    let measured = link.measure_by(soon()).unwrap();
    t.join().unwrap().unwrap();
    let changed = |f: &dyn Fn(&mut crate::AnchorId)| {
        let mut a = measured.clone();
        f(&mut a);
        a
    };
    let refused: Vec<(&str, Vec<crate::AnchorId>)> = vec![
        ("the same boot", vec![recorded.clone()]),
        ("the lock host", vec![changed(&|a| a.host = 1)]),
        ("no such host", vec![changed(&|a| a.host = 5)]),
        ("two for one host", vec![measured.clone(), measured.clone()]),
        (
            "another machine",
            vec![changed(&|a| a.machine = "3".repeat(64))],
        ),
        (
            "another volume",
            vec![changed(&|a| a.volume = "3".repeat(64))],
        ),
        (
            "another lease lock",
            vec![changed(&|a| a.lease_lock_id.ino += 1)],
        ),
    ];
    for (what, claim) in refused {
        let journal = fs::read(fx.s.path().join("journal/journal")).unwrap();
        let (link, t) = fake(vec![]);
        let e = end(vec![link], claim).unwrap_err();
        assert!(matches!(e, EndError::Remote(_)), "{what}: {e}");
        assert!(t.join().unwrap().is_empty(), "{what}: the fence was asked");
        assert_eq!(fx.adm.epoch().status(), Status::Committed, "{what}");
        assert_eq!(
            fs::read(fx.s.path().join("journal/journal")).unwrap(),
            journal
        );
        assert!(!crate::journal::drain_pending(fx.adm.epoch().roots().journal_dir()).unwrap());
    }
    // a claim of a third boot passes the check, but the fence measures itself and refuses it
    let (link, t) = r0.start();
    let third = changed(&|a| a.boot = OTHER_BOOT.into());
    assert_ne!(third.boot(), measured.boot());
    let e = end(vec![link], vec![third]).unwrap_err();
    assert!(e.to_string().contains("WrongAnchor"), "{e}");
    assert!(t.join().unwrap().is_err());
    // a holder of the rebooted host's GPU (one that came up in the new boot) keeps it committed
    let busy = take(r0.gpu(), Mode::Exclusive);
    let (link, t) = r0.start();
    let e = end(vec![link], vec![measured.clone()]).unwrap_err();
    assert!(e.to_string().contains("busy"), "{e}");
    assert!(t.join().unwrap().is_err());
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    drop(busy);
    eventually(LIMIT, || is_free(r0.gpu()) && is_free(&r0.lease_lock()));

    // what the old boot left on host 0: a record and a socket of a dead anchor, a dead holder's advertisement
    let lease_dir = r0.roots.lease_dir();
    for d in ["grants", "sock"] {
        fs::create_dir_all(lease_dir.join(d)).unwrap();
        fs::write(lease_dir.join(d).join(format!("{:032x}", 9)), "").unwrap();
    }
    let seg = r0.roots.segment().unwrap();
    stale_segment(seg.dir(), 0, recorded.boot());
    let (link, t) = r0.start();
    end(vec![link], vec![measured.clone()]).unwrap();
    t.join().unwrap().unwrap();
    assert_eq!(fx.adm.epoch().status(), Status::NoEpoch);
    for d in ["grants", "sock"] {
        assert_eq!(fs::read_dir(lease_dir.join(d)).unwrap().count(), 0, "{d}");
    }
    assert!(!seg.ad_path().exists());
    assert_eq!(fs::read_dir(seg.sock_dir()).unwrap().count(), 0);
    fx.assert_clean();
}

/// The lock host rebooted since begin: its journal is of another boot, so nothing admits and nothing ends it until a
/// rebind; the rebound epoch is ending (admission refused as not committed) and the fenced end finishes it, sweeping
/// the lock host's stale segment advertisement of the old boot whose devices were renumbered.
#[test]
fn a_rebooted_lock_host_rebinds_and_ends_with_its_fences() {
    let fx = Rfx::new();
    let roots = fx.adm.epoch().roots().clone();
    let after = Admission::new(
        Epoch::new(roots, BootId::parse(OTHER_BOOT).unwrap()),
        fx.adm.roots().clone(),
    );
    let soon = || Instant::now() + LIMIT;
    let seg = fx.adm.roots().segment_dir(1);
    stale_segment(&seg, 1, BOOT);
    let e = after
        .admit(scope(hosts(&[1]), Timed::None), soon(), || false)
        .unwrap_err();
    assert!(
        matches!(e, AdmissionError::NotCommitted(Status::BootChanged { .. })),
        "{e}"
    );
    let r0 = &fx.remotes[0];
    let (link, t) = r0.start();
    let e = end_epoch(&after, soon(), || false, vec![link]).unwrap_err();
    assert!(
        matches!(e, EndError::Epoch(EpochError::BootChanged { .. })),
        "{e}"
    );
    t.join().unwrap().unwrap();
    let rebound = lock_soon(after.epoch()).rebind().unwrap();
    assert_eq!(rebound.phase, crate::Phase::Ending);
    let e = after
        .admit(scope(hosts(&[1]), Timed::None), soon(), || false)
        .unwrap_err();
    assert!(
        matches!(
            e,
            AdmissionError::NotCommitted(Status::Pending(crate::Phase::Ending))
        ),
        "{e}"
    );
    // a reboot claim for the remote host that did not reboot is refused
    let (link, t) = r0.start();
    let e = crate::end_epoch_rebooted(
        &after,
        soon(),
        || false,
        vec![link],
        vec![r0.anchor.clone()],
    )
    .unwrap_err();
    assert!(e.to_string().contains("did not reboot"), "{e}");
    t.join().unwrap().unwrap();
    let (link, t) = r0.start();
    end_epoch(&after, soon(), || false, vec![link]).unwrap();
    t.join().unwrap().unwrap();
    assert_eq!(after.epoch().status(), Status::NoEpoch);
    assert!(!seg.join("ad").exists());
    fx.assert_clean();
}

fn mkfifo(path: &std::path::Path) {
    let c = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: c is a NUL-terminated path.
    assert_eq!(
        unsafe { libc::mkfifo(c.as_ptr(), 0o600) },
        0,
        "{}",
        path.display()
    );
}

/// The nested GPU-test lock (`<gpu lock>.run`, which a GPU test under a lease holds for its whole process), held by
/// a holder of only that lock, keeps the epoch committed, on the lock host (`LocalBusy`) and on a remote host (its
/// fence is busy); once it is let go the end goes through.
#[test]
fn a_holder_of_only_the_nested_gpu_test_lock_blocks_the_end() {
    use crate::broker::nested_gpu_lock;
    let fx = Rfx::new();
    let r0 = &fx.remotes[0];
    let short = || Instant::now() + Duration::from_millis(300);
    let journal = fs::read(fx.s.path().join("journal/journal")).unwrap();
    let local = take(&nested_gpu_lock(&fx.local_gpu()), Mode::Exclusive);
    let (link, t) = r0.start();
    let e = end_epoch(&fx.adm, short(), || false, vec![link]).unwrap_err();
    assert!(
        matches!(&e, EndError::LocalBusy(w) if w.contains("nested GPU-test lock")),
        "{e}"
    );
    let _ = t.join().unwrap();
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    drop(local);
    let remote = take(&nested_gpu_lock(r0.gpu()), Mode::Exclusive);
    let (link, t) = r0.start();
    let e = end_epoch(&fx.adm, short(), || false, vec![link]).unwrap_err();
    assert!(e.to_string().contains("nested gpu test lock"), "{e}");
    assert!(t.join().unwrap().is_err());
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    assert_eq!(
        fs::read(fx.s.path().join("journal/journal")).unwrap(),
        journal
    );
    drop(remote);
    eventually(LIMIT, || is_free(r0.gpu()) && is_free(&r0.lease_lock()));
    let (link, t) = r0.start();
    end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![link]).unwrap();
    t.join().unwrap().unwrap();
    assert_eq!(fx.adm.epoch().status(), Status::NoEpoch);
}

/// Malformed lock evidence (a FIFO at the timed lock, at the lock host's GPU lock or its nested lock, in the grant
/// records, in a remote host's records, or at its nested GPU-test lock) is unreadable evidence: the end refuses at once
/// (never blocking on the open, never taking it for a free lock or an unheld record), within far less than its
/// deadline, and the journal, the guards and the witness stay.
#[test]
fn malformed_lock_evidence_refuses_the_end_at_once() {
    use crate::broker::nested_gpu_lock;
    use std::os::unix::fs::FileTypeExt;
    let fx = Rfx::new();
    let r0 = &fx.remotes[0];
    let grants = fx.adm.roots().grants_dir();
    fs::create_dir_all(&grants).unwrap();
    fs::create_dir_all(r0.roots.grants_dir()).unwrap();
    let cases = [
        ("the timed lock", fx.adm.roots().timed_lock().to_owned()),
        ("GPU lock", fx.local_gpu()),
        ("nested GPU-test lock", nested_gpu_lock(&fx.local_gpu())),
        ("grant record", grants.join(format!("{:032x}", 5))),
        ("record", r0.roots.grants_dir().join(format!("{:032x}", 6))),
        ("nested gpu test lock", nested_gpu_lock(r0.gpu())),
    ];
    let journal = fs::read(fx.s.path().join("journal/journal")).unwrap();
    for (what, path) in cases {
        let _ = fs::remove_file(&path);
        mkfifo(&path);
        let start = Instant::now();
        let (link, t) = r0.start();
        let e = end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![link]).unwrap_err();
        assert!(
            start.elapsed() < LIMIT / 2,
            "{what}: waited {:?}",
            start.elapsed()
        );
        assert!(
            e.to_string().contains(what) && e.to_string().contains("cannot be read"),
            "{what}: {e}"
        );
        let _ = t.join().unwrap();
        assert_eq!(fx.adm.epoch().status(), Status::Committed, "{what}");
        assert_eq!(
            fs::read(fx.s.path().join("journal/journal")).unwrap(),
            journal
        );
        assert!(
            r0.roots.lease_dir().is_dir() && r0.lease_lock().exists(),
            "{what}"
        );
        assert!(
            fs::symlink_metadata(&path).unwrap().file_type().is_fifo(),
            "{what}: the evidence was removed"
        );
        fs::remove_file(&path).unwrap();
    }
    eventually(LIMIT, || is_free(r0.gpu()) && is_free(&r0.lease_lock()));
    let (link, t) = r0.start();
    end_epoch(&fx.adm, Instant::now() + LIMIT, || false, vec![link]).unwrap();
    t.join().unwrap().unwrap();
    assert_eq!(fx.adm.epoch().status(), Status::NoEpoch);
}
