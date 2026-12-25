//! Segments across a remote host: host 0 is remote (a real anchor in a thread over TCP, `lease-exec` claims in this
//! process), host 1 is the lock host. A fill hands each remote part over once; an attach is bound to a live
//! generation at `Hello`, `Try`, the claim and `lease-exec`'s verification; a fill takes, commits or gives back the
//! remote segment before it enqueues; the remote fence needs the segment free.

use std::fs;
use std::ops::ControlFlow;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::admission::{AdmissionRoots, HostLock, SegmentRequest};
use crate::admission_tests::segments::{attach_scope, fill, fill_scope};
use crate::admission_tests::{LIMIT, is_free, take};
use crate::anchor::{AnchorError, serve_hooked};
use crate::anchor_tests::{Remote, tcp_pair};
use crate::authority::{AuthorityError, Slot, verify_from};
use crate::broker::{AnchorLink, EndError, Handoff, end_epoch};
use crate::lease_exec::{ClaimError, claim, claim_hooked, verify_remote_from};
use crate::lease_fd::Mode;
use crate::scope::Shm;
use crate::segment::{
    DrainError, ReleaseOutcome, SegmentRoots, ServeEnd, read_advert, request_release,
};
use crate::segment_tests::{KEY, Server, far, serve};
use crate::testutil::{Scratch, begin_managed, end_unfenced, epoch_roots, eventually};
use crate::wire::Refusal;
use crate::{Admission, AdmissionError, BootId, Epoch, Grant, Status};

const BOOT: &str = "11111111-2222-3333-4444-555555555555";
const KEY2: &str = "5e6d000000000000000000000000000000000000000000000000000000000002";

type Anchor = JoinHandle<Result<(), AnchorError>>;

/// Host 0 remote, host 1 the lock host, in short scratch paths (so handshake sockets fit), with a committed epoch.
struct Sfx {
    _s: Scratch,
    adm: Admission,
    r0: Remote,
}

impl Sfx {
    fn new() -> Sfx {
        let s = Scratch::short();
        let roots = epoch_roots(s.path());
        fs::create_dir(s.path().join("admission")).unwrap();
        let hosts = [
            HostLock::Remote,
            HostLock::Local(s.path().join("state/gpu1.lock")),
        ];
        let aroots = AdmissionRoots::with_hosts(
            &roots,
            &s.path().join("admission"),
            &s.path().join("state/timed.lock"),
            &hosts,
            1,
        )
        .unwrap();
        let journal = roots.journal_dir().to_owned();
        let adm = Admission::new(Epoch::new(roots, BootId::parse(BOOT).unwrap()), aroots);
        let r0 = Remote::new(0);
        begin_managed(&adm, 1, vec![r0.anchor.clone()]);
        eventually(LIMIT, || {
            crate::journal::lock_shared(&journal).unwrap().is_some()
        });
        Sfx { _s: s, adm, r0 }
    }

    fn seg(&self, h: u32) -> SegmentRoots {
        match h {
            0 => self.r0.roots.segment().unwrap(),
            _ => self.adm.roots().segment(h).unwrap(),
        }
    }

    /// Admits `req` for `sc`, with a fresh anchor of host 0 (when the scope has it) per attempt; an attempt that meets
    /// a fork's copy of the journal lock is tried again, bounded.
    fn admit(
        &self,
        sc: crate::Scope,
        req: &SegmentRequest,
        within: Duration,
    ) -> (Result<Grant, AdmissionError>, Option<Anchor>) {
        let limit = Instant::now() + LIMIT;
        loop {
            let deadline = Instant::now() + within;
            let (r, t) = if sc.hosts.contains(0) {
                let (link, t) = self.r0.start();
                let r = self
                    .adm
                    .admit_segment_remote(sc, req, deadline, || false, vec![link]);
                (r, Some(t))
            } else {
                (self.adm.admit_segment(sc, req, deadline, || false), None)
            };
            if matches!(r, Err(AdmissionError::TransitionInProgress)) && Instant::now() < limit {
                if let Some(t) = t {
                    let _ = t.join();
                }
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
            return (r, t);
        }
    }
}

impl Drop for Sfx {
    fn drop(&mut self) {
        if !std::thread::panicking() && self.adm.epoch().status() != Status::NoEpoch {
            end_unfenced(self.adm.epoch());
        }
    }
}

fn soon() -> Instant {
    Instant::now() + LIMIT
}

fn attach(generation: &str) -> SegmentRequest {
    SegmentRequest::Attach {
        generation: generation.into(),
    }
}

/// A fill of both hosts, its host 0 part claimed through `lease-exec`, both published and serving: the generation and
/// the servers (host 0, host 1).
fn resident(fx: &Sfx, key: &str) -> (String, Vec<Server>) {
    let (g, _anchor) = fx.admit(fill_scope(), &fill(key), LIMIT);
    let mut g = g.unwrap();
    let generation = g.generation().unwrap().to_owned();
    let offer = g.offer(0, LIMIT).unwrap();
    let claimed = claim(&fx.r0.roots, &offer.capability, soon()).unwrap();
    assert_eq!(g.wait_handoff(0, offer.token_id, soon()), Handoff::Acked);
    let auth = claimed.authority().clone();
    assert_eq!(
        (auth.shm, auth.generation.as_deref()),
        (Shm::Fill, Some(&*generation))
    );
    let local = g.into_residents().unwrap();
    let remote = claimed.into_resident().unwrap();
    let servers = std::iter::once(remote)
        .chain(local)
        .map(|mut p| {
            p.publish().unwrap();
            serve(p)
        })
        .collect();
    (generation, servers)
}

/// A remote fill hands its part over once; an attach of both hosts: the broker proves only its local host, the
/// claimant there its own, until the remote part drains.
#[test]
fn segment_remote_fill_and_attach() {
    let fx = Sfx::new();
    let (generation, servers) = resident(&fx, KEY);
    for h in [0, 1] {
        assert_eq!(
            read_advert(&fx.seg(h)).unwrap().unwrap().generation,
            generation
        );
    }
    // a fill now finds it resident, on the local host first
    let (e, _) = fx.admit(fill_scope(), &fill(KEY2), LIMIT);
    assert!(
        matches!(&e, Err(AdmissionError::Resident { generation: g, .. }) if *g == generation),
        "{e:?}"
    );
    // the attach: the broker's authority lists the local host only
    let (a, anchor) = fx.admit(attach_scope(&[0, 1]), &attach(&generation), LIMIT);
    let mut a = a.unwrap();
    let auth = verify_from(&fx.adm, Some(a.id()), &|s| a.fd_for(s)).unwrap();
    assert_eq!((auth.shm, auth.shm_held), (Shm::Attach, vec![1]));
    // the claimant on host 0 gets the users lock and proves the live generation
    let offer = a.offer(0, LIMIT).unwrap();
    let claimed = claim(&fx.r0.roots, &offer.capability, soon()).unwrap();
    assert_eq!(a.wait_handoff(0, offer.token_id, soon()), Handoff::Acked);
    let fd_of = |s: Slot| claimed.fd_for(s);
    let ra = verify_remote_from(&fx.r0.roots, Some(a.id()), &fd_of).unwrap();
    assert_eq!(
        (ra.shm, ra.generation.as_deref()),
        (Shm::Attach, Some(&*generation))
    );
    // without the segment descriptor it proves nothing
    let none = |s: Slot| match s {
        Slot::Shm(_) => None,
        other => claimed.fd_for(other),
    };
    assert!(matches!(
        verify_remote_from(&fx.r0.roots, Some(a.id()), &none),
        Err(AuthorityError::Missing(_))
    ));
    // host 0's part starts draining: the claimant no longer verifies
    let mut servers = servers.into_iter();
    let (s0, s1) = (servers.next().unwrap(), servers.next().unwrap());
    assert_eq!(
        request_release(&fx.seg(0), &generation).unwrap(),
        ReleaseOutcome::Requested
    );
    let e = verify_remote_from(&fx.r0.roots, Some(a.id()), &fd_of).unwrap_err();
    assert!(matches!(e, AuthorityError::SegmentGone(_)), "{e}");
    let (part0, end) = s0.join();
    assert_eq!(end, ServeEnd::Released);
    // host 1's part, under the broker's own users lock: a drain given up is abandoned
    assert_eq!(
        request_release(&fx.seg(1), &generation).unwrap(),
        ReleaseOutcome::Requested
    );
    let (part1, _) = s1.join();
    let r = part1.drain(
        far(),
        |_| {},
        || {
            std::thread::sleep(Duration::from_millis(100));
            true
        },
    );
    assert!(matches!(r, Err(DrainError::Abandoned)), "{r:?}");
    // the broker's grant ends, and its anchor with it: host 0 is held by the claimant alone
    drop(a);
    anchor.unwrap().join().unwrap().unwrap();
    let limit = Instant::now() + LIMIT;
    let drainer = std::thread::spawn(move || part0.drain(far(), |_| {}, || Instant::now() > limit));
    std::thread::sleep(Duration::from_millis(200));
    assert!(!drainer.is_finished(), "drained under the claimant");
    drop(claimed);
    let drained = drainer.join().unwrap().unwrap();
    drained.reclaim().unwrap();
    assert_eq!(read_advert(&fx.seg(0)).unwrap(), None);
}

/// One handoff per fill host: a claim whose acknowledgement is lost stays consumed, its token does not claim again,
/// and no second offer is made; so no second part of the host can ever be published.
#[test]
fn segment_remote_fill_part_is_handed_over_once() {
    let fx = Sfx::new();
    let (g, _anchor) = fx.admit(fill_scope(), &fill(KEY), LIMIT);
    let mut g = g.unwrap();
    let offer = g.offer(0, LIMIT).unwrap();
    let lost = claim_hooked(&fx.r0.roots, &offer.capability, soon(), false, |s| {
        if s == "FdsReceived" {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    assert!(matches!(lost, Err(ClaimError::Interrupted)), "{lost:?}");
    assert!(matches!(
        g.wait_handoff(0, offer.token_id, soon()),
        Handoff::Unknown(_)
    ));
    let replay = claim(&fx.r0.roots, &offer.capability, soon());
    assert!(matches!(replay, Err(ClaimError::NoOffer)), "{replay:?}");
    let e = g.offer(0, LIMIT).unwrap_err();
    assert!(e.why.contains("Handed"), "{e}");
    // the local part is the generation's only one; host 0 never advertises it
    let parts = g.into_residents().unwrap();
    assert_eq!(parts.len(), 1);
    assert_eq!(read_advert(&fx.seg(0)).unwrap(), None);
}

/// A claim of an attach whose generation began to drain after the offer is refused, and the offer stays until it
/// expires; the drain then waits only for the broker's grant.
#[test]
fn segment_remote_claim_after_drain_start_is_refused() {
    let fx = Sfx::new();
    let (generation, servers) = resident(&fx, KEY);
    let (a, _anchor) = fx.admit(attach_scope(&[0]), &attach(&generation), LIMIT);
    let mut a = a.unwrap();
    let offer = a.offer(0, Duration::from_millis(300)).unwrap();
    let mut servers = servers.into_iter();
    let s0 = servers.next().unwrap();
    request_release(&fx.seg(0), &generation).unwrap();
    let (part, _) = s0.join();
    let refused = claim(&fx.r0.roots, &offer.capability, soon());
    assert!(
        matches!(refused, Err(ClaimError::Refused(Refusal::SegmentGone))),
        "{refused:?}"
    );
    assert_eq!(a.wait_handoff(0, offer.token_id, soon()), Handoff::Expired);
    drop(a);
    part.drain(far(), |_| {}, || false)
        .unwrap()
        .reclaim()
        .unwrap();
    drop(servers);
}

/// An anchor that dies right after `Granted`: the remote users lock goes with it, the broker's authority shows no
/// segment coverage for the host, and the generation drains there.
#[test]
fn segment_remote_attach_whose_anchor_dies_holds_nothing_there() {
    let fx = Sfx::new();
    let (generation, servers) = resident(&fx, KEY);
    let a = loop {
        let (broker, mut anchor_end) = tcp_pair();
        broker.set_read_timeout(Some(LIMIT)).unwrap();
        let roots = fx.r0.roots.clone();
        let t = std::thread::spawn(move || {
            serve_hooked(&roots, &mut anchor_end, |s| {
                if s == "Granted" {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
        });
        let link = AnchorLink::new(0, Box::new(broker));
        let r = fx.adm.admit_segment_remote(
            attach_scope(&[0]),
            &attach(&generation),
            soon(),
            || false,
            vec![link],
        );
        let ended = t.join().unwrap();
        match r {
            Err(AdmissionError::TransitionInProgress) => continue,
            r => {
                assert!(matches!(ended, Err(AnchorError::Interrupted)), "{ended:?}");
                break r.unwrap();
            }
        }
    };
    // the broker never counts a remote host as held (it lists local hosts only), so its authority says nothing
    // here; the evidence that host 0 holds nothing is its free users lock and the drain below
    let auth = verify_from(&fx.adm, Some(a.id()), &|s| a.fd_for(s)).unwrap();
    assert_eq!((auth.shm, auth.hosts.bits()), (Shm::Attach, 0b01));
    assert!(auth.shm_held.is_empty());
    eventually(LIMIT, || is_free(&fx.seg(0).users_lock()));
    let mut servers = servers.into_iter();
    let s0 = servers.next().unwrap();
    request_release(&fx.seg(0), &generation).unwrap();
    let (part, _) = s0.join();
    part.drain(far(), |_| {}, || false)
        .unwrap()
        .reclaim()
        .unwrap();
    drop(a);
    drop(servers);
}

/// An attach to a generation host 0 does not advertise is refused at `Hello`, creating nothing there.
#[test]
fn segment_remote_attach_needs_the_advertisement() {
    let fx = Sfx::new();
    let g = crate::random_id().unwrap();
    let (e, anchor) = fx.admit(attach_scope(&[0]), &attach(&g), LIMIT);
    assert!(matches!(e, Err(AdmissionError::NoSegment(_))), "{e:?}");
    assert!(matches!(
        anchor.unwrap().join().unwrap(),
        Err(AnchorError::Refused(Refusal::NoSegment))
    ));
    assert!(!fx.r0.roots.segment_dir().exists());
}

/// A stale advertisement on both hosts and an older attach queued at the head: the fill commits its proof (the users
/// locks let go) before it enqueues, so the attach finds the generation gone and the fill goes on.
#[test]
fn segment_remote_stale_ad_and_a_queued_attach_do_not_stall_a_fill() {
    let fx = Sfx::new();
    let (generation, servers) = resident(&fx, KEY);
    // the holders die: their files are left (stale)
    let ads = [0, 1].map(|h| fs::read(fx.seg(h).ad_path()).unwrap());
    drop(servers);
    for h in [0, 1] {
        fs::write(fx.seg(h).ad_path(), &ads[h as usize]).unwrap();
    }
    // the attach waits at the head for the lock host's GPU
    let blocker = take(fx.adm.roots().gpu_lock(1).unwrap(), Mode::Exclusive);
    std::thread::scope(|sc| {
        let attacher = sc.spawn(|| {
            fx.admit(attach_scope(&[0, 1]), &attach(&generation), LIMIT)
                .0
        });
        eventually(LIMIT, || {
            fx.adm
                .queue_snapshot()
                .unwrap()
                .iter()
                .filter(|e| e.2)
                .count()
                == 1
        });
        let filler = sc.spawn(|| fx.admit(fill_scope(), &fill(KEY2), LIMIT).0);
        // the fill commits and queues behind the attach
        eventually(LIMIT, || {
            read_advert(&fx.seg(0)).unwrap().is_none() && read_advert(&fx.seg(1)).unwrap().is_none()
        });
        drop(blocker);
        let e = attacher.join().unwrap().unwrap_err();
        assert!(matches!(e, AdmissionError::SegmentGone { .. }), "{e}");
        let g = filler.join().unwrap().unwrap();
        assert_eq!(g.scope().shm, Shm::Fill);
    });
}

/// A replace on its own link asks host 0's holder to release through the anchor and the local one directly.
#[test]
fn segment_remote_replace_releases_through_its_link() {
    let fx = Sfx::new();
    let (generation, servers) = resident(&fx, KEY);
    let replace = SegmentRequest::Replace {
        generation: generation.clone(),
        key: KEY2.into(),
    };
    std::thread::scope(|sc| {
        let replacer = sc.spawn(|| fx.admit(fill_scope(), &replace, LIMIT).0);
        for s in servers {
            let (part, end) = s.join();
            assert_eq!(end, ServeEnd::Released);
            part.drain(far(), |_| {}, || false)
                .unwrap()
                .reclaim()
                .unwrap();
        }
        let g = replacer.join().unwrap().unwrap();
        assert_ne!(g.generation(), Some(&*generation));
    });
}

/// The remote fence needs the segment's locks: a users lock kept without the lease lock fails it, and the epoch stays
/// committed; free, the end removes the stale advertisement there.
#[test]
fn segment_remote_fence_needs_the_segment_free() {
    let fx = Sfx::new();
    let (_generation, servers) = resident(&fx, KEY);
    let ad = fs::read(fx.seg(0).ad_path()).unwrap();
    drop(servers);
    fs::write(fx.seg(0).ad_path(), &ad).unwrap();
    eventually(LIMIT, || {
        is_free(&fx.seg(1).users_lock()) && is_free(&fx.seg(1).state_lock())
    });
    let users = take(&fx.seg(0).users_lock(), Mode::Shared);
    let (fence, t) = fx.r0.start();
    let e = end_epoch(&fx.adm, soon(), || false, vec![fence]).unwrap_err();
    assert!(matches!(e, EndError::Remote(ref r) if r.host == 0), "{e}");
    assert!(matches!(t.join().unwrap(), Err(AnchorError::FenceBusy(_))));
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    drop(users);
    // (a fork's copy of a closed lock may linger a moment)
    eventually(LIMIT, || {
        is_free(fx.r0.gpu())
            && [0, 1]
                .iter()
                .all(|h| is_free(&fx.seg(*h).users_lock()) && is_free(&fx.seg(*h).state_lock()))
    });
    let (fence, t) = fx.r0.start();
    end_epoch(&fx.adm, soon(), || false, vec![fence]).unwrap();
    t.join().unwrap().unwrap();
    assert_eq!(fx.adm.epoch().status(), Status::NoEpoch);
    assert!(!fx.seg(0).ad_path().exists());
}

/// The remote fence fails closed on an advertisement that names replaced lock files: a descendant may hold the
/// original users lock whose name was replaced.
#[test]
fn segment_remote_fence_refuses_an_advertisement_of_replaced_lock_files() {
    let fx = Sfx::new();
    let (_generation, servers) = resident(&fx, KEY);
    let s0 = fx.seg(0);
    let ad = fs::read(s0.ad_path()).unwrap();
    let old = s0.dir().with_file_name("users.old");
    fs::rename(s0.users_lock(), &old).unwrap();
    let descendant = take(&old, Mode::Shared);
    // the holders end without a drain: finding the replacement, they leave the advertisement in place
    drop(servers);
    assert_eq!(fs::read(s0.ad_path()).unwrap(), ad);
    eventually(LIMIT, || {
        is_free(&fx.seg(1).users_lock()) && is_free(&fx.seg(1).state_lock())
    });
    let (fence, t) = fx.r0.start();
    let e = end_epoch(&fx.adm, soon(), || false, vec![fence]).unwrap_err();
    assert!(matches!(e, EndError::Remote(ref r) if r.host == 0), "{e}");
    assert!(matches!(t.join().unwrap(), Err(AnchorError::FenceBusy(_))));
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    assert_eq!(fs::read(s0.ad_path()).unwrap(), ad, "nothing swept");
    drop(descendant);
}
