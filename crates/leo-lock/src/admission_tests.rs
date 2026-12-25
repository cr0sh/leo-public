//! Admission in one process: roots, early refusals, epoch exclusion, parallel and conflicting requests, the
//! descriptor and marker policy. Threads are fine here: each lock take opens its own description.

use std::fs;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use crate::admission::{AdmissionRoots, Plan};
use crate::lease_fd::{LeaseFd, Mode};
use crate::scope::{HostSet, Scope, Shm, Timed};
use crate::testutil::{
    Scratch, begin_managed, end_unfenced, epoch_roots, eventually, fake_anchor, lock_soon, tree,
};
use crate::{Admission, AdmissionError, BeginParams, BootId, Epoch, EpochError, Grant, Status};

pub(crate) const LIMIT: Duration = Duration::from_secs(10);
const BOOT: &str = "11111111-2222-3333-4444-555555555555";

pub(crate) fn hosts(list: &[u32]) -> HostSet {
    HostSet::new(list.iter().fold(0, |b, h| b | 1 << h)).unwrap()
}

pub(crate) fn scope(hosts: HostSet, timed: Timed) -> Scope {
    Scope {
        hosts,
        timed,
        shm: Shm::None,
    }
}

/// Takes a lock that must be free soon (a concurrent `fork` in another test may hold a copy for a moment).
pub(crate) fn take(path: &Path, mode: Mode) -> LeaseFd {
    crate::testutil::take_lease(path, mode)
}

pub(crate) fn is_free(path: &Path) -> bool {
    LeaseFd::try_lock(path, Mode::Exclusive).unwrap().is_some()
}

/// Calls `f` again while it reports a transition in progress (a concurrent `fork` in another test can hold a copy of
/// the journal lock for a moment before its `exec`), at most for `LIMIT`.
pub(crate) fn settled<T>(
    mut f: impl FnMut() -> Result<T, AdmissionError>,
) -> Result<T, AdmissionError> {
    let limit = Instant::now() + LIMIT;
    loop {
        match f() {
            Err(AdmissionError::TransitionInProgress) if Instant::now() < limit => {
                std::thread::sleep(Duration::from_millis(5));
            }
            other => return other,
        }
    }
}

pub(crate) fn soon() -> Instant {
    Instant::now() + LIMIT
}

/// Scratch roots for two hosts (`lock_host` 1) and, unless `bare`, a committed epoch ended again on drop.
pub(crate) struct Fixture {
    pub s: Scratch,
    pub adm: Admission,
    epoch: bool,
}

impl Fixture {
    pub fn new() -> Fixture {
        Fixture::begun(Fixture::bare())
    }

    /// [`Fixture::new`] in a short scratch path, so the segment's handshake sockets fit.
    pub fn short() -> Fixture {
        Fixture::begun(Fixture::bare_in(Scratch::short()))
    }

    fn begun(mut fx: Fixture) -> Fixture {
        begin_managed(&fx.adm, 1, vec![]);
        fx.epoch = true;
        fx
    }

    /// The test ended the epoch itself: dropping the fixture does not.
    pub fn ended(&mut self) {
        self.epoch = false;
    }

    /// No epoch begun.
    pub fn bare() -> Fixture {
        Fixture::bare_in(Scratch::new())
    }

    fn bare_in(s: Scratch) -> Fixture {
        let roots = epoch_roots(s.path());
        fs::create_dir(s.path().join("admission")).unwrap();
        let state = s.path().join("state");
        let gpus = [state.join("gpu0.lock"), state.join("gpu1.lock")];
        let aroots = AdmissionRoots::new(
            &roots,
            &s.path().join("admission"),
            &state.join("timed.lock"),
            &gpus,
            1,
        )
        .unwrap();
        let epoch = Epoch::new(roots, BootId::parse(BOOT).unwrap());
        Fixture {
            s,
            adm: Admission::new(epoch, aroots),
            epoch: false,
        }
    }

    pub fn admit(&self, sc: Scope) -> Grant {
        self.try_admit(sc, LIMIT).unwrap()
    }

    /// Admits within `within`. A concurrent `fork` in another test can hold a copy of a lock descriptor for a moment
    /// before its `exec`, which shows as a transition in progress: that is tried again, bounded.
    pub fn try_admit(&self, sc: Scope, within: Duration) -> Result<Grant, AdmissionError> {
        let limit = soon();
        loop {
            match self.adm.admit(sc, Instant::now() + within, || false) {
                Err(AdmissionError::TransitionInProgress) if Instant::now() < limit => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                other => return other,
            }
        }
    }

    pub fn gpu(&self, h: u32) -> PathBuf {
        self.adm.roots().gpu_lock(h).unwrap().to_owned()
    }

    pub fn live_tickets(&self) -> usize {
        self.adm
            .queue_snapshot()
            .unwrap()
            .iter()
            .filter(|e| e.2)
            .count()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if self.epoch && !std::thread::panicking() {
            end_unfenced(self.adm.epoch());
        }
    }
}

/// Roots refuse relative, overlapping and missing paths and bad host counts.
#[test]
fn roots_refuse_what_is_not_plain_separate_and_present() {
    let s = Scratch::new();
    let roots = epoch_roots(s.path());
    let adm = s.path().join("admission");
    fs::create_dir(&adm).unwrap();
    let st = s.path().join("state");
    let gpus: Vec<PathBuf> = (0..2).map(|h| st.join(format!("gpu{h}"))).collect();
    let timed = st.join("timed");
    let ok = |adm: &Path, timed: &Path, gpus: &[PathBuf], lock_host| {
        AdmissionRoots::new(&roots, adm, timed, gpus, lock_host)
    };
    ok(&adm, &timed, &gpus, 1).unwrap();
    // relative and unplain
    assert!(ok(Path::new("admission"), &timed, &gpus, 1).is_err());
    assert!(ok(&adm, Path::new("timed"), &gpus, 1).is_err());
    assert!(ok(&adm, &st.join("../state/timed"), &gpus, 1).is_err());
    assert!(ok(&adm, &timed, &[st.join("a"), PathBuf::from("b")], 1).is_err());
    // overlapping: equal paths, a path inside the admission dir, the journal dir or the timed gate
    assert!(ok(&adm, &gpus[0], &gpus, 1).is_err());
    assert!(ok(&adm, &timed, &[gpus[0].clone(), gpus[0].clone()], 1).is_err());
    assert!(ok(&adm, &adm.join("timed"), &gpus, 1).is_err());
    assert!(ok(&roots.journal_dir().join("a"), &timed, &gpus, 1).is_err());
    assert!(ok(&adm, &roots.private_dir().join("t"), &gpus, 1).is_err());
    let mut gate = timed.as_os_str().to_owned();
    gate.push(".gate");
    assert!(ok(&adm, &timed, &[gpus[0].clone(), PathBuf::from(gate)], 1).is_err());
    assert!(ok(&adm, roots.public(crate::GuardName::Lock), &gpus, 1).is_err());
    // a missing directory, and a file instead of one
    assert!(ok(&s.path().join("nothing"), &timed, &gpus, 1).is_err());
    fs::write(s.path().join("file"), "").unwrap();
    assert!(ok(&s.path().join("file"), &timed, &gpus, 1).is_err());
    // host counts and the lock host
    assert!(ok(&adm, &timed, &gpus, 2).is_err());
    assert!(ok(&adm, &timed, &[], 0).is_err());
    let many: Vec<PathBuf> = (0..33).map(|h| st.join(format!("g{h}"))).collect();
    assert!(ok(&adm, &timed, &many, 0).is_err());
    assert!(ok(&adm, &timed, &many[..32], 31).is_ok());
}

/// Early refusals leave the tree untouched.
#[test]
fn refusals_touch_nothing() {
    let fx = Fixture::new();
    let root = fx.s.path().to_owned();
    let before = tree(&root);
    let bad = |sc: Scope| fx.try_admit(sc, Duration::from_millis(50)).unwrap_err();
    let one = hosts(&[1]);
    let attach = Scope {
        shm: Shm::Attach,
        ..scope(one, Timed::None)
    };
    assert!(matches!(bad(attach), AdmissionError::Unsupported(_)));
    assert!(matches!(
        bad(scope(hosts(&[2]), Timed::None)),
        AdmissionError::InvalidScope(_)
    ));
    let e = fx
        .adm
        .admit_hooked(
            scope(one, Timed::None),
            soon(),
            || false,
            true,
            |_| ControlFlow::Continue(()),
        )
        .unwrap_err();
    assert!(matches!(e, AdmissionError::NestedAdmission), "{e}");
    assert_eq!(tree(&root), before);
    eventually(LIMIT, || lock_free(&fx));
}

fn lock_free(fx: &Fixture) -> bool {
    !matches!(fx.adm.epoch().lock(), Err(EpochError::Busy))
}

/// The states of the epoch other than committed.
#[test]
fn an_epoch_that_is_not_committed_admits_nothing() {
    let s = |fx: &Fixture| {
        settled(|| {
            fx.adm
                .admit(scope(hosts(&[1]), Timed::None), Instant::now(), || false)
        })
        .unwrap_err()
    };
    // no epoch, and no journal lock file: nothing is created
    let fx = Fixture::bare();
    let before = tree(fx.s.path());
    assert!(matches!(
        s(&fx),
        AdmissionError::NotCommitted(Status::NoEpoch)
    ));
    assert_eq!(tree(fx.s.path()), before);
    // pending: a begin that stopped after its intent
    let mut locked = lock_soon(fx.adm.epoch());
    let r = crate::begin_hooked(
        &mut locked,
        BeginParams {
            id: format!("{:032x}", 1),
            since: "2026-12-13T00:00:00Z".into(),
        },
        |step| {
            if step == "AfterIntent" {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        },
    );
    assert!(matches!(r, Err(EpochError::Interrupted)));
    drop(locked);
    let before = tree(fx.s.path());
    assert!(matches!(
        s(&fx),
        AdmissionError::NotCommitted(Status::Pending(_))
    ));
    assert_eq!(tree(fx.s.path()), before);
    assert!(!fx.adm.roots().queue_dir().exists());
    lock_soon(fx.adm.epoch()).recover().unwrap();

    // lost, corrupt and another boot
    let fx = Fixture::new();
    let before = tree(fx.s.path());
    let other = Admission::new(
        Epoch::new(
            fx.adm.epoch().roots().clone(),
            BootId::parse("11111111-2222-3333-4444-666666666666").unwrap(),
        ),
        fx.adm.roots().clone(),
    );
    let e = settled(|| other.admit(scope(hosts(&[1]), Timed::None), Instant::now(), || false))
        .unwrap_err();
    assert!(
        matches!(e, AdmissionError::NotCommitted(Status::BootChanged { .. })),
        "{e}"
    );
    let public = fx.adm.epoch().roots().public(crate::GuardName::Lock);
    crate::fence_tests::unflag(public);
    let e = s(&fx);
    assert!(
        matches!(e, AdmissionError::NotCommitted(Status::Lost(_))),
        "{e}"
    );
    crate::fence_tests::chflags(public, |f| f | libc::UF_IMMUTABLE);
    assert_eq!(tree(fx.s.path()), before);
    let journal = fx.adm.epoch().roots().journal_dir().join("journal");
    let good = fs::read(&journal).unwrap();
    fs::write(&journal, b"junk").unwrap();
    let e = s(&fx);
    assert!(
        matches!(e, AdmissionError::NotCommitted(Status::Corrupt(_))),
        "{e}"
    );
    fs::write(&journal, good).unwrap();
    assert!(!fx.adm.roots().queue_dir().exists());
    eventually(LIMIT, || lock_free(&fx));
}

/// Only a committed managed epoch over exactly these roots admits or verifies: a guard-only epoch, and one bound to
/// other roots (another admission directory or timed lock, fewer or other hosts, another lock host, a local host
/// that became remote), admit nothing and create nothing.
#[test]
fn only_an_epoch_bound_to_these_roots_admits() {
    let refuse = |adm: &Admission, root: &Path| {
        let before = tree(root);
        let lock_host = adm.roots().lock_host();
        let e = settled(|| adm.admit(scope(hosts(&[lock_host]), Timed::None), soon(), || false))
            .unwrap_err();
        assert!(matches!(e, AdmissionError::Unbound(_)), "{e}");
        assert_eq!(tree(root), before);
        e
    };
    // guard-only
    let fx = Fixture::bare();
    lock_soon(fx.adm.epoch())
        .begin(BeginParams {
            id: format!("{:032x}", 1),
            since: "2026-12-13T00:00:00Z".into(),
        })
        .unwrap();
    assert_eq!(fx.adm.epoch().status(), Status::Committed);
    let e = refuse(&fx.adm, fx.s.path());
    assert!(e.to_string().contains("guard-only"), "{e}");
    lock_soon(fx.adm.epoch()).end().unwrap();

    // managed over these roots: roots that differ in any part are refused, those of the journal admit
    let fx = Fixture::new();
    let roots = fx.adm.epoch().roots().clone();
    let st = fx.s.path().join("state");
    let adm_dir = fx.adm.roots().admission_dir().to_owned();
    let other_adm = fx.s.path().join("admission2");
    fs::create_dir(&other_adm).unwrap();
    let timed = st.join("timed.lock");
    let gpus = [st.join("gpu0.lock"), st.join("gpu1.lock")];
    let local = |p: &Path| crate::HostLock::Local(p.to_owned());
    let variants: Vec<(&str, AdmissionRoots)> = vec![
        (
            "admission dir",
            AdmissionRoots::new(&roots, &other_adm, &timed, &gpus, 1).unwrap(),
        ),
        (
            "timed lock",
            AdmissionRoots::new(&roots, &adm_dir, &st.join("timed2.lock"), &gpus, 1).unwrap(),
        ),
        (
            "one host fewer",
            AdmissionRoots::new(&roots, &adm_dir, &timed, &gpus[1..], 0).unwrap(),
        ),
        (
            "a gpu lock moved",
            AdmissionRoots::new(
                &roots,
                &adm_dir,
                &timed,
                &[st.join("gpu9.lock"), gpus[1].clone()],
                1,
            )
            .unwrap(),
        ),
        (
            "another lock host",
            AdmissionRoots::new(&roots, &adm_dir, &timed, &gpus, 0).unwrap(),
        ),
        (
            "host 0 remote",
            AdmissionRoots::with_hosts(
                &roots,
                &adm_dir,
                &timed,
                &[crate::HostLock::Remote, local(&gpus[1])],
                1,
            )
            .unwrap(),
        ),
    ];
    for (what, aroots) in variants {
        let adm = Admission::new(fx.adm.epoch().clone(), aroots);
        refuse(&adm, fx.s.path());
        // and a grant of the journal's roots does not verify under them
        let g = fx.admit(scope(hosts(&[1]), Timed::None));
        let v = crate::authority::verify_from(&adm, Some(g.id()), &|sl| g.fd_for(sl));
        assert!(
            matches!(
                v,
                Err(crate::AuthorityError::StaleEpoch(_)
                    | crate::AuthorityError::BadRecord(_)
                    | crate::AuthorityError::NotOwned(_))
            ),
            "{what}: {v:?}"
        );
        drop(g);
    }
    // a topology needs exactly one well-formed anchor identity per remote host, and none for a local one
    let remote_roots = AdmissionRoots::with_hosts(
        &roots,
        &adm_dir,
        &timed,
        &[crate::HostLock::Remote, local(&gpus[1])],
        1,
    )
    .unwrap();
    let mut bad = fake_anchor(0);
    bad.lease_dir = "lease".into();
    for (what, anchors) in [
        ("missing", vec![]),
        ("duplicate", vec![fake_anchor(0), fake_anchor(0)]),
        ("of the local host", vec![fake_anchor(0), fake_anchor(1)]),
        ("of no host", vec![fake_anchor(0), fake_anchor(2)]),
        ("malformed", vec![bad]),
    ] {
        assert!(remote_roots.topology(anchors).is_err(), "{what}");
    }
    assert!(remote_roots.topology(vec![fake_anchor(0)]).is_ok());
    // two remote hosts that measured one namespace (a shared lease lock or lease directory, in one boot) are refused,
    // whatever their host indexes; the same identities in another boot are other machines
    let two_remote = AdmissionRoots::with_hosts(
        &roots,
        &adm_dir,
        &timed,
        &[
            crate::HostLock::Remote,
            crate::HostLock::Remote,
            local(&gpus[1]),
        ],
        2,
    )
    .unwrap();
    let a = fake_anchor(0);
    let mut shared_lock = fake_anchor(1);
    shared_lock.lease_lock_id = a.lease_lock_id;
    let mut shared_dir = fake_anchor(1);
    shared_dir.lease_dir_id = a.lease_dir_id;
    for (what, b) in [
        ("lease lock", &shared_lock),
        ("lease directory", &shared_dir),
    ] {
        let e = two_remote.topology(vec![a.clone(), b.clone()]).unwrap_err();
        assert!(
            e.0.contains("same lease directory or lease lock"),
            "{what}: {e}"
        );
        let mut other_boot = b.clone();
        other_boot.boot = "11111111-2222-3333-4444-666666666666".into();
        assert!(
            two_remote.topology(vec![a.clone(), other_boot]).is_ok(),
            "{what}"
        );
    }
    assert!(
        two_remote
            .topology(vec![fake_anchor(1), fake_anchor(0)])
            .is_ok()
    );
    assert!(fx.adm.roots().topology(vec![fake_anchor(0)]).is_err());
    // the journal's own roots admit and verify
    let g = fx.admit(scope(hosts(&[1]), Timed::None));
    crate::authority::verify_from(&fx.adm, Some(g.id()), &|sl| g.fd_for(sl)).unwrap();

    // An admission that pairs this epoch with roots over another epoch's (B, committed and managed too, the same
    // admission paths) takes no lock of either: admit, verify and the end all refuse before touching anything.
    let s2 = Scratch::new();
    let roots_b = epoch_roots(s2.path());
    let aroots_b = AdmissionRoots::new(&roots_b, &adm_dir, &timed, &gpus, 1).unwrap();
    let b = Admission::new(
        Epoch::new(roots_b, BootId::parse(BOOT).unwrap()),
        aroots_b.clone(),
    );
    begin_managed(&b, 2, vec![]);
    for mixed in [
        Admission::new(fx.adm.epoch().clone(), aroots_b),
        Admission::new(b.epoch().clone(), fx.adm.roots().clone()),
    ] {
        let before = (tree(fx.s.path()), tree(s2.path()));
        let e = mixed
            .admit(scope(hosts(&[0]), Timed::None), soon(), || false)
            .unwrap_err();
        assert!(matches!(e, AdmissionError::Unbound(_)), "{e}");
        let v = crate::authority::verify_from(&mixed, Some(g.id()), &|sl| g.fd_for(sl));
        assert!(
            matches!(v, Err(crate::AuthorityError::StaleEpoch(_))),
            "{v:?}"
        );
        let e = crate::end_epoch(&mixed, soon(), || false, vec![]).unwrap_err();
        assert!(matches!(e, crate::EndError::Unbound(_)), "{e}");
        assert_eq!((tree(fx.s.path()), tree(s2.path())), before);
        assert_eq!(fx.adm.epoch().status(), Status::Committed);
        assert_eq!(b.epoch().status(), Status::Committed);
    }
    drop(g);
    end_unfenced(b.epoch());
}

/// A grant excludes epoch changes, and a drain waits for it.
#[test]
fn a_grant_excludes_epoch_changes_and_a_drain_waits_for_it() {
    let fx = Fixture::new();
    let dir = fx.adm.epoch().roots().journal_dir().to_owned();
    // a transition in progress
    let locked = lock_soon(fx.adm.epoch());
    let e = fx
        .adm
        .admit(scope(hosts(&[1]), Timed::None), Instant::now(), || false);
    assert!(matches!(e, Err(AdmissionError::TransitionInProgress)));
    drop(locked);
    // a drain pending
    let gate = take(&dir.join("journal.gate"), Mode::Exclusive);
    let e = fx
        .adm
        .admit(scope(hosts(&[1]), Timed::None), Instant::now(), || false);
    assert!(matches!(e, Err(AdmissionError::TransitionPending)));
    drop(gate);
    eventually(LIMIT, || !crate::journal::drain_pending(&dir).unwrap());
    // the hook stops admit at Shared: the lock is held then
    let mut seen = false;
    let e = settled(|| {
        fx.adm.admit_hooked(
            scope(hosts(&[1]), Timed::None),
            soon(),
            || false,
            false,
            |s| {
                if s == "Shared" {
                    seen = matches!(fx.adm.epoch().lock(), Err(EpochError::Busy));
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            },
        )
    });
    assert!(matches!(e, Err(AdmissionError::Interrupted)));
    assert!(seen, "the journal lock was not held at Shared");
    eventually(LIMIT, || lock_free(&fx));
    // a live grant
    let g = fx.admit(scope(hosts(&[1]), Timed::None));
    assert!(matches!(fx.adm.epoch().lock(), Err(EpochError::Busy)));
    let e = fx
        .adm
        .epoch()
        .lock_draining(Instant::now() + Duration::from_millis(300), || false);
    assert!(matches!(e, Err(EpochError::Timeout)), "{:?}", e.err());
    eventually(LIMIT, || !crate::journal::drain_pending(&dir).unwrap());
    let e = fx
        .adm
        .epoch()
        .lock_draining(Instant::now() + LIMIT, || true);
    assert!(matches!(e, Err(EpochError::Stopped)));
    drop(g);
    eventually(LIMIT, || {
        fx.adm
            .epoch()
            .lock_draining(Instant::now() + Duration::from_millis(50), || false)
            .is_ok()
    });
}

/// Disjoint hosts run together; a conflicting request times out cleanly.
#[test]
fn disjoint_hosts_run_together_and_a_conflict_times_out_cleanly() {
    let fx = Fixture::new();
    let (tx, rx) = mpsc::channel();
    let (release, wait) = mpsc::channel::<()>();
    let fxr = &fx;
    std::thread::scope(|sc| {
        sc.spawn(move || {
            let g = fxr.admit(scope(hosts(&[0]), Timed::None));
            tx.send(()).unwrap();
            wait.recv_timeout(LIMIT).unwrap();
            drop(g);
        });
        rx.recv_timeout(LIMIT).unwrap();
        // host 1 is granted while host 0 is held
        let b = fx.admit(scope(hosts(&[1]), Timed::None));
        // a third on host 0 times out
        let e = fx
            .try_admit(scope(hosts(&[0]), Timed::None), Duration::from_millis(300))
            .unwrap_err();
        assert!(matches!(e, AdmissionError::Timeout { .. }), "{e}");
        drop(b);
        release.send(()).unwrap();
    });
    eventually(LIMIT, || fx.live_tickets() == 0);
    let dir = fx.adm.epoch().roots().journal_dir().to_owned();
    assert!(!crate::journal::drain_pending(&dir).unwrap());
    // the locks are all free again
    eventually(LIMIT, || is_free(&fx.gpu(0)) && is_free(&fx.gpu(1)));
    fx.admit(scope(hosts(&[0, 1]), Timed::Exclusive));
}

#[test]
fn a_waiter_is_granted_when_the_holder_ends_and_stop_gives_up() {
    let fx = Fixture::new();
    let g = fx.admit(scope(hosts(&[0]), Timed::None));
    let e = settled(|| {
        fx.adm
            .admit(scope(hosts(&[0]), Timed::None), soon(), || true)
    })
    .unwrap_err();
    assert!(matches!(e, AdmissionError::Stopped), "{e}");
    eventually(LIMIT, || fx.live_tickets() == 0);
    std::thread::scope(|sc| {
        let waiter = sc.spawn(|| fx.try_admit(scope(hosts(&[0]), Timed::None), LIMIT));
        // the waiter's ticket shows in the queue
        eventually(LIMIT, || fx.live_tickets() == 1);
        drop(g);
        waiter.join().unwrap().unwrap();
    });
}

/// Taking locks is all or nothing.
#[test]
fn taking_all_or_nothing() {
    let fx = Fixture::new();
    let busy = take(&fx.gpu(1), Mode::Exclusive);
    let mut gate = None;
    let r = fx
        .adm
        .try_take(
            &scope(hosts(&[0, 1]), Timed::Shared),
            &mut gate,
            &mut [],
            &Plan::None,
        )
        .unwrap();
    assert_eq!(r.err().as_deref(), Some("gpu 1"));
    // the earlier locks are free again
    eventually(LIMIT, || {
        is_free(&fx.gpu(0)) && is_free(fx.adm.roots().timed_lock())
    });
    drop(busy);
    // a concurrent fork's copy may hold it a moment longer
    eventually(LIMIT, || is_free(&fx.gpu(1)));
    let r = fx
        .adm
        .try_take(
            &scope(hosts(&[0, 1]), Timed::Exclusive),
            &mut gate,
            &mut [],
            &Plan::None,
        )
        .unwrap();
    assert!(r.is_ok());
    assert!(gate.is_some(), "the timed gate is kept at the head");
}

/// The lifetime of the record.
#[test]
fn the_record_goes_with_the_last_holder() {
    let fx = Fixture::new();
    let g = fx.admit(scope(hosts(&[1]), Timed::None));
    let path = fx.adm.roots().grant_path(g.id());
    assert!(path.exists());
    let copy = g.record().try_clone().unwrap();
    drop(g);
    assert!(path.exists(), "removed while a copy lives");
    drop(copy);
    // the last holder here was a bare copy: the record stays, dead, until the next admission sweeps it
    assert!(path.exists());
    eventually(LIMIT, || is_free(&path));
    // a record nobody holds (its holders died) is swept by the next admission
    let g = fx.admit(scope(hosts(&[1]), Timed::None));
    assert!(!path.exists());
    drop(g);
    let stale = fx.adm.roots().grant_path(&format!("{:032x}", 5));
    fs::write(&stale, "x").unwrap();
    let g = fx.admit(scope(hosts(&[1]), Timed::None));
    assert!(!stale.exists());
    drop(g);
}

#[test]
fn a_symbolic_link_for_the_queue_or_grants_is_refused() {
    let fx = Fixture::new();
    let elsewhere = fx.s.path().join("elsewhere");
    fs::create_dir(&elsewhere).unwrap();
    std::os::unix::fs::symlink(&elsewhere, fx.adm.roots().queue_dir()).unwrap();
    let e = fx
        .try_admit(scope(hosts(&[1]), Timed::None), Duration::from_millis(100))
        .unwrap_err();
    assert!(matches!(e, AdmissionError::Unusable(_)), "{e}");
    fs::remove_file(fx.adm.roots().queue_dir()).unwrap();
    eventually(LIMIT, || lock_free(&fx));
}

fn env_of(cmd: &Command, name: &str) -> Option<Option<String>> {
    cmd.get_envs()
        .find(|(k, _)| *k == name)
        .map(|(_, v)| v.map(|v| v.to_string_lossy().into_owned()))
}

/// The marker policy over the scope matrix, read from the command without spawning.
#[test]
fn markers_are_exported_only_where_they_are_true() {
    let fx = Fixture::new();
    let all = hosts(&[0, 1]);
    for h in [hosts(&[0]), hosts(&[1]), all] {
        for timed in [Timed::None, Timed::Shared, Timed::Exclusive] {
            let g = fx.admit(scope(h, timed));
            let mut cmd = Command::new("true");
            // stale markers of the parent
            cmd.env("LEO_TIMED_LOCK", "held")
                .env("LEO_GPU_LOCK", "held");
            g.inherit_into(&mut cmd).unwrap();
            assert_eq!(env_of(&cmd, "LEO_LEASE"), Some(Some(g.id().to_owned())));
            let timed_held = timed != Timed::None;
            assert_eq!(
                env_of(&cmd, "LEO_TIMED_LOCK"),
                Some(timed_held.then(|| "held".to_owned())),
                "{h:?} {timed:?}"
            );
            let legacy = timed == Timed::Exclusive && h == all;
            assert_eq!(
                env_of(&cmd, "LEO_GPU_LOCK"),
                Some(legacy.then(|| "held".to_owned())),
                "{h:?} {timed:?}"
            );
            drop(cmd);
            drop(g);
            eventually(LIMIT, || {
                is_free(&fx.gpu(0)) && is_free(&fx.gpu(1)) && is_free(fx.adm.roots().timed_lock())
            });
        }
    }
}

#[test]
fn a_both_host_request_goes_before_later_singles() {
    let fx = Fixture::new();
    let (tx, rx) = mpsc::channel::<&'static str>();
    let hold = fx.admit(scope(hosts(&[0]), Timed::None));
    let fxr = &fx;
    std::thread::scope(|sc| {
        let tx1 = tx.clone();
        let both = sc.spawn(move || {
            let g = fxr.admit(scope(hosts(&[0, 1]), Timed::None));
            tx1.send("both").unwrap();
            drop(g);
        });
        eventually(LIMIT, || fx.live_tickets() == 1);
        // a later single on the free host 1 queues behind the both-host request
        let single = sc.spawn(move || {
            let g = fxr.admit(scope(hosts(&[1]), Timed::None));
            tx.send("single").unwrap();
            drop(g);
        });
        eventually(LIMIT, || fx.live_tickets() == 2);
        assert!(
            rx.try_recv().is_err(),
            "a single overtook the both-host request"
        );
        drop(hold);
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), "both");
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), "single");
        both.join().unwrap();
        single.join().unwrap();
    });
}

fn one_of(fx: &Fixture, cands: &[u32], within: Duration) -> Result<crate::OneOf, AdmissionError> {
    settled(|| {
        fx.adm
            .admit_one_of(cands, Instant::now() + within, || false, vec![])
    })
}

/// The host a one-of grant took, from its scope and its record (which names only that host).
fn one_of_host(fx: &Fixture, g: &crate::OneOf) -> u32 {
    let sc = g.grant.scope();
    assert_eq!((sc.timed, sc.shm), (Timed::None, Shm::None));
    let rec = crate::authority::GrantRecord::decode(
        &fs::read(fx.adm.roots().grant_path(g.grant.id())).unwrap(),
    )
    .unwrap();
    assert_eq!((rec.hosts, rec.remote_hosts), (sc.hosts.bits(), 0));
    let h: Vec<u32> = sc.hosts.iter().collect();
    assert_eq!(h.len(), 1, "{sc:?}");
    h[0]
}

/// A one-of request is refused at once, touching nothing, for no candidate, a duplicate, a host outside the roots
/// and a nested admission.
#[test]
fn one_of_refusals_touch_nothing() {
    let fx = Fixture::new();
    let root = fx.s.path().to_owned();
    let before = tree(&root);
    for cands in [&[][..], &[1, 1], &[1, 2]] {
        let e = one_of(&fx, cands, Duration::from_millis(50)).unwrap_err();
        assert!(
            matches!(e, AdmissionError::InvalidScope(_)),
            "{cands:?}: {e}"
        );
    }
    let e = fx
        .adm
        .admit_one_of_hooked(
            &[1, 0],
            soon(),
            || false,
            true,
            vec![],
            |_| ControlFlow::Continue(()),
        )
        .unwrap_err();
    assert!(matches!(e, AdmissionError::NestedAdmission), "{e}");
    assert_eq!(tree(&root), before);
    eventually(LIMIT, || lock_free(&fx));
}

/// The preferred candidate when it is free, else the next; both busy (a legacy holder without a ticket) is a timeout
/// that names each candidate's blocker and leaves nothing behind. The ticket while it waits is the union.
#[test]
fn one_of_takes_the_first_free_candidate_in_order() {
    let fx = Fixture::new();
    let g = one_of(&fx, &[1, 0], LIMIT).unwrap();
    assert!(g.dropped.is_empty());
    assert_eq!(one_of_host(&fx, &g), 1);
    assert!(is_free(&fx.gpu(0)), "the other candidate is held");
    drop(g);
    eventually(LIMIT, || is_free(&fx.gpu(1)));
    let g = one_of(&fx, &[0, 1], LIMIT).unwrap();
    assert_eq!(one_of_host(&fx, &g), 0);
    drop(g);
    eventually(LIMIT, || is_free(&fx.gpu(0)));
    // host 1 held by a legacy GPU test (a flock, no ticket): host 0
    let legacy = take(&fx.gpu(1), Mode::Exclusive);
    let g = one_of(&fx, &[1, 0], LIMIT).unwrap();
    assert_eq!(one_of_host(&fx, &g), 0);
    // both busy: the waiter's ticket is the union of the candidates, then a timeout naming both blockers
    std::thread::scope(|sc| {
        let w = sc.spawn(|| one_of(&fx, &[1, 0], Duration::from_millis(500)));
        eventually(LIMIT, || fx.live_tickets() == 1);
        let q = fx.adm.queue_snapshot().unwrap();
        assert_eq!(q[0].1, Some(scope(hosts(&[0, 1]), Timed::None)));
        let e = w.join().unwrap().unwrap_err();
        assert!(
            matches!(e, AdmissionError::Timeout { ref waiting_for }
                if waiting_for == "host 1: gpu 1; host 0: gpu 0"),
            "{e}"
        );
    });
    eventually(LIMIT, || fx.live_tickets() == 0);
    let e = settled(|| {
        fx.adm
            .admit_one_of(&[1, 0], soon(), || true, vec![])
            .map(|_| ())
    })
    .unwrap_err();
    assert!(matches!(e, AdmissionError::Stopped), "{e}");
    eventually(LIMIT, || fx.live_tickets() == 0);
    drop(g);
    drop(legacy);
    eventually(LIMIT, || is_free(&fx.gpu(0)) && is_free(&fx.gpu(1)));
}

/// A stop is asked before the ticket, before every try and after a successful one: a stop that comes as the GPU is
/// taken is never followed by a record, and a stop before the ticket publishes none.
#[test]
fn a_stop_racing_a_free_gpu_grants_nothing() {
    let fx = Fixture::new();
    for (stop_at, enqueued) in [(1, false), (2, true), (3, true)] {
        let mut calls = 0;
        let mut seen = false;
        let e = settled(|| {
            calls = 0;
            fx.adm
                .admit_one_of_hooked(
                    &[1, 0],
                    soon(),
                    || {
                        calls += 1;
                        calls >= stop_at
                    },
                    false,
                    vec![],
                    |s| {
                        seen |= s == "Enqueued";
                        ControlFlow::Continue(())
                    },
                )
                .map(|_| ())
        })
        .unwrap_err();
        assert!(matches!(e, AdmissionError::Stopped), "{stop_at}: {e}");
        assert_eq!(seen, enqueued, "{stop_at}");
        eventually(LIMIT, || {
            fx.live_tickets() == 0 && is_free(&fx.gpu(0)) && is_free(&fx.gpu(1))
        });
        let grants = fx.adm.grants_snapshot().unwrap();
        assert!(grants.iter().all(|g| !g.live), "{stop_at}: {grants:?}");
    }
}

/// An older request for both hosts (timed exclusive) goes first though a candidate is free; an older single on one
/// candidate leaves the other to the one-of request.
#[test]
fn one_of_waits_for_an_older_conflicting_request_on_each_candidate() {
    let fx = Fixture::new();
    let hold = fx.admit(scope(hosts(&[0]), Timed::None));
    let fxr = &fx;
    std::thread::scope(|sc| {
        let (tx, rx) = mpsc::channel::<String>();
        let tx1 = tx.clone();
        let both = sc.spawn(move || {
            let g = fxr.admit(scope(hosts(&[0, 1]), Timed::Exclusive));
            tx1.send("both".into()).unwrap();
            drop(g);
        });
        eventually(LIMIT, || fx.live_tickets() == 1);
        let one = sc.spawn(move || {
            let g = one_of(fxr, &[1, 0], LIMIT).unwrap();
            tx.send(format!("one-of {}", one_of_host(fxr, &g))).unwrap();
        });
        eventually(LIMIT, || fx.live_tickets() == 2);
        assert!(is_free(&fx.gpu(1)));
        assert!(
            rx.try_recv().is_err(),
            "the one-of request overtook an older one"
        );
        drop(hold);
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), "both");
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), "one-of 1");
        both.join().unwrap();
        one.join().unwrap();
    });
    eventually(LIMIT, || fx.live_tickets() == 0);
    // an older single queued for host 0 blocks only that candidate
    let hold = fx.admit(scope(hosts(&[0]), Timed::None));
    std::thread::scope(|sc| {
        let single = sc.spawn(|| fx.admit(scope(hosts(&[0]), Timed::None)));
        eventually(LIMIT, || fx.live_tickets() == 1);
        let g = one_of(&fx, &[0, 1], LIMIT).unwrap();
        assert_eq!(one_of_host(&fx, &g), 1);
        drop(hold);
        drop(single.join().unwrap());
    });
}

/// A younger single request for a candidate waits behind a queued one-of request, even when the one-of request takes
/// the other host; two queued one-of requests end up on different hosts.
#[test]
fn younger_requests_queue_behind_a_one_of_request() {
    let fx = Fixture::new();
    let fxr = &fx;
    let (g0, g1) = (
        fx.admit(scope(hosts(&[0]), Timed::None)),
        fx.admit(scope(hosts(&[1]), Timed::None)),
    );
    std::thread::scope(|sc| {
        let (tx, rx) = mpsc::channel::<String>();
        let (release, wait) = mpsc::channel::<()>();
        let tx1 = tx.clone();
        let one = sc.spawn(move || {
            let g = one_of(fxr, &[1, 0], LIMIT).unwrap();
            tx1.send(format!("one-of {}", one_of_host(fxr, &g)))
                .unwrap();
            wait.recv_timeout(LIMIT).unwrap();
        });
        eventually(LIMIT, || fx.live_tickets() == 1);
        let single = sc.spawn(move || {
            let g = fxr.admit(scope(hosts(&[1]), Timed::None));
            tx.send("single".into()).unwrap();
            drop(g);
        });
        eventually(LIMIT, || fx.live_tickets() == 2);
        // host 1 frees: the older one-of request takes it, not the younger single
        drop(g1);
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), "one-of 1");
        assert!(rx.try_recv().is_err());
        release.send(()).unwrap();
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), "single");
        one.join().unwrap();
        single.join().unwrap();
    });
    // host 0 frees first: the one-of request takes it, and the younger single then runs on host 1 beside it
    let g1 = fx.admit(scope(hosts(&[1]), Timed::None));
    std::thread::scope(|sc| {
        let (tx, rx) = mpsc::channel::<String>();
        let (release, wait) = mpsc::channel::<()>();
        let tx1 = tx.clone();
        let one = sc.spawn(move || {
            let g = one_of(fxr, &[1, 0], LIMIT).unwrap();
            tx1.send(format!("one-of {}", one_of_host(fxr, &g)))
                .unwrap();
            wait.recv_timeout(LIMIT).unwrap();
        });
        eventually(LIMIT, || fx.live_tickets() == 1);
        let single = sc.spawn(move || {
            let g = fxr.admit(scope(hosts(&[1]), Timed::None));
            tx.send("single".into()).unwrap();
            drop(g);
        });
        eventually(LIMIT, || fx.live_tickets() == 2);
        drop(g0);
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), "one-of 0");
        drop(g1);
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), "single");
        release.send(()).unwrap();
        one.join().unwrap();
        single.join().unwrap();
    });
    // two one-of requests split across the hosts
    let (g0, g1) = (
        fx.admit(scope(hosts(&[0]), Timed::None)),
        fx.admit(scope(hosts(&[1]), Timed::None)),
    );
    let (release, wait) = mpsc::channel::<()>();
    let wait = std::sync::Mutex::new(wait);
    let wait = &wait;
    std::thread::scope(|sc| {
        let (tx, rx) = mpsc::channel::<u32>();
        let mut ones = Vec::new();
        for n in 1..=2 {
            let tx = tx.clone();
            ones.push(sc.spawn(move || {
                let g = one_of(fxr, &[1, 0], LIMIT).unwrap();
                tx.send(one_of_host(fxr, &g)).unwrap();
                wait.lock().unwrap().recv_timeout(LIMIT).unwrap();
            }));
            eventually(LIMIT, || fx.live_tickets() == n);
        }
        drop(g1);
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), 1);
        drop(g0);
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), 0);
        release.send(()).unwrap();
        release.send(()).unwrap();
        for o in ones {
            o.join().unwrap();
        }
    });
    eventually(LIMIT, || {
        fx.live_tickets() == 0 && is_free(&fx.gpu(0)) && is_free(&fx.gpu(1))
    });
}

/// How often a queued request polls, and what it still notices in time. Its rounds are counted by its `stop`, which
/// every round asks once. The tests bound its sleeps from below by counting rounds, which load cannot break, and only
/// loosely from above.
mod polling {
    use super::*;
    use crate::admission::{BEHIND_POLL_MAX, BEHIND_POLL_MIN};
    use crate::queue::{self, Ticket};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};

    /// What a request behind another notices within one of its sleeps, on a loaded machine.
    const BOUND: Duration = BEHIND_POLL_MAX.saturating_add(Duration::from_secs(1));

    fn single(h: u32) -> Scope {
        scope(hosts(&[h]), Timed::None)
    }

    /// Another request's ticket for host `h`: live until it leaves the queue (`leave(true)`) or dies (`leave(false)`:
    /// its lock goes, its file stays).
    fn ticket(fx: &Fixture, h: u32) -> Ticket {
        let dir = fx.adm.roots().queue_dir();
        fs::create_dir_all(&dir).unwrap();
        queue::create(&dir, &single(h)).unwrap()
    }

    #[derive(Default)]
    struct Waiter {
        rounds: AtomicU32,
        at_head: AtomicBool,
        stop: AtomicBool,
    }

    impl Waiter {
        fn stop(&self) -> bool {
            self.rounds.fetch_add(1, SeqCst);
            self.stop.load(SeqCst)
        }

        fn step(&self, step: &str) -> ControlFlow<()> {
            self.at_head.fetch_or(step == "AtHead", SeqCst);
            ControlFlow::Continue(())
        }

        fn admit(&self, fx: &Fixture, h: u32, within: Duration) -> Result<Grant, AdmissionError> {
            settled(|| {
                let until = Instant::now() + within;
                let step = |s: &str| self.step(s);
                (fx.adm).admit_hooked(single(h), until, || self.stop(), false, step)
            })
        }

        fn one_of(
            &self,
            fx: &Fixture,
            cands: &[u32],
            within: Duration,
        ) -> Result<crate::OneOf, AdmissionError> {
            settled(|| {
                let until = Instant::now() + within;
                let step = |s: &str| self.step(s);
                (fx.adm).admit_one_of_hooked(cands, until, || self.stop(), false, vec![], step)
            })
        }

        /// How long `n` more rounds take: at least `n - 1` sleeps.
        fn rounds(&self, n: u32) -> Duration {
            let (start, from) = (Instant::now(), self.rounds.load(SeqCst));
            eventually(LIMIT, || self.rounds.load(SeqCst) >= from + n);
            start.elapsed()
        }

        fn is_slow(&self) -> bool {
            self.rounds(3) >= 2 * BEHIND_POLL_MIN
        }

        fn is_fast(&self) -> bool {
            self.rounds(5) < 4 * BEHIND_POLL_MIN
        }
    }

    #[test]
    fn a_waiter_polls_slowly_behind_a_ticket_and_fast_at_the_head() {
        let fx = Fixture::new();
        let busy = take(&fx.gpu(0), Mode::Exclusive);
        let first = ticket(&fx, 0);
        let w = Waiter::default();
        std::thread::scope(|sc| {
            let t = sc.spawn(|| w.admit(&fx, 0, LIMIT));
            let slow = w.is_slow() && !w.at_head.load(SeqCst);
            first.leave(true);
            eventually(LIMIT, || w.at_head.load(SeqCst));
            let fast = w.is_fast();
            assert!(!t.is_finished(), "granted while the GPU was held");
            drop(busy);
            t.join().unwrap().unwrap();
            assert!(slow, "fast behind a ticket");
            assert!(fast, "slow at the head");
        });
    }

    /// A one-of request is slow only while every candidate has an earlier ticket.
    #[test]
    fn a_one_of_waiter_is_fast_at_the_head_for_one_candidate() {
        let fx = Fixture::new();
        let busy = take(&fx.gpu(1), Mode::Exclusive);
        let (first0, first1) = (ticket(&fx, 0), ticket(&fx, 1));
        let w = Waiter::default();
        std::thread::scope(|sc| {
            let t = sc.spawn(|| w.one_of(&fx, &[0, 1], LIMIT));
            // asked once before the ticket, too
            w.rounds(2);
            let slow = w.is_slow();
            first1.leave(true);
            eventually(LIMIT, || w.at_head.load(SeqCst));
            let fast = w.is_fast();
            drop(busy);
            let g = t.join().unwrap().unwrap();
            assert_eq!(one_of_host(&fx, &g), 1);
            assert!(slow, "fast behind a ticket for each candidate");
            assert!(fast, "slow at the head for host 1");
        });
        first0.leave(true);
    }

    /// A stop and a drain end a request behind another within one slow interval.
    #[test]
    fn a_stop_and_a_drain_end_a_slow_waiter_within_an_interval() {
        let fx = Fixture::new();
        let first = ticket(&fx, 0);
        for drain in [false, true] {
            let w = Waiter::default();
            std::thread::scope(|sc| {
                let t = sc.spawn(|| w.admit(&fx, 0, LIMIT));
                w.rounds(1);
                let start = Instant::now();
                if drain {
                    // the drain waits for the waiter to leave
                    drop(fx.adm.epoch().lock_draining(soon(), || false).unwrap());
                } else {
                    w.stop.store(true, SeqCst);
                }
                let e = t.join().unwrap().unwrap_err();
                let took = start.elapsed();
                assert!(took <= BOUND, "{e}: {took:?}");
                match e {
                    AdmissionError::Stopped => assert!(!drain),
                    AdmissionError::TransitionPending => assert!(drain),
                    e => panic!("{e}"),
                }
            });
        }
        first.leave(true);
    }

    /// No sleep behind another request passes the deadline: one that did would end after the shortest slow interval at
    /// the earliest, in every attempt.
    #[test]
    fn a_deadline_ends_a_slow_waiter_on_time() {
        let fx = Fixture::new();
        let first = ticket(&fx, 0);
        let within = Duration::from_millis(50);
        for one_of in [false, true] {
            let on_time = (0..5).any(|_| {
                let w = Waiter::default();
                let start = Instant::now();
                let (e, want) = if one_of {
                    let r = w.one_of(&fx, &[0], within);
                    (r.map(|_| ()).unwrap_err(), "host 0: ticket 1")
                } else {
                    let r = w.admit(&fx, 0, within);
                    (r.map(|_| ()).unwrap_err(), "ticket 1")
                };
                let took = start.elapsed();
                assert!(
                    matches!(&e, AdmissionError::Timeout { waiting_for } if waiting_for == want),
                    "{e}"
                );
                assert!(took >= within, "{took:?}");
                took < BEHIND_POLL_MIN
            });
            assert!(on_time, "every attempt overslept its deadline");
        }
        first.leave(true);
    }

    /// Conflicting requests are granted in order of arrival, each within one slow interval though the lease before it
    /// ends at once.
    #[test]
    fn waiters_are_granted_in_order_behind_leases_that_end_at_once() {
        let fx = Fixture::new();
        let hold = fx.admit(single(0));
        let log = Mutex::new(Vec::new());
        std::thread::scope(|sc| {
            for n in 1..=4 {
                let (fx, log) = (&fx, &log);
                sc.spawn(move || {
                    let g = fx.admit(single(0));
                    // under the grant, so in the order of the grants
                    log.lock().unwrap().push((n, Instant::now()));
                    drop(g);
                });
                eventually(LIMIT, || fx.live_tickets() == n);
            }
            drop(hold);
        });
        let log = log.into_inner().unwrap();
        let order: Vec<usize> = log.iter().map(|(n, _)| *n).collect();
        assert_eq!(order, [1, 2, 3, 4]);
        for pair in log.windows(2) {
            let took = pair[1].1 - pair[0].1;
            assert!(
                took <= BOUND,
                "{took:?} from a lease's end to the next grant"
            );
        }
    }

    /// The ticket a request waits behind goes while another earlier one still conflicts: the request waits on behind
    /// that one, with the GPU free all along, and is granted once it goes too.
    fn a_blocker_goes_before_another(first_dies: bool) {
        let fx = Fixture::new();
        let (first, second) = (ticket(&fx, 0), ticket(&fx, 0));
        let w = Waiter::default();
        std::thread::scope(|sc| {
            let t = sc.spawn(|| w.admit(&fx, 0, LIMIT));
            w.rounds(1);
            first.leave(!first_dies);
            // the last of them began after that
            w.rounds(2);
            let waited = !w.at_head.load(SeqCst);
            second.leave(first_dies);
            t.join().unwrap().unwrap();
            assert!(waited, "granted past the second ticket");
        });
    }

    #[test]
    fn a_waiter_finds_the_next_blocker_when_its_blocker_dies() {
        a_blocker_goes_before_another(true);
    }

    #[test]
    fn a_waiter_finds_the_next_blocker_when_its_blocker_withdraws() {
        a_blocker_goes_before_another(false);
    }
}

/// With the descriptor table filled past 100, a grant's child still gets exactly its descriptors at the fixed
/// numbers, and keeps the epoch busy by itself.
#[test]
fn a_crowded_descriptor_table_does_not_disturb_the_children_numbers() {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::fs::MetadataExt;
    use std::process::Stdio;
    let fx = Fixture::new();
    // fill the table up to 99, so the grant's own descriptors would be numbered 100 and up
    let mut filler = Vec::new();
    loop {
        let f = fs::File::open("/dev/null").unwrap();
        let n = std::os::fd::AsRawFd::as_raw_fd(&f);
        filler.push(f);
        if n >= 99 {
            break;
        }
    }
    let g = fx.admit(scope(hosts(&[0, 1]), Timed::Exclusive));
    for l in g.leases() {
        assert!(std::os::fd::AsRawFd::as_raw_fd(l) >= crate::admission::FD_PARENT_MIN);
    }
    let mut cmd = Command::new("perl");
    cmd.args([
        "-e",
        r#"my @keep;
           for my $n (100, 101, 102, 110, 111) {
             open(my $f, "<&=", $n) or do { print "$n=none\n"; next };
             push @keep, $f;
             my @s = stat($f); print "$n=$s[0].$s[1]\n";
           }
           $| = 1; <STDIN>;"#,
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped());
    g.inherit_into(&mut cmd).unwrap();
    let mut child = cmd.spawn().unwrap();
    let want = |p: &Path| {
        let md = fs::metadata(p).unwrap();
        (md.dev(), md.ino())
    };
    let roots = fx.adm.roots();
    let expected = [
        (100, want(&roots.grant_path(g.id()))),
        (101, want(&roots.epoch().journal_dir().join("journal.lock"))),
        (102, want(roots.timed_lock())),
        (110, want(&fx.gpu(0))),
        (111, want(&fx.gpu(1))),
    ];
    let mut out = BufReader::new(child.stdout.take().unwrap());
    for (n, (dev, ino)) in expected {
        let mut line = String::new();
        out.read_line(&mut line).unwrap();
        assert_eq!(line.trim(), format!("{n}={dev}.{ino}"));
    }
    // only the child holds the grant now
    drop(g);
    drop(filler);
    assert!(matches!(fx.adm.epoch().lock(), Err(EpochError::Busy)));
    assert!(!is_free(&fx.gpu(1)));
    child.stdin.take().unwrap().flush().unwrap();
    drop(child.stdin.take());
    child.wait().unwrap();
    eventually(LIMIT, || fx.adm.epoch().lock().is_ok());
}

/// Segments: requests checked before anything is touched, a fill that becomes resident parts, attaches bound to one
/// live generation, fills that find a live, stale or busy segment, replaces. One process; the part holders serve in
/// threads.
pub(crate) mod segments {
    use super::*;
    use crate::admission::SegmentRequest;
    use crate::authority::{AuthorityError, GrantRecord, LockRole, Slot, verify_from};
    use crate::segment::{
        DrainError, Peer, ReleaseOutcome, ResidentPart, SegmentRoots, ServeEnd, handshake,
        read_advert, request_release, try_users_shared,
    };
    use crate::segment_tests::{KEY, Server, far, serve, soon as soon_some};
    use std::os::fd::AsRawFd;

    const KEY2: &str = "5e6d000000000000000000000000000000000000000000000000000000000002";

    pub(crate) fn fill_scope() -> Scope {
        Scope {
            hosts: hosts(&[0, 1]),
            timed: Timed::Exclusive,
            shm: Shm::Fill,
        }
    }

    pub(crate) fn attach_scope(list: &[u32]) -> Scope {
        Scope {
            hosts: hosts(list),
            timed: Timed::None,
            shm: Shm::Attach,
        }
    }

    pub(crate) fn fill(key: &str) -> SegmentRequest {
        SegmentRequest::Fill { key: key.into() }
    }

    fn attach(generation: &str) -> SegmentRequest {
        SegmentRequest::Attach {
            generation: generation.into(),
        }
    }

    fn random_id_text() -> String {
        crate::random_id().unwrap()
    }

    impl Fixture {
        pub(crate) fn segment(
            &self,
            req: &SegmentRequest,
            sc: Scope,
            within: Duration,
        ) -> Result<Grant, AdmissionError> {
            settled(|| {
                self.adm
                    .admit_segment(sc, req, Instant::now() + within, || false)
            })
        }

        pub(crate) fn seg(&self, h: u32) -> SegmentRoots {
            self.adm.roots().segment(h).unwrap()
        }
    }

    /// A fill of both hosts, published and serving: its generation and its servers (hosts ascending).
    pub(crate) fn resident(fx: &Fixture, key: &str) -> (String, Vec<Server>) {
        let g = fx.segment(&fill(key), fill_scope(), LIMIT).unwrap();
        let generation = g.generation().unwrap().to_owned();
        let servers = g
            .into_residents()
            .unwrap()
            .into_iter()
            .map(|mut p| {
                p.publish().unwrap();
                serve(p)
            })
            .collect();
        (generation, servers)
    }

    /// Asks each server's generation to release, and drains and reclaims every part (no users).
    fn release_all(fx: &Fixture, generation: &str, servers: Vec<Server>) {
        for (h, server) in servers.into_iter().enumerate() {
            let asked = request_release(&fx.seg(h as u32), generation).unwrap();
            assert_eq!(asked, ReleaseOutcome::Requested);
            let (part, end) = server.join();
            assert_eq!(end, ServeEnd::Released);
            part.drain(far(), |_| {}, || false)
                .unwrap()
                .reclaim()
                .unwrap();
        }
    }

    /// What a child of `g` finds at descriptors `fds`: `none`, or the device and inode there.
    fn child_fds(g: &Grant, fds: &[i32]) -> Vec<String> {
        let list = fds
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let mut cmd = Command::new("perl");
        cmd.args([
            "-e",
            &format!(
                r#"for my $n ({list}) {{
                     if (open(my $f, "<&=", $n)) {{ my @s = stat($f); print "$s[0].$s[1]\n" }}
                     else {{ print "none\n" }}
                   }}"#
            ),
        ]);
        g.inherit_into(&mut cmd).unwrap();
        // macOS can kill a child that `fork` made in a multithreaded process before it reaches `exec`: try again
        for _ in 0..10 {
            let out = cmd.output().unwrap();
            if std::os::unix::process::ExitStatusExt::signal(&out.status) == Some(libc::SIGKILL) {
                continue;
            }
            assert!(out.status.success(), "{:?}", out.status);
            return String::from_utf8(out.stdout)
                .unwrap()
                .lines()
                .map(String::from)
                .collect();
        }
        panic!("the child keeps being killed before exec");
    }

    fn dev_ino(p: &Path) -> String {
        use std::os::unix::fs::MetadataExt;
        let md = fs::metadata(p).unwrap();
        format!("{}.{}", md.dev(), md.ino())
    }

    fn record(fx: &Fixture, g: &Grant) -> GrantRecord {
        GrantRecord::decode(&fs::read(fx.adm.roots().grant_path(g.id())).unwrap()).unwrap()
    }

    /// Rewrites host `h`'s advertisement through `f`.
    fn edit_ad(fx: &Fixture, h: u32, f: impl FnOnce(&mut serde_json::Value)) {
        let path = fx.seg(h).ad_path();
        let mut v: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        f(&mut v);
        fs::write(&path, serde_json::to_vec(&v).unwrap()).unwrap();
    }

    #[test]
    fn segment_requests_are_checked_before_anything_is_touched() {
        let fx = Fixture::short();
        let before = tree(fx.s.path());
        let g = random_id_text();
        let refused = |sc: Scope, req: &SegmentRequest| {
            fx.segment(req, sc, Duration::from_millis(50)).unwrap_err()
        };
        // a segment scope through admit, and a request that does not match its scope
        let e = fx
            .try_admit(attach_scope(&[1]), Duration::from_millis(50))
            .unwrap_err();
        assert!(matches!(e, AdmissionError::Unsupported(_)), "{e}");
        let e = fx
            .try_admit(fill_scope(), Duration::from_millis(50))
            .unwrap_err();
        assert!(matches!(e, AdmissionError::Unsupported(_)), "{e}");
        let none = scope(hosts(&[1]), Timed::None);
        assert!(matches!(
            refused(none, &attach(&g)),
            AdmissionError::InvalidScope(_)
        ));
        assert!(matches!(
            refused(fill_scope(), &attach(&g)),
            AdmissionError::InvalidScope(_)
        ));
        // a fill covers every host with the timed lock exclusive; ids and keys are well formed
        let one = Scope {
            hosts: hosts(&[1]),
            ..fill_scope()
        };
        let shared = Scope {
            timed: Timed::Shared,
            ..fill_scope()
        };
        for sc in [one, shared] {
            assert!(matches!(
                refused(sc, &fill(KEY)),
                AdmissionError::InvalidScope(_)
            ));
        }
        assert!(matches!(
            refused(fill_scope(), &fill("ab")),
            AdmissionError::InvalidScope(_)
        ));
        let bad = SegmentRequest::Replace {
            generation: "x".into(),
            key: KEY.into(),
        };
        assert!(matches!(
            refused(fill_scope(), &bad),
            AdmissionError::InvalidScope(_)
        ));
        assert!(matches!(
            refused(attach_scope(&[1]), &attach("x")),
            AdmissionError::InvalidScope(_)
        ));
        // no segment at all: nothing to attach to, and nothing is created
        let e = refused(attach_scope(&[0, 1]), &attach(&g));
        assert!(matches!(e, AdmissionError::NoSegment(_)), "{e}");
        assert_eq!(tree(fx.s.path()), before);
        eventually(LIMIT, || fx.adm.epoch().lock().is_ok());
    }

    /// A fill's grant: its record and authority, no state lock for its children, then resident parts; an attach to
    /// them: its record, authority and children's descriptors, until the generation drains.
    #[test]
    fn segment_fill_becomes_resident_parts_and_an_attach_holds_their_users_locks() {
        let fx = Fixture::short();
        let g = fx.segment(&fill(KEY), fill_scope(), LIMIT).unwrap();
        let generation = g.generation().unwrap().to_owned();
        let rec = record(&fx, &g);
        assert_eq!(
            (rec.shm, rec.generation.as_deref()),
            (Shm::Fill, Some(&*generation))
        );
        for h in [0, 1] {
            let l = rec.lock(LockRole::ShmState, Some(h)).unwrap();
            assert_eq!(
                l.path,
                fx.adm.roots().segment_state_lock(h).to_str().unwrap()
            );
        }
        let a = verify_from(&fx.adm, Some(g.id()), &|s| g.fd_for(s)).unwrap();
        assert_eq!((a.shm, a.shm_held), (Shm::Fill, vec![0, 1]));
        // the state locks stay with this process
        assert!(matches!(
            g.inherit_into(&mut Command::new("true")),
            Err(AdmissionError::Unsupported(_))
        ));
        // record, epoch, timed and the two GPUs: no state lock
        assert_eq!(g.leases().len(), 5);
        // no generation is advertised yet; the users locks are free
        for h in [0, 1] {
            assert_eq!(read_advert(&fx.seg(h)).unwrap(), None);
            eventually(LIMIT, || is_free(&fx.seg(h).users_lock()));
        }
        let record_path = fx.adm.roots().grant_path(g.id());
        let mut parts = g.into_residents().unwrap();
        // the record is closed (removed, unless a fork's copy held it a moment: then nobody holds it)
        eventually(LIMIT, || {
            match crate::lease_fd::open_existing(&record_path) {
                Ok(f) => crate::gpu::try_flock_op(&f, &record_path, libc::LOCK_EX).unwrap(),
                Err(_) => true,
            }
        });
        assert_eq!(parts.len(), 2);
        assert!(parts.iter().all(|p| p.generation() == generation));
        assert!(matches!(fx.adm.epoch().lock(), Err(EpochError::Busy)));
        for p in &mut parts {
            p.publish().unwrap();
        }
        let mut servers = parts.into_iter().map(serve);
        let s0 = servers.next().unwrap();
        let s1 = servers.next().unwrap();

        let a = fx
            .segment(&attach(&generation), attach_scope(&[0, 1]), LIMIT)
            .unwrap();
        assert_eq!(a.generation(), Some(&*generation));
        let rec = record(&fx, &a);
        assert_eq!(rec.shm, Shm::Attach);
        let users = [0, 1].map(|h| fx.seg(h).users_lock());
        for h in [0, 1] {
            let l = rec.lock(LockRole::ShmUsers, Some(h)).unwrap();
            assert_eq!(l.path, users[h as usize].to_str().unwrap());
        }
        let auth = verify_from(&fx.adm, Some(a.id()), &|s| a.fd_for(s)).unwrap();
        assert_eq!((auth.shm, auth.shm_held), (Shm::Attach, vec![0, 1]));
        assert_eq!(
            child_fds(&a, &[142, 143]),
            [dev_ino(&users[0]), dev_ino(&users[1])]
        );
        // a fill now finds the generation resident
        let e = fx.segment(&fill(KEY2), fill_scope(), LIMIT).unwrap_err();
        assert!(
            matches!(&e, AdmissionError::Resident { generation: g, key } if *g == generation && key == KEY),
            "{e}"
        );
        // host 0 starts draining: the attach no longer verifies, and the drain waits for it
        assert_eq!(
            request_release(&fx.seg(0), &generation).unwrap(),
            ReleaseOutcome::Requested
        );
        let e = verify_from(&fx.adm, Some(a.id()), &|s| a.fd_for(s)).unwrap_err();
        assert!(matches!(e, AuthorityError::SegmentGone(_)), "{e}");
        let (part, _) = s0.join();
        let r = part.drain(
            far(),
            |_| {},
            || {
                std::thread::sleep(Duration::from_millis(100));
                true
            },
        );
        assert!(matches!(r, Err(DrainError::Abandoned)), "{r:?}");
        drop(a);
        drop(s1);
    }

    #[test]
    fn segment_attach_refuses_what_is_not_advertised() {
        let fx = Fixture::short();
        let (generation, servers) = resident(&fx, KEY);
        let refused = |sc: Scope, g: &str| {
            let before = tree(fx.s.path());
            let e = fx.segment(&attach(g), sc, LIMIT).unwrap_err();
            assert_eq!(tree(fx.s.path()), before);
            e
        };
        // another generation
        let e = refused(attach_scope(&[0, 1]), &random_id_text());
        assert!(matches!(e, AdmissionError::NoSegment(_)), "{e}");
        // host 1's advertisement of another epoch, then covering only host 1
        let ad = fs::read(fx.seg(1).ad_path()).unwrap();
        edit_ad(&fx, 1, |v| v["epoch"] = random_id_text().into());
        let e = refused(attach_scope(&[0, 1]), &generation);
        assert!(matches!(e, AdmissionError::NoSegment(_)), "{e}");
        fs::write(fx.seg(1).ad_path(), &ad).unwrap();
        edit_ad(&fx, 1, |v| v["hosts"] = 0b10.into());
        let e = refused(attach_scope(&[0, 1]), &generation);
        assert!(matches!(e, AdmissionError::NoSegment(_)), "{e}");
        // a single-host attach that the advertisement covers is fine
        drop(
            fx.segment(&attach(&generation), attach_scope(&[1]), LIMIT)
                .unwrap(),
        );
        fs::write(fx.seg(1).ad_path(), &ad).unwrap();
        // host 0's advertisement missing
        let ad0 = fs::read(fx.seg(0).ad_path()).unwrap();
        fs::remove_file(fx.seg(0).ad_path()).unwrap();
        let e = refused(attach_scope(&[0, 1]), &generation);
        assert!(matches!(e, AdmissionError::NoSegment(_)), "{e}");
        fs::write(fx.seg(0).ad_path(), &ad0).unwrap();
        drop(
            fx.segment(&attach(&generation), attach_scope(&[0, 1]), LIMIT)
                .unwrap(),
        );
        drop(servers);
    }

    /// An attach queued behind a GPU grant whose generation drains meanwhile is `SegmentGone` at the head, holding
    /// nothing.
    #[test]
    fn segment_attach_whose_generation_drains_while_queued_is_gone() {
        let fx = Fixture::short();
        let (generation, servers) = resident(&fx, KEY);
        let blocker = fx.admit(scope(hosts(&[0]), Timed::None));
        std::thread::scope(|sc| {
            let waiter =
                sc.spawn(|| fx.segment(&attach(&generation), attach_scope(&[0, 1]), LIMIT));
            eventually(LIMIT, || fx.live_tickets() == 1);
            release_all(&fx, &generation, servers);
            drop(blocker);
            let e = waiter.join().unwrap().unwrap_err();
            assert!(
                matches!(&e, AdmissionError::SegmentGone { generation: g } if *g == generation),
                "{e}"
            );
        });
        eventually(LIMIT, || fx.live_tickets() == 0);
        eventually(LIMIT, || {
            [0, 1]
                .iter()
                .all(|h| is_free(&fx.gpu(*h)) && is_free(&fx.seg(*h).users_lock()))
        });
    }

    /// A fill: a dead holder's users keep it waiting with the stale files untouched; once they go it reclaims them. A
    /// busy host leaves the others free.
    #[test]
    fn segment_fill_waits_for_a_dead_holders_users_and_takes_all_or_nothing() {
        let fx = Fixture::short();
        let (generation, servers) = resident(&fx, KEY);
        // a user of host 0, then the holders die: their state locks close, their files stay
        let user = soon_some(|| try_users_shared(&fx.seg(0)).unwrap());
        let ads = [0, 1].map(|h| fs::read(fx.seg(h).ad_path()).unwrap());
        drop(servers);
        for h in [0, 1] {
            fs::write(fx.seg(h).ad_path(), &ads[h as usize]).unwrap();
            drop(std::os::unix::net::UnixListener::bind(fx.seg(h).sock_path(&generation)).unwrap());
        }
        let before = tree(&fx.adm.roots().segment_dir(0));
        let e = fx
            .segment(&fill(KEY2), fill_scope(), Duration::from_millis(300))
            .unwrap_err();
        // (what the last try met: the users lock, or a moment's copy of a lock in a forked child of another test)
        assert!(
            matches!(&e, AdmissionError::Timeout { waiting_for } if waiting_for.contains("of host 0")),
            "{e}"
        );
        eventually(LIMIT, || {
            matches!(
                crate::segment::try_take_segment(&fx.seg(0)),
                Ok(crate::segment::Take::UsersBusy)
            )
        });
        assert_eq!(tree(&fx.adm.roots().segment_dir(0)), before);
        // an attach to the dead generation is gone at the head
        let e = fx
            .segment(&attach(&generation), attach_scope(&[1]), LIMIT)
            .unwrap_err();
        assert!(matches!(e, AdmissionError::SegmentGone { .. }), "{e}");
        drop(user);
        let g = fx.segment(&fill(KEY2), fill_scope(), LIMIT).unwrap();
        for h in [0, 1] {
            assert_eq!(read_advert(&fx.seg(h)).unwrap(), None);
            assert!(!fx.seg(h).sock_path(&generation).exists());
        }
        drop(g);
        // host 1's state lock busy without a live generation: waited for, and host 0 is left free
        eventually(LIMIT, || {
            [0, 1]
                .iter()
                .all(|h| is_free(&fx.seg(*h).state_lock()) && is_free(&fx.seg(*h).users_lock()))
        });
        let busy = take(&fx.seg(1).state_lock(), Mode::Exclusive);
        let e = fx
            .segment(&fill(KEY2), fill_scope(), Duration::from_millis(200))
            .unwrap_err();
        assert!(
            matches!(&e, AdmissionError::Timeout { waiting_for } if waiting_for.contains("segment")),
            "{e}"
        );
        eventually(LIMIT, || {
            is_free(&fx.seg(0).state_lock()) && is_free(&fx.seg(0).users_lock())
        });
        drop(busy);
    }

    /// A replace asks its generation to release, waits for the part to drain, and fills; a later replace of the old
    /// generation finds the new one (`Replaced`) and releases nothing.
    #[test]
    fn segment_replace_releases_its_generation_and_no_other() {
        let fx = Fixture::short();
        let (generation, servers) = resident(&fx, KEY);
        let replace = SegmentRequest::Replace {
            generation: generation.clone(),
            key: KEY2.into(),
        };
        let new = std::thread::scope(|sc| {
            let replacer = sc.spawn(|| fx.segment(&replace, fill_scope(), LIMIT));
            let parts: Vec<ResidentPart> = servers
                .into_iter()
                .map(|s| {
                    let (part, end) = s.join();
                    assert_eq!(end, ServeEnd::Released);
                    part
                })
                .collect();
            // the old parts still hold their state locks: the replace waits
            std::thread::sleep(Duration::from_millis(100));
            assert!(!replacer.is_finished());
            for part in parts {
                part.drain(far(), |_| {}, || false)
                    .unwrap()
                    .reclaim()
                    .unwrap();
            }
            replacer.join().unwrap().unwrap()
        });
        let new_generation = new.generation().unwrap().to_owned();
        assert_ne!(new_generation, generation);
        let servers: Vec<Server> = new
            .into_residents()
            .unwrap()
            .into_iter()
            .map(|mut p| {
                p.publish().unwrap();
                serve(p)
            })
            .collect();
        let e = fx.segment(&replace, fill_scope(), LIMIT).unwrap_err();
        assert!(
            matches!(&e, AdmissionError::Replaced { generation: g } if *g == new_generation),
            "{e}"
        );
        for h in [0, 1] {
            handshake(
                &fx.seg(h),
                &new_generation,
                &format!("{:032x}", 1),
                Peer::Probe,
            )
            .unwrap();
        }
        drop(servers);
    }

    /// A part that publishes only after the replace began still gets the release: it is sent again at every poll.
    #[test]
    fn segment_replace_reaches_a_part_that_publishes_late() {
        let fx = Fixture::short();
        let g = fx.segment(&fill(KEY), fill_scope(), LIMIT).unwrap();
        let generation = g.generation().unwrap().to_owned();
        let parts = g.into_residents().unwrap();
        let replace = SegmentRequest::Replace {
            generation: generation.clone(),
            key: KEY2.into(),
        };
        std::thread::scope(|sc| {
            let replacer = sc.spawn(|| fx.segment(&replace, fill_scope(), LIMIT));
            std::thread::sleep(Duration::from_millis(200));
            assert!(!replacer.is_finished());
            for mut part in parts {
                part.publish().unwrap();
                let (part, end) = serve(part).join();
                assert_eq!(end, ServeEnd::Released);
                part.drain(far(), |_| {}, || false)
                    .unwrap()
                    .reclaim()
                    .unwrap();
            }
            drop(replacer.join().unwrap().unwrap());
        });
    }

    /// A fill's residency check only probes the live generation: it is no peer the drain names at its deadline; an
    /// attach is.
    #[test]
    fn segment_a_residency_probe_is_no_drain_peer() {
        let fx = Fixture::short();
        let (generation, servers) = resident(&fx, KEY);
        // the fill probes host 0 and finds it resident
        let e = fx.segment(&fill(KEY2), fill_scope(), LIMIT).unwrap_err();
        assert!(matches!(e, AdmissionError::Resident { .. }), "{e}");
        // host 0: a user that never handshook; host 1: an attach of this process
        let user0 = soon_some(|| try_users_shared(&fx.seg(0)).unwrap());
        let a = fx
            .segment(&attach(&generation), attach_scope(&[1]), LIMIT)
            .unwrap();
        let mut named = Vec::new();
        for (h, s) in servers.into_iter().enumerate() {
            request_release(&fx.seg(h as u32), &generation).unwrap();
            let (part, _) = s.join();
            let got = std::cell::RefCell::new(None);
            let r = part.drain(
                Instant::now(),
                |pids| *got.borrow_mut() = Some(pids.to_vec()),
                || got.borrow().is_some(),
            );
            assert!(matches!(r, Err(DrainError::Abandoned)), "{r:?}");
            named.push(got.into_inner().unwrap());
        }
        assert_eq!(named, [vec![], vec![std::process::id()]]);
        drop((a, user0));
    }

    /// A fill does not reclaim an advertisement that records other lock files than those at the names now: a holder
    /// or users of that generation may still hold the old files.
    #[test]
    fn segment_a_fill_refuses_an_advertisement_of_replaced_lock_files() {
        let fx = Fixture::short();
        let (_generation, servers) = resident(&fx, KEY);
        let ad = fs::read(fx.seg(0).ad_path()).unwrap();
        drop(servers);
        fs::write(fx.seg(0).ad_path(), &ad).unwrap();
        fs::rename(fx.seg(0).users_lock(), fx.s.path().join("users.old")).unwrap();
        let e = fx.segment(&fill(KEY2), fill_scope(), LIMIT).unwrap_err();
        assert!(
            matches!(&e, AdmissionError::Unusable(why) if why.contains("replaced")),
            "{e}"
        );
        assert_eq!(fs::read(fx.seg(0).ad_path()).unwrap(), ad);
        eventually(LIMIT, || {
            is_free(&fx.seg(0).state_lock()) && is_free(&fx.seg(1).state_lock())
        });
    }

    /// A fresh users descriptor in the attach's slot verifies while the generation is live (it then holds a shared
    /// lock), and never once the generation drains.
    #[test]
    fn segment_a_fresh_users_descriptor_does_not_verify_after_the_drain() {
        let fx = Fixture::short();
        let (generation, servers) = resident(&fx, KEY);
        let a = fx
            .segment(&attach(&generation), attach_scope(&[0]), LIMIT)
            .unwrap();
        let fresh = fs::File::open(fx.seg(0).users_lock()).unwrap();
        let with = |s: Slot| match s {
            Slot::Shm(0) => Some(fresh.as_raw_fd()),
            other => a.fd_for(other),
        };
        verify_from(&fx.adm, Some(a.id()), &with).unwrap();
        let mut servers = servers.into_iter();
        let s0 = servers.next().unwrap();
        request_release(&fx.seg(0), &generation).unwrap();
        let e = verify_from(&fx.adm, Some(a.id()), &with).unwrap_err();
        assert!(matches!(e, AuthorityError::SegmentGone(_)), "{e}");
        // the attach and the fresh description go: the part drains and reclaims, leaving nothing to attach to
        drop(a);
        let (part, _) = s0.join();
        drop(fresh);
        part.drain(far(), |_| {}, || false)
            .unwrap()
            .reclaim()
            .unwrap();
        assert_eq!(read_advert(&fx.seg(0)).unwrap(), None);
        assert!(!fx.seg(0).sock_path(&generation).exists());
        eventually(LIMIT, || is_free(&fx.seg(0).users_lock()));
        drop(servers);
    }
}
