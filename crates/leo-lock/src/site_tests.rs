//! The state-dir layout: its paths make valid epoch and admission roots, its status creates nothing (no state dir,
//! empty or partial dirs, an orphan link, a corrupt journal, a committed epoch), the gate of every status, and the
//! grant snapshot's live and stale records.

use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use crate::admission_tests::{LIMIT, hosts, scope};
use crate::journal::{GuardName, Phase};
use crate::scope::Timed;
use crate::site::{Gate, Layout};
use crate::testutil::{Scratch, end_unfenced, eventually, lock_soon, tree};
use crate::{AdmissionError, BeginParams, EpochError, GuardReport, Inspect, Status};

/// A layout's epoch, private and admission dirs, made.
fn made(state: &Path) -> Layout {
    let layout = Layout::new(state);
    for d in [
        layout.journal_dir(),
        layout.private_dir(),
        layout.admission_dir(),
    ] {
        fs::create_dir_all(d).unwrap();
    }
    layout
}

/// Begins a managed epoch over the layout's one-host (local) admission.
fn begin(layout: &Layout) -> crate::Admission {
    let adm = layout.admission(1, 0).unwrap();
    let topology = adm.roots().topology(vec![]).unwrap();
    lock_soon(adm.epoch())
        .begin_managed(
            BeginParams {
                id: format!("{:032x}", 7),
                since: "2026-12-14T00:00:00Z".into(),
            },
            &topology,
        )
        .unwrap();
    adm
}

/// `layout.status()`, checking that it changed nothing under `root`.
fn status_unchanged(root: &Path, layout: &Layout) -> crate::EpochView {
    let before = tree(root);
    let v = layout.status();
    assert_eq!(tree(root), before, "status changed the tree");
    v
}

#[test]
fn the_paths_make_epoch_and_admission_roots() {
    let s = Scratch::new();
    let state = s.path().join("state");
    let layout = made(&state);
    assert_eq!(layout.lock(), state.join("lock"));
    assert_eq!(layout.dfly2_lock(), state.join("dfly2-lock"));
    assert_eq!(layout.timed_lock(), state.join("timed.lock"));
    assert_eq!(layout.gpu_lock(), state.join("gpu.lock"));
    assert_eq!(layout.lease_dir(), state.join("lease"));
    assert_eq!(layout.leases_dir(), state.join("leases"));
    layout.roots().unwrap();
    for (n, lock_host) in [(1, 0), (2, 1), (2, 0), (3, 2)] {
        let adm = layout.admission(n, lock_host).unwrap();
        let roots = adm.roots();
        assert_eq!(roots.host_count(), n);
        assert_eq!(roots.lock_host(), lock_host);
        assert_eq!(roots.gpu_lock(lock_host), Some(layout.gpu_lock().as_path()));
        assert_eq!(
            roots.remote_hosts(),
            ((1u32 << n) - 1) & !(1 << lock_host),
            "every other host is remote"
        );
    }
    assert!(layout.admission(2, 2).is_err());
    // the lease directory must exist for an anchor; a short state dir fits its sockets
    let short = Scratch::short();
    let remote = Layout::new(short.path());
    assert!(remote.anchor_roots(0).is_err());
    fs::create_dir(remote.lease_dir()).unwrap();
    let a = remote.anchor_roots(0).unwrap();
    assert_eq!(a.lease_dir(), remote.lease_dir());
    assert_eq!(a.gpu_lock(), remote.gpu_lock());
}

#[test]
fn no_epoch_and_partial_states_create_nothing() {
    let s = Scratch::new();
    // no state dir at all
    let missing = Layout::new(s.path().join("absent"));
    assert_eq!(status_unchanged(s.path(), &missing).status, Status::NoEpoch);
    assert!(!s.path().join("absent").exists());
    // an empty state dir, and one with a coarse lock directory (the coarse lock's own)
    let state = s.path().join("state");
    fs::create_dir(&state).unwrap();
    let layout = Layout::new(&state);
    let v = status_unchanged(s.path(), &layout);
    assert_eq!((v.status.clone(), v.id.clone()), (Status::NoEpoch, None));
    assert_eq!((v.state(), v.phase(), v.detail()), ("none", None, None));
    fs::create_dir(layout.lock()).unwrap();
    assert_eq!(status_unchanged(s.path(), &layout).status, Status::NoEpoch);
    fs::remove_dir(layout.lock()).unwrap();
    // one of the two epoch dirs: unreadable, never no epoch
    fs::create_dir(layout.journal_dir()).unwrap();
    let v = status_unchanged(s.path(), &layout);
    assert!(matches!(v.status, Status::Unreadable(_)), "{v:?}");
    assert_eq!(v.state(), "unreadable");
    fs::remove_dir(layout.journal_dir()).unwrap();
    fs::create_dir(layout.private_dir()).unwrap();
    assert!(matches!(
        status_unchanged(s.path(), &layout).status,
        Status::Unreadable(_)
    ));
    fs::remove_dir(layout.private_dir()).unwrap();
    // a link at a public name with no epoch dirs: an orphan guard, whatever it points at
    for (name, public) in [
        (GuardName::Lock, layout.lock()),
        (GuardName::Dfly2Lock, layout.dfly2_lock()),
    ] {
        symlink("/nonexistent", &public).unwrap();
        let v = status_unchanged(s.path(), &layout);
        assert_eq!(v.status, Status::Orphan(name));
        assert_eq!(v.state(), "orphan");
        assert!(matches!(v.gate(), Gate::Refused(_)));
        fs::remove_file(&public).unwrap();
    }
}

#[test]
fn a_corrupt_journal_and_a_committed_epoch_are_read_without_change() {
    let s = Scratch::new();
    let layout = made(&s.path().join("state"));
    // both dirs, no journal: no epoch
    assert_eq!(status_unchanged(s.path(), &layout).status, Status::NoEpoch);
    let adm = begin(&layout);
    let v = status_unchanged(s.path(), &layout);
    assert_eq!(v.status, Status::Committed);
    assert_eq!(v.id.as_deref(), Some(format!("{:032x}", 7).as_str()));
    assert_eq!((v.state(), v.gate()), ("committed", Gate::Scoped));
    end_unfenced(adm.epoch());
    assert_eq!(status_unchanged(s.path(), &layout).status, Status::NoEpoch);
    // a journal that does not parse
    fs::write(layout.journal_dir().join("journal"), "not a journal\n").unwrap();
    let v = status_unchanged(s.path(), &layout);
    assert!(matches!(v.status, Status::Corrupt(_)), "{v:?}");
    assert_eq!(v.state(), "corrupt");
    assert!(matches!(v.gate(), Gate::Refused(_)));
    fs::remove_file(layout.journal_dir().join("journal")).unwrap();
}

#[test]
fn only_no_epoch_is_no_epoch_and_only_committed_is_scoped() {
    let report = GuardReport {
        name: GuardName::Lock,
        inspect: Inspect {
            public: crate::PublicState::Missing,
            private: crate::PrivateState::Missing,
        },
        owner_matches: false,
    };
    assert_eq!(Gate::of(&Status::NoEpoch), Gate::NoEpoch);
    assert_eq!(Gate::of(&Status::Committed), Gate::Scoped);
    for s in [
        Status::Pending(Phase::Intent),
        Status::Pending(Phase::Planned),
        Status::Pending(Phase::Ending),
        Status::Lost(vec![report]),
        Status::Orphan(GuardName::Dfly2Lock),
        Status::Corrupt("x".into()),
        Status::BootChanged {
            recorded: "a".into(),
            current: "b".into(),
        },
        Status::RootsMismatch,
        Status::Unreadable("x".into()),
    ] {
        match Gate::of(&s) {
            Gate::Refused(why) => assert!(!why.is_empty(), "{s:?}"),
            other => panic!("{s:?} gave {other:?}"),
        }
    }
}

#[test]
fn a_transition_holding_the_journal_lock_is_not_admitted() {
    let s = Scratch::new();
    let layout = made(&s.path().join("state"));
    let adm = begin(&layout);
    {
        // begin, end or recover in progress: the snapshot still says committed, admission refuses
        let _held = lock_soon(adm.epoch());
        assert_eq!(layout.status().status, Status::Committed);
        let r = adm.admit(scope(hosts(&[0]), Timed::None), Instant::now(), || false);
        assert!(
            matches!(r, Err(AdmissionError::TransitionInProgress)),
            "{r:?}"
        );
        assert!(matches!(adm.epoch().lock(), Err(EpochError::Busy)));
    }
    end_unfenced(adm.epoch());
}

#[test]
fn the_grant_snapshot_tells_live_from_stale_records() {
    let s = Scratch::new();
    let layout = made(&s.path().join("state"));
    let adm = begin(&layout);
    assert!(adm.grants_snapshot().unwrap().is_empty());
    let grant = adm
        .admit(
            scope(hosts(&[0]), Timed::Shared),
            Instant::now() + LIMIT,
            || false,
        )
        .unwrap();
    let snap = adm.grants_snapshot().unwrap();
    assert_eq!(snap.len(), 1, "{snap:?}");
    assert_eq!(snap[0].id, grant.id());
    let rec = snap[0].record.as_ref().unwrap();
    assert_eq!(rec.epoch, grant.epoch_id());
    assert_eq!((rec.hosts, rec.timed), (hosts(&[0]), Timed::Shared));
    assert!(snap[0].live);
    // probing never downgrades the holder's lock
    assert!(adm.grants_snapshot().unwrap()[0].live);
    // a child keeps the record past the grant; once it is gone the record is left unheld: stale
    let mut child = Command::new("sleep");
    child.arg("60");
    grant.inherit_into(&mut child).unwrap();
    let mut child = child.spawn().unwrap();
    let id = grant.id().to_owned();
    drop(grant);
    assert!(adm.grants_snapshot().unwrap()[0].live);
    child.kill().unwrap();
    child.wait().unwrap();
    eventually(Duration::from_secs(10), || {
        let snap = adm.grants_snapshot().unwrap();
        snap.len() == 1 && snap[0].id == id && !snap[0].live
    });
    // the next admission sweeps it
    drop(
        adm.admit(
            scope(hosts(&[0]), Timed::None),
            Instant::now() + LIMIT,
            || false,
        )
        .unwrap(),
    );
    eventually(Duration::from_secs(10), || {
        adm.grants_snapshot().unwrap().iter().all(|g| g.id != id)
    });
    end_unfenced(adm.epoch());
}

/// A record whose contents do not read whole is listed with its liveness (the lock's) and why its contents are
/// unknown, never left out: a held one is live; an unheld one is stale.
#[test]
fn an_unreadable_grant_record_is_listed_with_its_lock() {
    let s = Scratch::new();
    let layout = made(&s.path().join("state"));
    let adm = begin(&layout);
    let grants = layout.admission_dir().join("grants");
    fs::create_dir(&grants).unwrap();
    let id = format!("{:032x}", 9);
    let path = grants.join(&id);
    fs::write(&path, "not a record").unwrap();
    let held = crate::lease_fd::LeaseFd::try_lock(&path, crate::lease_fd::Mode::Exclusive)
        .unwrap()
        .unwrap();
    let snap = adm.grants_snapshot().unwrap();
    assert_eq!(snap.len(), 1, "{snap:?}");
    assert_eq!(snap[0].id, id);
    assert!(snap[0].live);
    assert!(snap[0].record.is_err(), "{snap:?}");
    drop(held);
    eventually(Duration::from_secs(10), || {
        !adm.grants_snapshot().unwrap()[0].live
    });
    end_unfenced(adm.epoch());
}

/// A remote host's witness of an epoch is its lease directory: anything at that name, or a name that cannot be looked
/// at, refuses; only its proven absence permits the no-epoch gate. Looking creates nothing.
#[test]
fn the_lease_directory_witnesses_an_epoch_on_a_host_without_a_journal() {
    use std::os::unix::fs::PermissionsExt;
    let s = Scratch::new();
    let state = s.path().join("state");
    fs::create_dir(&state).unwrap();
    let layout = Layout::new(&state);
    let gate = |root: &Path| {
        let before = tree(root);
        let g = layout.gate();
        assert_eq!(tree(root), before, "the gate changed the tree");
        g
    };
    assert_eq!(gate(s.path()), Gate::NoEpoch);
    assert_eq!(layout.witness(), Ok(None));
    fs::create_dir(layout.lease_dir()).unwrap();
    assert_eq!(layout.status().status, Status::NoEpoch);
    assert!(matches!(gate(s.path()), Gate::Refused(_)));
    assert!(matches!(layout.witness(), Ok(Some(_))));
    fs::remove_dir(layout.lease_dir()).unwrap();
    fs::write(layout.lease_dir(), "").unwrap();
    assert!(matches!(gate(s.path()), Gate::Refused(_)));
    fs::remove_file(layout.lease_dir()).unwrap();
    symlink("/nonexistent", layout.lease_dir()).unwrap();
    assert!(matches!(gate(s.path()), Gate::Refused(_)));
    fs::remove_file(layout.lease_dir()).unwrap();
    assert_eq!(gate(s.path()), Gate::NoEpoch);
    // a state dir that cannot be looked at: refused, not no-epoch
    fs::set_permissions(&state, fs::Permissions::from_mode(0o000)).unwrap();
    let (w, g) = (layout.witness(), layout.gate());
    fs::set_permissions(&state, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(w.is_err(), "{w:?}");
    assert!(matches!(g, Gate::Refused(_)), "{g:?}");
}

/// The nested GPU marker without a lease is never trusted, in any epoch state.
#[test]
fn the_nested_gpu_marker_needs_a_lease() {
    let s = Scratch::new();
    let state = s.path().join("state");
    fs::create_dir(&state).unwrap();
    let gpu = state.join("gpu.lock");
    assert!(
        crate::test_gpu::unleased_path(&gpu, true)
            .unwrap_err()
            .contains("is not trusted")
    );
    assert_eq!(crate::test_gpu::unleased_path(&gpu, false).unwrap(), gpu);
    // a witness, then a committed epoch: refused, whatever holds the lock
    let layout = Layout::new(&state);
    fs::create_dir(layout.lease_dir()).unwrap();
    let e = crate::test_gpu::unleased_path(&gpu, true).unwrap_err();
    assert!(e.to_string().contains("is not trusted"), "{e}");
    assert_eq!(crate::test_gpu::unleased_path(&gpu, false).unwrap(), gpu);
    fs::remove_dir(layout.lease_dir()).unwrap();
    let layout = made(&state);
    let adm = begin(&layout);
    assert!(crate::test_gpu::unleased_path(&gpu, true).is_err());
    end_unfenced(adm.epoch());
    assert!(crate::test_gpu::unleased_path(&gpu, true).is_err());
}
