//! Authority: the flock behaviour the ownership check relies on, the record format, and the decisions for nested
//! work, with descriptors made in this process.

use std::fs;
use std::os::fd::{AsRawFd, RawFd};
use std::path::Path;

use crate::admission_tests::{Fixture, LIMIT, hosts, scope, take};
use crate::authority::{
    GrantRecord, LockMode, LockRec, LockRole, Slot, holds_exclusive, nested_from, verify_from,
};
use crate::identity::Identity;
use crate::lease_fd::{LeaseFd, Mode};
use crate::scope::{Scope, Shm, Timed};
use crate::testutil::{Scratch, eventually};
use crate::{AuthorityError, Nested, NestedDecision};

fn flock_nb(fd: RawFd, op: libc::c_int) -> bool {
    // SAFETY: flock on a descriptor of a file this test holds open.
    unsafe { libc::flock(fd, op | libc::LOCK_NB) == 0 }
}

fn is_free(path: &Path) -> bool {
    LeaseFd::try_lock(path, Mode::Exclusive).unwrap().is_some()
}

/// The assumption `holds_exclusive` rests on: locking again in the held mode succeeds and changes nothing.
#[test]
fn probe_relocking_in_the_held_mode_keeps_the_lock() {
    let s = Scratch::new();
    let p = s.path().join("lock");
    let held = take(&p, Mode::Exclusive);
    assert!(flock_nb(held.as_raw_fd(), libc::LOCK_EX), "re-lock refused");
    // still held: a fresh description cannot take it
    assert!(!is_free(&p), "the re-lock released the lock");
    assert!(flock_nb(held.as_raw_fd(), libc::LOCK_EX));
    drop(held);
    eventually(LIMIT, || is_free(&p));
}

/// The same call on a fresh description fails while another description holds the lock.
#[test]
fn probe_a_fresh_description_cannot_relock_what_another_holds() {
    let s = Scratch::new();
    let p = s.path().join("lock");
    let held = take(&p, Mode::Exclusive);
    let fresh = crate::lease_fd::open_lock_file(&p, false).unwrap();
    assert!(!flock_nb(fresh.as_raw_fd(), libc::LOCK_EX));
    drop(held);
    eventually(LIMIT, || flock_nb(fresh.as_raw_fd(), libc::LOCK_EX));
}

/// `holds_exclusive` tells the holder from other descriptors.
#[test]
fn holds_exclusive_tells_the_holder_from_others() {
    let s = Scratch::new();
    let p = s.path().join("lock");
    let held = take(&p, Mode::Exclusive);
    assert!(holds_exclusive(held.as_raw_fd(), &p).unwrap());
    assert!(!is_free(&p), "still held after the check");
    // a fresh descriptor while another holds the lock
    let fresh = crate::lease_fd::open_lock_file(&p, false).unwrap();
    assert!(!holds_exclusive(fresh.as_raw_fd(), &p).unwrap());
    assert!(!is_free(&p));
    drop(held);
    eventually(LIMIT, || is_free(&p));
    // a fresh descriptor on a free lock: not holding, and the lock is free afterwards
    assert!(!holds_exclusive(fresh.as_raw_fd(), &p).unwrap());
    assert!(flock_nb(fresh.as_raw_fd(), libc::LOCK_EX));
    drop(fresh);
    eventually(LIMIT, || is_free(&p));
    let again = crate::lease_fd::open_lock_file(&p, false).unwrap();
    assert!(!holds_exclusive(again.as_raw_fd(), &p).unwrap());
    drop(again);
    eventually(LIMIT, || is_free(&p));
}

fn sample() -> GrantRecord {
    GrantRecord {
        version: 1,
        grant_id: format!("{:032x}", 7),
        epoch_id: format!("{:032x}", 1),
        boot: "b".into(),
        hosts: 0b10,
        remote_hosts: 0,
        timed: "shared".into(),
        shm: Shm::None,
        generation: None,
        lock_host: 1,
        record_dev: 3,
        record_ino: 4,
        locks: vec![
            LockRec {
                role: LockRole::Epoch,
                host: None,
                path: "/a".into(),
                dev: 1,
                ino: 2,
                mode: LockMode::Shared,
            },
            LockRec {
                role: LockRole::Timed,
                host: None,
                path: "/b".into(),
                dev: 1,
                ino: 3,
                mode: LockMode::Shared,
            },
            LockRec {
                role: LockRole::Gpu,
                host: Some(1),
                path: "/c".into(),
                dev: 1,
                ino: 4,
                mode: LockMode::Exclusive,
            },
        ],
    }
}

/// The format.
#[test]
fn records_round_trip_and_refuse_damage() {
    let rec = sample();
    assert_eq!(GrantRecord::decode(&rec.encode()).unwrap(), rec);
    // oversize
    let mut big = rec.encode();
    big.extend(std::iter::repeat_n(b' ', 5000));
    assert!(GrantRecord::decode(&big).is_err());
    // unknown field
    let text = String::from_utf8(rec.encode()).unwrap();
    let extra = text.replacen('{', "{\"extra\":1,", 1);
    assert!(GrantRecord::decode(extra.as_bytes()).is_err());
    // corrupt
    assert!(GrantRecord::decode(b"{").is_err());
    assert!(GrantRecord::decode(&rec.encode()[..20]).is_err());
    // the locks must match the scope
    let mut bad = rec.clone();
    bad.locks.pop();
    assert!(GrantRecord::decode(&bad.encode()).is_err());
    let mut bad = rec.clone();
    bad.timed = "exclusive".into();
    assert!(GrantRecord::decode(&bad.encode()).is_err());
    let mut bad = rec.clone();
    bad.grant_id = "../x".into();
    assert!(GrantRecord::decode(&bad.encode()).is_err());
    let mut bad = rec;
    bad.hosts = 0;
    assert!(GrantRecord::decode(&bad.encode()).is_err());
}

/// A record with remote hosts lists no GPU lock for them; one without (every older record) has no such field.
#[test]
fn records_with_remote_hosts() {
    let rec = sample();
    let text = String::from_utf8(rec.encode()).unwrap();
    assert!(!text.contains("remote_hosts"), "{text}");
    // host 0 remote: no GPU lock recorded for it
    let mut both = rec.clone();
    both.hosts = 0b11;
    both.remote_hosts = 0b01;
    assert_eq!(GrantRecord::decode(&both.encode()).unwrap(), both);
    assert!(
        String::from_utf8(both.encode())
            .unwrap()
            .contains("\"remote_hosts\":1")
    );
    // a GPU lock recorded for a remote host, or a remote host outside the hosts, is refused
    let mut bad = both.clone();
    bad.locks.push(LockRec {
        role: LockRole::Gpu,
        host: Some(0),
        path: "/d".into(),
        dev: 1,
        ino: 5,
        mode: LockMode::Exclusive,
    });
    bad.locks
        .sort_by_key(|l| (l.role != LockRole::Epoch, l.role != LockRole::Timed, l.host));
    assert!(GrantRecord::decode(&bad.encode()).is_err());
    let mut bad = rec;
    bad.remote_hosts = 0b100;
    assert!(GrantRecord::decode(&bad.encode()).is_err());
}

/// A grant's own descriptors, as the slots `verify_from` reads.
fn fds(g: &crate::Grant) -> impl Fn(Slot) -> Option<RawFd> + '_ {
    move |slot| g.fd_for(slot)
}

fn grant(fx: &Fixture, sc: Scope) -> crate::Grant {
    fx.admit(sc)
}

/// Nested decisions follow the grant.
#[test]
fn nested_checks_and_gpu_tests_follow_the_grant() {
    let fx = Fixture::new();
    let id = |g: &crate::Grant| Some(g.id().to_owned());
    // timed none: a check is refused, a test on the grant's host is nested, a foreign host's is refused
    let g = grant(&fx, scope(hosts(&[1]), Timed::None));
    let env = id(&g);
    let d = nested_from(&fx.adm, Nested::Check, env.as_deref(), &fds(&g));
    assert!(matches!(d, NestedDecision::Refused(_)), "{d:?}");
    let d = nested_from(&fx.adm, Nested::GpuTest(1), env.as_deref(), &fds(&g));
    assert_eq!(d, NestedDecision::Nested);
    let d = nested_from(&fx.adm, Nested::GpuTest(0), env.as_deref(), &fds(&g));
    assert!(matches!(d, NestedDecision::Refused(_)), "{d:?}");
    drop(g);
    // timed shared: a check is nested
    let g = grant(&fx, scope(hosts(&[1]), Timed::Shared));
    let env = id(&g);
    let d = nested_from(&fx.adm, Nested::Check, env.as_deref(), &fds(&g));
    assert_eq!(d, NestedDecision::Nested);
    // not under a lease
    let d = nested_from(&fx.adm, Nested::Check, None, &|_| None);
    assert_eq!(d, NestedDecision::NotUnderLease);
    // a missing descriptor
    let d = nested_from(&fx.adm, Nested::Check, env.as_deref(), &|_| None);
    assert!(matches!(d, NestedDecision::Refused(_)), "{d:?}");
    drop(g);
}

#[test]
fn verify_accepts_a_live_grant_and_refuses_forged_or_stale_ones() {
    let fx = Fixture::new();
    let g = grant(&fx, scope(hosts(&[0, 1]), Timed::Exclusive));
    let env = g.id().to_owned();
    let a = verify_from(&fx.adm, Some(&env), &fds(&g)).unwrap();
    assert_eq!(a.grant_id, env);
    assert_eq!(a.hosts, hosts(&[0, 1]));
    assert_eq!(a.timed, Timed::Exclusive);
    // not under a lease, and a bad id
    assert_eq!(
        verify_from(&fx.adm, None, &fds(&g)),
        Err(AuthorityError::NotUnderLease)
    );
    assert_eq!(
        verify_from(&fx.adm, Some("../x"), &fds(&g)),
        Err(AuthorityError::BadId)
    );
    // no descriptors
    assert!(matches!(
        verify_from(&fx.adm, Some(&env), &|_| None),
        Err(AuthorityError::Missing(_))
    ));
    // fresh descriptors of the same files while the grant lives: inode matches, the lock is not theirs
    let record = fx.adm.roots().grant_path(&env);
    let fresh_record = crate::lease_fd::open_existing(&record).unwrap();
    let gpu1 = crate::lease_fd::open_lock_file(fx.adm.roots().gpu_lock(1).unwrap(), false).unwrap();
    let forged = |slot: Slot| match slot {
        Slot::Record => Some(fresh_record.as_raw_fd()),
        Slot::Gpu(1) => Some(gpu1.as_raw_fd()),
        other => g.fd_for(other),
    };
    assert!(matches!(
        verify_from(&fx.adm, Some(&env), &forged),
        Err(AuthorityError::NotOwned(_))
    ));
    let only_gpu = |slot: Slot| match slot {
        Slot::Gpu(1) => Some(gpu1.as_raw_fd()),
        other => g.fd_for(other),
    };
    assert_eq!(
        verify_from(&fx.adm, Some(&env), &only_gpu),
        Err(AuthorityError::NotOwned("gpu 1".into()))
    );
    drop(g);
    // after the grant ended (a concurrent fork's copy may keep the record a moment) the next admission sweeps its
    // record: a fresh open of the old name fails
    eventually(LIMIT, || is_free(&record));
    drop(grant(&fx, scope(hosts(&[1]), Timed::None)));
    assert!(!record.exists());
}

#[test]
fn a_record_of_another_epoch_is_stale() {
    let fx = Fixture::new();
    let g = grant(&fx, scope(hosts(&[1]), Timed::None));
    // a forger: its own record naming another epoch, locked by it, with the real GPU descriptor
    let forged_id = format!("{:032x}", 99);
    let path = fx.adm.roots().grant_path(&forged_id);
    let mut rec: GrantRecord = {
        let real = fs::read(fx.adm.roots().grant_path(g.id())).unwrap();
        GrantRecord::decode(&real).unwrap()
    };
    rec.grant_id = forged_id.clone();
    rec.epoch_id = format!("{:032x}", 2);
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    let lease = LeaseFd::try_lock_file(file, &path, Mode::Exclusive)
        .unwrap()
        .unwrap();
    let me = lease.identity().unwrap();
    rec.record_dev = me.dev;
    rec.record_ino = me.ino;
    std::io::Write::write_all(&mut lease.file(), &rec.encode()).unwrap();
    let forged = |slot: Slot| match slot {
        Slot::Record => Some(lease.as_raw_fd()),
        other => g.fd_for(other),
    };
    match verify_from(&fx.adm, Some(&forged_id), &forged) {
        Err(AuthorityError::StaleEpoch(_)) => {}
        other => panic!("{other:?}"),
    }
    // identities of other roots are refused by the identity check too
    let real = Identity::at(&path).unwrap();
    assert_eq!(real, lease.identity().unwrap());
    drop(lease);
    fs::remove_file(path).unwrap();
}

/// `holds_shared`: the holder passes, a fresh descriptor under an exclusive holder is refused, nothing is
/// unlocked, and a free lock is not proven by a fresh descriptor.
#[test]
fn holds_shared_tells_shared_holders_from_exclusive_ones() {
    let s = Scratch::new();
    let p = s.path().join("lock");
    let shared = take(&p, Mode::Shared);
    assert!(crate::authority::holds_shared(shared.as_raw_fd(), &p).unwrap());
    assert!(!is_free(&p), "the check released the lock");
    drop(shared);
    eventually(LIMIT, || is_free(&p));
    // free: a fresh descriptor does not pass (and takes nothing)
    let fresh = crate::lease_fd::open_lock_file(&p, false).unwrap();
    assert!(!crate::authority::holds_shared(fresh.as_raw_fd(), &p).unwrap());
    assert!(is_free(&p));
    // exclusive holder: neither a fresh descriptor nor anything else passes
    let held = take(&p, Mode::Exclusive);
    assert!(!crate::authority::holds_shared(fresh.as_raw_fd(), &p).unwrap());
    drop(held);
    eventually(LIMIT, || is_free(&p));
}

/// A fresh descriptor numbered as the epoch lock passes while the grant lives (the shared probe cannot tell it from
/// the inherited one), and then genuinely holds the lock: the epoch stays busy until it closes.
#[test]
fn a_fresh_epoch_descriptor_passes_and_then_holds_the_lock() {
    let fx = Fixture::new();
    let g = grant(&fx, scope(hosts(&[1]), Timed::Shared));
    let env = g.id().to_owned();
    let lock = fx.adm.epoch().roots().journal_dir().join("journal.lock");
    let fresh = crate::lease_fd::open_lock_file(&lock, false).unwrap();
    let swapped = |slot: Slot| match slot {
        Slot::Epoch => Some(fresh.as_raw_fd()),
        other => g.fd_for(other),
    };
    verify_from(&fx.adm, Some(&env), &swapped).unwrap();
    drop(g);
    assert!(matches!(
        fx.adm.epoch().lock(),
        Err(crate::EpochError::Busy)
    ));
    drop(fresh);
    eventually(LIMIT, || fx.adm.epoch().lock().is_ok());
}

fn lock_rec(role: LockRole, host: u32, mode: LockMode) -> LockRec {
    LockRec {
        role,
        host: Some(host),
        path: "/s".into(),
        dev: 1,
        ino: 10 + host as u64,
        mode,
    }
}

/// `sample()` (host 1 only, timed shared) as a segment record.
fn segment_sample(shm: Shm) -> GrantRecord {
    let mut rec = sample();
    rec.shm = shm;
    rec.generation = Some(format!("{:032x}", 9));
    match shm {
        Shm::Attach => rec
            .locks
            .push(lock_rec(LockRole::ShmUsers, 1, LockMode::Shared)),
        Shm::Fill => {
            rec.timed = "exclusive".into();
            rec.locks[1].mode = LockMode::Exclusive;
            rec.locks
                .push(lock_rec(LockRole::ShmState, 1, LockMode::Exclusive));
        }
        Shm::None => unreachable!(),
    }
    rec
}

/// A record without a segment is byte for byte what it was before segments existed; attach and fill records round
/// trip; the lock list and the generation must match the mode.
#[test]
fn segment_records_are_checked_and_leave_plain_records_unchanged() {
    let plain = String::from_utf8(sample().encode()).unwrap();
    assert!(
        !plain.contains("shm") && !plain.contains("generation"),
        "{plain}"
    );
    // a record written before the field existed decodes as shm none
    assert_eq!(
        GrantRecord::decode(plain.as_bytes()).unwrap().shm,
        Shm::None
    );
    assert_eq!(
        plain,
        concat!(
            r#"{"version":1,"grant_id":"00000000000000000000000000000007","#,
            r#""epoch_id":"00000000000000000000000000000001","boot":"b","hosts":2,"timed":"shared","#,
            r#""lock_host":1,"record_dev":3,"record_ino":4,"locks":["#,
            r#"{"role":"epoch","path":"/a","dev":1,"ino":2,"mode":"shared"},"#,
            r#"{"role":"timed","path":"/b","dev":1,"ino":3,"mode":"shared"},"#,
            r#"{"role":"gpu","host":1,"path":"/c","dev":1,"ino":4,"mode":"exclusive"}]}"#
        )
    );
    for shm in [Shm::Attach, Shm::Fill] {
        let rec = segment_sample(shm);
        let text = String::from_utf8(rec.encode()).unwrap();
        assert!(text.contains(&format!("\"shm\":\"{}\"", crate::queue::shm_name(shm))));
        assert_eq!(GrantRecord::decode(text.as_bytes()).unwrap(), rec);
        // the locks must match
        let mut bad = rec.clone();
        bad.locks.pop();
        assert!(GrantRecord::decode(&bad.encode()).is_err(), "{shm:?}");
        let mut bad = rec.clone();
        bad.locks.last_mut().unwrap().mode = if shm == Shm::Attach {
            LockMode::Exclusive
        } else {
            LockMode::Shared
        };
        assert!(GrantRecord::decode(&bad.encode()).is_err(), "{shm:?}");
        let mut bad = rec.clone();
        bad.locks.last_mut().unwrap().role = if shm == Shm::Attach {
            LockRole::ShmState
        } else {
            LockRole::ShmUsers
        };
        assert!(GrantRecord::decode(&bad.encode()).is_err(), "{shm:?}");
        let mut bad = rec.clone();
        bad.locks.last_mut().unwrap().host = Some(0);
        assert!(GrantRecord::decode(&bad.encode()).is_err(), "{shm:?}");
        // a segment without a generation, or with a malformed one
        let mut bad = rec.clone();
        bad.generation = None;
        assert!(GrantRecord::decode(&bad.encode()).is_err(), "{shm:?}");
        let mut bad = rec.clone();
        bad.generation = Some("../x".into());
        assert!(GrantRecord::decode(&bad.encode()).is_err(), "{shm:?}");
        // a segment mode that is not a known one
        let junk = text.replacen(crate::queue::shm_name(shm), "both", 1);
        assert!(GrantRecord::decode(junk.as_bytes()).is_err());
    }
    // a generation without a segment, and segment locks without a mode
    let mut bad = sample();
    bad.generation = Some(format!("{:032x}", 9));
    assert!(GrantRecord::decode(&bad.encode()).is_err());
    let mut bad = sample();
    bad.locks
        .push(lock_rec(LockRole::ShmUsers, 1, LockMode::Shared));
    assert!(GrantRecord::decode(&bad.encode()).is_err());
    // a fill holds the timed lock exclusively
    let mut bad = segment_sample(Shm::Fill);
    bad.timed = "shared".into();
    bad.locks[1].mode = LockMode::Shared;
    assert!(GrantRecord::decode(&bad.encode()).is_err());
    // a remote host records no segment lock
    let mut both = segment_sample(Shm::Attach);
    both.hosts = 0b11;
    both.remote_hosts = 0b01;
    assert_eq!(GrantRecord::decode(&both.encode()).unwrap(), both);
    both.locks
        .push(lock_rec(LockRole::ShmUsers, 0, LockMode::Shared));
    both.locks
        .sort_by_key(|l| (l.role == LockRole::ShmUsers, l.host));
    assert!(GrantRecord::decode(&both.encode()).is_err());
}

#[test]
fn segment_slots_have_their_own_descriptor_numbers() {
    use crate::authority::{FD_GPU, FD_SHM};
    assert_eq!(Slot::Shm(0).fd(), 142);
    assert_eq!(Slot::Shm(31).fd(), 173);
    const { assert!(FD_GPU + 31 < FD_SHM) };
    assert_eq!(Slot::Shm(3).name(), "shm 3");
}

/// A grant of host 1 whose record is rewritten as a segment record over `fx`'s real segment lock files, which the
/// caller holds as `seg` (users shared or state exclusive); the forged record is locked by `lease`.
struct Forged {
    id: String,
    lease: LeaseFd,
}

fn segment_files(fx: &Fixture, host: u32) -> (std::path::PathBuf, std::path::PathBuf) {
    fs::create_dir_all(fx.adm.roots().segment_dir(host)).unwrap();
    (
        fx.adm.roots().segment_users_lock(host),
        fx.adm.roots().segment_state_lock(host),
    )
}

fn forge(fx: &Fixture, g: &crate::Grant, shm: Shm, lock: &LeaseFd, path: &Path) -> Forged {
    let id = format!("{:032x}", if shm == Shm::Attach { 98 } else { 97 });
    let record_path = fx.adm.roots().grant_path(&id);
    let mut rec =
        GrantRecord::decode(&fs::read(fx.adm.roots().grant_path(g.id())).unwrap()).unwrap();
    rec.grant_id = id.clone();
    rec.shm = shm;
    rec.generation = Some(format!("{:032x}", 9));
    let role = if shm == Shm::Attach {
        LockRole::ShmUsers
    } else {
        LockRole::ShmState
    };
    let mode = if shm == Shm::Attach {
        Mode::Shared
    } else {
        Mode::Exclusive
    };
    rec.locks.push(LockRec::new(
        role,
        Some(1),
        path,
        lock.identity().unwrap(),
        mode,
    ));
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&record_path)
        .unwrap();
    let lease = LeaseFd::try_lock_file(file, &record_path, Mode::Exclusive)
        .unwrap()
        .unwrap();
    let me = lease.identity().unwrap();
    rec.record_dev = me.dev;
    rec.record_ino = me.ino;
    std::io::Write::write_all(&mut lease.file(), &rec.encode()).unwrap();
    Forged { id, lease }
}

/// `verify_from` on a segment record: the owner of the lock passes the ownership checks (an attach then also needs a
/// live generation, which these hand-made records have not: `SegmentGone`; the live case is in the admission tests) and
/// the authority names the segment, its generation and the hosts proved; anything else is refused.
#[test]
fn verify_proves_the_segment_lock_per_host() {
    let fx = Fixture::new();
    let (users, state) = segment_files(&fx, 1);
    // a grant of host 1 only (host 0 is local too, but not covered)
    let g = grant(&fx, scope(hosts(&[1]), Timed::Exclusive));
    // attach: users shared
    let held = take(&users, Mode::Shared);
    let other_reader = take(&users, Mode::Shared);
    let f = forge(&fx, &g, Shm::Attach, &held, &users);
    let fds = |slot: Slot| match slot {
        Slot::Record => Some(f.lease.as_raw_fd()),
        Slot::Shm(1) => Some(held.as_raw_fd()),
        other => g.fd_for(other),
    };
    let e = verify_from(&fx.adm, Some(&f.id), &fds).unwrap_err();
    assert!(matches!(e, AuthorityError::SegmentGone(_)), "{e}");
    // no segment descriptor
    let none = |slot: Slot| match slot {
        Slot::Shm(_) => None,
        other => fds(other),
    };
    assert_eq!(
        verify_from(&fx.adm, Some(&f.id), &none),
        Err(AuthorityError::Missing("shm 1".into()))
    );
    // the state lock's descriptor is not the users lock
    let state_held = take(&state, Mode::Exclusive);
    let wrong = |slot: Slot| match slot {
        Slot::Shm(1) => Some(state_held.as_raw_fd()),
        other => fds(other),
    };
    assert_eq!(
        verify_from(&fx.adm, Some(&f.id), &wrong),
        Err(AuthorityError::NotOwned("shm 1".into()))
    );
    drop(state_held);
    // a descriptor of the right file that holds nothing, with no one holding the lock: refused, takes nothing
    drop(held);
    drop(other_reader);
    let fresh = crate::lease_fd::open_lock_file(&users, false).unwrap();
    eventually(LIMIT, || is_free(&users));
    let free = |slot: Slot| match slot {
        Slot::Shm(1) => Some(fresh.as_raw_fd()),
        Slot::Record => Some(f.lease.as_raw_fd()),
        other => g.fd_for(other),
    };
    assert_eq!(
        verify_from(&fx.adm, Some(&f.id), &free),
        Err(AuthorityError::NotOwned("shm 1".into()))
    );
    assert!(is_free(&users));
    // the lock is exclusive, as a draining holder's wait or a fill's proof holds it: nothing passes
    let draining = take(&users, Mode::Exclusive);
    assert_eq!(
        verify_from(&fx.adm, Some(&f.id), &free),
        Err(AuthorityError::NotOwned("shm 1".into()))
    );
    drop(draining);
    drop(f);
    drop(fresh);

    // fill: state exclusive, held by the very description
    let held = take(&state, Mode::Exclusive);
    let f = forge(&fx, &g, Shm::Fill, &held, &state);
    let fds = |slot: Slot| match slot {
        Slot::Record => Some(f.lease.as_raw_fd()),
        Slot::Shm(1) => Some(held.as_raw_fd()),
        other => g.fd_for(other),
    };
    // the forged record's timed lock is exclusive in the grant too
    let a = verify_from(&fx.adm, Some(&f.id), &fds).unwrap();
    assert_eq!((a.shm, a.shm_held), (Shm::Fill, vec![1]));
    // a fresh description does not hold the state lock
    let fresh = crate::lease_fd::open_lock_file(&state, false).unwrap();
    let swapped = |slot: Slot| match slot {
        Slot::Shm(1) => Some(fresh.as_raw_fd()),
        other => fds(other),
    };
    assert_eq!(
        verify_from(&fx.adm, Some(&f.id), &swapped),
        Err(AuthorityError::NotOwned("shm 1".into()))
    );
    // a plain grant has no segment
    let a = verify_from(&fx.adm, Some(g.id()), &|slot| g.fd_for(slot)).unwrap();
    assert_eq!((a.shm, a.generation, a.shm_held), (Shm::None, None, vec![]));
}

/// Owning the users lock is not attachment: after a draining holder reclaimed and closed, a fresh description
/// numbered as the segment slot gets a shared lock once anyone holds one, and passes every ownership check, but the
/// record does not verify: its generation is not live.
#[test]
fn a_users_lock_taken_after_the_holder_drained_is_not_attachment() {
    let fx = Fixture::new();
    let (users, _) = segment_files(&fx, 1);
    let g = grant(&fx, scope(hosts(&[1]), Timed::Exclusive));
    let attached = take(&users, Mode::Shared);
    let f = forge(&fx, &g, Shm::Attach, &attached, &users);
    // the holder's drain waits for users exclusive: a fresh description under it is refused (no shared lock)
    let fresh = crate::lease_fd::open_lock_file(&users, false).unwrap();
    let with = |fd: RawFd| {
        let g = &g;
        let f = &f;
        move |slot: Slot| match slot {
            Slot::Record => Some(f.lease.as_raw_fd()),
            Slot::Shm(1) => Some(fd),
            other => g.fd_for(other),
        }
    };
    let e = verify_from(&fx.adm, Some(&f.id), &with(fresh.as_raw_fd())).unwrap_err();
    assert!(matches!(e, AuthorityError::SegmentGone(_)), "{e}");
    // the attached user is gone and the holder drains: its exclusive lock keeps every fresh description out
    drop(attached);
    drop(fresh);
    eventually(LIMIT, || is_free(&users));
    let holder = take(&users, Mode::Exclusive);
    let fresh = crate::lease_fd::open_lock_file(&users, false).unwrap();
    assert_eq!(
        verify_from(&fx.adm, Some(&f.id), &with(fresh.as_raw_fd())),
        Err(AuthorityError::NotOwned("shm 1".into()))
    );
    // the holder reclaims and closes; the lock is free, and a fresh description does not pass on a free lock
    drop(holder);
    eventually(LIMIT, || is_free(&users));
    assert_eq!(
        verify_from(&fx.adm, Some(&f.id), &with(fresh.as_raw_fd())),
        Err(AuthorityError::NotOwned("shm 1".into()))
    );
    // a process that takes a shared lock on it first (a new user of the next generation) lets the fresh description
    // take one too: ownership passes, and the missing live generation refuses it
    let newcomer = take(&users, Mode::Shared);
    let e = verify_from(&fx.adm, Some(&f.id), &with(fresh.as_raw_fd())).unwrap_err();
    assert!(matches!(e, AuthorityError::SegmentGone(_)), "{e}");
    drop(newcomer);
}

/// A GPU test under a lease nests only on descriptors that hold its GPU lock: the grant's own; not a record copied to
/// another file, a fresh open of the record or of the GPU lock, or a GPU lock the lease does not hold.
#[test]
fn a_gpu_test_nests_only_on_the_leases_own_gpu_descriptor() {
    use crate::authority::lease_gpu_from;
    let fx = Fixture::new();
    let g = grant(&fx, scope(hosts(&[1]), Timed::None));
    let gpu1 = fx.gpu(1);
    lease_gpu_from(&gpu1, &fds(&g)).unwrap();
    // another host's GPU lock: the lease holds none there
    let e = lease_gpu_from(&fx.gpu(0), &fds(&g)).unwrap_err();
    assert!(e.contains("holds no GPU lock"), "{e}");
    // a fresh open of the GPU lock at its slot
    let fresh_gpu = crate::lease_fd::open_lock_file(&gpu1, false).unwrap();
    let e = lease_gpu_from(&gpu1, &|slot| match slot {
        Slot::Gpu(1) => Some(fresh_gpu.as_raw_fd()),
        other => g.fd_for(other),
    })
    .unwrap_err();
    assert!(e.contains("gpu 1"), "{e}");
    // a fresh open of the record at its slot
    let record = fx.adm.roots().grant_path(g.id());
    let fresh_record = crate::lease_fd::open_existing(&record).unwrap();
    let e = lease_gpu_from(&gpu1, &|slot| match slot {
        Slot::Record => Some(fresh_record.as_raw_fd()),
        other => g.fd_for(other),
    })
    .unwrap_err();
    assert!(e.contains("record"), "{e}");
    // a forged record: the same bytes in another file, which names the original
    let copy = fx.s.path().join("forged");
    fs::copy(&record, &copy).unwrap();
    let forged = crate::lease_fd::open_existing(&copy).unwrap();
    let e = lease_gpu_from(&gpu1, &|slot| match slot {
        Slot::Record => Some(forged.as_raw_fd()),
        other => g.fd_for(other),
    })
    .unwrap_err();
    assert!(e.contains("another file"), "{e}");
    // no descriptors at all
    assert!(lease_gpu_from(&gpu1, &|_| None).is_err());
    drop(g);
}
