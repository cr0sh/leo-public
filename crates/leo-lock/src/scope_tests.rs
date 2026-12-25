use crate::lease_fd::{LeaseFd, Mode};
use crate::scope::*;
use crate::testutil::Scratch;
use std::os::fd::AsRawFd;
use std::path::Path;

/// The kernel lock a [`LockReq`] names, one file each.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LockName {
    /// A host's GPU.
    Gpu(u32),
    /// The timed-run lock.
    Timed,
    /// The users of a host's resident segment.
    ShmUsers(u32),
    /// The holder of a host's resident segment.
    ShmState(u32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LockReq {
    pub name: LockName,
    pub mode: Mode,
}

impl Scope {
    /// The locks that express the scope: an exclusive `Gpu` per host, the timed lock in its mode, a shared
    /// `ShmUsers` per host for [`Shm::Attach`], an exclusive `ShmState` and `ShmUsers` per host for [`Shm::Fill`].
    /// Hosts ascending, then timed, then the segment locks (per host: state before users).
    pub fn lock_set(&self) -> Vec<LockReq> {
        let req = |name, mode| LockReq { name, mode };
        let mut set: Vec<_> = self
            .hosts
            .iter()
            .map(|h| req(LockName::Gpu(h), Mode::Exclusive))
            .collect();
        match self.timed {
            Timed::None => {}
            Timed::Shared => set.push(req(LockName::Timed, Mode::Shared)),
            Timed::Exclusive => set.push(req(LockName::Timed, Mode::Exclusive)),
        }
        match self.shm {
            Shm::None => {}
            Shm::Attach => set.extend(
                self.hosts
                    .iter()
                    .map(|h| req(LockName::ShmUsers(h), Mode::Shared)),
            ),
            Shm::Fill => {
                for h in self.hosts.iter() {
                    set.push(req(LockName::ShmState(h), Mode::Exclusive));
                    set.push(req(LockName::ShmUsers(h), Mode::Exclusive));
                }
            }
        }
        set
    }
}
fn file(root: &Path, name: LockName) -> std::path::PathBuf {
    root.join(match name {
        LockName::Gpu(h) => format!("gpu-{h}"),
        LockName::Timed => "timed".to_string(),
        LockName::ShmUsers(h) => format!("shm-users-{h}"),
        LockName::ShmState(h) => format!("shm-state-{h}"),
    })
}

// Unlock explicitly because a concurrent fork could briefly share the descriptor after it closes here.
struct Locks(Vec<LeaseFd>);

impl Drop for Locks {
    fn drop(&mut self) {
        for fd in &self.0 {
            // SAFETY: this test owns the open file description exclusively except for transient fork copies.
            assert_eq!(
                unsafe { libc::flock(fd.file().as_raw_fd(), libc::LOCK_UN) },
                0
            );
        }
    }
}

/// Takes every lock of `set` with real flocks, all or nothing.
fn take(root: &Path, set: &[LockReq]) -> Option<Locks> {
    let mut held = Locks(Vec::new());
    for req in set {
        held.0
            .push(LeaseFd::try_lock(&file(root, req.name), req.mode).unwrap()?);
    }
    Some(held)
}

fn scopes(hosts: u32) -> Vec<Scope> {
    let mut out = Vec::new();
    for bits in 1..1u32 << hosts {
        for timed in [Timed::None, Timed::Shared, Timed::Exclusive] {
            for shm in [Shm::None, Shm::Attach, Shm::Fill] {
                out.push(Scope {
                    hosts: HostSet::new(bits).unwrap(),
                    timed,
                    shm,
                });
            }
        }
    }
    out
}

/// The kernel's answer for `a` held and `b` asked.
fn kernel(root: &Path, a: &Scope, b: &Scope) -> bool {
    let held = take(root, &a.lock_set()).expect("the last pair released all locks");
    let got = take(root, &b.lock_set()).is_some();
    drop(held);
    got
}

fn oracle(hosts: u32, bits: u32) {
    let scratch = Scratch::new();
    let all = scopes(hosts);
    assert_eq!(all.len(), ((1 << hosts) - 1) * 9);
    // Partition only the held scopes; every requested scope still runs against each one.
    for a in all.iter().skip((bits as usize - 1) * 9).take(9) {
        for b in &all {
            let k = kernel(scratch.path(), a, b);
            assert_eq!(a.compatible(b), k, "{a:?} then {b:?}: kernel says {k}");
            assert_eq!(a.compatible(b), b.compatible(a), "{a:?} {b:?}");
        }
    }
}

macro_rules! oracle_cases {
    ($hosts:literal; $($case:ident = $bits:literal),+ $(,)?) => {
        $(#[test]
        fn $case() {
            oracle($hosts, $bits);
        })+
    };
}

oracle_cases!(2; two_hosts_01 = 1, two_hosts_10 = 2, two_hosts_11 = 3);
oracle_cases!(3;
    three_hosts_001 = 1, three_hosts_010 = 2, three_hosts_011 = 3,
    three_hosts_100 = 4, three_hosts_101 = 5, three_hosts_110 = 6, three_hosts_111 = 7,
);

fn scope(bits: u32, timed: Timed, shm: Shm) -> Scope {
    Scope {
        hosts: HostSet::new(bits).unwrap(),
        timed,
        shm,
    }
}

const NO: Timed = Timed::None;
const SH: Timed = Timed::Shared;
const EX: Timed = Timed::Exclusive;
const OFF: Shm = Shm::None;
const ATT: Shm = Shm::Attach;
const FIL: Shm = Shm::Fill;

#[test]
fn spot_rows() {
    let c = |a: Scope, b: Scope| a.compatible(&b);
    // disjoint hosts run together unless the timed locks forbid it
    assert!(c(scope(1, NO, OFF), scope(2, NO, OFF)));
    assert!(c(scope(1, EX, OFF), scope(2, NO, OFF)));
    assert!(c(scope(1, SH, OFF), scope(2, SH, OFF)));
    assert!(!c(scope(1, EX, OFF), scope(2, SH, OFF)));
    assert!(!c(scope(1, EX, OFF), scope(2, EX, OFF)));
    // overlapping hosts never
    assert!(!c(scope(3, NO, OFF), scope(1, NO, OFF)));
    assert!(!c(scope(3, NO, OFF), scope(2, NO, OFF)));
    assert!(!c(scope(1, NO, ATT), scope(1, NO, ATT)));
    // attaching does not change the answer; its users share
    assert!(c(scope(1, SH, ATT), scope(2, SH, ATT)));
    assert!(!c(scope(1, EX, ATT), scope(2, SH, ATT)));
    // a fill excludes its own hosts' attachers and fills, and nothing on other hosts beyond the timed lock
    assert!(!c(scope(1, EX, FIL), scope(1, SH, ATT)));
    assert!(!c(scope(1, EX, FIL), scope(1, EX, FIL)));
    assert!(c(scope(1, NO, FIL), scope(2, NO, ATT)));
    assert!(c(scope(1, NO, FIL), scope(2, NO, FIL)));
    assert!(!c(scope(1, EX, FIL), scope(2, SH, ATT)));
    assert!(!c(scope(3, EX, FIL), scope(2, NO, OFF)));
}

#[test]
fn lock_sets_and_hosts() {
    let s = scope(0b101, EX, ATT);
    let req = |name, mode| LockReq { name, mode };
    assert_eq!(
        s.lock_set(),
        [
            req(LockName::Gpu(0), Mode::Exclusive),
            req(LockName::Gpu(2), Mode::Exclusive),
            req(LockName::Timed, Mode::Exclusive),
            req(LockName::ShmUsers(0), Mode::Shared),
            req(LockName::ShmUsers(2), Mode::Shared),
        ]
    );
    assert_eq!(
        scope(1, SH, OFF).lock_set(),
        [
            req(LockName::Gpu(0), Mode::Exclusive),
            req(LockName::Timed, Mode::Shared)
        ]
    );
    let f = scope(0b11, EX, FIL);
    assert_eq!(
        f.lock_set(),
        [
            req(LockName::Gpu(0), Mode::Exclusive),
            req(LockName::Gpu(1), Mode::Exclusive),
            req(LockName::Timed, Mode::Exclusive),
            req(LockName::ShmState(0), Mode::Exclusive),
            req(LockName::ShmUsers(0), Mode::Exclusive),
            req(LockName::ShmState(1), Mode::Exclusive),
            req(LockName::ShmUsers(1), Mode::Exclusive),
        ]
    );
    assert_eq!(HostSet::new(0), None);
    assert_eq!(HostSet::single(32), None);
    assert_eq!(HostSet::single(31).unwrap().bits(), 1 << 31);
    assert_eq!(s.hosts.iter().collect::<Vec<_>>(), [0, 2]);
}
