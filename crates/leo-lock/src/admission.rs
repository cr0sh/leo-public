//! Fair admission of runs that need only the hosts' kernel locks (shm none), over explicit roots.
//!
//! A request ([`Scope`]: hosts, timed mode) is admitted ([`Admission::admit`]) when a committed lease epoch stands
//! and, in order of arrival among the requests it conflicts with, its locks (the timed lock, then each host's GPU
//! lock, ascending) can all be taken at once. Requests on disjoint hosts run together. A request that has to wait
//! publishes a ticket ([`crate::queue`]); a request needing both hosts therefore cannot be starved by later
//! single-host requests, and a dead waiter leaves the queue with its process. Nothing is partially granted: a
//! request that times out, is stopped or is refused holds nothing afterwards.
//!
//! The grant ([`Grant`]) holds the epoch's journal lock shared for its whole life (and so do its children, which
//! inherit the descriptor), so an epoch cannot be ended while any grant, queued waiter or copy of the descriptor
//! in flight lives: [`crate::Epoch::lock`] is `Busy`, and [`crate::Epoch::lock_draining`] waits for them while its
//! gate (`journal.gate`) turns new requests away. The decision "the epoch is committed" is taken under that shared
//! lock and kept by the grant, so `end` cannot slip in between the decision and the grant.
//!
//! Remote hosts ([`HostLock::Remote`]): a host whose GPU lock lives on another machine is reached through an anchor
//! there ([`crate::serve`]), one per lease, over a link the caller connects ([`AnchorLink`];
//! [`Admission::admit_remote`]). The request binds each anchor to the lease (`Hello`: lease id, epoch, host, scope)
//! before it enqueues, tries the remote GPU through it at the head, and has it write its record and open its claim
//! socket once granted. The queue stays on the lock host, so fairness and disjointness are the same for remote
//! hosts. The grant then offers its host's part to `lease-exec` processes there ([`Grant::offer`]).
//!
//! Lock order of one request. Every step either holds the lock or makes a try that does not wait; no step waits
//! while holding a later lock:
//!
//! | # | Lock | Kind |
//! |---|---|---|
//! | 1 | `journal.gate` | probe, shared, dropped at once |
//! | 1 | `journal.lock` | shared, held for the grant's life |
//! | 2 | each remote host's `lease.lock` | shared, taken by its anchor at `Hello`, held for the anchor's life |
//! | 3 | `queue.lock` | mutex, held for milliseconds, polled against the deadline |
//! | 4 | own ticket | exclusive, held while queued |
//! | 5 | `<timed>.gate` | exclusive, held at the head while waiting, timed exclusive only |
//! | 6 | timed lock | try |
//! | 7 | each local GPU lock | try, ascending |
//! | 8 | each remote GPU lock | try through its anchor, ascending |
//! | 9 | grant record, then each remote host's record | exclusive, held for the grant's life |
//!
//! Timed comes before every GPU, as `acquire` takes them. Steps 6 to 8 are tries taken all or nothing at each
//! attempt: a busy lock drops everything the attempt took (remote ones through their anchors), and no attempt waits
//! while it holds any of them, so the order among them cannot form a cycle; the order the design gives for blocking
//! acquisition (the host-a GPU before the timed lock) does not matter here. Remote tries come last because each is
//! a round trip, and are skipped while a local lock is busy.
//!
//! Fairness. Among requests that conflict, arrival order wins, with one exception: a running full check may
//! make one immediate peer GPU try past a timed-exclusive first peer conflict and the requests queued behind
//! it (see [`Admission::try_check_share`]). Not covered: legacy checks and GPU tests take their
//! locks without a ticket, and so can delay (and, by overlapping, starve) a request that needs the timed lock or
//! a GPU, as they delay each other today; the guarantee is liveness of the queue only.
//!
//! Polling. At the head (of the queue for one of its candidates at least) a request tries its locks every 20 ms. Behind
//! an earlier ticket it only looks at the queue again, at random intervals of 250 to 500 ms. There a stop, a drain and
//! its turn are noticed up to 500 ms late; the deadline is not, as no sleep passes it.
//!
//! One of several hosts ([`Admission::admit_one_of`]; the GPU only, timed none): one ticket for the union of the
//! candidates, in the same format, so every reader (an older build's too) treats it as a request for all of them; at
//! the head of each candidate's conflicts it takes that host alone, in order of preference, and the grant and records
//! name only it. Each remote candidate's anchor is bound to the lease for its own host. The union over-blocks a younger
//! request for a candidate the request does not take until it is granted; an older request is never passed.
//!
//! Segments ([`Admission::admit_segment`]): an attach is bound to one generation advertised on every host of its
//! scope (a remote host's anchor checks at `Hello`); at the head, after the local GPU tries and before the remote ones,
//! it takes each local host's segment users lock shared and proves the generation live under it
//! ([`crate::segment`]), and each remote host's anchor does the same at `Try`; anything else of that generation is
//! `SegmentGone`. A fill (or a replace, which first asks the old generation's holders to release, again at every
//! poll) covers every host with the timed lock exclusive: before it enqueues, holding only the epoch lock (and the
//! anchors their lease locks), it polls for every host's segment state and users locks exclusively, all or nothing
//! (remote ones through `TrySegment`/`DropSegment`); with all held, every host removes a dead generation's files
//! under both, lets the users lock go and keeps the state lock (remote: `CommitSegment`), so an older queued attach
//! never waits for a users lock a queued fill holds. The grant becomes the local hosts' [`ResidentPart`]s
//! ([`Grant::into_residents`]); a remote host's part is its one claim's ([`crate::Claimed::into_resident`]).
//!
//! Unsupported, and refused or absent: scoped `run`/`stop`/`sync` and the serve yield.
//! Nothing here is wired into a command; a production link to a remote host (ssh) does not exist yet.

use std::fs;
use std::hash::{BuildHasher, RandomState};
use std::io;
use std::ops::ControlFlow;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::authority::{
    FD_EPOCH, FD_GPU, FD_RECORD, FD_SHM, FD_TIMED, GrantRecord, LEASE_ENV, LockRec, LockRole,
    VERSION,
};
use crate::broker::{AnchorLink, Handoff, Offer, RemoteError, SegmentTry, Tried};
use crate::epoch::{Epoch, Status, random_id};
use crate::gpu::{GPU_LOCK_ENV, GPU_LOCK_HELD};
use crate::identity::Identity;
use crate::journal::{self, HostRec, InvalidRoots, Roots, TopologyRec, check_plain, valid_id};
use crate::lease_fd::{LeaseFd, Mode};
use crate::queue::{self, Listed, Ticket};
use crate::scope::{HostSet, Scope, Shm, Timed};
use crate::segment::{
    Peer, ResidentPart, SegmentError, SegmentRoots, Take, handshake, read_advert, reclaim_stale,
    request_release, try_take_segment, try_users_shared, validate_attached,
};
use crate::timed::{TIMED_LOCK_ENV, TIMED_LOCK_HELD, TimedWaitNote};
use crate::wire::{AnchorId, Refusal, valid_sha256};

/// The poll interval of a request's waits, except behind an earlier ticket ([`queue_poll`]).
const POLL: Duration = Duration::from_millis(20);
const TIMED_BUSY: &str = "the timed lock";
/// The range of the poll interval behind an earlier ticket. Its end bounds how late a stop, a drain and the request's
/// turn are noticed there.
pub(crate) const BEHIND_POLL_MIN: Duration = Duration::from_millis(250);
pub(crate) const BEHIND_POLL_MAX: Duration = Duration::from_millis(500);
const MAX_HOSTS: usize = 32;
/// The lowest number the grant's own descriptors take: above every number a child gets one at (the segment locks'
/// end at `FD_SHM + 31`).
pub(crate) const FD_PARENT_MIN: RawFd = FD_SHM + MAX_HOSTS as RawFd;
static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// How long a queued request sleeps between looks at the queue. `behind`: every one of its candidates has an earlier
/// ticket to wait for, so it cannot be next. The interval is random, so waiters do not wake together.
fn queue_poll(behind: bool) -> Duration {
    if !behind {
        return POLL;
    }
    let range = (BEHIND_POLL_MAX - BEHIND_POLL_MIN).as_nanos() as u64;
    // a new `RandomState` has new random keys
    BEHIND_POLL_MIN + Duration::from_nanos(RandomState::new().hash_one(()) % (range + 1))
}

/// Where a host's GPU lock is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostLock {
    /// A lock file on this machine.
    Local(PathBuf),
    /// On another machine, held through that host's anchor ([`crate::serve`]).
    Remote,
}

/// The files admission uses, all given explicitly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmissionRoots {
    epoch: Roots,
    admission_dir: PathBuf,
    timed_lock: PathBuf,
    hosts: Vec<HostLock>,
    lock_host: u32,
}

impl AdmissionRoots {
    /// `epoch` is the lease epoch's roots; `admission_dir` an existing directory for the queue and the grant
    /// records; `timed_lock` the timed-run lock (its gate is `<timed_lock>.gate`); `gpu_locks[h]` host `h`'s GPU
    /// lock file (1 to 32 hosts); `lock_host` the host that owns the timed lock. All paths are plain, absolute and
    /// UTF-8, no two are equal or inside one another, and none is inside the journal or private directory.
    pub fn new(
        epoch: &Roots,
        admission_dir: &Path,
        timed_lock: &Path,
        gpu_locks: &[PathBuf],
        lock_host: u32,
    ) -> Result<AdmissionRoots, InvalidRoots> {
        let hosts: Vec<HostLock> = gpu_locks.iter().cloned().map(HostLock::Local).collect();
        AdmissionRoots::with_hosts(epoch, admission_dir, timed_lock, &hosts, lock_host)
    }

    /// [`AdmissionRoots::new`] with remote hosts: `hosts[h]` says where host `h`'s GPU lock is. The lock host's is
    /// local.
    pub fn with_hosts(
        epoch: &Roots,
        admission_dir: &Path,
        timed_lock: &Path,
        hosts: &[HostLock],
        lock_host: u32,
    ) -> Result<AdmissionRoots, InvalidRoots> {
        if hosts.is_empty() || hosts.len() > MAX_HOSTS {
            return Err(InvalidRoots(format!(
                "{} hosts; 1 to {MAX_HOSTS} are supported",
                hosts.len()
            )));
        }
        match hosts.get(lock_host as usize) {
            None => {
                return Err(InvalidRoots(format!(
                    "lock host {lock_host} is not one of the {} hosts",
                    hosts.len()
                )));
            }
            Some(HostLock::Remote) => {
                return Err(InvalidRoots(format!(
                    "lock host {lock_host} is remote; its locks are local"
                )));
            }
            Some(HostLock::Local(_)) => {}
        }
        let mut gate = timed_lock.as_os_str().to_owned();
        gate.push(".gate");
        let gate = PathBuf::from(gate);
        let mut ours: Vec<&Path> = vec![admission_dir, timed_lock, &gate];
        ours.extend(hosts.iter().filter_map(|h| match h {
            HostLock::Local(p) => Some(p.as_path()),
            HostLock::Remote => None,
        }));
        let theirs = [
            epoch.journal_dir(),
            epoch.private_dir(),
            epoch.public(journal::GuardName::Lock),
            epoch.public(journal::GuardName::Dfly2Lock),
        ];
        for p in ours.iter().chain(&theirs) {
            check_plain(p)?;
        }
        for (i, a) in ours.iter().enumerate() {
            for b in ours[i + 1..].iter().chain(&theirs) {
                if a.starts_with(b) || b.starts_with(a) {
                    return Err(InvalidRoots(format!(
                        "{} and {} overlap",
                        a.display(),
                        b.display()
                    )));
                }
            }
        }
        if !fs::metadata(admission_dir).is_ok_and(|m| m.is_dir()) {
            return Err(InvalidRoots(format!(
                "{} is not an existing directory",
                admission_dir.display()
            )));
        }
        Ok(AdmissionRoots {
            epoch: epoch.clone(),
            admission_dir: admission_dir.to_owned(),
            timed_lock: timed_lock.to_owned(),
            hosts: hosts.to_vec(),
            lock_host,
        })
    }

    pub fn epoch(&self) -> &Roots {
        &self.epoch
    }

    pub fn admission_dir(&self) -> &Path {
        &self.admission_dir
    }

    pub fn timed_lock(&self) -> &Path {
        &self.timed_lock
    }

    /// Host `host`'s GPU lock file; `None` when there is no such host or it is remote.
    pub fn gpu_lock(&self, host: u32) -> Option<&Path> {
        match self.hosts.get(host as usize)? {
            HostLock::Local(p) => Some(p),
            HostLock::Remote => None,
        }
    }

    pub fn host_count(&self) -> u32 {
        self.hosts.len() as u32
    }

    /// The remote hosts, as host bits.
    pub fn remote_hosts(&self) -> u32 {
        self.hosts
            .iter()
            .enumerate()
            .filter(|(_, h)| **h == HostLock::Remote)
            .fold(0, |bits, (i, _)| bits | 1 << i)
    }

    pub fn lock_host(&self) -> u32 {
        self.lock_host
    }

    /// Host `host`'s segment directory: `<admission dir>/segment/<host>`.
    pub(crate) fn segment_dir(&self, host: u32) -> PathBuf {
        self.admission_dir.join("segment").join(host.to_string())
    }

    pub(crate) fn segment_users_lock(&self, host: u32) -> PathBuf {
        self.segment_dir(host).join("users.lock")
    }

    pub(crate) fn segment_state_lock(&self, host: u32) -> PathBuf {
        self.segment_dir(host).join("state.lock")
    }

    /// Host `host`'s segment roots (its directory, and room for a handshake socket path in it).
    pub fn segment(&self, host: u32) -> Result<SegmentRoots, AdmissionError> {
        SegmentRoots::new(host, &self.segment_dir(host))
            .map_err(|e| AdmissionError::Unusable(e.to_string()))
    }

    pub(crate) fn queue_dir(&self) -> PathBuf {
        self.admission_dir.join("queue")
    }

    pub(crate) fn grants_dir(&self) -> PathBuf {
        self.admission_dir.join("grants")
    }

    pub(crate) fn mutex_path(&self) -> PathBuf {
        self.admission_dir.join("queue.lock")
    }

    pub(crate) fn grant_path(&self, id: &str) -> PathBuf {
        self.grants_dir().join(id)
    }

    fn timed_gate(&self) -> PathBuf {
        let mut gate = self.timed_lock.as_os_str().to_owned();
        gate.push(".gate");
        PathBuf::from(gate)
    }

    fn all_hosts(&self) -> HostSet {
        HostSet::new(((1u64 << self.host_count()) - 1) as u32).expect("at least one host")
    }

    /// The topology a managed epoch over these roots is bound to ([`crate::Locked::begin_managed`]): these roots
    /// with `anchors`, exactly one measured anchor identity ([`crate::AnchorRoots::identify`]) per remote host, in
    /// any order. A missing, duplicate or malformed identity, or one for a local host or a host outside the roots, is
    /// refused.
    pub fn topology(&self, anchors: Vec<AnchorId>) -> Result<Topology, InvalidRoots> {
        let mut by_host: Vec<Option<AnchorId>> = vec![None; self.hosts.len()];
        for a in anchors {
            a.check().map_err(InvalidRoots)?;
            match self.hosts.get(a.host as usize) {
                Some(HostLock::Remote) => {}
                Some(HostLock::Local(_)) => {
                    return Err(InvalidRoots(format!(
                        "host {} is local: it has no anchor",
                        a.host
                    )));
                }
                None => {
                    return Err(InvalidRoots(format!(
                        "an anchor of host {}, not one of the {} hosts",
                        a.host,
                        self.hosts.len()
                    )));
                }
            }
            let slot = &mut by_host[a.host as usize];
            if slot.is_some() {
                return Err(InvalidRoots(format!(
                    "two anchor identities for host {}",
                    a.host
                )));
            }
            if let Some(same) = by_host.iter().flatten().find(|b| b.same_namespace(&a)) {
                return Err(InvalidRoots(format!(
                    "hosts {} and {} measured the same lease directory or lease lock",
                    same.host, a.host
                )));
            }
            let h = a.host as usize;
            by_host[h] = Some(a);
        }
        let mut hosts = Vec::new();
        for (h, (lock, anchor)) in self.hosts.iter().zip(by_host).enumerate() {
            hosts.push(match (lock, anchor) {
                (HostLock::Local(p), _) => HostRec::Local {
                    gpu_lock: utf8(p).to_owned(),
                },
                (HostLock::Remote, Some(a)) => HostRec::Remote(a),
                (HostLock::Remote, None) => {
                    return Err(InvalidRoots(format!(
                        "no anchor identity for remote host {h}"
                    )));
                }
            });
        }
        Ok(Topology {
            epoch: self.epoch.clone(),
            rec: TopologyRec {
                admission_dir: utf8(&self.admission_dir).to_owned(),
                timed_lock: utf8(&self.timed_lock).to_owned(),
                lock_host: self.lock_host,
                hosts,
            },
        })
    }

    /// Whether `rec` is the topology of these roots, the remote anchors' identities aside (those are compared by
    /// the anchors themselves); why not otherwise.
    pub(crate) fn matches(&self, rec: &TopologyRec) -> Result<(), String> {
        if rec.admission_dir != utf8(&self.admission_dir) {
            return Err(format!(
                "the journal's admission directory is {}",
                rec.admission_dir
            ));
        }
        if rec.timed_lock != utf8(&self.timed_lock) {
            return Err(format!("the journal's timed lock is {}", rec.timed_lock));
        }
        if rec.lock_host != self.lock_host {
            return Err(format!("the journal's lock host is {}", rec.lock_host));
        }
        if rec.hosts.len() != self.hosts.len() {
            return Err(format!(
                "the journal records {} hosts, the roots have {}",
                rec.hosts.len(),
                self.hosts.len()
            ));
        }
        for (h, (recorded, have)) in rec.hosts.iter().zip(&self.hosts).enumerate() {
            match (recorded, have) {
                (HostRec::Local { gpu_lock }, HostLock::Local(p)) if gpu_lock == utf8(p) => {}
                (HostRec::Remote(_), HostLock::Remote) => {}
                (HostRec::Local { gpu_lock }, _) => {
                    return Err(format!("the journal's host {h} is local, {gpu_lock}"));
                }
                (HostRec::Remote(_), _) => {
                    return Err(format!("the journal's host {h} is remote"));
                }
            }
        }
        Ok(())
    }
}

/// A path the roots checked to be UTF-8.
fn utf8(p: &Path) -> &str {
    p.to_str().expect("checked: UTF-8")
}

/// The admission and fence topology a managed epoch is bound to: its [`AdmissionRoots`] with the measured identity
/// of each remote host's anchor ([`AdmissionRoots::topology`]); given to [`crate::Locked::begin_managed`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    pub(crate) epoch: Roots,
    pub(crate) rec: TopologyRec,
}
impl Topology {
    /// The lock host's index.
    pub fn lock_host(&self) -> u32 {
        self.rec.lock_host
    }

    /// The remote anchors as recorded, in host-index order.
    pub fn anchors(&self) -> impl Iterator<Item = &AnchorId> {
        self.rec.hosts.iter().filter_map(|h| match h {
            HostRec::Remote(anchor) => Some(anchor),
            HostRec::Local { .. } => None,
        })
    }
}

/// Whether `epoch` is the one `roots` were built over: an [`Admission`] of two different epochs' roots would take one
/// journal's lock and read (or end) the other's journal, so it is refused before any lock is taken.
pub(crate) fn same_epoch(epoch: &Epoch, roots: &AdmissionRoots) -> Result<(), AdmissionError> {
    if epoch.roots() != roots.epoch() {
        return Err(AdmissionError::Unbound(
            "the epoch's roots are not the admission roots' epoch roots".into(),
        ));
    }
    Ok(())
}

/// The committed epoch that `roots` may admit or verify under: its id and recorded topology. A guard-only epoch, or
/// one bound to other roots, is [`AdmissionError::Unbound`]. The caller holds the journal lock shared.
pub(crate) fn bound_epoch(
    epoch: &Epoch,
    roots: &AdmissionRoots,
) -> Result<(String, TopologyRec), AdmissionError> {
    same_epoch(epoch, roots)?;
    let rec = epoch
        .committed_record()
        .map_err(AdmissionError::NotCommitted)?;
    let Some(t) = rec.topology() else {
        return Err(AdmissionError::Unbound(
            "a guard-only epoch admits nothing".into(),
        ));
    };
    roots.matches(t).map_err(AdmissionError::Unbound)?;
    Ok((rec.id.clone(), t.clone()))
}
/// Why a request was not admitted.
#[derive(Debug, thiserror::Error)]
pub enum AdmissionError {
    #[error("unsupported: {0}")]
    Unsupported(&'static str),
    #[error("invalid scope: {0}")]
    InvalidScope(String),
    #[error("this process already runs under a lease")]
    NestedAdmission,
    #[error("an epoch transition is waiting for the grants to end")]
    TransitionPending,
    #[error("an epoch transition is in progress")]
    TransitionInProgress,
    #[error("no committed epoch stands: {0:?}")]
    NotCommitted(Status),
    /// The committed epoch is guard-only, or bound to other roots than these.
    #[error("the committed epoch is not bound to these roots: {0}")]
    Unbound(String),
    #[error("timed out waiting for {waiting_for}")]
    Timeout { waiting_for: String },
    #[error("stopped while waiting")]
    Stopped,
    #[error("stopped at a simulated crash point")]
    Interrupted,
    #[error("the admission directory is not usable: {0}")]
    Unusable(String),
    /// An attach finds no generation to attach to: no advertisement, another generation or epoch, or one that does
    /// not cover the scope.
    #[error("no segment to attach to: {0}")]
    NoSegment(String),
    /// The attach's generation was not live at the head (draining, released, its holder gone).
    #[error("segment generation {generation} is gone")]
    SegmentGone { generation: String },
    /// A fill finds a live generation resident: attach to it, or replace it.
    #[error("segment generation {generation} (key {key}) is resident")]
    Resident { generation: String, key: String },
    /// A replace finds another live generation than the one it was to replace.
    #[error("segment generation {generation} is resident instead of the one to replace")]
    Replaced { generation: String },
    #[error(transparent)]
    Remote(#[from] RemoteError),
    #[error(transparent)]
    Io(#[from] io::Error),
}

impl From<SegmentError> for AdmissionError {
    fn from(e: SegmentError) -> Self {
        match e {
            SegmentError::Io(e) => AdmissionError::Io(e),
            other => AdmissionError::Unusable(other.to_string()),
        }
    }
}

/// What a request does with the resident segment ([`Admission::admit_segment`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SegmentRequest {
    /// Attach to `generation`, which every host of the scope advertises (a scope of [`Shm::Attach`]).
    Attach { generation: String },
    /// Fill every host with a new generation holding `key` (64 hex digits; opaque here). A scope of [`Shm::Fill`]
    /// with every host and the timed lock exclusive. A live generation there is [`AdmissionError::Resident`].
    Fill { key: String },
    /// [`SegmentRequest::Fill`] after asking `generation`'s holders to release (again at every poll); another live
    /// generation there is [`AdmissionError::Replaced`].
    Replace { generation: String, key: String },
}

/// A request's segment part, settled before it enqueues.
pub(crate) enum Plan {
    None,
    /// The local hosts' segment roots of an attach to `generation` under `epoch`.
    Attach {
        generation: String,
        epoch: String,
        hosts: Vec<SegmentRoots>,
    },
    /// A fill's new generation, its key, and each local host's state lock (exclusive) with the identity of the users
    /// lock it proved free.
    Fill {
        generation: String,
        key: String,
        hosts: Vec<FillHost>,
    },
}

pub(crate) struct FillHost {
    roots: SegmentRoots,
    state: LeaseFd,
    users: Identity,
}

/// Points of [`Admission::admit_hooked`] where a test can act or stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AdmitStep {
    /// The epoch's lock is held shared and the epoch is committed.
    Shared,
    /// The ticket is published.
    Enqueued,
    /// First time no earlier ticket conflicts.
    AtHead,
    /// Every lock is taken.
    Taken,
    /// The grant record is written and the ticket removed.
    Recorded,
    /// Every remote anchor is bound to the lease (before the ticket is published).
    RemoteReady,
    /// Every remote anchor wrote its record and opened its claim socket.
    RemoteGranted,
    /// A fill holds every host's segment state lock, its users lock was proved free and let go, and a dead
    /// generation's files are removed (before the ticket is published).
    SegmentTaken,
    /// An attach holds every host's segment users lock shared and proved its generation live (at the head, before
    /// `Taken`).
    Attached,
}

impl AdmitStep {
    pub(crate) const ALL: [AdmitStep; 5] = [
        AdmitStep::Shared,
        AdmitStep::Enqueued,
        AdmitStep::AtHead,
        AdmitStep::Taken,
        AdmitStep::Recorded,
    ];
    /// The steps only a request with remote hosts reaches.
    pub(crate) const REMOTE: [AdmitStep; 2] = [AdmitStep::RemoteReady, AdmitStep::RemoteGranted];
    /// The steps only a segment request reaches: `SegmentTaken` (a fill, after `Shared`), `Attached` (an attach,
    /// before `Taken`).
    pub(crate) const SEGMENT: [AdmitStep; 2] = [AdmitStep::SegmentTaken, AdmitStep::Attached];
}

/// The names of every hook point of [`Admission::admit_hooked`], in order, for the process tests.
#[doc(hidden)]
pub fn admit_step_names() -> Vec<String> {
    AdmitStep::ALL.iter().map(|s| format!("{s:?}")).collect()
}

/// The names of the hook points only a request with remote hosts reaches (`RemoteReady` after `Shared`,
/// `RemoteGranted` after `Recorded`), for the process tests.
#[doc(hidden)]
pub fn remote_step_names() -> Vec<String> {
    AdmitStep::REMOTE.iter().map(|s| format!("{s:?}")).collect()
}

/// The names of the hook points only a segment request reaches ([`AdmitStep::SEGMENT`]), for the process tests.
#[doc(hidden)]
pub fn segment_admit_step_names() -> Vec<String> {
    AdmitStep::SEGMENT
        .iter()
        .map(|s| format!("{s:?}"))
        .collect()
}

/// A ticket's listing as the process tests see it: sequence number, what it asks for, live.
#[doc(hidden)]
pub type QueueEntry = (u64, Option<Scope>, bool);

/// What [`Admission::admit_one_of`] admitted: the grant of the one candidate host it took (its scope names exactly that
/// host), and the remote candidates it dropped on the way, with why.
#[derive(Debug)]
pub struct OneOf {
    pub grant: Grant,
    pub dropped: Vec<RemoteError>,
}
/// Fair admission over a lease epoch and explicit roots.
#[derive(Clone, Debug)]
pub struct Admission {
    epoch: Epoch,
    roots: AdmissionRoots,
}

type Hook<'h> = &'h mut dyn FnMut(AdmitStep) -> ControlFlow<()>;

fn step(hook: Hook, s: AdmitStep) -> Result<(), AdmissionError> {
    match hook(s) {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(()) => Err(AdmissionError::Interrupted),
    }
}

/// Locks a request took, before the grant record exists.
#[derive(Default)]
pub(crate) struct Taken {
    timed: Option<LeaseFd>,
    gpus: Vec<(u32, LeaseFd)>,
    /// An attach's users lock (shared) per local host, ascending.
    users: Vec<(u32, LeaseFd)>,
}

/// What a request holds once every lock of its scope is taken, for [`Admission::grant_taken`].
struct Granting {
    id: String,
    epoch_id: String,
    scope: Scope,
    epoch_lock: LeaseFd,
    taken: Taken,
    plan: Plan,
    timed_gate: Option<LeaseFd>,
    /// One per remote host of the scope, ascending.
    links: Vec<AnchorLink>,
}

/// The request's ticket, until it is granted or cancelled. Dropping it cancels: the descriptor closes first, which
/// alone removes the waiter from the queue; the file is unlinked only if the mutex is free, else the next sweep
/// removes it.
struct Waiting<'a> {
    roots: &'a AdmissionRoots,
    ticket: Option<Ticket>,
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        if let Some(t) = self.ticket.take() {
            let mutex = queue::try_mutex(&self.roots.mutex_path()).ok().flatten();
            t.leave(mutex.is_some());
        }
    }
}

enum Order {
    Fifo(Instant),
    CheckShare,
}

impl Order {
    fn deadline(&self) -> Instant {
        match self {
            Order::Fifo(deadline) => *deadline,
            Order::CheckShare => Instant::now(),
        }
    }
}
impl Admission {
    pub fn new(epoch: Epoch, roots: AdmissionRoots) -> Admission {
        Admission { epoch, roots }
    }

    pub fn epoch(&self) -> &Epoch {
        &self.epoch
    }

    pub fn roots(&self) -> &AdmissionRoots {
        &self.roots
    }

    /// Waits until `scope` is admitted, `deadline` passes or `stop` (asked before each wait) says true. Refuses at
    /// once, touching nothing, a segment scope (use [`Admission::admit_segment`]), a host outside the roots, a remote
    /// host (use [`Admission::admit_remote`]) and a process that already runs under a lease (`LEO_LEASE` is set). See
    /// the module doc for the order of events and what a refusal leaves behind: nothing.
    pub fn admit(
        &self,
        scope: Scope,
        deadline: Instant,
        mut stop: impl FnMut() -> bool,
    ) -> Result<Grant, AdmissionError> {
        let nested = std::env::var_os(LEASE_ENV).is_some();
        self.admit_with(
            scope,
            None,
            Order::Fifo(deadline),
            &mut stop,
            nested,
            Vec::new(),
            &mut |_| ControlFlow::Continue(()),
        )
    }

    /// [`Admission::admit`] for a scope with remote hosts: `links` holds one link per remote host of `scope`, each
    /// to a fresh anchor process on that host. A link that fails or an anchor that refuses before the grant is
    /// [`AdmissionError::Remote`], with everything dropped (the anchors end with their links). The grant owns the
    /// links.
    pub fn admit_remote(
        &self,
        scope: Scope,
        deadline: Instant,
        mut stop: impl FnMut() -> bool,
        links: Vec<AnchorLink>,
    ) -> Result<Grant, AdmissionError> {
        let nested = std::env::var_os(LEASE_ENV).is_some();
        self.admit_with(
            scope,
            None,
            Order::Fifo(deadline),
            &mut stop,
            nested,
            links,
            &mut |_| ControlFlow::Continue(()),
        )
    }

    /// One immediate peer GPU try for the running routine check. Its caller must
    /// keep both wrapper descriptors through settlement. An exclusive first peer
    /// conflict needs this check's shared timed lock, so it and all later peer
    /// candidates already wait. Do not wait for the queue mutex, a ticket or a GPU;
    /// do not touch the timed gate. Every other admission uses ordinary FIFO.
    pub fn try_check_share(
        &self,
        scope: Scope,
        check_fd: RawFd,
        timed_fd: RawFd,
        links: Vec<AnchorLink>,
    ) -> Result<Grant, AdmissionError> {
        if std::env::var_os(LEASE_ENV).is_some() {
            return Err(AdmissionError::NestedAdmission);
        }
        if scope.timed != Timed::None
            || scope.shm != Shm::None
            || scope.hosts.bits().count_ones() != 1
            || scope.hosts.bits() & self.roots.remote_hosts() == 0
        {
            return Err(AdmissionError::InvalidScope(
                "check-share needs just one peer GPU".into(),
            ));
        }
        crate::timed::consume_check_try(self.roots.timed_lock(), check_fd, timed_fd)?;
        self.admit_with(
            scope,
            None,
            Order::CheckShare,
            &mut || false,
            false,
            links,
            &mut |_| ControlFlow::Continue(()),
        )
    }
    /// Admits `scope` with the segment request `req`, on local hosts only (see the module doc). Refuses at once,
    /// touching nothing: a scope whose segment mode does not match `req`, a fill or replace that does not cover every
    /// host with the timed lock exclusive, a malformed generation or key, a remote host and a nested admission.
    ///
    /// An attach whose generation is not advertised (for its epoch, covering its hosts) on every host of the scope is
    /// [`AdmissionError::NoSegment`] before it enqueues, and one that is no longer live at the head
    /// [`AdmissionError::SegmentGone`], never bound to another generation. A fill that finds a live generation is
    /// [`AdmissionError::Resident`], a replace that finds another live generation than its own
    /// [`AdmissionError::Replaced`]; while a generation's holder drains or its users remain, a fill waits before it
    /// enqueues (`Timeout` names what it waited for). Nothing is held after a refusal.
    pub fn admit_segment(
        &self,
        scope: Scope,
        req: &SegmentRequest,
        deadline: Instant,
        mut stop: impl FnMut() -> bool,
    ) -> Result<Grant, AdmissionError> {
        let nested = std::env::var_os(LEASE_ENV).is_some();
        self.admit_with(
            scope,
            Some(req),
            Order::Fifo(deadline),
            &mut stop,
            nested,
            Vec::new(),
            &mut |_| ControlFlow::Continue(()),
        )
    }

    /// [`Admission::admit_segment`] for a scope with remote hosts: `links` as for [`Admission::admit_remote`]. Each
    /// remote host's anchor checks an attach's advertisement at `Hello` and proves the generation live at `Try`, and
    /// takes a fill's segment locks before the ticket is published. The grant holds a remote host's segment lock
    /// only through its anchor until a claim there; only the claimant's own verification proves it.
    pub fn admit_segment_remote(
        &self,
        scope: Scope,
        req: &SegmentRequest,
        deadline: Instant,
        mut stop: impl FnMut() -> bool,
        links: Vec<AnchorLink>,
    ) -> Result<Grant, AdmissionError> {
        let nested = std::env::var_os(LEASE_ENV).is_some();
        self.admit_with(
            scope,
            Some(req),
            Order::Fifo(deadline),
            &mut stop,
            nested,
            links,
            &mut |_| ControlFlow::Continue(()),
        )
    }

    /// [`Admission::admit`] with `nested` given and a hook asked at each step (by name, as in
    /// [`admit_step_names`]); `Break` stops there, with everything held dropped. For the process tests.
    #[doc(hidden)]
    pub fn admit_hooked(
        &self,
        scope: Scope,
        deadline: Instant,
        mut stop: impl FnMut() -> bool,
        nested: bool,
        mut hook: impl FnMut(&str) -> ControlFlow<()>,
    ) -> Result<Grant, AdmissionError> {
        self.admit_with(
            scope,
            None,
            Order::Fifo(deadline),
            &mut stop,
            nested,
            Vec::new(),
            &mut |s| hook(&format!("{s:?}")),
        )
    }

    /// [`Admission::admit_segment`] with `nested` given and a hook asked at each step (by name, as in
    /// [`admit_step_names`] and [`segment_admit_step_names`]); for the process tests.
    #[doc(hidden)]
    pub fn admit_segment_hooked(
        &self,
        scope: Scope,
        req: &SegmentRequest,
        deadline: Instant,
        mut stop: impl FnMut() -> bool,
        nested: bool,
        mut hook: impl FnMut(&str) -> ControlFlow<()>,
    ) -> Result<Grant, AdmissionError> {
        self.admit_with(
            scope,
            Some(req),
            Order::Fifo(deadline),
            &mut stop,
            nested,
            Vec::new(),
            &mut |s| hook(&format!("{s:?}")),
        )
    }

    /// [`Admission::admit_remote`] with a hook asked at each step (by name, as in [`admit_step_names`] and
    /// [`remote_step_names`]); for the process tests.
    #[doc(hidden)]
    pub fn admit_remote_hooked(
        &self,
        scope: Scope,
        deadline: Instant,
        mut stop: impl FnMut() -> bool,
        links: Vec<AnchorLink>,
        mut hook: impl FnMut(&str) -> ControlFlow<()>,
    ) -> Result<Grant, AdmissionError> {
        self.admit_with(
            scope,
            None,
            Order::Fifo(deadline),
            &mut stop,
            false,
            links,
            &mut |s| hook(&format!("{s:?}")),
        )
    }

    /// Admits one of `candidates` (distinct host indices, in order of preference), the GPU only (timed none, shm
    /// none): the grant is of exactly the host it took. `links` holds one link per remote candidate, each to a fresh
    /// anchor process on that host. Refuses at once, touching nothing, what [`Admission::admit_remote`] refuses for
    /// its scope, and no candidate, a duplicate or a host outside the roots.
    ///
    /// Each remote candidate's anchor is bound to the lease for that host alone (`Hello`); one that refuses, or whose
    /// link fails at any point before the grant, is dropped with its reason ([`OneOf::dropped`]; its anchor ends with
    /// its link and held nothing) while another candidate remains, else the request is [`AdmissionError::Remote`].
    /// The request then publishes one ticket for the union of the candidates left, in the unchanged ticket format:
    /// every reader sees it as a request for all of them, which keeps it in arrival order with every request it may
    /// conflict with. At each poll it takes, in order of preference, the first candidate that no earlier live ticket
    /// conflicts with and whose GPU it can take. Nothing is held on any other candidate, before or after: the losers'
    /// anchors end once a candidate is taken, and only the winner's link goes on with the grant. Once the record
    /// is written no other candidate is tried: a failure from there on drops everything.
    pub fn admit_one_of(
        &self,
        candidates: &[u32],
        deadline: Instant,
        mut stop: impl FnMut() -> bool,
        links: Vec<AnchorLink>,
    ) -> Result<OneOf, AdmissionError> {
        let nested = std::env::var_os(LEASE_ENV).is_some();
        self.one_of_with(candidates, deadline, &mut stop, nested, links, &mut |_| {
            ControlFlow::Continue(())
        })
    }

    /// [`Admission::admit_one_of`] with `nested` given and a hook asked at each step (by name, as in
    /// [`admit_step_names`] and [`remote_step_names`]); for the process tests.
    #[doc(hidden)]
    pub fn admit_one_of_hooked(
        &self,
        candidates: &[u32],
        deadline: Instant,
        mut stop: impl FnMut() -> bool,
        nested: bool,
        links: Vec<AnchorLink>,
        mut hook: impl FnMut(&str) -> ControlFlow<()>,
    ) -> Result<OneOf, AdmissionError> {
        self.one_of_with(candidates, deadline, &mut stop, nested, links, &mut |s| {
            hook(&format!("{s:?}"))
        })
    }

    fn one_of_with(
        &self,
        candidates: &[u32],
        deadline: Instant,
        stop: &mut dyn FnMut() -> bool,
        nested: bool,
        mut links: Vec<AnchorLink>,
        hook: Hook,
    ) -> Result<OneOf, AdmissionError> {
        let mut bits = 0u32;
        for &h in candidates {
            if h >= self.roots.host_count() {
                return Err(AdmissionError::InvalidScope(format!(
                    "host {h} is not among the {} hosts",
                    self.roots.host_count()
                )));
            }
            if bits >> h & 1 == 1 {
                return Err(AdmissionError::InvalidScope(format!(
                    "host {h} is a candidate twice"
                )));
            }
            bits |= 1 << h;
        }
        if bits == 0 {
            return Err(AdmissionError::InvalidScope("no candidate host".into()));
        }
        let remote = bits & self.roots.remote_hosts();
        links.sort_by_key(AnchorLink::host);
        let linked: Vec<u32> = links.iter().map(AnchorLink::host).collect();
        let want: Vec<u32> = (0..32).filter(|h| remote >> h & 1 == 1).collect();
        if linked != want {
            if linked.is_empty() {
                return Err(AdmissionError::Unsupported("remote host without an anchor"));
            }
            return Err(AdmissionError::InvalidScope(format!(
                "links to hosts {linked:?}, but the remote candidates are {want:?}"
            )));
        }
        same_epoch(&self.epoch, &self.roots)?;
        if nested {
            return Err(AdmissionError::NestedAdmission);
        }
        let journal_dir = self.roots.epoch.journal_dir();
        let epoch_lock = self.enter_epoch()?;
        step(hook, AdmitStep::Shared)?;
        let (epoch_id, topology) = bound_epoch(&self.epoch, &self.roots)?;
        let id = random_id()?;
        // The candidates in order of preference, each remote one with its link, bound to the lease for its host alone.
        let mut cands: Vec<(u32, Option<AnchorLink>)> = Vec::new();
        let mut dropped = Vec::new();
        for &h in candidates {
            let Some(i) = links.iter().position(|l| l.host() == h) else {
                cands.push((h, None));
                continue;
            };
            let mut link = links.swap_remove(i);
            let anchor = topology.anchor(h).ok_or_else(|| {
                AdmissionError::Unbound(format!("host {h} has no recorded anchor"))
            })?;
            let timed = queue::timed_name(Timed::None);
            match link.hello(&id, &epoch_id, 1 << h, timed, None, anchor) {
                Ok(Ok(())) => cands.push((h, Some(link))),
                Ok(Err(reason)) => dropped.push(RemoteError {
                    host: h,
                    why: format!("refused: {reason:?}"),
                }),
                Err(e) => dropped.push(e),
            }
        }
        if cands.is_empty() {
            return Err(dropped.swap_remove(0).into());
        }
        if remote != 0 {
            step(hook, AdmitStep::RemoteReady)?;
        }
        // One ticket for every candidate left.
        let union = Scope {
            hosts: HostSet::new(cands.iter().fold(0, |b, (h, _)| b | 1 << h)).expect("not empty"),
            timed: Timed::None,
            shm: Shm::None,
        };
        // a Hello may take a while: a stop asked meanwhile publishes no ticket
        if stop() {
            return Err(AdmissionError::Stopped);
        }
        let mut waiting = self.enqueue(&union, deadline, stop)?;
        step(hook, AdmitStep::Enqueued)?;
        let my_seq = waiting.ticket.as_ref().expect("just made").seq;

        let single = |h: u32| Scope {
            hosts: HostSet::single(h).expect("a host of the roots"),
            timed: Timed::None,
            shm: Shm::None,
        };
        let mut at_head = false;
        let (chosen, taken) = 'wait: loop {
            if journal::drain_pending(journal_dir)? {
                return Err(AdmissionError::TransitionPending);
            }
            // before every try, so a stop is never followed by a grant
            if stop() {
                return Err(AdmissionError::Stopped);
            }
            let scopes: Vec<Scope> = cands.iter().map(|(h, _)| single(*h)).collect();
            let mut blockers = queue::blockers(&self.roots.queue_dir(), my_seq, &scopes)?;
            let mut waiting_for = Vec::new();
            let mut i = 0;
            while i < cands.len() {
                let (h, link) = &mut cands[i];
                let sc = single(*h);
                if let Some(seq) = blockers[i] {
                    waiting_for.push(format!("host {h}: ticket {seq}"));
                    i += 1;
                    continue;
                }
                if !std::mem::replace(&mut at_head, true) {
                    step(hook, AdmitStep::AtHead)?;
                }
                let links = link.as_mut().map_or(&mut [][..], std::slice::from_mut);
                match self.try_take(&sc, &mut None, links, &Plan::None) {
                    Ok(Ok(taken)) => break 'wait (i, taken),
                    Ok(Err(busy)) => {
                        waiting_for.push(format!("host {h}: {busy}"));
                        i += 1;
                    }
                    // a remote candidate's link failed: its anchor ends with it, holding nothing
                    Err(AdmissionError::Remote(e)) if link.is_some() => {
                        dropped.push(e);
                        cands.remove(i);
                        blockers.remove(i);
                        if cands.is_empty() {
                            return Err(dropped.pop().expect("just pushed").into());
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(AdmissionError::Timeout {
                    waiting_for: waiting_for.join("; "),
                });
            }
            let behind = blockers.iter().all(Option::is_some);
            std::thread::sleep(queue_poll(behind).min(left));
        };
        // a stop that came while the try ran: what it took goes, nothing is recorded
        if stop() {
            return Err(AdmissionError::Stopped);
        }
        let (host, link) = cands.remove(chosen);
        // the other candidates hold nothing; their anchors end now
        for (_, l) in &mut cands {
            if let Some(l) = l {
                l.done();
            }
        }
        drop(cands);
        step(hook, AdmitStep::Taken)?;
        let grant = self.grant_taken(
            Granting {
                id,
                epoch_id,
                scope: single(host),
                epoch_lock,
                taken,
                plan: Plan::None,
                timed_gate: None,
                links: link.into_iter().collect(),
            },
            &mut waiting,
            Order::Fifo(deadline),
            stop,
            hook,
        )?;
        Ok(OneOf { grant, dropped })
    }

    #[allow(clippy::too_many_arguments)]
    fn admit_with(
        &self,
        scope: Scope,
        req: Option<&SegmentRequest>,
        order: Order,
        stop: &mut dyn FnMut() -> bool,
        nested: bool,
        mut links: Vec<AnchorLink>,
        hook: Hook,
    ) -> Result<Grant, AdmissionError> {
        let deadline = order.deadline();
        match (scope.shm, req) {
            (Shm::None, None)
            | (Shm::Attach, Some(SegmentRequest::Attach { .. }))
            | (Shm::Fill, Some(SegmentRequest::Fill { .. } | SegmentRequest::Replace { .. })) => {}
            (_, None) => {
                return Err(AdmissionError::Unsupported(
                    "a segment scope is admitted by admit_segment",
                ));
            }
            _ => {
                return Err(AdmissionError::InvalidScope(
                    "the scope's segment mode does not match the request".into(),
                ));
            }
        }

        if scope.hosts.bits() & !self.roots.all_hosts().bits() != 0 {
            return Err(AdmissionError::InvalidScope(format!(
                "hosts {:#b} are not all among the {} hosts",
                scope.hosts.bits(),
                self.roots.host_count()
            )));
        }
        let remote = scope.hosts.bits() & self.roots.remote_hosts();
        if let Some(req) = req {
            check_segment_request(req, &scope, self.roots.all_hosts())?;
        }
        links.sort_by_key(AnchorLink::host);
        let linked: Vec<u32> = links.iter().map(AnchorLink::host).collect();
        let want: Vec<u32> = (0..32).filter(|h| remote >> h & 1 == 1).collect();
        if linked != want {
            if linked.is_empty() {
                return Err(AdmissionError::Unsupported("remote host without an anchor"));
            }
            return Err(AdmissionError::InvalidScope(format!(
                "links to hosts {linked:?}, but the scope's remote hosts are {want:?}"
            )));
        }
        same_epoch(&self.epoch, &self.roots)?;
        if nested {
            return Err(AdmissionError::NestedAdmission);
        }
        let journal_dir = self.roots.epoch.journal_dir();
        let epoch_lock = self.enter_epoch()?;
        step(hook, AdmitStep::Shared)?;
        let (epoch_id, topology) = bound_epoch(&self.epoch, &self.roots)?;
        // The grant id, also the lease id the anchors are bound to, and a fill's new generation.
        let id = random_id()?;
        let fill_generation = random_id()?;
        if !links.is_empty() {
            let timed = queue::timed_name(scope.timed);
            let segment = match req {
                None => None,
                Some(SegmentRequest::Attach { generation }) => {
                    Some((Shm::Attach, generation.as_str(), None))
                }
                Some(SegmentRequest::Fill { key } | SegmentRequest::Replace { key, .. }) => {
                    Some((Shm::Fill, fill_generation.as_str(), Some(key.as_str())))
                }
            };
            for link in &mut links {
                let anchor = topology.anchor(link.host()).ok_or_else(|| {
                    AdmissionError::Unbound(format!("host {} has no recorded anchor", link.host()))
                })?;
                match link.hello(&id, &epoch_id, scope.hosts.bits(), timed, segment, anchor)? {
                    Ok(()) => {}
                    Err(Refusal::NoSegment) => {
                        return Err(AdmissionError::NoSegment(format!(
                            "host {} does not advertise the generation",
                            link.host()
                        )));
                    }
                    Err(reason) => {
                        return Err(RemoteError {
                            host: link.host(),
                            why: format!("refused: {reason:?}"),
                        }
                        .into());
                    }
                }
            }
            step(hook, AdmitStep::RemoteReady)?;
        }
        // The segment, before the ticket: an attach's generation must be advertised (the remote hosts' anchors
        // checked it at `Hello`), a fill's locks taken on every host.
        let plan = match req {
            None => Plan::None,
            Some(SegmentRequest::Attach { generation }) => {
                self.attach_plan(&scope, generation, &epoch_id)?
            }
            Some(SegmentRequest::Fill { key }) => self.fill_plan(
                &scope,
                key,
                None,
                fill_generation,
                &mut links,
                deadline,
                stop,
                hook,
            )?,
            Some(SegmentRequest::Replace { generation, key }) => self.fill_plan(
                &scope,
                key,
                Some(generation),
                fill_generation,
                &mut links,
                deadline,
                stop,
                hook,
            )?,
        };
        let mut waiting = self.enqueue(&scope, deadline, stop)?;
        step(hook, AdmitStep::Enqueued)?;
        let my_seq = waiting.ticket.as_ref().expect("just made").seq;

        // Wait for the head, then for the locks.
        let mut timed_gate = None;
        let mut timed_wait = TimedWaitNote::default();
        let mut at_head = false;
        let taken = loop {
            if journal::drain_pending(journal_dir)? {
                return Err(AdmissionError::TransitionPending);
            }
            let dir = self.roots.queue_dir();
            let blocker = match order {
                Order::Fifo(_) => queue::blockers(&dir, my_seq, &[scope])?[0],
                Order::CheckShare => {
                    queue::check_blocker(&dir, my_seq, &scope, self.roots.all_hosts())?
                }
            };
            let waiting_for = match blocker {
                Some(seq) => format!("ticket {seq}"),
                None => {
                    if !std::mem::replace(&mut at_head, true) {
                        step(hook, AdmitStep::AtHead)?;
                    }
                    match self.try_take(&scope, &mut timed_gate, &mut links, &plan)? {
                        Ok(taken) => break taken,
                        Err(busy) => busy,
                    }
                }
            };
            if stop() {
                return Err(AdmissionError::Stopped);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(AdmissionError::Timeout { waiting_for });
            }
            if waiting_for == TIMED_BUSY {
                timed_wait.poll(self.roots.timed_lock(), |line| {
                    tracing::info!("[lease] {line}")
                });
            } else {
                timed_wait = TimedWaitNote::default();
            }
            std::thread::sleep(queue_poll(blocker.is_some()).min(left));
        };
        if matches!(plan, Plan::Attach { .. }) {
            step(hook, AdmitStep::Attached)?;
        }
        step(hook, AdmitStep::Taken)?;
        self.grant_taken(
            Granting {
                id,
                epoch_id,
                scope,
                epoch_lock,
                taken,
                plan,
                timed_gate,
                links,
            },
            &mut waiting,
            order,
            stop,
            hook,
        )
    }

    /// The epoch, under exclusion: its journal lock shared, which the grant keeps, so no `end` can come between the
    /// decision and the grant. A transition waiting or in progress, or no epoch begun, is refused.
    fn enter_epoch(&self) -> Result<LeaseFd, AdmissionError> {
        let journal_dir = self.roots.epoch.journal_dir();
        if journal::drain_pending(journal_dir)? {
            return Err(AdmissionError::TransitionPending);
        }
        match journal::lock_shared(journal_dir) {
            Ok(Some(l)) => Ok(l),
            Ok(None) => Err(AdmissionError::TransitionInProgress),
            // never begun: no journal lock file, so no epoch
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                Err(AdmissionError::NotCommitted(Status::NoEpoch))
            }
            Err(e) => Err(e.into()),
        }
    }

    /// Publishes a ticket for `scope` under the queue mutex, sweeping dead tickets and grant records first.
    fn enqueue(
        &self,
        scope: &Scope,
        deadline: Instant,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Waiting<'_>, AdmissionError> {
        for dir in [self.roots.queue_dir(), self.roots.grants_dir()] {
            ensure_dir(&dir)?;
        }
        let mutex = self.mutex(deadline, stop)?;
        queue::sweep(&self.roots.queue_dir())?;
        crate::authority::sweep_grants(&self.roots.grants_dir())?;
        let ticket = queue::create(&self.roots.queue_dir(), scope)?;
        drop(mutex);
        Ok(Waiting {
            roots: &self.roots,
            ticket: Some(ticket),
        })
    }

    /// With every lock of `g.scope` taken: writes the record and removes the ticket under the mutex, then makes the
    /// grant and has each remote anchor write its record and open its claim socket.
    fn grant_taken(
        &self,
        g: Granting,
        waiting: &mut Waiting,
        order: Order,
        stop: &mut dyn FnMut() -> bool,
        hook: Hook,
    ) -> Result<Grant, AdmissionError> {
        let Granting {
            id,
            epoch_id,
            scope,
            epoch_lock,
            taken,
            plan,
            timed_gate,
            links,
        } = g;
        // The record, and the ticket's removal, under the mutex.
        let mutex = self.mutex(order.deadline(), stop)?;
        if let Order::CheckShare = order {
            // The first pass only avoided an unnecessary GPU try. Decide here,
            // with the peer GPU and queue mutex held. An exclusive waiter that
            // died during the round trip cannot hide an eligible older ticket.
            // If it leaves after this decision the share is not revoked.
            if journal::drain_pending(self.roots.epoch.journal_dir())? {
                return Err(AdmissionError::TransitionPending);
            }
            let seq = waiting.ticket.as_ref().expect("still queued").seq;
            if let Some(blocker) =
                queue::check_blocker(&self.roots.queue_dir(), seq, &scope, self.roots.all_hosts())?
            {
                return Err(AdmissionError::Timeout {
                    waiting_for: format!("ticket {blocker}"),
                });
            }
        }
        let record = self.write_record(&id, &epoch_id, &scope, &epoch_lock, &taken, &plan)?;
        if let Some(t) = waiting.ticket.take() {
            t.leave(true);
        }
        drop(mutex);
        drop(timed_gate);
        step(hook, AdmitStep::Recorded)?;
        let path = self.roots.grant_path(&id);
        // The grant's descriptors live above the numbers children get them at, so handing them over never
        // overwrites one with another, whatever the parent's table looks like.
        let high = |l: LeaseFd| l.dup_above(FD_PARENT_MIN);
        let timed = taken.timed.map(high).transpose()?;
        let gpus = taken
            .gpus
            .into_iter()
            .map(|(h, l)| Ok((h, high(l)?)))
            .collect::<io::Result<Vec<_>>>()?;
        let (generation, shm, fill) = match plan {
            Plan::None => (None, Vec::new(), None),
            Plan::Attach { generation, .. } => (Some(generation), taken.users, None),
            Plan::Fill {
                generation,
                key,
                hosts,
            } => {
                let mut states = Vec::new();
                let mut parts = Vec::new();
                for FillHost {
                    roots,
                    state,
                    users,
                } in hosts
                {
                    states.push((roots.host(), state));
                    parts.push((roots, users));
                }
                let boot = self.epoch.boot().clone();
                (
                    Some(generation),
                    states,
                    Some(FillGrant { key, parts, boot }),
                )
            }
        };
        let shm = shm
            .into_iter()
            .map(|(h, l)| Ok((h, high(l)?)))
            .collect::<io::Result<Vec<_>>>()?;
        let mut grant = Grant {
            id,
            epoch_id,
            scope,
            path: Some(path),
            record: Some(high(record)?),
            epoch: Some(high(epoch_lock)?),
            timed,
            gpus,
            shm,
            generation,
            fill,
            all_hosts: self.roots.all_hosts(),
            reserved: Mutex::new(Vec::new()),
            links,
            next_token: 0,
        };
        if !grant.links.is_empty() {
            // a failure drops the grant: its record goes, and the anchors end with their links
            for link in &mut grant.links {
                link.grant()?;
            }
            step(hook, AdmitStep::RemoteGranted)?;
        }
        Ok(grant)
    }

    /// The queue mutex, polled until `deadline`.
    fn mutex(
        &self,
        deadline: Instant,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<LeaseFd, AdmissionError> {
        let path = self.roots.mutex_path();
        loop {
            if let Some(m) = queue::try_mutex(&path)? {
                return Ok(m);
            }
            if stop() {
                return Err(AdmissionError::Stopped);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(AdmissionError::Timeout {
                    waiting_for: "the queue mutex".into(),
                });
            }
            std::thread::sleep(POLL.min(left));
        }
    }

    /// Tries every lock of `scope` at once: the timed lock, then the local GPUs ascending, then an attach's segment
    /// users locks (each proved live, [`validate_attached`]), then the remote GPUs through `links` (sorted by host).
    /// `Err` names what was busy; everything taken in this try is dropped, the remote GPUs through their anchors. For
    /// timed exclusive the gate stays held in `timed_gate` once taken, so new checks queue behind this request. A
    /// link's failure is an error, and so is an attach's generation that is not live ([`AdmissionError::SegmentGone`]).
    pub(crate) fn try_take(
        &self,
        scope: &Scope,
        timed_gate: &mut Option<LeaseFd>,
        links: &mut [AnchorLink],
        plan: &Plan,
    ) -> Result<Result<Taken, String>, AdmissionError> {
        let mut got = Taken::default();
        let busy = |what: &str| Ok(Err(what.to_owned()));
        match scope.timed {
            Timed::None => {}
            Timed::Shared => {
                // a check holds the gate shared only while it takes the lock
                let Some(gate) = LeaseFd::try_lock(&self.roots.timed_gate(), Mode::Shared)? else {
                    return busy("the timed gate");
                };
                let Some(timed) = LeaseFd::try_lock(&self.roots.timed_lock, Mode::Shared)? else {
                    return busy(TIMED_BUSY);
                };
                drop(gate);
                got.timed = Some(timed);
            }
            Timed::Exclusive => {
                if timed_gate.is_none() {
                    *timed_gate = LeaseFd::try_lock(&self.roots.timed_gate(), Mode::Exclusive)?;
                    if timed_gate.is_none() {
                        return busy("the timed gate");
                    }
                }
                let Some(timed) = LeaseFd::try_lock(&self.roots.timed_lock, Mode::Exclusive)?
                else {
                    return busy(TIMED_BUSY);
                };
                got.timed = Some(timed);
            }
        }
        for host in scope.hosts.iter() {
            // a remote host has no path here; its anchor tries it below
            let Some(path) = self.roots.gpu_lock(host) else {
                continue;
            };
            let Some(gpu) = LeaseFd::try_lock(path, Mode::Exclusive)? else {
                return busy(&format!("gpu {host}"));
            };
            got.gpus.push((host, gpu));
        }
        // Before any remote try, so a generation that is gone needs no remote rollback. The users lock held
        // exclusively (a draining holder, a fill's momentary proof, or a moment's copy of either in a forked child) is
        // waited for like any busy lock: the next try finds the generation live, or gone.
        if let Plan::Attach {
            generation,
            epoch,
            hosts,
        } = plan
        {
            let gone = || AdmissionError::SegmentGone {
                generation: generation.clone(),
            };
            for r in hosts {
                let Some(users) = try_users_shared(r).map_err(|_| gone())? else {
                    return busy(&format!("the segment users of host {}", r.host()));
                };
                let ad = validate_attached(users.as_raw_fd(), generation, epoch, r, Peer::Attach)
                    .map_err(|_| gone())?;
                if ad.hosts().bits() & scope.hosts.bits() != scope.hosts.bits() {
                    return Err(gone());
                }
                got.users.push((r.host(), users));
            }
        }
        for i in 0..links.len() {
            let tried = links[i].try_part()?;
            if tried == Tried::Taken {
                continue;
            }
            for taken in &mut links[..i] {
                taken.drop_gpu()?;
            }
            return match (tried, plan) {
                (Tried::Gone(_), Plan::Attach { generation, .. }) => {
                    Err(AdmissionError::SegmentGone {
                        generation: generation.clone(),
                    })
                }
                (Tried::Gone(what), _) => Err(RemoteError {
                    host: links[i].host(),
                    why: format!("gone without a segment: {what}"),
                }
                .into()),
                (Tried::Busy(what), _) => busy(&what),
                (Tried::Taken, _) => unreachable!("continued above"),
            };
        }
        Ok(Ok(got))
    }

    /// An attach's check before it enqueues: every local host of `scope` advertises `generation` of `epoch`, covering
    /// the scope (a remote host's anchor checked it at `Hello`). Creates nothing.
    fn attach_plan(
        &self,
        scope: &Scope,
        generation: &str,
        epoch: &str,
    ) -> Result<Plan, AdmissionError> {
        let mut hosts = Vec::new();
        for h in scope
            .hosts
            .iter()
            .filter(|h| self.roots.gpu_lock(*h).is_some())
        {
            let roots = self.roots.segment(h)?;
            let why = match read_advert(&roots) {
                Ok(Some(ad))
                    if ad.generation == generation
                        && ad.epoch == epoch
                        && ad.hosts().bits() & scope.hosts.bits() == scope.hosts.bits() =>
                {
                    hosts.push(roots);
                    continue;
                }
                Ok(Some(ad)) => format!(
                    "host {h} advertises generation {} of epoch {} for hosts {:#b}",
                    ad.generation,
                    ad.epoch,
                    ad.hosts().bits()
                ),
                Ok(None) => format!("host {h} advertises no generation"),
                Err(e) => format!("host {h}: {e}"),
            };
            return Err(AdmissionError::NoSegment(why));
        }
        Ok(Plan::Attach {
            generation: generation.into(),
            epoch: epoch.into(),
            hosts,
        })
    }

    /// A fill's segment locks, before it enqueues (holding only the epoch lock): polls every 20 ms until every host's
    /// state and users locks are free at once, the local ones here and the remote ones through their anchors (a
    /// replace asks `replace`'s holders to release at every poll, so a holder that publishes late is asked too). Then
    /// every host removes a dead generation's files under both, lets the users lock go and keeps the state lock (the
    /// remote hosts on `CommitSegment`). The new generation is `generation`.
    #[allow(clippy::too_many_arguments)]
    fn fill_plan(
        &self,
        scope: &Scope,
        key: &str,
        replace: Option<&str>,
        generation: String,
        links: &mut [AnchorLink],
        deadline: Instant,
        stop: &mut dyn FnMut() -> bool,
        hook: Hook,
    ) -> Result<Plan, AdmissionError> {
        let roots = scope
            .hosts
            .iter()
            .filter(|h| self.roots.gpu_lock(*h).is_some())
            .map(|h| self.roots.segment(h))
            .collect::<Result<Vec<_>, _>>()?;
        let held = loop {
            if let Some(g) = replace {
                // whatever the answers: the locks below decide
                for r in &roots {
                    let _ = request_release(r, g);
                }
                for link in links.iter_mut() {
                    link.release(g)?;
                }
            }
            let waiting_for = match try_segments(&roots, links, replace)? {
                Ok(held) => break held,
                Err(what) => what,
            };
            if stop() {
                return Err(AdmissionError::Stopped);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(AdmissionError::Timeout { waiting_for });
            }
            std::thread::sleep(POLL.min(left));
        };
        let mut hosts = Vec::new();
        for (roots, state, users) in held {
            reclaim_stale(&roots, &state, &users)?;
            // the proof is complete: with the state lock held no holder is left to admit a new user
            let users = users.identity()?;
            hosts.push(FillHost {
                roots,
                state,
                users,
            });
        }
        for link in links.iter_mut() {
            link.commit_segment()?;
        }
        step(hook, AdmitStep::SegmentTaken)?;
        Ok(Plan::Fill {
            generation,
            key: key.into(),
            hosts,
        })
    }

    /// Makes the grant record (temporary file, locked, then renamed); call with the queue mutex held.
    #[allow(clippy::too_many_arguments)]
    fn write_record(
        &self,
        id: &str,
        epoch_id: &str,
        scope: &Scope,
        epoch_lock: &LeaseFd,
        taken: &Taken,
        plan: &Plan,
    ) -> Result<LeaseFd, AdmissionError> {
        let dir = self.roots.grants_dir();
        let temp = dir.join(format!(
            "{}{}.{}",
            queue::TEMP,
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&temp)?;
        let lease = LeaseFd::try_lock_file(file, &temp, Mode::Exclusive)?
            .ok_or_else(|| io::Error::other("a new record was locked by someone else"))?;
        let placed = (|| -> io::Result<()> {
            let me = lease.identity()?;
            let journal_lock = self.roots.epoch.journal_dir().join(journal::JOURNAL_LOCK);
            let mut locks = vec![LockRec::new(
                LockRole::Epoch,
                None,
                &journal_lock,
                epoch_lock.identity()?,
                Mode::Shared,
            )];
            if let Some(t) = &taken.timed {
                locks.push(LockRec::new(
                    LockRole::Timed,
                    None,
                    &self.roots.timed_lock,
                    t.identity()?,
                    t.mode(),
                ));
            }
            for (h, g) in &taken.gpus {
                let path = self.roots.gpu_lock(*h).expect("a local host of the roots");
                locks.push(LockRec::new(
                    LockRole::Gpu,
                    Some(*h),
                    path,
                    g.identity()?,
                    Mode::Exclusive,
                ));
            }
            let generation = match plan {
                Plan::None => None,
                Plan::Attach { generation, .. } => {
                    for (h, u) in &taken.users {
                        locks.push(LockRec::new(
                            LockRole::ShmUsers,
                            Some(*h),
                            &self.roots.segment_users_lock(*h),
                            u.identity()?,
                            Mode::Shared,
                        ));
                    }
                    Some(generation.clone())
                }
                Plan::Fill {
                    generation, hosts, ..
                } => {
                    for f in hosts {
                        let h = f.roots.host();
                        locks.push(LockRec::new(
                            LockRole::ShmState,
                            Some(h),
                            &self.roots.segment_state_lock(h),
                            f.state.identity()?,
                            Mode::Exclusive,
                        ));
                    }
                    Some(generation.clone())
                }
            };
            let rec = GrantRecord {
                version: VERSION,
                grant_id: id.to_owned(),
                epoch_id: epoch_id.to_owned(),
                boot: self.epoch.boot().to_string(),
                hosts: scope.hosts.bits(),
                remote_hosts: scope.hosts.bits() & self.roots.remote_hosts(),
                timed: queue::timed_name(scope.timed).to_owned(),
                shm: scope.shm,
                generation,
                lock_host: self.roots.lock_host,
                record_dev: me.dev,
                record_ino: me.ino,
                locks,
            };
            use std::io::Write;
            let mut f = lease.file();
            f.write_all(&rec.encode())?;
            fs::rename(&temp, self.roots.grant_path(id))
        })();
        match placed {
            Ok(()) => Ok(lease),
            Err(e) => {
                let _ = fs::remove_file(&temp);
                Err(e.into())
            }
        }
    }

    /// The tickets now in the queue, by sequence number: what they ask for (`None`: unreadable) and whether their
    /// owner lives. For the process tests.
    #[doc(hidden)]
    pub fn queue_snapshot(&self) -> io::Result<Vec<QueueEntry>> {
        let dir = self.roots.queue_dir();
        // only a queue directory proven absent is an empty queue; one that cannot be looked at is an error
        match fs::symlink_metadata(&dir) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e),
            Ok(_) => {}
        }
        Ok(queue::list(&dir)?
            .into_iter()
            .map(|Listed { seq, scope, live }| (seq, scope, live))
            .collect())
    }

    /// The grant records now in the admission directory (names that are grant ids), each with whether a holder keeps
    /// it (its exclusive lock is held; probed with a shared lock taken and dropped at once, so a held record is never
    /// downgraded) and what it says. Liveness is the lock's, so a record that does not read whole is still listed,
    /// with its liveness and why its contents are unknown ([`GrantInfo::record`]); a record that cannot be opened or
    /// probed fails the whole snapshot. Read only, for `leoctl status`: a record proves nothing to its reader
    /// ([`crate::verify`] does).
    pub fn grants_snapshot(&self) -> io::Result<Vec<GrantInfo>> {
        let dir = self.roots.grants_dir();
        let entries = match fs::read_dir(&dir) {
            Ok(e) => e,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e),
        };
        let mut out = Vec::new();
        for entry in entries {
            let path = entry?.path();
            let Some(id) = path
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|n| valid_id(n))
                .map(str::to_owned)
            else {
                continue;
            };
            let f = match crate::lease_fd::open_existing(&path) {
                Ok(f) => f,
                // removed since the listing: its grant ended
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };
            let record = match crate::authority::read_record(f.as_raw_fd())
                .map_err(|e| e.to_string())
                .and_then(|b| GrantRecord::decode(&b))
            {
                Ok(rec) if rec.grant_id != id => Err(format!("it names grant {}", rec.grant_id)),
                Ok(rec) => Ok(GrantSummary {
                    epoch: rec.epoch_id.clone(),
                    hosts: rec.hosts(),
                    timed: rec.timed(),
                    shm: rec.shm,
                }),
                Err(why) => Err(why),
            };
            let live = !crate::gpu::try_flock_op(&f, &path, libc::LOCK_SH)?;
            out.push(GrantInfo { id, live, record });
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(out)
    }
}

/// One grant record as [`Admission::grants_snapshot`] found it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrantInfo {
    /// The record's name.
    pub id: String,
    /// A holder keeps the record locked: the grant lives. Known whatever the record's contents.
    pub live: bool,
    /// What the record says, or why that is unknown (it does not read whole, or names another grant).
    pub record: Result<GrantSummary, String>,
}

/// What a grant record says of its grant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrantSummary {
    pub epoch: String,
    pub hosts: HostSet,
    pub timed: Timed,
    pub shm: Shm,
}

/// The form of a segment request for `scope` (all hosts of the roots: `all`), checked before anything is touched.
fn check_segment_request(
    req: &SegmentRequest,
    scope: &Scope,
    all: HostSet,
) -> Result<(), AdmissionError> {
    let bad = |why: &str| Err(AdmissionError::InvalidScope(why.into()));
    match req {
        SegmentRequest::Attach { generation } if !valid_id(generation) => {
            bad("a malformed generation")
        }
        SegmentRequest::Attach { .. } => Ok(()),
        SegmentRequest::Fill { key } | SegmentRequest::Replace { key, .. }
            if !valid_sha256(key) =>
        {
            bad("a malformed key")
        }
        SegmentRequest::Replace { generation, .. } if !valid_id(generation) => {
            bad("a malformed generation")
        }
        _ if scope.hosts != all || scope.timed != Timed::Exclusive => {
            bad("a fill covers every host with the timed lock exclusive")
        }
        _ => Ok(()),
    }
}

/// The segment locks a fill holds before it is recorded: per host, the roots, the state lock and the users lock, both
/// exclusively.
type SegmentLocks = Vec<(SegmentRoots, LeaseFd, LeaseFd)>;

/// One all-or-nothing try of every host's segment state and users locks, exclusively: the local `roots` here, then the
/// remote hosts through `links` (`TrySegment`; `DropSegment` gives them back when a later host fails). `Err` names what
/// to wait for. A busy state lock whose advertised generation answers its handshake is a live generation: `Resident`
/// for a fill, `Replaced` for a replace of another one (`replace`). Any other busy state lock (a fill in progress, a
/// holder that drains or has not published) is waited for.
fn try_segments(
    roots: &[SegmentRoots],
    links: &mut [AnchorLink],
    replace: Option<&str>,
) -> Result<Result<SegmentLocks, String>, AdmissionError> {
    let live = |generation: String, key: String, host: u32| match replace {
        None => Err(AdmissionError::Resident { generation, key }),
        Some(g) if g != generation => Err(AdmissionError::Replaced { generation }),
        Some(_) => Ok(Err(format!("the segment holder of host {host}"))),
    };
    let mut got = Vec::new();
    for r in roots {
        match try_take_segment(r)? {
            Take::Taken { state, users } => got.push((r.clone(), state, users)),
            Take::UsersBusy => {
                return Ok(Err(format!("the segment users of host {}", r.host())));
            }
            Take::StateBusy => {
                drop(got);
                if let Ok(Some(ad)) = read_advert(r)
                    && handshake(r, &ad.generation, &ad.epoch, Peer::Probe).is_ok()
                {
                    return live(ad.generation, ad.key, r.host());
                }
                return Ok(Err(format!("the segment holder of host {}", r.host())));
            }
        }
    }
    for i in 0..links.len() {
        let outcome = links[i].try_segment()?;
        if outcome == SegmentTry::Taken {
            continue;
        }
        drop(got);
        for taken in &mut links[..i] {
            taken.drop_segment()?;
        }
        return match outcome {
            SegmentTry::Busy(what) => Ok(Err(what)),
            SegmentTry::Resident { generation, key } => live(generation, key, links[i].host()),
            SegmentTry::Taken => unreachable!("continued above"),
        };
    }
    Ok(Ok(got))
}
/// Makes `dir` (0700) when missing; a symbolic link or a file there is refused.
fn ensure_dir(dir: &Path) -> Result<(), AdmissionError> {
    match fs::symlink_metadata(dir) {
        Ok(md) if md.file_type().is_dir() => Ok(()),
        Ok(_) => Err(AdmissionError::Unusable(format!(
            "{} is not a directory",
            dir.display()
        ))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            match fs::DirBuilder::new().mode(0o700).create(dir) {
                Err(e) if e.kind() != io::ErrorKind::AlreadyExists => Err(e.into()),
                _ => Ok(()),
            }
        }
        Err(e) => Err(e.into()),
    }
}

/// A grant: the epoch's journal lock (shared), the timed lock when the scope has one, the GPU lock of each of its
/// local hosts, the segment lock of each of its local hosts (an attach's users lock shared, a fill's state lock
/// exclusive), the grant record, and the links to the anchors of its remote hosts. Dropping it closes them; the
/// grant lives on as long as any child that inherited the descriptors ([`Grant::inherit_into`]) does, however the
/// launcher ends, and a remote host's part as long as a holder there that claimed it ([`Grant::offer`]) does.
#[derive(Debug)]
pub struct Grant {
    id: String,
    epoch_id: String,
    scope: Scope,
    path: Option<PathBuf>,
    record: Option<LeaseFd>,
    epoch: Option<LeaseFd>,
    timed: Option<LeaseFd>,
    gpus: Vec<(u32, LeaseFd)>,
    /// Per local host, ascending: an attach's users lock (shared) or a fill's state lock (exclusive).
    shm: Vec<(u32, LeaseFd)>,
    generation: Option<String>,
    /// A fill's: what [`Grant::into_residents`] needs besides the locks.
    fill: Option<FillGrant>,
    all_hosts: HostSet,
    /// Placeholders on the free numbers of the children's descriptor range, made by the first
    /// [`Grant::inherit_into`].
    reserved: Mutex<Vec<OwnedFd>>,
    /// One per remote host of the scope, ascending.
    links: Vec<AnchorLink>,
    next_token: u64,
}

/// A fill grant's key and, per local host (ascending, as the state locks), its segment roots and the identity of the
/// users lock it proved free.
#[derive(Debug)]
struct FillGrant {
    key: String,
    parts: Vec<(SegmentRoots, Identity)>,
    /// The epoch's boot session, which the parts' advertisements carry.
    boot: crate::BootId,
}

impl Grant {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn epoch_id(&self) -> &str {
        &self.epoch_id
    }

    pub fn scope(&self) -> Scope {
        self.scope
    }

    /// The segment generation an attach is bound to, or a fill's new one.
    pub fn generation(&self) -> Option<&str> {
        self.generation.as_deref()
    }

    /// A fill's grant becomes the new generation's parts on its local hosts (ascending), all at once and only here:
    /// the record, the timed lock and the GPU locks close, and each part keeps a copy of the epoch lock (shared) and
    /// its host's state lock. A fill grant runs no command ([`Grant::inherit_into`] refuses it), so these are the only
    /// parts of the generation. Any other grant is `Unsupported`, and is dropped.
    ///
    /// With remote hosts, call it only once every remote host's part is claimed and acknowledged
    /// ([`Grant::wait_handoff`] says `Acked`): dropping the grant ends its anchors, and with them any offer not yet
    /// claimed (that host then gets no part of the generation; its state lock is let go with the anchor).
    pub fn into_residents(mut self) -> Result<Vec<ResidentPart>, AdmissionError> {
        let Some(fill) = self.fill.take() else {
            return Err(AdmissionError::Unsupported(
                "only a fill grant becomes resident parts",
            ));
        };
        let epoch = self.epoch.take().expect("a live grant");
        let generation = self.generation.clone().expect("a fill has a generation");
        let (epoch_id, hosts) = (self.epoch_id.clone(), self.scope.hosts);
        let states = std::mem::take(&mut self.shm);
        drop(self);
        let mut parts = Vec::new();
        for ((_, state), (roots, users)) in states.into_iter().zip(fill.parts) {
            parts.push(ResidentPart::new(
                roots,
                &generation,
                &epoch_id,
                hosts,
                &fill.key,
                epoch.try_clone()?,
                state,
                users,
                fill.boot.clone(),
            )?);
        }
        Ok(parts)
    }

    /// Makes `cmd`'s child hold the grant: the record at 100, the epoch lock at 101, the timed lock at 102 (when
    /// held), host `h`'s GPU lock at `110 + h` and an attach's users lock of host `h` at `142 + h`, and sets `LEO_LEASE`
    /// to the grant id. A fill grant runs no command: it is refused (`Unsupported`), as its state locks stay with this
    /// process ([`Grant::into_residents`]) and a child would keep its timed and GPU locks past that. The legacy markers are
    /// exported only where they are true: `LEO_TIMED_LOCK=held` when the grant holds the timed lock, and
    /// `LEO_GPU_LOCK=held` only for the legacy footprint (every host, timed exclusive); otherwise they are removed
    /// from the child's environment, so an old-tree check or test does not take the grant for the whole machine.
    /// No gate, ticket or mutex is ever passed. Keep the grant alive until `spawn` returns.
    ///
    /// The grant's own descriptors are numbered above the range the child gets (they are moved there when the grant
    /// is made), so the numbers cannot collide whatever the parent has open. The first call also fills the free
    /// numbers of that range with placeholders, so the standard library's close-on-exec error pipe of `spawn`
    /// (the lowest free number) cannot land on a number a descriptor is about to be placed at.
    pub fn inherit_into(&self, cmd: &mut Command) -> Result<(), AdmissionError> {
        if self.fill.is_some() {
            return Err(AdmissionError::Unsupported("a fill grant runs no command"));
        }
        self.reserve_range();
        fn held(fd: &Option<LeaseFd>) -> &LeaseFd {
            fd.as_ref().expect("a live grant")
        }
        held(&self.record).inherit_into(cmd, FD_RECORD);
        held(&self.epoch).inherit_into(cmd, FD_EPOCH);
        if let Some(t) = &self.timed {
            t.inherit_into(cmd, FD_TIMED);
        }
        for (h, g) in &self.gpus {
            g.inherit_into(cmd, FD_GPU + *h as i32);
        }
        for (h, u) in &self.shm {
            u.inherit_into(cmd, FD_SHM + *h as i32);
        }
        cmd.env(LEASE_ENV, &self.id);
        let marker = |cmd: &mut Command, name: &str, value: &str, on: bool| {
            if on {
                cmd.env(name, value);
            } else {
                cmd.env_remove(name);
            }
        };
        let timed = self.scope.timed != Timed::None;
        marker(cmd, TIMED_LOCK_ENV, TIMED_LOCK_HELD, timed);
        let legacy = self.scope.timed == Timed::Exclusive && self.scope.hosts == self.all_hosts;
        marker(cmd, GPU_LOCK_ENV, GPU_LOCK_HELD, legacy);
        Ok(())
    }

    fn reserve_range(&self) {
        let mut reserved = self.reserved.lock().unwrap_or_else(|e| e.into_inner());
        if reserved.is_empty() {
            *reserved = reserve_child_range();
        }
    }

    /// Offers remote host `host`'s part of the grant to one `lease-exec` process there: the capability (lease,
    /// epoch, host and a new single-use token, whose SHA-256 alone goes to the anchor) is claimable once, within
    /// `claim_within`. Hand it to the process on its standard input.
    pub fn offer(&mut self, host: u32, claim_within: Duration) -> Result<Offer, RemoteError> {
        self.next_token += 1;
        let token_id = self.next_token;
        let (id, epoch) = (self.id.clone(), self.epoch_id.clone());
        self.link(host)?.offer(&id, &epoch, token_id, claim_within)
    }

    /// Tests whether the original remote grant link responds now. This does not fence a change after the
    /// reply and cannot be used in place of the remote claimant's descriptor proof.
    pub fn probe_remote(&mut self, host: u32) -> Result<(), RemoteError> {
        self.link(host)?.probe()
    }
    /// What became of offer `token_id` on host `host`, waiting until `deadline` for it. A failed link, no outcome in
    /// time, or descriptors sent without an acknowledgement are [`Handoff::Unknown`]: a claimant may hold the lease.
    pub fn wait_handoff(&mut self, host: u32, token_id: u64, deadline: Instant) -> Handoff {
        match self.link(host) {
            Ok(link) => link.outcome(token_id, deadline),
            Err(e) => Handoff::Unknown(e.why),
        }
    }

    /// Withdraws offer `token_id` on host `host`: [`Handoff::Cancelled`], or what had become of it already.
    pub fn cancel(&mut self, host: u32, token_id: u64) -> Handoff {
        match self.link(host) {
            Ok(link) => link.cancel(token_id),
            Err(e) => Handoff::Unknown(e.why),
        }
    }

    fn link(&mut self, host: u32) -> Result<&mut AnchorLink, RemoteError> {
        self.links
            .iter_mut()
            .find(|l| l.host() == host)
            .ok_or_else(|| RemoteError {
                host,
                why: "not a remote host of the grant".into(),
            })
    }

    /// Every descriptor the grant holds (record, epoch lock, timed lock, GPU locks, an attach's users locks; never a
    /// fill's state locks), for the process tests that send them over a socket.
    #[doc(hidden)]
    pub fn leases(&self) -> Vec<&LeaseFd> {
        let mut out: Vec<&LeaseFd> = self.record.iter().chain(&self.epoch).collect();
        out.extend(self.timed.iter());
        out.extend(self.gpus.iter().map(|(_, l)| l));
        if self.fill.is_none() {
            out.extend(self.shm.iter().map(|(_, l)| l));
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn record(&self) -> &LeaseFd {
        self.record.as_ref().expect("a live grant")
    }

    /// The descriptor this process holds for `slot`, as the children would inherit it.
    #[cfg(test)]
    pub(crate) fn fd_for(&self, slot: crate::authority::Slot) -> Option<std::os::fd::RawFd> {
        use crate::authority::Slot;
        match slot {
            Slot::Record => self.record.as_ref(),
            Slot::Epoch => self.epoch.as_ref(),
            Slot::Timed => self.timed.as_ref(),
            Slot::Gpu(h) => self.gpus.iter().find(|(g, _)| *g == h).map(|(_, l)| l),
            Slot::Shm(h) => self.shm.iter().find(|(g, _)| *g == h).map(|(_, l)| l),
            Slot::Lease => None,
        }
        .map(AsRawFd::as_raw_fd)
    }
}

impl Drop for Grant {
    fn drop(&mut self) {
        // the anchors end their own part; holders that claimed it keep theirs
        for link in &mut self.links {
            link.done();
        }
        self.links.clear();
        self.timed = None;
        self.gpus.clear();
        self.shm.clear();
        self.epoch = None;
        self.record = None;
        // The last holder of the record removes it, holding the probe so no one else takes the lock meanwhile; a
        // child that still holds the description keeps the record.
        if let Some(path) = self.path.take()
            && let Ok(f) = crate::lease_fd::open_existing(&path)
            && let Ok(true) = crate::gpu::try_flock_op(&f, &path, libc::LOCK_EX)
        {
            let _ = fs::remove_file(&path);
        }
    }
}

/// Placeholders (`/dev/null`) on the free numbers of the range children get descriptors at (100 up to the last segment
/// number), so the standard library's close-on-exec error pipe of `spawn` (the lowest free number) cannot land on
/// a number a descriptor is about to be placed at. Best effort: it stops at the first failure.
pub(crate) fn reserve_child_range() -> Vec<OwnedFd> {
    let mut reserved = Vec::new();
    let Ok(null) = fs::File::open("/dev/null") else {
        return reserved;
    };
    loop {
        // SAFETY: F_DUPFD_CLOEXEC on a descriptor this function owns; the result is checked and owned below.
        let fd = unsafe { libc::fcntl(null.as_raw_fd(), libc::F_DUPFD_CLOEXEC, FD_RECORD) };
        if fd < 0 {
            return reserved;
        }
        // SAFETY: fd is a fresh descriptor nobody else owns.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        if fd.as_raw_fd() >= FD_SHM + MAX_HOSTS as RawFd {
            return reserved; // above the range: not needed
        }
        reserved.push(fd);
    }
}
