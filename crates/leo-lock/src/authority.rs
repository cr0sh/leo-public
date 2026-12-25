//! What a process under a grant can prove about it, and the decisions for work nested inside a grant.
//!
//! A grant ([`crate::Grant`]) leaves a record `<admission dir>/grants/<grant id>` (JSON, at most 4 KiB, 0600) that
//! its holder keeps locked exclusively, and hands its children the record, the shared epoch lock and the locks it
//! took as descriptors at fixed numbers ([`crate::Grant::inherit_into`]) together with `LEO_LEASE=<grant id>`.
//! [`verify`] never trusts the environment or an inode number alone. Each check needs one of these:
//!
//! - the descriptor holds the lock ([`holds_exclusive`]: it is the very open file description that took it), or
//! - the record agrees with the committed epoch (id and boot) and with the descriptors' identities.
//!
//! Recorded identities are device and inode. The epoch lock and a shared timed lock are checked by
//! [`holds_shared`]: the lock is held by someone, and asking for the shared lock on the descriptor succeeds (the
//! held mode again, which changes nothing). The proof is of lock ownership and epoch binding, not of passage through
//! the admission queue. A grant with remote hosts names them in the record (`remote_hosts`) and holds no lock for them
//! here: their part is proved on their own host ([`crate::verify_remote`]), and [`verify`] checks the local slots.
//!
//! Residual risk: both probes open the file afresh to find out whether the lock is free; a free lock the probe takes
//! is released again at once, but a request racing the real holder's last close may find the lock free, and `flock`
//! on the checked descriptor then takes it for real (the process then does hold the lock). A shared check cannot
//! tell an inherited description from a fresh one while shared holders exist: a fresh descriptor passes and thereby
//! genuinely holds a shared lock, keeping the file locked (the epoch busy) until it closes. A description holding
//! the only shared lock passes an exclusive check by being upgraded for the same reason.
//!
//! A segment slot (`Slot::Shm(h)`, users shared for an attach, state exclusive for a fill) is checked the same way.
//! Owning the users lock is not attachment, so an attach record is verified only while its generation is live: under
//! the shared lock, the host's advertisement still names the generation and the epoch with the recorded locks, and
//! the generation's holder answers its handshake ([`crate::segment`]); else `SegmentGone`. [`Authority::shm_held`]
//! lists the local hosts whose lock was proved; a remote host never appears in it.

use std::fs;
use std::io;
use std::os::fd::RawFd;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::admission::Admission;
use crate::identity::Identity;
use crate::journal;
use crate::lease_fd::{Mode, open_existing, open_lock_file};
use crate::queue::parse_timed;
use crate::scope::{HostSet, Shm, Timed};

/// The environment variable that names the grant a process runs under.
pub const LEASE_ENV: &str = "LEO_LEASE";

/// Descriptor numbers a grant's children inherit.
pub(crate) const FD_RECORD: RawFd = 100;
pub(crate) const FD_EPOCH: RawFd = 101;
pub(crate) const FD_TIMED: RawFd = 102;
/// `FD_GPU + host` is host `host`'s GPU lock.
pub(crate) const FD_GPU: RawFd = 110;
/// `FD_SHM + host` is host `host`'s segment lock: the users lock shared for an attach, the state lock exclusive for
/// a fill. Hosts are below 32, so the numbers end at 173, below the range a grant parks its own descriptors in.
pub const FD_SHM: RawFd = 142;
/// The offer channel's number in the command of a `leoctl acquire` under a lease: one end of a Unix socket pair
/// whose other end the acquire process serves (it holds the grant and its anchor links, and answers a request for
/// a remote host's part with an offer's capability). Holding the descriptor is the capability to ask; free among the
/// numbers above.
pub const FD_OFFER: RawFd = 103;
/// Names [`FD_OFFER`] in the command's environment.
pub const OFFER_ENV: &str = "LEO_LEASE_OFFER";

/// The largest record accepted.
const MAX_SIZE: usize = 4096;
pub(crate) const VERSION: u32 = 1;

/// A lock a grant holds, by role.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Slot {
    Record,
    Epoch,
    Timed,
    Gpu(u32),
    /// A remote host's lease lock, at the epoch lock's number (a remote holder has no epoch lock).
    Lease,
    /// Host `h`'s segment lock (`h` below 32).
    Shm(u32),
}

impl Slot {
    pub(crate) fn fd(self) -> RawFd {
        match self {
            Slot::Record => FD_RECORD,
            Slot::Epoch | Slot::Lease => FD_EPOCH,
            Slot::Timed => FD_TIMED,
            Slot::Gpu(h) => FD_GPU + h as RawFd,
            Slot::Shm(h) => FD_SHM + h as RawFd,
        }
    }

    pub(crate) fn name(self) -> String {
        match self {
            Slot::Record => "record".into(),
            Slot::Epoch => "epoch".into(),
            Slot::Timed => "timed".into(),
            Slot::Gpu(h) => format!("gpu {h}"),
            Slot::Lease => "lease".into(),
            Slot::Shm(h) => format!("shm {h}"),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum LockRole {
    Epoch,
    Timed,
    Gpu,
    /// A remote host's lease lock.
    Lease,
    /// A host's segment users lock.
    #[serde(rename = "shm-users")]
    ShmUsers,
    /// A host's segment state lock.
    #[serde(rename = "shm-state")]
    ShmState,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum LockMode {
    Shared,
    Exclusive,
}

impl From<Mode> for LockMode {
    fn from(m: Mode) -> Self {
        match m {
            Mode::Shared => LockMode::Shared,
            Mode::Exclusive => LockMode::Exclusive,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LockRec {
    pub role: LockRole,
    /// The host of a GPU lock.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host: Option<u32>,
    pub path: String,
    pub dev: u64,
    pub ino: u64,
    pub mode: LockMode,
}

impl LockRec {
    pub(crate) fn new(
        role: LockRole,
        host: Option<u32>,
        path: &Path,
        id: Identity,
        mode: Mode,
    ) -> Self {
        LockRec {
            role,
            host,
            path: path.to_str().expect("checked: UTF-8").to_owned(),
            dev: id.dev,
            ino: id.ino,
            mode: mode.into(),
        }
    }

    pub(crate) fn identity(&self) -> Identity {
        Identity {
            dev: self.dev,
            ino: self.ino,
        }
    }
}

/// The grant record file.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GrantRecord {
    pub version: u32,
    pub grant_id: String,
    pub epoch_id: String,
    pub boot: String,
    /// The host bits the grant holds.
    pub hosts: u32,
    /// The hosts among them that are remote, held by their anchors; absent when none.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub remote_hosts: u32,
    /// `none`, `shared` or `exclusive`.
    pub timed: String,
    /// What the grant does with the segment; absent (`none`) when nothing.
    #[serde(default, skip_serializing_if = "is_no_shm")]
    pub shm: Shm,
    /// The segment generation the grant attaches to or fills; present exactly when `shm` is not `none`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<String>,
    pub lock_host: u32,
    /// The record file's own device and inode.
    pub record_dev: u64,
    pub record_ino: u64,
    pub locks: Vec<LockRec>,
}

impl GrantRecord {
    pub(crate) fn encode(&self) -> Vec<u8> {
        serde_json::to_vec(self).expect("a record serializes")
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<GrantRecord, String> {
        if bytes.len() > MAX_SIZE {
            return Err(format!("{} bytes", bytes.len()));
        }
        let rec: GrantRecord = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        rec.check()?;
        Ok(rec)
    }

    fn check(&self) -> Result<(), String> {
        if self.version != VERSION {
            return Err(format!("version {}", self.version));
        }
        for id in [&self.grant_id, &self.epoch_id] {
            if !journal::valid_id(id) {
                return Err(format!("bad id {id:?}"));
            }
        }
        let hosts = HostSet::new(self.hosts).ok_or("no hosts")?;
        if self.remote_hosts & !self.hosts != 0 {
            return Err("remote hosts outside the hosts".into());
        }
        let timed = parse_timed(&self.timed).ok_or("bad timed mode")?;
        let mut want = vec![(LockRole::Epoch, None, LockMode::Shared)];
        match timed {
            Timed::None => {}
            Timed::Shared => want.push((LockRole::Timed, None, LockMode::Shared)),
            Timed::Exclusive => want.push((LockRole::Timed, None, LockMode::Exclusive)),
        }
        // a remote host's locks are held by its anchor, not recorded here
        let local = || hosts.iter().filter(|h| self.remote_hosts >> h & 1 == 0);
        want.extend(local().map(|h| (LockRole::Gpu, Some(h), LockMode::Exclusive)));
        match (self.shm, &self.generation) {
            (Shm::None, None) => {}
            (Shm::None, Some(_)) => return Err("a generation without a segment".into()),
            (_, None) => return Err("a segment without a generation".into()),
            (Shm::Attach, Some(g)) | (Shm::Fill, Some(g)) if !journal::valid_id(g) => {
                return Err(format!("bad generation {g:?}"));
            }
            (Shm::Attach, Some(_)) => {
                want.extend(local().map(|h| (LockRole::ShmUsers, Some(h), LockMode::Shared)))
            }
            (Shm::Fill, Some(_)) => {
                if timed != Timed::Exclusive {
                    return Err("a fill needs the timed lock exclusively".into());
                }
                want.extend(local().map(|h| (LockRole::ShmState, Some(h), LockMode::Exclusive)));
            }
        }
        let have: Vec<_> = self
            .locks
            .iter()
            .map(|l| (l.role, l.host, l.mode))
            .collect();
        if have != want {
            return Err("the locks do not match the scope".into());
        }
        Ok(())
    }

    pub(crate) fn hosts(&self) -> HostSet {
        HostSet::new(self.hosts).expect("checked")
    }

    pub(crate) fn timed(&self) -> Timed {
        parse_timed(&self.timed).expect("checked")
    }

    pub(crate) fn lock(&self, role: LockRole, host: Option<u32>) -> Option<&LockRec> {
        self.locks.iter().find(|l| l.role == role && l.host == host)
    }
}

/// Why a process cannot show a grant.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum AuthorityError {
    #[error("this process does not run under a lease")]
    NotUnderLease,
    #[error("{LEASE_ENV} is not a grant id")]
    BadId,
    #[error("the descriptor of the {0} lock is not open")]
    Missing(String),
    #[error("the {0} lock is not held by this process's descriptor")]
    NotOwned(String),
    #[error("the grant record is unusable: {0}")]
    BadRecord(String),
    #[error("the grant belongs to an epoch that is not the committed one: {0}")]
    StaleEpoch(String),
    #[error("the segment generation is not live: {0}")]
    SegmentGone(String),
    #[error("reading the lease state failed: {0}")]
    Io(String),
}

impl From<io::Error> for AuthorityError {
    fn from(e: io::Error) -> Self {
        AuthorityError::Io(e.to_string())
    }
}

/// What [`verify`] proved.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Authority {
    pub grant_id: String,
    pub epoch_id: String,
    pub hosts: HostSet,
    pub timed: Timed,
    /// What the grant does with the segment.
    pub shm: Shm,
    /// The segment generation the grant is bound to; `Some` exactly when `shm` is not `none`.
    pub generation: Option<String>,
    /// The hosts whose segment lock (users shared for an attach, state exclusive for a fill) this process's own
    /// descriptor holds, ascending; for an attach, each also with its generation proved live at the time of the
    /// check. A remote host is never listed: its part is proved on its own host.
    pub shm_held: Vec<u32>,
}

fn is_no_shm(s: &Shm) -> bool {
    *s == Shm::None
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// The state of a descriptor number: its identity, or `None` when it is not open.
pub(crate) fn fd_identity(fd: RawFd) -> Option<Identity> {
    // SAFETY: stat is plain data; fstat writes it for a descriptor number that may not be open (then it fails).
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: fstat on a number is harmless; the result is checked.
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        return None;
    }
    Some(Identity {
        dev: st.st_dev as u64,
        ino: st.st_ino as u64,
    })
}

/// The descriptor `fd_of` gives for `slot`, and its identity; `Missing` when there is none or it is not open.
pub(crate) fn open_slot(
    fd_of: &dyn Fn(Slot) -> Option<RawFd>,
    slot: Slot,
) -> Result<(RawFd, Identity), AuthorityError> {
    let fd = fd_of(slot).ok_or_else(|| AuthorityError::Missing(slot.name()))?;
    let identity = fd_identity(fd).ok_or_else(|| AuthorityError::Missing(slot.name()))?;
    Ok((fd, identity))
}

/// Requires that the name `path` is the file of `identity` now (`NotOwned(slot)` otherwise, also when it is gone).
pub(crate) fn require_at(
    identity: Identity,
    path: &Path,
    slot: Slot,
) -> Result<(), AuthorityError> {
    match Identity::at(path) {
        Ok(at) if at == identity => Ok(()),
        Ok(_) => Err(AuthorityError::NotOwned(slot.name())),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Err(AuthorityError::NotOwned(slot.name())),
        Err(e) => Err(e.into()),
    }
}

/// `flock(fd, op | LOCK_NB)`: true when it succeeded, false when the lock is busy.
fn flock_nb(fd: RawFd, op: libc::c_int) -> io::Result<bool> {
    loop {
        // SAFETY: flock on a descriptor number; the result is checked.
        if unsafe { libc::flock(fd, op | libc::LOCK_NB) } == 0 {
            return Ok(true);
        }
        let e = io::Error::last_os_error();
        match e.raw_os_error() {
            Some(libc::EWOULDBLOCK) => return Ok(false),
            Some(libc::EINTR) => {}
            _ => return Err(e),
        }
    }
}

/// Whether the open file description behind `fd` holds the exclusive lock on the file at `path`.
///
/// A fresh description tries the lock first: when it gets it the lock was free, so `fd` does not hold it (the probe
/// is released again). Otherwise someone holds it, and asking for the same exclusive lock on `fd` succeeds only
/// when that someone is `fd`'s own description (locking again in the held mode changes nothing); another holder
/// makes it fail. Nothing here unlocks. See the module doc for the residual race.
pub(crate) fn holds_exclusive(fd: RawFd, path: &Path) -> io::Result<bool> {
    let probe = open_existing(path)?;
    if crate::gpu::try_flock_op(&probe, path, libc::LOCK_EX)? {
        return Ok(false);
    }
    drop(probe);
    flock_nb(fd, libc::LOCK_EX)
}

/// Whether anyone holds the lock at `path` (a fresh description cannot take it exclusively).
fn is_locked(path: &Path) -> io::Result<bool> {
    let probe = open_lock_file(path, false)?;
    Ok(!crate::gpu::try_flock_op(&probe, path, libc::LOCK_EX)?)
}

/// Whether the open file description behind `fd` holds a shared lock on the file at `path`: someone holds the lock
/// (a fresh description cannot take it exclusively), and asking for the shared lock on `fd` succeeds. Asking in the
/// held mode changes nothing; a description that holds nothing gets the shared lock when no one holds it
/// exclusively, so a fresh descriptor passes while shared holders exist, and then genuinely holds a shared lock (it
/// keeps the file locked until it closes). An exclusive holder makes the call fail. Never used for a lock the
/// grant holds exclusively, which a shared request would downgrade.
pub(crate) fn holds_shared(fd: RawFd, path: &Path) -> io::Result<bool> {
    if !is_locked(path)? {
        return Ok(false);
    }
    flock_nb(fd, libc::LOCK_SH)
}

/// Reads at most [`MAX_SIZE`] bytes of the record through the descriptor, from the start.
pub(crate) fn read_record(fd: RawFd) -> io::Result<Vec<u8>> {
    let mut buf = vec![0u8; MAX_SIZE + 1];
    let mut got = 0;
    while got < buf.len() {
        // SAFETY: pread into the unfilled part of a buffer of that length.
        let n = unsafe {
            libc::pread(
                fd,
                buf[got..].as_mut_ptr().cast(),
                buf.len() - got,
                got as libc::off_t,
            )
        };
        match n {
            0 => break,
            n if n > 0 => got += n as usize,
            _ => {
                let e = io::Error::last_os_error();
                if e.kind() != io::ErrorKind::Interrupted {
                    return Err(e);
                }
            }
        }
    }
    buf.truncate(got);
    Ok(buf)
}

/// [`verify_from`] on the process's own environment and descriptor numbers.
pub fn verify(admission: &Admission) -> Result<Authority, AuthorityError> {
    let env = match std::env::var_os(LEASE_ENV) {
        None => None,
        Some(v) => Some(v.into_string().map_err(|_| AuthorityError::BadId)?),
    };
    verify_from(admission, env.as_deref(), &|slot| Some(slot.fd()))
}

/// Checks the grant `lease_env` names against the descriptors `fd_of` gives (`None`: no such descriptor), the
/// record on disk, the journal and the lock files; see the module doc.
pub(crate) fn verify_from(
    admission: &Admission,
    lease_env: Option<&str>,
    fd_of: &dyn Fn(Slot) -> Option<RawFd>,
) -> Result<Authority, AuthorityError> {
    let roots = admission.roots();
    // the journal lock checked below and the journal read must be one epoch's
    crate::admission::same_epoch(admission.epoch(), roots)
        .map_err(|e| AuthorityError::StaleEpoch(e.to_string()))?;
    let id = lease_env.ok_or(AuthorityError::NotUnderLease)?;
    if !journal::valid_id(id) {
        return Err(AuthorityError::BadId);
    }
    let open = |slot: Slot| open_slot(fd_of, slot);
    let not_owned = |slot: Slot| AuthorityError::NotOwned(slot.name());

    // The record: the descriptor is the very file at the name, and holds its lock.
    let (record_fd, record_id) = open(Slot::Record)?;
    let record_path = roots.grant_path(id);
    require_at(record_id, &record_path, Slot::Record)?;
    let rec = GrantRecord::decode(&read_record(record_fd)?).map_err(AuthorityError::BadRecord)?;
    if rec.grant_id != id || (rec.record_dev, rec.record_ino) != (record_id.dev, record_id.ino) {
        return Err(AuthorityError::BadRecord(
            "the record names another file".into(),
        ));
    }
    if !holds_exclusive(record_fd, &record_path)? {
        return Err(not_owned(Slot::Record));
    }
    if rec.lock_host != roots.lock_host()
        || rec.hosts().iter().any(|h| h >= roots.host_count())
        || rec.remote_hosts != rec.hosts & roots.remote_hosts()
    {
        return Err(AuthorityError::BadRecord(
            "the record is for other roots".into(),
        ));
    }

    // The epoch: the shared lock is the journal's own, and the journal is the committed epoch of the record.
    let (epoch_fd, epoch_id) = open(Slot::Epoch)?;
    let journal_lock = roots.epoch().journal_dir().join(journal::JOURNAL_LOCK);
    let recorded = rec.lock(LockRole::Epoch, None).expect("checked");
    if Identity::at(&journal_lock).ok() != Some(epoch_id)
        || recorded.identity() != epoch_id
        || !holds_shared(epoch_fd, &journal_lock)?
    {
        return Err(not_owned(Slot::Epoch));
    }
    // A committed managed epoch bound to exactly these roots: a guard-only epoch or one of other roots verifies
    // nothing, whatever its locks.
    let epoch = admission.epoch();
    match crate::admission::bound_epoch(epoch, roots) {
        Ok((committed, _)) if committed == rec.epoch_id && epoch.boot().as_str() == rec.boot => {}
        Ok((committed, _)) => {
            return Err(AuthorityError::StaleEpoch(format!(
                "the record is of epoch {}, the committed one is {committed}",
                rec.epoch_id
            )));
        }
        Err(e) => return Err(AuthorityError::StaleEpoch(e.to_string())),
    }

    // The locks: each descriptor is the recorded file, at the configured path, and holds its lock.
    if rec.timed() != Timed::None {
        let (fd, identity) = open(Slot::Timed)?;
        let want = rec.lock(LockRole::Timed, None).expect("checked");
        let path = roots.timed_lock();
        if want.identity() != identity || Identity::at(path).ok() != Some(identity) {
            return Err(not_owned(Slot::Timed));
        }
        let held = match rec.timed() {
            Timed::Exclusive => holds_exclusive(fd, path)?,
            _ => holds_shared(fd, path)?,
        };
        if !held {
            return Err(not_owned(Slot::Timed));
        }
    }
    // a remote host's part is its anchor's and its holders' there, proved on that host
    for h in rec
        .hosts()
        .iter()
        .filter(|h| rec.remote_hosts >> h & 1 == 0)
    {
        let slot = Slot::Gpu(h);
        let (fd, identity) = open(slot)?;
        let want = rec.lock(LockRole::Gpu, Some(h)).expect("checked");
        let path = roots
            .gpu_lock(h)
            .expect("checked: a local host of the roots");
        if want.identity() != identity
            || Identity::at(path).ok() != Some(identity)
            || !holds_exclusive(fd, path)?
        {
            return Err(not_owned(slot));
        }
    }
    // the segment: the same, per local host, for the one lock the mode names
    let mut shm_held = Vec::new();
    if rec.shm != Shm::None {
        let (role, path_of): (LockRole, &dyn Fn(u32) -> std::path::PathBuf) = match rec.shm {
            Shm::Attach => (LockRole::ShmUsers, &|h| roots.segment_users_lock(h)),
            _ => (LockRole::ShmState, &|h| roots.segment_state_lock(h)),
        };
        for h in rec
            .hosts()
            .iter()
            .filter(|h| rec.remote_hosts >> h & 1 == 0)
        {
            let slot = Slot::Shm(h);
            let (fd, identity) = open(slot)?;
            let want = rec.lock(role, Some(h)).expect("checked");
            let path = path_of(h);
            let intact = want.identity() == identity && Identity::at(&path).ok() == Some(identity);
            let held = intact
                && match rec.shm {
                    Shm::Attach => holds_shared(fd, &path)?,
                    _ => holds_exclusive(fd, &path)?,
                };
            if !held {
                return Err(not_owned(slot));
            }
            shm_held.push(h);
        }
    }
    // an attach: the generation is live under the lock just proved, on every local host
    if rec.shm == Shm::Attach {
        let generation = rec.generation.as_deref().expect("checked");
        for &h in &shm_held {
            let live = crate::segment::SegmentRoots::new(h, &roots.segment_dir(h))
                .map_err(|e| e.to_string())
                .and_then(|seg| {
                    let fd = fd_of(Slot::Shm(h)).expect("proved above");
                    crate::segment::validate_attached(
                        fd,
                        generation,
                        &rec.epoch_id,
                        &seg,
                        crate::segment::Peer::Probe,
                    )
                    .map_err(|e| e.to_string())
                });
            if let Err(why) = live {
                return Err(AuthorityError::SegmentGone(format!("host {h}: {why}")));
            }
        }
    }
    Ok(Authority {
        grant_id: rec.grant_id.clone(),
        epoch_id: rec.epoch_id.clone(),
        hosts: rec.hosts(),
        timed: rec.timed(),
        shm: rec.shm,
        generation: rec.generation.clone(),
        shm_held,
    })
}

/// Work started inside a grant.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Nested {
    /// A check (`tools/timed-lock.pl`): takes the timed lock shared.
    Check,
    /// A GPU test process on host `h`: takes the GPU test lock.
    GpuTest(u32),
}

/// What nested work does.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NestedDecision {
    /// Not under a lease: the legacy behaviour applies.
    NotUnderLease,
    /// Under a verified grant that covers the work: take nothing for it.
    Nested,
    /// Refuse before taking any lock.
    Refused(String),
}

/// [`nested_from`] on the process's own environment and descriptor numbers.
pub fn nested(admission: &Admission, work: Nested) -> NestedDecision {
    let env = std::env::var_os(LEASE_ENV).map(|v| v.to_string_lossy().into_owned());
    nested_from(admission, work, env.as_deref(), &|slot| Some(slot.fd()))
}

pub(crate) fn nested_from(
    admission: &Admission,
    work: Nested,
    lease_env: Option<&str>,
    fd_of: &dyn Fn(Slot) -> Option<RawFd>,
) -> NestedDecision {
    let auth = match verify_from(admission, lease_env, fd_of) {
        Ok(a) => a,
        Err(AuthorityError::NotUnderLease) => return NestedDecision::NotUnderLease,
        Err(e) => return NestedDecision::Refused(e.to_string()),
    };
    match work {
        Nested::Check if auth.timed == Timed::None => NestedDecision::Refused(
            "a check under a lease must hold the timed lock: it would take it after the GPU".into(),
        ),
        Nested::Check => NestedDecision::Nested,
        Nested::GpuTest(h) if auth.hosts.contains(h) => NestedDecision::Nested,
        Nested::GpuTest(h) => {
            NestedDecision::Refused(format!("the lease does not cover host {h}'s GPU"))
        }
    }
}

/// Under a lease: whether this process's descriptors hold the GPU lock at `path` (a GPU test nests then: it takes
/// `<path>.run`, not the lock its own lease holds). The record at [`FD_RECORD`] (a lock host's grant record or a
/// remote host's record) must be the file it names, held by that descriptor, and must name the GPU lock at `path`;
/// the descriptor of that lock's slot must be the recorded file at `path` and hold it. This proves ownership, not
/// the epoch binding ([`verify`] does that), which is enough to nest. `Err` says why not.
pub fn lease_gpu(path: &Path) -> Result<(), String> {
    lease_gpu_from(path, &|slot| Some(slot.fd()))
}

pub(crate) fn lease_gpu_from(
    path: &Path,
    fd_of: &dyn Fn(Slot) -> Option<RawFd>,
) -> Result<(), String> {
    let (record_fd, record_id) = open_slot(fd_of, Slot::Record).map_err(|e| e.to_string())?;
    let bytes = read_record(record_fd).map_err(|e| e.to_string())?;
    let (named, locks) = match GrantRecord::decode(&bytes) {
        Ok(r) => ((r.record_dev, r.record_ino), r.locks),
        Err(_) => match crate::wire::RemoteRecord::decode(&bytes) {
            Ok(r) => ((r.record_dev, r.record_ino), r.locks),
            Err(why) => return Err(AuthorityError::BadRecord(why).to_string()),
        },
    };
    if named != (record_id.dev, record_id.ino) {
        return Err(AuthorityError::BadRecord("the record names another file".into()).to_string());
    }
    let record_path = fd_path(record_fd).map_err(|e| e.to_string())?;
    require_at(record_id, &record_path, Slot::Record).map_err(|e| e.to_string())?;
    if !holds_exclusive(record_fd, &record_path).map_err(|e| e.to_string())? {
        return Err(AuthorityError::NotOwned(Slot::Record.name()).to_string());
    }
    let want = path.to_str().ok_or("the GPU lock path is not UTF-8")?;
    let Some(rec) = locks
        .iter()
        .find(|l| l.role == LockRole::Gpu && l.path == want)
    else {
        return Err(format!("the lease holds no GPU lock at {}", path.display()));
    };
    let slot = Slot::Gpu(rec.host.ok_or("a GPU lock without a host")?);
    let (fd, identity) = open_slot(fd_of, slot).map_err(|e| e.to_string())?;
    if rec.identity() != identity
        || Identity::at(path).ok() != Some(identity)
        || !holds_exclusive(fd, path).map_err(|e| e.to_string())?
    {
        return Err(AuthorityError::NotOwned(slot.name()).to_string());
    }
    Ok(())
}

/// The path the kernel has for the file of `fd` (`F_GETPATH`).
fn fd_path(fd: RawFd) -> io::Result<std::path::PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    let mut buf = vec![0u8; libc::PATH_MAX as usize];
    // SAFETY: F_GETPATH writes a NUL-terminated path of at most PATH_MAX bytes into the buffer.
    if unsafe { libc::fcntl(fd, libc::F_GETPATH, buf.as_mut_ptr()) } < 0 {
        return Err(io::Error::last_os_error());
    }
    let n = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
    Ok(std::ffi::OsStr::from_bytes(&buf[..n]).into())
}

/// Removes grant records nobody holds, and temporaries (call with the queue mutex held: records are made under
/// it, so a temporary found then belongs to a dead creator).
pub(crate) fn sweep_grants(dir: &Path) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let remove = match name.to_str() {
            Some(n) if n.starts_with(crate::queue::TEMP) => true,
            Some(n) if journal::valid_id(n) => match open_existing(&path) {
                Ok(f) => crate::gpu::try_flock_op(&f, &path, libc::LOCK_EX)?,
                Err(e) if e.kind() == io::ErrorKind::NotFound => false,
                Err(e) => return Err(e),
            },
            _ => false,
        };
        if remove {
            match fs::remove_file(&path) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                _ => {}
            }
        }
    }
    Ok(())
}
