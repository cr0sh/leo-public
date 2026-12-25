//! `lease-exec`: claims one remote host's part of a lease from its anchor ([`crate::serve`]) over the host's own
//! Unix socket, proves the descriptors it gets, acknowledges them, and only then lets the command run.
//!
//! The job passes the [`Capability`] (lease, epoch, host, single-use token) on standard input, never in arguments.
//! [`claim`] then:
//!
//! 1. refuses in a process that already runs under a lease (`LEO_LEASE` is set);
//! 2. connects to `<lease dir>/sock/<lease id>` (none, or no one listening: no offer) and checks the peer is the same
//!    user;
//! 3. sends the claim and receives the record, the lease lock, the GPU lock and, for a lease with a segment, its lock
//!    (an attach's users lock, a fill's state lock) as one descriptor message;
//! 4. moves them above every number a child gets one at and proves them ([`verify_remote`]; for an attach that
//!    includes its generation being live);
//! 5. acknowledges, and waits for the anchor's go.
//!
//! Any failure before the go closes everything; the command never runs. [`Claimed::command`] then makes the
//! command (which the caller `exec`s) hold the record at descriptor 100, the lease lock at 101, the GPU lock at
//! `110 + host` and an attach's users lock at `142 + host`, with `LEO_LEASE` set to the lease id and the legacy
//! markers removed. A fill's state lock never goes to a command: [`Claimed::into_resident`] makes the host's part
//! of the generation from it, once.
//!
//! [`verify_remote`] is the remote host's counterpart of [`crate::verify`]: the record is the file at
//! `grants/<lease id>` and its descriptor holds the exclusive lock, names this host, and records the lease lock, the
//! GPU lock and the segment lock that the descriptors are and hold (`lease.lock` shared, the GPU exclusively, the
//! users lock shared or the state lock exclusively). An attach also needs its generation live under the users lock
//! (`SegmentGone` otherwise). It cannot check that the epoch is still the committed one (the remote host has no
//! journal); the epoch end's fence guarantees that no holder outlives its epoch.

use std::io;
use std::ops::ControlFlow;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::process::Command;
use std::time::{Duration, Instant};

use crate::admission::{FD_PARENT_MIN, reserve_child_range};
use crate::anchor::{AnchorRoots, own_uid, peer_uid};
use crate::authority::{
    AuthorityError, FD_EPOCH, FD_GPU, FD_RECORD, FD_SHM, LEASE_ENV, LockRole, Slot,
    holds_exclusive, holds_shared, open_slot, read_record, require_at,
};
use crate::gpu::GPU_LOCK_ENV;
use crate::identity::Identity;
use crate::journal::valid_id;
use crate::lease_fd::{LeaseFd, Mode, recv_leases};
use crate::queue::parse_timed;
use crate::scope::{HostSet, Shm, Timed};
use crate::segment::{Peer, ResidentPart, validate_attached};
use crate::timed::TIMED_LOCK_ENV;
use crate::wire::{
    Capability, ClaimMsg, ClaimReply, FrameError, Refusal, RemoteRecord, no_sigpipe, read_frame,
    write_frame,
};

/// Why a claim gave nothing.
#[derive(Debug, thiserror::Error)]
pub enum ClaimError {
    #[error("this process already runs under a lease")]
    Nested,
    #[error("no offer is open for this lease")]
    NoOffer,
    #[error("the anchor refused: {0:?}")]
    Refused(Refusal),
    #[error("the descriptors do not prove the lease: {0}")]
    NotVerified(AuthorityError),
    #[error("the anchor did not confirm the handoff")]
    NoGo,
    #[error("the anchor broke the protocol: {0}")]
    Protocol(String),
    /// [`Claimed::into_resident`] of a claim that is not a fill's, or a part that could not be made.
    #[error("no resident part: {0}")]
    NotResident(String),
    #[error("stopped at a simulated crash point")]
    Interrupted,
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// Points of [`claim_hooked`] where a test can act or stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExecStep {
    /// Connected to the anchor; nothing sent.
    Connected,
    /// The claim is sent; nothing received.
    ClaimSent,
    /// The descriptors are received; not verified or acknowledged.
    FdsReceived,
    /// The acknowledgement is sent; the go is not read.
    AckSent,
}

impl ExecStep {
    const ALL: [ExecStep; 4] = [
        ExecStep::Connected,
        ExecStep::ClaimSent,
        ExecStep::FdsReceived,
        ExecStep::AckSent,
    ];
}

/// The names of every hook point of [`claim_hooked`], in order, for the process tests.
#[doc(hidden)]
pub fn exec_step_names() -> Vec<String> {
    ExecStep::ALL.iter().map(|s| format!("{s:?}")).collect()
}

type Hook<'h> = &'h mut dyn FnMut(ExecStep) -> ControlFlow<()>;

/// What [`verify_remote`] proved.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RemoteAuthority {
    pub lease: String,
    pub epoch: String,
    /// The host the holder is on.
    pub host: u32,
    /// Every host of the lease.
    pub hosts: HostSet,
    pub timed: Timed,
    /// What the lease does with this host's segment.
    pub shm: Shm,
    /// The segment generation the lease is bound to; `Some` exactly when `shm` is not none.
    pub generation: Option<String>,
}

/// A host's part of a lease, claimed and confirmed: the record, the lease lock, the GPU lock and the segment lock,
/// numbered above every number a child gets one at.
#[derive(Debug)]
pub struct Claimed {
    authority: RemoteAuthority,
    record: LeaseFd,
    gpu: LeaseFd,
    /// An attach's users lock (shared) or a fill's state lock (exclusive).
    segment: Option<LeaseFd>,
    /// A fill's key and the users lock it proved free, from the record.
    fill: Option<(String, Identity)>,
    roots: AnchorRoots,
    reserved: Vec<OwnedFd>,
    /// Declared last, so it closes after the GPU and segment locks: a fence that waits for the lease lock then finds
    /// them free, rather than busy for a moment.
    lease_lock: LeaseFd,
}

impl Claimed {
    pub fn authority(&self) -> &RemoteAuthority {
        &self.authority
    }

    /// The descriptor this process holds for `slot`, as the command would inherit it.
    #[cfg(test)]
    pub(crate) fn fd_for(&self, slot: Slot) -> Option<RawFd> {
        match slot {
            Slot::Record => Some(self.record.as_raw_fd()),
            Slot::Lease => Some(self.lease_lock.as_raw_fd()),
            Slot::Gpu(h) if h == self.authority.host => Some(self.gpu.as_raw_fd()),
            Slot::Shm(h) if h == self.authority.host => {
                self.segment.as_ref().map(|l| l.as_raw_fd())
            }
            _ => None,
        }
    }

    /// Makes `cmd`'s child hold the claim: the record at 100, the lease lock at 101, the GPU lock at `110 + host` and
    /// an attach's users lock at `142 + host` (a fill's state lock stays here: see [`Claimed::into_resident`]), with
    /// `LEO_LEASE` set to the lease id and the legacy markers (`LEO_TIMED_LOCK`, `LEO_GPU_LOCK`) removed: the
    /// remote host has no timed lock, and its GPU alone is not the legacy footprint. The first call fills the free
    /// numbers of the children's range with placeholders, as [`crate::Grant::inherit_into`] does.
    pub fn command(&mut self, cmd: &mut Command) {
        if self.reserved.is_empty() {
            self.reserved = reserve_child_range();
        }
        let host = self.authority.host as RawFd;
        self.record.inherit_into(cmd, FD_RECORD);
        self.lease_lock.inherit_into(cmd, FD_EPOCH);
        self.gpu.inherit_into(cmd, FD_GPU + host);
        if self.authority.shm == Shm::Attach
            && let Some(users) = &self.segment
        {
            users.inherit_into(cmd, FD_SHM + host);
        }
        cmd.env(LEASE_ENV, &self.authority.lease)
            .env_remove(TIMED_LOCK_ENV)
            .env_remove(GPU_LOCK_ENV);
    }

    /// A fill's claim becomes this host's part of the new generation, once and only here (the anchor offers a fill's
    /// part once, and no command gets its state lock): the record and the GPU lock close; the part keeps the lease
    /// lock (shared) and the state lock. Any other claim is `NotResident`, and is dropped.
    pub fn into_resident(self) -> Result<ResidentPart, ClaimError> {
        let not = |why: String| ClaimError::NotResident(why);
        let (Some((key, users)), Some(state)) = (self.fill, self.segment) else {
            return Err(not("not a fill's claim".into()));
        };
        let seg = self.roots.segment().map_err(|e| not(e.to_string()))?;
        let a = self.authority;
        ResidentPart::new(
            seg,
            a.generation.as_deref().expect("a fill has a generation"),
            &a.epoch,
            a.hosts,
            &key,
            self.lease_lock,
            state,
            users,
            crate::BootId::current().map_err(|e| not(e.to_string()))?,
        )
        .map_err(|e| not(e.to_string()))
    }
}

/// Claims the offer `cap` names from the anchor of `roots`' host; each read and write waits at most the time left until
/// `deadline` when the claim starts. See the module doc.
pub fn claim(
    roots: &AnchorRoots,
    cap: &Capability,
    deadline: Instant,
) -> Result<Claimed, ClaimError> {
    let nested = std::env::var_os(LEASE_ENV).is_some();
    claim_with(roots, cap, deadline, nested, &mut |_| {
        ControlFlow::Continue(())
    })
}

/// [`claim`] with `nested` given and a hook asked at each step (by name, as in [`exec_step_names`]); `Break` stops
/// there, with everything received closed. For the process tests.
#[doc(hidden)]
pub fn claim_hooked(
    roots: &AnchorRoots,
    cap: &Capability,
    deadline: Instant,
    nested: bool,
    mut hook: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<Claimed, ClaimError> {
    claim_with(roots, cap, deadline, nested, &mut |s| {
        hook(&format!("{s:?}"))
    })
}

fn step(hook: &mut Hook, s: ExecStep) -> Result<(), ClaimError> {
    match hook(s) {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(()) => Err(ClaimError::Interrupted),
    }
}

fn claim_with(
    roots: &AnchorRoots,
    cap: &Capability,
    deadline: Instant,
    nested: bool,
    mut hook: Hook,
) -> Result<Claimed, ClaimError> {
    if nested {
        return Err(ClaimError::Nested);
    }
    let mut conn = match UnixStream::connect(roots.sock_path(&cap.lease)) {
        Ok(c) => c,
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
            ) =>
        {
            return Err(ClaimError::NoOffer);
        }
        Err(e) => return Err(e.into()),
    };
    let left = deadline
        .saturating_duration_since(Instant::now())
        .max(Duration::from_millis(1));
    conn.set_read_timeout(Some(left))?;
    conn.set_write_timeout(Some(left))?;
    no_sigpipe(conn.as_raw_fd());
    if peer_uid(&conn)? != own_uid() {
        return Err(ClaimError::Refused(Refusal::Peer));
    }
    step(&mut hook, ExecStep::Connected)?;
    write_frame(
        &mut conn,
        &ClaimMsg::Claim {
            lease: cap.lease.clone(),
            epoch: cap.epoch.clone(),
            host: cap.host,
            token: cap.token.clone(),
        },
    )?;
    step(&mut hook, ExecStep::ClaimSent)?;
    let shm = match read_frame(&mut conn) {
        Ok(ClaimReply::Handoff { shm }) => shm,
        Ok(ClaimReply::Refused {
            reason: Refusal::NoOffer,
        })
        // the anchor ended (its lease is over) before it took the claim
        | Err(FrameError::Eof) => return Err(ClaimError::NoOffer),
        Ok(ClaimReply::Refused { reason }) => return Err(ClaimError::Refused(reason)),
        Ok(ClaimReply::Go) => return Err(ClaimError::Protocol("a go before the handoff".into())),
        Err(e) => return Err(ClaimError::Protocol(e.to_string())),
    };
    let mut modes = vec![Mode::Exclusive, Mode::Shared, Mode::Exclusive];
    match shm {
        Shm::None => {}
        Shm::Attach => modes.push(Mode::Shared),
        Shm::Fill => modes.push(Mode::Exclusive),
    }
    let got = recv_leases(&conn, &modes)?;
    step(&mut hook, ExecStep::FdsReceived)?;
    let mut high = got
        .iter()
        .map(|l| l.dup_above(FD_PARENT_MIN))
        .collect::<io::Result<Vec<_>>>()?
        .into_iter();
    drop(got);
    let (record, lease_lock, gpu) = (
        high.next().expect("received"),
        high.next().expect("received"),
        high.next().expect("received"),
    );
    let segment = high.next();
    let fd_of = |slot: Slot| match slot {
        Slot::Record => Some(record.as_raw_fd()),
        Slot::Lease => Some(lease_lock.as_raw_fd()),
        Slot::Gpu(h) if h == roots.host() => Some(gpu.as_raw_fd()),
        Slot::Shm(h) if h == roots.host() => segment.as_ref().map(|l| l.as_raw_fd()),
        _ => None,
    };
    let (authority, rec) = verify_remote_record(roots, Some(&cap.lease), &fd_of, Peer::Attach)
        .map_err(ClaimError::NotVerified)?;
    if authority.epoch != cap.epoch {
        return Err(ClaimError::NotVerified(AuthorityError::StaleEpoch(
            format!(
                "the record is of epoch {}, the capability names {}",
                authority.epoch, cap.epoch
            ),
        )));
    }
    if authority.shm != shm {
        return Err(ClaimError::Protocol(
            "the handoff's segment mode is not the record's".into(),
        ));
    }
    let fill = match (rec.key, rec.users) {
        (Some(key), Some((dev, ino))) => Some((key, Identity { dev, ino })),
        _ => None,
    };
    if write_frame(&mut conn, &ClaimMsg::Ack).is_err() {
        return Err(ClaimError::NoGo);
    }
    step(&mut hook, ExecStep::AckSent)?;
    match read_frame(&mut conn) {
        Ok(ClaimReply::Go) => Ok(Claimed {
            authority,
            record,
            lease_lock,
            gpu,
            segment,
            fill,
            roots: roots.clone(),
            reserved: Vec::new(),
        }),
        _ => Err(ClaimError::NoGo),
    }
}

/// [`verify_remote_from`] on the process's own environment and descriptor numbers.
pub fn verify_remote(roots: &AnchorRoots) -> Result<RemoteAuthority, AuthorityError> {
    let env = match std::env::var_os(LEASE_ENV) {
        None => None,
        Some(v) => Some(v.into_string().map_err(|_| AuthorityError::BadId)?),
    };
    verify_remote_from(roots, env.as_deref(), &|slot| Some(slot.fd()))
}

/// Checks the lease `lease_env` names against the descriptors `fd_of` gives (`Slot::Record`, `Slot::Lease`,
/// `Slot::Gpu(host)`, with a segment `Slot::Shm(host)`), the host's record on disk and its lock files; see the module
/// doc.
pub(crate) fn verify_remote_from(
    roots: &AnchorRoots,
    lease_env: Option<&str>,
    fd_of: &dyn Fn(Slot) -> Option<RawFd>,
) -> Result<RemoteAuthority, AuthorityError> {
    verify_remote_record(roots, lease_env, fd_of, Peer::Probe).map(|(a, _)| a)
}

/// [`verify_remote_from`], and the record it proved; an attach's handshake goes as `peer` (`lease-exec` before its
/// acknowledgement attaches, a plain verification only looks).
fn verify_remote_record(
    roots: &AnchorRoots,
    lease_env: Option<&str>,
    fd_of: &dyn Fn(Slot) -> Option<RawFd>,
    peer: Peer,
) -> Result<(RemoteAuthority, RemoteRecord), AuthorityError> {
    let id = lease_env.ok_or(AuthorityError::NotUnderLease)?;
    if !valid_id(id) {
        return Err(AuthorityError::BadId);
    }
    let not_owned = |slot: Slot| AuthorityError::NotOwned(slot.name());

    // The record: the very file at the name, holding its lock, of this lease and this host.
    let (record_fd, record_id) = open_slot(fd_of, Slot::Record)?;
    let record_path = roots.record_path(id);
    require_at(record_id, &record_path, Slot::Record)?;
    let rec = RemoteRecord::decode(&read_record(record_fd)?).map_err(AuthorityError::BadRecord)?;
    if rec.lease != id || (rec.record_dev, rec.record_ino) != (record_id.dev, record_id.ino) {
        return Err(AuthorityError::BadRecord(
            "the record names another file".into(),
        ));
    }
    if !holds_exclusive(record_fd, &record_path)? {
        return Err(not_owned(Slot::Record));
    }
    if rec.host != roots.host() {
        return Err(AuthorityError::BadRecord(format!(
            "the record is for host {}, this is host {}",
            rec.host,
            roots.host()
        )));
    }

    // The lease lock and the GPU lock: each descriptor is the recorded file, at the configured path, holding it.
    let checks = [
        (Slot::Lease, LockRole::Lease, roots.lease_lock()),
        (
            Slot::Gpu(rec.host),
            LockRole::Gpu,
            roots.gpu_lock().to_owned(),
        ),
    ];
    for (slot, role, path) in checks {
        let (fd, identity) = open_slot(fd_of, slot)?;
        // the files first: a probe of the lock may take it on a descriptor of another file
        let at =
            rec.lock(role).identity() == identity && Identity::at(&path).ok() == Some(identity);
        let held = at
            && match role {
                LockRole::Lease => holds_shared(fd, &path)?,
                _ => holds_exclusive(fd, &path)?,
            };
        if !held {
            return Err(not_owned(slot));
        }
    }
    // The segment lock: the same, then for an attach its generation live under it.
    if rec.shm != Shm::None {
        let seg = roots
            .segment()
            .map_err(|e| AuthorityError::Io(e.to_string()))?;
        let slot = Slot::Shm(rec.host);
        let (fd, identity) = open_slot(fd_of, slot)?;
        let (role, path) = match rec.shm {
            Shm::Attach => (LockRole::ShmUsers, seg.users_lock()),
            _ => (LockRole::ShmState, seg.state_lock()),
        };
        let at =
            rec.lock(role).identity() == identity && Identity::at(&path).ok() == Some(identity);
        let held = at
            && match rec.shm {
                Shm::Attach => holds_shared(fd, &path)?,
                _ => holds_exclusive(fd, &path)?,
            };
        if !held {
            return Err(not_owned(slot));
        }
        if rec.shm == Shm::Attach {
            let generation = rec.generation.as_deref().expect("checked");
            validate_attached(fd, generation, &rec.epoch, &seg, peer)
                .map_err(|e| AuthorityError::SegmentGone(e.to_string()))?;
        }
    }
    let authority = RemoteAuthority {
        lease: rec.lease.clone(),
        epoch: rec.epoch.clone(),
        host: rec.host,
        hosts: HostSet::new(rec.hosts).expect("checked"),
        timed: parse_timed(&rec.timed).expect("checked"),
        shm: rec.shm,
        generation: rec.generation.clone(),
    };
    Ok((authority, rec))
}
