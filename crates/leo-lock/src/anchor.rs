//! The anchor: one process per lease on a remote host, holding that host's part of the lease for the broker on the
//! lock host; and the fence an epoch end takes on that host ([`crate::end_epoch`]).
//!
//! The broker reaches the anchor over a [`ByteStream`] (no descriptor can cross it). The anchor takes the host's
//! locks, writes the host's record of the lease, and hands the descriptors to `lease-exec` ([`crate::claim`]) over a
//! Unix socket on its own host, once per offer. Layout, under the lease directory (directories 0700, made on first
//! use; no symbolic link is followed at `lease.lock` or inside `grants/` and `sock/`):
//!
//! | Path | What |
//! |---|---|
//! | `lease.lock` | the host's lease fence: every holder of a lease here (anchor, claimant, descendant, segment part holder) holds it shared; the fence takes it exclusively |
//! | `grants/<lease id>` | the host's record of the lease (JSON, at most 4 KiB, 0600), locked exclusively by the anchor and every holder |
//! | `sock/<lease id>` | the claim socket of the lease's anchor |
//! | `segment/` | the host's resident segment ([`crate::segment`]), made by the first fill only |
//!
//! A lease anchor runs one loop over the link and the claim socket:
//!
//! 1. `Hello` binds it to a lease, an epoch, its host, the lease's scope and what it does with the host's segment.
//!    Refused: another host (`WrongHost`), a record or socket of that lease id already there (`Exists`), the lease
//!    lock held exclusively (`Fenced`), an attach whose generation the host does not advertise for that epoch and
//!    scope (`NoSegment`). From here it holds `lease.lock` shared until it exits.
//! 2. A fill, before anything else: `TrySegment` tries the segment's state and users locks exclusively
//!    (`SegmentTaken`; `Resident` when a live generation holds them; else `Busy`), `DropSegment` gives them back, and
//!    `CommitSegment`, once the broker holds every host's, removes a dead generation's files, lets the users lock go
//!    and keeps the state lock.
//! 3. `Try` takes the host's GPU lock without waiting (`Taken` or `Busy`), `Drop` gives it back. An attach's `Try`
//!    also takes the segment users lock shared and proves the generation live under it; else `Gone`, holding
//!    nothing.
//! 4. `Grant` writes the record (exclusive, locked) and binds the claim socket.
//! 5. `Offer` adds a pending offer: the SHA-256 of a token (the anchor never sees a token before a claim) and a
//!    deadline. A fill's part is offered at most once (`Handed`). A claim from a peer of the same user naming the
//!    lease, its epoch and host and a pending token consumes the offer before anything is sent (single use), gets the
//!    record, the lease lock, the GPU lock and the segment lock (an attach's users lock, a fill's state lock) as one
//!    descriptor message, and must acknowledge them; only then is it told to go. An attach's generation is proved live
//!    again before the offer is consumed: a claim after its drain began is refused (`SegmentGone`) and the offer stays
//!    until it expires. The broker hears `Acked`, or `Unconfirmed` when no acknowledgement came, or `Expired` for an
//!    offer nobody claimed in time. `Cancel` and claims are handled one at a time, so a cancel either withdraws the
//!    offer or finds it claimed.
//! 6. `ReleaseSegment` asks the holder of a generation on this host to release it, at any time after `Hello`.
//! 7. `Done`, the end of the link (whether the broker ended or the link broke) or any failure ends the anchor's own
//!    part: pending offers go, the socket is unlinked, its own descriptors close, and the record is removed when no
//!    holder keeps it. Descriptors already handed over stay with their holders. Nothing about the lease is
//!    concluded from the link's end.
//!
//! A fence is an anchor whose first request is `Fence`, naming its host (another host is refused, `WrongHost`, so a
//! misrouted link cannot prove the wrong host empty): it pins the lease directory by a descriptor, waits until it can
//! take `lease.lock` (opened through that descriptor) exclusively, and then checks that the lease directory's name
//! still names the pinned directory and its `lease.lock` the locked file (a fence that waited across the directory's
//! retirement and a successor's begin is `Refused{WrongAnchor}` and touches nothing). It then takes the GPU lock and
//! its nested GPU-test lock `<gpu lock>.run` exclusively (busy: something holds the GPU without the lease lock; a
//! missing nested lock is free and is not made) and the segment's state and users locks exclusively (busy: a process
//! that kept one without the lease lock), finds every record unheld and removes the records and sockets and the
//! segment's advertisement and sockets, all through the pinned directory, says `Fenced` and holds every lock until
//! `Release` or the end of its link. A lock file or record that cannot be opened as a regular file (a FIFO, a link) is
//! unreadable evidence: busy, never free. It does not watch its link while it waits for the lease lock: a fence whose
//! broker gave up waits out `wait_ms` before it notices. A lease anchor's `Hello` checks the same name binding once it
//! holds `lease.lock` shared.
//!
//! Binding to the epoch's topology. `Identify` (first and only request) answers what the anchor measures of itself
//! ([`AnchorId`]: host, this machine's boot session, the fingerprints of the machine and of the lease directory's
//! volume, the lease directory and GPU lock paths, and the identities of the lease directory and `lease.lock`),
//! making `lease.lock` when it is missing and nothing else; `Measure` answers the same and makes nothing (a missing
//! `lease.lock` is `Refused{WrongAnchor}`), for a recovery's evidence. A managed epoch records that identity at
//! begin, and every `Hello` and `Fence` carries it: the anchor opens the existing `lease.lock` (never making one), and
//! before it changes anything compares the given identity with what it measures now, the lease lock's identity taken
//! from the very descriptor it locks. Any difference (another machine, volume or boot, other paths, a lease directory
//! or lease lock file made anew since begin, or none at all) is `Refused{WrongAnchor}`: such an anchor would hold or
//! fence other locks than the ones the epoch's holders hold. A fence given the measurement of a rebooted host (see
//! [`crate::end_epoch_rebooted`]) compares with that measurement the same way. The GPU lock and the segment files are
//! bound by path only: like the lock host's, they are trusted never to be replaced while an epoch stands.

use std::fs;
use std::io;
use std::ops::ControlFlow;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::authority::{LockRec, LockRole};
use crate::boot::BootId;
use crate::dirfd::Dir;
use crate::identity::Identity;
use crate::journal::{InvalidRoots, check_plain, valid_id};
use crate::lease_fd::{LeaseFd, Mode, open_existing, open_lock_file, send_leases};
use crate::queue::parse_timed;
use crate::scope::{HostSet, Shm};
use crate::segment::{
    Peer, ReleaseOutcome, SegmentRoots, Take, fence_dir_in, handshake, read_advert, reclaim_stale,
    request_release, try_take_segment, try_users_shared, validate_attached,
};
use crate::wire::{
    AnchorId, ByteStream, ClaimMsg, ClaimReply, FRAME_IO, FrameError, RECORD_VERSION, Refusal,
    RemoteRecord, Reply, Request, exists, no_sigpipe, poll, read_frame, token_sha256, valid_sha256,
    write_frame,
};

/// The longest Unix socket path: `sun_path` holds 104 bytes on macOS, its terminating NUL included.
const MAX_SOCKET_PATH: usize = 103;
/// The poll interval of a fence's wait for the lease lock.
const POLL: Duration = Duration::from_millis(20);
/// The longest claim window or fence wait taken from a request.
const MAX_WAIT: Duration = Duration::from_secs(24 * 3600);

/// A remote host's paths: its index among the hosts, its lease directory and its GPU lock file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnchorRoots {
    host: u32,
    lease_dir: PathBuf,
    gpu_lock: PathBuf,
}

impl AnchorRoots {
    /// `host` is the host's index (below 32); `lease_dir` an existing directory for the lease lock, records and
    /// sockets; `gpu_lock` the host's GPU lock file. Both paths are plain, absolute and UTF-8, neither inside the
    /// other, and a claim socket's path in the lease directory must fit a Unix socket address (103 bytes).
    pub fn new(host: u32, lease_dir: &Path, gpu_lock: &Path) -> Result<AnchorRoots, InvalidRoots> {
        if host >= 32 {
            return Err(InvalidRoots(format!("host {host}: below 32 is supported")));
        }
        check_plain(lease_dir)?;
        check_plain(gpu_lock)?;
        if lease_dir.starts_with(gpu_lock) || gpu_lock.starts_with(lease_dir) {
            return Err(InvalidRoots(format!(
                "{} and {} overlap",
                lease_dir.display(),
                gpu_lock.display()
            )));
        }
        if !fs::metadata(lease_dir).is_ok_and(|m| m.is_dir()) {
            return Err(InvalidRoots(format!(
                "{} is not an existing directory",
                lease_dir.display()
            )));
        }
        let roots = AnchorRoots {
            host,
            lease_dir: lease_dir.to_owned(),
            gpu_lock: gpu_lock.to_owned(),
        };
        let longest = roots.sock_path(&"0".repeat(32));
        if longest.as_os_str().len() > MAX_SOCKET_PATH {
            return Err(InvalidRoots(format!(
                "a claim socket in {} would be {} bytes long; at most {MAX_SOCKET_PATH} fit",
                lease_dir.display(),
                longest.as_os_str().len()
            )));
        }
        Ok(roots)
    }

    pub fn host(&self) -> u32 {
        self.host
    }

    pub fn lease_dir(&self) -> &Path {
        &self.lease_dir
    }

    pub fn gpu_lock(&self) -> &Path {
        &self.gpu_lock
    }

    pub(crate) fn lease_lock(&self) -> PathBuf {
        self.lease_dir.join("lease.lock")
    }

    pub(crate) fn grants_dir(&self) -> PathBuf {
        self.lease_dir.join("grants")
    }

    pub(crate) fn sock_dir(&self) -> PathBuf {
        self.lease_dir.join("sock")
    }

    pub(crate) fn record_path(&self, lease: &str) -> PathBuf {
        self.grants_dir().join(lease)
    }

    pub(crate) fn sock_path(&self, lease: &str) -> PathBuf {
        self.sock_dir().join(lease)
    }

    /// The host's segment directory: `<lease dir>/segment`.
    pub(crate) fn segment_dir(&self) -> PathBuf {
        self.lease_dir.join("segment")
    }

    /// The host's segment roots (its directory, with room for a handshake socket path in it).
    pub fn segment(&self) -> Result<SegmentRoots, InvalidRoots> {
        SegmentRoots::new(self.host, &self.segment_dir())
    }

    /// What this host's anchor measures of itself ([`AnchorId`]), for a managed epoch's begin
    /// ([`crate::AdmissionRoots::topology`]); the same as an anchor answers to `Identify`. Makes `lease.lock` when it
    /// is missing (never anything else) and holds nothing afterwards.
    pub fn identify(&self) -> io::Result<AnchorId> {
        let path = self.lease_lock();
        let file = open_lock_file(&path, true)?;
        self.measure(Identity::of(&file)?)
    }

    /// [`AnchorRoots::identify`] that makes nothing: `Ok(None)` when `lease.lock` is missing. The answer to
    /// `Measure`.
    pub fn measure_existing(&self) -> io::Result<Option<AnchorId>> {
        match open_lock_file(&self.lease_lock(), false) {
            Ok(file) => self.measure(Identity::of(&file)?).map(Some),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// This anchor's identity with `lease_lock` as the identity of its lease lock (that of a descriptor it holds),
    /// and the lease directory's as found at its path.
    fn measure(&self, lease_lock: Identity) -> io::Result<AnchorId> {
        let dir = Identity::from_metadata(&fs::metadata(&self.lease_dir)?);
        self.measure_ids(dir, lease_lock)
    }

    /// This anchor's identity with these lease directory and lease lock identities.
    fn measure_ids(&self, dir: Identity, lease_lock: Identity) -> io::Result<AnchorId> {
        let s = |p: &Path| p.to_str().expect("checked: UTF-8").to_owned();
        Ok(AnchorId {
            host: self.host,
            boot: BootId::current()?.as_str().to_owned(),
            machine: crate::machine::machine()?,
            volume: crate::machine::volume(&self.lease_dir)?,
            lease_dir: s(&self.lease_dir),
            lease_dir_id: dir.into(),
            gpu_lock: s(&self.gpu_lock),
            lease_lock_id: lease_lock.into(),
        })
    }

    /// Pins the lease directory (opened, never followed) and opens the existing lease lock through it (a missing
    /// directory or lock is `WrongAnchor`: the one bound at begin is gone), and checks that this anchor, measured from
    /// those two descriptors, is `want`. Changes nothing on disk. The caller locks the lease lock and then checks
    /// [`AnchorRoots::still_named`] before it acts.
    fn open_bound_lease_lock(&self, want: &AnchorId) -> Result<(Dir, fs::File), Refusal> {
        let dir = match Dir::open(&self.lease_dir) {
            Ok(Some(d)) => d,
            Ok(None) => return Err(Refusal::WrongAnchor),
            Err(_) => return Err(Refusal::Io),
        };
        let file = match dir.lock_file("lease.lock", false) {
            Ok(Some(f)) => f,
            Ok(None) => return Err(Refusal::WrongAnchor),
            Err(_) => return Err(Refusal::Io),
        };
        let measured = dir
            .identity()
            .and_then(|d| Ok((d, Identity::of(&file)?)))
            .and_then(|(d, l)| self.measure_ids(d, l))
            .map_err(|_| Refusal::Io)?;
        if measured != *want {
            return Err(Refusal::WrongAnchor);
        }
        Ok((dir, file))
    }

    /// Whether the lease directory's path still names the pinned directory `dir`, and its `lease.lock` still the file
    /// `lock` is a descriptor of: checked once the lock is held, so a directory retired (renamed away) and replaced
    /// between the measurement and the lock is never acted on.
    fn still_named(&self, dir: &Dir, lock: &LeaseFd) -> Result<(), Refusal> {
        let io = |_: io::Error| Refusal::Io;
        let named = Identity::at(&self.lease_dir).ok() == Some(dir.identity().map_err(io)?)
            && Identity::at(&self.lease_lock()).ok() == Some(lock.identity().map_err(io)?);
        if named {
            Ok(())
        } else {
            Err(Refusal::WrongAnchor)
        }
    }
}

/// How an anchor ended other than by its lease's or fence's orderly end.
#[derive(Debug, thiserror::Error)]
pub enum AnchorError {
    #[error("refused: {0:?}")]
    Refused(Refusal),
    #[error("the fence could not be taken: {0} is busy")]
    FenceBusy(String),
    #[error("the link failed: {0}")]
    Link(String),
    #[error("stopped at a simulated crash point")]
    Interrupted,
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// Points of [`serve_hooked`] where a test can act or stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AnchorStep {
    /// `Ready` is sent: the lease lock is held shared.
    Hello,
    /// `SegmentTaken` is sent: a fill holds the segment's state and users locks.
    SegmentTaken,
    /// `Committed` is sent: a fill holds the segment's state lock only, the dead generation's files removed.
    Committed,
    /// `Taken` is sent: the GPU lock is held (and an attach's users lock).
    Taken,
    /// `Granted` is sent: the record is written and the socket bound.
    Granted,
    /// `Offered` is sent.
    Offered,
    /// A claim's descriptors are sent; its acknowledgement is not read yet.
    FdsSent,
    /// The claim is acknowledged; `Go` is not sent yet.
    Acked,
    /// A fence measured the pinned lease directory and lease lock; it has not locked them yet.
    FenceMeasured,
}

impl AnchorStep {
    const ALL: [AnchorStep; 9] = [
        AnchorStep::Hello,
        AnchorStep::SegmentTaken,
        AnchorStep::Committed,
        AnchorStep::Taken,
        AnchorStep::Granted,
        AnchorStep::Offered,
        AnchorStep::FdsSent,
        AnchorStep::Acked,
        AnchorStep::FenceMeasured,
    ];
}

/// The names of every hook point of [`serve_hooked`], in order, for the process tests.
#[doc(hidden)]
pub fn anchor_step_names() -> Vec<String> {
    AnchorStep::ALL.iter().map(|s| format!("{s:?}")).collect()
}

type Hook<'h> = &'h mut dyn FnMut(AnchorStep) -> ControlFlow<()>;

fn step(hook: &mut Hook, s: AnchorStep) -> Result<(), AnchorError> {
    match hook(s) {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(()) => Err(AnchorError::Interrupted),
    }
}

/// Serves one link: a lease (first request `Hello`) or a fence (first request `Fence`), until its orderly end
/// (`Ok`) or a failure; see the module doc. Everything the anchor holds is released when it returns, except what it
/// handed over.
pub fn serve(roots: &AnchorRoots, link: &mut dyn ByteStream) -> Result<(), AnchorError> {
    serve_with(roots, link, &mut |_| ControlFlow::Continue(()))
}

/// [`serve`] with a hook asked at each step (by name, as in [`anchor_step_names`]); `Break` stops there, with
/// everything held released. For the process tests.
#[doc(hidden)]
pub fn serve_hooked(
    roots: &AnchorRoots,
    link: &mut dyn ByteStream,
    mut hook: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<(), AnchorError> {
    serve_with(roots, link, &mut |s| hook(&format!("{s:?}")))
}

fn serve_with(
    roots: &AnchorRoots,
    link: &mut dyn ByteStream,
    mut hook: Hook,
) -> Result<(), AnchorError> {
    no_sigpipe(link.poll_fd());
    link.set_read_timeout(Some(FRAME_IO))?;
    match next_request(link)? {
        None => Ok(()),
        Some(Request::Hello {
            lease,
            epoch,
            host,
            hosts,
            timed,
            shm,
            generation,
            key,
            anchor,
        }) => {
            let hello = Hello {
                lease,
                epoch,
                host,
                hosts,
                timed,
                shm,
                generation,
                key,
                anchor,
            };
            let mut anchor = match Anchor::hello(roots, hello) {
                Ok(a) => a,
                Err(reason) => {
                    reply(link, &Reply::Refused { reason })?;
                    return Err(AnchorError::Refused(reason));
                }
            };
            reply(link, &Reply::Ready)?;
            step(&mut hook, AnchorStep::Hello)?;
            anchor.run(link, &mut hook)
        }
        Some(Request::Fence {
            host,
            anchor,
            wait_ms,
        }) if host == roots.host => fence(roots, link, &anchor, wait_ms, &mut hook),
        Some(Request::Identify { host }) if host == roots.host => match roots.identify() {
            Ok(anchor) => reply(link, &Reply::Identity { anchor }),
            Err(e) => {
                reply(
                    link,
                    &Reply::Refused {
                        reason: Refusal::Io,
                    },
                )?;
                Err(e.into())
            }
        },
        Some(Request::Measure { host }) if host == roots.host => match roots.measure_existing() {
            Ok(Some(anchor)) => reply(link, &Reply::Identity { anchor }),
            Ok(None) => {
                let reason = Refusal::WrongAnchor;
                reply(link, &Reply::Refused { reason })?;
                Err(AnchorError::Refused(reason))
            }
            Err(e) => {
                reply(
                    link,
                    &Reply::Refused {
                        reason: Refusal::Io,
                    },
                )?;
                Err(e.into())
            }
        },
        Some(Request::Fence { .. } | Request::Identify { .. } | Request::Measure { .. }) => {
            reply(
                link,
                &Reply::Refused {
                    reason: Refusal::WrongHost,
                },
            )?;
            Err(AnchorError::Refused(Refusal::WrongHost))
        }
        Some(_) => {
            reply(
                link,
                &Reply::Refused {
                    reason: Refusal::OutOfOrder,
                },
            )?;
            Err(AnchorError::Refused(Refusal::OutOfOrder))
        }
    }
}

/// The next request, waiting as long as it takes; `None` at the end of the link.
fn next_request(link: &mut dyn ByteStream) -> Result<Option<Request>, AnchorError> {
    loop {
        let mut fds = [libc::pollfd {
            fd: link.poll_fd(),
            events: libc::POLLIN,
            revents: 0,
        }];
        poll(&mut fds, None)?;
        match read_frame(link) {
            Ok(r) => return Ok(Some(r)),
            Err(e) if link_ended(&e) => return Ok(None),
            Err(FrameError::Timeout) => {}
            Err(e) => return Err(AnchorError::Link(e.to_string())),
        }
    }
}

/// Whether a failed read is the link's end: at a frame boundary, or reset by a peer that closed with input unread.
fn link_ended(e: &FrameError) -> bool {
    match e {
        FrameError::Eof => true,
        FrameError::Io(e) => e.kind() == io::ErrorKind::ConnectionReset,
        _ => false,
    }
}

fn reply(link: &mut dyn ByteStream, r: &Reply) -> Result<(), AnchorError> {
    write_frame(link, r).map_err(|e| AnchorError::Link(e.to_string()))
}

/// The uid of the process at the other end of a Unix socket.
pub(crate) fn peer_uid(sock: &UnixStream) -> io::Result<libc::uid_t> {
    let mut uid: libc::uid_t = 0;
    let mut gid: libc::gid_t = 0;
    // SAFETY: getpeereid writes two plain integers through valid pointers.
    if unsafe { libc::getpeereid(sock.as_raw_fd(), &mut uid, &mut gid) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(uid)
}

pub(crate) fn own_uid() -> libc::uid_t {
    // SAFETY: geteuid has no preconditions.
    unsafe { libc::geteuid() }
}

/// Makes `dir` (0700) when missing; a symbolic link or a file there is refused.
fn private_dir(dir: &Path) -> io::Result<()> {
    match fs::symlink_metadata(dir) {
        Ok(md) if md.file_type().is_dir() => Ok(()),
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} is not a directory", dir.display()),
        )),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            match fs::DirBuilder::new().mode(0o700).create(dir) {
                Err(e) if e.kind() != io::ErrorKind::AlreadyExists => Err(e),
                _ => Ok(()),
            }
        }
        Err(e) => Err(e),
    }
}

struct Hello {
    lease: String,
    epoch: String,
    host: u32,
    hosts: u32,
    timed: String,
    shm: Shm,
    generation: Option<String>,
    key: Option<String>,
    anchor: AnchorId,
}

/// An offer not claimed yet.
struct Pending {
    token_id: u64,
    sha256: String,
    expires: Instant,
}

/// What `Grant` adds.
struct Granted {
    record: LeaseFd,
    listener: UnixListener,
}

/// What a lease does with the host's segment, and the locks of it the anchor holds.
enum Segment {
    None,
    /// An attach to `generation`: the users lock (shared) once a `Try` proved it live.
    Attach {
        roots: SegmentRoots,
        generation: String,
        users: Option<LeaseFd>,
    },
    /// A fill of the new `generation` holding `key`: the state and users locks (exclusive) after `TrySegment`; after
    /// `CommitSegment` the state lock only, and the identity of the users lock it proved free.
    Fill {
        roots: SegmentRoots,
        generation: String,
        key: String,
        state: Option<LeaseFd>,
        users: Option<LeaseFd>,
        proved: Option<Identity>,
        /// Its part was offered once: never again.
        offered: bool,
    },
}

/// A lease anchor after `Hello`.
struct Anchor<'r> {
    roots: &'r AnchorRoots,
    hello: Hello,
    gpu: Option<LeaseFd>,
    segment: Segment,
    granted: Option<Granted>,
    pending: Vec<Pending>,
    /// Token ids whose offer was consumed by a claim.
    claimed: Vec<u64>,
    /// Declared last, so it closes after the GPU and segment locks: a fence that waits for the lease lock then finds
    /// them free, rather than busy for a moment.
    lease_lock: LeaseFd,
}

impl<'r> Anchor<'r> {
    fn hello(roots: &'r AnchorRoots, h: Hello) -> Result<Anchor<'r>, Refusal> {
        if h.host != roots.host {
            return Err(Refusal::WrongHost);
        }
        if !valid_id(&h.lease)
            || !valid_id(&h.epoch)
            || !HostSet::new(h.hosts).is_some_and(|s| s.contains(h.host))
            || parse_timed(&h.timed).is_none()
            || h.anchor.host != h.host
        {
            return Err(Refusal::Bad);
        }
        let id_ok = h.generation.as_deref().is_some_and(valid_id);
        let key_ok = h.key.as_deref().is_some_and(valid_sha256);
        let form_ok = match h.shm {
            Shm::None => h.generation.is_none() && h.key.is_none(),
            Shm::Attach => id_ok && h.key.is_none(),
            Shm::Fill => id_ok && key_ok && h.timed == "exclusive",
        };
        if !form_ok {
            return Err(Refusal::Bad);
        }
        let io = |_: io::Error| Refusal::Io;
        // the epoch's own lease lock, checked before anything here is changed, and once held, still the one at the
        // lease directory's name (a directory retired and replaced since the measurement is not this epoch's)
        let path = roots.lease_lock();
        let (pinned, file) = roots.open_bound_lease_lock(&h.anchor)?;
        let lease_lock = LeaseFd::try_lock_file(file, &path, Mode::Shared)
            .map_err(io)?
            .ok_or(Refusal::Fenced)?;
        roots.still_named(&pinned, &lease_lock)?;
        for dir in [roots.grants_dir(), roots.sock_dir()] {
            private_dir(&dir).map_err(io)?;
        }
        // checked under the shared lease lock, so no fence sweeps meanwhile
        if exists(&roots.record_path(&h.lease)).map_err(io)?
            || exists(&roots.sock_path(&h.lease)).map_err(io)?
        {
            return Err(Refusal::Exists);
        }
        let segment = match h.shm {
            Shm::None => Segment::None,
            shm => {
                let seg = roots.segment().map_err(|_| Refusal::Io)?;
                let generation = h.generation.clone().expect("checked");
                if shm == Shm::Attach {
                    // the generation advertised for this epoch, covering the lease's hosts; creates nothing
                    let advertised = matches!(read_advert(&seg), Ok(Some(ad))
                        if ad.generation == generation
                            && ad.epoch == h.epoch
                            && ad.hosts().bits() & h.hosts == h.hosts);
                    if !advertised {
                        return Err(Refusal::NoSegment);
                    }
                    Segment::Attach {
                        roots: seg,
                        generation,
                        users: None,
                    }
                } else {
                    Segment::Fill {
                        roots: seg,
                        generation,
                        key: h.key.clone().expect("checked"),
                        state: None,
                        users: None,
                        proved: None,
                        offered: false,
                    }
                }
            }
        };
        Ok(Anchor {
            roots,
            hello: h,
            lease_lock,
            gpu: None,
            segment,
            granted: None,
            pending: Vec::new(),
            claimed: Vec::new(),
        })
    }

    fn run(&mut self, link: &mut dyn ByteStream, hook: &mut Hook) -> Result<(), AnchorError> {
        loop {
            self.expire(link)?;
            let listener = self.granted.as_ref().map_or(-1, |g| g.listener.as_raw_fd());
            let mut fds = [
                libc::pollfd {
                    fd: link.poll_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                },
                libc::pollfd {
                    fd: listener,
                    events: libc::POLLIN,
                    revents: 0,
                },
            ];
            poll(&mut fds, self.pending.iter().map(|p| p.expires).min())?;
            if fds[1].revents != 0 {
                self.accept(link, hook)?;
            }
            if fds[0].revents != 0 {
                match read_frame(link) {
                    Ok(Request::Done) => return Ok(()),
                    Err(e) if link_ended(&e) => return Ok(()),
                    Ok(req) => self.handle(req, link, hook)?,
                    Err(FrameError::Timeout) => {}
                    Err(e) => return Err(AnchorError::Link(e.to_string())),
                }
            }
        }
    }

    fn handle(
        &mut self,
        req: Request,
        link: &mut dyn ByteStream,
        hook: &mut Hook,
    ) -> Result<(), AnchorError> {
        let out_of_order = Reply::Refused {
            reason: Refusal::OutOfOrder,
        };
        let refused = |reason| Reply::Refused { reason };
        let host = self.roots.host;
        match (req, &mut self.segment) {
            // a fill takes the GPU only with its segment committed
            (Request::Try, Segment::Fill { proved: None, .. }) => reply(link, &out_of_order)?,
            (Request::Try, _) if self.granted.is_none() => {
                if self.gpu.is_none() {
                    self.gpu = LeaseFd::try_lock(&self.roots.gpu_lock, Mode::Exclusive)?;
                }
                if self.gpu.is_none() {
                    let what = format!("gpu {host}");
                    reply(link, &Reply::Busy { what })?;
                    return Ok(());
                }
                if let Segment::Attach {
                    roots,
                    generation,
                    users,
                } = &mut self.segment
                    && users.is_none()
                {
                    match prove_attached(roots, generation, &self.hello) {
                        Ok(Some(u)) => *users = Some(u),
                        Ok(None) => {
                            self.gpu = None;
                            let what = format!("the segment users of host {host}");
                            reply(link, &Reply::Busy { what })?;
                            return Ok(());
                        }
                        Err(what) => {
                            self.gpu = None;
                            reply(link, &Reply::Gone { what })?;
                            return Ok(());
                        }
                    }
                }
                reply(link, &Reply::Taken)?;
                step(hook, AnchorStep::Taken)?;
            }
            (Request::Drop, segment) if self.granted.is_none() => {
                self.gpu = None;
                if let Segment::Attach { users, .. } = segment {
                    *users = None;
                }
                reply(link, &Reply::Dropped)?;
            }
            (
                Request::TrySegment,
                Segment::Fill {
                    roots,
                    state,
                    users,
                    proved: None,
                    ..
                },
            ) => {
                if state.is_none() {
                    let r = match try_take_segment(roots) {
                        Ok(Take::Taken { state: s, users: u }) => {
                            *state = Some(s);
                            *users = Some(u);
                            Reply::SegmentTaken
                        }
                        Ok(Take::UsersBusy) => Reply::Busy {
                            what: format!("the segment users of host {host}"),
                        },
                        // a live generation answers its handshake; a fill in progress or a draining part does not
                        Ok(Take::StateBusy) => match read_advert(roots) {
                            Ok(Some(ad))
                                if handshake(roots, &ad.generation, &ad.epoch, Peer::Probe)
                                    .is_ok() =>
                            {
                                Reply::Resident {
                                    generation: ad.generation,
                                    key: ad.key,
                                }
                            }
                            _ => Reply::Busy {
                                what: format!("the segment holder of host {host}"),
                            },
                        },
                        Err(_) => refused(Refusal::Io),
                    };
                    let taken = r == Reply::SegmentTaken;
                    reply(link, &r)?;
                    if taken {
                        step(hook, AnchorStep::SegmentTaken)?;
                    }
                } else {
                    reply(link, &Reply::SegmentTaken)?;
                }
            }
            (
                Request::DropSegment,
                Segment::Fill {
                    state,
                    users,
                    proved: None,
                    ..
                },
            ) => {
                *state = None;
                *users = None;
                reply(link, &Reply::Dropped)?;
            }
            (
                Request::CommitSegment,
                Segment::Fill {
                    roots,
                    state: Some(state),
                    users: users @ Some(_),
                    proved: proved @ None,
                    ..
                },
            ) => {
                let held = users.as_ref().expect("matched");
                let done = reclaim_stale(roots, state, held)
                    .map_err(|e| e.to_string())
                    .and_then(|()| held.identity().map_err(|e| e.to_string()));
                match done {
                    Ok(id) => {
                        // the proof is complete: with the state lock held no holder is left to admit a new user
                        *users = None;
                        *proved = Some(id);
                        reply(link, &Reply::Committed)?;
                        step(hook, AnchorStep::Committed)?;
                    }
                    Err(_) => reply(link, &refused(Refusal::Io))?,
                }
            }
            (Request::ReleaseSegment { host: h, .. }, _) if h != host => {
                reply(link, &refused(Refusal::WrongHost))?
            }
            (Request::ReleaseSegment { generation, .. }, _) => {
                let r = match self.roots.segment() {
                    _ if !valid_id(&generation) => refused(Refusal::Bad),
                    // no answer from a holder is no holder to ask
                    Ok(seg) => match request_release(&seg, &generation) {
                        Ok(ReleaseOutcome::Requested) => Reply::ReleaseRequested,
                        _ => Reply::NotResident,
                    },
                    Err(_) => Reply::NotResident,
                };
                reply(link, &r)?;
            }
            (Request::Grant, segment) if self.granted.is_none() && self.gpu.is_some() => {
                let ready = match segment {
                    Segment::None => true,
                    Segment::Attach { users, .. } => users.is_some(),
                    Segment::Fill { proved, .. } => proved.is_some(),
                };
                if !ready {
                    reply(link, &out_of_order)?;
                    return Ok(());
                }
                match self.grant() {
                    Ok(g) => {
                        self.granted = Some(g);
                        reply(link, &Reply::Granted)?;
                        step(hook, AnchorStep::Granted)?;
                    }
                    Err(_) => reply(link, &refused(Refusal::Io))?,
                }
            }
            (
                Request::Offer {
                    token_id,
                    token_sha256,
                    claim_ms,
                },
                segment,
            ) if self.granted.is_some() => {
                if let Segment::Fill { offered: true, .. } = segment {
                    reply(link, &refused(Refusal::Handed))?;
                } else if !valid_sha256(&token_sha256)
                    || self.claimed.contains(&token_id)
                    || self.pending.iter().any(|p| p.token_id == token_id)
                {
                    reply(link, &refused(Refusal::Bad))?;
                } else {
                    if let Segment::Fill { offered, .. } = segment {
                        *offered = true;
                    }
                    self.pending.push(Pending {
                        token_id,
                        sha256: token_sha256,
                        expires: Instant::now() + Duration::from_millis(claim_ms).min(MAX_WAIT),
                    });
                    reply(link, &Reply::Offered { token_id })?;
                    step(hook, AnchorStep::Offered)?;
                }
            }
            (Request::Cancel { token_id }, _) => {
                let r = if let Some(i) = self.pending.iter().position(|p| p.token_id == token_id) {
                    self.pending.remove(i);
                    Reply::Cancelled { token_id }
                } else if self.claimed.contains(&token_id) {
                    Reply::AlreadyClaimed { token_id }
                } else {
                    Reply::Unknown { token_id }
                };
                reply(link, &r)?;
            }
            _ => reply(link, &out_of_order)?,
        }
        Ok(())
    }

    /// The segment lock the record lists and a claim gets: an attach's users lock, a fill's state lock.
    fn segment_lock(&self) -> Option<&LeaseFd> {
        match &self.segment {
            Segment::None => None,
            Segment::Attach { users, .. } => users.as_ref(),
            Segment::Fill { state, .. } => state.as_ref(),
        }
    }

    /// Writes the record (exclusive create, locked) and binds the claim socket.
    fn grant(&self) -> io::Result<Granted> {
        let path = self.roots.record_path(&self.hello.lease);
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&path)?;
        let record = LeaseFd::try_lock_file(file, &path, Mode::Exclusive)?
            .ok_or_else(|| io::Error::other("a new record was locked by someone else"))?;
        let placed = (|| -> io::Result<UnixListener> {
            let me = record.identity()?;
            let gpu = self.gpu.as_ref().expect("checked: taken");
            let mut locks = vec![
                LockRec::new(
                    LockRole::Lease,
                    None,
                    &self.roots.lease_lock(),
                    self.lease_lock.identity()?,
                    Mode::Shared,
                ),
                LockRec::new(
                    LockRole::Gpu,
                    Some(self.hello.host),
                    &self.roots.gpu_lock,
                    gpu.identity()?,
                    Mode::Exclusive,
                ),
            ];
            let (mut generation, mut key, mut users) = (None, None, None);
            match &self.segment {
                Segment::None => {}
                Segment::Attach {
                    roots,
                    generation: g,
                    users: Some(u),
                } => {
                    locks.push(LockRec::new(
                        LockRole::ShmUsers,
                        Some(self.hello.host),
                        &roots.users_lock(),
                        u.identity()?,
                        Mode::Shared,
                    ));
                    generation = Some(g.clone());
                }
                Segment::Fill {
                    roots,
                    generation: g,
                    key: k,
                    state: Some(s),
                    proved: Some(p),
                    ..
                } => {
                    locks.push(LockRec::new(
                        LockRole::ShmState,
                        Some(self.hello.host),
                        &roots.state_lock(),
                        s.identity()?,
                        Mode::Exclusive,
                    ));
                    generation = Some(g.clone());
                    key = Some(k.clone());
                    users = Some((p.dev, p.ino));
                }
                _ => return Err(io::Error::other("the segment is not taken")),
            }
            let rec = RemoteRecord {
                version: RECORD_VERSION,
                lease: self.hello.lease.clone(),
                epoch: self.hello.epoch.clone(),
                host: self.hello.host,
                hosts: self.hello.hosts,
                timed: self.hello.timed.clone(),
                record_dev: me.dev,
                record_ino: me.ino,
                locks,
                shm: self.hello.shm,
                generation,
                key,
                users,
            };
            use std::io::Write;
            (&mut record.file()).write_all(&rec.encode())?;
            let listener = UnixListener::bind(self.roots.sock_path(&self.hello.lease))?;
            listener.set_nonblocking(true)?;
            Ok(listener)
        })();
        match placed {
            Ok(listener) => Ok(Granted { record, listener }),
            Err(e) => {
                let _ = fs::remove_file(&path);
                Err(e)
            }
        }
    }

    /// Withdraws the offers whose time is up and tells the broker.
    fn expire(&mut self, link: &mut dyn ByteStream) -> Result<(), AnchorError> {
        let now = Instant::now();
        while let Some(i) = self.pending.iter().position(|p| p.expires <= now) {
            let token_id = self.pending.remove(i).token_id;
            reply(link, &Reply::Expired { token_id })?;
        }
        Ok(())
    }

    fn accept(&mut self, link: &mut dyn ByteStream, hook: &mut Hook) -> Result<(), AnchorError> {
        let listener = &self
            .granted
            .as_ref()
            .expect("polled only when granted")
            .listener;
        match listener.accept() {
            Ok((conn, _)) => self.claim(conn, link, hook),
            // a peer that gave up before the accept, or a spurious wake
            Err(_) => Ok(()),
        }
    }

    /// One claim, start to end (each step bounded by [`FRAME_IO`]). A failure of the peer refuses or abandons the
    /// claim; only the link's failure ends the anchor.
    fn claim(
        &mut self,
        mut conn: UnixStream,
        link: &mut dyn ByteStream,
        hook: &mut Hook,
    ) -> Result<(), AnchorError> {
        let setup = (|| -> io::Result<()> {
            conn.set_nonblocking(false)?;
            conn.set_read_timeout(Some(FRAME_IO))?;
            conn.set_write_timeout(Some(FRAME_IO))
        })();
        if setup.is_err() {
            return Ok(());
        }
        no_sigpipe(conn.as_raw_fd());
        let refuse = |conn: &mut UnixStream, reason| {
            let _ = write_frame(conn, &ClaimReply::Refused { reason });
            Ok(())
        };
        if peer_uid(&conn).ok() != Some(own_uid()) {
            return refuse(&mut conn, Refusal::Peer);
        }
        let Ok(ClaimMsg::Claim {
            lease,
            epoch,
            host,
            token,
        }) = read_frame(&mut conn)
        else {
            return Ok(());
        };
        if lease != self.hello.lease || epoch != self.hello.epoch || host != self.hello.host {
            return refuse(&mut conn, Refusal::Mismatch);
        }
        let sha256 = token_sha256(&token);
        let now = Instant::now();
        let Some(i) = self
            .pending
            .iter()
            .position(|p| p.sha256 == sha256 && p.expires > now)
        else {
            return refuse(&mut conn, Refusal::NoOffer);
        };
        // an attach hands over a live generation only: once its drain began, the offer is not consumed
        if let Segment::Attach {
            roots,
            generation,
            users: Some(users),
        } = &self.segment
            && validate_attached(
                users.as_raw_fd(),
                generation,
                &self.hello.epoch,
                roots,
                Peer::Attach,
            )
            .is_err()
        {
            return refuse(&mut conn, Refusal::SegmentGone);
        }
        // consumed before anything is sent: a token is good for one claim
        let token_id = self.pending.remove(i).token_id;
        self.claimed.push(token_id);
        let granted = self.granted.as_ref().expect("offers only when granted");
        let gpu = self.gpu.as_ref().expect("granted with the GPU lock");
        let mut leases = vec![&granted.record, &self.lease_lock, gpu];
        leases.extend(self.segment_lock());
        let sent = write_frame(
            &mut conn,
            &ClaimReply::Handoff {
                shm: self.hello.shm,
            },
        )
        .and_then(|()| send_leases(&conn, &leases));
        let mut event = Reply::Unconfirmed { token_id };
        if sent.is_ok() {
            step(hook, AnchorStep::FdsSent)?;
            if matches!(read_frame(&mut conn), Ok(ClaimMsg::Ack)) {
                step(hook, AnchorStep::Acked)?;
                if write_frame(&mut conn, &ClaimReply::Go).is_ok() {
                    event = Reply::Acked { token_id };
                }
            }
        }
        reply(link, &event)
    }
}

/// An attach's users lock of `roots` (shared), with `generation` proved live under it for the lease's epoch and
/// covering its hosts: `Ok(None)` when the lock is held exclusively (waited for), `Err(why)` when the generation is
/// not live.
fn prove_attached(
    roots: &SegmentRoots,
    generation: &str,
    hello: &Hello,
) -> Result<Option<LeaseFd>, String> {
    let Some(users) = try_users_shared(roots).map_err(|e| e.to_string())? else {
        return Ok(None);
    };
    let ad = validate_attached(
        users.as_raw_fd(),
        generation,
        &hello.epoch,
        roots,
        Peer::Attach,
    )
    .map_err(|e| e.to_string())?;
    if ad.hosts().bits() & hello.hosts != hello.hosts {
        return Err("the advertisement does not cover the lease's hosts".into());
    }
    Ok(Some(users))
}

impl Drop for Anchor<'_> {
    /// The anchor's own part ends: offers go, the socket is unlinked, its descriptors close, and the record is removed
    /// when no holder keeps it (holding the probe, so no one takes it meanwhile).
    fn drop(&mut self) {
        self.pending.clear();
        if let Some(Granted { record, listener }) = self.granted.take() {
            drop(listener);
            let _ = fs::remove_file(self.roots.sock_path(&self.hello.lease));
            drop(record);
            let path = self.roots.record_path(&self.hello.lease);
            if let Ok(f) = open_existing(&path)
                && let Ok(true) = crate::gpu::try_flock_op(&f, &path, libc::LOCK_EX)
            {
                let _ = fs::remove_file(&path);
            }
        }
    }
}

/// The fence: see the module doc.
fn fence(
    roots: &AnchorRoots,
    link: &mut dyn ByteStream,
    anchor: &AnchorId,
    wait_ms: u64,
    hook: &mut Hook,
) -> Result<(), AnchorError> {
    let deadline = Instant::now() + Duration::from_millis(wait_ms).min(MAX_WAIT);
    let busy = |link: &mut dyn ByteStream, what: &str| -> Result<(), AnchorError> {
        reply(link, &Reply::FenceBusy { what: what.into() })?;
        Err(AnchorError::FenceBusy(what.into()))
    };
    let refused = |link: &mut dyn ByteStream, reason: Refusal| -> Result<(), AnchorError> {
        reply(link, &Reply::Refused { reason })?;
        Err(AnchorError::Refused(reason))
    };
    let path = roots.lease_lock();
    let (pinned, lease_lock) = loop {
        // the epoch's own lease directory and lease lock, pinned and measured on their descriptors, before anything
        // is locked or swept
        let (pinned, file) = match roots.open_bound_lease_lock(anchor) {
            Ok(f) => f,
            Err(reason) => return refused(link, reason),
        };
        step(hook, AnchorStep::FenceMeasured)?;
        if let Some(l) = LeaseFd::try_lock_file(file, &path, Mode::Exclusive)? {
            break (pinned, l);
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return busy(link, "the lease lock");
        }
        std::thread::sleep(POLL.min(left));
    };
    // held now: the lease directory's name must still be the pinned directory (a fence that waited across its
    // retirement and a successor's begin acts on nothing), and everything below goes through the pinned directory
    if let Err(reason) = roots.still_named(&pinned, &lease_lock) {
        return refused(link, reason);
    }
    // the host's GPU lock (made when missing, as a lease's try makes it), then its nested GPU-test lock (a missing one
    // is free and is not made)
    let mut gpus = Vec::new();
    for (what, p, create) in [
        ("the gpu lock", roots.gpu_lock.clone(), true),
        (
            "the nested gpu test lock",
            crate::broker::nested_gpu_lock(&roots.gpu_lock),
            false,
        ),
    ] {
        match open_lock_file(&p, create) {
            Ok(f) => match LeaseFd::try_lock_file(f, &p, Mode::Exclusive)? {
                Some(l) => gpus.push(l),
                None => return busy(link, what),
            },
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return busy(link, &format!("{what} cannot be read ({e})")),
        }
    }
    let current = BootId::current()?;
    let segment = match pinned.sub("segment") {
        Ok(Some(dir)) => match fence_dir_in(&dir, roots.host, &current) {
            Ok(held) => Some(held),
            Err(what) => return busy(link, &what),
        },
        Ok(None) => None,
        Err(e) => return busy(link, &e.to_string()),
    };
    if let Err(what) = sweep(&pinned) {
        return busy(link, &what);
    }
    reply(link, &Reply::Fenced)?;
    // held until the broker releases it or its link ends
    let end = next_request(link);
    drop(segment);
    drop(gpus);
    drop(lease_lock);
    end.map(|_| ())
}

/// Removes every record and socket of the pinned lease directory `dir`; a record still locked by someone (a holder
/// that let the lease lock go) fails it, and so does one that cannot be read as a regular file (unreadable evidence
/// is never taken for an unheld record). Called with the lease lock held exclusively, so no anchor or holder of the
/// lease lock is left.
fn sweep(dir: &Dir) -> Result<(), String> {
    let sub = |name: &str| dir.sub(name).map_err(|e| e.to_string());
    if let Some(grants) = sub("grants")? {
        for name in grants.names().map_err(|e| e.to_string())? {
            let path = grants.path().join(&name);
            match grants.existing(&name) {
                Ok(Some(f)) => {
                    let free = crate::gpu::try_flock_op(&f, &path, libc::LOCK_EX)
                        .map_err(|e| e.to_string())?;
                    if !free {
                        return Err(format!("the record {}", path.display()));
                    }
                }
                // removed since the listing
                Ok(None) => continue,
                Err(e) => {
                    return Err(format!(
                        "the record {} cannot be read ({e})",
                        path.display()
                    ));
                }
            }
            grants.remove(&name).map_err(|e| e.to_string())?;
        }
    }
    if let Some(sock) = sub("sock")? {
        for name in sock.names().map_err(|e| e.to_string())? {
            sock.remove(&name).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
