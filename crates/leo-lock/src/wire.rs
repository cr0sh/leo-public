//! The remote lease protocol: framing, messages, the capability a job hands to `lease-exec`, and the record an
//! anchor keeps on its host.
//!
//! Three parties speak it. The broker is the admitting process on the lock host; an anchor is a process per lease
//! on a remote host that holds that host's locks for it ([`crate::anchor`]); `lease-exec` runs beside the anchor
//! and claims the lease for one command ([`crate::lease_exec`]).
//!
//! - Broker and anchor talk over a [`ByteStream`]: a byte pipe (ssh's standard streams in production, TCP on the
//!   loopback in the tests). It carries bytes only, so no descriptor can ever cross it.
//! - `lease-exec` and the anchor talk over a Unix socket on the remote host; the descriptors travel there, with
//!   `SCM_RIGHTS`, and nowhere else.
//!
//! A frame is a 4-byte big-endian length and a JSON body of at most 4 KiB, `{"v":2,"m":<message>}`. A stream that
//! ends exactly at a frame boundary is [`FrameError::Eof`]; one that ends inside a frame, a longer body, bad JSON, an
//! unknown field or another version is [`FrameError::Bad`]. Reads are exact and unbuffered, so on the Unix socket
//! the descriptor message that follows a frame is left for its own `recvmsg`. Version 2 added the machine and volume
//! identity to [`AnchorId`]; a peer of another version is refused both ways (its frames are `Bad`), so both hosts
//! run the same build, and no epoch stands across an upgrade.

use std::fmt;
use std::fs;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::os::fd::{AsRawFd, RawFd};
use std::path::Path;
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::authority::{LockMode, LockRec, LockRole};
use crate::boot::BootId;
use crate::journal::{IdRec, check_plain, sha256_hex, valid_id};
use crate::queue::parse_timed;
use crate::scope::{HostSet, Shm};

/// The protocol version every frame carries.
pub(crate) const VERSION: u32 = 2;
/// The format version of the record an anchor keeps ([`RemoteRecord`]), apart from the frames': unchanged by the
/// frames' version 2.
pub(crate) const RECORD_VERSION: u32 = 1;
/// The largest frame body.
pub(crate) const MAX_FRAME: usize = 4096;
/// How long the rest of a frame may take once its first byte is there, and a claim's each step.
pub(crate) const FRAME_IO: Duration = Duration::from_secs(2);

/// A byte stream between the broker and one anchor. It cannot carry descriptors.
pub trait ByteStream: Read + Write + Send {
    /// The descriptor to wait on for input.
    fn poll_fd(&self) -> RawFd;
    /// Bounds each read (`None`: no bound).
    fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()>;
}

impl ByteStream for TcpStream {
    fn poll_fd(&self) -> RawFd {
        self.as_raw_fd()
    }

    fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        TcpStream::set_read_timeout(self, timeout)
    }
}

/// Broker to anchor. Every request but `Done` and `Release` gets one reply, in order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub(crate) enum Request {
    /// The first frame of a lease: binds the anchor to it. `timed` is the lease's timed mode by name; `shm`,
    /// `generation` and `key` what it does with the host's segment (absent: nothing); `anchor` the identity the
    /// epoch's journal bound this host to at begin, which the anchor compares with what it measures.
    Hello {
        lease: String,
        epoch: String,
        host: u32,
        hosts: u32,
        timed: String,
        /// Absent: none.
        #[serde(default, skip_serializing_if = "is_no_shm")]
        shm: Shm,
        /// The generation an attach is bound to, or a fill's new one; present exactly when `shm` is not none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        generation: Option<String>,
        /// What a fill's segment holds (64 hex digits); present exactly for a fill.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        key: Option<String>,
        anchor: AnchorId,
    },
    /// Try the host's GPU lock without waiting; for an attach also the segment users lock shared, with the
    /// generation proved live under it.
    Try,
    /// Drop what a `Try` took.
    Drop,
    /// The lease is granted: write the record and open the claim socket.
    Grant,
    /// Accept one claim of the token whose SHA-256 (of its hex text) this is, within `claim_ms`.
    Offer {
        token_id: u64,
        token_sha256: String,
        claim_ms: u64,
    },
    /// Withdraw an offer.
    Cancel { token_id: u64 },
    /// The broker ends the lease: the anchor ends its own part and exits.
    Done,
    /// A fill's try, without waiting, of the host's segment state and users locks, both exclusively (before
    /// `Grant`).
    TrySegment,
    /// Let go of what `TrySegment` took (before `CommitSegment`).
    DropSegment,
    /// Every host's segment is taken: remove a dead generation's files, let the users lock go, keep the state lock.
    CommitSegment,
    /// Ask the holder of `generation` on host `host` to release it (any time after `Hello`).
    ReleaseSegment { host: u32, generation: String },
    /// The first and only request of a fence for host `host`: take its lease lock exclusively within `wait_ms`,
    /// once the anchor measured itself to be `anchor`.
    Fence {
        host: u32,
        anchor: AnchorId,
        wait_ms: u64,
    },
    /// The first and only request of an identification: the anchor measures itself (making its lease lock file
    /// when missing) and answers `Identity`.
    Identify { host: u32 },
    /// The first and only request of a measurement: like `Identify`, but it makes nothing; a missing lease lock
    /// file is `Refused{WrongAnchor}`. For a recovery's evidence, which must not change the host it is refused on.
    Measure { host: u32 },
    /// The fence's end.
    Release,
}

/// Anchor to broker: replies and, at any time after `Granted`, the handoff events.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub(crate) enum Reply {
    Ready,
    Refused {
        reason: Refusal,
    },
    Taken,
    Busy {
        what: String,
    },
    Dropped,
    Granted,
    Offered {
        token_id: u64,
    },
    Cancelled {
        token_id: u64,
    },
    AlreadyClaimed {
        token_id: u64,
    },
    /// Not pending and never claimed: expired (its `Expired` came first) or never offered.
    Unknown {
        token_id: u64,
    },
    /// Event: `lease-exec` acknowledged the descriptors and was told to go.
    Acked {
        token_id: u64,
    },
    /// Event: nobody claimed the offer in time; it is withdrawn.
    Expired {
        token_id: u64,
    },
    /// Event: the offer was claimed and the descriptors were sent (or tried), but no acknowledgement came.
    Unconfirmed {
        token_id: u64,
    },
    Fenced,
    FenceBusy {
        what: String,
    },
    /// `Try` of an attach: its generation is not live on this host; nothing is held.
    Gone {
        what: String,
    },
    /// `TrySegment`: both locks are held.
    SegmentTaken,
    /// `TrySegment`: a live generation holds the host's segment; nothing is held.
    Resident {
        generation: String,
        key: String,
    },
    /// `CommitSegment` is done.
    Committed,
    /// `ReleaseSegment`: the generation's holder took the request.
    ReleaseRequested,
    /// `ReleaseSegment`: no holder of the generation serves on this host.
    NotResident,
    /// `Identify`: what the anchor measured of itself.
    Identity {
        anchor: AnchorId,
    },
}

pub(crate) fn is_no_shm(s: &Shm) -> bool {
    *s == Shm::None
}

impl Reply {
    /// Whether this is an asynchronous handoff event rather than a reply.
    pub(crate) fn event(&self) -> Option<u64> {
        match self {
            Reply::Acked { token_id }
            | Reply::Expired { token_id }
            | Reply::Unconfirmed { token_id } => Some(*token_id),
            _ => None,
        }
    }
}

/// Why an anchor refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Refusal {
    /// The request names another host than the anchor's.
    WrongHost,
    /// A fence holds the host's lease lock: an epoch is ending.
    Fenced,
    /// A record or socket of this lease id exists already.
    Exists,
    /// A malformed request.
    Bad,
    /// A request out of order (a `Grant` before `Try`, an `Offer` before `Grant`, ...).
    OutOfOrder,
    /// The claim names another lease, epoch or host.
    Mismatch,
    /// The token is not of a pending offer (never offered, claimed already, expired or cancelled).
    NoOffer,
    /// The peer on the claim socket is another user.
    Peer,
    /// The anchor failed to do it.
    Io,
    /// An attach's generation is not advertised on this host (for its epoch and scope).
    NoSegment,
    /// An attach's generation is not live on this host any more.
    SegmentGone,
    /// A fill's part of this host was offered once already: it is handed over at most once.
    Handed,
    /// `Hello` or `Fence` names another anchor than the one measured here: another boot, other paths, or a lease
    /// directory or lease lock file that is not the one bound at begin (or is gone).
    WrongAnchor,
}

/// The longest path an [`AnchorId`] may carry; [`AnchorId::check`] also requires the largest `Hello` and `Fence`
/// naming it to fit a frame, since JSON escapes can make a path longer on the wire.
const MAX_ANCHOR_PATH: usize = 1024;

/// What a remote host's anchor measures of itself ([`crate::AnchorRoots::identify`]): its host index, the boot
/// session of its machine, the fingerprints of its machine's hardware UUID and of the UUID of the volume its lease
/// directory is on ([`crate::machine`]), its lease directory and GPU lock paths, and the identities (device and inode)
/// of the lease directory and of its `lease.lock` file. A managed epoch's journal records one per remote host at begin
/// ([`crate::Locked::begin_managed`]); every `Hello` and `Fence` carries it, and the anchor refuses
/// ([`Refusal::WrongAnchor`]) unless what it measures then, of the lease lock descriptor it actually holds, is the
/// same. So a link that reaches another machine, another lease directory, a recreated one or a rebooted host can
/// neither admit nor fence. It is a measurement, not an authentication of the link: the transport (ssh to a
/// pinned host key) is trusted to reach a process of this user on the named machine.
///
/// After a reboot of that host only an end may use a new measurement, and only one that is the recorded identity in
/// a new boot ([`AnchorId::reboot_of`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnchorId {
    pub(crate) host: u32,
    pub(crate) boot: String,
    pub(crate) machine: String,
    pub(crate) volume: String,
    pub(crate) lease_dir: String,
    pub(crate) lease_dir_id: IdRec,
    pub(crate) gpu_lock: String,
    pub(crate) lease_lock_id: IdRec,
}

impl AnchorId {
    /// The recorded witness directory and its measured identity.
    pub fn witness(&self) -> (&Path, crate::Identity) {
        (
            Path::new(&self.lease_dir),
            crate::Identity {
                dev: self.lease_dir_id.dev,
                ino: self.lease_dir_id.ino,
            },
        )
    }

    pub fn host(&self) -> u32 {
        self.host
    }

    /// The boot session the identity was measured in.
    pub fn boot(&self) -> &str {
        &self.boot
    }

    /// Whether this measurement (`self`, taken now) is `recorded` after a reboot of its host: the boot differs, and
    /// everything persistent is the same: the host index, the machine and volume fingerprints, both paths, and the
    /// inode numbers of the lease directory and of `lease.lock`. Only the device numbers may differ (a reboot may
    /// renumber them). `Err` names what differs, or says the boot did not change.
    pub fn reboot_of(&self, recorded: &AnchorId) -> Result<(), String> {
        let mut differ = Vec::new();
        if self.host != recorded.host {
            differ.push("the host index");
        }
        if self.machine != recorded.machine {
            differ.push("the machine");
        }
        if self.volume != recorded.volume {
            differ.push("the state volume");
        }
        if self.lease_dir != recorded.lease_dir {
            differ.push("the lease directory path");
        }
        if self.gpu_lock != recorded.gpu_lock {
            differ.push("the GPU lock path");
        }
        if self.lease_dir_id.ino != recorded.lease_dir_id.ino {
            differ.push("the lease directory (another inode)");
        }
        if self.lease_lock_id.ino != recorded.lease_lock_id.ino {
            differ.push("the lease lock file (another inode)");
        }
        if !differ.is_empty() {
            return Err(format!(
                "not the recorded anchor: {} differ",
                differ.join(", ")
            ));
        }
        if self.boot == recorded.boot {
            return Err("the host did not reboot: its boot session is the recorded one".into());
        }
        Ok(())
    }

    /// Whether `other` measured the same lease directory or lease lock in the same boot: one namespace, whatever the
    /// host indexes say, which a topology never binds twice.
    pub(crate) fn same_namespace(&self, other: &AnchorId) -> bool {
        self.boot == other.boot
            && (self.lease_dir_id == other.lease_dir_id
                || self.lease_lock_id == other.lease_lock_id)
    }

    /// The form every recorded or received identity must have: a host below 32, a boot session as the kernel gives
    /// it, plain absolute paths of at most [`MAX_ANCHOR_PATH`] bytes without control characters, and the largest
    /// `Hello` and `Fence` that carry it within a frame (so an epoch is never bound to an identity its end could not
    /// send).
    pub(crate) fn check(&self) -> Result<(), String> {
        self.check_fields()?;
        let widest = [
            Request::Hello {
                lease: "f".repeat(32),
                epoch: "f".repeat(32),
                host: self.host,
                hosts: u32::MAX,
                timed: "exclusive".into(),
                shm: Shm::Fill,
                generation: Some("f".repeat(32)),
                key: Some("f".repeat(64)),
                anchor: self.clone(),
            },
            Request::Fence {
                host: self.host,
                anchor: self.clone(),
                wait_ms: u64::MAX,
            },
        ];
        for req in &widest {
            let len = serde_json::to_vec(&Out { v: VERSION, m: req })
                .map_err(|e| e.to_string())?
                .len();
            if len > MAX_FRAME {
                return Err(format!("a frame of {len} bytes would carry this anchor"));
            }
        }
        Ok(())
    }

    fn check_fields(&self) -> Result<(), String> {
        if self.host >= 32 {
            return Err(format!("anchor of host {}", self.host));
        }
        if BootId::parse(&self.boot)?.as_str() != self.boot {
            return Err(format!(
                "boot session {:?} not as the kernel gives it",
                self.boot
            ));
        }
        if !crate::machine::is_fingerprint(&self.machine)
            || !crate::machine::is_fingerprint(&self.volume)
        {
            return Err("a malformed machine or volume fingerprint".into());
        }
        for p in [&self.lease_dir, &self.gpu_lock] {
            if p.len() > MAX_ANCHOR_PATH {
                return Err(format!("an anchor path of {} bytes", p.len()));
            }
            if p.chars().any(char::is_control) {
                return Err(format!("a control character in the anchor path {p:?}"));
            }
            check_plain(Path::new(p)).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

/// `lease-exec` to anchor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub(crate) enum ClaimMsg {
    Claim {
        lease: String,
        epoch: String,
        host: u32,
        token: String,
    },
    /// The descriptors arrived and proved the lease.
    Ack,
}

/// Anchor to `lease-exec`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub(crate) enum ClaimReply {
    Refused {
        reason: Refusal,
    },
    /// One descriptor message follows: the record, the lease lock, the host's GPU lock and, with a segment, its lock
    /// (an attach's users lock, a fill's state lock), in that order.
    Handoff {
        #[serde(default, skip_serializing_if = "is_no_shm")]
        shm: Shm,
    },
    /// The handoff is confirmed: run the command.
    Go,
}

#[derive(Serialize)]
struct Out<'a, T> {
    v: u32,
    m: &'a T,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct In<T> {
    v: u32,
    m: T,
}

/// Why no frame was read.
#[derive(Debug)]
pub(crate) enum FrameError {
    /// The stream ended at a frame boundary.
    Eof,
    /// No byte came before the read timeout; nothing was consumed.
    Timeout,
    /// A broken frame: the stream cannot be trusted further.
    Bad(String),
    Io(io::Error),
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FrameError::Eof => f.write_str("the stream ended"),
            FrameError::Timeout => f.write_str("nothing arrived in time"),
            FrameError::Bad(why) => write!(f, "a bad frame: {why}"),
            FrameError::Io(e) => write!(f, "{e}"),
        }
    }
}

fn is_timeout(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    )
}

/// Reads one frame, exactly its bytes.
pub(crate) fn read_frame<T: DeserializeOwned>(
    r: &mut (impl Read + ?Sized),
) -> Result<T, FrameError> {
    let mut head = [0u8; 4];
    let mut got = 0;
    while got < head.len() {
        match r.read(&mut head[got..]) {
            Ok(0) if got == 0 => return Err(FrameError::Eof),
            Ok(0) => return Err(FrameError::Bad("the stream ended inside a frame".into())),
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) if is_timeout(&e) && got == 0 => return Err(FrameError::Timeout),
            Err(e) if is_timeout(&e) => return Err(FrameError::Bad("a frame stalled".into())),
            Err(e) => return Err(FrameError::Io(e)),
        }
    }
    let len = u32::from_be_bytes(head) as usize;
    if len > MAX_FRAME {
        return Err(FrameError::Bad(format!("a frame of {len} bytes")));
    }
    let mut body = vec![0u8; len];
    if let Err(e) = r.read_exact(&mut body) {
        return Err(
            if e.kind() == io::ErrorKind::UnexpectedEof || is_timeout(&e) {
                FrameError::Bad("the stream ended inside a frame".into())
            } else {
                FrameError::Io(e)
            },
        );
    }
    let env: In<T> = serde_json::from_slice(&body).map_err(|e| FrameError::Bad(e.to_string()))?;
    if env.v != VERSION {
        return Err(FrameError::Bad(format!("version {}", env.v)));
    }
    Ok(env.m)
}

/// Writes one frame with a single `write_all`.
pub(crate) fn write_frame<T: Serialize>(w: &mut (impl Write + ?Sized), msg: &T) -> io::Result<()> {
    let body = serde_json::to_vec(&Out { v: VERSION, m: msg }).map_err(io::Error::other)?;
    if body.len() > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("a frame of {} bytes", body.len()),
        ));
    }
    let mut buf = Vec::with_capacity(4 + body.len());
    buf.extend_from_slice(&(body.len() as u32).to_be_bytes());
    buf.extend_from_slice(&body);
    w.write_all(&buf)?;
    w.flush()
}

/// `poll(2)` on `fds` until one is ready or `deadline` (`None`: no deadline) passes; interrupted calls are resumed.
pub(crate) fn poll(fds: &mut [libc::pollfd], deadline: Option<Instant>) -> io::Result<()> {
    loop {
        let timeout = match deadline {
            None => -1,
            Some(d) => {
                let left = d.saturating_duration_since(Instant::now());
                // rounded up, so a deadline is never polled as already passed
                left.as_nanos().div_ceil(1_000_000).min(i32::MAX as u128) as i32
            }
        };
        // SAFETY: fds is a live slice of pollfd for the whole call.
        let n = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, timeout) };
        if n >= 0 {
            return Ok(());
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
}

/// Whether `fd` has input (or an end) before `deadline`.
pub(crate) fn readable(fd: RawFd, deadline: Instant) -> io::Result<bool> {
    let mut fds = [libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    }];
    poll(&mut fds, Some(deadline))?;
    Ok(fds[0].revents != 0)
}

/// Makes a write to a closed socket an error instead of `SIGPIPE`. Not a socket: nothing changes.
pub(crate) fn no_sigpipe(fd: RawFd) {
    let one: libc::c_int = 1;
    // SAFETY: setsockopt with a c_int of the size passed; failure (not a socket) is harmless.
    unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_NOSIGPIPE,
            (&raw const one).cast(),
            size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
}

/// A new token: 32 bytes from `/dev/urandom`, as hex.
pub(crate) fn random_token() -> io::Result<String> {
    let mut bytes = [0u8; 32];
    fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    Ok(hex::encode(bytes))
}

/// What an anchor stores of a token.
pub(crate) fn token_sha256(token: &str) -> String {
    sha256_hex(token.as_bytes())
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub(crate) fn valid_sha256(s: &str) -> bool {
    is_hex64(s)
}

/// What the job hands to `lease-exec` (one JSON line on its standard input, never in its arguments): the lease,
/// its epoch, the host and the single-use token of one offer.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Capability {
    pub lease: String,
    pub epoch: String,
    pub host: u32,
    pub token: String,
}

impl fmt::Debug for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Capability")
            .field("lease", &self.lease)
            .field("epoch", &self.epoch)
            .field("host", &self.host)
            .finish_non_exhaustive()
    }
}

impl Capability {
    /// One JSON line, newline included.
    pub fn to_line(&self) -> String {
        let mut line = serde_json::to_string(self).expect("a capability serializes");
        line.push('\n');
        line
    }

    /// Parses [`Capability::to_line`]'s line (the newline is optional) and checks its fields' form.
    pub fn parse(line: &str) -> Result<Capability, String> {
        let text = line.strip_suffix('\n').unwrap_or(line);
        if text.len() > MAX_FRAME {
            return Err(format!("{} bytes", text.len()));
        }
        let cap: Capability = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if !valid_id(&cap.lease) || !valid_id(&cap.epoch) || !is_hex64(&cap.token) || cap.host >= 32
        {
            return Err("a malformed capability".into());
        }
        Ok(cap)
    }
}

/// The record an anchor keeps at `<lease dir>/grants/<lease id>` (JSON, at most 4 KiB, 0600), locked exclusively
/// by it and by every holder of the lease on its host.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RemoteRecord {
    pub version: u32,
    pub lease: String,
    pub epoch: String,
    /// The host this record is on.
    pub host: u32,
    /// Every host of the lease.
    pub hosts: u32,
    /// `none`, `shared` or `exclusive`.
    pub timed: String,
    pub record_dev: u64,
    pub record_ino: u64,
    /// The lease lock (shared), the host's GPU lock (exclusive), then with a segment its lock (an attach's users
    /// lock shared, a fill's state lock exclusive).
    pub locks: Vec<LockRec>,
    /// What the lease does with the host's segment; absent: none.
    #[serde(default, skip_serializing_if = "is_no_shm")]
    pub shm: Shm,
    /// Present exactly when `shm` is not none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<String>,
    /// A fill's: what the segment holds, and the users lock it proved free (device, inode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub users: Option<(u64, u64)>,
}

impl RemoteRecord {
    pub(crate) fn encode(&self) -> Vec<u8> {
        serde_json::to_vec(self).expect("a record serializes")
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<RemoteRecord, String> {
        if bytes.len() > MAX_FRAME {
            return Err(format!("{} bytes", bytes.len()));
        }
        let rec: RemoteRecord = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if rec.version != RECORD_VERSION {
            return Err(format!("version {}", rec.version));
        }
        if !valid_id(&rec.lease) || !valid_id(&rec.epoch) {
            return Err("bad id".into());
        }
        if !HostSet::new(rec.hosts).is_some_and(|h| h.contains(rec.host)) {
            return Err("the host is not one of the lease's".into());
        }
        if parse_timed(&rec.timed).is_none() {
            return Err("bad timed mode".into());
        }
        let have: Vec<_> = rec.locks.iter().map(|l| (l.role, l.host, l.mode)).collect();
        let mut want = vec![
            (LockRole::Lease, None, LockMode::Shared),
            (LockRole::Gpu, Some(rec.host), LockMode::Exclusive),
        ];
        let id_ok = rec.generation.as_deref().is_some_and(valid_id);
        let key_ok = rec.key.as_deref().is_some_and(valid_sha256);
        match rec.shm {
            Shm::None if rec.generation.is_none() && rec.key.is_none() && rec.users.is_none() => {}
            Shm::Attach if id_ok && rec.key.is_none() && rec.users.is_none() => {
                want.push((LockRole::ShmUsers, Some(rec.host), LockMode::Shared));
            }
            Shm::Fill if id_ok && key_ok && rec.users.is_some() && rec.timed == "exclusive" => {
                want.push((LockRole::ShmState, Some(rec.host), LockMode::Exclusive));
            }
            _ => return Err("the segment fields do not match its mode".into()),
        }
        if have != want {
            return Err("the locks do not match".into());
        }
        Ok(rec)
    }

    pub(crate) fn lock(&self, role: LockRole) -> &LockRec {
        self.locks.iter().find(|l| l.role == role).expect("checked")
    }
}

/// Whether the name `path` exists (not following a final link).
pub(crate) fn exists(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}
