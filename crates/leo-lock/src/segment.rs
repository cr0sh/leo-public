//! A host's resident segment: its locks, its advertisement, the generation's handshake, and the part holder that
//! publishes a generation and drains it.
//!
//! Each host has one segment directory (0700, made on first fill; no symbolic link is followed there):
//!
//! | Path | What |
//! |---|---|
//! | `state.lock` | flock, exclusive: the generation's part holder on this host, from the fill to the reclaim; only ever tried |
//! | `users.lock` | flock, shared: every attached grant, claimant and descendant; exclusive: a fill's proof (momentary), a draining holder, an end fence |
//! | `ad` | the advertisement ([`Advert`], JSON, at most 4 KiB, 0600): written by the part holder once it is ready, removed when it starts draining |
//! | `sock/<generation>` | the part holder's handshake socket |
//!
//! A generation is a random id, never reused. It names the advertisement's content, the socket, the handshake and a
//! release request, so a request for one generation never reaches another.
//!
//! Attaching (done by admission, the anchor and `lease-exec` through [`validate_attached`]) is, in this order:
//! hold `users.lock` shared; read the advertisement again and find the generation, the epoch, the recorded identity of
//! `users.lock` (the attacher's own descriptor's) and of `state.lock` (locked by someone); then a live handshake on
//! `sock/<generation>` answering `Ready` for the generation, the epoch and the host.
//!
//! The part holder ([`ResidentPart`]) stops new attachments before it waits: it removes the advertisement, closes and
//! removes its listener, and only then asks for `users.lock` exclusively. An attacher that held the shared lock and
//! then still saw the advertisement and got `Ready` took its lock before the holder's wait began, so the holder waits
//! for it; one that came later finds no advertisement or no listener, fails and lets its lock go. [`Drained`], the
//! only way to [`Drained::reclaim`] a generation's files, exists only with `users.lock` held exclusively. A holder that
//! gives up ([`DrainError::Abandoned`]) reclaims nothing: the next fill has to prove `users.lock` free itself. A
//! holder that dies frees `state.lock`; what it leaves (an advertisement, a socket file) is stale and is removed only
//! with both locks held exclusively.
//!
//! Nothing here ever unlocks a descriptor: a lock ends when its descriptions close.
//!
//! Trust boundary: the segment directory is private (0700) and its lock files are never removed or replaced. A
//! same-user process that does so is outside the model (it could as well delete the advertisement). The identity
//! checks are defence in depth: the advertisement records both lock files, a part leaves it in place when it finds one
//! replaced, and a fill and both fences fail closed on it; a replacement made after the advertisement was
//! legitimately removed is seen by no one.

use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::io::{self, Read, Write};
use std::mem::ManuallyDrop;
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, OpenOptionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::thread::sleep;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::anchor::{own_uid, peer_uid};
use crate::authority::{holds_exclusive, holds_shared};
use crate::boot::BootId;
use crate::dirfd::Dir;
use crate::identity::Identity;
use crate::journal::{InvalidRoots, check_plain, valid_id};
use crate::lease_fd::{LeaseFd, Mode, open_lock_file};
use crate::scope::HostSet;
use crate::wire::{FRAME_IO, no_sigpipe, read_frame, readable, valid_sha256, write_frame};

/// The advertisement's format version.
const ADVERT_VERSION: u32 = 2;
/// The largest advertisement.
const MAX_ADVERT: usize = 4096;
/// The longest Unix socket path: `sun_path` holds 104 bytes on macOS, its terminating NUL included.
const MAX_SOCKET_PATH: usize = 103;
/// The poll interval of a drain's wait for `users.lock` and of the serve loop's `stop`.
const POLL: Duration = Duration::from_millis(20);
/// The prefix of an advertisement being written.
const AD_TMP: &str = "ad.tmp.";

/// One host's segment directory and its index among the hosts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentRoots {
    host: u32,
    dir: PathBuf,
}

impl SegmentRoots {
    /// `dir` is host `host`'s segment directory (derived from the admission or anchor roots, never chosen per call):
    /// plain, absolute and UTF-8, with room for a handshake socket path (103 bytes). Nothing is created.
    pub(crate) fn new(host: u32, dir: &Path) -> Result<SegmentRoots, InvalidRoots> {
        if host >= 32 {
            return Err(InvalidRoots(format!("host {host}: below 32 is supported")));
        }
        check_plain(dir)?;
        let roots = SegmentRoots {
            host,
            dir: dir.to_owned(),
        };
        let longest = roots.fd_sock_path(&"0".repeat(32));
        if longest.as_os_str().len() > MAX_SOCKET_PATH {
            return Err(InvalidRoots(format!(
                "a handshake or descriptor socket in {} would be {} bytes long; at most {MAX_SOCKET_PATH} fit",
                dir.display(),
                longest.as_os_str().len()
            )));
        }
        Ok(roots)
    }

    pub fn host(&self) -> u32 {
        self.host
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn state_lock(&self) -> PathBuf {
        self.dir.join("state.lock")
    }

    pub fn users_lock(&self) -> PathBuf {
        self.dir.join("users.lock")
    }

    pub fn ad_path(&self) -> PathBuf {
        self.dir.join("ad")
    }

    pub fn sock_dir(&self) -> PathBuf {
        self.dir.join("sock")
    }

    pub fn sock_path(&self, generation: &str) -> PathBuf {
        self.sock_dir().join(generation)
    }

    /// The descriptor socket of `generation`: `sock/<generation>.fd`, beside its handshake socket.
    pub fn fd_sock_path(&self, generation: &str) -> PathBuf {
        self.sock_dir().join(format!("{generation}.fd"))
    }

    /// Makes the segment directory's parent, the directory and `sock/` (0700) where missing.
    fn ensure_dirs(&self) -> io::Result<()> {
        if let Some(parent) = self.dir.parent() {
            private_dir(parent)?;
        }
        private_dir(&self.dir)?;
        private_dir(&self.sock_dir())
    }

    /// Whether the segment directory exists (a symbolic link or a file there is an error).
    fn present(&self) -> io::Result<bool> {
        match fs::symlink_metadata(&self.dir) {
            Ok(md) if md.file_type().is_dir() => Ok(true),
            Ok(_) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{} is not a directory", self.dir.display()),
            )),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e),
        }
    }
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
                _ => private_dir(dir),
            }
        }
        Err(e) => Err(e),
    }
}

/// What can go wrong with a segment.
#[derive(Debug, thiserror::Error)]
pub enum SegmentError {
    /// The host has no usable segment (no directory, no lock file).
    #[error("no segment: {0}")]
    NoSegment(String),
    /// The generation is not attachable: no advertisement of it, other locks, no live holder, or a refusal.
    #[error("the segment generation is gone: {0}")]
    Gone(String),
    /// A malformed advertisement, argument or misuse.
    #[error("invalid: {0}")]
    Invalid(String),
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// A host's advertisement of a ready generation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Advert {
    pub(crate) version: u32,
    /// The generation (32 hex digits).
    pub generation: String,
    /// The committed lease epoch it was filled under.
    pub epoch: String,
    /// The host it is on.
    pub host: u32,
    pub(crate) hosts: u32,
    /// What the segment holds (64 hex digits; opaque here).
    pub key: String,
    pub(crate) state_dev: u64,
    pub(crate) state_ino: u64,
    pub(crate) users_dev: u64,
    pub(crate) users_ino: u64,
    /// The boot session of the part holder that published it: once the host booted since, the holder and every user
    /// of the generation are gone with that boot.
    pub(crate) boot: String,
    /// When it was published (unix seconds).
    pub since: u64,
}

impl Advert {
    /// Every host the generation covers.
    pub fn hosts(&self) -> HostSet {
        HostSet::new(self.hosts).expect("checked when decoded")
    }

    pub(crate) fn state(&self) -> Identity {
        Identity {
            dev: self.state_dev,
            ino: self.state_ino,
        }
    }

    pub(crate) fn users(&self) -> Identity {
        Identity {
            dev: self.users_dev,
            ino: self.users_ino,
        }
    }

    pub(crate) fn encode(&self) -> Vec<u8> {
        serde_json::to_vec(self).expect("an advertisement serializes")
    }

    /// Parses an advertisement found on host `host` and checks its form.
    pub(crate) fn decode(bytes: &[u8], host: u32) -> Result<Advert, String> {
        if bytes.len() > MAX_ADVERT {
            return Err(format!("{} bytes", bytes.len()));
        }
        let ad: Advert = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if ad.version != ADVERT_VERSION {
            return Err(format!("version {}", ad.version));
        }
        if !valid_id(&ad.generation) || !valid_id(&ad.epoch) || !valid_sha256(&ad.key) {
            return Err("a malformed id or key".into());
        }
        if ad.host != host {
            return Err(format!("it names host {}, found on host {host}", ad.host));
        }
        if !HostSet::new(ad.hosts).is_some_and(|h| h.contains(host)) {
            return Err("the host is not one of its hosts".into());
        }
        if BootId::parse(&ad.boot).ok().map(|b| b.as_str() == ad.boot) != Some(true) {
            return Err("a malformed boot session".into());
        }
        Ok(ad)
    }
}

/// Opens an existing regular file without following a symbolic link and without blocking on a FIFO.
fn open_plain(path: &Path) -> io::Result<fs::File> {
    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} is not a regular file", path.display()),
        ));
    }
    Ok(file)
}

/// The host's advertisement: `None` when there is none (or no segment directory); a malformed one, or a symbolic
/// link at its name or the directory's, is `Invalid`.
pub fn read_advert(roots: &SegmentRoots) -> Result<Option<Advert>, SegmentError> {
    let invalid = |e: io::Error| SegmentError::Invalid(e.to_string());
    if !roots.present().map_err(invalid)? {
        return Ok(None);
    }
    let path = roots.ad_path();
    let file = match open_plain(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
            return Err(SegmentError::Invalid(format!(
                "{} is a symbolic link",
                path.display()
            )));
        }
        Err(e) if e.kind() == io::ErrorKind::InvalidData => return Err(invalid(e)),
        Err(e) => return Err(e.into()),
    };
    let mut bytes = Vec::new();
    file.take(MAX_ADVERT as u64 + 1).read_to_end(&mut bytes)?;
    Advert::decode(&bytes, roots.host)
        .map(Some)
        .map_err(SegmentError::Invalid)
}

/// The handshake's requests, peer to part holder.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub(crate) enum Ask {
    /// Is the generation live and attachable, under this epoch, on this host? Asked by a process that attaches:
    /// the holder records its pid.
    Hello {
        generation: String,
        epoch: String,
        host: u32,
    },
    /// The same question, by a process that only looks (a residency check, a verification): not recorded.
    Probe {
        generation: String,
        epoch: String,
        host: u32,
    },
    /// Release the generation.
    Release { generation: String },
}

/// The part holder's answers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub(crate) enum Answer {
    Ready {
        generation: String,
        epoch: String,
        host: u32,
    },
    /// The release is taken: no new attachment succeeds from now on.
    Releasing {
        generation: String,
    },
    Refused,
}

/// Connects to the generation's handshake socket, each exchange bounded by [`FRAME_IO`]; `None` when no holder
/// listens there. A peer of another user is `Gone`.
fn connect(roots: &SegmentRoots, generation: &str) -> Result<Option<UnixStream>, SegmentError> {
    if !valid_id(generation) {
        return Err(SegmentError::Invalid(format!("generation {generation:?}")));
    }
    let path = roots.sock_path(generation);
    match fs::symlink_metadata(&path) {
        Ok(md) if md.file_type().is_socket() => {}
        Ok(_) => return Ok(None),
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e.into()),
    }
    let conn = match UnixStream::connect(&path) {
        Ok(c) => c,
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::NotFound
                    | io::ErrorKind::ConnectionRefused
                    | io::ErrorKind::ConnectionReset
            ) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e.into()),
    };
    conn.set_read_timeout(Some(FRAME_IO))?;
    conn.set_write_timeout(Some(FRAME_IO))?;
    no_sigpipe(conn.as_raw_fd());
    if peer_uid(&conn)? != own_uid() {
        return Err(SegmentError::Gone(
            "the handshake peer is another user".into(),
        ));
    }
    Ok(Some(conn))
}

/// Who asks a handshake.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Peer {
    /// A process that attaches (admission at the head, the anchor's `Try` and claim, `lease-exec` before its
    /// acknowledgement): the holder records its pid for [`ResidentPart::drain`]'s `on_deadline`.
    Attach,
    /// A process that only looks (a fill's residency check, a verification): not recorded.
    Probe,
}

/// The live handshake: the holder of `generation` on this host answers `Ready` for it, `epoch` and the host, within
/// [`FRAME_IO`] per exchange. Anything else is `Gone`.
pub(crate) fn handshake(
    roots: &SegmentRoots,
    generation: &str,
    epoch: &str,
    peer: Peer,
) -> Result<(), SegmentError> {
    let gone = |why: String| SegmentError::Gone(why);
    let Some(mut conn) = connect(roots, generation)? else {
        return Err(gone(format!(
            "no holder listens for generation {generation} on host {}",
            roots.host
        )));
    };
    let (generation_, epoch_, host) = (generation.into(), epoch.into(), roots.host);
    let ask = match peer {
        Peer::Attach => Ask::Hello {
            generation: generation_,
            epoch: epoch_,
            host,
        },
        Peer::Probe => Ask::Probe {
            generation: generation_,
            epoch: epoch_,
            host,
        },
    };
    write_frame(&mut conn, &ask).map_err(|e| gone(format!("the handshake failed: {e}")))?;
    match read_frame::<Answer>(&mut conn) {
        Ok(Answer::Ready {
            generation: g,
            epoch: e,
            host: h,
        }) if g == generation && e == epoch && h == roots.host => Ok(()),
        Ok(other) => Err(gone(format!("the holder answered {other:?}"))),
        Err(e) => Err(gone(format!("the handshake failed: {e}"))),
    }
}

/// What [`request_release`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReleaseOutcome {
    /// The generation's holder took the request: it no longer admits attachments and drains.
    Requested,
    /// No holder of the generation serves on this host (none ever, released already, draining, or dead).
    NotResident,
}

/// Asks the holder of `generation` on this host to release it, over the generation's own socket (so it can reach no
/// other generation). Safe to call again at any time: a holder that took a request already is `NotResident`.
pub fn request_release(
    roots: &SegmentRoots,
    generation: &str,
) -> Result<ReleaseOutcome, SegmentError> {
    let Some(mut conn) = connect(roots, generation)? else {
        return Ok(ReleaseOutcome::NotResident);
    };
    let gone = |e: &io::Error| {
        matches!(
            e.kind(),
            io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset
        )
    };
    let ask = Ask::Release {
        generation: generation.into(),
    };
    match write_frame(&mut conn, &ask) {
        Ok(()) => {}
        Err(e) if gone(&e) => return Ok(ReleaseOutcome::NotResident),
        Err(e) => return Err(e.into()),
    }
    match read_frame::<Answer>(&mut conn) {
        Ok(Answer::Releasing { generation: g }) if g == generation => Ok(ReleaseOutcome::Requested),
        Ok(other) => Err(SegmentError::Invalid(format!(
            "the holder answered {other:?}"
        ))),
        Err(crate::wire::FrameError::Eof) => Ok(ReleaseOutcome::NotResident),
        Err(crate::wire::FrameError::Io(e)) if gone(&e) => Ok(ReleaseOutcome::NotResident),
        Err(e) => Err(SegmentError::Io(io::Error::other(format!(
            "the release request: {e}"
        )))),
    }
}

/// The identity of the file behind a descriptor this process does not own.
fn fd_identity(fd: RawFd) -> io::Result<Identity> {
    // SAFETY: the descriptor stays open for the call (the caller holds it) and is never closed here.
    let file = ManuallyDrop::new(unsafe { fs::File::from_raw_fd(fd) });
    Identity::of(&file)
}

/// The checks of an attachment before its handshake, with `users` held shared: the advertisement names
/// `generation` and `epoch`, its recorded `users.lock` is the descriptor's file and the file at the name, and its
/// recorded `state.lock` is the file at the name. `users` must not hold `users.lock` exclusively (asking it for the
/// shared lock would downgrade it).
///
/// Whether someone holds `state.lock` is not probed here: a probe would take the lock for a moment when it is free and
/// so make a fill's try see a holder that is not there. The live handshake ([`validate_attached`]) proves it instead:
/// only a [`ResidentPart`] answers `Ready`, and a part holds `state.lock` exclusively from its creation until its
/// listener is gone.
pub(crate) fn check_advert(
    users: RawFd,
    generation: &str,
    epoch: &str,
    roots: &SegmentRoots,
) -> Result<Advert, SegmentError> {
    probe_users(users, roots)?;
    check_against_advert(users, generation, epoch, roots)
}

/// [`check_advert`]'s first step: `users` is a descriptor of the file at `users.lock`'s name (checked first: asking
/// for the shared lock may take it on a descriptor of another file), and holds it shared.
pub(crate) fn probe_users(users: RawFd, roots: &SegmentRoots) -> Result<(), SegmentError> {
    let gone = |why: String| SegmentError::Gone(why);
    let users_path = roots.users_lock();
    if fd_identity(users)? != Identity::at(&users_path)? {
        return Err(gone(
            "the users lock held is not the file at its name".into(),
        ));
    }
    match holds_shared(users, &users_path) {
        Ok(true) => Ok(()),
        Ok(false) => Err(gone("the users lock is not held shared".into())),
        Err(e) => Err(gone(format!("the users lock: {e}"))),
    }
}

/// [`check_advert`]'s second step, under the lock [`probe_users`] proved: the advertisement and the files at the names.
pub(crate) fn check_against_advert(
    users: RawFd,
    generation: &str,
    epoch: &str,
    roots: &SegmentRoots,
) -> Result<Advert, SegmentError> {
    let gone = |why: String| SegmentError::Gone(why);
    let users_path = roots.users_lock();
    let ad = match read_advert(roots) {
        Ok(Some(ad)) => ad,
        Ok(None) => return Err(gone("no advertisement".into())),
        Err(e) => return Err(gone(e.to_string())),
    };
    if ad.generation != generation || ad.epoch != epoch {
        return Err(gone(format!(
            "the advertisement is of generation {} under epoch {}",
            ad.generation, ad.epoch
        )));
    }
    // the name again, after the probe: a replacement since the first look must not validate against the old file
    if fd_identity(users)? != ad.users() || Identity::at(&users_path)? != ad.users() {
        return Err(gone("the users lock held is not the advertised one".into()));
    }
    let state_path = roots.state_lock();
    let state = open_lock_file(&state_path, false).map_err(|e| gone(e.to_string()))?;
    if Identity::of(&state)? != ad.state() {
        return Err(gone("the state lock is not the advertised one".into()));
    }
    Ok(ad)
}

/// The holder's proof check for a descriptor a client sent (SCM_RIGHTS) before it gets the segment's descriptor:
/// `users` must be a description of the file at `users.lock`'s name (no link followed), hold it shared (a fresh
/// description takes the shared lock for itself when only shared holders exist, and then holds it for real: the
/// drain waits for it too), and the advertisement must still name `generation` and `epoch` with that file and
/// `state.lock`. The holder removes the advertisement before it waits for `users.lock` exclusively, so a proof that
/// passes took its lock before that wait began and the drain waits for the client. `users` must not hold the lock
/// exclusively (a shared request would downgrade it); the holder's own descriptors never come here.
pub fn users_proof(
    users: RawFd,
    roots: &SegmentRoots,
    generation: &str,
    epoch: &str,
) -> Result<Advert, SegmentError> {
    check_advert(users, generation, epoch, roots)
}

/// Whether the holder of `generation` on this host answers a live handshake for `epoch` (a process that only looks:
/// not recorded as a peer). `Gone` says why not (no holder listens, another generation or epoch, a refusal).
pub fn probe(roots: &SegmentRoots, generation: &str, epoch: &str) -> Result<(), SegmentError> {
    handshake(roots, generation, epoch, Peer::Probe)
}

/// Whether `users` (held shared on `roots`' `users.lock`) is attached to the live `generation` under `epoch`:
/// [`check_advert`], then the live [`handshake`] as `peer`. Attachment is decided by this, never by holding the lock
/// alone.
pub(crate) fn validate_attached(
    users: RawFd,
    generation: &str,
    epoch: &str,
    roots: &SegmentRoots,
    peer: Peer,
) -> Result<Advert, SegmentError> {
    let ad = check_advert(users, generation, epoch, roots)?;
    handshake(roots, generation, epoch, peer)?;
    Ok(ad)
}

/// `users.lock` shared, without waiting: `None` when held exclusively. A missing segment directory or lock file is
/// `NoSegment`; nothing is created.
pub(crate) fn try_users_shared(roots: &SegmentRoots) -> Result<Option<LeaseFd>, SegmentError> {
    let none = |why: String| SegmentError::NoSegment(why);
    if !roots
        .present()
        .map_err(|e| SegmentError::Invalid(e.to_string()))?
    {
        return Err(none(format!("no segment directory on host {}", roots.host)));
    }
    let path = roots.users_lock();
    let file = match open_lock_file(&path, false) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Err(none(format!("no users lock on host {}", roots.host)));
        }
        Err(e) => return Err(e.into()),
    };
    Ok(LeaseFd::try_lock_file(file, &path, Mode::Shared)?)
}

/// What [`try_take_segment`] got.
#[derive(Debug)]
pub(crate) enum Take {
    /// Both locks, exclusively: no part holder and no user of the segment is left on the host.
    Taken { state: LeaseFd, users: LeaseFd },
    /// A part holder keeps `state.lock`.
    StateBusy,
    /// `state.lock` is free, but a user keeps `users.lock` (a dead or departed holder's users).
    UsersBusy,
}

/// A fill's try, without waiting: `state.lock` then `users.lock`, both exclusively, all or nothing. Makes the
/// segment directory on first use.
pub(crate) fn try_take_segment(roots: &SegmentRoots) -> Result<Take, SegmentError> {
    roots.ensure_dirs()?;
    let try_x =
        |path: &Path| LeaseFd::try_lock_file(open_lock_file(path, true)?, path, Mode::Exclusive);
    let Some(state) = try_x(&roots.state_lock())? else {
        return Ok(Take::StateBusy);
    };
    let Some(users) = try_x(&roots.users_lock())? else {
        return Ok(Take::UsersBusy);
    };
    Ok(Take::Taken { state, users })
}

/// Whether `fd` is a description of the file at `path` (no link followed) holding its lock exclusively.
fn holds_x(fd: &LeaseFd, path: &Path) -> io::Result<bool> {
    Ok(fd.mode() == Mode::Exclusive
        && fd.refers_to(path)?
        && holds_exclusive(fd.as_raw_fd(), path)?)
}

/// Removes a stale generation's files (the advertisement, one being written, every handshake socket), with both
/// locks held exclusively (`state` and `users`, from [`try_take_segment`]).
///
/// An advertisement that records other lock files than the ones held (a lock file was replaced since it was written)
/// is refused: the locks held then prove nothing about that generation's holder and users, who may still hold the old
/// files.
pub(crate) fn reclaim_stale(
    roots: &SegmentRoots,
    state: &LeaseFd,
    users: &LeaseFd,
) -> Result<(), SegmentError> {
    for (fd, path) in [(state, roots.state_lock()), (users, roots.users_lock())] {
        if !holds_x(fd, &path)? {
            return Err(SegmentError::Invalid(format!(
                "{} is not held exclusively",
                path.display()
            )));
        }
    }
    if let Ok(Some(ad)) = read_advert(roots)
        && (ad.state() != state.identity()? || ad.users() != users.identity()?)
    {
        return Err(SegmentError::Invalid(format!(
            "the advertisement of generation {} names other lock files than {}'s: replaced since; not reclaiming",
            ad.generation,
            roots.dir.display()
        )));
    }
    Ok(sweep(&roots.dir)?)
}

/// Removes the advertisement, any advertisement being written and every handshake socket of the segment directory
/// `dir`.
fn sweep(dir: &Path) -> io::Result<()> {
    remove_if_present(&dir.join("ad"))?;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().starts_with(AD_TMP) {
            remove_if_present(&entry.path())?;
        }
    }
    match fs::read_dir(dir.join("sock")) {
        Ok(it) => {
            for entry in it {
                remove_if_present(&entry?.path())?;
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    Ok(())
}

/// An epoch end's hold of one host's segment: both locks exclusively, until it is dropped.
#[derive(Debug)]
pub(crate) struct SegmentFence {
    _state: LeaseFd,
    _users: LeaseFd,
}

/// The epoch end's fence of the segment directory `dir` of host `host`, called with the epoch's journal lock held
/// exclusively (no grant, fill or part holder of the epoch is left, and none can start): `Ok(None)` when there is no
/// segment directory; `Err(what)` when its state or users lock is held (a part holder, or a user that kept the users
/// lock past its grant) or it cannot be used; else both locks exclusively, the advertisement and sockets removed.
///
/// A standing advertisement must read whole as the normal reader reads it ([`Advert::decode`]: its size, format,
/// ids, key, host, hosts and a boot session as the kernel gives it) and name the lock files held. Published in
/// `current` (the boot measured now), it must name them exactly (device and inode). Published in another boot, its
/// holder and users died with that boot, and only the inode numbers must match: a reboot may renumber the device. An
/// advertisement that does not read (an older format among them) proves nothing either way and fails closed,
/// sweeping nothing.
pub(crate) fn fence_dir(
    dir: &Path,
    host: u32,
    current: &BootId,
) -> Result<Option<SegmentFence>, String> {
    match Dir::open(dir) {
        Ok(Some(d)) => fence_dir_in(&d, host, current).map(Some),
        Ok(None) => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

/// [`fence_dir`] of the segment directory `dir`, already open: every lock, read and removal goes through it.
pub(crate) fn fence_dir_in(dir: &Dir, host: u32, current: &BootId) -> Result<SegmentFence, String> {
    let at = |e: io::Error| format!("{}: {e}", dir.path().display());
    let try_x = |name: &str| -> io::Result<Option<LeaseFd>> {
        let file = dir.lock_file(name, true)?.ok_or(io::ErrorKind::NotFound)?;
        LeaseFd::try_lock_file(file, &dir.join(name), Mode::Exclusive)
    };
    let Some(state) = try_x("state.lock").map_err(at)? else {
        return Err("the segment state lock".into());
    };
    let Some(users) = try_x("users.lock").map_err(at)? else {
        return Err("the segment users lock".into());
    };
    // an advertisement naming other lock files (one was replaced since): a holder or users of that generation may
    // still hold the old files, so these locks prove nothing; fail closed, sweeping nothing
    if let Some(file) = dir.existing(OsStr::new("ad")).map_err(at)? {
        let mut bytes = Vec::new();
        file.take(MAX_ADVERT as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(at)?;
        let ad = Advert::decode(&bytes, host)
            .map_err(|why| format!("an advertisement that does not read ({why}); nothing swept"))?;
        let boot = BootId::parse(&ad.boot).map_err(|why| format!("the advertisement: {why}"))?;
        let (state_id, users_id) = (state.identity().map_err(at)?, users.identity().map_err(at)?);
        let same = if boot == *current {
            ad.state() == state_id && ad.users() == users_id
        } else {
            ad.state_ino == state_id.ino && ad.users_ino == users_id.ino
        };
        if !same {
            return Err("an advertisement naming replaced segment lock files".into());
        }
    }
    sweep_in(dir).map_err(at)?;
    Ok(SegmentFence {
        _state: state,
        _users: users,
    })
}

/// [`sweep`] through the open segment directory `dir`.
fn sweep_in(dir: &Dir) -> io::Result<()> {
    dir.remove(OsStr::new("ad"))?;
    for name in dir.names()? {
        if name.to_string_lossy().starts_with(AD_TMP) {
            dir.remove(&name)?;
        }
    }
    if let Some(sock) = dir.sub("sock")? {
        for name in sock.names()? {
            sock.remove(&name)?;
        }
    }
    Ok(())
}

fn remove_if_present(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(io::Error::new(
            e.kind(),
            format!("remove {}: {e}", path.display()),
        )),
        _ => Ok(()),
    }
}

/// The part holder's steps, for the hook of the process tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SegmentStep {
    /// The listener is bound and the advertisement written.
    Published,
    /// A handshake was answered `Ready`.
    Answered,
    /// Draining began: the advertisement is removed; the listener is still open.
    AdRemoved,
    /// The listener is closed and its socket removed.
    ListenerClosed,
    /// `users.lock` was tried exclusively and is busy.
    UsersBusy,
    /// `users.lock` is held exclusively.
    Drained,
    /// The generation's files are removed and both locks closed.
    Reclaimed,
}

impl SegmentStep {
    const ALL: [SegmentStep; 7] = [
        SegmentStep::Published,
        SegmentStep::Answered,
        SegmentStep::AdRemoved,
        SegmentStep::ListenerClosed,
        SegmentStep::UsersBusy,
        SegmentStep::Drained,
        SegmentStep::Reclaimed,
    ];
}

/// The names [`ResidentPart::with_hook`]'s hook is called with, in protocol order.
#[doc(hidden)]
pub fn segment_step_names() -> Vec<String> {
    SegmentStep::ALL.iter().map(|s| format!("{s:?}")).collect()
}

type Hook = Box<dyn FnMut(&str) + Send>;

fn step(hook: &mut Hook, s: SegmentStep) {
    hook(&format!("{s:?}"));
}

/// A published generation's listener. Dropping it (the part ends without draining) removes the advertisement and
/// the socket; its holder still keeps `state.lock` then, so they are its own.
///
/// The advertisement is the only record of which lock files the generation's users and holder hold: when a lock file
/// at its name is no longer the recorded one (replaced), it is left in place, so a fill and both fences keep failing
/// closed on it. A replacement made after the advertisement was removed is seen by no one (see the module doc).
struct Published {
    listener: Option<UnixListener>,
    ad: PathBuf,
    sock: PathBuf,
    /// `users.lock` and `state.lock`: their paths and the identities the advertisement records.
    locks: [(PathBuf, Identity); 2],
}

impl Published {
    /// Whether a lock file at its name is no longer the recorded one.
    fn replaced(&self) -> bool {
        self.locks
            .iter()
            .any(|(path, id)| Identity::at(path).ok() != Some(*id))
    }

    /// Stops new attachments: removes the advertisement (unless a lock file was replaced: [`DrainError::UsersReplaced`]
    /// then, the advertisement left in place), then closes and removes the listener.
    fn stop(mut self, hook: &mut Hook) -> Result<(), DrainError> {
        let replaced = self.replaced();
        let ad = if replaced {
            Ok(())
        } else {
            remove_if_present(&self.ad)
        };
        step(hook, SegmentStep::AdRemoved);
        self.listener = None;
        let sock = remove_if_present(&self.sock);
        step(hook, SegmentStep::ListenerClosed);
        if replaced {
            // Drop must not remove it either
            self.ad = PathBuf::new();
            return Err(DrainError::UsersReplaced);
        }
        Ok(ad.and(sock)?)
    }
}

impl Drop for Published {
    fn drop(&mut self) {
        if !self.ad.as_os_str().is_empty() && !self.replaced() {
            let _ = remove_if_present(&self.ad);
        }
        self.listener = None;
        let _ = remove_if_present(&self.sock);
    }
}

enum Phase {
    Unpublished,
    Serving(Published),
    /// Published once and stopped, or a publication failed: it never publishes again.
    Stopped,
}

/// How [`ResidentPart::serve`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServeEnd {
    /// A release of this generation was requested: the advertisement and the listener are gone already.
    Released,
    /// `stop` said so; still published.
    Stopped,
    /// The deadline passed; still published.
    Deadline,
}

/// Why [`ResidentPart::drain`] has no [`Drained`]. In every case the part's locks are closed and nothing is
/// reclaimed: the next fill must prove `users.lock` free itself.
#[derive(Debug, thiserror::Error)]
pub enum DrainError {
    /// `stop` said to give up while users remained.
    #[error("abandoned while the segment still had users")]
    Abandoned,
    /// `users.lock` (or `state.lock`) is no longer the file the generation recorded; the advertisement is left in
    /// place, so a fill and the epoch end keep failing closed on it.
    #[error("a segment lock file was replaced")]
    UsersReplaced,
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// One host's part of a resident generation, held by its part holder: the holder's lease lock (the epoch's, or a
/// remote host's lease lock) and `state.lock` exclusively. Made only from a fill's grant (one part per host, once).
pub struct ResidentPart {
    roots: SegmentRoots,
    generation: String,
    epoch: String,
    hosts: HostSet,
    key: String,
    users: Identity,
    /// The boot session the part runs in, written in the advertisement.
    boot: BootId,
    /// Declared before the locks: a part dropped while published closes its listener (and removes its files)
    /// before `state.lock` closes.
    phase: Phase,
    state: LeaseFd,
    holder: LeaseFd,
    /// The pids of the peers that attached through a handshake (`Hello` answered `Ready`; never a `Probe`).
    peers: Vec<u32>,
    hook: Hook,
}

impl fmt::Debug for ResidentPart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResidentPart")
            .field("host", &self.roots.host)
            .field("generation", &self.generation)
            .finish_non_exhaustive()
    }
}

impl ResidentPart {
    /// The part of `generation` (filled under `epoch`, covering `hosts`, holding `key`) on `roots`' host, from the
    /// fill's descriptors: `holder` keeps the epoch (or the remote lease) from ending, `state` holds `state.lock`
    /// exclusively, and `users` is the identity of the `users.lock` the fill proved free. `boot` is the boot session
    /// it runs in (the epoch's on the lock host, the measured one on a remote host), for its advertisement.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        roots: SegmentRoots,
        generation: &str,
        epoch: &str,
        hosts: HostSet,
        key: &str,
        holder: LeaseFd,
        state: LeaseFd,
        users: Identity,
        boot: BootId,
    ) -> Result<ResidentPart, SegmentError> {
        if !valid_id(generation) || !valid_id(epoch) || !valid_sha256(key) {
            return Err(SegmentError::Invalid("a malformed id or key".into()));
        }
        if !hosts.contains(roots.host) {
            return Err(SegmentError::Invalid(format!(
                "host {} is not one of the generation's",
                roots.host
            )));
        }
        let path = roots.state_lock();
        if !holds_x(&state, &path)? {
            return Err(SegmentError::Invalid(format!(
                "{} is not held exclusively",
                path.display()
            )));
        }
        if Identity::at(&roots.users_lock())? != users {
            return Err(SegmentError::Invalid(
                "the users lock is not the one the fill proved free".into(),
            ));
        }
        Ok(ResidentPart {
            roots,
            generation: generation.into(),
            epoch: epoch.into(),
            hosts,
            key: key.into(),
            users,
            boot,
            state,
            holder,
            phase: Phase::Unpublished,
            peers: Vec::new(),
            hook: Box::new(|_| {}),
        })
    }

    /// Calls `hook` after each step (by name, as in [`segment_step_names`]). For the process tests.
    #[doc(hidden)]
    pub fn with_hook(mut self, hook: impl FnMut(&str) + Send + 'static) -> ResidentPart {
        self.hook = Box::new(hook);
        self
    }

    /// The segment directory this part lives in.
    pub fn roots(&self) -> &SegmentRoots {
        &self.roots
    }

    /// The committed epoch the generation was filled under.
    pub fn epoch(&self) -> &str {
        &self.epoch
    }

    /// What the segment holds (64 hex digits, the fill's key).
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Every host the generation covers.
    pub fn hosts(&self) -> HostSet {
        self.hosts
    }

    pub fn generation(&self) -> &str {
        &self.generation
    }

    pub fn host(&self) -> u32 {
        self.roots.host
    }

    /// Makes the generation attachable on this host, once: binds `sock/<generation>`, then writes the advertisement.
    /// A second call, or one after a failed one, is refused.
    pub fn publish(&mut self) -> Result<(), SegmentError> {
        if !matches!(self.phase, Phase::Unpublished) {
            return Err(SegmentError::Invalid(
                "a part publishes at most once".into(),
            ));
        }
        self.phase = Phase::Stopped;
        self.roots.ensure_dirs()?;
        let state_id = self.state.identity()?;
        let sock = self.roots.sock_path(&self.generation);
        let listener = UnixListener::bind(&sock)?;
        let published = Published {
            listener: Some(listener),
            ad: self.roots.ad_path(),
            sock,
            locks: [
                (self.roots.users_lock(), self.users),
                (self.roots.state_lock(), state_id),
            ],
        };
        // from here on a failure removes the socket (and an advertisement) again
        published
            .listener
            .as_ref()
            .expect("just bound")
            .set_nonblocking(true)?;
        self.write_ad()?;
        self.phase = Phase::Serving(published);
        step(&mut self.hook, SegmentStep::Published);
        Ok(())
    }

    fn write_ad(&self) -> io::Result<()> {
        let state = self.state.identity()?;
        let ad = Advert {
            version: ADVERT_VERSION,
            generation: self.generation.clone(),
            epoch: self.epoch.clone(),
            host: self.roots.host,
            hosts: self.hosts.bits(),
            key: self.key.clone(),
            state_dev: state.dev,
            state_ino: state.ino,
            users_dev: self.users.dev,
            boot: self.boot.as_str().to_owned(),
            users_ino: self.users.ino,
            since: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
        };
        let tmp = self.roots.dir.join(format!("{AD_TMP}{}", self.generation));
        let written = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&tmp)
            .and_then(|mut f| f.write_all(&ad.encode()))
            .and_then(|()| fs::rename(&tmp, self.roots.ad_path()));
        if written.is_err() {
            let _ = remove_if_present(&tmp);
        }
        written
    }

    /// Answers handshakes (one at a time, each bounded by [`FRAME_IO`]) until a release of this generation is
    /// requested, `stop` says so (asked every 20 ms) or `deadline` passes. Only a published part serves.
    pub fn serve(
        &mut self,
        deadline: Instant,
        mut stop: impl FnMut() -> bool,
    ) -> Result<ServeEnd, SegmentError> {
        loop {
            let Phase::Serving(published) = &self.phase else {
                return Err(SegmentError::Invalid("the part is not serving".into()));
            };
            let listener = published.listener.as_ref().expect("open while serving");
            if stop() {
                return Ok(ServeEnd::Stopped);
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(ServeEnd::Deadline);
            }
            if !readable(listener.as_raw_fd(), deadline.min(now + POLL))? {
                continue;
            }
            // an error is a peer that gave up before the accept, or a spurious wake
            if let Ok((conn, _)) = listener.accept()
                && let Some(end) = self.answer(conn)
            {
                return Ok(end);
            }
        }
    }

    /// One handshake connection.
    fn answer(&mut self, mut conn: UnixStream) -> Option<ServeEnd> {
        let setup = conn
            .set_nonblocking(false)
            .and_then(|()| conn.set_read_timeout(Some(FRAME_IO)))
            .and_then(|()| conn.set_write_timeout(Some(FRAME_IO)));
        if setup.is_err() || peer_uid(&conn).ok() != Some(own_uid()) {
            return None;
        }
        no_sigpipe(conn.as_raw_fd());
        let ask = read_frame::<Ask>(&mut conn);
        let attaching = matches!(ask, Ok(Ask::Hello { .. }));
        match ask {
            Ok(
                Ask::Hello {
                    generation,
                    epoch,
                    host,
                }
                | Ask::Probe {
                    generation,
                    epoch,
                    host,
                },
            ) if generation == self.generation
                && epoch == self.epoch
                && host == self.roots.host =>
            {
                // only a process that attaches is a peer to name at the drain's deadline (a hint, see `drain`)
                if attaching
                    && let Some(pid) = peer_pid(&conn)
                    && !self.peers.contains(&pid)
                {
                    self.peers.push(pid);
                }
                let ready = Answer::Ready {
                    generation,
                    epoch,
                    host,
                };
                if write_frame(&mut conn, &ready).is_ok() && attaching {
                    step(&mut self.hook, SegmentStep::Answered);
                }
                None
            }
            Ok(Ask::Release { generation }) if generation == self.generation => {
                if let Phase::Serving(published) =
                    std::mem::replace(&mut self.phase, Phase::Stopped)
                    && let Err(e) = published.stop(&mut self.hook)
                {
                    tracing::warn!("[segment] stopping new attachments: {e}");
                }
                let _ = write_frame(&mut conn, &Answer::Releasing { generation });
                Some(ServeEnd::Released)
            }
            Ok(_) => {
                let _ = write_frame(&mut conn, &Answer::Refused);
                None
            }
            Err(_) => None,
        }
    }

    /// Releases the generation on this host: stops new attachments (the advertisement goes, then the listener), then
    /// waits for `users.lock` exclusively, polling every 20 ms. When `deadline` passes, `on_deadline` gets the pids of
    /// the peers that attached through a handshake (once) and the wait goes on; only `stop` ends it without a
    /// [`Drained`] ([`DrainError::Abandoned`]: `state.lock` closes with the part, nothing is reclaimed).
    ///
    /// The pids are unverified hints: a peer may have exited, or its pid been reused, and a holder of the users lock
    /// may never have handshaken (a descendant that inherited it). They are never a list of processes to kill.
    pub fn drain(
        self,
        deadline: Instant,
        on_deadline: impl FnOnce(&[u32]),
        mut stop: impl FnMut() -> bool,
    ) -> Result<Drained, DrainError> {
        let ResidentPart {
            roots,
            generation,
            users,
            state,
            holder,
            phase,
            peers,
            mut hook,
            ..
        } = self;
        let mut on_deadline = Some(on_deadline);
        let waited = (|| {
            if let Phase::Serving(published) = phase {
                published.stop(&mut hook)?;
            }
            let path = roots.users_lock();
            let file = open_lock_file(&path, false)?;
            if Identity::of(&file)? != users {
                return Err(DrainError::UsersReplaced);
            }
            loop {
                // a copy of the description: a busy try closes only the copy
                if let Some(users) =
                    LeaseFd::try_lock_file(file.try_clone()?, &path, Mode::Exclusive)?
                {
                    step(&mut hook, SegmentStep::Drained);
                    return Ok(users);
                }
                step(&mut hook, SegmentStep::UsersBusy);
                if stop() {
                    return Err(DrainError::Abandoned);
                }
                if Instant::now() >= deadline
                    && let Some(f) = on_deadline.take()
                {
                    f(&peers);
                }
                sleep(POLL);
            }
        })();
        match waited {
            Ok(users) => Ok(Drained {
                roots,
                generation,
                state,
                users,
                _holder: holder,
                hook,
            }),
            Err(e) => {
                // the segment lock before the holder's lease lock: an epoch end that waits for the lease lock then
                // finds the segment free, rather than busy for a moment
                drop(state);
                drop(holder);
                Err(e)
            }
        }
    }
}

/// The pid of the process at the other end of a Unix socket (`LOCAL_PEERPID`).
fn peer_pid(sock: &UnixStream) -> Option<u32> {
    let mut pid: libc::pid_t = 0;
    let mut len = size_of::<libc::pid_t>() as libc::socklen_t;
    // SAFETY: getsockopt writes at most `len` bytes into `pid`.
    let rc = unsafe {
        libc::getsockopt(
            sock.as_raw_fd(),
            libc::SOL_LOCAL,
            libc::LOCAL_PEERPID,
            (&raw mut pid).cast(),
            &mut len,
        )
    };
    (rc == 0 && pid > 0).then_some(pid as u32)
}

/// A drained part: `users.lock` and `state.lock` held exclusively, so no part holder and no user of the generation is
/// left on the host.
pub struct Drained {
    roots: SegmentRoots,
    generation: String,
    state: LeaseFd,
    users: LeaseFd,
    _holder: LeaseFd,
    hook: Hook,
}

impl fmt::Debug for Drained {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Drained")
            .field("host", &self.roots.host)
            .field("generation", &self.generation)
            .finish_non_exhaustive()
    }
}

impl Drained {
    pub fn generation(&self) -> &str {
        &self.generation
    }

    /// Removes the generation's files (and any stale ones: the advertisement, every handshake socket), then closes
    /// `users.lock` and `state.lock`. The locks close also when the removal fails.
    pub fn reclaim(self) -> Result<(), SegmentError> {
        let Drained {
            roots,
            state,
            users,
            _holder,
            mut hook,
            ..
        } = self;
        let swept = sweep(&roots.dir);
        drop(users);
        drop(state);
        drop(_holder);
        step(&mut hook, SegmentStep::Reclaimed);
        Ok(swept?)
    }
}
