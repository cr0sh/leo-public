//! The lease epoch's journal: one small file, replaced atomically and durably, that records what a cutover has
//! made, so a later process can finish or undo it after a crash.
//!
//! Layout, all in the journal directory of [`Roots`]:
//!
//! - `journal`: line 1 `leo-epoch-journal 3 <body length> <sha256 of the body, hex>`, then exactly that many bytes of
//!   JSON ([`Record`]), then one newline, then the end of the file. At most [`MAX_SIZE`] bytes. Anything else, a
//!   symbolic link, a directory or another kind of file at the name included, is corrupt: it is reported and left
//!   in place, never repaired. Older formats are corrupt too and never migrated: format 1 (no binding) was never
//!   committed outside tests, and a format 2 journal (no machine or volume identity) is ended only by the build that
//!   began it.
//! - `journal.tmp.<pid>.<n>`: a new version being written. Each write creates a fresh one (exclusive, no links
//!   followed), writes it, flushes it to the drive (`F_FULLFSYNC`), renames it over `journal` and flushes the
//!   directory. A reader sees the old record or the new one whole. Only the holder of `journal.lock` writes, so
//!   leftover temporary files are removed when that lock is taken.
//! - `journal.lock`: the `flock` that serializes every change, taken exclusively and without waiting. A grant holds
//!   it shared for its whole life (`crate::admission`), so no change can be made while one lives.
//! - `journal.gate`: held exclusively by a drain (`Epoch::lock_draining`) that waits for the shared holders to end;
//!   an admission that finds it held refuses, so the drain is not starved.
//!
//! Each write carries a sequence number one above the one on disk, and checks the one on disk first: a journal
//! changed by anything else is refused.

use std::ffi::CString;
use std::fs::File;
use std::io::{self, Read, Write};
use std::ops::ControlFlow;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::macos::fs::MetadataExt;
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::Identity;
use crate::lease_fd::{LeaseFd, Mode, open_lock_file};
use crate::wire::AnchorId;

/// The journal file's name in the journal directory.
pub(crate) const JOURNAL: &str = "journal";
/// The serialization lock's name in the journal directory.
pub(crate) const JOURNAL_LOCK: &str = "journal.lock";
/// The prefix of a journal version being written.
pub(crate) const TEMP_PREFIX: &str = "journal.tmp.";
/// The drain gate's name in the journal directory: held exclusively by a drain that waits for the grants to end,
/// probed shared by every admission.
pub(crate) const JOURNAL_GATE: &str = "journal.gate";
const MAGIC: &str = "leo-epoch-journal";
const VERSION: u32 = 3;
/// The largest journal file accepted.
pub const MAX_SIZE: u64 = 64 * 1024;

/// The two lock names a lease epoch guards, in publication order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GuardName {
    /// `<state>/dfly2-lock`, the second coarse lock name guarded by the epoch journal.
    #[serde(rename = "dfly2-lock")]
    Dfly2Lock,
    /// `<state>/lock`, the whole-machine mutex name used by older builds.
    #[serde(rename = "lock")]
    Lock,
}

impl GuardName {
    /// Both names, in the order they are published and retired.
    pub const ALL: [GuardName; 2] = [GuardName::Dfly2Lock, GuardName::Lock];

    /// The suffix of the guard's private directory name, `<id>-<suffix>`.
    pub fn suffix(self) -> &'static str {
        match self {
            GuardName::Dfly2Lock => "dfly2-lock",
            GuardName::Lock => "lock",
        }
    }
}

/// How far a cutover got, as the journal records it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    /// The epoch's id and private paths are recorded; nothing else exists yet (or a private directory being made).
    Intent,
    /// Both private directories exist and their identities are recorded; nothing was published yet, or some of it.
    Planned,
    /// Both guards were published and verified.
    Committed,
    /// Retirement has begun; it only goes forward.
    Ending,
}

/// The four paths a lease epoch uses, given explicitly (never defaults or environment variables).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Roots {
    journal_dir: PathBuf,
    private_dir: PathBuf,
    lock: PathBuf,
    dfly2_lock: PathBuf,
}

/// Whether `p` is an absolute UTF-8 path with a final name, written plainly (no `.`, `..`, doubled or trailing
/// separators).
pub(crate) fn check_plain(p: &Path) -> Result<(), InvalidRoots> {
    let plain: PathBuf = p.components().collect();
    if !p.is_absolute()
        || p.to_str().is_none()
        || plain.as_os_str() != p.as_os_str()
        || p.file_name().is_none()
        || p.components()
            .any(|c| matches!(c, Component::CurDir | Component::ParentDir))
    {
        return Err(InvalidRoots(format!(
            "{p:?} is not a plain absolute UTF-8 path"
        )));
    }
    Ok(())
}

#[derive(Debug, thiserror::Error)]
#[error("invalid epoch roots: {0}")]
pub struct InvalidRoots(pub String);

impl Roots {
    /// Checks the paths and the directories they live in: all absolute, UTF-8 and written plainly (no `.`, `..`,
    /// doubled or trailing separators); all four distinct and none inside another; the journal and private
    /// directories and the public names' parents existing directories; the private directory on the same device as
    /// both public names (identities are device and inode).
    pub fn new(
        journal_dir: &Path,
        private_dir: &Path,
        lock: &Path,
        dfly2_lock: &Path,
    ) -> Result<Roots, InvalidRoots> {
        let roots = Roots::shaped(journal_dir, private_dir, lock, dfly2_lock)?;
        let dir = |p: &Path| -> Result<u64, InvalidRoots> {
            match std::fs::metadata(p) {
                Ok(md) if md.is_dir() => Ok(md.st_dev()),
                Ok(_) => Err(InvalidRoots(format!("{} is not a directory", p.display()))),
                Err(e) => Err(InvalidRoots(format!("{}: {e}", p.display()))),
            }
        };
        dir(&roots.journal_dir)?;
        let private = dir(&roots.private_dir)?;
        for public in [&roots.lock, &roots.dfly2_lock] {
            let parent = public.parent().expect("checked: has a parent");
            if dir(parent)? != private {
                return Err(InvalidRoots(format!(
                    "{} and {} are on different devices",
                    roots.private_dir.display(),
                    parent.display()
                )));
            }
        }
        Ok(roots)
    }

    /// The checks of [`Roots::new`] that need no filesystem.
    fn shaped(
        journal_dir: &Path,
        private_dir: &Path,
        lock: &Path,
        dfly2_lock: &Path,
    ) -> Result<Roots, InvalidRoots> {
        let all = [journal_dir, private_dir, lock, dfly2_lock];
        for p in all {
            check_plain(p)?;
        }
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                if a.starts_with(b) || b.starts_with(a) {
                    return Err(InvalidRoots(format!(
                        "{} and {} overlap",
                        a.display(),
                        b.display()
                    )));
                }
            }
        }
        Ok(Roots {
            journal_dir: journal_dir.to_owned(),
            private_dir: private_dir.to_owned(),
            lock: lock.to_owned(),
            dfly2_lock: dfly2_lock.to_owned(),
        })
    }

    pub fn journal_dir(&self) -> &Path {
        &self.journal_dir
    }

    pub fn private_dir(&self) -> &Path {
        &self.private_dir
    }

    /// The public lock name `name` guards.
    pub fn public(&self, name: GuardName) -> &Path {
        match name {
            GuardName::Dfly2Lock => &self.dfly2_lock,
            GuardName::Lock => &self.lock,
        }
    }

    /// The private directory of the guard `name` in epoch `id`: unique per epoch and per guard.
    pub fn private(&self, id: &str, name: GuardName) -> PathBuf {
        self.private_dir.join(format!("{id}-{}", name.suffix()))
    }

    fn to_rec(&self) -> RootsRec {
        let s = |p: &Path| p.to_str().expect("checked: UTF-8").to_owned();
        RootsRec {
            journal_dir: s(&self.journal_dir),
            private_dir: s(&self.private_dir),
            lock: s(&self.lock),
            dfly2_lock: s(&self.dfly2_lock),
        }
    }
}

/// A file identity as recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct IdRec {
    pub dev: u64,
    pub ino: u64,
}

impl From<Identity> for IdRec {
    fn from(i: Identity) -> Self {
        IdRec {
            dev: i.dev,
            ino: i.ino,
        }
    }
}

impl From<IdRec> for Identity {
    fn from(i: IdRec) -> Self {
        Identity {
            dev: i.dev,
            ino: i.ino,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RootsRec {
    pub journal_dir: String,
    pub private_dir: String,
    pub lock: String,
    pub dfly2_lock: String,
}

impl RootsRec {
    /// The roots, checked for shape only (the record is read without touching the filesystem further).
    pub(crate) fn roots(&self) -> Result<Roots, InvalidRoots> {
        Roots::shaped(
            Path::new(&self.journal_dir),
            Path::new(&self.private_dir),
            Path::new(&self.lock),
            Path::new(&self.dfly2_lock),
        )
    }
}

/// One guard as recorded: its names, and from [`Phase::Planned`] on the identities of its directory and owner file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GuardRec {
    pub name: GuardName,
    pub public: String,
    pub private: String,
    pub dir: Option<IdRec>,
    pub owner: Option<IdRec>,
}

/// What an epoch is bound to beyond its guards; always written, never defaulted.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub(crate) enum Binding {
    /// The guards only ([`crate::Locked::begin`]): no admission topology, so it admits nothing and grants nothing;
    /// [`crate::Locked::end`] ends it.
    GuardOnly,
    /// The admission and fence topology fixed at begin ([`crate::Locked::begin_managed`]): admission and `verify`
    /// require these exact roots, and only [`crate::end_epoch`], with every remote host fenced, ends it.
    Managed(TopologyRec),
}

/// The admission roots of a managed epoch, as recorded: everything [`crate::AdmissionRoots`] holds beside the
/// epoch's own roots, with each remote host's measured anchor identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TopologyRec {
    pub admission_dir: String,
    pub timed_lock: String,
    pub lock_host: u32,
    /// Host `h` at index `h`.
    pub hosts: Vec<HostRec>,
}

/// One host of a managed epoch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub(crate) enum HostRec {
    /// A GPU lock file on the lock host's machine.
    Local { gpu_lock: String },
    /// Another machine, reached through its anchor, as it measured itself before begin.
    Remote(AnchorId),
}

impl TopologyRec {
    /// The recorded anchor of remote host `host`.
    pub(crate) fn anchor(&self, host: u32) -> Option<&AnchorId> {
        match self.hosts.get(host as usize)? {
            HostRec::Remote(a) => Some(a),
            HostRec::Local { .. } => None,
        }
    }

    /// The remote hosts, ascending.
    pub(crate) fn remote_hosts(&self) -> Vec<u32> {
        (0..self.hosts.len() as u32)
            .filter(|h| self.anchor(*h).is_some())
            .collect()
    }

    fn check(&self) -> Result<(), String> {
        if self.hosts.is_empty() || self.hosts.len() > 32 {
            return Err(format!("{} hosts", self.hosts.len()));
        }
        if !matches!(
            self.hosts.get(self.lock_host as usize),
            Some(HostRec::Local { .. })
        ) {
            return Err(format!("lock host {} is not a local host", self.lock_host));
        }
        let plain = |p: &str| check_plain(Path::new(p)).map_err(|e| e.to_string());
        plain(&self.admission_dir)?;
        plain(&self.timed_lock)?;
        for (h, host) in self.hosts.iter().enumerate() {
            if let HostRec::Remote(a) = host
                && self.hosts[..h]
                    .iter()
                    .any(|o| matches!(o, HostRec::Remote(b) if b.same_namespace(a)))
            {
                return Err(format!("host {h}'s anchor is another host's namespace"));
            }
            match host {
                HostRec::Local { gpu_lock } => plain(gpu_lock)?,
                HostRec::Remote(a) => {
                    a.check()?;
                    if a.host as usize != h {
                        return Err(format!(
                            "the anchor of host {} recorded as host {h}",
                            a.host
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// The journal's content.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Record {
    /// The epoch's id: 32 lower-case hex digits.
    pub id: String,
    /// 1 for the first version, one more for each write.
    pub seq: u64,
    pub phase: Phase,
    /// The boot session the record was written in.
    pub boot: String,
    /// `kern.boottime` seconds at the write, for messages only.
    pub boot_time: Option<u64>,
    /// The fingerprint of the lock host's hardware UUID ([`crate::machine`]), measured at begin.
    pub machine: String,
    /// The fingerprint of the UUID of the volume the private directory is on (the guards' volume), measured at
    /// begin.
    pub volume: String,
    pub roots: RootsRec,
    /// The owner text both guards hold.
    pub owner_sha256: String,
    pub owner_len: u64,
    /// In publication order: [`GuardName::Dfly2Lock`], then [`GuardName::Lock`].
    pub guards: [GuardRec; 2],
    /// Guards only, or the admission topology the epoch is bound to.
    pub binding: Binding,
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Whether `id` is a valid epoch id (32 lower-case hex digits).
pub(crate) fn valid_id(id: &str) -> bool {
    is_hex(id, 32)
}

impl Record {
    /// A first record ([`Phase::Intent`], sequence 1) for epoch `id`.
    pub(crate) fn intent(
        id: &str,
        boot: &str,
        boot_time: Option<u64>,
        host: (&str, &str),
        roots: &Roots,
        owner: &[u8],
        binding: Binding,
    ) -> Record {
        let guard = |name| GuardRec {
            name,
            public: roots.public(name).to_str().expect("UTF-8").to_owned(),
            private: roots.private(id, name).to_str().expect("UTF-8").to_owned(),
            dir: None,
            owner: None,
        };
        Record {
            id: id.to_owned(),
            seq: 1,
            phase: Phase::Intent,
            boot: boot.to_owned(),
            boot_time,
            machine: host.0.to_owned(),
            volume: host.1.to_owned(),
            roots: roots.to_rec(),
            owner_sha256: sha256_hex(owner),
            owner_len: owner.len() as u64,
            guards: GuardName::ALL.map(guard),
            binding,
        }
    }

    pub(crate) fn guard(&self, name: GuardName) -> &GuardRec {
        &self.guards[GuardName::ALL.iter().position(|n| *n == name).unwrap()]
    }

    /// Everything a record must satisfy beyond its syntax.
    pub(crate) fn check(&self) -> Result<(), String> {
        if !valid_id(&self.id) {
            return Err(format!("bad id {:?}", self.id));
        }
        if self.seq == 0 {
            return Err("sequence 0".into());
        }
        if crate::BootId::parse(&self.boot).is_err() {
            return Err(format!("bad boot session {:?}", self.boot));
        }
        if !crate::machine::is_fingerprint(&self.machine)
            || !crate::machine::is_fingerprint(&self.volume)
        {
            return Err("bad machine or volume fingerprint".into());
        }
        if !is_hex(&self.owner_sha256, 64) {
            return Err("bad owner digest".into());
        }
        if self.owner_len == 0 || self.owner_len > MAX_SIZE {
            return Err(format!("bad owner length {}", self.owner_len));
        }
        let roots = self.roots.roots().map_err(|e| e.to_string())?;
        let planned = self.phase != Phase::Intent;
        let mut ids = Vec::new();
        for (want, g) in GuardName::ALL.iter().zip(&self.guards) {
            if g.name != *want {
                return Err(format!("guard {:?} where {want:?} belongs", g.name));
            }
            if Path::new(&g.public) != roots.public(g.name) {
                return Err(format!("{:?}: public name {:?}", g.name, g.public));
            }
            if Path::new(&g.private) != roots.private(&self.id, g.name) {
                return Err(format!("{:?}: private path {:?}", g.name, g.private));
            }
            match (planned, g.dir, g.owner) {
                (false, None, None) => {}
                (true, Some(dir), Some(owner)) => ids.extend([dir, owner]),
                _ => {
                    return Err(format!(
                        "{:?}: identities do not fit phase {:?}",
                        g.name, self.phase
                    ));
                }
            }
        }
        for (i, a) in ids.iter().enumerate() {
            if ids[i + 1..].contains(a) {
                return Err(format!("identity {a:?} recorded twice"));
            }
        }
        if let Binding::Managed(t) = &self.binding {
            t.check().map_err(|e| format!("topology: {e}"))?;
        }
        Ok(())
    }

    /// The managed topology, if the epoch is bound to one.
    pub(crate) fn topology(&self) -> Option<&TopologyRec> {
        match &self.binding {
            Binding::GuardOnly => None,
            Binding::Managed(t) => Some(t),
        }
    }

    /// The file: header line, JSON body, newline.
    pub(crate) fn encode(&self) -> Vec<u8> {
        let body = serde_json::to_vec(self).expect("a record serializes");
        let mut out =
            format!("{MAGIC} {VERSION} {} {}\n", body.len(), sha256_hex(&body)).into_bytes();
        out.extend_from_slice(&body);
        out.push(b'\n');
        out
    }

    /// Parses and checks a journal file's bytes.
    pub(crate) fn decode(bytes: &[u8]) -> Result<Record, String> {
        if bytes.len() as u64 > MAX_SIZE {
            return Err(format!("{} bytes, more than {MAX_SIZE}", bytes.len()));
        }
        let nl = bytes
            .iter()
            .take(160)
            .position(|b| *b == b'\n')
            .ok_or("no header line")?;
        let header = std::str::from_utf8(&bytes[..nl]).map_err(|_| "header not UTF-8")?;
        let fields: Vec<&str> = header.split(' ').collect();
        let [magic, version, len, sha] = fields[..] else {
            return Err(format!("bad header {header:?}"));
        };
        if magic != MAGIC {
            return Err(format!("bad magic {magic:?}"));
        }
        if version == "1" {
            return Err("format 1 (unbound) is not supported and never migrated".into());
        }
        if version == "2" {
            return Err(
                "format 2 (no machine or volume identity) is not read by this build: end that epoch with the build \
                 that began it"
                    .into(),
            );
        }
        if version != VERSION.to_string() {
            return Err(format!("unknown version {version:?}"));
        }
        let len_n: usize = len.parse().map_err(|_| format!("bad length {len:?}"))?;
        if len_n.to_string() != len {
            return Err(format!("bad length {len:?}"));
        }
        if !is_hex(sha, 64) {
            return Err(format!("bad digest {sha:?}"));
        }
        let rest = &bytes[nl + 1..];
        if rest.len() != len_n + 1 || rest[len_n] != b'\n' {
            return Err(format!(
                "body of {} bytes where {len_n} and a newline belong",
                rest.len()
            ));
        }
        let body = &rest[..len_n];
        if sha256_hex(body) != sha {
            return Err("digest mismatch".into());
        }
        let text = std::str::from_utf8(body).map_err(|_| "body not UTF-8")?;
        let rec: Record = serde_json::from_str(text).map_err(|e| format!("body: {e}"))?;
        rec.check()?;
        Ok(rec)
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum JournalError {
    #[error("the journal is corrupt: {0}")]
    Corrupt(String),
    #[error("the journal changed: {0}")]
    Changed(String),
    #[error("stopped at a simulated crash point")]
    Interrupted,
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// Points in [`write`] where a test can act or stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JournalStep {
    BeforeTemp,
    AfterTempWrite,
    AfterTempSync,
    AfterRename,
    AfterDirSync,
}

impl JournalStep {
    pub(crate) const ALL: [JournalStep; 5] = [
        JournalStep::BeforeTemp,
        JournalStep::AfterTempWrite,
        JournalStep::AfterTempSync,
        JournalStep::AfterRename,
        JournalStep::AfterDirSync,
    ];
}

fn cstr(path: &Path) -> io::Result<CString> {
    CString::new(path.as_os_str().as_bytes()).map_err(|_| io::ErrorKind::InvalidInput.into())
}

fn open_raw(path: &Path, flags: libc::c_int, mode: libc::c_uint) -> io::Result<File> {
    let name = cstr(path)?;
    // SAFETY: name is NUL-terminated; the result is checked before use.
    let fd = unsafe { libc::open(name.as_ptr(), flags | libc::O_CLOEXEC, mode) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fd was just opened and is owned by nothing else.
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// Flushes `file` to the drive: `F_FULLFSYNC` (a plain `fsync` leaves the drive's cache on Darwin), or `fsync`
/// where the filesystem does not support it.
pub(crate) fn full_sync(file: &File) -> io::Result<()> {
    // SAFETY: file owns an open descriptor.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_FULLFSYNC) } == 0 {
        return Ok(());
    }
    let e = io::Error::last_os_error();
    match e.raw_os_error() {
        Some(libc::ENOTSUP | libc::ENOTTY) => file.sync_all(),
        _ => Err(e),
    }
}

/// Reads the journal of `dir`, if there is one, and checks it whole. Needs no lock (a write replaces the file in
/// one rename).
pub(crate) fn read(dir: &Path) -> Result<Option<Record>, JournalError> {
    read_bytes(dir)?
        .map(|b| Record::decode(&b).map_err(JournalError::Corrupt))
        .transpose()
}

/// The journal file's bytes, if there is one; anything but a regular file at the name, or one too large, is corrupt.
pub(crate) fn read_bytes(dir: &Path) -> Result<Option<Vec<u8>>, JournalError> {
    let path = dir.join(JOURNAL);
    let file = match open_raw(
        &path,
        libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK,
        0,
    ) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
            return Err(JournalError::Corrupt(
                "the journal is a symbolic link".into(),
            ));
        }
        Err(e) => return Err(e.into()),
    };
    let md = file.metadata()?;
    if !md.file_type().is_file() {
        return Err(JournalError::Corrupt(format!(
            "the journal is not a regular file ({:?})",
            md.file_type()
        )));
    }
    if md.len() > MAX_SIZE {
        return Err(JournalError::Corrupt(format!("{} bytes", md.len())));
    }
    let mut bytes = Vec::new();
    (&file).take(MAX_SIZE + 1).read_to_end(&mut bytes)?;
    Ok(Some(bytes))
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn stop(
    hook: &mut dyn FnMut(JournalStep) -> ControlFlow<()>,
    s: JournalStep,
) -> Result<(), JournalError> {
    match hook(s) {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(()) => Err(JournalError::Interrupted),
    }
}

/// Checks that the journal on disk is the version `prev` (none at all for `None`).
fn expect_on_disk(dir: &Path, prev: Option<u64>) -> Result<(), JournalError> {
    let on_disk = read(dir)?.map(|r| r.seq);
    if on_disk != prev {
        return Err(JournalError::Changed(format!(
            "expected version {prev:?}, found {on_disk:?}"
        )));
    }
    Ok(())
}

/// Replaces the journal of `dir` with `rec`, durably. `rec.seq` must be one above the version on disk (1 when
/// there is none), and the version on disk must be `rec.seq - 1`. The hook is asked at each [`JournalStep`]; `Break`
/// stops there as a crash would, without any cleanup.
pub(crate) fn write(
    dir: &Path,
    rec: &Record,
    hook: &mut dyn FnMut(JournalStep) -> ControlFlow<()>,
) -> Result<(), JournalError> {
    rec.check().map_err(JournalError::Corrupt)?;
    expect_on_disk(dir, rec.seq.checked_sub(1).filter(|s| *s > 0))?;
    let bytes = rec.encode();
    if bytes.len() as u64 > MAX_SIZE {
        return Err(JournalError::Corrupt(format!(
            "a record of {} bytes, more than {MAX_SIZE}",
            bytes.len()
        )));
    }
    stop(hook, JournalStep::BeforeTemp)?;
    let temp = dir.join(format!(
        "{TEMP_PREFIX}{}.{}",
        std::process::id(),
        TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let file = open_raw(
        &temp,
        libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW,
        0o600,
    )?;
    let written = (|| -> Result<(), JournalError> {
        (&file).write_all(&bytes)?;
        stop(hook, JournalStep::AfterTempWrite)?;
        full_sync(&file)?;
        stop(hook, JournalStep::AfterTempSync)?;
        std::fs::rename(&temp, dir.join(JOURNAL))?;
        Ok(())
    })();
    match written {
        Ok(()) => {}
        Err(JournalError::Interrupted) => return Err(JournalError::Interrupted),
        Err(e) => {
            let _ = std::fs::remove_file(&temp);
            return Err(e);
        }
    }
    stop(hook, JournalStep::AfterRename)?;
    sync_dir(dir)?;
    stop(hook, JournalStep::AfterDirSync)?;
    Ok(())
}

/// Removes the journal of `dir`, which must be the version `seq`, and flushes the directory.
pub(crate) fn remove(dir: &Path, seq: u64) -> Result<(), JournalError> {
    expect_on_disk(dir, Some(seq))?;
    std::fs::remove_file(dir.join(JOURNAL))?;
    sync_dir(dir)?;
    Ok(())
}

fn sync_dir(dir: &Path) -> io::Result<()> {
    let d = open_raw(dir, libc::O_RDONLY | libc::O_DIRECTORY, 0)?;
    full_sync(&d)
}

/// Takes the journal lock of `dir` without waiting; `None` when another open description holds it.
pub(crate) fn lock(dir: &Path) -> io::Result<Option<LeaseFd>> {
    let path = dir.join(JOURNAL_LOCK);
    LeaseFd::try_lock_file(open_lock_file(&path, true)?, &path, Mode::Exclusive)
}

/// Takes the journal lock of `dir` shared, without waiting; `None` when someone holds it exclusively. A missing
/// lock file (no epoch was ever begun there) is `NotFound`, and nothing is created.
pub(crate) fn lock_shared(dir: &Path) -> io::Result<Option<LeaseFd>> {
    let path = dir.join(JOURNAL_LOCK);
    LeaseFd::try_lock_file(open_lock_file(&path, false)?, &path, Mode::Shared)
}

/// Whether a drain holds the gate of `dir` (probed with a shared lock taken and dropped at once). No gate file means
/// no drain has ever run there.
pub(crate) fn drain_pending(dir: &Path) -> io::Result<bool> {
    let path = dir.join(JOURNAL_GATE);
    match open_lock_file(&path, false) {
        Ok(f) => Ok(LeaseFd::try_lock_file(f, &path, Mode::Shared)?.is_none()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

/// Removes leftover temporary journal versions (regular files only). Call only with the journal lock held: only
/// its holder writes them.
pub(crate) fn remove_temps(dir: &Path) -> io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if !entry
            .file_name()
            .as_bytes()
            .starts_with(TEMP_PREFIX.as_bytes())
        {
            continue;
        }
        if entry.file_type()?.is_file() {
            match std::fs::remove_file(entry.path()) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                _ => {}
            }
        }
    }
    Ok(())
}
