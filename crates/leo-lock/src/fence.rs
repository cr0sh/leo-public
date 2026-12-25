//! A guard published at a lock name as an immutable symbolic link to a private, immutable directory.
//!
//! The coarse lock (`mkdir` of the lock dir, a stale one renamed aside by a waiter) cannot keep a stalled
//! reaper from moving a successor's directory. A guard published here is different at the kernel level:
//!
//! 1. [`Prepared::create`] makes a private directory (0700, it must not exist) with an `owner` file whose text
//!    the caller supplies; [`Prepared::seal`] sets `UF_IMMUTABLE` on the owner and then on the directory, by
//!    descriptor. [`Prepared::plan`] gives the plain-data [`GuardPlan`] (both names, both identities) that a
//!    caller can record before anything is published.
//! 2. [`Prepared::publish`] creates a symbolic link at the public name (`symlink(2)` fails with `EEXIST` on any
//!    existing entry, so it never replaces anything), opens that link itself (`O_SYMLINK`), checks that the
//!    descriptor is a link to this guard's directory (`freadlink`) and still the entry at the name, and sets
//!    `UF_IMMUTABLE` on the link through the descriptor. From then on the kernel refuses to rename, unlink or
//!    replace the name, to create or change anything in the directory, and to change the owner file; readers
//!    that follow the name see the owner text.
//! 3. [`GuardPlan::retire`] removes it again: idempotent, resumable after a stop at any point, and it removes
//!    the public name only with `unlink(2)`, never `rename(2)`: `unlink` cannot remove a directory, so a
//!    successor's directory at the name is left alone.
//!
//! Only `UF_IMMUTABLE` is ever set or cleared, other flag bits are kept, and only on the exact entries this
//! guard created (checked by identity, changed through a descriptor of the entry, never by path).
//!
//! What this does not prevent: between `symlink` and the flag a reaper that read an earlier owner can still
//! rename the new link; publishing notices it and backs out ([`Publish::Displaced`]). Between clearing the
//! link's flag and the `unlink` at retirement the same holds; the name is checked again just before the
//! `unlink`, and a link renamed away is not followed ([`LinkOutcome::AlreadyGone`] leaves it, unflagged).
//!
//! Identity: an [`Identity`] is the device and inode number. The device number may change across a reboot or
//! a remount, and an inode number can be reused once the entry is gone; the private directory's path (unique
//! per guard, and the link's exact target) is the second binding. A record kept across a reboot should not
//! rely on the identity alone.

use std::ffi::{CStr, CString, OsString};
use std::fs::File;
use std::io::{self, Write};
use std::ops::ControlFlow;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::macos::fs::MetadataExt;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::{DirBuilderExt, symlink};
use std::path::{Path, PathBuf};

use crate::Identity;

/// The owner file's name in the private directory (the name the coarse lock reads).
const OWNER: &CStr = c"owner";

#[derive(Debug, thiserror::Error)]
pub enum FenceError {
    #[error("{0} must be an absolute path")]
    NotAbsolute(PathBuf),
    #[error("the guard is not sealed")]
    NotSealed,
    #[error("{0} is not the entry this guard created")]
    Replaced(PathBuf),
    #[error("{0} holds entries this guard did not create; left in place")]
    Leftover(PathBuf),
    /// A test hook stopped the operation where a crash could.
    #[error("stopped at a simulated crash point")]
    Interrupted,
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// A private guard directory with its owner file, not published. Dropping it, unpublished, removes both.
#[derive(Debug)]
pub struct Prepared {
    private: PathBuf,
    dir: Identity,
    owner: Identity,
    sealed: bool,
    /// Whether dropping it removes the directory (not once published, nor after a simulated crash).
    armed: bool,
}

/// What a guard consists of, as plain data: enough to inspect and retire it later, from another process too.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuardPlan {
    /// The lock name, a link to `private` while published.
    pub public: PathBuf,
    /// The guard's own directory.
    pub private: PathBuf,
    pub dir: Identity,
    pub owner: Identity,
}

/// The outcome of [`Prepared::publish`].
#[derive(Debug)]
pub enum Publish {
    /// The guard is published and immutable.
    Won(GuardPlan),
    /// The name already existed; nothing was changed.
    Lost(Prepared),
    /// The link was created but moved or replaced before it was flagged; any flag set on it was cleared again,
    /// and the entry now at the name was not touched. The moved link, if any, is left where it went.
    Displaced(Prepared),
}

/// The public name, judged by identity without following the link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicState {
    OursFlagged,
    OursUnflagged,
    Missing,
    /// Anything else: a directory, a file, a link to another target.
    Foreign,
}

/// The private directory and its owner file, judged by identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrivateState {
    /// Both recorded entries, both immutable.
    Intact,
    /// Both recorded entries, at least one of them not immutable.
    Unflagged,
    /// The recorded directory without its owner file (a retirement that stopped).
    OwnerMissing,
    Missing,
    /// Another directory or entry at the name, or another file at the owner's name.
    Replaced,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inspect {
    pub public: PublicState,
    pub private: PrivateState,
}

impl Inspect {
    /// Published and immutable throughout.
    pub fn is_intact(&self) -> bool {
        self.public == PublicState::OursFlagged && self.private == PrivateState::Intact
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkOutcome {
    Removed,
    /// Nothing of this guard at the name (never published, already removed, or moved away by someone else).
    AlreadyGone,
    /// Another entry is at the name; it was not touched.
    Foreign,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirOutcome {
    Removed,
    AlreadyGone,
    /// Another entry is at the private name; it was not touched.
    Replaced,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Retired {
    pub public: LinkOutcome,
    pub private: DirOutcome,
}

/// Points in [`Prepared::publish`] where a test can act or stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PublishStep {
    /// The link exists, not yet opened.
    Linked,
    /// The link is open and checked, not yet flagged.
    Opened,
    /// The link is flagged, its name not yet checked again.
    Flagged,
}

/// Points in [`GuardPlan::retire`] where a test can act or stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RetireStep {
    BeforeUnflagLink,
    AfterUnflagLink,
    BeforeUnlink,
    AfterUnlink,
    AfterUnflagDir,
    AfterUnflagOwner,
    AfterRemoveOwner,
}

impl Prepared {
    /// Creates the private directory `private` (absolute, must not exist, its parent must) with an owner
    /// file holding `owner`. Nothing is immutable yet.
    pub fn create(private: &Path, owner: &[u8]) -> Result<Prepared, FenceError> {
        if !private.is_absolute() {
            return Err(FenceError::NotAbsolute(private.to_owned()));
        }
        std::fs::DirBuilder::new().mode(0o700).create(private)?;
        let made = (|| {
            let dir = open_dir(private)?;
            let file = open_in(&dir, OWNER, libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL)?;
            (&file).write_all(owner)?;
            io::Result::Ok((Identity::of(&dir)?, Identity::of(&file)?))
        })();
        match made {
            Ok((dir, owner)) => Ok(Prepared {
                private: private.to_owned(),
                dir,
                owner,
                sealed: false,
                armed: true,
            }),
            Err(e) => {
                let _ = std::fs::remove_file(private.join("owner"));
                let _ = std::fs::remove_dir(private);
                Err(e.into())
            }
        }
    }

    pub fn private(&self) -> &Path {
        &self.private
    }

    /// Dropping it no longer removes the directory: a caller that recorded the plan durably retires it from there.
    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }

    /// Makes the owner file and then the directory immutable (the owner first, so an immutable directory never
    /// holds a writable owner). Both are checked by identity first. Idempotent.
    pub fn seal(&mut self) -> Result<(), FenceError> {
        let dir = open_dir(&self.private)?;
        if Identity::of(&dir)? != self.dir {
            return Err(FenceError::Replaced(self.private.clone()));
        }
        let owner = open_in(&dir, OWNER, libc::O_RDONLY)?;
        if Identity::of(&owner)? != self.owner {
            return Err(FenceError::Replaced(self.private.join("owner")));
        }
        add_immutable(&owner)?;
        add_immutable(&dir)?;
        self.sealed = true;
        Ok(())
    }

    /// The guard's plan for the public name `public`, before it is published.
    pub fn plan(&self, public: &Path) -> GuardPlan {
        GuardPlan {
            public: public.to_owned(),
            private: self.private.clone(),
            dir: self.dir,
            owner: self.owner,
        }
    }

    /// Publishes the sealed guard at `public` (absolute). On an error after the link was created, nothing is
    /// removed: the link (possibly still immutable) may remain at `public` and the private directory stays,
    /// sealed. [`GuardPlan::retire`] of the plan, taken with [`Prepared::plan`] before publishing, removes both.
    pub fn publish(self, public: &Path) -> Result<Publish, FenceError> {
        self.publish_with(public, |_| ControlFlow::Continue(()))
    }

    /// [`Prepared::publish`] with a hook at each [`PublishStep`]; `Break` stops there as a crash would, without
    /// any cleanup ([`FenceError::Interrupted`]).
    pub(crate) fn publish_with(
        mut self,
        public: &Path,
        mut hook: impl FnMut(PublishStep) -> ControlFlow<()>,
    ) -> Result<Publish, FenceError> {
        if !self.sealed {
            return Err(FenceError::NotSealed);
        }
        if !public.is_absolute() {
            return Err(FenceError::NotAbsolute(public.to_owned()));
        }
        let mut step = |s, me: &mut Prepared| {
            if hook(s).is_break() {
                me.armed = false;
                return Err(FenceError::Interrupted);
            }
            Ok(())
        };
        match symlink(&self.private, public) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Ok(Publish::Lost(self)),
            Err(e) => return Err(e.into()),
        }
        // From here on an error leaves everything for the plan's retire: the link may point at the directory.
        let won = (|| -> Result<bool, FenceError> {
            step(PublishStep::Linked, &mut self)?;
            let link = match link_at(public, &self.private)? {
                Link::Ours(link) => link,
                Link::Missing | Link::Foreign => return Ok(false),
            };
            step(PublishStep::Opened, &mut self)?;
            let before = flags_of(&link)?;
            set_flags(&link, before | libc::UF_IMMUTABLE)?;
            step(PublishStep::Flagged, &mut self)?;
            // Renamed between the open and the flag: the flag sits on a link elsewhere; take it off again.
            if !at_name(public, &link)? {
                set_flags(&link, before & !libc::UF_IMMUTABLE)?;
                return Ok(false);
            }
            Ok(true)
        })();
        match won {
            Ok(true) => {
                let plan = self.plan(public);
                self.armed = false;
                Ok(Publish::Won(plan))
            }
            Ok(false) => Ok(Publish::Displaced(self)),
            Err(e) => {
                self.armed = false;
                Err(e)
            }
        }
    }
}

impl Drop for Prepared {
    fn drop(&mut self) {
        if self.armed {
            let _ = retire_private(&self.private, self.dir, self.owner, &mut |_| {
                ControlFlow::Continue(())
            });
        }
    }
}

impl GuardPlan {
    /// The owner file's bytes (at most 64 KiB), read from the recorded directory and owner file only: both are
    /// opened without following a link and checked by identity ([`FenceError::Replaced`] otherwise).
    pub fn owner_bytes(&self) -> Result<Vec<u8>, FenceError> {
        let dir = open_dir(&self.private)?;
        if Identity::of(&dir)? != self.dir {
            return Err(FenceError::Replaced(self.private.clone()));
        }
        let owner = open_in(&dir, OWNER, libc::O_RDONLY)?;
        if Identity::of(&owner)? != self.owner {
            return Err(FenceError::Replaced(self.private.join("owner")));
        }
        let mut bytes = Vec::new();
        io::Read::read_to_end(&mut io::Read::take(&owner, 64 * 1024), &mut bytes)?;
        Ok(bytes)
    }

    /// The state of both names. Never follows the public link.
    pub fn inspect(&self) -> io::Result<Inspect> {
        let public = match link_at(&self.public, &self.private)? {
            Link::Missing => PublicState::Missing,
            Link::Foreign => PublicState::Foreign,
            Link::Ours(link) if flags_of(&link)? & libc::UF_IMMUTABLE != 0 => {
                PublicState::OursFlagged
            }
            Link::Ours(_) => PublicState::OursUnflagged,
        };
        let dir = match open_dir(&self.private) {
            Ok(dir) => dir,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Ok(Inspect {
                    public,
                    private: PrivateState::Missing,
                });
            }
            Err(e) if not_a_dir(&e) => {
                return Ok(Inspect {
                    public,
                    private: PrivateState::Replaced,
                });
            }
            Err(e) => return Err(e),
        };
        let private = if Identity::of(&dir)? != self.dir {
            PrivateState::Replaced
        } else {
            match open_in(&dir, OWNER, libc::O_RDONLY) {
                Err(e) if e.kind() == io::ErrorKind::NotFound => PrivateState::OwnerMissing,
                Err(e) if not_a_file(&e) => PrivateState::Replaced,
                Err(e) => return Err(e),
                Ok(owner) if Identity::of(&owner)? != self.owner => PrivateState::Replaced,
                Ok(owner) => {
                    if flags_of(&owner)? & flags_of(&dir)? & libc::UF_IMMUTABLE != 0 {
                        PrivateState::Intact
                    } else {
                        PrivateState::Unflagged
                    }
                }
            }
        };
        Ok(Inspect { public, private })
    }

    /// Removes the guard: the public link (only if it is this guard's, only with `unlink`), then the private
    /// directory and its owner (only the recorded entries). Idempotent; resumes after a stop at any point.
    /// [`FenceError::Leftover`]: the private directory holds something else, and is left in place (unflagged).
    pub fn retire(&self) -> Result<Retired, FenceError> {
        self.retire_with(|_| ControlFlow::Continue(()))
    }

    /// [`GuardPlan::retire`] with a hook at each [`RetireStep`]; `Break` stops there ([`FenceError::Interrupted`]).
    pub(crate) fn retire_with(
        &self,
        mut hook: impl FnMut(RetireStep) -> ControlFlow<()>,
    ) -> Result<Retired, FenceError> {
        let public = self.retire_link(&mut hook)?;
        let private = retire_private(&self.private, self.dir, self.owner, &mut hook)?;
        Ok(Retired { public, private })
    }

    fn retire_link(
        &self,
        hook: &mut impl FnMut(RetireStep) -> ControlFlow<()>,
    ) -> Result<LinkOutcome, FenceError> {
        let link = match link_at(&self.public, &self.private)? {
            Link::Missing => return Ok(LinkOutcome::AlreadyGone),
            Link::Foreign => return Ok(LinkOutcome::Foreign),
            Link::Ours(link) => link,
        };
        stop(hook, RetireStep::BeforeUnflagLink)?;
        let flags = flags_of(&link)?;
        if flags & libc::UF_IMMUTABLE != 0 {
            set_flags(&link, flags & !libc::UF_IMMUTABLE)?;
        }
        stop(hook, RetireStep::AfterUnflagLink)?;
        // Unflagged, the link can be moved (by a reaper that read an earlier owner) and the name taken: check
        // the name still holds it right before the unlink. A moved link is not followed.
        match Identity::at(&self.public) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(LinkOutcome::AlreadyGone),
            Err(e) => return Err(e.into()),
            Ok(id) if id != Identity::of(&link)? => return Ok(LinkOutcome::Foreign),
            Ok(_) => {}
        }
        stop(hook, RetireStep::BeforeUnlink)?;
        let name = cpath(&self.public)?;
        // SAFETY: name is a NUL-terminated path.
        if unsafe { libc::unlink(name.as_ptr()) } != 0 {
            let e = io::Error::last_os_error();
            return match e.raw_os_error() {
                Some(libc::ENOENT) => Ok(LinkOutcome::AlreadyGone),
                // A directory (unlink refuses it) or an immutable entry took the name.
                Some(libc::EPERM | libc::EISDIR) => Ok(LinkOutcome::Foreign),
                _ => Err(e.into()),
            };
        }
        stop(hook, RetireStep::AfterUnlink)?;
        Ok(LinkOutcome::Removed)
    }
}

fn stop(
    hook: &mut impl FnMut(RetireStep) -> ControlFlow<()>,
    s: RetireStep,
) -> Result<(), FenceError> {
    match hook(s) {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(()) => Err(FenceError::Interrupted),
    }
}

/// Removes the recorded private directory and owner file, each only if its identity matches.
fn retire_private(
    private: &Path,
    want_dir: Identity,
    want_owner: Identity,
    hook: &mut impl FnMut(RetireStep) -> ControlFlow<()>,
) -> Result<DirOutcome, FenceError> {
    let dir = match open_dir(private) {
        Ok(dir) => dir,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(DirOutcome::AlreadyGone),
        Err(e) if not_a_dir(&e) => return Ok(DirOutcome::Replaced),
        Err(e) => return Err(e.into()),
    };
    if Identity::of(&dir)? != want_dir {
        return Ok(DirOutcome::Replaced);
    }
    clear_immutable(&dir)?;
    stop(hook, RetireStep::AfterUnflagDir)?;
    match open_in(&dir, OWNER, libc::O_RDONLY) {
        Ok(owner) if Identity::of(&owner)? == want_owner => {
            clear_immutable(&owner)?;
            stop(hook, RetireStep::AfterUnflagOwner)?;
            // SAFETY: dir is an open directory descriptor and OWNER a NUL-terminated name.
            if unsafe { libc::unlinkat(dir.as_raw_fd(), OWNER.as_ptr(), 0) } != 0 {
                let e = io::Error::last_os_error();
                if e.kind() != io::ErrorKind::NotFound {
                    return Err(e.into());
                }
            }
            stop(hook, RetireStep::AfterRemoveOwner)?;
        }
        // Another file at the owner's name stays; the rmdir below reports it.
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound || not_a_file(&e) => {}
        Err(e) => return Err(e.into()),
    }
    if Identity::at(private).ok() != Some(want_dir) {
        return Ok(DirOutcome::Replaced);
    }
    match std::fs::remove_dir(private) {
        Ok(()) => Ok(DirOutcome::Removed),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(DirOutcome::AlreadyGone),
        Err(e) if e.raw_os_error() == Some(libc::ENOTEMPTY) => {
            Err(FenceError::Leftover(private.to_owned()))
        }
        Err(e) => Err(e.into()),
    }
}

enum Link {
    Missing,
    Foreign,
    /// A descriptor of the link itself (`O_SYMLINK`), which points at the guard's directory and is the entry at
    /// the name.
    Ours(File),
}

/// What is at `public`, without following a link.
fn link_at(public: &Path, private: &Path) -> io::Result<Link> {
    match std::fs::symlink_metadata(public) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Link::Missing),
        Err(e) => return Err(e),
        Ok(md) if !md.file_type().is_symlink() => return Ok(Link::Foreign),
        Ok(_) => {}
    }
    let link = match open(public, libc::O_RDONLY | libc::O_SYMLINK) {
        Ok(link) => link,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Link::Missing),
        Err(e) => return Err(e),
    };
    if !link.metadata()?.file_type().is_symlink() || read_link(&link)? != private {
        return Ok(Link::Foreign);
    }
    Ok(if at_name(public, &link)? {
        Link::Ours(link)
    } else {
        Link::Foreign
    })
}

/// Whether the entry at `path` (not followed) is the one `file` is open on.
fn at_name(path: &Path, file: &File) -> io::Result<bool> {
    match Identity::at(path) {
        Ok(id) => Ok(id == Identity::of(file)?),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

/// The target of the link `link` is open on (`O_SYMLINK`).
fn read_link(link: &File) -> io::Result<PathBuf> {
    let mut buf = vec![0u8; libc::PATH_MAX as usize + 1];
    // SAFETY: buf is valid for buf.len() bytes; link is an open descriptor.
    let n = unsafe { libc::freadlink(link.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
    if n < 0 {
        return Err(io::Error::last_os_error());
    }
    let n = n as usize;
    if n >= buf.len() {
        return Err(io::Error::other("link target too long"));
    }
    buf.truncate(n);
    Ok(PathBuf::from(<OsString as OsStringExt>::from_vec(buf)))
}

fn not_a_dir(e: &io::Error) -> bool {
    matches!(e.raw_os_error(), Some(libc::ENOTDIR | libc::ELOOP))
}

fn not_a_file(e: &io::Error) -> bool {
    matches!(e.raw_os_error(), Some(libc::ELOOP | libc::EISDIR))
}

fn cpath(path: &Path) -> io::Result<CString> {
    CString::new(path.as_os_str().as_bytes()).map_err(|_| io::ErrorKind::InvalidInput.into())
}

/// `open(2)` with close-on-exec, and without blocking on a FIFO that raced in.
fn open(path: &Path, flags: libc::c_int) -> io::Result<File> {
    let name = cpath(path)?;
    // SAFETY: name is NUL-terminated; the result is checked before use.
    let fd = unsafe { libc::open(name.as_ptr(), flags | libc::O_CLOEXEC | libc::O_NONBLOCK) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fd was just opened and is owned by nothing else.
    Ok(unsafe { File::from_raw_fd(fd) })
}

fn open_dir(path: &Path) -> io::Result<File> {
    open(path, libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW)
}

/// Opens `name` in the directory `dir` is open on, never following a link.
fn open_in(dir: &File, name: &CStr, flags: libc::c_int) -> io::Result<File> {
    let flags = flags | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK;
    // SAFETY: dir is an open directory descriptor, name is NUL-terminated; the result is checked before use.
    let fd = unsafe { libc::openat(dir.as_raw_fd(), name.as_ptr(), flags, 0o644 as libc::c_uint) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fd was just opened and is owned by nothing else.
    Ok(unsafe { File::from_raw_fd(fd) })
}

fn flags_of(file: &File) -> io::Result<u32> {
    Ok(file.metadata()?.st_flags())
}

fn set_flags(file: &File, flags: u32) -> io::Result<()> {
    // SAFETY: file owns an open descriptor; fchflags changes only that entry's flags.
    if unsafe { libc::fchflags(file.as_raw_fd(), flags) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn add_immutable(file: &File) -> io::Result<()> {
    let flags = flags_of(file)?;
    if flags & libc::UF_IMMUTABLE == 0 {
        set_flags(file, flags | libc::UF_IMMUTABLE)?;
    }
    Ok(())
}

fn clear_immutable(file: &File) -> io::Result<()> {
    let flags = flags_of(file)?;
    if flags & libc::UF_IMMUTABLE != 0 {
        set_flags(file, flags & !libc::UF_IMMUTABLE)?;
    }
    Ok(())
}
