//! Ownership of a `flock` file descriptor that can be handed to another process on purpose.
//!
//! A [`LeaseFd`] is an open file description with an advisory `flock` on it. The rules the type enforces:
//!
//! - The lock is released only by the last close of the open file description (every `dup`, every copy sent over a
//!   socket, every descendant that inherited it counts). There is deliberately **no unlock method** and nothing
//!   here calls `LOCK_UN`: an explicit unlock on one descriptor releases the lock for every copy of the
//!   description (pinned by a test), which would silently take it away from the process that was handed a copy.
//!   Dropping a `LeaseFd` is a plain close.
//! - Every descriptor is close-on-exec: when opened, when duplicated and the moment it is received. A child gets
//!   one only through [`LeaseFd::inherit_into`], at a number the caller names; the parent's own descriptor stays
//!   close-on-exec.
//! - Descriptors can travel over a Unix socket with `SCM_RIGHTS`.
//!
//! A `LeaseFd` records the mode it was asked for; it does not prove that the lock is still the one it asked for
//! (a received descriptor is whatever the peer sent). It is a primitive for a single machine's kernel locks and
//! says nothing about other hosts.

use crate::gpu;
use crate::identity::Identity;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::Command;
/// The payload byte that goes with a descriptor, so a stray message is not taken for one.
pub(crate) const TAG: u8 = b'L';

/// Most descriptors `send_fds` puts in one message.
const MAX_SEND_FDS: usize = 16;

/// The kind of `flock` a lease holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    Shared,
    Exclusive,
}

impl Mode {
    fn op(self) -> libc::c_int {
        match self {
            Mode::Shared => libc::LOCK_SH,
            Mode::Exclusive => libc::LOCK_EX,
        }
    }
}

/// A close-on-exec descriptor holding (as far as it asked) a `flock`; dropping it closes it. See the module doc.
#[derive(Debug)]
pub struct LeaseFd {
    file: File,
    mode: Mode,
}

impl LeaseFd {
    /// Opens (creates, with its directory) the lock file at `path` and takes the lock without waiting:
    /// `None` when another open file description holds it in a conflicting mode.
    pub fn try_lock(path: &Path, mode: Mode) -> io::Result<Option<LeaseFd>> {
        let file = gpu::open(path)?;
        Ok(gpu::try_flock_op(&file, path, mode.op())?.then_some(LeaseFd { file, mode }))
    }

    /// Takes the lock on an already opened `file` (see [`open_lock_file`]) without waiting: `None` when another
    /// open file description holds it in a conflicting mode (the file is closed then). `path` is for messages.
    pub(crate) fn try_lock_file(
        file: File,
        path: &Path,
        mode: Mode,
    ) -> io::Result<Option<LeaseFd>> {
        Ok(gpu::try_flock_op(&file, path, mode.op())?.then_some(LeaseFd { file, mode }))
    }

    /// The open file, for reading and writing the file the lock is on.
    pub(crate) fn file(&self) -> &File {
        &self.file
    }

    /// The mode this descriptor was taken (or received) as.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Identity of the file the descriptor refers to.
    pub fn identity(&self) -> io::Result<Identity> {
        Identity::of(&self.file)
    }

    /// Whether the descriptor refers to the very file the entry `path` names now (not following a final link).
    pub fn refers_to(&self, path: &Path) -> io::Result<bool> {
        Ok(self.identity()? == Identity::at(path)?)
    }

    /// Another descriptor of the same open file description (`F_DUPFD_CLOEXEC`): the lock stays held until every
    /// copy is closed.
    pub fn try_clone(&self) -> io::Result<LeaseFd> {
        Ok(LeaseFd {
            file: self.file.try_clone()?,
            mode: self.mode,
        })
    }

    /// Another descriptor of the same open file description numbered at least `min` (`F_DUPFD_CLOEXEC`).
    pub(crate) fn dup_above(&self, min: RawFd) -> io::Result<LeaseFd> {
        // SAFETY: F_DUPFD_CLOEXEC on a descriptor this value owns; the result is checked and owned below.
        let fd = unsafe { libc::fcntl(self.file.as_raw_fd(), libc::F_DUPFD_CLOEXEC, min) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(LeaseFd {
            // SAFETY: fd is a fresh descriptor nobody else owns.
            file: unsafe { File::from_raw_fd(fd) },
            mode: self.mode,
        })
    }

    /// Makes `cmd`'s child (and what it starts without closing it) hold this open file description as descriptor
    /// `target` (at least 3). Only the child's `target` loses close-on-exec; this descriptor does not change.
    ///
    /// The descriptor is read when the child is spawned: keep `self` alive until `spawn` returns. `target` replaces
    /// whatever the child has at that number, so pick one the parent does not use (a high one; the standard
    /// library's own bookkeeping pipe sits at a low free number). Calling it again for the same `cmd` adds another.
    pub fn inherit_into(&self, cmd: &mut Command, target: RawFd) {
        inherit_fd_as(cmd, self.file.as_raw_fd(), target);
    }
}

/// Sends `leases` in one `SCM_RIGHTS` message, in order. Sets
/// `SO_NOSIGPIPE` on `sock`.
pub fn send_leases(sock: &UnixStream, leases: &[&LeaseFd]) -> io::Result<()> {
    let fds: Vec<RawFd> = leases.iter().map(|l| l.as_raw_fd()).collect();
    send_fds(sock, &fds, TAG)
}

/// Receives one message of [`send_leases`] carrying exactly `modes.len()` descriptors, recorded with those modes in
/// order. Anything else is an error, and every descriptor that arrived is closed. Blocks as the socket does.
pub fn recv_leases(sock: &UnixStream, modes: &[Mode]) -> io::Result<Vec<LeaseFd>> {
    let (payload, fds) = recv_fds(sock)?;
    if payload != Some(TAG) {
        return Err(bad("not a lease message"));
    }
    if fds.len() != modes.len() {
        return Err(bad("a wrong number of descriptors"));
    }
    Ok(fds
        .into_iter()
        .zip(modes)
        .map(|(fd, &mode)| LeaseFd {
            file: File::from(fd),
            mode,
        })
        .collect())
}

impl AsRawFd for LeaseFd {
    fn as_raw_fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }
}

/// Opens the lock file `path` for locking: close-on-exec, 0600 when created, and a symbolic link at the name is
/// refused (`ELOOP`). The directory is never created. With `create` false a missing file is `NotFound`. The open never
/// blocks (a FIFO at the name fails or is refused, never waited on), and anything but a regular file is refused.
pub(crate) fn open_lock_file(path: &Path, create: bool) -> io::Result<File> {
    OpenOptions::new()
        .append(true)
        .create(create)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .map_err(|e| io::Error::new(e.kind(), format!("open {}: {e}", path.display())))
        .and_then(|f| regular(f, path))
}

/// `f` when it is open on a regular file: a FIFO or device at a lock's or record's name is never evidence.
fn regular(f: File, path: &Path) -> io::Result<File> {
    if f.metadata()?.file_type().is_file() {
        Ok(f)
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} is not a regular file", path.display()),
        ))
    }
}

/// Opens the existing regular file `path` read-only (so it can be probed with `flock` and read), refusing a symbolic
/// link and anything but a regular file, without ever blocking on the open.
pub(crate) fn open_existing(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .and_then(|f| regular(f, path))
}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

fn getfd(fd: RawFd) -> io::Result<libc::c_int> {
    // SAFETY: F_GETFD only reads the flags of the descriptor number.
    let r = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if r < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(r)
}

fn set_cloexec(fd: RawFd) -> io::Result<()> {
    let flags = getfd(fd)?;
    // SAFETY: F_SETFD only changes the flags of the descriptor number.
    if unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Makes the child of `cmd` hold the open file description of `fd` as descriptor `target` (>= 3), without the
/// close-on-exec flag; `fd` itself keeps its flags. `fd` must still be open when the child is spawned.
#[doc(hidden)]
pub fn inherit_fd_as(cmd: &mut Command, fd: RawFd, target: RawFd) {
    assert!(target >= 3, "descriptor {target} is a standard stream");
    // SAFETY: the closure runs in the forked child before exec and calls only async-signal-safe functions
    // (dup2, fcntl); it allocates nothing.
    unsafe {
        cmd.pre_exec(move || {
            if fd == target {
                // dup2 onto itself changes nothing, so clear the flag directly
                if libc::fcntl(fd, libc::F_SETFD, 0) < 0 {
                    return Err(io::Error::last_os_error());
                }
            } else if libc::dup2(fd, target) < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

/// [`inherit_fd_as`] for a descriptor that is not a grant's: a close-on-exec copy of `fd` numbered above every number
/// a child gets a grant's descriptor at is made and handed over, so placing the others cannot overwrite it. Keep the
/// returned copy until `spawn` returns.
pub fn inherit_copy_as(cmd: &mut Command, fd: RawFd, target: RawFd) -> io::Result<OwnedFd> {
    // SAFETY: F_DUPFD_CLOEXEC of a descriptor number; the result is checked and owned below.
    let high = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, crate::admission::FD_PARENT_MIN) };
    if high < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a fresh descriptor nobody else owns.
    let high = unsafe { OwnedFd::from_raw_fd(high) };
    inherit_fd_as(cmd, high.as_raw_fd(), target);
    Ok(high)
}
/// Descriptors per message that `recv_fds` has room for. The kernel accepts at most about 254 per `sendmsg`, so a
/// rights message never arrives truncated.
const MAX_RECV_FDS: usize = 254;

/// Room for the control data of [`MAX_RECV_FDS`] descriptors, aligned for `cmsghdr`.
#[repr(C, align(8))]
struct Control([u8; 1072]);

fn control_space(fds: usize) -> libc::socklen_t {
    // SAFETY: CMSG_SPACE is a pure size computation.
    unsafe { libc::CMSG_SPACE((fds * size_of::<libc::c_int>()) as u32) }
}

/// One `sendmsg` of the one byte `payload` with `fds` as `SCM_RIGHTS`.
pub(crate) fn send_fds(sock: &UnixStream, fds: &[RawFd], payload: u8) -> io::Result<()> {
    assert!(fds.len() <= MAX_SEND_FDS);
    let one: libc::c_int = 1;
    // SAFETY: setsockopt with a c_int the size passed; a broken pipe becomes an error, not a signal.
    unsafe {
        libc::setsockopt(
            sock.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_NOSIGPIPE,
            (&raw const one).cast(),
            size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
    let mut byte = payload;
    let mut iov = libc::iovec {
        iov_base: (&raw mut byte).cast(),
        iov_len: 1,
    };
    let mut control = Control([0; 1072]);
    // SAFETY: msghdr is plain data; all-zero is a valid empty value.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    if !fds.is_empty() {
        msg.msg_control = control.0.as_mut_ptr().cast();
        msg.msg_controllen = control_space(fds.len());
        // SAFETY: the control buffer is aligned and large enough for `fds.len()` descriptors (MAX_FDS), so the
        // first header and its data are inside it.
        unsafe {
            let cmsg = libc::CMSG_FIRSTHDR(&msg);
            (*cmsg).cmsg_level = libc::SOL_SOCKET;
            (*cmsg).cmsg_type = libc::SCM_RIGHTS;
            (*cmsg).cmsg_len = libc::CMSG_LEN(size_of_val(fds) as u32) as _;
            let data = libc::CMSG_DATA(cmsg).cast::<libc::c_int>();
            for (i, fd) in fds.iter().enumerate() {
                data.add(i).write_unaligned(*fd);
            }
        }
    }
    loop {
        // SAFETY: msg points at live buffers for the whole call.
        let n = unsafe { libc::sendmsg(sock.as_raw_fd(), &msg, 0) };
        if n == 1 {
            return Ok(());
        }
        if n < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        return Err(io::Error::new(io::ErrorKind::WriteZero, "nothing was sent"));
    }
}

/// One `recvmsg`: the payload byte (None at end of stream) and every descriptor that came, each already
/// close-on-exec and owned (so any error return closes them). A truncated control message is an error.
fn recv_fds(sock: &UnixStream) -> io::Result<(Option<u8>, Vec<OwnedFd>)> {
    let mut byte = 0u8;
    let mut iov = libc::iovec {
        iov_base: (&raw mut byte).cast(),
        iov_len: 1,
    };
    let mut control = Control([0; 1072]);
    // SAFETY: msghdr is plain data; all-zero is a valid empty value.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control.0.as_mut_ptr().cast();
    msg.msg_controllen = control_space(MAX_RECV_FDS);
    let n = loop {
        // SAFETY: msg points at live buffers for the whole call.
        let n = unsafe { libc::recvmsg(sock.as_raw_fd(), &mut msg, 0) };
        if n >= 0 {
            break n;
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(e);
        }
    };
    // Take ownership of everything that arrived before any check, so each error path closes it.
    let mut fds = Vec::new();
    let end = control.0.as_ptr() as usize + msg.msg_controllen as usize;
    // SAFETY: the kernel filled msg_control/msg_controllen; the CMSG_* walk stays inside the first msg_controllen
    // bytes. A truncated message keeps its original cmsg_len on Darwin, so the descriptor count is also bounded by
    // the bytes actually copied (up to `end`); each of those holds a whole c_int descriptor this process now owns.
    unsafe {
        let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                let header = libc::CMSG_LEN(0) as usize;
                let len = ((*cmsg).cmsg_len as usize).min(end.saturating_sub(cmsg as usize));
                let count = len.saturating_sub(header) / size_of::<libc::c_int>();
                let data = libc::CMSG_DATA(cmsg).cast::<libc::c_int>();
                for i in 0..count {
                    fds.push(OwnedFd::from_raw_fd(data.add(i).read_unaligned()));
                }
            }
            cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
        }
    }
    for fd in &fds {
        set_cloexec(fd.as_raw_fd())?;
    }
    if msg.msg_flags & libc::MSG_CTRUNC != 0 {
        return Err(bad("control data truncated"));
    }
    Ok(((n == 1).then_some(byte), fds))
}
