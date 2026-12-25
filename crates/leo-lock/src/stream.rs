//! [`PipeStream`]: a [`ByteStream`] over a read and a write descriptor, the production link between the broker and
//! an anchor. The broker's end is the standard input and output of its `ssh` child ([`PipeStream::spawn`]); the
//! anchor's end is its own standard input and output ([`PipeStream::stdio`]).
//!
//! The end of the link is the end of the read side: the peer closed its write end (its process ended, or ssh
//! closed the session), and a read returns end of file. A write after the peer closed fails (`EPIPE`; the Rust
//! runtime ignores `SIGPIPE`). Pipes carry bytes only: no descriptor ever crosses the link.

use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::wire::{ByteStream, readable};

/// A byte stream over two descriptors (see the module doc).
#[derive(Debug)]
pub struct PipeStream {
    read: File,
    write: File,
    /// The bound of each read ([`ByteStream::set_read_timeout`]).
    timeout: Mutex<Option<Duration>>,
}

impl PipeStream {
    /// A stream that reads `read` and writes `write`.
    pub fn new(read: OwnedFd, write: OwnedFd) -> PipeStream {
        PipeStream {
            read: File::from(read),
            write: File::from(write),
            timeout: Mutex::new(None),
        }
    }

    /// Spawns `cmd` with its standard input and output piped to the returned stream (its standard error stays as
    /// `cmd` has it). The child is the caller's to wait for.
    pub fn spawn(cmd: &mut Command) -> io::Result<(PipeStream, Child)> {
        let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
        let (Some(input), Some(output)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(io::Error::other(
                "the child's standard streams are not piped",
            ));
        };
        Ok((
            PipeStream::new(OwnedFd::from(output), OwnedFd::from(input)),
            child,
        ))
    }

    /// This process's standard input and output as the stream. The stream gets its own copies of both descriptors,
    /// and descriptors 0 and 1 are pointed at `/dev/null`, so nothing else this process prints, and no child it
    /// starts, can write into the link or read from it.
    pub fn stdio() -> io::Result<PipeStream> {
        let read = dup_cloexec(0)?;
        let write = dup_cloexec(1)?;
        let null = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/null")?;
        for fd in [0, 1] {
            // SAFETY: dup2 of an open descriptor onto a standard stream number this process owns.
            if unsafe { libc::dup2(null.as_raw_fd(), fd) } < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(PipeStream::new(read, write))
    }
}

/// A close-on-exec copy of `fd`, numbered above the standard streams.
fn dup_cloexec(fd: RawFd) -> io::Result<OwnedFd> {
    // SAFETY: F_DUPFD_CLOEXEC of a descriptor number; the result is checked and owned below.
    let new = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
    if new < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a fresh descriptor nobody else owns.
    Ok(unsafe { OwnedFd::from_raw_fd(new) })
}

impl Read for PipeStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let timeout = *self.timeout.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = timeout
            && !readable(self.read.as_raw_fd(), Instant::now() + t)?
        {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.read.read(buf)
    }
}

impl Write for PipeStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.write.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.write.flush()
    }
}

impl ByteStream for PipeStream {
    fn poll_fd(&self) -> RawFd {
        self.read.as_raw_fd()
    }

    fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        *self.timeout.lock().unwrap_or_else(|e| e.into_inner()) = timeout;
        Ok(())
    }
}
