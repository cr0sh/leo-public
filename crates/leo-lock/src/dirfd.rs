//! A directory pinned by an open descriptor, and the names in it reached through that descriptor (`openat`,
//! `fstatat`, `unlinkat`), so that what is looked at and changed is the directory that was opened and checked, never
//! whatever a later rename or replacement put at its path. No symbolic link is followed and no open blocks.

use std::ffi::{CStr, CString, OsStr, OsString};
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};

use crate::identity::Identity;

/// An open directory, and its path for messages.
#[derive(Debug)]
pub(crate) struct Dir {
    file: File,
    path: PathBuf,
}

fn cname(name: &OsStr) -> io::Result<CString> {
    CString::new(name.as_bytes()).map_err(|_| io::ErrorKind::InvalidInput.into())
}

fn not_a_dir(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{} is not a directory", path.display()),
    )
}

/// `openat` (or `open` with `at` none) with close-on-exec, no link followed and no blocking.
fn open_at(
    at: Option<&File>,
    name: &CStr,
    flags: libc::c_int,
    mode: libc::c_uint,
) -> io::Result<File> {
    let flags = flags | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK;
    // SAFETY: name is NUL-terminated and `at` an open descriptor; the result is checked before use.
    let fd = unsafe {
        match at {
            Some(dir) => libc::openat(dir.as_raw_fd(), name.as_ptr(), flags, mode),
            None => libc::open(name.as_ptr(), flags, mode),
        }
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fd was just opened and is owned by nothing else.
    Ok(unsafe { File::from_raw_fd(fd) })
}

impl Dir {
    /// The directory at `path`: `None` when nothing is there; a link or another kind of entry is an error.
    pub(crate) fn open(path: &Path) -> io::Result<Option<Dir>> {
        Dir::open_in(None, path.as_os_str(), path.to_owned())
    }

    fn open_in(at: Option<&File>, name: &OsStr, path: PathBuf) -> io::Result<Option<Dir>> {
        match open_at(at, &cname(name)?, libc::O_RDONLY | libc::O_DIRECTORY, 0) {
            Ok(file) => Ok(Some(Dir { file, path })),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) if matches!(e.raw_os_error(), Some(libc::ENOTDIR | libc::ELOOP)) => {
                Err(not_a_dir(&path))
            }
            Err(e) => Err(io::Error::new(e.kind(), format!("{}: {e}", path.display()))),
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// The path of `name` in it, for messages and for locks taken by name.
    pub(crate) fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    /// The subdirectory `name`, reached through this one.
    pub(crate) fn sub(&self, name: &str) -> io::Result<Option<Dir>> {
        Dir::open_in(Some(&self.file), OsStr::new(name), self.join(name))
    }

    /// The identity of this (open) directory.
    pub(crate) fn identity(&self) -> io::Result<Identity> {
        Identity::of(&self.file)
    }

    /// The regular file `name` in it, opened for locking (`append`, made 0600 when missing and `create`): `None` when
    /// it is missing; anything but a regular file is an error.
    pub(crate) fn lock_file(&self, name: &str, create: bool) -> io::Result<Option<File>> {
        let flags = libc::O_WRONLY | libc::O_APPEND | if create { libc::O_CREAT } else { 0 };
        self.regular(name, flags, 0o600)
    }

    /// The existing regular file `name` in it, read-only: `None` when it is missing; anything but a regular file
    /// (a FIFO, a link, a directory) is an error.
    pub(crate) fn existing(&self, name: &OsStr) -> io::Result<Option<File>> {
        let display = self.path.join(name);
        match open_at(Some(&self.file), &cname(name)?, libc::O_RDONLY, 0) {
            Ok(f) => regular(f, &display).map(Some),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(io::Error::new(
                e.kind(),
                format!("{}: {e}", display.display()),
            )),
        }
    }

    fn regular(
        &self,
        name: &str,
        flags: libc::c_int,
        mode: libc::c_uint,
    ) -> io::Result<Option<File>> {
        let display = self.join(name);
        match open_at(Some(&self.file), &cname(OsStr::new(name))?, flags, mode) {
            Ok(f) => regular(f, &display).map(Some),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(io::Error::new(
                e.kind(),
                format!("{}: {e}", display.display()),
            )),
        }
    }
}

/// An open directory stream, closed when dropped (on every path).
struct Stream(*mut libc::DIR);

impl Stream {
    /// The next entry's name; `None` at the end. `readdir` returns NULL both at the end and on an error, told apart by
    /// `errno`, cleared before the call.
    fn next(&self) -> io::Result<Option<OsString>> {
        // SAFETY: errno is this thread's; the stream is valid until dropped; the entry is copied before the next call.
        unsafe {
            *libc::__error() = 0;
            let entry = libc::readdir(self.0);
            if entry.is_null() {
                return match *libc::__error() {
                    0 => Ok(None),
                    n => Err(io::Error::from_raw_os_error(n)),
                };
            }
            let name = CStr::from_ptr((*entry).d_name.as_ptr()).to_bytes();
            Ok(Some(OsString::from_vec(name.to_vec())))
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: the stream was opened by fdopendir and is closed once, here.
        unsafe { libc::closedir(self.0) };
    }
}

/// Every name `next` yields until its end, without `.` and `..`; its first error is the result.
fn read_names(mut next: impl FnMut() -> io::Result<Option<OsString>>) -> io::Result<Vec<OsString>> {
    let mut out = Vec::new();
    while let Some(name) = next()? {
        if name != "." && name != ".." {
            out.push(name);
        }
    }
    Ok(out)
}

impl Dir {
    /// The names in it (without `.` and `..`). A read error of the listing is an error, never a shorter listing: a
    /// caller that proves absence from it (no live record) fails closed.
    pub(crate) fn names(&self) -> io::Result<Vec<OsString>> {
        self.names_until(&|| false)
    }

    /// [`Dir::names`], an error ([`io::ErrorKind::TimedOut`]) as soon as `stop` says so before the end.
    pub(crate) fn names_until(&self, stop: &dyn Fn() -> bool) -> io::Result<Vec<OsString>> {
        // SAFETY: dup of an open descriptor; the copy is owned by the stream below, which closedir closes.
        let fd = unsafe { libc::dup(self.file.as_raw_fd()) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fd is a directory descriptor this function owns; on failure it is closed here.
        let stream = unsafe { libc::fdopendir(fd) };
        if stream.is_null() {
            let e = io::Error::last_os_error();
            // SAFETY: fd is still owned here.
            unsafe { libc::close(fd) };
            return Err(e);
        }
        let stream = Stream(stream);
        // SAFETY: the stream is valid until it is dropped.
        unsafe { libc::rewinddir(stream.0) };
        read_names(|| {
            if stop() {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "listing stopped"));
            }
            stream.next()
        })
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", self.path.display())))
    }

    /// Removes the non-directory entry `name` in it; a missing one is fine.
    pub(crate) fn remove(&self, name: &OsStr) -> io::Result<()> {
        let c = cname(name)?;
        // SAFETY: c is NUL-terminated; the descriptor is open.
        if unsafe { libc::unlinkat(self.file.as_raw_fd(), c.as_ptr(), 0) } != 0 {
            let e = io::Error::last_os_error();
            if e.kind() != io::ErrorKind::NotFound {
                return Err(io::Error::new(
                    e.kind(),
                    format!("remove {}: {e}", self.path.join(name).display()),
                ));
            }
        }
        Ok(())
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;

    /// A listing ends only at its end: an error of any read (after some names, or at once) is the result, never a
    /// shorter list, so no caller takes an unread record for an absent one.
    #[test]
    fn a_read_error_of_a_listing_is_an_error_not_its_end() {
        let names = |n: &[&str]| n.iter().map(OsString::from).collect::<Vec<_>>();
        let mut it = names(&[".", "a", "..", "b"]).into_iter();
        assert_eq!(read_names(|| Ok(it.next())).unwrap(), names(&["a", "b"]));
        for fail_at in 0..3 {
            let mut n = 0;
            let r = read_names(|| {
                n += 1;
                if n > fail_at {
                    Err(io::Error::from_raw_os_error(libc::EIO))
                } else {
                    Ok(Some(OsString::from(format!("r{n}"))))
                }
            });
            assert_eq!(r.unwrap_err().raw_os_error(), Some(libc::EIO), "{fail_at}");
        }
        // a real directory reads whole, again from its start
        let s = tempfile::tempdir().unwrap();
        std::fs::write(s.path().join("x"), "").unwrap();
        let d = Dir::open(s.path()).unwrap().unwrap();
        assert_eq!(d.names().unwrap(), names(&["x"]));
        assert_eq!(
            d.names().unwrap(),
            names(&["x"]),
            "a second listing starts over"
        );
    }
}
