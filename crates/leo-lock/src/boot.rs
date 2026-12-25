//! Which boot of this machine a record was written in.
//!
//! Darwin's `kern.bootsessionuuid` is a UUID made anew at every boot. A record of file identities (device and inode
//! numbers) and immutable flags made in one boot is not trusted in another: the flags persist across a reboot, while
//! the device number may not. Only an explicit, evidence-checked rebind carries such a record into a new boot, never
//! as committed ([`crate::Locked::rebind`], with the machine and volume fingerprints of [`crate::machine`]).
//! `kern.boottime` is read too, for messages only: it can be adjusted, so it is never compared.

use std::ffi::CStr;
use std::fmt;
use std::io;

/// The boot session: a UUID, upper-case hex as the kernel gives it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootId {
    session: String,
}

impl BootId {
    /// This boot's session, from `kern.bootsessionuuid`. An unreadable or malformed value is an error, never a
    /// default.
    pub fn current() -> io::Result<BootId> {
        let raw = sysctl_string(c"kern.bootsessionuuid")?;
        BootId::parse(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// A session given as text (a journal's, or a test's): it must be a UUID (8-4-4-4-12 hex digits).
    pub fn parse(session: &str) -> Result<BootId, String> {
        if !is_uuid(session) {
            return Err(format!("not a boot session UUID: {session:?}"));
        }
        Ok(BootId {
            session: session.to_ascii_uppercase(),
        })
    }

    pub fn as_str(&self) -> &str {
        &self.session
    }
}

impl fmt::Display for BootId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.session)
    }
}

fn is_uuid(s: &str) -> bool {
    let groups: Vec<&str> = s.split('-').collect();
    groups.len() == 5
        && groups
            .iter()
            .zip([8, 4, 4, 4, 12])
            .all(|(g, n)| g.len() == n && g.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// Seconds since the epoch at which this machine booted (`kern.boottime`), for messages only: the clock can be set,
/// so this is never compared. `None` when unreadable.
pub(crate) fn boot_time() -> Option<u64> {
    let mut tv = libc::timeval {
        tv_sec: 0,
        tv_usec: 0,
    };
    let mut n = size_of::<libc::timeval>();
    // SAFETY: tv and n are valid for the call; kern.boottime is a struct timeval.
    let rc = unsafe {
        libc::sysctlbyname(
            c"kern.boottime".as_ptr(),
            (&raw mut tv).cast(),
            &mut n,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && n == size_of::<libc::timeval>() && tv.tv_sec > 0).then_some(tv.tv_sec as u64)
}

/// The macOS build this machine runs (`kern.osversion`), e.g. `26C62`.
pub fn os_build() -> io::Result<String> {
    sysctl_string(c"kern.osversion")
}

fn sysctl_string(name: &CStr) -> io::Result<String> {
    let mut buf = [0u8; 128];
    let mut n = buf.len();
    // SAFETY: buf and n are valid for the call; the kernel writes at most n bytes.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut n,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        let e = io::Error::last_os_error();
        return Err(io::Error::new(e.kind(), format!("sysctl {name:?}: {e}")));
    }
    let text = &buf[..n.min(buf.len())];
    let text = text.split(|b| *b == 0).next().unwrap_or_default();
    String::from_utf8(text.to_vec()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("sysctl {name:?}: not UTF-8"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_boot_session_is_a_uuid_and_stable() {
        let a = BootId::current().unwrap();
        let b = BootId::current().unwrap();
        assert_eq!(a, b);
        assert!(is_uuid(a.as_str()), "{a}");
        assert!(boot_time().is_some());
        assert!(!os_build().unwrap().is_empty());
    }

    #[test]
    fn malformed_sessions_are_refused() {
        for bad in [
            "",
            "x",
            "3F65E443CF0443E6AD533791643AA986",
            "3F65E443-CF04-43E6-AD53-3791643AA98",
            "3F65E443-CF04-43E6-AD53-3791643AA9866",
            "3F65E443-CF04-43E6-AD53-3791643AA98G",
            "3F65E443-CF04-43E6-AD53-3791643AA986-0",
            " 3F65E443-CF04-43E6-AD53-3791643AA986",
            "3F65E443-CF04-43E6-AD53-3791643AA986\n",
        ] {
            assert!(BootId::parse(bad).is_err(), "{bad:?}");
        }
        assert_eq!(
            BootId::parse("3f65e443-cf04-43e6-ad53-3791643aa986")
                .unwrap()
                .as_str(),
            "3F65E443-CF04-43E6-AD53-3791643AA986"
        );
    }
}
