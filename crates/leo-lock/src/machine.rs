//! Which machine and which volume a record was made on, across reboots.
//!
//! A boot session ([`crate::BootId`]) changes at every boot, so after a reboot it says nothing about whether the
//! machine reached now is the one a record was made on. Two persistent identities do: the machine's hardware UUID
//! (`gethostuuid(2)`, the platform UUID) and the UUID of the volume a path is on (`getattrlist(2)`,
//! `ATTR_VOL_UUID`). Neither is stored or shown as it is: each is kept as a fingerprint, the SHA-256 of a label and
//! the UUID's bytes (64 lower-case hex digits), and messages show at most its first 12 digits ([`short`]). A clone or
//! restore of a volume that keeps its UUID, or a machine whose platform UUID was copied, is not told apart: the
//! operator vouches that the state volumes are the originals.

use std::ffi::CString;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use sha2::{Digest, Sha256};

/// The number of hex digits of a fingerprint a message shows.
const SHORT: usize = 12;

fn fingerprint(label: &str, uuid: &[u8; 16]) -> io::Result<String> {
    if uuid.iter().all(|b| *b == 0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("the {label} UUID is all zero"),
        ));
    }
    let mut h = Sha256::new();
    h.update(b"leo-");
    h.update(label.as_bytes());
    h.update([0u8]);
    h.update(uuid);
    Ok(hex::encode(h.finalize()))
}

/// The fingerprint of this machine's hardware UUID. An unreadable or all-zero UUID is an error, never a default.
pub(crate) fn machine() -> io::Result<String> {
    let mut uuid = [0u8; 16];
    let wait = libc::timespec {
        tv_sec: 5,
        tv_nsec: 0,
    };
    // SAFETY: uuid holds the 16 bytes gethostuuid writes; wait is a valid timespec.
    if unsafe { libc::gethostuuid(uuid.as_mut_ptr(), &wait) } != 0 {
        let e = io::Error::last_os_error();
        return Err(io::Error::new(e.kind(), format!("gethostuuid: {e}")));
    }
    fingerprint("machine", &uuid)
}

/// The fingerprint of the UUID of the volume `path` is on (a final symbolic link is not followed). A volume without
/// a UUID, or one that cannot be read, is an error.
pub(crate) fn volume(path: &Path) -> io::Result<String> {
    #[repr(C, packed(4))]
    struct Reply {
        len: u32,
        uuid: [u8; 16],
    }
    let name = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
    let mut want = libc::attrlist {
        bitmapcount: libc::ATTR_BIT_MAP_COUNT,
        reserved: 0,
        commonattr: 0,
        volattr: libc::ATTR_VOL_INFO | libc::ATTR_VOL_UUID,
        dirattr: 0,
        fileattr: 0,
        forkattr: 0,
    };
    let mut reply = Reply {
        len: 0,
        uuid: [0; 16],
    };
    // SAFETY: name is NUL-terminated; want and reply are valid for the call, reply for its full size.
    let rc = unsafe {
        libc::getattrlist(
            name.as_ptr(),
            (&raw mut want).cast(),
            (&raw mut reply).cast(),
            size_of::<Reply>(),
            libc::FSOPT_NOFOLLOW,
        )
    };
    if rc != 0 {
        let e = io::Error::last_os_error();
        return Err(io::Error::new(
            e.kind(),
            format!("the volume of {}: {e}", path.display()),
        ));
    }
    let len = reply.len;
    if len as usize != size_of::<Reply>() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("the volume of {} has no UUID", path.display()),
        ));
    }
    let uuid = reply.uuid;
    fingerprint("volume", &uuid)
}

/// Whether `s` has a fingerprint's form: 64 lower-case hex digits.
pub(crate) fn is_fingerprint(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The start of a fingerprint, for messages.
pub(crate) fn short(fingerprint: &str) -> &str {
    fingerprint.get(..SHORT).unwrap_or(fingerprint)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn this_machine_and_its_volumes_have_stable_fingerprints() {
        let m = machine().unwrap();
        assert!(is_fingerprint(&m), "{m}");
        assert_eq!(machine().unwrap(), m);
        let dir = tempfile::tempdir().unwrap();
        let v = volume(dir.path()).unwrap();
        assert!(is_fingerprint(&v), "{v}");
        assert_eq!(volume(dir.path()).unwrap(), v);
        // any entry on the volume names it, not only its root
        std::fs::write(dir.path().join("f"), "").unwrap();
        assert_eq!(volume(&dir.path().join("f")).unwrap(), v);
        assert_ne!(m, v);
        assert!(volume(&dir.path().join("missing")).is_err());
        assert_eq!(short(&m).len(), SHORT);
    }

    #[test]
    fn fingerprints_are_labelled_and_never_of_a_zero_uuid() {
        let u = [7u8; 16];
        assert_ne!(
            fingerprint("machine", &u).unwrap(),
            fingerprint("volume", &u).unwrap()
        );
        assert!(fingerprint("machine", &[0; 16]).is_err());
        assert!(!is_fingerprint(&"A".repeat(64)));
        assert!(!is_fingerprint(&"a".repeat(63)));
    }
}
