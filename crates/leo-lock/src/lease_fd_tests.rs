use crate::identity::Identity;
use crate::lease_fd::{LeaseFd, Mode, TAG, recv_leases, send_fds, send_leases};
use crate::testutil::{Scratch, eventually, is_cloexec, take_lease as take};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

const LIMIT: Duration = Duration::from_secs(10);

fn lock_path(s: &Scratch) -> PathBuf {
    s.path().join("host0.gpu")
}

fn is_free(path: &Path) -> bool {
    LeaseFd::try_lock(path, Mode::Exclusive).unwrap().is_some()
}

fn assert_held(path: &Path) {
    assert!(!is_free(path), "the lock was released");
}

fn assert_free_soon(path: &Path) {
    eventually(LIMIT, || is_free(path));
}

#[test]
fn a_message_with_many_descriptors_is_refused_without_closing_or_leaking_any() {
    let s = Scratch::new();
    let p = lock_path(&s);
    let lease = take(&p, Mode::Exclusive);
    let id = lease.identity().unwrap();
    let fd = lease.as_raw_fd();
    let (a, b) = UnixStream::pair().unwrap();
    b.set_read_timeout(Some(LIMIT)).unwrap();
    for n in [5, 6, 8, 16] {
        send_fds(&a, &vec![fd; n], TAG).unwrap();
        assert!(
            recv_leases(&b, &[Mode::Exclusive]).is_err(),
            "{n} descriptors"
        );
        assert_eq!(open_descriptors_of(id), 1, "{n} descriptors leaked");
        // SAFETY: F_GETFD only reads the flags of descriptor 0, which must still be open.
        assert!(
            unsafe { libc::fcntl(0, libc::F_GETFD) } >= 0,
            "stdin closed"
        );
    }
    drop(lease);
    assert_free_soon(&p);
}

/// How many descriptors of this process refer to the file `id`.
fn open_descriptors_of(id: Identity) -> usize {
    std::fs::read_dir("/dev/fd")
        .unwrap()
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.parse::<RawFd>().ok())
        .filter(|fd| {
            // SAFETY: stat is plain data; fstat only reads the descriptor (the listing's own one may be gone).
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            let ok = unsafe { libc::fstat(*fd, &mut st) } == 0;
            ok && st.st_ino as u64 == id.ino && st.st_dev as u64 == id.dev
        })
        .count()
}

#[test]
fn new_cloned_and_received_descriptors_are_close_on_exec() {
    let s = Scratch::new();
    let lease = take(&lock_path(&s), Mode::Exclusive);
    assert!(is_cloexec(&lease));
    assert!(is_cloexec(&lease.try_clone().unwrap()));
    let (a, b) = UnixStream::pair().unwrap();
    send_leases(&a, &[&lease]).unwrap();
    let got = recv_leases(&b, &[Mode::Exclusive]).unwrap().pop().unwrap();
    assert!(is_cloexec(&got));
    assert!(got.refers_to(&lock_path(&s)).unwrap());
}

#[test]
fn the_last_close_releases_and_one_unlock_would_release_every_copy() {
    let s = Scratch::new();
    let p = lock_path(&s);
    let a = take(&p, Mode::Exclusive);
    let b = a.try_clone().unwrap();
    assert!(LeaseFd::try_lock(&p, Mode::Exclusive).unwrap().is_none());
    assert!(LeaseFd::try_lock(&p, Mode::Shared).unwrap().is_none());
    drop(a);
    assert_held(&p);
    drop(b);
    assert_free_soon(&p);

    // shared holders from two opens block an exclusive one until both are gone
    let x = take(&p, Mode::Shared);
    let y = take(&p, Mode::Shared);
    assert_eq!(x.mode(), Mode::Shared);
    assert!(LeaseFd::try_lock(&p, Mode::Exclusive).unwrap().is_none());
    drop(x);
    assert!(LeaseFd::try_lock(&p, Mode::Exclusive).unwrap().is_none());
    drop(y);
    assert_free_soon(&p);

    // the platform fact behind the missing unlock method: LOCK_UN on one copy frees the lock for all of them
    let a = take(&p, Mode::Exclusive);
    let b = a.try_clone().unwrap();
    // SAFETY: flock on a descriptor this test owns.
    assert_eq!(unsafe { libc::flock(a.as_raw_fd(), libc::LOCK_UN) }, 0);
    assert!(is_free(&p), "an unlock on one copy releases the others");
    drop((a, b));
}

#[test]
fn passing_in_process_keeps_the_lock_while_in_flight_and_after_disconnects() {
    let s = Scratch::new();
    let p = lock_path(&s);

    // sent, sender's copy dropped: held in flight, then by the receiver, then free
    let (a, b) = UnixStream::pair().unwrap();
    let lease = take(&p, Mode::Exclusive);
    send_leases(&a, &[&lease]).unwrap();
    drop(lease);
    assert_held(&p);
    let got = recv_leases(&b, &[Mode::Exclusive]).unwrap().pop().unwrap();
    assert_eq!(got.mode(), Mode::Exclusive);
    assert_held(&p);
    drop(got);
    assert_free_soon(&p);

    // the sender hangs up after sending: the descriptor can still be received
    let (a, b) = UnixStream::pair().unwrap();
    let lease = take(&p, Mode::Shared);
    send_leases(&a, &[&lease]).unwrap();
    drop(lease);
    drop(a);
    let got = recv_leases(&b, &[Mode::Shared]).unwrap().pop().unwrap();
    assert_held(&p);
    drop(got);
    assert_free_soon(&p);

    // the receiving socket closes with the descriptor still in flight: it is disposed of
    let (a, b) = UnixStream::pair().unwrap();
    let lease = take(&p, Mode::Exclusive);
    send_leases(&a, &[&lease]).unwrap();
    drop(lease);
    assert_held(&p);
    drop(b);
    assert_free_soon(&p);
    drop(a);
}

#[test]
fn a_malformed_message_is_an_error_and_leaks_no_descriptor() {
    let s = Scratch::new();
    let p = lock_path(&s);
    let lease = take(&p, Mode::Exclusive);
    let id = lease.identity().unwrap();
    let fd = lease.as_raw_fd();
    assert_eq!(open_descriptors_of(id), 1);
    let (a, b) = UnixStream::pair().unwrap();
    b.set_read_timeout(Some(LIMIT)).unwrap();

    send_fds(&a, &[fd], b'x').unwrap();
    assert!(
        recv_leases(&b, &[Mode::Exclusive]).is_err(),
        "wrong payload"
    );
    assert_eq!(open_descriptors_of(id), 1);

    send_fds(&a, &[fd, fd], TAG).unwrap();
    assert!(
        recv_leases(&b, &[Mode::Exclusive]).is_err(),
        "two descriptors"
    );
    assert_eq!(open_descriptors_of(id), 1);

    send_fds(&a, &[], TAG).unwrap();
    assert!(
        recv_leases(&b, &[Mode::Exclusive]).is_err(),
        "no descriptor"
    );

    drop(a);
    assert!(
        recv_leases(&b, &[Mode::Exclusive]).is_err(),
        "end of stream"
    );
    assert_eq!(open_descriptors_of(id), 1);
    assert_held(&p);
}
