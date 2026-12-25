use std::fs;
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle, sleep};
use std::time::{Duration, Instant};

use crate::identity::Identity;
use crate::lease_fd::{LeaseFd, Mode};
use crate::random_id;
use crate::scope::HostSet;
use crate::segment::*;
use crate::testutil::{Scratch, eventually};
use crate::wire::{FRAME_IO, read_frame, write_frame};

pub(crate) const KEY: &str = "5e6d000000000000000000000000000000000000000000000000000000000001";
const LIMIT: Duration = Duration::from_secs(10);

pub(crate) fn far() -> Instant {
    Instant::now() + Duration::from_secs(3600)
}

fn roots(scratch: &Scratch, host: u32) -> SegmentRoots {
    SegmentRoots::new(host, &scratch.path().join("segment").join(host.to_string())).unwrap()
}

/// `f`'s first `Some`, polled every 10 ms for at most [`LIMIT`] (a `fork` in another test may hold a copy of a lock
/// briefly).
pub(crate) fn soon<T>(mut f: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + LIMIT;
    loop {
        if let Some(v) = f() {
            return v;
        }
        assert!(Instant::now() < deadline, "not in time");
        sleep(Duration::from_millis(10));
    }
}

/// Both segment locks, exclusively.
fn taken(roots: &SegmentRoots) -> (LeaseFd, LeaseFd) {
    soon(|| match try_take_segment(roots).unwrap() {
        Take::Taken { state, users } => Some((state, users)),
        _ => None,
    })
}

/// A fill's part on `roots`' host: both locks taken, the users lock let go, the holder lock shared.
fn part(scratch: &Scratch, roots: &SegmentRoots, g: &str, epoch: &str, hosts: u32) -> ResidentPart {
    let (state, users) = taken(roots);
    let users_id = users.identity().unwrap();
    drop(users);
    let holder = LeaseFd::try_lock(&scratch.path().join("holder.lock"), Mode::Shared)
        .unwrap()
        .unwrap();
    ResidentPart::new(
        roots.clone(),
        g,
        epoch,
        HostSet::new(hosts).unwrap(),
        KEY,
        holder,
        state,
        users_id,
        crate::BootId::current().unwrap(),
    )
    .unwrap()
}

pub(crate) fn published(
    scratch: &Scratch,
    roots: &SegmentRoots,
    g: &str,
    epoch: &str,
    hosts: u32,
) -> ResidentPart {
    let mut p = part(scratch, roots, g, epoch, hosts);
    p.publish().unwrap();
    p
}

/// A part serving in its own thread until `stop` (or a release); the thread returns the part. Dropped, it stops the
/// thread and waits for it (the part ends with it).
pub(crate) struct Server {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<(ResidentPart, ServeEnd)>>,
}

pub(crate) fn serve(mut part: ResidentPart) -> Server {
    let stop = Arc::new(AtomicBool::new(false));
    let s = stop.clone();
    let thread = thread::spawn(move || {
        let end = part.serve(far(), || s.load(Ordering::SeqCst)).unwrap();
        (part, end)
    });
    Server {
        stop,
        thread: Some(thread),
    }
}

impl Server {
    /// Stops the serve loop and returns the part.
    pub(crate) fn end(self) -> (ResidentPart, ServeEnd) {
        self.stop.store(true, Ordering::SeqCst);
        self.join()
    }

    /// Waits for the serve loop to end by itself (a release).
    pub(crate) fn join(mut self) -> (ResidentPart, ServeEnd) {
        self.thread.take().unwrap().join().unwrap()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn gone(r: Result<(), SegmentError>) -> bool {
    matches!(r, Err(SegmentError::Gone(_)))
}

fn exists(p: &Path) -> bool {
    fs::symlink_metadata(p).is_ok()
}

// ---- Roots and advertisement ----

#[test]
fn segment_roots_are_checked_and_nothing_is_created() {
    assert!(SegmentRoots::new(0, Path::new("relative/seg")).is_err());
    assert!(SegmentRoots::new(32, Path::new("/tmp/seg")).is_err());
    let long = PathBuf::from("/tmp").join("x".repeat(80));
    assert!(SegmentRoots::new(0, &long).is_err());
    let s = Scratch::short();
    let r = roots(&s, 1);
    assert_eq!(r.dir(), s.path().join("segment/1"));
    assert_eq!(read_advert(&r).unwrap(), None);
    assert!(matches!(
        try_users_shared(&r),
        Err(SegmentError::NoSegment(_))
    ));
    assert_eq!(
        request_release(&r, &random_id().unwrap()).unwrap(),
        ReleaseOutcome::NotResident
    );
    assert!(!exists(&s.path().join("segment")));
}

#[test]
fn segment_advert_round_trip_and_refusals() {
    let s = Scratch::short();
    let r = roots(&s, 0);
    let (g, epoch) = (random_id().unwrap(), random_id().unwrap());
    let p = published(&s, &r, &g, &epoch, 0b11);
    let ad = read_advert(&r).unwrap().unwrap();
    assert_eq!(
        (ad.generation.as_str(), ad.epoch.as_str(), ad.host),
        (g.as_str(), epoch.as_str(), 0)
    );
    assert_eq!((ad.hosts().bits(), ad.key.as_str()), (0b11, KEY));
    assert_eq!(
        ad.users(),
        Identity::at(&r.dir().join("users.lock")).unwrap()
    );
    assert_eq!(
        ad.state(),
        Identity::at(&r.dir().join("state.lock")).unwrap()
    );
    assert_eq!(Advert::decode(&ad.encode(), 0).unwrap(), ad);
    // the advertisement on another host is refused
    assert!(Advert::decode(&ad.encode(), 1).is_err());

    let good: serde_json::Value = serde_json::from_slice(&ad.encode()).unwrap();
    let bad = |f: &dyn Fn(&mut serde_json::Value)| {
        let mut v = good.clone();
        f(&mut v);
        Advert::decode(&serde_json::to_vec(&v).unwrap(), 0)
    };
    assert!(bad(&|_| {}).is_ok());
    assert!(bad(&|v| v["generation"] = "xyz".into()).is_err());
    assert!(bad(&|v| v["epoch"] = epoch.to_uppercase().into()).is_err());
    assert!(bad(&|v| v["key"] = "ab".into()).is_err());
    assert!(bad(&|v| v["hosts"] = 0b10.into()).is_err());
    assert!(bad(&|v| v["hosts"] = 0.into()).is_err());
    assert!(bad(&|v| v["version"] = 1.into()).is_err());
    // an advertisement without its publisher's boot (the older format), or with a malformed one
    assert!(
        bad(&|v| {
            v.as_object_mut().unwrap().remove("boot");
        })
        .is_err()
    );
    assert!(bad(&|v| v["boot"] = "not-a-boot".into()).is_err());
    assert!(bad(&|v| v["boot"] = v["boot"].as_str().unwrap().to_lowercase().into()).is_err());
    assert!(bad(&|v| v["extra"] = 1.into()).is_err());
    let mut long = ad.encode();
    long.splice(1..1, vec![b' '; 4096]);
    assert!(Advert::decode(&long, 0).is_err());

    // on disk: garbage, a symbolic link at `ad`, a symbolic link for the directory
    let ad_path = r.dir().join("ad");
    let copy = s.path().join("ad-copy");
    fs::copy(&ad_path, &copy).unwrap();
    fs::write(&ad_path, b"{").unwrap();
    assert!(matches!(read_advert(&r), Err(SegmentError::Invalid(_))));
    fs::remove_file(&ad_path).unwrap();
    std::os::unix::fs::symlink(&copy, &ad_path).unwrap();
    assert!(matches!(read_advert(&r), Err(SegmentError::Invalid(_))));
    fs::remove_file(&ad_path).unwrap();
    let linked = SegmentRoots::new(0, &s.path().join("linked")).unwrap();
    std::os::unix::fs::symlink(r.dir(), linked.dir()).unwrap();
    assert!(matches!(
        read_advert(&linked),
        Err(SegmentError::Invalid(_))
    ));
    assert!(try_take_segment(&linked).is_err());
    assert!(try_users_shared(&linked).is_err());
    drop(p);
}

#[test]
fn segment_publish_is_once_and_a_dropped_part_removes_its_files() {
    let s = Scratch::short();
    let r = roots(&s, 0);
    let (g, epoch) = (random_id().unwrap(), random_id().unwrap());
    let mut p = published(&s, &r, &g, &epoch, 0b1);
    assert!(matches!(p.publish(), Err(SegmentError::Invalid(_))));
    assert!(exists(&r.sock_path(&g)) && exists(&r.ad_path()));
    // a second fill cannot take the host meanwhile
    assert!(matches!(try_take_segment(&r).unwrap(), Take::StateBusy));
    drop(p);
    assert!(!exists(&r.sock_path(&g)) && !exists(&r.ad_path()));
    eventually(LIMIT, || {
        matches!(try_take_segment(&r), Ok(Take::Taken { .. }))
    });
}

#[test]
fn segment_part_needs_the_fills_locks() {
    let s = Scratch::short();
    let r = roots(&s, 0);
    let (g, epoch) = (random_id().unwrap(), random_id().unwrap());
    let Take::Taken { state, users } = try_take_segment(&r).unwrap() else {
        panic!("busy");
    };
    let users_id = users.identity().unwrap();
    drop(users);
    let holder = || {
        LeaseFd::try_lock(&s.path().join("holder.lock"), Mode::Shared)
            .unwrap()
            .unwrap()
    };
    let other = LeaseFd::try_lock(&s.path().join("other.lock"), Mode::Exclusive)
        .unwrap()
        .unwrap();
    let hosts = HostSet::new(0b1).unwrap();
    // a lock on another file, a host outside the coverage, another users lock, malformed ids
    let new = |state, hosts, users, g: &str| {
        ResidentPart::new(
            r.clone(),
            g,
            &epoch,
            hosts,
            KEY,
            holder(),
            state,
            users,
            crate::BootId::current().unwrap(),
        )
    };
    assert!(new(other, hosts, users_id, &g).is_err());
    let state2 = state.try_clone().unwrap();
    assert!(new(state2, HostSet::new(0b10).unwrap(), users_id, &g).is_err());
    let state2 = state.try_clone().unwrap();
    let wrong = Identity {
        dev: users_id.dev,
        ino: users_id.ino + 1,
    };
    assert!(new(state2, hosts, wrong, &g).is_err());
    let state2 = state.try_clone().unwrap();
    assert!(new(state2, hosts, users_id, "G").is_err());
    new(state, hosts, users_id, &g).unwrap();
}

#[test]
fn segment_reclaim_refuses_an_advertisement_of_other_lock_files() {
    let s = Scratch::short();
    let r = roots(&s, 0);
    let (g, epoch) = (random_id().unwrap(), random_id().unwrap());
    let p = published(&s, &r, &g, &epoch, 0b1);
    let ad = fs::read(r.ad_path()).unwrap();
    drop(p);
    fs::write(r.ad_path(), &ad).unwrap();
    // the users lock was replaced: a user of the old generation may still hold the old file
    fs::rename(r.users_lock(), s.path().join("users.old")).unwrap();
    let (state, users) = taken(&r);
    let e = reclaim_stale(&r, &state, &users);
    assert!(matches!(e, Err(SegmentError::Invalid(_))), "{e:?}");
    assert_eq!(fs::read(r.ad_path()).unwrap(), ad);
    // the same with the state lock replaced
    drop((state, users));
    fs::rename(s.path().join("users.old"), r.users_lock()).unwrap();
    fs::rename(r.state_lock(), s.path().join("state.old")).unwrap();
    let (state, users) = taken(&r);
    assert!(matches!(
        reclaim_stale(&r, &state, &users),
        Err(SegmentError::Invalid(_))
    ));
    assert!(exists(&r.ad_path()));
}

#[test]
fn segment_take_and_reclaim_stale() {
    let s = Scratch::short();
    let r = roots(&s, 0);
    let (g, epoch) = (random_id().unwrap(), random_id().unwrap());
    let server = serve(published(&s, &r, &g, &epoch, 0b1));
    let user = soon(|| try_users_shared(&r).unwrap());
    validate_attached(user.as_raw_fd(), &g, &epoch, &r, Peer::Attach).unwrap();
    // the holder dies: its locks close and its files stay behind (stale)
    let ad = fs::read(r.ad_path()).unwrap();
    let (p, end) = server.end();
    assert_eq!(end, ServeEnd::Stopped);
    drop(p);
    fs::write(r.ad_path(), &ad).unwrap();
    drop(UnixListener::bind(r.sock_path(&g)).unwrap());
    fs::write(r.dir().join("ad.tmp.x"), b"").unwrap();
    let before = crate::testutil::tree(r.dir());
    // attaching fails: no holder keeps the state lock, and no holder answers
    assert!(matches!(
        validate_attached(user.as_raw_fd(), &g, &epoch, &r, Peer::Attach),
        Err(SegmentError::Gone(_))
    ));
    assert!(gone(handshake(&r, &g, &epoch, Peer::Attach)));
    assert_eq!(
        request_release(&r, &g).unwrap(),
        ReleaseOutcome::NotResident
    );
    // a fill finds the users of the dead holder and leaves the files alone
    eventually(LIMIT, || {
        matches!(try_take_segment(&r), Ok(Take::UsersBusy))
    });
    assert_eq!(crate::testutil::tree(r.dir()), before);
    drop(user);
    let (state, users) = taken(&r);
    // proof needs both locks exclusively
    let shared = state.try_clone().unwrap();
    drop(users);
    let users = soon(|| try_users_shared(&r).unwrap());
    assert!(matches!(
        reclaim_stale(&r, &shared, &users),
        Err(SegmentError::Invalid(_))
    ));
    assert_eq!(crate::testutil::tree(r.dir()), before);
    drop(users);
    let users = soon(|| LeaseFd::try_lock(&r.users_lock(), Mode::Exclusive).unwrap());
    reclaim_stale(&r, &state, &users).unwrap();
    assert!(
        !exists(&r.ad_path()) && !exists(&r.sock_path(&g)) && !exists(&r.dir().join("ad.tmp.x"))
    );
    assert!(exists(&r.state_lock()) && exists(&r.users_lock()));
}

// ---- The handshake ----

#[test]
fn segment_handshake_answers_only_the_live_generation() {
    let s = Scratch::short();
    let (r0, r1) = (roots(&s, 0), roots(&s, 1));
    let (g, epoch) = (random_id().unwrap(), random_id().unwrap());
    let server = serve(published(&s, &r0, &g, &epoch, 0b11));
    handshake(&r0, &g, &epoch, Peer::Attach).unwrap();
    // another generation, epoch or host
    assert!(gone(handshake(
        &r0,
        &random_id().unwrap(),
        &epoch,
        Peer::Attach
    )));
    assert!(gone(handshake(
        &r0,
        &g,
        &random_id().unwrap(),
        Peer::Attach
    )));
    let mut raw = UnixStream::connect(r0.sock_path(&g)).unwrap();
    let hello = Ask::Hello {
        generation: g.clone(),
        epoch: epoch.clone(),
        host: 1,
    };
    write_frame(&mut raw, &hello).unwrap();
    assert_eq!(read_frame::<Answer>(&mut raw).unwrap(), Answer::Refused);
    handshake(&r0, &g, &epoch, Peer::Attach).unwrap();
    // draining: the listener is gone at once
    assert_eq!(request_release(&r0, &g).unwrap(), ReleaseOutcome::Requested);
    let t = Instant::now();
    assert!(gone(handshake(&r0, &g, &epoch, Peer::Attach)));
    assert!(t.elapsed() < Duration::from_secs(1));
    let (_p, end) = server.end();
    assert_eq!(end, ServeEnd::Released);

    // a socket file nobody listens on (a dead holder's)
    drop(try_take_segment(&r1).unwrap());
    let dead = random_id().unwrap();
    drop(UnixListener::bind(r1.sock_path(&dead)).unwrap());
    let t = Instant::now();
    assert!(gone(handshake(&r1, &dead, &epoch, Peer::Attach)));
    assert!(t.elapsed() < Duration::from_secs(1));
    // a malformed generation
    assert!(matches!(
        handshake(&r1, "../x", &epoch, Peer::Attach),
        Err(SegmentError::Invalid(_))
    ));
}

#[test]
fn segment_handshake_times_out_for_a_silent_peer() {
    let s = Scratch::short();
    let r1 = roots(&s, 1);
    let epoch = random_id().unwrap();
    drop(try_take_segment(&r1).unwrap());
    // a peer that never answers: bounded
    let silent = random_id().unwrap();
    let _listener = UnixListener::bind(r1.sock_path(&silent)).unwrap();
    let t = Instant::now();
    assert!(gone(handshake(&r1, &silent, &epoch, Peer::Attach)));
    assert!(t.elapsed() >= FRAME_IO && t.elapsed() < FRAME_IO * 2);
}

#[test]
fn segment_release_times_out_for_a_silent_peer() {
    let s = Scratch::short();
    let r1 = roots(&s, 1);
    drop(try_take_segment(&r1).unwrap());
    let silent = random_id().unwrap();
    let _listener = UnixListener::bind(r1.sock_path(&silent)).unwrap();
    assert!(request_release(&r1, &silent).is_err());
}

// ---- A release reaches only its own generation ----

#[test]
fn segment_release_is_bound_to_the_generation() {
    let s = Scratch::short();
    let (r0, r1) = (roots(&s, 0), roots(&s, 1));
    let epoch = random_id().unwrap();
    let (g, g2) = (random_id().unwrap(), random_id().unwrap());
    let server = serve(published(&s, &r0, &g, &epoch, 0b1));
    let server2 = serve(published(&s, &r1, &g2, &epoch, 0b10));
    // G' is not served on host 0: nothing reaches it
    assert_eq!(
        request_release(&r0, &g2).unwrap(),
        ReleaseOutcome::NotResident
    );
    handshake(&r1, &g2, &epoch, Peer::Attach).unwrap();
    // a release naming G' on G's socket is refused; G serves on
    let mut raw = UnixStream::connect(r0.sock_path(&g)).unwrap();
    write_frame(
        &mut raw,
        &Ask::Release {
            generation: g2.clone(),
        },
    )
    .unwrap();
    assert_eq!(read_frame::<Answer>(&mut raw).unwrap(), Answer::Refused);
    handshake(&r0, &g, &epoch, Peer::Attach).unwrap();
    // G's own release ends its serve loop with the advertisement and socket gone
    assert_eq!(request_release(&r0, &g).unwrap(), ReleaseOutcome::Requested);
    assert!(!exists(&r0.ad_path()) && !exists(&r0.sock_path(&g)));
    let (mut p, end) = server.join();
    assert_eq!(end, ServeEnd::Released);
    // a released part never publishes again (a draining one cannot even be asked: `drain` consumes it)
    assert!(matches!(p.publish(), Err(SegmentError::Invalid(_))));
    assert!(!exists(&r0.ad_path()) && !exists(&r0.sock_path(&g)));
    // asking again is harmless
    assert_eq!(
        request_release(&r0, &g).unwrap(),
        ReleaseOutcome::NotResident
    );
    assert!(matches!(
        request_release(&r0, "zz"),
        Err(SegmentError::Invalid(_))
    ));
    drop(p);
    // G' is untouched
    handshake(&r1, &g2, &epoch, Peer::Attach).unwrap();
    assert_eq!(read_advert(&r1).unwrap().unwrap().generation, g2);
    let (_p2, end) = server2.end();
    assert_eq!(end, ServeEnd::Stopped);
}

// ---- Draining ----

#[test]
fn segment_drain_waits_for_users_and_names_handshake_peers() {
    let s = Scratch::short();
    let r = roots(&s, 0);
    let (g, epoch) = (random_id().unwrap(), random_id().unwrap());
    let calls: Arc<Mutex<Vec<Vec<u32>>>> = Arc::default();
    let stop = Arc::new(AtomicBool::new(false));
    let mut part = published(&s, &r, &g, &epoch, 0b1);
    let (c, st) = (calls.clone(), stop.clone());
    let holder = thread::spawn(move || {
        assert_eq!(part.serve(far(), || false).unwrap(), ServeEnd::Released);
        let deadline = Instant::now() + Duration::from_millis(100);
        part.drain(
            deadline,
            |pids| c.lock().unwrap().push(pids.to_vec()),
            || st.load(Ordering::SeqCst),
        )
    });
    let user = soon(|| try_users_shared(&r).unwrap());
    validate_attached(user.as_raw_fd(), &g, &epoch, &r, Peer::Attach).unwrap();
    assert_eq!(request_release(&r, &g).unwrap(), ReleaseOutcome::Requested);
    eventually(LIMIT, || !calls.lock().unwrap().is_empty());
    sleep(Duration::from_millis(150));
    assert_eq!(*calls.lock().unwrap(), vec![vec![std::process::id()]]);
    assert!(!holder.is_finished());
    assert_eq!(read_advert(&r).unwrap(), None);
    assert!(!exists(&r.sock_path(&g)));
    assert!(matches!(try_take_segment(&r).unwrap(), Take::StateBusy));
    // the user goes: drained, holding both locks
    drop(user);
    let drained = holder.join().unwrap().unwrap();
    assert_eq!(drained.generation(), g);
    assert!(matches!(try_take_segment(&r).unwrap(), Take::StateBusy));
    assert!(try_users_shared(&r).unwrap().is_none());
    drained.reclaim().unwrap();
    assert_eq!(fs::read_dir(r.sock_dir()).unwrap().count(), 0);
    eventually(LIMIT, || {
        matches!(try_take_segment(&r), Ok(Take::Taken { .. }))
    });
    assert_eq!(calls.lock().unwrap().len(), 1);
}

#[test]
fn segment_drain_stopped_abandons_without_reclaim() {
    let s = Scratch::short();
    let r = roots(&s, 0);
    let (g, epoch) = (random_id().unwrap(), random_id().unwrap());
    let part = published(&s, &r, &g, &epoch, 0b1);
    // the user took its lock while the generation was published (no handshake: no peer to name)
    let user = soon(|| try_users_shared(&r).unwrap());
    let users_id = Identity::at(&r.users_lock()).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let st = stop.clone();
    let calls: Arc<Mutex<Vec<Vec<u32>>>> = Arc::default();
    let c = calls.clone();
    let holder = thread::spawn(move || {
        part.drain(
            Instant::now(),
            |pids| c.lock().unwrap().push(pids.to_vec()),
            || st.load(Ordering::SeqCst),
        )
    });
    eventually(LIMIT, || !calls.lock().unwrap().is_empty());
    assert_eq!(*calls.lock().unwrap(), vec![Vec::<u32>::new()]);
    assert!(!exists(&r.ad_path()) && !exists(&r.sock_path(&g)));
    stop.store(true, Ordering::SeqCst);
    assert!(matches!(holder.join().unwrap(), Err(DrainError::Abandoned)));
    // the state lock is free, the user keeps the users lock, nothing is reclaimed
    eventually(LIMIT, || {
        matches!(try_take_segment(&r), Ok(Take::UsersBusy))
    });
    assert_eq!(Identity::at(&r.users_lock()).unwrap(), users_id);
    drop(user);
    eventually(LIMIT, || {
        matches!(try_take_segment(&r), Ok(Take::Taken { .. }))
    });
}

#[test]
fn segment_drain_refuses_a_replaced_users_lock() {
    let s = Scratch::short();
    let r = roots(&s, 0);
    let (g, epoch) = (random_id().unwrap(), random_id().unwrap());
    let part = published(&s, &r, &g, &epoch, 0b1);
    let user = soon(|| try_users_shared(&r).unwrap());
    check_advert(user.as_raw_fd(), &g, &epoch, &r).unwrap();
    fs::rename(r.users_lock(), r.dir().join("users.old")).unwrap();
    fs::write(r.users_lock(), b"").unwrap();
    // the lock held is no longer the one at the name
    let v = check_advert(user.as_raw_fd(), &g, &epoch, &r);
    assert!(matches!(v, Err(SegmentError::Gone(_))), "{v:?}");
    let r2 = part.drain(far(), |_| {}, || true);
    assert!(matches!(r2, Err(DrainError::UsersReplaced)), "{r2:?}");
    // the advertisement stays as the record of the original files; the listener is gone
    assert!(exists(&r.ad_path()) && !exists(&r.sock_path(&g)));
}

/// The check after the probe: a users lock replaced between the probe (on the original file) and the advertisement's
/// check does not validate against the old file.
#[test]
fn segment_a_replacement_after_the_probe_does_not_validate() {
    let s = Scratch::short();
    let r = roots(&s, 0);
    let (g, epoch) = (random_id().unwrap(), random_id().unwrap());
    let _part = published(&s, &r, &g, &epoch, 0b1);
    let user = soon(|| try_users_shared(&r).unwrap());
    probe_users(user.as_raw_fd(), &r).unwrap();
    fs::rename(r.users_lock(), r.dir().join("users.old")).unwrap();
    fs::write(r.users_lock(), b"").unwrap();
    let v = check_against_advert(user.as_raw_fd(), &g, &epoch, &r);
    assert!(matches!(v, Err(SegmentError::Gone(_))), "{v:?}");
}

// ---- the descriptor socket and the users-lock proof ----

#[test]
fn segment_fd_sock_path_sits_beside_the_handshake_socket() {
    let s = Scratch::short();
    let r = roots(&s, 0);
    let g = random_id().unwrap();
    assert_eq!(r.fd_sock_path(&g), r.sock_dir().join(format!("{g}.fd")));
    assert_ne!(r.fd_sock_path(&g), r.sock_path(&g));
    // the room check counts it: the longest descriptor socket path must fit
    let tight = PathBuf::from("/tmp").join("x".repeat(103 - "/tmp/".len() - "/sock/".len() - 35));
    assert!(SegmentRoots::new(0, &tight).is_ok(), "{}", tight.display());
    let over = PathBuf::from("/tmp").join("x".repeat(103 - "/tmp/".len() - "/sock/".len() - 34));
    assert!(SegmentRoots::new(0, &over).is_err());
    // a published generation's sweep takes the descriptor socket too
    let epoch = random_id().unwrap();
    let part = published(&s, &r, &g, &epoch, 0b1);
    drop(UnixListener::bind(r.fd_sock_path(&g)).unwrap());
    drop(part);
    let (state, users) = taken(&r);
    reclaim_stale(&r, &state, &users).unwrap();
    assert!(!exists(&r.fd_sock_path(&g)));
}

#[test]
fn segment_users_proof_needs_the_advertised_file_held_shared() {
    let s = Scratch::short();
    let r = roots(&s, 0);
    let (g, epoch) = (random_id().unwrap(), random_id().unwrap());
    let part = published(&s, &r, &g, &epoch, 0b1);
    let server = serve(part);

    // no lock held by anyone: a fresh description proves nothing, and takes nothing
    let fresh = fs::File::open(r.users_lock()).unwrap();
    assert!(matches!(
        users_proof(fresh.as_raw_fd(), &r, &g, &epoch),
        Err(SegmentError::Gone(_))
    ));
    assert!(
        LeaseFd::try_lock(&r.users_lock(), Mode::Exclusive)
            .unwrap()
            .is_some()
    );

    // another file entirely
    let other = fs::File::create(s.path().join("other.lock")).unwrap();
    assert!(users_proof(other.as_raw_fd(), &r, &g, &epoch).is_err());

    // the real thing: held shared
    let user = soon(|| try_users_shared(&r).unwrap());
    let ad = users_proof(user.as_raw_fd(), &r, &g, &epoch).unwrap();
    assert_eq!(ad.generation, g);
    // another generation or epoch: no
    assert!(users_proof(user.as_raw_fd(), &r, &random_id().unwrap(), &epoch).is_err());
    assert!(users_proof(user.as_raw_fd(), &r, &g, &random_id().unwrap()).is_err());
    // a lock held by someone else and shared by a fresh description: the proof takes it for real (a holder that
    // accepts it then waits for it at the drain)
    let fresh2 = fs::File::open(r.users_lock()).unwrap();
    users_proof(fresh2.as_raw_fd(), &r, &g, &epoch).unwrap();
    drop(user);
    assert!(
        LeaseFd::try_lock(&r.users_lock(), Mode::Exclusive)
            .unwrap()
            .is_none(),
        "the fresh description holds the lock"
    );
    drop(fresh2);
    assert!(
        LeaseFd::try_lock(&r.users_lock(), Mode::Exclusive)
            .unwrap()
            .is_some()
    );

    // a replaced lock file: the descriptor is of the old file
    let user = soon(|| try_users_shared(&r).unwrap());
    fs::rename(r.users_lock(), r.dir().join("users.old")).unwrap();
    fs::write(r.users_lock(), b"").unwrap();
    assert!(users_proof(user.as_raw_fd(), &r, &g, &epoch).is_err());
    drop(user);
    drop(server.end());
}

#[test]
fn segment_users_proof_fails_while_the_holder_is_exclusive_and_after_the_advert_goes() {
    let s = Scratch::short();
    let r = roots(&s, 0);
    let (g, epoch) = (random_id().unwrap(), random_id().unwrap());
    let server = serve(published(&s, &r, &g, &epoch, 0b1));
    let user = soon(|| try_users_shared(&r).unwrap());
    users_proof(user.as_raw_fd(), &r, &g, &epoch).unwrap();
    assert_eq!(request_release(&r, &g).unwrap(), ReleaseOutcome::Requested);
    let (part, _) = server.join();
    // the advertisement is gone: a release in progress hands out nothing
    assert!(users_proof(user.as_raw_fd(), &r, &g, &epoch).is_err());
    drop(user);
    let drained = part.drain(far(), |_| {}, || false).unwrap();
    // held exclusively by the draining holder: a fresh description fails
    let fresh = fs::File::open(r.users_lock()).unwrap();
    assert!(users_proof(fresh.as_raw_fd(), &r, &g, &epoch).is_err());
    drained.reclaim().unwrap();
}

// ---- holding the users lock is not attachment ----

#[test]
fn segment_a_fresh_users_descriptor_never_validates_after_the_drain() {
    let s = Scratch::short();
    let r = roots(&s, 0);
    let (g, epoch) = (random_id().unwrap(), random_id().unwrap());
    let server = serve(published(&s, &r, &g, &epoch, 0b1));
    let fresh = fs::File::open(r.users_lock()).unwrap();
    assert_eq!(request_release(&r, &g).unwrap(), ReleaseOutcome::Requested);
    let (part, _) = server.join();
    let drained = part.drain(far(), |_| {}, || false).unwrap();
    // the holder keeps the users lock exclusively: the probe fails and takes nothing
    let v = validate_attached(fresh.as_raw_fd(), &g, &epoch, &r, Peer::Attach);
    assert!(matches!(v, Err(SegmentError::Gone(_))), "{v:?}");
    drained.reclaim().unwrap();
    // another description holds it shared now: the fresh one gets it shared too, and is still not attached
    let other = soon(|| try_users_shared(&r).unwrap());
    let v = validate_attached(fresh.as_raw_fd(), &g, &epoch, &r, Peer::Attach);
    assert!(matches!(v, Err(SegmentError::Gone(_))), "{v:?}");
    drop(other);
    assert!(
        LeaseFd::try_lock(&r.users_lock(), Mode::Exclusive)
            .unwrap()
            .is_none()
    );
    drop(fresh);
    // a later generation validates for itself only
    let g2 = random_id().unwrap();
    let server = serve(published(&s, &r, &g2, &epoch, 0b1));
    let user = soon(|| try_users_shared(&r).unwrap());
    assert!(validate_attached(user.as_raw_fd(), &g, &epoch, &r, Peer::Attach).is_err());
    validate_attached(user.as_raw_fd(), &g2, &epoch, &r, Peer::Attach).unwrap();
    drop(user);
    drop(server.end());
}

// ---- Every interleaving of an attacher and a draining holder ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Actor {
    /// The attacher's next step.
    A,
    /// The holder's next step.
    H,
}

/// Every order of `a` attacher steps and `h` holder steps.
fn interleavings(a: usize, h: usize) -> Vec<Vec<Actor>> {
    if a == 0 || h == 0 {
        return vec![[vec![Actor::A; a], vec![Actor::H; h]].concat()];
    }
    let mut out = Vec::new();
    for (first, a2, h2) in [(Actor::A, a - 1, h), (Actor::H, a, h - 1)] {
        for rest in interleavings(a2, h2) {
            out.push([vec![first], rest].concat());
        }
    }
    out
}

/// A holder serving until a release, then draining; it stops after each step (the advertisement removed, the
/// listener closed, a busy try of the users lock) until permitted.
struct Drainer {
    events: Receiver<String>,
    permit: Sender<()>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<Result<Drained, DrainError>>>,
}

fn drainer(part: ResidentPart) -> Drainer {
    let (ev, events) = mpsc::channel();
    let (permit, permits) = mpsc::channel::<()>();
    let stop = Arc::new(AtomicBool::new(false));
    let st = stop.clone();
    let mut part = part.with_hook(move |s| match s {
        "AdRemoved" | "ListenerClosed" | "UsersBusy" => {
            let _ = ev.send(s.to_string());
            permits.recv_timeout(LIMIT).expect("a permit");
        }
        "Drained" => {
            let _ = ev.send(s.to_string());
        }
        _ => {}
    });
    let thread = thread::spawn(move || {
        assert_eq!(part.serve(far(), || false).unwrap(), ServeEnd::Released);
        part.drain(far(), |_| {}, || st.load(Ordering::SeqCst))
    });
    Drainer {
        events,
        permit,
        stop,
        thread: Some(thread),
    }
}

impl Drainer {
    fn next(&self) -> String {
        self.events.recv_timeout(LIMIT).unwrap()
    }
}

/// An attachment to both hosts, in `order`, three steps per host: the users lock shared, the advertisement
/// checked, the handshake. A failed step lets every lock go and ends it.
struct Attacher<'a> {
    roots: &'a [SegmentRoots; 2],
    order: [usize; 2],
    g: &'a str,
    epoch: &'a str,
    held: Vec<LeaseFd>,
    next: usize,
    failed: bool,
    /// A handshake that waits for the holder's next step.
    pending: Option<JoinHandle<Result<(), SegmentError>>>,
}

impl Attacher<'_> {
    /// The next step; `waits(host)`: a handshake with `host` cannot end before the holder's next step.
    fn step(&mut self, waits: impl Fn(usize) -> bool) {
        let i = self.next;
        self.next += 1;
        if self.failed {
            return;
        }
        let host = self.order[i / 3];
        let r = &self.roots[host];
        let ok = match i % 3 {
            0 => try_users_shared(r)
                .unwrap()
                .map(|fd| self.held.push(fd))
                .is_some(),
            1 => check_advert(self.held.last().unwrap().as_raw_fd(), self.g, self.epoch, r).is_ok(),
            _ if waits(host) => {
                let (r, g, epoch) = (r.clone(), self.g.to_owned(), self.epoch.to_owned());
                self.pending = Some(thread::spawn(move || {
                    handshake(&r, &g, &epoch, Peer::Attach)
                }));
                true
            }
            _ => handshake(r, self.g, self.epoch, Peer::Attach).is_ok(),
        };
        if !ok {
            self.fail();
        }
    }

    fn fail(&mut self) {
        self.failed = true;
        self.held.clear();
    }

    fn resolve(&mut self) {
        if let Some(p) = self.pending.take()
            && p.join().unwrap().is_err()
        {
            self.fail();
        }
    }

    fn attached(&self) -> bool {
        !self.failed && self.next == 6 && self.pending.is_none()
    }
}

/// One interleaving: host `d`'s holder drains, the other host's serves on. The holder's steps: the advertisement
/// removed, the listener closed, a try of the users lock, then a reclaim when drained (else another try). Returns
/// (attached, drained).
fn interleaving(seq: &[Actor], order: [usize; 2], d: usize) -> (bool, bool) {
    let s = Scratch::short();
    let r = [roots(&s, 0), roots(&s, 1)];
    let (g, epoch) = (random_id().unwrap(), random_id().unwrap());
    let mut parts = [0, 1].map(|h| Some(published(&s, &r[h], &g, &epoch, 0b11)));
    let mut holder = drainer(parts[d].take().unwrap());
    let server = serve(parts[1 - d].take().unwrap());
    let mut att = Attacher {
        roots: &r,
        order,
        g: &g,
        epoch: &epoch,
        held: Vec::new(),
        next: 0,
        failed: false,
        pending: None,
    };
    let (mut h, mut deferred, mut release, mut drained) = (0, 0, None, false);
    for &actor in seq {
        match actor {
            Actor::A if att.pending.is_some() => deferred += 1,
            Actor::A => att.step(|host| host == d && h == 1),
            Actor::H => {
                match h {
                    0 => {
                        // the release's answer comes only after the holder's steps the test permits, so this
                        // client waits longer than a handshake does
                        let (sock, g) = (r[d].sock_path(&g), g.clone());
                        release = Some(thread::spawn(move || {
                            let mut c = UnixStream::connect(sock).unwrap();
                            c.set_read_timeout(Some(LIMIT)).unwrap();
                            write_frame(&mut c, &Ask::Release { generation: g }).unwrap();
                            read_frame::<Answer>(&mut c).unwrap()
                        }));
                        assert_eq!(holder.next(), "AdRemoved");
                    }
                    1 => {
                        holder.permit.send(()).unwrap();
                        assert_eq!(holder.next(), "ListenerClosed");
                        // a handshake that connected before the listener closed fails, at the latest when its
                        // read times out: closing a listener does not always reset a connection queued meanwhile
                        att.resolve();
                        for _ in 0..deferred {
                            att.step(|_| false);
                        }
                        deferred = 0;
                    }
                    _ if drained => {
                        let done = holder.thread.take().unwrap().join().unwrap().unwrap();
                        done.reclaim().unwrap();
                    }
                    _ => {
                        holder.permit.send(()).unwrap();
                        let e = holder.next();
                        assert!(e == "Drained" || e == "UsersBusy", "{e}");
                        drained = e == "Drained";
                    }
                }
                h += 1;
            }
        }
    }
    let attached = att.attached();
    assert_eq!(h, 4);
    assert!(
        !(attached && drained),
        "attached and drained: {seq:?}, order {order:?}, draining host {d}"
    );
    drop(att);
    holder.stop.store(true, Ordering::SeqCst);
    if let Some(t) = holder.thread.take() {
        if !drained {
            holder.permit.send(()).unwrap();
        }
        match t.join().unwrap() {
            Ok(done) => done.reclaim().unwrap(),
            Err(e) => assert!(matches!(e, DrainError::Abandoned), "{e:?}"),
        }
    }
    let asked = release.unwrap().join().unwrap();
    assert_eq!(
        asked,
        Answer::Releasing {
            generation: g.clone()
        }
    );
    // a release wakes the other host's serve loop at once
    let other = request_release(&r[1 - d], &g).unwrap();
    assert_eq!(other, ReleaseOutcome::Requested);
    drop(server.join());
    (attached, drained)
}

fn interleaving_shard((d, shard): (usize, usize)) {
    let seqs = interleavings(6, 4);
    assert_eq!(seqs.len(), 210);
    for order in [[0, 1], [1, 0]] {
        for (i, seq) in seqs.iter().enumerate().skip(shard).step_by(14) {
            let outcome = interleaving(seq, order, d);
            // The first and last schedules exercise opposite outcomes (all attach steps first, or all drain
            // steps first). Keep the reachability check even though schedules run in separate test processes.
            if i == 0 {
                assert_eq!(outcome, (true, false));
            } else if i == seqs.len() - 1 {
                assert_eq!(outcome, (false, true));
            }
        }
    }
}

macro_rules! shards {
    ($case:ident; $($name:ident = $part:expr),+ $(,)?) => {
        $(#[test]
        fn $name() {
            $case($part);
        })+
    };
}

shards!(interleaving_shard;
    segment_never_attached_and_drained_host_0_1 = (0, 0),
    segment_never_attached_and_drained_host_0_2 = (0, 1),
    segment_never_attached_and_drained_host_0_3 = (0, 2),
    segment_never_attached_and_drained_host_0_4 = (0, 3),
    segment_never_attached_and_drained_host_0_5 = (0, 4),
    segment_never_attached_and_drained_host_0_6 = (0, 5),
    segment_never_attached_and_drained_host_0_7 = (0, 6),
    segment_never_attached_and_drained_host_0_8 = (0, 7),
    segment_never_attached_and_drained_host_0_9 = (0, 8),
    segment_never_attached_and_drained_host_0_10 = (0, 9),
    segment_never_attached_and_drained_host_0_11 = (0, 10),
    segment_never_attached_and_drained_host_0_12 = (0, 11),
    segment_never_attached_and_drained_host_0_13 = (0, 12),
    segment_never_attached_and_drained_host_0_14 = (0, 13),
);

shards!(interleaving_shard;
    segment_never_attached_and_drained_host_1_1 = (1, 0),
    segment_never_attached_and_drained_host_1_2 = (1, 1),
    segment_never_attached_and_drained_host_1_3 = (1, 2),
    segment_never_attached_and_drained_host_1_4 = (1, 3),
    segment_never_attached_and_drained_host_1_5 = (1, 4),
    segment_never_attached_and_drained_host_1_6 = (1, 5),
    segment_never_attached_and_drained_host_1_7 = (1, 6),
    segment_never_attached_and_drained_host_1_8 = (1, 7),
    segment_never_attached_and_drained_host_1_9 = (1, 8),
    segment_never_attached_and_drained_host_1_10 = (1, 9),
    segment_never_attached_and_drained_host_1_11 = (1, 10),
    segment_never_attached_and_drained_host_1_12 = (1, 11),
    segment_never_attached_and_drained_host_1_13 = (1, 12),
    segment_never_attached_and_drained_host_1_14 = (1, 13),
);

/// The epoch end's fence of a segment directory with a stale advertisement (its holder gone, both locks free). One
/// published in the boot measured now must name the lock files exactly; one published in another boot (its holder
/// and users died with that boot) only by inode, since a reboot may renumber the device. An advertisement the normal
/// reader refuses (the older format, garbage, or parseable but malformed: another host, no hosts or not this one,
/// bad ids or key, a boot not as the kernel gives it, too long) fails closed, even of another boot. A refusal sweeps
/// nothing.
#[test]
fn segment_fence_compares_devices_only_within_the_publishers_boot() {
    let now = crate::BootId::current().unwrap();
    let other = crate::BootId::parse("AAAAAAAA-2222-3333-4444-555555555555").unwrap();
    assert_ne!(now, other);
    let s = Scratch::short();
    let r = roots(&s, 0);
    let (state, users) = taken(&r);
    let (state_id, users_id) = (state.identity().unwrap(), users.identity().unwrap());
    drop((state, users));
    assert!(r.sock_dir().is_dir());
    let ad = |boot: &crate::BootId, dev: u64, ino_delta: u64| -> Vec<u8> {
        Advert {
            version: 2,
            generation: random_id().unwrap(),
            epoch: random_id().unwrap(),
            host: 0,
            hosts: 0b1,
            key: KEY.into(),
            state_dev: dev,
            state_ino: state_id.ino + ino_delta,
            users_dev: dev,
            users_ino: users_id.ino,
            boot: boot.as_str().into(),
            since: 1,
        }
        .encode()
    };
    let old_format = {
        let mut v: serde_json::Value = serde_json::from_slice(&ad(&other, 1, 0)).unwrap();
        v.as_object_mut().unwrap().remove("boot");
        v["version"] = 1.into();
        serde_json::to_vec(&v).unwrap()
    };
    // an advertisement of another boot that would be swept, with one field made malformed
    let edit = |f: &dyn Fn(&mut serde_json::Value)| {
        let mut v: serde_json::Value =
            serde_json::from_slice(&ad(&other, state_id.dev + 1, 0)).unwrap();
        f(&mut v);
        serde_json::to_vec(&v).unwrap()
    };
    let renumbered = state_id.dev + 1;
    for (what, bytes, swept) in [
        ("this boot, exact", ad(&now, state_id.dev, 0), true),
        ("this boot, another device", ad(&now, renumbered, 0), false),
        ("this boot, another inode", ad(&now, state_id.dev, 1), false),
        (
            "another boot, another device",
            ad(&other, renumbered, 0),
            true,
        ),
        (
            "another boot, another inode",
            ad(&other, renumbered, 1),
            false,
        ),
        ("the older format", old_format, false),
        ("garbage", b"{".to_vec(), false),
        ("another host's", edit(&|v| v["host"] = 1.into()), false),
        ("no hosts", edit(&|v| v["hosts"] = 0.into()), false),
        (
            "not covering its host",
            edit(&|v| v["hosts"] = 0b10.into()),
            false,
        ),
        (
            "a bad generation",
            edit(&|v| v["generation"] = "xyz".into()),
            false,
        ),
        (
            "a bad epoch",
            edit(&|v| v["epoch"] = "E".repeat(32).into()),
            false,
        ),
        ("a bad key", edit(&|v| v["key"] = "ab".into()), false),
        (
            "a boot not as the kernel gives it",
            edit(&|v| v["boot"] = other.as_str().to_lowercase().into()),
            false,
        ),
        (
            "a malformed boot",
            edit(&|v| v["boot"] = "boot".into()),
            false,
        ),
        (
            "too long",
            {
                let mut long = ad(&other, renumbered, 0);
                long.splice(1..1, vec![b' '; 4096]);
                long
            },
            false,
        ),
    ] {
        fs::write(r.ad_path(), &bytes).unwrap();
        let sock = r.sock_path(&random_id().unwrap());
        fs::write(&sock, "").unwrap();
        let got = fence_dir(r.dir(), 0, &now);
        assert_eq!(got.is_ok(), swept, "{what}: {got:?}");
        if swept {
            assert!(got.unwrap().is_some());
            assert!(!exists(&r.ad_path()) && !exists(&sock), "{what}");
        } else {
            assert_eq!(fs::read(r.ad_path()).unwrap(), bytes, "{what}");
            assert!(exists(&sock), "{what}: swept");
            fs::remove_file(&sock).unwrap();
        }
    }
}
