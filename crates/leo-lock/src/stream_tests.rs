//! [`PipeStream`] over real child processes and pipes: a frame round trip, the end of the stream at a frame
//! boundary and inside a frame, a read timeout that consumes nothing, and a real anchor serving over pipes (its
//! identity asked, and its end when the broker's end closes).

use std::fs;
use std::os::fd::{FromRawFd, OwnedFd};
use std::process::Command;
use std::time::Duration;

use crate::anchor::{AnchorRoots, serve};
use crate::broker::AnchorLink;
use crate::stream::PipeStream;
use crate::testutil::Scratch;
use crate::wire::{ByteStream, FrameError, Reply, read_frame, write_frame};

/// A pipe: (read end, write end).
fn pipe() -> (OwnedFd, OwnedFd) {
    let mut fds = [0; 2];
    // SAFETY: pipe fills two descriptors, owned below.
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
    // SAFETY: fresh descriptors nobody else owns.
    unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) }
}

fn sh(script: &str) -> Command {
    let mut c = Command::new("/bin/sh");
    c.args(["-c", script]);
    c
}

#[test]
fn a_frame_goes_through_a_child_and_back() {
    let (mut s, mut child) = PipeStream::spawn(&mut Command::new("cat")).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    write_frame(&mut s, &Reply::Ready).unwrap();
    let r: Reply = read_frame(&mut s).unwrap();
    assert_eq!(r, Reply::Ready);
    drop(s);
    assert!(child.wait().unwrap().success());
}

#[test]
fn the_end_of_the_stream_is_eof_at_a_boundary_and_bad_inside_a_frame() {
    let (mut s, mut child) = PipeStream::spawn(&mut sh("exit 0")).unwrap();
    child.wait().unwrap();
    assert!(matches!(read_frame::<Reply>(&mut s), Err(FrameError::Eof)));
    // a write to a peer that is gone fails, it does not kill the process
    assert!(write_frame(&mut s, &Reply::Ready).is_err());
    let (mut s, mut child) = PipeStream::spawn(&mut sh(r"printf '\000\000\000\020ab'")).unwrap();
    child.wait().unwrap();
    assert!(matches!(
        read_frame::<Reply>(&mut s),
        Err(FrameError::Bad(_))
    ));
}

#[test]
fn a_read_timeout_consumes_nothing() {
    let (mut s, mut child) =
        PipeStream::spawn(&mut sh("read x; printf '%s' \"$x\" >&2; cat")).unwrap();
    s.set_read_timeout(Some(Duration::from_millis(50))).unwrap();
    assert!(matches!(
        read_frame::<Reply>(&mut s),
        Err(FrameError::Timeout)
    ));
    std::io::Write::write_all(&mut s, b"go\n").unwrap();
    write_frame(&mut s, &Reply::Dropped).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    assert_eq!(read_frame::<Reply>(&mut s).unwrap(), Reply::Dropped);
    drop(s);
    child.wait().unwrap();
}

#[test]
fn a_real_anchor_serves_over_pipes() {
    let s = Scratch::short();
    fs::create_dir(s.path().join("lease")).unwrap();
    let roots = AnchorRoots::new(1, &s.path().join("lease"), &s.path().join("gpu.lock")).unwrap();
    let spawn = |roots: AnchorRoots| {
        let (to_anchor_r, to_anchor_w) = pipe();
        let (to_broker_r, to_broker_w) = pipe();
        let t = std::thread::spawn(move || {
            let mut link = PipeStream::new(to_anchor_r, to_broker_w);
            serve(&roots, &mut link)
        });
        (PipeStream::new(to_broker_r, to_anchor_w), t)
    };
    // identified over the pipes: the same identity the roots measure
    let (broker, t) = spawn(roots.clone());
    let got = AnchorLink::new(1, Box::new(broker)).identify().unwrap();
    assert_eq!(got, roots.identify().unwrap());
    t.join().unwrap().unwrap();
    // the broker's end closing is the end of the link: the anchor returns, holding nothing
    let (broker, t) = spawn(roots.clone());
    drop(broker);
    t.join().unwrap().unwrap();
}
