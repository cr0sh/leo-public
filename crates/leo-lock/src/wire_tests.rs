//! The remote protocol's framing and data: round trips, every way a frame is refused, the capability's form, the
//! remote record, and that the broker's transport cannot carry a descriptor.

use std::io::{Cursor, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

use crate::authority::{LockMode, LockRec, LockRole};
use crate::scope::Shm;
use crate::testutil::fake_anchor;
use crate::wire::{
    Capability, ClaimMsg, ClaimReply, FrameError, MAX_FRAME, Refusal, RemoteRecord, Reply, Request,
    read_frame, readable, write_frame,
};

fn id(n: u32) -> String {
    format!("{n:032x}")
}

fn frame(body: &str) -> Vec<u8> {
    let mut out = (body.len() as u32).to_be_bytes().to_vec();
    out.extend_from_slice(body.as_bytes());
    out
}

fn read_bytes<T: serde::de::DeserializeOwned>(bytes: Vec<u8>) -> Result<T, FrameError> {
    read_frame(&mut Cursor::new(bytes))
}

/// Every message survives a frame, and frames follow one another exactly.
#[test]
fn frames_round_trip() {
    let requests = vec![
        Request::Hello {
            lease: id(1),
            epoch: id(2),
            host: 0,
            hosts: 3,
            timed: "exclusive".into(),
            shm: Shm::None,
            generation: None,
            key: None,
            anchor: fake_anchor(0),
        },
        Request::Hello {
            lease: id(1),
            epoch: id(2),
            host: 0,
            hosts: 3,
            timed: "exclusive".into(),
            shm: Shm::Fill,
            generation: Some(id(4)),
            key: Some("b".repeat(64)),
            anchor: fake_anchor(0),
        },
        Request::Try,
        Request::Drop,
        Request::Grant,
        Request::Offer {
            token_id: 7,
            token_sha256: "a".repeat(64),
            claim_ms: 500,
        },
        Request::Cancel { token_id: 7 },
        Request::Done,
        Request::TrySegment,
        Request::DropSegment,
        Request::CommitSegment,
        Request::ReleaseSegment {
            host: 1,
            generation: id(4),
        },
        Request::Fence {
            host: 1,
            anchor: fake_anchor(1),
            wait_ms: 9,
        },
        Request::Identify { host: 1 },
        Request::Release,
    ];
    let mut buf = Vec::new();
    for r in &requests {
        write_frame(&mut buf, r).unwrap();
    }
    let mut cur = Cursor::new(buf);
    for r in &requests {
        assert_eq!(&read_frame::<Request>(&mut cur).unwrap(), r);
    }
    assert!(matches!(
        read_frame::<Request>(&mut cur),
        Err(FrameError::Eof)
    ));
    let replies = vec![
        Reply::Refused {
            reason: Refusal::WrongHost,
        },
        Reply::Busy {
            what: "gpu 0".into(),
        },
        Reply::Acked { token_id: 3 },
        Reply::FenceBusy { what: "x".into() },
        Reply::Gone { what: "x".into() },
        Reply::SegmentTaken,
        Reply::Resident {
            generation: id(4),
            key: "b".repeat(64),
        },
        Reply::Committed,
        Reply::ReleaseRequested,
        Reply::NotResident,
        Reply::Refused {
            reason: Refusal::SegmentGone,
        },
        Reply::Identity {
            anchor: fake_anchor(1),
        },
        Reply::Refused {
            reason: Refusal::WrongAnchor,
        },
    ];
    for r in &replies {
        let mut buf = Vec::new();
        write_frame(&mut buf, r).unwrap();
        assert_eq!(&read_bytes::<Reply>(buf).unwrap(), r);
    }
    let mut buf = Vec::new();
    write_frame(&mut buf, &ClaimMsg::Ack).unwrap();
    write_frame(&mut buf, &ClaimReply::Go).unwrap();
    let mut cur = Cursor::new(buf);
    assert_eq!(read_frame::<ClaimMsg>(&mut cur).unwrap(), ClaimMsg::Ack);
    assert_eq!(read_frame::<ClaimReply>(&mut cur).unwrap(), ClaimReply::Go);
    for shm in [Shm::None, Shm::Attach, Shm::Fill] {
        let mut buf = Vec::new();
        write_frame(&mut buf, &ClaimReply::Handoff { shm }).unwrap();
        assert_eq!(
            read_bytes::<ClaimReply>(buf).unwrap(),
            ClaimReply::Handoff { shm }
        );
    }
    // a lease without a segment says nothing of it: its frames are as before
    let mut buf = Vec::new();
    write_frame(&mut buf, &requests[0]).unwrap();
    let text = String::from_utf8(buf[4..].to_vec()).unwrap();
    assert!(
        !text.contains("shm") && !text.contains("generation"),
        "{text}"
    );
    // an unknown segment mode is a bad frame
    let both = text.replacen(
        r#""timed":"exclusive""#,
        r#""timed":"exclusive","shm":"both""#,
        1,
    );
    assert!(matches!(
        read_bytes::<Request>(frame(&both)),
        Err(FrameError::Bad(_))
    ));
    // a Hello or Fence without the anchor's identity (an older broker) is a bad frame, so is one with an unknown
    // identity field
    let Some(start) = text.find(r#","anchor":"#) else {
        panic!("{text}")
    };
    let unbound = format!("{}}}}}}}", &text[..start]);
    assert!(matches!(
        read_bytes::<Request>(frame(&unbound)),
        Err(FrameError::Bad(_))
    ));
    let extra = text.replacen(r#""host":0,"boot""#, r#""host":0,"x":1,"boot""#, 1);
    assert_ne!(extra, text);
    assert!(matches!(
        read_bytes::<Request>(frame(&extra)),
        Err(FrameError::Bad(_))
    ));
    let old_fence = frame(r#"{"v":2,"m":{"fence":{"host":1,"wait_ms":9}}}"#);
    assert!(matches!(
        read_bytes::<Request>(old_fence),
        Err(FrameError::Bad(_))
    ));
}

/// An oversize length, a stream ending inside a frame, bad JSON, an unknown field, another version or a message of
/// the other direction are refused; nothing longer than the limit is written.
#[test]
fn bad_frames_are_refused() {
    let bad = |bytes: Vec<u8>| {
        let r = read_bytes::<Request>(bytes);
        assert!(matches!(r, Err(FrameError::Bad(_))), "{r:?}");
    };
    bad(((MAX_FRAME + 1) as u32).to_be_bytes().to_vec());
    bad(vec![0, 0]);
    let mut cut = frame(r#"{"v":2,"m":"try"}"#);
    cut.pop();
    bad(cut);
    bad(frame("{"));
    bad(frame(r#"{"v":2,"m":"try","x":1}"#));
    bad(frame(r#"{"v":2,"m":{"cancel":{"token_id":1,"x":2}}}"#));
    bad(frame(r#"{"v":1,"m":"try"}"#));
    bad(frame(r#"{"v":2,"m":"taken"}"#));
    assert_eq!(
        read_bytes::<Request>(frame(r#"{"v":2,"m":"try"}"#)).unwrap(),
        Request::Try
    );
    let long = Reply::Busy {
        what: "x".repeat(MAX_FRAME),
    };
    assert!(write_frame(&mut Vec::new(), &long).is_err());
}

/// A read timeout before the first byte consumes nothing and is told apart from a stall inside a frame.
#[test]
fn timeouts_at_a_boundary_and_inside_a_frame() {
    let (mut a, mut b) = UnixStream::pair().unwrap();
    b.set_read_timeout(Some(Duration::from_millis(30))).unwrap();
    assert!(matches!(
        read_frame::<Request>(&mut b),
        Err(FrameError::Timeout)
    ));
    a.write_all(&frame(r#"{"v":2,"m":"try"}"#)[..3]).unwrap();
    assert!(matches!(
        read_frame::<Request>(&mut b),
        Err(FrameError::Bad(_))
    ));
    assert!(!readable(b.try_clone().unwrap().as_raw(), Instant::now()).unwrap());
    drop(a);
    assert!(matches!(
        read_frame::<Request>(&mut b),
        Err(FrameError::Eof)
    ));
}

trait Raw {
    fn as_raw(&self) -> std::os::fd::RawFd;
}

impl Raw for UnixStream {
    fn as_raw(&self) -> std::os::fd::RawFd {
        std::os::fd::AsRawFd::as_raw_fd(self)
    }
}

/// A descriptor sent on a TCP stream never arrives (the kernel refuses it or drops it): the broker's transport can
/// carry none.
#[test]
fn a_tcp_stream_cannot_carry_descriptors() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server, _) = listener.accept().unwrap();
    let sender = UnixStream::from(OwnedFd::from(client));
    let receiver = UnixStream::from(OwnedFd::from(server));
    receiver
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let file = std::fs::File::open("/dev/null").unwrap();
    let sent = crate::lease_fd::send_fds(&sender, &[std::os::fd::AsRawFd::as_raw_fd(&file)], b'L');
    if sent.is_ok() {
        // the payload byte arrives alone
        let got = crate::lease_fd::recv_leases(&receiver, &[crate::Mode::Exclusive]);
        let e = got.expect_err("a descriptor went over TCP");
        assert!(e.to_string().contains("number of descriptors"), "{e}");
    }
}

fn cap() -> Capability {
    Capability {
        lease: id(1),
        epoch: id(2),
        host: 0,
        token: "0123456789abcdef".repeat(4),
    }
}

/// The capability is one JSON line; malformed ones are refused; its debug form hides the token.
#[test]
fn capabilities_parse_and_hide_their_token() {
    let c = cap();
    let line = c.to_line();
    assert!(line.ends_with('\n') && !line[..line.len() - 1].contains('\n'));
    assert_eq!(Capability::parse(&line).unwrap(), c);
    assert!(!format!("{c:?}").contains(&c.token));
    for bad in [
        Capability {
            token: "ab".into(),
            ..cap()
        },
        Capability {
            lease: "../x".into(),
            ..cap()
        },
        Capability { host: 32, ..cap() },
    ] {
        assert!(Capability::parse(&bad.to_line()).is_err());
    }
    let extra = line.replacen('{', "{\"x\":1,", 1);
    assert!(Capability::parse(&extra).is_err());
}

fn record() -> RemoteRecord {
    let lock = |role, host, mode| LockRec {
        role,
        host,
        path: "/p".into(),
        dev: 1,
        ino: 2,
        mode,
    };
    RemoteRecord {
        version: 1,
        lease: id(1),
        epoch: id(2),
        host: 0,
        hosts: 0b11,
        timed: "none".into(),
        record_dev: 1,
        record_ino: 3,
        locks: vec![
            lock(LockRole::Lease, None, LockMode::Shared),
            lock(LockRole::Gpu, Some(0), LockMode::Exclusive),
        ],
        shm: Shm::None,
        generation: None,
        key: None,
        users: None,
    }
}

/// The remote record round trips and binds lease, epoch, host and scope.
#[test]
fn remote_records_round_trip_and_refuse_damage() {
    let rec = record();
    assert_eq!(RemoteRecord::decode(&rec.encode()).unwrap(), rec);
    // the frames went to version 2 with the anchor identity; the record an anchor keeps did not change
    assert_eq!((crate::wire::VERSION, crate::wire::RECORD_VERSION), (2, 1));
    let v: serde_json::Value = serde_json::from_slice(&rec.encode()).unwrap();
    assert_eq!(v["version"], 1);
    let refused = |f: &dyn Fn(&mut RemoteRecord)| {
        let mut bad = record();
        f(&mut bad);
        assert!(RemoteRecord::decode(&bad.encode()).is_err(), "{bad:?}");
    };
    refused(&|r| r.version = 2);
    refused(&|r| r.lease = "x".into());
    refused(&|r| r.hosts = 0b10);
    refused(&|r| r.timed = "both".into());
    refused(&|r| r.locks[1].host = Some(1));
    refused(&|r| r.locks.reverse());
    refused(&|r| r.locks[0].mode = LockMode::Exclusive);
    let text = String::from_utf8(rec.encode()).unwrap();
    assert!(RemoteRecord::decode(text.replacen('{', "{\"x\":1,", 1).as_bytes()).is_err());
    // a record without a segment says nothing of one
    assert!(!text.contains("shm") && !text.contains("generation"));
}

/// A segment record names its mode, generation and lock; a fill's also its key and the users lock it proved free.
#[test]
fn remote_segment_records_match_their_mode() {
    let lock = |role, mode| LockRec {
        role,
        host: Some(0),
        path: "/s".into(),
        dev: 1,
        ino: 4,
        mode,
    };
    let attach = || {
        let mut r = record();
        r.shm = Shm::Attach;
        r.generation = Some(id(4));
        r.locks.push(lock(LockRole::ShmUsers, LockMode::Shared));
        r
    };
    let fill = || {
        let mut r = record();
        r.shm = Shm::Fill;
        r.timed = "exclusive".into();
        r.generation = Some(id(4));
        r.key = Some("b".repeat(64));
        r.users = Some((1, 5));
        r.locks.push(lock(LockRole::ShmState, LockMode::Exclusive));
        r
    };
    for good in [attach(), fill()] {
        assert_eq!(RemoteRecord::decode(&good.encode()).unwrap(), good);
    }
    let refused = |r: RemoteRecord| assert!(RemoteRecord::decode(&r.encode()).is_err(), "{r:?}");
    let mut r = attach();
    r.generation = None;
    refused(r);
    let mut r = attach();
    r.locks.pop();
    refused(r);
    let mut r = attach();
    r.locks[2].mode = LockMode::Exclusive;
    refused(r);
    let mut r = attach();
    r.key = Some("b".repeat(64));
    refused(r);
    let mut r = fill();
    r.users = None;
    refused(r);
    let mut r = fill();
    r.timed = "none".into();
    refused(r);
    let mut r = fill();
    r.locks[2].role = LockRole::ShmUsers;
    refused(r);
    let mut r = record();
    r.generation = Some(id(4));
    refused(r);
}

/// An anchor identity is checked for form, and so that the largest `Hello` and `Fence` carrying it fit a frame: paths
/// with ordinary spaces are fine, control characters are not, and paths whose JSON escapes would overflow a frame are
/// refused though each is within the path limit. One that passes is written whole.
#[test]
fn anchor_identities_fit_their_frames() {
    let with = |f: &dyn Fn(&mut crate::AnchorId)| {
        let mut a = fake_anchor(0);
        f(&mut a);
        a
    };
    assert!(fake_anchor(31).check().is_ok());
    let spaced = with(&|a| a.lease_dir = "/remote host/my lease".into());
    assert!(spaced.check().is_ok());
    for (what, bad) in [
        ("host 32", with(&|a| a.host = 32)),
        (
            "lower-case boot",
            with(&|a| a.boot = a.boot.to_lowercase().replace('5', "a")),
        ),
        ("relative", with(&|a| a.gpu_lock = "gpu.lock".into())),
        (
            "control",
            with(&|a| a.lease_dir = "/remote\t0/lease".into()),
        ),
        (
            "long",
            with(&|a| a.gpu_lock = format!("/{}", "g".repeat(1024))),
        ),
        (
            "escapes",
            with(&|a| {
                a.lease_dir = format!("/{}", "\"".repeat(1023));
                a.gpu_lock = format!("/{}", "\\".repeat(1023));
            }),
        ),
    ] {
        assert!(bad.check().is_err(), "{what}");
    }
    let e = with(&|a| {
        a.lease_dir = format!("/{}", "\"".repeat(1023));
        a.gpu_lock = format!("/{}", "\\".repeat(1023));
    })
    .check()
    .unwrap_err();
    assert!(e.contains("frame"), "{e}");
    // the longest plain paths pass, and the widest Hello with them is written
    let widest = with(&|a| {
        a.lease_dir = format!("/{}", "l".repeat(1023));
        a.gpu_lock = format!("/{}", "g".repeat(1023));
    });
    widest.check().unwrap();
    let hello = Request::Hello {
        lease: id(1),
        epoch: id(2),
        host: 0,
        hosts: u32::MAX,
        timed: "exclusive".into(),
        shm: Shm::Fill,
        generation: Some(id(3)),
        key: Some("f".repeat(64)),
        anchor: widest,
    };
    let mut buf = Vec::new();
    write_frame(&mut buf, &hello).unwrap();
    assert_eq!(read_bytes::<Request>(buf).unwrap(), hello);
}
