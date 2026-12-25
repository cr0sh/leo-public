//! The epoch journal's format, durability steps, serialization and roots, in private scratch directories.

use std::fs;
use std::ops::ControlFlow;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};

use crate::journal::{
    self, Binding, GuardName, HostRec, IdRec, JOURNAL, JournalError, JournalStep, MAX_SIZE, Phase,
    Record, Roots, TopologyRec,
};
use crate::testutil::{Scratch, assert_no_flags, epoch_roots, fake_anchor, lock_soon, tree};
use crate::{BootId, Epoch, EpochError};

const BOOT: &str = "11111111-2222-3333-4444-555555555555";
const GO: ControlFlow<()> = ControlFlow::Continue(());

fn id(n: u32) -> String {
    format!("{n:032x}")
}

fn intent(roots: &Roots) -> Record {
    Record::intent(
        &id(1),
        BOOT,
        Some(1),
        (&"1".repeat(64), &"2".repeat(64)),
        roots,
        b"owner text\n",
        Binding::GuardOnly,
    )
}

/// A topology of `n` hosts, host 0 remote and the rest local, with paths of about `path_len` bytes.
fn topology(n: u32, path_len: usize) -> TopologyRec {
    let pad = "p".repeat(path_len);
    TopologyRec {
        admission_dir: "/s/admission".into(),
        timed_lock: "/s/state/timed.lock".into(),
        lock_host: n - 1,
        hosts: (0..n)
            .map(|h| match h {
                0 => HostRec::Remote(fake_anchor(0)),
                h => HostRec::Local {
                    gpu_lock: format!("/s/state/{pad}/gpu{h}.lock"),
                },
            })
            .collect(),
    }
}

fn managed(roots: &Roots) -> Record {
    let mut rec = planned(roots);
    rec.binding = Binding::Managed(topology(2, 8));
    rec
}

fn planned(roots: &Roots) -> Record {
    let mut rec = intent(roots);
    rec.phase = Phase::Planned;
    rec.seq = 2;
    for (i, g) in rec.guards.iter_mut().enumerate() {
        let i = i as u64;
        g.dir = Some(IdRec {
            dev: 7,
            ino: 10 + i,
        });
        g.owner = Some(IdRec {
            dev: 7,
            ino: 20 + i,
        });
    }
    rec
}

fn write(roots: &Roots, rec: &Record) {
    journal::write(roots.journal_dir(), rec, &mut |_| GO).unwrap();
}

fn journal_path(roots: &Roots) -> PathBuf {
    roots.journal_dir().join(JOURNAL)
}

/// A journal file with a correct header around `body`.
fn framed(body: &[u8]) -> Vec<u8> {
    let mut out = format!(
        "leo-epoch-journal 3 {} {}\n",
        body.len(),
        journal::sha256_hex(body)
    )
    .into_bytes();
    out.extend_from_slice(body);
    out.push(b'\n');
    out
}

fn json(rec: &Record) -> serde_json::Value {
    serde_json::to_value(rec).unwrap()
}

fn framed_json(v: &serde_json::Value) -> Vec<u8> {
    framed(&serde_json::to_vec(v).unwrap())
}

fn temps(roots: &Roots) -> Vec<String> {
    fs::read_dir(roots.journal_dir())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(journal::TEMP_PREFIX))
        .collect()
}

#[test]
fn a_record_round_trips_and_has_the_documented_layout() {
    let s = Scratch::new();
    let roots = epoch_roots(s.path());
    assert!(journal::read(roots.journal_dir()).unwrap().is_none());
    let rec = intent(&roots);
    write(&roots, &rec);
    assert_eq!(
        journal::read(roots.journal_dir()).unwrap(),
        Some(rec.clone())
    );
    let bytes = fs::read(journal_path(&roots)).unwrap();
    assert_eq!(bytes, rec.encode());
    let nl = bytes.iter().position(|b| *b == b'\n').unwrap();
    let header = std::str::from_utf8(&bytes[..nl]).unwrap();
    let body = &bytes[nl + 1..bytes.len() - 1];
    assert_eq!(
        header,
        format!(
            "leo-epoch-journal 3 {} {}",
            body.len(),
            journal::sha256_hex(body)
        )
    );
    assert_eq!(*bytes.last().unwrap(), b'\n');
    let md = fs::metadata(journal_path(&roots)).unwrap();
    assert_eq!(
        std::os::unix::fs::PermissionsExt::mode(&md.permissions()) & 0o777,
        0o600
    );

    let next = planned(&roots);
    write(&roots, &next);
    assert_eq!(journal::read(roots.journal_dir()).unwrap(), Some(next));
    assert!(temps(&roots).is_empty());
    journal::remove(roots.journal_dir(), 2).unwrap();
    assert!(journal::read(roots.journal_dir()).unwrap().is_none());
    // a managed record round trips too, its binding written out whole
    let rec = managed(&roots);
    let mut first = rec.clone();
    first.seq = 1;
    write(&roots, &first);
    assert_eq!(journal::read(roots.journal_dir()).unwrap(), Some(first));
    let text = String::from_utf8(fs::read(journal_path(&roots)).unwrap()).unwrap();
    assert!(
        text.contains(r#""binding":{"managed":{"admission_dir""#),
        "{text}"
    );
    journal::remove(roots.journal_dir(), 1).unwrap();
    write(&roots, &intent(&roots));
    let text = String::from_utf8(fs::read(journal_path(&roots)).unwrap()).unwrap();
    assert!(text.contains(r#""binding":"guard_only""#), "{text}");
    journal::remove(roots.journal_dir(), 1).unwrap();
    assert_no_flags(s.path());
}

#[test]
fn writes_and_removal_check_the_version_on_disk() {
    let s = Scratch::new();
    let roots = epoch_roots(s.path());
    let dir = roots.journal_dir();
    // A later version with no journal, a first version over one, a skipped version, a stale removal.
    let changed = |r: Result<(), JournalError>| {
        assert!(matches!(r, Err(JournalError::Changed(_))), "{r:?}");
    };
    changed(journal::write(dir, &planned(&roots), &mut |_| GO));
    changed(journal::remove(dir, 1));
    write(&roots, &intent(&roots));
    changed(journal::write(dir, &intent(&roots), &mut |_| GO));
    let mut skip = planned(&roots);
    skip.seq = 3;
    changed(journal::write(dir, &skip, &mut |_| GO));
    changed(journal::remove(dir, 2));
    assert_eq!(journal::read(dir).unwrap(), Some(intent(&roots)));
    // A record that does not check is never written.
    let mut bad = planned(&roots);
    bad.guards[1].dir = None;
    assert!(matches!(
        journal::write(dir, &bad, &mut |_| GO),
        Err(JournalError::Corrupt(_))
    ));
    assert_eq!(journal::read(dir).unwrap(), Some(intent(&roots)));
    assert!(temps(&roots).is_empty());
}

/// Every way a journal can be wrong: refused as corrupt, and nothing is changed by reading it.
#[test]
fn every_corrupt_journal_is_refused_and_left_alone() {
    let s = Scratch::new();
    let roots = epoch_roots(s.path());
    let good = planned(&roots).encode();
    let nl = good.iter().position(|b| *b == b'\n').unwrap();
    let body = good[nl + 1..good.len() - 1].to_vec();
    let header = String::from_utf8(good[..nl].to_vec()).unwrap();
    let with_header = |h: &str| {
        let mut v = h.as_bytes().to_vec();
        v.push(b'\n');
        v.extend_from_slice(&body);
        v.push(b'\n');
        v
    };
    let rec = planned(&roots);
    let edited = |f: &dyn Fn(&mut serde_json::Value)| {
        let mut v = json(&rec);
        f(&mut v);
        framed_json(&v)
    };
    let len = body.len();
    let sha = journal::sha256_hex(&body);
    let mut cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", Vec::new()),
        (
            "magic",
            with_header(&header.replacen("leo-epoch-journal", "leo-epoch-journaL", 1)),
        ),
        (
            "version",
            with_header(&format!("leo-epoch-journal 4 {len} {sha}")),
        ),
        (
            "format 1 header",
            with_header(&format!("leo-epoch-journal 1 {len} {sha}")),
        ),
        (
            "short length",
            with_header(&format!("leo-epoch-journal 3 {} {sha}", len - 1)),
        ),
        (
            "long length",
            with_header(&format!("leo-epoch-journal 3 {} {sha}", len + 1)),
        ),
        (
            "leading zero",
            with_header(&format!("leo-epoch-journal 3 0{len} {sha}")),
        ),
        (
            "upper-case digest",
            with_header(&format!("leo-epoch-journal 3 {len} {}", sha.to_uppercase())),
        ),
        ("extra header field", with_header(&format!("{header} x"))),
        ("digest", {
            let mut v = good.clone();
            let i = v.len() - 10;
            v[i] ^= 1;
            v
        }),
        ("truncated", good[..good.len() - 5].to_vec()),
        ("no final newline", good[..good.len() - 1].to_vec()),
        ("trailing bytes", [good.clone(), b"x".to_vec()].concat()),
        ("trailing newline", [good.clone(), b"\n".to_vec()].concat()),
        ("not UTF-8", framed(&[b'{', 0xff, b'}'])),
        ("not JSON", framed(b"seq 2")),
        ("oversize", vec![b' '; MAX_SIZE as usize + 1]),
        (
            "unknown field",
            edited(&|v| {
                v["extra"] = 1.into();
            }),
        ),
        (
            "unknown guard field",
            edited(&|v| {
                v["guards"][0]["extra"] = 1.into();
            }),
        ),
        (
            "missing field",
            edited(&|v| {
                v.as_object_mut().unwrap().remove("owner_len");
            }),
        ),
        (
            "missing binding",
            edited(&|v| {
                v.as_object_mut().unwrap().remove("binding");
            }),
        ),
        (
            "null binding",
            edited(&|v| v["binding"] = serde_json::Value::Null),
        ),
        (
            "unknown binding",
            edited(&|v| v["binding"] = "bound".into()),
        ),
        (
            "managed without topology",
            edited(&|v| v["binding"] = "managed".into()),
        ),
        (
            "managed topology without hosts",
            edited(&|v| {
                let mut t = serde_json::to_value(topology(2, 8)).unwrap();
                t.as_object_mut().unwrap().remove("hosts");
                v["binding"] = serde_json::json!({ "managed": t });
            }),
        ),
        (
            "managed topology with an unknown field",
            edited(&|v| {
                let mut t = serde_json::to_value(topology(2, 8)).unwrap();
                t["extra"] = 1.into();
                v["binding"] = serde_json::json!({ "managed": t });
            }),
        ),
        (
            "managed topology with no hosts",
            edited(&|v| {
                let mut t = topology(2, 8);
                t.hosts.clear();
                v["binding"] = serde_json::json!({ "managed": t });
            }),
        ),
        (
            "managed topology with a remote lock host",
            edited(&|v| {
                let mut t = topology(2, 8);
                t.lock_host = 0;
                v["binding"] = serde_json::json!({ "managed": t });
            }),
        ),
        (
            "managed topology with an anchor at another host",
            edited(&|v| {
                let mut t = topology(3, 8);
                t.hosts[1] = HostRec::Remote(fake_anchor(0));
                v["binding"] = serde_json::json!({ "managed": t });
            }),
        ),
        (
            "managed topology with a malformed anchor",
            edited(&|v| {
                let mut t = topology(2, 8);
                let mut a = fake_anchor(0);
                a.boot = "not-a-uuid".into();
                t.hosts[0] = HostRec::Remote(a);
                v["binding"] = serde_json::json!({ "managed": t });
            }),
        ),
        (
            "managed topology with a relative path",
            edited(&|v| {
                let mut t = topology(2, 8);
                t.admission_dir = "admission".into();
                v["binding"] = serde_json::json!({ "managed": t });
            }),
        ),
        (
            "managed topology with two hosts sharing a lease lock",
            edited(&|v| {
                let mut t = topology(3, 8);
                let mut b = fake_anchor(1);
                b.lease_lock_id = fake_anchor(0).lease_lock_id;
                t.hosts[1] = HostRec::Remote(b);
                v["binding"] = serde_json::json!({ "managed": t });
            }),
        ),
        (
            "managed topology with two hosts sharing a lease directory",
            edited(&|v| {
                let mut t = topology(3, 8);
                let mut b = fake_anchor(1);
                b.lease_dir_id = fake_anchor(0).lease_dir_id;
                t.hosts[1] = HostRec::Remote(b);
                v["binding"] = serde_json::json!({ "managed": t });
            }),
        ),
        (
            "managed topology with a control character in an anchor path",
            edited(&|v| {
                let mut t = topology(2, 8);
                let mut a = fake_anchor(0);
                a.gpu_lock = "/remote0/gpu\n.lock".into();
                t.hosts[0] = HostRec::Remote(a);
                v["binding"] = serde_json::json!({ "managed": t });
            }),
        ),
        ("wrong type", edited(&|v| v["seq"] = "2".into())),
        ("seq 0", edited(&|v| v["seq"] = 0.into())),
        ("phase", edited(&|v| v["phase"] = "published".into())),
        ("bad id", edited(&|v| v["id"] = "ABC".into())),
        ("bad boot", edited(&|v| v["boot"] = "not-a-uuid".into())),
        (
            "no machine",
            edited(&|v| {
                v.as_object_mut().unwrap().remove("machine");
            }),
        ),
        (
            "bad machine",
            edited(&|v| v["machine"] = "A".repeat(64).into()),
        ),
        ("bad volume", edited(&|v| v["volume"] = "ab".into())),
        ("bad digest", edited(&|v| v["owner_sha256"] = "00".into())),
        ("owner length", edited(&|v| v["owner_len"] = 0.into())),
        (
            "relative root",
            edited(&|v| v["roots"]["lock"] = "state/lock".into()),
        ),
        (
            "planned without identities",
            edited(&|v| {
                v["guards"][1]["owner"] = serde_json::Value::Null;
            }),
        ),
        (
            "intent with identities",
            edited(&|v| v["phase"] = "intent".into()),
        ),
        (
            "duplicate guards",
            edited(&|v| v["guards"][0]["name"] = "lock".into()),
        ),
        (
            "guards swapped",
            edited(&|v| {
                let g = v["guards"].as_array_mut().unwrap();
                g.swap(0, 1);
            }),
        ),
        (
            "one guard",
            edited(&|v| {
                v["guards"].as_array_mut().unwrap().pop();
            }),
        ),
        (
            "public name",
            edited(&|v| {
                v["guards"][0]["public"] = v["guards"][1]["public"].clone();
            }),
        ),
        (
            "private path of the other guard",
            edited(&|v| {
                v["guards"][0]["private"] = v["guards"][1]["private"].clone();
            }),
        ),
        (
            "private path outside",
            edited(&|v| {
                v["guards"][1]["private"] = "/elsewhere/x-lock".into();
            }),
        ),
        (
            "shared identity",
            edited(&|v| {
                v["guards"][1]["dir"] = v["guards"][0]["dir"].clone();
            }),
        ),
        (
            "owner is the dir",
            edited(&|v| {
                v["guards"][0]["owner"] = v["guards"][0]["dir"].clone();
            }),
        ),
    ];
    // a managed record whose topology breaks a rule, checksummed: corrupt as well
    let mut wide = managed(&roots);
    wide.binding = Binding::Managed(topology(33, 8));
    cases.push(("managed topology of 33 hosts", wide.encode()));
    // A duplicate key, spliced into the JSON text.
    let text = String::from_utf8(body.clone()).unwrap();
    let dup = text.replacen("\"seq\":2", "\"seq\":2,\"seq\":2", 1);
    assert_ne!(dup, text);
    cases.push(("duplicate key", framed(dup.as_bytes())));
    // A whole format 1 journal: its header and a body without a binding, checksummed. Never migrated.
    let mut v1 = json(&rec);
    v1.as_object_mut().unwrap().remove("binding");
    let v1_body = serde_json::to_vec(&v1).unwrap();
    let mut v1_file = format!(
        "leo-epoch-journal 1 {} {}\n",
        v1_body.len(),
        journal::sha256_hex(&v1_body)
    )
    .into_bytes();
    v1_file.extend_from_slice(&v1_body);
    v1_file.push(b'\n');
    fs::write(journal_path(&roots), &v1_file).unwrap();
    match journal::read(roots.journal_dir()) {
        Err(JournalError::Corrupt(why)) => assert!(why.contains("format 1"), "{why}"),
        other => panic!("format 1: {other:?}"),
    }
    cases.push(("format 1 journal", v1_file));
    // A whole format 2 journal: its header and a body without the machine and volume identity, checksummed. Ended
    // only by the build that began it; never read here.
    let mut v2 = json(&rec);
    v2.as_object_mut().unwrap().remove("machine");
    v2.as_object_mut().unwrap().remove("volume");
    let v2_body = serde_json::to_vec(&v2).unwrap();
    let mut v2_file = format!(
        "leo-epoch-journal 2 {} {}\n",
        v2_body.len(),
        journal::sha256_hex(&v2_body)
    )
    .into_bytes();
    v2_file.extend_from_slice(&v2_body);
    v2_file.push(b'\n');
    fs::write(journal_path(&roots), &v2_file).unwrap();
    match journal::read(roots.journal_dir()) {
        Err(JournalError::Corrupt(why)) => {
            assert!(
                why.contains("format 2") && why.contains("build that"),
                "{why}"
            )
        }
        other => panic!("format 2: {other:?}"),
    }
    cases.push(("format 2 journal", v2_file));

    let path = journal_path(&roots);
    for (what, bytes) in cases {
        fs::write(&path, &bytes).unwrap();
        let before = tree(s.path());
        match journal::read(roots.journal_dir()) {
            Err(JournalError::Corrupt(_)) => {}
            other => panic!("{what}: expected corrupt, got {other:?}"),
        }
        assert_eq!(tree(s.path()), before, "{what}");
        assert_eq!(fs::read(&path).unwrap(), bytes, "{what}");
    }

    // Not a regular file at the name: a link to a good journal, a directory, a FIFO.
    let good_file = s.path().join("good");
    fs::write(&good_file, &good).unwrap();
    fs::remove_file(&path).unwrap();
    symlink(&good_file, &path).unwrap();
    let fifo = |p: &Path| {
        let c = std::ffi::CString::new(p.as_os_str().as_bytes()).unwrap();
        // SAFETY: c is NUL-terminated.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
    };
    for (what, make) in [
        ("link", None),
        (
            "dir",
            Some(Box::new(|p: &Path| fs::create_dir(p).unwrap()) as Box<dyn Fn(&Path)>),
        ),
        ("fifo", Some(Box::new(fifo))),
    ] {
        if let Some(make) = make {
            let _ = fs::remove_file(&path);
            make(&path);
        }
        let before = tree(s.path());
        assert!(
            matches!(
                journal::read(roots.journal_dir()),
                Err(JournalError::Corrupt(_))
            ),
            "{what}"
        );
        assert_eq!(tree(s.path()), before, "{what}");
        if what == "dir" {
            fs::remove_dir(&path).unwrap();
        }
    }
    fs::remove_file(&path).unwrap();
    // The good bytes themselves are fine.
    fs::write(&path, &good).unwrap();
    assert_eq!(
        journal::read(roots.journal_dir()).unwrap(),
        Some(planned(&roots))
    );
}

fn stop_at(at: JournalStep) -> impl FnMut(JournalStep) -> ControlFlow<()> {
    move |s| {
        if s == at { ControlFlow::Break(()) } else { GO }
    }
}

/// A write stopped at any step leaves the old record or the new one whole; the next lock holder removes the
/// temporary file.
#[test]
fn a_write_stopped_at_any_step_leaves_one_whole_version() {
    for at in JournalStep::ALL {
        for first in [true, false] {
            let s = Scratch::new();
            let roots = epoch_roots(s.path());
            let old = if first {
                None
            } else {
                write(&roots, &intent(&roots));
                Some(intent(&roots))
            };
            let new = if first {
                intent(&roots)
            } else {
                planned(&roots)
            };
            let r = journal::write(roots.journal_dir(), &new, &mut stop_at(at));
            assert!(matches!(r, Err(JournalError::Interrupted)), "{at:?}");
            let renamed = matches!(at, JournalStep::AfterRename | JournalStep::AfterDirSync);
            let want = if renamed {
                Some(new.clone())
            } else {
                old.clone()
            };
            assert_eq!(journal::read(roots.journal_dir()).unwrap(), want, "{at:?}");
            let temp_left = matches!(at, JournalStep::AfterTempWrite | JournalStep::AfterTempSync);
            assert_eq!(temps(&roots).len(), usize::from(temp_left), "{at:?}");
            let epoch = Epoch::new(roots.clone(), BootId::parse(BOOT).unwrap());
            let locked = lock_soon(&epoch);
            assert!(
                temps(&roots).is_empty(),
                "{at:?}: the lock holder removes temporary files"
            );
            drop(locked);
            assert_eq!(journal::read(roots.journal_dir()).unwrap(), want);
        }
    }
}

/// The file is flushed before the rename, the rename comes before the directory flush, and each step sees the
/// state it should.
#[test]
fn the_write_steps_come_in_order() {
    let s = Scratch::new();
    let roots = epoch_roots(s.path());
    write(&roots, &intent(&roots));
    let new = planned(&roots);
    let dir = roots.journal_dir().to_owned();
    let mut seen = Vec::new();
    journal::write(&dir, &new, &mut |step| {
        let on_disk = journal::read(&dir).unwrap().unwrap();
        let temp = temps(&roots);
        match step {
            JournalStep::BeforeTemp => assert!(temp.is_empty()),
            JournalStep::AfterTempWrite | JournalStep::AfterTempSync => {
                assert_eq!(on_disk.seq, 1);
                assert_eq!(temp.len(), 1);
                let bytes = fs::read(dir.join(&temp[0])).unwrap();
                assert_eq!(bytes, new.encode());
            }
            JournalStep::AfterRename | JournalStep::AfterDirSync => {
                assert_eq!(on_disk, new);
                assert!(temp.is_empty());
            }
        }
        seen.push(step);
        GO
    })
    .unwrap();
    assert_eq!(seen, JournalStep::ALL);
}

#[test]
fn only_regular_temporary_files_are_removed() {
    let s = Scratch::new();
    let roots = epoch_roots(s.path());
    let dir = roots.journal_dir();
    fs::write(dir.join("journal.tmp.1.0"), "x").unwrap();
    fs::create_dir(dir.join("journal.tmp.dir")).unwrap();
    symlink(s.path().join("elsewhere"), dir.join("journal.tmp.link")).unwrap();
    fs::write(dir.join("other.tmp.1.0"), "x").unwrap();
    let epoch = Epoch::new(roots.clone(), BootId::parse(BOOT).unwrap());
    drop(lock_soon(&epoch));
    let mut left = temps(&roots);
    left.sort();
    assert_eq!(left, ["journal.tmp.dir", "journal.tmp.link"]);
    assert!(dir.join("other.tmp.1.0").exists());
}

#[test]
fn the_journal_lock_is_exclusive_close_on_exec_and_released_on_drop() {
    let s = Scratch::new();
    let roots = epoch_roots(s.path());
    let epoch = Epoch::new(roots.clone(), BootId::parse(BOOT).unwrap());
    let lease = journal::lock(roots.journal_dir()).unwrap().unwrap();
    assert!(crate::testutil::is_cloexec(&lease));
    assert!(matches!(epoch.lock(), Err(EpochError::Busy)));
    assert!(journal::lock(roots.journal_dir()).unwrap().is_none());
    drop(lease);
    let locked = lock_soon(&epoch);
    assert!(matches!(epoch.lock(), Err(EpochError::Busy)));
    drop(locked);
    drop(lock_soon(&epoch));
}

/// A symbolic link at a lock name is refused, never followed (the file it points to stays unlocked and unchanged).
#[test]
fn a_symbolic_link_at_a_lock_file_is_refused() {
    let s = Scratch::new();
    let roots = epoch_roots(s.path());
    let epoch = Epoch::new(roots.clone(), BootId::parse(BOOT).unwrap());
    let target = s.path().join("target");
    fs::write(&target, "x").unwrap();
    for name in ["journal.lock", "journal.gate"] {
        symlink(&target, roots.journal_dir().join(name)).unwrap();
    }
    assert!(matches!(epoch.lock(), Err(EpochError::Io(_))));
    assert!(journal::lock_shared(roots.journal_dir()).is_err());
    assert!(journal::drain_pending(roots.journal_dir()).is_err());
    let e = epoch.lock_draining(std::time::Instant::now(), || false);
    assert!(matches!(e, Err(EpochError::Io(_))));
    assert_eq!(fs::read(&target).unwrap(), b"x");
}

/// Two threads try the lock at once: never both get it, and in 50 rounds exactly one does. A round where neither
/// does (a concurrent `fork` in another test still held a copy of the last round's descriptor) is tried again once
/// the copy is gone, at most 50 times in all.
#[test]
fn two_contenders_get_exactly_one_lock() {
    let s = Scratch::new();
    let roots = epoch_roots(s.path());
    let epoch = Arc::new(Epoch::new(roots, BootId::parse(BOOT).unwrap()));
    let (mut won_rounds, mut empty_rounds) = (0, 0);
    while won_rounds < 50 {
        let start = Arc::new(Barrier::new(2));
        let tried = Arc::new(Barrier::new(2));
        let threads: Vec<_> = (0..2)
            .map(|_| {
                let (epoch, start, tried) = (epoch.clone(), start.clone(), tried.clone());
                std::thread::spawn(move || {
                    start.wait();
                    let r = epoch.lock();
                    let won = match &r {
                        Ok(_) => true,
                        Err(EpochError::Busy) => false,
                        Err(e) => panic!("{e}"),
                    };
                    tried.wait();
                    drop(r);
                    won
                })
            })
            .collect();
        let wins: usize = threads
            .into_iter()
            .map(|t| usize::from(t.join().unwrap()))
            .sum();
        assert!(wins <= 1, "both contenders got the lock");
        if wins == 1 {
            won_rounds += 1;
        } else {
            empty_rounds += 1;
            assert!(
                empty_rounds <= 50,
                "neither contender got the lock, again and again"
            );
            // Let the copy go before the next round (bounded).
            drop(lock_soon(&epoch));
        }
    }
}

#[test]
fn roots_are_explicit_plain_distinct_and_on_one_device() {
    let s = Scratch::new();
    let root = s.path();
    for d in ["journal", "private", "state", "state/sub"] {
        fs::create_dir(root.join(d)).unwrap();
    }
    fs::write(root.join("file"), "x").unwrap();
    let p = |rel: &str| root.join(rel);
    let ok = [
        p("journal"),
        p("private"),
        p("state/lock"),
        p("state/dfly2-lock"),
    ];
    Roots::new(&ok[0], &ok[1], &ok[2], &ok[3]).unwrap();
    let with = |i: usize, path: PathBuf| {
        let mut v = ok.clone();
        v[i] = path;
        Roots::new(&v[0], &v[1], &v[2], &v[3])
    };
    let non_utf8 = PathBuf::from(std::ffi::OsStr::from_bytes(
        &[root.join("state").as_os_str().as_bytes(), b"/\xff"].concat(),
    ));
    let mut trailing = p("state/lock").into_os_string();
    trailing.push("/");
    let mut doubled = p("state").into_os_string();
    doubled.push("//lock");
    for (what, i, path) in [
        ("relative", 2, PathBuf::from("state/lock")),
        ("dot-dot", 2, p("state/sub/../lock")),
        ("dot", 2, p("state/./lock")),
        ("trailing separator", 2, PathBuf::from(trailing)),
        ("doubled separator", 2, PathBuf::from(doubled)),
        ("not UTF-8", 3, non_utf8),
        ("root", 0, PathBuf::from("/")),
        ("same names", 3, p("state/lock")),
        ("same dirs", 1, p("journal")),
        ("name inside the journal dir", 2, p("journal/lock")),
        ("name inside the private dir", 3, p("private/dfly2-lock")),
        (
            "private dir inside the journal dir",
            1,
            p("journal/private"),
        ),
        (
            "journal dir inside the private dir",
            0,
            p("private/journal"),
        ),
        (
            "a name containing the private dir",
            2,
            p("private").parent().unwrap().to_owned(),
        ),
        ("missing journal dir", 0, p("missing")),
        ("missing private dir", 1, p("missing")),
        ("missing parent", 2, p("missing/lock")),
        ("journal dir is a file", 0, p("file")),
        (
            "another device",
            2,
            PathBuf::from("/dev/leo-lock-test-lock"),
        ),
    ] {
        assert!(with(i, path.clone()).is_err(), "{what}: {path:?}");
    }
    assert_no_flags(root);
}

#[test]
fn guard_names_are_in_publication_order() {
    assert_eq!(GuardName::ALL, [GuardName::Dfly2Lock, GuardName::Lock]);
    let s = Scratch::new();
    let roots = epoch_roots(s.path());
    let rec = intent(&roots);
    assert_eq!(
        rec.guard(GuardName::Lock).public,
        roots.public(GuardName::Lock).to_str().unwrap()
    );
    assert!(
        rec.guard(GuardName::Dfly2Lock)
            .private
            .ends_with(&format!("{}-dfly2-lock", id(1)))
    );
    assert!(
        rec.guard(GuardName::Lock)
            .private
            .ends_with(&format!("{}-lock", id(1)))
    );
}

/// A record longer than the journal's limit is never written: a managed topology of many long paths can be.
#[test]
fn an_oversize_record_is_never_written() {
    let s = Scratch::new();
    let roots = epoch_roots(s.path());
    let mut rec = intent(&roots);
    rec.binding = Binding::Managed(topology(32, 2100));
    assert!(rec.check().is_ok());
    assert!(rec.encode().len() as u64 > MAX_SIZE);
    assert!(matches!(
        journal::write(roots.journal_dir(), &rec, &mut |_| GO),
        Err(JournalError::Corrupt(_))
    ));
    assert!(journal::read(roots.journal_dir()).unwrap().is_none());
    assert!(temps(&roots).is_empty());
}
