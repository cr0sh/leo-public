//! Lease epochs against real process death: a child process runs begin or end, stops at a chosen step, and is
//! killed (SIGKILL, by its own pid); then this process takes the journal lock at once and recovers. In their own test
//! binary, taking turns (`serial`), like the descriptor process tests, so no other test forks meanwhile.

#[allow(dead_code)]
mod common;

use std::fs;
use std::io::{Read, Write};
use std::ops::ControlFlow;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use common::{
    BOOT, ChildTest, KillPid, LIMIT, OTHER_BOOT, Proc, alive, clear, epoch_roots, id, params,
    parent_socket, park, say, serial,
};

use leo_lock::{
    Admission, AdmissionRoots, BootId, Epoch, EpochError, Recovered, Roots, Status, begin_hooked,
    begin_managed_hooked, end_epoch, end_hooked, rebind_hooked, step_names,
};

const CHILD: ChildTest = ChildTest {
    name: "child_epoch",
    role: "LEO_EPOCH_TEST_ROLE",
    root: "LEO_EPOCH_TEST_ROOT",
};

/// A private directory for the epoch's roots, never the state dir. Immutable entries left in it fail the test;
/// they are cleared either way, so the directory can always be removed.
struct Scratch(tempfile::TempDir);

impl Scratch {
    fn new() -> Self {
        let s = Scratch(
            tempfile::Builder::new()
                .prefix("leo-lock-scratch-")
                .tempdir()
                .unwrap(),
        );
        for d in ["journal", "private", "state"] {
            fs::create_dir(s.path().join(d)).unwrap();
        }
        s
    }

    fn path(&self) -> &Path {
        self.0.path()
    }

    fn roots(&self) -> Roots {
        epoch_roots(self.path())
    }

    fn epoch(&self) -> Epoch {
        Epoch::new(self.roots(), BootId::parse(BOOT).unwrap())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let mut found = Vec::new();
        let cleared = clear(self.path(), &mut found);
        if !std::thread::panicking() {
            cleared.unwrap();
            assert!(found.is_empty(), "immutable entries remained: {found:?}");
        }
    }
}

fn names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

/// Nothing of any epoch left.
fn assert_clean(s: &Scratch, what: &str) {
    let roots = s.roots();
    assert_eq!(names(roots.journal_dir()), ["journal.lock"], "{what}");
    assert_eq!(names(roots.private_dir()), Vec::<String>::new(), "{what}");
    assert_eq!(
        names(&s.path().join("state")),
        Vec::<String>::new(),
        "{what}"
    );
    assert_eq!(s.epoch().status(), Status::NoEpoch, "{what}");
    let mut found = Vec::new();
    clear(s.path(), &mut found).unwrap();
    assert!(
        found.is_empty(),
        "{what}: immutable entries remained: {found:?}"
    );
}

/// A child running `role` on the scratch roots, and its first line.
fn spawn(s: &Scratch, role: &str) -> (Proc, String) {
    CHILD.spawn(s.path(), role, &[], None, &s.path().join("child.err"))
}

/// The row of the recovery table a death at `step` of begin (`begin`) or of end lands on.
#[derive(Debug, PartialEq)]
enum Row {
    NothingToDo,
    RolledBack,
    Committed,
    Ended,
}

fn expected(begin: bool, step: &str) -> Row {
    let before_rename = |phase: &str| {
        ["BeforeTemp", "AfterTempWrite", "AfterTempSync"]
            .iter()
            .any(|s| step == format!("Write({phase}, {s})"))
    };
    let committed = step.starts_with("Write(Committed,") && !before_rename("Committed")
        || step == "AfterCommitted";
    match begin {
        true if committed => Row::Committed,
        true if before_rename("Intent") => Row::NothingToDo,
        true => Row::RolledBack,
        false if before_rename("Ending") => Row::Committed,
        false if step == "AfterJournalRemoved" => Row::NothingToDo,
        false => Row::Ended,
    }
}

/// Kills a child at `step` and recovers in this process: the journal lock is free at once, and recovery lands on
/// the row the step belongs to.
fn die_and_recover(begin: bool, step: &str) {
    let s = Scratch::new();
    let epoch = s.epoch();
    if !begin {
        epoch.lock().unwrap().begin(params(1)).unwrap();
    }
    let role = format!("{}:{step}", if begin { "begin" } else { "end" });
    let (child, line) = spawn(&s, &role);
    assert_eq!(line, "at", "{role}");
    assert!(matches!(epoch.lock(), Err(EpochError::Busy)), "{role}");
    child.kill();
    let mut locked = epoch.lock().unwrap_or_else(|e| panic!("{role}: {e}"));
    let got = locked.recover().unwrap_or_else(|e| panic!("{role}: {e}"));
    let row = match got {
        Recovered::NothingToDo => Row::NothingToDo,
        Recovered::RolledBack => Row::RolledBack,
        Recovered::Committed => Row::Committed,
        Recovered::Ended(_) => Row::Ended,
    };
    assert_eq!(row, expected(begin, step), "{role}");
    if got == Recovered::Committed {
        assert_eq!(epoch.status(), Status::Committed, "{role}");
        locked.end().unwrap();
    }
    assert_eq!(locked.recover().unwrap(), Recovered::NothingToDo, "{role}");
    drop(locked);
    assert_clean(&s, &role);
}

fn death_at_begin(shard: usize) {
    let _turn = serial();
    let (begin, _) = step_names();
    assert!(begin.len() > 20);
    for step in begin.into_iter().skip(shard).step_by(6) {
        die_and_recover(true, &step);
    }
}

// Partition by index rather than naming hook points twice: new steps join a shard automatically.
macro_rules! shards {
    ($case:ident; $($name:ident = $shard:literal),+ $(,)?) => {
        $(#[test]
        fn $name() {
            $case($shard);
        })+
    };
}

shards!(death_at_begin;
    death_at_begin_steps_is_recovered_1 = 0,
    death_at_begin_steps_is_recovered_2 = 1,
    death_at_begin_steps_is_recovered_3 = 2,
    death_at_begin_steps_is_recovered_4 = 3,
    death_at_begin_steps_is_recovered_5 = 4,
    death_at_begin_steps_is_recovered_6 = 5,
);

shards!(death_at_managed_begin;
    death_at_managed_begin_steps_is_recovered_1 = 0,
    death_at_managed_begin_steps_is_recovered_2 = 1,
    death_at_managed_begin_steps_is_recovered_3 = 2,
    death_at_managed_begin_steps_is_recovered_4 = 3,
    death_at_managed_begin_steps_is_recovered_5 = 4,
    death_at_managed_begin_steps_is_recovered_6 = 5,
);

shards!(death_at_end; death_at_end_steps_is_recovered_4 = 3);

#[test]
#[ignore = "check-long: kills and recovers separate epoch end processes at each step in this shard"]
fn death_at_end_steps_is_recovered_1_long() {
    death_at_end(0);
}

#[test]
#[ignore = "check-long: kills and recovers separate epoch end processes at each step in this shard"]
fn death_at_end_steps_is_recovered_2_long() {
    death_at_end(1);
}

#[test]
#[ignore = "check-long: kills and recovers separate epoch end processes at each step in this shard"]
fn death_at_end_steps_is_recovered_3_long() {
    death_at_end(2);
}

#[test]
#[ignore = "check-long: kills and recovers separate epoch end processes at each step in this shard"]
fn death_at_end_steps_is_recovered_5_long() {
    death_at_end(4);
}
/// The admission over these roots a managed epoch is bound to: one local host, the lock host.
fn managed(root: &Path) -> Admission {
    let roots = epoch_roots(root);
    let aroots = AdmissionRoots::new(
        &roots,
        &root.join("admission"),
        &root.join("state/timed.lock"),
        &[root.join("state/gpu0.lock")],
        0,
    )
    .unwrap();
    Admission::new(Epoch::new(roots, BootId::parse(BOOT).unwrap()), aroots)
}

/// A managed begin killed at each step: before commit the local recovery rolls it back as for any epoch; at commit
/// it stands, the local end refuses it (`NeedsFences`), and only `end_epoch` ends it.
fn death_at_managed_begin(shard: usize) {
    let _turn = serial();
    let (begin, _) = step_names();
    for step in begin.into_iter().skip(shard).step_by(6) {
        let s = Scratch::new();
        fs::create_dir(s.path().join("admission")).unwrap();
        let adm = managed(s.path());
        let role = format!("mbegin:{step}");
        let (child, line) = spawn(&s, &role);
        assert_eq!(line, "at", "{role}");
        child.kill();
        let mut locked = adm.epoch().lock().unwrap_or_else(|e| panic!("{role}: {e}"));
        let got = locked.recover().unwrap_or_else(|e| panic!("{role}: {e}"));
        let want = match expected(true, &step) {
            Row::Committed => Recovered::Committed,
            Row::NothingToDo => Recovered::NothingToDo,
            Row::RolledBack => Recovered::RolledBack,
            Row::Ended => panic!("{role}: a begin does not end"),
        };
        assert_eq!(got, want, "{role}");
        if got == Recovered::Committed {
            assert!(
                matches!(locked.end(), Err(EpochError::NeedsFences)),
                "{role}"
            );
            drop(locked);
            end_epoch(&adm, Instant::now() + LIMIT, || false, vec![]).unwrap();
        } else {
            drop(locked);
        }
        assert_eq!(adm.epoch().status(), Status::NoEpoch, "{role}");
        assert_eq!(
            names(s.roots().private_dir()),
            Vec::<String>::new(),
            "{role}"
        );
        assert_eq!(
            names(&s.path().join("state")),
            Vec::<String>::new(),
            "{role}"
        );
        let mut found = Vec::new();
        clear(s.path(), &mut found).unwrap();
        assert!(
            found.is_empty(),
            "{role}: immutable entries remained: {found:?}"
        );
    }
}

fn death_at_end(shard: usize) {
    let _turn = serial();
    let (_, end) = step_names();
    assert!(end.len() > 15);
    for step in end.into_iter().skip(shard).step_by(5) {
        die_and_recover(false, &step);
    }
}

/// A grandchild started (without the descriptor) by the dying holder does not keep the journal lock.
#[test]
fn a_surviving_grandchild_does_not_keep_the_journal_lock() {
    let _turn = serial();
    let s = Scratch::new();
    let epoch = s.epoch();
    let (mut child, line) = spawn(&s, "grandchild:AfterPublish(Dfly2Lock)");
    let grandchild = KillPid(line.parse().expect("the grandchild's pid"));
    assert_eq!(child.line(), "at");
    assert!(matches!(epoch.lock(), Err(EpochError::Busy)));
    child.kill();
    assert!(alive(grandchild.0));
    let mut locked = epoch.lock().expect("free once the holder is dead");
    assert_eq!(locked.recover().unwrap(), Recovered::RolledBack);
    drop(locked);
    drop(grandchild);
    assert_clean(&s, "grandchild");
}

/// Two processes begin on the same roots at once: one gets the lock and commits, the other is refused at once.
#[test]
fn two_processes_racing_begin_get_one_epoch() {
    let _turn = serial();
    let s = Scratch::new();
    let mut a = spawn(&s, "race:2");
    let mut b = spawn(&s, "race:3");
    assert_eq!((a.1.as_str(), b.1.as_str()), ("ready", "ready"));
    // Both go at once.
    a.0.sock.get_mut().write_all(b"g").unwrap();
    b.0.sock.get_mut().write_all(b"g").unwrap();
    let (ra, rb) = (a.0.line(), b.0.line());
    let (winner, loser) = match (ra.as_str(), rb.as_str()) {
        ("locked", "busy") => (&mut a, &mut b),
        ("busy", "locked") => (&mut b, &mut a),
        other => panic!("{other:?}"),
    };
    loser.0.exits_ok();
    winner.0.sock.get_mut().write_all(b"g").unwrap();
    let won = winner.0.line();
    assert!(won == "begun 2" || won == "begun 3", "{won}");
    winner.0.exits_ok();
    assert_eq!(s.epoch().status(), Status::Committed);
    s.epoch().lock().unwrap().end().unwrap();
    assert_clean(&s, "race");
}

/// A rebind after a reboot (a child of the new boot), killed inside its one journal write: the journal is the old
/// one (committed, of the old boot) or the new one (ending, of the new boot), never a committed one of the new boot;
/// the lock is free at once, and running the rebind again (or finding it done) finishes it.
#[test]
#[ignore = "check-long: kills a separate lease process at multiple steps and verifies recovery"]
fn a_death_inside_the_rebind_lands_on_one_side_long() {
    let _turn = serial();
    let (_, end) = step_names();
    let writes: Vec<String> = end
        .iter()
        .filter(|s| s.starts_with("Write(Ending,"))
        .cloned()
        .collect();
    assert_eq!(writes.len(), 5);
    for step in writes {
        let s = Scratch::new();
        s.epoch().lock().unwrap().begin(params(1)).unwrap();
        let other = Epoch::new(s.roots(), BootId::parse(OTHER_BOOT).unwrap());
        let role = format!("rebind:{step}");
        let (child, line) = spawn(&s, &role);
        assert_eq!(line, "at", "{role}");
        assert!(matches!(other.lock(), Err(EpochError::Busy)), "{role}");
        child.kill();
        let mut locked = other.lock().unwrap_or_else(|e| panic!("{role}: {e}"));
        match other.status() {
            Status::BootChanged { .. } => {
                assert_eq!(
                    locked.rebind().unwrap().phase,
                    leo_lock::Phase::Ending,
                    "{role}"
                )
            }
            Status::Pending(leo_lock::Phase::Ending) => {
                assert!(
                    matches!(locked.rebind(), Err(EpochError::SameBoot)),
                    "{role}"
                )
            }
            st => panic!("{role}: {st:?}"),
        }
        locked.end().unwrap();
        drop(locked);
        assert_clean(&s, &role);
    }
}

/// Two processes of the new boot rebind at once: exactly one rebinds; the other finds the lock held (`Busy`) or the
/// journal already of its boot (`SameBoot`). One journal, of the new boot, ending.
#[test]
fn two_processes_racing_rebind_get_one_rebound_journal() {
    let _turn = serial();
    for round in 0..5 {
        let s = Scratch::new();
        s.epoch().lock().unwrap().begin(params(1)).unwrap();
        let mut a = spawn(&s, "rerace:a");
        let mut b = spawn(&s, "rerace:b");
        assert_eq!((a.1.as_str(), b.1.as_str()), ("ready", "ready"));
        a.0.sock.get_mut().write_all(b"g").unwrap();
        b.0.sock.get_mut().write_all(b"g").unwrap();
        let mut got = [a.0.line(), b.0.line()];
        got.sort();
        assert!(
            got == ["busy", "rebound"] || got == ["rebound", "sameboot"],
            "round {round}: {got:?}"
        );
        a.0.exits_ok();
        b.0.exits_ok();
        let other = Epoch::new(s.roots(), BootId::parse(OTHER_BOOT).unwrap());
        assert_eq!(other.status(), Status::Pending(leo_lock::Phase::Ending));
        other.lock().unwrap().end().unwrap();
        assert_clean(&s, "rerace");
    }
}

/// The child process of these tests (a no-op in a normal run); its descriptor 3 is a socket to the parent.
#[test]
fn child_epoch() {
    let Some((role, root)) = CHILD.started_as() else {
        return;
    };
    let mut sock = parent_socket(Duration::from_secs(30));
    let epoch = Epoch::new(epoch_roots(&root), BootId::parse(BOOT).unwrap());
    let (kind, arg) = role.split_once(':').unwrap();
    let at_step = |step: &str, sock: &mut UnixStream| {
        if step == arg {
            sock.write_all(b"at\n").unwrap();
            park();
        }
        ControlFlow::Continue(())
    };
    match kind {
        "begin" => {
            let mut locked = epoch.lock().unwrap();
            let r = begin_hooked(&mut locked, params(1), |s| at_step(s, &mut sock));
            panic!("never reached {arg}: {r:?}");
        }
        "mbegin" => {
            let adm = managed(&root);
            let topology = adm.roots().topology(vec![]).unwrap();
            let mut locked = adm.epoch().lock().unwrap();
            let r =
                begin_managed_hooked(&mut locked, params(1), &topology, |s| at_step(s, &mut sock));
            panic!("never reached {arg}: {r:?}");
        }
        "end" => {
            let mut locked = epoch.lock().unwrap();
            let r = end_hooked(&mut locked, |s| at_step(s, &mut sock));
            panic!("never reached {arg}: {r:?}");
        }
        "grandchild" => {
            let mut locked = epoch.lock().unwrap();
            // Outlives this process on purpose (it is killed); the parent kills the grandchild by its pid.
            #[allow(clippy::zombie_processes)]
            let grandchild = Command::new("sleep")
                .arg("60")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            say(&sock, &grandchild.id().to_string());
            let r = begin_hooked(&mut locked, params(1), |s| at_step(s, &mut sock));
            panic!("never reached {arg}: {r:?}");
        }
        "race" => {
            say(&sock, "ready");
            let mut go = [0u8];
            sock.read_exact(&mut go).unwrap();
            match epoch.lock() {
                Ok(mut locked) => {
                    say(&sock, "locked");
                    sock.read_exact(&mut go).unwrap();
                    let n: u32 = arg.parse().unwrap();
                    let got = locked.begin(params(n)).unwrap();
                    assert_eq!(got, id(n));
                    say(&sock, &format!("begun {n}"));
                }
                Err(EpochError::Busy) => say(&sock, "busy"),
                Err(e) => panic!("{e}"),
            }
        }
        "rebind" => {
            let other = Epoch::new(epoch_roots(&root), BootId::parse(OTHER_BOOT).unwrap());
            let mut locked = other.lock().unwrap();
            let r = rebind_hooked(&mut locked, |s| at_step(s, &mut sock));
            panic!("never reached {arg}: {r:?}");
        }
        "rerace" => {
            let other = Epoch::new(epoch_roots(&root), BootId::parse(OTHER_BOOT).unwrap());
            say(&sock, "ready");
            let mut go = [0u8];
            sock.read_exact(&mut go).unwrap();
            let said = match other.lock() {
                Ok(mut locked) => match locked.rebind() {
                    Ok(_) => "rebound",
                    Err(EpochError::SameBoot) => "sameboot",
                    Err(e) => panic!("{e}"),
                },
                Err(EpochError::Busy) => "busy",
                Err(e) => panic!("{e}"),
            };
            say(&sock, said);
        }
        other => panic!("unknown role {other}"),
    }
}
