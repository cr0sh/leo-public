//! Guard publication, inspection and retirement against older lock clients, every one in a
//! private scratch directory.

use std::ffi::CString;
use std::fs;
use std::io;
use std::ops::ControlFlow;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use crate::coarse_client as client;
use crate::fence::{PublishStep, RetireStep};
use crate::testutil::{Gate, Scratch, assert_no_flags, flags};
use crate::{
    DirOutcome, FenceError, GuardPlan, Identity, LinkOutcome, Prepared, PrivateState, PublicState,
    Publish, Retired,
};
use leo_paths::host::hostname;

const IMM: u32 = libc::UF_IMMUTABLE;
const GO: ControlFlow<()> = ControlFlow::Continue(());

/// Owner text with this host but no numeric holder: the coarse reaper never qualifies it.
fn guard_text() -> Vec<u8> {
    format!("purpose: guard\nhost: {}\nholder: guard\n", hostname()).into_bytes()
}

fn prepared(dir: &Path, name: &str) -> Prepared {
    let mut prep = Prepared::create(&dir.join(name), &guard_text()).unwrap();
    prep.seal().unwrap();
    prep
}

fn won(p: Publish) -> GuardPlan {
    match p {
        Publish::Won(plan) => plan,
        other => panic!("expected Won, got {other:?}"),
    }
}

/// Sets the flags of `path` itself (a link is not followed) to `f(old)`.
pub(crate) fn chflags(path: &Path, f: impl FnOnce(u32) -> u32) {
    let md = fs::symlink_metadata(path).unwrap();
    let how = if md.file_type().is_symlink() {
        libc::O_SYMLINK
    } else {
        libc::O_NOFOLLOW
    };
    let name = CString::new(path.as_os_str().as_bytes()).unwrap();
    // SAFETY: name is NUL-terminated; the result is checked.
    let fd = unsafe { libc::open(name.as_ptr(), libc::O_RDONLY | libc::O_NONBLOCK | how) };
    assert!(
        fd >= 0,
        "open {}: {}",
        path.display(),
        io::Error::last_os_error()
    );
    // SAFETY: fd was just opened; File owns and closes it.
    let file = unsafe { fs::File::from_raw_fd(fd) };
    let old = flags(path).unwrap();
    // SAFETY: file owns an open descriptor.
    let rc = unsafe { libc::fchflags(file.as_raw_fd(), f(old)) };
    assert_eq!(rc, 0, "fchflags {}", path.display());
}

pub(crate) fn unflag(path: &Path) {
    chflags(path, |f| f & !IMM);
}

/// Every immutable entry under `root`, links not followed.
pub(crate) fn flagged(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut todo = vec![root.to_owned()];
    while let Some(p) = todo.pop() {
        let md = fs::symlink_metadata(&p).unwrap();
        if flags(&p).unwrap() & IMM != 0 {
            out.push(p.clone());
        }
        if md.file_type().is_dir() {
            todo.extend(fs::read_dir(&p).unwrap().map(|e| e.unwrap().path()));
        }
    }
    out.sort();
    out
}

pub(crate) fn names(root: &Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(root)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

fn errno<T>(r: io::Result<T>) -> i32 {
    match r {
        Ok(_) => panic!("the operation succeeded on a published guard"),
        Err(e) => e.raw_os_error().unwrap(),
    }
}

pub(crate) fn set_age(path: &Path, secs: u64) {
    fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(SystemTime::now() - Duration::from_secs(secs))
        .unwrap();
}

pub(crate) fn dead_pid() -> u32 {
    let mut child = std::process::Command::new("true").spawn().unwrap();
    let pid = child.id();
    child.wait().unwrap();
    pid
}

/// Everything about a published guard that must not change while it stands.
#[derive(Debug, PartialEq)]
struct Snapshot {
    link: Identity,
    target: PathBuf,
    flags: (u32, u32, u32),
    dir: Identity,
    owner: (Identity, Vec<u8>),
}

fn snapshot(plan: &GuardPlan) -> Snapshot {
    let owner = plan.private.join("owner");
    Snapshot {
        link: Identity::at(&plan.public).unwrap(),
        target: fs::read_link(&plan.public).unwrap(),
        flags: (
            flags(&plan.public).unwrap(),
            flags(&plan.private).unwrap(),
            flags(&owner).unwrap(),
        ),
        dir: Identity::at(&plan.private).unwrap(),
        owner: (Identity::at(&owner).unwrap(), fs::read(&owner).unwrap()),
    }
}

fn assert_gone(plan: &GuardPlan) {
    assert!(fs::symlink_metadata(&plan.public).is_err());
    assert!(fs::symlink_metadata(&plan.private).is_err());
}

const GONE: Retired = Retired {
    public: LinkOutcome::AlreadyGone,
    private: DirOutcome::AlreadyGone,
};
const REMOVED: Retired = Retired {
    public: LinkOutcome::Removed,
    private: DirOutcome::Removed,
};

#[test]
fn publication_is_exclusive_and_leaves_existing_entries_alone() {
    let s = Scratch::new();
    let root = s.path();

    let public = root.join("free");
    let plan = won(prepared(root, "g-free").publish(&public).unwrap());
    assert!(plan.inspect().unwrap().is_intact());
    assert_eq!(fs::read(public.join("owner")).unwrap(), guard_text());
    assert_eq!(plan.retire().unwrap(), REMOVED);
    assert_gone(&plan);

    let empty = root.join("empty");
    fs::create_dir(&empty).unwrap();
    let owned = root.join("owned");
    fs::create_dir(&owned).unwrap();
    fs::write(owned.join("owner"), "holder: 1\n").unwrap();
    let elsewhere = root.join("elsewhere");
    fs::create_dir(&elsewhere).unwrap();
    let link = root.join("link");
    symlink(&elsewhere, &link).unwrap();
    let file = root.join("file");
    fs::write(&file, "data").unwrap();
    for existing in [&empty, &owned, &link, &file] {
        let before = (
            Identity::at(existing).unwrap(),
            flags(existing).unwrap(),
            names(root),
        );
        let private = root.join("g-lost");
        match prepared(root, "g-lost").publish(existing).unwrap() {
            Publish::Lost(prep) => drop(prep),
            other => panic!("{}: expected Lost, got {other:?}", existing.display()),
        }
        assert!(fs::symlink_metadata(&private).is_err(), "private dir left");
        assert_eq!(
            (
                Identity::at(existing).unwrap(),
                flags(existing).unwrap(),
                names(root)
            ),
            before
        );
    }
    assert_eq!(fs::read(owned.join("owner")).unwrap(), b"holder: 1\n");
    assert_eq!(fs::read_link(&link).unwrap(), elsewhere);
    assert_eq!(fs::read(&file).unwrap(), b"data");
    assert!(fs::read_dir(&empty).unwrap().next().is_none());
    assert_no_flags(root);
}

#[test]
fn publication_needs_a_sealed_guard_and_absolute_paths() {
    let s = Scratch::new();
    let root = s.path();
    assert!(matches!(
        Prepared::create(Path::new("relative"), b""),
        Err(FenceError::NotAbsolute(_))
    ));
    let prep = Prepared::create(&root.join("g"), &guard_text()).unwrap();
    assert!(matches!(
        prep.publish(&root.join("lock")),
        Err(FenceError::NotSealed)
    ));
    assert!(fs::symlink_metadata(root.join("lock")).is_err());
    assert!(fs::symlink_metadata(root.join("g")).is_err());
    assert!(matches!(
        prepared(root, "g").publish(Path::new("lock")),
        Err(FenceError::NotAbsolute(_))
    ));
    assert!(fs::symlink_metadata(root.join("g")).is_err());
    assert!(matches!(
        Prepared::create(&root.join("missing/g"), b""),
        Err(FenceError::Io(_))
    ));
    assert_no_flags(root);
}

/// The coarse lock's acquire, reaper, readers and release, and plain filesystem calls, against a standing guard
/// whose owner is old enough that only its text and the kernel stand in the way.
#[test]
fn the_coarse_lock_and_plain_calls_cannot_take_or_change_a_guard() {
    let s = Scratch::new();
    let root = s.path();
    let public = root.join("lock");
    let mut prep = Prepared::create(&root.join("g"), &guard_text()).unwrap();
    set_age(&root.join("g/owner"), 120);
    prep.seal().unwrap();
    let plan = won(prep.publish(&public).unwrap());
    let before = snapshot(&plan);
    let listing = names(root);

    for _ in 0..2 {
        assert!(!client::acquire(&public, Duration::from_millis(150)).unwrap());
    }
    assert!(!client::reap(&public, || {}));
    assert_eq!(client::read_owner(&public).into_bytes(), guard_text());
    assert!(!client::resident(&public));
    assert_eq!(
        client::release(&public).unwrap_err().kind(),
        io::ErrorKind::PermissionDenied
    );

    let eperm = libc::EPERM;
    assert_eq!(errno(fs::rename(&public, root.join("aside"))), eperm);
    assert_eq!(errno(fs::remove_file(&public)), eperm);
    assert_eq!(errno(fs::remove_dir_all(&public)), eperm);
    assert_eq!(errno(fs::remove_dir(&public)), libc::ENOTDIR);
    assert_eq!(
        errno(fs::File::create(public.join("release-request"))),
        eperm
    );
    assert_eq!(errno(fs::write(public.join("owner"), "holder: 1\n")), eperm);
    assert_eq!(errno(fs::remove_file(public.join("owner"))), eperm);
    assert_eq!(errno(fs::create_dir(&public)), libc::EEXIST);
    assert_eq!(errno(symlink(root, &public)), libc::EEXIST);
    assert_eq!(errno(fs::rename(&plan.private, root.join("aside"))), eperm);

    assert_eq!(snapshot(&plan), before);
    assert_eq!(names(root), listing);
    assert!(plan.inspect().unwrap().is_intact());
    assert_eq!(plan.retire().unwrap(), REMOVED);
    assert_no_flags(root);
}

struct Stalled {
    result: Publish,
    reaped: bool,
    plan: GuardPlan,
}

/// A reaper that read a dead holder's owner stalls; the holder's lock goes and the guard is published at its
/// name; the reaper resumes at `at`.
fn stalled_reaper(root: &Path, at: PublishStep) -> Stalled {
    let public = root.join("lock");
    fs::create_dir(&public).unwrap();
    let owner = format!("host: {}\nholder: {}\n", hostname(), dead_pid());
    fs::write(public.join("owner"), owner).unwrap();
    set_age(&public.join("owner"), 61);
    let prep = prepared(root, "g");
    let plan = prep.plan(&public);

    let read = Gate::new("reaper read the owner");
    let resume = Gate::new("reaper resumes");
    let (read_tx, resume_tx) = (read.sender(), resume.sender());
    let reaper = thread::spawn({
        let public = public.clone();
        move || {
            client::reap(&public, || {
                read_tx.send(()).unwrap();
                resume.wait();
            })
        }
    });
    read.wait();
    fs::remove_dir_all(&public).unwrap();

    let mut reaper = Some(reaper);
    let mut reaped = None;
    let mut finish = |reaper: &mut Option<thread::JoinHandle<bool>>| {
        resume_tx.send(()).unwrap();
        reaped = Some(reaper.take().unwrap().join().unwrap());
    };
    let result = prep
        .publish_with(&public, |step| {
            if step == at {
                finish(&mut reaper);
            }
            GO
        })
        .unwrap();
    if reaper.is_some() {
        finish(&mut reaper);
    }
    Stalled {
        result,
        reaped: reaped.unwrap(),
        plan,
    }
}

/// The link the reaper moved aside (`lock.stale.*`), if any.
fn moved_link(root: &Path) -> Option<PathBuf> {
    let moved: Vec<_> = names(root)
        .into_iter()
        .filter(|n| n.starts_with("lock.stale."))
        .collect();
    assert!(moved.len() <= 1, "{moved:?}");
    moved.first().map(|n| root.join(n))
}

#[test]
fn a_stalled_reaper_before_the_flag_displaces_the_guard_which_backs_out() {
    for at in [PublishStep::Linked, PublishStep::Opened] {
        let s = Scratch::new();
        let root = s.path();
        let st = stalled_reaper(root, at);
        assert!(st.reaped, "{at:?}: the reaper moved the unflagged link");
        match st.result {
            Publish::Displaced(prep) => drop(prep),
            other => panic!("{at:?}: expected Displaced, got {other:?}"),
        }
        let moved = moved_link(root).expect("the moved link");
        assert_eq!(fs::read_link(&moved).unwrap(), st.plan.private);
        assert_eq!(flags(&moved).unwrap() & IMM, 0, "{at:?}");
        assert_eq!(
            flagged(root),
            Vec::<PathBuf>::new(),
            "{at:?}: nothing immutable"
        );
        assert!(fs::symlink_metadata(&st.plan.private).is_err(), "{at:?}");
        let inspect = st.plan.inspect().unwrap();
        assert_eq!(
            (inspect.public, inspect.private),
            (PublicState::Missing, PrivateState::Missing)
        );
        // Not followed by retirement: the moved link stays for its finder.
        assert_eq!(st.plan.retire().unwrap(), GONE);
        fs::remove_file(moved).unwrap();
        assert_no_flags(root);
    }
}

#[test]
fn a_stalled_reaper_after_the_flag_cannot_move_the_guard() {
    let s = Scratch::new();
    let root = s.path();
    let st = stalled_reaper(root, PublishStep::Flagged);
    assert!(!st.reaped);
    let plan = won(st.result);
    assert_eq!(plan, st.plan);
    assert!(plan.inspect().unwrap().is_intact());
    assert_eq!(moved_link(root), None);
    assert_eq!(names(root), ["g", "lock"]);
    assert_eq!(plan.retire().unwrap(), REMOVED);
    assert_no_flags(root);
}

/// What an older reaper plus a waiter do to an unflagged link: move it aside and take the name with a directory.
pub(crate) fn successor_dir(public: &Path) -> (Identity, Vec<u8>) {
    fs::rename(public, suffixed(public, ".stale")).unwrap();
    fs::create_dir(public).unwrap();
    let owner = format!("host: {}\nholder: {}\n", hostname(), std::process::id());
    fs::write(public.join("owner"), &owner).unwrap();
    (Identity::at(public).unwrap(), owner.into_bytes())
}

pub(crate) fn suffixed(p: &Path, s: &str) -> PathBuf {
    let mut o = p.as_os_str().to_owned();
    o.push(s);
    PathBuf::from(o)
}

#[test]
fn retirement_leaves_a_successor_directory_alone() {
    for at in [RetireStep::AfterUnflagLink, RetireStep::BeforeUnlink] {
        let s = Scratch::new();
        let root = s.path();
        let public = root.join("lock");
        let plan = won(prepared(root, "g").publish(&public).unwrap());
        let mut successor = None;
        let retired = plan
            .retire_with(|step| {
                if step == at {
                    successor = Some(successor_dir(&public));
                }
                GO
            })
            .unwrap();
        assert_eq!(
            retired,
            Retired {
                public: LinkOutcome::Foreign,
                private: DirOutcome::Removed
            },
            "{at:?}"
        );
        let (id, text) = successor.unwrap();
        assert_eq!(Identity::at(&public).unwrap(), id);
        assert_eq!(fs::read(public.join("owner")).unwrap(), text);
        assert_eq!(names(&public), ["owner"]);
        assert_eq!(flags(&public).unwrap() & IMM, 0);
        let moved = suffixed(&public, ".stale");
        assert_eq!(fs::read_link(&moved).unwrap(), plan.private);
        assert_eq!(flagged(root), Vec::<PathBuf>::new());
        assert_eq!(
            plan.retire().unwrap(),
            Retired {
                public: LinkOutcome::Foreign,
                private: DirOutcome::AlreadyGone
            }
        );
        fs::remove_file(moved).unwrap();
        assert_no_flags(root);
    }
}

#[test]
fn retirement_leaves_a_foreign_link_and_tolerates_a_vanished_one() {
    let elsewhere_target = |root: &Path| root.join("elsewhere");
    // The link removed by someone else after it was unflagged, before or after the name check.
    for at in [RetireStep::AfterUnflagLink, RetireStep::BeforeUnlink] {
        let s = Scratch::new();
        let root = s.path();
        let public = root.join("lock");
        let plan = won(prepared(root, "g").publish(&public).unwrap());
        let retired = plan
            .retire_with(|step| {
                if step == at {
                    fs::remove_file(&public).unwrap();
                }
                GO
            })
            .unwrap();
        assert_eq!(
            retired,
            Retired {
                public: LinkOutcome::AlreadyGone,
                private: DirOutcome::Removed
            },
            "{at:?}"
        );
        assert_gone(&plan);
        assert_no_flags(root);
    }
    // Replaced by a link to another target: never removed.
    let s = Scratch::new();
    let root = s.path();
    let public = root.join("lock");
    let plan = won(prepared(root, "g").publish(&public).unwrap());
    let retired = plan
        .retire_with(|step| {
            if step == RetireStep::AfterUnflagLink {
                fs::remove_file(&public).unwrap();
                symlink(elsewhere_target(root), &public).unwrap();
            }
            GO
        })
        .unwrap();
    assert_eq!(retired.public, LinkOutcome::Foreign);
    assert_eq!(fs::read_link(&public).unwrap(), elsewhere_target(root));
    fs::remove_file(&public).unwrap();
    // A foreign link of another target from the start: inspected and retired as foreign.
    symlink(elsewhere_target(root), &public).unwrap();
    assert_eq!(plan.inspect().unwrap().public, PublicState::Foreign);
    assert_eq!(plan.retire().unwrap().public, LinkOutcome::Foreign);
    assert_eq!(fs::read_link(&public).unwrap(), elsewhere_target(root));
    assert_no_flags(root);
}

/// An error after the link is flagged (the name's directory made unsearchable, so the last check fails): the
/// flagged link and the sealed private directory both stay, and the plan's retire removes them.
#[test]
fn an_error_after_the_flag_leaves_the_guard_to_the_plan() {
    let s = Scratch::new();
    let root = s.path();
    let names_dir = root.join("names");
    fs::create_dir(&names_dir).unwrap();
    let prep = prepared(root, "g");
    let plan = prep.plan(&names_dir.join("lock"));
    let mode = |m: u32| fs::set_permissions(&names_dir, fs::Permissions::from_mode(m)).unwrap();
    let r = prep.publish_with(&plan.public, |step| {
        if step == PublishStep::Flagged {
            mode(0o000);
        }
        GO
    });
    mode(0o755);
    match r {
        Err(FenceError::Io(e)) => assert_eq!(e.raw_os_error(), Some(libc::EACCES)),
        other => panic!("expected EACCES, got {other:?}"),
    }
    assert!(plan.inspect().unwrap().is_intact());
    assert_eq!(plan.retire().unwrap(), REMOVED);
    recover(&plan, root);
}
const PUBLISH_STEPS: [PublishStep; 3] = [
    PublishStep::Linked,
    PublishStep::Opened,
    PublishStep::Flagged,
];
const RETIRE_STEPS: [RetireStep; 7] = [
    RetireStep::BeforeUnflagLink,
    RetireStep::AfterUnflagLink,
    RetireStep::BeforeUnlink,
    RetireStep::AfterUnlink,
    RetireStep::AfterUnflagDir,
    RetireStep::AfterUnflagOwner,
    RetireStep::AfterRemoveOwner,
];

/// Recovery from the plan alone, twice.
fn recover(plan: &GuardPlan, root: &Path) {
    plan.retire().unwrap();
    assert_eq!(plan.retire().unwrap(), GONE);
    assert_gone(plan);
    let inspect = plan.inspect().unwrap();
    assert_eq!(
        (inspect.public, inspect.private),
        (PublicState::Missing, PrivateState::Missing)
    );
    assert_no_flags(root);
}

#[test]
fn a_crash_at_any_point_is_recovered_from_the_plan() {
    for at in PUBLISH_STEPS {
        let s = Scratch::new();
        let root = s.path();
        let prep = prepared(root, "g");
        let plan = prep.plan(&root.join("lock"));
        let r = prep.publish_with(&plan.public, |step| {
            if step == at {
                ControlFlow::Break(())
            } else {
                GO
            }
        });
        assert!(matches!(r, Err(FenceError::Interrupted)), "{at:?}");
        let public = plan.inspect().unwrap().public;
        let want = if at == PublishStep::Flagged {
            PublicState::OursFlagged
        } else {
            PublicState::OursUnflagged
        };
        assert_eq!(public, want, "{at:?}");
        assert_eq!(plan.inspect().unwrap().private, PrivateState::Intact);
        assert_eq!(plan.retire().unwrap(), REMOVED, "{at:?}");
        recover(&plan, root);
    }
    for at in RETIRE_STEPS {
        let s = Scratch::new();
        let root = s.path();
        let plan = won(prepared(root, "g").publish(&root.join("lock")).unwrap());
        let r = plan.retire_with(|step| {
            if step == at {
                ControlFlow::Break(())
            } else {
                GO
            }
        });
        assert!(matches!(r, Err(FenceError::Interrupted)), "{at:?}");
        recover(&plan, root);
    }
    // Before publication: created but not sealed, and sealed; no destructor runs in a crash.
    for seal in [false, true] {
        let s = Scratch::new();
        let root = s.path();
        let mut prep = Prepared::create(&root.join("g"), &guard_text()).unwrap();
        if seal {
            prep.seal().unwrap();
        }
        let plan = prep.plan(&root.join("lock"));
        std::mem::forget(prep);
        assert_eq!(
            plan.retire().unwrap(),
            Retired {
                public: LinkOutcome::AlreadyGone,
                private: DirOutcome::Removed
            }
        );
        recover(&plan, root);
    }
}

#[test]
fn only_the_immutable_flag_on_only_the_guards_entries() {
    let s = Scratch::new();
    let root = s.path();
    let public = root.join("lock");
    let mut prep = Prepared::create(&root.join("g"), &guard_text()).unwrap();
    let owner = root.join("g/owner");
    chflags(&owner, |f| f | libc::UF_NODUMP);
    prep.seal().unwrap();
    assert_eq!(flags(&owner).unwrap(), libc::UF_NODUMP | IMM);
    assert_eq!(flags(&root.join("g")).unwrap(), IMM);
    let plan = won(prep.publish(&public).unwrap());
    assert_eq!(flags(&public).unwrap(), IMM);
    assert_eq!(
        flagged(root),
        [plan.private.clone(), owner.clone(), public.clone()]
    );
    // Stopped after the owner's flag is cleared: its other flag stays.
    let r = plan.retire_with(|step| {
        if step == RetireStep::AfterUnflagOwner {
            ControlFlow::Break(())
        } else {
            GO
        }
    });
    assert!(matches!(r, Err(FenceError::Interrupted)));
    assert_eq!(flags(&owner).unwrap(), libc::UF_NODUMP);
    assert_eq!(flags(&plan.private).unwrap(), 0);
    plan.retire().unwrap();
    assert_gone(&plan);

    // An immutable foreign file at the name: lost, inspected, retired, never unflagged or changed.
    fs::write(&public, "foreign").unwrap();
    chflags(&public, |f| f | IMM);
    let prep = prepared(root, "g");
    let plan = prep.plan(&public);
    assert!(matches!(prep.publish(&public).unwrap(), Publish::Lost(_)));
    assert_eq!(plan.inspect().unwrap().public, PublicState::Foreign);
    assert_eq!(
        plan.retire().unwrap(),
        Retired {
            public: LinkOutcome::Foreign,
            private: DirOutcome::AlreadyGone
        }
    );
    assert_eq!(flags(&public).unwrap(), IMM);
    assert_eq!(fs::read(&public).unwrap(), b"foreign");
    assert_eq!(flagged(root), std::slice::from_ref(&public));
    unflag(&public);
    fs::remove_file(&public).unwrap();
    assert_no_flags(root);
}

#[test]
fn a_panic_with_a_published_guard_leaves_nothing_behind() {
    let s = Scratch::new();
    let root = s.path().to_owned();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let s = s;
        let plan = won(prepared(s.path(), "g")
            .publish(&s.path().join("lock"))
            .unwrap());
        assert!(plan.inspect().unwrap().is_intact());
        panic!("a test failing with a published guard");
    }));
    assert!(result.is_err());
    assert!(fs::symlink_metadata(&root).is_err(), "scratch root remains");
}

/// A guard and the coarse lock's acquire race for one name; exactly one wins, the loser leaves no trace. Both
/// start from one gate, each after a short spin that sweeps the head start from one side to the other.
fn guard_races_coarse_acquire(rounds: std::ops::Range<u64>) {
    let s = Scratch::new();
    let root = s.path();
    let (mut guards, mut coarse) = (0, 0);
    let spin = |micros: u64| {
        let until = Instant::now() + Duration::from_micros(micros);
        while Instant::now() < until {
            std::hint::spin_loop();
        }
    };
    let count = rounds.end - rounds.start;
    for i in rounds {
        let public = root.join(format!("lock-{i}"));
        let prep = prepared(root, &format!("g-{i}"));
        let plan = prep.plan(&public);
        let (lead_publish, lead_acquire) = (i % 25 * 8, (24 - i % 25) * 8);
        let (go_publish, go_acquire) = (Gate::new("publish"), Gate::new("acquire"));
        let (tx_publish, tx_acquire) = (go_publish.sender(), go_acquire.sender());
        let acquirer = thread::spawn({
            let public = public.clone();
            move || {
                go_acquire.wait();
                spin(lead_acquire);
                client::acquire(&public, Duration::ZERO).unwrap()
            }
        });
        let publisher = thread::spawn({
            let public = public.clone();
            move || {
                go_publish.wait();
                spin(lead_publish);
                prep.publish(&public).unwrap()
            }
        });
        tx_acquire.send(()).unwrap();
        tx_publish.send(()).unwrap();
        let published = publisher.join().unwrap();
        let acquired = acquirer.join().unwrap();
        match (published, acquired) {
            (Publish::Won(p), false) => {
                guards += 1;
                assert!(p.inspect().unwrap().is_intact());
                assert_eq!(p.retire().unwrap(), REMOVED);
            }
            (Publish::Lost(prep), true) => {
                coarse += 1;
                drop(prep);
                assert!(fs::symlink_metadata(&plan.private).is_err());
                assert!(fs::symlink_metadata(&public).unwrap().is_dir());
                client::release(&public).unwrap();
            }
            (p, a) => panic!("iteration {i}: {p:?} and {a:?}"),
        }
        assert_eq!(names(root), Vec::<String>::new(), "iteration {i}");
    }
    assert_eq!(guards + coarse, count);
    assert_no_flags(root);
}

#[test]
fn guard_races_coarse_acquire_1() {
    guard_races_coarse_acquire(0..10);
}

#[test]
fn guard_races_coarse_acquire_2() {
    guard_races_coarse_acquire(10..20);
}

#[test]
fn guard_races_coarse_acquire_3() {
    guard_races_coarse_acquire(20..30);
}

#[test]
fn guard_races_coarse_acquire_4() {
    guard_races_coarse_acquire(30..40);
}

#[test]
fn guard_races_coarse_acquire_5() {
    guard_races_coarse_acquire(40..50);
}

#[derive(Clone, Copy, Debug)]
enum Pub {
    Flagged,
    Unflagged,
    Missing,
    Dir,
    OtherLink,
}

#[derive(Clone, Copy, Debug)]
enum Priv {
    Intact,
    Unflagged,
    OwnerMissing,
    Missing,
    Replaced,
}

fn inspection_and_retirement(p: Pub) {
    use Priv as V;
    use Pub as P;
    for v in [
        V::Intact,
        V::Unflagged,
        V::OwnerMissing,
        V::Missing,
        V::Replaced,
    ] {
        let s = Scratch::new();
        let root = s.path();
        let public = root.join("lock");
        let plan = won(prepared(root, "g").publish(&public).unwrap());
        let owner = plan.private.join("owner");
        if !matches!(v, V::Intact) {
            unflag(&owner);
        }
        if matches!(v, V::OwnerMissing | V::Missing | V::Replaced) {
            unflag(&plan.private);
            fs::remove_file(&owner).unwrap();
        }
        if matches!(v, V::Missing | V::Replaced) {
            fs::remove_dir(&plan.private).unwrap();
        }
        if matches!(v, V::Replaced) {
            fs::create_dir(&plan.private).unwrap();
            fs::write(&owner, guard_text()).unwrap();
        }
        if !matches!(p, P::Flagged) {
            unflag(&public);
        }
        if matches!(p, P::Missing | P::Dir | P::OtherLink) {
            fs::remove_file(&public).unwrap();
        }
        match p {
            P::Dir => fs::create_dir(&public).unwrap(),
            P::OtherLink => symlink(root.join("elsewhere"), &public).unwrap(),
            _ => {}
        }

        let inspect = plan.inspect().unwrap();
        let (want_pub, want_link) = match p {
            P::Flagged => (PublicState::OursFlagged, LinkOutcome::Removed),
            P::Unflagged => (PublicState::OursUnflagged, LinkOutcome::Removed),
            P::Missing => (PublicState::Missing, LinkOutcome::AlreadyGone),
            P::Dir | P::OtherLink => (PublicState::Foreign, LinkOutcome::Foreign),
        };
        let (want_priv, want_dir) = match v {
            V::Intact => (PrivateState::Intact, DirOutcome::Removed),
            V::Unflagged => (PrivateState::Unflagged, DirOutcome::Removed),
            V::OwnerMissing => (PrivateState::OwnerMissing, DirOutcome::Removed),
            V::Missing => (PrivateState::Missing, DirOutcome::AlreadyGone),
            V::Replaced => (PrivateState::Replaced, DirOutcome::Replaced),
        };
        assert_eq!(
            (inspect.public, inspect.private),
            (want_pub, want_priv),
            "{p:?} {v:?}"
        );
        assert_eq!(
            inspect.is_intact(),
            matches!((p, v), (P::Flagged, V::Intact))
        );
        assert_eq!(
            plan.retire().unwrap(),
            Retired {
                public: want_link,
                private: want_dir
            },
            "{p:?} {v:?}"
        );
        match p {
            P::Dir => assert!(fs::symlink_metadata(&public).unwrap().is_dir()),
            P::OtherLink => assert_eq!(fs::read_link(&public).unwrap(), root.join("elsewhere")),
            _ => assert!(fs::symlink_metadata(&public).is_err()),
        }
        if matches!(v, V::Replaced) {
            assert_eq!(fs::read(&owner).unwrap(), guard_text());
        } else {
            assert!(fs::symlink_metadata(&plan.private).is_err());
        }
        assert_no_flags(root);
    }
}

#[test]
fn inspection_and_retirement_flagged() {
    inspection_and_retirement(Pub::Flagged);
}

#[test]
fn inspection_and_retirement_unflagged() {
    inspection_and_retirement(Pub::Unflagged);
}

#[test]
fn inspection_and_retirement_missing() {
    inspection_and_retirement(Pub::Missing);
}

#[test]
fn inspection_and_retirement_foreign_dir() {
    inspection_and_retirement(Pub::Dir);
}

#[test]
fn inspection_and_retirement_foreign_link() {
    inspection_and_retirement(Pub::OtherLink);
}

/// A foreign entry left in the private directory: retirement removes what is its own and reports the rest.
#[test]
fn retirement_reports_foreign_entries_in_the_private_directory() {
    let s = Scratch::new();
    let root = s.path();
    let plan = won(prepared(root, "g").publish(&root.join("lock")).unwrap());
    unflag(&plan.private);
    fs::write(plan.private.join("extra"), "x").unwrap();
    assert!(matches!(plan.retire(), Err(FenceError::Leftover(_))));
    assert!(fs::symlink_metadata(&plan.public).is_err());
    assert_eq!(names(&plan.private), ["extra"]);
    assert_eq!(flags(&plan.private).unwrap(), 0);
    // An owner file replaced by another one is not removed either.
    let s = Scratch::new();
    let root = s.path();
    let plan = won(prepared(root, "g").publish(&root.join("lock")).unwrap());
    let owner = plan.private.join("owner");
    unflag(&plan.private);
    unflag(&owner);
    fs::remove_file(&owner).unwrap();
    fs::write(&owner, "other").unwrap();
    assert_eq!(plan.inspect().unwrap().private, PrivateState::Replaced);
    assert!(matches!(plan.retire(), Err(FenceError::Leftover(_))));
    assert_eq!(fs::read(&owner).unwrap(), b"other");
    assert_no_flags(root);
}
