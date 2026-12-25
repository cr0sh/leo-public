//! Lease epochs against crashes at every step, older lock clients, successors, damage, other boots
//! and corrupt journals, every one in a private scratch directory.

use std::fs;
use std::ops::ControlFlow;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use crate::coarse_client as client;
use crate::epoch::Step;
use crate::fence::{PublishStep, RetireStep};
use crate::fence_tests::{flagged, names, set_age, successor_dir, suffixed, unflag};
use crate::journal::{self, GuardName, IdRec, JOURNAL, JournalStep, Phase, Record, Roots};
use crate::testutil::{Gate, Scratch, assert_no_flags, epoch_roots, flags, lock_soon, tree};
use crate::{
    BeginParams, BootId, DirOutcome, Ended, Epoch, EpochError, GuardPlan, Identity, LinkOutcome,
    PrivateState, PublicState, Recovered, Retired, Status, owner_text,
};
use leo_paths::host::hostname;

const BOOT: &str = "11111111-2222-3333-4444-555555555555";
const OTHER_BOOT: &str = "11111111-2222-3333-4444-666666666666";
const SINCE: &str = "2026-12-13T00:00:00Z";
const IMM: u32 = libc::UF_IMMUTABLE;
const GO: ControlFlow<()> = ControlFlow::Continue(());
/// A pid no process has (Darwin's pids stay below 100000): a dead holder, without spawning a child here, whose
/// `fork` could briefly hold copies of other tests' lock descriptors.
const NO_PID: i32 = 999_999;

fn id(n: u32) -> String {
    format!("{n:032x}")
}

fn params(n: u32) -> BeginParams {
    BeginParams {
        id: id(n),
        since: SINCE.into(),
    }
}

struct Fx {
    s: Scratch,
    roots: Roots,
    epoch: Epoch,
}

impl Fx {
    fn new() -> Fx {
        let s = Scratch::new();
        let roots = epoch_roots(s.path());
        let epoch = Epoch::new(roots.clone(), BootId::parse(BOOT).unwrap());
        Fx { s, roots, epoch }
    }

    fn root(&self) -> &Path {
        self.s.path()
    }

    fn public(&self, name: GuardName) -> &Path {
        self.roots.public(name)
    }

    fn other_boot(&self) -> Epoch {
        Epoch::new(self.roots.clone(), BootId::parse(OTHER_BOOT).unwrap())
    }

    fn journal(&self) -> Option<Record> {
        journal::read(self.roots.journal_dir()).unwrap()
    }

    fn phase(&self) -> Option<Phase> {
        self.journal().map(|r| r.phase)
    }

    fn journal_path(&self) -> PathBuf {
        self.roots.journal_dir().join(JOURNAL)
    }

    fn begin(&self, n: u32) -> Result<String, EpochError> {
        lock_soon(&self.epoch).begin(params(n))
    }

    fn recover(&self) -> Result<Recovered, EpochError> {
        lock_soon(&self.epoch).recover()
    }

    fn end(&self) -> Result<Ended, EpochError> {
        lock_soon(&self.epoch).end()
    }

    fn begin_at(
        &self,
        n: u32,
        mut hook: impl FnMut(Step) -> ControlFlow<()>,
    ) -> Result<String, EpochError> {
        lock_soon(&self.epoch).begin_with(params(n), crate::journal::Binding::GuardOnly, &mut hook)
    }

    fn end_at(&self, mut hook: impl FnMut(Step) -> ControlFlow<()>) -> Result<Ended, EpochError> {
        lock_soon(&self.epoch).end_with(&mut hook)
    }

    fn recover_at(
        &self,
        mut hook: impl FnMut(Step) -> ControlFlow<()>,
    ) -> Result<Recovered, EpochError> {
        lock_soon(&self.epoch).recover_with(&mut hook)
    }

    /// The plan of guard `name` of the recorded epoch.
    fn plan(&self, name: GuardName) -> GuardPlan {
        let rec = self.journal().expect("a journal");
        let g = rec.guard(name);
        GuardPlan {
            public: PathBuf::from(&g.public),
            private: PathBuf::from(&g.private),
            dir: g.dir.unwrap().into(),
            owner: g.owner.unwrap().into(),
        }
    }

    fn private(&self, n: u32, name: GuardName) -> PathBuf {
        self.roots.private(&id(n), name)
    }

    /// Nothing of any epoch is left: no journal, no names, no private directories, no temporary files, no flags.
    fn assert_clean(&self) {
        assert_eq!(self.phase(), None);
        for name in GuardName::ALL {
            assert!(
                fs::symlink_metadata(self.public(name)).is_err(),
                "{name:?} left"
            );
        }
        assert_eq!(names(self.roots.private_dir()), Vec::<String>::new());
        assert_eq!(names(self.roots.journal_dir()), ["journal.lock"]);
        assert_eq!(self.epoch.status(), Status::NoEpoch);
        assert_no_flags(self.root());
    }

    /// Both guards intact, as `status` and the kernel see them.
    fn assert_committed(&self) {
        assert_eq!(self.phase(), Some(Phase::Committed));
        assert_eq!(self.epoch.status(), Status::Committed);
        assert_ne!(self.epoch.status(), Status::NoEpoch);
        for name in GuardName::ALL {
            let plan = self.plan(name);
            assert!(plan.inspect().unwrap().is_intact(), "{name:?}");
            assert_eq!(flags(&plan.public).unwrap() & IMM, IMM);
        }
    }

    /// Ends a committed epoch and checks that nothing is left.
    fn end_clean(&self) {
        let ended = self.end().unwrap();
        for name in GuardName::ALL {
            assert_eq!(ended.get(name), REMOVED, "{name:?}");
        }
        self.assert_clean();
    }
}

const REMOVED: Retired = Retired {
    public: LinkOutcome::Removed,
    private: DirOutcome::Removed,
};

fn stop(at: Step) -> impl FnMut(Step) -> ControlFlow<()> {
    move |s| {
        if s == at { ControlFlow::Break(()) } else { GO }
    }
}

fn interrupted<T: std::fmt::Debug>(r: Result<T, EpochError>, at: Step) {
    assert!(matches!(r, Err(EpochError::Interrupted)), "{at:?}: {r:?}");
}

#[test]
fn begin_commits_both_guards_in_order_and_end_removes_them() {
    let fx = Fx::new();
    let mut seen = Vec::new();
    let got = fx
        .begin_at(1, |s| {
            // Each step sees the phase it follows.
            let phase = journal::read(fx.roots.journal_dir())
                .unwrap()
                .map(|r| r.phase);
            seen.push((s, phase));
            GO
        })
        .unwrap();
    assert_eq!(got, id(1));
    let steps: Vec<Step> = seen
        .iter()
        .map(|(s, _)| *s)
        .filter(|s| !matches!(s, Step::Write(..)))
        .collect();
    assert_eq!(steps, Step::begin());
    for (s, phase) in &seen {
        let want = match s {
            Step::Write(p, JournalStep::AfterRename | JournalStep::AfterDirSync) => Some(*p),
            Step::Write(Phase::Intent, _) => None,
            Step::Write(Phase::Planned, _) | Step::AfterIntent | Step::AfterCreate(_) => {
                Some(Phase::Intent)
            }
            Step::Write(Phase::Committed, _) => Some(Phase::Planned),
            Step::AfterCommitted => Some(Phase::Committed),
            _ => Some(Phase::Planned),
        };
        assert_eq!(*phase, want, "{s:?}");
    }
    fx.assert_committed();
    let text = owner_text(&id(1), SINCE);
    assert_eq!(
        text,
        format!(
            "purpose: upgraded lease epoch {0}; use the installed leoctl\nhost: leo-epoch\nholder: epoch-{0}\nsince: {SINCE}\n",
            id(1)
        )
    );
    for name in GuardName::ALL {
        let public = fx.public(name);
        assert_eq!(fs::read_link(public).unwrap(), fx.private(1, name));
        assert_eq!(fs::read_to_string(public.join("owner")).unwrap(), text);
    }
    assert_eq!(
        fx.plan(GuardName::Lock).private,
        fx.private(1, GuardName::Lock)
    );
    assert_ne!(
        fx.plan(GuardName::Lock).dir,
        fx.plan(GuardName::Dfly2Lock).dir
    );
    let mut seen = Vec::new();
    let ended = fx
        .end_at(|s| {
            if !matches!(s, Step::Write(..)) {
                seen.push(s);
            }
            if matches!(
                s,
                Step::Retire(GuardName::Dfly2Lock, RetireStep::BeforeUnflagLink)
            ) {
                // Ending is durable before the first flag is cleared.
                assert_eq!(
                    journal::read(fx.roots.journal_dir())
                        .unwrap()
                        .unwrap()
                        .phase,
                    Phase::Ending
                );
                assert_eq!(flags(fx.public(GuardName::Dfly2Lock)).unwrap() & IMM, IMM);
            }
            GO
        })
        .unwrap();
    assert_eq!(seen, Step::end());
    assert_eq!(
        ended,
        Ended {
            dfly2_lock: REMOVED,
            lock: REMOVED
        }
    );
    fx.assert_clean();
}

/// The coarse lock's acquire, reaper, readers and release, and plain filesystem calls, against both guards of a
/// committed epoch whose owner files are old enough that only their text and the kernel stand in the way.
#[test]
fn the_coarse_lock_cannot_take_either_name_of_a_committed_epoch() {
    let fx = Fx::new();
    fx.begin_at(1, |s| {
        if let Step::AfterCreate(name) = s {
            set_age(&fx.private(1, name).join("owner"), 120);
        }
        GO
    })
    .unwrap();
    fx.assert_committed();
    let before = tree(fx.root());
    for name in GuardName::ALL {
        let public = fx.public(name);
        // Auto takes a nested run only for a resident owner; this guard is not one.
        assert!(!client::resident(public));
        for _ in 0..2 {
            assert!(
                !client::acquire(public, Duration::from_millis(100)).unwrap(),
                "{name:?}"
            );
        }
        assert!(!client::reap(public, || {}), "{name:?}");
        assert!(client::read_owner(public).contains("holder: epoch-"));
        assert_eq!(
            client::release(public).unwrap_err().kind(),
            std::io::ErrorKind::PermissionDenied
        );
        assert!(fs::rename(public, suffixed(public, ".aside")).is_err());
        assert!(fs::remove_dir_all(public).is_err());
        assert!(fs::remove_file(public).is_err());
        assert!(fs::create_dir(public).is_err());
        assert!(fs::write(public.join("owner"), "holder: 1\n").is_err());
    }
    assert_eq!(tree(fx.root()), before);
    fx.end_clean();
}

/// A guard at `$LOCK` alone does not stop the coarse lock at `dfly2-lock`: the second guard is required.
#[test]
fn a_guard_at_lock_alone_leaves_dfly2_lock_free() {
    let s = Scratch::new();
    let roots = epoch_roots(s.path());
    let mut prep =
        crate::Prepared::create(&roots.private_dir().join("g"), b"holder: guard\n").unwrap();
    prep.seal().unwrap();
    let plan = match prep.publish(roots.public(GuardName::Lock)).unwrap() {
        crate::Publish::Won(plan) => plan,
        other => panic!("{other:?}"),
    };
    let dfly2 = roots.public(GuardName::Dfly2Lock);
    assert!(
        client::acquire(dfly2, Duration::ZERO).unwrap(),
        "dfly2-lock is free beside a $LOCK guard"
    );
    client::release(dfly2).unwrap();
    plan.retire().unwrap();
    assert_no_flags(s.path());
}

/// A crash at each step of begin: before commit, recovery rolls back to nothing; after it, the epoch stands.
/// Recovery is idempotent, and a new epoch can begin afterwards.
fn crash_begin(shard: usize) {
    for at in Step::begin().into_iter().skip(shard).step_by(6) {
        let fx = Fx::new();
        interrupted(fx.begin_at(1, stop(at)), at);
        let committed = at == Step::AfterCommitted;
        if committed {
            fx.assert_committed();
            assert_eq!(fx.recover().unwrap(), Recovered::Committed);
            assert_eq!(fx.recover().unwrap(), Recovered::Committed);
            fx.assert_committed();
            fx.end_clean();
        } else {
            let phase = fx.phase().unwrap();
            assert_eq!(fx.epoch.status(), Status::Pending(phase), "{at:?}");
            assert_ne!(fx.epoch.status(), Status::NoEpoch);
            assert!(matches!(fx.begin(2), Err(EpochError::AlreadyActive(p)) if p == phase));
            assert!(matches!(fx.end(), Err(EpochError::NotCommitted(p)) if p == phase));
            assert_eq!(fx.recover().unwrap(), Recovered::RolledBack, "{at:?}");
            fx.assert_clean();
            assert_eq!(fx.recover().unwrap(), Recovered::NothingToDo);
        }
        assert_eq!(fx.begin(2).unwrap(), id(2));
        assert_ne!(
            fx.plan(GuardName::Lock).private,
            fx.private(1, GuardName::Lock)
        );
        fx.end_clean();
    }
}

/// A crash at each step of end: recovery finishes it.
fn crash_end(shard: usize) {
    for at in Step::end().into_iter().skip(shard).step_by(17) {
        let fx = Fx::new();
        fx.begin(1).unwrap();
        interrupted(fx.end_at(stop(at)), at);
        if at == Step::AfterJournalRemoved {
            fx.assert_clean();
            assert_eq!(fx.recover().unwrap(), Recovered::NothingToDo);
        } else {
            assert_eq!(fx.epoch.status(), Status::Pending(Phase::Ending), "{at:?}");
            match fx.recover().unwrap() {
                Recovered::Ended(ended) => {
                    for name in GuardName::ALL {
                        assert_ne!(ended.get(name).public, LinkOutcome::Foreign, "{at:?}");
                    }
                }
                other => panic!("{at:?}: {other:?}"),
            }
            fx.assert_clean();
            assert_eq!(fx.recover().unwrap(), Recovered::NothingToDo);
        }
        // Or resumed by end itself.
        fx.begin(2).unwrap();
        interrupted(fx.end_at(stop(at)), at);
        if at != Step::AfterJournalRemoved {
            let steps = Step::end();
            let pos = |s| steps.iter().position(|x| *x == s).unwrap();
            let unlinked = pos(at) >= pos(Step::Retire(GuardName::Lock, RetireStep::AfterUnlink));
            let want = if unlinked {
                LinkOutcome::AlreadyGone
            } else {
                LinkOutcome::Removed
            };
            assert_eq!(fx.end().unwrap().lock.public, want, "{at:?}");
        }
        fx.assert_clean();
    }
}

impl Fx {
    /// A topology over these roots of `hosts` hosts: host 0 local (the lock host); the others remote with made-up
    /// anchors when `pad` is 0, else local with gpu lock paths `pad` bytes longer.
    fn topology(&self, hosts: u32, pad: usize) -> crate::Topology {
        let adm = self.root().join("admission");
        let _ = fs::create_dir(&adm);
        let local = |h: u32| {
            crate::HostLock::Local(
                self.root()
                    .join(format!("state/{}gpu{h}.lock", "p".repeat(pad))),
            )
        };
        let locks: Vec<_> = (0..hosts)
            .map(|h| match (h, pad) {
                (0, _) => local(h),
                (_, 0) => crate::HostLock::Remote,
                _ => local(h),
            })
            .collect();
        let anchors = (1..hosts)
            .filter(|_| pad == 0)
            .map(crate::testutil::fake_anchor)
            .collect();
        let roots = crate::AdmissionRoots::with_hosts(
            &self.roots,
            &adm,
            &self.root().join("state/timed.lock"),
            &locks,
            0,
        )
        .unwrap();
        roots.topology(anchors).unwrap()
    }

    fn begin_managed_at(
        &self,
        n: u32,
        mut hook: impl FnMut(Step) -> ControlFlow<()>,
    ) -> Result<String, EpochError> {
        let t = self.topology(2, 0);
        let mut locked = lock_soon(&self.epoch);
        locked.begin_with(
            params(n),
            crate::journal::Binding::Managed(t.rec.clone()),
            &mut hook,
        )
    }

    fn end_fenced_at(
        &self,
        mut hook: impl FnMut(Step) -> ControlFlow<()>,
    ) -> Result<Ended, EpochError> {
        lock_soon(&self.epoch).end_fenced(&mut hook)
    }
}

/// A managed epoch, committed or ending, is never ended or resumed by the local `end` or `recover`: `end` refuses
/// both, `recover` reports a committed one and refuses an ending one at every step of an interrupted end, all without
/// a change; only the fenced end (`end_epoch`'s) finishes it.
#[test]
fn a_managed_epoch_ends_only_through_the_fenced_end() {
    let fx = Fx::new();
    assert_eq!(
        lock_soon(&fx.epoch)
            .begin_managed(params(1), &fx.topology(2, 0))
            .unwrap(),
        id(1)
    );
    fx.assert_committed();
    let before = tree(fx.root());
    assert!(matches!(fx.end(), Err(EpochError::NeedsFences)));
    assert_eq!(fx.recover().unwrap(), Recovered::Committed);
    assert_eq!(tree(fx.root()), before);
    fx.end_fenced_at(|_| GO).unwrap();
    fx.assert_clean();
}

fn managed_epoch_ending(shard: usize) {
    let fx = Fx::new();
    for at in Step::end().into_iter().skip(shard).step_by(5) {
        fx.begin_managed_at(2, |_| GO).unwrap();
        interrupted(fx.end_fenced_at(stop(at)), at);
        if at == Step::AfterJournalRemoved {
            fx.assert_clean();
            continue;
        }
        assert_eq!(fx.epoch.status(), Status::Pending(Phase::Ending), "{at:?}");
        let before = tree(fx.root());
        assert!(
            matches!(fx.recover(), Err(EpochError::NeedsFences)),
            "{at:?}"
        );
        assert!(matches!(fx.end(), Err(EpochError::NeedsFences)), "{at:?}");
        assert!(matches!(
            fx.begin(3),
            Err(EpochError::AlreadyActive(Phase::Ending))
        ));
        assert_eq!(tree(fx.root()), before, "{at:?}");
        fx.end_fenced_at(|_| GO).unwrap();
        fx.assert_clean();
    }
}

/// A crash at each step of a managed begin: before commit, the local recovery rolls it back (nothing was granted);
/// at commit, the epoch stands and only the fenced end removes it.
fn crash_managed_begin(shard: usize) {
    for at in Step::begin().into_iter().skip(shard).step_by(4) {
        let fx = Fx::new();
        interrupted(fx.begin_managed_at(1, stop(at)), at);
        if at == Step::AfterCommitted {
            fx.assert_committed();
            assert_eq!(fx.recover().unwrap(), Recovered::Committed);
            assert!(matches!(fx.end(), Err(EpochError::NeedsFences)));
            fx.end_fenced_at(|_| GO).unwrap();
        } else {
            assert_eq!(fx.recover().unwrap(), Recovered::RolledBack, "{at:?}");
        }
        fx.assert_clean();
    }
}

/// A topology of other epoch roots, or one whose journal would not fit, is refused before anything is made.
#[test]
fn a_managed_begin_refuses_a_foreign_or_oversize_topology() {
    let fx = Fx::new();
    let other = Fx::new();
    let foreign = other.topology(2, 0);
    drop(lock_soon(&fx.epoch)); // makes the journal lock file
    let before = tree(fx.root());
    let e = lock_soon(&fx.epoch)
        .begin_managed(params(1), &foreign)
        .unwrap_err();
    assert!(matches!(e, EpochError::InvalidParams(_)), "{e}");
    assert_eq!(tree(fx.root()), before);
    // 32 hosts and a local path of about 2 KiB: within the roots' rules, beyond the journal's limit
    let big = fx.topology(32, 2100);
    let before = tree(fx.root());
    let e = lock_soon(&fx.epoch)
        .begin_managed(params(1), &big)
        .unwrap_err();
    assert!(
        matches!(e, EpochError::InvalidParams(ref why) if why.contains("exceed")),
        "{e}"
    );
    assert_eq!(tree(fx.root()), before);
    assert_eq!(fx.epoch.status(), Status::NoEpoch);
}

/// A crash inside each of the four journal writes: recovery acts on the version before or after it, whole.
fn crash_during_journal_write(phase: Phase) {
    for js in JournalStep::ALL {
        let fx = Fx::new();
        let at = Step::Write(phase, js);
        if phase == Phase::Ending {
            fx.begin(1).unwrap();
            interrupted(fx.end_at(stop(at)), at);
        } else {
            interrupted(fx.begin_at(1, stop(at)), at);
        }
        let renamed = matches!(js, JournalStep::AfterRename | JournalStep::AfterDirSync);
        let before = match phase {
            Phase::Intent => None,
            Phase::Planned => Some(Phase::Intent),
            Phase::Committed => Some(Phase::Planned),
            Phase::Ending => Some(Phase::Committed),
        };
        let found = if renamed { Some(phase) } else { before };
        assert_eq!(fx.phase(), found, "{at:?}");
        let r = fx.recover().unwrap();
        assert!(
            fx.roots.journal_dir().read_dir().unwrap().all(|e| !e
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".tmp."))
        );
        match found {
            None => assert_eq!(r, Recovered::NothingToDo, "{at:?}"),
            Some(Phase::Intent | Phase::Planned) => {
                assert_eq!(r, Recovered::RolledBack, "{at:?}")
            }
            Some(Phase::Committed) => {
                assert_eq!(r, Recovered::Committed, "{at:?}");
                fx.assert_committed();
                fx.end().unwrap();
            }
            Some(Phase::Ending) => assert!(matches!(r, Recovered::Ended(_)), "{at:?}"),
        }
        fx.assert_clean();
    }
}

/// The verification before commit: a guard damaged after publication is caught and everything rolled back.
#[test]
fn begin_verifies_both_guards_before_committing() {
    for name in GuardName::ALL {
        let fx = Fx::new();
        let r = fx.begin_at(1, |s| {
            if s == Step::AfterPublish(GuardName::Lock) {
                unflag(&fx.private(1, name).join("owner"));
            }
            GO
        });
        assert!(
            matches!(r, Err(EpochError::NotVerified(_))),
            "{name:?}: {r:?}"
        );
        fx.assert_clean();
    }
}

struct Reaper {
    thread: Option<thread::JoinHandle<bool>>,
    resume: std::sync::mpsc::Sender<()>,
}

impl Reaper {
    /// A reaper that read a dead holder's owner at `public` and stalls; the dead holder's lock is then removed.
    fn stall(public: &Path) -> Reaper {
        fs::create_dir(public).unwrap();
        let owner = format!("host: {}\nholder: {NO_PID}\n", hostname());
        fs::write(public.join("owner"), owner).unwrap();
        set_age(&public.join("owner"), 61);
        let read = Gate::new("reaper read the owner");
        let resume = Gate::new("reaper resumes");
        let (read_tx, resume_tx) = (read.sender(), resume.sender());
        let thread = thread::spawn({
            let public = public.to_owned();
            move || {
                client::reap(&public, || {
                    read_tx.send(()).unwrap();
                    resume.wait();
                })
            }
        });
        read.wait();
        fs::remove_dir_all(public).unwrap();
        Reaper {
            thread: Some(thread),
            resume: resume_tx,
        }
    }

    fn finish(&mut self) -> Option<bool> {
        let t = self.thread.take()?;
        self.resume.send(()).unwrap();
        Some(t.join().unwrap())
    }
}

/// The link the reaper moved aside from `public`, if any.
fn moved_link(public: &Path) -> Option<PathBuf> {
    let dir = public.parent().unwrap();
    let prefix = format!("{}.stale.", public.file_name().unwrap().to_string_lossy());
    let moved: Vec<_> = names(dir)
        .into_iter()
        .filter(|n| n.starts_with(&prefix))
        .collect();
    assert!(moved.len() <= 1, "{moved:?}");
    moved.first().map(|n| dir.join(n))
}

/// A stalled reaper resumes at each publication step of either guard: before the flag it moves the new link, and
/// begin backs out entirely; after the flag it can do nothing.
fn stalled_reaper_at_publication(shard: usize) {
    let name = GuardName::ALL[shard / 3];
    let at = [
        PublishStep::Linked,
        PublishStep::Opened,
        PublishStep::Flagged,
    ][shard % 3];
    let fx = Fx::new();
    let public = fx.public(name).to_owned();
    let mut reaper = Reaper::stall(&public);
    let mut reaped = None;
    let r = fx.begin_at(1, |s| {
        if s == Step::Publish(name, at) {
            reaped = reaper.finish();
        }
        GO
    });
    if at == PublishStep::Flagged {
        assert_eq!(reaped, Some(false), "{name:?} {at:?}");
        assert_eq!(r.unwrap(), id(1));
        assert_eq!(moved_link(&public), None);
        fx.assert_committed();
        fx.end_clean();
        return;
    }
    assert_eq!(reaped, Some(true), "{name:?} {at:?}");
    assert!(
        matches!(r, Err(EpochError::Displaced(n)) if n == name),
        "{name:?} {at:?}: {r:?}"
    );
    assert_eq!(fx.phase(), None);
    let moved = moved_link(&public).expect("the moved link");
    assert_eq!(fs::read_link(&moved).unwrap(), fx.private(1, name));
    assert_eq!(flags(&moved).unwrap() & IMM, 0);
    assert_eq!(flagged(fx.root()), Vec::<PathBuf>::new());
    // The moved link is debris for its finder; with it there, the names are still free.
    assert_eq!(fx.epoch.status(), Status::NoEpoch);
    fs::remove_file(moved).unwrap();
    fx.assert_clean();
    assert_eq!(fx.begin(2).unwrap(), id(2));
    fx.end_clean();
}

/// The coarse lock takes a name first (before begin, or between the two publications): begin rolls back, the
/// coarse lock's directory is untouched, and a retry after its release succeeds.
#[test]
fn a_coarse_holder_at_either_name_makes_begin_roll_back() {
    for name in GuardName::ALL {
        let fx = Fx::new();
        let public = fx.public(name).to_owned();
        let mut held = None;
        if name == GuardName::Dfly2Lock {
            assert!(client::acquire(&public, Duration::ZERO).unwrap());
            held = Some(());
        }
        let mut snap = None;
        let r = fx.begin_at(1, |s| {
            if s == Step::AfterPublish(GuardName::Dfly2Lock) && name == GuardName::Lock {
                assert!(client::acquire(&public, Duration::ZERO).unwrap());
                held = Some(());
            }
            if s == Step::AfterVerify {
                panic!("verified beside a coarse holder");
            }
            if held.is_some() && snap.is_none() {
                snap = Some((
                    Identity::at(&public).unwrap(),
                    fs::read(public.join("owner")).unwrap(),
                ));
            }
            GO
        });
        assert!(
            matches!(r, Err(EpochError::Contended(n)) if n == name),
            "{name:?}: {r:?}"
        );
        assert_eq!(fx.phase(), None);
        let (ino, owner) = snap.unwrap();
        assert_eq!(Identity::at(&public).unwrap(), ino);
        assert_eq!(fs::read(public.join("owner")).unwrap(), owner);
        assert_eq!(flagged(fx.root()), Vec::<PathBuf>::new());
        assert_eq!(names(fx.roots.private_dir()), Vec::<String>::new());
        for other in GuardName::ALL.into_iter().filter(|n| *n != name) {
            assert!(fs::symlink_metadata(fx.public(other)).is_err());
        }
        // A coarse lock directory at a name is the coarse lock's: no epoch.
        assert_eq!(fx.epoch.status(), Status::NoEpoch);
        held.unwrap();
        client::release(&public).unwrap();
        fx.assert_clean();
        assert_eq!(fx.begin(2).unwrap(), id(2));
        fx.end_clean();
    }
}

/// What a successor at `public` is: its identity, owner bytes and flags.
fn successor(public: &Path) -> (Identity, Vec<u8>, u32) {
    (
        Identity::at(public).unwrap(),
        fs::read(public.join("owner")).unwrap(),
        flags(public).unwrap(),
    )
}

/// Checks the successor at `public` is unchanged, that `ended` reports it, and cleans up after it.
fn check_successor(
    fx: &Fx,
    name: GuardName,
    ended: Ended,
    (id, text): (Identity, Vec<u8>),
    what: &str,
) {
    let public = fx.public(name);
    assert_eq!(ended.get(name).public, LinkOutcome::Foreign, "{what}");
    assert_eq!(successor(public), (id, text, 0), "{what}");
    assert_eq!(names(public), ["owner"]);
    assert_eq!(fx.phase(), None, "{what}");
    assert_eq!(fx.epoch.status(), Status::NoEpoch, "{what}");
    let moved = suffixed(public, ".stale");
    assert_eq!(fs::read_link(&moved).unwrap(), fx.private(1, name));
    assert_eq!(flags(&moved).unwrap() & IMM, 0);
    fs::remove_file(moved).unwrap();
    fs::remove_dir_all(public).unwrap();
    fx.assert_clean();
}

/// A reaper-like rename and a coarse mkdir take a name between the unflag and the unlink of retirement, during
/// end, during recovery of an ending epoch, or while no process runs: the successor is never touched.
fn successor_during_retirement(shard: usize) {
    let name = GuardName::ALL[shard / 2];
    let at = [RetireStep::AfterUnflagLink, RetireStep::BeforeUnlink][shard % 2];
    let what = format!("end {name:?} {at:?}");
    let fx = Fx::new();
    fx.begin(1).unwrap();
    let mut made = None;
    let ended = fx
        .end_at(|s| {
            if s == Step::Retire(name, at) {
                made = Some(successor_dir(fx.public(name)));
            }
            GO
        })
        .unwrap();
    check_successor(&fx, name, ended, made.unwrap(), &what);

    let what = format!("recover {name:?} {at:?}");
    let fx = Fx::new();
    fx.begin(1).unwrap();
    interrupted(fx.end_at(stop(Step::AfterEnding)), Step::AfterEnding);
    let mut made = None;
    let r = fx
        .recover_at(|s| {
            if s == Step::Retire(name, at) {
                made = Some(successor_dir(fx.public(name)));
            }
            GO
        })
        .unwrap();
    let Recovered::Ended(ended) = r else {
        panic!("{what}: {r:?}")
    };
    check_successor(&fx, name, ended, made.unwrap(), &what);

    let what = format!("crash then successor {name:?} {at:?}");
    let fx = Fx::new();
    fx.begin(1).unwrap();
    interrupted(
        fx.end_at(stop(Step::Retire(name, at))),
        Step::Retire(name, at),
    );
    let made = successor_dir(fx.public(name));
    assert_ne!(fx.epoch.status(), Status::NoEpoch);
    let Recovered::Ended(ended) = fx.recover().unwrap() else {
        panic!("{what}")
    };
    check_successor(&fx, name, ended, made, &what);
}

/// The damage cases after commit.
#[derive(Clone, Copy, Debug)]
enum Damage {
    UnflagDfly2Link,
    UnlinkLockLink,
    LegacyDirAtLock,
    Dfly2LinkToLockPrivate,
    SwapDfly2Private,
    RewriteLockOwner,
    RemoveBothLinks,
}

fn unlink_link(public: &Path) {
    unflag(public);
    fs::remove_file(public).unwrap();
}

fn damage(fx: &Fx, d: Damage) {
    let (a, b) = (fx.plan(GuardName::Dfly2Lock), fx.plan(GuardName::Lock));
    match d {
        Damage::UnflagDfly2Link => unflag(&a.public),
        Damage::UnlinkLockLink => unlink_link(&b.public),
        Damage::LegacyDirAtLock => {
            unlink_link(&b.public);
            fs::create_dir(&b.public).unwrap();
            fs::write(b.public.join("owner"), "holder: 1\n").unwrap();
        }
        Damage::Dfly2LinkToLockPrivate => {
            unlink_link(&a.public);
            symlink(&b.private, &a.public).unwrap();
        }
        Damage::SwapDfly2Private => {
            unflag(&a.private);
            fs::rename(&a.private, fx.root().join("aside")).unwrap();
            fs::create_dir(&a.private).unwrap();
            fs::write(a.private.join("owner"), owner_text(&id(1), SINCE)).unwrap();
        }
        Damage::RewriteLockOwner => {
            unflag(&b.private);
            unflag(&b.private.join("owner"));
            fs::write(b.private.join("owner"), owner_text(&id(1), "another time")).unwrap();
        }
        Damage::RemoveBothLinks => {
            unlink_link(&a.public);
            unlink_link(&b.public);
        }
    }
}

/// A committed epoch whose guards are damaged in any way: status says lost, recovery refuses twice without
/// changing anything, begin refuses, and end removes only this epoch's own entries.
fn damaged_committed_epoch_fails_closed(d: Damage) {
    let fx = Fx::new();
    fx.begin(1).unwrap();
    damage(&fx, d);
    let status = fx.epoch.status();
    assert!(
        matches!(&status, Status::Lost(r) if r.iter().any(|g| !g.is_intact())),
        "{d:?}: {status:?}"
    );
    assert_ne!(status, Status::NoEpoch);
    let before = tree(fx.root());
    for _ in 0..2 {
        assert!(matches!(fx.recover(), Err(EpochError::Lost(_))), "{d:?}");
        assert_eq!(tree(fx.root()), before, "{d:?}");
    }
    assert!(matches!(
        fx.begin(2),
        Err(EpochError::AlreadyActive(Phase::Committed))
    ));
    assert_eq!(tree(fx.root()), before, "{d:?}");
    let a = fx.plan(GuardName::Dfly2Lock);
    match d {
        Damage::SwapDfly2Private => {
            // Another directory at the private name: not removed, the journal stays until it is gone.
            assert!(matches!(fx.end(), Err(EpochError::Unresolved(_))), "{d:?}");
            assert_eq!(fx.phase(), Some(Phase::Ending));
            assert!(matches!(fx.end(), Err(EpochError::Unresolved(_))), "{d:?}");
            assert_eq!(
                fs::read(a.private.join("owner")).unwrap(),
                owner_text(&id(1), SINCE).into_bytes()
            );
            fs::remove_dir_all(&a.private).unwrap();
            let ended = fx.end().unwrap();
            assert_eq!(ended.dfly2_lock.private, DirOutcome::AlreadyGone);
            // The original directory, moved aside, is not followed: its owner is still sealed where it went.
            let aside = fx.root().join("aside");
            assert_eq!(flags(&aside.join("owner")).unwrap() & IMM, IMM);
            unflag(&aside.join("owner"));
            fs::remove_dir_all(aside).unwrap();
        }
        Damage::LegacyDirAtLock => {
            let ended = fx.end().unwrap();
            assert_eq!(ended.lock.public, LinkOutcome::Foreign);
            assert_eq!(
                fs::read(fx.public(GuardName::Lock).join("owner")).unwrap(),
                b"holder: 1\n"
            );
            fs::remove_dir_all(fx.public(GuardName::Lock)).unwrap();
        }
        Damage::Dfly2LinkToLockPrivate => {
            let ended = fx.end().unwrap();
            assert_eq!(ended.dfly2_lock.public, LinkOutcome::Foreign);
            // The foreign link still points into the private dir: a guard-looking orphan, refused.
            assert_eq!(fx.epoch.status(), Status::Orphan(GuardName::Dfly2Lock));
            assert!(matches!(
                fx.begin(2),
                Err(EpochError::Orphan(GuardName::Dfly2Lock))
            ));
            fs::remove_file(fx.public(GuardName::Dfly2Lock)).unwrap();
        }
        _ => {
            fx.end().unwrap();
        }
    }
    fx.assert_clean();
}

/// How to get each phase on disk.
fn reach(fx: &Fx, phase: Phase) {
    match phase {
        Phase::Intent => interrupted(
            fx.begin_at(1, stop(Step::AfterCreate(GuardName::Dfly2Lock))),
            Step::AfterIntent,
        ),
        Phase::Planned => interrupted(
            fx.begin_at(1, stop(Step::AfterPublish(GuardName::Dfly2Lock))),
            Step::AfterPlanned,
        ),
        Phase::Committed => {
            fx.begin(1).unwrap();
        }
        Phase::Ending => {
            fx.begin(1).unwrap();
            interrupted(fx.end_at(stop(Step::AfterEnding)), Step::AfterEnding);
        }
    }
    assert_eq!(fx.phase(), Some(phase));
}

/// Every operation on `epoch` refuses with `want`, changing nothing.
fn refuses(fx: &Fx, epoch: &Epoch, want: fn(&EpochError) -> bool, status: Status) {
    let before = tree(fx.root());
    assert_eq!(epoch.status(), status);
    assert_ne!(epoch.status(), Status::NoEpoch);
    let mut locked = lock_soon(epoch);
    let r = locked.recover();
    assert!(r.as_ref().is_err_and(want), "{r:?}");
    let r = locked.end();
    assert!(r.as_ref().is_err_and(want), "{r:?}");
    let r = locked.begin(params(2));
    assert!(r.as_ref().is_err_and(want), "{r:?}");
    drop(locked);
    assert_eq!(tree(fx.root()), before);
}

#[test]
fn another_boot_is_refused_in_every_phase() {
    for phase in [
        Phase::Intent,
        Phase::Planned,
        Phase::Committed,
        Phase::Ending,
    ] {
        let fx = Fx::new();
        reach(&fx, phase);
        refuses(
            &fx,
            &fx.other_boot(),
            |e| matches!(e, EpochError::BootChanged { recorded, current } if recorded == BOOT && current == OTHER_BOOT),
            Status::BootChanged {
                recorded: BOOT.into(),
                current: OTHER_BOOT.into(),
            },
        );
        // The same boot carries on.
        match fx.recover().unwrap() {
            Recovered::Committed => fx.end_clean(),
            _ => fx.assert_clean(),
        }
    }
}

#[test]
fn other_roots_are_refused() {
    let fx = Fx::new();
    reach(&fx, Phase::Committed);
    fs::create_dir(fx.root().join("private2")).unwrap();
    let other = Roots::new(
        fx.roots.journal_dir(),
        &fx.root().join("private2"),
        fx.public(GuardName::Lock),
        fx.public(GuardName::Dfly2Lock),
    )
    .unwrap();
    let epoch = Epoch::new(other, BootId::parse(BOOT).unwrap());
    refuses(
        &fx,
        &epoch,
        |e| matches!(e, EpochError::RootsMismatch),
        Status::RootsMismatch,
    );
    fx.end_clean();
    fs::remove_dir(fx.root().join("private2")).unwrap();
}

#[test]
fn a_corrupt_journal_beside_standing_guards_is_refused() {
    for phase in [Phase::Planned, Phase::Committed, Phase::Ending] {
        let fx = Fx::new();
        reach(&fx, phase);
        let good = fs::read(fx.journal_path()).unwrap();
        fs::write(fx.journal_path(), [good.clone(), b"x".to_vec()].concat()).unwrap();
        let reason = match fx.epoch.status() {
            Status::Corrupt(r) => r,
            other => panic!("{other:?}"),
        };
        refuses(
            &fx,
            &fx.epoch,
            |e| matches!(e, EpochError::Corrupt(_)),
            Status::Corrupt(reason),
        );
        fs::write(fx.journal_path(), good).unwrap();
        match fx.recover().unwrap() {
            Recovered::Committed => fx.end_clean(),
            _ => fx.assert_clean(),
        }
    }
}

#[test]
fn a_guard_looking_link_without_a_journal_is_an_orphan() {
    for name in GuardName::ALL {
        let fx = Fx::new();
        symlink(fx.roots.private_dir().join("x-lock"), fx.public(name)).unwrap();
        drop(lock_soon(&fx.epoch)); // the lock file exists from the first use on
        let before = tree(fx.root());
        assert_eq!(fx.epoch.status(), Status::Orphan(name));
        assert_ne!(fx.epoch.status(), Status::NoEpoch);
        assert!(matches!(fx.recover(), Err(EpochError::Orphan(n)) if n == name));
        assert!(matches!(fx.begin(1), Err(EpochError::Orphan(n)) if n == name));
        assert_eq!(tree(fx.root()), before);
        fs::remove_file(fx.public(name)).unwrap();
        // A link elsewhere, or a coarse lock directory, is no orphan.
        symlink(fx.root().join("elsewhere"), fx.public(name)).unwrap();
        assert_eq!(fx.epoch.status(), Status::NoEpoch);
        fs::remove_file(fx.public(name)).unwrap();
        fx.assert_clean();
    }
}

/// Rewrites the journal with `f` applied, keeping a valid frame and sequence.
fn edit_journal(fx: &Fx, f: impl FnOnce(&mut Record)) {
    let mut rec = fx.journal().unwrap();
    f(&mut rec);
    fs::write(fx.journal_path(), rec.encode()).unwrap();
}

#[test]
fn a_plan_pointing_at_a_foreign_directory_is_never_removed() {
    let fx = Fx::new();
    reach(&fx, Phase::Planned);
    let rec = fx.journal().unwrap();
    // A's recorded directory identity is now another directory's: its private dir is not the recorded one.
    let foreign: IdRec = Identity::at(fx.roots.journal_dir()).unwrap().into();
    edit_journal(&fx, |r| r.guards[0].dir = Some(foreign));
    let a_private = fx.private(1, GuardName::Dfly2Lock);
    let a_before = tree(&a_private);
    let journal_dir = tree(fx.roots.journal_dir());
    for _ in 0..2 {
        assert!(matches!(fx.recover(), Err(EpochError::Unresolved(_))));
        assert_eq!(tree(&a_private), a_before);
    }
    assert_eq!(tree(fx.roots.journal_dir()), journal_dir);
    assert_eq!(fx.phase(), Some(Phase::Planned));
    // The true record lets it finish.
    edit_journal(&fx, |r| *r = rec.clone());
    assert_eq!(fx.recover().unwrap(), Recovered::RolledBack);
    fx.assert_clean();

    // A plan naming the other guard's private path does not even parse.
    let fx = Fx::new();
    reach(&fx, Phase::Planned);
    let good = fs::read(fx.journal_path()).unwrap();
    edit_journal(&fx, |r| r.guards[0].private = r.guards[1].private.clone());
    let before = tree(fx.root());
    assert!(matches!(fx.epoch.status(), Status::Corrupt(_)));
    assert!(matches!(fx.recover(), Err(EpochError::Corrupt(_))));
    assert_eq!(tree(fx.root()), before);
    fs::write(fx.journal_path(), good).unwrap();
    assert_eq!(fx.recover().unwrap(), Recovered::RolledBack);
    fx.assert_clean();
}

#[test]
fn ids_and_private_paths_are_never_reused() {
    let fx = Fx::new();
    fx.begin(1).unwrap();
    assert!(matches!(
        fx.begin(1),
        Err(EpochError::AlreadyActive(Phase::Committed))
    ));
    fx.end_clean();
    // A leftover at a private path: refused before anything is written.
    fs::create_dir(fx.private(3, GuardName::Lock)).unwrap();
    let before = tree(fx.root());
    assert!(
        matches!(fx.begin(3), Err(EpochError::PrivateExists(p)) if p == fx.private(3, GuardName::Lock))
    );
    assert_eq!(tree(fx.root()), before);
    fs::remove_dir(fx.private(3, GuardName::Lock)).unwrap();
    // Bad parameters.
    let mut locked = lock_soon(&fx.epoch);
    for (id, since) in [("ABC", SINCE), (&id(1)[..], ""), (&id(1)[..], "two\nlines")] {
        let r = locked.begin(BeginParams {
            id: id.into(),
            since: since.into(),
        });
        assert!(
            matches!(r, Err(EpochError::InvalidParams(_))),
            "{id:?} {since:?}"
        );
    }
    drop(locked);
    fx.assert_clean();
}

/// Something foreign in a private directory: cleanup keeps the journal, repeats identically, removes nothing but
/// this epoch's, and completes once the foreign entry is gone.
#[test]
fn unresolved_cleanup_keeps_the_journal_until_resolved() {
    // Ending.
    let fx = Fx::new();
    fx.begin(1).unwrap();
    let b = fx.plan(GuardName::Lock);
    unflag(&b.private);
    let extra = b.private.join("extra");
    fs::write(&extra, "x").unwrap();
    assert!(matches!(fx.end(), Err(EpochError::Unresolved(_))));
    assert_eq!(fx.phase(), Some(Phase::Ending));
    assert_eq!(fx.epoch.status(), Status::Pending(Phase::Ending));
    let before = tree(fx.root());
    assert!(matches!(fx.end(), Err(EpochError::Unresolved(_))));
    assert!(matches!(fx.recover(), Err(EpochError::Unresolved(_))));
    assert_eq!(tree(fx.root()), before);
    assert_eq!(fs::read(&extra).unwrap(), b"x");
    assert_eq!(
        fx.plan(GuardName::Dfly2Lock).inspect().unwrap().private,
        PrivateState::Missing
    );
    assert_eq!(b.inspect().unwrap().public, PublicState::Missing);
    fs::remove_file(&extra).unwrap();
    assert!(matches!(fx.recover().unwrap(), Recovered::Ended(_)));
    fx.assert_clean();

    // Planned (not yet sealed).
    let fx = Fx::new();
    interrupted(fx.begin_at(1, stop(Step::AfterPlanned)), Step::AfterPlanned);
    let extra = fx.private(1, GuardName::Dfly2Lock).join("extra");
    fs::write(&extra, "x").unwrap();
    assert!(matches!(fx.recover(), Err(EpochError::Unresolved(_))));
    let before = tree(fx.root());
    assert!(matches!(fx.recover(), Err(EpochError::Unresolved(_))));
    assert_eq!(tree(fx.root()), before);
    assert_eq!(fx.phase(), Some(Phase::Planned));
    fs::remove_file(&extra).unwrap();
    assert_eq!(fx.recover().unwrap(), Recovered::RolledBack);
    fx.assert_clean();

    // Intent: an extra entry, an owner with other text, a flagged directory, a link at the public name.
    for case in 0..4 {
        let fx = Fx::new();
        interrupted(
            fx.begin_at(1, stop(Step::AfterCreate(GuardName::Lock))),
            Step::AfterCreate(GuardName::Lock),
        );
        let a = fx.private(1, GuardName::Dfly2Lock);
        let public = fx.public(GuardName::Lock).to_owned();
        let owner = owner_text(&id(1), SINCE);
        match case {
            0 => fs::write(a.join("extra"), "x").unwrap(),
            1 => fs::write(a.join("owner"), owner.replace("2026", "2027")).unwrap(),
            2 => crate::fence_tests::chflags(&a, |f| f | IMM),
            _ => symlink(fx.private(1, GuardName::Lock), &public).unwrap(),
        }
        let before = tree(fx.root());
        assert!(
            matches!(fx.recover(), Err(EpochError::Unresolved(_))),
            "{case}"
        );
        assert_eq!(tree(fx.root()), before, "{case}");
        assert_eq!(fx.phase(), Some(Phase::Intent));
        match case {
            0 => fs::remove_file(a.join("extra")).unwrap(),
            1 => fs::write(a.join("owner"), &owner).unwrap(),
            2 => unflag(&a),
            _ => fs::remove_file(&public).unwrap(),
        }
        assert_eq!(fx.recover().unwrap(), Recovered::RolledBack, "{case}");
        fx.assert_clean();
    }
}

/// The owner file partly written when a crash stopped `Prepared::create`: an Intent rollback removes it.
#[test]
fn an_intent_with_a_partial_owner_rolls_back() {
    let fx = Fx::new();
    interrupted(fx.begin_at(1, stop(Step::AfterIntent)), Step::AfterIntent);
    let a = fx.private(1, GuardName::Dfly2Lock);
    fs::create_dir(&a).unwrap();
    fs::write(a.join("owner"), &owner_text(&id(1), SINCE)[..10]).unwrap();
    fs::create_dir(fx.private(1, GuardName::Lock)).unwrap();
    assert_eq!(fx.recover().unwrap(), Recovered::RolledBack);
    fx.assert_clean();
}

// Rebind: a journal of an earlier boot of this host, bound to this boot after a reboot. A reboot is simulated by a
// second `Epoch` of the same roots with another boot session (as `Fx::other_boot`); machine, volume and devices are
// this machine's, measured as production measures them, and their changes are simulated by editing the journal's
// record of them (the comparison is between the two).

impl Fx {
    fn rebind(&self, epoch: &Epoch) -> Result<crate::Rebound, EpochError> {
        lock_soon(epoch).rebind()
    }

    fn rebind_at(
        &self,
        epoch: &Epoch,
        mut hook: impl FnMut(Step) -> ControlFlow<()>,
    ) -> Result<crate::Rebound, EpochError> {
        lock_soon(epoch).rebind_with(&mut hook)
    }

    /// The guards' files: everything but the journal directory.
    fn guard_trees(&self) -> Vec<std::collections::BTreeMap<PathBuf, crate::testutil::Entry>> {
        vec![
            tree(self.roots.private_dir()),
            tree(&self.root().join("state")),
        ]
    }
}

/// Finishes what a rebind left in `phase` from the new boot: an uncommitted begin is rolled back, an ending epoch
/// ended; nothing is left.
fn finish_rebound(fx: &Fx, other: &Epoch, phase: Phase) {
    let mut locked = lock_soon(other);
    match phase {
        Phase::Intent | Phase::Planned => {
            assert_eq!(
                locked.recover().unwrap(),
                Recovered::RolledBack,
                "{phase:?}"
            )
        }
        Phase::Ending => {
            locked.end().unwrap();
        }
        Phase::Committed => panic!("a rebind never commits"),
    }
    drop(locked);
    fx.assert_clean();
}

/// In every phase, a guard-only journal of another boot is rebound: same epoch, the new boot, one more version, a
/// committed one now ending and the others in their own phase, the guards untouched; the new boot then finishes it
/// with the existing recovery and end. A second rebind is refused (`SameBoot`), changing nothing.
#[test]
fn a_rebind_binds_a_journal_of_another_boot_without_committing_it() {
    for phase in [
        Phase::Intent,
        Phase::Planned,
        Phase::Committed,
        Phase::Ending,
    ] {
        let fx = Fx::new();
        reach(&fx, phase);
        let other = fx.other_boot();
        let before = fx.journal().unwrap();
        let guards = fx.guard_trees();
        let r = fx.rebind(&other).unwrap();
        let want = if phase == Phase::Committed {
            Phase::Ending
        } else {
            phase
        };
        assert_eq!(
            r,
            crate::Rebound {
                id: id(1),
                from_boot: BOOT.into(),
                phase: want,
            }
        );
        let after = fx.journal().unwrap();
        assert_eq!(
            (after.boot.as_str(), after.seq, after.phase),
            (OTHER_BOOT, before.seq + 1, want)
        );
        assert_eq!((&after.guards, &after.id), (&before.guards, &before.id));
        assert_eq!(fx.guard_trees(), guards, "{phase:?}");
        assert_eq!(other.status(), Status::Pending(want));
        assert!(matches!(fx.epoch.status(), Status::BootChanged { .. }));
        let disk = tree(fx.root());
        assert!(matches!(fx.rebind(&other), Err(EpochError::SameBoot)));
        assert_eq!(tree(fx.root()), disk);
        finish_rebound(&fx, &other, want);
    }
}

/// A managed epoch rebound from committed is ending and still needs the fenced end: the local recovery and end
/// refuse (`NeedsFences`), changing nothing.
#[test]
fn a_rebound_managed_epoch_still_needs_its_fences() {
    let fx = Fx::new();
    fx.begin_managed_at(1, |_| GO).unwrap();
    let other = fx.other_boot();
    assert_eq!(fx.rebind(&other).unwrap().phase, Phase::Ending);
    let disk = tree(fx.root());
    let mut locked = lock_soon(&other);
    assert!(matches!(locked.recover(), Err(EpochError::NeedsFences)));
    assert!(matches!(locked.end(), Err(EpochError::NeedsFences)));
    assert!(matches!(
        locked.begin(params(2)),
        Err(EpochError::AlreadyActive(Phase::Ending))
    ));
    drop(locked);
    assert_eq!(tree(fx.root()), disk);
    lock_soon(&other).end_fenced(&mut |_| GO).unwrap();
    fx.assert_clean();
}

/// The device numbers may change across a reboot: a journal whose every recorded device differs from today's (as
/// after a renumbering) is rebound, with today's device recorded.
#[test]
fn a_rebind_accepts_renumbered_devices() {
    for phase in [Phase::Planned, Phase::Committed, Phase::Ending] {
        let fx = Fx::new();
        reach(&fx, phase);
        let dev = fx.journal().unwrap().guards[0].dir.unwrap().dev;
        edit_journal(&fx, |r| {
            for g in &mut r.guards {
                g.dir.as_mut().unwrap().dev += 1;
                g.owner.as_mut().unwrap().dev += 1;
            }
        });
        let other = fx.other_boot();
        let r = fx.rebind(&other).unwrap();
        let rec = fx.journal().unwrap();
        assert!(
            rec.guards
                .iter()
                .all(|g| g.dir.unwrap().dev == dev && g.owner.unwrap().dev == dev)
        );
        finish_rebound(&fx, &other, r.phase);
    }
}

/// Every refusal changes nothing: the same boot, no journal, other roots, a corrupt journal, another machine or
/// volume than the recorded one, recorded identities on two devices, an inode that is not the recorded one, damaged
/// committed guards, and a held journal lock.
fn refused_rebind(fx: &Fx, epoch: &Epoch, want: &dyn Fn(&EpochError) -> bool, what: &str) {
    let disk = tree(fx.root());
    let r = fx.rebind(epoch);
    assert!(r.as_ref().is_err_and(want), "{what}: {r:?}");
    assert_eq!(tree(fx.root()), disk, "{what}");
}

fn unverified_reboot(e: &EpochError) -> bool {
    matches!(e, EpochError::RebootUnverified(_))
}

#[test]
fn rebind_refuses_without_a_verified_journal() {
    let fx = Fx::new();
    drop(lock_soon(&fx.epoch)); // the lock file exists from the first use on
    refused_rebind(
        &fx,
        &fx.other_boot(),
        &|e| matches!(e, EpochError::NoEpoch),
        "no journal",
    );
    reach(&fx, Phase::Committed);
    refused_rebind(
        &fx,
        &fx.epoch,
        &|e| matches!(e, EpochError::SameBoot),
        "same boot",
    );
    fs::create_dir(fx.root().join("private2")).unwrap();
    let roots2 = Roots::new(
        fx.roots.journal_dir(),
        &fx.root().join("private2"),
        fx.public(GuardName::Lock),
        fx.public(GuardName::Dfly2Lock),
    )
    .unwrap();
    let elsewhere = Epoch::new(roots2, BootId::parse(OTHER_BOOT).unwrap());
    refused_rebind(
        &fx,
        &elsewhere,
        &|e| matches!(e, EpochError::RootsMismatch),
        "other roots",
    );
    fs::remove_dir(fx.root().join("private2")).unwrap();
    let other = fx.other_boot();
    let held = lock_soon(&fx.epoch);
    let disk = tree(fx.root());
    assert!(matches!(other.lock(), Err(EpochError::Busy)));
    assert_eq!(tree(fx.root()), disk);
    drop(held);
    let good = fs::read(fx.journal_path()).unwrap();
    fs::write(fx.journal_path(), [good.clone(), b"x".to_vec()].concat()).unwrap();
    refused_rebind(
        &fx,
        &other,
        &|e| matches!(e, EpochError::Corrupt(_)),
        "corrupt",
    );
    fs::write(fx.journal_path(), &good).unwrap();
    type Change = fn(&mut Record);
    let edits: [(&str, Change); 4] = [
        ("another machine", |r| r.machine = "0".repeat(64)),
        ("another volume", |r| r.volume = "0".repeat(64)),
        ("two devices", |r| {
            r.guards[1].owner.as_mut().unwrap().dev += 1
        }),
        ("another inode", |r| {
            // an inode no recorded entry has (one more could be another guard's)
            r.guards[1].dir.as_mut().unwrap().ino = u64::MAX - 1
        }),
    ];
    for (what, edit) in edits {
        edit_journal(&fx, edit);
        let want: &dyn Fn(&EpochError) -> bool = if what == "another inode" {
            &|e| matches!(e, EpochError::Lost(_))
        } else {
            &unverified_reboot
        };
        refused_rebind(&fx, &other, want, what);
        fs::write(fx.journal_path(), &good).unwrap();
    }
    fx.end_clean();
}

#[test]
fn rebind_refuses_a_replaced_owner_during_end() {
    // an ending journal whose standing guard is not the recorded one
    let fx = Fx::new();
    reach(&fx, Phase::Ending);
    let good = fs::read(fx.journal_path()).unwrap();
    edit_journal(&fx, |r| {
        r.guards[0].owner.as_mut().unwrap().ino = u64::MAX - 1
    });
    refused_rebind(
        &fx,
        &fx.other_boot(),
        &unverified_reboot,
        "ending, another owner inode",
    );
    fs::write(fx.journal_path(), &good).unwrap();
    let other = fx.other_boot();
    fx.rebind(&other).unwrap();
    finish_rebound(&fx, &other, Phase::Ending);
}

fn rebind_refuses_damaged_epoch(d: Damage) {
    let fx = Fx::new();
    fx.begin(1).unwrap();
    damage(&fx, d);
    refused_rebind(
        &fx,
        &fx.other_boot(),
        &|e| matches!(e, EpochError::Lost(_)),
        &format!("{d:?}"),
    );
    // the old boot's damaged epoch is ended as before (see a_damaged_committed_epoch_fails_closed)
    if matches!(d, Damage::SwapDfly2Private) {
        assert!(fx.end().is_err());
        let a = fx.plan(GuardName::Dfly2Lock);
        fs::remove_dir_all(&a.private).unwrap();
        fx.end().unwrap();
        let aside = fx.root().join("aside");
        unflag(&aside.join("owner"));
        fs::remove_dir_all(aside).unwrap();
    } else {
        fx.end().unwrap();
    }
    fx.assert_clean();
}

/// A crash inside the rebind's one journal write leaves the old journal (of the old boot, committed) or the new one
/// (of this boot, ending): never a committed journal of this boot. Running it again finishes it.
#[test]
fn a_crash_inside_the_rebind_lands_on_one_side() {
    for js in JournalStep::ALL {
        let fx = Fx::new();
        reach(&fx, Phase::Committed);
        let other = fx.other_boot();
        let at = Step::Write(Phase::Ending, js);
        interrupted(fx.rebind_at(&other, stop(at)), at);
        let rec = fx.journal().unwrap();
        match (rec.boot.as_str(), rec.phase) {
            (BOOT, Phase::Committed) => {
                fx.rebind(&other).unwrap();
            }
            (OTHER_BOOT, Phase::Ending) => {
                assert!(matches!(fx.rebind(&other), Err(EpochError::SameBoot)));
            }
            other => panic!("{js:?}: {other:?}"),
        }
        finish_rebound(&fx, &other, Phase::Ending);
    }
}

/// A reboot can stop a begin or an end at any step: whatever state that step leaves is rebound and then finished
/// in the new boot (the partial states of publication and retirement among them).
fn reboot_during_begin(shard: usize) {
    for at in Step::begin().into_iter().skip(shard).step_by(4) {
        let fx = Fx::new();
        interrupted(fx.begin_at(1, stop(at)), at);
        let other = fx.other_boot();
        let r = fx.rebind(&other).unwrap_or_else(|e| panic!("{at:?}: {e}"));
        finish_rebound(&fx, &other, r.phase);
    }
}

fn reboot_during_end(shard: usize) {
    for at in Step::end().into_iter().skip(shard).step_by(6) {
        if at == Step::AfterJournalRemoved {
            continue;
        }
        let fx = Fx::new();
        fx.begin(1).unwrap();
        interrupted(fx.end_at(stop(at)), at);
        let other = fx.other_boot();
        let r = fx.rebind(&other).unwrap_or_else(|e| panic!("{at:?}: {e}"));
        assert_eq!(r.phase, Phase::Ending, "{at:?}");
        finish_rebound(&fx, &other, Phase::Ending);
    }
}

// A new hook point is covered automatically by one of the shards.
macro_rules! shards {
    ($case:ident; $($name:ident = $part:expr),+ $(,)?) => {
        $(#[test]
        fn $name() {
            $case($part);
        })+
    };
}

shards!(rebind_refuses_damaged_epoch;
    rebind_refuses_damaged_epoch_1 = Damage::UnflagDfly2Link,
    rebind_refuses_damaged_epoch_2 = Damage::UnlinkLockLink,
    rebind_refuses_damaged_epoch_3 = Damage::SwapDfly2Private,
    rebind_refuses_damaged_epoch_4 = Damage::RewriteLockOwner,
);

shards!(stalled_reaper_at_publication;
    stalled_reaper_at_publication_1 = 0,
    stalled_reaper_at_publication_2 = 1,
    stalled_reaper_at_publication_3 = 2,
    stalled_reaper_at_publication_4 = 3,
    stalled_reaper_at_publication_5 = 4,
    stalled_reaper_at_publication_6 = 5,
);

shards!(damaged_committed_epoch_fails_closed;
    damaged_committed_epoch_fails_closed_1 = Damage::UnflagDfly2Link,
    damaged_committed_epoch_fails_closed_2 = Damage::UnlinkLockLink,
    damaged_committed_epoch_fails_closed_3 = Damage::LegacyDirAtLock,
    damaged_committed_epoch_fails_closed_4 = Damage::Dfly2LinkToLockPrivate,
    damaged_committed_epoch_fails_closed_5 = Damage::SwapDfly2Private,
    damaged_committed_epoch_fails_closed_6 = Damage::RewriteLockOwner,
    damaged_committed_epoch_fails_closed_7 = Damage::RemoveBothLinks,
);

shards!(crash_begin;
    crash_at_begin_steps_1 = 0,
    crash_at_begin_steps_2 = 1,
    crash_at_begin_steps_3 = 2,
    crash_at_begin_steps_4 = 3,
    crash_at_begin_steps_5 = 4,
    crash_at_begin_steps_6 = 5,
);

shards!(crash_end;
    crash_at_end_steps_1 = 0,
    crash_at_end_steps_2 = 1,
    crash_at_end_steps_3 = 2,
    crash_at_end_steps_4 = 3,
    crash_at_end_steps_5 = 4,
    crash_at_end_steps_6 = 5,
    crash_at_end_steps_7 = 6,
    crash_at_end_steps_8 = 7,
    crash_at_end_steps_9 = 8,
    crash_at_end_steps_10 = 9,
    crash_at_end_steps_11 = 10,
    crash_at_end_steps_12 = 11,
    crash_at_end_steps_13 = 12,
    crash_at_end_steps_14 = 13,
    crash_at_end_steps_15 = 14,
    crash_at_end_steps_16 = 15,
    crash_at_end_steps_17 = 16,
);

shards!(crash_managed_begin;
    crash_at_managed_begin_steps_1 = 0,
    crash_at_managed_begin_steps_2 = 1,
    crash_at_managed_begin_steps_3 = 2,
    crash_at_managed_begin_steps_4 = 3,
);

shards!(managed_epoch_ending;
    managed_epoch_ending_requires_fenced_end_1 = 0,
    managed_epoch_ending_requires_fenced_end_2 = 1,
    managed_epoch_ending_requires_fenced_end_3 = 2,
    managed_epoch_ending_requires_fenced_end_4 = 3,
    managed_epoch_ending_requires_fenced_end_5 = 4,
);

shards!(crash_during_journal_write;
    crash_inside_intent_journal_write_lands_on_one_side = Phase::Intent,
    crash_inside_planned_journal_write_lands_on_one_side = Phase::Planned,
    crash_inside_committed_journal_write_lands_on_one_side = Phase::Committed,
    crash_inside_ending_journal_write_lands_on_one_side = Phase::Ending,
);

shards!(successor_during_retirement;
    successor_during_retirement_is_left_alone_1 = 0,
    successor_during_retirement_is_left_alone_2 = 1,
    successor_during_retirement_is_left_alone_3 = 2,
    successor_during_retirement_is_left_alone_4 = 3,
);

shards!(reboot_during_begin;
    reboot_at_begin_steps_is_rebound_and_finished_1 = 0,
    reboot_at_begin_steps_is_rebound_and_finished_2 = 1,
    reboot_at_begin_steps_is_rebound_and_finished_3 = 2,
    reboot_at_begin_steps_is_rebound_and_finished_4 = 3,
);

shards!(reboot_during_end;
    reboot_at_end_steps_is_rebound_and_finished_1 = 0,
    reboot_at_end_steps_is_rebound_and_finished_2 = 1,
    reboot_at_end_steps_is_rebound_and_finished_3 = 2,
    reboot_at_end_steps_is_rebound_and_finished_4 = 3,
    reboot_at_end_steps_is_rebound_and_finished_5 = 4,
    reboot_at_end_steps_is_rebound_and_finished_6 = 5,
);
