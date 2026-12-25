//! A lease epoch: both older lock names (`lock` and `dfly2-lock`) held by guards ([`crate::fence`]) whose every
//! step is journaled ([`crate::journal`]), so a crash at any point is finished or undone by the next process.
//!
//! Nothing here grants anything or is wired into a command; every path comes from an explicit [`Roots`].
//!
//! An epoch is guard-only ([`Locked::begin`]) or managed ([`Locked::begin_managed`]): a managed journal records the
//! admission and fence topology ([`crate::Topology`]), and only a managed epoch admits anyone, only over exactly those
//! roots. Since its grants may reach remote hosts and segments this module cannot see, a managed epoch is ended, also
//! when an end was interrupted, only by [`crate::end_epoch`] with every remote host freshly fenced: [`Locked::end`]
//! refuses it once committed and [`Locked::recover`] once ending ([`EpochError::NeedsFences`]); `recover` of a
//! committed managed epoch only reports it.
//!
//! The journal's phases and what happens between them:
//!
//! ```text
//! (none) -> Intent -> Planned -> [seal, publish dfly2-lock, publish lock, verify] -> Committed
//! Committed -> Ending -> [retire dfly2-lock, retire lock, check] -> (none)
//! ```
//!
//! - `Intent` is durable before anything is made; `Planned` (both private directories made, their identities
//!   recorded) before anything is sealed or published. Both guards are verified before `Committed` is written.
//! - `Ending` is durable before the first flag is cleared; the journal is removed only once both names are free of
//!   this epoch's guards.
//! - Recovery ([`Locked::recover`]) is a function of the recorded phase and what is found, judged by identity:
//!   before `Committed` it undoes (nothing was granted), at `Ending` it finishes, at `Committed` it changes nothing.
//!   It refuses a corrupt journal, one of another boot or other roots, a committed epoch whose guards are not
//!   intact, and a guard-looking link with no journal; it keeps the journal whenever cleanup is unresolved.
//! - A journal of another boot of this host is refused by everything above. After a reboot, [`Locked::rebind`] is
//!   the only way on: with the recorded machine and volume ([`crate::machine`]) measured again, the recorded paths
//!   and the guards' inode numbers found again, it rewrites the journal to this boot without ever making it
//!   `Committed` again: a committed epoch becomes `Ending` (non-admitting; nothing is retired yet), every other phase
//!   keeps its own. A managed epoch's remote survivors and offers may still act until the fenced end
//!   ([`crate::end_epoch`]), which is why only that end retires anything of it.
//! - Retirement removes a public name only with `unlink(2)` of this guard's own link: a successor's directory at
//!   the name is never touched, and is reported as [`LinkOutcome::Foreign`].
//!
//! Every change happens under the journal's `flock`, taken without waiting ([`Epoch::lock`]); [`Epoch::status`]
//! reads without it. Grants of the admission layer hold the same lock shared for their whole life, so
//! [`Epoch::lock`] is [`EpochError::Busy`] while any grant, queued waiter or copy of one in flight lives;
//! [`Epoch::lock_draining`] waits for them without being starved.

use std::fmt;
use std::fs;
use std::io::{self, Read};
use std::ops::ControlFlow;
use std::os::macos::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::admission::Topology;
use crate::boot::{BootId, boot_time};
use crate::fence::{DirOutcome, PublishStep, RetireStep};
use crate::journal::{
    self, Binding, GuardName, IdRec, JournalError, JournalStep, Phase, Record, Roots,
};
use crate::lease_fd::{LeaseFd, Mode, open_lock_file};
use crate::{
    FenceError, GuardPlan, Identity, Inspect, LinkOutcome, Prepared, PrivateState, PublicState,
    Publish, Retired,
};

/// The longest `since` text accepted.
const MAX_SINCE: usize = 200;

/// What a new epoch is called and since when, for its owner text.
#[derive(Clone, Debug)]
pub struct BeginParams {
    /// 32 lower-case hex digits, new for each epoch ([`random_id`]).
    pub id: String,
    /// One line of text for the owner file's `since:` line.
    pub since: String,
}

/// A new epoch id: 16 bytes from `/dev/urandom`, as hex.
pub fn random_id() -> io::Result<String> {
    let mut bytes = [0u8; 16];
    fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    Ok(hex::encode(bytes))
}

/// The owner text both guards hold. It names no numeric holder, no mode, and a host that is never a real hostname,
/// so the coarse lock's reaper never takes it for a dead holder's lock.
pub fn owner_text(id: &str, since: &str) -> String {
    format!(
        "purpose: upgraded lease epoch {id}; use the installed leoctl\nhost: leo-epoch\nholder: epoch-{id}\nsince: {since}\n"
    )
}

/// One guard as found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuardReport {
    pub name: GuardName,
    pub inspect: Inspect,
    /// The owner file is the recorded one and holds the recorded text.
    pub owner_matches: bool,
}

impl GuardReport {
    pub fn is_intact(&self) -> bool {
        self.inspect.is_intact() && self.owner_matches
    }
}

/// What [`Epoch::status`] finds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// No journal and no guard-looking link at either name (a coarse lock directory there is the coarse lock's).
    NoEpoch,
    /// A cutover was begun or is ending and has not finished: [`Locked::recover`] or [`Locked::end`] is due.
    Pending(Phase),
    /// Committed, both guards intact.
    Committed,
    /// Committed, but a guard is not intact.
    Lost(Vec<GuardReport>),
    /// No journal, but a link into the private directory at this name.
    Orphan(GuardName),
    Corrupt(String),
    BootChanged {
        recorded: String,
        current: String,
    },
    RootsMismatch,
    /// The state could not be read.
    Unreadable(String),
}

/// How both names were left by retirement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ended {
    pub dfly2_lock: Retired,
    pub lock: Retired,
}

impl Ended {
    pub fn get(&self, name: GuardName) -> Retired {
        match name {
            GuardName::Dfly2Lock => self.dfly2_lock,
            GuardName::Lock => self.lock,
        }
    }
}

/// What [`Locked::recover`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recovered {
    /// No journal and no guard: nothing to do.
    NothingToDo,
    /// A cutover that had not committed was undone and its journal removed.
    RolledBack,
    /// The epoch is committed and both guards are intact; nothing was changed.
    Committed,
    /// An ending epoch was finished and its journal removed.
    Ended(Ended),
}

/// What [`Locked::rebind`] did: the epoch `id`, written in `from_boot`, is now of this boot in `phase`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rebound {
    pub id: String,
    pub from_boot: String,
    pub phase: Phase,
}

#[derive(Debug, thiserror::Error)]
pub enum EpochError {
    #[error("another process holds the epoch journal lock")]
    Busy,
    #[error("the epoch journal is corrupt, left as it is: {0}")]
    Corrupt(String),
    #[error("the epoch journal changed under its lock: {0}")]
    Changed(String),
    #[error("the epoch journal is from boot {recorded}, this is boot {current}; nothing changed")]
    BootChanged { recorded: String, current: String },
    #[error("the epoch journal records other roots; nothing changed")]
    RootsMismatch,
    #[error("the deadline passed before the journal lock came free")]
    Timeout,
    #[error("stopped while waiting for the journal lock")]
    Stopped,
    #[error("an epoch is already in phase {0:?}; recover or end it first")]
    AlreadyActive(Phase),
    #[error("there is no epoch")]
    NoEpoch,
    #[error("the epoch is in phase {0:?}, not committed; recover rolls it back")]
    NotCommitted(Phase),
    #[error("a guard-looking link stands at {0:?} with no journal; nothing changed")]
    Orphan(GuardName),
    #[error("{0:?} is held by someone else; rolled back")]
    Contended(GuardName),
    #[error(
        "the epoch is bound to admission roots and remote hosts; only end_epoch, with every remote host fenced, ends it; nothing changed"
    )]
    NeedsFences,
    #[error("the guard at {0:?} was moved before it was flagged; rolled back")]
    Displaced(GuardName),
    #[error("{0} already exists")]
    PrivateExists(PathBuf),
    #[error("the published guards did not verify ({0}); rolled back")]
    NotVerified(String),
    #[error("the committed guards are not intact; nothing changed: {0:?}")]
    Lost(Vec<GuardReport>),
    #[error("cleanup is unresolved, the journal is kept: {0}")]
    Unresolved(String),
    #[error("invalid parameters: {0}")]
    InvalidParams(String),
    #[error(
        "the epoch journal is of this boot: this host did not reboot since it was written; nothing changed"
    )]
    SameBoot,
    #[error("the reboot is not verified ({0}); nothing changed")]
    RebootUnverified(String),
    #[error("stopped at a simulated crash point")]
    Interrupted,
    #[error(transparent)]
    Fence(FenceError),
    #[error(transparent)]
    Io(#[from] io::Error),
}

impl From<JournalError> for EpochError {
    fn from(e: JournalError) -> Self {
        match e {
            JournalError::Corrupt(s) => EpochError::Corrupt(s),
            JournalError::Changed(s) => EpochError::Changed(s),
            JournalError::Interrupted => EpochError::Interrupted,
            JournalError::Io(e) => EpochError::Io(e),
        }
    }
}

impl From<FenceError> for EpochError {
    fn from(e: FenceError) -> Self {
        match e {
            FenceError::Interrupted => EpochError::Interrupted,
            FenceError::Io(e) => EpochError::Io(e),
            e => EpochError::Fence(e),
        }
    }
}

/// Points where a test can act or stop (`Break`: as a crash would, with no cleanup).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// Inside the journal write that records this phase.
    Write(Phase, JournalStep),
    AfterIntent,
    AfterCreate(GuardName),
    AfterPlanned,
    AfterSeal(GuardName),
    Publish(GuardName, PublishStep),
    AfterPublish(GuardName),
    AfterVerify,
    AfterCommitted,
    AfterEnding,
    Retire(GuardName, RetireStep),
    AfterRetire,
    AfterJournalRemoved,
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

impl Step {
    /// Every step of [`Locked::begin`], in order, without the journal writes' inner steps.
    pub(crate) fn begin() -> Vec<Step> {
        let mut v = vec![Step::AfterIntent];
        v.extend(GuardName::ALL.map(Step::AfterCreate));
        v.push(Step::AfterPlanned);
        v.extend(GuardName::ALL.map(Step::AfterSeal));
        for name in GuardName::ALL {
            v.extend(PUBLISH_STEPS.map(|s| Step::Publish(name, s)));
            v.push(Step::AfterPublish(name));
        }
        v.extend([Step::AfterVerify, Step::AfterCommitted]);
        v
    }

    /// Every step of [`Locked::end`] from a committed epoch, in order, without the journal write's inner steps.
    pub(crate) fn end() -> Vec<Step> {
        let mut v = vec![Step::AfterEnding];
        for name in GuardName::ALL {
            v.extend(RETIRE_STEPS.map(|s| Step::Retire(name, s)));
        }
        v.extend([Step::AfterRetire, Step::AfterJournalRemoved]);
        v
    }

    /// The inner steps of the journal write of `phase`.
    pub(crate) fn writes(phase: Phase) -> Vec<Step> {
        JournalStep::ALL.map(|s| Step::Write(phase, s)).to_vec()
    }
}

/// The names of every hook point of begin (journal writes included) and of end, for the process tests.
#[doc(hidden)]
pub fn step_names() -> (Vec<String>, Vec<String>) {
    let names = |v: Vec<Step>| v.iter().map(|s| format!("{s:?}")).collect();
    let mut begin = Vec::new();
    for s in Step::begin() {
        match s {
            Step::AfterIntent => begin.extend(Step::writes(Phase::Intent)),
            Step::AfterPlanned => begin.extend(Step::writes(Phase::Planned)),
            Step::AfterCommitted => begin.extend(Step::writes(Phase::Committed)),
            _ => {}
        }
        begin.push(s);
    }
    let mut end = Step::writes(Phase::Ending);
    end.extend(Step::end());
    (names(begin), names(end))
}

type Hook<'h> = &'h mut dyn FnMut(Step) -> ControlFlow<()>;

fn step(hook: &mut dyn FnMut(Step) -> ControlFlow<()>, s: Step) -> Result<(), EpochError> {
    match hook(s) {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(()) => Err(EpochError::Interrupted),
    }
}

fn go(_: Step) -> ControlFlow<()> {
    ControlFlow::Continue(())
}

/// A lease epoch's roots and the boot it runs in.
#[derive(Clone, Debug)]
pub struct Epoch {
    roots: Roots,
    boot: BootId,
}

/// The journal lock, held: every change goes through here. Dropping it (or the process dying) releases it.
pub struct Locked<'a> {
    epoch: &'a Epoch,
    _lease: LeaseFd,
}

impl fmt::Debug for Locked<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Locked")
            .field("epoch", &self.epoch)
            .finish()
    }
}

impl Epoch {
    /// `boot` is [`BootId::current`] in production; a journal of another boot is refused.
    pub fn new(roots: Roots, boot: BootId) -> Epoch {
        Epoch { roots, boot }
    }

    pub fn roots(&self) -> &Roots {
        &self.roots
    }

    /// Takes the journal lock without waiting ([`EpochError::Busy`] when another open description holds it), and
    /// removes temporary journal versions a dead holder left.
    pub fn lock(&self) -> Result<Locked<'_>, EpochError> {
        let lease = journal::lock(self.roots.journal_dir())?.ok_or(EpochError::Busy)?;
        journal::remove_temps(self.roots.journal_dir())?;
        Ok(Locked {
            epoch: self,
            _lease: lease,
        })
    }

    /// Like [`Epoch::lock`], but waits (polling every 20 ms) until `deadline` for the shared holders (grants and
    /// queued waiters of the admission layer) to end. It holds the drain gate while it waits, so new admissions
    /// are refused as `TransitionPending` instead of starving it. `stop` is asked before each wait (true gives up).
    /// On [`EpochError::Timeout`] and [`EpochError::Stopped`] nothing stays held.
    pub fn lock_draining(
        &self,
        deadline: Instant,
        mut stop: impl FnMut() -> bool,
    ) -> Result<Locked<'_>, EpochError> {
        let dir = self.roots.journal_dir();
        let gate_path = dir.join(journal::JOURNAL_GATE);
        let mut gate = None;
        loop {
            if gate.is_none() {
                gate = LeaseFd::try_lock_file(
                    open_lock_file(&gate_path, true)?,
                    &gate_path,
                    Mode::Exclusive,
                )?;
            }
            if gate.is_some()
                && let Some(lease) = journal::lock(dir)?
            {
                journal::remove_temps(dir)?;
                return Ok(Locked {
                    epoch: self,
                    _lease: lease,
                });
            }
            if stop() {
                return Err(EpochError::Stopped);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(EpochError::Timeout);
            }
            std::thread::sleep(Duration::from_millis(20).min(left));
        }
    }

    /// The boot this epoch runs in.
    pub(crate) fn boot(&self) -> &BootId {
        &self.boot
    }

    /// The journal when the epoch is committed with both guards intact, else what [`Epoch::status`] says. The
    /// caller holds the journal lock shared, so nothing can change meanwhile.
    pub(crate) fn committed_record(&self) -> Result<Record, Status> {
        match self.status() {
            Status::Committed => {}
            other => return Err(other),
        }
        match self.read() {
            Ok(Some(rec)) => Ok(rec),
            Ok(None) => Err(Status::NoEpoch),
            Err(e) => Err(Status::Unreadable(e.to_string())),
        }
    }

    /// What stands now, read without the lock and without changing anything.
    pub fn status(&self) -> Status {
        match self.state() {
            Ok(s) => s,
            Err(EpochError::Corrupt(s)) => Status::Corrupt(s),
            Err(EpochError::RootsMismatch) => Status::RootsMismatch,
            Err(EpochError::BootChanged { recorded, current }) => {
                Status::BootChanged { recorded, current }
            }
            Err(EpochError::Orphan(name)) => Status::Orphan(name),
            Err(e) => Status::Unreadable(e.to_string()),
        }
    }

    /// The id of the epoch the journal records, when there is a journal that reads whole, of these roots and this
    /// boot; read without the lock, as [`Epoch::status`].
    pub fn journal_id(&self) -> Option<String> {
        self.read().ok().flatten().map(|rec| rec.id)
    }

    /// Reads the managed topology without taking any locks or changing disk state.
    /// It is a snapshot, not proof that the epoch is committed or bound to a caller's admission roots.
    pub fn journal_topology(&self) -> Result<Option<Topology>, EpochError> {
        Ok(self.read()?.and_then(|rec| {
            rec.topology().map(|t| Topology {
                epoch: self.roots.clone(),
                rec: t.clone(),
            })
        }))
    }

    fn state(&self) -> Result<Status, EpochError> {
        let Some(rec) = self.read()? else {
            self.check_no_orphan()?;
            return Ok(Status::NoEpoch);
        };
        if rec.phase != Phase::Committed {
            return Ok(Status::Pending(rec.phase));
        }
        let reports = self.reports(&rec)?;
        Ok(if reports.iter().all(GuardReport::is_intact) {
            Status::Committed
        } else {
            Status::Lost(reports)
        })
    }

    /// The journal, if any, checked whole and against these roots and this boot.
    pub(crate) fn read(&self) -> Result<Option<Record>, EpochError> {
        let Some(rec) = journal::read(self.roots.journal_dir())? else {
            return Ok(None);
        };
        if rec.roots.roots().ok().as_ref() != Some(&self.roots) {
            return Err(EpochError::RootsMismatch);
        }
        if BootId::parse(&rec.boot).ok().as_ref() != Some(&self.boot) {
            return Err(EpochError::BootChanged {
                recorded: rec.boot,
                current: self.boot.to_string(),
            });
        }
        Ok(Some(rec))
    }

    /// With no journal, neither public name may be a link into the private directory.
    fn check_no_orphan(&self) -> Result<(), EpochError> {
        for name in GuardName::ALL {
            let public = self.roots.public(name);
            match fs::symlink_metadata(public) {
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e.into()),
                Ok(md) if !md.file_type().is_symlink() => continue,
                Ok(_) => {}
            }
            if fs::read_link(public)?.starts_with(self.roots.private_dir()) {
                return Err(EpochError::Orphan(name));
            }
        }
        Ok(())
    }

    fn plan(&self, rec: &Record, name: GuardName) -> GuardPlan {
        let g = rec.guard(name);
        GuardPlan {
            public: PathBuf::from(&g.public),
            private: PathBuf::from(&g.private),
            dir: g.dir.expect("checked: planned").into(),
            owner: g.owner.expect("checked: planned").into(),
        }
    }

    /// Both guards as found, by the recorded identities.
    fn reports(&self, rec: &Record) -> Result<Vec<GuardReport>, EpochError> {
        GuardName::ALL
            .iter()
            .map(|&name| {
                let plan = self.plan(rec, name);
                let inspect = plan.inspect()?;
                let owner_matches = match plan.owner_bytes() {
                    Ok(b) => {
                        b.len() as u64 == rec.owner_len
                            && journal::sha256_hex(&b) == rec.owner_sha256
                    }
                    Err(FenceError::Replaced(_)) => false,
                    Err(FenceError::Io(e))
                        if e.kind() == io::ErrorKind::NotFound
                            || matches!(
                                e.raw_os_error(),
                                Some(libc::ENOTDIR | libc::ELOOP | libc::EISDIR)
                            ) =>
                    {
                        false
                    }
                    Err(e) => return Err(e.into()),
                };
                Ok(GuardReport {
                    name,
                    inspect,
                    owner_matches,
                })
            })
            .collect()
    }
}

impl Locked<'_> {
    fn roots(&self) -> &Roots {
        &self.epoch.roots
    }

    fn write(&self, rec: &Record, hook: Hook) -> Result<(), EpochError> {
        let phase = rec.phase;
        journal::write(self.roots().journal_dir(), rec, &mut |s| {
            hook(Step::Write(phase, s))
        })?;
        Ok(())
    }

    /// Publishes guards at both names and commits a guard-only epoch: it admits nothing (no admission topology is
    /// recorded), and [`Locked::end`] ends it. A single attempt that never waits: a name held by someone else rolls
    /// everything back ([`EpochError::Contended`], [`EpochError::Displaced`]) for the caller to try again. An existing
    /// journal is never repaired here ([`EpochError::AlreadyActive`]). Returns the id.
    pub fn begin(&mut self, params: BeginParams) -> Result<String, EpochError> {
        self.begin_with(params, Binding::GuardOnly, &mut go)
    }

    /// [`Locked::begin`] for a managed epoch, bound to `topology` (its admission roots and each remote host's
    /// measured anchor, [`crate::AdmissionRoots::topology`]), which must be over this epoch's roots. Only such an
    /// epoch admits, only over exactly those roots, and only [`crate::end_epoch`] ends it.
    pub fn begin_managed(
        &mut self,
        params: BeginParams,
        topology: &Topology,
    ) -> Result<String, EpochError> {
        self.begin_with(params, self.binding(topology)?, &mut go)
    }

    fn binding(&self, topology: &Topology) -> Result<Binding, EpochError> {
        if topology.epoch != *self.roots() {
            return Err(EpochError::InvalidParams(
                "the topology is of other epoch roots".into(),
            ));
        }
        Ok(Binding::Managed(topology.rec.clone()))
    }

    pub(crate) fn begin_with(
        &mut self,
        p: BeginParams,
        binding: Binding,
        hook: Hook,
    ) -> Result<String, EpochError> {
        if !journal::valid_id(&p.id) {
            return Err(EpochError::InvalidParams(format!("bad id {:?}", p.id)));
        }
        if p.since.is_empty() || p.since.len() > MAX_SINCE || p.since.chars().any(char::is_control)
        {
            return Err(EpochError::InvalidParams(format!(
                "since must be one line of at most {MAX_SINCE} bytes"
            )));
        }
        if let Some(rec) = self.epoch.read()? {
            return Err(EpochError::AlreadyActive(rec.phase));
        }
        self.epoch.check_no_orphan()?;
        for name in GuardName::ALL {
            let private = self.roots().private(&p.id, name);
            if fs::symlink_metadata(&private).is_ok() {
                return Err(EpochError::PrivateExists(private));
            }
        }
        let owner = owner_text(&p.id, &p.since).into_bytes();
        // the persistent identities a later boot's rebind must find again; measured before anything is made
        let machine = crate::machine::machine()?;
        let volume = crate::machine::volume(self.roots().private_dir())?;
        let mut rec = Record::intent(
            &p.id,
            self.epoch.boot.as_str(),
            boot_time(),
            (&machine, &volume),
            self.roots(),
            &owner,
            binding,
        );
        // The largest version this epoch will write (identities and sequence at their widest) must fit the journal,
        // or a later write would fail after something was made.
        let mut widest = rec.clone();
        widest.phase = Phase::Committed;
        widest.seq = u64::MAX;
        widest.boot_time = Some(u64::MAX);
        for (i, g) in widest.guards.iter_mut().enumerate() {
            let id = |n: u64| IdRec {
                dev: u64::MAX - n,
                ino: u64::MAX - n,
            };
            g.dir = Some(id(2 * i as u64));
            g.owner = Some(id(2 * i as u64 + 1));
        }
        if widest.encode().len() as u64 > journal::MAX_SIZE {
            return Err(EpochError::InvalidParams(format!(
                "the journal would exceed {} bytes",
                journal::MAX_SIZE
            )));
        }
        if let Err(e) = widest.check() {
            return Err(EpochError::InvalidParams(e));
        }
        self.write(&rec, hook)?;
        step(hook, Step::AfterIntent)?;

        let mut preps = Vec::new();
        for name in GuardName::ALL {
            match Prepared::create(&self.roots().private(&p.id, name), &owner) {
                Ok(mut prep) => {
                    // The journal owns cleanup from here on.
                    prep.disarm();
                    preps.push(prep);
                }
                Err(e) => return Err(self.abort(e.into())),
            }
            step(hook, Step::AfterCreate(name))?;
        }

        rec.phase = Phase::Planned;
        rec.seq += 1;
        for (g, prep) in rec.guards.iter_mut().zip(&preps) {
            let plan = prep.plan(Path::new(&g.public));
            g.dir = Some(plan.dir.into());
            g.owner = Some(plan.owner.into());
        }
        if let Err(e) = self.write(&rec, hook) {
            return Err(self.abort(e));
        }
        step(hook, Step::AfterPlanned)?;

        for (prep, name) in preps.iter_mut().zip(GuardName::ALL) {
            if let Err(e) = prep.seal() {
                return Err(self.abort(e.into()));
            }
            step(hook, Step::AfterSeal(name))?;
        }
        for (prep, name) in preps.into_iter().zip(GuardName::ALL) {
            let public = self.roots().public(name).to_owned();
            match prep.publish_with(&public, |s| hook(Step::Publish(name, s))) {
                Ok(Publish::Won(_)) => {}
                Ok(Publish::Lost(_)) => return Err(self.abort(EpochError::Contended(name))),
                Ok(Publish::Displaced(_)) => {
                    return Err(self.abort(EpochError::Displaced(name)));
                }
                Err(FenceError::Interrupted) => return Err(EpochError::Interrupted),
                Err(e) => return Err(self.abort(e.into())),
            }
            step(hook, Step::AfterPublish(name))?;
        }

        let reports = match self.epoch.reports(&rec) {
            Ok(r) => r,
            Err(e) => return Err(self.abort(e)),
        };
        if !reports.iter().all(GuardReport::is_intact) {
            return Err(self.abort(EpochError::NotVerified(format!("{reports:?}"))));
        }
        step(hook, Step::AfterVerify)?;

        rec.phase = Phase::Committed;
        rec.seq += 1;
        if let Err(e) = self.write(&rec, hook) {
            return Err(self.abort(e));
        }
        step(hook, Step::AfterCommitted)?;
        Ok(rec.id)
    }

    /// Rolls back what the journal on disk records after `cause` stopped `begin`; `cause` unless the rollback is
    /// unresolved.
    fn abort(&mut self, cause: EpochError) -> EpochError {
        if matches!(cause, EpochError::Interrupted) {
            return cause;
        }
        match self.recover() {
            Ok(Recovered::NothingToDo | Recovered::RolledBack) => cause,
            Ok(other) => EpochError::Unresolved(format!("{cause}; then found {other:?}")),
            Err(e) => EpochError::Unresolved(format!("{cause}; rollback: {e}")),
        }
    }

    /// Finishes or undoes whatever the journal records; see the module doc and [`Recovered`]. Refuses, changing
    /// nothing, a corrupt journal, one of another boot or other roots, a committed epoch whose guards are not intact
    /// ([`EpochError::Lost`]: [`Locked::end`] is the way out), an orphan guard, and a managed epoch that is ending
    /// ([`EpochError::NeedsFences`]: [`crate::end_epoch`] resumes it with fresh fences).
    pub fn recover(&mut self) -> Result<Recovered, EpochError> {
        self.recover_with(&mut go)
    }

    pub(crate) fn recover_with(&mut self, hook: Hook) -> Result<Recovered, EpochError> {
        let Some(rec) = self.epoch.read()? else {
            self.epoch.check_no_orphan()?;
            return Ok(Recovered::NothingToDo);
        };
        match rec.phase {
            Phase::Intent => {
                self.undo_intent(&rec)?;
                journal::remove(self.roots().journal_dir(), rec.seq)?;
                Ok(Recovered::RolledBack)
            }
            Phase::Planned => {
                self.retire(&rec, &mut go)?;
                Ok(Recovered::RolledBack)
            }
            Phase::Committed => {
                let reports = self.epoch.reports(&rec)?;
                if reports.iter().all(GuardReport::is_intact) {
                    Ok(Recovered::Committed)
                } else {
                    Err(EpochError::Lost(reports))
                }
            }
            Phase::Ending if rec.topology().is_some() => Err(EpochError::NeedsFences),
            Phase::Ending => Ok(Recovered::Ended(self.retire(&rec, hook)?)),
        }
    }

    /// Binds a journal of an earlier boot of this host to this boot, without admitting anyone, after a reboot of this
    /// host (the lock host). It is evidence-checked, never forced: the recorded boot must differ from this one
    /// ([`EpochError::SameBoot`] otherwise), and the persistent identities must be found again
    /// ([`EpochError::RebootUnverified`] otherwise): this machine's and the private directory's volume's fingerprints
    /// ([`crate::machine`]) equal the recorded ones, the roots are the recorded ones, every recorded guard identity
    /// was on one device, and each guard's directory and owner file that still stands has its recorded inode. The
    /// device numbers alone are rewritten (to the private directory's device now).
    ///
    /// The phase: `Committed` becomes `Ending` (both guards must be intact, else [`EpochError::Lost`]); `Ending` and
    /// `Planned` keep theirs, with the guards in a state that phase can leave (retirement removes the public link
    /// before the private directory, publication needs the private directory sealed); `Intent` keeps its own. So the
    /// epoch never commits again: a guard-only epoch is then ended by [`Locked::end`] or [`Locked::recover`], a
    /// managed one only by [`crate::end_epoch`] with every remote host fenced, and an uncommitted one is rolled back by
    /// [`Locked::recover`]. One durable journal write: a crash leaves the old journal (run it again) or the new one.
    /// Nothing else is changed, also when it refuses.
    pub fn rebind(&mut self) -> Result<Rebound, EpochError> {
        self.rebind_with(&mut go)
    }

    pub(crate) fn rebind_with(&mut self, hook: Hook) -> Result<Rebound, EpochError> {
        let rec = journal::read(self.roots().journal_dir())?.ok_or(EpochError::NoEpoch)?;
        if rec.roots.roots().ok().as_ref() != Some(self.roots()) {
            return Err(EpochError::RootsMismatch);
        }
        let recorded = BootId::parse(&rec.boot).map_err(EpochError::Corrupt)?;
        if recorded == self.epoch.boot {
            return Err(EpochError::SameBoot);
        }
        let unverified = |why: String| EpochError::RebootUnverified(why);
        let machine = crate::machine::machine()?;
        if machine != rec.machine {
            return Err(unverified(format!(
                "this machine is {}, the journal's {}",
                crate::machine::short(&machine),
                crate::machine::short(&rec.machine)
            )));
        }
        let private_dir = self.roots().private_dir();
        let volume = crate::machine::volume(private_dir)?;
        if volume != rec.volume {
            return Err(unverified(format!(
                "the volume of {} is {}, the journal's {}",
                private_dir.display(),
                crate::machine::short(&volume),
                crate::machine::short(&rec.volume)
            )));
        }
        let dev = fs::metadata(private_dir)?.st_dev();
        let mut new = rec.clone();
        let recorded_devs: Vec<u64> = rec
            .guards
            .iter()
            .flat_map(|g| [g.dir, g.owner])
            .flatten()
            .map(|i| i.dev)
            .collect();
        if recorded_devs.windows(2).any(|w| w[0] != w[1]) {
            return Err(unverified(
                "the recorded guard identities are on more than one device".into(),
            ));
        }
        for g in &mut new.guards {
            for id in [&mut g.dir, &mut g.owner].into_iter().flatten() {
                id.dev = dev;
            }
        }
        new.boot = self.epoch.boot.as_str().to_owned();
        new.boot_time = boot_time();
        new.seq += 1;
        match rec.phase {
            Phase::Intent => {}
            Phase::Committed => {
                let reports = self.epoch.reports(&new)?;
                if !reports.iter().all(GuardReport::is_intact) {
                    return Err(EpochError::Lost(reports));
                }
                new.phase = Phase::Ending;
            }
            Phase::Planned | Phase::Ending => {
                let left: Vec<GuardReport> = self
                    .epoch
                    .reports(&new)?
                    .into_iter()
                    .filter(|r| !leavable(r))
                    .collect();
                if !left.is_empty() {
                    return Err(unverified(format!(
                        "guards in a state phase {:?} does not leave: {left:?}",
                        rec.phase
                    )));
                }
            }
        }
        self.write(&new, hook)?;
        Ok(Rebound {
            id: new.id,
            from_boot: rec.boot,
            phase: new.phase,
        })
    }

    /// Ends a committed guard-only epoch (intact or not): `Ending` is made durable first, then both guards are
    /// retired by identity and the journal removed. An ending epoch is resumed. Entries that are not this epoch's are
    /// left alone and reported ([`LinkOutcome::Foreign`]). A managed epoch, committed or ending, is refused with
    /// nothing changed ([`EpochError::NeedsFences`]): only [`crate::end_epoch`] ends it.
    pub fn end(&mut self) -> Result<Ended, EpochError> {
        self.end_with(&mut go)
    }

    pub(crate) fn end_with(&mut self, hook: Hook) -> Result<Ended, EpochError> {
        self.end_inner(false, hook)
    }

    /// The end of [`crate::end_epoch`], which proved every host free (drain, segment and remote fences) under this
    /// lock: also a managed epoch.
    pub(crate) fn end_fenced(&mut self, hook: Hook) -> Result<Ended, EpochError> {
        self.end_inner(true, hook)
    }

    fn end_inner(&mut self, fenced: bool, hook: Hook) -> Result<Ended, EpochError> {
        let mut rec = self.epoch.read()?.ok_or(EpochError::NoEpoch)?;
        match rec.phase {
            Phase::Intent | Phase::Planned => Err(EpochError::NotCommitted(rec.phase)),
            Phase::Committed | Phase::Ending if rec.topology().is_some() && !fenced => {
                Err(EpochError::NeedsFences)
            }
            Phase::Committed => {
                rec.phase = Phase::Ending;
                rec.seq += 1;
                self.write(&rec, hook)?;
                step(hook, Step::AfterEnding)?;
                self.retire(&rec, hook)
            }
            Phase::Ending => self.retire(&rec, hook),
        }
    }

    /// Retires both recorded guards, checks that neither name nor private path is left with anything of this
    /// epoch, and only then removes the journal. Anything unresolved keeps the journal.
    fn retire(&mut self, rec: &Record, hook: Hook) -> Result<Ended, EpochError> {
        let mut problems = Vec::new();
        let mut out = Vec::new();
        for name in GuardName::ALL {
            let plan = self.epoch.plan(rec, name);
            match plan.retire_with(|s| hook(Step::Retire(name, s))) {
                Ok(r) => {
                    if r.private == DirOutcome::Replaced {
                        problems.push(format!(
                            "{name:?}: another entry at {}",
                            plan.private.display()
                        ));
                    }
                    out.push(r);
                }
                Err(FenceError::Interrupted) => return Err(EpochError::Interrupted),
                Err(e) => {
                    problems.push(format!("{name:?}: {e}"));
                    out.push(Retired {
                        public: LinkOutcome::Foreign,
                        private: DirOutcome::Replaced,
                    });
                }
            }
        }
        step(hook, Step::AfterRetire)?;
        for name in GuardName::ALL {
            let found = self.epoch.plan(rec, name).inspect()?;
            if !matches!(found.public, PublicState::Missing | PublicState::Foreign)
                || found.private != PrivateState::Missing
            {
                problems.push(format!("{name:?}: still {found:?}"));
            }
        }
        if !problems.is_empty() {
            return Err(EpochError::Unresolved(problems.join("; ")));
        }
        journal::remove(self.roots().journal_dir(), rec.seq)?;
        step(hook, Step::AfterJournalRemoved)?;
        Ok(Ended {
            dfly2_lock: out[0],
            lock: out[1],
        })
    }

    /// Undoes an `Intent`: nothing was published, and a private directory is removed only while it is exactly
    /// what `Prepared::create` makes (a real, unflagged directory holding at most an unflagged regular `owner` no
    /// longer than the recorded text, and that text when as long). Both are checked before either is touched.
    fn undo_intent(&mut self, rec: &Record) -> Result<(), EpochError> {
        let mut problems = Vec::new();
        let mut found = Vec::new();
        for g in &rec.guards {
            let public = Path::new(&g.public);
            let private = Path::new(&g.private);
            if fs::symlink_metadata(public).is_ok_and(|m| m.file_type().is_symlink())
                && fs::read_link(public)? == private
            {
                problems.push(format!("{:?}: a link to {} stands", g.name, g.private));
            }
            match created(private, rec) {
                Ok(Some(c)) => found.push((private, c)),
                Ok(None) => {}
                Err(why) => problems.push(format!("{:?}: {why}", g.name)),
            }
        }
        if !problems.is_empty() {
            return Err(EpochError::Unresolved(problems.join("; ")));
        }
        for (private, (dir, owner)) in found {
            if owner {
                fs::remove_file(private.join("owner"))?;
            }
            if Identity::at(private)? != dir {
                return Err(EpochError::Unresolved(format!(
                    "{} changed",
                    private.display()
                )));
            }
            fs::remove_dir(private)?;
        }
        Ok(())
    }
}

/// Whether `private` is what `Prepared::create` makes for `rec` (see [`Locked::undo_intent`]): `None` when it does
/// not exist, else its identity and whether it holds the owner file.
fn created(private: &Path, rec: &Record) -> Result<Option<(Identity, bool)>, String> {
    let err = |e: io::Error| format!("{}: {e}", private.display());
    let md = match fs::symlink_metadata(private) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(err(e)),
        Ok(md) => md,
    };
    if !md.file_type().is_dir() || md.st_flags() & libc::UF_IMMUTABLE != 0 {
        return Err(format!(
            "{} is not an unflagged directory",
            private.display()
        ));
    }
    let mut entries = Vec::new();
    for e in fs::read_dir(private).map_err(err)? {
        entries.push(e.map_err(err)?.file_name());
    }
    let owner = match &entries[..] {
        [] => false,
        [name] if name == "owner" => {
            let owner = private.join("owner");
            let md = fs::symlink_metadata(&owner).map_err(err)?;
            let ok = md.file_type().is_file()
                && md.st_flags() & libc::UF_IMMUTABLE == 0
                && md.len() <= rec.owner_len
                && (md.len() < rec.owner_len
                    || fs::read(&owner).is_ok_and(|b| journal::sha256_hex(&b) == rec.owner_sha256));
            if !ok {
                return Err(format!("{} is not the recorded owner", owner.display()));
            }
            true
        }
        _ => return Err(format!("{} holds {entries:?}", private.display())),
    };
    Ok(Some((Identity::from_metadata(&md), owner)))
}

/// [`Locked::begin`] with a hook given each step's name (as in [`step_names`]); for the process tests.
#[doc(hidden)]
pub fn begin_hooked(
    locked: &mut Locked<'_>,
    params: BeginParams,
    mut hook: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<String, EpochError> {
    locked.begin_with(params, Binding::GuardOnly, &mut |s| hook(&format!("{s:?}")))
}

/// [`Locked::begin_managed`] with a hook given each step's name (as in [`step_names`]); for the process tests.
#[doc(hidden)]
pub fn begin_managed_hooked(
    locked: &mut Locked<'_>,
    params: BeginParams,
    topology: &Topology,
    mut hook: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<String, EpochError> {
    let binding = locked.binding(topology)?;
    locked.begin_with(params, binding, &mut |s| hook(&format!("{s:?}")))
}

/// [`Locked::end`] with a hook given each step's name; for the process tests.
#[doc(hidden)]
pub fn end_hooked(
    locked: &mut Locked<'_>,
    mut hook: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<Ended, EpochError> {
    locked.end_with(&mut |s| hook(&format!("{s:?}")))
}

/// [`Locked::rebind`] with a hook given each step's name (its journal write's, as in [`step_names`]); for the process
/// tests.
#[doc(hidden)]
pub fn rebind_hooked(
    locked: &mut Locked<'_>,
    mut hook: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<Rebound, EpochError> {
    locked.rebind_with(&mut |s| hook(&format!("{s:?}")))
}

/// Whether a guard found by a rebind of a `Planned` or `Ending` journal is in a state that phase can leave: the
/// private directory and its owner the recorded ones (or already removed), and while this guard's link stands at the
/// public name the private directory still sealed (publication seals first; retirement unlinks first).
fn leavable(r: &GuardReport) -> bool {
    let linked = matches!(
        r.inspect.public,
        PublicState::OursFlagged | PublicState::OursUnflagged
    );
    match r.inspect.private {
        PrivateState::Intact => r.owner_matches,
        PrivateState::Unflagged => r.owner_matches && !linked,
        PrivateState::OwnerMissing | PrivateState::Missing => !linked,
        PrivateState::Replaced => false,
    }
}
