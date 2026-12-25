//! A host's lease layout in its state dir, given explicitly ([`Layout::new`]): what the commands consult before they
//! touch a lock ([`Layout::gate`]), and the roots an admission, a verification or an anchor there is built from.
//!
//! Nothing here reads XDG, `LOCK` or leo.toml, and nothing creates anything: [`Layout::status`] only looks. With
//! neither `epoch/` nor `epoch-private/` in the state dir there is no epoch ([`Status::NoEpoch`]) unless a symbolic
//! link stands at `lock` or `dfly2-lock`, where only an epoch's guard puts one ([`Status::Orphan`]). Otherwise the
//! state is the journal's, read as [`Epoch::status`] reads it (a snapshot; see [`Gate`] for why it is enough).
//!
//! | Path | What |
//! |---|---|
//! | `<state>/epoch` | the journal directory |
//! | `<state>/epoch-private` | the guards' private directories |
//! | `<state>/lock`, `<state>/dfly2-lock` | the coarse lock names an epoch guards |
//! | `<state>/admission` | the admission queue, grant records and segment directories |
//! | `<state>/timed.lock`, `<state>/gpu.lock` | the timed-run lock and this host's GPU lock |
//! | `<state>/lease` | a remote host's lease directory (its anchors, records and claim sockets), and its epoch witness |
//! | `<state>/leases` | the lock host's advisory owner files of running leases (status only, never authority) |
//!
//! Hosts are the configuration's ranks: the lock host is local, every other host remote ([`Layout::admission`]).
//!
//! A remote host has no journal. Its witness of an epoch is its lease directory (`<state>/lease`, the anchor namespace
//! that a managed epoch's begin binds through each remote host's identity, [`Layout::anchor_roots`]): the epoch's
//! begin makes it before the journal commits, and its end removes it only after `end_epoch` fenced the host
//! (docs/leases.md section 2). [`Layout::gate`] reports no epoch only when both the journal says no epoch and the
//! lease directory is proven absent; a lease directory standing, or one whose state cannot be established, refuses.
//! A crash between a fenced end and the removal leaves the witness: the host refuses.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::admission::{Admission, AdmissionRoots, HostLock};
use crate::anchor::AnchorRoots;
use crate::boot::BootId;
use crate::epoch::{Epoch, Status};
use crate::journal::{GuardName, InvalidRoots, Phase, Roots};

/// One host's lease paths under its state dir.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    state: PathBuf,
}

/// What a lock-touching command may do, from the epoch status.
///
/// The status is a snapshot read without the journal lock. A scoped command decides again under the shared journal
/// lock, which admission takes; older clients are fenced by guards at their lock names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Gate {
    /// No epoch and no witness.
    NoEpoch,
    /// A committed epoch: only the scoped (lease) paths.
    Scoped,
    /// Anything else (a transition, a lost or orphan guard, a corrupt or unreadable state): refuse, never fall back.
    Refused(String),
}

impl Gate {
    /// [`Status::NoEpoch`] reports no epoch, [`Status::Committed`] is scoped, everything else refused.
    pub fn of(status: &Status) -> Gate {
        match status {
            Status::NoEpoch => Gate::NoEpoch,
            Status::Committed => Gate::Scoped,
            other => Gate::Refused(describe(other)),
        }
    }
}

/// The epoch as [`Layout::status`] found it: its status and, when a journal could be read, the epoch's id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochView {
    pub status: Status,
    pub id: Option<String>,
}

impl EpochView {
    /// The status as one word: `none`, `pending`, `committed`, `lost`, `orphan`, `corrupt`, `boot_changed`,
    /// `roots_mismatch` or `unreadable`.
    pub fn state(&self) -> &'static str {
        match self.status {
            Status::NoEpoch => "none",
            Status::Pending(_) => "pending",
            Status::Committed => "committed",
            Status::Lost(_) => "lost",
            Status::Orphan(_) => "orphan",
            Status::Corrupt(_) => "corrupt",
            Status::BootChanged { .. } => "boot_changed",
            Status::RootsMismatch => "roots_mismatch",
            Status::Unreadable(_) => "unreadable",
        }
    }

    /// The phase of a pending epoch: `intent`, `planned` or `ending`.
    pub fn phase(&self) -> Option<&'static str> {
        match self.status {
            Status::Pending(Phase::Intent) => Some("intent"),
            Status::Pending(Phase::Planned) => Some("planned"),
            Status::Pending(Phase::Ending) => Some("ending"),
            Status::Pending(Phase::Committed) => Some("committed"),
            _ => None,
        }
    }

    /// Why the state is not `none` or `committed`.
    pub fn detail(&self) -> Option<String> {
        match &self.status {
            Status::NoEpoch | Status::Committed => None,
            other => Some(describe(other)),
        }
    }

    pub fn gate(&self) -> Gate {
        Gate::of(&self.status)
    }
}

/// A status in words, for a refusal.
fn describe(status: &Status) -> String {
    match status {
        Status::NoEpoch => "no lease epoch".into(),
        Status::Pending(phase) => format!(
            "a lease epoch transition is pending (phase {phase:?}); it must be recovered or ended first"
        ),
        Status::Committed => "a lease epoch is committed".into(),
        Status::Lost(reports) => format!(
            "the lease epoch's guards are not intact ({} reported)",
            reports.iter().filter(|r| !r.is_intact()).count()
        ),
        Status::Orphan(name) => format!("a guard-looking link stands at {name:?} with no journal"),
        Status::Corrupt(why) => format!("the lease epoch journal is corrupt: {why}"),
        Status::BootChanged { recorded, current } => {
            format!("the lease epoch is from boot {recorded}, this is boot {current}")
        }
        Status::RootsMismatch => "the lease epoch journal records other roots".into(),
        Status::Unreadable(why) => format!("the lease epoch state is unreadable: {why}"),
    }
}

impl Layout {
    /// The layout under `state`, a host's state dir. No I/O.
    pub fn new(state: impl Into<PathBuf>) -> Layout {
        Layout {
            state: state.into(),
        }
    }

    pub fn state(&self) -> &Path {
        &self.state
    }

    pub fn journal_dir(&self) -> PathBuf {
        self.state.join("epoch")
    }

    pub fn private_dir(&self) -> PathBuf {
        self.state.join("epoch-private")
    }

    /// The coarse lock name `lock`.
    pub fn lock(&self) -> PathBuf {
        self.state.join("lock")
    }

    /// The coarse lock name `dfly2-lock`.
    pub fn dfly2_lock(&self) -> PathBuf {
        self.state.join("dfly2-lock")
    }

    pub fn admission_dir(&self) -> PathBuf {
        self.state.join("admission")
    }

    pub fn timed_lock(&self) -> PathBuf {
        self.state.join("timed.lock")
    }

    pub fn gpu_lock(&self) -> PathBuf {
        self.state.join("gpu.lock")
    }

    /// The lease directory of this host when it is a remote host of an epoch.
    pub fn lease_dir(&self) -> PathBuf {
        self.state.join("lease")
    }

    /// The lock host's advisory owner files of running leases.
    pub fn leases_dir(&self) -> PathBuf {
        self.state.join("leases")
    }

    /// The epoch's roots (the directories must exist; see [`Roots::new`]).
    pub fn roots(&self) -> Result<Roots, InvalidRoots> {
        Roots::new(
            &self.journal_dir(),
            &self.private_dir(),
            &self.lock(),
            &self.dfly2_lock(),
        )
    }

    /// The epoch of these roots in this boot.
    pub fn epoch(&self) -> Result<Epoch, String> {
        let roots = self.roots().map_err(|e| e.to_string())?;
        let boot = BootId::current().map_err(|e| format!("the boot session: {e}"))?;
        Ok(Epoch::new(roots, boot))
    }

    /// What stands now; creates nothing (see the module doc).
    pub fn status(&self) -> EpochView {
        let unreadable = |why: String| EpochView {
            status: Status::Unreadable(why),
            id: None,
        };
        let mut any = false;
        for dir in [self.journal_dir(), self.private_dir()] {
            match fs::symlink_metadata(&dir) {
                Ok(_) => any = true,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return unreadable(format!("{}: {e}", dir.display())),
            }
        }
        if !any {
            for (name, public) in [
                (GuardName::Dfly2Lock, self.dfly2_lock()),
                (GuardName::Lock, self.lock()),
            ] {
                match fs::symlink_metadata(&public) {
                    Ok(md) if md.file_type().is_symlink() => {
                        return EpochView {
                            status: Status::Orphan(name),
                            id: None,
                        };
                    }
                    Ok(_) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return unreadable(format!("{}: {e}", public.display())),
                }
            }
            return EpochView {
                status: Status::NoEpoch,
                id: None,
            };
        }
        match self.epoch() {
            // the id is read around the status: an id that changed meanwhile is not shown with a status it may not
            // belong to
            Ok(epoch) => {
                let before = epoch.journal_id();
                let status = epoch.status();
                let after = epoch.journal_id();
                EpochView {
                    status,
                    id: (before == after).then_some(after).flatten(),
                }
            }
            Err(why) => unreadable(why),
        }
    }

    /// What a command on this host may do: [`Gate::of`] the status, and no epoch only when the lease directory
    /// (the remote host's witness of an epoch, see the module doc) is also proven absent.
    pub fn gate(&self) -> Gate {
        match self.status().gate() {
            Gate::NoEpoch => match self.witness() {
                Ok(None) => Gate::NoEpoch,
                Ok(Some(why)) | Err(why) => Gate::Refused(why),
            },
            other => other,
        }
    }

    /// The remote host's witness of an epoch: `Ok(None)` when the lease directory is proven absent, `Ok(Some(why))`
    /// when anything stands at its name, `Err(why)` when that cannot be established. Creates nothing.
    pub fn witness(&self) -> Result<Option<String>, String> {
        let dir = self.lease_dir();
        match fs::symlink_metadata(&dir) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Ok(_) => Ok(Some(format!(
                "{} stands: this host may be a remote host of a lease epoch (its witness is removed only after the \
                 epoch's fenced end)",
                dir.display()
            ))),
            Err(e) => Err(format!("{}: {e}", dir.display())),
        }
    }

    /// The admission of this (the lock host's) layout over `hosts` hosts (the configuration's ranks), host
    /// `lock_host` local with this state dir's GPU lock, every other host remote.
    pub fn admission(&self, hosts: u32, lock_host: u32) -> Result<Admission, String> {
        if lock_host >= hosts {
            return Err(format!(
                "lock host {lock_host} is not one of the {hosts} hosts"
            ));
        }
        let epoch = self.epoch()?;
        let locks: Vec<HostLock> = (0..hosts)
            .map(|h| {
                if h == lock_host {
                    HostLock::Local(self.gpu_lock())
                } else {
                    HostLock::Remote
                }
            })
            .collect();
        let roots = AdmissionRoots::with_hosts(
            epoch.roots(),
            &self.admission_dir(),
            &self.timed_lock(),
            &locks,
            lock_host,
        )
        .map_err(|e| e.to_string())?;
        Ok(Admission::new(epoch, roots))
    }

    /// This (a remote host's) layout as host `host`'s anchor roots: its lease directory, which must exist, and its
    /// GPU lock.
    pub fn anchor_roots(&self, host: u32) -> Result<AnchorRoots, InvalidRoots> {
        AnchorRoots::new(host, &self.lease_dir(), &self.gpu_lock())
    }
}
