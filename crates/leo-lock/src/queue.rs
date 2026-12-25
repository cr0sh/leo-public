//! The admission queue: one ticket file per waiting request, in `<admission dir>/queue/`.
//!
//! A ticket `t.<seq, 20 digits>` holds the request's hosts, timed mode and segment use and is `flock`ed exclusively by its owner
//! for as long as the request waits. A request may take its locks only when no earlier live ticket conflicts with
//! it ([`Scope::compatible`]), which gives first-in first-out order among conflicting requests, lets requests on
//! disjoint hosts pass each other, and drops a dead waiter from the queue at once: its `flock` is gone with the
//! process.
//!
//! Creating, removing and sweeping tickets happens under the queue mutex (`<admission dir>/queue.lock`, held for
//! milliseconds, never while waiting), so a sequence number is never reused while a waiter compares against it. A
//! ticket is made as `tmp.<pid>.<n>` (exclusive create, locked, written) and renamed into place, so a visible
//! ticket is always locked unless its owner died. Readers need no mutex: a ticket is live when a fresh open cannot
//! take its lock. A waiter's poll ([`blockers`]) starts from the lowest number every time and opens no ticket past the
//! first one it has to wait for.

use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::gpu;
use crate::lease_fd::{LeaseFd, Mode, open_existing};
use crate::scope::{HostSet, Scope, Shm, Timed};

const MAGIC: &str = "leo-lease-ticket 2";
const TICKET: &str = "t.";
pub(crate) const TEMP: &str = "tmp.";
/// The longest ticket accepted.
const MAX_SIZE: u64 = 256;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) fn timed_name(t: Timed) -> &'static str {
    match t {
        Timed::None => "none",
        Timed::Shared => "shared",
        Timed::Exclusive => "exclusive",
    }
}

pub(crate) fn parse_timed(s: &str) -> Option<Timed> {
    [Timed::None, Timed::Shared, Timed::Exclusive]
        .into_iter()
        .find(|t| timed_name(*t) == s)
}

pub(crate) fn shm_name(s: Shm) -> &'static str {
    match s {
        Shm::None => "none",
        Shm::Attach => "attach",
        Shm::Fill => "fill",
    }
}

pub(crate) fn parse_shm(s: &str) -> Option<Shm> {
    [Shm::None, Shm::Attach, Shm::Fill]
        .into_iter()
        .find(|m| shm_name(*m) == s)
}

pub(crate) fn encode(scope: &Scope) -> String {
    format!(
        "{MAGIC}\nhosts {}\ntimed {}\nshm {}\n",
        scope.hosts.bits(),
        timed_name(scope.timed),
        shm_name(scope.shm)
    )
}

pub(crate) fn decode(text: &str) -> Option<Scope> {
    let mut lines = text.strip_suffix('\n')?.split('\n');
    (lines.next()? == MAGIC).then_some(())?;
    let hosts = HostSet::new(lines.next()?.strip_prefix("hosts ")?.parse().ok()?)?;
    let timed = parse_timed(lines.next()?.strip_prefix("timed ")?)?;
    let shm = parse_shm(lines.next()?.strip_prefix("shm ")?)?;
    lines
        .next()
        .is_none()
        .then_some(Scope { hosts, timed, shm })
}

pub(crate) fn ticket_name(seq: u64) -> String {
    format!("{TICKET}{seq:020}")
}

fn parse_seq(name: &str) -> Option<u64> {
    let digits = name.strip_prefix(TICKET)?;
    (digits.len() == 20 && digits.bytes().all(|b| b.is_ascii_digit()))
        .then(|| digits.parse().ok())?
}

/// A ticket found in the queue directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Listed {
    pub seq: u64,
    /// What the ticket asks for; `None` when a live ticket cannot be parsed, which conflicts with everything.
    pub scope: Option<Scope>,
    /// Its owner holds its lock. A dead ticket is ignored by readers and swept.
    pub live: bool,
}

impl Listed {
    /// Whether a request for `scope` has to wait for this (earlier) ticket.
    pub(crate) fn conflicts(&self, scope: &Scope) -> bool {
        self.live && self.scope.is_none_or(|s| !s.compatible(scope))
    }
}

fn is_dead(path: &Path) -> io::Result<Option<LeaseFd>> {
    // The probe takes the lock only when no one holds it; the caller may keep it while it unlinks.
    LeaseFd::try_lock_file(open_existing(path)?, path, Mode::Exclusive)
}

/// The tickets of `dir` by name, ascending by sequence number; temporaries and other names are skipped.
fn tickets(dir: &Path) -> io::Result<Vec<(u64, PathBuf)>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if let Some(seq) = entry.file_name().to_str().and_then(parse_seq) {
            out.push((seq, entry.path()));
        }
    }
    out.sort_by_key(|(seq, _)| *seq);
    Ok(out)
}

/// The ticket `seq` at `path` as it is now; `None` when it is gone.
fn read_ticket(seq: u64, path: &Path) -> io::Result<Option<Listed>> {
    let file = match open_existing(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    // Shared, so two readers that probe a dead ticket at once do not take each other for its owner.
    let live = !gpu::try_flock_op(&file, path, libc::LOCK_SH)?;
    let mut scope = None;
    if live {
        let mut text = String::new();
        let read = file.take(MAX_SIZE + 1).read_to_string(&mut text);
        if read.is_ok() && text.len() as u64 <= MAX_SIZE {
            scope = decode(&text);
        }
    }
    Ok(Some(Listed { seq, scope, live }))
}

/// Every ticket of `dir`, ascending by sequence number; temporaries and other names are skipped.
pub(crate) fn list(dir: &Path) -> io::Result<Vec<Listed>> {
    let mut out = Vec::new();
    for (seq, path) in tickets(dir)? {
        out.extend(read_ticket(seq, &path)?);
    }
    Ok(out)
}

/// The running check needs only the peer GPU. The first live conflict on
/// *that GPU* decides: if it needs the timed lock exclusively, no later waiter
/// can take this GPU until the check ends either. A one-of ticket covers the
/// union as usual. Refuse unknown tickets even behind an exclusive waiter.
pub(crate) fn check_blocker(
    dir: &Path,
    before: u64,
    peer: &Scope,
    all: HostSet,
) -> io::Result<Option<u64>> {
    let mut passed_exclusive = false;
    for (seq, path) in tickets(dir)? {
        if seq >= before {
            break;
        }
        let Some(ticket) = read_ticket(seq, &path)?.filter(|t| t.live) else {
            continue;
        };
        let Some(scope) = ticket.scope else {
            return Ok(Some(seq));
        };
        if scope.hosts.bits() & !all.bits() != 0
            || (scope.shm == Shm::Fill && (scope.hosts != all || scope.timed != Timed::Exclusive))
        {
            return Ok(Some(seq));
        }
        if !passed_exclusive && ticket.conflicts(peer) {
            if scope.timed != Timed::Exclusive {
                return Ok(Some(seq));
            }
            passed_exclusive = true;
        }
    }
    Ok(None)
}
/// For each of `scopes`, the first live ticket before `before` that a request for it has to wait for
/// ([`Listed::conflicts`]). Reads the tickets in order, and none past the one that settles the last scope. Keeps
/// nothing between calls: when a blocker leaves or dies, the next call finds whatever else is in the way.
pub(crate) fn blockers(dir: &Path, before: u64, scopes: &[Scope]) -> io::Result<Vec<Option<u64>>> {
    let mut out = vec![None; scopes.len()];
    for (seq, path) in tickets(dir)? {
        if seq >= before || out.iter().all(Option::is_some) {
            break;
        }
        let Some(ticket) = read_ticket(seq, &path)? else {
            continue;
        };
        for (blocker, scope) in out.iter_mut().zip(scopes) {
            if blocker.is_none() && ticket.conflicts(scope) {
                *blocker = Some(seq);
            }
        }
    }
    Ok(out)
}

/// Removes dead tickets and temporaries. Call with the queue mutex held: every temporary then belongs to a dead
/// creator.
pub(crate) fn sweep(dir: &Path) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let path = entry.path();
        let remove = if name.as_bytes().starts_with(TEMP.as_bytes()) {
            true
        } else if name.to_str().and_then(parse_seq).is_some() {
            match is_dead(&path) {
                Ok(probe) => probe.is_some(),
                Err(e) if e.kind() == io::ErrorKind::NotFound => false,
                Err(e) => return Err(e),
            }
        } else {
            false
        };
        if remove {
            match fs::remove_file(&path) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                _ => {}
            }
        }
    }
    Ok(())
}

/// A waiting request's own ticket, locked.
#[derive(Debug)]
pub(crate) struct Ticket {
    pub seq: u64,
    path: PathBuf,
    lease: LeaseFd,
}

/// Makes a ticket for `scope` after the highest sequence number present (dead ones included). Call with the queue
/// mutex held.
pub(crate) fn create(dir: &Path, scope: &Scope) -> io::Result<Ticket> {
    let mut max = 0;
    for entry in fs::read_dir(dir)? {
        if let Some(seq) = entry?.file_name().to_str().and_then(parse_seq) {
            max = max.max(seq);
        }
    }
    let seq = max
        .checked_add(1)
        .ok_or_else(|| io::Error::other("queue sequence exhausted"))?;
    let temp = dir.join(format!(
        "{TEMP}{}.{}",
        std::process::id(),
        TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let file = fs::OpenOptions::new()
        .append(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&temp)?;
    let lease = LeaseFd::try_lock_file(file, &temp, Mode::Exclusive)?
        .ok_or_else(|| io::Error::other("a new ticket was locked by someone else"))?;
    let path = dir.join(ticket_name(seq));
    let placed = (|| {
        (&mut lease.file()).write_all(encode(scope).as_bytes())?;
        fs::rename(&temp, &path)
    })();
    if let Err(e) = placed {
        let _ = fs::remove_file(&temp);
        return Err(e);
    }
    Ok(Ticket { seq, path, lease })
}

impl Ticket {
    /// Leaves the queue: closing the descriptor does it at once; the file is unlinked when `mutex_held`, else
    /// left for the next sweep.
    pub(crate) fn leave(self, mutex_held: bool) {
        let Ticket { path, lease, .. } = self;
        drop(lease);
        if mutex_held {
            let _ = fs::remove_file(path);
        }
    }
}

/// The queue mutex: `lock_file` taken without waiting; `None` when someone holds it.
pub(crate) fn try_mutex(path: &Path) -> io::Result<Option<LeaseFd>> {
    LeaseFd::try_lock_file(
        crate::lease_fd::open_lock_file(path, true)?,
        path,
        Mode::Exclusive,
    )
}
