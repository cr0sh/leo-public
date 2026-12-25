//! What a run needs from the machine's kernel locks, as pure data: which hosts' GPUs it takes, what kind of
//! timed-run lock, whether it attaches to a resident weight segment.
//!
//! [`Scope::compatible`] is the hand-written rule for when two scopes may run together; a test checks it
//! against the kernel's `flock` behavior.

use serde::{Deserialize, Serialize};

/// A non-empty set of host indices (below 32), one bit per host.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostSet(u32);

impl HostSet {
    /// The hosts whose bits are set in `bits`; `None` when none.
    pub fn new(bits: u32) -> Option<Self> {
        (bits != 0).then_some(Self(bits))
    }

    /// Just host `index`; `None` when it is 32 or more.
    pub fn single(index: u32) -> Option<Self> {
        1u32.checked_shl(index).and_then(Self::new)
    }

    pub fn bits(self) -> u32 {
        self.0
    }

    pub fn contains(self, index: u32) -> bool {
        index < 32 && self.0 >> index & 1 == 1
    }

    pub fn is_disjoint(self, other: HostSet) -> bool {
        self.0 & other.0 == 0
    }

    /// The host indices, ascending.
    pub fn iter(self) -> impl Iterator<Item = u32> {
        (0..32).filter(move |i| self.contains(*i))
    }
}

/// The timed-run lock a scope wants.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Timed {
    /// None: the scope does not look at timed runs.
    None,
    /// Shared: like a check, which may run beside other checks.
    Shared,
    /// Exclusive: like a timed run, which runs beside nothing that takes the timed lock.
    Exclusive,
}

impl Timed {
    fn compatible(self, other: Timed) -> bool {
        matches!(
            (self, other),
            (Timed::None, _) | (_, Timed::None) | (Timed::Shared, Timed::Shared)
        )
    }
}

/// What a scope does with the resident weight segment of its hosts.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Shm {
    /// Nothing: the segment's files are never touched.
    #[default]
    None,
    /// Uses the segment: holds its users lock shared.
    Attach,
    /// Fills (or replaces) the segment: holds its state lock and its users lock exclusively.
    Fill,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Scope {
    pub hosts: HostSet,
    pub timed: Timed,
    pub shm: Shm,
}

impl Scope {
    /// Whether the two scopes may hold their locks at the same time: their hosts are disjoint (a GPU is
    /// exclusive) and their timed locks are compatible (none with anything, shared with shared, exclusive only
    /// with none). Using a segment never changes the answer: its locks are per host, and the host's GPU already excludes
    /// every other scope of that host.
    pub fn compatible(&self, other: &Scope) -> bool {
        self.hosts.is_disjoint(other.hosts) && self.timed.compatible(other.timed)
    }
}
