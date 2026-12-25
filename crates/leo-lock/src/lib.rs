//! Scoped admission under a committed lease epoch.
//!
//! GPU test processes hold the machine-wide [`gpu_lock_path`] and respect a memory floor ([`test_gpu`]);
//! checks hold [`timed_lock_path`] shared and timed grants hold it exclusively.
//!
//! A lease epoch ([`Epoch`]) holds both older lock names (`lock` and `dfly2-lock`) with journaled guards that a
//! later process finishes or undoes after a crash; it takes explicit roots. Only a managed epoch
//! ([`Locked::begin_managed`]), whose journal records its admission and fence [`Topology`], admits anyone, and only
//! a fenced end ([`end_epoch`] or [`end_epoch_rebooted`]) ends it. `leoctl epoch` provides the lifecycle
//! commands. After a reboot a journal of the earlier boot is only ever ended: [`Locked::rebind`] binds it to
//! this boot without committing it (the recorded machine and volume fingerprints, paths and inode numbers
//! found again); [`end_epoch_rebooted`] fences a remote host in its recorded identity in a new boot.
//!
//! [`Admission`] admits runs that need only the hosts' kernel locks (shm none) fairly, over explicit roots: a ticket
//! queue per conflict, all-or-nothing lock taking (timed lock, then GPU locks ascending), a grant that holds the
//! epoch's journal lock shared so the epoch cannot end beneath it, descriptors a child inherits to keep the lease
//! past its launcher, and [`verify`] / [`nested`] for what a process under a grant can prove and may nest. A remote
//! host's part of a grant is held by an anchor there ([`serve`]), reached over a byte stream ([`AnchorLink`], in
//! production a [`PipeStream`] over ssh), and handed to one `lease-exec` process at a time over that host's own Unix
//! socket ([`Grant::offer`], [`claim`], [`verify_remote`]); [`end_epoch`] ends an epoch only with every host's segment
//! free and every remote host fenced empty. [`Admission::admit_segment`] / [`Admission::admit_segment_remote`]
//! attach to a live segment generation or fill a new one; its [`ResidentPart`]s (from [`Grant::into_residents`] on
//! the lock host, [`Claimed::into_resident`] on a remote host) publish it and drain it for scoped `leoctl hold`.
//!
//! [`Layout`] is a host's lease layout in its state dir: the commands' [`Gate`] and the roots of its admission and
//! anchors. See `docs/leases.md` sections 2 and 5.

mod admission;
#[cfg(test)]
mod admission_tests;
mod anchor;
#[cfg(test)]
mod anchor_tests;
mod authority;
#[cfg(test)]
mod authority_tests;
mod boot;
mod broker;
#[cfg(test)]
mod broker_tests;
#[cfg(test)]
mod coarse_client;
mod dirfd;
mod epoch;
#[cfg(test)]
mod epoch_tests;
mod fence;
#[cfg(test)]
mod fence_tests;
mod identity;
mod journal;
#[cfg(test)]
mod journal_tests;
mod lease_exec;
#[cfg(test)]
mod lease_exec_tests;
mod lease_fd;
#[cfg(test)]
mod lease_fd_tests;
mod machine;
mod queue;
#[cfg(test)]
mod queue_tests;
#[cfg(test)]
mod remote_segment_tests;
mod scope;
#[cfg(test)]
mod scope_tests;
mod site;
#[cfg(test)]
mod site_tests;
mod stream;
#[cfg(test)]
mod stream_tests;

mod segment;
#[cfg(test)]
mod segment_tests;
#[cfg(test)]
mod testutil;
mod wire;
#[cfg(test)]
mod wire_tests;

pub use admission::{
    Admission, AdmissionError, AdmissionRoots, Grant, GrantInfo, GrantSummary, HostLock, OneOf,
    SegmentRequest, Topology,
};
#[doc(hidden)]
pub use admission::{QueueEntry, admit_step_names, remote_step_names, segment_admit_step_names};
pub use anchor::{AnchorError, AnchorRoots, serve};
#[doc(hidden)]
pub use anchor::{anchor_step_names, serve_hooked};
pub use authority::{
    Authority, AuthorityError, FD_OFFER, FD_SHM, LEASE_ENV, Nested, NestedDecision, OFFER_ENV,
    lease_gpu, nested, verify,
};
pub use boot::{BootId, os_build};
#[doc(hidden)]
pub use broker::end_epoch_hooked;
pub use broker::{
    AnchorLink, EndError, Handoff, Offer, RemoteError, end_epoch, end_epoch_rebooted,
};
pub use epoch::{
    BeginParams, Ended, Epoch, EpochError, GuardReport, Locked, Rebound, Recovered, Status,
    owner_text, random_id,
};
#[doc(hidden)]
pub use epoch::{begin_hooked, begin_managed_hooked, end_hooked, rebind_hooked, step_names};
pub use fence::{
    DirOutcome, FenceError, GuardPlan, Inspect, LinkOutcome, Prepared, PrivateState, PublicState,
    Publish, Retired,
};
pub use identity::Identity;
pub use journal::{GuardName, InvalidRoots, Phase, Roots};
pub use lease_exec::{ClaimError, Claimed, RemoteAuthority, claim, verify_remote};
#[doc(hidden)]
pub use lease_exec::{claim_hooked, exec_step_names};
#[doc(hidden)]
pub use lease_fd::inherit_fd_as;
pub use lease_fd::{LeaseFd, Mode, inherit_copy_as};
#[doc(hidden)]
pub use lease_fd::{recv_leases, send_leases};
pub use scope::{HostSet, Scope, Shm, Timed};
#[doc(hidden)]
pub use segment::segment_step_names;
pub use segment::{
    Advert, DrainError, Drained, ReleaseOutcome, ResidentPart, SegmentError, SegmentRoots,
    ServeEnd, probe, read_advert, request_release, users_proof,
};
pub use site::{EpochView, Gate, Layout};
pub use stream::PipeStream;
pub use wire::{AnchorId, ByteStream, Capability, Refusal};
mod give_back;
mod gpu;
pub mod mem;
pub mod test_gpu;
pub use give_back::at_leased_run_end;
mod timed;
pub use gpu::{GPU_LOCK_ENV, GPU_LOCK_HELD, gpu_lock_path, set_holder_name};
pub use timed::{
    CHECK_QUEUE_TIMEOUT, TIMED_LOCK_ENV, TIMED_LOCK_FILE, TIMED_LOCK_HELD, TimedHolder,
    TimedWaitNote, timed_holders, timed_lock_path, under_timed_lock,
};
