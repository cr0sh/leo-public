//! The lock host's side of remote hosts: a link to one anchor ([`AnchorLink`]), what became of an offer
//! ([`Handoff`]), and the epoch end that proves every remote host empty ([`end_epoch`]).
//!
//! A link carries requests and their replies in order, and the anchor's handoff events (`Acked`, `Expired`,
//! `Unconfirmed`) at any time after the grant; the link queues events that arrive while it waits for a reply. A link
//! that failed (its end, a broken frame, no reply in time) stays failed: whatever was pending on it is [`Handoff::Unknown`]
//! from then on, never released. Whether a remote lock is held stays a fact of that host's kernel, which the next
//! anchor's `Try` and the epoch end's fence find out.
//!
//! [`end_epoch`] ends the epoch only with every remote host proven empty: it drains the lock host
//! ([`crate::Epoch::lock_draining`]: no broker remains, since each holds the journal lock shared from the start of
//! its admission until its grant ends), then, for each remote host ascending, has a fence take that host's lease lock
//! exclusively (every anchor, claimant and remote descendant of a lease holds it shared, and so does a descriptor in
//! flight) and the GPU lock, and only with every fence held ends the epoch. While the drain holds the journal lock no
//! new remote holder can appear (only a broker or a live anchor makes one, and a live anchor holds the lease lock), so
//! the fences' locks prove the remote hosts empty until the end returns. One frame of a broker that already died can
//! still arrive late: a delayed `Hello` starts an anchor that is refused (`Fenced`) or, before the fence, holds only
//! the lease lock until its link ends; it never gets the GPU lock (no live broker sends `Try`), and the fence waits for
//! its lease lock like any other. A fence that is missing, busy, unreachable, bound to another host or anchor, or
//! failing leaves the epoch committed (or ending).
//!
//! Only a managed epoch ([`crate::Locked::begin_managed`]) is ended here, and only over the topology its journal
//! records: the admission roots are compared with it before anything is drained or fenced, and again under the drain;
//! a guard-only epoch or other roots are [`EndError::Unbound`]. Each fence names the anchor identity the journal
//! recorded for its host, which the anchor compares with its own measurement, so a fence that reaches another
//! machine or lease directory proves nothing and is refused. An end interrupted after `Ending` is resumed here, with
//! fresh fences, never by [`crate::Locked::recover`].
//!
//! The lock host is fenced too, after the drain (no grant, fill or part holder of the epoch is left, since each holds
//! the journal lock shared, and none can start), in the documented lock order: the timed lock (its gate first), then
//! each local host's GPU lock, then each one's nested GPU-test lock (`<gpu lock>.run`), all exclusively and each
//! waited for until the deadline, then every grant record is proved unheld (a held record is waited for until the
//! deadline), then each local host's segment: its state and users locks are tried exclusively once (busy at once,
//! no wait) and held until the end returns, and a stale advertisement and sockets are removed. So a process that
//! closed its copy of the journal lock but kept another descriptor of a grant (the GPU, nested GPU-test or timed lock,
//! the record, a segment lock, such as a detached descendant) keeps the epoch committed: [`EndError::LocalBusy`] or
//! [`EndError::SegmentBusy`]. A missing lock file or segment directory is free; a lock file, record or advertisement
//! that cannot be read (a FIFO, a link, a malformed advertisement) fails closed at once, never waited on.
//!
//! A remote host that rebooted since begin cannot be fenced as recorded: its anchor measures another boot
//! (`WrongAnchor`). [`end_epoch_rebooted`] takes, for such a host, the identity its anchor measures now; it must be
//! the recorded one in a new boot ([`AnchorId::reboot_of`]: same machine, volume, paths and inode numbers), checked
//! before the drain and again under it, and the fence then binds to it, so the fence's own measurement refuses anything
//! else (a later boot, another machine). Every other host is fenced as recorded.

use std::fmt;
use std::ops::ControlFlow;
use std::time::{Duration, Instant};

use crate::admission::Admission;
use crate::epoch::{Ended, EpochError};
use crate::journal::{Phase, TopologyRec};
use crate::lease_fd::{LeaseFd, Mode};
use crate::scope::Shm;
use crate::segment::ReleaseOutcome;
use crate::wire::{
    AnchorId, ByteStream, Capability, FRAME_IO, FrameError, Refusal, Reply, Request, no_sigpipe,
    random_token, read_frame, readable, token_sha256, write_frame,
};

/// How long an anchor may take to reply to a request (other than a fence).
const REPLY_LIMIT: Duration = Duration::from_secs(10);

/// A failure on the link to a remote host's anchor.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("host {host}'s anchor: {why}")]
pub struct RemoteError {
    pub host: u32,
    pub why: String,
}

/// What became of an offer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Handoff {
    /// `lease-exec` got the descriptors, proved and acknowledged them, and was told to go.
    Acked,
    /// Nobody claimed it in time; it is withdrawn.
    Expired,
    /// Withdrawn before anyone claimed it.
    Cancelled,
    /// Not known: the link failed or no outcome came in time, or the descriptors went out without an
    /// acknowledgement. Never a release: a claimant may hold the lease.
    Unknown(String),
}

/// An offer of one host's part of a grant: its id, and the capability to hand to one `lease-exec` process.
#[derive(Debug)]
pub struct Offer {
    pub token_id: u64,
    pub capability: Capability,
}

/// What a `Try` of a remote host's part found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Tried {
    /// The GPU lock (and an attach's users lock) is held.
    Taken,
    /// Something is busy; nothing is held.
    Busy(String),
    /// An attach's generation is not live there; nothing is held.
    Gone(String),
}

/// What a fill's `TrySegment` on a remote host found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SegmentTry {
    /// The segment's state and users locks are held.
    Taken,
    /// Something is busy; nothing is held.
    Busy(String),
    /// A live generation holds the segment; nothing is held.
    Resident { generation: String, key: String },
}
/// The broker's end of the link to one remote host's anchor, or to its fence.
pub struct AnchorLink {
    host: u32,
    stream: Box<dyn ByteStream>,
    /// Events that arrived while a reply was awaited.
    events: Vec<Reply>,
    failed: Option<String>,
}

impl fmt::Debug for AnchorLink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnchorLink")
            .field("host", &self.host)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

impl AnchorLink {
    /// A link to host `host`'s anchor over `stream`, which the caller connected (an ssh session in production).
    pub fn new(host: u32, stream: Box<dyn ByteStream>) -> AnchorLink {
        no_sigpipe(stream.poll_fd());
        AnchorLink {
            host,
            stream,
            events: Vec::new(),
            failed: None,
        }
    }

    pub fn host(&self) -> u32 {
        self.host
    }

    fn fail(&mut self, why: String) -> RemoteError {
        self.failed.get_or_insert(why.clone());
        RemoteError {
            host: self.host,
            why,
        }
    }

    fn error(&self, why: impl Into<String>) -> RemoteError {
        RemoteError {
            host: self.host,
            why: why.into(),
        }
    }

    fn send(&mut self, req: &Request) -> Result<(), RemoteError> {
        if let Some(why) = &self.failed {
            return Err(self.error(format!("failed earlier: {why}")));
        }
        write_frame(&mut self.stream, req).map_err(|e| self.fail(e.to_string()))
    }

    /// The next frame, or `None` when `deadline` passes first (nothing consumed; the link stays usable).
    fn next(&mut self, deadline: Instant) -> Result<Option<Reply>, RemoteError> {
        if let Some(why) = &self.failed {
            return Err(self.error(format!("failed earlier: {why}")));
        }
        match readable(self.stream.poll_fd(), deadline) {
            Ok(true) => {}
            Ok(false) => return Ok(None),
            Err(e) => return Err(self.fail(e.to_string())),
        }
        // input is there: the rest of the frame follows at once
        if let Err(e) = self.stream.set_read_timeout(Some(FRAME_IO)) {
            return Err(self.fail(e.to_string()));
        }
        match read_frame(&mut self.stream) {
            Ok(r) => Ok(Some(r)),
            Err(FrameError::Timeout) => Ok(None),
            Err(e) => Err(self.fail(e.to_string())),
        }
    }

    /// Sends `req` and returns its reply, queueing the events that come first; no reply by `deadline` fails the link
    /// (a late reply would answer the next request).
    fn call_by(&mut self, req: &Request, deadline: Instant) -> Result<Reply, RemoteError> {
        self.send(req)?;
        loop {
            match self.next(deadline)? {
                Some(r) if r.event().is_some() => self.events.push(r),
                Some(r) => return Ok(r),
                None => return Err(self.fail("no reply in time".into())),
            }
        }
    }

    fn call(&mut self, req: &Request) -> Result<Reply, RemoteError> {
        self.call_by(req, Instant::now() + REPLY_LIMIT)
    }

    fn unexpected(&mut self, r: &Reply) -> RemoteError {
        self.fail(format!("unexpected reply {r:?}"))
    }

    /// Binds the anchor to the lease, and to what it does with the host's segment (`segment`: the mode, the
    /// generation, a fill's key); `anchor` is the identity the journal recorded for the host. `Ok(Err(reason))`: the
    /// anchor refused (the link is over then).
    pub(crate) fn hello(
        &mut self,
        lease: &str,
        epoch: &str,
        hosts: u32,
        timed: &str,
        segment: Option<(Shm, &str, Option<&str>)>,
        anchor: &AnchorId,
    ) -> Result<Result<(), Refusal>, RemoteError> {
        let (shm, generation, key) = match segment {
            None => (Shm::None, None, None),
            Some((shm, g, k)) => (shm, Some(g.to_owned()), k.map(str::to_owned)),
        };
        let req = Request::Hello {
            lease: lease.into(),
            epoch: epoch.into(),
            host: self.host,
            hosts,
            timed: timed.into(),
            shm,
            generation,
            key,
            anchor: anchor.clone(),
        };
        match self.call(&req)? {
            Reply::Ready => Ok(Ok(())),
            Reply::Refused { reason } => {
                self.fail(format!("refused: {reason:?}"));
                Ok(Err(reason))
            }
            r => Err(self.unexpected(&r)),
        }
    }

    /// Tries the host's part: its GPU lock and, for an attach, its segment users lock with the generation live.
    pub(crate) fn try_part(&mut self) -> Result<Tried, RemoteError> {
        match self.call(&Request::Try)? {
            Reply::Taken => Ok(Tried::Taken),
            Reply::Busy { what } => Ok(Tried::Busy(what)),
            Reply::Gone { what } => Ok(Tried::Gone(what)),
            r => Err(self.unexpected(&r)),
        }
    }

    /// A fill's try of the host's segment state and users locks (both exclusively).
    pub(crate) fn try_segment(&mut self) -> Result<SegmentTry, RemoteError> {
        match self.call(&Request::TrySegment)? {
            Reply::SegmentTaken => Ok(SegmentTry::Taken),
            Reply::Busy { what } => Ok(SegmentTry::Busy(what)),
            Reply::Resident { generation, key } => Ok(SegmentTry::Resident { generation, key }),
            r => Err(self.unexpected(&r)),
        }
    }

    /// Lets go of what [`AnchorLink::try_segment`] took.
    pub(crate) fn drop_segment(&mut self) -> Result<(), RemoteError> {
        match self.call(&Request::DropSegment)? {
            Reply::Dropped => Ok(()),
            r => Err(self.unexpected(&r)),
        }
    }

    /// Every host's segment is held: the anchor removes a dead generation's files, lets the users lock go and keeps
    /// the state lock.
    pub(crate) fn commit_segment(&mut self) -> Result<(), RemoteError> {
        match self.call(&Request::CommitSegment)? {
            Reply::Committed => Ok(()),
            r => Err(self.unexpected(&r)),
        }
    }

    /// Asks the holder of `generation` on the host to release it.
    pub(crate) fn release(&mut self, generation: &str) -> Result<ReleaseOutcome, RemoteError> {
        let req = Request::ReleaseSegment {
            host: self.host,
            generation: generation.into(),
        };
        match self.call(&req)? {
            Reply::ReleaseRequested => Ok(ReleaseOutcome::Requested),
            Reply::NotResident => Ok(ReleaseOutcome::NotResident),
            r => Err(self.unexpected(&r)),
        }
    }

    pub(crate) fn drop_gpu(&mut self) -> Result<(), RemoteError> {
        match self.call(&Request::Drop)? {
            Reply::Dropped => Ok(()),
            r => Err(self.unexpected(&r)),
        }
    }

    pub(crate) fn grant(&mut self) -> Result<(), RemoteError> {
        match self.call(&Request::Grant)? {
            Reply::Granted => Ok(()),
            r => Err(self.unexpected(&r)),
        }
    }

    /// A new offer of the lease on this host, claimable once within `claim_within`.
    pub(crate) fn offer(
        &mut self,
        lease: &str,
        epoch: &str,
        token_id: u64,
        claim_within: Duration,
    ) -> Result<Offer, RemoteError> {
        let token = random_token().map_err(|e| self.error(e.to_string()))?;
        let req = Request::Offer {
            token_id,
            token_sha256: token_sha256(&token),
            claim_ms: claim_within.as_millis().min(u64::MAX as u128) as u64,
        };
        match self.call(&req)? {
            Reply::Offered { token_id: t } if t == token_id => Ok(Offer {
                token_id,
                capability: Capability {
                    lease: lease.into(),
                    epoch: epoch.into(),
                    host: self.host,
                    token,
                },
            }),
            r => Err(self.unexpected(&r)),
        }
    }

    /// The queued event of `token_id`, as an outcome.
    fn take_event(&mut self, token_id: u64) -> Option<Handoff> {
        let i = self
            .events
            .iter()
            .position(|e| e.event() == Some(token_id))?;
        Some(match self.events.remove(i) {
            Reply::Acked { .. } => Handoff::Acked,
            Reply::Expired { .. } => Handoff::Expired,
            _ => Handoff::Unknown("the descriptors were sent and not acknowledged".into()),
        })
    }

    /// Waits until `deadline` for what becomes of offer `token_id`.
    pub(crate) fn outcome(&mut self, token_id: u64, deadline: Instant) -> Handoff {
        loop {
            if let Some(h) = self.take_event(token_id) {
                return h;
            }
            match self.next(deadline) {
                Ok(Some(r)) if r.event().is_some() => self.events.push(r),
                Ok(Some(r)) => return Handoff::Unknown(self.unexpected(&r).why),
                Ok(None) => return Handoff::Unknown("no outcome in time".into()),
                Err(e) => return Handoff::Unknown(e.why),
            }
        }
    }

    /// Withdraws offer `token_id`: `Cancelled`, or what had become of it already.
    pub(crate) fn cancel(&mut self, token_id: u64) -> Handoff {
        match self.call(&Request::Cancel { token_id }) {
            Ok(Reply::Cancelled { token_id: t }) if t == token_id => Handoff::Cancelled,
            // a claim or an expiry is reported before the anchor reads the next request
            Ok(Reply::AlreadyClaimed { token_id: t } | Reply::Unknown { token_id: t })
                if t == token_id =>
            {
                self.take_event(token_id)
                    .unwrap_or_else(|| Handoff::Unknown("its outcome was taken earlier".into()))
            }
            Ok(r) => Handoff::Unknown(self.unexpected(&r).why),
            Err(e) => Handoff::Unknown(e.why),
        }
    }

    /// A read-only round trip on the original link. Token zero is never offered by a Grant, so cancelling
    /// it changes nothing and an exact Unknown proves the anchor answered without a new wire message.
    pub(crate) fn probe(&mut self) -> Result<(), RemoteError> {
        let req = Request::Cancel { token_id: 0 };
        match self.call_by(&req, Instant::now() + Duration::from_secs(2))? {
            Reply::Unknown { token_id: 0 } => Ok(()),
            other => Err(self.unexpected(&other)),
        }
    }

    /// Tells the anchor the lease is over (best effort: the end of the link says the same).
    pub(crate) fn done(&mut self) {
        let _ = self.send(&Request::Done);
    }

    /// Asks the anchor what it measures of itself: the identity a managed epoch's begin records for this host
    /// ([`crate::AdmissionRoots::topology`]). The anchor makes its lease lock file when it is missing and holds
    /// nothing afterwards; the link is over then. An identity of another host, or a malformed one, is an error. This
    /// proves what the process at the other end measured, not who it is: the link must reach the right machine.
    pub fn identify(&mut self) -> Result<AnchorId, RemoteError> {
        self.identify_by(Instant::now() + REPLY_LIMIT)
    }

    /// Like [`Self::identify`], with an explicit reply deadline.
    pub fn identify_by(&mut self, deadline: Instant) -> Result<AnchorId, RemoteError> {
        self.identity(&Request::Identify { host: self.host }, deadline)
    }

    /// Like [`Self::identify_by`], but the anchor makes nothing: a missing lease lock file is refused. The evidence of
    /// a recovery ([`end_epoch_rebooted`]), which must leave a host it refuses as it found it.
    pub fn measure_by(&mut self, deadline: Instant) -> Result<AnchorId, RemoteError> {
        self.identity(&Request::Measure { host: self.host }, deadline)
    }

    fn identity(&mut self, req: &Request, deadline: Instant) -> Result<AnchorId, RemoteError> {
        match self.call_by(req, deadline)? {
            Reply::Identity { anchor } if anchor.host == self.host => match anchor.check() {
                Ok(()) => Ok(anchor),
                Err(why) => Err(self.fail(format!("a malformed identity: {why}"))),
            },
            Reply::Refused { reason } => Err(self.fail(format!("refused: {reason:?}"))),
            r => Err(self.unexpected(&r)),
        }
    }

    /// Has a fresh anchor fence the host after it measures the supplied identity. The deadline bounds the
    /// remote lock wait, plus the protocol's bounded reply time. The fence holds until this link closes.
    pub fn fence(&mut self, deadline: Instant, anchor: &AnchorId) -> Result<(), RemoteError> {
        let wait_ms = deadline
            .saturating_duration_since(Instant::now())
            .as_millis() as u64;
        let req = Request::Fence {
            host: self.host,
            anchor: anchor.clone(),
            wait_ms,
        };
        match self.call_by(&req, deadline + REPLY_LIMIT)? {
            Reply::Fenced => Ok(()),
            Reply::FenceBusy { what } => Err(self.fail(format!("busy: {what}"))),
            Reply::Refused { reason } => Err(self.fail(format!("refused: {reason:?}"))),
            r => Err(self.unexpected(&r)),
        }
    }
}

/// Why [`end_epoch`] did not end the epoch. The epoch stays as it was.
#[derive(Debug, thiserror::Error)]
pub enum EndError {
    #[error(transparent)]
    Epoch(#[from] EpochError),
    #[error(transparent)]
    Remote(#[from] RemoteError),
    /// A local host's segment is still held: `what` names the lock.
    #[error("host {host}'s segment: {what} is held")]
    SegmentBusy { host: u32, what: String },
    /// A lock or grant record of the lock host is still held (or cannot be read): `0` names it.
    #[error("on the lock host, {0}")]
    LocalBusy(String),
    /// The epoch is guard-only (end it with [`crate::Locked::end`]) or bound to other roots than the admission's;
    /// nothing was drained or fenced.
    #[error("the epoch is not bound to these roots: {0}")]
    Unbound(String),
}

/// The managed epoch's id and topology, checked against `admission`'s roots; ending needs it committed or ending.
fn bound(admission: &Admission) -> Result<(String, TopologyRec), EndError> {
    crate::admission::same_epoch(admission.epoch(), admission.roots())
        .map_err(|e| EndError::Unbound(e.to_string()))?;
    let rec = admission.epoch().read()?.ok_or(EpochError::NoEpoch)?;
    if matches!(rec.phase, Phase::Intent | Phase::Planned) {
        return Err(EpochError::NotCommitted(rec.phase).into());
    }
    let Some(t) = rec.topology() else {
        return Err(EndError::Unbound(
            "a guard-only epoch; Locked::end ends it".into(),
        ));
    };
    admission.roots().matches(t).map_err(EndError::Unbound)?;
    Ok((rec.id.clone(), t.clone()))
}

/// Ends the managed epoch of `admission` (committed, or ending after an interrupted end) with every remote host of
/// its recorded topology proven empty: `fences` holds one link per remote host to a fresh anchor process there (which
/// becomes its fence). Waits until `deadline` (and while `stop` says false) for the grants on the lock host and the
/// remote holders to end. See the module doc.
pub fn end_epoch(
    admission: &Admission,
    deadline: Instant,
    stop: impl FnMut() -> bool,
    fences: Vec<AnchorLink>,
) -> Result<Ended, EndError> {
    end_epoch_rebooted(admission, deadline, stop, fences, Vec::new())
}

/// [`end_epoch`] after remote hosts rebooted: `rebooted` holds, for each remote host that rebooted since begin (at
/// most one each), the identity its anchor measures now ([`AnchorLink::measure_by`] over a fresh link). Each must be
/// its recorded identity in a new boot ([`AnchorId::reboot_of`]), checked before the drain and again under it;
/// that host's fence is bound to it, every other host's to its recorded identity. A claim that does not hold is
/// [`EndError::Remote`] for that host, with nothing drained or changed.
pub fn end_epoch_rebooted(
    admission: &Admission,
    deadline: Instant,
    stop: impl FnMut() -> bool,
    fences: Vec<AnchorLink>,
    rebooted: Vec<AnchorId>,
) -> Result<Ended, EndError> {
    end_epoch_hooked(admission, deadline, stop, fences, rebooted, |_| {
        ControlFlow::Continue(())
    })
}

/// The identity each remote host of `topology` is fenced with: the recorded one, or the measured one of a host that
/// verifiably rebooted (see [`end_epoch_rebooted`]).
fn fence_anchors(
    topology: &TopologyRec,
    rebooted: &[AnchorId],
) -> Result<Vec<(u32, AnchorId)>, RemoteError> {
    let mut out: Vec<(u32, AnchorId)> = topology
        .remote_hosts()
        .into_iter()
        .map(|h| (h, topology.anchor(h).expect("a remote host").clone()))
        .collect();
    for (i, measured) in rebooted.iter().enumerate() {
        let host = measured.host();
        let refuse = |why: String| RemoteError { host, why };
        if rebooted[..i].iter().any(|o| o.host() == host) {
            return Err(refuse("two rebooted identities for one host".into()));
        }
        let Some(recorded) = topology.anchor(host) else {
            return Err(refuse("not a remote host of the epoch".into()));
        };
        measured
            .check()
            .map_err(|why| refuse(format!("a malformed identity: {why}")))?;
        measured.reboot_of(recorded).map_err(refuse)?;
        let slot = out
            .iter_mut()
            .find(|(h, _)| *h == host)
            .expect("a remote host");
        slot.1 = measured.clone();
    }
    Ok(out)
}

/// The lock host's fence beside the drain: the timed lock's gate and lock, each local host's GPU lock and its nested
/// GPU-test lock (those that exist), held until the end returns.
struct LocalFence {
    _held: Vec<LeaseFd>,
}

/// The nested GPU-test lock of the GPU lock `gpu`: `<gpu>.run`, which a GPU test under a lease (or under
/// `acquire`) holds for its whole process ([`crate::test_gpu`]).
pub(crate) fn nested_gpu_lock(gpu: &std::path::Path) -> std::path::PathBuf {
    let mut run = gpu.as_os_str().to_owned();
    run.push(".run");
    std::path::PathBuf::from(run)
}

/// Takes the lock host's timed lock (its gate first, so new checks wait from now on, as `acquire` does), then each
/// local GPU lock ascending, then each one's nested GPU-test lock ascending, exclusively and each waited for until
/// `deadline`, then waits until no grant record of the admission directory is held. Called under the drain. A lock
/// file that does not exist is free (nobody can hold it) and is not made; one that cannot be opened as a regular file
/// (a FIFO, a symbolic link, a directory) is unreadable evidence and refuses at once.
fn fence_local(
    admission: &Admission,
    deadline: Instant,
    stop: &mut dyn FnMut() -> bool,
) -> Result<LocalFence, EndError> {
    let roots = admission.roots();
    let mut gate = roots.timed_lock().as_os_str().to_owned();
    gate.push(".gate");
    let mut paths = vec![
        (
            std::path::PathBuf::from(gate),
            "the timed lock's gate".to_string(),
        ),
        (roots.timed_lock().to_owned(), "the timed lock".to_string()),
    ];
    let gpus: Vec<(u32, &std::path::Path)> = (0..roots.host_count())
        .filter_map(|h| roots.gpu_lock(h).map(|p| (h, p)))
        .collect();
    for (host, p) in &gpus {
        paths.push((p.to_path_buf(), format!("host {host}'s GPU lock")));
    }
    for (host, p) in &gpus {
        paths.push((
            nested_gpu_lock(p),
            format!("host {host}'s nested GPU-test lock"),
        ));
    }
    let mut held = Vec::new();
    for (path, what) in paths {
        held.extend(lock_existing_until(&path, &what, deadline, stop)?);
    }
    loop {
        let record = held_record(&roots.grants_dir()).map_err(EndError::LocalBusy)?;
        let Some(record) = record else { break };
        if stop() {
            return Err(EpochError::Stopped.into());
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(EndError::LocalBusy(format!(
                "the grant record {} is held",
                record.display()
            )));
        }
        std::thread::sleep(Duration::from_millis(20).min(left));
    }
    Ok(LocalFence { _held: held })
}

/// The lock file `path` (`what`, for messages) taken exclusively, waited for until `deadline`; `None` when there is no
/// such file. Nothing is made.
fn lock_existing_until(
    path: &std::path::Path,
    what: &str,
    deadline: Instant,
    stop: &mut dyn FnMut() -> bool,
) -> Result<Option<LeaseFd>, EndError> {
    let io = |e: std::io::Error| EndError::LocalBusy(format!("{what} cannot be read ({e})"));
    loop {
        let file = match crate::lease_fd::open_lock_file(path, false) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(io(e)),
        };
        if let Some(l) = LeaseFd::try_lock_file(file, path, Mode::Exclusive).map_err(io)? {
            return Ok(Some(l));
        }
        if stop() {
            return Err(EpochError::Stopped.into());
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(EndError::LocalBusy(format!(
                "{what} {} is held",
                path.display()
            )));
        }
        std::thread::sleep(Duration::from_millis(20).min(left));
    }
}

/// The first grant record in `dir` that someone holds (probed with an exclusive lock taken and dropped at once), if
/// any. A missing directory has none; an entry that cannot be opened and probed as a regular file is an error.
fn held_record(dir: &std::path::Path) -> Result<Option<std::path::PathBuf>, String> {
    let at = |p: &std::path::Path, e: &dyn fmt::Display| format!("{}: {e}", p.display());
    let entries = match std::fs::read_dir(dir) {
        Ok(it) => it,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(at(dir, &e)),
    };
    for entry in entries {
        let path = entry.map_err(|e| at(dir, &e))?.path();
        let file = match crate::lease_fd::open_existing(&path) {
            Ok(f) => f,
            // removed since the listing: nobody held it
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                return Err(format!(
                    "the grant record {} cannot be read ({e})",
                    path.display()
                ));
            }
        };
        if !crate::gpu::try_flock_op(&file, &path, libc::LOCK_EX).map_err(|e| at(&path, &e))? {
            return Ok(Some(path));
        }
    }
    Ok(None)
}

/// [`end_epoch_rebooted`] with a hook given each step name of the epoch's end (as in [`crate::step_names`]); for the
/// process tests.
#[doc(hidden)]
pub fn end_epoch_hooked(
    admission: &Admission,
    deadline: Instant,
    mut stop: impl FnMut() -> bool,
    mut fences: Vec<AnchorLink>,
    rebooted: Vec<AnchorId>,
    mut hook: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<Ended, EndError> {
    // Before anything is drained or fenced: a managed epoch over exactly these roots, and every reboot claim proved.
    let (id, topology) = bound(admission)?;
    fence_anchors(&topology, &rebooted)?;
    let want = topology.remote_hosts();
    fences.sort_by_key(AnchorLink::host);
    let given: Vec<u32> = fences.iter().map(AnchorLink::host).collect();
    if let Some(h) = want.iter().find(|h| !given.contains(h)) {
        return Err(RemoteError {
            host: *h,
            why: "no fence".into(),
        }
        .into());
    }
    if given != want {
        return Err(RemoteError {
            host: *given
                .iter()
                .find(|h| !want.contains(h))
                .unwrap_or(&given[0]),
            why: "a fence that is not one per remote host".into(),
        }
        .into());
    }
    let mut locked = admission.epoch().lock_draining(deadline, &mut stop)?;
    // Again under the lock: the journal may have changed while the drain waited.
    let (now_id, now) = bound(admission)?;
    if now_id != id || now != topology {
        return Err(
            EpochError::Changed(format!("epoch {id} became {now_id} during the drain")).into(),
        );
    }
    let anchors = fence_anchors(&now, &rebooted)?;
    let local = fence_local(admission, deadline, &mut stop)?;
    let roots = admission.roots();
    let mut segments = Vec::new();
    for host in (0..roots.host_count()).filter(|h| roots.gpu_lock(*h).is_some()) {
        match crate::segment::fence_dir(&roots.segment_dir(host), host, admission.epoch().boot()) {
            Ok(held) => segments.push(held),
            Err(what) => return Err(EndError::SegmentBusy { host, what }),
        }
    }
    for (fence, (_, anchor)) in fences.iter_mut().zip(&anchors) {
        fence.fence(deadline, anchor)?;
    }
    let ended = locked.end_fenced(&mut |s| hook(&format!("{s:?}")));
    drop(segments);
    drop(local);
    for fence in &mut fences {
        let _ = fence.send(&Request::Release);
    }
    Ok(ended?)
}
