//! The weight segment's holder under a lease epoch (docs/leases.md section 12).
//!
//! A scoped holder runs in the process that obtained its [`ResidentPart`] (the library has no way to rebuild one
//! from descriptors): `leoctl hold` on the lock host, `leo lease-hold` on a remote host. [`hold_part`] fills the
//! segment, publishes the part, serves attaching clients and drains on release; [`send_part`] is the in-process
//! sender of a remote host's HF conversion; [`segment_key`] is the fill's key, which a rank recomputes from its
//! own model dir.
//!
//! The segment's descriptor goes only to a client that proves it holds the generation's users lock: the client
//! connects to `sock/<generation>.fd` and sends the descriptor of its shared hold (SCM_RIGHTS) with its first
//! message; the holder checks it with `leo_lock::users_proof` (the file the advertisement records, held shared, the
//! advertisement still live) and only then sends the greeting and the segment descriptor. A client without proof
//! gets nothing. A release removes the advertisement and closes the descriptor socket first, tells the attached
//! clients BYE, waits for `users.lock` exclusively (never kills a client; a detached descendant that kept the lock
//! keeps the drain waiting), unmaps, waits for the pages to come back and only then reclaims, so the next fill
//! cannot start while the pages are still counted.

use std::ffi::c_int;
use std::io::{ErrorKind, Read, Write};
use std::mem::size_of;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use leo_lock::{DrainError, ResidentPart, SegmentRoots, ServeEnd};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::client::PROOF_MSG;
use crate::format::{HELLO_MAGIC, Hello};
use crate::holder::{
    BOUNCE, Build, GB, Holder, MAX_CLIENTS, MAX_TTL, available_bytes, event, mincore_pages, ms,
    peer_pid, poll, pollin, send_fd, unix_ms,
};
use crate::{events, hf, net};

/// Where a scoped holder's tensors come from (see [`crate::holder`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// Copy the manifest's source files.
    Files,
    /// Convert the tensors from this HF snapshot dir.
    Hf(PathBuf),
    /// Receive the tensors from a sender at IP:PORT.
    Net(String),
}

/// What a scoped holder is told. Its lock files and socket are the lease's segment directory's.
#[derive(Clone, Debug)]
pub struct ScopedHold {
    /// The segment's manifest (TSV v1).
    pub manifest: PathBuf,
    /// Release after this many seconds.
    pub ttl: f64,
    /// Fill and hash threads (at most 64).
    pub threads: usize,
    /// Bound on waiting for the kernel to return the segment's pages before the part is released.
    pub free_wait: f64,
    /// Refuse unless available memory minus the segment stays at or above this (GB).
    pub min_free_gb: f64,
    /// Stop the fill and release if available memory falls below this (GB).
    pub fill_floor_gb: f64,
    pub source: Source,
    /// Where the JSON events go: appended to this file, or stdout (`None`). One sink per process.
    pub events: Option<PathBuf>,
}

/// What an in-process sender is told; the caller's `stop` ends it.
#[derive(Clone, Debug)]
pub struct ScopedSend {
    /// The rank's manifest.
    pub manifest: PathBuf,
    /// The HF snapshot dir the tensors are converted from.
    pub hf: PathBuf,
    /// The address to listen on, IP:PORT.
    pub listen: String,
    /// Where the JSON events go: appended to this file, or stdout (`None`). One sink per process.
    pub events: Option<PathBuf>,
}

/// What a segment key is computed from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeySource<'a> {
    /// A conversion from an HF snapshot: its provenance file (repo, revision, conversion version, source files).
    Hf { provenance: &'a Path },
    /// A file-mode segment: the planned layout's sha256 (hex).
    Files { layout_sha: &'a str },
}

/// How long users may keep the lock after the first `stop()` before the drain gives up (the part's locks close,
/// nothing is reclaimed; the next fill waits for the users itself). A release or TTL drain waits without bound.
const STOP_GRACE: Duration = Duration::from_secs(30);
/// When the drain's hint (the pids of the peers that attached through a handshake) is logged.
const DRAIN_HINT: Duration = Duration::from_secs(30);
/// The bound on one client's proof exchange on the descriptor socket.
const PROOF_IO: Duration = Duration::from_secs(2);
/// Polling interval of the loops that watch `stop()`.
const POLL: Duration = Duration::from_millis(20);

static SEQ: AtomicU32 = AtomicU32::new(0);

/// Holds `part` (this host's part of a generation) until `stop()` turns true, the TTL ends, or a release request
/// drains it; returns the process exit code (0 released, 1 failed).
///
/// `part` is filled from `a.source`, published once the segment is READY (mlocked, hashed), served, and drained as
/// the module doc says. `stop()` is called from this thread only, about every 20 ms.
pub fn hold_part(part: ResidentPart, a: &ScopedHold, stop: &dyn Fn() -> bool) -> i32 {
    events::set(a.events.clone());
    let mut h = Holder {
        free_wait_s: a.free_wait,
        ..Default::default()
    };
    let mut part = Some(part);
    match run(&mut h, &mut part, a, stop) {
        Ok(code) => code,
        Err(e) => {
            tracing::error!("[scoped hold] {e:#}");
            // no drain: the part's advertisement and socket go with it, then the segment is unmapped
            drop(part.take());
            h.release("error");
            1
        }
    }
}

/// Moves a value to a scoped thread that this one then waits for.
struct AssertSend<T>(T);
// SAFETY: used only to lend the holder (its mapping's raw pointer) to a scoped thread while the owning thread waits
// in `thread::scope` for it: one thread at a time uses it.
unsafe impl<T> Send for AssertSend<T> {}

impl<T> AssertSend<T> {
    fn into_inner(self) -> T {
        self.0
    }
}

fn run(
    h: &mut Holder,
    part_slot: &mut Option<ResidentPart>,
    a: &ScopedHold,
    stop: &dyn Fn() -> bool,
) -> Result<i32> {
    ensure!(
        a.ttl.is_finite() && a.ttl > 0.0 && a.ttl <= MAX_TTL,
        "ttl must be > 0 and <= {MAX_TTL} s"
    );
    let deadline = Instant::now()
        .checked_add(Duration::from_secs_f64(a.ttl))
        .context("the ttl is past the clock's range")?;
    let part = part_slot.as_mut().context("no part")?;
    let generation = part.generation().to_owned();
    let epoch = part.epoch().to_owned();
    let key = part.key().to_owned();
    let roots = part.roots().clone();
    let pid = std::process::id() as i32;

    // fill, hash, mlock, READY: on a worker thread, so this one keeps asking `stop()`
    let stopped = AtomicBool::new(false);
    let (hf, from) = match &a.source {
        Source::Files => (None, None),
        Source::Hf(p) => (Some(p.as_path()), None),
        Source::Net(addr) => (None, Some(addr.as_str())),
    };
    let build = Build {
        manifest: &a.manifest,
        threads: a.threads,
        min_free_gb: a.min_free_gb,
        fill_floor_gb: a.fill_floor_gb,
        hf,
        from,
        shm_name: format!("/leo-shmd.{pid}.{}", SEQ.fetch_add(1, Ordering::Relaxed)),
        pid,
    };
    let built = std::thread::scope(|s| {
        let lent = AssertSend(&mut *h);
        let worker = s.spawn(|| {
            let h = lent.into_inner();
            let r = crate::holder::build_segment(h, &build, &|| stopped.load(Ordering::Relaxed));
            AssertSend(r)
        });
        while !worker.is_finished() {
            if stop() {
                stopped.store(true, Ordering::Relaxed);
            }
            std::thread::sleep(POLL);
        }
        worker.join().expect("the fill thread").into_inner()
    })?;
    ensure!(!stop(), "interrupted before the segment was published");

    let seg = h.seg.as_ref().context("the segment is gone")?;
    let (base, total) = (seg.base as usize, seg.total);
    let shm_fd = seg
        .fd
        .try_clone()
        .context("duplicate the segment descriptor")?;

    // the descriptor socket first (bound and listening before the advertisement names the generation), then
    // the publication
    let fd_sock = roots.fd_sock_path(&generation);
    let _ = std::fs::remove_file(&fd_sock);
    let listener = UnixListener::bind(&fd_sock)
        .with_context(|| format!("bind/listen {}", fd_sock.display()))?;
    let sock_guard = RemoveOnDrop(fd_sock.clone());
    std::fs::set_permissions(&fd_sock, std::fs::Permissions::from_mode(0o600))?;
    listener.set_nonblocking(true)?;
    part.publish()
        .map_err(|e| anyhow::anyhow!("publish generation {generation}: {e}"))?;

    let data_gb = built.data_bytes as f64 / GB;
    event(json!({
        "event": "ready", "pid": pid, "name": built.name, "mode": "fd", "total_bytes": built.total,
        "generation": generation, "host": roots.host(), "epoch": epoch, "key": key,
        "n_tensors": built.n_tensors, "data_offset": built.data_off, "create_ms": built.create_ms,
        "fill_ms": built.fill_ms, "fill_gbps": if built.fill_ms > 0.0 { data_gb / built.fill_ms * 1e3 } else { 0.0 },
        "hash_ms": built.hash_ms, "hash_gbps": if built.hash_ms > 0.0 { data_gb / built.hash_ms * 1e3 } else { 0.0 },
        "content_sha256": built.cs, "manifest_sha256": built.mss, "layout_sha256": built.ls,
        "socket": fd_sock.display().to_string(), "ttl_s": a.ttl, "bounce_mb": BOUNCE >> 20,
        "avail_before_gb": built.avail0 as f64 / GB, "sources_evicted_gb": built.evicted_gb,
        "fill_min_avail_gb": built.fill_min_avail as f64 / GB, "avail_after_gb": available_bytes() as f64 / GB,
        "fill_floor_gb": a.fill_floor_gb, "locked": true, "wired_bytes": built.wired,
        "resident_bytes": built.resident_b, "compressed_bytes": built.compressed_b,
        "source": built.source_kind, "source_from": built.source_from, "source_id": built.source_id,
        "source_open_ms": built.source_open_ms,
    }));

    let hello = Hello {
        magic: HELLO_MAGIC,
        total_bytes: total,
        holder_pid: pid,
        pad: 0,
    }
    .to_bytes();
    let fd_stop = AtomicBool::new(false);
    let fds = FdServer {
        listener,
        roots: roots.clone(),
        generation: generation.clone(),
        epoch: epoch.clone(),
        shm_fd,
        base,
        total,
        hello: hello.to_vec(),
    };

    let first_stop: std::cell::Cell<Option<Instant>> = std::cell::Cell::new(None);
    let asked = || {
        if stop() && first_stop.get().is_none() {
            first_stop.set(Some(Instant::now()));
        }
        first_stop.get().is_some()
    };
    let (reason, clients) = std::thread::scope(|s| {
        let server = s.spawn(|| fds.serve(&fd_stop));
        let end = part.serve(deadline, || asked() || server.is_finished());
        let reason = match end {
            Ok(ServeEnd::Released) => "release-request",
            Ok(ServeEnd::Stopped) if first_stop.get().is_some() => "stop",
            Ok(ServeEnd::Stopped) => "descriptor-socket-ended",
            Ok(ServeEnd::Deadline) => "ttl",
            Err(e) => {
                tracing::error!("[scoped hold] serving: {e}");
                "error"
            }
        };
        // no client attaches from here on; the ones attached get BYE
        fd_stop.store(true, Ordering::SeqCst);
        (reason, server.join())
    });
    let mut clients =
        clients.map_err(|_| anyhow::anyhow!("the descriptor socket's thread panicked"))?;
    // the descriptor socket is gone before the drain: a late client is refused at once
    drop(fds);
    drop(sock_guard);
    ensure!(reason != "error", "serving generation {generation} failed");
    let g0 = Instant::now();
    for c in &mut clients {
        let _ = c.stream.write(b"BYE\n");
    }
    event(json!({
        "event": "release_start", "reason": reason, "generation": generation,
        "connected": clients.len(), "t_unix_ms": unix_ms(),
    }));

    // drain: users.lock exclusively; never kills; a stop gives the users STOP_GRACE
    let hint_done = std::cell::Cell::new(false);
    let part = part_slot.take().context("no part")?;
    let drained = part.drain(
        Instant::now() + DRAIN_HINT,
        |pids| {
            hint_done.set(true);
            tracing::warn!(
                "[scoped hold] generation {generation}: users still hold the segment {}s after the release began; \
                 hint pids (unverified): {pids:?}",
                DRAIN_HINT.as_secs()
            );
            event(json!({
                "event": "drain_waiting", "generation": generation, "peer_pids": pids,
                "t_unix_ms": unix_ms(),
            }));
        },
        || asked() && first_stop.get().is_some_and(|t| t.elapsed() >= STOP_GRACE),
    );
    drop(clients);
    match drained {
        Ok(drained) => {
            event(json!({
                "event": "releasing", "reason": reason, "generation": generation, "waited_ms": ms(g0),
                "t_unix_ms": unix_ms(),
            }));
            // no user is left: unmap, wait for the pages with both locks still held, then reclaim
            h.release(reason);
            drained.reclaim().context("reclaim the generation")?;
            event(json!({
                "event": "reclaimed", "generation": generation, "t_unix_ms": unix_ms(),
            }));
            Ok(0)
        }
        Err(e @ (DrainError::Abandoned | DrainError::UsersReplaced)) => {
            tracing::error!("[scoped hold] generation {generation}: {e}");
            h.release("abandoned");
            Ok(1)
        }
        Err(e) => {
            tracing::error!("[scoped hold] generation {generation}: {e}");
            h.release("error");
            Ok(1)
        }
    }
}

/// The descriptor socket's name, removed when dropped.
struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A client that was handed the segment, kept to tell it BYE.
struct Attached {
    stream: UnixStream,
    pid: i32,
}

/// The descriptor socket's server: hands the segment descriptor to a client that proves it holds the users lock.
struct FdServer {
    listener: UnixListener,
    roots: SegmentRoots,
    generation: String,
    epoch: String,
    /// A duplicate of the segment's descriptor, the one that is sent.
    shm_fd: OwnedFd,
    /// The mapping (for the compressed-pages check); valid while the caller keeps the segment mapped, which it does
    /// until this server has ended.
    base: usize,
    total: u64,
    hello: Vec<u8>,
}

impl FdServer {
    /// Serves until `stop`; returns the clients that were handed the segment and are still connected.
    fn serve(&self, stop: &AtomicBool) -> Vec<Attached> {
        let mut clients: Vec<Attached> = Vec::new();
        while !stop.load(Ordering::SeqCst) {
            let mut pf = vec![pollin(self.listener.as_raw_fd())];
            pf.extend(clients.iter().map(|c| pollin(c.stream.as_raw_fd())));
            let r = poll(&mut pf, POLL.as_millis() as c_int);
            if r > 0 {
                // the clients that left (EOF)
                let gone: Vec<usize> = clients
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, c)| pf[i + 1].revents != 0 && client_left(&c.stream))
                    .map(|(i, _)| i)
                    .collect();
                for (k, &i) in gone.iter().enumerate() {
                    event(json!({"event": "detach", "client_pid": clients[i].pid,
                                 "generation": self.generation,
                                 "clients": clients.len() - k - 1, "t_unix_ms": unix_ms()}));
                }
                for &i in gone.iter().rev() {
                    clients.remove(i);
                }
            }
            if r > 0
                && pf[0].revents & libc::POLLIN != 0
                && let Ok((stream, _)) = self.listener.accept()
                && let Some(c) = self.attach(stream, clients.len())
            {
                clients.push(c);
            }
        }
        clients
    }

    /// One connection: the proof, then the greeting and the segment descriptor. `None`: refused.
    fn attach(&self, stream: UnixStream, attached: usize) -> Option<Attached> {
        let refuse = |why: &str, pid: i32| {
            event(
                json!({"event": "attach_refused", "client_pid": pid, "generation": self.generation,
                         "reason": why, "t_unix_ms": unix_ms()}),
            );
            tracing::warn!(
                "[scoped hold] refusing the attach of pid {pid} to generation {}: {why}",
                self.generation
            );
        };
        let cpid = peer_pid(&stream);
        let setup = stream
            .set_nonblocking(false)
            .and_then(|()| stream.set_read_timeout(Some(PROOF_IO)))
            .and_then(|()| stream.set_write_timeout(Some(PROOF_IO)));
        if setup.is_err() || !same_user(&stream) {
            refuse("not the same user", cpid);
            return None;
        }
        let proof = match recv_proof(&stream) {
            Ok(fd) => fd,
            Err(e) => {
                refuse(&format!("no proof: {e:#}"), cpid);
                return None;
            }
        };
        if let Err(e) = leo_lock::users_proof(
            proof.as_raw_fd(),
            &self.roots,
            &self.generation,
            &self.epoch,
        ) {
            refuse(&format!("the users lock: {e}"), cpid);
            return None;
        }
        // our copy of the descriptor closes; the client's description keeps the shared lock
        drop(proof);
        let pages = mincore_pages(self.base as *mut u8, self.total);
        let (resident_b, compressed_b) = pages.unwrap_or((0, self.total));
        if compressed_b > 0 {
            // never hand out a segment with compressed pages (its reads would decompress)
            refuse(
                &format!(
                    "{compressed_b} B of the segment are compressed or paged out{}",
                    if pages.is_none() {
                        " (mincore failed)"
                    } else {
                        ""
                    }
                ),
                cpid,
            );
            return None;
        }
        if attached >= MAX_CLIENTS {
            refuse("too many clients", cpid);
            return None;
        }
        if let Err(e) = send_fd(stream.as_raw_fd(), self.shm_fd.as_raw_fd(), &self.hello) {
            refuse(&format!("sending the segment: {e}"), cpid);
            return None;
        }
        // nonblocking from here: the BYE and the detach reads never block the loop
        let _ = stream.set_nonblocking(true);
        event(
            json!({"event": "attach", "client_pid": cpid, "generation": self.generation,
                     "clients": attached + 1, "resident_bytes": resident_b,
                     "compressed_bytes": compressed_b, "t_unix_ms": unix_ms()}),
        );
        Some(Attached { stream, pid: cpid })
    }
}

/// Whether a (nonblocking) client socket says its peer left: EOF or an error other than "no data".
fn client_left(s: &UnixStream) -> bool {
    let mut b = [0u8; 64];
    let mut s = s;
    match s.read(&mut b) {
        Ok(0) => true,
        Err(e) => !matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted),
        Ok(_) => false,
    }
}

/// Whether the peer of `s` runs as this user.
fn same_user(s: &UnixStream) -> bool {
    let (mut uid, mut gid): (libc::uid_t, libc::gid_t) = (0, 0);
    // SAFETY: getpeereid writes the two integers; the descriptor is open for the call.
    let rc = unsafe { libc::getpeereid(s.as_raw_fd(), &mut uid, &mut gid) };
    // SAFETY: geteuid has no preconditions.
    rc == 0 && uid == unsafe { libc::geteuid() }
}

/// The client's first message: [`PROOF_MSG`] with exactly one descriptor attached.
pub(crate) fn recv_proof(s: &UnixStream) -> Result<OwnedFd> {
    let mut msg = [0u8; 32];
    let mut cbuf = [0u64; 4]; // >= CMSG_SPACE(sizeof(int)), aligned for cmsghdr
    // SAFETY: CMSG_SPACE is arithmetic.
    let space = unsafe { libc::CMSG_SPACE(size_of::<c_int>() as u32) } as usize;
    ensure!(space <= size_of::<[u64; 4]>(), "control buffer");
    let mut iov = libc::iovec {
        iov_base: msg.as_mut_ptr().cast(),
        iov_len: msg.len(),
    };
    // SAFETY: an all-zero msghdr is valid; it points at live buffers of the stated sizes below.
    let mut mh: libc::msghdr = unsafe { std::mem::zeroed() };
    mh.msg_iov = &mut iov;
    mh.msg_iovlen = 1;
    mh.msg_control = cbuf.as_mut_ptr().cast();
    mh.msg_controllen = space as libc::socklen_t;
    // SAFETY: as above; the descriptor is open for the call.
    let n = unsafe { libc::recvmsg(s.as_raw_fd(), &mut mh, 0) };
    ensure!(n >= 0, "recvmsg: {}", std::io::Error::last_os_error());
    // Take the descriptor first, so it is closed on every refusal below.
    // SAFETY: CMSG_FIRSTHDR/CMSG_DATA stay inside cbuf (msg_controllen is what the kernel filled in).
    let fd = unsafe {
        let c = libc::CMSG_FIRSTHDR(&mh);
        if !c.is_null()
            && (*c).cmsg_level == libc::SOL_SOCKET
            && (*c).cmsg_type == libc::SCM_RIGHTS
            && (*c).cmsg_len as usize == libc::CMSG_LEN(size_of::<c_int>() as u32) as usize
        {
            let mut fd: c_int = -1;
            std::ptr::copy_nonoverlapping(
                libc::CMSG_DATA(c),
                (&mut fd as *mut c_int).cast::<u8>(),
                size_of::<c_int>(),
            );
            Some(OwnedFd::from_raw_fd(fd))
        } else {
            None
        }
    };
    ensure!(
        mh.msg_flags & libc::MSG_CTRUNC == 0,
        "more than one descriptor"
    );
    ensure!(&msg[..n as usize] == PROOF_MSG, "not the proof message");
    fd.context("no descriptor with the proof")
}

/// Serves `a.hf`'s conversion to the peer holder until `stop()` turns true; returns the exit code (0: every session
/// ended with BYE or `stop` with none unfinished, 1 otherwise).
///
/// Events: `listening` (with the bound address, so `127.0.0.1:0` works), `conn`, `bye`, `done`.
pub fn send_part(a: &ScopedSend, stop: &dyn Fn() -> bool) -> i32 {
    events::set(a.events.clone());
    // SAFETY: ignoring SIGPIPE: a peer that went away is an EPIPE write error on its socket, not the process's end.
    unsafe { libc::signal(libc::SIGPIPE, libc::SIG_IGN) };
    match net::send_until(&a.manifest, &a.hf, &a.listen, stop) {
        Ok(code) => code,
        Err(e) => {
            tracing::error!("[scoped send] {e:#}");
            1
        }
    }
}

/// The key of a fill (`Fill { key }`): the sha256 (hex) of what a rank can recompute from its own model dir.
///
/// HF: the provenance file's repo, revision, conversion version and source files (the same file on every host:
/// the model dir's `provenance.json`). Files: the planned layout's sha256.
pub fn segment_key(source: KeySource<'_>) -> Result<String> {
    let mut h = Sha256::new();
    h.update(b"leo-segment-key-v1\n");
    match source {
        KeySource::Hf { provenance } => {
            let bytes = std::fs::read(provenance)
                .with_context(|| format!("read {}", provenance.display()))?;
            let v: serde_json::Value = serde_json::from_slice(&bytes)
                .with_context(|| format!("parse {}", provenance.display()))?;
            let p = hf::Provenance::from_json(&v)
                .with_context(|| format!("{}", provenance.display()))?;
            h.update(b"hf\n");
            h.update(p.header_tokens().as_bytes());
        }
        KeySource::Files { layout_sha } => {
            let ok = layout_sha.len() == 64
                && layout_sha
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
            if !ok {
                bail!("the layout sha256 {layout_sha:?} is not 64 lowercase hex digits");
            }
            h.update(b"files\n");
            h.update(layout_sha.as_bytes());
        }
    }
    Ok(hex::encode(h.finalize()))
}
