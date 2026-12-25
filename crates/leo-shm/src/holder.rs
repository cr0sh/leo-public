//! The weight segment (format v1, `KSHMW01`): its fill and its release. [`crate::scoped`] publishes and serves it.
//!
//! The fill copies every tensor a manifest names into a fresh POSIX shm segment (KSHMW01 layout, `format`), hashes it
//! and turns it ready (header state stored last, release). The shm name is unlinked right after `shm_open`: the
//! segment lives only as long as the holder's fd and the clients' mappings. The release unmaps it and waits for the
//! pages to come back (`free_wait_s`).
//!
//! By design: fd-passing mode only (the shm name is never kept), manifest only, the aligned F_NOCACHE fill only with
//! a fixed 8 MiB bounce buffer, the segment always mlocked after the fill and the hash, before it turns ready (a
//! failed mlock fails the hold).
//!
//! The fill's source, one per hold:
//! - files: each tensor is copied from the `src`/`src_offset` of its manifest row;
//! - an HF snapshot: each tensor is converted from it (`hf::plan` over the manifest's rows, with the rank and size of
//!   its header line); the manifest must come from `leo-shmd hf-manifest`, and the snapshot's provenance (repo,
//!   revision, LFS sha256 of the files used, conversion version) must equal the manifest's;
//! - a sender's address: each tensor is received from it (see `net`), one TCP connection per fill thread, every tensor
//!   checked by its SHA-256; the sender checks the layout, rank and size, and its provenance must equal the
//!   manifest's.
//!
//! The min-free rule is the same for all three sources. Only when short, a local fill tries to evict cached input
//! pages. HF mode tries its own manifest's shards first, then those named by sibling manifests in the same Hub
//! cache. It never writes the files; this also covers Engram tables hard-linked to the shards. The fill-floor
//! watchdog, content hash, mlock and READY are shared; the `ready` event names the source and the fill's GB/s.

use std::collections::BTreeSet;
use std::ffi::{CString, c_int, c_void};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, Read};
use std::mem::{offset_of, size_of};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::net::UnixStream;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering, fence};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::format::*;
use crate::{hf, net};

/// SHA-256 over the per-tensor SHA-256 digests in manifest order; `data` is the data region (or anything laid out
/// the same way). Hashes on `threads` threads. Ends early with an incomplete digest when `stop` says so; callers ask it
/// again after.
fn content_sha(tensors: &[Tensor], data: &[u8], threads: usize, stop: Stop) -> [u8; 32] {
    let next = AtomicUsize::new(0);
    let mut dig = vec![[0u8; 32]; tensors.len()];
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.clamp(1, 64))
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= tensors.len() || stop() {
                            break;
                        }
                        let t = &tensors[i];
                        let range = t.offset as usize..(t.offset + t.nbytes) as usize;
                        done.push((i, <[u8; 32]>::from(Sha256::digest(&data[range]))));
                    }
                    done
                })
            })
            .collect();
        for w in workers {
            for (i, d) in w.join().expect("hash thread") {
                dig[i] = d;
            }
        }
    });
    Sha256::digest(dig.concat()).into()
}

// ================================================================================================================
// Available memory
// ================================================================================================================

// `VmCounts`, `available_bytes` and `page_size` live in `leo_lock::mem` (the GPU test lock's memory floor needs them
// too); the counting rule is documented there.
pub use leo_lock::mem::{VmCounts, available_bytes, page_size};

/// The release's check that the segment's pages are back: `free_bytes` rose by 90 % of the segment's resident bytes
/// since before the unmap. The file-cache term is left out: it moves on its own (before the unmap on host-a the
/// inactive count held the segment's own pages, so the capped estimate fell after it and the rise looked short).
pub fn pages_back(pre: &VmCounts, now: &VmCounts, resident: u64, page_size: u64) -> bool {
    now.free_bytes(page_size) as f64 >= pre.free_bytes(page_size) as f64 + 0.9 * resident as f64
}

/// The available memory (GB) a production fill leaves: it is refused when less would remain (`min_free_gb`).
pub const MIN_FREE_GB: f64 = 24.0;
/// The available memory (GB) under which a production fill stops (`fill_floor_gb`).
pub const FILL_FLOOR_GB: f64 = 24.0;

/// The min-free rule: a segment of `total` bytes may be created only if `available - total >= min_free`.
pub fn leaves_min_free(available: u64, total: u64, min_free: u64) -> bool {
    available
        .checked_sub(total)
        .is_some_and(|left| left >= min_free)
}

fn sysctl_u64(name: &str) -> u64 {
    let c = CString::new(name).expect("sysctl name");
    let mut v: u64 = 0;
    let mut n = size_of::<u64>();
    // SAFETY: v and n are valid for the call.
    let rc = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            (&mut v as *mut u64).cast(),
            &mut n,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { v } else { 0 }
}

pub(crate) const GB: f64 = 1e9;

// ================================================================================================================
// The holder
// ================================================================================================================

/// The pread bounce buffer per fill thread.
pub(crate) const BOUNCE: u64 = 8 << 20;
/// The longest time to live (seconds, ~317 years): keeps the deadline in range.
pub(crate) const MAX_TTL: f64 = 1e10;
/// Most clients served at once.
pub(crate) const MAX_CLIENTS: usize = 64;

/// The mapped segment.
pub(crate) struct Segment {
    pub(crate) fd: OwnedFd,
    pub(crate) base: *mut u8,
    pub(crate) total: u64,
}

#[derive(Default)]
pub(crate) struct Holder {
    pub(crate) seg: Option<Segment>,
    pub(crate) free_wait_s: f64,
    pub(crate) released: bool,
}

/// What a segment is built from and how.
pub(crate) struct Build<'a> {
    pub manifest: &'a Path,
    pub threads: usize,
    pub min_free_gb: f64,
    pub fill_floor_gb: f64,
    pub hf: Option<&'a Path>,
    pub from: Option<&'a str>,
    /// The shm name (31 characters at most); unlinked at once.
    pub shm_name: String,
    pub pid: i32,
}

/// Whether the fill should stop. Called from the fill and hash threads.
pub(crate) type Stop<'a> = &'a (dyn Fn() -> bool + Sync);

/// A filled, hashed, mlocked segment that is READY, held in `Holder::seg`, and what its `ready` event reports.
pub(crate) struct Built {
    pub total: u64,
    pub n_tensors: usize,
    pub data_off: u64,
    pub data_bytes: u64,
    pub name: String,
    pub create_ms: f64,
    pub fill_ms: f64,
    pub hash_ms: f64,
    pub wired: u64,
    pub resident_b: u64,
    pub compressed_b: u64,
    pub avail0: u64,
    pub evicted_gb: f64,
    pub fill_min_avail: u64,
    pub source_open_ms: f64,
    pub source_kind: &'static str,
    pub source_from: String,
    pub source_id: String,
    pub cs: String,
    pub mss: String,
    pub ls: String,
}

/// The stages of a fill: the min-free check, the source, the segment (created into `h.seg`), the fill under
/// its watchdog, the hash, mlock and READY. An error leaves `h.seg` for `Holder::release`.
pub(crate) fn build_segment(h: &mut Holder, b: &Build, stop: Stop) -> Result<Built> {
    let pid = b.pid;
    let floor = (b.fill_floor_gb * GB) as u64;
    let threads = b.threads.clamp(1, 64);

    let (raw, m, head) = read_manifest(b.manifest)?;
    let data_off = rup(HDR_FIXED + raw.len() as u64, PAGE);
    let total = data_off + m.data_bytes;
    let files_mode = b.hf.is_none() && b.from.is_none();
    let srcs = if files_mode { m.sources() } else { Vec::new() };

    // Discover eviction inputs only if short, and look outside the requested snapshot only if still short.
    let (avail0, evicted_gb) = admit(
        b,
        &raw,
        &srcs,
        total,
        available_bytes,
        evict_file,
        Duration::from_millis(500),
    )?;

    // the source, before the segment: a bad snapshot, plan or sender fails before 160 GB are mapped
    let t0 = Instant::now();
    let source = open_source(b, &m, &head, &srcs, threads)?;
    let source_open_ms = ms(t0);
    let (source_kind, source_from, source_id) = source.describe(b, &head);
    // create: shm_open, unlink the name at once (fd passing), size, map
    let t0 = Instant::now();
    let name = b.shm_name.clone();
    let seg = create_segment(&name, total)?;
    let base = seg.base;
    h.seg = Some(seg);
    let create_ms = ms(t0);
    let hdr = Header {
        magic: MAGIC,
        layout_version: LAYOUT_VERSION,
        state: STATE_FILLING,
        total_bytes: total,
        data_offset: data_off,
        data_bytes: m.data_bytes,
        n_tensors: m.tensors.len() as u64,
        manifest_bytes: raw.len() as u64,
        manifest_sha: m.sha,
        layout_sha: m.layout_sha,
        content_sha: [0; 32],
        created_unix: unix_s(),
        holder_pid: pid,
        flags: FLAG_UNLINKED,
        fill_ms: 0.0,
        hash_ms: 0.0,
    };
    // SAFETY: the mapping is page aligned and at least HDR_FIXED + manifest bytes long; nothing else writes it.
    unsafe {
        std::ptr::write(base as *mut Header, hdr);
        std::ptr::copy_nonoverlapping(raw.as_ptr(), base.add(HDR_FIXED as usize), raw.len());
    }

    // fill, under the watchdog
    // SAFETY: the data region lies inside the mapping.
    let data = SegPtr(unsafe { base.add(data_off as usize) });
    let t0 = Instant::now();
    let (err, fill_min_avail, first_err) =
        tracing::info_span!("fill", tensors = m.tensors.len(), threads)
            .in_scope(|| fill(&m.tensors, source, data, threads, floor, avail0, stop));
    let fill_ms = ms(t0);
    if stop() {
        bail!("interrupted during fill");
    }
    match err {
        FILL_FLOOR => bail!(
            "refusing: available memory fell to {:.1} GB < floor {:.1} GB during the fill; \
             released before the kernel would compress the segment",
            fill_min_avail as f64 / GB,
            floor as f64 / GB
        ),
        FILL_IO => bail!(
            "fill failed: {}",
            first_err.unwrap_or_else(|| "no reason".into())
        ),
        _ => {}
    }

    // hash, then publish: the state is stored last (release)
    let t0 = Instant::now();
    // SAFETY: the fill is over; nothing writes the data region from here on.
    let region = unsafe { std::slice::from_raw_parts(data.0, m.data_bytes as usize) };
    let content = content_sha(&m.tensors, region, threads, stop);
    let hash_ms = ms(t0);
    if stop() {
        bail!("interrupted during hash");
    }
    // lock the segment in memory before it turns ready: an idle segment must never be compressed (a design rule;
    // there is no unlocked mode). munmap on release unlocks it.
    // SAFETY: base/total are the live mapping made in create_segment.
    if unsafe { libc::mlock(base as *const c_void, total as usize) } != 0 {
        let e = std::io::Error::last_os_error();
        bail!(
            "mlock of the segment failed: {e} (segment {total} B = {:.2} GB; this process has {} B wired; \
             vm.user_wire_limit {} B)",
            total as f64 / GB,
            proc_wired_bytes(),
            sysctl_u64("vm.user_wire_limit")
        );
    }
    let wired = proc_wired_bytes();
    let (resident_b, compressed_b) = mincore_pages(base, total).unwrap_or_default();
    let hp = base as *mut Header;
    // SAFETY: hp points at the header written above; clients only read it once state is READY.
    unsafe {
        (*hp).content_sha = content;
        (*hp).fill_ms = fill_ms;
        (*hp).hash_ms = hash_ms;
        fence(Ordering::Release);
        let state = &*(base.add(offset_of!(Header, state)) as *const AtomicU32);
        state.store(STATE_READY, Ordering::Release);
    }
    Ok(Built {
        total,
        n_tensors: m.tensors.len(),
        data_off,
        data_bytes: m.data_bytes,
        name,
        create_ms,
        fill_ms,
        hash_ms,
        wired,
        resident_b,
        compressed_b,
        avail0,
        evicted_gb,
        fill_min_avail,
        source_open_ms,
        source_kind,
        source_from,
        source_id,
        cs: hex::encode(content),
        mss: hex::encode(m.sha),
        ls: hex::encode(m.layout_sha),
    })
}

impl Holder {
    /// The one release path: unmap and close the segment and wait for its pages to come back. Runs once.
    pub(crate) fn release(&mut self, reason: &str) {
        if self.released {
            return;
        }
        self.released = true;
        let t0 = Instant::now();
        // XNU frees a shm object's pages asynchronously (after the last unmap or the last mapper's exit): wait
        // until available memory has risen by 90 % of the segment's resident bytes before the part is reclaimed.
        let mut resident = 0.0;
        let pre = VmCounts::now();
        let wired_pre = proc_wired_bytes();
        if let Some(seg) = self.seg.take() {
            resident = mincore_frac(seg.base, seg.total).max(0.0) * seg.total as f64;
            // SAFETY: base/total are the mapping made in create_segment; nothing uses it any more. Unmapping
            // also unlocks it.
            unsafe { libc::munmap(seg.base.cast(), seg.total as usize) };
            drop(seg.fd);
        }
        let wired_post = proc_wired_bytes();
        let t_unmapped = unix_ms();
        let fw0 = Instant::now();
        let mut freed = resident < 1e9; // nothing worth waiting for
        while !freed && fw0.elapsed().as_secs_f64() < self.free_wait_s {
            if pages_back(&pre, &VmCounts::now(), resident as u64, page_size()) {
                freed = true;
            } else {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        let free_wait_ms = ms(fw0);
        let t_freed = unix_ms();
        event(json!({
            "event": "released", "reason": reason, "pid": std::process::id(),
            "release_ms": ms(t0), "resident_gb": resident / GB,
            "avail_gb_before_unmap": pre.available_bytes(page_size()) as f64 / GB,
            "wired_bytes_before_unmap": wired_pre, "wired_bytes_after_unmap": wired_post,
            "t_unmapped_unix_ms": t_unmapped, "pages_back": freed, "free_wait_ms": free_wait_ms,
            "t_pages_back_unix_ms": t_freed, "avail_gb_after_unmap": available_bytes() as f64 / GB,
            "t_unix_ms": unix_ms(),
        }));
    }
}

fn create_segment(name: &str, total: u64) -> Result<Segment> {
    let cname = CString::new(name)?;
    ensure!(
        name.len() <= 31,
        "shm names are limited to 31 characters on macOS"
    );
    // SAFETY: cname is a valid C string; the mode is passed as the variadic argument shm_open expects.
    let fd = unsafe {
        libc::shm_open(
            cname.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
            0o600 as libc::c_uint,
        )
    };
    ensure!(
        fd >= 0,
        "shm_open {name}: {}",
        std::io::Error::last_os_error()
    );
    // SAFETY: fd was just opened and is owned here; the name never outlives this line (fd-passing mode).
    let fd = unsafe {
        libc::shm_unlink(cname.as_ptr());
        OwnedFd::from_raw_fd(fd)
    };
    // SAFETY: plain syscalls on an owned fd.
    unsafe {
        ensure!(
            libc::ftruncate(fd.as_raw_fd(), total as libc::off_t) == 0,
            "ftruncate {total}: {}",
            std::io::Error::last_os_error()
        );
        let p = libc::mmap(
            std::ptr::null_mut(),
            total as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd.as_raw_fd(),
            0,
        );
        ensure!(
            p != libc::MAP_FAILED,
            "mmap: {}",
            std::io::Error::last_os_error()
        );
        Ok(Segment {
            fd,
            base: p.cast(),
            total,
        })
    }
}

/// A source fd that keeps its reads out of the unified buffer cache (aligned reads only) and reads no ahead into
/// speculative pages.
fn open_nocache(p: &Path) -> std::io::Result<File> {
    let f = File::open(p)?;
    // SAFETY: fcntl on an owned fd.
    unsafe {
        libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1);
        libc::fcntl(f.as_raw_fd(), libc::F_RDAHEAD, 0);
    }
    Ok(f)
}

/// The fill's error states.
const FILL_OK: u8 = 0;
const FILL_IO: u8 = 1;
const FILL_FLOOR: u8 = 2;

/// The data region, shared by the fill threads; each tensor's extent is written by one thread.
#[derive(Clone, Copy)]
struct SegPtr(*mut u8);
// SAFETY: fill threads write disjoint extents (one tensor each, claimed by an atomic counter).
unsafe impl Send for SegPtr {}
unsafe impl Sync for SegPtr {}

/// A PAGE-aligned bounce buffer.
struct Bounce {
    p: *mut u8,
    layout: std::alloc::Layout,
}

impl Bounce {
    fn new(len: usize) -> Self {
        let layout =
            std::alloc::Layout::from_size_align(len, PAGE as usize).expect("bounce layout");
        // SAFETY: layout has a nonzero size.
        let p = unsafe { std::alloc::alloc_zeroed(layout) };
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Bounce { p, layout }
    }

    fn slice(&mut self, len: usize) -> &mut [u8] {
        assert!(len <= self.layout.size());
        // SAFETY: p is valid and initialized (zeroed) for layout.size() bytes.
        unsafe { std::slice::from_raw_parts_mut(self.p, len) }
    }
}

impl Drop for Bounce {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout in new.
        unsafe { std::alloc::dealloc(self.p, self.layout) }
    }
}

/// Where the fill takes the tensors' bytes from (see the module doc).
enum Source {
    Files {
        files: Vec<File>,
        /// Each tensor's index into `files`.
        src_idx: Vec<usize>,
    },
    Hf(Box<HfTensors>),
    /// One connection per fill thread, past the hello.
    Net(Vec<net::Conn>),
}

impl Source {
    /// (kind, where from, `<hf_repo>@<hf_revision>` or "") for the `ready` event. The HF and net sources were
    /// checked against the manifest's provenance, so the manifest's names the bytes.
    fn describe(&self, a: &Build, head: &ManifestHead) -> (&'static str, String, String) {
        let src = head.source.as_deref().unwrap_or_default();
        let tok = |k: &str| {
            src.split_whitespace()
                .find_map(|t| t.strip_prefix(k)?.strip_prefix('='))
                .unwrap_or_default()
        };
        let id = if src.is_empty() {
            String::new()
        } else {
            format!("{}@{}", tok("hf_repo"), tok("hf_revision"))
        };
        let show = |p: Option<&Path>| p.map(|p| p.display().to_string());
        match self {
            Source::Files { .. } => ("files", a.manifest.display().to_string(), id),
            Source::Hf(_) => ("hf", show(a.hf).unwrap_or_default(), id),
            Source::Net(_) => ("net", a.from.map(str::to_string).unwrap_or_default(), id),
        }
    }
}

/// Opens the fill's source: the manifest's files, the HF snapshot (planned against the manifest), or `threads`
/// connections to the sender (each past the hello, so the sender sees them all before any tensor moves).
fn open_source(
    a: &Build,
    m: &Manifest,
    head: &ManifestHead,
    srcs: &[&Path],
    threads: usize,
) -> Result<Source> {
    if let Some(snap) = a.hf {
        return Ok(Source::Hf(Box::new(HfTensors::open(snap, m, head)?)));
    }
    if let Some(addr) = a.from {
        let (rank, size) = head.rank_size()?;
        // the sender refuses another layout, rank, size or provenance
        let hello = net::Hello {
            layout_sha: m.layout_sha,
            rank,
            size,
            source: head.source()?.to_string(),
        };
        let conns = (0..threads)
            .map(|_| net::Conn::connect(addr, &hello, net::TIMEOUT))
            .collect::<Result<Vec<_>>>()?;
        return Ok(Source::Net(conns));
    }
    let files = srcs
        .iter()
        .map(|s| open_nocache(s).with_context(|| format!("open {}", s.display())))
        .collect::<Result<Vec<_>>>()?;
    let src_idx = m
        .tensors
        .iter()
        .map(|t| srcs.iter().position(|s| *s == t.src).unwrap())
        .collect();
    Ok(Source::Files { files, src_idx })
}

/// What one fill thread starts with; `Files` threads allocate their bounce buffer themselves.
enum Seed {
    Files,
    Hf,
    Net(net::Conn),
}

/// Fills every tensor's extent from `source` on `threads` threads (one per connection for the net source), each
/// taking the next tensor from a shared counter. A watchdog samples available memory every 50 ms and stops the fill
/// under `floor`. Returns the fill state, the lowest available bytes seen, and the first error's text.
///
/// Files: each pread is 16 KiB aligned in file offset, length and buffer, into a per-thread bounce buffer, and the
/// tensor's (unaligned) slice is copied into the segment. With F_NOCACHE the reads go to the device without landing
/// in the page cache (a direct pread at the safetensors' unaligned offsets read every byte through the cache: 2 bytes
/// of free memory per segment byte). HF: the recipe converts into the extent (its reads are F_NOCACHE too). Net:
/// the bytes are read from the socket into the extent and checked by their SHA-256; each connection ends with BYE.
fn fill(
    tensors: &[Tensor],
    source: Source,
    data: SegPtr,
    threads: usize,
    floor: u64,
    avail0: u64,
    stop: Stop,
) -> (u8, u64, Option<String>) {
    let next = AtomicUsize::new(0);
    let err = AtomicU8::new(FILL_OK);
    let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let done = AtomicBool::new(false);
    let mut min_avail = avail0;
    let (files, src_idx, hft, seeds): (Vec<File>, Vec<usize>, Option<Box<HfTensors>>, Vec<Seed>) =
        match source {
            Source::Files { files, src_idx } => (
                files,
                src_idx,
                None,
                (0..threads).map(|_| Seed::Files).collect(),
            ),
            Source::Hf(h) => (
                vec![],
                vec![],
                Some(h),
                (0..threads).map(|_| Seed::Hf).collect(),
            ),
            Source::Net(c) => (vec![], vec![], None, c.into_iter().map(Seed::Net).collect()),
        };
    let (files, src_idx, hft) = (&files[..], &src_idx[..], hft.as_deref());
    let fail = |i: usize, e: anyhow::Error| {
        let msg = format!("{}: {e:#}", tensors[i].name);
        tracing::error!("[hold] fill {msg}");
        first_err.lock().expect("first_err").get_or_insert(msg);
        err.store(FILL_IO, Ordering::Relaxed);
    };
    let stopped = || err.load(Ordering::Relaxed) != FILL_OK || stop();
    std::thread::scope(|s| {
        let watch = s.spawn(|| {
            let mut lo = avail0;
            while !done.load(Ordering::Relaxed) {
                let a = available_bytes();
                lo = lo.min(a);
                if a < floor {
                    err.store(FILL_FLOOR, Ordering::Relaxed);
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            lo
        });
        let workers: Vec<_> = seeds
            .into_iter()
            .map(|seed| {
                let (fail, stopped, next, err) = (&fail, &stopped, &next, &err);
                s.spawn(move || {
                    let mut buf = matches!(seed, Seed::Files).then(|| Bounce::new(BOUNCE as usize));
                    let mut conn = match seed {
                        Seed::Net(c) => Some(c),
                        _ => None,
                    };
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= tensors.len() || stopped() {
                            break;
                        }
                        let t = &tensors[i];
                        // SAFETY: tensor i's extent lies inside the data region, and only this thread writes it
                        // (the files path writes it through `data` instead, so it never takes this slice).
                        let dst = || unsafe {
                            std::slice::from_raw_parts_mut(
                                data.0.add(t.offset as usize),
                                t.nbytes as usize,
                            )
                        };
                        let r = if let Some(b) = buf.as_mut() {
                            fill_tensor(t, &files[src_idx[i]], data, b, err, stop)
                                .map_err(anyhow::Error::from)
                        } else if let Some(c) = conn.as_mut() {
                            c.fetch(i, &t.name, dst(), stopped)
                        } else {
                            hft.expect("the HF source").write_into(i, dst())
                        };
                        if let Err(e) = r {
                            fail(i, e);
                        }
                    }
                    if let Some(c) = conn
                        && !stopped()
                        && let Err(e) = c.bye()
                    {
                        tracing::warn!("[hold] BYE to the sender: {e:#}");
                    }
                })
            })
            .collect();
        for w in workers {
            w.join().expect("fill thread");
        }
        done.store(true, Ordering::Relaxed);
        min_avail = watch.join().expect("watch thread");
    });
    // a last sample: a short fill may end before the watchdog's first
    let a_end = available_bytes();
    min_avail = min_avail.min(a_end);
    if a_end < floor {
        err.store(FILL_FLOOR, Ordering::Relaxed);
    }
    let first = first_err.into_inner().expect("first_err");
    (err.load(Ordering::Relaxed), min_avail, first)
}

// ---------------------------------------------------------------- the manifest's header and the HF source

/// What the holder and the sender read of a manifest's header line besides `Manifest::parse`'s fields: `rank=` and
/// `tp=` (repack and `hf-manifest` write both) and the provenance (`hf::Provenance`, `hf-manifest`'s only).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ManifestHead {
    pub rank: Option<u32>,
    pub size: Option<u32>,
    /// The provenance's header tokens (`hf_repo=... hf_revision=... leo_conversion=... hf_files=...`): the source
    /// id the HF and net sources compare.
    pub source: Option<String>,
}

impl ManifestHead {
    pub fn parse(raw: &[u8]) -> Result<ManifestHead> {
        let head = raw.split(|&b| b == b'\n').next().unwrap_or_default();
        let head = String::from_utf8_lossy(head);
        let field = |k: &str| {
            head.split_whitespace()
                .find_map(|t| t.strip_prefix(k)?.strip_prefix('='))
                .map(String::from)
        };
        Ok(ManifestHead {
            rank: field("rank").and_then(|v| v.parse().ok()),
            size: field("tp").and_then(|v| v.parse().ok()),
            source: hf::Provenance::from_manifest(raw)?.map(|p| p.header_tokens()),
        })
    }

    /// The provenance, which a converted segment's manifest must carry.
    pub fn source(&self) -> Result<&str> {
        self.source
            .as_deref()
            .ok_or_else(|| anyhow!("the manifest records no HF provenance (not from hf-manifest)"))
    }

    /// The rank and size, which the HF and net sources need.
    pub fn rank_size(&self) -> Result<(u32, u32)> {
        match (self.rank, self.size) {
            (Some(r), Some(n)) if r < n => Ok((r, n)),
            _ => bail!(
                "the manifest's header has no valid rank= and tp= (rank {:?}, tp {:?})",
                self.rank,
                self.size
            ),
        }
    }
}

/// Reads and parses a manifest: (its bytes, the parsed manifest, its header's extra fields).
pub fn read_manifest(p: &Path) -> Result<(Vec<u8>, Manifest, ManifestHead)> {
    let raw = std::fs::read(p).with_context(|| format!("cannot read {}", p.display()))?;
    let m = Manifest::parse(&raw).with_context(|| p.display().to_string())?;
    let head = ManifestHead::parse(&raw).with_context(|| p.display().to_string())?;
    Ok((raw, m, head))
}

/// A rank's tensors converted from an HF snapshot: `hf::plan` over the manifest's rows (name, dtype, shape,
/// nbytes), in manifest order. Shared by the holder's HF fill and the sender.
pub struct HfTensors {
    ck: hf::Checkpoint,
    recipes: Vec<hf::Recipe>,
    nbytes: Vec<u64>,
    source_id: String,
}

impl HfTensors {
    /// Opens the snapshot and plans the manifest's tensors (headers only). Refuses a snapshot whose provenance (of
    /// the files the plan uses) differs from the manifest's.
    pub fn open(snap: &Path, m: &Manifest, head: &ManifestHead) -> Result<HfTensors> {
        let (rank, size) = head.rank_size()?;
        let want = head.source()?;
        let ck = hf::Checkpoint::open(snap)
            .with_context(|| format!("open the HF snapshot {}", snap.display()))?;
        let layout = hf::layout_from_manifest(m)?;
        let recipes = hf::plan(&ck, &layout, rank as usize, size as usize)
            .with_context(|| format!("plan rank {rank} of {size} from {}", snap.display()))?;
        ensure!(
            recipes.len() == m.tensors.len(),
            "the plan has {} tensors, the manifest {}",
            recipes.len(),
            m.tensors.len()
        );
        let source_id = ck.provenance(hf::sources(&recipes))?.header_tokens();
        ensure!(
            source_id == want,
            "the snapshot {} is not the manifest's source: snapshot {source_id}; manifest {want}",
            snap.display()
        );
        Ok(HfTensors {
            ck,
            recipes,
            nbytes: m.tensors.iter().map(|t| t.nbytes).collect(),
            source_id,
        })
    }

    pub fn source_id(&self) -> String {
        self.source_id.clone()
    }

    /// Converts tensor `i` into `dst` (its extent, exactly its nbytes long).
    pub fn write_into(&self, i: usize, dst: &mut [u8]) -> Result<()> {
        let n = dst.len();
        let mut sink = hf::SliceSink::new(dst);
        self.recipes[i].write(&self.ck, &mut sink)?;
        ensure!(
            sink.written() == n,
            "{} bytes, the manifest says {n}",
            sink.written()
        );
        Ok(())
    }
}

/// `hf::Sink` over a closure.
struct FnSink<'a>(&'a mut dyn FnMut(&[u8]) -> Result<()>);

impl hf::Sink for FnSink<'_> {
    fn put(&mut self, b: &[u8]) -> Result<()> {
        (self.0)(b)
    }
}

impl net::Tensors for HfTensors {
    fn len(&self) -> usize {
        self.recipes.len()
    }

    fn nbytes(&self, i: usize) -> u64 {
        self.nbytes[i]
    }

    fn write(&self, i: usize, out: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()> {
        self.recipes[i].write(&self.ck, &mut FnSink(out))
    }
}
/// One tensor: [s, e) in the file, read as [pos, pos + k) with pos and k PAGE multiples (the last read may stop at
/// EOF).
fn fill_tensor(
    t: &Tensor,
    f: &File,
    data: SegPtr,
    buf: &mut Bounce,
    err: &AtomicU8,
    stop: Stop,
) -> std::io::Result<()> {
    let (s, e) = (t.src_offset, t.src_offset + t.nbytes);
    let mut pos = s & !(PAGE - 1);
    while pos < e && err.load(Ordering::Relaxed) == FILL_OK && !stop() {
        let k = rup(e - pos, PAGE).min(BOUNCE);
        let r = f.read_at(buf.slice(k as usize), pos)? as u64;
        if r == 0 {
            return Err(std::io::Error::new(ErrorKind::UnexpectedEof, "EOF"));
        }
        let (a, b) = (pos.max(s), (pos + r).min(e));
        if b > a {
            // SAFETY: [t.offset + a - s, + b - a) lies inside this tensor's extent, which only this thread writes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buf.p.add((a - pos) as usize),
                    data.0.add((t.offset + a - s) as usize),
                    (b - a) as usize,
                )
            };
        }
        if r < k && b < e {
            // short read before the tensor's end: the file is shorter than its header says
            return Err(std::io::Error::new(
                ErrorKind::UnexpectedEof,
                format!("short read {r} at {pos}"),
            ));
        }
        pos += k;
    }
    Ok(())
}

/// Preserve the second sample for files and net fills (net has no local sources to evict).
fn admit(
    b: &Build,
    raw: &[u8],
    srcs: &[&Path],
    total: u64,
    mut available: impl FnMut() -> u64,
    mut evict: impl FnMut(&Path) -> Result<bool>,
    settle: Duration,
) -> Result<(u64, f64)> {
    let min_free = (b.min_free_gb * GB) as u64;
    let before = available();
    let mut avail = before;
    let mut attempts = 0;
    if !leaves_min_free(avail, total, min_free) {
        let mut retry = |paths: Vec<PathBuf>, best_effort| -> Result<bool> {
            for p in paths {
                match evict(&p) {
                    Ok(attempted) => attempts += usize::from(attempted),
                    Err(e) if best_effort => {
                        tracing::warn!(path = %p.display(), error = %e, "skipping sibling HF eviction");
                    }
                    Err(e) => return Err(e),
                }
            }
            std::thread::sleep(settle);
            avail = available();
            Ok(leaves_min_free(avail, total, min_free))
        };
        if let Some(snap) = b.hf {
            if let Some(own) = hf::Provenance::from_manifest(raw)?
                && let Some(hub) = eviction_hub(snap, &own)
            {
                let mut seen = BTreeSet::new();
                let paths = hf_eviction_paths(&hub, &own, &mut seen);
                if paths.is_empty() || !retry(paths, false)? {
                    let others = sibling_eviction_paths(b.manifest, &hub, &mut seen);
                    if !others.is_empty() {
                        retry(others, true)?;
                    }
                }
            }
        } else {
            retry(srcs.iter().map(|p| p.to_path_buf()).collect(), false)?;
        }
    }
    let delta = (avail as f64 - before as f64) / GB;
    if !leaves_min_free(avail, total, min_free) {
        let report = if attempts == 0 {
            "no".to_string()
        } else {
            format!("attempted on {attempts} files, available delta {delta:+.1} GB")
        };
        bail!(
            "refusing: available (free + speculative + purgeable + reusable + reclaimable inactive) {:.1} GB - segment \
             {:.1} GB < {:.1} GB (sources evicted: {report})",
            avail as f64 / GB,
            total as f64 / GB,
            min_free as f64 / GB,
        );
    }
    Ok((avail, if attempts == 0 { -1.0 } else { delta }))
}

fn hf_repo_dir(hub: &Path, p: &hf::Provenance) -> Option<PathBuf> {
    let (org, name) = p.repo.split_once('/')?;
    let normal = |s: &str| {
        !s.contains('/') && matches!(Path::new(s).components().next(), Some(Component::Normal(_)))
    };
    (normal(org) && normal(name) && !org.contains("--"))
        .then(|| hub.join(format!("models--{org}--{name}")))
}

fn eviction_hub(snap: &Path, p: &hf::Provenance) -> Option<PathBuf> {
    let snap = std::path::absolute(snap).ok()?;
    let hub = snap.ancestors().nth(3)?;
    let expected = hf_repo_dir(hub, p)?.join("snapshots").join(&p.revision);
    if snap != expected {
        return None;
    }
    hub.canonicalize().ok()
}

/// Trust only manifest-named regular files in the matching snapshot or LFS blobs at their declared SHA path.
/// Open the canonical path, not the snapshot symlink. Reject repo/snapshot directories redirected elsewhere.
fn hf_eviction_paths(hub: &Path, p: &hf::Provenance, seen: &mut BTreeSet<PathBuf>) -> Vec<PathBuf> {
    let Some(repo) = hf_repo_dir(hub, p) else {
        return Vec::new();
    };
    let snap = repo.join("snapshots").join(&p.revision);
    if !snap.canonicalize().is_ok_and(|s| s == snap) {
        return Vec::new();
    }
    p.files
        .iter()
        .filter_map(|(file, sha)| {
            let file = Path::new(file);
            if !file.components().all(|c| matches!(c, Component::Normal(_))) {
                return None;
            }
            let path = snap.join(file);
            let target = path.canonicalize().ok()?;
            let lfs = [repo.join("blobs"), hub.join("blobs")]
                .iter()
                .any(|root| target == root.join(sha) || target == root.join(&sha[..2]).join(sha));
            ((target == path || lfs) && target.is_file() && seen.insert(target.clone()))
                .then_some(target)
        })
        .collect()
}

fn sibling_provenance(path: &Path) -> Result<Option<hf::Provenance>> {
    // Bound header reads; do not follow links or block if a sibling was replaced with a pipe.
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    ensure!(f.metadata()?.is_file(), "not a regular file");
    let mut raw = Vec::new();
    BufReader::new(f.take(1 << 20)).read_until(b'\n', &mut raw)?;
    ensure!(raw.ends_with(b"\n"), "missing or oversized header");
    hf::Provenance::from_manifest(&raw)
}

fn sibling_eviction_paths(
    manifest: &Path,
    hub: &Path,
    seen: &mut BTreeSet<PathBuf>,
) -> Vec<PathBuf> {
    let dir = manifest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => {
            tracing::debug!(path = %dir.display(), error = %e, "skipping sibling HF eviction");
            return Vec::new();
        }
    };
    let mut paths = Vec::new();
    for entry in entries.take(256).flatten() {
        let path = entry.path();
        if path.file_name() == manifest.file_name()
            || path.extension().is_none_or(|ext| ext != "tsv")
            || !entry.file_type().is_ok_and(|t| t.is_file())
        {
            continue;
        }
        match sibling_provenance(&path) {
            Ok(Some(p)) => paths.extend(hf_eviction_paths(hub, &p, seen)),
            result => {
                tracing::debug!(path = %path.display(), ?result, "skipping sibling HF eviction manifest")
            }
        }
    }
    paths
}

/// Attempts to drop a file's cached pages and reports its residency before and after, and the syscall result.
/// Returns whether msync ran, not whether it succeeded.
fn evict_file(p: &Path) -> Result<bool> {
    let f = File::open(p).with_context(|| format!("open {}", p.display()))?;
    let len = f.metadata()?.len();
    if len == 0 {
        return Ok(false);
    }
    let t0 = Instant::now();
    // SAFETY: a read-only shared mapping of an open file, unmapped before return.
    unsafe {
        let m = libc::mmap(
            std::ptr::null_mut(),
            len as usize,
            libc::PROT_READ,
            libc::MAP_SHARED,
            f.as_raw_fd(),
            0,
        );
        ensure!(
            m != libc::MAP_FAILED,
            "mmap {}: {}",
            p.display(),
            std::io::Error::last_os_error()
        );
        let before = mincore_frac(m.cast(), len);
        let rc = libc::msync(m, len as usize, libc::MS_INVALIDATE);
        let after = mincore_frac(m.cast(), len);
        libc::munmap(m, len as usize);
        event(
            json!({"event": "evict", "file": p.display().to_string(), "bytes": len, "resident_before": before,
                     "resident_after": after, "rc": rc, "ms": ms(t0)}),
        );
    }
    Ok(true)
}

/// The resident fraction of a mapping (mincore), or -1 on error.
fn mincore_frac(p: *mut u8, len: u64) -> f64 {
    let n = len.div_ceil(page_size()) as usize;
    if n == 0 {
        return 0.0;
    }
    let mut v = vec![0 as libc::c_char; n];
    // SAFETY: v has one byte per page of [p, p + len).
    if unsafe { libc::mincore(p.cast(), len as usize, v.as_mut_ptr()) } != 0 {
        return -1.0;
    }
    v.iter().filter(|&&b| b & 1 != 0).count() as f64 / n as f64
}

/// mincore's flag for a page of the mapping that was paged out: to the compressor (or swap), for an shm segment.
const MINCORE_PAGED_OUT: libc::c_char = 0x20;

/// (resident bytes, compressed or paged-out bytes) of a mapping (mincore); None on error.
pub(crate) fn mincore_pages(p: *mut u8, len: u64) -> Option<(u64, u64)> {
    let ps = page_size();
    let n = len.div_ceil(ps) as usize;
    let mut v = vec![0 as libc::c_char; n];
    // SAFETY: v has one byte per page of [p, p + len).
    if n > 0 && unsafe { libc::mincore(p.cast(), len as usize, v.as_mut_ptr()) } != 0 {
        return None;
    }
    let count = |flag: libc::c_char| v.iter().filter(|&&b| b & flag != 0).count() as u64 * ps;
    Some((
        count(libc::MINCORE_INCORE as libc::c_char),
        count(MINCORE_PAGED_OUT),
    ))
}

/// The bytes this process has wired (proc_pid_rusage's ri_wired_size: the locked segment while it is mapped).
fn proc_wired_bytes() -> u64 {
    // SAFETY: rusage_info_v2 is plain data that proc_pid_rusage fills for the RUSAGE_INFO_V2 flavor.
    unsafe {
        let mut ri: libc::rusage_info_v2 = std::mem::zeroed();
        let rc = libc::proc_pid_rusage(
            std::process::id() as c_int,
            libc::RUSAGE_INFO_V2,
            (&mut ri as *mut libc::rusage_info_v2).cast(),
        );
        if rc == 0 { ri.ri_wired_size } else { 0 }
    }
}

// ---------------------------------------------------------------- sockets

pub(crate) fn pollin(fd: RawFd) -> libc::pollfd {
    libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    }
}

pub(crate) fn poll(pf: &mut [libc::pollfd], timeout_ms: c_int) -> c_int {
    // SAFETY: pf is a valid pollfd array of its length.
    unsafe { libc::poll(pf.as_mut_ptr(), pf.len() as libc::nfds_t, timeout_ms) }
}

/// Sends `msg` with `fd` attached (SCM_RIGHTS).
pub(crate) fn send_fd(sock: RawFd, fd: RawFd, msg: &[u8]) -> std::io::Result<()> {
    let mut cbuf = [0u64; 4]; // >= CMSG_SPACE(sizeof(int)), aligned for cmsghdr
    // SAFETY: msghdr/iovec point at live buffers; CMSG_* stay inside cbuf (checked below).
    unsafe {
        let space = libc::CMSG_SPACE(size_of::<c_int>() as u32) as usize;
        assert!(space <= size_of::<[u64; 4]>());
        let mut iov = libc::iovec {
            iov_base: msg.as_ptr() as *mut c_void,
            iov_len: msg.len(),
        };
        let mut mh: libc::msghdr = std::mem::zeroed();
        mh.msg_iov = &mut iov;
        mh.msg_iovlen = 1;
        mh.msg_control = cbuf.as_mut_ptr().cast();
        mh.msg_controllen = space as libc::socklen_t;
        let c = libc::CMSG_FIRSTHDR(&mh);
        (*c).cmsg_level = libc::SOL_SOCKET;
        (*c).cmsg_type = libc::SCM_RIGHTS;
        (*c).cmsg_len = libc::CMSG_LEN(size_of::<c_int>() as u32) as libc::socklen_t;
        std::ptr::copy_nonoverlapping(
            (&fd as *const c_int).cast::<u8>(),
            libc::CMSG_DATA(c),
            size_of::<c_int>(),
        );
        if libc::sendmsg(sock, &mh, 0) == msg.len() as isize {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    }
}

/// The connected peer's pid (LOCAL_PEERPID), or 0.
pub(crate) fn peer_pid(s: &UnixStream) -> i32 {
    let mut pid: libc::pid_t = 0;
    let mut len = size_of::<libc::pid_t>() as libc::socklen_t;
    // SAFETY: pid and len are valid for the call.
    unsafe {
        libc::getsockopt(
            s.as_raw_fd(),
            libc::SOL_LOCAL,
            libc::LOCAL_PEERPID,
            (&mut pid as *mut libc::pid_t).cast(),
            &mut len,
        )
    };
    pid
}

// ---------------------------------------------------------------- output and clocks

/// One JSON object per line (see `events`).
pub(crate) fn event(v: serde_json::Value) {
    crate::events::emit(v);
}

pub(crate) fn ms(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1e3
}

pub(crate) fn unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

pub(crate) fn unix_s() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::fs;
    use std::os::unix::fs::symlink;

    const G: u64 = 1_000_000_000;

    fn build(manifest: &Path) -> Build<'_> {
        Build {
            manifest,
            hf: None,
            from: None,
            min_free_gb: 24.0,
            fill_floor_gb: 24.0,
            threads: 1,
            shm_name: String::new(),
            pid: 0,
        }
    }

    #[test]
    fn hf_admission_evicts_only_safe_manifest_inputs_in_order() {
        let tmp = tempfile::tempdir().unwrap();
        let tmp = tmp.path().canonicalize().unwrap();
        let hub = tmp.join("hub");
        let repo = hub.join("models--o--a");
        let rev = "1".repeat(40);
        let own = repo.join("snapshots").join(&rev);
        let other = hub.join("models--o--b/snapshots").join(&rev);
        let sha = "a".repeat(64);
        let shared_sha = "b".repeat(64);
        let rogue_sha = "c".repeat(64);
        let own_blob = repo.join("blobs").join(&sha);
        let shared_blob = hub.join("blobs/bb").join(&shared_sha);
        let rogue_blob = repo.join("blobs").join(&rogue_sha);
        let own_plain = own.join("c.safetensors");
        let other_plain = other.join("ok.safetensors");
        let outside = tmp.join(&rogue_sha);
        for p in [
            &own_blob,
            &shared_blob,
            &own_plain,
            &other_plain,
            &outside,
            &rogue_blob,
        ] {
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, b"weights").unwrap();
        }
        symlink(&own_blob, own.join("a.safetensors")).unwrap();
        symlink(&shared_blob, own.join("b.safetensors")).unwrap();
        symlink(&shared_blob, other.join("duplicate.safetensors")).unwrap();
        symlink(&outside, own.join("outside.safetensors")).unwrap();
        symlink(&outside, other.join("outside.safetensors")).unwrap();
        symlink(&shared_blob, other.join("wrong-blob.safetensors")).unwrap();
        let header = |repo, rev: &str, files| {
            format!(
                "{MANIFEST_PREFIX} page=16384 data_bytes=0 n=0 layout_sha256={} rank=0 tp=2 hf_repo={repo} hf_revision={rev} leo_conversion=1 hf_files={files}\n",
                hex::encode(Sha256::digest([]))
            )
        };
        let raw = header(
            "o/a",
            &rev,
            format!(
                "a.safetensors:{sha},b.safetensors:{shared_sha},c.safetensors:{sha},outside.safetensors:{rogue_sha},../../blobs/{rogue_sha}:{rogue_sha}"
            ),
        );
        let manifests = tmp.join("manifests");
        fs::create_dir(&manifests).unwrap();
        let manifest = manifests.join("model.tsv");
        fs::write(&manifest, &raw).unwrap();
        fs::write(manifests.join("model.rank1.tsv"), &raw).unwrap();
        fs::write(manifests.join("garbage.tsv"), "garbage\n").unwrap();
        fs::write(manifests.join("files.tsv"), format!("{MANIFEST_PREFIX}\n")).unwrap();
        fs::write(
            manifests.join("missing.tsv"),
            header("o/b", &"2".repeat(40), format!("ok.safetensors:{sha}")),
        )
        .unwrap();
        fs::write(manifests.join("sibling.tsv"), header("o/b", &rev, format!(
            "ok.safetensors:{sha},outside.safetensors:{rogue_sha},wrong-blob.safetensors:{sha},duplicate.safetensors:{shared_sha},{}:{rogue_sha}", rogue_blob.display()
        ))).unwrap();

        let mut b = build(&manifest);
        b.hf = Some(&own);
        let expected = [own_blob, shared_blob, own_plain, other_plain];
        for (mut samples, should_fail) in [
            (&[(84 * G, 0)][..], false),
            (&[(80 * G, 0), (84 * G, 3)][..], false),
            (&[(80 * G, 0), (81 * G, 3), (85 * G, 4)][..], false),
            (
                &[(84 * G - 2, 0), (84 * G - 2, 3), (84 * G - 1, 4)][..],
                true,
            ),
        ] {
            let initial = samples[0].0;
            let (last, count) = *samples.last().unwrap();
            let calls = RefCell::new(Vec::new());
            // A hot admission never even parses the provenance for eviction discovery.
            let input = if count == 0 {
                b"bad manifest"
            } else {
                raw.as_bytes()
            };
            let result = admit(
                &b,
                input,
                &[],
                60 * G,
                || {
                    let (&(mem, n), rest) = samples.split_first().expect("unexpected memory probe");
                    samples = rest;
                    assert_eq!(calls.borrow().len(), n);
                    mem
                },
                |p| {
                    calls.borrow_mut().push(p.to_owned());
                    // A failure to open a sibling does not supersede the final memory check.
                    ensure!(!should_fail || p != expected[3], "sibling open failed");
                    Ok(true)
                },
                Duration::ZERO,
            );
            assert_eq!(calls.into_inner(), expected[..count]);
            assert!(samples.is_empty());
            if should_fail {
                let message = result.unwrap_err().to_string();
                assert!(message.starts_with("refusing: available"), "{message}");
                assert!(message.contains("84.0 GB - segment 60.0 GB < 24.0 GB (sources evicted: attempted on 3 files, available delta +0.0 GB)"), "{message}");
            } else {
                let delta = if count == 0 {
                    -1.0
                } else {
                    (last - initial) as f64 / GB
                };
                assert_eq!(result.unwrap(), (last, delta));
            }
        }
    }

    #[test]
    fn admission_without_hf_sources_preserves_files_and_net_rechecks() {
        let mut b = build(Path::new("manifest.tsv"));
        for from in [None, Some("127.0.0.1:1")] {
            b.from = from;
            let files = [Path::new("source")];
            let srcs = if from.is_none() { &files[..] } else { &[] };
            let mut samples = [80 * G, 84 * G].into_iter();
            let mut calls = Vec::new();
            let result = admit(
                &b,
                b"",
                srcs,
                60 * G,
                || samples.next().unwrap(),
                |p| {
                    calls.push(p.to_owned());
                    Ok(true)
                },
                Duration::ZERO,
            );
            assert_eq!(
                result.unwrap(),
                (84 * G, if from.is_none() { 4.0 } else { -1.0 })
            );
            assert_eq!(calls, srcs);
            assert_eq!(samples.next(), None);
        }
        b.from = None;
        b.hf = Some(Path::new("snapshot"));
        let mut samples = [80 * G].into_iter();
        let error = admit(
            &b,
            format!("{MANIFEST_PREFIX}\n").as_bytes(),
            &[],
            60 * G,
            || samples.next().unwrap(),
            |_| panic!("no local HF sources"),
            Duration::ZERO,
        )
        .unwrap_err();
        assert!(error.to_string().ends_with("(sources evicted: no)"));
    }

    #[test]
    fn content_sha_is_sha_of_digests() {
        let data: Vec<u8> = (0..3 * 16384u32).map(|i| (i * 7 + 3) as u8).collect();
        let t = |off: u64, nb: u64| Tensor {
            name: format!("t{off}"),
            dtype: "U8".into(),
            shape: nb.to_string(),
            offset: off,
            nbytes: nb,
            src: PathBuf::new(),
            src_offset: 0,
        };
        let ts = vec![t(0, 100), t(16384, 16384), t(32768, 1)];
        let mut cat = Vec::new();
        for x in &ts {
            cat.extend_from_slice(&Sha256::digest(
                &data[x.offset as usize..(x.offset + x.nbytes) as usize],
            ));
        }
        let want: [u8; 32] = Sha256::digest(&cat).into();
        assert_eq!(content_sha(&ts, &data, 1, &|| false), want);
        assert_eq!(content_sha(&ts, &data, 8, &|| false), want);
        assert_eq!(
            content_sha(&[], &data, 4, &|| false),
            <[u8; 32]>::from(Sha256::digest(b""))
        );
    }

    #[test]
    fn pages_back_ignores_the_file_cache_term() {
        // host-a's release of a 160 GB segment (measured): before the unmap the inactive count held the segment's own
        // pages, so the file-cache term was the whole 74 GB of file cache; after it the inactive count fell to 39 GB
        // and capped the term. With the term, available rose 124.7 GB < 0.9 x 160 GB and the release waited out
        // its 30 s; free_bytes rose by the segment.
        let gb = |x: f64| (x * 1e9 / 16384.0) as u64;
        let pre = VmCounts {
            free: gb(26.0),
            speculative: gb(0.02),
            purgeable: gb(0.03),
            reusable: gb(0.1),
            inactive: gb(117.0),
            file_backed: gb(74.0),
        };
        let post = VmCounts {
            free: gb(186.0),
            inactive: gb(38.9),
            ..pre
        };
        let seg = 159_997_034_496u64;
        let rise = |f: fn(&VmCounts, u64) -> u64| (f(&post, 16384) - f(&pre, 16384)) as f64 / 1e9;
        assert!(
            (rise(VmCounts::available_bytes) - 124.9).abs() < 0.5,
            "{}",
            rise(VmCounts::available_bytes)
        );
        assert!(rise(VmCounts::available_bytes) < 0.9 * seg as f64 / 1e9);
        assert!(pages_back(&pre, &post, seg, 16384));
        // not yet back: half the segment freed
        let half = VmCounts {
            free: gb(106.0),
            ..post
        };
        assert!(!pages_back(&pre, &half, seg, 16384));
    }

    #[test]
    fn min_free_rule() {
        let g = 1_000_000_000u64;
        assert!(leaves_min_free(100 * g, 60 * g, 24 * g));
        assert!(leaves_min_free(84 * g, 60 * g, 24 * g));
        assert!(!leaves_min_free(84 * g - 1, 60 * g, 24 * g));
        assert!(!leaves_min_free(50 * g, 60 * g, 0));
        assert!(leaves_min_free(60 * g, 60 * g, 0));
        // the production floors are the project rule: 24 GB left after the segment, 24 GB floor during the fill
        assert_eq!((MIN_FREE_GB, FILL_FLOOR_GB), (24.0, 24.0));
    }
}
