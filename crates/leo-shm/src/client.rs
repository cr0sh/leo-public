//! Shared-memory client: attaches to a segment holder ([`crate::scoped`], segment format v1 `KSHMW01`) and serves
//! its tensors without copying.
//!
//! Attach: connect to the holder's socket, prove the lease (the users lock's descriptor, SCM_RIGHTS), receive the 24-byte greeting with the segment fd (SCM_RIGHTS), map the
//! segment read-only (a stray write faults instead of corrupting every rank's weights), check the header (magic,
//! version, READY, sizes), the segment's manifest against the header, and the caller's manifest file against the
//! segment's `manifest_sha256` (a segment built from another manifest is refused as stale).
//!
//! Tensors are found by name (the segment's manifest names each once): a segment needs no files on disk once
//! filled. What the bytes were made from is the segment's provenance, checked by the caller (leo-weights) against
//! the model dir it serves (`segment_manifest`).
//!
//! Every failed check of what the holder serves (greeting magic, header, manifests, a tensor missing) is a
//! `Refused` (exit `EXIT_REFUSED`), one line: the cause with both values, the segment's model dir and
//! holder pid, and the fix `leoctl hold --replace`. Not reaching the holder (no socket, no greeting, no fd) and
//! local I/O failures are ordinary errors.
//!
//! The client contract: the holder must outlive every mapping. `exit_on_bye` watches the socket and ends the
//! process with exit 3 on BYE (release) or EOF (holder gone, kill -9 included); `_exit` drops every mapping and
//! Metal buffer at once.

use std::collections::HashMap;
use std::ffi::c_int;
use std::fmt;
use std::io::{ErrorKind, Read};
use std::mem::{offset_of, size_of};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail, ensure};
use sha2::{Digest, Sha256};

use crate::format::{
    HDR_FIXED, HELLO_MAGIC, Header, Hello, LAYOUT_VERSION, MAGIC, MANIFEST_PREFIX, Manifest, PAGE,
    STATE_READY,
};

/// The exit code of a process whose holder sent BYE or went away.
pub const EXIT_HOLDER_GONE: i32 = 3;

/// The exit code of a process refused by the weights it was given; leo-rank maps `Refused` to it.
pub const EXIT_REFUSED: i32 = 7;

static EXIT_HOOK: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Installs the callback run by the BYE/EOF watcher immediately before process exit.
/// Call before or after [`Client::exit_on_bye`]; the hook is read when the watcher exits.
pub fn set_exit_hook(f: fn()) {
    let _ = EXIT_HOOK.set(f);
}

/// The weights were refused: a segment that does not serve the caller, or loading would not fit. One line.
#[derive(Debug)]
pub struct Refused(pub String);

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "refused: {}", self.0)
    }
}

impl std::error::Error for Refused {}

/// A `Refused` for a segment `who` (`holder`) serves: the cause, who, and the fix.
fn refused(cause: impl fmt::Display, who: &str) -> anyhow::Error {
    Refused(format!("{cause}; {who}; fix: leoctl hold --replace")).into()
}

/// Who serves the segment, for the refusals' messages: "segment model_dir M, holder pid P (socket S)".
/// `seg_md` is the segment's own manifest's model dir; when the segment has none to read, the caller's manifest's
/// is named as such. `greeting_ok`: the greeting's magic matched (else its pid may be garbage, and says so).
fn holder(
    seg_md: Option<&str>,
    file_md: Option<&str>,
    pid: i32,
    greeting_ok: bool,
    sock: &Path,
) -> String {
    let md = match seg_md {
        Some(m) => m.to_string(),
        None => format!(
            "unknown (no manifest in the segment; the client's manifest names {})",
            file_md.unwrap_or("none")
        ),
    };
    let caveat = if greeting_ok {
        ""
    } else {
        " (from a greeting not understood)"
    };
    format!(
        "segment model_dir {md}, holder pid {pid}{caveat} (socket {})",
        sock.display()
    )
}

/// The `model_dir=` of a v1 manifest's first line.
fn head_model_dir(raw: &[u8]) -> Option<String> {
    let head = raw.split(|&b| b == b'\n').next()?;
    std::str::from_utf8(head)
        .ok()?
        .strip_prefix(MANIFEST_PREFIX)?
        .split_whitespace()
        .find_map(|t| t.strip_prefix("model_dir="))
        .map(str::to_string)
}

/// The model dir of the manifest a mapped segment carries at `HDR_FIXED`, read without trusting the header (its
/// first line, within 64 KiB).
fn segment_model_dir(map: &Mapping) -> Option<String> {
    let end = map.total.min(HDR_FIXED as usize + (64 << 10));
    let start = HDR_FIXED as usize;
    if end <= start {
        return None;
    }
    // SAFETY: [start, end) is inside the mapping.
    let head = unsafe { std::slice::from_raw_parts(map.base.add(start), end - start) };
    let line = head.split(|&b| b == b'\n').next()?;
    (line.len() < head.len()).then(|| head_model_dir(line))?
}

/// How long attach waits for the holder's greeting.
const GREETING_TIMEOUT: Duration = Duration::from_secs(10);

/// How long an attach may take to hand its proof to the holder.
const PROOF_TIMEOUT: Duration = Duration::from_secs(2);

/// The client's first message; the users lock's descriptor rides on it (SCM_RIGHTS).
pub(crate) const PROOF_MSG: &[u8] = b"LEOUSERS1\n";

/// A close-on-exec duplicate of `fd`: the same open file description, so the same lock.
fn dup_cloexec(fd: RawFd) -> Result<OwnedFd> {
    // SAFETY: fcntl F_DUPFD_CLOEXEC on a descriptor the caller holds open; the new one is owned here.
    let new = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
    ensure!(
        new >= 0,
        "dup of the users lock descriptor: {}",
        std::io::Error::last_os_error()
    );
    // SAFETY: new is a fresh descriptor this call owns.
    Ok(unsafe { OwnedFd::from_raw_fd(new) })
}

pub struct Client {
    map: Mapping,
    hdr: Header,
    manifest: Manifest,
    /// The segment's model dir, holder pid and socket, for `tensor`'s refusals.
    who: String,
    /// Tensor name -> index into `manifest.tensors`.
    index: HashMap<String, usize>,
    /// The holder connection; `exit_on_bye` moves it to the watcher. Never closed while the process lives.
    sock: Mutex<Option<UnixStream>>,
    /// The users lock's descriptor, kept for the mapping's life (declared last: dropped after the
    /// mapping is unmapped).
    _users: OwnedFd,
}

/// A tensor in the segment. `ptr` is valid (read-only) while the `Client` lives.
pub struct TensorRef {
    pub ptr: *const u8,
    pub nbytes: usize,
    pub dtype: String,
    pub shape: Vec<i32>,
}

/// The read-only segment mapping.
struct Mapping {
    base: *const u8,
    total: usize,
}

// SAFETY: a read-only shared mapping, never written through and unmapped only on drop.
unsafe impl Send for Mapping {}
// SAFETY: as above; concurrent reads of immutable memory.
unsafe impl Sync for Mapping {}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: base/total are this mapping's; nothing refers to it once its Client is gone.
        unsafe { libc::munmap(self.base as *mut libc::c_void, self.total) };
    }
}

impl Client {
    /// Attaches to the holder at `sock`, whose segment must have been built from `manifest` (this exact file). Before
    /// the holder hands out the segment it is shown `users`, the descriptor of this process's shared hold of the
    /// generation's `users.lock` (the descriptor it inherited from its grant), and the client keeps a duplicate of it
    /// for as long as the mapping lives. A holder that finds no proof sends nothing. A `Refused` comes back as is (it
    /// names the socket); other errors in the context of the holder.
    pub fn attach_leased(sock: &Path, manifest: &Path, users: RawFd) -> Result<Self> {
        let who = || {
            format!(
                "attach to the segment holder at {} (manifest {})",
                sock.display(),
                manifest.display()
            )
        };
        let keep = dup_cloexec(users).with_context(who)?;
        attach(sock, manifest, keep).map_err(|e| {
            if e.is::<Refused>() {
                return e;
            }
            e.context(who())
        })
    }

    /// The tensor `name` of the segment.
    pub fn tensor(&self, name: &str) -> Result<TensorRef> {
        let &i = self
            .index
            .get(name)
            .ok_or_else(|| refused(format!("{name} is not in the segment"), &self.who))?;
        let t = &self.manifest.tensors[i];
        let shape = if t.shape.is_empty() {
            Vec::new()
        } else {
            t.shape
                .split(',')
                .map(|d| d.parse::<i32>())
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| {
                    self.refuse(format!(
                        "{name}: shape {:?} in the segment manifest: {e}",
                        t.shape
                    ))
                })?
        };
        // In bounds: Manifest::parse checked offset + nbytes <= data_bytes, attach data_offset + data_bytes <= total.
        let at = (self.hdr.data_offset + t.offset) as usize;
        Ok(TensorRef {
            // SAFETY: inside the mapping (above).
            ptr: unsafe { self.map.base.add(at) },
            nbytes: t.nbytes as usize,
            dtype: t.dtype.clone(),
            shape,
        })
    }

    /// A `Refused` for `cause`, naming this segment (model dir, holder pid, socket) and the fix, as the client's own
    /// refusals do: for a caller's check of what the segment serves.
    pub fn refuse(&self, cause: impl fmt::Display) -> anyhow::Error {
        refused(cause, &self.who)
    }

    /// The manifest the segment carries (its exact bytes, `manifest_sha256` checked at attach): its header line holds
    /// the segment's provenance.
    pub fn segment_manifest(&self) -> &[u8] {
        // SAFETY: [HDR_FIXED, HDR_FIXED + manifest_bytes) is inside the mapping (checked at attach), which lives as
        // long as self.
        unsafe {
            std::slice::from_raw_parts(
                self.map.base.add(HDR_FIXED as usize),
                self.hdr.manifest_bytes as usize,
            )
        }
    }

    /// The segment's whole size, header and manifest included (the holder's `total_bytes`).
    pub fn total_bytes(&self) -> u64 {
        self.hdr.total_bytes
    }

    /// The segment's layout hash (no paths: both ranks of one sharding agree).
    pub fn layout_sha(&self) -> [u8; 32] {
        self.hdr.layout_sha
    }

    /// From now on this process lives only as long as the holder: on BYE or EOF it logs one JSON line on stderr
    /// and exits with `EXIT_HOLDER_GONE`. Idempotent.
    pub fn exit_on_bye(&self) {
        let Some(s) = self.sock.lock().expect("client socket lock").take() else {
            return;
        };
        std::thread::Builder::new()
            .name("leo-shm-watch".into())
            .spawn(move || watch(s))
            .expect("spawn the leo-shm watcher");
    }
}

/// A magic's text up to its NUL.
fn magic(m: &[u8; 8]) -> String {
    let end = m.iter().position(|&b| b == 0).unwrap_or(m.len());
    String::from_utf8_lossy(&m[..end]).into_owned()
}

/// Returns a `Refused` naming the cause, the segment (`who`) and the fix unless `cond` holds.
macro_rules! refuse {
    ($cond:expr, $who:expr, $($cause:tt)+) => {
        if !$cond {
            return Err(refused(format!($($cause)+), &$who));
        }
    };
}

fn attach(sock: &Path, manifest_path: &Path, users: OwnedFd) -> Result<Client> {
    let stream = UnixStream::connect(sock).context("connect")?;
    stream.set_read_timeout(Some(GREETING_TIMEOUT))?;
    stream.set_write_timeout(Some(PROOF_TIMEOUT))?;
    crate::holder::send_fd(stream.as_raw_fd(), users.as_raw_fd(), PROOF_MSG)
        .context("send the users lock")?;
    let (hello, fd) = recv_hello(&stream)?;
    // SAFETY: fstat into a zeroed stat on an owned fd.
    let size = unsafe {
        let mut st: libc::stat = std::mem::zeroed();
        ensure!(
            libc::fstat(fd.as_raw_fd(), &mut st) == 0,
            "fstat: {}",
            std::io::Error::last_os_error()
        );
        st.st_size as u64
    };
    let total = usize::try_from(size)?;
    // Mapped before any check, so every refusal can name the segment's own model dir.
    let map = if size >= HDR_FIXED {
        // SAFETY: a fresh read-only shared mapping of the whole segment; checked for MAP_FAILED.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        ensure!(
            base != libc::MAP_FAILED,
            "mmap: {}",
            std::io::Error::last_os_error()
        );
        Some(Mapping {
            base: base.cast(),
            total,
        })
    } else {
        None
    };
    drop(fd); // the mapping keeps the segment
    // The caller's manifest: its model dir names the segment only when the segment has no manifest to read.
    let raw = std::fs::read(manifest_path);
    let file_md = raw.as_deref().ok().and_then(head_model_dir);
    let seg_md = map.as_ref().and_then(segment_model_dir);
    let greeting_ok = hello.magic == HELLO_MAGIC;
    let who = holder(
        seg_md.as_deref(),
        file_md.as_deref(),
        hello.holder_pid,
        greeting_ok,
        sock,
    );
    refuse!(
        greeting_ok,
        who,
        "holder greeting magic {:?}, client expects {:?}",
        magic(&hello.magic),
        magic(&HELLO_MAGIC)
    );
    refuse!(
        size == hello.total_bytes,
        who,
        "segment size {size} B, greeting says {} B",
        hello.total_bytes
    );
    let Some(map) = map else {
        return Err(refused(
            format!("segment of {size} B has no header (needs {HDR_FIXED} B)"),
            &who,
        ));
    };

    // The holder stores `state` last with release ordering: acquire it before reading the rest.
    // SAFETY: the mapping is page aligned and at least HDR_FIXED long; `state` is a u32 at its offset.
    let state = unsafe { &*(map.base.add(offset_of!(Header, state)) as *const AtomicU32) }
        .load(Ordering::Acquire);
    // SAFETY: as above; Header is plain old data.
    let hdr: Header = unsafe { std::ptr::read(map.base as *const Header) };
    refuse!(
        hdr.magic == MAGIC,
        who,
        "segment magic {:?}, client expects {:?}",
        magic(&hdr.magic),
        magic(&MAGIC)
    );
    refuse!(
        hdr.layout_version == LAYOUT_VERSION,
        who,
        "segment layout version {}, client expects {LAYOUT_VERSION}",
        hdr.layout_version
    );
    refuse!(
        state == STATE_READY,
        who,
        "segment state {state} (not ready), client needs {STATE_READY} (ready)"
    );
    let data_end = hdr.data_offset.checked_add(hdr.data_bytes);
    refuse!(
        hdr.total_bytes == size
            && hdr.data_offset.is_multiple_of(PAGE)
            && data_end.is_some_and(|e| e <= size)
            && hdr
                .manifest_bytes
                .checked_add(HDR_FIXED)
                .is_some_and(|e| e <= hdr.data_offset),
        who,
        "segment header sizes inconsistent (total_bytes {} vs size {size}, data_offset {}, data_bytes {}, \
         manifest_bytes {})",
        hdr.total_bytes,
        hdr.data_offset,
        hdr.data_bytes,
        hdr.manifest_bytes
    );

    // SAFETY: [HDR_FIXED, HDR_FIXED + manifest_bytes) is inside the mapping (checked above).
    let seg_manifest = unsafe {
        std::slice::from_raw_parts(
            map.base.add(HDR_FIXED as usize),
            hdr.manifest_bytes as usize,
        )
    };
    let manifest = match Manifest::parse(seg_manifest) {
        Ok(m) => m,
        Err(e) => return Err(refused(format!("segment manifest unreadable: {e:#}"), &who)),
    };
    refuse!(
        manifest.sha == hdr.manifest_sha,
        who,
        "segment header manifest_sha256 {}, its manifest hashes to {}",
        hex::encode(hdr.manifest_sha),
        hex::encode(manifest.sha)
    );
    let mut differ = Vec::new();
    if manifest.layout_sha != hdr.layout_sha {
        differ.push(format!(
            "layout_sha256 {} vs {}",
            hex::encode(hdr.layout_sha),
            hex::encode(manifest.layout_sha)
        ));
    }
    if manifest.tensors.len() as u64 != hdr.n_tensors {
        differ.push(format!(
            "n_tensors {} vs {}",
            hdr.n_tensors,
            manifest.tensors.len()
        ));
    }
    if manifest.data_bytes != hdr.data_bytes {
        differ.push(format!(
            "data_bytes {} vs {}",
            hdr.data_bytes, manifest.data_bytes
        ));
    }
    refuse!(
        differ.is_empty(),
        who,
        "segment header vs its manifest: {}",
        differ.join(", ")
    );
    let raw = raw.with_context(|| format!("read {}", manifest_path.display()))?;
    let want: [u8; 32] = Sha256::digest(&raw).into();
    refuse!(
        want == hdr.manifest_sha,
        who,
        "manifest file {} sha256 {}, segment manifest_sha256 {}",
        manifest_path.display(),
        hex::encode(want),
        hex::encode(hdr.manifest_sha)
    );

    let mut index: HashMap<String, usize> = HashMap::with_capacity(manifest.tensors.len());
    for (i, t) in manifest.tensors.iter().enumerate() {
        refuse!(
            index.insert(t.name.clone(), i).is_none(),
            who,
            "segment manifest names {} twice",
            t.name
        );
    }
    stream.set_read_timeout(None)?;
    Ok(Client {
        map,
        hdr,
        manifest,
        who,
        index,
        sock: Mutex::new(Some(stream)),
        _users: users,
    })
}

/// The holder's greeting and the segment fd riding on it (SCM_RIGHTS).
fn recv_hello(s: &UnixStream) -> Result<(Hello, OwnedFd)> {
    let mut msg = [0u8; Hello::SIZE];
    let mut cbuf = [0u64; 4]; // >= CMSG_SPACE(sizeof(int)), aligned for cmsghdr
    // SAFETY: CMSG_SPACE is arithmetic.
    let space = unsafe { libc::CMSG_SPACE(size_of::<c_int>() as u32) } as usize;
    assert!(space <= size_of::<[u64; 4]>());
    let mut iov = libc::iovec {
        iov_base: msg.as_mut_ptr().cast(),
        iov_len: msg.len(),
    };
    // SAFETY: an all-zero msghdr is valid; it points at live buffers of the stated sizes below.
    let mut mh: libc::msghdr = unsafe { std::mem::zeroed() };
    mh.msg_iov = &mut iov;
    mh.msg_iovlen = 1;
    mh.msg_control = cbuf.as_mut_ptr().cast();
    let n = loop {
        mh.msg_controllen = space as libc::socklen_t;
        // SAFETY: as above.
        let n = unsafe { libc::recvmsg(s.as_raw_fd(), &mut mh, libc::MSG_WAITALL) };
        if n >= 0 {
            break n;
        }
        let e = std::io::Error::last_os_error();
        if e.kind() != ErrorKind::Interrupted {
            bail!("no greeting: {e}");
        }
    };
    // Take the fd first, so it is closed on every error below.
    // SAFETY: CMSG_FIRSTHDR/CMSG_DATA stay inside cbuf (msg_controllen is what the kernel filled in).
    let fd = unsafe {
        let c = libc::CMSG_FIRSTHDR(&mh);
        if !c.is_null()
            && (*c).cmsg_level == libc::SOL_SOCKET
            && (*c).cmsg_type == libc::SCM_RIGHTS
            && (*c).cmsg_len as usize >= libc::CMSG_LEN(size_of::<c_int>() as u32) as usize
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
        n as usize == Hello::SIZE,
        "short greeting ({n} of {} bytes)",
        Hello::SIZE
    );
    let fd = fd.ok_or_else(|| anyhow!("the holder sent no segment fd"))?;
    Ok((Hello::from_bytes(&msg), fd))
}

/// The watcher: blocks on the holder socket until BYE, EOF or an error, then ends the process.
fn watch(mut s: UnixStream) -> ! {
    let mut b = [0u8; 64];
    let reason = loop {
        match s.read(&mut b) {
            Ok(0) => break "eof",
            Ok(k) if b[..k].windows(3).any(|w| w == b"BYE") => break "bye",
            Ok(_) => {}
            Err(e) if matches!(e.kind(), ErrorKind::Interrupted | ErrorKind::WouldBlock) => {}
            Err(_) => break "error",
        }
    };
    if let Some(hook) = EXIT_HOOK.get() {
        hook();
    }
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let line = format!(
        "{{\"event\":\"leo_shm_exit\",\"reason\":\"{reason}\",\"pid\":{},\"t_unix_ms\":{ms}}}\n",
        std::process::id()
    );
    // SAFETY: write(2) of a live buffer, then _exit: no destructors, every mapping and buffer goes at once.
    unsafe {
        libc::write(2, line.as_ptr().cast(), line.len());
        libc::_exit(EXIT_HOLDER_GONE)
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::os::unix::net::UnixListener;
    use std::sync::atomic::AtomicUsize;
    use std::thread::JoinHandle;

    use std::path::PathBuf;

    use super::*;
    use crate::format::{STATE_FILLING, layout_line, rup};
    use crate::holder::send_fd;
    use crate::repack;
    use crate::scoped::recv_proof;

    /// A model dir with two safetensors files, and its planned manifest written next to it.
    struct Shard {
        dir: tempfile::TempDir,
        manifest: PathBuf,
        text: String,
    }

    fn write_st(p: &Path, tensors: &[(&str, &str, &[u64], Vec<u8>)]) {
        let mut ents = Vec::new();
        let mut data = Vec::new();
        for (name, dt, shape, bytes) in tensors {
            ents.push(format!(
                "\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":{shape:?},\"data_offsets\":[{},{}]}}",
                data.len(),
                data.len() + bytes.len()
            ));
            data.extend_from_slice(bytes);
        }
        let h = format!("{{{}}}", ents.join(","));
        let mut b = (h.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(h.as_bytes());
        b.extend_from_slice(&data);
        std::fs::write(p, b).unwrap();
    }

    fn shard() -> Shard {
        let dir = tempfile::tempdir().unwrap();
        let md = dir.path().join("tp2");
        std::fs::create_dir(&md).unwrap();
        write_st(
            &md.join("model-00001.safetensors"),
            &[
                ("a", "BF16", &[2, 3], (0..12).collect()),
                (
                    "b",
                    "U8",
                    &[20000],
                    (0..20000).map(|i| (i * 7) as u8).collect(),
                ),
            ],
        );
        write_st(
            &md.join("model-00002.safetensors"),
            &[("c", "F32", &[], vec![1, 2, 3, 4])],
        );
        std::fs::write(
            md.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00001.safetensors","b":"model-00001.safetensors","c":"model-00002.safetensors"}}"#,
        )
        .unwrap();
        let text = repack::plan(&md).unwrap().text;
        let manifest = dir.path().join("m.tsv");
        std::fs::write(&manifest, &text).unwrap();
        Shard {
            dir,
            manifest,
            text,
        }
    }

    /// An unlinked shm object of `total` bytes (zeros).
    fn shm_fd(total: u64) -> OwnedFd {
        static N: AtomicUsize = AtomicUsize::new(0);
        let name = CString::new(format!(
            "/leo-t.{}.{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ))
        .unwrap();
        // SAFETY: test-only syscalls on a fresh, owned fd.
        unsafe {
            let fd = libc::shm_open(
                name.as_ptr(),
                libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
                0o600 as libc::c_uint,
            );
            assert!(fd >= 0, "shm_open: {}", std::io::Error::last_os_error());
            libc::shm_unlink(name.as_ptr());
            let fd = OwnedFd::from_raw_fd(fd);
            assert_eq!(libc::ftruncate(fd.as_raw_fd(), total as libc::off_t), 0);
            fd
        }
    }

    /// An unlinked shm segment holding `text`'s manifest and its tensors' bytes, after `edit` changed the header.
    fn segment(text: &str, edit: impl FnOnce(&mut Header)) -> (OwnedFd, u64) {
        segment_with(text, edit, |_| {})
    }

    /// `segment`, then `scribble` changes its bytes.
    fn segment_with(
        text: &str,
        edit: impl FnOnce(&mut Header),
        scribble: impl FnOnce(&mut [u8]),
    ) -> (OwnedFd, u64) {
        let m = Manifest::parse(text.as_bytes()).unwrap();
        let data_offset = rup(HDR_FIXED + text.len() as u64, PAGE);
        let total = data_offset + m.data_bytes;
        let fd = shm_fd(total);
        // SAFETY: test-only syscalls on a fresh, owned fd and mapping.
        unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                total as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            ) as *mut u8;
            assert_ne!(p as *mut libc::c_void, libc::MAP_FAILED);
            let seg = std::slice::from_raw_parts_mut(p, total as usize);
            seg[HDR_FIXED as usize..][..text.len()].copy_from_slice(text.as_bytes());
            for t in &m.tensors {
                let src = std::fs::read(&t.src).unwrap();
                let at = (data_offset + t.offset) as usize;
                seg[at..at + t.nbytes as usize]
                    .copy_from_slice(&src[t.src_offset as usize..][..t.nbytes as usize]);
            }
            let mut h = Header {
                magic: MAGIC,
                layout_version: LAYOUT_VERSION,
                state: STATE_READY,
                total_bytes: total,
                data_offset,
                data_bytes: m.data_bytes,
                n_tensors: m.tensors.len() as u64,
                manifest_bytes: text.len() as u64,
                manifest_sha: m.sha,
                layout_sha: m.layout_sha,
                ..Header::default()
            };
            edit(&mut h);
            std::ptr::write(p as *mut Header, h);
            scribble(std::slice::from_raw_parts_mut(p, total as usize));
            libc::munmap(p.cast(), total as usize);
            (fd, total)
        }
    }

    /// A one-connection fake holder at `dir/s.sock`: takes the client's proof, sends `hello`, with `fd` when given; keeps the connection
    /// until the test joins it.
    fn serve(dir: &Path, hello: Hello, fd: Option<OwnedFd>) -> (PathBuf, JoinHandle<UnixStream>) {
        let sock = dir.join("s.sock");
        let _ = std::fs::remove_file(&sock);
        let l = UnixListener::bind(&sock).unwrap();
        let h = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            recv_proof(&s).unwrap();
            match fd {
                Some(fd) => send_fd(s.as_raw_fd(), fd.as_raw_fd(), &hello.to_bytes()).unwrap(),
                None => std::io::Write::write_all(&mut s, &hello.to_bytes()).unwrap(),
            }
            s
        });
        (sock, h)
    }

    /// An attach whose users lock is any open file (the fake holder does not check it).
    fn attach(sock: &Path, manifest: &Path) -> Result<Client> {
        let users = std::fs::File::open("/dev/null").unwrap();
        Client::attach_leased(sock, manifest, users.as_raw_fd())
    }

    fn hello(total: u64) -> Hello {
        Hello {
            magic: HELLO_MAGIC,
            total_bytes: total,
            holder_pid: std::process::id() as i32,
            pad: 0,
        }
    }

    /// Attaches to a fake holder serving `text`'s segment (header edited by `edit`) with `manifest` as the file.
    fn attach_with(
        sh: &Shard,
        text: &str,
        edit: impl FnOnce(&mut Header),
        greet: impl FnOnce(&mut Hello),
    ) -> Result<Client> {
        let (fd, total) = segment(text, edit);
        let mut hi = hello(total);
        greet(&mut hi);
        let (sock, h) = serve(sh.dir.path(), hi, Some(fd));
        let c = attach(&sock, &sh.manifest);
        drop(h.join().unwrap());
        c
    }

    fn err(r: Result<Client>) -> anyhow::Error {
        match r {
            Ok(_) => panic!("attach succeeded"),
            Err(e) => e,
        }
    }

    /// `e` is a one-line `Refused` naming `cause`, the segment (model dir tp2, holder pid `pid`) and the fix.
    fn assert_refused(e: &anyhow::Error, cause: &str, pid: &str) {
        assert_refused_as(e, cause, "segment model_dir tp2,", pid);
    }

    /// `assert_refused` with the segment's model dir text `md`.
    fn assert_refused_as(e: &anyhow::Error, cause: &str, md: &str, pid: &str) {
        assert!(e.downcast_ref::<Refused>().is_some(), "not Refused: {e:#}");
        assert_eq!(EXIT_REFUSED, 7);
        let m = format!("{e}");
        assert!(!m.contains('\n') && m.starts_with("refused: "), "{m}");
        let pid = format!("holder pid {pid} ");
        for want in [cause, md, &pid, "fix: leoctl hold --replace"] {
            assert!(m.contains(want), "{want:?} missing in {m}");
        }
        if !pid.contains("not understood") {
            assert!(!m.contains("not understood"), "{m}");
        }
    }

    fn pid() -> String {
        std::process::id().to_string()
    }

    #[test]
    fn attaches_and_serves_tensors() {
        let sh = shard();
        let c = attach_with(&sh, &sh.text, |_| {}, |_| {}).unwrap();
        let m = Manifest::parse(sh.text.as_bytes()).unwrap();
        assert_eq!(c.layout_sha(), m.layout_sha);
        let f1 = sh.dir.path().join("tp2/model-00001.safetensors");
        let raw = std::fs::read(&f1).unwrap();
        let a = c.tensor("a").unwrap();
        let b = c.tensor("b").unwrap();
        assert_eq!(
            (a.dtype.as_str(), a.shape.as_slice(), a.nbytes),
            ("BF16", &[2, 3][..], 12)
        );
        assert_eq!(
            (b.dtype.as_str(), b.shape.as_slice(), b.nbytes),
            ("U8", &[20000][..], 20000)
        );
        // a at offset 0, b at the next page of the data region
        assert_eq!(b.ptr as usize - a.ptr as usize, PAGE as usize);
        for (t, at) in [(&a, m.tensors[0].src_offset), (&b, m.tensors[1].src_offset)] {
            // SAFETY: the client lives.
            let got = unsafe { std::slice::from_raw_parts(t.ptr, t.nbytes) };
            assert_eq!(got, &raw[at as usize..][..t.nbytes]);
        }
        // a scalar
        let s = c.tensor("c").unwrap();
        assert_eq!((s.dtype.as_str(), s.shape.len(), s.nbytes), ("F32", 0, 4));
        // SAFETY: the client lives.
        assert_eq!(
            unsafe { std::slice::from_raw_parts(s.ptr, 4) },
            [1, 2, 3, 4]
        );
        // the segment's own manifest, verbatim
        assert_eq!(c.segment_manifest(), sh.text.as_bytes());

        // the source files are not needed once the segment is filled
        let (fd, total) = segment(&sh.text, |_| {});
        std::fs::remove_dir_all(sh.dir.path().join("tp2")).unwrap();
        let (sock, h) = serve(sh.dir.path(), hello(total), Some(fd));
        let c = attach(&sock, &sh.manifest).unwrap();
        drop(h.join().unwrap());
        let a2 = c.tensor("a").unwrap();
        // SAFETY: the client lives.
        let got = unsafe { std::slice::from_raw_parts(a2.ptr, a2.nbytes) };
        assert_eq!(got, &raw[m.tensors[0].src_offset as usize..][..12]);
    }

    /// `text` with its header's `layout_sha256` recomputed over its rows.
    fn rehash(text: &str) -> String {
        let (head, body) = text.split_once('\n').unwrap();
        let mut lay = Sha256::new();
        for l in body.lines() {
            let f: Vec<&str> = l.split('\t').collect();
            lay.update(layout_line(
                f[0],
                f[1],
                f[2],
                f[3].parse().unwrap(),
                f[4].parse().unwrap(),
            ));
        }
        let old = head
            .split_whitespace()
            .find_map(|t| t.strip_prefix("layout_sha256="))
            .unwrap();
        format!(
            "{}\n{body}",
            head.replace(old, &hex::encode(lay.finalize()))
        )
    }

    #[test]
    fn tensor_lookup_is_by_name() {
        let sh = shard();
        let c = attach_with(&sh, &sh.text, |_| {}, |_| {}).unwrap();
        let p = pid();
        // a name the segment does not have
        let e = c.tensor("nope").err().expect("tensor succeeded");
        assert_refused(&e, "nope is not in the segment", &p);

        // a segment whose manifest names one tensor twice is refused at attach
        let dup = rehash(&sh.text.replace("\nc\tF32", "\na\tF32"));
        assert_ne!(dup, sh.text);
        std::fs::write(&sh.manifest, &dup).unwrap();
        let e = err(attach_with(&sh, &dup, |_| {}, |_| {}));
        assert_refused(&e, "segment manifest names a twice", &p);

        // a shape the manifest cannot express as i32 dimensions
        let wide = rehash(&sh.text.replace("\tBF16\t2,3\t", "\tBF16\t2,x\t"));
        std::fs::write(&sh.manifest, &wide).unwrap();
        let c = attach_with(&sh, &wide, |_| {}, |_| {}).unwrap();
        let e = c.tensor("a").err().expect("tensor succeeded");
        assert_refused(&e, "a: shape \"2,x\" in the segment manifest", &p);
    }

    #[test]
    fn each_attach_mismatch_is_refused() {
        let sh = shard();
        let t = &sh.text;
        let m = Manifest::parse(t.as_bytes()).unwrap();
        let total = rup(HDR_FIXED + t.len() as u64, PAGE) + m.data_bytes;
        let data_offset = rup(HDR_FIXED + t.len() as u64, PAGE);
        let p = pid();
        let p_bad = format!("{p} (from a greeting not understood)");
        let case =
            |edit: fn(&mut Header), greet: fn(&mut Hello)| err(attach_with(&sh, t, edit, greet));
        let cases: Vec<(anyhow::Error, String, &str)> = vec![
            (
                case(|_| {}, |h| h.magic = *b"KSHMWXX\0"),
                r#"holder greeting magic "KSHMWXX", client expects "KSHMWFD""#.into(),
                &p_bad,
            ),
            (
                case(|_| {}, |h| h.total_bytes += PAGE),
                format!("segment size {total} B, greeting says {} B", total + PAGE),
                &p,
            ),
            (
                case(|h| h.magic = *b"KSHMW00\0", |_| {}),
                r#"segment magic "KSHMW00", client expects "KSHMW01""#.into(),
                &p,
            ),
            (
                case(|h| h.layout_version = 2, |_| {}),
                "segment layout version 2, client expects 1".into(),
                &p,
            ),
            (
                case(|h| h.state = STATE_FILLING, |_| {}),
                "segment state 0 (not ready), client needs 1 (ready)".into(),
                &p,
            ),
            (
                case(|h| h.data_offset += 8, |_| {}),
                format!(
                    "segment header sizes inconsistent (total_bytes {total} vs size {total}, data_offset {}, \
                     data_bytes {}, manifest_bytes {})",
                    data_offset + 8,
                    m.data_bytes,
                    t.len()
                ),
                &p,
            ),
            (
                case(|h| h.manifest_sha[0] ^= 1, |_| {}),
                format!(
                    "segment header manifest_sha256 {}, its manifest hashes to {}",
                    hex::encode({
                        let mut s = m.sha;
                        s[0] ^= 1;
                        s
                    }),
                    hex::encode(m.sha)
                ),
                &p,
            ),
            (
                case(|h| h.n_tensors += 1, |_| {}),
                format!(
                    "segment header vs its manifest: n_tensors {} vs {}",
                    m.tensors.len() + 1,
                    m.tensors.len()
                ),
                &p,
            ),
            (
                case(|h| h.layout_sha[0] ^= 1, |_| {}),
                "segment header vs its manifest: layout_sha256 ".into(),
                &p,
            ),
            // the segment's manifest bytes cut short (corrupt)
            (
                case(|h| h.manifest_bytes -= 1, |_| {}),
                "segment manifest unreadable: ".into(),
                &p,
            ),
        ];
        for (e, cause, pid) in &cases {
            assert_refused(e, cause, pid);
        }

        // the caller's manifest file differs from the segment's
        let other = format!("{t}\n");
        std::fs::write(&sh.manifest, &other).unwrap();
        let e = err(attach_with(&sh, t, |_| {}, |_| {}));
        let cause = format!(
            "manifest file {} sha256 {}, segment manifest_sha256 {}",
            sh.manifest.display(),
            hex::encode(Sha256::digest(other.as_bytes())),
            hex::encode(m.sha)
        );
        assert_refused(&e, &cause, &p);
        std::fs::write(&sh.manifest, t).unwrap();
    }

    /// Early refusals name the segment's own model dir (read from its manifest without trusting the header) and the
    /// greeting's pid; only a segment without a manifest falls back to the caller's model dir, said as such.
    #[test]
    fn early_refusals_name_the_segment() {
        let sh = shard();
        let t = &sh.text;
        let p = pid();
        // the caller's manifest names another model dir: the segment's own wins
        std::fs::write(
            &sh.manifest,
            t.replacen("model_dir=tp2", "model_dir=other", 1),
        )
        .unwrap();
        let e = err(attach_with(&sh, t, |_| {}, |h| h.magic = *b"KSHMWXX\0"));
        assert_refused(
            &e,
            "holder greeting magic",
            &format!("{p} (from a greeting not understood)"),
        );
        let e = err(attach_with(&sh, t, |h| h.magic = *b"KSHMW00\0", |_| {}));
        assert_refused(&e, "segment magic", &p);

        // a segment whose manifest is unreadable, and one too small for a header: the caller's, said as such
        let fallback = "segment model_dir unknown (no manifest in the segment; the client's manifest names other),";
        let (fd, total) = segment_with(
            t,
            |h| h.magic = *b"KSHMW00\0",
            |s| s[HDR_FIXED as usize] = b'X',
        );
        let (sock, h) = serve(sh.dir.path(), hello(total), Some(fd));
        let e = err(attach(&sock, &sh.manifest));
        drop(h.join().unwrap());
        assert_refused_as(&e, "segment magic", fallback, &p);
        // (a plain file: macOS rounds shm objects up to a page)
        let small = sh.dir.path().join("small");
        std::fs::write(&small, [0u8; 100]).unwrap();
        let fd = OwnedFd::from(std::fs::File::open(&small).unwrap());
        let (sock, h) = serve(sh.dir.path(), hello(100), Some(fd));
        let e = err(attach(&sock, &sh.manifest));
        drop(h.join().unwrap());
        assert_refused_as(
            &e,
            "segment of 100 B has no header (needs 4096 B)",
            fallback,
            &p,
        );
    }

    #[test]
    fn transient_failures_are_not_refused() {
        let sh = shard();
        let transient = |e: anyhow::Error, want: &str| {
            assert!(e.downcast_ref::<Refused>().is_none(), "Refused: {e:#}");
            let m = format!("{e:#}");
            assert!(
                m.contains(want) && m.contains("attach to the segment holder"),
                "{m}"
            );
        };
        let (sock, h) = serve(sh.dir.path(), hello(1 << 20), None);
        let e = err(attach(&sock, &sh.manifest));
        drop(h.join().unwrap());
        transient(e, "no segment fd");
        // A holder ends its output without a greeting. Keep the accepted stream alive until attach returns:
        // on macOS, if the peer disconnects entirely first, setting SO_RCVTIMEO can fail with EINVAL before
        // recvmsg has a chance to report EOF.
        let sock = sh.dir.path().join("t.sock");
        let l = UnixListener::bind(&sock).unwrap();
        let h = std::thread::spawn(move || {
            let (s, _) = l.accept().unwrap();
            s.shutdown(std::net::Shutdown::Write).unwrap();
            s
        });
        let e = err(attach(&sock, &sh.manifest));
        drop(h.join().unwrap());
        transient(e, "short greeting (0 of 24 bytes)");
        // nobody listening
        let e = err(attach(&sh.dir.path().join("none.sock"), &sh.manifest));
        transient(e, "connect");
    }
    fn write_hook_marker() {
        let path = std::env::var_os("LEO_SHM_EXIT_HOOK_MARKER").expect("marker path");
        std::fs::write(path, b"hook ran").unwrap();
    }

    #[test]
    fn exit_hook_runs_on_bye_before_exit() {
        if std::env::var_os("LEO_SHM_EXIT_HOOK_MARKER").is_some() {
            set_exit_hook(write_hook_marker);
            let (watcher, mut holder) = UnixStream::pair().unwrap();
            std::thread::spawn(move || {
                std::io::Write::write_all(&mut holder, b"BYE").unwrap();
            });
            watch(watcher);
        }

        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("hook-ran");
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "client::tests::exit_hook_runs_on_bye_before_exit",
            ])
            .env("LEO_SHM_EXIT_HOOK_MARKER", &marker)
            .status()
            .unwrap();
        assert_eq!(status.code(), Some(EXIT_HOLDER_GONE));
        assert_eq!(std::fs::read(marker).unwrap(), b"hook ran");
    }
}
