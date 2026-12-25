//! The streamed fill: host-a converts a rank's tensors and sends them over plain TCP on en4 to that rank's holder
//! on host-b (`scoped::send_part` on host-a, `scoped::Source::Net` on host-b). Pull based, one TCP connection per fill
//! thread, every tensor checked by its SHA-256.
//!
//! The protocol (little endian):
//!
//! ```text
//! client: "LEOHF01\0" u32 version  layout_sha[32]  u32 rank  u32 size  u32 len  source[len]   (the hello)
//! server: "OK\0\0" u32 len  source[len]      or      "ERR\0" u32 len  msg[len]     (then it closes)
//! client: "REQ\0" u32 i                                                            (tensor i of the manifest)
//! server: u64 nbytes  bytes[nbytes]  sha256(bytes)[32]
//!     or: u64::MAX  u32 len  msg[len]                                              (it cannot send tensor i)
//! client: "BYE\0" u32 0                                                            (done; both close)
//! ```
//!
//! The server checks the hello against its own manifest: layout, rank, size and source (the provenance's header
//! tokens, `hf::Provenance::header_tokens`), so a holder of another snapshot revision is refused before any byte
//! moves. The client reads each tensor straight
//! into its segment extent, hashing as it reads, and fails naming the tensor on a short stream, a size or digest
//! mismatch, or a timeout. Both sides set read and write timeouts on their sockets (60 s). A sender that cannot
//! finish a tensor it began closes the connection (a short stream for the client).
//!
//! The sender serves until every connection that passed the hello has closed (at least one did), or its caller stops
//! it. It binds the given address only. Events are JSON lines:
//! `listening`, `conn`, `refused`, `bye`, `conn_error`, `done`.

use std::io::{BufWriter, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::json;
use sha2::{Digest, Sha256};

/// The hello's magic.
pub const MAGIC: [u8; 8] = *b"LEOHF01\0";
pub const VERSION: u32 = 1;
/// Socket read and write timeouts on both sides, and the client's connect timeout.
pub const TIMEOUT: Duration = Duration::from_secs(60);
/// The response header that announces an error instead of a tensor.
const ERR_NBYTES: u64 = u64::MAX;
/// Longest error message or source id accepted.
const MAX_MSG: u32 = 64 << 10;
/// The client's read chunk (hashed as it lands).
const CHUNK: usize = 8 << 20;

/// What both ends agree on before any tensor moves.
#[derive(Clone, Debug, PartialEq)]
pub struct Hello {
    pub layout_sha: [u8; 32],
    pub rank: u32,
    pub size: u32,
    /// The manifest's provenance (header tokens).
    pub source: String,
}

impl Hello {
    /// The fixed part: magic, version, layout_sha, rank, size.
    const FIXED: usize = 8 + 4 + 32 + 4 + 4;

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(Self::FIXED + 4 + self.source.len());
        b.extend_from_slice(&MAGIC);
        b.extend_from_slice(&VERSION.to_le_bytes());
        b.extend_from_slice(&self.layout_sha);
        b.extend_from_slice(&self.rank.to_le_bytes());
        b.extend_from_slice(&self.size.to_le_bytes());
        let _ = put_msg(&mut b, b"", &self.source);
        b
    }

    /// Reads a client's hello; an `io::Error` for a stream that failed, any other error for a bad hello.
    pub fn read(r: &mut impl Read) -> Result<Hello> {
        let mut b = [0u8; Self::FIXED];
        r.read_exact(&mut b)?;
        ensure!(b[0..8] == MAGIC, "bad magic {:?}", &b[0..8]);
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().expect("4 bytes"));
        let v = u32_at(8);
        ensure!(
            v == VERSION,
            "protocol version {v}, this sender speaks {VERSION}"
        );
        let mut layout_sha = [0u8; 32];
        layout_sha.copy_from_slice(&b[12..44]);
        Ok(Hello {
            layout_sha,
            rank: u32_at(44),
            size: u32_at(48),
            source: read_msg(r)?,
        })
    }

    /// Why `client` cannot be served by a sender of `self`, if it cannot.
    pub fn mismatch(&self, client: &Hello) -> Option<String> {
        if client.layout_sha != self.layout_sha {
            Some(format!(
                "layout_sha256 {} differs from the sender's {}",
                hex::encode(client.layout_sha),
                hex::encode(self.layout_sha)
            ))
        } else if (client.rank, client.size) != (self.rank, self.size) {
            Some(format!(
                "rank {} of {} differs from the sender's rank {} of {}",
                client.rank, client.size, self.rank, self.size
            ))
        } else if client.source != self.source {
            Some(format!(
                "the holder's manifest is not the sender's source: holder {}; sender {}",
                client.source, self.source
            ))
        } else {
            None
        }
    }
}

/// What a sender serves: the tensors of one manifest, in its order.
pub trait Tensors: Sync {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Tensor `i`'s size (the manifest's nbytes).
    fn nbytes(&self, i: usize) -> u64;
    /// Streams tensor `i`'s bytes, in order, into `out`.
    fn write(&self, i: usize, out: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()>;
}

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_msg(r: &mut impl Read) -> Result<String> {
    let n = read_u32(r)?;
    ensure!(n <= MAX_MSG, "message of {n} bytes");
    let mut b = vec![0u8; n as usize];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

/// `tag` (empty or 4 bytes), u32 len, msg.
fn put_msg(w: &mut impl Write, tag: &[u8], msg: &str) -> std::io::Result<()> {
    let m = &msg.as_bytes()[..msg.len().min(MAX_MSG as usize)];
    w.write_all(tag)?;
    w.write_all(&(m.len() as u32).to_le_bytes())?;
    w.write_all(m)
}

/// An I/O error in words that say a timeout is one.
fn io_words(e: &std::io::Error) -> String {
    match e.kind() {
        ErrorKind::WouldBlock | ErrorKind::TimedOut => format!("timed out ({e})"),
        ErrorKind::UnexpectedEof => "the stream ended".into(),
        _ => e.to_string(),
    }
}

fn set_timeouts(s: &TcpStream, timeout: Duration) -> std::io::Result<()> {
    s.set_read_timeout(Some(timeout))?;
    s.set_write_timeout(Some(timeout))?;
    s.set_nodelay(true)
}

// ================================================================================================================
// The client (the holder's side)
// ================================================================================================================

/// One connection to a sender, past the hello.
pub struct Conn {
    s: TcpStream,
    /// The sender's source id (its manifest's `source=`).
    pub source_id: String,
}

impl Conn {
    /// Connects to `addr`, sends `hello` and reads the answer; a refusal is an error carrying the sender's reason.
    pub fn connect(addr: &str, hello: &Hello, timeout: Duration) -> Result<Conn> {
        Self::connect_with(addr, hello, timeout, TcpStream::connect_timeout)
    }

    fn connect_with(
        addr: &str,
        hello: &Hello,
        timeout: Duration,
        connect: impl FnOnce(&SocketAddr, Duration) -> std::io::Result<TcpStream>,
    ) -> Result<Conn> {
        let sa: SocketAddr = addr
            .parse()
            .with_context(|| format!("the sender's address {addr}: not IP:PORT"))?;
        let mut s =
            connect(&sa, timeout).map_err(|e| anyhow!("connect {addr}: {}", io_words(&e)))?;
        set_timeouts(&s, timeout)?;
        let r = (|| -> Result<String> {
            s.write_all(&hello.to_bytes())?;
            let mut tag = [0u8; 4];
            s.read_exact(&mut tag)?;
            let msg = read_msg(&mut s)?;
            match &tag {
                b"OK\0\0" => Ok(msg),
                b"ERR\0" => bail!("the sender refused: {msg}"),
                _ => bail!("bad answer {tag:?}"),
            }
        })();
        let source_id = r.map_err(|e| match e.downcast_ref::<std::io::Error>() {
            Some(io) => anyhow!("hello to {addr}: {}", io_words(io)),
            None => e.context(format!("hello to {addr}")),
        })?;
        Ok(Conn { s, source_id })
    }

    /// Reads tensor `i` (`name`, for messages) into `dst`, whose length is the manifest's nbytes, and checks its
    /// size and SHA-256. `cancel` is polled between chunks; true ends the read with an error.
    pub fn fetch(
        &mut self,
        i: usize,
        name: &str,
        dst: &mut [u8],
        cancel: &dyn Fn() -> bool,
    ) -> Result<()> {
        let io = |e: std::io::Error| anyhow!("tensor {i} {name}: {}", io_words(&e));
        let mut req = *b"REQ\0\0\0\0\0";
        req[4..].copy_from_slice(&(i as u32).to_le_bytes());
        self.s.write_all(&req).map_err(io)?;
        let n = read_u64(&mut self.s).map_err(io)?;
        if n == ERR_NBYTES {
            let msg = read_msg(&mut self.s).with_context(|| format!("tensor {i} {name}"))?;
            bail!("tensor {i} {name}: the sender failed: {msg}");
        }
        ensure!(
            n == dst.len() as u64,
            "tensor {i} {name}: the sender has {n} bytes, the manifest {}",
            dst.len()
        );
        let mut h = Sha256::new();
        let mut got = 0usize;
        while got < dst.len() {
            ensure!(!cancel(), "tensor {i} {name}: cancelled");
            let k = (dst.len() - got).min(CHUNK);
            let part = &mut dst[got..got + k];
            if let Err(e) = self.s.read_exact(part) {
                bail!(
                    "tensor {i} {name}: {} after {got} of {} bytes",
                    io_words(&e),
                    dst.len()
                );
            }
            h.update(&*part);
            got += k;
        }
        let mut want = [0u8; 32];
        self.s.read_exact(&mut want).map_err(io)?;
        let have: [u8; 32] = h.finalize().into();
        ensure!(
            have == want,
            "tensor {i} {name}: sha256 of the received bytes {} != the sender's {}",
            hex::encode(have),
            hex::encode(want)
        );
        Ok(())
    }

    /// Tells the sender this connection is done.
    pub fn bye(mut self) -> Result<()> {
        self.s.write_all(b"BYE\0\0\0\0\0")?;
        // wait for the sender's close, so a sender counting closes never races this one
        let mut b = [0u8; 1];
        let _ = self.s.read(&mut b);
        Ok(())
    }
}

// ================================================================================================================
// The server (the sender)
// ================================================================================================================

/// What a finished `serve` saw.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Served {
    /// Connections that passed the hello.
    pub sessions: usize,
    /// Of those, the ones that ended with BYE.
    pub byes: usize,
    pub tensors: u64,
    pub bytes: u64,
    /// Seconds from the first accepted connection to the end (0: none).
    pub active_s: f64,
    /// "closed" (every session ended) or "stopped" (`stop` said so).
    pub why: &'static str,
}

/// One JSON object per line (stdout, or the scoped holder's events file).
fn event(v: serde_json::Value) {
    crate::events::emit(v);
}

/// Serves `src` on `listener` until every session has closed (after at least one) or `stop()` is true (polled every
/// 100 ms; the open connections are then shut down). Each connection runs on its own thread.
pub fn serve(
    listener: &TcpListener,
    src: &dyn Tensors,
    me: &Hello,
    timeout: Duration,
    stop: &dyn Fn() -> bool,
) -> Result<Served> {
    listener.set_nonblocking(true)?;
    let sessions = AtomicUsize::new(0);
    let open = AtomicUsize::new(0);
    let byes = AtomicUsize::new(0);
    let tensors = AtomicU64::new(0);
    let bytes = AtomicU64::new(0);
    let quit = AtomicBool::new(false);
    // a clone of each open connection, so a stop can shut them down; each session removes its own at its end
    let streams: Mutex<Vec<(SocketAddr, TcpStream)>> = Mutex::new(Vec::new());
    let mut first: Option<Instant> = None;
    let why = std::thread::scope(|s| {
        let why = loop {
            if stop() {
                break "stopped";
            }
            if sessions.load(Ordering::SeqCst) > 0 && open.load(Ordering::SeqCst) == 0 {
                break "closed";
            }
            match listener.accept() {
                Ok((stream, peer)) => {
                    first.get_or_insert_with(Instant::now);
                    if let Ok(c) = stream.try_clone() {
                        streams.lock().expect("streams").push((peer, c));
                    }
                    // counted before the thread runs, so the loop never sees a session as closed before it began
                    open.fetch_add(1, Ordering::SeqCst);
                    let (sessions, open, byes, tensors, bytes, quit, streams) =
                        (&sessions, &open, &byes, &tensors, &bytes, &quit, &streams);
                    s.spawn(move || {
                        let r = session(stream, peer, src, me, timeout, quit, tensors, bytes);
                        match r {
                            Ok(Some(bye)) => {
                                sessions.fetch_add(1, Ordering::SeqCst);
                                byes.fetch_add(bye as usize, Ordering::SeqCst);
                            }
                            Ok(None) => {}
                            Err(e) => {
                                sessions.fetch_add(1, Ordering::SeqCst);
                                event(json!({"event": "conn_error", "peer": peer.to_string(),
                                             "error": format!("{e:#}")}));
                            }
                        }
                        let mut v = streams.lock().expect("streams");
                        if let Some(k) = v.iter().position(|(p, _)| *p == peer) {
                            // the peer sees EOF now, whoever else holds the socket
                            let _ = v.remove(k).1.shutdown(std::net::Shutdown::Both);
                        }
                        drop(v);
                        open.fetch_sub(1, Ordering::SeqCst);
                    });
                }
                Err(e)
                    if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::Interrupted =>
                {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => {
                    event(json!({"event": "accept_error", "error": e.to_string()}));
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        };
        // stopped: end the sessions still running (their reads and writes fail at once)
        quit.store(true, Ordering::SeqCst);
        for (_, c) in streams.lock().expect("streams").iter() {
            let _ = c.shutdown(std::net::Shutdown::Both);
        }
        why
    });
    Ok(Served {
        sessions: sessions.load(Ordering::SeqCst),
        byes: byes.load(Ordering::SeqCst),
        tensors: tensors.load(Ordering::SeqCst),
        bytes: bytes.load(Ordering::SeqCst),
        active_s: first.map_or(0.0, |t| t.elapsed().as_secs_f64()),
        why,
    })
}

/// One connection: the hello, then requests until BYE or EOF. `Ok(None)`: refused at the hello (not a session);
/// `Ok(Some(true))`: ended with BYE; `Ok(Some(false))`: closed without it.
#[allow(clippy::too_many_arguments)]
fn session(
    stream: TcpStream,
    peer: SocketAddr,
    src: &dyn Tensors,
    me: &Hello,
    timeout: Duration,
    quit: &AtomicBool,
    tensors: &AtomicU64,
    bytes: &AtomicU64,
) -> Result<Option<bool>> {
    stream.set_nonblocking(false)?;
    set_timeouts(&stream, timeout)?;
    let mut rd = stream.try_clone()?;
    let mut w = BufWriter::with_capacity(1 << 20, stream);
    let refusal = match Hello::read(&mut rd) {
        Ok(h) => me.mismatch(&h),
        Err(e) => match e.downcast_ref::<std::io::Error>() {
            Some(io) => {
                event(json!({"event": "refused", "peer": peer.to_string(), "error": io_words(io)}));
                return Ok(None);
            }
            None => Some(format!("{e:#}")),
        },
    };
    if let Some(msg) = refusal {
        event(json!({"event": "refused", "peer": peer.to_string(), "error": msg}));
        let _ = put_msg(&mut w, b"ERR\0", &msg).and_then(|()| w.flush());
        return Ok(None);
    }
    put_msg(&mut w, b"OK\0\0", &me.source)?;
    w.flush()?;
    event(json!({"event": "conn", "peer": peer.to_string()}));
    let t0 = Instant::now();
    let (mut n, mut nb) = (0u64, 0u64);
    let bye = loop {
        let mut req = [0u8; 8];
        match rd.read_exact(&mut req) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break false,
            Err(e) => bail!("{}", io_words(&e)),
        }
        let arg = u32::from_le_bytes(req[4..8].try_into().expect("4 bytes")) as usize;
        match &req[..4] {
            b"BYE\0" => break true,
            b"REQ\0" => {}
            t => bail!("bad request {t:?}"),
        }
        ensure!(!quit.load(Ordering::SeqCst), "the sender is stopping");
        if arg >= src.len() {
            w.write_all(&ERR_NBYTES.to_le_bytes())?;
            put_msg(
                &mut w,
                b"",
                &format!("no tensor {arg} (the manifest has {})", src.len()),
            )
            .and_then(|()| w.flush())?;
            continue;
        }
        let want = src.nbytes(arg);
        w.write_all(&want.to_le_bytes())?;
        let mut h = Sha256::new();
        let mut sent = 0u64;
        src.write(arg, &mut |b: &[u8]| {
            ensure!(sent + b.len() as u64 <= want, "more than {want} bytes");
            h.update(b);
            w.write_all(b)?;
            sent += b.len() as u64;
            Ok(())
        })
        .with_context(|| format!("tensor {arg}"))?;
        ensure!(
            sent == want,
            "tensor {arg}: {sent} bytes, the manifest says {want}"
        );
        w.write_all(&<[u8; 32]>::from(h.finalize()))?;
        w.flush()?;
        n += 1;
        nb += want;
        tensors.fetch_add(1, Ordering::Relaxed);
        bytes.fetch_add(want, Ordering::Relaxed);
    };
    let s = t0.elapsed().as_secs_f64();
    event(
        json!({"event": if bye { "bye" } else { "closed" }, "peer": peer.to_string(), "tensors": n,
                 "bytes": nb, "s": s, "gbps": if s > 0.0 { nb as f64 / s / 1e9 } else { 0.0 }}),
    );
    Ok(Some(bye))
}

// ================================================================================================================
// The sender of an HF conversion
// ================================================================================================================

/// The sender: plans the rank's conversion from `hf`, listens on `listen` and serves until every session has closed
/// or `stop()` turns true. Returns the exit code (0: every session ended with BYE, or stopped with none unfinished).
pub(crate) fn send_until(
    manifest: &Path,
    hf: &Path,
    listen: &str,
    stop: &dyn Fn() -> bool,
) -> Result<i32> {
    let t0 = Instant::now();
    let (_, m, head) = crate::holder::read_manifest(manifest)?;
    let (rank, size) = head.rank_size()?;
    let src = crate::holder::HfTensors::open(hf, &m, &head)?;
    let me = Hello {
        layout_sha: m.layout_sha,
        rank,
        size,
        source: src.source_id(),
    };
    let sa: SocketAddr = listen
        .parse()
        .with_context(|| format!("--listen {listen}: not IP:PORT"))?;
    let listener = TcpListener::bind(sa).with_context(|| format!("bind {sa}"))?;
    let plan_ms = t0.elapsed().as_secs_f64() * 1e3;
    event(
        json!({"event": "listening", "addr": listener.local_addr()?.to_string(), "pid": std::process::id(),
                 "n_tensors": m.tensors.len(), "data_bytes": m.data_bytes, "rank": rank, "size": size,
                 "layout_sha256": hex::encode(m.layout_sha), "source": src.source_id(), "plan_ms": plan_ms}),
    );
    let r = serve(&listener, &src, &me, TIMEOUT, stop)?;
    let ok = r.sessions == r.byes && (r.sessions > 0 || r.why == "stopped");
    event(
        json!({"event": "done", "why": r.why, "sessions": r.sessions, "byes": r.byes,
                 "tensors": r.tensors, "bytes": r.bytes, "active_s": r.active_s,
                 "gbps": if r.active_s > 0.0 { r.bytes as f64 / r.active_s / 1e9 } else { 0.0 }}),
    );
    Ok(if ok { 0 } else { 1 })
}

// ================================================================================================================
// Tests
// ================================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Tensors of deterministic bytes; `corrupt`: the digest of tensor i is sent wrong; `short`: tensor i stops
    /// halfway (the sender fails mid-tensor); `stall`: tensor i stalls forever after its size.
    struct Fake {
        data: Vec<Vec<u8>>,
        short: Option<usize>,
        stall: Option<std::sync::Mutex<std::sync::mpsc::Receiver<()>>>,
    }

    impl Fake {
        fn new(sizes: &[usize]) -> Fake {
            Fake {
                data: sizes
                    .iter()
                    .enumerate()
                    .map(|(i, &n)| (0..n).map(|k| (k * 31 + i * 7) as u8).collect())
                    .collect(),
                short: None,
                stall: None,
            }
        }
    }

    impl Tensors for Fake {
        fn len(&self) -> usize {
            self.data.len()
        }
        fn nbytes(&self, i: usize) -> u64 {
            self.data[i].len() as u64
        }
        fn write(&self, i: usize, out: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()> {
            let d = &self.data[i];
            if let Some(stall) = &self.stall {
                // Keep the connection open without sending bytes until the test's receive has timed out.
                let _ = stall.lock().unwrap().recv();
                bail!("stalled");
            }
            if self.short == Some(i) {
                out(&d[..d.len() / 2])?;
                bail!("source read failed");
            }
            for c in d.chunks(1000) {
                out(c)?;
            }
            Ok(())
        }
    }

    fn me() -> Hello {
        Hello {
            layout_sha: [7; 32],
            rank: 1,
            size: 2,
            source: "hf_repo=a/b hf_revision=c".into(),
        }
    }

    /// Runs `serve` on a loopback port for `src` on a thread; returns the address and the join handle.
    fn server(src: Fake, timeout: Duration) -> (String, std::thread::JoinHandle<Result<Served>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let h = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(30);
            serve(&l, &src, &me(), timeout, &|| Instant::now() > deadline)
        });
        (addr, h)
    }

    #[test]
    fn hello_round_trip_and_mismatch() {
        let b = me().to_bytes();
        assert_eq!(Hello::read(&mut &b[..]).unwrap(), me());
        let mut bad = b.clone();
        bad[0] = b'X';
        assert!(Hello::read(&mut &bad[..]).is_err());
        let mut v2 = b.clone();
        v2[8] = 2;
        assert!(format!("{:#}", Hello::read(&mut &v2[..]).unwrap_err()).contains("version 2"));
        // a short hello is an io::Error (a stream that ended), not a bad hello
        let e = Hello::read(&mut &b[..b.len() - 1]).unwrap_err();
        assert!(e.downcast_ref::<std::io::Error>().is_some(), "{e:#}");
        assert_eq!(me().mismatch(&me()), None);
        let src = Hello {
            source: "hf_repo=a/b hf_revision=d".into(),
            ..me()
        };
        assert!(
            me().mismatch(&src)
                .unwrap()
                .contains("not the sender's source")
        );
        let other = Hello { rank: 0, ..me() };
        assert!(me().mismatch(&other).unwrap().contains("rank 0 of 2"));
        let lay = Hello {
            layout_sha: [8; 32],
            ..me()
        };
        assert!(me().mismatch(&lay).unwrap().contains("layout_sha256"));
    }

    #[test]
    fn fetch_all_over_two_connections() {
        let sizes = [0usize, 1, 100_000, 9 << 20, 17];
        let want = Fake::new(&sizes).data;
        let (addr, h) = server(Fake::new(&sizes), TIMEOUT);
        let mut conns: Vec<Conn> = (0..2)
            .map(|_| Conn::connect(&addr, &me(), TIMEOUT).unwrap())
            .collect();
        assert_eq!(conns[0].source_id, me().source);
        for (i, w) in want.iter().enumerate() {
            let mut dst = vec![0u8; w.len()];
            conns[i % 2].fetch(i, "t", &mut dst, &|| false).unwrap();
            assert_eq!(&dst, w, "tensor {i}");
        }
        // a tensor the sender does not have
        let mut dst = vec![0u8; 4];
        let e = conns[0].fetch(99, "x", &mut dst, &|| false).unwrap_err();
        assert!(format!("{e:#}").contains("no tensor 99"), "{e:#}");
        // a size that is not the manifest's
        let mut dst = vec![0u8; 5];
        let e = conns[0].fetch(2, "t2", &mut dst, &|| false).unwrap_err();
        assert!(
            format!("{e:#}").contains("the sender has 100000 bytes"),
            "{e:#}"
        );
        // (that stream is now out of step: drop it without BYE; the other ends with BYE)
        let c0 = conns.remove(0);
        drop(c0);
        conns.pop().unwrap().bye().unwrap();
        let r = h.join().unwrap().unwrap();
        assert_eq!((r.sessions, r.byes, r.why), (2, 1, "closed"));
        // every tensor once, plus tensor 2 again for the request with the wrong size
        assert_eq!(r.tensors, sizes.len() as u64 + 1);
    }

    #[test]
    fn handshake_mismatch_is_refused_with_the_reason() {
        let (addr, h) = server(Fake::new(&[10]), TIMEOUT);
        let e = Conn::connect(&addr, &Hello { rank: 0, ..me() }, TIMEOUT)
            .err()
            .unwrap();
        assert!(
            format!("{e:#}").contains("the sender refused: rank 0 of 2"),
            "{e:#}"
        );
        let e = Conn::connect(
            &addr,
            &Hello {
                layout_sha: [1; 32],
                ..me()
            },
            TIMEOUT,
        )
        .err()
        .unwrap();
        assert!(format!("{e:#}").contains("layout_sha256"), "{e:#}");
        let other = Hello {
            source: "hf_repo=a/b hf_revision=x".into(),
            ..me()
        };
        let e = Conn::connect(&addr, &other, TIMEOUT).err().unwrap();
        assert!(
            format!("{e:#}").contains("not the sender's source"),
            "{e:#}"
        );
        // refusals are not sessions: the sender still serves a good client, then ends
        let mut c = Conn::connect(&addr, &me(), TIMEOUT).unwrap();
        let mut dst = vec![0u8; 10];
        c.fetch(0, "t", &mut dst, &|| false).unwrap();
        c.bye().unwrap();
        let r = h.join().unwrap().unwrap();
        assert_eq!((r.sessions, r.byes), (1, 1));
    }

    #[test]
    fn corrupt_digest_names_the_tensor() {
        // a fake sender that sends tensor bytes with a wrong digest
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let t = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            Hello::read(&mut s).unwrap();
            put_msg(&mut s, b"OK\0\0", "hf:x").unwrap();
            let mut req = [0u8; 8];
            s.read_exact(&mut req).unwrap();
            s.write_all(&3u64.to_le_bytes()).unwrap();
            s.write_all(b"abc").unwrap();
            let mut d: [u8; 32] = Sha256::digest(b"abc").into();
            d[0] ^= 1;
            s.write_all(&d).unwrap();
            let _ = s.read(&mut [0u8; 8]);
        });
        let mut c = Conn::connect(&addr, &me(), TIMEOUT).unwrap();
        let mut dst = [0u8; 3];
        let e = c.fetch(5, "layers.0.w", &mut dst, &|| false).unwrap_err();
        let e = format!("{e:#}");
        assert!(
            e.contains("tensor 5 layers.0.w: sha256 of the received bytes"),
            "{e}"
        );
        drop(c);
        t.join().unwrap();
    }

    #[test]
    fn short_stream_names_the_tensor() {
        let mut f = Fake::new(&[10, 50_000]);
        f.short = Some(1);
        let (addr, h) = server(f, TIMEOUT);
        let mut c = Conn::connect(&addr, &me(), TIMEOUT).unwrap();
        let mut dst = vec![0u8; 10];
        c.fetch(0, "a", &mut dst, &|| false).unwrap();
        let mut dst = vec![0u8; 50_000];
        let e = format!("{:#}", c.fetch(1, "b", &mut dst, &|| false).unwrap_err());
        assert!(e.contains("tensor 1 b: the stream ended after"), "{e}");
        drop(c);
        let r = h.join().unwrap().unwrap();
        assert_eq!((r.sessions, r.byes), (1, 0));
    }

    #[test]
    fn a_stalled_sender_times_out() {
        let mut f = Fake::new(&[10]);
        let (resume, stalled) = std::sync::mpsc::channel();
        f.stall = Some(std::sync::Mutex::new(stalled));
        let (addr, h) = server(f, TIMEOUT);
        let mut c = Conn::connect(&addr, &me(), Duration::from_millis(300)).unwrap();
        let t0 = Instant::now();
        let mut dst = vec![0u8; 10];
        let e = format!("{:#}", c.fetch(0, "a", &mut dst, &|| false).unwrap_err());
        assert!(e.contains("tensor 0 a: timed out"), "{e}");
        assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
        drop(c);
        drop(resume);
        h.join().unwrap().unwrap();
        // a client that never sends its hello is dropped by the sender after its timeout
        let (addr, h) = server(Fake::new(&[1]), Duration::from_millis(300));
        let mut idle = TcpStream::connect(&addr).unwrap();
        let mut b = [0u8; 1];
        idle.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        assert_eq!(
            idle.read(&mut b).unwrap(),
            0,
            "the sender closes an idle hello"
        );
        let mut c = Conn::connect(&addr, &me(), TIMEOUT).unwrap();
        c.fetch(0, "a", &mut [0u8; 1], &|| false).unwrap();
        c.bye().unwrap();
        assert_eq!(h.join().unwrap().unwrap().byes, 1);
    }

    #[test]
    fn connect_to_nothing_fails_fast() {
        let addr = "127.0.0.1:12345";
        let e = Conn::connect_with(addr, &me(), TIMEOUT, |sa, timeout| {
            assert_eq!(sa.to_string(), addr);
            assert_eq!(timeout, TIMEOUT);
            Err(std::io::Error::from(std::io::ErrorKind::ConnectionRefused))
        })
        .err()
        .unwrap();
        assert!(
            format!("{e:#}").contains(&format!("connect {addr}")),
            "{e:#}"
        );
        assert!(format!("{e:#}").contains("connection refused"), "{e:#}");
        // an address without a port
        assert!(Conn::connect("192.0.2.1", &me(), TIMEOUT).is_err());
    }

    #[test]
    fn stop_ends_serve() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let t0 = Instant::now();
        let r = serve(&l, &Fake::new(&[1]), &me(), TIMEOUT, &|| {
            t0.elapsed() > Duration::from_millis(300)
        })
        .unwrap();
        assert_eq!((r.sessions, r.why), (0, "stopped"));
    }
}
