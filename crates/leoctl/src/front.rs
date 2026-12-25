//! The cooperative service's 503 front: it holds the public endpoint (`127.0.0.1:<ports.http>` on host-b) for the
//! supervisor's whole life, so clients never see connection refused while the ranks are preempted or restarting.
//!
//! It is a tokio runtime thread inside the supervisor process ([`crate::service`]), not a process of its own: it
//! lives exactly as long as the supervisor (one pid to stop) and dies with it.
//!
//! - Up ([`Front::set_up`]): each connection is spliced byte for byte to the child launcher's forward port
//!   (`copy_bidirectional`, nodelay on both sides), so SSE streams and keep-alive pass unbuffered. A connect that
//!   fails (2 s) falls back to the 503.
//! - Down ([`Front::set_down`]): it reads the request head (at most 64 KB, 10 s) and its body (Content-Length or
//!   chunked, at most 16 MB, 10 s), answers `503 Service Unavailable` with `Retry-After: N`, `Connection: close`
//!   and an OpenAI-shaped JSON error body, and closes.
//!
//! Connections spliced before a switch to down keep flowing (rank 0 drains them). No other logic.

use std::io;
use std::net::TcpListener as StdListener;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Notify;
use tokio::time::timeout;

const HEAD_LIMIT: usize = 64 * 1024;
const BODY_LIMIT: usize = 16 * 1024 * 1024;
const READ_LIMIT: Duration = Duration::from_secs(10);
const CONNECT_LIMIT: Duration = Duration::from_secs(2);
/// Retry-After when no estimate is known.
pub(crate) const DEFAULT_RETRY: u64 = 30;
const MAX_RETRY: u64 = 3600;

#[derive(Clone, Debug)]
enum Mode {
    Up(u16),
    Down {
        state: String,
        retry_at: Option<SystemTime>,
    },
}

/// The running front; dropping it closes the listener and every connection.
pub(crate) struct Front {
    mode: Arc<Mutex<Mode>>,
    port: u16,
    stop: Arc<Notify>,
    thread: Option<JoinHandle<()>>,
}

/// Binds `127.0.0.1:port` now (0: any free port) and serves 503s (state `starting`) until [`Front::set_up`].
pub(crate) fn start(port: u16) -> io::Result<Front> {
    let std_listener = StdListener::bind(("127.0.0.1", port))?;
    std_listener.set_nonblocking(true)?;
    let port = std_listener.local_addr()?.port();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_name("leoctl-front")
        .enable_all()
        .build()?;
    let mode = Arc::new(Mutex::new(Mode::Down {
        state: "starting".into(),
        retry_at: None,
    }));
    let stop = Arc::new(Notify::new());
    let (m, s) = (mode.clone(), stop.clone());
    let thread = std::thread::Builder::new()
        .name("leoctl-front".into())
        .spawn(move || {
            rt.block_on(async move {
                let listener = match TcpListener::from_std(std_listener) {
                    Ok(l) => l,
                    Err(e) => {
                        tracing::warn!("[front] {e}");
                        return;
                    }
                };
                loop {
                    tokio::select! {
                        r = listener.accept() => {
                            match r {
                                Ok((conn, _)) => {
                                    let mode = m.lock().unwrap().clone();
                                    tokio::spawn(handle(conn, mode));
                                }
                                // e.g. out of fds: don't spin
                                Err(_) => tokio::time::sleep(Duration::from_millis(100)).await,
                            }
                        }
                        _ = s.notified() => break,
                    }
                }
            });
            // dropping the runtime here ends every connection task
        })?;
    Ok(Front {
        mode,
        port,
        stop,
        thread: Some(thread),
    })
}

impl Front {
    pub(crate) fn port(&self) -> u16 {
        self.port
    }

    /// New connections are spliced to `127.0.0.1:inner`.
    pub(crate) fn set_up(&self, inner: u16) {
        *self.mode.lock().unwrap() = Mode::Up(inner);
    }

    /// New connections get a 503 naming `state`, with Retry-After until `retry_at` (None: 30 s).
    pub(crate) fn set_down(&self, state: &str, retry_at: Option<SystemTime>) {
        *self.mode.lock().unwrap() = Mode::Down {
            state: state.into(),
            retry_at,
        };
    }
}

impl Drop for Front {
    fn drop(&mut self) {
        self.stop.notify_one();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

async fn handle(mut conn: TcpStream, mode: Mode) {
    if let Mode::Up(inner) = mode {
        if let Ok(Ok(mut up)) =
            timeout(CONNECT_LIMIT, TcpStream::connect(("127.0.0.1", inner))).await
        {
            let _ = conn.set_nodelay(true);
            let _ = up.set_nodelay(true);
            let _ = tokio::io::copy_bidirectional(&mut conn, &mut up).await;
            return;
        }
        return unavailable(conn, "restarting", None).await;
    }
    if let Mode::Down { state, retry_at } = mode {
        unavailable(conn, &state, retry_at).await;
    }
}

/// Reads (and drops) the request, answers 503, closes.
async fn unavailable(mut conn: TcpStream, state: &str, retry_at: Option<SystemTime>) {
    if timeout(READ_LIMIT, read_request(&mut conn)).await.is_err() {
        return;
    }
    let retry = retry_after(retry_at, SystemTime::now());
    let _ = conn.write_all(response_503(state, retry).as_bytes()).await;
    let _ = conn.shutdown().await;
}

/// Reads the head and the body (bounded); an error or a limit just ends the read.
async fn read_request(conn: &mut TcpStream) -> io::Result<()> {
    let mut buf = Vec::with_capacity(4096);
    let head_end = loop {
        if let Some(i) = find(&buf, b"\r\n\r\n") {
            break i + 4;
        }
        if buf.len() >= HEAD_LIMIT || read_more(conn, &mut buf).await? == 0 {
            return Ok(());
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).to_ascii_lowercase();
    let header = |name: &str| {
        head.lines()
            .find_map(|l| l.strip_prefix(name)?.strip_prefix(':').map(str::trim))
            .map(String::from)
    };
    let mut body = buf.len() - head_end;
    if let Some(n) = header("content-length").and_then(|v| v.parse::<usize>().ok()) {
        let n = n.min(BODY_LIMIT);
        let mut chunk = vec![0u8; 64 * 1024];
        while body < n {
            let k = conn.read(&mut chunk).await?;
            if k == 0 {
                break;
            }
            body += k;
        }
    } else if header("transfer-encoding").is_some_and(|v| v.contains("chunked")) {
        let mut rest = buf.split_off(head_end);
        // scan only what is new (plus the terminator's length, for one split across reads)
        let mut scanned = 0usize;
        while rest.len() < BODY_LIMIT {
            if find(&rest[scanned.saturating_sub(4)..], b"0\r\n\r\n").is_some() {
                break;
            }
            scanned = rest.len();
            if read_more(conn, &mut rest).await? == 0 {
                break;
            }
        }
    }
    Ok(())
}

async fn read_more(conn: &mut TcpStream, buf: &mut Vec<u8>) -> io::Result<usize> {
    let mut chunk = [0u8; 8192];
    let k = conn.read(&mut chunk).await?;
    buf.extend_from_slice(&chunk[..k]);
    Ok(k)
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Seconds until `retry_at` (rounded up), at least 1, at most an hour; [`DEFAULT_RETRY`] without an estimate.
pub(crate) fn retry_after(retry_at: Option<SystemTime>, now: SystemTime) -> u64 {
    let Some(at) = retry_at else {
        return DEFAULT_RETRY;
    };
    let left = at.duration_since(now).unwrap_or_default();
    let secs = left.as_secs() + u64::from(left.subsec_nanos() > 0);
    secs.clamp(1, MAX_RETRY)
}

/// The whole 503 response (leo-server's `ApiError` body shape).
pub(crate) fn response_503(state: &str, retry: u64) -> String {
    let why = if matches!(state, "draining" | "preempted") {
        "Leo is preempted by a timed run"
    } else {
        "Leo is not serving right now"
    };
    let body = serde_json::json!({
        "error": {
            "message": format!("{why} (state {state}); retry in ~{retry} s"),
            "type": "server_error",
            "param": null,
            "code": "service_unavailable",
        }
    })
    .to_string();
    format!(
        "HTTP/1.1 503 Service Unavailable\r\nRetry-After: {retry}\r\nContent-Type: application/json\r\n\
         Connection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::thread;
    use std::time::Instant;

    fn connect(port: u16) -> TcpStream {
        let s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s
    }

    /// Sends `req` on a fresh connection and reads to EOF.
    fn exchange(port: u16, req: &[u8]) -> String {
        let mut s = connect(port);
        s.write_all(req).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    }

    /// (status, headers lowercased, body) of a complete response.
    fn parse(resp: &str) -> (u16, String, String) {
        let (head, body) = resp.split_once("\r\n\r\n").unwrap();
        let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        (status, head.to_ascii_lowercase(), body.to_string())
    }

    fn header(head: &str, name: &str) -> Option<String> {
        head.lines()
            .find_map(|l| l.strip_prefix(name)?.strip_prefix(':'))
            .map(|v| v.trim().to_string())
    }

    /// An upstream that echoes each request's body back (keep-alive), counting connections.
    fn echo_upstream() -> (u16, Arc<Mutex<usize>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let conns = Arc::new(Mutex::new(0));
        let c = conns.clone();
        thread::spawn(move || {
            for s in l.incoming() {
                let Ok(s) = s else { continue };
                *c.lock().unwrap() += 1;
                thread::spawn(move || {
                    let mut r = BufReader::new(s.try_clone().unwrap());
                    let mut w = s;
                    loop {
                        let mut len = 0usize;
                        let mut line = String::new();
                        loop {
                            line.clear();
                            if r.read_line(&mut line).unwrap_or(0) == 0 {
                                return;
                            }
                            if line == "\r\n" {
                                break;
                            }
                            if let Some(v) =
                                line.to_ascii_lowercase().strip_prefix("content-length:")
                            {
                                len = v.trim().parse().unwrap();
                            }
                        }
                        let mut body = vec![0u8; len];
                        r.read_exact(&mut body).unwrap();
                        let _ = write!(w, "HTTP/1.1 200 OK\r\nContent-Length: {len}\r\n\r\n");
                        let _ = w.write_all(&body);
                    }
                });
            }
        });
        (port, conns)
    }

    #[test]
    fn forwards_a_request_with_a_body_and_keeps_alive() {
        let (up, conns) = echo_upstream();
        let f = start(0).unwrap();
        f.set_up(up);
        let mut s = connect(f.port());
        let mut r = BufReader::new(s.try_clone().unwrap());
        for body in ["hello", "second request"] {
            write!(
                s,
                "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            let mut status = String::new();
            r.read_line(&mut status).unwrap();
            assert_eq!(status, "HTTP/1.1 200 OK\r\n");
            let mut line = String::new();
            r.read_line(&mut line).unwrap();
            assert_eq!(line, format!("Content-Length: {}\r\n", body.len()));
            r.read_line(&mut line).unwrap();
            let mut got = vec![0u8; body.len()];
            r.read_exact(&mut got).unwrap();
            assert_eq!(got, body.as_bytes());
        }
        // both requests went over one upstream connection
        assert_eq!(*conns.lock().unwrap(), 1);
    }

    #[test]
    fn streams_are_not_buffered() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let up = l.local_addr().unwrap().port();
        let (tx, rx) = std::sync::mpsc::channel::<Instant>();
        thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = s.read(&mut buf).unwrap();
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: 1\n\n")
                .unwrap();
            thread::sleep(Duration::from_millis(200));
            tx.send(Instant::now()).unwrap();
            s.write_all(b"data: 2\n\n").unwrap();
        });
        let f = start(0).unwrap();
        f.set_up(up);
        let mut s = connect(f.port());
        s.write_all(b"POST /v1/completions HTTP/1.1\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
        let mut got = Vec::new();
        let mut buf = [0u8; 1024];
        while find(&got, b"data: 1\n\n").is_none() {
            let n = s.read(&mut buf).unwrap();
            assert!(n > 0);
            got.extend_from_slice(&buf[..n]);
        }
        let first_at = Instant::now();
        assert!(!String::from_utf8_lossy(&got).contains("data: 2"));
        let second_sent = rx.recv().unwrap();
        assert!(
            first_at < second_sent,
            "the first event waited for the second"
        );
    }

    #[test]
    fn down_answers_503_with_retry_after_and_an_openai_error() {
        let f = start(0).unwrap();
        // the default: starting, 30 s
        let (status, head, body) = parse(&exchange(
            f.port(),
            b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n",
        ));
        assert_eq!(status, 503);
        assert_eq!(header(&head, "retry-after").as_deref(), Some("30"));
        assert_eq!(header(&head, "connection").as_deref(), Some("close"));
        assert_eq!(
            header(&head, "content-type").as_deref(),
            Some("application/json")
        );
        assert_eq!(
            header(&head, "content-length"),
            Some(body.len().to_string())
        );
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["type"], "server_error");
        assert_eq!(v["error"]["code"], "service_unavailable");
        assert_eq!(v["error"]["param"], serde_json::Value::Null);
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("state starting")
        );
        // preempted with an estimate
        f.set_down(
            "preempted",
            Some(SystemTime::now() + Duration::from_secs(90)),
        );
        let req =
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 11\r\n\r\n{\"a\":\"bcd\"}";
        let (status, head, body) = parse(&exchange(f.port(), req));
        assert_eq!(status, 503);
        let retry: u64 = header(&head, "retry-after").unwrap().parse().unwrap();
        assert!((89..=90).contains(&retry), "{retry}");
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(
            msg.starts_with("Leo is preempted by a timed run (state preempted); retry in ~"),
            "{msg}"
        );
    }

    #[test]
    fn a_large_post_body_is_read_before_the_reply() {
        let f = start(0).unwrap();
        f.set_down("draining", None);
        let body = vec![b'x'; 1 << 20];
        let mut s = connect(f.port());
        write!(
            s,
            "POST /v1/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .unwrap();
        // the whole body goes through (the front reads it), then the reply comes
        s.write_all(&body).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        assert!(out.starts_with("HTTP/1.1 503 "), "{out}");
        // chunked too
        let mut s = connect(f.port());
        s.write_all(
            b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n",
        )
        .unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        assert!(out.starts_with("HTTP/1.1 503 "), "{out}");
    }

    #[test]
    fn up_with_a_dead_upstream_is_a_503_not_a_refusal() {
        let dead = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let f = start(0).unwrap();
        f.set_up(dead);
        let (status, _, body) = parse(&exchange(f.port(), b"GET /v1/models HTTP/1.1\r\n\r\n"));
        assert_eq!(status, 503);
        assert!(body.contains("state restarting"), "{body}");
    }

    #[test]
    fn switching_states() {
        let (up, _) = echo_upstream();
        let f = start(0).unwrap();
        let port = f.port();
        let req = b"POST /x HTTP/1.1\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
        let get = |req: &[u8]| {
            let mut s = connect(port);
            s.write_all(req).unwrap();
            let mut r = BufReader::new(s);
            let mut line = String::new();
            r.read_line(&mut line).unwrap();
            line
        };
        assert_eq!(get(req), "HTTP/1.1 503 Service Unavailable\r\n");
        f.set_up(up);
        assert_eq!(get(req), "HTTP/1.1 200 OK\r\n");
        f.set_down("draining", None);
        assert_eq!(get(req), "HTTP/1.1 503 Service Unavailable\r\n");
        f.set_up(up);
        assert_eq!(get(req), "HTTP/1.1 200 OK\r\n");
        // that the port is closed with the supervisor is checked by tests/lease_serve.rs (here other tests' spawned
        // children can inherit the listener in the window before std marks it close-on-exec)
    }

    #[test]
    fn retry_after_rounds_up_and_clamps() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1000);
        assert_eq!(retry_after(None, now), 30);
        assert_eq!(retry_after(Some(now + Duration::from_millis(2100)), now), 3);
        assert_eq!(retry_after(Some(now + Duration::from_secs(5)), now), 5);
        assert_eq!(retry_after(Some(now - Duration::from_secs(5)), now), 1);
        assert_eq!(
            retry_after(Some(now + Duration::from_secs(99_999)), now),
            3600
        );
    }
}
