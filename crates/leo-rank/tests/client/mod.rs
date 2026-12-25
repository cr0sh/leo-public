//! The HTTP/1.0 client for tests of the running server.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

pub fn env_path(name: &str) -> Result<PathBuf> {
    Ok(PathBuf::from(
        std::env::var_os(name).with_context(|| format!("set {name} using the sweep"))?,
    ))
}

pub fn server_url() -> String {
    std::env::var("LEO_E2E_URL").unwrap_or_else(|_| "http://127.0.0.1:18080".into())
}

#[derive(Clone, Copy)]
pub struct Client {
    addr: SocketAddr,
    connect_timeout: Duration,
    io_timeout: Duration,
}

/// The server's address from `LEO_E2E_URL`: a bare `ip:port`, or `http://ip:port` with or without the `/v1`
/// that `leoctl serve --json` reports.
pub fn server_addr(url: &str) -> Result<SocketAddr> {
    let authority = match url.strip_prefix("http://") {
        Some(rest) => rest.strip_suffix("/v1").unwrap_or(rest),
        None => url,
    };
    let addr: SocketAddr = authority
        .parse()
        .with_context(|| format!("server URL {url:?}: expected ip:port or http://ip:port[/v1]"))?;
    ensure!(
        addr.ip().is_loopback(),
        "only the loopback listener/forward is supported"
    );
    Ok(addr)
}

impl Client {
    pub fn new(addr: SocketAddr, connect_timeout: Duration, io_timeout: Duration) -> Self {
        Self {
            addr,
            connect_timeout,
            io_timeout,
        }
    }

    pub fn with_timeout(self, timeout: Duration) -> Self {
        Self::new(self.addr, timeout, timeout)
    }
    // HTTP/1.0 gives a close-delimited SSE body (no HTTP/1.1 chunk framing).
    pub fn send(self, path: &str, body: Option<&Value>) -> Result<BufReader<TcpStream>> {
        let mut s = TcpStream::connect_timeout(&self.addr, self.connect_timeout)?;
        s.set_read_timeout(Some(self.io_timeout))?;
        s.set_write_timeout(Some(self.io_timeout))?;
        if let Some(body) = body {
            let body = serde_json::to_vec(body)?;
            write!(
                s,
                "POST {path} HTTP/1.0\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                self.addr,
                body.len()
            )?;
            s.write_all(&body)?;
        } else {
            write!(s, "GET {path} HTTP/1.0\r\nHost: {}\r\n\r\n", self.addr)?;
        }
        Ok(BufReader::new(s))
    }

    pub fn response(mut r: BufReader<TcpStream>) -> Result<BufReader<TcpStream>> {
        let mut line = String::new();
        r.read_line(&mut line)?;
        let status = line.trim().to_owned();
        let code = status.split_whitespace().nth(1).unwrap_or("");
        loop {
            line.clear();
            ensure!(
                r.read_line(&mut line)? != 0,
                "EOF in HTTP headers ({status})"
            );
            if line == "\r\n" || line == "\n" {
                break;
            }
            ensure!(
                !line.to_ascii_lowercase().starts_with("transfer-encoding:"),
                "unexpected framing: {line}"
            );
        }
        if code != "200" {
            let mut body = String::new();
            r.read_to_string(&mut body)?;
            bail!("HTTP {code}: {}", body.trim());
        }
        Ok(r)
    }

    pub fn json(self, path: &str, body: Option<&Value>) -> Result<Value> {
        Ok(serde_json::from_reader(Self::response(
            self.send(path, body)?,
        )?)?)
    }

    pub fn stream(self, path: &str, body: &Value) -> Result<Sse> {
        Ok(Sse(Self::response(self.send(path, Some(body))?)?))
    }
}

pub struct Sse(BufReader<TcpStream>);

impl Sse {
    pub fn set_read_timeout(&self, timeout: Duration) -> std::io::Result<()> {
        self.0.get_ref().set_read_timeout(Some(timeout))
    }

    // Leo writes a single data line per event, and sends :comments as keepalives.
    pub fn next(&mut self) -> Result<Option<(Instant, String)>> {
        let mut data = None;
        let mut line = String::new();
        loop {
            line.clear();
            if self.0.read_line(&mut line)? == 0 {
                ensure!(data.is_none(), "EOF in SSE event");
                return Ok(None);
            }
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                if let Some(data) = data {
                    return Ok(Some((Instant::now(), data)));
                }
            } else if let Some(s) = line.strip_prefix("data: ") {
                ensure!(
                    data.replace(s.to_owned()).is_none(),
                    "unexpected multiline SSE event"
                );
            } else {
                ensure!(line.starts_with(':'), "unexpected SSE line: {line}");
            }
        }
    }
}
