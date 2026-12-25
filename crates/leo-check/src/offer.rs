//! The client side of the lease's offer channel (docs/leases.md section 13.2): the descriptor named by
//! `LEO_LEASE_OFFER`, which `leoctl acquire` gives its command when the grant has remote hosts. One request line
//! `{"host":H,"claim_ms":N}`, one reply line: an offer with its capability, or a refusal.
//!
//! The capability is opaque here: it is never printed, logged, put in an argument, an environment variable or a
//! file; it is only written to `lease-exec`'s standard input ([`Capability`]'s Debug omits the token).

use leo_lock::{Capability, OFFER_ENV};
use std::io::{self, Read, Write};
use std::os::fd::{FromRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::time::Duration;

const MAX_LINE: usize = 16 * 1024;

/// Asks for an offer of host `host`'s part of the grant (its leo.toml rank), claimable within `claim`.
pub fn request(host: u32, claim: Duration) -> Result<Capability, String> {
    let fd: RawFd = std::env::var(OFFER_ENV)
        .ok()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| {
            format!("no offer channel: {OFFER_ENV} is not set (not under leoctl acquire --hosts)")
        })?;
    // SAFETY: fstat writes a plain struct for a descriptor number that may not be open (then it fails).
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: as above; the result is checked.
    if fd < 3
        || unsafe { libc::fstat(fd, &mut st) } != 0
        || st.st_mode & libc::S_IFMT != libc::S_IFSOCK
    {
        return Err("no offer channel: its descriptor is not a socket".into());
    }
    // SAFETY: F_DUPFD_CLOEXEC of an open descriptor; the copy is owned by the stream below.
    let copy = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
    if copy < 0 {
        return Err(format!("the offer channel: {}", io::Error::last_os_error()));
    }
    // SAFETY: a fresh descriptor nobody else owns.
    let sock = unsafe { UnixStream::from_raw_fd(copy) };
    exchange(sock, host, claim)
}

fn exchange(mut sock: UnixStream, host: u32, claim: Duration) -> Result<Capability, String> {
    let io_err = |e: io::Error| format!("the offer channel: {e}");
    sock.set_read_timeout(Some(Duration::from_secs(20)))
        .map_err(io_err)?;
    sock.set_write_timeout(Some(Duration::from_secs(5)))
        .map_err(io_err)?;
    // a struct, so the line's field order is fixed whatever serde_json's features (a map's is not)
    #[derive(serde::Serialize)]
    struct Request {
        host: u32,
        claim_ms: u64,
    }
    let req = serde_json::to_string(&Request {
        host,
        claim_ms: claim.as_millis() as u64,
    })
    .expect("a request serializes");
    sock.write_all(format!("{req}\n").as_bytes())
        .map_err(io_err)?;
    let mut reply = Vec::new();
    let mut b = [0u8; 1];
    loop {
        match sock.read(&mut b) {
            Ok(0) => return Err("the offer channel closed without a reply".into()),
            Ok(_) if b[0] == b'\n' => break,
            Ok(_) if reply.len() < MAX_LINE => reply.push(b[0]),
            Ok(_) => return Err("an offer reply too long".into()),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(io_err(e)),
        }
    }
    let v: serde_json::Value =
        serde_json::from_slice(&reply).map_err(|_| "a malformed offer reply".to_string())?;
    if let Some(why) = v.get("refused") {
        return Err(format!("no offer: {}", why.as_str().unwrap_or("refused")));
    }
    let cap = v
        .get("capability")
        .and_then(|c| Capability::parse(&c.to_string()).ok())
        .ok_or_else(|| "an offer reply without a valid capability".to_string())?;
    if cap.host != host {
        return Err(format!("an offer of host {} instead of {host}", cap.host));
    }
    Ok(cap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;

    fn serve(reply: String) -> (UnixStream, std::thread::JoinHandle<String>) {
        let (a, b) = UnixStream::pair().unwrap();
        let t = std::thread::spawn(move || {
            let mut r = io::BufReader::new(b.try_clone().unwrap());
            let mut line = String::new();
            r.read_line(&mut line).unwrap();
            (&b).write_all(reply.as_bytes()).unwrap();
            line
        });
        (a, t)
    }

    #[test]
    fn an_offer_and_refusals() {
        let token = "ab".repeat(32);
        let (l, e) = ("1".repeat(32), "2".repeat(32));
        let (s, t) = serve(format!(
            "{{\"token_id\":1,\"capability\":{{\"lease\":\"{l}\",\"epoch\":\"{e}\",\"host\":0,\"token\":\"{token}\"}}}}\n"
        ));
        let cap = exchange(s, 0, Duration::from_millis(1500)).unwrap();
        assert_eq!(t.join().unwrap(), "{\"host\":0,\"claim_ms\":1500}\n");
        assert_eq!(cap.host, 0);
        // the capability's token never shows in its debug form
        assert!(!format!("{cap:?}").contains(&token));
        let (s, _t) = serve("{\"refused\":\"host 3 is not a remote host of this lease\"}\n".into());
        assert_eq!(
            exchange(s, 3, Duration::from_secs(1)).unwrap_err(),
            "no offer: host 3 is not a remote host of this lease"
        );
        let (s, _t) = serve(format!(
            "{{\"token_id\":1,\"capability\":{{\"lease\":\"{l}\",\"epoch\":\"{e}\",\"host\":1,\"token\":\"{token}\"}}}}\n"
        ));
        assert!(
            exchange(s, 0, Duration::from_secs(1))
                .unwrap_err()
                .contains("instead of")
        );
        let (s, _t) = serve("not json\n".into());
        assert!(exchange(s, 0, Duration::from_secs(1)).is_err());
    }

    #[test]
    fn no_channel() {
        // SAFETY: tests in this process do not read this variable concurrently with a write.
        unsafe { std::env::remove_var(OFFER_ENV) };
        assert!(
            request(0, Duration::from_secs(1))
                .unwrap_err()
                .contains("not set")
        );
    }
}
