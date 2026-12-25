//! The remote host's side of a lease, run as `leo lease-anchor`, `leo lease-exec`, `leo lease-hold` and
//! `leo lease-segment` (no alias names them).
//!
//! - `leo lease-anchor --host H`: an anchor (or a fence, an identification, or a measurement that creates nothing:
//!   the first request decides) of host `H` on its standard streams, which ssh connects to the broker on the lock host
//!   ([`leo_lock::serve`] over [`leo_lock::PipeStream::stdio`]). Its lease directory and GPU lock are this host's state
//!   dir's ([`leo_lock::Layout::anchor_roots`]); a missing lease directory refuses. It logs on standard error only.
//!   Exit 0 at the link's orderly end, 75 on a refusal or a failure.
//! - `leo lease-exec --host H -- CMD...`: reads one capability line on standard input (never an argument), claims
//!   the lease from host `H`'s anchor ([`leo_lock::claim`]) and spawns CMD holding it ([`leo_lock::Claimed::command`]),
//!   in its own process group, standard input `/dev/null`. It keeps its own standard input open after the line: its
//!   end (the ssh client went away, so ssh closed the session) or SIGTERM, SIGINT or SIGHUP sends SIGTERM to CMD's
//!   group, then SIGKILL 10 s later. Spawn and supervise rather than exec: without a pty (which would echo the
//!   capability into the rank's log) only a supervising parent turns the session's end into a stop. Exit: CMD's
//!   code (128+n after signal n), 75 when the claim fails (CMD never runs), 127 when CMD cannot start.
//! - `leo lease-hold --host H --manifest M --ttl S [--hf SNAP [--send-manifest M2 --listen IP:PORT]]`: host `H`'s part
//!   of a scoped hold (`leoctl hold` starts it over ssh). One capability line on standard input, then the claim; a
//!   fill's claim becomes this host's part ([`leo_lock::Claimed::into_resident`]), held in this process
//!   ([`leo_shm::scoped::hold_part`]; HF fill: converted from SNAP, with the lock host's rank served from SNAP by an
//!   in-process sender, [`leo_shm::scoped::send_part`]). Its standard input's end (`leoctl hold` released, or its
//!   ssh went away) or SIGTERM,
//!   SIGINT or SIGHUP releases: the part drains (its users end on their own; none is killed). Events (JSON lines) on
//!   standard output, logs on standard error. Exit: the holder's code (0 released, 1 failed), 128+n after signal n,
//!   75 when the claim fails or is not a fill's (nothing is held).
//! - `leo lease-segment --host H status | release --generation G`: host `H`'s segment advertisement as one JSON line
//!   (`advert`, `live`: its holder answers a probe, `error`: never shown as no segment), or a release request of
//!   generation G to its holder (the same user's handshake: no lease is needed to ask). Exit 0, 75 on a failure.

use std::io::{self, BufRead, Read, Write};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use clap::Parser;
use leo_lock::{Capability, Layout};
use leo_paths::host::{install_signals, signal_pending, status_code};

/// The exit code of a refusal: the transition code.
const EXIT_REFUSED: i32 = 75;
/// SIGTERM to SIGKILL for the command's group.
const KILL_GRACE: Duration = Duration::from_secs(10);
/// How long a claim's reads and writes may take.
const CLAIM_LIMIT: Duration = Duration::from_secs(10);
/// The longest capability line.
const MAX_LINE: u64 = 8192;

fn say(msg: &str) {
    let _ = writeln!(io::stderr(), "{msg}");
}

fn layout() -> Result<Layout, String> {
    leo_paths::Paths::from_env()
        .map(|p| Layout::new(p.state_dir()))
        .map_err(|e| e.to_string())
}

#[derive(Parser)]
#[command(name = "leo lease-anchor")]
struct AnchorArgs {
    /// This host's index (its rank in leo.toml).
    #[arg(long)]
    host: u32,
}

/// `leo lease-anchor`; `args[0]` is the program name.
pub fn lease_anchor(args: Vec<std::ffi::OsString>) -> i32 {
    let a = AnchorArgs::parse_from(args);
    let roots = match layout().and_then(|l| l.anchor_roots(a.host).map_err(|e| e.to_string())) {
        Ok(r) => r,
        Err(e) => {
            say(&format!("[lease-anchor] refused: {e}"));
            return EXIT_REFUSED;
        }
    };
    let mut link = match leo_lock::PipeStream::stdio() {
        Ok(l) => l,
        Err(e) => {
            say(&format!("[lease-anchor] its standard streams: {e}"));
            return EXIT_REFUSED;
        }
    };
    match leo_lock::serve(&roots, &mut link) {
        Ok(()) => 0,
        Err(e) => {
            say(&format!("[lease-anchor] host {}: {e}", a.host));
            EXIT_REFUSED
        }
    }
}

#[derive(Parser)]
#[command(name = "leo lease-exec")]
struct ExecArgs {
    /// This host's index (its rank in leo.toml).
    #[arg(long)]
    host: u32,
    /// The command to run holding the lease.
    #[arg(last = true, required = true)]
    cmd: Vec<String>,
}

/// `leo lease-exec`; `args[0]` is the program name.
pub fn lease_exec(args: Vec<std::ffi::OsString>) -> i32 {
    let a = ExecArgs::parse_from(args);
    install_signals();
    let mut input = io::BufReader::new(io::stdin());
    let (cap, roots) = match claim_input(&mut input, a.host, "lease-exec") {
        Ok(c) => c,
        Err(code) => return code,
    };
    let mut claimed = match leo_lock::claim(&roots, &cap, Instant::now() + CLAIM_LIMIT) {
        Ok(c) => c,
        Err(e) => {
            say(&format!("[lease-exec] the claim failed, nothing runs: {e}"));
            return EXIT_REFUSED;
        }
    };
    drop(cap);
    let mut c = Command::new(&a.cmd[0]);
    c.args(&a.cmd[1..]).stdin(Stdio::null()).process_group(0);
    claimed.command(&mut c);
    let child = c.spawn();
    // the command holds the lease now; this process keeps no copy
    drop(claimed);
    let mut child = match child {
        Ok(c) => c,
        Err(e) => {
            say(&format!("[lease-exec] cannot run {}: {e}", a.cmd[0]));
            return 127;
        }
    };
    // the end of standard input: the session is over
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = io::copy(&mut input, &mut io::sink());
        let _ = tx.send(());
    });
    let pgid = child.id() as libc::pid_t;
    let killpg = |sig| {
        // SAFETY: signalling the command's own process group.
        unsafe { libc::killpg(pgid, sig) };
    };
    let mut term_at: Option<Instant> = None;
    let mut killed = false;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if term_at.is_some() {
                    killpg(libc::SIGKILL); // nothing of the group outlives this process's stop
                }
                return status_code(status);
            }
            Ok(None) => {}
            Err(e) => {
                say(&format!("[lease-exec] waiting for the command: {e}"));
                killpg(libc::SIGKILL);
                return 1;
            }
        }
        let gone = matches!(
            rx.try_recv(),
            Ok(()) | Err(mpsc::TryRecvError::Disconnected)
        );
        let sig = signal_pending();
        match term_at {
            None if gone || sig != 0 => {
                say(&format!(
                    "[lease-exec] {}: SIGTERM to the command's group",
                    if sig != 0 {
                        format!("signal {sig}")
                    } else {
                        "the session ended".into()
                    }
                ));
                killpg(libc::SIGTERM);
                term_at = Some(Instant::now());
            }
            Some(t) if !killed && t.elapsed() >= KILL_GRACE => {
                say("[lease-exec] still running after SIGTERM: SIGKILL");
                killpg(libc::SIGKILL);
                killed = true;
            }
            _ => {}
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[derive(Parser)]
#[command(name = "leo lease-hold")]
struct HoldArgs {
    /// This host's index (its rank in leo.toml).
    #[arg(long)]
    host: u32,
    /// This host's segment manifest.
    #[arg(long)]
    manifest: PathBuf,
    /// Release after this many seconds.
    #[arg(long)]
    ttl: f64,
    /// Convert this host's tensors from this HF snapshot dir (else copy the manifest's source files).
    #[arg(long, value_name = "SNAP")]
    hf: Option<PathBuf>,
    /// HF fill: also serve the lock host's rank, planned in this manifest, converted from `--hf`.
    #[arg(long, value_name = "M", requires_all = ["hf", "listen"])]
    send_manifest: Option<PathBuf>,
    /// The sender's address, IP:PORT.
    #[arg(long, value_name = "IP:PORT", requires = "send_manifest")]
    listen: Option<String>,
}

/// `leo lease-hold`; `args[0]` is the program name. See the module doc.
pub fn lease_hold(args: Vec<std::ffi::OsString>) -> i32 {
    let a = HoldArgs::parse_from(args);
    // This ssh carries stderr and events, but does not forward the collectors.
    leo_obs::init_stderr();
    hold_res(&a)
}

fn hold_res(a: &HoldArgs) -> i32 {
    install_signals();
    let mut input = io::BufReader::new(io::stdin());
    let (cap, roots) = match claim_input(&mut input, a.host, "lease-hold") {
        Ok(c) => c,
        Err(code) => return code,
    };
    let claimed = match leo_lock::claim(&roots, &cap, Instant::now() + CLAIM_LIMIT) {
        Ok(c) => c,
        Err(e) => {
            say(&format!(
                "[lease-hold] the claim failed, nothing is held: {e}"
            ));
            return EXIT_REFUSED;
        }
    };
    drop(cap);
    let part = match claimed.into_resident() {
        Ok(p) => p,
        Err(e) => {
            say(&format!("[lease-hold] {e}; nothing is held"));
            return EXIT_REFUSED;
        }
    };
    // the end of standard input (the session is over: `leoctl hold` released or went away) or a signal: release
    let ended = Arc::new(AtomicBool::new(false));
    let flag = ended.clone();
    std::thread::spawn(move || {
        let _ = io::copy(&mut input, &mut io::sink());
        flag.store(true, Ordering::SeqCst);
    });
    let stop = {
        let ended = ended.clone();
        move || ended.load(Ordering::SeqCst) || signal_pending() != 0
    };
    let sender = match (&a.send_manifest, &a.hf, &a.listen) {
        (Some(m), Some(hf), Some(listen)) => {
            let send = leo_shm::scoped::ScopedSend {
                manifest: m.clone(),
                hf: hf.clone(),
                listen: listen.clone(),
                events: None,
            };
            let stop = stop.clone();
            Some(std::thread::spawn(move || {
                leo_shm::scoped::send_part(&send, &stop)
            }))
        }
        _ => None,
    };
    let hold = leo_shm::scoped::ScopedHold {
        manifest: a.manifest.clone(),
        ttl: a.ttl,
        threads: 16,
        free_wait: 30.0,
        min_free_gb: leo_shm::holder::MIN_FREE_GB,
        fill_floor_gb: leo_shm::holder::FILL_FLOOR_GB,
        source: match &a.hf {
            Some(snap) => leo_shm::scoped::Source::Hf(snap.clone()),
            None => leo_shm::scoped::Source::Files,
        },
        events: None,
    };
    let code = leo_shm::scoped::hold_part(part, &hold, &stop);
    // the sender ends with the hold at the latest
    ended.store(true, Ordering::SeqCst);
    if let Some(s) = sender {
        let _ = s.join();
    }
    match signal_pending() {
        0 => code,
        sig => 128 + sig,
    }
}

/// Reads one capability line on `input` (never an argument) for host `host`, and this host's lease roots; a refusal
/// is said on standard error and is the exit code.
fn claim_input(
    input: &mut impl BufRead,
    host: u32,
    who: &str,
) -> Result<(Capability, leo_lock::AnchorRoots), i32> {
    let mut line = String::new();
    let read = input.take(MAX_LINE).read_line(&mut line);
    let cap = match read
        .map_err(|e| e.to_string())
        .and_then(|_| Capability::parse(&line))
    {
        Ok(c) => c,
        Err(e) => {
            say(&format!("[{who}] no capability on standard input: {e}"));
            return Err(EXIT_REFUSED);
        }
    };
    if cap.host != host {
        say(&format!(
            "[{who}] the capability is for host {}, this is host {host}",
            cap.host
        ));
        return Err(EXIT_REFUSED);
    }
    match layout().and_then(|l| l.anchor_roots(host).map_err(|e| e.to_string())) {
        Ok(r) => Ok((cap, r)),
        Err(e) => {
            say(&format!("[{who}] refused: {e}"));
            Err(EXIT_REFUSED)
        }
    }
}

#[derive(Parser)]
#[command(name = "leo lease-segment")]
struct SegmentArgs {
    /// This host's index (its rank in leo.toml).
    #[arg(long)]
    host: u32,
    #[command(subcommand)]
    cmd: SegmentCmd,
}

#[derive(clap::Subcommand)]
enum SegmentCmd {
    /// Print this host's segment as one JSON object: `advert` (or null), `live` (its holder answers a probe; null
    /// when unknown) and `error` (null, or why it cannot be read).
    Status,
    /// Ask the holder of generation G on this host to release it; prints `requested` or `not_resident`.
    Release {
        #[arg(long, value_name = "G")]
        generation: String,
    },
}

/// `leo lease-segment`; `args[0]` is the program name. See the module doc.
pub fn lease_segment(args: Vec<std::ffi::OsString>) -> i32 {
    let a = SegmentArgs::parse_from(args);
    let roots = layout().and_then(|l| {
        l.anchor_roots(a.host)
            .and_then(|r| r.segment())
            .map_err(|e| e.to_string())
    });
    match a.cmd {
        SegmentCmd::Status => {
            let report = match &roots {
                Ok(r) => segment_report(r),
                Err(e) => serde_json::json!({"advert": null, "live": null, "error": e}),
            };
            let _ = writeln!(io::stdout(), "{report}");
            0
        }
        SegmentCmd::Release { generation } => {
            let outcome = roots.and_then(|r| {
                leo_lock::request_release(&r, &generation).map_err(|e| e.to_string())
            });
            match outcome {
                Ok(leo_lock::ReleaseOutcome::Requested) => {
                    let _ = writeln!(io::stdout(), "requested");
                    0
                }
                Ok(leo_lock::ReleaseOutcome::NotResident) => {
                    let _ = writeln!(io::stdout(), "not_resident");
                    0
                }
                Err(e) => {
                    say(&format!("[lease-segment] release of {generation}: {e}"));
                    EXIT_REFUSED
                }
            }
        }
    }
}

/// A host's segment as `leo lease-segment status` and `leoctl status` report it: `advert` (generation, epoch, key,
/// since, host) or null when there is none, `live` (whether its holder answers a probe handshake; null without an
/// advertisement or when it cannot be read), `error` (why the advertisement cannot be read: never shown as none).
pub(crate) fn segment_report(roots: &leo_lock::SegmentRoots) -> serde_json::Value {
    match leo_lock::read_advert(roots) {
        Ok(None) => serde_json::json!({"advert": null, "live": null, "error": null}),
        Ok(Some(ad)) => {
            let live = leo_lock::probe(roots, &ad.generation, &ad.epoch).is_ok();
            serde_json::json!({
                "advert": {
                    "generation": ad.generation,
                    "epoch": ad.epoch,
                    "key": ad.key,
                    "since": ad.since,
                    "host": ad.host,
                },
                "live": live,
                "error": null,
            })
        }
        Err(e) => serde_json::json!({"advert": null, "live": null, "error": e.to_string()}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_applets_take_a_host_and_lease_exec_a_command() {
        let a = AnchorArgs::try_parse_from(["leo lease-anchor", "--host", "0"]).unwrap();
        assert_eq!(a.host, 0);
        assert!(AnchorArgs::try_parse_from(["leo lease-anchor"]).is_err());
        let e = ExecArgs::try_parse_from(["leo lease-exec", "--host", "1", "--", "sh", "-c", "x"])
            .unwrap();
        assert_eq!(
            (e.host, e.cmd),
            (1, vec!["sh".into(), "-c".into(), "x".into()])
        );
        assert!(ExecArgs::try_parse_from(["leo lease-exec", "--host", "1"]).is_err());
        assert!(ExecArgs::try_parse_from(["leo lease-exec", "--", "true"]).is_err());
    }

    #[test]
    fn lease_hold_takes_its_fill_and_lease_segment_its_requests() {
        let base = [
            "leo lease-hold",
            "--host",
            "0",
            "--manifest",
            "/m",
            "--ttl",
            "9.5",
        ];
        let with = |extra: &[&str]| {
            HoldArgs::try_parse_from(base.iter().chain(extra).copied().collect::<Vec<_>>())
        };
        let h = with(&[]).unwrap();
        assert_eq!((h.host, h.ttl, h.hf, h.send_manifest), (0, 9.5, None, None));
        let hf = with(&[
            "--hf",
            "/s",
            "--send-manifest",
            "/m1",
            "--listen",
            "127.0.0.1:0",
        ])
        .unwrap();
        assert_eq!(hf.listen.as_deref(), Some("127.0.0.1:0"));
        // a sender needs the snapshot and an address; an address needs a sender
        assert!(with(&["--send-manifest", "/m1", "--listen", "x:1"]).is_err());
        assert!(with(&["--hf", "/s", "--send-manifest", "/m1"]).is_err());
        assert!(with(&["--hf", "/s", "--listen", "x:1"]).is_err());
        assert!(HoldArgs::try_parse_from(["leo lease-hold", "--host", "0"]).is_err());
        let s =
            SegmentArgs::try_parse_from(["leo lease-segment", "--host", "0", "status"]).unwrap();
        assert!(matches!(s.cmd, SegmentCmd::Status));
        let r = SegmentArgs::try_parse_from([
            "leo lease-segment",
            "--host",
            "0",
            "release",
            "--generation",
            "g",
        ])
        .unwrap();
        assert!(matches!(r.cmd, SegmentCmd::Release { generation } if generation == "g"));
        assert!(
            SegmentArgs::try_parse_from(["leo lease-segment", "--host", "0", "release"]).is_err()
        );
    }

    #[test]
    fn a_segment_report_never_shows_an_unreadable_advertisement_as_none() {
        // under /tmp: the socket paths of a lease dir must fit (103 bytes; $TMPDIR may be long)
        let d = tempfile::Builder::new()
            .prefix("ls")
            .tempdir_in("/tmp")
            .unwrap();
        std::fs::create_dir_all(d.path().join("lease")).unwrap();
        let roots = Layout::new(d.path())
            .anchor_roots(1)
            .unwrap()
            .segment()
            .unwrap();
        let none = serde_json::json!({"advert": null, "live": null, "error": null});
        assert_eq!(segment_report(&roots), none);
        std::fs::create_dir_all(roots.dir()).unwrap();
        assert_eq!(segment_report(&roots), none);
        std::fs::write(roots.ad_path(), "not an advertisement").unwrap();
        let r = segment_report(&roots);
        assert!(r["advert"].is_null() && r["live"].is_null(), "{r}");
        assert!(r["error"].as_str().is_some_and(|e| !e.is_empty()), "{r}");
    }
}
