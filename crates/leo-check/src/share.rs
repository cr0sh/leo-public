//! The commands `leoctl acquire --hosts <host> --timed none` runs on this host, one per chunk.
//!
//! `leo-check share`, for a chunk of the remote host:
//! 1. proves the grant (`leoctl --json lease verify`: hosts exactly the remote host, timed none);
//! 2. asks the offer channel for the remote host's part ([`crate::offer`]);
//! 3. records `launching` (synced to disk) before it starts anything remote, so the dispatcher knows for certain
//!    whether anything ran there;
//! 4. runs `ssh -T … <recorded leo> lease-exec --host H -- <root>/bin/<leo-check> run-share …`, writes the
//!    capability to its standard input and keeps it open (its end is the remote stop);
//! 5. forwards the remote events into the events file until `done` (checked against its sha256).
//!
//! No `done` within the chunk's duration (less a margin), an ssh that ends without one, or SIGTERM/SIGINT/SIGHUP (from
//! acquire at its `--duration`, or the dispatcher) is a lost share: stdin is closed, ssh gets 15 s to end and is then
//! killed by its pid, `lost` is recorded, and the exit is non-zero (3, or 128+n after signal n). acquire passes
//! the exit through. Exit 75 when the grant does not verify or no offer comes (nothing ran remotely).
//!
//! `leo-check local-share`, for a chunk of this host: proves the grant (hosts exactly this host, timed none), records
//! `launching`, then runs the chunk's units here, each test process inheriting the lease (its record and GPU
//! descriptors and `LEO_LEASE`), so its GPU tests nest under the grant as on the remote host; `proc` per unit, then
//! `done`. On a signal its test processes (in acquire's command group) are stopped and it exits 128+n.

use crate::util::{ssh_argv, unix_now};
use leo_paths::host::{install_signals, sh_quote, signal_pending};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// How long `lease-exec` has to claim an offer.
pub const CLAIM: Duration = Duration::from_secs(60);
/// Seconds before acquire's `--duration` at which a share gives up on its own and cleans up.
pub const MARGIN_SECS: u64 = 30;

/// This host's plan of a run's remote chunks (`<work>/share.json`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharePlan {
    pub run: String,
    pub key: String,
    pub host: String,
    pub rank: u32,
    pub alias: String,
    /// The remote host's recorded `leo` (its sync record).
    pub leo: PathBuf,
    /// leo-check's root there.
    pub root: PathBuf,
    pub self_sha: String,
    /// Per chunk, its `--duration` in seconds.
    pub durations: Vec<u64>,
    /// This host's leo.toml name (the host a `lease verify` here reports).
    pub local: String,
    /// Expect exactly one checksum-bound nextest outcome instead of libtest process records.
    #[serde(default)]
    pub routine: bool,
}

impl SharePlan {
    /// The remote command of chunk `chunk`.
    pub fn remote_cmd(&self, chunk: usize) -> String {
        let me = self.root.join("bin").join(&self.self_sha);
        format!(
            "exec {} lease-exec --host {} -- {} run-share --key {} --run {} --chunk {chunk}",
            sh_quote(&self.leo.to_string_lossy()),
            self.rank,
            sh_quote(&me.to_string_lossy()),
            self.key,
            self.run
        )
    }
}

/// The events file: JSON lines, each synced before the next step.
pub struct Events(std::fs::File);

impl Events {
    pub fn open(p: &Path) -> std::io::Result<Events> {
        Ok(Events(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)?,
        ))
    }

    pub fn put(&mut self, mut v: serde_json::Value) -> std::io::Result<()> {
        v["t"] = unix_now().into();
        self.0.write_all(format!("{v}\n").as_bytes())?;
        self.0.sync_data()
    }
}

/// Reads an events file (lines that do not parse are kept as `{"event":"unreadable"}`).
pub fn read_events(p: &Path) -> std::io::Result<Vec<serde_json::Value>> {
    let text = std::fs::read_to_string(p)?;
    Ok(text
        .lines()
        .map(|l| {
            serde_json::from_str(l)
                .unwrap_or_else(|_| serde_json::json!({"event": "unreadable", "line": l}))
        })
        .collect())
}

/// The `lease` event of `leoctl --json lease verify` output.
pub fn lease_event(stdout: &str) -> Result<serde_json::Value, String> {
    stdout
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .find(|e| e["event"] == "lease")
        .ok_or_else(|| "no lease event".to_string())
}

/// Checks `leoctl --json lease verify` output: run on host `on`, the grant holds exactly host `grant`, with timed
/// none.
pub fn check_verify(stdout: &str, on: &str, grant: &str) -> Result<(), String> {
    let ev = lease_event(stdout)?;
    if ev["host"] != on {
        return Err(format!(
            "the verification is of host {}, not {on}",
            ev["host"]
        ));
    }
    if ev["hosts"] != serde_json::json!([grant]) || ev["timed"] != "none" {
        return Err(format!(
            "the grant holds hosts {} with timed {}, not [{grant}] with none",
            ev["hosts"], ev["timed"]
        ));
    }
    Ok(())
}

/// `leoctl --json lease verify` here: Ok when this host `on`'s grant holds exactly `grant` with timed none.
pub fn verify_here(on: &str, grant: &str) -> Result<(), String> {
    check_verify(&lease_verify()?, on, grant).map_err(|e| format!("the grant does not verify: {e}"))
}

/// The output of `leoctl --json lease verify` (`leoctl` from PATH: the installed one) when it exits 0.
pub fn lease_verify() -> Result<String, String> {
    match Command::new("leoctl")
        .args(["--json", "lease", "verify"])
        .stdin(Stdio::null())
        .output()
    {
        Ok(o) if o.status.success() => Ok(String::from_utf8_lossy(&o.stdout).into_owned()),
        Ok(o) => Err(format!(
            "leoctl lease verify exited {:?}: {}",
            o.status.code(),
            String::from_utf8_lossy(&o.stderr).trim()
        )),
        Err(e) => Err(format!("leoctl: {e}")),
    }
}

/// The one host of the grant `leoctl --json lease verify` output shows, run on host `on`: Err unless it verified
/// there and holds exactly one host, with timed none.
pub fn granted_host(stdout: &str, on: &str) -> Result<String, String> {
    let ev = lease_event(stdout)?;
    if ev["host"] != on {
        return Err(format!(
            "the verification is of host {}, not {on}",
            ev["host"]
        ));
    }
    match (
        ev["hosts"].as_array().map(Vec::as_slice),
        ev["timed"].as_str(),
    ) {
        (Some([h]), Some("none")) if h.is_string() => Ok(h.as_str().unwrap().to_string()),
        _ => Err(format!(
            "the grant holds hosts {} with timed {}, not one host with none",
            ev["hosts"], ev["timed"]
        )),
    }
}

/// The plan of a focused run's one chunk (`<work>/placed.json`): its units for this host, and staged for the remote
/// host when that host is a candidate.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacedPlan {
    pub local: LocalPlan,
    pub remote: Option<SharePlan>,
}

/// `leo-check placed-share --plan F --events E`: the command of `leoctl acquire --any-host` (or `--hosts`) for a
/// focused run. It proves the grant (`leoctl --json lease verify` on this host: exactly one host, timed none), records
/// `placed {host}`, then runs the chunk where the grant is: here as `local-share` does, or on the remote host as
/// `share` does (offer, `lease-exec`, its verification there). A grant of any other host is refused (75, nothing ran).
pub fn placed_share(plan_path: &Path, events: &Path) -> i32 {
    install_signals();
    let mut ev = match Events::open(events) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("leo-check placed-share: {}: {e}", events.display());
            return 1;
        }
    };
    let refuse = |ev: &mut Events, code: i32, why: String| {
        eprintln!("leo-check placed-share: {why}");
        let _ = ev.put(serde_json::json!({"event": "refused", "why": why}));
        code
    };
    if ev.put(serde_json::json!({"event": "admitted"})).is_err() {
        return 1;
    }
    let plan: PlacedPlan = match std::fs::read(plan_path)
        .map_err(|e| e.to_string())
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
    {
        Ok(p) => p,
        Err(e) => return refuse(&mut ev, 1, format!("{}: {e}", plan_path.display())),
    };
    let local = plan.local.host.clone();
    let host = match crate::focus::ctl(&["lease", "verify"]).and_then(|o| granted_host(&o, &local))
    {
        Ok(h) => h,
        Err(e) => return refuse(&mut ev, 75, format!("the grant does not verify: {e}")),
    };
    if ev
        .put(serde_json::json!({"event": "placed", "host": host}))
        .is_err()
    {
        return 1;
    }
    if host == local && !plan.local.units.is_empty() {
        return run_local(&plan.local, &mut ev, events);
    }
    match &plan.remote {
        Some(r) if r.host == host && r.local == local => {
            run_remote(r, 0, r.durations.first().copied().unwrap_or(0), &mut ev)
        }
        _ => refuse(
            &mut ev,
            75,
            format!("the grant holds {host}, which this run is not staged for"),
        ),
    }
}

/// A chunk of this host's units (`<work>/local-<n>.json`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalPlan {
    pub host: String,
    pub units: Vec<crate::run::Spec>,
}

/// The environment of a test process under this process's lease: its own (cargo's) without lock markers or another
/// lease, plus this process's `LEO_LEASE*` (the descriptors are inherited).
pub fn leased_env(
    spec_env: Option<std::collections::BTreeMap<String, String>>,
    own: impl Iterator<Item = (String, String)>,
) -> std::collections::BTreeMap<String, String> {
    let own: Vec<(String, String)> = own.collect();
    let mut env = spec_env.unwrap_or_else(|| own.iter().cloned().collect());
    env.retain(|k, _| {
        !matches!(
            k.as_str(),
            "LEO_TIMED_LOCK" | "LEO_GPU_LOCK" | "LEO_GPU_LOCK_FD"
        ) && !k.starts_with("LEO_LEASE")
    });
    env.extend(own.into_iter().filter(|(k, _)| k.starts_with("LEO_LEASE")));
    env
}

/// `leo-check local-share --plan F --events E` (module doc). Exit 0 after `done`; 75 when the grant does not verify
/// (nothing ran); 1 on another failure; 128+n on signal n.
pub fn local_share(plan_path: &Path, events: &Path) -> i32 {
    install_signals();
    let mut ev = match Events::open(events) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("leo-check local-share: {}: {e}", events.display());
            return 1;
        }
    };
    let refuse = |ev: &mut Events, code: i32, why: String| {
        eprintln!("leo-check local-share: {why}");
        let _ = ev.put(serde_json::json!({"event": "refused", "why": why}));
        code
    };
    if ev.put(serde_json::json!({"event": "admitted"})).is_err() {
        return 1;
    }
    let plan: LocalPlan = match std::fs::read(plan_path)
        .map_err(|e| e.to_string())
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
    {
        Ok(p) => p,
        Err(e) => return refuse(&mut ev, 1, format!("{}: {e}", plan_path.display())),
    };
    if let Err(e) = verify_here(&plan.host, &plan.host) {
        return refuse(&mut ev, 75, e);
    }
    run_local(&plan, &mut ev, events)
}

/// The verified part of `local-share`: records `launching`, runs the plan's units here under this process's lease,
/// `proc` per unit, then `done`. Test logs go next to `events`. Unless stopped, it gives the cached fixtures back here
/// at its end ([`leo_lock::at_leased_run_end`]).
fn run_local(plan: &LocalPlan, ev: &mut Events, events: &Path) -> i32 {
    if ev.put(serde_json::json!({"event": "launching"})).is_err() {
        return 1;
    }
    let reg = crate::run::Registry::default();
    let mut results = Vec::new();
    for (i, u) in plan.units.iter().enumerate() {
        if signal_pending() != 0 {
            break;
        }
        let mut spec = u.clone();
        spec.env = Some(leased_env(u.env.clone(), std::env::vars()));
        let log = events.with_extension(format!("{i}.log"));
        match crate::run::run(&spec, &log, false, &reg, &mut |_| {}) {
            Ok(r) => {
                let _ = ev.put(serde_json::json!({"event": "proc", "ran": r}));
                results.push(r);
            }
            Err(e) => {
                let why = format!("{}: {e}", spec.program.display());
                eprintln!("leo-check: {why}");
                let _ = ev.put(serde_json::json!({"event": "refused", "why": why}));
                leo_lock::at_leased_run_end();
                return 1;
            }
        }
    }
    let sig = signal_pending();
    if sig != 0 {
        crate::run::signal_all(&reg, libc::SIGTERM);
        let _ = ev.put(serde_json::json!({"event": "lost", "why": format!("signal {sig}")}));
        return 128 + sig;
    }
    // the chunk's last process is gone and the lease still held: the next holder finds the memory counted
    leo_lock::at_leased_run_end();
    if ev
        .put(serde_json::json!({"event": "done", "results": results}))
        .is_err()
    {
        return 1;
    }
    0
}

pub fn share(plan_path: &Path, chunk: usize, events: &Path) -> i32 {
    install_signals();
    let mut ev = match Events::open(events) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("leo-check share: {}: {e}", events.display());
            return 1;
        }
    };
    let refuse = |ev: &mut Events, code: i32, why: String| {
        eprintln!("leo-check share: {why}");
        let _ = ev.put(serde_json::json!({"event": "refused", "why": why}));
        code
    };
    if ev.put(serde_json::json!({"event": "admitted"})).is_err() {
        return 1;
    }
    let plan: SharePlan = match std::fs::read(plan_path)
        .map_err(|e| e.to_string())
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
    {
        Ok(p) => p,
        Err(e) => return refuse(&mut ev, 1, format!("{}: {e}", plan_path.display())),
    };
    let Some(&duration) = plan.durations.get(chunk) else {
        return refuse(&mut ev, 1, format!("no chunk {chunk}"));
    };
    if let Err(e) = verify_here(&plan.local, &plan.host) {
        return refuse(&mut ev, 75, e);
    }
    run_remote(&plan, chunk, duration, &mut ev)
}

/// The verified part of `share`: the offer, `launching`, the `lease-exec` session of chunk `chunk` and its events,
/// within `duration` less [`MARGIN_SECS`] (module doc).
fn run_remote(plan: &SharePlan, chunk: usize, duration: u64, ev: &mut Events) -> i32 {
    let cap = match crate::offer::request(plan.rank, CLAIM) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("leo-check share: {e}");
            let _ = ev.put(serde_json::json!({"event": "refused", "why": e}));
            return 75;
        }
    };
    if ev.put(serde_json::json!({"event": "launching"})).is_err() {
        return 1;
    }
    let argv = ssh_argv(&plan.alias, &plan.remote_cmd(chunk));
    let mut child = match Command::new(&argv[0])
        .args(&argv[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = ev.put(serde_json::json!({"event": "lost", "why": format!("ssh: {e}")}));
            return 3;
        }
    };
    let mut stdin = child.stdin.take();
    if let Some(s) = stdin.as_mut()
        && s.write_all(cap.to_line().as_bytes())
            .and_then(|()| s.flush())
            .is_err()
    {
        // ssh is gone already; the loop below finds it ended
    }
    drop(cap);
    let (tx, rx) = mpsc::channel();
    let out = child.stdout.take().unwrap();
    std::thread::spawn(move || {
        let mut reader = BufReader::new(out);
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) if line.ends_with('\n') => {
                    if tx.send(Some(line)).is_err() {
                        return;
                    }
                }
                // Neither a torn final record nor invalid UTF-8 is a clean disconnect.
                _ => {
                    let _ = tx.send(Some(String::new()));
                    break;
                }
            }
        }
        let _ = tx.send(None);
    });
    let deadline =
        Instant::now() + Duration::from_secs(duration.saturating_sub(MARGIN_SECS).max(30));
    // (why, exit code, whether it is a positively identified transport loss or cancellation: the session cut off by
    // ssh's own failure, a signal to the ssh client, this process's deadline or a signal to it; anything else ended
    // or broke the session's protocol and is never rerun)
    let lost = loop {
        let sig = signal_pending();
        if sig != 0 {
            break (format!("signal {sig}"), 128 + sig, !plan.routine);
        }
        if Instant::now() > deadline {
            break (
                format!(
                    "no result within {} s",
                    duration.saturating_sub(MARGIN_SECS)
                ),
                3,
                !plan.routine,
            );
        }
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(Some(l)) => {
                let Ok(v) = serde_json::from_str::<serde_json::Value>(&l) else {
                    break (
                        format!("an unreadable line from {}: {l:?}", plan.host),
                        3,
                        false,
                    );
                };
                if plan.routine && matches!(v["event"].as_str(), Some("deadline" | "deadline-log"))
                {
                    let Some(why) = v["why"].as_str() else {
                        break ("invalid deadline event".into(), 3, false);
                    };
                    // Persist evidence before displaying it. Neither record permits a replay,
                    // even if the connection drops during the next record.
                    if ev
                        .put(serde_json::json!({"event": v["event"], "why": why}))
                        .is_err()
                    {
                        break ("cannot record a peer deadline".into(), 3, false);
                    }
                    eprintln!("leo-check share: {why}");
                    continue;
                }
                if plan.routine && v["event"] == "routine" {
                    let Some(event) = crate::routine::peer::verify(v, &plan.key, &plan.run) else {
                        break ("a routine result that does not verify".into(), 3, false);
                    };
                    if ev.put(event).is_err() {
                        break ("cannot record the routine result".into(), 3, false);
                    }
                    drop(stdin.take());
                    let _ = wait_or_kill(&mut child, Duration::from_secs(15));
                    // A delivered result stands even if ssh exits 255; trailing evidence
                    // (including a second result) or an unreadable stream fails closed.
                    if matches!(rx.recv_timeout(Duration::from_secs(1)), Ok(None)) {
                        return 0;
                    }
                    break (
                        "extra or unreadable data after routine result".into(),
                        3,
                        false,
                    );
                }
                if plan.routine
                    && v["event"] != "refused"
                    && !(v["event"] == "started"
                        && v["pid"].as_u64().is_some_and(|n| n > 0)
                        && v.as_object().is_some_and(|o| o.len() == 2))
                {
                    break ("unexpected event from routine runner".into(), 3, false);
                }
                if v["event"] == "done" {
                    let results: Result<Vec<crate::run::Ran>, _> =
                        serde_json::from_value(v["results"].clone());
                    match results {
                        Ok(r) if v["sha256"] == crate::remote::results_sha(&r) => {
                            let _ = ev.put(serde_json::json!({"event": "done", "results": r}));
                            drop(stdin.take());
                            let _ = wait_or_kill(&mut child, Duration::from_secs(15));
                            return 0;
                        }
                        _ => break ("a done event that does not verify".into(), 3, false),
                    }
                }
                if v["event"] == "refused" {
                    let _ = ev.put(serde_json::json!({"event": "remote-refused", "why": v["why"]}));
                }
                if ev
                    .put(serde_json::json!({"event": "remote", "remote": v}))
                    .is_err()
                {
                    break ("cannot record a remote event".into(), 3, false);
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                break ("the session reader failed".into(), 3, false);
            }
            Ok(None) => {
                break match wait_or_kill(&mut child, Duration::from_secs(15)) {
                    // ssh's own status for a connection that failed or dropped
                    SshEnd::Exited(255) => ("the connection ended (ssh exit 255)".into(), 3, true),
                    // the client was cut off on this side: it reports no remote status
                    SshEnd::Signaled(s) => (format!("the ssh client ended by signal {s}"), 3, true),
                    SshEnd::Exited(75) => {
                        // lease-exec's claim or run-share's lease verification refused there: authority, not transport
                        let _ = ev.put(serde_json::json!({"event": "remote-refused", "why": "the remote command exited 75"}));
                        (
                            "the remote command exited 75 without a result".into(),
                            3,
                            false,
                        )
                    }
                    // the remote command's own status (127: lease-exec could not start the helper; 0 with no done)
                    SshEnd::Exited(c) => (
                        format!("the remote command exited {c} without a result"),
                        3,
                        false,
                    ),
                    SshEnd::KilledHere => (
                        "the session's output ended but ssh did not exit".into(),
                        3,
                        false,
                    ),
                };
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    };
    // the stop: end the session, which lease-exec turns into SIGTERM then SIGKILL of the remote group
    drop(stdin.take());
    let _ = wait_or_kill(&mut child, Duration::from_secs(15));
    let event = if lost.2 { "lost" } else { "invalid" };
    let _ = ev.put(serde_json::json!({"event": event, "why": lost.0}));
    eprintln!("leo-check share: chunk {chunk} {event}: {}", lost.0);
    lost.1
}

/// How ssh ended.
#[derive(Debug, PartialEq, Eq)]
enum SshEnd {
    /// Its exit code: its own (255) or the remote command's.
    Exited(i32),
    /// Ended by a signal this process did not send.
    Signaled(i32),
    /// Still running after the grace: killed here.
    KilledHere,
}

/// Waits up to `grace` for `child`, then kills it by its pid.
fn wait_or_kill(child: &mut std::process::Child, grace: Duration) -> SshEnd {
    use std::os::unix::process::ExitStatusExt;
    let t0 = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(s)) => {
                return match (s.code(), s.signal()) {
                    (Some(c), _) => SshEnd::Exited(c),
                    (None, Some(n)) => SshEnd::Signaled(n),
                    (None, None) => SshEnd::KilledHere,
                };
            }
            Ok(None) if t0.elapsed() < grace => std::thread::sleep(Duration::from_millis(100)),
            _ => {
                let _ = child.kill();
                // Do not turn the deadline into an unbounded wait after signalling.
                // This short-lived share exits straight after recording its result.
                let _ = child.try_wait();
                return SshEnd::KilledHere;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grant_must_hold_exactly_the_remote_host_with_timed_none() {
        let ok = r#"{"schema":1,"event":"lease","host":"host-b","hosts":["host-a"],"timed":"none","shm":"none"}"#;
        assert!(check_verify(ok, "host-b", "host-a").is_ok());
        assert!(check_verify(ok, "host-a", "host-a").is_err());
        let both = ok.replace(r#"["host-a"]"#, r#"["host-a","host-b"]"#);
        assert!(check_verify(&both, "host-b", "host-a").is_err());
        let shared = ok.replace(r#""timed":"none""#, r#""timed":"shared""#);
        assert!(check_verify(&shared, "host-b", "host-a").is_err());
        assert!(check_verify("", "host-b", "host-a").is_err());
        // a placed run: the one host of a grant verified on this host, whichever it is
        assert_eq!(granted_host(ok, "host-b").unwrap(), "host-a");
        let here = ok.replace(r#"["host-a"]"#, r#"["host-b"]"#);
        assert_eq!(granted_host(&here, "host-b").unwrap(), "host-b");
        assert!(granted_host(ok, "host-a").is_err());
        assert!(granted_host(&both, "host-b").is_err());
        assert!(granted_host(&shared, "host-b").is_err());
        assert!(granted_host(&ok.replace(r#"["host-a"]"#, "[]"), "host-b").is_err());
        assert!(granted_host("", "host-b").is_err());
    }

    #[test]
    fn a_leased_test_keeps_cargos_environment_and_takes_the_lease() {
        let spec: std::collections::BTreeMap<String, String> = [
            ("CARGO_PKG_NAME", "m"),
            ("LEO_TIMED_LOCK", "held"),
            ("LEO_GPU_LOCK_FD", "9"),
            ("LEO_LEASE", "old"),
            ("HOME", "/h"),
        ]
        .into_iter()
        .map(|(k, v)| (k.into(), v.into()))
        .collect();
        let own = [("LEO_LEASE", "g1"), ("PATH", "/bin")]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()));
        let e = leased_env(Some(spec), own);
        assert_eq!(
            e.keys().collect::<Vec<_>>(),
            ["CARGO_PKG_NAME", "HOME", "LEO_LEASE"]
        );
        assert_eq!(e["LEO_LEASE"], "g1");
    }

    #[test]
    fn the_remote_command_and_events() {
        let p = SharePlan {
            run: "1-2".into(),
            key: "k".repeat(64),
            host: "host-a".into(),
            rank: 0,
            alias: "a".into(),
            leo: "/h/bin/leo".into(),
            root: "/h/.cache/leo/check".into(),
            self_sha: "s".into(),
            durations: vec![600],
            local: "host-b".into(),
            routine: false,
        };
        assert_eq!(
            p.remote_cmd(0),
            format!(
                "exec '/h/bin/leo' lease-exec --host 0 -- '/h/.cache/leo/check/bin/s' run-share --key {} --run 1-2 --chunk 0",
                "k".repeat(64)
            )
        );
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("e");
        let mut e = Events::open(&f).unwrap();
        e.put(serde_json::json!({"event": "admitted"})).unwrap();
        std::fs::write(&f, std::fs::read_to_string(&f).unwrap() + "torn{").unwrap();
        let v = read_events(&f).unwrap();
        assert_eq!(v[0]["event"], "admitted");
        assert!(v[0]["t"].as_f64().unwrap() > 0.0);
        assert_eq!(v[1]["event"], "unreadable");
    }
}
