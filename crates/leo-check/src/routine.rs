//! The routine check's one peer share. The local group is already running its complement.
//! A successful exit with `local` is permission to run the reserved selection here. Without
//! proof that nothing ran, only a lost transport AND a confirmed stop can give that permission.

use crate::share::{SharePlan, read_events};
use crate::stage::{Peer, clean_run, stop};
use leo_paths::host::{install_signals, signal_pending, status_code};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

pub(crate) mod peer;
mod stage;

/// Nextest inputs from the same build and listing as the local group.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Inputs {
    pub cargo: String,
    pub bins: String,
    pub filter: String,
}

/// The peer sends one terminal result, including failures, not a stream of partial reports.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Outcome {
    /// A local decision after a confirmed stop, never accepted from the wire.
    #[serde(skip)]
    Failed {
        code: i32,
        why: String,
    },
    Local {
        why: String,
    },
    Finished {
        code: i32,
        junit: String,
        waits: String,
        summary: String,
        stats: String,
        elapsed_secs: u64,
        log: String,
    },
}

fn save(path: &Path, data: &str) -> Result<(), String> {
    use std::io::Write;
    fs::File::create_new(path)
        .and_then(|mut f| f.write_all(data.as_bytes()))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Use the admission code in this build, not whichever installation was last synced.
/// The two installed tools still verify the grant on their respective hosts.
fn acquire(work: &Path, plan: &SharePlan) -> Result<i32, String> {
    let path = work.join("share.json");
    save(
        &path,
        &serde_json::to_string(plan).map_err(|e| e.to_string())?,
    )?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let result = Command::new(&exe)
        .args([
            "leoctl",
            "acquire",
            "--check-share",
            "--hosts",
            &plan.host,
            "--timed",
            "none",
            "--timeout",
            "0",
            "--duration",
            "300",
            "--",
        ])
        .arg(&exe)
        .args(["share", "--plan"])
        .arg(path)
        .args(["--chunk", "0", "--events"])
        .arg(work.join("events"))
        .stdin(Stdio::null())
        .status()
        .map_err(|e| format!("start admission: {e}"))?;
    Ok(status_code(result))
}

/// Only accept the exact protocol. In particular a refusal, an unreadable event, or
/// any evidence of a result before a disconnect disqualifies a transport retry.
fn settle(
    events: &[Value],
    code: i32,
    plan: &SharePlan,
    filter: &str,
    confirm_stop: impl FnOnce() -> Result<(), String>,
) -> Result<Outcome, String> {
    if let [e] = events
        && code == 75
        && e["event"] == "not-admitted"
        && let Some(why) = e["why"].as_str()
    {
        return Ok(Outcome::Local { why: why.into() });
    }
    if let [a, b, rest @ ..] = events
        && a["event"] == "admitted"
        && b["event"] == "launching"
    {
        let rest = match rest {
            [e, tail @ ..] if e["event"] == "remote" && e["remote"]["event"] == "started" => tail,
            other => other,
        };
        if let [last] = rest {
            if code == 0
                && last["event"] == "routine"
                && last["key"] == plan.key
                && last["run"] == plan.run
                && last["filter"] == filter
                && let Ok(result) = serde_json::from_value(last["result"].clone())
            {
                return Ok(result);
            }
            if code == 3
                && last["event"] == "lost"
                && let Some(why) = last["why"].as_str()
            {
                confirm_stop()
                    .map_err(|e| format!("connection lost ({why}); stop unconfirmed: {e}"))?;
                return Ok(Outcome::Local {
                    why: format!("share lost ({why}); stop confirmed"),
                });
            }
        }
    }
    confirm_stop()
        .map_err(|e| format!("invalid or missing share result; stop unconfirmed: {e}"))?;
    let deadline = events.iter().any(|e| e["event"] == "deadline");
    Ok(Outcome::Failed {
        code: if deadline { 1 } else { 75 },
        why: if deadline {
            "peer exceeded 240 s; stop confirmed; no replay. If no test failed, rerun the check once. If it happens again, disable the split and report it.".into()
        } else {
            format!("invalid or missing share result (admission exit {code}); stop confirmed")
        },
    })
}

fn dispatch(work: &Path, peer: &Peer, plan: &SharePlan, filter: &str) -> Result<Outcome, String> {
    let code = acquire(work, plan)?;
    let confirm = || stop(peer, &plan.self_sha, &plan.key, &plan.run, 0);
    let events = read_events(&work.join("events"))
        .map_err(|e| format!("cannot read share events: {e}; stop: {:?}", confirm()))?;
    settle(&events, code, plan, filter, confirm)
}

fn publish(work: &Path, outcome: Outcome) -> Result<i32, String> {
    match outcome {
        Outcome::Failed { code, why } => {
            eprintln!("check: peer GPU stage failed: {why}");
            Ok(code)
        }
        Outcome::Local { why } => {
            eprintln!("check: reserved GPU tests will run here: {why}");
            save(&work.join("local"), &why)?;
            Ok(0)
        }
        Outcome::Finished {
            code,
            junit,
            waits,
            summary,
            stats,
            elapsed_secs,
            log,
        } => {
            eprint!("{log}");
            eprintln!("check: peer GPU tests: {summary}");
            if matches!(code, 0 | 100) {
                if junit.is_empty() {
                    return Err("peer did not return a JUnit report".into());
                }
                save(&work.join("junit.xml"), &junit)?;
                save(&work.join("metal-gate-waits"), &waits)?;
                save(&work.join("gpu-stats"), &stats)?;
                if elapsed_secs > 180 {
                    save(
                        &work.join("slow"),
                        &format!("peer used {elapsed_secs} s of its 240 s limit"),
                    )?;
                }
            }
            if !(0..=255).contains(&code) {
                return Err(format!("invalid peer exit {code}"));
            }
            Ok(code)
        }
    }
}

fn run(store: &Path, work: &Path) -> Result<i32, String> {
    let start = Instant::now();
    let filter = fs::read_to_string(work.join("filter")).map_err(|e| e.to_string())?;
    if filter.is_empty() || !work.is_absolute() || !store.is_absolute() {
        return Err("need a peer selection and absolute work and store paths".into());
    }
    for file in [
        "controller",
        "expired",
        "events",
        "share.json",
        "local",
        "junit.xml",
        "metal-gate-waits",
        "gpu-stats",
        "slow",
    ] {
        if work.join(file).try_exists().map_err(|e| e.to_string())? {
            return Err(format!("stale file in peer work directory: {file}"));
        }
    }
    let staged = stage::prepare(store, work, &filter);
    eprintln!(
        "check: peer GPU staging {:.2} s",
        start.elapsed().as_secs_f64()
    );
    if signal_pending() != 0 {
        return Err("interrupted before admission".into());
    }
    // The supervisor races this rename at the setup deadline. Only its winner
    // can publish a decision, and no grant or offer can precede this handoff.
    fs::rename(work.join("preparing"), work.join("controller"))
        .map_err(|e| format!("peer setup handoff: {e}"))?;
    let (peer, mut plan) = match staged {
        Ok(ready) => ready,
        Err(why) => return publish(work, Outcome::Local { why }),
    };
    plan.routine = true;
    // Leave room inside the supervisor's wall limit for the full grant, its grace,
    // a fresh stop connection and cleanup. No grant or offer yet on a slow setup.
    let outcome = if start.elapsed().as_secs() >= 90 {
        Outcome::Local {
            why: "peer setup took at least 90 s".into(),
        }
    } else {
        dispatch(work, &peer, &plan, &filter)?
    };
    // On uncertainty leave the pin intact. Cleanup never substitutes for stop confirmation.
    if signal_pending() == 0
        && let Err(e) = clean_run(&peer, &plan.self_sha, &plan.key, &plan.run)
    {
        eprintln!("check: peer run cleanup: {e}");
    }
    publish(work, outcome)
}

pub(crate) fn main(store: &Path, work: &Path) -> i32 {
    install_signals();
    let code = run(store, work).unwrap_or_else(|why| {
        eprintln!("check: peer GPU stage failed: {why}");
        75
    });
    match signal_pending() {
        0 => code,
        sig => 128 + sig,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn plan() -> SharePlan {
        SharePlan {
            run: "123-4".into(),
            key: "a".repeat(64),
            host: "host-a".into(),
            rank: 0,
            alias: "peer".into(),
            leo: "/bin/leo".into(),
            root: "/cache".into(),
            self_sha: "b".repeat(64),
            durations: vec![300],
            local: "host-b".into(),
            routine: true,
        }
    }

    fn launched() -> Vec<Value> {
        vec![
            json!({"event":"admitted"}),
            json!({"event":"launching"}),
            json!({"event":"remote", "remote":{"event":"started", "pid":7}}),
        ]
    }

    fn result(code: i32) -> Value {
        json!({"event":"routine", "run":plan().run, "key":plan().key, "filter":"f",
            "result": Outcome::Finished{ code, junit:"report".into(), waits:String::new(),
                stats:"1 177.2 61234567890\n".into(), elapsed_secs:181,
                summary:"one test".into(), log:String::new() }})
    }

    fn assert_invalid(events: &[Value], code: i32) {
        let result = settle(events, code, &plan(), "f", || Ok(()));
        assert!(matches!(result, Ok(Outcome::Failed { code: 75, .. })));
    }
    #[test]
    fn the_reservation_only_returns_on_positive_evidence() {
        let refused = json!({"event":"not-admitted", "why":"peer busy"});
        let events = [refused];
        assert!(matches!(
            settle(&events, 75, &plan(), "f", || panic!()),
            Ok(Outcome::Local { .. })
        ));
        assert_invalid(&events, 1);
        assert_invalid(&[], 75);
        let lost = json!({"event":"lost", "why":"ssh exit 255"});
        let mut ev = launched();
        ev.push(lost.clone());
        assert!(matches!(
            settle(&ev, 3, &plan(), "f", || Ok(())),
            Ok(Outcome::Local { .. })
        ));
        let error = settle(&ev, 3, &plan(), "f", || Err("still running".into())).unwrap_err();
        assert!(error.contains("unconfirmed") && error.contains("still running"));
        for before_loss in [
            result(100),
            result(0),
            json!({"event":"unreadable"}),
            json!({"event":"remote-refused"}),
            json!({"event":"invalid"}),
            json!({"event":"remote", "remote":{"event":"proc"}}),
        ] {
            let mut ev = launched();
            ev.extend([before_loss, lost.clone()]);
            assert_invalid(&ev, 3);
        }
        let mut ev = launched();
        ev.extend([json!({"event":"deadline"}), lost]);
        let failed = settle(&ev, 3, &plan(), "f", || Ok(())).unwrap();
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(publish(dir.path(), failed).unwrap(), 1);
        assert!(!dir.path().join("local").exists());
    }

    #[test]
    fn the_verified_share_keeps_its_own_status_and_files() {
        for code in [0, 100, 75, 1] {
            let dir = tempfile::tempdir().unwrap();
            let mut ev = launched();
            ev.push(result(code));
            let outcome = settle(&ev, 0, &plan(), "f", || panic!()).unwrap();
            assert_eq!(publish(dir.path(), outcome).unwrap(), code);
            assert!(!dir.path().join("local").exists());
            for file in ["junit.xml", "metal-gate-waits", "gpu-stats", "slow"] {
                assert_eq!(dir.path().join(file).is_file(), matches!(code, 0 | 100));
            }
            for field in ["filter", "key", "run", "result"] {
                let mut bad = ev.clone();
                bad.last_mut().unwrap()[field] = json!("wrong");
                assert_invalid(&bad, 0);
            }
        }
    }
}
