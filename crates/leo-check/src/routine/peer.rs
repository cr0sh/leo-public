//! A routine chunk is one nextest invocation. No live output crosses the connection:
//! the JUnit, exit, diagnostics and Metal waits arrive as one checksummed record.

use super::{Inputs, Outcome, save};
use crate::run::Spec;
use crate::util::sha256_hex;
use leo_lock::test_gpu::{GATE_WAITS_ENV, REFUSED, STATS_ENV};
use leo_paths::host::{signal_pending, status_code};
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const HOLD: &str = "descendants.lock";

/// Only the supervising thread writes to the wire. The watchdog publishes expiry
/// before signalling the group: the worker's resulting exit is never a result.
/// The watchdog itself does no I/O, so a blocked log or ssh cannot delay KILL.
pub(crate) fn supervise(
    dir: &Path,
    out: &mut dyn io::Write,
    work: impl FnOnce(Instant) -> Result<Value, (i32, String)> + Send,
) -> Result<(), (i32, String)> {
    supervise_for(
        dir,
        out,
        Duration::from_secs(240),
        Duration::from_secs(2),
        work,
    )
}

fn supervise_for(
    dir: &Path,
    out: &mut dyn io::Write,
    limit: Duration,
    grace: Duration,
    work: impl FnOnce(Instant) -> Result<Value, (i32, String)> + Send,
) -> Result<(), (i32, String)> {
    use crate::remote::emit;
    use std::sync::mpsc::{RecvTimeoutError, channel};
    let pid = std::process::id() as i32;
    // SAFETY: getpgrp has no preconditions.
    if unsafe { libc::getpgrp() } != pid {
        return Err((1, "routine runner needs its own process group".into()));
    }
    let started = Instant::now();
    std::thread::scope(|scope| {
        let (cancel, cancelled) = channel::<()>();
        let (done, result) = channel();
        let expired = done.clone();
        scope.spawn(move || {
            if cancelled.recv_timeout(limit.saturating_sub(started.elapsed()))
                == Err(RecvTimeoutError::Timeout)
            {
                let _ = expired.send(None);
                // SAFETY: this process leads the group lease-exec created for us.
                unsafe { libc::killpg(pid, libc::SIGTERM) };
                std::thread::sleep(grace);
                // SAFETY: as above. The scope cannot return before this thread ends.
                unsafe { libc::killpg(pid, libc::SIGKILL) };
            }
        });
        scope.spawn(move || {
            let _ = done.send(Some(work(started)));
        });
        match result.recv().expect("worker or watchdog") {
            Some(answer) => emit(out, answer?),
            None => {
                // Fence replay on the wire first, even if the log transfer fails.
                let why = format!(
                    "peer GPU share exceeded its {} s limit",
                    limit.as_secs_f64()
                );
                emit(out, json!({"event":"deadline", "why":why}));
                let log = match fs::read(dir.join("log")) {
                    Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
                    Err(e) => format!("log unavailable: {e}"),
                };
                emit(
                    out,
                    json!({"event":"deadline-log", "why":deadline_log(&log)}),
                );
                return Err((1, why));
            }
        }
        drop(cancel);
        Ok(())
    })
}

/// Nextest can leave processes outside the runner's group. Every child inherits
/// this chunk's flock until exit, alongside its lease. Probe a *new* description.
pub(crate) fn descendants(dir: &Path) -> Result<bool, String> {
    let path = dir.join(HOLD);
    let fd = match File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&path)
    {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    match fd.try_lock() {
        Ok(()) => Ok(false),
        Err(fs::TryLockError::WouldBlock) => Ok(true),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn inherit(cmd: &mut Command, hold: &File) {
    let fd = hold.as_raw_fd();
    // SAFETY: only async-signal-safe fcntl in the fork child, with the file live at spawn.
    unsafe {
        cmd.pre_exec(move || {
            if libc::fcntl(fd, libc::F_SETFD, 0) == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

fn signed(key: &str, run: &str, filter: &str, result: Outcome) -> Value {
    let mut record =
        json!({"event":"routine", "key":key, "run":run, "filter":filter, "result":result});
    record["sha256"] = sha256_hex(record.to_string().as_bytes()).into();
    record
}

/// The coordinator also verifies the filter against the reserved share before publication.
pub(crate) fn verify(mut record: Value, key: &str, run: &str) -> Option<Value> {
    let checksum = record.as_object_mut()?.remove("sha256")?;
    (record["event"] == "routine"
        && record["key"] == key
        && record["run"] == run
        && checksum == sha256_hex(record.to_string().as_bytes()))
    .then_some(record)
}

// All paths and the exact expression are arguments, never interpolated shell source.
// exec is important: gpu-lock sends TERM directly to nextest on a memory refusal.
const WARM_AND_RUN: &str = r#"
"$1" --workers "$LEO_GPU_SLOTS"
export LEO_METAL_GATE_WAITS="$3/metal-gate-waits"
exec "$2" nextest run --workspace-remap "$PWD" --cargo-metadata "$3/cargo.json" \
  --binaries-metadata "$3/bins.json" --tool-config-file "leo-check:$3/store.toml" \
  --profile check --test-threads "$LEO_GPU_SLOTS" --color never --status-level pass -E "$4"
"#;

// Progress is diagnostic only. Only a final JUnit can prove a result. Nextest prints
// `PASS [ 0.123s] (1/2) leo-model name` and can repeat failures in the final summary.
fn completed(line: &str) -> Option<(&str, &str)> {
    let (status, rest) = line.split_once('[')?;
    let status = status.trim();
    if matches!(status, "SLOW" | "SKIP" | "START" | "") {
        return None;
    }
    let (time, rest) = rest.split_once(']')?;
    time.trim().strip_suffix('s')?.parse::<f64>().ok()?;
    let name = rest.split_once("leo-model ")?.1.trim();
    (!name.is_empty()).then_some((status, name))
}

fn quiet_log(log: &str) -> String {
    log.split_inclusive('\n')
        .filter(|line| !matches!(completed(line), Some(("PASS", _))))
        .collect()
}

fn deadline_log(log: &str) -> String {
    let mut finished = std::collections::BTreeSet::new();
    let mut failed = std::collections::BTreeSet::new();
    for (status, name) in log.lines().filter_map(completed) {
        finished.insert(name);
        if status != "PASS" {
            failed.insert(name);
        }
    }
    let failures = if failed.is_empty() {
        "no failures recorded".to_owned()
    } else {
        format!(
            "failed: {}",
            failed.into_iter().collect::<Vec<_>>().join(", ")
        )
    };
    format!(
        "{} tests finished; {failures}.\nPeer log:\n{log}",
        finished.len()
    )
}

pub(crate) fn run(
    root: &Path,
    dir: &Path,
    units: &[Spec],
    inputs: &Inputs,
    key: &str,
    run: &str,
    started: std::time::Instant,
) -> Result<Value, String> {
    let [model, warm, prepare, nextest] = units else {
        return Err("expected a model test binary and three helpers".into());
    };
    let tree = root.join("rev").join(key).join("tree");
    let mut env = crate::env::remote_base(std::env::vars());
    env.retain(|name, _| !name.starts_with("NEXTEST_"));
    env.extend(model.env.clone().unwrap_or_default());
    let io = |e: io::Error| format!("{}: {e}", dir.display());
    let hold = File::create_new(dir.join(HOLD)).map_err(io)?;
    hold.try_lock()
        .map_err(|e| format!("acquiring chunk lock: {e}"))?;
    let check = || {
        if signal_pending() != 0
            || dir.join(crate::remote::STOP).try_exists().map_err(io)?
            || !dir.parent().unwrap().join("run.json").is_file()
        {
            return Err("the routine chunk was stopped".to_owned());
        }
        Ok(())
    };
    check()?;
    let no_slot = |why: &str| {
        leo_lock::at_leased_run_end();
        Outcome::Local {
            why: format!("peer has no GPU slot: {}", why.trim()),
        }
    };
    if let Err(why) = leo_lock::test_gpu::preflight_check() {
        drop(hold); // No children started.
        check()?;
        return Ok(signed(key, run, &inputs.filter, no_slot(&why)));
    }
    let log = File::create_new(dir.join("log")).map_err(io)?;
    let command = |program: std::path::PathBuf| {
        let mut cmd = Command::new(program);
        check()?;
        cmd.current_dir(&tree)
            .env_clear()
            .envs(&env)
            .stdin(Stdio::null())
            .stdout(log.try_clone().map_err(io)?)
            .stderr(log.try_clone().map_err(io)?);
        inherit(&mut cmd, &hold);
        Ok::<_, String>(cmd)
    };

    // Like check-bin locally, the verified, content-addressed executables already
    // share a stable directory. Keep all mutable nextest state private to this chunk.
    let mut bins: Value = serde_json::from_str(&inputs.bins).map_err(|e| e.to_string())?;
    if !bins["rust-binaries"]
        .as_object()
        .is_some_and(|b| b.len() == 1 && b.contains_key("leo-model"))
    {
        return Err("expected only leo-model in the peer binary list".into());
    }
    bins["rust-binaries"]["leo-model"]["binary-path"] = json!(root.join(&model.program));
    save(&dir.join("bins.json"), &bins.to_string())?;
    save(&dir.join("cargo.json"), &inputs.cargo)?;
    save(
        &dir.join("store.toml"),
        &format!("[store]\ndir = {}\n", json!(dir)),
    )?;
    let waits = dir.join("metal-gate-waits");
    save(&waits, "")?;
    let stats = dir.join("stats");
    let code = status_code(command(root.join(&prepare.program))?.status().map_err(io)?);
    if code != 0 {
        leo_lock::at_leased_run_end();
        return Err(format!(
            "preparing test fixtures exited {code}: {}",
            fs::read_to_string(dir.join("log")).map_err(io)?
        ));
    }
    let mut cmd = command(std::env::current_exe().map_err(io)?)?;
    cmd.env(STATS_ENV, &stats).env_remove(GATE_WAITS_ENV);
    cmd.args(["gpu-lock", "/bin/bash", "-euc", WARM_AND_RUN, "--"])
        .arg(root.join(&warm.program))
        .arg(root.join(&nextest.program))
        .arg(dir)
        .arg(&inputs.filter);
    let code = status_code(cmd.status().map_err(io)?);
    drop(hold);
    check()?;
    if descendants(dir)? {
        return Err("nextest descendants still running".into());
    }
    let log = String::from_utf8_lossy(&fs::read(dir.join("log")).map_err(io)?).into_owned();
    let stats = fs::read_to_string(stats).map_err(|e| format!("gpu-lock: {e}: {log}"))?;
    let result = if code == REFUSED && stats == "no-slot\n" {
        no_slot(&log)
    } else {
        let fields = stats.split_whitespace().collect::<Vec<_>>();
        let [slots, seconds, bytes] = fields.as_slice() else {
            return Err("bad GPU stats".into());
        };
        let low = bytes.parse::<u64>().map_or_else(
            |_| "unknown".to_owned(),
            |n| format!("{:.2} GB", n as f64 / 1e9),
        );
        Outcome::Finished {
            code,
            junit: if matches!(code, 0 | 100) {
                fs::read_to_string(dir.join("check/junit.xml")).map_err(io)?
            } else {
                String::new()
            },
            waits: fs::read_to_string(waits).map_err(io)?,
            summary: format!("{seconds} s; slots {slots}; lowest available memory {low}"),
            stats,
            elapsed_secs: started.elapsed().as_secs_f64().ceil() as u64,
            log: quiet_log(&log),
        }
    };
    Ok(signed(key, run, &inputs.filter, result))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_is_distinct_and_only_passing_lines_are_quiet() {
        let passing = "     PASS [  0.020s] ( 1/3) leo-model ok\n";
        let rest = "SLOW [>15.000s] leo-model hang\nTIMEOUT [15.300s] ( 2/3) leo-model hang\nFAIL [0.2s] ( 3/3) leo-model failed\nassertion failed\nFAIL [0.2s] leo-model failed\n";
        let log = format!("{passing}{rest}");
        assert_eq!(quiet_log(&log), rest);
        let detail = deadline_log(&log);
        assert!(detail.contains("3 tests finished; failed: failed, hang"));
        assert!(detail.ends_with(&log));
        assert!(deadline_log(passing).contains("no failures recorded"));
    }

    #[test]
    fn result_binds_selection_and_evidence_to_this_run() {
        let failed = Outcome::Finished {
            code: 100,
            junit: "<failure/>".into(),
            waits: "a wait".into(),
            summary: "1 slot".into(),
            stats: "1 0.2 57000000000\n".into(),
            elapsed_secs: 1,
            log: "a failure".into(),
        };
        let record = signed("rev", "run", "test(=x)", failed);
        let good = verify(record.clone(), "rev", "run").unwrap();
        assert_eq!(good["result"]["Finished"]["code"], 100);
        assert!(verify(record.clone(), "old", "run").is_none());
        assert!(verify(record.clone(), "rev", "old").is_none());
        for path in [
            "/filter",
            "/result/Finished/junit",
            "/result/Finished/waits",
            "/result/Finished/code",
            "/sha256",
        ] {
            let mut bad = record.clone();
            *bad.pointer_mut(path).unwrap() = json!("changed");
            assert!(verify(bad, "rev", "run").is_none());
        }
    }

    #[test]
    fn the_peer_deadline_escalates_in_its_own_group() {
        use std::os::unix::process::ExitStatusExt;
        const CHILD: &str = "LEO_CHECK_DEADLINE_TEST_CHILD";
        if std::env::var_os(CHILD).is_some() {
            leo_paths::host::install_signals();
            let short = Duration::from_millis(50);
            let _ = supervise_for(
                Path::new("."),
                &mut io::stdout(),
                short,
                Duration::from_millis(200),
                |_| {
                    while signal_pending() == 0 {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err((1, "routine chunk was stopped".into()))
                },
            );
            panic!("survived the hard deadline");
        }
        let d = tempfile::tempdir().unwrap();
        fs::write(d.path().join("log"), "PASS [ 0.1s] (1/3) leo-model first\nFAIL [ 0.2s] (2/3) leo-model bad::test\nassertion failed\n").unwrap();
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "routine::peer::tests::the_peer_deadline_escalates_in_its_own_group",
            ])
            .process_group(0)
            .env(CHILD, "1")
            .current_dir(d.path());
        let status = child.output().unwrap();
        assert_eq!(status.status.signal(), Some(libc::SIGKILL));
        let out = String::from_utf8(status.stdout).unwrap();
        let records = out
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .collect::<Vec<_>>();
        assert_eq!(records.len(), 2, "{out}");
        assert_eq!(records[0]["event"], "deadline");
        assert!(records[0]["why"].as_str().unwrap().contains("0.05 s"));
        assert_eq!(records[1]["event"], "deadline-log");
        let why = records[1]["why"].as_str().unwrap();
        assert!(
            why.contains("2 tests finished")
                && why.contains("failed: bad::test")
                && why.contains("assertion failed"),
            "{why}"
        );

        // Even a log that blocks on open cannot hold up the marker or hard kill.
        let log = d.path().join("log");
        fs::remove_file(&log).unwrap();
        assert!(Command::new("mkfifo").arg(&log).status().unwrap().success());
        let blocked = child.output().unwrap();
        assert_eq!(blocked.status.signal(), Some(libc::SIGKILL));
        let out = String::from_utf8(blocked.stdout).unwrap();
        assert!(out.contains("\"event\":\"deadline\""), "{out}");
    }

    #[test]
    fn a_descendant_in_another_session_keeps_the_chunk_live() {
        use std::io::Read;
        let d = tempfile::tempdir().unwrap();
        let hold = File::create_new(d.path().join(HOLD)).unwrap();
        hold.try_lock().unwrap();
        let mut cmd = Command::new("/usr/bin/perl");
        cmd.args([
            "-MPOSIX",
            "-e",
            r#"
            defined(my $child = fork) or die; exit if $child;
            alarm 3; POSIX::setsid() >= 0 or die;
            syswrite STDOUT, 'x'; sysread STDIN, my $buf, 1;
        "#,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());
        inherit(&mut cmd, &hold);
        let mut child = cmd.spawn().unwrap();
        drop(hold);
        let pipe = child.stdin.take().unwrap();
        assert!(child.wait().unwrap().success());
        child.stdout.take().unwrap().read_exact(&mut [0]).unwrap();
        assert!(descendants(d.path()).unwrap());
        drop(pipe);
        let start = std::time::Instant::now();
        while descendants(d.path()).unwrap() {
            assert!(start.elapsed() < Duration::from_secs(1));
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}
