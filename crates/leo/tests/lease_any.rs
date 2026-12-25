//! `leoctl acquire --any-host` end to end through the real CLI, one Mac, with the fixture of `tests/lease.rs`
//! (host-b, the lock host, in `$t`; host-a behind the fake ssh in `$t/a`, with its own anchor, lease directory and GPU
//! lock).
//!
//! Covered: the refusals (no epoch, an unknown name, a timed mode other than none); the first free candidate in order
//! of preference; host-b busy with a legacy GPU holder (a flock, no ticket), the lease placed on host-a where a real
//! `lease-exec` claims it and the command verifies a grant of exactly host-a; the order among scoped requests (an older
//! all-host request first, a younger single-host one after), with the installed-style `status` listing the waiting
//! request's ticket as both hosts; a remote candidate whose anchor refuses dropped with a line; and a timeout and a
//! stop while waiting leaving no ticket, anchor or held lock. Every wait is bounded; synchronization is by exit
//! status, files the commands write, the queue and lock probes.

mod common;

use common::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use leo_lock::{LeaseFd, Mode};

#[path = "common/lease_fx.rs"]
mod lease_fx;

use lease_fx::*;

/// A fixture with host-a's own leo.toml (`lease verify --host host-a` reads it there).
fn fixture() -> Lx {
    let x = Lx::new();
    let a_cfg = x.a.join(".config/leo/leo.toml");
    fs::create_dir_all(a_cfg.parent().unwrap()).unwrap();
    fs::copy(x.e.config_path(), &a_cfg).unwrap();
    x
}

/// `leoctl acquire --any-host <cands> --timed none --timeout <timeout> --duration 120 --purpose "focused test" --
/// <cmd>`.
fn any_host(x: &Lx, cands: &str, timeout: &str, cmd: &[&str]) -> Command {
    let mut a = vec![
        "acquire",
        "--any-host",
        cands,
        "--timed",
        "none",
        "--timeout",
        timeout,
        "--duration",
        "120",
        "--purpose",
        "focused test",
        "--",
    ];
    a.extend(cmd);
    x.cmd(&a)
}

/// `sh -c <script>`.
fn sh(script: &str) -> Vec<String> {
    vec!["sh".into(), "-c".into(), script.into()]
}

fn strs(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

/// The `lease` event of a `lease verify --json` written to `p`, once it is there.
fn lease_of(p: &Path) -> serde_json::Value {
    eventually(&p.display().to_string(), || {
        fs::read(p).is_ok_and(|b| b.ends_with(b"\n"))
    });
    events_of(&fs::read(p).unwrap()).remove(0)
}

/// A script that verifies its lease on host-b into `out`.
fn verify_b(out: &Path) -> String {
    format!(
        "{} --json lease verify --host host-b > '{}'",
        leoctl(),
        out.display()
    )
}

/// A script that asks its acquire for an offer of host-a's part (`offer`, a perl helper on the offer channel) and
/// runs `lease verify` on host-a under `lease-exec` there, into `out`, as a remote command runs over ssh.
fn verify_a(x: &Lx, out: &Path) -> String {
    let offer = x.e.t.join("offer.pl");
    write_script(
        &offer,
        "#!/usr/bin/perl\nopen(my $s, '+<&=', 103) or die \"fd 103: $!\";\n$s->autoflush(1);\n\
         print $s \"{\\\"host\\\":0,\\\"claim_ms\\\":30000}\\n\";\nmy $r = <$s> // die 'no reply';\n\
         $r =~ /\"capability\":(\\{[^}]*\\})/ or die \"refused: $r\";\nprint \"$1\\n\";\n",
    );
    format!(
        "cap=$(perl '{}') || exit 1\n{{ printf '%s\\n' \"$cap\"; sleep 1; }} | \
         env -u LEO_LEASE -u LEO_LEASE_OFFER HOME='{}' '{LEO}' lease-exec --host 0 -- \
         '{}' --json lease verify --host host-a > '{}'",
        offer.display(),
        x.a.display(),
        leoctl(),
        out.display()
    )
}

fn live_queue(x: &Lx) -> Vec<serde_json::Value> {
    x.status()["lease_queue"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|q| q["live"] == true)
        .cloned()
        .collect()
}

fn gpu_b(x: &Lx) -> PathBuf {
    x.e.state().join("gpu.lock")
}

fn gpu_a(x: &Lx) -> PathBuf {
    x.a_state().join("gpu.lock")
}

/// Nothing queued, and both GPUs and host-a's lease lock free.
fn assert_clean(x: &Lx) {
    eventually("no live ticket", || live_queue(x).is_empty());
    for p in [gpu_b(x), gpu_a(x), x.a_state().join("lease/lease.lock")] {
        eventually(&p.display().to_string(), || is_free(&p));
    }
}

#[test]
fn any_host_is_refused_without_an_epoch_and_for_bad_arguments() {
    let mut x = fixture();
    let o = run(any_host(&x, "host-b,host-a", "5", &["true"]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(
        text(&o).contains("leoctl epoch begin --frozen"),
        "{}",
        text(&o)
    );
    x.begin();
    // a timeout or duration past what the clock can hold is a usage error, not a panic
    let huge = u64::MAX.to_string();
    for flag in ["--timeout", "--duration"] {
        let mut c = vec!["acquire", "--any-host", "host-b", "--timed", "none"];
        c.extend(if flag == "--timeout" {
            ["--timeout", huge.as_str(), "--duration", "5"]
        } else {
            ["--timeout", "5", "--duration", huge.as_str()]
        });
        c.extend(["--", "true"]);
        let o = run(x.cmd(&c));
        assert_eq!(o.status.code(), Some(2), "{flag}: {}", text(&o));
        assert!(text(&o).contains("too large"), "{}", text(&o));
    }
    for cands in ["host-c", "host-b,host-b", ""] {
        let o = run(any_host(&x, cands, "5", &["true"]));
        assert_eq!(o.status.code(), Some(2), "{cands:?}: {}", text(&o));
    }
    let o = run(x.acquire(
        &["--any-host", "host-b,host-a", "--timed", "shared"],
        &["true"],
    ));
    assert_eq!(o.status.code(), Some(2), "{}", text(&o));
    assert!(text(&o).contains("--timed none"), "{}", text(&o));
    assert_clean(&x);
    x.end();
}

#[test]
#[ignore = "check-long: runs scoped CLI candidates or waiters against live host subprocesses"]
fn any_host_takes_the_first_free_host_and_host_a_when_host_b_is_busy_long() {
    let mut x = fixture();
    x.begin();
    // both free: host-b, the first candidate
    let out = x.e.t.join("b.json");
    let o = run(any_host(
        &x,
        "host-b,host-a",
        "30",
        &strs(&sh(&verify_b(&out))),
    ));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(
        text(&o).contains("granted: hosts host-b (one of host-b,host-a), timed none"),
        "{}",
        text(&o)
    );
    let v = lease_of(&out);
    assert_eq!(v["hosts"], serde_json::json!(["host-b"]));
    assert_eq!(v["timed"], "none");
    assert_clean(&x);
    // host-b busy with a legacy GPU test (a flock, no ticket): host-a, claimed there by lease-exec
    let legacy = LeaseFd::try_lock(&gpu_b(&x), Mode::Exclusive)
        .unwrap()
        .expect("host-b's GPU free");
    let out = x.e.t.join("a.json");
    let o = run(any_host(
        &x,
        "host-b,host-a",
        "30",
        &strs(&sh(&verify_a(&x, &out))),
    ));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(
        text(&o).contains("granted: hosts host-a (one of host-b,host-a), timed none"),
        "{}",
        text(&o)
    );
    let v = lease_of(&out);
    assert_eq!(v["hosts"], serde_json::json!(["host-a"]));
    assert_eq!(v["host"], "host-a");
    assert_eq!(v["timed"], "none");
    drop(legacy);
    assert_clean(&x);
    x.end();
}

#[test]
#[ignore = "check-long: two live holders and three queued CLI requests prove ordering across both hosts"]
fn an_any_host_request_keeps_its_place_among_scoped_requests_long() {
    let mut x = fixture();
    x.begin();
    let t = x.e.t.clone();
    let hold = |host: &str, go: &str| {
        let started = t.join(format!("{go}.started"));
        let script = format!("touch '{}'; {}", started.display(), wait_for(&t.join(go)));
        let c = spawn(x.acquire(&["--hosts", host, "--timed", "none"], &strs(&sh(&script))));
        eventually(go, || started.exists());
        c
    };
    let hold_b = hold("host-b", "go-b");
    let hold_a = hold("host-a", "go-a");
    // an older all-host request, then the any-host request, then a younger request for host-b
    let all_script = format!(
        "touch '{}'; {}",
        t.join("all.started").display(),
        wait_for(&t.join("go-all"))
    );
    let all = spawn(x.acquire(
        &["--hosts", "all", "--timed", "none"],
        &strs(&sh(&all_script)),
    ));
    eventually("the all-host ticket", || live_queue(&x).len() == 1);
    let any_out = t.join("any.json");
    let any_script = format!("{}; {}", verify_b(&any_out), wait_for(&t.join("go-any")));
    let any = spawn(any_host(&x, "host-b,host-a", "60", &strs(&sh(&any_script))));
    eventually("the any-host ticket", || live_queue(&x).len() == 2);
    // the installed reader sees the one ticket as both candidates
    let q = live_queue(&x);
    assert_eq!(
        q[1]["hosts"],
        serde_json::json!(["host-a", "host-b"]),
        "{q:?}"
    );
    assert_eq!(q[1]["timed"], "none");
    let single_started = t.join("single.started");
    let single = spawn(x.acquire(
        &["--hosts", "host-b", "--timed", "exclusive"],
        &["touch", &single_started.display().to_string()],
    ));
    eventually("the single ticket", || live_queue(&x).len() == 3);
    let q = live_queue(&x);
    let human = run(x.cmd(&["status"]));
    // host-b frees: nobody overtakes the older all-host request
    fs::write(t.join("go-b"), "").unwrap();
    assert_eq!(finish(hold_b).status.code(), Some(0));
    assert!(is_free(&gpu_b(&x)));
    assert_eq!(live_queue(&x).len(), 3);
    assert!(!any_out.exists() && !single_started.exists());
    // host-a frees: the all-host request runs, then the any-host one on host-b, then the single
    fs::write(t.join("go-a"), "").unwrap();
    assert_eq!(finish(hold_a).status.code(), Some(0));
    eventually("the all-host request", || t.join("all.started").exists());
    assert!(!any_out.exists() && !single_started.exists());
    fs::write(t.join("go-all"), "").unwrap();
    assert_eq!(finish(all).status.code(), Some(0));
    assert_eq!(lease_of(&any_out)["hosts"], serde_json::json!(["host-b"]));
    assert!(!single_started.exists(), "the younger single overtook");
    fs::write(t.join("go-any"), "").unwrap();
    let o = finish(any);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let o = finish(single);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(single_started.exists());
    assert_clean(&x);
    x.end();
    // The same waiting tickets, in order, in the human view. Check after reaping the children.
    assert_eq!(q[0]["hosts"], q[1]["hosts"]);
    assert_eq!(q[0]["timed"], "none");
    assert_eq!(q[2]["hosts"], serde_json::json!(["host-b"]));
    assert_eq!(q[2]["timed"], "exclusive");
    let status = text(&human);
    assert!(human.status.success(), "{status}");
    assert_eq!(
        status
            .lines()
            .filter(|l| l.starts_with("lease queue "))
            .collect::<Vec<_>>(),
        [
            format!(
                "lease queue {}: hosts host-a,host-b timed none",
                q[0]["seq"]
            ),
            format!(
                "lease queue {}: hosts host-a,host-b timed none",
                q[1]["seq"]
            ),
            format!("lease queue {}: hosts host-b timed exclusive", q[2]["seq"]),
        ],
        "{status}"
    );
}

#[test]
#[ignore = "check-long: runs scoped CLI candidates or waiters against live host subprocesses"]
fn a_failing_candidate_is_dropped_long() {
    let mut x = fixture();
    x.begin();
    // host-a's anchor cannot bind (its lease directory gone): dropped with a line, host-b granted
    let lease = x.a_state().join("lease");
    fs::rename(&lease, x.a_state().join("lease.away")).unwrap();
    let out = x.e.t.join("b.json");
    let o = run(any_host(
        &x,
        "host-a,host-b",
        "30",
        &strs(&sh(&verify_b(&out))),
    ));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(
        text(&o).contains("candidate host-a dropped"),
        "{}",
        text(&o)
    );
    assert_eq!(lease_of(&out)["hosts"], serde_json::json!(["host-b"]));
    // host-a alone: no candidate left, refused
    let o = run(any_host(&x, "host-a", "30", &["true"]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    fs::rename(x.a_state().join("lease.away"), &lease).unwrap();
    assert_clean(&x);
    x.end();
}

#[test]
#[ignore = "check-long: runs scoped CLI candidates or waiters against live host subprocesses"]
fn an_any_host_waiter_leaves_nothing_on_timeout_long() {
    any_host_waiter(false);
}

#[test]
#[ignore = "check-long: runs scoped CLI candidates or waiters against live host subprocesses"]
fn an_any_host_waiter_leaves_nothing_on_signal_long() {
    any_host_waiter(true);
}

fn any_host_waiter(interrupt: bool) {
    let mut x = fixture();
    x.begin();
    // both busy: a timeout names both and leaves nothing
    let legacy = LeaseFd::try_lock(&gpu_b(&x), Mode::Exclusive)
        .unwrap()
        .expect("host-b's GPU free");
    let go = x.e.t.join("go-a");
    let started = x.e.t.join("a.started");
    let hold_a = spawn(x.acquire(
        &["--hosts", "host-a", "--timed", "none"],
        &strs(&sh(&format!(
            "touch '{}'; {}",
            started.display(),
            wait_for(&go)
        ))),
    ));
    eventually("host-a held", || started.exists());
    if !interrupt {
        let o = run(any_host(&x, "host-b,host-a", "1", &["true"]));
        assert_eq!(o.status.code(), Some(75), "{}", text(&o));
        assert!(text(&o).contains("host 1: gpu 1"), "{}", text(&o));
        eventually("no live ticket", || live_queue(&x).is_empty());
    } else {
        // a stop while waiting: exit 143, its ticket and anchor gone, the holders undisturbed
        x.clear_pids();
        let waiter = spawn(any_host(&x, "host-b,host-a", "60", &["true"]));
        eventually("the waiter's ticket", || live_queue(&x).len() == 1);
        let anchor = x.ssh_pid("lease-anchor");
        signal(&waiter, libc::SIGTERM);
        let o = finish(waiter);
        assert_eq!(o.status.code(), Some(143), "{}", text(&o));
        eventually("no live ticket", || live_queue(&x).is_empty());
        // SAFETY: signal 0 only probes whether the anchor session this test's waiter started still exists.
        eventually("the waiter's anchor ended", || unsafe {
            libc::kill(anchor, 0) != 0
        });
        assert!(!is_free(&gpu_a(&x)) && !is_free(&gpu_b(&x)));
    }
    fs::write(&go, "").unwrap();
    assert_eq!(finish(hold_a).status.code(), Some(0));
    drop(legacy);
    assert_clean(&x);
    x.end();
}
