//! `leoctl acquire` under a committed epoch as its command and its neighbours see it, one Mac, with the fixture of
//! `tests/lease.rs`. The leases are of host-b (the lock host, so no anchor) with the default timed mode, exclusive,
//! unless a test says otherwise.
//!
//! Covered: the lock host requirement of the commands that take leases; the command's exit code and the owner file;
//! `--duration` (expiry, a group that needs time to stop, the start of the count); a GPU test that holds the GPU lock
//! without a ticket, and a running check (`tools/timed-lock.pl`, what tools/check.sh runs its steps under), each
//! delaying the lease, counting against `--timeout` and leaving nothing behind on a timeout or a signal; and checks
//! started beside, inside and around a lease. Every wait is bounded; synchronization is by exit status, files the
//! commands write, the queue and lock probes.

mod common;

use common::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use leo_lock::{LeaseFd, Mode};

#[path = "common/lease_fx.rs"]
mod lease_fx;

use lease_fx::*;

/// A fixture with a committed epoch.
fn committed() -> Lx {
    let mut x = Lx::new();
    x.begin();
    x
}

/// `leoctl acquire --hosts host-b --timeout <timeout> --duration <duration> -- <cmd>`.
fn acquire_b(x: &Lx, timeout: &str, duration: &str, cmd: &[&str]) -> Command {
    let mut a = vec![
        "acquire",
        "--hosts",
        "host-b",
        "--timeout",
        timeout,
        "--duration",
        duration,
        "--",
    ];
    a.extend(cmd);
    x.cmd(&a)
}

fn gpu(x: &Lx) -> PathBuf {
    x.e.state().join("gpu.lock")
}

fn timed(x: &Lx) -> PathBuf {
    x.e.state().join(leo_lock::TIMED_LOCK_FILE)
}

/// Holds host-b's GPU lock as a GPU test does: a flock, no ticket.
fn gpu_test(x: &Lx) -> LeaseFd {
    LeaseFd::try_lock(&gpu(x), Mode::Exclusive)
        .unwrap()
        .expect("host-b's GPU free")
}

/// A check: `<cmd>` under tools/timed-lock.pl on host-b's timed lock, with no lease and no markers. Its output goes
/// nowhere unless a test sets it.
fn check(x: &Lx, cmd: &[&str]) -> Command {
    let mut c = x.plain("perl");
    c.arg(timed_lock_pl())
        .arg(timed(x))
        .args(cmd)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    c
}

fn timed_lock_pl() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/timed-lock.pl")
}

/// A running check that stays until the file `go` exists, and says so in `log` as it ends.
fn running_check(x: &Lx, go: &Path, log: &Path) -> Child {
    let started = x.e.t.join("check.started");
    let script = format!(
        "touch '{}'; {}; echo check-end >> '{}'",
        started.display(),
        wait_for(go),
        log.display()
    );
    let c = check(x, &["sh", "-c", &script]).spawn().unwrap();
    eventually("the check", || started.exists());
    c
}

/// Lets a [`running_check`] end, and waits for it.
fn end_check(mut c: Child, go: &Path) {
    fs::write(go, "").unwrap();
    assert_eq!(wait_child(&mut c, Duration::from_secs(10)), Some(0));
}

/// Waits until exactly one live request is queued.
fn wait_queued(x: &Lx) {
    eventually("the queued request", || {
        let q = x.adm().queue_snapshot().unwrap();
        q.iter().filter(|(_, _, live)| *live).count() == 1
    });
}

/// No ticket, live grant or owner file, and a new check does not wait (the timed lock and its gate are not held
/// exclusively).
fn assert_nothing_left(x: &Lx) {
    let q = x.adm().queue_snapshot().unwrap();
    assert!(q.is_empty(), "{} tickets left", q.len());
    assert!(!x.adm().grants_snapshot().unwrap().iter().any(|g| g.live));
    if let Ok(owners) = fs::read_dir(x.e.state().join("leases")) {
        assert_eq!(owners.count(), 0, "an owner file is left");
    }
    let mut c = check(x, &["true"]);
    c.stderr(Stdio::piped());
    let o = c.output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(o.stderr.is_empty(), "{}", text(&o));
}

/// [`assert_nothing_left`], and the GPU and timed locks free.
fn assert_released(x: &Lx) {
    assert_nothing_left(x);
    assert!(is_free(&gpu(x)), "the GPU lock is held");
    assert!(is_free(&timed(x)), "the timed lock is held");
}

/// The commands that take leases run on leo.toml's `lock_host` only, and change nothing elsewhere.
#[test]
fn scoped_commands_run_on_the_lock_host_only() {
    let mut x = committed();
    let toml = fs::read_to_string(x.e.config_path()).unwrap();
    let key = "lock_host = \"host-b\"\n";
    assert!(toml.contains(key));
    for (lock_host, want) in [
        (
            "lock_host = \"host-a\"\n",
            "on the lock host host-a (192.0.2.1) only: leo.toml lock_host (this host: ",
        ),
        ("", "lock_host is missing"),
    ] {
        fs::write(x.e.config_path(), toml.replace(key, lock_host)).unwrap();
        x.e.write_record();
        x.e.write_record_in(&x.a);
        let before = x.trees();
        for args in [
            &["acquire", "--timeout", "1", "--duration", "5", "--", "true"][..],
            &["serve"],
            &["hold"],
        ] {
            let o = run(x.cmd(args));
            assert_eq!(o.status.code(), Some(1), "{args:?}: {}", text(&o));
            assert!(text(&o).contains(want), "{args:?}: {}", text(&o));
            assert_eq!(x.trees(), before, "{args:?} changed the state");
        }
    }
    fs::write(x.e.config_path(), &toml).unwrap();
    x.e.write_record();
    x.e.write_record_in(&x.a);
    assert_released(&x);
    x.end();
}

#[test]
fn a_scoped_acquire_passes_the_commands_exit_code_and_ends_the_lease() {
    let mut x = committed();
    for (script, code) in [("exit 7", 7), ("kill -9 $$", 137)] {
        let o = run(acquire_b(&x, "5", "30", &["sh", "-c", script]));
        assert_eq!(o.status.code(), Some(code), "{script}: {}", text(&o));
        assert_released(&x);
    }
    // the command sees its lease's owner file, with the command line as the default purpose
    let script = format!("cat '{}'/*.json", x.e.state().join("leases").display());
    let o = run(acquire_b(&x, "5", "30", &["sh", "-c", &script]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let owner: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(owner["purpose"], format!("sh -c {script}"));
    assert_eq!(owner["hosts"], serde_json::json!(["host-b"]));
    assert_eq!(owner["duration_s"], 30);
    assert_released(&x);
    x.end();
}

#[test]
fn duration_expiry_ends_the_group_and_the_lease() {
    let mut x = committed();
    let t = Instant::now();
    let o = run(acquire_b(&x, "5", "1", &["sleep", "100"]));
    assert_eq!(o.status.code(), Some(124), "{}", text(&o));
    assert!(t.elapsed() < Duration::from_secs(8), "{:?}", t.elapsed());
    assert_released(&x);
    x.end();
}

#[test]
#[ignore = "check-long: uses the CLI and child process lifecycle with a timed wait"]
fn duration_expiry_waits_for_the_group_to_exit_after_sigterm_long() {
    let mut x = committed();
    let done = x.e.t.join("done");
    let script = format!(
        "(trap 'sleep 1; touch {}; exit 0' TERM; while :; do sleep 0.1; done) & wait",
        done.display()
    );
    let o = run(acquire_b(&x, "5", "1", &["sh", "-c", &script]));
    assert_eq!(o.status.code(), Some(124), "{}", text(&o));
    assert!(
        done.exists(),
        "the grandchild was killed before it finished"
    );
    assert_released(&x);
    x.end();
}

#[test]
#[ignore = "check-long: uses the CLI and child process lifecycle with a timed wait"]
fn the_owners_expiry_counts_from_the_grant_long() {
    let now = || {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64
    };
    let mut x = committed();
    let held = gpu_test(&x);
    let requested = now();
    let script = format!("cat '{}'/*.json", x.e.state().join("leases").display());
    let c = spawn(acquire_b(&x, "10", "100", &["sh", "-c", &script]));
    wait_queued(&x);
    sleep(Duration::from_millis(1500));
    let released = now();
    drop(held);
    let o = finish(c);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let owner: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    let since = owner["since"].as_i64().unwrap();
    assert!(released > requested && since >= released, "{owner}");
    assert_eq!(owner["expires"].as_i64().unwrap(), since + 100, "{owner}");
    x.end();
}

#[test]
fn a_legacy_gpu_test_delays_a_scoped_acquire_until_released() {
    let mut x = committed();
    let (started, go) = (x.e.t.join("started"), x.e.t.join("go"));
    let held = gpu_test(&x);
    let script = format!("touch '{}'; {}", started.display(), wait_for(&go));
    let c = spawn(acquire_b(&x, "20", "30", &["sh", "-c", &script]));
    wait_queued(&x);
    sleep(Duration::from_millis(500));
    assert!(
        !started.exists(),
        "the command ran while the GPU lock was held"
    );
    drop(held);
    eventually("the command", || started.exists());
    // the lease holds the GPU lock for as long as its command runs
    assert!(!is_free(&gpu(&x)));
    sleep(Duration::from_millis(200));
    assert!(!is_free(&gpu(&x)));
    fs::write(&go, "").unwrap();
    let o = finish(c);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_released(&x);
    x.end();
}

/// The markers that GPU tests and checks under a lease read: a lease of every host (the whole machine) sets both, one
/// of host-b alone only the timed lock's.
#[test]
fn a_scoped_acquire_marks_the_locks_its_command_runs_under() {
    let mut x = committed();
    let script = "printf '%s,%s' \"$LEO_TIMED_LOCK\" \"$LEO_GPU_LOCK\"";
    for (hosts, want) in [("all", "held,held"), ("host-b", "held,")] {
        let o = run(x.acquire(&["--hosts", hosts], &["sh", "-c", script]));
        assert_eq!(o.status.code(), Some(0), "{hosts}: {}", text(&o));
        assert_eq!(String::from_utf8_lossy(&o.stdout), want, "{hosts}");
    }
    x.end();
}

/// `--timeout 1` behind something that holds a lock of the lease: 75 after the timeout, the command never run,
/// nothing left.
fn times_out(x: &Lx) {
    let ran = x.e.t.join("ran");
    let t = Instant::now();
    let o = run(acquire_b(x, "1", "30", &["touch", ran.to_str().unwrap()]));
    let took = t.elapsed();
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(took >= Duration::from_secs(1), "{took:?}");
    assert!(took < Duration::from_secs(5), "{took:?}");
    assert!(text(&o).contains("timed out waiting for"), "{}", text(&o));
    assert!(!ran.exists());
    assert_nothing_left(x);
}

/// SIGTERM to an acquire that waits: 143, the command never run, nothing left.
fn is_stopped_while_waiting(x: &Lx) {
    let ran = x.e.t.join("ran");
    let c = spawn(acquire_b(x, "30", "30", &["touch", ran.to_str().unwrap()]));
    wait_queued(x);
    sleep(Duration::from_millis(300));
    signal(&c, libc::SIGTERM);
    let o = finish(c);
    assert_eq!(o.status.code(), Some(143), "{}", text(&o));
    assert!(!ran.exists());
    assert_nothing_left(x);
}

/// Runs `f` while a GPU test holds host-b's GPU lock.
fn behind_a_gpu_test(f: impl FnOnce(&Lx)) {
    let mut x = committed();
    let held = gpu_test(&x);
    f(&x);
    assert!(!is_free(&gpu(&x)), "the GPU test lost its lock");
    drop(held);
    assert_released(&x);
    x.end();
}

/// Runs `f` while a check runs.
fn behind_a_check(f: impl FnOnce(&Lx)) {
    let mut x = committed();
    let (go, log) = (x.e.t.join("go"), x.e.t.join("log"));
    let mut c = running_check(&x, &go, &log);
    f(&x);
    assert!(c.try_wait().unwrap().is_none(), "the check ended early");
    end_check(c, &go);
    assert_released(&x);
    x.end();
}

#[test]
fn a_gpu_wait_counts_against_the_timeout() {
    behind_a_gpu_test(times_out);
}

#[test]
fn a_check_wait_counts_against_the_timeout() {
    behind_a_check(times_out);
}

#[test]
fn a_signal_while_a_scoped_acquire_waits_for_the_gpu_leaves_nothing() {
    behind_a_gpu_test(is_stopped_while_waiting);
}

#[test]
fn a_signal_while_a_scoped_acquire_waits_for_a_check_leaves_nothing() {
    behind_a_check(is_stopped_while_waiting);
}

#[test]
fn a_running_check_delays_a_scoped_acquire_until_it_ends() {
    let mut x = committed();
    let (go, log) = (x.e.t.join("go"), x.e.t.join("log"));
    let running = running_check(&x, &go, &log);
    let script = format!("echo run >> '{}'", log.display());
    let c = spawn(acquire_b(&x, "20", "30", &["sh", "-c", &script]));
    wait_queued(&x);
    sleep(Duration::from_millis(500));
    assert!(!log.exists(), "the command ran beside a check");
    end_check(running, &go);
    let o = finish(c);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(fs::read_to_string(&log).unwrap(), "check-end\nrun\n");
    assert_released(&x);
    x.end();
}

#[test]
fn a_scoped_acquire_delays_a_new_check_until_it_ends() {
    let mut x = committed();
    let (go, log) = (x.e.t.join("go"), x.e.t.join("log"));
    let script = format!(
        "echo run-start >> '{log}'; {}; echo run-end >> '{log}'",
        wait_for(&go),
        log = log.display()
    );
    let c = spawn(acquire_b(&x, "20", "30", &["sh", "-c", &script]));
    let is_log = |want: &str| fs::read_to_string(&log).is_ok_and(|l| l == want);
    eventually("the command", || is_log("run-start\n"));
    let script = format!("echo check >> '{}'", log.display());
    let new = check(&x, &["sh", "-c", &script])
        .stderr(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    sleep(Duration::from_millis(500));
    assert!(is_log("run-start\n"), "the check ran beside the command");
    fs::write(&go, "").unwrap();
    let o = finish(c);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let o = finish(new);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(is_log("run-start\nrun-end\ncheck\n"));
    assert_released(&x);
    x.end();
}

/// A check inside a check inside a lease takes nothing and does not wait for the lease it runs under.
#[test]
fn a_nested_check_under_a_scoped_acquire_does_not_wait() {
    let mut x = committed();
    let (wrapper, lock) = (timed_lock_pl(), timed(&x));
    let (wrapper, lock) = (wrapper.to_str().unwrap(), lock.to_str().unwrap());
    let t = Instant::now();
    let o = run(acquire_b(
        &x,
        "5",
        "20",
        &["perl", wrapper, lock, "perl", wrapper, lock, "true"],
    ));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
    assert!(!text(&o).contains("waiting"), "{}", text(&o));
    assert_released(&x);
    x.end();
}

#[test]
fn a_check_cannot_queue_for_a_lease_even_if_its_child_drops_the_marker_or_descriptor() {
    let mut x = committed();
    let shared = LeaseFd::try_lock(&timed(&x), Mode::Shared)
        .unwrap()
        .unwrap();
    let before = x.trees();
    let mut inherited = acquire_b(&x, "1", "5", &["true"]);
    shared.inherit_into(&mut inherited, 102);
    let marked = |mut c: Command| {
        c.env("LEO_TIMED_LOCK", "held");
        c
    };
    for cmd in [
        inherited,
        marked(acquire_b(&x, "1", "5", &["true"])),
        marked(x.cmd(&[
            "acquire",
            "--any-host",
            "host-b",
            "--timed",
            "none",
            "--timeout",
            "61",
            "--duration",
            "5",
            "--",
            "true",
        ])),
        marked(x.cmd(&["hold"])),
        marked(x.cmd(&["serve"])),
    ] {
        let o = run(cmd);
        assert_eq!(o.status.code(), Some(1), "{}", text(&o));
        assert!(text(&o).contains("deadlock"), "{}", text(&o));
        assert_eq!(x.trees(), before, "refused before even making a queue");
    }
    drop(shared);
    assert_released(&x);
    x.end();
}

#[test]
fn a_short_untimed_chunk_and_a_stale_marker_do_not_prevent_admission() {
    let mut x = committed();
    let o = run(check(
        &x,
        &[
            leoctl(),
            "acquire",
            "--hosts",
            "host-b",
            "--timed",
            "none",
            "--timeout",
            "60",
            "--duration",
            "5",
            "--",
            "true",
        ],
    ));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    for mode in [None, Some(Mode::Exclusive)] {
        let _hold = mode.map(|m| LeaseFd::try_lock(&timed(&x), m).unwrap().unwrap());
        let mut cmd = x.cmd(&[
            "acquire",
            "--hosts",
            "host-b",
            "--timed",
            "none",
            "--timeout",
            "61",
            "--duration",
            "5",
            "--",
            "true",
        ]);
        cmd.env("LEO_TIMED_LOCK", "held");
        let o = run(cmd);
        assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    }
    assert_released(&x);
    x.end();
}

#[test]
fn status_and_a_waiting_acquire_name_a_checks_surviving_child() {
    let mut x = committed();
    let go = x.e.t.join("go");
    let pid = x.e.t.join("pid");
    let script = r#"
        defined(my $child = fork) or die $!;
        if ($child) { open(my $f, '>', $ARGV[0]) or die $!; print $f $child; exit }
        alarm 10; select(undef, undef, undef, 0.02) until -e $ARGV[1];
    "#;
    let mut starter = check(&x, &["perl", "-e", script]);
    let mut child = starter.arg(&pid).arg(&go).spawn().unwrap();
    assert_eq!(wait_child(&mut child, Duration::from_secs(2)), Some(0));
    let pid: u32 = fs::read_to_string(pid).unwrap().parse().unwrap();
    let log = x.e.t.join("wait");
    let mut request = acquire_b(&x, "4", "5", &["true"])
        .stderr(fs::File::create(&log).unwrap())
        .spawn()
        .unwrap();
    wait_queued(&x);
    let status = x.status();
    let holder = &status["timed_lock"]["may_hold"][0];
    assert_eq!(holder["pid"], pid, "{status}");
    let what = holder["what"].as_str().unwrap();
    assert!(
        what.contains("starter has ended") && what.contains("perl"),
        "{what}"
    );
    eventually("the holder in the wait message", || {
        fs::read_to_string(&log)
            .unwrap()
            .contains(&format!("the timed lock may be held by pid {pid},"))
    });
    assert!(
        fs::read_to_string(log)
            .unwrap()
            .contains("starter has ended")
    );
    assert!(request.try_wait().unwrap().is_none());
    fs::write(go, "").unwrap();
    assert_eq!(wait_child(&mut request, Duration::from_secs(2)), Some(0));
    assert_released(&x);
    x.end();
}
