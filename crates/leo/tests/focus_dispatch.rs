//! `leo-check test` (tools/gpu-test.sh: one focused GPU test target through the lease admission) end to end through
//! the real CLI, one Mac: the lease harness (`tests/common`, `lease_fx`): host-b (the lock host) in `$t`, host-a in
//! `$t/a` behind the fake ssh, a committed epoch begun through the library where a case needs one.
//!
//! As in `check_dispatch.rs`, a stub `cargo` first on PATH builds and lists a fake workspace's one test target, a copy
//! of this very test executable. Its `fixture_*` and `memory_*` tests act (fail, verify the lease, sleep, check memory)
//! as `<LEO_SOURCE_ROOT>/check-fixture.json` says, on the host it names, and do nothing otherwise.
//!
//! Exercises preparation under the timed lock, verified workspace capture, peer-first placement, pins, queue
//! order, memory changes, cache pruning and read-only eligibility, as well as pass-through, coverage, refusal,
//! interrupt and transport loss. Every wait is bounded.

mod common;

use common::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

#[path = "common/lease_fx.rs"]
mod lease_fx;

use lease_fx::*;

const CHECK: &str = env!("CARGO_BIN_EXE_leo-check");
const AVAILABLE: &str = "80000000000";
const INPUT: &[u8] = b"\xff\0untracked\n";
const AUDIT_MARKER: &str = "focused-workspace-audit-marker:xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx";

// ------------------------------------------------------------------------------------------------ the fixture role

fn fixture_spec() -> Option<serde_json::Value> {
    let root = std::env::var_os("LEO_SOURCE_ROOT")?;
    let text = fs::read_to_string(Path::new(&root).join("check-fixture.json")).ok()?;
    serde_json::from_str(&text).ok()
}

fn in_fixture() -> bool {
    fixture_spec().is_some()
}

fn home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap())
}

/// "a" on host-a (home `$t/a`), else "b".
fn this_host() -> &'static str {
    if home().ends_with("a") { "a" } else { "b" }
}

/// Whether the spec asks for `action` on this host ("a", "b" or "any").
fn hit(action: &str) -> bool {
    fixture_spec().is_some_and(|s| {
        s[action]
            .as_str()
            .is_some_and(|h| h == "any" || h == this_host())
    })
}

#[test]
fn fixture_ok_1() {
    if hit("read") {
        let root = PathBuf::from(std::env::var_os("LEO_SOURCE_ROOT").unwrap());
        assert_eq!(fs::read(root.join("new-input.bin")).unwrap(), INPUT);
        fs::File::create_new(home().join("read-input")).unwrap();
    }
}

#[test]
fn fixture_ok_2() {}

#[test]
fn fixture_fail() {
    assert!(!hit("fail"), "a fixture failure on purpose");
}

#[test]
fn fixture_sleep() {
    if hit("sleep") {
        fs::write(home().join(format!("sleeping-{}", std::process::id())), "").unwrap();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(60) {
            sleep(Duration::from_millis(100));
        }
    }
}

#[test]
fn fixture_verify() {
    if hit("verify") {
        let root = std::env::var("LEO_SOURCE_ROOT").unwrap();
        let leo = fs::read_to_string(Path::new(&root).join("leo-path")).unwrap();
        let host = format!("host-{}", this_host());
        let o = Command::new(leo.trim())
            .args(["ctl", "--json", "lease", "verify", "--host", &host])
            .output()
            .unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        fs::write(
            home().join(format!("verify-{}.json", std::process::id())),
            &o.stdout,
        )
        .unwrap();
    }
}

/// Exercise real serial admission, never MLX. Each stage must run just once in this fixture's home.
fn memory_turn(stage: &str) -> leo_lock::test_gpu::TestTurn {
    assert!(std::env::var_os("LEO_LEASE").is_some());
    assert_eq!(
        leo_lock::gpu_lock_path(),
        home().join(".local/state/leo/gpu.lock")
    );
    assert_eq!(
        std::env::var(leo_lock::test_gpu::AVAILABLE_ENV).unwrap(),
        if hit("drop") {
            "46000000000"
        } else {
            AVAILABLE
        }
    );
    let turn = leo_lock::test_gpu::gpu_test_lock(0);
    fs::File::create_new(home().join(stage)).unwrap();
    turn
}

#[test]
fn memory_1_before() {
    if hit("memory") {
        let _turn = memory_turn("before");
    }
}

#[test]
fn memory_2_load() {
    if hit("memory") {
        let _turn = memory_turn("loading");
        assert!(home().join("before").exists());
        if hit("pause") {
            eventually("a waiter behind the grant", || home().join("go").exists());
        }
        // The falling-memory case sampled 68 GB at preflight and has only 46 GB at launch.
        leo_lock::test_gpu::require_memory(if hit("drop") {
            23_000_000_000
        } else {
            60_000_000_000
        });
        panic!("fixture load should have been refused");
    }
}

#[test]
fn memory_3_after() {
    if hit("memory") {
        let _turn = memory_turn("after");
        assert!(home().join("loading").exists());
        assert!(!hit("fail"), "a fixture failure on purpose");
    }
}

/// The model fixtures' cache of this host.
fn fixture_cache() -> PathBuf {
    home().join(".cache/leo/test-fixtures")
}

#[test]
fn cache_1_first() {
    if hit("cache") {
        assert!(!fixture_cache().exists());
    }
}

/// The last process of its run leaves cached fixtures behind (two files on host-b, one on host-a), then ends as asked.
#[test]
fn cache_2_last() {
    if hit("cache") {
        let _turn = leo_lock::test_gpu::gpu_test_lock(0);
        let dir = fixture_cache().join("reduced");
        fs::create_dir_all(&dir).unwrap();
        for n in 0..if this_host() == "a" { 1 } else { 2 } {
            fs::write(dir.join(format!("{n:064x}")), [1; 16384]).unwrap();
        }
        if hit("broken") {
            fs::write(fixture_cache().join("draft"), "not a directory").unwrap();
        }
        assert!(!hit("fail"), "a fixture failure on purpose");
        if hit("refuse") {
            leo_lock::test_gpu::require_memory(60_000_000_000);
        }
    }
}
// ------------------------------------------------------------------------------------------------ the harness

/// The stub cargo: logs its arguments, prints the artifacts for `--no-run`, lists through the runner (as cargo runs
/// `leo-check capture`) for `-- --list`, and otherwise stands for `cargo test` run unchanged.
const FAKE_CARGO: &str = r#"#!/bin/bash
printf '%s\n' "$*" >> "$FAKE_CARGO_LOG"
case " $* " in
  *" --no-run "*)
    if [ -f "$FAKE_WS/target/replacement" ]; then mv "$FAKE_WS/target/replacement" "$FAKE_WS/target/leo-check" || exit 1; fi
    cat "$FAKE_ARTIFACTS"; exit 0;;
  *" -- --list "*)
    r=$CARGO_TARGET_AARCH64_APPLE_DARWIN_RUNNER
    while IFS=$'\t' read -r exe dir; do
      ( cd "$dir" && env -u LEO_TEST_EXE CARGO_MANIFEST_DIR="$dir" CARGO_MANIFEST_PATH="$dir/Cargo.toml" CARGO_PKG_NAME=fx \
          LEO_SOURCE_ROOT="$FAKE_WS" $r "$exe" --list ) || exit 101
    done < "$FAKE_BINS"
    exit 0;;
  *) echo "fake cargo: unchanged"; exit "${FAKE_CARGO_EXIT:-0}";;
esac
"#;

const FAKE_RUSTC: &str = "#!/bin/sh\necho 'rustc 1.0.0'\necho 'host: aarch64-apple-darwin'\n";

/// The ssh every command finds first: logs its arguments, then runs the harness's fake ssh, a `lease-exec` session
/// through [`SSH_CLIENT`].
const SSH_WRAPPER: &str = r#"#!/bin/bash
{ printf '%s' "$*" | tr '\n' ' '; echo; } >> "$FAKE_SSH_ARGV"
if [ -n "$FAKE_PEER_BYTES" ]; then export LEO_TEST_MEM_AVAILABLE_BYTES="$FAKE_PEER_BYTES"; fi
case "$*" in
  *remote*inventory*)
    if [ -f "$HOME/edit-input" ]; then printf 'changed' > "$FAKE_WS/crates/fx/new-input.bin"; fi
    if [ -f "$HOME/edit-other" ]; then cp "$HOME/edit-other" "$FAKE_WS/new-input.bin"; fi;;
  *remote*prepare*)
    if [ -f "$HOME/pause-prepare" ]; then
      touch "$HOME/preparing"
      i=0; until [ -f "$HOME/publish" ]; do sleep 0.05; i=$((i+1)); [ $i -lt 600 ] || exit 9; done
    fi;;
  *" lease-exec "*)
    if [ -f "$FAKE_REMOTE_HOME/at-launch" ]; then
      export LEO_TEST_MEM_AVAILABLE_BYTES=$(cat "$FAKE_REMOTE_HOME/at-launch")
    fi
    exec perl "$(dirname "$0")/ssh-client.pl" "$FAKE_SSH_REAL" "$@";;
esac
exec "$FAKE_SSH_REAL" "$@"
"#;

/// The client side of a fake `lease-exec` session, as over a link (as in `check_dispatch.rs`): the fake ssh (the
/// relay) runs as its child with its output through this process, which ends as the session does, so once the session
/// died by a signal nothing more arrives from its remote command.
const SSH_CLIENT: &str = r##"#!/usr/bin/perl
use strict;
use warnings;
use POSIX ':sys_wait_h';
pipe(my $r, my $w) or die "pipe: $!";
my $pid = fork() // die "fork: $!";
if (!$pid) {
    close $r;
    open(STDOUT, '>&', $w) or die "dup: $!";
    close $w;
    exec(@ARGV) or exit 127;
}
close $w;
my ($status, $rin) = (undef, '');
vec($rin, fileno($r), 1) = 1;
while (1) {
    if (!defined $status && waitpid($pid, WNOHANG) == $pid) {
        $status = $?;
        last if $status & 127;
    }
    next unless select(my $rout = $rin, undef, undef, 0.1) > 0;
    my $got = sysread($r, my $buf, 65536);
    last unless $got;
    if (!defined $status && waitpid($pid, WNOHANG) == $pid) {
        $status = $?;
        last if $status & 127;
    }
    syswrite(STDOUT, $buf) // last;
}
if (!defined $status) {
    waitpid($pid, 0);
    $status = $?;
}
if ($status & 127) {
    kill($status & 127, $$);
    sleep 1;
}
exit($status >> 8);
"##;

fn sha_hex(b: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(b))
}

/// One case's world: the lease fixture and a fake workspace whose one test target (`fx`'s library) is this executable.
struct Fx {
    x: Lx,
    ws: PathBuf,
    cbin: PathBuf,
}

impl Fx {
    fn new(spec: serde_json::Value, epoch: bool) -> Fx {
        let mut x = Lx::new();
        let a_cfg = x.a.join(".config/leo/leo.toml");
        fs::create_dir_all(a_cfg.parent().unwrap()).unwrap();
        fs::copy(x.e.config_path(), &a_cfg).unwrap();
        if epoch {
            x.begin();
        }
        let t = x.e.t.clone();
        let ws = t.join("ws");
        fs::create_dir_all(ws.join("crates/fx/src")).unwrap();
        fs::create_dir_all(ws.join("tests")).unwrap();
        let git = |args: &[&str]| {
            assert!(
                Command::new("git")
                    .args(args)
                    .current_dir(&ws)
                    .status()
                    .unwrap()
                    .success()
            )
        };
        git(&["init", "-q"]);
        fs::write(ws.join("check-fixture.json"), spec.to_string()).unwrap();
        fs::write(ws.join("leo-path"), LEO).unwrap();
        fs::write(ws.join(".gitignore"), "target/\n").unwrap();
        fs::write(
            ws.join("crates/fx/Cargo.toml"),
            "[package]\nname = \"fx\"\n",
        )
        .unwrap();
        fs::write(ws.join("crates/fx/src/lib.rs"), "pub fn f() {}\n").unwrap();
        // the fixtures: one bundle and every TEST_FIXTURES dir, small
        let data = x.e.data();
        let manifest = format!("{}  ref.bin\n", sha_hex(b"ref"));
        let bundle = sha_hex(manifest.as_bytes());
        let bdir = data.join("primer").join(&bundle);
        fs::create_dir_all(&bdir).unwrap();
        fs::write(bdir.join("ref.bin"), "ref").unwrap();
        fs::write(bdir.join("MANIFEST.sha256"), manifest).unwrap();
        fs::write(
            ws.join("tests/refs.lock"),
            format!("# bundles\nprimer {bundle}\n"),
        )
        .unwrap();
        for rel in leo_paths::TEST_FIXTURES {
            fs::create_dir_all(data.join(rel).join("sub")).unwrap();
            fs::write(data.join(rel).join("sub/w.bin"), rel.as_bytes()).unwrap();
        }
        let meta = data.join("models/flash-1017");
        for name in ["config.json", "provenance.json", "tokenizer.json"] {
            fs::write(meta.join(name), "{}").unwrap();
        }
        git(&["add", "-A"]);
        // the one test target: a copy of this executable
        let dir = ws.join("target/debug/deps");
        fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("fx-0");
        let me = std::env::current_exe().unwrap();
        if fs::hard_link(&me, &exe).is_err() {
            fs::copy(&me, &exe).unwrap();
        }
        let art = serde_json::json!({
            "reason": "compiler-artifact",
            "package_id": format!("path+file://{}#0.1.0", ws.join("crates/fx").display()),
            "target": {"kind": ["lib"], "name": "fx"},
            "profile": {"test": true},
            "executable": exe,
        });
        fs::write(t.join("artifacts.json"), format!("{art}\n")).unwrap();
        fs::write(
            t.join("bins.tsv"),
            format!("{}\t{}\n", exe.display(), ws.join("crates/fx").display()),
        )
        .unwrap();
        let cbin = t.join("cbin");
        fs::create_dir_all(&cbin).unwrap();
        write_script(&cbin.join("cargo"), FAKE_CARGO);
        write_script(&cbin.join("rustc"), FAKE_RUSTC);
        write_script(&cbin.join("ssh"), SSH_WRAPPER);
        write_script(&cbin.join("ssh-client.pl"), SSH_CLIENT);
        Fx { x, ws, cbin }
    }

    /// `program` on host-b with this world's environment, in the workspace.
    fn with_env(&self, program: &str) -> Command {
        let mut c = self.x.plain(program);
        let t = &self.x.e.t;
        c.env(
            "PATH",
            format!(
                "{}:{}:{}:{SYS_PATH}",
                self.cbin.display(),
                t.join("fakebin").display(),
                t.join("bin").display()
            ),
        )
        .env("FAKE_WS", &self.ws)
        .env("FAKE_ARTIFACTS", t.join("artifacts.json"))
        .env("FAKE_BINS", t.join("bins.tsv"))
        .env("FAKE_CARGO_LOG", t.join("cargo.log"))
        .env("LEO_TEST_MEM_AVAILABLE_BYTES", "200000000000")
        .env_remove("FAKE_PEER_BYTES")
        .env("FAKE_SSH_ARGV", t.join("ssh-argv.log"))
        .env("FAKE_SSH_REAL", t.join("fakebin/ssh"))
        .env_remove("FAKE_CARGO_EXIT")
        .current_dir(&self.ws);
        for v in XDG {
            c.env_remove(v);
        }
        c
    }

    /// `leo-check test <args>` on host-b.
    fn test(&self, args: &[&str]) -> Command {
        let mut c = self.with_env(CHECK);
        c.arg("test").args(args);
        c
    }

    /// Independent preflight samples (decimal GB). The peer can change again when lease-exec starts.
    fn sampled(&self, a: u64, b: u64, filter: &str) -> Command {
        let mut cmd = self.test(&["--timeout", "30", "-p", "fx", "--lib", filter]);
        cmd.env("FAKE_PEER_BYTES", (a * 1_000_000_000).to_string())
            .env(
                leo_lock::test_gpu::AVAILABLE_ENV,
                (b * 1_000_000_000).to_string(),
            );
        cmd
    }

    fn seed(&self) {
        let mut c = self.with_env(CHECK);
        c.args(["seed-fixtures", "--host", "host-a"]);
        let o = run(c);
        assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    }

    fn cargo_log(&self) -> String {
        fs::read_to_string(self.x.e.t.join("cargo.log")).unwrap_or_default()
    }

    /// The one run's work dir.
    fn work(&self) -> PathBuf {
        let mut v: Vec<PathBuf> = fs::read_dir(self.ws.join("target/gpu-test"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(v.len(), 1, "{v:?}");
        v.remove(0)
    }

    /// (host, name, outcome) of the run's results.
    fn results(&self) -> Vec<(String, String, String)> {
        let v: serde_json::Value =
            serde_json::from_slice(&fs::read(self.work().join("gpu-results.json")).unwrap())
                .unwrap();
        let s = |x: &serde_json::Value| x.as_str().unwrap().to_string();
        let mut r: Vec<_> = v
            .as_array()
            .unwrap()
            .iter()
            .map(|e| (s(&e["host"]), s(&e["name"]), s(&e["outcome"])))
            .collect();
        r.sort();
        r
    }

    /// The `lease` events the fixture's verify wrote in `home`.
    fn verified(&self, home: &Path) -> Vec<serde_json::Value> {
        let mut v = Vec::new();
        for e in fs::read_dir(home).unwrap() {
            let p = e.unwrap().path();
            if p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("verify-")
            {
                v.push(events_of(&fs::read(&p).unwrap()).remove(0));
            }
        }
        v
    }

    /// The `lease-exec` sessions leo-check ran over ssh.
    fn lease_execs(&self) -> usize {
        fs::read_to_string(self.x.e.t.join("ssh-argv.log"))
            .unwrap_or_default()
            .lines()
            .filter(|l| l.contains(" lease-exec ") && l.contains("leo/check"))
            .count()
    }

    fn live_queue(&self) -> Vec<serde_json::Value> {
        self.x.status()["lease_queue"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|q| q["live"] == true)
            .cloned()
            .collect()
    }

    /// Nothing queued or held: no live ticket or lease, both GPU locks and host-a's lease lock free.
    fn nothing_left(&self) {
        eventually("no live ticket", || self.live_queue().is_empty());
        eventually("no live lease", || {
            self.x.status()["leases"]
                .as_array()
                .is_some_and(|l| l.iter().all(|g| g["live"] != true))
        });
        for p in [
            self.x.e.state().join("timed.lock"),
            self.x.e.state().join("timed.lock.gate"),
            self.x.e.state().join("check-stage.lock"),
            self.x.e.state().join("gpu.lock"),
            self.x.a_state().join("gpu.lock"),
            self.x.e.state().join("gpu.lock.run"),
            self.x.a_state().join("gpu.lock.run"),
            self.x.a_state().join("lease/lease.lock"),
        ] {
            if p.exists() {
                eventually(&p.display().to_string(), || is_free(&p));
            }
        }
    }
}

/// Holds host-b's GPU lock as a legacy holder would (a plain flock, no ticket) while it lives.
fn hold_gpu_b(fx: &Fx) -> leo_lock::LeaseFd {
    let p = fx.x.e.state().join("gpu.lock");
    leo_lock::LeaseFd::try_lock(&p, leo_lock::Mode::Exclusive)
        .unwrap()
        .expect("host-b's GPU lock is free")
}

fn memory_run(fx: &Fx, host: &str) -> Command {
    pinned_run(fx, host, "memory_")
}

fn pinned_run(fx: &Fx, host: &str, filter: &str) -> Command {
    let mut c = fx.test(&[
        "--host",
        host,
        "-p",
        "fx",
        "--lib",
        filter,
        "--",
        "--test-threads=1",
    ]);
    // Bound a regression, but leave enough time to distinguish a handoff from the old timeout.
    c.env(leo_lock::test_gpu::AVAILABLE_ENV, AVAILABLE)
        .env(leo_lock::test_gpu::TIMEOUT_ENV, "15");
    c
}

fn check_memory_results(fx: &Fx, o: &std::process::Output, host: &str, after: &str) {
    let err = err_of(o);
    assert!(err.contains("1 not run (insufficient memory)"), "{err}");
    assert!(
        err.contains("not run (insufficient memory): fx/lib/fx memory_2_load"),
        "{err}"
    );
    let (available, needed) = if fx.x.a.join("at-launch").exists() {
        ("46.0 GB", "47.0 GB")
    } else {
        ("80.0 GB", "84.0 GB")
    };
    assert!(err.contains(available) && err.contains(needed), "{err}");
    assert_eq!(
        fx.results(),
        [
            (host.into(), "memory_1_before".into(), "ok".into()),
            (host.into(), "memory_2_load".into(), "refused".into()),
            (host.into(), "memory_3_after".into(), after.into()),
        ]
    );
    fx.nothing_left();
}

fn err_of(o: &std::process::Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

// ------------------------------------------------------------------------------------------------ the cases

/// The lines about the cached fixtures in a run's output.
fn given_back(output: &str) -> Vec<&str> {
    output
        .lines()
        .filter(|l| l.contains("GPU test fixtures:"))
        .collect()
}

#[test]
#[ignore = "check-long: ends focused runs on both hosts in every way that leaves results"]
fn every_end_gives_the_fixtures_back_once_on_the_host_that_ran_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({}), true);
    fx.seed();
    let homes = [fx.x.e.t.clone(), fx.x.a.clone()];
    for (host, files) in [("host-b", 2), ("host-a", 1)] {
        for (end, code, outcome) in [
            ("pass", 0, "ok"),
            ("fail", 101, "failed"),
            ("refuse", 75, "refused"),
            ("broken", 0, "ok"),
        ] {
            fs::write(
                fx.ws.join("check-fixture.json"),
                serde_json::json!({"cache": "any", end: "any"}).to_string(),
            )
            .unwrap();
            for home in &homes {
                let _ = fs::remove_dir_all(home.join(".cache/leo/test-fixtures"));
            }
            let _ = fs::remove_dir_all(fx.ws.join("target/gpu-test"));
            let o = run(pinned_run(&fx, host, "cache_"));
            let all = text(&o);
            assert_eq!(o.status.code(), Some(code), "{host} {end}: {all}");
            assert_eq!(
                fx.results(),
                [
                    (host.into(), "cache_1_first".into(), "ok".into()),
                    (host.into(), "cache_2_last".into(), outcome.into()),
                ],
                "{end}"
            );
            // Once, not after each process. The files are the last process's own, on its host; the runner says it only
            // when it has proved that it holds that host's GPU lock.
            let err = err_of(&o);
            let lines = given_back(&err);
            assert_eq!(lines.len(), 1, "{host} {end}: {all}");
            assert!(
                lines[0].contains(&format!("gave back {files} files (")),
                "{host} {end}: {}",
                lines[0]
            );
            assert_eq!(
                lines[0].contains("; incomplete: "),
                end == "broken",
                "{host} {end}: {}",
                lines[0]
            );
            fx.nothing_left();
        }
    }
    // a run that is stopped gives nothing back
    fs::write(
        fx.ws.join("check-fixture.json"),
        serde_json::json!({"sleep": "b"}).to_string(),
    )
    .unwrap();
    let mut child = spawn(pinned_run(&fx, "host-b", "fixture_sleep"));
    let sleeping = || {
        fs::read_dir(&fx.x.e.t).unwrap().any(|e| {
            let name = e.unwrap().file_name();
            name.to_string_lossy().starts_with("sleeping-")
        })
    };
    eventually("the test on host-b to sleep", || {
        sleeping() || child.try_wait().unwrap().is_some()
    });
    signal(&child, libc::SIGINT);
    let o = finish(child);
    assert_eq!(o.status.code(), Some(130), "{}", text(&o));
    assert!(given_back(&err_of(&o)).is_empty(), "{}", text(&o));
    fx.nothing_left();
}

#[test]
#[ignore = "check-long: coordinates a focused memory refusal with a queued acquire"]
fn a_refusal_releases_the_grant_to_the_waiter_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({"memory": "b", "pause": "b"}), true);
    let t = &fx.x.e.t;
    let mut focused = spawn(memory_run(&fx, "host-b"));
    eventually("fixture load under the grant", || {
        t.join("loading").exists() || focused.try_wait().unwrap().is_some()
    });
    if !t.join("loading").exists() {
        panic!("{}", text(&finish(focused)));
    }
    assert!(!is_free(&fx.x.e.state().join("gpu.lock.run")));
    let granted = t.join("granted");
    let waiter = spawn(fx.x.acquire(
        &["--hosts", "host-b", "--timed", "none"],
        &["touch", granted.to_str().unwrap()],
    ));
    eventually("the conflicting ticket", || fx.live_queue().len() == 1);
    assert!(!granted.exists());
    let start = Instant::now();
    fs::write(t.join("go"), "").unwrap();
    let next = finish(waiter);
    let elapsed = start.elapsed();
    let o = finish(focused);
    assert!(next.status.success() && granted.exists(), "{}", text(&next));
    assert!(
        elapsed < Duration::from_secs(8),
        "handoff took {elapsed:?}: {}",
        text(&o)
    );
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    check_memory_results(&fx, &o, "host-b", "ok");
}

#[test]
#[ignore = "check-long: exercises mixed focused results through a remote lease"]
fn a_remote_refusal_does_not_hide_a_later_failure_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({"memory": "a", "fail": "a"}), true);
    fx.seed();
    let o = run(memory_run(&fx, "host-a"));
    assert_eq!(o.status.code(), Some(101), "{}", text(&o));
    assert!(
        err_of(&o).contains("a fixture failure on purpose"),
        "{}",
        text(&o)
    );
    assert_eq!(fx.lease_execs(), 1);
    check_memory_results(&fx, &o, "host-a", "failed");
}

#[test]
#[ignore = "check-long: builds and dispatches a real Cargo test through the focused lease wrapper"]
fn without_an_epoch_cargo_runs_unchanged_after_one_line_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({}), false);
    let args = ["-p", "fx", "--lib", "fixture_ok", "--", "--exact"];
    let o = run(fx.test(&args));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(
        err_of(&o).starts_with("gpu-test: running here without admission: no lease epoch"),
        "{}",
        text(&o)
    );
    assert_eq!(fx.cargo_log(), "test -p fx --lib fixture_ok -- --exact\n");
    assert_eq!(
        String::from_utf8_lossy(&o.stdout),
        "fake cargo: unchanged\n"
    );
    // nor does the runner touch the cached fixtures: it holds no GPU lock here
    assert!(given_back(&err_of(&o)).is_empty(), "{}", text(&o));
    // its exit code passes through
    let mut c = fx.test(&args);
    c.env("FAKE_CARGO_EXIT", "101");
    assert_eq!(run(c).status.code(), Some(101));
    // a request pinned to another host is not run here
    fs::remove_file(fx.x.e.t.join("cargo.log")).unwrap();
    let o = run(fx.test(&["--host", "host-a", "-p", "fx", "--lib"]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(
        err_of(&o).contains("gpu-test: not run: --host host-a"),
        "{}",
        text(&o)
    );
    assert_eq!(fx.cargo_log(), "");
    let o = run(fx.test(&["--eligibility", fx.ws.to_str().unwrap()]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(
        err_of(&o).contains("eligibility unavailable: no new admission"),
        "{}",
        text(&o)
    );
    // usage errors run nothing
    for bad in [
        &["-p", "fx"][..],
        &["-p", "fx", "--lib", "--", "--ignored"],
        &[
            "-p",
            "fx",
            "--lib",
            "--",
            "--ignored",
            "--exact",
            "fixture_ok_1",
        ],
        &["-p", "fx", "--lib", "--release"],
    ] {
        let o = run(fx.test(bad));
        assert_eq!(o.status.code(), Some(2), "{bad:?}: {}", text(&o));
        if bad.contains(&"--ignored") {
            assert!(err_of(&o).contains("ignored tests require"), "{}", text(&o));
        }
    }
    assert_eq!(fx.cargo_log(), "");
}

#[test]
#[ignore = "check-long: checks cold peer preflight during a pinned focused run"]
fn a_local_pin_never_bootstraps_the_peer_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({}), true);
    let before = snapshot(&a_root(&fx));
    let o = run(fx.test(&["--host", "host-b", "-p", "fx", "--lib", "fixture_ok_1"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let err = err_of(&o);
    assert!(err.contains("placed on host-b"), "{err}");
    assert_eq!(
        before,
        snapshot(&a_root(&fx)),
        "local pin wrote to the peer"
    );
    assert!(
        err.contains("inventory is unknown: no verified leo-check"),
        "{err}"
    );
    assert!(!err.contains("also eligible"), "{err}");
    fx.nothing_left();
}

#[test]
#[ignore = "check-long: builds and dispatches a real Cargo test through the focused lease wrapper"]
fn pinned_to_host_b_it_runs_here_under_a_grant_of_host_b_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({"verify": "any"}), true);
    fx.seed();
    let before = snapshot(&a_root(&fx));
    let o = run(fx.test(&[
        "--host",
        "host-b",
        "--timeout",
        "20",
        "-p",
        "fx",
        "--lib",
        "--",
        "fixture_ok",
        "fixture_verify",
    ]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let err = err_of(&o);
    assert!(
        err.contains("--host host-b pinned this run; host-a was also eligible at preflight"),
        "{err}"
    );
    assert_eq!(
        before,
        snapshot(&a_root(&fx)),
        "local pin wrote to the peer"
    );
    assert!(
        err.contains("gpu-test: placed on host-b (one of host-b;"),
        "{err}"
    );
    assert!(
        err.contains(
            "coverage: 3 tests (0 ignored, 0 doctests) in the manifest, each run once: 3 passed"
        ),
        "{err}"
    );
    let v = fx.verified(&fx.x.e.t);
    assert_eq!(v.len(), 1, "{err}");
    assert_eq!(
        (&v[0]["host"], &v[0]["hosts"], &v[0]["timed"]),
        (
            &serde_json::json!("host-b"),
            &serde_json::json!(["host-b"]),
            &serde_json::json!("none")
        )
    );
    assert_eq!(fx.lease_execs(), 0);
    // cargo built and listed; it never ran the tests itself
    assert!(!fx.cargo_log().contains("fixture"), "{}", fx.cargo_log());
    assert_eq!(
        fx.results(),
        [
            ("host-b".into(), "fixture_ok_1".into(), "ok".into()),
            ("host-b".into(), "fixture_ok_2".into(), "ok".into()),
            ("host-b".into(), "fixture_verify".into(), "ok".into()),
        ]
    );
    // a private work dir, the environment-bearing plan and capture records gone, the report and logs kept
    let w = fx.work();
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(
        fs::metadata(&w).unwrap().permissions().mode() & 0o777,
        0o700
    );
    assert!(!w.join("placed.json").exists() && !w.join("capture").exists());
    assert!(w.join("report.txt").exists() && w.join("acquire.log").exists());
    fx.nothing_left();
}

#[test]
#[ignore = "check-long: builds and dispatches a real Cargo test through the focused lease wrapper"]
fn with_host_b_busy_the_run_is_placed_on_host_a_and_verified_there_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({"verify": "any"}), true);
    fx.seed();
    let others = plant_others(&fx);
    let held = hold_gpu_b(&fx);
    let o = run(fx.test(&[
        "--timeout",
        "30",
        "-p",
        "fx",
        "--lib",
        "fixture_",
        "--",
        "--skip",
        "fixture_fail",
        "--skip",
        "fixture_sleep",
    ]));
    drop(held);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let err = err_of(&o);
    assert!(
        err.contains("gpu-test: queueing for host-a or host-b"),
        "{err}"
    );
    assert!(
        err.contains("granted: hosts host-a (one of host-a,host-b)"),
        "{err}"
    );
    assert!(err.contains("gpu-test: placed on host-a"), "{err}");
    assert!(err.contains("each run once: 3 passed, 0 failed"), "{err}");
    let v = fx.verified(&fx.x.a);
    assert_eq!(v.len(), 1, "{err}");
    assert_eq!(v[0]["hosts"], serde_json::json!(["host-a"]));
    assert_eq!(v[0]["timed"], "none");
    assert!(fx.verified(&fx.x.e.t).is_empty());
    assert_eq!(fx.lease_execs(), 1);
    assert!(
        fx.results().iter().all(|r| r.0 == "host-a"),
        "{:?}",
        fx.results()
    );
    only_this_run_cleaned(&fx, &others);
    fx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises a failed focused run through a remote lease"]
fn a_failure_on_host_a_exits_101_and_is_not_rerun() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({"fail": "a"}), true);
    fx.seed();
    let held = hold_gpu_b(&fx);
    let o = run(fx.test(&["--timeout", "30", "-p", "fx", "--lib", "fixture_"]));
    drop(held);
    assert_eq!(o.status.code(), Some(101), "{}", text(&o));
    let err = err_of(&o);
    assert!(err.contains("gpu-test: placed on host-a"), "{err}");
    assert!(
        err.contains("failed on host-a: fx/lib/fx fixture_fail"),
        "{err}"
    );
    assert_eq!(fx.lease_execs(), 1);
    assert!(
        fx.results()
            .contains(&("host-a".into(), "fixture_fail".into(), "failed".into()))
    );
    fx.nothing_left();
}

#[test]
#[ignore = "check-long: reads an untracked input through a real peer grant"]
fn the_peer_reads_an_untracked_input_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({"read":"any"}), true);
    fx.seed();
    // This input is outside the selected package. A preflight edit changes the
    // staged revision, not the eligibility of the already-built target.
    fs::write(fx.ws.join("new-input.bin"), "old").unwrap();
    fs::write(fx.x.e.t.join("edit-other"), INPUT).unwrap();
    let o = run(fx.test(&["-p", "fx", "--lib", "fixture_ok_1"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(err_of(&o).contains("placed on host-a"), "{}", text(&o));
    assert!(fx.x.a.join("read-input").exists());
    assert!(!fx.x.e.t.join("read-input").exists());
    assert_eq!(fx.lease_execs(), 1);
    fx.nothing_left();
}

#[test]
#[ignore = "check-long: changes a workspace input during remote preflight"]
fn a_changed_input_is_not_sent_and_an_oversize_pin_is_refused_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({}), true);
    fx.seed();
    let revisions = a_root(&fx).join("rev");
    let before = snapshot(&revisions);
    let input = fx.ws.join("crates/fx/new-input.bin");
    fs::write(&input, b"initial").unwrap();
    fs::write(fx.x.e.t.join("edit-input"), "").unwrap();
    let o = run(fx.test(&["-p", "fx", "--lib", "fixture_ok_1"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let err = err_of(&o);
    assert!(
        err.contains("crates/fx/new-input.bin changed after the build started"),
        "{err}"
    );
    assert_eq!(fs::read(&input).unwrap(), b"changed");
    assert!(err.contains("placed on host-b"), "{err}");
    fs::remove_file(fx.x.e.t.join("edit-input")).unwrap();
    fs::File::create(&input)
        .unwrap()
        .set_len((16 << 20) + 1)
        .unwrap();
    let o = run(fx.test(&["--host", "host-a", "-p", "fx", "--lib", "fixture_ok"]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    let err = err_of(&o);
    assert!(
        err.contains("untracked crates/fx/new-input.bin") && err.contains("over the staging limit"),
        "{err}"
    );
    assert!(
        err.contains("--host host-a: not eligible; nothing queued"),
        "{err}"
    );
    assert_eq!(
        before,
        snapshot(&revisions),
        "neither run must publish a revision"
    );
    assert_eq!(fx.lease_execs(), 0);
    fx.nothing_left();
}

#[test]
#[ignore = "check-long: samples different memory on both hosts through focused admission"]
fn the_two_samples_determine_the_offer_and_the_placement_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({}), true);
    fx.seed();
    for (a, b, offer, why) in [
        (68, 55, "host-a or host-b", None),
        (47, 55, "host-a or host-b", None),
        (
            46,
            55,
            "host-b",
            Some("below the 47.0 GB headroom preference"),
        ),
        (
            68,
            46,
            "host-a",
            Some("below the 47.0 GB headroom preference"),
        ),
        (
            45,
            43,
            "host-a",
            Some("below the 45.0 GB headroom preference"),
        ),
        (
            43,
            45,
            "host-b",
            Some("below the 45.0 GB headroom preference"),
        ),
        (45, 45, "host-a or host-b", None),
        (20, 55, "host-b", Some("20.0 GB below the 24.0 GB floor")),
        (68, 20, "host-a", Some("20.0 GB below the 24.0 GB floor")),
    ] {
        let o = run(fx.sampled(a, b, "fixture_ok_1"));
        assert_eq!(o.status.code(), Some(0), "{}", text(&o));
        let err = err_of(&o);
        let first = offer.split_whitespace().next().unwrap();
        for expected in [
            format!("preflight host-a: {a}.0 GB available"),
            format!("preflight host-b: {b}.0 GB available"),
            format!("queueing for {offer} (timed none"),
            format!("placed on {first} (one of"),
        ] {
            assert!(err.contains(&expected), "missing {expected}: {err}");
        }
        if let Some(why) = why {
            let other = if first == "host-a" {
                "host-b"
            } else {
                "host-a"
            };
            assert!(err.contains(&format!("{other} excluded: {why}")), "{err}");
        }
    }
    let o = run(fx.sampled(20, 23, "fixture_ok_1"));
    let err = err_of(&o);
    assert_eq!(o.status.code(), Some(75), "{err}");
    assert!(
        err.contains("no eligible host; nothing queued") && !err.contains("queueing for"),
        "{err}"
    );
    assert_eq!(err.matches("below the 24.0 GB floor").count(), 2, "{err}");
    fx.nothing_left();
}

fn hold_gpu_a(fx: &Fx) -> leo_lock::LeaseFd {
    leo_lock::LeaseFd::try_lock(&fx.x.a_state().join("gpu.lock"), leo_lock::Mode::Exclusive)
        .unwrap()
        .unwrap()
}

#[test]
#[ignore = "check-long: lowers peer memory between preflight and the grant"]
fn a_drop_after_queueing_refuses_only_the_large_load_on_the_granted_host_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(
        serde_json::json!({"memory":"any", "drop":"any", "pause":"a"}),
        true,
    );
    fx.seed();
    let (peer, local) = (hold_gpu_a(&fx), hold_gpu_b(&fx));
    let mut child = spawn(fx.sampled(68, 55, "memory_"));
    eventually("a queued focused request", || {
        !fx.live_queue().is_empty() || child.try_wait().unwrap().is_some()
    });
    fs::write(fx.x.a.join("at-launch"), "46000000000").unwrap();
    // Admit on the peer deterministically. Free host-b again before the refusal,
    // so a forbidden cross-host retry would have somewhere to go.
    drop(peer);
    eventually("load on the granted peer", || {
        fx.x.a.join("loading").exists() || child.try_wait().unwrap().is_some()
    });
    drop(local);
    fs::write(fx.x.a.join("go"), "").unwrap();
    let o = finish(child);
    let err = err_of(&o);
    assert_eq!(o.status.code(), Some(75), "{err}");
    assert!(
        err.contains("preflight host-a: 68.0 GB available")
            && err.contains("queueing for host-a or host-b"),
        "{err}"
    );
    assert!(
        err.contains("memory refusal on host-a; preflight host-b: 55.0 GB available"),
        "{err}"
    );
    assert_eq!(fx.lease_execs(), 1);
    for stage in ["before", "loading", "after"] {
        assert!(
            fx.x.a.join(stage).exists() && !fx.x.e.t.join(stage).exists(),
            "{stage}: {err}"
        );
    }
    check_memory_results(&fx, &o, "host-a", "ok");
}

#[test]
#[ignore = "check-long: keeps a queued peer revision through repeated automatic pruning"]
fn a_busy_peer_frees_the_build_host_and_its_queued_revision_survives_pruning_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({"verify":"any"}), true);
    fx.seed();
    let held = hold_gpu_a(&fx);
    let queued = spawn(fx.test(&[
        "--timeout",
        "60",
        "--host",
        "host-a",
        "-p",
        "fx",
        "--lib",
        "fixture_verify",
    ]));
    eventually("queued peer-only grant", || fx.live_queue().len() == 1);
    let rev = a_root(&fx).join("rev");
    let revisions = || {
        fs::read_dir(&rev)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.file_name().unwrap().len() == 64)
            .collect::<Vec<_>>()
    };
    let pinned = revisions().pop().unwrap();
    let pinned_run = fs::read_dir(pinned.join("runs"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let mut completed = Vec::new();
    // With host-a busy, unpinned work must still run on host-b. The fourth new
    // publication prunes the first idle revision but leaves the even older queued one.
    for n in 0..4 {
        fs::write(
            fx.ws.join("crates/fx/src/lib.rs"),
            format!("// version {n}\n"),
        )
        .unwrap();
        let o = run(fx.test(&["--timeout", "15", "-p", "fx", "--lib", "fixture_ok_1"]));
        completed.push(o);
        assert!(pinned_run.join("run.json").is_file(), "lost queued run");
    }
    let versions: Vec<_> = revisions()
        .into_iter()
        .map(|p| fs::read_to_string(p.join("tree/crates/fx/src/lib.rs")).unwrap())
        .collect();
    drop(held);
    let o = finish(queued);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(fx.verified(&fx.x.a).len(), 1);
    assert!(!pinned_run.exists());
    assert_eq!(versions.len(), 4, "{versions:?}");
    assert!(
        !versions.iter().any(|v| v.contains("version 0")),
        "{versions:?}"
    );
    for o in completed {
        let err = err_of(&o);
        assert_eq!(o.status.code(), Some(0), "{err}");
        assert!(
            err.contains("queueing for host-a or host-b") && err.contains("placed on host-b"),
            "{err}"
        );
    }
    fx.nothing_left();
}

fn shadow_ctl(fx: &Fx) {
    write_script(
        &fx.cbin.join("leoctl"),
        "#!/bin/sh\ntouch \"$HOME/wrong-ctl\"\nexit 1\n",
    );
}

#[test]
#[ignore = "check-long: verifies focused command identity across a build"]
fn a_different_ctl_on_path_and_a_replaced_helper_do_not_pin_the_run_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({"verify":"any"}), true);
    fx.seed();
    shadow_ctl(&fx);
    let helper = fx.ws.join("target/leo-check");
    fs::copy(CHECK, &helper).unwrap();
    let replacement = "#!/bin/sh\nexit 42\n";
    write_script(&fx.ws.join("target/replacement"), replacement);
    let mut cmd = fx.with_env(helper.to_str().unwrap());
    cmd.args(["test", "-p", "fx", "--lib", "fixture_verify"]);
    let o = run(cmd);
    assert!(
        !fx.x.e.t.join("wrong-ctl").exists(),
        "PATH's leoctl was used: {}",
        text(&o)
    );
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(fs::read_to_string(helper).unwrap(), replacement);
    assert_eq!(fx.verified(&fx.x.a).len(), 1, "{}", text(&o));
    fx.nothing_left();
}

#[test]
#[ignore = "check-long: verifies installed identity and executable audit before peer placement"]
fn a_bad_install_and_an_embedded_workspace_each_keep_the_run_here_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({}), true);
    fx.seed();
    let local = |reason: &str| {
        let o = run(fx.test(&["-p", "fx", "--lib", "fixture_ok_1"]));
        let err = err_of(&o);
        assert_eq!(o.status.code(), Some(0), "{err}");
        assert!(
            err.contains("placed on host-b (one of host-b; host-a excluded:")
                && err.contains(reason),
            "{err}"
        );
        assert_eq!(fx.lease_execs(), 0);
    };
    let installed = fx.x.e.bin("leo");
    let original = fs::read(&installed).unwrap();
    fs::write(&installed, [original.as_slice(), b"\n# changed\n"].concat()).unwrap();
    local("is not its sync record's");
    fs::write(&installed, original).unwrap();
    // Never patch the hard-linked original. Re-sign the private executable after
    // putting the workspace path into its data, as a source literal would.
    let exe = fx.ws.join("target/debug/deps/fx-0");
    let mut bytes = fs::read(&exe).unwrap();
    fs::remove_file(&exe).unwrap();
    let at = bytes
        .windows(AUDIT_MARKER.len())
        .position(|w| w == AUDIT_MARKER.as_bytes())
        .unwrap();
    let path = fx.ws.join("tests/refs.lock");
    let path = path.to_str().unwrap();
    bytes[at..at + path.len()].copy_from_slice(path.as_bytes());
    fs::write(&exe, bytes).unwrap();
    fs::set_permissions(&exe, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let sign = Command::new("codesign")
        .args(["-s", "-", "-f"])
        .arg(exe)
        .output()
        .unwrap();
    assert!(sign.status.success(), "{}", text(&sign));
    local("the audit keeps fx/lib/fx here");
    fx.nothing_left();
}

// Hash regular files, link targets and the directory layout, including .git and ignored files.
fn snapshot(root: &Path) -> std::collections::BTreeMap<PathBuf, String> {
    let mut files = std::collections::BTreeMap::new();
    let mut todo = vec![root.to_owned()];
    while let Some(p) = todo.pop() {
        let id = if p.is_symlink() {
            format!("link {:?}", fs::read_link(&p).unwrap())
        } else if p.is_dir() {
            todo.extend(fs::read_dir(&p).unwrap().map(|e| e.unwrap().path()));
            "dir".into()
        } else if p.is_file() {
            sha_hex(&fs::read(&p).unwrap())
        } else {
            "other".into()
        };
        files.insert(p, id);
    }
    files
}

#[test]
#[ignore = "check-long: takes read-only workspace and peer eligibility inventories"]
fn eligibility_reports_hidden_causes_without_a_build_or_writes_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({}), true);
    fx.seed();
    shadow_ctl(&fx);
    fs::write(fx.ws.join("new-input.bin"), INPUT).unwrap();
    let trees = || {
        [
            &fx.ws,
            &fx.x.e.t.join(".cache"),
            &fx.x.a,
            &fx.x.e.state().join("admission"),
        ]
        .map(|p| snapshot(p))
    };
    let before = trees();
    let mut cmd = fx.test(&["--eligibility", fx.ws.to_str().unwrap()]);
    cmd.env("FAKE_PEER_BYTES", "68000000000")
        .env(leo_lock::test_gpu::AVAILABLE_ENV, "55000000000");
    let o = run(cmd);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let rows: Vec<serde_json::Value> = std::str::from_utf8(&o.stdout)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(rows.len(), 2, "{rows:?}");
    for (row, (host, bytes)) in rows
        .iter()
        .zip([("host-a", 68_000_000_000_u64), ("host-b", 55_000_000_000)])
    {
        assert_eq!(row["host"], host);
        assert_eq!(row["path"], fx.ws.to_str().unwrap());
        assert_eq!(row["tracked_count"], 6);
        assert_eq!(row["tree_error"], serde_json::Value::Null);
        assert_eq!(row["reasons"], serde_json::json!([]));
        assert_eq!(row["untracked_count"], 1);
        assert_eq!(row["untracked_bytes"], INPUT.len());
        assert_eq!(row["available_bytes"], bytes);
        assert_eq!(row["path_matches_install"], false);
        assert_eq!(row["install_verified"], true);
        assert_eq!(row["fixtures"], "verified");
        assert_eq!(row["verdict"], "eligible", "{row}");
        assert_eq!(row["candidates"], serde_json::json!(["host-a", "host-b"]));
    }
    assert!(
        err_of(&o).contains("peer eligible at preflight: 1"),
        "{}",
        text(&o)
    );
    assert_eq!(before, trees());
    assert_eq!(fx.cargo_log(), "");
    assert!(!fx.x.e.t.join("wrong-ctl").exists());
    assert_eq!(fx.lease_execs(), 0);
    fx.nothing_left();
}

#[test]
#[ignore = "check-long: tests ordering of focused and older all-host tickets"]
fn an_older_all_host_ticket_blocks_even_the_free_candidate_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({"verify":"any"}), true);
    fx.seed();
    let held = hold_gpu_a(&fx);
    let started = fx.x.e.t.join("started");
    let release = fx.x.e.t.join("release");
    let script = format!("touch '{}'; {}", started.display(), wait_for(&release));
    let older = spawn(fx.x.acquire(
        &["--hosts", "all", "--timed", "none"],
        &["sh", "-c", &script],
    ));
    eventually("older all-host ticket", || fx.live_queue().len() == 1);
    let mut later = spawn(fx.test(&["--timeout", "30", "-p", "fx", "--lib", "fixture_verify"]));
    eventually("both tickets", || {
        fx.live_queue().len() == 2 || later.try_wait().unwrap().is_some()
    });
    assert_eq!(fx.live_queue().len(), 2);
    assert!(!started.exists() && fx.verified(&fx.x.e.t).is_empty());
    drop(held);
    eventually("older grant", || started.exists());
    assert_eq!(fx.live_queue().len(), 1);
    assert!(fx.verified(&fx.x.e.t).is_empty() && fx.verified(&fx.x.a).is_empty());
    fs::write(release, "").unwrap();
    let first = finish(older);
    let second = finish(later);
    assert!(
        first.status.success() && second.status.success(),
        "{}\n{}",
        text(&first),
        text(&second)
    );
    assert!(
        err_of(&second).contains("queueing for host-a or host-b"),
        "{}",
        text(&second)
    );
    fx.nothing_left();
}

// The wait diagnostic is a barrier: the second command has tried the gate/lock,
// not merely been spawned. Give it a separate cargo log to detect any early build.
fn waiting_for_timed(fx: &Fx) -> (std::process::Child, PathBuf) {
    let t = &fx.x.e.t;
    let err = t.join("timed-wait.log");
    let mut child = fx
        .test(&["--timeout", "30", "-p", "fx", "--lib", "fixture_ok_1"])
        .env("FAKE_CARGO_LOG", t.join("second-cargo"))
        .stderr(fs::File::create(&err).unwrap())
        .stdout(Stdio::null())
        .stdin(Stdio::null())
        .spawn()
        .unwrap();
    eventually("focused command at timed gate", || {
        let log = fs::read_to_string(&err).unwrap();
        assert!(
            child.try_wait().unwrap().is_none(),
            "exited instead of waiting: {log}"
        );
        log.contains("gpu-test: waiting for a queued or running timed-exclusive")
    });
    assert!(!t.join("second-cargo").exists());
    (child, err)
}

#[test]
#[ignore = "check-long: interleaves remote preparation with a timed-exclusive all-host lease"]
fn preparation_yields_to_a_timed_waiter_before_queueing_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({"verify":"any"}), true);
    fx.seed();
    let t = &fx.x.e.t;
    let timed = fx.x.e.state().join("timed.lock");
    let gate = fx.x.e.state().join("timed.lock.gate");
    fs::write(t.join("pause-prepare"), "").unwrap();
    let mut first = spawn(fx.test(&["--timeout", "30", "-p", "fx", "--lib", "fixture_verify"]));
    eventually("inside remote prepare", || {
        t.join("preparing").exists() || first.try_wait().unwrap().is_some()
    });
    if !t.join("preparing").exists() || is_free(&timed) {
        fs::write(t.join("publish"), "").unwrap();
        panic!(
            "no shared hold during preparation: {}",
            text(&finish(first))
        );
    }
    assert!(
        leo_lock::LeaseFd::try_lock(&timed, leo_lock::Mode::Shared)
            .unwrap()
            .is_some()
    );
    assert!(fx.live_queue().is_empty());
    let started = t.join("exclusive");
    let release = t.join("release");
    let script = format!("touch '{}'; {}", started.display(), wait_for(&release));
    let exclusive = spawn(fx.x.acquire(
        &["--hosts", "all", "--timed", "exclusive"],
        &["sh", "-c", &script],
    ));
    eventually("exclusive holding the timed gate", || {
        leo_lock::LeaseFd::try_lock(&gate, leo_lock::Mode::Shared)
            .unwrap()
            .is_none()
    });
    let (mut second, err) = waiting_for_timed(&fx);
    assert!(!started.exists());
    fs::write(t.join("publish"), "").unwrap();
    eventually("exclusive ahead of the focused ticket", || {
        started.exists() && fx.live_queue().len() == 1
    });
    assert!(fx.verified(&fx.x.e.t).is_empty() && fx.verified(&fx.x.a).is_empty());
    assert!(!t.join("second-cargo").exists());
    assert!(second.try_wait().unwrap().is_none());
    fs::write(release, "").unwrap();
    let ex = finish(exclusive);
    let a = finish(first);
    assert!(
        ex.status.success() && a.status.success(),
        "{}\n{}",
        text(&ex),
        text(&a)
    );
    assert_eq!(
        wait_child(&mut second, LIMIT),
        Some(0),
        "{}",
        fs::read_to_string(err).unwrap()
    );
    assert!(t.join("second-cargo").exists());
    assert_eq!(fx.verified(&fx.x.a).len() + fx.verified(&fx.x.e.t).len(), 1);
    fx.nothing_left();
}

#[test]
#[ignore = "check-long: interrupts focused preparation during a real timed wait"]
fn interrupted_timed_wait_does_not_build_or_queue_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({}), true);
    let held = leo_lock::LeaseFd::try_lock(
        &fx.x.e.state().join("timed.lock"),
        leo_lock::Mode::Exclusive,
    )
    .unwrap()
    .unwrap();
    let (mut child, err) = waiting_for_timed(&fx);
    signal(&child, libc::SIGTERM);
    assert_eq!(wait_child(&mut child, Duration::from_secs(3)), Some(143));
    assert!(
        fs::read_to_string(err)
            .unwrap()
            .contains("interrupted by signal 15")
    );
    assert!(!fx.x.e.t.join("second-cargo").exists());
    assert!(!fx.ws.join("target/gpu-test").exists());
    drop(held);
    fx.nothing_left();
}

#[test]
#[ignore = "check-long: builds and dispatches a real Cargo test through the focused lease wrapper"]
fn nested_it_runs_only_under_a_grant_that_holds_this_host_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({}), true);
    let check = |hosts: &str| {
        let inner = format!(
            "cd '{}' && '{CHECK}' test -p fx --lib fixture_ok",
            fx.ws.display()
        );
        // leoctl acquire with the world's environment (PATH with the stub cargo first)
        let mut a = fx.x.acquire(
            &["--hosts", hosts, "--timed", "none"],
            &["sh", "-c", &inner],
        );
        let world = fx.with_env(CHECK);
        for (k, v) in world.get_envs() {
            if let Some(v) = v {
                a.env(k, v);
            }
        }
        run(a)
    };
    // An enclosing GPU-only lease must not try to take timed after the GPU.
    let timed = leo_lock::LeaseFd::try_lock(
        &fx.x.e.state().join("timed.lock"),
        leo_lock::Mode::Exclusive,
    )
    .unwrap()
    .unwrap();
    let o = check("host-b");
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(
        text(&o)
            .contains("gpu-test: running here without admission: nested under the enclosing grant"),
        "{}",
        text(&o)
    );
    // the cached fixtures are the enclosing grant's to keep or give back
    assert!(given_back(&text(&o)).is_empty(), "{}", text(&o));
    assert_eq!(fx.cargo_log(), "test -p fx --lib fixture_ok\n");
    fs::remove_file(fx.x.e.t.join("cargo.log")).unwrap();
    let o = check("host-a");
    drop(timed);
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(
        text(&o).contains("gpu-test: not run: nested under a lease that does not hold this host"),
        "{}",
        text(&o)
    );
    assert_eq!(fx.cargo_log(), "");
    fx.nothing_left();
}

#[test]
#[ignore = "check-long: builds and dispatches a real Cargo test through the focused lease wrapper"]
fn not_admitted_in_time_it_exits_75_with_nothing_run_or_queued_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({}), true);
    let held = hold_gpu_b(&fx);
    let o = run(fx.test(&[
        "--host",
        "host-b",
        "--timeout",
        "1",
        "-p",
        "fx",
        "--lib",
        "fixture_ok",
    ]));
    drop(held);
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    let err = err_of(&o);
    assert!(
        err.contains("gpu-test: not run: not admitted within 1 s"),
        "{err}"
    );
    assert!(err.contains("coverage: none"), "{err}");
    let ev = fs::read_to_string(fx.work().join("placed.events")).unwrap_or_default();
    assert!(!ev.contains("launching"), "{ev}");
    fx.nothing_left();
}

#[test]
#[ignore = "check-long: builds and dispatches a real Cargo test through the focused lease wrapper"]
fn an_interrupt_while_queued_exits_130_and_leaves_no_ticket_long() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({}), true);
    let held = hold_gpu_b(&fx);
    let mut c = fx.test(&[
        "--host",
        "host-b",
        "--timeout",
        "60",
        "-p",
        "fx",
        "--lib",
        "fixture_ok",
    ]);
    let child = c
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let t0 = Instant::now();
    while fx.live_queue().is_empty() {
        assert!(t0.elapsed() < LIMIT, "never queued");
        sleep(Duration::from_millis(50));
    }
    signal(&child, libc::SIGINT);
    let o = finish(child);
    drop(held);
    assert_eq!(o.status.code(), Some(130), "{}", text(&o));
    assert!(
        err_of(&o).contains("gpu-test: interrupted by signal 2"),
        "{}",
        text(&o)
    );
    fx.nothing_left();
}

/// Whether `pid` is alive with a command line containing `marker` (so a reused pid never counts).
fn alive_with(pid: i32, marker: &str) -> bool {
    let o = Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "command="])
        .output()
        .unwrap();
    String::from_utf8_lossy(&o.stdout).contains(marker)
}

/// host-a's leo-check root.
fn a_root(fx: &Fx) -> PathBuf {
    fx.x.a.join(".cache/leo/check")
}

/// What other worktrees' runs leave in host-a's stage dir: an older revision with a run queued on it, and another
/// leo-check's executable. A run's cleanup must leave them all.
fn plant_others(fx: &Fx) -> Vec<PathBuf> {
    let root = a_root(fx);
    let queued = root.join("rev").join("4".repeat(64)).join("runs/0-1");
    fs::create_dir_all(&queued).unwrap();
    fs::write(queued.join("run.json"), "{}").unwrap();
    let helper = root.join("bin").join("5".repeat(64));
    fs::create_dir_all(helper.parent().unwrap()).unwrap();
    fs::write(&helper, "another leo-check").unwrap();
    vec![queued.join("run.json"), helper]
}

/// This run's own dir on host-a is gone (and no other run's), its revision and executables stay, and every planted
/// file of other runs is still there.
fn only_this_run_cleaned(fx: &Fx, others: &[PathBuf]) {
    let root = a_root(fx);
    let mut runs = Vec::new();
    for rev in fs::read_dir(root.join("rev")).unwrap() {
        let rev = rev.unwrap().path();
        if rev.file_name().unwrap().len() != 64 || rev.ends_with("4".repeat(64)) {
            continue;
        }
        assert!(rev.join("tree").is_dir(), "{}", rev.display());
        runs.extend(
            fs::read_dir(rev.join("runs"))
                .unwrap()
                .map(|e| e.unwrap().path()),
        );
    }
    assert!(runs.is_empty(), "{runs:?}");
    for p in others {
        assert!(p.exists(), "{}", p.display());
    }
    let bins = fs::read_dir(root.join("bin")).unwrap().count();
    assert!(
        bins >= 3,
        "this leo-check, the test executable and another helper: {bins}"
    );
}

/// Every process recorded in host-a's stage dir: (pid, role).
fn recorded_pids(fx: &Fx) -> Vec<(i32, String)> {
    let mut recorded = Vec::new();
    let mut todo = vec![a_root(fx).join("rev")];
    while let Some(p) = todo.pop() {
        match fs::read_dir(&p) {
            Ok(rd) => todo.extend(rd.map(|e| e.unwrap().path())),
            Err(_) if p.file_name().is_some_and(|n| n == "pids") => {
                for l in fs::read_to_string(&p).unwrap().lines() {
                    let r: serde_json::Value = serde_json::from_str(l).unwrap();
                    recorded.push((
                        r["pid"].as_i64().unwrap() as i32,
                        r["role"].as_str().unwrap().to_string(),
                    ));
                }
            }
            Err(_) => {}
        }
    }
    recorded
}

/// Starts a run of `fixture_sleep` with host-b's GPU held, so it is placed on host-a, and waits until its test sleeps
/// there: the run, that test's pid, and every process the run recorded there by then (the claimant lease-exec, the
/// runner, the test).
fn sleeping_on_a(fx: &Fx) -> (std::process::Child, i32, Vec<(i32, String)>) {
    let child = spawn(fx.test(&[
        "--timeout",
        "30",
        "-p",
        "fx",
        "--lib",
        "fixture_sleep",
        "--",
        "--exact",
    ]));
    let mut pid = None;
    eventually("the test on host-a to sleep", || {
        pid = fs::read_dir(&fx.x.a).unwrap().find_map(|e| {
            e.unwrap()
                .file_name()
                .to_str()?
                .strip_prefix("sleeping-")?
                .parse()
                .ok()
        });
        pid.is_some()
    });
    let pid = pid.unwrap();
    let mut recorded = Vec::new();
    eventually("the run's processes recorded on host-a", || {
        recorded = recorded_pids(fx);
        ["watch", "runner"]
            .iter()
            .all(|role| recorded.iter().any(|(_, r)| r == role))
            && recorded.iter().any(|(p, r)| *p == pid && r == "test")
    });
    (child, pid, recorded)
}

/// After an in-flight run on host-a ended without its results: its stop there confirmed, one session only (no second
/// run), every process it recorded there gone, its own run dir cleaned and nothing of other runs touched, nothing
/// queued or held.
fn stopped_once(fx: &Fx, o: &std::process::Output, recorded: &[(i32, String)], others: &[PathBuf]) {
    let err = err_of(o);
    assert!(err.contains("gpu-test: placed on host-a"), "{err}");
    assert!(err.contains("; not retried"), "{err}");
    assert!(
        err.contains("gpu-test: its stop on host-a is confirmed"),
        "{err}"
    );
    assert!(
        err.contains("is left in place: the run was stopped there or may have run there (its stop fence stays)"),
        "{err}"
    );
    assert!(err.contains("NOT each run once"), "{err}");
    assert_eq!(fx.lease_execs(), 1, "{err}");
    let t = fx.x.e.t.display().to_string();
    for (p, role) in recorded {
        eventually(&format!("host-a's {role} {p} to end"), || {
            !alive_with(*p, &t)
        });
    }
    // its own run dir stays there with its stop fence (a late session finds it and runs nothing); nothing of other
    // runs was touched
    let fences: Vec<PathBuf> = fs::read_dir(a_root(fx).join("rev"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|r| r.file_name().unwrap().len() == 64 && !r.ends_with("4".repeat(64)))
        .flat_map(|r| {
            fs::read_dir(r.join("runs"))
                .unwrap()
                .map(|e| e.unwrap().path())
        })
        .map(|run| run.join("0/stop"))
        .collect();
    assert!(fences.len() == 1 && fences[0].exists(), "{fences:?}");
    for p in others {
        assert!(p.exists(), "{}", p.display());
    }
    fx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises a focused run through transport loss and remote stop"]
fn a_transport_loss_on_host_a_is_stopped_there_and_not_rerun() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({"sleep": "a"}), true);
    fx.seed();
    let held = hold_gpu_b(&fx);
    let others = plant_others(&fx);
    let (child, _, recorded) = sleeping_on_a(&fx);
    // the session's relay dies, as the link would
    let relay = fx.x.ssh_pid("lease-exec");
    // SAFETY: SIGKILL to the fake ssh session this run started, found by its recorded command.
    unsafe { libc::kill(relay, libc::SIGKILL) };
    let o = finish(child);
    drop(held);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(
        err_of(&o).contains(
            "gpu-test: the run on host-a was lost (the ssh client ended by signal 9); not retried"
        ),
        "{}",
        text(&o)
    );
    stopped_once(&fx, &o, &recorded, &others);
}

#[test]
#[ignore = "check-long: exercises a focused interrupt through the remote stop protocol"]
fn an_interrupt_during_the_run_on_host_a_stops_it_there() {
    if in_fixture() {
        return;
    }
    let fx = Fx::new(serde_json::json!({"sleep": "a"}), true);
    fx.seed();
    let held = hold_gpu_b(&fx);
    let others = plant_others(&fx);
    let (child, _, recorded) = sleeping_on_a(&fx);
    signal(&child, libc::SIGINT);
    let o = finish(child);
    drop(held);
    assert_eq!(o.status.code(), Some(130), "{}", text(&o));
    assert!(
        err_of(&o).contains("gpu-test: interrupted by signal 2"),
        "{}",
        text(&o)
    );
    stopped_once(&fx, &o, &recorded, &others);
}
