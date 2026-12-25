//! The long check's `leo-check gpu-group` end to end through the real CLI, on one Mac:
//! the lease harness (`tests/common`, `lease_fx`): host-b (the lock host) in `$t`, host-a in `$t/a` behind the fake
//! ssh, a committed epoch begun through the library where a case needs one.
//!
//! The test plays cargo: a stub `cargo` (and `rustc`) first on PATH lists a fake workspace's test executables, runs
//! `leo-check capture` as Cargo's runner would. Unexpected Cargo commands fail.
//! The fake workspace's "GPU test executables" are copies of this very test executable, a real libtest Mach-O: its
//! `fixture_*` tests act (fail, abort, sleep, take the GPU test lock, verify the lease, dump the environment, doctor
//! the logfile) as `<LEO_SOURCE_ROOT>/check-fixture.json` says, on the host it names, and do nothing otherwise; every
//! other test here returns at once in that mode. LEO_SOURCE_ROOT is the fake workspace on host-b and the staged tree
//! on host-a, so the behaviour crosses the staging as the real tests' fixtures do.
//!
//! Covered: no epoch (the exact long selection still runs here); a distributed run with each host's
//! share under its own grant (verified inside the tests: hosts [host-a] resp. [host-b], timed none; per-host timing;
//! `-T` on every ssh; no lease, process or lock left; the capability in no file, argv or environment dump), with a
//! share refused outside such a grant and a replayed offer refused; coverage equal to a single-host run;
//! a remote failure; a remote abort failing the stage (no rerun); a disconnect; a share stopped as at its
//! duration; a delayed (half-open) launch fenced; an interrupt; unreadable events; doctored results; an admission
//! timeout; a timed-exclusive run queued before the grants; a peer out of step; an audit finding; test overrides
//! remapped or kept here; missing and corrupt fixtures; low memory; nesting; uncertain states failing closed; a remote
//! lane in two bounded chunks, each its own grant; an unconfirmed remote stop failing the stage with the unrun tests
//! attributed to it; a second run restaging what no longer verifies. Every wait is bounded. Only the harness's public
//! helpers and leoctl's CLI are used: nothing here reads a lease journal or wire format.

mod common;

use common::*;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

#[path = "common/lease_fx.rs"]
mod lease_fx;

use lease_fx::*;

const CHECK: &str = env!("CARGO_BIN_EXE_leo-check");

// ------------------------------------------------------------------------------------------------ the fixture role

/// A marker the audit case overwrites with the fake workspace's path in its copy of this executable.
const AUDIT_MARKER: &str = "leo-check-audit-marker:xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx";

/// The fixture spec when this process runs as a fake workspace's test executable.
fn fixture_spec() -> Option<serde_json::Value> {
    let root = std::env::var_os("LEO_SOURCE_ROOT")?;
    let text = fs::read_to_string(Path::new(&root).join("check-fixture.json")).ok()?;
    serde_json::from_str(&text).ok()
}

fn in_fixture() -> bool {
    fixture_spec().is_some()
}

/// Whether the spec asks for `action` on this host ("a": host-a, whose home is `$t/a`; "b"; "any").
fn hit(action: &str) -> bool {
    let Some(spec) = fixture_spec() else {
        return false;
    };
    let host = if std::env::var("HOME").is_ok_and(|h| h.ends_with("/a")) {
        "a"
    } else {
        "b"
    };
    // `<host>+<role>`: only in the executable whose LEO_FIXTURE_ROLE (a test override, so it crosses) is `<role>`
    let (h, role) = match spec[action].as_str() {
        Some(v) => v.split_once('+').map_or((v, None), |(h, r)| (h, Some(r))),
        None => return false,
    };
    (h == host || h == "any")
        && role.is_none_or(|r| std::env::var("LEO_FIXTURE_ROLE").is_ok_and(|v| v == r))
}

fn home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap())
}

#[test]
#[ignore = "dispatch fixture: launched by the fake workspace"]
fn fixture_ok_1() {
    std::hint::black_box(AUDIT_MARKER.len());
}

#[test]
#[ignore = "dispatch fixture: launched by the fake workspace"]
fn fixture_ok_2() {}

#[test]
#[ignore = "fixture: never run"]
fn fixture_ignored() {}

#[test]
#[ignore = "dispatch fixture: launched by the fake workspace"]
fn fixture_gpu() {
    if in_fixture() && !hit("skip_gpu") {
        let _turn = leo_lock::test_gpu::gpu_test_lock(0);
    }
}

#[test]
#[ignore = "dispatch fixture: launched by the fake workspace"]
fn fixture_fail() {
    assert!(!hit("fail"), "a fixture failure on purpose");
}

#[test]
#[ignore = "dispatch fixture: launched by the fake workspace"]
fn fixture_abort() {
    if hit("abort") {
        std::process::abort();
    }
}

#[test]
#[ignore = "dispatch fixture: launched by the fake workspace"]
fn fixture_signal() {
    // the test process ends by a signal of its own, as a remote session's end would end it: exit 143 or 137
    for (action, sig) in [("term", libc::SIGTERM), ("kill", libc::SIGKILL)] {
        if hit(action) {
            // SAFETY: a signal to this test process itself.
            unsafe { libc::kill(std::process::id() as i32, sig) };
            sleep(Duration::from_secs(5));
        }
    }
}

#[test]
#[ignore = "dispatch fixture: launched by the fake workspace"]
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
#[ignore = "dispatch fixture: launched by the fake workspace"]
fn fixture_verify() {
    if hit("verify") {
        // this build's real `leo` (its path is a file of the fake workspace), as `leo ctl`, under the test's lease
        let root = std::env::var("LEO_SOURCE_ROOT").unwrap();
        let leo = fs::read_to_string(Path::new(&root).join("leo-path")).unwrap();
        let host = if home().ends_with("a") {
            "host-a"
        } else {
            "host-b"
        };
        let o = Command::new(leo.trim())
            .args(["ctl", "--json", "lease", "verify", "--host", host])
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

#[test]
#[ignore = "dispatch fixture: launched by the fake workspace"]
fn fixture_env() {
    if hit("env") {
        let env: String = std::env::vars()
            .map(|(k, v)| format!("{k}={v}\n"))
            .collect();
        fs::write(home().join(format!("env-{}.txt", std::process::id())), env).unwrap();
    }
}

#[test]
#[ignore = "dispatch fixture: launched by the fake workspace"]
fn fixture_dup() {
    if hit("dup") {
        let args: Vec<String> = std::env::args().collect();
        let log = args
            .iter()
            .position(|a| a == "--logfile")
            .map(|i| args[i + 1].clone())
            .unwrap();
        let log = fs::canonicalize(log).unwrap();
        // through libtest's own descriptor of the logfile, so its later records follow these (a write through
        // another descriptor would be overwritten at libtest's offset)
        let fd = (3..1024)
            .find(|&fd| {
                let mut buf = [0u8; 1024];
                // SAFETY: F_GETPATH writes at most MAXPATHLEN (1024) bytes into buf; a closed fd fails.
                let rc = unsafe { libc::fcntl(fd, libc::F_GETPATH, buf.as_mut_ptr()) };
                rc == 0
                    && std::ffi::CStr::from_bytes_until_nul(&buf)
                        .is_ok_and(|p| Path::new(p.to_str().unwrap()) == log)
            })
            .expect("libtest's logfile descriptor");
        let rec = b"ok fixture_dup\nok fixture_not_a_test\n";
        // SAFETY: a write of a buffer to an open descriptor.
        assert_eq!(
            unsafe { libc::write(fd, rec.as_ptr().cast(), rec.len()) },
            rec.len() as isize
        );
    }
}

// ------------------------------------------------------------------------------------------------ the harness

const FAKE_CARGO: &str = r#"#!/bin/bash
printf '%s\n' "$*" >> "$FAKE_CARGO_LOG"
case " $* " in
  *" --no-run "*) cat "$FAKE_ARTIFACTS"; exit 0;;
  *" --tests "*" --list "*)
    r=$CARGO_TARGET_AARCH64_APPLE_DARWIN_RUNNER
    while IFS=$'\t' read -r exe dir extra; do
      ( cd "$dir" && env -u LEO_TEST_EXE $extra CARGO_MANIFEST_DIR="$dir" CARGO_MANIFEST_PATH="$dir/Cargo.toml" \
          CARGO_PKG_NAME=fx LEO_SOURCE_ROOT="$FAKE_WS" $r "$exe" --list ) || exit 101
    done < "$FAKE_BINS"
    exit 0;;
  *) echo "unexpected cargo invocation: $*" >&2; exit 2;;
esac
"#;

const FAKE_RUSTC: &str = "#!/bin/sh\necho 'rustc 1.0.0'\necho 'host: aarch64-apple-darwin'\n";

/// The ssh every command finds first: it logs its arguments (`$FAKE_SSH_ARGV`), delays a `lease-exec` session by
/// `$FAKE_SSH_DELAY` seconds when set (a launch still on its way), ends one with `$FAKE_SSH_EXIT` when set (the
/// remote command's status with no output: lease-exec's 127 when its helper does not start, a failure, a clean end),
/// then runs the harness's fake ssh, a `lease-exec` session through [`SSH_CLIENT`].
const SSH_WRAPPER: &str = r#"#!/bin/bash
{ printf '%s' "$*" | tr '\n' ' '; echo; } >> "$FAKE_SSH_ARGV"
case "$*" in *" lease-exec "*)
  [ -n "$FAKE_SSH_DELAY" ] && sleep "$FAKE_SSH_DELAY"
  [ -n "$FAKE_SSH_EXIT" ] && exit "$FAKE_SSH_EXIT"
  exec perl "$(dirname "$0")/ssh-client.pl" "$FAKE_SSH_REAL" "$@";;
esac
exec "$FAKE_SSH_REAL" "$@"
"#;

/// The client side of a fake `lease-exec` session, as over a link: the fake ssh (its session, the relay) runs as its
/// child with its output through this process, which ends as the session does. The fake's remote command shares the
/// relay's output, so without this it could still deliver lines once the session was cut off (a killed relay), which
/// no real link does: once the session died by a signal nothing more arrives, and this client dies by that signal.
/// After an orderly end of the session, what is still in the pipe is delivered.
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

/// One case's world: the lease fixture, a fake workspace with its executables, fixtures and cost table.
struct Cx {
    x: Lx,
    ws: PathBuf,
    work: PathBuf,
    cbin: PathBuf,
    /// (binary key, executable)
    bins: Vec<(String, PathBuf)>,
}

fn sha_hex(b: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(b))
}

/// The exact selection excludes the ordinary ignored fixture.
const SELECTED: &[&str] = &[
    "fixture_ok_1",
    "fixture_ok_2",
    "fixture_gpu",
    "fixture_fail",
    "fixture_abort",
    "fixture_signal",
    "fixture_sleep",
    "fixture_verify",
    "fixture_env",
    "fixture_dup",
];

impl Cx {
    /// `bins`: (target kind, target name, cost in seconds).
    fn new(spec: serde_json::Value, bins: &[(&str, &str, f64)], epoch: bool) -> Cx {
        let mut x = Lx::new();
        // host-a's own leo.toml (`lease verify --host host-a` reads it there)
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
        assert!(
            Command::new("git")
                .args(["init", "-q"])
                .current_dir(&ws)
                .status()
                .unwrap()
                .success()
        );
        fs::write(ws.join("check-fixture.json"), spec.to_string()).unwrap();
        fs::write(ws.join("leo-path"), LEO).unwrap();
        fs::write(ws.join("tests/tok.json"), "{}").unwrap();
        fs::write(ws.join(".gitignore"), "target/\n").unwrap();
        fs::write(
            ws.join("crates/fx/Cargo.toml"),
            "[package]\nname = \"fx\"\n",
        )
        .unwrap();
        fs::write(
            ws.join("crates/fx/src/lib.rs"),
            "/// ```\n/// ```\npub fn f() {}\n",
        )
        .unwrap();
        // fixtures: one bundle and every TEST_FIXTURES dir, small
        let data = x.e.data();
        let manifest = format!("{}  ref.bin\n", sha_hex(b"ref"));
        let bundle = sha_hex(manifest.as_bytes());
        fs::create_dir_all(data.join("primer").join(&bundle)).unwrap();
        fs::write(data.join("primer").join(&bundle).join("ref.bin"), "ref").unwrap();
        fs::write(
            data.join("primer").join(&bundle).join("MANIFEST.sha256"),
            manifest,
        )
        .unwrap();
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
        // the tracked tree (only tracked files are staged)
        assert!(
            Command::new("git")
                .args(["add", "-A"])
                .current_dir(&ws)
                .status()
                .unwrap()
                .success()
        );
        // the executables, artifacts and runner list
        let me = std::env::current_exe().unwrap();
        let (mut arts, mut list, mut costs) =
            (String::new(), String::new(), serde_json::Map::new());
        let mut v = Vec::new();
        for (i, (kind, name, cost)) in bins.iter().enumerate() {
            let dir = ws.join(format!("target/debug/build/fx/{i}/out"));
            fs::create_dir_all(&dir).unwrap();
            let exe = dir.join(format!("{name}-{i}"));
            if fs::hard_link(&me, &exe).is_err() {
                fs::copy(&me, &exe).unwrap();
            }
            arts += &serde_json::json!({
                "reason": "compiler-artifact",
                "package_id": format!("path+file://{}#0.1.0", ws.join("crates/fx").display()),
                "target": {"kind": [kind], "name": name},
                "profile": {"test": true},
                "executable": exe,
            })
            .to_string();
            arts.push('\n');
            list += &format!("{}\t{}\n", exe.display(), ws.join("crates/fx").display());
            let key = format!("fx/{kind}/{name}");
            let mut names = SELECTED.to_vec();
            names.sort_unstable();
            costs.insert(
                key.clone(),
                serde_json::json!({"names": names, "secs": cost}),
            );
            v.push((key, exe));
        }
        fs::write(t.join("artifacts.json"), arts).unwrap();
        fs::write(t.join("bins.tsv"), list).unwrap();
        let cache = t.join(".cache/leo/check");
        fs::create_dir_all(&cache).unwrap();
        fs::write(
            cache.join("costs.json"),
            serde_json::json!({"long_binaries": costs}).to_string(),
        )
        .unwrap();
        let cbin = t.join("cbin");
        fs::create_dir_all(&cbin).unwrap();
        write_script(&cbin.join("cargo"), FAKE_CARGO);
        write_script(&cbin.join("rustc"), FAKE_RUSTC);
        write_script(&cbin.join("ssh"), SSH_WRAPPER);
        write_script(&cbin.join("ssh-client.pl"), SSH_CLIENT);
        let work = t.join("work");
        fs::create_dir_all(&work).unwrap();
        let selection: serde_json::Map<_, _> = v
            .iter()
            .map(|(key, _)| (key.clone(), serde_json::json!(SELECTED)))
            .collect();
        fs::write(
            work.join("selection.json"),
            serde_json::to_vec(&selection).unwrap(),
        )
        .unwrap();
        Cx {
            x,
            ws,
            work,
            cbin,
            bins: v,
        }
    }

    /// `leo-check <args>` on host-b with this world's environment.
    fn leo_check(&self, args: &[&str]) -> Command {
        let mut c = self.with_env(CHECK);
        c.args(args);
        c
    }

    /// `program` on host-b with this world's environment.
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
        .env("FAKE_SSH_ARGV", t.join("ssh-argv.log"))
        .env("FAKE_SSH_REAL", t.join("fakebin/ssh"))
        .env_remove("FAKE_SSH_DELAY")
        .env_remove("FAKE_SSH_EXIT");
        for v in XDG {
            c.env_remove(v);
        }
        c
    }

    fn gpu_group(&self) -> Command {
        let (w, ws) = (self.work.to_str().unwrap(), self.ws.to_str().unwrap());
        self.leo_check(&[
            "gpu-group",
            "--selection",
            self.work.join("selection.json").to_str().unwrap(),
            "--work",
            w,
            "--exclude",
            "leo",
            "--workspace",
            ws,
        ])
    }

    fn seed(&self) {
        let o = run(self.leo_check(&[
            "seed-fixtures",
            "--host",
            "host-a",
            "--workspace",
            self.ws.to_str().unwrap(),
        ]));
        assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    }

    fn report(&self) -> String {
        fs::read_to_string(self.work.join("gpu-report.txt")).unwrap_or_default()
    }

    fn cargo_log(&self) -> String {
        fs::read_to_string(self.x.e.t.join("cargo.log")).unwrap_or_default()
    }

    /// Gives executable `i` the extra environment `assignment` (`K=V`) as cargo runs it.
    fn bin_env(&self, i: usize, assignment: &str) {
        let p = self.x.e.t.join("bins.tsv");
        let text = fs::read_to_string(&p).unwrap();
        let lines: Vec<String> = text
            .lines()
            .enumerate()
            .map(|(j, l)| {
                if j == i {
                    format!("{l}\t{assignment}\n")
                } else {
                    format!("{l}\n")
                }
            })
            .collect();
        fs::write(p, lines.concat()).unwrap();
    }

    /// Every ssh command line leo-check ran (the probe, the copy of itself, its remote helpers, the `lease-exec`
    /// session that carries the capability) starts with `-T`.
    fn ssh_never_has_a_terminal(&self) {
        let log = fs::read_to_string(self.x.e.t.join("ssh-argv.log")).unwrap_or_default();
        let ours: Vec<&str> = log
            .lines()
            // leo-check's sessions (all name its root, `<cache>/leo/check`); leoctl's own (anchors, status) are not
            .filter(|l| l.contains("leo/check"))
            .collect();
        assert!(ours.iter().any(|l| l.contains(" lease-exec ")), "{log}");
        for l in ours {
            assert!(l.starts_with("-T "), "an ssh without -T: {l}");
        }
    }

    /// (host, key, name, outcome) of the stage's reconciled results.
    fn results(&self) -> Vec<(String, String, String, String)> {
        let v: serde_json::Value =
            serde_json::from_slice(&fs::read(self.work.join("gpu-results.json")).unwrap()).unwrap();
        let s = |x: &serde_json::Value| x.as_str().unwrap().to_string();
        let mut r: Vec<_> = v
            .as_array()
            .unwrap()
            .iter()
            .map(|e| (s(&e["host"]), s(&e["key"]), s(&e["name"]), s(&e["outcome"])))
            .collect();
        r.sort();
        r
    }

    /// host-a's leo-check root.
    fn a_root(&self) -> PathBuf {
        self.x.a.join(".cache/leo/check")
    }

    /// Files host-a's tests wrote in its home with this prefix.
    fn a_files(&self, prefix: &str) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = fs::read_dir(&self.x.a)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with(prefix))
            .collect();
        v.sort();
        v
    }

    /// Every pid recorded on host-a for the run's chunks (runner, tests, lease-exec), with its start record.
    fn a_pids(&self) -> Vec<(i32, String)> {
        let mut v = Vec::new();
        for p in walk(&self.a_root().join("rev")) {
            if p.file_name().is_some_and(|n| n == "pids") {
                for l in fs::read_to_string(&p).unwrap().lines() {
                    let r: serde_json::Value = serde_json::from_str(l).unwrap();
                    v.push((
                        r["pid"].as_i64().unwrap() as i32,
                        r["role"].as_str().unwrap().to_string(),
                    ));
                }
            }
        }
        v
    }

    /// Nothing of the run is left: no recorded remote process or ssh session alive, host-a's GPU and lease locks free,
    /// no live lease.
    fn nothing_left(&self) {
        let t = self.x.e.t.display().to_string();
        for (pid, role) in self.a_pids() {
            if role != "watch" {
                eventually(&format!("remote {role} {pid} to end"), || {
                    !alive_with(pid, &t)
                });
            }
        }
        for e in fs::read_dir(&self.x.pids).unwrap() {
            let pid: i32 = e.unwrap().file_name().to_str().unwrap().parse().unwrap();
            eventually(&format!("ssh session {pid} to end"), || {
                !alive_with(pid, &t)
            });
        }
        for p in [
            self.x.a_state().join("gpu.lock"),
            self.x.a_state().join("lease/lease.lock"),
            self.x.e.state().join("gpu.lock"),
        ] {
            if p.exists() {
                eventually(&p.display().to_string(), || is_free(&p));
            }
        }
        if self.x.begun {
            eventually("no live lease", || {
                self.x.status()["leases"]
                    .as_array()
                    .is_some_and(|l| l.iter().all(|g| g["live"] != true))
            });
        }
    }
}

fn walk(root: &Path) -> Vec<PathBuf> {
    let mut v = Vec::new();
    let mut todo = vec![root.to_path_buf()];
    while let Some(p) = todo.pop() {
        match fs::read_dir(&p) {
            Ok(rd) => todo.extend(rd.map(|e| e.unwrap().path())),
            Err(_) => v.push(p),
        }
    }
    v
}

/// Whether `pid` is alive with a command line containing `marker` (so a reused pid never counts).
fn alive_with(pid: i32, marker: &str) -> bool {
    let o = Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "command="])
        .output()
        .unwrap();
    let cmd = String::from_utf8_lossy(&o.stdout);
    cmd.contains(marker)
}

/// `c`'s output within `secs`.
fn run_for(mut c: Command, secs: u64) -> Output {
    let mut child = c
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    collect(&mut child, secs)
}

fn collect(child: &mut Child, secs: u64) -> Output {
    use std::io::Read;
    let mut out = child.stdout.take().unwrap();
    let mut err = child.stderr.take().unwrap();
    let o = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = out.read_to_end(&mut b);
        b
    });
    let e = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = err.read_to_end(&mut b);
        b
    });
    let t0 = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s;
        }
        if t0.elapsed() > Duration::from_secs(secs) {
            let _ = child.kill();
            panic!("still running after {secs} s");
        }
        sleep(Duration::from_millis(50));
    };
    Output {
        status,
        stdout: o.join().unwrap(),
        stderr: e.join().unwrap(),
    }
}

/// Waits (bounded) for a file of host-a's home with this prefix.
fn wait_a_file(cx: &Cx, prefix: &str) {
    eventually(prefix, || !cx.a_files(prefix).is_empty());
}

const LIST: &str = "test --workspace --locked --exclude leo --tests -- --list\n";

/// The two executables of most cases: fx's library (here: its share stays local) and fx's `b` test (sent to host-a).
const TWO: &[(&str, &str, f64)] = &[("lib", "fx", 100.0), ("test", "b", 100.0)];

// ------------------------------------------------------------------------------------------------ the cases

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn no_epoch_runs_the_exact_long_selection_here() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({}), TWO, false);
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        err.starts_with(
            "check: GPU tests run on this host only: no lease epoch: scoped grants need a committed epoch"
        ),
        "{}",
        text(&o)
    );
    assert!(cx.cargo_log().ends_with(LIST));
    assert!(cx.report().contains("each run once"), "{}", cx.report());
    let res = cx.results();
    assert_eq!(res.len(), TWO.len() * SELECTED.len(), "{res:?}");
    assert!(
        res.iter()
            .all(|r| r.0 == "this host" && r.3 == "ok" && SELECTED.contains(&r.2.as_str())),
        "{res:?}"
    );
    assert!(!cx.a_root().exists());
    // A failed selected test still fails the fallback and remains in the report.
    fs::write(cx.ws.join("check-fixture.json"), r#"{"fail":"b"}"#).unwrap();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(
        cx.results()
            .iter()
            .any(|r| r.2 == "fixture_fail" && r.3 == "failed")
    );
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_distributed_run_holds_a_host_a_only_grant_and_leaks_no_capability() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({"verify": "any", "env": "a"}), TWO, true);
    cx.seed();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(0), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(rep.contains("coverage: "), "{rep}");
    assert!(
        rep.contains(" in the manifest, each run once: "),
        "{rep}\n{}",
        text(&o)
    );
    assert!(
        rep.contains("host-b: GPU tests") && rep.contains("processes, 1 chunks, admission wait"),
        "{rep}"
    );
    assert!(rep.contains("host-a: GPU tests"), "{rep}");
    cx.ssh_never_has_a_terminal();
    // Both hosts ran only selected tests.
    let res = cx.results();
    assert!(
        res.iter().any(|r| r.0 == "host-a" && r.1 == "fx/test/b"),
        "{res:?}"
    );
    assert!(
        res.iter().any(|r| r.0 == "host-b" && r.1 == "fx/lib/fx"),
        "{res:?}"
    );
    assert!(
        res.iter().all(|r| SELECTED.contains(&r.2.as_str())),
        "{res:?}"
    );
    // each host's tests ran under that host's grant alone: host-a only (resp. host-b only), timed none
    let verified = cx.a_files("verify-");
    assert_eq!(verified.len(), 1);
    let v: serde_json::Value = serde_json::from_slice(&fs::read(&verified[0]).unwrap()).unwrap();
    assert_eq!(v["host"], "host-a");
    assert_eq!(v["hosts"], serde_json::json!(["host-a"]));
    assert_eq!(v["timed"], "none");
    assert_eq!(v["shm"], "none");
    let here: Vec<PathBuf> = fs::read_dir(&cx.x.e.t)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("verify-")
        })
        .collect();
    assert!(!here.is_empty());
    for p in here {
        let v: serde_json::Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
        assert_eq!(v["host"], "host-b");
        assert_eq!(v["hosts"], serde_json::json!(["host-b"]));
        assert_eq!(v["timed"], "none");
        assert_ne!(v["grant"], serde_json::Value::Null);
    }
    // the test processes there ran under the lease (it is in their environment) and with the staged tree
    let env = fs::read_to_string(&cx.a_files("env-")[0]).unwrap();
    assert!(env.contains("LEO_LEASE="), "{env}");
    assert!(
        env.contains(&format!(
            "LEO_SOURCE_ROOT={}",
            cx.a_root().join("rev").display()
        )),
        "{env}"
    );
    // the capability is in no file of this stage: its work dir (events, report, logs, plans), host-a's stage dir and
    // its tests' dumps, the ssh sessions' argv records, the cargo log
    let mut files = walk(&cx.work);
    files.extend(walk(&cx.a_root()));
    files.extend(walk(&cx.x.pids));
    files.extend(cx.a_files(""));
    files.push(cx.x.e.t.join("cargo.log"));
    for p in files {
        let Ok(m) = fs::metadata(&p) else { continue };
        if m.len() > 4_000_000 {
            continue;
        }
        if let Ok(s) = fs::read_to_string(&p) {
            assert!(
                !s.contains("\"token\""),
                "{} holds a capability:\n{s}",
                p.display()
            );
            assert!(
                !s.contains("\"capability\""),
                "{} holds a capability:\n{s}",
                p.display()
            );
        }
    }
    cx.nothing_left();
    // the cost table learned the run
    let costs = fs::read_to_string(cx.x.e.t.join(".cache/leo/check/costs.json")).unwrap();
    assert!(!costs.contains("fx/doc"), "{costs}");

    // a share outside a grant, or under a grant of another scope, is refused before anything remote starts
    let plan = cx.work.join("share.json");
    let events = cx.work.join("again.events");
    let share = [
        CHECK,
        "share",
        "--plan",
        plan.to_str().unwrap(),
        "--chunk",
        "0",
        "--events",
        events.to_str().unwrap(),
    ];
    let o = run(cx.leo_check(&share[1..]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    let mut c =
        cx.x.acquire(&["--hosts", "host-b", "--timed", "none"], &share);
    c.env(
        "PATH",
        format!(
            "{}:{}:{SYS_PATH}",
            cx.x.e.t.join("fakebin").display(),
            cx.x.e.t.join("bin").display()
        ),
    );
    let o = run(c);
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    let ev = fs::read_to_string(&events).unwrap();
    assert!(!ev.contains("launching"), "{ev}");
    assert_eq!(ev.matches("\"refused\"").count(), 2, "{ev}");
    assert!(ev.contains("not [host-a] with none"), "{ev}");

    // under a host-a-only grant an offer claims once; a replay of it is refused and runs nothing
    let offer = cx.x.e.t.join("offer.pl");
    write_script(
        &offer,
        "#!/usr/bin/perl\nopen(my $s, '+<&=', 103) or die \"fd 103: $!\";\n$s->autoflush(1);\n\
         print $s \"{\\\"host\\\":0,\\\"claim_ms\\\":30000}\\n\";\nmy $r = <$s> // die 'no reply';\n\
         $r =~ /\"capability\":(\\{[^}]*\\})/ or die \"refused: $r\";\nprint \"$1\\n\";\n",
    );
    let t = cx.x.e.t.display().to_string();
    let exec = |n: &str| {
        format!(
            "env -u LEO_LEASE -u LEO_LEASE_OFFER HOME='{}' '{LEO}' lease-exec --host 0 -- sh -c 'echo ran' > '{t}/{n}.out' 2> '{t}/{n}.err'; echo $? >> '{t}/{n}.out'",
            cx.x.a.display()
        )
    };
    let script = format!(
        // the session stays open a moment (its end stops the command), as an ssh session does while it runs
        "cap=$(perl '{}') || exit 1\n{{ printf '%s\\n' \"$cap\"; sleep 2; }} | {}\nprintf '%s\\n' \"$cap\" | {}\n",
        offer.display(),
        exec("first"),
        exec("replay")
    );
    let o = run(cx.x.acquire(
        &["--hosts", "host-a", "--timed", "none"],
        &["/bin/sh", "-c", &script],
    ));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(
        fs::read_to_string(format!("{t}/first.out")).unwrap(),
        "ran\n0\n"
    );
    assert_eq!(
        fs::read_to_string(format!("{t}/replay.out")).unwrap(),
        "75\n"
    );
    assert!(
        fs::read_to_string(format!("{t}/replay.err"))
            .unwrap()
            .contains("nothing runs")
    );
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn coverage_equals_a_single_host_run() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({}), TWO, true);
    cx.seed();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(0), "{}\n{}", text(&o), cx.report());
    let dist = cx.results();
    assert!(
        dist.iter().any(|r| r.0 == "host-a") && dist.iter().any(|r| r.0 == "host-b"),
        "{dist:?}"
    );
    // Independently run the exact list on this host using libtest.
    let mut single = Vec::new();
    for (key, exe) in &cx.bins {
        let log = cx
            .work
            .join(format!("single-{}.log", key.replace('/', "_")));
        let o = Command::new(exe)
            .args(["--ignored", "--exact"])
            .args(SELECTED)
            .arg("--logfile")
            .arg(&log)
            .env_clear()
            .env("HOME", &cx.x.e.t)
            .env("PATH", SYS_PATH)
            .env("LEO_SOURCE_ROOT", &cx.ws)
            .env("LEO_TEST_MEM_AVAILABLE_BYTES", "200000000000")
            .current_dir(cx.ws.join("crates/fx"))
            .output()
            .unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let names = SELECTED.iter().map(|s| s.to_string()).collect();
        let recs = leo_check::logfile::parse(&fs::read_to_string(&log).unwrap(), &names).unwrap();
        for r in recs {
            single.push((key.clone(), r.name, r.outcome.word().to_string()));
        }
    }
    single.sort();
    let mut d: Vec<_> = dist.into_iter().map(|r| (r.1, r.2, r.3)).collect();
    d.sort();
    assert_eq!(d.len(), TWO.len() * SELECTED.len(), "{d:?}");
    assert_eq!(d, single);
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_remote_failure_fails_the_stage_naming_host_and_test() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({"fail": "a"}), TWO, true);
    cx.seed();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    let rep = cx.report();
    assert!(rep.contains("each run once: "), "{rep}");
    assert!(
        rep.contains("  failed on host-a: fx/test/b fixture_fail"),
        "{rep}"
    );
    assert!(
        String::from_utf8_lossy(&o.stdout).contains("== GPU tests on host-a, chunk 0 =="),
        "{}",
        text(&o)
    );
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_remote_abort_fails_the_stage_naming_host_and_missing_tests() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({"abort": "a"}), TWO, true);
    cx.seed();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(1), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    // the verified results are the evidence: no rerun replaces them
    assert!(!rep.contains("rerunning"), "{rep}");
    assert!(rep.contains("NOT each run once"), "{rep}");
    // (the report lists the first 20 by name; the aborted test is among them or the rest counted after them)
    assert!(
        rep.contains("  missing: fx/test/b ") && rep.contains(" (fx/test/b on host-a exited 134)"),
        "{rep}"
    );
    cx.nothing_left();
}

/// Starts a run whose host-a share sleeps, and waits until it does.
fn sleeping(cx: &Cx) -> Child {
    cx.seed();
    let c = spawn(cx.gpu_group());
    wait_a_file(cx, "sleeping-");
    c
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_disconnect_is_stopped_there_and_rerun_once_here() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({"sleep": "a"}), TWO, true);
    let mut c = sleeping(&cx);
    // the session's relay dies, as the ssh client would
    let relay = cx.x.ssh_pid("lease-exec");
    unsafe { libc::kill(relay, libc::SIGKILL) };
    let o = collect(&mut c, 120);
    assert_eq!(o.status.code(), Some(0), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(
        rep.contains("its stop there is confirmed; rerunning its"),
        "{rep}"
    );
    // a positive loss (the ssh client cut off) with a confirmed stop: rerun here exactly once, every test once
    assert!(
        rep.contains("check: host-a share lost (the ssh client ended by signal 9)"),
        "{rep}"
    );
    assert_eq!(rep.matches("rerunning").count(), 1, "{rep}");
    assert!(rep.contains("each run once"), "{rep}");
    assert!(cx.results().iter().all(|r| r.0 == "host-b"));
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_share_stopped_as_at_its_duration_is_lost_and_rerun() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({"sleep": "a"}), TWO, true);
    let mut c = sleeping(&cx);
    // acquire's --duration ends its command with SIGTERM: send that to the share
    let o = Command::new("ps")
        .args(["-A", "-o", "pid=,command="])
        .output()
        .unwrap();
    let want = format!(
        "{CHECK} share --plan {}",
        cx.work.join("share.json").display()
    );
    let pid: i32 = String::from_utf8_lossy(&o.stdout)
        .lines()
        .find_map(|l| {
            let (pid, cmd) = l.trim().split_once(' ')?;
            cmd.trim_start()
                .starts_with(&want)
                .then(|| pid.parse().ok())?
        })
        .expect("the share process");
    unsafe { libc::kill(pid, libc::SIGTERM) };
    let o = collect(&mut c, 120);
    assert_eq!(o.status.code(), Some(0), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(
        rep.contains("check: host-a share lost (signal 15)"),
        "{rep}"
    );
    assert!(rep.contains("each run once"), "{rep}");
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn an_interrupt_leaves_nothing_on_either_host() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({"sleep": "a"}), TWO, true);
    let mut c = sleeping(&cx);
    signal(&c, libc::SIGINT);
    let o = collect(&mut c, 120);
    assert_eq!(o.status.code(), Some(130), "{}", text(&o));
    assert!(
        cx.report().contains("check: interrupted by signal 2"),
        "{}",
        cx.report()
    );
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn doctored_results_fail_the_stage() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({"dup": "a"}), TWO, true);
    // one test thread: libtest writes no record of another test while the doctoring test writes its own
    cx.bin_env(1, "RUST_TEST_THREADS=1");
    cx.seed();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    let rep = cx.report();
    assert!(rep.contains("NOT each run once"), "{rep}");
    assert!(
        rep.contains("  run more than once: fx/test/b fixture_dup"),
        "{rep}"
    );
    assert!(
        rep.contains("  not in the manifest: fx/test/b fixture_not_a_test"),
        "{rep}"
    );
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_session_that_ends_otherwise_than_by_a_transport_loss_fails_the_stage() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({}), TWO, true);
    cx.seed();
    // 127: lease-exec could not start the helper; 1: the remote command failed; 0: it ended with no `done`
    for code in ["127", "1", "0"] {
        let mut c = cx.gpu_group();
        c.env("FAKE_SSH_EXIT", code);
        let o = run(c);
        assert_eq!(
            o.status.code(),
            Some(1),
            "{code}: {}\n{}",
            text(&o),
            cx.report()
        );
        let rep = cx.report();
        assert!(
            rep.contains(&format!(
                "check: host-a share ended without its results (the remote command exited {code} without a result)"
            )),
            "{code}: {rep}"
        );
        assert!(!rep.contains("rerunning"), "{code}: {rep}");
        assert!(
            rep.contains("not run (host-a's share ended without its results)"),
            "{code}: {rep}"
        );
        cx.nothing_left();
    }
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_finished_process_with_invalid_coverage_then_a_disconnect_fails_the_stage() {
    if in_fixture() {
        return;
    }
    // host-a's one chunk: the first executable exits 0 with doctored results, the second sleeps until the session dies
    let bins = [
        ("lib", "fx", 200.0),
        ("test", "b", 100.0),
        ("test", "c", 100.0),
    ];
    let cx = Cx::new(
        serde_json::json!({"dup": "a+first", "sleep": "a+second"}),
        &bins,
        true,
    );
    cx.bin_env(1, "LEO_FIXTURE_ROLE=first");
    cx.bin_env(1, "RUST_TEST_THREADS=1");
    cx.bin_env(2, "LEO_FIXTURE_ROLE=second");
    let mut c = sleeping(&cx);
    unsafe { libc::kill(cx.x.ssh_pid("lease-exec"), libc::SIGKILL) };
    let o = collect(&mut c, 120);
    assert_eq!(o.status.code(), Some(1), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(
        rep.contains("check: host-a share ended without its results (fx/test/b reported "),
        "{rep}"
    );
    assert!(!rep.contains("rerunning"), "{rep}");
    // the delivered evidence is kept: the doctored results show in the coverage
    assert!(
        rep.contains("  run more than once: fx/test/b fixture_dup"),
        "{rep}"
    );
    assert!(
        rep.contains("  not in the manifest: fx/test/b fixture_not_a_test"),
        "{rep}"
    );
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn an_admission_timeout_runs_the_share_here() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({}), TWO, true);
    cx.seed();
    // another lease holds host-a until told
    let (started, go) = (cx.x.e.t.join("started"), cx.x.e.t.join("go"));
    let hold = format!("touch '{}'; {}", started.display(), wait_for(&go));
    let mut other = spawn(cx.x.acquire(
        &["--hosts", "host-a", "--timed", "none"],
        &["/bin/sh", "-c", &hold],
    ));
    eventually("the other lease", || started.exists());
    let o = run_for(cx.gpu_group(), 200);
    fs::write(&go, "").unwrap();
    assert_eq!(wait_child(&mut other, Duration::from_secs(30)), Some(0));
    assert_eq!(o.status.code(), Some(0), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(
        rep.contains("check: host-a share not admitted (acquire exit 75"),
        "{rep}"
    );
    assert!(rep.contains("each run once"), "{rep}");
    assert!(cx.results().iter().all(|r| r.0 == "host-b"));
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_peer_out_of_step_is_not_dispatched() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({}), TWO, true);
    let rec = cx.x.a_state().join("install.txt");
    let text0 = fs::read_to_string(&rec).unwrap();
    let sha = text0
        .lines()
        .find(|l| l.starts_with("file leo "))
        .unwrap()
        .split(' ')
        .nth(2)
        .unwrap()
        .to_string();
    fs::write(&rec, text0.replace(&sha, &"0".repeat(64))).unwrap();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(text(&o).contains(
        "check: GPU tests run on this host only: host-a's leo (000000000000) is not this host's"
    ));
    assert!(cx.cargo_log().ends_with(LIST));
    assert!(
        !cx.a_root().exists(),
        "nothing created in host-a's stage dir"
    );
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn an_executable_the_audit_finds_stays_here() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(
        serde_json::json!({}),
        &[
            ("lib", "fx", 100.0),
            ("test", "b", 100.0),
            ("test", "c", 100.0),
        ],
        true,
    );
    // b's copy holds the fake workspace's path in its data (a string literal would put it there)
    let exe = &cx.bins[1].1;
    let mut b = fs::read(exe).unwrap();
    fs::remove_file(exe).unwrap();
    let at = b
        .windows(AUDIT_MARKER.len())
        .position(|w| w == AUDIT_MARKER.as_bytes())
        .unwrap();
    let path = format!("{}/tests/refs.lock", cx.ws.display());
    let mut patch = path.clone().into_bytes();
    patch.resize(AUDIT_MARKER.len(), b'_');
    b[at..at + patch.len()].copy_from_slice(&patch);
    fs::write(exe, &b).unwrap();
    fs::set_permissions(exe, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    assert!(
        Command::new("codesign")
            .args(["-s", "-", "-f"])
            .arg(exe)
            .output()
            .unwrap()
            .status
            .success()
    );
    cx.seed();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(0), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(
        rep.contains("kept on this host by the audit: fx/test/b:"),
        "{rep}"
    );
    assert!(rep.contains(&path), "{rep}");
    let res = cx.results();
    assert!(
        res.iter()
            .filter(|r| r.1 == "fx/test/b")
            .all(|r| r.0 == "host-b"),
        "{res:?}"
    );
    assert!(
        res.iter().any(|r| r.1 == "fx/test/c" && r.0 == "host-a"),
        "{res:?}"
    );
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn missing_or_corrupt_fixtures_fall_back() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({}), TWO, true);
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(
        text(&o).contains("check: GPU tests run on this host only: fixtures not ready on host-a: "),
        "{}",
        text(&o)
    );
    assert!(
        text(&o).contains("(missing)")
            && text(&o).contains("leo-check seed-fixtures --host host-a")
    );
    assert!(cx.cargo_log().ends_with(LIST));
    cx.seed();
    let f = walk(&cx.a_root().join("fixtures"))
        .into_iter()
        .find(|p| p.ends_with("sub/w.bin"))
        .unwrap();
    fs::write(&f, "a different size").unwrap();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(
        text(&o).contains("sub/w.bin changed since it was verified"),
        "{}",
        text(&o)
    );
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn low_memory_on_host_a_falls_back() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({"skip_gpu": "b"}), TWO, true);
    cx.seed();
    let mut c = cx.gpu_group();
    c.env("LEO_TEST_MEM_AVAILABLE_BYTES", "71000000000");
    let o = run(c);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(
        text(&o).contains(
            "check: GPU tests run on this host only: host-a has 71.0 GB available, below 72.0 GB (24 GB floor + 48 GB share peak)"
        ),
        "{}",
        text(&o)
    );
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn nested_runs_fall_back() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({"skip_gpu": "b"}), TWO, false);
    let mut c = cx.gpu_group();
    c.env("LEO_LEASE", "anything");
    let o = run(c);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(text(&o).contains(
        "check: GPU tests run on this host only: nested under a lease (LEO_LEASE is set)"
    ));
    // A caller already holds the timed-run lock exclusively.
    let _timed = leo_lock::LeaseFd::try_lock(
        &cx.x.e.state().join(leo_lock::TIMED_LOCK_FILE),
        leo_lock::Mode::Exclusive,
    )
    .unwrap()
    .unwrap();
    let mut c = cx.gpu_group();
    c.env("LEO_TIMED_LOCK", "held");
    let o = run(c);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(
        text(&o).contains("check: GPU tests run on this host only: under leoctl acquire (the timed-run lock is held exclusively)"),
        "{}",
        text(&o)
    );
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn uncertain_states_fail_closed() {
    if in_fixture() {
        return;
    }
    // no journal but a lease directory standing here: status says lease_host
    let cx = Cx::new(serde_json::json!({}), TWO, false);
    fs::create_dir_all(cx.x.e.state().join("lease")).unwrap();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(
        text(&o).contains("check: GPU tests not run: the lease epoch is lease_host"),
        "{}",
        text(&o)
    );
    assert!(
        cx.report().contains("coverage: none: no GPU test ran"),
        "{}",
        cx.report()
    );
    assert_eq!(cx.cargo_log(), "", "nothing ran");
    fs::remove_dir(cx.x.e.state().join("lease")).unwrap();
    // host-a cannot be reached: the peer is unknown
    let cx = Cx::new(serde_json::json!({}), TWO, true);
    write_script(
        &cx.cbin.join("ssh"),
        "#!/bin/sh\necho 'ssh: connect to host host-a: Connection refused' >&2\nexit 255\n",
    );
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(
        text(&o).contains("check: GPU tests not run: cannot probe host-a over ssh (exit 255)"),
        "{}",
        text(&o)
    );
    assert_eq!(cx.cargo_log(), "", "nothing ran");
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn the_remote_lane_runs_in_bounded_chunks_each_its_own_grant() {
    if in_fixture() {
        return;
    }
    let bins = [
        ("lib", "fx", 290.0),
        ("test", "b", 280.0),
        ("test", "c", 280.0),
        ("test", "d", 290.0),
    ];
    let cx = Cx::new(serde_json::json!({"verify": "a"}), &bins, true);
    cx.seed();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(0), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(rep.contains("2 chunks, admission wait"), "{rep}");
    for i in 0..2 {
        let ev = fs::read_to_string(cx.work.join(format!("share-{i}.events"))).unwrap();
        assert!(ev.contains("\"event\":\"done\""), "{ev}");
    }
    // one grant per chunk: two verifications, two grant ids
    let grants: std::collections::BTreeSet<String> = cx
        .a_files("verify-")
        .iter()
        .map(|p| {
            let v: serde_json::Value = serde_json::from_slice(&fs::read(p).unwrap()).unwrap();
            v["grant"].as_str().unwrap().to_string()
        })
        .collect();
    assert_eq!(grants.len(), 2, "{grants:?}");
    let res = cx.results();
    for k in ["fx/test/c", "fx/test/d"] {
        assert!(
            res.iter().filter(|r| r.1 == k).all(|r| r.0 == "host-a"),
            "{k}: {res:?}"
        );
    }
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn an_unconfirmed_remote_stop_fails_the_stage() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({"sleep": "a"}), TWO, true);
    let mut c = sleeping(&cx);
    // a process the record says holds the share there and that does not end (as a stuck lease-exec would)
    let mut stuck = Command::new("/bin/sleep").arg("120").spawn().unwrap();
    let pids = walk(&cx.a_root().join("rev"))
        .into_iter()
        .find(|p| p.ends_with("0/pids"))
        .unwrap();
    let start = leo_check::util::ProcId::of(stuck.id() as i32)
        .unwrap()
        .start;
    fs::OpenOptions::new()
        .append(true)
        .open(&pids)
        .unwrap()
        .write_all(
            format!(
                "{{\"role\":\"watch\",\"pid\":{},\"start\":{start}}}\n",
                stuck.id()
            )
            .as_bytes(),
        )
        .unwrap();
    unsafe { libc::kill(cx.x.ssh_pid("lease-exec"), libc::SIGKILL) };
    let o = collect(&mut c, 180);
    let _ = stuck.kill();
    let _ = stuck.wait();
    assert_eq!(o.status.code(), Some(1), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(
        rep.contains(&format!(
            "its stop there is unconfirmed (watch {})",
            stuck.id()
        )),
        "{rep}"
    );
    assert!(
        rep.contains("not run (host-a's share lost and its stop unconfirmed), 0 missing"),
        "{rep}"
    );
    assert!(
        rep.contains("  not run (host-a's share lost and its stop unconfirmed): fx/test/b "),
        "{rep}"
    );
}

/// The pid of this world's `leo-check share` process (its command line starts with the plan's path).
fn share_pid(cx: &Cx) -> i32 {
    let want = format!(
        "{CHECK} share --plan {}",
        cx.work.join("share.json").display()
    );
    let o = Command::new("ps")
        .args(["-A", "-o", "pid=,command="])
        .output()
        .unwrap();
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .find_map(|l| {
            let (pid, cmd) = l.trim().split_once(' ')?;
            cmd.trim_start()
                .starts_with(&want)
                .then(|| pid.parse().ok())?
        })
        .expect("the share process")
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn events_that_do_not_read_fail_the_stage() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({}), TWO, true);
    cx.seed();
    // the share cannot write its events (a directory stands at their path): whether it launched is unknown
    fs::create_dir_all(cx.work.join("share-0.events")).unwrap();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(1), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(
        rep.contains("check: host-a share in an unknown state (its events file does not read"),
        "{rep}"
    );
    assert!(
        rep.contains("not run (host-a's share in an unknown state)"),
        "{rep}"
    );
    assert!(!rep.contains("rerunning"), "{rep}");
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_delayed_launch_is_fenced_then_rerun_here() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({}), TWO, true);
    cx.seed();
    // the session to host-a is on its way (half-open) when the share is stopped, as at its duration
    let mut c = cx.gpu_group();
    c.env("FAKE_SSH_DELAY", "2");
    let mut c = spawn(c);
    let events = cx.work.join("share-0.events");
    eventually("launching", || {
        fs::read_to_string(&events).is_ok_and(|e| e.contains("launching"))
    });
    unsafe { libc::kill(share_pid(&cx), libc::SIGTERM) };
    let o = collect(&mut c, 180);
    assert_eq!(o.status.code(), Some(0), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(
        rep.contains(
            "check: host-a share lost (signal 15); its stop there is confirmed; rerunning"
        ),
        "{rep}"
    );
    assert!(rep.contains("each run once"), "{rep}");
    assert!(
        cx.results().iter().all(|r| r.0 == "host-b"),
        "{:?}",
        cx.results()
    );
    // the fence stands, and whatever the late session started there has ended
    assert!(
        walk(&cx.a_root().join("rev"))
            .iter()
            .any(|p| p.ends_with("0/stop"))
    );
    cx.nothing_left();
}

// Start after publication, with a fake nextest that reports a failed test. Use the
// real wrappers, grant, offer, remote verify, nested GPU holder and return channel.
fn routine_share(cx: &Cx, lost: bool) -> Command {
    use serde_json::json;
    let root = cx.a_root();
    let key = "b".repeat(64);
    let helper = "c".repeat(64);
    let rev = root.join("rev").join(&key);
    let run = rev.join("runs/123-4");
    for dir in [&root.join("bin"), &rev.join("tree"), &run] {
        fs::create_dir_all(dir).unwrap();
    }
    let exe = Path::new(CHECK).canonicalize().unwrap();
    fs::copy(&exe, root.join("bin").join(&helper)).unwrap();
    let ok = "1".repeat(64);
    let runner = "2".repeat(64);
    write_script(&root.join("bin").join(&ok), "#!/bin/sh\nexit 0\n");
    write_script(
        &root.join("bin").join(&runner),
        r#"#!/bin/sh
set -eu
test -n "$LEO_LEASE" && test -n "$LEO_GPU_LOCK_FD" || exit 4
while [ "$1" != --cargo-metadata ]; do shift; done
dir=$(dirname "$2")/check
mkdir "$dir"
echo '<testsuites><testcase name="fake"><failure/></testcase></testsuites>' >"$dir/junit.xml"
exit 100
"#,
    );
    let units: Vec<_> = [
        "leo-model",
        "warm-test-gpu",
        "prepare-test-fixtures",
        "cargo-nextest",
    ]
    .into_iter()
    .map(|name| {
        let sha = if name == "cargo-nextest" {
            &runner
        } else {
            &ok
        };
        json!({"key":name,"unit":name,"program":format!("bin/{sha}"),"args":[],
                "cwd":rev.join("tree"),"env":{},"names":[]})
    })
    .collect();
    let bins = json!({"rust-binaries":{"leo-model":{}}});
    fs::write(
        run.join("run.json"),
        json!({"key":key,"run":"123-4","host":"host-a",
        "leoctl":cx.x.e.bin("leoctl"), "chunks":[units],
        "routine":{"cargo":"{}","bins":bins.to_string(),"filter":"test(fake)"}})
        .to_string(),
    )
    .unwrap();
    let plan = cx.work.join("plan");
    fs::write(
        &plan,
        json!({"key":key,"run":"123-4","host":"host-a","rank":0,"alias":"host-a",
        "leo":cx.x.e.bin("leo"),"root":root,"self_sha":helper,"durations":[300],
        "local":"host-b","routine":true})
        .to_string(),
    )
    .unwrap();
    let tools = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools");
    let mut cmd = cx.with_env("perl");
    cmd.arg(tools.join("check-lock.pl"))
        .arg(cx.x.e.state().join("check.lock"))
        .arg("perl")
        .arg(tools.join("timed-lock.pl"))
        .arg(cx.x.e.state().join("timed.lock"))
        .args(["/bin/sh", "-c"])
        .arg(format!(
            "touch held; {}; exec \"$0\" \"$@\"",
            wait_for(&cx.x.e.t.join("go"))
        ))
        .arg(&exe)
        .args([
            "leoctl",
            "acquire",
            "--check-share",
            "--hosts",
            "host-a",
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
        .arg(plan)
        .args(["--chunk", "0", "--events"])
        .arg(cx.work.join("events"));
    if lost {
        cmd.env("FAKE_SSH_EXIT", "255");
    }
    cmd
}

#[test]
#[ignore = "check-long: exercises the routine check wrappers, fake peer and a queued timed lease"]
fn routine_share_passes_only_while_the_timed_run_waits_for_the_check_long() {
    if in_fixture() {
        return;
    }
    for lost in [false, true] {
        let cx = Cx::new(serde_json::json!({}), TWO, true);
        let mut check = spawn(routine_share(&cx, lost));
        eventually("both check locks", || cx.x.e.t.join("held").exists());
        let mut waiter =
            spawn(cx.x.acquire(&["--hosts", "all", "--timed", "exclusive"], &["true"]));
        eventually("the timed run is waiting", || {
            cx.x.status()["lease_queue"]
                .as_array()
                .is_some_and(|q| !q.is_empty())
        });
        fs::write(cx.x.e.t.join("go"), "").unwrap();
        let output = collect(&mut check, 20);
        let events = leo_check::share::read_events(&cx.work.join("events")).unwrap();
        assert_eq!(
            output.status.code(),
            Some(if lost { 3 } else { 0 }),
            "{} {events:?}",
            text(&output)
        );
        let end = events.last().unwrap();
        if lost {
            assert_eq!(end["event"], "lost", "{events:?}");
        } else {
            assert_eq!(end["result"]["Finished"]["code"], 100, "{events:?}");
        }
        assert_eq!(wait_child(&mut waiter, Duration::from_secs(15)), Some(0));
        cx.nothing_left();
    }
}

#[test]
#[ignore = "check-long: routine peer memory decisions under the fake grant"]
fn routine_memory_refusal_only_returns_unstarted_tests_long() {
    if in_fixture() {
        return;
    }
    for launched in [false, true] {
        let cx = Cx::new(serde_json::json!({}), TWO, true);
        let mut cmd = routine_share(&cx, false);
        fs::write(cx.x.e.t.join("go"), "").unwrap();
        if launched {
            // Simulate a test process recording its refusal under the holder.
            write_script(
                &cx.a_root().join("bin").join("2".repeat(64)),
                "#!/bin/sh\necho 'memory short (another process)' >\"$HOME/.local/state/leo/gpu.lock.short\"\nexit 75\n",
            );
        } else {
            cmd.env("LEO_TEST_MEM_AVAILABLE_BYTES", "0");
        }
        let output = run_for(cmd, 20);
        let events = leo_check::share::read_events(&cx.work.join("events")).unwrap();
        assert!(output.status.success(), "{} {events:?}", text(&output));
        let result = &events.last().unwrap()["result"];
        if launched {
            assert_eq!(result["Finished"]["code"], 75, "{events:?}");
            assert!(
                result["Finished"]["log"]
                    .as_str()
                    .unwrap()
                    .contains("memory short")
            );
        } else {
            assert!(
                result["Local"]["why"]
                    .as_str()
                    .is_some_and(|s| s.contains("slot")),
                "{events:?}"
            );
        }
        cx.nothing_left();
    }
}

#[test]
#[ignore = "check-long: stage the pinned routine runner and confirm a lost fake share"]
fn routine_recovers_a_lost_connection_only_after_an_independent_stop_long() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({}), TWO, true);
    // Fake only the residency hint: use the harness's actual epoch and grants.
    let mut status = cx.x.status();
    status["event"] = serde_json::json!("status");
    status["segments"] = serde_json::json!(["host-a", "host-b"].map(|host| serde_json::json!({
        "host":host,"epoch":status["epoch"]["id"],"live":true,"error":null,"generation":"fixture"})));
    fs::write(cx.x.e.t.join("status"), status.to_string()).unwrap();
    let fake = format!(
        r#"#!/bin/bash
case "$*" in
  '--json status') cat "$HOME/status"; exit;;
  '--json segment') echo '{{"event":"segment","state":"resident"}}'; exit;;
esac
LEO_TEST_EXE='{}'
{}"#,
        LEO, FAKE_RANK
    );
    write_exe(&cx.x.e.bin("leo"), &fake);
    cx.x.e.write_record();
    cx.x.e.write_record_in(&cx.x.a);
    cx.seed();
    let tools = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools");
    let store = cx.ws.join("target/nextest/check");
    let debug = cx.ws.join("target/debug");
    fs::create_dir_all(debug.join("examples")).unwrap();
    fs::create_dir_all(&store).unwrap();
    fs::create_dir(cx.ws.join(".config")).unwrap();
    fs::write(cx.ws.join(".config/nextest.toml"), "").unwrap();
    // A disconnected launch never executes any of the test inputs. They still
    // have to be real, auditable Mach-O files, pinned and staged by the runner.
    for path in [
        debug.join("leo-check"),
        debug.join("examples/prepare-test-fixtures"),
        debug.join("examples/warm-test-gpu"),
        cx.cbin.join("cargo-nextest"),
    ] {
        fs::copy(CHECK, path).unwrap();
    }
    fs::write(store.join("cargo.json"), "{}").unwrap();
    fs::write(
        store.join("bins.json"),
        serde_json::json!({"rust-binaries":{"leo-model":{"kind":"lib","binary-path":cx.bins[0].1}}}).to_string(),
    )
    .unwrap();
    for step in ["--pin-tree", "--pin-build"] {
        let mut pin = cx.with_env("python3");
        pin.current_dir(&cx.ws)
            .arg(tools.join("check-stage.py"))
            .arg(step)
            .arg(&cx.work)
            .arg(&store);
        let out = run_for(pin, 15);
        assert!(out.status.success(), "{}", text(&out));
    }
    fs::write(cx.work.join("filter"), "test(fake)").unwrap();
    fs::create_dir(cx.work.join("preparing")).unwrap();
    let mut cmd = cx.with_env("perl");
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("NEXTEST_") {
            cmd.env_remove(k);
        }
    }
    cmd.current_dir(&cx.ws)
        .env_remove("LEO_TEST_EXE")
        .env("FAKE_SSH_EXIT", "255")
        .arg(tools.join("check-lock.pl"))
        .arg(cx.x.e.state().join("check.lock"))
        .arg("perl")
        .arg(tools.join("timed-lock.pl"))
        .arg(cx.x.e.state().join("timed.lock"))
        .arg(cx.work.join("leo-check"))
        .args(["routine", "--store"])
        .arg(&store)
        .arg("--work")
        .arg(&cx.work);
    let out = run_for(cmd, 45);
    assert!(out.status.success(), "{}", text(&out));
    let why = fs::read_to_string(cx.work.join("local")).unwrap();
    assert!(
        why.contains("share lost") && why.contains("stop confirmed"),
        "{why}: {}",
        text(&out)
    );
    assert!(!cx.work.join("junit.xml").exists());
    cx.nothing_left();
}
#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_queued_timed_exclusive_run_bounds_both_grants_and_this_host_runs_as_today() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({}), TWO, true);
    cx.seed();
    let t = cx.x.e.t.clone();
    let (held, go) = (t.join("held"), t.join("go"));
    // a check holds the timed-run lock shared (tools/timed-lock.pl, as tools/check.sh does) ...
    let tools = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/timed-lock.pl");
    let g = cx.gpu_group();
    let mut inner = vec![
        format!(
            "touch '{}'; {}; exec \"$0\" \"$@\"",
            held.display(),
            wait_for(&go)
        ),
        CHECK.to_string(),
    ];
    inner.extend(g.get_args().map(|a| a.to_string_lossy().into_owned()));
    let mut c = cx.with_env("perl");
    c.arg(&tools)
        .arg(cx.x.e.state().join("timed.lock"))
        .arg("/bin/sh")
        .arg("-c")
        .args(&inner);
    let mut check = spawn(c);
    eventually("the check's timed lock", || held.exists());
    // ... and a timed-exclusive run on every host queues first: it waits for the check, the check's grants for it
    let mut waiter = spawn(cx.x.cmd(&[
        "acquire",
        "--timeout",
        "300",
        "--duration",
        "60",
        "--",
        "true",
    ]));
    eventually("the queued run", || {
        cx.x.status()["lease_queue"]
            .as_array()
            .is_some_and(|q| !q.is_empty())
    });
    fs::write(&go, "").unwrap();
    let o = collect(&mut check, 300);
    assert_eq!(o.status.code(), Some(0), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(
        rep.contains("check: host-a share not admitted (acquire exit 75"),
        "{rep}"
    );
    assert!(
        rep.contains("check: host-b grant not admitted (acquire exit 75")
            && rep.contains(
                "running this host's tests through its GPU test lock, as a single-host check does"
            ),
        "{rep}"
    );
    assert!(rep.contains("each run once"), "{rep}");
    assert!(cx.results().iter().all(|r| r.0 == "host-b"));
    // the queued run gets its turn once the check is over
    assert_eq!(wait_child(&mut waiter, Duration::from_secs(120)), Some(0));
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn test_overrides_cross_remapped_or_keep_the_executable_here() {
    if in_fixture() {
        return;
    }
    let bins = [
        ("lib", "fx", 100.0),
        ("test", "b", 100.0),
        ("test", "c", 100.0),
    ];
    let cx = Cx::new(serde_json::json!({"env": "a"}), &bins, true);
    cx.bin_env(
        1,
        &format!(
            "LEO_TOKENIZER_JSON={}",
            cx.ws.join("tests/tok.json").display()
        ),
    );
    cx.bin_env(2, "LEO_TOKENIZER_JSON=/nonexistent/tok.json");
    cx.seed();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(0), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(
        rep.contains("kept on this host by the audit: fx/test/c: LEO_TOKENIZER_JSON=/nonexistent/tok.json names a path"),
        "{rep}"
    );
    let res = cx.results();
    assert!(
        res.iter()
            .filter(|r| r.1 == "fx/test/c")
            .all(|r| r.0 == "host-b"),
        "{res:?}"
    );
    assert!(
        res.iter().any(|r| r.1 == "fx/test/b" && r.0 == "host-a"),
        "{res:?}"
    );
    // host-a's tests saw the same override, in the staged tree
    let env = fs::read_to_string(&cx.a_files("env-")[0]).unwrap();
    let want = format!("LEO_TOKENIZER_JSON={}", cx.a_root().join("rev").display());
    assert!(
        env.lines()
            .any(|l| l.starts_with(&want) && l.ends_with("/tree/tests/tok.json")),
        "{env}"
    );
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_second_run_restages_what_does_not_verify() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({}), TWO, true);
    cx.seed();
    // the same plan both times (the first run's measured costs would keep everything here)
    let costs_path = cx.x.e.t.join(".cache/leo/check/costs.json");
    let costs = fs::read(&costs_path).unwrap();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(0), "{}\n{}", text(&o), cx.report());
    // between runs, host-a's copy of the test executable and a staged tree file change under the same names
    let bin = cx
        .a_root()
        .join("bin")
        .join(sha_hex(&fs::read(&cx.bins[1].1).unwrap()));
    let mut b = fs::read(&bin).unwrap();
    let at = b
        .windows(AUDIT_MARKER.len())
        .position(|w| w == AUDIT_MARKER.as_bytes())
        .unwrap();
    b[at] = b'L';
    fs::write(&bin, &b).unwrap();
    let tree_file = walk(&cx.a_root().join("rev"))
        .into_iter()
        .find(|p| p.ends_with("tree/tests/refs.lock"))
        .unwrap();
    fs::write(&tree_file, "# changed\n").unwrap();
    fs::write(&costs_path, &costs).unwrap();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(0), "{}\n{}", text(&o), cx.report());
    assert!(cx.report().contains("each run once"), "{}", cx.report());
    // both were sent again and verified: the executable holds its bytes, the tree its file
    assert_eq!(
        sha_hex(&fs::read(&bin).unwrap()),
        sha_hex(&fs::read(&cx.bins[1].1).unwrap())
    );
    let staged = walk(&cx.a_root().join("rev"))
        .into_iter()
        .find(|p| p.ends_with("tree/tests/refs.lock"))
        .unwrap();
    assert_eq!(
        fs::read(&staged).unwrap(),
        fs::read(cx.ws.join("tests/refs.lock")).unwrap()
    );
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_lease_refused_on_host_a_fails_the_stage() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({}), TWO, true);
    cx.seed();
    // host-a cannot verify the lease there (its leo.toml is gone): an authority failure, not a transport loss
    fs::remove_file(cx.x.a.join(".config/leo/leo.toml")).unwrap();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(1), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(
        rep.contains("check: host-a share ended without its results (refused there:"),
        "{rep}"
    );
    assert!(!rep.contains("rerunning"), "{rep}");
    assert!(
        rep.contains("not run (host-a's share ended without its results)"),
        "{rep}"
    );
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_failed_process_then_a_disconnect_fails_the_stage_with_its_evidence() {
    if in_fixture() {
        return;
    }
    // two executables in host-a's one chunk: the first fails and reports, the second sleeps until the session dies
    let bins = [
        ("lib", "fx", 200.0),
        ("test", "b", 100.0),
        ("test", "c", 100.0),
    ];
    let cx = Cx::new(
        serde_json::json!({"fail": "a+first", "sleep": "a+second"}),
        &bins,
        true,
    );
    cx.bin_env(1, "LEO_FIXTURE_ROLE=first");
    cx.bin_env(2, "LEO_FIXTURE_ROLE=second");
    let mut c = sleeping(&cx);
    unsafe { libc::kill(cx.x.ssh_pid("lease-exec"), libc::SIGKILL) };
    let o = collect(&mut c, 120);
    assert_eq!(o.status.code(), Some(1), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(
        rep.contains(
            "share ended without its results (fx/test/b exited 101 before the session ended)"
        ),
        "{rep}"
    );
    assert!(!rep.contains("rerunning"), "{rep}");
    // the delivered failure is kept and named; the rest of the chunk is attributed to the failure
    assert!(
        rep.contains("  failed on host-a: fx/test/b fixture_fail"),
        "{rep}"
    );
    // the sleeping process was cut off with the session and its record never came back: its tests are attributed to
    // the failure, not rerun
    assert!(
        rep.contains("  not run (host-a's share ended without its results): fx/test/c "),
        "{rep}"
    );
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_process_ended_by_a_signal_then_one_that_completed_then_a_disconnect_fails_the_stage() {
    if in_fixture() {
        return;
    }
    // host-a's one chunk: b ends by SIGKILL (137) and reports it, c completes, d sleeps until the session is cut off
    let bins = [
        ("lib", "fx", 300.0),
        ("test", "b", 100.0),
        ("test", "c", 100.0),
        ("test", "d", 100.0),
    ];
    let cx = Cx::new(
        serde_json::json!({"kill": "a+first", "sleep": "a+third"}),
        &bins,
        true,
    );
    cx.bin_env(1, "LEO_FIXTURE_ROLE=first");
    cx.bin_env(3, "LEO_FIXTURE_ROLE=third");
    let mut c = sleeping(&cx);
    unsafe { libc::kill(cx.x.ssh_pid("lease-exec"), libc::SIGKILL) };
    let o = collect(&mut c, 120);
    assert_eq!(o.status.code(), Some(1), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(
        rep.contains(
            "check: host-a share ended without its results (fx/test/b exited 137 before the session ended)"
        ),
        "{rep}"
    );
    assert!(!rep.contains("rerunning"), "{rep}");
    // the delivered 137 and the completed process are both kept as results; d never reported
    assert!(
        rep.contains("    fx/test/b ") && rep.contains("exit 137"),
        "{rep}"
    );
    assert!(rep.contains("    fx/test/c "), "{rep}");
    assert!(
        rep.contains("  not run (host-a's share ended without its results): fx/test/d "),
        "{rep}"
    );
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_process_ended_by_sigterm_as_the_session_ends_fails_the_stage() {
    if in_fixture() {
        return;
    }
    // b reports a 143 (as a session's end would make it), and the session is cut off right after, while c sleeps:
    // a 143 cannot be told from the session's own, so it is evidence, never erased by the disconnect
    let bins = [
        ("lib", "fx", 200.0),
        ("test", "b", 100.0),
        ("test", "c", 100.0),
    ];
    let cx = Cx::new(
        serde_json::json!({"term": "a+first", "sleep": "a+second"}),
        &bins,
        true,
    );
    cx.bin_env(1, "LEO_FIXTURE_ROLE=first");
    cx.bin_env(2, "LEO_FIXTURE_ROLE=second");
    let mut c = sleeping(&cx);
    unsafe { libc::kill(cx.x.ssh_pid("lease-exec"), libc::SIGKILL) };
    let o = collect(&mut c, 120);
    assert_eq!(o.status.code(), Some(1), "{}\n{}", text(&o), cx.report());
    let rep = cx.report();
    assert!(
        rep.contains(
            "check: host-a share ended without its results (fx/test/b exited 143 before the session ended)"
        ),
        "{rep}"
    );
    assert!(!rep.contains("rerunning"), "{rep}");
    cx.nothing_left();
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn a_local_payload_changed_after_a_warm_run_is_not_hidden_by_host_a() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({}), TWO, true);
    cx.seed();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(0), "{}\n{}", text(&o), cx.report());
    // host-a's store stays warm and intact; this host's payload changes (same size), then goes
    let payload = walk(&cx.x.e.data().join("primer"))
        .into_iter()
        .find(|p| p.ends_with("ref.bin"))
        .unwrap();
    fs::write(&payload, "REF").unwrap();
    let o = run(cx.gpu_group());
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(
        text(&o).contains("check: GPU tests run on this host only: fixture primer/")
            && text(&o).contains("ref.bin does not match its MANIFEST.sha256 here"),
        "{}",
        text(&o)
    );
    assert!(cx.cargo_log().ends_with(LIST));
    fs::remove_file(&payload).unwrap();
    let o = run(cx.gpu_group());
    assert!(
        text(&o).contains("check: GPU tests run on this host only: fixture primer/"),
        "{}",
        text(&o)
    );
    assert!(cx.cargo_log().ends_with(LIST));
}

#[test]
#[ignore = "check-long: exercises the distributed runner with a fake peer and real leases"]
fn the_installed_executables_are_checked_not_only_their_records() {
    if in_fixture() {
        return;
    }
    let cx = Cx::new(serde_json::json!({}), TWO, true);
    cx.seed();
    let fallback = |want: &str| {
        let o = run(cx.gpu_group());
        assert_eq!(o.status.code(), Some(0), "{}", text(&o));
        assert!(
            text(&o).contains(&format!("check: GPU tests run on this host only: {want}")),
            "{}",
            text(&o)
        );
        assert!(cx.cargo_log().ends_with(LIST), "{}", cx.cargo_log());
        assert!(
            !cx.work.join("share.json").exists(),
            "nothing was dispatched"
        );
    };
    // another leoctl first on PATH, the same records
    let leo = cx.x.e.bin("leo");
    fs::copy(&leo, cx.cbin.join("leoctl")).unwrap();
    fallback("the leoctl on PATH");
    fs::remove_file(cx.cbin.join("leoctl")).unwrap();
    // host-a's own install changed after its sync: its record still equals this host's
    let a_leo = cx.x.a.join("bin/leo");
    fs::create_dir_all(a_leo.parent().unwrap()).unwrap();
    fs::copy(&leo, &a_leo).unwrap();
    let rec = cx.x.a_state().join("install.txt");
    let original = fs::read_to_string(&rec).unwrap();
    fs::write(
        &rec,
        original.replace(
            &format!(" {}\n", leo.display()),
            &format!(" {}\n", a_leo.display()),
        ),
    )
    .unwrap();
    fs::OpenOptions::new()
        .append(true)
        .open(&a_leo)
        .unwrap()
        .write_all(b"\n# changed\n")
        .unwrap();
    fallback("host-a's installed leo (");
    fs::write(&rec, &original).unwrap();
    // this host's install changed after its sync
    fs::OpenOptions::new()
        .append(true)
        .open(&leo)
        .unwrap()
        .write_all(b"\n# changed\n")
        .unwrap();
    fallback("this host's installed leo (");
}
