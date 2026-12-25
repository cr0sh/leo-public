//! `leoctl run|stop|sync` on one Mac, in the harness of `tests/common` (temp HOME, fake ssh,
//! ifconfig, sysctl and leo-rank).

mod common;
#[path = "common/lease_fx.rs"]
mod lease_fx;

use lease_fx::{Lx, finish, is_free, run as run_command, spawn, wait_for};

use common::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

#[test]
fn missing_en4_alias_exits_5_before_any_run_dir_under_a_lease() {
    let mut x = Lx::new();
    let e = &x.e;
    fs::write(e.config_path(), leo_toml("192.0.2.2", 1)).unwrap();
    e.write_record();
    e.write_record_in(&x.a);
    x.begin();
    let e = &x.e;
    let o = run_command(x.launch(&["ok"]));
    assert_eq!(o.status.code(), Some(5), "{}", text(&o));
    assert!(text(&o).contains("missing en4 alias"), "{}", text(&o));
    assert!(e.runs().is_empty());
    assert!(!e.state().join("launch.json").exists());
    assert!(!x.a_state().join("runs").exists());
}

#[test]
#[ignore = "check-long: launches rank, forward or install subprocesses through the CLI"]
fn observability_ports_are_forwarded_over_rank_0s_ssh_under_a_lease_long() {
    let mut x = Lx::new();
    x.begin();
    let e = &x.e;
    // loopback collectors on closed ports: the forwards are recorded, the exports fail quietly
    let toml = e.config_path();
    let mut cfg = fs::read_to_string(&toml).unwrap();
    cfg += "[observability]\notlp_endpoint = \"http://127.0.0.1:9/v1/traces\"\n\
            clickhouse_url = \"http://127.0.0.1:7/\"\n";
    fs::write(&toml, cfg).unwrap();
    // a config edited since the sync is refused until the record is renewed
    let o = run_command(x.launch(&["ok"]));
    assert_eq!(o.status.code(), Some(4), "{}", text(&o));
    assert!(
        text(&o).contains(&format!("{} on host-a has size", toml.display())),
        "{}",
        text(&o)
    );
    assert!(
        text(&o).contains("changed since the last `leoctl sync`; run `leoctl sync`"),
        "{}",
        text(&o)
    );
    e.write_record();
    e.write_record_in(&x.a);
    let mut launch = x.acquire(&[], &[leoctl(), "run", "--label", "obs", "--", "ok"]);
    launch.env_remove("LEO_CLICKHOUSE_PASSWORD");
    let o = run_command(launch);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    // The transcript uses the PTY form even though the scoped launch uses lease-exec.
    let cmd = fs::read_to_string(e.runs()[0].join("command.txt")).unwrap();
    assert!(
        cmd.contains(
            " -R 127.0.0.1:9:127.0.0.1:9 -R 127.0.0.1:7:127.0.0.1:7 -- host-a /bin/bash -c"
        ),
        "{cmd}"
    );
    // rank 1 is local: no ssh, no forward
    assert_eq!(cmd.matches(" -R ").count(), 2, "{cmd}");
}

#[test]
fn run_ok_sets_the_env_and_writes_the_run_dir_under_a_lease() {
    let mut x = Lx::new();
    x.begin();
    let e = &x.e;
    let mut launch = x.acquire(
        &[],
        &[leoctl(), "run", "--json", "--label", "t", "--", "ok", "x y"],
    );
    launch.env("TZ", "Etc/GMT-3");
    // MLX selects ring by presence, even when the inherited value is empty.
    launch.env("JACCL_RING", "").env("MLX_JACCL_RING", "1");
    let o = run_command(launch);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let runs = e.runs();
    assert_eq!(runs.len(), 1);
    let run = &runs[0];
    assert!(run.file_name().unwrap().to_str().unwrap().ends_with("Z-t"));
    for r in 0..2 {
        let dir = run.join(format!("rank{r}"));
        let log = fs::read_to_string(dir.join("log")).unwrap();
        let ibv = dir.join("ibv_devices.json");
        let rank_dir = if r == 0 {
            x.a_state()
                .join("runs")
                .join(run.file_name().unwrap())
                .join("rank0")
        } else {
            dir
        };
        for want in [
            "args: ok x y\n".to_string(),
            format!("MLX_RANK={r}\n"),
            "MLX_JACCL_COORDINATOR=192.0.2.1:18082\n".into(),
            format!(
                "MLX_IBV_DEVICES={}\n",
                rank_dir.join("ibv_devices.json").display()
            ),
            "MLX_METAL_FAST_SYNCH=1\n".into(),
            "MLX_MAX_OPS_PER_BUFFER=32\n".into(),
            "MLX_MAX_MB_PER_BUFFER=512\n".into(),
            format!("LEO_RUN_DIR={}\n", rank_dir.display()),
            format!("LEO_CONFIG={}\n", e.config_path().display()),
            // the launcher's home, for rank 0's hf_snapshot (its directory: below)
            format!("LEO_LOCK_HOST_HOME={}\n", e.t.display()),
            // the launcher's zone; run passes no --throttle (args above end at "x y")
            "TZ=Etc/GMT-3\n".into(),
        ] {
            assert!(log.contains(&want), "rank {r} log lacks {want:?}:\n{log}");
        }
        for name in ["JACCL_RING", "MLX_JACCL_RING"] {
            let prefix = format!("{name}=");
            assert!(
                !log.lines().any(|line| line.starts_with(&prefix)),
                "rank {r} inherited {name}:\n{log}"
            );
        }
        let cwd = log
            .lines()
            .find_map(|l| l.strip_prefix("LEO_LOCK_HOST_CWD="))
            .unwrap_or_else(|| panic!("rank {r} log lacks LEO_LOCK_HOST_CWD:\n{log}"));
        assert_eq!(
            fs::canonicalize(cwd).unwrap(),
            fs::canonicalize(&e.t).unwrap()
        );
        assert_eq!(
            fs::read_to_string(&ibv).unwrap(),
            "[[null,\"rdma_en4\"],[\"rdma_en4\",null]]\n"
        );
    }
    let cmd = fs::read_to_string(run.join("command.txt")).unwrap();
    assert!(cmd.contains("--- rank 0 on host-a (ssh -tt"), "{cmd}");
    assert!(
        cmd.contains("MLX_JACCL_COORDINATOR=192.0.2.1:18082"),
        "{cmd}"
    );
    let at = e.state().join("install.txt");
    let at_a = x.a_state().join("install.txt");
    let rec_a = fs::read_to_string(&at_a).unwrap();
    let rec = e.record_text();
    assert_eq!(
        fs::read_to_string(run.join("install.txt")).unwrap(),
        format!(
            "--- host-a ({})\n{rec_a}--- host-b ({})\n{rec}",
            at_a.display(),
            at.display()
        )
    );
    let st: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(run.join("status.json")).unwrap()).unwrap();
    assert_eq!(st["phase"], "exited");
    assert_eq!(st["exit_code"], 0);
    assert_eq!(st["throttle"], "none");
    assert!(st["quiet_state"].is_null());
    assert_eq!(st["argv"], serde_json::json!(["ok", "x y"]));
    assert_eq!(st["ranks"][0]["exit_code"], 0);
    assert_eq!(st["ranks"][1]["local"], true);
    for r in 0..2 {
        assert_eq!(st["ranks"][r]["iogpu_disable_wired_collector"], "1");
    }
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!err.contains(" WARN "), "{}", text(&o));
    assert_eq!(e.status(), st);
    assert!(err.contains("[launch] exit 0 after "), "{}", text(&o));
    // stdout: the two events only
    let (ev, names) = events(&o);
    assert_eq!(names, ["started", "exited"], "{}", text(&o));
    let run_dir = run.display().to_string();
    assert_eq!(ev[0]["run_dir"], run_dir);
    assert_eq!(ev[0]["label"], "t");
    assert_eq!(ev[0]["kind"], "run");
    assert!(
        err.contains(&format!("[launch] {run_dir}\n")),
        "{}",
        text(&o)
    );
    let x = &ev[1];
    assert_eq!(x["run_dir"], run_dir);
    assert_eq!(x["label"], "t");
    assert_eq!(x["kind"], "run");
    assert_eq!(x["exit_code"], 0);
    assert_eq!(x["phase"], "exited");
    assert!(x["elapsed_s"].as_f64().unwrap() >= 0.0, "{x}");
    assert_eq!(
        x["ranks"],
        serde_json::json!([
            {"rank": 0, "host": "host-a", "local": false, "exit_code": 0},
            {"rank": 1, "host": "host-b", "local": true, "exit_code": 0},
        ])
    );
}

#[test]
fn rdma_dev_override_lists_both_devices_per_cell_under_a_lease() {
    let mut x = Lx::new();
    x.begin();
    let e = &x.e;
    let o = run_command(x.acquire(
        &[],
        &[
            leoctl(),
            "run",
            "--rdma-dev",
            "rdma_en4,rdma_en3",
            "--",
            "ok",
        ],
    ));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    // without --json, nothing on stdout
    assert!(o.stdout.is_empty(), "{}", text(&o));
    let run = &e.runs()[0];
    for r in 0..2 {
        assert_eq!(
            fs::read_to_string(run.join(format!("rank{r}/ibv_devices.json"))).unwrap(),
            "[[null,[\"rdma_en4\",\"rdma_en3\"]],[[\"rdma_en4\",\"rdma_en3\"],null]]\n"
        );
    }
    let o = run_command(x.acquire(
        &[],
        &[leoctl(), "run", "--rdma-dev", "rdma_en4,", "--", "ok"],
    ));
    assert_ne!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(e.runs().len(), 1);
}

#[test]
fn wired_collector_on_warns_and_the_run_goes_on_under_a_lease() {
    let mut x = Lx::new();
    x.begin();
    let e = &x.e;
    let mut launch = x.launch(&["ok"]);
    launch.env("FAKE_COLLECTOR", "0");
    let o = run_command(launch);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    for h in ["host-a", "host-b"] {
        let want = format!("[launch] iogpu.disable_wired_collector is \"0\" on {h}");
        assert!(text(&o).contains(&want), "{want:?}: {}", text(&o));
    }
    let st = e.status();
    assert_eq!(st["phase"], "exited");
    for r in 0..2 {
        assert_eq!(st["ranks"][r]["iogpu_disable_wired_collector"], "0");
    }
}

#[test]
fn a_jaccl_failure_stops_the_other_rank_under_a_lease() {
    let mut x = Lx::new();
    x.begin();
    let e = &x.e;
    let t0 = Instant::now();
    let o = run_command(x.acquire(&[], &[leoctl(), "run", "--json", "--", "fail6-0"]));
    assert_eq!(o.status.code(), Some(6), "{}", text(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("[launch] rank 0 exited 6 (JACCL failure)"),
        "{}",
        text(&o)
    );
    assert!(t0.elapsed() < Duration::from_secs(10), "{:?}", t0.elapsed());
    assert_eq!(e.ranks_left(), "");
    let st = e.status();
    assert_eq!(st["phase"], "stopped");
    assert_eq!(st["exit_code"], 6);
    assert_eq!(st["ranks"][0]["exit_code"], 6);
    assert_eq!(st["ranks"][1]["exit_code"], 143);
    let (ev, names) = events(&o);
    assert_eq!(names, ["started", "exited"], "{}", text(&o));
    assert_eq!(ev[1]["exit_code"], 6);
    assert_eq!(ev[1]["phase"], "stopped");
    assert_eq!(ev[1]["ranks"][0]["exit_code"], 6);
    assert_eq!(ev[1]["ranks"][1]["exit_code"], 143);
}

#[test]
#[ignore = "check-long: stops a two-rank run from another command in the same lease"]
fn stop_ends_a_live_run_and_a_second_run_is_refused_under_a_lease_long() {
    let mut x = Lx::new();
    x.begin();
    let e = &x.e;
    let go = e.t.join("go");
    let script = format!(
        r#"
"$1" run -- sleep >&2 &
live=$!
{}
"$1" run -- ok >second.out 2>&1
echo "$?" >second.code
"$1" --json stop
echo "$?" >stop.code
wait "$live"
"#,
        wait_for(&go)
    );
    let acq = spawn(x.cmd(&[
        "acquire",
        "--timeout",
        "30",
        "--duration",
        "20",
        "--",
        "/bin/bash",
        "-c",
        &script,
        "launch",
        leoctl(),
    ]));
    e.wait_phase("running");
    fs::write(go, "").unwrap();
    let o = finish(acq);
    let second = fs::read_to_string(e.t.join("second.out")).unwrap();
    assert_eq!(
        fs::read_to_string(e.t.join("second.code")).unwrap().trim(),
        "4",
        "{second}"
    );
    assert!(second.contains("leoctl stop"), "{second}");
    assert_eq!(
        fs::read_to_string(e.t.join("stop.code")).unwrap().trim(),
        "0",
        "{}",
        text(&o)
    );
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("no rank process on host-a, host-b"),
        "{}",
        text(&o)
    );
    let (ev, names) = events(&o);
    assert_eq!(names, ["stopped"], "{}", text(&o));
    assert_eq!(ev[0]["verified"], true);
    assert_eq!(ev[0]["hosts"], serde_json::json!(["host-a", "host-b"]));
    assert_eq!(ev[0]["left"], serde_json::json!([]));
    assert_eq!(o.status.code(), Some(143), "{}", text(&o));
    assert_eq!(e.ranks_left(), "");
    let st = e.status();
    assert_eq!(st["phase"], "stopped");
    assert_eq!(st["exit_code"], 143);
    assert_eq!(e.runs().len(), 1);
    assert_eq!(fs::read_dir(e.state().join("leases")).unwrap().count(), 0);
    for state in [e.state(), x.a_state()] {
        assert!(is_free(&state.join("gpu.lock")));
    }
}

#[test]
fn stop_kills_a_stray_rank_without_launch_json() {
    let e = Env::new("192.0.2.1", 1);
    let mut stray = Command::new(e.bin("leo-rank"))
        .arg("sleep")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let t0 = Instant::now();
    while e.ranks_left().is_empty() {
        assert!(t0.elapsed() < Duration::from_secs(5));
        sleep(Duration::from_millis(50));
    }
    let o = e.cmd(&["stop"]).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    // a TERM that lands before the fake rank installs its trap ends it by the signal (no exit code)
    assert!(wait_ended(&mut stray, Duration::from_secs(5)));
    assert_eq!(e.ranks_left(), "");
    // idempotent
    let o = e.cmd(&["stop"]).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(o.stdout.is_empty(), "{}", text(&o));
}

/// A fake cooperative supervisor: a `sleep` named `leoctl` that a live service.json records. Killed on drop.
struct FakeSupervisor(std::process::Child);

impl FakeSupervisor {
    fn spawn() -> Self {
        use std::os::unix::process::CommandExt;
        Self(
            Command::new("/bin/sleep")
                .arg0("leoctl")
                .arg("60")
                .spawn()
                .unwrap(),
        )
    }

    fn record(&self, e: &Env) {
        let service = serde_json::json!({
            "supervisor_pid": self.0.id(), "label": "serve", "argv": [], "preemptible": true, "grace_s": 0,
            "endpoint": "", "front_port": 0, "state": "serving", "since": "", "launches": 1,
            "preemptions": 0, "requesters": [], "retry_at": null, "service_dir": "serve", "run_dir": null,
            "updated_at": "", "ended_at": null, "exit_code": null,
            "scoped": {"grant": null, "generation": null}
        });
        fs::write(e.state().join("service.json"), service.to_string()).unwrap();
    }

    /// A plain `leoctl stop` from another shell ends it, by SIGTERM.
    fn stopped_by_plain_stop(&mut self, e: &Env) {
        let o = e.cmd(&["stop"]).output().unwrap();
        assert_eq!(o.status.code(), Some(0), "{}", text(&o));
        let status = self.0.try_wait().unwrap();
        assert_eq!(
            status.and_then(|s| std::os::unix::process::ExitStatusExt::signal(&s)),
            Some(libc::SIGTERM),
            "{}",
            text(&o)
        );
    }
}

impl Drop for FakeSupervisor {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn plain_stop_without_an_epoch_ends_only_the_recorded_supervisor() {
    let e = Env::new("192.0.2.1", 1);
    let mut stray = FakeSupervisor::spawn();
    let mut supervisor = FakeSupervisor::spawn();
    supervisor.record(&e);
    supervisor.stopped_by_plain_stop(&e);
    assert!(
        stray.0.try_wait().unwrap().is_none(),
        "stop signalled a different leoctl"
    );
}

#[test]
#[ignore = "check-long: checks install and stray-rank refusals across multiple scoped commands"]
fn install_mismatch_and_strays_are_refused_under_a_lease_long() {
    let mut x = Lx::new();
    x.begin();
    let e = &x.e;
    let at = x.a_state().join("install.txt");
    let launch = || run_command(x.launch(&["ok"]));
    let original = fs::read(&at).unwrap();

    fs::remove_file(&at).unwrap();
    let o = launch();
    assert_eq!(o.status.code(), Some(4), "{}", text(&o));
    let want = format!(
        "no install record on host-a ({}): run `leoctl sync`",
        at.display()
    );
    assert!(text(&o).contains(&want), "{}", text(&o));

    fs::write(&at, "garbage\n").unwrap();
    let o = launch();
    assert_eq!(o.status.code(), Some(4), "{}", text(&o));
    let want = format!(
        "host-a's install record {}: expected `format: 3` first: run `leoctl sync`",
        at.display()
    );
    assert!(text(&o).contains(&want), "{}", text(&o));

    fs::write(&at, original).unwrap();
    let installed = e.bin("leo");
    let saved = e.t.join("saved-leo");
    fs::rename(&installed, &saved).unwrap();
    write_exe(&installed, &format!("{FAKE_RANK}# v2\n"));
    let o = launch();
    assert_eq!(o.status.code(), Some(4), "{}", text(&o));
    let want = format!(
        "{} on host-a has size {}",
        installed.display(),
        FAKE_RANK.len() + 5
    );
    assert!(text(&o).contains(&want), "{}", text(&o));
    assert!(
        text(&o).contains("it changed since the last `leoctl sync`; run `leoctl sync`"),
        "{}",
        text(&o)
    );
    assert!(e.runs().is_empty());

    // Acquire needs the unchanged anchor, but stop can still use the recorded rank path after a build changes.
    let changed = e.t.join("changed-leo");
    fs::rename(&installed, &changed).unwrap();
    fs::rename(&saved, &installed).unwrap();
    let mut stray = TestStray::start(e);
    let o = run_command(x.acquire(
        &[],
        &[
            "/bin/bash",
            "-c",
            "mv -- \"$1\" \"$2\" && exec \"$3\" stop",
            "stop",
            changed.to_str().unwrap(),
            installed.to_str().unwrap(),
            leoctl(),
        ],
    ));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(wait_ended(&mut stray.0, Duration::from_secs(5)));
    assert_eq!(e.ranks_left(), "");
    assert_eq!(
        fs::metadata(&installed).unwrap().len(),
        (FAKE_RANK.len() + 5) as u64
    );

    e.write_record();
    e.write_record_in(&x.a);
    let stray = TestStray::start(e);
    let o = launch();
    assert_eq!(o.status.code(), Some(4), "{}", text(&o));
    assert!(text(&o).contains("already running"), "{}", text(&o));
    drop(stray);
    assert!(e.runs().is_empty());
    assert!(!x.a_state().join("runs").exists());
}

struct TestStray(std::process::Child);

impl TestStray {
    fn start(e: &Env) -> Self {
        let stray = Self(
            Command::new(e.bin("leo-rank"))
                .arg("sleep")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap(),
        );
        let since = Instant::now();
        while e.ranks_left().is_empty() {
            assert!(since.elapsed() < Duration::from_secs(5));
            sleep(Duration::from_millis(50));
        }
        stray
    }
}

impl Drop for TestStray {
    fn drop(&mut self) {
        if self.0.try_wait().is_ok_and(|s| s.is_none()) {
            // SAFETY: This is our own, unreaped child. TERM also lets the fake rank stop its sleep.
            unsafe { libc::kill(self.0.id() as i32, libc::SIGTERM) };
            wait_ended(&mut self.0, Duration::from_secs(5));
            if self.0.try_wait().is_ok_and(|s| s.is_none()) {
                let _ = self.0.kill();
            }
            let _ = self.0.wait();
        }
    }
}

/// The `file <key>` line of `record`.
fn line_of(record: &str, key: &str) -> String {
    record
        .lines()
        .find(|l| l.starts_with(&format!("file {key} ")))
        .unwrap_or_else(|| panic!("no {key} in {record}"))
        .to_string()
}

#[test]
fn sync_installs_from_path_and_records_every_host() {
    sync_from_path(false);
}

/// The routine check verifies discovery, copies, and install records. The long flow additionally launches and
/// checks repairs after build-id, content and alias changes on the fake remote host.
#[test]
#[ignore = "check-long: checks repeated sync and launch around remote build and alias changes"]
fn sync_repair_and_launch_through_both_install_records_long() {
    sync_from_path(true);
}

fn sync_from_path(exercise_repair_and_launch: bool) {
    let mut x = Lx::new();
    fs::remove_file(x.e.state().join("install.txt")).unwrap();
    let hi = x.a.clone();
    let bin = hi.join("space bin");
    for name in ALIASES {
        write_exe(&bin.join(name), "#!/bin/bash\n# old\n");
    }
    let hi_rec = hi.join(".local/state/leo/install.txt");
    fs::create_dir_all(hi_rec.parent().unwrap()).unwrap();
    fs::write(&hi_rec, "synced: old\n").unwrap();
    let o = run_command(x.cmd(&["stop"]));
    assert_eq!(o.status.code(), Some(4), "{}", text(&o));
    assert!(
        text(&o).contains("old three-binary install record format: run `leoctl sync`"),
        "{}",
        text(&o)
    );
    let o = run_command(x.cmd(&["sync", "--json"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let (ev, names) = events(&o);
    assert_eq!(names, ["synced"], "{}", text(&o));
    let build_id = file_stat(&x.e.bin("leo")).0;
    assert_eq!(ev[0]["build_id"], build_id);
    assert_eq!(ev[0]["by"], "host-b");
    assert!(
        ev[0]["synced"].as_str().unwrap().ends_with('Z'),
        "{}",
        ev[0]
    );
    assert_eq!(ev[0]["hosts"], serde_json::json!(["host-a", "host-b"]));
    let s = |p: PathBuf| p.display().to_string();
    let hi_files = [bin.join("leo"), hi.join(".config/leo/leo.toml")];
    assert_eq!(fs::read_dir(&bin).unwrap().count(), 4);
    for name in ALIASES {
        assert_eq!(fs::read_link(bin.join(name)).unwrap(), Path::new("leo"));
        assert_eq!(fs::read_link(x.e.bin(name)).unwrap(), Path::new("leo"));
    }
    assert_eq!(
        ev[0]["installs"],
        serde_json::json!([
            {"host": "host-a", "leo": s(bin.join("leo")), "leo-rank": s(bin.join("leo-rank")),
             "leo-shmd": s(bin.join("leo-shmd")), "leoctl": s(bin.join("leoctl")), "config": s(hi_files[1].clone()),
             "data": s(hi.join(".local/share/leo")), "state": s(hi.join(".local/state/leo"))},
            {"host": "host-b", "leo": s(x.e.bin("leo")), "leo-rank": s(x.e.bin("leo-rank")),
             "leo-shmd": s(x.e.bin("leo-shmd")), "leoctl": s(x.e.bin("leoctl")), "config": s(x.e.config_path()),
             "data": s(x.e.data()), "state": s(x.e.state())},
        ])
    );
    assert!(
        String::from_utf8_lossy(&o.stderr)
            .contains(&format!("synced build {build_id} to host-a, host-b")),
        "{}",
        text(&o)
    );
    // The two regular files are the copies; the records name each host’s own.
    let local = x.e.record_text();
    let remote = fs::read_to_string(hi.join(".local/state/leo/install.txt")).unwrap();
    for (k, (here, there)) in KEYS.iter().zip(x.e.files().iter().zip(&hi_files)) {
        assert_eq!(fs::read(here).unwrap(), fs::read(there).unwrap(), "{k}");
        assert!(!there.is_symlink(), "{k}");
        for (rec, p) in [(&local, here), (&remote, there)] {
            let (sha, size, mtime) = file_stat(p);
            assert_eq!(
                line_of(rec, k),
                format!("file {k} {sha} {size} {mtime} {}", p.display())
            );
        }
    }
    assert!(
        remote.contains(&format!("\nstate: {}/.local/state/leo\n", hi.display())),
        "{remote}"
    );
    assert!(
        local.contains(&format!("\ndata: {}\n", x.e.data().display())),
        "{local}"
    );

    if !exercise_repair_and_launch {
        return;
    }
    // A launch runs each host's recorded binaries, with its config and state dir.
    x.begin();
    let o = run_command(x.acquire(
        &[],
        &[leoctl(), "run", "--json", "--label", "h", "--", "ok"],
    ));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let run = &x.e.runs()[0];
    let rank0 = fs::read_to_string(run.join("rank0/log")).unwrap();
    let hi_run = hi
        .join(".local/state/leo/runs")
        .join(run.file_name().unwrap())
        .join("rank0");
    for want in [
        format!("LEO_CONFIG={}\n", hi_files[1].display()),
        format!("LEO_RUN_DIR={}\n", hi_run.display()),
    ] {
        assert!(rank0.contains(&want), "{want:?}: {rank0}");
    }
    let rank1 = fs::read_to_string(run.join("rank1/log")).unwrap();
    assert!(
        rank1.contains(&format!("LEO_CONFIG={}\n", x.e.config_path().display())),
        "{rank1}"
    );
    let cmd = fs::read_to_string(run.join("command.txt")).unwrap();
    assert!(
        cmd.contains(&format!(
            "exec '{}' 'ok'",
            hi_files[0].with_file_name("leo-rank").display()
        )),
        "{cmd}"
    );
    assert!(
        cmd.contains(&format!("exec '{}' 'ok'", x.e.bin("leo-rank").display())),
        "{cmd}"
    );
    let o = run_command(x.acquire(&[], &[leoctl(), "stop"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));

    // another build on host-a: both hosts, both build ids and the fix
    let other = "f".repeat(64);
    let altered = x.e.t.join("altered-install");
    fs::write(&altered, remote.replace(&build_id, &other)).unwrap();
    // The anchor needs the original record to admit the lease. Replace it only inside the grant.
    let o = run_command(x.acquire(
        &[],
        &[
            "sh",
            "-c",
            "cp \"$1\" \"$2\" && exec \"$3\" run -- ok",
            "run",
            altered.to_str().unwrap(),
            hi_rec.to_str().unwrap(),
            leoctl(),
        ],
    ));
    assert_eq!(o.status.code(), Some(4), "{}", text(&o));
    let want = format!(
        "the build id (leo's sha256) differs: host-a has {other}, host-b has {build_id}; run `leoctl sync`"
    );
    assert!(text(&o).contains(&want), "{}", text(&o));
    assert_eq!(x.e.runs().len(), 1);
    // stop still works across builds
    x.end();
    let o = run_command(x.cmd(&["stop"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));

    // a new local build whose copy is corrupted there: the sync fails and no record changes
    write_exe(&x.e.bin("leo"), &format!("{FAKE_RANK}# v2\n"));
    write_exe(
        &hi.join("rbin/shasum"),
        "#!/bin/bash\nprintf '%064d  -\\n' 0\n",
    );
    let o = run_command(x.cmd(&["sync", "--json"]));
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(o.stdout.is_empty(), "{}", text(&o));
    let want = format!("sha256 mismatch on host-a: leo ({})", hi_files[0].display());
    assert!(text(&o).contains(&want), "{}", text(&o));
    assert_eq!(x.e.record_text(), local);
    assert_eq!(
        fs::read_to_string(&hi_rec).unwrap(),
        remote.replace(&build_id, &other)
    );
    // a good sync renews both records
    fs::remove_file(hi.join("rbin/shasum")).unwrap();
    let o = run_command(x.cmd(&["sync"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(o.stdout.is_empty(), "{}", text(&o));
    let v2 = file_stat(&x.e.bin("leo")).0;
    assert!(line_of(&x.e.record_text(), "leo").contains(&v2));
    assert!(line_of(&fs::read_to_string(&hi_rec).unwrap(), "leo").contains(&v2));
    x.begin();
    let o = run_command(x.acquire(&[], &[leoctl(), "run", "--label", "v2", "--", "ok"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    x.end();

    // Repair a same-size, same-mtime mismatch that rsync's default quick check would miss.
    let local_leo = x.e.bin("leo");
    let local_bytes = fs::read(&local_leo).unwrap();
    let mut bad = local_bytes.clone();
    bad[0] ^= 1;
    let p = &hi_files[0];
    fs::write(p, bad).unwrap();
    let mtime = fs::metadata(local_leo).unwrap().modified().unwrap();
    fs::File::options()
        .write(true)
        .open(p)
        .unwrap()
        .set_times(fs::FileTimes::new().set_modified(mtime))
        .unwrap();
    let o = run_command(x.cmd(&["sync"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(fs::read(p).unwrap(), local_bytes);
    // A rollback's regular aliases are refused while the v2 record exists.
    let old = x.e.t.join("old");
    write_exe(&old, "#!/bin/bash\n# old\n");
    x.begin();
    let o = run_command(x.acquire(
        &[],
        &[
            "sh",
            "-c",
            "for name in leo-rank leo-shmd leoctl; do \
             /usr/bin/rsync -aL \"$1\" \"$2/$name\" && [ ! -L \"$2/$name\" ] || exit 1; \
           done; exec \"$3\" run -- ok",
            "run",
            old.to_str().unwrap(),
            bin.to_str().unwrap(),
            leoctl(),
        ],
    ));
    assert_eq!(o.status.code(), Some(4), "{}", text(&o));
    assert!(
        text(&o).contains("leo-rank on host-a is not a symlink"),
        "{}",
        text(&o)
    );
    x.end();
    let o = run_command(x.cmd(&["sync"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    for name in ALIASES {
        assert_eq!(fs::read_link(bin.join(name)).unwrap(), Path::new("leo"));
    }

    // A local alias missing here names the install command.
    fs::remove_file(x.e.bin("leo-shmd")).unwrap();
    let o = run_command(x.cmd(&["sync"]));
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(
        text(&o).contains("leo-shmd is not a relative symlink to leo: run tools/install.sh"),
        "{}",
        text(&o)
    );
    std::os::unix::fs::symlink("leo", x.e.bin("leo-shmd")).unwrap();
    // A missing en4 alias is exit 5.
    fs::write(x.e.config_path(), leo_toml("192.0.2.2", 1)).unwrap();
    let o = run_command(x.cmd(&["sync"]));
    assert_eq!(o.status.code(), Some(5), "{}", text(&o));
}

#[test]
#[ignore = "check-long: launches rank, forward or install subprocesses through the CLI"]
fn config_flag_reaches_sync_the_launcher_and_the_ranks_under_a_lease_long() {
    let mut x = Lx::new();
    // Seed host-a's own install paths before scoped sync starts reusing them.
    let o = run_command(x.cmd(&["sync"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    x.begin();
    let e = &x.e;
    let acquire = |args: &[&str]| {
        let mut cmd = x.acquire(&[], args);
        cmd.env("LEO_CONFIG", e.t.join("other.toml"));
        run_command(cmd)
    };
    let other = e.t.join("other.toml");
    fs::rename(e.config_path(), &other).unwrap();
    // without it, the default path is named
    let o = acquire(&["env", "-u", "LEO_CONFIG", leoctl(), "stop"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(
        text(&o).contains(&format!("cannot read {}", e.config_path().display())),
        "{}",
        text(&o)
    );
    // relative to the cwd; host-a gets the copy at its default path (ssh does not pass LEO_CONFIG on)
    let o = acquire(&[leoctl(), "--config", "other.toml", "sync"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let hi_config = x.a.join(".config/leo/leo.toml");
    assert_eq!(fs::read(&other).unwrap(), fs::read(&hi_config).unwrap());
    let rec = e.record_text();
    assert!(
        line_of(&rec, "config").ends_with(&format!(" {}", other.display())),
        "{rec}"
    );
    let o = acquire(&[leoctl(), "--config", "other.toml", "run", "--", "ok"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let log = fs::read_to_string(e.runs()[0].join("rank0/log")).unwrap();
    assert!(
        log.contains(&format!("LEO_CONFIG={}\n", hi_config.display())),
        "{log}"
    );
    let log = fs::read_to_string(e.runs()[0].join("rank1/log")).unwrap();
    assert!(
        log.contains(&format!("LEO_CONFIG={}\n", other.display())),
        "{log}"
    );
    // $LEO_CONFIG does the same
    let o = acquire(&[leoctl(), "stop"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    // a launch must read the config the ranks get: synced with --config, launched without it ...
    fs::copy(&other, e.config_path()).unwrap();
    let refused = |o: &std::process::Output, loaded: &Path, recorded: &Path| {
        assert_eq!(o.status.code(), Some(4), "{}", text(o));
        let want = format!(
            "this leoctl reads the config {}, but the last `leoctl sync` recorded {}: pass the same `--config`",
            loaded.display(),
            recorded.display()
        );
        assert!(text(o).contains(&want), "{}", text(o));
        assert!(
            text(o).contains("run `leoctl sync` with this one"),
            "{}",
            text(o)
        );
    };
    let o = run_command(x.acquire(&[], &[leoctl(), "run", "--label", "x", "--", "ok"]));
    refused(&o, &e.config_path(), &other);
    // ... and the other way round
    let o = run_command(x.acquire(&[], &[leoctl(), "sync"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let o = acquire(&[
        leoctl(),
        "--config",
        "other.toml",
        "run",
        "--label",
        "y",
        "--",
        "ok",
    ]);
    refused(&o, &other, &e.config_path());
    assert_eq!(e.runs().len(), 1);
    let o = run_command(x.acquire(&[], &[leoctl(), "run", "--label", "z", "--", "ok"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
}
