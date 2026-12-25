//! Scoped sync against two isolated homes. The rank applets only run the fake verify command, never inference.

mod common;
#[path = "common/lease_fx.rs"]
mod lease_fx;

use common::{FAKE_RANK, leoctl, text, write_exe};
use lease_fx::*;
use leo_lock::Layout;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};

fn lifecycle(x: &Lx, a: &[&str]) -> Output {
    run(x.cmd(a))
}
fn assert_exit(o: Output, code: i32, explanation: &str) {
    assert_eq!(o.status.code(), Some(code), "{}", text(&o));
    assert!(
        text(&o).contains(explanation),
        "wanted {explanation:?}, got {}",
        text(&o)
    );
}

#[test]
#[ignore = "check-long: updates or refuses the install through a scoped CLI and remote anchor"]
fn scoped_sync_needs_a_verified_all_host_timed_exclusive_lease_long() {
    let x = Lx::new();
    assert_exit(run(x.cmd(&["sync"])), 0, "synced build");
    assert_exit(
        lifecycle(&x, &["epoch", "begin", "--frozen"]),
        0,
        "committed",
    );
    let local = x.e.state().join("install.txt");
    let remote = x.a_state().join("install.txt");
    let original = [fs::read(&local).unwrap(), fs::read(&remote).unwrap()];

    let before = x.trees();
    assert_exit(run(x.cmd(&["sync"])), 75, "--hosts all");
    assert_eq!(x.trees(), before);
    let mut forged = x.cmd(&["sync"]);
    forged.env("LEO_LEASE", "forged");
    assert_exit(run(forged), 75, "does not verify");
    assert_eq!(x.trees(), before);
    for flags in [
        &["--hosts", "host-b"][..],
        &["--timed", "shared"],
        &["--timed", "none"],
    ] {
        assert_exit(
            run(x.acquire(flags, &[leoctl(), "sync"])),
            4,
            "every host with timed exclusive",
        );
        assert_eq!(
            [fs::read(&local).unwrap(), fs::read(&remote).unwrap()],
            original
        );
    }

    assert_exit(
        lifecycle(&x, &["epoch", "end", "--frozen", "--timeout", "10"]),
        0,
        "witnesses removed",
    );
}

#[test]
#[ignore = "check-long: updates or refuses the install through a scoped CLI and remote anchor"]
fn scoped_sync_updates_both_records_under_the_verified_lease_long() {
    scoped_sync_update(false);
}

#[test]
#[ignore = "check-long: runs both ranks before and after the scoped sync to verify launch preflight"]
fn scoped_sync_restores_launch_after_a_build_change_long() {
    scoped_sync_update(true);
}

fn scoped_sync_update(check_launch: bool) {
    let x = Lx::new();
    assert_exit(run(x.cmd(&["sync"])), 0, "synced build");
    assert_exit(
        lifecycle(&x, &["epoch", "begin", "--frozen"]),
        0,
        "committed",
    );
    let local = x.e.state().join("install.txt");
    let remote = x.a_state().join("install.txt");
    // A new local binary makes launch preflight refuse, but the scoped acquire can still use the unchanged
    // remote anchor. Sync inside that acquire uses the old recorded destination and brings both records forward.
    let v2 = format!("{FAKE_RANK}\n# revision 2\n");
    write_exe(&x.e.bin("leo"), &v2);
    if check_launch {
        assert_exit(
            run(x.launch(&["verify"])),
            4,
            "changed since the last `leoctl sync`",
        );
    }
    assert_exit(run(x.acquire(&[], &[leoctl(), "sync"])), 0, "synced build");
    assert_eq!(fs::read_to_string(x.a.join(".cargo/bin/leo")).unwrap(), v2);
    for at in [&local, &remote] {
        let s = fs::read_to_string(at).unwrap();
        assert!(s.starts_with("format: 3\n"));
        assert!(s.contains(&common::file_stat(&x.e.bin("leo")).0));
    }
    if check_launch {
        assert_exit(run(x.launch(&["verify"])), 0, "");
        assert!(rank_verified(&x.e.state(), 1));
        assert!(rank_verified(&x.a_state(), 0));
    }
    assert_exit(
        lifecycle(&x, &["epoch", "end", "--frozen", "--timeout", "10"]),
        0,
        "witnesses removed",
    );
}

#[test]
#[ignore = "check-long: updates or refuses the install through a scoped CLI and remote anchor"]
fn a_grant_anchor_lost_during_copy_makes_sync_outcome_uncertain_long() {
    let x = Lx::new();
    assert_exit(run(x.cmd(&["sync"])), 0, "synced build");
    assert_exit(
        lifecycle(&x, &["epoch", "begin", "--frozen"]),
        0,
        "committed",
    );
    write_exe(
        &x.e.bin("leo"),
        &format!("{FAKE_RANK}\n# change during test\n"),
    );
    x.clear_pids();
    let ready = x.e.t.join("ready");
    let go = x.e.t.join("go");
    let script = format!(
        "touch '{}'; {}; exec '{}' --json sync",
        ready.display(),
        wait_for(&go),
        leoctl()
    );
    let acquire = spawn(x.acquire(&[], &["/bin/bash", "-c", &script]));
    eventually("the acquire holds its grant", || ready.exists());
    let pid = x.ssh_pid("lease-anchor");
    let once = x.a.join("anchor-killed");
    let shim = x.a.join("rbin/shasum");
    // shasum runs after both rsync copies, but before alias verification, record writes and the post-copy probe.
    write_exe(
        &shim,
        &format!(
            "#!/bin/bash\nset -e\nif [ ! -e '{}' ]; then touch '{}'; kill -KILL {pid}; fi\nexec /usr/bin/shasum \"$@\"\n",
            once.display(),
            once.display()
        ),
    );
    fs::write(go, "").unwrap();
    let o = finish(acquire);
    assert!(o.stdout.is_empty(), "{}", text(&o));
    assert_exit(
        o,
        75,
        "sync outcome uncertain: anchor for host-a ended during sync; re-run sync under a fresh lease",
    );
    assert!(once.exists());
    fs::remove_file(shim).unwrap();
    assert_exit(run(x.acquire(&[], &[leoctl(), "sync"])), 0, "synced build");
    assert_exit(
        lifecycle(&x, &["epoch", "end", "--frozen", "--timeout", "10"]),
        0,
        "witnesses removed",
    );
}
#[test]
#[ignore = "check-long: interrupts and retries the two-host install in one lease epoch"]
fn interrupted_copy_is_recoverable_without_accepting_an_unrelated_anchor_long() {
    let x = Lx::new();
    assert_exit(run(x.cmd(&["sync"])), 0, "synced build");
    assert_exit(
        lifecycle(&x, &["epoch", "begin", "--frozen"]),
        0,
        "committed",
    );
    let remote_exec = x.a.join(".cargo/bin/leo");
    let record = x.a_state().join("install.txt");
    let intent = x.a_state().join("install-pending");
    let shim = x.a.join("rbin/shasum");

    let original = fs::read(&record).unwrap();
    let candidate = format!("{FAKE_RANK}\n# installed build, intended to sync\n");
    write_exe(&x.e.bin("leo"), &candidate);
    write_exe(&shim, "#!/bin/bash\nexit 1\n");
    assert_exit(
        run(x.acquire(&[], &[leoctl(), "sync"])),
        75,
        "epoch probe exited",
    );
    assert_eq!(fs::read_to_string(&remote_exec).unwrap(), candidate);
    assert_eq!(fs::read(&record).unwrap(), original);
    fs::remove_file(&shim).unwrap();

    let receipt = fs::read(&intent).unwrap();
    fs::remove_file(&intent).unwrap();
    assert_exit(
        run(x.acquire(&[], &[leoctl(), "sync"])),
        4,
        "changed since the last `leoctl sync`",
    );
    fs::write(&intent, &receipt).unwrap();
    write_exe(
        &remote_exec,
        &format!("{FAKE_RANK}\n# a different executable\n"),
    );
    assert_exit(
        run(x.acquire(&[], &[leoctl(), "sync"])),
        4,
        "changed since the last `leoctl sync`",
    );
    write_exe(&remote_exec, &candidate);

    assert_exit(
        run(x.launch(&["verify"])),
        4,
        "changed since the last `leoctl sync`",
    );
    assert_exit(run(x.acquire(&[], &[leoctl(), "sync"])), 0, "synced build");
    assert!(!intent.exists());
    assert_ne!(fs::read(&record).unwrap(), original);
    assert_exit(run(x.launch(&["verify"])), 0, "");

    // End must not depend on the pending receipt or on sync being retryable. It proves the peer using the
    // original epoch identity at the fence, even if the remote executable and its record disagree.
    write_exe(
        &remote_exec,
        &format!("{FAKE_RANK}\n# compatible anchor, manually changed\n"),
    );
    assert_exit(
        run(x.acquire(&[], &[leoctl(), "sync"])),
        4,
        "changed since the last `leoctl sync`",
    );
    assert_exit(
        lifecycle(&x, &["epoch", "end", "--frozen", "--timeout", "10"]),
        0,
        "witnesses removed",
    );
    assert!(!x.a_state().join("lease").exists());
}

/// A `leoctl --json hold` this test started; killed on drop when it did not end (host-a's part then drains).
struct Hold(Child);

impl Drop for Hold {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The advertisements of host-b and host-a.
fn adverts(x: &Lx) -> [Option<leo_lock::Advert>; 2] {
    let a = Layout::new(x.a_state()).anchor_roots(0).unwrap();
    [x.adm().roots().segment(1).unwrap(), a.segment().unwrap()]
        .map(|roots| leo_lock::read_advert(&roots).unwrap())
}

/// Process `pid`'s command line, if it runs.
fn command_line(pid: &str) -> Option<String> {
    let o = Command::new("/bin/ps")
        .args(["-ww", "-o", "command=", "-p", pid])
        .output()
        .unwrap();
    o.status
        .success()
        .then(|| String::from_utf8(o.stdout).unwrap().trim_end().to_owned())
}

#[test]
#[ignore = "check-long: copies a full executable and verifies the resident holder survives replacement"]
fn scoped_sync_replaces_the_executable_under_a_live_remote_holder_long() {
    let x = hf_lx(1);
    // the real executable on both hosts, a standalone file on each: host-a's part is held by its own copy
    fs::copy(common::LEO, x.e.bin("leo")).unwrap();
    assert_exit(run(x.cmd(&["sync"])), 0, "synced build");
    let remote = x.a.join(".cargo/bin/leo");
    assert_eq!(
        common::file_stat(&remote).0,
        common::file_stat(&x.e.bin("leo")).0
    );
    assert_exit(
        lifecycle(&x, &["epoch", "begin", "--frozen"]),
        0,
        "committed",
    );

    x.clear_pids();
    let (out, err) = (x.e.t.join("hold.out"), x.e.t.join("hold.err"));
    let mut c = ctl_hf(&x, &["--json", "hold", "--ttl", "600"]);
    c.stdin(Stdio::null())
        .stdout(fs::File::create(&out).unwrap())
        .stderr(fs::File::create(&err).unwrap());
    let mut hold = Hold(c.spawn().unwrap());
    let stderr = || fs::read_to_string(&err).unwrap();
    let mut generation = None;
    eventually("the hold's ready event", || {
        assert!(hold.0.try_wait().unwrap().is_none(), "{}", stderr());
        generation = fs::read_to_string(&out).unwrap().lines().find_map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).ok()?;
            (v["event"] == "ready").then(|| v["generation"].as_str().unwrap().to_owned())
        });
        generation.is_some()
    });
    let generation = generation.unwrap();
    let held = adverts(&x);
    for a in &held {
        assert_eq!(a.as_ref().unwrap().generation, generation);
    }
    // host-a's holder is the child of its session's relay, running host-a's own file
    let relay = x.ssh_pid("lease-hold").to_string();
    let o = Command::new("pgrep").args(["-P", &relay]).output().unwrap();
    let pid = String::from_utf8(o.stdout).unwrap().trim().to_owned();
    let argv = command_line(&pid).unwrap();
    assert!(
        argv.starts_with(&format!("{} lease-hold ", remote.display())),
        "{argv}"
    );

    // a new local build, installed by a rename, then copied by a sync that runs beside the resident segment
    let inode = fs::metadata(&remote).unwrap().ino();
    let v2 = format!("{FAKE_RANK}\n# installed while a segment is resident\n");
    write_exe(&x.e.t.join("candidate"), &v2);
    fs::rename(x.e.t.join("candidate"), x.e.bin("leo")).unwrap();
    assert_exit(
        run(x.acquire(
            &["--hosts", "all", "--timed", "exclusive"],
            &[leoctl(), "sync"],
        )),
        0,
        "synced build",
    );
    assert_ne!(fs::metadata(&remote).unwrap().ino(), inode);
    assert_eq!(fs::read_to_string(&remote).unwrap(), v2);
    for name in common::ALIASES {
        assert_eq!(
            fs::read_link(remote.with_file_name(name)).unwrap(),
            Path::new("leo"),
            "{name}"
        );
    }
    for state in [x.e.state(), x.a_state()] {
        let rec = fs::read_to_string(state.join("install.txt")).unwrap();
        assert!(rec.contains(&common::file_stat(&x.e.bin("leo")).0), "{rec}");
    }

    // the same processes hold the same generation, and it attaches on both hosts
    assert!(hold.0.try_wait().unwrap().is_none(), "{}", stderr());
    assert_eq!(command_line(&pid).as_deref(), Some(argv.as_str()));
    assert_eq!(adverts(&x), held);
    let o = run(x.acquire(
        &["--shm", "attach", "--generation", &generation],
        &[leoctl(), "--json", "lease", "verify"],
    ));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let lease = common::events_of(&o.stdout)
        .into_iter()
        .find(|v| v["event"] == "lease")
        .unwrap_or_else(|| panic!("no lease event: {}", text(&o)));
    assert_eq!(lease["shm"], "attach", "{lease}");
    assert_eq!(lease["generation"], generation.as_str(), "{lease}");
    assert_eq!(lease["hosts"], serde_json::json!(["host-a", "host-b"]));

    // the old executable's holder still releases on request, and nothing is left
    assert_exit(run(ctl_hf(&x, &["request-release", "30"])), 0, "");
    assert_eq!(
        common::wait_child(&mut hold.0, LIMIT),
        Some(0),
        "{}",
        stderr()
    );
    assert_eq!(adverts(&x), [None, None]);
    eventually("host-a's holder ended", || command_line(&pid).is_none());
    assert_exit(
        lifecycle(&x, &["epoch", "end", "--frozen", "--timeout", "10"]),
        0,
        "witnesses removed",
    );
}
#[test]
fn an_old_install_record_refuses_leased_launch_and_names_sync() {
    let mut x = Lx::new();
    x.begin();
    let rec = x.e.state().join("install.txt");
    let replacement = x.e.t.join("old-install");
    let old = fs::read_to_string(&rec)
        .unwrap()
        .replacen("format: 3", "format: 2", 1);
    fs::write(&replacement, &old).unwrap();
    let o = run(x.acquire(
        &[],
        &[
            "sh",
            "-c",
            "cp \"$1\" \"$2\" && exec \"$3\" run -- ok",
            "run",
            replacement.to_str().unwrap(),
            rec.to_str().unwrap(),
            leoctl(),
        ],
    ));
    assert_exit(o, 4, "run `leoctl sync`");
    assert_eq!(fs::read_to_string(&rec).unwrap(), old);
    assert!(!x.e.state().join("runs").exists());
}
