//! Epoch lifecycle through the multicall CLI and pinned fake ssh. Kill the actual CLI at
//! durable journal boundaries using a pause compiled only into test builds.

mod common;
#[path = "common/lease_fx.rs"]
mod lease_fx;

use common::{events_of, leoctl, text, write_exe};
use lease_fx::*;
use leo_lock::{Mode, Phase, Status};
use std::fs;
use std::ops::ControlFlow;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::ExitStatusExt;
use std::process::Output;
use std::time::{Duration, Instant};

const BEGIN: &[&str] = &["epoch", "begin", "--frozen"];
const END: &[&str] = &["epoch", "end", "--frozen", "--timeout", "10"];
const CLEAR: &[&str] = &["epoch", "clear-witness", "--host", "host-a"];

fn epoch(x: &Lx, args: &[&str]) -> Output {
    run(x.cmd(args))
}

fn ok(o: Output) -> Output {
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    o
}

fn report(x: &Lx) -> serde_json::Value {
    events_of(&ok(epoch(x, &["--json", "epoch", "status"])).stdout).remove(0)
}

fn blocked(x: &Lx, args: &[&str], code: i32, why: &str) {
    let before = x.trees();
    let o = epoch(x, args);
    assert_eq!(o.status.code(), Some(code), "{}", text(&o));
    assert!(text(&o).contains(why), "wanted {why:?}, got {}", text(&o));
    assert_eq!(x.trees(), before, "refusal changed the state tree");
}

#[test]
fn epoch_plan_and_begin_preconditions_change_nothing() {
    let x = Lx::new();
    let before = x.trees();
    let plan = ok(epoch(&x, &["--json", "epoch", "plan"]));
    assert_eq!(events_of(&plan.stdout)[0]["ready"], true);
    assert_eq!(report(&x)["witnesses"][0]["state"], "absent");
    assert_eq!(x.trees(), before);
    blocked(&x, &["epoch", "begin"], 4, "--frozen");
    let mut with_override = x.cmd(BEGIN);
    with_override.env("LOCK", x.e.t.join("alternate-lock"));
    let o = run(with_override);
    assert_eq!(o.status.code(), Some(4), "{}", text(&o));
    assert!(text(&o).contains("unset LOCK"), "{}", text(&o));
    assert_eq!(x.trees(), before);
}

#[test]
#[ignore = "check-long: changes or queries the epoch through the CLI and remote witness subprocesses"]
fn epoch_begin_status_end_and_begin_again_long() {
    let x = Lx::new();
    for _ in 0..2 {
        ok(epoch(&x, BEGIN));
        let report = report(&x);
        assert_eq!(report["state"], "committed");
        assert_eq!(report["id"].as_str().unwrap().len(), 32);
        assert_eq!(report["topology"]["lock_host"], 1);
        assert_eq!(report["topology"]["anchors"][0]["host"], 0);
        assert_eq!(report["witnesses"][0]["state"], "present");
        for d in [
            x.layout.journal_dir(),
            x.layout.private_dir(),
            x.layout.admission_dir(),
            x.a_state().join("lease"),
        ] {
            assert_eq!(fs::metadata(d).unwrap().permissions().mode() & 0o777, 0o700);
        }
        blocked(&x, BEGIN, 75, "committed");
        blocked(&x, CLEAR, 75, "witness cannot be cleared");
        blocked(&x, &["epoch", "end", "--timeout", "10"], 4, "--frozen");
        ok(run(x.acquire(&[], &[leoctl(), "lease", "verify"])));
        ok(epoch(&x, END));
        let report = crate::report(&x);
        assert_eq!(report["state"], "none");
        assert_eq!(report["witnesses"][0]["state"], "absent");
        assert!(!x.layout.leases_dir().exists());
    }
}

#[test]
#[ignore = "check-long: changes or queries the epoch through the CLI and remote witness subprocesses"]
fn begin_preflight_refuses_old_lock_and_admission_paths_long() {
    let x = Lx::new();
    for name in ["lock", "dfly2-lock"] {
        let path = x.e.state().join(name);
        fs::create_dir(&path).unwrap();
        blocked(&x, BEGIN, 4, &format!("/{name} exists"));
        fs::remove_dir(path).unwrap();
    }
    for name in ["leases", "admission"] {
        let path = x.e.state().join(name);
        fs::create_dir(&path).unwrap();
        fs::write(path.join("busy"), "busy").unwrap();
        blocked(&x, BEGIN, 4, &format!("/{name} is not empty"));
        fs::remove_dir_all(path).unwrap();
    }
}

#[test]
fn begin_preflight_refuses_stray_processes() {
    let x = Lx::new();
    for (name, suffix, why) in [
        ("leo-rank", "run", "stray rank"),
        ("leo-shmd", "hold", "legacy holder"),
    ] {
        let mut simulated = x.plain("/usr/bin/perl");
        let child = simulated
            .args(["-e", "sleep 30", "--"])
            .arg(x.e.bin(name))
            .arg(suffix)
            .spawn()
            .unwrap();
        eventually("diagnostic's process", || {
            std::process::Command::new("ps")
                .args(["-p", &child.id().to_string(), "-o", "command="])
                .output()
                .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains("sleep 30"))
        });
        let before = x.trees();
        let o = epoch(&x, BEGIN);
        let mut child = child;
        let _ = child.kill();
        child.wait().unwrap();
        assert_eq!(o.status.code(), Some(4), "{}", text(&o));
        assert!(text(&o).contains(why), "{}", text(&o));
        assert_eq!(x.trees(), before);
    }
}

#[test]
fn epoch_preflight_checks_a_service_record_without_lease_fields() {
    use std::os::unix::process::CommandExt;

    let x = Lx::new();
    let mut sup = x
        .plain("/bin/sleep")
        .arg0("leoctl")
        .arg("30")
        .spawn()
        .unwrap();
    let service = serde_json::json!({
        "supervisor_pid": sup.id(), "label": "svc", "argv": [], "preemptible": true, "grace_s": 30,
        "endpoint": "e", "front_port": 1, "state": "serving", "since": "s", "launches": 1,
        "preemptions": 0, "requesters": [], "service_dir": "/s", "updated_at": "u",
    });
    fs::write(x.e.state().join("service.json"), service.to_string()).unwrap();
    let live = epoch(&x, BEGIN);
    let _ = sup.kill();
    sup.wait().unwrap();
    assert_eq!(live.status.code(), Some(4), "{}", text(&live));
    assert!(
        text(&live).contains("service.json is live"),
        "{}",
        text(&live)
    );
    let plan = ok(epoch(&x, &["--json", "epoch", "plan"]));
    assert_eq!(events_of(&plan.stdout)[0]["ready"], true);
    assert!(x.status()["service"].is_null());
    ok(run(x.cmd(&["stop", "--service"])));
}

#[test]
fn begin_preflight_refuses_unreadable_status() {
    let x = Lx::new();
    for name in ["launch.json", "service.json"] {
        let path = x.e.state().join(name);
        fs::write(&path, "unreadable status").unwrap();
        blocked(&x, BEGIN, 4, name);
        fs::remove_file(path).unwrap();
    }
}

#[test]
fn begin_preflight_refuses_invalid_witnesses() {
    let x = Lx::new();
    let witness = x.a_state().join("lease");
    std::os::unix::fs::symlink("missing", &witness).unwrap();
    blocked(&x, BEGIN, 4, "remote witness already stands");
    assert_eq!(report(&x)["witnesses"][0]["state"], "present");
    fs::remove_file(&witness).unwrap();
    let elsewhere = x.a_state().join("not-the-witness");
    fs::create_dir(&elsewhere).unwrap();
    fs::set_permissions(&elsewhere, fs::Permissions::from_mode(0o700)).unwrap();
    std::os::unix::fs::symlink(&elsewhere, &witness).unwrap();
    blocked(&x, CLEAR, 75, "not a private witness directory");
    assert!(!elsewhere.join("lease.lock").exists());
    fs::remove_file(&witness).unwrap();
}

#[test]
fn begin_preflight_refuses_stale_install_and_forged_lease() {
    let x = Lx::new();
    let rec = x.a_state().join("install.txt");
    let good = fs::read_to_string(&rec).unwrap();
    fs::write(&rec, good.replacen("format: 3", "format: 2", 1)).unwrap();
    blocked(&x, BEGIN, 4, "leoctl sync");
    fs::write(&rec, &good).unwrap();
    let mut forged = x.cmd(BEGIN);
    forged.env("LEO_LEASE", "forged");
    let o = run(forged);
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(
        text(&o).contains("LEO_LEASE is set with no lease epoch; unset LEO_LEASE and try again; nothing was started"),
        "{}",
        text(&o)
    );
    assert!(!x.layout.journal_dir().exists());
}

#[test]
fn begin_rolls_back_its_staged_directories_when_identification_fails() {
    let x = Lx::new();
    let fake = common::FAKE_SSH.replacen(
        "#!/bin/bash\n",
        "#!/bin/bash\ncase \"$*\" in *' lease-anchor '*) exit 70;; esac\n",
        1,
    );
    write_exe(&x.e.t.join("fakebin/ssh"), &fake);
    let before = x.trees();
    let o = epoch(&x, BEGIN);
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(!text(&o).contains("committed"), "{}", text(&o));
    assert_eq!(x.trees(), before);
    assert_eq!(report(&x)["witnesses"][0]["state"], "absent");
}
#[test]
#[ignore = "check-long: changes or queries the epoch through the CLI and remote witness subprocesses"]
fn a_failed_witness_probe_does_not_say_absent_long() {
    let x = Lx::new();
    write_exe(&x.e.t.join("fakebin/ssh"), "#!/bin/bash\nexec sleep 30\n");
    let before = x.trees();
    let start = Instant::now();
    let report = report(&x);
    assert!(start.elapsed() < Duration::from_secs(8));
    assert_eq!(report["witnesses"][0]["state"], "unreadable");
    assert_eq!(x.trees(), before);
}

fn kill_cli_at_pause(x: &Lx, args: &[&str]) {
    let marker = x.e.t.join("at-journal-boundary");
    let mut cmd = x.cmd(args);
    cmd.env("LEO_TEST_EPOCH_PAUSE_AT", &marker);
    let mut child = spawn(cmd);
    eventually("the CLI paused at the journal boundary", || {
        assert!(
            child.try_wait().unwrap().is_none(),
            "{args:?} did not pause"
        );
        marker.is_file()
    });
    child.kill().unwrap();
    assert_eq!(finish(child).status.signal(), Some(libc::SIGKILL));
    x.journal_settles();
}

#[test]
#[ignore = "check-long: changes or queries the epoch through the CLI and remote witness subprocesses"]
fn recover_intent_and_planned_and_fence_the_leftover_witness_long() {
    let mut x = Lx::new();
    for phase in ["intent", "planned"] {
        if phase == "intent" {
            assert!(
                x.begin_hooked(|step| if step == "AfterIntent" {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                })
                .is_err()
            );
        } else {
            kill_cli_at_pause(&x, BEGIN);
        }
        let pending = report(&x);
        assert_eq!(pending["state"], "pending");
        assert_eq!(pending["phase"], phase);
        assert_eq!(pending["witnesses"][0]["state"], "present");
        ok(epoch(&x, &["epoch", "recover"]));
        assert_eq!(report(&x)["state"], "none");
        assert_eq!(report(&x)["witnesses"][0]["state"], "present");
        let held = leo_lock::LeaseFd::try_lock(&x.a_state().join("gpu.lock"), Mode::Exclusive)
            .unwrap()
            .unwrap();
        blocked(&x, CLEAR, 75, "gpu lock");
        drop(held);
        ok(epoch(&x, CLEAR));
        assert_eq!(report(&x)["witnesses"][0]["state"], "absent");
    }
}

#[test]
fn interrupted_ending_requires_fences_again() {
    let x = Lx::new();
    ok(epoch(&x, BEGIN));
    kill_cli_at_pause(&x, END);
    assert_eq!(x.layout.status().status, Status::Pending(Phase::Ending));
    let pending = report(&x);
    assert_eq!(pending["state"], "pending");
    assert_eq!(pending["phase"], "ending");
    assert_eq!(pending["witnesses"][0]["state"], "present");
    blocked(&x, &["epoch", "recover"], 75, "use `epoch end");
    blocked(&x, CLEAR, 75, "witness cannot be cleared");
    ok(epoch(&x, END));
    let completed = report(&x);
    assert_eq!(completed["state"], "none");
    assert_eq!(completed["witnesses"][0]["state"], "absent");
    assert!(!x.a_state().join("lease").exists());
}

#[test]
#[ignore = "check-long: changes or queries the epoch through the CLI and remote witness subprocesses"]
fn a_detached_descendant_blocks_the_fenced_end_long() {
    let x = Lx::new();
    ok(epoch(&x, BEGIN));
    ok(run(x.launch(&["detach"])));
    let [a] = detached_pids(&x.a_state(), 0)[..] else {
        panic!("host-a's detached pid")
    };
    let [b] = detached_pids(&x.e.state(), 1)[..] else {
        panic!("host-b's detached pid")
    };
    let o = epoch(&x, &["epoch", "end", "--frozen", "--timeout", "1"]);
    kill_if(a, "setpgrp");
    kill_if(b, "setpgrp");
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert_eq!(report(&x)["state"], "committed");
    assert!(x.a_state().join("lease").exists());
    ok(epoch(&x, END));
}

#[test]
fn clear_witness_after_a_fenced_end_before_remote_cleanup() {
    let x = Lx::new();
    ok(epoch(&x, BEGIN));
    let (link, mut child) = x.anchor();
    leo_lock::end_epoch(
        &x.adm(),
        Instant::now() + Duration::from_secs(5),
        || false,
        vec![link],
    )
    .unwrap();
    assert!(common::wait_ended(&mut child, Duration::from_secs(5)));
    x.journal_settles();
    assert_eq!(report(&x)["state"], "none");
    assert_eq!(report(&x)["witnesses"][0]["state"], "present");
    // The fixture's recorded peer executable also changed since sync. Clear still requires a fresh fence,
    // but a stale build timestamp cannot strand the witness.
    write_exe(
        &x.e.bin("leo"),
        &format!(
            "{}\n# compatible anchor with stale install record\n",
            common::FAKE_RANK
        ),
    );
    ok(epoch(&x, CLEAR));
    assert!(!x.a_state().join("lease").exists());
}

// Recovery after a reboot or an ssh outage. A reboot is simulated by beginning the epoch as an earlier boot did
// (`Lx::begin_as`: the lock host's journal written in another boot session, or host-a's identity recorded in one).

const OLD_BOOT: &str = "11111111-2222-3333-4444-555555555555";
const RECOVER_B: &[&str] = &["epoch", "recover", "--rebooted", "host-b"];
const END_A: &[&str] = &[
    "epoch",
    "end",
    "--frozen",
    "--timeout",
    "10",
    "--rebooted",
    "host-a",
];

fn go(_: &str) -> ControlFlow<()> {
    ControlFlow::Continue(())
}

/// No epoch, no witness, nothing left of either.
fn assert_ended(x: &Lx) {
    let r = report(x);
    assert_eq!(r["state"], "none", "{r}");
    assert_eq!(r["witnesses"][0]["state"], "absent", "{r}");
    assert!(!x.layout.leases_dir().exists() && !x.layout.admission_dir().exists());
}

/// The lock host rebooted with a committed epoch: `boot_changed`; `end`, plain `recover` and every gated command
/// refuse (75) with nothing changed; wrong host names are usage errors (2, 4). `recover --rebooted <lock host>`
/// rebinds it to `pending ending` (again: no change), then `end` ends it, and jobs need a new epoch.
#[test]
#[ignore = "check-long: coordinates concurrent CLI or lease processes through the epoch lifecycle"]
fn a_lock_host_reboot_is_rebound_then_ended_long() {
    let mut x = Lx::new();
    x.begin_as(Some(OLD_BOOT), None, go).unwrap();
    let r = report(&x);
    assert_eq!(r["state"], "boot_changed", "{r}");
    blocked(&x, END, 75, "epoch recover --rebooted host-b");
    blocked(&x, END_A, 75, "epoch recover --rebooted host-b");
    blocked(&x, &["epoch", "recover"], 75, "--rebooted host-b");
    blocked(&x, CLEAR, 75, "witness cannot be cleared");
    x.refuses_gated();
    blocked(
        &x,
        &["epoch", "recover", "--rebooted", "host-z"],
        2,
        "host-z",
    );
    blocked(
        &x,
        &["epoch", "recover", "--rebooted", "host-a"],
        4,
        "remote host",
    );
    blocked(
        &x,
        &[
            "epoch",
            "end",
            "--frozen",
            "--timeout",
            "10",
            "--rebooted",
            "host-b",
        ],
        4,
        "lock host",
    );
    blocked(
        &x,
        &[
            "epoch",
            "end",
            "--frozen",
            "--timeout",
            "10",
            "--rebooted",
            "host-z",
        ],
        2,
        "host-z",
    );
    let o = ok(epoch(&x, RECOVER_B));
    assert!(text(&o).contains("rebound from boot"), "{}", text(&o));
    let r = report(&x);
    assert_eq!(
        (r["state"].as_str(), r["phase"].as_str()),
        (Some("pending"), Some("ending"))
    );
    x.refuses_gated();
    // run again: the journal is of this boot now, so the claim is refused untouched, naming the unflagged command
    blocked(&x, RECOVER_B, 75, "run `epoch end --frozen --timeout S`");
    blocked(&x, &["epoch", "recover"], 75, "fresh fences");
    ok(epoch(&x, END));
    assert_ended(&x);
    blocked(
        &x,
        &["acquire", "--timeout", "1", "--duration", "1", "--", "true"],
        75,
        "leoctl epoch begin --frozen",
    );
}

/// A begin stopped at `Planned` in the earlier boot: the rebind keeps the phase and the recovery rolls it back; the
/// witness stays until `clear-witness` fences it.
#[test]
fn a_lock_host_reboot_during_begin_is_rolled_back() {
    let mut x = Lx::new();
    let stop = |s: &str| {
        if s == "AfterPlanned" {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    assert!(x.begin_as(Some(OLD_BOOT), None, stop).is_err());
    assert_eq!(report(&x)["state"], "boot_changed");
    ok(epoch(&x, RECOVER_B));
    let r = report(&x);
    assert_eq!(r["state"], "none", "{r}");
    assert_eq!(r["witnesses"][0]["state"], "present");
    ok(epoch(&x, CLEAR));
    assert_eq!(report(&x)["witnesses"][0]["state"], "absent");
}

/// False claims: with the journal of this boot in any phase, or no epoch, `recover --rebooted <lock host>` refuses (75)
/// with nothing changed or removed (the journal, the guards, the witness, leftovers) and names the unflagged command,
/// which then does the work.
#[test]
#[ignore = "check-long: changes or queries the epoch through the CLI and remote witness subprocesses"]
fn a_false_lock_host_reboot_claim_is_refused_long() {
    let mut x = Lx::new();
    ok(epoch(&x, BEGIN));
    blocked(&x, RECOVER_B, 75, "did not reboot");
    blocked(&x, RECOVER_B, 75, "run `epoch end --frozen --timeout S`");
    assert_eq!(report(&x)["state"], "committed");
    ok(epoch(&x, END));
    // a begin interrupted in this boot, at Intent and at Planned: its journal and guards stay
    for stop_at in ["AfterIntent", "AfterPlanned"] {
        let stop = |s: &str| {
            if s == stop_at {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        assert!(x.begin_as(None, None, stop).is_err());
        assert_eq!(report(&x)["state"], "pending");
        blocked(&x, RECOVER_B, 75, "run `epoch recover`");
        assert_eq!(report(&x)["state"], "pending", "{stop_at}");
        ok(epoch(&x, &["epoch", "recover"]));
        ok(epoch(&x, CLEAR));
    }
    // no epoch, leftovers of an interrupted end: kept by the claim, removed by the unflagged recovery
    let left = x.layout.leases_dir();
    fs::create_dir_all(&left).unwrap();
    fs::write(left.join("x"), "").unwrap();
    blocked(&x, RECOVER_B, 75, "run `epoch recover`");
    assert!(left.join("x").exists());
    ok(epoch(&x, &["epoch", "recover"]));
    assert!(!left.exists());
}

/// A rebind whose command stopped after its journal write (simulated by a rebind through the library): the journal
/// is of this boot now, so the retry is the unflagged command the refusal names, which rolls the begin back.
#[test]
fn the_retry_after_an_interrupted_rebind_is_the_unflagged_command() {
    let mut x = Lx::new();
    let stop = |s: &str| {
        if s == "AfterPlanned" {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    assert!(x.begin_as(Some(OLD_BOOT), None, stop).is_err());
    let adm = x.adm();
    let rebound = adm.epoch().lock().unwrap().rebind().unwrap();
    assert_eq!(rebound.phase, Phase::Planned);
    x.journal_settles();
    blocked(&x, RECOVER_B, 75, "run `epoch recover`");
    ok(epoch(&x, &["epoch", "recover"]));
    assert_eq!(report(&x)["state"], "none");
    ok(epoch(&x, CLEAR));
    assert_eq!(report(&x)["witnesses"][0]["state"], "absent");
}

/// Host-a rebooted since begin: a lease there and the plain end are refused (`WrongAnchor`, with a pointer to the
/// recovery), the epoch stays committed; `end --rebooted host-a` ends it with host-a fenced as it measures itself now
/// and removes its witness.
#[test]
fn a_remote_reboot_is_ended_with_its_measurement() {
    let mut x = Lx::new();
    x.begin_as(None, Some(OLD_BOOT), go).unwrap();
    assert_eq!(report(&x)["state"], "committed");
    let o = run(x.acquire(&["--hosts", "host-a"], &["true"]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    // (the drain of a refused end leaves its gate file, as every end's does)
    let journal = fs::read(x.layout.journal_dir().join("journal")).unwrap();
    let o = epoch(&x, END);
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(text(&o).contains("lease-recovery"), "{}", text(&o));
    assert_eq!(
        fs::read(x.layout.journal_dir().join("journal")).unwrap(),
        journal
    );
    assert!(x.a_state().join("lease/lease.lock").exists());
    assert_eq!(report(&x)["state"], "committed");
    ok(epoch(&x, END_A));
    assert_ended(&x);
}

/// Claims that the evidence does not support change nothing (75): host-a did not reboot; a host-a whose lease lock
/// was made anew; one whose lease lock is gone (and the measurement does not make it).
#[test]
#[ignore = "check-long: changes or queries the epoch through the CLI and remote witness subprocesses"]
fn unverified_remote_reboot_claims_are_refused_long() {
    let mut x = Lx::new();
    ok(epoch(&x, BEGIN));
    blocked(&x, END_A, 75, "did not reboot");
    ok(epoch(&x, END));
    x.begin_as(None, Some(OLD_BOOT), go).unwrap();
    let lock = x.a_state().join("lease/lease.lock");
    fs::remove_file(&lock).unwrap();
    blocked(&x, END_A, 75, "WrongAnchor");
    assert!(!lock.exists(), "the measurement made the lease lock");
    fs::write(&lock, "").unwrap();
    blocked(&x, END_A, 75, "lease lock file");
    assert_eq!(report(&x)["state"], "committed");
}

/// While host-a is unreachable (ssh fails, or hangs) every end refuses (75) within its bound and changes nothing, a
/// lock host's own rebind still works; once ssh is back the recovery goes through.
#[test]
#[ignore = "check-long: checks multiple production SSH timeouts before and after recovery"]
fn an_ssh_outage_fails_closed_until_it_ends_long() {
    let mut x = Lx::new();
    x.begin_as(Some(OLD_BOOT), Some(OLD_BOOT), go).unwrap();
    let ssh = x.e.t.join("fakebin/ssh");
    for broken in ["#!/bin/bash\nexit 255\n", "#!/bin/bash\nexec sleep 30\n"] {
        write_exe(&ssh, broken);
        let start = Instant::now();
        blocked(
            &x,
            &[
                "epoch",
                "end",
                "--frozen",
                "--timeout",
                "3",
                "--rebooted",
                "host-a",
            ],
            75,
            "",
        );
        assert!(start.elapsed() < Duration::from_secs(20));
    }
    ok(epoch(&x, RECOVER_B));
    for broken in ["#!/bin/bash\nexit 255\n", "#!/bin/bash\nexec sleep 30\n"] {
        write_exe(&ssh, broken);
        let start = Instant::now();
        blocked(&x, &["epoch", "end", "--frozen", "--timeout", "3"], 75, "");
        blocked(
            &x,
            &[
                "epoch",
                "end",
                "--frozen",
                "--timeout",
                "3",
                "--rebooted",
                "host-a",
            ],
            75,
            "",
        );
        assert!(start.elapsed() < Duration::from_secs(40));
    }
    write_exe(&ssh, common::FAKE_SSH);
    ok(epoch(&x, END_A));
    assert_ended(&x);
}

/// A recovery end killed after `Ending`: without the claim it is refused (75); the same command finishes it.
#[test]
fn an_interrupted_recovery_end_is_finished_by_the_same_command() {
    let mut x = Lx::new();
    x.begin_as(None, Some(OLD_BOOT), go).unwrap();
    kill_cli_at_pause(&x, END_A);
    assert_eq!(x.layout.status().status, Status::Pending(Phase::Ending));
    blocked(&x, END, 75, "WrongAnchor");
    ok(epoch(&x, END_A));
    assert_ended(&x);
}

/// With no epoch, `recover` removes what an end interrupted after the journal's removal left (`leases/`,
/// `admission/`), and refuses (75, nothing removed) while the journal lock is held; `clear-witness` finishes a
/// witness removal interrupted between its rename and the deletion.
#[test]
#[ignore = "check-long: changes or queries the epoch through the CLI and remote witness subprocesses"]
fn leftovers_of_an_interrupted_end_are_removed_long() {
    let x = Lx::new();
    ok(epoch(&x, BEGIN));
    ok(epoch(&x, END));
    for d in [
        x.layout.leases_dir(),
        x.layout.admission_dir().join("grants"),
    ] {
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("x"), "").unwrap();
    }
    let held = leo_lock::LeaseFd::try_lock(
        &x.layout.journal_dir().join("journal.lock"),
        Mode::Exclusive,
    )
    .unwrap()
    .unwrap();
    blocked(&x, &["epoch", "recover"], 75, "journal lock");
    drop(held);
    x.journal_settles();
    ok(epoch(&x, &["epoch", "recover"]));
    assert!(!x.layout.leases_dir().exists() && !x.layout.admission_dir().exists());
    let left = x.a_state().join("lease.retired.12.34");
    fs::create_dir_all(left.join("grants")).unwrap();
    ok(epoch(&x, CLEAR));
    assert!(!left.exists());
    ok(epoch(&x, BEGIN));
    ok(epoch(&x, END));
}
