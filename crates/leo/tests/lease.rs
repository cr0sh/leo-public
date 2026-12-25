//! Leases end to end through the real CLI, one Mac: the harness of `tests/common` in a short `/tmp` root, host-b
//! (rank 1, the lock host) in `$t`, host-a (rank 0) in `$t/a` (the fake ssh's `FAKE_REMOTE_HOME`, with its own state
//! dir, lease directory and GPU lock). A test begins its epoch through the library (`Epoch::lock`, `begin_managed`)
//! after asking host-a's anchor for its identity over the fake ssh, as a front end would; no command begins one.
//! Ends go through `end_epoch` with a fence over the same link.
//!
//! Covered: scoped launches whose ranks verify on both hosts (status with owner and timing); host selection,
//! timed modes; stale authority (copied `LEO_LEASE`, an ended grant's owner file, a record of a previous epoch);
//! transitions and uncertain states refusing everything; disconnects (an anchor that cannot start, an anchor
//! killed after the claim, the launcher's remote session killed); nested checks and GPU tests; bypass attempts
//! (commands without acquire, replayed and wrong-host capabilities, bad offer requests, a narrow lease for
//! `run`/`stop`, a nested acquire); and a detached remote descendant keeping the epoch from ending. Every wait is
//! bounded; synchronization is by exit status, files the commands write and lock probes.

mod common;

use common::*;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

use leo_lock::{EndError, LeaseFd, Mode};

#[path = "common/lease_fx.rs"]
mod lease_fx;

use lease_fx::*;

#[test]
fn no_epoch_refuses_scoped_work_and_creates_nothing() {
    let x = Lx::new();
    let s = x.status();
    assert_eq!(s["epoch"]["state"], "none");
    assert_eq!(
        (s["leases"].clone(), s["lease_queue"].clone()),
        (serde_json::json!([]), serde_json::json!([]))
    );
    let o = run(x.cmd(&["status"]));
    assert!(text(&o).contains("epoch: none"), "{}", text(&o));
    for flags in [
        &[][..],
        &["--hosts", "all"],
        &["--timed", "shared"],
        &["--shm", "none"],
    ] {
        let before = x.trees();
        let o = run(x.acquire(flags, &["true"]));
        assert_eq!(o.status.code(), Some(75), "{flags:?}: {}", text(&o));
        assert!(
            text(&o).contains("leoctl epoch begin --frozen"),
            "{}",
            text(&o)
        );
        assert_eq!(x.trees(), before, "{flags:?} changed the state");
    }
    let o = run(x.cmd(&["stop"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    for args in [&["serve"][..], &["hold"], &["hold", "--replace"]] {
        let before = x.trees();
        let o = run(x.cmd(args));
        assert_eq!(o.status.code(), Some(75), "{args:?}: {}", text(&o));
        let stderr = String::from_utf8_lossy(&o.stderr);
        assert!(
            stderr.contains("refused") && stderr.contains("leoctl epoch begin"),
            "{args:?}: {stderr}"
        );
        assert_eq!(x.trees(), before, "{args:?} changed the state");
    }
    // no lease or service state on either host
    for state in [x.e.state(), x.a_state()] {
        for name in [
            "epoch",
            "epoch-private",
            "admission",
            "leases",
            "service.json",
            "runs",
        ] {
            assert!(!state.join(name).exists(), "{}", state.join(name).display());
        }
    }
    assert!(!x.e.state().join("lease").exists());
    assert!(!x.a_state().join("lease").exists());
}

#[test]
#[ignore = "check-long: verifies the scoped CLI across live lease and anchor subprocesses"]
fn a_default_lease_runs_ranks_that_verify_on_both_hosts_long() {
    let mut x = Lx::new();
    x.begin();
    let s = x.status();
    assert_eq!(s["epoch"]["state"], "committed");
    assert!(s["epoch"].get("coarse").is_none(), "{s}");
    for key in ["lock", "run_lock", "segment"] {
        assert!(s.get(key).is_none(), "{key}: {s}");
    }
    let o = run(x.launch(&["verify"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let b = x.verified(&x.e.state(), 1);
    let a = x.verified(&x.a_state(), 0);
    assert_eq!(b["host"], "host-b");
    assert_eq!(a["host"], "host-a");
    for v in [&a, &b] {
        assert_eq!(v["hosts"], serde_json::json!(["host-a", "host-b"]));
        assert_eq!(v["timed"], "exclusive");
        assert_eq!(v["shm"], "none");
    }
    assert_eq!(a["grant"], b["grant"]);
    assert_eq!(a["epoch"], b["epoch"]);
    // everything was let go: host-a's GPU and lease locks, host-b's, the owner file
    for p in [
        x.a_state().join("gpu.lock"),
        x.a_state().join("lease/lease.lock"),
        x.e.state().join("gpu.lock"),
        x.e.state().join("timed.lock"),
    ] {
        eventually(&p.display().to_string(), || is_free(&p));
    }
    assert_eq!(fs::read_dir(x.e.state().join("leases")).unwrap().count(), 0);
    // the end's fence proves host-a empty
    x.end();
}

#[test]
#[ignore = "check-long: verifies the scoped CLI across live lease and anchor subprocesses"]
fn status_shows_a_running_lease_with_its_owner_and_timing_long() {
    let mut x = Lx::new();
    x.begin();
    let acq = spawn(x.launch(&["verify-hold"]));
    eventually("both ranks verified", || {
        rank_verified(&x.e.state(), 1) && rank_verified(&x.a_state(), 0)
    });
    let s = x.status();
    let leases = s["leases"].as_array().unwrap();
    assert_eq!(leases.len(), 1, "{s}");
    let l = &leases[0];
    assert_eq!(l["live"], true);
    assert_eq!(l["hosts"], serde_json::json!(["host-a", "host-b"]));
    assert_eq!(l["timed"], "exclusive");
    assert_eq!(l["pid"], acq.id());
    assert_eq!(l["duration_s"], 120);
    let since = l["since"].as_i64().unwrap();
    assert_eq!(l["expires"].as_i64().unwrap(), since + 120);
    assert_eq!(l["epoch"], s["epoch"]["id"]);
    assert_eq!(s["lease_queue"], serde_json::json!([]));
    let o = run(x.cmd(&["status"]));
    assert!(text(&o).contains("epoch: committed"), "{}", text(&o));
    // a signal to acquire stops the launch through its group, and the lease ends
    signal(&acq, libc::SIGTERM);
    let o = finish(acq);
    assert_eq!(o.status.code(), Some(143), "{}", text(&o));
    assert_eq!(x.status()["leases"], serde_json::json!([]));
    x.end();
}

#[test]
#[ignore = "check-long: verifies the scoped CLI across live lease and anchor subprocesses"]
fn hosts_are_selected_by_name_and_disjoint_leases_run_together_long() {
    let mut x = Lx::new();
    x.begin();
    let go = x.e.t.join("go");
    let hold = |host: &str, out: &str, timed: &str| {
        let script = format!(
            "{} --json lease verify --host host-b > '{}'; {}",
            leoctl(),
            x.e.t.join(out).display(),
            wait_for(&go)
        );
        spawn(x.acquire(&["--hosts", host, "--timed", timed], &["sh", "-c", &script]))
    };
    let b = hold("host-b", "b.json", "shared");
    let a = hold("host-a", "a.json", "shared");
    let lease_of = |out: &str| -> serde_json::Value {
        let p = x.e.t.join(out);
        eventually(out, || fs::read(&p).is_ok_and(|b| b.ends_with(b"\n")));
        events_of(&fs::read(&p).unwrap()).remove(0)
    };
    assert_eq!(lease_of("b.json")["hosts"], serde_json::json!(["host-b"]));
    assert_eq!(lease_of("a.json")["hosts"], serde_json::json!(["host-a"]));
    assert_ne!(lease_of("a.json")["grant"], lease_of("b.json")["grant"]);
    let leases = x.status()["leases"].as_array().unwrap().len();
    assert_eq!(leases, 2);
    // timed exclusive waits for the shared ones
    let o = run(x.cmd(&[
        "acquire",
        "--timeout",
        "1",
        "--duration",
        "5",
        "--hosts",
        "host-b",
        "--",
        "true",
    ]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    fs::write(&go, "").unwrap();
    for c in [a, b] {
        let o = finish(c);
        assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    }
    let o = run(x.acquire(&["--hosts", "host-b"], &["true"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    // an unknown name is a usage error; a launch needs every host
    for bad in ["host-c", "both"] {
        let o = run(x.acquire(&["--hosts", bad], &["true"]));
        assert_eq!(o.status.code(), Some(2), "{bad}: {}", text(&o));
    }
    for host in ["host-a", "host-b"] {
        let o = run(x.acquire(&["--hosts", host], &[leoctl(), "run", "--", "ok"]));
        assert_eq!(o.status.code(), Some(4), "{host}: {}", text(&o));
        assert!(
            text(&o).contains("a launch needs every host"),
            "{}",
            text(&o)
        );
        let o = run(x.acquire(&["--hosts", host], &[leoctl(), "stop"]));
        assert_eq!(o.status.code(), Some(4), "{host}: {}", text(&o));
    }
    assert!(x.e.runs().is_empty());
    x.end();
}

#[test]
#[ignore = "check-long: verifies the scoped CLI across live lease and anchor subprocesses"]
fn stale_authority_is_refused_long() {
    let mut x = Lx::new();
    x.begin();
    // a grant id with no descriptors: run, lease verify and a real rank refuse before any work
    let fake = "0123456789abcdef0123456789abcdef";
    for args in [&["run", "--", "ok"][..], &["lease", "verify"], &["stop"]] {
        let o = run({
            let mut c = x.cmd(args);
            c.env("LEO_LEASE", fake);
            c
        });
        assert_eq!(o.status.code(), Some(75), "{args:?}: {}", text(&o));
        assert!(
            text(&o).contains("does not verify"),
            "{args:?}: {}",
            text(&o)
        );
    }
    // nothing was launched
    assert!(x.e.runs().is_empty());
    let rank = |lease: Option<&str>| {
        let mut c = x.cmd(&[]);
        let envs: Vec<_> = c
            .get_envs()
            .map(|(k, v)| (k.to_owned(), v.map(|v| v.to_owned())))
            .collect();
        let mut r = Command::new(LEO);
        for (k, v) in envs {
            match v {
                Some(v) => r.env(k, v),
                None => r.env_remove(k),
            };
        }
        c.stdin(Stdio::null());
        r.args(["rank", "hello"]).env("MLX_RANK", "1");
        match lease {
            Some(l) => r.env("LEO_LEASE", l),
            None => r.env_remove("LEO_LEASE"),
        };
        run(r)
    };
    for lease in [Some(fake), None] {
        let o = rank(lease);
        assert_eq!(o.status.code(), Some(75), "{lease:?}: {}", text(&o));
        assert!(text(&o).contains("refused before any work"), "{}", text(&o));
    }
    // an acquire killed while its command holds the lease: the command keeps it; once it ends, status shows the
    // owner file as ended, and the next acquire sweeps it
    let go = x.e.t.join("go");
    let started = x.e.t.join("started");
    let script = format!("touch '{}'; {}", started.display(), wait_for(&go));
    // its output goes nowhere: the command keeps acquire's streams open after acquire is gone
    let mut acq = x.acquire(&["--hosts", "host-b"], &["sh", "-c", &script]);
    let mut acq = acq
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    eventually("started", || started.exists());
    signal(&acq, libc::SIGKILL);
    acq.wait().unwrap();
    let l = &x.status()["leases"][0];
    assert_eq!(l["live"], true, "{l}");
    let grant = l["grant"].as_str().unwrap().to_owned();
    fs::write(&go, "").unwrap();
    eventually("the lease ends with its command", || {
        x.status()["leases"][0]["live"] == false
    });
    // a record of that grant, under a later epoch: a process holding it (and a fresh epoch descriptor) is stale
    let record = x.e.state().join("admission/grants").join(&grant);
    assert!(record.exists());
    x.end();
    x.begin();
    let journal_lock = x.layout.journal_dir().join("journal.lock");
    let forged = format!(
        "use Fcntl qw(:flock); open(my $r, '<', '{}') or die; flock($r, LOCK_EX) or die; \
         open(my $j, '>>', '{}') or die; flock($j, LOCK_SH) or die; use POSIX qw(dup2); \
         dup2(fileno($r), 100); dup2(fileno($j), 101); \
         $^F = 200; exec '{}', 'lease', 'verify', '--host', 'host-b'",
        record.display(),
        journal_lock.display(),
        leoctl()
    );
    let o = run({
        let mut c = x.cmd(&[]);
        let envs: Vec<_> = c
            .get_envs()
            .map(|(k, v)| (k.to_owned(), v.map(|v| v.to_owned())))
            .collect();
        let mut p = Command::new("perl");
        for (k, v) in envs {
            match v {
                Some(v) => p.env(k, v),
                None => p.env_remove(k),
            };
        }
        c.stdin(Stdio::null());
        p.args(["-e", &forged]).env("LEO_LEASE", &grant);
        p
    });
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(text(&o).contains("not the committed one"), "{}", text(&o));
    // the next admission sweeps the old record and the owner file
    let o = run(x.acquire(&["--hosts", "host-b"], &["true"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(
        !x.e.state()
            .join("leases")
            .join(format!("{grant}.json"))
            .exists()
    );
    assert_eq!(x.status()["leases"], serde_json::json!([]));
    x.end();
}

#[test]
#[ignore = "check-long: verifies the scoped CLI across live lease and anchor subprocesses"]
fn transitions_and_uncertain_states_refuse_everything_long() {
    let mut x = Lx::new();
    let check = |x: &Lx, state: &str| {
        let before = x.trees();
        for args in [
            &["acquire", "--timeout", "1", "--duration", "1", "--", "true"][..],
            &["run", "--", "ok"],
            &["stop"],
        ] {
            let o = run(x.cmd(args));
            assert_eq!(o.status.code(), Some(75), "{state} {args:?}: {}", text(&o));
        }
        assert_eq!(x.trees(), before, "{state}");
        x.refuses_gated();
        assert_eq!(x.status()["epoch"]["state"], state);
    };
    // an orphan guard-looking link at the lock name, no epoch dirs
    std::os::unix::fs::symlink("/nonexistent", x.layout.lock()).unwrap();
    check(&x, "orphan");
    fs::remove_file(x.layout.lock()).unwrap();
    // a begin stopped at Intent, then one stopped at Planned (as a crash would)
    for step in ["AfterIntent", "AfterPlanned"] {
        let r = x.begin_hooked(|s| {
            if s == step {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        });
        assert!(r.is_err());
        check(&x, "pending");
        let adm = x.adm();
        let mut locked = adm.epoch().lock().unwrap();
        assert!(locked.recover().is_ok());
        drop(locked);
        x.journal_settles();
        for d in [
            x.layout.journal_dir(),
            x.layout.private_dir(),
            x.layout.admission_dir(),
        ] {
            fs::remove_dir_all(d).unwrap();
        }
    }
    // a corrupt journal
    for d in [x.layout.journal_dir(), x.layout.private_dir()] {
        fs::create_dir(d).unwrap();
    }
    fs::write(x.layout.journal_dir().join("journal"), "nonsense\n").unwrap();
    check(&x, "corrupt");
    fs::remove_file(x.layout.journal_dir().join("journal")).unwrap();
    for d in [x.layout.journal_dir(), x.layout.private_dir()] {
        fs::remove_dir(d).unwrap();
    }
    // committed, with the journal lock held (a begin, end or recover in progress): no admission
    x.begin();
    {
        let adm = x.adm();
        let _held = adm.epoch().lock().unwrap();
        let o = run(x.acquire(&["--hosts", "host-b"], &["true"]));
        assert_eq!(o.status.code(), Some(75), "{}", text(&o));
        assert!(text(&o).contains("in progress"), "{}", text(&o));
        assert_eq!(x.status()["epoch"]["state"], "committed");
    }
    x.journal_settles();
    x.end();
}

#[test]
#[ignore = "check-long: verifies the scoped CLI across live lease and anchor subprocesses"]
fn bypass_attempts_are_refused_long() {
    let mut x = Lx::new();
    x.begin();
    let before = x.trees();
    for args in [&["run", "--", "ok"][..], &["stop"]] {
        let o = run(x.cmd(args));
        assert_eq!(o.status.code(), Some(75), "{args:?}: {}", text(&o));
        assert!(text(&o).contains("leoctl acquire"), "{}", text(&o));
    }
    // only `leoctl hold` fills a segment; an attach with nothing resident refuses; neither touches anything
    let o = run(x.acquire(&["--shm", "fill"], &["true"]));
    assert_eq!(o.status.code(), Some(4), "{}", text(&o));
    let o = run(x.acquire(&["--shm", "attach"], &["true"]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(text(&o).contains("nothing to attach to"), "{}", text(&o));
    let o = run(x.acquire(&["--generation", &"0".repeat(32)], &["true"]));
    assert_eq!(o.status.code(), Some(2), "{}", text(&o));
    assert_eq!(x.trees(), before);
    // Under a lease, acquire never nests.
    let o = run(x.acquire(
        &["--hosts", "host-b"],
        &[
            leoctl(),
            "acquire",
            "--timeout",
            "1",
            "--duration",
            "1",
            "--",
            "true",
        ],
    ));
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    let o = run(x.acquire(&["--hosts", "host-b"], &[leoctl(), "hold"]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    // capabilities: one claim per offer, for its host only; offers only for the lease's remote hosts
    let offer = x.e.t.join("offer.pl");
    write_script(
        &offer,
        r#"#!/usr/bin/perl
use strict; use warnings; use JSON::PP;
my ($req) = @ARGV;
open(my $s, '+<&=', 103) or die "fd 103: $!";
$s->autoflush(1);
print $s ($req =~ /^\d+$/ ? "{\"host\":$req,\"claim_ms\":30000}" : $req), "\n";
my $reply = <$s> // die "no reply";
my $r = decode_json($reply);
print $r->{capability} ? JSON::PP->new->canonical->encode($r->{capability}) : "refused: $r->{refused}", "\n";
"#,
    );
    let exec = |name: &str, host: u32| {
        format!(
            "env -u LEO_LEASE -u LEO_LEASE_OFFER HOME='{}' '{LEO}' lease-exec --host {host} -- sh -c 'echo ran' > '{t}/{name}.out' 2> '{t}/{name}.err'; echo $? >> '{t}/{name}.out'",
            x.a.display(),
            t = x.e.t.display()
        )
    };
    let script = format!(
        "set -u; t='{t}'\n\
         cap=$(perl '{o}' 0)\n\
         printf '%s\\n' \"$cap\" | {first}\n\
         printf '%s\\n' \"$cap\" | {replay}\n\
         cap2=$(perl '{o}' 0)\n\
         printf '%s\\n' \"$cap2\" | {wrong}\n\
         printf '%s\\n' \"$cap2\" | sed 's/\"lease\":\"[0-9a-f]*\"/\"lease\":\"0123456789abcdef0123456789abcdef\"/' | {other}\n\
         printf '%s\\n' \"$cap2\" | {right}\n\
         perl '{o}' 1 > \"$t/local.out\"\n\
         perl '{o}' 7 > \"$t/outside.out\"\n\
         perl '{o}' 'nonsense' > \"$t/bad.out\"\n",
        t = x.e.t.display(),
        o = offer.display(),
        first = exec("first", 0),
        replay = exec("replay", 0),
        wrong = exec("wrong", 1),
        other = exec("other", 0),
        right = exec("right", 0),
    );
    let sh = x.e.t.join("offers.sh");
    write_script(&sh, &script);
    let o = run(x.acquire(&[], &["/bin/sh", sh.to_str().unwrap()]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let read = |n: &str| fs::read_to_string(x.e.t.join(n)).unwrap_or_default();
    assert_eq!(read("first.out"), "ran\n0\n", "{}", read("first.err"));
    // the wrong-host and wrong-lease attempts consumed nothing: the offer still claims on its own host
    assert_eq!(read("right.out"), "ran\n0\n", "{}", read("right.err"));
    for n in ["replay", "wrong", "other"] {
        assert_eq!(
            read(&format!("{n}.out")),
            "75\n",
            "{n}: {}",
            read(&format!("{n}.err"))
        );
    }
    assert!(
        read("replay.err").contains("nothing runs"),
        "{}",
        read("replay.err")
    );
    assert!(
        read("wrong.err").contains("the capability is for host 0, this is host 1"),
        "{}",
        read("wrong.err")
    );
    for n in ["local.out", "outside.out"] {
        assert!(
            read(n).contains("refused: host")
                && read(n).contains("is not a remote host of this lease"),
            "{n}: {}",
            read(n)
        );
    }
    assert!(
        read("bad.out").starts_with("refused: a malformed request"),
        "{}",
        read("bad.out")
    );
    // no offer channel without remote hosts in the lease, and none outside a lease
    let o = run(x.acquire(
        &["--hosts", "host-b"],
        &["sh", "-c", "[ -z \"${LEO_LEASE_OFFER+x}\" ] && echo none"],
    ));
    assert_eq!(String::from_utf8_lossy(&o.stdout), "none\n", "{}", text(&o));
    x.end();
}

#[test]
#[ignore = "check-long: verifies the scoped CLI across live lease and anchor subprocesses"]
fn disconnects_never_release_by_assumption_long() {
    let mut x = Lx::new();
    x.begin();
    // an anchor that cannot start (host-a's lease directory gone): not admitted, nothing held
    let lease = x.a_state().join("lease");
    fs::rename(&lease, x.a_state().join("lease.away")).unwrap();
    let o = run(x.launch(&["ok"]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(is_free(&x.e.state().join("gpu.lock")));
    assert!(x.e.runs().is_empty());
    fs::rename(x.a_state().join("lease.away"), &lease).unwrap();
    // the anchor killed after the claim: host-a's rank keeps its lease; acquire's end does not call it released
    x.clear_pids();
    let acq = spawn(x.launch(&["verify-hold"]));
    eventually("host-a's rank verified", || rank_verified(&x.a_state(), 0));
    let anchor = x.ssh_pid("lease-anchor");
    // SAFETY: SIGKILL to the anchor session this test's acquire started (pid recorded by the fake ssh).
    unsafe { libc::kill(anchor, libc::SIGKILL) };
    assert!(
        !is_free(&x.a_state().join("gpu.lock")),
        "the claimed rank keeps host-a's GPU"
    );
    signal(&acq, libc::SIGTERM);
    let o = finish(acq);
    assert_eq!(o.status.code(), Some(143), "{}", text(&o));
    let t = text(&o);
    assert!(
        t.contains("may still hold the lease") || t.contains("was claimed"),
        "{t}"
    );
    eventually("host-a's GPU", || is_free(&x.a_state().join("gpu.lock")));
    // the launcher's remote session killed: lease-exec reads the end of its input and stops the rank's group
    let _ = fs::remove_dir_all(x.a_state().join("runs"));
    x.clear_pids();
    let acq = spawn(x.launch(&["verify-hold"]));
    eventually("host-a's rank verified", || rank_verified(&x.a_state(), 0));
    let relay = x.ssh_pid("lease-exec");
    // SAFETY: SIGKILL to the remote rank's ssh session (the relay) this test's launch started.
    unsafe { libc::kill(relay, libc::SIGKILL) };
    for p in [
        x.a_state().join("gpu.lock"),
        x.a_state().join("lease/lease.lock"),
    ] {
        eventually(&p.display().to_string(), || is_free(&p));
    }
    let o = finish(acq);
    assert_ne!(o.status.code(), Some(0), "{}", text(&o));
    x.end();
}

#[test]
fn checks_nest_only_under_a_lease_that_verifies() {
    let mut x = Lx::new();
    x.begin();
    let wrapper = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/timed-lock.pl");
    let timed = x.e.state().join("timed.lock");
    let check = |lock: &Path| {
        vec![
            "perl".to_owned(),
            wrapper.display().to_string(),
            lock.display().to_string(),
            "sh".into(),
            "-c".into(),
            "printf %s \"$LEO_TIMED_LOCK\"".into(),
        ]
    };
    let strs = |v: &[String]| v.iter().map(String::as_str).collect::<Vec<_>>().join(" ");
    let c = check(&timed);
    let args: Vec<&str> = c.iter().map(String::as_str).collect();
    // nested under a default lease: takes nothing, runs at once
    let o = run(x.acquire(&["--hosts", "host-b"], &args));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(String::from_utf8_lossy(&o.stdout), "held");
    // timed none: refused before anything is taken
    let o = run(x.acquire(&["--hosts", "host-b", "--timed", "none"], &args));
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(
        text(&o).contains("needs the lease's timed lock"),
        "{}",
        text(&o)
    );
    // another lock than the lease's
    let other = check(&x.e.t.join("other.lock"));
    let o = run(x.acquire(&["--hosts", "host-b"], &["sh", "-c", &strs(&other)]));
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(
        text(&o).contains("does not verify for a check"),
        "{}",
        text(&o)
    );
    assert!(!x.e.t.join("other.lock").exists());
    // no leoctl on PATH under a lease
    let o = run(x.acquire(
        &["--hosts", "host-b"],
        &["sh", "-c", &format!("PATH=/usr/bin:/bin {}", strs(&c))],
    ));
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(
        text(&o).contains("does not verify for a check"),
        "{}",
        text(&o)
    );
    // a forged lease with the marker, outside any acquire: refused, the timed lock never taken
    let o = run({
        let mut cmd = x.cmd(&[]);
        let envs: Vec<_> = cmd
            .get_envs()
            .map(|(k, v)| (k.to_owned(), v.map(|v| v.to_owned())))
            .collect();
        let mut p = Command::new(&c[0]);
        for (k, v) in envs {
            match v {
                Some(v) => p.env(k, v),
                None => p.env_remove(k),
            };
        }
        cmd.stdin(Stdio::null());
        p.args(&c[1..])
            .env("LEO_LEASE", "0123456789abcdef0123456789abcdef")
            .env("LEO_TIMED_LOCK", "held");
        p
    });
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(o.stdout.is_empty());
    // a GPU test nests (`gpu.lock.run`) under a lease of this host, and fails at once under one without it
    let exe = std::env::current_exe().unwrap();
    let gpu = |hosts: &str| {
        run({
            let mut c = x.acquire(
                &["--hosts", hosts],
                &[
                    exe.to_str().unwrap(),
                    "gpu_test_role",
                    "--exact",
                    "--nocapture",
                    "--test-threads=1",
                ],
            );
            c.env("LEO_LEASE_TEST_ROLE", "gpu")
                .env("LEO_TEST_MEM_AVAILABLE_BYTES", "1000000000000000")
                .env("LEO_GPU_LOCK_TIMEOUT", "5");
            c
        })
    };
    let o = gpu("host-b");
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(text(&o).contains("gpu test nested"), "{}", text(&o));
    assert!(x.e.state().join("gpu.lock.run").exists());
    let o = gpu("host-a");
    assert_ne!(o.status.code(), Some(0), "{}", text(&o));
    assert!(text(&o).contains("holds no GPU lock"), "{}", text(&o));
    x.end();
}

/// The GPU test role of [`checks_nest_only_under_a_lease_that_verifies`] and
/// [`nested_markers_need_a_lease_under_an_epoch`]: a no-op unless one of them runs it.
#[test]
fn gpu_test_role() {
    if std::env::var_os("LEO_LEASE_TEST_ROLE").is_none_or(|r| r != "gpu") {
        return;
    }
    let _turn = leo_lock::test_gpu::gpu_test_lock(0);
    println!("gpu test nested");
}

#[test]
#[ignore = "check-long: verifies the scoped CLI across live lease and anchor subprocesses"]
fn a_detached_remote_descendant_keeps_the_epoch_from_ending_long() {
    let mut x = Lx::new();
    x.begin();
    let o = run(x.launch(&["detach"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let [b_pid] = detached_pids(&x.e.state(), 1)[..] else {
        panic!("host-b's detached pid")
    };
    let [a_pid] = detached_pids(&x.a_state(), 0)[..] else {
        panic!("host-a's detached pid")
    };
    // host-b's keeps the journal lock: the drain times out; host-a's keeps lease.lock: the fence fails
    assert!(x.end_within(Duration::from_millis(500)).is_err());
    // SAFETY: SIGKILL to the detached descendant this test's launch started (pid from its own file).
    unsafe { libc::kill(b_pid, libc::SIGKILL) };
    let journal = x.layout.journal_dir().join("journal.lock");
    eventually("host-b's descendant gone", || {
        LeaseFd::try_lock(&journal, Mode::Exclusive)
            .unwrap()
            .is_some()
    });
    let e = x.end_within(Duration::from_millis(500)).unwrap_err();
    assert!(matches!(e, EndError::Remote(_)), "{e:?}");
    assert_eq!(x.status()["epoch"]["state"], "committed");
    let o = run(x.cmd(&["run", "--", "ok"]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    // SAFETY: as above, host-a's.
    unsafe { libc::kill(a_pid, libc::SIGKILL) };
    eventually("host-a's lease lock", || {
        is_free(&x.a_state().join("lease/lease.lock"))
    });
    x.end();
    let o = run(x.acquire(&[], &["true"]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(
        text(&o).contains("leoctl epoch begin --frozen"),
        "{}",
        text(&o)
    );
    assert_eq!(x.status()["epoch"]["state"], "none");
}

/// An unleased rank invoked directly on host-a (no journal there) refuses while host-a's witness of an epoch (its
/// lease directory) stands or cannot be looked at, and also when the witness is absent. Host-b refuses an
/// unleased rank for every journal state.
#[test]
fn an_unleased_rank_refuses_while_an_epoch_may_cover_its_host() {
    let mut x = Lx::new();
    let rank = |x: &Lx, home: &Path, r: usize| {
        run(x.leo_on(
            home,
            r,
            &["rank", "failtest", "--case", "ok", "--rows", "0"],
        ))
    };
    let refuses = |x: &Lx, what: &str| {
        let o = rank(x, &x.a, 0);
        assert_eq!(o.status.code(), Some(75), "{what}: {}", text(&o));
        assert!(text(&o).contains("refused before any work"), "{}", text(&o));
    };
    refuses(&x, "no epoch");
    // a begin stopped after Planned (as a crash would): host-a's witness stands, host-b's journal is pending
    let r = x.begin_hooked(|s| {
        if s == "AfterPlanned" {
            std::ops::ControlFlow::Break(())
        } else {
            std::ops::ControlFlow::Continue(())
        }
    });
    assert!(r.is_err());
    refuses(&x, "pending");
    let o = rank(&x, &x.e.t, 1);
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    // rolled back on host-b: host-a's witness is still there (only a fenced end removes it), so it still refuses
    let adm = x.adm();
    let mut locked = adm.epoch().lock().unwrap();
    locked.recover().unwrap();
    drop(locked);
    x.journal_settles();
    refuses(&x, "rolled back, witness left");
    let o = rank(&x, &x.e.t, 1);
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(
        text(&o).contains("leoctl epoch begin --frozen"),
        "{}",
        text(&o)
    );
    // committed
    x.begin();
    refuses(&x, "committed");
    let o = rank(&x, &x.e.t, 1);
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    // A fenced end removes the witness but does not authorize new work.
    x.end();
    refuses(&x, "ended");
    // a witness that cannot be looked at refuses too
    fs::set_permissions(x.a_state(), fs::Permissions::from_mode(0o000)).unwrap();
    let o = rank(&x, &x.a, 0);
    fs::set_permissions(x.a_state(), fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
}

/// A forged marker cannot nest against another lease's timed lock or GPU: on host-b the journal refuses
/// it, and on host-a the lease witness does.
#[test]
fn nested_markers_need_a_lease_under_an_epoch() {
    let mut x = Lx::new();
    let wrapper = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/timed-lock.pl");
    let check = |state: &Path| {
        vec![
            "perl".to_owned(),
            wrapper.display().to_string(),
            state.join("timed.lock").display().to_string(),
            "sh".into(),
            "-c".into(),
            "printf ran".into(),
        ]
    };
    let exe = std::env::current_exe().unwrap();
    let role = [
        exe.to_str().unwrap(),
        "gpu_test_role",
        "--exact",
        "--nocapture",
        "--test-threads=1",
    ];
    let with_role = |mut c: Command| {
        c.env("LEO_LEASE_TEST_ROLE", "gpu")
            .env("LEO_TEST_MEM_AVAILABLE_BYTES", "1000000000000000")
            .env("LEO_GPU_LOCK_TIMEOUT", "5");
        c
    };
    let c = check(&x.e.state());
    // a committed epoch, and another lease holding host-b's timed lock (exclusive) and GPU
    x.begin();
    let go = x.e.t.join("go");
    let started = x.e.t.join("started");
    let script = format!("touch '{}'; {}", started.display(), wait_for(&go));
    let mut holder = x.acquire(&["--hosts", "host-b"], &["sh", "-c", &script]);
    let mut holder = holder
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    eventually("the other lease", || started.exists());
    // a forged check marker with no lease: refused, nothing run or taken
    let o = run({
        let mut p = x.plain(&c[0]);
        p.args(&c[1..]).env("LEO_TIMED_LOCK", "held");
        p
    });
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(o.stdout.is_empty());
    assert!(
        text(&o).contains("is not trusted without a lease"),
        "{}",
        text(&o)
    );
    // a forged GPU marker with no lease: refused at once, not nested beside the other lease's GPU
    let o = run({
        let mut p = with_role(x.plain(role[0]));
        p.args(&role[1..]).env("LEO_GPU_LOCK", "held");
        p
    });
    assert_ne!(o.status.code(), Some(0), "{}", text(&o));
    assert!(text(&o).contains("is not trusted"), "{}", text(&o));
    assert!(!text(&o).contains("gpu test nested"), "{}", text(&o));
    // on host-a (no journal) its witness refuses a forged check marker too
    let ca = check(&x.a_state());
    let o = run({
        let mut p = x.plain(&ca[0]);
        p.args(&ca[1..])
            .env("HOME", &x.a)
            .env("LEO_TIMED_LOCK", "held");
        p
    });
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(text(&o).contains("lease stands"), "{}", text(&o));
    fs::write(&go, "").unwrap();
    assert_eq!(holder.wait().unwrap().code(), Some(0));
    x.end();
}

/// A lease that outlives its command (a detached descendant holds it) keeps its owner file, so status still shows its
/// owner and timing; status never shows a read failure as absence; the owner file goes once the grant has ended.
#[test]
#[ignore = "check-long: verifies the scoped CLI across live lease and anchor subprocesses"]
fn status_keeps_a_surviving_lease_and_says_what_it_cannot_read_long() {
    let mut x = Lx::new();
    x.begin();
    let pid_file = x.e.t.join("descendant.pid");
    let script = format!(
        "perl -e 'setpgrp(0, 0); sleep 600' < /dev/null > /dev/null 2>&1 & echo $! > '{}'",
        pid_file.display()
    );
    let o = run(x.acquire(
        &["--hosts", "host-b", "--purpose", "detached"],
        &["sh", "-c", &script],
    ));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(text(&o).contains("outlives its command"), "{}", text(&o));
    let pid: i32 = fs::read_to_string(&pid_file)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let s = x.status();
    let l = &s["leases"][0];
    assert_eq!(l["live"], true, "{s}");
    assert_eq!(l["purpose"], "detached");
    assert!(
        l["pid"].is_u64() && l["since"].is_i64() && l["expires"].is_i64(),
        "{l}"
    );
    assert_eq!(
        l["expires"].as_i64().unwrap(),
        l["since"].as_i64().unwrap() + 120
    );
    assert_eq!(
        (s["leases_error"].clone(), s["lease_queue_error"].clone()),
        (serde_json::Value::Null, serde_json::Value::Null)
    );
    assert_eq!(s["lease_queue"], serde_json::json!([]));
    // unreadable grants and queue: unknown, with the error; never ended or empty
    let grants = x.e.state().join("admission/grants");
    let queue = x.e.state().join("admission/queue");
    for d in [&grants, &queue] {
        fs::set_permissions(d, fs::Permissions::from_mode(0o000)).unwrap();
    }
    let s = x.status();
    let human = run(x.cmd(&["status"]));
    for d in [&grants, &queue] {
        fs::set_permissions(d, fs::Permissions::from_mode(0o700)).unwrap();
    }
    assert_eq!(s["leases"][0]["live"], serde_json::Value::Null, "{s}");
    assert_eq!(s["leases"][0]["purpose"], "detached");
    assert!(s["leases_error"].is_string(), "{s}");
    assert_eq!(s["lease_queue"], serde_json::Value::Null, "{s}");
    assert!(s["lease_queue_error"].is_string(), "{s}");
    assert!(
        text(&human).contains("unknown") && text(&human).contains("incomplete"),
        "{}",
        text(&human)
    );
    // the descendant gone: ended, its owner file still kept, then swept by the next acquire
    kill_if(pid, "sleep 600");
    eventually("the lease ended", || {
        x.status()["leases"][0]["live"] == false
    });
    assert_eq!(x.status()["leases"][0]["purpose"], "detached");
    let o = run(x.acquire(&["--hosts", "host-b"], &["true"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(x.status()["leases"], serde_json::json!([]));
    x.end();
}

/// A grant record that is held but does not read is uncertainty, not an ended grant: the sweep of the next acquire keeps
/// its owner file, and status shows the lease live with the error. Once nothing holds it, it is swept.
#[test]
#[ignore = "check-long: coordinates concurrent CLI or lease processes through the epoch lifecycle"]
fn an_owner_stays_while_its_held_record_does_not_read_long() {
    let mut x = Lx::new();
    x.begin();
    // one scoped acquire makes the admission's directories
    let o = run(x.acquire(&["--hosts", "host-b"], &["true"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let id = format!("{:032x}", 7);
    let record = x.e.state().join("admission/grants").join(&id);
    fs::write(&record, "not a grant record").unwrap();
    let held = LeaseFd::try_lock(&record, Mode::Exclusive)
        .unwrap()
        .unwrap();
    let owner = x.e.state().join("leases").join(format!("{id}.json"));
    fs::write(
        &owner,
        serde_json::json!({
            "grant": id, "epoch": "e", "pid": 1, "purpose": "held", "hosts": ["host-b"], "timed": "none",
            "shm": "none", "since": 1, "duration_s": 2, "expires": 3,
        })
        .to_string(),
    )
    .unwrap();
    // an acquire (its sweep, its admission) keeps both
    let o = run(x.acquire(&["--hosts", "host-b"], &["true"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(owner.exists() && record.exists());
    let s = x.status();
    let l = &s["leases"][0];
    assert_eq!(
        (l["grant"].as_str(), l["live"].clone()),
        (Some(id.as_str()), serde_json::json!(true)),
        "{s}"
    );
    assert_eq!(l["purpose"], "held");
    assert!(
        l["error"]
            .as_str()
            .is_some_and(|e| e.contains("grant record does not read")),
        "{s}"
    );
    assert!(
        s["leases_error"].as_str().is_some_and(|e| e.contains(&id)),
        "{s}"
    );
    // nothing holds it any more: the next acquire sweeps the owner file and the record
    drop(held);
    let o = run(x.acquire(&["--hosts", "host-b"], &["true"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(!owner.exists() && !record.exists());
    assert_eq!(x.status()["leases"], serde_json::json!([]));
    x.end();
}

/// Without the operator's freeze attestation, begin refuses before changing state.
#[test]
fn epoch_begin_requires_frozen() {
    let x = Lx::new();
    let before = x.trees();
    let o = run(x.cmd(&["epoch", "begin"]));
    assert_eq!(o.status.code(), Some(4), "{}", text(&o));
    assert!(text(&o).contains("--frozen"), "{}", text(&o));
    assert_eq!(x.trees(), before);
}
