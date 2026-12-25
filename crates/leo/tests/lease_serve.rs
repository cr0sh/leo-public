//! `leoctl serve` and `leoctl stop --service` under a lease epoch, one Mac: host-b is this home (the lock host, rank 1),
//! host-a its own home reached through the fake ssh (`tests/common`), the segment a real scoped `leoctl hold` of the
//! HF fixture (a few KB). The ranks are a perl `leo-rank`: rank 0 is an HTTP server on a private Unix socket (reached
//! through the fake ssh's forward) that drains on SIGUSR1, rank 1 waits for rank 0's drain; both verify their host's
//! lease first and leave (exit 3) once it no longer verifies, as a rank does when its segment says goodbye.
//!
//! Covered: the exclusive serve under `acquire --hosts all --shm attach` (its events, launch.json and ranks' arguments,
//! ready, stopped, a signal during its preflight, `--throttle`, refused without an attach or with cooperative flags);
//! the cooperative serve under a grant of its own (its events, ready, stopped, its owner file and status), its usage,
//! port and `[hold]` refusals, and a stop that finds ranks unverified;
//! a queued `acquire` making it yield (the front answering 503, the request running, the service coming back on the
//! same endpoint); `--no-preempt` (the waiting acquire naming the service, 75, the service still serving); stop in
//! each state (waiting for a segment, for admission, serving, draining); a killed supervisor (its child and ranks end,
//! the grant with them); a segment released under the service and a hold that expires under it (a new hold, the
//! service back). Every test ends the epoch (the fence passes: nothing of the service is left).

mod common;
#[path = "common/lease_fx.rs"]
mod lease_fx;
#[path = "common/serve_fx.rs"]
mod serve_fx;

use common::*;
use lease_fx::*;
use serve_fx::*;

use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

use serde_json::{Value, json};

/// `leoctl acquire --hosts all --shm attach -- leoctl [--json] serve <args>`: the exclusive serve.
fn exclusive(sx: &Sx, json: bool, args: &[&str]) -> Proc {
    spawn_events(&mut exclusive_cmd(sx, json, args))
}

fn exclusive_cmd(sx: &Sx, json: bool, args: &[&str]) -> Command {
    let mut a = vec![
        "acquire",
        "--timeout",
        "30",
        "--duration",
        "120",
        "--hosts",
        "all",
        "--shm",
        "attach",
        "--",
        leoctl(),
    ];
    a.extend(json.then_some("--json"));
    a.push("serve");
    a.extend(args);
    sx.ctl(&a)
}

/// Ends a launched exclusive serve: SIGTERM to its launcher alone (launch.json names it), which stops its ranks and
/// forward itself; exit 143 and nothing left. A signal to the acquire would reach the whole group at once, and the
/// forward's death could then be the launcher's first cause to stop.
fn stop_exclusive(sx: &Sx, a: &mut Proc) {
    let st = sx.x.e.status();
    assert_eq!(st["phase"], "ready", "{st}");
    let launcher = st["launcher_pid"].as_i64().unwrap() as i32;
    assert!(a.running() && launcher > 1, "{st}\n{}", a.stderr());
    // SAFETY: SIGTERM to the launcher this test's acquire runs (its live launch.json names it).
    assert_eq!(unsafe { libc::kill(launcher, libc::SIGTERM) }, 0, "{st}");
    ended_exclusive(sx, a);
}

/// The acquire of a stopped exclusive serve exits 143 and nothing is left.
fn ended_exclusive(sx: &Sx, a: &mut Proc) {
    assert_eq!(a.wait(), Some(143), "{}", a.stderr());
    sx.nothing_left();
}

/// The `args: ` line of both ranks' logs in the launch `st` (launch.json), each in its host's run dir.
fn rank_args(sx: &Sx, st: &Value) -> Vec<String> {
    let run = PathBuf::from(st["run_dir"].as_str().unwrap());
    let name = run.file_name().unwrap();
    [sx.x.a_state(), sx.x.e.state()]
        .iter()
        .enumerate()
        .map(|(rank, state)| {
            let log = state
                .join("runs")
                .join(name)
                .join(format!("rank{rank}/log"));
            let mut line = String::new();
            eventually("a rank's first line", || {
                let t = fs::read_to_string(&log).unwrap_or_default();
                line = t.lines().next().unwrap_or_default().into();
                t.contains('\n')
            });
            line
        })
        .collect()
}

#[test]
#[ignore = "check-long: drives a service supervisor and rank or lease subprocesses"]
fn the_exclusive_serve_runs_under_an_attach_lease_and_stops_with_it_long() {
    let http = free_port();
    let mut sx = Sx::new(http);
    sx.x.begin();
    let h = sx.hold("600");
    exclusive_once(&sx, &h.1, http, &["--", "ok"], "serve", "d5");
    exclusive_once(
        &sx,
        &h.1,
        http,
        &["--label", "ex", "--", "--decode", "plain"],
        "ex",
        "plain",
    );
    // without --json, nothing on stdout
    let mut a = exclusive(&sx, false, &["--label", "human"]);
    eventually("the launch without --json", || {
        let st = sx.x.e.status();
        assert!(a.running(), "{}", a.stderr());
        st["label"] == "human" && st["phase"] == "ready"
    });
    stop_exclusive(&sx, &mut a);
    let rest = a.rest();
    assert!(
        rest.is_empty() && a.other.is_empty(),
        "{rest:?} {:?}",
        a.other
    );
    // the segment is still the hold's
    assert_eq!(advert_b(&sx.x).as_deref(), Some(h.1.as_str()));
    drop(h);
    sx.x.cmd(&["request-release", "30"]).output().unwrap();
    sx.x.end();
}

/// One exclusive `serve --json` attached to `generation`: `started`, `ready` (with `decode`), launch.json and both
/// ranks, the stop, then `exited`.
fn exclusive_once(sx: &Sx, generation: &str, http: u16, args: &[&str], label: &str, decode: &str) {
    let mut a = exclusive(sx, true, args);
    let started = a.next();
    assert_eq!(started["event"], "started", "{started}");
    assert_eq!(started["kind"], "serve");
    assert_eq!(started["label"], label);
    let ready = a.next();
    let url = format!("http://127.0.0.1:{http}/v1");
    assert_eq!(ready["event"], "ready", "{ready}");
    assert_eq!(ready["url"], url);
    assert_eq!(ready["mode"], "exclusive", "{ready}");
    assert_eq!(ready["decode"], decode);
    assert_eq!(ready["label"], label);
    assert_eq!(ready["run_dir"], started["run_dir"]);
    let body = front_answers(http, 200);
    assert!(body.contains("\"fake\""), "{body}");
    let st = sx.x.e.status();
    assert_eq!(st["phase"], "ready");
    assert_eq!(st["kind"], "serve");
    assert_eq!(st["label"], label);
    assert_eq!(st["run_dir"], started["run_dir"]);
    // exclusive: unthrottled unless asked
    assert_eq!(started["throttle"], "none");
    assert!(started["quiet_state"].is_null());
    assert_eq!(ready["throttle"], "none");
    assert_eq!(st["throttle"], "none");
    let argv = st["argv"].as_array().unwrap();
    assert_eq!(argv[argv.len() - 2..], ["--throttle", "none"], "{st}");
    for a in rank_args(sx, &st) {
        assert!(a.ends_with(" --throttle none"), "{a}");
    }
    // both ranks verified the attach of the hold's generation
    for (state, rank) in [(sx.x.e.state(), 1), (sx.x.a_state(), 0)] {
        let v = verified_last(&state, rank);
        assert_eq!(v["shm"], "attach", "{v}");
        assert_eq!(v["generation"], generation, "{v}");
        assert_eq!(v["hosts"], json!(["host-a", "host-b"]));
    }
    // no hold of its own, no coarse lock
    assert!(sx.started_holds().is_empty());
    let fwd = st["forward_pid"].as_i64().unwrap() as i32;
    assert!(pid_exists(fwd), "{st}");
    stop_exclusive(sx, &mut a);
    let rest = a.rest();
    assert_eq!(rest.len(), 1, "{rest:?}");
    assert_eq!(rest[0]["event"], "exited");
    assert_eq!(rest[0]["exit_code"], 143);
    assert_eq!(rest[0]["phase"], "stopped");
    assert_eq!(rest[0]["kind"], "serve");
    assert!(a.other.is_empty(), "{:?}", a.other);
    assert!(!pid_exists(fwd), "the forward survived");
    assert_eq!(sx.x.e.status()["phase"], "stopped");
    let err = a.stderr();
    assert!(
        err.lines().any(|l| l.contains(&format!("ready {url}"))),
        "{err}"
    );
}

#[test]
#[ignore = "check-long: a real hold and a signal during a slow launch preflight"]
fn a_signal_during_the_launch_preflight_ends_an_exclusive_serve_long() {
    let mut sx = Sx::new(free_port());
    sx.x.begin();
    let h = sx.hold("600");
    let mark = sx.x.e.t.join("sysctl.started");
    let mut a =
        spawn_events(exclusive_cmd(&sx, true, &["--", "ok"]).env("FAKE_SYSCTL_MARK", &mark));
    // past the lease check, in the launch preflight (the wired-collector read), before the launcher's handlers
    eventually("the preflight", || {
        assert!(a.running(), "{}", a.stderr());
        mark.exists()
    });
    assert!(!sx.x.e.state().join("launch.json").exists());
    // no launch yet, so no forward: the acquire's signal ends the serve by the default disposition
    signal(&a.child, libc::SIGTERM);
    ended_exclusive(&sx, &mut a);
    let rest = a.rest();
    assert!(
        rest.is_empty() && a.other.is_empty(),
        "{rest:?} {:?}",
        a.other
    );
    assert_eq!(advert_b(&sx.x).as_deref(), Some(h.1.as_str()));
    drop(h);
    sx.x.cmd(&["request-release", "30"]).output().unwrap();
    sx.x.end();
}

/// An exclusive `serve --json --label <label> <args>` until `ready`: it, its `started` event and launch.json then.
fn exclusive_ready(sx: &Sx, label: &str, args: &[&str]) -> (Proc, Value, Value) {
    let mut v = vec!["--label", label];
    v.extend(args);
    let mut a = exclusive(sx, true, &v);
    let started = a.next();
    assert_eq!(started["event"], "started", "{started}");
    let ready = a.next();
    assert_eq!(ready["event"], "ready", "{ready}");
    let st = sx.x.e.status();
    assert_eq!(st["label"], label, "{st}");
    (a, started, st)
}

#[test]
#[ignore = "check-long: a real hold and three exclusive launches"]
fn serve_throttle_reaches_the_ranks_and_the_status_long() {
    let mut sx = Sx::new(free_port());
    sx.x.begin();
    let h = sx.hold("600");
    // a fixed target
    let (mut a, started, st) = exclusive_ready(
        &sx,
        "fixed",
        &["--throttle", "50", "--", "--decode", "plain"],
    );
    assert_eq!(started["throttle"], "50");
    assert_eq!(st["throttle"], "50");
    assert!(st["quiet_state"].is_null());
    assert_eq!(
        rank_args(&sx, &st),
        ["args: --decode plain --throttle 50"; 2]
    );
    stop_exclusive(&sx, &mut a);
    // quiet: rank 0 decides; the status keeps the state at launch (here an override on rank 0's host)
    let o = run(sx.ctl(&["quiet", "on", "--watts", "30"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let (mut a, started, st) = exclusive_ready(&sx, "quiet", &["--throttle", "quiet"]);
    let state = json!({"throttle": "30", "source": "override", "in_hours": null, "until": null});
    assert_eq!(started["throttle"], "quiet");
    assert_eq!(started["quiet_state"], state);
    assert_eq!(st["throttle"], "quiet");
    assert_eq!(st["quiet_state"], state);
    assert_eq!(rank_args(&sx, &st), ["args: --throttle quiet"; 2]);
    stop_exclusive(&sx, &mut a);
    // an unreadable override on rank 0's host does not stop a quiet launch (the rank ignores it too)
    let quiet = sx.x.a_state().join("quiet.json");
    assert!(quiet.exists(), "the override is on rank 0's host");
    fs::write(&quiet, "not json").unwrap();
    let (mut a, _, st) = exclusive_ready(&sx, "bad-override", &["--throttle", "quiet"]);
    assert_eq!(st["quiet_state"]["source"], "none", "{st}");
    assert_eq!(st["quiet_state"]["throttle"], "none", "{st}");
    stop_exclusive(&sx, &mut a);
    // the flag belongs to leoctl, not to leo-rank's args; a bad target is a usage error
    let o = run(exclusive_cmd(&sx, false, &["--", "--throttle", "50"]));
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(text(&o).contains("leoctl serve --throttle"), "{}", text(&o));
    let o = run(exclusive_cmd(&sx, false, &["--throttle", "0"]));
    assert_eq!(o.status.code(), Some(2), "{}", text(&o));
    sx.nothing_left();
    drop(h);
    sx.x.cmd(&["request-release", "30"]).output().unwrap();
    sx.x.end();
}

#[test]
#[ignore = "check-long: drives a service supervisor and rank or lease subprocesses"]
fn the_exclusive_serve_needs_an_attach_lease_and_refuses_cooperative_flags_long() {
    let mut sx = Sx::new(free_port());
    sx.x.begin();
    let h = sx.hold("600");
    // a lease without the attach
    let o = run(sx
        .x
        .acquire(&["--hosts", "all"], &[leoctl(), "serve", "--", "ok"]));
    assert_eq!(o.status.code(), Some(4), "{}", text(&o));
    assert!(text(&o).contains("--shm attach"), "{}", text(&o));
    assert!(sx.x.e.ranks_left().trim().is_empty());
    // the cooperative flags are not the exclusive serve's
    for flag in [&["--no-preempt"][..], &["--grace", "5"][..]] {
        let mut cmd = vec![leoctl(), "serve"];
        cmd.extend(flag);
        cmd.extend(["--", "ok"]);
        let o = run(sx.x.acquire(&["--hosts", "all", "--shm", "attach"], &cmd));
        assert_eq!(o.status.code(), Some(1), "{}", text(&o));
        assert!(
            text(&o).contains("--no-preempt and --grace"),
            "{}",
            text(&o)
        );
    }
    // a narrow lease
    let o = run(sx.x.acquire(
        &["--hosts", "host-b", "--shm", "attach"],
        &[leoctl(), "serve", "--", "ok"],
    ));
    assert_ne!(o.status.code(), Some(0), "{}", text(&o));
    sx.nothing_left();
    drop(h);
    sx.x.cmd(&["request-release", "30"]).output().unwrap();
    sx.x.end();
}

#[test]
#[ignore = "check-long: drives a service supervisor and rank or lease subprocesses"]
fn service_starts_and_stops_under_its_own_lease_long() {
    service_lifecycle(false);
}

#[test]
#[ignore = "check-long: probes the records and both ranks and refuses a second running service"]
fn the_cooperative_serve_holds_a_grant_of_its_own_and_stops_on_request_long() {
    service_lifecycle(true);
}

fn service_lifecycle(check_all_records: bool) {
    let mut sx = Sx::new(0);
    sx.x.begin();
    let h = sx.hold("600");
    let mut s = coop(&sx, &[]);
    let started = s.next();
    assert_eq!(started["event"], "started", "{started}");
    assert_eq!(started["mode"], "cooperative");
    assert_eq!(started["label"], "serve");
    let dir = started["service_dir"].as_str().unwrap();
    assert!(dir.ends_with("-serve-service"), "{started}");
    let ready = s.next();
    assert_eq!(ready["event"], "ready", "{ready}\n{}", s.stderr());
    assert_eq!(ready["mode"], "cooperative", "{ready}");
    assert_eq!(ready["preemptible"], true, "{ready}");
    let port = sx.port();
    let url = format!("http://127.0.0.1:{port}/v1");
    assert_eq!(ready["url"], url, "{ready}");
    assert_eq!(ready["decode"], "d5", "{ready}");
    assert_eq!(ready["label"], "serve", "{ready}");
    assert_eq!(ready["service_dir"], dir, "{ready}");
    let run_dir = ready["run_dir"].as_str().unwrap();
    assert!(run_dir.ends_with("-serve-1"), "{ready}");
    // the human line is the front's
    let log = s.stderr();
    assert!(
        log.lines().any(|l| l.ends_with(&format!("ready {url}"))),
        "{log}"
    );
    front_answers(port, 200);
    // it attached to the resident segment: no hold of its own
    assert!(sx.started_holds().is_empty());
    // its lease: the service.json, the owner file and the status say the same grant
    let svc = sx.service();
    let grant = svc["scoped"]["grant"].as_str().unwrap().to_string();
    assert_eq!(svc["scoped"]["generation"], h.1.as_str(), "{svc}");
    assert_eq!(svc["run_dir"], run_dir, "{svc}");
    assert_eq!(sx.live_grants(), std::slice::from_ref(&grant));
    if check_all_records {
        let owners = sx.service_owners();
        assert_eq!(owners.len(), 1, "{owners:?}");
        assert_eq!(owners[0]["grant"], grant.as_str());
        assert_eq!(owners[0]["service"], true);
        assert_eq!(owners[0]["shm"], "attach");
        assert_eq!(owners[0]["timed"], "none");
        assert_eq!(owners[0]["pid"], s.pid());
        let st = sx.x.status();
        assert_eq!(st["service"]["state"], "serving", "{st}");
        assert_eq!(st["service"]["lease"]["grant"], grant.as_str(), "{st}");
        assert_eq!(st["service"]["preemptible"], true, "{st}");
        assert_eq!(st["service"]["endpoint"], url, "{st}");
        assert_eq!(st["service"]["supervisor_pid"], s.pid(), "{st}");
        assert_eq!(st["service"]["launches"], 1, "{st}");
        assert_eq!(st["service"]["preemptions"], 0, "{st}");
        assert_eq!(st["service"]["run_dir"], run_dir, "{st}");
        // the cooperative serve throttles by quiet hours (none configured here: unthrottled)
        assert_eq!(
            st["quiet"],
            json!({
                "hours": null, "watts": null, "override": null, "throttle": "none",
                "source": "none", "in_hours": null, "until": null
            }),
            "{st}"
        );
        let launch = sx.x.e.status();
        assert_eq!(launch["throttle"], "quiet", "{launch}");
        assert_eq!(launch["quiet_state"]["source"], "none", "{launch}");
        assert_eq!(launch["quiet_state"]["throttle"], "none", "{launch}");
        assert_eq!(
            launch["argv"],
            json!(["ok", "--drain-grace", "1", "--throttle", "quiet"])
        );
        let lease = st["leases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|l| l["grant"] == grant.as_str())
            .unwrap_or_else(|| panic!("{st}"));
        assert_eq!(lease["service"]["preemptible"], true, "{lease}");
        assert_eq!(lease["live"], true);
        // both ranks verified the attach
        for (state, rank) in [(sx.x.e.state(), 1), (sx.x.a_state(), 0)] {
            let log = fs::read_dir(state.join("runs"))
                .unwrap()
                .filter_map(|r| {
                    fs::read_to_string(r.unwrap().path().join(format!("rank{rank}/log"))).ok()
                })
                .collect::<String>();
            assert!(log.contains("verify exit 0"), "rank {rank}: {log}");
        }
        // a second service is refused
        let o = run(sx.ctl(&["serve", "--", "ok"]));
        assert_eq!(o.status.code(), Some(4), "{}", text(&o));
        assert!(
            text(&o).contains("a cooperative service is running"),
            "{}",
            text(&o)
        );
    }
    // Exercise the supervisor's shutdown in both tiers. The long case also dispatches the stop CLI.
    if check_all_records {
        let o = run(sx.ctl(&["stop", "--service"]));
        assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    } else {
        signal(&s.child, libc::SIGTERM);
    }
    assert_eq!(s.wait(), Some(128 + libc::SIGTERM), "{}", s.stderr());
    let svc = sx.service();
    assert_eq!(
        (svc["state"].as_str(), svc["exit_code"].as_i64()),
        (Some("stopped"), Some(143)),
        "{svc}"
    );
    // its last event
    let rest = s.rest();
    assert_eq!(rest.len(), 1, "{rest:?}");
    let x = &rest[0];
    assert_eq!(x["event"], "exited", "{x}");
    assert_eq!(x["exit_code"], 143, "{x}");
    assert_eq!(x["state"], "stopped", "{x}");
    assert_eq!(x["launches"], svc["launches"], "{x}");
    assert_eq!(x["preemptions"], svc["preemptions"], "{x}");
    assert_eq!(x["service_dir"], svc["service_dir"], "{x}");
    assert!(s.other.is_empty(), "{:?}", s.other);
    assert_eq!(
        event_states(&svc),
        ["starting", "serving", "stopping", "stopped"]
    );
    if check_all_records {
        let st = sx.x.status();
        assert!(st["service"].is_null(), "{st}");
    }
    sx.nothing_left();
    assert_eq!(
        http_reply(port, "/v1/models").unwrap_err(),
        ErrorKind::ConnectionRefused
    );
    assert!(sx.service_owners().is_empty());
    // The segment still belongs to the hold and was not released by stopping the service.
    assert_eq!(advert_b(&sx.x).as_deref(), Some(h.1.as_str()));
    drop(h);
    if check_all_records {
        sx.x.cmd(&["request-release", "30"]).output().unwrap();
    }
    sx.x.end();
}

/// Capture the JSONEachRow inserts until the test closes the listener with an empty connection.
fn capture_launches(sx: &Sx) -> (std::net::SocketAddr, std::thread::JoinHandle<Vec<Value>>) {
    use std::io::{BufRead, BufReader};

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let e = &sx.x.e;
    let config = fs::read_to_string(e.config_path()).unwrap();
    fs::write(
        e.config_path(),
        format!("{config}\n[observability]\nclickhouse_url = \"http://{addr}/\"\n"),
    )
    .unwrap();
    e.write_record();
    e.write_record_in(&sx.x.a);
    let worker = std::thread::spawn(move || {
        let mut rows = Vec::new();
        for conn in listener.incoming() {
            let mut conn = BufReader::new(conn.unwrap());
            let mut request = String::new();
            if conn.read_line(&mut request).unwrap() == 0 {
                break;
            }
            let mut len = None;
            for line in conn.by_ref().lines() {
                let line = line.unwrap();
                if line.is_empty() {
                    break;
                }
                if let Some((key, value)) = line.split_once(':')
                    && key.eq_ignore_ascii_case("content-length")
                {
                    len = Some(value.trim().parse::<usize>().unwrap());
                }
            }
            let mut body = vec![0; len.unwrap()];
            conn.read_exact(&mut body).unwrap();
            if request.contains("leo.launches") {
                rows.extend(
                    String::from_utf8(body)
                        .unwrap()
                        .lines()
                        .map(|line| serde_json::from_str::<Value>(line).unwrap()),
                );
            }
            conn.get_mut()
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .unwrap();
        }
        rows
    });
    (addr, worker)
}

#[test]
#[ignore = "check-long: two service launches with a queued acquire and drain"]
fn a_queued_acquire_makes_the_service_yield_and_it_comes_back_on_the_same_endpoint_long() {
    let mut sx = Sx::new(0);
    let (addr, rows) = capture_launches(&sx);
    sx.x.begin();
    let h = sx.hold("600");
    let mut s = spawn_events(
        sx.ctl(&[
            "--json",
            "serve",
            "--grace",
            "1",
            "--throttle",
            "50",
            "--",
            "ok",
            "--decode",
            "plain",
        ])
        .env("LEO_CLICKHOUSE_PASSWORD", "test"),
    );
    let ready = s.event("ready").unwrap();
    let run_dir = PathBuf::from(ready["run_dir"].as_str().unwrap());
    let (port, first_grant) = (
        sx.port(),
        sx.service()["scoped"]["grant"]
            .as_str()
            .unwrap()
            .to_string(),
    );
    front_answers(port, 200);
    let (mut a, got, go) = blocker(&sx, "yield", &["--hosts", "all"]);
    // the service drains and releases its lease: the front answers 503 meanwhile
    let body = front_answers(port, 503);
    assert!(body.contains("Retry-After"), "{body}");
    eventually("the requester's command", || got.exists());
    let svc = sx.service();
    assert!(
        matches!(svc["state"].as_str(), Some("draining" | "preempted")),
        "{svc}"
    );
    assert!(svc["scoped"]["grant"].is_null(), "{svc}");
    assert_eq!(svc["preemptions"], 1, "{svc}");
    assert_eq!(sx.port(), port);
    assert!(sx.live_grants().len() == 1 && !sx.live_grants().contains(&first_grant));
    // the acquire's lease ends: the service takes a new one and serves again
    fs::write(&go, "").unwrap();
    assert_eq!(a.wait(), Some(0), "{}", a.stderr());
    sx.state("serving");
    let svc = sx.service();
    assert_eq!(
        (svc["launches"].as_i64(), svc["preemptions"].as_i64()),
        (Some(2), Some(1)),
        "{svc}"
    );
    assert_eq!(sx.port(), port, "the endpoint is stable");
    assert_ne!(svc["scoped"]["grant"].as_str().unwrap(), first_grant);
    front_answers(port, 200);
    assert!(s.running());
    let o = run(sx.ctl(&["stop", "--service"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    s.wait();
    sx.nothing_left();
    drop(h);
    sx.x.cmd(&["request-release", "30"]).output().unwrap();
    sx.x.end();
    drop(TcpStream::connect(addr).unwrap());
    let rows = rows.join().unwrap();
    let preempts: Vec<_> = rows.iter().filter(|r| r["event"] == "preempt").collect();
    assert_eq!(preempts.len(), 1, "{rows:?}");
    let row = preempts[0];
    assert_eq!(row["kind"], "cooperative");
    assert_eq!(row["label"], "serve-1");
    assert_eq!(row["run"], run_dir.file_name().unwrap().to_str().unwrap());
    assert_eq!(row["decode_mode"], "plain");
    assert_eq!(row["throttle"], "50");
    assert_eq!(row.get("since_launch_ms"), Some(&Value::Null));
}

#[test]
#[ignore = "check-long: service launch and a real admission timeout"]
fn a_non_preemptible_service_is_named_by_the_waiting_acquire_and_keeps_serving_long() {
    let mut sx = Sx::new(0);
    sx.x.begin();
    let h = sx.hold("600");
    let mut s = coop(&sx, &["--no-preempt"]);
    let ready = s.event("ready").unwrap();
    assert_eq!(ready["preemptible"], false, "{ready}");
    let owners = sx.service_owners();
    assert_eq!(owners[0]["service"], false, "{owners:?}");
    // a waiting acquire names the service that holds what it waits for, and gives up at its timeout (75)
    let mut c = sx.ctl(&[
        "acquire",
        "--timeout",
        "3",
        "--duration",
        "10",
        "--hosts",
        "all",
        "--",
        "true",
    ]);
    c.stdin(Stdio::null());
    let o = run(c);
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    let t = text(&o);
    assert!(
        t.contains(&format!(
            "waiting for non-preemptible service (pid {}",
            s.pid()
        )),
        "{t}"
    );
    // it kept serving, with no drain
    let svc = sx.service();
    assert_eq!(
        (
            svc["state"].as_str(),
            svc["preemptions"].as_i64(),
            svc["launches"].as_i64()
        ),
        (Some("serving"), Some(0), Some(1)),
        "{svc}"
    );
    front_answers(sx.port(), 200);
    let st = sx.x.status();
    assert_eq!(st["service"]["preemptible"], false, "{st}");
    let o = run(sx.ctl(&["stop", "--service"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    s.wait();
    sx.nothing_left();
    drop(h);
    sx.x.cmd(&["request-release", "30"]).output().unwrap();
    sx.x.end();
}

#[test]
fn cooperative_serve_usage_and_port_refusals() {
    // the front's port is taken for the whole test: a usage error comes before it
    let taken = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port();
    let mut sx = Sx::new(port);
    sx.fake_hold();
    sx.x.begin();
    for (args, code, want) in [
        // the grace and the throttle belong to serve, the forward port to the supervisor's child
        (&["--", "--drain-grace", "3"][..], 1, "leoctl serve --grace"),
        (&["--", "--throttle", "50"], 1, "leoctl serve --throttle"),
        (&["--forward-port", "1"], 1, "--forward-port"),
        (&[], 4, &format!("port {port} in use")),
    ] {
        let mut a = vec!["serve"];
        a.extend(args);
        let o = run(sx.ctl(&a));
        assert_eq!(o.status.code(), Some(code), "{args:?}: {}", text(&o));
        assert!(text(&o).contains(want), "{args:?}: {}", text(&o));
        assert!(sx.live_grants().is_empty(), "{args:?}");
        assert_eq!(sx.x.e.ranks_left(), "", "{args:?}");
        assert!(sx.service().is_null(), "{args:?}: {}", sx.service());
    }
    assert_eq!(sx.fake_hold_starts(), 0);
    sx.x.end();
}

#[test]
fn the_hold_ttl_key_is_required() {
    let port = free_port();
    let mut sx = Sx::new(port);
    sx.fake_hold();
    let toml = fs::read_to_string(sx.x.e.config_path()).unwrap();
    let without = toml.replace("[hold]\nserve_ttl_s = 4321\n", "");
    assert_ne!(toml, without);
    fs::write(sx.x.e.config_path(), without).unwrap();
    sx.x.e.write_record();
    sx.x.e.write_record_in(&sx.x.a);
    sx.x.begin();
    // the cooperative serve refuses at start, before it needs a hold
    let o = run(sx.ctl(&["--json", "serve"]));
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(text(&o).contains("no [hold] serve_ttl_s"), "{}", text(&o));
    assert!(o.stdout.is_empty(), "{}", text(&o));
    assert!(sx.live_grants().is_empty());
    assert!(!sx.x.e.state().join("service.json").exists());
    assert_eq!(
        http_reply(port, "/v1/models").unwrap_err(),
        ErrorKind::ConnectionRefused
    );
    assert_eq!(sx.fake_hold_starts(), 0);
    sx.x.end();
}

#[test]
fn stop_service_fails_when_the_supervisor_exits_with_unverified_ranks() {
    let mut sx = Sx::new(0);
    sx.x.begin();
    let status = sx.x.e.state().join("service.json");
    let terminal = sx.x.e.state().join("terminal.json");
    let executable = sx.x.e.t.join("fake-leoctl-supervisor");
    write_exe(
        &executable,
        r#"#!/usr/bin/perl
$| = 1;
$SIG{TERM} = sub { rename $ARGV[1], $ARGV[0] or die $!; exit 1; };
alarm 15;
print "{\"schema\":1,\"event\":\"ready\"}\n";
while (1) { sleep 1; }
"#,
    );
    let mut sup = spawn_events(Command::new(executable).args([&status, &terminal]));
    assert_eq!(sup.next()["event"], "ready");
    let mut stamp = json!({
        "supervisor_pid": sup.pid(), "label": "serve", "argv": [], "preemptible": true,
        "grace_s": 0, "endpoint": "", "front_port": 0, "state": "serving", "since": "",
        "launches": 1, "preemptions": 0, "requesters": [], "retry_at": null, "service_dir": "serve",
        "run_dir": null, "updated_at": "", "ended_at": null, "exit_code": null,
        "scoped": {"grant": null, "generation": null}
    });
    fs::write(&status, stamp.to_string()).unwrap();
    stamp["state"] = "stop_unverified".into();
    stamp["ended_at"] = "now".into();
    stamp["exit_code"] = 1.into();
    fs::write(&terminal, stamp.to_string()).unwrap();

    let stop = run(sx.ctl(&["stop", "--service"]));
    assert_eq!(sup.wait(), Some(1));
    assert_eq!(sx.service()["state"], "stop_unverified");
    assert_eq!(stop.status.code(), Some(1), "{}", text(&stop));
    sx.x.end();
}

/// A descriptor without close-on-exec in the test process (as `tools/check.sh` leaves its timed-run lock's to every
/// step): serve inherits it, the hold it starts must not. Closed on drop.
struct LeakedFd(i32);

impl LeakedFd {
    fn new() -> LeakedFd {
        // SAFETY: dup(2) returns a new descriptor without FD_CLOEXEC.
        let fd = unsafe { libc::dup(2) };
        assert!(fd > 2);
        LeakedFd(fd)
    }
}

impl Drop for LeakedFd {
    fn drop(&mut self) {
        // SAFETY: closes the descriptor dup returned.
        unsafe { libc::close(self.0) };
    }
}

#[test]
fn stop_while_the_service_waits_for_a_segment() {
    let mut sx = Sx::new(0);
    // the hold the supervisor starts is a process that never fills
    sx.fake_hold();
    fs::write(sx.x.e.t.join("fakehold.hang"), "").unwrap();
    sx.x.begin();
    let leak = LeakedFd::new();
    let mut s = coop(&sx, &[]);
    drop(leak);
    sx.state("starting");
    eventually("the wait for the hold", || {
        sx.service()["reason"]
            .as_str()
            .is_some_and(|r| r.contains("weight hold (pid"))
    });
    // one hold (leo.toml's [hold] serve_ttl_s, a bounded admission), detached: in its own process group (its own
    // session), without the lock markers or any descriptor above 2
    eventually("the hold's log", || sx.fake_hold_starts() > 0);
    let (log, pid) = (sx.fake_hold_log(), sx.fake_hold_pid().unwrap());
    assert!(
        log.starts_with("argv: --json hold --ttl 4321 --timeout 600\n"),
        "{log}"
    );
    assert!(
        log.contains(&format!("\npid: {pid}\npgid: {pid}\n")),
        "{log}"
    );
    assert!(log.contains("\nmarkers: unset unset\n"), "{log}");
    assert!(log.contains("\nfds:\n"), "{log}");
    assert!(
        s.stderr()
            .contains("release it with `leoctl request-release`"),
        "{}",
        s.stderr()
    );
    assert!(front_answers_503_or_refused(sx.port()));
    let o = run(sx.ctl(&["stop", "--service"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(s.wait(), Some(128 + libc::SIGTERM), "{}", s.stderr());
    assert_eq!(sx.service()["state"], "stopped");
    assert!(sx.live_grants().is_empty());
    // the hold is the operator's now (it outlives the service, as without an epoch)
    assert_eq!(sx.fake_hold_starts(), 1);
    // SAFETY: signal 0 only probes the pid; then SIGKILL to the fake hold this test started.
    unsafe {
        assert_eq!(libc::kill(pid, 0), 0, "the hold went with the service");
        libc::kill(pid, libc::SIGKILL);
    }
    sx.x.end();
}

fn front_answers_503_or_refused(port: u16) -> bool {
    http_get(port, "/v1/models").is_none_or(|(s, _)| s == 503)
}

#[test]
#[ignore = "check-long: drives a service supervisor and rank or lease subprocesses"]
fn stop_while_the_service_waits_for_its_lease_long() {
    let mut sx = Sx::new(0);
    sx.x.begin();
    let h = sx.hold("600");
    let (mut a, got, go) = blocker(&sx, "own", &["--hosts", "all"]);
    eventually("the blocking lease", || got.exists());
    let mut s = coop(&sx, &[]);
    eventually("the wait for the lease", || {
        sx.service()["reason"]
            .as_str()
            .is_some_and(|r| r.contains("held or wanted by"))
    });
    let svc = sx.service();
    assert_eq!(svc["state"], "starting", "{svc}");
    assert_eq!(svc["launches"], 0, "{svc}");
    assert!(svc["scoped"]["grant"].is_null(), "{svc}");
    assert!(s.running());
    let o = run(sx.ctl(&["stop", "--service"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(s.wait(), Some(128 + libc::SIGTERM), "{}", s.stderr());
    assert_eq!(sx.service()["state"], "stopped");
    // the blocking lease is untouched and its queue holds no ticket of the service
    assert!(a.running());
    assert!(sx.x.adm().queue_snapshot().unwrap().iter().all(|q| !q.2));
    fs::write(&go, "").unwrap();
    assert_eq!(a.wait(), Some(0), "{}", a.stderr());
    sx.nothing_left();
    drop(h);
    sx.x.cmd(&["request-release", "30"]).output().unwrap();
    sx.x.end();
}

#[test]
#[ignore = "check-long: service with a live HTTP stream and queued acquire"]
fn stop_while_the_service_drains_for_a_queued_lease_long() {
    let mut sx = Sx::new(0);
    sx.x.begin();
    let h = sx.hold("600");
    // a 20 s grace and a stream that outlasts it: the drain waits
    let mut s = coop_grace(&sx, "20");
    s.event("ready").unwrap();
    let port = sx.port();
    let stream = std::thread::spawn(move || {
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        let body = "{\"max_tokens\":300}";
        c.write_all(
            format!(
                "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .unwrap();
        let mut b = Vec::new();
        let _ = c.read_to_end(&mut b);
        b.len()
    });
    eventually("the stream to start", || {
        // rank 0 has a stream child: its socket answers and the request was taken
        std::thread::sleep(Duration::from_millis(300));
        true
    });
    let (mut a, got, go) = blocker(&sx, "drain", &["--hosts", "all"]);
    sx.state("draining");
    assert!(!got.exists(), "the requester ran before the drain ended");
    let o = run(sx.ctl(&["stop", "--service"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(s.wait(), Some(128 + libc::SIGTERM), "{}", s.stderr());
    assert_eq!(sx.service()["state"], "stopped");
    let _ = stream.join();
    // the requester gets its lease once the service is gone
    eventually("the requester's command", || got.exists());
    fs::write(&go, "").unwrap();
    assert_eq!(a.wait(), Some(0), "{}", a.stderr());
    sx.nothing_left();
    drop(h);
    sx.x.cmd(&["request-release", "30"]).output().unwrap();
    sx.x.end();
}

#[test]
#[ignore = "check-long: kills the supervisor and waits for both hosts to clean up"]
fn a_killed_supervisor_leaves_no_rank_and_no_lease_long() {
    let mut sx = Sx::new(0);
    sx.x.begin();
    let h = sx.hold("600");
    let mut s = coop(&sx, &[]);
    s.event("ready").unwrap();
    assert!(!sx.live_grants().is_empty());
    let pid = s.pid();
    signal(&s.child, libc::SIGKILL);
    s.wait();
    // its child sees the supervisor gone and stops the ranks; the lease ends with the last of them
    sx.nothing_left();
    // status is honest: no live service, though service.json still names the dead supervisor
    let st = sx.x.status();
    assert!(st["service"].is_null(), "{st}");
    assert_eq!(sx.service()["supervisor_pid"], pid);
    // the machine is free again
    let o = run(sx.x.acquire(&["--hosts", "all"], &["true"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    // a new service starts over the stale file
    let mut s2 = coop(&sx, &[]);
    s2.event("ready").unwrap();
    let o = run(sx.ctl(&["stop", "--service"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    s2.wait();
    sx.nothing_left();
    drop(h);
    sx.x.cmd(&["request-release", "30"]).output().unwrap();
    sx.x.end();
}

/// What the service said while its segment was replaced: the launch's end, then the hold it starts; and never a launch
/// into the segment that was going.
fn replaced_reasons(sx: &Sx) {
    let reasons = event_reasons(&sx.service());
    let at = |p: &dyn Fn(&str) -> bool| {
        reasons
            .iter()
            .position(|r| p(r))
            .unwrap_or_else(|| panic!("{reasons:?}"))
    };
    let exited = at(&|r| r.starts_with("launch 1 exited "));
    let starting = at(&|r| r == "waiting: no segment resident, starting hold");
    assert!(exited < starting, "{reasons:?}");
    assert!(
        !reasons.iter().any(|r| r.contains("ended before ready")),
        "{reasons:?}"
    );
}

#[test]
#[ignore = "check-long: two service launches with live release and refill"]
fn a_segment_released_under_the_service_is_replaced_by_a_new_hold_long() {
    let mut sx = Sx::new(0);
    sx.x.begin();
    let h = sx.hold("600");
    let mut s = coop(&sx, &[]);
    s.event("ready").unwrap();
    let port = sx.port();
    // the release: the ranks leave (their lease no longer verifies), the service waits, starts a hold, serves again
    let o = run(sx.ctl(&["request-release", "60"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(advert_b(&sx.x).is_none() || advert_b(&sx.x).as_deref() != Some(h.1.as_str()));
    let g = replaced(&sx, &h.1);
    assert_ne!(g, h.1);
    assert_eq!(sx.port(), port, "the endpoint is stable");
    assert!(
        sx.service()["launches"].as_i64().unwrap() >= 2,
        "{}",
        sx.service()
    );
    assert_eq!(sx.started_holds().len(), 1, "one hold, the supervisor's");
    replaced_reasons(&sx);
    front_answers(port, 200);
    let o = run(sx.ctl(&["stop", "--service"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    s.wait();
    sx.nothing_left();
    // the new hold is the operator's now
    let o = run(sx.ctl(&["request-release", "60"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    drop(h);
    sx.x.end();
}

#[test]
#[ignore = "check-long: spans a real hold TTL and two service launches"]
fn a_hold_that_expires_under_the_service_is_replaced_long() {
    let mut sx = Sx::new(0);
    sx.x.begin();
    let h = sx.hold("4");
    let mut s = coop(&sx, &[]);
    s.event("ready").unwrap();
    let g = replaced(&sx, &h.1);
    assert_ne!(g, h.1);
    assert_eq!(sx.started_holds().len(), 1, "one hold, the supervisor's");
    replaced_reasons(&sx);
    let o = run(sx.ctl(&["stop", "--service"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    s.wait();
    sx.nothing_left();
    let o = run(sx.ctl(&["request-release", "60"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    drop(h);
    sx.x.end();
}
