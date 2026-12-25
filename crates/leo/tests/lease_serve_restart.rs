//! Cooperative service recovery under a lease epoch: drains, queued sessions, failed launches and weight holds.
//! Both hosts are local to the test (see `common/serve_fx.rs`).

mod common;
#[path = "common/lease_fx.rs"]
mod lease_fx;
#[path = "common/serve_fx.rs"]
mod serve_fx;

use common::*;
use lease_fx::*;
use serve_fx::*;

use serde_json::Value;
use std::fs;
use std::io::{ErrorKind, Read};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

fn serving() -> (Sx, Held, Proc) {
    let mut sx = Sx::new(0);
    sx.x.begin();
    let h = sx.hold("600");
    let mut s = coop(&sx, &[]);
    s.event("ready").unwrap_or_else(|| panic!("{}", s.stderr()));
    (sx, h, s)
}

fn stop(sx: &Sx, s: &mut Proc) {
    let o = run(sx.ctl(&["stop", "--service"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(s.wait(), Some(143), "{}", s.stderr());
    let svc = sx.service();
    assert_eq!(svc["state"], "stopped");
    let ev = s.rest();
    assert!(s.other.is_empty(), "{:?}", s.other);
    assert_eq!(ev.len(), 2, "{ev:?}");
    assert_eq!(ev[0]["event"], "started");
    let x = &ev[1];
    assert_eq!(x["event"], "exited");
    assert_eq!(x["exit_code"], 143);
    assert_eq!(x["state"], "stopped");
    for key in ["launches", "preemptions", "service_dir"] {
        assert_eq!(x[key], svc[key], "{x}");
    }
    sx.nothing_left();
}

fn assert_serving(sx: &Sx, n: u64) {
    sx.wait_serving_event(n);
    let svc = sx.service();
    assert_eq!(svc["state"], "serving", "{svc}");
    assert_eq!(svc["launches"], n, "{svc}");
    assert!(svc["reason"].is_null(), "{svc}");
    assert_eq!(http_reply(sx.port(), "/v1/models").unwrap().0, 200);
}

fn release(sx: &Sx) {
    let o = run(sx.ctl(&["request-release", "60"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
}

fn requester(sx: &Sx, script: &str) -> Proc {
    spawn_events(&mut sx.ctl(&[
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
        "/bin/bash",
        "-c",
        script,
    ]))
}

fn assert_comeback(sx: &Sx, port: u16) {
    assert_serving(sx, 2);
    let svc = sx.service();
    assert_eq!(svc["preemptions"], 1, "{svc}");
    assert_eq!(
        event_states(&svc),
        [
            "starting",
            "serving",
            "draining",
            "preempted",
            "restarting",
            "serving"
        ]
    );
    assert_eq!(sx.port(), port);
}

#[test]
#[ignore = "check-long: a live HTTP stream, a queued lease and two service launches"]
fn a_yield_drains_a_stream_in_flight_and_clients_never_see_a_refusal_long() {
    let (mut sx, h, mut s) = serving();
    let port = sx.port();
    let t = &sx.x.e.t;
    fs::write(t.join("drain.gate"), "").unwrap();
    let (mut stream, mut got) = open_stream(port, 50);
    // Poll on fresh connections from before the request until the service is back.
    let (tx, rx) = mpsc::channel();
    let poller = thread::spawn(move || {
        while tx.send(http_reply(port, "/v1/models")).is_ok() {
            thread::sleep(Duration::from_millis(50));
        }
    });
    let mut polls = vec![rx.recv_timeout(LIMIT).unwrap()];
    assert!(matches!(polls[0], Ok((200, ..))), "{polls:?}");
    let mut a = requester(&sx, &sx.in_lease_script("a"));
    eventually("rank 0 draining", || t.join("drain.acked").exists());
    let (code, retry, body) = http_reply(port, "/v1/models").unwrap();
    assert_eq!(code, 503, "{body}");
    assert!(retry.is_some_and(|r| r >= 1), "{retry:?}");
    eventually("a 503 poll", || {
        polls.extend(rx.try_iter());
        polls.iter().any(|r| matches!(r, Ok((503, ..))))
    });
    stream.read_to_end(&mut got).unwrap();
    let streamed = String::from_utf8(got).unwrap();
    assert!(streamed.contains("data: {\"error\":"), "{streamed}");
    assert!(streamed.ends_with("data: [DONE]\n\n"), "{streamed}");
    assert!(!streamed.contains("\"t50\""), "{streamed}");
    fs::write(t.join("drain.open"), "").unwrap();
    assert_eq!(a.wait(), Some(0), "{}", a.stderr());
    let back = Instant::now();
    sx.assert_in_lease("a");
    front_answers(port, 200);
    assert!(
        back.elapsed() <= Duration::from_secs(15),
        "back after {:?}",
        back.elapsed()
    );
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        polls.push(
            rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap(),
        );
        polls.extend(rx.try_iter());
        if matches!(polls.last(), Some(Ok((200, ..)))) {
            break;
        }
    }
    drop(rx);
    poller.join().unwrap();
    // A connection spliced just as rank 0 starts draining may be closed, but never refused.
    assert!(
        !polls.contains(&Err(ErrorKind::ConnectionRefused)),
        "{polls:?}"
    );
    assert!(
        polls.iter().filter(|r| r.is_err()).count() <= 1,
        "{polls:?}"
    );
    for (code, retry, body) in polls.iter().flatten().filter(|r| r.0 != 200) {
        assert_eq!(*code, 503, "{body}");
        assert!(retry.is_some_and(|r| r >= 1), "{retry:?}");
        let v: Value = serde_json::from_str(body).unwrap();
        assert_eq!(v["error"]["code"], "service_unavailable");
        assert_eq!(v["error"]["type"], "server_error");
        assert!(v["error"]["message"].is_string(), "{v}");
    }
    assert_comeback(&sx, port);
    stop(&sx, &mut s);
    release(&sx);
    drop(h);
    sx.x.end();
}

#[test]
#[ignore = "check-long: two competing leases queued during a live drain and a relaunch"]
fn two_queued_acquires_both_run_before_the_service_comes_back_long() {
    let (mut sx, h, mut s) = serving();
    let port = sx.port();
    let t = &sx.x.e.t;
    fs::write(t.join("drain.gate"), "").unwrap();
    let a = requester(&sx, &sx.in_lease_script("a"));
    eventually("rank 0 draining", || t.join("drain.acked").exists());
    assert_eq!(sx.service()["state"], "draining");
    let b = requester(&sx, &sx.in_lease_script("b"));
    eventually("both requests queued", || {
        sx.x.adm()
            .queue_snapshot()
            .unwrap()
            .iter()
            .filter(|q| q.2)
            .count()
            == 2
    });
    assert_eq!(sx.service()["state"], "draining");
    fs::write(t.join("drain.open"), "").unwrap();
    for (name, mut p) in [("a", a), ("b", b)] {
        assert_eq!(p.wait(), Some(0), "{name}: {}", p.stderr());
        let st = sx.assert_in_lease(name);
        assert_eq!(st["service"]["launches"], 1, "{st}");
    }
    assert_comeback(&sx, port);
    stop(&sx, &mut s);
    release(&sx);
    drop(h);
    sx.x.end();
}

/// Launch a session in the yielded service's place. Hold both ranks until the test lets the session stop them.
fn session(sx: &Sx) -> (Proc, Vec<i32>) {
    let script = format!(
        r#"
({check}) || exit $?
'{ctl}' --json run --label session -- fake > "$HOME/session-run.jsonl" &
launcher=$!
trap 'kill -TERM "$launcher" 2>/dev/null; wait "$launcher"' EXIT
{gate}
'{ctl}' --json stop > "$HOME/session-stop.jsonl" || exit 11
wait "$launcher"
code=$?
trap - EXIT
[ "$code" -eq 143 ] || exit 12
! pgrep -lf "$HOME/bin/[l]eo-rank" || exit 13
"#,
        check = sx.in_lease_script("session"),
        ctl = leoctl(),
        gate = wait_for(&sx.x.e.t.join("session.open"))
    );
    let mut a = requester(sx, &script);
    let mut pids = Vec::new();
    eventually("the two session ranks", || {
        assert!(a.running(), "{}", a.stderr());
        let st = sx.x.e.status();
        if st["label"] != "session" || st["phase"] != "running" {
            return false;
        }
        pids = st["ranks"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|r| Some(r["pid"].as_i64()? as i32))
            .collect();
        pids.len() == 2 && pids.iter().copied().all(pid_exists)
    });
    sx.assert_in_lease("session");
    assert_eq!(http_reply(sx.port(), "/v1/models").unwrap().0, 503);
    (a, pids)
}

fn finish_session(sx: &Sx, mut a: Proc) {
    let t = &sx.x.e.t;
    fs::write(t.join("session.open"), "").unwrap();
    assert_eq!(a.wait(), Some(0), "{}", a.stderr());
    let ev = events_of(&fs::read(t.join("session-run.jsonl")).unwrap());
    assert_eq!(ev[0]["event"], "started", "{ev:?}");
    assert_eq!(ev[1]["event"], "exited", "{ev:?}");
    assert_eq!(ev[1]["exit_code"], 143, "{ev:?}");
    let ev = events_of(&fs::read(t.join("session-stop.jsonl")).unwrap());
    assert_eq!(ev.len(), 1, "{ev:?}");
    assert_eq!(ev[0]["event"], "stopped", "{ev:?}");
    assert_eq!(ev[0]["verified"], true, "{ev:?}");
}

#[test]
#[ignore = "check-long: session ranks and two service launches under separate leases"]
fn stop_inside_a_lease_ends_its_ranks_and_the_yielded_service_comes_back_long() {
    let (mut sx, h, mut s) = serving();
    let port = sx.port();
    let first = sx.service();
    let (a, pids) = session(&sx);
    let o = run(sx.ctl(&["--json", "stop"]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(pids.iter().copied().all(pid_exists), "{pids:?}");
    assert_eq!(sx.x.e.status()["phase"], "running");
    assert_eq!(sx.service()["state"], "preempted");
    assert_eq!(http_reply(port, "/v1/models").unwrap().0, 503);
    finish_session(&sx, a);
    assert!(s.running(), "{}", s.stderr());
    assert_comeback(&sx, port);
    let svc = sx.service();
    assert_eq!(svc["supervisor_pid"], s.pid());
    assert_ne!(svc["run_dir"], first["run_dir"]);
    assert_eq!(svc["scoped"]["generation"], h.1);
    assert_eq!(advert_b(&sx.x).as_ref(), Some(&h.1));
    stop(&sx, &mut s);
    release(&sx);
    drop(h);
    sx.x.end();
}

#[test]
#[ignore = "check-long: stop the yielded service while leased session ranks are running"]
fn stop_service_while_yielded_leaves_the_lease_holders_ranks_long() {
    let (mut sx, h, mut s) = serving();
    let port = sx.port();
    let (a, pids) = session(&sx);
    for _ in 0..2 {
        let o = run(sx.ctl(&["--json", "stop", "--service"]));
        assert_eq!(o.status.code(), Some(0), "{}", text(&o));
        assert!(o.stdout.is_empty(), "{}", text(&o));
        assert!(pids.iter().copied().all(pid_exists), "{pids:?}");
        assert_eq!(sx.x.e.status()["phase"], "running");
    }
    assert_eq!(s.wait(), Some(143), "{}", s.stderr());
    assert_eq!(sx.service()["state"], "stopped");
    assert_eq!(sx.service()["supervisor_pid"], s.pid());
    assert_eq!(
        http_reply(port, "/v1/models").unwrap_err(),
        ErrorKind::ConnectionRefused
    );
    finish_session(&sx, a);
    assert_eq!(sx.x.e.ranks_left(), "");
    sx.nothing_left();
    release(&sx);
    drop(h);
    sx.x.end();
}

#[test]
#[ignore = "check-long: repeated service launches and exponential backoff"]
fn failed_launches_back_off_with_a_reason_and_never_give_up_long() {
    let (mut sx, h, mut s) = serving();
    let fail = sx.x.e.t.join("rank.fail");
    fs::write(&fail, "").unwrap();
    let st = sx.x.e.status();
    let pid = st["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["rank"] == 1)
        .unwrap()["pid"]
        .as_i64()
        .unwrap();
    // SAFETY: rank 1 of this test's own live service, recorded by its launcher.
    assert_eq!(unsafe { libc::kill(pid as i32, libc::SIGTERM) }, 0);
    // Admission can also record reasons for waiting between these launch exits.
    let launch = |e: &&Value| {
        e["reason"]
            .as_str()
            .is_some_and(|r| r.starts_with("launch "))
    };
    let events = sx.wait_events("launch 5's failure", |ev| {
        ev.iter().filter(launch).count() >= 5
    });
    let ev: Vec<_> = events.iter().filter(launch).collect();
    let first = ev[0]["reason"].as_str().unwrap();
    assert!(
        first.starts_with("launch 1 exited ") && first.ends_with("; next try in 0.2 s"),
        "{ev:?}"
    );
    assert_eq!(ev[0]["launches"], 1, "{ev:?}");
    for (e, (k, wait)) in ev[1..5]
        .iter()
        .zip([(2, "0.2"), (3, "0.4"), (4, "0.8"), (5, "1.6")])
    {
        assert_eq!(
            e["reason"],
            format!(
                "launch {k} ended before ready (exit 3), {} in a row; next try in {wait} s",
                k - 1
            ),
            "{ev:?}"
        );
        assert_eq!(e["launches"], k, "{ev:?}");
    }
    for e in &ev[..5] {
        assert_eq!(e["state"], "restarting", "{ev:?}");
        assert!(e["retry_at"].is_string(), "{ev:?}");
    }
    assert!(s.running());
    fs::remove_file(fail).unwrap();
    let ev = sx.wait_events("a later launch serving", |ev| {
        ev.iter()
            .any(|e| e["state"] == "serving" && e["launches"].as_u64() > Some(5))
    });
    assert!(!event_states(&sx.service()).contains(&"failed".to_string()));
    let latest = ev.iter().rev().find(|e| e["state"] == "serving").unwrap();
    assert_serving(&sx, latest["launches"].as_u64().unwrap());
    stop(&sx, &mut s);
    release(&sx);
    drop(h);
    sx.x.end();
}

#[test]
#[ignore = "check-long: repeated failed holds and a real replacement segment"]
fn failed_holds_are_retried_until_one_serves_long() {
    let (mut sx, h, mut s) = serving();
    sx.fake_hold();
    let fail = sx.x.e.t.join("fakehold.fail");
    fs::write(&fail, "").unwrap();
    release(&sx);
    eventually("three failed holds", || sx.fake_hold_starts() >= 3);
    eventually("the hold failure reason", || {
        let r = sx.reason();
        r.starts_with("waiting: no segment resident; the weight hold failed (exit 75): ")
            && r.contains("no luck")
    });
    assert!(s.running());
    assert_eq!(sx.service()["state"], "restarting");
    fs::remove_file(&fail).unwrap();
    replaced(&sx, &h.1);
    assert_serving(&sx, 2);
    assert_eq!(sx.started_holds().len(), 1);
    assert!(sx.fake_hold_pid().is_some());
    let before = sx.fake_hold_starts();
    fs::write(fail, "").unwrap();
    release(&sx);
    eventually("another failed hold", || {
        sx.fake_hold_starts() > before && sx.reason().contains("the weight hold failed")
    });
    stop(&sx, &mut s);
    drop(h);
    sx.x.end();
}

#[test]
#[ignore = "check-long: a queued fill behind a live lease and a service launch"]
fn with_no_segment_and_a_live_lease_the_services_hold_waits_its_turn_long() {
    let mut sx = Sx::new(0);
    sx.x.begin();
    sx.fake_hold();
    let (mut a, got, go) = blocker(&sx, "session", &["--hosts", "all"]);
    eventually("the session's grant", || got.exists());
    let grants = sx.live_grants();
    assert_eq!(grants.len(), 1);
    let mut s = coop(&sx, &[]);
    eventually("the hold waiting for its lease", || {
        sx.fake_hold_pid().is_some_and(|pid| {
            sx.reason().starts_with(&format!(
                "waiting: no segment resident; the weight hold (pid {pid}) is filling"
            ))
        }) && sx.x.adm().queue_snapshot().unwrap().iter().any(|q| q.2)
    });
    let pid = sx.fake_hold_pid().unwrap();
    let reason = sx.reason();
    eventually("the same hold still waiting a second later", || {
        let next = sx.reason();
        next != reason
            && next.starts_with(&format!(
                "waiting: no segment resident; the weight hold (pid {pid}) is filling"
            ))
    });
    assert_eq!(sx.fake_hold_starts(), 1);
    assert!(advert_b(&sx.x).is_none());
    assert_eq!(sx.live_grants(), grants);
    assert!(a.running());
    fs::write(go, "").unwrap();
    assert_eq!(a.wait(), Some(0), "{}", a.stderr());
    s.event("ready").unwrap_or_else(|| panic!("{}", s.stderr()));
    assert_serving(&sx, 1);
    assert_eq!(sx.fake_hold_starts(), 1);
    assert_eq!(sx.started_holds().len(), 1);
    stop(&sx, &mut s);
    release(&sx);
    sx.x.end();
}
