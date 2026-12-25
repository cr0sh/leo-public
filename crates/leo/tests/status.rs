//! `leoctl status` in an isolated home: the epoch verdict, service, prefix cache and live prompt limit.

mod common;

use common::*;
use std::fs;
use std::net::TcpListener;
use std::process::Command;
use std::time::{Duration, Instant};

fn event(e: &Env) -> serde_json::Value {
    let o = e
        .cmd(&["--json", "status"])
        .env("FAKE_REMOTE_HOME", e.t.join("a"))
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let mut lines = events_of(&o.stdout);
    assert_eq!(lines.len(), 1, "{}", text(&o));
    assert_eq!(lines[0]["event"], "status", "{}", text(&o));
    lines.remove(0)
}

fn human(e: &Env) -> String {
    let o = e
        .cmd(&["status"])
        .env("FAKE_REMOTE_HOME", e.t.join("a"))
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(o.stdout.is_empty(), "{}", text(&o));
    String::from_utf8(o.stderr)
        .unwrap()
        .lines()
        .map(|line| {
            line.split_once(" INFO ")
                .and_then(|(_, rest)| rest.split_once(": "))
                .map_or(line, |(_, message)| message)
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

#[test]
fn status_runs_on_the_lock_host_only() {
    let e = Env::new("192.0.2.1", 1);
    let config = leo_toml("192.0.2.1", 1);
    let err = human(&e);
    assert!(err.contains("epoch: none"), "{err}");
    assert!(err.contains("leoctl epoch begin --frozen"), "{err}");
    assert!(err.contains("prefix cache host-b: none"), "{err}");
    let empty = event(&e);
    assert_eq!(empty["service"], serde_json::Value::Null);
    assert_eq!(
        empty.get("max_prompt_tokens"),
        Some(&serde_json::Value::Null)
    );
    assert_eq!(empty["prefix"], serde_json::json!([]));
    assert_eq!(empty["prefix_unreachable"], serde_json::json!([]));

    let path = e.config_path();
    fs::write(
        &path,
        config.replace("lock_host = \"host-b\"", "lock_host = \"host-a\""),
    )
    .unwrap();
    let o = e.cmd(&["status"]).output().unwrap();
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(
        text(&o).contains(
            "the lock commands run on the lock host host-a (192.0.2.1) only: leo.toml lock_host (this host: "
        ),
        "{}",
        text(&o)
    );
    assert!(!e.state().join("lock").exists());

    fs::write(&path, config.replace("lock_host = \"host-b\"\n", "")).unwrap();
    let o = e.cmd(&["status"]).output().unwrap();
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(
        text(&o).contains("leo.toml: lock_host is missing: set the top-level key lock_host"),
        "{}",
        text(&o)
    );
}

#[test]
fn status_json_reports_the_service_and_prefix_caches() {
    let e = Env::new("192.0.2.1", 1);
    // a live cooperative service: its supervisor's command line names leoctl
    let mut sup = Command::new("bash")
        .args(["-c", "exec -a leoctl-test-supervisor sleep 30"])
        .spawn()
        .unwrap();
    let (state_dir, data_dir) = (e.state(), e.data());
    fs::create_dir_all(&state_dir).unwrap();
    let service = serde_json::json!({
        "supervisor_pid": sup.id(), "label": "svc", "argv": ["leoctl", "serve"], "preemptible": true,
        "grace_s": 30, "endpoint": "http://127.0.0.1:18080/v1", "front_port": 18080, "state": "serving",
        "since": "2026-12-02T00:00:00Z", "launches": 2, "preemptions": 1, "requesters": [],
        "retry_at": null, "service_dir": "/s", "run_dir": null,
        "scoped": {"grant": "g", "generation": "gen"},
        "updated_at": "2026-12-02T00:00:01Z", "ended_at": null, "exit_code": null,
    });
    fs::write(state_dir.join("service.json"), service.to_string()).unwrap();
    let stats = data_dir.join("prefix-cache/layout-a/rank1/stats.json");
    fs::create_dir_all(stats.parent().unwrap()).unwrap();
    fs::write(
        &stats,
        r#"{"pid":4242,"updated":1796000000,"rank":1,"memory":{"bytes":1,"blocks":2,"budget":3,"hits":4},"ssd":{"bytes":5,"blocks":6,"budget":7,"hits":8},"misses":9,"pending":10,"writes":11,"write_ms":1.5,"write_skips":12}"#,
    )
    .unwrap();

    let err = human(&e);
    assert!(
        err.contains("\n--- service: mode cooperative under a lease epoch (lease g, generation gen); state serving"),
        "{err}"
    );
    assert!(
        err.contains("\nprefix cache layout-a rank1: mem=1/3 B (2 blocks, 4 hits)"),
        "{err}"
    );
    let v = event(&e);
    // a service waiting to retry a failed launch: both forms show why
    let why = "launch 5 ended before ready (exit 3), 4 in a row; next try in 1.6 s";
    let mut waiting = service.clone();
    waiting["state"] = "restarting".into();
    waiting["retry_at"] = "2026-12-02T00:00:12.000Z".into();
    waiting["reason"] = why.into();
    fs::write(state_dir.join("service.json"), waiting.to_string()).unwrap();
    let err = human(&e);
    assert!(
        err.contains("\n--- service: mode cooperative under a lease epoch (lease g, generation gen); state restarting")
            && err.contains(&format!("; {why}\n")),
        "{err}"
    );
    let w = event(&e);
    assert_eq!(w["service"]["state"], "restarting", "{w}");
    assert_eq!(w["service"]["reason"], why, "{w}");
    sup.kill().unwrap();
    sup.wait().unwrap();
    for key in ["lock", "run_lock", "segment"] {
        assert!(v.get(key).is_none(), "{key}: {v}");
    }
    assert_eq!(v["epoch"]["state"], "none");
    assert!(v["epoch"].get("coarse").is_none(), "{v}");
    assert_eq!(
        v["service"],
        serde_json::json!({
            "label": "svc", "state": "serving", "since": "2026-12-02T00:00:00Z", "preemptible": true,
            "endpoint": "http://127.0.0.1:18080/v1", "supervisor_pid": sup.id(), "launches": 2,
            "preemptions": 1, "run_dir": null, "service_dir": "/s", "reason": null,
            "lease": {"grant": "g", "generation": "gen"},
        })
    );
    assert_eq!(
        v["prefix"],
        serde_json::json!([{
            "host": "host-b", "layout": "layout-a", "rank": 1,
            "memory": {"bytes": 1, "budget": 3, "blocks": 2, "hits": 4},
            "ssd": {"bytes": 5, "budget": 7, "blocks": 6, "hits": 8},
            "misses": 9, "pending": 10, "writes": 11, "write_ms": 1.5, "write_skips": 12,
            // An older stats file: the fields it lacks read as zeros.
            "pending_bytes": 0, "spilled": 0, "retrying": 0, "spill_drops": 0,
            "reopened_blocks": 0, "reopened_hits": 0,
            "startup": {"files": 0, "compatible": 0, "index_ms": null},
            "invalid": {"build": 0, "config": 0, "layout": 0, "format": 0, "position": 0, "damaged": 0},
            "pid": 4242, "updated": 1796000000u64,
        }])
    );
    assert_eq!(v["prefix_unreachable"], serde_json::json!([]));
    // the service is gone: null
    assert_eq!(event(&e)["service"], serde_json::Value::Null);
}

/// Replies to one real status probe; `before_reply` can replace `launch.json` after the GET is in flight.
fn models_reply(
    listener: &TcpListener,
    response: &'static str,
    before_reply: impl FnOnce() + Send + 'static,
) -> std::thread::JoinHandle<()> {
    use std::io::{BufRead, BufReader, Write};

    let listener = listener.try_clone().unwrap();
    std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    assert!(Instant::now() < deadline, "no status probe");
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => panic!("accepting status probe: {e}"),
            }
        };
        // on macOS the accepted socket inherits the listener's non-blocking mode
        stream.set_nonblocking(false).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut request = BufReader::new(&mut stream);
        let mut line = String::new();
        request.read_line(&mut line).unwrap();
        assert_eq!(line, "GET /v1/models HTTP/1.1\r\n");
        loop {
            line.clear();
            assert_ne!(request.read_line(&mut line).unwrap(), 0);
            if line == "\r\n" {
                break;
            }
        }
        before_reply();
        stream.write_all(response.as_bytes()).unwrap();
    })
}

#[test]
fn status_reports_only_the_current_ready_serve_limit() {
    let e = Env::new("192.0.2.1", 1);
    let state = e.state();
    fs::create_dir_all(&state).unwrap();
    let path = state.join("launch.json");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let launch = serde_json::json!({
        "run_dir": "runs/backend", "label": "serve", "kind": "serve", "argv": [],
        "launcher_pid": std::process::id(), "host": "host-b", "phase": "ready", "ranks": [],
        "forward_pid": std::process::id(), "endpoint": format!("http://127.0.0.1:{port}/v1"),
        "started_at": "", "updated_at": "", "ended_at": null, "exit_code": null,
    });
    fs::write(&path, launch.to_string()).unwrap();
    let limit = || event(&e)["max_prompt_tokens"].clone();
    for (response, expected) in [
        (
            "HTTP/1.1 200 OK\r\nX-Leo-Max-Prompt-Tokens: 123\r\n\r\n",
            Some(123u32),
        ),
        (
            "HTTP/1.1 200 OK\r\nx-leo-max-prompt-tokens: 0\r\n\r\n",
            Some(0),
        ),
        (
            "HTTP/1.1 200 OK\r\nx-LeO-mAX-pRoMpT-tOkEnS:\t456 \r\n\r\n",
            Some(456),
        ),
        ("HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n", None),
        (
            "HTTP/1.1 200 OK\r\nX-Leo-Max-Prompt-Tokens: +1\r\n\r\n",
            None,
        ),
        (
            "HTTP/1.1 200 OK\r\nX-Leo-Max-Prompt-Tokens: 4294967296\r\n\r\n",
            None,
        ),
        (
            "HTTP/1.1 503 Unavailable\r\nX-Leo-Max-Prompt-Tokens: 1\r\n\r\n",
            None,
        ),
        ("HTTP/1.1 200 OK\r\nX-Leo-Max-Prompt-Tokens: 1\r\n", None),
    ] {
        let worker = models_reply(&listener, response, || {});
        assert_eq!(limit(), serde_json::json!(expected));
        worker.join().unwrap();
    }
    let ok = "HTTP/1.1 200 OK\r\nX-Leo-Max-Prompt-Tokens: 456\r\n\r\n";
    let worker = models_reply(&listener, ok, || {});
    assert!(human(&e).contains("\nmax_prompt_tokens=456\n"));
    worker.join().unwrap();

    // Transition away from ready while the old backend still responds.
    let mut stopped = launch.clone();
    stopped["phase"] = "stopped".into();
    let copy = path.clone();
    let worker = models_reply(&listener, ok, move || {
        fs::write(copy, stopped.to_string()).unwrap()
    });
    assert_eq!(limit(), serde_json::Value::Null);
    worker.join().unwrap();
    assert_eq!(limit(), serde_json::Value::Null);

    // Neither a stale forward PID nor an arbitrary URL is eligible for probing.
    for (key, value) in [
        ("forward_pid", serde_json::json!(0)),
        ("launcher_pid", serde_json::json!(0)),
        (
            "endpoint",
            serde_json::json!(format!("http://localhost:{port}/v1")),
        ),
    ] {
        let mut stale = launch.clone();
        stale[key] = value;
        fs::write(&path, stale.to_string()).unwrap();
        assert_eq!(limit(), serde_json::Value::Null);
    }
    // The invalid candidates must not even connect to our listener.
    assert!(matches!(listener.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock));

    // The cooperative status can still name an old run while an exclusive serve takes its place.
    let mut sup = Command::new("bash")
        .args(["-c", "exec -a leoctl-test-supervisor sleep 30"])
        .spawn()
        .unwrap();
    let service = serde_json::json!({
        "supervisor_pid": sup.id(), "label": "svc", "argv": ["leoctl", "serve"], "preemptible": true,
        "grace_s": 30, "endpoint": "http://127.0.0.1:18080/v1", "front_port": 18080, "state": "preempted",
        "since": "", "launches": 1, "preemptions": 1, "requesters": [], "retry_at": null,
        "service_dir": "runs/service", "run_dir": "runs/backend", "updated_at": "",
        "ended_at": null, "exit_code": null,
        "scoped": {"grant": null, "generation": null},
    });
    fs::write(state.join("service.json"), service.to_string()).unwrap();
    fs::remove_file(&path).unwrap();
    let preempted = event(&e);
    let mut exclusive = launch;
    exclusive["run_dir"] = "runs/exclusive".into();
    fs::write(&path, exclusive.to_string()).unwrap();
    let worker = models_reply(&listener, ok, || {});
    let during_acquire = event(&e);
    sup.kill().unwrap();
    sup.wait().unwrap();
    assert_eq!(preempted["service"]["state"], "preempted");
    assert_eq!(
        preempted.get("max_prompt_tokens"),
        Some(&serde_json::Value::Null)
    );
    assert_eq!(during_acquire["service"]["state"], "preempted");
    assert_eq!(during_acquire["max_prompt_tokens"], 456);
    worker.join().unwrap();
}

#[test]
fn acquire_and_request_release_refuse_json() {
    let e = Env::new("192.0.2.1", 1);
    for args in [
        &[
            "--json",
            "acquire",
            "--timeout",
            "1",
            "--duration",
            "1",
            "--",
            "true",
        ][..],
        &["--json", "request-release", "1"],
    ] {
        let o = e.cmd(args).output().unwrap();
        assert_eq!(o.status.code(), Some(2), "{o:?}");
        assert!(o.stdout.is_empty(), "{o:?}");
    }
    assert!(!e.state().join("lock").exists());
}
