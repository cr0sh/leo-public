//! The scoped `leoctl hold`, `acquire --shm attach`, `request-release` and `segment` under a lease epoch, one Mac:
//! host-b is this home (the lock host, rank 1), host-a its own home reached through the fake ssh (`tests/common`).
//! The fill is the HF fixture's (a few KB): host-a converts its rank and serves host-b's from its in-process sender
//! on loopback (`LEO_FILL_ADDR=127.0.0.1:0`, `LEO_HF_LAYOUT`); host-a's part is `leo lease-hold` under the relay, so
//! its client's death is the end of its input. The ranks are the harness's fake rank (`verify` prints the lease
//! verification of its host); the real `leo-shmd` plans the manifests (`FAKE_REAL_SHMD`).
//!
//! Covered: a fill advertised on both hosts, attached by two leases in turn whose ranks verify the attach on both
//! hosts, released by `request-release`, then the epoch's end fencing clean; a fill refused while a generation lives
//! and `--replace` waiting for an attach to end before it replaces (the old generation then refuses an attach); a
//! killed hold, a killed host-a session and a killed host-a claimant each leaving nothing live (a stale
//! advertisement that an attach refuses and the next fill reclaims), the epoch still ending clean; and bypasses
//! (a malformed or foreign capability for `lease-hold`, a copied `LEO_LEASE` of an attach).

mod common;
#[path = "common/lease_fx.rs"]
mod lease_fx;

use common::*;
use lease_fx::*;

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use lease_fx::{HF_MD as MD, advert_a as ad_a, advert_b as ad_b, ctl_hf as ctl};
use leo_lock::{Layout, LeaseFd, Mode};
use leo_shm::client::Client;
use leo_shm::hf::fixture::REVISION;
use serde_json::Value;
use sha2::Digest;
use std::os::fd::AsRawFd;
fn bytes(seed: u64, n: usize) -> Vec<u8> {
    (0..n as u64)
        .map(|i| (i.wrapping_mul(31).wrapping_add(seed * 7) % 251) as u8)
        .collect()
}

fn hx() -> Lx {
    hf_lx(1)
}
/// A running `leoctl --json hold`: its stdout's lines, its stderr in a file.
struct Hold {
    child: Child,
    lines: Receiver<String>,
    event: Value,
    err: PathBuf,
}

impl Drop for Hold {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

impl Hold {
    fn start(x: &Lx, args: &[&str]) -> Hold {
        let err = x.e.t.join(format!(
            "hold-{}.err",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let ttl: &[&str] = if args.contains(&"--ttl") {
            &[]
        } else {
            &["--ttl", "600"]
        };
        let mut child = ctl(x, &[&["--json", "hold"], ttl, args].concat())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(fs::File::create(&err).unwrap())
            .spawn()
            .unwrap();
        let out = child.stdout.take().unwrap();
        let (tx, lines) = channel();
        std::thread::spawn(move || {
            for l in BufReader::new(out).lines().map_while(Result::ok) {
                let _ = tx.send(l);
            }
        });
        Hold {
            child,
            lines,
            err,
            event: Value::Null,
        }
    }

    fn stderr(&self) -> String {
        fs::read_to_string(&self.err).unwrap_or_default()
    }

    /// The `ready` event's generation, within [`LIMIT`].
    fn ready(&mut self) -> String {
        let t0 = Instant::now();
        loop {
            if let Ok(l) = self.lines.recv_timeout(Duration::from_millis(100)) {
                let v: Value = serde_json::from_str(&l).unwrap_or_else(|e| panic!("{e}: {l}"));
                if v["event"] == "ready" {
                    self.event = v.clone();
                    return v["generation"].as_str().unwrap().to_string();
                }
            }
            if let Some(s) = self.child.try_wait().unwrap() {
                panic!("hold exited {s:?} before ready:\n{}", self.stderr());
            }
            assert!(t0.elapsed() < LIMIT, "not ready:\n{}", self.stderr());
        }
    }

    fn released(&self, reason: &str, code: i32) {
        let line = self.lines.recv_timeout(LIMIT).unwrap();
        let v: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(
            self.lines.recv_timeout(LIMIT),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
        );
        assert_eq!(v["event"], "released");
        assert_eq!(v["exit_code"], code);
        assert_eq!(v["reason"], reason);
        assert_eq!(v["run_dir"], run_dir(self).unwrap().to_str().unwrap());
    }
    /// Its exit code, within [`LIMIT`].
    fn wait(&mut self) -> Option<i32> {
        let t0 = Instant::now();
        loop {
            if let Some(s) = self.child.try_wait().unwrap() {
                return s.code();
            }
            assert!(
                t0.elapsed() < LIMIT,
                "hold still running:\n{}",
                self.stderr()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn running(&mut self) -> bool {
        self.child.try_wait().unwrap().is_none()
    }
}

/// The `lease` event a rank's `verify` wrote in the newest run dir under `state` that has a rank `rank` log.
fn verified_last(state: &Path, rank: usize) -> Value {
    let mut runs: Vec<PathBuf> = fs::read_dir(state.join("runs"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.join(format!("rank{rank}/log")).exists())
        .collect();
    runs.sort();
    let log = fs::read_to_string(runs.last().unwrap().join(format!("rank{rank}/log"))).unwrap();
    assert!(log.contains("verify exit 0"), "{log}");
    let line = log
        .lines()
        .find(|l| l.contains("\"event\":\"lease\""))
        .unwrap_or_else(|| panic!("no lease event:\n{log}"));
    serde_json::from_str(line).unwrap()
}

/// `leoctl --json segment`'s event.
fn segment(x: &Lx) -> Value {
    let o = run(ctl(x, &["--json", "segment"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    events_of(&o.stdout).remove(0)
}

/// An attach lease running `leoctl run -- verify`: exit 0, and both ranks verified the attach of `generation`.
fn attach_and_verify(x: &Lx, generation: &str) {
    let o = run(ctl(
        x,
        &[
            "acquire",
            "--timeout",
            "30",
            "--duration",
            "120",
            "--shm",
            "attach",
            "--",
            leoctl(),
            "run",
            "--",
            "verify",
        ],
    ));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    for (state, rank) in [(x.e.state(), 1), (x.a_state(), 0)] {
        let v = verified_last(&state, rank);
        assert_eq!(v["shm"], "attach", "{v}");
        assert_eq!(v["generation"], generation, "{v}");
        assert_eq!(v["hosts"], serde_json::json!(["host-a", "host-b"]));
    }
}

#[test]
#[ignore = "check-long: runs the two-host holder lifecycle and attach proofs across subprocesses"]
fn a_fill_is_attached_released_and_the_epoch_ends_clean_long() {
    fill_attach_release(false);
}

#[test]
#[ignore = "check-long: repeats the two-host attach and rank verification against the same hold"]
fn repeated_attaches_leave_the_epoch_clean_long() {
    fill_attach_release(true);
}

fn fill_attach_release(verify_ranks: bool) {
    let mut x = hx();
    x.begin();
    let mut h = Hold::start(&x, &[]);
    let g = h.ready();
    assert_eq!(ad_b(&x).as_deref(), Some(g.as_str()));
    assert_eq!(ad_a(&x).as_deref(), Some(g.as_str()));
    check_pair(&x, &h, &g);
    let s = segment(&x);
    assert_eq!(
        (s["state"].as_str(), s["generation"].as_str()),
        (Some("resident"), Some(g.as_str())),
        "{s}"
    );
    let st = x.status();
    let segs = st["segments"].as_array().unwrap();
    assert_eq!(segs.len(), 2, "{st}");
    for seg in segs {
        assert_eq!(
            (seg["generation"].as_str(), &seg["live"]),
            (Some(g.as_str()), &Value::Bool(true)),
            "{st}"
        );
    }
    if verify_ranks {
        // Both ranks verify each of the two attach grants against the original generation.
        attach_and_verify(&x, &g);
        attach_and_verify(&x, &g);
    } else {
        // A real two-host attach grant, verified directly without starting the rank launcher.
        let o = run(x.acquire(
            &["--shm", "attach"],
            &[leoctl(), "--json", "lease", "verify"],
        ));
        assert_eq!(o.status.code(), Some(0), "{}", text(&o));
        let lease = events_of(&o.stdout)
            .into_iter()
            .find(|v| v["event"] == "lease")
            .unwrap_or_else(|| panic!("no lease event: {}", text(&o)));
        assert_eq!(lease["shm"], "attach", "{lease}");
        assert_eq!(lease["generation"], g.as_str(), "{lease}");
        assert_eq!(lease["hosts"], serde_json::json!(["host-a", "host-b"]));
    }
    assert!(h.running(), "{}", h.stderr());
    // the release: both hosts' parts drain and go, the hold ends 0
    let release = Instant::now();
    let o = run(ctl(&x, &["request-release", "30"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(h.wait(), Some(0), "{}", h.stderr());
    assert!(release.elapsed() < Duration::from_secs(20));
    let rd = run_dir(&h).unwrap();
    let released_at = |part| event(&rd, part, "released")["t_unix_ms"].as_u64().unwrap();
    assert!(released_at("lo").abs_diff(released_at("hi")) < 3000);
    for rank in [0, 1] {
        assert!(!paths(&x, rank, MD, &g).0.exists());
    }
    h.released("release-request", 0);
    reclaimed(&run_dir(&h).unwrap(), &g);
    assert_eq!((ad_b(&x), ad_a(&x)), (None, None));
    assert_eq!(segment(&x)["state"], "none");
    // nothing to attach to now
    let o = run(ctl(
        &x,
        &[
            "acquire",
            "--timeout",
            "5",
            "--duration",
            "5",
            "--shm",
            "attach",
            "--",
            "true",
        ],
    ));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    x.end();
}

#[test]
#[ignore = "check-long: two-host hold replacement waits for a live attach and refills"]
fn a_replace_waits_for_the_attach_and_the_old_generation_is_gone_long() {
    let mut x = hx();
    x.begin();
    let mut h1 = Hold::start(&x, &[]);
    let g1 = h1.ready();
    // an attach that stays until told
    let go = x.e.t.join("go");
    let mut attach = ctl(&x, &[]);
    attach.args([
        "acquire",
        "--timeout",
        "30",
        "--duration",
        "120",
        "--shm",
        "attach",
        "--",
        "/bin/sh",
        "-c",
        &wait_for(&go),
    ]);
    let attach = spawn(attach);
    eventually("the attach lease", || {
        x.status()["leases"].as_array().is_some_and(|l| {
            l.iter()
                .any(|l| l["live"] == true && l["generation"] == g1.as_str())
        })
    });
    // a plain fill finds the live generation: refused, naming --replace
    let o = run(ctl(&x, &["hold", "--ttl", "60"]));
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(text(&o).contains("--replace"), "{}", text(&o));
    // the replace asks the old generation to release and waits for its users: the attach
    let mut h2 = Hold::start(&x, &["--replace", "--timeout", "60"]);
    // A vanished advertisement proves the holder already received the release, rather than the child just
    // taking time to get started. It still must neither exit nor admit the replacement with the users alive.
    eventually("both parts draining", || {
        ad_a(&x).is_none() && ad_b(&x).is_none()
    });
    assert!(h2.running(), "{}", h2.stderr());
    assert!(
        h1.running(),
        "the old hold drains while the attach lives: {}",
        h1.stderr()
    );
    fs::write(&go, "").unwrap();
    assert_eq!(finish(attach).status.code(), Some(0));
    assert_eq!(h1.wait(), Some(0), "{}", h1.stderr());
    let g2 = h2.ready();
    assert_ne!(g1, g2);
    assert_eq!(ad_b(&x).as_deref(), Some(g2.as_str()));
    assert_eq!(ad_a(&x).as_deref(), Some(g2.as_str()));
    // the old generation refuses an attach; the new one attaches
    let o = run(ctl(
        &x,
        &[
            "acquire",
            "--timeout",
            "5",
            "--duration",
            "5",
            "--shm",
            "attach",
            "--generation",
            &g1,
            "--",
            "true",
        ],
    ));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    attach_and_verify(&x, &g2);
    let o = run(ctl(&x, &["request-release", "30"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(h2.wait(), Some(0), "{}", h2.stderr());
    x.end();
}

/// Whether every `lease-hold` session the fake ssh recorded has ended (host-a's part holder is gone).
fn lease_holds_gone(x: &Lx) -> bool {
    fs::read_dir(&x.pids).unwrap().all(|e| {
        let e = e.unwrap();
        let pid: i32 = e.file_name().to_str().unwrap().parse().unwrap();
        // SAFETY: signal 0 only asks whether the pid exists
        !fs::read_to_string(e.path()).unwrap().contains("lease-hold")
            || unsafe { libc::kill(pid, 0) } != 0
    })
}

/// Whether a `lease-hold` session was started (its ssh recorded).
fn lease_hold_started(x: &Lx) -> bool {
    fs::read_dir(&x.pids)
        .unwrap()
        .any(|e| fs::read_to_string(e.unwrap().path()).is_ok_and(|t| t.contains("lease-hold")))
}

/// After a hold died: host-a's part holder ends, no part is live, an attach is refused, and a new hold fills
/// (reclaiming what was left), is released and leaves nothing advertised.
fn recovers(x: &Lx) {
    eventually("host-a's part holder ended", || lease_holds_gone(x));
    eventually("no live part", || {
        segment(x)["hosts"]
            .as_array()
            .unwrap()
            .iter()
            .all(|h| h["live"] != true && h["error"].is_null())
    });
    let o = run(ctl(
        x,
        &[
            "acquire",
            "--timeout",
            "5",
            "--duration",
            "5",
            "--shm",
            "attach",
            "--",
            "true",
        ],
    ));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    x.clear_pids();
    let mut h = Hold::start(x, &[]);
    h.ready();
    let o = run(ctl(x, &["request-release", "30"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(h.wait(), Some(0), "{}", h.stderr());
    assert_eq!((ad_a(x), ad_b(x)), (None, None));
    x.clear_pids();
}

/// The run dir a hold logged when it was admitted.
fn run_dir(h: &Hold) -> Option<PathBuf> {
    h.stderr()
        .lines()
        .find_map(|l| l.split_once("admitted (lease ")?.1.split_once("; run dir "))
        .map(|(_, d)| PathBuf::from(d.trim()))
}

#[test]
#[ignore = "check-long: runs the two-host holder lifecycle and attach proofs across subprocesses"]
fn hold_killed_after_admission_long() {
    let mut x = hx();
    x.begin();
    // admitted, nothing claimed yet
    let mut h = Hold::start(&x, &[]);
    eventually("the admission", || run_dir(&h).is_some());
    signal(&h.child, libc::SIGKILL);
    h.wait();
    recovers(&x);
    x.end();
}

#[test]
#[ignore = "check-long: runs the two-host holder lifecycle and attach proofs across subprocesses"]
fn hold_killed_during_claim_long() {
    let mut x = hx();
    x.begin();
    // host-a's claim under way: its session started
    let mut h = Hold::start(&x, &[]);
    eventually("host-a's session", || lease_hold_started(&x));
    signal(&h.child, libc::SIGKILL);
    h.wait();
    recovers(&x);
    x.end();
}

#[test]
#[ignore = "check-long: runs the two-host holder lifecycle and attach proofs across subprocesses"]
fn hold_killed_during_fill_long() {
    let mut x = hx();
    x.begin();
    // filling: host-a's sender listens
    let mut h = Hold::start(&x, &[]);
    eventually("host-a's sender", || {
        run_dir(&h).is_some_and(|d| {
            fs::read_to_string(d.join("holder-hi.jsonl")).is_ok_and(|l| l.contains("\"listening\""))
        })
    });
    signal(&h.child, libc::SIGKILL);
    h.wait();
    recovers(&x);
    x.end();
}

#[test]
#[ignore = "check-long: kills the two-host hold during an attached drain and verifies a refill"]
fn hold_killed_during_drain_long() {
    let mut x = hx();
    x.begin();
    // draining: a release waits for an attach's users, then the hold dies
    let mut h = Hold::start(&x, &[]);
    let g = h.ready();
    let go = x.e.t.join("go-drain");
    let attach = spawn(ctl(
        &x,
        &[
            "acquire",
            "--timeout",
            "30",
            "--duration",
            "120",
            "--shm",
            "attach",
            "--",
            "/bin/sh",
            "-c",
            &wait_for(&go),
        ],
    ));
    eventually("the attach lease", || {
        x.status()["leases"].as_array().is_some_and(|l| {
            l.iter()
                .any(|l| l["live"] == true && l["generation"] == g.as_str())
        })
    });
    let release = spawn(ctl(&x, &["request-release", "60"]));
    eventually("both parts draining", || {
        ad_b(&x).is_none() && ad_a(&x).is_none()
    });
    assert!(h.running(), "{}", h.stderr());
    signal(&h.child, libc::SIGKILL);
    h.wait();
    fs::write(&go, "").unwrap();
    assert_eq!(finish(attach).status.code(), Some(0));
    assert_eq!(finish(release).status.code(), Some(0));
    recovers(&x);
    x.end();
}

#[test]
#[ignore = "check-long: observes a resident TTL drain past the production stop grace"]
fn a_ttl_drain_waits_for_its_users_without_a_deadline_long() {
    let mut x = hx();
    x.begin();
    let mut h = Hold::start(&x, &["--ttl", "8"]);
    let g = h.ready();
    let go = x.e.t.join("go-ttl");
    let attach = spawn(ctl(
        &x,
        &[
            "acquire",
            "--timeout",
            "30",
            "--duration",
            "120",
            "--shm",
            "attach",
            "--",
            "/bin/sh",
            "-c",
            &wait_for(&go),
        ],
    ));
    eventually("the attach lease", || {
        x.status()["leases"].as_array().is_some_and(|l| {
            l.iter()
                .any(|l| l["live"] == true && l["generation"] == g.as_str())
        })
    });
    // the TTL passes: both parts stop new attachments and wait for the attach, past a stop's 30 s grace
    eventually("both parts draining", || {
        ad_b(&x).is_none() && ad_a(&x).is_none()
    });
    std::thread::sleep(Duration::from_secs(35));
    assert!(h.running(), "the TTL drain gave up: {}", h.stderr());
    assert!(!lease_holds_gone(&x), "host-a's part gave up");
    fs::write(&go, "").unwrap();
    assert_eq!(finish(attach).status.code(), Some(0));
    assert_eq!(h.wait(), Some(0), "{}", h.stderr());
    let log = fs::read_to_string(run_dir(&h).unwrap().join("holder-lo.jsonl")).unwrap();
    assert!(log.contains("\"reclaimed\""), "{log}");
    let log = fs::read_to_string(run_dir(&h).unwrap().join("holder-hi.jsonl")).unwrap();
    assert!(log.contains("\"reclaimed\""), "{log}");
    x.end();
}
/// The pids of `parent`'s children.
fn children(parent: i32) -> Vec<i32> {
    let o = Command::new("pgrep")
        .args(["-P", &parent.to_string()])
        .output()
        .unwrap();
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter_map(|l| l.trim().parse().ok())
        .collect()
}

#[test]
#[ignore = "check-long: runs the two-host holder lifecycle and attach proofs across subprocesses"]
fn interrupted_holds_leave_nothing_live_and_the_next_fill_reclaims_long() {
    let mut x = hx();
    x.begin();
    // the hold killed: host-a's part sees its input end and drains; host-b's advertisement is stale
    let mut h1 = Hold::start(&x, &[]);
    let g1 = h1.ready();
    signal(&h1.child, libc::SIGKILL);
    h1.wait();
    eventually("host-a's part released", || ad_a(&x).is_none());
    assert_eq!(ad_b(&x).as_deref(), Some(g1.as_str()));
    let s = segment(&x);
    assert_eq!(s["state"], "other", "{s}");
    let o = run(ctl(
        &x,
        &[
            "acquire",
            "--timeout",
            "5",
            "--duration",
            "5",
            "--shm",
            "attach",
            "--generation",
            &g1,
            "--",
            "true",
        ],
    ));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    // the next fill reclaims the stale part; then host-a's session killed: both parts end, the hold fails
    x.clear_pids();
    let mut h2 = Hold::start(&x, &[]);
    let g2 = h2.ready();
    assert_ne!(g1, g2);
    let relay = x.ssh_pid("lease-hold");
    kill_if(relay, &x.e.t.display().to_string());
    assert_eq!(h2.wait(), Some(1), "{}", h2.stderr());
    eventually("both parts released", || {
        ad_a(&x).is_none() && ad_b(&x).is_none()
    });
    x.end();
}

#[test]
#[ignore = "check-long: runs the two-host holder lifecycle and attach proofs across subprocesses"]
fn a_killed_remote_claimant_leaves_only_a_stale_advertisement_long() {
    let mut x = hx();
    x.begin();
    // host-a's claimant killed: its stale advertisement stays until the next fill or the end; the hold fails
    x.clear_pids();
    let mut h3 = Hold::start(&x, &[]);
    let g3 = h3.ready();
    let watch = watcher(&x, 0, &g3);
    let relay = x.ssh_pid("lease-hold");
    let claimant = children(relay);
    assert_eq!(claimant.len(), 1, "{claimant:?}");
    // SAFETY: SIGKILL to the relay's child, the lease-hold this test started.
    unsafe { libc::kill(claimant[0], libc::SIGKILL) };
    assert_eq!(h3.wait(), Some(1), "{}", h3.stderr());
    h3.released("failure", 1);
    assert!(
        h3.stderr().contains("host-a's holder exited"),
        "{}",
        h3.stderr()
    );
    assert_eq!(
        event(&run_dir(&h3).unwrap(), "lo", "reclaimed")["generation"],
        g3
    );
    watcher_gone(watch, "eof");
    eventually("host-b's part released", || ad_b(&x).is_none());
    assert_eq!(ad_a(&x).as_deref(), Some(g3.as_str()));
    let o = run(ctl(
        &x,
        &[
            "acquire",
            "--timeout",
            "5",
            "--duration",
            "5",
            "--shm",
            "attach",
            "--",
            "true",
        ],
    ));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    // the end fences both hosts, sweeping the stale advertisement
    x.end();
}

type Spec = (&'static str, &'static str, &'static [u64], usize);

const MODEL: [(&str, &[Spec]); 2] = [
    (
        "model-00001-of-00002.safetensors",
        &[
            ("a.weight", "BF16", &[3, 5], 30),
            ("b.weight", "U8", &[70000], 70000),
        ],
    ),
    (
        "model-00002-of-00002.safetensors",
        &[("d.weight", "F32", &[10, 10], 400)],
    ),
];
const DSPARK: (&str, &[Spec]) = (
    "dspark-00001.safetensors",
    &[("f.weight", "BF16", &[4, 4], 32)],
);

/// A safetensors file of `tensors` with rank metadata; the data differs per rank.
fn write_st(path: &Path, rank: &str, tensors: &[Spec]) {
    let mut header = serde_json::Map::new();
    header.insert(
        "__metadata__".into(),
        serde_json::json!({"omlx_tensor_rank": rank, "omlx_tensor_size": "2"}),
    );
    let mut data = Vec::new();
    for (i, (name, dt, shape, nb)) in tensors.iter().enumerate() {
        header.insert(
            name.to_string(),
            serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [data.len(), data.len() + nb]}),
        );
        data.extend(bytes(
            i as u64 + 7 + 100 * rank.parse::<u64>().unwrap_or(9),
            *nb,
        ));
    }
    let h = serde_json::to_vec(&header).unwrap();
    let mut b = (h.len() as u64).to_le_bytes().to_vec();
    b.extend(h);
    b.extend(data);
    fs::write(path, b).unwrap();
}

/// `<home>/models/tp2` and `tp2-dspark` (model files symlinked into tp2, plus a dspark file).
fn write_models(home: &Path, rank: &str) {
    let tp2 = home.join("models/tp2");
    let ds = home.join("models/tp2-dspark");
    fs::create_dir_all(&tp2).unwrap();
    fs::create_dir_all(&ds).unwrap();
    let mut wm = serde_json::Map::new();
    for (file, tensors) in MODEL {
        write_st(&tp2.join(file), rank, tensors);
        std::os::unix::fs::symlink(tp2.join(file), ds.join(file)).unwrap();
        for t in tensors {
            wm.insert(t.0.into(), Value::String(file.into()));
        }
    }
    let index =
        |wm: &serde_json::Map<String, Value>| serde_json::json!({ "weight_map": wm }).to_string();
    fs::write(tp2.join("model.safetensors.index.json"), index(&wm)).unwrap();
    write_st(&ds.join(DSPARK.0), rank, DSPARK.1);
    for t in DSPARK.1 {
        wm.insert(t.0.into(), Value::String(DSPARK.0.into()));
    }
    fs::write(ds.join("model.safetensors.index.json"), index(&wm)).unwrap();
}

/// The bytes of tensor `name` in the safetensors file `path`.
fn file_tensor(path: &Path, name: &str) -> Vec<u8> {
    let b = fs::read(path).unwrap();
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let h: Value = serde_json::from_slice(&b[8..8 + n]).unwrap();
    let o = &h[name]["data_offsets"];
    let (s, e) = (
        o[0].as_u64().unwrap() as usize,
        o[1].as_u64().unwrap() as usize,
    );
    b[8 + n + s..8 + n + e].to_vec()
}

fn event(rd: &Path, part: &str, name: &str) -> Value {
    let log = fs::read_to_string(rd.join(format!("holder-{part}.jsonl"))).unwrap();
    log.lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .find(|v| v["event"] == name)
        .unwrap_or_else(|| panic!("no {name} in {log}"))
}

fn reclaimed(rd: &Path, g: &str) {
    for part in ["lo", "hi"] {
        assert_eq!(event(rd, part, "reclaimed")["generation"], g);
    }
}

fn paths(x: &Lx, rank: usize, md: &str, g: &str) -> (PathBuf, PathBuf, PathBuf) {
    let (roots, home) = if rank == 1 {
        (x.adm().roots().segment(1).unwrap(), &x.e.t)
    } else {
        (
            Layout::new(x.a_state())
                .anchor_roots(0)
                .unwrap()
                .segment()
                .unwrap(),
            &x.a,
        )
    };
    (
        roots.fd_sock_path(g),
        home.join(format!(".local/share/leo/shm/manifest-{md}.tsv")),
        roots.users_lock(),
    )
}

fn mapped(c: &Client, name: &str, want: &[u8]) {
    let t = c.tensor(name).unwrap();
    // SAFETY: the tensor is inside the read-only mapping owned by c.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(t.ptr, t.nbytes) },
        want,
        "{name}"
    );
}

fn check_pair(x: &Lx, h: &Hold, g: &str) {
    let rd = run_dir(h).unwrap();
    let ready = &h.event;
    let seg = &ready["segment"];
    assert_eq!(seg["state"], "resident");
    assert_eq!(seg["holder_pid"], h.child.id());
    let expires = seg["expires"].as_u64().unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    assert!(expires.abs_diff(now + 600) < 30, "{ready}");
    assert_eq!(ready["ttl_s"], 600);
    assert_eq!(ready["expires"], expires);
    assert_eq!(ready["model_dir"], MD);
    assert_eq!(ready["run_dir"], rd.to_str().unwrap());
    assert_eq!(ready["hold_id"], rd.file_name().unwrap().to_str().unwrap());
    assert!(ready["ready_s"].as_f64().unwrap() > 0.0);
    assert!(
        h.stderr()
            .contains(&format!("ready resident {} {expires} ", seg["bytes"])),
        "{}",
        h.stderr()
    );
    let cmd = fs::read_to_string(rd.join("command.txt")).unwrap();
    assert!(
        cmd.contains(&format!(
            "generation: {g}\nfill: hf ~/hub/models--test--tiny/snapshots/{REVISION}\n"
        )),
        "{cmd}"
    );
    let lo = event(&rd, "lo", "ready");
    let hi = event(&rd, "hi", "ready");
    assert_eq!(lo["source"], "net");
    assert_eq!(hi["source"], "hf");
    let listening = event(&rd, "hi", "listening");
    let addr: std::net::SocketAddrV4 = listening["addr"].as_str().unwrap().parse().unwrap();
    assert!(addr.ip().is_loopback() && addr.port() != 0);
    assert_eq!(lo["source_from"], listening["addr"]);
    assert_ne!(lo["content_sha256"], hi["content_sha256"]);
    assert_eq!(lo["layout_sha256"], hi["layout_sha256"]);
    assert_eq!(seg["manifest_sha256"], lo["manifest_sha256"]);
    assert_eq!(seg["bytes"], lo["total_bytes"]);
    let holders = ready["holders"].as_array().unwrap();
    assert_eq!(holders.len(), 2);
    for (rank, r, host) in [(1, &lo, "host-b"), (0, &hi, "host-a")] {
        assert_eq!(r["source_id"], format!("test/tiny@{REVISION}"));
        assert_eq!(r["generation"], g);
        assert_eq!(r["locked"], true);
        let hv = &holders[1 - rank];
        assert_eq!(hv["host"], host);
        assert_eq!(hv["pid"], r["pid"]);
        assert_eq!(hv["bytes"], r["total_bytes"]);
        assert_eq!(hv["source"], r["source"]);
        assert!(hv["fill_s"].is_number() && hv["gbps"].is_number());
        let (sock, m, u) = paths(x, rank, MD, g);
        let users = LeaseFd::try_lock(&u, Mode::Shared).unwrap().unwrap();
        let c = Client::attach_leased(&sock, &m, users.as_raw_fd()).unwrap();
        // hf_lx writes four known tensors. Only the attention sink is split.
        let sink = bytes(3, 32);
        mapped(
            &c,
            "language_model.layers.0.attn.attn_sink",
            &sink[rank * 16..(rank + 1) * 16],
        );
        mapped(&c, "language_model.norm.gamma", &bytes(1, 4000));
        mapped(&c, "language_model.layers.0.big.gamma", &bytes(2, 8000));
        mapped(&c, "language_model.mtp.0.norm.gamma", &bytes(4, 32));
    }
    let done = event(&rd, "hi", "done");
    assert_eq!(done["why"], "closed", "{done}");
    assert_eq!(done["sessions"], done["byes"]);
    assert_eq!(done["tensors"], 4);
    let m = fs::read_to_string(paths(x, 1, MD, g).1).unwrap();
    assert_eq!(
        m,
        fs::read_to_string(x.a.join(format!(".local/share/leo/shm/manifest-{MD}.rank1.tsv")))
            .unwrap()
    );
    assert!(
        m.lines().next().unwrap().contains(" rank=1 ")
            && m.contains(&format!(" hf_revision={REVISION} ")),
        "{m}"
    );
}

#[test]
fn mapped_watcher() {
    let Some(sock) = std::env::var_os("WATCH_SOCKET") else {
        return;
    };
    let m = std::env::var_os("WATCH_MANIFEST").unwrap();
    let c = Client::attach_leased(Path::new(&sock), Path::new(&m), 142).unwrap();
    mapped(&c, "language_model.norm.gamma", &bytes(1, 4000));
    c.exit_on_bye();
    fs::write(std::env::var_os("WATCH_READY").unwrap(), "").unwrap();
    std::thread::sleep(LIMIT);
    panic!("watcher survived release");
}

fn watcher(x: &Lx, rank: usize, g: &str) -> Child {
    let (sock, m, u) = paths(x, rank, MD, g);
    let users = LeaseFd::try_lock(&u, Mode::Shared).unwrap().unwrap();
    let ready = x.e.t.join(format!("watch-{rank}"));
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", "mapped_watcher", "--nocapture"])
        .env("WATCH_SOCKET", sock)
        .env("WATCH_MANIFEST", m)
        .env("WATCH_READY", &ready);
    users.inherit_into(&mut cmd, 142);
    let mut child = spawn(cmd);
    eventually("client mapped", || {
        assert!(child.try_wait().unwrap().is_none());
        ready.exists()
    });
    child
}

fn watcher_gone(child: Child, reason: &str) {
    let o = finish(child);
    assert_eq!(o.status.code(), Some(3), "{}", text(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr)
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .any(|v| v["event"] == "leo_shm_exit" && v["reason"] == reason),
        "{}",
        text(&o)
    );
}

/// Run on either host under an attach grant with MLX_RANK and the filled model directory set.
#[test]
#[ignore]
fn hw_attach() {
    let paths = leo_paths::Paths::from_env().unwrap();
    let layout = Layout::new(paths.state_dir());
    let rank: u32 = std::env::var("MLX_RANK").unwrap().parse().unwrap();
    let (roots, generation) = if rank == 1 {
        let adm = layout.admission(2, 1).unwrap();
        (
            adm.roots().segment(rank).unwrap(),
            leo_lock::verify(&adm).unwrap().generation,
        )
    } else {
        let a = layout.anchor_roots(rank).unwrap();
        (
            a.segment().unwrap(),
            leo_lock::verify_remote(&a).unwrap().generation,
        )
    };
    let g = generation.unwrap();
    let md = PathBuf::from(std::env::var_os("LEO_HW_MODEL_DIR").unwrap());
    let m = paths.shm_data_dir().join(format!(
        "manifest-{}.tsv",
        md.file_name().unwrap().to_str().unwrap()
    ));
    let t0 = Instant::now();
    let c =
        Client::attach_leased(&roots.fd_sock_path(&g), &m, leo_lock::FD_SHM + rank as i32).unwrap();
    let attach_ms = t0.elapsed().as_secs_f64() * 1e3;
    let manifest = fs::read_to_string(m).unwrap();
    let rows: Vec<Vec<&str>> = manifest
        .lines()
        .skip(1)
        .map(|l| l.split('\t').collect())
        .collect();
    let (mut n, mut compared, mut nbytes) = (0, 0, 0usize);
    let t0 = Instant::now();
    for i in 0..32 {
        let row = &rows[i * rows.len() / 32];
        let (name, src, src_off, nb) = (row[0], row[5], row[6], row[4]);
        let t = c.tensor(name).unwrap();
        let (off, nb): (u64, usize) = (src_off.parse().unwrap(), nb.parse().unwrap());
        assert_eq!(t.nbytes, nb, "{name}");
        // SAFETY: the client keeps the mapping alive; t lies inside it.
        let got = unsafe { std::slice::from_raw_parts(t.ptr, t.nbytes) };
        if src.starts_with("hf:") {
            std::hint::black_box(sha2::Sha256::digest(got));
        } else {
            let mut want = vec![0u8; nb];
            let mut f = fs::File::open(src).unwrap();
            std::io::Seek::seek(&mut f, std::io::SeekFrom::Start(off)).unwrap();
            f.read_exact(&mut want).unwrap();
            assert!(got == &want[..], "{name} differs from {src}");
            compared += 1;
        }
        n += 1;
        nbytes += nb;
    }

    println!(
        "generation {g}; attach {attach_ms:.1} ms; {n} tensors ({nbytes} bytes) read, {compared} equal their files, in {:.1} s",
        t0.elapsed().as_secs_f64()
    );
}

#[test]
#[ignore = "check-long: fills and waits for both holders to expire"]
fn ttl_expiry_long() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let mut x = hx();
    x.begin();
    // Only the remote holder sees this collector. Its ssh does not forward collector ports.
    let collector = x.a.join("collector.toml");
    fs::write(
        &collector,
        format!(
            "[observability]\notlp_endpoint = \"http://{}/v1/traces\"\ntrace_sampling = 1.0\n",
            listener.local_addr().unwrap()
        ),
    )
    .unwrap();
    let fake=FAKE_RANK.replace("case \"$1\" in lease-anchor","if [ \"$1\" = lease-hold ]; then export LEO_CONFIG=\"$HOME/collector.toml\"; fi\ncase \"$1\" in lease-anchor");
    fs::write(x.e.bin("leo"), fake).unwrap();
    x.e.write_record();
    x.e.write_record_in(&x.a);
    let o = run(ctl(&x, &["hold", "--ttl", "5"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    assert!(o.stdout.is_empty());
    let err = text(&o);
    assert!(
        err.contains("ready resident") && err.contains("done (ttl)"),
        "{err}"
    );
    let d = fs::read_dir(x.e.state().join("runs"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    reclaimed(&d, event(&d, "lo", "ready")["generation"].as_str().unwrap());
    assert_eq!((ad_a(&x), ad_b(&x)), (None, None));
    x.end();
}

#[test]
#[ignore = "check-long: signals a pair with a mapped client on each host"]
fn sigterm_releases_both_long() {
    let mut x = hx();
    x.begin();
    let mut h = Hold::start(&x, &[]);
    let g = h.ready();
    let watchers = [watcher(&x, 0, &g), watcher(&x, 1, &g)];
    signal(&h.child, libc::SIGTERM);
    for child in watchers {
        watcher_gone(child, "bye");
    }
    assert_eq!(h.wait(), Some(143), "{}", h.stderr());
    h.released("signal 15", 143);
    reclaimed(&run_dir(&h).unwrap(), &g);
    assert_eq!((ad_a(&x), ad_b(&x)), (None, None));
    x.end();
}

#[test]
#[ignore = "check-long: fills from HF then replaces with a pair of file shards"]
fn replace_releases_then_holds_long() {
    let mut x = hx();
    write_models(&x.e.t, "1");
    write_models(&x.a, "0");
    x.begin();
    let mut first = Hold::start(&x, &["--replace"]);
    let g = first.ready();
    let o = run(ctl(&x, &["hold"]));
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(text(&o).contains("leoctl hold --replace"), "{}", text(&o));
    assert!(first.running());
    assert_eq!((ad_a(&x), ad_b(&x)), (Some(g.clone()), Some(g.clone())));
    let mut next = Hold::start(&x, &["--replace", "--model-dir", "~/models/tp2-dspark"]);
    let g2 = next.ready();
    assert_ne!(g, g2);
    assert_eq!(first.wait(), Some(0), "{}", first.stderr());
    first.released("release-request", 0);
    reclaimed(&run_dir(&first).unwrap(), &g);
    assert_eq!(next.event["model_dir"], "tp2-dspark");
    assert_eq!(next.event["segment"]["holder_pid"], next.child.id());
    assert_eq!(segment(&x)["generation"], g2);
    for (rank, home) in [(0, &x.a), (1, &x.e.t)] {
        let (sock, m, u) = paths(&x, rank, "tp2-dspark", &g2);
        let users = LeaseFd::try_lock(&u, Mode::Shared).unwrap().unwrap();
        let c = Client::attach_leased(&sock, &m, users.as_raw_fd()).unwrap();
        for (f, name) in [(MODEL[0].0, "b.weight"), (DSPARK.0, "f.weight")] {
            mapped(
                &c,
                name,
                &file_tensor(&home.join("models/tp2-dspark").join(f), name),
            );
        }
    }
    let o = run(ctl(&x, &["request-release", "30"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(next.wait(), Some(0), "{}", next.stderr());
    next.released("release-request", 0);
    reclaimed(&run_dir(&next).unwrap(), &g2);
    x.end();
}

fn refusal(x: &Lx, args: &[&str], code: i32, why: &str) {
    let o = run(ctl(x, &[&["--json", "hold"], args].concat()));
    assert_eq!(o.status.code(), Some(code), "{}", text(&o));
    assert!(text(&o).contains(why), "{}", text(&o));
    assert!(!events_of(&o.stdout).iter().any(|v| v["event"] == "ready"));
    assert_eq!((ad_a(x), ad_b(x)), (None, None));
    assert!(!lease_hold_started(x));
}

#[test]
#[ignore = "check-long: validates both hosts and the snapshot before admitting a fill"]
fn hf_preflight_failures_long() {
    let mut x = hx();
    x.begin();
    let other = "1".repeat(40);
    for (home, host) in [(&x.a, "host-a"), (&x.e.t, "host-b")] {
        let p = home.join("models").join(MD).join("provenance.json");
        let meta = fs::read_to_string(&p).unwrap();
        fs::write(&p, meta.replace(REVISION, &other)).unwrap();
        refusal(
            &x,
            &[],
            1,
            &format!(
                "{host}: ~/models/{MD}/provenance.json names test/tiny@{other}, but leo.toml's hf_snapshot is test/tiny@{REVISION}"
            ),
        );
        fs::remove_file(&p).unwrap();
        refusal(&x, &[], 1, "provenance.json");
        fs::write(p, meta).unwrap();
    }
    fs::remove_file(x.a.join(format!(
        "hub/models--test--tiny/snapshots/{REVISION}/model.safetensors.index.json"
    )))
    .unwrap();
    refusal(&x, &[], 1, "model.safetensors.index.json");
    x.end();
}

#[test]
#[ignore = "check-long: exercises usage errors and rewrites both sync records for missing configuration"]
fn bad_arguments_exit_2_long() {
    let mut x = hx();
    x.begin();
    refusal(&x, &["--ttl", "0"], 2, "--ttl must");
    refusal(&x, &["--replace", "--ttl", "0"], 2, "--ttl must");
    refusal(&x, &["--model-dir", "/elsewhere/tp2"], 2, "not under $HOME");
    let toml = fs::read_to_string(x.e.config_path()).unwrap();
    for (key, what) in [
        ("hf_snapshot", "hf_snapshot"),
        ("engram_dir", "engram_dir"),
        ("fill =", "[ports] fill"),
    ] {
        fs::write(x.e.config_path(), toml.replace(key, &format!("#{key}"))).unwrap();
        x.e.write_record();
        x.e.write_record_in(&x.a);
        refusal(&x, &[], 2, &format!("leo.toml has no {what}"));
    }
    x.end();
}

#[test]
#[ignore = "check-long: plans mismatched file shards on both hosts"]
fn refuses_a_bad_pair_before_any_holder_long() {
    let mut x = hx();
    write_models(&x.e.t, "1");
    write_models(&x.a, "1");
    x.begin();
    for why in ["host-a's manifest says rank 1", "layout_sha256 differs"] {
        let mut h = Hold::start(&x, &["--model-dir", "~/models/tp2-dspark"]);
        assert_eq!(h.wait(), Some(1), "{}", h.stderr());
        h.released("failure", 1);
        assert!(h.stderr().contains(why), "{}", h.stderr());
        assert!(!lease_hold_started(&x));
        assert!(!run_dir(&h).unwrap().join("holder-lo.jsonl").exists());
        assert_eq!((ad_a(&x), ad_b(&x)), (None, None));
        write_st(
            &x.a.join("models/tp2-dspark").join(DSPARK.0),
            "0",
            &[("f.weight", "BF16", &[4, 5], 40)],
        );
    }
    x.end();
}

#[test]
#[ignore = "check-long: kills or unblocks a fill queued behind a shared timed lock"]
fn queued_fill_obeys_signals_and_releases_admission_locks_long() {
    let mut x = hx();
    x.begin();
    let adm = x.adm();
    let timed = LeaseFd::try_lock(adm.roots().timed_lock(), Mode::Shared)
        .unwrap()
        .unwrap();
    let queued = || !adm.queue_snapshot().unwrap().is_empty();
    let mut h = Hold::start(&x, &["--timeout", "60"]);
    eventually("a queued fill", queued);
    assert!(!lease_hold_started(&x));
    signal(&h.child, libc::SIGTERM);
    assert_eq!(h.wait(), Some(143), "{}", h.stderr());
    assert!(!queued());
    let mut h = Hold::start(&x, &["--timeout", "60"]);
    eventually("a second queued fill", queued);
    assert!(!lease_hold_started(&x));
    drop(timed);
    h.ready();
    assert!(is_free(adm.roots().timed_lock()));
    assert!(is_free(adm.roots().gpu_lock(1).unwrap()));
    assert!(is_free(
        Layout::new(x.a_state()).anchor_roots(0).unwrap().gpu_lock()
    ));
    let o = run(ctl(&x, &["request-release", "30"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(h.wait(), Some(0), "{}", h.stderr());
    x.end();
}

#[test]
#[ignore = "check-long: forces the HF sender to fail binding the configured port"]
fn occupied_sender_port_releases_cleanly_long() {
    let mut x = hx();
    x.begin();
    let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut c = ctl(&x, &["--json", "hold", "--ttl", "5"]);
    c.env("LEO_FILL_ADDR", taken.local_addr().unwrap().to_string());
    let o = run(c);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    let events = events_of(&o.stdout);
    assert_eq!(events.len(), 1, "{events:?}");
    assert_eq!(events[0]["event"], "released");
    assert_eq!(events[0]["reason"], "failure");
    assert!(
        text(&o).contains("before its sender listened"),
        "{}",
        text(&o)
    );
    let rd = Path::new(events[0]["run_dir"].as_str().unwrap());
    let err = fs::read_to_string(rd.join("holder-hi.err")).unwrap();
    assert!(err.contains("bind"), "{err}");
    assert!(!rd.join("holder-lo.jsonl").exists());
    assert_eq!((ad_a(&x), ad_b(&x)), (None, None));
    assert!(lease_holds_gone(&x));
    x.end();
}

#[test]
#[ignore = "check-long: faults the remote part after claim and immediately after listening"]
fn remote_fill_failures_release_cleanly_long() {
    // Send a bad manifest to the claimed part; or interpose on its events, withholding
    // listening until the real sender has died so the receiver cannot win the race.
    for (script, why) in [
        (
            r#"set -- "$1" "$2" "$3" "$4" "$HOME/no-manifest" "${@:6}"
exec "$LEO_TEST_EXE" "$@""#,
            "no-manifest",
        ),
        (
            r#"f="$HOME/events"
mkfifo "$f" || exit 1
exec 3<&0
"$LEO_TEST_EXE" "$@" <&3 > "$f" & pid=$!
while read -r line; do
  case "$line" in
    *listening*) kill -9 "$pid"; wait "$pid"; echo "$line"; echo 'sender died' >&2; exit 1;;
  esac
  echo "$line"
done < "$f"
wait "$pid""#,
            "sender died",
        ),
    ] {
        let mut x = hx();
        let fake = FAKE_RANK.replace(
            "case \"$1\" in lease-anchor",
            &format!("if [ \"$1\" = lease-hold ]; then\n{script}\nfi\ncase \"$1\" in lease-anchor"),
        );
        fs::write(x.e.bin("leo"), fake).unwrap();
        x.e.write_record();
        x.e.write_record_in(&x.a);
        x.begin();
        let mut h = Hold::start(&x, &["--ttl", "20"]);
        assert_eq!(h.wait(), Some(1), "{}", h.stderr());
        h.released("failure", 1);
        let rd = run_dir(&h).unwrap();
        let err = fs::read_to_string(rd.join("holder-hi.err")).unwrap();
        assert!(err.contains(why), "{err}");
        assert!(
            h.stderr().contains("host-a's holder exited 1")
                || h.stderr().contains("host-b's part ended 1"),
            "{}",
            h.stderr()
        );
        assert!(lease_holds_gone(&x));
        assert_eq!((ad_a(&x), ad_b(&x)), (None, None));
        x.end();
    }
}

#[test]
#[ignore = "check-long: a fill waits out a nonzero timeout behind an active acquire"]
fn waiting_fill_names_the_blocking_lease_long() {
    let mut x = hx();
    x.begin();
    let go = x.e.t.join("go-wait");
    let plain = spawn(x.acquire(
        &["--hosts", "host-b", "--purpose", "a blocked session"],
        &["/bin/sh", "-c", &wait_for(&go)],
    ));
    eventually("the plain lease", || {
        x.status()["leases"]
            .as_array()
            .is_some_and(|l| l.iter().any(|l| l["live"] == true))
    });
    let start = Instant::now();
    refusal(
        &x,
        &["--timeout", "1"],
        75,
        &format!("a blocked session (pid {})", plain.id()),
    );
    assert!(start.elapsed() >= Duration::from_secs(1));
    fs::write(go, "").unwrap();
    assert_eq!(finish(plain).status.code(), Some(0));
    x.end();
}
#[test]
fn hold_with_zero_timeout_names_the_blocking_lease() {
    let mut x = hx();
    x.begin();
    // a fill queued behind a lease that holds the timed lock: --timeout 0 refuses at once, naming its owner
    let go = x.e.t.join("go-plain");
    let plain = spawn(x.acquire(
        &["--hosts", "host-b", "--purpose", "a plain session"],
        &["/bin/sh", "-c", &wait_for(&go)],
    ));
    eventually("the plain lease", || {
        x.status()["leases"]
            .as_array()
            .is_some_and(|l| l.iter().any(|l| l["live"] == true))
    });
    let o = run(ctl(&x, &["hold", "--ttl", "60"]));
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(text(&o).contains("a plain session"), "{}", text(&o));
    fs::write(&go, "").unwrap();
    assert_eq!(finish(plain).status.code(), Some(0));
    assert_eq!((ad_a(&x), ad_b(&x)), (None, None));
    x.end();
}

#[test]
#[ignore = "check-long: runs the two-host holder lifecycle and attach proofs across subprocesses"]
fn no_flag_capability_or_copied_lease_makes_a_holder_or_an_attach_long() {
    let mut x = hx();
    x.begin();
    // lease-hold on host-a: no capability, a foreign host's, one with no offer: nothing held
    let cap = |host: u32| {
        serde_json::json!({"lease": "1".repeat(32), "epoch": "2".repeat(32), "host": host, "token": "3".repeat(64)})
            .to_string()
            + "\n"
    };
    for (input, why) in [
        ("garbage\n".to_string(), "no capability"),
        (cap(1), "for host 1"),
        (cap(0), "the claim failed"),
    ] {
        let mut c = x.on_a(&[
            "lease-hold",
            "--host",
            "0",
            "--manifest",
            "/nonexistent",
            "--ttl",
            "5",
        ]);
        c.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = c.spawn().unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let o = finish(child);
        assert_eq!(o.status.code(), Some(75), "{why}: {}", text(&o));
        assert!(text(&o).contains(why), "{why}: {}", text(&o));
    }
    assert_eq!(ad_a(&x), None);
    // a copied LEO_LEASE of a live attach (no descriptors): the launch refuses
    let mut h = Hold::start(&x, &[]);
    let g = h.ready();
    let go = x.e.t.join("go");
    let mut attach = ctl(&x, &[]);
    attach.args([
        "acquire",
        "--timeout",
        "30",
        "--duration",
        "120",
        "--shm",
        "attach",
        "--",
        "/bin/sh",
        "-c",
        &wait_for(&go),
    ]);
    let attach = spawn(attach);
    let mut id = None;
    eventually("the attach lease", || {
        id = x.status()["leases"].as_array().and_then(|l| {
            l.iter()
                .find(|l| l["live"] == true && l["generation"] == g.as_str())
                .and_then(|l| l["grant"].as_str().map(String::from))
        });
        id.is_some()
    });
    let mut c = ctl(&x, &["run", "--", "verify"]);
    c.env("LEO_LEASE", id.unwrap());
    let o = run(c);
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    fs::write(&go, "").unwrap();
    assert_eq!(finish(attach).status.code(), Some(0));
    let o = run(ctl(&x, &["request-release", "30"]));
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(h.wait(), Some(0), "{}", h.stderr());
    x.end();
}
