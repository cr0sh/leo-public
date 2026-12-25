//! A scratch lease epoch and child processes, for the tests that run a scoped holder (`leo_shm::scoped`) themselves.
//! leo-weights' and leo's tests include this file by path.
//!
//! A child is the test binary re-run as its test `child` with a JSON spec in its environment ([`spec`], a no-op
//! without one). The holder of a child writes its events on standard output, and SIGTERM is its `stop()`, as in `leo
//! lease-hold`.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use leo_lock::{
    Admission, AdmissionError, AdmissionRoots, BeginParams, BootId, Epoch, Grant, HostSet, LeaseFd,
    Mode, Roots, Scope, SegmentRequest, SegmentRoots, Shm, Timed,
};
use leo_shm::scoped::{ScopedHold, Source, hold_part};
use serde_json::{Value, json};

const LIMIT: Duration = Duration::from_secs(20);
const BOOT: &str = "11111111-2222-3333-4444-555555555555";
/// A segment key, for a holder whose clients check none.
pub const KEY: &str = "5e6d000000000000000000000000000000000000000000000000000000000001";
const SPEC: &str = "LEO_TEST_CHILD";

/// A temporary directory for a [`Scratch`], whose epoch leaves immutable entries in it.
pub struct TempDir(tempfile::TempDir);

impl TempDir {
    pub fn path(&self) -> &Path {
        self.0.path()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = Command::new("chflags")
            .args(["-R", "nouchg"])
            .arg(self.path())
            .status();
    }
}

/// A directory under /tmp, so the segment's socket paths fit.
pub fn tempdir() -> TempDir {
    let dir = tempfile::Builder::new()
        .prefix("leo-scoped-")
        .tempdir_in("/tmp");
    TempDir(dir.unwrap())
}

/// A lease epoch over one host, all of it under one directory.
pub struct Scratch {
    pub adm: Admission,
}

impl Scratch {
    /// Commits a new epoch under `root`.
    pub fn begin(root: &Path) -> Scratch {
        for d in ["journal", "private", "state", "admission"] {
            fs::create_dir(root.join(d)).unwrap();
        }
        let s = Scratch::open(root);
        let topology = s.adm.roots().topology(vec![]).unwrap();
        s.adm
            .epoch()
            .lock()
            .unwrap()
            .begin_managed(
                BeginParams {
                    id: format!("{:032x}", 1),
                    since: "2026-12-13T00:00:00Z".into(),
                },
                &topology,
            )
            .unwrap();
        s
    }

    /// The epoch committed under `root`, by this process or its parent.
    pub fn open(root: &Path) -> Scratch {
        let state = root.join("state");
        let epoch = Roots::new(
            &root.join("journal"),
            &root.join("private"),
            &state.join("lock"),
            &state.join("dfly2-lock"),
        )
        .unwrap();
        let roots = AdmissionRoots::new(
            &epoch,
            &root.join("admission"),
            &state.join("timed.lock"),
            &[state.join("gpu0.lock")],
            0,
        )
        .unwrap();
        Scratch {
            adm: Admission::new(Epoch::new(epoch, BootId::parse(BOOT).unwrap()), roots),
        }
    }

    pub fn segment(&self) -> SegmentRoots {
        self.adm.roots().segment(0).unwrap()
    }

    /// Admits a fill of `key`, waiting at most `within`. The scratch epoch is not nested in a lease this process may
    /// run under (a check's grant passes its LEO_LEASE to its test processes), so it is admitted as not nested; the
    /// nested refusal itself is leo-lock's tests.
    pub fn fill(&self, key: &str, within: Duration) -> Result<Grant, AdmissionError> {
        self.adm.admit_segment_hooked(
            Scope {
                hosts: HostSet::new(1).unwrap(),
                timed: Timed::Exclusive,
                shm: Shm::Fill,
            },
            &SegmentRequest::Fill { key: key.into() },
            Instant::now() + within,
            || false,
            false,
            |_| ControlFlow::Continue(()),
        )
    }
}

/// The shared users lock of the segment under `roots`, which an attach grant gives a rank.
pub fn users(roots: &SegmentRoots) -> LeaseFd {
    let deadline = Instant::now() + LIMIT;
    loop {
        if let Some(l) = LeaseFd::try_lock(&roots.users_lock(), Mode::Shared).unwrap() {
            return l;
        }
        assert!(Instant::now() < deadline, "no users lock");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// A child process, killed (SIGKILL) and reaped when dropped, with its stdout lines.
pub struct Proc {
    pub child: Child,
    lines: Receiver<String>,
}

impl Proc {
    pub fn spawn(cmd: &mut Command) -> Proc {
        let mut child = cmd
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let out = child.stdout.take().unwrap();
        let (tx, lines) = channel();
        std::thread::spawn(move || {
            for l in BufReader::new(out).lines().map_while(Result::ok) {
                let _ = tx.send(l);
            }
        });
        Proc { child, lines }
    }

    /// This test binary's test `child` with `spec`; an empty config, so it exports no observability data.
    pub fn child(spec: &Value) -> Proc {
        Proc::spawn(
            Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "child", "--nocapture", "--test-threads=1"])
                .env("LEO_CONFIG", "/dev/null")
                .env(SPEC, spec.to_string()),
        )
    }

    /// A holder of `manifest`'s segment in the scratch epoch under `root` ([`hold`]); `set` overrides its spec's
    /// fields.
    pub fn hold(root: &Path, manifest: &Path, set: Value) -> Proc {
        let mut spec = json!({
            "mode": "hold", "root": root, "manifest": manifest, "key": KEY, "ttl": "600",
            "min_free_gb": 0.0, "fill_floor_gb": 0.0, "hf": null, "from": null,
        });
        for (k, v) in set.as_object().unwrap() {
            assert!(spec.get(k).is_some(), "no field {k}");
            spec[k] = v.clone();
        }
        Proc::child(&spec)
    }

    /// The next stdout line that is JSON with `event` == `ev`, within `timeout`; else panics with the lines skipped
    /// and the process's stderr (after killing it).
    pub fn event(&mut self, ev: &str, timeout: Duration) -> Value {
        let end = Instant::now() + timeout;
        let mut skipped = Vec::new();
        loop {
            let left = end.saturating_duration_since(Instant::now());
            let l = match self.lines.recv_timeout(left) {
                Ok(l) => l,
                Err(e) => {
                    let _ = self.child.kill();
                    let (_, err) = self.wait(Duration::from_secs(5));
                    panic!(
                        "no {ev:?} event within {timeout:?}: {e}; stdout: {}; stderr: {err}",
                        skipped.join("\n")
                    )
                }
            };
            if let Ok(v) = serde_json::from_str::<Value>(&l)
                && v["event"] == ev
            {
                return v;
            }
            skipped.push(l);
        }
    }

    /// Exit code and stderr, within `timeout`.
    pub fn wait(&mut self, timeout: Duration) -> (i32, String) {
        let end = Instant::now() + timeout;
        loop {
            if let Some(st) = self.child.try_wait().unwrap() {
                let mut err = String::new();
                self.child
                    .stderr
                    .as_mut()
                    .unwrap()
                    .read_to_string(&mut err)
                    .unwrap();
                return (st.code().unwrap_or(-1), err);
            }
            assert!(
                Instant::now() < end,
                "pid {} still running after {timeout:?}",
                self.child.id()
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Sends SIGTERM.
    pub fn term(&self) {
        // SAFETY: kill(2) of our own child, not reaped yet.
        assert_eq!(
            unsafe { libc::kill(self.child.id() as i32, libc::SIGTERM) },
            0
        );
    }
}

impl Drop for Proc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The spec of this process when it is a [`Proc::child`].
pub fn spec() -> Option<Value> {
    let spec = std::env::var(SPEC).ok()?;
    // libtest has printed "test child ... " without a newline: the events go on lines of their own
    println!();
    Some(serde_json::from_str(&spec).unwrap())
}

/// A path field of a spec.
pub fn path(spec: &Value, key: &str) -> PathBuf {
    spec[key].as_str().unwrap().into()
}

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_term(_: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

/// SIGTERM turns the returned `stop()` true.
pub fn stop_on_term() -> impl Fn() -> bool {
    // SAFETY: the handler only stores an atomic.
    unsafe {
        libc::signal(
            libc::SIGTERM,
            on_term as extern "C" fn(libc::c_int) as libc::sighandler_t,
        )
    };
    || STOP.load(Ordering::SeqCst)
}

/// The child half of [`Proc::hold`]: fills a new generation, holds it and exits with the holder's code.
pub fn hold(spec: &Value) -> ! {
    let stop = stop_on_term();
    let grant = Scratch::open(&path(spec, "root"))
        .fill(spec["key"].as_str().unwrap(), LIMIT)
        .unwrap();
    let part = grant.into_residents().unwrap().remove(0);
    let args = ScopedHold {
        manifest: path(spec, "manifest"),
        ttl: spec["ttl"].as_str().unwrap().parse().unwrap(),
        threads: 3,
        free_wait: 5.0,
        min_free_gb: spec["min_free_gb"].as_f64().unwrap(),
        fill_floor_gb: spec["fill_floor_gb"].as_f64().unwrap(),
        source: match (spec["hf"].as_str(), spec["from"].as_str()) {
            (Some(snap), _) => Source::Hf(snap.into()),
            (_, Some(addr)) => Source::Net(addr.into()),
            _ => Source::Files,
        },
        events: None,
    };
    std::process::exit(hold_part(part, &args, &stop))
}
