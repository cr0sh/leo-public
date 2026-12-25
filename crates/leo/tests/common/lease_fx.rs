//! The fixture of the lease end-to-end tests (`tests/lease*.rs`): the harness of `tests/common`, host-a's home, the
//! fake ssh's pid records and host-b's lease layout ([`Lx`]), and the bounded command helpers. A test begins its
//! epoch through the library (`Lx::begin`, `begin_hooked`) after asking host-a's anchor for its identity over the
//! fake ssh, as a front end would. Included with `#[path = "common/lease_fx.rs"] mod lease_fx;`.

#![allow(dead_code)]

use crate::common::*;
use std::fs;
use std::io::Read;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

use leo_lock::{
    Admission, AnchorLink, BeginParams, EndError, Layout, LeaseFd, Mode, PipeStream, Status,
    begin_managed_hooked, end_epoch, random_id,
};

/// The longest any single command of these tests may take.
pub const LIMIT: Duration = Duration::from_secs(90);

/// Every command the gate covers: refused (75, nothing changed) while the epoch is in any state but committed.
pub const GATED: [&[&str]; 6] = [
    &["hold"],
    &["serve"],
    &["sync"],
    &["request-release", "1"],
    &["segment"],
    &["stop", "--service"],
];

/// A fixture: the harness, host-a's home, the fake ssh's pid records, and host-b's lease layout.
pub struct Lx {
    pub e: Env,
    pub a: PathBuf,
    pub pids: PathBuf,
    pub layout: Layout,
    pub begun: bool,
}

impl Drop for Lx {
    fn drop(&mut self) {
        // after a failure, the processes this test's commands started and recorded, each checked by its command line
        // (a pid may have been reused since): fake ssh sessions (they name this root) and detached descendants
        if std::thread::panicking() {
            let t = self.e.t.display().to_string();
            for e in fs::read_dir(&self.pids).into_iter().flatten().flatten() {
                if let Some(p) = e.file_name().to_str().and_then(|n| n.parse().ok()) {
                    kill_if(p, &t);
                }
            }
            for (state, rank) in [(self.e.state(), 1), (self.a_state(), 0)] {
                for p in detached_pids(&state, rank) {
                    kill_if(p, "setpgrp");
                }
            }
        }
        if self.begun {
            let _ = self.end_within(Duration::from_secs(2));
        }
        // a failed test may leave immutable guards: clear them so the scratch dir can go
        let _ = Command::new("chflags")
            .args(["-R", "nouchg"])
            .arg(&self.e.t)
            .stderr(Stdio::null())
            .status();
    }
}

/// SIGKILL to `pid` when its command line contains `marker` (it is still the process this test started).
pub fn kill_if(pid: i32, marker: &str) {
    let o = Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "command="])
        .output();
    if o.is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains(marker)) {
        // SAFETY: SIGKILL to a process this test started, checked by its command line just now.
        unsafe { libc::kill(pid, libc::SIGKILL) };
    }
}

/// The pids in the `rank<rank>/detached.pid` files of the run dirs under `state` (the fake rank's `detach` mode).
pub fn detached_pids(state: &Path, rank: usize) -> Vec<i32> {
    let mut v = Vec::new();
    for run in fs::read_dir(state.join("runs"))
        .into_iter()
        .flatten()
        .flatten()
    {
        if let Ok(t) = fs::read_to_string(run.path().join(format!("rank{rank}/detached.pid")))
            && let Ok(p) = t.trim().parse()
        {
            v.push(p);
        }
    }
    v
}

/// Whether rank `rank`'s log in a run dir under `state` says its `verify` passed.
pub fn rank_verified(state: &Path, rank: usize) -> bool {
    fs::read_dir(state.join("runs"))
        .into_iter()
        .flatten()
        .flatten()
        .any(|r| {
            fs::read_to_string(r.path().join(format!("rank{rank}/log")))
                .is_ok_and(|l| l.contains("verify exit 0"))
        })
}

impl Lx {
    pub fn new() -> Lx {
        let e = Env::new_short("192.0.2.1", 1);
        let a = e.t.join("a");
        fs::create_dir_all(a.join(".local/state/leo")).unwrap();
        e.write_record_in(&a);
        let pids = e.t.join("ssh-pids");
        fs::create_dir(&pids).unwrap();
        let layout = Layout::new(e.state());
        Lx {
            e,
            a,
            pids,
            layout,
            begun: false,
        }
    }

    /// Forgets the fake ssh's session records (before a test looks one up by its command).
    pub fn clear_pids(&self) {
        for e in fs::read_dir(&self.pids).unwrap() {
            fs::remove_file(e.unwrap().path()).unwrap();
        }
    }

    pub fn a_state(&self) -> PathBuf {
        self.a.join(".local/state/leo")
    }

    /// `leo <args>` (the real executable) as host-a runs it with no lease: its home, rank 0, no `LEO_LEASE`, no
    /// markers, as a direct invocation there (not through `lease-exec`).
    pub fn on_a(&self, args: &[&str]) -> Command {
        self.leo_on(&self.a, 0, args)
    }

    /// The real `leo <args>` in `home` as rank `rank`, with this fixture's environment and no lease.
    pub fn leo_on(&self, home: &Path, rank: usize, args: &[&str]) -> Command {
        let mut r = self.plain(LEO);
        r.args(args)
            .env("HOME", home)
            .env("MLX_RANK", rank.to_string())
            .env("LEO_CONFIG", self.e.config_path())
            .current_dir(home);
        r
    }

    /// `program` with this fixture's environment (host-b's home), no lease and no lock markers.
    pub fn plain(&self, program: impl AsRef<std::ffi::OsStr>) -> Command {
        let mut c = self.cmd(&[]);
        let envs: Vec<_> = c
            .get_envs()
            .map(|(k, v)| (k.to_owned(), v.map(|v| v.to_owned())))
            .collect();
        c.stdin(Stdio::null());
        let mut r = Command::new(program);
        for (k, v) in envs {
            match v {
                Some(v) => r.env(k, v),
                None => r.env_remove(k),
            };
        }
        r.env_remove("LEO_LEASE")
            .env_remove("LEO_TIMED_LOCK")
            .env_remove("LEO_GPU_LOCK")
            .current_dir(&self.e.t);
        r
    }

    /// `leoctl <args>` on host-b; host-a through the fake ssh.
    pub fn cmd(&self, args: &[&str]) -> Command {
        let mut c = self.e.cmd(args);
        c.env("FAKE_REMOTE_HOME", &self.a)
            .env("FAKE_SSH_PIDS", &self.pids);
        c
    }

    /// `leoctl acquire --timeout 30 --duration 120 <flags> -- <cmd>`.
    pub fn acquire(&self, flags: &[&str], cmd: &[&str]) -> Command {
        let mut a = vec!["acquire", "--timeout", "30", "--duration", "120"];
        a.extend(flags);
        a.push("--");
        a.extend(cmd);
        self.cmd(&a)
    }

    /// `leoctl run -- <args>` under a default acquire.
    pub fn launch(&self, args: &[&str]) -> Command {
        let mut v = vec![leoctl(), "run", "--"];
        v.extend(args);
        self.acquire(&[], &v)
    }

    /// Host-a's anchor, started over the fake ssh as `leoctl acquire` starts it, and the link to it.
    pub fn anchor(&self) -> (AnchorLink, Child) {
        let mut c = self.cmd(&[]);
        let remote = format!(
            "exec '{}' lease-anchor --host 0",
            self.e.bin("leo").display()
        );
        let mut ssh = Command::new(self.e.t.join("fakebin/ssh"));
        ssh.args(["-o", "BatchMode=yes", "host-a", &remote]);
        for (k, v) in c.get_envs() {
            match v {
                Some(v) => ssh.env(k, v),
                None => ssh.env_remove(k),
            };
        }
        ssh.current_dir(&self.e.t).stderr(Stdio::null());
        c.stdin(Stdio::null());
        let (stream, child) = PipeStream::spawn(&mut ssh).unwrap();
        (AnchorLink::new(0, Box::new(stream)), child)
    }

    pub fn adm(&self) -> Admission {
        self.layout.admission(2, 1).unwrap()
    }

    /// Makes the epoch's directories and begins a managed epoch through the library, with host-a's measured anchor.
    pub fn begin(&mut self) {
        self.begin_hooked(|_| std::ops::ControlFlow::Continue(()))
            .unwrap();
        self.begun = true;
    }

    pub fn begin_hooked(
        &mut self,
        hook: impl FnMut(&str) -> std::ops::ControlFlow<()>,
    ) -> Result<String, leo_lock::EpochError> {
        self.begin_as(None, None, hook)
    }

    /// [`Lx::begin_hooked`] as an earlier boot did it: `lock_boot` the lock host's boot session then (else this
    /// one), `a_boot` the boot session host-a's identity is recorded in (else the one it measured). A test simulates
    /// a reboot of the lock host or of host-a since begin with them; nothing else differs.
    pub fn begin_as(
        &mut self,
        lock_boot: Option<&str>,
        a_boot: Option<&str>,
        hook: impl FnMut(&str) -> std::ops::ControlFlow<()>,
    ) -> Result<String, leo_lock::EpochError> {
        // host-a's lease directory (its witness of the epoch) first: the anchor's identity needs it, and the
        // journal commits only after it stands
        for d in [
            self.layout.journal_dir(),
            self.layout.private_dir(),
            self.layout.admission_dir(),
            self.a_state().join("lease"),
        ] {
            fs::DirBuilder::new()
                .mode(0o700)
                .recursive(true)
                .create(d)
                .unwrap();
        }
        let (mut link, mut child) = self.anchor();
        let mut id = link.identify().unwrap();
        drop(link);
        child.wait().unwrap();
        if let Some(boot) = a_boot {
            let mut v = serde_json::to_value(&id).unwrap();
            v["boot"] = boot.into();
            id = serde_json::from_value(v).unwrap();
        }
        let adm = match lock_boot {
            None => self.adm(),
            Some(boot) => Admission::new(
                leo_lock::Epoch::new(
                    self.layout.roots().unwrap(),
                    leo_lock::BootId::parse(boot).unwrap(),
                ),
                self.adm().roots().clone(),
            ),
        };
        let topology = adm.roots().topology(vec![id]).unwrap();
        let r = {
            let mut locked = adm.epoch().lock().unwrap();
            begin_managed_hooked(
                &mut locked,
                BeginParams {
                    id: random_id().unwrap(),
                    since: "2026-12-14T00:00:00Z".into(),
                },
                &topology,
                hook,
            )
        };
        self.journal_settles();
        r
    }

    /// Waits until no copy of the journal lock (a concurrent fork of another test may hold one until its exec)
    /// holds it exclusively.
    pub fn journal_settles(&self) {
        let p = self.layout.journal_dir().join("journal.lock");
        eventually("the journal lock", || {
            LeaseFd::try_lock(&p, Mode::Shared).unwrap().is_some()
        });
    }

    /// Ends the epoch with a fresh fence on host-a, waiting at most `wait`; only once that end succeeded (host-a
    /// fenced) is host-a's witness, its lease directory, removed, as the end of an epoch must do.
    pub fn end_within(&mut self, wait: Duration) -> Result<(), EndError> {
        let (link, mut child) = self.anchor();
        let r = end_epoch(&self.adm(), Instant::now() + wait, || false, vec![link]);
        let _ = child.wait();
        if r.is_ok() {
            self.begun = false;
            fs::remove_dir_all(self.a_state().join("lease")).unwrap();
        }
        r.map(|_| ())
    }

    pub fn end(&mut self) {
        self.end_within(Duration::from_secs(20)).unwrap();
        assert_eq!(self.layout.status().status, Status::NoEpoch);
    }

    pub fn status(&self) -> serde_json::Value {
        let o = run(self.cmd(&["--json", "status"]));
        assert_eq!(o.status.code(), Some(0), "{}", text(&o));
        events_of(&o.stdout).remove(0)
    }

    /// The JSON `lease` event that a rank's `verify` mode wrote to its log in the run dir under `state`.
    pub fn verified(&self, state: &Path, rank: usize) -> serde_json::Value {
        let runs: Vec<PathBuf> = fs::read_dir(state.join("runs"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(runs.len(), 1, "{runs:?}");
        let log = fs::read_to_string(runs[0].join(format!("rank{rank}/log"))).unwrap();
        let line = log
            .lines()
            .find(|l| l.contains("\"event\":\"lease\""))
            .unwrap_or_else(|| panic!("no lease event in rank {rank}'s log:\n{log}"));
        assert!(log.contains("verify exit 0"), "{log}");
        serde_json::from_str(line).unwrap()
    }

    /// The pid the fake ssh recorded for the session whose remote command contains `what`.
    pub fn ssh_pid(&self, what: &str) -> i32 {
        let mut found = Vec::new();
        for e in fs::read_dir(&self.pids).unwrap() {
            let e = e.unwrap();
            if fs::read_to_string(e.path()).unwrap().contains(what) {
                found.push(e.file_name().to_str().unwrap().parse::<i32>().unwrap());
            }
        }
        assert_eq!(found.len(), 1, "sessions with {what}: {found:?}");
        found[0]
    }

    /// The state dirs' file trees (names only): what a refused command must leave as it was.
    pub fn trees(&self) -> Vec<PathBuf> {
        let mut v = Vec::new();
        for root in [self.e.state(), self.a_state()] {
            let mut todo = vec![root];
            while let Some(p) = todo.pop() {
                if let Ok(rd) = fs::read_dir(&p) {
                    todo.extend(rd.map(|e| e.unwrap().path()));
                }
                v.push(p);
            }
        }
        v.sort();
        v
    }

    /// Every command in [`GATED`] (the states in which nothing is scoped) exits 75 and changes nothing.
    pub fn refuses_gated(&self) {
        for args in GATED {
            let before = self.trees();
            let o = run(self.cmd(args));
            assert_eq!(o.status.code(), Some(75), "{args:?}: {}", text(&o));
            assert!(text(&o).contains("refused"), "{args:?}: {}", text(&o));
            assert_eq!(self.trees(), before, "{args:?} changed the state");
        }
    }
}

/// `c`'s output, within [`LIMIT`] (killed and failed past it).
pub fn run(mut c: Command) -> Output {
    let child = c
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    finish(child)
}

/// Waits for a child spawned with piped stdout and stderr, within [`LIMIT`].
pub fn finish(mut child: Child) -> Output {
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
        if t0.elapsed() > LIMIT {
            let _ = child.kill();
            panic!("still running after {LIMIT:?}");
        }
        sleep(Duration::from_millis(20));
    };
    Output {
        status,
        stdout: o.join().unwrap(),
        stderr: e.join().unwrap(),
    }
}

pub fn spawn(mut c: Command) -> Child {
    c.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap()
}

/// Polls `cond` until it holds, within [`LIMIT`].
pub fn eventually(what: &str, mut cond: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while !cond() {
        assert!(t0.elapsed() < LIMIT, "timed out waiting for {what}");
        sleep(Duration::from_millis(20));
    }
}

pub fn is_free(p: &Path) -> bool {
    LeaseFd::try_lock(p, Mode::Exclusive).unwrap().is_some()
}

pub fn signal(c: &Child, sig: libc::c_int) {
    // SAFETY: a signal to a child this test spawned and has not reaped.
    unsafe { libc::kill(c.id() as i32, sig) };
}

pub fn write_script(p: &Path, body: &str) {
    fs::write(p, body).unwrap();
    fs::set_permissions(p, fs::Permissions::from_mode(0o755)).unwrap();
}

/// A shell command that waits (bounded) for the file `go`: a command under acquire that stays until the test says.
pub fn wait_for(go: &Path) -> String {
    format!(
        "i=0; until [ -e '{}' ]; do sleep 0.05; i=$((i+1)); [ $i -lt 1200 ] || exit 9; done",
        go.display()
    )
}

/// The model dir's basename of [`hf_lx`].
pub const HF_MD: &str = "flash-1017";

/// The HF fixture's files: (name, dtype, shape) per file; `attn.attn_sink` is sliced across the ranks.
type HfSpec = (&'static str, &'static str, &'static [u64]);
const HF_FILES: [(&str, &[HfSpec]); 2] = [
    (
        "model-00001-of-00002.safetensors",
        &[
            ("norm.gamma", "F32", &[1000]),
            ("layers.0.big.gamma", "BF16", &[4000]),
        ],
    ),
    (
        "model-00002-of-00002.safetensors",
        &[
            ("layers.0.attn.attn_sink", "F32", &[8]),
            ("mtp.0.norm.gamma", "BF16", &[16]),
        ],
    ),
];

fn hf_nbytes(dt: &str, shape: &[u64]) -> usize {
    shape.iter().product::<u64>() as usize * if dt == "F32" { 4 } else { 2 }
}

/// A fixture whose hold fills from a tiny HF snapshot (a few KB, host-a converts its rank and serves host-b's from an
/// in-process sender on loopback): leo.toml's model dir, snapshot, Engram dir and fill port, both homes' metadata dirs,
/// host-a's snapshot, the layout file and both sync records rewritten for the new config. `http` is `[ports] http`.
pub fn hf_lx(http: u16) -> Lx {
    use leo_shm::hf::fixture::{FxTensor, REVISION, write_snapshot};
    let x = Lx::new();
    let toml = leo_toml("192.0.2.1", http)
        .replace(
            "model_dir = \"~/m\"\n",
            &format!(
                "model_dir = \"~/models/{HF_MD}\"\nhf_snapshot = \"~/hub/models--test--tiny/snapshots/{REVISION}\"\n\
                 engram_dir = \"~/models/engram\"\n"
            ),
        )
        .replace("jaccl = 18082\n", "jaccl = 18082\nfill = 18083\n");
    fs::write(x.e.config_path(), toml).unwrap();
    for home in [&x.e.t, &x.a] {
        let md = home.join("models").join(HF_MD);
        fs::create_dir_all(home.join("models/engram")).unwrap();
        fs::create_dir_all(&md).unwrap();
        fs::write(md.join("config.json"), "{}").unwrap();
        leo_shm::hf::Provenance {
            repo: "test/tiny".into(),
            revision: REVISION.into(),
            conversion: leo_shm::hf::CONVERSION_VERSION,
            files: [(
                "model-00001-of-00002.safetensors".to_string(),
                "0".repeat(64),
            )]
            .into(),
        }
        .write_meta(&md)
        .unwrap();
    }
    let bytes = |seed: u64, n: usize| -> Vec<u8> {
        (0..n as u64)
            .map(|i| (i.wrapping_mul(31).wrapping_add(seed * 7) % 251) as u8)
            .collect()
    };
    let mut k = 0u64;
    let files: Vec<(&str, Vec<FxTensor>)> = HF_FILES
        .iter()
        .map(|(f, ts)| {
            (
                *f,
                ts.iter()
                    .map(|(n, dt, s)| {
                        k += 1;
                        FxTensor::new(n, dt, s, bytes(k, hf_nbytes(dt, s)))
                    })
                    .collect(),
            )
        })
        .collect();
    write_snapshot(
        &x.a.join("hub"),
        "test/tiny",
        &serde_json::json!({"model_type": "deepseek_v41"}),
        &files,
    )
    .unwrap();
    let mut lay = String::from("# scoped hold test layout\n");
    for (_, ts) in HF_FILES {
        for (name, dt, shape) in ts {
            let n = shape[0] / if name.ends_with("attn_sink") { 2 } else { 1 };
            lay += &format!(
                "language_model.{name}\t{dt}\t{n}\t{}\n",
                hf_nbytes(dt, &[n])
            );
        }
    }
    fs::write(x.e.t.join("layout.tsv"), lay).unwrap();
    x.e.write_record();
    x.e.write_record_in(&x.a);
    x
}

/// `leoctl <args>` of an [`hf_lx`] fixture, with the fill's test hooks.
pub fn ctl_hf(x: &Lx, args: &[&str]) -> Command {
    let mut c = x.cmd(args);
    c.env("LEO_HF_LAYOUT", x.e.t.join("layout.tsv"))
        .env("LEO_FILL_ADDR", "127.0.0.1:0")
        .env("FAKE_REAL_SHMD", "1");
    c
}

/// The generation host-b (the lock host) advertises, if any.
pub fn advert_b(x: &Lx) -> Option<String> {
    let roots = x.adm().roots().segment(1).unwrap();
    leo_lock::read_advert(&roots).unwrap().map(|a| a.generation)
}

/// The generation host-a advertises, if any.
pub fn advert_a(x: &Lx) -> Option<String> {
    let roots = Layout::new(x.a_state())
        .anchor_roots(0)
        .unwrap()
        .segment()
        .unwrap();
    leo_lock::read_advert(&roots).unwrap().map(|a| a.generation)
}
