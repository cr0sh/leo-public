//! `leoctl serve` and `leoctl stop --service` under a committed lease epoch (docs/leases.md section 13.7).
//!
//! Both forms of `serve` require a lease epoch:
//!
//! - **Exclusive** ([`serve_leased`]): `leoctl acquire --hosts all --shm attach -- leoctl serve`. The command runs
//!   under the lease; it verifies it ([`crate::lease::verify_launch`], plus `--shm attach`: exit 4 otherwise, naming
//!   `leoctl hold`) and launches the ranks without starting a hold: the attach lease is the proof that a
//!   segment is resident. `--no-preempt` and `--grace` are rejected (1).
//! - **Cooperative** ([`serve`], plain `leoctl serve`, outside any lease): a foreground supervisor on the lock host
//!   that keeps a server up. It admits `Scope { every host, timed none, shm attach }` for itself and holds the
//!   grant, runs the same launcher as its child (`leoctl --json serve --label L-n --forward-port P ...` under the
//!   grant: [`leo_lock::Grant::inherit_into`], the offer channel served every tick) and holds the front
//!   ([`crate::front`]) on `ports.http` for its whole life, spliced to the launch while it serves and 503 otherwise.
//!   It takes no timed lock.
//!
//! The supervisor records its state in `service.json` and `events.jsonl`: `starting`, `serving`, `draining`,
//! `preempted`, `restarting`, `stopping`, `stop_unverified`, `stopped` or `failed`. The `scoped` object in
//! `service.json` names the grant held now and the segment generation attached to.
//!
//! - **Admission.** It waits in the queue like any lease (one ticket, the fair order; a stop signal ends the wait
//!   within a second) and says why it waits (`reason`: the live leases' owners). Its owner file
//!   (`<state>/leases/<grant>.json`, `service` the preemptible flag) names it to a waiting `leoctl acquire`.
//! - **No segment.** The attach needs the lock host's advertised generation. With none it starts a detached
//!   `leoctl hold` (TTL from leo.toml's `[hold] serve_ttl_s`, `--timeout` bounding the fill's own
//!   admission), waits while that hold, or another fill (a live fill grant or ticket), is under way, and backs off
//!   after a hold that fails. A segment released or replaced under the service ends its ranks (they get the release);
//!   the supervisor then waits for the next generation or starts a hold, whoever started the old one.
//! - **Yield** (preemptible, the default). Every 200 ms it reads the admission queue
//!   ([`leo_lock::Admission::queue_snapshot`]). A live ticket whose scope does not fit with its own
//!   ([`leo_lock::Scope::compatible`]; every other scope, as it holds every host) or that cannot be read means a
//!   lease is waiting: the front goes 503 (`draining`), SIGUSR1 drains the launch (`--grace` seconds for accepted
//!   requests, then an error event), no rank is left on any host, and the grant is dropped (`preempted`). It then waits
//!   until no live ticket and no live grant conflicts with it, and queues again behind whoever asked. Its owner file's
//!   `service: true` makes a waiting acquire say `waiting for the preemptible service (pid, since) to yield`.
//! - **`--no-preempt`.** It never reads the queue and never yields: a waiting acquire says `waiting for non-preemptible
//!   service (pid N, since T)` (once at its start of waiting, every 30 s, and at its timeout, 75). Only
//!   `leoctl stop --service` ends it.
//! - **Crashes and backoff.** A first launch that ends before ready ends the service with the child's code;
//!   later ones are retried after the backoff, for ever. The grant is dropped only once no rank is left on any
//!   host (`stop_unverified` otherwise, retried every 10 s); a supervisor killed with SIGKILL closes the child's
//!   stdin, which stops the child (SIGTERM), and the grant ends with the last descendant that holds it.
//! - **Stop.** `leoctl stop --service` ([`stop_service`]: `service.json` and signals, no lock
//!   involved) or SIGINT/SIGTERM/SIGHUP in any state: waiting for a segment, for admission, serving, draining.
//!
//! Known behaviour: the grant holds every host's GPU lock, and on the lock host that is `<state>/gpu.lock`, the GPU
//! *test* lock, so GPU tests of other worktrees wait while the service holds its grant, and the service cannot yield
//! to them (they take no ticket).
//!
//! Test hook (environment): `LEO_SERVE_BACKOFF_S` overrides the backoff's base.

use crate::front::{self, Front};
use crate::launch::{
    self, Cluster, Config, EXIT_REFUSED, Res, Status, command_of, config_path, fail, launch_json,
    signal, stray_pids, unix_now, valid_label, wait_strays,
};
use crate::lease::{
    EXIT_TRANSITION, Offers, connect_anchors, layout, owner_files, reap, release_owner,
    sweep_owners, write_owner_as,
};
use crate::out;
use crate::quiet::Throttle;
use leo_lock::{
    Admission, AdmissionError, FD_OFFER, Grant, GrantInfo, HostSet, Layout, OFFER_ENV, QueueEntry,
    Scope, SegmentRequest, Shm, Timed,
};
use leo_paths::host::{
    install_signals, pid_alive, signal_pending, status_code, utc_iso, utc_stamp, write_atomic,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, sleep};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// How long the admission waits at most for the grant (a stop signal ends it earlier).
const FAR: Duration = Duration::from_secs(10 * 365 * 24 * 3600);
/// How often a waiting admission refreshes the reason it states.
const REASON_EVERY: Duration = Duration::from_secs(1);
/// The fill's own admission bound of the hold this supervisor starts (`leoctl hold --timeout`).
const HOLD_ADMISSION: u64 = 600;
/// What is said for a lease whose end nobody knows.
const DEFAULT_RETRY: Duration = Duration::from_secs(30);
const TICK: Duration = Duration::from_millis(200);
/// Beyond the grace, how long a drained child gets to end; then SIGTERM, then SIGKILL after [`TERM_WAIT`].
const DRAIN_EXTRA: Duration = Duration::from_secs(30);
const TERM_WAIT: Duration = Duration::from_secs(20);
/// A stop's SIGTERM to the child: its own TERM/5 s/KILL fits in this.
const STOP_WAIT: Duration = Duration::from_secs(30);
/// The wait after a launch that was ready ended, and the backoff's base (`LEO_SERVE_BACKOFF_S` overrides it).
const BACKOFF: Duration = Duration::from_secs(10);
/// The longest backoff.
const MAX_BACKOFF: Duration = Duration::from_secs(300);
/// Retry-After's estimate of a relaunch.
const RELAUNCH_ESTIMATE: Duration = Duration::from_secs(10);
/// How long `leoctl stop` waits for the supervisor.
const SUPERVISOR_STOP_WAIT: Duration = Duration::from_secs(60);
const TERMINAL: [&str; 2] = ["stopped", "failed"];

/// `service.json` in the state dir.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ServiceStatus {
    pub supervisor_pid: i32,
    pub label: String,
    pub argv: Vec<String>,
    pub preemptible: bool,
    pub grace_s: u64,
    pub endpoint: String,
    pub front_port: u16,
    pub state: String,
    pub since: String,
    pub launches: u32,
    pub preemptions: u32,
    /// The waiting leases that triggered the latest preemption.
    pub requesters: Vec<String>,
    /// When the service expects to serve again (Retry-After's estimate), if known.
    pub retry_at: Option<String>,
    /// Why the service is down and waiting (a segment, a lock user, a backoff), if it is; null while it serves or
    /// relaunches. Absent in a `service.json` of an older leoctl.
    #[serde(default)]
    pub reason: Option<String>,
    /// The service's own dir (`events.jsonl`).
    pub service_dir: String,
    /// The current (or latest) child launch's run dir.
    pub run_dir: Option<String>,
    pub updated_at: String,
    pub ended_at: Option<String>,
    pub exit_code: Option<i32>,
    /// Older service records lack the lease fields. Epoch preflight still checks their supervisor.
    #[serde(default)]
    pub scoped: ScopedLease,
}

/// What a service under a lease epoch holds: the grant of its attach lease (null while it waits for one) and the
/// segment generation it is attached to.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ScopedLease {
    pub grant: Option<String>,
    pub generation: Option<String>,
}

pub(crate) fn service_json() -> PathBuf {
    leo_paths::service_status()
}

/// Whether `command` (a process's `ps` command line) is a leoctl: started as `leoctl` (the alias, or the
/// supervisor's re-exec) or as the `leo ctl` form.
pub(crate) fn is_leoctl(command: &str) -> bool {
    if command.contains("leoctl") {
        return true;
    }
    let mut words = command.split_whitespace();
    let program = words.next().unwrap_or("");
    Path::new(program).file_name().is_some_and(|n| n == "leo") && words.next() == Some("ctl")
}

/// The supervisor's re-exec of this executable in serve mode. argv[0] is `leoctl` whatever `exe` is named (the
/// `leo` file, an alias, or a path macOS did not resolve), so the child dispatches as leoctl and shows as one.
fn reexec_command(exe: &Path) -> Command {
    let mut c = Command::new(exe);
    c.arg0("leoctl");
    c
}

impl ServiceStatus {
    pub(crate) fn read(path: &Path) -> Option<ServiceStatus> {
        serde_json::from_str(&fs::read_to_string(path).ok()?).ok()
    }

    /// Not in a terminal state, and its supervisor is alive and still a leoctl (against pid reuse).
    pub(crate) fn is_live(&self) -> bool {
        !TERMINAL.contains(&self.state.as_str())
            && running(self.supervisor_pid)
            && is_leoctl(&command_of(self.supervisor_pid))
    }
}

/// The live service, if any.
pub(crate) fn live() -> Option<ServiceStatus> {
    ServiceStatus::read(&service_json()).filter(ServiceStatus::is_live)
}

/// `leoctl status`'s line for a live service.
pub(crate) fn status_line() -> Option<String> {
    let s = live()?;
    Some(format!(
        "--- service: mode cooperative under a lease epoch (lease {}, generation {}); state {} since {}; \
         preemptible {}; endpoint {}; supervisor pid {}; launches {}; preemptions {}; run {}{}\n",
        s.scoped.grant.as_deref().unwrap_or("none yet"),
        s.scoped.generation.as_deref().unwrap_or("-"),
        s.state,
        s.since,
        if s.preemptible { "yes" } else { "no" },
        s.endpoint,
        s.supervisor_pid,
        s.launches,
        s.preemptions,
        s.run_dir.as_deref().unwrap_or("-"),
        s.reason.map_or(String::new(), |r| format!("; {r}")),
    ))
}

/// The process exists and has not ended: a zombie (ended, not yet reaped by its parent) shows as `<defunct>`.
fn running(pid: i32) -> bool {
    pid_alive(pid) && {
        let c = command_of(pid);
        !c.is_empty() && c != "<defunct>"
    }
}

/// Send SIGTERM to a live supervisor and wait up to 60 s. False if it has not exited or could not verify the stop.
pub(crate) fn stop_service() -> bool {
    let Some(s) = live() else { return true };
    let pid = s.supervisor_pid;
    tracing::info!("[stop] SIGTERM to the cooperative service's supervisor (pid {pid})");
    signal(pid, libc::SIGTERM);
    let supervisor_running = || running(pid) && is_leoctl(&command_of(pid));
    let deadline = Instant::now() + SUPERVISOR_STOP_WAIT;
    while supervisor_running() && Instant::now() < deadline {
        sleep(TICK);
    }
    if supervisor_running() {
        tracing::warn!(
            "[stop] the supervisor is still running after {}s",
            SUPERVISOR_STOP_WAIT.as_secs()
        );
        return false;
    }
    if ServiceStatus::read(&service_json()).is_some_and(|terminal| {
        terminal.supervisor_pid == pid
            && terminal.service_dir == s.service_dir
            && terminal.state == "stop_unverified"
    }) {
        tracing::warn!("[stop] the supervisor exited without verifying that its ranks stopped");
        return false;
    }
    true
}

/// Sleeps `d` in ticks; false: a stop signal came.
fn nap(d: Duration) -> bool {
    let end = Instant::now() + d;
    while Instant::now() < end {
        if signal_pending() != 0 {
            return false;
        }
        sleep(TICK.min(end.saturating_duration_since(Instant::now())));
    }
    signal_pending() == 0
}

// ---------------------------------------------------------------- times

fn iso_ms(t: SystemTime) -> String {
    let d = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let s = utc_iso(d.as_secs() as i64);
    format!("{}.{:03}Z", s.trim_end_matches('Z'), d.subsec_millis())
}

// ---------------------------------------------------------------- the supervisor

/// What the child's stdout reader reports: the child launcher's `--json` events that the supervisor acts on.
enum ChildEv {
    /// Its `ready` event, with the launch's run dir.
    Ready(Option<String>),
}

/// The [`ChildEv`] of one line of the child's stdout (its `--json` events); None: another event.
fn child_event(line: &str) -> Result<Option<ChildEv>, serde_json::Error> {
    let v: serde_json::Value = serde_json::from_str(line)?;
    Ok((v["event"] == "ready").then(|| ChildEv::Ready(v["run_dir"].as_str().map(String::from))))
}

struct Launched {
    child: Child,
    /// Never written: its EOF tells the child that the supervisor is gone.
    _stdin: ChildStdin,
    rx: Receiver<ChildEv>,
    port: u16,
    ready: bool,
}

impl Launched {
    fn exited(&mut self) -> Option<i32> {
        match self.child.try_wait() {
            Ok(Some(s)) => Some(status_code(s)),
            Ok(None) => None,
            Err(_) => Some(1),
        }
    }

    /// Waits up to `limit` for the child to end; its code, if it did.
    fn wait(&mut self, limit: Duration) -> Option<i32> {
        let end = Instant::now() + limit;
        loop {
            if let Some(c) = self.exited() {
                return Some(c);
            }
            if Instant::now() >= end {
                return None;
            }
            sleep(TICK);
        }
    }

    fn signal(&self, sig: libc::c_int) {
        signal(self.child.id() as i32, sig);
    }

    /// SIGTERM, `limit`, SIGKILL; the code it ended with.
    fn terminate(&mut self, limit: Duration) -> i32 {
        self.signal(libc::SIGTERM);
        if let Some(c) = self.wait(limit) {
            return c;
        }
        tracing::warn!(
            "[service] the launcher still runs {}s after SIGTERM: SIGKILL",
            limit.as_secs()
        );
        let _ = self.child.kill();
        self.wait(Duration::from_secs(5)).unwrap_or(137)
    }
}

/// The wait before try `k` (1: the first retry) of something that keeps failing: `base` doubling, at most
/// [`MAX_BACKOFF`].
fn backoff(base: Duration, k: u32) -> Duration {
    base.saturating_mul(1 << k.clamp(1, 16).saturating_sub(1))
        .min(MAX_BACKOFF)
}

/// Seconds as a reason prints them: whole, or with one decimal below 10 s.
fn secs(d: Duration) -> String {
    let s = d.as_secs_f64();
    if s < 10.0 && s.fract() != 0.0 {
        format!("{s:.1}")
    } else {
        format!("{}", d.as_secs())
    }
}

// ---------------------------------------------------------------- entry points

/// `leoctl serve` outside any lease under a committed epoch: the cooperative supervisor. Returns the exit code.
pub(crate) fn serve(a: launch::ServeArgs) -> i32 {
    let label = a.label.unwrap_or_else(|| "serve".into());
    if has_arg(&a.args, "--throttle") {
        tracing::error!(
            "[launch] give the throttle as `leoctl serve --throttle none|<watts>|quiet`, not as a leo-rank arg"
        );
        return 1;
    }
    if a.forward_port.is_some() {
        tracing::error!(
            "[launch] --forward-port is internal to the cooperative supervisor's child"
        );
        return 1;
    }
    match preflight(
        &label,
        &a.args,
        !a.no_preempt,
        a.grace.unwrap_or(30),
        a.throttle.unwrap_or(Throttle::Quiet),
    ) {
        Ok(mut sup) => sup.run(),
        Err(f) => {
            tracing::error!(code = f.code, "[service] {}", f.msg);
            f.code
        }
    }
}

/// `leoctl serve` under a lease: the exclusive serve (`leoctl acquire --hosts all --shm attach -- leoctl serve`), and
/// the cooperative supervisor's own child (`--forward-port`, under its grant). The lease must verify and attach; no
/// hold is started (the attach lease proves the segment).
pub(crate) fn serve_leased(a: launch::ServeArgs) -> i32 {
    match serve_leased_res(a) {
        Ok(code) => code,
        Err(f) => {
            tracing::error!(code = f.code, "[launch] {}", f.msg);
            f.code
        }
    }
}

fn serve_leased_res(a: launch::ServeArgs) -> Res<i32> {
    if has_arg(&a.args, "--throttle") {
        return Err(fail(
            1,
            "give the throttle as `leoctl serve --throttle none|<watts>|quiet`, not as a leo-rank arg",
        ));
    }
    if a.no_preempt || a.grace.is_some() {
        return Err(fail(
            1,
            "--no-preempt and --grace are for a cooperative serve (plain `leoctl serve`, not under `leoctl acquire`)",
        ));
    }
    let label = a.label.unwrap_or_else(|| "serve".into());
    if !valid_label(&label) {
        return Err(fail(
            1,
            format!("label {label:?}: use [A-Za-z0-9._-]+ (--label)"),
        ));
    }
    let cfg = config_path().and_then(|p| Config::load(&p))?;
    let auth = crate::lease::verify_launch(&cfg)?;
    if auth.shm != Shm::Attach {
        return Err(fail(
            EXIT_REFUSED,
            "serve needs a lease that attaches to the resident weight segment: `leoctl acquire --hosts all --shm \
             attach --timeout S --duration S -- leoctl serve` (`leoctl hold` fills the segment)",
        ));
    }
    launch::launch(
        true,
        a.forward_port,
        None,
        a.throttle.unwrap_or(Throttle::None),
        &label,
        &a.args,
    )
}

fn has_arg(args: &[String], name: &str) -> bool {
    args.iter()
        .any(|x| x == name || x.strip_prefix(name).is_some_and(|r| r.starts_with('=')))
}

// ---------------------------------------------------------------- what conflicts

/// The tickets of `queue` that a holder of `me` yields to: live, and unreadable or not [`Scope::compatible`].
pub(crate) fn conflicting_tickets(me: &Scope, queue: &[QueueEntry]) -> Vec<u64> {
    queue
        .iter()
        .filter(|(_, scope, live)| *live && scope.is_none_or(|s| !me.compatible(&s)))
        .map(|(seq, _, _)| *seq)
        .collect()
}

/// The ids of the live grants that `me` has to wait for: their record unreadable, or not compatible.
pub(crate) fn conflicting_grants(me: &Scope, grants: &[GrantInfo]) -> Vec<String> {
    grants
        .iter()
        .filter(|g| g.live)
        .filter(|g| match &g.record {
            Ok(r) => !me.compatible(&Scope {
                hosts: r.hosts,
                timed: r.timed,
                shm: r.shm,
            }),
            Err(_) => true,
        })
        .map(|g| g.id.clone())
        .collect()
}

/// What stands in the way of `me`: the conflicting tickets and live grants, in words, and when the earliest known end
/// of a grant is (its owner file's `expires`).
struct Blockers {
    why: Vec<String>,
    retry_at: Option<SystemTime>,
}

/// `waiting`: the caller has a ticket of its own in the queue (the same scope as `me`), which does not count.
fn blockers(
    layout: &Layout,
    adm: &Admission,
    me: &Scope,
    waiting: bool,
) -> Result<Blockers, String> {
    let queue = adm
        .queue_snapshot()
        .map_err(|e| format!("the queue: {e}"))?;
    let grants = adm
        .grants_snapshot()
        .map_err(|e| format!("the grants: {e}"))?;
    let owners = owner_files(layout).unwrap_or_default();
    let ids = conflicting_grants(me, &grants);
    let mut why = Vec::new();
    let mut retry_at: Option<SystemTime> = None;
    for id in &ids {
        match owners.iter().find(|(i, _)| i == id) {
            Some((_, Ok(o))) => {
                why.push(format!("{} (pid {})", o.purpose, o.pid));
                if o.service.is_none() && o.expires > 0 {
                    let at = SystemTime::UNIX_EPOCH + Duration::from_secs(o.expires as u64);
                    retry_at = Some(retry_at.map_or(at, |r| r.min(at)));
                }
            }
            _ => why.push(format!("lease {id}")),
        }
    }
    let queue: Vec<QueueEntry> = queue
        .into_iter()
        .filter(|(_, s, _)| !(waiting && s.as_ref() == Some(me)))
        .collect();
    for seq in conflicting_tickets(me, &queue) {
        why.push(format!("queued request {seq}"));
    }
    Ok(Blockers { why, retry_at })
}

// ---------------------------------------------------------------- the supervisor

/// service.json, events.jsonl and the front: what the supervisor says about itself.
struct Board {
    path: PathBuf,
    events: PathBuf,
    st: ServiceStatus,
    front: Front,
}

impl Board {
    /// Sets the state (and Retry-After's estimate; no waiting reason), saves service.json and appends the event.
    fn set(&mut self, state: &str, retry_at: Option<SystemTime>) {
        self.set_why(state, retry_at, None);
    }

    fn set_why(&mut self, state: &str, retry_at: Option<SystemTime>, reason: Option<String>) {
        self.st.state = state.into();
        self.st.since = iso_ms(SystemTime::now());
        self.st.retry_at = retry_at.map(iso_ms);
        self.st.reason = reason;
        self.save();
        self.event(&self.st.since.clone());
        tracing::info!(
            "[service] {} {state}{}",
            self.st.since,
            self.st
                .reason
                .as_deref()
                .map_or(String::new(), |r| format!(": {r}"))
        );
    }

    /// Keeps the (down) state and says why it waits: the front's 503 and service.json at once, `events.jsonl` only
    /// when the reason is new.
    fn waiting(&mut self, reason: String, retry_at: Option<SystemTime>) {
        if self.st.reason.as_ref() == Some(&reason) {
            return;
        }
        tracing::info!("[service] {}: {reason}", self.st.state);
        self.front.set_down(&self.st.state, retry_at);
        self.st.retry_at = retry_at.map(iso_ms);
        self.st.reason = Some(reason);
        self.save();
        self.event(&iso_ms(SystemTime::now()));
    }

    fn event(&self, t: &str) {
        let ev = json!({
            "t": t,
            "state": self.st.state,
            "launches": self.st.launches,
            "preemptions": self.st.preemptions,
            "retry_at": self.st.retry_at,
            "reason": self.st.reason,
            "run_dir": self.st.run_dir,
            "lease": self.st.scoped.grant,
        });
        let line = format!("{ev}\n");
        if let Err(e) = fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(&self.events)
            .and_then(|mut f| f.write_all(line.as_bytes()))
        {
            tracing::warn!("[service] {}: {e}", self.events.display());
        }
    }

    fn save(&mut self) {
        self.st.updated_at = iso_ms(SystemTime::now());
        let mut text = serde_json::to_string_pretty(&self.st).expect("service json");
        text.push('\n');
        if let Err(e) = write_atomic(&self.path, text.as_bytes()) {
            tracing::warn!("[service] cannot write {}: {e}", self.path.display());
        }
    }

    fn down(&mut self, state: &str, retry_at: Option<SystemTime>) {
        self.front.set_down(state, retry_at);
        self.set(state, retry_at);
    }

    fn finish(&mut self, state: &str, code: i32) -> i32 {
        self.front.set_down(state, None);
        self.st.exit_code = Some(code);
        self.st.ended_at = Some(iso_ms(SystemTime::now()));
        self.st.scoped = ScopedLease::default();
        self.set(state, None);
        tracing::info!("[service] exit {code}");
        out::event(
            "exited",
            json!({
                "exit_code": code,
                "state": state,
                "launches": self.st.launches,
                "preemptions": self.st.preemptions,
                "service_dir": self.st.service_dir,
            }),
        );
        code
    }
}

/// The grant the supervisor holds for one launch, with what ends with it: the anchors' ssh sessions, its owner file
/// and the offer channel to the launch.
struct Held {
    grant: Grant,
    anchors: Vec<Child>,
    owner: Option<PathBuf>,
    offers: Option<Offers>,
}

/// A hold this supervisor started.
struct HoldProc {
    child: Child,
    dir: PathBuf,
    since: Instant,
}

struct Sup {
    b: Board,
    cl: Cluster,
    layout: Layout,
    adm: Admission,
    scope: Scope,
    lock_host: u32,
    remote: Vec<u32>,
    args: Vec<String>,
    said_ready: bool,
    throttle: Throttle,
    ttl: u64,
    /// The backoff's base ([`BACKOFF`], or `LEO_SERVE_BACKOFF_S`).
    backoff: Duration,
    hold: Option<HoldProc>,
    /// Holds and admissions in a row that failed.
    failures: u32,
    last_reason: Option<Instant>,
}

/// How a launch ended.
enum End {
    Stop(i32),
    Yield,
    Exited(i32),
}

fn preflight(
    label: &str,
    args: &[String],
    preemptible: bool,
    grace: u64,
    throttle: Throttle,
) -> Res<Sup> {
    let refuse = |code, msg: String| Err(fail(code, msg));
    let layout = layout().map_err(|e| fail(EXIT_TRANSITION, e))?;
    launch::on_lock_host("the cooperative serve runs")?;
    if !valid_label(label) {
        return refuse(1, format!("label {label:?}: use [A-Za-z0-9._-]+ (--label)"));
    }
    if has_arg(args, "--drain-grace") {
        return refuse(
            1,
            "give the drain grace as `leoctl serve --grace S`, not as a leo-rank arg".into(),
        );
    }
    if let Some(s) = live() {
        return refuse(
            EXIT_REFUSED,
            format!(
                "a cooperative service is running (supervisor pid {}, state {}); `leoctl stop --service` it first",
                s.supervisor_pid, s.state
            ),
        );
    }
    if let Some(st) = Status::read(&launch_json())
        && st.is_live()
        && pid_alive(st.launcher_pid)
    {
        return refuse(
            EXIT_REFUSED,
            format!(
                "a launch is active (launcher pid {}, {}): end it first (under an epoch `leoctl stop` runs only inside \
                 the launch's own lease, so stop the `leoctl acquire` that runs it)",
                st.launcher_pid, st.run_dir
            ),
        );
    }
    let cl = Cluster::installed()?;
    if cl.is_local(0) {
        return refuse(
            1,
            "the cooperative serve needs a remote rank 0 (its forward is the front's upstream)"
                .into(),
        );
    }
    let n = cl.cfg.hosts.len() as u32;
    let lock_host = cl.cfg.lock_index() as u32;
    let adm = layout.admission(n, lock_host).map_err(|e| {
        fail(
            EXIT_TRANSITION,
            format!("the lease epoch does not admit: {e}"),
        )
    })?;
    let ttl = crate::hold::config_serve_ttl()?;
    let http = cl.cfg.ports.http;
    let front = front::start(http).map_err(|e| {
        fail(
            EXIT_REFUSED,
            format!("port {http} in use (127.0.0.1:{http}): {e}"),
        )
    })?;
    let backoff = std::env::var("LEO_SERVE_BACKOFF_S")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .and_then(|s| Duration::try_from_secs_f64(s).ok())
        .unwrap_or(BACKOFF);
    install_signals();
    let started = unix_now();
    let dir = leo_paths::runs_dir().join(format!("{}-{label}-service", utc_stamp(started)));
    fs::create_dir_all(&dir).map_err(|e| fail(1, format!("{}: {e}", dir.display())))?;
    let now = iso_ms(SystemTime::now());
    let st = ServiceStatus {
        supervisor_pid: std::process::id() as i32,
        label: label.into(),
        argv: args.to_vec(),
        preemptible,
        grace_s: grace,
        endpoint: format!("http://127.0.0.1:{}/v1", front.port()),
        front_port: front.port(),
        state: "starting".into(),
        since: now.clone(),
        launches: 0,
        preemptions: 0,
        requesters: Vec::new(),
        retry_at: None,
        reason: None,
        service_dir: dir.display().to_string(),
        run_dir: None,
        updated_at: now,
        ended_at: None,
        exit_code: None,
        scoped: ScopedLease::default(),
    };
    let scope = Scope {
        hosts: HostSet::new((1u32 << n) - 1).expect("at least one host"),
        timed: Timed::None,
        shm: Shm::Attach,
    };
    let remote = scope.hosts.iter().filter(|h| *h != lock_host).collect();
    let mut sup = Sup {
        b: Board {
            path: service_json(),
            events: dir.join("events.jsonl"),
            st,
            front,
        },
        cl,
        layout,
        adm,
        scope,
        lock_host,
        remote,
        args: args.to_vec(),
        said_ready: false,
        throttle,
        ttl,
        backoff,
        hold: None,
        failures: 0,
        last_reason: None,
    };
    tracing::info!(
        "[service] {} (supervisor pid {}, front {}, {}, under a lease epoch)",
        dir.display(),
        std::process::id(),
        sup.b.st.endpoint,
        if preemptible {
            "preemptible"
        } else {
            "not preemptible"
        }
    );
    out::event(
        "started",
        json!({"service_dir": sup.b.st.service_dir, "label": label, "mode": "cooperative", "scoped": true}),
    );
    sup.b.set("starting", None);
    Ok(sup)
}

impl Sup {
    fn run(&mut self) -> i32 {
        // launches in a row that ended before ready
        let mut failures = 0;
        loop {
            let Some(mut held) = self.take() else {
                return self.b.finish("stopped", 128 + signal_pending());
            };
            self.b.st.launches += 1;
            let mut l = match self.spawn(&mut held) {
                Ok(l) => l,
                Err(e) => {
                    tracing::error!("[service] cannot start the launcher: {e}");
                    self.close(held);
                    return self.b.finish("failed", 1);
                }
            };
            match self.watch(&mut l, &mut held) {
                End::Stop(sig) => return self.stop(l, held, sig),
                End::Yield => {
                    if let Err(code) = self.yield_grant(&mut l, held) {
                        return code;
                    }
                }
                End::Exited(code) => {
                    tracing::info!("[service] the launcher exited {code}");
                    if let Err(code) = self.release_verified(held) {
                        return code;
                    }
                    if !l.ready && self.b.st.launches == 1 {
                        return self.b.finish("failed", if code == 0 { 1 } else { code });
                    }
                    let n = self.b.st.launches;
                    let (wait, reason) = if l.ready {
                        (
                            self.backoff,
                            format!(
                                "launch {n} exited {code}; next try in {} s",
                                secs(self.backoff)
                            ),
                        )
                    } else {
                        failures += 1;
                        let wait = backoff(self.backoff, failures);
                        (
                            wait,
                            format!(
                                "launch {n} ended before ready (exit {code}), {failures} in a row; next try in {} s",
                                secs(wait)
                            ),
                        )
                    };
                    let at = SystemTime::now() + wait + RELAUNCH_ESTIMATE;
                    self.b.front.set_down("restarting", Some(at));
                    self.b.set_why("restarting", Some(at), Some(reason));
                    if !nap(wait) {
                        return self.b.finish("stopped", 128 + signal_pending());
                    }
                }
            }
            if l.ready {
                failures = 0;
            }
        }
    }

    // ------------------------------------------------------------ admission

    /// Waits for a resident generation and the attach grant, trying again after every refusal that can pass (see the
    /// module doc), starting a hold when nothing is resident. None: a stop signal.
    fn take(&mut self) -> Option<Held> {
        loop {
            if signal_pending() != 0 {
                return None;
            }
            self.reap_hold();
            let roots = match self.adm.roots().segment(self.lock_host) {
                Ok(r) => r,
                Err(e) => {
                    self.b
                        .waiting(format!("waiting: the segment directory: {e}"), None);
                    if !nap(Duration::from_secs(1)) {
                        return None;
                    }
                    continue;
                }
            };
            match leo_lock::read_advert(&roots) {
                Err(e) => {
                    self.b.waiting(
                        format!(
                            "waiting: the lock host's segment advertisement does not read: {e}"
                        ),
                        None,
                    );
                    if !nap(Duration::from_secs(1)) {
                        return None;
                    }
                }
                Ok(None) => {
                    if !self.no_segment() {
                        return None;
                    }
                }
                Ok(Some(ad)) => match self.admit(ad.generation) {
                    Admit::Got(h) => return Some(*h),
                    Admit::Retry => {}
                    Admit::Stop => return None,
                },
            }
        }
    }

    /// One attempt at the grant on `generation`. A refusal that can pass (the generation gone since, an anchor or the
    /// epoch not ready) is [`Admit::Retry`] after its wait.
    fn admit(&mut self, generation: String) -> Admit {
        let mut anchors = Vec::new();
        let links = match connect_anchors(&self.cl.cfg, &self.remote, &mut anchors) {
            Ok(l) => l,
            Err(f) => {
                reap(&mut anchors);
                return self.admit_failed(format!("waiting: {}", f.msg));
            }
        };
        sweep_owners(&self.layout, &self.adm);
        let adm = self.adm.clone();
        let (scope, req) = (
            self.scope,
            SegmentRequest::Attach {
                generation: generation.clone(),
            },
        );
        self.last_reason = None;
        let admitted = adm.admit_segment_remote(
            scope,
            &req,
            Instant::now() + FAR,
            || self.admission_poll(),
            links,
        );
        match admitted {
            Ok(grant) => {
                self.failures = 0;
                let preemptible = self.b.st.preemptible;
                let purpose = format!(
                    "leoctl serve (cooperative service{}); {}",
                    if preemptible { "" } else { ", not preemptible" },
                    if preemptible {
                        "it yields to a queued lease"
                    } else {
                        "`leoctl stop --service` stops it"
                    }
                );
                let owner = write_owner_as(
                    &self.layout,
                    &self.cl.cfg,
                    &grant,
                    &purpose,
                    Duration::ZERO,
                    Some(preemptible),
                );
                self.b.st.scoped = ScopedLease {
                    grant: Some(grant.id().to_owned()),
                    generation: Some(generation),
                };
                tracing::info!(
                    "[service] lease {} granted (segment generation {})",
                    grant.id(),
                    grant.generation().unwrap_or("-")
                );
                Admit::Got(Box::new(Held {
                    grant,
                    anchors,
                    owner,
                    offers: None,
                }))
            }
            Err(AdmissionError::Stopped) => {
                reap(&mut anchors);
                Admit::Stop
            }
            Err(AdmissionError::NoSegment(_) | AdmissionError::SegmentGone { .. }) => {
                // the generation went before the grant: look again (a hold, or the next generation)
                reap(&mut anchors);
                if nap(Duration::from_secs(1)) {
                    Admit::Retry
                } else {
                    Admit::Stop
                }
            }
            Err(e) => {
                reap(&mut anchors);
                self.admit_failed(format!("waiting: not admitted: {e}"))
            }
        }
    }

    fn admit_failed(&mut self, reason: String) -> Admit {
        self.failures += 1;
        let wait = backoff(self.backoff, self.failures);
        self.b.waiting(
            format!("{reason}; next try in {} s", secs(wait)),
            Some(SystemTime::now() + wait),
        );
        if nap(wait) { Admit::Retry } else { Admit::Stop }
    }

    /// The admission's stop callback (asked at each of its polls): a stop signal, and about every second the reason it
    /// waits.
    fn admission_poll(&mut self) -> bool {
        if signal_pending() != 0 {
            return true;
        }
        if self.last_reason.is_none_or(|t| t.elapsed() >= REASON_EVERY) {
            self.last_reason = Some(Instant::now());
            let (reason, retry_at) = match blockers(&self.layout, &self.adm, &self.scope, true) {
                Ok(b) if b.why.is_empty() => {
                    ("waiting: for its turn in the lease queue".into(), None)
                }
                Ok(b) => (
                    format!(
                        "waiting: the lease is held or wanted by: {}",
                        b.why.join(", ")
                    ),
                    b.retry_at,
                ),
                Err(e) => (
                    format!("waiting: the lease state does not read ({e})"),
                    None,
                ),
            };
            self.b
                .waiting(reason, retry_at.or(Some(SystemTime::now() + DEFAULT_RETRY)));
        }
        false
    }

    /// No generation is advertised: waits for the hold or fill that is under way, or starts a hold. False: a stop
    /// signal. Always returns after at most a second or a backoff, so the caller looks at the advertisement again.
    fn no_segment(&mut self) -> bool {
        if let Some(h) = &self.hold {
            let limit = crate::hold::READY_LIMIT * 2 + Duration::from_secs(300);
            if h.since.elapsed() > limit {
                let pid = h.child.id() as i32;
                tracing::warn!(
                    "[service] the weight hold (pid {pid}) is not ready after {} s: SIGTERM",
                    limit.as_secs()
                );
                signal(pid, libc::SIGTERM);
            }
            let (pid, since) = (h.child.id(), h.since.elapsed().as_secs());
            self.b.waiting(
                format!("waiting: no segment resident; the weight hold (pid {pid}) is filling ({since} s)"),
                None,
            );
            return nap(Duration::from_secs(1));
        }
        match self.fill_under_way() {
            Ok(Some(what)) => {
                self.b
                    .waiting(format!("waiting: no segment resident; {what}"), None);
                return nap(Duration::from_secs(1));
            }
            Ok(None) => {}
            Err(e) => {
                self.b.waiting(
                    format!("waiting: no segment resident; the lease state does not read ({e})"),
                    None,
                );
                return nap(Duration::from_secs(1));
            }
        }
        self.b
            .waiting("waiting: no segment resident, starting hold".into(), None);
        self.start_hold()
    }

    /// A live fill grant or a queued fill: someone else's hold, which this supervisor then waits for.
    fn fill_under_way(&self) -> Result<Option<String>, String> {
        let grants = self
            .adm
            .grants_snapshot()
            .map_err(|e| format!("the grants: {e}"))?;
        if grants
            .iter()
            .any(|g| g.live && g.record.as_ref().is_ok_and(|r| r.shm == Shm::Fill))
        {
            return Ok(Some("a segment fill is under way".into()));
        }
        let queue = self
            .adm
            .queue_snapshot()
            .map_err(|e| format!("the queue: {e}"))?;
        if queue
            .iter()
            .any(|(_, s, live)| *live && s.is_some_and(|s| s.shm == Shm::Fill))
        {
            return Ok(Some("a segment fill is queued".into()));
        }
        Ok(None)
    }

    /// Starts `leoctl hold` (the recorded leoctl) detached. False: a stop signal came during the backoff after a
    /// failed start.
    fn start_hold(&mut self) -> bool {
        let dir = leo_paths::runs_dir().join(format!(
            "{}-{}-hold",
            utc_stamp(unix_now()),
            self.b.st.label
        ));
        let leoctl = self.cl.installs[self.cl.local].rec.alias("leoctl");
        match crate::serve_hold::spawn(&leoctl, &dir, self.ttl, HOLD_ADMISSION) {
            Ok(child) => {
                tracing::info!(
                    "[serve] no weight segment is resident: started `leoctl hold` (pid {}, ttl {} s); it outlives \
                     this service: release it with `leoctl request-release` (its log: {})",
                    child.id(),
                    self.ttl,
                    dir.join("hold.err").display()
                );
                self.hold = Some(HoldProc {
                    child,
                    dir,
                    since: Instant::now(),
                });
                true
            }
            Err(e) => {
                self.failures += 1;
                let wait = backoff(self.backoff, self.failures);
                self.b.waiting(
                    format!(
                        "waiting: no segment resident; cannot start the weight hold {}: {e}; next try in {} s",
                        leoctl.display(),
                        secs(wait)
                    ),
                    Some(SystemTime::now() + wait),
                );
                nap(wait)
            }
        }
    }

    /// Notes a hold of this supervisor that has ended: one that failed is counted for the backoff and reported.
    fn reap_hold(&mut self) {
        let Some(h) = &mut self.hold else { return };
        let Ok(Some(status)) = h.child.try_wait() else {
            return;
        };
        let code = status_code(status);
        let dir = h.dir.clone();
        self.hold = None;
        if code == 0 {
            tracing::info!("[service] the weight hold ended (exit 0)");
            return;
        }
        self.failures += 1;
        let wait = backoff(self.backoff, self.failures);
        tracing::warn!(
            "[service] the weight hold exited {code}: {} (log {})",
            crate::serve_hold::hold_tail(&dir),
            dir.display()
        );
        self.b.waiting(
            format!(
                "waiting: no segment resident; the weight hold failed (exit {code}): {}; next try in {} s",
                crate::serve_hold::hold_tail(&dir),
                secs(wait)
            ),
            Some(SystemTime::now() + wait),
        );
        nap(wait);
    }

    // ------------------------------------------------------------ the launch

    /// The launcher as a child, holding the grant (the lease descriptors, `LEO_LEASE`, the offer channel).
    fn spawn(&mut self, held: &mut Held) -> std::io::Result<Launched> {
        let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
        let exe = std::env::current_exe()?;
        let label = format!("{}-{}", self.b.st.label, self.b.st.launches);
        let mut c = reexec_command(&exe);
        c.args([
            "--json",
            "serve",
            "--label",
            &label,
            "--forward-port",
            &port.to_string(),
            "--throttle",
            &self.throttle.to_string(),
        ])
        .arg("--")
        .args(&self.args)
        .args(["--drain-grace", &self.b.st.grace_s.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        // its own group: a terminal's ^C reaches the supervisor, which stops the child
        .process_group(0);
        held.grant
            .inherit_into(&mut c)
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        let mut keep = None;
        if self.remote.is_empty() {
            c.env_remove(OFFER_ENV);
        } else {
            let (ours, theirs) = UnixStream::pair()?;
            ours.set_nonblocking(true)?;
            let high = leo_lock::inherit_copy_as(&mut c, theirs.as_raw_fd(), FD_OFFER)?;
            held.offers = Some(Offers::new(ours, self.remote.clone()));
            keep = Some((theirs, high));
            c.env(OFFER_ENV, FD_OFFER.to_string());
        }
        let mut child = c.spawn()?;
        drop(keep);
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                match child_event(&line) {
                    Ok(Some(ev)) => {
                        let _ = tx.send(ev);
                    }
                    Ok(None) => {}
                    Err(_) if line.trim().is_empty() => {}
                    Err(e) => tracing::warn!("[service] the launcher's stdout: {e}: {line}"),
                }
            }
        });
        tracing::info!(
            "[service] launch {} (launcher pid {}, forward port {port})",
            self.b.st.launches,
            child.id()
        );
        if !matches!(self.b.st.state.as_str(), "starting" | "restarting") {
            self.b
                .down("restarting", Some(SystemTime::now() + RELAUNCH_ESTIMATE));
        } else if self.b.st.reason.is_some() {
            // it waited: no reason any more while this launch starts
            let state = self.b.st.state.clone();
            self.b
                .down(&state, Some(SystemTime::now() + RELAUNCH_ESTIMATE));
        }
        Ok(Launched {
            child,
            _stdin: stdin,
            rx,
            port,
            ready: false,
        })
    }

    /// Serves until a stop signal, a queued lease (preemptible only) or the child's exit.
    fn watch(&mut self, l: &mut Launched, held: &mut Held) -> End {
        let mut queue_error = false;
        loop {
            while let Ok(ChildEv::Ready(run_dir)) = l.rx.try_recv() {
                l.ready = true;
                self.b.front.set_up(l.port);
                self.b.st.run_dir = run_dir;
                self.b.set("serving", None);
                if !std::mem::replace(&mut self.said_ready, true) {
                    tracing::info!("ready {}", self.b.st.endpoint);
                    out::event(
                        "ready",
                        json!({
                            "url": self.b.st.endpoint,
                            "mode": "cooperative",
                            "scoped": true,
                            "decode": crate::obs::decode_or_default(&self.args),
                            "preemptible": self.b.st.preemptible,
                            "label": self.b.st.label,
                            "run_dir": self.b.st.run_dir,
                            "service_dir": self.b.st.service_dir,
                            "lease": self.b.st.scoped.grant,
                        }),
                    );
                }
            }
            let sig = signal_pending();
            if sig != 0 {
                return End::Stop(sig);
            }
            if let Some(code) = l.exited() {
                return End::Exited(code);
            }
            if let Some(o) = held.offers.as_mut() {
                o.serve(&mut held.grant);
            }
            if self.b.st.preemptible {
                match self.adm.queue_snapshot() {
                    Ok(q) => {
                        queue_error = false;
                        let want = conflicting_tickets(&self.scope, &q);
                        if !want.is_empty() {
                            self.b.st.requesters =
                                want.iter().map(|s| format!("queued request {s}")).collect();
                            return End::Yield;
                        }
                    }
                    // a queue that cannot be read hides a waiter: say so once, and go on serving
                    Err(e) if !queue_error => {
                        queue_error = true;
                        tracing::warn!(
                            "[service] the lease queue does not read ({e}): cannot see who waits"
                        );
                    }
                    Err(_) => {}
                }
            }
            sleep(TICK);
        }
    }

    /// Drains (or, before ready, stops) the child, verifies, drops the grant, then waits until no lease conflicts any
    /// more. Err: the exit code (a stop signal came meanwhile).
    fn yield_grant(&mut self, l: &mut Launched, held: Held) -> Result<(), i32> {
        let grace = Duration::from_secs(self.b.st.grace_s);
        self.b.st.preemptions += 1;
        let _span = tracing::info_span!("preempt", preemptions = self.b.st.preemptions).entered();
        let child = Status::read(&launch_json()).filter(|s| s.launcher_pid == l.child.id() as i32);
        crate::obs::LaunchRows {
            run: (self.b.st.run_dir.as_deref().map(Path::new))
                .and_then(Path::file_name)
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            kind: "cooperative",
            label: format!("{}-{}", self.b.st.label, self.b.st.launches),
            decode: crate::obs::decode_arg(&self.args),
            t0: None,
            throttle: child
                .map_or_else(|| leo_obs::throttle_label(None), |s| s.throttle_at_launch()),
        }
        .push("preempt", None);
        tracing::info!(
            "[service] a lease is waiting: {}",
            self.b.st.requesters.join(" | ")
        );
        self.b.down("draining", None);
        let code = if l.ready {
            l.signal(libc::SIGUSR1);
            let end = Instant::now() + grace + DRAIN_EXTRA;
            loop {
                if let Some(c) = l.exited() {
                    break c;
                }
                if signal_pending() != 0 {
                    tracing::warn!("[service] stop signal during the drain: SIGTERM");
                    break l.terminate(TERM_WAIT);
                }
                if Instant::now() >= end {
                    tracing::warn!(
                        "[service] the drain did not end within {}s: SIGTERM",
                        (grace + DRAIN_EXTRA).as_secs()
                    );
                    break l.terminate(TERM_WAIT);
                }
                sleep(TICK);
            }
        } else {
            l.terminate(TERM_WAIT)
        };
        tracing::info!("[service] the launcher exited {code}");
        self.release_verified(held)?;
        self.b.st.scoped = ScopedLease::default();
        self.b.down("preempted", None);
        loop {
            if signal_pending() != 0 {
                return Err(self.b.finish("stopped", 128 + signal_pending()));
            }
            match blockers(&self.layout, &self.adm, &self.scope, false) {
                Ok(b) if b.why.is_empty() => break,
                Ok(b) => self.b.waiting(
                    format!("waiting: yielded to {}", b.why.join(", ")),
                    Some(b.retry_at.unwrap_or(SystemTime::now() + DEFAULT_RETRY)),
                ),
                Err(e) => self.b.waiting(
                    format!("waiting: the lease state does not read ({e})"),
                    None,
                ),
            }
            if !nap(Duration::from_secs(1)) {
                return Err(self.b.finish("stopped", 128 + signal_pending()));
            }
        }
        self.b
            .down("restarting", Some(SystemTime::now() + RELAUNCH_ESTIMATE));
        Ok(())
    }

    /// Ends the grant: the offers given out are withdrawn or reported, the grant dropped (its anchors end with it;
    /// whoever of its descendants still holds the lease keeps it alive), the anchors' ssh reaped, the owner file removed
    /// once the grant is proven gone.
    fn close(&mut self, held: Held) {
        let Held {
            mut grant,
            mut anchors,
            owner,
            offers,
        } = held;
        let id = grant.id().to_owned();
        // said before the grant goes: whoever takes the lease next must not find service.json naming it
        self.b.st.scoped = ScopedLease::default();
        self.b.save();
        if let Some(mut o) = offers {
            o.end(&mut grant, &self.cl.cfg);
        }
        drop(grant);
        reap(&mut anchors);
        if let Some(p) = owner {
            release_owner(&self.adm, &id, &p);
        }
    }

    /// Drops the grant once no rank is left on any host; until then keeps it (`stop_unverified`) and retries every
    /// 10 s. Err: the exit code (a stop signal came while unverified; the grant ends with its last descendant).
    fn release_verified(&mut self, held: Held) -> Result<(), i32> {
        loop {
            if self.clean() {
                self.close(held);
                return Ok(());
            }
            if self.b.st.state != "stop_unverified" {
                tracing::error!(
                    "[service] RANKS LEFT AFTER THE STOP: keeping the lease so nothing collides with them; \
                     retrying every 10 s (or `leoctl stop --service`)"
                );
                self.b.down("stop_unverified", None);
            }
            if !nap(Duration::from_secs(10)) {
                self.close(held);
                return Err(self.b.finish("stop_unverified", 1));
            }
        }
    }

    /// No rank process on any host, after a TERM (5 s) / KILL (2 s) of any left.
    fn clean(&self) -> bool {
        let first = match self.cl.strays() {
            Ok(s) if s.is_empty() => return true,
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("[service] cannot check for ranks: {}", e.msg);
                return false;
            }
        };
        tracing::warn!(
            "[service] ranks left: {}; SIGTERM",
            self.cl.describe(&first)
        );
        for (i, pids) in stray_pids(self.cl.n(), &first).into_iter().enumerate() {
            self.cl.kill_ranks(i, &pids, "TERM");
        }
        let left = match wait_strays(&self.cl, Duration::from_secs(5)) {
            Ok(l) => l,
            Err(_) => return false,
        };
        if left.is_empty() {
            return true;
        }
        for (i, pids) in stray_pids(self.cl.n(), &left).into_iter().enumerate() {
            self.cl.kill_ranks(i, &pids, "KILL");
        }
        wait_strays(&self.cl, Duration::from_secs(2)).is_ok_and(|l| l.is_empty())
    }

    /// The stop on signal `sig`: SIGTERM to the child (no drain), verify, drop the grant, exit 128+sig.
    fn stop(&mut self, mut l: Launched, held: Held, sig: i32) -> i32 {
        self.b.down("stopping", None);
        if l.exited().is_none() {
            let code = l.terminate(STOP_WAIT);
            tracing::info!("[service] the launcher exited {code}");
        }
        if !self.clean() {
            tracing::error!(
                "[service] RANKS LEFT AFTER THE STOP: the lease ends with the last of them. No leoctl command \
                 ends them: `leoctl stop` is refused outside a lease and would wait for this lease inside one. \
                 Kill each rank by its pid (launch.json `ranks[].pid`; `ssh <host> kill <pid>` for a remote \
                 one), never by name pattern"
            );
            self.close(held);
            return self.b.finish("stop_unverified", 1);
        }
        self.close(held);
        self.b.finish("stopped", 128 + sig)
    }
}

/// The outcome of one admission attempt.
enum Admit {
    Got(Box<Held>),
    Retry,
    Stop,
}

#[cfg(test)]
mod tests {
    use super::*;
    use leo_lock::GrantSummary;

    #[test]
    fn is_leoctl_accepts_the_alias_and_the_subcommand_form() {
        assert!(is_leoctl("leoctl --json serve --label x"));
        assert!(is_leoctl("/home/u/.cargo/bin/leoctl serve"));
        assert!(is_leoctl("/home/u/.cargo/bin/leo ctl serve"));
        assert!(is_leoctl("leo ctl --json serve"));
        assert!(!is_leoctl("/home/u/.cargo/bin/leo rank hello"));
        assert!(!is_leoctl("/home/u/.cargo/bin/leo-rank ctl"));
        assert!(!is_leoctl("vim notes"));
        assert!(!is_leoctl(""));
    }

    #[test]
    fn reexec_runs_as_leoctl_whatever_the_file_is_named() {
        let c = reexec_command(Path::new("/opt/bin/leo"));
        assert_eq!(c.get_program(), "/opt/bin/leo");
        let mut child = reexec_command(Path::new("/bin/sleep"))
            .arg("5")
            .spawn()
            .unwrap();
        let pid = child.id() as i32;
        // the fork shows the parent's command until the exec has happened
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut out = command_of(pid);
        while !out.starts_with("leoctl") && Instant::now() < deadline {
            sleep(Duration::from_millis(20));
            out = command_of(pid);
        }
        let _ = child.kill();
        let _ = child.wait();
        assert!(out.starts_with("leoctl"), "{out}");
    }

    #[test]
    fn iso_ms_format() {
        let t = UNIX_EPOCH + Duration::from_millis(1_796_040_000_123);
        assert_eq!(iso_ms(t), "2026-11-30T12:00:00.123Z");
    }

    #[test]
    fn backoff_doubles_to_its_cap() {
        let s = Duration::from_secs;
        let got: Vec<Duration> = [1, 2, 3, 4, 5, 6, 100, u32::MAX]
            .iter()
            .map(|k| backoff(BACKOFF, *k))
            .collect();
        assert_eq!(
            got,
            [s(10), s(20), s(40), s(80), s(160), s(300), s(300), s(300)]
        );
        assert_eq!(
            backoff(Duration::from_millis(200), 3),
            Duration::from_millis(800)
        );
        assert_eq!(
            [secs(s(10)), secs(Duration::from_millis(800)), secs(s(300))],
            ["10", "0.8", "300"]
        );
    }

    #[test]
    fn an_older_service_json_without_a_reason_parses() {
        let mut v = serde_json::json!({
            "supervisor_pid": 1, "label": "svc", "argv": [], "preemptible": true, "grace_s": 30,
            "endpoint": "e", "front_port": 1, "state": "serving", "since": "s", "launches": 1,
            "preemptions": 0, "requesters": [], "retry_at": null, "service_dir": "/s", "run_dir": null,
            "updated_at": "u", "ended_at": null, "exit_code": null,
        });
        let s: ServiceStatus = serde_json::from_value(v.clone()).unwrap();
        assert_eq!(s.reason, None);
        assert_eq!(s.scoped, ScopedLease::default());
        v["reason"] = "waiting: x".into();
        let s: ServiceStatus = serde_json::from_value(v).unwrap();
        assert_eq!(s.reason.as_deref(), Some("waiting: x"));
    }

    fn scope(hosts: u32, timed: Timed, shm: Shm) -> Scope {
        Scope {
            hosts: HostSet::new(hosts).unwrap(),
            timed,
            shm,
        }
    }

    fn me() -> Scope {
        scope(0b11, Timed::None, Shm::Attach)
    }

    #[test]
    fn a_live_ticket_that_does_not_fit_is_a_request_to_yield() {
        let q: Vec<QueueEntry> = vec![
            (1, Some(scope(0b01, Timed::Exclusive, Shm::None)), true),
            // the owner is gone: not a request
            (2, Some(scope(0b11, Timed::Exclusive, Shm::None)), false),
            // unreadable but live: cannot be told from one
            (3, None, true),
            (4, Some(scope(0b10, Timed::None, Shm::Fill)), true),
        ];
        assert_eq!(conflicting_tickets(&me(), &q), [1, 3, 4]);
        assert!(conflicting_tickets(&me(), &[]).is_empty());
        // a scope on hosts the service does not hold fits (an inner scope of fewer hosts does not)
        let narrow = scope(0b01, Timed::None, Shm::Attach);
        let other = vec![(5, Some(scope(0b10, Timed::None, Shm::None)), true)];
        assert!(conflicting_tickets(&narrow, &other).is_empty());
    }

    #[test]
    fn live_grants_conflict_unless_their_record_proves_otherwise() {
        let info = |id: &str, live, record: Result<GrantSummary, String>| GrantInfo {
            id: id.into(),
            live,
            record,
        };
        let summary = |hosts, timed, shm| GrantSummary {
            epoch: "e".into(),
            hosts: HostSet::new(hosts).unwrap(),
            timed,
            shm,
        };
        let grants = vec![
            info("a", true, Ok(summary(0b01, Timed::Exclusive, Shm::None))),
            info("b", false, Ok(summary(0b11, Timed::Exclusive, Shm::None))),
            info("c", true, Err("unreadable".into())),
            info("d", true, Ok(summary(0b10, Timed::None, Shm::Attach))),
        ];
        assert_eq!(conflicting_grants(&me(), &grants), ["a", "c", "d"]);
        let other_host = scope(0b100, Timed::None, Shm::Attach);
        assert_eq!(conflicting_grants(&other_host, &grants), ["c"]);
    }

    #[test]
    fn serve_args_name_flags_with_or_without_a_value() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(has_arg(&a(&["--throttle", "5"]), "--throttle"));
        assert!(has_arg(&a(&["--throttle=5"]), "--throttle"));
        assert!(!has_arg(&a(&["--throttled"]), "--throttle"));
    }
}
