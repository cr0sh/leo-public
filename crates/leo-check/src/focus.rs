//! `leo-check test` (tools/gpu-test.sh): one focused GPU test target, queued through the scoped lease admission and
//! run on whichever eligible Mac it is granted.
//!
//! Usage: `[--host NAME] [--timeout S] -p PACKAGE (--lib | --test NAME) [FILTER] [-- LIBTEST-ARGS]`. Exactly one
//! package and one test target; `--locked` is accepted (and always used); one cargo filter before `--` (cargo's own
//! TESTNAME). After `--`: filters, `--exact`, `--skip NAME`, `--nocapture`, `--show-output`, `--test-threads N`.
//! Everything else is refused (exit 2): ignored-test modes belong to tools/check-long.sh or `leoctl acquire`.
//! Use `--host` only for inputs that exist on one host. `--eligibility DIR...` instead prints a read-only
//! workspace preflight, without building, staging, requesting a grant or running any test.
//!
//! The gate, in order; a known condition prints `gpu-test: running here without admission: <why>` and runs
//! `cargo test <the arguments>` unchanged (exit code passed through); a state that is not known, or a request that
//! cannot be honoured safely, prints `gpu-test: not run: <why>` and exits 75 with nothing run:
//! 1. `LEO_LEASE` set: `leoctl --json lease verify` must show this host among the enclosing grant's hosts (and
//!    `--host`, if given, must name this host): the tests then run here under that grant; otherwise 75;
//! 2. `leoctl --json status`: no epoch runs here (with `--host` naming this host or none); an epoch that
//!    does not read fails; under `leoctl acquire` with a committed epoch but no lease to verify fails;
//! 3. leo.toml: this Mac must be its `lock_host` (the build host).
//!
//! A shared timed lock protects the committed-epoch build and staging. Cargo builds and lists one target;
//! its filtered `--list` selects the tests. Peer preflight verifies the recorded install, fixtures, helper,
//! executable and overrides. Staging uses private verified copies of tracked and bounded non-ignored new
//! files. Only local preparation races retry, before any send. Both hosts must preserve the memory floor;
//! prefer hosts with headroom and offer the peer first when both qualify. Release timed before queueing.
//!
//! One chunk, one admission: `<leo-check> leoctl acquire --any-host <remote>,<this>` (or `--hosts <one>`)
//! `--timed none --timeout S --duration D -- <leo-check> placed-share ...` ([`crate::share::placed_share`] verifies
//! the grant, then runs the tests here or there). One process per selected name, serially, so a memory refusal
//! leaves no fixtures behind and does not cost the remaining tests. A run that may have started and ends without
//! its results is stopped (the remote stop confirmed or not, reported) and fails. Exit codes: 0 all passed or
//! ignored as expected; 101 a test or process failed; 75 not admitted or refused (including a memory refusal
//! with no other problem); 2 a usage error; 128+n on signal n; 124 an expired duration without results; 1 otherwise
//! (a build or listing error, a lost or broken run, coverage that does not match the selection).
//!
//! Work dir: `<workspace>/target/gpu-test/<UTC stamp>-<pid>/` (the plan, the events, `acquire.log`, `report.txt`,
//! `gpu-results.json`).

mod eligibility;
mod prep;
use crate::capture;
use crate::dispatch::{self, ChunkEnd, Verdict};
use crate::logfile::Outcome;
use crate::manifest::{self, Binary, Manifest};
use crate::plan::{self, Costs, Unit};
use crate::reconcile;
use crate::run::{Ran, Spec};
use crate::share::{LocalPlan, PlacedPlan, SharePlan, read_events};
use crate::stage::{self, Peer, PeerCheck};
use crate::util::{HashCache, unix_now};
use eligibility::{Placement, Sample};
use leo_paths::config::{Host, Hosts};
use leo_paths::host::{
    install_signals, owns_addr, signal_pending, status_code, utc_stamp, write_atomic_synced,
};
use leo_paths::install::Install;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const USAGE: &str = "usage: tools/gpu-test.sh [--host NAME] [--timeout S] -p PACKAGE (--lib | --test NAME) \
                         [FILTER] [-- [FILTER...] [--exact] [--skip NAME] [--nocapture] [--show-output] \
                         [--test-threads N]]\n       tools/gpu-test.sh --eligibility DIR...\n\
                         Use --host only for inputs that exist on one host; ignored tests require check-long or an explicit lease.";
pub const PASS: &str = "gpu-test: running here without admission: ";
pub const CLOSED: &str = "gpu-test: not run: ";
/// The admission wait without `--timeout`, seconds.
pub const DEFAULT_TIMEOUT: u64 = 1800;
/// The longest admission wait `--timeout` takes, seconds (a day).
pub const MAX_TIMEOUT: u64 = 86_400;
/// How long a signalled run waits for acquire after SIGTERM before SIGKILL.
const KILL_AFTER: Duration = Duration::from_secs(20);

/// The test target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    Lib,
    Test(String),
}

/// A parsed request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub host: Option<String>,
    pub timeout: u64,
    pub package: String,
    pub target: Target,
    /// The libtest arguments that select tests: filters, `--exact`, `--skip NAME`.
    pub select: Vec<String>,
    /// Whether any filter or skip was given, rather than selecting the whole target.
    pub filtered: bool,
    /// The libtest arguments that shape a run without selecting: `--nocapture`, `--show-output`, `--test-threads N`.
    pub run_extra: Vec<String>,
    /// The user's `cargo test` arguments as given (without `--host` and `--timeout`).
    pub cargo_args: Vec<String>,
}

impl Request {
    /// `cargo test` with the user's arguments, as given: the command run without admission.
    pub fn cargo_argv(&self) -> Vec<String> {
        std::iter::once("test".to_string())
            .chain(self.cargo_args.iter().cloned())
            .collect()
    }

    /// The cargo selection of the target: `test --locked -p P --lib|--test NAME`.
    pub fn cargo_select(&self) -> Vec<String> {
        let mut v: Vec<String> = ["test", "--locked", "-p", &self.package]
            .iter()
            .map(|s| s.to_string())
            .collect();
        match &self.target {
            Target::Lib => v.push("--lib".into()),
            Target::Test(n) => v.extend(["--test".to_string(), n.clone()]),
        }
        v
    }

    /// Exact listed names even for an unfiltered request (no names: the whole target), then shaping arguments.
    pub fn run_args(&self, names: &[String]) -> Vec<String> {
        let mut args = crate::run::exact_args((!names.is_empty()).then_some(names));
        args.extend(self.run_extra.iter().cloned());
        args
    }

    /// The listing already applied every filter. Run each name exactly once, including ignored names
    /// (without `--ignored`, so libtest records them as ignored). Both hosts run this same vector.
    fn processes(&self, m: &Manifest, est: f64) -> (Vec<Unit>, Vec<Spec>) {
        let b = &m.binaries[0];
        let cost = est / b.tests.iter().filter(|t| !t.ignored).count().max(1) as f64;
        b.tests
            .iter()
            .map(|t| {
                let unit = Unit {
                    id: format!("{}#{}", b.key, t.name),
                    key: b.key.clone(),
                    group: Some(t.name.clone()),
                    tests: vec![t.clone()],
                    cost: if t.ignored { 0.0 } else { cost },
                    bytes: 0,
                    pin: None,
                    doc: false,
                };
                let args = self.run_args(std::slice::from_ref(&t.name));
                let spec = dispatch::local_spec_with_args(m, &unit, args);
                (unit, spec)
            })
            .unzip()
    }

    fn purpose(&self) -> String {
        let s = format!("gpu-test: {}", self.cargo_args.join(" "));
        s.chars().take(200).collect()
    }
}

/// Some(128+n) after signal n reached this process, with a line naming the step it ended in (the step's own children,
/// waited for, are gone by then: cargo and the listing run to their end or with the terminal's signal).
fn interrupted(step: &str) -> Option<i32> {
    let s = signal_pending();
    (s != 0).then(|| {
        eprintln!("gpu-test: interrupted by signal {s} while {step}: nothing queued or run");
        128 + s
    })
}

/// Parses the arguments of `leo-check test` (module doc). Err: the usage error.
pub fn parse(args: &[String]) -> Result<Request, String> {
    let mut host = None;
    let mut timeout = None;
    let mut package = None;
    let mut target: Option<Target> = None;
    let mut select = Vec::new();
    let mut filtered = false;
    let mut run_extra = Vec::new();
    let mut cargo_args = Vec::new();
    let mut it = args.iter().peekable();
    // `--name value` or `--name=value`
    fn value<'a>(
        a: &str,
        name: &str,
        it: &mut std::iter::Peekable<std::slice::Iter<'a, String>>,
    ) -> Result<Option<String>, String> {
        if a == name {
            return it
                .next()
                .cloned()
                .map(Some)
                .ok_or_else(|| format!("{name} needs a value"));
        }
        Ok(a.strip_prefix(&format!("{name}=")).map(String::from))
    }
    let once = |slot: &mut Option<String>, v: String, what: &str| -> Result<(), String> {
        if slot.replace(v).is_some() {
            return Err(format!("{what} given twice"));
        }
        Ok(())
    };
    let mut cargo_filter = false;
    while let Some(a) = it.next() {
        let a = a.as_str();
        if a == "--" {
            cargo_args.push(a.to_string());
            break;
        }
        if let Some(v) = value(a, "--host", &mut it)? {
            once(&mut host, v, "--host")?;
            continue;
        }
        if let Some(v) = value(a, "--timeout", &mut it)? {
            let s: u64 = v
                .parse()
                .ok()
                .filter(|s| (1..=MAX_TIMEOUT).contains(s))
                .ok_or_else(|| format!("--timeout {v}: seconds, 1 to {MAX_TIMEOUT}"))?;
            if timeout.replace(s).is_some() {
                return Err("--timeout given twice".into());
            }
            continue;
        }
        cargo_args.push(a.to_string());
        let pkg = if a == "-p" || a == "--package" {
            let v = it.next().cloned().ok_or(format!("{a} needs a value"))?;
            cargo_args.push(v.clone());
            Some(v)
        } else {
            a.strip_prefix("--package=")
                .or_else(|| a.strip_prefix("-p").filter(|s| !s.is_empty()))
                .map(String::from)
        };
        if let Some(p) = pkg {
            once(&mut package, p, "-p/--package")?;
            continue;
        }
        let tgt = if a == "--lib" {
            Some(Target::Lib)
        } else if a == "--test" {
            let n = it.next().cloned().ok_or("--test needs a target name")?;
            cargo_args.push(n.clone());
            Some(Target::Test(n))
        } else {
            a.strip_prefix("--test=").map(|n| Target::Test(n.into()))
        };
        if let Some(t) = tgt {
            if target.replace(t).is_some() {
                return Err("one test target: --lib or --test NAME, once".into());
            }
            continue;
        }
        if a == "--locked" {
            continue;
        }
        if a.starts_with('-') {
            return Err(format!(
                "{a}: not supported here (one package, one test target, filters)"
            ));
        }
        if cargo_filter {
            return Err(format!(
                "{a}: cargo takes one filter before `--`; give more after it"
            ));
        }
        cargo_filter = true;
        filtered = true;
        select.push(a.to_string());
    }
    // after `--`: libtest's arguments
    while let Some(a) = it.next() {
        let a = a.as_str();
        cargo_args.push(a.to_string());
        match a {
            "--exact" => select.push(a.into()),
            "--nocapture" | "--show-output" => run_extra.push(a.into()),
            "--skip" | "--test-threads" => {
                let v = it.next().ok_or(format!("{a} needs a value"))?;
                cargo_args.push(v.clone());
                if a == "--skip" {
                    filtered = true;
                    select.extend([a.to_string(), v.clone()]);
                } else {
                    run_extra.extend([a.to_string(), v.clone()]);
                }
            }
            _ if a.starts_with("--skip=") => {
                filtered = true;
                select.push(a.into());
            }
            _ if a.starts_with("--test-threads=") => run_extra.push(a.into()),
            "--ignored" | "--include-ignored" => {
                return Err(format!(
                    "{a}: ignored tests require tools/check-long.sh or an explicit lease; a test name alone \
                     cannot distinguish one-host checks from two-host or timed tests"
                ));
            }
            _ if a.starts_with('-') => {
                return Err(format!(
                    "{a}: not supported here (it would change the results' record)"
                ));
            }
            _ => {
                filtered = true;
                select.push(a.into());
            }
        }
    }
    let package = package.ok_or("name the package: -p PACKAGE")?;
    let target = target.ok_or("name one test target: --lib or --test NAME")?;
    Ok(Request {
        host,
        timeout: timeout.unwrap_or(DEFAULT_TIMEOUT),
        package,
        target,
        select,
        filtered,
        run_extra,
        cargo_args,
    })
}

/// The gate's decision.
#[derive(Debug)]
pub enum Gate {
    /// Run `cargo test` unchanged here (why).
    Pass(String),
    /// Fail closed, nothing run (why).
    Closed(String),
    /// Queue through the admission: the configuration, this host being its lock host.
    Admit(Box<Hosts>),
}

/// What the gate reads, for a test to substitute.
pub struct Probe<'a> {
    /// `LEO_LEASE` is set.
    pub lease: bool,
    /// Under `leoctl acquire` (the timed marker, and timed.lock held exclusively).
    pub under_acquire: bool,
    /// `leoctl --json lease verify`'s output (only asked when `lease`).
    pub verify: &'a dyn Fn() -> Result<String, String>,
    /// `leoctl --json status`'s output.
    pub status: &'a dyn Fn() -> Result<String, String>,
    pub config: &'a dyn Fn() -> Result<Hosts, String>,
    pub owns: &'a dyn Fn(&str) -> bool,
}

/// The gate (module doc) over `p`, for request `req`.
pub fn gate(req: &Request, p: &Probe) -> Gate {
    gate_for(req.host.as_deref(), p)
}

fn gate_for(pin: Option<&str>, p: &Probe) -> Gate {
    if p.lease {
        let ev = (p.verify)().and_then(|o| crate::share::lease_event(&o));
        return match ev {
            Ok(ev) => {
                let here = ev["host"].as_str().unwrap_or_default().to_string();
                let held = ev["hosts"]
                    .as_array()
                    .is_some_and(|h| h.iter().any(|h| h.as_str() == Some(&here)));
                if here.is_empty() || !held {
                    Gate::Closed(format!(
                        "nested under a lease that does not hold this host (hosts {} on {})",
                        ev["hosts"], ev["host"]
                    ))
                } else if let Some(want) = pin.filter(|name| *name != here) {
                    Gate::Closed(format!(
                        "--host {want} under an enclosing lease of this host {here}: it would run here"
                    ))
                } else {
                    Gate::Pass(format!(
                        "nested under the enclosing grant, which holds this host {here} (LEO_LEASE)"
                    ))
                }
            }
            Err(e) => Gate::Closed(format!(
                "nested under a lease (LEO_LEASE) that does not verify: {e}"
            )),
        };
    }
    let status = match (p.status)() {
        Ok(s) => s,
        Err(e) => return Gate::Closed(format!("leoctl status: {e}")),
    };
    match dispatch::epoch_verdict(&status) {
        Verdict::Fail(w) => Gate::Closed(w),
        Verdict::Fallback(why) => {
            let Some(want) = pin else {
                return Gate::Pass(why);
            };
            // the request names a host: it runs here only when this is that host
            match (p.config)() {
                Ok(cfg) => match cfg.hosts.iter().find(|h| (p.owns)(&h.addr)) {
                    Some(h) if h.name == want => Gate::Pass(why),
                    Some(h) => {
                        Gate::Closed(format!("--host {want}, but this is {} and {why}", h.name))
                    }
                    None => Gate::Closed(format!(
                        "--host {want}, but leo.toml names no host this Mac owns"
                    )),
                },
                Err(e) => Gate::Closed(format!("--host {want}: leo.toml: {e}")),
            }
        }
        Verdict::Go(()) => {
            if p.under_acquire {
                return Gate::Closed(
                    "under leoctl acquire with a committed epoch but no lease to verify (LEO_LEASE unset)".into(),
                );
            }
            let cfg = match (p.config)() {
                Ok(c) => c,
                Err(e) => return Gate::Closed(format!("leo.toml: {e}")),
            };
            let lock = cfg.lock();
            if !(p.owns)(&lock.addr) {
                return Gate::Closed(format!(
                    "this host is not leo.toml's lock_host {} ({}): run it there",
                    lock.name, lock.addr
                ));
            }
            if let Some(h) = pin
                && cfg.host(h).is_none()
            {
                return Gate::Closed(format!("--host {h}: leo.toml has no such host"));
            }
            Gate::Admit(Box::new(cfg))
        }
    }
}

/// Focused status and local verification must use the same client as admission, not PATH.
pub(crate) fn ctl(args: &[&str]) -> Result<String, String> {
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let out = Command::new(me)
        .args(["leoctl", "--json"])
        .args(args)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!(
            "{} exited {:?}: {}",
            args.join(" "),
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    String::from_utf8(out.stdout).map_err(|e| e.to_string())
}

fn probe_gate(paths: &leo_paths::Paths, pin: Option<&str>) -> Gate {
    gate_for(
        pin,
        &Probe {
            lease: std::env::var_os("LEO_LEASE").is_some(),
            under_acquire: std::env::var("LEO_TIMED_LOCK").is_ok_and(|v| v == "held")
                && dispatch::held_exclusively(&paths.timed_lock()),
            verify: &|| ctl(&["lease", "verify"]),
            status: &|| ctl(&["status"]),
            config: &|| Hosts::load(paths.config_file()),
            owns: &owns_addr,
        },
    )
}

/// `leo-check test <args>`: the gate, then cargo unchanged or the admitted run. Returns the exit code.
pub fn test(args: &[String]) -> i32 {
    install_signals();
    if args.first().is_some_and(|a| a == "--eligibility") {
        return match eligibility::roots(args) {
            Ok(dirs) => eligibility::explain(dirs),
            Err(e) => {
                eprintln!("gpu-test: {e}\n{USAGE}");
                2
            }
        };
    }
    let req = match parse(args) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("gpu-test: {e}\n{USAGE}");
            return 2;
        }
    };
    let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let paths = match leo_paths::Paths::from_env() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{CLOSED}{e}");
            return dispatch::EXIT_CLOSED;
        }
    };
    let timed = match prep::enter(&paths) {
        Ok(guard) => guard,
        Err(e) => {
            if let Some(code) = interrupted("waiting for the timed lock") {
                return code;
            }
            eprintln!("{CLOSED}{e}");
            return dispatch::EXIT_CLOSED;
        }
    };
    match probe_gate(&paths, req.host.as_deref()) {
        Gate::Pass(why) => {
            let here = Hosts::load(paths.config_file())
                .ok()
                .and_then(|cfg| cfg.hosts.into_iter().find(|h| owns_addr(&h.addr)))
                .map(|h| h.name)
                .unwrap_or_else(leo_paths::host::hostname);
            eprintln!("{PASS}{why}; running on {here}");
            dispatch::pass_through(&req.cargo_argv(), &ws)
        }
        Gate::Closed(why) => {
            eprintln!("{CLOSED}{why}");
            dispatch::EXIT_CLOSED
        }
        Gate::Admit(cfg) => match timed {
            Some(guard) => admitted(&req, &cfg, &paths, &ws, guard),
            None => {
                eprintln!("{CLOSED}epoch changed before preparation: no shared timed lock");
                dispatch::EXIT_CLOSED
            }
        },
    }
}

/// The remote host's part, once staged.
struct Remote {
    peer: Peer,
    self_sha: String,
    plan: SharePlan,
}

impl Remote {
    fn discard(&self) {
        if let Err(e) = stage::clean_run(&self.peer, &self.self_sha, &self.plan.key, &self.plan.run)
        {
            eprintln!(
                "gpu-test: could not clean unqueued run on {}: {e}",
                self.peer.name
            );
        }
    }
}

fn peer_host(cfg: &Hosts) -> (Option<&Host>, Sample) {
    if let Some(&h) = cfg.remotes().first() {
        return (Some(h), Sample::new(&h.name, None));
    }
    let other = cfg.hosts.iter().find(|h| h.name != cfg.lock_host);
    let mut sample = Sample::new(other.map_or("peer", |h| &h.name), None);
    sample.reasons.push(
        if other.is_some() {
            "no ssh alias"
        } else {
            "no peer configured"
        }
        .into(),
    );
    (None, sample)
}

pub(crate) fn read_install(paths: &leo_paths::Paths) -> Result<Install, String> {
    std::fs::read_to_string(paths.install_record())
        .map_err(|e| e.to_string())
        .and_then(|t| Install::parse(&t).map_err(|e| e.to_string()))
        .map_err(|e| format!("this host's sync record: {e}"))
}

pub(crate) fn verdict<T>(v: Verdict<T>) -> Result<T, String> {
    match v {
        Verdict::Go(value) => Ok(value),
        Verdict::Fallback(e) | Verdict::Fail(e) => Err(e),
    }
}

pub(crate) fn probe_peer(h: &Host, sha: &str, install: &Install) -> Result<Peer, String> {
    match stage::probe(h, sha, install) {
        PeerCheck::Ok(p) => Ok(p),
        PeerCheck::Fallback(w) | PeerCheck::Fail(w) => Err(w),
    }
}

// A Rust string in __const can run straight into unrelated literals. Leave the full findings to `audit`.
fn audit_reasons(mut findings: Vec<String>, roots: &[PathBuf]) -> String {
    let mut embedded = false;
    for finding in &mut findings {
        let Some((_, path)) = finding.split_once(" holds the workspace path: ") else {
            continue;
        };
        embedded = true;
        let suffix = roots
            .iter()
            .find_map(|root| path.strip_prefix(root.to_string_lossy().as_ref()))
            .unwrap_or(path);
        if let Some((end, _)) = suffix.char_indices().nth(32) {
            finding.truncate(finding.len() - suffix.len() + end);
            finding.push('…');
        }
    }
    if embedded {
        findings.dedup();
        findings.push("an embedded build path pins the whole executable; see docs/check-performance.md §4, Audit".into());
    }
    findings.join("; ")
}

/// Keeps the cache protected between the verified inventory and publication, never into admission.
struct Preflight {
    peer: Peer,
    fixtures: Vec<stage::Fixture>,
    inv: crate::remote::Inventory,
    roots: Vec<PathBuf>,
    _guard: leo_lock::LeaseFd,
}

impl Preflight {
    fn inspect(
        ctx: &Focus,
        h: &Host,
        paths: &leo_paths::Paths,
        hashes: &mut HashCache,
        sample: &mut Sample,
        local_pin: bool,
    ) -> Option<Self> {
        let roots = dispatch::ws_roots(&ctx.ws, &ctx.manifest);
        let own = crate::audit::audit_file(&ctx.me, &roots);
        if !own.is_empty() {
            sample.reasons.push(format!(
                "leo-check itself fails the audit: {}",
                audit_reasons(own, &roots)
            ));
        }
        let fixtures = sample
            .record(stage::fixtures(&ctx.ws, paths.data_dir(), hashes))
            .unwrap_or_default();
        let b = &ctx.manifest.binaries[0];
        let bins = sample.record(ctx.inputs.bins());
        let local = sample.record(read_install(paths))?;
        sample.record(verdict(dispatch::recorded_install_verdict(&local, hashes)));
        let guard = sample.record(stage::cache::preparing(paths))?;
        let peer = sample.record(probe_peer(h, &ctx.sha, &local))?;
        let findings = dispatch::binary_findings(b, &roots, &peer);
        if !findings.is_empty() {
            sample.reasons.push(format!(
                "the audit keeps {} here: {}",
                b.key,
                audit_reasons(findings, &roots)
            ));
        }
        // A build-host pin is diagnostic only. Never install a helper or refresh peer caches for it.
        let ready = match &bins {
            Some(bins) if sample.eligible() && !local_pin => dispatch::Ready::Focus {
                base: &ctx.base,
                bins,
            },
            _ => dispatch::Ready::Explain,
        };
        let inv = sample.record(ready.inspect(&peer, &ctx.me, &ctx.sha, &ctx.ws, &fixtures))?;
        sample.bytes = Some(inv.available_bytes);
        sample.record(verdict(dispatch::check_inventory(
            &peer, &fixtures, &inv, ready,
        )))?;
        Some(Self {
            peer,
            fixtures,
            inv,
            roots,
            _guard: guard,
        })
    }

    fn publish(self, ctx: &Focus, hashes: &mut HashCache) -> Result<(Remote, u64), String> {
        let t0 = Instant::now();
        let staged = dispatch::Staging {
            peer: &self.peer,
            inv: &self.inv,
            fixtures: &self.fixtures,
            ws: &ctx.ws,
            manifest: &ctx.manifest,
            roots: &self.roots,
            base: &ctx.base,
            inputs: &ctx.inputs,
            routine: None,
            focused: true,
            self_sha: &ctx.sha,
        }
        .stage(hashes, std::slice::from_ref(&ctx.specs), &mut |s| {
            eprintln!("{s}")
        })
        .map_err(|e| format!("staging failed: {e}"))?;
        eprintln!(
            "gpu-test: staged for {} ({:.1} MB in {:.1} s, capture {:.1} s)",
            self.peer.name,
            staged.bytes as f64 / 1e6,
            t0.elapsed().as_secs_f64(),
            staged.capture_secs
        );
        let plan = dispatch::share_plan(
            &self.peer,
            &staged.key,
            &staged.run_id,
            &ctx.sha,
            vec![ctx.duration],
            &ctx.local,
        );
        Ok((
            Remote {
                peer: self.peer,
                self_sha: ctx.sha.clone(),
                plan,
            },
            staged.available_bytes,
        ))
    }
}

/// The focused run's facts.
struct Focus {
    ws: PathBuf,
    me: PathBuf,
    sha: String,
    base: Vec<stage::TreeFile>,
    inputs: dispatch::BuildInputs,
    local: String,
    manifest: Manifest,
    units: Vec<Unit>,
    specs: Vec<Spec>,
    duration: u64,
}

/// The selected tests of `b` (its own `--list` with the selection arguments, as cargo runs it): all, then ignored.
fn list_selected(b: &Binary, select: &[String]) -> Result<Vec<manifest::Test>, String> {
    let list = |ignored: bool| -> Result<Vec<String>, String> {
        let mut c = Command::new(&b.exe);
        c.args(["--list", "--format", "terse"]).args(select);
        if ignored {
            c.arg("--ignored");
        }
        let o = c
            .env_clear()
            .envs(&b.env)
            .current_dir(&b.cwd)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("{}: {e}", b.exe.display()))?;
        if !o.status.success() {
            return Err(format!(
                "{} --list exited {:?}: {}",
                b.key,
                o.status.code(),
                String::from_utf8_lossy(&o.stderr).trim()
            ));
        }
        manifest::parse_terse(&String::from_utf8_lossy(&o.stdout))
            .map_err(|e| format!("{}: {e}", b.key))
    };
    manifest::tests_of(&list(false)?, &list(true)?, &b.key)
}

/// The estimated seconds of `selected` tests of `b`: its measured time scaled to the share it runs, else
/// [`plan::DEFAULT_TEST_SECS`] per test (*estimates*).
pub fn estimate(costs: &Costs, b: &Binary, selected: &[manifest::Test]) -> f64 {
    let runnable = |t: &[manifest::Test]| t.iter().filter(|t| !t.ignored).count() as f64;
    let n = runnable(selected);
    match costs.binaries.get(&b.key) {
        Some(c) if runnable(&b.tests) > 0.0 => c.secs * n / runnable(&b.tests),
        _ => plan::DEFAULT_TEST_SECS * n,
    }
}

/// Keep failures distinct from a refusal, even in a mixed selection. A broken session's own exit
/// takes precedence; its delivered processes are still reported against their individual units.
fn results(
    manifest: &Manifest,
    units: &[Unit],
    host: &str,
    rans: &[Ran],
    rep: &mut crate::report::Report,
) -> (Vec<reconcile::Result>, i32) {
    let by_id: BTreeMap<_, _> = units.iter().map(|u| (&u.id, u)).collect();
    let mut res = Vec::new();
    let mut exits = Vec::new();
    let mut failed = false;
    let mut invalid = false;
    for r in rans {
        let Some(u) = by_id.get(&r.proc.unit) else {
            rep.push(format!("gpu-test: unknown unit {}", r.proc.unit));
            invalid = true;
            continue;
        };
        let name = &u.tests[0].name;
        let mut refused = false;
        match &r.records {
            Ok(v) => {
                for x in v {
                    if &x.name != name {
                        rep.push(format!(
                            "gpu-test: {} reported another test: {}",
                            u.id, x.name
                        ));
                        invalid = true;
                    }
                    if x.outcome == Outcome::Refused {
                        if r.proc.code != leo_lock::test_gpu::REFUSED
                            || v.len() != 1
                            || &x.name != name
                            || u.tests[0].ignored
                            || x.msg.as_ref().is_none_or(|s| s.is_empty())
                        {
                            rep.push(format!("gpu-test: invalid memory refusal for {}", u.id));
                            invalid = true;
                            continue;
                        }
                        refused = true;
                    }
                    res.push(reconcile::Result {
                        host: host.into(),
                        key: u.key.clone(),
                        name: x.name.clone(),
                        outcome: x.outcome,
                    });
                }
            }
            Err(e) => {
                rep.push(format!(
                    "gpu-test: {}: its logfile does not parse: {e}",
                    u.id
                ));
                invalid = true;
            }
        }
        failed |= r.proc.code != 0 && !refused;
        exits.push(reconcile::Exit {
            host: host.into(),
            key: u.key.clone(),
            unit: u.id.clone(),
            names: vec![name.clone()],
            code: r.proc.code,
        });
    }
    let cov = reconcile::reconcile(&dispatch::expected(manifest), &res, &exits);
    rep.lines.extend(cov.lines());
    let code = if failed || !cov.failed.is_empty() {
        101
    } else if invalid || !cov.accounted_for() {
        1
    } else if !cov.refused.is_empty() {
        leo_lock::test_gpu::REFUSED
    } else {
        0
    };
    (res, code)
}

fn snapshot(
    ws: &Path,
    hashes: &mut HashCache,
) -> Result<(capture::Capture, PathBuf, String), String> {
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let sha = hashes
        .sha256(&me)
        .map_err(|e| format!("{}: {e}", me.display()))?;
    let owner = capture::Capture::new(ws)?;
    let copy = owner
        .file(&me, Path::new("leo-check"), &sha, true)
        .map_err(|e| e.to_string())?;
    Ok((owner, copy, sha))
}

fn admitted(
    req: &Request,
    cfg: &Hosts,
    paths: &leo_paths::Paths,
    ws: &Path,
    timed: leo_lock::LeaseFd,
) -> i32 {
    let mut hashes = HashCache::open(Some(paths.cache_dir().join("check/hashes.json")));
    // Keep this executable alive through admission, dispatch and cleanup even if Cargo replaces it.
    let (_owner, me, sha) = match snapshot(ws, &mut hashes) {
        Ok(snapshot) => snapshot,
        Err(e) => {
            eprintln!("{CLOSED}this executable: {e}");
            return dispatch::EXIT_CLOSED;
        }
    };
    let local = cfg.lock().clone();
    let stamp = utc_stamp(unix_now() as i64);
    let work = ws
        .join("target/gpu-test")
        .join(format!("{stamp}-{}", std::process::id()));
    // its own dir, private: the plan and the capture records hold the tests' environment
    let made = std::fs::create_dir_all(work.parent().unwrap()).and_then(|()| {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new().mode(0o700).create(&work)
    });
    if let Err(e) = made {
        eprintln!("gpu-test: {}: {e}", work.display());
        return 1;
    }
    let (remote_host, mut peer) = peer_host(cfg);
    let base = remote_host
        .and_then(|h| {
            peer.record(
                capture::before_build(
                    ws,
                    &mut hashes,
                    &format!("gpu-test: pre-build inventory for {}", h.name),
                    true,
                )
                .map_err(|e| format!("pre-build inventory: {e}")),
            )
        })
        .unwrap_or_default();
    if let Some(code) = interrupted("taking the pre-build inventory") {
        return code;
    }
    // the target, as cargo builds and runs it
    let built = dispatch::cargo_tests(
        ws,
        &req.cargo_select(),
        &[],
        &work,
        &me,
        remote_host.map(|_| &mut hashes),
    );
    let _ = std::fs::remove_dir_all(work.join("capture"));
    if let Some(code) = interrupted("building") {
        return code;
    }
    let (arts, caps, inputs) = match built {
        Ok(x) => x,
        Err(e) => {
            eprintln!("gpu-test: {e}");
            // a build that failed exits as `cargo test` does
            return if e.starts_with("cargo test --no-run exited Some(101)") {
                101
            } else {
                1
            };
        }
    };
    let full = match Manifest::build(&arts, &caps, Vec::new()) {
        Ok(m) if m.binaries.len() == 1 => m,
        Ok(m) => {
            eprintln!(
                "gpu-test: cargo built {} test executables for one target",
                m.binaries.len()
            );
            return 1;
        }
        Err(e) => {
            eprintln!("gpu-test: the test manifest: {e}");
            return 1;
        }
    };
    let b = &full.binaries[0];
    let listed = list_selected(b, &req.select);
    if let Some(code) = interrupted("listing") {
        return code;
    }
    let tests = match listed {
        Ok(t) => t,
        Err(e) => {
            eprintln!("gpu-test: {e}");
            return 1;
        }
    };
    if tests.is_empty() {
        eprintln!("gpu-test: no test of {} matches: nothing to run", b.key);
        return 0;
    }
    let costs = crate::util::check_cache()
        .map(|c| Costs::load(&c.join("costs.json")))
        .unwrap_or_default();
    let est = estimate(&costs, b, &tests);
    let manifest = Manifest {
        binaries: vec![Binary { tests, ..b.clone() }],
        doctests: Vec::new(),
    };
    let (units, specs) = req.processes(&manifest, est);
    let ctx = Focus {
        ws: ws.to_path_buf(),
        me: me.clone(),
        sha,
        base,
        inputs,
        local: local.name.clone(),
        manifest,
        units,
        specs,
        duration: plan::duration(est),
    };
    eprintln!(
        "gpu-test: {} tests of {} selected{} (~{:.0} s estimated)",
        ctx.units.len(),
        b.key,
        if req.filtered { "" } else { " (whole target)" },
        est
    );
    let pin = req.host.as_deref();
    let inspected = remote_host.and_then(|h| {
        Preflight::inspect(
            &ctx,
            h,
            paths,
            &mut hashes,
            &mut peer,
            pin == Some(&local.name),
        )
    });
    let mut here = Sample::new(&local.name, Some(crate::remote::available_bytes()));
    let mut remote = None;
    if let Some(preflight) =
        inspected.filter(|_| Placement::choose(&peer, &here, pin).peer.candidate())
    {
        // Publication consumes the preparation guard. Pruning is best effort, still under timed.
        if let Some((run, bytes)) = peer.record(preflight.publish(&ctx, &mut hashes)) {
            peer.bytes = Some(bytes);
            stage::cache::prune_if_alone(paths, &run.peer, &ctx.sha);
            remote = Some(run);
        }
        here.bytes = Some(crate::remote::available_bytes());
    }
    hashes.save();
    let decision = Placement::choose(&peer, &here, pin);
    if !decision.peer.candidate()
        && let Some(run) = remote.take()
    {
        run.discard();
    }
    let candidates = decision.candidates();
    let mut intro = decision.preflight();
    if candidates.is_empty() {
        let why = pin.map_or_else(
            || "no eligible host".into(),
            |h| format!("--host {h}: not eligible"),
        );
        intro.push(format!("{CLOSED}{why}; nothing queued"));
        intro.push(format!("gpu-test: work dir {}", work.display()));
        eprint!("{}", intro.text());
        let _ = std::fs::write(work.join("report.txt"), intro.text());
        return interrupted("preparing").unwrap_or(dispatch::EXIT_CLOSED);
    }
    let placed = PlacedPlan {
        local: LocalPlan {
            host: local.name.clone(),
            units: if decision.local.candidate() {
                ctx.specs
            } else {
                Vec::new()
            },
        },
        remote: remote.as_ref().map(|r| r.plan.clone()),
    };
    let plan_path = work.join("placed.json");
    if let Err(e) = write_atomic_synced(&plan_path, &serde_json::to_vec(&placed).unwrap()) {
        if let Some(r) = &remote {
            r.discard();
        }
        eprintln!("gpu-test: {}: {e}", plan_path.display());
        return 1;
    }
    // Never queue while holding timed: an older exclusive ticket may be waiting for us.
    drop(timed);
    let events = work.join("placed.events");
    let log = work.join("acquire.log");
    let argv = acquire_argv(req, &me, &candidates, ctx.duration, &plan_path, &events);
    intro.push(format!(
        "gpu-test: queueing for {} (timed none, --timeout {} s, --duration {} s)",
        candidates.join(" or "),
        req.timeout,
        ctx.duration
    ));
    eprint!("{}", intro.text());
    if let Some(code) = interrupted("queueing") {
        let _ = std::fs::remove_file(&plan_path);
        // staged, never queued: nothing of it runs there
        if let Some(r) = &remote {
            r.discard();
        }
        return code;
    }
    let t0 = unix_now();
    let limit = Duration::from_secs(req.timeout.saturating_add(ctx.duration).saturating_add(120));
    let Streamed { code, sig, killed } = run_streamed(&argv, &log, limit);
    // the plan holds the tests' environment: kept only while the run needs it
    let _ = std::fs::remove_file(&plan_path);
    let ev = read_events(&events);
    let placed_on = ev
        .as_ref()
        .ok()
        .and_then(|v| v.iter().find(|e| e["event"] == "placed"))
        .and_then(|e| e["host"].as_str().map(String::from));
    let waited = ev
        .as_ref()
        .ok()
        .and_then(|v| v.iter().find(|e| e["event"] == "admitted"))
        .and_then(|e| e["t"].as_f64())
        .map(|a| (a - t0).max(0.0));
    let log_text = std::fs::read_to_string(&log).unwrap_or_default();
    let end = dispatch::classify(ev, &ctx.units, code, &log_text);
    let mut rep = crate::report::Report::default();
    if let (Some(h), Some(w)) = (&placed_on, waited) {
        rep.push(decision.placed(h, w));
    }
    // the stop of a run that may have started on the remote host and did not deliver its results (also when where it
    // ran is unknown). Its result: whether the remote host was never involved (else the run's dir stays there, stop
    // fence included: a late session that already claimed the grant then finds the fence and runs nothing)
    let stop_remote = |rep: &mut crate::report::Report| -> bool {
        let Some(r) = &remote else {
            return true;
        };
        if placed_on.as_ref().is_some_and(|h| *h != r.peer.name) {
            return true;
        }
        let h = &r.peer.name;
        rep.push(
            match stage::stop(&r.peer, &r.self_sha, &r.plan.key, &r.plan.run, 0) {
                Ok(()) => format!("gpu-test: its stop on {h} is confirmed"),
                Err(left) => format!("gpu-test: its stop on {h} is UNCONFIRMED ({left})"),
            },
        );
        false
    };
    // whether nothing of this run can start or run on the remote host any more, without a fence: it delivered its
    // results (its session ended after `done`), or it never launched there and acquire, which held the only grant
    // that could launch it, ended by itself (not killed: its command cannot outlive it)
    let mut settled = !killed;
    let host = placed_on.clone().unwrap_or_else(|| local.name.clone());
    let done = matches!(end, ChunkEnd::Done(_));
    let (rans, mut exit) = match end {
        ChunkEnd::Done(rans) => (rans, 0),
        ChunkEnd::NotAdmitted(why) => {
            rep.push(format!(
                "{CLOSED}not admitted within {} s ({why})",
                req.timeout
            ));
            (Vec::new(), dispatch::EXIT_CLOSED)
        }
        ChunkEnd::Refused(why) => {
            rep.push(format!("{CLOSED}refused before anything ran ({why})"));
            (Vec::new(), dispatch::EXIT_CLOSED)
        }
        ChunkEnd::Lost(why) => {
            rep.push(format!(
                "gpu-test: the run on {host} was lost ({why}); not retried"
            ));
            settled &= stop_remote(&mut rep);
            (Vec::new(), 1)
        }
        ChunkEnd::Broken { why, delivered } => {
            rep.push(format!(
                "gpu-test: the run on {host} ended without its results ({why}); not retried"
            ));
            settled &= stop_remote(&mut rep);
            (delivered, 1)
        }
        ChunkEnd::Unknown(why) => {
            rep.push(format!(
                "gpu-test: the run on {host} is in an unknown state ({why}); not retried"
            ));
            settled &= stop_remote(&mut rep);
            (Vec::new(), 1)
        }
    };
    let launched = exit != dispatch::EXIT_CLOSED || !rans.is_empty();
    if !launched {
        rep.push("coverage: none: no test ran (nothing was launched)");
    }
    if launched {
        let (res, result_code) = results(&ctx.manifest, &ctx.units, &host, &rans, &mut rep);
        if res.iter().any(|r| r.outcome == Outcome::Refused) {
            rep.push(format!("gpu-test: memory refusal on {host}; preflight {}. No retry; --host is a deliberate pin for a new attempt only.",decision.other(&host).reading()));
        }
        let _ = write_atomic_synced(
            &work.join("gpu-results.json"),
            &serde_json::to_vec(&res).unwrap(),
        );
        if exit == 0 {
            exit = result_code;
        }
    }
    if sig != 0 {
        rep.push(format!("gpu-test: interrupted by signal {sig}"));
    } else if !done && code == EXIT_DURATION {
        rep.push(format!(
            "gpu-test: acquire's --duration {} s ran out (exit {EXIT_DURATION})",
            ctx.duration
        ));
    }
    exit = final_exit(exit, code, done, sig);
    // this run's own dir on the remote host once nothing of it can start or run there (never a shared gc: other
    // worktrees' runs, queued or running, share the stage dir); a stopped or uncertain run's dir stays, its fence too
    if let Some(r) = &remote {
        let left = if settled {
            stage::clean_run(&r.peer, &r.self_sha, &r.plan.key, &r.plan.run).err()
        } else {
            Some("the run was stopped there or may have run there (its stop fence stays)".into())
        };
        if let Some(why) = left {
            rep.push(format!(
                "gpu-test: this run's dir on {} (rev {} run {}) is left in place: {}",
                r.peer.name,
                r.plan.key,
                r.plan.run,
                why.trim()
            ));
        }
    }
    rep.push(format!("gpu-test: work dir {}", work.display()));
    eprint!("{}", rep.text());
    intro.lines.extend(rep.lines);
    let _ = std::fs::write(work.join("report.txt"), intro.text());
    exit
}

/// `<me> leoctl acquire` for `candidates` (one: `--hosts`; more: `--any-host`, in preference order), running
/// `<me> placed-share`.
pub fn acquire_argv(
    req: &Request,
    me: &Path,
    candidates: &[String],
    duration: u64,
    plan: &Path,
    events: &Path,
) -> Vec<std::ffi::OsString> {
    let flag = if candidates.len() == 1 {
        "--hosts"
    } else {
        "--any-host"
    };
    let mut v: Vec<std::ffi::OsString> = vec![me.into(), "leoctl".into(), "acquire".into()];
    for a in [
        flag.to_string(),
        candidates.join(","),
        "--timed".into(),
        "none".into(),
        "--timeout".into(),
        req.timeout.to_string(),
        "--duration".into(),
        duration.to_string(),
        "--purpose".into(),
        req.purpose(),
        "--".into(),
    ] {
        v.push(a.into());
    }
    v.push(me.into());
    for a in ["placed-share", "--plan"] {
        v.push(a.into());
    }
    v.push(plan.into());
    v.push("--events".into());
    v.push(events.into());
    v
}

/// How the streamed acquire ended: its exit code, the signal this process got (or 0), and whether it had to be killed
/// (SIGKILL: it did not end on its own, so its command may outlive it).
struct Streamed {
    code: i32,
    sig: i32,
    killed: bool,
}

/// Runs `argv`, its output passed through live and copied to `log`; on a signal to this process it gets SIGTERM (then
/// SIGKILL after [`KILL_AFTER`]), and past `limit` likewise.
fn run_streamed(argv: &[std::ffi::OsString], log: &Path, limit: Duration) -> Streamed {
    let failed = Streamed {
        code: 1,
        sig: 0,
        killed: false,
    };
    let file = match std::fs::File::create(log) {
        Ok(f) => Arc::new(Mutex::new(f)),
        Err(e) => {
            eprintln!("gpu-test: {}: {e}", log.display());
            return failed;
        }
    };
    let mut child = match Command::new(&argv[0])
        .args(&argv[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("gpu-test: {}: {e}", argv[0].to_string_lossy());
            return failed;
        }
    };
    let tee = |mut from: Box<dyn Read + Send>, to_err: bool, file: Arc<Mutex<std::fs::File>>| {
        std::thread::spawn(move || {
            let mut buf = [0u8; 65536];
            while let Ok(n) = from.read(&mut buf) {
                if n == 0 {
                    break;
                }
                let _ = if to_err {
                    std::io::stderr().write_all(&buf[..n])
                } else {
                    std::io::stdout().write_all(&buf[..n])
                };
                let _ = file.lock().unwrap().write_all(&buf[..n]);
            }
        })
    };
    let out = tee(Box::new(child.stdout.take().unwrap()), false, file.clone());
    let err = tee(Box::new(child.stderr.take().unwrap()), true, file);
    let started = Instant::now();
    let mut term_at: Option<Instant> = None;
    let mut sig = 0;
    let mut killed = false;
    let code = loop {
        match child.try_wait() {
            Ok(Some(s)) => break status_code(s),
            Ok(None) => {}
            Err(_) => break 1,
        }
        let s = signal_pending();
        if (s != 0 || started.elapsed() > limit) && term_at.is_none() {
            sig = s;
            // SAFETY: a signal to the child this function started and has not reaped.
            unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
            term_at = Some(Instant::now());
        }
        if term_at.is_some_and(|t| t.elapsed() > KILL_AFTER) {
            let _ = child.kill();
            killed = true;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let _ = out.join();
    let _ = err.join();
    Streamed {
        code,
        sig: if sig != 0 { sig } else { signal_pending() },
        killed,
    }
}

/// leoctl acquire's exit when its `--duration` ran out (it stopped the command).
pub const EXIT_DURATION: i32 = 124;

/// The run's exit: 128+n after signal n to this process; acquire's 124 when its `--duration` ran out and the run did
/// not deliver its results (kept apart from a broken or lost session); else `exit` as the outcome gave it.
pub fn final_exit(exit: i32, acquire_code: i32, done: bool, sig: i32) -> i32 {
    if sig != 0 {
        128 + sig
    } else if !done && acquire_code == EXIT_DURATION {
        EXIT_DURATION
    } else {
        exit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_path_findings_bound_the_literal_and_point_to_remedies() {
        let ws = PathBuf::from("/some/long/workspace/path");
        let prefix =
            "__TEXT,__const holds the workspace path: /some/long/workspace/path/crates/example";
        let other = "loads a non-system library".to_owned();
        let path = format!("{prefix}{}", "x".repeat(100));
        let why = audit_reasons(vec![path, other.clone()], std::slice::from_ref(&ws));
        assert!(why.starts_with(prefix), "{why}");
        assert!(!why.contains(&"x".repeat(32)), "{why}");
        assert!(why.contains("docs/check-performance.md §4, Audit"), "{why}");
        assert!(why.contains(&other), "{why}");
        assert_eq!(audit_reasons(vec![other.clone()], &[ws]), other);
    }

    #[test]
    fn the_exit_keeps_signals_and_an_expired_duration_apart() {
        // a signal to this run wins
        assert_eq!(final_exit(1, 143, false, 2), 130);
        // acquire's --duration ran out before the results: 124, not a broken session's 1
        assert_eq!(final_exit(1, EXIT_DURATION, false, 0), EXIT_DURATION);
        // results delivered, or another acquire exit: the outcome's own
        assert_eq!(final_exit(0, EXIT_DURATION, true, 0), 0);
        assert_eq!(final_exit(101, 0, true, 0), 101);
        assert_eq!(final_exit(1, 3, false, 0), 1);
        assert_eq!(final_exit(75, 75, false, 0), 75);
    }

    fn p(args: &[&str]) -> Result<Request, String> {
        parse(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn a_target_and_its_filters() {
        let r = p(&["-p", "leo-model", "--lib", "kernels::moe_grouped"]).unwrap();
        assert_eq!(r.target, Target::Lib);
        assert_eq!(r.package, "leo-model");
        assert_eq!(r.select, ["kernels::moe_grouped"]);
        assert!(r.filtered);
        assert_eq!(
            r.cargo_argv(),
            ["test", "-p", "leo-model", "--lib", "kernels::moe_grouped"]
        );
        assert_eq!(
            r.cargo_select(),
            ["test", "--locked", "-p", "leo-model", "--lib"]
        );
        // the same after `--`, with libtest's own selection and shaping arguments
        let r = p(&[
            "--host",
            "host-b",
            "--timeout=30",
            "--package=leo-weights",
            "--test",
            "leased",
            "--",
            "a",
            "b",
            "--exact",
            "--skip",
            "c",
            "--skip=d",
            "--nocapture",
            "--test-threads",
            "1",
        ])
        .unwrap();
        assert_eq!(
            (r.host.as_deref(), r.timeout, &r.target),
            (Some("host-b"), 30, &Target::Test("leased".into()))
        );
        assert_eq!(r.select, ["a", "b", "--exact", "--skip", "c", "--skip=d"]);
        assert_eq!(r.run_extra, ["--nocapture", "--test-threads", "1"]);
        assert_eq!(
            r.run_args(&["a".into(), "b".into()]),
            ["--exact", "a", "b", "--nocapture", "--test-threads", "1"]
        );
        assert_eq!(
            r.cargo_argv(),
            [
                "test",
                "--package=leo-weights",
                "--test",
                "leased",
                "--",
                "a",
                "b",
                "--exact",
                "--skip",
                "c",
                "--skip=d",
                "--nocapture",
                "--test-threads",
                "1"
            ]
        );
        let r = p(&["-pleo-model", "--locked", "--lib"]).unwrap();
        assert!(r.select.is_empty());
        assert!(!r.filtered);
        assert!(r.run_args(&[]).is_empty());
        assert_eq!(r.run_args(&["x".into()]), ["--exact", "x"]);
        assert_eq!(r.timeout, DEFAULT_TIMEOUT);
    }

    fn selection() -> Manifest {
        Manifest {
            binaries: vec![Binary {
                key: "p/lib/p".into(),
                package: "p".into(),
                exe: "/p".into(),
                cwd: "/".into(),
                env: BTreeMap::new(),
                tests: manifest::tests_of(
                    &["a".into(), "ab".into(), "ig".into()],
                    &["ig".into()],
                    "p",
                )
                .unwrap(),
            }],
            doctests: vec![],
        }
    }

    #[test]
    fn every_listed_name_gets_its_own_exact_process() {
        let m = selection();
        for req in [
            p(&["-p", "p", "--lib"]).unwrap(),
            p(&[
                "-p",
                "p",
                "--lib",
                "--",
                "--skip",
                "other",
                "--nocapture",
                "--test-threads",
                "2",
            ])
            .unwrap(),
        ] {
            let (units, specs) = req.processes(&m, 2.0);
            assert_eq!((units.len(), specs.len()), (3, 3));
            for ((u, s), t) in units.iter().zip(&specs).zip(&m.binaries[0].tests) {
                assert_eq!(u.tests, std::slice::from_ref(t));
                assert_eq!(u.id, format!("p/lib/p#{}", t.name));
                assert_eq!(s.unit, u.id);
                assert_eq!(s.names, std::slice::from_ref(&t.name));
                assert_eq!(&s.args[..2], ["--exact", &t.name]);
                assert_eq!(s.args[2..], req.run_extra);
            }
        }
    }

    #[test]
    fn only_an_otherwise_complete_selection_can_exit_for_memory() {
        use crate::logfile::Record;
        use crate::report::{Proc, Report};
        let m = selection();
        let (units, _) = p(&["-p", "p", "--lib"]).unwrap().processes(&m, 2.0);
        let ran = |name: &str, code, outcome| Ran {
            proc: Proc {
                unit: format!("p/lib/p#{name}"),
                secs: 1.0,
                code,
                waits: Default::default(),
            },
            records: Ok(vec![Record {
                name: name.into(),
                outcome,
                msg: (outcome == Outcome::Refused).then(|| "memory short".into()),
            }]),
        };
        let a = ran("a", 0, Outcome::Ok);
        let ig = ran("ig", 0, Outcome::Ignored);
        let refused = ran("ab", 75, Outcome::Refused);
        let check = |x, y, want| {
            let mut report = Report::default();
            let (res, code) = results(&m, &units, "host-b", &[x, y, ig.clone()], &mut report);
            assert_eq!(code, want, "{}", report.text());
            (res, report.text())
        };
        check(a.clone(), ran("ab", 0, Outcome::Ok), 0);
        let (res, report) = check(a.clone(), refused.clone(), 75);
        assert_eq!(serde_json::json!(res)[1]["outcome"], "refused");
        assert!(
            report.contains(
                "NOT each run once: 1 passed, 0 failed; 1 not run (insufficient memory), 0 missing"
            ),
            "{report}"
        );
        assert!(report.contains("not run (insufficient memory): p/lib/p ab"));
        check(ran("a", 101, Outcome::Failed), refused.clone(), 101);
        let empty = |code| Ran {
            records: Ok(vec![]),
            proc: Proc {
                code,
                ..a.proc.clone()
            },
        };
        check(empty(134), refused.clone(), 101);
        check(empty(75), refused.clone(), 101);
        check(empty(0), refused.clone(), 1);
        check(
            Ran {
                records: Err("malformed".into()),
                ..a.clone()
            },
            refused.clone(),
            1,
        );
        check(a.clone(), ran("ab", 0, Outcome::Refused), 1);
        let mut duplicate = a;
        let v = duplicate.records.as_mut().unwrap();
        v.push(v[0].clone());
        check(duplicate, refused, 1);
    }

    #[test]
    fn everything_else_is_a_usage_error() {
        for bad in [
            &["--lib"][..],
            &["-p", "x"],
            &["-p", "x", "-p", "y", "--lib"],
            &["-p", "x", "--lib", "--test", "t"],
            &["-p", "x", "--lib", "a", "b"],
            &["-p", "x", "--lib", "--release"],
            &["-p", "x", "--lib", "--workspace"],
            &["-p", "x", "--lib", "--", "--ignored"],
            &["-p", "x", "--lib", "--", "--include-ignored"],
            &["-p", "x", "--lib", "--", "--list"],
            &["-p", "x", "--lib", "--", "--format", "json"],
            &["-p", "x", "--lib", "--", "--logfile", "f"],
            &["-p", "x", "--lib", "--", "--skip"],
            &["-p", "x", "--lib", "--timeout", "0"],
            &["-p", "x", "--lib", "--timeout", "86401"],
            &["-p", "x", "--lib", "--timeout", "18446744073709551615"],
            &["-p", "x", "--lib", "--host"],
        ] {
            assert!(p(bad).is_err(), "{bad:?}");
        }
        assert!(
            p(&["-p", "x", "--lib", "--", "--ignored"])
                .unwrap_err()
                .contains("check-long")
        );
        let why = p(&["-p", "x", "--lib", "--", "--ignored", "--exact", "fixture"]).unwrap_err();
        assert!(
            why.contains("two-host or timed") && why.contains("explicit lease"),
            "{why}"
        );
    }

    const CFG: &str = "lock_host = \"host-b\"\n[[hosts]]\nname = \"host-a\"\nrank = 0\naddr = \"10.0.0.1\"\nssh = \"a\"\n\
                       [[hosts]]\nname = \"host-b\"\nrank = 1\naddr = \"10.0.0.2\"\nssh = \"b\"\n";

    fn status(epoch: &str) -> String {
        format!(
            "{{\"schema\":1,\"event\":\"status\",\"epoch\":{epoch},\"lease_queue\":[],\"lease_queue_error\":null}}\n"
        )
    }
    const NONE: &str = r#"{"state":"none"}"#;
    const COMMITTED: &str = r#"{"state":"committed"}"#;

    fn verify(host: &str, hosts: &str) -> String {
        format!(
            "{{\"schema\":1,\"event\":\"lease\",\"host\":\"{host}\",\"hosts\":{hosts},\"timed\":\"none\",\"shm\":\"none\"}}\n"
        )
    }

    /// The gate's decision on this Mac (`me`: the address it owns).
    fn decide(
        req: &[&str],
        lease: Option<Result<String, String>>,
        under_acquire: bool,
        st: Result<String, String>,
        me: &str,
    ) -> Gate {
        let req = p(req).unwrap();
        let v = lease.clone().unwrap_or(Err("unset".into()));
        let me = me.to_string();
        let probe = Probe {
            lease: lease.is_some(),
            under_acquire,
            verify: &move || v.clone(),
            status: &move || st.clone(),
            config: &|| Hosts::parse(CFG),
            owns: &move |a: &str| a == me,
        };
        gate(&req, &probe)
    }

    const B: &str = "10.0.0.2";
    const A: &str = "10.0.0.1";

    #[test]
    fn the_gate() {
        let lib = &["-p", "x", "--lib"][..];
        let on_b = &["--host", "host-b", "-p", "x", "--lib"][..];
        let on_a = &["--host", "host-a", "-p", "x", "--lib"][..];
        // no epoch: cargo unchanged here, unless the request names another host
        assert!(matches!(
            decide(lib, None, false, Ok(status(NONE)), B),
            Gate::Pass(_)
        ));
        assert!(matches!(
            decide(on_b, None, false, Ok(status(NONE)), B),
            Gate::Pass(_)
        ));
        assert!(matches!(
            decide(on_a, None, false, Ok(status(NONE)), B),
            Gate::Closed(_)
        ));
        assert!(matches!(
            decide(lib, None, true, Ok(status(NONE)), B),
            Gate::Pass(_)
        ));
        // committed: admitted on the lock host only, never under acquire without a lease
        assert!(matches!(
            decide(lib, None, false, Ok(status(COMMITTED)), B),
            Gate::Admit(_)
        ));
        assert!(matches!(
            decide(on_a, None, false, Ok(status(COMMITTED)), B),
            Gate::Admit(_)
        ));
        assert!(matches!(
            decide(lib, None, false, Ok(status(COMMITTED)), A),
            Gate::Closed(_)
        ));
        assert!(matches!(
            decide(lib, None, true, Ok(status(COMMITTED)), B),
            Gate::Closed(_)
        ));
        let other = &["--host", "host-c", "-p", "x", "--lib"][..];
        assert!(matches!(
            decide(other, None, false, Ok(status(COMMITTED)), B),
            Gate::Closed(_)
        ));
        // unknown states fail closed
        let odd = status(r#"{"state":"preparing"}"#);
        assert!(matches!(
            decide(lib, None, false, Ok(odd), B),
            Gate::Closed(_)
        ));
        assert!(matches!(
            decide(lib, None, false, Err("gone".into()), B),
            Gate::Closed(_)
        ));
        assert!(matches!(
            decide(lib, None, false, Ok(String::new()), B),
            Gate::Closed(_)
        ));
        // nested: only under a grant that holds this very host
        let st = || Ok(status(COMMITTED));
        let here = Some(Ok(verify("host-b", r#"["host-b"]"#)));
        assert!(matches!(
            decide(lib, here.clone(), false, st(), B),
            Gate::Pass(_)
        ));
        assert!(matches!(
            decide(on_b, here.clone(), false, st(), B),
            Gate::Pass(_)
        ));
        assert!(matches!(
            decide(on_a, here, false, st(), B),
            Gate::Closed(_)
        ));
        let both = Some(Ok(verify("host-b", r#"["host-a","host-b"]"#)));
        assert!(matches!(decide(lib, both, false, st(), B), Gate::Pass(_)));
        // a remote-only grant verifies on this host, but does not hold it
        let remote_only = Some(Ok(verify("host-b", r#"["host-a"]"#)));
        assert!(matches!(
            decide(lib, remote_only, false, st(), B),
            Gate::Closed(_)
        ));
        let failed = Some(Err("leoctl lease verify exited Some(4)".to_string()));
        assert!(matches!(
            decide(lib, failed, false, st(), B),
            Gate::Closed(_)
        ));
        assert!(matches!(
            decide(lib, Some(Ok(String::new())), false, st(), B),
            Gate::Closed(_)
        ));
    }

    #[test]
    fn the_estimate_scales_a_measured_target() {
        let t = |n: &str, ignored| manifest::Test {
            name: n.into(),
            ignored,
        };
        let b = Binary {
            key: "p/lib/p".into(),
            package: "p".into(),
            exe: "/x".into(),
            cwd: "/".into(),
            env: BTreeMap::new(),
            tests: vec![t("a", false), t("b", false), t("c", false), t("d", true)],
        };
        let sel = [t("a", false), t("d", true)];
        assert_eq!(
            estimate(&Costs::default(), &b, &sel),
            plan::DEFAULT_TEST_SECS
        );
        let mut c = Costs::default();
        c.binaries.insert(
            "p/lib/p".into(),
            plan::BinCost {
                secs: 90.0,
                groups: BTreeMap::new(),
            },
        );
        assert_eq!(estimate(&c, &b, &sel), 30.0);
    }

    #[test]
    fn the_acquire_command() {
        let r = p(&["-p", "x", "--lib", "f"]).unwrap();
        let v: Vec<String> = acquire_argv(
            &r,
            Path::new("/w/leo-check"),
            &["host-b".into(), "host-a".into()],
            600,
            Path::new("/w/p.json"),
            Path::new("/w/e"),
        )
        .into_iter()
        .map(|s| s.into_string().unwrap())
        .collect();
        assert_eq!(
            v,
            [
                "/w/leo-check",
                "leoctl",
                "acquire",
                "--any-host",
                "host-b,host-a",
                "--timed",
                "none",
                "--timeout",
                "1800",
                "--duration",
                "600",
                "--purpose",
                "gpu-test: -p x --lib f",
                "--",
                "/w/leo-check",
                "placed-share",
                "--plan",
                "/w/p.json",
                "--events",
                "/w/e"
            ]
        );
        let one = acquire_argv(
            &r,
            Path::new("/m"),
            &["host-b".into()],
            600,
            Path::new("/p"),
            Path::new("/e"),
        );
        assert_eq!(one[3], "--hosts");
        assert_eq!(one[4], "host-b");
    }
}
