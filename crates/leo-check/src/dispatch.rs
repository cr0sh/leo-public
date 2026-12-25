//! The long check's GPU stage: verify the selection against Cargo, distribute under
//! scoped grants when eligible, and reconcile every selected result. Known-ineligible
//! peers allow a local run of the same selection; unknown state fails closed.
//! Focused GPU tests share the capture, staging, and verification helpers below.
use crate::capture::{self, Phase, Point, StageError};
use crate::manifest::{self, Capture, Manifest};
#[cfg(test)]
use crate::manifest::{DocSet, doc_key};
use crate::plan::{self, Costs, Unit};
use crate::reconcile::{self, Expected};
use crate::remote::{FLOOR_BYTES, Inventory, RunPlan, SHARE_PEAK_BYTES};
use crate::report::{HostTiming, Report};
use crate::run::{self, Ran, Registry, Spec};
use crate::share::{SharePlan, read_events};
use crate::stage::{self, Fixture, Peer, PeerCheck};
use crate::util::{HashCache, ProcId, unix_now};
use leo_paths::config::{Host, Hosts};
use leo_paths::host::{
    install_signals, owns_addr, signal_pending, status_code, write_atomic_synced,
};
use leo_paths::install::{Install, LEO};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub const FALLBACK: &str = "check: GPU tests run on this host only: ";
pub const FAILED: &str = "check: GPU tests not run: ";
/// Exit code of a stage that failed closed before anything ran.
pub const EXIT_CLOSED: i32 = 75;
/// How long a signalled stage waits for its processes after SIGTERM before SIGKILL.
const KILL_AFTER: Duration = Duration::from_secs(20);

type Selection = BTreeMap<String, Vec<String>>;

pub struct Args {
    pub selection: PathBuf,
    pub work: PathBuf,
    pub excludes: Vec<String>,
    pub workspace: PathBuf,
    pub report: Option<PathBuf>,
}

/// The gate's verdict.
pub enum Verdict<T> {
    Go(T),
    Fallback(String),
    Fail(String),
}
use Verdict::{Fail, Fallback, Go};

/// Reads `leoctl --json status` output: Go on a committed epoch with a readable queue, Fallback with no epoch.
pub fn epoch_verdict(stdout: &str) -> Verdict<()> {
    let Some(ev) = stdout
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .find(|v| v["event"] == "status")
    else {
        return Fail(format!(
            "leoctl status printed no status event: {:?}",
            stdout.chars().take(200).collect::<String>()
        ));
    };
    let e = &ev["epoch"];
    match e["state"].as_str() {
        Some("none") => Fallback(
            "no lease epoch: scoped grants need a committed epoch (leoctl status: epoch none)"
                .into(),
        ),
        Some("committed") => {
            if ev["lease_queue"].is_array() {
                Go(())
            } else {
                Fail(format!(
                    "the lease queue does not read: {}",
                    ev["lease_queue_error"]
                ))
            }
        }
        state => Fail(format!(
            "the lease epoch is {} ({})",
            state.unwrap_or("unknown"),
            e["detail"].as_str().unwrap_or("no detail")
        )),
    }
}

/// Whether the file at `p` is held by someone in a mode that excludes a shared lock (a shared probe, released
/// at once). A file that cannot be opened is not held.
pub fn held_exclusively(p: &Path) -> bool {
    use std::os::fd::AsRawFd;
    let Ok(f) = std::fs::File::open(p) else {
        return false;
    };
    // SAFETY: flock on an open descriptor this function owns; closing it releases a lock it got.
    let r = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) };
    r != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EWOULDBLOCK)
}

/// Gate step 1: nested under a lease or acquire.
pub fn nested(lease: bool, timed_marker: bool, timed_lock: &Path) -> Option<String> {
    if lease {
        return Some("nested under a lease (LEO_LEASE is set)".into());
    }
    if timed_marker && held_exclusively(timed_lock) {
        return Some("under leoctl acquire (the timed-run lock is held exclusively)".into());
    }
    None
}

/// Gate step 2: leo.toml: Go with the remote host.
pub fn config_verdict(cfg: &Hosts, owns: impl Fn(&str) -> bool) -> Verdict<Host> {
    let lock = cfg.lock();
    if !owns(&lock.addr) {
        return Fallback(format!(
            "this host is not leo.toml's lock_host {} ({})",
            lock.name, lock.addr
        ));
    }
    match cfg.remotes().first() {
        Some(h) => Go((*h).clone()),
        None => Fallback("leo.toml has no other host with an ssh alias".into()),
    }
}

/// The first executable file named `name` in the directories of `path` (a PATH value).
pub fn which(name: &str, path: &std::ffi::OsStr) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    std::env::split_paths(path).map(|d| d.join(name)).find(|p| {
        std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    })
}

/// The install this host runs is the one its sync record names, as recorded: `leoctl` from PATH resolves to the
/// recorded `leo`, and that file still has the recorded sha256. A confirmed difference is a fallback (with the
/// reason); what cannot be read fails closed.
pub fn local_install_verdict(local: &Install, hashes: &mut HashCache) -> Verdict<()> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    let Some(leoctl) = which("leoctl", &path) else {
        return Fail("no leoctl on PATH".into());
    };
    let (Ok(found), Ok(recorded)) = (leoctl.canonicalize(), local.file(LEO).path.canonicalize())
    else {
        return Fail(format!(
            "{} or the recorded {} does not resolve",
            leoctl.display(),
            local.file(LEO).path.display()
        ));
    };
    if found != recorded {
        return Fallback(format!(
            "the leoctl on PATH ({}) is not this host's recorded install ({})",
            leoctl.display(),
            local.file(LEO).path.display()
        ));
    }
    recorded_install_verdict(local, hashes)
}

/// Focused admission uses the workspace helper, not PATH, but still needs a matching sync.
pub(crate) fn recorded_install_verdict(local: &Install, hashes: &mut HashCache) -> Verdict<()> {
    let recorded = &local.file(LEO).path;
    match hashes.sha256(recorded) {
        Ok(s) if s == local.build_id() => Go(()),
        Ok(s) => Fallback(format!(
            "this host's installed leo ({}) is not its sync record's ({}): run leoctl sync",
            &s[..12],
            &local.build_id()[..12]
        )),
        Err(e) => Fail(format!("{}: {e}", recorded.display())),
    }
}

fn cargo_base(excludes: &[String]) -> Vec<String> {
    let mut v: Vec<String> = ["test", "--workspace", "--locked"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    for c in excludes {
        v.push("--exclude".into());
        v.push(c.clone());
    }
    v
}

/// The target triple's runner variable, `CARGO_TARGET_<TRIPLE>_RUNNER`, from `rustc -vV`.
fn runner_var() -> Result<String, String> {
    let o = Command::new("rustc")
        .arg("-vV")
        .output()
        .map_err(|e| format!("rustc: {e}"))?;
    let text = String::from_utf8_lossy(&o.stdout);
    let host = text
        .lines()
        .find_map(|l| l.strip_prefix("host: "))
        .ok_or("rustc -vV names no host")?;
    Ok(format!(
        "CARGO_TARGET_{}_RUNNER",
        host.to_ascii_uppercase().replace('-', "_")
    ))
}

/// Verify the scanner's selection against Cargo before any selected test runs.
fn build_manifest(
    a: &Args,
    me: &Path,
    hashes: Option<&mut HashCache>,
    selection: &Selection,
) -> Result<(Manifest, BuildInputs), String> {
    let (artifacts, captures, inputs) = cargo_tests(
        &a.workspace,
        &cargo_base(&a.excludes),
        &["--tests"],
        &a.work,
        me,
        hashes,
    )?;
    let m = Manifest::build(&artifacts, &captures, Vec::new())?.select_long(selection)?;
    let count = m.counts().0;
    let scanned = selection.values().map(Vec::len).sum::<usize>();
    if count != scanned {
        return Err(format!(
            "check-long selection mismatch: scanned {scanned}, listed {count}"
        ));
    }
    eprintln!("check-long: {count} selected GPU tests verified against libtest's ignored list");
    Ok((m, inputs))
}
pub(crate) struct BuildInputs {
    pub scope: manifest::BuildScope,
    // Hash before the cargo list invocation; if it rebuilt anything, staging will refuse the changed executable.
    pub(crate) shas: BTreeMap<String, Result<String, String>>,
}

impl BuildInputs {
    pub(crate) fn bins(&self) -> Result<Vec<String>, String> {
        self.shas.values().cloned().collect()
    }
    pub(crate) fn sha(&self, key: &str) -> Result<&str, String> {
        self.shas
            .get(key)
            .ok_or_else(|| format!("no build hash for {key}"))?
            .as_deref()
            .map_err(Clone::clone)
    }
}

type CargoTests = (Vec<manifest::Artifact>, Vec<Capture>, BuildInputs);

/// The test executables cargo builds for `cargo <select> --no-run --message-format=json`, and the capture records of
/// `cargo <select> <list_extra> -- --list` with this executable (`me`) as the runner; `work/capture` holds them.
pub(crate) fn cargo_tests(
    ws: &Path,
    select: &[String],
    list_extra: &[&str],
    work: &Path,
    me: &Path,
    hashes: Option<&mut HashCache>,
) -> Result<CargoTests, String> {
    let o = Command::new("cargo")
        .args(select)
        .args(["--no-run", "--message-format=json"])
        .current_dir(ws)
        .stdin(Stdio::null())
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("cargo: {e}"))?;
    if !o.status.success() {
        return Err(format!("cargo test --no-run exited {:?}", o.status.code()));
    }
    let json = String::from_utf8_lossy(&o.stdout);
    let artifacts = manifest::parse_artifacts(&json)?;
    let mut inputs = BuildInputs {
        scope: manifest::parse_build_scope(&json),
        shas: BTreeMap::new(),
    };
    if let Some(hashes) = hashes {
        for a in &artifacts {
            let sha = hashes
                .sha256(&a.executable)
                .map_err(|e| format!("hashing {} before listing: {e}", a.executable.display()));
            inputs.shas.insert(a.key(), sha);
        }
    }
    let cap = work.join("capture");
    let _ = std::fs::remove_dir_all(&cap);
    std::fs::create_dir_all(&cap).map_err(|e| format!("{}: {e}", cap.display()))?;
    let me_s = me.to_string_lossy();
    if me_s.contains(char::is_whitespace) {
        return Err(format!(
            "cargo cannot run {me_s} as its runner (a space in the path)"
        ));
    }
    let o = Command::new("cargo")
        .args(select)
        .args(list_extra)
        .args(["--", "--list"])
        .env(runner_var()?, format!("{me_s} capture"))
        .env(manifest::CAPTURE_ENV, &cap)
        .current_dir(ws)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("cargo: {e}"))?;
    if !o.status.success() {
        return Err(format!(
            "cargo test -- --list exited {:?}: {}",
            o.status.code(),
            String::from_utf8_lossy(&o.stderr).trim()
        ));
    }
    Ok((artifacts, manifest::read_captures(&cap)?, inputs))
}

/// The doctests of package `p` (`cargo test --locked --doc -p P -- --list --format terse`, and with `--ignored`), with
/// `cargo` as given and its environment `env` (None: this process's).
#[cfg(test)]
pub fn doc_tests(
    cargo: &std::ffi::OsStr,
    ws: &Path,
    p: &str,
    env: Option<&BTreeMap<String, String>>,
) -> Result<DocSet, String> {
    let list = |ignored: bool| -> Result<Vec<String>, String> {
        let mut c = Command::new(cargo);
        c.args([
            "test", "--locked", "--doc", "-p", p, "--", "--list", "--format", "terse",
        ]);
        if ignored {
            c.arg("--ignored");
        }
        if let Some(e) = env {
            c.env_clear().envs(e);
        }
        let o = c
            .current_dir(ws)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("cargo: {e}"))?;
        if !o.status.success() {
            return Err(format!(
                "the doctests of {p}: cargo exited {:?}: {}",
                o.status.code(),
                String::from_utf8_lossy(&o.stderr).trim()
            ));
        }
        manifest::parse_terse_doc(&String::from_utf8_lossy(&o.stdout))
            .map_err(|e| format!("the doctests of {p}: {e}"))
    };
    let tests = manifest::tests_of(&list(false)?, &list(true)?, &doc_key(p))?;
    Ok(DocSet {
        package: p.to_string(),
        tests,
    })
}

/// The spec of package `pkg`'s doctests: `cargo test --locked --doc -p P --`, read from every harness's printed lines.
#[cfg(test)]
pub fn doc_spec(u: &Unit, cargo: &Path, ws: &Path, env: BTreeMap<String, String>) -> Spec {
    let pkg = u.key.strip_suffix("/doc").unwrap_or(&u.key).to_string();
    Spec {
        unit: u.id.clone(),
        key: u.key.clone(),
        program: cargo.to_path_buf(),
        args: ["test", "--locked", "--doc", "-p", &pkg, "--"]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        cwd: ws.to_path_buf(),
        env: Some(env),
        names: u.tests.iter().map(|t| t.name.clone()).collect(),
        doc: true,
    }
}

/// The forms the workspace path takes: as given, canonical, and as cargo spelled it in each package's
/// `CARGO_MANIFEST_DIR`.
pub fn ws_roots(ws: &Path, m: &Manifest) -> Vec<PathBuf> {
    let mut v = crate::audit::roots(ws);
    let canon = ws.canonicalize().unwrap_or_else(|_| ws.to_path_buf());
    for b in &m.binaries {
        let Some(d) = b.env.get("CARGO_MANIFEST_DIR").map(PathBuf::from) else {
            continue;
        };
        let Ok(c) = d.canonicalize() else { continue };
        if let Ok(rel) = c.strip_prefix(&canon) {
            let mut r = d.clone();
            for _ in rel.components() {
                r.pop();
            }
            if !v.contains(&r) {
                v.push(r);
            }
        }
    }
    v
}

/// The local spec of a unit.
pub fn local_spec(m: &Manifest, u: &Unit) -> Spec {
    local_spec_with_args(m, u, run::exact_args(u.filter().as_deref()))
}

pub(crate) fn local_spec_with_args(m: &Manifest, u: &Unit, args: Vec<String>) -> Spec {
    let b = m.binary(&u.key).expect("a unit of the manifest");
    Spec {
        unit: u.id.clone(),
        key: u.key.clone(),
        program: b.exe.clone(),
        args,
        cwd: b.cwd.clone(),
        env: Some(b.env.clone()),
        names: u.tests.iter().map(|t| t.name.clone()).collect(),
        doc: false,
    }
}

/// Run exactly the selected ignored cases, on either host.
fn long_spec(m: &Manifest, u: &Unit) -> Spec {
    let names: Vec<String> = u.tests.iter().map(|t| t.name.clone()).collect();
    let mut spec = local_spec(m, u);
    spec.args = run::exact_args(Some(&names));
    spec.args.insert(0, "--ignored".into());
    spec
}
/// The expected tests of the manifest.
pub fn expected(m: &Manifest) -> Vec<Expected> {
    let mut v = Vec::new();
    for b in &m.binaries {
        for t in &b.tests {
            v.push(Expected {
                key: b.key.clone(),
                name: t.name.clone(),
                ignored: t.ignored,
                doc: false,
            });
        }
    }
    for d in &m.doctests {
        for t in &d.tests {
            v.push(Expected {
                key: d.key(),
                name: t.name.clone(),
                ignored: t.ignored,
                doc: true,
            });
        }
    }
    v
}

/// Everything the distributed run needs, once the gate passed.
pub struct Ctx {
    pub work: PathBuf,
    pub me: PathBuf,
    pub self_sha: String,
    pub manifest: Manifest,
    pub lanes: plan::Lanes,
    pub peer: Peer,
    pub local_host: String,
    pub key: String,
    pub run_id: String,
    pub share_plan: PathBuf,
    pub durations: Vec<u64>,
    pub costs: Costs,
    pub staging: HostTiming,
    pub notes: Vec<String>,
}

/// Verify and run the long-tier GPU selection.
pub fn gpu_group(a: Args) -> i32 {
    install_signals();
    let selection: Selection = match std::fs::read(&a.selection)
        .map_err(|e| e.to_string())
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
    {
        Ok(s) => s,
        Err(e) => return fail_before_run(&a, &format!("{}: {e}", a.selection.display())),
    };
    if selection.is_empty() {
        eprintln!("check-long: no GPU tests selected");
        return 0;
    }
    let mut manifest = None;
    match gate(&a, &selection, &mut manifest) {
        Go(ctx) => distributed(*ctx, &a),
        Fallback(why) => {
            eprintln!("{FALLBACK}{why}");
            let m = match manifest {
                Some(m) => m,
                None => match std::env::current_exe()
                    .map_err(|e| e.to_string())
                    .and_then(|me| build_manifest(&a, &me, None, &selection))
                {
                    Ok((m, _)) => m,
                    Err(e) => return fail_before_run(&a, &format!("the test manifest: {e}")),
                },
            };
            fallback(&a, &m, format!("{FALLBACK}{why}"))
        }
        Fail(why) => fail_before_run(&a, &why),
    }
}

fn fail_before_run(a: &Args, why: &str) -> i32 {
    let mut rep = Report::default();
    rep.push(format!("{FAILED}{why}"));
    rep.push("coverage: none: no GPU test ran (the stage failed closed before dispatch)");
    rep.emit(a.report.as_deref());
    EXIT_CLOSED
}
/// `cargo <args>` in `ws`, its output and exit code passed through (signals forwarded to it: SIGTERM, then SIGKILL
/// after [`KILL_AFTER`]); 128+n when this process got signal n.
pub fn pass_through(args: &[String], ws: &Path) -> i32 {
    let mut child = match Command::new("cargo").args(args).current_dir(ws).spawn() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("check: cargo: {e}");
            return 1;
        }
    };
    let mut term_at: Option<Instant> = None;
    loop {
        match child.try_wait() {
            Ok(Some(s)) => {
                let sig = signal_pending();
                return if sig != 0 { 128 + sig } else { status_code(s) };
            }
            Ok(None) => {}
            Err(_) => return 1,
        }
        if signal_pending() != 0 {
            match term_at {
                None => {
                    // SAFETY: a signal to the child this function started and has not reaped.
                    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
                    term_at = Some(Instant::now());
                }
                Some(t) if t.elapsed() > KILL_AFTER => {
                    let _ = child.kill();
                }
                _ => {}
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn gate(a: &Args, selection: &Selection, manifest_out: &mut Option<Manifest>) -> Verdict<Box<Ctx>> {
    let paths = match leo_paths::Paths::from_env() {
        Ok(p) => p,
        Err(e) => return Fail(e.to_string()),
    };
    if let Some(why) = nested(
        std::env::var_os("LEO_LEASE").is_some(),
        std::env::var("LEO_TIMED_LOCK").is_ok_and(|v| v == "held"),
        &paths.timed_lock(),
    ) {
        return Fallback(why);
    }
    let cfg = match Hosts::load(paths.config_file()) {
        Ok(c) => c,
        Err(e) => return Fail(format!("leo.toml: {e}")),
    };
    let host = match config_verdict(&cfg, owns_addr) {
        Go(h) => h,
        Fallback(w) => return Fallback(w),
        Fail(w) => return Fail(w),
    };
    match Command::new("leoctl")
        .args(["--json", "status"])
        .stdin(Stdio::null())
        .output()
    {
        Ok(o) => match epoch_verdict(&String::from_utf8_lossy(&o.stdout)) {
            Go(()) => {}
            Fallback(w) => return Fallback(w),
            Fail(w) => return Fail(w),
        },
        Err(e) => return Fail(format!("leoctl status: {e}")),
    }
    let local = match std::fs::read_to_string(paths.install_record())
        .map_err(|e| e.to_string())
        .and_then(|t| Install::parse(&t).map_err(|e| e.to_string()))
    {
        Ok(r) => r,
        Err(e) => {
            return Fail(format!(
                "this host's sync record {}: {e}",
                paths.install_record().display()
            ));
        }
    };
    let cache_dir = paths.cache_dir().join("check");
    let mut hashes = HashCache::open(Some(cache_dir.join("hashes.json")));
    let me = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => return Fail(format!("this executable: {e}")),
    };
    let self_sha = match hashes.sha256(&me) {
        Ok(s) => s,
        Err(e) => return Fail(format!("{}: {e}", me.display())),
    };
    // the executables used here are the recorded install, as it was recorded (not only the record): the `leoctl` on
    // PATH (status, acquire, lease verify) resolves to the recorded `leo`, which still has the recorded sha256
    match local_install_verdict(&local, &mut hashes) {
        Go(()) => {}
        Fallback(w) => return Fallback(w),
        Fail(w) => return Fail(w),
    }
    let preparing = match stage::cache::preparing(&paths) {
        Ok(guard) => guard,
        Err(e) => return Fail(e),
    };
    let peer = match stage::probe(&host, &self_sha, &local) {
        PeerCheck::Ok(p) => p,
        PeerCheck::Fallback(w) => return Fallback(w),
        PeerCheck::Fail(w) => return Fail(w),
    };
    let ws = a.workspace.clone();
    let base = match capture::before_build(&ws, &mut hashes, "check: pre-build inventory", false) {
        Ok(tree) => tree,
        Err(e) => return Fail(e.to_string()),
    };
    let (m, inputs) = match build_manifest(a, &me, Some(&mut hashes), selection) {
        Ok(m) => m,
        Err(e) => return Fail(format!("the test manifest: {e}")),
    };
    *manifest_out = Some(m.clone());
    let roots = ws_roots(&ws, &m);
    let own = crate::audit::audit_file(&me, &roots);
    if !own.is_empty() {
        return Fallback(format!(
            "leo-check itself fails the audit: {}",
            own.join("; ")
        ));
    }
    let mut pins = BTreeMap::new();
    let mut notes = Vec::new();
    for b in &m.binaries {
        let f = binary_findings(b, &roots, &peer);
        if !f.is_empty() {
            let note = format!(
                "check: kept on this host by the audit: {}: {}",
                b.key,
                f.join("; ")
            );
            eprintln!("{note}");
            notes.push(note);
            pins.insert(b.key.clone(), f.join("; "));
        }
    }
    let (fixtures, inv) = match peer_ready(
        &peer,
        &me,
        &self_sha,
        &ws,
        paths.data_dir(),
        &mut hashes,
        Ready::Long,
    ) {
        Go(x) => x,
        Fallback(w) => return Fallback(w),
        Fail(w) => return Fail(w),
    };
    // the plan
    let mut sizes = BTreeMap::new();
    for b in m.binaries.iter().filter(|b| !pins.contains_key(&b.key)) {
        let md = match std::fs::metadata(&b.exe) {
            Ok(md) => md,
            Err(e) => return Fail(format!("{}: {e}", b.exe.display())),
        };
        sizes.insert(b.key.clone(), md.len());
    }
    hashes.save();
    let costs = Costs::load(&cache_dir.join("costs.json"));
    let have: BTreeSet<String> = inputs
        .shas
        .iter()
        .filter(|(k, s)| {
            !pins.contains_key(*k) && s.as_ref().is_ok_and(|sha| inv.bins.contains(sha))
        })
        .map(|(k, _)| k.clone())
        .collect();
    let units = plan::units(&m, &costs, &sizes, &pins);
    let lanes = plan::partition(units, true, costs.bps(), &have);
    if lanes.chunks.is_empty() {
        return Fallback(format!(
            "the plan sends nothing to {} (this host's lane {:.0} s estimated: {})",
            peer.name,
            lanes.local_est,
            lanes
                .local
                .iter()
                .map(|u| format!(
                    "{} {:.0} s{}",
                    u.id,
                    u.cost,
                    if u.pin.is_some() { " (kept here)" } else { "" }
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    // stage
    let t0 = Instant::now();
    let specs: Vec<Vec<Spec>> = lanes
        .chunks
        .iter()
        .map(|c| c.units.iter().map(|u| long_spec(&m, u)).collect())
        .collect();
    let staged = Staging {
        peer: &peer,
        inv: &inv,
        fixtures: &fixtures,
        ws: &ws,
        manifest: &m,
        roots: &roots,
        base: &base,
        inputs: &inputs,
        routine: None,
        focused: false,
        self_sha: &self_sha,
    }
    .stage(&mut hashes, &specs, &mut |note| {
        eprintln!("{note}");
        notes.push(note);
    });
    drop(preparing);
    hashes.save();
    let Staged {
        key,
        run_id,
        bytes,
        capture_secs,
        send_secs,
        ..
    } = match staged {
        Ok(x) => x,
        Err(e) => return Fail(e.to_string()),
    };
    let staging_secs = t0.elapsed().as_secs_f64();
    let mut costs = costs;
    costs.record_transfer(bytes, send_secs);
    eprintln!(
        "check: staged for {} ({:.1} MB in {staging_secs:.1} s, capture {capture_secs:.1} s)",
        peer.name,
        bytes as f64 / 1e6
    );
    let durations: Vec<u64> = lanes
        .chunks
        .iter()
        .map(|c| plan::long_duration(c.est))
        .collect();
    let sp = share_plan(
        &peer,
        &key,
        &run_id,
        &self_sha,
        durations.clone(),
        &cfg.lock().name,
    );
    let share_plan = a.work.join("share.json");
    if let Err(e) = write_atomic_synced(&share_plan, &serde_json::to_vec(&sp).unwrap()) {
        if let Err(why) = stage::clean_run(&peer, &self_sha, &key, &run_id) {
            eprintln!(
                "check: could not clean unqueued run on {}: {why}",
                peer.name
            );
        }
        return Fail(format!("{}: {e}", share_plan.display()));
    }
    Go(Box::new(Ctx {
        work: a.work.clone(),
        me,
        self_sha,
        staging: HostTiming::staged(peer.name.clone(), staging_secs, bytes),
        manifest: m,
        lanes,
        local_host: cfg.lock().name.clone(),
        peer,
        key,
        run_id,
        share_plan,
        durations,
        costs,
        notes,
    }))
}

/// Why executable `b` cannot run on the remote host `peer`: the audit's findings, and a test override that cannot be
/// reproduced there. Empty: it may go.
pub fn binary_findings(b: &manifest::Binary, roots: &[PathBuf], peer: &Peer) -> Vec<String> {
    let rev = peer.root.join("rev").join("0".repeat(64));
    let mut f = crate::audit::audit_file(&b.exe, roots);
    if let Err(e) = crate::env::remote_env(&b.env, &b.cwd, roots, &rev, &rev) {
        f.push(e);
    }
    f
}

#[derive(Clone, Copy)]
pub enum Ready<'a> {
    Long,
    Focus {
        base: &'a [stage::TreeFile],
        bins: &'a [String],
    },
    Explain,
}

impl Ready<'_> {
    /// Keep the reading for placement diagnostics even when a fixture does not verify.
    pub(crate) fn inspect(
        self,
        peer: &Peer,
        me: &Path,
        self_sha: &str,
        ws: &Path,
        fixtures: &[Fixture],
    ) -> Result<Inventory, String> {
        if !peer.has_self {
            if matches!(self, Ready::Explain) {
                return Err(format!(
                    "{}'s inventory is unknown: no verified leo-check there",
                    peer.name
                ));
            }
            stage::bootstrap(peer, ws, me, self_sha)?;
        }
        self.inventory(peer, self_sha, fixtures)
    }
    fn inventory(
        self,
        peer: &Peer,
        self_sha: &str,
        fixtures: &[Fixture],
    ) -> Result<Inventory, String> {
        match self {
            Self::Long => stage::inventory(peer, self_sha, fixtures),
            Self::Focus { base, bins } => {
                let key = stage::rev_inputs(bins, &stage::tree_id(base), fixtures).key();
                stage::cache::inventory(
                    peer,
                    self_sha,
                    fixtures,
                    Some(&key),
                    Some(&bins.join(",")),
                    false,
                )
            }
            Self::Explain => stage::cache::inventory(peer, self_sha, fixtures, None, None, true),
        }
    }
}

/// Verify both fixture sets and the peer's root. Focused placement compares memory
/// on the two hosts itself; only the long check requires headroom for a whole share.
/// Explain never writes hashes or installs a missing helper.
pub fn peer_ready(
    peer: &Peer,
    me: &Path,
    self_sha: &str,
    ws: &Path,
    data: &Path,
    hashes: &mut HashCache,
    ready: Ready<'_>,
) -> Verdict<(Vec<Fixture>, Inventory)> {
    let fixtures = stage::fixtures(ws, data, hashes);
    if !matches!(ready, Ready::Explain) {
        hashes.save();
    }
    let fixtures = match fixtures {
        Ok(f) => f,
        Err(e) => return Fallback(e),
    };
    let inv = match ready.inspect(peer, me, self_sha, ws, &fixtures) {
        Ok(i) => i,
        Err(e) => return Fail(e),
    };
    match check_inventory(peer, &fixtures, &inv, ready) {
        Go(()) => Go((fixtures, inv)),
        Fallback(w) => Fallback(w),
        Fail(w) => Fail(w),
    }
}

pub(crate) fn check_inventory(
    peer: &Peer,
    fixtures: &[Fixture],
    inv: &Inventory,
    ready: Ready<'_>,
) -> Verdict<()> {
    if inv.root != peer.root {
        return Fail(format!(
            "{}'s leo-check root is {}, not {}",
            peer.name,
            inv.root.display(),
            peer.root.display()
        ));
    }
    let bad: Vec<String> = fixtures
        .iter()
        .filter_map(|f| {
            inv.fixtures
                .get(&f.id)
                .map_or(Some("not reported".into()), Clone::clone)
                .map(|w| format!("{} ({w})", f.rel))
        })
        .collect();
    if !bad.is_empty() {
        return Fallback(format!(
            "fixtures not ready on {}: {}; seed them with `leo-check seed-fixtures --host {}`",
            peer.name,
            bad.join(", "),
            peer.name
        ));
    }
    let floor = FLOOR_BYTES + SHARE_PEAK_BYTES;
    if matches!(ready, Ready::Long) && inv.available_bytes < floor {
        return Fallback(format!(
            "{} has {:.1} GB available, below {:.1} GB ({:.0} GB floor + {:.0} GB share peak)",
            peer.name,
            inv.available_bytes as f64 / 1e9,
            floor as f64 / 1e9,
            FLOOR_BYTES as f64 / 1e9,
            SHARE_PEAK_BYTES as f64 / 1e9
        ));
    }
    Go(())
}

#[cfg(test)]
mod staging_tests;

trait RemoteStage {
    fn inventory(&mut self) -> Result<Inventory, String>;
    fn send(&mut self, key: &str, run: &str, transfer: stage::Transfer) -> Result<u64, String>;
    fn clean_run(&self, key: &str, run: &str) -> Result<(), String>;
}

impl RemoteStage for Staging<'_> {
    fn inventory(&mut self) -> Result<Inventory, String> {
        let bins;
        let ready = if self.focused {
            bins = self.inputs.bins()?;
            Ready::Focus {
                base: self.base,
                bins: &bins,
            }
        } else {
            Ready::Long
        };
        let inv = ready.inventory(self.peer, self.self_sha, self.fixtures)?;
        match check_inventory(self.peer, self.fixtures, &inv, ready) {
            Go(()) => Ok(inv),
            Fallback(w) | Fail(w) => Err(w),
        }
    }

    fn send(&mut self, key: &str, run: &str, transfer: stage::Transfer) -> Result<u64, String> {
        stage::send(self.peer, self.self_sha, key, run, transfer)
    }

    fn clean_run(&self, key: &str, run: &str) -> Result<(), String> {
        stage::clean_run(self.peer, self.self_sha, key, run)
    }
}

/// Check additions and deletions as well as changes in place. The pre-build comparison
/// covers Cargo's build scope; a capture must match its own inventory in full.
fn tree_change<'a>(
    before: &'a [stage::TreeFile],
    after: &'a [stage::TreeFile],
    includes: impl Fn(&str) -> bool,
) -> Option<&'a str> {
    if before == after {
        return None;
    }
    let before: BTreeMap<_, _> = before.iter().map(|f| (f.rel(), f)).collect();
    let after: BTreeMap<_, _> = after.iter().map(|f| (f.rel(), f)).collect();
    before
        .keys()
        .chain(after.keys())
        .copied()
        .find(|rel| before.get(rel) != after.get(rel) && includes(rel))
}

#[derive(Clone, Copy)]
pub(crate) struct Staging<'a> {
    pub peer: &'a Peer,
    pub inv: &'a Inventory,
    pub fixtures: &'a [Fixture],
    pub ws: &'a Path,
    pub manifest: &'a Manifest,
    pub roots: &'a [PathBuf],
    pub base: &'a [stage::TreeFile],
    pub inputs: &'a BuildInputs,
    pub focused: bool,
    pub routine: Option<&'a crate::routine::Inputs>,
    pub self_sha: &'a str,
}

pub(crate) struct Staged {
    pub key: String,
    pub run_id: String,
    pub bytes: u64,
    pub capture_secs: f64,
    pub send_secs: f64,
    pub available_bytes: u64,
}

impl Staging<'_> {
    /// Resolve and capture all local inputs before attempting the single transfer.
    pub fn stage(
        &self,
        hashes: &mut HashCache,
        chunks: &[Vec<Spec>],
        note: &mut dyn FnMut(String),
    ) -> Result<Staged, StageError> {
        let mut remote = *self;
        self.stage_with(
            hashes,
            chunks,
            &mut remote,
            &mut |_, _| {},
            note,
            capture::BACKOFF,
        )
    }

    fn stage_with(
        &self,
        hashes: &mut HashCache,
        chunks: &[Vec<Spec>],
        remote: &mut impl RemoteStage,
        hook: &mut dyn FnMut(Point, &Path),
        note: &mut dyn FnMut(String),
        backoff: &[Duration],
    ) -> Result<Staged, StageError> {
        let run_id = format!("{}-{}", (unix_now() * 1e6) as u64, std::process::id());
        let canonical_ws = self
            .ws
            .canonicalize()
            .map_err(|e| format!("inventory {}: {e}", self.ws.display()))?;
        let remote_keys: BTreeSet<&str> = chunks.iter().flatten().map(|s| s.key.as_str()).collect();
        let bin_shas: Vec<String> = remote_keys
            .iter()
            .map(|k| self.inputs.sha(k).map(str::to_owned))
            .collect::<Result<_, _>>()?;
        let prefix = if self.focused { "gpu-test" } else { "check" };
        let label = format!("{prefix}: staging for {}", self.peer.name);
        let (key, transfer, capture_secs, available_bytes) = capture::retry(
            &label,
            backoff,
            hashes,
            note,
            |attempt, hashes| {
                let inv = if attempt == 0 {
                    self.inv.clone()
                } else {
                    remote.inventory()?
                };
                let tree = stage::tree(self.ws, hashes, self.focused)?;
                for (&k, sha) in remote_keys.iter().zip(&bin_shas) {
                    self.check_exe(k, sha, hashes)?;
                }
                hook(Point::AfterInventory, self.ws);
                if let Some(rel) = tree_change(self.base, &tree, |rel| {
                    self.inputs.scope.includes(&canonical_ws, rel)
                }) {
                    return Err(StageError::Mismatch(format!(
                        "{rel} changed after the build started (a build input): the built executable may not match it; rerun after edits are complete"
                    )));
                }
                let inputs = stage::rev_inputs(&bin_shas, &stage::tree_id(&tree), self.fixtures);
                let key = inputs.key();
                let plan = self.run_plan(&key, &run_id, chunks)?;
                let t0 = Instant::now();
                let cap = capture::Capture::new(self.ws)?;
                let mut bins = BTreeMap::new();
                for (&k, sha) in remote_keys.iter().zip(&bin_shas) {
                    if !inv.bins.contains(sha) && !bins.contains_key(sha) {
                        let exe = &self.manifest.binary(k).unwrap().exe;
                        hook(Point::BeforeCapture, exe);
                        let copy = cap.file(exe, &Path::new("bin").join(sha), sha, true)?;
                        bins.insert(sha.clone(), copy);
                    }
                }
                let send_tree = !inv.revs.contains(&key);
                if send_tree {
                    for f in &tree {
                        if let stage::TreeFile::File { rel, exec, sha256 } = f {
                            let src = self.ws.join(rel);
                            hook(Point::BeforeCapture, &src);
                            cap.file(&src, &Path::new("tree").join(rel), sha256, *exec)?;
                        }
                    }
                }
                // An addition during capture has no copy whose hash could detect it.
                // Retry locally with a fresh inventory, keeping the original build baseline.
                if self.focused
                    && let Some(rel) =
                        tree_change(&tree, &stage::tree(self.ws, hashes, true)?, |_| true)
                {
                    return Err(capture::changed(
                        Phase::Verify,
                        &self.ws.join(rel),
                        "changed during capture",
                    ));
                }
                let tree_part = send_tree.then(|| (cap.dir.join("tree"), tree));
                hook(Point::AfterCapture, self.ws);
                let tr = stage::Transfer::new(
                    inputs.text(),
                    bins.into_iter().collect(),
                    tree_part,
                    serde_json::to_vec(&plan).unwrap(),
                )?
                .with_capture(cap);
                Ok((key, tr, t0.elapsed().as_secs_f64(), inv.available_bytes))
            },
        )?;
        if signal_pending() != 0 {
            return Err(format!("{label}: interrupted before transfer").into());
        }
        let t0 = Instant::now();
        // Do not retry once any part of the transfer could have reached the peer.
        let bytes = match remote.send(&key, &run_id, transfer) {
            Ok(bytes) => bytes,
            Err(e) => {
                // An acknowledgement may be lost after publication. This run was never offered.
                if let Err(why) = remote.clean_run(&key, &run_id) {
                    note(format!("{label}: could not clean unqueued run: {why}"));
                }
                return Err(e.into());
            }
        };
        Ok(Staged {
            key,
            run_id,
            bytes,
            capture_secs,
            send_secs: t0.elapsed().as_secs_f64(),
            available_bytes,
        })
    }

    fn check_exe(&self, key: &str, sha: &str, hashes: &mut HashCache) -> Result<(), StageError> {
        use std::os::unix::fs::PermissionsExt;
        let exe = &self.manifest.binary(key).unwrap().exe;
        let err = |e: std::io::Error| {
            if capture::disappeared(&e) {
                capture::changed(Phase::Inventory, exe, e)
            } else {
                format!("inventory {}: {e}", exe.display()).into()
            }
        };
        let md = std::fs::symlink_metadata(exe).map_err(err)?;
        if !md.is_file()
            || md.permissions().mode() & 0o111 == 0
            || hashes.sha256(exe).map_err(err)? != sha
        {
            return Err(StageError::Mismatch(format!(
                "{} changed after listing ({key}): the built executable may not match the selected tests",
                exe.display()
            )));
        }
        Ok(())
    }

    fn run_plan(&self, key: &str, run: &str, chunks: &[Vec<Spec>]) -> Result<RunPlan, String> {
        let rev = self.peer.root.join("rev").join(key);
        let tmp = rev.join("target-tmp");
        let mut staged = Vec::new();
        for chunk in chunks {
            let mut specs = Vec::new();
            for local in chunk {
                let b = self
                    .manifest
                    .binary(&local.key)
                    .expect("a unit of the manifest");
                let (env, cwd) = if self.routine.is_some() {
                    crate::env::runner_env(&b.env, &b.cwd, self.roots, &rev, &tmp)
                } else {
                    crate::env::remote_env(&b.env, &b.cwd, self.roots, &rev, &tmp)
                }
                .map_err(|e| format!("{}: {e}", local.unit))?;
                specs.push(Spec {
                    program: PathBuf::from("bin").join(self.inputs.sha(&local.key)?),
                    cwd,
                    env: Some(env),
                    ..local.clone()
                });
            }
            staged.push(specs);
        }
        Ok(RunPlan {
            run: run.to_owned(),
            key: key.to_owned(),
            host: self.peer.name.clone(),
            leoctl: self.peer.record.alias("leoctl"),
            chunks: staged,
            routine: self.routine.cloned(),
        })
    }
}

/// The plan of a run's remote chunks staged on `peer` (`leo-check share` reads it); `local`: this host's name.
pub fn share_plan(
    peer: &Peer,
    key: &str,
    run_id: &str,
    self_sha: &str,
    durations: Vec<u64>,
    local: &str,
) -> SharePlan {
    SharePlan {
        run: run_id.to_string(),
        key: key.to_string(),
        host: peer.name.clone(),
        rank: peer.rank,
        alias: peer.alias.clone(),
        leo: peer.record.file(LEO).path.clone(),
        root: peer.root.clone(),
        self_sha: self_sha.to_string(),
        durations,
        local: local.to_string(),
        routine: false,
    }
}
/// How a chunk ended.
#[derive(Debug)]
pub enum ChunkEnd {
    /// A verified `done`: its results, one per unit in order. They are test evidence as they are (failures, non-zero
    /// exits and tests missing after an abort included): never replaced by a rerun.
    Done(Vec<Ran>),
    /// Proven not admitted: acquire's admission timed out (its own exit and message), and its command never started.
    NotAdmitted(String),
    /// Nothing launched, but not for a proven admission timeout (a refusal of the grant, its verification or the offer,
    /// or acquire failing otherwise): the stage fails.
    Refused(String),
    /// Launched, no verified `done`, ended by a positively identified transport loss or cancellation (the share's `lost`
    /// event: ssh's own exit 255, a signal to the ssh client, the share's deadline or a signal to the share), and every
    /// process it delivered exited 0, complete and valid for its unit. The only end that may be rerun (after a
    /// confirmed stop): what the rerun replaces is the work whose record never came back; the delivered processes
    /// (all passing) are discarded with it.
    Lost(String),
    /// Launched, ended without a verified `done`, and not a pure transport loss: a refusal there, any other exit of
    /// the session (127: the helper did not start; 1; 0 without `done`), no recorded end at all, a completion that
    /// does not verify or a line that does not read, or a delivered process that failed or does not match its unit
    /// (a test missing from a finished process, twice, outside it, or ignored otherwise than the manifest says). The
    /// stage fails; the delivered processes count as results.
    Broken { why: String, delivered: Vec<Ran> },
    /// Whether anything was launched is unknown (the events file does not read).
    Unknown(String),
}

/// acquire's own message when an admission timed out (leoctl's `not admitted: <AdmissionError::Timeout>`).
pub const ADMISSION_TIMEOUT: &str = "not admitted: timed out waiting for";

/// Classifies a chunk from its events file (as read), acquire's exit code and output.
pub fn classify(
    events: std::io::Result<Vec<serde_json::Value>>,
    units: &[Unit],
    code: i32,
    log: &str,
) -> ChunkEnd {
    let last = log
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.trim().chars().take(300).collect::<String>());
    let why_acquire = format!(
        "acquire exit {code}{}",
        last.map(|l| format!(": {l}")).unwrap_or_default()
    );
    let ev = match events {
        Ok(ev) => ev,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // the command never started (it opens its events file first thing)
            return if code == 75 && log.contains(ADMISSION_TIMEOUT) {
                ChunkEnd::NotAdmitted(why_acquire)
            } else {
                ChunkEnd::Refused(why_acquire)
            };
        }
        Err(e) => return ChunkEnd::Unknown(format!("its events file does not read: {e}")),
    };
    if ev.iter().any(|e| e["event"] == "unreadable") {
        return ChunkEnd::Unknown("its events file holds a line that does not read".into());
    }
    let find = |name: &str| ev.iter().find(|e| e["event"] == name);
    if find("launching").is_none() {
        return ChunkEnd::Refused(
            find("refused")
                .and_then(|e| e["why"].as_str())
                .map_or(why_acquire, String::from),
        );
    }
    let Some(done) = find("done") else {
        // the processes the chunk delivered before it ended: `proc` events, from this host or (wrapped) the remote one
        let raw: Vec<&serde_json::Value> = ev
            .iter()
            .filter_map(|e| match e["event"].as_str() {
                Some("proc") => Some(&e["ran"]),
                Some("remote") if e["remote"]["event"] == "proc" => Some(&e["remote"]["ran"]),
                _ => None,
            })
            .collect();
        let delivered: Vec<Ran> = raw
            .iter()
            .filter_map(|r| serde_json::from_value((*r).clone()).ok())
            .collect();
        let why = if let Some(r) = find("remote-refused").and_then(|e| e["why"].as_str()) {
            Some(format!("refused there: {r}"))
        } else if delivered.len() != raw.len() {
            Some("a delivered process record does not read".to_string())
        } else if let Some(i) = find("invalid") {
            Some(
                i["why"]
                    .as_str()
                    .unwrap_or("its session broke its protocol")
                    .to_string(),
            )
        } else {
            check_delivered(units, &delivered).err()
        };
        if let Some(why) = why {
            return ChunkEnd::Broken { why, delivered };
        }
        // only a recorded, positively identified loss may be rerun; an end that left no record is not one
        return match find("lost").and_then(|e| e["why"].as_str()) {
            Some(w) => ChunkEnd::Lost(w.to_string()),
            None => ChunkEnd::Broken {
                why: format!("it ended with no transport loss recorded ({why_acquire})"),
                delivered,
            },
        };
    };
    let rans: Vec<Ran> = match serde_json::from_value(done["results"].clone()) {
        Ok(r) => r,
        Err(e) => return ChunkEnd::Unknown(format!("its results do not read: {e}")),
    };
    if rans.len() != units.len() || units.iter().zip(&rans).any(|(u, r)| r.proc.unit != u.id) {
        return ChunkEnd::Unknown(format!(
            "its {} results do not match its {} units",
            rans.len(),
            units.len()
        ));
    }
    ChunkEnd::Done(rans)
}

/// Checks the processes a chunk delivered before its session ended against its units, in order: each the chunk's next
/// unit, once; exit code 0 (any other code, 143 and 137 included, is evidence: a signal at the session's end cannot be
/// told from an independent one); its records readable; each of its unit's tests exactly once, nothing else, ignored
/// exactly as the manifest says, none failed. What a rerun replaces is only work whose record never came back.
/// Err: the first defect.
fn check_delivered(units: &[Unit], delivered: &[Ran]) -> Result<(), String> {
    use crate::logfile::Outcome;
    for (i, r) in delivered.iter().enumerate() {
        let id = &r.proc.unit;
        let Some(u) = units.get(i).filter(|u| &u.id == id) else {
            return Err(format!(
                "a delivered process of {id} is not the chunk's next unit"
            ));
        };
        if r.proc.code != 0 {
            return Err(format!(
                "{id} exited {} before the session ended",
                r.proc.code
            ));
        }
        let recs = r
            .records
            .as_ref()
            .map_err(|e| format!("{id}'s results do not read: {e}"))?;
        let want: BTreeMap<&str, bool> = u
            .tests
            .iter()
            .map(|t| (t.name.as_str(), t.ignored))
            .collect();
        let mut seen = BTreeSet::new();
        for x in recs {
            let Some(&ignored) = want.get(x.name.as_str()) else {
                return Err(format!("{id} reported {}, which is not its unit's", x.name));
            };
            if !seen.insert(x.name.as_str()) {
                return Err(format!("{id} reported {} twice", x.name));
            }
            if matches!(x.outcome, Outcome::Failed | Outcome::Refused) {
                return Err(format!(
                    "{id}: {} {} before the session ended",
                    x.name,
                    x.outcome.word()
                ));
            }
            if (x.outcome == Outcome::Ignored) != ignored {
                return Err(format!(
                    "{id} reported {} {}, not as its manifest says",
                    x.name,
                    x.outcome.word()
                ));
            }
        }
        if seen.len() != want.len() {
            return Err(format!(
                "{id} exited 0 with {} of its {} tests",
                seen.len(),
                want.len()
            ));
        }
    }
    Ok(())
}

struct Shared {
    queue: Mutex<VecDeque<Unit>>,
    cv: Condvar,
    remote_done: AtomicBool,
    /// A remote chunk was stopped there, or an acquire had to be killed (its command may outlive it): the run's dir
    /// there stays.
    unsettled: AtomicBool,
    cancel: AtomicBool,
    /// Test processes started here directly (the single-host path).
    tests: Registry,
    /// The running acquires.
    acquires: Registry,
    results: Mutex<Vec<(String, Unit, Ran)>>,
    notes: Mutex<Vec<String>>,
    /// What failed the stage: the message, and the reason the coverage gives for the tests left unrun.
    fatal: Mutex<Option<(String, String)>>,
    local: Mutex<HostTiming>,
    remote: Mutex<HostTiming>,
}

impl Shared {
    fn note(&self, s: String) {
        eprintln!("{s}");
        self.notes.lock().unwrap().push(s);
    }

    fn push_local(&self, units: Vec<Unit>) {
        self.queue.lock().unwrap().extend(units);
        self.cv.notify_all();
    }

    /// Stops remote chunk `i` there. Either way the run is unsettled: its run dir stays there, stop fence included (a
    /// late session that already claimed the grant then finds the fence and runs nothing).
    fn stop_remote(&self, ctx: &Ctx, i: usize) -> Result<(), String> {
        self.unsettled.store(true, Ordering::SeqCst);
        stage::stop(&ctx.peer, &ctx.self_sha, &ctx.key, &ctx.run_id, i)
    }

    /// Fails the stage (the first reason wins) and starts nothing more.
    fn fail(&self, msg: String, why: String) {
        self.note(msg.clone());
        let mut f = self.fatal.lock().unwrap();
        if f.is_none() {
            *f = Some((msg, why));
        }
        self.cancel.store(true, Ordering::SeqCst);
        self.cv.notify_all();
    }

    fn record(&self, host: &str, units: &[Unit], rans: Vec<Ran>, timing: &Mutex<HostTiming>) {
        let mut res = self.results.lock().unwrap();
        let mut t = timing.lock().unwrap();
        for (u, r) in units.iter().zip(rans) {
            t.procs.push(r.proc.clone());
            res.push((host.to_string(), u.clone(), r));
        }
    }

    /// Records the processes a chunk delivered before it broke, each with its unit (by id; one that names no unit of
    /// the chunk is a problem of its own, reported as unexpected by the coverage through its key).
    fn record_delivered(
        &self,
        host: &str,
        units: &[Unit],
        rans: Vec<Ran>,
        timing: &Mutex<HostTiming>,
    ) {
        for r in rans {
            match units.iter().find(|u| u.id == r.proc.unit) {
                Some(u) => self.record(host, std::slice::from_ref(u), vec![r], timing),
                None => self.note(format!(
                    "check: {host} delivered a result for {}, which is not of its chunk",
                    r.proc.unit
                )),
            }
        }
    }
}

/// One chunk's acquire: the host and `--duration`, this executable's arguments, its events file and log, its units, and
/// the host's timing it adds to.
struct Acquired<'a> {
    host: &'a str,
    d: u64,
    args: &'a [&'a std::ffi::OsStr],
    events: &'a Path,
    log: &'a Path,
    units: &'a [Unit],
    timing: &'a Mutex<HostTiming>,
}

/// Runs `leoctl acquire --hosts <host> --timed none --timeout 60 --duration <d> -- <this executable> <args>`, its
/// output to `log`, and classifies how the chunk ended from `events`.
fn run_acquired(ctx: &Ctx, sh: &Shared, a: Acquired) -> ChunkEnd {
    let Acquired {
        host,
        d,
        args,
        events,
        log,
        units,
        timing,
    } = a;
    let _ = std::fs::remove_file(events);
    let out = match std::fs::File::create(log).and_then(|f| Ok((f.try_clone()?, f))) {
        Ok(x) => x,
        Err(e) => return ChunkEnd::Refused(format!("{}: {e}", log.display())),
    };
    let t0 = unix_now();
    let child = Command::new("leoctl")
        .args([
            "acquire",
            "--hosts",
            host,
            "--timed",
            "none",
            "--timeout",
            &leo_lock::CHECK_QUEUE_TIMEOUT.to_string(),
            "--duration",
        ])
        .arg(d.to_string())
        .args(["--purpose", "check share", "--"])
        .arg(&ctx.me)
        .args(args)
        .stdin(Stdio::null())
        .stdout(out.0)
        .stderr(out.1)
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => return ChunkEnd::Refused(format!("leoctl: {e}")),
    };
    let id = ProcId::of(child.id() as i32);
    if let Some(p) = id {
        sh.acquires.lock().unwrap().insert((p.pid, p.start));
    }
    // acquire bounds itself (--timeout 60, --duration d); this bound only guards against a stuck acquire
    let limit = Duration::from_secs(d + 120);
    let started = Instant::now();
    let mut term_at: Option<Instant> = None;
    let code = loop {
        match child.try_wait() {
            Ok(Some(s)) => break status_code(s),
            Ok(None) => {}
            Err(_) => break 1,
        }
        if started.elapsed() > limit && term_at.is_none() {
            // SAFETY: a signal to the child this function started and has not reaped.
            unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
            term_at = Some(Instant::now());
        }
        if term_at.is_some_and(|t| t.elapsed() > KILL_AFTER) {
            let _ = child.kill();
            sh.unsettled.store(true, Ordering::SeqCst);
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    if let Some(p) = id {
        sh.acquires.lock().unwrap().remove(&(p.pid, p.start));
    }
    let ev = read_events(events);
    if let Some(a) = ev
        .as_ref()
        .ok()
        .and_then(|v| v.iter().find(|e| e["event"] == "admitted"))
        .and_then(|e| e["t"].as_f64())
    {
        timing.lock().unwrap().admitted((a - t0).max(0.0));
    }
    let log_text = std::fs::read_to_string(log).unwrap_or_default();
    classify(ev, units, code, &log_text)
}

fn tests_of(v: &[Unit]) -> usize {
    v.iter().map(|u| u.tests.len()).sum()
}

fn remote_lane(ctx: &Ctx, sh: &Shared) {
    let host = &ctx.peer.name;
    for (i, chunk) in ctx.lanes.chunks.iter().enumerate() {
        if sh.cancel.load(Ordering::SeqCst) {
            break;
        }
        let rest = || -> Vec<Unit> {
            ctx.lanes.chunks[i..]
                .iter()
                .flat_map(|c| c.units.clone())
                .collect()
        };
        let (events, log) = (
            ctx.work.join(format!("share-{i}.events")),
            ctx.work.join(format!("share-{i}.log")),
        );
        let n = i.to_string();
        let args: [&std::ffi::OsStr; 7] = [
            "share".as_ref(),
            "--plan".as_ref(),
            ctx.share_plan.as_os_str(),
            "--chunk".as_ref(),
            n.as_ref(),
            "--events".as_ref(),
            events.as_os_str(),
        ];
        let a = Acquired {
            host,
            d: ctx.durations[i],
            args: &args,
            events: &events,
            log: &log,
            units: &chunk.units,
            timing: &sh.remote,
        };
        match run_acquired(ctx, sh, a) {
            ChunkEnd::Done(rans) => sh.record(host, &chunk.units, rans, &sh.remote),
            ChunkEnd::NotAdmitted(why) => {
                let v = rest();
                sh.note(format!(
                    "check: {host} share not admitted ({why}); running its {} tests here",
                    tests_of(&v)
                ));
                sh.push_local(v);
                break;
            }
            ChunkEnd::Refused(why) => {
                sh.fail(
                    format!(
                        "check: {host} share refused before it launched ({why}): the stage fails"
                    ),
                    format!("{host}'s share refused"),
                );
                break;
            }
            ChunkEnd::Lost(why) => {
                match sh.stop_remote(ctx, i) {
                    Ok(()) => {
                        let v = rest();
                        sh.note(format!(
                            "check: {host} share lost ({why}); its stop there is confirmed; rerunning its {} tests here",
                            tests_of(&v)
                        ));
                        sh.push_local(v);
                    }
                    Err(left) => sh.fail(
                        format!(
                            "check: {host} share lost ({why}) and its stop there is unconfirmed ({left}): the stage fails"
                        ),
                        format!("{host}'s share lost and its stop unconfirmed"),
                    ),
                }
                break;
            }
            ChunkEnd::Broken { why, delivered } => {
                // never rerun: what came back is evidence (cleanup is still attempted)
                sh.record_delivered(host, &chunk.units, delivered, &sh.remote);
                let stop = match sh.stop_remote(ctx, i) {
                    Ok(()) => "its stop there is confirmed".to_string(),
                    Err(left) => format!("its stop there is unconfirmed ({left})"),
                };
                sh.fail(
                    format!("check: {host} share ended without its results ({why}); {stop}: the stage fails"),
                    format!("{host}'s share ended without its results"),
                );
                break;
            }
            ChunkEnd::Unknown(why) => {
                let stop = match sh.stop_remote(ctx, i) {
                    Ok(()) => "its stop there is confirmed".to_string(),
                    Err(left) => format!("its stop there is unconfirmed ({left})"),
                };
                sh.fail(
                    format!(
                        "check: {host} share in an unknown state ({why}); {stop}: the stage fails"
                    ),
                    format!("{host}'s share in an unknown state"),
                );
                break;
            }
        }
    }
}

/// The next chunk of this host's lane: units from the queue up to a chunk's estimate (at least one), once the queue
/// has any; None when it is empty for good or the stage is cancelled.
fn next_local_chunk(sh: &Shared) -> Option<Vec<Unit>> {
    let mut q = sh.queue.lock().unwrap();
    loop {
        if sh.cancel.load(Ordering::SeqCst) {
            return None;
        }
        if !q.is_empty() {
            let mut v = Vec::new();
            let mut est = 0.0;
            while let Some(u) = q.front() {
                if !v.is_empty() && est + u.cost > plan::CHUNK_SECS {
                    break;
                }
                est += u.cost;
                v.push(q.pop_front().unwrap());
            }
            return Some(v);
        }
        if sh.remote_done.load(Ordering::SeqCst) {
            return None;
        }
        q = sh.cv.wait_timeout(q, Duration::from_millis(200)).unwrap().0;
    }
}

fn local_lane(ctx: &Ctx, sh: &Shared) {
    let host = &ctx.local_host;
    let mut single = false;
    let mut n = 0;
    while let Some(units) = next_local_chunk(sh) {
        n += 1;
        if !single {
            let est: f64 = units.iter().map(|u| u.cost).sum();
            let specs: Vec<Spec> = units.iter().map(|u| long_spec(&ctx.manifest, u)).collect();
            let plan_path = ctx.work.join(format!("local-{n}.json"));
            let lp = crate::share::LocalPlan {
                host: host.clone(),
                units: specs,
            };
            if let Err(e) = write_atomic_synced(&plan_path, &serde_json::to_vec(&lp).unwrap()) {
                sh.fail(
                    format!("check: {}: {e}: the stage fails", plan_path.display()),
                    "the plan".into(),
                );
                return;
            }
            let (events, log) = (
                ctx.work.join(format!("local-{n}.events")),
                ctx.work.join(format!("local-{n}.log")),
            );
            let args: [&std::ffi::OsStr; 5] = [
                "local-share".as_ref(),
                "--plan".as_ref(),
                plan_path.as_os_str(),
                "--events".as_ref(),
                events.as_os_str(),
            ];
            let a = Acquired {
                host,
                d: plan::long_duration(est),
                args: &args,
                events: &events,
                log: &log,
                units: &units,
                timing: &sh.local,
            };
            match run_acquired(ctx, sh, a) {
                ChunkEnd::Done(rans) => {
                    sh.record(host, &units, rans, &sh.local);
                    continue;
                }
                ChunkEnd::NotAdmitted(why) => {
                    // the tests then take this host's GPU test lock themselves, as the single-host check does: the
                    // same lock admission takes for a grant here, so they never run beside a grant's GPU work
                    sh.note(format!(
                        "check: {host} grant not admitted ({why}); running this host's tests through its GPU test \
                         lock, as a single-host check does"
                    ));
                    single = true;
                }
                ChunkEnd::Refused(why) => {
                    return sh.fail(
                        format!("check: {host} grant refused ({why}): the stage fails"),
                        format!("{host}'s grant refused"),
                    );
                }
                ChunkEnd::Broken { why, delivered } => {
                    sh.record_delivered(host, &units, delivered, &sh.local);
                    return sh.fail(
                        format!("check: {host} chunk {n} ended without its results ({why}): the stage fails"),
                        format!("{host}'s chunk ended without its results"),
                    );
                }
                ChunkEnd::Lost(why) | ChunkEnd::Unknown(why) => {
                    return sh.fail(
                        format!("check: {host} chunk {n} ended without its results ({why}): the stage fails"),
                        format!("{host}'s chunk ended without its results"),
                    );
                }
            }
        }
        run_local_units(&ctx.manifest, &ctx.work, host, sh, units, n);
    }
}

fn run_local_units(m: &Manifest, work: &Path, host: &str, sh: &Shared, units: Vec<Unit>, n: usize) {
    // The tests take the GPU test lock themselves when not already under a grant.
    for u in units {
        if sh.cancel.load(Ordering::SeqCst) {
            return;
        }
        let spec = long_spec(m, &u);
        let log = work.join("logs").join(format!(
            "local-{n}-{}.log",
            u.id.replace(['/', ':', '#'], "_")
        ));
        match run::run(&spec, &log, false, &sh.tests, &mut |_| {}) {
            Ok(r) => sh.record(host, std::slice::from_ref(&u), vec![r], &sh.local),
            Err(e) => sh.note(format!("check: {} could not start: {e}", u.id)),
        }
    }
}

fn shared(host: &str, remote: HostTiming, queue: VecDeque<Unit>) -> Shared {
    Shared {
        queue: Mutex::new(queue),
        cv: Condvar::new(),
        remote_done: AtomicBool::new(false),
        unsettled: AtomicBool::new(false),
        cancel: AtomicBool::new(false),
        tests: Registry::default(),
        acquires: Registry::default(),
        results: Mutex::new(Vec::new()),
        notes: Mutex::new(Vec::new()),
        fatal: Mutex::new(None),
        local: Mutex::new(HostTiming {
            host: host.into(),
            ..HostTiming::default()
        }),
        remote: Mutex::new(remote),
    }
}

fn fallback(a: &Args, m: &Manifest, why: String) -> i32 {
    let host = "this host";
    let costs = crate::util::check_cache()
        .map(|root| Costs::load(&root.join("costs.json")))
        .unwrap_or_default();
    let units = plan::units(m, &costs, &BTreeMap::new(), &BTreeMap::new());
    let sh = Arc::new(shared(host, HostTiming::default(), VecDeque::new()));
    let t0 = Instant::now();
    let local = {
        let m = m.clone();
        let sh = sh.clone();
        let work = a.work.clone();
        std::thread::spawn(move || run_local_units(&m, &work, host, &sh, units, 0))
    };
    let sig = wait_for_lanes(&sh, || local.is_finished());
    finish(a, m, &sh, &[why], costs, t0.elapsed().as_secs_f64(), sig)
}
fn distributed(ctx: Ctx, a: &Args) -> i32 {
    let sh = Arc::new(shared(
        &ctx.local_host,
        ctx.staging.clone(),
        ctx.lanes.local.iter().cloned().collect(),
    ));
    eprintln!(
        "check: GPU tests on {} and {}: {} units here (~{:.0} s), {} chunks there (~{:.0} s, estimates)",
        ctx.local_host,
        ctx.peer.name,
        ctx.lanes.local.len(),
        ctx.lanes.local_est,
        ctx.lanes.chunks.len(),
        ctx.lanes.remote_est
    );
    let t0 = Instant::now();
    let ctx = Arc::new(ctx);
    let (c1, s1) = (ctx.clone(), sh.clone());
    let remote = std::thread::spawn(move || {
        remote_lane(&c1, &s1);
        s1.remote_done.store(true, Ordering::SeqCst);
        s1.cv.notify_all();
    });
    let (c2, s2) = (ctx.clone(), sh.clone());
    let local = std::thread::spawn(move || local_lane(&c2, &s2));
    let sig = wait_for_lanes(&sh, || remote.is_finished() && local.is_finished());
    let wall = t0.elapsed().as_secs_f64();
    // the chunks' output, held until here, with a header
    let mut logs: Vec<(String, PathBuf)> = Vec::new();
    for i in 0..ctx.lanes.chunks.len() {
        logs.push((
            format!("{}, chunk {i}", ctx.peer.name),
            ctx.work.join(format!("share-{i}.log")),
        ));
    }
    for n in 1.. {
        let p = ctx.work.join(format!("local-{n}.log"));
        if !p.exists() {
            break;
        }
        logs.push((format!("{}, chunk {n}", ctx.local_host), p));
    }
    for (what, p) in logs {
        if let Ok(t) = std::fs::read_to_string(&p)
            && !t.is_empty()
        {
            println!("== GPU tests on {what} ==");
            print!("{t}");
        }
    }
    let code = finish(
        a,
        &ctx.manifest,
        &sh,
        &ctx.notes,
        ctx.costs.clone(),
        wall,
        sig,
    );
    // this run's own dir there, once nothing of it can start or run there: the remote lane ended, every chunk there
    // delivered its results or never launched, and every acquire ended by itself (it held the only grant that could
    // launch one). A stopped run's dir stays, its stop fence too. Never a shared gc: other worktrees' runs, queued or
    // running, share the stage dir.
    if remote.is_finished()
        && !sh.unsettled.load(Ordering::SeqCst)
        && let Err(e) = stage::clean_run(&ctx.peer, &ctx.self_sha, &ctx.key, &ctx.run_id)
    {
        eprintln!(
            "check: cleaning this run's dir on {}: {}",
            ctx.peer.name,
            e.trim()
        );
    }

    code
}

fn wait_for_lanes(sh: &Shared, done: impl Fn() -> bool) -> i32 {
    let mut sig_at: Option<Instant> = None;
    let mut sig = 0;
    while !done() {
        let s = signal_pending();
        if s != 0 && sig_at.is_none() {
            sig = s;
            sig_at = Some(Instant::now());
            sh.cancel.store(true, Ordering::SeqCst);
            sh.cv.notify_all();
            run::signal_all(&sh.acquires, libc::SIGTERM);
            run::signal_all(&sh.tests, libc::SIGTERM);
        }
        if let Some(t) = sig_at {
            if t.elapsed() > KILL_AFTER {
                if run::signal_all(&sh.acquires, libc::SIGKILL) > 0 {
                    sh.unsettled.store(true, Ordering::SeqCst);
                }
                run::signal_all(&sh.tests, libc::SIGKILL);
            }
            // the remote stop of a lost chunk is bounded; past this, give up waiting
            if t.elapsed() > Duration::from_secs(180) {
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    if sig == 0 { signal_pending() } else { sig }
}

fn finish(
    a: &Args,
    m: &Manifest,
    sh: &Shared,
    notes: &[String],
    mut costs: Costs,
    wall: f64,
    sig: i32,
) -> i32 {
    let results = std::mem::take(&mut *sh.results.lock().unwrap());
    let mut res = Vec::new();
    let mut exits = Vec::new();
    let mut problems = Vec::new();
    costs.begin_long_measurement(m);
    let mut covered: BTreeSet<(String, String)> = BTreeSet::new();
    for (host, u, r) in &results {
        match &r.records {
            Ok(v) => res.extend(v.iter().map(|x| reconcile::Result {
                host: host.clone(),
                key: u.key.clone(),
                name: x.name.clone(),
                outcome: x.outcome,
            })),
            Err(e) => problems.push(format!(
                "  {} on {host}: its logfile does not parse: {e}",
                u.id
            )),
        }
        exits.push(reconcile::Exit {
            host: host.clone(),
            key: u.key.clone(),
            unit: u.id.clone(),
            names: u.tests.iter().map(|t| t.name.clone()).collect(),
            code: r.proc.code,
        });
        covered.extend(u.tests.iter().map(|t| (u.key.clone(), t.name.clone())));
        costs.record(u, r.proc.secs);
    }
    let mut cov = reconcile::reconcile(&expected(m), &res, &exits);
    let fatal = sh.fatal.lock().unwrap().clone();
    if let Some((_, why)) = &fatal {
        // the tests no unit ever ran were left unrun by the failure; those of a unit that ran stay missing
        let unrun = cov
            .missing
            .iter()
            .filter(|t| !covered.contains(*t))
            .cloned()
            .collect();
        cov.withhold(&unrun, why);
    }
    // the results as reconciled, for a reader or a comparison of runs
    let _ = write_atomic_synced(
        &a.work.join("gpu-results.json"),
        &serde_json::to_vec(&res).unwrap(),
    );
    let mut rep = Report::default();
    for n in notes.iter().chain(sh.notes.lock().unwrap().iter()) {
        rep.push(n.clone());
    }
    rep.push(format!("GPU stage wall {wall:.1} s"));
    let local_t = sh.local.lock().unwrap().clone();
    let remote_t = sh.remote.lock().unwrap().clone();
    rep.lines.extend(local_t.lines());
    if !remote_t.host.is_empty() {
        rep.lines.extend(remote_t.lines());
    }
    if let Ok(o) = Command::new("leoctl")
        .args(["--json", "quiet", "status"])
        .stdin(Stdio::null())
        .output()
        && let Some(q) = crate::report::quiet_line(&String::from_utf8_lossy(&o.stdout))
    {
        rep.push(q);
    }
    rep.lines.extend(cov.lines());
    rep.lines.extend(problems.iter().cloned());
    if sig != 0 {
        rep.push(format!("check: interrupted by signal {sig}"));
    }
    rep.emit(a.report.as_deref());
    if sig == 0 && fatal.is_none() && cov.ok() && problems.is_empty() {
        costs.settle();
        if let (Ok(cache), Ok(b)) = (
            crate::util::check_cache(),
            serde_json::to_vec_pretty(&costs),
        ) {
            let _ = write_atomic_synced(&cache.join("costs.json"), &b);
        }
    }
    if sig != 0 {
        128 + sig
    } else if cov.ok() && problems.is_empty() && fatal.is_none() {
        0
    } else {
        1
    }
}
/// `seed-fixtures --host NAME`: copies the fixtures the remote host lacks (or holds corrupt) into its store, each
/// verified there before its rename. An explicit operator step: a check never copies fixtures.
pub fn seed_fixtures(host: &str, ws: &Path) -> i32 {
    let r = (|| -> Result<(), String> {
        let paths = leo_paths::Paths::from_env().map_err(|e| e.to_string())?;
        let cfg = Hosts::load(paths.config_file())?;
        let h = cfg
            .host(host)
            .filter(|h| !h.ssh.is_empty())
            .ok_or(format!("leo.toml has no host {host} with an ssh alias"))?;
        let local = Install::parse(
            &std::fs::read_to_string(paths.install_record()).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("this host's sync record: {e}"))?;
        let me = std::env::current_exe().map_err(|e| e.to_string())?;
        let mut hashes = HashCache::open(Some(paths.cache_dir().join("check/hashes.json")));
        // Keep the original identity through the peer probe and fixture scan. Bootstrap refuses a replacement.
        let self_sha = hashes
            .sha256(&me)
            .map_err(|e| format!("{}: {e}", me.display()))?;
        let _preparing = stage::cache::preparing(&paths)?;
        let peer = match stage::probe(h, &self_sha, &local) {
            PeerCheck::Ok(p) => p,
            PeerCheck::Fallback(w) | PeerCheck::Fail(w) => return Err(w),
        };
        let fx: Vec<Fixture> = stage::fixtures(ws, paths.data_dir(), &mut hashes)?;
        hashes.save();
        if !peer.has_self {
            stage::bootstrap(&peer, ws, &me, &self_sha)?;
        }
        let inv = stage::inventory(&peer, &self_sha, &fx)?;
        for f in &fx {
            match inv.fixtures.get(&f.id) {
                Some(None) => eprintln!("{}: present", f.rel),
                other => {
                    eprintln!(
                        "{}: {}; seeding",
                        f.rel,
                        other.cloned().flatten().unwrap_or_else(|| "missing".into())
                    );
                    let t0 = Instant::now();
                    let b = stage::seed(&peer, &self_sha, f)?;
                    eprintln!(
                        "{}: {} MB in {:.1} s",
                        f.rel,
                        b / 1_000_000,
                        t0.elapsed().as_secs_f64()
                    );
                }
            }
        }
        Ok(())
    })();
    match r {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("leo-check seed-fixtures: {e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logfile::{Outcome, Record};
    use crate::manifest::Test;
    use crate::report::{Proc, Waits};

    #[test]
    fn the_epoch_decides_go_fallback_or_fail() {
        let st = |epoch: &str, queue: &str| {
            format!(
                "{{\"schema\":1,\"event\":\"status\",\"epoch\":{epoch},\"lease_queue\":{queue},\"lease_queue_error\":null}}\n"
            )
        };
        assert!(matches!(
            epoch_verdict(&st(r#"{"state":"none"}"#, "[]")),
            Fallback(_)
        ));
        assert!(matches!(
            epoch_verdict(&st(r#"{"state":"committed"}"#, "[]")),
            Go(())
        ));
        assert!(matches!(
            epoch_verdict(&st(r#"{"state":"committed"}"#, "null")),
            Fail(_)
        ));
        for s in ["unreadable", "lease_host", "pending", "weird"] {
            let e = format!("{{\"state\":\"{s}\",\"detail\":\"d\"}}");
            assert!(matches!(epoch_verdict(&st(&e, "[]")), Fail(_)), "{s}");
        }
        assert!(matches!(epoch_verdict(&st(r#"{}"#, "[]")), Fail(_)));
        assert!(matches!(epoch_verdict("garbage"), Fail(_)));
        assert!(matches!(epoch_verdict(""), Fail(_)));
    }

    #[test]
    fn nesting_and_config() {
        let d = tempfile::tempdir().unwrap();
        let lock = d.path().join("timed.lock");
        assert!(nested(true, false, &lock).is_some());
        assert!(nested(false, true, &lock).is_none(), "no file: not held");
        std::fs::write(&lock, "").unwrap();
        let f = std::fs::File::open(&lock).unwrap();
        use std::os::fd::AsRawFd;
        // SAFETY: flock on a descriptor this test owns.
        unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_SH) };
        assert!(
            nested(false, true, &lock).is_none(),
            "held shared (inside a check)"
        );
        // SAFETY: as above.
        unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) };
        assert!(
            nested(false, true, &lock).is_some(),
            "held exclusively (under acquire)"
        );
        assert!(nested(false, false, &lock).is_none(), "no marker");
        let cfg = Hosts::parse(
            "lock_host = \"host-b\"\n[[hosts]]\nname = \"host-a\"\nrank = 0\naddr = \"10.0.0.1\"\nssh = \"a\"\n\
             [[hosts]]\nname = \"host-b\"\nrank = 1\naddr = \"10.0.0.2\"\nssh = \"b\"\n",
        )
        .unwrap();
        assert!(matches!(config_verdict(&cfg, |a| a == "10.0.0.2"), Go(h) if h.name == "host-a"));
        assert!(matches!(config_verdict(&cfg, |_| false), Fallback(_)));
    }

    fn unit(id: &str, names: &[&str]) -> Unit {
        Unit {
            id: id.into(),
            key: id.into(),
            group: None,
            tests: names
                .iter()
                .map(|n| Test {
                    name: n.to_string(),
                    ignored: false,
                })
                .collect(),
            cost: 1.0,
            bytes: 0,
            pin: None,
            doc: false,
        }
    }

    fn ran(id: &str, names: &[&str], code: i32) -> Ran {
        Ran {
            proc: Proc {
                unit: id.into(),
                secs: 1.0,
                code,
                waits: Waits::default(),
            },
            records: Ok(names
                .iter()
                .map(|n| Record {
                    name: n.to_string(),
                    outcome: Outcome::Ok,
                    msg: None,
                })
                .collect()),
        }
    }

    /// Real cargo and rustdoc on a small Rust 2024 package (offline, no dependencies): normal, ignored and
    /// `compile_fail` doctests, which rustdoc runs in more than one harness, all listed and all reconciled.
    #[test]
    #[ignore = "check-long: runs separate Cargo and rustdoc processes to list and reconcile doctests"]
    fn doctests_of_every_rustdoc_harness_are_collected_long() {
        let d = tempfile::tempdir().unwrap();
        let ws = d.path();
        std::fs::create_dir_all(ws.join("src")).unwrap();
        std::fs::write(
            ws.join("Cargo.toml"),
            "[package]\nname = \"dt\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[workspace]\n",
        )
        .unwrap();
        std::fs::write(
            ws.join("src/lib.rs"),
            "/// ```\n/// assert_eq!(dt::add(1, 1), 2);\n/// ```\n/// ```ignore\n/// not rust\n/// ```\n/// ```compile_fail\n\
             /// let x: u32 = \"no\";\n/// ```\npub fn add(a: i32, b: i32) -> i32 { a + b }\n",
        )
        .unwrap();
        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
        let mut env: BTreeMap<String, String> = std::env::vars()
            .filter(|(k, _)| !k.starts_with("CARGO"))
            .collect();
        env.insert(
            "CARGO_TARGET_DIR".into(),
            ws.join("target").display().to_string(),
        );
        env.insert("CARGO_NET_OFFLINE".into(), "true".into());
        let lock = Command::new(&cargo)
            .arg("generate-lockfile")
            .current_dir(ws)
            .env_clear()
            .envs(&env)
            .output()
            .unwrap();
        assert!(
            lock.status.success(),
            "{}",
            String::from_utf8_lossy(&lock.stderr)
        );
        let set = doc_tests(&cargo, ws, "dt", Some(&env)).unwrap();
        assert_eq!(set.tests.len(), 3, "{set:?}");
        assert_eq!(set.tests.iter().filter(|t| t.ignored).count(), 1);
        let m = Manifest {
            binaries: vec![],
            doctests: vec![set],
        };
        let u = plan::units(&m, &Costs::default(), &BTreeMap::new(), &BTreeMap::new()).remove(0);
        let spec = doc_spec(&u, Path::new(&cargo), ws, env);
        let r = run::run(
            &spec,
            &ws.join("doc.log"),
            true,
            &Registry::default(),
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(r.proc.code, 0);
        let rec = r.records.unwrap();
        let res: Vec<reconcile::Result> = rec
            .iter()
            .map(|x| reconcile::Result {
                host: "h".into(),
                key: u.key.clone(),
                name: x.name.clone(),
                outcome: x.outcome,
            })
            .collect();
        let cov = reconcile::reconcile(&expected(&m), &res, &[]);
        assert!(cov.ok(), "{:?} {rec:?}", cov.lines());
        assert_eq!(
            cov.lines()[0],
            "coverage: 3 tests (1 ignored, 3 doctests) in the manifest, each run once: 2 passed, 0 failed"
        );
    }
    #[test]
    fn chunk_ends_are_certain_only_with_proof() {
        use std::io::{Error, ErrorKind};
        let units = [unit("u", &["a", "b"])];
        let none = || Err(Error::from(ErrorKind::NotFound));
        let timeout = format!("INFO acquire ...\nERROR {ADMISSION_TIMEOUT} gpu 0\n");
        // only acquire's own admission timeout, with no command started, is a proven non-admission
        assert!(
            matches!(classify(none(), &units, 75, &timeout), ChunkEnd::NotAdmitted(w) if w.contains("75"))
        );
        assert!(matches!(
            classify(none(), &units, 75, "not admitted: an anchor refused"),
            ChunkEnd::Refused(_)
        ));
        assert!(matches!(
            classify(none(), &units, 4, &timeout),
            ChunkEnd::Refused(_)
        ));
        // an events file that does not read: unknown, never "no file"
        let denied = || Err(Error::from(ErrorKind::PermissionDenied));
        assert!(matches!(
            classify(denied(), &units, 75, &timeout),
            ChunkEnd::Unknown(_)
        ));
        let ev = |v: serde_json::Value| Ok(vec![serde_json::json!({"event":"admitted"}), v]);
        let refused = ev(serde_json::json!({"event":"refused","why":"no offer: x"}));
        assert!(
            matches!(classify(refused, &units, 75, ""), ChunkEnd::Refused(w) if w == "no offer: x")
        );
        let unreadable = Ok(vec![serde_json::json!({"event":"unreadable"})]);
        assert!(matches!(
            classify(unreadable, &units, 1, ""),
            ChunkEnd::Unknown(_)
        ));
        // launched and ended with no recorded loss (the share itself killed, say): not proof of a transport loss
        assert!(matches!(
            classify(
                ev(serde_json::json!({"event":"launching"})),
                &units,
                124,
                ""
            ),
            ChunkEnd::Broken { why, .. } if why.contains("no transport loss recorded")
        ));
        let lost = Ok(vec![
            serde_json::json!({"event":"launching"}),
            serde_json::json!({"event":"lost","why":"signal 15"}),
        ]);
        assert!(matches!(classify(lost, &units, 143, ""), ChunkEnd::Lost(w) if w == "signal 15"));
        // only a pure transport loss may be rerun: a refusal there, an invalid completion, a delivered failure or a
        // delivered record that does not read break the chunk, and what was delivered is kept
        let launched_then = |extra: Vec<serde_json::Value>| {
            let mut v = vec![serde_json::json!({"event":"launching"})];
            v.extend(extra);
            v.push(serde_json::json!({"event":"lost","why":"the session ended"}));
            Ok(v)
        };
        let refused = launched_then(vec![
            serde_json::json!({"event":"remote-refused","why":"the lease does not verify here"}),
        ]);
        assert!(
            matches!(classify(refused, &units, 3, ""), ChunkEnd::Broken { why, .. } if why.contains("refused there"))
        );
        let invalid = Ok(vec![
            serde_json::json!({"event":"launching"}),
            serde_json::json!({"event":"invalid","why":"a done event that does not verify"}),
        ]);
        assert!(
            matches!(classify(invalid, &units, 3, ""), ChunkEnd::Broken { why, .. } if why.contains("does not verify"))
        );
        let proc =
            |r: Ran| serde_json::json!({"event":"remote","remote":{"event":"proc","ran": r}});
        let units2 = [unit("u", &["a", "b"]), unit("w", &["c"])];
        let failed = launched_then(vec![proc(ran("u", &["a", "b"], 101))]);
        match classify(failed, &units2, 3, "") {
            ChunkEnd::Broken { why, delivered } => {
                assert!(why.contains("u exited 101"), "{why}");
                assert_eq!(delivered.len(), 1);
            }
            other => panic!("{other:?}"),
        }
        let local_failed = launched_then(vec![
            serde_json::json!({"event":"proc","ran": ran("u", &["a"], 101)}),
        ]);
        assert!(matches!(
            classify(local_failed, &units2, 3, ""),
            ChunkEnd::Broken { .. }
        ));
        let torn = launched_then(vec![
            serde_json::json!({"event":"remote","remote":{"event":"proc","ran": 7}}),
        ]);
        assert!(
            matches!(classify(torn, &units2, 3, ""), ChunkEnd::Broken { why, .. } if why.contains("does not read"))
        );
        // any delivered non-zero exit is evidence, 143 and 137 too: a signal at the session's end cannot be told from an
        // independent one
        for code in [143, 137] {
            let stopped = launched_then(vec![proc(ran("u", &["a", "b"], code))]);
            assert!(
                matches!(classify(stopped, &units2, 3, ""), ChunkEnd::Broken { ref why, .. } if why == &format!("u exited {code} before the session ended")),
                "{code}"
            );
        }
        // ... also when a later process completed
        let later = launched_then(vec![
            proc(ran("u", &["a", "b"], 137)),
            proc(ran("w", &["c"], 0)),
        ]);
        assert!(matches!(
            classify(later, &units2, 3, ""),
            ChunkEnd::Broken { delivered, .. } if delivered.len() == 2
        ));
        let aborted = launched_then(vec![proc(ran("u", &["a"], 134))]);
        assert!(matches!(
            classify(aborted, &units2, 3, ""),
            ChunkEnd::Broken { .. }
        ));
        let passed = launched_then(vec![proc(ran("u", &["a", "b"], 0))]);
        assert!(matches!(
            classify(passed, &units2, 3, ""),
            ChunkEnd::Lost(_)
        ));
        // the session's other ends (the share records them `invalid`): never a loss, whatever was delivered
        for why in [
            "the remote command exited 127 without a result",
            "the remote command exited 1 without a result",
            "the remote command exited 0 without a result",
            "the remote command exited 75 without a result",
            "the session's output ended but ssh did not exit",
        ] {
            let end = Ok(vec![
                serde_json::json!({"event":"launching"}),
                proc(ran("u", &["a", "b"], 0)),
                serde_json::json!({"event":"invalid","why": why}),
            ]);
            assert!(
                matches!(classify(end, &units2, 3, ""), ChunkEnd::Broken { why: w, delivered } if w == why && delivered.len() == 1),
                "{why}"
            );
        }
        // a delivered process is checked against its unit before a loss may be rerun
        let with_records = |id: &str, code: i32, recs: &[(&str, Outcome)]| {
            let mut r = ran(id, &[], code);
            r.records = Ok(recs
                .iter()
                .map(|(n, o)| Record {
                    name: n.to_string(),
                    outcome: *o,
                    msg: None,
                })
                .collect());
            r
        };
        let mut units3 = units2.to_vec();
        units3[0].tests.push(Test {
            name: "z".into(),
            ignored: true,
        });
        let (ok, ign, failed) = (Outcome::Ok, Outcome::Ignored, Outcome::Failed);
        let table: Vec<(&str, Vec<Ran>, Option<&str>)> = vec![
            // valid: each delivered process finished (0), complete; the rest of the chunk never reported
            (
                "complete",
                vec![with_records("u", 0, &[("a", ok), ("b", ok), ("z", ign)])],
                None,
            ),
            (
                "two in order",
                vec![
                    with_records("u", 0, &[("a", ok), ("b", ok), ("z", ign)]),
                    with_records("w", 0, &[("c", ok)]),
                ],
                None,
            ),
            // invalid: each is evidence
            (
                "cut, partial",
                vec![with_records("u", 143, &[("a", ok)])],
                Some("u exited 143"),
            ),
            (
                "cut, nothing",
                vec![with_records("u", 137, &[])],
                Some("u exited 137"),
            ),
            (
                "complete then cut",
                vec![
                    with_records("u", 0, &[("a", ok), ("b", ok), ("z", ign)]),
                    with_records("w", 143, &[]),
                ],
                Some("w exited 143"),
            ),
            (
                "finished, none",
                vec![with_records("u", 0, &[])],
                Some("u exited 0 with 0 of its 3 tests"),
            ),
            (
                "finished, missing",
                vec![with_records("u", 0, &[("a", ok), ("z", ign)])],
                Some("with 2 of its 3"),
            ),
            (
                "twice",
                vec![with_records("u", 0, &[("a", ok), ("a", ok), ("b", ok)])],
                Some("u reported a twice"),
            ),
            (
                "twice, cut",
                vec![with_records("u", 143, &[("a", ok), ("a", ok)])],
                Some("u exited 143"),
            ),
            (
                "outside",
                vec![with_records(
                    "u",
                    0,
                    &[("a", ok), ("b", ok), ("z", ign), ("q", ok)],
                )],
                Some("q, which"),
            ),
            (
                "ignored, required",
                vec![with_records("u", 0, &[("a", ign), ("b", ok), ("z", ign)])],
                Some("a ignored"),
            ),
            (
                "run, ignored",
                vec![with_records("u", 0, &[("a", ok), ("b", ok), ("z", ok)])],
                Some("z ok"),
            ),
            (
                "failed",
                vec![with_records(
                    "u",
                    0,
                    &[("a", failed), ("b", ok), ("z", ign)],
                )],
                Some("a failed"),
            ),
            (
                "refusal even with a contradictory exit",
                vec![with_records(
                    "u",
                    0,
                    &[("a", Outcome::Refused), ("b", ok), ("z", ign)],
                )],
                Some("a refused"),
            ),
            (
                "other exit",
                vec![with_records("u", 1, &[])],
                Some("u exited 1"),
            ),
            (
                "not its unit",
                vec![with_records("w", 0, &[("c", ok)])],
                Some("not the chunk's next unit"),
            ),
            (
                "unit twice",
                vec![
                    with_records("u", 0, &[("a", ok), ("b", ok), ("z", ign)]),
                    with_records("u", 0, &[("a", ok), ("b", ok), ("z", ign)]),
                ],
                Some("not the chunk's next unit"),
            ),
        ];
        for (case, delivered, want) in table {
            let n = delivered.len();
            let end = launched_then(delivered.into_iter().map(proc).collect());
            match (classify(end, &units3, 3, ""), want) {
                (ChunkEnd::Lost(_), None) => {}
                (ChunkEnd::Broken { why, delivered }, Some(w)) => {
                    assert!(why.contains(w), "{case}: {why}");
                    assert_eq!(
                        delivered.len(),
                        n,
                        "{case}: the delivered processes are kept"
                    );
                }
                (other, _) => panic!("{case}: {other:?}"),
            }
        }
        let done = |r: Vec<Ran>| {
            Ok(vec![
                serde_json::json!({"event":"launching"}),
                serde_json::json!({"event":"done","results": r}),
            ])
        };
        assert!(matches!(
            classify(done(vec![ran("u", &["a", "b"], 0)]), &units, 0, ""),
            ChunkEnd::Done(_)
        ));
        // a verified done is evidence as it is: an abort with tests missing is reported, not rerun
        assert!(
            matches!(classify(done(vec![ran("u", &["a"], 134)]), &units, 0, ""), ChunkEnd::Done(r) if r[0].proc.code == 134)
        );
        assert!(matches!(
            classify(done(vec![]), &units, 0, ""),
            ChunkEnd::Unknown(_)
        ));
        assert!(matches!(
            classify(done(vec![ran("v", &["a", "b"], 0)]), &units, 0, ""),
            ChunkEnd::Unknown(_)
        ));
    }
}
