//! Lease epochs in leoctl: which path a lock-touching command takes ([`route`]), the scoped `acquire`
//! ([`acquire`]), the offer channel between it and its command ([`Offers`], [`request_offer`]), the launcher's
//! verification ([`verify_launch`]), `leoctl lease verify` ([`verify_cmd`]) and the status of the epoch and its
//! leases ([`status_report`]). The library is `leo_lock` (`Layout`, `Admission`, `verify`); see docs/leases.md
//! sections 3 and 13. Only `leoctl epoch` begins or ends an epoch.
//!
//! Exit codes of the scoped paths: 75 a transition, an epoch that does not admit, an admission timeout, an anchor
//! that cannot be reached or refuses, a lease that does not verify, an attach with no live generation to attach to
//! (`NoSegment`, `SegmentGone`), or a missing epoch; 4
//! `--shm fill` (only `leoctl hold` fills), or a launch under a lease that does not cover every host with shm none or
//! attach; 2 an unknown host name, `--generation` without `--shm attach`; 1 an acquire under a lease, and other
//! failures.

use std::fs;
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::{Duration, Instant};

use leo_lock::{
    Admission, AdmissionError, AnchorLink, Authority, Capability, FD_OFFER, Gate, Grant, Handoff,
    HostSet, LEASE_ENV, Layout, Nested, NestedDecision, OFFER_ENV, PipeStream, Scope,
    SegmentRequest, Shm, Timed,
};
use leo_paths::host::{Ssh, install_signals, owns_addr, sh_quote, signal_pending, utc_iso};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::launch::{Config, Res, config_path, fail};
use crate::lock_cmd::EXIT_TIMEOUT;

/// The transition code: every refusal of a scoped path that is not the caller's mistake.
pub(crate) const EXIT_TRANSITION: i32 = EXIT_TIMEOUT;
/// How long acquire's end waits for its anchors' ssh to end before it kills those processes.
const ANCHOR_WAIT: Duration = Duration::from_secs(10);
/// The longest claim window an offer request may ask for.
const MAX_CLAIM: Duration = Duration::from_secs(120);
/// The longest offer request or reply line.
const MAX_LINE: usize = 8192;

/// `--timed` of a scoped acquire.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum TimedArg {
    Exclusive,
    Shared,
    None,
}

/// `--shm` of a scoped acquire.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum ShmArg {
    None,
    Attach,
    Fill,
}

fn timed_of(t: TimedArg) -> Timed {
    match t {
        TimedArg::Exclusive => Timed::Exclusive,
        TimedArg::Shared => Timed::Shared,
        TimedArg::None => Timed::None,
    }
}

fn timed_name(t: Timed) -> &'static str {
    match t {
        Timed::Exclusive => "exclusive",
        Timed::Shared => "shared",
        Timed::None => "none",
    }
}

fn shm_name(s: Shm) -> &'static str {
    match s {
        Shm::None => "none",
        Shm::Attach => "attach",
        Shm::Fill => "fill",
    }
}

/// This host's layout, in its state dir.
pub(crate) fn layout() -> Result<Layout, String> {
    leo_paths::Paths::from_env()
        .map(|p| Layout::new(p.state_dir()))
        .map_err(|e| e.to_string())
}

/// The gate of this host's state dir; a state dir that cannot be found refuses.
pub(crate) fn gate() -> Gate {
    match layout() {
        Ok(l) => l.gate(),
        Err(e) => Gate::Refused(format!("the state dir: {e}")),
    }
}

/// Whether this process says it runs under a lease (`LEO_LEASE` set); only verification proves it.
pub(crate) fn under_lease() -> bool {
    std::env::var_os(LEASE_ENV).is_some()
}

/// The commands the gate applies to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cmd {
    Acquire,
    Run,
    Stop,
    Verify,
    /// `hold`: scoped outside a lease only.
    Hold,
    /// `request-release`: scoped outside a lease only.
    RequestRelease,
    /// `segment`: scoped outside a lease only.
    Segment,
    /// `sync`: scoped under a lease only.
    Sync,
    /// `serve`: cooperative outside a lease, exclusive under one.
    Serve,
    /// `stop --service`: scoped outside a lease only.
    StopService,
    /// Epoch commands inspect and recover the journal themselves.
    Epoch {
        begin: bool,
    },
}

/// Which path a command takes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// Bootstrap, recovery or observation without a grant.
    Bootstrap,
    /// The scoped code.
    Scoped,
    /// Refused with this exit code and message; nothing else runs.
    Refuse(i32, String),
}

const BEGIN: &str = "on the lock host run `leoctl epoch plan`, then \
                     `leoctl epoch begin --frozen` (docs/leases.md section 7)";

/// The decision table of docs/leases.md section 3. A lease marker alone never grants access:
/// commands accepting one must verify the inherited descriptors, including on a remote host.
pub(crate) fn route(cmd: Cmd, gate: &Gate, lease: bool) -> Route {
    let refused = |why: &str| Route::Refuse(EXIT_TRANSITION, why.to_owned());
    let not_under = |what: &str| refused(&format!("{what} is not available under a lease"));
    match (cmd, gate) {
        (cmd, Gate::NoEpoch) => {
            let name = match cmd {
                Cmd::Acquire => "acquire",
                Cmd::Run => "run",
                Cmd::Hold => "hold",
                Cmd::RequestRelease => "request-release",
                Cmd::Segment => "segment",
                Cmd::Serve => "serve",
                Cmd::Verify => "lease verify",
                Cmd::Sync | Cmd::Stop | Cmd::StopService | Cmd::Epoch { .. } => {
                    // A claimed lease must not turn into a bootstrap command.
                    return if lease {
                        refused(
                            "LEO_LEASE is set with no lease epoch; unset LEO_LEASE and try again; nothing was started",
                        )
                    } else {
                        Route::Bootstrap
                    };
                }
            };
            refused(&format!(
                "no lease epoch: `leoctl {name}` needs one; {BEGIN}; nothing was started"
            ))
        }
        (Cmd::Verify, _) => Route::Scoped,
        (Cmd::Acquire, _) if lease => Route::Refuse(
            1,
            "this process already runs under a lease: acquire does not nest".into(),
        ),
        (Cmd::Epoch { .. }, _) if lease => Route::Refuse(
            1,
            "this process runs under a lease: an epoch is not begun or ended from inside one"
                .into(),
        ),
        (Cmd::Run | Cmd::Stop | Cmd::Sync | Cmd::Serve, _) if lease => Route::Scoped,
        (Cmd::Hold, _) if lease => not_under("hold"),
        (Cmd::RequestRelease, _) if lease => not_under("request-release"),
        (Cmd::Segment, _) if lease => not_under("segment"),
        (Cmd::StopService, _) if lease => not_under("stop --service"),
        (Cmd::Epoch { begin: false }, _) => Route::Bootstrap,
        (Cmd::Epoch { begin: true }, Gate::Scoped) => {
            refused("a lease epoch is already committed; nothing was changed")
        }
        (_, Gate::Refused(why)) => refused(&format!("{why}; nothing was taken")),
        (Cmd::Acquire, Gate::Scoped) => Route::Scoped,
        (Cmd::Run | Cmd::Stop, Gate::Scoped) => refused(
            "a lease epoch is committed: run it under `leoctl acquire --timeout S --duration S -- leoctl ...`",
        ),
        (
            Cmd::Hold | Cmd::RequestRelease | Cmd::Segment | Cmd::Serve | Cmd::StopService,
            Gate::Scoped,
        ) => Route::Scoped,
        (Cmd::Sync, Gate::Scoped) => refused(
            "a lease epoch is committed: run sync under `leoctl acquire --hosts all --timeout S --duration S -- leoctl sync`",
        ),
    }
}

/// `--hosts`: `all` (also the default) or a comma list of leo.toml `[[hosts]]` names (exit 2 for another name).
pub(crate) fn parse_hosts(cfg: &Config, spec: Option<&str>) -> Res<HostSet> {
    let all = (1u32 << cfg.hosts.len()) - 1;
    let spec = spec.unwrap_or("all").trim();
    if spec == "all" {
        return Ok(HostSet::new(all).expect("at least one host"));
    }
    let mut bits = 0;
    for name in spec.split(',').map(str::trim) {
        let Some(i) = cfg.hosts.iter().position(|h| h.name == name) else {
            return Err(fail(
                2,
                format!(
                    "--hosts {spec:?}: {name:?} is not a [[hosts]] name of leo.toml ({}) or `all`",
                    host_names(cfg, all).join(", ")
                ),
            ));
        };
        bits |= 1 << i;
    }
    HostSet::new(bits).ok_or_else(|| fail(2, "--hosts names no host"))
}

/// The leo.toml names of the hosts in `bits`, ascending.
pub(crate) fn host_names(cfg: &Config, bits: u32) -> Vec<String> {
    (0..cfg.hosts.len())
        .filter(|i| bits >> i & 1 == 1)
        .map(|i| cfg.hosts[i].name.clone())
        .collect()
}

/// The ssh of host `host`'s anchor: batch mode, the host key pinned (the link is what authenticates the anchor),
/// keep-alives so a dead link ends, and the host's recorded `leo` run as `lease-anchor` on its standard streams.
pub(crate) fn anchor_argv(alias: &str, leo: &Path, host: u32) -> Vec<String> {
    let remote = format!(
        "exec {} lease-anchor --host {host}",
        sh_quote(&leo.to_string_lossy())
    );
    Ssh::SESSION.argv(&[], alias, Some(&remote))
}

/// The scoped acquire's arguments.
pub(crate) struct AcquireArgs {
    pub timeout: u64,
    pub duration: u64,
    pub purpose: Option<String>,
    pub hosts: Option<String>,
    /// `--any-host`: candidate hosts in order of preference (with `--timed none` only).
    pub any_host: Option<String>,
    pub timed: Option<TimedArg>,
    pub shm: Option<ShmArg>,
    /// `--generation` of `--shm attach` (default: the lock host's advertised generation).
    pub generation: Option<String>,
    pub cmd: Vec<String>,
}

/// `leoctl acquire` under a committed epoch: admits the scope, runs the command under the grant, and ends the
/// lease (see docs/leases.md section 13.1).
pub(crate) fn acquire(a: AcquireArgs) -> i32 {
    match acquire_res(a, None) {
        Ok(code) => code,
        Err(f) => {
            tracing::error!(code = f.code, "[lease] {}", f.msg);
            f.code
        }
    }
}

/// A fresh, synced refusal event proves a pre-grant miss. A command can also
/// exit 75, so its status alone, or an unreadable or missing file, proves nothing.
pub(crate) fn acquire_check(a: AcquireArgs, events: &Path) -> i32 {
    if !matches!(fs::symlink_metadata(events), Err(e) if e.kind() == io::ErrorKind::NotFound) {
        tracing::error!(
            "check-share requires a fresh events file: {}",
            events.display()
        );
        return 1;
    }
    let attempt = || {
        if let Route::Refuse(code, why) = route(Cmd::Acquire, &gate(), under_lease()) {
            return Err(fail(code, why));
        }
        let fd = |name| {
            std::env::var(name)
                .ok()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| fail(1, format!("missing or invalid {name}")))
        };
        acquire_res(
            a,
            Some((fd("LEO_CHECK_LOCK_FD")?, fd("LEO_TIMED_LOCK_FD")?)),
        )
    };
    check_outcome(events, attempt())
}

fn check_outcome(events: &Path, result: Res<i32>) -> i32 {
    match result {
        Ok(code) => code,
        Err(f) => {
            tracing::info!("[lease] check-share unavailable: {}", f.msg);
            let result = fs::File::create_new(events).and_then(|mut file| {
                writeln!(file, "{}", json!({"event":"not-admitted", "why": f.msg}))?;
                file.sync_data()
            });
            if let Err(e) = result {
                tracing::error!("cannot record check-share refusal: {e}");
                return 1;
            }
            EXIT_TRANSITION
        }
    }
}

/// For a check share, every error here precedes the grant. After admission,
/// always return the command outcome as Ok, even when launch itself fails.
fn acquire_res(a: AcquireArgs, check: Option<(RawFd, RawFd)>) -> Res<i32> {
    let deadline = Instant::now()
        .checked_add(Duration::from_secs(a.timeout))
        .ok_or_else(|| fail(2, format!("--timeout {}: too large", a.timeout)))?;
    if a.shm == Some(ShmArg::Fill) {
        return Err(fail(
            crate::launch::EXIT_REFUSED,
            "--shm fill: only `leoctl hold` fills a segment; attach to it with --shm attach",
        ));
    }
    if a.generation.is_some() && a.shm != Some(ShmArg::Attach) {
        return Err(fail(2, "--generation needs --shm attach"));
    }
    let layout = layout().map_err(|e| fail(EXIT_TRANSITION, e))?;
    crate::launch::on_lock_host("leases are admitted")?;
    let cfg = Config::load(&config_path()?)?;
    if let Some(spec) = &a.any_host {
        return acquire_any(&a, spec, &layout, &cfg, deadline);
    }
    let hosts = parse_hosts(&cfg, a.hosts.as_deref())?;
    let timed = timed_of(a.timed.unwrap_or(TimedArg::Exclusive));
    let attach = a.shm == Some(ShmArg::Attach);
    let scope = Scope {
        hosts,
        timed,
        shm: if attach { Shm::Attach } else { Shm::None },
    };
    let (n, lock_host) = (cfg.hosts.len() as u32, cfg.lock_index() as u32);
    if check.is_some() && (hosts.contains(lock_host) || hosts.bits().count_ones() != 1) {
        return Err(fail(2, "check-share needs one peer"));
    }
    let adm = layout.admission(n, lock_host).map_err(|e| {
        fail(
            EXIT_TRANSITION,
            format!("the lease epoch does not admit: {e}"),
        )
    })?;
    let generation = if attach {
        Some(attach_generation(&adm, lock_host, a.generation)?)
    } else {
        None
    };
    let remote: Vec<u32> = hosts.iter().filter(|h| *h != lock_host).collect();
    let mut anchors = Vec::new();
    let links = connect_anchors(&cfg, &remote, &mut anchors);
    let links = match links {
        Ok(l) => l,
        Err(f) => {
            reap(&mut anchors);
            return Err(f);
        }
    };
    install_signals();
    let mut note = WaitNote::new(&layout, &adm);
    sweep_owners(&layout, &adm);
    let admitted = match (check, &generation) {
        (Some((check_fd, timed_fd)), _) => adm.try_check_share(scope, check_fd, timed_fd, links),
        (None, Some(g)) => adm.admit_segment_remote(
            scope,
            &SegmentRequest::Attach {
                generation: g.clone(),
            },
            deadline,
            || note.poll(),
            links,
        ),
        (None, None) => adm.admit_remote(scope, deadline, || note.poll(), links),
    };
    let grant = match admitted {
        Ok(g) => g,
        Err(e) => {
            reap(&mut anchors);
            let mut f = admission_fail(&e);
            if matches!(e, AdmissionError::Timeout { .. })
                && let Some(n) = service_note(&layout, &adm)
            {
                f.msg += &format!("; {n}");
            }
            return Err(f);
        }
    };
    let purpose = a.purpose.unwrap_or_else(|| a.cmd.join(" "));
    let granted = format!(
        "hosts {}, timed {}{}",
        host_names(&cfg, hosts.bits()).join(","),
        timed_name(timed),
        grant.generation().map_or(String::new(), |g| format!(
            ", attached to segment generation {g}"
        ))
    );
    let limit = Duration::from_secs(a.duration);
    Ok(run_granted(
        grant,
        &layout,
        &adm,
        &cfg,
        &remote,
        &a.cmd,
        &purpose,
        limit,
        &granted,
        &mut anchors,
    ))
}

/// Writes the grant's owner file, says it is granted (`[lease] <id> granted: <granted>`), runs `cmd` under it with
/// offers for its `remote` hosts, reaps the `anchors`' ssh processes and removes the owner file once the grant is
/// proven ended.
#[allow(clippy::too_many_arguments)]
fn run_granted(
    grant: Grant,
    layout: &Layout,
    adm: &Admission,
    cfg: &Config,
    remote: &[u32],
    cmd: &[String],
    purpose: &str,
    limit: Duration,
    granted: &str,
    anchors: &mut Vec<Child>,
) -> i32 {
    let owner = write_owner(layout, cfg, &grant, purpose, limit);
    tracing::info!("[lease] {} granted: {granted}", grant.id());
    let id = grant.id().to_owned();
    let code = run_under(grant, cfg, remote, cmd, limit);
    reap(anchors);
    if let Some(p) = owner {
        release_owner(adm, &id, &p);
    }
    code
}

/// `--any-host`: the leo.toml names, in order of preference; an unknown or repeated name is a usage error (exit 2).
pub(crate) fn parse_candidates(cfg: &Config, spec: &str) -> Res<Vec<u32>> {
    let mut out: Vec<u32> = Vec::new();
    for name in spec.split(',').map(str::trim) {
        let Some(i) = cfg.hosts.iter().position(|h| h.name == name) else {
            return Err(fail(
                2,
                format!(
                    "--any-host {spec:?}: {name:?} is not a [[hosts]] name of leo.toml ({})",
                    host_names(cfg, (1u32 << cfg.hosts.len()) - 1).join(", ")
                ),
            ));
        };
        if out.contains(&(i as u32)) {
            return Err(fail(
                2,
                format!("--any-host {spec:?}: {name:?} is named twice"),
            ));
        }
        out.push(i as u32);
    }
    Ok(out)
}

/// `acquire --any-host H1,H2 --timed none`: a grant of exactly one of the candidates, by
/// [`Admission::admit_one_of`], with the command run under it as for `--hosts` with that one host. A remote
/// candidate whose anchor cannot be started (its sync record checked first) or that refuses or fails before the
/// grant is dropped with a line naming it and why; with no candidate left the refusal is the last one's.
fn acquire_any(
    a: &AcquireArgs,
    spec: &str,
    layout: &Layout,
    cfg: &Config,
    deadline: Instant,
) -> Res<i32> {
    if a.timed != Some(TimedArg::None) {
        return Err(fail(
            2,
            "--any-host takes the GPU only: give --timed none (use --hosts for the timed lock)",
        ));
    }
    let limit = Duration::from_secs(a.duration);
    if Instant::now().checked_add(limit).is_none() {
        return Err(fail(2, format!("--duration {}: too large", a.duration)));
    }
    let named = parse_candidates(cfg, spec)?;
    // before any anchor's ssh starts: a stop signal then ends the admission, and the anchors are reaped
    install_signals();
    let (n, lock_host) = (cfg.hosts.len() as u32, cfg.lock_index() as u32);
    let adm = layout.admission(n, lock_host).map_err(|e| {
        fail(
            EXIT_TRANSITION,
            format!("the lease epoch does not admit: {e}"),
        )
    })?;
    let name = |h: u32| cfg.hosts[h as usize].name.as_str();
    let mut anchors = Vec::new();
    let mut links = Vec::new();
    let mut cands = Vec::new();
    let mut last = None;
    for &h in &named {
        if h == lock_host {
            cands.push(h);
            continue;
        }
        match connect_anchors(cfg, &[h], &mut anchors) {
            Ok(l) => {
                links.extend(l);
                cands.push(h);
            }
            Err(f) => {
                tracing::warn!("[lease] candidate {} dropped: {}", name(h), f.msg);
                last = Some(f);
            }
        }
    }
    if cands.is_empty() {
        reap(&mut anchors);
        return Err(last.expect("a candidate was named"));
    }
    let mut note = WaitNote::new(layout, &adm);
    sweep_owners(layout, &adm);
    let admitted = adm.admit_one_of(&cands, deadline, || note.poll(), links);
    let o = match admitted {
        Ok(o) => o,
        Err(e) => {
            reap(&mut anchors);
            let mut f = admission_fail(&e);
            if matches!(e, AdmissionError::Timeout { .. })
                && let Some(n) = service_note(layout, &adm)
            {
                f.msg += &format!("; {n}");
            }
            return Err(f);
        }
    };
    for d in &o.dropped {
        tracing::warn!("[lease] candidate {} dropped: {}", name(d.host), d.why);
    }
    // a stop signal that raced the grant: nothing is started under it
    let sig = signal_pending();
    if sig != 0 {
        tracing::error!(
            "[lease] {} stopped by signal {sig} before its command started",
            o.grant.id()
        );
        drop(o);
        reap(&mut anchors);
        return Ok(128 + sig);
    }
    let chosen = o.grant.scope().hosts;
    let remote: Vec<u32> = chosen.iter().filter(|h| *h != lock_host).collect();
    let granted = format!(
        "hosts {} (one of {}), timed none",
        host_names(cfg, chosen.bits()).join(","),
        named.iter().map(|h| name(*h)).collect::<Vec<_>>().join(",")
    );
    let purpose = a.purpose.clone().unwrap_or_else(|| a.cmd.join(" "));
    Ok(run_granted(
        o.grant,
        layout,
        &adm,
        cfg,
        &remote,
        &a.cmd,
        &purpose,
        limit,
        &granted,
        &mut anchors,
    ))
}

/// How often a waiting acquire repeats what it waits for.
const WAIT_NOTE: Duration = Duration::from_secs(30);

/// The stop callback of a waiting admission: the stop signals, and, while it waits, a line that names a service
/// holding the lease it waits for (at once, then every [`WAIT_NOTE`]).
struct WaitNote<'a> {
    layout: &'a Layout,
    adm: &'a Admission,
    last: Option<Instant>,
}

impl<'a> WaitNote<'a> {
    fn new(layout: &'a Layout, adm: &'a Admission) -> WaitNote<'a> {
        WaitNote {
            layout,
            adm,
            last: None,
        }
    }

    fn poll(&mut self) -> bool {
        if signal_pending() != 0 {
            return true;
        }
        if self.last.is_none_or(|t| t.elapsed() >= WAIT_NOTE) {
            self.last = Some(Instant::now());
            if let Some(n) = service_note(self.layout, self.adm) {
                tracing::info!("[lease] {n}");
            }
        }
        false
    }
}

/// What a waiting acquire says when a live lease is a service's: `waiting for non-preemptible service (pid N, since T)`,
/// or, for a preemptible one, that it asks to yield. None: no live service holds a lease, or the owner files or
/// grants do not read.
pub(crate) fn service_note(layout: &Layout, adm: &Admission) -> Option<String> {
    let live: Vec<String> = adm
        .grants_snapshot()
        .ok()?
        .into_iter()
        .filter(|g| g.live)
        .map(|g| g.id)
        .collect();
    let owners = owner_files(layout).ok()?;
    owners.into_iter().find_map(|(id, o)| {
        let o = o.ok().filter(|_| live.contains(&id))?;
        let preemptible = o.service?;
        let since = utc_iso(o.since);
        Some(if preemptible {
            format!(
                "waiting for the preemptible service (pid {}, since {since}) to yield",
                o.pid
            )
        } else {
            format!(
                "waiting for non-preemptible service (pid {}, since {since})",
                o.pid
            )
        })
    })
}
/// The generation an attach binds to: `--generation`, else the lock host's advertised one. No advertisement there is
/// a refusal (75): nothing is resident to attach to.
pub(crate) fn attach_generation(
    adm: &Admission,
    lock_host: u32,
    given: Option<String>,
) -> Res<String> {
    if let Some(g) = given {
        return Ok(g);
    }
    let roots = adm
        .roots()
        .segment(lock_host)
        .map_err(|e| fail(EXIT_TRANSITION, format!("the segment directory: {e}")))?;
    match leo_lock::read_advert(&roots) {
        Ok(Some(ad)) => Ok(ad.generation),
        Ok(None) => Err(fail(
            EXIT_TRANSITION,
            "no segment is advertised on the lock host: nothing to attach to (leoctl hold fills one)",
        )),
        Err(e) => Err(fail(
            EXIT_TRANSITION,
            format!("the lock host's segment advertisement does not read: {e}"),
        )),
    }
}

/// Removes grant `id`'s owner file once the grant is proven no longer live (its record gone or unheld). A descendant
/// that still holds it, or a snapshot that cannot be read, keeps the file: the watchdog keeps the lease's owner and
/// timing, and the next scoped acquire's sweep removes it once the grant has ended.
pub(crate) fn release_owner(adm: &Admission, id: &str, path: &Path) {
    match adm.grants_snapshot() {
        Ok(grants) if !grants.iter().any(|g| g.id == id && g.live) => {
            let _ = fs::remove_file(path);
        }
        Ok(_) => tracing::info!(
            "[lease] {id} outlives its command (a descendant holds it): its owner file stays until it ends"
        ),
        Err(e) => {
            tracing::warn!("[lease] {id}: the grants cannot be read ({e}); its owner file stays")
        }
    }
}

/// Starts one anchor per remote host of the scope over ssh (each host's sync record checked first, exit 4).
pub(crate) fn connect_anchors(
    cfg: &Config,
    remote: &[u32],
    anchors: &mut Vec<Child>,
) -> Res<Vec<AnchorLink>> {
    if remote.is_empty() {
        return Ok(Vec::new());
    }
    let cl = crate::launch::Cluster::installed()?;
    crate::install::check_anchors(&cl, remote)?;
    let mut links = Vec::new();
    for &h in remote {
        let host = &cfg.hosts[h as usize];
        let leo = &cl.installs[h as usize]
            .rec
            .file(leo_paths::install::LEO)
            .path;
        let argv = anchor_argv(&host.ssh, leo, h);
        let mut c = Command::new(&argv[0]);
        c.args(&argv[1..]);
        let (stream, child) = PipeStream::spawn(&mut c).map_err(|e| {
            fail(
                EXIT_TRANSITION,
                format!("{}: cannot start its anchor: {e}", host.name),
            )
        })?;
        anchors.push(child);
        links.push(AnchorLink::new(h, Box::new(stream)));
    }
    Ok(links)
}

/// Waits up to [`ANCHOR_WAIT`] for the anchors' ssh processes (this process's own children) to end, then kills
/// those that did not.
pub(crate) fn reap(anchors: &mut Vec<Child>) {
    let deadline = Instant::now() + ANCHOR_WAIT;
    while anchors.iter_mut().any(|c| matches!(c.try_wait(), Ok(None))) && Instant::now() < deadline
    {
        std::thread::sleep(Duration::from_millis(50));
    }
    for c in anchors.iter_mut() {
        if matches!(c.try_wait(), Ok(None)) {
            tracing::warn!(pid = c.id(), "[lease] an anchor's ssh did not end: killed");
            let _ = c.kill();
        }
        let _ = c.wait();
    }
    anchors.clear();
}

/// An admission's refusal as a failure with its exit code.
pub(crate) fn admission_fail(e: &AdmissionError) -> crate::launch::Fail {
    let code = match e {
        AdmissionError::NestedAdmission => 1,
        AdmissionError::Stopped => 128 + signal_pending(),
        AdmissionError::InvalidScope(_) => 2,
        AdmissionError::Timeout { .. }
        | AdmissionError::TransitionPending
        | AdmissionError::TransitionInProgress
        | AdmissionError::NotCommitted(_)
        | AdmissionError::Unbound(_)
        | AdmissionError::Remote(_)
        | AdmissionError::NoSegment(_)
        | AdmissionError::SegmentGone { .. } => EXIT_TRANSITION,
        _ => 1,
    };
    fail(code, format!("not admitted: {e}"))
}

/// Runs `cmd` under `grant` for at most `limit` (the command's own process group, signals forwarded),
/// serving its offers; then ends the lease's remote parts and drops the grant.
fn run_under(
    mut grant: Grant,
    cfg: &Config,
    remote: &[u32],
    cmd: &[String],
    limit: Duration,
) -> i32 {
    let mut c = Command::new(&cmd[0]);
    c.args(&cmd[1..]);
    if let Err(e) = grant.inherit_into(&mut c) {
        tracing::error!("[lease] {e}");
        return 1;
    }
    let mut offers = None;
    let mut _child_end = None;
    if remote.is_empty() {
        c.env_remove(OFFER_ENV);
    } else {
        let pair = UnixStream::pair().and_then(|(ours, theirs)| {
            ours.set_nonblocking(true)?;
            let high = leo_lock::inherit_copy_as(&mut c, theirs.as_raw_fd(), FD_OFFER)?;
            Ok((ours, theirs, high))
        });
        match pair {
            Ok((ours, theirs, high)) => {
                offers = Some(Offers::new(ours, remote.to_vec()));
                _child_end = Some((theirs, high));
            }
            Err(e) => {
                tracing::error!("[lease] the offer channel: {e}");
                return 1;
            }
        }
        c.env(OFFER_ENV, FD_OFFER.to_string());
    }
    let code = crate::lock_cmd::run_command(c, limit, &mut || {
        if let Some(o) = offers.as_mut() {
            o.serve(&mut grant);
        }
    });
    if let Some(o) = offers.as_mut() {
        o.end(&mut grant, cfg);
    }
    drop(grant);
    code
}

/// The acquire side of the offer channel: answers each request line of its command with an offer of a remote host's
/// part of the grant, and remembers what it gave out.
pub(crate) struct Offers {
    sock: UnixStream,
    buf: Vec<u8>,
    remote: Vec<u32>,
    given: Vec<(u32, u64)>,
}

/// A request on the offer channel: one JSON line. `probe`: no offer, only whether host `host`'s anchor still answers
/// on the grant's own link ([`Grant::probe_remote`]; read-only, nothing is handed out).
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct OfferRequest {
    host: u32,
    claim_ms: u64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    probe: bool,
}

/// A reply on the offer channel: one JSON line.
#[derive(Debug, Deserialize, Serialize)]
#[serde(untagged)]
enum OfferReply {
    Offered {
        token_id: u64,
        capability: Capability,
    },
    Refused {
        refused: String,
    },
    /// A probe's answer: host `probed`'s anchor answered on the grant's link.
    Probed {
        probed: u32,
    },
}

impl Offers {
    pub(crate) fn new(sock: UnixStream, remote: Vec<u32>) -> Offers {
        Offers {
            sock,
            buf: Vec::new(),
            remote,
            given: Vec::new(),
        }
    }

    /// Reads what is there (never waits) and answers every whole line.
    pub(crate) fn serve(&mut self, grant: &mut Grant) {
        let mut chunk = [0u8; 4096];
        loop {
            match self.sock.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => self.buf.extend_from_slice(&chunk[..n]),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        while let Some(i) = self.buf.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.buf.drain(..=i).collect();
            let reply = self.answer(&line[..line.len() - 1], grant);
            self.reply(&reply);
        }
        if self.buf.len() > MAX_LINE {
            self.buf.clear();
            self.reply(&OfferReply::Refused {
                refused: "a request line too long".into(),
            });
        }
    }

    fn reply(&mut self, r: &OfferReply) {
        let mut line = serde_json::to_vec(r).expect("a reply serializes");
        line.push(b'\n');
        let _ = self.sock.set_nonblocking(false);
        let _ = self
            .sock
            .set_write_timeout(Some(Duration::from_secs(5)))
            .and_then(|()| self.sock.write_all(&line));
        let _ = self.sock.set_nonblocking(true);
    }

    fn answer(&mut self, line: &[u8], grant: &mut Grant) -> OfferReply {
        let refused = |why: String| OfferReply::Refused { refused: why };
        let req: OfferRequest = match serde_json::from_slice(line) {
            Ok(r) => r,
            Err(e) => return refused(format!("a malformed request: {e}")),
        };
        if !self.remote.contains(&req.host) {
            return refused(format!(
                "host {} is not a remote host of this lease",
                req.host
            ));
        }
        if req.probe {
            return match grant.probe_remote(req.host) {
                Ok(()) => OfferReply::Probed { probed: req.host },
                Err(e) => refused(e.to_string()),
            };
        }
        let claim = Duration::from_millis(req.claim_ms).clamp(Duration::from_millis(1), MAX_CLAIM);
        match grant.offer(req.host, claim) {
            Ok(o) => {
                self.given.push((req.host, o.token_id));
                OfferReply::Offered {
                    token_id: o.token_id,
                    capability: o.capability,
                }
            }
            Err(e) => refused(e.to_string()),
        }
    }

    /// The lease's end: every offer given out is withdrawn or reported; nothing is ever concluded released.
    pub(crate) fn end(&mut self, grant: &mut Grant, cfg: &Config) {
        for (host, token) in std::mem::take(&mut self.given) {
            let name = &cfg.hosts[host as usize].name;
            match grant.cancel(host, token) {
                Handoff::Cancelled | Handoff::Expired => {}
                Handoff::Acked => tracing::info!(
                    "[lease] {name}: offer {token} was claimed; its claimant holds its part until it exits"
                ),
                Handoff::Unknown(why) => tracing::warn!(
                    "[lease] {name}: offer {token}: {why}; a claimant may still hold the lease there, the epoch's \
                     end fences it"
                ),
            }
        }
    }
}

/// Asks the acquire that granted this process's lease (through the offer channel it inherited, `LEO_LEASE_OFFER`)
/// for an offer of host `host`'s part, claimable within `claim`.
pub(crate) fn request_offer(host: u32, claim: Duration) -> Res<Capability> {
    match exchange(&OfferRequest {
        host,
        claim_ms: claim.as_millis() as u64,
        probe: false,
    })? {
        OfferReply::Offered { capability, .. } if capability.host == host => Ok(capability),
        OfferReply::Offered { .. } => Err(fail(EXIT_TRANSITION, "an offer of another host")),
        OfferReply::Refused { refused } => {
            Err(fail(EXIT_TRANSITION, format!("no offer: {refused}")))
        }
        OfferReply::Probed { .. } => Err(fail(
            EXIT_TRANSITION,
            "a probe's answer to an offer request",
        )),
    }
}

/// Asks the acquire that granted this process's lease whether host `host`'s anchor still answers on the grant's own
/// link (the one it was admitted through): read-only, no offer and no capability. 75 when it does not, or no channel.
pub(crate) fn probe_remote(host: u32) -> Res<()> {
    match exchange(&OfferRequest {
        host,
        claim_ms: 0,
        probe: true,
    })? {
        OfferReply::Probed { probed } if probed == host => Ok(()),
        OfferReply::Refused { refused } => Err(fail(
            EXIT_TRANSITION,
            format!("host {host}'s anchor does not answer on the lease's link: {refused}"),
        )),
        other => Err(fail(
            EXIT_TRANSITION,
            format!("a probe of host {host} answered {other:?}"),
        )),
    }
}

/// One request on the inherited offer channel and its reply.
fn exchange(req: &OfferRequest) -> Res<OfferReply> {
    let no_channel = |why: &str| {
        fail(
            EXIT_TRANSITION,
            format!(
                "no offer channel ({why}): run it under `leoctl acquire` with the remote hosts"
            ),
        )
    };
    let fd: RawFd = std::env::var(OFFER_ENV)
        .ok()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| no_channel("LEO_LEASE_OFFER is not set"))?;
    // SAFETY: fstat writes a plain struct for a descriptor number that may not be open (then it fails).
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: as above; the result is checked.
    if fd < 3
        || unsafe { libc::fstat(fd, &mut st) } != 0
        || st.st_mode & libc::S_IFMT != libc::S_IFSOCK
    {
        return Err(no_channel("the descriptor is not a socket"));
    }
    // SAFETY: F_DUPFD_CLOEXEC of an open descriptor; the copy is owned by the stream below.
    let copy = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
    if copy < 0 {
        return Err(no_channel(&io::Error::last_os_error().to_string()));
    }
    // SAFETY: a fresh descriptor nobody else owns.
    let mut sock = unsafe { UnixStream::from_raw_fd(copy) };
    let io_fail = |e: io::Error| fail(EXIT_TRANSITION, format!("the offer channel: {e}"));
    sock.set_read_timeout(Some(Duration::from_secs(20)))
        .map_err(io_fail)?;
    sock.set_write_timeout(Some(Duration::from_secs(5)))
        .map_err(io_fail)?;
    let mut line = serde_json::to_vec(req).expect("a request serializes");
    line.push(b'\n');
    sock.write_all(&line).map_err(io_fail)?;
    let mut reply = Vec::new();
    let mut b = [0u8; 1];
    while reply.len() <= MAX_LINE {
        match sock.read(&mut b) {
            Ok(0) => return Err(io_fail(io::ErrorKind::UnexpectedEof.into())),
            Ok(_) if b[0] == b'\n' => break,
            Ok(_) => reply.push(b[0]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(io_fail(e)),
        }
    }
    serde_json::from_slice(&reply)
        .map_err(|e| fail(EXIT_TRANSITION, format!("a malformed offer reply: {e}")))
}

/// The lock host's advisory owner file of a running lease, `<state>/leases/<grant>.json`: for status only, never
/// authority (a grant's liveness is its record's lock).
#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct OwnerFile {
    pub(crate) grant: String,
    pub(crate) epoch: String,
    pub(crate) pid: u32,
    pub(crate) purpose: String,
    pub(crate) hosts: Vec<String>,
    pub(crate) timed: String,
    pub(crate) shm: String,
    pub(crate) since: i64,
    pub(crate) duration_s: u64,
    pub(crate) expires: i64,
    /// The segment generation of an attach (or a fill's new one); absent with shm none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) generation: Option<String>,
    /// Present for the lease of a service (`leoctl serve` under the epoch): whether it is preemptible, i.e. yields
    /// to a queued lease. A service has no duration (`duration_s` 0, `expires` its start).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) service: Option<bool>,
}

/// Writes the grant's owner file (0600, temp file and rename); `None` (logged) when it cannot.
pub(crate) fn write_owner(
    layout: &Layout,
    cfg: &Config,
    grant: &Grant,
    purpose: &str,
    limit: Duration,
) -> Option<PathBuf> {
    write_owner_as(layout, cfg, grant, purpose, limit, None)
}

/// [`write_owner`] for a lease that may be a service's (`service`: whether it is preemptible).
pub(crate) fn write_owner_as(
    layout: &Layout,
    cfg: &Config,
    grant: &Grant,
    purpose: &str,
    limit: Duration,
    service: Option<bool>,
) -> Option<PathBuf> {
    let dir = layout.leases_dir();
    let since = crate::launch::unix_now();
    let sc = grant.scope();
    let owner = OwnerFile {
        grant: grant.id().into(),
        epoch: grant.epoch_id().into(),
        pid: std::process::id(),
        purpose: purpose.into(),
        hosts: host_names(cfg, sc.hosts.bits()),
        timed: timed_name(sc.timed).into(),
        shm: shm_name(sc.shm).into(),
        since,
        duration_s: limit.as_secs(),
        expires: since.saturating_add(limit.as_secs() as i64),
        generation: grant.generation().map(str::to_owned),
        service,
    };
    let path = dir.join(format!("{}.json", grant.id()));
    let written = (|| -> io::Result<()> {
        match fs::DirBuilder::new().mode(0o700).create(&dir) {
            Err(e) if e.kind() != io::ErrorKind::AlreadyExists => return Err(e),
            _ => {}
        }
        let tmp = dir.join(format!(".{}.tmp.{}", grant.id(), std::process::id()));
        let mut text = serde_json::to_vec_pretty(&owner).expect("an owner file serializes");
        text.push(b'\n');
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)?;
        f.write_all(&text)?;
        fs::rename(&tmp, &path)
    })();
    match written {
        Ok(()) => Some(path),
        Err(e) => {
            tracing::warn!("[lease] the owner file {}: {e}", path.display());
            None
        }
    }
}

/// An owner file's grant id and its contents, or why they do not read.
pub(crate) type OwnerEntry = (String, Result<OwnerFile, String>);

/// The owner files now: (grant id, contents or why they do not read). A directory that cannot be listed, or an entry
/// that cannot be read, is an error, never an absent file.
pub(crate) fn owner_files(layout: &Layout) -> Result<Vec<OwnerEntry>, String> {
    let dir = layout.leases_dir();
    let fail = |e: io::Error| format!("{}: {e}", dir.display());
    let rd = match fs::read_dir(&dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(fail(e)),
    };
    let mut v = Vec::new();
    for entry in rd {
        let entry = entry.map_err(fail)?;
        let Some(id) = entry
            .file_name()
            .to_str()
            .and_then(|n| n.strip_suffix(".json"))
            .filter(|id| !id.starts_with('.'))
            .map(str::to_owned)
        else {
            continue;
        };
        let owner = fs::read(entry.path())
            .map_err(|e| e.to_string())
            .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()));
        v.push((id, owner));
    }
    v.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(v)
}

/// Removes the owner files whose grant has ended (its record gone or unheld).
///
/// Race-free against concurrent acquires without a lock of its own, by order: the owner files are listed first and the
/// grants read after. An acquire publishes its grant record (locked by its holders until the grant ends) before it
/// writes its owner file, and grant ids are never reused, so an owner file in the listing has a record that was
/// published before the listing, and the snapshot taken after it sees that record held for as long as the grant
/// lives. A grant that is not live in that snapshot has ended for good. A listing or snapshot that fails removes
/// nothing.
pub(crate) fn sweep_owners(layout: &Layout, adm: &Admission) {
    sweep_owners_with(layout, adm, &mut || {});
}

/// [`sweep_owners`] with `between` called after the listing and before the snapshot (a test's concurrent acquire).
fn sweep_owners_with(layout: &Layout, adm: &Admission, between: &mut dyn FnMut()) {
    let Ok(owners) = owner_files(layout) else {
        return;
    };
    between();
    let Ok(grants) = adm.grants_snapshot() else {
        return;
    };
    for (id, _) in owners {
        if !grants.iter().any(|g| g.id == id && g.live) {
            let _ = fs::remove_file(layout.leases_dir().join(format!("{id}.json")));
        }
    }
}

/// The lease objects of `leoctl status`: the human lines and the `epoch`, `leases`,
/// `leases_error`, `lease_queue`, `lease_queue_error` and `segments` values of the `status` event (docs/ops.md section
/// 11). A read that fails is never shown as absence: `lease_queue` is null and `leases[].live` null, with the error
/// beside them, and a host's segment that cannot be read has its `error`.
pub(crate) struct LeaseStatus {
    pub text: String,
    pub epoch: Value,
    pub leases: Value,
    pub leases_error: Value,
    pub queue: Value,
    pub queue_error: Value,
    pub segments: Value,
}

/// Reads the epoch, its grants and queue; creates nothing.
pub(crate) fn status_report() -> LeaseStatus {
    let layout = match layout() {
        Ok(l) => l,
        Err(e) => {
            return LeaseStatus {
                text: format!("epoch: unreadable ({e})\n"),
                epoch: json!({"state": "unreadable", "phase": null, "id": null, "detail": e}),
                leases: Value::Null,
                leases_error: json!(e),
                queue: Value::Null,
                queue_error: json!(e),
                segments: Value::Null,
            };
        }
    };
    let view = layout.status();
    let gate = layout.gate();
    // no epoch in the journal, but this host's lease directory (a remote host's witness) stands or is unreadable
    let (state, detail) = match (&view.status, &gate) {
        (leo_lock::Status::NoEpoch, Gate::Refused(why)) => ("lease_host", Some(why.clone())),
        (leo_lock::Status::NoEpoch, Gate::Scoped)
        | (leo_lock::Status::Committed, Gate::NoEpoch | Gate::Refused(_)) => (
            "unreadable",
            Some("the epoch changed while reading status".into()),
        ),
        _ => (view.state(), view.detail()),
    };
    let epoch = json!({
        "state": state,
        "phase": view.phase(),
        "id": view.id,
        "detail": detail,
    });
    if state == "none" {
        return LeaseStatus {
            text: format!("epoch: none; {BEGIN}\n"),
            epoch,
            leases: json!([]),
            leases_error: Value::Null,
            queue: json!([]),
            queue_error: Value::Null,
            segments: json!([]),
        };
    }
    let mut text = format!(
        "epoch: {state} {}{}\n",
        view.id.as_deref().unwrap_or("-"),
        detail.map(|d| format!(" ({d})")).unwrap_or_default()
    );
    let cfg = config_path()
        .and_then(|p| Config::load(&p))
        .map_err(|f| f.msg);
    let adm = cfg
        .as_ref()
        .map_err(Clone::clone)
        .and_then(|c| layout.admission(c.hosts.len() as u32, c.lock_index() as u32));
    let names = |bits: u32| match &cfg {
        Ok(c) => host_names(c, bits),
        Err(_) => (0..32)
            .filter(|i| bits >> i & 1 == 1)
            .map(|i: u32| i.to_string())
            .collect(),
    };
    let (leases, lines, leases_error) = lease_entries(&layout, adm.as_ref(), &names, &mut || {});
    text += &lines;
    let queue = adm
        .as_ref()
        .map_err(Clone::clone)
        .and_then(|a| a.queue_snapshot().map_err(|e| e.to_string()))
        .map(|q| {
            q.into_iter()
                .map(|(seq, scope, live)| {
                    let hosts = scope.map(|s| names(s.hosts.bits()));
                    let timed = scope.map(|s| timed_name(s.timed));
                    if live {
                        text += &format!(
                            "lease queue {seq}: hosts {} timed {}\n",
                            hosts
                                .as_ref()
                                .map_or_else(|| "unknown".into(), |h| h.join(",")),
                            timed.unwrap_or("unknown")
                        );
                    }
                    json!({
                        "seq": seq,
                        "hosts": hosts,
                        "timed": timed,
                        "live": live,
                    })
                })
                .collect::<Vec<Value>>()
        });
    if let Err(e) = &queue {
        text += &format!("lease queue: unknown, it cannot be read ({e})\n");
    }
    let segments = match crate::launch::on_lock_host("segments are read") {
        Ok(()) => crate::hold::status_segments(),
        Err(f) => json!([{"host": null, "generation": null, "live": null, "error": f.msg}]),
    };
    for s in segments.as_array().into_iter().flatten() {
        text += &format!(
            "segment {}: {}\n",
            s["host"].as_str().unwrap_or("-"),
            match (s["generation"].as_str(), &s["live"], s["error"].as_str()) {
                (_, _, Some(e)) => format!("unknown ({e})"),
                (Some(g), Value::Bool(true), _) => format!("generation {g} live"),
                (Some(g), _, _) => format!("generation {g} advertised, its holder does not answer"),
                (None, _, _) => "none".into(),
            }
        );
    }
    LeaseStatus {
        text,
        epoch,
        leases: Value::Array(leases),
        leases_error: json!(leases_error),
        queue_error: json!(queue.as_ref().err()),
        queue: queue.map_or(Value::Null, Value::Array),
        segments,
    }
}

/// The `leases` of status: one entry per grant record or owner file, the human lines, and `leases_error`.
///
/// Read order, so that a lease is never shown ended unless that is proven (the same argument as [`sweep_owners`]):
/// the owner files are listed first, the grants read after (between the two, `between`: a test's concurrent
/// acquire). An acquire publishes its held record before its owner file and ids are never reused, so an owner file of
/// the first listing whose grant is not live in the later snapshot has ended for good. A grant published after the
/// listing is live in the snapshot and shown so; its owner's fields come from a second listing, taken after the
/// snapshot, which is never used to conclude that anything ended. A read that fails is unknown, never absence.
fn lease_entries(
    layout: &Layout,
    adm: Result<&Admission, &String>,
    names: &dyn Fn(u32) -> Vec<String>,
    between: &mut dyn FnMut(),
) -> (Vec<Value>, String, Option<String>) {
    let listed = owner_files(layout);
    between();
    let grants = adm
        .map_err(Clone::clone)
        .and_then(|a| a.grants_snapshot().map_err(|e| e.to_string()));
    let fresh = owner_files(layout);
    let no_grants = Vec::new();
    let known = grants.as_ref().unwrap_or(&no_grants);
    let no_owners = Vec::new();
    let first = listed.as_ref().unwrap_or(&no_owners);
    let later = fresh.as_ref().unwrap_or(&no_owners);
    let mut text = String::new();
    let mut leases = Vec::new();
    let mut unreadable = Vec::new();
    // the grants of the snapshot and the owners of the first listing; a grant published after the listing is in the
    // snapshot
    let mut ids: Vec<&str> = known.iter().map(|g| g.id.as_str()).collect();
    ids.extend(first.iter().map(|(id, _)| id.as_str()));
    ids.sort();
    ids.dedup();
    for id in ids {
        let g = known.iter().find(|g| g.id == id);
        // the owner's contents: the later listing's (a grant published after the first one), else the first's
        let owner = later
            .iter()
            .chain(first.iter())
            .find(|(i, _)| i == id)
            .map(|(_, o)| o);
        let o = owner.and_then(|o| o.as_ref().ok());
        let r = g.and_then(|g| g.record.as_ref().ok());
        // what of this lease could not be read: shown, never taken for absence
        let mut error = Vec::new();
        if let Some(Err(why)) = g.map(|g| &g.record) {
            error.push(format!("its grant record does not read: {why}"));
        }
        if let Some(Err(why)) = owner {
            error.push(format!("its owner file does not read: {why}"));
        }
        let error = (!error.is_empty()).then(|| error.join("; "));
        if let Some(e) = &error {
            unreadable.push(format!("{id}: {e}"));
        }
        // the lock's, known whatever the record says (see the read order above); unknown when the grants could not
        // be read: never shown as ended
        let live = grants.is_ok().then(|| g.is_some_and(|g| g.live));
        let hosts = match (o, r) {
            (Some(o), _) => Some(o.hosts.clone()),
            (None, Some(r)) => Some(names(r.hosts.bits())),
            (None, None) => None,
        };
        let v = json!({
            "grant": id,
            "epoch": r.map(|r| r.epoch.clone()).or(o.map(|o| o.epoch.clone())),
            "hosts": hosts,
            "timed": r.map(|r| timed_name(r.timed).to_owned()).or(o.map(|o| o.timed.clone())),
            "shm": r.map(|r| shm_name(r.shm).to_owned()).or(o.map(|o| o.shm.clone())),
            "pid": o.map(|o| o.pid),
            "purpose": o.map(|o| o.purpose.clone()),
            "generation": o.and_then(|o| o.generation.clone()),
            "service": o.and_then(|o| o.service).map(|p| json!({"preemptible": p})),
            "since": o.map(|o| o.since),
            "duration_s": o.map(|o| o.duration_s),
            "expires": o.map(|o| o.expires),
            "live": live,
            "error": error,
        });
        text += &format!(
            "lease {id}: hosts {} timed {} pid {} expires {} {}{}\n",
            hosts.map_or("-".into(), |h| h.join(",")),
            v["timed"].as_str().unwrap_or("-"),
            o.map_or("-".into(), |o| o.pid.to_string()),
            o.map_or("-".into(), |o| utc_iso(o.expires)),
            match live {
                Some(true) => "live",
                Some(false) => "ended",
                None => "unknown",
            },
            v["error"]
                .as_str()
                .map_or(String::new(), |e| format!(" ({e})"))
        );
        leases.push(v);
    }
    // a read that failed: some leases, their owners or their contents may be missing from the list
    let mut problems = Vec::new();
    if let Err(g) = &grants {
        problems.push(format!("the grants cannot be read: {g}"));
    }
    for o in [listed.err(), fresh.err()].into_iter().flatten() {
        problems.push(format!("the owner files cannot be read: {o}"));
    }
    if !unreadable.is_empty() {
        problems.push(format!("unreadable: {}", unreadable.join("; ")));
    }
    let leases_error = (!problems.is_empty()).then(|| problems.join("; "));
    if let Some(e) = &leases_error {
        text += &format!("leases: incomplete ({e})\n");
    }
    (leases, text, leases_error)
}

/// The launcher's check under a lease (`leoctl run`, plain `stop`): the lease verifies on this (the lock) host, and
/// covers every configured host with no segment or attached to one (proven live here: this host is in `shm_held`); a
/// launch keeps its one-launch-at-a-time bookkeeping: launch.json, strays, stop on every host.
pub(crate) fn verify_launch(cfg: &Config) -> Res<Authority> {
    let layout = layout().map_err(|e| fail(EXIT_TRANSITION, e))?;
    let adm = layout
        .admission(cfg.hosts.len() as u32, cfg.lock_index() as u32)
        .map_err(|e| fail(EXIT_TRANSITION, format!("the lease epoch: {e}")))?;
    let a = leo_lock::verify(&adm)
        .map_err(|e| fail(EXIT_TRANSITION, format!("the lease does not verify: {e}")))?;
    let all = (1u32 << cfg.hosts.len()) - 1;
    let attached = a.shm == Shm::Attach && a.shm_held.contains(&(cfg.lock_index() as u32));
    if a.hosts.bits() != all || !(a.shm == Shm::None || attached) {
        return Err(fail(
            crate::launch::EXIT_REFUSED,
            format!(
                "the lease holds {} with shm {}; a launch needs every host ({}) with shm none or attach \
                 (leoctl acquire --hosts all [--shm attach])",
                host_names(cfg, a.hosts.bits()).join(","),
                shm_name(a.shm),
                host_names(cfg, all).join(",")
            ),
        ));
    }
    Ok(a)
}

/// `leoctl lease verify [--host NAME] [--check LOCK]`: proves the lease this process runs under, on this host (by
/// default the host of leo.toml whose address this Mac owns): the lock host's grant ([`leo_lock::verify`]) or a
/// remote host's claim ([`leo_lock::verify_remote`]). `--check LOCK`: a check may nest under it there (the lease
/// holds the timed lock `LOCK`; lock host only). Exit 0 verified, 1 not under a lease, 75 refused.
pub(crate) fn verify_cmd(host: Option<&str>, check: Option<&Path>) -> i32 {
    if !under_lease() {
        tracing::error!("[lease] this process does not run under a lease");
        return 1;
    }
    match verify_res(host, check) {
        Ok(v) => {
            tracing::info!(
                "[lease] verified on {}: lease {} epoch {} hosts {} timed {}",
                v["host"].as_str().unwrap_or_default(),
                v["grant"].as_str().unwrap_or_default(),
                v["epoch"].as_str().unwrap_or_default(),
                v["hosts"]
                    .as_array()
                    .map(|h| h
                        .iter()
                        .filter_map(|v| v.as_str())
                        .collect::<Vec<_>>()
                        .join(","))
                    .unwrap_or_default(),
                v["timed"].as_str().unwrap_or_default(),
            );
            crate::out::event("lease", v);
            0
        }
        Err(f) => {
            tracing::error!(code = f.code, "[lease] {}", f.msg);
            f.code
        }
    }
}

fn verify_res(host: Option<&str>, check: Option<&Path>) -> Res<Value> {
    let refused = |why: String| fail(EXIT_TRANSITION, why);
    let layout = layout().map_err(refused)?;
    let cfg = Config::load(&config_path()?).map_err(|f| refused(f.msg))?;
    let me = match host {
        Some(name) => cfg
            .hosts
            .iter()
            .position(|h| h.name == name)
            .ok_or_else(|| {
                fail(
                    2,
                    format!("--host {name:?} is not a [[hosts]] name of leo.toml"),
                )
            })?,
        None => cfg.local_host(owns_addr).map_err(|f| refused(f.msg))?,
    };
    let lock_host = cfg.lock_index();
    if me == lock_host {
        let adm = layout
            .admission(cfg.hosts.len() as u32, lock_host as u32)
            .map_err(|e| refused(format!("the lease epoch: {e}")))?;
        let a = leo_lock::verify(&adm)
            .map_err(|e| refused(format!("the lease does not verify: {e}")))?;
        if let Some(lock) = check {
            if let NestedDecision::Refused(why) = leo_lock::nested(&adm, Nested::Check) {
                return Err(refused(format!("a check may not nest: {why}")));
            }
            let same = leo_lock::Identity::at(lock)
                .ok()
                .is_some_and(|i| leo_lock::Identity::at(adm.roots().timed_lock()).ok() == Some(i));
            if !same {
                return Err(refused(format!(
                    "{} is not the lease's timed lock {}",
                    lock.display(),
                    adm.roots().timed_lock().display()
                )));
            }
        }
        return Ok(json!({
            "host": cfg.hosts[me].name,
            "grant": a.grant_id,
            "epoch": a.epoch_id,
            "hosts": host_names(&cfg, a.hosts.bits()),
            "timed": timed_name(a.timed),
            "shm": shm_name(a.shm),
            "generation": a.generation,
            "check": check.is_some(),
        }));
    }
    if check.is_some() {
        return Err(refused(
            "a check under a lease runs on the lock host only (a remote host has no timed lock)"
                .into(),
        ));
    }
    let roots = layout
        .anchor_roots(me as u32)
        .map_err(|e| refused(format!("this host's lease directory: {e}")))?;
    let a = leo_lock::verify_remote(&roots)
        .map_err(|e| refused(format!("the lease does not verify: {e}")))?;
    Ok(json!({
        "host": cfg.hosts[me].name,
        "grant": a.lease,
        "epoch": a.epoch,
        "hosts": host_names(&cfg, a.hosts.bits()),
        "timed": timed_name(a.timed),
        "shm": shm_name(a.shm),
        "generation": a.generation,
        "check": false,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_share_only_certifies_pre_grant_errors_and_never_replaces_events() {
        let dir = tempfile::tempdir().unwrap();
        let events = dir.path().join("events");
        assert_eq!(check_outcome(&events, Ok(75)), 75);
        assert!(!events.exists());
        let refused = || check_outcome(&events, Err(fail(1, "peer busy")));
        assert_eq!(refused(), 75);
        let read = || fs::read_to_string(&events).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&read()).unwrap(),
            json!({"event":"not-admitted", "why":"peer busy"})
        );
        fs::write(&events, "failure").unwrap();
        assert_eq!(check_outcome(&events, Ok(75)), 75);
        assert_eq!(refused(), 1);
        assert_eq!(read(), "failure");
    }
    fn cfg() -> Config {
        Config::parse(
            "rdma_dev = \"rdma_en4\"\nlock_host = \"host-b\"\n\
             [[hosts]]\nname = \"host-a\"\nrank = 0\naddr = \"192.0.2.1\"\nssh = \"host-a\"\n\
             [[hosts]]\nname = \"host-b\"\nrank = 1\naddr = \"192.0.2.2\"\nssh = \"host-b\"\n\
             [ports]\nhttp = 1\ncontrol = 2\njaccl = 3\n",
        )
        .unwrap()
    }

    #[test]
    fn host_names_select_hosts_and_unknown_names_are_usage_errors() {
        let c = cfg();
        assert_eq!(parse_hosts(&c, None).unwrap().bits(), 0b11);
        assert_eq!(parse_hosts(&c, Some("all")).unwrap().bits(), 0b11);
        assert_eq!(parse_hosts(&c, Some("host-b")).unwrap().bits(), 0b10);
        assert_eq!(parse_hosts(&c, Some("host-a,host-b")).unwrap().bits(), 0b11);
        for bad in ["host-c", "both", "", "host-a,", "0"] {
            assert_eq!(parse_hosts(&c, Some(bad)).unwrap_err().code, 2, "{bad}");
        }
    }

    #[test]
    fn candidates_keep_their_order_and_unknown_or_repeated_names_are_usage_errors() {
        let c = cfg();
        assert_eq!(parse_candidates(&c, "host-b,host-a").unwrap(), [1, 0]);
        assert_eq!(parse_candidates(&c, "host-a, host-b").unwrap(), [0, 1]);
        assert_eq!(parse_candidates(&c, "host-a").unwrap(), [0]);
        for bad in ["host-c", "all", "", "host-a,", "host-b,host-b"] {
            assert_eq!(parse_candidates(&c, bad).unwrap_err().code, 2, "{bad}");
        }
    }

    #[test]
    fn a_probe_is_its_own_request_and_an_offer_request_is_unchanged() {
        let offer = OfferRequest {
            host: 0,
            claim_ms: 5,
            probe: false,
        };
        assert_eq!(
            serde_json::to_string(&offer).unwrap(),
            r#"{"host":0,"claim_ms":5}"#
        );
        let p: OfferRequest =
            serde_json::from_str(r#"{"host":0,"claim_ms":0,"probe":true}"#).unwrap();
        assert!(p.probe);
        assert!(
            serde_json::from_str::<OfferRequest>(r#"{"host":0,"claim_ms":0,"ping":1}"#).is_err()
        );
        assert!(matches!(
            serde_json::from_str::<OfferReply>(r#"{"probed":0}"#).unwrap(),
            OfferReply::Probed { probed: 0 }
        ));
        assert!(matches!(
            serde_json::from_str::<OfferReply>(r#"{"refused":"x"}"#).unwrap(),
            OfferReply::Refused { .. }
        ));
    }

    #[test]
    fn the_anchor_runs_the_recorded_leo_over_a_pinned_batch_ssh() {
        let v = anchor_argv("host-a", Path::new("/x y/leo"), 0);
        assert_eq!(v[0], "ssh");
        for o in [
            "BatchMode=yes",
            "StrictHostKeyChecking=yes",
            "ConnectTimeout=10",
            "ServerAliveInterval=15",
            "ServerAliveCountMax=3",
        ] {
            assert!(v.windows(2).any(|w| w == ["-o", o]), "{o}: {v:?}");
        }
        assert!(!v.iter().any(|a| a == "-tt"));
        assert_eq!(v[v.len() - 3..v.len() - 1], ["--", "host-a"]);
        assert_eq!(v[v.len() - 1], "exec '/x y/leo' lease-anchor --host 0");
    }

    #[test]
    fn the_sweep_and_status_never_take_a_grant_admitted_meanwhile_for_ended() {
        let d = tempfile::tempdir().unwrap();
        let layout = Layout::new(d.path().join("state"));
        for dir in [
            layout.journal_dir(),
            layout.private_dir(),
            layout.admission_dir(),
            layout.leases_dir(),
        ] {
            fs::create_dir_all(dir).unwrap();
        }
        let adm = layout.admission(1, 0).unwrap();
        let topology = adm.roots().topology(vec![]).unwrap();
        // a fork of another test may hold a copy of the journal lock until its exec: retried, bounded
        let settled = |f: &mut dyn FnMut() -> bool| {
            let t0 = Instant::now();
            while !f() {
                assert!(t0.elapsed() < Duration::from_secs(10), "stayed busy");
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        settled(&mut || match adm.epoch().lock() {
            Ok(mut l) => {
                l.begin_managed(
                    leo_lock::BeginParams {
                        id: leo_lock::random_id().unwrap(),
                        since: "2026-12-14T00:00:00Z".into(),
                    },
                    &topology,
                )
                .unwrap();
                true
            }
            Err(leo_lock::EpochError::Busy) => false,
            Err(e) => panic!("{e}"),
        });
        let scope = Scope {
            hosts: HostSet::new(1).unwrap(),
            timed: Timed::None,
            shm: Shm::None,
        };
        let admit = || {
            let mut g = None;
            settled(&mut || match adm
                .admit(scope, Instant::now() + Duration::from_secs(10), || false)
            {
                Ok(grant) => {
                    g = Some(grant);
                    true
                }
                Err(AdmissionError::TransitionInProgress) => false,
                Err(e) => panic!("{e}"),
            });
            g.unwrap()
        };
        let owner = |id: &str| layout.leases_dir().join(format!("{id}.json"));
        // an ended grant's owner file: swept
        let ended = admit();
        let ended_id = ended.id().to_owned();
        fs::write(owner(&ended_id), "{}").unwrap();
        drop(ended);
        // a concurrent acquire admits and writes its owner file between the sweep's listing and its snapshot
        let mut concurrent = None;
        sweep_owners_with(&layout, &adm, &mut || {
            let g = admit();
            fs::write(owner(g.id()), "{}").unwrap();
            concurrent = Some(g);
        });
        let concurrent = concurrent.unwrap();
        assert!(
            owner(concurrent.id()).exists(),
            "a live grant's owner file was swept"
        );
        // kept while it lives; the ended one is swept (a fork's copy of its record may delay that: retried)
        sweep_owners(&layout, &adm);
        assert!(owner(concurrent.id()).exists());
        settled(&mut || {
            sweep_owners(&layout, &adm);
            !owner(&ended_id).exists()
        });
        let id = concurrent.id().to_owned();
        drop(concurrent);
        settled(&mut || {
            sweep_owners(&layout, &adm);
            !owner(&id).exists()
        });
        // status: a lease that publishes its grant and owner between the owner listing and the grant snapshot is
        // shown live, with its owner; one whose grant ends there is shown ended (it is proven)
        let owner_text = |id: &str| {
            json!({
                "grant": id, "epoch": "e", "pid": 1, "purpose": "meanwhile", "hosts": [], "timed": "none",
                "shm": "none", "since": 1, "duration_s": 2, "expires": 3,
            })
            .to_string()
        };
        // each attempt is the whole race; a fork's copy of the ending grant's record can only make one inconclusive
        settled(&mut || {
            let ending = admit();
            let ending_id = ending.id().to_owned();
            fs::write(owner(&ending_id), owner_text(&ending_id)).unwrap();
            let mut ending = Some(ending);
            let mut published = None;
            let (entries, _, error) =
                lease_entries(&layout, Ok(&adm), &|_| Vec::new(), &mut || {
                    drop(ending.take());
                    let g = admit();
                    fs::write(owner(g.id()), owner_text(g.id())).unwrap();
                    published = Some(g);
                });
            let published = published.unwrap();
            let entry = |id: &str| {
                entries
                    .iter()
                    .find(|e| e["grant"] == id)
                    .unwrap_or_else(|| panic!("no entry of {id}: {entries:?}"))
                    .clone()
            };
            let p = entry(published.id());
            assert_eq!(
                p["live"], true,
                "a lease published meanwhile was shown ended: {p}"
            );
            assert_eq!(p["purpose"], "meanwhile");
            assert_eq!(error, None);
            entry(&ending_id)["live"] == false
        });
        leo_lock::end_epoch(
            &adm,
            Instant::now() + Duration::from_secs(10),
            || false,
            vec![],
        )
        .unwrap();
    }

    #[test]
    fn offer_lines_are_framed_and_refusals_are_plain() {
        let r: OfferRequest = serde_json::from_str(r#"{"host":0,"claim_ms":5}"#).unwrap();
        assert_eq!((r.host, r.claim_ms), (0, 5));
        assert!(serde_json::from_str::<OfferRequest>(r#"{"host":0,"claim_ms":5,"x":1}"#).is_err());
        let refused = serde_json::to_string(&OfferReply::Refused {
            refused: "no".into(),
        })
        .unwrap();
        assert_eq!(refused, r#"{"refused":"no"}"#);
        let cap = Capability {
            lease: format!("{:032x}", 1),
            epoch: format!("{:032x}", 2),
            host: 0,
            token: "a".repeat(64),
        };
        let line = serde_json::to_string(&OfferReply::Offered {
            token_id: 3,
            capability: cap.clone(),
        })
        .unwrap();
        match serde_json::from_str(&line).unwrap() {
            OfferReply::Offered {
                token_id,
                capability,
            } => assert_eq!((token_id, capability), (3, cap)),
            other => panic!("{other:?}"),
        }
    }
}
