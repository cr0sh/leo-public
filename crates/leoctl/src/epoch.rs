//! Lease-epoch lifecycle. The operator's freeze is the barrier against coarse clients; the process scans are
//! diagnostics. `epoch begin` requires the freeze procedure and `--frozen`. See docs/leases.md section 14.
//!
//! Recovery after a reboot (docs/lease-recovery.md) is two explicit claims, each checked against a measurement taken
//! now, never forced: `epoch recover --rebooted <lock host>` rebinds a journal of an earlier boot of the lock host to
//! this boot without admitting anyone ([`leo_lock::Locked::rebind`]), and `epoch end --rebooted <remote host>` fences
//! a remote host that rebooted with what its anchor measures now, which must be its recorded identity in a new boot
//! ([`leo_lock::end_epoch_rebooted`]). An outage alone is never evidence: while a host is unreachable both refuse.

use crate::install;
use crate::launch::{self, Cluster, Config, EXIT_REFUSED, Res, fail};
use crate::lease::{self, EXIT_TRANSITION};
use clap::Subcommand;
use leo_lock::{
    Admission, AnchorId, AnchorLink, ByteStream, Identity, Layout, Phase, PipeStream, Status,
    Topology,
};
use leo_paths::host::{Ssh, install_signals, pid_alive, sh_quote, signal_pending, utc_iso};
use leo_paths::install::LEO;
use serde_json::json;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::process::{Child, Command};
use std::time::{Duration, Instant};

const PROBE_LIMIT: Duration = Duration::from_secs(2);
const COMMAND_LIMIT: Duration = Duration::from_secs(10);
const MAX_TIMEOUT: u64 = 86400;

#[derive(Subcommand)]
pub enum EpochCmd {
    /// Show the epoch journal and each remote host's witness.
    Status,
    /// Check the preconditions to begin (read only); exit 0 ready, 4 blocked.
    Plan,
    /// Begin a lease epoch after following the freeze procedure.
    Begin {
        /// Attest that coarse clients are frozen and drained on both hosts.
        #[arg(long)]
        frozen: bool,
        /// Latest time to start publishing the guards, in seconds.
        #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u64).range(1..=MAX_TIMEOUT))]
        timeout: u64,
    },
    /// Fence every host and end the epoch, or resume an interrupted end.
    End {
        /// Attest that coarse clients will stay frozen through cleanup.
        #[arg(long)]
        frozen: bool,
        /// Maximum wait for leases and fences, in seconds.
        #[arg(long, value_parser = clap::value_parser!(u64).range(1..=MAX_TIMEOUT))]
        timeout: u64,
        /// A remote [[hosts]] name that rebooted since begin: fence it as its anchor measures it now (the recorded
        /// identity in a new boot). Repeat for each such host.
        #[arg(long, value_name = "HOST")]
        rebooted: Vec<String>,
    },
    /// Roll an interrupted begin back, keeping any remote witness in place; with no epoch, remove leftover lease
    /// records.
    Recover {
        /// The lock host's [[hosts]] name, after it rebooted since the journal was written: bind the journal to this
        /// boot (a committed epoch becomes an ending one, ended by `epoch end`), then recover.
        #[arg(long, value_name = "LOCK_HOST")]
        rebooted: Option<String>,
    },
    /// Fence and remove a remote witness after the epoch is gone.
    ClearWitness {
        /// The remote [[hosts]] name.
        #[arg(long)]
        host: String,
    },
}

impl EpochCmd {
    pub(crate) fn is_begin(&self) -> bool {
        matches!(self, Self::Begin { .. })
    }
}

pub(crate) fn run(cmd: EpochCmd) -> i32 {
    let result = match cmd {
        EpochCmd::Status => status(),
        EpochCmd::Plan => plan(),
        EpochCmd::Begin { frozen, timeout } => begin(frozen, timeout),
        EpochCmd::End {
            frozen,
            timeout,
            rebooted,
        } => end(frozen, timeout, &rebooted),
        EpochCmd::Recover { rebooted } => recover(rebooted.as_deref()),
        EpochCmd::ClearWitness { host } => clear_witness(&host),
    };
    match result {
        Ok(()) => 0,
        Err(f) => {
            tracing::error!(code = f.code, "[epoch] {}", f.msg);
            f.code
        }
    }
}

fn refused(e: impl std::fmt::Display) -> launch::Fail {
    fail(EXIT_TRANSITION, e.to_string())
}

fn load() -> Res<(Layout, Cluster)> {
    let layout = lease::layout().map_err(refused)?;
    let cluster = Cluster::new(Config::load(&launch::config_path()?)?)?;
    Ok((layout, cluster))
}

fn on_lock_host(cluster: &Cluster) -> Res<()> {
    if cluster.local != cluster.cfg.lock_index() {
        return Err(fail(
            EXIT_REFUSED,
            format!(
                "run epoch lifecycle commands on the lock host ({})",
                cluster.cfg.lock_host
            ),
        ));
    }
    Ok(())
}

fn remotes(cluster: &Cluster) -> impl Iterator<Item = usize> + '_ {
    (0..cluster.n()).filter(|&host| !cluster.is_local(host))
}

/// Serialize lifecycle commands across the gap between the library's fenced end and witness removal. The state
/// directory already exists (sync writes its record); locking the directory adds no file on a refused command.
/// The library journal lock still protects the journal against admission, including during the drain.
fn lifecycle_lock(layout: &Layout) -> Res<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY)
        .open(layout.state())
        .map_err(|e| refused(format!("{}: {e}", layout.state().display())))?;
    // SAFETY: this fd is owned by file and will stay open until the caller finishes its lifecycle operation.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(refused(format!(
            "cannot lock the state directory for epoch maintenance: {}",
            io::Error::last_os_error()
        )));
    }
    Ok(file)
}

fn deadline(timeout: u64) -> Instant {
    Instant::now() + Duration::from_secs(timeout)
}

/// Read only a bounded amount of stdout, with an absolute deadline, from one pinned batch ssh (or local bash).
/// An empty reply is not evidence of absence.
pub(crate) fn shell(cl: &Cluster, h: usize, script: &str, until: Instant) -> Res<String> {
    let mut command = if cl.is_local(h) {
        let mut command = Command::new("/bin/bash");
        command.arg("-c").arg(script);
        command
    } else {
        let ssh = Ssh {
            connect_s: 2,
            ..Ssh::COMMAND
        };
        let remote = format!("/bin/bash -c {}", sh_quote(script));
        let argv = ssh.argv(&[], &cl.cfg.hosts[h].ssh, Some(&remote));
        let mut command = Command::new(&argv[0]);
        command.args(&argv[1..]);
        command
    };
    let name = &cl.cfg.hosts[h].name;
    let error = |e| refused(format!("{name}: {e}"));
    if Instant::now() >= until {
        return Err(error("epoch command deadline passed".to_owned()));
    }
    let (mut stream, mut child) =
        PipeStream::spawn(&mut command).map_err(|e| error(e.to_string()))?;
    let read = (|| -> io::Result<Vec<u8>> {
        let mut output = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(io::ErrorKind::TimedOut.into());
            }
            stream.set_read_timeout(Some(left))?;
            let n = stream.read(&mut buf)?;
            if n == 0 {
                break;
            }
            if output.len() + n > 256 * 1024 {
                return Err(io::Error::other("epoch probe reply is too large"));
            }
            output.extend_from_slice(&buf[..n]);
        }
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break status;
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(io::ErrorKind::TimedOut.into());
            }
            std::thread::sleep(left.min(Duration::from_millis(10)));
        };
        if !status.success() {
            return Err(io::Error::other(format!("epoch probe exited {status}")));
        }
        Ok(output)
    })();
    if read.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    String::from_utf8(read.map_err(|e| error(e.to_string()))?).map_err(|e| error(e.to_string()))
}

// lstat, not shell `-e`: permission errors and dangling symlinks must not look absent.
const WITNESS_PROBE: &str = "use Errno qw(ENOENT); my @s = lstat($ARGV[0]); if (@s) { print qq(present\n); } elsif ($! == ENOENT) { print qq(absent\n); } else { die qq($ARGV[0]: $!\n); }";

fn probe_witness(cl: &Cluster, h: usize, path: Option<&Path>, until: Instant) -> Res<bool> {
    let path = path
        .map(|p| sh_quote(&p.to_string_lossy()))
        .unwrap_or_else(|| leo_paths::sh::join(leo_paths::sh::STATE_DIR, "lease"));
    let script = format!("perl -e {} {path}", sh_quote(WITNESS_PROBE));
    match shell(cl, h, &script, until)?.as_str() {
        "present\n" => Ok(true),
        "absent\n" => Ok(false),
        _ => Err(refused(format!(
            "{}: invalid witness reply",
            cl.cfg.hosts[h].name
        ))),
    }
}

fn journal_topology(layout: &Layout) -> Res<Topology> {
    layout
        .epoch()
        .map_err(refused)?
        .journal_topology()
        .map_err(refused)?
        .ok_or_else(|| refused("the journal has no managed topology"))
}

fn status() -> Res<()> {
    let layout = lease::layout().map_err(refused)?;
    let view = layout.status();
    let topology = view.id.as_ref().map(|id| {
        let t = journal_topology(&layout)?;
        if layout.status().id.as_ref() != Some(id) {
            return Err(refused("the journal changed during status"));
        }
        Ok(t)
    });
    let topology_json = topology.as_ref().and_then(|t| t.as_ref().ok()).map(|t| {
        json!({
            "lock_host": t.lock_host(),
            "anchors": t.anchors().collect::<Vec<_>>(),
        })
    });
    let topology_error = topology
        .as_ref()
        .and_then(|t| t.as_ref().err())
        .map(|f| &f.msg);
    tracing::info!(
        "epoch: {}{}{}",
        view.state(),
        view.phase().map(|p| format!(" ({p})")).unwrap_or_default(),
        view.id
            .as_ref()
            .map(|id| format!(" {id}"))
            .unwrap_or_default()
    );
    if let Some(detail) = view.detail() {
        tracing::info!("{detail}");
    }
    if let Some(t) = &topology_json {
        tracing::info!("topology: {t}");
    }
    if let Some(e) = topology_error {
        tracing::warn!("topology: unreadable ({e})");
    }
    let mut witnesses = Vec::new();
    let mut witness_error = None;
    match load() {
        Ok((_, cl)) => {
            for host in remotes(&cl) {
                let name = &cl.cfg.hosts[host].name;
                let recorded = topology.as_ref().and_then(|t| t.as_ref().ok());
                let probe = match recorded {
                    Some(t)
                        if t.lock_host() as usize != cl.local
                            || !t.anchors().map(|a| a.host() as usize).eq(remotes(&cl)) =>
                    {
                        Err(refused(
                            "the configured host layout differs from the recorded topology",
                        ))
                    }
                    Some(t) => {
                        let path = t
                            .anchors()
                            .find(|a| a.host() as usize == host)
                            .map(|a| a.witness().0);
                        probe_witness(&cl, host, path, Instant::now() + PROBE_LIMIT)
                    }
                    None => probe_witness(&cl, host, None, Instant::now() + PROBE_LIMIT),
                };
                let (state, error) = match probe {
                    Ok(true) => ("present", None),
                    Ok(false) => ("absent", None),
                    Err(f) => ("unreadable", Some(f.msg)),
                };
                tracing::info!(
                    "{name}: witness {state}{}",
                    error
                        .as_ref()
                        .map(|e| format!(" ({e})"))
                        .unwrap_or_default()
                );
                witnesses.push(json!({"host": name, "state": state, "error": error}));
            }
        }
        Err(f) => {
            tracing::warn!("remote witnesses: unreadable ({})", f.msg);
            witness_error = Some(f.msg);
        }
    }
    crate::out::event(
        "epoch",
        json!({"state": view.state(), "phase": view.phase(), "id": view.id,
        "detail": view.detail(), "topology": topology_json, "topology_error": topology_error,
        "witnesses": witnesses, "witness_error": witness_error}),
    );
    Ok(())
}

fn not_found(e: &io::Error) -> bool {
    e.kind() == io::ErrorKind::NotFound
}

fn check_absent(path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(_) => Err(format!("{} exists", path.display())),
        Err(e) if not_found(&e) => Ok(()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn check_empty(path: &Path) -> Result<(), String> {
    let check = || -> io::Result<bool> {
        let md = match fs::symlink_metadata(path) {
            Ok(md) => md,
            Err(e) if not_found(&e) => return Ok(true),
            Err(e) => return Err(e),
        };
        if !md.is_dir() {
            return Err(io::Error::other("not a directory"));
        }
        Ok(fs::read_dir(path)?.next().transpose()?.is_none())
    };
    match check() {
        Ok(true) => Ok(()),
        Ok(false) => Err(format!("{} is not empty", path.display())),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn check_private_or_absent(path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(md) if md.is_dir() && md.mode() & 0o777 == 0o700 => Ok(()),
        Ok(_) => Err(format!(
            "{} is not a private directory (0700)",
            path.display()
        )),
        Err(e) if not_found(&e) => Ok(()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}
fn check_inactive<F, T>(path: &Path, live: F) -> Result<(), String>
where
    F: FnOnce(T) -> bool,
    T: serde::de::DeserializeOwned,
{
    match fs::symlink_metadata(path) {
        Ok(md) if md.is_file() => {}
        Ok(_) => return Err(format!("{} is not a regular file", path.display())),
        Err(e) if not_found(&e) => return Ok(()),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    }
    let text = match fs::read(path) {
        Ok(text) => text,
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let record = serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if live(record) {
        Err(format!("{} is live", path.display()))
    } else {
        Ok(())
    }
}

pub(crate) fn install_records(cl: &mut Cluster, until: Instant) -> Res<()> {
    cl.installs = (0..cl.n())
        .map(|h| {
            let reply = shell(
                cl,
                h,
                &install::read_script(),
                until.min(Instant::now() + COMMAND_LIMIT),
            )?;
            let record = install::parse_read(&cl.cfg.hosts[h].name, &reply)?;
            if record.rec.state.join("install.txt") != record.at {
                return Err(fail(
                    EXIT_REFUSED,
                    format!(
                        "{}: its install record names another state directory; run `leoctl sync`",
                        cl.cfg.hosts[h].name
                    ),
                ));
            }
            Ok(record)
        })
        .collect::<Res<_>>()?;
    Ok(())
}

fn preflight(layout: &Layout, cl: &mut Cluster, until: Instant) -> Vec<String> {
    let mut blockers = Vec::new();
    if let Err(f) = on_lock_host(cl) {
        blockers.push(f.msg);
    }
    if cl.n() > 32 {
        blockers.push("a lease epoch supports at most 32 hosts".into());
    }
    if std::env::var_os(leo_lock::LEASE_ENV).is_some() {
        blockers.push(format!(
            "unset {} before beginning an epoch",
            leo_lock::LEASE_ENV
        ));
    }
    if std::env::var_os("LOCK").is_some() {
        blockers.push(
            "unset LOCK before beginning an epoch: older builds would follow it past the guards"
                .into(),
        );
    }
    let view = layout.status();
    if view.status != Status::NoEpoch {
        blockers.push(
            view.detail()
                .unwrap_or_else(|| format!("the local epoch is {}", view.state())),
        );
    }
    if let Ok(Some(why)) | Err(why) = layout.witness() {
        blockers.push(why);
    }
    for result in [
        check_absent(&layout.lock()),
        check_absent(&layout.dfly2_lock()),
        check_empty(&layout.leases_dir()),
        check_empty(&layout.admission_dir()),
        check_private_or_absent(&layout.journal_dir()),
        check_private_or_absent(&layout.private_dir()),
        check_private_or_absent(&layout.admission_dir()),
        check_inactive(
            &layout.state().join("service.json"),
            |s: crate::service::ServiceStatus| s.is_live(),
        ),
        check_inactive(&layout.state().join("launch.json"), |s: launch::Status| {
            s.is_live() && pid_alive(s.launcher_pid)
        }),
    ] {
        if let Err(why) = result {
            blockers.push(why);
        }
    }
    let records_read = match install_records(cl, until) {
        Ok(()) => {
            if let Err(f) = install::check(cl) {
                blockers.push(f.msg);
            }
            if cl.installs[cl.local].rec.state != layout.state() {
                blockers.push(
                    "local install record names another state directory: run `leoctl sync`".into(),
                );
            }
            true
        }
        Err(f) => {
            blockers.push(f.msg);
            false
        }
    };
    for h in 0..cl.n() {
        let name = &cl.cfg.hosts[h].name;
        if !cl.is_local(h) {
            match probe_witness(cl, h, None, until.min(Instant::now() + PROBE_LIMIT)) {
                Ok(true) => blockers.push(format!("{name}: a remote witness already stands; use `epoch clear-witness --host {name}` if there is no epoch")),
                Ok(false) => {},
                Err(f) => blockers.push(f.msg),
            }
        }
        if !records_read {
            continue;
        }
        // Same rank scan as Cluster::strays, with bounded, pinned ssh. Scan both model holders by using the
        // recorded leo-shmd and `hold`, without narrowing to either model's socket.
        for (kind, scan) in [
            ("stray rank", launch::pgrep_script(&cl.rank_path(h))),
            (
                "legacy holder",
                format!(
                    "pgrep -lf {}; [ $? -le 1 ]",
                    sh_quote(&format!(
                        "{} hold( |$)",
                        launch::rank_pattern(&cl.installs[h].rec.alias("leo-shmd"))
                    ))
                ),
            ),
        ] {
            match shell(cl, h, &scan, until.min(Instant::now() + COMMAND_LIMIT)) {
                Ok(out) => blockers.extend(
                    out.lines()
                        .filter(|l| !l.trim().is_empty())
                        .map(|l| format!("{name}: {kind}: {l}")),
                ),
                Err(f) => blockers.push(format!("{name}: cannot check for {kind}: {}", f.msg)),
            }
        }
    }
    blockers
}

fn report_plan(blockers: &[String]) -> Res<()> {
    for why in blockers {
        tracing::info!("blocked: {why}");
    }
    crate::out::event(
        "epoch_plan",
        json!({"ready": blockers.is_empty(), "blockers": blockers}),
    );
    if blockers.is_empty() {
        tracing::info!("ready (begin still requires the operator's freeze and drain)");
        Ok(())
    } else {
        Err(fail(EXIT_REFUSED, "begin preflight is blocked"))
    }
}

fn plan() -> Res<()> {
    match load() {
        Ok((layout, mut cl)) => report_plan(&preflight(&layout, &mut cl, deadline(30))),
        Err(f) => report_plan(&[f.msg]),
    }
}

/// Pinned anchor sessions with RAII reaping even if an operation fails before using every link.
#[derive(Default)]
pub(crate) struct AnchorChildren(Vec<Child>);
impl Drop for AnchorChildren {
    fn drop(&mut self) {
        lease::reap(&mut self.0);
    }
}

pub(crate) fn anchor(cl: &Cluster, h: usize, children: &mut AnchorChildren) -> Res<AnchorLink> {
    let host = &cl.cfg.hosts[h];
    let argv = lease::anchor_argv(&host.ssh, &cl.installs[h].rec.file(LEO).path, h as u32);
    let (stream, child) = PipeStream::spawn(Command::new(&argv[0]).args(&argv[1..]))
        .map_err(|e| refused(format!("{}: cannot start its anchor: {e}", host.name)))?;
    children.0.push(child);
    Ok(AnchorLink::new(h as u32, Box::new(stream)))
}

fn admission(layout: &Layout, cl: &Cluster) -> Res<Admission> {
    if cl.n() > 32 {
        return Err(fail(
            EXIT_REFUSED,
            "a lease epoch supports at most 32 hosts",
        ));
    }
    layout
        .admission(cl.n() as u32, cl.cfg.lock_index() as u32)
        .map_err(refused)
}

fn frozen_or_refuse(frozen: bool) -> Res<()> {
    if frozen {
        Ok(())
    } else {
        Err(fail(
            EXIT_REFUSED,
            "freeze and drain coarse clients first (docs/leases.md section 6), then pass --frozen",
        ))
    }
}

/// The prologue of every change of a remote witness (`<state>/lease`, the first argument): an exclusive `flock` on
/// its stable parent, the host's state directory, waited for at most 8 s and held until the script exits; and
/// `finish`, which deletes what an interrupted removal left (`<name>.retired.<ino>.<pid>` beside the witness, renamed
/// away from the witness's name before any of it was deleted, so never a live witness). Begin's staging and every
/// removal hold it, so a removal's check of the witness's identity and its rename are one step to them.
const WITNESS_LOCK: &str = r#"use Fcntl qw(:flock O_RDONLY); use Errno qw(ENOENT); use File::Path qw(remove_tree);
my $w = shift @ARGV; (my $d = $w) =~ s{/[^/]+\z}{}; (my $base = $w) =~ s{\A.*/}{};
sysopen(my $parent, $d, O_RDONLY) or die qq($d: $!\n);
{ local $SIG{ALRM} = sub { die qq(the witness lock of $d is busy\n) }; alarm 8; flock($parent, LOCK_EX) or die qq(lock $d: $!\n); alarm 0; }
sub finish { opendir(my $dh, $d) or die qq($d: $!\n); for my $n (grep { /\A\Q$base\E\.retired\.[0-9]+\.[0-9]+\z/ } readdir($dh)) { remove_tree(qq($d/$n), { error => \my $err }); die qq($d/$n: not removed\n) if @$err; } }
"#;

/// Begin's staging of a witness under the witness lock: makes it (0700; an existing entry fails) and prints its
/// device and inode numbers.
const WITNESS_STAGE: &str = r#"mkdir($w, 0700) or die qq(mkdir $w: $!\n); chmod(0700, $w) or die qq(chmod $w: $!\n);
my @s = lstat($w) or die qq($w: $!\n); print qq($s[0] $s[1]\n);
"#;

/// A removal under the witness lock (arguments: device, inode, mode): finishes leftovers, then (unless the mode is
/// `leftovers`) checks that the witness is the measured directory (an absent one is done), for `staged` that it holds
/// at most its regular `lease.lock`, renames it to a retirement name and deletes only that.
const WITNESS_RETIRE: &str = r#"my ($dev, $ino, $mode) = @ARGV; finish(); exit 0 if $mode eq 'leftovers';
my @s = lstat($w); if (!@s) { die qq($w: $!\n) unless $! == ENOENT; exit 0; }
die qq(not the measured witness: $w\n) unless -d _ && $s[0] == $dev && $s[1] == $ino;
if ($mode eq 'staged') { opendir(my $x, $w) or die qq($w: $!\n); my @e = grep { $_ ne '.' && $_ ne '..' } readdir($x);
  die qq($w holds more than its lease lock\n) if grep { $_ ne 'lease.lock' } @e;
  die qq($w/lease.lock is not a regular file\n) if @e && (-l qq($w/lease.lock) || !-f _); }
my $r = qq($d/$base.retired.$s[1].$$); rename($w, $r) or die qq(rename $w: $!\n);
remove_tree($r, { error => \my $err }); die qq($r: not removed\n) if @$err;
"#;

/// How [`remove_witness`] may remove a witness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Retire {
    /// After a fence of its host proved it empty: with everything in it.
    Fenced,
    /// The cleanup of an uncommitted begin, which knows only its own `lease.lock`: nothing else may be in it.
    Staged,
}

fn witness_script(body: &str, args: &[String]) -> String {
    let args: Vec<String> = args.iter().map(|a| sh_quote(a)).collect();
    format!(
        "perl -e {} {}",
        sh_quote(&format!("{WITNESS_LOCK}{body}")),
        args.join(" ")
    )
}

/// The removal of the witness `path` measured as `id` (see [`WITNESS_RETIRE`]).
fn retire_script(path: &Path, id: Identity, how: Retire) -> String {
    let mode = match how {
        Retire::Fenced => "fenced",
        Retire::Staged => "staged",
    };
    witness_script(
        WITNESS_RETIRE,
        &[
            path.to_string_lossy().into_owned(),
            id.dev.to_string(),
            id.ino.to_string(),
            mode.into(),
        ],
    )
}

/// Only the deletion of retirement leftovers beside the witness `path`.
fn leftovers_script(path: &Path) -> String {
    witness_script(
        WITNESS_RETIRE,
        &[
            path.to_string_lossy().into_owned(),
            "0".into(),
            "0".into(),
            "leftovers".into(),
        ],
    )
}

/// Begin's staging of the witness `path`.
fn stage_script(path: &Path) -> String {
    witness_script(WITNESS_STAGE, &[path.to_string_lossy().into_owned()])
}

/// Removes the remote witness `path` of host `h` only while it is the directory measured as `id`, not whatever a
/// later process has installed at that path: checked and renamed away under the witness lock, which begin's staging
/// takes too, then deleted under its retirement name. A retry finishes what an interrupted one left.
fn remove_witness(cl: &Cluster, h: usize, path: &Path, id: Identity, how: Retire) -> Res<()> {
    let script = retire_script(path, id, how);
    shell(cl, h, &script, Instant::now() + COMMAND_LIMIT).map(|_| ())
}

// Only leo's dev-dependency enables this pause for lifecycle tests.
#[cfg(feature = "test-epoch-pause")]
fn pause_at_journal_step(step: &str, boundary: &str) -> std::ops::ControlFlow<()> {
    if step != boundary {
        return std::ops::ControlFlow::Continue(());
    }
    let Some(marker) = std::env::var_os("LEO_TEST_EPOCH_PAUSE_AT") else {
        return std::ops::ControlFlow::Continue(());
    };
    if File::create_new(marker).is_ok() {
        // The test sends SIGKILL after observing the marker. Never wait indefinitely if the test fails.
        std::thread::sleep(Duration::from_secs(20));
    }
    std::ops::ControlFlow::Break(())
}
fn begin(frozen: bool, timeout: u64) -> Res<()> {
    use std::os::unix::fs::DirBuilderExt;
    frozen_or_refuse(frozen)?;
    let until = deadline(timeout);
    let (layout, mut cl) = load().map_err(|f| fail(EXIT_REFUSED, f.msg))?;
    on_lock_host(&cl)?;
    let _life = lifecycle_lock(&layout)?;
    report_plan(&preflight(&layout, &mut cl, until))?;
    if Instant::now() >= until {
        return Err(refused("epoch begin deadline passed before setup"));
    }
    let params = leo_lock::BeginParams {
        id: leo_lock::random_id().map_err(refused)?,
        since: utc_iso(launch::unix_now()),
    };
    let mut created = Vec::new();
    let mut witnesses = Vec::new();
    let journal_lock = layout.journal_dir().join("journal.lock");
    let new_journal_lock = check_absent(&journal_lock).is_ok();
    let mut locked_journal = false;
    let result = (|| {
        for path in [
            layout.journal_dir(),
            layout.private_dir(),
            layout.admission_dir(),
        ] {
            match fs::DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => created.push(path),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    check_private_or_absent(&path).map_err(refused)?;
                }
                Err(e) => return Err(refused(format!("{}: {e}", path.display()))),
            }
        }
        let adm = admission(&layout, &cl)?;
        let mut children = AnchorChildren::default();
        let mut measured = Vec::new();
        for h in remotes(&cl) {
            let path = Layout::new(&cl.installs[h].rec.state).lease_dir();
            let script = stage_script(&path);
            let ids = shell(&cl, h, &script, until.min(Instant::now() + COMMAND_LIMIT))
                .map_err(|f| fail(f.code, format!("{}; use epoch status to check for a witness left by an interrupted ssh", f.msg)))?;
            let (dev, ino) = ids
                .trim()
                .split_once(' ')
                .and_then(|(d, i)| Some((d.parse().ok()?, i.parse().ok()?)))
                .ok_or_else(|| refused("invalid witness identity reply; check epoch status"))?;
            let id = Identity { dev, ino };
            witnesses.push((h, path.clone(), id));
            let mut link = anchor(&cl, h, &mut children)?;
            let measured_anchor = link.identify_by(until).map_err(refused)?;
            if measured_anchor.witness() != (path.as_path(), id) {
                return Err(refused(format!(
                    "{}: its anchor measured another witness than the install record",
                    cl.cfg.hosts[h].name
                )));
            }
            measured.push(measured_anchor);
        }
        let topology = adm.roots().topology(measured).map_err(refused)?;
        if Instant::now() >= until {
            return Err(refused("epoch begin deadline passed before publication"));
        }
        let mut locked = adm.epoch().lock().map_err(refused)?;
        locked_journal = true;
        #[cfg(not(feature = "test-epoch-pause"))]
        let begun = locked.begin_managed(params, &topology);
        #[cfg(feature = "test-epoch-pause")]
        let begun = leo_lock::begin_managed_hooked(&mut locked, params, &topology, |step| {
            pause_at_journal_step(step, "AfterPlanned")
        });
        let id = begun.map_err(refused)?;
        tracing::info!("epoch {id} committed");
        crate::out::event("epoch_began", json!({"id": id}));
        Ok(())
    })();
    // If publication was interrupted, the journal owns cleanup; a witness must keep refusing coarse on the peer.
    // Before taking the journal lock, only roll back the resources this invocation staged. Once publication
    // may have begun, require positive evidence it was fully rolled back before removing a witness.
    if result.is_err()
        && (!locked_journal || layout.epoch().is_ok_and(|e| e.status() == Status::NoEpoch))
    {
        for (h, path, id) in witnesses {
            if let Err(f) = remove_witness(&cl, h, &path, id, Retire::Staged) {
                tracing::warn!("{}; use epoch clear-witness", f.msg);
            }
        }
        if locked_journal
            && new_journal_lock
            && let Err(e) = fs::remove_file(&journal_lock)
        {
            tracing::warn!("{}: {e}", journal_lock.display());
        }
        for path in created.into_iter().rev() {
            if let Err(e) = fs::remove_dir(&path) {
                tracing::warn!("{}: {e}", path.display());
            }
        }
    }
    result
}

/// The configured host named `name` (2 when there is none).
fn host_named(cl: &Cluster, name: &str) -> Res<usize> {
    (0..cl.n())
        .find(|&h| cl.cfg.hosts[h].name == name)
        .ok_or_else(|| fail(2, format!("{name:?} is not a configured [[hosts]] name")))
}

fn recover(rebooted: Option<&str>) -> Res<()> {
    let (layout, cl) = load()?;
    on_lock_host(&cl)?;
    if let Some(name) = rebooted
        && host_named(&cl, name)? != cl.local
    {
        return Err(fail(
            EXIT_REFUSED,
            format!(
                "{name} is a remote host: a remote host that rebooted is ended with \
                 `epoch end --frozen --timeout S --rebooted {name}`; `epoch recover --rebooted` names the lock host"
            ),
        ));
    }
    let _life = lifecycle_lock(&layout)?;
    let mut status = layout.status().status;
    if rebooted.is_some() {
        // the claim acts only on what proves a reboot: a journal of another boot of this host. Anything else (a
        // journal of this boot in any phase, or none) is refused untouched; the unflagged command handles it, also
        // the retry of a rebind that was interrupted after its journal write.
        let Status::BootChanged { current, .. } = &status else {
            let view = layout.status();
            return Err(refused(format!(
                "this host did not reboot since the journal was written (the epoch is {}{}): --rebooted acts only on \
                 a journal of an earlier boot; nothing changed; run {}",
                view.state(),
                view.phase().map(|p| format!(" {p}")).unwrap_or_default(),
                unflagged(&layout, &status)?
            )));
        };
        let ep = layout.epoch().map_err(refused)?;
        let mut lock = ep.lock().map_err(refused)?;
        let r = lock.rebind().map_err(refused)?;
        tracing::info!(
            "epoch {}: rebound from boot {} to this boot {current}, phase {:?}; nothing was retired",
            r.id,
            r.from_boot,
            r.phase
        );
        drop(lock);
        status = layout.status().status;
        if status == Status::Pending(Phase::Ending)
            && ep.journal_topology().map_err(refused)?.is_some()
        {
            tracing::info!(
                "the epoch is ending and admits nothing; end it with `epoch end --frozen --timeout S` (with \
                 `--rebooted <host>` for each remote host that rebooted too); should this command stop before, run \
                 that, not `epoch recover --rebooted` again"
            );
            return Ok(());
        }
    }
    match status {
        Status::NoEpoch => return remove_leftovers(&layout),
        Status::BootChanged { recorded, current } => {
            return Err(refused(format!(
                "the journal is of boot {recorded}, this is boot {current}: after a reboot of this host run \
                 `epoch recover --rebooted {}`; nothing changed",
                cl.cfg.hosts[cl.local].name
            )));
        }
        Status::Pending(Phase::Intent | Phase::Planned | Phase::Ending) | Status::Committed => {}
        other => {
            return Err(refused(format!(
                "the journal cannot be recovered: {other:?}"
            )));
        }
    }
    let ep = layout.epoch().map_err(refused)?;
    if ep.status() == Status::Pending(Phase::Ending)
        && ep.journal_topology().map_err(refused)?.is_some()
    {
        return Err(refused(
            "an interrupted end needs fresh fences: use `epoch end --frozen --timeout S`",
        ));
    }
    let mut lock = ep.lock().map_err(refused)?;
    let result = lock.recover().map_err(refused)?;
    tracing::info!("epoch recovery: {result:?}; use epoch status to check remote witnesses");
    Ok(())
}

/// The command without `--rebooted` that handles an epoch in `status` (of this boot, or none).
fn unflagged(layout: &Layout, status: &Status) -> Res<&'static str> {
    let managed = || -> Res<bool> {
        Ok(layout
            .epoch()
            .map_err(refused)?
            .journal_topology()
            .map_err(refused)?
            .is_some())
    };
    Ok(match status {
        Status::NoEpoch | Status::Pending(Phase::Intent | Phase::Planned) => "`epoch recover`",
        Status::Pending(Phase::Ending) if !managed()? => "`epoch recover`",
        Status::Pending(_) | Status::Committed => "`epoch end --frozen --timeout S`",
        _ => "`epoch status`: this state has no recovery command",
    })
}

/// With no epoch, removes the lease records an end left when it was interrupted after the journal was removed
/// (`leases/` and `admission/`), under the journal lock when there is a journal directory (a held lock: 75, nothing
/// removed).
fn remove_leftovers(layout: &Layout) -> Res<()> {
    let ep = match check_absent(&layout.journal_dir()) {
        Ok(()) => None,
        Err(_) => Some(layout.epoch().map_err(refused)?),
    };
    let _journal = ep
        .as_ref()
        .map(leo_lock::Epoch::lock)
        .transpose()
        .map_err(refused)?;
    if layout.status().status != Status::NoEpoch {
        return Err(refused("an epoch appeared; nothing removed"));
    }
    let mut removed = Vec::new();
    for dir in [layout.leases_dir(), layout.admission_dir()] {
        match fs::remove_dir_all(&dir) {
            Ok(()) => removed.push(dir.display().to_string()),
            Err(e) if not_found(&e) => {}
            Err(e) => return Err(refused(format!("{}: {e}", dir.display()))),
        }
    }
    if removed.is_empty() {
        tracing::info!("no epoch to recover; use epoch status to check remote witnesses");
    } else {
        tracing::info!(
            "no epoch; removed the leftover lease records {}; use epoch status to check remote witnesses",
            removed.join(", ")
        );
    }
    Ok(())
}

fn end(frozen: bool, timeout: u64, rebooted: &[String]) -> Res<()> {
    frozen_or_refuse(frozen)?;
    let until = deadline(timeout);
    let (layout, mut cl) = load()?;
    on_lock_host(&cl)?;
    let mut claimed = Vec::new();
    for name in rebooted {
        let h = host_named(&cl, name)?;
        if h == cl.local {
            return Err(fail(
                EXIT_REFUSED,
                format!(
                    "{name} is the lock host: after its reboot run `epoch recover --rebooted {name}` first; \
                     `epoch end --rebooted` names remote hosts"
                ),
            ));
        }
        if claimed.contains(&h) {
            return Err(fail(2, format!("--rebooted {name} is given twice")));
        }
        claimed.push(h);
    }
    let _life = lifecycle_lock(&layout)?;
    let state = layout.status();
    if let Status::BootChanged { .. } = state.status {
        return Err(refused(format!(
            "the journal is of an earlier boot of this host: run `epoch recover --rebooted {}` first; nothing changed",
            cl.cfg.hosts[cl.local].name
        )));
    }
    if !matches!(
        state.status,
        Status::Committed | Status::Pending(Phase::Ending)
    ) {
        return Err(refused(format!(
            "cannot end an epoch in state {}",
            state.state()
        )));
    }
    let topology = journal_topology(&layout)?;
    let hosts: Vec<_> = topology.anchors().map(|a| a.host() as usize).collect();
    if topology.lock_host() as usize != cl.local || !remotes(&cl).eq(hosts.iter().copied()) {
        return Err(refused(
            "the configured host layout differs from the recorded topology",
        ));
    }
    install_records(&mut cl, until)?;
    // Only retire authority here: even a stale sync record can locate the executable. The fence still has to
    // match the anchor identity recorded at begin (for a host claimed rebooted, the one measured now, which must be
    // the recorded one in a new boot) before the journal or a witness is removed.
    let adm = admission(&layout, &cl)?;
    let mut children = AnchorChildren::default();
    let mut measured: Vec<AnchorId> = Vec::new();
    for &h in &claimed {
        let name = &cl.cfg.hosts[h].name;
        let recorded = topology
            .anchors()
            .find(|a| a.host() as usize == h)
            .expect("checked: a remote host of the topology");
        let now = anchor(&cl, h, &mut children)?
            .measure_by(until)
            .map_err(|e| {
                refused(format!(
                    "{name}: cannot measure its anchor ({e}); nothing changed"
                ))
            })?;
        if now.boot() == recorded.boot() {
            return Err(refused(format!(
                "{name} did not reboot since begin: run `epoch end` without --rebooted {name}; nothing changed"
            )));
        }
        now.reboot_of(recorded)
            .map_err(|why| refused(format!("{name}: {why}; nothing changed")))?;
        tracing::info!(
            "{name}: rebooted since begin; its fence is bound to what its anchor measures now"
        );
        measured.push(now);
    }
    let links = hosts
        .iter()
        .map(|&h| anchor(&cl, h, &mut children))
        .collect::<Res<_>>()?;
    install_signals();
    let stopped = || signal_pending() != 0;
    #[cfg(not(feature = "test-epoch-pause"))]
    let ended = leo_lock::end_epoch_rebooted(&adm, until, stopped, links, measured.clone());
    #[cfg(feature = "test-epoch-pause")]
    let ended = leo_lock::end_epoch_hooked(&adm, until, stopped, links, measured.clone(), |step| {
        pause_at_journal_step(step, "AfterEnding")
    });
    ended.map_err(|e| {
        let mut msg = e.to_string();
        if measured.is_empty() && msg.contains("WrongAnchor") {
            msg.push_str(
                "; a remote host's anchor is not the one recorded at begin: if that host rebooted, see \
                 docs/lease-recovery.md (`epoch end --rebooted <host>`)",
            );
        }
        refused(msg)
    })?;
    let _journal = adm.epoch().lock().map_err(refused)?;
    if adm.epoch().status() != Status::NoEpoch {
        return Err(refused("another journal stands; witnesses kept"));
    }
    let mut errors = Vec::new();
    for a in topology.anchors() {
        let fenced = measured.iter().find(|m| m.host() == a.host()).unwrap_or(a);
        let (path, id) = fenced.witness();
        if let Err(f) = remove_witness(&cl, a.host() as usize, path, id, Retire::Fenced) {
            errors.push(f.msg);
        }
    }
    // Fenced end proved every holder of a grant is gone. Keep the journal's permanent lock files, but no
    // admission record or owner file from an old epoch applies to the next one.
    for dir in [layout.leases_dir(), layout.admission_dir()] {
        if let Err(e) = fs::remove_dir_all(&dir)
            && !not_found(&e)
        {
            errors.push(format!("{}: {e}", dir.display()));
        }
    }
    if !errors.is_empty() {
        return Err(fail(
            1,
            format!(
                "the epoch ended, but cleanup is incomplete: {}; check epoch status and use epoch clear-witness",
                errors.join("; ")
            ),
        ));
    }
    tracing::info!("epoch ended; remote witnesses removed");
    Ok(())
}

fn clear_witness(name: &str) -> Res<()> {
    let (layout, mut cl) = load()?;
    on_lock_host(&cl)?;
    let _life = lifecycle_lock(&layout)?;
    if layout.status().status != Status::NoEpoch || layout.witness().map_err(refused)?.is_some() {
        return Err(refused(
            "a local journal or guard stands; a witness cannot be cleared",
        ));
    }
    let hosts: Vec<_> = remotes(&cl)
        .filter(|&h| cl.cfg.hosts[h].name == name)
        .collect();
    let [h] = hosts[..] else {
        return Err(fail(
            EXIT_REFUSED,
            format!("{name:?} does not name exactly one remote host"),
        ));
    };
    if !probe_witness(&cl, h, None, Instant::now() + PROBE_LIMIT)? {
        // what an interrupted removal left beside the witness's name: finished under the witness lock
        install_records(&mut cl, deadline(30))?;
        let path = Layout::new(&cl.installs[h].rec.state).lease_dir();
        shell(
            &cl,
            h,
            &leftovers_script(&path),
            Instant::now() + COMMAND_LIMIT,
        )?;
        tracing::info!("{name}: no witness");
        return Ok(());
    }
    let until = deadline(30);
    install_records(&mut cl, until)?;
    // A failed sync must not strand an orphan witness. A fresh measurement and fence, not file timestamps,
    // decide whether this pinned peer can clear its witness.
    let mut children = AnchorChildren::default();
    let path = Layout::new(&cl.installs[h].rec.state).lease_dir();
    let quoted_path = sh_quote(&path.to_string_lossy());
    let checked = "my @d = lstat($ARGV[0]); die qq(not a private witness directory: $ARGV[0]\\n) unless @d && -d _ && ($d[2] & 0777) == 0700; my @lock = lstat(qq($ARGV[0]/lease.lock)); if (@lock) { die qq(not a regular lease lock\\n) unless -f _; } else { opendir(my $d, $ARGV[0]) or die $!; die qq(witness has entries but no lease lock\\n) if grep { $_ ne q(.) && $_ ne q(..) } readdir($d); }";
    shell(
        &cl,
        h,
        &format!("perl -e {} {quoted_path}", sh_quote(checked)),
        until,
    )?;
    // A normal begin makes both directories before starting a remote create. When setup left no journal roots,
    // the lifecycle lock still excludes every CLI begin; don't create a journal just to clear an orphan witness.
    let epoch = match check_absent(&layout.journal_dir()) {
        Ok(()) => None,
        Err(_) => Some(layout.epoch().map_err(refused)?),
    };
    let _journal = epoch
        .as_ref()
        .map(leo_lock::Epoch::lock)
        .transpose()
        .map_err(refused)?;
    if layout.status().status != Status::NoEpoch {
        return Err(refused(
            "a local journal or guard appeared; the witness cannot be cleared",
        ));
    }
    let id: AnchorId = anchor(&cl, h, &mut children)?
        .identify_by(until)
        .map_err(refused)?;
    let (path, identity) = id.witness();
    if path != Layout::new(&cl.installs[h].rec.state).lease_dir() {
        return Err(refused(
            "the measured witness is not in the recorded state directory",
        ));
    }
    let mut fence = anchor(&cl, h, &mut children)?;
    fence.fence(until, &id).map_err(refused)?;
    remove_witness(&cl, h, path, identity, Retire::Fenced)?;
    tracing::info!("{name}: fenced witness removed");
    Ok(())
}

/// The remote witness scripts, run here with bash on a scratch state directory (as the fake ssh runs them).
#[cfg(test)]
mod witness_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::process::Stdio;

    fn bash(script: &str) -> std::process::Child {
        Command::new("/bin/bash")
            .arg("-c")
            .arg(script)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    }

    fn run(script: &str) -> Result<String, String> {
        let o = bash(script).wait_with_output().unwrap();
        let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        if o.status.success() {
            Ok(text(&o.stdout))
        } else {
            Err(text(&o.stderr))
        }
    }

    fn stage(w: &Path) -> Identity {
        let out = run(&stage_script(w)).unwrap();
        let (d, i) = out.trim().split_once(' ').unwrap();
        let id = Identity {
            dev: d.parse().unwrap(),
            ino: i.parse().unwrap(),
        };
        assert_eq!(id, Identity::at(w).unwrap());
        assert_eq!(fs::metadata(w).unwrap().permissions().mode() & 0o777, 0o700);
        id
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        v
    }

    /// Staging makes the witness (never over an existing one); a fenced removal takes it with everything in it, a
    /// staged one only while it holds at most its lease lock; an absent witness is done.
    #[test]
    fn the_witness_is_staged_and_removed_by_identity() {
        let s = tempfile::tempdir().unwrap();
        let w = s.path().join("lease");
        let id = stage(&w);
        assert!(run(&stage_script(&w)).is_err(), "staged over a witness");
        fs::write(w.join("lease.lock"), "").unwrap();
        fs::write(w.join("other"), "").unwrap();
        let e = run(&retire_script(&w, id, Retire::Staged)).unwrap_err();
        assert!(e.contains("more than its lease lock"), "{e}");
        assert!(w.join("other").exists());
        fs::remove_file(w.join("other")).unwrap();
        run(&retire_script(&w, id, Retire::Staged)).unwrap();
        assert_eq!(names(s.path()), Vec::<String>::new());
        let id = stage(&w);
        for d in ["grants", "sock", "segment"] {
            fs::create_dir(w.join(d)).unwrap();
            fs::write(w.join(d).join("x"), "").unwrap();
        }
        run(&retire_script(&w, id, Retire::Fenced)).unwrap();
        assert_eq!(names(s.path()), Vec::<String>::new());
        run(&retire_script(&w, id, Retire::Fenced)).unwrap();
    }

    /// A delayed removal of an earlier witness, after a clear and a new begin staged a successor, never touches the
    /// successor: neither when it comes after, nor when it waited on the witness lock while the successor was made.
    #[test]
    fn a_late_removal_never_touches_a_successor_witness() {
        let s = tempfile::tempdir().unwrap();
        let w = s.path().join("lease");
        let old = stage(&w);
        run(&retire_script(&w, old, Retire::Fenced)).unwrap();
        fs::create_dir(s.path().join("keep-inode-fresh")).unwrap();
        let new = stage(&w);
        assert_ne!(old, new);
        fs::write(w.join("lease.lock"), "").unwrap();
        let e = run(&retire_script(&w, old, Retire::Fenced)).unwrap_err();
        assert!(e.contains("not the measured witness"), "{e}");
        assert_eq!(Identity::at(&w).unwrap(), new);

        // the late removal waits on the witness lock (held here, as a clear and a begin hold it) while the witness
        // it measured is replaced; it then finds the successor and refuses
        let parent = File::open(s.path()).unwrap();
        // SAFETY: flock on a descriptor this test owns.
        assert_eq!(unsafe { libc::flock(parent.as_raw_fd(), libc::LOCK_EX) }, 0);
        let late = bash(&retire_script(&w, new, Retire::Fenced));
        fs::remove_dir_all(&w).unwrap();
        fs::create_dir(s.path().join("keep-inode-fresh-2")).unwrap();
        fs::create_dir(&w).unwrap();
        let successor = Identity::at(&w).unwrap();
        assert_ne!(successor, new);
        drop(parent);
        let o = late.wait_with_output().unwrap();
        assert!(!o.status.success());
        assert!(String::from_utf8_lossy(&o.stderr).contains("not the measured witness"));
        assert_eq!(Identity::at(&w).unwrap(), successor);
    }

    /// A removal interrupted between its rename and the deletion leaves a retirement directory beside the witness's
    /// name, never at it: the next removal (or the leftovers' cleanup of `clear-witness`) finishes it, and a live
    /// witness beside it is untouched.
    #[test]
    fn an_interrupted_removal_is_finished_by_the_next_one() {
        let s = tempfile::tempdir().unwrap();
        let w = s.path().join("lease");
        let left = s.path().join("lease.retired.12345.678");
        for d in ["grants", "sock"] {
            fs::create_dir_all(left.join(d)).unwrap();
            fs::write(left.join(d).join("x"), "").unwrap();
        }
        fs::write(s.path().join("lease.retired.note"), "not ours").unwrap();
        let id = stage(&w);
        run(&leftovers_script(&w)).unwrap();
        assert_eq!(names(s.path()), ["lease", "lease.retired.note"]);
        assert_eq!(Identity::at(&w).unwrap(), id);
        fs::create_dir_all(left.join("grants")).unwrap();
        run(&retire_script(&w, id, Retire::Fenced)).unwrap();
        assert_eq!(names(s.path()), ["lease.retired.note"]);
    }
}
