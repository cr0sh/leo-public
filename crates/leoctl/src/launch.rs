//! The launcher: `leoctl run|serve|stop` (ssh to the en4 aliases, no Python, no mlx.launch).
//!
//! - `leoctl run [--label L] [--rdma-dev A[,B]] -- <leo-rank args>...`: a foreground launch of `leo-rank <args>`
//!   on every host of the config (`leoctl --config`, `$LEO_CONFIG`, else `~/.config/leo/leo.toml`); it returns when
//!   every rank has ended. `--rdma-dev` replaces leo.toml's
//!   `rdma_dev` (JACCL's devices) for the launch.
//! - `leoctl serve [--label L] [--throttle none|<watts>|quiet] [-- <leo-rank args>]` under an attach lease (exclusive
//!   mode): `leo-rank --throttle T` in serving mode (no subcommand; T defaults to `none`, [`crate::quiet`]) plus an
//!   `ssh -N -L 127.0.0.1:<http>:127.0.0.1:<http>` forward to rank 0. It
//!   prints `ready http://127.0.0.1:<http>/v1` once `GET /v1/models` answers 200, and runs until a signal,
//!   `leoctl stop` or a rank exit. Not a daemon. SIGUSR1 drains: the launcher sends `kill -USR1` to rank 0
//!   (phase `draining`), which stops accepting, finishes or cancels its requests within `--drain-grace` and
//!   ends both ranks; the launcher then exits 0.
//! - `leoctl serve [--no-preempt] [--grace S] [--throttle T]` outside a lease: the cooperative supervisor
//!   ([`crate::service`]; T defaults to `quiet`), which runs this launcher as its child with the hidden
//!   `--forward-port P` (the forward and the probe use local port P; the child stops like on SIGTERM when its
//!   stdin reaches EOF, i.e. the supervisor died).
//! - `leoctl stop`: stops the latest launch and any stray rank, then verifies none is left on any host.
//!   Under an epoch it requires a lease. `leoctl stop --service` outside a lease stops only the cooperative
//!   supervisor and its child, if any.
//!
//! `run` and exclusive `serve` launch under `leoctl acquire` (or the supervisor's lease for its child) on
//! the host that owns one of the hosts' en4 addresses (the local host); the others are reached over
//! `ssh <alias>`. Each host runs the binaries and config its sync record
//! names ([`leo_paths::install`]: absolute paths, written by `leoctl sync`).
//!
//! Under a lease (`LEO_LEASE`, from a scoped `leoctl acquire`; docs/leases.md section 13.3) `run` and plain
//! `stop` verify the lease ([`crate::lease::verify_launch`]: 75 when it does not verify,
//! 4 when it does not hold every host), and each remote rank runs through `leo lease-exec` with an offer from the
//! acquire ([`lease_exec_argv`]). `serve` under a lease additionally needs `--shm attach` (exit 4 otherwise) and starts
//! no hold; plain `serve` acquires its own lease. Without an epoch `run` and `serve` refuse (75). Under a committed epoch
//! without a lease `run` and plain `stop` refuse (75).
//!
//! Exit codes of run/serve:
//! - 0: every rank exited 0;
//! - else the first failing rank's code, or 128+n when signal n stopped the launch (130/143 after SIGINT and
//!   SIGTERM);
//! - 4: preflight refused: less than 24 GB available here, a launch already active, rank processes already
//!   running, a host without a sync record, hosts with different builds (leo-rank's sha256) or configs, or a
//!   recorded file changed since the sync ([`crate::install::check`]);
//! - 5: an en4 alias is missing;
//! - 1: any other failure: ssh or rsync failure, a bad `leo.toml`, a stop that could not
//!   verify that no rank is left.
//!
//! Output: human lines through `tracing` on stderr; with `--json`, the result events (docs/ops.md §11) on stdout:
//! `started`, `ready` (serve), `exited`, and stop's `stopped`. No child process inherits leoctl's stdout.
//!
//! A rank's own codes 4 and 5 look like the preflight codes; preflight refusals print `[launch] ...` on
//! stderr and start nothing. `stop` exits 0 when no rank process is left on any host, else 1 with the
//! survivors listed.
//!
//! Run dir `<state>/runs/<YYYYmmddTHHMMSSZ>-<label>/` (each host's state dir from its record):
//! `command.txt` (argv, cwd, each rank's host and script), `install.txt` (every host's sync record under
//! `--- <host> (<path>)`), `status.json` (the final status) and `rank<r>/{log,ibv_devices.json}` (remote ranks'
//! dirs are rsynced back at the end).
//!
//! Status file `<state>/launch.json`: the latest launch ([`Status`]), written atomically at each change;
//! phases `starting`, `running`, `ready`, `draining`, `stopping` (live), `exited`, `stopped`, `stop_unverified`.
//! `throttle` is the serve's `--throttle` (`none` for run); with `quiet`, `quiet_state` is the quiet state at
//! launch ([`crate::quiet::QuietSnapshot`]).
//!
//! Before starting the ranks, run/serve read `iogpu.disable_wired_collector` on every host ([`wired_collector`]) and
//! print a warning (not a refusal) for each host where the IOGPU wired collector is on (docs/ops.md); each rank's
//! value is in the status (`iogpu_disable_wired_collector`).
//!
//! Rank environment ([`rank_env`]): what `mlx.launch --backend jaccl` sets (`MLX_RANK`,
//! `MLX_JACCL_COORDINATOR=<rank 0 addr>:<ports.jaccl>`, `MLX_IBV_DEVICES=<path of the n×n device JSON>`),
//! the MLX buffer settings ([`RANK_ENV`]), `LEO_RUN_DIR` (the rank's output dir), `LEO_CONFIG` (the host's recorded
//! config), `LEO_LOCK_HOST_HOME` and `LEO_LOCK_HOST_CWD` (the launcher's `$HOME` and working directory: rank 0 reads
//! leo.toml's `hf_snapshot` as `leoctl hold` does on the lock host, [`leo_paths::under_home`]), and `TZ`, this Mac's
//! time zone ([`crate::quiet::local_tz`]: quiet hours are the lock host's local time;
//! not set when unknown).
//!
//! The launcher never orphans a rank on purpose: the first failing rank or a signal stops the others
//! (SIGTERM, 5 s, SIGKILL), a rank that exits 0 gives the others 30 s, remote ranks run under `ssh -tt` so a
//! dying ssh client hangs them up. If leoctl itself is SIGKILLed, the local rank can survive; the next
//! launch then refuses (exit 4) until `leoctl stop`.
//!
//! Observability (`leo_obs`, leo.toml `[observability]`): a remote rank's ssh forwards the loopback ports of the
//! OTLP endpoint and ClickHouse back to this Mac (`-R 127.0.0.1:P:127.0.0.1:P`, [`ssh_argv`]); a port already bound
//! there only fails that forward, never the launch. Spans `launch` (with `drain` and `stop`) and a `ready` event;
//! `launches` rows at launch, ready, drain, stop and exit. Both carry `throttle`, the effective throttle at launch
//! (`none` or the target GPU watts per Mac).

use crate::install::{self, HostInstall};
use crate::obs::{self, LaunchRows};
use crate::out;
use crate::quiet::Throttle;
use leo_obs::config::ObsConfig;
use leo_paths::config::{Host, validate};
use leo_paths::host::{
    Ssh, owns_addr, pid_alive, sh_quote, signals_to_thread, status_code, utc_iso, utc_stamp,
    write_atomic,
};
use leo_paths::install::Install;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The MLX buffer settings every rank gets.
pub(crate) const RANK_ENV: [(&str, &str); 3] = [
    ("MLX_METAL_FAST_SYNCH", "1"),
    ("MLX_MAX_OPS_PER_BUFFER", "32"),
    ("MLX_MAX_MB_PER_BUFFER", "512"),
];
/// Available memory the launcher host must keep (GB = 1e9, as for a weight fill).
pub(crate) const MIN_AVAILABLE: u64 = 24_000_000_000;
pub(crate) const EXIT_REFUSED: i32 = 4;
pub(crate) const EXIT_EN4: i32 = 5;
/// The fatal exit status from the MLX JACCL mesh patch.
const EXIT_JACCL_FAILED: i32 = 6;
/// After one rank exits 0, the time the others get to end on their own.
const CLEAN_GRACE: Duration = Duration::from_secs(30);
/// SIGTERM to SIGKILL; 5 s + 5 s stays inside acquire's 10 s SIGKILL grace.
const STOP_WAIT: Duration = Duration::from_secs(5);
/// How long serve waits for `GET /v1/models` to answer 200.
const READY_LIMIT: Duration = Duration::from_secs(1800);
/// How long a remote rank's `lease-exec` has to claim its offer.
const OFFER_CLAIM: Duration = Duration::from_secs(60);

const LIVE: [&str; 5] = ["starting", "running", "ready", "draining", "stopping"];

/// A failure with its exit code.
#[derive(Debug)]
pub(crate) struct Fail {
    pub code: i32,
    pub msg: String,
}

pub(crate) type Res<T> = Result<T, Fail>;

pub(crate) fn fail(code: i32, msg: impl Into<String>) -> Fail {
    Fail {
        code,
        msg: msg.into(),
    }
}

// ---------------------------------------------------------------- config

/// The part of `leo.toml` the launcher reads; hosts are sorted by rank.
#[derive(Debug, Deserialize)]
pub(crate) struct Config {
    pub rdma_dev: Devices,
    /// The `[[hosts]]` name of the host that keeps the lock and the weight hold: the lock commands, `hold` and the
    /// cooperative `serve` run there only. Required (checked by [`Config::parse`]).
    #[serde(default)]
    pub lock_host: String,
    pub hosts: Vec<Host>,
    pub ports: Ports,
    /// leo.toml's `[observability]` (off when absent or invalid; `leo_obs::init` says why).
    #[serde(skip)]
    pub obs: ObsConfig,
}

/// The RDMA devices JACCL uses between every pair of ranks (`rdma_dev` in leo.toml, `leoctl run --rdma-dev`):
/// `a` or `a,b,...`, distinct and non-empty. JACCL stripes its collectives across several (MLX_IBV_DEVICES lists them
/// per cell); the TpAllSum transport takes the same cell, one link per device (at most two).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "String")]
pub struct Devices(pub Vec<String>);

impl std::str::FromStr for Devices {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let v: Vec<String> = s.split(',').map(|d| d.trim().to_string()).collect();
        if v.iter().any(String::is_empty) {
            return Err(format!(
                "rdma_dev {s:?}: want a device or a comma list of devices"
            ));
        }
        if (1..v.len()).any(|i| v[..i].contains(&v[i])) {
            return Err(format!("rdma_dev {s:?}: a device is listed twice"));
        }
        Ok(Devices(v))
    }
}

impl TryFrom<String> for Devices {
    type Error = String;

    fn try_from(s: String) -> Result<Self, String> {
        s.parse()
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct Ports {
    pub http: u16,
    pub jaccl: u16,
}

impl Config {
    /// Parses, and checks the hosts and `lock_host` ([`validate`]).
    pub(crate) fn parse(text: &str) -> Result<Config, String> {
        let mut c: Config = toml::from_str(text).map_err(|e| e.to_string())?;
        validate(&mut c.hosts, &c.lock_host)?;
        c.obs = ObsConfig::parse(text).unwrap_or_default();
        Ok(c)
    }

    /// The lock host's index in `hosts`.
    pub(crate) fn lock_index(&self) -> usize {
        self.hosts
            .iter()
            .position(|h| h.name == self.lock_host)
            .expect("Config::parse checked lock_host")
    }

    pub(crate) fn load(path: &Path) -> Res<Config> {
        let text = fs::read_to_string(path)
            .map_err(|e| fail(1, format!("cannot read {}: {e}", path.display())))?;
        Config::parse(&text).map_err(|e| fail(1, format!("{}: {e}", path.display())))
    }

    /// The one host whose addr this Mac owns: none is a missing en4 alias (exit 5), several is a bad config.
    pub(crate) fn local_host(&self, owns: impl Fn(&str) -> bool) -> Res<usize> {
        let local: Vec<usize> = (0..self.hosts.len())
            .filter(|&i| owns(&self.hosts[i].addr))
            .collect();
        match local[..] {
            [i] => Ok(i),
            [] => Err(fail(
                EXIT_EN4,
                format!(
                    "no en4 alias of {} is on this Mac: missing en4 alias",
                    self.hosts
                        .iter()
                        .map(|h| format!("{} ({})", h.addr, h.name))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )),
            _ => Err(fail(1, "several hosts of leo.toml are on this Mac")),
        }
    }

    pub(crate) fn coordinator(&self) -> String {
        format!("{}:{}", self.hosts[0].addr, self.ports.jaccl)
    }
}

/// Whether this Mac is leo.toml's lock host (an interface owns its `addr`); else why not, naming it. `what` runs
/// there only ("the lock commands run").
pub(crate) fn on_lock_host(what: &str) -> Res<()> {
    let cfg = Config::load(&config_path()?)?;
    check_lock_host(&cfg, what, owns_addr, &leo_paths::host::hostname())
}

/// [`on_lock_host`] with `owns` deciding which addresses are this Mac's (`hostname` only names it).
fn check_lock_host(
    cfg: &Config,
    what: &str,
    owns: impl Fn(&str) -> bool,
    hostname: &str,
) -> Res<()> {
    let h = &cfg.hosts[cfg.lock_index()];
    if owns(&h.addr) {
        return Ok(());
    }
    Err(fail(
        1,
        format!(
            "{what} on the lock host {} ({}) only: leo.toml lock_host (this host: {hostname})",
            h.name, h.addr,
        ),
    ))
}

// ---------------------------------------------------------------- shell, ssh, hosts

/// `ssh ... <alias> /bin/bash -c '<script>'` (the remote login shell is zsh). `tty`: the rank form, where
/// `-tt` makes a dying ssh client hang up the remote rank; else the plain command form. `reverse`: loopback
/// ports the remote end reaches this Mac's through (`-R 127.0.0.1:P:127.0.0.1:P`, [`obs::reverse_ports`]); without
/// ExitOnForwardFailure a port already bound there only loses that forward.
pub(crate) fn ssh_argv(alias: &str, tty: bool, reverse: &[u16], script: &str) -> Vec<String> {
    let ssh = if tty {
        Ssh {
            tty: Some(true),
            quiet: true,
            ..Ssh::SESSION
        }
    } else {
        Ssh::COMMAND
    };
    let remote = format!("/bin/bash -c {}", sh_quote(script));
    ssh.argv(&reverse_args(reverse), alias, Some(&remote))
}

/// `-R 127.0.0.1:P:127.0.0.1:P` for each port.
fn reverse_args(ports: &[u16]) -> Vec<String> {
    ports
        .iter()
        .flat_map(|p| ["-R".into(), format!("127.0.0.1:{p}:127.0.0.1:{p}")])
        .collect()
}

/// The remote rank of a launch under a lease: `ssh ... <alias> exec <leo> lease-exec --host H -- /bin/bash -c
/// '<script>'` with the host's recorded `leo`. No `-tt` (a pty would echo the capability that goes on standard input);
/// the session's end reaches `lease-exec` as the end of its standard input, and it stops the rank. Keep-alives and
/// `reverse` as in [`ssh_argv`].
pub(crate) fn lease_exec_argv(
    alias: &str,
    reverse: &[u16],
    leo: &Path,
    host: usize,
    script: &str,
) -> Vec<String> {
    let remote = format!(
        "exec {} lease-exec --host {host} -- /bin/bash -c {}",
        sh_quote(&leo.to_string_lossy()),
        sh_quote(script)
    );
    let ssh = Ssh {
        quiet: true,
        ..Ssh::SESSION
    };
    ssh.argv(&reverse_args(reverse), alias, Some(&remote))
}

/// The serve forward from local port `local` to rank 0's HTTP port `remote`.
pub(crate) fn forward_argv(alias: &str, local: u16, remote: u16) -> Vec<String> {
    let forward = [
        "-N",
        "-o",
        "ExitOnForwardFailure=yes",
        "-L",
        &format!("127.0.0.1:{local}:127.0.0.1:{remote}"),
    ]
    .map(String::from);
    Ssh::SESSION.argv(&forward, alias, None)
}

/// `ifconfig` output has `inet <addr> ` (the trailing space keeps 192.0.2.1 from matching 192.0.2.10).
pub(crate) fn ifconfig_has(out: &str, addr: &str) -> bool {
    out.contains(&format!("inet {addr} "))
}

/// The `pgrep -f` pattern (an extended regex) of ranks run from `rank`, the recorded leo-rank path: the path
/// with its metacharacters escaped, and the file name's first character in brackets so the pattern does not
/// match the command line that carries it.
pub(crate) fn rank_pattern(rank: &Path) -> String {
    let esc = |s: &str| -> String {
        s.chars()
            .flat_map(|c| {
                let meta = r"\.[]()*+?{}|^$".contains(c);
                meta.then_some('\\').into_iter().chain([c])
            })
            .collect()
    };
    let s = rank.to_string_lossy();
    let (dir, name) = s.rsplit_once('/').unwrap_or(("", &s));
    let mut name = name.chars();
    let first = name.next().map(|c| format!("[{c}]")).unwrap_or_default();
    format!("{}/{first}{}", esc(dir), esc(name.as_str()))
}

/// Lists `<pid> <command>` of every process run from `rank` (a host's recorded leo-rank); exit 0 also when none.
pub(crate) fn pgrep_script(rank: &Path) -> String {
    format!("pgrep -lf {}; [ $? -le 1 ]", sh_quote(&rank_pattern(rank)))
}

/// Sends `sig` (TERM, KILL) to each pid whose command runs `rank` (pid reuse check).
pub(crate) fn kill_script(pids: &[i32], sig: &str, rank: &Path) -> String {
    let pids: Vec<String> = pids.iter().map(i32::to_string).collect();
    format!(
        "for p in {}; do c=$(ps -p $p -o command= 2>/dev/null) || continue; \
         case \"$c\" in *{}*) kill -{sig} $p 2>/dev/null;; esac; done; exit 0",
        pids.join(" "),
        sh_quote(&rank.to_string_lossy())
    )
}

/// The hosts of a config and which one is this Mac: commands run locally under bash, else over ssh.
pub(crate) struct Cluster {
    pub cfg: Config,
    pub local: usize,
    /// Every host's sync record, by host index ([`Cluster::installed`]); empty from [`Cluster::new`].
    pub installs: Vec<HostInstall>,
}

impl Cluster {
    /// The config ([`leo_paths::config_file`]), the local host, the en4 check ([`Cluster::en4_check`], exit 5)
    /// and every host's sync record (one bash or ssh per host). A host without a record refuses (exit 4, naming
    /// `leoctl sync`). It does not compare the records: only commands that start ranks run [`install::check`]
    /// (stop, status and the like work across builds, on the recorded paths).
    pub(crate) fn installed() -> Res<Cluster> {
        let mut cl = Cluster::new(Config::load(&config_path()?)?)?;
        cl.en4_check()?;
        cl.installs = (0..cl.n())
            .map(|i| {
                let out = cl.sh_out(i, &install::read_script())?;
                install::parse_read(&cl.cfg.hosts[i].name, &out)
            })
            .collect::<Res<_>>()?;
        Ok(cl)
    }

    /// Without records (sync writes them).
    pub(crate) fn new(cfg: Config) -> Res<Cluster> {
        let local = cfg.local_host(owns_addr)?;
        Ok(Cluster {
            cfg,
            local,
            installs: Vec::new(),
        })
    }

    /// With host `local` as this Mac, without records.
    #[cfg(test)]
    pub(crate) fn new_at(cfg: Config, local: usize) -> Cluster {
        Cluster {
            cfg,
            local,
            installs: Vec::new(),
        }
    }

    /// Host `i`'s recorded leo-rank ([`Cluster::installed`] only).
    pub(crate) fn rank_path(&self, i: usize) -> PathBuf {
        self.installs[i].rec.alias("leo-rank")
    }

    /// The `[observability]` ports a remote rank's ssh forwards back to this Mac (traces and rows).
    pub(crate) fn reverse_ports(&self) -> Vec<u16> {
        obs::reverse_ports(&self.cfg.obs)
    }

    pub(crate) fn n(&self) -> usize {
        self.cfg.hosts.len()
    }

    pub(crate) fn is_local(&self, i: usize) -> bool {
        i == self.local
    }

    /// `script` on host `i`: `/bin/bash -c` here, plain ssh there; stdin is /dev/null.
    pub(crate) fn sh(&self, i: usize, script: &str) -> Command {
        let mut c = if self.is_local(i) {
            let mut c = Command::new("/bin/bash");
            c.arg("-c").arg(script);
            c
        } else {
            let argv = ssh_argv(&self.cfg.hosts[i].ssh, false, &[], script);
            let mut c = Command::new(&argv[0]);
            c.args(&argv[1..]);
            c
        };
        c.stdin(Stdio::null());
        c
    }

    /// Runs `script` on host `i` and returns its stdout; a non-zero exit is a failure (exit 1).
    pub(crate) fn sh_out(&self, i: usize, script: &str) -> Res<String> {
        let h = &self.cfg.hosts[i];
        let o = self
            .sh(i, script)
            .output()
            .map_err(|e| fail(1, format!("{}: cannot run: {e}", h.name)))?;
        if !o.status.success() {
            return Err(fail(
                1,
                format!(
                    "{}: `{script}` exited {}: {}",
                    h.name,
                    status_code(o.status),
                    String::from_utf8_lossy(&o.stderr).trim()
                ),
            ));
        }
        Ok(String::from_utf8_lossy(&o.stdout).into_owned())
    }

    /// Every host's en4 alias is up: the local one by construction, the others by `ssh <alias> ifconfig`.
    pub(crate) fn en4_check(&self) -> Res<()> {
        for (i, h) in self.cfg.hosts.iter().enumerate() {
            if self.is_local(i) {
                continue;
            }
            let out = self.sh_out(i, "ifconfig")?;
            if !ifconfig_has(&out, &h.addr) {
                return Err(fail(
                    EXIT_EN4,
                    format!(
                        "missing en4 alias: `ssh {} ifconfig` has no `inet {} ` on {}",
                        h.ssh, h.addr, h.name
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Rank processes on every host: (host, `<pid> <command>`).
    pub(crate) fn strays(&self) -> Res<Vec<(usize, String)>> {
        let mut v = Vec::new();
        for i in 0..self.n() {
            let out = self.sh_out(i, &pgrep_script(&self.rank_path(i)))?;
            v.extend(
                out.lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(|l| (i, l.to_string())),
            );
        }
        Ok(v)
    }

    /// Verified kill (see [`kill_script`]) of `pids` on host `i`; failures are printed.
    pub(crate) fn kill_ranks(&self, i: usize, pids: &[i32], sig: &str) {
        if pids.is_empty() {
            return;
        }
        if let Err(e) = self.sh_out(i, &kill_script(pids, sig, &self.rank_path(i))) {
            tracing::warn!(
                host = %self.cfg.hosts[i].name,
                "[launch] kill -{sig} {pids:?}: {}",
                e.msg
            );
        }
    }

    pub(crate) fn describe(&self, strays: &[(usize, String)]) -> String {
        strays
            .iter()
            .map(|(i, l)| format!("{}: {l}", self.cfg.hosts[*i].name))
            .collect::<Vec<_>>()
            .join("; ")
    }
}

/// Pids of `<pid> <command>` lines, per host.
pub(crate) fn stray_pids(n: usize, strays: &[(usize, String)]) -> Vec<Vec<i32>> {
    let mut v = vec![Vec::new(); n];
    for (i, l) in strays {
        if let Some(p) = l.split_whitespace().next().and_then(|p| p.parse().ok()) {
            v[*i].push(p);
        }
    }
    v
}

// ---------------------------------------------------------------- IOGPU wired collector

/// The sysctl that turns macOS's IOGPU wired-memory collector off (`1`; docs/ops.md). Not persistent: a reboot
/// turns the collector back on.
pub(crate) const WIRED_COLLECTOR_SYSCTL: &str = "iogpu.disable_wired_collector";

/// `sysctl -n iogpu.disable_wired_collector` on host `i` (trimmed), or None when it cannot be read.
fn read_wired_collector(cl: &Cluster, i: usize) -> Option<String> {
    let out = cl.sh_out(i, &format!("sysctl -n {WIRED_COLLECTOR_SYSCTL}"));
    out.ok().map(|s| s.trim().to_string())
}

/// The sysctl's value on every host, read with `read(i)` (None: unreadable), and one warning for each host where
/// it is not `1`: the collector is on there (an unreadable value counts as on, the macOS default). A warning never
/// stops the launch.
pub(crate) fn wired_collector(
    hosts: &[Host],
    read: impl Fn(usize) -> Option<String>,
) -> (Vec<Option<String>>, Vec<String>) {
    let values: Vec<Option<String>> = (0..hosts.len()).map(read).collect();
    let warnings = hosts
        .iter()
        .zip(&values)
        .filter(|(_, v)| v.as_deref() != Some("1"))
        .map(|(h, v)| {
            let is = v.as_deref().map_or("unreadable".to_string(), |v| format!("{v:?}"));
            format!(
                "{WIRED_COLLECTOR_SYSCTL} is {is} on {} (want 1): the IOGPU wired collector is on, so \
                 expect a ~1 s first-decode stall after prefills of 8K tokens or more and 16K TTFT above the gate. \
                 Fix: `sudo sysctl {WIRED_COLLECTOR_SYSCTL}=1` on {} (not persistent across reboots; \
                 docs/ops.md). Continuing.",
                h.name, h.name
            )
        })
        .collect();
    (values, warnings)
}

// ---------------------------------------------------------------- rank script

/// `MLX_IBV_DEVICES`'s file: n×n, null on the diagonal, the device elsewhere (as mlx.launch writes it); with several
/// devices each cell is their list, which JACCL stripes across.
pub(crate) fn ibv_devices_json(n: usize, devs: &Devices) -> String {
    let cell = match &devs.0[..] {
        [one] => serde_json::json!(one),
        all => serde_json::json!(all),
    };
    let m: Vec<Vec<Option<&serde_json::Value>>> = (0..n)
        .map(|i| (0..n).map(|j| (i != j).then_some(&cell)).collect())
        .collect();
    serde_json::to_string(&m).expect("json of strings")
}

/// Rank `r`'s env in order; each value is a shell word (`$d` is the rank dir). `config`: the host's recorded config.
/// `lock_dirs`: the launcher's (the lock host's) `$HOME` and working directory. `tz`: the launcher's time zone
/// ([`crate::quiet::local_tz`]), the zone rank 0 reads `[quiet] hours` in.
pub(crate) fn rank_env(
    cfg: &Config,
    r: usize,
    config: &Path,
    lock_dirs: (&Path, &Path),
    tz: Option<&str>,
) -> Vec<(&'static str, String)> {
    let mut v = vec![
        ("MLX_RANK", r.to_string()),
        ("MLX_JACCL_COORDINATOR", cfg.coordinator()),
        ("MLX_IBV_DEVICES", "\"$d/ibv_devices.json\"".to_string()),
    ];
    v.extend(RANK_ENV.iter().map(|(k, v)| (*k, v.to_string())));
    v.push(("LEO_RUN_DIR", "\"$d\"".into()));
    // Forward only the explicit profiling opt-in, not the caller's full environment.
    v.extend(timeline_env(
        std::env::var_os("LEO_TIMELINE"),
        std::env::var_os("LEO_TIMELINE_MAX_EVENTS"),
        std::env::var_os("LEO_TIMELINE_PASSES"),
    ));
    v.extend(signpost_env(std::env::var_os("LEO_SIGNPOST")));
    v.push((leo_paths::CONFIG_ENV, sh_quote(&config.to_string_lossy())));
    v.push((
        leo_paths::LOCK_HOST_HOME_ENV,
        sh_quote(&lock_dirs.0.to_string_lossy()),
    ));
    v.push((
        leo_paths::LOCK_HOST_CWD_ENV,
        sh_quote(&lock_dirs.1.to_string_lossy()),
    ));
    if let Some(tz) = tz {
        v.push(("TZ", sh_quote(tz)));
    }
    v
}

/// The ranks' timeline env from the launcher's `LEO_TIMELINE`, `LEO_TIMELINE_MAX_EVENTS` and `LEO_TIMELINE_PASSES`:
/// `LEO_TIMELINE=1` when it is `1`, then the event cap when it is a number (the native timeline's default otherwise)
/// and `LEO_TIMELINE_PASSES=1` when it is `1` (compute-pass timestamps); nothing when the timeline is off.
fn timeline_env(
    on: Option<std::ffi::OsString>,
    max_events: Option<std::ffi::OsString>,
    passes: Option<std::ffi::OsString>,
) -> Vec<(&'static str, String)> {
    if !on.is_some_and(|v| v == "1") {
        return vec![];
    }
    let mut v = vec![("LEO_TIMELINE", "1".to_string())];
    if let Some(n) = max_events.and_then(|m| m.to_str()?.parse::<u64>().ok()) {
        v.push(("LEO_TIMELINE_MAX_EVENTS", n.to_string()));
    }
    if passes.is_some_and(|p| p == "1") {
        v.push(("LEO_TIMELINE_PASSES", "1".to_string()));
    }
    v
}

/// Forward the explicit opt-in to either rank; no other values reach the remote command.
fn signpost_env(on: Option<std::ffi::OsString>) -> Option<(&'static str, String)> {
    on.filter(|v| v == "1")
        .map(|_| ("LEO_SIGNPOST", "1".into()))
}

/// The rsync arguments that bring a rank's dir back from its host. GPU capture traces (`*.gputrace`) never travel:
/// they embed buffer contents and stay on the host that captured them.
fn rank_dir_rsync_args(ssh_host: &str, remote_dir: &str, local: &str) -> Vec<String> {
    vec![
        "-a".into(),
        "--exclude=*.gputrace".into(),
        "-e".into(),
        Ssh::COMMAND.rsh(),
        format!("{ssh_host}:{remote_dir}"),
        local.into(),
    ]
}

/// A run's dir on a host: `<state>/runs/<run_name>` (the state dir of the host's record).
pub(crate) fn run_dir_on(rec: &Install, run_name: &str) -> PathBuf {
    rec.state.join("runs").join(run_name)
}

/// The bash script of rank `r` on a host with record `rec`: run dir [`run_dir_on`]`/rank<r>`, the recorded
/// leo-rank and config; its first stdout line is the rank's pid.
pub(crate) fn rank_script(
    cfg: &Config,
    r: usize,
    rec: &Install,
    run_name: &str,
    args: &[String],
    lock_dirs: (&Path, &Path),
    tz: Option<&str>,
) -> String {
    let env: Vec<String> = rank_env(cfg, r, rec.config(), lock_dirs, tz)
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    let args: String = args.iter().map(|a| format!(" {}", sh_quote(a))).collect();
    let dir = run_dir_on(rec, run_name).join(format!("rank{r}"));
    // Either variable selects ring by presence; the no-progress policy is in the mesh backend.
    format!(
        "set -e\n\
         d={dir}\n\
         mkdir -p \"$d\"\n\
         printf '%s\\n' {ibv} > \"$d/ibv_devices.json\"\n\
         cd \"$d\"\n\
         unset JACCL_RING MLX_JACCL_RING\n\
         export {env}\n\
         echo $$\n\
         exec {rank}{args} > \"$d/log\" 2>&1 < /dev/null\n",
        dir = sh_quote(&dir.to_string_lossy()),
        rank = sh_quote(&rec.alias("leo-rank").to_string_lossy()),
        ibv = sh_quote(&ibv_devices_json(cfg.hosts.len(), &cfg.rdma_dev)),
        env = env.join(" \\\n  "),
    )
}

pub(crate) fn valid_label(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

// ---------------------------------------------------------------- time

pub(crate) fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

// ---------------------------------------------------------------- files

pub(crate) fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
}

/// The config this leoctl reads ([`leo_paths::config_file`]: `--config`, `$LEO_CONFIG`, else the XDG default), made
/// absolute against the cwd.
pub(crate) fn config_path() -> Res<PathBuf> {
    let p = leo_paths::Paths::from_env().map_err(|e| fail(1, e.to_string()))?;
    std::path::absolute(p.config_file()).map_err(|e| fail(1, format!("config path: {e}")))
}

/// The latest launch's status, `<state>/launch.json`.
pub(crate) fn launch_json() -> PathBuf {
    leo_paths::launch_status()
}

/// The status file (`<state>/launch.json`, [`launch_json`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Status {
    pub run_dir: String,
    pub label: String,
    pub kind: String,
    pub argv: Vec<String>,
    pub launcher_pid: i32,
    pub host: String,
    pub phase: String,
    pub ranks: Vec<RankStatus>,
    pub forward_pid: Option<i32>,
    pub endpoint: Option<String>,
    pub started_at: String,
    pub updated_at: String,
    pub ended_at: Option<String>,
    pub exit_code: Option<i32>,
    /// The serve's `--throttle` (`none`, the target GPU watts per Mac, or `quiet`); `none` for run.
    #[serde(default = "throttle_none")]
    pub throttle: String,
    /// With `quiet`: the quiet state at launch.
    #[serde(default)]
    pub quiet_state: Option<crate::quiet::QuietSnapshot>,
}

fn throttle_none() -> String {
    leo_obs::throttle_label(None)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct RankStatus {
    pub rank: usize,
    pub host: String,
    pub ssh: String,
    pub local: bool,
    pub pid: Option<i32>,
    pub exit_code: Option<i32>,
    /// `sysctl -n iogpu.disable_wired_collector` on this host at launch (`1`: the collector is off, as wanted);
    /// null when it could not be read.
    #[serde(default)]
    pub iogpu_disable_wired_collector: Option<String>,
}

impl Status {
    pub(crate) fn is_live(&self) -> bool {
        LIVE.contains(&self.phase.as_str())
    }

    /// The effective throttle at launch: `quiet_state`'s with `quiet`, else `throttle` (`none` / the target watts).
    pub(crate) fn throttle_at_launch(&self) -> String {
        match &self.quiet_state {
            Some(q) => q.throttle.clone(),
            None => self.throttle.clone(),
        }
    }

    pub(crate) fn save(&mut self, path: &Path) {
        self.updated_at = utc_iso(unix_now());
        let mut text = serde_json::to_string_pretty(self).expect("status json");
        text.push('\n');
        if let Err(e) = write_atomic(path, text.as_bytes()) {
            tracing::warn!("[launch] cannot write {}: {e}", path.display());
        }
    }

    pub(crate) fn read(path: &Path) -> Option<Status> {
        serde_json::from_str(&fs::read_to_string(path).ok()?).ok()
    }

    /// The ready backend endpoint, not the cooperative supervisor's stable front.
    fn live_serve_port(&self) -> Option<u16> {
        if self.kind != "serve"
            || self.phase != "ready"
            || !pid_alive(self.launcher_pid)
            || self.forward_pid.is_some_and(|pid| !pid_alive(pid))
        {
            return None;
        }
        let port = self
            .endpoint
            .as_deref()?
            .strip_prefix("http://127.0.0.1:")?
            .strip_suffix("/v1")?;
        if !port.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        port.parse().ok()
    }
}

// ---------------------------------------------------------------- processes

pub(crate) fn signal(pid: i32, sig: libc::c_int) {
    if pid > 0 {
        // SAFETY: plain kill(2) of one pid.
        unsafe { libc::kill(pid, sig) };
    }
}

/// `ps -p <pid> -o command=` (empty when gone).
pub(crate) fn command_of(pid: i32) -> String {
    Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "command="])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

// ---------------------------------------------------------------- HTTP probe

/// The current ready launch's prompt-only guard limit, if its backend reports one.
pub(crate) fn live_max_prompt_tokens() -> Option<u32> {
    let path = launch_json();
    let launch = Status::read(&path)?;
    let port = launch.live_serve_port()?;
    let head = http_head(port, "/v1/models").ok()?;
    let mut lines = head.split("\r\n");
    if parse_http_status(lines.next()?) != Some(200) {
        return None;
    }
    let mut values = lines
        .filter_map(|line| line.split_once(':'))
        .filter(|(name, _)| name.eq_ignore_ascii_case("x-leo-max-prompt-tokens"));
    let value = values.next()?.1.trim_matches([' ', '\t']);
    if values.next().is_some() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let limit = value.parse().ok()?;
    // The forward/port can be replaced while the request is in flight. Discard the old reply.
    let current = Status::read(&path)?;
    (current == launch && current.live_serve_port() == Some(port)).then_some(limit)
}

fn parse_http_status(line: &str) -> Option<u16> {
    let mut parts = line.split_whitespace();
    if !matches!(parts.next(), Some("HTTP/1.0" | "HTTP/1.1")) {
        return None;
    }
    parts.next()?.parse().ok()
}

fn http_status(port: u16, path: &str) -> io::Result<u16> {
    let head = http_head(port, path)?;
    parse_http_status(head.lines().next().unwrap_or_default())
        .ok_or_else(|| io::Error::other("bad HTTP status line"))
}

/// The response head of a loopback GET: 1 s connect, 2 s write, at most 2 s and 8 KiB to read headers.
fn http_head(port: u16, path: &str) -> io::Result<String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(1))?;
    s.set_write_timeout(Some(Duration::from_secs(2)))?;
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes())?;
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut head = [0; 8192];
    let mut len = 0;
    while len < head.len() {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        s.set_read_timeout(Some(left))?;
        let n = s.read(&mut head[len..])?;
        if n == 0 {
            break;
        }
        let start = len.saturating_sub(3);
        len += n;
        if let Some(end) = head[start..len].windows(4).position(|w| w == b"\r\n\r\n") {
            return String::from_utf8(head[..start + end].to_vec())
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e));
        }
    }
    Err(io::Error::other(
        "incomplete or oversized HTTP response head",
    ))
}

// ---------------------------------------------------------------- run / serve

#[derive(clap::Args)]
pub struct RunArgs {
    /// Run dir label (default: the first leo-rank arg).
    #[arg(long)]
    label: Option<String>,
    /// JACCL's RDMA devices for this run, `a` or `a,b` (default: leo.toml's `rdma_dev`); several stripe its
    /// collectives; TpAllSum runs one link per device (at most two).
    #[arg(long, value_name = "A[,B]")]
    rdma_dev: Option<Devices>,
    /// leo-rank's arguments.
    #[arg(last = true, required = true)]
    args: Vec<String>,
}

#[derive(clap::Args)]
pub struct ServeArgs {
    /// Run dir label (default: serve).
    #[arg(long)]
    pub(crate) label: Option<String>,
    /// Cooperative mode only: register as a non-preemptible service (`leoctl acquire` waits for it).
    #[arg(long)]
    pub(crate) no_preempt: bool,
    /// Cooperative mode only: seconds in-flight requests get when a timed run preempts the service (default 30).
    #[arg(long, value_name = "S")]
    pub(crate) grace: Option<u64>,
    /// Internal (the cooperative supervisor's child): forward this local port to rank 0's HTTP port.
    #[arg(long, value_name = "P", hide = true)]
    pub(crate) forward_port: Option<u16>,
    /// The power `leo-rank` holds its GPU work to: `none`, a target N in GPU watts per Mac (1..=2000), or `quiet`
    /// (rank 0 follows leo.toml's `[quiet]` and `leoctl quiet`). Default: `quiet` for a cooperative serve, `none`
    /// under `leoctl acquire`.
    #[arg(long, value_name = "none|WATTS|quiet")]
    pub(crate) throttle: Option<Throttle>,
    /// leo-rank's arguments (serving mode: no subcommand).
    #[arg(last = true)]
    pub(crate) args: Vec<String>,
}

/// `leoctl run` under a lease: the lease must verify here and cover every host ([`crate::lease::verify_launch`],
/// exit 75 or 4). Remote ranks run through `lease-exec` with an offer each.
pub fn run(a: RunArgs) -> i32 {
    let label = a.label.unwrap_or_else(|| a.args[0].clone());
    report(
        config_path()
            .and_then(|p| Config::load(&p))
            .and_then(|cfg| crate::lease::verify_launch(&cfg))
            .and_then(|_| launch(false, None, a.rdma_dev, Throttle::None, &label, &a.args)),
    )
}

pub fn stop(service_only: bool) -> i32 {
    if service_only {
        return i32::from(!crate::service::stop_service());
    }
    report(stop_all(true))
}

/// Plain `leoctl stop` under a lease that verifies and covers every host ([`crate::lease::verify_launch`]): as
/// [`stop`], without the cooperative supervisor.
pub fn stop_leased() -> i32 {
    report(
        config_path()
            .and_then(|p| Config::load(&p))
            .and_then(|cfg| crate::lease::verify_launch(&cfg))
            .and_then(|_| stop_all(false)),
    )
}

fn report(r: Res<i32>) -> i32 {
    r.unwrap_or_else(|f| {
        tracing::error!(code = f.code, "[launch] {}", f.msg);
        f.code
    })
}

/// Checks 1.7 steps 2-5 (the en4 check ran in [`Cluster::installed`]); returns every host's record for the run
/// dir's `install.txt`.
fn preflight(cl: &Cluster) -> Res<String> {
    let avail = leo_shm::holder::available_bytes();
    if avail < MIN_AVAILABLE {
        return Err(fail(
            EXIT_REFUSED,
            format!(
                "only {:.1} GB available on {}; a launch needs >= {} GB",
                avail as f64 / 1e9,
                cl.cfg.hosts[cl.local].name,
                MIN_AVAILABLE / 1_000_000_000
            ),
        ));
    }
    if let Some(st) = Status::read(&launch_json())
        && st.is_live()
        && pid_alive(st.launcher_pid)
    {
        return Err(fail(
            EXIT_REFUSED,
            format!(
                "a launch is active (launcher pid {}, {}); `leoctl stop` it first",
                st.launcher_pid, st.run_dir
            ),
        ));
    }
    let strays = cl.strays()?;
    if !strays.is_empty() {
        return Err(fail(
            EXIT_REFUSED,
            format!(
                "rank processes already running: {}; run `leoctl stop`",
                cl.describe(&strays)
            ),
        ));
    }
    install::check(cl)?;
    let records = cl
        .cfg
        .hosts
        .iter()
        .zip(&cl.installs)
        .map(|(h, i)| format!("--- {} ({})\n{}", h.name, i.at.display(), i.rec.render()))
        .collect();
    Ok(records)
}

/// What reaches the launcher's main thread.
enum Ev {
    Pid(usize, i32),
    Exit(usize, i32),
    Signal(i32),
    Ready,
    ProbeGaveUp,
    ForwardExit(i32),
}

/// The launch's exit code: the first cause of the stop wins.
#[derive(Debug, Default)]
pub(crate) struct Outcome {
    cause: Option<i32>,
}

impl Outcome {
    pub(crate) fn fail(&mut self, code: i32) {
        self.cause.get_or_insert(code);
    }

    pub(crate) fn signal(&mut self, sig: i32) {
        self.fail(128 + sig);
    }

    pub(crate) fn code(&self) -> i32 {
        self.cause.unwrap_or(0)
    }
}

struct Launch<'a> {
    cl: &'a Cluster,
    status: Status,
    status_path: PathBuf,
    tx: Sender<Ev>,
    rx: Receiver<Ev>,
    /// The local process of each rank (the bash/rank itself, or the ssh client) until it is reaped.
    children: Vec<Option<i32>>,
    forward: Option<i32>,
    stop_probe: Arc<AtomicBool>,
    out: Outcome,
    /// The stop signalled something (phase `stopped` rather than `exited`).
    signalled: bool,
    /// serve: SIGUSR1 drains rank 0 instead of stopping.
    serve: bool,
    /// serve: the local port of the forward (and the probe): `--forward-port`, else rank 0's HTTP port.
    local_port: u16,
    /// serve: the `ready` event's mode, `exclusive`, or `cooperative` for the supervisor's child.
    mode: &'static str,
    rows: LaunchRows,
    /// Each remote rank's ssh standard input, kept open for the launch (its end stops the rank).
    stdins: Vec<Option<std::process::ChildStdin>>,
}

/// `forward_port` (serve only): the cooperative supervisor's child, which forwards that local port, and stops
/// on stdin EOF. `rdma_dev` (run only): replaces leo.toml's devices for this launch. `throttle`: serve passes it
/// to leo-rank as `--throttle`; run passes nothing (`none`).
pub(crate) fn launch(
    serve: bool,
    forward_port: Option<u16>,
    rdma_dev: Option<Devices>,
    throttle: Throttle,
    label: &str,
    args: &[String],
) -> Res<i32> {
    if !valid_label(label) {
        return Err(fail(
            1,
            format!("label {label:?}: use [A-Za-z0-9._-]+ (--label)"),
        ));
    }
    let t0 = Instant::now();
    let kind = match (serve, forward_port) {
        (false, _) => "run",
        (true, None) => "serve",
        (true, Some(_)) => "cooperative",
    };
    let decode = obs::decode_arg(args);
    let span = tracing::info_span!(
        "launch",
        kind,
        label,
        decode = %decode,
        run = tracing::field::Empty,
        throttle = tracing::field::Empty
    );
    let _entered = span.enter();
    let mut cl = Cluster::installed()?;
    if let Some(d) = rdma_dev {
        cl.cfg.rdma_dev = d;
    }
    if forward_port.is_some() && cl.is_local(0) {
        return Err(fail(
            1,
            "--forward-port needs a remote rank 0 (the cooperative serve forwards to it)",
        ));
    }
    let install = preflight(&cl)?;
    let (collector, warnings) = wired_collector(&cl.cfg.hosts, |i| read_wired_collector(&cl, i));
    for w in &warnings {
        tracing::warn!("[launch] {w}");
    }
    let (quiet_state, throttle_now) = crate::quiet::at_launch(&cl, throttle)?;
    span.record("throttle", throttle_now.as_str());
    let mut rank_args = args.to_vec();
    if serve {
        rank_args.extend(["--throttle".into(), throttle.to_string()]);
    }
    let tz = crate::quiet::local_tz();
    // A cwd that cannot be read only matters to a relative hf_snapshot, which rank 0 then refuses.
    let (lock_home, lock_cwd) = (home(), std::env::current_dir().unwrap_or_default());
    let (tx, rx) = mpsc::channel();
    let signals = tx.clone();
    signals_to_thread(
        "leoctl-signals",
        &[libc::SIGINT, libc::SIGTERM, libc::SIGHUP, libc::SIGUSR1],
        move |sig| signals.send(Ev::Signal(sig)).is_ok(),
    )
    .map_err(|e| fail(1, format!("signal pipe: {e}")))?;
    if forward_port.is_some() {
        // the supervisor holds our stdin's write end: EOF means it is gone, so stop like on SIGTERM
        let tx = tx.clone();
        thread::spawn(move || {
            let _ = io::copy(&mut io::stdin().lock(), &mut io::sink());
            let _ = tx.send(Ev::Signal(libc::SIGTERM));
        });
    }

    let started = unix_now();
    let run_name = format!("{}-{label}", utc_stamp(started));
    span.record("run", run_name.as_str());
    leo_obs::set_context(&run_name, &decode);
    let run_dir = run_dir_on(&cl.installs[cl.local].rec, &run_name);
    let scripts: Vec<String> = (0..cl.n())
        .map(|r| {
            let rec = &cl.installs[r].rec;
            rank_script(
                &cl.cfg,
                r,
                rec,
                &run_name,
                &rank_args,
                (&lock_home, &lock_cwd),
                tz.as_deref(),
            )
        })
        .collect();
    write_run_files(&cl, &run_dir, &scripts, &install)
        .map_err(|e| fail(1, format!("{}: {e}", run_dir.display())))?;

    let status = Status {
        run_dir: run_dir.display().to_string(),
        label: label.into(),
        kind: if serve { "serve" } else { "run" }.into(),
        argv: rank_args.clone(),
        launcher_pid: std::process::id() as i32,
        host: cl.cfg.hosts[cl.local].name.clone(),
        phase: "starting".into(),
        ranks: cl
            .cfg
            .hosts
            .iter()
            .enumerate()
            .map(|(i, h)| RankStatus {
                rank: i,
                host: h.name.clone(),
                ssh: h.ssh.clone(),
                local: cl.is_local(i),
                pid: None,
                exit_code: None,
                iogpu_disable_wired_collector: collector[i].clone(),
            })
            .collect(),
        forward_pid: None,
        endpoint: None,
        started_at: utc_iso(started),
        updated_at: String::new(),
        ended_at: None,
        exit_code: None,
        throttle: throttle.to_string(),
        quiet_state,
    };
    let mut l = Launch {
        cl: &cl,
        status,
        status_path: launch_json(),
        tx,
        rx,
        children: vec![None; cl.n()],
        forward: None,
        stop_probe: Arc::new(AtomicBool::new(false)),
        out: Outcome::default(),
        signalled: false,
        serve,
        local_port: forward_port.unwrap_or(cl.cfg.ports.http),
        mode: if forward_port.is_some() {
            "cooperative"
        } else {
            "exclusive"
        },
        stdins: (0..cl.n()).map(|_| None).collect(),
        rows: LaunchRows {
            run: run_name.clone(),
            kind,
            label: label.into(),
            decode,
            t0: Some(t0),
            throttle: throttle_now,
        },
    };
    l.save();
    l.rows.push("launch", None);
    // scripts take the run dir from the `started` event
    tracing::info!("[launch] {}", run_dir.display());
    out::event(
        "started",
        json!({
            "run_dir": l.status.run_dir,
            "label": label,
            "kind": l.status.kind,
            "throttle": l.status.throttle,
            "quiet_state": l.status.quiet_state,
        }),
    );
    l.start(serve, &scripts);
    l.supervise();
    let verified = l.stop();

    for (r, h) in cl.cfg.hosts.iter().enumerate() {
        if cl.is_local(r) {
            continue;
        }
        let ok = Command::new("rsync")
            .args(rank_dir_rsync_args(
                &h.ssh,
                &format!(
                    "{}/rank{r}",
                    run_dir_on(&cl.installs[r].rec, &run_name).display()
                ),
                &format!("{}/", run_dir.display()),
            ))
            .stdin(Stdio::null())
            // leoctl's stdout carries only `--json` events
            .stdout(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            tracing::error!("[launch] rsync of rank {r}'s dir from {} failed", h.name);
            l.out.fail(1);
        }
    }
    let code = if verified { l.out.code() } else { 1 };
    l.status.phase = if !verified {
        "stop_unverified"
    } else if l.signalled {
        "stopped"
    } else {
        "exited"
    }
    .into();
    l.status.exit_code = Some(code);
    l.status.ended_at = Some(utc_iso(unix_now()));
    l.save();
    if let Err(e) = fs::copy(&l.status_path, run_dir.join("status.json")) {
        tracing::warn!("[launch] status.json: {e}");
    }
    l.rows.push("exit", Some(code));
    let elapsed = t0.elapsed().as_secs_f64();
    tracing::info!(
        "[launch] exit {code} after {elapsed:.0} s: {}",
        run_dir.display()
    );
    let ranks: Vec<serde_json::Value> = (l.status.ranks.iter())
        .map(
            |r| json!({"rank": r.rank, "host": r.host, "local": r.local, "exit_code": r.exit_code}),
        )
        .collect();
    out::event(
        "exited",
        json!({
            "run_dir": l.status.run_dir,
            "label": label,
            "kind": l.status.kind,
            "exit_code": code,
            "phase": l.status.phase,
            "elapsed_s": elapsed,
            "ranks": ranks,
        }),
    );
    Ok(code)
}

fn write_run_files(cl: &Cluster, dir: &Path, scripts: &[String], install: &str) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let argv: Vec<String> = std::env::args().map(|a| sh_quote(&a)).collect();
    let cwd = std::env::current_dir().unwrap_or_default();
    let mut text = format!("argv: {}\ncwd: {}\n", argv.join(" "), cwd.display());
    for (r, h) in cl.cfg.hosts.iter().enumerate() {
        let how = if cl.is_local(r) {
            "/bin/bash -c <script>".to_string()
        } else {
            let mut a = ssh_argv(&h.ssh, true, &cl.reverse_ports(), "");
            a.pop();
            format!("{} /bin/bash -c <script>", a.join(" "))
        };
        text += &format!("--- rank {r} on {} ({how}):\n{}", h.name, scripts[r]);
    }
    fs::write(dir.join("command.txt"), text)?;
    fs::write(dir.join("install.txt"), install)
}

impl Launch<'_> {
    fn save(&mut self) {
        self.status.save(&self.status_path);
    }

    fn all_done(&self) -> bool {
        self.status.ranks.iter().all(|r| r.exit_code.is_some())
    }

    /// Spawns every rank (and serve's forward and probe); a spawn failure is a cause to stop.
    fn start(&mut self, serve: bool, scripts: &[String]) {
        for (r, script) in scripts.iter().enumerate() {
            if let Err(e) = self.spawn_rank(r, script) {
                tracing::error!(rank = r, "[launch] cannot start rank {r}: {e}");
                self.out.fail(1);
                return;
            }
        }
        if serve {
            let port = self.local_port;
            if !self.cl.is_local(0)
                && let Err(e) = self.spawn_forward(port)
            {
                tracing::error!("[launch] cannot start the forward: {e}");
                self.out.fail(1);
                return;
            }
            let (stop, tx) = (self.stop_probe.clone(), self.tx.clone());
            thread::spawn(move || probe(port, &stop, &tx));
        }
        self.status.phase = "running".into();
        self.save();
    }

    fn spawn_rank(&mut self, r: usize, script: &str) -> io::Result<()> {
        if !self.cl.is_local(r) {
            return self.spawn_leased_rank(r, script);
        }
        let child = Command::new("/bin/bash")
            .arg("-c")
            .arg(script)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()?;
        self.watch_rank(r, child);
        Ok(())
    }

    /// A remote rank under a lease: an offer of its host's part from the acquire that granted the lease (a refusal
    /// is the transition code), then `lease-exec` over ssh ([`lease_exec_argv`]) with the capability on its standard
    /// input, which stays open for the launch.
    fn spawn_leased_rank(&mut self, r: usize, script: &str) -> io::Result<()> {
        let cap = match crate::lease::request_offer(r as u32, OFFER_CLAIM) {
            Ok(c) => c,
            Err(f) => {
                self.out.fail(f.code);
                return Err(io::Error::other(f.msg));
            }
        };
        let leo = &self.cl.installs[r].rec.file(leo_paths::install::LEO).path;
        let argv = lease_exec_argv(
            &self.cl.cfg.hosts[r].ssh,
            &self.cl.reverse_ports(),
            leo,
            r,
            script,
        );
        let mut child = Command::new(&argv[0])
            .args(&argv[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut stdin = child.stdin.take().expect("piped stdin");
        let written = stdin.write_all(cap.to_line().as_bytes());
        self.stdins[r] = Some(stdin);
        self.watch_rank(r, child);
        written
    }

    /// Records rank `r`'s local process and reads its output: the first line is the rank's pid, then its exit.
    fn watch_rank(&mut self, r: usize, mut child: std::process::Child) {
        self.children[r] = Some(child.id() as i32);
        let stdout = child.stdout.take().expect("piped stdout");
        let tx = self.tx.clone();
        thread::spawn(move || {
            let mut first = true;
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let t = line.trim();
                if std::mem::take(&mut first)
                    && let Ok(pid) = t.parse::<i32>()
                {
                    let _ = tx.send(Ev::Pid(r, pid));
                    continue;
                }
                if !t.is_empty() {
                    tracing::info!(rank = r, "[rank {r}] {t}");
                }
            }
            let code = child.wait().map_or(1, status_code);
            let _ = tx.send(Ev::Exit(r, code));
        });
    }

    fn spawn_forward(&mut self, port: u16) -> io::Result<()> {
        let argv = forward_argv(&self.cl.cfg.hosts[0].ssh, port, self.cl.cfg.ports.http);
        let mut child = Command::new(&argv[0])
            .args(&argv[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .spawn()?;
        let pid = child.id() as i32;
        self.forward = Some(pid);
        self.status.forward_pid = Some(pid);
        let tx = self.tx.clone();
        thread::spawn(move || {
            let code = child.wait().map_or(1, status_code);
            let _ = tx.send(Ev::ForwardExit(code));
        });
        Ok(())
    }

    /// Records an event; before the stop, a failure, a signal or a gone forward is a cause to stop. SIGUSR1 to a
    /// serve with a live rank 0 is not: it drains (`kill -USR1` to rank 0, phase `draining`), and the launch runs
    /// on until the ranks end.
    fn handle(&mut self, ev: Ev, stopping: bool) {
        match ev {
            Ev::Pid(r, pid) => self.status.ranks[r].pid = Some(pid),
            Ev::Exit(r, code) => {
                self.status.ranks[r].exit_code = Some(code);
                self.children[r] = None;
                if !stopping {
                    let why = if code == EXIT_JACCL_FAILED {
                        " (JACCL failure)"
                    } else {
                        ""
                    };
                    tracing::info!(rank = r, code, "[launch] rank {r} exited {code}{why}");
                    if code != 0 {
                        self.out.fail(code);
                    }
                }
            }
            Ev::Signal(libc::SIGUSR1) if self.serve && !stopping => {
                let r0 = &self.status.ranks[0];
                match (r0.pid, r0.exit_code) {
                    (Some(pid), None) => {
                        let _drain = tracing::info_span!("drain", pid).entered();
                        tracing::info!("[launch] SIGUSR1: draining rank 0 (pid {pid})");
                        self.status.phase = "draining".into();
                        self.save();
                        self.rows.push("drain", None);
                        self.cl.kill_ranks(0, &[pid], "USR1");
                    }
                    _ => {
                        tracing::info!("[launch] SIGUSR1 before rank 0 runs: stopping");
                        self.out.signal(libc::SIGUSR1);
                    }
                }
            }
            Ev::Signal(sig) => {
                tracing::info!(sig, "[launch] signal {sig}");
                if !stopping {
                    self.out.signal(sig);
                }
            }
            Ev::Ready => {
                if stopping || self.status.phase == "draining" {
                    return;
                }
                let url = format!("http://127.0.0.1:{}/v1", self.local_port);
                self.status.phase = "ready".into();
                self.status.endpoint = Some(url.clone());
                self.save();
                // the cooperative supervisor's child: its forward port is internal, the supervisor says ready
                if self.mode == "exclusive" {
                    tracing::info!(url = %url, "ready {url}");
                } else {
                    tracing::info!(url = %url, "[launch] ready {url}");
                }
                out::event(
                    "ready",
                    json!({
                        "url": url,
                        "mode": self.mode,
                        "decode": obs::decode_or_default(&self.status.argv),
                        "run_dir": self.status.run_dir,
                        "label": self.status.label,
                        "throttle": self.status.throttle,
                    }),
                );
                self.rows.push("ready", None);
                return;
            }
            Ev::ProbeGaveUp => {
                if !stopping {
                    tracing::error!(
                        "[launch] GET /v1/models did not answer 200 within {}s",
                        READY_LIMIT.as_secs()
                    );
                    self.out.fail(1);
                }
            }
            Ev::ForwardExit(code) => {
                self.forward = None;
                self.status.forward_pid = None;
                if !stopping {
                    tracing::warn!(code, "[launch] the serve forward exited {code}");
                    self.out.fail(1);
                }
            }
        }
        self.save();
    }

    /// Blocks on events until every rank has ended or a cause to stop came.
    fn supervise(&mut self) {
        let mut grace: Option<Instant> = None;
        while self.out.cause.is_none() && !self.all_done() {
            let ev = match grace {
                None => self.rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
                Some(d) => self
                    .rx
                    .recv_timeout(d.saturating_duration_since(Instant::now())),
            };
            match ev {
                Ok(ev) => {
                    let clean_exit = matches!(ev, Ev::Exit(_, 0));
                    self.handle(ev, false);
                    if clean_exit && grace.is_none() && !self.all_done() {
                        grace = Some(Instant::now() + CLEAN_GRACE);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    tracing::warn!(
                        "[launch] a rank exited 0 and the others still run {}s later",
                        CLEAN_GRACE.as_secs()
                    );
                    self.out.fail(1);
                }
                // unreachable: self.tx keeps the channel open
                Err(RecvTimeoutError::Disconnected) => self.out.fail(1),
            }
        }
    }

    /// Signals every live rank: verified by command line, the remote ones over ssh. A rank whose pid is not
    /// known yet, and every rank on SIGKILL, also has its local process (the ssh client) signalled.
    fn signal_live(&mut self, sig: &str, signum: libc::c_int) {
        for r in 0..self.status.ranks.len() {
            if self.status.ranks[r].exit_code.is_some() {
                continue;
            }
            self.signalled = true;
            let pid = self.status.ranks[r].pid;
            if let Some(pid) = pid {
                self.cl.kill_ranks(r, &[pid], sig);
            }
            if (pid.is_none() || signum == libc::SIGKILL)
                && let Some(c) = self.children[r]
            {
                signal(c, signum);
            }
        }
        if let Some(f) = self.forward {
            signal(f, signum);
        }
    }

    /// Waits up to `limit` for every rank and the forward to end.
    fn wait_ended(&mut self, limit: Duration) {
        let deadline = Instant::now() + limit;
        while !(self.all_done() && self.forward.is_none()) {
            match self
                .rx
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            {
                Ok(ev) => self.handle(ev, true),
                Err(_) => break,
            }
        }
    }

    /// TERM, 5 s, KILL, then verifies no rank process is left on any host (also after a clean end).
    fn stop(&mut self) -> bool {
        let _stop = tracing::info_span!("stop").entered();
        self.stop_probe.store(true, Ordering::SeqCst);
        if !(self.all_done() && self.forward.is_none()) {
            tracing::info!("[launch] stopping");
            self.rows.push("stop", None);
            self.status.phase = "stopping".into();
            self.save();
            self.signal_live("TERM", libc::SIGTERM);
            self.wait_ended(STOP_WAIT);
            if !(self.all_done() && self.forward.is_none()) {
                tracing::warn!(
                    "[launch] still running {}s after SIGTERM: SIGKILL",
                    STOP_WAIT.as_secs()
                );
                self.signal_live("KILL", libc::SIGKILL);
                self.wait_ended(STOP_WAIT);
            }
        }
        match self.cl.strays() {
            Ok(s) if s.is_empty() => true,
            Ok(s) => {
                tracing::error!(
                    "[launch] rank processes left: {}; run `leoctl stop`",
                    self.cl.describe(&s)
                );
                false
            }
            Err(e) => {
                tracing::error!(
                    "[launch] cannot verify the stop: {}; run `leoctl stop`",
                    e.msg
                );
                false
            }
        }
    }
}

/// serve's readiness probe: `GET /v1/models` every second until 200, the stop, or [`READY_LIMIT`].
fn probe(port: u16, stop: &AtomicBool, tx: &Sender<Ev>) {
    let deadline = Instant::now() + READY_LIMIT;
    while Instant::now() < deadline {
        if stop.load(Ordering::SeqCst) {
            return;
        }
        if http_status(port, "/v1/models").is_ok_and(|c| c == 200) {
            let _ = tx.send(Ev::Ready);
            return;
        }
        thread::sleep(Duration::from_secs(1));
    }
    let _ = tx.send(Ev::ProbeGaveUp);
}

// ---------------------------------------------------------------- stop

/// Polls `strays` every 500 ms for up to `limit` until none is left; returns the last answer.
pub(crate) fn wait_strays(cl: &Cluster, limit: Duration) -> Res<Vec<(usize, String)>> {
    let deadline = Instant::now() + limit;
    loop {
        let s = cl.strays()?;
        if s.is_empty() || Instant::now() >= deadline {
            return Ok(s);
        }
        thread::sleep(Duration::from_millis(500));
    }
}

/// Plain `leoctl stop`: without an epoch, stop the supervisor first. Then stop
/// the launcher, the recorded ranks and every stray, and verify.
fn stop_all(supervisor: bool) -> Res<i32> {
    let _stop = tracing::info_span!("stop").entered();
    if supervisor {
        crate::service::stop_service();
    }
    let cl = Cluster::installed()?;
    let path = launch_json();
    if let Some(st) = Status::read(&path)
        && st.is_live()
        && pid_alive(st.launcher_pid)
        && crate::service::is_leoctl(&command_of(st.launcher_pid))
        // The supervisor is never a rank launcher, even if a stale launch file names its pid.
        && !crate::service::ServiceStatus::read(&crate::service::service_json())
            .is_some_and(|svc| svc.supervisor_pid == st.launcher_pid)
    {
        let pid = st.launcher_pid;
        tracing::info!(pid, "[stop] SIGTERM to the launcher (pid {pid})");
        signal(pid, libc::SIGTERM);
        let deadline = Instant::now() + Duration::from_secs(30);
        while pid_alive(pid) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(200));
        }
        if pid_alive(pid) {
            tracing::warn!(pid, "[stop] the launcher is still running after 30s");
        }
    }
    let st = Status::read(&path);
    let mut targets = vec![Vec::new(); cl.n()];
    if let Some(st) = &st {
        for r in &st.ranks {
            if let (None, Some(pid)) = (r.exit_code, r.pid)
                && r.rank < cl.n()
            {
                targets[r.rank].push(pid);
            }
        }
        if let Some(f) = st.forward_pid
            && pid_alive(f)
            && command_of(f).starts_with("ssh")
        {
            signal(f, libc::SIGTERM);
        }
    }
    let first = cl.strays()?;
    for (i, pids) in stray_pids(cl.n(), &first).into_iter().enumerate() {
        targets[i].extend(pids);
    }
    for (i, pids) in targets.iter().enumerate() {
        cl.kill_ranks(i, pids, "TERM");
    }
    let mut left = wait_strays(&cl, STOP_WAIT)?;
    if !left.is_empty() {
        for (i, pids) in stray_pids(cl.n(), &left).into_iter().enumerate() {
            cl.kill_ranks(i, &pids, "KILL");
        }
        left = wait_strays(&cl, Duration::from_secs(2))?;
    }
    let verified = left.is_empty();
    if let Some(mut st) = st
        && (st.is_live() || !verified)
    {
        st.phase = if verified {
            "stopped"
        } else {
            "stop_unverified"
        }
        .into();
        st.ended_at.get_or_insert_with(|| utc_iso(unix_now()));
        st.save(&path);
    }
    let names: Vec<&str> = cl.cfg.hosts.iter().map(|h| h.name.as_str()).collect();
    out::event(
        "stopped",
        json!({"verified": verified, "hosts": names, "left": left_by_host(&cl.cfg.hosts, &left)}),
    );
    if verified {
        tracing::info!("no rank process on {}", names.join(", "));
        Ok(0)
    } else {
        tracing::error!("[stop] rank processes left: {}", cl.describe(&left));
        Ok(1)
    }
}

/// The `stopped` event's `left`: `{host, processes}` (`<pid> <command>` lines) for each host with ranks left.
fn left_by_host(hosts: &[Host], left: &[(usize, String)]) -> Vec<serde_json::Value> {
    (0..hosts.len())
        .filter_map(|i| {
            let p: Vec<&str> = left
                .iter()
                .filter(|(h, _)| *h == i)
                .map(|(_, l)| l.as_str())
                .collect();
            (!p.is_empty()).then(|| json!({"host": hosts[i].name, "processes": p}))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const REPO_TOML: &str = include_str!("../../../leo.example.toml");

    #[test]
    fn undeclared_top_level_keys_are_ignored() {
        let toml = format!(
            r#"dfly2_snapshot = "~/hub/s"
dfly2_dir = "~/models/other"
dfly2_prefilter = "~/models/filter"
dfly2_prefilter_k = 64
{REPO_TOML}"#
        );
        Config::parse(&toml).unwrap();
    }

    #[test]
    fn left_groups_processes_by_host() {
        let c = cfg();
        assert!(left_by_host(&c.hosts, &[]).is_empty());
        let left = [(1, "7 leo-rank a".to_string()), (1, "8 leo-rank b".into())];
        assert_eq!(
            serde_json::Value::from(left_by_host(&c.hosts, &left)),
            json!([{"host": "host-b", "processes": ["7 leo-rank a", "8 leo-rank b"]}])
        );
    }

    fn cfg() -> Config {
        Config::parse(REPO_TOML).unwrap()
    }

    #[test]
    fn repo_config_parses() {
        let c = cfg();
        assert_eq!(c.hosts.len(), 2);
        assert_eq!(c.hosts[0].addr, "10.0.0.1");
        assert_eq!(c.hosts[0].ssh, "host-a");
        assert_eq!(c.hosts[1].addr, "10.0.0.2");
        assert_eq!(c.ports.jaccl, 18082);
        assert_eq!(
            c.rdma_dev,
            Devices(vec!["rdma_en4".into(), "rdma_en3".into()])
        );
        assert_eq!(c.coordinator(), "10.0.0.1:18082");
        assert_eq!(c.local_host(|a| a == "10.0.0.2").unwrap(), 1);
        assert_eq!(c.local_host(|_| false).unwrap_err().code, EXIT_EN4);
        assert_eq!(c.local_host(|_| true).unwrap_err().code, 1);
        // [observability]: a remote rank's ssh forwards the traces and rows ports; none without the section
        let cl = Cluster::new_at(c, 1);
        assert_eq!(cl.reverse_ports(), [14318, 8123]);
        let mut bare = REPO_TOML.to_string();
        bare.truncate(bare.find("[observability]").unwrap());
        let cl = Cluster::new_at(Config::parse(&bare).unwrap(), 1);
        assert!(cl.reverse_ports().is_empty());
    }

    #[test]
    fn lock_host_is_required_and_names_a_host() {
        let c = cfg();
        assert_eq!(c.lock_host, "host-b");
        assert_eq!(c.lock_index(), 1);
        let missing = REPO_TOML.replace("lock_host = \"host-b\"\n", "");
        assert_ne!(missing, REPO_TOML);
        let e = Config::parse(&missing).unwrap_err();
        assert!(
            e.starts_with(
                "lock_host is missing: set the top-level key lock_host to the [[hosts]] name"
            ),
            "{e}"
        );
        let unknown = REPO_TOML.replace("lock_host = \"host-b\"", "lock_host = \"host-c\"");
        let e = Config::parse(&unknown).unwrap_err();
        assert!(
            e.starts_with("lock_host \"host-c\" is not a [[hosts]] name (host-a, host-b): set the top-level key"),
            "{e}"
        );
    }

    #[test]
    fn on_the_lock_host_when_this_mac_owns_its_addr() {
        let c = cfg();
        // host-b (10.0.0.2) is the lock host
        check_lock_host(&c, "x runs", |a| a == "10.0.0.2", "me").unwrap();
        let e = check_lock_host(&c, "the lock commands run", |a| a == "10.0.0.1", "me.local")
            .unwrap_err();
        assert_eq!(e.code, 1);
        assert_eq!(
            e.msg,
            "the lock commands run on the lock host host-b (10.0.0.2) only: leo.toml lock_host (this host: me.local)"
        );
        assert!(check_lock_host(&c, "x runs", |_| false, "me").is_err());
    }

    #[test]
    fn bad_configs_are_refused() {
        let dup = REPO_TOML.replace("rank = 1", "rank = 0");
        assert!(Config::parse(&dup).unwrap_err().contains("ranks"));
        let gap = REPO_TOML.replace("rank = 1", "rank = 2");
        assert!(Config::parse(&gap).unwrap_err().contains("ranks"));
        let bad_addr = REPO_TOML.replace("10.0.0.1", "host-a.local");
        assert!(Config::parse(&bad_addr).is_err());
        let none = "rdma_dev = \"x\"\nhosts = []\n[ports]\nhttp = 1\njaccl = 2\n";
        assert!(Config::parse(none).is_err());
        // hosts are sorted by rank
        let swapped = "rdma_dev = \"d\"\nlock_host = \"b\"\n\
            [[hosts]]\nname = \"b\"\nrank = 1\naddr = \"10.0.0.2\"\nssh = \"b\"\n\
            [[hosts]]\nname = \"a\"\nrank = 0\naddr = \"10.0.0.1\"\nssh = \"a\"\n\
            [ports]\nhttp = 1\njaccl = 2\n";
        let c = Config::parse(swapped).unwrap();
        assert_eq!(c.hosts[0].name, "a");
        assert_eq!(c.lock_index(), 1);
        let two = REPO_TOML.replace("\"rdma_en4,rdma_en3\"", "\"d0,d1\"");
        assert_eq!(
            Config::parse(&two).unwrap().rdma_dev,
            Devices(vec!["d0".into(), "d1".into()])
        );
        for bad in ["", "a,", ",a", "a,,b", "a,a"] {
            let t = REPO_TOML.replace("\"rdma_en4,rdma_en3\"", &format!("{bad:?}"));
            assert!(
                Config::parse(&t).unwrap_err().contains("rdma_dev"),
                "{bad:?}"
            );
            assert!(bad.parse::<Devices>().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn ibv_devices() {
        let devs = |s: &str| s.parse::<Devices>().unwrap();
        assert_eq!(
            ibv_devices_json(2, &devs("rdma_en4")),
            r#"[[null,"rdma_en4"],["rdma_en4",null]]"#
        );
        assert_eq!(
            ibv_devices_json(2, &devs("rdma_en4,rdma_en3")),
            r#"[[null,["rdma_en4","rdma_en3"]],[["rdma_en4","rdma_en3"],null]]"#
        );
        let v: Vec<Vec<Option<String>>> =
            serde_json::from_str(&ibv_devices_json(3, &devs("d"))).unwrap();
        assert_eq!(v.len(), 3);
        for (i, row) in v.iter().enumerate() {
            assert_eq!(row.len(), 3);
            for (j, x) in row.iter().enumerate() {
                assert_eq!(x.is_none(), i == j);
            }
        }
    }

    #[test]
    fn pass_timestamps_are_forwarded_only_exactly_and_with_the_timeline() {
        let s = |x: &str| Some(std::ffi::OsString::from(x));
        assert_eq!(timeline_env(None, None, s("1")), vec![], "no timeline");
        assert_eq!(timeline_env(s("0"), None, s("1")), vec![], "no timeline");
        assert_eq!(
            timeline_env(s("1"), s("9000000"), s("1")),
            vec![
                ("LEO_TIMELINE", "1".to_string()),
                ("LEO_TIMELINE_MAX_EVENTS", "9000000".to_string()),
                ("LEO_TIMELINE_PASSES", "1".to_string())
            ]
        );
        for off in ["0", "", "true", "01", "1 ", "1; rm"] {
            assert_eq!(
                timeline_env(s("1"), None, s(off)),
                vec![("LEO_TIMELINE", "1".to_string())],
                "{off:?}"
            );
        }
    }

    #[test]
    fn the_timeline_cap_is_forwarded_only_with_the_timeline() {
        let s = |x: &str| Some(std::ffi::OsString::from(x));
        assert_eq!(timeline_env(None, s("9000000"), None), vec![]);
        assert_eq!(timeline_env(s("0"), s("9000000"), None), vec![]);
        assert_eq!(
            timeline_env(s("1"), None, None),
            vec![("LEO_TIMELINE", "1".to_string())]
        );
        assert_eq!(
            timeline_env(s("1"), s("9000000"), None),
            vec![
                ("LEO_TIMELINE", "1".to_string()),
                ("LEO_TIMELINE_MAX_EVENTS", "9000000".to_string())
            ]
        );
        assert_eq!(
            timeline_env(s("1"), s("9e6; rm"), None),
            vec![("LEO_TIMELINE", "1".to_string())],
            "not a number: not forwarded"
        );
    }

    #[test]
    fn signpost_opt_in_is_exact() {
        assert_eq!(
            signpost_env(Some("1".into())),
            Some(("LEO_SIGNPOST", "1".into()))
        );
        assert_eq!(signpost_env(None), None);
        for off in ["0", "", "true", "01", "1 ", "1; exit"] {
            assert_eq!(signpost_env(Some(off.into())), None, "{off:?}");
        }
    }

    #[test]
    fn collected_rank_dirs_never_carry_gpu_traces() {
        let a = rank_dir_rsync_args("h", "/s/runs/x/rank1", "/l/x/");
        assert!(a.contains(&"--exclude=*.gputrace".to_string()));
        let e = a.iter().position(|w| w == "-e").unwrap();
        assert_eq!(
            a[e + 1],
            "ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10"
        );
        assert_eq!(&a[a.len() - 2..], ["h:/s/runs/x/rank1", "/l/x/"]);
    }

    #[test]
    fn rank_env_is_exact() {
        let c = cfg();
        let want = |r: &str| {
            vec![
                ("MLX_RANK", r.to_string()),
                ("MLX_JACCL_COORDINATOR", "10.0.0.1:18082".to_string()),
                ("MLX_IBV_DEVICES", "\"$d/ibv_devices.json\"".to_string()),
                ("MLX_METAL_FAST_SYNCH", "1".to_string()),
                ("MLX_MAX_OPS_PER_BUFFER", "32".to_string()),
                ("MLX_MAX_MB_PER_BUFFER", "512".to_string()),
                ("LEO_RUN_DIR", "\"$d\"".to_string()),
                ("LEO_CONFIG", "'/h c/leo.toml'".to_string()),
                ("LEO_LOCK_HOST_HOME", "'/Users/b'".to_string()),
                ("LEO_LOCK_HOST_CWD", "'/Users/b/w d'".to_string()),
            ]
        };
        let conf = Path::new("/h c/leo.toml");
        let dirs = (Path::new("/Users/b"), Path::new("/Users/b/w d"));
        assert_eq!(rank_env(&c, 0, conf, dirs, None), want("0"));
        assert_eq!(rank_env(&c, 1, conf, dirs, None), want("1"));
        // the launcher's zone, last, as a shell word
        let mut tz = want("1");
        tz.push(("TZ", "'Etc/GMT-3'".to_string()));
        assert_eq!(rank_env(&c, 1, conf, dirs, Some("Etc/GMT-3")), tz);
    }

    #[test]
    fn rank_script_runs_the_recorded_binary() {
        let rec = install::test_record("/u", '0');
        let s = rank_script(
            &cfg(),
            1,
            &rec,
            "X-hello",
            &["hello".into(), "a b".into()],
            (Path::new("/u"), Path::new("/u/w")),
            Some("Etc/GMT-3"),
        );
        assert!(s.contains("unset JACCL_RING MLX_JACCL_RING\n"), "{s}");
        assert!(s.contains("  TZ='Etc/GMT-3'\n"), "{s}");
        assert!(s.contains("  LEO_LOCK_HOST_HOME='/u' \\\n"), "{s}");
        assert!(s.contains("  LEO_LOCK_HOST_CWD='/u/w' \\\n"), "{s}");
        assert!(
            s.contains("d='/u/.local/state/leo/runs/X-hello/rank1'\n"),
            "{s}"
        );
        assert!(s.contains("  LEO_CONFIG='/u/.config/leo/leo.toml'"), "{s}");
        assert!(s.contains("echo $$\n"), "{s}");
        assert!(
            s.ends_with("exec '/u/my bin/leo-rank' 'hello' 'a b' > \"$d/log\" 2>&1 < /dev/null\n"),
            "{s}"
        );
    }

    #[test]
    fn ssh_argv_is_exact() {
        assert_eq!(
            ssh_argv("host-a", true, &[], "echo 'x'"),
            [
                "ssh",
                "-tt",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "LogLevel=QUIET",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=3",
                "--",
                "host-a",
                r"/bin/bash -c 'echo '\''x'\'''",
            ]
        );
        assert_eq!(
            ssh_argv("host-a", false, &[], "ifconfig"),
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "ConnectTimeout=10",
                "--",
                "host-a",
                "/bin/bash -c 'ifconfig'",
            ]
        );
        for local in [18080, 40001] {
            assert_eq!(
                forward_argv("host-a", local, 18080),
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "StrictHostKeyChecking=yes",
                    "-o",
                    "ConnectTimeout=10",
                    "-o",
                    "ServerAliveInterval=15",
                    "-o",
                    "ServerAliveCountMax=3",
                    "-N",
                    "-o",
                    "ExitOnForwardFailure=yes",
                    "-L",
                    &format!("127.0.0.1:{local}:127.0.0.1:18080"),
                    "--",
                    "host-a",
                ]
            );
        }
        // the rank form with [observability]'s ports: one -R per port, before the host
        assert_eq!(
            ssh_argv("host-a", true, &[14318, 8123], "x"),
            [
                "ssh",
                "-tt",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "LogLevel=QUIET",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=3",
                "-R",
                "127.0.0.1:14318:127.0.0.1:14318",
                "-R",
                "127.0.0.1:8123:127.0.0.1:8123",
                "--",
                "host-a",
                "/bin/bash -c 'x'",
            ]
        );
    }

    #[test]
    fn a_leased_remote_rank_runs_through_lease_exec_without_a_pty() {
        assert_eq!(
            lease_exec_argv("host-a", &[8123], Path::new("/b in/leo"), 0, "echo 'x'"),
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "LogLevel=QUIET",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=3",
                "-R",
                "127.0.0.1:8123:127.0.0.1:8123",
                "--",
                "host-a",
                r"exec '/b in/leo' lease-exec --host 0 -- /bin/bash -c 'echo '\''x'\'''",
            ]
        );
    }

    #[test]
    fn ifconfig_parse() {
        let out =
            "en4: flags=8863<UP>\n\tinet 192.0.2.1 netmask 0xffffff00 broadcast 192.0.2.255\n";
        assert!(ifconfig_has(out, "192.0.2.1"));
        assert!(!ifconfig_has(
            "\tinet 192.0.2.10 netmask 0xffffff00\n",
            "192.0.2.1"
        ));
        assert!(!ifconfig_has(out, "192.0.2.2"));
    }

    #[test]
    fn labels() {
        assert!(valid_label("hello"));
        assert!(valid_label("Run08.stop-2_x"));
        assert!(!valid_label(""));
        assert!(!valid_label("a/b"));
        assert!(!valid_label("a b"));
    }

    #[test]
    fn status_round_trips_and_writes_atomically() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("launch.json");
        let mut st = Status {
            run_dir: "/r".into(),
            label: "hello".into(),
            kind: "run".into(),
            argv: vec!["hello".into()],
            launcher_pid: 42,
            host: "host-b".into(),
            phase: "running".into(),
            ranks: vec![RankStatus {
                rank: 0,
                host: "host-a".into(),
                ssh: "host-a".into(),
                local: false,
                pid: Some(5151),
                exit_code: None,
                iogpu_disable_wired_collector: Some("1".into()),
            }],
            forward_pid: None,
            endpoint: None,
            started_at: "2026-11-30T12:00:00Z".into(),
            updated_at: String::new(),
            ended_at: None,
            exit_code: None,
            throttle: "quiet".into(),
            quiet_state: Some(crate::quiet::QuietSnapshot {
                throttle: "40".into(),
                source: "schedule".into(),
                in_hours: Some(true),
                until: Some(1_796_040_000),
            }),
        };
        st.save(&path);
        assert_eq!(Status::read(&path).unwrap(), st);
        assert!(st.is_live());
        let names: Vec<_> = fs::read_dir(d.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, ["launch.json"]);
        st.phase = "exited".into();
        assert!(!st.is_live());
        assert_eq!(st.throttle_at_launch(), "40");
        // a launch.json from before the throttle field reads as unthrottled
        let mut old = serde_json::to_value(&st).unwrap();
        let o = old.as_object_mut().unwrap();
        o.remove("throttle");
        o.remove("quiet_state");
        let old: Status = serde_json::from_value(old).unwrap();
        assert_eq!((old.throttle.as_str(), &old.quiet_state), ("none", &None));
        assert_eq!(old.throttle_at_launch(), "none");
    }

    #[test]
    fn wired_collector_on_warns_per_host_and_records_the_values() {
        let c = cfg();
        // collector off on both: no warning, the values recorded
        let (v, w) = wired_collector(&c.hosts, |_| Some("1".into()));
        assert_eq!(v, [Some("1".into()), Some("1".into())]);
        assert!(w.is_empty(), "{w:?}");
        // on on host-a only: one warning naming it, with the effect and the fix
        let (v, w) = wired_collector(&c.hosts, |i| Some(if i == 0 { "0" } else { "1" }.into()));
        assert_eq!(v, [Some("0".into()), Some("1".into())]);
        assert_eq!(w.len(), 1, "{w:?}");
        for want in [
            "iogpu.disable_wired_collector is \"0\" on host-a",
            "first-decode stall",
            "16K TTFT",
            "sudo sysctl iogpu.disable_wired_collector=1",
            "not persistent",
        ] {
            assert!(w[0].contains(want), "{want:?} not in {}", w[0]);
        }
        assert!(!w[0].contains("host-b"), "{}", w[0]);
        // unreadable on host-b: recorded as null, warned as on
        let (v, w) = wired_collector(&c.hosts, |i| (i == 0).then(|| "1".into()));
        assert_eq!(v, [Some("1".into()), None]);
        assert_eq!(w.len(), 1, "{w:?}");
        assert!(w[0].contains("is unreadable on host-b"), "{}", w[0]);
    }

    #[test]
    fn exit_code_fold() {
        let mut o = Outcome::default();
        assert_eq!(o.code(), 0);
        o.fail(EXIT_JACCL_FAILED);
        o.fail(7);
        o.signal(15);
        assert_eq!(o.code(), 6);
        let mut o = Outcome::default();
        o.signal(15);
        o.fail(3);
        assert_eq!(o.code(), 143);
    }

    #[test]
    fn rank_pattern_matches_ranks_only() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().to_str().unwrap().to_string();
        // a recorded path with a regex metacharacter and a space
        let path = PathBuf::from(format!("{root}/a.b c/bin/leo-rank"));
        let pat = rank_pattern(&path);
        assert!(pat.ends_with(r"/a\.b c/bin/[l]eo-rank"), "{pat}");
        // a fake rank: argv[0] is the recorded path
        let spawn = |argv0: String| {
            Command::new("/bin/bash")
                .arg("-c")
                .arg(format!("exec -a {} sleep 30", sh_quote(&argv0)))
                .spawn()
                .unwrap()
        };
        let mut rank = spawn(path.display().to_string());
        // another path is not matched, also where the unescaped `.` would match
        let mut other = spawn(format!("{root}/aXb c/bin/leo-rank"));
        thread::sleep(Duration::from_millis(300));
        // the shell carrying the pattern does not match itself
        let o = Command::new("/bin/bash")
            .arg("-c")
            .arg(format!("pgrep -f {}; echo shell $$", sh_quote(&pat)))
            .output()
            .unwrap();
        let out = String::from_utf8(o.stdout).unwrap();
        let shell = out
            .lines()
            .last()
            .unwrap()
            .strip_prefix("shell ")
            .unwrap()
            .to_string();
        let pids: Vec<&str> = out.lines().filter(|l| !l.starts_with("shell")).collect();
        assert_eq!(pids, [rank.id().to_string()], "{out}");
        assert_ne!(pids[0], shell);
        // the script form finds it the same way
        let o = Command::new("/bin/bash")
            .arg("-c")
            .arg(pgrep_script(&path))
            .output()
            .unwrap();
        assert!(o.status.success());
        let out = String::from_utf8(o.stdout).unwrap();
        assert_eq!(
            stray_pids(1, &[(0, out.trim().to_string())]),
            [vec![rank.id() as i32]]
        );
        rank.kill().unwrap();
        other.kill().unwrap();
        rank.wait().unwrap();
        other.wait().unwrap();
    }

    #[test]
    fn kill_script_checks_the_command() {
        let rank = Path::new("/x/a b/leo-rank");
        let mut plain = Command::new("sleep").arg("30").spawn().unwrap();
        let mut fake = Command::new("/bin/bash")
            .arg("-c")
            .arg("exec -a '/x/a b/leo-rank' sleep 30")
            .spawn()
            .unwrap();
        thread::sleep(Duration::from_millis(200));
        let pids = [plain.id() as i32, fake.id() as i32, 999_999];
        let o = Command::new("/bin/bash")
            .arg("-c")
            .arg(kill_script(&pids, "TERM", rank))
            .output()
            .unwrap();
        assert!(o.status.success());
        thread::sleep(Duration::from_millis(200));
        assert!(
            plain.try_wait().unwrap().is_none(),
            "a non-rank pid was killed"
        );
        assert!(fake.try_wait().unwrap().is_some(), "the rank survived");
        plain.kill().unwrap();
        plain.wait().unwrap();
    }

    #[test]
    fn http_probe() {
        use std::io::Read;
        use std::net::TcpListener;
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let srv = thread::spawn(move || {
            for code in ["200 OK", "404 Not Found"] {
                let (mut s, _) = l.accept().unwrap();
                let mut buf = [0u8; 1024];
                let n = s.read(&mut buf).unwrap();
                assert!(buf[..n].starts_with(b"GET /v1/models HTTP/1.1\r\n"));
                write!(s, "HTTP/1.1 {code}\r\nContent-Length: 0\r\n\r\n").unwrap();
            }
        });
        assert_eq!(http_status(port, "/v1/models").unwrap(), 200);
        assert_eq!(http_status(port, "/v1/models").unwrap(), 404);
        srv.join().unwrap();
        // nothing listening
        let free = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = free.local_addr().unwrap().port();
        drop(free);
        assert!(http_status(port, "/v1/models").is_err());
    }
}
