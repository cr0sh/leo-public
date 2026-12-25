//! Lease command arguments, journal-backed status, and signal forwarding for the granted command.
use clap::Subcommand;
use leo_paths::host::{signal_pending, status_code};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::Command;
use std::thread::sleep;
use std::time::{Duration, Instant};

pub const EXIT_TIMEOUT: i32 = 75;
pub const EXIT_DURATION: i32 = 124;
const KILL_GRACE: Duration = Duration::from_secs(10);
const TICK: Duration = Duration::from_millis(50);

#[derive(Subcommand)]
pub enum LockCmd {
    /// Acquire a lease, run CMD under it and release it: `acquire --timeout S --duration S -- CMD...`.
    Acquire {
        /// Seconds to wait for admission (exit 75 on expiry).
        #[arg(long, value_name = "S")]
        timeout: u64,
        /// Seconds the command may run (SIGTERM, 10 s grace, SIGKILL; exit 124).
        #[arg(long, value_name = "S")]
        duration: u64,
        /// Lease purpose (default: the command line).
        #[arg(long)]
        purpose: Option<String>,
        /// The hosts, by leo.toml `[[hosts]]` name (default `all`).
        #[arg(long, value_name = "all|NAME[,NAME...]")]
        hosts: Option<String>,
        /// One of these hosts, by leo.toml `[[hosts]]` name in order of preference, the
        /// GPU only (needs `--timed none`): one queue ticket for them all, a grant of exactly the first one free in
        /// its turn. A remote candidate whose anchor cannot start or refuses is dropped, with a line saying why.
        #[arg(long, value_name = "NAME,NAME[,...]", conflicts_with_all = ["hosts", "shm", "generation"], requires = "timed")]
        any_host: Option<String>,
        /// The timed-run lock (default `exclusive`).
        #[arg(long, value_enum)]
        timed: Option<crate::lease::TimedArg>,
        /// The resident segment (default `none`; `attach`: attach to a resident generation;
        /// `fill` is `leoctl hold`'s only, exit 4).
        #[arg(long, value_enum)]
        shm: Option<crate::lease::ShmArg>,
        /// With `--shm attach`: the segment generation (default: the lock host's advertised one).
        #[arg(long, value_name = "G", requires = "shm")]
        generation: Option<String>,
        #[arg(last = true, required = true)]
        cmd: Vec<String>,
    },
    /// Print the epoch, grants, queue, segments, service, prompt memory limit, prefix caches and quiet hours.
    Status,
    /// Ask the resident generation to release and wait for its holders.
    RequestRelease {
        /// Seconds to wait.
        #[arg(default_value_t = 180)]
        t: u64,
    },
    /// Query the advertised segment generation.
    Segment {
        #[arg(long, value_name = "D")]
        model_dir: Option<PathBuf>,
    },
}

/// This is a fixed internal invocation, not general `acquire` with a priority flag.
pub(crate) fn check_share_args(
    args: &[std::ffi::OsString],
) -> Option<(crate::lease::AcquireArgs, PathBuf)> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::Path;
    let args: Vec<_> = args.iter().map(|a| a.to_str()).collect::<Option<_>>()?;
    let [
        "--hosts",
        host,
        "--timed",
        "none",
        "--timeout",
        "0",
        "--duration",
        "300",
        "--",
        exe,
        "share",
        "--plan",
        plan,
        "--chunk",
        "0",
        "--events",
        events,
    ] = args.as_slice()
    else {
        return None;
    };
    if host.is_empty()
        || host.trim() != *host
        || host.contains(',')
        || *host == "all"
        || !Path::new(exe).is_absolute()
        || Path::new(exe) != std::env::current_exe().ok()?
        || !Path::new(plan).is_absolute()
        || !Path::new(events).is_absolute()
        || plan == events
    {
        return None;
    }
    // The snapshot dispatcher writes this once in its private work directory.
    // Neither a focused run nor the long check may borrow the exception.
    #[derive(serde::Deserialize)]
    struct Plan {
        host: String,
        routine: bool,
        durations: [u64; 1],
    }
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(plan)
        .ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() > 64 * 1024 {
        return None;
    }
    let plan: Plan = serde_json::from_reader(std::io::BufReader::new(file)).ok()?;
    if !plan.routine || plan.durations != [300] || plan.host != *host {
        return None;
    }
    Some((
        crate::lease::AcquireArgs {
            timeout: 0,
            duration: 300,
            purpose: None,
            hosts: Some((*host).to_owned()),
            any_host: None,
            timed: Some(crate::lease::TimedArg::None),
            shm: None,
            generation: None,
            cmd: args[9..].iter().map(|s| (*s).to_owned()).collect(),
        },
        PathBuf::from(events),
    ))
}
/// Report the journal and live state as one human message and the `status` event.
pub fn status() -> i32 {
    if let Err(e) = crate::launch::on_lock_host("the lock commands run") {
        tracing::error!("[lock] {}", e.msg);
        return e.code;
    }
    let service = crate::service::live();
    let prefix = crate::prefix::status();
    let leases = crate::lease::status_report();
    let mut text = leases.text;
    let timed = crate::lease::layout().and_then(|l| leo_lock::timed_holders(&l.timed_lock(), true));
    match &timed {
        Ok(rows) => {
            for row in rows {
                text += &format!("the timed lock may be held by {}\n", row.what);
            }
        }
        Err(e) => text += &format!("timed lock holders unknown: {e}\n"),
    }
    text += &crate::service::status_line().unwrap_or_default();
    let quiet = crate::quiet::status_report();
    if let Some((line, _)) = &quiet {
        text += line;
    }
    text += &prefix.lines().join("\n");
    let max_prompt_tokens = crate::launch::live_max_prompt_tokens();
    if let Some(limit) = max_prompt_tokens {
        use std::fmt::Write as _;
        let _ = write!(text, "\nmax_prompt_tokens={limit}");
    }
    tracing::info!("{}", text.trim_end());
    let service = service.map(|s| {
        serde_json::json!({
            "label": s.label,
            "state": s.state,
            "since": s.since,
            "preemptible": s.preemptible,
            "endpoint": s.endpoint,
            "supervisor_pid": s.supervisor_pid,
            "launches": s.launches,
            "preemptions": s.preemptions,
            "run_dir": s.run_dir,
            "reason": s.reason,
            "service_dir": s.service_dir,
            "lease": s.scoped,
        })
    });
    crate::out::event(
        "status",
        serde_json::json!({
            "service": service,
            "max_prompt_tokens": max_prompt_tokens,
            "prefix": prefix.records,
            "prefix_unreachable": prefix.unreachable,
            "quiet": quiet.map(|q| q.1),
            "epoch": leases.epoch,
            "leases": leases.leases,
            "leases_error": leases.leases_error,
            "lease_queue": leases.queue,
            "lease_queue_error": leases.queue_error,
            "timed_lock": { "may_hold": timed.as_ref().ok(), "error": timed.as_ref().err() },
            "segments": leases.segments,
        }),
    );
    0
}

/// Runs `c` in its own process group for at most `limit`, calling `tick` at each poll (every 50 ms).
/// The caller set up its environment and descriptors.
pub(crate) fn run_command(mut c: Command, limit: Duration, tick: &mut dyn FnMut()) -> i32 {
    let program = c.get_program().to_string_lossy().into_owned();
    let mut child = match c.process_group(0).spawn() {
        Ok(c) => c,
        Err(e) => {
            tracing::error!("[lock] cannot run {program}: {e}");
            return 127;
        }
    };
    let pgid = child.id() as libc::pid_t;
    let killpg = |sig| {
        // SAFETY: signalling the child's own process group.
        unsafe { libc::killpg(pgid, sig) };
    };
    let group_empty = || {
        // SAFETY: signal 0 only probes the child's process group.
        let rc = unsafe { libc::killpg(pgid, 0) };
        rc == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
    };
    let expiry = Instant::now() + limit;
    let mut term_at = None;
    let mut killed = false;
    let mut forwarded = 0;
    let mut status = None;
    loop {
        tick();
        if status.is_none() {
            match child.try_wait() {
                Ok(s) => status = s,
                Err(e) => {
                    tracing::error!("[lock] waiting for the command: {e}");
                    killpg(libc::SIGKILL);
                    return 1;
                }
            }
        }
        // After SIGTERM the lock is kept until the whole group is gone (or SIGKILLed).
        if status.is_some() && (term_at.is_none() || killed || group_empty()) {
            break;
        }
        let sig = signal_pending();
        if sig != 0 && sig != forwarded {
            forwarded = sig;
            killpg(sig);
        }
        let now = Instant::now();
        match term_at {
            None if now >= expiry => {
                tracing::warn!(
                    "[lock] --duration {}s is up: SIGTERM to the command's group",
                    limit.as_secs()
                );
                killpg(libc::SIGTERM);
                term_at = Some(now);
            }
            Some(t) if !killed && now >= t + KILL_GRACE => {
                tracing::warn!(
                    "[lock] still running {}s after SIGTERM: SIGKILL",
                    KILL_GRACE.as_secs()
                );
                killpg(libc::SIGKILL);
                killed = true;
            }
            _ => {}
        }
        sleep(TICK);
    }
    if term_at.is_some() {
        killpg(libc::SIGKILL); // anything left must not outlive the lock
        return EXIT_DURATION;
    }
    status_code(status.expect("loop ends with the child's status"))
}
