//! The `leoctl` command line ([`run`]): the lock commands (`lock_cmd`), the launcher (`launch`: run, serve, stop), the cooperative serve
//! (`service`, with its 503 `front`), the prefix cache's status (`prefix`), `sync` (with its record, `install`),
//! `hold`, quiet hours
//! (`quiet`: `quiet` and `thermal`), and leases (`lease`: the gate every lock-touching command passes first, the
//! scoped acquire, `lease verify`; `lease_applets`: `leo lease-anchor`, `lease-exec`, `lease-hold` and
//! `lease-segment`; `epoch`: the epoch's lifecycle).
//!
//! Without an epoch, the gate ([`lease::route`]) permits only bootstrap and recovery (`sync`, `stop`, `epoch`).
//! `status`, `quiet` and `thermal` are not gated. `epoch begin` requires a freeze and `--frozen` (see [`epoch`]).
//!
//! Output: human lines through `tracing` on stderr; stdout carries only `--json` result events ([`out`]).

#![deny(clippy::print_stdout, clippy::print_stderr)]

use clap::{Parser, Subcommand};

mod epoch;
mod front;
mod hold;
mod install;
mod launch;
mod lease;
mod lease_applets;
mod lock_cmd;
mod obs;
mod out;
mod prefix;
mod quiet;
mod serve_hold;
mod service;
mod sync;

#[derive(Parser)]
#[command(name = "leoctl")]
struct Cli {
    /// Print each result as one JSON object per line on stdout (docs/ops.md §11).
    #[arg(long, global = true)]
    json: bool,
    /// The config file (default: `$LEO_CONFIG`, else `${XDG_CONFIG_HOME:-~/.config}/leo/leo.toml`); sets
    /// `LEO_CONFIG` for leoctl and the commands it starts.
    #[arg(long, global = true, value_name = "PATH")]
    config: Option<std::path::PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    #[command(flatten)]
    Lock(lock_cmd::LockCmd),
    /// Launch `leo-rank <args>` on every host (under `leoctl acquire`); returns when every rank has ended.
    Run(launch::RunArgs),
    /// Requires a lease epoch. Under `leoctl acquire --hosts all --shm attach`: launch `leo-rank` in serving
    /// mode plus a forward to rank 0's HTTP port (exclusive).
    /// Plain: a cooperative, preemptible server with a 503 front on the resident segment. Logs `ready <url>` (and
    /// the `ready` event with --json).
    Serve(launch::ServeArgs),
    /// Stop Leo ranks or explicitly stop only the cooperative service.
    ///
    /// Under an epoch, plain stop requires a lease. It stops the ranks, leaving the cooperative
    /// supervisor to resume after release. Without an epoch it also stops a leftover supervisor first.
    /// Plain stop verifies that no rank is left on any host.
    Stop {
        /// Stop only the cooperative supervisor and its child, if any; leave acquire sessions alone.
        #[arg(long)]
        service: bool,
    },
    /// Install the `leo-rank`, `leo-shmd` and `leoctl` found on this Mac's PATH, and the config, on every other
    /// host (where each binary resolves there, else ~/.cargo/bin), and write each host's sync record.
    Sync,
    /// Hold both Macs' weight segments resident under a lease epoch until TTL or request-release.
    Hold(hold::HoldArgs),
    /// Quiet hours: throttle Leo's GPU work now (`on`), not (`off`), by `[quiet]`'s schedule (`auto`), or show it.
    #[command(subcommand)]
    Quiet(quiet::QuietCmd),
    /// Sample this Mac's fans, GPU temperature and thermal pressure.
    Thermal(quiet::ThermalArgs),
    /// Verify a lease (docs/leases.md section 13.4).
    #[command(subcommand)]
    Lease(LeaseCmd),
    /// The lease epoch's lifecycle (docs/leases.md section 14).
    #[command(subcommand)]
    Epoch(epoch::EpochCmd),
}

#[derive(Subcommand)]
enum LeaseCmd {
    /// Prove the lease this process runs under (its inherited descriptors), on this host; exit 0 verified,
    /// 1 not under a lease in an epoch, 75 refused. With --json, the `lease` event.
    Verify {
        /// The leo.toml `[[hosts]]` name of this host (default: the one whose addr this Mac owns).
        #[arg(long, value_name = "NAME")]
        host: Option<String>,
        /// Also whether a check may nest under it with the timed lock LOCK (the lock host only;
        /// `tools/timed-lock.pl` asks this).
        #[arg(long, value_name = "LOCK")]
        check: Option<std::path::PathBuf>,
    },
}

pub use lease_applets::{lease_anchor, lease_exec, lease_hold, lease_segment};

/// The snapshot `leo-check leoctl` applet only. Keep the routine check's
/// one-shot admission out of the installed CLI and its ordinary parser.
pub fn run_check(args: Vec<std::ffi::OsString>) -> i32 {
    if !args.get(1).is_some_and(|a| a == "acquire")
        || !args.get(2).is_some_and(|a| a == "--check-share")
    {
        return run(args);
    }
    leo_obs::init("leoctl", None);
    let code = match lock_cmd::check_share_args(&args[3..]) {
        Some((request, events)) => lease::acquire_check(request, &events),
        None => {
            tracing::error!("invalid check-share request");
            2
        }
    };
    leo_obs::shutdown(std::time::Duration::from_secs(2));
    code
}
/// Runs `leoctl` with `args` (`args[0]` is the program name clap shows); returns the exit code.
/// Parse errors and `--help` exit inside clap.
pub fn run(args: impl IntoIterator<Item = std::ffi::OsString>) -> i32 {
    let cli = Cli::parse_from(args);
    if let Some(c) = &cli.config {
        let c = std::path::absolute(c).unwrap_or_else(|_| c.clone());
        // SAFETY: the first thing `run` does, before it starts any thread (the caller starts none).
        unsafe { std::env::set_var(leo_paths::CONFIG_ENV, c) };
    }
    // before any tokio runtime (the cooperative serve's front starts one)
    leo_obs::init("leoctl", None);
    out::set_json(cli.json);
    let code = if cli.json && refuses_json(&cli.cmd) {
        tracing::error!("--json is not supported for acquire or request-release");
        2
    } else {
        dispatch(cli.cmd)
    };
    leo_obs::shutdown(std::time::Duration::from_secs(2));
    code
}

/// Classify every parsed command before dispatch.
fn gated(cmd: &Cmd) -> Option<lease::Cmd> {
    use lease::Cmd as Gated;
    match cmd {
        Cmd::Lock(lock_cmd::LockCmd::Acquire { .. }) => Some(Gated::Acquire),
        Cmd::Lock(lock_cmd::LockCmd::RequestRelease { .. }) => Some(Gated::RequestRelease),
        Cmd::Lock(lock_cmd::LockCmd::Segment { .. }) => Some(Gated::Segment),
        Cmd::Run(_) => Some(Gated::Run),
        Cmd::Stop { service: false } => Some(Gated::Stop),
        Cmd::Stop { service: true } => Some(Gated::StopService),
        Cmd::Serve(_) => Some(Gated::Serve),
        Cmd::Sync => Some(Gated::Sync),
        Cmd::Hold(_) => Some(Gated::Hold),
        Cmd::Epoch(c) => Some(Gated::Epoch {
            begin: c.is_begin(),
        }),
        Cmd::Lease(_) => Some(Gated::Verify),
        Cmd::Lock(lock_cmd::LockCmd::Status) | Cmd::Quiet(_) | Cmd::Thermal(_) => None,
    }
}

/// A check can be what an earlier ticket is waiting for. Refuse before any
/// anchor, owner sweep or ticket. The long check bounds its GPU-only chunks.
fn check_queue_order(cmd: &Cmd) -> Result<(), String> {
    match cmd {
        Cmd::Lock(lock_cmd::LockCmd::Acquire {
            timed: Some(lease::TimedArg::None),
            timeout,
            ..
        }) if *timeout <= leo_lock::CHECK_QUEUE_TIMEOUT => return Ok(()),
        Cmd::Lock(lock_cmd::LockCmd::Acquire { .. }) | Cmd::Hold(_) | Cmd::Serve(_) => {}
        _ => return Ok(()),
    }
    let path = lease::layout()?.timed_lock();
    if leo_lock::under_timed_lock(&path)
        .map_err(|e| format!("cannot check {}: {e}", path.display()))?
    {
        return Err("parent holds timed.lock without a lease; queueing can deadlock with a timed-exclusive request. \
                    Release the lock before this command; run it outside timed-lock.pl.".into());
    }
    Ok(())
}
/// Runs a command through the lease gate ([`lease::route`]).
fn dispatch(cmd: Cmd) -> i32 {
    use lease::Route;
    let route = match gated(&cmd) {
        Some(g) => lease::route(g, &lease::gate(), lease::under_lease()),
        None => Route::Bootstrap,
    };
    if let Route::Refuse(code, why) = route {
        tracing::error!(code, "[lease] refused: {why}");
        return code;
    }
    if !lease::under_lease()
        && let Err(why) = check_queue_order(&cmd)
    {
        tracing::error!("[lease] refused: {why}");
        return 1;
    }
    let scoped = route == Route::Scoped;
    match cmd {
        Cmd::Lock(lock_cmd::LockCmd::Acquire {
            timeout,
            duration,
            purpose,
            hosts,
            any_host,
            timed,
            shm,
            generation,
            cmd,
        }) => lease::acquire(lease::AcquireArgs {
            timeout,
            duration,
            purpose,
            hosts,
            any_host,
            timed,
            shm,
            generation,
            cmd,
        }),
        Cmd::Run(a) => launch::run(a),
        Cmd::Stop { service: false } if scoped => launch::stop_leased(),
        Cmd::Serve(a) if lease::under_lease() => service::serve_leased(a),
        Cmd::Serve(a) => service::serve(a),
        Cmd::Sync if scoped => sync::sync_leased(),
        Cmd::Lock(lock_cmd::LockCmd::RequestRelease { t }) => hold::request_release(t),
        Cmd::Lock(lock_cmd::LockCmd::Segment { model_dir }) => hold::segment(model_dir.as_deref()),
        Cmd::Lock(lock_cmd::LockCmd::Status) => lock_cmd::status(),
        Cmd::Stop { service } => launch::stop(service),
        Cmd::Sync => sync::sync(),
        Cmd::Hold(a) => hold::hold(a),
        Cmd::Quiet(c) => quiet::quiet(c),
        Cmd::Thermal(a) => quiet::thermal(a),
        Cmd::Lease(LeaseCmd::Verify { host, check }) => {
            lease::verify_cmd(host.as_deref(), check.as_deref())
        }
        Cmd::Epoch(c) => epoch::run(c),
    }
}

fn refuses_json(cmd: &Cmd) -> bool {
    matches!(
        cmd,
        Cmd::Lock(lock_cmd::LockCmd::Acquire { .. } | lock_cmd::LockCmd::RequestRelease { .. })
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_share_is_one_fixed_snapshot_command_not_an_installed_flag() {
        let dir = tempfile::tempdir().unwrap();
        let plan = dir.path().join("plan");
        let events = dir.path().join("events");
        let exe = std::env::current_exe().unwrap();
        let args: Vec<std::ffi::OsString> = [
            "--hosts",
            "host-a",
            "--timed",
            "none",
            "--timeout",
            "0",
            "--duration",
            "300",
            "--",
            exe.to_str().unwrap(),
            "share",
            "--plan",
            plan.to_str().unwrap(),
            "--chunk",
            "0",
            "--events",
            events.to_str().unwrap(),
        ]
        .into_iter()
        .map(Into::into)
        .collect();
        let ordinary = ["leoctl", "acquire", "--check-share"]
            .into_iter()
            .map(std::ffi::OsString::from)
            .chain(args.clone());
        assert!(Cli::try_parse_from(ordinary).is_err());
        let parse = lock_cmd::check_share_args;
        assert!(parse(&args).is_none());
        for bad in [
            "{}",
            "{",
            r#"{"host":"host-a","routine":false,"durations":[300]}"#,
            r#"{"host":"host-b","routine":true,"durations":[300]}"#,
            r#"{"host":"host-a","routine":true,"durations":[300,300]}"#,
        ] {
            std::fs::write(&plan, bad).unwrap();
            assert!(parse(&args).is_none());
        }
        std::fs::write(
            &plan,
            r#"{"host":"host-a","routine":true,"durations":[300]}"#,
        )
        .unwrap();
        let (a, out) = parse(&args).unwrap();
        assert_eq!(out, events);
        assert_eq!(a.timeout, 0);
        assert_eq!(a.duration, 300);
        assert_eq!(a.timed, Some(lease::TimedArg::None));
        assert_eq!(a.cmd[0], exe.to_str().unwrap());
        assert_eq!(a.cmd.len(), 8);
        for (i, s) in [
            (0, "--any-host"),
            (1, "all"),
            (1, "host-a,host-b"),
            (3, "shared"),
            (5, "1"),
            (7, "301"),
            (9, "/other"),
            (10, "local-share"),
            (12, "relative"),
            (14, "1"),
            (16, "relative"),
        ] {
            let mut bad = args.clone();
            bad[i] = s.into();
            assert!(parse(&bad).is_none(), "{bad:?}");
        }
        let mut more = args;
        more.push("true".into());
        assert!(parse(&more).is_none());
    }

    #[test]
    fn the_gate_decides_every_command() {
        use clap::CommandFactory;
        use leo_lock::Gate;
        use std::collections::BTreeSet;

        // Each row: no epoch, committed, refused; each without and then with LEO_LEASE.
        // Verification can run on remote hosts even though their witness closes the local gate.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Decision {
            Ungated,
            Bootstrap,
            Scoped,
            Refuse(i32),
        }
        use Decision::{Bootstrap as B, Refuse, Scoped as S, Ungated as U};
        const F: Decision = Refuse(75);
        const N: Decision = Refuse(1);
        let observe = [U; 6];
        let epoch = [B, F, B, N, B, N];
        let cases = [
            (
                "acquire --timeout 1 --duration 2 -- true",
                [F, F, S, N, F, N],
            ),
            ("status", observe),
            ("request-release", [F, F, S, F, F, F]),
            ("segment", [F, F, S, F, F, F]),
            ("run -- hello", [F, F, F, S, F, S]),
            ("serve", [F, F, S, S, F, S]),
            ("stop", [B, F, F, S, F, S]),
            ("stop --service", [B, F, S, F, F, F]),
            ("sync", [B, F, F, S, F, S]),
            ("hold", [F, F, S, F, F, F]),
            ("quiet on", observe),
            ("quiet off", observe),
            ("quiet auto", observe),
            ("quiet status", observe),
            ("thermal", observe),
            ("lease verify", [F, F, S, S, S, S]),
            ("epoch status", epoch),
            ("epoch plan", epoch),
            ("epoch begin", [B, F, F, N, F, N]),
            ("epoch end --timeout 1", epoch),
            ("epoch recover", epoch),
            ("epoch clear-witness --host host-a", epoch),
        ];
        let mut tested = BTreeSet::new();
        for (args, expected) in cases {
            let cli = Cli::try_parse_from(std::iter::once("leoctl").chain(args.split_whitespace()))
                .unwrap();
            tested.insert(args.split(" --").next().unwrap().to_string());
            for (i, gate) in [Gate::NoEpoch, Gate::Scoped, Gate::Refused("pending".into())]
                .iter()
                .enumerate()
            {
                for leased in [false, true] {
                    let actual = match gated(&cli.cmd).map(|c| lease::route(c, gate, leased)) {
                        None => U,
                        Some(lease::Route::Scoped) => S,
                        Some(lease::Route::Bootstrap) => B,
                        Some(lease::Route::Refuse(code, why)) => {
                            if *gate == Gate::NoEpoch {
                                if leased && expected[0] == B {
                                    assert_eq!(
                                        why,
                                        "LEO_LEASE is set with no lease epoch; unset LEO_LEASE and try again; nothing was started",
                                        "{args}"
                                    );
                                } else {
                                    assert!(
                                        why.contains("leoctl epoch begin --frozen"),
                                        "{args}: {why}"
                                    );
                                }
                            }
                            Refuse(code)
                        }
                    };
                    assert_eq!(
                        actual,
                        expected[2 * i + usize::from(leased)],
                        "{args}: {gate:?}, leased={leased}"
                    );
                }
            }
        }
        // Catch a new parser command even if it was classified as ungated.
        fn commands(cmd: &clap::Command, prefix: &str, names: &mut BTreeSet<String>) {
            for sub in cmd.get_subcommands() {
                let name = format!("{prefix}{}", sub.get_name());
                if sub.has_subcommands() {
                    commands(sub, &format!("{name} "), names);
                } else {
                    names.insert(name);
                }
            }
        }
        let mut parsed = BTreeSet::new();
        commands(&Cli::command(), "", &mut parsed);
        assert_eq!(tested, parsed);
    }

    #[test]
    fn config_flag_is_global() {
        let a = Cli::try_parse_from(["leoctl", "--config", "/c/leo.toml", "stop"]).unwrap();
        assert_eq!(
            a.config.as_deref(),
            Some(std::path::Path::new("/c/leo.toml"))
        );
        let b = Cli::try_parse_from(["leoctl", "sync", "--config", "x.toml"]).unwrap();
        assert!(matches!(b.cmd, Cmd::Sync));
        assert_eq!(b.config.as_deref(), Some(std::path::Path::new("x.toml")));
        assert!(
            Cli::try_parse_from(["leoctl", "stop"])
                .unwrap()
                .config
                .is_none()
        );
    }

    #[test]
    fn json_flag_accepted_before_or_after_subcommand() {
        let a = Cli::try_parse_from(["leoctl", "--json", "status"]).unwrap();
        assert!(a.json);
        assert!(!refuses_json(&a.cmd));

        let b = Cli::try_parse_from(["leoctl", "status", "--json"]).unwrap();
        assert!(b.json);
        assert!(!refuses_json(&b.cmd));
    }

    #[test]
    fn json_flag_refused_for_acquire_and_request_release() {
        let a = Cli::try_parse_from([
            "leoctl",
            "--json",
            "acquire",
            "--timeout",
            "1",
            "--duration",
            "1",
            "--",
            "true",
        ])
        .unwrap();
        assert!(a.json);
        assert!(refuses_json(&a.cmd));

        let b = Cli::try_parse_from([
            "leoctl",
            "acquire",
            "--json",
            "--timeout",
            "1",
            "--duration",
            "1",
            "--",
            "true",
        ])
        .unwrap();
        assert!(b.json);
        assert!(refuses_json(&b.cmd));

        let c = Cli::try_parse_from(["leoctl", "request-release", "--json"]).unwrap();
        assert!(c.json);
        assert!(refuses_json(&c.cmd));
    }

    #[test]
    fn acquire_passes_child_json_flag_after_double_dash() {
        let cli = Cli::try_parse_from([
            "leoctl",
            "acquire",
            "--timeout",
            "1",
            "--duration",
            "1",
            "--",
            "leoctl",
            "run",
            "--json",
            "--",
            "hello",
        ])
        .unwrap();
        assert!(!cli.json);
        match cli.cmd {
            Cmd::Lock(lock_cmd::LockCmd::Acquire { cmd, .. }) => {
                assert_eq!(cmd, vec!["leoctl", "run", "--json", "--", "hello"]);
            }
            _ => panic!("expected Acquire"),
        }
    }

    #[test]
    fn any_host_needs_timed_and_excludes_the_other_scope_flags() {
        let acquire = |flags: &[&str]| {
            let mut v = vec!["leoctl", "acquire", "--timeout", "1", "--duration", "1"];
            v.extend(flags);
            v.extend(["--", "true"]);
            Cli::try_parse_from(v)
        };
        let ok = acquire(&["--any-host", "host-b,host-a", "--timed", "none"]).unwrap();
        assert!(matches!(
            ok.cmd,
            Cmd::Lock(lock_cmd::LockCmd::Acquire { any_host: Some(ref h), .. }) if h == "host-b,host-a"
        ));
        for bad in [
            &["--any-host", "host-b"][..],
            &[
                "--any-host",
                "host-b",
                "--timed",
                "none",
                "--hosts",
                "host-b",
            ],
            &["--any-host", "host-b", "--timed", "none", "--shm", "none"],
        ] {
            assert!(acquire(bad).is_err(), "{bad:?}");
        }
    }
}
