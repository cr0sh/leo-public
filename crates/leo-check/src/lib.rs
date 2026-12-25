//! `leo-check`: routine, long and focused GPU test dispatch. CPU-only;
//! the same executable dispatches from the build host and provides staged helpers on the peer.
//!
//! Subcommands (all internal; [`main`]):
//! - `gpu-group --selection FILE --work DIR [--exclude CRATE]... [--workspace DIR] [--report FILE]`:
//!   the long GPU stage ([`dispatch`]);
//! - `routine --store DIR --work DIR`: settle the routine check's reserved peer selection;
//! - `gpu-lock CMD ARGS...`: hold the local GPU lock across the routine check's nextest invocation;
//! - `capture BIN ARGS...`: cargo's runner while the manifest is listed ([`manifest::capture`]);
//! - `share --plan FILE --chunk N --events FILE`: one remote chunk, run under `leoctl acquire` ([`share`]);
//! - `local-share --plan FILE --events FILE`: one chunk of this host, run under `leoctl acquire` ([`share`]);
//! - `run-share --key K --run ID --chunk N`: that chunk on the remote host, under `lease-exec` ([`remote`]);
//! - `remote inventory|prepare|status|stop|clean-run|gc|seed`: the remote host's stage dir, over plain batch ssh
//!   (`gc` without `--automatic` only by hand, with both hosts idle);
//! - `seed-fixtures --host NAME [--workspace DIR]`: the explicit copy of the test fixtures to that host;
//! - `audit [--workspace DIR] BIN...`: the audit's findings ([`audit`]);
//! - `test <cargo test args>`: one focused GPU test target through the lease admission (tools/gpu-test.sh;
//!   [`focus`]);
//! - `placed-share --plan FILE --events FILE`: that run's chunk, as the command of its `leoctl acquire` ([`share`]);
//! - `leoctl <args>`: this build's leoctl (the admitter of a focused run's `--any-host` request), when the executable
//!   was built with it ([`main_with`]).
//!
//! Everything external is found the usual way, so a test can substitute it: `cargo`, `rustc`, `git`, `leoctl` and
//! `ssh` from PATH; leo.toml, the state, data and cache dirs from the environment (leo_paths, XDG); the remote
//! host's `leo` from its sync record.

use clap::{Parser, Subcommand};
use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Duration;

pub mod audit;
mod capture;
pub mod dispatch;
pub mod env;
pub mod focus;
pub mod logfile;
pub mod manifest;
pub mod offer;
pub mod plan;
pub mod reconcile;
pub mod remote;
pub mod report;
mod routine;
pub mod run;
pub mod share;
pub mod stage;
pub mod tar;
pub mod util;

#[derive(Parser)]
#[command(
    name = "leo-check",
    about = "The long-check and focused GPU test dispatcher (internal)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run the selected check-long GPU tests, on both hosts when the gate allows.
    GpuGroup {
        /// The scanner's JSON map from test executable keys to exact ignored test names.
        #[arg(long)]
        selection: PathBuf,
        /// The check's work dir (logs, capture records, the share plan, the report).
        #[arg(long)]
        work: PathBuf,
        /// A crate of the CPU group (as `cargo test --exclude`).
        #[arg(long = "exclude")]
        excludes: Vec<String>,
        /// The workspace root (default: the current directory).
        #[arg(long)]
        workspace: Option<PathBuf>,
        /// Where the report goes (default: <work>/gpu-report.txt).
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Try the routine check's peer share under its existing timed lock.
    Routine {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        work: PathBuf,
    },
    /// Hold the local GPU check lock across a command and its descendants.
    GpuLock {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true, required = true)]
        argv: Vec<OsString>,
    },
    /// cargo's runner while the manifest is listed: records how cargo runs BIN ($LEO_CHECK_CAPTURE).
    Capture {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true, required = true)]
        argv: Vec<String>,
    },
    /// One remote chunk, as the command of `leoctl acquire --hosts <remote> --timed none`.
    Share {
        #[arg(long)]
        plan: PathBuf,
        #[arg(long)]
        chunk: usize,
        #[arg(long)]
        events: PathBuf,
    },
    /// One chunk of this host, as the command of `leoctl acquire --hosts <this host> --timed none`.
    LocalShare {
        #[arg(long)]
        plan: PathBuf,
        #[arg(long)]
        events: PathBuf,
    },
    /// A staged chunk on the remote host, under `lease-exec`.
    RunShare {
        #[arg(long)]
        key: String,
        #[arg(long)]
        run: String,
        #[arg(long)]
        chunk: usize,
    },
    /// The remote host's stage dir.
    #[command(subcommand)]
    Remote(RemoteCmd),
    /// Copy the test fixtures the remote host lacks into its store.
    SeedFixtures {
        #[arg(long)]
        host: String,
        #[arg(long)]
        workspace: Option<PathBuf>,
    },
    /// Print the audit's findings for each executable.
    Audit {
        #[arg(long)]
        workspace: Option<PathBuf>,
        #[arg(required = true)]
        bins: Vec<PathBuf>,
    },
    /// One focused GPU test target, queued through the lease admission (tools/gpu-test.sh).
    Test {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// A focused run's chunk, as the command of `leoctl acquire --any-host|--hosts ... --timed none`.
    PlacedShare {
        #[arg(long)]
        plan: PathBuf,
        #[arg(long)]
        events: PathBuf,
    },
}

#[derive(Subcommand)]
enum RemoteCmd {
    /// JSON: the root, its executables, staged revisions, the fixtures asked about, available memory.
    Inventory {
        #[arg(long = "fixture")]
        fixtures: Vec<String>,
        /// Limit verification to the requested revision and/or executable.
        #[arg(long)]
        key: Option<String>,
        #[arg(long)]
        bin: Option<String>,
        /// Check only fixtures and available memory. Do not save even the hash cache.
        #[arg(long, conflicts_with_all = ["key", "bin"])]
        read_only: bool,
    },
    /// Stage a transfer read from stdin; prints `prepared`.
    Prepare {
        #[arg(long)]
        key: String,
        #[arg(long)]
        run: String,
        #[arg(long)]
        manifest: String,
    },
    /// JSON: the chunk's recorded processes still alive.
    Status {
        #[arg(long)]
        key: String,
        #[arg(long)]
        run: String,
        #[arg(long)]
        chunk: usize,
    },
    /// Stop the chunk's recorded processes; prints `stop confirmed` (exit 0) or `unconfirmed: ...` (exit 1).
    Stop {
        #[arg(long)]
        key: String,
        #[arg(long)]
        run: String,
        #[arg(long)]
        chunk: usize,
    },
    /// Remove one finished run's own dir once none of its recorded processes is alive; prints `cleaned`.
    CleanRun {
        #[arg(long)]
        key: String,
        #[arg(long)]
        run: String,
    },
    /// Retain the two newest idle revisions. By hand only with both hosts idle.
    Gc {
        /// Called by the build host under its staging guard. Keep every published run.
        #[arg(long)]
        automatic: bool,
    },
    /// Store a fixture read from stdin as a tar, verified first.
    Seed {
        #[arg(long)]
        id: String,
        #[arg(long, conflicts_with = "dir", required_unless_present = "dir")]
        bundle: bool,
        #[arg(long)]
        dir: bool,
    },
}

fn cwd_or(p: Option<PathBuf>) -> PathBuf {
    p.unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

fn report<T>(what: &str, r: Result<T, String>, ok: impl FnOnce(T)) -> i32 {
    match r {
        Ok(v) => {
            ok(v);
            0
        }
        Err(e) => {
            eprintln!("leo-check {what}: {e}");
            1
        }
    }
}

/// Runs the subcommand of `args` (`args[0]` the program name) and returns its exit code.
pub fn run<I, T>(args: I) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(c) => c,
        Err(e) => {
            let _ = e.print();
            return if e.use_stderr() { 2 } else { 0 };
        }
    };
    match cli.cmd {
        Cmd::GpuGroup {
            selection,
            work,
            excludes,
            workspace,
            report,
        } => {
            let report = report.or_else(|| Some(work.join("gpu-report.txt")));
            dispatch::gpu_group(dispatch::Args {
                selection,
                work,
                excludes,
                workspace: cwd_or(workspace),
                report,
            })
        }
        Cmd::Routine { store, work } => routine::main(&store, &work),
        Cmd::GpuLock { argv } => leo_lock::test_gpu::run_check(argv),
        Cmd::Capture { argv } => manifest::capture(&argv),
        Cmd::LocalShare { plan, events } => share::local_share(&plan, &events),
        Cmd::Share {
            plan,
            chunk,
            events,
        } => share::share(&plan, chunk, &events),
        Cmd::Test { args } => focus::test(&args),
        Cmd::PlacedShare { plan, events } => share::placed_share(&plan, &events),
        Cmd::RunShare { key, run, chunk } => match util::check_cache() {
            Ok(root) => remote::run_share(&root, &key, &run, chunk, &mut std::io::stdout()),
            Err(e) => {
                eprintln!("leo-check run-share: {e}");
                1
            }
        },
        Cmd::Remote(r) => {
            let root = match util::check_cache() {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("leo-check remote: {e}");
                    return 1;
                }
            };
            let root = root.as_path();
            match r {
                RemoteCmd::Inventory {
                    fixtures,
                    key,
                    bin,
                    read_only,
                } => report(
                    "remote inventory",
                    remote::selected_inventory(
                        root,
                        &fixtures,
                        key.as_deref(),
                        bin.as_deref(),
                        read_only,
                    ),
                    |i| println!("{}", serde_json::to_string(&i).unwrap()),
                ),
                RemoteCmd::Prepare { key, run, manifest } => {
                    let r = remote::staged_helper().and_then(|helper| {
                        remote::prepare_with(
                            root,
                            std::io::stdin().lock(),
                            &key,
                            &run,
                            &manifest,
                            &helper,
                        )
                    });
                    report("remote prepare", r, |()| println!("prepared"))
                }
                RemoteCmd::Status { key, run, chunk } => report(
                    "remote status",
                    remote::status(root, &key, &run, chunk),
                    |v| println!("{}", serde_json::to_string(&v).unwrap()),
                ),
                RemoteCmd::Stop { key, run, chunk } => {
                    match remote::stop(root, &key, &run, chunk, Duration::from_secs(10)) {
                        Ok(()) => {
                            println!("stop confirmed");
                            0
                        }
                        Err(e) => {
                            println!("unconfirmed: {e}");
                            1
                        }
                    }
                }
                RemoteCmd::CleanRun { key, run } => report(
                    "remote clean-run",
                    remote::clean_run(root, &key, &run),
                    |()| println!("cleaned"),
                ),
                RemoteCmd::Gc { automatic: true } => {
                    report("remote gc", remote::automatic_gc(root), |line| {
                        println!("{line}")
                    })
                }
                RemoteCmd::Gc { automatic: false } => {
                    report("remote gc", remote::gc(root, 2), |v| {
                        for r in v {
                            println!("removed {r}");
                        }
                    })
                }
                RemoteCmd::Seed { id, bundle, .. } => {
                    let r = remote::seed(root, std::io::stdin().lock(), &id, bundle);
                    report("remote seed", r, |()| println!("seeded"))
                }
            }
        }
        Cmd::SeedFixtures { host, workspace } => dispatch::seed_fixtures(&host, &cwd_or(workspace)),
        Cmd::Audit { workspace, bins } => {
            let roots = audit::roots(&cwd_or(workspace));
            let mut code = 0;
            for b in bins {
                let f = audit::audit_file(&b, &roots);
                if f.is_empty() {
                    println!("{}: clean", b.display());
                } else {
                    code = 1;
                    for x in f {
                        println!("{}: {x}", b.display());
                    }
                }
            }
            code
        }
    }
}

/// The `leo-check` executable's entry point: [`run`] over this process's arguments, then exit with its code.
pub fn main() {
    std::process::exit(run(std::env::args_os()));
}

/// [`main`], with `leo-check leoctl <args>` running `ctl` (leoctl's entry point, which this library does not link) on
/// `leoctl <args>`: the executable built in package `leo` passes it, so a focused run's admission is this build's.
pub fn main_with(ctl: fn(Vec<std::ffi::OsString>) -> i32) {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if args.get(1).is_some_and(|a| a == "leoctl") {
        leo_lock::set_holder_name("leo-check");
        let rest = std::iter::once("leoctl".into()).chain(args.into_iter().skip(2));
        std::process::exit(ctl(rest.collect()));
    }
    std::process::exit(run(args));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_errors_exit_2() {
        assert_eq!(run(["leo-check", "nonsense"]), 2);
        assert_eq!(run(["leo-check", "gpu-lock"]), 2);
        assert_eq!(run(["leo-check", "remote", "seed", "--id", "x"]), 2);
        assert_eq!(run(["leo-check", "--help"]), 0);
    }

    #[test]
    fn gpu_lock_takes_the_command_and_its_arguments() {
        let c =
            Cli::try_parse_from(["leo-check", "gpu-lock", "cargo", "nextest", "--locked"]).unwrap();
        let Cmd::GpuLock { argv } = c.cmd else {
            panic!()
        };
        assert_eq!(argv, ["cargo", "nextest", "--locked"]);
    }

    #[test]
    fn capture_takes_the_executable_and_its_arguments() {
        let c = Cli::try_parse_from([
            "leo-check",
            "capture",
            "/x/bin",
            "--list",
            "--format",
            "terse",
        ])
        .unwrap();
        let Cmd::Capture { argv } = c.cmd else {
            panic!()
        };
        assert_eq!(argv, ["/x/bin", "--list", "--format", "terse"]);
    }
}
