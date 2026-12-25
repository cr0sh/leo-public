//! The `leo-rank` command line: one rank of the runtime. With no subcommand: serving mode ([`crate::serve`]).

use std::time::{Duration, Instant};

use crate::{bench, failtest, jaccl_bench, probe, rank, regression, serve, storage_bench};
use anyhow::ensure;
use clap::{Parser, Subcommand};
use leo_mlx::Array;
use leo_mlx_sys::tp as tp_ffi;

/// One rank of a Leo launch (started by `leoctl run|serve`). Without a subcommand it serves: the engine on both
/// ranks, OpenAI HTTP on rank 0; the serving flags (`--decode`) go only without a subcommand.
#[derive(Parser)]
#[command(name = "leo-rank", args_conflicts_with_subcommands = true)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
    #[command(flatten)]
    serve: serve::Args,
}

#[derive(Subcommand)]
enum Cmd {
    Bench(bench::Args),
    Regression(regression::Args),
    Failtest(failtest::Args),
    /// JACCL smoke test: all_gather one row per rank, check it, print one JSON line.
    Hello,
    /// JACCL all_sum/all_gather timings at prefill and logits sizes (and TpAllSum with --with-tp); rank 0 prints the
    /// table.
    JacclBench(jaccl_bench::Args),
    /// Cold random reads of this host's Engram tables by method, size and queue depth (read-only, no GPU).
    StorageBench(storage_bench::Args),
    /// Measurements for batching (verify blocks, stages, bandwidth); not part of serving.
    Probe(probe::Args),
}

/// How long the exit paths give buffered spans and rows (leoctl stop waits 5 s before SIGKILL).
const OBS_SHUTDOWN: Duration = Duration::from_secs(2);
/// The exit code of a rank the lease gate refuses: the transition code.
const EXIT_LEASE_REFUSED: i32 = 75;
/// The exit code of a command line or environment that asks for something this command does not do.
const EXIT_USAGE: i32 = 2;

/// Runs `leo-rank` with `args` (`args[0]` is the program name clap shows); returns the exit code.
/// Parse errors and `--help` exit inside clap.
pub fn run(args: impl IntoIterator<Item = std::ffi::OsString>) -> i32 {
    let rank = std::env::var("MLX_RANK").ok().and_then(|r| r.parse().ok());
    leo_obs::init("leo-rank", rank);
    let cli = Cli::parse_from(args);
    // An explicit GPU capture request is honoured or refused here, before the lease gate or any MLX work.
    let capture_args = match &cli.cmd {
        Some(Cmd::Probe(p)) => match &p.kind {
            probe::Kind::VerifyKernels(v) => Some(v),
            _ => None,
        },
        _ => None,
    };
    if let Err(e) = crate::probe::capture::gate(capture_args) {
        tracing::error!(target: "leo_rank", "refused before any work: {e:#}");
        leo_obs::shutdown(OBS_SHUTDOWN);
        return EXIT_USAGE;
    }
    // the lease gate, before any MLX or JACCL work (`crate::lease`); `--help` exits in the parse above
    match crate::lease::entry() {
        Ok(attach) => crate::lease::record(attach),
        Err(why) => {
            tracing::error!(target: "leo_rank", "refused before any work: {why}");
            leo_obs::shutdown(OBS_SHUTDOWN);
            return EXIT_LEASE_REFUSED;
        }
    }
    if std::env::var_os("LEO_SIGNPOST").is_some_and(|v| v == "1") {
        tp_ffi::signpost_start(rank.and_then(|r| i32::try_from(r).ok()).unwrap_or(-1));
        leo_engine::timeline::install_signposts(leo_engine::timeline::SignpostHooks {
            begin: tp_ffi::signpost_begin,
            end: tp_ffi::signpost_end,
            event: tp_ffi::signpost_event,
        });
        if let Err(e) = crate::stop::install_signposts() {
            tracing::warn!(%e, "signposts may not flush on signal-driven exit");
        }
    }
    let r = match cli.cmd {
        Some(Cmd::Bench(args)) => bench::run(args),
        Some(Cmd::Regression(args)) => regression::run(args),
        Some(Cmd::Failtest(args)) => failtest::run(args),
        Some(Cmd::Hello) => hello(),
        Some(Cmd::JacclBench(args)) => jaccl_bench::run(args),
        Some(Cmd::StorageBench(args)) => storage_bench::run(args),
        Some(Cmd::Probe(args)) => probe::run(args),
        None => serve::run(cli.serve),
    };
    let code = match &r {
        Ok(()) => 0,
        Err(e) => {
            tracing::error!(target: "leo_rank", "Error: {e:?}");
            rank::exit_code(e)
        }
    };
    // Model/transport shutdown has completed; finish the native capture before exiting.
    tp_ffi::timeline_flush();
    tp_ffi::signpost_stop();
    leo_obs::shutdown(OBS_SHUTDOWN);
    code
}

fn hello() -> anyhow::Result<()> {
    let t0 = Instant::now();
    let g = tp_ffi::jaccl_init()?;
    let init_ms = t0.elapsed().as_millis();
    let r = usize::try_from(tp_ffi::group_rank(&g))?;
    let n = usize::try_from(tp_ffi::group_size(&g))?;
    let row = |i: usize| {
        [
            i as i32,
            n as i32,
            0x6c656f,
            1000 * (i as i32 + 1) + n as i32,
        ]
    };
    let local = Array::from_slice(&row(r), &[1, 4]);
    let gathered = Array::from_ffi(tp_ffi::group_all_gather(local.as_ffi(), &g)?);
    leo_mlx::eval(&[&gathered])?;
    ensure!(
        gathered.shape() == [n as i32, 4],
        "all_gather shape {:?}, want [{n}, 4]",
        gathered.shape()
    );
    let got = gathered.to_vec::<i32>()?;
    let want: Vec<i32> = (0..n).flat_map(row).collect();
    ensure!(got == want, "all_gather gave {got:?}, want {want:?}");
    let total_ms = t0.elapsed().as_millis();
    let list = got.iter().map(i32::to_string).collect::<Vec<_>>().join(",");
    // Keep the existing hello line's field order as well as its names and values.
    leo_obs::data_line(format_args!(
        r#"{{"event":"hello","rank":{r},"size":{n},"gathered":[{list}],"init_ms":{init_ms},"total_ms":{total_ms}}}"#
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank::{DEFAULT_SERVE_MODE, Mode};

    #[test]
    fn decode_is_a_serving_flag_only() {
        let c = Cli::try_parse_from(["leo-rank"]).unwrap();
        assert!(c.cmd.is_none());
        assert_eq!(c.serve.decode, DEFAULT_SERVE_MODE);
        let c = Cli::try_parse_from(["leo-rank", "--decode", "plain"]).unwrap();
        assert!(c.cmd.is_none());
        assert_eq!(c.serve.decode, Mode::Plain);
        assert!(matches!(
            Cli::try_parse_from(["leo-rank", "bench", "--configs", "d5"])
                .unwrap()
                .cmd,
            Some(Cmd::Bench(_))
        ));
        assert!(matches!(
            Cli::try_parse_from(["leo-rank", "jaccl-bench", "--reps", "3", "--with-tp"])
                .unwrap()
                .cmd,
            Some(Cmd::JacclBench(_))
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "leo-rank",
                "probe",
                "verify",
                "--rows",
                "2,8",
                "--kernels",
                "rows,tiles",
                "--collective",
                "tp,identity",
                "--ctx",
                "512"
            ])
            .unwrap()
            .cmd,
            Some(Cmd::Probe(_))
        ));
        let draft = |args: &[&str]| {
            let mut v = vec!["leo-rank", "probe", "draft"];
            v.extend(args);
            Cli::try_parse_from(v)
        };
        assert!(draft(&["--pick", "greedy,sampled", "--depths", "5"]).is_ok());
        // Only verify and stages run per collective.
        assert!(
            Cli::try_parse_from(["leo-rank", "probe", "stream", "--collective", "tp"]).is_err()
        );
        assert!(
            Cli::try_parse_from(["leo-rank", "probe", "stages", "--collective", "identity"])
                .is_ok()
        );
        // With a subcommand `--decode` is an error, not silently ignored.
        assert!(Cli::try_parse_from(["leo-rank", "bench", "--decode", "plain"]).is_err());
        assert!(Cli::try_parse_from(["leo-rank", "--decode", "plain", "bench"]).is_err());
        assert!(Cli::try_parse_from(["leo-rank", "regression"]).is_ok());
        assert!(Cli::try_parse_from(["leo-rank", "regression", "--record"]).is_ok());
        assert!(Cli::try_parse_from(["leo-rank", "regression", "--decode", "d1"]).is_err());
    }
}
