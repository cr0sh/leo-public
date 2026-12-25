//! Opt-in Xcode GPU capture of one warmed-up probe iteration (`LEO_GPU_CAPTURE=1`; `leo_mlx::gpu_capture` and
//! docs/ops.md, "Xcode GPU capture"). Only `probe verify-kernels` takes it: one process, no TP group, no weights,
//! synthetic inputs, so a capture neither pairs with a peer nor holds model buffers. Off: [`gate`] returns `None`
//! and nothing else here runs.
//!
//! Every explicit request is honoured or refused, never dropped: a bad value, a limit without the opt-in, another
//! command, a process without `MTL_CAPTURE_ENABLED=1` and a run over the limits all fail before any work.

use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use leo_mlx::gpu_capture::{self, Request};
use leo_paths::config::Hosts;

use super::verify_kernels;

/// Validates the process environment and, for `probe verify-kernels` (`args`; `None` for any other command), its
/// raw arguments. `Ok(None)`: capture off. Run it first thing in `leo-rank`, before the lease gate or any MLX work,
/// and before any layout is built from the arguments.
pub fn gate(args: Option<&verify_kernels::Args>) -> Result<Option<Request>> {
    let Some(req) = check(Request::from_env()?, args.is_some())? else {
        return Ok(None);
    };
    if let Some(a) = args {
        check_args(&req, a)?;
    }
    let path = leo_paths::Paths::from_env()?.config_file().to_owned();
    let text = std::fs::read_to_string(&path).with_context(|| {
        format!(
            "reading {} (the capture rank is checked against it)",
            path.display()
        )
    })?;
    verify_host(
        &req,
        &text,
        leo_paths::host::owns_addr,
        std::env::var("MLX_RANK").ok().as_deref(),
    )?;
    Ok(Some(req))
}

/// Refuses a request whose rank is not a `[[hosts]]` rank of the config, is not the rank in `$MLX_RANK` (when one is
/// set), or whose host address this Mac does not own (`owns`): the capture runs on the host it names.
fn verify_host(
    req: &Request,
    config: &str,
    owns: impl Fn(&str) -> bool,
    mlx_rank: Option<&str>,
) -> Result<()> {
    let cfg = Hosts::parse(config)
        .map_err(anyhow::Error::msg)
        .context("parsing the config's [[hosts]]")?;
    let Some(host) = cfg.hosts.iter().find(|h| h.rank as usize == req.rank) else {
        let ranks: Vec<_> = cfg.hosts.iter().map(|h| h.rank).collect();
        bail!(
            "{}={}: the config's hosts have ranks {ranks:?}",
            gpu_capture::ENV_RANK,
            req.rank
        );
    };
    if let Some(r) = mlx_rank {
        ensure!(
            r == req.rank.to_string(),
            "{}={} but this process is MLX_RANK={r}",
            gpu_capture::ENV_RANK,
            req.rank
        );
    }
    ensure!(
        owns(&host.addr),
        "{}={}: this Mac does not own that rank's address; run the probe on the host of rank {}",
        gpu_capture::ENV_RANK,
        req.rank,
        req.rank
    );
    Ok(())
}

fn check(req: Option<Request>, takes_it: bool) -> Result<Option<Request>> {
    let Some(req) = req else {
        return Ok(None);
    };
    ensure!(
        takes_it,
        "{} is only supported by `probe verify-kernels`",
        gpu_capture::ENV_ON
    );
    // Metal reads this at process start. Whether the capture manager supports trace documents is only known once
    // MLX has created its device: `arm` checks that.
    ensure!(
        std::env::var(gpu_capture::ENV_METAL).is_ok_and(|v| v == "1"),
        "{} is set but {}=1 is not in the process environment (it must be set before the process starts)",
        gpu_capture::ENV_ON,
        gpu_capture::ENV_METAL
    );
    Ok(Some(req))
}

/// Refuses raw arguments that are not one small case, from the parsed values alone (nothing is built from them):
/// exactly one `--ctx` and one `--rows` within the limits, and no `--mix`.
fn check_args(req: &Request, a: &verify_kernels::Args) -> Result<()> {
    let [ctx] = a.ctx[..] else {
        bail!("a GPU capture needs exactly one --ctx value");
    };
    let [rows] = a.rows[..] else {
        bail!("a GPU capture needs exactly one --rows value");
    };
    ensure!(
        a.mix.iter().all(|m| m.is_empty()),
        "a GPU capture takes one layout from --rows: pass --mix ''"
    );
    ensure!(rows >= 1, "--rows {rows}");
    req.check_shape(rows, ctx)
}

/// Refuses a run that is more than one small case: one `--ctx`, one layout, each within the limits.
pub fn check_run(req: &Request, ctx: &[usize], layouts: &[Vec<usize>]) -> Result<()> {
    let [ctx] = ctx else {
        bail!("a GPU capture needs exactly one --ctx value");
    };
    let [layout] = layouts else {
        bail!("a GPU capture needs exactly one layout (one --rows or --mix value)");
    };
    req.check_shape(layout.iter().sum(), *ctx)
}

/// The directory for this capture: a fresh `0700` dir `<name>` under `<state>/gpu-captures` (itself `0700`), the path
/// of the trace inside it. `<state>/runs` is never used, so a launch's log collection cannot carry a trace.
pub fn output(state: &Path, name: &str) -> Result<PathBuf> {
    let root = state.join("gpu-captures");
    match std::fs::symlink_metadata(&root) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&root)
            .with_context(|| format!("creating {}", root.display()))?,
        Err(e) => return Err(e).with_context(|| format!("{}", root.display())),
    }
    gpu_capture::private_output(&root, &[state.to_owned()], name)
}

/// The capture's dir name: `<unix seconds>-pid<pid>-rank<rank>`.
pub fn run_name(rank: usize) -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    format!("{now}-pid{}-rank{rank}", std::process::id())
}

/// Arms the capture for `a`'s run (in the MLX thread, after its device exists, before the cases): the layout and
/// context limits, the capture manager's support, then the private output.
pub fn arm(req: &Request, a: &verify_kernels::Args, layouts: &[Vec<usize>]) -> Result<PathBuf> {
    check_run(req, &a.ctx, layouts)?;
    if let Some(why) = gpu_capture::unsupported() {
        bail!("a GPU capture cannot start: {why}");
    }
    let path = output(leo_paths::paths().state_dir(), &run_name(req.rank))?;
    leo_model::probe::verify_kernels::arm_capture(path.clone());
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req() -> Request {
        Request {
            rank: 0,
            max_rows: 4,
            max_ctx: 1024,
        }
    }

    #[test]
    fn off_is_a_no_op_for_every_command() {
        assert!(check(None, false).unwrap().is_none());
        assert!(check(None, true).unwrap().is_none());
    }

    #[test]
    fn requests_for_other_commands_are_refused() {
        assert!(check(Some(req()), false).is_err());
    }

    fn raw(extra: &[&str]) -> Result<()> {
        use clap::Parser;
        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            args: verify_kernels::Args,
        }
        let mut argv = vec!["vk", "--out", "o.jsonl"];
        argv.extend_from_slice(extra);
        check_args(&req(), &Cli::try_parse_from(argv).unwrap().args)
    }

    #[test]
    fn raw_arguments_are_checked_before_any_layout_is_built() {
        assert!(raw(&["--ctx", "512", "--rows", "2", "--mix", ""]).is_ok());
        // an overflowing row count is refused, not built into a layout (it used to panic)
        assert!(
            raw(&[
                "--ctx",
                "512",
                "--rows",
                "18446744073709551615",
                "--mix",
                ""
            ])
            .is_err()
        );
        assert!(raw(&["--ctx", "512", "--rows", "5", "--mix", ""]).is_err());
        assert!(raw(&["--ctx", "512", "--rows", "0", "--mix", ""]).is_err());
        // an SxR mix, the default mixes, several rows or contexts, an oversized context
        assert!(raw(&["--ctx", "512", "--rows", "2", "--mix", "99999999x99999999"]).is_err());
        assert!(raw(&["--ctx", "512", "--rows", "2"]).is_err());
        assert!(raw(&["--ctx", "512", "--rows", "2,3", "--mix", ""]).is_err());
        assert!(raw(&["--ctx", "512,1024", "--rows", "2", "--mix", ""]).is_err());
        assert!(raw(&["--ctx", "2048", "--rows", "2", "--mix", ""]).is_err());
    }

    const CONFIG: &str = "lock_host = \"b\"\n\
        [[hosts]]\nname = \"a\"\nrank = 0\naddr = \"10.0.0.1\"\nssh = \"a\"\n\
        [[hosts]]\nname = \"b\"\nrank = 1\naddr = \"10.0.0.2\"\nssh = \"b\"\n";

    #[test]
    fn the_rank_must_be_this_host() {
        let on = |me: &'static str| move |a: &str| a == me;
        let at = |rank| Request { rank, ..req() };
        assert!(verify_host(&at(0), CONFIG, on("10.0.0.1"), None).is_ok());
        assert!(verify_host(&at(1), CONFIG, on("10.0.0.2"), Some("1")).is_ok());
        // another host's rank, an unknown rank, a conflicting MLX_RANK, a bad config
        assert!(verify_host(&at(1), CONFIG, on("10.0.0.1"), None).is_err());
        assert!(verify_host(&at(2), CONFIG, on("10.0.0.1"), None).is_err());
        assert!(verify_host(&at(0), CONFIG, on("10.0.0.1"), Some("1")).is_err());
        assert!(verify_host(&at(0), "x = 1", on("10.0.0.1"), None).is_err());
    }

    #[test]
    fn one_small_case_only() {
        let r = req();
        assert!(check_run(&r, &[512], &[vec![2, 2]]).is_ok());
        assert!(check_run(&r, &[512, 1024], &[vec![2]]).is_err());
        assert!(check_run(&r, &[512], &[vec![2], vec![3]]).is_err());
        assert!(check_run(&r, &[512], &[]).is_err());
        assert!(check_run(&r, &[512], &[vec![5]]).is_err());
        assert!(check_run(&r, &[2048], &[vec![2]]).is_err());
    }

    #[test]
    fn capture_dir_names_the_rank() {
        assert!(run_name(1).ends_with("-rank1"));
    }

    #[test]
    fn output_is_private_and_never_reused() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let state = tmp.path().join("state");
        std::fs::create_dir(&state).unwrap();
        let out = output(&state, "a").unwrap();
        assert!(
            out.starts_with(state.join("gpu-captures/a")) || out.ends_with("a/capture.gputrace")
        );
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(out.parent().unwrap()), 0o700);
        assert_eq!(mode(out.parent().unwrap().parent().unwrap()), 0o700);
        assert!(
            output(&state, "a").is_err(),
            "an existing capture dir is never reused"
        );
        assert!(output(&state, "b").is_ok());
    }
}
