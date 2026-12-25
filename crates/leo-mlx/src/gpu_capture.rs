//! Opt-in scoped Xcode GPU capture (`.gputrace`) of one already-warm iteration, on the legacy Metal backend.
//!
//! Off unless `LEO_GPU_CAPTURE=1`. This module holds the pieces with no probe in them: the env contract
//! ([`Request`]), the safe output directory ([`private_output`]) and the capture itself ([`Capture`], an RAII guard
//! that always stops the capture). The probe that uses it (`leo-rank probe verify-kernels`, one process, no TP
//! group) decides where the iteration is.
//!
//! A capture holds every buffer the captured work touches until the trace is written, and the trace embeds their
//! contents: see docs/ops.md, "Xcode GPU capture".

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use leo_mlx_sys::tp;

/// `1` turns the capture on (unset, empty and `0` are off; anything else is an error).
pub const ENV_ON: &str = "LEO_GPU_CAPTURE";
/// The rank whose host captures (required when on); the probe checks it against the host it runs on.
pub const ENV_RANK: &str = "LEO_GPU_CAPTURE_RANK";
/// The most rows (summed over the streams) a captured iteration may have.
pub const ENV_MAX_ROWS: &str = "LEO_GPU_CAPTURE_MAX_ROWS";
/// The longest context (tokens) a captured iteration may run on.
pub const ENV_MAX_CTX: &str = "LEO_GPU_CAPTURE_MAX_CTX";
/// Metal reads this at process start; the trace document destination needs it to be `1`.
pub const ENV_METAL: &str = "MTL_CAPTURE_ENABLED";

/// Default and hard ceiling of the rows limit.
pub const DEFAULT_MAX_ROWS: usize = 4;
pub const CEILING_ROWS: usize = 8;
/// Default and hard ceiling of the context limit.
pub const DEFAULT_MAX_CTX: usize = 1024;
pub const CEILING_CTX: usize = 4096;

/// An enabled capture request: which rank's host captures and how big the captured iteration may be.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub rank: usize,
    pub max_rows: usize,
    pub max_ctx: usize,
}

impl Request {
    /// The request of the process environment; `None` when off.
    pub fn from_env() -> Result<Option<Request>> {
        Request::from_lookup(|k| std::env::var(k).ok())
    }

    /// The request of `get`'s variables. `None` when `LEO_GPU_CAPTURE` is unset, empty or `0`.
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Option<Request>> {
        match get(ENV_ON).as_deref() {
            None | Some("") | Some("0") => {
                // A limit without the opt-in is a mistake, not a quiet no-op.
                for k in [ENV_RANK, ENV_MAX_ROWS, ENV_MAX_CTX] {
                    ensure!(get(k).is_none(), "{k} is set but {ENV_ON} is not 1");
                }
                return Ok(None);
            }
            Some("1") => {}
            Some(other) => bail!("{ENV_ON}={other:?}: want 1 (on) or unset"),
        }
        let number = |name: &str, default: usize, ceiling: usize| -> Result<usize> {
            let Some(v) = get(name) else {
                return Ok(default);
            };
            let n: usize = v
                .parse()
                .with_context(|| format!("{name}={v:?}: want a number"))?;
            ensure!(
                (1..=ceiling).contains(&n),
                "{name}={n}: want 1..={ceiling} (the hard ceiling of a capture)"
            );
            Ok(n)
        };
        let rank = get(ENV_RANK).with_context(|| {
            format!("{ENV_ON}=1 needs {ENV_RANK}=<rank>: the capture never takes an implicit rank")
        })?;
        let rank = rank
            .parse()
            .with_context(|| format!("{ENV_RANK}={rank:?}: want a rank number"))?;
        Ok(Some(Request {
            rank,
            max_rows: number(ENV_MAX_ROWS, DEFAULT_MAX_ROWS, CEILING_ROWS)?,
            max_ctx: number(ENV_MAX_CTX, DEFAULT_MAX_CTX, CEILING_CTX)?,
        }))
    }

    /// Refuses an iteration over the limits (`rows` rows on a context of `ctx` tokens).
    pub fn check_shape(&self, rows: usize, ctx: usize) -> Result<()> {
        ensure!(
            rows <= self.max_rows,
            "{rows} rows exceed the capture limit {} ({ENV_MAX_ROWS}, at most {CEILING_ROWS})",
            self.max_rows
        );
        ensure!(
            ctx <= self.max_ctx,
            "context {ctx} exceeds the capture limit {} ({ENV_MAX_CTX}, at most {CEILING_CTX})",
            self.max_ctx
        );
        Ok(())
    }
}

/// Why a capture cannot start in this process (`None`: it can): Metal needs `MTL_CAPTURE_ENABLED=1` from the
/// process start and a capture manager that supports trace documents.
pub fn unsupported() -> Option<String> {
    let why = tp::gpu_capture_unsupported();
    (!why.is_empty()).then_some(why)
}

/// Creates the private capture directory `name` (mode 0700, never an existing path) inside `run_dir` and returns the
/// path of the not yet existing trace `<name>/capture.gputrace` for [`Capture::start`]. `run_dir` must be an existing
/// directory (not a symlink) whose resolved path lies under one of `roots`; `name` is one plain path component.
pub fn private_output(run_dir: &Path, roots: &[PathBuf], name: &str) -> Result<PathBuf> {
    use std::os::unix::fs::DirBuilderExt;
    ensure!(
        !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\', '\0']),
        "capture directory name {name:?} is not one plain component"
    );
    ensure!(
        run_dir.is_absolute(),
        "capture run dir {} is not absolute",
        run_dir.display()
    );
    let meta = std::fs::symlink_metadata(run_dir)
        .with_context(|| format!("capture run dir {}", run_dir.display()))?;
    ensure!(
        meta.is_dir(),
        "capture run dir {} is a symlink or not a directory",
        run_dir.display()
    );
    let real = run_dir.canonicalize()?;
    ensure!(
        roots
            .iter()
            .filter_map(|r| r.canonicalize().ok())
            .any(|r| real.starts_with(r)),
        "capture run dir {} is outside the allowed roots {:?}",
        run_dir.display(),
        roots
    );
    let dir = real.join(name);
    // `create` fails on any existing path, a symlink included: nothing is reused or overwritten.
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&dir)
        .with_context(|| format!("creating capture dir {} (never reused)", dir.display()))?;
    Ok(dir.join("capture.gputrace"))
}

/// A running capture. [`Capture::finish`] waits for the GPU and writes the trace; dropping it (an error, a panic)
/// stops the capture too, so no path leaves one running.
#[must_use]
pub struct Capture {
    path: PathBuf,
    active: bool,
}

impl Capture {
    /// Starts capturing the GPU queue into `path` (absolute, not existing). Run it after the warm-up, with no
    /// unevaluated work queued that should stay out of the trace.
    pub fn start(path: &Path) -> Result<Capture> {
        if let Some(why) = unsupported() {
            bail!("GPU capture unsupported: {why}");
        }
        ensure!(
            path.is_absolute(),
            "capture path {} is not absolute",
            path.display()
        );
        ensure!(
            std::fs::symlink_metadata(path).is_err(),
            "capture path {} exists; never overwritten",
            path.display()
        );
        let p = path.to_str().context("capture path is not UTF-8")?;
        tp::gpu_capture_start(p).context("starting the GPU capture")?;
        Ok(Capture {
            path: path.to_owned(),
            active: true,
        })
    }

    /// Waits until the queued GPU work (and the CPU stream's collectives) finished, then stops the capture, so the
    /// trace holds the whole iteration. Returns the trace path.
    pub fn finish(mut self) -> Result<PathBuf> {
        let synced = crate::synchronize();
        self.active = false;
        let stopped = tp::gpu_capture_stop().context("stopping the GPU capture");
        synced?;
        stopped?;
        Ok(self.path.clone())
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        if self.active {
            // An error or panic on the way: still end the capture; failures here have nobody to tell.
            let _ = crate::synchronize();
            let _ = tp::gpu_capture_stop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string())
        }
    }

    #[test]
    fn off_by_default() {
        for pairs in [vec![], vec![(ENV_ON, "0")], vec![(ENV_ON, "")]] {
            assert_eq!(Request::from_lookup(env(&pairs)).unwrap(), None);
        }
    }

    #[test]
    fn invalid_requests_are_errors_not_quiet_no_ops() {
        for bad in ["true", "01", "yes", "2", "1 "] {
            assert!(
                Request::from_lookup(env(&[(ENV_ON, bad)])).is_err(),
                "{bad:?}"
            );
        }
        // a limit supplied without the opt-in is not dropped silently
        assert!(Request::from_lookup(env(&[(ENV_MAX_ROWS, "2")])).is_err());
        assert!(Request::from_lookup(env(&[(ENV_RANK, "0")])).is_err());
        assert!(Request::from_lookup(env(&[(ENV_ON, "0"), (ENV_MAX_CTX, "512")])).is_err());
        // the rank is required and a number
        assert!(Request::from_lookup(env(&[(ENV_ON, "1")])).is_err());
        for bad in ["", "all", "-1", "0 "] {
            assert!(
                Request::from_lookup(env(&[(ENV_ON, "1"), (ENV_RANK, bad)])).is_err(),
                "{bad:?}"
            );
        }
        let r = Request::from_lookup(env(&[(ENV_ON, "1"), (ENV_RANK, "1")]))
            .unwrap()
            .unwrap();
        assert_eq!(
            r,
            Request {
                rank: 1,
                max_rows: DEFAULT_MAX_ROWS,
                max_ctx: DEFAULT_MAX_CTX
            }
        );
    }

    #[test]
    fn limits_are_bounded() {
        let with = |k: &'static str, v: &'static str| {
            Request::from_lookup(env(&[(ENV_ON, "1"), (ENV_RANK, "0"), (k, v)]))
        };
        assert_eq!(with(ENV_MAX_ROWS, "8").unwrap().unwrap().max_rows, 8);
        assert_eq!(with(ENV_MAX_CTX, "4096").unwrap().unwrap().max_ctx, 4096);
        for (k, v) in [
            (ENV_MAX_ROWS, "9"),
            (ENV_MAX_ROWS, "0"),
            (ENV_MAX_CTX, "4097"),
            (ENV_MAX_CTX, "big"),
        ] {
            assert!(with(k, v).is_err(), "{k}={v}");
        }
        let r = with(ENV_MAX_ROWS, "2").unwrap().unwrap();
        assert!(r.check_shape(2, DEFAULT_MAX_CTX).is_ok());
        assert!(r.check_shape(3, 16).is_err());
        assert!(r.check_shape(1, DEFAULT_MAX_CTX + 1).is_err());
    }

    #[test]
    fn output_is_private_new_and_inside_the_roots() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("runs");
        let run = root.join("r1");
        std::fs::create_dir_all(&run).unwrap();
        let roots = [root.clone()];

        let out = private_output(&run, &roots, "gpu-capture-rank0").unwrap();
        let dir = out.parent().unwrap();
        assert!(out.ends_with("gpu-capture-rank0/capture.gputrace") && !out.exists());
        assert_eq!(
            std::fs::metadata(dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        // never reused
        assert!(private_output(&run, &roots, "gpu-capture-rank0").is_err());
        // bad names
        for bad in ["", ".", "..", "a/b", "../x"] {
            assert!(private_output(&run, &roots, bad).is_err(), "{bad:?}");
        }
        // a symlink at the target, a symlinked run dir, a dir outside the roots, a relative path
        let outside = tmp.path().join("outside");
        std::fs::create_dir(&outside).unwrap();
        symlink(&outside, run.join("link")).unwrap();
        assert!(private_output(&run, &roots, "link").is_err());
        symlink(&run, root.join("runlink")).unwrap();
        assert!(private_output(&root.join("runlink"), &roots, "x").is_err());
        assert!(private_output(&outside, &roots, "x").is_err());
        assert!(private_output(Path::new("runs/r1"), &roots, "x").is_err());
        assert!(private_output(&root.join("missing"), &roots, "x").is_err());
    }

    /// Without `MTL_CAPTURE_ENABLED=1` a capture is refused with a reason, before anything is created or started.
    #[test]
    fn unsupported_process_refuses_cleanly() {
        if std::env::var(ENV_METAL).is_ok_and(|v| v == "1") {
            return; // the supported path is `real_capture_writes_a_trace`
        }
        let why = unsupported().expect("no capture without MTL_CAPTURE_ENABLED=1");
        assert!(why.contains(ENV_METAL), "{why}");
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("capture.gputrace");
        let err = Capture::start(&path).err().expect("refused");
        assert!(format!("{err:#}").contains("unsupported"), "{err:#}");
        assert!(!path.exists());
    }

    /// One tiny evaluation inside a capture writes a trace. Run with `MTL_CAPTURE_ENABLED=1` (the trace holds the
    /// test's buffers; it is created under a temp dir and removed with it).
    #[test]
    #[ignore = "needs MTL_CAPTURE_ENABLED=1 in the environment and the GPU"]
    fn real_capture_writes_a_trace() {
        use crate::{Array, eval, ops};
        let _gpu = crate::test::gpu_lock();
        let tmp = tempfile::tempdir().unwrap();
        let out = private_output(tmp.path(), &[tmp.path().to_owned()], "cap").unwrap();
        let a = Array::from_slice(&[1.0f32, 2.0, 3.0], &[3]);
        eval(&[&ops::add(&a, &a).unwrap()]).unwrap(); // warm-up
        let cap = Capture::start(&out).unwrap();
        let b = ops::multiply(&a, &a).unwrap();
        eval(&[&b]).unwrap();
        assert_eq!(cap.finish().unwrap(), out);
        assert!(out.exists(), "no trace at {}", out.display());
        // a dropped guard stops the capture too: a second one can start
        let again = out.with_file_name("again.gputrace");
        drop(Capture::start(&again).unwrap());
        assert!(Capture::start(&out.with_file_name("third.gputrace")).is_ok());
    }
}
