//! The environment of a test process on the remote host. Locally a test runs with cargo's recorded environment
//! verbatim; remotely only an allowlist of it crosses, with paths into the workspace remapped into the staged tree:
//! - kept: cargo's package variables (`CARGO_PKG_*`, `CARGO_CRATE_NAME`, `CARGO_BIN_NAME`, `CARGO_PRIMARY_PACKAGE`,
//!   and `CARGO_MANIFEST_DIR`, `CARGO_MANIFEST_PATH` remapped; `CARGO_TARGET_TMPDIR` to the run's own tmp dir),
//!   `RUST_BACKTRACE`, `RUST_MIN_STACK`, `RUST_TEST_THREADS`, `LEO_GPU_LOCK_TIMEOUT`;
//! - test overrides (every other `LEO_*` variable, e.g. `LEO_TOKENIZER_JSON`): reproduced, a path into the workspace
//!   remapped; one that names a path outside the workspace cannot be reproduced there, and keeps the executable on this
//!   host (the caller pins it, naming the variable);
//! - set: `XDG_DATA_HOME=<rev>/xdg` (the staged fixture links), `LEO_SOURCE_ROOT=<rev>/tree`;
//! - dropped: everything else (HOME, PATH, TMPDIR, XDG_*, DYLD_*), and the per-host variables: the lock markers, the
//!   lease, `LEO_CHECK_*`, `LEO_CONFIG` and the memory test hook (`LEO_TEST_MEM_AVAILABLE_BYTES`). The remote runner
//!   keeps its own HOME, PATH, XDG_STATE_HOME, lease and memory hook, and no other `LEO_*` of its own
//!   ([`remote_base`]), so both hosts' tests see the same overrides.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const KEEP: [&str; 4] = [
    "RUST_BACKTRACE",
    "RUST_MIN_STACK",
    "RUST_TEST_THREADS",
    "LEO_GPU_LOCK_TIMEOUT",
];
const KEEP_CARGO: [&str; 3] = [
    "CARGO_CRATE_NAME",
    "CARGO_BIN_NAME",
    "CARGO_PRIMARY_PACKAGE",
];
const REMAP: [&str; 2] = ["CARGO_MANIFEST_DIR", "CARGO_MANIFEST_PATH"];
/// Per-host `LEO_*` variables: never carried to the other host.
const PER_HOST: [&str; 8] = [
    "LEO_TIMED_LOCK",
    "LEO_TIMED_LOCK_FD",
    "LEO_GPU_LOCK",
    "LEO_GPU_LOCK_FD",
    "LEO_GPU_SLOTS",
    "LEO_SOURCE_ROOT",
    "LEO_CONFIG",
    "LEO_TEST_MEM_AVAILABLE_BYTES",
];

fn per_host(k: &str) -> bool {
    PER_HOST.contains(&k) || k.starts_with("LEO_CHECK_") || k.starts_with("LEO_LEASE")
}

/// `p` (under one of the workspace `roots`) as the same path under `tree`.
pub fn remap(p: &Path, roots: &[PathBuf], tree: &Path) -> Result<PathBuf, String> {
    for r in roots {
        if let Ok(rel) = p.strip_prefix(r) {
            if rel
                .components()
                .any(|c| !matches!(c, std::path::Component::Normal(_)))
            {
                break;
            }
            return Ok(tree.join(rel));
        }
    }
    Err(format!("{} is outside the workspace", p.display()))
}

/// The remote environment and working directory of a test process cargo ran with `env` in `cwd`, for the staged
/// revision root `rev` (its tree in `<rev>/tree`) and the run's tmp dir `tmp`.
pub fn remote_env(
    env: &BTreeMap<String, String>,
    cwd: &Path,
    roots: &[PathBuf],
    rev: &Path,
    tmp: &Path,
) -> Result<(BTreeMap<String, String>, PathBuf), String> {
    if !env.contains_key("CARGO_MANIFEST_DIR") {
        return Err("cargo set no CARGO_MANIFEST_DIR".into());
    }
    runner_env(env, cwd, roots, rev, tmp)
}

/// Also used before nextest itself sets the Cargo package variables.
pub(crate) fn runner_env(
    env: &BTreeMap<String, String>,
    cwd: &Path,
    roots: &[PathBuf],
    rev: &Path,
    tmp: &Path,
) -> Result<(BTreeMap<String, String>, PathBuf), String> {
    let tree = rev.join("tree");
    let mut out = BTreeMap::new();
    for (k, v) in env {
        if KEEP.contains(&k.as_str())
            || KEEP_CARGO.contains(&k.as_str())
            || k.starts_with("CARGO_PKG_")
        {
            out.insert(k.clone(), v.clone());
        } else if REMAP.contains(&k.as_str()) {
            let p = remap(Path::new(v), roots, &tree).map_err(|e| format!("{k}: {e}"))?;
            out.insert(k.clone(), p.to_string_lossy().into_owned());
        } else if k == "CARGO_TARGET_TMPDIR" {
            out.insert(k.clone(), tmp.to_string_lossy().into_owned());
        } else if k.starts_with("LEO_") && !per_host(k) {
            let v = if v.starts_with('/') {
                remap(Path::new(v), roots, &tree)
                    .map_err(|_| format!("{k}={v} names a path outside the workspace: it cannot be reproduced there"))?
                    .to_string_lossy()
                    .into_owned()
            } else {
                v.clone()
            };
            out.insert(k.clone(), v);
        }
    }
    out.insert(
        "XDG_DATA_HOME".into(),
        rev.join("xdg").to_string_lossy().into_owned(),
    );
    out.insert(
        leo_paths::SOURCE_ROOT_ENV.into(),
        tree.to_string_lossy().into_owned(),
    );
    let cwd = remap(cwd, roots, &tree).map_err(|e| format!("the working directory: {e}"))?;
    Ok((out, cwd))
}

/// The variables of the remote runner's own environment its test processes inherit: all but the ones the plan's
/// environment sets, those that would point a test at this host's tree, data or loader, and every `LEO_*` but the
/// lease and the memory hook (the plan carries the test overrides).
pub fn remote_base(own: impl Iterator<Item = (String, String)>) -> BTreeMap<String, String> {
    own.filter(|(k, _)| {
        k != "XDG_DATA_HOME"
            && !k.starts_with("DYLD_")
            && !k.starts_with("CARGO")
            && (!k.starts_with("LEO_")
                || k.starts_with("LEO_LEASE")
                || k == "LEO_TEST_MEM_AVAILABLE_BYTES")
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowlist_and_remap() {
        let env: BTreeMap<String, String> = [
            ("CARGO_MANIFEST_DIR", "/w/crates/m"),
            ("CARGO_MANIFEST_PATH", "/w/crates/m/Cargo.toml"),
            ("CARGO_PKG_NAME", "m"),
            ("CARGO_TARGET_TMPDIR", "/w/target/tmp"),
            ("CARGO", "/x/cargo"),
            (
                "CARGO_TARGET_AARCH64_APPLE_DARWIN_RUNNER",
                "/w/tools/runner",
            ),
            ("HOME", "/h"),
            ("PATH", "/bin"),
            ("TMPDIR", "/t"),
            ("XDG_DATA_HOME", "/d"),
            ("DYLD_FALLBACK_LIBRARY_PATH", "/w/target/debug"),
            ("LEO_TIMED_LOCK", "held"),
            ("LEO_TIMED_LOCK_FD", "8"),
            ("LEO_GPU_LOCK_FD", "9"),
            ("LEO_GPU_SLOTS", "3"),
            ("LEO_TEST_MEM_AVAILABLE_BYTES", "1"),
            ("RUST_BACKTRACE", "1"),
            ("LEO_GPU_LOCK_TIMEOUT", "60"),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        let (e, cwd) = remote_env(
            &env,
            Path::new("/w/crates/m"),
            &[PathBuf::from("/w")],
            Path::new("/r/rev/k"),
            Path::new("/r/t"),
        )
        .unwrap();
        assert_eq!(cwd, PathBuf::from("/r/rev/k/tree/crates/m"));
        let want: BTreeMap<String, String> = [
            ("CARGO_MANIFEST_DIR", "/r/rev/k/tree/crates/m"),
            ("CARGO_MANIFEST_PATH", "/r/rev/k/tree/crates/m/Cargo.toml"),
            ("CARGO_PKG_NAME", "m"),
            ("CARGO_TARGET_TMPDIR", "/r/t"),
            ("RUST_BACKTRACE", "1"),
            ("LEO_GPU_LOCK_TIMEOUT", "60"),
            ("XDG_DATA_HOME", "/r/rev/k/xdg"),
            ("LEO_SOURCE_ROOT", "/r/rev/k/tree"),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        assert_eq!(e, want);
    }

    #[test]
    fn paths_outside_the_workspace_refuse() {
        let env: BTreeMap<String, String> =
            [("CARGO_MANIFEST_DIR".to_string(), "/elsewhere/m".to_string())].into();
        let r = remote_env(
            &env,
            Path::new("/w"),
            &[PathBuf::from("/w")],
            Path::new("/r"),
            Path::new("/t"),
        );
        assert!(r.unwrap_err().contains("outside the workspace"));
        assert!(
            remap(
                Path::new("/w/../etc"),
                &[PathBuf::from("/w")],
                Path::new("/t")
            )
            .is_err()
        );
        assert!(
            remote_env(
                &BTreeMap::new(),
                Path::new("/w"),
                &[PathBuf::from("/w")],
                Path::new("/r"),
                Path::new("/t")
            )
            .is_err()
        );
    }

    #[test]
    fn the_runner_keeps_its_own_home_path_and_lease() {
        let own = [
            ("HOME", "/a"),
            ("PATH", "/bin"),
            ("LEO_LEASE", "x"),
            ("LEO_GPU_LOCK_FD", "10"),
            ("LEO_GPU_SLOTS", "3"),
            ("XDG_DATA_HOME", "/d"),
            ("DYLD_X", "y"),
            ("LEO_TOKENIZER_JSON", "/a/own.json"),
            ("LEO_TEST_MEM_AVAILABLE_BYTES", "1"),
        ];
        let b = remote_base(own.iter().map(|(k, v)| (k.to_string(), v.to_string())));
        assert_eq!(
            b.keys().collect::<Vec<_>>(),
            ["HOME", "LEO_LEASE", "LEO_TEST_MEM_AVAILABLE_BYTES", "PATH"]
        );
    }

    #[test]
    fn test_overrides_cross_remapped_or_refuse() {
        let env = |v: &str| -> BTreeMap<String, String> {
            [
                ("CARGO_MANIFEST_DIR", "/w/m"),
                ("LEO_TOKENIZER_JSON", v),
                ("LEO_SOME_FLAG", "1"),
            ]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
        };
        let roots = [PathBuf::from("/w")];
        let (e, _) = remote_env(
            &env("/w/tests/tok.json"),
            Path::new("/w/m"),
            &roots,
            Path::new("/r"),
            Path::new("/t"),
        )
        .unwrap();
        assert_eq!(e["LEO_TOKENIZER_JSON"], "/r/tree/tests/tok.json");
        assert_eq!(e["LEO_SOME_FLAG"], "1");
        let err = remote_env(
            &env("/elsewhere/tok.json"),
            Path::new("/w/m"),
            &roots,
            Path::new("/r"),
            Path::new("/t"),
        )
        .unwrap_err();
        assert!(
            err.contains("LEO_TOKENIZER_JSON=/elsewhere/tok.json"),
            "{err}"
        );
    }
}
