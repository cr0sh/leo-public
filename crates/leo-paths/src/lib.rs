//! Where Leo keeps its files, by the XDG base directory rules:
//!
//! | what   | where                                                                            |
//! |--------|----------------------------------------------------------------------------------|
//! | config | `$LEO_CONFIG` if set, else `${XDG_CONFIG_HOME:-~/.config}/leo/leo.toml`; `clickhouse-password` sits beside it |
//! | data   | `${XDG_DATA_HOME:-~/.local/share}/leo/`: reference bundles `<kind>/<sha>/`, the reduced model `models/dsv41-reduced/tp2-random/`, the model metadata `models/flash-1017/`, the test draft `models/test-draft/`, `workloads/`, `prefix-cache/`, `shm/manifest-*.tsv` |
//! | state  | `${XDG_STATE_HOME:-~/.local/state}/leo/`: `runs/`, `launch.json`, `service.json`, `quiet.json`, `install.txt`, the guarded names `lock` and `dfly2-lock`, `gpu.lock`, `timed.lock` |
//! | cache  | `${XDG_CACHE_HOME:-~/.cache}/leo/` (build.rs's MLX build and downloads)          |
//!
//! An XDG variable counts only when it is set, non-empty and absolute (the XDG spec ignores relative ones);
//! otherwise the `$HOME` default applies. `$LEO_CONFIG` counts when set and non-empty, as given (a relative path
//! is relative to the working directory). No path function creates a directory.
//!
//! [`Paths::from_lookup`] resolves over any environment (tests, a remote host's values); the free functions
//! resolve over this process's environment. [`sh`] has the same rule as shell words for scripts that run on
//! another host before its paths are known.
//!
//! What else the tools share about their hosts: [`config`] (leo.toml's `[[hosts]]` and `lock_host`), [`install`] (the
//! sync record) and [`host`] (signals, ssh, atomic writes, process and host facts, UTC dates).

use std::ffi::OsString;
use std::fmt;
use std::path::{Path, PathBuf};

pub mod config;
pub mod host;
pub mod install;

/// Overrides the config file's path.
pub const CONFIG_ENV: &str = "LEO_CONFIG";
/// The launcher's (the lock host's) `$HOME`, which `leoctl run|serve` give the ranks: rank 0 reads leo.toml's
/// `hf_snapshot` against it as `leoctl hold` does ([`under_home`]).
pub const LOCK_HOST_HOME_ENV: &str = "LEO_LOCK_HOST_HOME";
/// The launcher's working directory, for a relative path of the same kind ([`LOCK_HOST_HOME_ENV`]).
pub const LOCK_HOST_CWD_ENV: &str = "LEO_LOCK_HOST_CWD";

/// Overrides the source tree root that [`source_root`] returns: the directory holding `tests/`, `kernels/` and
/// `crates/`. Only for running test binaries from a staged copy of the tree; unset, the tree they were built from.
pub const SOURCE_ROOT_ENV: &str = "LEO_SOURCE_ROOT";

/// The source tree the tests read (`tests/refs.lock`, `kernels/`, `crates/*/tests/fixtures`, ...): the value of
/// `$LEO_SOURCE_ROOT` when it is set and absolute (a relative or empty one is ignored, as for the XDG variables),
/// else the tree this crate was compiled in, `<crate dir>/../..`. For test code, so a test binary built on one
/// host can run against a staged tree on another.
pub fn source_root() -> PathBuf {
    source_root_from(std::env::var_os(SOURCE_ROOT_ENV))
}

/// [`source_root`] over `value`, the variable's value (None when unset).
fn source_root_from(value: Option<OsString>) -> PathBuf {
    match value.map(PathBuf::from) {
        Some(p) if p.is_absolute() => p,
        _ => PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")),
    }
}

/// The data-relative dirs the tests read, which a staged run must provide (each is what one accessor returns
/// below `<data>`, in this order): [`Paths::reduced_model`], [`Paths::model_meta`], [`Paths::test_draft`]. The
/// accessors build on these constants, so the list cannot drift.
pub const TEST_FIXTURES: &[&str] = &[REDUCED_MODEL, MODEL_META, TEST_DRAFT];
const REDUCED_MODEL: &str = "models/dsv41-reduced/tp2-random";
const MODEL_META: &str = "models/flash-1017";
const TEST_DRAFT: &str = "models/test-draft";

/// Every XDG base directory variable Leo reads, with its `$HOME`-relative default.
const CONFIG_HOME: (&str, &str) = ("XDG_CONFIG_HOME", ".config");
const DATA_HOME: (&str, &str) = ("XDG_DATA_HOME", ".local/share");
const STATE_HOME: (&str, &str) = ("XDG_STATE_HOME", ".local/state");
const CACHE_HOME: (&str, &str) = ("XDG_CACHE_HOME", ".cache");

/// A default needed `$HOME`, which is unset or empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HomeUnset;

impl fmt::Display for HomeUnset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HOME is not set (Leo's config, data and state dirs default under it)")
    }
}

impl std::error::Error for HomeUnset {}

/// Leo's resolved directories.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Paths {
    config_file: PathBuf,
    data: PathBuf,
    state: PathBuf,
    cache: PathBuf,
}

impl Paths {
    /// From this process's environment.
    pub fn from_env() -> Result<Paths, HomeUnset> {
        Self::from_lookup(|k| std::env::var_os(k))
    }

    /// From the environment `get` describes (`get(name)` is the variable's value, None when unset).
    pub fn from_lookup(get: impl Fn(&str) -> Option<OsString>) -> Result<Paths, HomeUnset> {
        let set = |k: &str| get(k).filter(|v| !v.is_empty());
        let home = set("HOME").map(PathBuf::from);
        let base = |(var, default): (&str, &str)| -> Result<PathBuf, HomeUnset> {
            match set(var).map(PathBuf::from) {
                Some(p) if p.is_absolute() => Ok(p.join("leo")),
                _ => Ok(home.as_ref().ok_or(HomeUnset)?.join(default).join("leo")),
            }
        };
        let config_file = match set(CONFIG_ENV) {
            Some(p) => PathBuf::from(p),
            None => base(CONFIG_HOME)?.join("leo.toml"),
        };
        Ok(Paths {
            config_file,
            data: base(DATA_HOME)?,
            state: base(STATE_HOME)?,
            cache: base(CACHE_HOME)?,
        })
    }

    /// The config file (`leo.toml`).
    pub fn config_file(&self) -> &Path {
        &self.config_file
    }

    /// The config file's directory (`.` for a bare file name in `$LEO_CONFIG`).
    pub fn config_dir(&self) -> &Path {
        match self.config_file.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        }
    }

    /// ClickHouse's password file, beside the config (`clickhouse-password`, mode 0600).
    pub fn clickhouse_password(&self) -> PathBuf {
        self.config_dir().join("clickhouse-password")
    }

    /// `<data>/leo`.
    pub fn data_dir(&self) -> &Path {
        &self.data
    }

    /// `<state>/leo`.
    pub fn state_dir(&self) -> &Path {
        &self.state
    }

    /// `<cache>/leo`.
    pub fn cache_dir(&self) -> &Path {
        &self.cache
    }

    /// A reference bundle, `<data>/<kind>/<sha>` (the kinds and shas of `tests/refs.lock`).
    pub fn bundle(&self, kind: &str, sha: &str) -> PathBuf {
        self.data.join(kind).join(sha)
    }

    /// The prefix cache's SSD tier root, `<data>/prefix-cache`.
    pub fn prefix_cache_dir(&self) -> PathBuf {
        self.data.join("prefix-cache")
    }

    /// The weight segment's manifests, `<data>/shm`.
    pub fn shm_data_dir(&self) -> PathBuf {
        self.data.join("shm")
    }

    /// The reduced model the one-Mac tests and references use, `<data>/models/dsv41-reduced/tp2-random`.
    pub fn reduced_model(&self) -> PathBuf {
        self.data.join(REDUCED_MODEL)
    }

    /// The real model's metadata dir the tests read (config.json, tokenizer.json, the safetensors index; no
    /// weights needed), `<data>/models/flash-1017`.
    pub fn model_meta(&self) -> PathBuf {
        self.data.join(MODEL_META)
    }

    /// The model dir with the DSpark draft stages the one-Mac DSpark tests load (rank 1's split),
    /// `<data>/models/test-draft`.
    pub fn test_draft(&self) -> PathBuf {
        self.data.join(TEST_DRAFT)
    }

    /// Run directories, `<state>/runs`.
    pub fn runs_dir(&self) -> PathBuf {
        self.state.join("runs")
    }

    /// The GPU test lock (a flock), `<state>/gpu.lock`.
    pub fn gpu_lock(&self) -> PathBuf {
        self.state.join("gpu.lock")
    }

    /// The timed-run lock (a flock), `<state>/timed.lock`; its gate is `timed.lock.gate`.
    pub fn timed_lock(&self) -> PathBuf {
        self.state.join("timed.lock")
    }

    /// `leoctl quiet`'s override file, `<state>/quiet.json`.
    pub fn quiet_override(&self) -> PathBuf {
        self.state.join("quiet.json")
    }

    /// `leoctl sync`'s record of this host's install, `<state>/install.txt`.
    pub fn install_record(&self) -> PathBuf {
        self.state.join("install.txt")
    }

    /// The latest launch's status, `<state>/launch.json`.
    pub fn launch_status(&self) -> PathBuf {
        self.state.join("launch.json")
    }

    /// The service's status, `<state>/service.json`.
    pub fn service_status(&self) -> PathBuf {
        self.state.join("service.json")
    }
}

/// This process's paths. Panics when a default needs `$HOME` and it is unset ([`Paths::from_env`] returns that
/// as an error instead).
pub fn paths() -> Paths {
    Paths::from_env().unwrap_or_else(|e| panic!("{e}"))
}

macro_rules! from_env {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {$(
        $(#[$doc])*
        ///
        /// Over this process's environment; panics as [`paths`] does.
        pub fn $name() -> PathBuf {
            paths().$name().to_path_buf()
        }
    )*};
}

from_env!(
    /// [`Paths::config_file`].
    config_file,
    /// [`Paths::clickhouse_password`].
    clickhouse_password,
    /// [`Paths::cache_dir`].
    cache_dir,
    /// [`Paths::prefix_cache_dir`].
    prefix_cache_dir,
    /// [`Paths::reduced_model`].
    reduced_model,
    /// [`Paths::model_meta`].
    model_meta,
    /// [`Paths::test_draft`].
    test_draft,
    /// [`Paths::runs_dir`].
    runs_dir,
    /// [`Paths::gpu_lock`].
    gpu_lock,
    /// [`Paths::timed_lock`].
    timed_lock,
    /// [`Paths::quiet_override`].
    quiet_override,
    /// [`Paths::launch_status`].
    launch_status,
    /// [`Paths::service_status`].
    service_status,
);

/// A leo.toml path as the lock host reads it for a path that lives under every host's home (`leoctl hold`'s model
/// dir and HF snapshot): a leading `~` is `home`, a relative path is taken from `cwd`, and the result must lie strictly
/// under `home`, with no `.` or `..`. Returns the absolute path and the part below `home`, which every other host takes
/// under its own home (rank 0 loads the vision encoder from leo.toml's `hf_snapshot` so, with the lock host's `home`
/// and the launcher's `cwd`). `what` names the path in errors.
pub fn under_home(
    p: &Path,
    home: &Path,
    cwd: &Path,
    what: &str,
) -> Result<(PathBuf, String), String> {
    let p = match p.strip_prefix("~") {
        Ok(rest) => home.join(rest),
        Err(_) => p.to_path_buf(),
    };
    let abs = if p.is_absolute() { p } else { cwd.join(p) };
    if abs.components().any(|c| {
        matches!(
            c,
            std::path::Component::ParentDir | std::path::Component::CurDir
        )
    }) {
        return Err(format!("{what} {}: no . or .. please", abs.display()));
    }
    let rel = abs
        .strip_prefix(home)
        .ok()
        .map(|r| r.to_string_lossy().into_owned())
        .filter(|r| !r.is_empty())
        .ok_or_else(|| {
            format!(
                "{what} {} is not under $HOME ({}): host-a gets the same path under its own home",
                abs.display(),
                home.display()
            )
        })?;
    Ok((abs, rel))
}

/// The same rule as shell words (POSIX sh, bash and zsh), for scripts run on another host whose environment
/// is not known here. Each constant is one double-quoted word that expands to the directory, e.g.
/// `d=` + [`sh::STATE_DIR`] or `mkdir -p ` + [`sh::DATA_DIR`]; [`sh::join`] appends a relative path inside
/// the quotes.
pub mod sh {
    /// `$LEO_CONFIG` if non-empty, else `${XDG_CONFIG_HOME}`'s rule, then `/leo/leo.toml`.
    pub const CONFIG_FILE: &str = concat!(
        "\"$(if [ -n \"${LEO_CONFIG-}\" ]; then printf %s \"$LEO_CONFIG\"; ",
        "else case \"${XDG_CONFIG_HOME-}\" in (/*) printf %s \"$XDG_CONFIG_HOME\";; ",
        "(*) printf %s \"$HOME/.config\";; esac; printf /leo/leo.toml; fi)\""
    );
    /// `${XDG_DATA_HOME}`'s rule, then `/leo`.
    pub const DATA_DIR: &str = concat!(
        "\"$(case \"${XDG_DATA_HOME-}\" in (/*) printf %s \"$XDG_DATA_HOME\";; ",
        "(*) printf %s \"$HOME/.local/share\";; esac)/leo\""
    );
    /// `${XDG_STATE_HOME}`'s rule, then `/leo`.
    pub const STATE_DIR: &str = concat!(
        "\"$(case \"${XDG_STATE_HOME-}\" in (/*) printf %s \"$XDG_STATE_HOME\";; ",
        "(*) printf %s \"$HOME/.local/state\";; esac)/leo\""
    );
    /// `${XDG_CACHE_HOME}`'s rule, then `/leo`.
    pub const CACHE_DIR: &str = concat!(
        "\"$(case \"${XDG_CACHE_HOME-}\" in (/*) printf %s \"$XDG_CACHE_HOME\";; ",
        "(*) printf %s \"$HOME/.cache\";; esac)/leo\""
    );

    /// `form` (one of this module's words) with `/rel` appended inside its quotes, e.g.
    /// `join(STATE_DIR, "install.txt")`. Panics unless `rel` is a plain relative path (`[A-Za-z0-9._/-]`, not
    /// starting with `/`), so it needs no quoting.
    pub fn join(form: &str, rel: &str) -> String {
        assert!(
            !rel.is_empty()
                && !rel.starts_with('/')
                && rel
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._/-".contains(&b)),
            "leo_paths::sh::join: {rel:?} is not a plain relative path"
        );
        let body = form
            .strip_suffix('"')
            .expect("leo_paths::sh::join: form is not a double-quoted word");
        format!("{body}/{rel}\"")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::process::Command;

    /// Every accepted form of a lock-host config path gives the part below the lock host's home; others are refused.
    #[test]
    fn under_home_accepts_tilde_absolute_and_relative_forms() {
        let (home, cwd) = (Path::new("/Users/b"), Path::new("/Users/b/work"));
        let rel = |p: &str| under_home(Path::new(p), home, cwd, "x").map(|(_, r)| r);
        assert_eq!(rel("~/snap/s"), Ok("snap/s".into()));
        assert_eq!(rel("/Users/b/snap/s"), Ok("snap/s".into()));
        assert_eq!(rel("snap/s"), Ok("work/snap/s".into()));
        assert_eq!(
            under_home(Path::new("~/s"), home, cwd, "x").unwrap().0,
            Path::new("/Users/b/s")
        );
        for bad in ["/Users/a/snap", "/data/snap", "~", "/Users/b", "~/a/../b"] {
            let e = rel(bad).unwrap_err();
            assert!(e.starts_with("x "), "{bad}: {e}");
        }
    }

    fn resolve(env: &[(&str, &str)]) -> Result<Paths, HomeUnset> {
        let m: HashMap<String, OsString> = env
            .iter()
            .map(|(k, v)| (k.to_string(), OsString::from(v)))
            .collect();
        Paths::from_lookup(|k| m.get(k).cloned())
    }

    #[test]
    fn defaults_under_home() {
        let p = resolve(&[("HOME", "/h")]).unwrap();
        assert_eq!(p.config_file(), Path::new("/h/.config/leo/leo.toml"));
        assert_eq!(p.config_dir(), Path::new("/h/.config/leo"));
        assert_eq!(
            p.clickhouse_password(),
            Path::new("/h/.config/leo/clickhouse-password")
        );
        assert_eq!(p.data_dir(), Path::new("/h/.local/share/leo"));
        assert_eq!(p.state_dir(), Path::new("/h/.local/state/leo"));
        assert_eq!(p.cache_dir(), Path::new("/h/.cache/leo"));
        assert_eq!(p.runs_dir(), Path::new("/h/.local/state/leo/runs"));
        assert_eq!(p.gpu_lock(), Path::new("/h/.local/state/leo/gpu.lock"));
        assert_eq!(p.timed_lock(), Path::new("/h/.local/state/leo/timed.lock"));
        assert_eq!(
            p.quiet_override(),
            Path::new("/h/.local/state/leo/quiet.json")
        );
        assert_eq!(
            p.install_record(),
            Path::new("/h/.local/state/leo/install.txt")
        );
        assert_eq!(
            p.launch_status(),
            Path::new("/h/.local/state/leo/launch.json")
        );
        assert_eq!(
            p.service_status(),
            Path::new("/h/.local/state/leo/service.json")
        );
        assert_eq!(
            p.prefix_cache_dir(),
            Path::new("/h/.local/share/leo/prefix-cache")
        );
        assert_eq!(p.shm_data_dir(), Path::new("/h/.local/share/leo/shm"));
        assert_eq!(
            p.reduced_model(),
            Path::new("/h/.local/share/leo/models/dsv41-reduced/tp2-random")
        );
        assert_eq!(
            p.model_meta(),
            Path::new("/h/.local/share/leo/models/flash-1017")
        );
        assert_eq!(
            p.test_draft(),
            Path::new("/h/.local/share/leo/models/test-draft")
        );
        assert_eq!(
            p.bundle("primer", "abc"),
            Path::new("/h/.local/share/leo/primer/abc")
        );
    }

    #[test]
    fn absolute_xdg_vars_win() {
        let p = resolve(&[
            ("HOME", "/h"),
            ("XDG_CONFIG_HOME", "/c"),
            ("XDG_DATA_HOME", "/d"),
            ("XDG_STATE_HOME", "/s"),
            ("XDG_CACHE_HOME", "/k"),
        ])
        .unwrap();
        assert_eq!(p.config_file(), Path::new("/c/leo/leo.toml"));
        assert_eq!(p.data_dir(), Path::new("/d/leo"));
        assert_eq!(p.state_dir(), Path::new("/s/leo"));
        assert_eq!(p.cache_dir(), Path::new("/k/leo"));
        // HOME is not needed when every variable is set
        let q = resolve(&[
            ("XDG_CONFIG_HOME", "/c"),
            ("XDG_DATA_HOME", "/d"),
            ("XDG_STATE_HOME", "/s"),
            ("XDG_CACHE_HOME", "/k"),
        ])
        .unwrap();
        assert_eq!(p, q);
    }

    #[test]
    fn empty_and_relative_xdg_vars_are_ignored() {
        for v in ["", "rel/dir", "./x", "~/x"] {
            let p = resolve(&[
                ("HOME", "/h"),
                ("XDG_CONFIG_HOME", v),
                ("XDG_DATA_HOME", v),
                ("XDG_STATE_HOME", v),
                ("XDG_CACHE_HOME", v),
            ])
            .unwrap();
            assert_eq!(p, resolve(&[("HOME", "/h")]).unwrap(), "{v:?}");
        }
    }

    #[test]
    fn leo_config_comes_first() {
        let p = resolve(&[
            ("HOME", "/h"),
            ("XDG_CONFIG_HOME", "/c"),
            ("LEO_CONFIG", "/etc/leo/x.toml"),
        ])
        .unwrap();
        assert_eq!(p.config_file(), Path::new("/etc/leo/x.toml"));
        assert_eq!(p.config_dir(), Path::new("/etc/leo"));
        assert_eq!(
            p.clickhouse_password(),
            Path::new("/etc/leo/clickhouse-password")
        );
        // as given, also relative; empty counts as unset
        let p = resolve(&[("HOME", "/h"), ("LEO_CONFIG", "x.toml")]).unwrap();
        assert_eq!(p.config_file(), Path::new("x.toml"));
        assert_eq!(p.config_dir(), Path::new("."));
        let p = resolve(&[("HOME", "/h"), ("LEO_CONFIG", "")]).unwrap();
        assert_eq!(p.config_file(), Path::new("/h/.config/leo/leo.toml"));
    }

    #[test]
    fn home_unset_or_empty_is_an_error() {
        assert_eq!(resolve(&[]), Err(HomeUnset));
        assert_eq!(resolve(&[("HOME", "")]), Err(HomeUnset));
        // one default still needs it
        assert_eq!(
            resolve(&[
                ("LEO_CONFIG", "/x"),
                ("XDG_DATA_HOME", "/d"),
                ("XDG_STATE_HOME", "/s"),
            ]),
            Err(HomeUnset)
        );
    }

    /// What `shell` prints for `form` in exactly `env`.
    fn shell_eval(shell: &str, form: &str, env: &[(&str, &str)]) -> String {
        let out = Command::new(shell)
            .arg("-c")
            .arg(format!("printf %s {form}"))
            .env_clear()
            .envs(env.iter().copied())
            .output()
            .unwrap_or_else(|e| panic!("{shell}: {e}"));
        assert!(out.status.success(), "{shell} {form}: {out:?}");
        String::from_utf8(out.stdout).unwrap()
    }

    /// The shell forms agree with the Rust rule, in sh, bash and zsh, over every case of the unit tests above
    /// (and paths with spaces).
    #[test]
    fn shell_forms_agree() {
        let cases: Vec<Vec<(&str, &str)>> = vec![
            vec![("HOME", "/h")],
            vec![("HOME", "/h o/me")],
            vec![
                ("HOME", "/h"),
                ("XDG_CONFIG_HOME", "/c d"),
                ("XDG_DATA_HOME", "/d"),
                ("XDG_STATE_HOME", "/s"),
                ("XDG_CACHE_HOME", "/k"),
            ],
            vec![
                ("HOME", "/h"),
                ("XDG_CONFIG_HOME", ""),
                ("XDG_DATA_HOME", "rel"),
                ("XDG_STATE_HOME", "./s"),
                ("XDG_CACHE_HOME", "~/k"),
            ],
            vec![("HOME", "/h"), ("LEO_CONFIG", "/e t/c.toml")],
            vec![("HOME", "/h"), ("LEO_CONFIG", "")],
            vec![("HOME", "/h"), ("LEO_CONFIG", "rel.toml")],
        ];
        for shell in ["/bin/sh", "/bin/bash", "/bin/zsh"] {
            if !Path::new(shell).exists() {
                continue;
            }
            for env in &cases {
                let p = resolve(env).unwrap();
                let s = |f: &str| PathBuf::from(shell_eval(shell, f, env));
                assert_eq!(s(sh::CONFIG_FILE), p.config_file(), "{shell} {env:?}");
                assert_eq!(s(sh::DATA_DIR), p.data_dir(), "{shell} {env:?}");
                assert_eq!(s(sh::STATE_DIR), p.state_dir(), "{shell} {env:?}");
                assert_eq!(s(sh::CACHE_DIR), p.cache_dir(), "{shell} {env:?}");
                assert_eq!(
                    s(&sh::join(sh::STATE_DIR, "install.txt")),
                    p.install_record(),
                    "{shell} {env:?}"
                );
                assert_eq!(
                    s(&sh::join(sh::DATA_DIR, "shm/manifest-x.tsv")),
                    p.shm_data_dir().join("manifest-x.tsv"),
                    "{shell} {env:?}"
                );
            }
        }
    }

    #[test]
    fn source_root_override() {
        let default = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
        assert_eq!(source_root_from(None), default);
        assert_eq!(
            source_root_from(Some("/staged/tree".into())),
            Path::new("/staged/tree")
        );
        for v in ["", "rel/tree", "./x"] {
            assert_eq!(source_root_from(Some(v.into())), default, "{v:?}");
        }
        assert!(default.join("tests/refs.lock").is_file());
    }

    #[test]
    fn test_fixtures_match_the_accessors() {
        let p = resolve(&[("HOME", "/h")]).unwrap();
        let data = p.data_dir();
        let got: Vec<PathBuf> = [p.reduced_model(), p.model_meta(), p.test_draft()].into();
        let want: Vec<PathBuf> = TEST_FIXTURES.iter().map(|r| data.join(r)).collect();
        assert_eq!(got, want);
    }

    #[test]
    #[should_panic(expected = "not a plain relative path")]
    fn join_refuses_words_that_need_quoting() {
        sh::join(sh::STATE_DIR, "a b");
    }
}
