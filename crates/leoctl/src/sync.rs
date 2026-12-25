//! `leoctl sync`: copies the installed multicall `leo` and the config to every other host and writes each
//! host's sync record ([`leo_paths::install`]). No workspace or toolchain is needed at sync time.
//!
//! 1. Use the `leo` and relative symlink aliases next to `leoctl` on this Mac's `PATH`. Verify the local
//!    install with `--help`, check the en4 aliases, and hash `leo` and the config.
//! 2. On each other host, use the directory of `command -v leoctl` (or `~/.cargo/bin`) and that host's
//!    config, data and state paths ([`leo_paths::sh`]).
//! 3. Copy `leo` once and the config once, with rsync's checksum comparison and rename-into-place (a
//!    running rank or holder keeps its inode). Check the SHA-256 of each copy.
//! 4. Refresh and verify the adjacent aliases, and run `--help` through them. This also pays the one-time
//!    first-launch cost of a new executable on that host.
//! 5. Only then write each host's record atomically.
//!
//! Exit codes: 0; 5 for a missing en4 alias; 1 for any other failure.

use crate::install::ALIAS_STATUS;
use crate::launch::{Cluster, Config, Res, fail, unix_now};
use crate::out;
use leo_paths::host::{Ssh, sh_quote, utc_iso, write_atomic};
use leo_paths::install::{ALIASES, CONFIG, File, Install, KEYS, LEO};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::ffi::OsStr;
use std::fs;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::UNIX_EPOCH;

pub fn sync() -> i32 {
    let _span = tracing::info_span!("sync").entered();
    sync_result(run_sync(false))
}

fn sync_result(result: Res<()>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(f) => {
            tracing::error!(code = f.code, "[sync] {}", f.msg);
            f.code
        }
    }
}

/// `leoctl sync` under a verified lease that holds every host with timed exclusive.
pub fn sync_leased() -> i32 {
    let _span = tracing::info_span!("sync").entered();
    sync_result(run_sync(true))
}

fn require_sync_scope(hosts: u32, count: usize, timed: leo_lock::Timed) -> Res<()> {
    if hosts != ((1u64 << count) - 1) as u32 || timed != leo_lock::Timed::Exclusive {
        return Err(fail(
            crate::launch::EXIT_REFUSED,
            "sync needs every host with timed exclusive (`leoctl acquire --hosts all --timed exclusive`)",
        ));
    }
    Ok(())
}
fn verify_sync(cl: &mut Cluster) -> Res<String> {
    use crate::{epoch, lease};
    use std::time::{Duration, Instant};

    let refuse = |why: String| fail(lease::EXIT_TRANSITION, why);
    if cl.local != cl.cfg.lock_index() || cl.n() > 32 {
        return Err(refuse(
            "scoped sync must verify on the configured lock host".into(),
        ));
    }
    let adm = lease::layout()
        .map_err(refuse)?
        .admission(cl.n() as u32, cl.local as u32)
        .map_err(refuse)?;
    let a =
        leo_lock::verify(&adm).map_err(|e| refuse(format!("the lease does not verify: {e}")))?;
    require_sync_scope(a.hosts.bits(), cl.n(), a.timed)?;
    // The current config may have changed after acquire. Prove that each destination still reaches the physical
    // host and state directory the grant covers, not just the same numerical host index.
    let topo = adm
        .epoch()
        .journal_topology()
        .map_err(|e| refuse(e.to_string()))?
        .ok_or_else(|| refuse("the journal has no managed topology".into()))?;
    let until = Instant::now() + Duration::from_secs(20);
    epoch::install_records(cl, until)?;
    let hosts: Vec<_> = topo.anchors().map(|a| a.host()).collect();
    crate::install::check_anchors(cl, &hosts)?;
    let mut children = epoch::AnchorChildren::default();
    for want in topo.anchors() {
        let h = want.host() as usize;
        let (lease_dir, _) = want.witness();
        if leo_lock::Layout::new(&cl.installs[h].rec.state).lease_dir() != lease_dir {
            return Err(refuse(format!(
                "{}: its install record names another state directory",
                cl.cfg.hosts[h].name
            )));
        }
        let lock = sh_quote(&lease_dir.join("lease.lock").to_string_lossy());
        epoch::shell(cl, h, &format!("[ -f {lock} ] && [ ! -L {lock} ]"), until)?;
        let got = epoch::anchor(cl, h, &mut children)?
            .identify_by(until)
            .map_err(|e| refuse(e.to_string()))?;
        if &got != want {
            return Err(refuse(format!(
                "{}: its anchor differs from the epoch topology",
                cl.cfg.hosts[h].name
            )));
        }
    }
    Ok(a.epoch_id)
}

/// The first executable `name` in the dirs of `path` (a `PATH` value), made absolute against `cwd`.
pub(crate) fn which(name: &str, path: &OsStr, cwd: &Path) -> Option<PathBuf> {
    std::env::split_paths(path)
        .filter(|d| !d.as_os_str().is_empty())
        .map(|d| cwd.join(d).join(name))
        .find(|p| fs::metadata(p).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0))
}

/// A file's record entry: sha256, size and mtime (Unix seconds) here.
pub(crate) fn file_entry(key: &str, path: &Path) -> Res<File> {
    let err = |e: std::io::Error| fail(1, format!("{}: {e}", path.display()));
    let mut data = fs::File::open(path).map_err(err)?;
    let m = data.metadata().map_err(err)?;
    let mut sha = Sha256::new();
    let mut buf = [0u8; 16 * 1024];
    loop {
        let n = data.read(&mut buf).map_err(err)?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
    }
    let mtime = m
        .modified()
        .map_err(err)?
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    Ok(File {
        key: key.into(),
        sha256: hex::encode(sha.finalize()),
        size: m.len(),
        mtime,
        path: path.to_path_buf(),
    })
}

pub(crate) fn local_leo(path: &OsStr, cwd: &Path) -> Res<PathBuf> {
    let install_error = |msg| {
        fail(
            1,
            format!("{msg}: run tools/install.sh, then `leoctl sync`"),
        )
    };
    let ctl = which("leoctl", path, cwd)
        .ok_or_else(|| install_error("`leoctl` is not on PATH".to_owned()))?;
    let leo = ctl.with_file_name(LEO);
    for name in ALIASES {
        let alias = leo.with_file_name(name);
        if !fs::read_link(&alias).is_ok_and(|target| target.as_os_str() == LEO) {
            return Err(install_error(format!(
                "{} is not a relative symlink to leo",
                alias.display()
            )));
        }
    }
    // `which` found an executable regular file through the relative leoctl symlink.
    Ok(leo)
}
/// Where a remote host keeps each file ([`KEYS`] order), its data and state dirs.
#[derive(Debug, PartialEq)]
pub(crate) struct Remote {
    pub files: Vec<PathBuf>,
    pub data: PathBuf,
    pub state: PathBuf,
}

/// Prints the paths to install `leo` and the config and the host's `data`/`state` dirs.
pub(crate) fn resolve_script() -> String {
    use leo_paths::sh;
    format!(
        "p=$(command -v leoctl 2>/dev/null || true)\n\
         case \"$p\" in /*/leoctl) ;; leoctl) p=\"$PWD/leoctl\";; */leoctl) p=\"$PWD/$p\";; *) p=\"$HOME/.cargo/bin/leoctl\";; esac\n\
         printf '{LEO} %s/{LEO}\\n' \"${{p%/*}}\"\n\
         printf '{CONFIG} %s\\n' {config}\nprintf 'data %s\\n' {data}\nprintf 'state %s\\n' {state}\n",
        config = sh::CONFIG_FILE,
        data = sh::DATA_DIR,
        state = sh::STATE_DIR,
    )
}

/// Parses [`resolve_script`]'s output; every path must be absolute.
pub(crate) fn parse_resolved(out: &str) -> Result<Remote, String> {
    let get = |k: &str| -> Result<PathBuf, String> {
        let p = out
            .lines()
            .find_map(|l| l.strip_prefix(&format!("{k} ")))
            .map(PathBuf::from)
            .ok_or_else(|| format!("no {k} path"))?;
        if p.is_absolute() {
            Ok(p)
        } else {
            Err(format!("{k} path {} is not absolute", p.display()))
        }
    };
    Ok(Remote {
        files: KEYS.iter().map(|k| get(k)).collect::<Result<_, _>>()?,
        data: get("data")?,
        state: get("state")?,
    })
}

/// Prints `<sha256> <size> <mtime>` for each path, in order.
pub(crate) fn verify_script(paths: &[PathBuf]) -> String {
    let words: Vec<String> = paths
        .iter()
        .map(|p| sh_quote(&p.to_string_lossy()))
        .collect();
    format!(
        "for p in {}; do [ -f \"$p\" ] || exit 1; s=$(shasum -a 256 < \"$p\") || exit 1; \
         st=$(stat -L -f '%z %m' \"$p\") || exit 1; printf '%s %s\\n' \"${{s%% *}}\" \"$st\"; done",
        words.join(" ")
    )
}

/// Parses [`verify_script`]'s output: (sha256, size, mtime) per line.
pub(crate) fn parse_verified(out: &str) -> Vec<(String, u64, i64)> {
    out.lines()
        .filter_map(|l| {
            let mut w = l.split_whitespace();
            Some((
                w.next()?.to_string(),
                w.next()?.parse().ok()?,
                w.next()?.parse().ok()?,
            ))
        })
        .collect()
}

/// Atomically replace sibling names, without `mv`'s special handling of directory destinations.
/// An old alias may be an executable still in use, or a symlink (even to a directory).
fn alias_script(leo: &Path) -> String {
    let dir = sh_quote(
        &leo.parent()
            .expect("an absolute leo path")
            .to_string_lossy(),
    );
    format!(
        r#"set -e
{ALIAS_STATUS}
d={dir}
# Check for directories before changing any aliases.
for a in {aliases}; do
  if [ ! -L "$d/$a" ] && [ -d "$d/$a" ]; then
    printf 'cannot replace directory %s\n' "$d/$a" >&2
    exit 1
  fi
done
t=$(mktemp -d "$d/.leo-aliases.XXXXXXXX")
trap 'rm -rf "$t"' EXIT
trap 'exit 1' HUP INT TERM
for a in {aliases}; do
  if [ "$(alias_status "$d/$a")" != ok ]; then
    ln -s leo "$t/$a"
    perl -e 'rename($ARGV[0], $ARGV[1]) or die "rename to $ARGV[1]: $!\n"' "$t/$a" "$d/$a"
  fi
done
for a in {aliases}; do
  if [ "$(alias_status "$d/$a")" != ok ]; then
    printf 'expected a relative symlink to leo at %s\n' "$d/$a" >&2
    exit 1
  fi
  "$d/$a" --help >/dev/null || {{ printf '%s --help failed\n' "$d/$a" >&2; exit 1; }}
done
"#,
        aliases = ALIASES.join(" "),
    )
}
/// Writes `text` to `<state>/install.txt` atomically (`mkdir -p`, temp file, rename).
pub(crate) fn write_record_script(state: &Path, text: &str) -> String {
    write_state_script(state, "install.txt", text)
}

fn write_state_script(state: &Path, name: &str, text: &str) -> String {
    let dir = sh_quote(&state.to_string_lossy());
    format!(
        "set -e; mkdir -p {dir}; t=$(mktemp {dir}/.{name}.XXXXXXXX); trap 'rm -f \"$t\"' EXIT; \
         printf %s {} > \"$t\"; perl -e 'rename($ARGV[0], $ARGV[1]) or die \"rename to $ARGV[1]: $!\\n\"' \"$t\" {dir}/{name}",
        sh_quote(text)
    )
}

fn rsync(src: &Path, alias: &str, dst: &Path) -> Res<()> {
    let argv = [
        "rsync".to_string(),
        // -L: a symlinked binary here (e.g. a package manager's) arrives as the file it points to
        "-aL".into(),
        // Quick-check (size + mtime) can overlook different contents. Never use --inplace.
        "--checksum".into(),
        "-e".into(),
        Ssh::COMMAND.rsh(),
        src.display().to_string(),
        format!("{alias}:{}", sh_quote(&dst.to_string_lossy())),
    ];
    let ok = Command::new(&argv[0])
        .args(&argv[1..])
        // Quote the remote path the same way for both legacy macOS rsync and modern rsync.
        .env("RSYNC_OLD_ARGS", "1")
        .stdin(Stdio::null())
        // leoctl's stdout carries only `--json` events
        .stdout(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if ok {
        Ok(())
    } else {
        Err(fail(1, format!("`{}` failed", argv.join(" "))))
    }
}

fn probe_sync_anchors(cl: &Cluster, after: bool) -> Res<()> {
    for (i, host) in cl
        .cfg
        .hosts
        .iter()
        .enumerate()
        .filter(|(i, _)| !cl.is_local(*i))
    {
        crate::lease::probe_remote(i as u32).map_err(|f| {
            let why = if after {
                format!("sync outcome uncertain: anchor for {} ended during sync; re-run sync under a fresh lease", host.name)
            } else {
                format!("anchor for {} did not answer before sync; run sync under a fresh lease", host.name)
            };
            fail(crate::lease::EXIT_TRANSITION, format!("{why} ({})", f.msg))
        })?;
    }
    Ok(())
}
fn run_sync(leased: bool) -> Res<()> {
    let paths = leo_paths::Paths::from_env().map_err(|e| fail(1, e.to_string()))?;
    let cwd = std::env::current_dir().map_err(|e| fail(1, format!("cwd: {e}")))?;
    let config = cwd.join(paths.config_file());
    let mut cl = Cluster::new(Config::load(&config)?)?;
    let epoch_id = leased.then(|| verify_sync(&mut cl)).transpose()?;
    let sh_out = |i, script: &str| {
        if leased {
            crate::epoch::shell(
                &cl,
                i,
                script,
                std::time::Instant::now() + std::time::Duration::from_secs(20),
            )
        } else {
            cl.sh_out(i, script)
        }
    };
    let path_env = std::env::var_os("PATH").unwrap_or_default();
    let leo = local_leo(&path_env, &cwd)?;
    let local_paths = [leo.clone(), config];
    if leased {
        for (i, h) in cl
            .cfg
            .hosts
            .iter()
            .enumerate()
            .filter(|(i, _)| !cl.is_local(*i))
        {
            if !crate::launch::ifconfig_has(&sh_out(i, "ifconfig")?, &h.addr) {
                return Err(fail(
                    crate::launch::EXIT_EN4,
                    format!("missing en4 alias on {}: {}", h.name, h.addr),
                ));
            }
        }
    } else {
        cl.en4_check()?;
    }

    let files = KEYS
        .iter()
        .zip(&local_paths)
        .map(|(k, p)| file_entry(k, p))
        .collect::<Res<Vec<_>>>()?;
    for name in ALIASES {
        let alias = leo.with_file_name(name);
        let help = Command::new(&alias)
            .arg("--help")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .status();
        if !help.is_ok_and(|s| s.success()) {
            return Err(fail(1, format!("{} --help failed here", alias.display())));
        }
    }
    let synced = utc_iso(unix_now());
    let by = cl.cfg.hosts[cl.local].name.clone();
    let mut recs: Vec<Option<Install>> = vec![None; cl.n()];
    recs[cl.local] = Some(Install {
        synced: synced.clone(),
        by: by.clone(),
        data: paths.data_dir().to_path_buf(),
        state: paths.state_dir().to_path_buf(),
        files: files.clone(),
    });

    if leased {
        probe_sync_anchors(&cl, false)?;
    }
    for (i, h) in cl.cfg.hosts.iter().enumerate() {
        if cl.is_local(i) {
            continue;
        }
        let remote = if leased {
            let installed = &cl.installs[i].rec;
            Remote {
                files: installed.files.iter().map(|f| f.path.clone()).collect(),
                data: installed.data.clone(),
                state: installed.state.clone(),
            }
        } else {
            parse_resolved(&sh_out(i, &resolve_script())?)
                .map_err(|e| fail(1, format!("{}: {e}", h.name)))?
        };
        let mut dirs: Vec<String> = remote
            .files
            .iter()
            .filter_map(|p| p.parent())
            .chain([remote.data.as_path(), remote.state.as_path()])
            .map(|d| sh_quote(&d.to_string_lossy()))
            .collect();
        dirs.dedup();
        let destinations: Vec<_> = remote
            .files
            .iter()
            .map(|p| sh_quote(&p.to_string_lossy()))
            .collect();
        sh_out(
            i,
            &format!(
                "set -e; mkdir -p {}; for p in {}; do if [ -d \"$p\" ]; then printf 'cannot replace directory %s\\n' \"$p\" >&2; exit 1; fi; done",
                dirs.join(" "),
                destinations.join(" ")
            ),
        )?;
        if let Some(epoch_id) = &epoch_id {
            // Announce the exact candidate while the old executable/record still agree. If the copy commits
            // before the full sync does, a new acquire can authenticate this binary without trusting its stat.
            let old = cl.installs[i].rec.build_id();
            let new = &files[0].sha256;
            let intent = format!("{epoch_id} {old} {new}\n");
            sh_out(
                i,
                &write_state_script(&remote.state, crate::install::SYNC_INTENT, &intent),
            )?;
        }
        for (src, dst) in local_paths.iter().zip(&remote.files) {
            rsync(src, &h.ssh, dst)?;
        }
        let got = parse_verified(&sh_out(i, &verify_script(&remote.files))?);
        if got.len() != files.len() {
            return Err(fail(1, format!("{}: cannot verify the copies", h.name)));
        }
        let mut rfiles = Vec::new();
        for ((f, dst), (sha, size, mtime)) in files.iter().zip(&remote.files).zip(got) {
            if sha != f.sha256 {
                return Err(fail(
                    1,
                    format!(
                        "sha256 mismatch on {}: {} ({})",
                        h.name,
                        f.key,
                        dst.display()
                    ),
                ));
            }
            rfiles.push(File {
                key: f.key.clone(),
                sha256: sha,
                size,
                mtime,
                path: dst.clone(),
            });
        }
        sh_out(i, &alias_script(&remote.files[0]))?;
        recs[i] = Some(Install {
            synced: synced.clone(),
            by: by.clone(),
            data: remote.data,
            state: remote.state,
            files: rfiles,
        });
    }

    // every host verified: write the records
    let recs: Vec<Install> = recs.into_iter().map(|r| r.expect("every host")).collect();
    for (i, rec) in recs.iter().enumerate() {
        if cl.is_local(i) {
            write_atomic(&paths.install_record(), rec.render().as_bytes())
                .map_err(|e| fail(1, format!("{}: {e}", paths.install_record().display())))?;
        } else {
            sh_out(i, &write_record_script(&rec.state, &rec.render()))?;
            if leased {
                let intent = sh_quote(
                    &rec.state
                        .join(crate::install::SYNC_INTENT)
                        .to_string_lossy(),
                );
                if let Err(f) = sh_out(i, &format!("rm -f -- {intent}")) {
                    tracing::warn!("[sync] could not remove superseded intent: {}", f.msg);
                }
            }
        }
    }

    // A probe is not a promise that the anchor stayed alive in the gap. If it stopped answering during the
    // copy, never publish a synced event; the operator must re-check and sync under a fresh lease.
    if leased {
        probe_sync_anchors(&cl, true)?;
    }
    let build_id = recs[cl.local].build_id().to_string();
    let hosts: Vec<&str> = cl.cfg.hosts.iter().map(|h| h.name.as_str()).collect();
    for (h, rec) in hosts.iter().zip(&recs) {
        tracing::info!(
            "{h}: {}, config {}",
            ALIASES
                .iter()
                .map(|b| rec.alias(b).display().to_string())
                .collect::<Vec<_>>()
                .join(", "),
            rec.config().display()
        );
    }
    tracing::info!("synced build {build_id} to {}", hosts.join(", "));
    let installs: Vec<serde_json::Value> = hosts
        .iter()
        .zip(&recs)
        .map(|(h, rec)| {
            let mut v = json!({"host": h, "data": rec.data, "state": rec.state});
            for f in &rec.files {
                v[&f.key] = json!(f.path);
            }
            for name in ALIASES {
                v[name] = json!(rec.alias(name));
            }
            v
        })
        .collect();
    out::event(
        "synced",
        json!({
            "build_id": build_id,
            "synced": synced,
            "by": by,
            "hosts": hosts,
            "installs": installs,
        }),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoped_sync_requires_every_host_and_exclusive_timing() {
        use leo_lock::Timed::*;
        for (hosts, timed) in [(0b01, Exclusive), (0b11, Shared), (0b11, None)] {
            let e = require_sync_scope(hosts, 2, timed).unwrap_err();
            assert_eq!(e.code, crate::launch::EXIT_REFUSED);
            assert!(e.msg.contains("every host with timed exclusive"));
        }
        assert!(require_sync_scope(0b11, 2, Exclusive).is_ok());
        assert!(require_sync_scope(u32::MAX, 32, Exclusive).is_ok());
    }

    #[test]
    fn which_finds_the_first_executable() {
        let d = tempfile::tempdir().unwrap();
        let t = d.path();
        for (dir, mode) in [("a", 0o644), ("b", 0o755), ("c", 0o755)] {
            fs::create_dir_all(t.join(dir)).unwrap();
            fs::write(t.join(dir).join("leo-rank"), "x").unwrap();
            fs::set_permissions(
                t.join(dir).join("leo-rank"),
                fs::Permissions::from_mode(mode),
            )
            .unwrap();
        }
        fs::create_dir_all(t.join("d/leo-shmd")).unwrap();
        let path =
            std::env::join_paths(["", "a", "/nonexistent", "b", "c"].map(|s| t.join(s))).unwrap();
        assert_eq!(which("leo-rank", &path, t), Some(t.join("b/leo-rank")));
        // a relative PATH entry is made absolute; a dir is not a binary
        let rel = std::env::join_paths(["c", "d"]).unwrap();
        assert_eq!(which("leo-rank", &rel, t), Some(t.join("c/leo-rank")));
        assert_eq!(which("leo-shmd", &rel, t), None);
    }

    #[test]
    fn file_entry_hashes_and_stats() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("f");
        fs::write(&p, "").unwrap();
        let f = file_entry("config", &p).unwrap();
        assert_eq!(
            f.sha256,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            (f.key.as_str(), f.size, f.path.as_path()),
            ("config", 0, p.as_path())
        );
        assert!(f.mtime > 1_700_000_000, "{}", f.mtime);
    }

    fn bash(script: &str, env: &[(&str, &str)]) -> String {
        let o = Command::new("/bin/bash")
            .arg("-c")
            .arg(script)
            .env_clear()
            .envs(env.iter().copied())
            .output()
            .unwrap();
        assert!(o.status.success(), "{o:?}");
        String::from_utf8(o.stdout).unwrap()
    }

    #[test]
    fn resolve_prefers_path_then_cargo_bin() {
        let d = tempfile::tempdir().unwrap();
        let h = d.path().canonicalize().unwrap();
        let bin = h.join("my bin");
        fs::create_dir_all(&bin).unwrap();
        let exe = bin.join("leoctl");
        fs::write(&exe, "#!/bin/sh\n").unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        let home = h.to_str().unwrap();
        let path = format!("{}:/usr/bin:/bin", bin.display());
        let resolve = |path| {
            parse_resolved(&bash(
                &resolve_script(),
                &[("HOME", home), ("PATH", path), ("XDG_STATE_HOME", "/s")],
            ))
            .unwrap()
        };
        let r = resolve(&path);
        assert_eq!(
            r,
            Remote {
                files: vec![bin.join(LEO), h.join(".config/leo/leo.toml")],
                data: h.join(".local/share/leo"),
                state: "/s/leo".into(),
            }
        );
        assert_eq!(resolve("/usr/bin:/bin").files[0], h.join(".cargo/bin/leo"));
        assert!(
            parse_resolved("leo rel\n")
                .unwrap_err()
                .contains("not absolute")
        );
        assert!(parse_resolved("").unwrap_err().contains("no leo path"));
    }

    #[test]
    fn alias_replacement_is_idempotent_and_does_not_follow_directory_links() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path();
        let leo = bin.join(LEO);
        fs::write(&leo, "#!/bin/bash\n[[ $1 == --help ]]\n").unwrap();
        fs::set_permissions(&leo, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(bin.join("leo-shmd"), "old standalone binary").unwrap();
        fs::create_dir(bin.join("dir")).unwrap();
        symlink("dir", bin.join("leo-rank")).unwrap();
        fs::create_dir(bin.join("leoctl")).unwrap();

        let script = alias_script(&leo);
        let o = Command::new("/bin/bash")
            .arg("-c")
            .arg(&script)
            .output()
            .unwrap();
        assert!(!o.status.success());
        assert!(bin.join("leoctl").is_dir());
        assert_eq!(
            fs::read_link(bin.join("leo-rank")).unwrap(),
            Path::new("dir")
        );
        assert_eq!(fs::read_dir(bin).unwrap().count(), 5);
        fs::remove_dir(bin.join("leoctl")).unwrap();
        for _ in 0..2 {
            bash(&script, &[]);
            assert_eq!(local_leo(bin.as_os_str(), bin).unwrap(), leo);
            for name in ALIASES {
                assert_eq!(fs::read_link(bin.join(name)).unwrap(), Path::new(LEO));
            }
            assert_eq!(fs::read_dir(bin).unwrap().count(), 5);
            assert_eq!(fs::read_dir(bin.join("dir")).unwrap().count(), 0);
        }
        fs::remove_file(bin.join("leo-rank")).unwrap();
        symlink("./leo", bin.join("leo-rank")).unwrap();
        let e = local_leo(bin.as_os_str(), bin).unwrap_err();
        assert!(
            e.msg.contains("leo-rank is not a relative symlink to leo"),
            "{}",
            e.msg
        );
    }

    #[test]
    fn verify_and_record_scripts() {
        let d = tempfile::tempdir().unwrap();
        let a = d.path().join("a b");
        fs::write(&a, "").unwrap();
        let got = parse_verified(&bash(&verify_script(std::slice::from_ref(&a)), &[]));
        let f = file_entry("x", &a).unwrap();
        assert_eq!(got, [(f.sha256, 0, f.mtime)]);
        // a missing file fails the script
        let o = Command::new("/bin/bash")
            .arg("-c")
            .arg(verify_script(&[d.path().join("none")]))
            .output()
            .unwrap();
        assert!(!o.status.success());
        let state = d.path().join("st ate/leo");
        let text = "synced: x\nit's\n";
        bash(&write_record_script(&state, text), &[]);
        assert_eq!(fs::read_to_string(state.join("install.txt")).unwrap(), text);
        assert_eq!(fs::read_dir(&state).unwrap().count(), 1);
    }
}
