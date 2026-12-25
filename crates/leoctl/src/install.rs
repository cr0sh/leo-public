//! The checks of every host's sync record ([`leo_paths::install`], written by `leoctl sync`, [`crate::sync`]). It is
//! how leoctl knows a host's paths. Launches run the aliases next to `leo` (`leo-rank`, `leo-shmd`, `leoctl`) so
//! process names stay recognizable. The sha256 of the whole `leo` is the build ID that ranks compare in Hello:
//! changing even just leoctl requires a sync and invalidates the prefix cache.
//!
//! The preflight ([`check`]) compares the records instead of hashing ~250 MB per launch: every file's sha256
//! must be the same on every host, and each recorded file's current size and mtime must equal its record (so a
//! `cargo install` or a config edit after the sync is caught). The aliases must be relative symlinks to `leo`.
//!
//! A scoped lease's acquire needs less ([`check_anchors`]): the remote hosts' `leo` and aliases, so `leoctl sync` can
//! run under it after an install. Format 3 is the first the lease epoch's scoped paths read: a tree that expects
//! another format refuses a format 3 record (and the reverse), so an old build never runs against a host synced by a
//! new one; `leoctl sync` rewrites the record in the format of the running build.

use crate::launch::{Cluster, EXIT_REFUSED, Res, fail};
use leo_paths::install::{ALIASES, Install, KEYS, LEO};
use std::path::{Path, PathBuf};

/// Atomic per-peer receipt written by scoped sync before it replaces the executable: epoch, old SHA, new SHA.
pub(crate) const SYNC_INTENT: &str = "install-pending";

/// A host's record as read at the start of a command, with the current size and mtime of each recorded file
/// (None: gone).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HostInstall {
    /// Where the record is on that host.
    pub at: PathBuf,
    pub rec: Install,
    /// (key, current (size, mtime)), in the record's order.
    pub now: Vec<(String, Option<(u64, i64)>)>,
    /// As reported by [`ALIAS_STATUS`], in [`ALIASES`] order.
    aliases: [String; ALIASES.len()],
}

/// A shell helper printing a single word. The sentinel keeps command substitution from discarding
/// trailing newlines in a symlink target; `leo` must be the exact target, not just an equivalent path.
pub(crate) const ALIAS_STATUS: &str = r#"alias_status() {
  if [ -L "$1" ]; then
    if [ "$(readlink -n "$1" && printf .)" = leo. ]; then
      echo ok
    else
      echo wrong-target
    fi
  elif [ -e "$1" ]; then
    echo not-link
  else
    echo missing
  fi
}"#;

/// Prints `record <path>`, the record if present, `--- stat`, then current stats and alias status.
pub(crate) fn read_script() -> String {
    format!(
        "{ALIAS_STATUS}\nf={rec}\nprintf 'record %s\\n' \"$f\"\n[ -f \"$f\" ] || exit 0\ncat \"$f\"\nprintf -- '\\n--- stat\\n'\n\
         while IFS= read -r line || [ -n \"$line\" ]; do\n  case \"$line\" in 'file '*) ;; *) continue;; esac\n  \
         n=${{line#* }}; n=${{n%% *}}\n  p=$line; for _ in 1 2 3 4 5; do p=${{p#* }}; done\n  \
         s=missing; if [ -f \"$p\" ]; then s=$(stat -L -f '%z %m' \"$p\" 2>/dev/null || echo missing); fi\n  \
         printf '%s %s\\n' \"$n\" \"$s\"\n  if [ \"$n\" = leo ]; then\n    for a in {aliases}; do\n      \
         printf 'alias %s %s\\n' \"$a\" \"$(alias_status \"${{p%/*}}/$a\")\"\n    done\n  fi\ndone < \"$f\"\n",
        aliases = ALIASES.join(" "),
        rec = leo_paths::sh::join(leo_paths::sh::STATE_DIR, "install.txt")
    )
}

/// Parses [`read_script`]'s output from host `name`; a missing or bad record is a refusal naming `leoctl sync`.
pub(crate) fn parse_read(name: &str, out: &str) -> Res<HostInstall> {
    let refuse = |msg: String| fail(EXIT_REFUSED, format!("{msg}: run `leoctl sync`"));
    let (first, rest) = out.split_once('\n').unwrap_or((out, ""));
    let at = PathBuf::from(first.strip_prefix("record ").unwrap_or(first));
    if rest.is_empty() {
        return Err(refuse(format!(
            "no install record on {name} ({})",
            at.display()
        )));
    }
    let (text, stats) = rest.split_once("\n--- stat\n").unwrap_or((rest, ""));
    let rec = Install::parse(text)
        .map_err(|e| refuse(format!("{name}'s install record {}: {e}", at.display())))?;
    let now = rec
        .files
        .iter()
        .map(|f| {
            let st = stats.lines().find_map(|l| {
                let (k, v) = l.split_once(' ')?;
                if k != f.key {
                    return None;
                }
                let (z, m) = v.split_once(' ')?;
                Some((z.parse().ok()?, m.parse().ok()?))
            });
            (f.key.clone(), st)
        })
        .collect();
    let aliases = ALIASES.map(|name| {
        stats
            .lines()
            .find_map(|l| l.strip_prefix(&format!("alias {name} ")))
            .unwrap_or("missing")
            .to_owned()
    });
    Ok(HostInstall {
        at,
        rec,
        now,
        aliases,
    })
}

/// The launch preflight over every host's record (`names[i]`, `installs[i]`): each key's sha256 is the same on
/// every host (`leo`'s is the build ID), and each recorded file and alias is unchanged since the sync. Refusals are
/// exit 4 and name `leoctl sync`.
pub(crate) fn check_installs(names: &[&str], installs: &[HostInstall]) -> Res<()> {
    for key in KEYS {
        let what = if key == LEO {
            "build id (leo's sha256)"
        } else {
            "config sha256"
        };
        let first = &installs[0].rec.file(key).sha256;
        if let Some(i) = (1..installs.len()).find(|&i| &installs[i].rec.file(key).sha256 != first) {
            return Err(fail(
                EXIT_REFUSED,
                format!(
                    "the {what} differs: {} has {}, {} has {}; run `leoctl sync`",
                    names[0],
                    first,
                    names[i],
                    installs[i].rec.file(key).sha256
                ),
            ));
        }
    }
    for (name, h) in names.iter().zip(installs) {
        check_unchanged(name, h, &KEYS)?;
    }
    Ok(())
}

/// Host `name`'s recorded files among `keys` and its aliases are unchanged since its sync (size, mtime; the aliases
/// are relative symlinks to `leo`).
fn check_unchanged(name: &str, h: &HostInstall, keys: &[&str]) -> Res<()> {
    for (f, (_, now)) in h.rec.files.iter().zip(&h.now) {
        if !keys.contains(&f.key.as_str()) {
            continue;
        }
        let is = match now {
            None => "is missing".to_string(),
            Some(n) if *n != (f.size, f.mtime) => format!(
                "has size {} mtime {} (recorded {} {})",
                n.0, n.1, f.size, f.mtime
            ),
            Some(_) => continue,
        };
        return Err(fail(
            EXIT_REFUSED,
            format!(
                "{} on {name} {is}: it changed since the last `leoctl sync`; run `leoctl sync`",
                f.path.display()
            ),
        ));
    }
    check_aliases(name, h)
}

fn check_aliases(name: &str, h: &HostInstall) -> Res<()> {
    for (alias, status) in ALIASES.iter().zip(&h.aliases) {
        if status != "ok" {
            let is = match status.as_str() {
                "not-link" => "is not a symlink",
                "wrong-target" => "is not a relative symlink to leo",
                _ => "is missing",
            };
            return Err(fail(
                EXIT_REFUSED,
                format!(
                    "{} on {name} {is}: run `leoctl sync`",
                    h.rec.alias(alias).display()
                ),
            ));
        }
    }
    Ok(())
}

/// What a scoped acquire needs of the install: each host in `hosts` (the remote hosts of its scope, whose anchors
/// run their recorded `leo`) has a record of the current format, and its `leo` and aliases are unchanged since the
/// sync. Nothing across hosts is compared and the config is not looked at, so `leoctl sync` can run under a scoped
/// lease after an install or a config edit; the launchers run the full [`check`].
pub(crate) fn check_anchors(cl: &Cluster, hosts: &[u32]) -> Res<()> {
    for &h in hosts {
        let h = h as usize;
        let installed = &cl.installs[h];
        let name = &cl.cfg.hosts[h].name;
        if let Err(unchanged) = check_unchanged(name, installed, &[LEO]) {
            check_aliases(name, installed)?;
            if pending_sync_matches(cl, h).is_none() {
                return Err(unchanged);
            }
            tracing::info!(
                "[install] {name}: verified the pending sync's anchor executable; complete `leoctl sync` before launching"
            );
        }
    }
    Ok(())
}

/// Recovery applies only to the recorded peer/path, in the committed epoch that wrote the intent, and to the
/// exact candidate already installed on the lock host. A record mismatch alone cannot authorize a new anchor.
fn pending_sync_matches(cl: &Cluster, h: usize) -> Option<()> {
    use crate::{epoch, lease, sync};
    use std::time::{Duration, Instant};

    let install = &cl.installs[h];
    if install.at != install.rec.state.join("install.txt") {
        return None;
    }
    let view = lease::layout().ok()?.status();
    if view.status != leo_lock::Status::Committed {
        return None;
    }
    let epoch = view.id?;
    let path = leo_paths::host::sh_quote(&install.rec.state.join(SYNC_INTENT).to_string_lossy());
    let deadline = || Instant::now() + Duration::from_secs(10);
    let text = epoch::shell(
        cl,
        h,
        &format!("[ -f {path} ] && [ ! -L {path} ] && cat -- {path}"),
        deadline(),
    )
    .ok()?;
    let [id, old, new] = text.split_whitespace().collect::<Vec<_>>()[..] else {
        return None;
    };
    if id != epoch || old != install.rec.build_id() || new.len() != 64 {
        return None;
    }
    let cwd = std::env::current_dir().ok()?;
    let local = sync::local_leo(&std::env::var_os("PATH").unwrap_or_default(), &cwd).ok()?;
    if sync::file_entry(LEO, &local).ok()?.sha256 != new {
        return None;
    }
    let script = sync::verify_script(std::slice::from_ref(&install.rec.file(LEO).path));
    let actual = epoch::shell(cl, h, &script, deadline()).ok()?;
    let actual = sync::parse_verified(&actual);
    matches!(actual.as_slice(), [(sha, _, _)] if sha == new).then_some(())
}

#[cfg(test)]
fn check_anchor_installs(names: &[&str], installs: &[HostInstall], hosts: &[u32]) -> Res<()> {
    for &h in hosts {
        let h = h as usize;
        check_unchanged(names[h], &installs[h], &[LEO])?;
    }
    Ok(())
}

/// The launcher's config (`loaded`, absolute) must be the one the local record names, which is the one the ranks
/// get: else exit 4 naming `--config` and `leoctl sync`.
pub(crate) fn check_config(loaded: &Path, local: &Install) -> Res<()> {
    if loaded == local.config() {
        return Ok(());
    }
    Err(fail(
        EXIT_REFUSED,
        format!(
            "this leoctl reads the config {}, but the last `leoctl sync` recorded {}: pass the same \
             `--config` (or $LEO_CONFIG) as at the sync, or run `leoctl sync` with this one",
            loaded.display(),
            local.config().display()
        ),
    ))
}

/// [`check_config`] for the config the cluster was loaded from, then [`check_installs`] over its records
/// ([`Cluster::installed`]). Only commands that start ranks or holders run it.
pub(crate) fn check(cl: &Cluster) -> Res<()> {
    check_config(&crate::launch::config_path()?, &cl.installs[cl.local].rec)?;
    let names: Vec<&str> = cl.cfg.hosts.iter().map(|h| h.name.as_str()).collect();
    check_installs(&names, &cl.installs)
}

#[cfg(test)]
fn sha(c: char) -> String {
    c.to_string().repeat(64)
}

/// A test record under `root`, with a space in the executable's parent directory.
#[cfg(test)]
pub(crate) fn test_record(root: &str, rank_sha: char) -> Install {
    let file = |key: &str, path: String| leo_paths::install::File {
        key: key.into(),
        sha256: if key == LEO { sha(rank_sha) } else { sha('a') },
        size: 10,
        mtime: 1_796_040_000,
        path: PathBuf::from(path),
    };
    Install {
        synced: "2026-11-30T12:00:00Z".into(),
        by: "host-b".into(),
        data: format!("{root}/.local/share/leo").into(),
        state: format!("{root}/.local/state/leo").into(),
        files: vec![
            file(LEO, format!("{root}/my bin/leo")),
            file("config", format!("{root}/.config/leo/leo.toml")),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::process::Command;

    fn run_read(home: &Path) -> String {
        let o = Command::new("/bin/bash")
            .arg("-c")
            .arg(read_script())
            .env_clear()
            .env("HOME", home)
            .output()
            .unwrap();
        assert!(o.status.success(), "{o:?}");
        String::from_utf8(o.stdout).unwrap()
    }

    #[test]
    fn read_script_reports_record_stats_and_alias_status() {
        let d = tempfile::tempdir().unwrap();
        let h = d.path().canonicalize().unwrap();
        let at = h.join(".local/state/leo/install.txt");
        let read = || parse_read("host-a", &run_read(&h));
        let e = read().unwrap_err();
        assert_eq!(e.code, EXIT_REFUSED);
        assert_eq!(
            e.msg,
            format!(
                "no install record on host-a ({}): run `leoctl sync`",
                at.display()
            )
        );
        let mut r = test_record(h.to_str().unwrap(), '0');
        for f in &mut r.files {
            fs::create_dir_all(f.path.parent().unwrap()).unwrap();
            fs::write(&f.path, "0123456789").unwrap();
            f.mtime = crate::sync::file_entry(&f.key, &f.path).unwrap().mtime;
        }
        fs::create_dir_all(at.parent().unwrap()).unwrap();
        fs::write(&at, r.render()).unwrap();
        symlink(LEO, r.alias("leo-rank")).unwrap();
        symlink(LEO, r.alias("leoctl")).unwrap();
        for (target, msg) in [
            (None, "is missing"),
            (Some(""), "is not a symlink"),
            (Some("leo\n"), "is not a relative symlink to leo"),
            (Some("leo"), ""),
        ] {
            let alias = r.alias("leo-shmd");
            match target {
                None => {}
                Some("") => fs::write(&alias, "").unwrap(),
                Some(t) => symlink(t, &alias).unwrap(),
            }
            let host = read().unwrap();
            assert_eq!(host.at, at);
            assert_eq!(host.rec, r);
            assert_eq!(
                host.now,
                r.files
                    .iter()
                    .map(|f| (f.key.clone(), Some((10, f.mtime))))
                    .collect::<Vec<_>>()
            );
            let check = check_installs(&["host-a"], &[host]);
            if msg.is_empty() {
                check.unwrap();
            } else {
                let e = check.unwrap_err();
                assert_eq!(e.code, EXIT_REFUSED);
                assert_eq!(
                    e.msg,
                    format!("{} on host-a {msg}: run `leoctl sync`", alias.display())
                );
            }
            if target.is_some() {
                fs::remove_file(&alias).unwrap();
            }
        }
        fs::write(&at, "synced: x\n").unwrap();
        let e = read().unwrap_err();
        assert_eq!(e.code, EXIT_REFUSED);
        assert_eq!(
            e.msg,
            format!(
                "host-a's install record {}: old three-binary install record format: run `leoctl sync`",
                at.display()
            )
        );
    }

    fn host(r: Install) -> HostInstall {
        let now = r
            .files
            .iter()
            .map(|f| (f.key.clone(), Some((f.size, f.mtime))))
            .collect();
        HostInstall {
            at: r.state.join("install.txt"),
            rec: r,
            now,
            aliases: ALIASES.map(|_| "ok".to_owned()),
        }
    }

    #[test]
    fn check_refuses_other_builds_and_changed_files() {
        let names = ["host-a", "host-b"];
        let (hi, lo) = (host(test_record("/a", '0')), host(test_record("/b", '0')));
        check_installs(&names, &[hi.clone(), lo.clone()]).unwrap();
        let other = host(test_record("/b", '1'));
        let e = check_installs(&names, &[hi.clone(), other]).unwrap_err();
        assert_eq!(e.code, EXIT_REFUSED);
        assert_eq!(
            e.msg,
            format!(
                "the build id (leo's sha256) differs: host-a has {}, host-b has {}; run `leoctl sync`",
                sha('0'),
                sha('1')
            )
        );
        let mut cfg = lo.clone();
        cfg.rec.files[1].sha256 = sha('c');
        let e = check_installs(&names, &[hi.clone(), cfg]).unwrap_err();
        assert!(e.msg.starts_with("the config sha256 differs"), "{}", e.msg);
        let mut changed = lo.clone();
        changed.now[0].1 = Some((11, 1_796_040_000));
        let e = check_installs(&names, &[hi.clone(), changed]).unwrap_err();
        assert_eq!(e.code, EXIT_REFUSED);
        assert_eq!(
            e.msg,
            "/b/my bin/leo on host-b has size 11 mtime 1796040000 (recorded 10 1796040000): \
             it changed since the last `leoctl sync`; run `leoctl sync`"
        );
        let mut gone = hi.clone();
        gone.now[1].1 = None;
        let e = check_installs(&names, &[gone, lo]).unwrap_err();
        assert!(
            e.msg
                .starts_with("/a/.config/leo/leo.toml on host-a is missing"),
            "{}",
            e.msg
        );
    }

    #[test]
    fn anchors_need_only_their_hosts_leo_and_aliases() {
        let names = ["host-a", "host-b"];
        let hi = host(test_record("/a", '0'));
        // another build, another config and a changed config do not matter to an anchor
        let mut lo = host(test_record("/b", '1'));
        lo.rec.files[1].sha256 = sha('c');
        lo.now[1].1 = None;
        let both = [hi.clone(), lo.clone()];
        check_installs(&names, &both).unwrap_err();
        check_anchor_installs(&names, &both, &[1]).unwrap();
        check_anchor_installs(&names, &both, &[0, 1]).unwrap();
        // the host's `leo` changed, or an alias is not what sync made
        lo.now[0].1 = Some((11, 1_796_040_000));
        let e = check_anchor_installs(&names, &[hi.clone(), lo.clone()], &[1]).unwrap_err();
        assert_eq!(e.code, EXIT_REFUSED);
        assert!(
            e.msg.starts_with("/b/my bin/leo on host-b has size 11"),
            "{}",
            e.msg
        );
        // a host outside the scope is not looked at
        check_anchor_installs(&names, &[hi.clone(), lo], &[0]).unwrap();
        let mut bad = hi;
        bad.aliases[2] = "wrong-target".into();
        let e =
            check_anchor_installs(&names, &[bad, host(test_record("/b", '0'))], &[0]).unwrap_err();
        assert!(
            e.msg.contains("is not a relative symlink to leo"),
            "{}",
            e.msg
        );
    }
}
