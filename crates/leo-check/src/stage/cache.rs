//! The build host protects the interval before the peer has a run directory to pin.
//! All preparers may share staged inputs; pruning takes a turn only between them.

use super::{Fixture, Peer, remote_cmd, run_bounded};
use crate::remote::Inventory;
use crate::util::ssh_argv;
use leo_lock::{LeaseFd, Mode};
use leo_paths::{Paths, host::signal_pending};
use std::time::{Duration, Instant};

pub(crate) fn inventory(
    peer: &Peer,
    sha: &str,
    fx: &[Fixture],
    key: Option<&str>,
    bin: Option<&str>,
    read_only: bool,
) -> Result<Inventory, String> {
    let mut args = vec!["remote", "inventory"];
    for f in fx {
        args.extend(["--fixture", &f.id]);
    }
    if let Some(k) = key {
        args.extend(["--key", k]);
    }
    if let Some(b) = bin {
        args.extend(["--bin", b]);
    }
    if read_only {
        args.push("--read-only");
    }
    let o = run_bounded(
        &ssh_argv(&peer.alias, &remote_cmd(peer, sha, &args)),
        None,
        Duration::from_secs(120),
    )?;
    if o.code != 0 {
        return Err(format!(
            "{}'s inventory (exit {}): {}",
            peer.name,
            o.code,
            o.stderr.trim()
        ));
    }
    serde_json::from_str(o.stdout.trim())
        .map_err(|e| format!("{}'s inventory does not read: {e}", peer.name))
}

fn try_stage(paths: &Paths, mode: Mode) -> Result<Option<LeaseFd>, String> {
    LeaseFd::try_lock(&paths.state_dir().join("check-stage.lock"), mode).map_err(|e| e.to_string())
}

/// Hold from before the probe until publication (never into admission).
pub(crate) fn preparing(paths: &Paths) -> Result<LeaseFd, String> {
    let start = Instant::now();
    loop {
        if let Some(guard) = try_stage(paths, Mode::Shared)? {
            return Ok(guard);
        }
        if signal_pending() != 0 || start.elapsed() >= crate::remote::PUBLISH_WAIT {
            return Err("could not wait for peer cache pruning".into());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// After publishing and dropping the shared hold, still under the timed lock.
pub(crate) fn prune_if_alone(paths: &Paths, peer: &Peer, sha: &str) {
    let prune = || {
        let Some(_guard) = try_stage(paths, Mode::Exclusive)? else {
            return Ok("skipped (staging guard busy)".to_owned());
        };
        let cmd = remote_cmd(peer, sha, &["remote", "gc", "--automatic"]);
        let o = run_bounded(&ssh_argv(&peer.alias, &cmd), None, Duration::from_secs(60))?;
        if o.code != 0 {
            return Err(format!("exit {}: {}", o.code, o.stderr.trim()));
        }
        Ok(o.stdout.trim().to_owned())
    };
    let summary = prune().unwrap_or_else(|e| format!("skipped ({e})"));
    eprintln!("gpu-test: {} cache: {summary}", peer.name);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_preparer_excludes_pruning_until_every_publication() {
        let d = tempfile::tempdir().unwrap();
        let paths = Paths::from_lookup(|k| (k == "HOME").then(|| d.path().into())).unwrap();
        let a = preparing(&paths).unwrap();
        let b = preparing(&paths).unwrap();
        drop(a);
        let prune = || try_stage(&paths, Mode::Exclusive).unwrap();
        assert!(
            prune().is_none(),
            "pruned while a preparer still depends on the inventory"
        );
        drop(b);
        // A concurrent fork can briefly retain the shared descriptor until exec.
        let deadline = Instant::now() + Duration::from_secs(1);
        let exclusive = loop {
            if let Some(lock) = prune() {
                break lock;
            }
            assert!(Instant::now() < deadline, "staging guard still held");
            std::thread::sleep(Duration::from_millis(5));
        };
        assert!(try_stage(&paths, Mode::Shared).unwrap().is_none());
        drop(exclusive);
        preparing(&paths).unwrap();
    }
}
