//! The rank's entry check against lease epochs, before any MLX or JACCL work ([`entry`]; exit 75 on a refusal).
//!
//! - Under a lease (`LEO_LEASE` set): the lease must verify on this host, which is the rank's own (`MLX_RANK`, a
//!   host index of leo.toml). On the lock host (leo.toml's `lock_host`) the grant ([`leo_lock::verify`] over this
//!   state dir's layout); on another host its claim ([`leo_lock::verify_remote`] over this state dir's lease
//!   directory). The lease must hold this host. A lease without a segment runs the rank on the files; an attach
//!   lease ([`Attach`]) maps the generation it is bound to, through the users lock it holds at slot `FD_SHM + host`
//!   (on the lock host the grant's own descriptor must be in `Authority::shm_held`; on a remote host the claim's
//!   verification, which handshakes the generation, proves it). A fill lease is a holder's, never a rank's: refused.
//!   The environment variable alone proves nothing.
//! - Not under a lease: refuse. This host's gate distinguishes a missing epoch from a committed one,
//!   an interrupted transition or a remote host's witness.

use std::os::fd::RawFd;

use leo_lock::{FD_SHM, Gate, Layout, SegmentRoots, Shm};
use leo_paths::config::Hosts;

/// The host count and the lock host's index of leo.toml's text.
fn hosts_of(text: &str) -> Result<(u32, u32), String> {
    let t = Hosts::parse(text)?;
    Ok((t.hosts.len() as u32, t.lock_index() as u32))
}

/// The verified attach of a rank: the segment generation its lease is bound to, this host's segment directory and
/// the users lock's descriptor number.
#[derive(Clone, Debug)]
pub(crate) struct Attach {
    pub generation: String,
    pub roots: SegmentRoots,
    pub users_fd: RawFd,
}

/// What [`entry`] found, kept for the launch settings ([`crate::env::RankEnv::from_env`]).
static ENTERED: std::sync::OnceLock<Option<Attach>> = std::sync::OnceLock::new();

/// Keeps the verified attach of this process (once).
pub(crate) fn record(a: Option<Attach>) {
    let _ = ENTERED.set(a);
}

/// The attach [`entry`] verified in this process: `None` before it ran, or on a lease without a segment.
pub(crate) fn recorded() -> Option<Attach> {
    ENTERED.get().cloned().flatten()
}

/// Whether this rank may start; `Err` says why not (see the module doc). `Ok(Some)`: it may map the segment.
pub(crate) fn entry() -> Result<Option<Attach>, String> {
    let paths = leo_paths::Paths::from_env().map_err(|e| format!("the state dir: {e}"))?;
    let layout = Layout::new(paths.state_dir());
    if std::env::var_os(leo_lock::LEASE_ENV).is_none() {
        return match layout.gate() {
            Gate::NoEpoch => Err(
                "no lease epoch: `leo-rank` needs one; on the lock host run `leoctl epoch plan`, then \
                 `leoctl epoch begin --frozen` (docs/leases.md section 7); nothing was started".into(),
            ),
            Gate::Scoped => Err(
                "a lease epoch is committed on this host: a rank runs only under a lease (leoctl acquire)".into(),
            ),
            Gate::Refused(why) => Err(why),
        };
    }
    let config = paths.config_file();
    let text = std::fs::read_to_string(config)
        .map_err(|e| format!("reading {}: {e}", config.display()))?;
    let (n, lock) = hosts_of(&text).map_err(|e| format!("{}: {e}", config.display()))?;
    let me: u32 = std::env::var("MLX_RANK")
        .ok()
        .and_then(|r| r.parse().ok())
        .filter(|r| *r < n)
        .ok_or("MLX_RANK does not name a host of leo.toml")?;
    let (hosts, shm, generation, segment) = if me == lock {
        let adm = layout.admission(n, lock)?;
        let a = leo_lock::verify(&adm).map_err(|e| format!("the lease does not verify: {e}"))?;
        // an attach's users lock of this host: the grant's own descriptor, proved held and the generation live
        if a.shm == Shm::Attach && !a.shm_held.contains(&me) {
            return Err(format!(
                "the attach lease does not hold the segment's users lock of this host {me} (held: {:?})",
                a.shm_held
            ));
        }
        let roots = adm
            .roots()
            .segment(me)
            .map_err(|e| format!("this host's segment directory: {e}"))?;
        (a.hosts, a.shm, a.generation, roots)
    } else {
        let roots = layout
            .anchor_roots(me)
            .map_err(|e| format!("this host's lease directory: {e}"))?;
        let a = leo_lock::verify_remote(&roots)
            .map_err(|e| format!("the lease does not verify: {e}"))?;
        let segment = roots
            .segment()
            .map_err(|e| format!("this host's segment directory: {e}"))?;
        (a.hosts, a.shm, a.generation, segment)
    };
    if !hosts.contains(me) {
        return Err(format!("the lease does not hold this rank's host {me}"));
    }
    match shm {
        Shm::None => Ok(None),
        Shm::Attach => {
            let generation = generation.ok_or("an attach lease without a segment generation")?;
            Ok(Some(Attach {
                generation,
                roots: segment,
                users_fd: FD_SHM + me as RawFd,
            }))
        }
        Shm::Fill => Err(
            "a fill lease holds a segment for its holder; a rank runs under an attach lease".into(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lock_host_is_found_by_name() {
        let t = "lock_host = \"host-b\"\nmodel_dir = \"~/m\"\n\
                 [[hosts]]\nname = \"host-a\"\nrank = 0\naddr = \"10.0.0.1\"\nssh = \"a\"\n\
                 [[hosts]]\nname = \"host-b\"\nrank = 1\naddr = \"10.0.0.2\"\nssh = \"b\"\n";
        assert_eq!(hosts_of(t), Ok((2, 1)));
        assert!(hosts_of(&t.replace("lock_host = \"host-b\"", "lock_host = \"x\"")).is_err());
        assert!(hosts_of("hosts = []").is_err());
    }
}
