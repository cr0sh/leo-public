//! The `[[hosts]]` and `lock_host` of `leo.toml`, with the one set of rules every tool applies to them. Each tool
//! reads its other keys itself; unknown keys are ignored here.

use std::net::Ipv4Addr;
use std::path::Path;

use serde::Deserialize;

/// One `[[hosts]]` entry; every key is required (`ssh` may be empty: a host without an alias).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Host {
    pub name: String,
    pub rank: u32,
    /// The en4 address (IPv4).
    pub addr: String,
    /// The SSH alias.
    pub ssh: String,
}

/// The hosts of a config, sorted by rank, and the name of the one that keeps the lock and the weight hold.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Hosts {
    #[serde(default)]
    pub lock_host: String,
    #[serde(default)]
    pub hosts: Vec<Host>,
}

/// How to fix a missing or unknown `lock_host`.
const LOCK_HOST_HELP: &str = "set the top-level key lock_host to the [[hosts]] name of the host that keeps the \
                              lock and the weight hold (leo.example.toml)";

/// Sorts `hosts` by rank and checks them: at least one host, ranks 0..n-1 each once, IPv4 addrs, distinct names,
/// and `lock_host` naming one of them.
pub fn validate(hosts: &mut [Host], lock_host: &str) -> Result<(), String> {
    if hosts.is_empty() {
        return Err("no [[hosts]]".into());
    }
    hosts.sort_by_key(|h| h.rank);
    for (i, h) in hosts.iter().enumerate() {
        if h.rank as usize != i {
            return Err(format!(
                "host ranks must be 0..{} each once (host {} has rank {})",
                hosts.len() - 1,
                h.name,
                h.rank
            ));
        }
        if h.addr.parse::<Ipv4Addr>().is_err() {
            return Err(format!("host {}: addr {:?} is not IPv4", h.name, h.addr));
        }
        if hosts[..i].iter().any(|o| o.name == h.name) {
            return Err(format!("host name {:?} is listed twice", h.name));
        }
    }
    if lock_host.is_empty() {
        return Err(format!("lock_host is missing: {LOCK_HOST_HELP}"));
    }
    if !hosts.iter().any(|h| h.name == lock_host) {
        return Err(format!(
            "lock_host {lock_host:?} is not a [[hosts]] name ({}): {LOCK_HOST_HELP}",
            hosts
                .iter()
                .map(|h| h.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    Ok(())
}

impl Hosts {
    /// Parses the config's text and applies [`validate`].
    pub fn parse(text: &str) -> Result<Hosts, String> {
        let mut c: Hosts = toml::from_str(text).map_err(|e| e.to_string())?;
        validate(&mut c.hosts, &c.lock_host)?;
        Ok(c)
    }

    /// [`Hosts::parse`] of the file at `path`, which every error names.
    pub fn load(path: &Path) -> Result<Hosts, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Hosts::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The lock host's index in `hosts` (its rank).
    pub fn lock_index(&self) -> usize {
        self.hosts
            .iter()
            .position(|h| h.name == self.lock_host)
            .expect("validate checked lock_host")
    }

    pub fn lock(&self) -> &Host {
        &self.hosts[self.lock_index()]
    }

    pub fn host(&self, name: &str) -> Option<&Host> {
        self.hosts.iter().find(|h| h.name == name)
    }

    /// The hosts other than the lock host that have an SSH alias, by rank.
    pub fn remotes(&self) -> Vec<&Host> {
        self.hosts
            .iter()
            .filter(|h| h.name != self.lock_host && !h.ssh.is_empty())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = include_str!("../../../leo.example.toml");
    /// Listed out of rank order, with keys this reader does not know.
    const TOML: &str = "rdma_dev = \"rdma_en4\"\nlock_host = \"host-b\"\nmodel_dir = \"~/m\"\n\
        [[hosts]]\nname = \"host-b\"\nrank = 1\naddr = \"127.0.0.1\"\nssh = \"b\"\nnote = \"x\"\n\
        [[hosts]]\nname = \"host-a\"\nrank = 0\naddr = \"10.0.0.1\"\nssh = \"a\"\n[ports]\nhttp = 1\n";

    #[test]
    fn hosts_and_the_lock_host() {
        for text in [EXAMPLE, TOML] {
            let c = Hosts::parse(text).unwrap();
            let names: Vec<_> = c.hosts.iter().map(|h| (h.name.as_str(), h.rank)).collect();
            assert_eq!(names, [("host-a", 0), ("host-b", 1)]);
            assert_eq!((c.lock_index(), c.lock().name.as_str()), (1, "host-b"));
            assert_eq!(c.host("host-a").unwrap().addr, "10.0.0.1");
            assert!(c.host("host-c").is_none());
            let r: Vec<_> = c.remotes().iter().map(|h| h.name.as_str()).collect();
            assert_eq!(r, ["host-a"]);
        }
        let no_alias = Hosts::parse(&TOML.replace("ssh = \"a\"", "ssh = \"\"")).unwrap();
        assert!(no_alias.remotes().is_empty());
    }

    #[test]
    fn invalid_hosts_are_refused() {
        for (from, to, why) in [
            (
                "rank = 0",
                "rank = 1",
                "host ranks must be 0..1 each once (host host-b has rank 1)",
            ),
            (
                "rank = 1",
                "rank = 2",
                "host ranks must be 0..1 each once (host host-b has rank 2)",
            ),
            (
                "10.0.0.1",
                "host-a.local",
                "host host-a: addr \"host-a.local\" is not IPv4",
            ),
            (
                "name = \"host-a\"",
                "name = \"host-b\"",
                "host name \"host-b\" is listed twice",
            ),
            (
                "lock_host = \"host-b\"\n",
                "",
                "lock_host is missing: set the top-level key lock_host to the [[hosts]] name",
            ),
            (
                "lock_host = \"host-b\"",
                "lock_host = \"x\"",
                "lock_host \"x\" is not a [[hosts]] name (host-a, host-b): set the top-level key",
            ),
            ("ssh = \"a\"\n", "", "TOML parse error"),
            ("[ports]", "[ports", "TOML parse error"),
        ] {
            let bad = TOML.replace(from, to);
            assert_ne!(bad, TOML, "{from}");
            let e = Hosts::parse(&bad).unwrap_err();
            assert!(e.starts_with(why), "{why:?}: {e}");
        }
        assert_eq!(
            Hosts::parse("lock_host = \"a\"\n").unwrap_err(),
            "no [[hosts]]"
        );
    }

    #[test]
    fn load_names_the_file() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("leo.toml");
        let named = format!("{}: ", p.display());
        assert!(Hosts::load(&p).unwrap_err().starts_with(&named));
        std::fs::write(&p, "").unwrap();
        assert_eq!(Hosts::load(&p).unwrap_err(), format!("{named}no [[hosts]]"));
        std::fs::write(&p, TOML).unwrap();
        assert_eq!(Hosts::load(&p), Hosts::parse(TOML));
    }
}
