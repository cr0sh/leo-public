//! Prefix-cache tier statistics for `leoctl status`: one record per host, layout and rank, from which both the
//! human `prefix cache …` lines and `status --json`'s `prefix` array come. This Mac's records are read from its data
//! dir, every other leo.toml host's over ssh.
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::{Command, Output};

use crate::launch::{Cluster, Config, config_path};
use leo_paths::host::{Ssh, hostname};
#[derive(Debug, Deserialize, Serialize)]
struct TierStats {
    bytes: u64,
    budget: u64,
    blocks: u64,
    hits: u64,
}
/// The open's SSD index (stats files from older builds lack it: zeros, `index_ms` null).
#[derive(Debug, Default, Deserialize, Serialize)]
struct Startup {
    files: u64,
    compatible: u64,
    index_ms: Option<f64>,
}
/// Files deleted as incompatible or damaged, by reason.
#[derive(Debug, Default, Deserialize, Serialize)]
struct Invalid {
    build: u64,
    config: u64,
    layout: u64,
    format: u64,
    position: u64,
    damaged: u64,
}
#[derive(Debug, Deserialize, Serialize)]
struct Stats {
    rank: u32,
    memory: TierStats,
    ssd: TierStats,
    misses: u64,
    pending: u64,
    #[serde(default)]
    pending_bytes: u64,
    #[serde(default)]
    spilled: u64,
    #[serde(default)]
    retrying: u64,
    #[serde(default)]
    spill_drops: u64,
    writes: u64,
    write_ms: f64,
    write_skips: u64,
    #[serde(default)]
    reopened_blocks: u64,
    #[serde(default)]
    reopened_hits: u64,
    #[serde(default)]
    startup: Startup,
    #[serde(default)]
    invalid: Invalid,
    pid: u32,
    updated: u64,
}

/// One rank's prefix-cache statistics (`status --json`'s `prefix[]`, docs/ops.md §11).
#[derive(Debug, Serialize)]
pub(crate) struct Record {
    host: String,
    layout: String,
    #[serde(flatten)]
    stats: Stats,
}

/// Every host's prefix-cache records, and the hosts that could not be asked.
#[derive(Debug)]
pub(crate) struct Status {
    /// The hosts asked, this Mac first.
    pub(crate) hosts: Vec<String>,
    pub(crate) records: Vec<Record>,
    pub(crate) unreachable: Vec<String>,
}

impl Status {
    /// The human lines: each host's records, or `prefix cache <host>: none` / `unreachable`.
    pub(crate) fn lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        for host in &self.hosts {
            if self.unreachable.iter().any(|h| h == host) {
                lines.push(format!("prefix cache {host}: unreachable"));
                continue;
            }
            let before = lines.len();
            lines.extend(
                self.records
                    .iter()
                    .filter(|r| &r.host == host)
                    .map(|r| format_stats(&r.layout, &r.stats)),
            );
            if lines.len() == before {
                lines.push(format!("prefix cache {host}: none"));
            }
        }
        lines
    }
}

fn parse(raw: &str) -> Result<Stats, serde_json::Error> {
    serde_json::from_str(raw)
}

fn format_stats(layout: &str, s: &Stats) -> String {
    let i = &s.invalid;
    let foreign = i.config + i.layout + i.format + i.position;
    let index = s
        .startup
        .index_ms
        .map_or("running".into(), |ms| format!("{ms:.0}ms"));
    format!(
        "prefix cache {layout} rank{}: mem={}/{} B ({} blocks, {} hits) ssd={}/{} B ({} blocks, {} hits) misses={} pending={} ({} B, {} spilled, {} retrying) spill_drops={} writes={} write_ms={:.1} write_skips={} reopened={} blocks ({} hits) startup={}/{} files index={index} invalid=build:{} foreign:{foreign} damaged:{} pid={} updated={}",
        s.rank,
        s.memory.bytes,
        s.memory.budget,
        s.memory.blocks,
        s.memory.hits,
        s.ssd.bytes,
        s.ssd.budget,
        s.ssd.blocks,
        s.ssd.hits,
        s.misses,
        s.pending,
        s.pending_bytes,
        s.spilled,
        s.retrying,
        s.spill_drops,
        s.writes,
        s.write_ms,
        s.write_skips,
        s.reopened_blocks,
        s.reopened_hits,
        s.startup.compatible,
        s.startup.files,
        i.build,
        i.damaged,
        s.pid,
        s.updated
    )
}

fn record(host: &str, layout: String, stats: Stats) -> Record {
    Record {
        host: host.into(),
        layout,
        stats,
    }
}

/// Every rank's records under this Mac's `root`, as `host`'s.
fn local_records(host: &str, root: &Path) -> Vec<Record> {
    let rank_files = |layout: &Path| -> Vec<std::path::PathBuf> {
        std::fs::read_dir(layout)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with("rank"))
            .map(|e| e.path().join("stats.json"))
            .collect()
    };
    let mut records: Vec<Record> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .flat_map(|entry| {
            let layout = entry.file_name().to_string_lossy().into_owned();
            rank_files(&entry.path())
                .into_iter()
                .filter_map(|f| parse(&std::fs::read_to_string(f).ok()?).ok())
                .map(|stats| record(host, layout.clone(), stats))
                .collect::<Vec<_>>()
        })
        .collect();
    records.sort_by(|a, b| (&a.layout, a.stats.rank).cmp(&(&b.layout, b.stats.rank)));
    records
}

/// A remote host's records, or None when it could not be asked.
fn remote_records(host: &str, result: std::io::Result<Output>) -> Option<Vec<Record>> {
    let out = result.ok()?;
    if !out.status.success() {
        return None;
    }
    let text = std::str::from_utf8(&out.stdout).ok()?;
    let mut fields = text.split('\0');
    let mut records = Vec::new();
    while let Some(path) = fields.next() {
        if path.is_empty() {
            continue;
        }
        let Some(json) = fields.next() else { break };
        let layout = Path::new(path)
            .parent()?
            .parent()?
            .file_name()?
            .to_string_lossy()
            .into_owned();
        if let Ok(stats) = parse(json) {
            records.push(record(host, layout, stats));
        }
    }
    Some(records)
}

/// The remote command printing `<path>\0<stats.json>\0` for every rank's stats file under the remote data dir's
/// `prefix-cache` (resolved by the remote shell, `leo_paths::sh`).
fn remote_script() -> String {
    let root = leo_paths::sh::join(leo_paths::sh::DATA_DIR, "prefix-cache");
    format!(
        r#"sh -c 'for f in {root}/*/rank*/stats.json; do [ -f "$f" ] || continue; printf "%s\0" "$f"; cat "$f"; printf "\0"; done'"#
    )
}

/// This Mac's name and every other host's (name, ssh alias), from leo.toml; without a usable config, this Mac's
/// `hostname` alone.
fn hosts() -> (String, Vec<(String, String)>) {
    match config_path()
        .and_then(|p| Config::load(&p))
        .and_then(Cluster::new)
    {
        Ok(cl) => (
            cl.cfg.hosts[cl.local].name.clone(),
            (0..cl.n())
                .filter(|&i| !cl.is_local(i))
                .map(|i| (cl.cfg.hosts[i].name.clone(), cl.cfg.hosts[i].ssh.clone()))
                .collect(),
        ),
        Err(_) => (hostname(), Vec::new()),
    }
}

pub(crate) fn status() -> Status {
    let (local, remote) = hosts();
    let mut records = local_records(&local, &leo_paths::prefix_cache_dir());
    let mut hosts = vec![local];
    let mut unreachable = Vec::new();
    if !std::env::var_os("LEOCTL_PREFIX_CACHE_REMOTE").is_some_and(|v| v.is_empty()) {
        for (name, alias) in remote {
            let ssh = Ssh {
                connect_s: 2,
                ..Ssh::COMMAND
            };
            let argv = ssh.argv(&[], &alias, Some(&remote_script()));
            let r = remote_records(
                &name,
                Command::new(&argv[0])
                    .args(&argv[1..])
                    .stdin(std::process::Stdio::null())
                    .output(),
            );
            match r {
                Some(r) => records.extend(r),
                None => unreachable.push(name.clone()),
            }
            hosts.push(name);
        }
    }
    Status {
        hosts,
        records,
        unreachable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::ExitStatusExt;

    const JSON: &str = r#"{"pid":4242,"updated":1796000000,"rank":0,"memory":{"bytes":0,"blocks":0,"budget":4294967296,"hits":0},"ssd":{"bytes":0,"blocks":0,"budget":68719476736,"hits":0},"misses":0,"pending":0,"writes":0,"write_ms":0.0,"write_skips":0}"#;

    fn ok(stdout: Vec<u8>) -> std::io::Result<Output> {
        Ok(Output {
            status: std::process::ExitStatus::from_raw(0),
            stdout,
            stderr: Vec::new(),
        })
    }

    const LOCAL: &str = "host-b";
    const REMOTE: &str = "host-a";

    fn lines(records: Vec<Record>, unreachable: &[&str]) -> Vec<String> {
        Status {
            hosts: vec![LOCAL.into(), REMOTE.into()],
            records,
            unreachable: unreachable.iter().map(|h| h.to_string()).collect(),
        }
        .lines()
    }

    #[test]
    fn parses_and_formats_stats() {
        let stats = parse(JSON).unwrap();
        let line = format_stats("abc", &stats);
        assert!(line.contains("rank0: mem=0/4294967296 B (0 blocks, 0 hits)"));
        assert!(line.contains("ssd=0/68719476736 B (0 blocks, 0 hits)"));
        assert!(line.contains(
            "misses=0 pending=0 (0 B, 0 spilled, 0 retrying) spill_drops=0 writes=0 write_ms=0.0"
        ));
        assert!(
            line.contains("reopened=0 blocks (0 hits) startup=0/0 files index=running invalid=build:0 foreign:0 damaged:0"),
            "an older stats file reads with defaults: {line}"
        );
        assert!(parse("{}").is_err());
        // Today's shape.
        let now = JSON.replace(
            "\"pid\"",
            r#""pending_bytes":7,"spilled":1,"retrying":1,"spill_drops":2,"reopened_blocks":5,"reopened_hits":3,"startup":{"files":9,"bytes":90,"compatible":6,"index_ms":12.4},"invalid":{"build":2,"config":0,"layout":0,"format":1,"position":0,"damaged":1},"pid""#,
        );
        let line = format_stats("abc", &parse(&now).unwrap());
        assert!(
            line.contains("pending=0 (7 B, 1 spilled, 1 retrying) spill_drops=2"),
            "{line}"
        );
        assert!(
            line.contains("reopened=5 blocks (3 hits) startup=6/9 files index=12ms invalid=build:2 foreign:1 damaged:1"),
            "{line}"
        );
    }

    #[test]
    fn local_lines_report_each_layout_and_rank_or_none() {
        let d = tempfile::tempdir().unwrap();
        for (layout, rank) in [("layout-b", 1), ("layout-a", 1), ("layout-a", 0)] {
            let stats = d.path().join(format!("{layout}/rank{rank}/stats.json"));
            std::fs::create_dir_all(stats.parent().unwrap()).unwrap();
            std::fs::write(
                stats,
                JSON.replace("\"rank\":0", &format!("\"rank\":{rank}")),
            )
            .unwrap();
        }
        let l = lines(local_records(LOCAL, d.path()), &[]);
        assert_eq!(l.len(), 4, "{l:?}");
        assert!(l[0].contains("prefix cache layout-a rank0:"), "{l:?}");
        assert!(l[1].contains("prefix cache layout-a rank1:"), "{l:?}");
        assert!(l[2].contains("prefix cache layout-b rank1:"), "{l:?}");
        assert_eq!(l[3], "prefix cache host-a: none");
        assert_eq!(
            lines(local_records(LOCAL, &d.path().join("missing")), &[]),
            ["prefix cache host-b: none", "prefix cache host-a: none"]
        );
    }

    #[test]
    fn remote_records_distinguish_empty_and_unreachable_hosts() {
        let empty = remote_records(REMOTE, ok(Vec::new())).unwrap();
        assert!(empty.is_empty());
        assert!(remote_records(REMOTE, Err(std::io::Error::other("offline"))).is_none());
        let failed = Output {
            status: std::process::ExitStatus::from_raw(255 << 8),
            stdout: Vec::new(),
            stderr: Vec::new(),
        };
        assert!(remote_records(REMOTE, Ok(failed)).is_none());
        assert_eq!(
            lines(Vec::new(), &[REMOTE]),
            [
                "prefix cache host-b: none",
                "prefix cache host-a: unreachable"
            ]
        );
        let data = format!("/home/u/.local/share/leo/prefix-cache/abc/rank0/stats.json\0{JSON}\0")
            .into_bytes();
        let l = lines(remote_records(REMOTE, ok(data)).unwrap(), &[]);
        assert_eq!(l.len(), 2);
        assert_eq!(l[0], "prefix cache host-b: none");
        assert!(l[1].contains("prefix cache abc rank0:"));
    }

    #[test]
    fn records_serialize_as_the_schema_v1_prefix_object() {
        let data = format!("/home/u/.local/share/leo/prefix-cache/abc/rank0/stats.json\0{JSON}\0")
            .into_bytes();
        let records = remote_records(REMOTE, ok(data)).unwrap();
        let v = serde_json::to_value(&records).unwrap();
        assert_eq!(
            v,
            serde_json::json!([{
                "host": "host-a", "layout": "abc", "rank": 0,
                "memory": {"bytes": 0, "budget": 4294967296u64, "blocks": 0, "hits": 0},
                "ssd": {"bytes": 0, "budget": 68719476736u64, "blocks": 0, "hits": 0},
                "misses": 0, "pending": 0, "pending_bytes": 0, "spilled": 0, "retrying": 0,
                "spill_drops": 0, "writes": 0, "write_ms": 0.0, "write_skips": 0,
                "reopened_blocks": 0, "reopened_hits": 0,
                "startup": {"files": 0, "compatible": 0, "index_ms": null},
                "invalid": {"build": 0, "config": 0, "layout": 0, "format": 0, "position": 0, "damaged": 0},
                "pid": 4242, "updated": 1796000000u64,
            }])
        );
        assert!(v[0]["write_ms"].is_f64());
    }

    /// The remote command finds every rank's stats under the remote host's data dir (here: a temp `HOME`, and an
    /// `XDG_DATA_HOME` with a space), as remote_records parses it.
    #[test]
    fn remote_script_reads_the_data_dir() {
        let d = tempfile::tempdir().unwrap();
        for (env, data) in [
            (
                vec![("HOME", d.path().join("h"))],
                d.path().join("h/.local/share/leo"),
            ),
            (
                vec![
                    ("HOME", d.path().join("h")),
                    ("XDG_DATA_HOME", d.path().join("x d")),
                ],
                d.path().join("x d/leo"),
            ),
        ] {
            let f = data.join("prefix-cache/lay/rank1/stats.json");
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(&f, JSON).unwrap();
            // ssh hands the command to the remote login shell
            let out = Command::new("/bin/zsh")
                .args(["-c", &remote_script()])
                .env_clear()
                .env("PATH", "/usr/bin:/bin")
                .envs(env)
                .output();
            let r = remote_records(REMOTE, out).unwrap();
            assert_eq!(r.len(), 1);
            assert_eq!(r[0].layout, "lay");
        }
    }
}
