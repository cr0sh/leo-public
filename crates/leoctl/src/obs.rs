//! leoctl's part of the observability (`leo_obs`): the `[observability]` collectors' loopback ports, which the
//! ssh of a remote rank forwards back to this Mac (`-R 127.0.0.1:P:127.0.0.1:P`), and the `launches` rows.

use leo_obs::config::ObsConfig;
use leo_obs::rows::{self, LaunchRow};
use std::time::Instant;

/// The port of `url` when it is on this Mac's loopback (`http://127.0.0.1:P/...` or `localhost`; no port: the
/// scheme's), else None: only loopback collectors need a forward.
pub(crate) fn loopback_port(url: &str) -> Option<u16> {
    let (scheme, rest) = url.split_once("://")?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let authority = authority.rsplit_once('@').map_or(authority, |(_, a)| a);
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) => (h, p.parse().ok()?),
        None => (authority, if scheme == "https" { 443 } else { 80 }),
    };
    matches!(host, "127.0.0.1" | "localhost").then_some(port)
}

/// The collectors a remote rank reaches through ssh: loopback OTLP and ClickHouse endpoints.
pub(crate) fn reverse_ports(obs: &ObsConfig) -> Vec<u16> {
    let urls = [obs.otlp_endpoint.as_deref(), obs.clickhouse_url.as_deref()];
    let mut v = Vec::new();
    for p in urls.into_iter().flatten().filter_map(loopback_port) {
        if !v.contains(&p) {
            v.push(p);
        }
    }
    v
}

/// leo-rank's serving mode when `--decode` is not given: `leo_rank::rank::DEFAULT_SERVE_MODE` (leoctl does not link
/// leo-rank; a leo-rank test pins that it prints as this). The `ready` event's `decode` (docs/ops.md §11).
pub(crate) const DEFAULT_DECODE: &str = "d5";

/// The `ready` event's `decode`: `--decode`'s value among leo-rank's args, else [`DEFAULT_DECODE`].
pub(crate) fn decode_or_default(args: &[String]) -> String {
    let d = decode_arg(args);
    if d.is_empty() {
        DEFAULT_DECODE.into()
    } else {
        d
    }
}

/// `--decode`'s value among leo-rank's args; "" when not given (leo-rank's default, or not a serve).
pub(crate) fn decode_arg(args: &[String]) -> String {
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--decode" {
            return it.next().cloned().unwrap_or_default();
        }
        if let Some(v) = a.strip_prefix("--decode=") {
            return v.to_string();
        }
    }
    String::new()
}

/// What every `launches` row of one launch (or cooperative service) carries.
pub(crate) struct LaunchRows {
    /// The run dir's name (`<stamp>-<label>`).
    pub run: String,
    /// `run`, `serve` or `cooperative`.
    pub kind: &'static str,
    pub label: String,
    pub decode: String,
    /// The launch's start; None: `since_launch_ms` is null.
    pub t0: Option<Instant>,
    /// The effective throttle at launch (`none` / the target GPU watts per Mac).
    pub throttle: String,
}

impl LaunchRows {
    pub(crate) fn row(&self, event: &str, exit_code: Option<i32>) -> LaunchRow {
        LaunchRow {
            run: self.run.clone(),
            event: event.into(),
            kind: self.kind.into(),
            label: self.label.clone(),
            decode_mode: self.decode.clone(),
            since_launch_ms: self.t0.map(|t| t.elapsed().as_secs_f64() * 1e3),
            exit_code,
            throttle: self.throttle.clone(),
            ..Default::default()
        }
    }

    /// Pushes the `event` row (never blocks; a no-op when rows are off).
    pub(crate) fn push(&self, event: &str, exit_code: Option<i32>) {
        rows::push(self.row(event, exit_code));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_ports_only() {
        assert_eq!(
            loopback_port("http://127.0.0.1:14318/v1/traces"),
            Some(14318)
        );
        assert_eq!(loopback_port("http://127.0.0.1:8123"), Some(8123));
        assert_eq!(loopback_port("http://localhost:8123/"), Some(8123));
        assert_eq!(loopback_port("http://u:p@127.0.0.1:9000/x"), Some(9000));
        assert_eq!(loopback_port("http://127.0.0.1/v1/traces"), Some(80));
        assert_eq!(loopback_port("https://localhost"), Some(443));
        assert_eq!(loopback_port("http://10.0.0.2:8123"), None);
        assert_eq!(loopback_port("http://127.0.0.1:x"), None);
        assert_eq!(loopback_port("127.0.0.1:8123"), None);
    }

    #[test]
    fn reverse_ports_from_the_section() {
        let repo = include_str!("../../../leo.example.toml");
        let obs = ObsConfig::parse(repo).unwrap();
        assert_eq!(reverse_ports(&obs), [14318, 8123]);
        let none = ObsConfig::parse("rdma_dev = \"x\"\n").unwrap();
        assert!(reverse_ports(&none).is_empty());
        let same = ObsConfig::parse(
            "[observability]\notlp_endpoint = \"http://127.0.0.1:9/v1/traces\"\n\
             clickhouse_url = \"http://localhost:9\"\n",
        )
        .unwrap();
        assert_eq!(reverse_ports(&same), [9]);
        let remote = ObsConfig::parse(
            "[observability]\notlp_endpoint = \"http://192.0.2.9:4318/v1/traces\"\n",
        )
        .unwrap();
        assert!(reverse_ports(&remote).is_empty());
    }

    #[test]
    fn decode_from_args() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(decode_arg(&a(&["--decode", "plain"])), "plain");
        assert_eq!(decode_arg(&a(&["--x", "--decode=d5"])), "d5");
        assert_eq!(decode_arg(&a(&["bench"])), "");
        assert_eq!(decode_arg(&a(&["--decode"])), "");
        assert_eq!(decode_or_default(&a(&["--decode", "plain"])), "plain");
        assert_eq!(decode_or_default(&a(&[])), DEFAULT_DECODE);
        assert_eq!(
            DEFAULT_DECODE, "d5",
            "leo_rank::rank::DEFAULT_SERVE_MODE and docs/ops.md §11"
        );
    }

    #[test]
    fn launch_rows_reach_the_sink() {
        let cap = rows::capture();
        let l = LaunchRows {
            run: "20261202T000000Z-obs-test".into(),
            kind: "serve",
            label: "obs-test-launch-rows".into(),
            decode: "d5".into(),
            t0: Some(Instant::now()),
            throttle: "50".into(),
        };
        l.push("launch", None);
        l.push("exit", Some(143));
        let mine: Vec<_> = cap
            .take_table("launches")
            .into_iter()
            .filter(|r| r["label"] == "obs-test-launch-rows")
            .collect();
        assert_eq!(mine.len(), 2, "{mine:?}");
        assert_eq!(mine[0]["event"], "launch");
        assert_eq!(mine[0]["run"], "20261202T000000Z-obs-test");
        assert_eq!(mine[0]["kind"], "serve");
        assert_eq!(mine[0]["decode_mode"], "d5");
        assert!(mine[0]["exit_code"].is_null());
        assert_eq!(mine[0]["throttle"], "50");
        assert!(mine[0]["since_launch_ms"].as_f64().unwrap() >= 0.0);
        assert_eq!(mine[1]["event"], "exit");
        assert_eq!(mine[1]["exit_code"], 143);
        assert!(!mine[1]["host"].as_str().unwrap().is_empty());
        let none = LaunchRows { t0: None, ..l };
        assert!(none.row("preempt", None).since_launch_ms.is_none());
    }
}
