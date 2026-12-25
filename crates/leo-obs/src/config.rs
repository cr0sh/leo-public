//! `[observability]` in leo.toml. An absent file or section turns everything off (the fmt log stays).

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

/// The `[observability]` section. Every key is optional; an absent endpoint or URL turns that part off.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct ObsConfig {
    /// OTLP/HTTP traces endpoint (`http://127.0.0.1:14318/v1/traces`); None: no traces.
    pub otlp_endpoint: Option<String>,
    /// The ratio of request traces sampled (ParentBased(TraceIdRatioBased)); 1.0 keeps all.
    pub trace_sampling: f64,
    /// ClickHouse HTTP URL (`http://127.0.0.1:8123`); None: no rows.
    pub clickhouse_url: Option<String>,
    /// The database the tables live in (ops/clickhouse/leo.sql).
    pub clickhouse_database: String,
    /// The ClickHouse user; its password comes from `$LEO_CLICKHOUSE_PASSWORD` or the 0600 file
    /// `clickhouse-password` beside the config ([`password_path`]), never from leo.toml.
    pub clickhouse_user: String,
    /// Seconds between two `resources` samples.
    pub resources_interval_s: u64,
    /// Rows per insert batch (a batch is sent as soon as it is full).
    pub batch_size: usize,
    /// Milliseconds a row waits at most before its batch is sent.
    pub flush_interval_ms: u64,
    /// The row buffer's bound; beyond it the oldest row is dropped and counted.
    pub max_buffer: usize,
}

impl Default for ObsConfig {
    fn default() -> ObsConfig {
        ObsConfig {
            otlp_endpoint: None,
            trace_sampling: 1.0,
            clickhouse_url: None,
            clickhouse_database: "leo".into(),
            clickhouse_user: "default".into(),
            resources_interval_s: 10,
            batch_size: 100,
            flush_interval_ms: 2000,
            max_buffer: 10_000,
        }
    }
}

#[derive(Deserialize)]
struct File {
    #[serde(default)]
    observability: Option<ObsConfig>,
}

impl ObsConfig {
    /// The section from leo.toml's text; no section: everything off. Other keys and tables are ignored.
    pub fn parse(text: &str) -> Result<ObsConfig, String> {
        let f: File = toml::from_str(text).map_err(|e| format!("leo.toml: {e}"))?;
        let mut c = f.observability.unwrap_or_default();
        if !(0.0..=1.0).contains(&c.trace_sampling) {
            return Err(format!(
                "leo.toml [observability] trace_sampling {} is not in [0, 1]",
                c.trace_sampling
            ));
        }
        c.batch_size = c.batch_size.max(1);
        c.max_buffer = c.max_buffer.max(1);
        c.resources_interval_s = c.resources_interval_s.max(1);
        let blank = |s: &mut Option<String>| {
            if s.as_deref().is_some_and(|s| s.trim().is_empty()) {
                *s = None;
            }
        };
        blank(&mut c.otlp_endpoint);
        blank(&mut c.clickhouse_url);
        Ok(c)
    }

    /// The config of this process: `$LEO_CONFIG`, else `${XDG_CONFIG_HOME:-~/.config}/leo/leo.toml`
    /// (`leo_paths::config_file`). A missing file means off; an unreadable or invalid one too, with the reason as
    /// the error.
    pub fn load() -> Result<ObsConfig, String> {
        let Ok(paths) = leo_paths::Paths::from_env() else {
            return Ok(ObsConfig::default());
        };
        let path = paths.config_file();
        match std::fs::read_to_string(path) {
            Ok(text) => ObsConfig::parse(&text).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(ObsConfig::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    pub fn resources_interval(&self) -> Duration {
        Duration::from_secs(self.resources_interval_s)
    }

    pub fn flush_interval(&self) -> Duration {
        Duration::from_millis(self.flush_interval_ms)
    }
}

/// The ClickHouse password file, `clickhouse-password` beside the config (`leo_paths::clickhouse_password`).
pub fn password_path() -> Option<PathBuf> {
    leo_paths::Paths::from_env()
        .ok()
        .map(|p| p.clickhouse_password())
}

/// The ClickHouse password: `$LEO_CLICKHOUSE_PASSWORD` when set, else the password file. Ok(None): neither exists.
/// The error never contains the password.
pub fn clickhouse_password() -> Result<Option<String>, String> {
    if let Ok(p) = std::env::var("LEO_CLICKHOUSE_PASSWORD")
        && !p.is_empty()
    {
        return Ok(Some(p));
    }
    match password_path() {
        Some(p) => read_password_file(&p),
        None => Ok(None),
    }
}

/// The password in `path` (its first line). Ok(None): no file. Refused when group or others may read or write it
/// (the mode must be 0600 or 0400).
pub fn read_password_file(path: &Path) -> Result<Option<String>, String> {
    use std::os::unix::fs::PermissionsExt;
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let mode = meta.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        return Err(format!(
            "{}: mode {mode:04o}, want 0600 (chmod 600 it); not used",
            path.display()
        ));
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let pw = text.lines().next().unwrap_or("").trim().to_string();
    Ok((!pw.is_empty()).then_some(pw))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn absent_section_is_off() {
        let c = ObsConfig::parse("rdma_dev = \"rdma_en4\"\n[ports]\nhttp = 1\n").unwrap();
        assert_eq!(c, ObsConfig::default());
        assert!(c.otlp_endpoint.is_none() && c.clickhouse_url.is_none());
    }

    #[test]
    fn defaults_fill_missing_keys() {
        let c = ObsConfig::parse("[observability]\nclickhouse_url = \"http://127.0.0.1:8123\"\n")
            .unwrap();
        assert_eq!(c.clickhouse_url.as_deref(), Some("http://127.0.0.1:8123"));
        assert_eq!(c.otlp_endpoint, None);
        assert_eq!(c.trace_sampling, 1.0);
        assert_eq!(c.clickhouse_database, "leo");
        assert_eq!(c.clickhouse_user, "default");
        assert_eq!(c.resources_interval(), Duration::from_secs(10));
        assert_eq!((c.batch_size, c.max_buffer), (100, 10_000));
        assert_eq!(c.flush_interval(), Duration::from_millis(2000));
    }

    #[test]
    fn repo_leo_toml_parses() {
        let c = ObsConfig::parse(include_str!("../../../leo.example.toml")).unwrap();
        assert_eq!(
            c.otlp_endpoint.as_deref(),
            Some("http://127.0.0.1:14318/v1/traces")
        );
        assert_eq!(c.clickhouse_url.as_deref(), Some("http://127.0.0.1:8123"));
        assert_eq!(c.clickhouse_database, "leo");
    }

    #[test]
    fn blank_endpoint_is_off_and_bad_ratio_refused() {
        let c = ObsConfig::parse("[observability]\notlp_endpoint = \"\"\n").unwrap();
        assert_eq!(c.otlp_endpoint, None);
        assert!(ObsConfig::parse("[observability]\ntrace_sampling = 2.0\n").is_err());
    }

    #[test]
    fn password_file_needs_0600() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("pw");
        assert_eq!(read_password_file(&p), Ok(None));
        std::fs::write(&p, "s3cret-pw\n").unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
        let e = read_password_file(&p).unwrap_err();
        assert!(e.contains("0644") && !e.contains("s3cret-pw"), "{e}");
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o640)).unwrap();
        assert!(read_password_file(&p).is_err());
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(read_password_file(&p), Ok(Some("s3cret-pw".into())));
    }
}
