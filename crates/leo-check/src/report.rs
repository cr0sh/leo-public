//! The stage's report: per host, staging and transfer, admission waits, GPU-test wall seconds, process count and
//! the GPU-lock waits of its test processes (from their stderr: "-" none, "<60" under a minute,
//! ">=N" a lower bound with 60 s granularity); the quiet-hours throttle;
//! the coverage lines; the fallback, lost-share and failure reasons. Written to a file in the check's work dir and
//! printed.

use serde::{Deserialize, Serialize};

/// The GPU-lock waits a test process reported on stderr ([`Waits::feed`] each line).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Waits {
    lock: Option<u64>,
}

fn so_far(line: &str) -> u64 {
    // "... (N s so far)"
    line.rsplit_once('(')
        .and_then(|(_, r)| r.strip_suffix(" s so far)"))
        .and_then(|n| n.trim().parse().ok())
        .unwrap_or(0)
}

impl Waits {
    pub fn feed(&mut self, line: &str) {
        let line = line.trim_end();
        if line.contains("waiting for GPU tests") {
            self.lock = Some(self.lock.unwrap_or(0).max(so_far(line)));
        }
    }

    pub fn lock(&self) -> String {
        match self.lock {
            None => "-".into(),
            Some(0) => "<60".into(),
            Some(n) => format!(">={n}"),
        }
    }
}

/// One test process's line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Proc {
    pub unit: String,
    pub secs: f64,
    pub code: i32,
    pub waits: Waits,
}

/// One host's numbers.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HostTiming {
    pub host: String,
    pub staging_secs: f64,
    pub transfer_bytes: u64,
    pub admission_wait_secs: f64,
    /// The number of admitted chunks, not the number planned.
    pub chunks: usize,
    pub procs: Vec<Proc>,
}

impl HostTiming {
    pub fn staged(host: String, staging_secs: f64, transfer_bytes: u64) -> Self {
        Self {
            host,
            staging_secs,
            transfer_bytes,
            ..Self::default()
        }
    }

    pub fn admitted(&mut self, waited_secs: f64) {
        self.chunks += 1;
        self.admission_wait_secs += waited_secs;
    }

    pub fn gpu_secs(&self) -> f64 {
        self.procs.iter().fold(0.0, |a, p| a + p.secs)
    }

    pub fn lines(&self) -> Vec<String> {
        let mut v = vec![format!(
            "{}: GPU tests {:.1} s in {} processes{}{}",
            self.host,
            self.gpu_secs(),
            self.procs.len(),
            if self.chunks > 0 || self.staging_secs > 0.0 || self.transfer_bytes > 0 {
                format!(
                    ", {} chunks, admission wait {:.1} s, staging {:.1} s ({} MB sent)",
                    self.chunks,
                    self.admission_wait_secs,
                    self.staging_secs,
                    self.transfer_bytes / 1_000_000
                )
            } else {
                String::new()
            },
            {
                let waited: Vec<_> = self
                    .procs
                    .iter()
                    .filter(|p| p.waits.lock.is_some())
                    .map(|p| format!("{} lock {}", p.unit, p.waits.lock()))
                    .collect();
                if waited.is_empty() {
                    String::new()
                } else {
                    format!("; waits: {}", waited.join(", "))
                }
            }
        )];
        let mut slow: Vec<&Proc> = self.procs.iter().collect();
        slow.sort_by(|a, b| b.secs.total_cmp(&a.secs));
        for p in slow.iter().take(5) {
            v.push(format!(
                "    {:<40} {:8.1}  exit {}",
                p.unit, p.secs, p.code
            ));
        }
        v
    }
}

/// The report: a list of lines, printed and written as they are.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub lines: Vec<String>,
}

impl Report {
    pub fn push(&mut self, l: impl Into<String>) {
        self.lines.push(l.into());
    }

    pub fn text(&self) -> String {
        self.lines.iter().map(|l| format!("{l}\n")).collect()
    }

    /// Writes the report to `path` (best effort) and prints it on stderr.
    pub fn emit(&self, path: Option<&std::path::Path>) {
        if let Some(p) = path {
            let _ = std::fs::write(p, self.text());
        }
        eprint!("== GPU test distribution ==\n{}", self.text());
    }
}

/// The quiet-hours line from `leoctl --json quiet status` output, labelled; None when it does not read.
pub fn quiet_line(stdout: &str) -> Option<String> {
    let v = stdout
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .find(|v| v["event"] == "quiet_status")?;
    let throttle = v
        .get("throttle")
        .map(|t| t.to_string().trim_matches('"').to_string())?;
    Some(if throttle == "none" {
        "quiet hours: not throttled".into()
    } else {
        format!("quiet hours: GPU throttled ({throttle}): these numbers are throttled")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_as_check_runner_reads_them() {
        let mut w = Waits::default();
        assert_eq!(w.lock(), "-");
        w.feed("waiting for GPU tests (/s/gpu.lock): held by pid 4 x\n");
        assert_eq!(w.lock(), "<60");
        w.feed("still waiting for GPU tests (/s/gpu.lock) (120 s so far)");
        assert_eq!(w.lock(), ">=120");
        assert_eq!(serde_json::json!(w), serde_json::json!({"lock": 120}));
    }

    #[test]
    fn host_lines_and_timing() {
        let mut h = HostTiming::staged("host-a".into(), 3.0, 5_000_000);
        assert_eq!(h.chunks, 0);
        assert!(h.lines()[0].contains("0 chunks, admission wait 0.0 s, staging 3.0 s"));
        h.admitted(1.5);
        h.procs.push(Proc {
            unit: "m/lib/m#a::b".into(),
            secs: 2.0,
            code: 0,
            waits: Waits::default(),
        });
        assert_eq!(
            h.lines()[0],
            "host-a: GPU tests 2.0 s in 1 processes, 1 chunks, admission wait 1.5 s, staging 3.0 s (5 MB sent)"
        );
        h.procs[0].waits.feed("waiting for GPU tests (/s/gpu.lock)");
        assert!(h.lines()[0].ends_with("; waits: m/lib/m#a::b lock <60"));
        assert_eq!(
            quiet_line("{\"schema\":1,\"event\":\"quiet_status\",\"throttle\":\"80\"}\n").unwrap(),
            "quiet hours: GPU throttled (80): these numbers are throttled"
        );
        assert!(quiet_line("junk").is_none());
    }
}
