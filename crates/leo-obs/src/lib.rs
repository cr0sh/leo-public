//! Leo's observability: one `tracing` setup for every binary (EnvFilter + fmt to stderr), traces to an
//! OTLP/HTTP endpoint (Jaeger), and metric rows to ClickHouse (`ops/clickhouse/leo.sql`), all configured by
//! leo.toml's `[observability]`. Export runs on its own threads; failures are counted and logged at most once a
//! minute and never fail a caller.
//!
//! - `init` once at the top of `main` (before any tokio runtime), `shutdown` before every `exit`.
//! - Rows: `rows::push`; a request's row through `request::Ctx`; `resources::start` for the sampler.

pub mod config;
mod otel;
pub mod power;
pub mod request;
pub mod resources;
pub mod rows;
pub mod sys;
pub mod thermal;
pub mod writer;

use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, RwLock, mpsc};
use std::time::{Duration, Instant};

use opentelemetry::trace::TraceContextExt;
use opentelemetry_sdk::trace::SdkTracerProvider;
use tracing_opentelemetry::OpenTelemetrySpanExt;
use tracing_subscriber::filter::{EnvFilter, LevelFilter, Targets};
use tracing_subscriber::prelude::*;

/// The process's row context, stamped into every row.
#[derive(Clone, Debug, Default)]
pub struct Context {
    /// The run id (`$LEO_RUN_DIR`'s basename for ranks).
    pub run: String,
    /// The short host name (`host-b`).
    pub host: String,
    pub rank: Option<u8>,
    /// The serve mode (`plain`, `d5`, ...), for request rows.
    pub decode_mode: String,
}

static CONTEXT: RwLock<Option<Context>> = RwLock::new(None);
static WRITER: OnceLock<writer::Writer> = OnceLock::new();
static PROVIDER: Mutex<Option<SdkTracerProvider>> = Mutex::new(None);
static SHUT: AtomicBool = AtomicBool::new(false);

/// The current row context.
pub fn context() -> Context {
    if let Some(c) = CONTEXT.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        return c.clone();
    }
    let mut w = CONTEXT.write().unwrap_or_else(|e| e.into_inner());
    w.get_or_insert_with(|| Context {
        host: hostname(),
        ..Default::default()
    })
    .clone()
}

fn update_context(f: impl FnOnce(&mut Context)) {
    context();
    let mut w = CONTEXT.write().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = w.as_mut() {
        f(c);
    }
}

/// Set the run id and serve mode stamped into rows (rank 0's serve, leoctl's launch).
pub fn set_context(run: &str, decode_mode: &str) {
    update_context(|c| {
        c.run = run.to_string();
        c.decode_mode = decode_mode.to_string();
    });
}

pub(crate) fn writer() -> Option<&'static writer::Writer> {
    WRITER.get()
}

/// Log to stderr only, for a remote process without a tunnel to the collectors.
pub fn init_stderr() {
    let _ = tracing_subscriber::registry()
        .with(stderr_layer())
        .try_init();
}

fn stderr_layer() -> impl tracing_subscriber::Layer<tracing_subscriber::Registry> {
    let env = EnvFilter::builder()
        .with_default_directive(LevelFilter::INFO.into())
        .from_env_lossy();
    let ansi = std::io::stderr().is_terminal();
    tracing_subscriber::fmt::layer()
        .with_writer(std::io::stderr)
        .with_ansi(ansi)
        .with_filter(env)
}

/// Set up logging, traces and rows for `service` (`leo-rank`, `leoctl`, `leo-shmd`). Logs: EnvFilter from
/// `RUST_LOG` (default `info`) on the fmt layer to stderr. Traces: when `[observability] otlp_endpoint` is set,
/// spans of `leo*` targets at info and above. Rows: when `clickhouse_url` and the password are there. Never fails:
/// what cannot start is logged and left off. Call once, before any tokio runtime starts; later calls do nothing.
pub fn init(service: &'static str, rank: Option<usize>) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| init_once(service, rank));
}

fn init_once(service: &'static str, rank: Option<usize>) {
    update_context(|c| c.rank = rank.and_then(|r| u8::try_from(r).ok()));
    let host = context().host;
    let (cfg, cfg_err) = match config::ObsConfig::load() {
        Ok(c) => (c, None),
        Err(e) => (config::ObsConfig::default(), Some(e)),
    };

    let mut otel_err = None;
    let otel = cfg.otlp_endpoint.as_deref().and_then(|ep| {
        // The exporter builds a reqwest blocking client; never inside a tokio runtime, so on a thread of its own.
        let ep = ep.to_string();
        let ratio = cfg.trace_sampling;
        let h = host.clone();
        let built = std::thread::spawn(move || otel::provider(service, rank, &h, &ep, ratio))
            .join()
            .unwrap_or_else(|_| Err("building the OTLP exporter panicked".into()));
        match built {
            Ok(p) => {
                let tracer = otel::tracer(&p, service);
                *PROVIDER.lock().unwrap_or_else(|e| e.into_inner()) = Some(p);
                let only_leo = Targets::new()
                    .with_target("leo", LevelFilter::INFO)
                    .with_default(LevelFilter::OFF);
                Some(
                    tracing_opentelemetry::layer()
                        .with_tracer(tracer)
                        .with_filter(only_leo),
                )
            }
            Err(e) => {
                otel_err = Some(e);
                None
            }
        }
    });
    let _ = tracing_subscriber::registry()
        .with(stderr_layer())
        .with(otel)
        .try_init();

    if let Some(e) = cfg_err {
        tracing::warn!("leo-obs: {e}; traces and rows are off");
    }
    if let Some(e) = otel_err {
        tracing::warn!("leo-obs: {e}; traces are off");
    }
    if cfg.clickhouse_url.is_some() {
        match writer::WriterConfig::from_obs(&cfg, config::clickhouse_password()) {
            Ok(w) => {
                let _ = WRITER.set(writer::Writer::start(w));
            }
            Err(e) => tracing::warn!("leo-obs: {e}; ClickHouse rows are off"),
        }
    } else {
        tracing::debug!("leo-obs: no [observability] clickhouse_url; ClickHouse rows are off");
    }
}

/// Flush spans and rows, within `timeout` overall; later spans and rows are dropped. Idempotent: only the first
/// call does anything. Safe from any thread, a tokio runtime's included.
pub fn shutdown(timeout: Duration) {
    if SHUT.swap(true, Ordering::SeqCst) {
        return;
    }
    let deadline = Instant::now() + timeout;
    let provider = PROVIDER.lock().unwrap_or_else(|e| e.into_inner()).take();
    let spans = provider.map(|p| {
        let (tx, rx) = mpsc::channel();
        let spawned = std::thread::Builder::new()
            .name("leo-obs-shutdown".into())
            .spawn(move || {
                let _ = p.shutdown_with_timeout(timeout);
                let _ = tx.send(());
            });
        spawned.ok().map(|_| rx)
    });
    if let Some(w) = writer() {
        w.shutdown(deadline);
    }
    if let Some(Some(rx)) = spans {
        let _ = rx.recv_timeout(deadline.saturating_duration_since(Instant::now()));
    }
}

/// Write one machine-readable data line (`{line}\n`) to stdout and flush, ignoring I/O errors (e.g. a consumer
/// closing the pipe early with EPIPE must not panic or abort the process).
pub fn data_line(line: impl std::fmt::Display) {
    let stdout = std::io::stdout();
    write_data_line(stdout.lock(), line);
}

fn write_data_line(mut w: impl std::io::Write, line: impl std::fmt::Display) {
    let buf = format!("{line}\n");
    let _ = w.write_all(buf.as_bytes());
    let _ = w.flush();
}
/// The span's OpenTelemetry trace id in hex; "" when traces are off or the span is disabled.
pub fn trace_id(span: &tracing::Span) -> String {
    let cx = span.context();
    let sc = cx.span().span_context().clone();
    if sc.is_valid() {
        sc.trace_id().to_string()
    } else {
        String::new()
    }
}

/// The `throttle` field of rows and spans: `none` when unthrottled, else the power target in GPU watts per Mac
/// (`120`).
pub fn throttle_label(watts: Option<u16>) -> String {
    watts.map_or_else(|| "none".to_string(), |w| w.to_string())
}

/// The short host name (`host-b`), "" when unknown.
fn hostname() -> String {
    let full = leo_paths::host::hostname();
    full.split('.').next().unwrap_or("").to_string()
}

/// A rate limit for warnings: `ready` is true at most once per period.
#[derive(Debug)]
pub(crate) struct Every {
    period: Duration,
    last: Option<Instant>,
}

impl Every {
    pub(crate) fn minute() -> Every {
        Every {
            period: Duration::from_secs(60),
            last: None,
        }
    }

    pub(crate) fn ready(&mut self) -> bool {
        let now = Instant::now();
        if self
            .last
            .is_some_and(|l| now.duration_since(l) < self.period)
        {
            return false;
        }
        self.last = Some(now);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_log_file_has_no_ansi() {
        const CHILD: &str = "LEO_OBS_LOG_TEST_CHILD";
        if std::env::var_os(CHILD).is_some() {
            init("leo-rank", Some(0));
            tracing::info!("rank log marker");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rank.log");
        let file = std::fs::File::create(&path).unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tests::rank_log_file_has_no_ansi", "--nocapture"])
            .env(CHILD, "1")
            .env("RUST_LOG", "info")
            .env("LEO_CONFIG", "/dev/null")
            .stderr(file)
            .status()
            .unwrap();
        assert!(status.success());
        let log = std::fs::read(&path).unwrap();
        assert!(String::from_utf8_lossy(&log).contains("rank log marker"));
        assert!(!log.contains(&0x1b), "{log:?}");
    }

    #[test]
    fn every_minute_limits() {
        let mut e = Every::minute();
        assert!(e.ready());
        assert!(!e.ready());
    }

    #[test]
    fn throttle_labels() {
        assert_eq!(throttle_label(None), "none");
        assert_eq!(throttle_label(Some(120)), "120");
        assert_eq!(throttle_label(Some(1500)), "1500");
    }

    #[test]
    fn off_without_init() {
        // No init in unit tests: rows and traces are no-ops that never fail.
        assert!(writer().is_none());
        rows::push(rows::LaunchRow::default());
        resources::sample_now("request_start", "x");
        assert_eq!(trace_id(&tracing::Span::current()), "");
        assert!(!context().host.is_empty());
    }

    #[test]
    fn trace_id_with_an_otel_layer() {
        use opentelemetry::trace::TracerProvider as _;
        let p = SdkTracerProvider::builder().build();
        let sub = tracing_subscriber::registry()
            .with(tracing_opentelemetry::layer().with_tracer(p.tracer("t")));
        tracing::subscriber::with_default(sub, || {
            let s = tracing::info_span!("request");
            let id = trace_id(&s);
            assert_eq!(id.len(), 32, "{id}");
            assert_eq!(trace_id(&tracing::info_span!(parent: &s, "engine")), id);
        });
    }

    #[test]
    fn data_line_writes_one_flushed_line() {
        struct CountingWriter {
            buf: Vec<u8>,
            writes: usize,
            flushes: usize,
        }
        impl std::io::Write for CountingWriter {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.writes += 1;
                self.buf.extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                self.flushes += 1;
                Ok(())
            }
        }

        let mut w = CountingWriter {
            buf: Vec::new(),
            writes: 0,
            flushes: 0,
        };
        write_data_line(&mut w, r#"{"schema":1,"event":"ready"}"#);
        assert_eq!(w.buf, b"{\"schema\":1,\"event\":\"ready\"}\n");
        assert_eq!(w.writes, 1);
        assert_eq!(w.flushes, 1);
    }

    #[test]
    fn data_line_ignores_broken_pipe() {
        struct BrokenPipe;
        impl std::io::Write for BrokenPipe {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe))
            }
        }

        write_data_line(BrokenPipe, "ignored");
    }
}
