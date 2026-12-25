//! The ClickHouse row writer (the agent's metrics-export pattern): one std thread, one bounded buffer for every
//! table, batched `INSERT ... FORMAT JSONEachRow` per table with a deterministic `insert_deduplication_token`,
//! retries with the same body and token (backoff 1–60 s) that skip tables already acknowledged, drop-oldest at the
//! bound. Failures and drops are counted and logged at most once a minute; nothing here ever fails a caller.

use std::collections::{BTreeMap, VecDeque};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::Every;

/// Where and how the writer sends.
#[derive(Clone)]
pub struct WriterConfig {
    /// `http://127.0.0.1:8123`.
    pub url: String,
    pub database: String,
    pub user: String,
    /// Sent as `X-ClickHouse-Key`; never logged.
    pub password: String,
    pub batch_size: usize,
    pub flush_interval: Duration,
    pub max_buffer: usize,
    /// First retry delay; doubles per failure up to `backoff_max`.
    pub backoff_min: Duration,
    pub backoff_max: Duration,
    /// Per-request timeout.
    pub timeout: Duration,
}

impl WriterConfig {
    /// The writer `cfg` asks for, given the password lookup's result. Ok(None): rows are off, and why.
    pub fn from_obs(
        cfg: &crate::config::ObsConfig,
        password: Result<Option<String>, String>,
    ) -> Result<WriterConfig, String> {
        let Some(url) = cfg.clickhouse_url.clone() else {
            return Err("no [observability] clickhouse_url".into());
        };
        let password = match password {
            Ok(Some(p)) => p,
            Ok(None) => {
                return Err(
                    "no ClickHouse password ($LEO_CLICKHOUSE_PASSWORD or ~/.config/leo/clickhouse-password)"
                        .into(),
                );
            }
            Err(e) => return Err(e),
        };
        Ok(WriterConfig {
            url,
            database: cfg.clickhouse_database.clone(),
            user: cfg.clickhouse_user.clone(),
            password,
            batch_size: cfg.batch_size,
            flush_interval: cfg.flush_interval(),
            max_buffer: cfg.max_buffer,
            backoff_min: Duration::from_secs(1),
            backoff_max: Duration::from_secs(60),
            timeout: Duration::from_secs(5),
        })
    }
}

impl std::fmt::Debug for WriterConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WriterConfig")
            .field("url", &self.url)
            .field("database", &self.database)
            .field("user", &self.user)
            .field("password", &"<redacted>")
            .finish_non_exhaustive()
    }
}

struct State {
    rows: VecDeque<(&'static str, String)>,
    dropped: u64,
    failures: u64,
    stop: Option<Instant>,
}

struct Shared {
    st: Mutex<State>,
    cv: Condvar,
    batch_size: usize,
    max_buffer: usize,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// A running writer. Dropping it does not stop the thread; call `shutdown`.
pub struct Writer {
    shared: Arc<Shared>,
    done: Mutex<Option<mpsc::Receiver<bool>>>,
}

impl Writer {
    /// Start the writer thread. Its log events go to the dispatcher current here.
    pub fn start(cfg: WriterConfig) -> Writer {
        let shared = Arc::new(Shared {
            st: Mutex::new(State {
                rows: VecDeque::new(),
                dropped: 0,
                failures: 0,
                stop: None,
            }),
            cv: Condvar::new(),
            batch_size: cfg.batch_size.max(1),
            max_buffer: cfg.max_buffer.max(1),
        });
        let (tx, rx) = mpsc::channel();
        let dispatch = tracing::dispatcher::get_default(|d| d.clone());
        let sh = shared.clone();
        let spawned = std::thread::Builder::new()
            .name("leo-obs-rows".into())
            .spawn(move || {
                let sent = tracing::dispatcher::with_default(&dispatch, || run(cfg, &sh));
                let _ = tx.send(sent);
            });
        if let Err(e) = spawned {
            tracing::warn!("leo-obs: cannot start the ClickHouse writer thread: {e}; rows are off");
        }
        Writer {
            shared,
            done: Mutex::new(Some(rx)),
        }
    }

    /// Queue one JSON line for `table`. At the bound the oldest queued row is dropped and counted.
    pub fn push(&self, table: &'static str, line: String) {
        let mut st = self.shared.lock();
        if st.stop.is_some() {
            return;
        }
        if st.rows.len() >= self.shared.max_buffer {
            st.rows.pop_front();
            st.dropped += 1;
        }
        st.rows.push_back((table, line));
        if st.rows.len() >= self.shared.batch_size {
            self.shared.cv.notify_one();
        }
    }

    /// Rows dropped at the bound so far.
    pub fn dropped(&self) -> u64 {
        self.shared.lock().dropped
    }

    /// Failed insert attempts so far.
    pub fn failures(&self) -> u64 {
        self.shared.lock().failures
    }

    /// Send what is buffered, until `deadline`; later pushes are ignored. True when everything was sent. Only the
    /// first call waits.
    pub fn shutdown(&self, deadline: Instant) -> bool {
        {
            let mut st = self.shared.lock();
            st.stop.get_or_insert(deadline);
            self.shared.cv.notify_one();
        }
        let Some(rx) = self.done.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return false;
        };
        let wait = deadline.saturating_duration_since(Instant::now());
        // The thread may finish its last HTTP call just after the deadline: give it a little grace.
        rx.recv_timeout(wait + Duration::from_millis(50))
            .unwrap_or(false)
    }
}

/// One batch: per table its body, token and whether ClickHouse acknowledged it.
struct Batch {
    tables: BTreeMap<&'static str, Part>,
}

struct Part {
    body: String,
    token: String,
    acked: bool,
}

impl Batch {
    fn new(rows: Vec<(&'static str, String)>) -> Batch {
        let mut by: BTreeMap<&'static str, String> = BTreeMap::new();
        for (t, line) in rows {
            let b = by.entry(t).or_default();
            b.push_str(&line);
            b.push('\n');
        }
        let tables = by
            .into_iter()
            .map(|(t, body)| {
                let token = dedup_token(t, &body);
                (
                    t,
                    Part {
                        body,
                        token,
                        acked: false,
                    },
                )
            })
            .collect();
        Batch { tables }
    }

    fn done(&self) -> bool {
        self.tables.values().all(|p| p.acked)
    }
}

/// hex(sha256(table "\n" body)): the same rows give the same token, so a retried insert deduplicates.
pub fn dedup_token(table: &str, body: &str) -> String {
    let mut h = Sha256::new();
    h.update(table.as_bytes());
    h.update(b"\n");
    h.update(body.as_bytes());
    hex::encode(h.finalize())
}

/// The writer thread. Returns at shutdown: true when everything was sent.
fn run(cfg: WriterConfig, sh: &Shared) -> bool {
    let client = match reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(cfg.timeout)
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!("leo-obs: cannot build the ClickHouse HTTP client: {e}; rows are off");
            return false;
        }
    };
    let mut batch: Option<Batch> = None;
    let mut retry_at: Option<Instant> = None;
    let mut backoff = cfg.backoff_min;
    let mut last_flush = Instant::now();
    let mut fail_warn = Every::minute();
    let mut drop_warn = Every::minute();
    let mut reported_drops = 0u64;
    let mut failing_since: Option<(Instant, u64)> = None;
    loop {
        let mut stop;
        {
            let mut st = sh.lock();
            loop {
                stop = st.stop;
                if stop.is_some() {
                    break;
                }
                let now = Instant::now();
                let wake = if batch.is_some() {
                    retry_at.unwrap_or(now)
                } else if st.rows.len() >= sh.batch_size {
                    now
                } else if st.rows.is_empty() {
                    now + cfg.flush_interval
                } else {
                    last_flush + cfg.flush_interval
                };
                if wake <= now && (batch.is_some() || !st.rows.is_empty()) {
                    break;
                }
                let wait = wake
                    .saturating_duration_since(now)
                    .max(Duration::from_millis(1));
                st = sh
                    .cv
                    .wait_timeout(st, wait)
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
            if batch.is_none() && !st.rows.is_empty() {
                let n = st.rows.len().min(sh.batch_size);
                batch = Some(Batch::new(st.rows.drain(..n).collect()));
            }
            let dropped = st.dropped;
            drop(st);
            if dropped > reported_drops && drop_warn.ready() {
                tracing::warn!(
                    dropped = dropped - reported_drops,
                    total = dropped,
                    "leo-obs: the row buffer is full ({} rows): dropped the oldest rows",
                    sh.max_buffer
                );
                reported_drops = dropped;
            }
        }
        let Some(b) = batch.as_mut() else {
            if stop.is_some() {
                break;
            }
            continue;
        };
        last_flush = Instant::now();
        let timeout = match stop {
            Some(d) => d.saturating_duration_since(Instant::now()).min(cfg.timeout),
            None => cfg.timeout,
        };
        let mut failed = None;
        for (table, part) in b.tables.iter_mut().filter(|(_, p)| !p.acked) {
            if timeout.is_zero() {
                failed = Some((*table, "shutdown deadline passed".to_string()));
                break;
            }
            match send(&client, &cfg, table, part, timeout) {
                Ok(()) => part.acked = true,
                Err(e) => {
                    failed = Some((*table, e));
                    break;
                }
            }
        }
        if b.done() {
            batch = None;
            retry_at = None;
            backoff = cfg.backoff_min;
            if let Some((since, n)) = failing_since.take() {
                tracing::info!(
                    failures = n,
                    failing_s = since.elapsed().as_secs(),
                    "leo-obs: ClickHouse inserts work again"
                );
            }
        } else if let Some((table, e)) = failed {
            let mut st = sh.lock();
            st.failures += 1;
            let total = st.failures;
            let buffered = st.rows.len();
            drop(st);
            let f = failing_since.get_or_insert((Instant::now(), 0));
            f.1 += 1;
            if fail_warn.ready() {
                tracing::warn!(
                    table,
                    failures = total,
                    buffered,
                    retry_s = backoff.as_secs_f64(),
                    "leo-obs: ClickHouse insert failed: {e}"
                );
            }
            if stop.is_some() {
                break;
            }
            retry_at = Some(Instant::now() + backoff);
            backoff = (backoff * 2).min(cfg.backoff_max);
        }
        if let Some(d) = stop
            && batch.is_none()
            && (sh.lock().rows.is_empty() || Instant::now() >= d)
        {
            break;
        }
    }
    batch.is_none() && sh.lock().rows.is_empty()
}

/// One table's insert. The error is one line, with the password scrubbed.
fn send(
    client: &reqwest::blocking::Client,
    cfg: &WriterConfig,
    table: &str,
    part: &Part,
    timeout: Duration,
) -> Result<(), String> {
    let scrub = |s: String| scrub(&s, &cfg.password);
    let mut url = reqwest::Url::parse(&cfg.url).map_err(|e| scrub(format!("bad url: {e}")))?;
    url.query_pairs_mut()
        .append_pair(
            "query",
            &format!("INSERT INTO {}.{table} FORMAT JSONEachRow", cfg.database),
        )
        .append_pair("insert_deduplication_token", &part.token);
    let r = client
        .post(url)
        .timeout(timeout)
        .header("X-ClickHouse-User", &cfg.user)
        .header("X-ClickHouse-Key", &cfg.password)
        .header("Content-Type", "application/x-ndjson")
        .body(part.body.clone())
        .send()
        .map_err(|e| scrub(error_chain(&e)))?;
    let status = r.status();
    if status.is_success() {
        return Ok(());
    }
    let body = r.text().unwrap_or_default();
    let first: String = body
        .lines()
        .next()
        .unwrap_or("")
        .chars()
        .take(200)
        .collect();
    Err(scrub(format!("HTTP {} {first}", status.as_u16())))
}

fn error_chain(e: &dyn std::error::Error) -> String {
    let mut s = e.to_string();
    let mut src = e.source();
    while let Some(c) = src {
        s.push_str(": ");
        s.push_str(&c.to_string());
        src = c.source();
    }
    s
}

fn scrub(s: &str, secret: &str) -> String {
    let one = s.lines().next().unwrap_or("");
    if secret.is_empty() {
        one.to_string()
    } else {
        one.replace(secret, "<redacted>")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    /// One request the fake ClickHouse received.
    #[derive(Debug, Clone)]
    struct Req {
        target: String,
        headers: Vec<(String, String)>,
        body: String,
    }

    impl Req {
        fn header(&self, k: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(h, _)| h.eq_ignore_ascii_case(k))
                .map(|(_, v)| v.as_str())
        }
        fn param(&self, k: &str) -> String {
            let url = reqwest::Url::parse(&format!("http://x{}", self.target)).unwrap();
            url.query_pairs()
                .find(|(n, _)| n == k)
                .map(|(_, v)| v.into_owned())
                .unwrap_or_default()
        }
    }

    /// A fake ClickHouse HTTP server: answers each request with the next scripted (status, body), then 200.
    fn fake(script: Vec<(u16, &'static str)>) -> (String, mpsc::Receiver<Req>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut script = script.into_iter();
            for s in l.incoming() {
                let Ok(mut s) = s else { return };
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut line = String::new();
                if r.read_line(&mut line).unwrap_or(0) == 0 {
                    continue;
                }
                let target = line.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut headers = Vec::new();
                loop {
                    let mut h = String::new();
                    r.read_line(&mut h).unwrap();
                    let h = h.trim_end();
                    if h.is_empty() {
                        break;
                    }
                    let (k, v) = h.split_once(':').unwrap();
                    headers.push((k.trim().to_string(), v.trim().to_string()));
                }
                let n: usize = headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                    .map_or(0, |(_, v)| v.parse().unwrap());
                let mut body = vec![0; n];
                r.read_exact(&mut body).unwrap();
                let (code, text) = script.next().unwrap_or((200, ""));
                let _ = write!(
                    s,
                    "HTTP/1.1 {code} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                    text.len()
                );
                let _ = tx.send(Req {
                    target,
                    headers,
                    body: String::from_utf8(body).unwrap(),
                });
            }
        });
        (url, rx)
    }

    fn cfg(url: &str) -> WriterConfig {
        global_logs();
        WriterConfig {
            url: url.into(),
            database: "leo".into(),
            user: "default".into(),
            password: "test-password".into(),
            batch_size: 3,
            flush_interval: Duration::from_secs(3600),
            max_buffer: 100,
            backoff_min: Duration::from_millis(50),
            backoff_max: Duration::from_millis(200),
            timeout: Duration::from_secs(5),
        }
    }

    const T: Duration = Duration::from_secs(10);

    #[test]
    fn batch_is_one_post_per_table() {
        let (url, rx) = fake(vec![]);
        let w = Writer::start(cfg(&url));
        w.push("requests", r#"{"a":1}"#.into());
        w.push("decode_blocks", r#"{"b":1}"#.into());
        w.push("requests", r#"{"a":2}"#.into());
        let r1 = rx.recv_timeout(T).unwrap();
        let r2 = rx.recv_timeout(T).unwrap();
        assert_eq!(
            r1.param("query"),
            "INSERT INTO leo.decode_blocks FORMAT JSONEachRow"
        );
        assert_eq!(r1.body, "{\"b\":1}\n");
        assert_eq!(
            r2.param("query"),
            "INSERT INTO leo.requests FORMAT JSONEachRow"
        );
        assert_eq!(r2.body, "{\"a\":1}\n{\"a\":2}\n");
        assert_eq!(
            r2.param("insert_deduplication_token"),
            dedup_token("requests", &r2.body)
        );
        assert!(w.shutdown(Instant::now() + T));
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn flush_interval_sends_a_partial_batch() {
        let (url, rx) = fake(vec![]);
        let w = Writer::start(WriterConfig {
            flush_interval: Duration::from_millis(50),
            ..cfg(&url)
        });
        w.push("launches", r#"{"h":1}"#.into());
        let r = rx.recv_timeout(T).unwrap();
        assert_eq!(r.body, "{\"h\":1}\n");
        assert!(w.shutdown(Instant::now() + T));
    }

    #[test]
    fn retry_keeps_body_and_token_and_skips_acked_tables() {
        let (url, rx) = fake(vec![(200, ""), (500, "Code: 999. boom\nmore")]);
        let w = Writer::start(cfg(&url));
        w.push("a", "1".into());
        w.push("b", "2".into());
        w.push("b", "3".into());
        let a = rx.recv_timeout(T).unwrap();
        let b1 = rx.recv_timeout(T).unwrap();
        let b2 = rx.recv_timeout(T).unwrap();
        assert!(a.param("query").contains("leo.a "));
        assert!(b1.param("query").contains("leo.b "));
        assert!(b2.param("query").contains("leo.b "), "a is not resent");
        assert_eq!(b1.body, b2.body);
        assert_eq!(
            b1.param("insert_deduplication_token"),
            b2.param("insert_deduplication_token")
        );
        assert_eq!(w.failures(), 1);
        assert!(w.shutdown(Instant::now() + T));
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn full_buffer_drops_oldest_and_counts() {
        let (url, rx) = fake(vec![]);
        let w = Writer::start(WriterConfig {
            batch_size: 100,
            max_buffer: 3,
            ..cfg(&url)
        });
        for i in 1..=5 {
            w.push("r", format!("{i}"));
        }
        assert_eq!(w.dropped(), 2);
        assert!(w.shutdown(Instant::now() + T));
        let r = rx.recv_timeout(T).unwrap();
        assert_eq!(r.body, "3\n4\n5\n");
        w.push("r", "6".into());
        assert!(
            rx.recv_timeout(Duration::from_millis(200)).is_err(),
            "pushes after shutdown are ignored"
        );
    }

    /// A tracing writer into a shared buffer.
    #[derive(Clone, Default)]
    struct Logs(Arc<Mutex<Vec<u8>>>);

    /// The test binary's global subscriber, logging into one buffer. Global, not `with_default`: a scoped
    /// dispatcher loses events when other tests registered the callsites first (tracing's interest cache). Every
    /// writer test uses the same password, so the buffer must never contain it, whichever test logged.
    fn global_logs() -> &'static Logs {
        static LOGS: std::sync::OnceLock<Logs> = std::sync::OnceLock::new();
        LOGS.get_or_init(|| {
            let logs = Logs::default();
            let l2 = logs.clone();
            let sub = tracing_subscriber::fmt()
                .with_writer(move || l2.clone())
                .with_ansi(false)
                .finish();
            tracing::subscriber::set_global_default(sub)
                .expect("no other global subscriber in leo-obs tests");
            logs
        })
    }

    impl Write for Logs {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn credentials_are_sent_and_never_logged() {
        let (url, rx) = fake(vec![(
            516,
            "Code: 516. DB::Exception: default: Authentication failed: password test-password is incorrect\nstack",
        )]);
        let logs = global_logs();
        let c = cfg(&url);
        assert!(!format!("{c:?}").contains("test-password"));
        let w = Writer::start(c);
        w.push("r", "1".into());
        w.push("r", "2".into());
        w.push("r", "3".into());
        let r1 = rx.recv_timeout(T).unwrap();
        let r2 = rx.recv_timeout(T).unwrap();
        for r in [&r1, &r2] {
            assert_eq!(r.header("X-ClickHouse-User"), Some("default"));
            assert_eq!(r.header("X-ClickHouse-Key"), Some("test-password"));
            assert!(!r.target.contains("test-password"));
        }
        assert!(w.shutdown(Instant::now() + T));
        let text = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
        assert!(text.contains("HTTP 516 Code: 516"), "{text}");
        assert!(text.contains("<redacted>"), "{text}");
        assert!(!text.contains("test-password"), "{text}");
        assert!(!text.contains("stack"), "only the first line: {text}");
    }

    #[test]
    fn shutdown_gives_up_at_the_deadline_when_the_server_is_down() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        drop(l);
        let w = Writer::start(cfg(&url));
        w.push("r", "1".into());
        let t0 = Instant::now();
        assert!(!w.shutdown(Instant::now() + Duration::from_millis(500)));
        assert!(t0.elapsed() < Duration::from_secs(2));
        assert!(w.failures() >= 1);
    }

    #[test]
    fn rows_off_without_url_or_password() {
        use crate::config::ObsConfig;
        let off = ObsConfig::default();
        assert!(WriterConfig::from_obs(&off, Ok(Some("p".into()))).is_err());
        let on = ObsConfig {
            clickhouse_url: Some("http://127.0.0.1:8123".into()),
            ..ObsConfig::default()
        };
        assert!(WriterConfig::from_obs(&on, Ok(None)).is_err());
        assert!(WriterConfig::from_obs(&on, Err("mode 0644".into())).is_err());
        let c = WriterConfig::from_obs(&on, Ok(Some("p".into()))).unwrap();
        assert_eq!(
            (c.database.as_str(), c.user.as_str(), c.batch_size),
            ("leo", "default", 100)
        );
    }
}
