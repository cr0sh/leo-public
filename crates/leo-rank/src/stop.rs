//! Serving installs these exit hooks for the prefix cache ([`install`]) or an enabled serving timeline.
//! Each path writes the dirty blocks not yet on SSD within [`FLUSH_DEADLINE`], then the store's `stats.json`, and
//! reports what it achieved ([`FlushOutcome`]: drained, the deadline, or writes skipped or failed; the counts). The
//! store's writer drains dirty blocks on its own while serving, so a stop usually finds little left:
//!
//! - **SIGTERM / SIGINT** (`leoctl stop`, the launcher stopping its ranks): a self-pipe thread (as leoctl's
//!   launcher) flushes, then `_exit(128 + signal)` (143 / 130). The launcher sends SIGTERM and SIGKILLs 5 s later
//!   (leoctl `launch.rs` `STOP_WAIT`). The 3.5 s prefix deadline, up to 0.7 s observability shutdown, up to
//!   0.25 s serving-trace drain and (with `--verify-moe-trace`) up to 0.2 s for its summary leave the rest for the
//!   native file, remote ssh signal hop and process exit.
//! - **BYE or EOF from the weights holder**: leo-shm's watcher runs [`flush_now`] before its `_exit(3)`
//!   (`leo_shm::client::set_exit_hook`); the holder waits 30 s for a release.
//! - **The engine's clean end**: serving calls [`flush_now`] when `run_leader` / `run_follower` return Ok. A
//!   preemption ends here on both ranks: SIGUSR1 (rank 0's tokio handler, [`crate::drain`]) drains HTTP, rank 0
//!   drops its engine handle, `run_leader` sends `Shutdown` to rank 1 and returns; the supervisor waits
//!   grace + 30 s before any SIGTERM.
//!
//! The serving and native timelines are also flushed before the explicit process exits. SIGHUP keeps its
//! default (the remote rank's ssh hanging up after a SIGKILL of its client): periodic trace writes only.

use std::io;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use leo_engine::timeline::ServeTimeline;
use leo_paths::host::signals_to_thread;

use crate::prefix::{FlushOutcome, Flusher};

/// How long a stop may spend writing pending blocks to SSD: inside the launcher's 5 s from SIGTERM to SIGKILL.
pub const FLUSH_DEADLINE: Duration = Duration::from_millis(3500);
/// How long a stop waits for the verify MoE trace's writer to drain and write its summary.
pub const VERIFY_MOE_STOP: Duration = Duration::from_millis(200);

static FLUSHER: OnceLock<Flusher> = OnceLock::new();
static TIMELINE: OnceLock<ServeTimeline> = OnceLock::new();
static EXIT_HOOKS: OnceLock<io::Result<()>> = OnceLock::new();

/// Installs the stop paths for the store of `f`: the SIGTERM/SIGINT thread and the leo-shm exit hook. Once per
/// process.
pub fn install(f: Flusher) -> Result<()> {
    if FLUSHER.set(f).is_err() {
        bail!("the prefix cache's stop flush is already installed");
    }
    install_exit_hooks()
}

/// Install the optional trace flush even if the prefix cache is disabled.
pub fn install_timeline(trace: ServeTimeline) -> Result<()> {
    if TIMELINE.set(trace).is_err() {
        bail!("the serving timeline's stop flush is already installed");
    }
    install_exit_hooks()
}

fn install_exit_hooks() -> Result<()> {
    EXIT_HOOKS
        .get_or_init(|| {
            leo_shm::client::set_exit_hook(on_holder_exit);
            install_signals()
        })
        .as_ref()
        .map_err(|e| anyhow::anyhow!("installing stop hooks: {e}"))?;
    Ok(())
}

/// Install the stop paths even when only Instruments instrumentation is active.
pub fn install_signposts() -> Result<()> {
    install_exit_hooks()
}

/// Install the stop paths for the verify MoE trace (`serve --verify-moe-trace`), whose summary line the exits write.
pub fn install_verify_moe() -> Result<()> {
    install_exit_hooks()
}

/// Flush both serving and native records, and the verify MoE trace's last lines, before process shutdown.
pub fn flush_timeline() {
    leo_mlx_sys::tp::signpost_stop();
    if let Some(trace) = TIMELINE.get() {
        if !trace.flush(Duration::from_millis(250)) {
            tracing::warn!("serve timeline did not flush before shutdown");
        }
        leo_mlx_sys::tp::timeline_flush();
    }
    if !crate::verify_moe::finish(VERIFY_MOE_STOP) {
        tracing::warn!("verify MoE trace did not finish before shutdown");
    }
}

/// Flushes the installed store within [`FLUSH_DEADLINE`] (nothing to do when none is installed); true when no
/// block is left pending.
pub fn flush_now(reason: &str) -> bool {
    match FLUSHER.get() {
        Some(f) => flush(f, Instant::now() + FLUSH_DEADLINE, reason).drained,
        None => true,
    }
}

fn count(n: u64) -> u32 {
    n.min(u64::from(u32::MAX)) as u32
}

/// The outcome's `cache_events` label: `drained`, `deadline` (time ran out with blocks left) or `failed` (writes
/// skipped or failed left them).
fn outcome_label(o: &FlushOutcome) -> &'static str {
    if o.drained {
        "drained"
    } else if o.deadline {
        "deadline"
    } else {
        "failed"
    }
}

/// Writes `f`'s pending blocks until `deadline`, then its stats; logs and records the outcome.
pub fn flush(f: &Flusher, deadline: Instant, reason: &str) -> FlushOutcome {
    let t0 = Instant::now();
    let o = f.flush(deadline);
    if let Err(e) = f.write_stats() {
        tracing::warn!("prefix stats: {e:#}");
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let outcome = outcome_label(&o);
    leo_obs::rows::push(leo_obs::rows::CacheEventRow {
        kind: "flush".into(),
        reason: reason.into(),
        blocks: count(o.written),
        bytes: o.written_bytes,
        ms,
        left: Some(count(o.left)),
        outcome: outcome.into(),
        skipped: Some(count(o.skipped)),
        dropped: Some(count(o.dropped)),
        ..Default::default()
    });
    if o.drained {
        tracing::info!(
            reason,
            ms,
            outcome,
            written = o.written,
            skipped = o.skipped,
            dropped = o.dropped,
            "prefix cache flushed"
        );
    } else {
        tracing::warn!(
            reason,
            ms,
            outcome,
            written = o.written,
            skipped = o.skipped,
            dropped = o.dropped,
            left = o.left,
            left_bytes = o.left_bytes,
            "prefix cache flush left blocks unwritten; they are lost at exit"
        );
    }
    o
}

fn on_holder_exit() {
    flush_now("the weights holder released");
    leo_obs::shutdown(Duration::from_millis(700));
    flush_timeline();
}

/// SIGTERM/SIGINT reach a thread that flushes and ends the process.
fn install_signals() -> io::Result<()> {
    signals_to_thread("leo-stop", &[libc::SIGINT, libc::SIGTERM], |sig| {
        tracing::info!(sig, "stop signal");
        flush_now(if sig == libc::SIGINT {
            "SIGINT"
        } else {
            "SIGTERM"
        });
        leo_obs::shutdown(Duration::from_millis(700));
        flush_timeline();
        // SAFETY: ends the process at once, as the default action of the signal would.
        unsafe { libc::_exit(128 + sig) }
    })
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use super::*;
    use crate::prefix::keys::ROOT_STATE_ID;
    use crate::prefix::{Domain, Store, StoreConfig, chain_keys};

    /// leoctl's launcher: SIGTERM, then SIGKILL after this (`launch.rs` `STOP_WAIT`).
    const LAUNCHER_STOP_WAIT: Duration = Duration::from_secs(5);

    #[test]
    fn the_deadline_leaves_the_launcher_time() {
        // 1 s for the ssh hop of the remote rank's SIGTERM and the exit; the holder's 30 s is wider still.
        assert!(FLUSH_DEADLINE + Duration::from_secs(1) <= LAUNCHER_STOP_WAIT);
        let exits = Duration::from_millis(700 + 250) + VERIFY_MOE_STOP;
        assert!(FLUSH_DEADLINE + exits + Duration::from_millis(250) <= LAUNCHER_STOP_WAIT);
    }

    fn domain() -> Domain {
        Domain {
            layout_sha: [1; 32],
            config_sha: [2; 32],
            build_id: [3; 32],
            block: 4,
            rank: 0,
            size: 2,
        }
    }

    fn store(dir: &Path, cfg: StoreConfig) -> Store {
        let d = domain();
        Store::open(&d.dir(dir), d, cfg).unwrap()
    }

    fn scratch(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("leo-stop-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    fn put(s: &Store, n: usize, len: usize) {
        let d = s.domain().clone();
        let ctx: Vec<u32> = (0..n as u32 * d.block).collect();
        let bytes: Arc<[u8]> = vec![5u8; len].into();
        let mut parent = ROOT_STATE_ID;
        for (i, k) in chain_keys(&d, &ctx).into_iter().enumerate() {
            (parent, _) = s.put(k, i as u32, parent, bytes.clone());
        }
    }

    #[test]
    fn a_stop_flush_writes_the_pending_blocks_and_the_stats() {
        let dir = scratch("flush");
        let s = store(&dir, StoreConfig::new(1 << 30, 1 << 30));
        s.pause_writer(true);
        put(&s, 3, 1000);
        assert_eq!(
            s.stats().pending,
            3,
            "a paused writer leaves every block dirty"
        );
        s.pause_writer(false);
        let o = flush(&s.flusher(), Instant::now() + FLUSH_DEADLINE, "test");
        assert!(o.drained && !o.deadline, "{o:?}");
        assert_eq!((o.left, o.skipped, o.dropped), (0, 0, 0));
        let st = s.stats();
        assert_eq!((st.pending, st.ssd.blocks), (0, 3));
        assert!(s.dir().join("stats.json").is_file());
        drop(s);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stop_flush_returns_by_its_deadline_with_a_stuck_writer() {
        let dir = scratch("deadline");
        let s = store(&dir, StoreConfig::new(1 << 30, 1 << 30));
        // A writer that takes nothing: the flush can only wait for its deadline.
        s.pause_writer(true);
        put(&s, 32, 8 << 10);
        let t = Instant::now();
        let deadline = t + Duration::from_millis(20);
        let o = flush(&s.flusher(), deadline, "test");
        assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
        assert!(!o.drained && o.deadline, "{o:?}");
        assert_eq!((o.written, o.left, o.left_bytes), (0, 32, 32 * (8 << 10)));
        assert_eq!(outcome_label(&o), "deadline");
        s.pause_writer(false);
        let o = flush(&s.flusher(), Instant::now() + FLUSH_DEADLINE, "test");
        assert!(o.drained, "{o:?}");
        drop(s);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The child's env var: the store dir to open.
    const CHILD_DIR: &str = "LEO_STOP_TEST_CHILD_DIR";

    /// The child of [`sigterm_flushes_and_exits_143`] (a no-op unless [`CHILD_DIR`] is set): opens a store whose
    /// blocks all stay pending, installs the stop paths, says `ready pending=<n>` and waits for the signal.
    #[test]
    #[allow(clippy::print_stdout)]
    fn sigterm_child() {
        let Some(dir) = std::env::var_os(CHILD_DIR) else {
            return;
        };
        let s = store(Path::new(&dir), StoreConfig::new(1 << 30, 1 << 30));
        s.pause_writer(true);
        put(&s, 3, 1000);
        install(s.flusher()).unwrap();
        println!("ready pending={}", s.stats().pending);
        s.pause_writer(false);
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(50));
        }
        panic!("no SIGTERM within 30 s");
    }

    const CHILD_TRACE: &str = "LEO_STOP_TEST_CHILD_TRACE";

    #[test]
    #[allow(clippy::print_stdout)]
    fn sigterm_timeline_child() {
        use leo_engine::timeline::TickTrace;
        let Some(path) = std::env::var_os(CHILD_TRACE) else {
            return;
        };
        let trace = ServeTimeline::open(Path::new(&path), || 42).unwrap();
        install_timeline(trace.clone()).unwrap();
        TickTrace::new(Some(&trace), 1).instant("test_trace", 0, 0, None);
        println!("ready timeline");
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(50));
        }
        panic!("no SIGTERM within 30 s");
    }

    #[test]
    fn sigterm_flushes_timeline_without_prefix_cache() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("serve-timeline.jsonl");
        sigterm_child_143(
            "stop::tests::sigterm_timeline_child",
            CHILD_TRACE,
            &path,
            "ready timeline",
        );
        let data = std::fs::read_to_string(path).unwrap();
        let row: serde_json::Value = serde_json::from_str(&data).unwrap();
        assert_eq!(row["name"], "test_trace");
        assert_eq!(row["id"], 1);
        assert_eq!(row["start_ns"], 42);
        assert_eq!(row["end_ns"], 42);
    }

    #[test]
    fn sigterm_flushes_and_exits_143() {
        let dir = scratch("sigterm");
        sigterm_child_143(
            "stop::tests::sigterm_child",
            CHILD_DIR,
            &dir,
            "ready pending=3",
        );
        // The child's stats.json says nothing was left; a reopened store indexes the flushed blocks on SSD.
        let stats: crate::prefix::Stats = serde_json::from_str(
            &std::fs::read_to_string(domain().dir(&dir).join("stats.json")).unwrap(),
        )
        .unwrap();
        assert_eq!((stats.pending, stats.ssd.blocks), (0, 3));
        let s = store(&dir, StoreConfig::new(1 << 30, 1 << 30));
        assert_eq!(s.stats().ssd.blocks, 3);
        drop(s);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn sigterm_child_143(test: &str, env: &str, path: &Path, expected: &str) {
        use std::io::{BufRead, BufReader};
        use std::os::unix::process::ExitStatusExt;
        use std::process::{Command, Stdio};

        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture", "--test-threads=1"])
            .env(env, path)
            .env_remove("LEO_TIMELINE")
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut out = BufReader::new(child.stdout.take().unwrap());
        let mut ready = String::new();
        let mut line = String::new();
        while out.read_line(&mut line).unwrap() > 0 {
            // libtest prints `test <name> ... ` on the same line first.
            if let Some(at) = line.find("ready ") {
                ready = line[at..].trim().to_owned();
                break;
            }
            line.clear();
        }
        assert_eq!(ready, expected);
        // SAFETY: kill(2) of our own child.
        unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
        let t = Instant::now();
        let status = child.wait().unwrap();
        assert!(
            t.elapsed() < FLUSH_DEADLINE + Duration::from_secs(1),
            "{:?}",
            t.elapsed()
        );
        assert_eq!(
            status.code(),
            Some(143),
            "{status:?} (signal {:?})",
            status.signal()
        );
    }
}
