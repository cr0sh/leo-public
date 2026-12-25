//! The `resources` sampler: one thread per process that pushes a `ResourceRow` every interval and when signalled at
//! a request boundary. leo-obs fills the reason, request id, footprint, RSS, the live KV bytes, the thermals
//! (fans, die temperature, thermal pressure: `thermal::fill`) and power (the `power` sampler's latest window,
//! started here); the probe fills
//! the rest (MLX memory, IOGPU, prefix-cache tiers, ...) and may overwrite those.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::time::{Duration, Instant};

use crate::rows::ResourceRow;

/// Fills a sample (runs on the sampler thread).
pub type Probe = Box<dyn Fn(&mut ResourceRow) + Send>;

type Signal = (&'static str, String, u64);
static SIGNAL: OnceLock<SyncSender<Signal>> = OnceLock::new();
/// u64::MAX: never set.
static KV_BYTES: AtomicU64 = AtomicU64::new(u64::MAX);

/// Start the sampler (once per process; later calls do nothing). Off when rows are off.
pub fn start(interval: Duration, probe: Probe) {
    if crate::writer().is_none() || SIGNAL.get().is_some() {
        return;
    }
    let (tx, rx) = mpsc::sync_channel::<Signal>(16);
    if SIGNAL.set(tx).is_err() {
        return;
    }
    crate::power::start(crate::power::WINDOW);
    let spawned = std::thread::Builder::new()
        .name("leo-obs-resources".into())
        .spawn(move || {
            run(&rx, interval, |reason, request_id, kv| {
                crate::rows::push(sample_with_kv(reason, request_id, &probe, kv))
            })
        });
    if let Err(e) = spawned {
        tracing::warn!("leo-obs: cannot start the resources sampler: {e}");
    }
}

/// The sampler loop: `emit` per signal and every `interval`, until the senders are gone. A fixed cadence:
/// request-boundary signals in between do not push the next interval sample back (else a server busy with requests
/// closer than the interval would never take one).
fn run(
    rx: &mpsc::Receiver<Signal>,
    interval: Duration,
    mut emit: impl FnMut(&'static str, String, u64),
) {
    let mut next = Instant::now() + interval;
    loop {
        let wait = next.saturating_duration_since(Instant::now());
        let (reason, request_id, kv) = match rx.recv_timeout(wait) {
            Ok(s) => s,
            Err(RecvTimeoutError::Timeout) => {
                next = Instant::now() + interval;
                ("interval", String::new(), KV_BYTES.load(Ordering::Relaxed))
            }
            Err(RecvTimeoutError::Disconnected) => return,
        };
        emit(reason, request_id, kv);
    }
}

/// One sample: what leo-obs knows, then the probe.
pub fn sample(reason: &str, request_id: String, probe: &dyn Fn(&mut ResourceRow)) -> ResourceRow {
    sample_with_kv(reason, request_id, probe, KV_BYTES.load(Ordering::Relaxed))
}

fn sample_with_kv(
    reason: &str,
    request_id: String,
    probe: &dyn Fn(&mut ResourceRow),
    kv: u64,
) -> ResourceRow {
    let (footprint, rss) = crate::sys::footprint().unzip();
    let mut r = ResourceRow {
        reason: reason.to_string(),
        request_id,
        footprint,
        rss,
        kv_live_bytes: (kv != u64::MAX).then_some(kv),
        ..Default::default()
    };
    crate::thermal::fill(&mut r);
    if let Some(p) = crate::power::handle().and_then(|h| h.latest()) {
        r.gpu_w = p.gpu_w.is_finite().then_some(p.gpu_w);
        r.package_w = p.package_w.is_finite().then_some(p.package_w);
    }
    probe(&mut r);
    r
}

/// Ask for a sample now (`request_start` / `request_end`). Never blocks: dropped when the sampler is busy or off.
pub fn sample_now(reason: &'static str, request_id: &str) {
    if let Some(tx) = SIGNAL.get() {
        send_sample(tx, reason, request_id, &KV_BYTES);
    }
}

fn send_sample(tx: &SyncSender<Signal>, reason: &'static str, request_id: &str, kv: &AtomicU64) {
    let _ = tx.try_send((reason, request_id.to_string(), kv.load(Ordering::Relaxed)));
}

/// The live KV cache bytes, published by the MLX thread at prefill end (not updated during decode).
pub fn set_kv_bytes(n: u64) {
    KV_BYTES.store(n.min(u64::MAX - 1), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_fills_ours_then_the_probe() {
        let r = sample("request_start", "run/1".into(), &|r: &mut ResourceRow| {
            r.mlx_active = Some(5)
        });
        assert_eq!(
            (r.reason.as_str(), r.request_id.as_str()),
            ("request_start", "run/1")
        );
        assert_eq!(r.mlx_active, Some(5));
        assert!(r.footprint.unwrap() > 0 && r.rss.unwrap() > 0);
        assert!(r.fan_rpm.is_some() && r.temp_c.is_some(), "{r:?}");
        assert!(!r.thermal_pressure.is_empty());
        set_kv_bytes(1234);
        assert_eq!(
            sample("interval", String::new(), &|_| {}).kv_live_bytes,
            Some(1234)
        );
    }

    #[test]
    fn request_end_preserves_kv_when_sampling_is_delayed() {
        let (tx, rx) = mpsc::sync_channel(1);
        let kv = AtomicU64::new(1234);
        send_sample(&tx, "request_end", "kv-test", &kv);
        kv.store(0, Ordering::Relaxed);
        let (reason, id, snapshot) = rx.recv().unwrap();
        let row = sample_with_kv(reason, id, &|_| {}, snapshot);
        assert_eq!(row.kv_live_bytes, Some(1234));
    }
    #[test]
    fn request_signals_do_not_starve_interval_samples() {
        // Signals every 10 ms (closer than the 50 ms interval) for 400 ms: interval samples still come.
        let (tx, rx) = mpsc::sync_channel::<Signal>(16);
        let sender = std::thread::spawn(move || {
            for i in 0..40 {
                tx.send(("request_start", format!("r/{i}"), 0)).unwrap();
                std::thread::sleep(Duration::from_millis(10));
            }
        });
        let mut seen = Vec::new();
        run(&rx, Duration::from_millis(50), |reason, _, _| {
            seen.push(reason)
        });
        sender.join().unwrap();
        let intervals = seen.iter().filter(|r| **r == "interval").count();
        assert_eq!(seen.len() - intervals, 40);
        assert!(intervals >= 3, "{intervals} interval samples in ~400 ms");
    }
}
