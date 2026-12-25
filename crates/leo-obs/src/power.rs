//! GPU and whole-Mac power (macOS, unprivileged, std + CoreFoundation FFI).
//!
//! - GPU: the IOReport "Energy Model" group's `GPU Energy` channel (nJ), integrated energy over the window, so its
//!   mean is exact. On M5 Ultra it is the only non-zero channel of the group: the CPU, ANE and DRAM channels exist
//!   per die but stay 0, so IOReport has no package power.
//! - Package: the SMC's `PD0R` (`flt`, W), the Mac's DC input power (SoC, DRAM, SSD, fans). It is an instantaneous,
//!   filtered value that lags the GPU energy by 1–2 s; `PowerSampler::poll` adds readings and `sample` returns
//!   their mean over the window.
//! - `start` runs one process-wide sampler thread (polls ~4 times per period, a sample per period); `latest` is a
//!   cheap read for the engine thread.

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr::null;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::thermal::{Smc, fourcc};

/// Mean power over a window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Power {
    /// The GPU (IOReport `GPU Energy`), W; NaN when unread.
    pub gpu_w: f64,
    /// The whole Mac (SMC `PD0R`, DC input), W; NaN when unread.
    pub package_w: f64,
    /// The window the means cover, s.
    pub window_s: f64,
}

/// The standard window (and `start` period): the controller's and `resources` rows' cadence.
pub const WINDOW: Duration = Duration::from_secs(1);

/// Reads power over windows: each `sample` covers the time since the previous one (or since `new`).
pub struct PowerSampler {
    report: Report,
    smc: Smc,
    package_key: u32,
    prev: CFDictionaryRef,
    at: Instant,
    package_sum: f64,
    package_n: u32,
}

impl PowerSampler {
    pub fn new() -> Result<PowerSampler, String> {
        let report = Report::open()?;
        let smc = Smc::open()?;
        let package_key = fourcc(b"PD0R");
        if !smc.is_flt(package_key) {
            return Err("no SMC PD0R (flt) power key".into());
        }
        let prev = report.samples()?;
        let mut s = PowerSampler {
            report,
            smc,
            package_key,
            prev,
            at: Instant::now(),
            package_sum: 0.0,
            package_n: 0,
        };
        s.poll();
        Ok(s)
    }

    /// Add a package power reading to the window's mean (about 0.1 ms).
    pub fn poll(&mut self) {
        if let Ok(w) = self.smc.read_flt(self.package_key) {
            self.package_sum += w;
            self.package_n += 1;
        }
    }

    /// The means since the previous sample, and start the next window.
    pub fn sample(&mut self) -> Power {
        self.poll();
        let now = Instant::now();
        let window_s = now.duration_since(self.at).as_secs_f64();
        let gpu_j = match self.report.samples() {
            Ok(cur) => {
                let j = self.report.gpu_joules(self.prev, cur);
                // SAFETY: prev is our +1 reference from IOReportCreateSamples, replaced by cur.
                unsafe { CFRelease(self.prev) };
                self.prev = cur;
                j
            }
            Err(_) => None,
        };
        let p = Power {
            gpu_w: gpu_j.map_or(f64::NAN, |j| j / window_s),
            package_w: if self.package_n > 0 {
                self.package_sum / self.package_n as f64
            } else {
                f64::NAN
            },
            window_s,
        };
        self.at = now;
        self.package_sum = 0.0;
        self.package_n = 0;
        p
    }
}

impl Drop for PowerSampler {
    fn drop(&mut self) {
        // SAFETY: prev is our +1 reference.
        unsafe { CFRelease(self.prev) };
    }
}

/// One reading over `window` (blocks for it), for one-shot tools such as `leoctl thermal`.
pub fn measure(window: Duration) -> Result<Power, String> {
    let mut s = PowerSampler::new()?;
    let polls = 4;
    for _ in 0..polls {
        std::thread::sleep(window / polls);
        s.poll();
    }
    Ok(s.sample())
}

/// Cumulative GPU energy over every completed window with a GPU reading since the sampler started: the mean power
/// over any interval is the difference of two `Totals`' `gpu_j` over that of their `secs`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    pub gpu_j: f64,
    pub secs: f64,
}

impl Totals {
    /// Add a window (windows without a finite GPU reading are skipped).
    fn add(self, p: &Power) -> Totals {
        if !p.gpu_w.is_finite() {
            return self;
        }
        Totals {
            gpu_j: self.gpu_j + p.gpu_w * p.window_s,
            secs: self.secs + p.window_s,
        }
    }
}

/// The process-wide background sampler's latest window.
#[derive(Clone)]
pub struct PowerHandle {
    shared: Arc<Shared>,
}

struct Shared {
    period: Duration,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    /// The latest window and when it ended.
    latest: Option<(Power, Instant)>,
    /// None until a window with a GPU reading.
    totals: Option<Totals>,
}

impl State {
    fn push(&mut self, p: Power, at: Instant) {
        self.latest = Some((p, at));
        if p.gpu_w.is_finite() {
            self.totals = Some(self.totals.unwrap_or_default().add(&p));
        }
    }

    /// What `latest` / `totals` return: None when the latest window is older than `stale`.
    fn fresh(&self, stale: Duration) -> Option<(Power, Option<Totals>)> {
        let (p, at) = self.latest?;
        (at.elapsed() <= stale).then_some((p, self.totals))
    }
}

impl PowerHandle {
    fn fresh(&self) -> Option<(Power, Option<Totals>)> {
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.fresh(self.shared.period * 3)
    }

    /// The latest window's means; None before the first window, when power is unreadable, or when the latest is
    /// older than three periods (the sampler stalled).
    pub fn latest(&self) -> Option<Power> {
        self.fresh().map(|(p, _)| p)
    }

    /// The cumulative GPU energy (monotone); None before the first window with a GPU reading or when the sampler
    /// stalled (as `latest`).
    pub fn totals(&self) -> Option<Totals> {
        self.fresh().and_then(|(_, t)| t)
    }
}

/// Start the process-wide power sampler with windows of `period` (once per process: later calls return the same
/// sampler, whatever their period). Never fails: when power is unreadable, the reason is logged and `latest` stays
/// None.
pub fn start(period: Duration) -> PowerHandle {
    let mut fresh = false;
    let shared = SHARED.get_or_init(|| {
        fresh = true;
        Arc::new(Shared {
            period,
            state: Mutex::new(State::default()),
        })
    });
    if fresh {
        let s = shared.clone();
        let spawned = std::thread::Builder::new()
            .name("leo-obs-power".into())
            .spawn(move || run(&s));
        if let Err(e) = spawned {
            tracing::warn!("leo-obs: cannot start the power sampler: {e}");
        }
    }
    PowerHandle {
        shared: shared.clone(),
    }
}

/// The process-wide sampler, if `start` was called.
pub fn handle() -> Option<PowerHandle> {
    SHARED.get().map(|s| PowerHandle { shared: s.clone() })
}

static SHARED: OnceLock<Arc<Shared>> = OnceLock::new();

fn run(shared: &Shared) {
    let mut s = match PowerSampler::new() {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!("leo-obs: no power readings: {e}");
            return;
        }
    };
    let poll = shared.period / 4;
    loop {
        for _ in 0..3 {
            std::thread::sleep(poll);
            s.poll();
        }
        std::thread::sleep(poll);
        let p = s.sample();
        let at = Instant::now();
        shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(p, at);
    }
}

/// Joules from an IOReport energy value and its unit label; None for other units.
fn joules(value: i64, unit: &str) -> Option<f64> {
    let scale = match unit.trim() {
        "J" => 1.0,
        "mJ" => 1e-3,
        "uJ" | "µJ" => 1e-6,
        "nJ" => 1e-9,
        _ => return None,
    };
    Some(value as f64 * scale)
}

// ---- IOReport ----

type CFTypeRef = *const c_void;
type CFStringRef = *const c_void;
type CFDictionaryRef = *const c_void;
type CFMutableDictionaryRef = *mut c_void;
type CFArrayRef = *const c_void;
type CFIndex = isize;

const UTF8: u32 = 0x0800_0100;
const GROUP: &str = "Energy Model";
const GPU_CHANNEL: &str = "GPU Energy";

/// A subscription to the "Energy Model" group.
struct Report {
    channels: CFMutableDictionaryRef,
    subscribed: CFMutableDictionaryRef,
    subscription: CFTypeRef,
    key: CFStringRef,
}

impl Report {
    fn open() -> Result<Report, String> {
        let group = CfString::new(GROUP)?;
        let key = CfString::new("IOReportChannels")?;
        // SAFETY: IOReport calls as macmon makes them; every returned +1 reference is kept in Report and released
        // on drop (or here on failure).
        unsafe {
            let found = IOReportCopyChannelsInGroup(group.0, null(), 0, 0, 0);
            if found.is_null() {
                return Err(format!("no IOReport {GROUP:?} channels"));
            }
            let channels = CFDictionaryCreateMutableCopy(
                kCFAllocatorDefault,
                CFDictionaryGetCount(found),
                found,
            );
            CFRelease(found);
            let mut subscribed: CFMutableDictionaryRef = std::ptr::null_mut();
            let subscription =
                IOReportCreateSubscription(null(), channels, &mut subscribed, 0, null());
            if subscription.is_null() || subscribed.is_null() {
                CFRelease(channels);
                return Err(format!("cannot subscribe to IOReport {GROUP:?}"));
            }
            let key_ref = key.0;
            std::mem::forget(key);
            Ok(Report {
                channels,
                subscribed,
                subscription,
                key: key_ref,
            })
        }
    }

    /// A +1 sample of the subscribed channels.
    fn samples(&self) -> Result<CFDictionaryRef, String> {
        // SAFETY: the subscription and its channels are alive while self is.
        let s = unsafe { IOReportCreateSamples(self.subscription, self.subscribed, null()) };
        if s.is_null() {
            return Err("IOReportCreateSamples failed".into());
        }
        Ok(s)
    }

    /// The GPU energy between two samples, J.
    fn gpu_joules(&self, prev: CFDictionaryRef, cur: CFDictionaryRef) -> Option<f64> {
        // SAFETY: prev and cur are live samples of this subscription; the delta is released before returning,
        // and the channel dictionaries and strings read from it are borrowed (Get rule) only while it lives.
        unsafe {
            let delta = IOReportCreateSamplesDelta(prev, cur, null());
            if delta.is_null() {
                return None;
            }
            let items = CFDictionaryGetValue(delta, self.key);
            let mut joules_out = None;
            if !items.is_null() {
                for i in 0..CFArrayGetCount(items) {
                    let item = CFArrayGetValueAtIndex(items, i);
                    if cf_string(IOReportChannelGetChannelName(item)).as_deref()
                        == Some(GPU_CHANNEL)
                    {
                        let unit = cf_string(IOReportChannelGetUnitLabel(item)).unwrap_or_default();
                        joules_out = joules(IOReportSimpleGetIntegerValue(item, 0), &unit);
                        break;
                    }
                }
            }
            CFRelease(delta);
            joules_out
        }
    }
}

impl Drop for Report {
    fn drop(&mut self) {
        // SAFETY: our +1 references from open.
        unsafe {
            CFRelease(self.subscription);
            CFRelease(self.subscribed);
            CFRelease(self.channels);
            CFRelease(self.key);
        }
    }
}

/// An owned CFString.
struct CfString(CFStringRef);

impl CfString {
    fn new(s: &str) -> Result<CfString, String> {
        let c = CString::new(s).map_err(|e| e.to_string())?;
        // SAFETY: c is a valid NUL-terminated UTF-8 string.
        let r = unsafe { CFStringCreateWithCString(kCFAllocatorDefault, c.as_ptr(), UTF8) };
        if r.is_null() {
            return Err(format!("cannot create CFString {s:?}"));
        }
        Ok(CfString(r))
    }
}

impl Drop for CfString {
    fn drop(&mut self) {
        // SAFETY: our +1 reference.
        unsafe { CFRelease(self.0) };
    }
}

/// A borrowed CFString's text; None when null or not convertible.
fn cf_string(s: CFStringRef) -> Option<String> {
    if s.is_null() {
        return None;
    }
    let mut buf = [0 as c_char; 128];
    // SAFETY: buf is writable for its length; CFStringGetCString NUL-terminates on success.
    unsafe {
        CFStringGetCString(s, buf.as_mut_ptr(), buf.len() as CFIndex, UTF8)
            .then(|| CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned())
    }
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFAllocatorDefault: CFTypeRef;
    fn CFStringCreateWithCString(alloc: CFTypeRef, s: *const c_char, encoding: u32) -> CFStringRef;
    fn CFStringGetCString(s: CFStringRef, buf: *mut c_char, size: CFIndex, encoding: u32) -> bool;
    fn CFDictionaryGetValue(d: CFDictionaryRef, key: CFTypeRef) -> CFTypeRef;
    fn CFDictionaryGetCount(d: CFDictionaryRef) -> CFIndex;
    fn CFDictionaryCreateMutableCopy(
        alloc: CFTypeRef,
        capacity: CFIndex,
        d: CFDictionaryRef,
    ) -> CFMutableDictionaryRef;
    fn CFArrayGetCount(a: CFArrayRef) -> CFIndex;
    fn CFArrayGetValueAtIndex(a: CFArrayRef, i: CFIndex) -> CFTypeRef;
    fn CFRelease(o: CFTypeRef);
}

// libIOReport is private: linked through the SDK's libIOReport.tbd, loaded from the dyld shared cache.
#[link(name = "IOReport", kind = "dylib")]
unsafe extern "C" {
    fn IOReportCopyChannelsInGroup(
        group: CFStringRef,
        subgroup: CFStringRef,
        a: u64,
        b: u64,
        c: u64,
    ) -> CFDictionaryRef;
    fn IOReportCreateSubscription(
        a: *const c_void,
        channels: CFMutableDictionaryRef,
        subscribed: *mut CFMutableDictionaryRef,
        b: u64,
        c: *const c_void,
    ) -> CFTypeRef;
    fn IOReportCreateSamples(
        subscription: CFTypeRef,
        channels: CFMutableDictionaryRef,
        a: *const c_void,
    ) -> CFDictionaryRef;
    fn IOReportCreateSamplesDelta(
        prev: CFDictionaryRef,
        cur: CFDictionaryRef,
        a: *const c_void,
    ) -> CFDictionaryRef;
    fn IOReportChannelGetChannelName(item: CFDictionaryRef) -> CFStringRef;
    fn IOReportChannelGetUnitLabel(item: CFDictionaryRef) -> CFStringRef;
    fn IOReportSimpleGetIntegerValue(item: CFDictionaryRef, a: i32) -> i64;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totals_accumulate_finite_windows_and_go_stale() {
        let w = |gpu_w: f64| Power {
            gpu_w,
            package_w: 100.0,
            window_s: 0.5,
        };
        let mut s = State::default();
        let stale = Duration::from_secs(3);
        assert_eq!(s.fresh(stale), None);
        s.push(w(f64::NAN), Instant::now());
        assert_eq!(
            s.fresh(stale).unwrap().1,
            None,
            "no totals before a GPU reading"
        );
        s.push(w(80.0), Instant::now());
        s.push(w(f64::NAN), Instant::now());
        s.push(w(40.0), Instant::now());
        let t = s.fresh(stale).unwrap().1.unwrap();
        assert_eq!(
            t,
            Totals {
                gpu_j: 60.0,
                secs: 1.0
            }
        );
        s.push(w(20.0), Instant::now() - Duration::from_secs(4));
        assert_eq!(s.fresh(stale), None, "stalled");
    }
    #[test]
    fn energy_units() {
        assert_eq!(joules(841_863_731, "nJ"), Some(0.841863731));
        assert_eq!(joules(2_500, "mJ"), Some(2.5));
        assert_eq!(joules(7, "uJ"), Some(7e-6));
        assert_eq!(joules(7, "events"), None);
    }

    /// The build Mac reads both: GPU energy (0 W when idle and power-gated) and the DC input power.
    #[test]
    fn live_sample() {
        let mut s = PowerSampler::new().unwrap();
        std::thread::sleep(Duration::from_millis(200));
        s.poll();
        std::thread::sleep(Duration::from_millis(200));
        let p = s.sample();
        assert!(p.gpu_w.is_finite() && p.gpu_w >= 0.0, "{p:?}");
        assert!(p.package_w.is_finite() && p.package_w > 1.0, "{p:?}");
        assert!((0.3..2.0).contains(&p.window_s), "{p:?}");
        // The next window starts where this one ended.
        std::thread::sleep(Duration::from_millis(100));
        let q = s.sample();
        assert!(q.window_s < 0.5 && q.gpu_w.is_finite(), "{q:?}");
    }

    #[test]
    fn background_sampler() {
        let h = start(Duration::from_millis(200));
        let t0 = Instant::now();
        while h.latest().is_none() && t0.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(50));
        }
        let p = h.latest().expect("a window within 5 s");
        assert!(p.package_w > 1.0 && p.gpu_w >= 0.0, "{p:?}");
        assert!(handle().is_some());
        let t = h.totals().expect("totals after a window");
        assert!(t.secs > 0.0 && t.gpu_j >= 0.0, "{t:?}");
    }
}
