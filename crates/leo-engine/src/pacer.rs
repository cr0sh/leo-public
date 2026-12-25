//! Power control: how long both ranks rest before an engine tick or after a prefill chunk, so the Macs hold a GPU
//! power target.
//!
//! **The controller.** Rank 0 runs a PI [`Controller`] on the relative error `(measured − target) / target`, where
//! `measured` is the higher of the two ranks' mean GPU power since the controller's previous update: each rank's
//! cumulative GPU [`Energy`] (its own from its [`PowerSource`], rank 1's from the reports rank 1 sends over the
//! control channel, [`crate::control::report_power`]), differenced between updates. The controller updates at pacing
//! points at least a [`WINDOW`] apart, so every measurement spans whole busy + rest cycles: many decode ticks, or a
//! prefill chunk and the rest before it (a chunk outlasts a window, so a single window would only ever see busy
//! power). It yields a sleep ratio `r` in `[0, R_MAX]`: a rest is `busy · r`, `busy` being the wall time worked
//! since the previous rest ended. The integrator stops while the output is clamped at `R_MAX` and the error still
//! pushes up (anti-windup), and bleeds down under target, so idle or light load is not throttled (`r` reaches 0).
//!
//! **Applying it, the same on both ranks.** The target is engine-wide: rank 0 asks its throttle source at each
//! admission and holds the answer until the next ([`Governor::set_target`]). Every tick under a target is a pacing
//! point: rank 0's [`Pacer`] decides the tick's gap, `busy · r` at most [`MAX_DECODE_GAP`] (`busy`: since the
//! previous tick's rest ended; 0 for the first tick after idle), and sends it in the tick. Both ranks rest exactly
//! that gap before the tick's work, after draining their GPU queue ([`crate::StepModel::sync`]), so neither waits on
//! the other in a collective, and neither rests with a collective in flight. A gap of 0 takes no drain at all (light
//! load keeps the decode's lookahead). The prefill is paced in leo-model (`with_prefill_pace`): every rank rests the
//! gap rank 0's [`Governor`] gives after each chunk of a prefill slice, so the busy clock restarts after a paced
//! prefill tick (no second rest for the same work).

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The longest rest before one decode step or cycle: a safety bound far below the transport's ~2 s spin bound.
pub const MAX_DECODE_GAP: Duration = Duration::from_secs(1);
/// The longest rest after one prefill chunk (leo-model caps it there too).
pub const MAX_PREFILL_GAP: Duration = Duration::from_secs(15);
/// The largest sleep ratio: rests of at most 4× the busy time, so the GPU stays at least 20 % busy.
pub const R_MAX: f64 = 4.0;
/// The controller's proportional gain on the relative error.
pub const KP: f64 = 0.5;
/// The controller's integral gain on the relative error, per second.
pub const KI: f64 = 1.0;
/// The power window: the shortest span between controller updates and rank 1's report period.
pub const WINDOW: Duration = Duration::from_secs(1);
/// How old rank 1's latest report may be to count.
pub const REPORT_TTL: Duration = Duration::from_secs(3);
/// The longest time step one update integrates (a long prefill cycle, an idle spell).
const MAX_DT: f64 = 2.0;

/// A rank's cumulative GPU energy: joules and seconds over its completed power windows (monotone).
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Energy {
    pub joules: f64,
    pub secs: f64,
}

impl Energy {
    /// The mean power between `earlier` and `self`; None when no window completed in between (or the counter went
    /// back, a restarted sampler).
    pub fn mean_since(self, earlier: Energy) -> Option<f64> {
        let secs = self.secs - earlier.secs;
        let w = (self.joules - earlier.joules) / secs;
        (secs > 0.0 && w.is_finite()).then_some(w)
    }
}

/// This rank's cumulative GPU energy now; None without a reading.
pub type PowerSource = Box<dyn FnMut() -> Option<Energy> + Send>;

/// Rank 1's latest reported cumulative energy and when it arrived (written by the control channel's report reader).
pub type PeerPower = Arc<Mutex<Option<(Energy, Instant)>>>;

/// A throttled request's prefill pacing as the engine hands it to the model ([`crate::StepModel::set_pace`]): the
/// target, and the rest after a chunk of `busy` work. Rank 0's asks its [`Governor`] (`busy · r`, at most
/// [`MAX_PREFILL_GAP`]); rank 1's gives 0, since every rank rests rank 0's.
#[derive(Clone)]
pub struct PrefillPace {
    pub watts: u16,
    pub gap: Arc<dyn Fn(Duration) -> Duration + Send + Sync>,
}

/// The rest after `busy` at sleep ratio `r`: `busy · r`, rounded down to the microsecond, at most `cap`.
pub fn gap(busy: Duration, r: f64, cap: Duration) -> Duration {
    if r.is_nan() || r <= 0.0 {
        return Duration::ZERO;
    }
    let us = busy.as_micros() as f64 * r.min(R_MAX);
    Duration::from_micros(us as u64).min(cap)
}

/// The PI controller: the sleep ratio from the measured power against the target.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Controller {
    integral: f64,
    r: f64,
}

impl Controller {
    /// The current sleep ratio, in `[0, R_MAX]`.
    pub fn ratio(&self) -> f64 {
        self.r
    }

    /// One update from `measured` watts against `target` watts after `dt` seconds; returns the new ratio. Non-finite
    /// or non-positive inputs leave it unchanged.
    pub fn update(&mut self, measured: f64, target: f64, dt: f64) -> f64 {
        if !(measured.is_finite() && target > 0.0 && dt > 0.0) {
            return self.r;
        }
        let e = (measured - target) / target;
        let p = KP * e;
        // Anti-windup: no integration upwards while the output is held at R_MAX. Downwards it always integrates, so
        // under target the integrator bleeds to 0 and the ratio follows.
        let saturated = e > 0.0 && p + self.integral >= R_MAX;
        if !saturated {
            self.integral = (self.integral + KI * e * dt).clamp(0.0, R_MAX);
        }
        self.r = (p + self.integral).clamp(0.0, R_MAX);
        self.r
    }
}

/// One rank's energy counter as the governor reads it: the reading at its previous update.
#[derive(Default)]
struct Meter {
    mark: Option<Energy>,
}

impl Meter {
    /// The mean power since the previous update from the counter's reading `now`; moves the mark only when a window
    /// completed in between (the first reading only sets it; a counter that went back restarts it).
    fn mean(&mut self, now: Option<Energy>) -> Option<f64> {
        let e = now?;
        let Some(mark) = self.mark else {
            self.mark = Some(e);
            return None;
        };
        if e.secs < mark.secs {
            self.mark = Some(e);
            return None;
        }
        let w = e.mean_since(mark)?;
        self.mark = Some(e);
        Some(w)
    }
}

/// Rank 0's live power control: the controller, the power readings it runs on, the engine-wide target.
pub struct Governor {
    ctl: Controller,
    own: Option<PowerSource>,
    peer: PeerPower,
    own_meter: Meter,
    peer_meter: Meter,
    target: Option<u16>,
    /// The last update (None before the first).
    last: Option<Instant>,
}

impl Governor {
    pub fn new(own: Option<PowerSource>, peer: PeerPower) -> Self {
        Governor {
            ctl: Controller::default(),
            own,
            peer,
            own_meter: Meter::default(),
            peer_meter: Meter::default(),
            target: None,
            last: None,
        }
    }

    /// The engine-wide target from now on, set at each admission (None: unthrottled, ratio 0). The controller's
    /// state carries over.
    pub fn set_target(&mut self, watts: Option<u16>) {
        self.target = watts;
    }

    /// The measured power at `now`: the higher of the two ranks' mean power since the previous update (rank 1's
    /// only while its reports are fresh).
    fn measured(&mut self, now: Instant) -> Option<f64> {
        let own = self.own.as_mut().and_then(|f| f());
        let own = self.own_meter.mean(own);
        let peer = (*self.peer.lock().unwrap_or_else(|e| e.into_inner()))
            .filter(|(_, at)| now.saturating_duration_since(*at) <= REPORT_TTL)
            .map(|(e, _)| e);
        let peer = self.peer_meter.mean(peer);
        match (own, peer) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    }

    /// The sleep ratio now: 0 without a target; else the controller's, updated first when a window has passed
    /// since its last update (held when no power was measured since).
    pub fn ratio(&mut self) -> f64 {
        self.ratio_at(Instant::now())
    }

    /// [`Governor::ratio`] at `now` (the tests' clock).
    pub fn ratio_at(&mut self, now: Instant) -> f64 {
        let Some(target) = self.target else {
            return 0.0;
        };
        if self
            .last
            .is_none_or(|t| now.saturating_duration_since(t) >= WINDOW)
        {
            let dt = self
                .last
                .map_or(WINDOW, |t| now.saturating_duration_since(t))
                .as_secs_f64()
                .min(MAX_DT);
            if let Some(w) = self.measured(now) {
                let r = self.ctl.update(w, f64::from(target), dt);
                tracing::debug!(measured_w = w, target_w = target, r, "power control");
            }
            self.last = Some(now);
        }
        self.ctl.ratio()
    }
}

/// Rank 0's pacing of the engine's ticks: where the current busy interval started (None: idle).
#[derive(Debug, Default)]
pub(crate) struct Pacer {
    mark: Option<Instant>,
}

impl Pacer {
    /// The rest before the tick about to be sent, in microseconds: the busy time since the previous rest ended times
    /// `ratio()` (asked only when `paced`), at most [`MAX_DECODE_GAP`]; 0 when not `paced` or after idle. The next
    /// busy interval starts when this rest ends.
    pub(crate) fn decide(&mut self, paced: bool, ratio: impl FnOnce() -> f64) -> u32 {
        self.decide_at(Instant::now(), paced, ratio)
    }

    fn decide_at(&mut self, now: Instant, paced: bool, ratio: impl FnOnce() -> f64) -> u32 {
        let rest = match self.mark {
            Some(mark) if paced => {
                gap(now.saturating_duration_since(mark), ratio(), MAX_DECODE_GAP)
            }
            _ => Duration::ZERO,
        };
        self.mark = Some(now + rest);
        rest.as_micros() as u32
    }

    /// A paced prefill tick ended (it rested inside): the next busy interval starts now.
    pub(crate) fn restart(&mut self) {
        self.mark = Some(Instant::now());
    }

    /// The engine has nothing to run: the next tick starts a fresh busy interval.
    pub(crate) fn idle(&mut self) {
        self.mark = None;
    }
}

pub(crate) fn lock_governor(g: &Mutex<Governor>) -> std::sync::MutexGuard<'_, Governor> {
    g.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaps_from_busy_and_ratio() {
        let ms = Duration::from_millis;
        assert_eq!(gap(ms(10), 1.0, MAX_DECODE_GAP), ms(10));
        assert_eq!(gap(ms(10), 2.5, MAX_DECODE_GAP), ms(25));
        assert_eq!(
            gap(Duration::from_nanos(11_999), 1.0, MAX_DECODE_GAP),
            Duration::from_micros(11)
        );
        assert_eq!(gap(ms(400), 4.0, MAX_DECODE_GAP), MAX_DECODE_GAP, "capped");
        assert_eq!(gap(ms(10), 9.0, MAX_DECODE_GAP), ms(40), "ratio clamped");
        for r in [0.0, -1.0, f64::NAN] {
            assert_eq!(gap(ms(10), r, MAX_DECODE_GAP), Duration::ZERO, "{r}");
        }
    }

    #[test]
    fn the_pacer_rests_after_busy_time_only() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let mut p = Pacer::default();
        assert_eq!(
            p.decide_at(t0, true, || 1.0),
            0,
            "the first tick after idle"
        );
        assert_eq!(p.decide_at(t0 + ms(4), true, || 2.5), 10_000);
        // That rest ends at 14 ms: the next interval is busy from there.
        assert_eq!(p.decide_at(t0 + ms(20), true, || 1.0), 6_000);
        assert_eq!(p.decide_at(t0 + ms(40), false, || unreachable!()), 0);
        assert_eq!(
            p.decide_at(t0 + ms(45), true, || 9.0),
            5_000 * 4,
            "ratio clamped"
        );
        assert_eq!(
            p.decide_at(t0 + Duration::from_secs(5), true, || 1.0),
            MAX_DECODE_GAP.as_micros() as u32,
            "capped"
        );
        p.idle();
        assert_eq!(p.decide_at(t0 + Duration::from_secs(9), true, || 1.0), 0);
        p.restart();
        assert!(p.mark.unwrap() >= t0);
    }

    /// A simulated Mac: the GPU draws `busy_w` while working and `idle_w` while resting, so a window at ratio `r`
    /// averages `idle + (busy − idle) / (1 + r)`; the controller sees the previous window's mean (one window late).
    struct Plant {
        idle_w: f64,
        busy_w: f64,
    }

    impl Plant {
        fn power(&self, r: f64) -> f64 {
            self.idle_w + (self.busy_w - self.idle_w) / (1.0 + r)
        }
    }

    /// Runs `steps` one-second windows; returns the power of each window.
    fn simulate(c: &mut Controller, plant: &Plant, target: f64, steps: usize) -> Vec<f64> {
        let mut seen = plant.power(c.ratio());
        (0..steps)
            .map(|_| {
                let r = c.update(seen, target, 1.0);
                seen = plant.power(r);
                seen
            })
            .collect()
    }

    #[test]
    fn converges_to_the_target_from_far_and_near() {
        for (busy_w, target) in [
            (180.0, 150.0),
            (180.0, 90.0),
            (180.0, 50.0),
            (120.0, 100.0),
            (250.0, 60.0),
        ] {
            let plant = Plant {
                idle_w: 8.0,
                busy_w,
            };
            let mut c = Controller::default();
            let p = simulate(&mut c, &plant, target, 40);
            for (i, w) in p[25..].iter().enumerate() {
                assert!(
                    (w - target).abs() < 0.03 * target,
                    "{busy_w} W at {target} W: window {}: {w:.1} W ({p:.1?})",
                    i + 25
                );
            }
            // No overshoot below 70 % of the target on the way down.
            assert!(p.iter().all(|&w| w > 0.7 * target), "{p:.1?}");
            assert!(c.ratio() > 0.0 && c.ratio() < R_MAX);
        }
    }

    #[test]
    fn under_target_it_does_not_throttle() {
        let mut c = Controller::default();
        let plant = Plant {
            idle_w: 8.0,
            busy_w: 70.0,
        };
        let p = simulate(&mut c, &plant, 100.0, 10);
        assert_eq!(c.ratio(), 0.0);
        assert!(p.iter().all(|&w| w == 70.0));
        // Throttling, then the load drops (idle): the ratio bleeds to 0 within a few windows.
        let heavy = Plant {
            idle_w: 8.0,
            busy_w: 200.0,
        };
        simulate(&mut c, &heavy, 100.0, 30);
        assert!(c.ratio() > 0.5, "{}", c.ratio());
        let idle = Plant {
            idle_w: 8.0,
            busy_w: 8.0,
        };
        simulate(&mut c, &idle, 100.0, 5);
        assert_eq!(c.ratio(), 0.0, "idle: no throttling");
        assert_eq!(c.integral, 0.0, "the integrator bled down");
    }

    #[test]
    fn clamps_and_does_not_wind_up() {
        // A target below what full throttling reaches: the ratio pins at R_MAX and the integrator stops there.
        let plant = Plant {
            idle_w: 8.0,
            busy_w: 200.0,
        };
        let mut c = Controller::default();
        let p = simulate(&mut c, &plant, 30.0, 60);
        assert_eq!(c.ratio(), R_MAX);
        assert!(c.integral <= R_MAX);
        assert!((p[59] - plant.power(R_MAX)).abs() < 1e-9);
        // Once the target is reachable again, it recovers at once rather than unwinding a large integral.
        let p = simulate(&mut c, &plant, 120.0, 25);
        assert!(p[2] > 60.0, "{p:.1?}");
        assert!((p[24] - 120.0).abs() < 0.03 * 120.0, "{p:.1?}");
    }

    #[test]
    fn bad_readings_hold_the_ratio() {
        let mut c = Controller::default();
        c.update(200.0, 100.0, 1.0);
        let r = c.ratio();
        assert!(r > 0.0);
        for (m, t, dt) in [
            (f64::NAN, 100.0, 1.0),
            (200.0, 0.0, 1.0),
            (200.0, 100.0, 0.0),
        ] {
            assert_eq!(c.update(m, t, dt), r);
        }
    }

    /// A rank whose sampler has run `secs` at `w` watts.
    fn energy(w: f64, secs: f64) -> Energy {
        Energy {
            joules: w * secs,
            secs,
        }
    }

    /// A governor on counters the test moves: this rank's and rank 1's (its report arriving at `at`).
    fn governor() -> (Governor, Arc<Mutex<Option<Energy>>>, PeerPower) {
        let own = Arc::new(Mutex::new(None::<Energy>));
        let peer = PeerPower::default();
        let o = own.clone();
        let g = Governor::new(Some(Box::new(move || *o.lock().unwrap())), peer.clone());
        (g, own, peer)
    }

    #[test]
    fn meters_take_the_mean_since_the_previous_update() {
        let mut m = Meter::default();
        assert_eq!(m.mean(None), None);
        assert_eq!(
            m.mean(Some(energy(100.0, 10.0))),
            None,
            "the first reading sets the mark"
        );
        let e = Energy {
            joules: 1000.0 + 3.0 * 40.0,
            secs: 13.0,
        };
        assert_eq!(m.mean(Some(e)), Some(40.0));
        assert_eq!(m.mean(Some(e)), None, "no window since: the mark stays");
        let later = Energy {
            joules: e.joules + 2.0 * 70.0,
            secs: 15.0,
        };
        assert_eq!(m.mean(Some(later)), Some(70.0));
        assert_eq!(m.mean(Some(energy(5.0, 1.0))), None, "a restarted counter");
        assert_eq!(m.mean(Some(energy(5.0, 2.0))), Some(5.0));
    }

    #[test]
    fn the_governor_controls_on_the_higher_rank() {
        let t0 = Instant::now();
        let s = Duration::from_secs;
        let (mut g, own, peer) = governor();
        assert_eq!(g.ratio_at(t0), 0.0, "no target");
        g.set_target(Some(100));
        *own.lock().unwrap() = Some(energy(80.0, 10.0));
        *peer.lock().unwrap() = Some((energy(80.0, 10.0), t0));
        assert_eq!(g.ratio_at(t0), 0.0, "the first readings only set the marks");
        // Over the next 2 s rank 0 averages 80 W, rank 1 200 W: rank 1's counts.
        *own.lock().unwrap() = Some(Energy {
            joules: 800.0 + 160.0,
            secs: 12.0,
        });
        *peer.lock().unwrap() = Some((
            Energy {
                joules: 800.0 + 400.0,
                secs: 12.0,
            },
            t0 + s(2),
        ));
        let r = g.ratio_at(t0 + s(2));
        let mut c = Controller::default();
        assert_eq!(r, c.update(200.0, 100.0, 2.0), "rank 1's 200 W counts");
        assert_eq!(
            g.ratio_at(t0 + s(2) + WINDOW / 2),
            r,
            "at most once per window"
        );
        // No window completed since: the ratio holds. A stale report does not count.
        assert_eq!(g.ratio_at(t0 + s(4)), r);
        *own.lock().unwrap() = Some(Energy {
            joules: 960.0 + 2.0 * 150.0,
            secs: 14.0,
        });
        *peer.lock().unwrap() = Some((energy(500.0, 20.0), t0 + s(4)));
        let r2 = g.ratio_at(t0 + s(4) + 2 * REPORT_TTL);
        assert_eq!(r2, c.update(150.0, 100.0, MAX_DT), "only rank 0's 150 W");
        g.set_target(None);
        assert_eq!(g.ratio_at(t0 + s(30)), 0.0, "unthrottled");
    }

    /// A Mac in 5 ms steps under the governor, as the engine runs it: busy intervals of `busy_s` at `busy_w`, each
    /// ending in a pacing point where rank 0 asks the governor and rests `busy · r` (capped as decode or prefill
    /// gaps are) at `idle_w`; the power sampler completes a 1 s window at a time into the cumulative energy. Returns
    /// the mean power and the highest ratio over the second half of `secs`.
    fn run_plant(busy_s: f64, busy_w: f64, idle_w: f64, target: u16, secs: f64) -> (f64, f64) {
        let cap = if busy_s < 0.5 {
            MAX_DECODE_GAP
        } else {
            MAX_PREFILL_GAP
        };
        let (mut g, own, _peer) = governor();
        g.set_target(Some(target));
        let t0 = Instant::now();
        let dt = 0.005;
        let (mut t, mut busy_left, mut rest_left) = (0.0, busy_s, 0.0);
        let (mut total, mut window, mut window_start) = (Energy::default(), 0.0, 0.0);
        let (mut half_j, mut r_max) = (0.0, 0.0f64);
        *own.lock().unwrap() = Some(total);
        while t < secs {
            let w = if rest_left > 0.0 { idle_w } else { busy_w };
            window += w * dt;
            if t >= secs / 2.0 {
                half_j += w * dt;
            }
            t += dt;
            if t - window_start >= 1.0 - 1e-9 {
                total.joules += window;
                total.secs += t - window_start;
                *own.lock().unwrap() = Some(total);
                (window, window_start) = (0.0, t);
            }
            if rest_left > 0.0 {
                rest_left -= dt;
                continue;
            }
            busy_left -= dt;
            if busy_left <= 1e-9 {
                let r = g.ratio_at(t0 + Duration::from_secs_f64(t));
                if t >= secs / 2.0 {
                    r_max = r_max.max(r);
                }
                rest_left = gap(Duration::from_secs_f64(busy_s), r, cap).as_secs_f64();
                busy_left = busy_s;
            }
        }
        (half_j / (secs / 2.0), r_max)
    }

    /// The closed loop holds the target whether a busy interval is far shorter than the power window (decode steps)
    /// or far longer (prefill chunks): the controller sees whole busy + rest cycles, so it neither saturates nor
    /// winds up on a chunk's busy power alone.
    #[test]
    fn the_loop_holds_the_target_for_short_and_long_busy_intervals() {
        for busy_s in [0.02, 0.1, 2.5, 4.0] {
            for target in [150, 90, 50] {
                let (mean, r_max) = run_plant(busy_s, 180.0, 8.0, target, 600.0);
                let t = f64::from(target);
                assert!(
                    (mean - t).abs() < 0.06 * t,
                    "busy {busy_s} s, target {target} W: mean {mean:.1} W"
                );
                assert!(
                    r_max < R_MAX,
                    "busy {busy_s} s, target {target} W: r saturated"
                );
            }
        }
        // Under target: no rest at all.
        let (mean, r_max) = run_plant(2.5, 70.0, 8.0, 100, 120.0);
        assert_eq!((mean.round(), r_max), (70.0, 0.0));
    }
}
