//! Quiet hours: `leoctl quiet on|off|auto|status`, `leoctl thermal`, and the serve's `--throttle`.
//!
//! - leo.toml's optional `[quiet]` (`hours`, `watts`: the power target in GPU watts per Mac; no defaults,
//!   [`leo_quiet::QuietConfig`]) is read from this Mac's config (`leo_paths::config_file`, which `leoctl sync`
//!   installs on every host).
//! - `on [--watts N]` / `off` write the override `quiet.json` in rank 0's state dir (its sync record's `state`;
//!   over ssh, or here when
//!   rank 0 is this Mac), atomically (a temporary file, then `mv`). It lasts until the next boundary of
//!   `[quiet] hours`, computed in this Mac's local time zone; without `hours` until it is changed. `on` takes its
//!   target from `--watts`, else `[quiet] watts`, else refuses naming both.
//! - `auto` removes the override (the schedule decides again); it refuses naming the missing `[quiet]` keys.
//! - `status`: the config, the override, the effective throttle, and each host's GPU and package power, fans, GPU
//!   temperature and thermal pressure (the remote hosts' through
//!   `ssh <alias> <its recorded leoctl> --json thermal --count 1`).
//! - `leoctl thermal [--every S] [--count N]` samples this Mac ([`leo_obs::thermal::read`], and power over the
//!   interval since the previous sample, [`leo_obs::power`]); one [`ThermalLine`] per sample: a log line, or with
//!   `--json` a `thermal` event.
//!
//! Output as every leoctl command: human lines through `tracing` (stderr); with `--json`, result events on stdout
//! ([`crate::out`]): `quiet` (on/off/auto), `quiet_status`, `thermal`, and `quiet` in `status`.
//!
//! `leoctl serve --throttle none|<watts>|quiet` passes the same flag to `leo-rank` (serving mode); the cooperative
//! serve defaults to `quiet`, the exclusive one to `none`. `leoctl run` (bench, regression, ...) passes nothing: its
//! throttle is `none`. Rank 0 decides each request's target itself (`quiet`: [`leo_quiet::effective`] in the zone
//! the launcher passes as `TZ`, [`local_tz`]) and holds both Macs' GPU power to it; the launch records the
//! requested mode (`throttle` in launch.json and status.json) and, for `quiet`, the state at launch
//! ([`QuietSnapshot`]).

use crate::launch::{Cluster, Res, fail, unix_now};
use crate::out;
use clap::Subcommand;
use leo_obs::power::{Power, PowerSampler};
use leo_paths::host::{hostname, sh_quote, utc_iso};
use leo_quiet::{Mode, Override, QuietConfig, Source, State, Watts};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------- the serve's throttle

/// `--throttle`: unthrottled, a fixed power target (GPU watts per Mac), or quiet hours (rank 0 follows `[quiet]`
/// and the override).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Throttle {
    None,
    Watts(Watts),
    Quiet,
}

impl FromStr for Throttle {
    type Err = String;
    fn from_str(s: &str) -> Result<Throttle, String> {
        match s {
            "none" => Ok(Throttle::None),
            "quiet" => Ok(Throttle::Quiet),
            n => n
                .parse::<Watts>()
                .map(Throttle::Watts)
                .map_err(|e| format!("{e}; or `none` or `quiet`")),
        }
    }
}

impl fmt::Display for Throttle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Throttle::None => f.write_str("none"),
            Throttle::Watts(w) => write!(f, "{w}"),
            Throttle::Quiet => f.write_str("quiet"),
        }
    }
}

/// The quiet state when a `--throttle quiet` launch started (launch.json's `quiet_state`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuietSnapshot {
    /// The effective throttle then: `none` or the target GPU watts per Mac (`120`).
    pub throttle: String,
    /// `schedule`, `override` or `none`.
    pub source: String,
    /// Inside `[quiet] hours`; null without hours.
    pub in_hours: Option<bool>,
    /// Unix seconds the state lasts until at most; null: until changed.
    pub until: Option<i64>,
}

impl QuietSnapshot {
    pub fn of(s: &State) -> QuietSnapshot {
        QuietSnapshot {
            throttle: leo_obs::throttle_label(s.throttle),
            source: source_name(s.source).into(),
            in_hours: s.in_hours,
            until: s.until,
        }
    }
}

fn source_name(s: Source) -> &'static str {
    match s {
        Source::Schedule => "schedule",
        Source::Override => "override",
        Source::None => "none",
    }
}

/// What a launch with `throttle` records: the snapshot (quiet only) and the effective label at launch.
pub(crate) fn at_launch(cl: &Cluster, throttle: Throttle) -> Res<(Option<QuietSnapshot>, String)> {
    match throttle {
        Throttle::None => Ok((None, leo_obs::throttle_label(None))),
        Throttle::Watts(w) => Ok((None, leo_obs::throttle_label(Some(w.get())))),
        Throttle::Quiet => {
            let s = state_now(cl)?;
            let snap = QuietSnapshot::of(&s);
            let label = snap.throttle.clone();
            Ok((Some(snap), label))
        }
    }
}

// ---------------------------------------------------------------- the rank's time zone

/// The time zone the ranks evaluate `[quiet] hours` in: this Mac's (`$TZ` when set, else the zone
/// `/etc/localtime` links to); None when neither says (the rank then uses its own system zone).
pub(crate) fn local_tz() -> Option<String> {
    tz_from(
        std::env::var("TZ").ok(),
        std::fs::read_link("/etc/localtime").ok(),
    )
}

pub(crate) fn tz_from(env: Option<String>, link: Option<PathBuf>) -> Option<String> {
    if let Some(tz) = env.filter(|t| !t.is_empty()) {
        return Some(tz);
    }
    let link = link?;
    let s = link.to_string_lossy();
    s.split_once("zoneinfo/")
        .map(|(_, z)| z.to_string())
        .filter(|z| !z.is_empty())
}

// ---------------------------------------------------------------- the override on rank 0's host

/// The installed `[quiet]` (this Mac's config, `leo_paths::config_file`).
fn config() -> Res<QuietConfig> {
    QuietConfig::load_from(&leo_paths::config_file()).map_err(|e| fail(1, e.to_string()))
}

/// The override file: `quiet.json` in rank 0's state dir, from its sync record.
fn override_path(cl: &Cluster) -> PathBuf {
    cl.installs[0].rec.state.join("quiet.json")
}

/// The override on rank 0's host; None: no file.
pub(crate) fn read_override(cl: &Cluster) -> Res<Option<Override>> {
    let err = |e: leo_quiet::Error| fail(1, format!("{}: {e}", cl.cfg.hosts[0].name));
    let path = override_path(cl);
    if cl.is_local(0) {
        return Override::read(&path).map_err(err);
    }
    let text = cl.sh_out(
        0,
        &format!(
            "f={}; if [ -f \"$f\" ]; then cat \"$f\"; fi",
            sh_quote(&path.to_string_lossy())
        ),
    )?;
    if text.trim().is_empty() {
        return Ok(None);
    }
    Override::parse(&text).map(Some).map_err(err)
}

/// Writes `ov` on rank 0's host atomically.
fn write_override(cl: &Cluster, ov: &Override) -> Res<()> {
    let path = override_path(cl);
    if cl.is_local(0) {
        return ov.write(&path).map_err(|e| fail(1, e.to_string()));
    }
    cl.sh_out(
        0,
        &format!(
            "set -e; f={}; mkdir -p \"$(dirname \"$f\")\"; t=\"$f.tmp.$$\"; \
             printf '%s\\n' {} > \"$t\"; mv -f \"$t\" \"$f\"",
            sh_quote(&path.to_string_lossy()),
            sh_quote(&ov.to_json())
        ),
    )
    .map(drop)
}

/// Removes the override on rank 0's host (none is fine).
fn remove_override(cl: &Cluster) -> Res<()> {
    let path = override_path(cl);
    if cl.is_local(0) {
        return Override::remove(&path).map_err(|e| fail(1, e.to_string()));
    }
    cl.sh_out(0, &format!("rm -f {}", sh_quote(&path.to_string_lossy())))
        .map(drop)
}
/// The effective state now, from the installed config and rank 0's override. An unreadable override is ignored with
/// a warning, as rank 0 does when it evaluates `quiet` per request.
fn state_now(cl: &Cluster) -> Res<State> {
    let cfg = config()?;
    let ov = read_override(cl).unwrap_or_else(|e| {
        tracing::warn!("[quiet] ignoring the override: {}", e.msg);
        None
    });
    Ok(leo_quiet::effective(
        &cfg,
        ov.as_ref(),
        unix_now(),
        &leo_quiet::local_minute,
    ))
}

/// The override `on`/`off` writes at `now`: until the next boundary of `[quiet] hours` (in `local`'s zone), or
/// until changed without hours.
pub(crate) fn new_override(
    cfg: &QuietConfig,
    mode: Mode,
    watts: Option<Watts>,
    now: i64,
    local: &dyn Fn(i64) -> u16,
) -> Override {
    Override {
        mode,
        watts,
        until: cfg.hours.map(|w| leo_quiet::next_boundary(&w, now, local)),
        set_at: now,
    }
}

// ---------------------------------------------------------------- leoctl quiet

#[derive(Subcommand)]
pub enum QuietCmd {
    /// Throttle now, until the next boundary of `[quiet] hours` (without hours: until changed).
    On {
        /// The power target in GPU watts per Mac, 1..=2000 (default: `[quiet] watts`).
        #[arg(long, value_name = "N")]
        watts: Option<Watts>,
    },
    /// Do not throttle, until the next boundary of `[quiet] hours` (without hours: until changed).
    Off,
    /// Follow the schedule (`[quiet] hours` and `watts`) again: removes the override.
    Auto,
    /// The config, the override, the effective throttle, and both Macs' GPU and package power, fans, temperature
    /// and thermal pressure.
    Status,
}

pub fn quiet(cmd: QuietCmd) -> i32 {
    match run_quiet(cmd) {
        Ok(()) => 0,
        Err(f) => {
            tracing::error!("[quiet] {}", f.msg);
            f.code
        }
    }
}

fn until_text(until: Option<i64>) -> String {
    match until {
        Some(u) => format!("until {}", utc_iso(u)),
        None => "until changed".into(),
    }
}

fn run_quiet(cmd: QuietCmd) -> Res<()> {
    let cl = Cluster::installed()?;
    let cfg = config()?;
    let now = unix_now();
    let local = &leo_quiet::local_minute;
    let (action, ov) = match cmd {
        QuietCmd::On { watts } => {
            let watts = cfg.on_watts(watts).map_err(|e| fail(1, e.to_string()))?;
            let ov = new_override(&cfg, Mode::On, Some(watts), now, local);
            write_override(&cl, &ov)?;
            tracing::info!("quiet on: {watts} W {}", until_text(ov.until));
            ("on", Some(ov))
        }
        QuietCmd::Off => {
            let ov = new_override(&cfg, Mode::Off, None, now, local);
            write_override(&cl, &ov)?;
            tracing::info!("quiet off {}", until_text(ov.until));
            ("off", Some(ov))
        }
        QuietCmd::Auto => {
            cfg.schedule().map_err(|e| fail(1, e.to_string()))?;
            remove_override(&cl)?;
            let s = leo_quiet::effective(&cfg, None, now, local);
            tracing::info!(
                "quiet auto: throttle {} {}",
                leo_obs::throttle_label(s.throttle),
                until_text(s.until)
            );
            ("auto", None)
        }
        QuietCmd::Status => return status(&cl, &cfg),
    };
    let s = leo_quiet::effective(&cfg, ov.as_ref(), now, local);
    let mut v = quiet_value(&cfg, ov.as_ref(), &s, now);
    v["action"] = action.into();
    out::event("quiet", v);
    Ok(())
}

fn override_text(ov: Option<&Override>, now: i64) -> String {
    match ov {
        None => "none".into(),
        Some(o) => {
            let what = match (o.mode, o.watts) {
                (Mode::On, Some(w)) => format!("on {w} W"),
                (Mode::On, None) => "on".into(),
                (Mode::Off, _) => "off".into(),
            };
            let expired = if o.live(now) { "" } else { " (expired)" };
            format!(
                "{what} {}{expired}, set {}",
                until_text(o.until),
                utc_iso(o.set_at)
            )
        }
    }
}

/// `--- quiet: ...`, the one line of [`QuietCmd::Status`]'s state and `leoctl status`.
pub(crate) fn state_line(cfg: &QuietConfig, ov: Option<&Override>, s: &State, now: i64) -> String {
    let unset = || "unset".to_string();
    format!(
        "--- quiet: hours {}; watts {}; override {}; throttle {} ({}, {})\n",
        cfg.hours.map_or_else(unset, |w| w.to_string()),
        cfg.watts.map_or_else(unset, |w| w.to_string()),
        override_text(ov, now),
        leo_obs::throttle_label(s.throttle),
        source_name(s.source),
        until_text(s.until),
    )
}

/// The quiet object of `--json` (docs/ops.md §11): the config, the override (with `live`), the effective state.
pub(crate) fn quiet_value(
    cfg: &QuietConfig,
    ov: Option<&Override>,
    s: &State,
    now: i64,
) -> serde_json::Value {
    let ov = ov.map(|o| {
        json!({
            "mode": o.mode,
            "watts": o.watts,
            "until": o.until,
            "set_at": o.set_at,
            "live": o.live(now),
        })
    });
    json!({
        "hours": cfg.hours.map(|w| w.to_string()),
        "watts": cfg.watts,
        "override": ov,
        "throttle": leo_obs::throttle_label(s.throttle),
        "source": source_name(s.source),
        "in_hours": s.in_hours,
        "until": s.until,
    })
}

fn status(cl: &Cluster, cfg: &QuietConfig) -> Res<()> {
    let now = unix_now();
    let ov = read_override(cl)?;
    let s = leo_quiet::effective(cfg, ov.as_ref(), now, &leo_quiet::local_minute);
    let mut text = state_line(cfg, ov.as_ref(), &s, now);
    let tz = local_tz();
    if let Some(tz) = &tz {
        text += &format!("--- quiet: hours are local time ({tz})\n");
    }
    let mut hosts = Vec::new();
    for (i, h) in cl.cfg.hosts.iter().enumerate() {
        let t = if cl.is_local(i) {
            Ok(ThermalLine::sample(power_over(leo_obs::power::WINDOW)))
        } else {
            let leoctl = sh_quote(&cl.installs[i].rec.alias("leoctl").to_string_lossy());
            cl.sh_out(i, &format!("{leoctl} --json thermal --count 1"))
                .and_then(|o| {
                    let line = o.lines().rfind(|l| l.starts_with('{')).unwrap_or_default();
                    serde_json::from_str::<ThermalLine>(line)
                        .map_err(|e| fail(1, format!("{}: thermal line {line:?}: {e}", h.name)))
                })
        };
        match &t {
            Ok(t) => text += &format!("{}: {}\n", h.name, t.human()),
            Err(e) => text += &format!("{}: thermal unreadable: {}\n", h.name, e.msg),
        }
        let (thermal, error) = match t {
            Ok(t) => (Some(t), None),
            Err(e) => (None, Some(e.msg)),
        };
        hosts.push(json!({"host": h.name, "thermal": thermal, "error": error}));
    }
    tracing::info!("{}", text.trim_end());
    let mut v = quiet_value(cfg, ov.as_ref(), &s, now);
    v["tz"] = tz.into();
    v["hosts"] = hosts.into();
    out::event("quiet_status", v);
    Ok(())
}

/// `leoctl status`'s quiet line and its `--json` object (null when unreadable); None without an installed
/// config (nothing to say).
pub(crate) fn status_report() -> Option<(String, serde_json::Value)> {
    if !leo_paths::config_file().exists() {
        return None;
    }
    let r = (|| {
        let cl = Cluster::installed()?;
        let cfg = config()?;
        let ov = read_override(&cl)?;
        let now = unix_now();
        let s = leo_quiet::effective(&cfg, ov.as_ref(), now, &leo_quiet::local_minute);
        Ok::<_, crate::launch::Fail>((
            state_line(&cfg, ov.as_ref(), &s, now),
            quiet_value(&cfg, ov.as_ref(), &s, now),
        ))
    })();
    Some(r.unwrap_or_else(|e| {
        (
            format!("--- quiet: unreadable: {}\n", e.msg),
            serde_json::Value::Null,
        )
    }))
}

// ---------------------------------------------------------------- leoctl thermal

#[derive(clap::Args)]
pub struct ThermalArgs {
    /// Seconds between samples: each line's power is the mean over this interval (the first line's over 1 s).
    #[arg(long, value_name = "S", default_value_t = 1.0)]
    every: f64,
    /// Samples to take (default: until interrupted).
    #[arg(long, value_name = "N")]
    count: Option<u64>,
}

/// One `leoctl thermal` sample (with `--json`, the `thermal` event's fields).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThermalLine {
    /// Unix seconds (millisecond precision).
    pub t: f64,
    /// This Mac's short host name.
    pub host: String,
    /// Each fan's speed (rpm); empty when unread.
    pub fans_rpm: Vec<f64>,
    /// The fastest fan (rpm).
    pub fan_rpm: Option<f64>,
    /// The GPU die's hottest sensor (°C).
    pub temp_c: Option<f64>,
    /// The GPU sensors' mean (°C).
    pub temp_gpu_mean_c: Option<f64>,
    /// The CPU's hottest sensor (°C).
    pub temp_cpu_c: Option<f64>,
    /// `nominal`, `moderate`, `heavy`, `trapping` or `sleeping`.
    pub pressure: Option<String>,
    /// GPU power (W), the mean over `power_window_s` up to `t` (what the throttle's watts target).
    pub gpu_w: Option<f64>,
    /// The whole Mac's power (W), the same window.
    pub package_w: Option<f64>,
    /// The power window (s).
    pub power_window_s: Option<f64>,
}

/// A finite value; NaN (unread) is None.
fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// Power over `window` (blocks for it); None when it cannot be read (with a warning).
fn power_over(window: Duration) -> Option<Power> {
    leo_obs::power::measure(window)
        .map_err(|e| tracing::warn!("[thermal] power: {e}"))
        .ok()
}

impl ThermalLine {
    pub fn of(
        t: f64,
        host: &str,
        th: &leo_obs::thermal::Thermal,
        p: Option<&Power>,
    ) -> ThermalLine {
        ThermalLine {
            t,
            host: host.into(),
            fans_rpm: th.fans_rpm.clone(),
            fan_rpm: th.fans_rpm.iter().copied().reduce(f64::max),
            temp_c: th.temp_c,
            temp_gpu_mean_c: th.temp_gpu_mean_c,
            temp_cpu_c: th.temp_cpu_c,
            pressure: th.pressure.map(String::from),
            gpu_w: p.and_then(|p| finite(p.gpu_w)),
            package_w: p.and_then(|p| finite(p.package_w)),
            power_window_s: p.map(|p| p.window_s),
        }
    }

    /// A sample of this Mac now, with power `p` (a window that ended now).
    pub fn sample(p: Option<Power>) -> ThermalLine {
        let th = leo_obs::thermal::read();
        let t = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |d| (d.as_millis() as f64) / 1e3);
        let host = hostname();
        ThermalLine::of(
            t,
            host.split('.').next().unwrap_or_default(),
            &th,
            p.as_ref(),
        )
    }

    pub fn human(&self) -> String {
        let fans = if self.fans_rpm.is_empty() {
            "-".to_string()
        } else {
            self.fans_rpm
                .iter()
                .map(|f| format!("{f:.0}"))
                .collect::<Vec<_>>()
                .join("/")
        };
        let c = |v: Option<f64>| v.map_or("-".into(), |v| format!("{v:.1}"));
        format!(
            "gpu {} W; package {} W; fans {fans} rpm; gpu {} C; cpu {} C; pressure {}",
            c(self.gpu_w),
            c(self.package_w),
            c(self.temp_c),
            c(self.temp_cpu_c),
            self.pressure.as_deref().unwrap_or("-")
        )
    }
}

/// Sleeps `d`, polling the sampler every 100 ms (its package power is a mean of polls).
fn nap_polling(d: Duration, s: &mut Option<PowerSampler>) {
    let end = std::time::Instant::now() + d;
    loop {
        let left = end.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return;
        }
        std::thread::sleep(left.min(Duration::from_millis(100)));
        if let Some(s) = s.as_mut() {
            s.poll();
        }
    }
}

pub fn thermal(a: ThermalArgs) -> i32 {
    if !(a.every.is_finite() && a.every >= 0.1) {
        tracing::error!("[thermal] --every {}: want seconds >= 0.1", a.every);
        return 1;
    }
    let mut sampler = PowerSampler::new()
        .map_err(|e| tracing::warn!("[thermal] power: {e}"))
        .ok();
    let mut n = 0u64;
    loop {
        let window = if n == 0 {
            leo_obs::power::WINDOW
        } else {
            Duration::from_secs_f64(a.every)
        };
        nap_polling(window, &mut sampler);
        let l = ThermalLine::sample(sampler.as_mut().map(PowerSampler::sample));
        tracing::info!("{} {}", utc_iso(l.t as i64), l.human());
        out::event("thermal", serde_json::to_value(&l).expect("thermal json"));
        n += 1;
        if a.count.is_some_and(|c| n >= c) {
            return 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throttle_flag() {
        assert_eq!("none".parse::<Throttle>().unwrap(), Throttle::None);
        assert_eq!("quiet".parse::<Throttle>().unwrap(), Throttle::Quiet);
        let t = "120".parse::<Throttle>().unwrap();
        assert_eq!(t, Throttle::Watts(Watts::new(120).unwrap()));
        for (s, t) in [
            ("none", Throttle::None),
            ("quiet", Throttle::Quiet),
            ("120", t),
        ] {
            assert_eq!(t.to_string(), s);
        }
        for bad in ["", "0", "2001", "-5", "x", "120W", "Quiet"] {
            assert!(bad.parse::<Throttle>().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn tz_from_env_or_link() {
        let link = |s: &str| Some(PathBuf::from(s));
        assert_eq!(
            tz_from(Some("Etc/GMT-3".into()), link("/x/zoneinfo/Etc/UTC")).as_deref(),
            Some("Etc/GMT-3")
        );
        assert_eq!(
            tz_from(
                Some(String::new()),
                link("/var/db/timezone/zoneinfo/Etc/GMT+5")
            )
            .as_deref(),
            Some("Etc/GMT+5")
        );
        assert_eq!(
            tz_from(None, link("/usr/share/zoneinfo/Etc/UTC")).as_deref(),
            Some("Etc/UTC")
        );
        assert_eq!(tz_from(None, link("/etc/other")), None);
        assert_eq!(tz_from(None, None), None);
    }

    /// A fake zone: the local minute is the UTC minute plus `offset_min`.
    fn fixed(offset_min: i64) -> impl Fn(i64) -> u16 {
        move |t: i64| (t.div_euclid(60) + offset_min).rem_euclid(1440) as u16
    }

    #[test]
    fn override_until_is_the_next_boundary() {
        let cfg = QuietConfig::parse("[quiet]\nhours = \"22:00-07:00\"\nwatts = 40\n").unwrap();
        let day = 20_000 * 86_400;
        // 21:30 in a zone 60 min ahead of UTC (20:30 UTC): the boundary is 22:00 local = 21:00 UTC
        let now = day + 20 * 3600 + 30 * 60;
        let ov = new_override(&cfg, Mode::On, cfg.watts, now, &fixed(60));
        assert_eq!(ov.until, Some(day + 21 * 3600));
        assert_eq!((ov.mode, ov.set_at), (Mode::On, now));
        assert_eq!(ov.watts, Some(Watts::new(40).unwrap()));
        // inside the hours: the boundary is the end, 07:00 local the next day
        let now = day + 23 * 3600;
        let ov = new_override(&cfg, Mode::Off, None, now, &fixed(0));
        assert_eq!(ov.until, Some(day + 86_400 + 7 * 3600));
        // no hours: until changed
        let ov = new_override(&QuietConfig::default(), Mode::On, None, now, &fixed(0));
        assert_eq!(ov.until, None);
    }

    #[test]
    fn state_lines() {
        let cfg = QuietConfig::parse("[quiet]\nhours = \"22:00-07:00\"\nwatts = 40\n").unwrap();
        let now = 23 * 3600;
        let s = leo_quiet::effective(&cfg, None, now, &fixed(0));
        assert_eq!(
            state_line(&cfg, None, &s, now),
            "--- quiet: hours 22:00-07:00; watts 40; override none; throttle 40 (schedule, until \
             1970-01-02T07:00:00Z)\n"
        );
        let ov = new_override(&cfg, Mode::Off, None, now, &fixed(0));
        let s = leo_quiet::effective(&cfg, Some(&ov), now, &fixed(0));
        assert_eq!(
            state_line(&cfg, Some(&ov), &s, now),
            "--- quiet: hours 22:00-07:00; watts 40; override off until 1970-01-02T07:00:00Z, set \
             1970-01-01T23:00:00Z; throttle none (override, until 1970-01-02T07:00:00Z)\n"
        );
        let none = QuietConfig::default();
        let s = leo_quiet::effective(&none, None, now, &fixed(0));
        assert_eq!(
            state_line(&none, None, &s, now),
            "--- quiet: hours unset; watts unset; override none; throttle none (none, until changed)\n"
        );
        let snap = QuietSnapshot::of(&s);
        assert_eq!(
            serde_json::to_value(&snap).unwrap(),
            serde_json::json!({"throttle": "none", "source": "none", "in_hours": null, "until": null})
        );
    }

    #[test]
    fn thermal_line_json() {
        let th = leo_obs::thermal::Thermal {
            fans_rpm: vec![1200.0, 1350.4],
            temp_c: Some(61.24),
            pressure: Some("nominal"),
            ..Default::default()
        };
        let p = leo_obs::power::Power {
            gpu_w: 41.26,
            package_w: f64::NAN,
            window_s: 1.0,
        };
        let l = ThermalLine::of(1_796_040_000.123, "host-b", &th, Some(&p));
        assert_eq!(l.fan_rpm, Some(1350.4));
        let v = serde_json::to_value(&l).unwrap();
        assert_eq!(v["t"], 1_796_040_000.123);
        assert_eq!(v["host"], "host-b");
        assert_eq!(v["fans_rpm"], serde_json::json!([1200.0, 1350.4]));
        assert_eq!(v["temp_c"], 61.24);
        assert_eq!(v["pressure"], "nominal");
        assert!(v["temp_cpu_c"].is_null());
        assert_eq!(v["gpu_w"], 41.26);
        assert!(v["package_w"].is_null(), "NaN (unread) is null");
        assert_eq!(v["power_window_s"], 1.0);
        assert_eq!(
            l.human(),
            "gpu 41.3 W; package - W; fans 1200/1350 rpm; gpu 61.2 C; cpu - C; pressure nominal"
        );
        let empty = ThermalLine::of(0.0, "h", &Default::default(), None);
        assert_eq!(empty.fan_rpm, None);
        assert_eq!(
            empty.human(),
            "gpu - W; package - W; fans - rpm; gpu - C; cpu - C; pressure -"
        );
        let back: ThermalLine = serde_json::from_str(&serde_json::to_string(&l).unwrap()).unwrap();
        assert_eq!(back, l);
        // a line without the power fields (an older leoctl) still reads
        let mut old = v.clone();
        for k in ["gpu_w", "package_w", "power_window_s"] {
            old.as_object_mut().unwrap().remove(k);
        }
        let old: ThermalLine = serde_json::from_value(old).unwrap();
        assert_eq!(old.gpu_w, None);
    }
}
