//! Quiet hours: when Leo throttles its GPU work, and to which power target.
//!
//! - leo.toml's optional `[quiet]` ([`QuietConfig`]): `hours = "HH:MM-HH:MM"` ([`Window`], the system's local
//!   time, may wrap midnight) and `watts = N` ([`Watts`], the target GPU power in watts per Mac, which rank 0's
//!   controller holds the GPU work to). Neither has a default: without `hours` there is no schedule, without
//!   `watts` the schedule cannot throttle.
//! - The override file `quiet.json` in rank 0's state dir (`leo_paths::quiet_override`; [`Override`], written by
//!   `leoctl quiet`): `on` with a target or `off`, until the next schedule boundary (or until changed, without
//!   `hours`).
//! - [`effective`]: the throttle now, from both. A live override wins; else the schedule, when `hours` and
//!   `watts` are both set; else none.
//!
//! The schedule is evaluated in the process's local time zone ([`local_minute`], `localtime_r`): `$TZ` when set,
//! else the system's. Nothing here assumes a zone.

use std::fmt;
use std::path::Path;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// A quiet-hours error. The texts name the leo.toml keys (`[quiet] hours`, `[quiet] watts`) and leoctl's
/// `--watts`, so the user knows what to set.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// leo.toml (or its `[quiet]` section) is malformed or unreadable.
    #[error("{0}")]
    Config(String),
    /// The schedule (`auto`) needs keys that are unset.
    #[error("{}", missing_text(*.hours, *.watts))]
    Missing { hours: bool, watts: bool },
    /// `on` without a target from `--watts` or leo.toml.
    #[error(
        "no quiet target: pass `--watts N` (GPU watts per Mac, N in 1..=2000) or set `[quiet] watts = N` in leo.toml"
    )]
    NoWatts,
    /// The override file could not be read, parsed, written or removed.
    #[error("{0}")]
    Override(String),
}

fn missing_text(hours: bool, watts: bool) -> String {
    let keys: Vec<&str> = [
        (hours, "`[quiet] hours = \"HH:MM-HH:MM\"`"),
        (watts, "`[quiet] watts = N`"),
    ]
    .into_iter()
    .filter_map(|(m, k)| m.then_some(k))
    .collect();
    format!(
        "the quiet schedule needs `[quiet] hours` and `[quiet] watts` in leo.toml; set {}",
        keys.join(" and ")
    )
}

/// A power target: GPU watts per Mac, 1..=2000 (unthrottled is written `none`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "i64", into = "u16")]
pub struct Watts(u16);

impl Watts {
    pub const MIN: u16 = 1;
    pub const MAX: u16 = 2000;

    pub fn new(n: i64) -> Result<Watts, String> {
        match u16::try_from(n) {
            Ok(v) if (Watts::MIN..=Watts::MAX).contains(&v) => Ok(Watts(v)),
            _ => Err(format!(
                "watts {n} is not in {}..={} (GPU watts per Mac)",
                Watts::MIN,
                Watts::MAX
            )),
        }
    }

    pub fn get(self) -> u16 {
        self.0
    }
}

impl TryFrom<i64> for Watts {
    type Error = String;
    fn try_from(n: i64) -> Result<Watts, String> {
        Watts::new(n)
    }
}

impl From<Watts> for u16 {
    fn from(w: Watts) -> u16 {
        w.0
    }
}

impl FromStr for Watts {
    type Err = String;
    fn from_str(s: &str) -> Result<Watts, String> {
        let n: i64 = s
            .trim()
            .parse()
            .map_err(|_| format!("watts `{s}` is not an integer in 1..=2000"))?;
        Watts::new(n)
    }
}

impl fmt::Display for Watts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Minutes in a day.
pub const DAY_MINUTES: u16 = 1440;

/// Quiet hours `HH:MM-HH:MM` in local time: start inclusive, end exclusive; wraps midnight when start > end.
/// Start and end differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    start: u16,
    end: u16,
}

impl Window {
    /// From minutes of the day (0..1440).
    pub fn new(start: u16, end: u16) -> Result<Window, String> {
        if start >= DAY_MINUTES || end >= DAY_MINUTES {
            return Err(format!("minutes {start}-{end} are not within a day"));
        }
        if start == end {
            return Err(format!(
                "{} starts and ends at the same time",
                hhmm(start) + "-" + &hhmm(end)
            ));
        }
        Ok(Window { start, end })
    }

    /// The start, in minutes of the day.
    pub fn start(&self) -> u16 {
        self.start
    }

    /// The end (exclusive), in minutes of the day.
    pub fn end(&self) -> u16 {
        self.end
    }

    /// Whether the local minute of the day `m` is inside.
    pub fn contains(&self, m: u16) -> bool {
        if self.start < self.end {
            (self.start..self.end).contains(&m)
        } else {
            m >= self.start || m < self.end
        }
    }
}

fn hhmm(m: u16) -> String {
    format!("{:02}:{:02}", m / 60, m % 60)
}

fn parse_hhmm(s: &str) -> Option<u16> {
    let (h, m) = s.trim().split_once(':')?;
    let two = |x: &str| x.len() == 2 && x.bytes().all(|b| b.is_ascii_digit());
    if !two(h) || !two(m) {
        return None;
    }
    let (h, m): (u16, u16) = (h.parse().ok()?, m.parse().ok()?);
    (h < 24 && m < 60).then_some(h * 60 + m)
}

impl FromStr for Window {
    type Err = String;
    fn from_str(s: &str) -> Result<Window, String> {
        let bad =
            || format!("`{s}` is not \"HH:MM-HH:MM\" (24-hour local time; may wrap midnight)");
        let (a, b) = s.split_once('-').ok_or_else(bad)?;
        let (start, end) = (
            parse_hhmm(a).ok_or_else(bad)?,
            parse_hhmm(b).ok_or_else(bad)?,
        );
        Window::new(start, end)
    }
}

impl fmt::Display for Window {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}-{}", hhmm(self.start), hhmm(self.end))
    }
}

/// leo.toml's `[quiet]`. Both keys are optional and have no default; no section is the same as both unset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QuietConfig {
    pub hours: Option<Window>,
    pub watts: Option<Watts>,
}

#[derive(Deserialize)]
struct File {
    #[serde(default)]
    quiet: Option<RawQuiet>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawQuiet {
    hours: Option<String>,
    watts: Option<i64>,
}

impl QuietConfig {
    /// The section from leo.toml's text. Other keys and tables are ignored; unknown keys in `[quiet]` are refused.
    pub fn parse(text: &str) -> Result<QuietConfig, Error> {
        let f: File = toml::from_str(text).map_err(|e| Error::Config(format!("leo.toml: {e}")))?;
        let Some(q) = f.quiet else {
            return Ok(QuietConfig::default());
        };
        let hours = q
            .hours
            .map(|h| h.parse::<Window>())
            .transpose()
            .map_err(|e| Error::Config(format!("leo.toml [quiet] hours: {e}")))?;
        let watts = q
            .watts
            .map(Watts::new)
            .transpose()
            .map_err(|e| Error::Config(format!("leo.toml [quiet] watts: {e}")))?;
        Ok(QuietConfig { hours, watts })
    }

    /// The config at `path`; a missing file is no `[quiet]`.
    pub fn load_from(path: &Path) -> Result<QuietConfig, Error> {
        match std::fs::read_to_string(path) {
            Ok(text) => QuietConfig::parse(&text)
                .map_err(|e| Error::Config(format!("{}: {e}", path.display()))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(QuietConfig::default()),
            Err(e) => Err(Error::Config(format!("{}: {e}", path.display()))),
        }
    }

    /// The config of this process: `$LEO_CONFIG`, else `${XDG_CONFIG_HOME:-~/.config}/leo/leo.toml`
    /// (`leo_paths::config_file`, the same rule as leo-obs). A missing file means no `[quiet]`.
    pub fn load() -> Result<QuietConfig, Error> {
        match leo_paths::Paths::from_env() {
            Ok(p) => QuietConfig::load_from(p.config_file()),
            Err(_) => Ok(QuietConfig::default()),
        }
    }

    /// What the schedule (`leoctl quiet auto`) needs: both `hours` and `watts`, else an error naming the unset keys.
    pub fn schedule(&self) -> Result<(Window, Watts), Error> {
        match (self.hours, self.watts) {
            (Some(w), Some(l)) => Ok((w, l)),
            (h, l) => Err(Error::Missing {
                hours: h.is_none(),
                watts: l.is_none(),
            }),
        }
    }

    /// The target for `leoctl quiet on`: `--watts` when given, else `[quiet] watts`, else [`Error::NoWatts`].
    pub fn on_watts(&self, flag: Option<Watts>) -> Result<Watts, Error> {
        flag.or(self.watts).ok_or(Error::NoWatts)
    }
}

/// The override's mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    On,
    Off,
}

/// `quiet.json` in the state dir: `{"mode":"on"|"off","watts":N|null,"until":<unix s>|null,"set_at":<unix s>}`.
/// Ignored once `until` has passed; `until: null` lasts until it is changed or removed (`auto` removes it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Override {
    pub mode: Mode,
    /// The target of `on` (None with `off`, or `on` taking `[quiet] watts`).
    pub watts: Option<Watts>,
    /// Unix seconds it ends at (exclusive); None: until changed.
    pub until: Option<i64>,
    /// Unix seconds it was set at.
    pub set_at: i64,
}

impl Override {
    /// Whether it applies at `now` (unix seconds): before its `until`, or without one.
    pub fn live(&self, now: i64) -> bool {
        self.until.is_none_or(|u| now < u)
    }

    /// From the file's JSON text.
    pub fn parse(text: &str) -> Result<Override, Error> {
        serde_json::from_str(text).map_err(|e| Error::Override(format!("quiet override: {e}")))
    }

    /// The file's JSON text (one line).
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// The override at `path`; Ok(None): no file.
    pub fn read(path: &Path) -> Result<Option<Override>, Error> {
        match std::fs::read_to_string(path) {
            Ok(text) => Override::parse(&text)
                .map(Some)
                .map_err(|e| Error::Override(format!("{}: {e}", path.display()))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(Error::Override(format!("{}: {e}", path.display()))),
        }
    }

    /// Write it to `path` atomically (a temporary file beside it, then a rename), creating the directory.
    pub fn write(&self, path: &Path) -> Result<(), Error> {
        leo_paths::host::write_atomic(path, (self.to_json() + "\n").as_bytes())
            .map_err(|e| Error::Override(format!("{}: {e}", path.display())))
    }

    /// Remove the file at `path`; no file is fine.
    pub fn remove(path: &Path) -> Result<(), Error> {
        match std::fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(Error::Override(format!("{}: {e}", path.display()))),
        }
    }
}

/// What decided the throttle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// `[quiet] hours` and `watts`, no live override.
    Schedule,
    /// A live override file.
    Override,
    /// Neither: no live override and no complete schedule.
    None,
}

/// The effective quiet state at a moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    /// The power target to hold (GPU watts per Mac); None: unthrottled.
    pub throttle: Option<u16>,
    /// Whether the moment is inside `[quiet] hours`; None without hours.
    pub in_hours: Option<bool>,
    pub source: Source,
    /// Unix seconds this state lasts until at most: the override's `until`, or the schedule's next boundary;
    /// None: until something is changed.
    pub until: Option<i64>,
}

/// The throttle at `now` (unix seconds), with `local` mapping unix seconds to the local minute of the day
/// ([`local_minute`] in production). A live override wins (`on`: its watts, else `[quiet] watts`; `off`: none);
/// else the schedule when `hours` and `watts` are both set; else none.
pub fn effective(
    cfg: &QuietConfig,
    ov: Option<&Override>,
    now: i64,
    local: &dyn Fn(i64) -> u16,
) -> State {
    let in_hours = cfg.hours.map(|w| w.contains(local(now)));
    if let Some(o) = ov.filter(|o| o.live(now)) {
        let throttle = match o.mode {
            Mode::On => o.watts.or(cfg.watts).map(Watts::get),
            Mode::Off => None,
        };
        return State {
            throttle,
            in_hours,
            source: Source::Override,
            until: o.until,
        };
    }
    match cfg.schedule() {
        Ok((w, l)) => State {
            throttle: in_hours.unwrap_or(false).then_some(l.get()),
            in_hours,
            source: Source::Schedule,
            until: Some(next_boundary(&w, now, local)),
        },
        Err(_) => State {
            throttle: None,
            in_hours,
            source: Source::None,
            until: None,
        },
    }
}

/// How far [`next_boundary`] looks: 48 hours of minutes.
const BOUNDARY_STEPS: i64 = 48 * 60;

/// The first whole minute (unix seconds, a multiple of 60) after `now` at which being inside `window` changes,
/// stepping minute by minute through `local`, so a daylight-saving jump moves the boundary with it. Looks up to
/// 48 hours ahead (a window skipped by a jump is found the next day); returns that horizon when nothing changes.
pub fn next_boundary(window: &Window, now: i64, local: &dyn Fn(i64) -> u16) -> i64 {
    let inside = window.contains(local(now));
    let first = now - now.rem_euclid(60) + 60;
    (0..BOUNDARY_STEPS)
        .map(|i| first + 60 * i)
        .find(|&t| window.contains(local(t)) != inside)
        .unwrap_or(first + 60 * BOUNDARY_STEPS)
}

unsafe extern "C" {
    /// POSIX `tzset`: (re)reads `$TZ` / the system zone for `localtime_r`, which need not do it itself.
    fn tzset();
}

/// The local minute of the day (0..1440) of `unix` seconds, through `localtime_r` in the process's time zone
/// (`$TZ` when set, else the system's).
pub fn local_minute(unix: i64) -> u16 {
    let t = unix as libc::time_t;
    // SAFETY: tm is plain data, zeroed is valid; localtime_r writes only into it and returns null on failure.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let ok = unsafe {
        tzset();
        !libc::localtime_r(&t, &mut tm).is_null()
    };
    assert!(ok, "localtime_r failed for {unix}");
    (tm.tm_hour * 60 + tm.tm_min) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> Window {
        s.parse().unwrap()
    }

    fn wt(n: i64) -> Watts {
        Watts::new(n).unwrap()
    }

    /// A fake zone: local = unix minutes + `offset_min`, mod a day.
    fn fixed(offset_min: i64) -> impl Fn(i64) -> u16 {
        move |t: i64| (t.div_euclid(60) + offset_min).rem_euclid(1440) as u16
    }

    /// Unix seconds of day `d` (from the epoch, in the fake zone with offset 0) at hh:mm.
    fn at(d: i64, h: i64, m: i64) -> i64 {
        d * 86_400 + h * 3600 + m * 60
    }

    #[test]
    fn window_parsing() {
        let a = w("22:30-07:00");
        assert_eq!((a.start(), a.end()), (22 * 60 + 30, 7 * 60));
        assert_eq!(a.to_string(), "22:30-07:00");
        let b = w(" 00:00 - 23:59 ");
        assert_eq!((b.start(), b.end()), (0, 1439));
        assert_eq!(w("23:59-00:00").to_string(), "23:59-00:00");
        for bad in [
            "",
            "22:30",
            "22:30-",
            "24:00-07:00",
            "22:60-07:00",
            "7:00-08:00",
            "07:00-08:0",
            "07:00-08:00-09:00",
            "aa:bb-cc:dd",
            "+1:00-02:00",
        ] {
            assert!(bad.parse::<Window>().is_err(), "{bad:?} parsed");
        }
        let e = "07:00-07:00".parse::<Window>().unwrap_err();
        assert!(e.contains("same time"), "{e}");
        assert!(Window::new(0, 1440).is_err());
    }

    #[test]
    fn window_edges() {
        let day = w("09:00-17:00");
        assert!(!day.contains(8 * 60 + 59));
        assert!(day.contains(9 * 60), "start is inclusive");
        assert!(day.contains(17 * 60 - 1));
        assert!(!day.contains(17 * 60), "end is exclusive");
        let night = w("22:30-07:00");
        assert!(!night.contains(22 * 60 + 29));
        assert!(night.contains(22 * 60 + 30));
        assert!(night.contains(1439) && night.contains(0));
        assert!(night.contains(7 * 60 - 1));
        assert!(!night.contains(7 * 60));
        let to_last = w("00:00-23:59");
        assert!(to_last.contains(0) && !to_last.contains(1439));
        let from_last = w("23:59-00:00");
        assert!(from_last.contains(1439) && !from_last.contains(0));
    }

    #[test]
    fn watts_range() {
        assert_eq!(wt(1).get(), 1);
        assert_eq!(wt(2000).get(), 2000);
        for bad in [-1, 0, 2001, 70_000] {
            assert!(Watts::new(bad).is_err(), "{bad}");
        }
        assert_eq!("120".parse::<Watts>(), Ok(wt(120)));
        assert!("12o".parse::<Watts>().is_err());
        assert!("2001".parse::<Watts>().is_err());
        assert!(Watts::new(0).unwrap_err().contains("GPU watts per Mac"));
    }

    #[test]
    fn config_parse() {
        let none = QuietConfig::parse("rdma_dev = \"rdma_en4\"\n[ports]\nhttp = 1\n").unwrap();
        assert_eq!(none, QuietConfig::default());
        let empty = QuietConfig::parse("[quiet]\n").unwrap();
        assert_eq!(empty, QuietConfig::default());
        let both = QuietConfig::parse("[quiet]\nhours = \"22:30-07:00\"\nwatts = 50\n").unwrap();
        assert_eq!(both.hours, Some(w("22:30-07:00")));
        assert_eq!(both.watts, Some(wt(50)));

        let e = QuietConfig::parse("[quiet]\nhours = \"22:30\"\n").unwrap_err();
        assert!(e.to_string().contains("[quiet] hours"), "{e}");
        let e = QuietConfig::parse("[quiet]\nwatts = 2001\n").unwrap_err();
        assert!(e.to_string().contains("[quiet] watts"), "{e}");
        let e = QuietConfig::parse("[quiet]\nhour = \"22:30-07:00\"\n").unwrap_err();
        assert!(e.to_string().contains("hour"), "{e}");
    }

    #[test]
    fn repo_leo_toml_has_no_quiet_values() {
        let c = QuietConfig::parse(include_str!("../../../leo.example.toml")).unwrap();
        assert_eq!(c, QuietConfig::default(), "no default hours or watts");
    }

    #[test]
    fn load_from_missing_file_is_none() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("leo.toml");
        assert_eq!(QuietConfig::load_from(&p), Ok(QuietConfig::default()));
        std::fs::write(&p, "[quiet]\nwatts = 40\n").unwrap();
        assert_eq!(QuietConfig::load_from(&p).unwrap().watts, Some(wt(40)));
        std::fs::write(&p, "[quiet]\nwatts = 0\n").unwrap();
        let e = QuietConfig::load_from(&p).unwrap_err().to_string();
        assert!(e.contains("leo.toml") && e.contains("[quiet] watts"), "{e}");
    }

    #[test]
    fn error_texts_name_the_keys() {
        let none = QuietConfig::default();
        let e = none.schedule().unwrap_err().to_string();
        assert!(
            e.contains("`[quiet] hours = ") && e.contains("`[quiet] watts = N`"),
            "{e}"
        );
        let hours_only = QuietConfig {
            hours: Some(w("22:00-06:00")),
            watts: None,
        };
        let e = hours_only.schedule().unwrap_err();
        assert_eq!(
            e,
            Error::Missing {
                hours: false,
                watts: true
            }
        );
        let t = e.to_string();
        assert!(
            t.contains("set `[quiet] watts = N`") && !t.contains("set `[quiet] hours"),
            "{t}"
        );
        let watts_only = QuietConfig {
            hours: None,
            watts: Some(wt(50)),
        };
        let t = watts_only.schedule().unwrap_err().to_string();
        assert!(
            t.contains("set `[quiet] hours = ") && !t.contains("watts = N"),
            "{t}"
        );

        let e = none.on_watts(None).unwrap_err().to_string();
        assert!(e.contains("--watts") && e.contains("[quiet] watts"), "{e}");
        assert_eq!(watts_only.on_watts(None), Ok(wt(50)));
        assert_eq!(watts_only.on_watts(Some(wt(30))), Ok(wt(30)));
        assert_eq!(none.on_watts(Some(wt(30))), Ok(wt(30)));
    }

    #[test]
    fn next_boundary_across_midnight() {
        let night = w("22:30-07:00");
        let local = fixed(0);
        // Inside, before midnight: the end, the next morning.
        assert_eq!(
            next_boundary(&night, at(10, 23, 0) + 17, &local),
            at(11, 7, 0)
        );
        // Outside: today's start.
        assert_eq!(next_boundary(&night, at(10, 12, 0), &local), at(10, 22, 30));
        // On the start minute itself: inside, so the end.
        assert_eq!(next_boundary(&night, at(10, 22, 30), &local), at(11, 7, 0));
        // One second before the end.
        assert_eq!(
            next_boundary(&night, at(11, 7, 0) - 1, &local),
            at(11, 7, 0)
        );
        // A zone offset moves the boundary in unix time.
        assert_eq!(
            next_boundary(&night, at(10, 12, 0), &fixed(60)),
            at(10, 21, 30)
        );
    }

    #[test]
    fn next_boundary_follows_a_dst_jump() {
        // A fake zone that springs forward one hour at unix `jump` (local 02:00 becomes 03:00).
        let jump = at(20, 2, 0);
        let local = move |t: i64| fixed(if t >= jump { 60 } else { 0 })(t);
        // Inside 01:30-02:30 at 01:45: the jump lands at 03:00, outside, so the boundary is the jump.
        assert_eq!(
            next_boundary(&w("01:30-02:30"), at(20, 1, 45), &local),
            jump
        );
        // A window the jump skips is found the next day (its start, in the shifted zone).
        let skipped = w("02:10-02:40");
        assert_eq!(next_boundary(&skipped, at(20, 1, 0), &local), at(21, 1, 10));
        // Without the jump it would be today's 02:10.
        assert_eq!(
            next_boundary(&skipped, at(20, 1, 0), &fixed(0)),
            at(20, 2, 10)
        );
    }

    fn cfg(hours: Option<&str>, watts: Option<i64>) -> QuietConfig {
        QuietConfig {
            hours: hours.map(w),
            watts: watts.map(wt),
        }
    }

    #[test]
    fn effective_without_override() {
        let local = fixed(0);
        let (inside, outside) = (at(5, 23, 0), at(5, 12, 0));
        // No [quiet]: nothing.
        let s = effective(&cfg(None, None), None, inside, &local);
        assert_eq!(
            s,
            State {
                throttle: None,
                in_hours: None,
                source: Source::None,
                until: None
            }
        );
        // Hours without watts: in_hours known, never throttled.
        let s = effective(&cfg(Some("22:00-06:00"), None), None, inside, &local);
        assert_eq!(
            (s.throttle, s.in_hours, s.source),
            (None, Some(true), Source::None)
        );
        // Watts without hours: nothing.
        let s = effective(&cfg(None, Some(50)), None, inside, &local);
        assert_eq!(
            (s.throttle, s.in_hours, s.source),
            (None, None, Source::None)
        );
        // Both: the schedule.
        let both = cfg(Some("22:00-06:00"), Some(50));
        let s = effective(&both, None, inside, &local);
        assert_eq!(
            s,
            State {
                throttle: Some(50),
                in_hours: Some(true),
                source: Source::Schedule,
                until: Some(at(6, 6, 0))
            }
        );
        let s = effective(&both, None, outside, &local);
        assert_eq!(
            s,
            State {
                throttle: None,
                in_hours: Some(false),
                source: Source::Schedule,
                until: Some(at(5, 22, 0))
            }
        );
    }

    #[test]
    fn effective_with_override() {
        let local = fixed(0);
        let both = cfg(Some("22:00-06:00"), Some(50));
        let now = at(5, 12, 0);
        let on = Override {
            mode: Mode::On,
            watts: Some(wt(30)),
            until: Some(at(5, 22, 0)),
            set_at: now - 60,
        };
        // Before until: the override's watts.
        let s = effective(&both, Some(&on), now, &local);
        assert_eq!(
            s,
            State {
                throttle: Some(30),
                in_hours: Some(false),
                source: Source::Override,
                until: Some(at(5, 22, 0))
            }
        );
        // At and after until: ignored, the schedule decides.
        let s = effective(&both, Some(&on), at(5, 22, 0), &local);
        assert_eq!((s.throttle, s.source), (Some(50), Source::Schedule));
        // Off inside the hours.
        let off = Override {
            mode: Mode::Off,
            watts: None,
            until: Some(at(6, 6, 0)),
            set_at: now,
        };
        let s = effective(&both, Some(&off), at(5, 23, 0), &local);
        assert_eq!((s.throttle, s.source), (None, Source::Override));
        // Without hours an override has no until and persists.
        let forever = Override { until: None, ..on };
        let lvl_only = cfg(None, Some(50));
        for t in [now, now + 86_400 * 400] {
            let s = effective(&lvl_only, Some(&forever), t, &local);
            assert_eq!(
                s,
                State {
                    throttle: Some(30),
                    in_hours: None,
                    source: Source::Override,
                    until: None
                }
            );
        }
        // `on` without its own watts takes the configured one.
        let bare = Override {
            watts: None,
            ..forever
        };
        assert_eq!(
            effective(&lvl_only, Some(&bare), now, &local).throttle,
            Some(50)
        );
        // ... and with neither it does not throttle.
        let none = cfg(None, None);
        assert_eq!(effective(&none, Some(&bare), now, &local).throttle, None);
        assert_eq!(
            effective(&none, Some(&forever), now, &local).throttle,
            Some(30)
        );
    }

    #[test]
    fn override_file_roundtrip() {
        let d = tempfile::tempdir().unwrap();
        // a missing state dir is created by the write
        let p = d.path().join("state/leo/quiet.json");
        assert_eq!(Override::read(&p), Ok(None));
        Override::remove(&p).unwrap();
        let on = Override {
            mode: Mode::On,
            watts: Some(wt(35)),
            until: Some(1_800_000_000),
            set_at: 1_799_990_000,
        };
        on.write(&p).unwrap();
        assert_eq!(
            std::fs::read_to_string(&p).unwrap(),
            "{\"mode\":\"on\",\"watts\":35,\"until\":1800000000,\"set_at\":1799990000}\n"
        );
        assert_eq!(Override::read(&p), Ok(Some(on)));
        let off = Override {
            mode: Mode::Off,
            watts: None,
            until: None,
            set_at: 1,
        };
        off.write(&p).unwrap();
        assert_eq!(Override::read(&p), Ok(Some(off)));
        assert_eq!(
            std::fs::read_dir(p.parent().unwrap()).unwrap().count(),
            1,
            "no temporary file left"
        );
        Override::remove(&p).unwrap();
        assert_eq!(Override::read(&p), Ok(None));

        for bad in [
            "{\"mode\":\"on\",\"watts\":0,\"until\":null,\"set_at\":1}",
            "{\"mode\":\"loud\",\"watts\":null,\"until\":null,\"set_at\":1}",
            "not json",
        ] {
            std::fs::write(&p, bad).unwrap();
            assert!(Override::read(&p).is_err(), "{bad}");
        }
    }

    #[test]
    fn local_minute_steps_by_minutes() {
        let t = 1_795_929_120; // a whole minute
        let (a, b) = (local_minute(t), local_minute(t + 60));
        assert!(a < DAY_MINUTES && b < DAY_MINUTES);
        assert_eq!((a + 1) % DAY_MINUTES, b);
        assert_eq!(local_minute(t + 59), a);
    }
}
