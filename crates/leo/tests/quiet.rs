//! `leoctl quiet on|off|auto|status`, `leoctl thermal` and `leoctl status`'s quiet line, in the harness of
//! `tests/common`: rank 0 (192.0.2.1) is reached through the fake ssh, whose `FAKE_REMOTE_HOME` stands for
//! host-a's home, so the override file must land there and nowhere else.

mod common;

use common::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Q {
    e: Env,
    /// Rank 0's home.
    hi: PathBuf,
}

impl Q {
    fn new() -> Q {
        let e = Env::new("192.0.2.1", 1);
        let hi = e.t.join("hi");
        fs::create_dir_all(&hi).unwrap();
        // rank 0's sync record (its state dir under its home)
        e.write_record_in(&hi);
        Q { e, hi }
    }

    fn cmd(&self, args: &[&str]) -> Command {
        let mut c = self.e.cmd(args);
        c.env("FAKE_REMOTE_HOME", &self.hi).env("TZ", "UTC");
        c
    }

    fn run(&self, args: &[&str]) -> Output {
        self.cmd(args).output().unwrap()
    }

    fn set_quiet(&self, section: &str) {
        let p = self.e.config_path();
        let base = leo_toml("192.0.2.1", 1);
        fs::write(p, format!("{base}{section}")).unwrap();
    }

    fn remote_override(&self) -> Option<serde_json::Value> {
        read_json(&self.hi.join(".local/state/leo/quiet.json"))
    }
}

fn read_json(p: &Path) -> Option<serde_json::Value> {
    Some(serde_json::from_str(&fs::read_to_string(p).ok()?).unwrap())
}

fn now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64
}

#[test]
#[ignore = "check-long: drives the quiet override or thermal query through the CLI and remote shell"]
fn on_off_auto_without_quiet_config_long() {
    let q = Q::new();
    // on without a target names both places to give one
    let o = q.run(&["quiet", "on"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    for want in ["--watts N", "[quiet] watts"] {
        assert!(text(&o).contains(want), "{want:?}: {}", text(&o));
    }
    // auto names both missing keys
    let o = q.run(&["quiet", "auto"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    for want in ["[quiet] hours = \"HH:MM-HH:MM\"", "[quiet] watts = N"] {
        assert!(text(&o).contains(want), "{want:?}: {}", text(&o));
    }
    assert_eq!(q.remote_override(), None);
    // a target outside 1..=2000 is a usage error
    let o = q.run(&["quiet", "on", "--watts", "2001"]);
    assert_eq!(o.status.code(), Some(2), "{}", text(&o));
    // on --watts: written on rank 0's host only, until changed (no hours)
    let t0 = now();
    let o = q.run(&["quiet", "on", "--watts", "40"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    // human output goes to stderr; stdout carries only --json events
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("quiet on: 40 W until changed\n"),
        "{}",
        text(&o)
    );
    assert!(o.stdout.is_empty(), "{}", text(&o));
    let ov = q.remote_override().unwrap();
    assert_eq!(ov["mode"], "on");
    assert_eq!(ov["watts"], 40);
    assert!(ov["until"].is_null());
    let set_at = ov["set_at"].as_i64().unwrap();
    assert!(set_at >= t0 && set_at <= now(), "{ov}");
    assert!(!q.e.state().join("quiet.json").exists());
    let mut names: Vec<String> = fs::read_dir(q.hi.join(".local/state/leo"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(
        names,
        ["install.txt", "quiet.json"],
        "no temporary file left"
    );
    // status: the override decides
    let o = q.run(&["status"]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        err.contains("--- quiet: hours unset; watts unset; override on 40 W until changed, set "),
        "{}",
        text(&o)
    );
    assert!(
        err.contains("; throttle 40 (override, until changed)\n"),
        "{}",
        text(&o)
    );
    let o = q.run(&["status", "--json"]);
    let (ev, names) = events(&o);
    assert_eq!(names, ["status"], "{}", text(&o));
    let quiet = &ev[0]["quiet"];
    assert_eq!(
        (&quiet["throttle"], &quiet["source"], &quiet["until"]),
        (&"40".into(), &"override".into(), &serde_json::Value::Null),
        "{quiet}"
    );
    assert_eq!(quiet["override"]["mode"], "on", "{quiet}");
    assert_eq!(quiet["override"]["watts"], 40, "{quiet}");
    assert_eq!(quiet["override"]["live"], true, "{quiet}");
    assert!(
        quiet["hours"].is_null() && quiet["watts"].is_null(),
        "{quiet}"
    );
    // off
    let o = q.run(&["--json", "quiet", "off"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let (ev, names) = events(&o);
    assert_eq!(names, ["quiet"], "{}", text(&o));
    assert_eq!(ev[0]["action"], "off");
    assert_eq!(ev[0]["throttle"], "none");
    assert_eq!(ev[0]["source"], "override");
    assert_eq!(ev[0]["override"]["mode"], "off");
    let ov = q.remote_override().unwrap();
    assert_eq!(
        (ov["mode"].as_str(), ov["watts"].is_null()),
        (Some("off"), true)
    );
}

#[test]
fn on_lasts_until_the_next_boundary() {
    let q = Q::new();
    q.set_quiet("[quiet]\nhours = \"00:00-12:00\"\nwatts = 30\n");
    // TZ=UTC: the boundaries are 00:00 and 12:00 UTC
    let before = now();
    let o = q.run(&["quiet", "on"]);
    let after = now();
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let ov = q.remote_override().unwrap();
    assert_eq!(ov["watts"], 30, "the target from leo.toml");
    let until = ov["until"].as_i64().unwrap();
    let next = |t: i64| (t / 43_200 + 1) * 43_200;
    assert!(until == next(before) || until == next(after), "{ov}");
    // --watts wins over leo.toml
    let before = now();
    let o = q.run(&["quiet", "on", "--watts", "60", "--json"]);
    let after = now();
    let ov = q.remote_override().unwrap();
    assert_eq!(ov["watts"], 60);
    let (ev, names) = events(&o);
    assert_eq!(names, ["quiet"], "{}", text(&o));
    assert_eq!(ev[0]["action"], "on");
    assert_eq!(ev[0]["hours"], "00:00-12:00");
    assert_eq!(ev[0]["watts"], 30);
    assert_eq!(ev[0]["throttle"], "60");
    assert_eq!(ev[0]["override"]["until"], ov["until"]);
    let until = ov["until"].as_i64().unwrap();
    assert!(until == next(before) || until == next(after), "{ov}");
}

#[test]
#[ignore = "check-long: drives the quiet override or thermal query through the CLI and remote shell"]
fn status_describes_the_remote_override_and_thermals_long() {
    let q = Q::new();
    q.set_quiet("[quiet]\nhours = \"00:00-12:00\"\nwatts = 30\n");
    let o = q.run(&["quiet", "on", "--watts", "60"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    // status: the config, the override, the effective throttle, both Macs' thermals
    // rank 0's thermal line comes from its recorded leoctl
    let o = q.run(&["quiet", "status"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let out = String::from_utf8_lossy(&o.stderr);
    for want in [
        "--- quiet: hours 00:00-12:00; watts 30; override on 60 W until ",
        "; throttle 60 (override, until ",
        "--- quiet: hours are local time (UTC)\n",
        "host-a: gpu ",
        "host-b: gpu ",
        " rpm; gpu ",
    ] {
        assert!(out.contains(want), "{want:?} not in {out}");
    }
    assert!(!out.contains("unreadable"), "{out}");
    assert!(o.stdout.is_empty(), "{}", text(&o));
}

#[test]
#[ignore = "check-long: drives the quiet override or thermal query through the CLI and remote shell"]
fn status_json_reports_the_remote_override_and_thermals_long() {
    let q = Q::new();
    q.set_quiet("[quiet]\nhours = \"00:00-12:00\"\nwatts = 30\n");
    let o = q.run(&["quiet", "on", "--watts", "60"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let o = q.run(&["quiet", "status", "--json"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let (ev, names) = events(&o);
    assert_eq!(names, ["quiet_status"], "{}", text(&o));
    assert_eq!(ev[0]["tz"], "UTC");
    assert_eq!(ev[0]["throttle"], "60");
    let hosts = ev[0]["hosts"].as_array().unwrap();
    assert_eq!(hosts.len(), 2, "{}", ev[0]);
    for (h, name) in hosts.iter().zip(["host-a", "host-b"]) {
        assert_eq!(h["host"], name, "{h}");
        assert!(h["error"].is_null(), "{h}");
        assert!(h["thermal"]["fans_rpm"].is_array(), "{h}");
    }
}

#[test]
fn auto_removes_the_remote_override() {
    let q = Q::new();
    q.set_quiet("[quiet]\nhours = \"00:00-12:00\"\nwatts = 30\n");
    let o = q.run(&["quiet", "on", "--watts", "60"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    // auto: the override is gone, the schedule decides
    let o = q.run(&["quiet", "auto"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(q.remote_override(), None);
    let o = q.run(&["status"]);
    let out = String::from_utf8_lossy(&o.stderr);
    assert!(
        out.contains("--- quiet: hours 00:00-12:00; watts 30; override none; throttle "),
        "{out}"
    );
    assert!(out.contains("(schedule, until "), "{out}");
    // auto with only hours names the missing target
    q.set_quiet("[quiet]\nhours = \"00:00-12:00\"\n");
    let o = q.run(&["quiet", "auto"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(text(&o).contains("set `[quiet] watts = N`"), "{}", text(&o));
    assert!(!text(&o).contains("set `[quiet] hours"), "{}", text(&o));
}

#[test]
fn override_is_local_when_rank_0_is_this_mac() {
    let e = Env::new("192.0.2.1", 1);
    // rank 0 on lo0 (this Mac), rank 1 elsewhere (at the fake ifconfig's en4 address: its alias is up)
    let toml = "rdma_dev = \"rdma_en4\"\nlock_host = \"host-b\"\n\
         [[hosts]]\nname = \"host-a\"\nrank = 0\naddr = \"127.0.0.1\"\nssh = \"host-a\"\n\
         [[hosts]]\nname = \"host-b\"\nrank = 1\naddr = \"192.0.2.1\"\nssh = \"host-b\"\n\
         [ports]\nhttp = 1\njaccl = 18082\n";
    fs::write(e.config_path(), toml).unwrap();
    let hi = e.t.join("hi");
    e.write_record_in(&hi);
    let o = e
        .cmd(&["quiet", "on", "--watts", "25"])
        .env("FAKE_REMOTE_HOME", &hi)
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let ov = read_json(&e.state().join("quiet.json")).unwrap();
    assert_eq!(
        (ov["mode"].as_str(), ov["watts"].as_i64()),
        (Some("on"), Some(25))
    );
    assert!(!hi.join(".local/state/leo/quiet.json").exists());
    let o = e.cmd(&["quiet", "off"]).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert_eq!(
        read_json(&e.state().join("quiet.json")).unwrap()["mode"],
        "off"
    );
}

#[test]
#[ignore = "check-long: drives the quiet override or thermal query through the CLI and remote shell"]
fn thermal_samples_as_events_and_text_long() {
    let o = Command::new(leoctl())
        .args(["--json", "thermal", "--count", "2", "--every", "0.1"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    let (lines, names) = events(&o);
    assert_eq!(names, ["thermal", "thermal"], "{}", text(&o));
    for v in &lines {
        assert!(v["t"].as_f64().unwrap() > 1.7e9, "{v}");
        assert!(!v["host"].as_str().unwrap().is_empty(), "{v}");
        assert!(v["fans_rpm"].is_array(), "{v}");
        for k in [
            "fan_rpm",
            "temp_c",
            "temp_gpu_mean_c",
            "temp_cpu_c",
            "pressure",
            "gpu_w",
            "package_w",
            "power_window_s",
        ] {
            assert!(v.get(k).is_some(), "{k} missing: {v}");
        }
    }
    // without --json: one human line on stderr, nothing on stdout
    let o = Command::new(leoctl())
        .args(["thermal", "--count", "1"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", text(&o));
    assert!(o.stdout.is_empty(), "{}", text(&o));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        err.lines()
            .any(|l| l.contains("Z gpu ") && l.contains(" pressure ")),
        "{err}"
    );
}
